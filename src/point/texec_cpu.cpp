// CPU transport executor: thin adapter over unified CpuExecutor<TransportPointFn<LayoutPolicy, ActiveFpProfile>, ...>.
// Supports BOTH DirFast and FreqFast compile-time LayoutPolicy, arbitrary VRAM-bounded batch capacity
// (0, 1, 63, 64, 65+), per-case CaseState with exact per-case counters & deterministic FirstDiag,
// and all CPU orders (levels, serial, shuffled, topo, explicit).
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <string>

#include "core/arena.h"
#include "core/executor.h"
#include "core/lane.h"
#include "point/texec.h"
#include "point/tpoint.h"

namespace swg {

uint64_t transport_budget_bytes(int32_t ncase, int32_t npoint, int32_t nbins, bool ac1) {
  if (ncase <= 0 || npoint <= 0 || nbins <= 0) return (300ull << 20);
  const uint64_t state = static_cast<uint64_t>(ncase) * static_cast<uint64_t>(npoint) * static_cast<uint64_t>(nbins) * sizeof(real);
  return state * (ac1 ? 5u : 3u) / 2u + (300ull << 20);
}

namespace {

double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

void* host_alloc(uint64_t bytes, void*) {
  const uint64_t sz = bytes > 0 ? ((bytes + 255ull) / 256ull) * 256ull : 256ull;
  return std::aligned_alloc(256, static_cast<size_t>(sz));
}
void host_free(void* p, void*) { std::free(p); }

template <class LayoutPolicy>
class CpuTExecImpl final : public TExec {
 public:
  using PointFn = TransportPointFn<LayoutPolicy, ActiveFpProfile, NoSpill, SharedGroup>;

  ~CpuTExecImpl() override { destroy(); }
  const char* name() const override { return "cpu"; }

  bool create(const TExecSpec& spec, std::string* err) override {
    const double t0 = now();
    s_ = spec;
    if (!spec.tab) return fail(err, "missing tables");
    const TTables& t = *spec.tab;
    if (spec.ncase < 0) return fail(err, "negative ncase");
    np_ = t.npoint;
    nb_ = t.mdc * t.msc;
    mdc_ = t.mdc;
    msc_ = t.msc;
    cap_ = spec.ncase;

    UnifiedExecConfig ucfg;
    ucfg.executor = spec.executor.empty() ? "levels" : spec.executor;
    ucfg.mapping = "thread";
    ucfg.layout = LayoutPolicy::name();
    ucfg.max_slots = spec.max_slots;
    ucfg.seed = spec.seed;
    ucfg.allow_zero_capacity = true;

    const int32_t ws_reals = transport_workspace(t.mdc, t.msc);
    if (!exec_.init(cap_, t.exec_sched, ucfg, ws_reals, kTSlotGuard, 0, spec.allow_unproven_dag, &arena_, err)) return false;

    uint64_t state_bytes = 0, cols_bytes = 0, tbl_bytes = 0, spec_bytes = 0, cs_bytes = 0, chist_bytes = 0;
    const int64_t cap_alloc = cap_ > 0 ? cap_ : 1;
    const int64_t rsz = static_cast<int64_t>(sizeof(real));
    if (!region_bytes(static_cast<int64_t>(cap_) * np_, static_cast<int64_t>(nb_) * rsz, "AC2", &state_bytes, err) ||
        !region_bytes(static_cast<int64_t>(cap_) * kNumCols, static_cast<int64_t>(np_) * rsz, "columns", &cols_bytes, err) ||
        !region_bytes(np_, static_cast<int64_t>(t.msc) * rsz, "wave tables", &tbl_bytes, err) ||
        !region_bytes(static_cast<int64_t>(4) * t.msc + static_cast<int64_t>(2) * t.mdc, rsz, "spectral tables", &spec_bytes, err) ||
        !region_bytes(cap_alloc, static_cast<int64_t>(sizeof(CaseState)), "CaseState", &cs_bytes, err) ||
        !region_bytes(static_cast<int64_t>(cap_) * kConvNumArrays, static_cast<int64_t>(np_) * rsz, "convergence history", &chist_bytes, err))
      return false;

    r_ac2_ = arena_.reserve(LayoutPolicy::is_freq_fast ? "AC2 [B][k][id][is]" : "AC2 [B][k][is][id]", state_bytes);
    r_ac1_ = spec.ac1 ? arena_.reserve(LayoutPolicy::is_freq_fast ? "AC1 [B][k][id][is]" : "AC1 [B][k][is][id]", state_bytes) : -1;
    r_cols_ = arena_.reserve("columns [B][6][k]", cols_bytes);
    r_cases_ = arena_.reserve("CaseState [B]", cs_bytes);
    r_convhist_ = arena_.reserve("conv history [B][10][k]", chist_bytes);
    r_convmask_ = arena_.reserve("conv mask [k]", static_cast<uint64_t>(np_ > 0 ? np_ : 1));
    r_kwave_ = arena_.reserve("KWAVE [k][is]", tbl_bytes);
    r_cgo_ = arena_.reserve("CGO [k][is]", tbl_bytes);
    r_sinh2_ = arena_.reserve("SINH2 [k][is]", tbl_bytes);
    r_cloc_ = arena_.reserve("CLOC [k][is]", tbl_bytes);
    r_ca_ = arena_.reserve("CGO/CLOC [k][is]", tbl_bytes);
    r_spec_ = arena_.reserve("spectral tables", spec_bytes);
    for (int s = 0; s < 4; ++s) {
      r_geom_[s] = arena_.reserve("task geom sweep " + std::to_string(s + 1), t.level_geom[s].size() * sizeof(TTaskGeom));
      r_tstate_[s] = arena_.reserve("task state sweep " + std::to_string(s + 1), t.level_state[s].size() * sizeof(TTaskState));
    }

    if (!arena_.admit(spec.budget_bytes, err)) return false;
    if (!arena_.commit(host_alloc, host_free, nullptr, err)) return false;
    exec_.post_commit(&arena_, kTCanaryBits);
    const double t1 = now();
    rep_.seconds_arena = t1 - t0;

    if (tbl_bytes > 0) {
      std::memcpy(arena_.ptr(r_kwave_), t.kwave.data(), tbl_bytes);
      std::memcpy(arena_.ptr(r_cgo_), t.cgo.data(), tbl_bytes);
      std::memcpy(arena_.ptr(r_sinh2_), t.sinh2.data(), tbl_bytes);
      std::memcpy(arena_.ptr(r_cloc_), t.cloc.data(), tbl_bytes);
      std::memcpy(arena_.ptr(r_ca_), t.cgo_div_cloc.data(), tbl_bytes);
    }
    if (np_ > 0) {
      if (static_cast<int32_t>(t.conv_mask.size()) == np_) {
        std::memcpy(arena_.ptr(r_convmask_), t.conv_mask.data(), static_cast<size_t>(np_));
      } else {
        std::memset(arena_.ptr(r_convmask_), 0, static_cast<size_t>(np_));
      }
    }
    real* sp = static_cast<real*>(arena_.ptr(r_spec_));
    if (t.msc > 0) {
      std::memcpy(sp, spec.spcsig, static_cast<size_t>(t.msc) * sizeof(real));
      std::memcpy(sp + t.msc, t.sigpow.data(), static_cast<size_t>(3 * t.msc) * sizeof(real));
    }
    if (t.mdc > 0) {
      std::memcpy(sp + 4 * t.msc, t.ecos.data(), static_cast<size_t>(t.mdc) * sizeof(real));
      std::memcpy(sp + 4 * t.msc + t.mdc, t.esin.data(), static_cast<size_t>(t.mdc) * sizeof(real));
    }
    for (int s = 0; s < 4; ++s) {
      if (!t.level_geom[s].empty())
        std::memcpy(arena_.ptr(r_geom_[s]), t.level_geom[s].data(), t.level_geom[s].size() * sizeof(TTaskGeom));
      if (!t.level_state[s].empty())
        std::memcpy(arena_.ptr(r_tstate_[s]), t.level_state[s].data(), t.level_state[s].size() * sizeof(TTaskState));
    }
    CaseState* cs = static_cast<CaseState*>(arena_.ptr(r_cases_));
    for (int32_t c = 0; c < cap_alloc; ++c) {
      cs[c] = CaseState{};
      cs[c].logical_id = c;
      cs[c].resident_slot = c;
      cs[c].group_id = 0;
      cs[c].params = t.params;
      cs[c].predictor = t.params.predictor;
      cs[c].first_diag_packed = kNoDiagPacked;
    }
    if (state_bytes > 0) {
      std::memset(arena_.ptr(r_ac2_), 0, state_bytes);
      if (spec.ac1) std::memset(arena_.ptr(r_ac1_), 0, state_bytes);
    }
    if (cols_bytes > 0) std::memset(arena_.ptr(r_cols_), 0, cols_bytes);

    params_synced_ = false;
    rep_.seconds_upload = now() - t1;
    rep_.device = "host";
    created_ = true;
    return true;
  }

  bool upload_state(int32_t icase, const real* ac2, const real* ac1, std::string* err) override {
    if (!check_case(icase, err)) return false;
    const size_t n = static_cast<size_t>(np_) * static_cast<size_t>(nb_);
    if (ac2) to_device(static_cast<real*>(arena_.ptr(r_ac2_)) + static_cast<size_t>(icase) * n, ac2, np_);
    if (ac1) {
      if (!s_.ac1) return fail(err, "AC1 is not resident");
      to_device(static_cast<real*>(arena_.ptr(r_ac1_)) + static_cast<size_t>(icase) * n, ac1, np_);
    }
    return true;
  }

  bool upload_cols(int32_t icase, const real* cols, std::string* err) override {
    if (!check_case(icase, err)) return false;
    const size_t n = static_cast<size_t>(kNumCols) * static_cast<size_t>(np_);
    std::memcpy(static_cast<real*>(arena_.ptr(r_cols_)) + static_cast<size_t>(icase) * n, cols, n * sizeof(real));
    return true;
  }

  bool download_state(int32_t icase, real* ac2, real* ac1, real* cols, std::string* err) override {
    if (!check_case(icase, err)) return false;
    if (ac1 && !s_.ac1) return fail(err, "AC1 is not resident");
    const size_t n = static_cast<size_t>(np_) * static_cast<size_t>(nb_);
    if (ac2) to_host(ac2, static_cast<real*>(arena_.ptr(r_ac2_)) + static_cast<size_t>(icase) * n, np_);
    if (ac1) to_host(ac1, static_cast<real*>(arena_.ptr(r_ac1_)) + static_cast<size_t>(icase) * n, np_);
    const size_t nc = static_cast<size_t>(kNumCols) * static_cast<size_t>(np_);
    if (cols) std::memcpy(cols, static_cast<real*>(arena_.ptr(r_cols_)) + static_cast<size_t>(icase) * nc, nc * sizeof(real));
    return true;
  }

  bool set_active(const int32_t* slots, int32_t n, std::string* err, const int32_t* logical_ids = nullptr) override {
    if (!created_) return fail(err, "not created");
    if (!exec_.set_active(slots, n, err, logical_ids)) return false;
    params_synced_ = false;
    return true;
  }

  int32_t active_count() const override { return created_ ? exec_.nactive() : 0; }

  bool set_case_state(int32_t icase, const CaseState& cs_in, bool reset_cnt, std::string* err) override {
    if (!check_case(icase, err)) return false;
    if (!valid_stop_after(cs_in.params.stop_after)) return fail(err, "unsupported stop_after phase boundary");
#if !defined(SWG_VALIDATION_MUTANTS) || !SWG_VALIDATION_MUTANTS
    if (cs_in.params.mutant != kMutNone) return fail(err, "kernel mutants are not compiled into release builds");
#endif
    CaseState& dst = static_cast<CaseState*>(arena_.ptr(r_cases_))[icase];
    if (reset_cnt) {
      dst = cs_in;
      dst.first_diag_packed = kNoDiagPacked;
      std::memset(dst.counters, 0, sizeof(dst.counters));
    } else {
      const unsigned long long saved_diag = dst.first_diag_packed;
      unsigned long long saved_cnt[kTNumCounters];
      std::memcpy(saved_cnt, dst.counters, sizeof(saved_cnt));
      dst = cs_in;
      dst.first_diag_packed = saved_diag;
      std::memcpy(dst.counters, saved_cnt, sizeof(saved_cnt));
    }
    dst.resident_slot = icase;
    dst.params.predictor = dst.predictor;
    params_synced_ = false;
    return true;
  }

  bool get_case_state(int32_t icase, CaseState* cs_out, std::string* err) override {
    if (!check_case(icase, err)) return false;
    if (!cs_out) return fail(err, "null CaseState pointer");
    *cs_out = static_cast<const CaseState*>(arena_.ptr(r_cases_))[icase];
    return true;
  }

  bool reset_counters(std::string* err) override {
    if (!created_) return fail(err, "not created");
    CaseState* cs = static_cast<CaseState*>(arena_.ptr(r_cases_));
    for (int32_t c = 0; c < cap_; ++c) {
      cs[c].first_diag_packed = kNoDiagPacked;
      std::memset(cs[c].counters, 0, sizeof(cs[c].counters));
    }
    return true;
  }

  bool zero_cols(uint32_t colmask, std::string* err) override {
    if (!created_) return fail(err, "not created");
    const int32_t nact = exec_.nactive();
    if (nact == 0 || colmask == 0) return true;
    real* cols = static_cast<real*>(arena_.ptr(r_cols_));
    const int32_t* act = exec_.active_cases();
    for (int32_t i = 0; i < nact; ++i) {
      const int32_t c = act[i];
      for (int32_t j = 0; j < kNumCols; ++j)
        if ((colmask >> j) & 1u)
          std::memset(cols + (static_cast<size_t>(c) * kNumCols + static_cast<size_t>(j)) * static_cast<size_t>(np_), 0,
                      static_cast<size_t>(np_) * sizeof(real));
    }
    ++rep_.aux_launches;
    return true;
  }

  bool sweep(int s, const TParams& p, const int32_t* order, std::string* err) override {
    if (!created_) return fail(err, "not created");
    if (s < 0 || s >= 4) return fail(err, "sweep out of range");
    if (!valid_stop_after(p.stop_after)) return fail(err, "unsupported stop_after phase boundary");
#if !defined(SWG_VALIDATION_MUTANTS) || !SWG_VALIDATION_MUTANTS
    if (p.mutant != kMutNone) return fail(err, "kernel mutants are not compiled into release builds");
#endif
    const int32_t nact = exec_.nactive();
    if (nact == 0) return true;
    if (!params_synced_ || std::memcmp(&p, &last_params_, sizeof(TParams)) != 0) {
      CaseState* cs = static_cast<CaseState*>(arena_.ptr(r_cases_));
      const int32_t* act = exec_.active_cases();
      for (int32_t i = 0; i < nact; ++i) {
        const int32_t c = act[i];
        cs[c].params = p;
        cs[c].predictor = p.predictor;
      }
      last_params_ = p;
      params_synced_ = true;
    }
    return sweep_batch(s, order, err);
  }

  bool sweep_batch(int s, const int32_t* order, std::string* err) override {
    if (!created_) return fail(err, "not created");
    if (s < 0 || s >= 4) return fail(err, "sweep out of range");
    const int32_t nact = exec_.nactive();
    if (nact == 0) return true;
    const CaseState* cs = static_cast<const CaseState*>(arena_.ptr(r_cases_));
    const int32_t* act = exec_.active_cases();
    for (int32_t i = 0; i < nact; ++i) {
      if (!valid_stop_after(cs[act[i]].params.stop_after)) return fail(err, "unsupported stop_after phase boundary");
#if !defined(SWG_VALIDATION_MUTANTS) || !SWG_VALIDATION_MUTANTS
      if (cs[act[i]].params.mutant != kMutNone) return fail(err, "kernel mutants are not compiled into release builds");
#endif
    }
    const TViews v = views(s);
    SerialLane lane;
    UnifiedSweepStats st;
    if (!exec_.run_sweep(s, v, order, false, &st, lane, err)) return false;
    rep_.launches += static_cast<uint64_t>(st.launches);
    return true;
  }

  bool moments(real* m, std::string* err) override {
    if (!created_) return fail(err, "not created");
    if (cap_ == 0) return true;
    const TTables& t = *s_.tab;
    const real* ac2 = static_cast<const real*>(arena_.ptr(r_ac2_));
    const real* spcsig = static_cast<const real*>(arena_.ptr(r_spec_));
    const size_t n = static_cast<size_t>(cap_) * static_cast<size_t>(np_);
    for (size_t i = 0; i < n; ++i)
      transport_moments(TBinView<const real, LayoutPolicy>{ac2 + i * static_cast<size_t>(nb_), t.mdc, t.msc}, spcsig, t.mdc, t.msc, &m[2 * i],
                        &m[2 * i + 1]);
    ++rep_.aux_launches;
    ++rep_.d2h_transfers;
    ++rep_.conv_d2h_transfers;
    rep_.d2h_bytes += n * 2 * sizeof(real);
    rep_.conv_d2h_bytes += n * 2 * sizeof(real);
    return true;
  }

  bool has_device_conv() const override { return true; }
  bool conv_begin(const ConvParams& cp, std::string* err) override {
    if (!created_) return fail(err, "not created");
#if !defined(SWG_VALIDATION_MUTANTS) || !SWG_VALIDATION_MUTANTS
    if (cp.mutant != kConvMutNone) return fail(err, "convergence mutants are not compiled into release builds");
#endif
    if (cap_ == 0) return true;
    const real* ac2 = static_cast<const real*>(arena_.ptr(r_ac2_));
    const real* spcsig = static_cast<const real*>(arena_.ptr(r_spec_));
    const uint8_t* mask = static_cast<const uint8_t*>(arena_.ptr(r_convmask_));
    real* hist = static_cast<real*>(arena_.ptr(r_convhist_));
    const int64_t np = np_;
    for (int32_t c = 0; c < cap_; ++c) {
      real* hc = hist + static_cast<int64_t>(c) * kConvNumArrays * np;
      const real* ac = ac2 + static_cast<int64_t>(c) * np * nb_;
      for (int64_t k = 0; k < np; ++k) {
        const uint8_t m = mask[k];
        real m0 = real(0), m1 = real(0);
        if ((m & (kConvMaskVisited | kConvMaskWet)) == (kConvMaskVisited | kConvMaskWet)) {
          transport_moments(TBinView<const real, LayoutPolicy>{ac + k * nb_, mdc_, msc_}, spcsig, mdc_, msc_, &m0, &m1);
        }
        phys::conv_insac_point(k, np, m, m0, m1, cp, hc);
      }
    }
    ++rep_.aux_launches;
    return true;
  }

  bool conv_step(const ConvParams& cp, int32_t iter, bool force_active, ConvCaseSummary* out_all_cases, std::string* err) override {
    if (!created_) return fail(err, "not created");
#if !defined(SWG_VALIDATION_MUTANTS) || !SWG_VALIDATION_MUTANTS
    if (cp.mutant != kConvMutNone) return fail(err, "convergence mutants are not compiled into release builds");
#endif
    const int32_t nact = exec_.nactive();
    if (cap_ == 0 || nact == 0) return true;
    const real* ac2 = static_cast<const real*>(arena_.ptr(r_ac2_));
    const real* spcsig = static_cast<const real*>(arena_.ptr(r_spec_));
    const uint8_t* mask = static_cast<const uint8_t*>(arena_.ptr(r_convmask_));
    real* hist = static_cast<real*>(arena_.ptr(r_convhist_));
    CaseState* cases = static_cast<CaseState*>(arena_.ptr(r_cases_));
    const int32_t* act = exec_.active_cases();
    const int64_t np = np_;
    for (int32_t i = 0; i < nact; ++i) {
      const int32_t slot = act[i];
      real* hc = hist + static_cast<int64_t>(slot) * kConvNumArrays * np;
      const real* ac = ac2 + static_cast<int64_t>(slot) * np * nb_;
      ConvCaseSummary sum{};
      for (int64_t k = 0; k < np; ++k) {
        const uint8_t m = mask[k];
        real m0 = real(0), m1 = real(0);
        if ((m & (kConvMaskVisited | kConvMaskWet)) == (kConvMaskVisited | kConvMaskWet)) {
          transport_moments(TBinView<const real, LayoutPolicy>{ac + k * nb_, mdc_, msc_}, spcsig, mdc_, msc_, &m0, &m1);
        }
        const phys::ConvPointOut po = phys::conv_swstpc_point(k, np, m, m0, m1, cp, hc);
        sum.wetgrd += po.wet;
        sum.iaccur += po.acc;
        sum.nonfinite += po.nonfinite;
        if (po.hs_margin_bits < sum.hs_margin_bits) sum.hs_margin_bits = po.hs_margin_bits;
        if (po.tm_margin_bits < sum.tm_margin_bits) sum.tm_margin_bits = po.tm_margin_bits;
      }
      phys::conv_finalize_summary(cp, iter, force_active, &sum, &cases[slot]);
      if (out_all_cases) out_all_cases[slot] = sum;
    }
    ++rep_.aux_launches;
    ++rep_.d2h_transfers;
    ++rep_.conv_d2h_transfers;
    const uint64_t bytes = static_cast<uint64_t>(nact) * sizeof(ConvCaseSummary);
    rep_.d2h_bytes += bytes;
    rep_.conv_d2h_bytes += bytes;
    return true;
  }

  bool download_conv_del(int32_t icase, real* delhs, real* deltm, std::string* err) override {
    if (!check_case(icase, err)) return false;
    const real* hc = static_cast<const real*>(arena_.ptr(r_convhist_)) + static_cast<int64_t>(icase) * kConvNumArrays * np_;
    const size_t bytes = static_cast<size_t>(np_) * sizeof(real);
    if (delhs) std::memcpy(delhs, hc + static_cast<int64_t>(phys::kConvDelhs) * np_, bytes);
    if (deltm) std::memcpy(deltm, hc + static_cast<int64_t>(phys::kConvDeltm) * np_, bytes);
    return true;
  }

  bool copy_ac1(std::string* err) override {
    if (!created_) return fail(err, "not created");
    if (!s_.ac1) return fail(err, "AC1 is not resident");
    if (cap_ == 0) return true;
    std::memcpy(arena_.ptr(r_ac1_), arena_.ptr(r_ac2_), arena_.bytes(r_ac2_));
    ++rep_.aux_launches;
    return true;
  }

  bool scatter(int32_t icase, const int32_t* k, const real* spectra, int32_t n, std::string* err) override {
    if (!check_case(icase, err)) return false;
    if (n > s_.max_scatter) return fail(err, "scatter list longer than planned");
    real* base = static_cast<real*>(arena_.ptr(r_ac2_)) + static_cast<size_t>(icase) * static_cast<size_t>(np_) * static_cast<size_t>(nb_);
    for (int32_t i = 0; i < n; ++i) {
      if (k[i] < 1 || k[i] > np_) return fail(err, "scatter index out of range");
      to_device(base + static_cast<size_t>(k[i] - 1) * static_cast<size_t>(nb_), spectra + static_cast<size_t>(i) * static_cast<size_t>(nb_), 1);
    }
    ++rep_.aux_launches;
    return true;
  }

  bool case_counters(int32_t icase, unsigned long long out[kTNumCounters], FirstDiag* first_diag, std::string* err) override {
    if (!check_case(icase, err)) return false;
    const CaseState& cs = static_cast<const CaseState*>(arena_.ptr(r_cases_))[icase];
    if (out) std::memcpy(out, cs.counters, kTNumCounters * sizeof(unsigned long long));
    if (first_diag) *first_diag = unpack_first_diag(cs.first_diag_packed);
    return true;
  }

  bool counters(unsigned long long out[kTNumCounters], std::string* err) override {
    if (!created_) return fail(err, "not created");
    std::memset(out, 0, kTNumCounters * sizeof(unsigned long long));
    const CaseState* cs = static_cast<const CaseState*>(arena_.ptr(r_cases_));
    for (int32_t c = 0; c < cap_; ++c)
      for (int32_t i = 0; i < kTNumCounters; ++i) out[i] += cs[c].counters[i];
    return true;
  }

  bool replay_task(const TTask& t, const TParams& p, real* ac2, const real* ac1, real* cols, real* slot, unsigned long long cnt[kTNumCounters],
                   std::string* err) override {
    if (!created_) return fail(err, "not created");
    if (cap_ < 1) return fail(err, "replay_task requires ncase >= 1");
    if (!valid_stop_after(p.stop_after)) return fail(err, "unsupported stop_after phase boundary");
#if !defined(SWG_VALIDATION_MUTANTS) || !SWG_VALIDATION_MUTANTS
    if (p.mutant != kMutNone) return fail(err, "kernel mutants are not compiled into release builds");
#endif
    real* d2 = static_cast<real*>(arena_.ptr(r_ac2_));
    real* dc = static_cast<real*>(arena_.ptr(r_cols_));
    const size_t nb = static_cast<size_t>(nb_);
    for (int i = 0; i < 7; ++i) {
      if (t.k[i] < 1 || t.k[i] > np_) continue;
      to_device(d2 + static_cast<size_t>(t.k[i] - 1) * nb, ac2 + static_cast<size_t>(t.k[i] - 1) * nb, 1);
    }
    const size_t k0 = static_cast<size_t>(t.k[0] - 1);
    if (s_.ac1 && ac1) to_device(static_cast<real*>(arena_.ptr(r_ac1_)) + k0 * nb, ac1 + k0 * nb, 1);
    for (int32_t c = 0; c < kNumCols; ++c)
      dc[static_cast<size_t>(c) * static_cast<size_t>(np_) + k0] = cols[static_cast<size_t>(c) * static_cast<size_t>(np_) + k0];

    const TTaskGeom tg = task_geom_of(t);
    const TTaskState ts = task_state_of(t);
    CaseState* cs = static_cast<CaseState*>(arena_.ptr(r_cases_));
    cs[0] = CaseState{};
    cs[0].logical_id = 0;
    cs[0].resident_slot = 0;
    cs[0].params = p;
    cs[0].predictor = p.predictor;
    cs[0].first_diag_packed = kNoDiagPacked;
    params_synced_ = false;

    TViews v = views(0);
    v.geom = &tg;
    v.tstate = &ts;
    v.ntasks = 1;
    const CaseHandle ch{0, 0, 0};
    const TaskHandle th{0, tg.rank, 0};
    if (witness_) {
      WitnessLane lane;
      lane.w = witness_;
      lane.barrier_err_slot = kTNumWitness;
      exec_.run_single_task(v, ch, th, lane);
    } else {
      SerialLane lane;
      exec_.run_single_task(v, ch, th, lane);
    }
    std::memcpy(cnt, cs[0].counters, kTNumCounters * sizeof(unsigned long long));
    to_host(ac2 + k0 * nb, d2 + k0 * nb, 1);
    for (int32_t c = 0; c < kNumCols; ++c)
      cols[static_cast<size_t>(c) * static_cast<size_t>(np_) + k0] = dc[static_cast<size_t>(c) * static_cast<size_t>(np_) + k0];
    const real* ws = exec_.slots_ptr() + exec_.slot_guard();
    std::memcpy(slot, ws, static_cast<size_t>(exec_.slot_stride() - 2 * exec_.slot_guard()) * sizeof(real));
    for (int i = 0; i < 4; ++i) to_host(slot + static_cast<size_t>(i) * nb, ws + static_cast<size_t>(i) * nb, 1);
    return true;
  }

  void set_witness(unsigned long long* w) override { witness_ = w; }
  uint64_t launches() const override { return rep_.launches + rep_.aux_launches; }

  TExecReport report() const override {
    TExecReport r = rep_;
    const UnifiedExecMetrics& m = exec_.metrics();
    r.executor = m.executor;
    r.mapping = m.mapping;
    r.layout = m.layout;
    r.profile = m.profile;
    r.arena_table = arena_.table(s_.budget_bytes);
    r.arena_bytes = arena_.planned_bytes();
    r.arena_allocations = arena_.allocations();
    r.arena_late_requests = arena_.late_requests();
    r.slots = m.slots;
    r.slot_high_water = m.slot_high_water;
    r.threads_per_block = m.threads_per_block;
    r.level_chunks = m.level_chunks;
    r.canary_checks = m.canary_checks;
    return r;
  }

  void destroy() override {
    arena_.release();
    created_ = false;
  }

 private:
  static bool fail(std::string* err, const char* m) {
    if (err) *err = std::string("cpu executor: ") + m;
    return false;
  }
  bool check_case(int32_t icase, std::string* err) const {
    if (!created_) return fail(err, "not created");
    if (icase < 0 || icase >= cap_) return fail(err, "case index out of range");
    return true;
  }
  TViews views(int s) const {
    const TTables& t = *s_.tab;
    const real* sp = static_cast<const real*>(arena_.ptr(r_spec_));
    TViews v{};
    v.ac2 = cap_ > 0 ? static_cast<real*>(arena_.ptr(r_ac2_)) : nullptr;
    v.ac1 = (s_.ac1 && cap_ > 0) ? static_cast<const real*>(arena_.ptr(r_ac1_)) : nullptr;
    v.cols = cap_ > 0 ? static_cast<real*>(arena_.ptr(r_cols_)) : nullptr;
    v.cases = static_cast<CaseState*>(arena_.ptr(r_cases_));
    v.case_group = nullptr;  // SharedGroup (G=1) never reads case_group
    v.kwave = static_cast<const real*>(arena_.ptr(r_kwave_));
    v.cgo = static_cast<const real*>(arena_.ptr(r_cgo_));
    v.sinh2 = static_cast<const real*>(arena_.ptr(r_sinh2_));
    v.cloc = static_cast<const real*>(arena_.ptr(r_cloc_));
    v.cgo_div_cloc = static_cast<const real*>(arena_.ptr(r_ca_));
    v.spcsig = sp;
    v.sigpow = sp + t.msc;
    v.ecos = sp + 4 * t.msc;
    v.esin = sp + 4 * t.msc + t.mdc;
    v.geom = static_cast<const TTaskGeom*>(arena_.ptr(r_geom_[s]));
    v.tstate = static_cast<const TTaskState*>(arena_.ptr(r_tstate_[s]));
    v.slots = exec_.slots_ptr();
    v.npoint = np_;
    v.mdc = mdc_;
    v.msc = msc_;
    v.nbins = nb_;
    v.ntasks = static_cast<int32_t>(t.level_geom[s].size());
    v.sweep = s;
    v.slot_stride = exec_.slot_stride();
    v.slot_guard = exec_.slot_guard();
    v.spill = nullptr;
    return v;
  }
  void to_device(real* dst, const real* src, int32_t npoints) {
    const size_t nb = static_cast<size_t>(nb_);
    if constexpr (!LayoutPolicy::is_freq_fast) {
      std::memcpy(dst, src, static_cast<size_t>(npoints) * nb * sizeof(real));
    } else {
      const double t0 = now();
      for (int32_t k = 0; k < npoints; ++k)
        for (int32_t is = 0; is < msc_; ++is)
          for (int32_t id = 0; id < mdc_; ++id)
            dst[static_cast<size_t>(k) * nb + static_cast<size_t>(id * msc_ + is)] =
                src[static_cast<size_t>(k) * nb + static_cast<size_t>(is * mdc_ + id)];
      rep_.seconds_transpose += now() - t0;
      ++rep_.transposes;
      rep_.transpose_bytes += static_cast<uint64_t>(2) * static_cast<uint64_t>(npoints) * static_cast<uint64_t>(nb) * static_cast<uint64_t>(sizeof(real));
    }
  }
  void to_host(real* dst, const real* src, int32_t npoints) {
    const size_t nb = static_cast<size_t>(nb_);
    if constexpr (!LayoutPolicy::is_freq_fast) {
      std::memcpy(dst, src, static_cast<size_t>(npoints) * nb * sizeof(real));
    } else {
      const double t0 = now();
      for (int32_t k = 0; k < npoints; ++k)
        for (int32_t is = 0; is < msc_; ++is)
          for (int32_t id = 0; id < mdc_; ++id)
            dst[static_cast<size_t>(k) * nb + static_cast<size_t>(is * mdc_ + id)] =
                src[static_cast<size_t>(k) * nb + static_cast<size_t>(id * msc_ + is)];
      rep_.seconds_transpose += now() - t0;
      ++rep_.transposes;
      rep_.transpose_bytes += static_cast<uint64_t>(2) * static_cast<uint64_t>(npoints) * static_cast<uint64_t>(nb) * static_cast<uint64_t>(sizeof(real));
    }
  }

  TExecSpec s_;
  Arena arena_;
  CpuExecutor<PointFn, LayoutPolicy, ActiveFpProfile> exec_;
  int r_ac2_ = -1, r_ac1_ = -1, r_cols_ = -1, r_cases_ = -1, r_convhist_ = -1, r_convmask_ = -1;
  int r_kwave_ = -1, r_cgo_ = -1, r_sinh2_ = -1, r_cloc_ = -1, r_ca_ = -1, r_spec_ = -1;
  int r_geom_[4] = {-1, -1, -1, -1}, r_tstate_[4] = {-1, -1, -1, -1};
  int32_t cap_ = 0, np_ = 0, nb_ = 0, mdc_ = 0, msc_ = 0;
  unsigned long long* witness_ = nullptr;
  TParams last_params_{};
  bool params_synced_ = false;
  TExecReport rep_;
  bool created_ = false;
};

// Top-level layout dispatcher for CPU TExec (instantiates BOTH DirFast and FreqFast AOT).
class CpuTExec final : public TExec {
 public:
  const char* name() const override { return "cpu"; }
  bool create(const TExecSpec& spec, std::string* err) override {
    const std::string lay = spec.layout_freq ? std::string("freq") : (spec.layout.empty() ? std::string("dir") : spec.layout);
    if (lay == "dir") impl_.reset(new CpuTExecImpl<DirFast>());
    else if (lay == "freq") impl_.reset(new CpuTExecImpl<FreqFast>());
    else {
      if (err) *err = "cpu executor: unknown layout '" + lay + "' (dir | freq)";
      return false;
    }
    if (!impl_->create(spec, err)) {
      impl_.reset();
      return false;
    }
    return true;
  }
  bool upload_state(int32_t c, const real* a2, const real* a1, std::string* e) override {
    return impl_ ? impl_->upload_state(c, a2, a1, e) : not_created(e);
  }
  bool upload_cols(int32_t c, const real* cols, std::string* e) override {
    return impl_ ? impl_->upload_cols(c, cols, e) : not_created(e);
  }
  bool download_state(int32_t c, real* a2, real* a1, real* cols, std::string* e) override {
    return impl_ ? impl_->download_state(c, a2, a1, cols, e) : not_created(e);
  }
  bool set_active(const int32_t* slots, int32_t n, std::string* e, const int32_t* lid = nullptr) override {
    return impl_ ? impl_->set_active(slots, n, e, lid) : not_created(e);
  }
  int32_t active_count() const override { return impl_ ? impl_->active_count() : 0; }
  bool set_case_state(int32_t c, const CaseState& cs, bool rc, std::string* e) override {
    return impl_ ? impl_->set_case_state(c, cs, rc, e) : not_created(e);
  }
  bool get_case_state(int32_t c, CaseState* cs, std::string* e) override {
    return impl_ ? impl_->get_case_state(c, cs, e) : not_created(e);
  }
  bool reset_counters(std::string* e) override { return impl_ ? impl_->reset_counters(e) : not_created(e); }
  bool zero_cols(uint32_t colmask, std::string* e) override { return impl_ ? impl_->zero_cols(colmask, e) : not_created(e); }
  bool sweep(int s, const TParams& p, const int32_t* order, std::string* e) override {
    return impl_ ? impl_->sweep(s, p, order, e) : not_created(e);
  }
  bool sweep_batch(int s, const int32_t* order, std::string* e) override {
    return impl_ ? impl_->sweep_batch(s, order, e) : not_created(e);
  }
  bool moments(real* m, std::string* e) override { return impl_ ? impl_->moments(m, e) : not_created(e); }
  bool has_device_conv() const override { return true; }
  bool conv_begin(const ConvParams& cp, std::string* e) override { return impl_ ? impl_->conv_begin(cp, e) : not_created(e); }
  bool conv_step(const ConvParams& cp, int32_t iter, bool force_active, ConvCaseSummary* out, std::string* e) override {
    return impl_ ? impl_->conv_step(cp, iter, force_active, out, e) : not_created(e);
  }
  bool download_conv_del(int32_t c, real* dh, real* dt, std::string* e) override {
    return impl_ ? impl_->download_conv_del(c, dh, dt, e) : not_created(e);
  }
  bool copy_ac1(std::string* e) override { return impl_ ? impl_->copy_ac1(e) : not_created(e); }
  bool scatter(int32_t c, const int32_t* k, const real* sp, int32_t n, std::string* e) override {
    return impl_ ? impl_->scatter(c, k, sp, n, e) : not_created(e);
  }
  bool replay_task(const TTask& t, const TParams& p, real* a2, const real* a1, real* cols, real* slot, unsigned long long cnt[kTNumCounters],
                   std::string* e) override {
    return impl_ ? impl_->replay_task(t, p, a2, a1, cols, slot, cnt, e) : not_created(e);
  }
  void set_witness(unsigned long long* w) override {
    if (impl_) impl_->set_witness(w);
  }
  bool case_counters(int32_t c, unsigned long long out[kTNumCounters], FirstDiag* fd, std::string* e) override {
    return impl_ ? impl_->case_counters(c, out, fd, e) : not_created(e);
  }
  bool counters(unsigned long long out[kTNumCounters], std::string* e) override {
    return impl_ ? impl_->counters(out, e) : not_created(e);
  }
  TExecReport report() const override { return impl_ ? impl_->report() : TExecReport{}; }
  uint64_t launches() const override { return impl_ ? impl_->launches() : 0; }
  void destroy() override {
    if (impl_) impl_->destroy();
    impl_.reset();
  }

 private:
  static bool not_created(std::string* e) {
    if (e) *e = "cpu executor: not created";
    return false;
  }
  std::unique_ptr<TExec> impl_;
};

}  // namespace

std::unique_ptr<TExec> make_texec_cpu() { return std::unique_ptr<TExec>(new CpuTExec()); }

#if !defined(SWG_HAVE_CUDA)
std::unique_ptr<TExec> make_texec_cuda() { return nullptr; }
bool have_texec_cuda() { return false; }
#endif

}  // namespace swg
