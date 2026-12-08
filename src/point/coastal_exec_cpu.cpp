// CPU coastal executor: adapter over CpuExecutor<CoastalPointFn<DirFast>> (same structure as the transport
// adapter src/point/texec_cpu.cpp; DirFast, stationary only).
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>

#include "core/arena.h"
#include "core/executor.h"
#include "core/lane.h"
#include "phys/coastal_point.h"
#include "phys/transport_point.h"
#include "point/coastal_exec.h"

// SWG_COASTAL_MUTANTS = 1 only in the validation-only libraries swg_coastal_val / swg_coastal_val_prod
// (cmake/coastal_targets.cmake): they compile this file again with the gate-mutant arms of CoastalPointFn and
// define make_cexec_*_mut(). The release objects (swgcore, swgcore_prod -> libswg_host*.so) never contain them.
#ifndef SWG_COASTAL_MUTANTS
#define SWG_COASTAL_MUTANTS 0
#endif

namespace swg {

#if !SWG_COASTAL_MUTANTS
uint64_t coastal_budget_bytes(int32_t ncase, int32_t npoint, int32_t mdc, int32_t msc, int32_t nx, int32_t ws_reals, int32_t max_width) {
  const uint64_t base = transport_budget_bytes(ncase, npoint, mdc * msc, false);
  const uint64_t c = ncase > 0 ? static_cast<uint64_t>(ncase) : 1u;
  const uint64_t np = npoint > 0 ? static_cast<uint64_t>(npoint) : 0u;
  const uint64_t tables = np * (1u + 2u * static_cast<uint64_t>(msc > 0 ? msc : 0)) * sizeof(real) + 4096u;
  const uint64_t xcols = c * static_cast<uint64_t>(nx > 0 ? nx : 0) * np * sizeof(real) + c * kCNumCounters * 8u;
  const uint64_t slots = static_cast<uint64_t>(max_width > 0 ? max_width : 1) * c * static_cast<uint64_t>(ws_reals > 0 ? ws_reals : 0) * sizeof(real);
  return base + tables + xcols + slots;
}
#endif

namespace {

double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

void* host_alloc(uint64_t bytes, void*) {
  const uint64_t sz = bytes > 0 ? ((bytes + 255ull) / 256ull) * 256ull : 256ull;
  return std::aligned_alloc(256, static_cast<size_t>(sz));
}
void host_free(void* p, void*) { std::free(p); }

class CpuCExec final : public CExec {
 public:
  using L = DirFast;
  using PointFn = CoastalPointFn<L, ActiveFpProfile, SWG_COASTAL_MUTANTS != 0>;

  ~CpuCExec() override { destroy(); }
  const char* name() const override { return "cpu"; }

  bool create_coastal(const TExecSpec& spec, const CTables& ct, std::string* err) override {
    const double t0 = now();
    s_ = spec;
    ct_ = &ct;
    if (!spec.tab) return fail(err, "missing tables");
    if (!PointFn::kHasMutants && (ct.cp.mutant != kCMutNone || spec.tab->params.mutant != 0))
      return fail(err, "gate mutants are compiled out of this build (validation-only swg_coastal_val)");
    const TTables& t = *spec.tab;
    if (spec.ncase < 0) return fail(err, "negative ncase");
    if (spec.ac1 || spec.max_scatter != 0) return fail(err, "stationary runs only (no AC1, no boundary scatter)");
    const std::string lay = spec.layout_freq ? std::string("freq") : (spec.layout.empty() ? std::string("dir") : spec.layout);
    if (lay != "dir") return fail(err, "the coastal slice runs the dir layout only");
    np_ = t.npoint;
    nb_ = t.mdc * t.msc;
    mdc_ = t.mdc;
    msc_ = t.msc;
    cap_ = spec.ncase;
    nx_ = ct.cp.nx;

    UnifiedExecConfig ucfg;
    ucfg.executor = spec.executor.empty() ? "levels" : spec.executor;
    ucfg.mapping = "thread";
    ucfg.layout = L::name();
    ucfg.max_slots = spec.max_slots;
    ucfg.seed = spec.seed;
    ucfg.allow_zero_capacity = true;
    if (!exec_.init(cap_, t.exec_sched, ucfg, ct.ws_reals, kTSlotGuard, 0, spec.allow_unproven_dag, &arena_, err)) return false;

    uint64_t state_bytes = 0, cols_bytes = 0, tbl_bytes = 0, spec_bytes = 0, cs_bytes = 0, dep_bytes = 0, sbot_bytes = 0, af_bytes = 0, x_bytes = 0,
             cc_bytes = 0;
    const int64_t cap_alloc = cap_ > 0 ? cap_ : 1;
    const int64_t rsz = static_cast<int64_t>(sizeof(real));
    if (!region_bytes(static_cast<int64_t>(cap_) * np_, static_cast<int64_t>(nb_) * rsz, "AC2", &state_bytes, err) ||
        !region_bytes(static_cast<int64_t>(cap_) * kNumCols, static_cast<int64_t>(np_) * rsz, "columns", &cols_bytes, err) ||
        !region_bytes(np_, static_cast<int64_t>(t.msc) * rsz, "wave tables", &tbl_bytes, err) ||
        !region_bytes(static_cast<int64_t>(4) * t.msc + static_cast<int64_t>(2) * t.mdc, rsz, "spectral tables", &spec_bytes, err) ||
        !region_bytes(cap_alloc, static_cast<int64_t>(sizeof(CaseState)), "CaseState", &cs_bytes, err) ||
        !region_bytes(np_, rsz, "DEP2", &dep_bytes, err) ||
        !region_bytes(static_cast<int64_t>(ct.sbot.size()), static_cast<int64_t>(sizeof(SbotEntry)), "SBOT", &sbot_bytes, err) ||
        !region_bytes(static_cast<int64_t>(ct.af11.size()), rsz, "AF11", &af_bytes, err) ||
        !region_bytes(static_cast<int64_t>(cap_) * nx_, static_cast<int64_t>(np_) * rsz, "ADDDIS columns", &x_bytes, err) ||
        !region_bytes(cap_alloc, static_cast<int64_t>(kCNumCounters * sizeof(unsigned long long)), "coastal counters", &cc_bytes, err))
      return false;

    r_ac2_ = arena_.reserve("AC2 [B][k][is][id]", state_bytes);
    r_cols_ = arena_.reserve("columns [B][6][k]", cols_bytes);
    r_cases_ = arena_.reserve("CaseState [B]", cs_bytes);
    r_kwave_ = arena_.reserve("KWAVE [k][is]", tbl_bytes);
    r_cgo_ = arena_.reserve("CGO [k][is]", tbl_bytes);
    r_sinh2_ = arena_.reserve("SINH2 [k][is]", tbl_bytes);
    r_spec_ = arena_.reserve("spectral tables", spec_bytes);
    for (int s = 0; s < 4; ++s) {
      r_geom_[s] = arena_.reserve("task geom sweep " + std::to_string(s + 1), t.level_geom[s].size() * sizeof(TTaskGeom));
      r_tstate_[s] = arena_.reserve("task state sweep " + std::to_string(s + 1), t.level_state[s].size() * sizeof(TTaskState));
    }
    r_dep_ = arena_.reserve("DEP2 [k]", dep_bytes);
    r_sbot_ = arena_.reserve("SBOT [k][is]", sbot_bytes);
    r_af_ = arena_.reserve("AF11 [is]", af_bytes);
    r_x_ = arena_.reserve("ADDDIS columns [B][nx][k]", x_bytes);
    r_cc_ = arena_.reserve("coastal counters [B]", cc_bytes);

    if (!arena_.admit(spec.budget_bytes, err)) return false;
    if (!arena_.commit(host_alloc, host_free, nullptr, err)) return false;
    exec_.post_commit(&arena_, kTCanaryBits);
    const double t1 = now();
    rep_.seconds_arena = t1 - t0;

    if (tbl_bytes > 0) {
      std::memcpy(arena_.ptr(r_kwave_), t.kwave.data(), tbl_bytes);
      std::memcpy(arena_.ptr(r_cgo_), t.cgo.data(), tbl_bytes);
      std::memcpy(arena_.ptr(r_sinh2_), t.sinh2.data(), tbl_bytes);
    }
    real* sp = static_cast<real*>(arena_.ptr(r_spec_));
    std::memcpy(sp, spec.spcsig, static_cast<size_t>(t.msc) * sizeof(real));
    std::memcpy(sp + t.msc, t.sigpow.data(), static_cast<size_t>(3 * t.msc) * sizeof(real));
    std::memcpy(sp + 4 * t.msc, t.ecos.data(), static_cast<size_t>(t.mdc) * sizeof(real));
    std::memcpy(sp + 4 * t.msc + t.mdc, t.esin.data(), static_cast<size_t>(t.mdc) * sizeof(real));
    for (int s = 0; s < 4; ++s) {
      if (!t.level_geom[s].empty())
        std::memcpy(arena_.ptr(r_geom_[s]), t.level_geom[s].data(), t.level_geom[s].size() * sizeof(TTaskGeom));
      if (!t.level_state[s].empty())
        std::memcpy(arena_.ptr(r_tstate_[s]), t.level_state[s].data(), t.level_state[s].size() * sizeof(TTaskState));
    }
    if (dep_bytes) std::memcpy(arena_.ptr(r_dep_), ct.dep2.data(), dep_bytes);
    if (sbot_bytes) std::memcpy(arena_.ptr(r_sbot_), ct.sbot.data(), sbot_bytes);
    if (af_bytes) std::memcpy(arena_.ptr(r_af_), ct.af11.data(), af_bytes);
    CaseState* cs = static_cast<CaseState*>(arena_.ptr(r_cases_));
    for (int32_t c = 0; c < cap_alloc; ++c) {
      cs[c] = CaseState{};
      cs[c].logical_id = c;
      cs[c].resident_slot = c;
      cs[c].params = t.params;
      cs[c].predictor = t.params.predictor;
      cs[c].first_diag_packed = kNoDiagPacked;
    }
    if (state_bytes > 0) std::memset(arena_.ptr(r_ac2_), 0, state_bytes);
    if (cols_bytes > 0) std::memset(arena_.ptr(r_cols_), 0, cols_bytes);
    if (x_bytes > 0) std::memset(arena_.ptr(r_x_), 0, x_bytes);
    std::memset(arena_.ptr(r_cc_), 0, cc_bytes);
    params_synced_ = false;
    rep_.seconds_upload = now() - t1;
    rep_.device = "host";
    created_ = true;
    return true;
  }

  bool upload_state(int32_t icase, const real* ac2, const real* ac1, std::string* err) override {
    if (!check_case(icase, err)) return false;
    if (ac1) return fail(err, "AC1 is not resident");
    const size_t n = static_cast<size_t>(np_) * static_cast<size_t>(nb_);
    if (ac2) std::memcpy(static_cast<real*>(arena_.ptr(r_ac2_)) + static_cast<size_t>(icase) * n, ac2, n * sizeof(real));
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
    if (ac1) return fail(err, "AC1 is not resident");
    const size_t n = static_cast<size_t>(np_) * static_cast<size_t>(nb_);
    if (ac2) std::memcpy(ac2, static_cast<real*>(arena_.ptr(r_ac2_)) + static_cast<size_t>(icase) * n, n * sizeof(real));
    const size_t nc = static_cast<size_t>(kNumCols) * static_cast<size_t>(np_);
    if (cols) std::memcpy(cols, static_cast<real*>(arena_.ptr(r_cols_)) + static_cast<size_t>(icase) * nc, nc * sizeof(real));
    return true;
  }
  bool download_xcols(int32_t icase, real* xcols, std::string* err) override {
    if (!check_case(icase, err)) return false;
    const size_t n = static_cast<size_t>(nx_) * static_cast<size_t>(np_);
    if (n) std::memcpy(xcols, static_cast<real*>(arena_.ptr(r_x_)) + static_cast<size_t>(icase) * n, n * sizeof(real));
    return true;
  }
  bool upload_xcols(int32_t icase, const real* xcols, std::string* err) override {
    if (!check_case(icase, err)) return false;
    const size_t n = static_cast<size_t>(nx_) * static_cast<size_t>(np_);
    if (n) std::memcpy(static_cast<real*>(arena_.ptr(r_x_)) + static_cast<size_t>(icase) * n, xcols, n * sizeof(real));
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
    CaseState& dst = static_cast<CaseState*>(arena_.ptr(r_cases_))[icase];
    const unsigned long long saved_diag = dst.first_diag_packed;
    unsigned long long saved_cnt[kTNumCounters];
    std::memcpy(saved_cnt, dst.counters, sizeof(saved_cnt));
    dst = cs_in;
    if (reset_cnt) {
      dst.first_diag_packed = kNoDiagPacked;
      std::memset(dst.counters, 0, sizeof(dst.counters));
      std::memset(ccnt(icase), 0, kCNumCounters * sizeof(unsigned long long));
    } else {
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
      std::memset(ccnt(c), 0, kCNumCounters * sizeof(unsigned long long));
    }
    return true;
  }
  // SWCOMP (swancom1.ftn:1495-1529): the zero list incl. every ADDDIS column, for the active cases
  bool zero_cols(uint32_t colmask, std::string* err) override {
    if (!created_) return fail(err, "not created");
    const int32_t nact = exec_.nactive();
    if (nact == 0) return true;
    real* cols = static_cast<real*>(arena_.ptr(r_cols_));
    real* xc = static_cast<real*>(arena_.ptr(r_x_));
    const int32_t* act = exec_.active_cases();
    for (int32_t i = 0; i < nact; ++i) {
      const int32_t c = act[i];
      for (int32_t j = 0; j < kNumCols; ++j)
        if ((colmask >> j) & 1u)
          std::memset(cols + (static_cast<size_t>(c) * kNumCols + static_cast<size_t>(j)) * static_cast<size_t>(np_), 0,
                      static_cast<size_t>(np_) * sizeof(real));
      if (nx_ > 0)
        std::memset(xc + static_cast<size_t>(c) * static_cast<size_t>(nx_) * static_cast<size_t>(np_), 0,
                    static_cast<size_t>(nx_) * static_cast<size_t>(np_) * sizeof(real));
    }
    ++rep_.aux_launches;
    return true;
  }
  bool sweep(int s, const TParams& p, const int32_t* order, std::string* err) override {
    if (!created_) return fail(err, "not created");
    if (!PointFn::kHasMutants && p.mutant != 0) return fail(err, "gate mutants are compiled out of this build");
    if (s < 0 || s >= 4) return fail(err, "sweep out of range");
    const int32_t nact = exec_.nactive();
    if (nact == 0) return true;
    if (!params_synced_ || std::memcmp(&p, &last_params_, sizeof(TParams)) != 0) {
      CaseState* cs = static_cast<CaseState*>(arena_.ptr(r_cases_));
      const int32_t* act = exec_.active_cases();
      for (int32_t i = 0; i < nact; ++i) {
        cs[act[i]].params = p;
        cs[act[i]].predictor = p.predictor;
      }
      last_params_ = p;
      params_synced_ = true;
    }
    return sweep_batch(s, order, err);
  }
  bool sweep_batch(int s, const int32_t* order, std::string* err) override {
    if (!created_) return fail(err, "not created");
    if (s < 0 || s >= 4) return fail(err, "sweep out of range");
    if (exec_.nactive() == 0) return true;
    const CViews v = views(s);
    SerialLane lane;
    UnifiedSweepStats st;
    if (!exec_.run_sweep(s, v, order, false, &st, lane, err)) return false;
    rep_.launches += static_cast<uint64_t>(st.launches);
    return true;
  }
  bool moments(real* m, std::string* err) override {
    if (!created_) return fail(err, "not created");
    if (cap_ == 0) return true;
    const real* ac2 = static_cast<const real*>(arena_.ptr(r_ac2_));
    const real* spcsig = static_cast<const real*>(arena_.ptr(r_spec_));
    const size_t n = static_cast<size_t>(cap_) * static_cast<size_t>(np_);
    for (size_t i = 0; i < n; ++i)
      transport_moments(TBinView<const real, L>{ac2 + i * static_cast<size_t>(nb_), mdc_, msc_}, spcsig, mdc_, msc_, &m[2 * i], &m[2 * i + 1]);
    ++rep_.aux_launches;
    ++rep_.d2h_transfers;
    ++rep_.conv_d2h_transfers;
    rep_.d2h_bytes += n * 2 * sizeof(real);
    rep_.conv_d2h_bytes += n * 2 * sizeof(real);
    return true;
  }
  bool copy_ac1(std::string* err) override { return fail(err, "AC1 is not resident (stationary coastal slice)"); }
  bool scatter(int32_t, const int32_t*, const real*, int32_t, std::string* err) override {
    return fail(err, "no boundary scatter in the stationary coastal slice");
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
  bool coastal_counters(int32_t icase, unsigned long long out[kCNumCounters], std::string* err) override {
    if (!created_) return fail(err, "not created");
    std::memset(out, 0, kCNumCounters * sizeof(unsigned long long));
    for (int32_t c = 0; c < cap_; ++c) {
      if (icase >= 0 && c != icase) continue;
      for (int32_t i = 0; i < kCNumCounters; ++i) out[i] += ccnt(c)[i];
    }
    return true;
  }
  bool replay_coastal(const TTask& t, const TParams& p, real* ac2, real* cols, real* xcols, real* slot, unsigned long long cnt[kTNumCounters],
                      unsigned long long cc_out[kCNumCounters], std::string* err) override {
    if (!created_) return fail(err, "not created");
    if (!PointFn::kHasMutants && p.mutant != 0) return fail(err, "gate mutants are compiled out of this build");
    if (cap_ < 1) return fail(err, "replay requires ncase >= 1");
    real* d2 = static_cast<real*>(arena_.ptr(r_ac2_));
    real* dc = static_cast<real*>(arena_.ptr(r_cols_));
    real* dx = static_cast<real*>(arena_.ptr(r_x_));
    const size_t nb = static_cast<size_t>(nb_), np = static_cast<size_t>(np_);
    for (int i = 0; i < 7; ++i) {
      if (t.k[i] < 1 || t.k[i] > np_) continue;
      std::memcpy(d2 + static_cast<size_t>(t.k[i] - 1) * nb, ac2 + static_cast<size_t>(t.k[i] - 1) * nb, nb * sizeof(real));
    }
    const size_t k0 = static_cast<size_t>(t.k[0] - 1);
    for (int32_t c = 0; c < kNumCols; ++c) dc[static_cast<size_t>(c) * np + k0] = cols[static_cast<size_t>(c) * np + k0];
    for (int32_t x = 0; x < nx_; ++x) dx[static_cast<size_t>(x) * np + k0] = xcols[static_cast<size_t>(x) * np + k0];
    const TTaskGeom tg = task_geom_of(t);
    const TTaskState ts = task_state_of(t);
    CaseState* cs = static_cast<CaseState*>(arena_.ptr(r_cases_));
    cs[0] = CaseState{};
    cs[0].params = p;
    cs[0].predictor = p.predictor;
    cs[0].first_diag_packed = kNoDiagPacked;
    std::memset(ccnt(0), 0, kCNumCounters * sizeof(unsigned long long));
    params_synced_ = false;
    CViews v = views(0);
    v.geom = &tg;
    v.tstate = &ts;
    v.ntasks = 1;
    const CaseHandle ch{0, 0, 0};
    const TaskHandle th{0, tg.rank, 0};
    if (witness_) {
      WitnessLane lane;
      lane.w = witness_;
      lane.barrier_err_slot = kCNumWitness;
      exec_.run_single_task(v, ch, th, lane);
    } else {
      SerialLane lane;
      exec_.run_single_task(v, ch, th, lane);
    }
    std::memcpy(cnt, cs[0].counters, kTNumCounters * sizeof(unsigned long long));
    std::memcpy(cc_out, ccnt(0), kCNumCounters * sizeof(unsigned long long));
    std::memcpy(ac2 + k0 * nb, d2 + k0 * nb, nb * sizeof(real));
    for (int32_t c = 0; c < kNumCols; ++c) cols[static_cast<size_t>(c) * np + k0] = dc[static_cast<size_t>(c) * np + k0];
    for (int32_t x = 0; x < nx_; ++x) xcols[static_cast<size_t>(x) * np + k0] = dx[static_cast<size_t>(x) * np + k0];
    const real* ws = exec_.slots_ptr() + exec_.slot_guard();
    std::memcpy(slot, ws, static_cast<size_t>(exec_.slot_stride() - 2 * exec_.slot_guard()) * sizeof(real));
    return true;
  }
  void set_witness(unsigned long long* w) override { witness_ = w; }
  int32_t slot_reals() const override { return created_ ? exec_.slot_stride() - 2 * exec_.slot_guard() : 0; }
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
    if (err) *err = std::string("cpu coastal executor: ") + m;
    return false;
  }
  bool check_case(int32_t icase, std::string* err) const {
    if (!created_) return fail(err, "not created");
    if (icase < 0 || icase >= cap_) return fail(err, "case index out of range");
    return true;
  }
  unsigned long long* ccnt(int32_t c) const { return static_cast<unsigned long long*>(arena_.ptr(r_cc_)) + static_cast<size_t>(c) * kCNumCounters; }
  CViews views(int s) const {
    const TTables& t = *s_.tab;
    const real* sp = static_cast<const real*>(arena_.ptr(r_spec_));
    CViews v{};
    v.ac2 = cap_ > 0 ? static_cast<real*>(arena_.ptr(r_ac2_)) : nullptr;
    v.ac1 = nullptr;
    v.cols = cap_ > 0 ? static_cast<real*>(arena_.ptr(r_cols_)) : nullptr;
    v.cases = static_cast<CaseState*>(arena_.ptr(r_cases_));
    v.case_group = nullptr;
    v.kwave = static_cast<const real*>(arena_.ptr(r_kwave_));
    v.cgo = static_cast<const real*>(arena_.ptr(r_cgo_));
    v.sinh2 = static_cast<const real*>(arena_.ptr(r_sinh2_));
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
    v.cp = ct_->cp;
    v.dep2 = static_cast<const real*>(arena_.ptr(r_dep_));
    v.sbot = static_cast<const SbotEntry*>(arena_.ptr(r_sbot_));
    v.af11 = static_cast<const real*>(arena_.ptr(r_af_));
    v.xcols = static_cast<real*>(arena_.ptr(r_x_));
    v.ccnt = static_cast<unsigned long long*>(arena_.ptr(r_cc_));
    return v;
  }

  TExecSpec s_;
  const CTables* ct_ = nullptr;
  Arena arena_;
  CpuExecutor<PointFn, L, ActiveFpProfile> exec_;
  int r_ac2_ = -1, r_cols_ = -1, r_cases_ = -1, r_kwave_ = -1, r_cgo_ = -1, r_sinh2_ = -1, r_spec_ = -1;
  int r_geom_[4] = {-1, -1, -1, -1}, r_tstate_[4] = {-1, -1, -1, -1};
  int r_dep_ = -1, r_sbot_ = -1, r_af_ = -1, r_x_ = -1, r_cc_ = -1;
  int32_t cap_ = 0, np_ = 0, nb_ = 0, mdc_ = 0, msc_ = 0, nx_ = 0;
  unsigned long long* witness_ = nullptr;
  TParams last_params_{};
  bool params_synced_ = false;
  TExecReport rep_;
  bool created_ = false;
};

}  // namespace

#if SWG_COASTAL_MUTANTS
std::unique_ptr<CExec> make_cexec_cpu_mut() { return std::unique_ptr<CExec>(new CpuCExec()); }
#if !defined(SWG_HAVE_CUDA)
std::unique_ptr<CExec> make_cexec_cuda_mut() { return nullptr; }
#endif
#else
std::unique_ptr<CExec> make_cexec_cpu() { return std::unique_ptr<CExec>(new CpuCExec()); }

#if !defined(SWG_HAVE_CUDA)
std::unique_ptr<CExec> make_cexec_cuda() { return nullptr; }
#endif
#endif

}  // namespace swg
