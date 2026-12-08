// CPU executor of the windcap slice: thin adapter over CpuExecutor<WindCapPointFn<DirFast, ActiveFpProfile>>
// (pattern of point/texec_cpu.cpp), plus the slice's shared host helpers.
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "core/arena.h"
#include "core/executor.h"
#include "core/lane.h"
#include "phys/windcap_point.h"
#include "point/tpoint.h"
#include "point/windcap_capture.h"
#include "point/windcap_exec.h"

namespace swg {

bool windcap_check_uncovered(const unsigned long long cnt[kWNumCounters], std::string* err) {
  for (int32_t i = 0; i < kTNumUncovered; ++i) {
    bool covered = false;
    for (int32_t j = 0; j < kWNumCoveredTransportArms; ++j) covered = covered || kWCoveredTransportArms[j] == kTUncovered[i];
    if (!covered && cnt[kTUncovered[i]] != 0) {
      if (err)
        *err = std::string("windcap solve: an arm without an oracle fixture was taken (") + windcap_counter_name(kTUncovered[i]) + ": " +
               std::to_string(cnt[kTUncovered[i]]) + " events); the result is not kept";
      return false;
    }
  }
  for (int32_t i = 0; i < kWNumUncovered; ++i)
    if (cnt[kWUncovered[i]] != 0) {
      if (err)
        *err = std::string("windcap solve: an arm without an oracle fixture was taken (") + windcap_counter_name(kWUncovered[i]) + ": " +
               std::to_string(cnt[kWUncovered[i]]) + " events); the result is not kept";
      return false;
    }
  return true;
}

uint64_t windcap_budget_bytes(int32_t ncase, int32_t npoint, int32_t mdc, int32_t msc) {
  const uint64_t base = transport_budget_bytes(ncase, npoint, mdc * msc, false);
  const uint64_t np = static_cast<uint64_t>(npoint > 0 ? npoint : 0);
  const uint64_t extra_cols = static_cast<uint64_t>(ncase > 0 ? ncase : 0) * static_cast<uint64_t>(kWMaxExtraCols) * np * sizeof(real);
  const uint64_t tables = np * (sizeof(WPoint) + static_cast<uint64_t>(mdc + 3 * msc + 2) * sizeof(real));
  return base + extra_cols + tables;
}

namespace {

double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
void* host_alloc(uint64_t bytes, void*) {
  const uint64_t sz = bytes > 0 ? ((bytes + 255ull) / 256ull) * 256ull : 256ull;
  return std::aligned_alloc(256, static_cast<size_t>(sz));
}
void host_free(void* p, void*) { std::free(p); }

class CpuWExec final : public WExec {
 public:
  using L = DirFast;
  using PointFn = WindCapPointFn<L, ActiveFpProfile, math::DefaultProfile, false>;
  using CapFn = WindCapPointFn<L, ActiveFpProfile, math::DefaultProfile, true>;

  ~CpuWExec() override { destroy(); }
  const char* name() const override { return "cpu"; }

  bool wcreate(const TExecSpec& spec, const WTables* wt, const WExecOptions& opt, std::string* err) override {
    const double t0 = now();
    s_ = spec;
    wt_ = wt;
    opt_ = opt;
    if (!wt || spec.tab != &wt->t) return fail(err, "TExecSpec::tab must be the WTables' transport tables");
    if (spec.ac1) return fail(err, "nonstationary (AC1) is not admitted for this slice");
    const std::string lay = spec.layout_freq ? std::string("freq") : (spec.layout.empty() ? std::string("dir") : spec.layout);
    if (lay != "dir") return fail(err, "layout must be dir");
    const TTables& t = wt->t;
    if (spec.ncase < 0) return fail(err, "negative ncase");
    np_ = t.npoint;
    nb_ = t.mdc * t.msc;
    mdc_ = t.mdc;
    msc_ = t.msc;
    cap_ = spec.ncase;
    UnifiedExecConfig ucfg;
    ucfg.executor = spec.executor.empty() ? "levels" : spec.executor;
    ucfg.mapping = "thread";
    ucfg.layout = L::name();
    ucfg.max_slots = spec.max_slots;
    ucfg.seed = spec.seed;
    ucfg.allow_zero_capacity = true;
    if (!exec_.init(cap_, t.exec_sched, ucfg, windcap_workspace(t.mdc, t.msc), kTSlotGuard, 0, spec.allow_unproven_dag, &arena_, err)) return false;

    const int64_t rsz = static_cast<int64_t>(sizeof(real));
    const int64_t cap_alloc = cap_ > 0 ? cap_ : 1;
    uint64_t state_b = 0, cols_b = 0, tbl_b = 0, spec_b = 0, cs_b = 0, wpt_b = 0, dd_b = 0, pt_b = 0, capb = 0;
    if (!region_bytes(static_cast<int64_t>(cap_) * np_, static_cast<int64_t>(nb_) * rsz, "AC2", &state_b, err) ||
        !region_bytes(static_cast<int64_t>(cap_) * kWNumCols, static_cast<int64_t>(np_) * rsz, "columns", &cols_b, err) ||
        !region_bytes(np_, static_cast<int64_t>(t.msc) * rsz, "wave tables", &tbl_b, err) ||
        !region_bytes(static_cast<int64_t>(7) * t.msc + static_cast<int64_t>(2) * t.mdc, rsz, "spectral tables", &spec_b, err) ||
        !region_bytes(cap_alloc, static_cast<int64_t>(sizeof(WCaseState)), "WCaseState", &cs_b, err) ||
        !region_bytes(np_, static_cast<int64_t>(sizeof(WPoint)), "WPoint", &wpt_b, err) ||
        !region_bytes(np_, static_cast<int64_t>(t.mdc) * rsz, "DIRDIS", &dd_b, err) || !region_bytes(np_, rsz, "COSLAT", &pt_b, err) ||
        !region_bytes(opt.capture ? wcap_buffer_reals(nb_) : 1, rsz, "capture", &capb, err))
      return false;
    r_ac2_ = arena_.reserve("AC2 [B][k][is][id]", state_b);
    r_cols_ = arena_.reserve("columns [B][6+23][k]", cols_b);
    r_cases_ = arena_.reserve("WCaseState [B]", cs_b);
    r_kwave_ = arena_.reserve("KWAVE [k][is]", tbl_b);
    r_cgo_ = arena_.reserve("CGO [k][is]", tbl_b);
    r_sinh2_ = arena_.reserve("SINH2 [k][is]", tbl_b);
    r_fzh_ = arena_.reserve("frozen P/2 [k][is]", tbl_b);
    r_fzp_ = arena_.reserve("frozen (FAC2/SIG)**(P/2-1) [k][is]", tbl_b);
    r_fzf_ = arena_.reserve("frozen FAC2 [k][is]", tbl_b);
    r_spec_ = arena_.reserve("spectral tables", spec_b);
    r_wpt_ = arena_.reserve("WPoint [k]", wpt_b);
    r_dirdis_ = arena_.reserve("DIRDIS [k][id]", dd_b);
    r_coslat_ = arena_.reserve("COSLAT [k]", pt_b);
    r_tanlat_ = arena_.reserve("TANLAT [k]", pt_b);
    r_cap_ = arena_.reserve("V0 capture", capb);
    for (int s = 0; s < 4; ++s) {
      r_geom_[s] = arena_.reserve("task geom sweep " + std::to_string(s + 1), t.level_geom[s].size() * sizeof(TTaskGeom));
      r_tstate_[s] = arena_.reserve("task state sweep " + std::to_string(s + 1), t.level_state[s].size() * sizeof(TTaskState));
    }
    if (!arena_.admit(spec.budget_bytes, err)) return false;
    if (!arena_.commit(host_alloc, host_free, nullptr, err)) return false;
    exec_.post_commit(&arena_, kTCanaryBits);
    const double t1 = now();
    rep_.seconds_arena = t1 - t0;

    auto put = [&](int r, const void* src, uint64_t bytes) {
      if (bytes > 0 && src) std::memcpy(arena_.ptr(r), src, bytes);
    };
    put(r_kwave_, t.kwave.data(), tbl_b);
    put(r_cgo_, t.cgo.data(), tbl_b);
    put(r_sinh2_, t.sinh2.data(), tbl_b);
    put(r_fzh_, wt->fz_halfp.data(), tbl_b);
    put(r_fzp_, wt->fz_f2pow.data(), tbl_b);
    put(r_fzf_, wt->fz_fac2.data(), tbl_b);
    real* sp = static_cast<real*>(arena_.ptr(r_spec_));
    std::memcpy(sp, spec.spcsig, static_cast<size_t>(t.msc) * sizeof(real));
    std::memcpy(sp + t.msc, wt->sigpow6.data(), static_cast<size_t>(6 * t.msc) * sizeof(real));
    std::memcpy(sp + 7 * t.msc, t.ecos.data(), static_cast<size_t>(t.mdc) * sizeof(real));
    std::memcpy(sp + 7 * t.msc + t.mdc, t.esin.data(), static_cast<size_t>(t.mdc) * sizeof(real));
    put(r_wpt_, wt->wpt.data(), wpt_b);
    put(r_dirdis_, wt->dirdis.data(), dd_b);
    if (!wt->coslat.empty()) {
      put(r_coslat_, wt->coslat.data(), pt_b);
      put(r_tanlat_, wt->tanlat.data(), pt_b);
    } else {
      std::memset(arena_.ptr(r_coslat_), 0, pt_b);
      std::memset(arena_.ptr(r_tanlat_), 0, pt_b);
    }
    for (int s = 0; s < 4; ++s) {
      put(r_geom_[s], t.level_geom[s].data(), t.level_geom[s].size() * sizeof(TTaskGeom));
      put(r_tstate_[s], t.level_state[s].data(), t.level_state[s].size() * sizeof(TTaskState));
    }
    WCaseState* cs = cases();
    for (int32_t c = 0; c < cap_alloc; ++c) {
      cs[c] = WCaseState{};
      cs[c].logical_id = c;
      cs[c].resident_slot = c;
      cs[c].params = t.params;
      cs[c].wp = wt->base;
      cs[c].first_diag_packed = kNoDiagPacked;
    }
    if (state_b > 0) std::memset(arena_.ptr(r_ac2_), 0, state_b);
    if (cols_b > 0) std::memset(arena_.ptr(r_cols_), 0, cols_b);
    synced_ = false;
    rep_.seconds_upload = now() - t1;
    rep_.device = "host";
    created_ = true;
    return true;
  }

  void set_options(const WExecOptions& o) override {
    opt_.canary = o.canary;
    opt_.frozen_p = o.frozen_p;
    synced_ = false;
  }

  bool upload_state(int32_t icase, const real* ac2, const real* ac1, std::string* err) override {
    if (!check_case(icase, err)) return false;
    if (ac1) return fail(err, "AC1 is not resident");
    if (ac2) std::memcpy(ac2_case(icase), ac2, state_case_bytes());
    return true;
  }
  bool upload_wcols(int32_t icase, const real* cols, std::string* err) override {
    if (!check_case(icase, err)) return false;
    std::memcpy(cols_case(icase), cols, wcols_case_bytes());
    return true;
  }
  bool download_wcols(int32_t icase, real* cols, std::string* err) override {
    if (!check_case(icase, err)) return false;
    std::memcpy(cols, cols_case(icase), wcols_case_bytes());
    return true;
  }
  bool download_state(int32_t icase, real* ac2, real* ac1, real* cols, std::string* err) override {
    if (!check_case(icase, err)) return false;
    if (ac1) return fail(err, "AC1 is not resident");
    if (ac2) std::memcpy(ac2, ac2_case(icase), state_case_bytes());
    if (cols) std::memcpy(cols, cols_case(icase), static_cast<size_t>(kNumCols) * static_cast<size_t>(np_) * sizeof(real));
    return true;
  }
  bool set_active(const int32_t* slots, int32_t n, std::string* err, const int32_t* logical_ids = nullptr) override {
    if (!created_) return fail(err, "not created");
    if (!exec_.set_active(slots, n, err, logical_ids)) return false;
    synced_ = false;
    return true;
  }
  int32_t active_count() const override { return created_ ? exec_.nactive() : 0; }
  bool reset_counters(std::string* err) override {
    if (!created_) return fail(err, "not created");
    for (int32_t c = 0; c < cap_; ++c) {
      cases()[c].first_diag_packed = kNoDiagPacked;
      std::memset(cases()[c].counters, 0, sizeof(cases()[c].counters));
    }
    return true;
  }
  bool zero_cols(uint32_t colmask, std::string* err) override {
    if (!created_) return fail(err, "not created");
    const int32_t nact = exec_.nactive();
    const int32_t* act = exec_.active_cases();
    for (int32_t i = 0; i < nact; ++i) {
      real* cc = cols_case(act[i]);
      for (int32_t j = 0; j < kWNumCols; ++j) {
        const bool z = j < kNumCols ? ((colmask >> j) & 1u) != 0 : ((wt_->extra_zero >> (j - kNumCols)) & 1u) != 0;
        if (z) std::memset(cc + static_cast<size_t>(j) * static_cast<size_t>(np_), 0, static_cast<size_t>(np_) * sizeof(real));
      }
    }
    ++rep_.aux_launches;
    return true;
  }
  bool sweep(int s, const TParams& p, const int32_t* order, std::string* err) override {
    if (!created_) return fail(err, "not created");
    if (s < 0 || s >= 4) return fail(err, "sweep out of range");
    const int32_t nact = exec_.nactive();
    if (nact == 0) return true;
    if (!synced_ || std::memcmp(&p, &last_p_, sizeof(TParams)) != 0) {
      const WParams wp = windcap_iter_params(*wt_, p.predictor != 0, opt_.canary, opt_.frozen_p);
      const int32_t* act = exec_.active_cases();
      for (int32_t i = 0; i < nact; ++i) {
        WCaseState& c = cases()[act[i]];
        c.params = p;
        c.predictor = p.predictor;
        c.wp = wp;
      }
      last_p_ = p;
      synced_ = true;
    }
    return sweep_batch(s, order, err);
  }
  bool sweep_batch(int s, const int32_t* order, std::string* err) override {
    if (!created_) return fail(err, "not created");
    if (exec_.nactive() == 0) return true;
    const WViews v = views(s);
    SerialLane lane;
    UnifiedSweepStats st;
    if (!exec_.run_sweep(s, v, order, false, &st, lane, err)) return false;
    rep_.launches += static_cast<uint64_t>(st.launches);
    return true;
  }
  bool moments(real* m, std::string* err) override {
    if (!created_) return fail(err, "not created");
    const real* ac2 = static_cast<const real*>(arena_.ptr(r_ac2_));
    const real* spcsig = static_cast<const real*>(arena_.ptr(r_spec_));
    const size_t n = static_cast<size_t>(cap_) * static_cast<size_t>(np_);
    for (size_t i = 0; i < n; ++i)
      phys::transport_moments(BinView<const real, L>{ac2 + i * static_cast<size_t>(nb_), mdc_, msc_}, spcsig, mdc_, msc_, &m[2 * i], &m[2 * i + 1]);
    ++rep_.aux_launches;
    ++rep_.d2h_transfers;
    ++rep_.conv_d2h_transfers;
    rep_.d2h_bytes += n * 2 * sizeof(real);
    rep_.conv_d2h_bytes += n * 2 * sizeof(real);
    return true;
  }
  bool case_counters(int32_t icase, unsigned long long out[kTNumCounters], FirstDiag* fd, std::string* err) override {
    if (!check_case(icase, err)) return false;
    if (out) std::memcpy(out, cases()[icase].counters, kTNumCounters * sizeof(unsigned long long));
    if (fd) *fd = unpack_first_diag(cases()[icase].first_diag_packed);
    return true;
  }
  bool counters(unsigned long long out[kTNumCounters], std::string* err) override {
    unsigned long long w[kWNumCounters];
    if (!wcounters(w, err)) return false;
    std::memcpy(out, w, kTNumCounters * sizeof(unsigned long long));
    return true;
  }
  bool wcounters(unsigned long long out[kWNumCounters], std::string* err) override {
    if (!created_) return fail(err, "not created");
    std::memset(out, 0, kWNumCounters * sizeof(unsigned long long));
    for (int32_t c = 0; c < cap_; ++c)
      for (int32_t i = 0; i < kWNumCounters; ++i) out[i] += cases()[c].counters[i];
    return true;
  }
  bool wcase_counters(int32_t icase, unsigned long long out[kWNumCounters], std::string* err) override {
    if (!check_case(icase, err)) return false;
    std::memcpy(out, cases()[icase].counters, kWNumCounters * sizeof(unsigned long long));
    return true;
  }

  bool wreplay(int s, const TTask& t, bool iter1, real* ac2, real* cols, WCaptureHost* caph, unsigned long long cnt[kWNumCounters],
               std::string* err) override {
    if (!created_) return fail(err, "not created");
    if (cap_ < 1) return fail(err, "wreplay requires ncase >= 1");
    if (!opt_.capture) return fail(err, "created without capture");
    const size_t nb = static_cast<size_t>(nb_), np = static_cast<size_t>(np_);
    real* d2 = ac2_case(0);
    real* dc = cols_case(0);
    for (int i = 0; i < 7; ++i)
      if (t.k[i] >= 1 && t.k[i] <= np_) std::memcpy(d2 + static_cast<size_t>(t.k[i] - 1) * nb, ac2 + static_cast<size_t>(t.k[i] - 1) * nb, nb * sizeof(real));
    const size_t k0 = static_cast<size_t>(t.k[0] - 1);
    for (int32_t c = 0; c < kWNumCols; ++c) dc[static_cast<size_t>(c) * np + k0] = cols[static_cast<size_t>(c) * np + k0];
    const TTaskGeom tg = task_geom_of(t);
    const TTaskState ts = task_state_of(t);
    WCaseState& cs = cases()[0];
    cs = WCaseState{};
    TParams p = wt_->t.params;
    p.predictor = iter1 ? 1 : 0;
    p.stop_after = kPhAll;
    cs.params = p;
    cs.predictor = p.predictor;
    cs.wp = windcap_iter_params(*wt_, iter1, opt_.canary, opt_.frozen_p);
    cs.first_diag_packed = kNoDiagPacked;
    synced_ = false;
    real* capbuf = static_cast<real*>(arena_.ptr(r_cap_));
    wcap_fill_unwritten(capbuf, wcap_buffer_reals(nb_));
    WCapture wc;
    wcap_bind(&wc, capbuf, nb_);
    WViews v = views(s);
    v.geom = &tg;
    v.tstate = &ts;
    v.ntasks = 1;
    v.cap = &wc;
    unsigned long long wit[kTNumWitness + 1] = {};
    WitnessLane lane;
    lane.w = wit;
    lane.barrier_err_slot = kTNumWitness;
    auto ws = CapFn::make_workspace(v, 0, nullptr);
    CapFn::poison(v, ws, lane, math::detail::u32_to_f32(0x7FC00BADu));
    CapFn::run(v, CaseHandle{0, 0, 0}, TaskHandle{0, tg.rank, 0}, ws, lane);
    missing_barriers_ += wit[kTNumWitness];
    std::memcpy(cnt, cs.counters, kWNumCounters * sizeof(unsigned long long));
    std::memcpy(ac2 + k0 * nb, d2 + k0 * nb, nb * sizeof(real));
    for (int32_t c = 0; c < kWNumCols; ++c) cols[static_cast<size_t>(c) * np + k0] = dc[static_cast<size_t>(c) * np + k0];
    if (caph) wcap_unpack(wc, capbuf, nb_, caph);
    if (wit[kTNumWitness] != 0) return fail(err, "replay: a cross-lane read without a barrier (witness lane)");
    return true;
  }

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
    r.level_chunks = m.level_chunks;
    return r;
  }
  void destroy() override {
    arena_.release();
    created_ = false;
  }

 private:
  static bool fail(std::string* err, const char* m) {
    if (err) *err = std::string("windcap cpu executor: ") + m;
    return false;
  }
  bool check_case(int32_t icase, std::string* err) const {
    if (!created_) return fail(err, "not created");
    if (icase < 0 || icase >= cap_) return fail(err, "case index out of range");
    return true;
  }
  WCaseState* cases() const { return static_cast<WCaseState*>(arena_.ptr(r_cases_)); }
  size_t state_case_bytes() const { return static_cast<size_t>(np_) * static_cast<size_t>(nb_) * sizeof(real); }
  size_t wcols_case_bytes() const { return static_cast<size_t>(kWNumCols) * static_cast<size_t>(np_) * sizeof(real); }
  real* ac2_case(int32_t c) const { return static_cast<real*>(arena_.ptr(r_ac2_)) + static_cast<size_t>(c) * static_cast<size_t>(np_) * static_cast<size_t>(nb_); }
  real* cols_case(int32_t c) const {
    return static_cast<real*>(arena_.ptr(r_cols_)) + static_cast<size_t>(c) * static_cast<size_t>(kWNumCols) * static_cast<size_t>(np_);
  }
  WViews views(int s) const {
    const TTables& t = wt_->t;
    const real* sp = static_cast<const real*>(arena_.ptr(r_spec_));
    WViews v{};
    v.ac2 = cap_ > 0 ? static_cast<real*>(arena_.ptr(r_ac2_)) : nullptr;
    v.cols = cap_ > 0 ? static_cast<real*>(arena_.ptr(r_cols_)) : nullptr;
    v.cases = cases();
    v.kwave = static_cast<const real*>(arena_.ptr(r_kwave_));
    v.cgo = static_cast<const real*>(arena_.ptr(r_cgo_));
    v.sinh2 = static_cast<const real*>(arena_.ptr(r_sinh2_));
    v.spcsig = sp;
    v.sigpow = sp + t.msc;
    v.ecos = sp + 7 * t.msc;
    v.esin = sp + 7 * t.msc + t.mdc;
    v.wpt = static_cast<const WPoint*>(arena_.ptr(r_wpt_));
    v.dirdis = static_cast<const real*>(arena_.ptr(r_dirdis_));
    v.fz_halfp = static_cast<const real*>(arena_.ptr(r_fzh_));
    v.fz_f2pow = static_cast<const real*>(arena_.ptr(r_fzp_));
    v.fz_fac2 = static_cast<const real*>(arena_.ptr(r_fzf_));
    v.coslat = static_cast<const real*>(arena_.ptr(r_coslat_));
    v.tanlat = static_cast<const real*>(arena_.ptr(r_tanlat_));
    v.geom = static_cast<const TTaskGeom*>(arena_.ptr(r_geom_[s]));
    v.tstate = static_cast<const TTaskState*>(arena_.ptr(r_tstate_[s]));
    v.slots = exec_.slots_ptr();
    v.cap = nullptr;
    v.npoint = np_;
    v.mdc = mdc_;
    v.msc = msc_;
    v.nbins = nb_;
    v.ntasks = static_cast<int32_t>(t.level_geom[s].size());
    v.sweep = s;
    v.slot_stride = exec_.slot_stride();
    v.slot_guard = exec_.slot_guard();
    return v;
  }

  TExecSpec s_;
  const WTables* wt_ = nullptr;
  WExecOptions opt_;
  Arena arena_;
  CpuExecutor<PointFn, L, ActiveFpProfile> exec_;
  int r_ac2_ = -1, r_cols_ = -1, r_cases_ = -1, r_kwave_ = -1, r_cgo_ = -1, r_sinh2_ = -1, r_spec_ = -1, r_wpt_ = -1, r_dirdis_ = -1;
  int r_fzh_ = -1, r_fzp_ = -1, r_fzf_ = -1, r_coslat_ = -1, r_tanlat_ = -1, r_cap_ = -1;
  int r_geom_[4] = {-1, -1, -1, -1}, r_tstate_[4] = {-1, -1, -1, -1};
  int32_t cap_ = 0, np_ = 0, nb_ = 0, mdc_ = 0, msc_ = 0;
  uint64_t missing_barriers_ = 0;
  TParams last_p_{};
  bool synced_ = false;
  TExecReport rep_;
  bool created_ = false;
};

}  // namespace

std::unique_ptr<WExec> make_wexec_cpu() { return std::unique_ptr<WExec>(new CpuWExec()); }

#if !defined(SWG_HAVE_CUDA)
std::unique_ptr<WExec> make_wexec_cuda() { return nullptr; }
#endif

}  // namespace swg
