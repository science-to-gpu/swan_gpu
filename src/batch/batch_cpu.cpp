// CPU backend of the inverse-batch engine (lane m2-inverse-engine): host arena (one allocation), the unified
// CpuExecutor over GroupedCoastalFn, and the single-source update_bathymetry point functions (batch_bathy.h).
// Reference backend of the CUDA one (tests/batch: cpu == cuda bitwise) and the ASan/UBSan target.
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include "batch/batch_exec.h"
#include "batch/batch_grouped.h"
#include "core/arena.h"
#include "point/texec.h"
#include "core/executor.h"
#include "core/lane.h"
#include "phys/coastal_point.h"
#include "phys/transport_point.h"

namespace swg {
namespace batch {
namespace {

void* host_alloc(uint64_t bytes, void*) {
  const uint64_t sz = bytes > 0 ? ((bytes + 255ull) / 256ull) * 256ull : 256ull;
  return std::aligned_alloc(256, static_cast<size_t>(sz));
}
void host_free(void* p, void*) { std::free(p); }

bool fail(std::string* err, const std::string& m) {
  if (err) *err = "batch cpu: " + m;
  return false;
}

class CpuBExec final : public BExec {
 public:
  using L = DirFast;
  using Fn = GroupedCoastalFn<L, ActiveFpProfile>;

  ~CpuBExec() override { arena_.release(); }
  const char* name() const override { return "cpu"; }

  bool create(const BPlan& p, std::string* err) override {
    p_ = &p;
    if (p.mutant != 0 && !batch_mutants_compiled()) return fail(err, "gate mutants are compiled out of this build (validation-only swgbatch_val)");
    if (p.cap < 1 || p.nsets < 2) return fail(err, "capacity >= 1 and >= 2 table sets required");
    np_ = p.np;
    nb_ = p.mdc * p.msc;
    tbl_ = static_cast<int64_t>(np_) * p.msc;
    ts_total_ = 0;
    for (int s = 0; s < 4; ++s) {
      ts_off_[s] = ts_total_;
      ts_total_ += p.ntasks[s];
    }
    nbnd_ = static_cast<int32_t>(p.bnd_k.size());
    UnifiedExecConfig ucfg;
    ucfg.executor = p.executor.empty() ? "levels" : p.executor;
    ucfg.mapping = "thread";
    ucfg.layout = L::name();
    if (!exec_.init(p.cap, p.sched, ucfg, p.ws_reals, kTSlotGuard, 0, false, &arena_, err)) return false;
    const int64_t rs = static_cast<int64_t>(sizeof(real));
    const int64_t cap = p.cap, ns = p.nsets;
    auto R = [&](const char* name, int64_t count, int64_t elem, int* r) {
      uint64_t b = 0;
      if (!region_bytes(count, elem, name, &b, err)) return false;
      *r = arena_.reserve(name, b);
      return true;
    };
    if (!R("AC2 [B][k][is][id]", cap * np_, nb_ * rs, &r_ac2_) || !R("columns [B][6][k]", cap * kNumCols, np_ * rs, &r_cols_) ||
        !R("CaseState [B]", cap, static_cast<int64_t>(sizeof(CaseState)), &r_cases_) || !R("KWAVE [S][k][is]", ns * tbl_, rs, &r_kw_) ||
        !R("CGO [S][k][is]", ns * tbl_, rs, &r_cg_) || !R("SINH2 [S][k][is]", ns * tbl_, rs, &r_s2_) ||
        !R("SBOT [S][k][is]", p.ibot ? ns * tbl_ : 0, static_cast<int64_t>(sizeof(SbotEntry)), &r_sbot_) ||
        !R("DEP2 [S][k]", ns * np_, rs, &r_dep_) || !R("task state [S][tasks]", ns * ts_total_, static_cast<int64_t>(sizeof(TTaskState)), &r_ts_) ||
        !R("PSURF [S][2]", ns * 2, rs, &r_psurf_) || !R("BOTLEV [S][k]", ns * np_, rs, &r_sbl_) || !R("case set [B]", cap, 4, &r_cset_) ||
        !R("spectral tables", static_cast<int64_t>(p.spec.size()), rs, &r_spec_) ||
        !R("task geom [tasks]", ts_total_, static_cast<int64_t>(sizeof(TTaskGeom)), &r_geom_) ||
        !R("AF11", static_cast<int64_t>(p.af11.size()), rs, &r_af_) || !R("ADDDIS columns [B][nx][k]", cap * p.cp.nx, np_ * rs, &r_x_) ||
        !R("coastal counters [B]", cap, static_cast<int64_t>(kCNumCounters * sizeof(unsigned long long)), &r_cc_) ||
        !R("boundary rows [B][nbnd][nb]", cap * nbnd_, nb_ * rs, &r_bnd_) ||
        !R("ROI columns [B][4][k]", cap * 4, np_ * rs, &r_roi_))
      return false;
    if (p.plan_only) return true;
    if (!arena_.admit(p.budget ? p.budget : std::numeric_limits<uint64_t>::max(), err)) return false;
    if (!arena_.commit(host_alloc, host_free, nullptr, err)) return false;
    exec_.post_commit(&arena_, kTCanaryBits);
    std::memset(arena_.ptr(r_ac2_), 0, arena_.bytes(r_ac2_));
    std::memset(arena_.ptr(r_cols_), 0, arena_.bytes(r_cols_));
    std::memset(arena_.ptr(r_x_), 0, arena_.bytes(r_x_));
    std::memset(arena_.ptr(r_cc_), 0, arena_.bytes(r_cc_));
    std::memset(arena_.ptr(r_roi_), 0, arena_.bytes(r_roi_));
    std::memset(arena_.ptr(r_kw_), 0, arena_.bytes(r_kw_));
    std::memset(arena_.ptr(r_cg_), 0, arena_.bytes(r_cg_));
    std::memset(arena_.ptr(r_s2_), 0, arena_.bytes(r_s2_));
    std::memset(arena_.ptr(r_dep_), 0, arena_.bytes(r_dep_));
    std::memset(arena_.ptr(r_ts_), 0, arena_.bytes(r_ts_));
    std::memset(arena_.ptr(r_cset_), 0, arena_.bytes(r_cset_));
    if (p.ibot) std::memset(arena_.ptr(r_sbot_), 0, arena_.bytes(r_sbot_));
    std::memcpy(arena_.ptr(r_spec_), p.spec.data(), p.spec.size() * sizeof(real));
    if (!p.af11.empty()) std::memcpy(arena_.ptr(r_af_), p.af11.data(), p.af11.size() * sizeof(real));
    for (int s = 0; s < 4; ++s)
      if (p.ntasks[s] > 0) std::memcpy(geom(s), p.geom[s].data(), static_cast<size_t>(p.ntasks[s]) * sizeof(TTaskGeom));
    real* ps = static_cast<real*>(arena_.ptr(r_psurf_));
    for (int32_t s = 0; s < p.nsets; ++s) {
      ps[2 * s] = p.cp.psurf1;
      ps[2 * s + 1] = p.cp.psurf2;
    }
    CaseState* cs = cases();
    for (int32_t c = 0; c < p.cap; ++c) {
      cs[c] = CaseState{};
      cs[c].logical_id = c;
      cs[c].resident_slot = c;
      cs[c].params = p.tp;
      cs[c].first_diag_packed = kNoDiagPacked;
      for (int32_t b = 0; b < nbnd_; ++b) std::memcpy(bnd(c) + static_cast<size_t>(b) * U(nb_), p.base_bnd.data() + static_cast<size_t>(b) * U(nb_), U(nb_) * sizeof(real));
    }
    created_ = true;
    return true;
  }

  bool update_set(int32_t set, const float* botlev, int32_t layout, bool device_mem, float wlev, float cfbot, float psurf1, float psurf2,
                  int64_t cnt[kBNumCounters], float* dep2_host, std::string* err) override {
    if (!created_) return fail(err, "not created");
    if (set < 0 || set >= p_->nsets) return fail(err, "table set out of range");
    if (device_mem) return fail(err, "device BOTLEV needs the cuda backend");
    if (!botlev) return fail(err, "null BOTLEV");
    TTaskState* ts[4];
    for (int s = 0; s < 4; ++s) ts[s] = tstate(set) + U(ts_off_[s]);
    update_set_cpu(*p_, botlev, layout, wlev, cfbot, dep(set), kw(set), cg(set), s2(set), p_->ibot ? sbot(set) : nullptr, ts, cnt);
#if defined(SWG_BATCH_MUTANTS) && SWG_BATCH_MUTANTS
    if (p_->mutant == kBMutStaleState)
      for (int s = 0; s < 4; ++s)
        if (p_->ntasks[s] > 0) std::memcpy(ts[s], p_->base_state[s].data(), static_cast<size_t>(p_->ntasks[s]) * sizeof(TTaskState));
#endif
    float* sb = sbl(set);
    sb[0] = 0.f;
    for (int32_t k = 1; k < np_; ++k) sb[k] = layout == 0 ? botlev[p_->knode[static_cast<size_t>(k)]] : botlev[k];
    real* ps = static_cast<real*>(arena_.ptr(r_psurf_));
    ps[2 * set] = psurf1;
    ps[2 * set + 1] = psurf2;
    if (dep2_host) std::memcpy(dep2_host, dep(set), static_cast<size_t>(np_) * sizeof(real));
    ++st_.aux_launches;
    return true;
  }

  bool set_case_sets(const int32_t* case_set, std::string* err) override {
    if (!created_) return fail(err, "not created");
    for (int32_t c = 0; c < p_->cap; ++c)
      if (case_set[c] < 0 || case_set[c] >= p_->nsets) return fail(err, "case set out of range");
    std::memcpy(arena_.ptr(r_cset_), case_set, static_cast<size_t>(p_->cap) * 4);
    return true;
  }

  bool load_case(int32_t slot, int32_t src, bool reapply_bnd, int32_t icond, std::string* err) override {
    if (!created_) return fail(err, "not created");
    if (slot < 0 || slot >= p_->cap || src >= p_->cap) return fail(err, "slot out of range");
    real* a = ac2(slot);
    const size_t n = static_cast<size_t>(np_) * static_cast<size_t>(nb_);
    if (src < 0) std::memset(a, 0, n * sizeof(real));
    else if (src != slot) std::memcpy(a, ac2(src), n * sizeof(real));
    if (src < 0 || reapply_bnd) write_bnd(slot);
    std::memcpy(cols(slot), p_->base_cols.data(), static_cast<size_t>(kNumCols) * U(np_) * sizeof(real));
    if (p_->cp.nx > 0) std::memset(xcols(slot), 0, static_cast<size_t>(p_->cp.nx) * U(np_) * sizeof(real));
    CaseState& cs = cases()[slot];
    cs = CaseState{};
    cs.logical_id = slot;
    cs.resident_slot = slot;
    cs.params = p_->tp;
    cs.icond = icond;
    cs.first_diag_packed = kNoDiagPacked;
    std::memset(ccnt(slot), 0, kCNumCounters * sizeof(unsigned long long));
    ++st_.aux_launches;
    return true;
  }

  bool set_boundary(int32_t slot, const real* rows, std::string* err) override {
    if (!created_) return fail(err, "not created");
    if (slot < 0 || slot >= p_->cap) return fail(err, "slot out of range");
    const real* src = rows ? rows : p_->base_bnd.data();
    std::memcpy(bnd(slot), src, static_cast<size_t>(nbnd_) * U(nb_) * sizeof(real));
    return true;
  }

  bool copy_boundary(int32_t dst, int32_t src, std::string* err) override {
    if (!created_) return fail(err, "not created");
    if (dst < 0 || dst >= p_->cap || src < 0 || src >= p_->cap) return fail(err, "slot out of range");
    if (dst != src) std::memcpy(bnd(dst), bnd(src), static_cast<size_t>(nbnd_) * U(nb_) * sizeof(real));
    return true;
  }

  const float* set_botlev(int32_t set) const override { return set >= 0 && set < p_->nsets ? sbl(set) : nullptr; }

  bool set_active(const int32_t* slots, int32_t n, std::string* err) override {
    if (!created_) return fail(err, "not created");
    return exec_.set_active(slots, n, err);
  }

  bool begin_iteration(int32_t iter, uint32_t zero_mask, std::string* err) override {
    if (!created_) return fail(err, "not created");
    const int32_t nact = exec_.nactive();
    const int32_t* act = exec_.active_cases();
    for (int32_t i = 0; i < nact; ++i) {
      const int32_t c = act[i];
      CaseState& cs = cases()[c];
      cs.params = p_->tp;
      // swancom1.ftn:3455: SPREDT in iteration 1 of a stationary solve unless ICOND = 4 (INIT HOTSTART)
      cs.predictor = (cs.icond != 4 && iter == 1) ? 1 : 0;
      cs.params.predictor = cs.predictor;
      cs.iter = iter;
      for (int32_t j = 0; j < kNumCols; ++j)
        if ((zero_mask >> j) & 1u) std::memset(cols(c) + static_cast<size_t>(j) * U(np_), 0, static_cast<size_t>(np_) * sizeof(real));
      if (p_->cp.nx > 0) std::memset(xcols(c), 0, static_cast<size_t>(p_->cp.nx) * U(np_) * sizeof(real));
    }
    ++st_.aux_launches;
    return true;
  }

  bool sweep(int s, std::string* err) override {
    if (!created_) return fail(err, "not created");
    if (s < 0 || s >= 4) return fail(err, "sweep out of range");
    if (exec_.nactive() == 0) return true;
    const BViews v = bviews(s);
    SerialLane lane;
    UnifiedSweepStats us;
    if (!exec_.run_sweep(s, v, nullptr, false, &us, lane, err)) return false;
    st_.launches += static_cast<uint64_t>(us.launches);
    return true;
  }

  bool moments(real* out, std::string* err) override {
    if (!created_) return fail(err, "not created");
    const int32_t nact = exec_.nactive();
    const int32_t* act = exec_.active_cases();
    const real* spcsig = static_cast<const real*>(arena_.ptr(r_spec_));
    for (int32_t i = 0; i < nact; ++i)
      for (int32_t k = 0; k < np_; ++k) {
        const size_t o = (static_cast<size_t>(i) * U(np_) + static_cast<size_t>(k)) * 2;
        transport_moments(TBinView<const real, L>{ac2(act[i]) + static_cast<size_t>(k) * U(nb_), p_->mdc, p_->msc}, spcsig, p_->mdc, p_->msc, &out[o],
                          &out[o + 1]);
      }
    ++st_.aux_launches;
    return true;
  }

  bool case_counters(int32_t slot, unsigned long long t[kTNumCounters], unsigned long long c[kCNumCounters], std::string* err) override {
    if (!created_) return fail(err, "not created");
    if (slot < 0 || slot >= p_->cap) return fail(err, "slot out of range");
    std::memcpy(t, cases()[slot].counters, kTNumCounters * sizeof(unsigned long long));
    std::memcpy(c, ccnt(slot), kCNumCounters * sizeof(unsigned long long));
    return true;
  }

  bool gather_roi(const int32_t* slots, int32_t n, std::string* err) override {
    if (!created_) return fail(err, "not created");
    const int32_t* cset = static_cast<const int32_t*>(arena_.ptr(r_cset_));
    for (int32_t i = 0; i < n; ++i) {
      const int32_t c = slots[i];
      if (c < 0 || c >= p_->cap) return fail(err, "slot out of range");
      real* r = roi(c);
      std::memcpy(r, dep(cset[c]), static_cast<size_t>(np_) * sizeof(real));
      const real* qb = cols(c) + static_cast<size_t>(kColQB) * U(np_);
      const real* ub = cols(c) + static_cast<size_t>(kColUBOT) * U(np_);
#if defined(SWG_BATCH_MUTANTS) && SWG_BATCH_MUTANTS
      if (p_->mutant == kBMutRoiSwap) qb = ub;
#endif
      std::memcpy(r + np_, qb, static_cast<size_t>(np_) * sizeof(real));
      if (p_->dsxs_slot >= 0) std::memcpy(r + 2 * static_cast<size_t>(np_), xcols(c) + static_cast<size_t>(p_->dsxs_slot) * U(np_), U(np_) * sizeof(real));
      else std::memset(r + 2 * static_cast<size_t>(np_), 0, static_cast<size_t>(np_) * sizeof(real));
      std::memcpy(r + 3 * static_cast<size_t>(np_), ub, static_cast<size_t>(np_) * sizeof(real));
    }
    ++st_.aux_launches;
    return true;
  }

  bool download_case(int32_t slot, real* a, real* c, real* x, std::string* err) override {
    if (!created_) return fail(err, "not created");
    if (slot < 0 || slot >= p_->cap) return fail(err, "slot out of range");
    if (a) std::memcpy(a, ac2(slot), static_cast<size_t>(np_) * U(nb_) * sizeof(real));
    if (c) std::memcpy(c, cols(slot), static_cast<size_t>(kNumCols) * U(np_) * sizeof(real));
    if (x && p_->cp.nx > 0) std::memcpy(x, xcols(slot), static_cast<size_t>(p_->cp.nx) * U(np_) * sizeof(real));
    return true;
  }

  bool download_set(int32_t set, real* d, real* k, real* g, real* s, SbotEntry* sb, TTaskState* ts, std::string* err) override {
    if (!created_) return fail(err, "not created");
    if (set < 0 || set >= p_->nsets) return fail(err, "table set out of range");
    const size_t t = static_cast<size_t>(tbl_);
    if (d) std::memcpy(d, dep(set), static_cast<size_t>(np_) * sizeof(real));
    if (k) std::memcpy(k, kw(set), t * sizeof(real));
    if (g) std::memcpy(g, cg(set), t * sizeof(real));
    if (s) std::memcpy(s, s2(set), t * sizeof(real));
    if (sb && p_->ibot) std::memcpy(sb, sbot(set), t * sizeof(SbotEntry));
    if (ts) std::memcpy(ts, tstate(set), U(ts_total_) * sizeof(TTaskState));
    return true;
  }

  SwgRoiState views() const override {
    SwgRoiState s{};
    s.abi_version = SWG_ROI_ABI_VERSION;
    if (!created_) return s;
    s.ac2 = static_cast<const float*>(arena_.ptr(r_ac2_));
    s.ac2_slot_stride = static_cast<int64_t>(np_) * nb_;
    s.ac2_point_stride = nb_;
    s.ac2_layout = SWG_ROI_LAYOUT_DIR_FAST;
    const float* r = static_cast<const float*>(arena_.ptr(r_roi_));
    s.dep2 = r;
    s.qb = p_->qb_valid ? r + np_ : nullptr;
    s.dsxs = p_->dsxs_slot >= 0 ? r + 2 * static_cast<int64_t>(np_) : nullptr;
    s.ubot = r + 3 * static_cast<int64_t>(np_);
    s.col_slot_stride = 4 * static_cast<int64_t>(np_);
    return s;
  }
  bool stream_wait(void*, std::string*) override { return true; }  // host memory: every call completes before it returns
  bool reader_fence(void*, std::string*) override { return true; }
  bool synchronize(std::string*) override { return true; }
  BStats stats() const override {
    BStats s = st_;
    s.arena_bytes = arena_.planned_bytes();
    s.arena_allocations = arena_.allocations();
    s.device = "host";
    s.arena_table = arena_.table(p_ ? p_->budget : 0);
    return s;
  }

 private:
  real* ac2(int32_t c) const { return static_cast<real*>(arena_.ptr(r_ac2_)) + static_cast<size_t>(c) * U(np_) * U(nb_); }
  real* cols(int32_t c) const { return static_cast<real*>(arena_.ptr(r_cols_)) + static_cast<size_t>(c) * kNumCols * U(np_); }
  real* xcols(int32_t c) const { return static_cast<real*>(arena_.ptr(r_x_)) + static_cast<size_t>(c) * U(p_->cp.nx) * U(np_); }
  real* roi(int32_t c) const { return static_cast<real*>(arena_.ptr(r_roi_)) + static_cast<size_t>(c) * 4 * U(np_); }
  float* sbl(int32_t s) const { return static_cast<float*>(arena_.ptr(r_sbl_)) + static_cast<size_t>(s) * U(np_); }
  real* bnd(int32_t c) const { return static_cast<real*>(arena_.ptr(r_bnd_)) + static_cast<size_t>(c) * U(nbnd_) * U(nb_); }
  CaseState* cases() const { return static_cast<CaseState*>(arena_.ptr(r_cases_)); }
  unsigned long long* ccnt(int32_t c) const { return static_cast<unsigned long long*>(arena_.ptr(r_cc_)) + static_cast<size_t>(c) * kCNumCounters; }
  real* kw(int32_t s) const { return static_cast<real*>(arena_.ptr(r_kw_)) + static_cast<size_t>(s) * U(tbl_); }
  real* cg(int32_t s) const { return static_cast<real*>(arena_.ptr(r_cg_)) + static_cast<size_t>(s) * U(tbl_); }
  real* s2(int32_t s) const { return static_cast<real*>(arena_.ptr(r_s2_)) + static_cast<size_t>(s) * U(tbl_); }
  SbotEntry* sbot(int32_t s) const { return static_cast<SbotEntry*>(arena_.ptr(r_sbot_)) + static_cast<size_t>(s) * U(tbl_); }
  real* dep(int32_t s) const { return static_cast<real*>(arena_.ptr(r_dep_)) + static_cast<size_t>(s) * U(np_); }
  TTaskState* tstate(int32_t s) const { return static_cast<TTaskState*>(arena_.ptr(r_ts_)) + static_cast<size_t>(s) * U(ts_total_); }
  TTaskGeom* geom(int s) const { return static_cast<TTaskGeom*>(arena_.ptr(r_geom_)) + U(ts_off_[s]); }

  void write_bnd(int32_t slot) {
    real* a = ac2(slot);
    const real* b = bnd(slot);
    for (int32_t i = 0; i < nbnd_; ++i) {
      int32_t j = i;
#if defined(SWG_BATCH_MUTANTS) && SWG_BATCH_MUTANTS
      if (p_->mutant == kBMutBoundaryShift) j = (i + 1) % nbnd_;
#endif
      std::memcpy(a + static_cast<size_t>(p_->bnd_k[static_cast<size_t>(j)]) * U(nb_), b + static_cast<size_t>(i) * U(nb_), U(nb_) * sizeof(real));
    }
  }

  BViews bviews(int s) const {
    const real* sp = static_cast<const real*>(arena_.ptr(r_spec_));
    BViews v{};
    v.ac2 = ac2(0);
    v.ac1 = nullptr;
    v.cols = cols(0);
    v.cases = cases();
    v.case_group = nullptr;
    v.kwave = kw(0);
    v.cgo = cg(0);
    v.sinh2 = s2(0);
    v.spcsig = sp;
    v.sigpow = sp + p_->msc;
    v.ecos = sp + 4 * p_->msc;
    v.esin = sp + 4 * p_->msc + p_->mdc;
    v.geom = geom(s);
    v.tstate = tstate(0) + U(ts_off_[s]);
    v.slots = exec_.slots_ptr();
    v.npoint = np_;
    v.mdc = p_->mdc;
    v.msc = p_->msc;
    v.nbins = nb_;
    v.ntasks = p_->ntasks[s];
    v.sweep = s;
    v.slot_stride = exec_.slot_stride();
    v.slot_guard = exec_.slot_guard();
    v.spill = nullptr;
    v.cp = p_->cp;
    v.dep2 = dep(0);
    v.sbot = p_->ibot ? sbot(0) : nullptr;
    v.af11 = p_->af11.empty() ? nullptr : static_cast<const real*>(arena_.ptr(r_af_));
    v.xcols = xcols(0);
    v.ccnt = ccnt(0);
    v.case_set = static_cast<const int32_t*>(arena_.ptr(r_cset_));
    v.set_psurf = static_cast<const real*>(arena_.ptr(r_psurf_));
    v.tbl_stride = tbl_;
    v.dep_stride = np_;
    v.ts_stride = ts_total_;
    v.mutant = p_->mutant;
    return v;
  }

  const BPlan* p_ = nullptr;
  Arena arena_;
  CpuExecutor<Fn, L, ActiveFpProfile> exec_;
  int r_ac2_ = -1, r_cols_ = -1, r_cases_ = -1, r_kw_ = -1, r_cg_ = -1, r_s2_ = -1, r_sbot_ = -1, r_dep_ = -1, r_ts_ = -1, r_psurf_ = -1, r_cset_ = -1,
      r_spec_ = -1, r_geom_ = -1, r_af_ = -1, r_x_ = -1, r_cc_ = -1, r_bnd_ = -1, r_roi_ = -1, r_sbl_ = -1;
  int32_t np_ = 0, nb_ = 0, nbnd_ = 0;
  int64_t tbl_ = 0, ts_total_ = 0, ts_off_[4] = {0, 0, 0, 0};
  BStats st_;
  bool created_ = false;
};

}  // namespace

std::unique_ptr<BExec> make_bexec_cpu() { return std::unique_ptr<BExec>(new CpuBExec()); }

}  // namespace batch
}  // namespace swg
