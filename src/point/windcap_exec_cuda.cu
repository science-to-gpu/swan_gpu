// CUDA executor of the windcap slice: thin adapter over CudaExecutor<WindCapPointFn<DirFast, ActiveFpProfile>, WViews>
// (pattern of point/texec_cuda.cu): one arena allocation, levels/graph/coop/queue executors, cta/warp/hybrid mappings,
// sweep-frozen active_cases[], per-case WCaseState with exact counters. V0 replay: the capture instantiation of the
// same point function in a one-block kernel (BlockLane, the cta mapping's lane), cross-checked against the production
// instantiation run through the executor's own single-task entry.
#include <cuda_runtime.h>

#include <chrono>
#include <cstddef>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "core/arena.h"
#include "core/executor_cuda.cuh"
#include "phys/windcap_point.h"
#include "point/tpoint.h"
#include "point/windcap_capture.h"
#include "point/windcap_exec.h"

namespace swg {
namespace {

__global__ void w_zero_cols_kernel(real* cols, const int32_t* active_cases, int32_t nactive, int32_t npoint, uint32_t colmask) {
  const int64_t per_case = static_cast<int64_t>(kWNumCols) * npoint;
  const int64_t total = static_cast<int64_t>(nactive) * per_case;
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= total) return;
  const int32_t compact = static_cast<int32_t>(i / per_case);
  const int64_t rem = i - static_cast<int64_t>(compact) * per_case;
  const int32_t col = static_cast<int32_t>(rem / npoint);
  if ((colmask >> col) & 1u) cols[static_cast<int64_t>(active_cases[compact]) * per_case + rem] = real(0);
}

__global__ void w_sync_params_kernel(WCaseState* cases, const int32_t* active_cases, int32_t nactive, TParams p, WParams wp) {
  const int32_t i = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
  if (i >= nactive) return;
  WCaseState& c = cases[active_cases[i]];
  c.params = p;
  c.predictor = p.predictor;
  c.wp = wp;
}

__global__ void w_reset_counters_kernel(WCaseState* cases, int32_t capacity) {
  const int32_t i = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
  if (i >= capacity) return;
  cases[i].first_diag_packed = kNoDiagPacked;
  for (int32_t k = 0; k < kWNumCounters; ++k) cases[i].counters[k] = 0ull;
}

__global__ void w_moments_kernel(const real* ac2, const real* spcsig, real* out, int64_t n, int32_t mdc, int32_t msc) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  phys::transport_moments(BinView<const real, DirFast>{ac2 + i * (static_cast<int64_t>(mdc) * msc), mdc, msc}, spcsig, mdc, msc, &out[2 * i],
                          &out[2 * i + 1]);
}

// V0 capture: one task, one block, BlockLane, workspace slot 0
template <class CapFn>
__global__ void w_capture_kernel(WViews v, int32_t rank, real poison) {
  BlockLane lane;
  auto ws = CapFn::make_workspace(v, 0, nullptr);
  CapFn::poison(v, ws, lane, poison);
  CapFn::run(v, CaseHandle{0, 0, 0}, TaskHandle{0, rank, 0}, ws, lane);
}

double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
void* device_alloc(uint64_t bytes, void*) {
  void* p = nullptr;
  const uint64_t sz = bytes > 0 ? bytes : 256ull;
  return cudaMalloc(&p, static_cast<size_t>(sz)) == cudaSuccess ? p : nullptr;
}
void device_free(void* p, void*) { cudaFree(p); }

class CudaWExec final : public WExec {
 public:
  using L = DirFast;
  using PointFn = WindCapPointFn<L, ActiveFpProfile, math::DefaultProfile, false>;
  using CapFn = WindCapPointFn<L, ActiveFpProfile, math::DefaultProfile, true>;

  ~CudaWExec() override { destroy(); }
  const char* name() const override { return "cuda"; }

  bool wcreate(const TExecSpec& spec, const WTables* wt, const WExecOptions& opt, std::string* err) override {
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
    ucfg.mapping = spec.mapping.empty() ? "cta" : spec.mapping;
    ucfg.layout = L::name();
    ucfg.queue_succ = spec.queue_succ.empty() ? "auto" : spec.queue_succ;
    ucfg.device_ordinal = spec.device_ordinal;
    ucfg.workers = spec.workers;
    ucfg.max_slots = spec.max_slots;
    ucfg.hybrid_min = spec.hybrid_min;
    ucfg.check_each_sweep = spec.check_each_sweep;
    ucfg.stress = spec.stress;
    ucfg.queue_mutant = spec.queue_mutant;
    ucfg.allow_zero_capacity = true;
    if (!exec_.plan_and_reserve(cap_, t.exec_sched, ucfg, windcap_workspace(t.mdc, t.msc), kTSlotGuard, 0, 0, &arena_, err)) return false;
    const DeviceCaps& caps = exec_.caps();
    rep_.device = caps.name + " sm_" + std::to_string(caps.cc_major) + std::to_string(caps.cc_minor);
    rep_.seconds_context = exec_.metrics().seconds_context;
    const double t1 = now();

    const int64_t rsz = static_cast<int64_t>(sizeof(real));
    const int64_t cap_alloc = cap_ > 0 ? cap_ : 1;
    uint64_t state_b = 0, cols_b = 0, tbl_b = 0, spec_b = 0, cs_b = 0, wpt_b = 0, dd_b = 0, pt_b = 0, mom_b = 0, capb = 0;
    if (!region_bytes(static_cast<int64_t>(cap_) * np_, static_cast<int64_t>(nb_) * rsz, "AC2", &state_b, err) ||
        !region_bytes(static_cast<int64_t>(cap_) * kWNumCols, static_cast<int64_t>(np_) * rsz, "columns", &cols_b, err) ||
        !region_bytes(np_, static_cast<int64_t>(t.msc) * rsz, "wave tables", &tbl_b, err) ||
        !region_bytes(static_cast<int64_t>(7) * t.msc + static_cast<int64_t>(2) * t.mdc, rsz, "spectral tables", &spec_b, err) ||
        !region_bytes(cap_alloc, static_cast<int64_t>(sizeof(WCaseState)), "WCaseState", &cs_b, err) ||
        !region_bytes(np_, static_cast<int64_t>(sizeof(WPoint)), "WPoint", &wpt_b, err) ||
        !region_bytes(np_, static_cast<int64_t>(t.mdc) * rsz, "DIRDIS", &dd_b, err) || !region_bytes(np_, rsz, "COSLAT", &pt_b, err) ||
        !region_bytes(static_cast<int64_t>(cap_) * np_, static_cast<int64_t>(2) * rsz, "convergence record", &mom_b, err) ||
        !region_bytes(opt.capture ? wcap_buffer_reals(nb_) : 1, rsz, "capture", &capb, err))
      return false;
    if (cap_ > 0) {
      if (!helper_blocks(static_cast<int64_t>(cap_) * kWNumCols * np_, exec_.helper_threads(), caps.max_grid_x, "zero cols", err) ||
          !helper_blocks(static_cast<int64_t>(cap_) * np_, exec_.helper_threads(), caps.max_grid_x, "moments", err) ||
          !helper_blocks(cap_, exec_.helper_threads(), caps.max_grid_x, "sync params", err))
        return false;
    }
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
    r_mom_ = arena_.reserve("convergence record [B][k][2]", mom_b);
    r_cap_ = arena_.reserve("V0 capture", capb);
    r_capst_ = arena_.reserve("V0 capture header", sizeof(WCapture));
    r_rgeom_ = arena_.reserve("replay geom (D1)", sizeof(TTaskGeom));
    r_rstate_ = arena_.reserve("replay state (D1)", sizeof(TTaskState));
    for (int s = 0; s < 4; ++s) {
      r_geom_[s] = arena_.reserve("task geom sweep " + std::to_string(s + 1), t.level_geom[s].size() * sizeof(TTaskGeom));
      r_tstate_[s] = arena_.reserve("task state sweep " + std::to_string(s + 1), t.level_state[s].size() * sizeof(TTaskState));
    }
    size_t free_b = 0, total_b = 0;
    if (!ok(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo", err)) return false;
    if (!arena_.admit(spec.budget_bytes, err)) return false;
    if (!arena_.admit(static_cast<uint64_t>(free_b), err)) return false;
    if (!arena_.commit(device_alloc, device_free, nullptr, err)) return false;
    const double t2 = now();
    rep_.seconds_arena = t2 - t1;

    if (!h2d(arena_.ptr(r_kwave_), t.kwave.data(), tbl_b, "KWAVE", err) || !h2d(arena_.ptr(r_cgo_), t.cgo.data(), tbl_b, "CGO", err) ||
        !h2d(arena_.ptr(r_sinh2_), t.sinh2.data(), tbl_b, "SINH2", err) || !h2d(arena_.ptr(r_fzh_), wt->fz_halfp.data(), tbl_b, "frozen P", err) ||
        !h2d(arena_.ptr(r_fzp_), wt->fz_f2pow.data(), tbl_b, "frozen P", err) || !h2d(arena_.ptr(r_fzf_), wt->fz_fac2.data(), tbl_b, "frozen P", err) ||
        !h2d(arena_.ptr(r_wpt_), wt->wpt.data(), wpt_b, "WPoint", err) || !h2d(arena_.ptr(r_dirdis_), wt->dirdis.data(), dd_b, "DIRDIS", err))
      return false;
    std::vector<real> sp(static_cast<size_t>(7 * t.msc + 2 * t.mdc));
    std::memcpy(sp.data(), spec.spcsig, static_cast<size_t>(t.msc) * sizeof(real));
    std::memcpy(sp.data() + t.msc, wt->sigpow6.data(), static_cast<size_t>(6 * t.msc) * sizeof(real));
    std::memcpy(sp.data() + 7 * t.msc, t.ecos.data(), static_cast<size_t>(t.mdc) * sizeof(real));
    std::memcpy(sp.data() + 7 * t.msc + t.mdc, t.esin.data(), static_cast<size_t>(t.mdc) * sizeof(real));
    if (!h2d(arena_.ptr(r_spec_), sp.data(), sp.size() * sizeof(real), "spectral tables", err)) return false;
    {
      std::vector<real> z(static_cast<size_t>(np_), 0.f);
      const real* cl = wt->coslat.empty() ? z.data() : wt->coslat.data();
      const real* tl = wt->tanlat.empty() ? z.data() : wt->tanlat.data();
      if (!h2d(arena_.ptr(r_coslat_), cl, pt_b, "COSLAT", err) || !h2d(arena_.ptr(r_tanlat_), tl, pt_b, "TANLAT", err)) return false;
    }
    for (int s = 0; s < 4; ++s) {
      if (!h2d(arena_.ptr(r_geom_[s]), t.level_geom[s].data(), t.level_geom[s].size() * sizeof(TTaskGeom), "task geom", err) ||
          !h2d(arena_.ptr(r_tstate_[s]), t.level_state[s].data(), t.level_state[s].size() * sizeof(TTaskState), "task state", err))
        return false;
    }
    std::vector<WCaseState> init(static_cast<size_t>(cap_alloc));
    for (int32_t c = 0; c < cap_alloc; ++c) {
      WCaseState& w = init[static_cast<size_t>(c)];
      w.logical_id = c;
      w.resident_slot = c;
      w.params = t.params;
      w.wp = wt->base;
      w.first_diag_packed = kNoDiagPacked;
    }
    if (!h2d(arena_.ptr(r_cases_), init.data(), cs_b, "WCaseState", err)) return false;
    if (cols_b > 0 && !ok(cudaMemset(arena_.ptr(r_cols_), 0, static_cast<size_t>(cols_b)), "clear columns", err)) return false;
    if (state_b > 0 && !ok(cudaMemset(arena_.ptr(r_ac2_), 0, static_cast<size_t>(state_b)), "clear AC2", err)) return false;
    if (!exec_.upload_and_finalize(nullptr, kTCanaryBits, [this](int s) { return this->views(s); }, err)) return false;
    if (!ok(cudaDeviceSynchronize(), "sync after upload", err)) return false;
    synced_ = false;
    rep_.seconds_upload = now() - t2;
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
    return !ac2 || h2d(ac2_case(icase), ac2, state_case_bytes(), "AC2", err);
  }
  bool upload_wcols(int32_t icase, const real* cols, std::string* err) override {
    if (!check_case(icase, err)) return false;
    return h2d(cols_case(icase), cols, wcols_case_bytes(), "columns", err);
  }
  bool download_wcols(int32_t icase, real* cols, std::string* err) override {
    if (!check_case(icase, err)) return false;
    if (exec_.is_fatal()) return fail(err, exec_.fatal_error().c_str());
    return d2h(cols, cols_case(icase), wcols_case_bytes(), "columns", err);
  }
  bool download_state(int32_t icase, real* ac2, real* ac1, real* cols, std::string* err) override {
    if (!check_case(icase, err)) return false;
    if (exec_.is_fatal()) return fail(err, exec_.fatal_error().c_str());
    if (ac1) return fail(err, "AC1 is not resident");
    if (ac2 && !d2h(ac2, ac2_case(icase), state_case_bytes(), "AC2", err)) return false;
    if (cols && !d2h(cols, cols_case(icase), static_cast<size_t>(kNumCols) * static_cast<size_t>(np_) * sizeof(real), "columns", err)) return false;
    return true;
  }
  bool set_active(const int32_t* slots, int32_t n, std::string* err, const int32_t* logical_ids = nullptr) override {
    if (!created_) return fail(err, "not created");
    if (!exec_.set_active(slots, n, [this](int s) { return this->views(s); }, err, logical_ids)) return false;
    synced_ = false;
    return true;
  }
  int32_t active_count() const override { return created_ ? exec_.nactive() : 0; }
  bool reset_counters(std::string* err) override {
    if (!created_) return fail(err, "not created");
    if (cap_ == 0) return true;
    const unsigned ht = static_cast<unsigned>(exec_.helper_threads());
    w_reset_counters_kernel<<<static_cast<unsigned>((cap_ + static_cast<int32_t>(ht) - 1) / static_cast<int32_t>(ht)), ht>>>(cases(), cap_);
    ++rep_.aux_launches;
    return ok(cudaGetLastError(), "reset counters", err) && ok(cudaDeviceSynchronize(), "sync reset counters", err);
  }
  bool zero_cols(uint32_t colmask, std::string* err) override {
    if (!created_) return fail(err, "not created");
    if (exec_.is_fatal()) return fail(err, exec_.fatal_error().c_str());
    const int32_t nact = exec_.nactive();
    const uint32_t mask = (colmask & ((1u << kNumCols) - 1u)) | (wt_->extra_zero << kNumCols);
    if (nact == 0 || mask == 0) return true;
    const int64_t total = static_cast<int64_t>(nact) * kWNumCols * np_;
    const unsigned ht = static_cast<unsigned>(exec_.helper_threads());
    w_zero_cols_kernel<<<static_cast<unsigned>((total + ht - 1) / ht), ht>>>(static_cast<real*>(arena_.ptr(r_cols_)), exec_.case_list_dev(), nact, np_, mask);
    ++rep_.aux_launches;
    return ok(cudaGetLastError(), "zero columns", err);
  }
  bool sweep(int s, const TParams& p, const int32_t* order, std::string* err) override {
    if (!created_) return fail(err, "not created");
    if (order) return fail(err, "the cuda executor runs the level/DAG schedule only");
    if (s < 0 || s >= 4) return fail(err, "sweep out of range");
    const int32_t nact = exec_.nactive();
    if (nact == 0) return true;
    if (!synced_ || std::memcmp(&p, &last_p_, sizeof(TParams)) != 0) {
      const WParams wp = windcap_iter_params(*wt_, p.predictor != 0, opt_.canary, opt_.frozen_p);
      const unsigned ht = static_cast<unsigned>(exec_.helper_threads());
      w_sync_params_kernel<<<static_cast<unsigned>((nact + static_cast<int32_t>(ht) - 1) / static_cast<int32_t>(ht)), ht>>>(cases(), exec_.case_list_dev(),
                                                                                                                            nact, p, wp);
      if (!ok(cudaGetLastError(), "sync case params", err)) return false;
      ++rep_.aux_launches;
      last_p_ = p;
      synced_ = true;
    }
    return sweep_batch(s, nullptr, err);
  }
  bool sweep_batch(int s, const int32_t* order, std::string* err) override {
    if (!created_) return fail(err, "not created");
    if (order) return fail(err, "the cuda executor runs the level/DAG schedule only");
    if (exec_.nactive() == 0) return true;
    const WViews v = views(s);
    UnifiedSweepStats st;
    if (!exec_.run_sweep(s, v, false, &st, err)) return false;
    rep_.launches += static_cast<uint64_t>(st.launches);
    return true;
  }
  bool moments(real* m, std::string* err) override {
    if (!created_) return fail(err, "not created");
    if (exec_.is_fatal()) return fail(err, exec_.fatal_error().c_str());
    if (cap_ == 0) return true;
    const int64_t n = static_cast<int64_t>(cap_) * np_;
    const unsigned ht = static_cast<unsigned>(exec_.helper_threads());
    w_moments_kernel<<<static_cast<unsigned>((n + ht - 1) / ht), ht>>>(static_cast<const real*>(arena_.ptr(r_ac2_)), static_cast<const real*>(arena_.ptr(r_spec_)),
                                                                       static_cast<real*>(arena_.ptr(r_mom_)), n, mdc_, msc_);
    ++rep_.aux_launches;
    if (!ok(cudaGetLastError(), "moments", err)) return false;
    const uint64_t bytes = static_cast<uint64_t>(n) * 2 * sizeof(real);
    if (!d2h(m, arena_.ptr(r_mom_), bytes, "convergence record", err)) return false;
    ++rep_.conv_d2h_transfers;
    rep_.conv_d2h_bytes += bytes;
    return true;
  }
  bool case_counters(int32_t icase, unsigned long long out[kTNumCounters], FirstDiag* fd, std::string* err) override {
    if (!check_case(icase, err)) return false;
    WCaseState c;
    if (!exec_.queue_verify(err) || !d2h(&c, cases() + icase, sizeof(WCaseState), "case counters", err)) return false;
    if (out) std::memcpy(out, c.counters, kTNumCounters * sizeof(unsigned long long));
    if (fd) *fd = unpack_first_diag(c.first_diag_packed);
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
    if (!exec_.queue_verify(err) || !exec_.download_xstats(err)) return false;
    if (cap_ == 0) return true;
    std::vector<WCaseState> all(static_cast<size_t>(cap_));
    if (!d2h(all.data(), cases(), static_cast<uint64_t>(cap_) * sizeof(WCaseState), "case counters", err)) return false;
    for (const WCaseState& c : all)
      for (int32_t i = 0; i < kWNumCounters; ++i) out[i] += c.counters[i];
    return true;
  }
  bool wcase_counters(int32_t icase, unsigned long long out[kWNumCounters], std::string* err) override {
    if (!check_case(icase, err)) return false;
    WCaseState c;
    if (!exec_.queue_verify(err) || !d2h(&c, cases() + icase, sizeof(WCaseState), "case counters", err)) return false;
    std::memcpy(out, c.counters, kWNumCounters * sizeof(unsigned long long));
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
    const size_t k0 = static_cast<size_t>(t.k[0] - 1);
    auto upload_task = [&]() -> bool {
      for (int i = 0; i < 7; ++i)
        if (t.k[i] >= 1 && t.k[i] <= np_ &&
            !h2d(d2 + static_cast<size_t>(t.k[i] - 1) * nb, ac2 + static_cast<size_t>(t.k[i] - 1) * nb, nb * sizeof(real), "replay AC2 row", err))
          return false;
      for (int32_t c = 0; c < kWNumCols; ++c)
        if (!h2d(dc + static_cast<size_t>(c) * np + k0, cols + static_cast<size_t>(c) * np + k0, sizeof(real), "replay column", err)) return false;
      WCaseState cs{};
      TParams p = wt_->t.params;
      p.predictor = iter1 ? 1 : 0;
      p.stop_after = kPhAll;
      cs.params = p;
      cs.predictor = p.predictor;
      cs.wp = windcap_iter_params(*wt_, iter1, opt_.canary, opt_.frozen_p);
      cs.first_diag_packed = kNoDiagPacked;
      return h2d(cases(), &cs, sizeof(WCaseState), "replay WCaseState", err);
    };
    const TTaskGeom tg = task_geom_of(t);
    const TTaskState ts = task_state_of(t);
    if (!h2d(arena_.ptr(r_rgeom_), &tg, sizeof(TTaskGeom), "replay geom", err) || !h2d(arena_.ptr(r_rstate_), &ts, sizeof(TTaskState), "replay state", err))
      return false;
    synced_ = false;
    WViews v = views(s);
    v.geom = static_cast<const TTaskGeom*>(arena_.ptr(r_rgeom_));
    v.tstate = static_cast<const TTaskState*>(arena_.ptr(r_rstate_));
    v.ntasks = 1;
    // (1) production instantiation through the executor's single-task entry
    if (!upload_task()) return false;
    if (!exec_.run_single_task(v, 0, err)) return false;
    std::vector<real> prod_row(nb), prod_cols(static_cast<size_t>(kWNumCols));
    WCaseState cs_prod;
    if (!d2h(prod_row.data(), d2 + k0 * nb, nb * sizeof(real), "replay AC2 row", err) ||
        !d2h(&cs_prod, cases(), sizeof(WCaseState), "replay counters", err))
      return false;
    for (int32_t c = 0; c < kWNumCols; ++c)
      if (!d2h(&prod_cols[static_cast<size_t>(c)], dc + static_cast<size_t>(c) * np + k0, sizeof(real), "replay column", err)) return false;
    // (2) capture instantiation, same inputs
    if (!upload_task()) return false;
    std::vector<real> fill(static_cast<size_t>(wcap_buffer_reals(nb_)));
    wcap_fill_unwritten(fill.data(), static_cast<int64_t>(fill.size()));
    real* capbuf = static_cast<real*>(arena_.ptr(r_cap_));
    WCapture wc;
    wcap_bind(&wc, capbuf, nb_);
    if (!h2d(capbuf, fill.data(), fill.size() * sizeof(real), "capture fill", err) || !h2d(arena_.ptr(r_capst_), &wc, sizeof(WCapture), "capture header", err))
      return false;
    v.cap = static_cast<WCapture*>(arena_.ptr(r_capst_));
    w_capture_kernel<CapFn><<<1u, static_cast<unsigned>(exec_.metrics().threads_per_block)>>>(v, tg.rank, math::detail::u32_to_f32(0x7FC00BADu));
    if (!ok(cudaGetLastError(), "capture launch", err) || !ok(cudaDeviceSynchronize(), "capture sync", err)) return false;
    WCaseState cs;
    if (!d2h(&cs, cases(), sizeof(WCaseState), "replay counters", err) || !d2h(&wc, arena_.ptr(r_capst_), sizeof(WCapture), "capture header", err) ||
        !d2h(fill.data(), capbuf, fill.size() * sizeof(real), "capture", err))
      return false;
    std::memcpy(cnt, cs.counters, kWNumCounters * sizeof(unsigned long long));
    if (!d2h(ac2 + k0 * nb, d2 + k0 * nb, nb * sizeof(real), "replay AC2 row", err)) return false;
    for (int32_t c = 0; c < kWNumCols; ++c)
      if (!d2h(cols + static_cast<size_t>(c) * np + k0, dc + static_cast<size_t>(c) * np + k0, sizeof(real), "replay column", err)) return false;
    if (caph) wcap_unpack(wc, fill.data(), nb_, caph);
    // production == capture instantiation, bit for bit (state row, own columns, counters)
    if (std::memcmp(prod_row.data(), ac2 + k0 * nb, nb * sizeof(real)) != 0) return fail(err, "production and capture kernels differ (AC2 row)");
    for (int32_t c = 0; c < kWNumCols; ++c)
      if (std::memcmp(&prod_cols[static_cast<size_t>(c)], cols + static_cast<size_t>(c) * np + k0, sizeof(real)) != 0)
        return fail(err, "production and capture kernels differ (columns)");
    if (std::memcmp(cs_prod.counters, cs.counters, sizeof(cs.counters)) != 0) return fail(err, "production and capture kernels differ (counters)");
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
    r.queue_succ = m.queue_succ;
    r.arena_table = arena_.table(s_.budget_bytes);
    r.arena_bytes = arena_.planned_bytes();
    r.arena_allocations = arena_.allocations();
    r.arena_late_requests = arena_.late_requests();
    r.slots = m.slots;
    r.slot_high_water = m.slot_high_water;
    r.threads_per_block = m.threads_per_block;
    r.workers = m.workers;
    r.blocks = m.blocks;
    r.graph_nodes = m.graph_nodes;
    r.seconds_first_launch = m.seconds_first_launch;
    r.seconds_graph_build = m.seconds_graph_build;
    r.h2d_after_create = m.h2d_after_create;
    r.level_chunks = m.level_chunks;
    r.debug_launches = m.debug_launches;
    r.queue_tasks = m.queue_tasks;
    r.queue_failures = m.queue_failures;
    return r;
  }
  void destroy() override {
    exec_.destroy_graphs();
    arena_.release();
    created_ = false;
  }

 private:
  static bool fail(std::string* err, const char* m) {
    if (err) *err = std::string("windcap cuda executor: ") + m;
    return false;
  }
  static bool ok(cudaError_t e, const char* what, std::string* err) {
    if (e == cudaSuccess) return true;
    if (err) *err = std::string("cuda: ") + what + ": " + cudaGetErrorString(e);
    return false;
  }
  bool check_case(int32_t icase, std::string* err) const {
    if (!created_) return fail(err, "not created");
    if (icase < 0 || icase >= cap_) return fail(err, "case index out of range");
    return true;
  }
  bool h2d(void* dst, const void* src, uint64_t bytes, const char* what, std::string* err) {
    if (bytes == 0) return true;
    ++rep_.h2d_transfers;
    rep_.h2d_bytes += bytes;
    return ok(cudaMemcpy(dst, src, static_cast<size_t>(bytes), cudaMemcpyHostToDevice), what, err);
  }
  bool d2h(void* dst, const void* src, uint64_t bytes, const char* what, std::string* err) {
    if (bytes == 0) return true;
    ++rep_.d2h_transfers;
    rep_.d2h_bytes += bytes;
    return ok(cudaMemcpy(dst, src, static_cast<size_t>(bytes), cudaMemcpyDeviceToHost), what, err);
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
  CudaExecutor<PointFn, WViews, L, ActiveFpProfile> exec_;
  int r_ac2_ = -1, r_cols_ = -1, r_cases_ = -1, r_kwave_ = -1, r_cgo_ = -1, r_sinh2_ = -1, r_spec_ = -1, r_wpt_ = -1, r_dirdis_ = -1;
  int r_fzh_ = -1, r_fzp_ = -1, r_fzf_ = -1, r_coslat_ = -1, r_tanlat_ = -1, r_mom_ = -1, r_cap_ = -1, r_capst_ = -1, r_rgeom_ = -1, r_rstate_ = -1;
  int r_geom_[4] = {-1, -1, -1, -1}, r_tstate_[4] = {-1, -1, -1, -1};
  int32_t cap_ = 0, np_ = 0, nb_ = 0, mdc_ = 0, msc_ = 0;
  TParams last_p_{};
  bool synced_ = false;
  TExecReport rep_;
  bool created_ = false;
};

}  // namespace

std::unique_ptr<WExec> make_wexec_cuda() { return std::unique_ptr<WExec>(new CudaWExec()); }

}  // namespace swg
