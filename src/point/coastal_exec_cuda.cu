// CUDA coastal executor: adapter over CudaExecutor<CoastalPointFn<DirFast>, CViews> (same structure as the
// transport adapter src/point/texec_cuda.cu; DirFast, stationary only). Every executor (levels, graph, coop,
// queue) and mapping of the unified engine is available; one arena allocation; no allocation in the loop.
#include <cuda_runtime.h>

#include <chrono>
#include <cstddef>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "core/arena.h"
#include "core/executor_cuda.cuh"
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
namespace {

__global__ void c_zero_cols_kernel(real* cols, real* xcols, const int32_t* active_cases, int32_t nactive, int32_t npoint, int32_t nx,
                                   uint32_t colmask) {
  const int64_t per_case = static_cast<int64_t>(kNumCols + nx) * npoint;
  const int64_t total = static_cast<int64_t>(nactive) * per_case;
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= total) return;
  const int32_t compact = static_cast<int32_t>(i / per_case);
  const int64_t rem = i - static_cast<int64_t>(compact) * per_case;
  const int32_t col = static_cast<int32_t>(rem / npoint);
  const int64_t slot = active_cases[compact];
  if (col < kNumCols) {
    if ((colmask >> col) & 1u) cols[slot * kNumCols * npoint + rem] = real(0);
  } else {
    xcols[slot * nx * npoint + (rem - static_cast<int64_t>(kNumCols) * npoint)] = real(0);
  }
}

__global__ void c_sync_params_kernel(CaseState* cases, const int32_t* active_cases, int32_t nactive, TParams p) {
  const int32_t i = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
  if (i >= nactive) return;
  const int32_t slot = active_cases[i];
  cases[slot].params = p;
  cases[slot].predictor = p.predictor;
}

__global__ void c_reset_counters_kernel(CaseState* cases, unsigned long long* ccnt, int32_t capacity) {
  const int32_t i = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
  if (i >= capacity) return;
  cases[i].first_diag_packed = kNoDiagPacked;
  for (int32_t k = 0; k < kTNumCounters; ++k) cases[i].counters[k] = 0ull;
  for (int32_t k = 0; k < kCNumCounters; ++k) ccnt[static_cast<int64_t>(i) * kCNumCounters + k] = 0ull;
}

__global__ void c_moments_kernel(const real* ac2, const real* spcsig, real* out, int64_t n, int32_t mdc, int32_t msc) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  transport_moments(TBinView<const real, DirFast>{ac2 + i * (static_cast<int64_t>(mdc) * msc), mdc, msc}, spcsig, mdc, msc, &out[2 * i],
                    &out[2 * i + 1]);
}

double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

void* device_alloc(uint64_t bytes, void*) {
  void* p = nullptr;
  const uint64_t sz = bytes > 0 ? bytes : 256ull;
  return cudaMalloc(&p, static_cast<size_t>(sz)) == cudaSuccess ? p : nullptr;
}
void device_free(void* p, void*) { cudaFree(p); }

class CudaCExec final : public CExec {
 public:
  using L = DirFast;
  using PointFn = CoastalPointFn<L, ActiveFpProfile, SWG_COASTAL_MUTANTS != 0>;

  ~CudaCExec() override { destroy(); }
  const char* name() const override { return "cuda"; }

  bool create_coastal(const TExecSpec& spec, const CTables& ct, std::string* err) override {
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
    if (!exec_.plan_and_reserve(cap_, t.exec_sched, ucfg, ct.ws_reals, kTSlotGuard, 0, 0, &arena_, err)) return false;
    const DeviceCaps& caps = exec_.caps();
    rep_.device = caps.name + " sm_" + std::to_string(caps.cc_major) + std::to_string(caps.cc_minor);
    rep_.seconds_context = exec_.metrics().seconds_context;
    const double t1 = now();

    uint64_t state_bytes = 0, cols_bytes = 0, tbl_bytes = 0, spec_bytes = 0, cs_bytes = 0, mom_bytes = 0, dep_bytes = 0, sbot_bytes = 0,
             af_bytes = 0, x_bytes = 0, cc_bytes = 0;
    const int64_t cap_alloc = cap_ > 0 ? cap_ : 1;
    const int64_t rsz = static_cast<int64_t>(sizeof(real));
    if (!region_bytes(static_cast<int64_t>(cap_) * np_, static_cast<int64_t>(nb_) * rsz, "AC2", &state_bytes, err) ||
        !region_bytes(static_cast<int64_t>(cap_) * kNumCols, static_cast<int64_t>(np_) * rsz, "columns", &cols_bytes, err) ||
        !region_bytes(np_, static_cast<int64_t>(t.msc) * rsz, "wave tables", &tbl_bytes, err) ||
        !region_bytes(static_cast<int64_t>(4) * t.msc + static_cast<int64_t>(2) * t.mdc, rsz, "spectral tables", &spec_bytes, err) ||
        !region_bytes(cap_alloc, static_cast<int64_t>(sizeof(CaseState)), "CaseState", &cs_bytes, err) ||
        !region_bytes(static_cast<int64_t>(cap_) * np_, static_cast<int64_t>(2) * rsz, "convergence record", &mom_bytes, err) ||
        !region_bytes(np_, rsz, "DEP2", &dep_bytes, err) ||
        !region_bytes(static_cast<int64_t>(ct.sbot.size()), static_cast<int64_t>(sizeof(SbotEntry)), "SBOT", &sbot_bytes, err) ||
        !region_bytes(static_cast<int64_t>(ct.af11.size()), rsz, "AF11", &af_bytes, err) ||
        !region_bytes(static_cast<int64_t>(cap_) * nx_, static_cast<int64_t>(np_) * rsz, "ADDDIS columns", &x_bytes, err) ||
        !region_bytes(cap_alloc, static_cast<int64_t>(kCNumCounters * sizeof(unsigned long long)), "coastal counters", &cc_bytes, err))
      return false;
    if (cap_ > 0) {
      if (!helper_blocks(static_cast<int64_t>(cap_) * (kNumCols + nx_) * np_, exec_.helper_threads(), caps.max_grid_x, "zero cols", err) ||
          !helper_blocks(static_cast<int64_t>(cap_) * np_, exec_.helper_threads(), caps.max_grid_x, "moments", err) ||
          !helper_blocks(cap_, exec_.helper_threads(), caps.max_grid_x, "sync params", err))
        return false;
    }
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
    r_rgeom_ = arena_.reserve("replay geom (D1)", sizeof(TTaskGeom));
    r_rstate_ = arena_.reserve("replay state (D1)", sizeof(TTaskState));
    r_mom_ = arena_.reserve("convergence record [B][k][2]", mom_bytes);
    r_dep_ = arena_.reserve("DEP2 [k]", dep_bytes);
    r_sbot_ = arena_.reserve("SBOT [k][is]", sbot_bytes);
    r_af_ = arena_.reserve("AF11 [is]", af_bytes);
    r_x_ = arena_.reserve("ADDDIS columns [B][nx][k]", x_bytes);
    r_cc_ = arena_.reserve("coastal counters [B]", cc_bytes);

    size_t free_b = 0, total_b = 0;
    if (!ok(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo", err)) return false;
    if (!arena_.admit(spec.budget_bytes, err)) return false;
    if (!arena_.admit(static_cast<uint64_t>(free_b), err)) return false;
    if (!arena_.commit(device_alloc, device_free, nullptr, err)) return false;
    const double t2 = now();
    rep_.seconds_arena = t2 - t1;

    if (tbl_bytes > 0) {
      if (!h2d(arena_.ptr(r_kwave_), t.kwave.data(), tbl_bytes, "KWAVE", err) || !h2d(arena_.ptr(r_cgo_), t.cgo.data(), tbl_bytes, "CGO", err) ||
          !h2d(arena_.ptr(r_sinh2_), t.sinh2.data(), tbl_bytes, "SINH2", err))
        return false;
    }
    std::vector<real> sp(static_cast<size_t>(4 * t.msc + 2 * t.mdc));
    std::memcpy(sp.data(), spec.spcsig, static_cast<size_t>(t.msc) * sizeof(real));
    std::memcpy(sp.data() + t.msc, t.sigpow.data(), static_cast<size_t>(3 * t.msc) * sizeof(real));
    std::memcpy(sp.data() + 4 * t.msc, t.ecos.data(), static_cast<size_t>(t.mdc) * sizeof(real));
    std::memcpy(sp.data() + 4 * t.msc + t.mdc, t.esin.data(), static_cast<size_t>(t.mdc) * sizeof(real));
    if (!h2d(arena_.ptr(r_spec_), sp.data(), sp.size() * sizeof(real), "spectral tables", err)) return false;
    for (int s = 0; s < 4; ++s) {
      if (!t.level_geom[s].empty() &&
          !h2d(arena_.ptr(r_geom_[s]), t.level_geom[s].data(), t.level_geom[s].size() * sizeof(TTaskGeom), "task geom", err))
        return false;
      if (!t.level_state[s].empty() &&
          !h2d(arena_.ptr(r_tstate_[s]), t.level_state[s].data(), t.level_state[s].size() * sizeof(TTaskState), "task state", err))
        return false;
    }
    if (!h2d(arena_.ptr(r_dep_), ct.dep2.data(), dep_bytes, "DEP2", err) || !h2d(arena_.ptr(r_sbot_), ct.sbot.data(), sbot_bytes, "SBOT", err) ||
        !h2d(arena_.ptr(r_af_), ct.af11.data(), af_bytes, "AF11", err))
      return false;
    std::vector<CaseState> init_cs(static_cast<size_t>(cap_alloc));
    for (int32_t c = 0; c < cap_alloc; ++c) {
      init_cs[static_cast<size_t>(c)].logical_id = c;
      init_cs[static_cast<size_t>(c)].resident_slot = c;
      init_cs[static_cast<size_t>(c)].params = t.params;
      init_cs[static_cast<size_t>(c)].predictor = t.params.predictor;
      init_cs[static_cast<size_t>(c)].first_diag_packed = kNoDiagPacked;
    }
    if (!h2d(arena_.ptr(r_cases_), init_cs.data(), cs_bytes, "CaseState", err)) return false;
    if (cols_bytes > 0 && !ok(cudaMemset(arena_.ptr(r_cols_), 0, static_cast<size_t>(cols_bytes)), "clear columns", err)) return false;
    if (x_bytes > 0 && !ok(cudaMemset(arena_.ptr(r_x_), 0, static_cast<size_t>(x_bytes)), "clear ADDDIS columns", err)) return false;
    if (!ok(cudaMemset(arena_.ptr(r_cc_), 0, static_cast<size_t>(cc_bytes)), "clear coastal counters", err)) return false;
    if (!exec_.upload_and_finalize(nullptr, kTCanaryBits, [this](int s) { return this->views(s); }, err)) return false;
    if (!ok(cudaDeviceSynchronize(), "sync after upload", err)) return false;
    params_synced_ = false;
    rep_.seconds_upload = now() - t2;
    created_ = true;
    return true;
  }

  bool upload_state(int32_t icase, const real* ac2, const real* ac1, std::string* err) override {
    if (!check_case(icase, err)) return false;
    if (ac1) return fail(err, "AC1 is not resident");
    const size_t n = static_cast<size_t>(np_) * static_cast<size_t>(nb_);
    return !ac2 || h2d(static_cast<real*>(arena_.ptr(r_ac2_)) + static_cast<size_t>(icase) * n, ac2, n * sizeof(real), "AC2", err);
  }
  bool upload_cols(int32_t icase, const real* cols, std::string* err) override {
    if (!check_case(icase, err)) return false;
    const size_t n = static_cast<size_t>(kNumCols) * static_cast<size_t>(np_);
    return h2d(static_cast<real*>(arena_.ptr(r_cols_)) + static_cast<size_t>(icase) * n, cols, n * sizeof(real), "columns", err);
  }
  bool download_state(int32_t icase, real* ac2, real* ac1, real* cols, std::string* err) override {
    if (!check_case(icase, err)) return false;
    if (exec_.is_fatal()) return fail(err, exec_.fatal_error().c_str());
    if (ac1) return fail(err, "AC1 is not resident");
    const size_t n = static_cast<size_t>(np_) * static_cast<size_t>(nb_);
    if (ac2 && !d2h(ac2, static_cast<real*>(arena_.ptr(r_ac2_)) + static_cast<size_t>(icase) * n, n * sizeof(real), "AC2", err)) return false;
    const size_t nc = static_cast<size_t>(kNumCols) * static_cast<size_t>(np_);
    if (cols && !d2h(cols, static_cast<real*>(arena_.ptr(r_cols_)) + static_cast<size_t>(icase) * nc, nc * sizeof(real), "columns", err))
      return false;
    return true;
  }
  bool download_xcols(int32_t icase, real* xcols, std::string* err) override {
    if (!check_case(icase, err)) return false;
    if (exec_.is_fatal()) return fail(err, exec_.fatal_error().c_str());
    const size_t n = static_cast<size_t>(nx_) * static_cast<size_t>(np_);
    return d2h(xcols, static_cast<real*>(arena_.ptr(r_x_)) + static_cast<size_t>(icase) * n, n * sizeof(real), "ADDDIS columns", err);
  }
  bool upload_xcols(int32_t icase, const real* xcols, std::string* err) override {
    if (!check_case(icase, err)) return false;
    const size_t n = static_cast<size_t>(nx_) * static_cast<size_t>(np_);
    return h2d(static_cast<real*>(arena_.ptr(r_x_)) + static_cast<size_t>(icase) * n, xcols, n * sizeof(real), "ADDDIS columns", err);
  }
  bool set_active(const int32_t* slots, int32_t n, std::string* err, const int32_t* logical_ids = nullptr) override {
    if (!created_) return fail(err, "not created");
    if (!exec_.set_active(slots, n, [this](int s) { return this->views(s); }, err, logical_ids)) return false;
    params_synced_ = false;
    return true;
  }
  int32_t active_count() const override { return created_ ? exec_.nactive() : 0; }
  bool set_case_state(int32_t icase, const CaseState& cs_in, bool reset_cnt, std::string* err) override {
    if (!check_case(icase, err)) return false;
    if (exec_.is_fatal()) return fail(err, exec_.fatal_error().c_str());
    CaseState tmp = cs_in;
    tmp.resident_slot = icase;
    tmp.params.predictor = tmp.predictor;
    CaseState* dst = static_cast<CaseState*>(arena_.ptr(r_cases_)) + icase;
    if (reset_cnt) {
      tmp.first_diag_packed = kNoDiagPacked;
      std::memset(tmp.counters, 0, sizeof(tmp.counters));
      if (!h2d(dst, &tmp, sizeof(CaseState), "CaseState", err)) return false;
      unsigned long long z[kCNumCounters] = {};
      if (!h2d(ccnt_dev(icase), z, sizeof z, "coastal counters", err)) return false;
    } else {
      if (!h2d(dst, &tmp, offsetof(CaseState, first_diag_packed), "CaseState header", err)) return false;
    }
    params_synced_ = false;
    return true;
  }
  bool get_case_state(int32_t icase, CaseState* cs_out, std::string* err) override {
    if (!check_case(icase, err)) return false;
    if (!cs_out) return fail(err, "null CaseState pointer");
    return d2h(cs_out, static_cast<const CaseState*>(arena_.ptr(r_cases_)) + icase, sizeof(CaseState), "CaseState", err);
  }
  bool reset_counters(std::string* err) override {
    if (!created_) return fail(err, "not created");
    if (cap_ == 0) return true;
    const unsigned ht = static_cast<unsigned>(exec_.helper_threads());
    const unsigned blocks = static_cast<unsigned>((static_cast<int64_t>(cap_) + ht - 1) / ht);
    c_reset_counters_kernel<<<blocks, ht>>>(static_cast<CaseState*>(arena_.ptr(r_cases_)), ccnt_dev(0), cap_);
    ++rep_.aux_launches;
    return ok(cudaGetLastError(), "reset counters", err) && ok(cudaDeviceSynchronize(), "sync reset counters", err);
  }
  // SWCOMP (swancom1.ftn:1495-1529): the zero list incl. every ADDDIS column, for the active cases (one launch)
  bool zero_cols(uint32_t colmask, std::string* err) override {
    if (!created_) return fail(err, "not created");
    if (exec_.is_fatal()) return fail(err, exec_.fatal_error().c_str());
    const int32_t nact = exec_.nactive();
    if (nact == 0) return true;
    const int64_t total = static_cast<int64_t>(nact) * (kNumCols + nx_) * np_;
    const unsigned ht = static_cast<unsigned>(exec_.helper_threads());
    const unsigned blocks = static_cast<unsigned>((total + ht - 1) / ht);
    c_zero_cols_kernel<<<blocks, ht>>>(static_cast<real*>(arena_.ptr(r_cols_)), static_cast<real*>(arena_.ptr(r_x_)), exec_.case_list_dev(), nact,
                                       np_, nx_, colmask);
    ++rep_.aux_launches;
    return ok(cudaGetLastError(), "zero columns", err);
  }
  bool sweep(int s, const TParams& p, const int32_t* order, std::string* err) override {
    if (!created_) return fail(err, "not created");
    if (!PointFn::kHasMutants && p.mutant != 0) return fail(err, "gate mutants are compiled out of this build");
    if (order) return fail(err, "the cuda executor runs the level/DAG schedule only");
    if (s < 0 || s >= 4) return fail(err, "sweep out of range");
    const int32_t nact = exec_.nactive();
    if (nact == 0) return true;
    if (!params_synced_ || std::memcmp(&p, &last_params_, sizeof(TParams)) != 0) {
      const unsigned ht = static_cast<unsigned>(exec_.helper_threads());
      const unsigned blocks = static_cast<unsigned>((static_cast<int64_t>(nact) + ht - 1) / ht);
      c_sync_params_kernel<<<blocks, ht>>>(static_cast<CaseState*>(arena_.ptr(r_cases_)), exec_.case_list_dev(), nact, p);
      if (!ok(cudaGetLastError(), "sync case params", err)) return false;
      ++rep_.aux_launches;
      last_params_ = p;
      params_synced_ = true;
    }
    return sweep_batch(s, nullptr, err);
  }
  bool sweep_batch(int s, const int32_t* order, std::string* err) override {
    if (!created_) return fail(err, "not created");
    if (order) return fail(err, "the cuda executor runs the level/DAG schedule only");
    if (s < 0 || s >= 4) return fail(err, "sweep out of range");
    if (exec_.nactive() == 0) return true;
    const CViews v = views(s);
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
    const unsigned blocks = static_cast<unsigned>((n + ht - 1) / ht);
    c_moments_kernel<<<blocks, ht>>>(static_cast<const real*>(arena_.ptr(r_ac2_)), static_cast<const real*>(arena_.ptr(r_spec_)),
                                     static_cast<real*>(arena_.ptr(r_mom_)), n, mdc_, msc_);
    ++rep_.aux_launches;
    if (!ok(cudaGetLastError(), "moments", err)) return false;
    const uint64_t bytes = static_cast<uint64_t>(n) * 2 * sizeof(real);
    if (!d2h(m, arena_.ptr(r_mom_), bytes, "convergence record", err)) return false;
    ++rep_.conv_d2h_transfers;
    rep_.conv_d2h_bytes += bytes;
    return true;
  }
  bool copy_ac1(std::string* err) override { return fail(err, "AC1 is not resident (stationary coastal slice)"); }
  bool scatter(int32_t, const int32_t*, const real*, int32_t, std::string* err) override {
    return fail(err, "no boundary scatter in the stationary coastal slice");
  }
  bool case_counters(int32_t icase, unsigned long long out[kTNumCounters], FirstDiag* first_diag, std::string* err) override {
    if (!check_case(icase, err)) return false;
    if (!exec_.queue_verify(err)) return false;
    CaseState cs{};
    if (!get_case_state(icase, &cs, err)) return false;
    if (out) std::memcpy(out, cs.counters, kTNumCounters * sizeof(unsigned long long));
    if (first_diag) *first_diag = unpack_first_diag(cs.first_diag_packed);
    return true;
  }
  bool counters(unsigned long long out[kTNumCounters], std::string* err) override {
    if (!created_) return fail(err, "not created");
    std::memset(out, 0, kTNumCounters * sizeof(unsigned long long));
    if (!exec_.queue_verify(err)) return false;
    if (!exec_.download_xstats(err)) return false;
    if (cap_ == 0) return true;
    std::vector<CaseState> all(static_cast<size_t>(cap_));
    if (!d2h(all.data(), arena_.ptr(r_cases_), static_cast<size_t>(cap_) * sizeof(CaseState), "case counters", err)) return false;
    for (int32_t c = 0; c < cap_; ++c)
      for (int32_t i = 0; i < kTNumCounters; ++i) out[i] += all[static_cast<size_t>(c)].counters[i];
    return true;
  }
  bool coastal_counters(int32_t icase, unsigned long long out[kCNumCounters], std::string* err) override {
    if (!created_) return fail(err, "not created");
    std::memset(out, 0, kCNumCounters * sizeof(unsigned long long));
    if (cap_ == 0) return true;
    std::vector<unsigned long long> all(static_cast<size_t>(cap_) * kCNumCounters);
    if (!d2h(all.data(), ccnt_dev(0), all.size() * sizeof(unsigned long long), "coastal counters", err)) return false;
    for (int32_t c = 0; c < cap_; ++c) {
      if (icase >= 0 && c != icase) continue;
      for (int32_t i = 0; i < kCNumCounters; ++i) out[i] += all[static_cast<size_t>(c) * kCNumCounters + i];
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
      const size_t o = static_cast<size_t>(t.k[i] - 1) * nb;
      if (!h2d(d2 + o, ac2 + o, nb * sizeof(real), "replay AC2 row", err)) return false;
    }
    const size_t k0 = static_cast<size_t>(t.k[0] - 1);
    for (int32_t c = 0; c < kNumCols; ++c)
      if (!h2d(dc + static_cast<size_t>(c) * np + k0, cols + static_cast<size_t>(c) * np + k0, sizeof(real), "replay column", err)) return false;
    for (int32_t x = 0; x < nx_; ++x)
      if (!h2d(dx + static_cast<size_t>(x) * np + k0, xcols + static_cast<size_t>(x) * np + k0, sizeof(real), "replay ADDDIS column", err))
        return false;
    const TTaskGeom tg = task_geom_of(t);
    const TTaskState ts = task_state_of(t);
    if (!h2d(arena_.ptr(r_rgeom_), &tg, sizeof(TTaskGeom), "replay geom", err) ||
        !h2d(arena_.ptr(r_rstate_), &ts, sizeof(TTaskState), "replay state", err))
      return false;
    CaseState cs0{};
    cs0.params = p;
    cs0.predictor = p.predictor;
    cs0.first_diag_packed = kNoDiagPacked;
    if (!h2d(arena_.ptr(r_cases_), &cs0, sizeof(CaseState), "replay CaseState", err)) return false;
    unsigned long long z[kCNumCounters] = {};
    if (!h2d(ccnt_dev(0), z, sizeof z, "replay coastal counters", err)) return false;
    params_synced_ = false;
    CViews v = views(0);
    v.geom = static_cast<const TTaskGeom*>(arena_.ptr(r_rgeom_));
    v.tstate = static_cast<const TTaskState*>(arena_.ptr(r_rstate_));
    v.ntasks = 1;
    if (!exec_.run_single_task(v, 0, err)) return false;
    if (!d2h(&cs0, arena_.ptr(r_cases_), sizeof(CaseState), "replay CaseState out", err)) return false;
    std::memcpy(cnt, cs0.counters, kTNumCounters * sizeof(unsigned long long));
    if (!d2h(cc_out, ccnt_dev(0), kCNumCounters * sizeof(unsigned long long), "replay coastal counters out", err)) return false;
    if (!d2h(ac2 + k0 * nb, d2 + k0 * nb, nb * sizeof(real), "replay AC2 row", err)) return false;
    for (int32_t c = 0; c < kNumCols; ++c)
      if (!d2h(cols + static_cast<size_t>(c) * np + k0, dc + static_cast<size_t>(c) * np + k0, sizeof(real), "replay column", err)) return false;
    for (int32_t x = 0; x < nx_; ++x)
      if (!d2h(xcols + static_cast<size_t>(x) * np + k0, dx + static_cast<size_t>(x) * np + k0, sizeof(real), "replay ADDDIS column", err))
        return false;
    const size_t ws_n = static_cast<size_t>(exec_.slot_stride() - 2 * exec_.slot_guard());
    return d2h(slot, exec_.slots_ptr() + exec_.slot_guard(), ws_n * sizeof(real), "replay workspace", err);
  }
  int32_t slot_reals() const override { return created_ ? exec_.slot_stride() - 2 * exec_.slot_guard() : 0; }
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
    r.residency_blocks = m.residency_blocks;
    r.smem_bytes = m.smem_bytes;
    r.graph_nodes = m.graph_nodes;
    r.graph_device_bytes = m.graph_device_bytes;
    r.seconds_first_launch = m.seconds_first_launch;
    r.seconds_graph_build = m.seconds_graph_build;
    r.seconds_graph_update = m.seconds_graph_update;
    r.h2d_after_create = m.h2d_after_create;
    r.level_chunks = m.level_chunks;
    r.debug_launches = m.debug_launches;
    r.canary_checks = m.canary_checks;
    r.queue_tasks = m.queue_tasks;
    r.queue_atomics = m.queue_atomics;
    r.queue_empty_polls = m.queue_empty_polls;
    r.queue_sweeps = m.queue_sweeps;
    r.queue_failures = m.queue_failures;
    r.queue_first_error = m.queue_first_error;
    return r;
  }
  void destroy() override {
    exec_.destroy_graphs();
    arena_.release();
    created_ = false;
  }

 private:
  static bool fail(std::string* err, const char* m) {
    if (err) *err = std::string("cuda coastal executor: ") + m;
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
  unsigned long long* ccnt_dev(int32_t c) const {
    return static_cast<unsigned long long*>(arena_.ptr(r_cc_)) + static_cast<size_t>(c) * kCNumCounters;
  }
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
    v.ccnt = ccnt_dev(0);
    return v;
  }

  TExecSpec s_;
  const CTables* ct_ = nullptr;
  Arena arena_;
  CudaExecutor<PointFn, CViews, L, ActiveFpProfile> exec_;
  int r_ac2_ = -1, r_cols_ = -1, r_cases_ = -1, r_kwave_ = -1, r_cgo_ = -1, r_sinh2_ = -1, r_spec_ = -1;
  int r_geom_[4] = {-1, -1, -1, -1}, r_tstate_[4] = {-1, -1, -1, -1};
  int r_mom_ = -1, r_rgeom_ = -1, r_rstate_ = -1, r_dep_ = -1, r_sbot_ = -1, r_af_ = -1, r_x_ = -1, r_cc_ = -1;
  int32_t cap_ = 0, np_ = 0, nb_ = 0, mdc_ = 0, msc_ = 0, nx_ = 0;
  TParams last_params_{};
  bool params_synced_ = false;
  TExecReport rep_;
  bool created_ = false;
};

}  // namespace

#if SWG_COASTAL_MUTANTS
std::unique_ptr<CExec> make_cexec_cuda_mut() { return std::unique_ptr<CExec>(new CudaCExec()); }
#else
std::unique_ptr<CExec> make_cexec_cuda() { return std::unique_ptr<CExec>(new CudaCExec()); }
#endif

}  // namespace swg
