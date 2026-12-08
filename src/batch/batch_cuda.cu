// CUDA backend of the inverse-batch engine (lane m2-inverse-engine): one device arena (one cudaMalloc at create,
// nothing allocated afterwards), the unified CudaExecutor over GroupedCoastalFn (every executor/mapping of the
// engine), and the GPU update_bathymetry(): three kernels per group update (DEP2 per point, KWAVE/CGO/SINH2/SBOT
// per (point, IS), task state per task of all four sweeps) from the single-source functions of batch_bathy.h.
//
// Stream contract: every engine operation runs on the legacy default stream (as the CudaExecutor). A consumer on
// another stream orders itself after the engine with stream_wait(stream) (event recorded on stream 0, waited on
// the consumer stream: no host block); a reader declares its reads with reader_fence(stream) (event recorded on
// the reader's stream, waited on stream 0 at once, so every later engine mutation is ordered after the reads).
#include <cuda_runtime.h>

#include <cstddef>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "batch/batch_exec.h"
#include "batch/batch_grouped.h"
#include "core/arena.h"
#include "point/texec.h"
#include "core/executor_cuda.cuh"
#include "phys/coastal_point.h"
#include "phys/transport_point.h"

namespace swg {
namespace batch {
namespace {

// ---- update_bathymetry kernels ---------------------------------------------------------------------------------

__device__ __forceinline__ void add_counts(unsigned long long* dst, const int32_t* c) {
#pragma unroll
  for (int32_t j = 0; j < kBNumCounters; ++j)
    if (c[j] != 0) atomicAdd(&dst[j], static_cast<unsigned long long>(c[j]));
}

// DEP2 of every compressed point k (slot 1 keeps the base value)
__global__ void b_dep2_kernel(const float* botlev, int32_t layout, const int32_t* knode, int32_t np, float wlev, float dep_slot1, float depmin,
                              real* dep2, float* set_bot, unsigned long long* cnt) {
  const int32_t k = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
  if (k >= np) return;
  int32_t c[kBNumCounters] = {};
  if (k == 0) {
    dep2[0] = dep_slot1;
    set_bot[0] = 0.f;
    if (dep_slot1 > depmin) c[kBCntSlot1Wet] = 1;
  } else {
    const float bot = layout == 0 ? botlev[knode[k]] : botlev[k];
    set_bot[k] = bot;  // the set's own compressed BOTLEV (parameter-only updates rebuild from it)
    if (!b_finite(bot)) c[kBCntNonFinite] += 1;
    const float d = bathy_depth(bot, wlev);
    dep2[k] = d;
    if (!b_finite(d)) c[kBCntNonFinite] += 1;
    if (d > depmin) c[kBCntWet] = 1;
  }
  add_counts(cnt, c);
}

__global__ void b_entry_kernel(const real* dep2, const real* sig, int32_t np, int32_t msc, float grav, float depmin, int32_t ibot, float cfbot,
                               int32_t mutant, real* kw, real* cg, real* s2, SbotEntry* sbot, unsigned long long* cnt) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= static_cast<int64_t>(np) * msc) return;
  const int32_t k = static_cast<int32_t>(i / msc), is = static_cast<int32_t>(i - static_cast<int64_t>(k) * msc);
  int32_t c[kBNumCounters] = {};
  const BathyEntry e = bathy_entry(dep2[k], sig[is], grav, depmin, ibot, cfbot, c, mutant);
  kw[i] = e.kw;
  cg[i] = e.cg;
  s2[i] = e.s2;
  if (sbot) sbot[i] = SbotEntry{e.facb, e.sbot_on};
  add_counts(cnt, c);
}

// task state of every task of the four sweeps (geometry and state arrays are sweep-concatenated)
__global__ void b_task_kernel(const BTaskGeo* geo, int64_t ntot, BTaskParams bp, const real* dep2, const real* cgo, int32_t msc, const real* ecos,
                              const real* esin, int32_t mutant, TTaskState* ts, unsigned long long* cnt) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= ntot) return;
  int32_t c[kBNumCounters] = {};
  ts[i] = bathy_task_state(geo[i], bp, dep2, dep2, cgo, msc, ecos, esin, c, mutant);
  add_counts(cnt, c);
}

// ---- case and iteration helpers ---------------------------------------------------------------------------------

__global__ void b_write_bnd_kernel(real* ac2_slot, const real* rows, const int32_t* bnd_k, int32_t nbnd, int32_t nb, int32_t mutant) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= static_cast<int64_t>(nbnd) * nb) return;
  const int32_t b = static_cast<int32_t>(i / nb), j = static_cast<int32_t>(i - static_cast<int64_t>(b) * nb);
  int32_t row = b;
#if defined(SWG_BATCH_MUTANTS) && SWG_BATCH_MUTANTS
  if (mutant == kBMutBoundaryShift) row = (b + 1) % nbnd;
#else
  (void)mutant;
#endif
  ac2_slot[static_cast<int64_t>(bnd_k[row]) * nb + j] = rows[i];
}

__global__ void b_begin_iter_kernel(CaseState* cases, const int32_t* active, int32_t nact, TParams tp, int32_t iter) {
  const int32_t i = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
  if (i >= nact) return;
  CaseState& cs = cases[active[i]];
  cs.params = tp;
  // swancom1.ftn:3455: SPREDT in iteration 1 of a stationary solve unless ICOND = 4 (INIT HOTSTART)
  cs.predictor = (cs.icond != 4 && iter == 1) ? 1 : 0;
  cs.params.predictor = cs.predictor;
  cs.iter = iter;
}

__global__ void b_zero_cols_kernel(real* cols, real* xcols, const int32_t* active, int32_t nact, int32_t np, int32_t nx, uint32_t colmask) {
  const int64_t per = static_cast<int64_t>(kNumCols + nx) * np;
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= static_cast<int64_t>(nact) * per) return;
  const int32_t a = static_cast<int32_t>(i / per);
  const int64_t rem = i - static_cast<int64_t>(a) * per;
  const int32_t col = static_cast<int32_t>(rem / np);
  const int64_t slot = active[a];
  if (col < kNumCols) {
    if ((colmask >> col) & 1u) cols[slot * kNumCols * np + rem] = real(0);
  } else {
    xcols[slot * nx * np + (rem - static_cast<int64_t>(kNumCols) * np)] = real(0);
  }
}

__global__ void b_moments_kernel(const real* ac2, const real* spcsig, const int32_t* active, int32_t nact, int32_t np, int32_t mdc, int32_t msc, real* out) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= static_cast<int64_t>(nact) * np) return;
  const int32_t a = static_cast<int32_t>(i / np);
  const int64_t k = i - static_cast<int64_t>(a) * np;
  const int64_t nb = static_cast<int64_t>(mdc) * msc;
  const real* row = ac2 + (static_cast<int64_t>(active[a]) * np + k) * nb;
  transport_moments(TBinView<const real, DirFast>{row, mdc, msc}, spcsig, mdc, msc, &out[2 * i], &out[2 * i + 1]);
}

// ROI columns of the listed slots: [dep2 of the slot's set, QB, DISSURF (ADDDIS JDSXS), UBOT]
__global__ void b_gather_roi_kernel(const int32_t* list, int32_t n, const int32_t* case_set, const real* dep2, const real* cols, const real* xcols,
                                    int32_t np, int32_t nx, int32_t dsxs_slot, int32_t mutant, real* roi) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= static_cast<int64_t>(n) * 4 * np) return;
  const int32_t a = static_cast<int32_t>(i / (4 * static_cast<int64_t>(np)));
  const int64_t rem = i - static_cast<int64_t>(a) * 4 * np;
  const int32_t q = static_cast<int32_t>(rem / np);
  const int64_t k = rem - static_cast<int64_t>(q) * np;
  const int64_t c = list[a];
  real v = real(0);
  int32_t qcol = kColQB;
#if defined(SWG_BATCH_MUTANTS) && SWG_BATCH_MUTANTS
  if (mutant == kBMutRoiSwap) qcol = kColUBOT;
#else
  (void)mutant;
#endif
  if (q == 0) v = dep2[static_cast<int64_t>(case_set[c]) * np + k];
  else if (q == 1) v = cols[(c * kNumCols + qcol) * np + k];
  else if (q == 2) v = dsxs_slot >= 0 ? xcols[(c * nx + dsxs_slot) * np + k] : real(0);
  else v = cols[(c * kNumCols + kColUBOT) * np + k];
  roi[c * 4 * np + rem] = v;
}

void* device_alloc(uint64_t bytes, void*) {
  void* p = nullptr;
  return cudaMalloc(&p, static_cast<size_t>(bytes > 0 ? bytes : 256ull)) == cudaSuccess ? p : nullptr;
}
void device_free(void* p, void*) { cudaFree(p); }

bool fail(std::string* err, const std::string& m) {
  if (err) *err = "batch cuda: " + m;
  return false;
}
bool ok(cudaError_t e, const char* what, std::string* err) {
  if (e == cudaSuccess) return true;
  return fail(err, std::string(what) + ": " + cudaGetErrorString(e));
}

class CudaBExec final : public BExec {
 public:
  using L = DirFast;
  using Fn = GroupedCoastalFn<L, ActiveFpProfile>;

  ~CudaBExec() override {
    if (done_ev_) cudaEventDestroy(done_ev_);
    if (fence_ev_) cudaEventDestroy(fence_ev_);
    if (created_) cudaDeviceSynchronize();
    arena_.release();
  }
  const char* name() const override { return "cuda"; }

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
    ucfg.mapping = "cta";
    ucfg.layout = L::name();
    ucfg.device_ordinal = p.device;
    if (!exec_.plan_and_reserve(p.cap, p.sched, ucfg, p.ws_reals, kTSlotGuard, 0, 0, &arena_, err)) return false;
    const DeviceCaps& caps = exec_.caps();
    st_.device = caps.name + " sm_" + std::to_string(caps.cc_major) + std::to_string(caps.cc_minor);
    const int64_t rs = static_cast<int64_t>(sizeof(real));
    const int64_t cap = p.cap, ns = p.nsets;
    const int64_t nodes = static_cast<int64_t>(p.mxc) * p.myc;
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
        !R("task geo (update) [tasks]", ts_total_, static_cast<int64_t>(sizeof(BTaskGeo)), &r_bgeo_) ||
        !R("base task state (mutant 3)", p.mutant == kBMutStaleState ? ts_total_ : 0, static_cast<int64_t>(sizeof(TTaskState)), &r_bts_) ||
        !R("AF11", static_cast<int64_t>(p.af11.size()), rs, &r_af_) || !R("ADDDIS columns [B][nx][k]", cap * p.cp.nx, np_ * rs, &r_x_) ||
        !R("coastal counters [B]", cap, static_cast<int64_t>(kCNumCounters * sizeof(unsigned long long)), &r_cc_) ||
        !R("boundary rows [B][nbnd][nb]", cap * nbnd_, nb_ * rs, &r_bnd_) || !R("boundary k [nbnd]", nbnd_, 4, &r_bndk_) ||
        !R("ROI columns [B][4][k]", cap * 4, np_ * rs, &r_roi_) || !R("cold columns [6][k]", kNumCols, np_ * rs, &r_bcols_) ||
        !R("knode [k]", np_, 4, &r_knode_) || !R("BOTLEV staging [nodes]", nodes > np_ ? nodes : np_, rs, &r_bot_) ||
        !R("update counters", kBNumCounters, 8, &r_ucnt_) || !R("convergence record [B][k][2]", cap * np_, 2 * rs, &r_mom_) ||
        !R("slot list [B]", cap, 4, &r_list_))
      return false;
    const int32_t ht = exec_.helper_threads();
    if (!helper_blocks(cap * (kNumCols + p.cp.nx) * np_, ht, caps.max_grid_x, "zero cols", err) ||
        !helper_blocks(cap * np_, ht, caps.max_grid_x, "moments", err) || !helper_blocks(cap * 4 * np_, ht, caps.max_grid_x, "gather", err) ||
        !helper_blocks(tbl_, ht, caps.max_grid_x, "entries", err) || !helper_blocks(ts_total_, ht, caps.max_grid_x, "task state", err) ||
        !helper_blocks(static_cast<int64_t>(nbnd_) * nb_, ht, caps.max_grid_x, "boundary", err))
      return false;
    if (p.plan_only) return true;
    size_t free_b = 0, total_b = 0;
    if (!ok(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo", err)) return false;
    if (p.budget && !arena_.admit(p.budget, err)) return false;
    if (!arena_.admit(static_cast<uint64_t>(free_b), err)) return false;
    if (!arena_.commit(device_alloc, device_free, nullptr, err)) return false;
    for (int r : {r_ac2_, r_cols_, r_x_, r_cc_, r_roi_, r_kw_, r_cg_, r_s2_, r_dep_, r_ts_, r_cset_, r_sbot_, r_ucnt_})
      if (arena_.bytes(r) && !ok(cudaMemset(arena_.ptr(r), 0, arena_.bytes(r)), "clear arena region", err)) return false;
    if (!h2d(arena_.ptr(r_spec_), p.spec.data(), p.spec.size() * sizeof(real), err)) return false;
    if (!p.af11.empty() && !h2d(arena_.ptr(r_af_), p.af11.data(), p.af11.size() * sizeof(real), err)) return false;
    for (int s = 0; s < 4; ++s) {
      if (p.ntasks[s] <= 0) continue;
      if (!h2d(geom(s), p.geom[s].data(), static_cast<size_t>(p.ntasks[s]) * sizeof(TTaskGeom), err) ||
          !h2d(static_cast<BTaskGeo*>(arena_.ptr(r_bgeo_)) + U(ts_off_[s]), p.bgeo[s].data(), static_cast<size_t>(p.ntasks[s]) * sizeof(BTaskGeo), err))
        return false;
      if (p.mutant == kBMutStaleState &&
          !h2d(static_cast<TTaskState*>(arena_.ptr(r_bts_)) + U(ts_off_[s]), p.base_state[s].data(), static_cast<size_t>(p.ntasks[s]) * sizeof(TTaskState), err))
        return false;
    }
    if (!h2d(arena_.ptr(r_bcols_), p.base_cols.data(), p.base_cols.size() * sizeof(real), err) ||
        !h2d(arena_.ptr(r_knode_), p.knode.data(), p.knode.size() * 4, err) || !h2d(arena_.ptr(r_bndk_), p.bnd_k.data(), p.bnd_k.size() * 4, err))
      return false;
    std::vector<real> ps(static_cast<size_t>(2 * p.nsets));
    for (int32_t s = 0; s < p.nsets; ++s) {
      ps[static_cast<size_t>(2 * s)] = p.cp.psurf1;
      ps[static_cast<size_t>(2 * s + 1)] = p.cp.psurf2;
    }
    if (!h2d(arena_.ptr(r_psurf_), ps.data(), ps.size() * sizeof(real), err)) return false;
    std::vector<CaseState> cs(static_cast<size_t>(p.cap));
    for (int32_t c = 0; c < p.cap; ++c) {
      cs[static_cast<size_t>(c)].logical_id = c;
      cs[static_cast<size_t>(c)].resident_slot = c;
      cs[static_cast<size_t>(c)].params = p.tp;
      cs[static_cast<size_t>(c)].first_diag_packed = kNoDiagPacked;
      for (int32_t b = 0; b < nbnd_; ++b)
        if (!h2d(bnd(c) + static_cast<size_t>(b) * U(nb_), p.base_bnd.data() + static_cast<size_t>(b) * U(nb_), U(nb_) * sizeof(real), err)) return false;
    }
    if (!h2d(arena_.ptr(r_cases_), cs.data(), cs.size() * sizeof(CaseState), err)) return false;
    host_cs_.resize(static_cast<size_t>(p.cap));
    host_cc_.resize(static_cast<size_t>(p.cap) * kCNumCounters);
    if (!exec_.upload_and_finalize(nullptr, kTCanaryBits, [this](int s) { return this->bviews(s); }, err)) return false;
    if (!ok(cudaEventCreateWithFlags(&done_ev_, cudaEventDisableTiming), "event", err) ||
        !ok(cudaEventCreateWithFlags(&fence_ev_, cudaEventDisableTiming), "event", err))
      return false;
    if (!ok(cudaDeviceSynchronize(), "sync after create", err)) return false;
    created_ = true;
    return true;
  }

  bool update_set(int32_t set, const float* botlev, int32_t layout, bool device_mem, float wlev, float cfbot, float psurf1, float psurf2,
                  int64_t cnt[kBNumCounters], float* dep2_host, std::string* err) override {
    if (!live(err)) return false;
    if (set < 0 || set >= p_->nsets) return fail(err, "table set out of range");
    if (!botlev) return fail(err, "null BOTLEV");
    const int64_t nin = layout == 0 ? static_cast<int64_t>(p_->mxc) * p_->myc : np_;
    const float* bl = botlev;
    if (!device_mem) {
      if (!h2d(arena_.ptr(r_bot_), botlev, static_cast<size_t>(nin) * sizeof(float), err)) return false;
      bl = static_cast<const float*>(arena_.ptr(r_bot_));
    } else {
      cudaPointerAttributes a{};
      if (cudaPointerGetAttributes(&a, botlev) != cudaSuccess || a.type != cudaMemoryTypeDevice) {
        cudaGetLastError();
        return fail(err, "BOTLEV is not device memory");
      }
    }
    unsigned long long* ucnt = static_cast<unsigned long long*>(arena_.ptr(r_ucnt_));
    if (!ok(cudaMemsetAsync(ucnt, 0, kBNumCounters * 8, 0), "clear update counters", err)) return false;
    const unsigned ht = static_cast<unsigned>(exec_.helper_threads());
    auto blocks = [&](int64_t n) { return static_cast<unsigned>((n + ht - 1) / ht); };
    const real* sp = static_cast<const real*>(arena_.ptr(r_spec_));
    b_dep2_kernel<<<blocks(np_), ht>>>(bl, layout, static_cast<const int32_t*>(arena_.ptr(r_knode_)), np_, wlev, p_->dep_slot1, p_->depmin, dep(set), sbl(set), ucnt);
    b_entry_kernel<<<blocks(tbl_), ht>>>(dep(set), sp, np_, p_->msc, p_->grav, p_->depmin, p_->ibot, cfbot, p_->mutant, kw(set), cg(set), s2(set),
                                         p_->ibot ? sbot(set) : nullptr, ucnt);
    if (ts_total_ > 0)
      b_task_kernel<<<blocks(ts_total_), ht>>>(static_cast<const BTaskGeo*>(arena_.ptr(r_bgeo_)), ts_total_, p_->btp,
                                               dep(set), cg(set), p_->msc, sp + 4 * p_->msc, sp + 4 * p_->msc + p_->mdc, p_->mutant, tstate(set), ucnt);
    st_.aux_launches += 3;
    if (!ok(cudaGetLastError(), "update kernels", err)) return false;
#if defined(SWG_BATCH_MUTANTS) && SWG_BATCH_MUTANTS
    if (p_->mutant == kBMutStaleState &&
        !ok(cudaMemcpyAsync(tstate(set), arena_.ptr(r_bts_), U(ts_total_) * sizeof(TTaskState), cudaMemcpyDeviceToDevice, 0), "mutant 3",
            err))
      return false;
#endif
    const real ps[2] = {psurf1, psurf2};
    if (!h2d(static_cast<real*>(arena_.ptr(r_psurf_)) + 2 * set, ps, sizeof ps, err)) return false;
    unsigned long long hc[kBNumCounters];
    if (!d2h(hc, ucnt, sizeof hc, err)) return false;
    for (int32_t j = 0; j < kBNumCounters; ++j) cnt[j] += static_cast<int64_t>(hc[j]);
    if (dep2_host && !d2h(dep2_host, dep(set), static_cast<size_t>(np_) * sizeof(real), err)) return false;
    return true;
  }

  bool set_case_sets(const int32_t* case_set, std::string* err) override {
    if (!live(err)) return false;
    for (int32_t c = 0; c < p_->cap; ++c)
      if (case_set[c] < 0 || case_set[c] >= p_->nsets) return fail(err, "case set out of range");
    return h2d(arena_.ptr(r_cset_), case_set, static_cast<size_t>(p_->cap) * 4, err);
  }

  bool load_case(int32_t slot, int32_t src, bool reapply_bnd, int32_t icond, std::string* err) override {
    if (!live(err)) return false;
    if (slot < 0 || slot >= p_->cap || src >= p_->cap) return fail(err, "slot out of range");
    const size_t n = static_cast<size_t>(np_) * static_cast<size_t>(nb_) * sizeof(real);
    if (src < 0) {
      if (!ok(cudaMemsetAsync(ac2(slot), 0, n, 0), "clear AC2", err)) return false;
    } else if (src != slot) {
      if (!ok(cudaMemcpyAsync(ac2(slot), ac2(src), n, cudaMemcpyDeviceToDevice, 0), "copy AC2", err)) return false;
      ++st_.d2d;
      st_.d2d_bytes += n;
    }
    if ((src < 0 || reapply_bnd) && !write_bnd(slot, err)) return false;
    if (!ok(cudaMemcpyAsync(cols(slot), arena_.ptr(r_bcols_), static_cast<size_t>(kNumCols) * U(np_) * sizeof(real), cudaMemcpyDeviceToDevice, 0),
            "cold columns", err))
      return false;
    if (p_->cp.nx > 0 && !ok(cudaMemsetAsync(xcols(slot), 0, static_cast<size_t>(p_->cp.nx) * U(np_) * sizeof(real), 0), "clear ADDDIS columns", err))
      return false;
    CaseState cs{};
    cs.logical_id = slot;
    cs.resident_slot = slot;
    cs.params = p_->tp;
    cs.icond = icond;
    cs.first_diag_packed = kNoDiagPacked;
    if (!h2d(static_cast<CaseState*>(arena_.ptr(r_cases_)) + slot, &cs, sizeof cs, err)) return false;
    return ok(cudaMemsetAsync(ccnt(slot), 0, kCNumCounters * sizeof(unsigned long long), 0), "clear coastal counters", err);
  }

  bool copy_boundary(int32_t dst, int32_t src, std::string* err) override {
    if (!live(err)) return false;
    if (dst < 0 || dst >= p_->cap || src < 0 || src >= p_->cap) return fail(err, "slot out of range");
    if (dst == src || nbnd_ == 0) return true;
    const size_t n = static_cast<size_t>(nbnd_) * U(nb_) * sizeof(real);
    if (!ok(cudaMemcpyAsync(bnd(dst), bnd(src), n, cudaMemcpyDeviceToDevice, 0), "copy boundary rows", err)) return false;
    ++st_.d2d;
    st_.d2d_bytes += n;
    return true;
  }

  const float* set_botlev(int32_t set) const override { return set >= 0 && set < p_->nsets ? sbl(set) : nullptr; }

  bool set_boundary(int32_t slot, const real* rows, std::string* err) override {
    if (!live(err)) return false;
    if (slot < 0 || slot >= p_->cap) return fail(err, "slot out of range");
    return h2d(bnd(slot), rows ? rows : p_->base_bnd.data(), static_cast<size_t>(nbnd_) * U(nb_) * sizeof(real), err);
  }

  bool set_active(const int32_t* slots, int32_t n, std::string* err) override {
    if (!live(err)) return false;
    return exec_.set_active(slots, n, [this](int s) { return this->bviews(s); }, err);
  }

  bool begin_iteration(int32_t iter, uint32_t zero_mask, std::string* err) override {
    if (!live(err)) return false;
    const int32_t nact = exec_.nactive();
    if (nact == 0) return true;
    const unsigned ht = static_cast<unsigned>(exec_.helper_threads());
    const int64_t nz = static_cast<int64_t>(nact) * (kNumCols + p_->cp.nx) * U(np_);
    b_begin_iter_kernel<<<static_cast<unsigned>((nact + ht - 1) / ht), ht>>>(static_cast<CaseState*>(arena_.ptr(r_cases_)), exec_.case_list_dev(), nact,
                                                                             p_->tp, iter);
    b_zero_cols_kernel<<<static_cast<unsigned>((nz + ht - 1) / ht), ht>>>(cols(0), xcols(0), exec_.case_list_dev(), nact, np_, p_->cp.nx, zero_mask);
    st_.aux_launches += 2;
    return ok(cudaGetLastError(), "begin iteration", err);
  }

  bool sweep(int s, std::string* err) override {
    if (!live(err)) return false;
    if (s < 0 || s >= 4) return fail(err, "sweep out of range");
    if (exec_.nactive() == 0) return true;
    const BViews v = bviews(s);
    UnifiedSweepStats us;
    if (!exec_.run_sweep(s, v, false, &us, err)) return false;
    st_.launches += static_cast<uint64_t>(us.launches);
    counters_stale_ = true;
    return true;
  }

  bool moments(real* out, std::string* err) override {
    if (!live(err)) return false;
    const int32_t nact = exec_.nactive();
    if (nact == 0) return true;
    const int64_t n = static_cast<int64_t>(nact) * U(np_);
    const unsigned ht = static_cast<unsigned>(exec_.helper_threads());
    b_moments_kernel<<<static_cast<unsigned>((n + ht - 1) / ht), ht>>>(ac2(0), static_cast<const real*>(arena_.ptr(r_spec_)), exec_.case_list_dev(), nact,
                                                                       np_, p_->mdc, p_->msc, static_cast<real*>(arena_.ptr(r_mom_)));
    ++st_.aux_launches;
    if (!ok(cudaGetLastError(), "moments", err)) return false;
    return d2h(out, arena_.ptr(r_mom_), static_cast<size_t>(n) * 2 * sizeof(real), err);
  }

  bool case_counters(int32_t slot, unsigned long long t[kTNumCounters], unsigned long long c[kCNumCounters], std::string* err) override {
    if (!live(err)) return false;
    if (slot < 0 || slot >= p_->cap) return fail(err, "slot out of range");
    if (counters_stale_) {
      if (!exec_.queue_verify(err)) return false;
      if (!d2h(host_cs_.data(), arena_.ptr(r_cases_), host_cs_.size() * sizeof(CaseState), err) ||
          !d2h(host_cc_.data(), arena_.ptr(r_cc_), host_cc_.size() * sizeof(unsigned long long), err))
        return false;
      counters_stale_ = false;
    }
    std::memcpy(t, host_cs_[static_cast<size_t>(slot)].counters, kTNumCounters * sizeof(unsigned long long));
    std::memcpy(c, &host_cc_[static_cast<size_t>(slot) * kCNumCounters], kCNumCounters * sizeof(unsigned long long));
    return true;
  }

  bool gather_roi(const int32_t* slots, int32_t n, std::string* err) override {
    if (!live(err)) return false;
    if (n <= 0) return true;
    for (int32_t i = 0; i < n; ++i)
      if (slots[i] < 0 || slots[i] >= p_->cap) return fail(err, "slot out of range");
    if (!h2d(arena_.ptr(r_list_), slots, static_cast<size_t>(n) * 4, err)) return false;
    const int64_t tot = static_cast<int64_t>(n) * 4 * U(np_);
    const unsigned ht = static_cast<unsigned>(exec_.helper_threads());
    b_gather_roi_kernel<<<static_cast<unsigned>((tot + ht - 1) / ht), ht>>>(static_cast<const int32_t*>(arena_.ptr(r_list_)), n,
                                                                            static_cast<const int32_t*>(arena_.ptr(r_cset_)), dep(0), cols(0), xcols(0), np_,
                                                                            p_->cp.nx, p_->dsxs_slot, p_->mutant, static_cast<real*>(arena_.ptr(r_roi_)));
    ++st_.aux_launches;
    return ok(cudaGetLastError(), "gather ROI columns", err);
  }

  bool download_case(int32_t slot, real* a, real* c, real* x, std::string* err) override {
    if (!live(err)) return false;
    if (slot < 0 || slot >= p_->cap) return fail(err, "slot out of range");
    if (a && !d2h(a, ac2(slot), static_cast<size_t>(np_) * U(nb_) * sizeof(real), err)) return false;
    if (c && !d2h(c, cols(slot), static_cast<size_t>(kNumCols) * U(np_) * sizeof(real), err)) return false;
    if (x && p_->cp.nx > 0 && !d2h(x, xcols(slot), static_cast<size_t>(p_->cp.nx) * U(np_) * sizeof(real), err)) return false;
    return true;
  }

  bool download_set(int32_t set, real* d, real* k, real* g, real* s, SbotEntry* sb, TTaskState* ts, std::string* err) override {
    if (!live(err)) return false;
    if (set < 0 || set >= p_->nsets) return fail(err, "table set out of range");
    const size_t t = static_cast<size_t>(tbl_);
    if (d && !d2h(d, dep(set), static_cast<size_t>(np_) * sizeof(real), err)) return false;
    if (k && !d2h(k, kw(set), t * sizeof(real), err)) return false;
    if (g && !d2h(g, cg(set), t * sizeof(real), err)) return false;
    if (s && !d2h(s, s2(set), t * sizeof(real), err)) return false;
    if (sb && p_->ibot && !d2h(sb, sbot(set), t * sizeof(SbotEntry), err)) return false;
    if (ts && !d2h(ts, tstate(set), U(ts_total_) * sizeof(TTaskState), err)) return false;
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

  // consumer `stream` waits (device side) for everything the engine enqueued so far
  bool stream_wait(void* stream, std::string* err) override {
    if (!live(err)) return false;
    if (!stream) return true;  // the legacy default stream itself
    return ok(cudaEventRecord(done_ev_, 0), "record done event", err) &&
           ok(cudaStreamWaitEvent(static_cast<cudaStream_t>(stream), done_ev_, 0), "consumer waits", err);
  }
  // the engine's next work waits (device side) for everything enqueued on `stream` so far (readers of its views)
  bool reader_fence(void* stream, std::string* err) override {
    if (!live(err)) return false;
    if (!stream) return true;
    return ok(cudaEventRecord(fence_ev_, static_cast<cudaStream_t>(stream)), "record reader fence", err) &&
           ok(cudaStreamWaitEvent(0, fence_ev_, 0), "engine waits for readers", err);
  }
  bool synchronize(std::string* err) override { return live(err) && ok(cudaDeviceSynchronize(), "synchronize", err); }
  BStats stats() const override {
    BStats s = st_;
    s.arena_bytes = arena_.planned_bytes();
    s.arena_allocations = arena_.allocations();
    s.arena_table = arena_.table(p_ ? p_->budget : 0);
    return s;
  }

 private:
  bool live(std::string* err) const {
    if (!created_) return fail(err, "not created");
    if (exec_.is_fatal()) return fail(err, exec_.fatal_error());
    return true;
  }
  bool h2d(void* dst, const void* src, size_t bytes, std::string* err) {
    if (bytes == 0) return true;
    ++st_.h2d;
    st_.h2d_bytes += bytes;
    return ok(cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice), "H2D", err);
  }
  bool d2h(void* dst, const void* src, size_t bytes, std::string* err) {
    if (bytes == 0) return true;
    ++st_.d2h;
    st_.d2h_bytes += bytes;
    return ok(cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToHost), "D2H", err);
  }
  bool write_bnd(int32_t slot, std::string* err) {
    if (nbnd_ == 0) return true;
    const int64_t n = static_cast<int64_t>(nbnd_) * U(nb_);
    const unsigned ht = static_cast<unsigned>(exec_.helper_threads());
    b_write_bnd_kernel<<<static_cast<unsigned>((n + ht - 1) / ht), ht>>>(ac2(slot), bnd(slot), static_cast<const int32_t*>(arena_.ptr(r_bndk_)), nbnd_, nb_,
                                                                         p_->mutant);
    ++st_.aux_launches;
    return ok(cudaGetLastError(), "boundary rows", err);
  }
  real* ac2(int32_t c) const { return static_cast<real*>(arena_.ptr(r_ac2_)) + static_cast<size_t>(c) * U(np_) * U(nb_); }
  real* cols(int32_t c) const { return static_cast<real*>(arena_.ptr(r_cols_)) + static_cast<size_t>(c) * kNumCols * U(np_); }
  real* xcols(int32_t c) const { return static_cast<real*>(arena_.ptr(r_x_)) + static_cast<size_t>(c) * U(p_->cp.nx) * U(np_); }
  float* sbl(int32_t s) const { return static_cast<float*>(arena_.ptr(r_sbl_)) + static_cast<size_t>(s) * U(np_); }
  real* bnd(int32_t c) const { return static_cast<real*>(arena_.ptr(r_bnd_)) + static_cast<size_t>(c) * U(nbnd_) * U(nb_); }
  unsigned long long* ccnt(int32_t c) const { return static_cast<unsigned long long*>(arena_.ptr(r_cc_)) + static_cast<size_t>(c) * kCNumCounters; }
  real* kw(int32_t s) const { return static_cast<real*>(arena_.ptr(r_kw_)) + static_cast<size_t>(s) * U(tbl_); }
  real* cg(int32_t s) const { return static_cast<real*>(arena_.ptr(r_cg_)) + static_cast<size_t>(s) * U(tbl_); }
  real* s2(int32_t s) const { return static_cast<real*>(arena_.ptr(r_s2_)) + static_cast<size_t>(s) * U(tbl_); }
  SbotEntry* sbot(int32_t s) const { return static_cast<SbotEntry*>(arena_.ptr(r_sbot_)) + static_cast<size_t>(s) * U(tbl_); }
  real* dep(int32_t s) const { return static_cast<real*>(arena_.ptr(r_dep_)) + static_cast<size_t>(s) * U(np_); }
  TTaskState* tstate(int32_t s) const { return static_cast<TTaskState*>(arena_.ptr(r_ts_)) + static_cast<size_t>(s) * U(ts_total_); }
  TTaskGeom* geom(int s) const { return static_cast<TTaskGeom*>(arena_.ptr(r_geom_)) + U(ts_off_[s]); }

  BViews bviews(int s) const {
    const real* sp = static_cast<const real*>(arena_.ptr(r_spec_));
    BViews v{};
    v.ac2 = ac2(0);
    v.ac1 = nullptr;
    v.cols = cols(0);
    v.cases = static_cast<CaseState*>(arena_.ptr(r_cases_));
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
  CudaExecutor<Fn, BViews, L, ActiveFpProfile> exec_;
  int r_ac2_ = -1, r_cols_ = -1, r_cases_ = -1, r_kw_ = -1, r_cg_ = -1, r_s2_ = -1, r_sbot_ = -1, r_dep_ = -1, r_ts_ = -1, r_psurf_ = -1, r_cset_ = -1,
      r_spec_ = -1, r_geom_ = -1, r_bgeo_ = -1, r_bts_ = -1, r_af_ = -1, r_x_ = -1, r_cc_ = -1, r_bnd_ = -1, r_bndk_ = -1, r_roi_ = -1, r_bcols_ = -1,
      r_knode_ = -1, r_bot_ = -1, r_ucnt_ = -1, r_mom_ = -1, r_list_ = -1, r_sbl_ = -1;
  int32_t np_ = 0, nb_ = 0, nbnd_ = 0;
  int64_t tbl_ = 0, ts_total_ = 0, ts_off_[4] = {0, 0, 0, 0};
  std::vector<CaseState> host_cs_;
  std::vector<unsigned long long> host_cc_;
  bool counters_stale_ = true;
  cudaEvent_t done_ev_ = nullptr, fence_ev_ = nullptr;
  BStats st_;
  bool created_ = false;
};

}  // namespace

std::unique_ptr<BExec> make_bexec_cuda() { return std::unique_ptr<BExec>(new CudaBExec()); }
bool have_bexec_cuda() {
  int n = 0;
  if (cudaGetDeviceCount(&n) != cudaSuccess) {
    cudaGetLastError();
    return false;
  }
  return n > 0;
}

}  // namespace batch
}  // namespace swg
