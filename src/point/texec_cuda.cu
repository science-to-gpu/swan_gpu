// CUDA transport executor: thin adapter over unified CudaExecutor<TransportPointFn<LayoutPolicy, ActiveFpProfile>, ...>.
//
// ADR-0006 §§1, 3:
//   - Unified levels / graph / coop / queue executors and cta / warp / hybrid mappings
//   - Compile-time LayoutPolicy (DirFast and FreqFast BOTH compiled AOT) with canonical host I/O,
//     repeated download+resume, graph reuse, and charged layout conversion bytes/time
//   - Compile-time GroupPolicy = SharedGroup (G=1 zero dependent group load), SpillPolicy = NoSpill
//   - Arbitrary VRAM-bounded batch capacity (0, 1, 63, 64, 65+) via active_cases[] & CaseState
//   - Capability-derived block geometry and session device ordinal (ZERO hardcoded 128/32/device 0)
#include <cuda_runtime.h>

#include <chrono>
#include <cstddef>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include "core/arena.h"
#include "core/executor_cuda.cuh"
#include "phys/conv_reduce.h"
#include "point/texec.h"
#include "point/tpoint.h"

namespace swg {
namespace {

__global__ void t_zero_cols_kernel(real* cols, const int32_t* active_cases, int32_t nactive, int32_t npoint, uint32_t colmask) {
  const int64_t per_case = static_cast<int64_t>(kNumCols) * npoint;
  const int64_t total = static_cast<int64_t>(nactive) * per_case;
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= total) return;
  const int32_t compact = static_cast<int32_t>(i / per_case);
  const int64_t rem = i - static_cast<int64_t>(compact) * per_case;
  const int32_t col = static_cast<int32_t>(rem / npoint);
  if ((colmask >> col) & 1u) {
    const int32_t slot = active_cases[compact];
    cols[static_cast<int64_t>(slot) * per_case + rem] = real(0);
  }
}

__global__ void t_sync_params_kernel(CaseState* cases, const int32_t* active_cases, int32_t nactive, TParams p) {
  const int32_t i = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
  if (i >= nactive) return;
  const int32_t slot = active_cases[i];
  cases[slot].params = p;
  cases[slot].predictor = p.predictor;
}

__global__ void t_reset_counters_kernel(CaseState* cases, int32_t capacity) {
  const int32_t i = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
  if (i >= capacity) return;
  cases[i].first_diag_packed = kNoDiagPacked;
  for (int32_t k = 0; k < kTNumCounters; ++k) cases[i].counters[k] = 0ull;
}

template <class LayoutPolicy>
__global__ void t_scatter_kernel(real* ac2case, const int32_t* k, const real* spectra, int64_t n, int32_t mdc, int32_t msc) {
  const int32_t nb = mdc * msc;
  const int64_t e = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (e >= n) return;
  const int64_t i = e / nb;
  const int32_t b = static_cast<int32_t>(e - i * nb);
  const int32_t is = b / mdc, id = b - is * mdc;
  TBinView<real, LayoutPolicy> dst{ac2case + static_cast<int64_t>(k[i] - 1) * nb, mdc, msc};
  dst(id, is) = spectra[e];
}

double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

void* device_alloc(uint64_t bytes, void*) {
  void* p = nullptr;
  const uint64_t sz = bytes > 0 ? bytes : 256ull;
  return cudaMalloc(&p, static_cast<size_t>(sz)) == cudaSuccess ? p : nullptr;
}
void device_free(void* p, void*) { cudaFree(p); }

// ADR-0006 §2 Split-Node A(i) kernel: embarrassingly parallel SINTGRL over all non-exit tasks in sweep s
// before B(i) runs (enforces A(i) -> B(i) WAR edge on AC2(kown) with 0 extra global scratch bytes).
template <class LayoutPolicy, class FpProfile>
__global__ void t_split_a_sintgrl_kernel(TViews v, const int32_t* active_cases, int32_t nactive
#if defined(SWG_DEBUG_CHECKS)
                                         , real poison, uint32_t canary_bits, unsigned long long* xstats
#endif
) {
  extern __shared__ real s_mem[];
  const int32_t ws = warpSize;
  const int32_t wid_loc = static_cast<int32_t>(threadIdx.x) / ws;
  const int32_t wpb = static_cast<int32_t>(blockDim.x) / ws;
  const int32_t itask = static_cast<int32_t>(blockIdx.x) * wpb + wid_loc;
  if (itask >= v.ntasks) return;
  const TTaskState& st = v.tstate[itask];
  const int32_t st_flags = ldg_ro(&st.flags);
  if (st_flags & (kTDry | kTNoUpwind | kTNoBins)) return;
  const TTaskGeom& g = v.geom[itask];
  const int64_t kown = ldg_ro(&g.k[0]) - 1;
  const int32_t payload_reals = 3 * v.msc;
  const int32_t aligned_reals = cuda_exec::align_reals_16b(payload_reals);
  const int32_t stride_reals = cuda_exec::smem_worker_stride(payload_reals);
  real* const raw_warp = s_mem + static_cast<int64_t>(wid_loc) * stride_reals;
  real* const s_warp = raw_warp + cuda_exec::kSmemDebugGuard;
  WarpLane lane;
  for (int32_t compact = static_cast<int32_t>(blockIdx.y); compact < nactive; compact += static_cast<int32_t>(gridDim.y)) {
    const int32_t slot = active_cases[compact];
#if defined(SWG_DEBUG_CHECKS)
    const real canary = __uint_as_float(canary_bits);
    if (lane.leader()) {
      for (int32_t cg = 0; cg < cuda_exec::kSmemDebugGuard; ++cg) raw_warp[cg] = canary;
      for (int32_t cp = payload_reals; cp < aligned_reals + cuda_exec::kSmemDebugGuard; ++cp)
        raw_warp[cuda_exec::kSmemDebugGuard + cp] = canary;
    }
    lane.for_bins(payload_reals, [=](int32_t bi) { s_warp[bi] = poison; });
    lane.barrier();
#else
    (void)aligned_reals;
#endif
    phys::detail::run_split_a_task<LayoutPolicy, FpProfile>(v, g, v.cases[slot], slot, int64_t(0), kown, s_warp, lane);
#if defined(SWG_DEBUG_CHECKS)
    lane.barrier();
    if (lane.leader()) {
      unsigned long long bad = 0ull;
      for (int32_t cg = 0; cg < cuda_exec::kSmemDebugGuard; ++cg) {
        if (__float_as_uint(raw_warp[cg]) != canary_bits) ++bad;
      }
      for (int32_t cp = payload_reals; cp < aligned_reals + cuda_exec::kSmemDebugGuard; ++cp) {
        if (__float_as_uint(raw_warp[cuda_exec::kSmemDebugGuard + cp]) != canary_bits) ++bad;
      }
      if (bad != 0ull) atomicAdd(&xstats[cuda_exec::kXStatBadGuards], bad);
      atomicAdd(&xstats[cuda_exec::kXStatSmemCanaryChecks], 1ull);
    }
    lane.barrier();
#endif
  }
}

template <class LayoutPolicy>
class CudaTExecImpl final : public TExec {
 public:
  using PointFn = TransportPointFn<LayoutPolicy, ActiveFpProfile, NoSpill, SharedGroup, false, false>;
  using SmemPointFn = TransportPointFn<LayoutPolicy, ActiveFpProfile, NoSpill, SharedGroup, true, false>;
  using SplitBPointFn = TransportPointFn<LayoutPolicy, ActiveFpProfile, NoSpill, SharedGroup, true, true>;

  ~CudaTExecImpl() override { destroy(); }
  const char* name() const override { return "cuda"; }

  bool create(const TExecSpec& spec, std::string* err) override {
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
    ucfg.mapping = spec.mapping.empty() ? ((ucfg.executor == "levels" || ucfg.executor == "graph") ? "hybrid" : "cta") : spec.mapping;
    ucfg.layout = LayoutPolicy::name();
    ucfg.queue_succ = spec.queue_succ.empty() ? "auto" : spec.queue_succ;
    ucfg.device_ordinal = spec.device_ordinal;
    ucfg.workers = spec.workers;
    ucfg.max_slots = spec.max_slots;
    ucfg.hybrid_min = spec.hybrid_min;
    ucfg.check_each_sweep = spec.check_each_sweep;
    ucfg.stress = spec.stress;
    ucfg.queue_mutant = spec.queue_mutant;
    ucfg.allow_zero_capacity = true;
    ucfg.smem_cap_override = spec.smem_cap_override;

    ws_reals_ = transport_workspace(t.mdc, t.msc);
    // Dynamically size sector-compact SMEM tile from max(idcmax - idcmin + 1) across active tasks
    // (NEVER MDC/4!). Query device opt-in SMEM cap (zero card literals); fall back gracefully to
    // bounded global workspace slots whenever tile exceeds device cap or fallback is forced.
    DeviceCaps pre_caps;
    if (!cuda_exec::query_device_caps(ucfg.device_ordinal, &pre_caps, nullptr, err)) return false;
    size_t smem_lim = pre_caps.shared_mem_per_block_optin > 0 ? pre_caps.shared_mem_per_block_optin : pre_caps.shared_mem_per_block;
    if (spec.smem_cap_override > 0 && spec.smem_cap_override < smem_lim) smem_lim = spec.smem_cap_override;
    const int32_t ndir_cand = t.max_sector_dirs > 0 ? t.max_sector_dirs : 1;
    const int64_t warp_planes = ActiveFpProfile::is_prod ? (static_cast<int64_t>(2) * ndir_cand < 3 ? 3 : static_cast<int64_t>(2) * ndir_cand)
                                                         : (static_cast<int64_t>(3) * ndir_cand);
    const int64_t smem_reals_64 =
        (ucfg.mapping == "warp") ? (warp_planes * t.msc) : ((static_cast<int64_t>(4) * ndir_cand + 3) * t.msc);
    const size_t cmd_b = (ucfg.executor == "queue") ? size_t(16) : size_t(0);
    const int64_t smem_stride_64 =
        (smem_reals_64 > 0 && smem_reals_64 <= 0x3FFFFFFFll)
            ? static_cast<int64_t>(cuda_exec::smem_worker_stride(static_cast<int32_t>(smem_reals_64)))
            : 0ll;
    const bool can_smem = !spec.force_global_fallback && t.msc > 0 && smem_stride_64 > 0 &&
                          (cmd_b + static_cast<size_t>(smem_stride_64) * sizeof(real) <= smem_lim);
    const int32_t split_a_stride_reals = (t.msc > 0) ? cuda_exec::smem_worker_stride(3 * t.msc) : 0;
    const size_t split_a_per_warp = static_cast<size_t>(split_a_stride_reals) * sizeof(real);
    // ADR-0006 §2: A/B split is OFF by default everywhere until physical DRAM traffic is certified
    // (dev-host lacks HW DRAM counters); opt-in ONLY via spec.enable_ab_split = true.
    split_a_smem_ok_ = can_smem && spec.enable_ab_split && split_a_per_warp > 0 &&
                       (split_a_per_warp <= pre_caps.shared_mem_per_block);
    if (can_smem) {
      smem_ndir_ = ndir_cand;
      smem_reals_ = static_cast<int32_t>(smem_reals_64);
      if (!exec_.plan_and_reserve(cap_, t.exec_sched, ucfg, 0, 0, smem_reals_, 0, &arena_, err, split_a_smem_ok_)) return false;
    } else {
      smem_ndir_ = 0;
      smem_reals_ = 0;
      if (!exec_.plan_and_reserve(cap_, t.exec_sched, ucfg, ws_reals_, kTSlotGuard, 0, 0, &arena_, err, false)) return false;
    }
    const DeviceCaps& caps = exec_.caps();
    rep_.device = caps.name + " sm_" + std::to_string(caps.cc_major) + std::to_string(caps.cc_minor) + " driver-cuda " +
                  std::to_string(caps.driver_version) + " runtime " + std::to_string(caps.runtime_version);
    rep_.seconds_context = exec_.metrics().seconds_context;
    const double t1 = now();

    // Checked wide-int region sizing before ANY allocation or launch (ADR-0006 §3)
    uint64_t state_bytes = 0, cols_bytes = 0, tbl_bytes = 0, spec_bytes = 0, cs_bytes = 0, mom_bytes = 0;
    uint64_t chist_bytes = 0, csum_bytes = 0;
    const int64_t cap_alloc = cap_ > 0 ? cap_ : 1;
    const int64_t rsz = static_cast<int64_t>(sizeof(real));
    if (!region_bytes(static_cast<int64_t>(cap_) * np_, static_cast<int64_t>(nb_) * rsz, "AC2", &state_bytes, err) ||
        !region_bytes(static_cast<int64_t>(cap_) * kNumCols, static_cast<int64_t>(np_) * rsz, "columns", &cols_bytes, err) ||
        !region_bytes(np_, static_cast<int64_t>(t.msc) * rsz, "wave tables", &tbl_bytes, err) ||
        !region_bytes(static_cast<int64_t>(4) * t.msc + static_cast<int64_t>(2) * t.mdc, rsz, "spectral tables", &spec_bytes, err) ||
        !region_bytes(cap_alloc, static_cast<int64_t>(sizeof(CaseState)), "CaseState", &cs_bytes, err) ||
        !region_bytes(static_cast<int64_t>(cap_) * np_, static_cast<int64_t>(2) * rsz, "convergence record", &mom_bytes, err) ||
        !region_bytes(static_cast<int64_t>(cap_) * kConvNumArrays, static_cast<int64_t>(np_) * rsz, "convergence history", &chist_bytes, err) ||
        !region_bytes(cap_alloc, static_cast<int64_t>(sizeof(ConvCaseSummary)), "convergence summary", &csum_bytes, err))
      return false;

    // Capability-derived coalesced convergence kernel tile & warps-per-block (zero card literals).
    // Both DirFast and FreqFast process ws points per warp (100% active lanes, 1 atomic/ws pts).
    // For FreqFast, choose the largest power-of-two strip F in {8, 4, 2, 1} that leaves room for
    // >= 2 concurrent warps per SM (tile <= shared_mem_per_block / 2), falling back to 1 warp/SM.
    const int32_t ws = caps.warp_size > 0 ? caps.warp_size : 1;
    conv_freq_strip_ = 0;
    conv_freq_srow_ = 0;
    if constexpr (LayoutPolicy::is_freq_fast) {
      const size_t half_smem = caps.shared_mem_per_block / 2;
      const int32_t fcands[4] = {8, 4, 2, 1};
      for (int pass = 0; pass < 2 && conv_freq_strip_ == 0; ++pass) {
        const size_t lim = (pass == 0) ? half_smem : caps.shared_mem_per_block;
        for (int ci = 0; ci < 4; ++ci) {
          const int32_t f = fcands[ci];
          if (f > ws || (ws % f) != 0) continue;
          const int32_t sr = phys::conv_cuda::freq_strip_srow(t.mdc, ws, f);
          const size_t bytes = static_cast<size_t>(f) * static_cast<size_t>(sr) * static_cast<size_t>(ws + 1) * sizeof(real);
          if (bytes > 0 && bytes <= lim) {
            conv_freq_strip_ = f;
            conv_freq_srow_ = sr;
            conv_smem_per_warp_ = bytes;
            break;
          }
        }
      }
      use_conv_smem_ = (conv_freq_strip_ > 0);
    } else {
      conv_smem_per_warp_ = static_cast<size_t>(ws) * static_cast<size_t>(ws + 1) * sizeof(real);
      use_conv_smem_ = (conv_smem_per_warp_ > 0) && (conv_smem_per_warp_ <= caps.shared_mem_per_block);
    }
    conv_wpb_ = 1;
    if (use_conv_smem_) {
      const size_t half_smem = caps.shared_mem_per_block / 2;
      const int32_t cands[3] = {2, 4, 8};
      for (int ci = 0; ci < 3; ++ci) {
        const int32_t w = cands[ci];
        if (w * ws <= caps.max_threads_per_block && static_cast<size_t>(w) * conv_smem_per_warp_ <= half_smem) conv_wpb_ = w;
      }
    }

    // Capability-derived warps-per-block for Split-Node A(i) SINTGRL kernel (zero card literals).
    split_a_wpb_ = 1;
    if (split_a_smem_ok_) {
      const size_t sa_pw = static_cast<size_t>(cuda_exec::smem_worker_stride(3 * t.msc)) * sizeof(real);
      const size_t half_smem = caps.shared_mem_per_block / 2;
      const int32_t scands[3] = {2, 4, 8};
      for (int ci = 0; ci < 3; ++ci) {
        const int32_t w = scands[ci];
        if (w * ws <= caps.max_threads_per_block && static_cast<size_t>(w) * sa_pw <= half_smem) split_a_wpb_ = w;
      }
    }

    if (cap_ > 0) {
      if (!helper_blocks(static_cast<int64_t>(cap_) * kNumCols * np_, exec_.helper_threads(), caps.max_grid_x, "zero cols", err) ||
          !helper_blocks(static_cast<int64_t>(cap_) * np_, exec_.helper_threads(), caps.max_grid_x, "moments", err) ||
          !helper_blocks(cap_, exec_.helper_threads(), caps.max_grid_x, "sync params", err) ||
          !helper_blocks(cap_, exec_.helper_threads(), caps.max_grid_x, "reset counters", err))
        return false;
    }

    r_ac2_ = arena_.reserve(LayoutPolicy::is_freq_fast ? "AC2 [B][k][id][is]" : "AC2 [B][k][is][id]", state_bytes);
    r_ac1_ = spec.ac1 ? arena_.reserve(LayoutPolicy::is_freq_fast ? "AC1 [B][k][id][is]" : "AC1 [B][k][is][id]", state_bytes) : -1;
    r_cols_ = arena_.reserve("columns [B][6][k]", cols_bytes);
    r_cases_ = arena_.reserve("CaseState [B]", cs_bytes);
    r_convhist_ = arena_.reserve("conv history [B][10][k]", chist_bytes);
    r_convsum_ = arena_.reserve("conv summary [B]", csum_bytes);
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
    r_rgeom_ = arena_.reserve("replay geom (D1)", sizeof(TTaskGeom));
    r_rstate_ = arena_.reserve("replay state (D1)", sizeof(TTaskState));
    r_rslot_ = arena_.reserve("replay slot (D1)", static_cast<uint64_t>(ws_reals_) * sizeof(real));
    r_mom_ = arena_.reserve("convergence record [B][k][2]", mom_bytes);
    if (spec.max_scatter > 0) {
      uint64_t sck_b = 0, scv_b = 0;
      if (!region_bytes(spec.max_scatter, static_cast<int64_t>(sizeof(int32_t)), "scatter index", &sck_b, err) ||
          !region_bytes(static_cast<int64_t>(spec.max_scatter) * nb_, rsz, "scatter spectra", &scv_b, err) ||
          !helper_blocks(static_cast<int64_t>(spec.max_scatter) * nb_, exec_.helper_threads(), caps.max_grid_x, "scatter", err))
        return false;
      r_sck_ = arena_.reserve("boundary scatter index", sck_b);
      r_scv_ = arena_.reserve("boundary scatter spectra", scv_b);
    }
    // Out-of-place transpose fallback staging buffer ONLY when FreqFast spectrum exceeds per-block SMEM
    oop_transpose_ = LayoutPolicy::is_freq_fast && (static_cast<size_t>(nb_) * sizeof(real) > caps.shared_mem_per_block);
    if (oop_transpose_ && cap_ > 0) {
      uint64_t stg_b = 0;
      if (!region_bytes(static_cast<int64_t>(np_) * nb_, rsz, "transpose staging", &stg_b, err) ||
          !helper_blocks(static_cast<int64_t>(np_) * nb_, exec_.helper_threads(), caps.max_grid_x, "transpose oop", err))
        return false;
      r_tstage_ = arena_.reserve("transpose staging [k][nb]", stg_b);
    }

    size_t free_b = 0, total_b = 0;
    if (!ok(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo", err)) return false;
    if (!arena_.admit(spec.budget_bytes, err)) return false;
    if (!arena_.admit(static_cast<uint64_t>(free_b), err)) return false;
    if (!arena_.commit(device_alloc, device_free, nullptr, err)) return false;
    const double t2 = now();
    rep_.seconds_arena = t2 - t1;

    if (tbl_bytes > 0) {
      if (!h2d(arena_.ptr(r_kwave_), t.kwave.data(), tbl_bytes, "KWAVE", err) ||
          !h2d(arena_.ptr(r_cgo_), t.cgo.data(), tbl_bytes, "CGO", err) ||
          !h2d(arena_.ptr(r_sinh2_), t.sinh2.data(), tbl_bytes, "SINH2", err) ||
          !h2d(arena_.ptr(r_cloc_), t.cloc.data(), tbl_bytes, "CLOC", err) ||
          !h2d(arena_.ptr(r_ca_), t.cgo_div_cloc.data(), tbl_bytes, "CGO/CLOC", err))
        return false;
    }
    if (np_ > 0) {
      if (static_cast<int32_t>(t.conv_mask.size()) == np_) {
        if (!h2d(arena_.ptr(r_convmask_), t.conv_mask.data(), static_cast<uint64_t>(np_), "conv mask", err)) return false;
      } else {
        if (!ok(cudaMemset(arena_.ptr(r_convmask_), 0, static_cast<size_t>(np_)), "clear conv mask", err)) return false;
      }
    }
    std::vector<real> sp(static_cast<size_t>(4 * t.msc + 2 * t.mdc));
    if (t.msc > 0) {
      std::memcpy(sp.data(), spec.spcsig, static_cast<size_t>(t.msc) * sizeof(real));
      std::memcpy(sp.data() + t.msc, t.sigpow.data(), static_cast<size_t>(3 * t.msc) * sizeof(real));
    }
    if (t.mdc > 0) {
      std::memcpy(sp.data() + 4 * t.msc, t.ecos.data(), static_cast<size_t>(t.mdc) * sizeof(real));
      std::memcpy(sp.data() + 4 * t.msc + t.mdc, t.esin.data(), static_cast<size_t>(t.mdc) * sizeof(real));
    }
    if (!sp.empty() && !h2d(arena_.ptr(r_spec_), sp.data(), sp.size() * sizeof(real), "spectral tables", err)) return false;
    for (int s = 0; s < 4; ++s) {
      if (!t.level_geom[s].empty() &&
          !h2d(arena_.ptr(r_geom_[s]), t.level_geom[s].data(), t.level_geom[s].size() * sizeof(TTaskGeom), "task geom", err))
        return false;
      if (!t.level_state[s].empty() &&
          !h2d(arena_.ptr(r_tstate_[s]), t.level_state[s].data(), t.level_state[s].size() * sizeof(TTaskState), "task state", err))
        return false;
    }

    std::vector<CaseState> init_cs(static_cast<size_t>(cap_alloc));
    for (int32_t c = 0; c < cap_alloc; ++c) {
      init_cs[static_cast<size_t>(c)].logical_id = c;
      init_cs[static_cast<size_t>(c)].resident_slot = c;
      init_cs[static_cast<size_t>(c)].group_id = 0;
      init_cs[static_cast<size_t>(c)].params = t.params;
      init_cs[static_cast<size_t>(c)].predictor = t.params.predictor;
      init_cs[static_cast<size_t>(c)].first_diag_packed = kNoDiagPacked;
    }
    if (!h2d(arena_.ptr(r_cases_), init_cs.data(), cs_bytes, "CaseState", err)) return false;
    if (cols_bytes > 0 && !ok(cudaMemset(arena_.ptr(r_cols_), 0, static_cast<size_t>(cols_bytes)), "clear columns", err)) return false;
    if (!exec_.upload_and_finalize(nullptr, kTCanaryBits, [this](int s) { return this->views(s); }, err)) return false;
    if (!ok(cudaDeviceSynchronize(), "sync after upload", err)) return false;

    host_active_.resize(static_cast<size_t>(cap_));
    host_pred_.assign(static_cast<size_t>(cap_), t.params.predictor);
    host_stop_.assign(static_cast<size_t>(cap_), t.params.stop_after);
    host_mut_.assign(static_cast<size_t>(cap_), t.params.mutant);
    conv_sum_stage_.assign(static_cast<size_t>(cap_alloc), ConvCaseSummary{});
    delhs_stage_.assign(static_cast<size_t>(np_ > 0 ? np_ : 1), real(0));
    deltm_stage_.assign(static_cast<size_t>(np_ > 0 ? np_ : 1), real(0));
    for (int32_t c = 0; c < cap_; ++c) host_active_[static_cast<size_t>(c)] = c;
    params_synced_ = false;
    rep_.seconds_upload = now() - t2;
    created_ = true;
    return true;
  }

  bool upload_state(int32_t icase, const real* ac2, const real* ac1, std::string* err) override {
    if (!check_case(icase, err)) return false;
    if (exec_.is_fatal()) return fail(err, exec_.fatal_error().c_str());
    const size_t n = static_cast<size_t>(np_) * static_cast<size_t>(nb_);
    if (ac2) {
      real* dst = static_cast<real*>(arena_.ptr(r_ac2_)) + static_cast<size_t>(icase) * n;
      if (!upload_bins(dst, ac2, np_, "AC2", err)) return false;
    }
    if (ac1) {
      if (!s_.ac1) return fail(err, "AC1 is not resident");
      real* dst = static_cast<real*>(arena_.ptr(r_ac1_)) + static_cast<size_t>(icase) * n;
      if (!upload_bins(dst, ac1, np_, "AC1", err)) return false;
    }
    return true;
  }

  bool upload_cols(int32_t icase, const real* cols, std::string* err) override {
    if (!check_case(icase, err)) return false;
    if (exec_.is_fatal()) return fail(err, exec_.fatal_error().c_str());
    const size_t n = static_cast<size_t>(kNumCols) * static_cast<size_t>(np_);
    return h2d(static_cast<real*>(arena_.ptr(r_cols_)) + static_cast<size_t>(icase) * n, cols, n * sizeof(real), "columns", err);
  }

  bool download_state(int32_t icase, real* ac2, real* ac1, real* cols, std::string* err) override {
    if (!check_case(icase, err)) return false;
    if (exec_.is_fatal()) return fail(err, exec_.fatal_error().c_str());
    if (ac1 && !s_.ac1) return fail(err, "AC1 is not resident");
    const size_t n = static_cast<size_t>(np_) * static_cast<size_t>(nb_);
    const size_t nc = static_cast<size_t>(kNumCols) * static_cast<size_t>(np_);
    // Atomic staging (Class A #1): stage ALL requested outputs (AC2, AC1, 6 columns) into temporary
    // host buffers BEFORE committing to caller pointers, so a failure on any later D2H copy leaves
    // EVERY caller buffer 100% untouched! (Runs outside the iteration loop -> zero R1 loop allocs.)
    std::vector<real> stg_ac2, stg_ac1, stg_cols;
    if (ac2) {
      stg_ac2.resize(n);
      real* src = static_cast<real*>(arena_.ptr(r_ac2_)) + static_cast<size_t>(icase) * n;
      if (!download_bins(stg_ac2.data(), src, np_, "AC2", err)) return false;
    }
    if (ac1) {
      stg_ac1.resize(n);
      real* src = static_cast<real*>(arena_.ptr(r_ac1_)) + static_cast<size_t>(icase) * n;
      if (!download_bins(stg_ac1.data(), src, np_, "AC1", err)) return false;
    }
    if (cols) {
      stg_cols.resize(nc);
      if (!d2h(stg_cols.data(), static_cast<real*>(arena_.ptr(r_cols_)) + static_cast<size_t>(icase) * nc, nc * sizeof(real), "columns", err))
        return false;
    }
    if (ac2 && n > 0) std::memcpy(ac2, stg_ac2.data(), n * sizeof(real));
    if (ac1 && n > 0) std::memcpy(ac1, stg_ac1.data(), n * sizeof(real));
    if (cols && nc > 0) std::memcpy(cols, stg_cols.data(), nc * sizeof(real));
    return true;
  }

  bool set_active(const int32_t* slots, int32_t n, std::string* err, const int32_t* logical_ids = nullptr) override {
    if (!created_) return fail(err, "not created");
    if (!exec_.set_active(slots, n, [this](int s) { return this->views(s); }, err, logical_ids)) return false;
    host_active_.assign(slots, slots + n);
    params_synced_ = false;
    return true;
  }

  int32_t active_count() const override { return created_ ? exec_.nactive() : 0; }

  bool set_case_state(int32_t icase, const CaseState& cs_in, bool reset_cnt, std::string* err) override {
    if (!check_case(icase, err)) return false;
    if (exec_.is_fatal()) return fail(err, exec_.fatal_error().c_str());
    if (!valid_stop_after(cs_in.params.stop_after)) return fail(err, "unsupported stop_after phase boundary");
#if !defined(SWG_VALIDATION_MUTANTS) || !SWG_VALIDATION_MUTANTS
    if (cs_in.params.mutant != kMutNone) return fail(err, "kernel mutants are not compiled into release builds");
#endif
    CaseState tmp = cs_in;
    tmp.resident_slot = icase;
    tmp.params.predictor = tmp.predictor;
    CaseState* dst = static_cast<CaseState*>(arena_.ptr(r_cases_)) + icase;
    if (reset_cnt) {
      tmp.first_diag_packed = kNoDiagPacked;
      std::memset(tmp.counters, 0, sizeof(tmp.counters));
      if (!h2d(dst, &tmp, sizeof(CaseState), "CaseState", err)) return false;
    } else {
      const size_t prefix = offsetof(CaseState, first_diag_packed);
      if (!h2d(dst, &tmp, prefix, "CaseState header", err)) return false;
    }
    host_pred_[static_cast<size_t>(icase)] = tmp.predictor;
    host_stop_[static_cast<size_t>(icase)] = tmp.params.stop_after;
    host_mut_[static_cast<size_t>(icase)] = tmp.params.mutant;
    params_synced_ = false;
    return true;
  }

  bool get_case_state(int32_t icase, CaseState* cs_out, std::string* err) override {
    if (!check_case(icase, err)) return false;
    if (exec_.is_fatal()) return fail(err, exec_.fatal_error().c_str());
    if (!cs_out) return fail(err, "null CaseState pointer");
    const CaseState* src = static_cast<const CaseState*>(arena_.ptr(r_cases_)) + icase;
    return d2h(cs_out, src, sizeof(CaseState), "CaseState", err);
  }

  bool reset_counters(std::string* err) override {
    if (!created_) return fail(err, "not created");
    if (exec_.is_fatal()) return fail(err, exec_.fatal_error().c_str());
    if (cap_ == 0) return true;
    const unsigned ht = static_cast<unsigned>(exec_.helper_threads());
    const unsigned blocks = static_cast<unsigned>((static_cast<int64_t>(cap_) + ht - 1) / ht);
    t_reset_counters_kernel<<<blocks, ht>>>(static_cast<CaseState*>(arena_.ptr(r_cases_)), cap_);
    ++rep_.aux_launches;
    return ok(cudaGetLastError(), "reset counters", err) && ok(cudaDeviceSynchronize(), "sync reset counters", err);
  }

  bool zero_cols(uint32_t colmask, std::string* err) override {
    if (!created_) return fail(err, "not created");
    if (exec_.is_fatal()) return fail(err, exec_.fatal_error().c_str());
    const int32_t nact = exec_.nactive();
    if (nact == 0 || colmask == 0) return true;
    const int64_t total = static_cast<int64_t>(nact) * kNumCols * np_;
    const unsigned ht = static_cast<unsigned>(exec_.helper_threads());
    const unsigned blocks = static_cast<unsigned>((total + ht - 1) / ht);
    t_zero_cols_kernel<<<blocks, ht>>>(static_cast<real*>(arena_.ptr(r_cols_)), exec_.case_list_dev(), nact, np_, colmask);
    ++rep_.aux_launches;
    return ok(cudaGetLastError(), "zero columns", err);
  }

  bool sweep(int s, const TParams& p, const int32_t* order, std::string* err) override {
    if (!created_) return fail(err, "not created");
    if (exec_.is_fatal()) return fail(err, exec_.fatal_error().c_str());
    if (order) return fail(err, "the cuda executor runs the level/DAG schedule only");
    if (s < 0 || s >= 4) return fail(err, "sweep out of range");
    if (!valid_stop_after(p.stop_after)) return fail(err, "unsupported stop_after phase boundary");
#if !defined(SWG_VALIDATION_MUTANTS) || !SWG_VALIDATION_MUTANTS
    if (p.mutant != kMutNone) return fail(err, "kernel mutants are not compiled into release builds");
#endif
    const int32_t nact = exec_.nactive();
    if (nact == 0) return true;
    if (!params_synced_ || std::memcmp(&p, &last_params_, sizeof(TParams)) != 0) {
      const unsigned ht = static_cast<unsigned>(exec_.helper_threads());
      const unsigned blocks = static_cast<unsigned>((static_cast<int64_t>(nact) + ht - 1) / ht);
      t_sync_params_kernel<<<blocks, ht>>>(static_cast<CaseState*>(arena_.ptr(r_cases_)), exec_.case_list_dev(), nact, p);
      if (!ok(cudaGetLastError(), "sync case params", err)) return false;
      ++rep_.aux_launches;
      last_params_ = p;
      params_synced_ = true;
    }
    for (int32_t slot : host_active_) {
      host_pred_[static_cast<size_t>(slot)] = p.predictor;
      host_stop_[static_cast<size_t>(slot)] = p.stop_after;
      host_mut_[static_cast<size_t>(slot)] = p.mutant;
    }
    return sweep_batch(s, nullptr, err);
  }

  bool sweep_batch(int s, const int32_t* order, std::string* err) override {
    if (!created_) return fail(err, "not created");
    if (exec_.is_fatal()) return fail(err, exec_.fatal_error().c_str());
    if (order) return fail(err, "the cuda executor runs the level/DAG schedule only");
    if (s < 0 || s >= 4) return fail(err, "sweep out of range");
    const int32_t nact = exec_.nactive();
    if (nact == 0) return true;
    for (int32_t slot : host_active_) {
      if (!valid_stop_after(host_stop_[static_cast<size_t>(slot)]))
        return fail(err, "unsupported stop_after phase boundary");
#if !defined(SWG_VALIDATION_MUTANTS) || !SWG_VALIDATION_MUTANTS
      if (host_mut_[static_cast<size_t>(slot)] != kMutNone)
        return fail(err, "kernel mutants are not compiled into release builds");
#endif
    }
    const TViews v = views(s);

    // ADR-0006 §2 conditional A(i)/B(i) split whitelist: opt-in (enable_ab_split), SMEM-resident,
    // non-predictor (all active cases have predictor==0 && stop_after==kPhAll), SOURCE=0 transport-only.
    bool can_split = split_a_smem_ok_ && (v.ntasks > 0);
#if defined(SWG_VALIDATION_MUTANTS) && SWG_VALIDATION_MUTANTS
    bool early_pub_mut = false;
#endif
    if (can_split) {
      for (int32_t slot : host_active_) {
        if (host_pred_[static_cast<size_t>(slot)] != 0 || host_stop_[static_cast<size_t>(slot)] != kPhAll) {
          can_split = false;
          break;
        }
#if defined(SWG_VALIDATION_MUTANTS) && SWG_VALIDATION_MUTANTS
        if (host_mut_[static_cast<size_t>(slot)] == kMutSplitEarlyPub) early_pub_mut = true;
#endif
      }
    }

    auto launch_split_a = [&]() -> bool {
      const int32_t ws = exec_.caps().warp_size;
      const unsigned bt = static_cast<unsigned>(split_a_wpb_ * ws);
      const size_t sa_reals = static_cast<size_t>(cuda_exec::smem_worker_stride(3 * msc_));
      const size_t smem = static_cast<size_t>(split_a_wpb_) * sa_reals * sizeof(real);
      const unsigned bx = static_cast<unsigned>((static_cast<int64_t>(v.ntasks) + split_a_wpb_ - 1) / split_a_wpb_);
      const unsigned by = static_cast<unsigned>(nact < 65535 ? nact : 65535);
      t_split_a_sintgrl_kernel<LayoutPolicy, ActiveFpProfile><<<dim3(bx, by, 1), bt, smem>>>(
          v, exec_.case_list_dev(), nact
#if defined(SWG_DEBUG_CHECKS)
          , std::numeric_limits<real>::quiet_NaN(), exec_.canary_bits(), exec_.xstats_ptr()
#endif
      );
      if (!ok(cudaGetLastError(), "split-A SINTGRL launch", err)) return false;
      ++rep_.aux_launches;
      ++rep_.split_a_sweeps;
      if (kDebugChecks && (!ok(cudaDeviceSynchronize(), "sync after split-A launch", err) || !exec_.check_smem_guards(err))) return false;
      return true;
    };

    UnifiedSweepStats st;
    if (can_split) {
#if defined(SWG_VALIDATION_MUTANTS) && SWG_VALIDATION_MUTANTS
      if (early_pub_mut) {
        // ADR-0006 §2.4 mutant (validation builds ONLY): breaks A->B WAR edge by executing B before A.
        if (!exec_.run_sweep(s, v, false, &st, err, false, true)) return false;
        if (!launch_split_a()) return false;
      } else
#endif
      {
        if (!launch_split_a()) return false;
        if (!exec_.run_sweep(s, v, false, &st, err, false, true)) return false;
      }
    } else {
      if (!exec_.run_sweep(s, v, false, &st, err, false, false)) return false;
    }
    rep_.launches += static_cast<uint64_t>(st.launches);
    return true;
  }

  bool moments(real* m, std::string* err) override {
    if (!created_) return fail(err, "not created");
    if (exec_.is_fatal()) return fail(err, exec_.fatal_error().c_str());
    if (cap_ == 0) return true;
    const TTables& t = *s_.tab;
    const int64_t n = static_cast<int64_t>(cap_) * np_;
    const int32_t ws = exec_.caps().warp_size;
    if (use_conv_smem_) {
      const unsigned bt = static_cast<unsigned>(conv_wpb_ * ws);
      const size_t smem = conv_smem_per_warp_ * static_cast<size_t>(conv_wpb_);
      if constexpr (LayoutPolicy::is_freq_fast) {
        const int64_t warps = (n + ws - 1) / ws;
        const unsigned blocks = static_cast<unsigned>((warps + conv_wpb_ - 1) / conv_wpb_);
        phys::conv_cuda::moments_freq_smem_kernel<<<blocks, bt, smem>>>(
            static_cast<const real*>(arena_.ptr(r_ac2_)), static_cast<const real*>(arena_.ptr(r_spec_)),
            static_cast<real*>(arena_.ptr(r_mom_)), n, t.mdc, t.msc, conv_freq_strip_, conv_freq_srow_);
      } else {
        const int64_t warps = (n + ws - 1) / ws;
        const unsigned blocks = static_cast<unsigned>((warps + conv_wpb_ - 1) / conv_wpb_);
        phys::conv_cuda::moments_dir_smem_kernel<<<blocks, bt, smem>>>(
            static_cast<const real*>(arena_.ptr(r_ac2_)), static_cast<const real*>(arena_.ptr(r_spec_)),
            static_cast<real*>(arena_.ptr(r_mom_)), n, t.mdc, t.msc);
      }
    } else {
      const unsigned ht = static_cast<unsigned>(exec_.helper_threads());
      const unsigned blocks = static_cast<unsigned>((n + ht - 1) / ht);
      phys::conv_cuda::moments_direct_kernel<LayoutPolicy><<<blocks, ht>>>(
          static_cast<const real*>(arena_.ptr(r_ac2_)), static_cast<const real*>(arena_.ptr(r_spec_)),
          static_cast<real*>(arena_.ptr(r_mom_)), n, t.mdc, t.msc);
    }
    ++rep_.aux_launches;
    if (!ok(cudaGetLastError(), "moments", err)) return false;
    const uint64_t bytes = static_cast<uint64_t>(n) * 2 * sizeof(real);
    if (!d2h(m, arena_.ptr(r_mom_), bytes, "convergence record", err)) return false;
    ++rep_.conv_d2h_transfers;
    rep_.conv_d2h_bytes += bytes;
    return true;
  }

  bool has_device_conv() const override { return true; }
  bool conv_begin(const ConvParams& cp, std::string* err) override {
    if (!created_) return fail(err, "not created");
    if (exec_.is_fatal()) return fail(err, exec_.fatal_error().c_str());
#if !defined(SWG_VALIDATION_MUTANTS) || !SWG_VALIDATION_MUTANTS
    if (cp.mutant != kConvMutNone) return fail(err, "convergence mutants are not compiled into release builds");
#endif
    if (cap_ == 0) return true;
    const int32_t ws = exec_.caps().warp_size;
    if (use_conv_smem_) {
      const unsigned bt = static_cast<unsigned>(conv_wpb_ * ws);
      const size_t smem = conv_smem_per_warp_ * static_cast<size_t>(conv_wpb_);
      if constexpr (LayoutPolicy::is_freq_fast) {
        const int64_t wpc = (np_ + ws - 1) / ws;
        const int64_t warps = static_cast<int64_t>(cap_) * wpc;
        const unsigned blocks = static_cast<unsigned>((warps + conv_wpb_ - 1) / conv_wpb_);
        phys::conv_cuda::insac_freq_smem_kernel<<<blocks, bt, smem>>>(
            static_cast<const real*>(arena_.ptr(r_ac2_)), static_cast<const real*>(arena_.ptr(r_spec_)),
            static_cast<const uint8_t*>(arena_.ptr(r_convmask_)), static_cast<real*>(arena_.ptr(r_convhist_)),
            cap_, np_, mdc_, msc_, conv_freq_strip_, conv_freq_srow_, cp, int64_t(0));
      } else {
        const int64_t wpc = (np_ + ws - 1) / ws;
        const int64_t warps = static_cast<int64_t>(cap_) * wpc;
        const unsigned blocks = static_cast<unsigned>((warps + conv_wpb_ - 1) / conv_wpb_);
        phys::conv_cuda::insac_dir_smem_kernel<<<blocks, bt, smem>>>(
            static_cast<const real*>(arena_.ptr(r_ac2_)), static_cast<const real*>(arena_.ptr(r_spec_)),
            static_cast<const uint8_t*>(arena_.ptr(r_convmask_)), static_cast<real*>(arena_.ptr(r_convhist_)),
            cap_, np_, mdc_, msc_, cp, int64_t(0));
      }
    } else {
      const int64_t total = static_cast<int64_t>(cap_) * np_;
      const unsigned ht = static_cast<unsigned>(exec_.helper_threads());
      const unsigned blocks = static_cast<unsigned>((total + ht - 1) / ht);
      phys::conv_cuda::insac_direct_kernel<LayoutPolicy><<<blocks, ht>>>(
          static_cast<const real*>(arena_.ptr(r_ac2_)), static_cast<const real*>(arena_.ptr(r_spec_)),
          static_cast<const uint8_t*>(arena_.ptr(r_convmask_)), static_cast<real*>(arena_.ptr(r_convhist_)),
          cap_, np_, mdc_, msc_, cp, int64_t(0));
    }
    ++rep_.aux_launches;
    if (!ok(cudaGetLastError(), "conv_begin INSAC", err)) {
      exec_.latch_fatal("cuda: conv_begin INSAC failed; convergence history invalidated (" + (err ? *err : std::string("unknown")) + ")");
      return false;
    }
    return true;
  }

  bool conv_step(const ConvParams& cp, int32_t iter, bool force_active, ConvCaseSummary* out_all_cases, std::string* err) override {
    if (!created_) return fail(err, "not created");
    if (exec_.is_fatal()) return fail(err, exec_.fatal_error().c_str());
#if !defined(SWG_VALIDATION_MUTANTS) || !SWG_VALIDATION_MUTANTS
    if (cp.mutant != kConvMutNone) return fail(err, "convergence mutants are not compiled into release builds");
#endif
    const int32_t nact = exec_.nactive();
    if (cap_ == 0 || nact == 0) return true;
    const int32_t ws = exec_.caps().warp_size;
    const unsigned ht = static_cast<unsigned>(exec_.helper_threads());
    const unsigned cblocks = static_cast<unsigned>((static_cast<int64_t>(nact) + ht - 1) / ht);
    ConvCaseSummary* d_sum = static_cast<ConvCaseSummary*>(arena_.ptr(r_convsum_));
    const int32_t* d_act = exec_.case_list_dev();

    phys::conv_cuda::swstpc_reset_summaries_kernel<<<cblocks, ht>>>(d_sum, d_act, nact);
    if (!ok(cudaGetLastError(), "conv_step reset", err)) {
      exec_.latch_fatal("cuda: conv_step reset failed (" + (err ? *err : std::string("unknown")) + ")");
      return false;
    }

    if (use_conv_smem_) {
      const unsigned bt = static_cast<unsigned>(conv_wpb_ * ws);
      const size_t smem = conv_smem_per_warp_ * static_cast<size_t>(conv_wpb_);
      if constexpr (LayoutPolicy::is_freq_fast) {
        const int64_t wpc = (np_ + ws - 1) / ws;
        const int64_t warps = static_cast<int64_t>(nact) * wpc;
        const unsigned blocks = static_cast<unsigned>((warps + conv_wpb_ - 1) / conv_wpb_);
        phys::conv_cuda::swstpc_freq_smem_kernel<<<blocks, bt, smem>>>(
            static_cast<const real*>(arena_.ptr(r_ac2_)), static_cast<const real*>(arena_.ptr(r_spec_)),
            static_cast<const uint8_t*>(arena_.ptr(r_convmask_)), d_act, nact,
            static_cast<real*>(arena_.ptr(r_convhist_)), d_sum, np_, mdc_, msc_, conv_freq_strip_, conv_freq_srow_, cp, int64_t(0));
      } else {
        const int64_t wpc = (np_ + ws - 1) / ws;
        const int64_t warps = static_cast<int64_t>(nact) * wpc;
        const unsigned blocks = static_cast<unsigned>((warps + conv_wpb_ - 1) / conv_wpb_);
        phys::conv_cuda::swstpc_dir_smem_kernel<<<blocks, bt, smem>>>(
            static_cast<const real*>(arena_.ptr(r_ac2_)), static_cast<const real*>(arena_.ptr(r_spec_)),
            static_cast<const uint8_t*>(arena_.ptr(r_convmask_)), d_act, nact,
            static_cast<real*>(arena_.ptr(r_convhist_)), d_sum, np_, mdc_, msc_, cp, int64_t(0));
      }
    } else {
      const int64_t wpc = (np_ + ws - 1) / ws;
      const int64_t warps = static_cast<int64_t>(nact) * wpc;
      const int32_t wpb = exec_.helper_threads() / ws;
      const unsigned blocks = static_cast<unsigned>((warps + wpb - 1) / wpb);
      phys::conv_cuda::swstpc_direct_kernel<LayoutPolicy><<<blocks, ht>>>(
          static_cast<const real*>(arena_.ptr(r_ac2_)), static_cast<const real*>(arena_.ptr(r_spec_)),
          static_cast<const uint8_t*>(arena_.ptr(r_convmask_)), d_act, nact,
          static_cast<real*>(arena_.ptr(r_convhist_)), d_sum, np_, mdc_, msc_, cp, int64_t(0));
    }
    if (!ok(cudaGetLastError(), "conv_step SWSTPC", err)) {
      exec_.latch_fatal("cuda: conv_step SWSTPC launch failed after history shift (" + (err ? *err : std::string("unknown")) + ")");
      return false;
    }

    phys::conv_cuda::swstpc_finalize_kernel<<<cblocks, ht>>>(
        d_sum, static_cast<CaseState*>(arena_.ptr(r_cases_)), d_act, nact, cp, iter, force_active ? 1 : 0);
    if (!ok(cudaGetLastError(), "conv_step finalize", err)) {
      exec_.latch_fatal("cuda: conv_step finalize launch failed after history shift (" + (err ? *err : std::string("unknown")) + ")");
      return false;
    }
    rep_.aux_launches += 3;

    // SWSTPC & finalize have mutated 3-level HSAC/SACC history and CaseState in place on device:
    // stage the summary D2H into a preallocated buffer (zero loop alloc!) and fatally poison the
    // executor if the D2H fails so a retry can NEVER silently replay on an already-shifted history.
    const uint64_t bytes = static_cast<uint64_t>(cap_) * sizeof(ConvCaseSummary);
    if (out_all_cases) {
      if (!d2h(conv_sum_stage_.data(), d_sum, bytes, "convergence summary", err)) {
        exec_.latch_fatal("cuda: conv_step summary download failed after history shift; plan poisoned (" +
                          (err ? *err : std::string("unknown")) + ")");
        return false;
      }
      std::memcpy(out_all_cases, conv_sum_stage_.data(), static_cast<size_t>(bytes));
      ++rep_.conv_d2h_transfers;
      rep_.conv_d2h_bytes += bytes;
    }
    return true;
  }

  bool download_conv_del(int32_t icase, real* delhs, real* deltm, std::string* err) override {
    if (!check_case(icase, err)) return false;
    if (exec_.is_fatal()) return fail(err, exec_.fatal_error().c_str());
    const real* hc = static_cast<const real*>(arena_.ptr(r_convhist_)) + static_cast<int64_t>(icase) * kConvNumArrays * np_;
    const uint64_t bytes = static_cast<uint64_t>(np_) * sizeof(real);
    // Atomic staging: download both requested columns into staging buffers BEFORE mutating caller buffers.
    if (delhs && !d2h(delhs_stage_.data(), hc + static_cast<int64_t>(phys::kConvDelhs) * np_, bytes, "DELHS", err)) return false;
    if (deltm && !d2h(deltm_stage_.data(), hc + static_cast<int64_t>(phys::kConvDeltm) * np_, bytes, "DELTM", err)) return false;
    if (delhs && bytes > 0) std::memcpy(delhs, delhs_stage_.data(), static_cast<size_t>(bytes));
    if (deltm && bytes > 0) std::memcpy(deltm, deltm_stage_.data(), static_cast<size_t>(bytes));
    return true;
  }

  bool copy_ac1(std::string* err) override {
    if (!created_) return fail(err, "not created");
    if (exec_.is_fatal()) return fail(err, exec_.fatal_error().c_str());
    if (!s_.ac1) return fail(err, "AC1 is not resident");
    if (cap_ == 0) return true;
    ++rep_.aux_launches;
    return ok(cudaMemcpy(arena_.ptr(r_ac1_), arena_.ptr(r_ac2_), arena_.bytes(r_ac2_), cudaMemcpyDeviceToDevice), "AC1 := AC2", err);
  }

  bool scatter(int32_t icase, const int32_t* k, const real* spectra, int32_t n, std::string* err) override {
    if (!check_case(icase, err)) return false;
    if (exec_.is_fatal()) return fail(err, exec_.fatal_error().c_str());
    if (n > s_.max_scatter) return fail(err, "scatter list longer than planned");
    if (n <= 0) return true;
    for (int32_t i = 0; i < n; ++i)
      if (k[i] < 1 || k[i] > np_) return fail(err, "scatter index out of range");
    if (!h2d(arena_.ptr(r_sck_), k, static_cast<size_t>(n) * sizeof(int32_t), "scatter index", err) ||
        !h2d(arena_.ptr(r_scv_), spectra, static_cast<size_t>(n) * static_cast<size_t>(nb_) * sizeof(real), "scatter spectra", err))
      return false;
    const int64_t ne = static_cast<int64_t>(n) * nb_;
    const unsigned ht = static_cast<unsigned>(exec_.helper_threads());
    const unsigned blocks = static_cast<unsigned>((ne + ht - 1) / ht);
    t_scatter_kernel<LayoutPolicy><<<blocks, ht>>>(static_cast<real*>(arena_.ptr(r_ac2_)) + static_cast<int64_t>(icase) * np_ * nb_,
                                                   static_cast<const int32_t*>(arena_.ptr(r_sck_)), static_cast<const real*>(arena_.ptr(r_scv_)), ne,
                                                   mdc_, msc_);
    ++rep_.aux_launches;
    return ok(cudaGetLastError(), "scatter", err) && ok(cudaDeviceSynchronize(), "sync after scatter", err);
  }

  bool case_counters(int32_t icase, unsigned long long out[kTNumCounters], FirstDiag* first_diag, std::string* err) override {
    if (!check_case(icase, err)) return false;
    if (exec_.is_fatal()) return fail(err, exec_.fatal_error().c_str());
    if (!exec_.queue_verify(err)) return false;
    CaseState cs{};
    if (!get_case_state(icase, &cs, err)) return false;
    if (out) std::memcpy(out, cs.counters, kTNumCounters * sizeof(unsigned long long));
    if (first_diag) *first_diag = unpack_first_diag(cs.first_diag_packed);
    return true;
  }

  bool counters(unsigned long long out[kTNumCounters], std::string* err) override {
    if (!created_) return fail(err, "not created");
    if (exec_.is_fatal()) return fail(err, exec_.fatal_error().c_str());
    std::memset(out, 0, kTNumCounters * sizeof(unsigned long long));
    if (!exec_.queue_verify(err)) return false;
    if (!exec_.download_xstats(err)) return false;
    if (cap_ == 0) return true;
    std::vector<CaseState> all(static_cast<size_t>(cap_));
    if (!ok(cudaMemcpy(all.data(), arena_.ptr(r_cases_), static_cast<size_t>(cap_) * sizeof(CaseState), cudaMemcpyDeviceToHost),
            "download case counters", err))
      return false;
    for (int32_t c = 0; c < cap_; ++c)
      for (int32_t i = 0; i < kTNumCounters; ++i) out[i] += all[static_cast<size_t>(c)].counters[i];
    return true;
  }

  bool replay_task(const TTask& t, const TParams& p, real* ac2, const real* ac1, real* cols, real* slot, unsigned long long cnt[kTNumCounters],
                   std::string* err) override {
    if (!created_) return fail(err, "not created");
    if (exec_.is_fatal()) return fail(err, exec_.fatal_error().c_str());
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
      if (!upload_bins(d2 + static_cast<size_t>(t.k[i] - 1) * nb, ac2 + static_cast<size_t>(t.k[i] - 1) * nb, 1, "replay AC2 row", err))
        return false;
    }
    const size_t k0 = static_cast<size_t>(t.k[0] - 1);
    if (s_.ac1 && ac1 && !upload_bins(static_cast<real*>(arena_.ptr(r_ac1_)) + k0 * nb, ac1 + k0 * nb, 1, "replay AC1 row", err)) return false;
    for (int32_t c = 0; c < kNumCols; ++c) {
      const size_t at = static_cast<size_t>(c) * static_cast<size_t>(np_) + k0;
      if (!h2d(dc + at, cols + at, sizeof(real), "replay column", err)) return false;
    }
    const TTaskGeom tg = task_geom_of(t);
    const TTaskState ts = task_state_of(t);
    if (!h2d(arena_.ptr(r_rgeom_), &tg, sizeof(TTaskGeom), "replay geom", err) ||
        !h2d(arena_.ptr(r_rstate_), &ts, sizeof(TTaskState), "replay state", err))
      return false;

    CaseState cs0{};
    cs0.logical_id = 0;
    cs0.resident_slot = 0;
    cs0.params = p;
    cs0.predictor = p.predictor;
    cs0.first_diag_packed = kNoDiagPacked;
    if (!h2d(arena_.ptr(r_cases_), &cs0, sizeof(CaseState), "replay CaseState", err)) return false;
    params_synced_ = false;

    TViews v = views(0);
    v.geom = static_cast<const TTaskGeom*>(arena_.ptr(r_rgeom_));
    v.tstate = static_cast<const TTaskState*>(arena_.ptr(r_rstate_));
    v.slots = static_cast<real*>(arena_.ptr(r_rslot_));
    v.slot_stride = ws_reals_;
    v.slot_guard = 0;
    v.smem_ndir = 0;
    v.smem_reals = 0;
    v.ntasks = 1;
    if (!exec_.run_single_task(v, 0, err, false)) return false;
    if (!d2h(&cs0, arena_.ptr(r_cases_), sizeof(CaseState), "replay CaseState out", err)) return false;
    std::memcpy(cnt, cs0.counters, kTNumCounters * sizeof(unsigned long long));
    if (!download_bins(ac2 + k0 * nb, d2 + k0 * nb, 1, "replay AC2 row", err)) return false;
    for (int32_t c = 0; c < kNumCols; ++c) {
      const size_t at = static_cast<size_t>(c) * static_cast<size_t>(np_) + k0;
      if (!d2h(cols + at, dc + at, sizeof(real), "replay column", err)) return false;
    }
    if (!d2h(slot, arena_.ptr(r_rslot_), static_cast<size_t>(ws_reals_) * sizeof(real), "replay workspace", err)) return false;
    if constexpr (LayoutPolicy::is_freq_fast) {
      std::vector<real> tmp(nb);
      for (int m = 0; m < 4; ++m) {
        real* mat = slot + static_cast<size_t>(m) * nb;
        std::memcpy(tmp.data(), mat, nb * sizeof(real));
        for (int32_t is = 0; is < msc_; ++is)
          for (int32_t id = 0; id < mdc_; ++id) mat[is * mdc_ + id] = tmp[static_cast<size_t>(id * msc_ + is)];
      }
    }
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
    r.residency_blocks = m.residency_blocks;
    r.smem_bytes = m.smem_bytes;
    r.graph_nodes = m.graph_nodes;
    r.graph_device_bytes = m.graph_device_bytes;
    r.transposes = m.transposes;
    r.transpose_bytes = m.transpose_bytes;
    r.seconds_first_launch = m.seconds_first_launch;
    r.seconds_graph_build = m.seconds_graph_build;
    r.seconds_graph_update = m.seconds_graph_update;
    r.seconds_transpose = m.seconds_transpose;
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
    if (err) *err = std::string("cuda executor: ") + m;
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

  // Upload canonical SWAN DirFast host array into resident device layout (charging transpose if FreqFast).
  bool upload_bins(real* dev_dst, const real* host_src, int32_t npoints, const char* what, std::string* err) {
    const uint64_t bytes = static_cast<uint64_t>(npoints) * static_cast<uint64_t>(nb_) * sizeof(real);
    if constexpr (!LayoutPolicy::is_freq_fast) {
      return h2d(dev_dst, host_src, bytes, what, err);
    } else {
      if (!oop_transpose_) {
        if (!h2d(dev_dst, host_src, bytes, what, err)) return false;
        return exec_.transpose_in_place(dev_dst, npoints, mdc_, msc_, true, err);
      }
      real* stg = static_cast<real*>(arena_.ptr(r_tstage_));
      if (!h2d(stg, host_src, bytes, what, err)) return false;
      const double t0 = now();
      const int64_t total = static_cast<int64_t>(npoints) * nb_;
      const unsigned ht = static_cast<unsigned>(exec_.helper_threads());
      const unsigned blocks = static_cast<unsigned>((total + ht - 1) / ht);
      cuda_exec::transpose_bins_oop_kernel<<<blocks, ht>>>(stg, dev_dst, npoints, mdc_, msc_, 1);
      if (!ok(cudaGetLastError(), "transpose oop launch", err) || !ok(cudaDeviceSynchronize(), "transpose oop", err)) return false;
      exec_.metrics_mut().seconds_transpose += now() - t0;
      ++exec_.metrics_mut().transposes;
      exec_.metrics_mut().transpose_bytes += 2ull * bytes;
      return true;
    }
  }

  // Download resident device layout into canonical SWAN DirFast host array WITHOUT disturbing resident
  // FreqFast layout (so repeated download + resumed solve and CUDA graph reuse remain exact!).
  bool download_bins(real* host_dst, real* dev_src, int32_t npoints, const char* what, std::string* err) {
    const uint64_t bytes = static_cast<uint64_t>(npoints) * static_cast<uint64_t>(nb_) * sizeof(real);
    if constexpr (!LayoutPolicy::is_freq_fast) {
      return d2h(host_dst, dev_src, bytes, what, err);
    } else {
      if (!oop_transpose_) {
        if (!exec_.transpose_in_place(dev_src, npoints, mdc_, msc_, false, err)) {
          exec_.latch_fatal("cuda: transpose to dir failed before download (" + (err ? *err : std::string("unknown")) + ")");
          return false;
        }
        const bool copy_ok = d2h(host_dst, dev_src, bytes, what, err);
        std::string rerr;
        if (!exec_.transpose_in_place(dev_src, npoints, mdc_, msc_, true, copy_ok ? err : &rerr)) {
          exec_.latch_fatal("cuda: transpose restore to freq failed after download (" + (copy_ok && err ? *err : rerr) + ")");
          return false;
        }
        return copy_ok;
      }
      real* stg = static_cast<real*>(arena_.ptr(r_tstage_));
      const double t0 = now();
      const int64_t total = static_cast<int64_t>(npoints) * nb_;
      const unsigned ht = static_cast<unsigned>(exec_.helper_threads());
      const unsigned blocks = static_cast<unsigned>((total + ht - 1) / ht);
      cuda_exec::transpose_bins_oop_kernel<<<blocks, ht>>>(dev_src, stg, npoints, mdc_, msc_, 0);
      if (!ok(cudaGetLastError(), "transpose oop launch", err) || !ok(cudaDeviceSynchronize(), "transpose oop", err)) return false;
      exec_.metrics_mut().seconds_transpose += now() - t0;
      ++exec_.metrics_mut().transposes;
      exec_.metrics_mut().transpose_bytes += 2ull * bytes;
      return d2h(host_dst, stg, bytes, what, err);
    }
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
    v.smem_ndir = smem_ndir_;
    v.smem_reals = smem_reals_;
    v.spill = nullptr;
    return v;
  }

  TExecSpec s_;
  Arena arena_;
  CudaExecutor<PointFn, TViews, LayoutPolicy, ActiveFpProfile, SmemPointFn, SplitBPointFn> exec_;
  int r_ac2_ = -1, r_ac1_ = -1, r_cols_ = -1, r_cases_ = -1, r_convhist_ = -1, r_convsum_ = -1, r_convmask_ = -1;
  int r_kwave_ = -1, r_cgo_ = -1, r_sinh2_ = -1, r_cloc_ = -1, r_ca_ = -1, r_spec_ = -1;
  int r_geom_[4] = {-1, -1, -1, -1}, r_tstate_[4] = {-1, -1, -1, -1};
  int r_mom_ = -1, r_sck_ = -1, r_scv_ = -1, r_rgeom_ = -1, r_rstate_ = -1, r_rslot_ = -1, r_tstage_ = -1;
  int32_t cap_ = 0, np_ = 0, nb_ = 0, mdc_ = 0, msc_ = 0, ws_reals_ = 0, smem_ndir_ = 0, smem_reals_ = 0;
  size_t conv_smem_per_warp_ = 0;
  int32_t conv_wpb_ = 1;
  int32_t conv_freq_strip_ = 0;
  int32_t conv_freq_srow_ = 0;
  int32_t split_a_wpb_ = 1;
  bool use_conv_smem_ = false;
  bool split_a_smem_ok_ = false;
  bool oop_transpose_ = false;
  std::vector<int32_t> host_active_, host_pred_, host_stop_, host_mut_;
  std::vector<ConvCaseSummary> conv_sum_stage_;
  std::vector<real> delhs_stage_, deltm_stage_;
  TParams last_params_{};
  bool params_synced_ = false;
  TExecReport rep_;
  bool created_ = false;
};

// Top-level layout dispatcher for CUDA TExec (instantiates BOTH DirFast and FreqFast AOT).
class CudaTExec final : public TExec {
 public:
  const char* name() const override { return "cuda"; }
  bool create(const TExecSpec& spec, std::string* err) override {
    const std::string lay = spec.layout_freq ? std::string("freq") : (spec.layout.empty() ? std::string("freq") : spec.layout);
    if (lay == "dir") impl_.reset(new CudaTExecImpl<DirFast>());
    else if (lay == "freq") impl_.reset(new CudaTExecImpl<FreqFast>());
    else {
      if (err) *err = "cuda executor: unknown layout '" + lay + "' (dir | freq)";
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
    if (e) *e = "cuda executor: not created";
    return false;
  }
  std::unique_ptr<TExec> impl_;
};

}  // namespace

std::unique_ptr<TExec> make_texec_cuda() { return std::unique_ptr<TExec>(new CudaTExec()); }
bool have_texec_cuda() { return true; }

}  // namespace swg
