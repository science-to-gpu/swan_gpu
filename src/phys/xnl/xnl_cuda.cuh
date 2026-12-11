// Dedicated separate CUDA kernel pipeline & device table manager for SWAN 41.51:
//   - IQUAD = 4  : MDIA (Hashimoto 1999) 6-component SWSNL4 + FILNL3
//   - IQUAD = 8  : Piecewise-constant explicit DIA SWSNL8 + FILNL3
//   - IQUAD = 51 : Deep-water XNL / WRT (IQ_QUAD = 1, XC_WEBB)
//   - IQUAD = 52 : Deep-water XNL / WRT + WAM/HH depth scaling (IQ_QUAD = 2, Q_DSCALE)
//   - IQUAD = 53 : Full finite-depth XNL / WRT (IQ_QUAD = 3, IQ_DISP = 2, XC_HH, multi-depth)
//
// Architecture (zero register impact on M1PosExec):
//   - Precomputed interaction tables & exact-order CSR pair schedules live read-only in VRAM (uploaded once).
//   - Pre-allocated workspace holds per-point scratch (zero cudaMalloc inside iteration loop).
//   - XNL executes as 4 crisp, zero-spill, zero-atomic-reduction kernels:
//       1) k_xnl_prep_points    : per-point Q_INIT (finite depth), A->N(kx,ky), qn_max
//       2) k_xnl_stage1_pairs   : massively parallel over (point x active_pair) Q_T13V4 in pure registers
//       3) k_xnl_stage2_reduce  : parallel over (point x spectral_bin) in EXACT Fortran lexicographic order
//       4) k_xnl_finalize_points: Q_ADDTAIL + Q_DSCALE + SWINTFXNL transpose -> MEMNL4
//   - Compile-time mutant isolation via template<bool kMutants = false>.
#pragma once
#include <cstdint>

#include "core/fn.h"
#include "phys/xnl/xnl_eval.h"
#include "phys/xnl/xnl_mdia_exp.h"
#include "phys/xnl/xnl_tables.h"
#include "phys/xnl/xnl_types.h"

#if defined(__CUDACC__)
#include <cuda_runtime.h>

namespace swg {
namespace phys {
namespace xnl {

// Cooperative block-level lane adapter for SWSNL4 / SWSNL8 / FILNL3 CUDA kernels.
struct BlockXnlLane {
  __device__ int32_t begin() const { return static_cast<int32_t>(threadIdx.x); }
  __device__ int32_t stride() const { return static_cast<int32_t>(blockDim.x); }
  __device__ void barrier() const { __syncthreads(); }
};

// =========================================================================================================
// 1. Dedicated CUDA kernels for IQUAD = 4 (MDIA SWSNL4), IQUAD = 8 (SWSNL8), and FILNL3
// =========================================================================================================
template <bool kMutants = false>
__global__ __launch_bounds__(128) void k_mdia4_points(
    const Dia4Comp* __restrict__ comps, const real* __restrict__ af11_pool, int32_t mdia,
    int32_t n_pts, int32_t mdc, int32_t msc, const real* __restrict__ ac2_all,
    const real* __restrict__ spcsig, const real* __restrict__ dep_all,
    const real* __restrict__ kmespc_all, real* __restrict__ scratch_all, int64_t scratch_stride,
    real* __restrict__ memnl4_all, uint32_t* __restrict__ events_all) {
  const int32_t pt = static_cast<int32_t>(blockIdx.x);
  if (pt >= n_pts) return;
  const int64_t nbins = static_cast<int64_t>(mdc) * msc;
  const real* const ac2 = ac2_all + static_cast<int64_t>(pt) * nbins;
  real* const memnl4 = memnl4_all + static_cast<int64_t>(pt) * nbins;
  real* const scratch = scratch_all + static_cast<int64_t>(pt) * scratch_stride;
  const Ac2FlatView ac2_at{ac2, mdc};
  BlockXnlLane lane;
  const uint32_t ev = swsnl4_mdia_point<BlockXnlLane, kMutants>(
      lane, comps, af11_pool, mdia, mdc, msc, ac2_at, spcsig, dep_all[pt], kmespc_all[pt],
      scratch, memnl4);
  if (threadIdx.x == 0 && events_all) events_all[pt] = ev;
}

template <bool kMutants = false>
__global__ __launch_bounds__(128) void k_snl8_points(
    Dia4Comp comp, const real* __restrict__ af11, int32_t n_pts, int32_t mdc, int32_t msc,
    const real* __restrict__ ac2_all, const real* __restrict__ spcsig,
    const real* __restrict__ dep_all, const real* __restrict__ kmespc_all,
    real* __restrict__ scratch_all, int64_t scratch_stride, real* __restrict__ memnl4_all,
    uint32_t* __restrict__ events_all) {
  const int32_t pt = static_cast<int32_t>(blockIdx.x);
  if (pt >= n_pts) return;
  const int64_t nbins = static_cast<int64_t>(mdc) * msc;
  const real* const ac2 = ac2_all + static_cast<int64_t>(pt) * nbins;
  real* const memnl4 = memnl4_all + static_cast<int64_t>(pt) * nbins;
  real* const scratch = scratch_all + static_cast<int64_t>(pt) * scratch_stride;
  const Ac2FlatView ac2_at{ac2, mdc};
  BlockXnlLane lane;
  const uint32_t ev = swsnl8_compute_memnl4<BlockXnlLane, kMutants>(
      lane, comp, mdc, msc, ac2_at, spcsig, af11, dep_all[pt], kmespc_all[pt], scratch, memnl4);
  if (threadIdx.x == 0 && events_all) events_all[pt] = ev;
}

template <bool kMutants = false>
__global__ __launch_bounds__(128) void k_filnl3_points(
    int32_t n_pts, int32_t mdc, int32_t msc, int32_t isstop, const int32_t* __restrict__ idcmin,
    const int32_t* __restrict__ idcmax, const real* __restrict__ ac2_all,
    const real* __restrict__ memnl4_all, real* __restrict__ imatra_all,
    real* __restrict__ imatda_all, real* __restrict__ redc0_all, real* __restrict__ redc1_all,
    int32_t mutant, uint32_t* __restrict__ events_all) {
  const int32_t pt = static_cast<int32_t>(blockIdx.x);
  if (pt >= n_pts) return;
  const int64_t nbins = static_cast<int64_t>(mdc) * msc;
  const int64_t off = static_cast<int64_t>(pt) * nbins;
  BlockXnlLane lane;
  const uint32_t ev = xnl_filnl3_point<BlockXnlLane, kMutants>(
      lane, mdc, isstop, idcmin, idcmax, ac2_all + off, memnl4_all + off,
      imatra_all + off, imatda_all + off,
      redc0_all ? (redc0_all + off) : nullptr,
      redc1_all ? (redc1_all + off) : nullptr, mutant);
  if (threadIdx.x == 0 && events_all) events_all[pt] = ev;
}

// =========================================================================================================
// 2. Dedicated 4-stage zero-atomic CUDA kernels for XNL / WRT (IQUAD = 51, 52, 53)
// =========================================================================================================

// Fail-closed event marker kernel for L0314 refusal (zero touches to any output/workspace buffer).
__global__ __launch_bounds__(64) void k_xnl_mark_unsupported(int32_t n_pts, uint32_t* __restrict__ events_all) {
  const int32_t pt = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
  if (pt < n_pts && events_all) events_all[pt] = kXnlEvUnsupported;
}

// Stage 0: Per-point preparation (transpose SWAN->XNL if requested, per-point Q_INIT if finite depth,
// convert A(sigma,theta) -> N(kx,ky), compute exact qn_max, guard depth < q_mindepth).
__global__ __launch_bounds__(64) void k_xnl_prep_points(
    XnlConfig cfg, XnlSpectralView shared_sp, int32_t n_pts, int32_t nkq, int32_t naq,
    const real* __restrict__ sigma, const real* __restrict__ aspec_all, int32_t input_is_swan_layout,
    const real* __restrict__ depth_all, real* __restrict__ aquad_all, real* __restrict__ nspec_all,
    real* __restrict__ cg_all, real* __restrict__ qn_max_all, uint8_t* __restrict__ pt_valid_all,
    int32_t per_point_qinit, real* __restrict__ pt_q_sig_all, real* __restrict__ pt_q_k_all,
    real* __restrict__ pt_q_dk_all, real* __restrict__ pt_q_kpow_all, real* __restrict__ pt_q_f_all,
    real* __restrict__ pt_q_df_all, real* __restrict__ pt_q_dsig_all, real* __restrict__ pt_q_cg_all,
    real* __restrict__ pt_q_a_all, real* __restrict__ pt_q_ad_all,
    uint32_t* __restrict__ events_all) {
  const int32_t pt = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
  if (pt >= n_pts) return;

  if (!xnl_config_admissible(cfg)) {
    pt_valid_all[pt] = 0u;
    if (events_all) events_all[pt] = kXnlEvUnsupported;
    return;
  }

  const int32_t nbins = nkq * naq;
  const real* const src = aspec_all + static_cast<int64_t>(pt) * nbins;
  real* const aquad = aquad_all + static_cast<int64_t>(pt) * nbins;
  real* const nspec = nspec_all + static_cast<int64_t>(pt) * nbins;
  real* const cg = cg_all + static_cast<int64_t>(pt) * nkq;

  if (input_is_swan_layout) {
    xnl_transpose_swan_to_xnl(src, aquad, naq, nkq);
  } else {
    for (int32_t i = 0; i < nbins; ++i) aquad[i] = src[i];
  }

  const real eff_depth = (cfg.iquad == 1 || cfg.iquad == 2) ? cfg.q_maxdepth : depth_all[pt];
  if (eff_depth < cfg.q_mindepth) {
    pt_valid_all[pt] = 0u;
    events_all[pt] = kXnlEvDepthTooShallow;
    return;
  }

  uint32_t ev = (cfg.iquad == 1) ? kXnlEvWrt51Ran : ((cfg.iquad == 2) ? kXnlEvWrt52Ran : kXnlEvWrt53Ran);

  const real* q_k_ptr = shared_sp.q_k;
  if (per_point_qinit) {
    const int64_t ok = static_cast<int64_t>(pt) * nkq;
    const int64_t oa = static_cast<int64_t>(pt) * naq;
    XnlSpectralView local_sp;
    xnl_q_init_arrays(cfg, nkq, naq, sigma[0], sigma[nkq - 1], eff_depth,
                      pt_q_f_all + ok, pt_q_df_all + ok, pt_q_sig_all + ok, pt_q_dsig_all + ok,
                      pt_q_k_all + ok, pt_q_dk_all + ok, pt_q_kpow_all + ok, pt_q_cg_all + ok,
                      nullptr, nullptr, pt_q_a_all + oa, pt_q_ad_all + oa, &local_sp);
    q_k_ptr = pt_q_k_all + ok;
  }

  real qn_max = real(-1.0e38f);
  for (int32_t ik = 0; ik < nkq; ++ik) {
    cg[ik] = xnl_z_cmpcg(sigma[ik], eff_depth, cfg.q_grav);
    for (int32_t ia = 0; ia < naq; ++ia) {
      const int32_t b = ia * nkq + ik;
      const real nv = math::detail::mul_f(math::detail::div_f(aquad[b], q_k_ptr[ik]), cg[ik]);
      nspec[b] = nv;
      if (ik == 0 && ia == 0) qn_max = nv;
      else if (nv > qn_max) qn_max = nv;
    }
  }
  qn_max_all[pt] = qn_max;
  pt_valid_all[pt] = 1u;
  events_all[pt] = ev;
}

// Stage 1: Massively parallel evaluation of Q_T13V4 across ALL (point x active_pair)!
// Zero register spills on sm_61 & sm_120, zero race hazards!
template <bool kMutants = false>
__global__ __launch_bounds__(128) void k_xnl_stage1_pairs(
    XnlConfig cfg, XnlSpectralView shared_sp, XnlTableView tab, XnlPairScheduleView sched,
    int32_t n_pts, const real* __restrict__ nspec_all, const real* __restrict__ qn_max_all,
    const real* __restrict__ q_scale_all, const uint8_t* __restrict__ pt_valid_all,
    int32_t per_point_qinit, const real* __restrict__ pt_q_k_all, const real* __restrict__ pt_q_kpow_all,
    const real* __restrict__ pt_q_ad_all, real* __restrict__ pair_t13_all, real* __restrict__ pair_d1_all,
    real* __restrict__ pair_d3_all, uint8_t* __restrict__ pair_active_all,
    uint32_t* __restrict__ events_all) {
  const int32_t p = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
  const int32_t pt = static_cast<int32_t>(blockIdx.y);
  if (pt >= n_pts || p >= sched.n_pairs) return;
  if (!xnl_config_admissible(cfg)) {
    if (p == 0 && events_all) atomicOr(&events_all[pt], kXnlEvUnsupported);
    return;
  }
  if (pt_valid_all[pt] == 0u) return;

  const int32_t nbins = shared_sp.nkq * shared_sp.naq;
  const int64_t poff = static_cast<int64_t>(pt) * sched.n_pairs;

  XnlSpectralView sp = shared_sp;
  if (per_point_qinit) {
    const int64_t ok = static_cast<int64_t>(pt) * shared_sp.nkq;
    const int64_t oa = static_cast<int64_t>(pt) * shared_sp.naq;
    sp.q_k = pt_q_k_all + ok;
    sp.q_kpow = pt_q_kpow_all + ok;
    sp.q_ad = pt_q_ad_all + oa;
  }

  uint32_t local_ev = kXnlEvNone;
  const real q_scale = q_scale_all ? q_scale_all[pt] : real(1.0f);
  xnl_eval_pair_stage1<kMutants>(cfg, sp, tab, sched, nspec_all + static_cast<int64_t>(pt) * nbins,
                                 qn_max_all[pt], q_scale, p,
                                 pair_t13_all + poff, pair_d1_all + poff, pair_d3_all + poff,
                                 pair_active_all + poff, &local_ev);
  if (local_ev != kXnlEvNone && events_all) {
    atomicOr(&events_all[pt], local_ev);
  }
}

// Stage 2: Exact-order zero-atomic per-bin reduction across ALL (point x spectral_bin)!
// Executes the EXACT same FP32 addition/subtraction order as serial mod_xnl4v5.ftn90:7569-7734!
template <bool kMutants = false>
__global__ __launch_bounds__(128) void k_xnl_stage2_reduce(
    XnlConfig cfg, XnlSpectralView shared_sp, XnlPairScheduleView sched, int32_t n_pts,
    const real* __restrict__ cg_all, const real* __restrict__ pair_t13_all,
    const real* __restrict__ pair_d1_all, const real* __restrict__ pair_d3_all,
    const uint8_t* __restrict__ pair_active_all, const uint8_t* __restrict__ pt_valid_all,
    int32_t per_point_qinit, const real* __restrict__ pt_q_k_all, const real* __restrict__ pt_q_dk_all,
    real* __restrict__ xnl_all, real* __restrict__ diag_all) {
  const int32_t bin = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
  const int32_t pt = static_cast<int32_t>(blockIdx.y);
  const int32_t nbins = shared_sp.nkq * shared_sp.naq;
  if (pt >= n_pts || bin >= nbins) return;
  if (!xnl_config_admissible(cfg)) return;

  const int64_t boff = static_cast<int64_t>(pt) * nbins;
  if (pt_valid_all[pt] == 0u) {
    xnl_all[boff + bin] = real(0.0f);
    if (diag_all) diag_all[boff + bin] = real(0.0f);
    return;
  }

  XnlSpectralView sp = shared_sp;
  if (per_point_qinit) {
    const int64_t ok = static_cast<int64_t>(pt) * shared_sp.nkq;
    sp.q_k = pt_q_k_all + ok;
    sp.q_dk = pt_q_dk_all + ok;
  }

  const int64_t poff = static_cast<int64_t>(pt) * sched.n_pairs;
  xnl_reduce_bin_stage2<kMutants>(cfg, sp, sched, cg_all + static_cast<int64_t>(pt) * shared_sp.nkq,
                                  pair_t13_all + poff, pair_d1_all + poff, pair_d3_all + poff,
                                  pair_active_all + poff, bin, xnl_all + boff,
                                  diag_all ? (diag_all + boff) : nullptr);
}

// Stage 3a: Q_ADDTAIL per point (separated from Q_DSCALE so sm_61 & sm_120 have 0 register spills).
template <bool kMutants = false>
__global__ __launch_bounds__(64) void k_xnl_addtail_points(
    int32_t nkq, int32_t naq, real ff_tail, real qf_tail, int32_t mutant,
    const real* __restrict__ shared_q_sig, int32_t n_pts, const uint8_t* __restrict__ pt_valid_all,
    int32_t per_point_qinit, const real* __restrict__ pt_q_sig_all,
    real* __restrict__ xnl_all, real* __restrict__ diag_all, uint32_t* __restrict__ events_all) {
  const int32_t pt = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
  if (pt >= n_pts || pt_valid_all[pt] == 0u) return;

  const int64_t boff = static_cast<int64_t>(pt) * (nkq * naq);
  const real* const q_sig = per_point_qinit ? (pt_q_sig_all + static_cast<int64_t>(pt) * nkq) : shared_q_sig;
  uint32_t ev = events_all ? events_all[pt] : kXnlEvNone;
  xnl_q_addtail<kMutants>(xnl_all + boff, diag_all ? (diag_all + boff) : nullptr,
                          q_sig, nkq, naq, ff_tail, qf_tail, &ev, mutant);
  if (events_all) events_all[pt] = ev;
}

// Stage 3b: Q_DSCALE (if iq_dscale==1) + optional SWINTFXNL transpose -> MEMNL4.
template <bool kMutants = false>
__global__ __launch_bounds__(64) void k_xnl_finalize_points(
    int32_t nkq, int32_t naq, int32_t iq_dscale, real q_grav, int32_t mutant, int32_t n_pts,
    const real* __restrict__ aquad_all, const real* __restrict__ sigma, const real* __restrict__ angle,
    const real* __restrict__ depth_all, const uint8_t* __restrict__ pt_valid_all,
    real* __restrict__ dsig_all, real* __restrict__ xnl_all,
    real* __restrict__ memnl4_swan_all, uint32_t* __restrict__ events_all) {
  const int32_t pt = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
  if (pt >= n_pts) return;

  const int32_t nbins = nkq * naq;
  const int64_t boff = static_cast<int64_t>(pt) * nbins;

  if (pt_valid_all[pt] == 0u) {
    if (memnl4_swan_all) {
      for (int32_t i = 0; i < nbins; ++i) memnl4_swan_all[boff + i] = real(0.0f);
    }
    return;
  }

  real* const xnl = xnl_all + boff;
  uint32_t ev = events_all ? events_all[pt] : kXnlEvNone;

  if (iq_dscale == 1) {
    const real q_dfac = xnl_q_dscale<kMutants>(
        aquad_all + boff, sigma, angle, nkq, naq, depth_all[pt], q_grav,
        dsig_all + static_cast<int64_t>(pt) * nkq, &ev, mutant);
    for (int32_t i = 0; i < nbins; ++i) {
      xnl[i] = math::detail::mul_f(xnl[i], q_dfac);
    }
  }
  if (memnl4_swan_all) {
    xnl_transpose_xnl_to_swan(xnl, memnl4_swan_all + boff, naq, nkq);
  }
  if (events_all) events_all[pt] = ev;
}

// =========================================================================================================
// 3. RAII Device Table & Pre-Allocated Workspace (zero allocation inside iteration loop!)
// =========================================================================================================
struct XnlDeviceTable {
  XnlSpectralView d_sp{};
  XnlTableView d_tab{};
  XnlPairScheduleView d_sched{};

  // Owned device pointers
  real *q_f = nullptr, *q_df = nullptr, *q_sig = nullptr, *q_dsig = nullptr;
  real *q_k = nullptr, *q_dk = nullptr, *q_kpow = nullptr, *q_cg = nullptr;
  real *q_xk = nullptr, *q_sk = nullptr, *q_a = nullptr, *q_ad = nullptr;

  int32_t *quad_nloc = nullptr, *quad_ik2 = nullptr, *quad_ia2 = nullptr, *quad_ik4 = nullptr, *quad_ia4 = nullptr;
  real *quad_w1k2 = nullptr, *quad_w2k2 = nullptr, *quad_w3k2 = nullptr, *quad_w4k2 = nullptr;
  real *quad_w1k4 = nullptr, *quad_w2k4 = nullptr, *quad_w3k4 = nullptr, *quad_w4k4 = nullptr;
  real *quad_zz = nullptr, *quad_t2 = nullptr, *quad_t4 = nullptr;

  int16_t *pair_ik1 = nullptr, *pair_ia1 = nullptr, *pair_ik3 = nullptr, *pair_ia3 = nullptr;
  int32_t *bin_offset = nullptr;
  uint32_t *bin_upd_code = nullptr;

  XnlDeviceTable() = default;
  ~XnlDeviceTable() { release(); }
  XnlDeviceTable(const XnlDeviceTable&) = delete;
  XnlDeviceTable& operator=(const XnlDeviceTable&) = delete;

  template <class T>
  static bool upload_vec(const std::vector<T>& h, T*& d) {
    d = nullptr;
    if (h.empty()) return true;
    const size_t bytes = h.size() * sizeof(T);
    if (cudaMalloc(&d, bytes) != cudaSuccess) return false;
    if (cudaMemcpy(d, h.data(), bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
      cudaFree(d);
      d = nullptr;
      return false;
    }
    return true;
  }

  bool upload(const XnlSpectralHost& sp, const XnlTableHost& tab, const XnlPairScheduleHost& sch) {
    release();
    bool ok = true;
    ok = ok && upload_vec(sp.q_f, q_f) && upload_vec(sp.q_df, q_df);
    ok = ok && upload_vec(sp.q_sig, q_sig) && upload_vec(sp.q_dsig, q_dsig);
    ok = ok && upload_vec(sp.q_k, q_k) && upload_vec(sp.q_dk, q_dk);
    ok = ok && upload_vec(sp.q_kpow, q_kpow) && upload_vec(sp.q_cg, q_cg);
    ok = ok && upload_vec(sp.q_xk, q_xk) && upload_vec(sp.q_sk, q_sk);
    ok = ok && upload_vec(sp.q_a, q_a) && upload_vec(sp.q_ad, q_ad);

    ok = ok && upload_vec(tab.quad_nloc, quad_nloc);
    ok = ok && upload_vec(tab.quad_ik2, quad_ik2) && upload_vec(tab.quad_ia2, quad_ia2);
    ok = ok && upload_vec(tab.quad_ik4, quad_ik4) && upload_vec(tab.quad_ia4, quad_ia4);
    ok = ok && upload_vec(tab.quad_w1k2, quad_w1k2) && upload_vec(tab.quad_w2k2, quad_w2k2);
    ok = ok && upload_vec(tab.quad_w3k2, quad_w3k2) && upload_vec(tab.quad_w4k2, quad_w4k2);
    ok = ok && upload_vec(tab.quad_w1k4, quad_w1k4) && upload_vec(tab.quad_w2k4, quad_w2k4);
    ok = ok && upload_vec(tab.quad_w3k4, quad_w3k4) && upload_vec(tab.quad_w4k4, quad_w4k4);
    ok = ok && upload_vec(tab.quad_zz, quad_zz) && upload_vec(tab.quad_t2, quad_t2) && upload_vec(tab.quad_t4, quad_t4);

    ok = ok && upload_vec(sch.pair_ik1, pair_ik1) && upload_vec(sch.pair_ia1, pair_ia1);
    ok = ok && upload_vec(sch.pair_ik3, pair_ik3) && upload_vec(sch.pair_ia3, pair_ia3);
    ok = ok && upload_vec(sch.bin_offset, bin_offset) && upload_vec(sch.bin_upd_code, bin_upd_code);
    if (!ok) {
      release();
      return false;
    }

    d_sp = sp.view;
    d_sp.q_f = q_f; d_sp.q_df = q_df; d_sp.q_sig = q_sig; d_sp.q_dsig = q_dsig;
    d_sp.q_k = q_k; d_sp.q_dk = q_dk; d_sp.q_kpow = q_kpow; d_sp.q_cg = q_cg;
    d_sp.q_xk = q_xk; d_sp.q_sk = q_sk; d_sp.q_a = q_a; d_sp.q_ad = q_ad;

    d_tab = tab.view();
    d_tab.quad_nloc = quad_nloc;
    d_tab.quad_ik2 = quad_ik2; d_tab.quad_ia2 = quad_ia2;
    d_tab.quad_ik4 = quad_ik4; d_tab.quad_ia4 = quad_ia4;
    d_tab.quad_w1k2 = quad_w1k2; d_tab.quad_w2k2 = quad_w2k2;
    d_tab.quad_w3k2 = quad_w3k2; d_tab.quad_w4k2 = quad_w4k2;
    d_tab.quad_w1k4 = quad_w1k4; d_tab.quad_w2k4 = quad_w2k4;
    d_tab.quad_w3k4 = quad_w3k4; d_tab.quad_w4k4 = quad_w4k4;
    d_tab.quad_zz = quad_zz; d_tab.quad_t2 = quad_t2; d_tab.quad_t4 = quad_t4;

    d_sched = sch.view();
    d_sched.pair_ik1 = pair_ik1; d_sched.pair_ia1 = pair_ia1;
    d_sched.pair_ik3 = pair_ik3; d_sched.pair_ia3 = pair_ia3;
    d_sched.bin_offset = bin_offset; d_sched.bin_upd_code = bin_upd_code;
    return true;
  }

  void release() {
    auto freep = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    freep(q_f); freep(q_df); freep(q_sig); freep(q_dsig);
    freep(q_k); freep(q_dk); freep(q_kpow); freep(q_cg);
    freep(q_xk); freep(q_sk); freep(q_a); freep(q_ad);
    freep(quad_nloc); freep(quad_ik2); freep(quad_ia2); freep(quad_ik4); freep(quad_ia4);
    freep(quad_w1k2); freep(quad_w2k2); freep(quad_w3k2); freep(quad_w4k2);
    freep(quad_w1k4); freep(quad_w2k4); freep(quad_w3k4); freep(quad_w4k4);
    freep(quad_zz); freep(quad_t2); freep(quad_t4);
    freep(pair_ik1); freep(pair_ia1); freep(pair_ik3); freep(pair_ia3);
    freep(bin_offset); freep(bin_upd_code);
  }
};

// Pre-allocated VRAM scratch for running up to max_pts points in one XNL launch batch.
struct XnlDeviceWorkspace {
  int32_t max_pts = 0, nkq = 0, naq = 0, max_pairs = 0;
  real *d_aquad = nullptr, *d_nspec = nullptr, *d_cg = nullptr, *d_qn_max = nullptr, *d_dsig = nullptr;
  real *d_pair_t13 = nullptr, *d_pair_d1 = nullptr, *d_pair_d3 = nullptr;
  uint8_t *d_pair_active = nullptr, *d_pt_valid = nullptr;
  real *d_pt_q_f = nullptr, *d_pt_q_df = nullptr, *d_pt_q_sig = nullptr, *d_pt_q_dsig = nullptr;
  real *d_pt_q_k = nullptr, *d_pt_q_dk = nullptr, *d_pt_q_kpow = nullptr, *d_pt_q_cg = nullptr;
  real *d_pt_q_a = nullptr, *d_pt_q_ad = nullptr;

  XnlDeviceWorkspace() = default;
  ~XnlDeviceWorkspace() { release(); }
  XnlDeviceWorkspace(const XnlDeviceWorkspace&) = delete;
  XnlDeviceWorkspace& operator=(const XnlDeviceWorkspace&) = delete;

  template <class T>
  static bool alloc_n(size_t n, T*& d) {
    d = nullptr;
    if (n == 0) return true;
    return cudaMalloc(&d, n * sizeof(T)) == cudaSuccess;
  }

  bool allocate(int32_t n_pts, int32_t nsig, int32_t ndir, int32_t n_pairs, bool need_per_pt_qinit) {
    release();
    max_pts = n_pts; nkq = nsig; naq = ndir; max_pairs = n_pairs;
    const size_t nbins = static_cast<size_t>(nsig) * static_cast<size_t>(ndir);
    const size_t pts = static_cast<size_t>(n_pts);
    const size_t pairs = static_cast<size_t>(n_pairs);
    bool ok = true;
    ok = ok && alloc_n(pts * nbins, d_aquad) && alloc_n(pts * nbins, d_nspec);
    ok = ok && alloc_n(pts * static_cast<size_t>(nsig), d_cg) && alloc_n(pts, d_qn_max);
    ok = ok && alloc_n(pts * static_cast<size_t>(nsig), d_dsig);
    ok = ok && alloc_n(pts * pairs, d_pair_t13) && alloc_n(pts * pairs, d_pair_d1);
    ok = ok && alloc_n(pts * pairs, d_pair_d3) && alloc_n(pts * pairs, d_pair_active);
    ok = ok && alloc_n(pts, d_pt_valid);
    if (need_per_pt_qinit) {
      const size_t pk = pts * static_cast<size_t>(nsig);
      const size_t pa = pts * static_cast<size_t>(ndir);
      ok = ok && alloc_n(pk, d_pt_q_f) && alloc_n(pk, d_pt_q_df);
      ok = ok && alloc_n(pk, d_pt_q_sig) && alloc_n(pk, d_pt_q_dsig);
      ok = ok && alloc_n(pk, d_pt_q_k) && alloc_n(pk, d_pt_q_dk);
      ok = ok && alloc_n(pk, d_pt_q_kpow) && alloc_n(pk, d_pt_q_cg);
      ok = ok && alloc_n(pa, d_pt_q_a) && alloc_n(pa, d_pt_q_ad);
    }
    if (!ok) release();
    return ok;
  }

  void release() {
    auto freep = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    freep(d_aquad); freep(d_nspec); freep(d_cg); freep(d_qn_max); freep(d_dsig);
    freep(d_pair_t13); freep(d_pair_d1); freep(d_pair_d3); freep(d_pair_active); freep(d_pt_valid);
    freep(d_pt_q_f); freep(d_pt_q_df); freep(d_pt_q_sig); freep(d_pt_q_dsig);
    freep(d_pt_q_k); freep(d_pt_q_dk); freep(d_pt_q_kpow); freep(d_pt_q_cg);
    freep(d_pt_q_a); freep(d_pt_q_ad);
  }
};

// Launch the complete 4-stage exact-order XNL pipeline for n_pts sharing one depth table `dtab`.
template <bool kMutants = false>
inline cudaError_t xnl_launch_gpu(const XnlConfig& cfg, const XnlDeviceTable& dtab, XnlDeviceWorkspace& ws,
                                  int32_t n_pts, const real* d_sigma, const real* d_angle,
                                  const real* d_aspec_all, bool input_is_swan_layout,
                                  const real* d_depth_all, const real* d_q_scale_all,
                                  bool per_point_qinit, real* d_xnl_all, real* d_diag_all,
                                  real* d_memnl4_swan_all, uint32_t* d_events_all,
                                  cudaStream_t stream = 0) {
  // L0314 DECISION: refuse Q_SEARCHGRID (iq_search != 0) & invalid iquad/iq_grid fail-closed BEFORE
  // touching any output or workspace buffer!
  if (!xnl_config_admissible(cfg)) {
    if (d_events_all != nullptr && n_pts > 0) {
      const int32_t blk = 64;
      const int32_t grd = (n_pts + blk - 1) / blk;
      k_xnl_mark_unsupported<<<grd, blk, 0, stream>>>(n_pts, d_events_all);
      cudaError_t err = cudaGetLastError();
      if (err != cudaSuccess) return err;
    }
    return cudaErrorNotSupported;
  }

  const int32_t nkq = dtab.d_sp.nkq;
  const int32_t naq = dtab.d_sp.naq;
  const int32_t nbins = nkq * naq;
  const int32_t npairs = dtab.d_sched.n_pairs;

  const int32_t prep_blk = 64;
  const int32_t prep_grd = (n_pts + prep_blk - 1) / prep_blk;
  k_xnl_prep_points<<<prep_grd, prep_blk, 0, stream>>>(
      cfg, dtab.d_sp, n_pts, nkq, naq, d_sigma, d_aspec_all, input_is_swan_layout ? 1 : 0,
      d_depth_all, ws.d_aquad, ws.d_nspec, ws.d_cg, ws.d_qn_max, ws.d_pt_valid,
      per_point_qinit ? 1 : 0, ws.d_pt_q_sig, ws.d_pt_q_k, ws.d_pt_q_dk, ws.d_pt_q_kpow,
      ws.d_pt_q_f, ws.d_pt_q_df, ws.d_pt_q_dsig, ws.d_pt_q_cg, ws.d_pt_q_a, ws.d_pt_q_ad,
      d_events_all);
  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) return err;

  if (npairs > 0) {
    const dim3 s1_blk(128, 1, 1);
    const dim3 s1_grd(static_cast<unsigned int>((npairs + 127) / 128), static_cast<unsigned int>(n_pts), 1);
    k_xnl_stage1_pairs<kMutants><<<s1_grd, s1_blk, 0, stream>>>(
        cfg, dtab.d_sp, dtab.d_tab, dtab.d_sched, n_pts, ws.d_nspec, ws.d_qn_max, d_q_scale_all,
        ws.d_pt_valid, per_point_qinit ? 1 : 0, ws.d_pt_q_k, ws.d_pt_q_kpow, ws.d_pt_q_ad,
        ws.d_pair_t13, ws.d_pair_d1, ws.d_pair_d3, ws.d_pair_active, d_events_all);
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;
  }

  const dim3 s2_blk(128, 1, 1);
  const dim3 s2_grd(static_cast<unsigned int>((nbins + 127) / 128), static_cast<unsigned int>(n_pts), 1);
  k_xnl_stage2_reduce<kMutants><<<s2_grd, s2_blk, 0, stream>>>(
      cfg, dtab.d_sp, dtab.d_sched, n_pts, ws.d_cg, ws.d_pair_t13, ws.d_pair_d1, ws.d_pair_d3,
      ws.d_pair_active, ws.d_pt_valid, per_point_qinit ? 1 : 0, ws.d_pt_q_k, ws.d_pt_q_dk,
      d_xnl_all, d_diag_all);
  err = cudaGetLastError();
  if (err != cudaSuccess) return err;

  if (cfg.iq_tail == 1) {
    k_xnl_addtail_points<kMutants><<<prep_grd, prep_blk, 0, stream>>>(
        nkq, naq, cfg.ff_tail, cfg.qf_tail, cfg.mutant, dtab.d_sp.q_sig, n_pts, ws.d_pt_valid,
        per_point_qinit ? 1 : 0, ws.d_pt_q_sig, d_xnl_all, d_diag_all, d_events_all);
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;
  }

  k_xnl_finalize_points<kMutants><<<prep_grd, prep_blk, 0, stream>>>(
      nkq, naq, cfg.iq_dscale, cfg.q_grav, cfg.mutant, n_pts, ws.d_aquad, d_sigma, d_angle,
      d_depth_all, ws.d_pt_valid, ws.d_dsig, d_xnl_all, d_memnl4_swan_all, d_events_all);
  return cudaGetLastError();
}

}  // namespace xnl
}  // namespace phys
}  // namespace swg

#endif  // defined(__CUDACC__)
