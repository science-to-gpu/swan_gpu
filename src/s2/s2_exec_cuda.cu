// Stage-2 Full-SWAN Structured Executor — CUDA backend (single-source parity with CPU backend).
// Integrates ALL 69 structured release-2-full options (SP-C/D/F/G/H + XNL 4/8/51..53 + QCM/GEN4 +
// SETUP 1/2 + SURFBEAT LSRFB=1).
// Lane stage2-s2-structured (M-S2W1; compiled with --fmad=false -Xptxas=-warn-spills,-warn-lmem-usage,-Werror).
#include "s2/s2_exec.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "abi/swg_xnl_mode.h"
#include "core/lane.h"
#include "phys/setup_solver/setup_cuda.cuh"
#include "phys/setup_solver/surfbeat_cuda.cuh"
#include "phys/xnl/xnl_cuda.cuh"
#include "s2/s2_case.h"
#include "s2/s2_point.h"
#include "s2/s2_xnl_hoist.h"

#ifndef SWG_S2_MUTANTS
#define SWG_S2_MUTANTS 0
#endif

namespace swg {
namespace s2 {

bool s2_cuda_available() {
  int count = 0;
  return (cudaGetDeviceCount(&count) == cudaSuccess && count > 0);
}

namespace {

// RAII device buffer
template <typename T>
struct DevBuf {
  T* ptr = nullptr;
  size_t count = 0;
  DevBuf() = default;
  ~DevBuf() { reset(); }
  DevBuf(const DevBuf&) = delete;
  DevBuf& operator=(const DevBuf&) = delete;

  void reset() {
    if (ptr) {
      cudaFree(ptr);
      ptr = nullptr;
      count = 0;
    }
  }

  bool alloc(size_t n, std::string* err, const char* tag) {
    reset();
    if (n == 0) return true;
    const cudaError_t e = cudaMalloc(&ptr, n * sizeof(T));
    if (e != cudaSuccess) {
      if (err) {
        *err = std::string("s2_cuda malloc ") + tag + " (" + std::to_string(n * sizeof(T)) +
               " B) failed: " + cudaGetErrorString(e);
      }
      return false;
    }
    count = n;
    return true;
  }

  bool alloc_zero(size_t n, std::string* err, const char* tag) {
    if (!alloc(n, err, tag)) return false;
    if (n == 0) return true;
    const cudaError_t e = cudaMemset(ptr, 0, n * sizeof(T));
    if (e != cudaSuccess) {
      if (err) *err = std::string("s2_cuda memset ") + tag + " failed: " + cudaGetErrorString(e);
      return false;
    }
    return true;
  }

  bool upload(const T* src, size_t n, std::string* err, const char* tag) {
    if (!alloc(n, err, tag)) return false;
    if (n == 0) return true;
    const cudaError_t e = cudaMemcpy(ptr, src, n * sizeof(T), cudaMemcpyHostToDevice);
    if (e != cudaSuccess) {
      if (err) *err = std::string("s2_cuda H2D ") + tag + " failed: " + cudaGetErrorString(e);
      return false;
    }
    return true;
  }

  bool upload_vec(const std::vector<T>& v, std::string* err, const char* tag) {
    if (v.empty()) return true;
    return upload(v.data(), v.size(), err, tag);
  }
};

// ---------------------------------------------------------------------------------------------------------
// CUDA Kernels
// ---------------------------------------------------------------------------------------------------------

__global__ void s2_slot1_zero_kernel(const S2DeviceViews* dv) {
  const S2DeviceViews& v = *dv;
  const int32_t tid = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) +
                      static_cast<int32_t>(threadIdx.x);
  if (tid < v.p.nb) v.ac2[tid] = real(0.0f);
  if (tid == 0 && v.p.jhs >= 0) {
    v.compda[static_cast<int64_t>(v.p.jhs) * v.p.mcgrd + 0] = real(0.0f);
  }
}

__global__ void s2_init_iter_kernel(const S2DeviceViews* dv) {
  const S2DeviceViews& v = *dv;
  const int32_t k0 = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) +
                     static_cast<int32_t>(threadIdx.x);
  if (k0 < v.p.mcgrd) s2_init_iter_point(v, k0);
}

__global__ void s2_insac_kernel(const S2DeviceViews* dv) {
  const S2DeviceViews& v = *dv;
  const int32_t tid = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) +
                      static_cast<int32_t>(threadIdx.x);
  const int32_t n = v.p.mxc * v.p.myc;
  if (tid >= n) return;
  const int32_t ix = (tid % v.p.mxc) + 1;
  const int32_t iy = (tid / v.p.mxc) + 1;
  const int32_t k1 = s2_kgrpnt(v.kgrpnt, v.p.mxc, ix, iy);
  if (k1 <= 1) return;
  const real* const dep2 = v.compda + static_cast<int64_t>(v.p.jdp2) * v.p.mcgrd;
  s2_insac_point(v.p, k1, v.ac2, v.spcsig, dep2, v.hsacc2, v.sacc2);
}

__global__ void s2_insac_dry_kernel(const S2DeviceViews* dv) {
  const S2DeviceViews& v = *dv;
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    const real* const dep2 = v.compda + static_cast<int64_t>(v.p.jdp2) * v.p.mcgrd;
    s2_insac_point(v.p, 1, v.ac2, v.spcsig, dep2, v.hsacc2, v.sacc2);
  }
}

// DIFPAR GPU stages (exact 0-bit-diff parity with phys::diffrac_solve_grid)
__global__ void s2_diffrac_moments_kernel(const S2DeviceViews* dv) {
  const S2DeviceViews& v = *dv;
  const int32_t idx0 = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) +
                       static_cast<int32_t>(threadIdx.x);
  if (idx0 >= v.p.mcgrd) return;
  if (idx0 == 0) {
    v.dif_k[0] = real(10.0f);
    v.dif_cg[0] = real(0.0f);
    v.dif_en_a[0] = real(0.0f);
    v.dif_en_b[0] = real(0.0f);
    return;
  }
  const real* const dep2 = v.compda + static_cast<int64_t>(v.p.jdp2) * v.p.mcgrd;
  phys::diffrac_point_moments<DirFast>(
      v.p.diffrac, v.p.mdc, v.p.msc, v.spcsig, v.ac2 + static_cast<int64_t>(idx0) * v.p.nb,
      dep2[idx0], v.dif_k[idx0], v.dif_cg[idx0], v.dif_en_a[idx0]);
}

__global__ void s2_diffrac_smooth_kernel(const S2DeviceViews* dv, const real* en_in, real* en_out) {
  const S2DeviceViews& v = *dv;
  const int32_t tid = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) +
                      static_cast<int32_t>(threadIdx.x);
  if (tid == 0) en_out[0] = real(0.0f);
  const int32_t n = v.p.mxc * v.p.myc;
  if (tid >= n) return;
  const int32_t ix = tid % v.p.mxc;
  const int32_t iy = tid / v.p.mxc;
  const phys::DiffracGrid dg = s2_make_diffrac_grid(v);
  phys::diffrac_smooth_point(v.p.diffrac, dg, ix, iy, en_in, en_out);
}

__global__ void s2_diffrac_amp_init_kernel(const S2DeviceViews* dv, real* cur_en) {
  const S2DeviceViews& v = *dv;
  const int32_t idx0 = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) +
                       static_cast<int32_t>(threadIdx.x);
  if (idx0 >= v.p.mcgrd) return;
  cur_en[idx0] = phys::diffrac_amplitude_point(cur_en[idx0]);
  v.difparam[idx0] = real(1.0f);
  v.difpardx[idx0] = real(0.0f);
  v.difpardy[idx0] = real(0.0f);
}

__global__ void s2_diffrac_param_kernel(const S2DeviceViews* dv, const real* cur_en) {
  const S2DeviceViews& v = *dv;
  const int32_t tid = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) +
                      static_cast<int32_t>(threadIdx.x);
  const int32_t n = v.p.mxc * v.p.myc;
  if (tid >= n) return;
  const int32_t ix = tid % v.p.mxc;
  const int32_t iy = tid / v.p.mxc;
  const int32_t ind = v.kgrpnt[iy * v.p.mxc + ix];
  if (ind <= 1) return;
  const phys::DiffracGrid dg = s2_make_diffrac_grid(v);
  real lape = real(0.0f), denom = real(0.0f), dp = real(1.0f);
  phys::diffrac_param_point(v.p.diffrac, dg, ix, iy, cur_en, v.dif_k, v.dif_cg, lape, denom, dp);
  v.difparam[ind - 1] = dp;
}

__global__ void s2_diffrac_grad_kernel(const S2DeviceViews* dv) {
  const S2DeviceViews& v = *dv;
  const int32_t tid = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) +
                      static_cast<int32_t>(threadIdx.x);
  const int32_t n = v.p.mxc * v.p.myc;
  if (tid >= n) return;
  const int32_t ix = tid % v.p.mxc;
  const int32_t iy = tid / v.p.mxc;
  const int32_t ind = v.kgrpnt[iy * v.p.mxc + ix];
  if (ind <= 1) return;
  const phys::DiffracGrid dg = s2_make_diffrac_grid(v);
  real dpx = real(0.0f), dpy = real(0.0f);
  phys::diffrac_grad_point(v.p.diffrac, dg, ix, iy, v.difparam, dpx, dpy);
  v.difpardx[ind - 1] = dpx;
  v.difpardy[ind - 1] = dpy;
}

// SWBIPM GPU kernels (exact 0-bit-diff parity with swancom4.ftn:5772-5895)
__global__ void s2_swbipm_kw_kernel(const S2DeviceViews* dv, int32_t* hit_buf, real* kw_buf) {
  const S2DeviceViews& v = *dv;
  const int32_t tid = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) +
                      static_cast<int32_t>(threadIdx.x);
  const int32_t n = v.p.mxc * v.p.myc;
  if (tid >= n) return;
  const int32_t ix = (tid % v.p.mxc) + 1;
  const int32_t iy = (tid / v.p.mxc) + 1;
  const int32_t k1 = s2_kgrpnt(v.kgrpnt, v.p.mxc, ix, iy);
  const real* const dep2 = v.compda + static_cast<int64_t>(v.p.jdp2) * v.p.mcgrd;
  const real* const hsibc = v.compda + static_cast<int64_t>(v.p.jhsibc) * v.p.mcgrd;
  int32_t hit = 0;
  real kw1 = real(0.0f);
  s2_swbipm_kw_point(v.p, k1, v.ac2, v.spcsig, dep2, hsibc, hit, kw1);
  hit_buf[tid] = hit;
  kw_buf[tid] = kw1;
}

__global__ void s2_swbipm_reduce_kernel(const S2DeviceViews* dv, const int32_t* hit_buf, const real* kw_buf,
                                        int32_t* box_out) {
  const S2DeviceViews& v = *dv;
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  int32_t k_cnt = 0;
  real kw_sum = real(0.0f);
  if (v.p.ptriad[8] != real(0.0f)) {
    for (int32_t iy = v.p.myc; iy >= 1; --iy) {
      const int32_t row = (iy - 1) * v.p.mxc;
      for (int32_t ix = 1; ix <= v.p.mxc; ++ix) {
        const int32_t idx = row + (ix - 1);
        if (hit_buf[idx]) {
          k_cnt += 1;
          kw_sum = math::detail::add_f(kw_sum, kw_buf[idx]);
        }
      }
    }
  }
  int32_t mlx = 0, mly = 0;
  s2_swbipm_compute_box(v.p, k_cnt, kw_sum, mlx, mly);
  box_out[0] = mlx;
  box_out[1] = mly;
}

__global__ void s2_swbipm_smooth_kernel(const S2DeviceViews* dv, const int32_t* box_in) {
  const S2DeviceViews& v = *dv;
  const int32_t tid = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) +
                      static_cast<int32_t>(threadIdx.x);
  const int32_t n = v.p.mxc * v.p.myc;
  if (tid >= n) return;
  const int32_t ix = (tid % v.p.mxc) + 1;
  const int32_t iy = (tid / v.p.mxc) + 1;
  real* const biphas = v.compda + static_cast<int64_t>(v.p.jbiph) * v.p.mcgrd;
  s2_swbipm_smooth_point(v.p, v.kgrpnt, ix, iy, box_in[0], box_in[1], v.bphtmp, biphas);
}

// Per-phase level-scheduled sweep kernels: 1 block per point task, BlockLane across bins.
// Split per phase so every kernel compiles with 0 spills and 0 stack/lmem on sm_61 and sm_120,
// and only enabled physics phases are launched per DAG chunk.
#define S2_DEF_PHASE_KERNEL(KNAME, FN_EXPR)                                                       \
  template <bool kMutants>                                                                        \
  __global__ void KNAME(const S2DeviceViews* dv, S2SweepArgs sa) {                                \
    const int32_t local_idx = static_cast<int32_t>(blockIdx.x);                                   \
    const int32_t task_idx = sa.slot_offset + local_idx;                                          \
    if (task_idx >= sa.level_count) return;                                                       \
    const BlockLane lane{};                                                                       \
    FN_EXPR(dv, sa, sa.level_ix[task_idx], sa.level_iy[task_idx], local_idx, lane);               \
  }

S2_DEF_PHASE_KERNEL(s2_k_prep, s2_phase_prep<kMutants>)
S2_DEF_PHASE_KERNEL(s2_k_wind_pred, s2_phase_windp1_obs_pred<kMutants>)
S2_DEF_PHASE_KERNEL(s2_k_sintgrl, s2_phase_sintgrl_obs<kMutants>)
S2_DEF_PHASE_KERNEL(s2_k_diss, s2_phase_src_diss<kMutants>)
S2_DEF_PHASE_KERNEL(s2_k_wind_wcap, s2_phase_src_wind_wcap<kMutants>)
S2_DEF_PHASE_KERNEL(s2_k_triad, s2_phase_src_triad<kMutants>)
S2_DEF_PHASE_KERNEL(s2_k_quad_dia, s2_phase_src_quad_dia<kMutants>)
S2_DEF_PHASE_KERNEL(s2_k_quad_mdia8, s2_phase_src_quad_mdia8<kMutants>)
S2_DEF_PHASE_KERNEL(s2_k_xnl_stage1, s2_phase_xnl_stage1<kMutants>)
S2_DEF_PHASE_KERNEL(s2_k_xnl_filnl3, s2_phase_xnl_filnl3<kMutants>)
S2_DEF_PHASE_KERNEL(s2_k_xnl_stage2_fin, s2_phase_xnl_stage2_fin<kMutants>)
S2_DEF_PHASE_KERNEL(s2_k_brag_obs, s2_phase_src_brag_obs<kMutants>)
S2_DEF_PHASE_KERNEL(s2_k_qcm, s2_phase_qcm<kMutants>)
S2_DEF_PHASE_KERNEL(s2_k_action_xy, s2_phase_action_xy<kMutants>)
S2_DEF_PHASE_KERNEL(s2_k_action_sd_solpre, s2_phase_action_sd_solpre<kMutants>)
S2_DEF_PHASE_KERNEL(s2_k_solve_post, s2_phase_solve_post<kMutants>)
#undef S2_DEF_PHASE_KERNEL

__global__ void s2_k_xnl_prep(const S2DeviceViews* dv, S2SweepArgs sa) {
  const int32_t local_idx = static_cast<int32_t>(blockIdx.x);
  const int32_t task_idx = sa.slot_offset + local_idx;
  if (task_idx >= sa.level_count) return;
  const BlockLane lane{};
  s2_phase_xnl_prep(dv, sa, sa.level_ix[task_idx], sa.level_iy[task_idx], local_idx, lane);
}

// 1-thread device update of XnlMemnl4View generation/active state (zero H2D transfer inside iter loop).
__global__ void s2_k_set_xnl_view(S2DeviceViews* dv, uint64_t gen, int32_t iquad, phys::xnl::XnlMode mode,
                                  bool active) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  dv->xnl_memnl4_view.memnl4 = dv->memnl4;
  dv->xnl_memnl4_view.case_stride = static_cast<int64_t>(dv->p.mcgrd) * dv->p.nb;
  dv->xnl_memnl4_view.generation = gen;
  dv->xnl_memnl4_view.iquad = iquad;
  dv->xnl_memnl4_view.mode = mode;
  dv->xnl_memnl4_view.active = active;
}

// Convergence kernels: SWSTPC and SACCUR
struct S2ConvOut {
  int32_t wetgrd;
  int32_t iaccur;
  real hsmn2;
  real smn2;
};

__global__ void s2_swstpc_kernel(const S2DeviceViews* dv, S2ConvOut* out) {
  const S2DeviceViews& v = *dv;
  const int32_t tid = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) +
                      static_cast<int32_t>(threadIdx.x);
  const int32_t n = v.p.mxc * v.p.myc;
  if (tid >= n) return;
  const int32_t ix = (tid % v.p.mxc) + 1;
  const int32_t iy = (tid / v.p.mxc) + 1;
  const int32_t k1 = s2_kgrpnt(v.kgrpnt, v.p.mxc, ix, iy);
  if (k1 <= 1) return;
  const real* const dep2 = v.compda + static_cast<int64_t>(v.p.jdp2) * v.p.mcgrd;
  real* const delhs = (v.p.jdhs >= 0) ? (v.compda + static_cast<int64_t>(v.p.jdhs) * v.p.mcgrd) : nullptr;
  real* const deltm = (v.p.jdtm >= 0) ? (v.compda + static_cast<int64_t>(v.p.jdtm) * v.p.mcgrd) : nullptr;
  int32_t wd = 0, ch = 0;
  s2_swstpc_point(v.p, k1, v.ac2, v.spcsig, dep2, v.hsacc0, v.hsacc1, v.hsacc2,
                  v.sacc0, v.sacc1, v.sacc2, v.hsdifc, v.tmdifc, delhs, deltm, wd, ch);
  if (wd != 0) atomicAdd(&out->wetgrd, wd);
  if (ch != 0) atomicAdd(&out->iaccur, ch);
}

__global__ void s2_swstpc_dry_kernel(const S2DeviceViews* dv) {
  const S2DeviceViews& v = *dv;
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  const real* const dep2 = v.compda + static_cast<int64_t>(v.p.jdp2) * v.p.mcgrd;
  real* const delhs = (v.p.jdhs >= 0) ? (v.compda + static_cast<int64_t>(v.p.jdhs) * v.p.mcgrd) : nullptr;
  real* const deltm = (v.p.jdtm >= 0) ? (v.compda + static_cast<int64_t>(v.p.jdtm) * v.p.mcgrd) : nullptr;
  int32_t wd = 0, ch = 0;
  s2_swstpc_point(v.p, 1, v.ac2, v.spcsig, dep2, v.hsacc0, v.hsacc1, v.hsacc2,
                  v.sacc0, v.sacc1, v.sacc2, v.hsdifc, v.tmdifc, delhs, deltm, wd, ch);
}

__global__ void s2_saccur_prep_kernel(const S2DeviceViews* dv) {
  const S2DeviceViews& v = *dv;
  const int32_t tid = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) +
                      static_cast<int32_t>(threadIdx.x);
  const int32_t n = v.p.mxc * v.p.myc;
  if (tid >= n) return;
  const int32_t ix = (tid % v.p.mxc) + 1;
  const int32_t iy = (tid / v.p.mxc) + 1;
  const int32_t k1 = s2_kgrpnt(v.kgrpnt, v.p.mxc, ix, iy);
  if (k1 <= 1) return;
  const real* const dep2 = v.compda + static_cast<int64_t>(v.p.jdp2) * v.p.mcgrd;
  s2_saccur_prep_point(v.p, k1, v.ac2, v.spcsig, dep2, v.hsacc1, v.hsacc2, v.sacc1, v.sacc2);
}

__global__ void s2_saccur_mean_kernel(const S2DeviceViews* dv, S2ConvOut* out) {
  const S2DeviceViews& v = *dv;
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  const real* const dep2 = v.compda + static_cast<int64_t>(v.p.jdp2) * v.p.mcgrd;
  s2_saccur_prep_point(v.p, 1, v.ac2, v.spcsig, dep2, v.hsacc1, v.hsacc2, v.sacc1, v.sacc2);
  real hsmn2 = real(0.0f);
  real smn2 = real(0.0f);
  int32_t nindx = 0;
  for (int32_t ix = 1; ix <= v.p.mxc; ++ix) {
    for (int32_t iy = 1; iy <= v.p.myc; ++iy) {
      const int32_t k1 = s2_kgrpnt(v.kgrpnt, v.p.mxc, ix, iy);
      if (dep2[k1 - 1] > v.p.depmin) {
        hsmn2 = math::detail::add_f(hsmn2, v.hsacc2[k1 - 1]);
        smn2 = math::detail::add_f(smn2, v.sacc2[k1 - 1]);
        ++nindx;
      }
    }
  }
  out->wetgrd = nindx;
  out->iaccur = 0;
  if (nindx > 0) {
    out->hsmn2 = math::detail::div_f(hsmn2, static_cast<real>(nindx));
    out->smn2 = math::detail::div_f(smn2, static_cast<real>(nindx));
  } else {
    out->hsmn2 = real(1.0f);
    out->smn2 = real(1.0f);
  }
}

__global__ void s2_saccur_check_kernel(const S2DeviceViews* dv, S2ConvOut* out) {
  const S2DeviceViews& v = *dv;
  const int32_t tid = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) +
                      static_cast<int32_t>(threadIdx.x);
  const int32_t n = v.p.mxc * v.p.myc;
  if (tid >= n) return;
  const int32_t ix = (tid % v.p.mxc) + 1;
  const int32_t iy = (tid / v.p.mxc) + 1;
  const int32_t k1 = s2_kgrpnt(v.kgrpnt, v.p.mxc, ix, iy);
  if (k1 <= 1) return;
  const real* const dep2 = v.compda + static_cast<int64_t>(v.p.jdp2) * v.p.mcgrd;
  real* const delhs = (v.p.jdhs >= 0) ? (v.compda + static_cast<int64_t>(v.p.jdhs) * v.p.mcgrd) : nullptr;
  real* const deltm = (v.p.jdtm >= 0) ? (v.compda + static_cast<int64_t>(v.p.jdtm) * v.p.mcgrd) : nullptr;
  const int32_t hit = s2_saccur_check_point(v.p, k1, dep2, v.hsacc1, v.hsacc2, v.sacc1, v.sacc2,
                                            out->hsmn2, out->smn2, delhs, deltm);
  if (hit != 0) atomicAdd(&out->iaccur, hit);
}

__global__ void s2_saccur_dry_check_kernel(const S2DeviceViews* dv, const S2ConvOut* out) {
  const S2DeviceViews& v = *dv;
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  const real* const dep2 = v.compda + static_cast<int64_t>(v.p.jdp2) * v.p.mcgrd;
  real* const delhs = (v.p.jdhs >= 0) ? (v.compda + static_cast<int64_t>(v.p.jdhs) * v.p.mcgrd) : nullptr;
  real* const deltm = (v.p.jdtm >= 0) ? (v.compda + static_cast<int64_t>(v.p.jdtm) * v.p.mcgrd) : nullptr;
  (void)s2_saccur_check_point(v.p, 1, dep2, v.hsacc1, v.hsacc2, v.sacc1, v.sacc2,
                              out->hsmn2, out->smn2, delhs, deltm);
}

__global__ void s2_init_hsacc1_kernel(real* hsacc1, int32_t mcgrd) {
  const int32_t k0 = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) +
                     static_cast<int32_t>(threadIdx.x);
  if (k0 < mcgrd) hsacc1[k0] = real(99999.0f);
}

bool check_cuda(cudaError_t e, std::string* err, const char* tag) {
  if (e == cudaSuccess) return true;
  if (err) *err = std::string("s2_cuda ") + tag + " failed: " + cudaGetErrorString(e);
  return false;
}

}  // namespace

namespace {

// Shared body of the public (fully revalidating) and the prepared entries; the caller has admitted `c` and the
// step state `in`. `state` / `log` are written only after the solve and every D2H copy completed cleanly.
bool s2_solve_cuda_impl(const S2Case& c, const S2StepInput& in, const S2XnlRunOptions& xopt, S2State* state,
                        S2IterLog* log, std::string* err, uint32_t perm_seed) {
  if (!s2_cuda_available()) {
    if (err) *err = "s2_solve_cuda: no CUDA device available";
    return false;
  }

  const auto t0 = std::chrono::steady_clock::now();
  const S2Params& p = c.p;
  const int32_t mc = p.mcgrd;
  const size_t nac = static_cast<size_t>(mc) * static_cast<size_t>(p.nb);
  const bool has_qcm = (p.iqcm > 0 || p.igen == 4);
  const bool has_xnl = (p.iquad == 51 || p.iquad == 52 || p.iquad == 53);
  constexpr bool kM = (SWG_S2_MUTANTS != 0);

  const int32_t eff_crown_mutant =
      (xopt.crown_mutant != phys::xnl::kXnlCrownMutNone) ? xopt.crown_mutant : p.xnl_crown_mutant;
  if (!kM && eff_crown_mutant != phys::xnl::kXnlCrownMutNone) {
    if (err) *err = "s2_solve_cuda: crown mutants are compiled out of release build";
    return false;
  }

  // ADR-0008 explicit fail-closed SWG_XNL_MODE & SWG_XNL_LAG validation BEFORE touching GPU memory.
  abi::XnlModeConfig xnl_mode_cfg{};
  if (has_xnl) {
    const char* mode_s = xopt.mode_override ? xopt.mode_override : std::getenv("SWG_XNL_MODE");
    const char* lag_s = xopt.lag_override ? xopt.lag_override : std::getenv("SWG_XNL_LAG");
    const phys::xnl::XnlPlanStatus ms = abi::parse_xnl_env_options<kM>(
        mode_s, lag_s, p.nstatc == 0, xopt.allow_fast_opt_in, eff_crown_mutant, &xnl_mode_cfg, err);
    if (ms != phys::xnl::XnlPlanStatus::kOk) return false;
    if (xnl_mode_cfg.mode == phys::xnl::XnlMode::kFast) {
      if (err) {
        *err = (p.iquad == 53)
                   ? "SWG_XNL_MODE=fast refused fail-closed for IQUAD=53: F4 Froude ladder fails G2 against M1(h_exact) "
                     "due to SWAN 0.01 m q_symmetry cliffs (research-only in tests/xnl_fast)"
                   : "SWG_XNL_MODE=fast refused fail-closed in S2 CUDA solver: Deep F1+F2 achieves ~1.68x single-eval vs "
                     "real 38 us/pt Mode-1 2-Ring (< 3.0x G3 threshold; standalone research in tests/xnl_fast)";
      }
      return false;
    }
  }

  // Build exact first-visit hoisting plan F_1..F_4 (sorted by depth key for L2 locality) when admissible.
  // Keep in-level fallback when SETUP mutates depth between iterations (p.lsetup != 0) or ring plan unavailable.
  phys::xnl::XnlRingPlanHost mut_ring_plan{};
  const phys::xnl::XnlRingPlanHost* active_ring_plan = c.xnl_ring_plan.get();
  if constexpr (kM) {
    if (has_xnl && active_ring_plan && phys::xnl::xnl_mutant_affects_plan_build(eff_crown_mutant)) {
      const real* const dep2_in = in.compda + static_cast<size_t>(p.jdp2) * static_cast<size_t>(p.mcgrd);
      const phys::xnl::XnlPlanStatus mst = mut_ring_plan.build<true>(
          p.xnl_cfg, c.spcsig.data(), c.spcdir.data(), p.msc, p.mdc, dep2_in + 1, p.mcgrd - 1, eff_crown_mutant);
      if (mst != phys::xnl::XnlPlanStatus::kOk) {
        if (err) *err = "s2_solve_cuda: mutant XnlRingPlanHost::build failed";
        return false;
      }
      active_ring_plan = &mut_ring_plan;
    }
  }
  S2XnlHoistPlan hoist_plan{};
  const bool hoist_candidate = has_xnl && xopt.enable_hoist && (p.kreptx == 0) && (p.lsetup == 0) &&
                               (p.idiffr == 0) && (active_ring_plan != nullptr) &&
                               phys::xnl::xnl_crown_strict_admissible(p.xnl_cfg);
  if (hoist_candidate) {
    const phys::xnl::XnlPlanStatus hp =
        s2_build_xnl_hoist_plan<kM>(c, in.compda, eff_crown_mutant, &hoist_plan, err, active_ring_plan);
    if (hp != phys::xnl::XnlPlanStatus::kOk) return false;
  }
  const bool precor_flag = (p.iwind >= 3 && p.nstatc == 0 && p.icond != 4);
  const bool lpredt_hits_xnl = (p.icond != 4 && p.nstatc == 0 && !precor_flag);
  const bool need_inlevel_xnl = has_xnl && (!hoist_plan.valid || xopt.enable_shadow || lpredt_hits_xnl);

  // Upload legacy in-level XnlDeviceTable ONLY when genuinely needed (non-hoistable iter 1 LPREDT, KREPTX!=0,
  // LSETUP!=0, or explicit shadow validation). Hoisted-only solves use ONLY the 1.04 MB 2-Ring slab!
  int32_t max_xnl_pairs = 0;
  std::vector<std::unique_ptr<phys::xnl::XnlDeviceTable>> d_xnl_holders;
  std::vector<phys::xnl::XnlSpectralView> h_xnl_specs;
  std::vector<phys::xnl::XnlTableView> h_xnl_tables;
  std::vector<phys::xnl::XnlPairScheduleView> h_xnl_scheds;
  DevBuf<phys::xnl::XnlSpectralView> d_xnl_specs;
  DevBuf<phys::xnl::XnlTableView> d_xnl_tables;
  DevBuf<phys::xnl::XnlPairScheduleView> d_xnl_scheds;
  if (need_inlevel_xnl) {
    const size_t nt = c.xnl_db.tables.size();
    d_xnl_holders.reserve(nt);
    h_xnl_specs.resize(nt);
    h_xnl_tables.resize(nt);
    h_xnl_scheds.resize(nt);
    for (size_t i = 0; i < nt; ++i) {
      d_xnl_holders.push_back(std::make_unique<phys::xnl::XnlDeviceTable>());
      phys::xnl::XnlSpectralHost gs = c.xnl_db.grid_specs[i];
      gs.view = s2_bound_xnl_spec(gs);
      if (!d_xnl_holders[i]->upload(gs, c.xnl_db.tables[i], c.xnl_db.schedules[i])) {
        if (err) *err = "s2_solve_cuda: failed to upload XnlDeviceTable " + std::to_string(i);
        return false;
      }
      h_xnl_specs[i] = d_xnl_holders[i]->d_sp;
      h_xnl_tables[i] = d_xnl_holders[i]->d_tab;
      h_xnl_scheds[i] = d_xnl_holders[i]->d_sched;
      if (h_xnl_scheds[i].n_pairs > max_xnl_pairs) max_xnl_pairs = h_xnl_scheds[i].n_pairs;
    }
    if (!d_xnl_specs.upload_vec(h_xnl_specs, err, "xnl_specs")) return false;
    if (!d_xnl_tables.upload_vec(h_xnl_tables, err, "xnl_tables")) return false;
    if (!d_xnl_scheds.upload_vec(h_xnl_scheds, err, "xnl_scheds")) return false;
  }

  const phys::qcm::QcmConst bound_qcm = s2_bound_qcm(c);
  const S2WsLayout ws = s2_build_ws_layout(
      p, has_qcm ? &bound_qcm : nullptr,
      c.dia4_comps.empty() ? nullptr : c.dia4_comps.data(),
      static_cast<int32_t>(c.dia4_comps.size()), max_xnl_pairs, need_inlevel_xnl);

  // Determine concurrent slot budget (bound workspace VRAM cleanly to <= 128 MiB)
  int32_t max_w = 1;
  for (int32_t s = 0; s < 4; ++s) {
    if (c.sched[s].max_width > max_w) max_w = c.sched[s].max_width;
  }
  const int64_t bytes_per_slot = ws.total_reals * static_cast<int64_t>(sizeof(real)) +
                                 ws.total_i32 * static_cast<int64_t>(sizeof(int32_t)) +
                                 ws.total_u8 +
                                 ws.total_f64 * static_cast<int64_t>(sizeof(double));
  constexpr int64_t kMaxWsBytes = 128LL * 1024LL * 1024LL;
  int32_t max_slots = max_w;
  if (bytes_per_slot > 0) {
    const int64_t cap = std::max<int64_t>(1, kMaxWsBytes / bytes_per_slot);
    if (max_slots > static_cast<int32_t>(cap)) max_slots = static_cast<int32_t>(cap);
  }
  if (max_slots < 1) max_slots = 1;

  // Upload static grid & spectral tables
  DevBuf<int32_t> d_kgrpnt, d_qtl1_is3, d_pair_is1, d_pair_is2, d_cross;
  DevBuf<real> d_xcgrid, d_ycgrid, d_spcsig, d_spcdir, d_sigpow, d_coslat, d_tanlat;
  DevBuf<real> d_af11, d_qtl1, d_qtl2, d_fb, d_fbdxy, d_ebig;
  DevBuf<phys::VegLayer> d_veg;
  DevBuf<phys::ObstacleDesc> d_obsts;
  DevBuf<real> d_obst_xcrp, d_obst_ycrp, d_obst_trcf1d, d_obst_trcf2d;
  DevBuf<phys::xnl::Dia4Comp> d_dia4_comps;
  DevBuf<real> d_dia4_af11;

  // QCM device tables
  DevBuf<real> d_qcm_kx, d_qcm_ky, d_qcm_xpsc, d_qcm_xpd, d_qcm_ypd, d_qcm_kxd, d_qcm_kyd;
  DevBuf<double> d_qcm_wsave, d_qcm_wsavd;
  DevBuf<real> d_qcm_dep, d_qcm_ux, d_qcm_uy, d_qcm_wlev;

  if (!d_kgrpnt.upload_vec(c.kgrpnt, err, "kgrpnt")) return false;
  if (!d_xcgrid.upload_vec(c.xcgrid, err, "xcgrid")) return false;
  if (!d_ycgrid.upload_vec(c.ycgrid, err, "ycgrid")) return false;
  if (!d_spcsig.upload_vec(c.spcsig, err, "spcsig")) return false;
  if (!d_spcdir.upload_vec(c.spcdir, err, "spcdir")) return false;
  if (!d_sigpow.upload_vec(c.sigpow, err, "sigpow")) return false;
  if (!d_coslat.upload_vec(c.coslat, err, "coslat")) return false;
  if (!d_tanlat.upload_vec(c.tanlat, err, "tanlat")) return false;
  if (!d_af11.upload_vec(c.af11, err, "af11")) return false;
  if (!d_qtl1.upload_vec(c.qtl1, err, "qtl1")) return false;
  if (!d_qtl2.upload_vec(c.qtl2, err, "qtl2")) return false;
  if (!d_qtl1_is3.upload_vec(c.qtl1_is3, err, "qtl1_is3")) return false;
  if (!d_pair_is1.upload_vec(c.pair_is1, err, "pair_is1")) return false;
  if (!d_pair_is2.upload_vec(c.pair_is2, err, "pair_is2")) return false;
  if (!d_veg.upload_vec(c.veg_layers, err, "veg_layers")) return false;
  if (!d_cross.upload_vec(c.cross, err, "cross")) return false;
  if (!d_fb.upload_vec(c.fb, err, "fb")) return false;
  if (!d_fbdxy.upload_vec(c.fbdxy, err, "fbdxy")) return false;
  if (!d_ebig.upload_vec(c.ebig, err, "ebig")) return false;
  if (!d_dia4_comps.upload_vec(c.dia4_comps, err, "dia4_comps")) return false;
  if (!d_dia4_af11.upload_vec(c.dia4_af11_pool, err, "dia4_af11")) return false;

  // Flatten and upload obstacle descriptors + nested arrays
  if (!c.obsts.empty()) {
    std::vector<real> flat_x, flat_y, flat_t1, flat_t2;
    std::vector<size_t> off_x(c.obsts.size(), 0), off_y(c.obsts.size(), 0);
    std::vector<size_t> off_t1(c.obsts.size(), 0), off_t2(c.obsts.size(), 0);
    for (size_t i = 0; i < c.obsts.size(); ++i) {
      off_x[i] = flat_x.size();
      if (i < c.obst_xcrp.size()) flat_x.insert(flat_x.end(), c.obst_xcrp[i].begin(), c.obst_xcrp[i].end());
      off_y[i] = flat_y.size();
      if (i < c.obst_ycrp.size()) flat_y.insert(flat_y.end(), c.obst_ycrp[i].begin(), c.obst_ycrp[i].end());
      off_t1[i] = flat_t1.size();
      if (i < c.obst_trcf1d.size()) flat_t1.insert(flat_t1.end(), c.obst_trcf1d[i].begin(), c.obst_trcf1d[i].end());
      off_t2[i] = flat_t2.size();
      if (i < c.obst_trcf2d.size()) flat_t2.insert(flat_t2.end(), c.obst_trcf2d[i].begin(), c.obst_trcf2d[i].end());
    }
    if (!d_obst_xcrp.upload_vec(flat_x, err, "obst_xcrp")) return false;
    if (!d_obst_ycrp.upload_vec(flat_y, err, "obst_ycrp")) return false;
    if (!d_obst_trcf1d.upload_vec(flat_t1, err, "obst_trcf1d")) return false;
    if (!d_obst_trcf2d.upload_vec(flat_t2, err, "obst_trcf2d")) return false;

    std::vector<phys::ObstacleDesc> h_obsts = c.obsts;
    for (size_t i = 0; i < h_obsts.size(); ++i) {
      h_obsts[i].xcrp = (i < c.obst_xcrp.size() && !c.obst_xcrp[i].empty()) ? (d_obst_xcrp.ptr + off_x[i]) : nullptr;
      h_obsts[i].ycrp = (i < c.obst_ycrp.size() && !c.obst_ycrp[i].empty()) ? (d_obst_ycrp.ptr + off_y[i]) : nullptr;
      h_obsts[i].trcf1d = (i < c.obst_trcf1d.size() && !c.obst_trcf1d[i].empty()) ? (d_obst_trcf1d.ptr + off_t1[i]) : nullptr;
      h_obsts[i].trcf2d = (i < c.obst_trcf2d.size() && !c.obst_trcf2d[i].empty()) ? (d_obst_trcf2d.ptr + off_t2[i]) : nullptr;
    }
    if (!d_obsts.upload_vec(h_obsts, err, "obsts")) return false;
  }

  // Upload QCM host tables if enabled
  phys::qcm::QcmConst d_qcm = c.qcm;
  if (has_qcm) {
    if (!d_qcm_kx.upload_vec(c.qcm_kx, err, "qcm_kx")) return false;
    if (!d_qcm_ky.upload_vec(c.qcm_ky, err, "qcm_ky")) return false;
    if (!d_qcm_xpsc.upload_vec(c.qcm_xpsc, err, "qcm_xpsc")) return false;
    if (!d_qcm_xpd.upload_vec(c.qcm_xpd, err, "qcm_xpd")) return false;
    if (!d_qcm_ypd.upload_vec(c.qcm_ypd, err, "qcm_ypd")) return false;
    if (!d_qcm_kxd.upload_vec(c.qcm_kxd, err, "qcm_kxd")) return false;
    if (!d_qcm_kyd.upload_vec(c.qcm_kyd, err, "qcm_kyd")) return false;
    if (!d_qcm_wsave.upload_vec(c.qcm_wsave, err, "qcm_wsave")) return false;
    if (!d_qcm_wsavd.upload_vec(c.qcm_wsavd, err, "qcm_wsavd")) return false;
    if (!d_qcm_dep.upload_vec(c.qcm_depth_arr, err, "qcm_dep")) return false;
    if (!d_qcm_ux.upload_vec(c.qcm_ux_arr, err, "qcm_ux")) return false;
    if (!d_qcm_uy.upload_vec(c.qcm_uy_arr, err, "qcm_uy")) return false;
    if (!d_qcm_wlev.upload_vec(c.qcm_wlev_arr, err, "qcm_wlev")) return false;
    d_qcm.kx = d_qcm_kx.ptr;
    d_qcm.ky = d_qcm_ky.ptr;
    d_qcm.xpsc = d_qcm_xpsc.ptr;
    d_qcm.xpd = d_qcm_xpd.ptr;
    d_qcm.ypd = d_qcm_ypd.ptr;
    d_qcm.kxd = d_qcm_kxd.ptr;
    d_qcm.kyd = d_qcm_kyd.ptr;
    d_qcm.spcsig = d_spcsig.ptr;
    d_qcm.spcdir = d_spcdir.ptr;
    d_qcm.wsave = d_qcm_wsave.ptr;
    d_qcm.wsavd = d_qcm_wsavd.ptr;
    d_qcm.g_depth.arr = d_qcm_dep.ptr;
    d_qcm.g_ux.arr = d_qcm_ux.ptr;
    d_qcm.g_uy.arr = d_qcm_uy.ptr;
    d_qcm.g_wlev.arr = d_qcm_wlev.ptr;
    d_qcm.kgrpgl = d_kgrpnt.ptr;
  }

  // Mutable simulation state & persistent auxiliary device arrays
  DevBuf<real> d_ac2, d_ac1, d_compda;
  DevBuf<real> d_urmstop, d_bphtmp, d_memnl4, d_memsina, d_memsinb, d_membrg, d_memqcm, d_memqcb;
  DevBuf<real> d_disbk0, d_disbk1;
  DevBuf<real> d_dif_k, d_dif_cg, d_dif_en_a, d_dif_en_b, d_difparam, d_difpardx, d_difpardy;
  DevBuf<real> d_hsacc0, d_hsacc1, d_hsacc2, d_sacc0, d_sacc1, d_sacc2, d_hsdifc, d_tmdifc;
  DevBuf<real> d_setpda, d_setup_res_buf;
  DevBuf<phys::setup::SetupResult> d_setup_res;
  DevBuf<real> d_slots_r;
  DevBuf<int32_t> d_slots_i32;
  DevBuf<uint8_t> d_slots_u8;
  DevBuf<double> d_slots_f64;
  DevBuf<S2QcmSlot> d_qcm_slots;
  DevBuf<uint64_t> d_counters;
  DevBuf<int32_t> d_nocnv;
  DevBuf<S2ConvOut> d_conv;

  // SWBIPM scratch
  DevBuf<int32_t> d_bipm_hit, d_bipm_box;
  DevBuf<real> d_bipm_kw;

  // Sweep schedule buffers
  DevBuf<int32_t> d_sched_ix[4], d_sched_iy[4];

  // ADR-0008 pre-sweep XNL hoisting & shadow comparator device buffers (ALL pre-allocated once -> 0 loop cudaMalloc!)
  // Default hoisted GPU backend: Lane A's 2-Ring SMEM engine via single-TU Xnl2RingCudaAdapter (0 B/pt scratch!).
  DevBuf<int32_t> d_hoist_pt[4], d_hoist_case[4], d_hoist_tab[4];
  DevBuf<real> d_hoist_scale;
  DevBuf<uint8_t> d_hoist_elig;
  DevBuf<uint32_t> d_hoist_ev;
  DevBuf<uint64_t> d_xnl_pt_gen;
  DevBuf<unsigned long long> d_hoist_cnt3;
  DevBuf<real> d_xnl_shadow_ref;
  DevBuf<XnlHoistShadowStats> d_xnl_shadow_stats;
  phys::xnl::Xnl2RingCudaAdapter default_xnl_ctx{};
  int32_t max_hoist_len = 0;

  if (hoist_plan.valid) {
    for (int32_t s = 0; s < 4; ++s) {
      const auto& set = hoist_plan.sets[s];
      const int32_t n = static_cast<int32_t>(set.size());
      if (n > max_hoist_len) max_hoist_len = n;
      if (n == 0) continue;
      std::vector<int32_t> h_pt(static_cast<size_t>(n));
      std::vector<int32_t> h_cs(static_cast<size_t>(n), 0);
      std::vector<int32_t> h_tb(static_cast<size_t>(n));
      for (int32_t i = 0; i < n; ++i) {
        h_pt[static_cast<size_t>(i)] = set[static_cast<size_t>(i)].pt_idx;
        h_tb[static_cast<size_t>(i)] = set[static_cast<size_t>(i)].tab_idx;
      }
      if (!d_hoist_pt[s].upload_vec(h_pt, err, "hoist_pt")) return false;
      if (!d_hoist_case[s].upload_vec(h_cs, err, "hoist_case")) return false;
      if (!d_hoist_tab[s].upload_vec(h_tb, err, "hoist_tab")) return false;
    }
    if (max_hoist_len > 0) {
      if (!d_hoist_scale.alloc(static_cast<size_t>(max_hoist_len), err, "hoist_scale")) return false;
      if (!d_hoist_elig.alloc(static_cast<size_t>(max_hoist_len), err, "hoist_elig")) return false;
      if (!d_hoist_ev.alloc_zero(static_cast<size_t>(max_hoist_len), err, "hoist_ev")) return false;
    }
    if (!d_xnl_pt_gen.alloc_zero(static_cast<size_t>(mc), err, "xnl_pt_gen")) return false;
    if (!d_hoist_cnt3.alloc_zero(3, err, "hoist_cnt3")) return false;
    if (xopt.enable_shadow) {
      if (!d_xnl_shadow_ref.alloc_zero(static_cast<size_t>(max_slots) * static_cast<size_t>(p.nb), err,
                                       "xnl_shadow_ref")) {
        return false;
      }
      if (!d_xnl_shadow_stats.alloc_zero(1, err, "xnl_shadow_stats")) return false;
    }
    if (!xopt.eval_fn && max_hoist_len > 0 && active_ring_plan) {
      const phys::xnl::XnlPlanStatus ist =
          default_xnl_ctx.init_from_host_plan(*active_ring_plan, kM, 0u, err);
      if (ist != phys::xnl::XnlPlanStatus::kOk) return false;
      if constexpr (kM) {
        if (p.mutant == kS2MutNlQuad) default_xnl_ctx.set_cfg_mutant_override(phys::xnl::kXnlMutWrtDropSym2);
      }
      default_xnl_ctx.set_work_eligible(d_hoist_elig.ptr);
    }
  }
  const XnlHoistEvalFn eval_fn = xopt.eval_fn ? xopt.eval_fn : &phys::xnl::Xnl2RingCudaAdapter::eval_hook;
  void* const eval_ctx = xopt.eval_fn ? xopt.eval_ctx : static_cast<void*>(&default_xnl_ctx);

  if (!d_ac2.upload(in.ac2, in.nac2, err, "ac2")) return false;
  if (in.nac1 > 0 && !d_ac1.upload(in.ac1, in.nac1, err, "ac1")) return false;
  if (!d_compda.upload(in.compda, in.ncompda, err, "compda")) return false;
  S2IterLog log_buf;

  if (!d_urmstop.alloc_zero(static_cast<size_t>(mc), err, "urmstop")) return false;
  if (!d_bphtmp.alloc_zero(static_cast<size_t>(mc), err, "bphtmp")) return false;
  if (p.iquad >= 3 && !d_memnl4.alloc_zero(nac, err, "memnl4")) return false;
  if (p.iwind == 8) {
    if (!d_memsina.alloc_zero(nac, err, "memsina")) return false;
    if (!d_memsinb.alloc_zero(nac, err, "memsinb")) return false;
  }
  if (p.ibrag == 3 && !d_membrg.alloc_zero(nac, err, "membrg")) return false;
  if (p.iqcm > 0 && !d_memqcm.alloc_zero(nac, err, "memqcm")) return false;
  if (p.isurf > 0 && p.igen == 4 && !d_memqcb.alloc_zero(nac, err, "memqcb")) return false;
  if (has_qcm) {
    if (!d_disbk0.alloc_zero(static_cast<size_t>(mc), err, "disbk0")) return false;
    if (!d_disbk1.alloc_zero(static_cast<size_t>(mc), err, "disbk1")) return false;
    d_qcm.disbk0 = d_disbk0.ptr;
  }
  if (p.idiffr == 1) {
    if (!d_dif_k.alloc_zero(static_cast<size_t>(mc), err, "dif_k")) return false;
    if (!d_dif_cg.alloc_zero(static_cast<size_t>(mc), err, "dif_cg")) return false;
    if (!d_dif_en_a.alloc_zero(static_cast<size_t>(mc), err, "dif_en_a")) return false;
    if (!d_dif_en_b.alloc_zero(static_cast<size_t>(mc), err, "dif_en_b")) return false;
    if (!d_difparam.alloc_zero(static_cast<size_t>(mc), err, "difparam")) return false;
    if (!d_difpardx.alloc_zero(static_cast<size_t>(mc), err, "difpardx")) return false;
    if (!d_difpardy.alloc_zero(static_cast<size_t>(mc), err, "difpardy")) return false;
  }
  if (p.ibiph == 3) {
    const size_t ng = static_cast<size_t>(p.mxc) * static_cast<size_t>(p.myc);
    if (!d_bipm_hit.alloc_zero(ng, err, "bipm_hit")) return false;
    if (!d_bipm_kw.alloc_zero(ng, err, "bipm_kw")) return false;
    if (!d_bipm_box.alloc_zero(2, err, "bipm_box")) return false;
  }
  int32_t setup_has_land = 0;
  if (p.lsetup > 0) {
    for (int32_t kv : c.kgrpnt) {
      if (kv <= 1) { setup_has_land = 1; break; }
    }
    if (!d_setpda.alloc_zero(static_cast<size_t>(mc) * phys::setup::kMstpda, err, "setpda")) return false;
    if (!d_setup_res_buf.alloc_zero(static_cast<size_t>(mc), err, "setup_sor_tmp")) return false;
    if (!d_setup_res.alloc_zero(1, err, "setup_res")) return false;
  }

  if (!d_hsacc0.alloc_zero(static_cast<size_t>(mc), err, "hsacc0")) return false;
  if (!d_hsacc1.alloc_zero(static_cast<size_t>(mc), err, "hsacc1")) return false;
  if (!d_hsacc2.alloc_zero(static_cast<size_t>(mc), err, "hsacc2")) return false;
  if (!d_sacc0.alloc_zero(static_cast<size_t>(mc), err, "sacc0")) return false;
  if (!d_sacc1.alloc_zero(static_cast<size_t>(mc), err, "sacc1")) return false;
  if (!d_sacc2.alloc_zero(static_cast<size_t>(mc), err, "sacc2")) return false;
  if (!d_hsdifc.alloc_zero(static_cast<size_t>(mc), err, "hsdifc")) return false;
  if (!d_tmdifc.alloc_zero(static_cast<size_t>(mc), err, "tmdifc")) return false;

  if (!d_slots_r.alloc_zero(static_cast<size_t>(max_slots) * static_cast<size_t>(ws.total_reals), err, "slots_r")) return false;
  if (!d_slots_i32.alloc_zero(static_cast<size_t>(max_slots) * static_cast<size_t>(ws.total_i32), err, "slots_i32")) return false;
  if (!d_slots_u8.alloc_zero(static_cast<size_t>(max_slots) * static_cast<size_t>(ws.total_u8), err, "slots_u8")) return false;
  if (ws.total_f64 > 0) {
    if (!d_slots_f64.alloc_zero(static_cast<size_t>(max_slots) * static_cast<size_t>(ws.total_f64), err, "slots_f64")) return false;
  }
  if (has_qcm) {
    if (!d_qcm_slots.alloc_zero(static_cast<size_t>(max_slots), err, "qcm_slots")) return false;
  }
  if (!d_counters.alloc_zero(kS2NumCounters, err, "counters")) return false;
  if (!d_nocnv.alloc_zero(1, err, "nocnv")) return false;
  if (!d_conv.alloc_zero(1, err, "conv")) return false;

  for (int32_t s = 0; s < 4; ++s) {
    if (!d_sched_ix[s].upload_vec(c.sched[s].level_ix, err, "sched_ix")) return false;
    if (!d_sched_iy[s].upload_vec(c.sched[s].level_iy, err, "sched_iy")) return false;
  }

  S2DeviceViews v{};
  v.p = p;
  v.p.it = in.it;  // step counter of this solve (the generation's p.it is the IT it was built at)
  v.ws = ws;
  v.kgrpnt = d_kgrpnt.ptr;
  v.xcgrid = d_xcgrid.ptr;
  v.ycgrid = d_ycgrid.ptr;
  v.spcsig = d_spcsig.ptr;
  v.spcdir = d_spcdir.ptr;
  v.sigpow = d_sigpow.ptr;
  v.coslat = d_coslat.ptr;
  v.tanlat = d_tanlat.ptr;
  v.af11 = d_af11.ptr;
  v.qtl1 = d_qtl1.ptr;
  v.qtl2 = d_qtl2.ptr;
  v.qtl1_is3 = d_qtl1_is3.ptr;
  v.pair_is1 = d_pair_is1.ptr;
  v.pair_is2 = d_pair_is2.ptr;
  v.veg_layers = d_veg.ptr;
  v.obsts = d_obsts.ptr;
  v.cross = d_cross.ptr;
  v.fb = d_fb.ptr;
  v.fbdxy = d_fbdxy.ptr;
  v.qcm_p1 = d_qcm;
  v.qcm_p1.propsl = 1;
  v.qcm_p2 = d_qcm;
  v.qcm_p2.propsl = 2;
  v.dia4_comps = d_dia4_comps.ptr;
  v.dia4_af11_pool = d_dia4_af11.ptr;
  v.xnl_num_tables = static_cast<int32_t>(h_xnl_tables.size());
  v.xnl_specs = d_xnl_specs.ptr;
  v.xnl_tables = d_xnl_tables.ptr;
  v.xnl_scheds = d_xnl_scheds.ptr;
  v.ebig = d_ebig.ptr;
  v.ac2 = d_ac2.ptr;
  v.ac1 = d_ac1.ptr;
  v.compda = d_compda.ptr;
  v.urmstop = d_urmstop.ptr;
  v.bphtmp = d_bphtmp.ptr;
  v.memnl4 = d_memnl4.ptr;
  v.memsina = d_memsina.ptr;
  v.memsinb = d_memsinb.ptr;
  v.membrg = d_membrg.ptr;
  v.memqcm = d_memqcm.ptr;
  v.memqcb = d_memqcb.ptr;
  v.disbk0 = d_disbk0.ptr;
  v.disbk1 = d_disbk1.ptr;
  v.dif_k = d_dif_k.ptr;
  v.dif_cg = d_dif_cg.ptr;
  v.dif_en_a = d_dif_en_a.ptr;
  v.dif_en_b = d_dif_en_b.ptr;
  v.difparam = d_difparam.ptr;
  v.difpardx = d_difpardx.ptr;
  v.difpardy = d_difpardy.ptr;
  v.hsacc0 = d_hsacc0.ptr;
  v.hsacc1 = d_hsacc1.ptr;
  v.hsacc2 = d_hsacc2.ptr;
  v.sacc0 = d_sacc0.ptr;
  v.sacc1 = d_sacc1.ptr;
  v.sacc2 = d_sacc2.ptr;
  v.hsdifc = d_hsdifc.ptr;
  v.tmdifc = d_tmdifc.ptr;
  v.slots_r = d_slots_r.ptr;
  v.slots_i32 = d_slots_i32.ptr;
  v.slots_u8 = d_slots_u8.ptr;
  v.slots_f64 = d_slots_f64.ptr;
  v.qcm_slots = d_qcm_slots.ptr;
  v.counters = d_counters.ptr;
  v.nocnv = d_nocnv.ptr;
  v.xnl_pt_gen = d_xnl_pt_gen.ptr;
  v.xnl_shadow_ref = d_xnl_shadow_ref.ptr;
  v.xnl_shadow_stats = d_xnl_shadow_stats.ptr;

  DevBuf<S2DeviceViews> d_views;
  if (!d_views.upload(&v, 1, err, "device_views")) return false;
  S2DeviceViews* const dv_mut = d_views.ptr;
  const S2DeviceViews* const dv = d_views.ptr;

  const int32_t kBlk = 128;
  const int32_t ngrid = p.mxc * p.myc;
  const int32_t grid_mc = (mc + kBlk - 1) / kBlk;
  const int32_t grid_ng = (ngrid + kBlk - 1) / kBlk;
  const int32_t grid_nb = (p.nb + kBlk - 1) / kBlk;

  // SLOT1.ZERO + HSACC1=99999 + INSAC
  s2_slot1_zero_kernel<<<grid_nb, kBlk>>>(dv);
  s2_init_hsacc1_kernel<<<grid_mc, kBlk>>>(d_hsacc1.ptr, mc);
  s2_insac_dry_kernel<<<1, 1>>>(dv);
  s2_insac_kernel<<<grid_ng, kBlk>>>(dv);
  if (!check_cuda(cudaGetLastError(), err, "init_launch")) return false;

  int32_t modgam = in.modgam;  // SWCOMM4 MODGAM at entry (SAVE: carries over between COMPUTEs)
  bool converged = false;
  real accur = real(0.0f);
  int32_t iters_run = 0;
  int32_t final_nwet = 0;
  int32_t final_iaccur = 0;
  int32_t final_nocnv = 0;
  uint32_t setup_ev = 0u;
  int32_t setup_csetup = 1;
  int32_t setup_sor_iters = 0;
  uint64_t h_counters[kS2NumCounters] = {};
  uint64_t xnl_generation = 0ull;
  uint64_t xnl_hoist_passes = 0ull;
  uint64_t xnl_inlevel_points = 0ull;
  std::vector<int32_t> perm_ix, perm_iy;
  if (!check_cuda(cudaDeviceSynchronize(), err, "pre_iter_sync")) return false;
  const auto t_iter0 = std::chrono::steady_clock::now();

  for (int32_t iter = 1; iter <= p.itermx; ++iter) {
    S2SetupLine iter_setup;  // SETUP2D PRINT record of this iteration (host PRINT path only)
    iters_run = iter;
    if (!check_cuda(cudaMemset(d_nocnv.ptr, 0, sizeof(int32_t)), err, "zero_nocnv")) return false;

    // Iteration-start array resets
    s2_init_iter_kernel<<<grid_mc, kBlk>>>(dv);

    // DIFPAR diffraction pass
    if (p.idiffr == 1) {
      s2_diffrac_moments_kernel<<<grid_mc, kBlk>>>(dv);
      const int32_t n_smooth = static_cast<int32_t>(p.diffrac.smnum);
      real* cur_en = v.dif_en_a;
      real* nxt_en = v.dif_en_b;
      for (int32_t ism = 0; ism < n_smooth; ++ism) {
        s2_diffrac_smooth_kernel<<<grid_ng, kBlk>>>(dv, cur_en, nxt_en);
        std::swap(cur_en, nxt_en);
      }
      s2_diffrac_amp_init_kernel<<<grid_mc, kBlk>>>(dv, cur_en);
      s2_diffrac_param_kernel<<<grid_ng, kBlk>>>(dv, cur_en);
      s2_diffrac_grad_kernel<<<grid_ng, kBlk>>>(dv);
      h_counters[kS2CntDiffracPasses] += 1u;
    }

    // SWBIPM spatial biphase smoothing for IBIPH=3
    if (p.ibiph == 3 && p.jhsibc >= 0 && p.jbiph >= 0) {
      s2_swbipm_kw_kernel<<<grid_ng, kBlk>>>(dv, d_bipm_hit.ptr, d_bipm_kw.ptr);
      s2_swbipm_reduce_kernel<<<1, 1>>>(dv, d_bipm_hit.ptr, d_bipm_kw.ptr, d_bipm_box.ptr);
      s2_swbipm_smooth_kernel<<<grid_ng, kBlk>>>(dv, d_bipm_box.ptr);
    }

    // 4 level-scheduled Gauss-Seidel sweeps
    const bool lpredt_iter = (p.icond != 4 && iter == 1 && p.nstatc == 0);
    for (int32_t s = 0; s < 4; ++s) {
      const S2SweepSched& sc = c.sched[s];
      if (perm_seed != 0u && !sc.level_ix.empty()) {
        s2_permute_levels(sc, perm_seed, iter, &perm_ix, &perm_iy);
        if (!check_cuda(cudaMemcpy(d_sched_ix[s].ptr, perm_ix.data(),
                                   perm_ix.size() * sizeof(int32_t), cudaMemcpyHostToDevice),
                        err, "perm_ix")) {
          return false;
        }
        if (!check_cuda(cudaMemcpy(d_sched_iy[s].ptr, perm_iy.data(),
                                   perm_iy.size() * sizeof(int32_t), cudaMemcpyHostToDevice),
                        err, "perm_iy")) {
          return false;
        }
      }
      S2SweepArgs sa = s2_make_sweep_args(p, iter, sc.swpdir, sc.ksx, sc.ksy, modgam);
      const XnlHoistRefusal hr =
          xnl_check_hoist_admissible(sa.iquad_eff, iter, lpredt_iter, p.kreptx, p.xnl_cfg);
      const bool do_hoist = has_xnl && hoist_plan.valid && (hr == XnlHoistRefusal::kAdmitted);
      if (do_hoist) {
        xnl_generation += 1ull;
        const int32_t nw = static_cast<int32_t>(hoist_plan.sets[s].size());
        if (nw > 0) {
          const int32_t g_prep = (nw + kBlk - 1) / kBlk;
          const real* const d_dep2 = d_compda.ptr + static_cast<size_t>(p.jdp2) * static_cast<size_t>(mc);
          k_xnl_hoist_prep_points<kM><<<g_prep, kBlk>>>(
              nw, d_hoist_pt[s].ptr, d_hoist_case[s].ptr, d_hoist_tab[s].ptr, nullptr, d_ac2.ptr,
              static_cast<int64_t>(mc) * p.nb, d_dep2, mc, d_sigpow.ptr, d_sigpow.ptr + p.msc, p.mdc,
              p.msc, p.frintf, p.ddir, p.grav, p.pwtail[5], p.pwtail[6], p.psurf[1],
              p.triad.ptriad[2], p.acupda, p.isurf, p.iqcm, p.itriad, eff_crown_mutant,
              xnl_generation, d_xnl_pt_gen.ptr, mc, d_hoist_scale.ptr, d_hoist_elig.ptr,
              d_hoist_cnt3.ptr);

          phys::xnl::XnlHoistLaunchArgs hargs{};
          hargs.n_work = nw;
          hargs.work_pt_idx = d_hoist_pt[s].ptr;
          hargs.work_case_idx = d_hoist_case[s].ptr;
          hargs.work_table_idx = d_hoist_tab[s].ptr;
          hargs.ac2 = d_ac2.ptr;
          hargs.memnl4 = d_memnl4.ptr;
          hargs.ac2_case_stride = static_cast<int64_t>(mc) * p.nb;
          hargs.memnl4_case_stride = static_cast<int64_t>(mc) * p.nb;
          hargs.depth = d_dep2;
          hargs.depth_case_stride = mc;
          hargs.case_depth_group = nullptr;
          hargs.work_emax_scale = d_hoist_scale.ptr;
          hargs.work_events = d_hoist_ev.ptr;
          hargs.mutant = kM ? eff_crown_mutant : phys::xnl::kXnlCrownMutNone;
          hargs.elide_dead_tail = (p.xnl_cfg.iq_tail == 1);

          const phys::xnl::XnlPlanStatus hs = eval_fn(hargs, eval_ctx, nullptr, err);
          if (hs != phys::xnl::XnlPlanStatus::kOk) return false;
          xnl_hoist_passes += 1ull;
        }
        s2_k_set_xnl_view<<<1, 1>>>(dv_mut, xnl_generation, sa.iquad_eff, xnl_mode_cfg.mode, true);
        sa.xnl_hoisted = true;
        sa.xnl_shadow = xopt.enable_shadow;
        sa.xnl_expected_gen = xopt.force_stale_gen ? (xnl_generation + 99ull) : xnl_generation;
        sa.xnl_crown_mutant = eff_crown_mutant;
      } else {
        if (hoist_plan.valid) {
          s2_k_set_xnl_view<<<1, 1>>>(dv_mut, xnl_generation, sa.iquad_eff, xnl_mode_cfg.mode, false);
        }
        sa.xnl_hoisted = false;
        sa.xnl_shadow = false;
        if (has_xnl && (sa.iquad_eff == 51 || sa.iquad_eff == 52 || sa.iquad_eff == 53)) {
          xnl_inlevel_points += static_cast<uint64_t>(sc.level_ix.size());
        }
      }
      const size_t nlev = (sc.level_ptr.size() > 1) ? (sc.level_ptr.size() - 1) : 0;
      for (size_t lv = 0; lv < nlev; ++lv) {
        const int32_t beg = sc.level_ptr[lv];
        const int32_t end = sc.level_ptr[lv + 1];
        const int32_t width = end - beg;
        if (width <= 0) continue;
        sa.level_ix = d_sched_ix[s].ptr + beg;
        sa.level_iy = d_sched_iy[s].ptr + beg;
        sa.level_count = width;
        for (int32_t off = 0; off < width; off += max_slots) {
          const int32_t chunk = std::min(max_slots, width - off);
          sa.slot_offset = off;
          s2_k_prep<kM><<<chunk, kBlk>>>(dv, sa);
          s2_k_wind_pred<kM><<<chunk, kBlk>>>(dv, sa);
          s2_k_sintgrl<kM><<<chunk, kBlk>>>(dv, sa);
          s2_k_diss<kM><<<chunk, kBlk>>>(dv, sa);
          if (p.igen != 4) {
            if (sa.iwind_eff > 0 || sa.iwcap_eff > 0) {
              s2_k_wind_wcap<kM><<<chunk, kBlk>>>(dv, sa);
            }
            if (p.itriad > 0) {
              s2_k_triad<kM><<<chunk, kBlk>>>(dv, sa);
            }
            if (sa.iquad_eff == 1 || sa.iquad_eff == 2 || sa.iquad_eff == 3) {
              s2_k_quad_dia<kM><<<chunk, kBlk>>>(dv, sa);
            } else if (sa.iquad_eff == 4 || sa.iquad_eff == 8) {
              s2_k_quad_mdia8<kM><<<chunk, kBlk>>>(dv, sa);
            } else if (sa.iquad_eff == 51 || sa.iquad_eff == 52 || sa.iquad_eff == 53) {
              if (sa.xnl_hoisted && !sa.xnl_shadow) {
                s2_k_xnl_filnl3<kM><<<chunk, kBlk>>>(dv, sa);
              } else {
                s2_k_xnl_prep<<<chunk, kBlk>>>(dv, sa);
                s2_k_xnl_stage1<kM><<<chunk, kBlk>>>(dv, sa);
                s2_k_xnl_stage2_fin<kM><<<chunk, kBlk>>>(dv, sa);
              }
            }
            if ((p.ibrag >= 1 && p.ibrag <= 3) || p.numobs > 0) {
              s2_k_brag_obs<kM><<<chunk, kBlk>>>(dv, sa);
            }
          }
          if (p.iqcm > 0 || p.igen == 4) {
            s2_k_qcm<kM><<<chunk, kBlk>>>(dv, sa);
          }
          s2_k_action_xy<kM><<<chunk, kBlk>>>(dv, sa);
          s2_k_action_sd_solpre<kM><<<chunk, kBlk>>>(dv, sa);
          if (p.acupda != 0) {
            s2_k_solve_post<kM><<<chunk, kBlk>>>(dv, sa);
          }
        }
      }
    }

    // Wave-induced setup SETUPP / SETUP2D (SWAN 41.51 swancom1.ftn:2255)
    if (p.lsetup > 0) {
      phys::setup::cuda::SetupDev sd{
          d_kgrpnt.ptr,
          d_xcgrid.ptr,
          d_ycgrid.ptr,
          d_spcsig.ptr,
          d_spcdir.ptr,
          d_ac2.ptr,
          d_compda.ptr + static_cast<size_t>(p.jdpsav) * mc,
          d_compda.ptr + static_cast<size_t>(p.jdp2) * mc,
          d_compda.ptr + static_cast<size_t>(p.jsetup) * mc,
          d_setpda.ptr,
          d_setup_res_buf.ptr,
          d_setup_res.ptr};
      if (!check_cuda(phys::setup::cuda::setupp_launch(p.setup_c, sd, setup_has_land, nullptr),
                      err, "setupp_launch")) {
        return false;
      }
      phys::setup::SetupResult h_sr{};
      if (!check_cuda(cudaMemcpy(&h_sr, d_setup_res.ptr, sizeof(h_sr), cudaMemcpyDeviceToHost),
                      err, "d2h_setup_res")) {
        return false;
      }
      setup_ev |= h_sr.ev;
      setup_csetup = h_sr.csetup;
      setup_sor_iters = h_sr.sor_iters;
      iter_setup = s2_setup_line(h_sr.sor_ran, h_sr.sor_iters, h_sr.sor_iconv, h_sr.sor_iamout, h_sr.sor_resm0, h_sr.sor_resm,
                                 h_sr.sor_reps);
      if ((h_sr.ev & (phys::setup::kSetupEvNoRefPoint | phys::setup::kSetupEvDegenerate)) != 0u) {
        if (err) *err = "s2_solve_cuda: SETUPP failed closed (ev=" + std::to_string(h_sr.ev) + ")";
        return false;
      }
    }

    // Convergence check
    if (!check_cuda(cudaMemset(d_conv.ptr, 0, sizeof(S2ConvOut)), err, "zero_conv")) return false;
    S2ConvOut h_conv{};
    if (p.pnums[20] == real(0.0f)) {
      s2_saccur_prep_kernel<<<grid_ng, kBlk>>>(dv);
      s2_saccur_mean_kernel<<<1, 1>>>(dv, d_conv.ptr);
      s2_saccur_check_kernel<<<grid_ng, kBlk>>>(dv, d_conv.ptr);
      s2_saccur_dry_check_kernel<<<1, 1>>>(dv, d_conv.ptr);
    } else {
      s2_swstpc_dry_kernel<<<1, 1>>>(dv);
      s2_swstpc_kernel<<<grid_ng, kBlk>>>(dv, d_conv.ptr);
    }

    // QCM bulk dissipation handoff to next iteration
    if (p.isurf > 0 && p.igen == 4) {
      if (!check_cuda(cudaMemcpy(d_disbk0.ptr, d_disbk1.ptr,
                                 static_cast<size_t>(mc) * sizeof(real), cudaMemcpyDeviceToDevice),
                      err, "disbk_copy")) {
        return false;
      }
    }

    if (!check_cuda(cudaGetLastError(), err, "iter_kernels")) return false;
    if (!check_cuda(cudaMemcpy(&h_conv, d_conv.ptr, sizeof(S2ConvOut), cudaMemcpyDeviceToHost),
                    err, "d2h_conv")) {
      return false;
    }

    final_nwet = h_conv.wetgrd;
    final_iaccur = h_conv.iaccur;
    if (p.pnums[20] == real(0.0f)) {
      accur = (h_conv.wetgrd > 0)
                  ? math::detail::div_f(
                        math::detail::mul_f(static_cast<real>(h_conv.iaccur), real(100.0f)),
                        static_cast<real>(h_conv.wetgrd))
                  : real(100.0f);
    } else {
      if (h_conv.wetgrd > 0) {
        const real pct100 = math::detail::div_f(
            math::detail::mul_f(static_cast<real>(h_conv.iaccur), real(10000.0f)),
            static_cast<real>(h_conv.wetgrd));
        accur = math::detail::div_f(static_cast<real>(s2_ceil_i32(pct100)), real(100.0f));
      } else {
        accur = real(100.0f);
      }
    }

    log_buf.push(accur, final_nwet, final_iaccur, iter_setup);

    // Salmon BKD MODGAM update
    if (modgam != 0 && accur >= p.pnums[36]) modgam = 0;

    // SWAN 41.51 swancom1.ftn:2352 termination check
    if ((iter != 1 || p.pnums[20] == real(0.0f)) && accur >= p.pnums[3]) {
      converged = true;
      break;
    }
  }
  if (!check_cuda(cudaDeviceSynchronize(), err, "post_iter_sync")) return false;
  const auto t_iter1 = std::chrono::steady_clock::now();
  const double iter_wall_ms = std::chrono::duration<double, std::milli>(t_iter1 - t_iter0).count();

  // Pull back counters & nocnv FIRST (before touching caller state!)
  uint64_t dev_counters[kS2NumCounters] = {};
  if (!check_cuda(cudaMemcpy(dev_counters, d_counters.ptr, sizeof(dev_counters),
                             cudaMemcpyDeviceToHost),
                  err, "d2h_counters")) {
    return false;
  }
  if (!check_cuda(cudaMemcpy(&final_nocnv, d_nocnv.ptr, sizeof(int32_t), cudaMemcpyDeviceToHost),
                  err, "d2h_nocnv")) {
    return false;
  }
  if (dev_counters[kS2CntQcmErr] > 0 || dev_counters[kS2CntSt6Err] > 0 ||
      dev_counters[kS2CntUncovered] > 0 || dev_counters[kS2CntXnlErr] > 0) {
    if (err) {
      *err = "s2_solve_cuda: runtime physics error counter triggered (qcm=" +
             std::to_string(dev_counters[kS2CntQcmErr]) + ", st6=" +
             std::to_string(dev_counters[kS2CntSt6Err]) + ", xnl=" +
             std::to_string(dev_counters[kS2CntXnlErr]) + ", uncovered=" +
             std::to_string(dev_counters[kS2CntUncovered]) + ")";
    }
    return false;
  }

  // Pull back hoisted XNL counters, device-verified XnlCrownEvent bitmask, & shadow comparator stats
  unsigned long long h_hoist_cnt3[3] = {0ull, 0ull, 0ull};
  XnlHoistShadowStats h_shadow_stats{};
  uint32_t xnl_crown_events = phys::xnl::kXnlCrownNone;
  if (hoist_plan.valid) {
    if (!check_cuda(cudaMemcpy(h_hoist_cnt3, d_hoist_cnt3.ptr, sizeof(h_hoist_cnt3),
                               cudaMemcpyDeviceToHost),
                    err, "d2h_hoist_cnt3")) {
      return false;
    }
    if (!xopt.eval_fn && default_xnl_ctx.ready()) {
      if (default_xnl_ctx.fetch_crown_events(&xnl_crown_events, nullptr, err) != phys::xnl::XnlPlanStatus::kOk) {
        return false;
      }
    } else if (xopt.eval_fn && max_hoist_len > 0 && d_hoist_ev.ptr) {
      std::vector<uint32_t> h_ev(static_cast<size_t>(max_hoist_len), 0u);
      if (!check_cuda(cudaMemcpy(h_ev.data(), d_hoist_ev.ptr, h_ev.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost),
                      err, "d2h_hoist_ev")) {
        return false;
      }
      for (uint32_t evw : h_ev) xnl_crown_events |= evw;
    }
    if ((xnl_crown_events & phys::xnl::kXnlCrownNonFiniteGuard) != 0u) {
      if (err) *err = "s2_solve_cuda: kXnlCrownNonFiniteGuard triggered (fail-closed)";
      return false;
    }
    if (xopt.enable_shadow) {
      if (!check_cuda(cudaMemcpy(&h_shadow_stats, d_xnl_shadow_stats.ptr, sizeof(h_shadow_stats),
                                 cudaMemcpyDeviceToHost),
                      err, "d2h_xnl_shadow_stats")) {
        return false;
      }
    }
    h_shadow_stats.points_hoisted = static_cast<uint64_t>(h_hoist_cnt3[0]);
    h_shadow_stats.points_skipped_ursell = static_cast<uint64_t>(h_hoist_cnt3[1]);
    h_shadow_stats.points_emax_rescaled = static_cast<uint64_t>(h_hoist_cnt3[2]);
  }

  // Download AC2, COMPDA, and SETPDA into transactional local vectors
  std::vector<real> ac2_out(nac);
  std::vector<real> compda_out(in.ncompda);
  std::vector<real> setpda_out((p.lsetup > 0) ? static_cast<size_t>(mc) * phys::setup::kMstpda : 0);
  if (!check_cuda(cudaMemcpy(ac2_out.data(), d_ac2.ptr, nac * sizeof(real), cudaMemcpyDeviceToHost),
                  err, "d2h_ac2")) {
    return false;
  }
  if (!check_cuda(cudaMemcpy(compda_out.data(), d_compda.ptr, compda_out.size() * sizeof(real),
                             cudaMemcpyDeviceToHost),
                  err, "d2h_compda")) {
    return false;
  }
  if (p.lsetup > 0) {
    if (!check_cuda(cudaMemcpy(setpda_out.data(), d_setpda.ptr, setpda_out.size() * sizeof(real),
                               cudaMemcpyDeviceToHost),
                    err, "d2h_setpda")) {
      return false;
    }
  }

  // Post-Pass-1 Surfbeat pipeline on GPU via surfbeat_cuda.cuh (SWAN 41.51 swanmain.ftn:787-797, 484)
  S2SurfbeatOut srfb_out{};
  if (p.lsrfb != 0 && p.srfb_ntf < 0) {
    const phys::srfb::IemConst& ic = p.iem_c;
    const std::vector<real> hsibc_vec(
        compda_out.data() + static_cast<size_t>(p.jhsibc) * mc,
        compda_out.data() + static_cast<size_t>(p.jhsibc + 1) * mc);
    const std::vector<real> dep2_vec(
        compda_out.data() + static_cast<size_t>(p.jdp2) * mc,
        compda_out.data() + static_cast<size_t>(p.jdp2 + 1) * mc);

    std::vector<real> hs_vec(static_cast<size_t>(mc), real(0.0f));
    const phys::srfb::cuda::MeanwavDeviceRun mr = phys::srfb::cuda::iem_meanwav_device(
        ic, c.kgrpnt, ac2_out, hsibc_vec, c.spcsig, hs_vec, srfb_out.freq, srfb_out.e0);
    if (!check_cuda(mr.err, err, "iem_meanwav_device")) return false;
    std::copy(hs_vec.begin(), hs_vec.end(), compda_out.data() + static_cast<size_t>(p.jhs) * mc);

    const int32_t nf = mr.nf;
    const int32_t nnf_cap = std::max(
        1, phys::smath::ceil_i((srfb_out.freq[static_cast<size_t>(nf - 1)] / ic.pi2) / ic.dfiem) + 2);
    std::vector<int32_t> iwt(static_cast<size_t>(p.mdc * nf), 0);
    std::vector<int32_t> itt(static_cast<size_t>(p.mdc * nf), 0);
    std::vector<int32_t> iss(static_cast<size_t>(nnf_cap), 0);
    std::vector<int32_t> iw_tmp(static_cast<size_t>(nnf_cap), 0);
    const phys::srfb::IemNcalcResult nr = phys::srfb::iem_ncalc_exec(
        ic, nf, srfb_out.freq.data(), srfb_out.e0.data(), iwt.data(), itt.data(), iss.data(), iw_tmp.data());
    uint32_t ev = mr.ev | nr.ev;
    if ((ev & phys::srfb::kSrfbEvTooMuchMissing) != 0u) {
      if (err) *err = "s2_solve_cuda: SwanIEMncalc failed closed (e_trs > 0.1)";
      return false;
    }

    const phys::srfb::cuda::SrfbeatDeviceRun sr = phys::srfb::cuda::iem_srfbeat_device(
        ic, nr.ntf, nr.nif, nr.nff, iwt, itt, iss, srfb_out.freq, srfb_out.e0, hs_vec,
        ac2_out, dep2_vec, c.spcdir, c.kgrpnt, c.spcsig, srfb_out.ebig_bound);
    if (!check_cuda(sr.err, err, "iem_srfbeat_device")) return false;
    ev |= sr.ev;

    const phys::srfb::cuda::InitigDeviceRun ir = phys::srfb::cuda::iem_initig_device(
        ic, nr.ntf, nf, c.spcsig[0], c.kgrpnt, srfb_out.freq, srfb_out.ebig_bound,
        srfb_out.ig_spcsig, srfb_out.ig_sigpow, srfb_out.ig_ac2, srfb_out.ig_ebig);
    if (!check_cuda(ir.err, err, "iem_initig_device")) return false;
    ev |= ir.ev;

    srfb_out.computed = true;
    srfb_out.ntf = nr.ntf;
    srfb_out.nf = nf;
    srfb_out.nif = nr.nif;
    srfb_out.nff = nr.nff;
    srfb_out.msc_ig = ir.hdr.msc_ig;
    srfb_out.frintf_ig = ir.hdr.frintf_ig;
    srfb_out.frinth_ig = ir.hdr.frinth_ig;
    srfb_out.ev = ev;
  }

  const auto t1 = std::chrono::steady_clock::now();
  state->ac2 = std::move(ac2_out);
  state->compda = std::move(compda_out);
  state->setpda = std::move(setpda_out);
  state->srfb = std::move(srfb_out);
  state->stats = S2SolveStats{};
  state->stats.iters_run = iters_run;
  state->stats.converged = converged;
  state->stats.final_accur = accur;
  state->stats.final_nwet = final_nwet;
  state->stats.final_iaccur = final_iaccur;
  state->stats.inocnv = final_nocnv;
  state->stats.setup_ev = setup_ev;
  state->stats.setup_csetup = setup_csetup;
  state->stats.setup_sor_iters = setup_sor_iters;
  state->stats.wall_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
  state->stats.iter_wall_ms = iter_wall_ms;
  state->stats.xnl_hoist_passes = xnl_hoist_passes;
  state->stats.xnl_hoist_points = static_cast<uint64_t>(h_hoist_cnt3[0]);
  state->stats.xnl_inlevel_points = xnl_inlevel_points;
  state->stats.xnl_generation = xnl_generation;
  state->stats.xnl_crown_events = xnl_crown_events;
  state->stats.xnl_plan_device_bytes = static_cast<uint64_t>(default_xnl_ctx.device_allocated_bytes());
  state->stats.xnl_shadow = h_shadow_stats;
  for (int32_t i = 0; i < kS2NumCounters; ++i) {
    state->stats.counters[i] = dev_counters[i] + h_counters[i];
  }
  if (log) *log = std::move(log_buf);
  return true;
}

}  // namespace

bool s2_solve_cuda(const S2Case& c, S2State* state, std::string* err, uint32_t perm_seed) {
  if (!state) {
    if (err) *err = "s2_solve_cuda: null state pointer";
    return false;
  }
  // Strict fail-closed admission BEFORE touching any byte of caller state or GPU memory (every call).
  if (!s2_admissible(c, err)) return false;
  return s2_solve_cuda_impl(c, s2_case_step_input(c), S2XnlRunOptions{}, state, nullptr, err, perm_seed);
}

bool s2_solve_cuda_xnl(const S2Case& c, const S2XnlRunOptions& xopt, S2State* state, std::string* err,
                       uint32_t perm_seed, S2IterLog* log) {
  if (!state) {
    if (err) *err = "s2_solve_cuda_xnl: null state pointer";
    return false;
  }
  if (!s2_admissible(c, err)) return false;
  return s2_solve_cuda_impl(c, s2_case_step_input(c), xopt, state, log, err, perm_seed);
}

bool s2_solve_prepared_cuda(const S2PreparedCase& pc, const S2StepInput& in, S2State* state, S2IterLog* log,
                            std::string* err) {
  if (!state) {
    if (err) *err = "s2_solve_prepared_cuda: null state pointer";
    return false;
  }
  if (pc.stage() != S2Stage::Solve) {
    if (err) *err = "s2_solve_prepared_cuda: generation was prepared for the SRFBEAT stage";
    return false;
  }
  if (!s2_step_admissible(pc, in, err)) return false;
  return s2_solve_cuda_impl(pc.c(), in, S2XnlRunOptions{}, state, log, err, 0u);
}

}  // namespace s2
}  // namespace swg
