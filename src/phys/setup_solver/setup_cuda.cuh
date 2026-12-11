// CUDA executor of SETUPP / SETUP2D (setup2d.h): point-parallel kernels for the radiation stress, the wave forces,
// JCTA and the matrix assembly; one single-CTA persistent kernel for the SOR (level-scheduled Gauss-Seidel with the
// serial read versions, design §4.1) and one for the SUPCOR shift, depth update and inundation (anti-diagonal wavefront).
//
// Cost per SETUPP call: 7 launches (2D) / 4 launches (1D), one 16-byte D2H of the result record; no allocation inside
// setupp_launch (SetupDev is allocated once by the caller), no host<->device transfer inside the SOR iterations.
// SOR sweep: (MXC-3) + 2*(MYC-3) + 1 interior levels + MXC-2 + MYC-2 + 4 edge/corner steps, one __syncthreads each.
#pragma once
#include <cuda_runtime.h>

#include <cstdint>
#include <vector>

#include "phys/setup_solver/setup2d.h"

namespace swg {
namespace phys {
namespace setup {
namespace cuda {

constexpr int kSorThreads = 512;
constexpr int kPointThreads = 128;

struct SetupDev {
  const int32_t* kgrpnt;
  const real* xcgrid;
  const real* ycgrid;
  const real* spcsig;
  const real* spcdir;
  const real* ac2;
  const real* depsav;
  real* dep2;
  real* setup2;
  real* setpda;      // MCGRD x 23
  real* setup_save;  // MCGRD (SOR restart copy)
  SetupResult* res;  // one record
};

__global__ void k_radstress(SetupConst c, SetupDev d) {
  const int32_t p = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
  if (p == 0) *d.res = SWG_SETUP_RESULT_INIT(0u, 1);  // first kernel of the call (CSETUP stays .TRUE. in 1D mode)
  if (p >= c.mxc * c.myc) return;
  const int32_t indx = d.kgrpnt[p];
  if (indx > 1 && d.dep2[indx - 1] > c.depmin)
    setupp_radstress_point(c, indx, d.ac2, d.dep2, d.spcsig, d.spcdir, d.setpda);
}

__global__ void k_1d_rows(SetupConst c, SetupDev d) {
  // Rows are independent; the only shared word is SETUP2(1) (land), which every writer sets to +0.
  const int32_t iy = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x) + 1;
  if (iy > c.myc) return;
  setupp_1d_row(c, iy, d.kgrpnt, d.dep2, d.setpda, d.setup2);
}

__global__ void k_force_jcta(SetupConst c, SetupDev d) {
  const int32_t p = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
  if (p >= c.mxc * c.myc) return;
  const int32_t ix = p % c.mxc + 1, iy = p / c.mxc + 1;
  setupp_force_point(c, ix, iy, d.kgrpnt, d.dep2, d.xcgrid, d.ycgrid, d.setpda);
  setup2d_jcta_point(c, ix, iy, d.kgrpnt, d.xcgrid, d.ycgrid, d.setpda + pda(c.mcgrd, 16, 1));
}

__global__ void k_assemble(SetupConst c, SetupDev d) {
  const int32_t p = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
  if (p >= c.mxc * c.myc) return;
  const int32_t m = c.mcgrd;
  setup2d_assemble_point(c, p % c.mxc + 1, p / c.mxc + 1, d.kgrpnt, d.dep2, d.setpda + pda(m, 1, 1),
                         d.setpda + pda(m, 2, 1), d.setpda + pda(m, 16, 1), d.setpda + pda(m, 6, 1),
                         d.setpda + pda(m, 15, 1));
}

// Land row (when the grid has a land point) and LSETUP = 2 Dirichlet rows (land boundary points rewrite the land row
// with the same identity values in the serial code: skipped here).
__global__ void k_rows(SetupConst c, SetupDev d, int32_t has_land) {
  const int32_t p = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
  const int32_t m = c.mcgrd;
  real* amat = d.setpda + pda(m, 6, 1);
  real* rhs = d.setpda + pda(m, 15, 1);
  if (p == 0 && has_land) setup2d_land_row(m, amat, rhs);
  if (c.lsetup != 2 || p >= c.mxc * c.myc) return;
  const int32_t ix = p % c.mxc + 1, iy = p / c.mxc + 1;
  if (!(ix == 1 || ix == c.mxc || iy == 1 || iy == c.myc)) return;
  if (kg(d.kgrpnt, c.mxc, ix, iy) <= 1) return;
  setup2d_dirichlet_point(c, ix, iy, d.kgrpnt, d.dep2, d.setup2, amat, rhs);
}

__device__ inline real block_max_res(real v, real* sh) {
  // NaN-ignoring maximum (RES.GT.RESM), order independent: identical words for identical maxima.
  const int t = static_cast<int>(threadIdx.x);
  sh[t] = v;
  __syncthreads();
  for (int s = static_cast<int>(blockDim.x) / 2; s > 0; s >>= 1) {
    if (t < s && sh[t + s] > sh[t]) sh[t] = sh[t + s];
    __syncthreads();
  }
  const real r = sh[0];
  __syncthreads();
  return r;
}
__device__ inline int block_or(int v, int* sh) {
  const int t = static_cast<int>(threadIdx.x);
  sh[t] = v;
  __syncthreads();
  for (int s = static_cast<int>(blockDim.x) / 2; s > 0; s >>= 1) {
    if (t < s) sh[t] = sh[t] | sh[t + s];
    __syncthreads();
  }
  const int r = sh[0];
  __syncthreads();
  return r;
}

// Every SETUP word finite (and, with land, the land row exact) -> the skipped land visits are provably no-ops.
__device__ inline bool sor_exact_state(const SetupConst& c, const SetupDev& d, int32_t has_land, int* shi) {
  int bad = 0;
  for (int32_t k = static_cast<int32_t>(threadIdx.x); k < c.mcgrd; k += static_cast<int32_t>(blockDim.x))
    if (!finite_f(d.setup2[k])) bad = 1;
  bad = block_or(bad, shi);
  if (bad) return false;
  if (!has_land) return true;
  return land_row_invariant(c.mcgrd, d.setpda + pda(c.mcgrd, 6, 1), d.setpda + pda(c.mcgrd, 15, 1), d.setup2);
}

// One level-scheduled SOR sweep (same reads as sor_sweep_serial); returns RESM (all threads).
__device__ real sor_sweep_levels(const SetupConst& c, const SetupDev& d, real xom, real* shr) {
  const int32_t mxc = c.mxc, myc = c.myc, m = c.mcgrd;
  const real* amat = d.setpda + pda(m, 6, 1);
  const real* rhs = d.setpda + pda(m, 15, 1);
  real* s = d.setup2;
  const int32_t t = static_cast<int32_t>(threadIdx.x), nt = static_cast<int32_t>(blockDim.x);
  real resm = real(0.0f);
  if (mxc >= 3 && myc >= 3) {
    for (int32_t lvl = wf_level_min(mxc, myc); lvl <= wf_level_max(mxc, myc); ++lvl) {
      const int32_t lo = wf_iy_lo(mxc, lvl), hi = wf_iy_hi(myc, lvl);
      for (int32_t iy = lo + t; iy <= hi; iy += nt) {
        const int32_t ix = lvl - 2 * iy;
        if (kg(d.kgrpnt, mxc, ix, iy) <= 1) continue;  // land visit: no-op under the exact-state precondition
        const real r = sor_visit(mxc, myc, m, ix, iy, d.kgrpnt, amat, rhs, xom, s);
        if (r > resm) resm = r;
      }
      __syncthreads();
    }
  }
  // bottom & top rows (independent unless MYC = 2), then left & right columns (independent unless MXC = 2)
  auto row = [&](int32_t iy) {
    for (int32_t ix = 2; ix <= mxc - 1; ++ix) {
      if (kg(d.kgrpnt, mxc, ix, iy) <= 1) continue;
      const real r = sor_visit(mxc, myc, m, ix, iy, d.kgrpnt, amat, rhs, xom, s);
      if (r > resm) resm = r;
    }
  };
  auto col = [&](int32_t ix) {
    for (int32_t iy = 2; iy <= myc - 1; ++iy) {
      if (kg(d.kgrpnt, mxc, ix, iy) <= 1) continue;
      const real r = sor_visit(mxc, myc, m, ix, iy, d.kgrpnt, amat, rhs, xom, s);
      if (r > resm) resm = r;
    }
  };
  auto pt = [&](int32_t ix, int32_t iy) {
    if (kg(d.kgrpnt, mxc, ix, iy) <= 1) return;
    const real r = sor_visit(mxc, myc, m, ix, iy, d.kgrpnt, amat, rhs, xom, s);
    if (r > resm) resm = r;
  };
  if (myc == 2) {
    if (t == 0) {
      row(1);
      row(myc);
    }
  } else {
    if (t == 0) row(1);
    if (t == 1) row(myc);
  }
  __syncthreads();
  if (mxc == 2) {
    if (t == 0) {
      col(1);
      col(mxc);
    }
  } else {
    if (t == 0) col(1);
    if (t == 1) col(mxc);
  }
  __syncthreads();
  if (t == 0) {
    pt(1, 1);
    pt(mxc, 1);
    pt(1, myc);
    pt(mxc, myc);
  }
  __syncthreads();
  return block_max_res(resm, shr);
}

__global__ void __launch_bounds__(kSorThreads, 1) k_sor(SetupConst c, SetupDev d, int32_t has_land) {
  __shared__ real shr[kSorThreads];
  __shared__ int shi[kSorThreads];
  const int32_t t = static_cast<int32_t>(threadIdx.x);
  for (int32_t k = t; k < c.mcgrd; k += static_cast<int32_t>(blockDim.x)) d.setup_save[k] = d.setup2[k];
  __syncthreads();
  uint32_t ev = 0u;
  SorCtl s = sor_begin(c);
  bool exact = sor_exact_state(c, d, has_land, shi);
  if (exact) {
    while (sor_head(s)) {
      const real resm = sor_sweep_levels(c, d, s.xom, shr);
      if (!sor_exact_state(c, d, has_land, shi)) {
        exact = false;
        break;
      }
      sor_tail(s, resm);
    }
  }
  if (!exact) {  // restart the whole SOR serially from the saved SETUP (exact by construction)
    for (int32_t k = t; k < c.mcgrd; k += static_cast<int32_t>(blockDim.x)) d.setup2[k] = d.setup_save[k];
    __syncthreads();
    ev |= kSetupEvSorSerialPath;
    s = sor_begin(c);
    if (t == 0) {
      const real* amat = d.setpda + pda(c.mcgrd, 6, 1);
      const real* rhs = d.setpda + pda(c.mcgrd, 15, 1);
      while (sor_head(s)) sor_tail(s, sor_sweep_serial(c, d.kgrpnt, amat, rhs, s.xom, d.setup2));
    }
    __syncthreads();
  }
  if (t == 0) {
    const bool zero = sor_finish(s, ev);
    d.res->ev |= ev;
    d.res->csetup = s.csetup;
    setup_record_sor(*d.res, s.it, s.iconv, s.iamout, s.resm0, s.resm, s.reps);
    if (zero) shi[0] = 1; else shi[0] = 0;
  }
  __syncthreads();
  if (shi[0])
    for (int32_t k = t; k < c.mcgrd; k += static_cast<int32_t>(blockDim.x)) d.setup2[k] = real(0.0f);
}

// DEPMAX/IDXMAX, SUPCOR shift, depth update, inundation (anti-diagonal wavefront IX + IY).
__global__ void __launch_bounds__(kSorThreads, 1) k_tail(SetupConst c, SetupDev d) {
  __shared__ real shd[kSorThreads];
  __shared__ int32_t sho[kSorThreads];
  __shared__ int32_t shx[kSorThreads];
  __shared__ int shi[kSorThreads];
  __shared__ real s_upcor;
  const int32_t t = static_cast<int32_t>(threadIdx.x), nt = static_cast<int32_t>(blockDim.x);
  const int32_t mxc = c.mxc, myc = c.myc;
  DepMax best{real(0.0f), -1, 0};
  for (int32_t p = t; p < mxc * myc; p += nt) {  // thread-private subsequence in loop order
    const int32_t indx = d.kgrpnt[p];
    if (indx > 1 && d.dep2[indx - 1] > c.depmin && d.depsav[indx - 1] > best.dep)
      best = DepMax{d.depsav[indx - 1], p, indx};
  }
  shd[t] = best.dep;
  sho[t] = best.order;
  shx[t] = best.indx;
  __syncthreads();
  for (int s = nt / 2; s > 0; s >>= 1) {
    if (t < s) {
      const DepMax a{shd[t], sho[t], shx[t]}, b{shd[t + s], sho[t + s], shx[t + s]};
      // the start state {0,-1,0} never beats a candidate (candidates have DEPSAV > 0)
      if (b.order >= 0 && (a.order < 0 || depmax_better(b, a))) {
        shd[t] = b.dep;
        sho[t] = b.order;
        shx[t] = b.indx;
      }
    }
    __syncthreads();
  }
  const int32_t idxmax = shx[0];
  uint32_t ev = 0u;
  if (c.lsetup == 1 && idxmax <= 0) ev |= kSetupEvNoRefPoint;
  if (c.lsetup == 1 && idxmax > 0) {
    if (t == 0) s_upcor = d.setup2[idxmax - 1] - c.psetup2;
    __syncthreads();
    const real cor = s_upcor;
    for (int32_t p = t; p < mxc * myc; p += nt) setupp_shift_point(c, d.kgrpnt[p], cor, d.dep2, d.setup2, ev);
    __syncthreads();
  }
  for (int32_t p = t; p < mxc * myc; p += nt) {
    const int32_t indx = d.kgrpnt[p];
    if (indx > 1) d.dep2[indx - 1] = d.depsav[indx - 1] + d.setup2[indx - 1];
  }
  __syncthreads();
  for (int32_t lvl = 2; lvl <= mxc + myc; ++lvl) {
    const int32_t lo = lvl - mxc > 1 ? lvl - mxc : 1;
    const int32_t hi = lvl - 1 < myc ? lvl - 1 : myc;
    for (int32_t iy = lo + t; iy <= hi; iy += nt)
      setupp_inundate_point(c, lvl - iy, iy, d.kgrpnt, d.depsav, d.setup2, d.dep2, ev);
    __syncthreads();
  }
  const int any = block_or(static_cast<int>(ev), shi);
  if (t == 0) {
    d.res->ev |= static_cast<uint32_t>(any);
    d.res->idxmax = idxmax;
  }
}

// Launch sequence of one SETUPP call on stream st (all pointers device-resident; k_radstress initialises *res).
inline cudaError_t setupp_launch(const SetupConst& c, const SetupDev& d, int32_t has_land, cudaStream_t st) {
  const int32_t np = c.mxc * c.myc;
  const unsigned gp = static_cast<unsigned>((np + kPointThreads - 1) / kPointThreads);
  cudaError_t e = cudaMemsetAsync(d.setpda, 0, sizeof(real) * static_cast<size_t>(c.mcgrd) * kMstpda, st);
  if (e != cudaSuccess) return e;
  k_radstress<<<gp, kPointThreads, 0, st>>>(c, d);
  if (c.oned) {
    k_1d_rows<<<static_cast<unsigned>((c.myc + kPointThreads - 1) / kPointThreads), kPointThreads, 0, st>>>(c, d);
  } else {
    if (c.mxc < 2 || c.myc < 2) {  // degenerate 2D grid: refused (the Fortran would index out of bounds)
      SetupResult r = SWG_SETUP_RESULT_INIT(kSetupEvDegenerate, 1);
      return cudaMemcpyAsync(d.res, &r, sizeof r, cudaMemcpyHostToDevice, st);
    }
    k_force_jcta<<<gp, kPointThreads, 0, st>>>(c, d);
    k_assemble<<<gp, kPointThreads, 0, st>>>(c, d);
    k_rows<<<gp, kPointThreads, 0, st>>>(c, d, has_land);
    k_sor<<<1, kSorThreads, 0, st>>>(c, d, has_land);
  }
  k_tail<<<1, kSorThreads, 0, st>>>(c, d);
  return cudaGetLastError();
}

// Test/host convenience wrapper: allocates, uploads, runs, downloads (not for the solver loop).
struct SetupDeviceRun {
  SetupResult res;
  int32_t levels;
  cudaError_t err;
};

inline SetupDeviceRun setupp_device(const SetupConst& c, const std::vector<int32_t>& kgr, const std::vector<real>& xcg,
                                    const std::vector<real>& ycg, const std::vector<real>& spcsig,
                                    const std::vector<real>& spcdir, const std::vector<real>& ac2,
                                    const std::vector<real>& depsav, std::vector<real>& dep2,
                                    std::vector<real>& setup2, std::vector<real>& setpda) {
  SetupDeviceRun out{SWG_SETUP_RESULT_INIT(0u, 0), 0, cudaSuccess};
  int32_t has_land = 0;
  for (int32_t v : kgr)
    if (v <= 1) has_land = 1;
  out.levels = (c.mxc >= 3 && c.myc >= 3) ? wf_level_max(c.mxc, c.myc) - wf_level_min(c.mxc, c.myc) + 1 : 0;
  void* p[12] = {};
  auto up = [&](int k, const void* h, size_t bytes) {
    if (out.err != cudaSuccess) return;
    out.err = cudaMalloc(&p[k], bytes > 0 ? bytes : 4);
    if (out.err == cudaSuccess && bytes > 0) out.err = cudaMemcpy(p[k], h, bytes, cudaMemcpyHostToDevice);
  };
  up(0, kgr.data(), kgr.size() * 4);
  up(1, xcg.data(), xcg.size() * 4);
  up(2, ycg.data(), ycg.size() * 4);
  up(3, spcsig.data(), spcsig.size() * 4);
  up(4, spcdir.data(), spcdir.size() * 4);
  up(5, ac2.data(), ac2.size() * 4);
  up(6, depsav.data(), depsav.size() * 4);
  up(7, dep2.data(), dep2.size() * 4);
  up(8, setup2.data(), setup2.size() * 4);
  up(9, setpda.data(), setpda.size() * 4);
  if (out.err == cudaSuccess) out.err = cudaMalloc(&p[10], static_cast<size_t>(c.mcgrd) * 4);
  if (out.err == cudaSuccess) out.err = cudaMalloc(&p[11], sizeof(SetupResult));
  if (out.err == cudaSuccess) {
    SetupDev d{static_cast<const int32_t*>(p[0]), static_cast<const real*>(p[1]), static_cast<const real*>(p[2]),
               static_cast<const real*>(p[3]), static_cast<const real*>(p[4]), static_cast<const real*>(p[5]),
               static_cast<const real*>(p[6]), static_cast<real*>(p[7]), static_cast<real*>(p[8]),
               static_cast<real*>(p[9]), static_cast<real*>(p[10]), static_cast<SetupResult*>(p[11])};
    out.err = setupp_launch(c, d, has_land, nullptr);
    if (out.err == cudaSuccess) out.err = cudaDeviceSynchronize();
    if (out.err == cudaSuccess) out.err = cudaMemcpy(&out.res, p[11], sizeof(SetupResult), cudaMemcpyDeviceToHost);
    if (out.err == cudaSuccess) out.err = cudaMemcpy(dep2.data(), p[7], dep2.size() * 4, cudaMemcpyDeviceToHost);
    if (out.err == cudaSuccess) out.err = cudaMemcpy(setup2.data(), p[8], setup2.size() * 4, cudaMemcpyDeviceToHost);
    if (out.err == cudaSuccess) out.err = cudaMemcpy(setpda.data(), p[9], setpda.size() * 4, cudaMemcpyDeviceToHost);
  }
  for (void* q : p)
    if (q) cudaFree(q);
  return out;
}

}  // namespace cuda
}  // namespace setup
}  // namespace phys
}  // namespace swg
