// CUDA executors for Surfbeat (SwanIEM: meanwav, ncalc, srfbeat, initig) and CHGBAS (surfbeat.h).
//
// Parallelism & race-freedom:
//   - CHGBAS:          one thread per independent spectrum (or 1 thread for single call).
//   - SwanIEMmeanwav:  point-parallel HS (land INDX=1 deduplicated -> 0 write races) + direction-parallel E0 via CHGBAS.
//   - SwanIEMncalc:    device execution of iem_ncalc_exec (0 host/device divergence).
//   - SwanIEMsrfbeat:  point-parallel cg/n; chunked pair batches -> pair-parallel west bc, (pair,ix,iy)-parallel forcing,
//                      (pair,iy)-parallel cross-shore evolution march, and ind-parallel disjoint-slice Ebig accumulation
//                      in exact serial (j,k) order (including jdl==MDC flat off+1 aliasing, zero atomics on Ebig).
//   - SwanIEMinitig:   (indx,id)-parallel refill (UNIF & LOG via CHGBAS) + race-free W/S/N boundary zeroing.
//
// Zero allocation inside device kernels; caller scratch/device buffers allocated once per call in the host wrapper.
#pragma once
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <vector>

#include "phys/setup_solver/surfbeat.h"

namespace swg {
namespace phys {
namespace srfb {
namespace cuda {

constexpr int kSrfbThreads = 128;

// ---------------------------------------------------------------------------------------------------------------
// CHGBAS device kernel & wrapper

__global__ void k_chgbas_one(const real* x1, const real* x2, real period, const real* y1, real* y2, int32_t n1,
                             int32_t n2, uint32_t* ev_out) {
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    *ev_out = chgbas_point(x1, x2, period, y1, y2, n1, n2);
  }
}

struct ChgbasDeviceRun {
  uint32_t ev = 0u;
  cudaError_t err = cudaSuccess;
};

inline ChgbasDeviceRun chgbas_device(const std::vector<real>& x1, const std::vector<real>& x2, real period,
                                     const std::vector<real>& y1, std::vector<real>& y2) {
  ChgbasDeviceRun out;
  const int32_t n1 = static_cast<int32_t>(x1.size());
  const int32_t n2 = static_cast<int32_t>(x2.size());
  y2.assign(static_cast<size_t>(n2), real(0.0f));
  real *dx1 = nullptr, *dx2 = nullptr, *dy1 = nullptr, *dy2 = nullptr;
  uint32_t* dev = nullptr;
  auto ck = [&](cudaError_t e) {
    if (e != cudaSuccess && out.err == cudaSuccess) out.err = e;
    return out.err == cudaSuccess;
  };
  if (ck(cudaMalloc(&dx1, x1.size() * sizeof(real))) && ck(cudaMalloc(&dx2, x2.size() * sizeof(real))) &&
      ck(cudaMalloc(&dy1, y1.size() * sizeof(real))) && ck(cudaMalloc(&dy2, y2.size() * sizeof(real))) &&
      ck(cudaMalloc(&dev, sizeof(uint32_t))) &&
      ck(cudaMemcpy(dx1, x1.data(), x1.size() * sizeof(real), cudaMemcpyHostToDevice)) &&
      ck(cudaMemcpy(dx2, x2.data(), x2.size() * sizeof(real), cudaMemcpyHostToDevice)) &&
      ck(cudaMemcpy(dy1, y1.data(), y1.size() * sizeof(real), cudaMemcpyHostToDevice))) {
    k_chgbas_one<<<1, 1>>>(dx1, dx2, period, dy1, dy2, n1, n2, dev);
    ck(cudaGetLastError());
    ck(cudaDeviceSynchronize());
    ck(cudaMemcpy(y2.data(), dy2, y2.size() * sizeof(real), cudaMemcpyDeviceToHost));
    ck(cudaMemcpy(&out.ev, dev, sizeof(uint32_t), cudaMemcpyDeviceToHost));
  }
  cudaFree(dx1);
  cudaFree(dx2);
  cudaFree(dy1);
  cudaFree(dy2);
  cudaFree(dev);
  return out;
}

// ---------------------------------------------------------------------------------------------------------------
// SwanIEMmeanwav device kernels & wrapper

__global__ void k_meanwav_meta(IemConst c, const int32_t* kgrpnt, const real* hsibc, const real* spcsig, int32_t nf,
                               int32_t* meta_out, real* freq_out) {
  if (blockIdx.x != 0 || threadIdx.x != 0) return;
  int32_t has_land = 0;
  int32_t last_off = 0;
  const int32_t npts = c.mxc * c.myc;
  for (int32_t p = 0; p < npts; ++p) {
    const int32_t ind = kgrpnt[p];
    if (ind == 1) has_land = 1;
    if (hsibc[ind - 1] > real(1.0e-25f)) last_off = ind;
  }
  meta_out[0] = has_land;
  meta_out[1] = last_off;
  iem_meanwav_fill_freq(c, spcsig[0], nf, freq_out);
}

__global__ void k_meanwav_hs(IemConst c, const int32_t* kgrpnt, const real* ac2, const real* spcsig,
                             const int32_t* meta, real* hs_out) {
  const int32_t p = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
  if (p == 0 && meta[0] != 0) {
    hs_out[0] = iem_meanwav_hs_point(c.mdc, c.msc, c.frintf, c.ddir, spcsig, ac2);
  }
  if (p >= c.mxc * c.myc) return;
  const int32_t indx = kgrpnt[p];
  if (indx > 1) {
    const real* ac2_pt = ac2 + static_cast<size_t>(indx - 1) * static_cast<size_t>(c.mdc * c.msc);
    hs_out[indx - 1] = iem_meanwav_hs_point(c.mdc, c.msc, c.frintf, c.ddir, spcsig, ac2_pt);
  }
}

__global__ void k_meanwav_e0(IemConst c, int32_t nf, const real* spcsig, const real* freq, const real* ac2,
                             const int32_t* meta, real* spec1_all, real* spec2_all, real* e0_out, uint32_t* ev_out) {
  const int32_t id = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
  if (id >= c.mdc) return;
  const int32_t last_off = meta[1];
  if (last_off <= 0) {
    for (int32_t is = 0; is < nf; ++is) e0_out[id + c.mdc * is] = real(0.0f);
    return;
  }
  const real* ac2_off = ac2 + static_cast<size_t>(last_off - 1) * static_cast<size_t>(c.mdc * c.msc);
  real* spec1 = spec1_all + static_cast<size_t>(id) * static_cast<size_t>(c.msc);
  real* spec2 = spec2_all + static_cast<size_t>(id) * static_cast<size_t>(nf);
  const uint32_t ev = iem_meanwav_dir_e0(c, id, nf, spcsig, freq, ac2_off, spec1, spec2, e0_out);
  if (ev != 0u) atomicOr(ev_out, ev);
}

struct MeanwavDeviceRun {
  int32_t nf = 0;
  uint32_t ev = 0u;
  cudaError_t err = cudaSuccess;
};

inline MeanwavDeviceRun iem_meanwav_device(const IemConst& c, const std::vector<int32_t>& kgrpnt,
                                           const std::vector<real>& ac2, const std::vector<real>& hsibc,
                                           const std::vector<real>& spcsig, std::vector<real>& hs_out,
                                           std::vector<real>& freq_out, std::vector<real>& e0_out) {
  MeanwavDeviceRun out;
  out.nf = iem_meanwav_nf(c, spcsig.data());
  hs_out.assign(static_cast<size_t>(c.mcgrd), real(0.0f));
  freq_out.assign(static_cast<size_t>(out.nf), real(0.0f));
  e0_out.assign(static_cast<size_t>(c.mdc * out.nf), real(0.0f));

  int32_t *dkgr = nullptr, *dmeta = nullptr;
  real *dac2 = nullptr, *dhsibc = nullptr, *dspcsig = nullptr, *dhs = nullptr, *dfreq = nullptr, *de0 = nullptr;
  real *dspec1 = nullptr, *dspec2 = nullptr;
  uint32_t* dev = nullptr;
  auto ck = [&](cudaError_t e) {
    if (e != cudaSuccess && out.err == cudaSuccess) out.err = e;
    return out.err == cudaSuccess;
  };
  if (ck(cudaMalloc(&dkgr, kgrpnt.size() * sizeof(int32_t))) && ck(cudaMalloc(&dmeta, 2 * sizeof(int32_t))) &&
      ck(cudaMalloc(&dac2, ac2.size() * sizeof(real))) && ck(cudaMalloc(&dhsibc, hsibc.size() * sizeof(real))) &&
      ck(cudaMalloc(&dspcsig, spcsig.size() * sizeof(real))) && ck(cudaMalloc(&dhs, hs_out.size() * sizeof(real))) &&
      ck(cudaMalloc(&dfreq, freq_out.size() * sizeof(real))) && ck(cudaMalloc(&de0, e0_out.size() * sizeof(real))) &&
      ck(cudaMalloc(&dspec1, static_cast<size_t>(c.mdc * c.msc) * sizeof(real))) &&
      ck(cudaMalloc(&dspec2, static_cast<size_t>(c.mdc * out.nf) * sizeof(real))) &&
      ck(cudaMalloc(&dev, sizeof(uint32_t))) &&
      ck(cudaMemcpy(dkgr, kgrpnt.data(), kgrpnt.size() * sizeof(int32_t), cudaMemcpyHostToDevice)) &&
      ck(cudaMemcpy(dac2, ac2.data(), ac2.size() * sizeof(real), cudaMemcpyHostToDevice)) &&
      ck(cudaMemcpy(dhsibc, hsibc.data(), hsibc.size() * sizeof(real), cudaMemcpyHostToDevice)) &&
      ck(cudaMemcpy(dspcsig, spcsig.data(), spcsig.size() * sizeof(real), cudaMemcpyHostToDevice)) &&
      ck(cudaMemset(dhs, 0, hs_out.size() * sizeof(real))) && ck(cudaMemset(dev, 0, sizeof(uint32_t)))) {
    const int npts = c.mxc * c.myc;
    k_meanwav_meta<<<1, 1>>>(c, dkgr, dhsibc, dspcsig, out.nf, dmeta, dfreq);
    k_meanwav_hs<<<(npts + kSrfbThreads - 1) / kSrfbThreads, kSrfbThreads>>>(c, dkgr, dac2, dspcsig, dmeta, dhs);
    k_meanwav_e0<<<(c.mdc + kSrfbThreads - 1) / kSrfbThreads, kSrfbThreads>>>(c, out.nf, dspcsig, dfreq, dac2, dmeta,
                                                                              dspec1, dspec2, de0, dev);
    ck(cudaGetLastError());
    ck(cudaDeviceSynchronize());
    ck(cudaMemcpy(hs_out.data(), dhs, hs_out.size() * sizeof(real), cudaMemcpyDeviceToHost));
    ck(cudaMemcpy(freq_out.data(), dfreq, freq_out.size() * sizeof(real), cudaMemcpyDeviceToHost));
    ck(cudaMemcpy(e0_out.data(), de0, e0_out.size() * sizeof(real), cudaMemcpyDeviceToHost));
    ck(cudaMemcpy(&out.ev, dev, sizeof(uint32_t), cudaMemcpyDeviceToHost));
  }
  cudaFree(dkgr);
  cudaFree(dmeta);
  cudaFree(dac2);
  cudaFree(dhsibc);
  cudaFree(dspcsig);
  cudaFree(dhs);
  cudaFree(dfreq);
  cudaFree(de0);
  cudaFree(dspec1);
  cudaFree(dspec2);
  cudaFree(dev);
  return out;
}

// ---------------------------------------------------------------------------------------------------------------
// SwanIEMncalc device kernel & wrapper

__global__ void k_ncalc_exec(IemConst c, int32_t nf, const real* freq, const real* e0, int32_t* iwt_out,
                             int32_t* itt_out, int32_t* iss_out, int32_t* iw_tmp, IemNcalcResult* res_out) {
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    *res_out = iem_ncalc_exec(c, nf, freq, e0, iwt_out, itt_out, iss_out, iw_tmp);
  }
}

struct NcalcDeviceRun {
  IemNcalcResult res;
  cudaError_t err = cudaSuccess;
};

inline NcalcDeviceRun iem_ncalc_device(const IemConst& c, int32_t nf, const std::vector<real>& freq,
                                       const std::vector<real>& e0, std::vector<int32_t>& iwt_out,
                                       std::vector<int32_t>& itt_out, std::vector<int32_t>& iss_out) {
  NcalcDeviceRun out;
  const int32_t max_nif = c.mdc * nf;
  const int32_t nnf_cap = std::max(1, smath::ceil_i((freq[static_cast<size_t>(nf - 1)] / c.pi2) / c.dfiem));
  real *dfreq = nullptr, *de0 = nullptr;
  int32_t *diwt = nullptr, *ditt = nullptr, *diss = nullptr, *diw = nullptr;
  IemNcalcResult* dres = nullptr;
  auto ck = [&](cudaError_t e) {
    if (e != cudaSuccess && out.err == cudaSuccess) out.err = e;
    return out.err == cudaSuccess;
  };
  if (ck(cudaMalloc(&dfreq, freq.size() * sizeof(real))) && ck(cudaMalloc(&de0, e0.size() * sizeof(real))) &&
      ck(cudaMalloc(&diwt, static_cast<size_t>(max_nif) * sizeof(int32_t))) &&
      ck(cudaMalloc(&ditt, static_cast<size_t>(max_nif) * sizeof(int32_t))) &&
      ck(cudaMalloc(&diss, static_cast<size_t>(nnf_cap) * sizeof(int32_t))) &&
      ck(cudaMalloc(&diw, static_cast<size_t>(nnf_cap) * sizeof(int32_t))) &&
      ck(cudaMalloc(&dres, sizeof(IemNcalcResult))) &&
      ck(cudaMemcpy(dfreq, freq.data(), freq.size() * sizeof(real), cudaMemcpyHostToDevice)) &&
      ck(cudaMemcpy(de0, e0.data(), e0.size() * sizeof(real), cudaMemcpyHostToDevice))) {
    k_ncalc_exec<<<1, 1>>>(c, nf, dfreq, de0, diwt, ditt, diss, diw, dres);
    ck(cudaGetLastError());
    ck(cudaDeviceSynchronize());
    ck(cudaMemcpy(&out.res, dres, sizeof(IemNcalcResult), cudaMemcpyDeviceToHost));
    if (out.err == cudaSuccess) {
      iwt_out.assign(static_cast<size_t>(out.res.nif), 0);
      itt_out.assign(static_cast<size_t>(out.res.nif), 0);
      iss_out.assign(static_cast<size_t>(out.res.nff), 0);
      if (out.res.nif > 0) {
        ck(cudaMemcpy(iwt_out.data(), diwt, static_cast<size_t>(out.res.nif) * sizeof(int32_t),
                      cudaMemcpyDeviceToHost));
        ck(cudaMemcpy(itt_out.data(), ditt, static_cast<size_t>(out.res.nif) * sizeof(int32_t),
                      cudaMemcpyDeviceToHost));
      }
      if (out.res.nff > 0) {
        ck(cudaMemcpy(iss_out.data(), diss, static_cast<size_t>(out.res.nff) * sizeof(int32_t),
                      cudaMemcpyDeviceToHost));
      }
    }
  }
  cudaFree(dfreq);
  cudaFree(de0);
  cudaFree(diwt);
  cudaFree(ditt);
  cudaFree(diss);
  cudaFree(diw);
  cudaFree(dres);
  return out;
}

// ---------------------------------------------------------------------------------------------------------------
// SwanIEMsrfbeat device kernels & wrapper

__global__ void k_srfb_cg_n(IemConst c, const real* ac2, const real* dep2, const real* spcsig, real* cg, real* n) {
  const int32_t ind = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x) + 1;
  if (ind == 1) {
    cg[0] = real(0.0f);
    n[0] = real(0.0f);
    return;
  }
  if (ind > c.mcgrd) return;
  const real* ac2_pt = ac2 + static_cast<size_t>(ind - 1) * static_cast<size_t>(c.mdc * c.msc);
  iem_srfbeat_cg_n_point(c, dep2[ind - 1], spcsig, ac2_pt, cg[ind - 1], n[ind - 1]);
}

__global__ void k_srfb_ind_map(IemConst c, const int32_t* kgrpnt, int32_t* ind_to_pt) {
  if (blockIdx.x != 0 || threadIdx.x != 0) return;
  for (int32_t i = 0; i < c.mcgrd; ++i) ind_to_pt[i] = -1;
  const int32_t npts = c.mxc * c.myc;
  for (int32_t pt = 0; pt < npts; ++pt) {
    const int32_t ind = kgrpnt[pt];
    if (ind > 1) ind_to_pt[ind - 1] = pt;
  }
}

// For each pair q in chunk: compute west ci1/ci2 per row iy and final kbly (exact iy=1..MYC carry-over).
__global__ void k_srfb_west(IemConst c, int32_t nchunk, const IemPair* pairs, const real* freq, const real* spcdir,
                            const int32_t* kgrpnt, const real* dep2, real* ci1_out, real* ci2_out, real* kbly_out) {
  const int32_t q = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
  if (q >= nchunk) return;
  const IemPair pr = pairs[q];
  const real w1 = freq[pr.is1 - 1];
  const real w2 = freq[pr.is2 - 1];
  const real* sinth_arr = spcdir + 2 * c.mdc;
  const real sinth1 = sinth_arr[pr.id1 - 1];
  const real sinth2 = sinth_arr[pr.id2 - 1];
  real ci1 = real(1.0f), ci2 = real(1.0f), kbly = real(0.0f);
  for (int32_t iy = 0; iy < c.myc; ++iy) {
    const int32_t indf = kgrpnt[iy * c.mxc];
    const real deploc = dep2[indf - 1];
    if (indf > 1 && deploc > c.depmin) {
      const real k1 = kscip1_point(w1, deploc, c.grav).k;
      const real k2 = kscip1_point(w2, deploc, c.grav).k;
      ci1 = w1 / k1;
      ci2 = w2 / k2;
      const real th1 = smath::asinf_cr((ci1 * sinth1) / ci1);
      const real th2 = smath::asinf_cr((ci2 * sinth2) / ci2);
      const real st1 = math::strict::sinf(th1);
      const real ct1 = obst_detail::cos_r(th1);
      const real st2 = math::strict::sinf(th2);
      const real ct2 = obst_detail::cos_r(th2);
      const real dth = (th2 - th1) + c.pi;
      const real tb = smath::atanf_cr((k1 * st1 - k2 * st2) / (k1 * ct1 - k2 * ct2));
      const real stb = math::strict::sinf(tb);
      const real kl = sqrt_r((k1 * k1 + k2 * k2) + (((real(2.0f) * k1) * k2) * obst_detail::cos_r(dth)));
      kbly = kl * stb;
    }
    ci1_out[q * c.myc + iy] = ci1;
    ci2_out[q * c.myc + iy] = ci2;
  }
  kbly_out[q] = kbly;
}

// Split forcing stage A (k1, k2, theta1, theta2) + stage B (thetam, thetab, F1..F3) to guarantee 0 spills on sm_61/120.
__global__ void k_srfb_force_angles(IemConst c, int32_t nchunk, const IemPair* pairs, const real* freq,
                                    const real* spcdir, const int32_t* kgrpnt, const real* dep2, const real* ci1_arr,
                                    const real* ci2_arr, real* k1_out, real* k2_out, real* th1_out, real* th2_out) {
  const int32_t npts = c.mxc * c.myc;
  const int32_t tid = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
  if (tid >= nchunk * npts) return;
  const int32_t q = tid / npts;
  const int32_t pt = tid - q * npts;
  const int32_t iy = pt / c.mxc;
  const int32_t ind = kgrpnt[pt];
  const real deploc = dep2[ind - 1];
  if (ind <= 1 || deploc <= c.depmin) return;
  const IemPair pr = pairs[q];
  const real w1 = freq[pr.is1 - 1];
  const real w2 = freq[pr.is2 - 1];
  const real k1 = kscip1_point(w1, deploc, c.grav).k;
  const real k2 = kscip1_point(w2, deploc, c.grav).k;
  const real c1 = w1 / k1;
  const real c2 = w2 / k2;
  const real* sinth_arr = spcdir + 2 * c.mdc;
  const real ci1 = ci1_arr[q * c.myc + iy];
  const real ci2 = ci2_arr[q * c.myc + iy];
  k1_out[tid] = k1;
  k2_out[tid] = k2;
  th1_out[tid] = smath::asinf_cr((c1 * sinth_arr[pr.id1 - 1]) / ci1);
  th2_out[tid] = smath::asinf_cr((c2 * sinth_arr[pr.id2 - 1]) / ci2);
}

__global__ void k_srfb_force_stress(IemConst c, int32_t nchunk, const IemPair* pairs, const real* e0,
                                    const int32_t* kgrpnt, const real* dep2, const real* hs, const real* cg,
                                    const real* n_arr, const real* k1_in, const real* k2_in, const real* th1_in,
                                    const real* th2_in, real* thetab_out, real* costb_out, real* sintb_out,
                                    real* cgx_out, real* kblx_out, real* f1_out, real* f2_out, real* f3_out) {
  const int32_t npts = c.mxc * c.myc;
  const int32_t tid = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
  if (tid >= nchunk * npts) return;
  const int32_t q = tid / npts;
  const int32_t pt = tid - q * npts;
  const int32_t iy = pt / c.mxc;
  const int32_t ind = kgrpnt[pt];
  const real deploc = dep2[ind - 1];
  if (ind <= 1 || deploc <= c.depmin) {
    thetab_out[tid] = real(0.0f);
    costb_out[tid] = real(1.0f);
    sintb_out[tid] = real(0.0f);
    cgx_out[tid] = real(0.0f);
    kblx_out[tid] = real(0.0f);
    f1_out[tid] = real(0.0f);
    f2_out[tid] = real(0.0f);
    f3_out[tid] = real(0.0f);
    return;
  }
  const IemPair pr = pairs[q];
  const real k1 = k1_in[tid];
  const real k2 = k2_in[tid];
  const real theta1 = th1_in[tid];
  const real theta2 = th2_in[tid];
  const real st1 = math::strict::sinf(theta1);
  const real ct1 = obst_detail::cos_r(theta1);
  const real st2 = math::strict::sinf(theta2);
  const real ct2 = obst_detail::cos_r(theta2);
  const real dtheta = (theta2 - theta1) + c.pi;
  const real thetam = smath::atanf_cr((k1 * st1 + k2 * st2) / (k1 * ct1 + k2 * ct2));
  const real costm = obst_detail::cos_r(thetam);
  const real sintm = math::strict::sinf(thetam);
  const real tb = smath::atanf_cr((k1 * st1 - k2 * st2) / (k1 * ct1 - k2 * ct2));
  const real ctb = obst_detail::cos_r(tb);
  const real stb = math::strict::sinf(tb);
  thetab_out[tid] = tb;
  costb_out[tid] = ctb;
  sintb_out[tid] = stb;
  cgx_out[tid] = cg[ind - 1] * costm;
  const real kl = sqrt_r((k1 * k1 + k2 * k2) + (((real(2.0f) * k1) * k2) * obst_detail::cos_r(dtheta)));
  kblx_out[tid] = kl * ctb;

  const int32_t indf = kgrpnt[iy * c.mxc];
  const real hs_west = hs[indf - 1];
  const real hs_loc = hs[ind - 1];
  const real e1 = real(2.0f) * sqrt_r(e0[(pr.id1 - 1) + c.mdc * (pr.is1 - 1)] * e0[(pr.id2 - 1) + c.mdc * (pr.is2 - 1)]);
  real ev = ((e1 * hs_loc) * hs_loc) / (hs_west * hs_west);
  const real hmax = c.gamma * deploc;
  const real hr = hmax / hs_loc;
  const real qb = math::strict::expf(-(hr * hr));
  const real one_m_qb = real(1.0f) - qb;
  ev = ev * (one_m_qb > real(0.01f) ? one_m_qb : real(0.01f));
  const real n_loc = n_arr[ind - 1];
  f1_out[tid] = ((n_loc * (costm * costm + real(1.0f)) - real(0.5f)) * ev) / c.rho;
  f2_out[tid] = (((n_loc * sintm) * costm) * ev) / c.rho;
  f3_out[tid] = ((n_loc * (sintm * sintm + real(1.0f)) - real(0.5f)) * ev) / c.rho;
}

__global__ void k_srfb_evolve(IemConst c, int32_t nchunk, const IemPair* pairs, const real* freq, const int32_t* kgrpnt,
                              const real* dep2, const real* cg, const real* kbly_arr, const real* thetab_all,
                              const real* costb_all, const real* sintb_all, const real* cgx_all, const real* kblx_all,
                              const real* f1_all, const real* f2_all, const real* f3_all, int32_t* jdl_all,
                              real* w0_all, real* w1_all) {
  const int32_t tid = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
  if (tid >= nchunk * c.myc) return;
  const int32_t q = tid / c.myc;
  const int32_t iy = tid - q * c.myc;
  const IemPair pr = pairs[q];
  const real w_l = smath::fabs_f(freq[pr.is1 - 1] - freq[pr.is2 - 1]);
  const int32_t base = q * (c.mxc * c.myc) + iy * c.mxc;
  iem_srfbeat_evolve_row(c, w_l, kbly_arr[q], kgrpnt + iy * c.mxc, dep2, cg, thetab_all + base, costb_all + base,
                         sintb_all + base, cgx_all + base, kblx_all + base, f1_all + base, f2_all + base,
                         f3_all + base, jdl_all + base, w0_all + base, w1_all + base);
}

// Disjoint-slice accumulation: thread ind (2..mcgrd) owns ebig[(ind-1)*ntf*mdc .. ind*ntf*mdc - 1] exclusively.
__global__ void k_srfb_accum(IemConst c, int32_t ntf, int32_t nchunk, const IemPair* pairs, const int32_t* ind_to_pt,
                             const int32_t* jdl_all, const real* w0_all, const real* w1_all, real* ebig,
                             uint32_t* ev_out) {
  const int32_t ind = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x) + 2;
  if (ind > c.mcgrd) return;
  const int32_t npts = c.mxc * c.myc;
  const int32_t my_pt = ind_to_pt[ind - 1];
  const int32_t prev_pt = (ind > 2) ? ind_to_pt[ind - 2] : -1;
  const size_t slice_base = static_cast<size_t>(ind - 1) * static_cast<size_t>(ntf) * static_cast<size_t>(c.mdc);
  uint32_t ev_loc = 0u;

  for (int32_t q = 0; q < nchunk; ++q) {
    const int32_t jfl = pairs[q].jfl;
    if (jfl < 1 || jfl > ntf) {
      ev_loc |= kSrfbEvJflOutOfRange;
      continue;
    }
    const int32_t qoff = q * npts;
    const bool has_spill = (prev_pt >= 0 && jfl == ntf && jdl_all[qoff + prev_pt] == c.mdc);
    if (has_spill && (my_pt < 0 || prev_pt < my_pt)) {
      ebig[slice_base] = ebig[slice_base] + w1_all[qoff + prev_pt];
    }
    if (my_pt >= 0) {
      const int32_t jdl = jdl_all[qoff + my_pt];
      if (jdl > 0) {
        const size_t off =
            slice_base + static_cast<size_t>(jfl - 1) * static_cast<size_t>(c.mdc) + static_cast<size_t>(jdl - 1);
        ebig[off] = ebig[off] + w0_all[qoff + my_pt];
        if (jdl == c.mdc) ev_loc |= kSrfbEvJdlMdcAlias;
        if (!(jdl == c.mdc && jfl == ntf)) {
          ebig[off + 1u] = ebig[off + 1u] + w1_all[qoff + my_pt];
        } else if (ind == c.mcgrd) {
          ev_loc |= kSrfbEvJdlOobGuard;
        }
      }
    }
    if (has_spill && my_pt >= 0 && prev_pt > my_pt) {
      ebig[slice_base] = ebig[slice_base] + w1_all[qoff + prev_pt];
    }
  }
  if (ev_loc != 0u) atomicOr(ev_out, ev_loc);
}

struct SrfbeatDeviceRun {
  int32_t npairs = 0;
  uint32_t ev = 0u;
  cudaError_t err = cudaSuccess;
};

inline SrfbeatDeviceRun iem_srfbeat_device(const IemConst& c, int32_t ntf, int32_t nif, int32_t nff,
                                           const std::vector<int32_t>& iwt, const std::vector<int32_t>& itt,
                                           const std::vector<int32_t>& iss, const std::vector<real>& freq,
                                           const std::vector<real>& e0, const std::vector<real>& hs,
                                           const std::vector<real>& ac2, const std::vector<real>& dep2,
                                           const std::vector<real>& spcdir, const std::vector<int32_t>& kgrpnt,
                                           const std::vector<real>& spcsig, std::vector<real>& ebig_out) {
  SrfbeatDeviceRun out;
  const size_t total_ebig =
      static_cast<size_t>(c.mdc) * static_cast<size_t>(ntf) * static_cast<size_t>(c.mcgrd);
  ebig_out.assign(total_ebig, real(0.0f));
  const int32_t npairs = iem_srfbeat_enum_pairs(c, ntf, nif, nff, iwt.data(), itt.data(), iss.data(), freq.data(),
                                                nullptr, 0);
  out.npairs = npairs;
  if (npairs <= 0) return out;
  std::vector<IemPair> pairs(static_cast<size_t>(npairs));
  iem_srfbeat_enum_pairs(c, ntf, nif, nff, iwt.data(), itt.data(), iss.data(), freq.data(), pairs.data(), npairs);

  const int32_t npts = c.mxc * c.myc;
  // Cap workspace per chunk <= ~8 MiB regardless of grid dimensions
  const int32_t max_chunk = std::max(1, std::min(npairs, 256));
  const int32_t chunk_cap = std::max(1, std::min(max_chunk, (8 * 1024 * 1024) / std::max(1, npts * 64)));
  const size_t chunk_pts = static_cast<size_t>(chunk_cap) * static_cast<size_t>(npts);

  int32_t *dkgr = nullptr, *dmap = nullptr, *djdl = nullptr;
  real *dfreq = nullptr, *de0 = nullptr, *dhs = nullptr, *dac2 = nullptr, *ddep2 = nullptr, *dspcdir = nullptr,
       *dspcsig = nullptr, *dcg = nullptr, *dn = nullptr, *debig = nullptr;
  real *dci1 = nullptr, *dci2 = nullptr, *dkbly = nullptr;
  real *dk1 = nullptr, *dk2 = nullptr, *dth1 = nullptr, *dth2 = nullptr;
  real *dthetab = nullptr, *dcostb = nullptr, *dsintb = nullptr, *dcgx = nullptr, *dkblx = nullptr;
  real *df1 = nullptr, *df2 = nullptr, *df3 = nullptr, *dw0 = nullptr, *dw1 = nullptr;
  IemPair* dpairs = nullptr;
  uint32_t* dev = nullptr;
  auto ck = [&](cudaError_t e) {
    if (e != cudaSuccess && out.err == cudaSuccess) out.err = e;
    return out.err == cudaSuccess;
  };

  if (ck(cudaMalloc(&dkgr, kgrpnt.size() * sizeof(int32_t))) &&
      ck(cudaMalloc(&dmap, static_cast<size_t>(c.mcgrd) * sizeof(int32_t))) &&
      ck(cudaMalloc(&dfreq, freq.size() * sizeof(real))) && ck(cudaMalloc(&de0, e0.size() * sizeof(real))) &&
      ck(cudaMalloc(&dhs, hs.size() * sizeof(real))) && ck(cudaMalloc(&dac2, ac2.size() * sizeof(real))) &&
      ck(cudaMalloc(&ddep2, dep2.size() * sizeof(real))) && ck(cudaMalloc(&dspcdir, spcdir.size() * sizeof(real))) &&
      ck(cudaMalloc(&dspcsig, spcsig.size() * sizeof(real))) &&
      ck(cudaMalloc(&dcg, static_cast<size_t>(c.mcgrd) * sizeof(real))) &&
      ck(cudaMalloc(&dn, static_cast<size_t>(c.mcgrd) * sizeof(real))) &&
      ck(cudaMalloc(&debig, total_ebig * sizeof(real))) &&
      ck(cudaMalloc(&dpairs, static_cast<size_t>(chunk_cap) * sizeof(IemPair))) &&
      ck(cudaMalloc(&dci1, static_cast<size_t>(chunk_cap * c.myc) * sizeof(real))) &&
      ck(cudaMalloc(&dci2, static_cast<size_t>(chunk_cap * c.myc) * sizeof(real))) &&
      ck(cudaMalloc(&dkbly, static_cast<size_t>(chunk_cap) * sizeof(real))) &&
      ck(cudaMalloc(&dk1, chunk_pts * sizeof(real))) && ck(cudaMalloc(&dk2, chunk_pts * sizeof(real))) &&
      ck(cudaMalloc(&dth1, chunk_pts * sizeof(real))) && ck(cudaMalloc(&dth2, chunk_pts * sizeof(real))) &&
      ck(cudaMalloc(&dthetab, chunk_pts * sizeof(real))) && ck(cudaMalloc(&dcostb, chunk_pts * sizeof(real))) &&
      ck(cudaMalloc(&dsintb, chunk_pts * sizeof(real))) && ck(cudaMalloc(&dcgx, chunk_pts * sizeof(real))) &&
      ck(cudaMalloc(&dkblx, chunk_pts * sizeof(real))) && ck(cudaMalloc(&df1, chunk_pts * sizeof(real))) &&
      ck(cudaMalloc(&df2, chunk_pts * sizeof(real))) && ck(cudaMalloc(&df3, chunk_pts * sizeof(real))) &&
      ck(cudaMalloc(&djdl, chunk_pts * sizeof(int32_t))) && ck(cudaMalloc(&dw0, chunk_pts * sizeof(real))) &&
      ck(cudaMalloc(&dw1, chunk_pts * sizeof(real))) && ck(cudaMalloc(&dev, sizeof(uint32_t))) &&
      ck(cudaMemcpy(dkgr, kgrpnt.data(), kgrpnt.size() * sizeof(int32_t), cudaMemcpyHostToDevice)) &&
      ck(cudaMemcpy(dfreq, freq.data(), freq.size() * sizeof(real), cudaMemcpyHostToDevice)) &&
      ck(cudaMemcpy(de0, e0.data(), e0.size() * sizeof(real), cudaMemcpyHostToDevice)) &&
      ck(cudaMemcpy(dhs, hs.data(), hs.size() * sizeof(real), cudaMemcpyHostToDevice)) &&
      ck(cudaMemcpy(dac2, ac2.data(), ac2.size() * sizeof(real), cudaMemcpyHostToDevice)) &&
      ck(cudaMemcpy(ddep2, dep2.data(), dep2.size() * sizeof(real), cudaMemcpyHostToDevice)) &&
      ck(cudaMemcpy(dspcdir, spcdir.data(), spcdir.size() * sizeof(real), cudaMemcpyHostToDevice)) &&
      ck(cudaMemcpy(dspcsig, spcsig.data(), spcsig.size() * sizeof(real), cudaMemcpyHostToDevice)) &&
      ck(cudaMemset(debig, 0, total_ebig * sizeof(real))) && ck(cudaMemset(dev, 0, sizeof(uint32_t)))) {
    k_srfb_cg_n<<<(c.mcgrd + kSrfbThreads - 1) / kSrfbThreads, kSrfbThreads>>>(c, dac2, ddep2, dspcsig, dcg, dn);
    k_srfb_ind_map<<<1, 1>>>(c, dkgr, dmap);
    for (int32_t p0 = 0; p0 < npairs && out.err == cudaSuccess; p0 += chunk_cap) {
      const int32_t nc = std::min(chunk_cap, npairs - p0);
      ck(cudaMemcpy(dpairs, pairs.data() + p0, static_cast<size_t>(nc) * sizeof(IemPair), cudaMemcpyHostToDevice));
      k_srfb_west<<<(nc + kSrfbThreads - 1) / kSrfbThreads, kSrfbThreads>>>(c, nc, dpairs, dfreq, dspcdir, dkgr, ddep2,
                                                                            dci1, dci2, dkbly);
      const int32_t ntot = nc * npts;
      k_srfb_force_angles<<<(ntot + kSrfbThreads - 1) / kSrfbThreads, kSrfbThreads>>>(
          c, nc, dpairs, dfreq, dspcdir, dkgr, ddep2, dci1, dci2, dk1, dk2, dth1, dth2);
      k_srfb_force_stress<<<(ntot + kSrfbThreads - 1) / kSrfbThreads, kSrfbThreads>>>(
          c, nc, dpairs, de0, dkgr, ddep2, dhs, dcg, dn, dk1, dk2, dth1, dth2, dthetab, dcostb, dsintb, dcgx, dkblx,
          df1, df2, df3);
      const int32_t nrows = nc * c.myc;
      k_srfb_evolve<<<(nrows + kSrfbThreads - 1) / kSrfbThreads, kSrfbThreads>>>(
          c, nc, dpairs, dfreq, dkgr, ddep2, dcg, dkbly, dthetab, dcostb, dsintb, dcgx, dkblx, df1, df2, df3, djdl,
          dw0, dw1);
      if (c.mcgrd > 1) {
        const int32_t nwet = c.mcgrd - 1;
        k_srfb_accum<<<(nwet + kSrfbThreads - 1) / kSrfbThreads, kSrfbThreads>>>(c, ntf, nc, dpairs, dmap, djdl, dw0,
                                                                                 dw1, debig, dev);
      }
      ck(cudaGetLastError());
    }
    ck(cudaDeviceSynchronize());
    ck(cudaMemcpy(ebig_out.data(), debig, total_ebig * sizeof(real), cudaMemcpyDeviceToHost));
    ck(cudaMemcpy(&out.ev, dev, sizeof(uint32_t), cudaMemcpyDeviceToHost));
  }

  cudaFree(dkgr);
  cudaFree(dmap);
  cudaFree(dfreq);
  cudaFree(de0);
  cudaFree(dhs);
  cudaFree(dac2);
  cudaFree(ddep2);
  cudaFree(dspcdir);
  cudaFree(dspcsig);
  cudaFree(dcg);
  cudaFree(dn);
  cudaFree(debig);
  cudaFree(dpairs);
  cudaFree(dci1);
  cudaFree(dci2);
  cudaFree(dkbly);
  cudaFree(dk1);
  cudaFree(dk2);
  cudaFree(dth1);
  cudaFree(dth2);
  cudaFree(dthetab);
  cudaFree(dcostb);
  cudaFree(dsintb);
  cudaFree(dcgx);
  cudaFree(dkblx);
  cudaFree(df1);
  cudaFree(df2);
  cudaFree(df3);
  cudaFree(djdl);
  cudaFree(dw0);
  cudaFree(dw1);
  cudaFree(dev);
  return out;
}

// ---------------------------------------------------------------------------------------------------------------
// SwanIEMinitig device kernels & wrapper

__global__ void k_initig_prep(IemConst c, int32_t ntf, IemInitigHeader h, const int32_t* kgrpnt, real* spcsig_out,
                              real* sigpow_out, real* freqs_unif, uint8_t* bdy_mask) {
  if (blockIdx.x != 0 || threadIdx.x != 0) return;
  iem_initig_fill_spcsig_sigpow(c, h, spcsig_out, sigpow_out);
  const real df = c.pi2 * c.dfiem;
  if (c.sflog != 0) {
    freqs_unif[0] = df;
    for (int32_t is = 1; is < ntf; ++is) freqs_unif[is] = freqs_unif[is - 1] + df;
  }
  for (int32_t i = 0; i < c.mcgrd; ++i) bdy_mask[i] = 0u;
  for (int32_t iy = 0; iy < c.myc; ++iy) bdy_mask[kgrpnt[iy * c.mxc] - 1] = 1u;
  for (int32_t ix = 0; ix < c.mxc; ++ix) {
    bdy_mask[kgrpnt[ix] - 1] = 1u;
    bdy_mask[kgrpnt[(c.myc - 1) * c.mxc + ix] - 1] = 1u;
  }
}

__global__ void k_initig_fill(IemConst c, int32_t ntf, int32_t msc_ig, const real* freq_mod, const real* freqs_unif,
                              const real* spcsig_ig, const real* ebig_in, real* spec1_all, real* spec2_all,
                              real* ac2_out, real* ebig_out, uint32_t* ev_out) {
  const int32_t tid = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
  const int32_t total = c.mcgrd * c.mdc;
  if (tid >= total) return;
  const int32_t indx = tid / c.mdc + 1;
  const int32_t id = tid - (indx - 1) * c.mdc;
  real* s1 = spec1_all + static_cast<size_t>(tid) * static_cast<size_t>(ntf);
  real* s2 = spec2_all + static_cast<size_t>(tid) * static_cast<size_t>(msc_ig);
  const uint32_t ev = iem_initig_point_dir(c, ntf, msc_ig, indx, id, freq_mod, freqs_unif, spcsig_ig, ebig_in, s1, s2,
                                           ac2_out, ebig_out);
  if (ev != 0u) atomicOr(ev_out, ev);
}

__global__ void k_initig_zero_bdy(IemConst c, int32_t msc_ig, const uint8_t* bdy_mask, real* ac2_out) {
  const int32_t stride = c.mdc * msc_ig;
  const int32_t tid = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
  if (tid >= c.mcgrd * stride) return;
  const int32_t ind0 = tid / stride;
  if (bdy_mask[ind0] != 0u) ac2_out[tid] = real(0.0f);
}

struct InitigDeviceRun {
  IemInitigHeader hdr;
  uint32_t ev = 0u;
  cudaError_t err = cudaSuccess;
};

inline InitigDeviceRun iem_initig_device(const IemConst& c, int32_t ntf, int32_t nf_avail, real spcsig1_old,
                                         const std::vector<int32_t>& kgrpnt, const std::vector<real>& freq_mod,
                                         const std::vector<real>& ebig_in, std::vector<real>& spcsig_out,
                                         std::vector<real>& sigpow_out, std::vector<real>& ac2_out,
                                         std::vector<real>& ebig_out) {
  InitigDeviceRun out;
  out.hdr = iem_initig_plan(c, ntf, spcsig1_old);
  if (c.sflog != 0 && ntf > nf_avail) out.ev |= kSrfbEvFreqTooShort;
  const int32_t msc_ig = out.hdr.msc_ig;
  spcsig_out.assign(static_cast<size_t>(msc_ig), real(0.0f));
  sigpow_out.assign(static_cast<size_t>(msc_ig * 6), real(0.0f));
  const size_t nspec = static_cast<size_t>(c.mdc) * static_cast<size_t>(msc_ig) * static_cast<size_t>(c.mcgrd);
  ac2_out.assign(nspec, real(0.0f));
  ebig_out.assign(nspec, real(0.0f));

  int32_t* dkgr = nullptr;
  real *dfreq = nullptr, *dfreqs = nullptr, *dspcsig = nullptr, *dsigpow = nullptr;
  real *debig_in = nullptr, *dac2 = nullptr, *debig_out = nullptr, *ds1 = nullptr, *ds2 = nullptr;
  uint8_t* dbdy = nullptr;
  uint32_t* dev = nullptr;
  auto ck = [&](cudaError_t e) {
    if (e != cudaSuccess && out.err == cudaSuccess) out.err = e;
    return out.err == cudaSuccess;
  };
  const size_t nwork = static_cast<size_t>(c.mcgrd) * static_cast<size_t>(c.mdc);
  if (ck(cudaMalloc(&dkgr, kgrpnt.size() * sizeof(int32_t))) &&
      ck(cudaMalloc(&dfreq, std::max<size_t>(1, freq_mod.size()) * sizeof(real))) &&
      ck(cudaMalloc(&dfreqs, static_cast<size_t>(std::max(1, ntf)) * sizeof(real))) &&
      ck(cudaMalloc(&dspcsig, spcsig_out.size() * sizeof(real))) &&
      ck(cudaMalloc(&dsigpow, sigpow_out.size() * sizeof(real))) &&
      ck(cudaMalloc(&debig_in, ebig_in.size() * sizeof(real))) &&
      ck(cudaMalloc(&dac2, nspec * sizeof(real))) && ck(cudaMalloc(&debig_out, nspec * sizeof(real))) &&
      ck(cudaMalloc(&ds1, nwork * static_cast<size_t>(std::max(1, ntf)) * sizeof(real))) &&
      ck(cudaMalloc(&ds2, nwork * static_cast<size_t>(std::max(1, msc_ig)) * sizeof(real))) &&
      ck(cudaMalloc(&dbdy, static_cast<size_t>(c.mcgrd) * sizeof(uint8_t))) &&
      ck(cudaMalloc(&dev, sizeof(uint32_t))) &&
      ck(cudaMemcpy(dkgr, kgrpnt.data(), kgrpnt.size() * sizeof(int32_t), cudaMemcpyHostToDevice)) &&
      (!freq_mod.empty() ? ck(cudaMemcpy(dfreq, freq_mod.data(), freq_mod.size() * sizeof(real), cudaMemcpyHostToDevice))
                         : true) &&
      ck(cudaMemcpy(debig_in, ebig_in.data(), ebig_in.size() * sizeof(real), cudaMemcpyHostToDevice)) &&
      ck(cudaMemset(dev, 0, sizeof(uint32_t)))) {
    k_initig_prep<<<1, 1>>>(c, ntf, out.hdr, dkgr, dspcsig, dsigpow, dfreqs, dbdy);
    const int nfill = static_cast<int>(nwork);
    k_initig_fill<<<(nfill + kSrfbThreads - 1) / kSrfbThreads, kSrfbThreads>>>(
        c, ntf, msc_ig, dfreq, dfreqs, dspcsig, debig_in, ds1, ds2, dac2, debig_out, dev);
    const int nzero = static_cast<int>(nspec);
    k_initig_zero_bdy<<<(nzero + kSrfbThreads - 1) / kSrfbThreads, kSrfbThreads>>>(c, msc_ig, dbdy, dac2);
    ck(cudaGetLastError());
    ck(cudaDeviceSynchronize());
    ck(cudaMemcpy(spcsig_out.data(), dspcsig, spcsig_out.size() * sizeof(real), cudaMemcpyDeviceToHost));
    ck(cudaMemcpy(sigpow_out.data(), dsigpow, sigpow_out.size() * sizeof(real), cudaMemcpyDeviceToHost));
    ck(cudaMemcpy(ac2_out.data(), dac2, nspec * sizeof(real), cudaMemcpyDeviceToHost));
    ck(cudaMemcpy(ebig_out.data(), debig_out, nspec * sizeof(real), cudaMemcpyDeviceToHost));
    uint32_t ev_dev = 0u;
    ck(cudaMemcpy(&ev_dev, dev, sizeof(uint32_t), cudaMemcpyDeviceToHost));
    out.ev |= ev_dev;
  }
  cudaFree(dkgr);
  cudaFree(dfreq);
  cudaFree(dfreqs);
  cudaFree(dspcsig);
  cudaFree(dsigpow);
  cudaFree(debig_in);
  cudaFree(dac2);
  cudaFree(debig_out);
  cudaFree(ds1);
  cudaFree(ds2);
  cudaFree(dbdy);
  cudaFree(dev);
  return out;
}

}  // namespace cuda
}  // namespace srfb
}  // namespace phys
}  // namespace swg
