// Single-owner device INSAC / SWSTPC convergence reduction (ADR-0006 §3.4).
// Single-source CPU + CUDA implementation with exact SWAN 41.51 serial-order moment folds
// (IS outer, ID inner), device-resident 3-level convergence histories, exact CEILING accuracy,
// diagnostic margin record (epsilon to P(1..4)/P(15..16)), and case-local failure isolation.
//
// Provenance:
//   SWAN 41.51 swancom1.ftn:1144-1151 SWCOMP (convergence history init: HSAC1 = 99999.)
//   SWAN 41.51 swancom1.ftn:5075-5109 INSAC  (initial moment -> HSAC2, SACC2)
//   SWAN 41.51 swancom1.ftn:9770-9920 SWSTPC (3-level shift, DELHS, DELTM, IACCUR, CEILING ACCUR)
//   SWAN 41.51 swancom1.ftn:2348-2349 SWCOMP (stop test: (ITER/=1 .OR. P(21)==0) .AND. ACCUR>=P(4))
//   SWAN 41.51 ocpmix.ftn:2070-2078   EQREAL (|a-b| <= TINY(1.))
#pragma once
#include <cmath>
#include <cstdint>

#include "core/fn.h"
#include "core/handles.h"
#include "core/policy.h"
#include "point/tmodel.h"

namespace swg {
namespace phys {

// Per-point convergence mask bits (computed once in build_tables, static per depth epoch).
constexpr uint8_t kConvMaskVisited = 1u;
constexpr uint8_t kConvMaskWet = 2u;

// Convergence history planes per resident case: [capacity][kConvNumArrays][npoint].
enum : int32_t {
  kConvHsac0 = 0,
  kConvHsac1,
  kConvHsac2,
  kConvSacc0,
  kConvSacc1,
  kConvSacc2,
  kConvHsdifc,
  kConvTmdifc,
  kConvDelhs,
  kConvDeltm,
  kConvNumArrays
};

// Validation mutant switch for INSAC/SWSTPC convergence reduction (gate deletion test).
enum : int32_t {
  kConvMutNone = 0,
  kConvMutDropIaccur = 1,  // drops 1 converged wet point from iaccur (must fail V2 / unit check)
};

struct ConvParams {
  real frintf = real(0);
  real ddir = real(0);
  real pi2 = real(0);
  real p1 = real(0);   // PNUMS(1)
  real p2 = real(0);   // PNUMS(2)
  real p3 = real(0);   // PNUMS(3)
  real p4 = real(0);   // PNUMS(4)
  real p15 = real(0);  // PNUMS(15)
  real p16 = real(0);  // PNUMS(16)
  real p21 = real(0);  // PNUMS(21)
  int32_t itermx = 0;
  int32_t mutant = kConvMutNone;
};

// Compact per-case convergence record transferred D2H once per iteration (~64 B/case; zero AC2/moment D2H).
struct alignas(64) ConvCaseSummary {
  int32_t wetgrd = 0;
  int32_t iaccur = 0;
  uint32_t nonfinite = 0;
  uint32_t hs_margin_bits = 0x7F800000u;  // +inf; IEEE-754 ordered u32 min of non-negative float margins
  uint32_t tm_margin_bits = 0x7F800000u;  // +inf
  int32_t margin_flags = 0;               // bit 0: near-boundary (< 1e-5), bit 1: nonfinite observed
  real ratio = real(0);
  real accur = real(0);
  real accur_margin = real(0);
  int32_t stop = 0;
};
static_assert(sizeof(ConvCaseSummary) == 64, "ConvCaseSummary must remain a compact 64B cache-line record");

// Diagnostic margin flag bits.
constexpr int32_t kConvMarginNearBoundary = 1;
constexpr int32_t kConvMarginNonFinite = 2;

SWG_FN real conv_max_tiny(real x) { return x > real(1.e-20) ? x : real(1.e-20); }

SWG_FN bool conv_isfinite(real x) {
#if defined(__CUDA_ARCH__)
  return isfinite(x) != 0;
#else
  return std::isfinite(x);
#endif
}

SWG_FN real conv_fabs(real x) {
#if defined(__CUDA_ARCH__)
  return fabsf(x);
#else
  return std::fabs(x);
#endif
}

SWG_FN real conv_ceil(real x) {
#if defined(__CUDA_ARCH__)
  return ceilf(x);
#else
  return std::ceil(x);
#endif
}

SWG_FN uint32_t conv_float_to_u32(real x) {
#if defined(__CUDA_ARCH__)
  return __float_as_uint(x);
#else
  uint32_t u = 0;
  const unsigned char* s = reinterpret_cast<const unsigned char*>(&x);
  unsigned char* d = reinterpret_cast<unsigned char*>(&u);
  for (size_t i = 0; i < sizeof(u); ++i) d[i] = s[i];
  return u;
#endif
}

SWG_FN real conv_u32_to_float(uint32_t u) {
#if defined(__CUDA_ARCH__)
  return __uint_as_float(u);
#else
  real x = real(0);
  const unsigned char* s = reinterpret_cast<const unsigned char*>(&u);
  unsigned char* d = reinterpret_cast<unsigned char*>(&x);
  for (size_t i = 0; i < sizeof(x); ++i) d[i] = s[i];
  return x;
#endif
}

// SWAN 41.51 ocpmix.ftn:2070-2078 EQREAL (literal float32 implementation)
SWG_FN bool conv_eqreal(real a, real b) {
  const real tiny = real(1.17549435e-38);
  const real epsilon = real(1.1920929e-07);
  const real diff = conv_fabs(a - b);
  real eps = epsilon * diff;
  if (eps == real(0)) eps = tiny;
  if (diff > tiny) return diff < eps;
  return true;
}

// Exact per-point INSAC update (swancom1.ftn:1144-1151 + 5075-5109).
SWG_FN void conv_insac_point(int64_t k, int64_t np, uint8_t mask, real m0, real m1, const ConvParams& cp, real* hist_case) {
  real* const hsac0 = hist_case + static_cast<int64_t>(kConvHsac0) * np;
  real* const hsac1 = hist_case + static_cast<int64_t>(kConvHsac1) * np;
  real* const hsac2 = hist_case + static_cast<int64_t>(kConvHsac2) * np;
  real* const sacc0 = hist_case + static_cast<int64_t>(kConvSacc0) * np;
  real* const sacc1 = hist_case + static_cast<int64_t>(kConvSacc1) * np;
  real* const sacc2 = hist_case + static_cast<int64_t>(kConvSacc2) * np;
  real* const hsdifc = hist_case + static_cast<int64_t>(kConvHsdifc) * np;
  real* const tmdifc = hist_case + static_cast<int64_t>(kConvTmdifc) * np;
  real* const delhs = hist_case + static_cast<int64_t>(kConvDelhs) * np;
  real* const deltm = hist_case + static_cast<int64_t>(kConvDeltm) * np;

  hsac0[k] = real(0);
  hsac1[k] = real(99999.0);
  hsac2[k] = real(0);
  sacc0[k] = real(0);
  sacc1[k] = real(0);
  sacc2[k] = real(0);
  hsdifc[k] = real(0);
  tmdifc[k] = real(0);
  delhs[k] = real(0);
  deltm[k] = real(0);

  if ((mask & kConvMaskVisited) == 0u) return;
  if ((mask & kConvMaskWet) != 0u) {
    // Exact left-to-right order: (m0 * frintf) * ddir matching tsolve.cpp & swancom1.ftn:5093-5094
    const real sme_b = m0 * cp.frintf * cp.ddir;
    const real sme_t = m1 * cp.frintf * cp.ddir;
    if (sme_b <= real(0)) {
      sacc2[k] = real(1.e-20);
      hsac2[k] = real(1.e-20);
    } else {
      sacc2[k] = conv_max_tiny(sme_t / sme_b);
      hsac2[k] = conv_max_tiny(real(4) * sqrt_r(sme_b));
    }
  } else {
    sacc2[k] = real(0);
    hsac2[k] = real(0);
  }
}

struct ConvPointOut {
  int32_t wet = 0;
  int32_t acc = 0;
  uint32_t nonfinite = 0;
  uint32_t hs_margin_bits = 0x7F800000u;
  uint32_t tm_margin_bits = 0x7F800000u;
};

// Exact per-point SWSTPC update + diagnostic margin computation (swancom1.ftn:9770-9920).
SWG_FN ConvPointOut conv_swstpc_point(int64_t k, int64_t np, uint8_t mask, real m0, real m1, const ConvParams& cp, real* hist_case) {
  ConvPointOut out;
  if ((mask & kConvMaskVisited) == 0u) return out;
  real* const hsac0 = hist_case + static_cast<int64_t>(kConvHsac0) * np;
  real* const hsac1 = hist_case + static_cast<int64_t>(kConvHsac1) * np;
  real* const hsac2 = hist_case + static_cast<int64_t>(kConvHsac2) * np;
  real* const sacc0 = hist_case + static_cast<int64_t>(kConvSacc0) * np;
  real* const sacc1 = hist_case + static_cast<int64_t>(kConvSacc1) * np;
  real* const sacc2 = hist_case + static_cast<int64_t>(kConvSacc2) * np;
  real* const hsdifc = hist_case + static_cast<int64_t>(kConvHsdifc) * np;
  real* const tmdifc = hist_case + static_cast<int64_t>(kConvTmdifc) * np;
  real* const delhs = hist_case + static_cast<int64_t>(kConvDelhs) * np;
  real* const deltm = hist_case + static_cast<int64_t>(kConvDeltm) * np;

  delhs[k] = real(0);
  deltm[k] = real(0);
  if ((mask & kConvMaskWet) == 0u) {
    hsac0[k] = real(0);
    hsac1[k] = real(0);
    sacc0[k] = real(0);
    sacc1[k] = real(0);
    return out;
  }

  const real h0 = conv_max_tiny(hsac1[k]);
  const real h1 = conv_max_tiny(hsac2[k]);
  const real s0 = conv_max_tiny(sacc1[k]);
  const real s1 = conv_max_tiny(sacc2[k]);
  hsac0[k] = h0;
  hsac1[k] = h1;
  sacc0[k] = s0;
  sacc1[k] = s1;

  out.wet = 1;
  if (!conv_isfinite(m0) || !conv_isfinite(m1)) out.nonfinite = 1u;

  const real xmom0 = m0 * cp.frintf * cp.ddir;
  const real xmom1 = m1 * cp.frintf * cp.ddir;
  real h2, s2;
  if (xmom0 > real(0)) {
    h2 = conv_max_tiny(real(4) * sqrt_r(xmom0));
    s2 = conv_max_tiny(xmom1 / xmom0);
  } else {
    h2 = real(1.e-20);
    s2 = real(1.e-20);
  }
  hsac2[k] = h2;
  sacc2[k] = s2;

  const real hsabs = conv_fabs(h2 - h1);
  const real hsrel = hsabs / h2;
  const real tmabs = conv_fabs((cp.pi2 / s2) - (cp.pi2 / s1));
  const real tmrel = tmabs / s2;
  const real hsdifo = hsdifc[k];
  const real hsdifn = real(0.5) * (h2 - h0);
  hsdifc[k] = hsdifn;
  const real hscurv = conv_fabs(hsdifn - hsdifo) / h2;
  const real tmdifo = tmdifc[k];
  const real tmdifn = real(0.5) * (s2 - s0);
  tmdifc[k] = tmdifn;
  const real tmcurv = conv_fabs(tmdifn - tmdifo) / s2;

  delhs[k] = hsabs;
  deltm[k] = (conv_eqreal(s1, real(1.e-20)) || conv_eqreal(s2, real(1.e-20))) ? real(0) : tmabs;

  const bool lconv = (hsabs <= cp.p2 || (hsrel <= cp.p1 && hscurv <= cp.p15)) && (tmcurv <= cp.p16 && (tmrel <= cp.p1 || tmabs <= cp.p3));
  if (lconv) out.acc = 1;

  // Diagnostic distance-to-threshold margins (strictly non-negative for finite values -> u32 ordered min)
  if (out.nonfinite == 0u) {
    const real d_hsabs = conv_fabs(hsabs - cp.p2);
    const real d_hsrel = conv_fabs(hsrel - cp.p1);
    const real d_hscurv = conv_fabs(hscurv - cp.p15);
    const real d_hs_and = (d_hsrel < d_hscurv) ? d_hsrel : d_hscurv;
    const real hs_m = (d_hsabs < d_hs_and) ? d_hsabs : d_hs_and;

    const real d_tmcurv = conv_fabs(tmcurv - cp.p16);
    const real d_tmrel = conv_fabs(tmrel - cp.p1);
    const real d_tmabs = conv_fabs(tmabs - cp.p3);
    const real d_tm_or = (d_tmrel < d_tmabs) ? d_tmrel : d_tmabs;
    const real tm_m = (d_tmcurv < d_tm_or) ? d_tmcurv : d_tm_or;

    if (conv_isfinite(hs_m) && hs_m >= real(0)) out.hs_margin_bits = conv_float_to_u32(hs_m);
    if (conv_isfinite(tm_m) && tm_m >= real(0)) out.tm_margin_bits = conv_float_to_u32(tm_m);
  }
  return out;
}

// Finalize per-case CEILING accuracy, stop test, margin record, and CaseState lifecycle status.
SWG_FN void conv_finalize_summary(const ConvParams& cp, int32_t iter, bool force_active, ConvCaseSummary* sum, CaseState* cs) {
#if defined(SWG_VALIDATION_MUTANTS) && SWG_VALIDATION_MUTANTS
  if (cp.mutant == kConvMutDropIaccur && sum->iaccur > 0) sum->iaccur -= 1;
#endif
  const real ratio = (sum->wetgrd > 0) ? (static_cast<real>(sum->iaccur) * real(10000.0) / static_cast<real>(sum->wetgrd)) : real(0);
  const real accur = static_cast<real>(static_cast<int32_t>(conv_ceil(ratio))) / real(100.0);
  sum->ratio = ratio;
  sum->accur = accur;
  sum->accur_margin = accur - cp.p4;
  sum->stop = ((iter != 1 || cp.p21 == real(0)) && accur >= cp.p4) ? 1 : 0;

  const real hs_m = (sum->hs_margin_bits == 0x7F800000u) ? real(0) : conv_u32_to_float(sum->hs_margin_bits);
  const real tm_m = (sum->tm_margin_bits == 0x7F800000u) ? real(0) : conv_u32_to_float(sum->tm_margin_bits);
  int32_t flags = 0;
  if (sum->nonfinite != 0u) flags |= kConvMarginNonFinite;
  if ((sum->hs_margin_bits != 0x7F800000u && hs_m < real(1.e-5)) || (sum->tm_margin_bits != 0x7F800000u && tm_m < real(1.e-5)) ||
      conv_fabs(sum->accur_margin) < real(1.e-5))
    flags |= kConvMarginNearBoundary;
  sum->margin_flags = flags;

  if (cs) {
    cs->iter = iter;
    cs->margin.hs_margin = hs_m;
    cs->margin.tm_margin = tm_m;
    cs->margin.accur_margin = sum->accur_margin;
    cs->margin.flags = flags;
    if (sum->nonfinite != 0u) {
      cs->status = kCaseFailedNonFinite;
    } else if (!force_active && sum->stop != 0) {
      cs->status = kCaseConverged;
    } else if (!force_active && cp.itermx > 0 && iter >= cp.itermx) {
      cs->status = kCaseMaxIter;
    } else {
      cs->status = kCaseActive;
    }
  }
}

#if defined(__CUDACC__)

// --- Coalesced exact serial-order moment fold helpers (CUDA) ---------------------------------------
// DirFast  (is * mdc + id): 1 warp processes up to warpSize points concurrently in strips of ws bins.
// FreqFast (id * msc + is): 1 warp processes up to warpSize points concurrently in frequency strips
// of F (power-of-two dividing ws, e.g. 4 or 8) with 0-bank-conflict SMEM transpose tile
// s[(fi * s_row + id) * (ws + 1) + p] -> ALL ws lanes fold ws points simultaneously in exact (is,id)
// order + single warp-level atomic flush per ws points!

namespace conv_cuda {

// Compute bank-conflict-free row stride s_row for FreqFast strip tile of F frequencies per strip.
// Requires s_row >= mdc, s_row % gcnt == 0, and (s_row / gcnt) odd when F > 1 (where gcnt = ws / F).
SWG_FN int32_t freq_strip_srow(int32_t mdc, int32_t ws, int32_t freq_strip) {
  const int32_t gcnt = (freq_strip > 0 && ws >= freq_strip) ? (ws / freq_strip) : 1;
  int32_t s_row = ((mdc + gcnt - 1) / gcnt) * gcnt;
  if (freq_strip > 1 && (((s_row / gcnt) & 1) == 0)) s_row += gcnt;
  return s_row;
}

// 32-point-per-warp coalesced frequency-strip moments for FreqFast (100% active lanes, 0 bank conflicts).
// Dynamic SMEM per warp: freq_strip * s_row * (ws + 1) reals.
__device__ inline void compute_moments_freq_strip_warp(const real* ac2_case, int64_t k_base, int32_t npts, uint32_t active_mask, const real* spcsig,
                                                       int32_t mdc, int32_t msc, int32_t freq_strip, int32_t s_row, real* s_tile, int32_t lane,
                                                       int32_t ws, real* m0_out, real* m1_out) {
  constexpr unsigned mask = 0xffffffffu;
  const int32_t nb = mdc * msc;
  const int32_t p_stride = ws + 1;
  const int32_t gcnt = ws / freq_strip;
  const int32_t grp = lane / freq_strip;
  const int32_t fi_ld = lane - grp * freq_strip;
  const bool my_active = (lane < npts) && (((active_mask >> static_cast<uint32_t>(lane)) & 1u) != 0u);
  real m0 = real(0), m1 = real(0);

  for (int32_t is0 = 0; is0 < msc; is0 += freq_strip) {
    const int32_t cnt = (msc - is0) < freq_strip ? (msc - is0) : freq_strip;
    // Coalesced load: gcnt points x freq_strip contiguous frequencies per inner iteration (0 bank conflicts)
    for (int32_t p0 = 0; p0 < npts; p0 += gcnt) {
      const int32_t p = p0 + grp;
      const bool ld_ok = (p < npts) && (fi_ld < cnt) && (((active_mask >> static_cast<uint32_t>(p)) & 1u) != 0u);
      if (ld_ok) {
        const real* pt_base = ac2_case + (k_base + p) * nb + (is0 + fi_ld);
        real* s_dst = s_tile + (fi_ld * s_row) * p_stride + p;
        for (int32_t id = 0; id < mdc; ++id) {
          s_dst[id * p_stride] = pt_base[static_cast<int64_t>(id) * msc];
        }
      }
    }
    __syncwarp(mask);
    // Parallel fold: ALL ws lanes fold their own point in exact (is, id) serial order (0 bank conflicts!)
    if (my_active) {
      for (int32_t fi = 0; fi < cnt; ++fi) {
        const real sig = spcsig[is0 + fi];
        const real sig2 = sig * sig;
        const real* s_src = s_tile + (fi * s_row) * p_stride + lane;
        int32_t id = 0;
        for (; id + 3 < mdc; id += 4) {
          const real a0 = sig2 * s_src[id * p_stride];
          const real a1 = sig2 * s_src[(id + 1) * p_stride];
          const real a2 = sig2 * s_src[(id + 2) * p_stride];
          const real a3 = sig2 * s_src[(id + 3) * p_stride];
          const real b0 = sig * a0, b1 = sig * a1, b2 = sig * a2, b3 = sig * a3;
          m0 = (((m0 + a0) + a1) + a2) + a3;
          m1 = (((m1 + b0) + b1) + b2) + b3;
        }
        for (; id < mdc; ++id) {
          const real acs2 = sig2 * s_src[id * p_stride];
          const real acs3 = sig * acs2;
          m0 = m0 + acs2;
          m1 = m1 + acs3;
        }
      }
    }
    __syncwarp(mask);
  }
  if (my_active) {
    *m0_out = m0;
    *m1_out = m1;
  }
}

// Coalesced strip-tiled moments for DirFast: 1 warp computes up to `ws` points in parallel.
// Dynamic SMEM required per warp: ws * (ws + 1) reals (for ws=32: 32*33*4 B = 4,224 B, 0 bank conflicts).
__device__ inline void compute_moments_dir_warp(const real* ac2_case, int64_t k_base, int32_t npts, const real* spcsig, int32_t mdc, int32_t msc,
                                                real* s_strip, int32_t lane, int32_t ws, real* m0_out, real* m1_out) {
  const int32_t nb = mdc * msc;
  const int32_t s_stride = ws + 1;
  real m0 = real(0), m1 = real(0);
  int32_t cur_is = 0, cur_id = 0;
  real sig = (msc > 0) ? spcsig[0] : real(0);
  real sig2 = sig * sig;

  for (int32_t b0 = 0; b0 < nb; b0 += ws) {
    const int32_t rem = nb - b0;
    const int32_t cnt = rem < ws ? rem : ws;
    for (int32_t p = 0; p < npts; ++p) {
      if (lane < cnt) s_strip[p * s_stride + lane] = ac2_case[(k_base + p) * nb + b0 + lane];
    }
    __syncwarp(0xffffffffu);
    if (lane < npts) {
      const real* row = s_strip + lane * s_stride;
      for (int32_t j = 0; j < cnt; ++j) {
        const real acs2 = sig2 * row[j];
        const real acs3 = sig * acs2;
        m0 = m0 + acs2;
        m1 = m1 + acs3;
        if (++cur_id == mdc) {
          cur_id = 0;
          if (++cur_is < msc) {
            sig = spcsig[cur_is];
            sig2 = sig * sig;
          }
        }
      }
    }
    __syncwarp(0xffffffffu);
  }
  if (lane < npts) {
    *m0_out = m0;
    *m1_out = m1;
  }
}

// Legacy/direct fallback moments kernel (used when spectrum exceeds SMEM tile).
template <class LayoutPolicy>
__global__ void moments_direct_kernel(const real* ac2, const real* spcsig, real* out, int64_t n, int32_t mdc, int32_t msc) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const int32_t nb = mdc * msc;
  const BinView<const real, LayoutPolicy> a{ac2 + i * nb, mdc, msc};
  real m0 = real(0), m1 = real(0);
  for (int32_t is = 0; is < msc; ++is) {
    const real sig = spcsig[is];
    const real sig2 = sig * sig;
    for (int32_t id = 0; id < mdc; ++id) {
      const real acs2 = sig2 * a(id, is);
      const real acs3 = sig * acs2;
      m0 = m0 + acs2;
      m1 = m1 + acs3;
    }
  }
  out[2 * i] = m0;
  out[2 * i + 1] = m1;
}

// Coalesced moments kernel for DirFast (1 warp = ws points).
static __global__ void moments_dir_smem_kernel(const real* ac2, const real* spcsig, real* out, int64_t n, int32_t mdc, int32_t msc) {
  extern __shared__ real s_mem[];
  const int32_t ws = warpSize;
  const int32_t wid_loc = static_cast<int32_t>(threadIdx.x) / ws;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) % ws;
  const int32_t wpb = static_cast<int32_t>(blockDim.x) / ws;
  const int64_t gw = static_cast<int64_t>(blockIdx.x) * wpb + wid_loc;
  const int64_t k_base = gw * ws;
  if (k_base >= n) return;
  const int64_t rem = n - k_base;
  const int32_t npts = rem < ws ? static_cast<int32_t>(rem) : ws;
  real* const s_strip = s_mem + static_cast<int64_t>(wid_loc) * ws * (ws + 1);
  real m0 = real(0), m1 = real(0);
  compute_moments_dir_warp(ac2, k_base, npts, spcsig, mdc, msc, s_strip, lane, ws, &m0, &m1);
  if (lane < npts) {
    const int64_t i = k_base + lane;
    out[2 * i] = m0;
    out[2 * i + 1] = m1;
  }
}

// Coalesced moments kernel for FreqFast (1 warp = ws points in frequency strips!).
static __global__ void moments_freq_smem_kernel(const real* ac2, const real* spcsig, real* out, int64_t n, int32_t mdc, int32_t msc, int32_t freq_strip,
                                         int32_t s_row) {
  extern __shared__ real s_mem[];
  const int32_t ws = warpSize;
  const int32_t wid_loc = static_cast<int32_t>(threadIdx.x) / ws;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) % ws;
  const int32_t wpb = static_cast<int32_t>(blockDim.x) / ws;
  const int64_t gw = static_cast<int64_t>(blockIdx.x) * wpb + wid_loc;
  const int64_t k_base = gw * ws;
  if (k_base >= n) return;
  const int64_t rem = n - k_base;
  const int32_t npts = rem < ws ? static_cast<int32_t>(rem) : ws;
  real* const s_tile = s_mem + static_cast<int64_t>(wid_loc) * freq_strip * s_row * (ws + 1);
  real m0 = real(0), m1 = real(0);
  compute_moments_freq_strip_warp(ac2, k_base, npts, 0xffffffffu, spcsig, mdc, msc, freq_strip, s_row, s_tile, lane, ws, &m0, &m1);
  if (lane < npts) {
    const int64_t i = k_base + lane;
    out[2 * i] = m0;
    out[2 * i + 1] = m1;
  }
}

// --- Device INSAC kernels (zero D2H!) --------------------------------------------------------------
template <class LayoutPolicy>
__global__ void insac_direct_kernel(const real* ac2, const real* spcsig, const uint8_t* conv_mask, real* hist, int32_t cap, int32_t np,
                                    int32_t mdc, int32_t msc, ConvParams cp, int64_t mask_stride) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t total = static_cast<int64_t>(cap) * np;
  if (idx >= total) return;
  const int32_t slot = static_cast<int32_t>(idx / np);
  const int64_t k = idx - static_cast<int64_t>(slot) * np;
  const uint8_t m = conv_mask[static_cast<int64_t>(slot) * mask_stride + k];
  real m0 = real(0), m1 = real(0);
  if ((m & (kConvMaskVisited | kConvMaskWet)) == (kConvMaskVisited | kConvMaskWet)) {
    const int32_t nb = mdc * msc;
    const BinView<const real, LayoutPolicy> a{ac2 + idx * nb, mdc, msc};
    for (int32_t is = 0; is < msc; ++is) {
      const real sig = spcsig[is];
      const real sig2 = sig * sig;
      for (int32_t id = 0; id < mdc; ++id) {
        const real acs2 = sig2 * a(id, is);
        const real acs3 = sig * acs2;
        m0 = m0 + acs2;
        m1 = m1 + acs3;
      }
    }
  }
  conv_insac_point(k, np, m, m0, m1, cp, hist + static_cast<int64_t>(slot) * kConvNumArrays * np);
}

static __global__ void insac_dir_smem_kernel(const real* ac2, const real* spcsig, const uint8_t* conv_mask, real* hist, int32_t cap, int32_t np,
                                      int32_t mdc, int32_t msc, ConvParams cp, int64_t mask_stride) {
  extern __shared__ real s_mem[];
  const int32_t ws = warpSize;
  const int32_t wid_loc = static_cast<int32_t>(threadIdx.x) / ws;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) % ws;
  const int32_t wpb = static_cast<int32_t>(blockDim.x) / ws;
  const int32_t wpc = (np + ws - 1) / ws;  // warps per case
  const int64_t gw = static_cast<int64_t>(blockIdx.x) * wpb + wid_loc;
  const int32_t slot = static_cast<int32_t>(gw / wpc);
  if (slot >= cap) return;
  const int64_t k_base = static_cast<int64_t>(gw - static_cast<int64_t>(slot) * wpc) * ws;
  const int32_t npts = (np - k_base) < ws ? static_cast<int32_t>(np - k_base) : ws;
  const uint8_t m = (lane < npts) ? conv_mask[static_cast<int64_t>(slot) * mask_stride + k_base + lane] : uint8_t(0);
  const bool need_any = __any_sync(0xffffffffu, ((m & (kConvMaskVisited | kConvMaskWet)) == (kConvMaskVisited | kConvMaskWet)) ? 1 : 0) != 0;
  real m0 = real(0), m1 = real(0);
  if (need_any) {
    real* const s_strip = s_mem + static_cast<int64_t>(wid_loc) * ws * (ws + 1);
    const real* ac2_case = ac2 + static_cast<int64_t>(slot) * np * (static_cast<int64_t>(mdc) * msc);
    compute_moments_dir_warp(ac2_case, k_base, npts, spcsig, mdc, msc, s_strip, lane, ws, &m0, &m1);
  }
  if (lane < npts) {
    conv_insac_point(k_base + lane, np, m, m0, m1, cp, hist + static_cast<int64_t>(slot) * kConvNumArrays * np);
  }
}

static __global__ void insac_freq_smem_kernel(const real* ac2, const real* spcsig, const uint8_t* conv_mask, real* hist, int32_t cap, int32_t np,
                                       int32_t mdc, int32_t msc, int32_t freq_strip, int32_t s_row, ConvParams cp, int64_t mask_stride) {
  extern __shared__ real s_mem[];
  const int32_t ws = warpSize;
  const int32_t wid_loc = static_cast<int32_t>(threadIdx.x) / ws;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) % ws;
  const int32_t wpb = static_cast<int32_t>(blockDim.x) / ws;
  const int32_t wpc = (np + ws - 1) / ws;
  const int64_t gw = static_cast<int64_t>(blockIdx.x) * wpb + wid_loc;
  const int32_t slot = static_cast<int32_t>(gw / wpc);
  if (slot >= cap) return;
  const int64_t k_base = static_cast<int64_t>(gw - static_cast<int64_t>(slot) * wpc) * ws;
  const int32_t npts = (np - k_base) < ws ? static_cast<int32_t>(np - k_base) : ws;
  const uint8_t m = (lane < npts) ? conv_mask[static_cast<int64_t>(slot) * mask_stride + k_base + lane] : uint8_t(0);
  const uint32_t active_mask = __ballot_sync(0xffffffffu, ((m & (kConvMaskVisited | kConvMaskWet)) == (kConvMaskVisited | kConvMaskWet)) ? 1 : 0);
  real m0 = real(0), m1 = real(0);
  if (active_mask != 0u) {
    real* const s_tile = s_mem + static_cast<int64_t>(wid_loc) * freq_strip * s_row * (ws + 1);
    const real* ac2_case = ac2 + static_cast<int64_t>(slot) * np * (static_cast<int64_t>(mdc) * msc);
    compute_moments_freq_strip_warp(ac2_case, k_base, npts, active_mask, spcsig, mdc, msc, freq_strip, s_row, s_tile, lane, ws, &m0, &m1);
  }
  if (lane < npts) {
    conv_insac_point(k_base + lane, np, m, m0, m1, cp, hist + static_cast<int64_t>(slot) * kConvNumArrays * np);
  }
}

// --- Device SWSTPC reduction kernels (1 compact 64B summary per active case!) ----------------------
static __global__ void swstpc_reset_summaries_kernel(ConvCaseSummary* sum, const int32_t* active_cases, int32_t nactive) {
  const int32_t i = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
  if (i >= nactive) return;
  const int32_t slot = active_cases[i];
  ConvCaseSummary z{};
  sum[slot] = z;
}

__device__ inline void flush_warp_conv(ConvCaseSummary* dst, int32_t wet, int32_t acc, uint32_t nf, uint32_t hs_mb, uint32_t tm_mb, int32_t lane,
                                       int32_t ws) {
  constexpr unsigned mask = 0xffffffffu;
  __syncwarp(mask);
  for (int32_t off = ws >> 1; off > 0; off >>= 1) {
    wet += __shfl_down_sync(mask, wet, static_cast<unsigned>(off));
    acc += __shfl_down_sync(mask, acc, static_cast<unsigned>(off));
    nf += __shfl_down_sync(mask, nf, static_cast<unsigned>(off));
    const uint32_t oh = __shfl_down_sync(mask, hs_mb, static_cast<unsigned>(off));
    const uint32_t ot = __shfl_down_sync(mask, tm_mb, static_cast<unsigned>(off));
    if (oh < hs_mb) hs_mb = oh;
    if (ot < tm_mb) tm_mb = ot;
  }
  if (lane == 0) {
    if (wet != 0) atomicAdd(&dst->wetgrd, wet);
    if (acc != 0) atomicAdd(&dst->iaccur, acc);
    if (nf != 0u) atomicAdd(&dst->nonfinite, nf);
    if (hs_mb != 0x7F800000u) atomicMin(&dst->hs_margin_bits, hs_mb);
    if (tm_mb != 0x7F800000u) atomicMin(&dst->tm_margin_bits, tm_mb);
  }
}

template <class LayoutPolicy>
__global__ void swstpc_direct_kernel(const real* ac2, const real* spcsig, const uint8_t* conv_mask, const int32_t* active_cases, int32_t nactive,
                                     real* hist, ConvCaseSummary* summaries, int32_t np, int32_t mdc, int32_t msc, ConvParams cp,
                                     int64_t mask_stride) {
  const int32_t ws = warpSize;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) % ws;
  const int32_t wid_loc = static_cast<int32_t>(threadIdx.x) / ws;
  const int32_t wpb = static_cast<int32_t>(blockDim.x) / ws;
  const int32_t wpc = (np + ws - 1) / ws;
  const int64_t gw = static_cast<int64_t>(blockIdx.x) * wpb + wid_loc;
  const int32_t compact = static_cast<int32_t>(gw / wpc);
  if (compact >= nactive) return;
  const int32_t slot = active_cases[compact];
  const int64_t k = static_cast<int64_t>(gw - static_cast<int64_t>(compact) * wpc) * ws + lane;
  ConvPointOut po;
  if (k < np) {
    const uint8_t m = conv_mask[static_cast<int64_t>(slot) * mask_stride + k];
    real m0 = real(0), m1 = real(0);
    if ((m & (kConvMaskVisited | kConvMaskWet)) == (kConvMaskVisited | kConvMaskWet)) {
      const int32_t nb = mdc * msc;
      const BinView<const real, LayoutPolicy> a{ac2 + (static_cast<int64_t>(slot) * np + k) * nb, mdc, msc};
      for (int32_t is = 0; is < msc; ++is) {
        const real sig = spcsig[is];
        const real sig2 = sig * sig;
        for (int32_t id = 0; id < mdc; ++id) {
          const real acs2 = sig2 * a(id, is);
          const real acs3 = sig * acs2;
          m0 = m0 + acs2;
          m1 = m1 + acs3;
        }
      }
    }
    po = conv_swstpc_point(k, np, m, m0, m1, cp, hist + static_cast<int64_t>(slot) * kConvNumArrays * np);
  }
  flush_warp_conv(&summaries[slot], po.wet, po.acc, po.nonfinite, po.hs_margin_bits, po.tm_margin_bits, lane, ws);
}

static __global__ void swstpc_dir_smem_kernel(const real* ac2, const real* spcsig, const uint8_t* conv_mask, const int32_t* active_cases, int32_t nactive,
                                       real* hist, ConvCaseSummary* summaries, int32_t np, int32_t mdc, int32_t msc, ConvParams cp,
                                       int64_t mask_stride) {
  extern __shared__ real s_mem[];
  const int32_t ws = warpSize;
  const int32_t wid_loc = static_cast<int32_t>(threadIdx.x) / ws;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) % ws;
  const int32_t wpb = static_cast<int32_t>(blockDim.x) / ws;
  const int32_t wpc = (np + ws - 1) / ws;
  const int64_t gw = static_cast<int64_t>(blockIdx.x) * wpb + wid_loc;
  const int32_t compact = static_cast<int32_t>(gw / wpc);
  if (compact >= nactive) return;
  const int32_t slot = active_cases[compact];
  const int64_t k_base = static_cast<int64_t>(gw - static_cast<int64_t>(compact) * wpc) * ws;
  const int32_t npts = (np - k_base) < ws ? static_cast<int32_t>(np - k_base) : ws;
  const uint8_t m = (lane < npts) ? conv_mask[static_cast<int64_t>(slot) * mask_stride + k_base + lane] : uint8_t(0);
  const bool need_any = __any_sync(0xffffffffu, ((m & (kConvMaskVisited | kConvMaskWet)) == (kConvMaskVisited | kConvMaskWet)) ? 1 : 0) != 0;
  real m0 = real(0), m1 = real(0);
  if (need_any) {
    real* const s_strip = s_mem + static_cast<int64_t>(wid_loc) * ws * (ws + 1);
    const real* ac2_case = ac2 + static_cast<int64_t>(slot) * np * (static_cast<int64_t>(mdc) * msc);
    compute_moments_dir_warp(ac2_case, k_base, npts, spcsig, mdc, msc, s_strip, lane, ws, &m0, &m1);
  }
  ConvPointOut po;
  if (lane < npts) {
    po = conv_swstpc_point(k_base + lane, np, m, m0, m1, cp, hist + static_cast<int64_t>(slot) * kConvNumArrays * np);
  }
  flush_warp_conv(&summaries[slot], po.wet, po.acc, po.nonfinite, po.hs_margin_bits, po.tm_margin_bits, lane, ws);
}

static __global__ void swstpc_freq_smem_kernel(const real* ac2, const real* spcsig, const uint8_t* conv_mask, const int32_t* active_cases, int32_t nactive,
                                        real* hist, ConvCaseSummary* summaries, int32_t np, int32_t mdc, int32_t msc, int32_t freq_strip,
                                        int32_t s_row, ConvParams cp, int64_t mask_stride) {
  extern __shared__ real s_mem[];
  const int32_t ws = warpSize;
  const int32_t wid_loc = static_cast<int32_t>(threadIdx.x) / ws;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) % ws;
  const int32_t wpb = static_cast<int32_t>(blockDim.x) / ws;
  const int32_t wpc = (np + ws - 1) / ws;
  const int64_t gw = static_cast<int64_t>(blockIdx.x) * wpb + wid_loc;
  const int32_t compact = static_cast<int32_t>(gw / wpc);
  if (compact >= nactive) return;
  const int32_t slot = active_cases[compact];
  const int64_t k_base = static_cast<int64_t>(gw - static_cast<int64_t>(compact) * wpc) * ws;
  const int32_t npts = (np - k_base) < ws ? static_cast<int32_t>(np - k_base) : ws;
  const uint8_t m = (lane < npts) ? conv_mask[static_cast<int64_t>(slot) * mask_stride + k_base + lane] : uint8_t(0);
  const uint32_t active_mask = __ballot_sync(0xffffffffu, ((m & (kConvMaskVisited | kConvMaskWet)) == (kConvMaskVisited | kConvMaskWet)) ? 1 : 0);
  real m0 = real(0), m1 = real(0);
  if (active_mask != 0u) {
    real* const s_tile = s_mem + static_cast<int64_t>(wid_loc) * freq_strip * s_row * (ws + 1);
    const real* ac2_case = ac2 + static_cast<int64_t>(slot) * np * (static_cast<int64_t>(mdc) * msc);
    compute_moments_freq_strip_warp(ac2_case, k_base, npts, active_mask, spcsig, mdc, msc, freq_strip, s_row, s_tile, lane, ws, &m0, &m1);
  }
  ConvPointOut po;
  if (lane < npts) {
    po = conv_swstpc_point(k_base + lane, np, m, m0, m1, cp, hist + static_cast<int64_t>(slot) * kConvNumArrays * np);
  }
  flush_warp_conv(&summaries[slot], po.wet, po.acc, po.nonfinite, po.hs_margin_bits, po.tm_margin_bits, lane, ws);
}

static __global__ void swstpc_finalize_kernel(ConvCaseSummary* summaries, CaseState* cases, const int32_t* active_cases, int32_t nactive, ConvParams cp,
                                       int32_t iter, int32_t force_active) {
  const int32_t i = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
  if (i >= nactive) return;
  const int32_t slot = active_cases[i];
  conv_finalize_summary(cp, iter, force_active != 0, &summaries[slot], &cases[slot]);
}

}  // namespace conv_cuda
#endif  // defined(__CUDACC__)

}  // namespace phys

using phys::ConvCaseSummary;
using phys::ConvParams;
using phys::kConvMaskVisited;
using phys::kConvMaskWet;
using phys::kConvMutDropIaccur;
using phys::kConvMutNone;
using phys::kConvNumArrays;

}  // namespace swg
