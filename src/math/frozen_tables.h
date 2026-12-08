// Host-side epoch-frozen math table builders (lane m1b-math, ADR-0002 §4, ADR-0004 §3).
//
// Every host builder evaluates epoch-invariant SWAN 41.51 transcendentals ONCE on the host using
// the EXACT same host libm.so.6 that the serial oracle links, yielding bit-identical tables by
// construction with zero device transcendental cost.
//
// Epoch invalidation rules (source-proven in docs/measurements/NUMERIC.md §5):
//   - GridEpoch:    invalidated only when grid coordinates change (once per solve).
//   - DepthEpoch:   invalidated whenever DEP2 (or DEP1 for S&L/SPROSD, or mud layer for IMUD=1)
//                   changes (solve entry, DYNDEP/WLVL time step, or wave setup DEPSAV+SETUP2).
//   - ForcingEpoch: invalidated when relative wind (WX2/WY2, UX2/UY2), current, or DEP2 changes;
//                   Westhuysen P freezing is strictly allowlisted to proved forcing-only
//                   (IWIND, IDRAG) pairs via can_freeze_westhuysen_p().
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>

#include "core/fn.h"
#include "math/bits.h"

#if defined(__CUDACC__)
#define SWG_HOST_FN __host__ inline
#else
#define SWG_HOST_FN inline
#endif

namespace swg {
namespace math {
namespace frozen {

// SWAN 41.51 swancom1.ftn:5835-5840 (SINTGRL) — DepthEpoch frozen.
// Evaluates SINH(MIN(30., KWAVE*DEP2))^2 and TANH(MIN(30., KWAVE*DEP2))^2 per (ip, is).
SWG_HOST_FN void build_sintgrl_kd_tables(std::size_t n_pts,
                                         std::size_t msc,
                                         const float* kwave,
                                         const float* dep2,
                                         float* out_sinh_kd2,
                                         float* out_tanh_kd2) {
  for (std::size_t ip = 0; ip < n_pts; ++ip) {
    const float d = dep2[ip];
    for (std::size_t is = 0; is < msc; ++is) {
      const std::size_t idx = ip * msc + is;
      float kd = kwave[idx] * d;
      if (kd > 30.0f) kd = 30.0f;
      const float s = std::sinh(kd);
      const float t = std::tanh(kd);
      out_sinh_kd2[idx] = s * s;
      out_tanh_kd2[idx] = t * t;
    }
  }
}

// SWAN 41.51 swancom5.ftn:1423-1443,1578 (SPROSD) — DepthEpoch frozen.
// Evaluates SINH(2. * MIN(30., KWAVE * DEP2)) per (ip, is); caller preserves the stencil wet
// check on DEP1(KCG1..5) <= DEPMIN (swancom5.ftn:1423-1427).
SWG_HOST_FN void build_sprosd_sinh2kd_table(std::size_t n_pts,
                                            std::size_t msc,
                                            const float* kwave,
                                            const float* dep2,
                                            float* out_sinh2kd) {
  for (std::size_t ip = 0; ip < n_pts; ++ip) {
    const float d = dep2[ip];
    for (std::size_t is = 0; is < msc; ++is) {
      const std::size_t idx = ip * msc + is;
      float kd = kwave[idx] * d;
      if (kd > 30.0f) kd = 30.0f;
      out_sinh2kd[idx] = std::sinh(2.0f * kd);
    }
  }
}

// SWAN 41.51 swancom2.ftn:326,518-520 (SBOT) — DepthEpoch frozen.
// Preserves SWAN's exact wet guard (DEP2 > 0, line 326) and KD < 10.0f guard (line 519) with NO
// hidden KD > 0 repair: evaluates (SPCSIG(is) / SINH(KD))^2 for all KD < 10.0f when DEP2 > 0
// (so KD == 0 -> +Inf and KD < 0 -> exact finite positive value, matching serial SWAN bit-for-bit).
SWG_HOST_FN void build_sbot_sig_over_sinh_sq(std::size_t n_pts,
                                             std::size_t msc,
                                             const float* kwave,
                                             const float* dep2,
                                             const float* spcsig,
                                             float* out_sig_over_sinh_sq) {
  for (std::size_t ip = 0; ip < n_pts; ++ip) {
    const float d = dep2[ip];
    if (!(d > 0.0f)) {
      for (std::size_t is = 0; is < msc; ++is) {
        out_sig_over_sinh_sq[ip * msc + is] = 0.0f;
      }
      continue;
    }
    for (std::size_t is = 0; is < msc; ++is) {
      const std::size_t idx = ip * msc + is;
      const float kd = kwave[idx] * d;
      if (kd < 10.0f) {
        const float r = spcsig[is] / std::sinh(kd);
        out_sig_over_sinh_sq[idx] = r * r;
      } else {
        out_sig_over_sinh_sq[idx] = 0.0f;
      }
    }
  }
}

// Strict allowlist of proved forcing-only (IWIND, IDRAG) combinations where UFRIC is invariant
// across iterations/sweeps within a ForcingEpoch (SWAN 41.51 swancom1.ftn:7452-7481,
// swancom3.ftn:883-1114,2595,2893; swanpre1.ftn:2941).
//   Allowed: IWIND == 5 (Yan, selected by GEN3 WESTH) with IDRAG in {1 (Wu), 2 (Zijlema), 4 (Hwang)}.
//   Refused: IWIND == 3 (Snyder, unproved), IWIND == 4 (Janssen SWIND4 mutates UFRIC from live wave
//            stress at swancom3.ftn:2595), IWIND == 8 (ST6), IDRAG == 3 (cross-swell DSPR from live
//            AC2 at swancom3.ftn:891), IDRAG == 5 (Fan live FPI at :1101), IDRAG == 6 (ECMWF live
//            GENC0 at :1105), and any unproved option code.
SWG_FN constexpr bool can_freeze_westhuysen_p(int iwind, int idrag) {
  return (iwind == 5) && (idrag == 1 || idrag == 2 || idrag == 4);
}

// SWAN 41.51 swancom2.ftn:2583,2588,2590-2592 (SWCAP IWCAP=7 Westhuysen) — Conditionally
// ForcingEpoch frozen iff can_freeze_westhuysen_p(iwind, idrag) is true (fails closed otherwise).
//
// Caches P/2, (FAC2/SPCSIG)^(P/2 - 1), and FAC2 = SQRT(GRAV*KWAVE) SEPARATELY (never pre-multiplies
// pow * FAC2!), preserving SWAN's exact left-to-right multiplication order at swancom2.ftn:2590
// (swcap_ instructions 0xcd07a and 0xcd07e).
SWG_HOST_FN bool build_westhuysen_p_tables(int iwind,
                                           int idrag,
                                           std::size_t n_pts,
                                           std::size_t msc,
                                           float grav,
                                           const float* ufric,
                                           const float* kwave,
                                           const float* spcsig,
                                           float* out_half_p,
                                           float* out_fac2_pow,
                                           float* out_fac2) {
  if (!can_freeze_westhuysen_p(iwind, idrag)) {
    return false;
  }
  for (std::size_t ip = 0; ip < n_pts; ++ip) {
    const float uf = ufric[ip];
    for (std::size_t is = 0; is < msc; ++is) {
      const std::size_t idx = ip * msc + is;
      const float k = kwave[idx];
      const float sig = spcsig[is];
      const float arg = 25.76f * (uf * k / sig - 0.1f);
      const float p = 3.0f + std::tanh(arg);
      const float half_p = p * 0.5f;
      const float fac2 = std::sqrt(grav * k);
      out_half_p[idx] = half_p;
      out_fac2_pow[idx] = std::pow(fac2 / sig, half_p - 1.0f);
      out_fac2[idx] = fac2;
    }
  }
  return true;
}

// Exact serial-order Westhuysen WCAP(IS) evaluation matching SWAN 41.51 swancom2.ftn:2590-2592
// (pinned serial swcap_ instructions 0xcd03d..0xcd088):
//   term2 = (((1.0f - fbr) * c_k) * sigm_10) * (kwave / km_wam)
//   term1 = (((fbr * pwcap1) * fac1) * fac2_pow) * fac2
//   wcap  = term2 + term1
SWG_FN float eval_westhuysen_wcap_ordered(float fbr,
                                          float pwcap1,
                                          float fac1,
                                          float fac2_pow,
                                          float fac2,
                                          float c_k,
                                          float sigm_10,
                                          float kwave,
                                          float km_wam) {
  using namespace detail;
  const float t2_0 = sub_f(1.0f, fbr);
  const float t2_1 = mul_f(t2_0, c_k);
  const float t2_2 = mul_f(t2_1, sigm_10);
  const float k_rat = div_f(kwave, km_wam);
  const float term2 = mul_f(t2_2, k_rat);

  const float t1_0 = mul_f(fbr, pwcap1);
  const float t1_1 = mul_f(t1_0, fac1);
  const float t1_2 = mul_f(t1_1, fac2_pow);
  const float term1 = mul_f(t1_2, fac2);

  return add_f(term2, term1);
}

// SWAN 41.51 swancom3.ftn:423,429-430,803,833 (WNDPAR, ITER=1 & IGEN=3 only) — ForcingEpoch
// frozen for fixed relative wind/current (ICUR, UX2/UY2) and spectral grid (SPCDIR).
// Precomputes DIRDIS = 0.434917 * (MAX(0., COSDIF))**0.6 per (ip, id), independent of IS and AC2.
// Note: the ELSE branch (swancom3.ftn:432) evaluates (2./PI) * COSDIF**2 (no powf).
SWG_HOST_FN void build_wndpar_dirdis_table(std::size_t n_pts,
                                           std::size_t mdc,
                                           const float* spcdir_cos,
                                           const float* spcdir_sin,
                                           const float* thetaw,
                                           float* out_dirdis) {
  for (std::size_t ip = 0; ip < n_pts; ++ip) {
    const float ctw = std::cos(thetaw[ip]);
    const float stw = std::sin(thetaw[ip]);
    for (std::size_t id = 0; id < mdc; ++id) {
      float cosdif = spcdir_cos[id] * ctw + spcdir_sin[id] * stw;
      if (cosdif < 0.0f) cosdif = 0.0f;
      out_dirdis[ip * mdc + id] = 0.434917f * std::pow(cosdif, 0.6f);
    }
  }
}

}  // namespace frozen
}  // namespace math
}  // namespace swg

#undef SWG_HOST_FN
