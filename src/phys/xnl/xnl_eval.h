// Pure single-source CPU + CUDA runtime evaluation for SWAN 41.51 XNL / WRT exact quadruplets
// (IQUAD = 51 deep, IQUAD = 52 deep + WAM depth scaling, IQUAD = 53 full finite depth).
//
// Provenance:
//   SWAN 41.51 serv_xnl4v5.ftn90:45-116    z_cmpcg   (group velocity via Hunt Padé + sinh)
//   SWAN 41.51 serv_xnl4v5.ftn90:435-501   z_steps   (spectral bandwidth dx)
//   SWAN 41.51 serv_xnl4v5.ftn90:787-870   z_wnumb   (Hunt 1979 Padé dispersion wavenumber)
//   SWAN 41.51 mod_xnl4v5.ftn90:841-1060   xnl_main  (top-level point dispatch: Q_XNL4V4 + Q_ADDTAIL + Q_DSCALE)
//   SWAN 41.51 mod_xnl4v5.ftn90:1062-1187  q_addtail (high-frequency parametric tail for XNL & DIAG)
//   SWAN 41.51 mod_xnl4v5.ftn90:2678-2827  q_dscale  (Herterich-Hasselmann / WAM depth scaling)
//   SWAN 41.51 mod_xnl4v5.ftn90:3028-3508  q_getlocus (locus lookup & 6-case symmetry transformation)
//   SWAN 41.51 mod_xnl4v5.ftn90:3509-3818  q_init    (per-depth spectral grid arrays q_k/q_dk/q_kpow/q_cg)
//   SWAN 41.51 mod_xnl4v5.ftn90:6572-6933  q_t13v4   (line integral T13 + diagonal terms along locus)
//   SWAN 41.51 mod_xnl4v5.ftn90:7308-7741  q_xnl4v4  (full Boltzmann integral over (ik1,ia1,ik3,ia3))
//   SWAN 41.51 swancom4.ftn:2805-2995      SWINTFXNL (SWAN (dir,sig) <-> XNL (sig,dir) transpose)
//
// Operation order matches pinned serial gfortran -O left-to-right IEEE-754 arithmetic via non-contracted
// swg::math::detail::{add_f,sub_f,mul_f,div_f,sqrt_f} and bit-exact glibc 2.44 strict math
// (swg::math::strict::{expf,powf} + swg::batch::bathy_sinhf -> 0 ULP CPU == CUDA == glibc 2.44).
// Compile-time mutant isolation: template<bool kMutants = false> eliminates ALL mutant branches when false.
// Zero STL, zero allocation, zero I/O, zero exceptions, zero virtuals, zero static locals, zero bare double.
#pragma once
#include <cstdint>

#include "batch/batch_bathy.h"
#include "core/fn.h"
#include "math/bits.h"
#include "math/strict.h"
#include "phys/xnl/xnl_types.h"

namespace swg {
namespace phys {
namespace xnl {

namespace eval_detail {

SWG_FN real abs_f(real x) {
  return math::detail::u32_to_f32(math::detail::f32_to_u32(x) & 0x7fffffffu);
}

SWG_FN real max_f(real a, real b) { return a > b ? a : b; }
SWG_FN int32_t min_i(int32_t a, int32_t b) { return a < b ? a : b; }
SWG_FN int32_t max_i(int32_t a, int32_t b) { return a > b ? a : b; }
SWG_FN int32_t abs_i(int32_t a) { return a < 0 ? -a : a; }

// Correctly-rounded sinhf matching glibc 2.44 (0 ULP CPU == CUDA via swg::batch::bathy_sinhf).
SWG_FN real sinh_strict(real x) {
  const uint32_t ux = math::detail::f32_to_u32(x);
  const uint32_t ax = ux & 0x7fffffffu;
  if (ax > 0x7f800000u) return math::detail::u32_to_f32(math::detail::quiet_nan_u32(ux));
  if (ax > 0x42b2d4fcu) return math::detail::u32_to_f32((ux & 0x80000000u) | 0x7f800000u);
  return swg::batch::bathy_sinhf(x);
}

}  // namespace eval_detail

// =========================================================================================================
// 1. Service functions from serv_xnl4v5.ftn90 (z_wnumb, z_cmpcg, z_steps)
// =========================================================================================================

// SWAN 41.51 serv_xnl4v5.ftn90:787-870 z_wnumb (Hunt 1979 9th-order Padé approximation).
SWG_FN real xnl_z_wnumb(real w, real d, real grav) {
  using namespace math::detail;
  if (d <= real(0.0f) || w <= real(0.0f)) return real(-10.0f);
  const real omega = div_f(mul_f(w, w), grav);
  const real y = mul_f(omega, d);
  real x = y;
  if (!(y > real(15.0f))) {
    real p = add_f(real(0.00039f), mul_f(y, real(0.00011f)));
    p = add_f(real(0.00171f), mul_f(y, p));
    p = add_f(real(0.00654f), mul_f(y, p));
    p = add_f(real(0.02174f), mul_f(y, p));
    p = add_f(real(0.06320f), mul_f(y, p));
    p = add_f(real(0.16084f), mul_f(y, p));
    p = add_f(real(0.35550f), mul_f(y, p));
    p = add_f(real(0.66667f), mul_f(y, p));
    p = add_f(real(1.0f), mul_f(y, p));
    const real xx = mul_f(y, add_f(y, div_f(real(1.0f), p)));
    x = sqrt_f(xx);
  }
  return div_f(x, d);
}

// SWAN 41.51 serv_xnl4v5.ftn90:45-116 z_cmpcg.
SWG_FN real xnl_z_cmpcg(real sigma, real depth, real grav) {
  using namespace math::detail;
  const real k = xnl_z_wnumb(sigma, depth, grav);
  if (depth <= real(0.0f) || sigma <= real(0.0f)) return real(-10.0f);
  const real dk = mul_f(depth, k);
  if (dk > real(30.0f)) {
    return div_f(grav, mul_f(real(2.0f), sigma));
  }
  const real s2 = eval_detail::sinh_strict(mul_f(real(2.0f), dk));
  return mul_f(div_f(sigma, k), add_f(real(0.5f), div_f(dk, s2)));
}

// SWAN 41.51 serv_xnl4v5.ftn90:435-501 z_steps.
SWG_FN void xnl_z_steps(const real* x, real* dx, int32_t nx) {
  using namespace math::detail;
  if (nx < 1) return;
  if (nx == 1) {
    dx[0] = real(0.0f);
    return;
  }
  for (int32_t ix = 1; ix < nx - 1; ++ix) {
    dx[ix] = mul_f(real(0.5f), sub_f(x[ix + 1], x[ix - 1]));
  }
  if (nx >= 4) {
    dx[0] = div_f(mul_f(dx[1], dx[1]), dx[2]);
    dx[nx - 1] = div_f(mul_f(dx[nx - 2], dx[nx - 2]), dx[nx - 3]);
  } else {
    dx[0] = dx[1];
    dx[nx - 1] = dx[nx - 2];
  }
}

// =========================================================================================================
// 2. Per-depth Q_INIT spectral grid initialization (mod_xnl4v5.ftn90:3509-3818)
//    Runs identically on host or device (zero allocation; caller supplies flat arrays).
// =========================================================================================================
SWG_FN void xnl_q_init_arrays(const XnlConfig& cfg, int32_t nkq, int32_t naq, real sigma0, real sigma_last,
                              real depth, real* q_f, real* q_df, real* q_sig, real* q_dsig, real* q_k,
                              real* q_dk, real* q_kpow, real* q_cg, real* q_xk, real* q_sk, real* q_a,
                              real* q_ad, XnlSpectralView* out) {
  using namespace math::detail;
  if (!xnl_config_admissible(cfg)) return;
  const real four_pih = mul_f(real(4.0f), cfg.pih);
  const real fqmin = div_f(sigma0, four_pih);
  const real fqmax = div_f(sigma_last, four_pih);
  const real qk_tail = div_f(sub_f(cfg.qf_tail, real(2.0f)), real(2.0f));
  const real sk_max = real(500.0f);
  const real wk_max = add_f(static_cast<real>(nkq), real(0.9999f));

  // mod_xnl4v5.ftn90:3642 q_ffac = (fqmax/fqmin)**real(1./(nkq-1.))
  const real exp_inv = div_f(real(1.0f), sub_f(static_cast<real>(nkq), real(1.0f)));
  const real q_ffac = math::strict::powf(div_f(fqmax, fqmin), exp_inv);

  real ff = fqmin;
  for (int32_t ik = 0; ik < nkq; ++ik) {
    q_f[ik] = ff;
    // mod_xnl4v5.ftn90:3653 q_sig(ikq) = ff * 4. * pih (left-to-right: (ff * 4.) * pih)
    q_sig[ik] = mul_f(mul_f(ff, real(4.0f)), cfg.pih);
    q_k[ik] = xnl_z_wnumb(q_sig[ik], depth, cfg.q_grav);
    q_kpow[ik] = math::strict::powf(div_f(q_k[0], q_k[ik]), real(7.5f));
    ff = mul_f(ff, q_ffac);
    q_cg[ik] = xnl_z_cmpcg(q_sig[ik], depth, cfg.q_grav);
  }

  // Extended k-array q_xk(0:nkq), q_sk(0:nkq) (mod_xnl4v5.ftn90:3672-3684)
  if (q_xk && q_sk) {
    q_xk[0] = real(0.0f);
    q_sk[0] = q_k[0];
    for (int32_t ik = 1; ik < nkq; ++ik) {
      q_xk[ik] = q_k[ik - 1];
      q_sk[ik] = sub_f(q_k[ik], q_k[ik - 1]);
    }
    q_xk[nkq] = q_k[nkq - 1];
    q_sk[nkq] = sk_max;
  }

  const real kqmin = q_k[0];
  const real kqmax = q_k[nkq - 1];
  const real q_kfac = math::strict::powf(div_f(kqmax, kqmin), div_f(real(1.0f), static_cast<real>(nkq - 1)));

  xnl_z_steps(q_f, q_df, nkq);
  xnl_z_steps(q_sig, q_dsig, nkq);
  xnl_z_steps(q_k, q_dk, nkq);

  int32_t iaref = 1, iaq1 = 1, iaq2 = naq, iag1 = 1, iag2 = naq / 2 + 1;
  if (cfg.iq_grid == 1 || cfg.iq_grid == 2) {
    iaref = (naq / 2) + 1;
    iag1 = iaref;
    iag2 = naq;
    iaq1 = (cfg.iq_grid == 1) ? iaref : 1;
    iaq2 = naq;
  } else {
    iaref = 1;
    iaq1 = 1;
    iaq2 = naq;
    iag1 = 1;
    iag2 = naq / 2 + 1;
  }
  const int32_t iamax = iag2 - iag1 + 1;

  // mod_xnl4v5.ftn90:3751-3766
  const real q_sector = mul_f(real(0.5f), add_f(eval_detail::abs_f(cfg.q_dird1), eval_detail::abs_f(cfg.q_dird2)));
  real q_deltad = real(0.0f);
  real q_ang1 = real(0.0f);
  real q_ang2 = real(0.0f);
  real q_delta = real(0.0f);
  if (cfg.iq_grid == 1 || cfg.iq_grid == 2) {
    q_deltad = div_f(mul_f(real(2.0f), q_sector), sub_f(static_cast<real>(naq), real(1.0f)));
    q_ang1 = -q_sector;
    q_ang2 = q_sector;
    q_delta = mul_f(q_deltad, cfg.dera);
  } else {
    q_deltad = div_f(real(360.0f), static_cast<real>(naq));
    q_ang1 = real(0.0f);
    q_delta = mul_f(q_deltad, cfg.dera);
    q_ang2 = sub_f(real(360.0f), q_delta);
  }
  // mod_xnl4v5.ftn90:3766 ncirc = 2.00001*2.*pih/q_delta (truncated to integer)
  const int32_t ncirc = static_cast<int32_t>(div_f(mul_f(mul_f(real(2.00001f), real(2.0f)), cfg.pih), q_delta));

  for (int32_t ia = 0; ia < naq; ++ia) {
    q_ad[ia] = add_f(q_ang1, mul_f(q_deltad, static_cast<real>(ia)));
    q_a[ia] = mul_f(q_ad[ia], cfg.dera);
  }

  out->nkq = nkq;
  out->naq = naq;
  out->mkq = (cfg.iq_geom == 0) ? (nkq * (nkq + 1) / 2) : nkq;
  out->maq = naq / 2 + 1;
  out->klocus = cfg.klocus;
  out->iaref = iaref;
  out->iaq1 = iaq1;
  out->iaq2 = iaq2;
  out->iag1 = iag1;
  out->iag2 = iag2;
  out->iamax = iamax;
  out->ncirc = ncirc;
  out->q_depth = depth;
  out->fqmin = fqmin;
  out->fqmax = fqmax;
  out->kqmin = kqmin;
  out->kqmax = kqmax;
  out->q_ffac = q_ffac;
  out->q_kfac = q_kfac;
  out->q_ang1 = q_ang1;
  out->q_ang2 = q_ang2;
  out->q_deltad = q_deltad;
  out->q_delta = q_delta;
  out->qk_tail = qk_tail;
  out->wk_max = wk_max;
  out->sk_max = sk_max;
  out->q_f = q_f;
  out->q_df = q_df;
  out->q_sig = q_sig;
  out->q_dsig = q_dsig;
  out->q_k = q_k;
  out->q_dk = q_dk;
  out->q_kpow = q_kpow;
  out->q_cg = q_cg;
  out->q_xk = q_xk;
  out->q_sk = q_sk;
  out->q_a = q_a;
  out->q_ad = q_ad;
}

// =========================================================================================================
// 3. Q_DSCALE — Herterich-Hasselmann / WAM depth scaling (mod_xnl4v5.ftn90:2678-2827)
//    aspec layout: column-major Fortran (isig, iang) -> aspec[iang * nsig + isig].
// =========================================================================================================
template <bool kMutants = false>
SWG_FN real xnl_q_dscale(const real* aspec, const real* sigma, const real* angle, int32_t nsig, int32_t nang,
                         real depth, real grav, real* dsigma_scratch, uint32_t* events,
                         int32_t mutant = kXnlMutNone) {
  using namespace math::detail;
  xnl_z_steps(sigma, dsigma_scratch, nsig);
  const real delta = sub_f(angle[1], angle[0]);
  real sum0 = real(0.0f);
  real sumk = real(0.0f);

  for (int32_t isig = 0; isig < nsig; ++isig) {
    const real w = sigma[isig];
    const real kk = xnl_z_wnumb(w, depth, grav);
    const real sqkk = sqrt_f(kk);
    const real dsig = dsigma_scratch[isig];
    for (int32_t iang = 0; iang < nang; ++iang) {
      // mod_xnl4v5.ftn90:2803-2805 left-to-right: n(isig,iang)*dsigma(isig)*delta; 1./sqkk*dnn
      const real dnn = mul_f(mul_f(aspec[iang * nsig + isig], dsig), delta);
      sum0 = add_f(sum0, dnn);
      sumk = add_f(sumk, mul_f(div_f(real(1.0f), sqkk), dnn));
    }
  }

  if (events) *events |= kXnlEvDscaleRan;
  if (sum0 > real(0.0f)) {
    const real r = div_f(sum0, sumk);
    const real kms = mul_f(r, r);
    const real kd = eval_detail::max_f(real(0.5f), mul_f(mul_f(real(0.75f), kms), depth));
    real c55 = real(5.5f);
    if constexpr (kMutants) {
      if (mutant == kXnlMutWrtBiasDscale) c55 = real(5.0f);
    }
    const real c56 = div_f(real(5.0f), real(6.0f));
    const real c54 = div_f(real(-5.0f), real(4.0f));
    // mod_xnl4v5.ftn90:2815: 1 + 5.5/kd * (1. - 5./6.*kd) * exp(-5./4.*kd)
    return add_f(real(1.0f),
                 mul_f(mul_f(div_f(c55, kd), sub_f(real(1.0f), mul_f(c56, kd))),
                       math::strict::expf(mul_f(c54, kd))));
  }
  if (events) *events |= kXnlEvDscaleZeroE;
  return real(1.0f);
}

// =========================================================================================================
// 4. Q_ADDTAIL — High-frequency parametric tail for XNL and DIAG (mod_xnl4v5.ftn90:1062-1187)
//    xnl/diag layout: column-major Fortran (isig, ia) -> arr[ia * nsig + isig].
// =========================================================================================================
template <bool kMutants = false>
SWG_FN void xnl_q_addtail(real* xnl, real* diag, const real* q_sig, int32_t nsig, int32_t na, real ff_tail,
                          real pf_tail, uint32_t* events, int32_t mutant = kXnlMutNone) {
  using namespace math::detail;
  if constexpr (kMutants) {
    if (mutant == kXnlMutWrtSkipAddTail) return;
  }
  if (nsig <= 0 || na <= 0) return;

  const real sig_tail = mul_f(ff_tail, q_sig[nsig - 1]);
  int32_t isig_tail = 0;  // 0-based
  for (int32_t isig = 0; isig < nsig; ++isig) {
    if (q_sig[isig] < sig_tail) isig_tail = isig;
  }

  real x_tail = sub_f(add_f(real(11.0f), mul_f(real(3.0f), pf_tail)), real(1.0f));
  const real d_tail = sub_f(add_f(real(12.0f), mul_f(real(2.0f), pf_tail)), real(1.0f));
  if constexpr (kMutants) {
    if (mutant == kXnlMutWrtBiasTailExp) x_tail = add_f(x_tail, real(0.5f));
  }

  const real sig_ref = q_sig[isig_tail];
  for (int32_t isig = isig_tail; isig < nsig; ++isig) {
    const real ratio = div_f(q_sig[isig], sig_ref);
    const real xt = math::strict::powf(ratio, x_tail);
    const real dt = math::strict::powf(ratio, d_tail);
    for (int32_t ia = 0; ia < na; ++ia) {
      xnl[ia * nsig + isig] = mul_f(xnl[ia * nsig + isig_tail], xt);
      if (diag) diag[ia * nsig + isig] = mul_f(diag[ia * nsig + isig_tail], dt);
    }
  }
  if (events) *events |= kXnlEvAddTailRan;
}

// =========================================================================================================
// 5. Fused Q_GETLOCUS + Q_T13V4 — Single (ik1, ia1, ik3, ia3) pair line integral in pure registers!
//    Provenance: mod_xnl4v5.ftn90:3028-3508 (q_getlocus) + 6572-6933 (q_t13v4).
//    Inputs ik1, ia1, ik3, ia3 are 1-based Fortran indices!
//    nspec layout: column-major Fortran (ik, ia) -> nspec[(ia - 1) * nkq + (ik - 1)].
// =========================================================================================================
SWG_FN void xnl_t13v4_pair(const XnlConfig& cfg, const XnlSpectralView& sp, const XnlTableView& tab,
                           const real* nspec, int32_t ik1, int32_t ia1, int32_t ik3, int32_t ia3,
                           real* t13_out, real* diagk1_out, real* diagk3_out, uint32_t* events) {
  using namespace math::detail;
  if (!xnl_config_admissible(cfg)) {
    if (events) *events |= kXnlEvUnsupported;
    return;
  }
  real t13 = real(0.0f);
  real diagk1 = real(0.0f);
  real diagk3 = real(0.0f);

  if (ik1 == ik3 && ia1 == ia3) {
    *t13_out = t13;
    *diagk1_out = diagk1;
    *diagk3_out = diagk3;
    return;
  }

  const int32_t nkq = sp.nkq;
  const int32_t naq = sp.naq;
  const int32_t iaref = sp.iaref;
  const int32_t imirror = 2 - cfg.iq_interp;

  int32_t it1 = ia1;
  int32_t it3 = ia3;
  const int32_t ikmin = eval_detail::min_i(ik1, ik3);
  const int32_t ikdif = eval_detail::abs_i(ik1 - ik3);
  const int32_t jk1 = (cfg.iq_geom == 0) ? ikmin : 1;
  const int32_t jk3 = (cfg.iq_geom == 0) ? eval_detail::max_i(ik1, ik3) : (ikdif + 1);

  int32_t itmin = eval_detail::min_i(it1, it3);
  int32_t iadif = eval_detail::abs_i(it1 - it3);
  if (cfg.iq_grid == 3) {
    const int32_t nhalf = naq / 2;
    if (iadif > nhalf) {
      if (it1 > nhalf) it1 -= naq;
      if (it3 > nhalf) it3 -= naq;
    }
    itmin = eval_detail::min_i(it1, it3);
    iadif = (naq - eval_detail::abs_i(naq - 2 * eval_detail::abs_i(it1 - it3))) / 2;
  }

  const int32_t amem = iadif + 1;
  const int32_t kmem = (cfg.iq_geom == 0)
                           ? ((jk3 - jk1 + 1) - (jk1 - 2 * nkq - 2) * (jk1 - 1) / 2)
                           : (ikdif + 1);

  if (amem < 1 || amem > sp.iamax || kmem < 1 || kmem > tab.mkq || amem > tab.maq) {
    if (events) *events |= kXnlEvAddrBounds;
    *t13_out = real(0.0f);
    *diagk1_out = real(0.0f);
    *diagk3_out = real(0.0f);
    return;
  }

  const int32_t slot = (kmem - 1) * tab.maq + (amem - 1);
  const int32_t nloc = tab.quad_nloc[slot];
  if (nloc <= 0) {
    if (events) *events |= kXnlEvLocusZero;
    *t13_out = real(0.0f);
    *diagk1_out = real(0.0f);
    *diagk3_out = real(0.0f);
    return;
  }

  const int32_t kdif = (cfg.iq_geom == 0) ? 0 : (ikmin - 1);
  real zz_scale = real(1.0f);
  if (cfg.iq_geom != 0) {
    const real lambda = math::strict::powf(sp.q_kfac, static_cast<real>(ikmin - 1));
    const real j_lambda = div_f(real(1.0f), sqrt_f(lambda));
    const real l2 = mul_f(lambda, lambda);
    const real c_lambda = mul_f(mul_f(l2, l2), l2);
    zz_scale = div_f(mul_f(lambda, c_lambda), j_lambda);
  }

  // Classify 6 symmetry transformation cases (mod_xnl4v5.ftn90:3304-3409).
  int32_t itrans = 0;
  int32_t ibeta = 0;
  if (ik3 > ik1 && it3 >= it1) {
    itrans = 1;
    ibeta = itmin - iaref;
  } else if (ik3 > ik1 && it3 < it1) {
    itrans = 2;
    ibeta = static_cast<int32_t>(add_f(div_f(sp.q_ad[ia1 - 1], sp.q_deltad), real(0.01f)));
  } else if (ik1 > ik3 && it3 >= it1) {
    itrans = 3;
    ibeta = static_cast<int32_t>(add_f(div_f(sp.q_ad[ia3 - 1], sp.q_deltad), real(0.01f)));
  } else if (ik1 > ik3 && it1 > it3) {
    itrans = 4;
    ibeta = itmin - iaref;
  } else if (ik1 == ik3 && it3 > it1) {
    itrans = 5;
    ibeta = itmin - iaref;
  } else if (ik1 == ik3 && it1 > it3) {
    itrans = 6;
    ibeta = static_cast<int32_t>(add_f(div_f(sp.q_ad[ia1 - 1], sp.q_deltad), real(0.01f)));
  }

  const real qn1 = nspec[(ia1 - 1) * nkq + (ik1 - 1)];
  const real qn3 = nspec[(ia3 - 1) * nkq + (ik3 - 1)];
  const real qn13p = mul_f(qn1, qn3);
  const real qn13d = sub_f(qn3, qn1);

  const int32_t base = slot * tab.klocus;
  const int32_t two_iaref = 2 * iaref;

  if (cfg.iq_interp == 2) {
    // Nearest-bin interpolation branch (mod_xnl4v5.ftn90:6763-6801)
    for (int32_t il = 0; il < nloc; ++il) {
      const int32_t idx = base + il;
      const int32_t rik2 = tab.quad_ik2[idx];
      const int32_t ria2 = tab.quad_ia2[idx];
      const int32_t rik4 = tab.quad_ik4[idx];
      const int32_t ria4 = tab.quad_ia4[idx];
      int32_t tik2 = 0, tia2 = 0, tik4 = 0, tia4 = 0;
      if (itrans == 1 || itrans == 5) {
        tik2 = kdif + rik2;
        tik4 = kdif + rik4;
        tia2 = ria2 + ibeta;
        tia4 = ria4 + ibeta;
      } else if (itrans == 2) {
        tik2 = kdif + rik2;
        tik4 = kdif + rik4;
        tia2 = ibeta + two_iaref - ria2 - imirror;
        tia4 = ibeta + two_iaref - ria4 - imirror;
      } else if (itrans == 3) {
        tik2 = kdif + rik4;
        tik4 = kdif + rik2;
        tia2 = ibeta + two_iaref - ria4 - imirror;
        tia4 = ibeta + two_iaref - ria2 - imirror;
      } else if (itrans == 4) {
        tik2 = kdif + rik4;
        tik4 = kdif + rik2;
        tia2 = ibeta + ria4;
        tia4 = ibeta + ria2;
      } else {
        tik2 = kdif + rik4;
        tik4 = kdif + rik2;
        tia2 = ibeta + two_iaref - ria2 - imirror;
        tia4 = ibeta + two_iaref - ria4 - imirror;
      }
      const int32_t ja2 = xnl_fortran_mod(tia2 - 1 + naq, naq) + 1;
      const int32_t ja4 = xnl_fortran_mod(tia4 - 1 + naq, naq) + 1;
      if (tik2 < 1 || tik2 > nkq || tik4 < 1 || tik4 > nkq || ja2 < 1 || ja2 > naq || ja4 < 1 || ja4 > naq) {
        if (events) *events |= kXnlEvAddrBounds;
        continue;
      }
      const real t2 = tab.quad_t2[idx];
      const real t4 = tab.quad_t4[idx];
      const real qn2 = mul_f(nspec[(ja2 - 1) * nkq + (tik2 - 1)], t2);
      const real qn4 = mul_f(nspec[(ja4 - 1) * nkq + (tik4 - 1)], t4);
      const real nprod = add_f(mul_f(qn13p, sub_f(qn4, qn2)), mul_f(mul_f(qn2, qn4), qn13d));
      const real rterm = (cfg.iq_geom == 0) ? tab.quad_zz[idx] : mul_f(zz_scale, tab.quad_zz[idx]);
      t13 = add_f(t13, mul_f(nprod, rterm));
      const real qd1 = add_f(mul_f(qn3, sub_f(qn4, qn2)), mul_f(mul_f(qn2, qn4), qn3));
      const real qd3 = sub_f(mul_f(qn1, sub_f(qn4, qn2)), mul_f(mul_f(qn2, qn4), qn1));
      diagk1 = add_f(diagk1, mul_f(qd1, rterm));
      diagk3 = add_f(diagk3, mul_f(qd3, rterm));
    }
  } else {
    // Bilinear interpolation branch (SWAN default iq_interp == 1, mod_xnl4v5.ftn90:6805-6915)
    const bool swap_w = (itrans == 2 || itrans == 3 || itrans == 6);
    for (int32_t il = 0; il < nloc; ++il) {
      const int32_t idx = base + il;
      const int32_t rik2 = tab.quad_ik2[idx];
      const int32_t ria2 = tab.quad_ia2[idx];
      const int32_t rik4 = tab.quad_ik4[idx];
      const int32_t ria4 = tab.quad_ia4[idx];
      int32_t tik2 = 0, tia2 = 0, tik4 = 0, tia4 = 0;
      if (itrans == 1 || itrans == 5) {
        tik2 = kdif + rik2;
        tik4 = kdif + rik4;
        tia2 = ria2 + ibeta;
        tia4 = ria4 + ibeta;
      } else if (itrans == 2) {
        tik2 = kdif + rik2;
        tik4 = kdif + rik4;
        tia2 = ibeta + two_iaref - ria2 - imirror;
        tia4 = ibeta + two_iaref - ria4 - imirror;
      } else if (itrans == 3) {
        tik2 = kdif + rik4;
        tik4 = kdif + rik2;
        tia2 = ibeta + two_iaref - ria4 - imirror;
        tia4 = ibeta + two_iaref - ria2 - imirror;
      } else if (itrans == 4) {
        tik2 = kdif + rik4;
        tik4 = kdif + rik2;
        tia2 = ibeta + ria4;
        tia4 = ibeta + ria2;
      } else {
        tik2 = kdif + rik4;
        tik4 = kdif + rik2;
        tia2 = ibeta + two_iaref - ria2 - imirror;
        tia4 = ibeta + two_iaref - ria4 - imirror;
      }

      const int32_t jk2 = tik2;
      const int32_t jk2p = eval_detail::min_i(jk2 + 1, nkq);
      int32_t ja2 = xnl_fortran_mod(tia2 - 1 + naq, naq) + 1;
      int32_t ja2p = xnl_fortran_mod(tia2 + naq, naq) + 1;
      if (cfg.iq_grid < 3) {
        ja2 = eval_detail::min_i(eval_detail::max_i(ja2, 1), naq);
        ja2p = eval_detail::min_i(eval_detail::max_i(ja2p, 1), naq);
      }

      const int32_t jk4 = tik4;
      const int32_t jk4p = eval_detail::min_i(jk4 + 1, nkq);
      int32_t ja4 = xnl_fortran_mod(tia4 - 1 + naq, naq) + 1;
      int32_t ja4p = xnl_fortran_mod(tia4 + naq, naq) + 1;
      if (cfg.iq_grid < 3) {
        ja4 = eval_detail::min_i(eval_detail::max_i(ja4, 1), naq);
        ja4p = eval_detail::min_i(eval_detail::max_i(ja4p, 1), naq);
      }

      if (jk2 < 1 || jk2 > nkq || jk4 < 1 || jk4 > nkq ||
          ja2 < 1 || ja2 > naq || ja2p < 1 || ja2p > naq ||
          ja4 < 1 || ja4 > naq || ja4p < 1 || ja4p > naq) {
        if (events) *events |= kXnlEvAddrBounds;
        continue;
      }

      const real w1k2 = swap_w ? tab.quad_w3k2[idx] : tab.quad_w1k2[idx];
      const real w2k2 = swap_w ? tab.quad_w4k2[idx] : tab.quad_w2k2[idx];
      const real w3k2 = swap_w ? tab.quad_w1k2[idx] : tab.quad_w3k2[idx];
      const real w4k2 = swap_w ? tab.quad_w2k2[idx] : tab.quad_w4k2[idx];

      const real w1k4 = swap_w ? tab.quad_w3k4[idx] : tab.quad_w1k4[idx];
      const real w2k4 = swap_w ? tab.quad_w4k4[idx] : tab.quad_w2k4[idx];
      const real w3k4 = swap_w ? tab.quad_w1k4[idx] : tab.quad_w3k4[idx];
      const real w4k4 = swap_w ? tab.quad_w2k4[idx] : tab.quad_w4k4[idx];

      const real t2 = tab.quad_t2[idx];
      const real t4 = tab.quad_t4[idx];

      // mod_xnl4v5.ftn90:6838-6839 & 6867-6868 left-to-right sum
      const real s2 = add_f(add_f(add_f(mul_f(w1k2, nspec[(ja2 - 1) * nkq + (jk2 - 1)]),
                                        mul_f(w2k2, nspec[(ja2 - 1) * nkq + (jk2p - 1)])),
                                  mul_f(w3k2, nspec[(ja2p - 1) * nkq + (jk2 - 1)])),
                            mul_f(w4k2, nspec[(ja2p - 1) * nkq + (jk2p - 1)]));
      const real qn2 = mul_f(s2, t2);

      const real s4 = add_f(add_f(add_f(mul_f(w1k4, nspec[(ja4 - 1) * nkq + (jk4 - 1)]),
                                        mul_f(w2k4, nspec[(ja4 - 1) * nkq + (jk4p - 1)])),
                                  mul_f(w3k4, nspec[(ja4p - 1) * nkq + (jk4 - 1)])),
                            mul_f(w4k4, nspec[(ja4p - 1) * nkq + (jk4p - 1)]));
      const real qn4 = mul_f(s4, t4);

      const real nprod = add_f(mul_f(qn13p, sub_f(qn4, qn2)), mul_f(mul_f(qn2, qn4), qn13d));
      const real rterm = (cfg.iq_geom == 0) ? tab.quad_zz[idx] : mul_f(zz_scale, tab.quad_zz[idx]);
      t13 = add_f(t13, mul_f(rterm, nprod));

      const real qd1 = sub_f(mul_f(qn3, sub_f(qn4, qn2)), mul_f(qn2, qn4));
      const real qd3 = add_f(mul_f(qn1, sub_f(qn4, qn2)), mul_f(qn2, qn4));
      diagk1 = add_f(diagk1, mul_f(qd1, rterm));
      diagk3 = add_f(diagk3, mul_f(qd3, rterm));
    }
  }

  *t13_out = t13;
  *diagk1_out = diagk1;
  *diagk3_out = diagk3;
}

// =========================================================================================================
// 6. Stage-1 & Stage-2 exact-order parallel building blocks (shared by CPU & CUDA!)
//    Guarantees ZERO atomics, ZERO race hazards, and EXACT 0-bit-diff vs serial Fortran loop order!
// =========================================================================================================

// Evaluate one pair p from XnlPairScheduleView: applies exact Fortran filter (a_dif, k_rat, qn1/qn3 < qn_min),
// computes Q_T13V4, scales by q_scale and (iq_sym==1 ? 2. : 1.), and writes outputs + active mask.
template <bool kMutants = false>
SWG_FN void xnl_eval_pair_stage1(const XnlConfig& cfg, const XnlSpectralView& sp, const XnlTableView& tab,
                                 const XnlPairScheduleView& sched, const real* nspec, real qn_max,
                                 real q_scale, int32_t pair_idx, real* pair_t13, real* pair_d1,
                                 real* pair_d3, uint8_t* pair_active, uint32_t* events) {
  using namespace math::detail;
  if (!xnl_config_admissible(cfg)) {
    if (events) *events |= kXnlEvUnsupported;
    return;
  }
  const int32_t ik1 = static_cast<int32_t>(sched.pair_ik1[pair_idx]);
  const int32_t ia1 = static_cast<int32_t>(sched.pair_ia1[pair_idx]);
  const int32_t ik3 = static_cast<int32_t>(sched.pair_ik3[pair_idx]);
  const int32_t ia3 = static_cast<int32_t>(sched.pair_ia3[pair_idx]);

  const int32_t nkq = sp.nkq;
  const real qn1 = nspec[(ia1 - 1) * nkq + (ik1 - 1)];
  const real qn3 = nspec[(ia3 - 1) * nkq + (ik3 - 1)];

  int32_t iq_filt = cfg.iq_filt;
  if constexpr (kMutants) {
    if (cfg.mutant == kXnlMutWrtDisableFilt) iq_filt = 0;
  }

  // Exact mod_xnl4v5.ftn90:7586-7617 filter predicate
  const real a_dif = sub_f(real(180.0f),
                           eval_detail::abs_f(sub_f(real(180.0f),
                                                    eval_detail::abs_f(sub_f(sp.q_ad[ia1 - 1], sp.q_ad[ia3 - 1])))));
  const real k_rat = eval_detail::max_f(div_f(sp.q_k[ik1 - 1], sp.q_k[ik3 - 1]),
                                        div_f(sp.q_k[ik3 - 1], sp.q_k[ik1 - 1]));
  const real qn_min = mul_f(mul_f(cfg.qf_frac, qn_max), sp.q_kpow[ik3 - 1]);

  const bool pass = (iq_filt == 0) ||
                    (!(a_dif > cfg.qf_dmax) && !(k_rat > cfg.qf_krat) && !(qn1 < qn_min && qn3 < qn_min));
  if (!pass) {
    pair_active[pair_idx] = 0u;
    pair_t13[pair_idx] = real(0.0f);
    pair_d1[pair_idx] = real(0.0f);
    pair_d3[pair_idx] = real(0.0f);
    return;
  }

  real t13 = real(0.0f), d1 = real(0.0f), d3 = real(0.0f);
  xnl_t13v4_pair(cfg, sp, tab, nspec, ik1, ia1, ik3, ia3, &t13, &d1, &d3, events);

  t13 = mul_f(t13, q_scale);
  d1 = mul_f(d1, q_scale);
  d3 = mul_f(d3, q_scale);

  bool apply_sym2 = (cfg.iq_sym == 1);
  if constexpr (kMutants) {
    if (cfg.mutant == kXnlMutWrtDropSym2) apply_sym2 = false;
  }
  if (apply_sym2) {
    t13 = mul_f(real(2.0f), t13);
    d1 = mul_f(real(2.0f), d1);
    d3 = mul_f(real(2.0f), d3);
  }

  pair_t13[pair_idx] = t13;
  pair_d1[pair_idx] = d1;
  pair_d3[pair_idx] = d3;
  pair_active[pair_idx] = 1u;
}

// Reduce one spectral bin b = (ia - 1) * nkq + (ik - 1) in EXACT Fortran lexicographical order!
// Zero atomics, 100% deterministic, bit-identical to serial mod_xnl4v5.ftn90:7569-7734!
template <bool kMutants = false>
SWG_FN void xnl_reduce_bin_stage2(const XnlConfig& cfg, const XnlSpectralView& sp, const XnlPairScheduleView& sched,
                                  const real* cg_sig, const real* pair_t13, const real* pair_d1,
                                  const real* pair_d3, const uint8_t* pair_active, int32_t bin_idx,
                                  real* xnl_out, real* diag_out) {
  using namespace math::detail;
  if (!xnl_config_admissible(cfg)) return;
  const int32_t nkq = sp.nkq;
  const int32_t naq = sp.naq;
  const int32_t ik = (bin_idx % nkq) + 1;
  const int32_t ia = (bin_idx / nkq) + 1;

  // For symmetric sector (iq_grid == 1), bins with ia < iaref mirror (ik, naq + 1 - ia) (mod_xnl4v5:7714-7722).
  const int32_t src_ia = (cfg.iq_grid == 1 && ia < sp.iaref) ? (naq + 1 - ia) : ia;
  const int32_t src_bin = (src_ia - 1) * nkq + (ik - 1);

  const int32_t beg = sched.bin_offset[src_bin];
  const int32_t end = sched.bin_offset[src_bin + 1];

  real acc_x = real(0.0f);
  real acc_d = real(0.0f);
  const real q_delta = sp.q_delta;

  for (int32_t u = beg; u < end; ++u) {
    const uint32_t code = sched.bin_upd_code[u];
    const int32_t p = static_cast<int32_t>(code >> 1);
    if (pair_active[p] == 0u) continue;
    const bool is_minus = (code & 1u) != 0u;
    if (!is_minus) {
      const int32_t ik3 = static_cast<int32_t>(sched.pair_ik3[p]);
      // mod_xnl4v5.ftn90:7677 & 7682 left-to-right: ((t13 * q_k(ik3)) * q_delta) * q_dk(ik3)
      const real dx = mul_f(mul_f(mul_f(pair_t13[p], sp.q_k[ik3 - 1]), q_delta), sp.q_dk[ik3 - 1]);
      const real dd = mul_f(mul_f(mul_f(pair_d1[p], sp.q_k[ik3 - 1]), q_delta), sp.q_dk[ik3 - 1]);
      acc_x = add_f(acc_x, dx);
      acc_d = add_f(acc_d, dd);
    } else {
      const int32_t ik1 = static_cast<int32_t>(sched.pair_ik1[p]);
      const real dx = mul_f(mul_f(mul_f(pair_t13[p], sp.q_k[ik1 - 1]), q_delta), sp.q_dk[ik1 - 1]);
      const real dd = mul_f(mul_f(mul_f(pair_d3[p], sp.q_k[ik1 - 1]), q_delta), sp.q_dk[ik1 - 1]);
      if constexpr (kMutants) {
        if (cfg.mutant == kXnlMutWrtFlipConsSign) {
          acc_x = add_f(acc_x, dx);
        } else {
          acc_x = sub_f(acc_x, dx);
        }
      } else {
        acc_x = sub_f(acc_x, dx);
      }
      acc_d = sub_f(acc_d, dd);
    }
  }

  // Convert transfer from (kx, ky) grid to (sigma, theta) grid (mod_xnl4v5.ftn90:7729-7734)
  const real jacobian = div_f(sp.q_k[ik - 1], cg_sig[ik - 1]);
  xnl_out[bin_idx] = mul_f(acc_x, jacobian);
  if (diag_out) diag_out[bin_idx] = acc_d;
}

// =========================================================================================================
// 7. Complete single-point serial XNL_MAIN evaluation (mod_xnl4v5.ftn90:841-1060 + 7308-7741)
//    Runs identically on CPU or inside a single GPU thread (zero dynamic allocation).
//    Inputs/outputs use XNL layout: column-major Fortran (isig, idir) -> arr[idir * nsig + isig].
//    Caller provides nspec_scratch[nsig * ndir], cg_scratch[nsig], dsigma_scratch[nsig].
// =========================================================================================================
template <bool kMutants = false>
SWG_FN uint32_t xnl_main_point_serial(const XnlConfig& cfg, const XnlSpectralView& sp, const XnlTableView& tab,
                                      const real* aspec, const real* sigma, const real* angle, real depth,
                                      real q_scale, real* nspec_scratch, real* cg_scratch, real* dsigma_scratch,
                                      real* xnl_out, real* diag_out) {
  using namespace math::detail;
  // L0314 DECISION: refuse iq_search != 0 & invalid iquad/iq_grid fail-closed BEFORE writing any output!
  if (!xnl_config_admissible(cfg)) return kXnlEvUnsupported;

  const int32_t nkq = sp.nkq;
  const int32_t naq = sp.naq;
  const int32_t nbins = nkq * naq;
  uint32_t events = kXnlEvNone;

  for (int32_t i = 0; i < nbins; ++i) {
    xnl_out[i] = real(0.0f);
    if (diag_out) diag_out[i] = real(0.0f);
  }

  const real eff_depth = (cfg.iquad == 1 || cfg.iquad == 2) ? cfg.q_maxdepth : depth;
  if (eff_depth < cfg.q_mindepth) {
    return kXnlEvDepthTooShallow;
  }

  if (cfg.iquad == 1) events |= kXnlEvWrt51Ran;
  else if (cfg.iquad == 2) events |= kXnlEvWrt52Ran;
  else events |= kXnlEvWrt53Ran;

  // mod_xnl4v5.ftn90:7542-7547 convert A(sigma,theta) -> N(kx,ky) using input sigma & eff_depth
  real qn_max = real(-1.0e38f);
  for (int32_t ik = 0; ik < nkq; ++ik) {
    cg_scratch[ik] = xnl_z_cmpcg(sigma[ik], eff_depth, cfg.q_grav);
    for (int32_t ia = 0; ia < naq; ++ia) {
      const int32_t b = ia * nkq + ik;
      // Exact left-to-right: (aspec / q_k) * cg
      const real nv = mul_f(div_f(aspec[b], sp.q_k[ik]), cg_scratch[ik]);
      nspec_scratch[b] = nv;
      if (ik == 0 && ia == 0) qn_max = nv;
      else if (nv > qn_max) qn_max = nv;
    }
  }

  int32_t iq_filt = cfg.iq_filt;
  if constexpr (kMutants) {
    if (cfg.mutant == kXnlMutWrtDisableFilt) iq_filt = 0;
  }
  bool apply_sym2 = (cfg.iq_sym == 1);
  if constexpr (kMutants) {
    if (cfg.mutant == kXnlMutWrtDropSym2) apply_sym2 = false;
  }

  // mod_xnl4v5.ftn90:7569-7694 main 4-nested loop
  for (int32_t ik1 = 1; ik1 <= nkq; ++ik1) {
    const int32_t jk3 = (cfg.iq_sym == 0) ? 1 : ik1;
    for (int32_t ia1 = sp.iaq1; ia1 <= sp.iaq2; ++ia1) {
      const real qn1 = nspec_scratch[(ia1 - 1) * nkq + (ik1 - 1)];
      for (int32_t ik3 = jk3; ik3 <= nkq; ++ik3) {
        const real k_rat = eval_detail::max_f(div_f(sp.q_k[ik1 - 1], sp.q_k[ik3 - 1]),
                                              div_f(sp.q_k[ik3 - 1], sp.q_k[ik1 - 1]));
        const real qn_min = mul_f(mul_f(cfg.qf_frac, qn_max), sp.q_kpow[ik3 - 1]);
        for (int32_t ia3 = 1; ia3 <= naq; ++ia3) {
          const real qn3 = nspec_scratch[(ia3 - 1) * nkq + (ik3 - 1)];
          const real a_dif = sub_f(real(180.0f),
                                   eval_detail::abs_f(sub_f(real(180.0f),
                                                            eval_detail::abs_f(sub_f(sp.q_ad[ia1 - 1], sp.q_ad[ia3 - 1])))));
          const bool pass = (iq_filt == 0) ||
                            (!(a_dif > cfg.qf_dmax) && !(k_rat > cfg.qf_krat) && !(qn1 < qn_min && qn3 < qn_min));
          if (!pass) continue;

          real t13 = real(0.0f), diagk1 = real(0.0f), diagk3 = real(0.0f);
          xnl_t13v4_pair(cfg, sp, tab, nspec_scratch, ik1, ia1, ik3, ia3, &t13, &diagk1, &diagk3, &events);

          t13 = mul_f(t13, q_scale);
          diagk1 = mul_f(diagk1, q_scale);
          diagk3 = mul_f(diagk3, q_scale);
          if (apply_sym2) {
            t13 = mul_f(real(2.0f), t13);
            diagk1 = mul_f(real(2.0f), diagk1);
            diagk3 = mul_f(real(2.0f), diagk3);
          }

          int32_t ja3 = ia3;
          if (cfg.iq_grid == 1 && ia3 < sp.iaref) ja3 = naq - ia3 + 1;

          const int32_t b1 = (ia1 - 1) * nkq + (ik1 - 1);
          const int32_t b3 = (ja3 - 1) * nkq + (ik3 - 1);
          const real dx1 = mul_f(mul_f(mul_f(t13, sp.q_k[ik3 - 1]), sp.q_delta), sp.q_dk[ik3 - 1]);
          const real dx3 = mul_f(mul_f(mul_f(t13, sp.q_k[ik1 - 1]), sp.q_delta), sp.q_dk[ik1 - 1]);
          xnl_out[b1] = add_f(xnl_out[b1], dx1);
          if constexpr (kMutants) {
            if (cfg.mutant == kXnlMutWrtFlipConsSign) xnl_out[b3] = add_f(xnl_out[b3], dx3);
            else xnl_out[b3] = sub_f(xnl_out[b3], dx3);
          } else {
            xnl_out[b3] = sub_f(xnl_out[b3], dx3);
          }
          if (diag_out) {
            const real dd1 = mul_f(mul_f(mul_f(diagk1, sp.q_k[ik3 - 1]), sp.q_delta), sp.q_dk[ik3 - 1]);
            const real dd3 = mul_f(mul_f(mul_f(diagk3, sp.q_k[ik1 - 1]), sp.q_delta), sp.q_dk[ik1 - 1]);
            diag_out[b1] = add_f(diag_out[b1], dd1);
            diag_out[b3] = sub_f(diag_out[b3], dd3);
          }
        }
      }
    }
  }

  // mod_xnl4v5.ftn90:7714-7722 mirror symmetric sector
  if (cfg.iq_grid == 1) {
    for (int32_t ik = 0; ik < nkq; ++ik) {
      for (int32_t ia = sp.iaref; ia <= naq; ++ia) {
        const int32_t ja = naq + 1 - ia;
        xnl_out[(ja - 1) * nkq + ik] = xnl_out[(ia - 1) * nkq + ik];
        if (diag_out) diag_out[(ja - 1) * nkq + ik] = diag_out[(ia - 1) * nkq + ik];
      }
    }
  }

  // mod_xnl4v5.ftn90:7729-7734 convert back to (sigma, theta)
  for (int32_t ik = 0; ik < nkq; ++ik) {
    const real jac = div_f(sp.q_k[ik], cg_scratch[ik]);
    for (int32_t ia = 0; ia < naq; ++ia) {
      xnl_out[ia * nkq + ik] = mul_f(xnl_out[ia * nkq + ik], jac);
    }
  }

  // mod_xnl4v5.ftn90:1021 parametric tail
  if (cfg.iq_tail == 1) {
    xnl_q_addtail<kMutants>(xnl_out, diag_out, sp.q_sig, nkq, naq, cfg.ff_tail, cfg.qf_tail, &events, cfg.mutant);
  }

  // mod_xnl4v5.ftn90:1027-1033 WAM/HH depth scaling (uses physical depth, not q_maxdepth!)
  if (cfg.iq_dscale == 1) {
    const real q_dfac = xnl_q_dscale<kMutants>(aspec, sigma, angle, nkq, naq, depth, cfg.q_grav,
                                               dsigma_scratch, &events, cfg.mutant);
    for (int32_t i = 0; i < nbins; ++i) {
      xnl_out[i] = mul_f(xnl_out[i], q_dfac);
    }
  }

  return events;
}

// SWAN 41.51 swancom4.ftn:2958-2989 SWINTFXNL transpose helpers:
// SWAN AC2 / MEMNL4 layout is (dir, sig) -> id + ndir * is; XNL layout is (sig, dir) -> is + nsig * id.
SWG_FN void xnl_transpose_swan_to_xnl(const real* ac2_swan, real* aquad_xnl, int32_t ndir, int32_t nsig) {
  for (int32_t is = 0; is < nsig; ++is) {
    for (int32_t id = 0; id < ndir; ++id) {
      aquad_xnl[id * nsig + is] = ac2_swan[is * ndir + id];
    }
  }
}

SWG_FN void xnl_transpose_xnl_to_swan(const real* xnl_in, real* memnl4_swan, int32_t ndir, int32_t nsig) {
  for (int32_t is = 0; is < nsig; ++is) {
    for (int32_t id = 0; id < ndir; ++id) {
      memnl4_swan[is * ndir + id] = xnl_in[id * nsig + is];
    }
  }
}

}  // namespace xnl
}  // namespace phys
}  // namespace swg
