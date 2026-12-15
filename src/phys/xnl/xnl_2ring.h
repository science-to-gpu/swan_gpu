// Single-source CPU + device 2-Ring exact-order and Pull-P reference WRT evaluators
// for ADR-0008 Mode-1 Strict (0 IEEE-754 bit diffs vs pinned serial SWAN 41.51 bbd80445, IQUAD = 51/52/53).
//
// Authority:
//   docs/adr/ADR-0008-exact-xnl-wrt-gpu.md
//   docs/consortium/XNL_WRT_RESOLUTION.md
//   src/phys/xnl/xnl_plan_contract.h (frozen manager contract)
//
// Provenance:
//   SWAN 41.51 mod_xnl4v5.ftn90:841-1060   xnl_main (top-level point dispatch: Q_XNL4V4 + Q_ADDTAIL + Q_DSCALE)
//   SWAN 41.51 mod_xnl4v5.ftn90:1062-1187  q_addtail (high-frequency parametric tail, dead-DIAG elided)
//   SWAN 41.51 mod_xnl4v5.ftn90:2678-2827  q_dscale (exact serial (isig,iang) WAM/HH depth scaling)
//   SWAN 41.51 mod_xnl4v5.ftn90:3028-3508  q_getlocus (cases 1, 2, 5, 6 transform for iq_grid==3, iq_sym==1)
//   SWAN 41.51 mod_xnl4v5.ftn90:6572-6933  q_t13v4 (bilinear & nearest locus integral, dead-DIAG elided)
//   SWAN 41.51 mod_xnl4v5.ftn90:7308-7741  q_xnl4v4 (exact Fortran (ik1,ia1,ik3,ia3) accumulation order)
//   SWAN 41.51 swancom1.ftn:5819           SINTGRL local EMAX/ETOT AC2 rescale MAX(0., emax_scale * AC2)
//   SWAN 41.51 swancom4.ftn:2805-2995      SWINTFXNL (zero-transpose SWAN (dir,sig) layout -> MEMNL4)
//
// Single-source device subset (swg-kernels): raw pointers & PODs only, ZERO STL/alloc/I/O/exceptions/
// virtuals/statics/globals/bare double. All mutant code is completely eliminated when kMutants == false.
#pragma once
#include <cstdint>

#include "core/fn.h"
#include "math/bits.h"
#include "math/strict.h"
#include "phys/xnl/xnl_eval.h"
#include "phys/xnl/xnl_plan_contract.h"
#include "phys/xnl/xnl_types.h"

namespace swg {
namespace phys {
namespace xnl {

namespace ring_detail {

// Exact SWAN 41.51 swancom1.ftn:5819 local EMAX/ETOT rescale applied on-the-fly when reading read-only AC2.
// When emax_scale == 1.0f (no local rescale fired), returns AC2 bit-unchanged.
// When emax_scale != 1.0f, computes MAX(0., emax_scale * ac2) normalizing -0.0f -> +0.0f without masking NaN.
SWG_FN real read_ac2_scaled(const real* ac2_pt, int32_t bin_sw, real emax_scale) {
  const real raw = ac2_pt[bin_sw];
  if (emax_scale == real(1.0f)) return raw;
  const real x = math::detail::mul_f(emax_scale, raw);
  return (x <= real(0.0f)) ? real(0.0f) : x;
}

// Fast exact wrap into [0, naq-1] for signed offsets in [-naq, 2*naq-1] (zero integer division).
SWG_FN int32_t wrap0_fast(int32_t x, int32_t naq) {
  if (x < 0) x += naq;
  if (x >= naq) x -= naq;
  return x;
}

// 1-based wrap into [1, naq] for offsets in [-naq+1, 2*naq].
SWG_FN int32_t wrap1_fast(int32_t x1, int32_t naq) {
  return wrap0_fast(x1 - 1, naq) + 1;
}

// Resolve effective mutant ID (zero code emitted when kMutants == false).
template <bool kMutants>
SWG_FN int32_t resolve_mutant(const XnlConfig& cfg, int32_t arg_mutant) {
  if constexpr (kMutants) {
    return (arg_mutant != kXnlCrownMutNone) ? arg_mutant : cfg.mutant;
  } else {
    (void)cfg;
    (void)arg_mutant;
    return kXnlCrownMutNone;
  }
}

// Resolve exact input sigma[0..nkq-1] and angle_delta (angle[1] - angle[0]) from XnlRingPlanView.
// XnlRingPlanHost binds [sigma_in[0..nkq-1], angle_delta] via base_spec.q_xk (where sigma_in[0] > 0 while
// q_init always sets q_xk[0] == 0.0f), with explicit caller override pointers supported when provided.
SWG_FN void resolve_sigma_and_delta(const XnlRingPlanView& plan, const real* sigma_opt, const real* angle_opt,
                                    const real** sigma_out, real* angle_delta_out) {
  if (sigma_opt != nullptr) {
    *sigma_out = sigma_opt;
  } else if (plan.base_spec.q_xk != nullptr && plan.base_spec.q_xk[0] > real(0.0f)) {
    *sigma_out = plan.base_spec.q_xk;
  } else {
    *sigma_out = plan.base_spec.q_sig;
  }

  if (angle_opt != nullptr) {
    *angle_delta_out = math::detail::sub_f(angle_opt[1], angle_opt[0]);
  } else if (plan.base_spec.q_xk != nullptr && plan.base_spec.q_xk[0] > real(0.0f)) {
    *angle_delta_out = plan.base_spec.q_xk[plan.nkq];
  } else if (plan.base_spec.q_a != nullptr) {
    *angle_delta_out = math::detail::sub_f(plan.base_spec.q_a[1], plan.base_spec.q_a[0]);
  } else {
    *angle_delta_out = plan.base_spec.q_delta;
  }
}

// Antipodal guard when iq_filt == 0 and naq is even (s_delta_a == +/- naq/2):
// In SWAN q_getlocus (mod_xnl4v5.ftn90:3204), |ia1 - ia3| == nhalf does NOT wrap:
//   ia1 <= nhalf -> it3 > it1 -> itrans 1/5 (s_delta_a == +nhalf)
//   ia1 >  nhalf -> it3 < it1 -> itrans 2/6 (s_delta_a == -nhalf)
SWG_FN bool class_active_for_ia1(int32_t s_delta_a, int32_t ia1_1based, int32_t naq) {
  if ((naq & 1) == 0) {
    const int32_t nhalf = naq >> 1;
    if (s_delta_a == nhalf && ia1_1based > nhalf) return false;
    if (s_delta_a == -nhalf && ia1_1based <= nhalf) return false;
  }
  return true;
}

// Evaluate ONE (ik1, ia1, ik3, ia3) pair from verbatim XnlRec48 class records on SWAN-layout nspec[ik0 * naq + ia0].
// Dead-DIAG elided (SWINTFXNL discards DIAG, saving 33% FLOPs & 66% scratch with 0 IEEE-754 bit diffs!).
// Returns scaled t13 (including iq_sym==1 factor 2.0f), or +0.0f if filtered out / inactive.
template <bool kMutants>
SWG_FN real eval_pair_t13_rec48(const XnlConfig& cfg, int32_t nkq, int32_t naq,
                                const real* __restrict__ q_k, const real* __restrict__ q_kpow,
                                const real* __restrict__ q_ad, const int16_t* __restrict__ ibeta_tab,
                                const XnlClassDesc& cd, const XnlRec48* __restrict__ rec_pool,
                                const real* __restrict__ nspec_sw, real qn_max, int32_t ia1_1based,
                                int32_t eff_mutant) {
  using namespace math::detail;

  if (!class_active_for_ia1(static_cast<int32_t>(cd.s_delta_a), ia1_1based, naq)) {
    return real(0.0f);
  }
  const int32_t nloc = static_cast<int32_t>(cd.nloc);
  if (nloc <= 0) return real(0.0f);

  const int32_t ik1 = static_cast<int32_t>(cd.ik1);
  const int32_t ik3 = static_cast<int32_t>(cd.ik3);
  const int32_t ia1_0 = ia1_1based - 1;
  const int32_t ia3_0 = wrap0_fast(ia1_0 + static_cast<int32_t>(cd.s_delta_a), naq);

  const real qn1 = nspec_sw[(ik1 - 1) * naq + ia1_0];
  const real qn3 = nspec_sw[(ik3 - 1) * naq + ia3_0];

  int32_t iq_filt = cfg.iq_filt;
  if constexpr (kMutants) {
    if (eff_mutant == kXnlMutWrtDisableFilt) iq_filt = 0;
  }
  if (iq_filt != 0) {
    // Exact SWAN mod_xnl4v5.ftn90:7586-7617 filter predicate.
    const real a_dif = sub_f(
        real(180.0f),
        eval_detail::abs_f(sub_f(real(180.0f), eval_detail::abs_f(sub_f(q_ad[ia1_0], q_ad[ia3_0])))));
    if (a_dif > cfg.qf_dmax) return real(0.0f);
    const real k_rat = eval_detail::max_f(div_f(q_k[ik1 - 1], q_k[ik3 - 1]),
                                          div_f(q_k[ik3 - 1], q_k[ik1 - 1]));
    if (k_rat > cfg.qf_krat) return real(0.0f);
    const real qn_min = mul_f(mul_f(cfg.qf_frac, qn_max), q_kpow[ik3 - 1]);
    if (qn1 < qn_min && qn3 < qn_min) return real(0.0f);
  }

  const real qn13p = mul_f(qn1, qn3);
  const real qn13d = sub_f(qn3, qn1);

  const uint8_t itrans = cd.itrans;
  const bool mirrored = (itrans == 2u || itrans == 6u);
  const bool swap_ik = (itrans == 6u);
  const int32_t imirror = 2 - cfg.iq_interp;
  const int32_t ibeta = mirrored ? static_cast<int32_t>(ibeta_tab[ia1_0]) : ia1_0;
  const int32_t mirror_base = ibeta + (1 - imirror);

  const XnlRec48* const recs = rec_pool + cd.rec_offset;
  real t13 = real(0.0f);

  if (cfg.iq_interp == 2) {
    // Nearest-bin interpolation branch (mod_xnl4v5.ftn90:6763-6801)
    for (int32_t il = 0; il < nloc; ++il) {
      const XnlRec48 r = recs[il];
      const int32_t jk2 = static_cast<int32_t>(swap_ik ? r.ik4 : r.ik2);
      const int32_t jk4 = static_cast<int32_t>(swap_ik ? r.ik2 : r.ik4);
      const int32_t ria2 = static_cast<int32_t>(r.ia2);
      const int32_t ria4 = static_cast<int32_t>(r.ia4);
      const int32_t ja2_0 = mirrored ? wrap0_fast(mirror_base - ria2, naq) : wrap0_fast((ria2 - 1) + ibeta, naq);
      const int32_t ja4_0 = mirrored ? wrap0_fast(mirror_base - ria4, naq) : wrap0_fast((ria4 - 1) + ibeta, naq);
      const real qn2 = mul_f(nspec_sw[(jk2 - 1) * naq + ja2_0], r.t2);
      const real qn4 = mul_f(nspec_sw[(jk4 - 1) * naq + ja4_0], r.t4);
      const real nprod = add_f(mul_f(qn13p, sub_f(qn4, qn2)), mul_f(mul_f(qn2, qn4), qn13d));
      t13 = add_f(t13, mul_f(nprod, r.zz));
    }
  } else {
    // Bilinear interpolation branch (SWAN default iq_interp == 1, mod_xnl4v5.ftn90:6805-6875)
    for (int32_t il = 0; il < nloc; ++il) {
      const XnlRec48 r = recs[il];
      const int32_t jk2 = static_cast<int32_t>(swap_ik ? r.ik4 : r.ik2);
      const int32_t jk2p = (jk2 < nkq) ? (jk2 + 1) : nkq;
      const int32_t ria2 = static_cast<int32_t>(r.ia2);
      int32_t ja2_0 = mirrored ? (mirror_base - ria2) : ((ria2 - 1) + ibeta);
      if (ja2_0 < 0) ja2_0 += naq;
      if (ja2_0 >= naq) ja2_0 -= naq;
      const int32_t ja2p_0 = (ja2_0 + 1 == naq) ? 0 : (ja2_0 + 1);

      const int32_t r2a = (jk2 - 1) * naq;
      const int32_t r2b = (jk2p - 1) * naq;
      const real w1_2 = mirrored ? r.w3k2 : r.w1k2;
      const real w2_2 = mirrored ? r.w4k2 : r.w2k2;
      const real w3_2 = mirrored ? r.w1k2 : r.w3k2;
      const real w4_2 = mirrored ? r.w2k2 : r.w4k2;
      const real s2 = add_f(
          add_f(add_f(mul_f(w1_2, nspec_sw[r2a + ja2_0]), mul_f(w2_2, nspec_sw[r2b + ja2_0])),
                mul_f(w3_2, nspec_sw[r2a + ja2p_0])),
          mul_f(w4_2, nspec_sw[r2b + ja2p_0]));
      const real qn2 = mul_f(s2, r.t2);

      const int32_t jk4 = static_cast<int32_t>(swap_ik ? r.ik2 : r.ik4);
      const int32_t jk4p = (jk4 < nkq) ? (jk4 + 1) : nkq;
      const int32_t ria4 = static_cast<int32_t>(r.ia4);
      int32_t ja4_0 = mirrored ? (mirror_base - ria4) : ((ria4 - 1) + ibeta);
      if (ja4_0 < 0) ja4_0 += naq;
      if (ja4_0 >= naq) ja4_0 -= naq;
      const int32_t ja4p_0 = (ja4_0 + 1 == naq) ? 0 : (ja4_0 + 1);

      const int32_t r4a = (jk4 - 1) * naq;
      const int32_t r4b = (jk4p - 1) * naq;
      const real w1_4 = mirrored ? r.w3k4 : r.w1k4;
      const real w2_4 = mirrored ? r.w4k4 : r.w2k4;
      const real w3_4 = mirrored ? r.w1k4 : r.w3k4;
      const real w4_4 = mirrored ? r.w2k4 : r.w4k4;
      const real s4 = add_f(
          add_f(add_f(mul_f(w1_4, nspec_sw[r4a + ja4_0]), mul_f(w2_4, nspec_sw[r4b + ja4_0])),
                mul_f(w3_4, nspec_sw[r4a + ja4p_0])),
          mul_f(w4_4, nspec_sw[r4b + ja4p_0]));
      const real qn4 = mul_f(s4, r.t4);

      const real nprod = add_f(mul_f(qn13p, sub_f(qn4, qn2)), mul_f(mul_f(qn2, qn4), qn13d));
      t13 = add_f(t13, mul_f(r.zz, nprod));
    }
  }

  // Symmetry factor 2.0 (iq_sym == 1; mod_xnl4v5.ftn90:7666-7667).
  bool apply_sym2 = (cfg.iq_sym == 1);
  if constexpr (kMutants) {
    if (eff_mutant == kXnlMutWrtDropSym2) apply_sym2 = false;
  }
  if (apply_sym2) {
    t13 = mul_f(real(2.0f), t13);
  }
  return t13;
}

// Find start index c_min in ascending-s_delta_a class list minimizing absolute ia3 = wrap1(ia1 + s_delta_a).
// Cycling c = (c_min + j) % C visits every active class in STRICTLY ASCENDING ABSOLUTE ia3 order!
template <bool kMutants>
SWG_FN int32_t find_start_asc_ia3(const XnlClassDesc* cls, int32_t cc, int32_t ia1_1based, int32_t naq,
                                  int32_t eff_mutant) {
  if constexpr (kMutants) {
    if (eff_mutant == kXnlCrownMutWrapRelOrder) return 0;  // ILLEGAL mutant: relative s_delta_a order
  } else {
    (void)eff_mutant;
  }
  int32_t best_c = 0;
  int32_t best_ia3 = naq + 1;
  for (int32_t c = 0; c < cc; ++c) {
    const int32_t s = static_cast<int32_t>(cls[c].s_delta_a);
    if (!class_active_for_ia1(s, ia1_1based, naq)) continue;
    const int32_t ia3 = wrap1_fast(ia1_1based + s, naq);
    if (ia3 < best_ia3) {
      best_ia3 = ia3;
      best_c = c;
    }
  }
  return best_c;
}

// Find start index c_min in ascending-s_delta_a class list minimizing absolute ia1 = wrap1(ia3 - s_delta_a).
// Cycling DOWN c = (c_min - j + C) % C visits every active class in STRICTLY ASCENDING ABSOLUTE ia1 order!
template <bool kMutants>
SWG_FN int32_t find_start_asc_ia1(const XnlClassDesc* cls, int32_t cc, int32_t ia3_1based, int32_t naq,
                                  int32_t eff_mutant) {
  if constexpr (kMutants) {
    if (eff_mutant == kXnlCrownMutWrapRelOrder) return cc - 1;  // ILLEGAL mutant: relative s_delta_a order
  } else {
    (void)eff_mutant;
  }
  int32_t best_c = cc - 1;
  int32_t best_ia1 = naq + 1;
  for (int32_t c = 0; c < cc; ++c) {
    const int32_t s = static_cast<int32_t>(cls[c].s_delta_a);
    const int32_t ia1 = wrap1_fast(ia3_1based - s, naq);
    if (!class_active_for_ia1(s, ia1, naq)) continue;
    if (ia1 < best_ia1) {
      best_ia1 = ia1;
      best_c = c;
    }
  }
  return best_c;
}

// Exact SWAN mod_xnl4v5.ftn90:7677-7678 update helper (dead-DIAG elided).
template <bool kMutants>
SWG_FN real apply_outgoing_plus(real acc, real t13, real qk3, real q_delta, real qdk3) {
  using namespace math::detail;
  if (t13 == real(0.0f)) return acc;
  const real dx = mul_f(mul_f(mul_f(t13, qk3), q_delta), qdk3);
  return add_f(acc, dx);
}

template <bool kMutants>
SWG_FN real apply_incoming_minus(real acc, real t13, real qk1, real q_delta, real qdk1, int32_t eff_mutant) {
  using namespace math::detail;
  if (t13 == real(0.0f)) return acc;
  const real dx = mul_f(mul_f(mul_f(t13, qk1), q_delta), qdk1);
  if constexpr (kMutants) {
    if (eff_mutant == kXnlMutWrtFlipConsSign) return add_f(acc, dx);
  } else {
    (void)eff_mutant;
  }
  return sub_f(acc, dx);
}

// Exact Q_ADDTAIL on SWAN-layout xnl_sw[ik0 * naq + ia0] (mod_xnl4v5.ftn90:1062-1187, dead-DIAG elided).
template <bool kMutants>
SWG_FN void apply_q_addtail_swan(real* xnl_sw, const real* q_sig, int32_t nkq, int32_t naq,
                                 real ff_tail, real qf_tail, int32_t eff_mutant) {
  using namespace math::detail;
  if constexpr (kMutants) {
    if (eff_mutant == kXnlMutWrtSkipAddTail) return;
  }
  if (nkq <= 0 || naq <= 0) return;

  const real sig_tail = mul_f(ff_tail, q_sig[nkq - 1]);
  int32_t isig_tail0 = 0;
  for (int32_t ik = 0; ik < nkq; ++ik) {
    if (q_sig[ik] < sig_tail) isig_tail0 = ik;
  }

  real x_tail = sub_f(add_f(real(11.0f), mul_f(real(3.0f), qf_tail)), real(1.0f));
  if constexpr (kMutants) {
    if (eff_mutant == kXnlMutWrtBiasTailExp) x_tail = add_f(x_tail, real(0.5f));
  }

  const real sig_ref = q_sig[isig_tail0];
  for (int32_t ik = isig_tail0; ik < nkq; ++ik) {
    const real ratio = div_f(q_sig[ik], sig_ref);
    const real xt = math::strict::powf(ratio, x_tail);
    for (int32_t ia = 0; ia < naq; ++ia) {
      xnl_sw[ik * naq + ia] = mul_f(xnl_sw[isig_tail0 * naq + ia], xt);
    }
  }
}

// Exact Q_DSCALE on SWAN-layout read-only AC2 (with local EMAX scale applied on the fly!).
// Exact serial (isig, iang) summation order matching mod_xnl4v5.ftn90:2790-2825.
template <bool kMutants>
SWG_FN real compute_q_dscale_swan(const real* ac2_pt, real emax_scale, const real* sigma_in, real angle_delta,
                                  int32_t nkq, int32_t naq, real raw_depth, real grav,
                                  real* dsig_scratch, int32_t eff_mutant) {
  using namespace math::detail;
  xnl_z_steps(sigma_in, dsig_scratch, nkq);
  real sum0 = real(0.0f);
  real sumk = real(0.0f);

  for (int32_t isig = 0; isig < nkq; ++isig) {
    const real kk = xnl_z_wnumb(sigma_in[isig], raw_depth, grav);
    const real sqkk = sqrt_f(kk);
    const real dsig = dsig_scratch[isig];
    const int32_t row = isig * naq;
    for (int32_t iang = 0; iang < naq; ++iang) {
      const real a_val = read_ac2_scaled(ac2_pt, row + iang, emax_scale);
      const real dnn = mul_f(mul_f(a_val, dsig), angle_delta);
      sum0 = add_f(sum0, dnn);
      sumk = add_f(sumk, mul_f(div_f(real(1.0f), sqkk), dnn));
    }
  }

  if (sum0 > real(0.0f)) {
    const real r = div_f(sum0, sumk);
    const real kms = mul_f(r, r);
    const real kd = eval_detail::max_f(real(0.5f), mul_f(mul_f(real(0.75f), kms), raw_depth));
    real c55 = real(5.5f);
    if constexpr (kMutants) {
      if (eff_mutant == kXnlMutWrtBiasDscale) c55 = real(5.0f);
    }
    const real c56 = div_f(real(5.0f), real(6.0f));
    const real c54 = div_f(real(-5.0f), real(4.0f));
    return add_f(real(1.0f),
                 mul_f(mul_f(div_f(c55, kd), sub_f(real(1.0f), mul_f(c56, kd))),
                       math::strict::expf(mul_f(c54, kd))));
  }
  return real(1.0f);
}

// Per-point spectral setup into 5*nkq scratch arrays (q_k, q_dk, q_kpow, cg, q_sig) + A->N + qn_max.
SWG_FN real prep_point_nspec_swan(const XnlRingPlanView& plan, const real* ac2_pt, real emax_scale,
                                  real eff_depth, const real* sigma_in,
                                  real* s_qk, real* s_qdk, real* s_qkpow, real* s_cg, real* s_qsig,
                                  real* nspec_sw) {
  using namespace math::detail;
  const int32_t nkq = plan.nkq;
  const int32_t naq = plan.naq;
  const XnlConfig& cfg = plan.cfg;

  for (int32_t ik = 0; ik < nkq; ++ik) {
    s_qsig[ik] = plan.base_spec.q_sig[ik];
    s_cg[ik] = xnl_z_cmpcg(sigma_in[ik], eff_depth, cfg.q_grav);
  }
  if (cfg.iq_disp == 1) {
    for (int32_t ik = 0; ik < nkq; ++ik) {
      s_qk[ik] = plan.base_spec.q_k[ik];
      s_qdk[ik] = plan.base_spec.q_dk[ik];
      s_qkpow[ik] = plan.base_spec.q_kpow[ik];
    }
  } else {
    for (int32_t ik = 0; ik < nkq; ++ik) {
      s_qk[ik] = xnl_z_wnumb(s_qsig[ik], eff_depth, cfg.q_grav);
    }
    for (int32_t ik = 0; ik < nkq; ++ik) {
      s_qkpow[ik] = math::strict::powf(div_f(s_qk[0], s_qk[ik]), real(7.5f));
    }
    xnl_z_steps(s_qk, s_qdk, nkq);
  }

  real qn_max = real(-1.0e38f);
  for (int32_t ik = 0; ik < nkq; ++ik) {
    const real qk = s_qk[ik];
    const real cg = s_cg[ik];
    const int32_t row = ik * naq;
    for (int32_t ia = 0; ia < naq; ++ia) {
      const real a_val = read_ac2_scaled(ac2_pt, row + ia, emax_scale);
      const real nv = mul_f(div_f(a_val, qk), cg);
      nspec_sw[row + ia] = nv;
      if (ik == 0 && ia == 0) qn_max = nv;
      else if (nv > qn_max) qn_max = nv;
    }
  }
  return qn_max;
}

// Locate ring (ik1, ik3) inside table tid's row ik1 (rings are sorted ascending ik3). Returns nullptr if absent.
SWG_FN const XnlRingDesc* find_ring(const XnlRingPlanView& plan, int32_t tid, int32_t ik1, int32_t ik3) {
  const int32_t row_idx = tid * (plan.nkq + 1) + (ik1 - 1);
  const uint32_t rbeg = plan.row_ring_offset[row_idx];
  const uint32_t rend = plan.row_ring_offset[row_idx + 1];
  for (uint32_t r = rbeg; r < rend; ++r) {
    const int32_t rk3 = static_cast<int32_t>(plan.rings[r].ik3);
    if (rk3 == ik3) return &plan.rings[r];
    if (rk3 > ik3) break;
  }
  return nullptr;
}

// Exact Pull-P evaluation of ONE spectral bin (ik, ia) (1-based) in exact Fortran (ik1,ia1,ik3,ia3) order.
// Zero ring buffers required — shared by CPU Pull-P reference and large-MDC CUDA Pull-P fallback!
template <bool kMutants>
SWG_FN real eval_bin_pullp(const XnlRingPlanView& plan, int32_t tid, const real* __restrict__ s_qk,
                           const real* __restrict__ s_qdk, const real* __restrict__ s_qkpow,
                           const real* __restrict__ s_cg, const real* __restrict__ nspec_sw, real qn_max,
                           int32_t ik, int32_t ia, bool elide_dead_tail, int32_t eff_mutant,
                           bool* any_elided_out) {
  using namespace math::detail;
  const XnlConfig& cfg = plan.cfg;
  const int32_t nkq = plan.nkq;
  const int32_t naq = plan.naq;
  const real q_delta = plan.base_spec.q_delta;
  const real* const q_ad = plan.base_spec.q_ad;
  const int16_t* const ibeta_tab = plan.ibeta_tab;
  const XnlClassDesc* const all_cls = plan.classes;
  const XnlRec48* const all_recs = plan.records;

  const bool early_held = kMutants && (eff_mutant == kXnlCrownMutEarlyHeldDiag);
  real acc = real(0.0f);

  // Phase 1: ik1 = 1 .. ik - 1 (incoming -t13 to (ik, ia), ascending ik1 then ascending absolute ia1).
  for (int32_t ik1 = 1; ik1 < ik; ++ik1) {
    const XnlRingDesc* rd = find_ring(plan, tid, ik1, ik);
    if (!rd) continue;
    if (elide_dead_tail && cfg.iq_tail == 1 && (rd->flags & 1u) != 0u) {
      if (any_elided_out) *any_elided_out = true;
      continue;
    }
    const XnlClassDesc* const cls = all_cls + rd->class_offset;
    const int32_t cc = static_cast<int32_t>(rd->class_count);
    const int32_t c0 = find_start_asc_ia1<kMutants>(cls, cc, ia, naq, eff_mutant);
    const real qk1 = s_qk[ik1 - 1];
    const real qdk1 = s_qdk[ik1 - 1];
    for (int32_t j = 0; j < cc; ++j) {
      int32_t c = c0 - j;
      if (c < 0) c += cc;
      const XnlClassDesc& cd = cls[c];
      const int32_t ia1 = wrap1_fast(ia - static_cast<int32_t>(cd.s_delta_a), naq);
      const real t13 = eval_pair_t13_rec48<kMutants>(
          cfg, nkq, naq, s_qk, s_qkpow, q_ad, ibeta_tab, cd, all_recs, nspec_sw, qn_max, ia1, eff_mutant);
      acc = apply_incoming_minus<kMutants>(acc, t13, qk1, q_delta, qdk1, eff_mutant);
    }
  }

  // Phase 2: ik1 == ik.
  const XnlRingDesc* const r_diag = find_ring(plan, tid, ik, ik);
  const bool diag_elided = (r_diag != nullptr) && elide_dead_tail && cfg.iq_tail == 1 && ((r_diag->flags & 1u) != 0u);
  if (diag_elided && any_elided_out) *any_elided_out = true;

  const real qk_self = s_qk[ik - 1];
  const real qdk_self = s_qdk[ik - 1];

  // Phase 2a: diagonal incoming -t13 for ia1 < ia (strictly ascending absolute ia1).
  if (r_diag && !diag_elided) {
    const XnlClassDesc* const cls = all_cls + r_diag->class_offset;
    const int32_t cc = static_cast<int32_t>(r_diag->class_count);
    const int32_t c0 = find_start_asc_ia1<kMutants>(cls, cc, ia, naq, eff_mutant);
    for (int32_t j = 0; j < cc; ++j) {
      int32_t c = c0 - j;
      if (c < 0) c += cc;
      const XnlClassDesc& cd = cls[c];
      const int32_t ia1 = wrap1_fast(ia - static_cast<int32_t>(cd.s_delta_a), naq);
      if (ia1 < ia) {
        const real t13 = eval_pair_t13_rec48<kMutants>(
            cfg, nkq, naq, s_qk, s_qkpow, q_ad, ibeta_tab, cd, all_recs, nspec_sw, qn_max, ia1, eff_mutant);
        acc = apply_incoming_minus<kMutants>(acc, t13, qk_self, q_delta, qdk_self, eff_mutant);
      }
    }

    // Phase 2b-diag: diagonal outgoing +t13 for ia1 == ia (strictly ascending absolute ia3).
    const int32_t c0_out = find_start_asc_ia3<kMutants>(cls, cc, ia, naq, eff_mutant);
    for (int32_t j = 0; j < cc; ++j) {
      int32_t c = c0_out + j;
      if (c >= cc) c -= cc;
      const XnlClassDesc& cd = cls[c];
      const real t13 = eval_pair_t13_rec48<kMutants>(
          cfg, nkq, naq, s_qk, s_qkpow, q_ad, ibeta_tab, cd, all_recs, nspec_sw, qn_max, ia, eff_mutant);
      acc = apply_outgoing_plus<kMutants>(acc, t13, qk_self, q_delta, qdk_self);
    }

    // Mutant kXnlCrownMutEarlyHeldDiag: illegally drains ia1 > ia BEFORE ik3 > ik outgoing!
    if (early_held) {
      for (int32_t j = 0; j < cc; ++j) {
        int32_t c = c0 - j;
        if (c < 0) c += cc;
        const XnlClassDesc& cd = cls[c];
        const int32_t ia1 = wrap1_fast(ia - static_cast<int32_t>(cd.s_delta_a), naq);
        if (ia1 > ia) {
          const real t13 = eval_pair_t13_rec48<kMutants>(
              cfg, nkq, naq, s_qk, s_qkpow, q_ad, ibeta_tab, cd, all_recs, nspec_sw, qn_max, ia1, eff_mutant);
          acc = apply_incoming_minus<kMutants>(acc, t13, qk_self, q_delta, qdk_self, eff_mutant);
        }
      }
    }
  }

  // Phase 2b-off: outgoing +t13 for ik3 = ik + 1 .. nkq (ascending ik3, ascending absolute ia3).
  const int32_t row_idx = tid * (nkq + 1) + (ik - 1);
  const uint32_t rbeg = plan.row_ring_offset[row_idx];
  const uint32_t rend = plan.row_ring_offset[row_idx + 1];
  for (uint32_t r = rbeg; r < rend; ++r) {
    const XnlRingDesc& rd = plan.rings[r];
    const int32_t ik3 = static_cast<int32_t>(rd.ik3);
    if (ik3 == ik) continue;
    if (elide_dead_tail && cfg.iq_tail == 1 && (rd.flags & 1u) != 0u) {
      if (any_elided_out) *any_elided_out = true;
      continue;
    }
    const XnlClassDesc* const cls = all_cls + rd.class_offset;
    const int32_t cc = static_cast<int32_t>(rd.class_count);
    const int32_t c0_out = find_start_asc_ia3<kMutants>(cls, cc, ia, naq, eff_mutant);
    const real qk3 = s_qk[ik3 - 1];
    const real qdk3 = s_qdk[ik3 - 1];
    for (int32_t j = 0; j < cc; ++j) {
      int32_t c = c0_out + j;
      if (c >= cc) c -= cc;
      const XnlClassDesc& cd = cls[c];
      const real t13 = eval_pair_t13_rec48<kMutants>(
          cfg, nkq, naq, s_qk, s_qkpow, q_ad, ibeta_tab, cd, all_recs, nspec_sw, qn_max, ia, eff_mutant);
      acc = apply_outgoing_plus<kMutants>(acc, t13, qk3, q_delta, qdk3);
    }
  }

  // Phase 2c: held diagonal incoming -t13 for ia1 > ia (strictly ascending absolute ia1).
  if (r_diag && !diag_elided && !early_held) {
    const XnlClassDesc* const cls = all_cls + r_diag->class_offset;
    const int32_t cc = static_cast<int32_t>(r_diag->class_count);
    const int32_t c0 = find_start_asc_ia1<kMutants>(cls, cc, ia, naq, eff_mutant);
    for (int32_t j = 0; j < cc; ++j) {
      int32_t c = c0 - j;
      if (c < 0) c += cc;
      const XnlClassDesc& cd = cls[c];
      const int32_t ia1 = wrap1_fast(ia - static_cast<int32_t>(cd.s_delta_a), naq);
      if (ia1 > ia) {
        const real t13 = eval_pair_t13_rec48<kMutants>(
            cfg, nkq, naq, s_qk, s_qkpow, q_ad, ibeta_tab, cd, all_recs, nspec_sw, qn_max, ia1, eff_mutant);
        acc = apply_incoming_minus<kMutants>(acc, t13, qk_self, q_delta, qdk_self, eff_mutant);
      }
    }
  }

  // Convert (kx, ky) -> (sigma, theta) via Jacobian q_k / cg (mod_xnl4v5.ftn90:7729-7734).
  return mul_f(acc, div_f(qk_self, s_cg[ik - 1]));
}

}  // namespace ring_detail

// Exact scratch size (in `real` elements) needed by xnl_eval_point_pullp and xnl_eval_point_2ring_cpu.
SWG_FN int32_t xnl_pullp_scratch_reals(int32_t nkq, int32_t naq) {
  return nkq * naq + 5 * nkq;
}

SWG_FN int32_t xnl_2ring_scratch_reals(int32_t nkq, int32_t naq, int32_t max_ring_classes) {
  const int32_t max_diag = (max_ring_classes > 1) ? (max_ring_classes - 1) : 1;
  const int32_t max_off = (max_ring_classes > 0) ? max_ring_classes : 1;
  return 2 * nkq * naq + naq * max_diag + naq * max_off + 5 * nkq;
}

// =========================================================================================================
// 1. Pull-P Exact Reference Evaluator (single point, zero ring buffers, 0 IEEE-754 bit diffs vs SWAN 41.51)
//    ac2_swan / memnl4_swan use SWAN (dir, sig) layout: arr[is0 * naq + id0].
//    Caller provides scratch_reals[xnl_pullp_scratch_reals(nkq, naq)].
// =========================================================================================================
template <bool kMutants = false>
SWG_FN XnlPlanStatus xnl_eval_point_pullp(const XnlRingPlanView& plan, int32_t table_idx,
                                          const real* ac2_swan, real raw_depth, real emax_scale,
                                          bool elide_dead_tail, int32_t mutant,
                                          const real* sigma_opt, const real* angle_opt,
                                          real* scratch_reals, real* memnl4_swan,
                                          uint32_t* events_out = nullptr) {
  using namespace math::detail;
  if (plan.cfg.iq_search != 0) return XnlPlanStatus::kRefusedSearchGrid;
  if (!xnl_crown_strict_admissible(plan.cfg)) return XnlPlanStatus::kInvalidConfig;
  if (ac2_swan == nullptr || memnl4_swan == nullptr || scratch_reals == nullptr) {
    return XnlPlanStatus::kRuntimeError;
  }
  const int32_t nkq = plan.nkq;
  const int32_t naq = plan.naq;
  const int32_t nbins = nkq * naq;

  const real eff_depth = (plan.cfg.iquad == 1 || plan.cfg.iquad == 2) ? plan.cfg.q_maxdepth : raw_depth;
  if (eff_depth < plan.cfg.q_mindepth) {
    for (int32_t i = 0; i < nbins; ++i) memnl4_swan[i] = real(0.0f);
    if (events_out) *events_out = kXnlCrownPullPFallback;
    return XnlPlanStatus::kOk;
  }
  if (table_idx < 0 || table_idx >= plan.n_tables) return XnlPlanStatus::kInvalidDepthKey;

  const int32_t eff_mutant = ring_detail::resolve_mutant<kMutants>(plan.cfg, mutant);
  const real* sigma_in = nullptr;
  real angle_delta = real(0.0f);
  ring_detail::resolve_sigma_and_delta(plan, sigma_opt, angle_opt, &sigma_in, &angle_delta);

  real* const nspec_sw = scratch_reals;
  real* const s_qk = nspec_sw + nbins;
  real* const s_qdk = s_qk + nkq;
  real* const s_qkpow = s_qdk + nkq;
  real* const s_cg = s_qkpow + nkq;
  real* const s_qsig = s_cg + nkq;

  const real qn_max = ring_detail::prep_point_nspec_swan(
      plan, ac2_swan, emax_scale, eff_depth, sigma_in, s_qk, s_qdk, s_qkpow, s_cg, s_qsig, nspec_sw);

  bool any_elided = false;
  for (int32_t ik = 1; ik <= nkq; ++ik) {
    for (int32_t ia = 1; ia <= naq; ++ia) {
      memnl4_swan[(ik - 1) * naq + (ia - 1)] = ring_detail::eval_bin_pullp<kMutants>(
          plan, table_idx, s_qk, s_qdk, s_qkpow, s_cg, nspec_sw, qn_max, ik, ia, elide_dead_tail,
          eff_mutant, &any_elided);
    }
  }

  if (plan.cfg.iq_tail == 1) {
    ring_detail::apply_q_addtail_swan<kMutants>(
        memnl4_swan, s_qsig, nkq, naq, plan.cfg.ff_tail, plan.cfg.qf_tail, eff_mutant);
  }
  if (plan.cfg.iq_dscale == 1) {
    // Reuse s_qdk as dsigma scratch (no longer needed after Pull-P loop).
    const real q_dfac = ring_detail::compute_q_dscale_swan<kMutants>(
        ac2_swan, emax_scale, sigma_in, angle_delta, nkq, naq, raw_depth, plan.cfg.q_grav, s_qdk, eff_mutant);
    for (int32_t i = 0; i < nbins; ++i) {
      memnl4_swan[i] = mul_f(memnl4_swan[i], q_dfac);
    }
  }

  uint32_t ev = kXnlCrownPullPFallback;
  if (any_elided) ev |= kXnlCrownDeadTailElided;
  if (events_out) *events_out = ev;
  return XnlPlanStatus::kOk;
}

// =========================================================================================================
// 2. 2-Ring Exact Ordered CPU Evaluator (exact 1:1 algorithm mirror of the 2-Ring SMEM CUDA kernel!)
//    Uses ONLY 2 tiny ring buffers (s_ring_diag[max_diag * naq] + s_ring_cur[max_off * naq]),
//    evaluates every active pair ONCE, and matches xnl_main_point_serial to 0 IEEE-754 bit diffs!
//    Caller provides scratch_reals[xnl_2ring_scratch_reals(nkq, naq, plan.max_ring_classes)].
// =========================================================================================================
template <bool kMutants = false>
SWG_FN XnlPlanStatus xnl_eval_point_2ring_cpu(const XnlRingPlanView& plan, int32_t table_idx,
                                              const real* ac2_swan, real raw_depth, real emax_scale,
                                              bool elide_dead_tail, int32_t mutant,
                                              const real* sigma_opt, const real* angle_opt,
                                              real* scratch_reals, real* memnl4_swan,
                                              uint32_t* events_out = nullptr) {
  using namespace math::detail;
  if (plan.cfg.iq_search != 0) return XnlPlanStatus::kRefusedSearchGrid;
  if (!xnl_crown_strict_admissible(plan.cfg)) return XnlPlanStatus::kInvalidConfig;
  if (ac2_swan == nullptr || memnl4_swan == nullptr || scratch_reals == nullptr) {
    return XnlPlanStatus::kRuntimeError;
  }

  const int32_t nkq = plan.nkq;
  const int32_t naq = plan.naq;
  const int32_t nbins = nkq * naq;
  const XnlConfig& cfg = plan.cfg;

  const real eff_depth = (cfg.iquad == 1 || cfg.iquad == 2) ? cfg.q_maxdepth : raw_depth;
  if (eff_depth < cfg.q_mindepth) {
    for (int32_t i = 0; i < nbins; ++i) memnl4_swan[i] = real(0.0f);
    if (events_out) *events_out = kXnlCrown2RingRan;
    return XnlPlanStatus::kOk;
  }
  if (table_idx < 0 || table_idx >= plan.n_tables) return XnlPlanStatus::kInvalidDepthKey;

  const int32_t eff_mutant = ring_detail::resolve_mutant<kMutants>(cfg, mutant);
  const bool early_held = kMutants && (eff_mutant == kXnlCrownMutEarlyHeldDiag);

  const real* sigma_in = nullptr;
  real angle_delta = real(0.0f);
  ring_detail::resolve_sigma_and_delta(plan, sigma_opt, angle_opt, &sigma_in, &angle_delta);

  const int32_t max_diag = (plan.max_ring_classes > 1) ? (plan.max_ring_classes - 1) : 1;
  const int32_t max_off = (plan.max_ring_classes > 0) ? plan.max_ring_classes : 1;

  real* const nspec_sw = scratch_reals;
  real* const xnl_sw = nspec_sw + nbins;
  real* const ring_diag = xnl_sw + nbins;
  real* const ring_cur = ring_diag + max_diag * naq;
  real* const s_qk = ring_cur + max_off * naq;
  real* const s_qdk = s_qk + nkq;
  real* const s_qkpow = s_qdk + nkq;
  real* const s_cg = s_qkpow + nkq;
  real* const s_qsig = s_cg + nkq;

  const real qn_max = ring_detail::prep_point_nspec_swan(
      plan, ac2_swan, emax_scale, eff_depth, sigma_in, s_qk, s_qdk, s_qkpow, s_cg, s_qsig, nspec_sw);

  for (int32_t i = 0; i < nbins; ++i) xnl_sw[i] = real(0.0f);

  const real q_delta = plan.base_spec.q_delta;
  const real* const q_ad = plan.base_spec.q_ad;
  const int16_t* const ibeta_tab = plan.ibeta_tab;
  const XnlClassDesc* const all_cls = plan.classes;
  const XnlRec48* const all_recs = plan.records;
  bool any_elided = false;

  // Main outer frequency ring loop: ik1 = 1 .. nkq (exact 2-Ring state machine!)
  for (int32_t ik1 = 1; ik1 <= nkq; ++ik1) {
    const int32_t row_idx = table_idx * (nkq + 1) + (ik1 - 1);
    const uint32_t rbeg = plan.row_ring_offset[row_idx];
    const uint32_t rend = plan.row_ring_offset[row_idx + 1];
    const real qk1 = s_qk[ik1 - 1];
    const real qdk1 = s_qdk[ik1 - 1];

    // Step A: Identify & evaluate diagonal ring (ik3 == ik1) into ring_diag[c * naq + ia1_0].
    const XnlRingDesc* r_diag = nullptr;
    uint32_t off_beg = rbeg;
    if (rbeg < rend && static_cast<int32_t>(plan.rings[rbeg].ik3) == ik1) {
      const XnlRingDesc& rd = plan.rings[rbeg];
      off_beg = rbeg + 1u;
      if (elide_dead_tail && cfg.iq_tail == 1 && (rd.flags & 1u) != 0u) {
        any_elided = true;
      } else {
        r_diag = &rd;
      }
    }

    if (r_diag != nullptr) {
      const XnlClassDesc* const cls = all_cls + r_diag->class_offset;
      const int32_t cc = static_cast<int32_t>(r_diag->class_count);
      for (int32_t c = 0; c < cc; ++c) {
        const XnlClassDesc& cd = cls[c];
        for (int32_t ia1 = 1; ia1 <= naq; ++ia1) {
          ring_diag[c * naq + (ia1 - 1)] = ring_detail::eval_pair_t13_rec48<kMutants>(
              cfg, nkq, naq, s_qk, s_qkpow, q_ad, ibeta_tab, cd, all_recs, nspec_sw, qn_max, ia1, eff_mutant);
        }
      }

      // Reduce Sub-phase 2a (ia1 < a ascending absolute ia1, incoming -t13)
      // + Sub-phase 2b-diag (ia1 == a ascending absolute ia3, outgoing +t13).
      for (int32_t a = 1; a <= naq; ++a) {
        real acc = xnl_sw[(ik1 - 1) * naq + (a - 1)];
        const int32_t c0_in = ring_detail::find_start_asc_ia1<kMutants>(cls, cc, a, naq, eff_mutant);
        for (int32_t j = 0; j < cc; ++j) {
          int32_t c = c0_in - j;
          if (c < 0) c += cc;
          const int32_t s = static_cast<int32_t>(cls[c].s_delta_a);
          const int32_t ia1 = ring_detail::wrap1_fast(a - s, naq);
          if (ia1 < a && ring_detail::class_active_for_ia1(s, ia1, naq)) {
            acc = ring_detail::apply_incoming_minus<kMutants>(
                acc, ring_diag[c * naq + (ia1 - 1)], qk1, q_delta, qdk1, eff_mutant);
          }
        }
        const int32_t c0_out = ring_detail::find_start_asc_ia3<kMutants>(cls, cc, a, naq, eff_mutant);
        for (int32_t j = 0; j < cc; ++j) {
          int32_t c = c0_out + j;
          if (c >= cc) c -= cc;
          const int32_t s = static_cast<int32_t>(cls[c].s_delta_a);
          if (ring_detail::class_active_for_ia1(s, a, naq)) {
            acc = ring_detail::apply_outgoing_plus<kMutants>(
                acc, ring_diag[c * naq + (a - 1)], qk1, q_delta, qdk1);
          }
        }
        if (early_held) {
          for (int32_t j = 0; j < cc; ++j) {
            int32_t c = c0_in - j;
            if (c < 0) c += cc;
            const int32_t s = static_cast<int32_t>(cls[c].s_delta_a);
            const int32_t ia1 = ring_detail::wrap1_fast(a - s, naq);
            if (ia1 > a && ring_detail::class_active_for_ia1(s, ia1, naq)) {
              acc = ring_detail::apply_incoming_minus<kMutants>(
                  acc, ring_diag[c * naq + (ia1 - 1)], qk1, q_delta, qdk1, eff_mutant);
            }
          }
        }
        xnl_sw[(ik1 - 1) * naq + (a - 1)] = acc;
      }
    }

    // Step B: Stream non-diagonal rings ik3 > ik1 (strictly ascending ik3) via ring_cur[c * naq + ia1_0].
    for (uint32_t r = off_beg; r < rend; ++r) {
      const XnlRingDesc& rd = plan.rings[r];
      if (elide_dead_tail && cfg.iq_tail == 1 && (rd.flags & 1u) != 0u) {
        any_elided = true;
        continue;
      }
      const int32_t ik3 = static_cast<int32_t>(rd.ik3);
      const real qk3 = s_qk[ik3 - 1];
      const real qdk3 = s_qdk[ik3 - 1];

      // Ring-uniform k_rat skip (exact for IQUAD=53 where plan includes small k_rat safety margin!).
      if (cfg.iq_filt != 0 && !(kMutants && eff_mutant == kXnlMutWrtDisableFilt)) {
        const real k_rat = eval_detail::max_f(div_f(qk1, qk3), div_f(qk3, qk1));
        if (k_rat > cfg.qf_krat) continue;
      }

      const XnlClassDesc* const cls = all_cls + rd.class_offset;
      const int32_t cc = static_cast<int32_t>(rd.class_count);

      for (int32_t c = 0; c < cc; ++c) {
        const XnlClassDesc& cd = cls[c];
        for (int32_t ia1 = 1; ia1 <= naq; ++ia1) {
          ring_cur[c * naq + (ia1 - 1)] = ring_detail::eval_pair_t13_rec48<kMutants>(
              cfg, nkq, naq, s_qk, s_qkpow, q_ad, ibeta_tab, cd, all_recs, nspec_sw, qn_max, ia1, eff_mutant);
        }
      }

      // Reduce outgoing +t13 to xnl(ik1, a) (ascending absolute ia3)
      // AND incoming -t13 to xnl(ik3, a) (ascending absolute ia1) — completely disjoint bins!
      for (int32_t a = 1; a <= naq; ++a) {
        real acc1 = xnl_sw[(ik1 - 1) * naq + (a - 1)];
        const int32_t c0_out = ring_detail::find_start_asc_ia3<kMutants>(cls, cc, a, naq, eff_mutant);
        for (int32_t j = 0; j < cc; ++j) {
          int32_t c = c0_out + j;
          if (c >= cc) c -= cc;
          const int32_t s = static_cast<int32_t>(cls[c].s_delta_a);
          if (ring_detail::class_active_for_ia1(s, a, naq)) {
            acc1 = ring_detail::apply_outgoing_plus<kMutants>(
                acc1, ring_cur[c * naq + (a - 1)], qk3, q_delta, qdk3);
          }
        }
        xnl_sw[(ik1 - 1) * naq + (a - 1)] = acc1;

        real acc3 = xnl_sw[(ik3 - 1) * naq + (a - 1)];
        const int32_t c0_in = ring_detail::find_start_asc_ia1<kMutants>(cls, cc, a, naq, eff_mutant);
        for (int32_t j = 0; j < cc; ++j) {
          int32_t c = c0_in - j;
          if (c < 0) c += cc;
          const int32_t s = static_cast<int32_t>(cls[c].s_delta_a);
          const int32_t ia1 = ring_detail::wrap1_fast(a - s, naq);
          if (ring_detail::class_active_for_ia1(s, ia1, naq)) {
            acc3 = ring_detail::apply_incoming_minus<kMutants>(
                acc3, ring_cur[c * naq + (ia1 - 1)], qk1, q_delta, qdk1, eff_mutant);
          }
        }
        xnl_sw[(ik3 - 1) * naq + (a - 1)] = acc3;
      }
    }

    // Step C: Drain held diagonal incoming -t13 (ia1 > a, ascending absolute ia1) from ring_diag,
    // then apply (kx, ky) -> (sigma, theta) Jacobian to completed row ik1!
    const real jac = div_f(qk1, s_cg[ik1 - 1]);
    if (r_diag != nullptr && !early_held) {
      const XnlClassDesc* const cls = all_cls + r_diag->class_offset;
      const int32_t cc = static_cast<int32_t>(r_diag->class_count);
      for (int32_t a = 1; a <= naq; ++a) {
        real acc = xnl_sw[(ik1 - 1) * naq + (a - 1)];
        const int32_t c0_in = ring_detail::find_start_asc_ia1<kMutants>(cls, cc, a, naq, eff_mutant);
        for (int32_t j = 0; j < cc; ++j) {
          int32_t c = c0_in - j;
          if (c < 0) c += cc;
          const int32_t s = static_cast<int32_t>(cls[c].s_delta_a);
          const int32_t ia1 = ring_detail::wrap1_fast(a - s, naq);
          if (ia1 > a && ring_detail::class_active_for_ia1(s, ia1, naq)) {
            acc = ring_detail::apply_incoming_minus<kMutants>(
                acc, ring_diag[c * naq + (ia1 - 1)], qk1, q_delta, qdk1, eff_mutant);
          }
        }
        xnl_sw[(ik1 - 1) * naq + (a - 1)] = mul_f(acc, jac);
      }
    } else {
      for (int32_t a = 1; a <= naq; ++a) {
        xnl_sw[(ik1 - 1) * naq + (a - 1)] = mul_f(xnl_sw[(ik1 - 1) * naq + (a - 1)], jac);
      }
    }
  }

  // Finalize: Q_ADDTAIL + Q_DSCALE + zero-transpose copy to MEMNL4 (already in SWAN (dir,sig) layout!).
  if (cfg.iq_tail == 1) {
    ring_detail::apply_q_addtail_swan<kMutants>(xnl_sw, s_qsig, nkq, naq, cfg.ff_tail, cfg.qf_tail, eff_mutant);
  }
  if (cfg.iq_dscale == 1) {
    const real q_dfac = ring_detail::compute_q_dscale_swan<kMutants>(
        ac2_swan, emax_scale, sigma_in, angle_delta, nkq, naq, raw_depth, cfg.q_grav, s_qdk, eff_mutant);
    for (int32_t i = 0; i < nbins; ++i) {
      memnl4_swan[i] = mul_f(xnl_sw[i], q_dfac);
    }
  } else {
    for (int32_t i = 0; i < nbins; ++i) {
      memnl4_swan[i] = xnl_sw[i];
    }
  }

  uint32_t ev = kXnlCrown2RingRan;
  if (any_elided) ev |= kXnlCrownDeadTailElided;
  if (events_out) *events_out = ev;
  return XnlPlanStatus::kOk;
}

// =========================================================================================================
// 3. Hoisted Worklist CPU Launcher (mirrors xnl_hoist_launch_2ring for CPU backend & unit verification)
// =========================================================================================================
template <bool kMutants = false>
SWG_FN XnlPlanStatus xnl_hoist_eval_cpu(const XnlRingPlanView& plan, const XnlHoistLaunchArgs& args,
                                        real* scratch_reals, bool use_pullp = false,
                                        const real* sigma_opt = nullptr, const real* angle_opt = nullptr,
                                        uint32_t* crown_events_or = nullptr) {
  if (plan.cfg.iq_search != 0) return XnlPlanStatus::kRefusedSearchGrid;
  if (!xnl_crown_strict_admissible(plan.cfg)) return XnlPlanStatus::kInvalidConfig;
  if (args.n_work <= 0) return XnlPlanStatus::kOk;
  if (args.work_pt_idx == nullptr || args.work_case_idx == nullptr || args.work_table_idx == nullptr ||
      args.ac2 == nullptr || args.memnl4 == nullptr || args.depth == nullptr || scratch_reals == nullptr) {
    return XnlPlanStatus::kRuntimeError;
  }

  const int64_t nbins = static_cast<int64_t>(plan.nkq) * static_cast<int64_t>(plan.naq);
  for (int32_t w = 0; w < args.n_work; ++w) {
    const int32_t p = args.work_pt_idx[w];
    const int32_t c = args.work_case_idx[w];
    const int32_t tid = args.work_table_idx[w];
    const int32_t g = args.case_depth_group ? args.case_depth_group[c] : 0;
    const real raw_dep = args.depth[static_cast<int64_t>(g) * args.depth_case_stride + static_cast<int64_t>(p)];
    const real emax_s = args.work_emax_scale ? args.work_emax_scale[w] : real(1.0f);
    const real* const ac2_pt = args.ac2 + static_cast<int64_t>(c) * args.ac2_case_stride + static_cast<int64_t>(p) * nbins;
    real* const mem_pt = args.memnl4 + static_cast<int64_t>(c) * args.memnl4_case_stride + static_cast<int64_t>(p) * nbins;
    uint32_t ev = kXnlCrownNone;

    const XnlPlanStatus st = use_pullp
        ? xnl_eval_point_pullp<kMutants>(plan, tid, ac2_pt, raw_dep, emax_s, args.elide_dead_tail, args.mutant,
                                         sigma_opt, angle_opt, scratch_reals, mem_pt, &ev)
        : xnl_eval_point_2ring_cpu<kMutants>(plan, tid, ac2_pt, raw_dep, emax_s, args.elide_dead_tail, args.mutant,
                                             sigma_opt, angle_opt, scratch_reals, mem_pt, &ev);
    if (st != XnlPlanStatus::kOk) return st;
    if (args.work_events) args.work_events[w] = ev;
    if (crown_events_or) *crown_events_or |= ev;
  }
  return XnlPlanStatus::kOk;
}

}  // namespace xnl
}  // namespace phys
}  // namespace swg
