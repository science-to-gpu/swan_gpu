// ADR-0008 Mode-2 FastExact Single-Source CPU Reference & Zero-Global-Pair-Scratch CUDA Engine.
//
// Authority:
//   docs/adr/ADR-0008-exact-xnl-wrt-gpu.md (Mode 2: F1 Deep Collapse, F2 Certified 3-Norm Pruning,
//                                           F4 Froude-Shifted Ladder, F5 Stationary Lag)
//   docs/consortium/XNL_WRT_RESOLUTION.md
//   Frozen contracts: src/phys/xnl/xnl_plan_contract.h, src/point/m1pos_xnl_contract.h
//
// Key Engineering Properties (ADR-0008 G2 & G3):
//   - ZERO per-point global pair scratch (0 B/pt); ~10.9 KiB SMEM/CTA at MSC=31, MDC=36 (4 CTAs/SM on sm_61).
//   - <= 64 registers/thread, 0 spills, 0 B lmem on BOTH sm_61 AND offline sm_120.
//   - Native SWAN (dir, sig) coalesced SMEM layout [ik0 * naq + ia0]: zero global transpose!
//   - Sub-warp active-rotation compaction + 1-to-32 L1 broadcast of XnlRec48 + explicit __fmaf_rn.
//   - Structural pairwise Action conservation via symmetric (+t13*w1_fac, -t13*w3_fac) updates (NO G-T projection).
//   - Fail-closed explicit opt-in guard (kills kXnlCrownMutSilentFast).
#pragma once
#include <cstdint>

#include "core/fn.h"
#include "core/policy.h"
#include "math/strict.h"
#include "phys/xnl/xnl_eval.h"
#include "phys/xnl/xnl_fast_plan.h"
#include "phys/xnl/xnl_plan_contract.h"
#include "phys/xnl/xnl_types.h"

#if defined(__CUDACC__)
#include <cuda_runtime.h>
#endif

#include <algorithm>
#include <cmath>
#include <vector>

namespace swg {
namespace phys {
namespace xnl {

// =========================================================================================================
// 1. Single-Source Device Helper: Evaluate One Active (ik1, ik3, ia1, ia3) Pair over Locus (Deep F1 or Froude F4)
// =========================================================================================================
namespace fast_cuda_detail {

// Branchless 0-based circular direction wrap for a0 in [-naq, 2*naq - 1] (ZERO integer division!).
SWG_FN int32_t wrap_dir_0b_fast(int32_t a0, int32_t naq) {
  if (a0 < 0) a0 += naq;
  if (a0 >= naq) a0 -= naq;
  return a0;
}

// Vectorized 128-bit read-only load of XnlRec48 (3 x LDG.E.128 on GPU, plain struct load on CPU).
struct UnpackedRec48 {
  uint8_t ik2, ia2, ik4, ia4;
  real w1k2, w2k2, w3k2, w4k2;
  real w1k4, w2k4, w3k4, w4k4;
  real zz, t2, t4;
};

SWG_FN UnpackedRec48 load_rec48(const XnlRec48* __restrict__ p) {
  UnpackedRec48 u;
#if defined(__CUDA_ARCH__)
  const float4* __restrict__ fp = reinterpret_cast<const float4*>(p);
  const float4 v0 = __ldg(fp + 0);
  const float4 v1 = __ldg(fp + 1);
  const float4 v2 = __ldg(fp + 2);
  const uint32_t idx = __float_as_uint(v0.x);
  u.ik2 = static_cast<uint8_t>(idx & 0xffu);
  u.ia2 = static_cast<uint8_t>((idx >> 8) & 0xffu);
  u.ik4 = static_cast<uint8_t>((idx >> 16) & 0xffu);
  u.ia4 = static_cast<uint8_t>((idx >> 24) & 0xffu);
  u.w1k2 = v0.y; u.w2k2 = v0.z; u.w3k2 = v0.w;
  u.w4k2 = v1.x; u.w1k4 = v1.y; u.w2k4 = v1.z; u.w3k4 = v1.w;
  u.w4k4 = v2.x; u.zz = v2.y; u.t2 = v2.z; u.t4 = v2.w;
#else
  u.ik2 = p->ik2; u.ia2 = p->ia2; u.ik4 = p->ik4; u.ia4 = p->ia4;
  u.w1k2 = p->w1k2; u.w2k2 = p->w2k2; u.w3k2 = p->w3k2; u.w4k2 = p->w4k2;
  u.w1k4 = p->w1k4; u.w2k4 = p->w2k4; u.w3k4 = p->w3k4; u.w4k4 = p->w4k4;
  u.zz = p->zz; u.t2 = p->t2; u.t4 = p->t4;
#endif
  return u;
}

// Template-specialized Deep F1 / Froude F4 bilinear locus evaluation (ZERO inner-loop branches on itrans,
// ZERO integer divisions, disjoint qn2/qn4 live ranges + 128-bit LDG loads!).
template <bool kFroude, bool kMirror, bool kSwapK>
SWG_FN real eval_locus_partial_t(const XnlRec48* __restrict__ recs, uint32_t rec_off, int32_t nloc,
                                 const real* __restrict__ s_nspec, int32_t nkq, int32_t naq,
                                 int32_t k_param, int32_t ibeta, real t_scale,
                                 real qn13p, real qn13d, int32_t il_beg, int32_t il_step) {
  real t13 = real(0.0f);
#if defined(__CUDA_ARCH__)
  #pragma unroll 1
#endif
  for (int32_t il = il_beg; il < nloc; il += il_step) {
    const UnpackedRec48 rec = load_rec48(&recs[rec_off + static_cast<uint32_t>(il)]);
    const uint8_t enc2 = kSwapK ? rec.ik4 : rec.ik2;
    const uint8_t enc4 = kSwapK ? rec.ik2 : rec.ik4;

    real qn2 = real(0.0f);
    if (enc2 != 0u) {
      const int32_t tik2 = kFroude ? (static_cast<int32_t>(enc2) - k_param)
                                   : (k_param + (static_cast<int32_t>(enc2) - kXnlFastRelIkBias));
      if (tik2 >= 1) {
        const int32_t ria2 = static_cast<int32_t>(rec.ia2);
        const int32_t ja2_0 = wrap_dir_0b_fast(kMirror ? (ibeta - ria2) : (ria2 - 1 + ibeta), naq);
        const int32_t ja2p_0 = (ja2_0 + 1 == naq) ? 0 : (ja2_0 + 1);
        const bool in2 = (tik2 < nkq);
        const int32_t row0 = (in2 ? (tik2 - 1) : (nkq - 1)) * naq;
        const int32_t step = in2 ? naq : 0;
        real s2 = (kMirror ? rec.w3k2 : rec.w1k2) * s_nspec[row0 + ja2_0];
        s2 = fast_detail::fma_f(kMirror ? rec.w4k2 : rec.w2k2, s_nspec[row0 + step + ja2_0], s2);
        s2 = fast_detail::fma_f(kMirror ? rec.w1k2 : rec.w3k2, s_nspec[row0 + ja2p_0], s2);
        s2 = fast_detail::fma_f(kMirror ? rec.w2k2 : rec.w4k2, s_nspec[row0 + step + ja2p_0], s2);
        if (!in2) s2 *= (kSwapK ? rec.t4 : rec.t2) * t_scale;
        qn2 = s2;
      }
    }

    real qn4 = real(0.0f);
    if (enc4 != 0u) {
      const int32_t tik4 = kFroude ? (static_cast<int32_t>(enc4) - k_param)
                                   : (k_param + (static_cast<int32_t>(enc4) - kXnlFastRelIkBias));
      if (tik4 >= 1) {
        const int32_t ria4 = static_cast<int32_t>(rec.ia4);
        const int32_t ja4_0 = wrap_dir_0b_fast(kMirror ? (ibeta - ria4) : (ria4 - 1 + ibeta), naq);
        const int32_t ja4p_0 = (ja4_0 + 1 == naq) ? 0 : (ja4_0 + 1);
        const bool in4 = (tik4 < nkq);
        const int32_t row0 = (in4 ? (tik4 - 1) : (nkq - 1)) * naq;
        const int32_t step = in4 ? naq : 0;
        real s4 = (kMirror ? rec.w3k4 : rec.w1k4) * s_nspec[row0 + ja4_0];
        s4 = fast_detail::fma_f(kMirror ? rec.w4k4 : rec.w2k4, s_nspec[row0 + step + ja4_0], s4);
        s4 = fast_detail::fma_f(kMirror ? rec.w1k4 : rec.w3k4, s_nspec[row0 + ja4p_0], s4);
        s4 = fast_detail::fma_f(kMirror ? rec.w2k4 : rec.w4k4, s_nspec[row0 + step + ja4p_0], s4);
        if (!in4) s4 *= (kSwapK ? rec.t2 : rec.t4) * t_scale;
        qn4 = s4;
      }
    }

    const real nprod = fast_detail::fma_f(qn13p, qn4 - qn2, (qn2 * qn4) * qn13d);
    t13 = fast_detail::fma_f(rec.zz, nprod, t13);
  }
  return t13;
}

SWG_FN real eval_deep_locus_partial(const XnlRec48* __restrict__ recs, uint32_t rec_off, int32_t nloc,
                                    const real* __restrict__ s_nspec, int32_t nkq, int32_t naq,
                                    int32_t ik1, int32_t ibeta, int32_t itrans, real t_scale,
                                    real qn13p, real qn13d, int32_t il_beg, int32_t il_step) {
  if (itrans == 2) {
    return eval_locus_partial_t<false, true, false>(recs, rec_off, nloc, s_nspec, nkq, naq, ik1, ibeta,
                                                    t_scale, qn13p, qn13d, il_beg, il_step);
  }
  if (itrans == 6) {
    return eval_locus_partial_t<false, true, true>(recs, rec_off, nloc, s_nspec, nkq, naq, ik1, ibeta,
                                                   t_scale, qn13p, qn13d, il_beg, il_step);
  }
  return eval_locus_partial_t<false, false, false>(recs, rec_off, nloc, s_nspec, nkq, naq, ik1, ibeta,
                                                   t_scale, qn13p, qn13d, il_beg, il_step);
}

SWG_FN real eval_froude_locus_partial(const XnlRec48* __restrict__ recs, uint32_t rec_off, int32_t nloc,
                                      const real* __restrict__ s_nspec, int32_t nkq, int32_t naq,
                                      int32_t idx_off, int32_t ibeta, int32_t itrans, real inv_kmax_m_pow,
                                      real qn13p, real qn13d, int32_t il_beg, int32_t il_step) {
  if (itrans == 2) {
    return eval_locus_partial_t<true, true, false>(recs, rec_off, nloc, s_nspec, nkq, naq, idx_off, ibeta,
                                                   inv_kmax_m_pow, qn13p, qn13d, il_beg, il_step);
  }
  if (itrans == 6) {
    return eval_locus_partial_t<true, true, true>(recs, rec_off, nloc, s_nspec, nkq, naq, idx_off, ibeta,
                                                  inv_kmax_m_pow, qn13p, qn13d, il_beg, il_step);
  }
  return eval_locus_partial_t<true, false, false>(recs, rec_off, nloc, s_nspec, nkq, naq, idx_off, ibeta,
                                                  inv_kmax_m_pow, qn13p, qn13d, il_beg, il_step);
}

SWG_FN real nhat_deep_at(const real* __restrict__ s_nhat, int32_t nkq, int32_t ik1, uint8_t enc,
                         real t_base, real t_scale) {
  if (enc == 0u) return real(0.0f);
  const int32_t tik = ik1 + (static_cast<int32_t>(enc) - kXnlFastRelIkBias);
  if (tik < 1) return real(0.0f);
  if (tik >= nkq) return s_nhat[nkq - 1] * t_base * t_scale;
  return fast_detail::fmax_f(s_nhat[tik - 1], s_nhat[tik]);
}

SWG_FN real nsec_deep_at(const real* __restrict__ s_nsec, int32_t nkq, int32_t sec_w, int32_t ik1,
                         uint8_t enc, int32_t ja1b, real t_base, real t_scale) {
  if (enc == 0u) return real(0.0f);
  const int32_t tik = ik1 + (static_cast<int32_t>(enc) - kXnlFastRelIkBias);
  if (tik < 1) return real(0.0f);
  const int32_t sc = ((ja1b - 1) / sec_w) % kXnlFastNumSectors;
  if (tik >= nkq) return s_nsec[(nkq - 1) * kXnlFastNumSectors + sc] * t_base * t_scale;
  return fast_detail::fmax_f(s_nsec[(tik - 1) * kXnlFastNumSectors + sc],
                             s_nsec[tik * kXnlFastNumSectors + sc]);
}

SWG_FN real nhat_froude_at(const real* __restrict__ s_nhat, int32_t nkq, int32_t idx_off, int32_t m_ik,
                           real tkp, real inv_kmax_m_pow) {
  if (m_ik == 0) return real(0.0f);
  const int32_t tik = m_ik - idx_off;
  if (tik < 1) return real(0.0f);
  if (tik >= nkq) return s_nhat[nkq - 1] * tkp * inv_kmax_m_pow;
  return fast_detail::fmax_f(s_nhat[tik - 1], s_nhat[tik]);
}

SWG_FN real nsec_froude_at(const real* __restrict__ s_nsec, int32_t nkq, int32_t sec_w, int32_t idx_off,
                           int32_t m_ik, int32_t ja1b, real tkp, real inv_kmax_m_pow) {
  if (m_ik == 0) return real(0.0f);
  const int32_t tik = m_ik - idx_off;
  if (tik < 1) return real(0.0f);
  const int32_t sc = ((ja1b - 1) / sec_w) % kXnlFastNumSectors;
  if (tik >= nkq) return s_nsec[(nkq - 1) * kXnlFastNumSectors + sc] * tkp * inv_kmax_m_pow;
  return fast_detail::fmax_f(s_nsec[(tik - 1) * kXnlFastNumSectors + sc],
                             s_nsec[tik * kXnlFastNumSectors + sc]);
}

// Fast Mode-2 device math wrappers (used ONLY in explicitly opted-in Mode 2; Mode 1 keeps strict glibc).
SWG_FN real fast_powf(real x, real y) {
#if defined(__CUDA_ARCH__)
  return powf(x, y);
#else
  return math::strict::powf(x, y);
#endif
}

SWG_FN real fast_expf(real x) {
#if defined(__CUDA_ARCH__)
  return expf(x);
#else
  return math::strict::expf(x);
#endif
}

SWG_FN real fast_cmpcg(real sigma, real depth, real grav) {
  const real k = xnl_z_wnumb(sigma, depth, grav);
  if (depth <= real(0.0f) || sigma <= real(0.0f)) return real(-10.0f);
  const real dk = depth * k;
  if (dk > real(30.0f)) return grav / (real(2.0f) * sigma);
#if defined(__CUDA_ARCH__)
  return (sigma / k) * (real(0.5f) + dk / sinhf(real(2.0f) * dk));
#else
  return xnl_z_cmpcg(sigma, depth, grav);
#endif
}

// In-SMEM Q_ADDTAIL in SWAN [ik0 * naq + ia0] layout (matches xnl_q_addtail verbatim).
SWG_FN void apply_addtail_swan_layout(real* __restrict__ s_xnl, const real* __restrict__ q_sig,
                                      int32_t nkq, int32_t naq, int32_t isig_tail, real qf_tail,
                                      int32_t tid, int32_t stride) {
  const real x_tail = (real(11.0f) + real(3.0f) * qf_tail) - real(1.0f);
  const real sig_ref = q_sig[isig_tail];
  for (int32_t is0 = isig_tail + 1; is0 < nkq; ++is0) {
    const real xt = fast_powf(q_sig[is0] / sig_ref, x_tail);
    for (int32_t ia0 = tid; ia0 < naq; ia0 += stride) {
      s_xnl[is0 * naq + ia0] = s_xnl[isig_tail * naq + ia0] * xt;
    }
  }
}

// Compute Q_DSCALE factor in SWAN [ik0 * naq + ia0] layout (matches mod_xnl4v5.ftn90:2678-2827).
SWG_FN real compute_dscale_from_sums(real sum0, real sumk, real depth) {
  if (sum0 > real(0.0f)) {
    const real r = sum0 / sumk;
    const real kms = r * r;
    const real kd = fast_detail::fmax_f(real(0.5f), real(0.75f) * kms * depth);
    const real c56 = real(5.0f) / real(6.0f);
    const real c54 = real(-5.0f) / real(4.0f);
    return real(1.0f) + (real(5.5f) / kd) * (real(1.0f) - c56 * kd) * fast_expf(c54 * kd);
  }
  return real(1.0f);
}

}  // namespace fast_cuda_detail

// =========================================================================================================
// 2. Host/CPU Reference Mode-2 Evaluators (Deep F1 & Finite-Depth F4; exact algorithmic match to CUDA!)
// =========================================================================================================

template <bool kMutants = false>
inline XnlPlanStatus xnl_fast_deep_point_cpu(const XnlFastDeepPlanView& plan, const XnlFastKnobs& knobs,
                                             XnlMode requested_mode, bool explicit_opt_in,
                                             const real* ac2_swan, real depth, real emax_scale,
                                             bool elide_dead_tail, real* memnl4_swan_out,
                                             real* pretail_xnl_out, uint32_t* events_out,
                                             int64_t* locus_evals_out = nullptr,
                                             int32_t mutant = kXnlCrownMutNone) {
  const XnlPlanStatus adm = xnl_fast_check_opt_in<kMutants>(plan.cfg, requested_mode, explicit_opt_in, mutant);
  if (adm != XnlPlanStatus::kOk) return adm;

  const XnlSpectralView& sp = plan.base_spec;
  const int32_t nkq = plan.nkq;
  const int32_t naq = plan.naq;
  const int32_t nbins = nkq * naq;
  uint32_t ev = kXnlCrownFastDeepCollapse;

  if (depth < plan.cfg.q_mindepth) {
    for (int32_t i = 0; i < nbins; ++i) memnl4_swan_out[i] = real(0.0f);
    if (pretail_xnl_out) {
      for (int32_t i = 0; i < nbins; ++i) pretail_xnl_out[i] = real(0.0f);
    }
    if (events_out) *events_out = kXnlCrownNone;
    return XnlPlanStatus::kOk;
  }

  std::vector<real> s_nspec(static_cast<size_t>(nbins), real(0.0f));
  std::vector<real> s_xnl(static_cast<size_t>(nbins), real(0.0f));
  std::vector<real> s_nhat(static_cast<size_t>(nkq), real(0.0f));
  std::vector<real> cg(static_cast<size_t>(nkq), real(0.0f));

  real qn_max = real(-1.0e38f);
  for (int32_t ik0 = 0; ik0 < nkq; ++ik0) {
    cg[static_cast<size_t>(ik0)] = xnl_z_cmpcg(sp.q_sig[ik0], plan.cfg.q_maxdepth, plan.cfg.q_grav);
    real rm = real(0.0f);
    for (int32_t ia0 = 0; ia0 < naq; ++ia0) {
      const real a_val = ac2_swan[ik0 * naq + ia0] * emax_scale;
      const real nv = (a_val / sp.q_k[ik0]) * cg[static_cast<size_t>(ik0)];
      s_nspec[static_cast<size_t>(ik0 * naq + ia0)] = nv;
      if (nv > rm) rm = nv;
      if (nv > qn_max) qn_max = nv;
    }
    s_nhat[static_cast<size_t>(ik0)] = rm;
  }

  // Warmup order: peak ring, momentum-peak ring, and immediate neighbors (4 rings) -> exact s_ref, e_ref, p_ref.
  int32_t ik_peak = 1, ik_mpeak = 1;
  double best_s = -1.0, best_p = -1.0;
  for (int32_t ik = 1; ik <= nkq; ++ik) {
    const double n = static_cast<double>(s_nhat[static_cast<size_t>(ik - 1)]);
    const double ps = n * n * n * std::pow(static_cast<double>(sp.q_k[ik - 1]), 10.0);
    const double pm = ps * static_cast<double>(sp.q_k[ik - 1]) * static_cast<double>(sp.q_dsig[ik - 1]);
    if (ps > best_s) { best_s = ps; ik_peak = ik; }
    if (pm > best_p) { best_p = pm; ik_mpeak = ik; }
  }
  std::vector<uint8_t> vis(static_cast<size_t>(nkq + 1), 0u);
  std::vector<int32_t> order;
  order.reserve(static_cast<size_t>(nkq));
  auto push_ik = [&](int32_t k) {
    if (k >= 1 && k <= nkq && !vis[static_cast<size_t>(k)]) {
      vis[static_cast<size_t>(k)] = 1u;
      order.push_back(k);
    }
  };
  push_ik(ik_peak);
  push_ik(ik_mpeak);
  push_ik(ik_peak - 1);
  push_ik(ik_peak + 1);
  for (int32_t k = 1; k <= nkq; ++k) push_ik(k);

  const bool do_tail_elide = elide_dead_tail && (plan.cfg.iq_tail == 1) && (pretail_xnl_out == nullptr);
  if (do_tail_elide) ev |= kXnlCrownDeadTailElided;

  real s_ref = real(0.0f), e_ref = real(0.0f), p_ref = real(0.0f);
  int32_t rings_done = 0;
  int64_t loc_evals = 0;
  bool any_pruned = false;

  for (int32_t ik1 : order) {
    const real zz_sc = plan.lam75[ik1 - 1];
    const real t_sc = plan.tail_scale[ik1 - 1];
    const real jac1 = sp.q_k[ik1 - 1] / cg[static_cast<size_t>(ik1 - 1)];
    const real ew1 = sp.q_sig[ik1 - 1] * sp.q_dsig[ik1 - 1] * sp.q_delta;
    const real pw1 = sp.q_k[ik1 - 1] * sp.q_dsig[ik1 - 1] * sp.q_delta;
    const real nh1 = s_nhat[static_cast<size_t>(ik1 - 1)];

    for (int32_t dk = 0; dk <= plan.max_dk; ++dk) {
      const int32_t ik3 = ik1 + dk;
      if (ik3 > nkq) break;
      if (do_tail_elide && (ik1 - 1 > plan.isig_tail) && (ik3 - 1 > plan.isig_tail)) continue;
      if (sp.q_k[ik3 - 1] / sp.q_k[ik1 - 1] > plan.cfg.qf_krat) continue;

      const real qn_min = plan.cfg.qf_frac * qn_max * sp.q_kpow[ik3 - 1];
      const real w1_fac = sp.q_k[ik3 - 1] * sp.q_delta * sp.q_dk[ik3 - 1];
      const real w3_fac = sp.q_k[ik1 - 1] * sp.q_delta * sp.q_dk[ik1 - 1];
      const real jac3 = sp.q_k[ik3 - 1] / cg[static_cast<size_t>(ik3 - 1)];
      const real ew3 = sp.q_sig[ik3 - 1] * sp.q_dsig[ik3 - 1] * sp.q_delta;
      const real pw3 = sp.q_k[ik3 - 1] * sp.q_dsig[ik3 - 1] * sp.q_delta;
      const real nh3 = s_nhat[static_cast<size_t>(ik3 - 1)];

      const bool can_prune = knobs.enable_f2_class_pruning && (rings_done >= 4) &&
                             (s_ref > real(0.0f)) && (e_ref > real(0.0f)) && (p_ref > real(0.0f)) &&
                             (knobs.prune_eps > real(0.0f));
      real norm_mult = real(0.0f);
      if (can_prune) {
        const real s_mult = fast_detail::fmax_f(w1_fac * jac1, w3_fac * jac3);
        const real e_mult = fast_detail::fmax_f(w1_fac * jac1 * ew1, w3_fac * jac3 * ew3);
        const real p_mult = fast_detail::fmax_f(w1_fac * jac1 * pw1, w3_fac * jac3 * pw3);
        norm_mult = fast_detail::fmax_f(s_mult / s_ref, fast_detail::fmax_f(e_mult / e_ref, p_mult / p_ref));
      }

      for (int32_t amem = 1; amem <= plan.max_amem; ++amem) {
        const int32_t da = amem - 1;
        if (dk == 0 && da == 0) continue;
        const int16_t cidx = plan.class_lookup[dk * plan.max_amem + (amem - 1)];
        if (cidx < 0) continue;
        const XnlClassDesc& cd = plan.classes[cidx];
        const int32_t nloc = static_cast<int32_t>(cd.nloc);
        if (nloc <= 0) continue;
        if (nh1 < qn_min && nh3 < qn_min) continue;

        const real zz_c = zz_sc * ((dk == 0 && da * 2 != naq) ? real(2.0f) : real(1.0f));
        real cls_A_sc = real(0.0f), cls_B_sc = real(0.0f);
        if (can_prune) {
          real sA = real(0.0f), sB = real(0.0f);
          for (int32_t il = 0; il < nloc; ++il) {
            const XnlRec48& rec = plan.records[cd.rec_offset + static_cast<uint32_t>(il)];
            const real nh2 = fast_cuda_detail::nhat_deep_at(s_nhat.data(), nkq, ik1, rec.ik2, rec.t2, t_sc);
            const real nh4 = fast_cuda_detail::nhat_deep_at(s_nhat.data(), nkq, ik1, rec.ik4, rec.t4, t_sc);
            const real az = fast_detail::fabs_f(rec.zz) * zz_c;
            sA += az * (nh2 + nh4);
            sB += az * nh2 * nh4;
          }
          cls_A_sc = real(2.0f) * sA * norm_mult;
          cls_B_sc = real(2.0f) * sB * norm_mult;
          if (nh1 * nh3 * cls_A_sc + (nh1 + nh3) * cls_B_sc <= knobs.prune_eps) {
            any_pruned = true;
            continue;
          }
        }

        const int32_t n_signs = (dk == 0 || da == 0 || (da * 2 == naq)) ? 1 : 2;
        for (int32_t sg = 0; sg < n_signs; ++sg) {
          const int32_t s_da = (sg == 0) ? da : -da;
          const int32_t itrans = (dk > 0) ? ((s_da >= 0) ? 1 : 2) : 5;

          for (int32_t ia1 = 1; ia1 <= naq; ++ia1) {
            const int32_t ia3 = fast_detail::wrap_dir_1b(ia1 + s_da, naq);
            const real qn1 = s_nspec[static_cast<size_t>((ik1 - 1) * naq + (ia1 - 1))];
            const real qn3 = s_nspec[static_cast<size_t>((ik3 - 1) * naq + (ia3 - 1))];
            if (qn1 < qn_min && qn3 < qn_min) continue;
            if (can_prune) {
              const real pb = qn1 * qn3 * cls_A_sc + (qn1 + qn3) * cls_B_sc;
              if (pb <= knobs.prune_eps) {
                any_pruned = true;
                continue;
              }
            }
            loc_evals += nloc;
            const real t_raw = fast_cuda_detail::eval_deep_locus_partial(
                plan.records, cd.rec_offset, nloc, s_nspec.data(), nkq, naq, ik1, ia1 - 1, itrans,
                t_sc, qn1 * qn3, qn3 - qn1, 0, 1);
            const real t13 = (real(2.0f) * zz_c) * t_raw;
            s_xnl[static_cast<size_t>((ik1 - 1) * naq + (ia1 - 1))] += t13 * w1_fac;
            s_xnl[static_cast<size_t>((ik3 - 1) * naq + (ia3 - 1))] -= t13 * w3_fac;
          }
        }
      }
    }

    ++rings_done;
    if (rings_done == 4) {
      real sr = real(0.0f), er = real(0.0f), pr = real(0.0f);
      for (int32_t ik0 = 0; ik0 < nkq; ++ik0) {
        const real jac = sp.q_k[ik0] / cg[static_cast<size_t>(ik0)];
        const real w = sp.q_dsig[ik0] * sp.q_delta;
        for (int32_t ia0 = 0; ia0 < naq; ++ia0) {
          const real s = fast_detail::fabs_f(s_xnl[static_cast<size_t>(ik0 * naq + ia0)] * jac);
          if (s > sr) sr = s;
          er += s * sp.q_sig[ik0] * w;
          pr += s * sp.q_k[ik0] * w;
        }
      }
      s_ref = sr;
      e_ref = er;
      p_ref = pr;
    }
  }

  if (any_pruned) ev |= kXnlCrownFastClassPruned;

  // Convert to (sigma, theta)
  for (int32_t ik0 = 0; ik0 < nkq; ++ik0) {
    const real jac = sp.q_k[ik0] / cg[static_cast<size_t>(ik0)];
    for (int32_t ia0 = 0; ia0 < naq; ++ia0) {
      s_xnl[static_cast<size_t>(ik0 * naq + ia0)] *= jac;
    }
  }
  if (pretail_xnl_out) {
    for (int32_t ik0 = 0; ik0 < nkq; ++ik0) {
      for (int32_t ia0 = 0; ia0 < naq; ++ia0) {
        pretail_xnl_out[ia0 * nkq + ik0] = s_xnl[static_cast<size_t>(ik0 * naq + ia0)];
      }
    }
  }
  if (plan.cfg.iq_tail == 1) {
    fast_cuda_detail::apply_addtail_swan_layout(s_xnl.data(), sp.q_sig, nkq, naq, plan.isig_tail,
                                                plan.cfg.qf_tail, 0, 1);
  }
  if (plan.cfg.iq_dscale == 1) {
    real sum0 = real(0.0f), sumk = real(0.0f);
    for (int32_t ik0 = 0; ik0 < nkq; ++ik0) {
      const real kk = xnl_z_wnumb(sp.q_sig[ik0], depth, plan.cfg.q_grav);
      const real inv_sqk = real(1.0f) / math::detail::sqrt_f(kk);
      const real w = sp.q_dsig[ik0] * sp.q_delta;
      for (int32_t ia0 = 0; ia0 < naq; ++ia0) {
        const real dnn = (ac2_swan[ik0 * naq + ia0] * emax_scale) * w;
        sum0 += dnn;
        sumk += inv_sqk * dnn;
      }
    }
    const real q_dfac = fast_cuda_detail::compute_dscale_from_sums(sum0, sumk, depth);
    for (int32_t i = 0; i < nbins; ++i) s_xnl[static_cast<size_t>(i)] *= q_dfac;
  }

  for (int32_t i = 0; i < nbins; ++i) memnl4_swan_out[i] = s_xnl[static_cast<size_t>(i)];
  if (events_out) *events_out = ev;
  if (locus_evals_out) *locus_evals_out = loc_evals;
  return XnlPlanStatus::kOk;
}

template <bool kMutants = false>
inline XnlPlanStatus xnl_fast_froude_point_cpu(const XnlFastFroudePlanView& fv, const XnlFastKnobs& knobs,
                                               XnlMode requested_mode, bool explicit_opt_in,
                                               const real* ac2_swan, real depth, real emax_scale,
                                               bool elide_dead_tail, real* memnl4_swan_out,
                                               real* pretail_xnl_out, uint32_t* events_out,
                                               int64_t* locus_evals_out = nullptr,
                                               int32_t mutant = kXnlCrownMutNone) {
  const XnlConfig& cfg = fv.ladder.master_plan.cfg;
  const XnlPlanStatus adm = xnl_fast_check_opt_in<kMutants>(cfg, requested_mode, explicit_opt_in, mutant);
  if (adm != XnlPlanStatus::kOk) return adm;

  const int32_t nkq = fv.nkq;
  const int32_t naq = fv.naq;
  const int32_t nbins = nkq * naq;
  uint32_t ev = kXnlCrownFastFroudeLadder;

  if (depth < cfg.q_mindepth) {
    for (int32_t i = 0; i < nbins; ++i) memnl4_swan_out[i] = real(0.0f);
    if (pretail_xnl_out) {
      for (int32_t i = 0; i < nbins; ++i) pretail_xnl_out[i] = real(0.0f);
    }
    if (events_out) *events_out = kXnlCrownNone;
    return XnlPlanStatus::kOk;
  }

  // O(1) zero-rebuild Froude depth lookup FIRST so dispersion arrays match h_eff self-consistently!
  const XnlFroudeLookup fl = xnl_froude_lookup_depth(fv, depth);
  if (fl.clamped) ev |= kXnlCrownFastBathyGuardFallback;
  const int32_t m_idx = fl.master_m;
  const int32_t idx_off = fl.idx_off;
  const int32_t n_shifts = fv.s_max - fv.s_min + 1;
  const real inv_kmax_m_pow = fv.inv_kmax_m_pow[m_idx * n_shifts + idx_off];
  const real* k_ext_m = fv.k_ext_flat + static_cast<size_t>(m_idx) * static_cast<size_t>(fv.n_ext);
  const size_t per_master_lkp = static_cast<size_t>(fv.n_ext) * static_cast<size_t>(fv.max_dk + 1) * static_cast<size_t>(fv.max_amem);
  const int32_t* lkp_m = fv.class_lookup + static_cast<size_t>(m_idx) * per_master_lkp;

  // Table-consistent dispersion arrays at fl.h_eff (guarantees exact conservation matching M1(h_eff)!)
  const XnlSpectralView& bsp = fv.ladder.master_plan.base_spec;
  std::vector<real> q_f(static_cast<size_t>(nkq)), q_df(static_cast<size_t>(nkq));
  std::vector<real> q_sig(static_cast<size_t>(nkq)), q_dsig(static_cast<size_t>(nkq));
  std::vector<real> q_k(static_cast<size_t>(nkq)), q_dk(static_cast<size_t>(nkq));
  std::vector<real> q_kpow(static_cast<size_t>(nkq)), q_cg(static_cast<size_t>(nkq));
  std::vector<real> q_a(static_cast<size_t>(naq)), q_ad(static_cast<size_t>(naq));
  XnlSpectralView sp{};
  xnl_q_init_arrays(cfg, nkq, naq, bsp.q_sig[0], bsp.q_sig[nkq - 1], fl.h_eff,
                    q_f.data(), q_df.data(), q_sig.data(), q_dsig.data(), q_k.data(), q_dk.data(),
                    q_kpow.data(), q_cg.data(), nullptr, nullptr, q_a.data(), q_ad.data(), &sp);

  std::vector<real> s_nspec(static_cast<size_t>(nbins), real(0.0f));
  std::vector<real> s_xnl(static_cast<size_t>(nbins), real(0.0f));
  std::vector<real> s_nhat(static_cast<size_t>(nkq), real(0.0f));

  real qn_max = real(-1.0e38f);
  for (int32_t ik0 = 0; ik0 < nkq; ++ik0) {
    real rm = real(0.0f);
    for (int32_t ia0 = 0; ia0 < naq; ++ia0) {
      const real a_val = ac2_swan[ik0 * naq + ia0] * emax_scale;
      const real nv = (a_val / q_k[static_cast<size_t>(ik0)]) * q_cg[static_cast<size_t>(ik0)];
      s_nspec[static_cast<size_t>(ik0 * naq + ia0)] = nv;
      if (nv > rm) rm = nv;
      if (nv > qn_max) qn_max = nv;
    }
    s_nhat[static_cast<size_t>(ik0)] = rm;
  }

  int32_t ik_peak = 1, ik_mpeak = 1;
  double best_s = -1.0, best_p = -1.0;
  for (int32_t ik = 1; ik <= nkq; ++ik) {
    const double n = static_cast<double>(s_nhat[static_cast<size_t>(ik - 1)]);
    const double ps = n * n * n * std::pow(static_cast<double>(q_k[static_cast<size_t>(ik - 1)]), 10.0);
    const double pm = ps * static_cast<double>(q_k[static_cast<size_t>(ik - 1)]) * static_cast<double>(q_dsig[static_cast<size_t>(ik - 1)]);
    if (ps > best_s) { best_s = ps; ik_peak = ik; }
    if (pm > best_p) { best_p = pm; ik_mpeak = ik; }
  }

  // Conservation-invariant analytical peak-k scalar correction between h_eff and physical depth h!
  const real k_p_phys = xnl_z_wnumb(q_sig[static_cast<size_t>(ik_peak - 1)], depth, cfg.q_grav);
  const real k_p_eff = k_ext_m[ik_peak - 1 + idx_off] * fl.k_scale;
  const real scalar_corr = (fv.peak_k_exp > real(0.0f) && k_p_eff > real(0.0f))
                               ? math::strict::powf(k_p_phys / k_p_eff, fv.peak_k_exp)
                               : real(1.0f);
  const real zz_sc = fl.zz_scale * scalar_corr;

  std::vector<uint8_t> vis(static_cast<size_t>(nkq + 1), 0u);
  std::vector<int32_t> order;
  order.reserve(static_cast<size_t>(nkq));
  auto push_ik = [&](int32_t k) {
    if (k >= 1 && k <= nkq && !vis[static_cast<size_t>(k)]) {
      vis[static_cast<size_t>(k)] = 1u;
      order.push_back(k);
    }
  };
  push_ik(ik_peak);
  push_ik(ik_mpeak);
  push_ik(ik_peak - 1);
  push_ik(ik_peak + 1);
  for (int32_t k = 1; k <= nkq; ++k) push_ik(k);

  const bool do_tail_elide = elide_dead_tail && (cfg.iq_tail == 1) && (pretail_xnl_out == nullptr);
  if (do_tail_elide) ev |= kXnlCrownDeadTailElided;

  real s_ref = real(0.0f), e_ref = real(0.0f), p_ref = real(0.0f);
  int32_t rings_done = 0;
  int64_t loc_evals = 0;
  bool any_pruned = false;

  const XnlClassDesc* all_classes = fv.ladder.master_plan.classes;
  const XnlRec48* all_records = fv.ladder.master_plan.records;

  for (int32_t ik1 : order) {
    const int32_t j1 = ik1 + idx_off;
    const real jac1 = q_k[static_cast<size_t>(ik1 - 1)] / q_cg[static_cast<size_t>(ik1 - 1)];
    const real ew1 = q_sig[static_cast<size_t>(ik1 - 1)] * q_dsig[static_cast<size_t>(ik1 - 1)] * sp.q_delta;
    const real pw1 = q_k[static_cast<size_t>(ik1 - 1)] * q_dsig[static_cast<size_t>(ik1 - 1)] * sp.q_delta;
    const real nh1 = s_nhat[static_cast<size_t>(ik1 - 1)];

    for (int32_t dk = 0; dk <= fv.max_dk; ++dk) {
      const int32_t ik3 = ik1 + dk;
      if (ik3 > nkq) break;
      if (do_tail_elide && (ik1 - 1 > fv.isig_tail) && (ik3 - 1 > fv.isig_tail)) continue;
      if (q_k[static_cast<size_t>(ik3 - 1)] / q_k[static_cast<size_t>(ik1 - 1)] > cfg.qf_krat) continue;

      const real qn_min = cfg.qf_frac * qn_max * q_kpow[static_cast<size_t>(ik3 - 1)];
      const real w1_fac = q_k[static_cast<size_t>(ik3 - 1)] * sp.q_delta * q_dk[static_cast<size_t>(ik3 - 1)];
      const real w3_fac = q_k[static_cast<size_t>(ik1 - 1)] * sp.q_delta * q_dk[static_cast<size_t>(ik1 - 1)];
      const real jac3 = q_k[static_cast<size_t>(ik3 - 1)] / q_cg[static_cast<size_t>(ik3 - 1)];
      const real ew3 = q_sig[static_cast<size_t>(ik3 - 1)] * q_dsig[static_cast<size_t>(ik3 - 1)] * sp.q_delta;
      const real pw3 = q_k[static_cast<size_t>(ik3 - 1)] * q_dsig[static_cast<size_t>(ik3 - 1)] * sp.q_delta;
      const real nh3 = s_nhat[static_cast<size_t>(ik3 - 1)];

      const bool can_prune = knobs.enable_f2_class_pruning && (rings_done >= 4) &&
                             (s_ref > real(0.0f)) && (e_ref > real(0.0f)) && (p_ref > real(0.0f)) &&
                             (knobs.prune_eps > real(0.0f));
      real norm_mult = real(0.0f);
      if (can_prune) {
        const real s_mult = fast_detail::fmax_f(w1_fac * jac1, w3_fac * jac3);
        const real e_mult = fast_detail::fmax_f(w1_fac * jac1 * ew1, w3_fac * jac3 * ew3);
        const real p_mult = fast_detail::fmax_f(w1_fac * jac1 * pw1, w3_fac * jac3 * pw3);
        norm_mult = fast_detail::fmax_f(s_mult / s_ref, fast_detail::fmax_f(e_mult / e_ref, p_mult / p_ref));
      }

      for (int32_t amem = 1; amem <= fv.max_amem; ++amem) {
        const int32_t da = amem - 1;
        if (dk == 0 && da == 0) continue;
        const size_t lidx = static_cast<size_t>(((j1 - 1) * (fv.max_dk + 1) + dk) * fv.max_amem + (amem - 1));
        const int32_t cidx = lkp_m[lidx];
        if (cidx < 0) continue;
        const XnlClassDesc& cd = all_classes[cidx];
        const int32_t nloc = static_cast<int32_t>(cd.nloc);
        if (nloc <= 0) continue;
        if (nh1 < qn_min && nh3 < qn_min) continue;

        const real zz_c = zz_sc * ((dk == 0 && da * 2 != naq) ? real(2.0f) : real(1.0f));
        real cls_A_sc = real(0.0f), cls_B_sc = real(0.0f);
        if (can_prune) {
          real sA = real(0.0f), sB = real(0.0f);
          for (int32_t il = 0; il < nloc; ++il) {
            const XnlRec48& rec = all_records[cd.rec_offset + static_cast<uint32_t>(il)];
            const real nh2 = fast_cuda_detail::nhat_froude_at(s_nhat.data(), nkq, idx_off,
                                                              static_cast<int32_t>(rec.ik2), rec.t2, inv_kmax_m_pow);
            const real nh4 = fast_cuda_detail::nhat_froude_at(s_nhat.data(), nkq, idx_off,
                                                              static_cast<int32_t>(rec.ik4), rec.t4, inv_kmax_m_pow);
            const real az = fast_detail::fabs_f(rec.zz) * zz_c;
            sA += az * (nh2 + nh4);
            sB += az * nh2 * nh4;
          }
          cls_A_sc = real(2.0f) * sA * norm_mult;
          cls_B_sc = real(2.0f) * sB * norm_mult;
          if (nh1 * nh3 * cls_A_sc + (nh1 + nh3) * cls_B_sc <= knobs.prune_eps) {
            any_pruned = true;
            continue;
          }
        }

        const int32_t n_signs = (dk == 0 || da == 0 || (da * 2 == naq)) ? 1 : 2;
        for (int32_t sg = 0; sg < n_signs; ++sg) {
          const int32_t s_da = (sg == 0) ? da : -da;
          const int32_t itrans = (dk > 0) ? ((s_da >= 0) ? 1 : 2) : 5;

          for (int32_t ia1 = 1; ia1 <= naq; ++ia1) {
            const int32_t ia3 = fast_detail::wrap_dir_1b(ia1 + s_da, naq);
            const real qn1 = s_nspec[static_cast<size_t>((ik1 - 1) * naq + (ia1 - 1))];
            const real qn3 = s_nspec[static_cast<size_t>((ik3 - 1) * naq + (ia3 - 1))];
            if (qn1 < qn_min && qn3 < qn_min) continue;
            if (can_prune) {
              const real pb = qn1 * qn3 * cls_A_sc + (qn1 + qn3) * cls_B_sc;
              if (pb <= knobs.prune_eps) {
                any_pruned = true;
                continue;
              }
            }
            loc_evals += nloc;
            const real t_raw = fast_cuda_detail::eval_froude_locus_partial(
                all_records, cd.rec_offset, nloc, s_nspec.data(), nkq, naq, idx_off, ia1 - 1, itrans,
                inv_kmax_m_pow, qn1 * qn3, qn3 - qn1, 0, 1);
            const real t13 = (real(2.0f) * zz_c) * t_raw;
            s_xnl[static_cast<size_t>((ik1 - 1) * naq + (ia1 - 1))] += t13 * w1_fac;
            s_xnl[static_cast<size_t>((ik3 - 1) * naq + (ia3 - 1))] -= t13 * w3_fac;
          }
        }
      }
    }

    ++rings_done;
    if (rings_done == 4) {
      real sr = real(0.0f), er = real(0.0f), pr = real(0.0f);
      for (int32_t ik0 = 0; ik0 < nkq; ++ik0) {
        const real jac = q_k[static_cast<size_t>(ik0)] / q_cg[static_cast<size_t>(ik0)];
        const real w = q_dsig[static_cast<size_t>(ik0)] * sp.q_delta;
        for (int32_t ia0 = 0; ia0 < naq; ++ia0) {
          const real s = fast_detail::fabs_f(s_xnl[static_cast<size_t>(ik0 * naq + ia0)] * jac);
          if (s > sr) sr = s;
          er += s * q_sig[static_cast<size_t>(ik0)] * w;
          pr += s * q_k[static_cast<size_t>(ik0)] * w;
        }
      }
      s_ref = sr;
      e_ref = er;
      p_ref = pr;
    }
  }

  if (any_pruned) ev |= kXnlCrownFastClassPruned;

  for (int32_t ik0 = 0; ik0 < nkq; ++ik0) {
    const real jac = q_k[static_cast<size_t>(ik0)] / q_cg[static_cast<size_t>(ik0)];
    for (int32_t ia0 = 0; ia0 < naq; ++ia0) {
      s_xnl[static_cast<size_t>(ik0 * naq + ia0)] *= jac;
    }
  }
  if (pretail_xnl_out) {
    for (int32_t ik0 = 0; ik0 < nkq; ++ik0) {
      for (int32_t ia0 = 0; ia0 < naq; ++ia0) {
        pretail_xnl_out[ia0 * nkq + ik0] = s_xnl[static_cast<size_t>(ik0 * naq + ia0)];
      }
    }
  }
  if (cfg.iq_tail == 1) {
    fast_cuda_detail::apply_addtail_swan_layout(s_xnl.data(), q_sig.data(), nkq, naq, fv.isig_tail,
                                                cfg.qf_tail, 0, 1);
  }

  for (int32_t i = 0; i < nbins; ++i) memnl4_swan_out[i] = s_xnl[static_cast<size_t>(i)];
  if (events_out) *events_out = ev;
  if (locus_evals_out) *locus_evals_out = loc_evals;
  return XnlPlanStatus::kOk;
}

// =========================================================================================================
// 3. Zero-Global-Pair-Scratch Mode-2 CUDA Kernels (<= 64 regs, 0 spills on sm_61 & sm_120, ~10.9 KiB SMEM!)
// =========================================================================================================
#if defined(__CUDACC__)

namespace fast_cuda_detail {

__device__ __forceinline__ real warp_sum_f(real v) {
  v += __shfl_down_sync(0xffffffffu, v, 16);
  v += __shfl_down_sync(0xffffffffu, v, 8);
  v += __shfl_down_sync(0xffffffffu, v, 4);
  v += __shfl_down_sync(0xffffffffu, v, 2);
  v += __shfl_down_sync(0xffffffffu, v, 1);
  return __shfl_sync(0xffffffffu, v, 0);
}

__device__ __forceinline__ real warp_max_f(real v) {
  v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, 16));
  v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, 8));
  v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, 4));
  v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, 2));
  v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, 1));
  return __shfl_sync(0xffffffffu, v, 0);
}

struct FastWarpJob {
  uint32_t rec_off;
  int32_t nloc;
  int32_t ik1;
  int32_t ik3;
  int32_t idx_off;
  int32_t s_da;
  int32_t itrans;
  int32_t can_prune;
  real zz_sc;
  real tail_param;
  real qn_min;
  real w1_fac;
  real w3_fac;
  real cls_A_sc;
  real cls_B_sc;
  real prune_eps;
};
static_assert(sizeof(FastWarpJob) == 64, "FastWarpJob must be 64 bytes");

// Warp-cooperative execution of one class using FastWarpJob in SMEM (keeps sm_61 <= 64 regs, 0 spills!).
// Mirror-symmetric 1-pass (cls_A_sc, cls_B_sc) pruning + __ballot_sync active rotation compaction
// + sub-warp parallelism W in {1, 2, 4, 8} + 128-bit LDG XnlRec48 loads!
template <bool kFroude>
__device__ __forceinline__ void warp_eval_class_compacted(
    const XnlRec48* __restrict__ records, const real* __restrict__ s_nspec, real* __restrict__ s_xnl,
    uint8_t* __restrict__ s_warp_ia, const FastWarpJob* __restrict__ job, int32_t nkq, int32_t naq,
    int32_t lane, int32_t* __restrict__ s_pruned_flag) {
  const int32_t nloc = job->nloc;
  const uint32_t rec_off = job->rec_off;
  const int32_t itrans = job->itrans;

  // Step 1: Compact active rotations ia1 in 0..naq-1 into s_warp_ia[0..n_act-1] using __ballot_sync!
  int32_t n_act = 0;
  bool pruned_any = false;
  {
    const int32_t ik1_0 = job->ik1 - 1;
    const int32_t ik3_0 = job->ik3 - 1;
    const int32_t s_da = job->s_da;
    const real qn_min = job->qn_min;
    const bool cp = (job->can_prune != 0);
    const real cA = job->cls_A_sc;
    const real cB = job->cls_B_sc;
    const real prune_eps = job->prune_eps;
    for (int32_t base_a = 0; base_a < naq; base_a += 32) {
      const int32_t ia1_0 = base_a + lane;
      bool keep = false;
      if (ia1_0 < naq) {
        const int32_t ia3_0 = wrap_dir_0b_fast(ia1_0 + s_da, naq);
        const real qn1 = s_nspec[ik1_0 * naq + ia1_0];
        const real qn3 = s_nspec[ik3_0 * naq + ia3_0];
        if (!(qn1 < qn_min && qn3 < qn_min)) {
          if (!cp) {
            keep = true;
          } else {
            const real pb = fast_detail::fma_f(qn1 * qn3, cA, (qn1 + qn3) * cB);
            if (pb > prune_eps) {
              keep = true;
            } else {
              pruned_any = true;
            }
          }
        }
      }
      const uint32_t mask = __ballot_sync(0xffffffffu, keep);
      if (keep) {
        const int32_t pos = n_act + __popc(mask & ((1u << lane) - 1u));
        s_warp_ia[pos] = static_cast<uint8_t>(ia1_0);
      }
      n_act += __popc(mask);
    }
  }
  if (__any_sync(0xffffffffu, pruned_any) && lane == 0 && s_pruned_flag) {
    *s_pruned_flag = 1;
  }
  __syncwarp();
  if (n_act == 0) return;

  // Step 2: Per-pass dynamic sub-warp parallelism W in {1, 2, 4, 8, 16} based on remaining rotations (rem = n_act - rb)!
  #pragma unroll 1
  for (int32_t rb = 0; rb < n_act; ) {
    const int32_t rem = n_act - rb;
    int32_t W = 1;
    if (rem <= 4) W = 8;
    else if (rem <= 8) W = 4;
    else if (rem <= 16) W = 2;

    const int32_t rots_per_pass = 32 / W;
    const int32_t r_slot = lane / W;
    const int32_t sub_lane = lane & (W - 1);
    const int32_t ridx = rb + r_slot;
    const bool valid = (ridx < n_act);
    int32_t ia1_0 = 0, ia3_0 = 0;
    real t_part = real(0.0f);
    if (valid) {
      ia1_0 = static_cast<int32_t>(s_warp_ia[ridx]);
      ia3_0 = wrap_dir_0b_fast(ia1_0 + job->s_da, naq);
      const real qn1 = s_nspec[(job->ik1 - 1) * naq + ia1_0];
      const real qn3 = s_nspec[(job->ik3 - 1) * naq + ia3_0];
      if constexpr (!kFroude) {
        t_part = eval_deep_locus_partial(records, rec_off, nloc, s_nspec, nkq, naq, job->ik1, ia1_0,
                                         itrans, job->tail_param, qn1 * qn3, qn3 - qn1, sub_lane, W);
      } else {
        t_part = eval_froude_locus_partial(records, rec_off, nloc, s_nspec, nkq, naq, job->idx_off, ia1_0,
                                           itrans, job->tail_param, qn1 * qn3, qn3 - qn1, sub_lane, W);
      }
    }
    if (W >= 2) t_part += __shfl_xor_sync(0xffffffffu, t_part, 1);
    if (W >= 4) t_part += __shfl_xor_sync(0xffffffffu, t_part, 2);
    if (W >= 8) t_part += __shfl_xor_sync(0xffffffffu, t_part, 4);

    if (valid && sub_lane == 0) {
      const real t13 = (real(2.0f) * job->zz_sc) * t_part;
      atomicAdd(&s_xnl[(job->ik1 - 1) * naq + ia1_0], t13 * job->w1_fac);
      atomicAdd(&s_xnl[(job->ik3 - 1) * naq + ia3_0], -(t13 * job->w3_fac));
    }
    rb += rots_per_pass;
  }
  __syncwarp();
}

// Lockstep 32-lane SMEM-staged Deep F1 locus evaluator (single inlined copy, ZERO global reads inside loop!).
__device__ __forceinline__ real eval_deep_locus_smem_chunk(
    const XnlRec48* __restrict__ s_recs, int32_t cnt, const real* __restrict__ s_nspec,
    int32_t nkq, int32_t naq, int32_t ik1, int32_t ibeta, bool mirror, real t_scale, real qn13p, real qn13d) {
  real t13 = real(0.0f);
  #pragma unroll 1
  for (int32_t il = 0; il < cnt; ++il) {
    const float4* __restrict__ fp = reinterpret_cast<const float4*>(&s_recs[il]);
    const float4 v0 = fp[0];
    const uint32_t idx = __float_as_uint(v0.x);

    real qn2 = real(0.0f);
    {
      const uint8_t enc2 = static_cast<uint8_t>(idx & 0xffu);
      if (enc2 != 0u) {
        const int32_t tik2 = ik1 + (static_cast<int32_t>(enc2) - kXnlFastRelIkBias);
        if (tik2 >= 1) {
          const float w4k2 = fp[1].x;
          const int32_t ria2 = static_cast<int32_t>((idx >> 8) & 0xffu);
          const int32_t ja2_0 = wrap_dir_0b_fast(mirror ? (ibeta - ria2) : (ria2 - 1 + ibeta), naq);
          const int32_t ja2p_0 = (ja2_0 + 1 == naq) ? 0 : (ja2_0 + 1);
          const bool in2 = (tik2 < nkq);
          const int32_t row0 = (in2 ? (tik2 - 1) : (nkq - 1)) * naq;
          const int32_t step = in2 ? naq : 0;
          real s2 = (mirror ? v0.w : v0.y) * s_nspec[row0 + ja2_0];
          s2 = fast_detail::fma_f(mirror ? w4k2 : v0.z, s_nspec[row0 + step + ja2_0], s2);
          s2 = fast_detail::fma_f(mirror ? v0.y : v0.w, s_nspec[row0 + ja2p_0], s2);
          s2 = fast_detail::fma_f(mirror ? v0.z : w4k2, s_nspec[row0 + step + ja2p_0], s2);
          if (!in2) s2 *= fp[2].z * t_scale;
          qn2 = s2;
        }
      }
    }

    const float4 v1 = fp[1];
    const float4 v2 = fp[2];
    real qn4 = real(0.0f);
    {
      const uint8_t enc4 = static_cast<uint8_t>((idx >> 16) & 0xffu);
      if (enc4 != 0u) {
        const int32_t tik4 = ik1 + (static_cast<int32_t>(enc4) - kXnlFastRelIkBias);
        if (tik4 >= 1) {
          const int32_t ria4 = static_cast<int32_t>((idx >> 24) & 0xffu);
          const int32_t ja4_0 = wrap_dir_0b_fast(mirror ? (ibeta - ria4) : (ria4 - 1 + ibeta), naq);
          const int32_t ja4p_0 = (ja4_0 + 1 == naq) ? 0 : (ja4_0 + 1);
          const bool in4 = (tik4 < nkq);
          const int32_t row0 = (in4 ? (tik4 - 1) : (nkq - 1)) * naq;
          const int32_t step = in4 ? naq : 0;
          real s4 = (mirror ? v1.w : v1.y) * s_nspec[row0 + ja4_0];
          s4 = fast_detail::fma_f(mirror ? v2.x : v1.z, s_nspec[row0 + step + ja4_0], s4);
          s4 = fast_detail::fma_f(mirror ? v1.y : v1.w, s_nspec[row0 + ja4p_0], s4);
          s4 = fast_detail::fma_f(mirror ? v1.z : v2.x, s_nspec[row0 + step + ja4p_0], s4);
          if (!in4) s4 *= v2.w * t_scale;
          qn4 = s4;
        }
      }
    }

    const real nprod = fast_detail::fma_f(qn13p, qn4 - qn2, (qn2 * qn4) * qn13d);
    t13 = fast_detail::fma_f(v2.y, nprod, t13);
  }
  return t13;
}

}  // namespace fast_cuda_detail

// ---------------------------------------------------------------------------------------------------------
// Mode-2 Deep F1 CUDA Kernel (IQUAD = 51 & 52; Class-Outer Active-Pair Compaction + SMEM-staged XnlRec48,
// 1 CTA = 256 threads/pt = 8 warps, 4 CTAs/SM = 1024 thr/SM, 0 B/pt pair scratch, <=64 regs, 0 spills!)
// ---------------------------------------------------------------------------------------------------------
template <bool kMutants = false>
__global__ __launch_bounds__(256, 4) void k_xnl_fast_deep_points(
    XnlFastDeepPlanView plan, XnlFastKnobs knobs, XnlHoistLaunchArgs args,
    real* __restrict__ d_pretail_xnl_all) {
  const int32_t widx = static_cast<int32_t>(blockIdx.x);
  if (widx >= args.n_work) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp_id = tid >> 5;
  const int32_t lane = tid & 31;
  constexpr int32_t kNumWarps = 8;
  constexpr int32_t kBlk = kNumWarps * 32;
  constexpr int32_t kQueueCap = 512;

  const int32_t nkq = plan.nkq;
  const int32_t naq = plan.naq;
  const int32_t nbins = nkq * naq;

  const int32_t pt0 = args.work_pt_idx[widx];
  const int32_t c_idx0 = args.work_case_idx ? args.work_case_idx[widx] : 0;
  const int32_t d_grp0 = args.case_depth_group ? args.case_depth_group[c_idx0] : 0;
  const real depth0 = args.depth[static_cast<int64_t>(d_grp0) * args.depth_case_stride + pt0];

  // Uniform CTA-wide dry/shallow guard BEFORE any __syncthreads()!
  if (depth0 < plan.cfg.q_mindepth) {
    const int64_t mem_off = static_cast<int64_t>(c_idx0) * args.memnl4_case_stride +
                            static_cast<int64_t>(pt0) * nbins;
    real* __restrict__ memnl4 = args.memnl4 + mem_off;
    for (int32_t i = tid; i < nbins; i += kBlk) memnl4[i] = real(0.0f);
    if (d_pretail_xnl_all) {
      real* __restrict__ pre = d_pretail_xnl_all + static_cast<int64_t>(widx) * nbins;
      for (int32_t i = tid; i < nbins; i += kBlk) pre[i] = real(0.0f);
    }
    if (tid == 0 && args.work_events) args.work_events[widx] = kXnlCrownNone;
    return;
  }

  extern __shared__ uint8_t smem_raw[];
  auto align16 = [](int32_t b) -> int32_t { return (b + 15) & ~15; };
  int32_t* const s_meta = reinterpret_cast<int32_t*>(smem_raw + 0);   // 64 B: [0..3]=warm,[4]=nw,[5]=pruned,[6]=qlen,[7]=any_ok,[8]=nloc,[9]=dk,[10]=da,[11]=s_da,[12]=r_beg,[13]=n_signs,[14]=sg,[15]=pass
  real* const s_scal = reinterpret_cast<real*>(smem_raw + 64);        // 32 B: [0]=qn_max,[1..3]=s/e/p_ref,[4]=dscale,[5]=sym_fac
  real* const s_wred = reinterpret_cast<real*>(smem_raw + 96);        // 128 B

  // Compute SMEM offsets inline from (nbins, nkq) — zero extra live offset registers across hot loops!
  auto get_nspec = [&]() -> real* { return reinterpret_cast<real*>(smem_raw + 224); };
  auto get_xnl = [&]() -> real* { return reinterpret_cast<real*>(smem_raw + 224 + align16(nbins * 4)); };
  auto get_nhat = [&]() -> real* { return reinterpret_cast<real*>(smem_raw + 224 + 2 * align16(nbins * 4)); };
  auto get_recs = [&]() -> XnlRec48* {
    return reinterpret_cast<XnlRec48*>(smem_raw + 224 + 2 * align16(nbins * 4) + align16(nkq * 4));
  };
  auto get_rA = [&]() -> real* {
    return reinterpret_cast<real*>(smem_raw + 224 + 2 * align16(nbins * 4) + align16(nkq * 4) + 1536);
  };
  auto get_rB = [&]() -> real* {
    return reinterpret_cast<real*>(smem_raw + 224 + 2 * align16(nbins * 4) + 2 * align16(nkq * 4) + 1536);
  };
  auto get_rok = [&]() -> uint8_t* {
    return smem_raw + 224 + 2 * align16(nbins * 4) + 3 * align16(nkq * 4) + 1536;
  };
  auto get_queue = [&]() -> uint16_t* {
    return reinterpret_cast<uint16_t*>(smem_raw + 224 + 2 * align16(nbins * 4) + 3 * align16(nkq * 4) + 1536 +
                                       align16(nkq));
  };

  // Phase 1: Convert A -> N in SMEM, zero s_xnl, compute qn_max and optional Q_DSCALE once!
  {
    real* const s_nspec = get_nspec();
    real* const s_xnl = get_xnl();
    const real emax_scale = args.work_emax_scale ? args.work_emax_scale[widx] : real(1.0f);
    const int64_t ac2_off = static_cast<int64_t>(c_idx0) * args.ac2_case_stride +
                            static_cast<int64_t>(pt0) * nbins;
    const real* __restrict__ ac2 = args.ac2 + ac2_off;
    const real q_d = plan.base_spec.q_delta;
    const bool do_ds = (plan.cfg.iq_dscale == 1);
    real local_qmax = real(-1.0e38f);
    real l_sum0 = real(0.0f), l_sumk = real(0.0f);
    for (int32_t i = tid; i < nbins; i += kBlk) {
      const int32_t ik0 = i / naq;
      const real a_val = ac2[i] * emax_scale;
      const real nv = (a_val / __ldg(&plan.base_spec.q_k[ik0])) * __ldg(&plan.base_spec.q_cg[ik0]);
      s_nspec[i] = nv;
      s_xnl[i] = real(0.0f);
      if (nv > local_qmax) local_qmax = nv;
      if (do_ds) {
        const real kk = xnl_z_wnumb(__ldg(&plan.base_spec.q_sig[ik0]), depth0, plan.cfg.q_grav);
        const real dnn = a_val * __ldg(&plan.base_spec.q_dsig[ik0]) * q_d;
        l_sum0 += dnn;
        l_sumk = fast_detail::fma_f(real(1.0f) / sqrtf(kk), dnn, l_sumk);
      }
    }
    local_qmax = fast_cuda_detail::warp_max_f(local_qmax);
    if (do_ds) {
      l_sum0 = fast_cuda_detail::warp_sum_f(l_sum0);
      l_sumk = fast_cuda_detail::warp_sum_f(l_sumk);
    }
    if (lane == 0) {
      s_wred[warp_id * 4 + 0] = local_qmax;
      s_wred[warp_id * 4 + 1] = l_sum0;
      s_wred[warp_id * 4 + 2] = l_sumk;
    }
  }
  __syncthreads();

  if (tid == 0) {
    real qm = s_wred[0];
    real s0 = s_wred[1];
    real sk = s_wred[2];
    for (int32_t w = 1; w < kNumWarps; ++w) {
      qm = fmaxf(qm, s_wred[w * 4 + 0]);
      s0 += s_wred[w * 4 + 1];
      sk += s_wred[w * 4 + 2];
    }
    s_scal[0] = qm;
    s_scal[1] = real(0.0f);
    s_scal[2] = real(0.0f);
    s_scal[3] = real(0.0f);
    s_scal[4] = (plan.cfg.iq_dscale == 1)
                    ? fast_cuda_detail::compute_dscale_from_sums(s0, sk, depth0)
                    : real(1.0f);
  }

  for (int32_t ik0 = tid; ik0 < nkq; ik0 += kBlk) {
    const real* const s_nspec = get_nspec();
    real rm = real(0.0f);
    for (int32_t ia0 = 0; ia0 < naq; ++ia0) {
      rm = fmaxf(rm, s_nspec[ik0 * naq + ia0]);
    }
    get_nhat()[ik0] = rm;
  }
  __syncthreads();

  if (tid == 0) {
    const real* const s_nhat = get_nhat();
    int32_t ik_p = 1, ik_mp = 1;
    real best_s = real(-1.0f), best_p = real(-1.0f);
    for (int32_t ik = 1; ik <= nkq; ++ik) {
      const real n = s_nhat[ik - 1];
      const real n3 = n * n * n;
      const real k1 = __ldg(&plan.base_spec.q_k[ik - 1]);
      const real k2 = k1 * k1;
      const real k4 = k2 * k2;
      const real k10 = k4 * k4 * k2;
      const real ps = n3 * k10;
      const real pm = ps * k1 * __ldg(&plan.base_spec.q_dsig[ik - 1]);
      if (ps > best_s) { best_s = ps; ik_p = ik; }
      if (pm > best_p) { best_p = pm; ik_mp = ik; }
    }
    int32_t wr[4] = {ik_p, ik_mp, (ik_p > 1) ? (ik_p - 1) : ik_p, (ik_p < nkq) ? (ik_p + 1) : ik_p};
    int32_t nw = 0;
    for (int32_t a = 0; a < 4; ++a) {
      bool dup = false;
      for (int32_t b = 0; b < nw; ++b) if (s_meta[b] == wr[a]) dup = true;
      if (!dup) s_meta[nw++] = wr[a];
    }
    s_meta[4] = nw;
    s_meta[5] = 0;
  }
  __syncthreads();

  #pragma unroll 1
  for (int32_t pass = 0; pass < 2; ++pass) {
    if (tid == 0) s_meta[15] = pass;
    __syncthreads();

    #pragma unroll 1
    for (int32_t cidx = 0; cidx < plan.n_classes; ++cidx) {
      {
        const XnlClassDesc cd = plan.classes[cidx];
        const int32_t nloc = static_cast<int32_t>(cd.nloc);
        if (nloc <= 0) continue;
        const int32_t dk = static_cast<int32_t>(cd.ik3);
        const int32_t da = static_cast<int32_t>(cd.s_delta_a);
        const float4* __restrict__ src4 = reinterpret_cast<const float4*>(plan.records + cd.rec_offset);
        float4* __restrict__ dst4 = reinterpret_cast<float4*>(get_recs());
        const int32_t n4 = nloc * 3;
        for (int32_t i = tid; i < n4; i += kBlk) {
          dst4[i] = __ldg(src4 + i);
        }
        if (tid == 0) {
          s_meta[7] = 0;
          s_meta[8] = nloc;
          s_meta[9] = dk;
          s_meta[10] = da;
          s_meta[13] = (dk == 0 || da == 0 || (da * 2 == naq)) ? 1 : 2;
          s_scal[5] = (dk == 0 && da * 2 != naq) ? real(2.0f) : real(1.0f);
        }
      }
      __syncthreads();

      // Ring eligibility & certified F2 pruning check across all rings in parallel!
      {
        const bool is_warmup = (s_meta[15] == 0);
        const int32_t n_warm = s_meta[4];
        const int32_t n_rings = is_warmup ? n_warm : nkq;
        const int32_t nloc = s_meta[8];
        const int32_t dk = s_meta[9];
        const real sym_fac = s_scal[5];
        const bool do_tail_elide = args.elide_dead_tail && (plan.cfg.iq_tail == 1) && (d_pretail_xnl_all == nullptr);
        const bool can_prune = (!is_warmup) && knobs.enable_f2_class_pruning &&
                               (s_scal[1] > real(0.0f)) && (s_scal[2] > real(0.0f)) && (s_scal[3] > real(0.0f)) &&
                               (knobs.prune_eps > real(0.0f));
        const real* const s_nhat = get_nhat();
        const XnlRec48* const s_recs = get_recs();
        const real qn_max_v = s_scal[0];
        const real q_d = plan.base_spec.q_delta;
        const real z_sum = plan.classes[cidx].z_sum_abs;
        bool w_pruned = false;

        for (int32_t r_i = warp_id; r_i < n_rings; r_i += kNumWarps) {
          const int32_t ik1 = is_warmup ? s_meta[r_i] : (r_i + 1);
          bool r_ok = true;
          if (!is_warmup) {
            for (int32_t wi = 0; wi < n_warm; ++wi) if (s_meta[wi] == ik1) r_ok = false;
          }
          const int32_t ik3 = ik1 + dk;
          if (ik3 > nkq) r_ok = false;
          if (r_ok && do_tail_elide && (ik1 - 1 > plan.isig_tail) && (ik3 - 1 > plan.isig_tail)) r_ok = false;
          real k1_v = real(0.0f), k3_v = real(0.0f);
          if (r_ok) {
            k1_v = __ldg(&plan.base_spec.q_k[ik1 - 1]);
            k3_v = __ldg(&plan.base_spec.q_k[ik3 - 1]);
            if (k3_v / k1_v > plan.cfg.qf_krat) r_ok = false;
          }
          real nh1 = real(0.0f), nh3 = real(0.0f);
          if (r_ok) {
            const real qn_min = plan.cfg.qf_frac * qn_max_v * __ldg(&plan.base_spec.q_kpow[ik3 - 1]);
            nh1 = s_nhat[ik1 - 1];
            nh3 = s_nhat[ik3 - 1];
            if (nh1 < qn_min && nh3 < qn_min) r_ok = false;
          }

          real cA = real(0.0f), cB = real(0.0f);
          if (r_ok && can_prune) {
            const real zz_sc = __ldg(&plan.lam75[ik1 - 1]) * sym_fac;
            const real t_sc = __ldg(&plan.tail_scale[ik1 - 1]);
            const real w1_fac = k3_v * q_d * __ldg(&plan.base_spec.q_dk[ik3 - 1]);
            const real w3_fac = k1_v * q_d * __ldg(&plan.base_spec.q_dk[ik1 - 1]);
            const real wj1 = w1_fac * (k1_v / __ldg(&plan.base_spec.q_cg[ik1 - 1]));
            const real wj3 = w3_fac * (k3_v / __ldg(&plan.base_spec.q_cg[ik3 - 1]));
            const real d1 = __ldg(&plan.base_spec.q_dsig[ik1 - 1]) * q_d;
            const real d3 = __ldg(&plan.base_spec.q_dsig[ik3 - 1]) * q_d;
            const real s_m = fmaxf(wj1, wj3);
            const real e_m = fmaxf(wj1 * __ldg(&plan.base_spec.q_sig[ik1 - 1]) * d1,
                                   wj3 * __ldg(&plan.base_spec.q_sig[ik3 - 1]) * d3);
            const real p_m = fmaxf(wj1 * k1_v * d1, wj3 * k3_v * d3);
            const real norm_mult = fmaxf(s_m / s_scal[1], fmaxf(e_m / s_scal[2], p_m / s_scal[3]));

            const real z2_nm = real(2.0f) * z_sum * zz_sc * norm_mult;
            if (fast_detail::fma_f(nh1 * nh3, z2_nm * (real(2.0f) * qn_max_v),
                                   (nh1 + nh3) * (z2_nm * (qn_max_v * qn_max_v))) <= knobs.prune_eps) {
              r_ok = false;
              w_pruned = true;
            } else {
              real lA = real(0.0f), lB = real(0.0f);
              if (lane < nloc) {
                const XnlRec48* __restrict__ r = s_recs + lane;
                const real nh2 = fast_cuda_detail::nhat_deep_at(s_nhat, nkq, ik1, r->ik2, r->t2, t_sc);
                const real nh4 = fast_cuda_detail::nhat_deep_at(s_nhat, nkq, ik1, r->ik4, r->t4, t_sc);
                const real az = fast_detail::fabs_f(r->zz) * zz_sc;
                lA = az * (nh2 + nh4);
                lB = az * nh2 * nh4;
              }
              cA = real(2.0f) * fast_cuda_detail::warp_sum_f(lA) * norm_mult;
              cB = real(2.0f) * fast_cuda_detail::warp_sum_f(lB) * norm_mult;
              if (fast_detail::fma_f(nh1 * nh3, cA, (nh1 + nh3) * cB) <= knobs.prune_eps) {
                r_ok = false;
                w_pruned = true;
              }
            }
          }
          if (lane == 0) {
            get_rok()[r_i] = r_ok ? 1u : 0u;
            get_rA()[r_i] = cA;
            get_rB()[r_i] = cB;
            if (r_ok) atomicOr(&s_meta[7], 1);
          }
        }
        if (lane == 0 && w_pruned) atomicOr(&s_meta[5], 1);
      }
      __syncthreads();
      if (s_meta[7] == 0) continue;

      // Fuse BOTH signs (sg=0,1) AND ALL n_rings into ONE compact s_queue per class,
      // flushing Step B ONLY when the queue approaches kQueueCap (almost always 1 flush per class!).
      {
        const int32_t n_rings_s = (s_meta[15] == 0) ? s_meta[4] : nkq;
        const int32_t n_signs_s = s_meta[13];
        const int32_t n_cand = n_rings_s * n_signs_s * naq;
        if (tid == 0) s_meta[6] = 0;
        __syncthreads();

        #pragma unroll 1
        for (int32_t base = 0; base < n_cand; base += kBlk) {
          {
            const bool is_warmup = (s_meta[15] == 0);
            const bool can_prune = (!is_warmup) && knobs.enable_f2_class_pruning &&
                                   (s_scal[1] > real(0.0f)) && (s_scal[2] > real(0.0f)) && (s_scal[3] > real(0.0f)) &&
                                   (knobs.prune_eps > real(0.0f));
            const int32_t dk = s_meta[9];
            const int32_t da = s_meta[10];
            const real* const s_nspec = get_nspec();
            const uint8_t* const s_rok = get_rok();
            const real* const s_rA = get_rA();
            const real* const s_rB = get_rB();
            uint16_t* const s_queue = get_queue();
            const real qn_max_v = s_scal[0];
            bool t_pruned = false;

            const int32_t idx = base + tid;
            bool keep = false;
            uint16_t packed = 0u;
            if (idx < n_cand) {
              const int32_t pair_i = idx / naq;
              const int32_t ia1_0 = idx - pair_i * naq;
              const int32_t sg = (n_signs_s == 2) ? (pair_i & 1) : 0;
              const int32_t r_i = (n_signs_s == 2) ? (pair_i >> 1) : pair_i;
              if (s_rok[r_i] != 0u) {
                const int32_t ik1_0 = (is_warmup ? s_meta[r_i] : (r_i + 1)) - 1;
                const int32_t ik3_0 = ik1_0 + dk;
                const int32_t s_da = (sg == 0) ? da : -da;
                const int32_t ia3_0 = fast_cuda_detail::wrap_dir_0b_fast(ia1_0 + s_da, naq);
                const real qn1 = s_nspec[ik1_0 * naq + ia1_0];
                const real qn3 = s_nspec[ik3_0 * naq + ia3_0];
                const real qn_min = plan.cfg.qf_frac * qn_max_v * __ldg(&plan.base_spec.q_kpow[ik3_0]);
                if (!(qn1 < qn_min && qn3 < qn_min)) {
                  if (!can_prune) {
                    keep = true;
                  } else {
                    const real pb = fast_detail::fma_f(qn1 * qn3, s_rA[r_i], (qn1 + qn3) * s_rB[r_i]);
                    if (pb > knobs.prune_eps) {
                      keep = true;
                    } else {
                      t_pruned = true;
                    }
                  }
                }
                if (keep) {
                  packed = static_cast<uint16_t>((static_cast<uint32_t>(sg) << 15) |
                                                 (static_cast<uint32_t>(ik1_0) << 8) |
                                                 static_cast<uint32_t>(ia1_0));
                }
              }
            }
            const uint32_t mask = __ballot_sync(0xffffffffu, keep);
            if (mask != 0u) {
              int32_t wbase = 0;
              if (lane == 0) wbase = atomicAdd(&s_meta[6], __popc(mask));
              wbase = __shfl_sync(0xffffffffu, wbase, 0);
              if (keep) {
                const int32_t pos = wbase + __popc(mask & ((1u << lane) - 1u));
                s_queue[pos] = packed;
              }
            }
            if (__any_sync(0xffffffffu, t_pruned) && lane == 0) atomicOr(&s_meta[5], 1);
          }
          __syncthreads();

          const int32_t q_len = s_meta[6];
          const bool need_flush = (q_len > 0) && ((base + kBlk >= n_cand) || (q_len + kBlk > kQueueCap));
          if (need_flush) {
            const int32_t nloc = s_meta[8];
            const int32_t dk = s_meta[9];
            const int32_t da = s_meta[10];
            const real sym_fac = s_scal[5];
            const real q_d = plan.base_spec.q_delta;
            const real* const s_nspec = get_nspec();
            real* const s_xnl = get_xnl();
            const XnlRec48* const s_recs = get_recs();
            const uint16_t* const s_queue = get_queue();

            for (int32_t qi = tid; qi < q_len; qi += kBlk) {
              const uint32_t pk = static_cast<uint32_t>(s_queue[qi]);
              const bool sg1 = ((pk >> 15) != 0u);
              const int32_t ik1_0 = static_cast<int32_t>((pk >> 8) & 0x7fu);
              const int32_t ia1_0 = static_cast<int32_t>(pk & 0xffu);
              const int32_t ik3_0 = ik1_0 + dk;
              const int32_t s_da = sg1 ? -da : da;
              const bool mirror = (dk > 0) && (s_da < 0);
              const int32_t ia3_0 = fast_cuda_detail::wrap_dir_0b_fast(ia1_0 + s_da, naq);
              const real qn1 = s_nspec[ik1_0 * naq + ia1_0];
              const real qn3 = s_nspec[ik3_0 * naq + ia3_0];
              const real t_sc = __ldg(&plan.tail_scale[ik1_0]);
              const real t_raw = fast_cuda_detail::eval_deep_locus_smem_chunk(
                  s_recs, nloc, s_nspec, nkq, naq, ik1_0 + 1, ia1_0, mirror, t_sc, qn1 * qn3, qn3 - qn1);
              const real t13 = (real(2.0f) * (__ldg(&plan.lam75[ik1_0]) * sym_fac)) * t_raw;
              const real w1_fac = __ldg(&plan.base_spec.q_k[ik3_0]) * q_d * __ldg(&plan.base_spec.q_dk[ik3_0]);
              const real w3_fac = __ldg(&plan.base_spec.q_k[ik1_0]) * q_d * __ldg(&plan.base_spec.q_dk[ik1_0]);
              atomicAdd(&s_xnl[ik1_0 * naq + ia1_0], t13 * w1_fac);
              atomicAdd(&s_xnl[ik3_0 * naq + ia3_0], -(t13 * w3_fac));
            }
            __syncthreads();
            if (tid == 0) s_meta[6] = 0;
            __syncthreads();
          }
        }
      }
    }

    __syncthreads();
    if (pass == 0) {
      const real* const s_xnl = get_xnl();
      const real q_d = plan.base_spec.q_delta;
      real ls = real(0.0f), le = real(0.0f), lp = real(0.0f);
      for (int32_t i = tid; i < nbins; i += kBlk) {
        const int32_t ik0 = i / naq;
        const real k0 = __ldg(&plan.base_spec.q_k[ik0]);
        const real s = fast_detail::fabs_f(s_xnl[i] * (k0 / __ldg(&plan.base_spec.q_cg[ik0])));
        const real w = __ldg(&plan.base_spec.q_dsig[ik0]) * q_d;
        if (s > ls) ls = s;
        le = fast_detail::fma_f(s, __ldg(&plan.base_spec.q_sig[ik0]) * w, le);
        lp = fast_detail::fma_f(s, k0 * w, lp);
      }
      ls = fast_cuda_detail::warp_max_f(ls);
      le = fast_cuda_detail::warp_sum_f(le);
      lp = fast_cuda_detail::warp_sum_f(lp);
      if (lane == 0) {
        s_wred[warp_id * 4 + 0] = ls;
        s_wred[warp_id * 4 + 1] = le;
        s_wred[warp_id * 4 + 2] = lp;
      }
      __syncthreads();
      if (tid == 0) {
        real sr = real(0.0f), er = real(0.0f), pr = real(0.0f);
        for (int32_t w = 0; w < kNumWarps; ++w) {
          sr = fmaxf(sr, s_wred[w * 4 + 0]);
          er += s_wred[w * 4 + 1];
          pr += s_wred[w * 4 + 2];
        }
        s_scal[1] = sr;
        s_scal[2] = er;
        s_scal[3] = pr;
      }
      __syncthreads();
    }
  }

  // Phase 4: Fused Jacobian conversion, optional pre-tail dump, Q_ADDTAIL, Q_DSCALE, coalesced MEMNL4 store!
  {
    real* const s_xnl = get_xnl();
    for (int32_t i = tid; i < nbins; i += kBlk) {
      const int32_t ik0 = i / naq;
      s_xnl[i] = s_xnl[i] * (__ldg(&plan.base_spec.q_k[ik0]) / __ldg(&plan.base_spec.q_cg[ik0]));
    }
    __syncthreads();

    if (d_pretail_xnl_all) {
      real* __restrict__ pre = d_pretail_xnl_all + static_cast<int64_t>(widx) * nbins;
      for (int32_t i = tid; i < nbins; i += kBlk) {
        const int32_t ik0 = i / naq;
        const int32_t ia0 = i - ik0 * naq;
        pre[ia0 * nkq + ik0] = s_xnl[i];
      }
    }

    if (plan.cfg.iq_tail == 1) {
      fast_cuda_detail::apply_addtail_swan_layout(s_xnl, plan.base_spec.q_sig, nkq, naq, plan.isig_tail,
                                                  plan.cfg.qf_tail, tid, kBlk);
      __syncthreads();
    }

    const real q_dfac = s_scal[4];
    const int32_t pt = args.work_pt_idx[widx];
    const int32_t c_idx = args.work_case_idx ? args.work_case_idx[widx] : 0;
    real* __restrict__ memnl4 = args.memnl4 + static_cast<int64_t>(c_idx) * args.memnl4_case_stride +
                                static_cast<int64_t>(pt) * nbins;
    for (int32_t i = tid; i < nbins; i += kBlk) {
      memnl4[i] = s_xnl[i] * q_dfac;
    }
  }

  if (tid == 0 && args.work_events) {
    const bool do_tail_elide = args.elide_dead_tail && (plan.cfg.iq_tail == 1) && (d_pretail_xnl_all == nullptr);
    uint32_t ev = kXnlCrownFastDeepCollapse;
    if (do_tail_elide) ev |= kXnlCrownDeadTailElided;
    if (s_meta[5] != 0) ev |= kXnlCrownFastClassPruned;
    args.work_events[widx] = ev;
  }
}

// ---------------------------------------------------------------------------------------------------------
// Mode-2 Finite-Depth F4 Froude-Shifted Ladder CUDA Kernel (IQUAD = 53; 0 bathy rebuilds, 0 B/pt scratch!)
// ---------------------------------------------------------------------------------------------------------
template <bool kMutants = false>
__global__ __launch_bounds__(128, 8) void k_xnl_fast_froude_points(
    XnlFastFroudePlanView fv, XnlFastKnobs knobs, XnlHoistLaunchArgs args,
    real* __restrict__ d_pretail_xnl_all) {
  const int32_t widx = static_cast<int32_t>(blockIdx.x);
  if (widx >= args.n_work) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp_id = tid >> 5;
  const int32_t lane = tid & 31;
  constexpr int32_t kNumWarps = 4;

  const XnlConfig cfg = fv.ladder.master_plan.cfg;
  const int32_t nkq = fv.nkq;
  const int32_t naq = fv.naq;
  const int32_t nbins = nkq * naq;

  const int32_t pt0 = args.work_pt_idx[widx];
  const int32_t c_idx0 = args.work_case_idx ? args.work_case_idx[widx] : 0;
  const int32_t d_grp0 = args.case_depth_group ? args.case_depth_group[c_idx0] : 0;
  const real depth0 = args.depth[static_cast<int64_t>(d_grp0) * args.depth_case_stride + pt0];

  if (depth0 < cfg.q_mindepth) {
    real* __restrict__ memnl4 = args.memnl4 + static_cast<int64_t>(c_idx0) * args.memnl4_case_stride +
                                static_cast<int64_t>(pt0) * nbins;
    for (int32_t i = tid; i < nbins; i += 128) memnl4[i] = real(0.0f);
    if (d_pretail_xnl_all) {
      real* __restrict__ pre = d_pretail_xnl_all + static_cast<int64_t>(widx) * nbins;
      for (int32_t i = tid; i < nbins; i += 128) pre[i] = real(0.0f);
    }
    if (tid == 0 && args.work_events) args.work_events[widx] = kXnlCrownNone;
    return;
  }

  extern __shared__ uint8_t smem_raw[];
  auto align16 = [](int32_t b) -> int32_t { return (b + 15) & ~15; };
  int32_t* const s_meta = reinterpret_cast<int32_t*>(smem_raw + 0);   // 32 B
  real* const s_scal = reinterpret_cast<real*>(smem_raw + 32);        // 32 B: [0]=qn_max,[1..3]=s/e/p_ref,[4]=zz_sc,[5]=inv_kmax
  real* const s_wred = reinterpret_cast<real*>(smem_raw + 64);        // 64 B
  const int32_t off_nspec = 128;
  const int32_t off_xnl = off_nspec + align16(nbins * 4);
  const int32_t off_nhat = off_xnl + align16(nbins * 4);
  const int32_t off_q = off_nhat + align16(nkq * 4);
  const int32_t off_ia = off_q + align16(9 * nkq * 4);
  const int32_t off_wjob = off_ia + align16(kNumWarps * naq);

  real* const s_nspec = reinterpret_cast<real*>(smem_raw + off_nspec);
  real* const s_xnl = reinterpret_cast<real*>(smem_raw + off_xnl);
  real* const s_nhat = reinterpret_cast<real*>(smem_raw + off_nhat);
  real* const s_q = reinterpret_cast<real*>(smem_raw + off_q);

  const XnlSpectralView bsp = fv.ladder.master_plan.base_spec;
  const real q_delta = bsp.q_delta;

  // Phase 1: O(1) Froude lookup FIRST, then table-consistent dispersion at h_eff in SMEM (zero global workspace!)
  if (tid == 0) {
    const XnlFroudeLookup fl = xnl_froude_lookup_depth(fv, depth0);
    const int32_t n_shifts = fv.s_max - fv.s_min + 1;
    s_meta[6] = fl.master_m;
    s_meta[7] = fl.idx_off | (fl.clamped ? (1 << 16) : 0);
    s_scal[4] = fl.zz_scale;
    s_scal[5] = fv.inv_kmax_m_pow[fl.master_m * n_shifts + fl.idx_off];
    s_scal[6] = fl.h_eff;
    s_scal[7] = fl.k_scale;
  }
  __syncthreads();

  const real h_eff_pt = s_scal[6];
  for (int32_t ik0 = tid; ik0 < nkq; ik0 += 128) {
    const real sig = bsp.q_sig[ik0];
    const real k0 = xnl_z_wnumb(sig, h_eff_pt, cfg.q_grav);
    const real cg0 = fast_cuda_detail::fast_cmpcg(sig, h_eff_pt, cfg.q_grav);
    s_q[4 * nkq + ik0] = sig;
    s_q[5 * nkq + ik0] = bsp.q_dsig[ik0];
    s_q[0 * nkq + ik0] = k0;
    s_q[3 * nkq + ik0] = cg0;
    s_q[6 * nkq + ik0] = k0 / cg0;
  }
  __syncthreads();

  if (tid == 0) {
    xnl_z_steps(s_q, s_q + nkq, nkq);
  }
  for (int32_t ik0 = tid; ik0 < nkq; ik0 += 128) {
    s_q[2 * nkq + ik0] = fast_cuda_detail::fast_powf(s_q[0] / s_q[ik0], real(7.5f));
  }
  __syncthreads();

  {
    const real emax_scale = args.work_emax_scale ? args.work_emax_scale[widx] : real(1.0f);
    const real* __restrict__ ac2 = args.ac2 + static_cast<int64_t>(c_idx0) * args.ac2_case_stride +
                                   static_cast<int64_t>(pt0) * nbins;
    real local_qmax = real(-1.0e38f);
    for (int32_t i = tid; i < nbins; i += 128) {
      const int32_t ik0 = i / naq;
      const real nv = ((ac2[i] * emax_scale) / s_q[ik0]) * s_q[3 * nkq + ik0];
      s_nspec[i] = nv;
      s_xnl[i] = real(0.0f);
      if (nv > local_qmax) local_qmax = nv;
    }
    local_qmax = fast_cuda_detail::warp_max_f(local_qmax);
    if (lane == 0) s_wred[warp_id] = local_qmax;
  }
  __syncthreads();

  for (int32_t ik0 = tid; ik0 < nkq; ik0 += 128) {
    real rm = real(0.0f);
    for (int32_t ia0 = 0; ia0 < naq; ++ia0) rm = fmaxf(rm, s_nspec[ik0 * naq + ia0]);
    s_nhat[ik0] = rm;
  }
  __syncthreads();

  if (tid == 0) {
    real qm = s_wred[0];
    for (int32_t w = 1; w < kNumWarps; ++w) qm = fmaxf(qm, s_wred[w]);
    s_scal[0] = qm;
    s_scal[1] = real(0.0f);
    s_scal[2] = real(0.0f);
    s_scal[3] = real(0.0f);

    int32_t ik_p = 1, ik_mp = 1;
    real best_s = real(-1.0f), best_p = real(-1.0f);
    for (int32_t ik = 1; ik <= nkq; ++ik) {
      const real n = s_nhat[ik - 1];
      const real n3 = n * n * n;
      const real k1 = s_q[ik - 1];
      const real k2 = k1 * k1;
      const real k4 = k2 * k2;
      const real k10 = k4 * k4 * k2;
      const real ps = n3 * k10;
      const real pm = ps * k1 * s_q[5 * nkq + (ik - 1)];
      if (ps > best_s) { best_s = ps; ik_p = ik; }
      if (pm > best_p) { best_p = pm; ik_mp = ik; }
    }
    int32_t wr[4] = {ik_p, ik_mp, (ik_p > 1) ? (ik_p - 1) : ik_p, (ik_p < nkq) ? (ik_p + 1) : ik_p};
    int32_t nw = 0;
    for (int32_t a = 0; a < 4; ++a) {
      bool dup = false;
      for (int32_t b = 0; b < nw; ++b) if (s_meta[b] == wr[a]) dup = true;
      if (!dup) s_meta[nw++] = wr[a];
    }
    s_meta[4] = nw;
    s_meta[5] = 0;  // any_pruned

    const int32_t m_idx = s_meta[6];
    const int32_t idx_off = s_meta[7] & 0xffff;
    const real* k_ext_m = fv.k_ext_flat + static_cast<size_t>(m_idx) * static_cast<size_t>(fv.n_ext);
    const real k_p_phys = xnl_z_wnumb(s_q[4 * nkq + (ik_p - 1)], depth0, cfg.q_grav);
    const real k_p_eff = k_ext_m[ik_p - 1 + idx_off] * s_scal[7];
    const real scalar_corr = (fv.peak_k_exp > real(0.0f) && k_p_eff > real(0.0f))
                                 ? fast_cuda_detail::fast_powf(k_p_phys / k_p_eff, fv.peak_k_exp)
                                 : real(1.0f);
    s_scal[4] = s_scal[4] * scalar_corr;
  }
  __syncthreads();

  const bool do_tail_elide = args.elide_dead_tail && (cfg.iq_tail == 1) && (d_pretail_xnl_all == nullptr);
  bool local_pruned = false;

  #pragma unroll 1
  for (int32_t pass = 0; pass < 2; ++pass) {
    const bool is_warmup = (pass == 0);
    const int32_t n_warm = s_meta[4];
    const int32_t m_idx = s_meta[6];
    const int32_t idx_off = s_meta[7] & 0xffff;
    const int32_t n_classes_per_ring = (fv.max_dk + 1) * fv.max_amem;
    const int32_t total_jobs = (is_warmup ? n_warm : nkq) * n_classes_per_ring;
    const size_t per_master_lkp = static_cast<size_t>(fv.n_ext) * static_cast<size_t>(n_classes_per_ring);
    const int32_t* const lkp_m = fv.class_lookup + static_cast<size_t>(m_idx) * per_master_lkp;

    for (int32_t job = warp_id; job < total_jobs; job += kNumWarps) {
      const int32_t r_i = job / n_classes_per_ring;
      const int32_t rem = job - r_i * n_classes_per_ring;
      const int32_t dk = rem / fv.max_amem;
      const int32_t amem = (rem - dk * fv.max_amem) + 1;

      const int32_t ik1 = is_warmup ? s_meta[r_i] : (r_i + 1);
      if (!is_warmup) {
        bool in_w = false;
        for (int32_t wi = 0; wi < n_warm; ++wi) if (s_meta[wi] == ik1) in_w = true;
        if (in_w) continue;
      }

      const int32_t ik3 = ik1 + dk;
      const int32_t da = amem - 1;
      if (ik3 > nkq || (dk == 0 && da == 0)) continue;
      if (do_tail_elide && (ik1 - 1 > fv.isig_tail) && (ik3 - 1 > fv.isig_tail)) continue;
      if (s_q[ik3 - 1] / s_q[ik1 - 1] > cfg.qf_krat) continue;

      const int32_t j1 = ik1 + idx_off;
      const size_t lidx = static_cast<size_t>(((j1 - 1) * (fv.max_dk + 1) + dk) * fv.max_amem + (amem - 1));
      const int32_t cidx = lkp_m[lidx];
      if (cidx < 0) continue;
      const XnlClassDesc cd = fv.ladder.master_plan.classes[cidx];
      const int32_t nloc = static_cast<int32_t>(cd.nloc);
      if (nloc <= 0) continue;

      const real qn_min = cfg.qf_frac * s_scal[0] * s_q[2 * nkq + (ik3 - 1)];
      const real nh1 = s_nhat[ik1 - 1];
      const real nh3 = s_nhat[ik3 - 1];
      if (nh1 < qn_min && nh3 < qn_min) continue;

      const real w1_fac = s_q[ik3 - 1] * q_delta * s_q[1 * nkq + (ik3 - 1)];
      const real w3_fac = s_q[ik1 - 1] * q_delta * s_q[1 * nkq + (ik1 - 1)];
      const real zz_sc = s_scal[4] * ((dk == 0 && da * 2 != naq) ? real(2.0f) : real(1.0f));
      const real inv_kmax_m_pow = s_scal[5];

      const bool can_prune = (!is_warmup) && knobs.enable_f2_class_pruning &&
                             (s_scal[1] > real(0.0f)) && (s_scal[2] > real(0.0f)) && (s_scal[3] > real(0.0f)) &&
                             (knobs.prune_eps > real(0.0f));
      real cls_A_sc = real(0.0f), cls_B_sc = real(0.0f);
      if (can_prune) {
        const real wj1 = w1_fac * s_q[6 * nkq + (ik1 - 1)];
        const real wj3 = w3_fac * s_q[6 * nkq + (ik3 - 1)];
        const real d1 = s_q[5 * nkq + (ik1 - 1)] * q_delta;
        const real d3 = s_q[5 * nkq + (ik3 - 1)] * q_delta;
        const real s_m = fmaxf(wj1, wj3);
        const real e_m = fmaxf(wj1 * s_q[4 * nkq + (ik1 - 1)] * d1, wj3 * s_q[4 * nkq + (ik3 - 1)] * d3);
        const real p_m = fmaxf(wj1 * s_q[ik1 - 1] * d1, wj3 * s_q[ik3 - 1] * d3);
        const real norm_mult = fmaxf(s_m / s_scal[1], fmaxf(e_m / s_scal[2], p_m / s_scal[3]));

        real lA = real(0.0f), lB = real(0.0f);
        if (lane < nloc) {
          const XnlRec48* __restrict__ r = &fv.ladder.master_plan.records[cd.rec_offset + static_cast<uint32_t>(lane)];
          const real nh2 = fast_cuda_detail::nhat_froude_at(s_nhat, nkq, idx_off,
                                                            static_cast<int32_t>(r->ik2), r->t2, inv_kmax_m_pow);
          const real nh4 = fast_cuda_detail::nhat_froude_at(s_nhat, nkq, idx_off,
                                                            static_cast<int32_t>(r->ik4), r->t4, inv_kmax_m_pow);
          const real az = fast_detail::fabs_f(r->zz) * zz_sc;
          lA = az * (nh2 + nh4);
          lB = az * nh2 * nh4;
        }
        cls_A_sc = real(2.0f) * fast_cuda_detail::warp_sum_f(lA) * norm_mult;
        cls_B_sc = real(2.0f) * fast_cuda_detail::warp_sum_f(lB) * norm_mult;
        if (fast_detail::fma_f(nh1 * nh3, cls_A_sc, (nh1 + nh3) * cls_B_sc) <= knobs.prune_eps) {
          local_pruned = true;
          continue;
        }
      }

      uint8_t* const my_warp_ia = smem_raw + off_ia + warp_id * naq;
      fast_cuda_detail::FastWarpJob* const my_job =
          reinterpret_cast<fast_cuda_detail::FastWarpJob*>(smem_raw + off_wjob) + warp_id;
      if (lane == 0) {
        my_job->rec_off = cd.rec_offset;
        my_job->nloc = nloc;
        my_job->ik1 = ik1;
        my_job->ik3 = ik3;
        my_job->idx_off = idx_off;
        my_job->can_prune = can_prune ? 1 : 0;
        my_job->zz_sc = zz_sc;
        my_job->tail_param = inv_kmax_m_pow;
        my_job->qn_min = qn_min;
        my_job->w1_fac = w1_fac;
        my_job->w3_fac = w3_fac;
        my_job->cls_A_sc = cls_A_sc;
        my_job->cls_B_sc = cls_B_sc;
        my_job->prune_eps = knobs.prune_eps;
      }
      const int32_t n_signs = (dk == 0 || da == 0 || (da * 2 == naq)) ? 1 : 2;
      #pragma unroll 1
      for (int32_t sg = 0; sg < n_signs; ++sg) {
        const int32_t s_da = (sg == 0) ? da : -da;
        const int32_t itrans = (dk > 0) ? ((s_da >= 0) ? 1 : 2) : 5;
        if (lane == 0) {
          my_job->s_da = s_da;
          my_job->itrans = itrans;
        }
        __syncwarp();
        int32_t w_pr = 0;
        fast_cuda_detail::warp_eval_class_compacted<true>(
            fv.ladder.master_plan.records, s_nspec, s_xnl, my_warp_ia, my_job,
            nkq, naq, lane, &w_pr);
        if (w_pr) local_pruned = true;
      }
    }

    __syncthreads();
    if (is_warmup) {
      real ls = real(0.0f), le = real(0.0f), lp = real(0.0f);
      for (int32_t i = tid; i < nbins; i += 128) {
        const int32_t ik0 = i / naq;
        const real s = fast_detail::fabs_f(s_xnl[i] * (s_q[ik0] / s_q[3 * nkq + ik0]));
        const real w = s_q[5 * nkq + ik0] * q_delta;
        if (s > ls) ls = s;
        le = fast_detail::fma_f(s, s_q[4 * nkq + ik0] * w, le);
        lp = fast_detail::fma_f(s, s_q[ik0] * w, lp);
      }
      ls = fast_cuda_detail::warp_max_f(ls);
      le = fast_cuda_detail::warp_sum_f(le);
      lp = fast_cuda_detail::warp_sum_f(lp);
      if (lane == 0) {
        s_wred[warp_id * 4 + 0] = ls;
        s_wred[warp_id * 4 + 1] = le;
        s_wred[warp_id * 4 + 2] = lp;
      }
      __syncthreads();
      if (tid == 0) {
        real sr = real(0.0f), er = real(0.0f), pr = real(0.0f);
        for (int32_t w = 0; w < kNumWarps; ++w) {
          sr = fmaxf(sr, s_wred[w * 4 + 0]);
          er += s_wred[w * 4 + 1];
          pr += s_wred[w * 4 + 2];
        }
        s_scal[1] = sr;
        s_scal[2] = er;
        s_scal[3] = pr;
      }
      __syncthreads();
    }
  }
  if (local_pruned) atomicOr(&s_meta[5], 1);
  __syncthreads();

  for (int32_t i = tid; i < nbins; i += 128) {
    const int32_t ik0 = i / naq;
    s_xnl[i] = s_xnl[i] * (s_q[ik0] / s_q[3 * nkq + ik0]);
  }
  __syncthreads();

  if (d_pretail_xnl_all) {
    real* __restrict__ pre = d_pretail_xnl_all + static_cast<int64_t>(widx) * nbins;
    for (int32_t i = tid; i < nbins; i += 128) {
      const int32_t ik0 = i / naq;
      const int32_t ia0 = i - ik0 * naq;
      pre[ia0 * nkq + ik0] = s_xnl[i];
    }
  }

  if (cfg.iq_tail == 1) {
    fast_cuda_detail::apply_addtail_swan_layout(s_xnl, s_q + 4 * nkq, nkq, naq, fv.isig_tail,
                                                cfg.qf_tail, tid, 128);
    __syncthreads();
  }

  {
    const int32_t pt = args.work_pt_idx[widx];
    const int32_t c_idx = args.work_case_idx ? args.work_case_idx[widx] : 0;
    real* __restrict__ memnl4 = args.memnl4 + static_cast<int64_t>(c_idx) * args.memnl4_case_stride +
                                static_cast<int64_t>(pt) * nbins;
    for (int32_t i = tid; i < nbins; i += 128) {
      memnl4[i] = s_xnl[i];
    }
  }

  if (tid == 0 && args.work_events) {
    uint32_t ev = kXnlCrownFastFroudeLadder;
    if ((s_meta[7] & (1 << 16)) != 0) ev |= kXnlCrownFastBathyGuardFallback;
    if (do_tail_elide) ev |= kXnlCrownDeadTailElided;
    if (s_meta[5] != 0) ev |= kXnlCrownFastClassPruned;
    args.work_events[widx] = ev;
  }
}

// =========================================================================================================
// 4. RAII Device Plan Containers & Fail-Closed Launchers (ZERO allocation inside iteration loop!)
// =========================================================================================================
struct XnlFastDeepDevicePlan {
  XnlFastDeepPlanView d_view{};
  real *q_f = nullptr, *q_df = nullptr, *q_sig = nullptr, *q_dsig = nullptr;
  real *q_k = nullptr, *q_dk = nullptr, *q_kpow = nullptr, *q_cg = nullptr;
  real *q_a = nullptr, *q_ad = nullptr;
  XnlClassDesc* d_classes = nullptr;
  XnlRec48* d_records = nullptr;
  int16_t* d_lookup = nullptr;
  real* d_lam75 = nullptr;
  real* d_tail_scale = nullptr;
  size_t resident_bytes = 0;
  int32_t max_nloc = 0;

  XnlFastDeepDevicePlan() = default;
  ~XnlFastDeepDevicePlan() { release(); }
  XnlFastDeepDevicePlan(const XnlFastDeepDevicePlan&) = delete;
  XnlFastDeepDevicePlan& operator=(const XnlFastDeepDevicePlan&) = delete;

  template <class T>
  bool up(const std::vector<T>& h, T*& d) {
    d = nullptr;
    if (h.empty()) return true;
    const size_t bytes = h.size() * sizeof(T);
    if (cudaMalloc(&d, bytes) != cudaSuccess) return false;
    if (cudaMemcpy(d, h.data(), bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
      cudaFree(d);
      d = nullptr;
      return false;
    }
    resident_bytes += bytes;
    return true;
  }

  bool upload(const XnlFastDeepPlanHost& h) {
    release();
    bool ok = true;
    ok = ok && up(h.sp.q_f, q_f) && up(h.sp.q_df, q_df);
    ok = ok && up(h.sp.q_sig, q_sig) && up(h.sp.q_dsig, q_dsig);
    ok = ok && up(h.sp.q_k, q_k) && up(h.sp.q_dk, q_dk);
    ok = ok && up(h.sp.q_kpow, q_kpow) && up(h.sp.q_cg, q_cg);
    ok = ok && up(h.sp.q_a, q_a) && up(h.sp.q_ad, q_ad);
    ok = ok && up(h.classes, d_classes) && up(h.records, d_records);
    ok = ok && up(h.class_lookup, d_lookup) && up(h.lam75, d_lam75) && up(h.tail_scale, d_tail_scale);
    if (!ok) {
      release();
      return false;
    }
    d_view = h.view();
    d_view.base_spec.q_f = q_f; d_view.base_spec.q_df = q_df;
    d_view.base_spec.q_sig = q_sig; d_view.base_spec.q_dsig = q_dsig;
    d_view.base_spec.q_k = q_k; d_view.base_spec.q_dk = q_dk;
    d_view.base_spec.q_kpow = q_kpow; d_view.base_spec.q_cg = q_cg;
    d_view.base_spec.q_a = q_a; d_view.base_spec.q_ad = q_ad;
    d_view.base_spec.q_xk = nullptr; d_view.base_spec.q_sk = nullptr;
    d_view.classes = d_classes;
    d_view.records = d_records;
    d_view.class_lookup = d_lookup;
    d_view.lam75 = d_lam75;
    d_view.tail_scale = d_tail_scale;
    max_nloc = 0;
    for (const auto& c : h.classes) {
      if (static_cast<int32_t>(c.nloc) > max_nloc) max_nloc = static_cast<int32_t>(c.nloc);
    }
    return true;
  }

  void release() {
    auto fp = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    fp(q_f); fp(q_df); fp(q_sig); fp(q_dsig);
    fp(q_k); fp(q_dk); fp(q_kpow); fp(q_cg);
    fp(q_a); fp(q_ad);
    fp(d_classes); fp(d_records); fp(d_lookup); fp(d_lam75); fp(d_tail_scale);
    resident_bytes = 0;
  }
};

struct XnlFastFroudeDevicePlan {
  XnlFastFroudePlanView d_view{};
  real *q_sig = nullptr, *q_dsig = nullptr, *q_a = nullptr, *q_ad = nullptr;
  XnlDepthTableMeta* d_tables = nullptr;
  XnlClassDesc* d_classes = nullptr;
  XnlRec48* d_records = nullptr;
  real* d_k_ext = nullptr;
  int32_t* d_lookup = nullptr;
  real *d_r_m15 = nullptr, *d_r_m2 = nullptr, *d_r_p2 = nullptr, *d_inv_kmax = nullptr;
  size_t resident_bytes = 0;
  int32_t max_nloc = 0;
  uint64_t upload_count = 0;

  XnlFastFroudeDevicePlan() = default;
  ~XnlFastFroudeDevicePlan() { release(); }
  XnlFastFroudeDevicePlan(const XnlFastFroudeDevicePlan&) = delete;
  XnlFastFroudeDevicePlan& operator=(const XnlFastFroudeDevicePlan&) = delete;

  template <class T>
  bool up(const std::vector<T>& h, T*& d) {
    d = nullptr;
    if (h.empty()) return true;
    const size_t bytes = h.size() * sizeof(T);
    if (cudaMalloc(&d, bytes) != cudaSuccess) return false;
    if (cudaMemcpy(d, h.data(), bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
      cudaFree(d);
      d = nullptr;
      return false;
    }
    resident_bytes += bytes;
    return true;
  }

  bool upload(const XnlFastFroudePlanHost& h) {
    release();
    bool ok = true;
    ok = ok && up(h.base_sp.q_sig, q_sig) && up(h.base_sp.q_dsig, q_dsig);
    ok = ok && up(h.base_sp.q_a, q_a) && up(h.base_sp.q_ad, q_ad);
    ok = ok && up(h.tables, d_tables) && up(h.classes, d_classes) && up(h.records, d_records);
    ok = ok && up(h.k_ext_flat, d_k_ext) && up(h.class_lookup, d_lookup);
    ok = ok && up(h.shift_r_m15, d_r_m15) && up(h.shift_r_m2, d_r_m2) && up(h.shift_r_p2, d_r_p2);
    ok = ok && up(h.inv_kmax_m_pow, d_inv_kmax);
    if (!ok) {
      release();
      return false;
    }
    d_view = h.view();
    d_view.ladder.master_plan.base_spec.q_sig = q_sig;
    d_view.ladder.master_plan.base_spec.q_dsig = q_dsig;
    d_view.ladder.master_plan.base_spec.q_a = q_a;
    d_view.ladder.master_plan.base_spec.q_ad = q_ad;
    d_view.ladder.master_plan.base_spec.q_f = nullptr;
    d_view.ladder.master_plan.base_spec.q_df = nullptr;
    d_view.ladder.master_plan.base_spec.q_k = nullptr;
    d_view.ladder.master_plan.base_spec.q_dk = nullptr;
    d_view.ladder.master_plan.base_spec.q_kpow = nullptr;
    d_view.ladder.master_plan.base_spec.q_cg = nullptr;
    d_view.ladder.master_plan.base_spec.q_xk = nullptr;
    d_view.ladder.master_plan.base_spec.q_sk = nullptr;
    d_view.ladder.master_plan.tables = d_tables;
    d_view.ladder.master_plan.classes = d_classes;
    d_view.ladder.master_plan.records = d_records;
    d_view.k_ext_flat = d_k_ext;
    d_view.class_lookup = d_lookup;
    d_view.shift_r_m15 = d_r_m15;
    d_view.shift_r_m2 = d_r_m2;
    d_view.shift_r_p2 = d_r_p2;
    d_view.inv_kmax_m_pow = d_inv_kmax;
    ++upload_count;
    return true;
  }

  void release() {
    auto fp = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    fp(q_sig); fp(q_dsig); fp(q_a); fp(q_ad);
    fp(d_tables); fp(d_classes); fp(d_records);
    fp(d_k_ext); fp(d_lookup); fp(d_r_m15); fp(d_r_m2); fp(d_r_p2); fp(d_inv_kmax);
    resident_bytes = 0;
  }
};

// Fail-closed Mode-2 Deep F1 launcher (0 B/pt global pair scratch, explicit opt-in required!).
template <bool kMutants = false>
inline XnlPlanStatus xnl_fast_launch_deep_gpu(const XnlFastDeepDevicePlan& dplan, const XnlFastKnobs& knobs,
                                              XnlMode requested_mode, bool explicit_opt_in,
                                              const XnlHoistLaunchArgs& args,
                                              real* d_pretail_xnl_all = nullptr,
                                              cudaStream_t stream = 0) {
  const XnlPlanStatus adm = xnl_fast_check_opt_in<kMutants>(dplan.d_view.cfg, requested_mode, explicit_opt_in, args.mutant);
  if (adm != XnlPlanStatus::kOk) return adm;
  if (args.n_work <= 0) return XnlPlanStatus::kOk;
  if (!args.work_pt_idx || !args.ac2 || !args.memnl4 || !args.depth) return XnlPlanStatus::kRuntimeError;
  if (dplan.max_nloc > 32 || dplan.d_view.nkq > 127 || dplan.d_view.naq > 255) {
    return XnlPlanStatus::kIndexWidthOverflow;
  }

  const int32_t smem_bytes = xnl_fast_deep_smem_bytes(dplan.d_view.nkq, dplan.d_view.naq, 8);
  int32_t dev = 0;
  int32_t max_smem = 49152;
  if (cudaGetDevice(&dev) == cudaSuccess) {
    cudaDeviceGetAttribute(&max_smem, cudaDevAttrMaxSharedMemoryPerBlock, dev);
  }
  if (smem_bytes > max_smem) return XnlPlanStatus::kSmemBudgetExceeded;

  k_xnl_fast_deep_points<kMutants><<<static_cast<unsigned int>(args.n_work), 256u,
                                     static_cast<size_t>(smem_bytes), stream>>>(
      dplan.d_view, knobs, args, d_pretail_xnl_all);
  return (cudaGetLastError() == cudaSuccess) ? XnlPlanStatus::kOk : XnlPlanStatus::kRuntimeError;
}

// Fail-closed Mode-2 Froude F4 launcher (0 B/pt global pair scratch, 0 bathy rebuilds, explicit opt-in required!).
template <bool kMutants = false>
inline XnlPlanStatus xnl_fast_launch_froude_gpu(const XnlFastFroudeDevicePlan& dplan, const XnlFastKnobs& knobs,
                                                XnlMode requested_mode, bool explicit_opt_in,
                                                const XnlHoistLaunchArgs& args,
                                                real* d_pretail_xnl_all = nullptr,
                                                cudaStream_t stream = 0) {
  const XnlPlanStatus adm = xnl_fast_check_opt_in<kMutants>(dplan.d_view.ladder.master_plan.cfg, requested_mode,
                                                            explicit_opt_in, args.mutant);
  if (adm != XnlPlanStatus::kOk) return adm;
  if (args.n_work <= 0) return XnlPlanStatus::kOk;
  if (!args.work_pt_idx || !args.ac2 || !args.memnl4 || !args.depth) return XnlPlanStatus::kRuntimeError;
  if (dplan.max_nloc > 32 || dplan.d_view.nkq > 127 || dplan.d_view.naq > 255) {
    return XnlPlanStatus::kIndexWidthOverflow;
  }

  const int32_t smem_bytes = xnl_fast_smem_bytes(dplan.d_view.nkq, dplan.d_view.naq, 4);
  int32_t dev = 0;
  int32_t max_smem = 49152;
  if (cudaGetDevice(&dev) == cudaSuccess) {
    cudaDeviceGetAttribute(&max_smem, cudaDevAttrMaxSharedMemoryPerBlock, dev);
  }
  if (smem_bytes > max_smem) return XnlPlanStatus::kSmemBudgetExceeded;

  k_xnl_fast_froude_points<kMutants><<<static_cast<unsigned int>(args.n_work), 128u,
                                       static_cast<size_t>(smem_bytes), stream>>>(
      dplan.d_view, knobs, args, d_pretail_xnl_all);
  return (cudaGetLastError() == cudaSuccess) ? XnlPlanStatus::kOk : XnlPlanStatus::kRuntimeError;
}

#endif  // defined(__CUDACC__)

}  // namespace xnl
}  // namespace phys
}  // namespace swg
