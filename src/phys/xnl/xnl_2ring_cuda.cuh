// ADR-0008 Mode-1 Strict 2-Ring SMEM Zero-Global-Scratch CUDA Kernel & Pull-P Fallback (IQUAD = 51/52/53).
//
// Authority:
//   docs/adr/ADR-0008-exact-xnl-wrt-gpu.md
//   docs/consortium/XNL_WRT_RESOLUTION.md
//   src/phys/xnl/xnl_plan_contract.h (frozen manager contract)
//
// Architecture & Invariants:
//   - 0 IEEE-754 bit diffs vs pinned serial SWAN 41.51 (bbd80445) across IQUAD = 51, 52, 53.
//   - 0 B/pt global pair scratch: entire 2-Ring working state fits in ~13.5-14.9 KiB SMEM
//     (>= 3 CTAs/SM on sm_61 confirmed dynamically via cudaOccupancyMaxActiveBlocksPerMultiprocessor).
//   - <= 64 regs/thread, 0 B register spills, 0 B local memory on BOTH sm_61 and offline sm_120
//     (-Xptxas=-warn-spills,-warn-lmem-usage,-Werror, --fmad=false).
//   - ZERO hardcoded architecture constants in device code (block shape derived on host from DeviceCaps
//     & occupancy query; warp geometry uses runtime warpSize).
//   - Rotation-uniform warp broadcast of verbatim 48-byte XnlRec48 via 128-bit __ldg (or optional 1-class
//     <= 1,440 B SMEM staging selected via template<bool kStageRecs> for E2 A/B benchmarking).
//   - Automatic zero-scratch Pull-P CUDA fallback whenever 2-Ring SMEM exceeds DeviceCaps.shared_mem_per_block_optin.
//   - Compile-time mutant isolation via template<bool kMutants = false> (0 mutant code when false).
#pragma once
#include <cstdint>

#include "core/device_caps.h"
#include "core/fn.h"
#include "math/bits.h"
#include "math/strict.h"
#include "phys/xnl/xnl_2ring.h"
#include "phys/xnl/xnl_eval.h"
#include "phys/xnl/xnl_plan_contract.h"
#include "phys/xnl/xnl_types.h"

#if defined(__CUDACC__)
#include <cuda_runtime.h>

namespace swg {
namespace phys {
namespace xnl {

// Reported launch configuration from host occupancy & DeviceCaps selection.
struct XnlLaunchConfig {
  int32_t block_threads = 0;
  int32_t smem_bytes = 0;
  int32_t active_ctas_per_sm = 0;
  bool use_pullp = false;
  bool stage_recs = false;
};

namespace cuda_2ring_detail {

// 16-byte alignment helper (matches xnl_2ring_smem_bytes in xnl_plan_contract.h).
__host__ __device__ inline int32_t align16_i(int32_t b) { return (b + 15) & ~15; }

// Exact integer div/mod for quotient < 256 (nkq, naq, cc <= 255 by admission).
// Avoids 32-bit runtime software divider expansion & LICM reciprocal register hoarding across hot loops!
__device__ inline int32_t divmod_q256(int32_t num, int32_t den, int32_t* rem_out) {
  int32_t q = 0;
  int32_t r = num;
  for (int32_t b = 7; b >= 0; --b) {
    const int32_t d = den << b;
    if (r >= d) {
      r -= d;
      q |= (1 << b);
    }
  }
  *rem_out = r;
  return q;
}

// Read-only cached AC2 load with exact SWAN swancom1.ftn:5819 local EMAX/ETOT rescale.
__device__ inline real read_ac2_scaled_ldg(const real* __restrict__ ac2_pt, int32_t bin_sw, real emax_scale) {
  const real raw = __ldg(ac2_pt + bin_sw);
  if (emax_scale == real(1.0f)) return raw;
  const real x = math::detail::mul_f(emax_scale, raw);
  return (x <= real(0.0f)) ? real(0.0f) : x;
}

// Fast SMEM/RO-cached start-index search for exact ascending absolute ia3 / ia1 reduction.
template <bool kMutants>
__device__ inline int32_t find_start_asc_ia3_fast(const int16_t* s_da_smem, const XnlClassDesc* cls,
                                                  int32_t cc, int32_t ia1_1based, int32_t naq,
                                                  int32_t eff_mutant) {
  if constexpr (kMutants) {
    if (eff_mutant == kXnlCrownMutWrapRelOrder) return 0;
  } else {
    (void)eff_mutant;
  }
  const int32_t s_first =
      s_da_smem ? static_cast<int32_t>(s_da_smem[0]) : static_cast<int32_t>(__ldg(&cls[0].s_delta_a));
  const int32_t s_last =
      s_da_smem ? static_cast<int32_t>(s_da_smem[cc - 1]) : static_cast<int32_t>(__ldg(&cls[cc - 1].s_delta_a));
  const int32_t nhalf = naq >> 1;
  const bool no_antipodal = ((naq & 1) != 0) || (s_first > -nhalf && s_last < nhalf);
  if (no_antipodal && (ia1_1based + s_first >= 1) && (ia1_1based + s_last <= naq)) {
    return 0;
  }
  int32_t best_c = 0;
  int32_t best_ia3 = naq + 1;
  for (int32_t c = 0; c < cc; ++c) {
    const int32_t s = s_da_smem ? static_cast<int32_t>(s_da_smem[c]) : static_cast<int32_t>(__ldg(&cls[c].s_delta_a));
    if (!ring_detail::class_active_for_ia1(s, ia1_1based, naq)) continue;
    const int32_t ia3 = ring_detail::wrap1_fast(ia1_1based + s, naq);
    if (ia3 < best_ia3) {
      best_ia3 = ia3;
      best_c = c;
    }
  }
  return best_c;
}

template <bool kMutants>
__device__ inline int32_t find_start_asc_ia1_fast(const int16_t* s_da_smem, const XnlClassDesc* cls,
                                                  int32_t cc, int32_t ia3_1based, int32_t naq,
                                                  int32_t eff_mutant) {
  if constexpr (kMutants) {
    if (eff_mutant == kXnlCrownMutWrapRelOrder) return cc - 1;
  } else {
    (void)eff_mutant;
  }
  const int32_t s_first =
      s_da_smem ? static_cast<int32_t>(s_da_smem[0]) : static_cast<int32_t>(__ldg(&cls[0].s_delta_a));
  const int32_t s_last =
      s_da_smem ? static_cast<int32_t>(s_da_smem[cc - 1]) : static_cast<int32_t>(__ldg(&cls[cc - 1].s_delta_a));
  const int32_t nhalf = naq >> 1;
  const bool no_antipodal = ((naq & 1) != 0) || (s_first > -nhalf && s_last < nhalf);
  if (no_antipodal && (ia3_1based - s_last >= 1) && (ia3_1based - s_first <= naq)) {
    return cc - 1;
  }
  int32_t best_c = cc - 1;
  int32_t best_ia1 = naq + 1;
  for (int32_t c = 0; c < cc; ++c) {
    const int32_t s = s_da_smem ? static_cast<int32_t>(s_da_smem[c]) : static_cast<int32_t>(__ldg(&cls[c].s_delta_a));
    const int32_t ia1 = ring_detail::wrap1_fast(ia3_1based - s, naq);
    if (!ring_detail::class_active_for_ia1(s, ia1, naq)) continue;
    if (ia1 < best_ia1) {
      best_ia1 = ia1;
      best_c = c;
    }
  }
  return best_c;
}

// Device-only lean read-only load of XnlRec48 + dead-DIAG-elided locus integral.
// Uses rec_idx in [rec_off, rec_off + nloc) against plan.records (in cmem[0]) and keeps k2/k4 live ranges
// strictly disjoint -> <= 64 regs & 0 spills on BOTH sm_61 and sm_120!
template <bool kFromSmem>
__device__ inline real eval_locus_t13_fast(int32_t nkq, int32_t naq, int32_t iq_interp,
                                           uint8_t itrans, uint32_t rec_beg, uint32_t nloc,
                                           int32_t ibeta, const XnlRec48* __restrict__ rec_base,
                                           real qn13p, real qn13d) {
  using namespace math::detail;
  extern __shared__ uint8_t smem_raw[];
  const real* const s_nspec = reinterpret_cast<const real*>(smem_raw);
  const bool mirrored = (itrans == 2u || itrans == 6u);
  const bool swap_ik = (itrans == 6u);
  const int32_t mirror_base = ibeta + (iq_interp - 1);
  const uint4* vp = reinterpret_cast<const uint4*>(rec_base + rec_beg);

  real t13 = real(0.0f);

  if (iq_interp == 2) {
    for (uint32_t cnt = nloc; cnt > 0u; --cnt, vp += 3) {
      const uint32_t hdr = kFromSmem ? vp[0].x : __ldg(&vp[0].x);
      const uint4 v2 = kFromSmem ? vp[2] : __ldg(vp + 2);
      const int32_t rik2 = static_cast<int32_t>(hdr & 0xffu);
      const int32_t ria2 = static_cast<int32_t>((hdr >> 8) & 0xffu);
      const int32_t rik4 = static_cast<int32_t>((hdr >> 16) & 0xffu);
      const int32_t ria4 = static_cast<int32_t>((hdr >> 24) & 0xffu);
      const int32_t jk2 = swap_ik ? rik4 : rik2;
      const int32_t jk4 = swap_ik ? rik2 : rik4;
      int32_t ja2_0 = mirrored ? (mirror_base - ria2) : ((ria2 - 1) + ibeta);
      if (ja2_0 < 0) ja2_0 += naq;
      if (ja2_0 >= naq) ja2_0 -= naq;
      int32_t ja4_0 = mirrored ? (mirror_base - ria4) : ((ria4 - 1) + ibeta);
      if (ja4_0 < 0) ja4_0 += naq;
      if (ja4_0 >= naq) ja4_0 -= naq;
      const real qn2 = mul_f(s_nspec[(jk2 - 1) * naq + ja2_0], u32_to_f32(v2.z));
      const real qn4 = mul_f(s_nspec[(jk4 - 1) * naq + ja4_0], u32_to_f32(v2.w));
      const real nprod = add_f(mul_f(qn13p, sub_f(qn4, qn2)), mul_f(mul_f(qn2, qn4), qn13d));
      t13 = add_f(t13, mul_f(nprod, u32_to_f32(v2.y)));
    }
    return t13;
  }

  // Bilinear branch (SWAN default iq_interp == 1): hoist mirrored outside inner loop & keep k2/k4 live ranges disjoint!
  if (!mirrored) {
    for (uint32_t cnt = nloc; cnt > 0u; --cnt, vp += 3) {
      const uint4 v0 = kFromSmem ? vp[0] : __ldg(vp + 0);
      const uint32_t hdr = v0.x;

      real qn2;
      {
        const uint32_t w4k2_u = kFromSmem ? vp[1].x : __ldg(&vp[1].x);
        const int32_t jk2 = static_cast<int32_t>(hdr & 0xffu);
        const int32_t step2 = (jk2 < nkq) ? naq : 0;
        int32_t ja2_0 = static_cast<int32_t>((hdr >> 8) & 0xffu) - 1 + ibeta;
        if (ja2_0 >= naq) ja2_0 -= naq;
        const int32_t ja2p_0 = (ja2_0 + 1 == naq) ? 0 : (ja2_0 + 1);
        const int32_t r2a = (jk2 - 1) * naq;
        const real s2 = add_f(
            add_f(add_f(mul_f(u32_to_f32(v0.y), s_nspec[r2a + ja2_0]),
                        mul_f(u32_to_f32(v0.z), s_nspec[r2a + step2 + ja2_0])),
                  mul_f(u32_to_f32(v0.w), s_nspec[r2a + ja2p_0])),
            mul_f(u32_to_f32(w4k2_u), s_nspec[r2a + step2 + ja2p_0]));
        qn2 = mul_f(s2, u32_to_f32(kFromSmem ? vp[2].z : __ldg(&vp[2].z)));
      }

      const uint4 v1 = kFromSmem ? vp[1] : __ldg(vp + 1);
      const uint4 v2 = kFromSmem ? vp[2] : __ldg(vp + 2);
      real qn4;
      {
        const int32_t jk4 = static_cast<int32_t>((hdr >> 16) & 0xffu);
        const int32_t step4 = (jk4 < nkq) ? naq : 0;
        int32_t ja4_0 = static_cast<int32_t>((hdr >> 24) & 0xffu) - 1 + ibeta;
        if (ja4_0 >= naq) ja4_0 -= naq;
        const int32_t ja4p_0 = (ja4_0 + 1 == naq) ? 0 : (ja4_0 + 1);
        const int32_t r4a = (jk4 - 1) * naq;
        const real s4 = add_f(
            add_f(add_f(mul_f(u32_to_f32(v1.y), s_nspec[r4a + ja4_0]),
                        mul_f(u32_to_f32(v1.z), s_nspec[r4a + step4 + ja4_0])),
                  mul_f(u32_to_f32(v1.w), s_nspec[r4a + ja4p_0])),
            mul_f(u32_to_f32(v2.x), s_nspec[r4a + step4 + ja4p_0]));
        qn4 = mul_f(s4, u32_to_f32(v2.w));
      }

      const real nprod = add_f(mul_f(qn13p, sub_f(qn4, qn2)), mul_f(mul_f(qn2, qn4), qn13d));
      t13 = add_f(t13, mul_f(u32_to_f32(v2.y), nprod));
    }
  } else {
    for (uint32_t cnt = nloc; cnt > 0u; --cnt, vp += 3) {
      const uint4 v0 = kFromSmem ? vp[0] : __ldg(vp + 0);
      const uint32_t hdr = v0.x;

      real qn2;
      {
        const uint32_t w4k2_u = kFromSmem ? vp[1].x : __ldg(&vp[1].x);
        const int32_t jk2 = static_cast<int32_t>(swap_ik ? ((hdr >> 16) & 0xffu) : (hdr & 0xffu));
        const int32_t step2 = (jk2 < nkq) ? naq : 0;
        int32_t ja2_0 = mirror_base - static_cast<int32_t>((hdr >> 8) & 0xffu);
        if (ja2_0 < 0) ja2_0 += naq;
        const int32_t ja2p_0 = (ja2_0 + 1 == naq) ? 0 : (ja2_0 + 1);
        const int32_t r2a = (jk2 - 1) * naq;
        const real s2 = add_f(
            add_f(add_f(mul_f(u32_to_f32(v0.w), s_nspec[r2a + ja2_0]),
                        mul_f(u32_to_f32(w4k2_u), s_nspec[r2a + step2 + ja2_0])),
                  mul_f(u32_to_f32(v0.y), s_nspec[r2a + ja2p_0])),
            mul_f(u32_to_f32(v0.z), s_nspec[r2a + step2 + ja2p_0]));
        qn2 = mul_f(s2, u32_to_f32(kFromSmem ? vp[2].z : __ldg(&vp[2].z)));
      }

      const uint4 v1 = kFromSmem ? vp[1] : __ldg(vp + 1);
      const uint4 v2 = kFromSmem ? vp[2] : __ldg(vp + 2);
      real qn4;
      {
        const int32_t jk4 = static_cast<int32_t>(swap_ik ? (hdr & 0xffu) : ((hdr >> 16) & 0xffu));
        const int32_t step4 = (jk4 < nkq) ? naq : 0;
        int32_t ja4_0 = mirror_base - static_cast<int32_t>((hdr >> 24) & 0xffu);
        if (ja4_0 < 0) ja4_0 += naq;
        const int32_t ja4p_0 = (ja4_0 + 1 == naq) ? 0 : (ja4_0 + 1);
        const int32_t r4a = (jk4 - 1) * naq;
        const real s4 = add_f(
            add_f(add_f(mul_f(u32_to_f32(v1.w), s_nspec[r4a + ja4_0]),
                        mul_f(u32_to_f32(v2.x), s_nspec[r4a + step4 + ja4_0])),
                  mul_f(u32_to_f32(v1.y), s_nspec[r4a + ja4p_0])),
            mul_f(u32_to_f32(v1.z), s_nspec[r4a + step4 + ja4p_0]));
        qn4 = mul_f(s4, u32_to_f32(v2.w));
      }

      const real nprod = add_f(mul_f(qn13p, sub_f(qn4, qn2)), mul_f(mul_f(qn2, qn4), qn13d));
      t13 = add_f(t13, mul_f(u32_to_f32(v2.y), nprod));
    }
  }
  return t13;
}

// Cooperative ring evaluation (takes plan by const ref + uses extern __shared__ directly -> 0 SMEM ptr regs!).
// Schedules tail warps FIRST (wt < t_warps) so uniform warps finish the final wave without stragglers.
template <bool kMutants, bool kStageRecs>
__device__ inline void eval_ring_cuda(const XnlRingPlanView& plan, uint32_t cls_off, int32_t cc,
                                      real qn_min_ik3, int32_t ik1, int32_t ik3, int32_t raw_mutant,
                                      int32_t ring_byte_off, int32_t stage_byte_off) {
  using namespace math::detail;
  extern __shared__ uint8_t smem_raw[];
  const real* const s_nspec = reinterpret_cast<const real*>(smem_raw);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t nthr = static_cast<int32_t>(blockDim.x);
  const int32_t nkq = plan.nkq;
  const int32_t naq = plan.naq;

  if constexpr (kStageRecs) {
    const int32_t eff_mutant = ring_detail::resolve_mutant<kMutants>(plan.cfg, raw_mutant);
    const int32_t iq_filt = (kMutants && eff_mutant == kXnlMutWrtDisableFilt) ? 0 : plan.cfg.iq_filt;
    const bool apply_sym2 = (plan.cfg.iq_sym == 1) && !(kMutants && eff_mutant == kXnlMutWrtDropSym2);
    XnlRec48* const s_rec_stage = reinterpret_cast<XnlRec48*>(smem_raw + stage_byte_off);
    for (int32_t c = 0; c < cc; ++c) {
      const XnlClassDesc cd = plan.classes[cls_off + static_cast<uint32_t>(c)];
      const uint32_t nloc = static_cast<uint32_t>(cd.nloc);
      const int32_t n_u4 = static_cast<int32_t>(nloc) * 3;
      const uint4* src_u4 = reinterpret_cast<const uint4*>(plan.records + cd.rec_offset);
      uint4* dst_u4 = reinterpret_cast<uint4*>(s_rec_stage);
      for (int32_t k = tid; k < n_u4; k += nthr) {
        dst_u4[k] = __ldg(src_u4 + k);
      }
      __syncthreads();

      for (int32_t ia1_0 = tid; ia1_0 < naq; ia1_0 += nthr) {
        const int32_t ia1 = ia1_0 + 1;
        real t13 = real(0.0f);
        if (nloc > 0u && ring_detail::class_active_for_ia1(static_cast<int32_t>(cd.s_delta_a), ia1, naq)) {
          const int32_t ia3_0 = ring_detail::wrap0_fast(ia1_0 + static_cast<int32_t>(cd.s_delta_a), naq);
          const real qn1 = s_nspec[(ik1 - 1) * naq + ia1_0];
          const real qn3 = s_nspec[(ik3 - 1) * naq + ia3_0];
          bool pass = true;
          if (iq_filt != 0) {
            const real a_dif = sub_f(
                real(180.0f),
                eval_detail::abs_f(sub_f(real(180.0f),
                                         eval_detail::abs_f(sub_f(__ldg(plan.base_spec.q_ad + ia1_0),
                                                                  __ldg(plan.base_spec.q_ad + ia3_0))))));
            if (a_dif > plan.cfg.qf_dmax || (qn1 < qn_min_ik3 && qn3 < qn_min_ik3)) pass = false;
          }
          if (pass) {
            const bool mirrored = (cd.itrans == 2u || cd.itrans == 6u);
            const int32_t ibeta = mirrored ? static_cast<int32_t>(__ldg(plan.ibeta_tab + ia1_0)) : ia1_0;
            t13 = eval_locus_t13_fast<true>(nkq, naq, plan.cfg.iq_interp, cd.itrans, 0u, nloc, ibeta,
                                            s_rec_stage, mul_f(qn1, qn3), sub_f(qn3, qn1));
            if (apply_sym2) t13 = mul_f(real(2.0f), t13);
          }
        }
        reinterpret_cast<real*>(smem_raw + ring_byte_off)[c * naq + ia1_0] = t13;
      }
      __syncthreads();
    }
  } else {
    (void)stage_byte_off;
    // Portable runtime warpSize shift (no hardcoded 32/64; eliminates software runtime divider for warpSize!).
    const uint32_t naq_u = static_cast<uint32_t>(naq);
    const uint32_t cc_u = static_cast<uint32_t>(cc);
    uint32_t total_warps = 0u;
    uint32_t wt = 0u;
    {
      const uint32_t wmask = static_cast<uint32_t>(warpSize) - 1u;
      const uint32_t wshift = static_cast<uint32_t>(__ffs(warpSize) - 1);
      total_warps = cc_u * (naq_u >> wshift) + ((cc_u * (naq_u & wmask) + wmask) >> wshift);
      wt = threadIdx.x >> wshift;
    }

    for (; wt < total_warps; wt += (blockDim.x >> static_cast<uint32_t>(__ffs(warpSize) - 1))) {
      int32_t c = 0;
      int32_t ia1_0 = -1;
      {
        const uint32_t wmask = static_cast<uint32_t>(warpSize) - 1u;
        const uint32_t wshift = static_cast<uint32_t>(__ffs(warpSize) - 1);
        const uint32_t lane = threadIdx.x & wmask;
        const uint32_t full_chunks = naq_u >> wshift;
        const uint32_t rem = naq_u & wmask;
        const uint32_t t_pairs = cc_u * rem;
        const uint32_t t_warps = (t_pairs + wmask) >> wshift;
        if (wt < t_warps) {
          const uint32_t t_idx = (wt << wshift) + lane;
          if (t_idx < t_pairs) {
            int32_t rem_ia = 0;
            c = divmod_q256(static_cast<int32_t>(t_idx), static_cast<int32_t>(rem), &rem_ia);
            ia1_0 = static_cast<int32_t>(full_chunks << wshift) + rem_ia;
          }
        } else {
          const uint32_t u = wt - t_warps;
          int32_t ch = 0;
          if (full_chunks == 1u) {
            c = static_cast<int32_t>(u);
          } else {
            c = divmod_q256(static_cast<int32_t>(u), static_cast<int32_t>(full_chunks), &ch);
          }
          ia1_0 = static_cast<int32_t>((static_cast<uint32_t>(ch) << wshift) + lane);
        }
      }

      real qn13p = real(0.0f), qn13d = real(0.0f);
      bool pass = false;

      if (ia1_0 >= 0) {
        const uint32_t ci = cls_off + static_cast<uint32_t>(c);
        const int32_t s_da = static_cast<int32_t>(__ldg(&plan.classes[ci].s_delta_a));
        const uint32_t nloc = static_cast<uint32_t>(__ldg(&plan.classes[ci].nloc));
        const int32_t ia3_0 = ring_detail::wrap0_fast(ia1_0 + s_da, naq);
        const real qn1 = s_nspec[(ik1 - 1) * naq + ia1_0];
        const real qn3 = s_nspec[(ik3 - 1) * naq + ia3_0];
        pass = (nloc > 0u) && ring_detail::class_active_for_ia1(s_da, ia1_0 + 1, naq);
        const int32_t iq_filt =
            (kMutants && ring_detail::resolve_mutant<kMutants>(plan.cfg, raw_mutant) == kXnlMutWrtDisableFilt)
                ? 0
                : plan.cfg.iq_filt;
        if (pass && iq_filt != 0) {
          const real a_dif = sub_f(
              real(180.0f),
              eval_detail::abs_f(sub_f(real(180.0f),
                                       eval_detail::abs_f(sub_f(__ldg(plan.base_spec.q_ad + ia1_0),
                                                                __ldg(plan.base_spec.q_ad + ia3_0))))));
          if (a_dif > plan.cfg.qf_dmax || (qn1 < qn_min_ik3 && qn3 < qn_min_ik3)) pass = false;
        }
        if (pass) {
          qn13p = mul_f(qn1, qn3);
          qn13d = sub_f(qn3, qn1);
        }
      }

      const int32_t out_idx = (ia1_0 >= 0) ? (c * naq + ia1_0) : -1;
      real t13 = real(0.0f);
      if (__any_sync(__activemask(), pass)) {
        if (pass) {
          const uint32_t ci = cls_off + static_cast<uint32_t>(c);
          const uint8_t itrans = __ldg(&plan.classes[ci].itrans);
          const uint32_t rec_beg = __ldg(&plan.classes[ci].rec_offset);
          const uint32_t nloc = static_cast<uint32_t>(__ldg(&plan.classes[ci].nloc));
          const bool mirrored = (itrans == 2u || itrans == 6u);
          const int32_t ibeta = mirrored ? static_cast<int32_t>(__ldg(plan.ibeta_tab + ia1_0)) : ia1_0;
          t13 = eval_locus_t13_fast<false>(nkq, naq, plan.cfg.iq_interp, itrans, rec_beg, nloc, ibeta,
                                           plan.records, qn13p, qn13d);
          const bool apply_sym2 =
              (plan.cfg.iq_sym == 1) &&
              !(kMutants && ring_detail::resolve_mutant<kMutants>(plan.cfg, raw_mutant) == kXnlMutWrtDropSym2);
          if (apply_sym2) t13 = mul_f(real(2.0f), t13);
        }
      }
      if (out_idx >= 0) {
        reinterpret_cast<real*>(smem_raw + ring_byte_off)[out_idx] = t13;
      }
    }
  }
}

// Fresh blockIdx.x reload helper (cold Phase-1/2 boundaries only): stops CUDA 13.1 cicc from holding a
// 64-bit sign-extended work index live across Phase 1 and spilling 8 B under __launch_bounds__(256, 4).
__device__ __forceinline__ int32_t load_work_id_fresh() {
  uint32_t r;
  asm volatile("mov.u32 %0, %%ctaid.x;" : "=r"(r));
  return static_cast<int32_t>(r);
}

// =========================================================================================================
// 1. Crown-Jewel 2-Ring SMEM CUDA Kernel (0 B/pt global pair scratch, <= 64 regs, 0 spills sm_61 & sm_120!)
//    __launch_bounds__(256, 4) enforces <= 64 regs/thr across sm_61 & sm_120 (CUDA 12.9 & 13.1)!
// =========================================================================================================
template <bool kMutants, bool kStageRecs>
__global__ __launch_bounds__(256, 4) void k_xnl_2ring_smem(XnlRingPlanView plan, XnlHoistLaunchArgs args,
                                                           const real* __restrict__ sigma_opt,
                                                           const real* __restrict__ angle_opt,
                                                           const uint8_t* __restrict__ d_work_eligible) {
  using namespace math::detail;
  const int32_t w = static_cast<int32_t>(blockIdx.x);
  if (w >= args.n_work) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t nthr = static_cast<int32_t>(blockDim.x);
  if (d_work_eligible != nullptr && __ldg(d_work_eligible + w) == 0u) {
    if (tid == 0 && args.work_events) args.work_events[w] = kXnlCrownNone;
    return;
  }

  const int32_t nkq = plan.nkq;
  const int32_t naq = plan.naq;
  const int32_t nbins = nkq * naq;

  {
    const int32_t pt = __ldg(args.work_pt_idx + w);
    const int32_t cs = __ldg(args.work_case_idx + w);
    const int32_t tab_idx = __ldg(args.work_table_idx + w);
    const int32_t dg = args.case_depth_group ? __ldg(args.case_depth_group + cs) : 0;
    const real raw_dep = __ldg(args.depth + static_cast<int64_t>(dg) * args.depth_case_stride + static_cast<int64_t>(pt));
    const real eff_depth = (plan.cfg.iquad == 1 || plan.cfg.iquad == 2) ? plan.cfg.q_maxdepth : raw_dep;
    if (eff_depth < plan.cfg.q_mindepth || tab_idx < 0 || tab_idx >= plan.n_tables) {
      real* const mem_pt = args.memnl4 + static_cast<int64_t>(cs) * args.memnl4_case_stride +
                           static_cast<int64_t>(pt) * static_cast<int64_t>(nbins);
      for (int32_t bi = tid; bi < nbins; bi += nthr) mem_pt[bi] = real(0.0f);
      if (tid == 0 && args.work_events) {
        const uint32_t ev = (eff_depth < plan.cfg.q_mindepth) ? kXnlCrown2RingRan : kXnlCrownNonFiniteGuard;
        args.work_events[w] = ev;
      }
      return;
    }
  }

  extern __shared__ uint8_t smem_raw[];
  const int32_t max_diag = (plan.max_ring_classes > 1) ? (plan.max_ring_classes - 1) : 1;
  const int32_t max_off = (plan.max_ring_classes > 0) ? plan.max_ring_classes : 1;
  auto smem_off_xnl = [&]() -> int32_t { return align16_i(nbins * static_cast<int32_t>(sizeof(real))); };
  auto smem_off_rdiag = [&]() -> int32_t { return 2 * smem_off_xnl(); };
  auto smem_off_rcur = [&]() -> int32_t {
    return smem_off_rdiag() + align16_i(naq * max_diag * static_cast<int32_t>(sizeof(real)));
  };
  auto smem_off_ptq = [&]() -> int32_t {
    return smem_off_rcur() + align16_i(naq * max_off * static_cast<int32_t>(sizeof(real)));
  };
  auto smem_off_scal = [&]() -> int32_t {
    return smem_off_ptq() + align16_i(5 * nkq * static_cast<int32_t>(sizeof(real)));
  };

  // -------------------------------------------------------------------------------------------------------
  // Phase 0: Per-point spectral arrays (q_k, q_dk, q_kpow, cg, q_sig) + A->N(kx,ky) + exact qn_max.
  // -------------------------------------------------------------------------------------------------------
  {
    real* const s_nspec = reinterpret_cast<real*>(smem_raw);
    real* const s_xnl = reinterpret_cast<real*>(smem_raw + smem_off_xnl());
    real* const s_ptq = reinterpret_cast<real*>(smem_raw + smem_off_ptq());
    real* const s_scal = reinterpret_cast<real*>(smem_raw + smem_off_scal());
    const int32_t pt = __ldg(args.work_pt_idx + w);
    const int32_t cs = __ldg(args.work_case_idx + w);
    const int32_t dg = args.case_depth_group ? __ldg(args.case_depth_group + cs) : 0;
    const real raw_dep = __ldg(args.depth + static_cast<int64_t>(dg) * args.depth_case_stride + static_cast<int64_t>(pt));
    const real eff_depth = (plan.cfg.iquad == 1 || plan.cfg.iquad == 2) ? plan.cfg.q_maxdepth : raw_dep;

    const real* sigma_in = nullptr;
    real angle_delta_unused = real(0.0f);
    ring_detail::resolve_sigma_and_delta(plan, sigma_opt, angle_opt, &sigma_in, &angle_delta_unused);

    real* const s_qk = s_ptq;
    real* const s_qdk = s_qk + nkq;
    real* const s_qkpow = s_qdk + nkq;
    real* const s_cg = s_qkpow + nkq;
    real* const s_qsig = s_cg + nkq;

    for (int32_t ik = tid; ik < nkq; ik += nthr) {
      const real qsig_v = __ldg(plan.base_spec.q_sig + ik);
      s_qsig[ik] = qsig_v;
      s_cg[ik] = xnl_z_cmpcg(__ldg(sigma_in + ik), eff_depth, plan.cfg.q_grav);
      if (plan.cfg.iq_disp == 1) {
        s_qk[ik] = __ldg(plan.base_spec.q_k + ik);
        s_qdk[ik] = __ldg(plan.base_spec.q_dk + ik);
        s_qkpow[ik] = __ldg(plan.base_spec.q_kpow + ik);
      } else {
        s_qk[ik] = xnl_z_wnumb(qsig_v, eff_depth, plan.cfg.q_grav);
      }
    }
    __syncthreads();

    if (plan.cfg.iq_disp != 1) {
      const real qk0 = s_qk[0];
      for (int32_t ik = tid; ik < nkq; ik += nthr) {
        s_qkpow[ik] = math::strict::powf(div_f(qk0, s_qk[ik]), real(7.5f));
      }
      if (tid == 0) xnl_z_steps(s_qk, s_qdk, nkq);
      __syncthreads();
    }

    const real emax_scale = args.work_emax_scale ? __ldg(args.work_emax_scale + w) : real(1.0f);
    const real* const ac2_pt = args.ac2 + static_cast<int64_t>(cs) * args.ac2_case_stride +
                               static_cast<int64_t>(pt) * static_cast<int64_t>(nbins);
    real local_max = real(-1.0e38f);
    bool have_val = false;
    for (int32_t bi = tid; bi < nbins; bi += nthr) {
      int32_t ia0_unused = 0;
      const int32_t ik = divmod_q256(bi, naq, &ia0_unused);
      const real a_val = read_ac2_scaled_ldg(ac2_pt, bi, emax_scale);
      const real nv = mul_f(div_f(a_val, s_qk[ik]), s_cg[ik]);
      s_nspec[bi] = nv;
      s_xnl[bi] = real(0.0f);
      if (!have_val || nv > local_max) {
        local_max = nv;
        have_val = true;
      }
    }
    const uint32_t wsize_u = static_cast<uint32_t>(warpSize);
    const uint32_t wmask = wsize_u - 1u;
    const uint32_t wshift = static_cast<uint32_t>(__ffs(warpSize) - 1);
    const int32_t warp_id = static_cast<int32_t>(threadIdx.x >> wshift);
    const int32_t lane = static_cast<int32_t>(threadIdx.x & wmask);
    const int32_t n_warps = static_cast<int32_t>((blockDim.x + wmask) >> wshift);
    const unsigned mask = __activemask();
    for (int32_t offset = static_cast<int32_t>(wsize_u >> 1); offset > 0; offset >>= 1) {
      const real other = __shfl_down_sync(mask, local_max, offset);
      if (other > local_max) local_max = other;
    }
    if (lane == 0) s_scal[warp_id] = local_max;
    __syncthreads();
    if (tid == 0) {
      real gmax = s_scal[0];
      for (int32_t iw = 1; iw < n_warps; ++iw) {
        if (s_scal[iw] > gmax) gmax = s_scal[iw];
      }
      s_scal[0] = gmax;
      s_scal[1] = real(0.0f);
    }
    __syncthreads();
  }

  // -------------------------------------------------------------------------------------------------------
  // Phase 1: Main 2-Ring Exact-Order Loop (ik1 = 1 .. nkq).
  // Unified single eval_ring_cuda call site for both diagonal (ik3 == ik1) and off-diagonal (ik3 > ik1)
  // halves code size & register pressure -> <= 64 regs & 0 spills on BOTH sm_61 and sm_120!
  // -------------------------------------------------------------------------------------------------------
  {
    constexpr int32_t kMaxSmemDa = 28;

    for (int32_t ik1 = 1; ik1 <= nkq; ++ik1) {
      const int32_t tab_b = __ldg(args.work_table_idx + load_work_id_fresh()) * (nkq + 1);
      const uint32_t rbeg_init = __ldg(plan.row_ring_offset + tab_b + (ik1 - 1));
      const uint32_t rend = __ldg(plan.row_ring_offset + tab_b + ik1);

      // Steps A + B unified: evaluate & reduce diagonal ring (ik3 == ik1, r == rbeg) and off-diagonal rings (ik3 > ik1).
      for (uint32_t r = rbeg_init; r < rend; ++r) {
        const uint16_t rflags = __ldg(&plan.rings[r].flags);
        if ((rflags & 1u) != 0u && args.elide_dead_tail && (plan.cfg.iq_tail == 1)) {
          if (tid == 0) reinterpret_cast<real*>(smem_raw + smem_off_scal())[1] = real(1.0f);
          continue;
        }
        const int32_t ik3 = static_cast<int32_t>(__ldg(&plan.rings[r].ik3));
        {
          const int32_t iq_filt =
              (kMutants && ring_detail::resolve_mutant<kMutants>(plan.cfg, args.mutant) == kXnlMutWrtDisableFilt)
                  ? 0
                  : plan.cfg.iq_filt;
          if ((ik3 != ik1) && iq_filt != 0) {
            const real* const s_ptq = reinterpret_cast<const real*>(smem_raw + smem_off_ptq());
            const real qk1_t = s_ptq[ik1 - 1];
            const real qk3_t = s_ptq[ik3 - 1];
            const real k_rat = eval_detail::max_f(div_f(qk1_t, qk3_t), div_f(qk3_t, qk1_t));
            if (k_rat > plan.cfg.qf_krat) continue;
          }
        }

        {
          const uint32_t r_cls_off = __ldg(&plan.rings[r].class_offset);
          const int32_t rcc = static_cast<int32_t>(__ldg(&plan.rings[r].class_count));
          if (rcc <= kMaxSmemDa && tid < rcc) {
            reinterpret_cast<int16_t*>(smem_raw + smem_off_scal() + 8)[tid] =
                __ldg(&plan.classes[r_cls_off + static_cast<uint32_t>(tid)].s_delta_a);
          }
          const real qn_max_v = reinterpret_cast<const real*>(smem_raw + smem_off_scal())[0];
          const real kpow3_v = reinterpret_cast<const real*>(smem_raw + smem_off_ptq())[2 * nkq + (ik3 - 1)];
          const real qn_min_3 = mul_f(mul_f(plan.cfg.qf_frac, qn_max_v), kpow3_v);
          eval_ring_cuda<kMutants, kStageRecs>(plan, r_cls_off, rcc, qn_min_3, ik1, ik3, args.mutant,
                                               (ik3 == ik1) ? smem_off_rdiag() : smem_off_rcur(),
                                               kStageRecs ? (smem_off_scal() + align16_i(64)) : 0);
        }
        if constexpr (!kStageRecs) __syncthreads();

        {
          const int32_t eff_mutant = ring_detail::resolve_mutant<kMutants>(plan.cfg, args.mutant);
          const uint32_t r_cls_off = __ldg(&plan.rings[r].class_offset);
          const int32_t rcc = static_cast<int32_t>(__ldg(&plan.rings[r].class_count));
          const int16_t* const da_sm =
              (rcc <= kMaxSmemDa) ? reinterpret_cast<const int16_t*>(smem_raw + smem_off_scal() + 8) : nullptr;
          const XnlClassDesc* const rcls = plan.classes + r_cls_off;
          real* const s_xnl = reinterpret_cast<real*>(smem_raw + smem_off_xnl());
          const real* const s_ptq = reinterpret_cast<const real*>(smem_raw + smem_off_ptq());
          const real q_delta = plan.base_spec.q_delta;
          const real qk1 = s_ptq[ik1 - 1];
          const real qdk1 = s_ptq[nkq + (ik1 - 1)];

          if (ik3 == ik1) {
            const real* const s_ring_diag = reinterpret_cast<const real*>(smem_raw + smem_off_rdiag());
#pragma unroll 1
            for (int32_t a0 = tid; a0 < naq; a0 += nthr) {
              const int32_t a = a0 + 1;
              real acc = s_xnl[(ik1 - 1) * naq + a0];
              {
                const int32_t c0_in = find_start_asc_ia1_fast<kMutants>(da_sm, rcls, rcc, a, naq, eff_mutant);
                for (int32_t j = 0; j < rcc; ++j) {
                  int32_t c = c0_in - j;
                  if (c < 0) c += rcc;
                  const int32_t s =
                      da_sm ? static_cast<int32_t>(da_sm[c]) : static_cast<int32_t>(__ldg(&rcls[c].s_delta_a));
                  const int32_t ia1 = ring_detail::wrap1_fast(a - s, naq);
                  if (ia1 < a && ring_detail::class_active_for_ia1(s, ia1, naq)) {
                    acc = ring_detail::apply_incoming_minus<kMutants>(
                        acc, s_ring_diag[c * naq + (ia1 - 1)], qk1, q_delta, qdk1, eff_mutant);
                  }
                }
              }
              {
                const int32_t c0_out = find_start_asc_ia3_fast<kMutants>(da_sm, rcls, rcc, a, naq, eff_mutant);
                for (int32_t j = 0; j < rcc; ++j) {
                  int32_t c = c0_out + j;
                  if (c >= rcc) c -= rcc;
                  const int32_t s =
                      da_sm ? static_cast<int32_t>(da_sm[c]) : static_cast<int32_t>(__ldg(&rcls[c].s_delta_a));
                  if (ring_detail::class_active_for_ia1(s, a, naq)) {
                    acc = ring_detail::apply_outgoing_plus<kMutants>(
                        acc, s_ring_diag[c * naq + a0], qk1, q_delta, qdk1);
                  }
                }
              }
              if constexpr (kMutants) {
                if (eff_mutant == kXnlCrownMutEarlyHeldDiag) {
                  const int32_t c0_eh = find_start_asc_ia1_fast<kMutants>(da_sm, rcls, rcc, a, naq, eff_mutant);
                  for (int32_t j = 0; j < rcc; ++j) {
                    int32_t c = c0_eh - j;
                    if (c < 0) c += rcc;
                    const int32_t s =
                        da_sm ? static_cast<int32_t>(da_sm[c]) : static_cast<int32_t>(__ldg(&rcls[c].s_delta_a));
                    const int32_t ia1 = ring_detail::wrap1_fast(a - s, naq);
                    if (ia1 > a && ring_detail::class_active_for_ia1(s, ia1, naq)) {
                      acc = ring_detail::apply_incoming_minus<kMutants>(
                          acc, s_ring_diag[c * naq + (ia1 - 1)], qk1, q_delta, qdk1, eff_mutant);
                    }
                  }
                }
              }
              s_xnl[(ik1 - 1) * naq + a0] = acc;
            }
          } else {
            const real* const s_ring_cur = reinterpret_cast<const real*>(smem_raw + smem_off_rcur());
            const real qk3 = s_ptq[ik3 - 1];
            const real qdk3 = s_ptq[nkq + (ik3 - 1)];
#pragma unroll 1
            for (int32_t job = tid; job < 2 * naq; job += nthr) {
              if (job < naq) {
                const int32_t a0 = job;
                const int32_t a = a0 + 1;
                real acc1 = s_xnl[(ik1 - 1) * naq + a0];
                const int32_t c0_out = find_start_asc_ia3_fast<kMutants>(da_sm, rcls, rcc, a, naq, eff_mutant);
                for (int32_t j = 0; j < rcc; ++j) {
                  int32_t c = c0_out + j;
                  if (c >= rcc) c -= rcc;
                  const int32_t s =
                      da_sm ? static_cast<int32_t>(da_sm[c]) : static_cast<int32_t>(__ldg(&rcls[c].s_delta_a));
                  if (ring_detail::class_active_for_ia1(s, a, naq)) {
                    acc1 = ring_detail::apply_outgoing_plus<kMutants>(
                        acc1, s_ring_cur[c * naq + a0], qk3, q_delta, qdk3);
                  }
                }
                s_xnl[(ik1 - 1) * naq + a0] = acc1;
              } else {
                const int32_t a0 = job - naq;
                const int32_t a = a0 + 1;
                real acc3 = s_xnl[(ik3 - 1) * naq + a0];
                const int32_t c0_in = find_start_asc_ia1_fast<kMutants>(da_sm, rcls, rcc, a, naq, eff_mutant);
                for (int32_t j = 0; j < rcc; ++j) {
                  int32_t c = c0_in - j;
                  if (c < 0) c += rcc;
                  const int32_t s =
                      da_sm ? static_cast<int32_t>(da_sm[c]) : static_cast<int32_t>(__ldg(&rcls[c].s_delta_a));
                  const int32_t ia1 = ring_detail::wrap1_fast(a - s, naq);
                  if (ring_detail::class_active_for_ia1(s, ia1, naq)) {
                    acc3 = ring_detail::apply_incoming_minus<kMutants>(
                        acc3, s_ring_cur[c * naq + (ia1 - 1)], qk1, q_delta, qdk1, eff_mutant);
                  }
                }
                s_xnl[(ik3 - 1) * naq + a0] = acc3;
              }
            }
          }
        }
        __syncthreads();
      }

      // Step C: Drain held diagonal incoming -t13 (ia1 > a) + apply Jacobian to completed row ik1!
      {
        const uint32_t rbeg =
            __ldg(plan.row_ring_offset + __ldg(args.work_table_idx + load_work_id_fresh()) * (nkq + 1) + (ik1 - 1));
        const int32_t eff_mutant = ring_detail::resolve_mutant<kMutants>(plan.cfg, args.mutant);
        const bool early_held = kMutants && (eff_mutant == kXnlCrownMutEarlyHeldDiag);
        real* const s_xnl = reinterpret_cast<real*>(smem_raw + smem_off_xnl());
        const real* const s_ptq = reinterpret_cast<const real*>(smem_raw + smem_off_ptq());
        const real q_delta = plan.base_spec.q_delta;
        const real qk1 = s_ptq[ik1 - 1];
        const real qdk1 = s_ptq[nkq + (ik1 - 1)];
        const real jac = div_f(qk1, s_ptq[3 * nkq + (ik1 - 1)]);
        const bool diag_live =
            (rbeg < rend) && (static_cast<int32_t>(__ldg(&plan.rings[rbeg].ik3)) == ik1) &&
            !(((__ldg(&plan.rings[rbeg].flags) & 1u) != 0u) && args.elide_dead_tail && (plan.cfg.iq_tail == 1));
        if (diag_live && !early_held) {
          const uint32_t diag_cls_off = __ldg(&plan.rings[rbeg].class_offset);
          const int32_t diag_cc = static_cast<int32_t>(__ldg(&plan.rings[rbeg].class_count));
          const XnlClassDesc* const dcls = plan.classes + diag_cls_off;
          const real* const s_ring_diag = reinterpret_cast<const real*>(smem_raw + smem_off_rdiag());
          int16_t* const da_sm =
              (diag_cc <= kMaxSmemDa) ? reinterpret_cast<int16_t*>(smem_raw + smem_off_scal() + 8) : nullptr;
          if (da_sm != nullptr && rend > rbeg + 1u) {
            if (tid < diag_cc) da_sm[tid] = __ldg(&dcls[tid].s_delta_a);
            __syncthreads();
          }
#pragma unroll 1
          for (int32_t a0 = tid; a0 < naq; a0 += nthr) {
            const int32_t a = a0 + 1;
            real acc = s_xnl[(ik1 - 1) * naq + a0];
            const int32_t c0_in = find_start_asc_ia1_fast<kMutants>(da_sm, dcls, diag_cc, a, naq, eff_mutant);
            for (int32_t j = 0; j < diag_cc; ++j) {
              int32_t c = c0_in - j;
              if (c < 0) c += diag_cc;
              const int32_t s =
                  da_sm ? static_cast<int32_t>(da_sm[c]) : static_cast<int32_t>(__ldg(&dcls[c].s_delta_a));
              const int32_t ia1 = ring_detail::wrap1_fast(a - s, naq);
              if (ia1 > a && ring_detail::class_active_for_ia1(s, ia1, naq)) {
                acc = ring_detail::apply_incoming_minus<kMutants>(
                    acc, s_ring_diag[c * naq + (ia1 - 1)], qk1, q_delta, qdk1, eff_mutant);
              }
            }
            s_xnl[(ik1 - 1) * naq + a0] = mul_f(acc, jac);
          }
        } else {
#pragma unroll 1
          for (int32_t a0 = tid; a0 < naq; a0 += nthr) {
            s_xnl[(ik1 - 1) * naq + a0] = mul_f(s_xnl[(ik1 - 1) * naq + a0], jac);
          }
        }
        __syncthreads();
      }
    }
  }

  // -------------------------------------------------------------------------------------------------------
  // Phase 2: Q_ADDTAIL + coalesced MEMNL4 store.
  // -------------------------------------------------------------------------------------------------------
  {
    real* const s_xnl = reinterpret_cast<real*>(smem_raw + smem_off_xnl());
    const real* const s_ptq = reinterpret_cast<const real*>(smem_raw + smem_off_ptq());
    const real* const s_scal = reinterpret_cast<const real*>(smem_raw + smem_off_scal());
    const int32_t eff_mutant = ring_detail::resolve_mutant<kMutants>(plan.cfg, args.mutant);
    if (plan.cfg.iq_tail == 1 && !(kMutants && eff_mutant == kXnlMutWrtSkipAddTail)) {
      const real* const s_qsig = s_ptq + 4 * nkq;
      real* const s_ring_diag = reinterpret_cast<real*>(smem_raw + smem_off_rdiag());
      real* const s_ring_cur = reinterpret_cast<real*>(smem_raw + smem_off_rcur());
      const real sig_tail = mul_f(plan.cfg.ff_tail, s_qsig[nkq - 1]);
      int32_t isig_tail0 = 0;
      for (int32_t ik = 0; ik < nkq; ++ik) {
        if (s_qsig[ik] < sig_tail) isig_tail0 = ik;
      }
      real x_tail = sub_f(add_f(real(11.0f), mul_f(real(3.0f), plan.cfg.qf_tail)), real(1.0f));
      if constexpr (kMutants) {
        if (eff_mutant == kXnlMutWrtBiasTailExp) x_tail = add_f(x_tail, real(0.5f));
      }
      const int32_t n_tail = nkq - isig_tail0;
      const real sig_ref = s_qsig[isig_tail0];
      for (int32_t k = tid; k < n_tail; k += nthr) {
        s_ring_cur[k] = math::strict::powf(div_f(s_qsig[isig_tail0 + k], sig_ref), x_tail);
      }
      for (int32_t a0 = tid; a0 < naq; a0 += nthr) {
        s_ring_diag[a0] = s_xnl[isig_tail0 * naq + a0];
      }
      __syncthreads();
      const int32_t tail_bins = n_tail * naq;
      for (int32_t tb = tid; tb < tail_bins; tb += nthr) {
        int32_t a0 = 0;
        const int32_t k = divmod_q256(tb, naq, &a0);
        s_xnl[(isig_tail0 + k) * naq + a0] = mul_f(s_ring_diag[a0], s_ring_cur[k]);
      }
      __syncthreads();
    }

    const int32_t w2 = load_work_id_fresh();
    const int32_t pt = __ldg(args.work_pt_idx + w2);
    const int32_t cs = __ldg(args.work_case_idx + w2);
    real* const mem_pt = args.memnl4 + static_cast<int64_t>(cs) * args.memnl4_case_stride +
                         static_cast<int64_t>(pt) * static_cast<int64_t>(nbins);
    for (int32_t bi = tid; bi < nbins; bi += nthr) {
      mem_pt[bi] = s_xnl[bi];
    }
    if (tid == 0 && args.work_events) {
      uint32_t ev = kXnlCrown2RingRan;
      if (s_scal[1] != real(0.0f)) ev |= kXnlCrownDeadTailElided;
      args.work_events[w2] = ev;
    }
  }
}

// =========================================================================================================
// 2. Dedicated Ultra-Lean Q_DSCALE Kernel (ONLY launched for IQUAD = 52 when cfg.iq_dscale == 1!)
// =========================================================================================================
template <bool kMutants>
__global__ __launch_bounds__(256, 4) void k_xnl_apply_dscale(XnlRingPlanView plan, XnlHoistLaunchArgs args,
                                                             const real* __restrict__ sigma_opt,
                                                             const real* __restrict__ angle_opt,
                                                             const uint8_t* __restrict__ d_work_eligible) {
  using namespace math::detail;
  const int32_t w = static_cast<int32_t>(blockIdx.x);
  if (w >= args.n_work) return;
  if (d_work_eligible != nullptr && __ldg(d_work_eligible + w) == 0u) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t nthr = static_cast<int32_t>(blockDim.x);
  const int32_t nkq = plan.nkq;
  const int32_t naq = plan.naq;
  const int32_t nbins = nkq * naq;

  const int32_t pt = __ldg(args.work_pt_idx + w);
  const int32_t cs = __ldg(args.work_case_idx + w);
  const int32_t tab_idx = __ldg(args.work_table_idx + w);
  const int32_t dg = args.case_depth_group ? __ldg(args.case_depth_group + cs) : 0;
  const real raw_dep = __ldg(args.depth + static_cast<int64_t>(dg) * args.depth_case_stride + static_cast<int64_t>(pt));
  const real eff_depth = (plan.cfg.iquad == 1 || plan.cfg.iquad == 2) ? plan.cfg.q_maxdepth : raw_dep;
  if (eff_depth < plan.cfg.q_mindepth || tab_idx < 0 || tab_idx >= plan.n_tables) return;

  extern __shared__ uint8_t smem_raw[];
  real* const s_dsig = reinterpret_cast<real*>(smem_raw);
  real* const s_inv_sqkk = s_dsig + nkq;
  real* const s_dfac = s_inv_sqkk + nkq;

  const real* sigma_in = nullptr;
  real angle_delta = real(0.0f);
  ring_detail::resolve_sigma_and_delta(plan, sigma_opt, angle_opt, &sigma_in, &angle_delta);

  if (tid == 0) xnl_z_steps(sigma_in, s_dsig, nkq);
  for (int32_t ik = tid; ik < nkq; ik += nthr) {
    s_inv_sqkk[ik] = div_f(real(1.0f), sqrt_f(xnl_z_wnumb(__ldg(sigma_in + ik), raw_dep, plan.cfg.q_grav)));
  }
  __syncthreads();

  if (tid == 0) {
    const real emax_scale = args.work_emax_scale ? __ldg(args.work_emax_scale + w) : real(1.0f);
    const real* const ac2_pt = args.ac2 + static_cast<int64_t>(cs) * args.ac2_case_stride +
                               static_cast<int64_t>(pt) * static_cast<int64_t>(nbins);
    real sum0 = real(0.0f);
    real sumk = real(0.0f);
    for (int32_t isig = 0; isig < nkq; ++isig) {
      const real inv_sqkk = s_inv_sqkk[isig];
      const real dsig = s_dsig[isig];
      const int32_t row = isig * naq;
      for (int32_t iang = 0; iang < naq; ++iang) {
        const real a_val = read_ac2_scaled_ldg(ac2_pt, row + iang, emax_scale);
        const real dnn = mul_f(mul_f(a_val, dsig), angle_delta);
        sum0 = add_f(sum0, dnn);
        sumk = add_f(sumk, mul_f(inv_sqkk, dnn));
      }
    }
    real q_dfac = real(1.0f);
    if (sum0 > real(0.0f)) {
      const real r = div_f(sum0, sumk);
      const real kms = mul_f(r, r);
      const real kd = eval_detail::max_f(real(0.5f), mul_f(mul_f(real(0.75f), kms), raw_dep));
      real c55 = real(5.5f);
      const int32_t eff_mutant = ring_detail::resolve_mutant<kMutants>(plan.cfg, args.mutant);
      if constexpr (kMutants) {
        if (eff_mutant == kXnlMutWrtBiasDscale) c55 = real(5.0f);
      }
      const real c56 = div_f(real(5.0f), real(6.0f));
      const real c54 = div_f(real(-5.0f), real(4.0f));
      q_dfac = add_f(real(1.0f),
                     mul_f(mul_f(div_f(c55, kd), sub_f(real(1.0f), mul_f(c56, kd))),
                           math::strict::expf(mul_f(c54, kd))));
    }
    s_dfac[0] = q_dfac;
  }
  __syncthreads();

  const real q_dfac = s_dfac[0];
  real* const mem_pt = args.memnl4 + static_cast<int64_t>(cs) * args.memnl4_case_stride +
                       static_cast<int64_t>(pt) * static_cast<int64_t>(nbins);
  for (int32_t bi = tid; bi < nbins; bi += nthr) {
    mem_pt[bi] = mul_f(mem_pt[bi], q_dfac);
  }
}

// =========================================================================================================
// 3. Zero-Global-Scratch Pull-P CUDA Fallback Kernel (for giant MDC where 2-Ring SMEM > DeviceCaps opt-in!)
//    Uses ONLY 5*nkq floats + 64 B SMEM (< 5 KiB even at nkq=255), <= 64 regs, 0 spills sm_61 & sm_120!
// =========================================================================================================
// Zero-register SMEM accessors for Pull-P fallback (uses extern __shared__ symbol directly -> 0 ptr regs!).
// s_scal[0]=qn_max, s_scal[1]=dead_tail_elided(u32), s_scal[0..7]=warp_max scratch, s_scal[15]=emax_scale (disjoint!).
__device__ inline real pullp_nspec_at(const real* __restrict__ ac2_pt, int32_t nkq, int32_t naq,
                                      int32_t ik0, int32_t ia0) {
  extern __shared__ uint8_t smem_raw[];
  const real* const s_ptq = reinterpret_cast<const real*>(smem_raw);
  const real* const s_scal = reinterpret_cast<const real*>(smem_raw + align16_i(5 * nkq * static_cast<int32_t>(sizeof(real))));
  const real a_val = read_ac2_scaled_ldg(ac2_pt, ik0 * naq + ia0, s_scal[15]);
  return math::detail::mul_f(math::detail::div_f(a_val, s_ptq[ik0]), s_ptq[3 * nkq + ik0]);
}

template <bool kMutants>
__device__ inline real eval_pair_t13_pullp_dev(const XnlRingPlanView& plan, uint32_t cd_idx,
                                               const real* __restrict__ ac2_pt, int32_t ia1_1based,
                                               int32_t eff_mutant) {
  using namespace math::detail;
  extern __shared__ uint8_t smem_raw[];
  const int32_t nkq = plan.nkq;
  const int32_t naq = plan.naq;
  const real* const s_ptq = reinterpret_cast<const real*>(smem_raw);
  const real* const s_scal = reinterpret_cast<const real*>(smem_raw + align16_i(5 * nkq * static_cast<int32_t>(sizeof(real))));

  const XnlClassDesc* const cd_ptr = plan.classes + cd_idx;
  const int32_t s_da = static_cast<int32_t>(__ldg(&cd_ptr->s_delta_a));
  if (!ring_detail::class_active_for_ia1(s_da, ia1_1based, naq)) return real(0.0f);
  const uint32_t nloc = static_cast<uint32_t>(__ldg(&cd_ptr->nloc));
  if (nloc == 0u) return real(0.0f);

  const int32_t ik1 = static_cast<int32_t>(__ldg(&cd_ptr->ik1));
  const int32_t ik3 = static_cast<int32_t>(__ldg(&cd_ptr->ik3));
  const int32_t ia1_0 = ia1_1based - 1;
  const int32_t ia3_0 = ring_detail::wrap0_fast(ia1_0 + s_da, naq);
  const real qn1 = pullp_nspec_at(ac2_pt, nkq, naq, ik1 - 1, ia1_0);
  const real qn3 = pullp_nspec_at(ac2_pt, nkq, naq, ik3 - 1, ia3_0);

  const int32_t iq_filt = (kMutants && eff_mutant == kXnlMutWrtDisableFilt) ? 0 : plan.cfg.iq_filt;
  if (iq_filt != 0) {
    const real a_dif = sub_f(
        real(180.0f),
        eval_detail::abs_f(sub_f(real(180.0f),
                                 eval_detail::abs_f(sub_f(__ldg(plan.base_spec.q_ad + ia1_0),
                                                          __ldg(plan.base_spec.q_ad + ia3_0))))));
    if (a_dif > plan.cfg.qf_dmax) return real(0.0f);
    const real k_rat = eval_detail::max_f(div_f(s_ptq[ik1 - 1], s_ptq[ik3 - 1]),
                                          div_f(s_ptq[ik3 - 1], s_ptq[ik1 - 1]));
    if (k_rat > plan.cfg.qf_krat) return real(0.0f);
    const real qn_min = mul_f(mul_f(plan.cfg.qf_frac, s_scal[0]), s_ptq[2 * nkq + (ik3 - 1)]);
    if (qn1 < qn_min && qn3 < qn_min) return real(0.0f);
  }

  const real qn13p = mul_f(qn1, qn3);
  const real qn13d = sub_f(qn3, qn1);
  const uint8_t itrans = __ldg(&cd_ptr->itrans);
  const bool mirrored = (itrans == 2u || itrans == 6u);
  const bool swap_ik = (itrans == 6u);
  const int32_t ibeta = mirrored ? static_cast<int32_t>(__ldg(plan.ibeta_tab + ia1_0)) : ia1_0;
  const int32_t mirror_base = ibeta + (plan.cfg.iq_interp - 1);
  const XnlRec48* rec = plan.records + __ldg(&cd_ptr->rec_offset);

  real t13 = real(0.0f);
  for (uint32_t cnt = nloc; cnt > 0u; --cnt, ++rec) {
    real qn2;
    {
      const int32_t jk2 = static_cast<int32_t>(swap_ik ? __ldg(&rec->ik4) : __ldg(&rec->ik2));
      const int32_t ria2 = static_cast<int32_t>(__ldg(&rec->ia2));
      const int32_t ja2_0 = mirrored ? ring_detail::wrap0_fast(mirror_base - ria2, naq)
                                     : ring_detail::wrap0_fast(ria2 - 1 + ibeta, naq);
      real s2;
      if (plan.cfg.iq_interp == 2) {
        s2 = pullp_nspec_at(ac2_pt, nkq, naq, jk2 - 1, ja2_0);
      } else {
        const int32_t jk2p = (jk2 < nkq) ? (jk2 + 1) : nkq;
        const int32_t ja2p_0 = (ja2_0 + 1 == naq) ? 0 : (ja2_0 + 1);
        s2 = mul_f(__ldg(mirrored ? &rec->w3k2 : &rec->w1k2), pullp_nspec_at(ac2_pt, nkq, naq, jk2 - 1, ja2_0));
        s2 = add_f(s2, mul_f(__ldg(mirrored ? &rec->w4k2 : &rec->w2k2), pullp_nspec_at(ac2_pt, nkq, naq, jk2p - 1, ja2_0)));
        s2 = add_f(s2, mul_f(__ldg(mirrored ? &rec->w1k2 : &rec->w3k2), pullp_nspec_at(ac2_pt, nkq, naq, jk2 - 1, ja2p_0)));
        s2 = add_f(s2, mul_f(__ldg(mirrored ? &rec->w2k2 : &rec->w4k2), pullp_nspec_at(ac2_pt, nkq, naq, jk2p - 1, ja2p_0)));
      }
      qn2 = mul_f(s2, __ldg(&rec->t2));
    }

    real qn4;
    {
      const int32_t jk4 = static_cast<int32_t>(swap_ik ? __ldg(&rec->ik2) : __ldg(&rec->ik4));
      const int32_t ria4 = static_cast<int32_t>(__ldg(&rec->ia4));
      const int32_t ja4_0 = mirrored ? ring_detail::wrap0_fast(mirror_base - ria4, naq)
                                     : ring_detail::wrap0_fast(ria4 - 1 + ibeta, naq);
      real s4;
      if (plan.cfg.iq_interp == 2) {
        s4 = pullp_nspec_at(ac2_pt, nkq, naq, jk4 - 1, ja4_0);
      } else {
        const int32_t jk4p = (jk4 < nkq) ? (jk4 + 1) : nkq;
        const int32_t ja4p_0 = (ja4_0 + 1 == naq) ? 0 : (ja4_0 + 1);
        s4 = mul_f(__ldg(mirrored ? &rec->w3k4 : &rec->w1k4), pullp_nspec_at(ac2_pt, nkq, naq, jk4 - 1, ja4_0));
        s4 = add_f(s4, mul_f(__ldg(mirrored ? &rec->w4k4 : &rec->w2k4), pullp_nspec_at(ac2_pt, nkq, naq, jk4p - 1, ja4_0)));
        s4 = add_f(s4, mul_f(__ldg(mirrored ? &rec->w1k4 : &rec->w3k4), pullp_nspec_at(ac2_pt, nkq, naq, jk4 - 1, ja4p_0)));
        s4 = add_f(s4, mul_f(__ldg(mirrored ? &rec->w2k4 : &rec->w4k4), pullp_nspec_at(ac2_pt, nkq, naq, jk4p - 1, ja4p_0)));
      }
      qn4 = mul_f(s4, __ldg(&rec->t4));
    }

    const real nprod = add_f(mul_f(qn13p, sub_f(qn4, qn2)), mul_f(mul_f(qn2, qn4), qn13d));
    t13 = add_f(t13, mul_f(__ldg(&rec->zz), nprod));
  }

  const bool apply_sym2 = (plan.cfg.iq_sym == 1) && !(kMutants && eff_mutant == kXnlMutWrtDropSym2);
  if (apply_sym2) t13 = mul_f(real(2.0f), t13);
  return t13;
}

// Unified single-site Pull-P class-loop reducer (runtime mode -> ONE inlined eval site -> <= 64 regs, 0 spills!).
// mode: 0 = incoming all, 1 = incoming ia1 < ia, 2 = incoming ia1 > ia, 3 = outgoing all
template <bool kMutants>
__device__ inline real pullp_reduce_ring_rt(const XnlRingPlanView& plan, uint32_t cls_off, int32_t cc,
                                            const real* __restrict__ ac2_pt, int32_t ia, int32_t k_weight_1based,
                                            int32_t eff_mutant, int32_t mode, real acc) {
  extern __shared__ uint8_t smem_raw[];
  const int32_t naq = plan.naq;
  const int32_t c0 = (mode == 3)
                         ? find_start_asc_ia3_fast<kMutants>(nullptr, plan.classes + cls_off, cc, ia, naq, eff_mutant)
                         : find_start_asc_ia1_fast<kMutants>(nullptr, plan.classes + cls_off, cc, ia, naq, eff_mutant);
#pragma unroll 1
  for (int32_t j = 0; j < cc; ++j) {
    int32_t c = (mode == 3) ? (c0 + j) : (c0 - j);
    if (c < 0) c += cc;
    if (c >= cc) c -= cc;
    int32_t ia1_use = ia;
    if (mode != 3) {
      const int32_t s = static_cast<int32_t>(__ldg(&plan.classes[cls_off + static_cast<uint32_t>(c)].s_delta_a));
      ia1_use = ring_detail::wrap1_fast(ia - s, naq);
      if (mode == 1 && !(ia1_use < ia)) continue;
      if (mode == 2 && !(ia1_use > ia)) continue;
    }
    const real t13 =
        eval_pair_t13_pullp_dev<kMutants>(plan, cls_off + static_cast<uint32_t>(c), ac2_pt, ia1_use, eff_mutant);
    const real* const s_ptq = reinterpret_cast<const real*>(smem_raw);
    const real qk = s_ptq[k_weight_1based - 1];
    const real qdk = s_ptq[plan.nkq + (k_weight_1based - 1)];
    const real q_delta = plan.base_spec.q_delta;
    if (mode == 3) {
      acc = ring_detail::apply_outgoing_plus<kMutants>(acc, t13, qk, q_delta, qdk);
    } else {
      acc = ring_detail::apply_incoming_minus<kMutants>(acc, t13, qk, q_delta, qdk, eff_mutant);
    }
  }
  return acc;
}

template <bool kMutants>
__global__ __launch_bounds__(256, 4) void k_xnl_pullp_fallback(XnlRingPlanView plan, XnlHoistLaunchArgs args,
                                                               const real* __restrict__ sigma_opt,
                                                               const real* __restrict__ angle_opt,
                                                               const uint8_t* __restrict__ d_work_eligible) {
  using namespace math::detail;
  const int32_t w = static_cast<int32_t>(blockIdx.x);
  if (w >= args.n_work) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t nthr = static_cast<int32_t>(blockDim.x);
  if (d_work_eligible != nullptr && __ldg(d_work_eligible + w) == 0u) {
    if (tid == 0 && args.work_events) args.work_events[w] = kXnlCrownNone;
    return;
  }

  {
    const int32_t nbins_e = plan.nkq * plan.naq;
    const int32_t pt = __ldg(args.work_pt_idx + w);
    const int32_t cs = __ldg(args.work_case_idx + w);
    const int32_t tab_idx = __ldg(args.work_table_idx + w);
    const int32_t dg = args.case_depth_group ? __ldg(args.case_depth_group + cs) : 0;
    const real raw_dep = __ldg(args.depth + static_cast<int64_t>(dg) * args.depth_case_stride + static_cast<int64_t>(pt));
    const real eff_depth = (plan.cfg.iquad == 1 || plan.cfg.iquad == 2) ? plan.cfg.q_maxdepth : raw_dep;
    if (eff_depth < plan.cfg.q_mindepth || tab_idx < 0 || tab_idx >= plan.n_tables) {
      real* const mem_pt = args.memnl4 + static_cast<int64_t>(cs) * args.memnl4_case_stride +
                           static_cast<int64_t>(pt) * static_cast<int64_t>(nbins_e);
      for (int32_t bi = tid; bi < nbins_e; bi += nthr) mem_pt[bi] = real(0.0f);
      if (tid == 0 && args.work_events) {
        const uint32_t ev = (eff_depth < plan.cfg.q_mindepth) ? kXnlCrownPullPFallback : kXnlCrownNonFiniteGuard;
        args.work_events[w] = ev;
      }
      return;
    }
  }

  extern __shared__ uint8_t smem_raw[];
  real* const s_ptq = reinterpret_cast<real*>(smem_raw);
  real* const s_scal = reinterpret_cast<real*>(smem_raw + align16_i(5 * plan.nkq * static_cast<int32_t>(sizeof(real))));

  // Setup s_ptq (q_k, q_dk, q_kpow, cg, q_sig) + exact qn_max.
  {
    const int32_t nkq = plan.nkq;
    const int32_t naq = plan.naq;
    const int32_t nbins = nkq * naq;
    const int32_t pt = __ldg(args.work_pt_idx + w);
    const int32_t cs = __ldg(args.work_case_idx + w);
    const int32_t dg = args.case_depth_group ? __ldg(args.case_depth_group + cs) : 0;
    const real raw_dep = __ldg(args.depth + static_cast<int64_t>(dg) * args.depth_case_stride + static_cast<int64_t>(pt));
    const real eff_depth = (plan.cfg.iquad == 1 || plan.cfg.iquad == 2) ? plan.cfg.q_maxdepth : raw_dep;
    const real* sigma_in = nullptr;
    real angle_delta_unused = real(0.0f);
    ring_detail::resolve_sigma_and_delta(plan, sigma_opt, angle_opt, &sigma_in, &angle_delta_unused);

    for (int32_t ik = tid; ik < nkq; ik += nthr) {
      const real qsig_v = __ldg(plan.base_spec.q_sig + ik);
      s_ptq[4 * nkq + ik] = qsig_v;
      s_ptq[3 * nkq + ik] = xnl_z_cmpcg(__ldg(sigma_in + ik), eff_depth, plan.cfg.q_grav);
      if (plan.cfg.iq_disp == 1) {
        s_ptq[0 * nkq + ik] = __ldg(plan.base_spec.q_k + ik);
        s_ptq[1 * nkq + ik] = __ldg(plan.base_spec.q_dk + ik);
        s_ptq[2 * nkq + ik] = __ldg(plan.base_spec.q_kpow + ik);
      } else {
        s_ptq[0 * nkq + ik] = xnl_z_wnumb(qsig_v, eff_depth, plan.cfg.q_grav);
      }
    }
    __syncthreads();
    if (plan.cfg.iq_disp != 1) {
      const real qk0 = s_ptq[0];
      for (int32_t ik = tid; ik < nkq; ik += nthr) {
        s_ptq[2 * nkq + ik] = math::strict::powf(div_f(qk0, s_ptq[ik]), real(7.5f));
      }
      if (tid == 0) xnl_z_steps(s_ptq, s_ptq + nkq, nkq);
      __syncthreads();
    }

    const real emax_scale = args.work_emax_scale ? __ldg(args.work_emax_scale + w) : real(1.0f);
    if (tid == 0) s_scal[15] = emax_scale;
    __syncthreads();
    const real* const ac2_pt = args.ac2 + static_cast<int64_t>(cs) * args.ac2_case_stride +
                               static_cast<int64_t>(pt) * static_cast<int64_t>(nbins);
    real local_max = real(-1.0e38f);
    bool have_val = false;
    for (int32_t bi = tid; bi < nbins; bi += nthr) {
      int32_t ia0 = 0;
      const int32_t ik = divmod_q256(bi, naq, &ia0);
      const real nv = pullp_nspec_at(ac2_pt, nkq, naq, ik, ia0);
      if (!have_val || nv > local_max) {
        local_max = nv;
        have_val = true;
      }
    }
    const uint32_t wsize_u = static_cast<uint32_t>(warpSize);
    const uint32_t wmask = wsize_u - 1u;
    const uint32_t wshift = static_cast<uint32_t>(__ffs(warpSize) - 1);
    const int32_t warp_id = static_cast<int32_t>(threadIdx.x >> wshift);
    const int32_t lane = static_cast<int32_t>(threadIdx.x & wmask);
    const int32_t n_warps = static_cast<int32_t>((blockDim.x + wmask) >> wshift);
    const unsigned mask = __activemask();
    for (int32_t offset = static_cast<int32_t>(wsize_u >> 1); offset > 0; offset >>= 1) {
      const real other = __shfl_down_sync(mask, local_max, offset);
      if (other > local_max) local_max = other;
    }
    if (lane == 0) s_scal[warp_id] = local_max;
    __syncthreads();
    if (tid == 0) {
      real gmax = s_scal[0];
      for (int32_t iw = 1; iw < n_warps; ++iw) {
        if (s_scal[iw] > gmax) gmax = s_scal[iw];
      }
      s_scal[0] = gmax;
      reinterpret_cast<uint32_t*>(s_scal)[1] = 0u;
    }
    __syncthreads();
  }

  // Pull-P per-bin evaluation directly into mem_pt.
  {
    const int32_t nkq = plan.nkq;
    const int32_t naq = plan.naq;
    const int32_t nbins = nkq * naq;
    const int32_t pt0 = __ldg(args.work_pt_idx + w);
    const int32_t cs0 = __ldg(args.work_case_idx + w);
    const real* const ac2_pt = args.ac2 + static_cast<int64_t>(cs0) * args.ac2_case_stride +
                               static_cast<int64_t>(pt0) * static_cast<int64_t>(nbins);
    const bool elide_dead_tail = args.elide_dead_tail && (plan.cfg.iq_tail == 1);
    bool thread_elided = false;

    #pragma unroll 1
    for (int32_t bi = tid; bi < nbins; bi += nthr) {
      int32_t ia0 = 0;
      const int32_t ik = divmod_q256(bi, naq, &ia0) + 1;
      const int32_t ia = ia0 + 1;
      const int32_t tab_idx = __ldg(args.work_table_idx + w);
      const int32_t eff_mutant = ring_detail::resolve_mutant<kMutants>(plan.cfg, args.mutant);
      const bool early_held = kMutants && (eff_mutant == kXnlCrownMutEarlyHeldDiag);
      real acc = real(0.0f);

      const int32_t row_idx = tab_idx * (nkq + 1) + (ik - 1);
      const uint32_t rbeg = __ldg(plan.row_ring_offset + row_idx);
      const uint32_t rend = __ldg(plan.row_ring_offset + row_idx + 1);
      const bool has_diag = (rbeg < rend && static_cast<int32_t>(__ldg(&plan.rings[rbeg].ik3)) == ik);
      const bool diag_elided = has_diag && elide_dead_tail && ((__ldg(&plan.rings[rbeg].flags) & 1u) != 0u);
      const bool diag_live = has_diag && !diag_elided;
      if (diag_elided) thread_elided = true;
      const uint32_t off_beg = has_diag ? (rbeg + 1u) : rbeg;

      // Single call site to pullp_reduce_ring_rt in exact serial SWAN phase order (0 spills on sm_61 & sm_120!).
      int32_t stage = 0;
      int32_t ik1_cur = 1;
      uint32_t r_cur = off_beg;
      #pragma unroll 1
      while (stage < 6) {
        uint32_t cls_off = 0u;
        int32_t cc = 0;
        int32_t kw = ik;
        int32_t mode = 0;
        bool do_eval = false;

        if (stage == 0) {
          if (ik1_cur < ik) {
            const XnlRingDesc* rd = ring_detail::find_ring(plan, tab_idx, ik1_cur, ik);
            kw = ik1_cur;
            ++ik1_cur;
            if (rd) {
              if (elide_dead_tail && (rd->flags & 1u) != 0u) {
                thread_elided = true;
              } else {
                cls_off = rd->class_offset;
                cc = static_cast<int32_t>(rd->class_count);
                mode = 0;
                do_eval = true;
              }
            }
          } else {
            stage = 1;
          }
        } else if (stage <= 3) {
          const int32_t s_now = stage;
          ++stage;
          if (diag_live && (s_now == 1 || s_now == 2 || (s_now == 3 && early_held))) {
            cls_off = __ldg(&plan.rings[rbeg].class_offset);
            cc = static_cast<int32_t>(__ldg(&plan.rings[rbeg].class_count));
            kw = ik;
            mode = (s_now == 1) ? 1 : ((s_now == 2) ? 3 : 2);
            do_eval = true;
          }
        } else if (stage == 4) {
          if (r_cur < rend) {
            const uint32_t r = r_cur++;
            if (elide_dead_tail && (__ldg(&plan.rings[r].flags) & 1u) != 0u) {
              thread_elided = true;
            } else {
              cls_off = __ldg(&plan.rings[r].class_offset);
              cc = static_cast<int32_t>(__ldg(&plan.rings[r].class_count));
              kw = static_cast<int32_t>(__ldg(&plan.rings[r].ik3));
              mode = 3;
              do_eval = true;
            }
          } else {
            stage = 5;
          }
        } else {
          stage = 6;
          if (diag_live && !early_held) {
            cls_off = __ldg(&plan.rings[rbeg].class_offset);
            cc = static_cast<int32_t>(__ldg(&plan.rings[rbeg].class_count));
            kw = ik;
            mode = 2;
            do_eval = true;
          }
        }

        if (do_eval) {
          acc = pullp_reduce_ring_rt<kMutants>(plan, cls_off, cc, ac2_pt, ia, kw, eff_mutant, mode, acc);
        }
      }

      const int32_t pt = __ldg(args.work_pt_idx + w);
      const int32_t cs = __ldg(args.work_case_idx + w);
      real* const mem_pt = args.memnl4 + static_cast<int64_t>(cs) * args.memnl4_case_stride +
                           static_cast<int64_t>(pt) * static_cast<int64_t>(nbins);
      mem_pt[bi] = mul_f(acc, div_f(s_ptq[ik - 1], s_ptq[3 * nkq + (ik - 1)]));
    }
    if (thread_elided) atomicOr(reinterpret_cast<uint32_t*>(s_scal) + 1, 1u);
    __syncthreads();
  }

  // Q_ADDTAIL in-place on mem_pt (thread 0 avoids any race on row isig_tail0).
  {
    const int32_t nkq = plan.nkq;
    const int32_t naq = plan.naq;
    const int32_t nbins = nkq * naq;
    const int32_t eff_mutant = ring_detail::resolve_mutant<kMutants>(plan.cfg, args.mutant);
    if (plan.cfg.iq_tail == 1 && !(kMutants && eff_mutant == kXnlMutWrtSkipAddTail)) {
      if (tid == 0) {
        const int32_t pt = __ldg(args.work_pt_idx + w);
        const int32_t cs = __ldg(args.work_case_idx + w);
        real* const mem_pt = args.memnl4 + static_cast<int64_t>(cs) * args.memnl4_case_stride +
                             static_cast<int64_t>(pt) * static_cast<int64_t>(nbins);
        ring_detail::apply_q_addtail_swan<kMutants>(mem_pt, s_ptq + 4 * nkq, nkq, naq, plan.cfg.ff_tail,
                                                    plan.cfg.qf_tail, eff_mutant);
      }
      __syncthreads();
    }
    if (tid == 0 && args.work_events) {
      uint32_t ev = kXnlCrownPullPFallback;
      if (reinterpret_cast<const uint32_t*>(s_scal)[1] != 0u) ev |= kXnlCrownDeadTailElided;
      args.work_events[w] = ev;
    }
  }
}

template <bool kMutants>
__global__ void k_xnl_or_work_events(const uint32_t* __restrict__ work_events, int32_t n_work,
                                     uint32_t* __restrict__ d_crown_events_or) {
  const int32_t i = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
  if (i >= n_work) return;
  const uint32_t ev = __ldg(work_events + i);
  if (ev != 0u) atomicOr(d_crown_events_or, ev);
}

}  // namespace cuda_2ring_detail

// Query DeviceCaps for the active (or specified) CUDA device — zero hardcoded card constants.
inline bool xnl_query_device_caps(int32_t device_ordinal, DeviceCaps* caps_out) {
  if (!caps_out) return false;
  int dev = device_ordinal;
  if (dev < 0) {
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
  }
  cudaDeviceProp prop{};
  if (cudaGetDeviceProperties(&prop, dev) != cudaSuccess) return false;
  int optin_smem = 0;
  if (cudaDeviceGetAttribute(&optin_smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess) {
    optin_smem = static_cast<int>(prop.sharedMemPerBlock);
  }
  DeviceCaps c{};
  c.device_ordinal = dev;
  c.name = prop.name;
  c.cc_major = prop.major;
  c.cc_minor = prop.minor;
  int drv_ver = 0, rt_ver = 0;
  if (cudaDriverGetVersion(&drv_ver) == cudaSuccess) c.driver_version = drv_ver;
  if (cudaRuntimeGetVersion(&rt_ver) == cudaSuccess) c.runtime_version = rt_ver;
  c.sm_count = prop.multiProcessorCount;
  c.warp_size = prop.warpSize;
  c.max_threads_per_block = prop.maxThreadsPerBlock;
  c.max_threads_per_sm = prop.maxThreadsPerMultiProcessor;
  c.max_grid_x = prop.maxGridSize[0];
  c.shared_mem_per_block = prop.sharedMemPerBlock;
  c.shared_mem_per_block_optin =
      static_cast<size_t>(optin_smem) > prop.sharedMemPerBlock ? static_cast<size_t>(optin_smem) : prop.sharedMemPerBlock;
  c.shared_mem_per_sm = prop.sharedMemPerMultiprocessor;
  *caps_out = c;
  return true;
}

// Compute exact dynamic SMEM requirement for 2-Ring (Arm A: kStageRecs=false, Arm B: kStageRecs=true).
inline int32_t xnl_2ring_kernel_smem_bytes(const XnlRingPlanView& plan, bool stage_recs) {
  int32_t b = xnl_2ring_smem_bytes(plan.nkq, plan.naq, plan.max_ring_classes);
  if (stage_recs) {
    b += cuda_2ring_detail::align16_i(plan.cfg.klocus * static_cast<int32_t>(sizeof(XnlRec48)));
  }
  return b;
}

// Tunable 2-Ring / Pull-P launcher with DeviceCaps + occupancy-driven block-size selection.
// Exposed for both E2 microbenchmarking and Lane B (xnl-hoist-wire) integration.
template <bool kMutants = false, bool kStageRecs = false>
inline XnlPlanStatus xnl_hoist_launch_2ring_tuned(
    const XnlRingPlanView& plan, const XnlHoistLaunchArgs& args, cudaStream_t stream = 0,
    int32_t block_threads_override = 0, bool force_pullp = false, XnlLaunchConfig* cfg_out = nullptr,
    const real* d_sigma_opt = nullptr, const real* d_angle_opt = nullptr,
    const DeviceCaps* caps_opt = nullptr, const uint8_t* d_work_eligible = nullptr,
    uint32_t* d_crown_events_or = nullptr) {
  // Fail-closed admission checks (L0314 + ADR-0008).
  if (plan.cfg.iq_search != 0) return XnlPlanStatus::kRefusedSearchGrid;
  if (!xnl_crown_strict_admissible(plan.cfg)) return XnlPlanStatus::kInvalidConfig;
  if (plan.mode != XnlMode::kStrict) return XnlPlanStatus::kRefusedInvalidMode;
  if (plan.nkq <= 0 || plan.naq <= 0 || plan.n_tables <= 0) return XnlPlanStatus::kInvalidConfig;
  if (plan.nkq > 255 || plan.naq > 255) return XnlPlanStatus::kIndexWidthOverflow;
  if (args.n_work <= 0) return XnlPlanStatus::kOk;
  if (args.work_pt_idx == nullptr || args.work_case_idx == nullptr || args.work_table_idx == nullptr ||
      args.ac2 == nullptr || args.memnl4 == nullptr || args.depth == nullptr) {
    return XnlPlanStatus::kRuntimeError;
  }

  DeviceCaps caps_local{};
  const DeviceCaps* caps_ptr = caps_opt;
  if (caps_ptr == nullptr) {
    if (!xnl_query_device_caps(-1, &caps_local)) return XnlPlanStatus::kRuntimeError;
    caps_ptr = &caps_local;
  }
  const DeviceCaps& caps = *caps_ptr;
  if (static_cast<int64_t>(args.n_work) > caps.max_grid_x) return XnlPlanStatus::kRuntimeError;

  const int32_t wsize = caps.warp_size > 0 ? caps.warp_size : 1;
  auto clamp_blk = [&](int32_t req, int32_t fn_max) -> int32_t {
    int32_t lim = (caps.max_threads_per_block < fn_max) ? caps.max_threads_per_block : fn_max;
    lim = (lim / wsize) * wsize;
    if (lim < wsize) lim = wsize;
    int32_t b = (req / wsize) * wsize;
    if (b < wsize) b = wsize;
    if (b > lim) b = lim;
    return b;
  };
  const int32_t req_smem = xnl_2ring_kernel_smem_bytes(plan, kStageRecs);
  const bool use_pullp = force_pullp || (static_cast<size_t>(req_smem) > caps.shared_mem_per_block_optin);

  // Zero-heap-alloc thread-local launch-config cache keyed by (device_id, fn_ptr, smem_bytes, blk_override)
  // so repeated hoisted sweeps never re-query cudaFuncGetAttributes / cudaOccupancyMaxActiveBlocksPerMultiprocessor.
  struct LaunchOccEntry {
    int32_t device_id = -1;
    const void* fn_ptr = nullptr;
    int32_t smem_bytes = 0;
    int32_t blk_override = 0;
    int32_t best_blk = 0;
    int32_t best_ctas = 0;
    bool valid = false;
  };
  thread_local LaunchOccEntry s_occ_cache[16] = {};
  thread_local uint32_t s_occ_next = 0u;
  auto lookup_occ = [&](const void* fn_ptr, int32_t smem_b, int32_t blk_ov, int32_t* out_blk, int32_t* out_ctas) -> bool {
    for (int i = 0; i < 16; ++i) {
      const LaunchOccEntry& e = s_occ_cache[i];
      if (e.valid && e.device_id == caps.device_ordinal && e.fn_ptr == fn_ptr &&
          e.smem_bytes == smem_b && e.blk_override == blk_ov) {
        *out_blk = e.best_blk;
        *out_ctas = e.best_ctas;
        return true;
      }
    }
    return false;
  };
  auto store_occ = [&](const void* fn_ptr, int32_t smem_b, int32_t blk_ov, int32_t blk_v, int32_t ctas_v) {
    LaunchOccEntry& dst = s_occ_cache[(s_occ_next++) & 15u];
    dst.device_id = caps.device_ordinal;
    dst.fn_ptr = fn_ptr;
    dst.smem_bytes = smem_b;
    dst.blk_override = blk_ov;
    dst.best_blk = blk_v;
    dst.best_ctas = ctas_v;
    dst.valid = true;
  };

  if (use_pullp) {
    const int32_t pp_smem =
        cuda_2ring_detail::align16_i(5 * plan.nkq * static_cast<int32_t>(sizeof(real))) +
        cuda_2ring_detail::align16_i(64);
    if (static_cast<size_t>(pp_smem) > caps.shared_mem_per_block_optin) {
      return XnlPlanStatus::kSmemBudgetExceeded;
    }
    auto fn = cuda_2ring_detail::k_xnl_pullp_fallback<kMutants>;
    const void* const fn_key = reinterpret_cast<const void*>(fn);
    int32_t blk = 0;
    int32_t active_ctas = 0;
    // Fable B5 + Opus N6: apply opt-in dynamic SMEM attribute unconditionally outside the occupancy cache
    // whenever smem > default per-block limit (0 overhead on sm_61 / <=48 KiB; immune to multi-plan lowering & context reset).
    if (static_cast<size_t>(pp_smem) > caps.shared_mem_per_block) {
      if (cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize,
                               static_cast<int>(caps.shared_mem_per_block_optin)) != cudaSuccess &&
          cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, pp_smem) != cudaSuccess) {
        return XnlPlanStatus::kSmemBudgetExceeded;
      }
    }
    if (!lookup_occ(fn_key, pp_smem, block_threads_override, &blk, &active_ctas)) {
      cudaFuncAttributes attr{};
      const int32_t fn_max =
          (cudaFuncGetAttributes(&attr, fn) == cudaSuccess && attr.maxThreadsPerBlock > 0) ? attr.maxThreadsPerBlock : (8 * wsize);
      blk = clamp_blk((block_threads_override > 0) ? block_threads_override : (4 * wsize), fn_max);

      int ctas = 0;
      cudaOccupancyMaxActiveBlocksPerMultiprocessor(&ctas, fn, blk, static_cast<size_t>(pp_smem));
      active_ctas = ctas;
      store_occ(fn_key, pp_smem, block_threads_override, blk, active_ctas);
    }
    fn<<<static_cast<unsigned int>(args.n_work), static_cast<unsigned int>(blk),
         static_cast<size_t>(pp_smem), stream>>>(plan, args, d_sigma_opt, d_angle_opt, d_work_eligible);
    if (cudaGetLastError() != cudaSuccess) return XnlPlanStatus::kRuntimeError;

    if (cfg_out) {
      cfg_out->block_threads = blk;
      cfg_out->smem_bytes = pp_smem;
      cfg_out->active_ctas_per_sm = active_ctas;
      cfg_out->use_pullp = true;
      cfg_out->stage_recs = false;
    }
  } else {
    auto fn = cuda_2ring_detail::k_xnl_2ring_smem<kMutants, kStageRecs>;
    const void* const fn_key = reinterpret_cast<const void*>(fn);
    int32_t best_blk = 0;
    int32_t best_ctas = 0;
    // Fable B5 + Opus N6: apply opt-in dynamic SMEM attribute unconditionally outside the occupancy cache
    // whenever smem > default per-block limit (0 overhead on sm_61 / <=48 KiB; immune to multi-plan lowering & context reset).
    if (static_cast<size_t>(req_smem) > caps.shared_mem_per_block) {
      if (cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize,
                               static_cast<int>(caps.shared_mem_per_block_optin)) != cudaSuccess &&
          cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, req_smem) != cudaSuccess) {
        return XnlPlanStatus::kSmemBudgetExceeded;
      }
    }
    if (!lookup_occ(fn_key, req_smem, block_threads_override, &best_blk, &best_ctas)) {
      cudaFuncAttributes attr{};
      const int32_t fn_max =
          (cudaFuncGetAttributes(&attr, fn) == cudaSuccess && attr.maxThreadsPerBlock > 0) ? attr.maxThreadsPerBlock : (8 * wsize);

      best_blk = clamp_blk(4 * wsize, fn_max);
      best_ctas = 0;
      if (block_threads_override > 0) {
        best_blk = clamp_blk(block_threads_override, fn_max);
        int ctas = 0;
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&ctas, fn, best_blk, static_cast<size_t>(req_smem));
        best_ctas = ctas;
      } else {
        const int32_t warp_mults[] = {4, 5, 6, 8};
        int32_t best_score = -1;
        for (int32_t wm : warp_mults) {
          const int32_t cand_blk = wm * wsize;
          if (cand_blk > fn_max || cand_blk > caps.max_threads_per_block) continue;
          int ctas = 0;
          if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&ctas, fn, cand_blk,
                                                            static_cast<size_t>(req_smem)) != cudaSuccess) {
            continue;
          }
          const int32_t active_thr = ctas * cand_blk;
          if (ctas > best_ctas || (ctas == best_ctas && active_thr > best_score)) {
            best_ctas = ctas;
            best_score = active_thr;
            best_blk = cand_blk;
          }
        }
      }
      if (best_ctas <= 0) return XnlPlanStatus::kSmemBudgetExceeded;
      store_occ(fn_key, req_smem, block_threads_override, best_blk, best_ctas);
    }

    fn<<<static_cast<unsigned int>(args.n_work), static_cast<unsigned int>(best_blk),
         static_cast<size_t>(req_smem), stream>>>(plan, args, d_sigma_opt, d_angle_opt, d_work_eligible);
    if (cudaGetLastError() != cudaSuccess) return XnlPlanStatus::kRuntimeError;

    if (cfg_out) {
      cfg_out->block_threads = best_blk;
      cfg_out->smem_bytes = req_smem;
      cfg_out->active_ctas_per_sm = best_ctas;
      cfg_out->use_pullp = false;
      cfg_out->stage_recs = kStageRecs;
    }
  }

  if (d_crown_events_or != nullptr && args.work_events != nullptr && args.n_work > 0) {
    const unsigned int g_ev = static_cast<unsigned int>((args.n_work + 127) / 128);
    cuda_2ring_detail::k_xnl_or_work_events<kMutants><<<g_ev, 128u, 0, stream>>>(args.work_events, args.n_work,
                                                                                d_crown_events_or);
    if (cudaGetLastError() != cudaSuccess) return XnlPlanStatus::kRuntimeError;
  }

  // Dedicated Q_DSCALE pass ONLY for IQUAD = 52 (cfg.iq_dscale == 1) -> 0 overhead on IQUAD = 51 / 53!
  if (plan.cfg.iq_dscale == 1) {
    const int32_t ds_smem = cuda_2ring_detail::align16_i((2 * plan.nkq + 1) * static_cast<int32_t>(sizeof(real)));
    auto ds_fn = cuda_2ring_detail::k_xnl_apply_dscale<kMutants>;
    cudaFuncAttributes ds_attr{};
    const int32_t ds_max =
        (cudaFuncGetAttributes(&ds_attr, ds_fn) == cudaSuccess && ds_attr.maxThreadsPerBlock > 0)
            ? ds_attr.maxThreadsPerBlock
            : (8 * wsize);
    const int32_t ds_blk = clamp_blk(4 * wsize, ds_max);
    ds_fn<<<static_cast<unsigned int>(args.n_work), static_cast<unsigned int>(ds_blk),
            static_cast<size_t>(ds_smem), stream>>>(plan, args, d_sigma_opt, d_angle_opt, d_work_eligible);
    if (cudaGetLastError() != cudaSuccess) return XnlPlanStatus::kRuntimeError;
  }

  return XnlPlanStatus::kOk;
}

// =========================================================================================================
// 4. Frozen Contract Hoisted Launcher API (ADR-0008, consumed directly by Lane B xnl-hoist-wire!)
// =========================================================================================================
template <bool kMutants = false>
inline XnlPlanStatus xnl_hoist_launch_2ring(const XnlRingPlanView& plan, const XnlHoistLaunchArgs& args,
                                            cudaStream_t stream = 0) {
  return xnl_hoist_launch_2ring_tuned<kMutants, false>(plan, args, stream, 0, false, nullptr, nullptr, nullptr, nullptr);
}

}  // namespace xnl
}  // namespace phys
}  // namespace swg

#endif  // defined(__CUDACC__)
