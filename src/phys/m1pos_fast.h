// Register-tight, SMEM-resident, zero-spill modular engine for M1-POS kM1ModeFast (lane m6-fullphys-speed).
//
// Architectural properties:
//   - Single-source CPU / CUDA (WarpLane, BlockLane, SerialLane) with compile-time IQUAD=0 specialization
//     (M1FastVariant::kSmemNoDia compiles ZERO DIA code, registers, or workspace).
//   - Five compact __noinline__ CUDA phase helpers pass only (vp, slot, itask, w, smem) in registers
//     via device-global immutable M1PosFastViews::dev_self -> 0 B stack frame, 0 B local mem, 0 spills
//     on both sm_61 and sm_120, keeping register pressure <= 84-96 regs/thread.
//   - Region A (persistent SMEM header): s_scal[40], s_wcap[msc], s_alim[msc], optional s_cttmp[mdc].
//   - Region B (shared phase overlay):
//       Phase 1 (SINTGRL)  : s_ef[msc] + s_fs[msc] + s_fs2[msc] + coalesced AC2 strip / 8*msc moments
//       Phase 2 (WCAP)     : reads s_ef[msc] (0 global AC2 reads!), single-leader hoisted c_k -> s_wcap[msc]
//       Phase 3 (DCTA)     : s_E -> s_plane0, s_san -> s_plane1, s_sap -> s_plane2 (stored QTL2 or OTF)
//                            with unified (msc-1)-step loop + 4-dir register tile (0 warp divergence!)
//       Phase 4 (SWSNL2)   : kSmemDia ONLY; tight ue_n / sa_n compact stride in worker slot nl_tmp
//       Phase 5 (SOLVE)    : fused sector-only (dk = 0..ndir-1) SPROSD (cloc/cgo_div_cloc, 0 divs) +
//                            SOURCE (reads s_san/s_sap in-place before Thomas overwrites!) + ACTION
//                            (sliding-window CAD) + SOLPRE + Thomas + RESCALE + PHILIM + WINDP3 -> 1 AC2 write!
//   - Strict profile: bit-for-bit identical (0 bit diffs) to pristine serial SWAN 41.51.
//   - Prod profile (strictly inside `if constexpr (FpProfile::is_prod)`): FP32 transcendentals,
//     fast positive powf / logistic sigmoid, FP32 per-bin SSURF (leader ssurf_scalars stays FP64),
//     prepared reciprocals, 2-plane inv_d Thomas, FMA contraction, counted guards (AGENTS §3).
#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>

#include "core/fn.h"
#include "core/handles.h"
#include "core/lane.h"
#include "core/policy.h"
#include "math/bits.h"
#include "math/math.h"
#include "math/strict.h"
#include "phys/m1pos_sbot.h"
#include "phys/sbot.h"
#include "phys/snl2.h"
#include "phys/spherical.h"
#include "phys/ssurf.h"
#include "phys/swcap.h"
#include "phys/swind.h"
#include "phys/transport_prep.h"
#include "phys/transport_solmat.h"
#include "phys/triad.h"
#include "point/m1pos_model.h"
#include "point/m1pos_xnl_contract.h"

#if defined(__CUDACC__)
#define SWG_M1F_NOINLINE __host__ __device__ __noinline__
#else
#define SWG_M1F_NOINLINE inline
#endif

namespace swg {
namespace phys {

// Compile-time execution variant of M1PosPointFn (enum class : int32_t -> NEVER produces ELb1E in mangling!).
enum class M1FastVariant : int32_t {
  kGeneric = 0,          // Global-slot fallback (also used for kM1ModeAdddis / kM1ModeWcapProd / S&L / DYNDEP+ITFRE)
  kSmemDia = 1,          // SMEM-resident modular kM1ModeFast WITH SWSNL2 (IQUAD=2, WESTH)
  kSmemNoDia = 2,        // SMEM-resident modular kM1ModeFast WITHOUT SWSNL2 (IQUAD=0, WESTH, 0 DIA code/regs)
  kSmemMemnl4 = 3,       // ADR-0008 SMEM-resident kM1ModeFast WITH hoisted FILNL3-only XNL (IQUAD=51/52/53)
  kSmemKomenDia = 4,     // SMEM-resident modular kM1ModeFast WITH GEN3 KOMEN (IWIND=3, IWCAP=1) + SWSNL2 (IQUAD=2)
  kSmemKomenNoDia = 5,   // SMEM-resident modular kM1ModeFast WITH GEN3 KOMEN (IWIND=3, IWCAP=1) WITHOUT SWSNL2 (IQUAD=0)
};

// Extended views for M1PosPointFn (inherits M1PosViews so generic/ADDDIS/WcapProd paths stay untouched).
struct M1PosFastViews : M1PosViews {
  const real* cloc = nullptr;                // [npoint][msc] exact SPCSIG/KWAVE (depth-epoch)
  const real* cgo_div_cloc = nullptr;        // [npoint][msc] exact CGO/CLOC (depth-epoch)
  const real* dcta_qtl2 = nullptr;           // [npoint][2*msc4d] precomputed DCTA QTL2 (null -> OTF fallback)
  const M1PosFastViews* dev_self = nullptr;  // device-global immutable copy of this struct for 0-stack __noinline__
  int32_t smem_ndir = 0;                     // max sector directions in SMEM tile (0 when global fallback)
  int32_t smem_hdr_reals = 0;                // persistent Region A reals (16B-aligned)
  int32_t smem_ovl_reals = 0;                // shared Region B overlay reals
  int32_t smem_planes = 0;                   // 3 (warp: 15.5 KB -> 3 blocks/SM on sm_61), 4 (block/cta)
  int32_t smem_otf_off = -1;                 // SMEM offset for OTF DCTA tmp (<0 -> use w + nl_tmp_off)
  int32_t nl_tmp_off = 0;                    // offset of nl_tmp inside worker slot w
  int32_t lta_buf_off = -1;                  // offset of LTA SA/SA3 buffer inside worker slot w (<0 if itriad != 1)
  int32_t cttmp_hdr_off = -1;                // offset of s_cttmp[mdc] inside Region A (<0 if !dspher)
  // ADR-0008 generation-tagged hoisted MEMNL4 consumer binding (read ONLY by kSmemMemnl4!)
  XnlMemnl4View xnl_memnl4{};
  uint64_t xnl_expected_gen = 0;
  int32_t xnl_crown_mutant = 0;
  const uint64_t* xnl_pt_gen = nullptr;  // [B * npoint] per-point iter stamped ONLY for eligible hoisted points
};

// Persistent SMEM scalar indices inside Region A s_scal[kFS_Count] (160 B, 16-byte aligned).
enum : int32_t {
  kFS_Etot = 0,
  kFS_Resc,
  kFS_Fac,
  kFS_Hm,
  kFS_Qb,
  kFS_Hs,
  kFS_Ubot,
  kFS_Cfbot,  // SBOT CFBOT of IBOT 2/3 (lead -> run_source; was a never-read TMBOT copy before lane m3-varcf-b2)
  kFS_Actot,
  kFS_Edrktot,
  kFS_Ektot,
  kFS_Etot1,
  kFS_Etot2,
  kFS_Etot4,
  kFS_KmWam,
  kFS_Km01,
  kFS_SigmWam,
  kFS_Sigm10,
  kFS_Sigm01,
  kFS_Ursell,
  kFS_Biphas,
  kFS_Alpm,
  kFS_SurfT1Lo,
  kFS_SurfT1Hi,
  kFS_SurfT2Lo,
  kFS_SurfT2Hi,
  kFS_Ufric,
  kFS_WcapOn,
  kFS_WcapCk,
  kFS_TriadKind,  // 0 = none, 1 = LTA, 2 = DCTA
  kFS_DctaBeta,
  kFS_Snl2Active,
  kFS_Snl2SaRow0,
  kFS_Snl2SaStride,
  kFS_Snl2SaC0,
  kFS_Snl2Idp,
  kFS_Snl2Idp1,
  kFS_Snl2Off1,
  kFS_Snl2Off2,
  kFS_Snl2Uncov,
  kFS_Count = 40
};

SWG_FN constexpr int32_t m1f_align4(int32_t n) { return n > 0 ? (((n + 3) / 4) * 4) : 0; }

// Compute Region A header reals for M1PosFastViews: s_scal[40] + s_wcap[msc] + s_alim[msc] + optional s_cttmp[mdc].
SWG_FN constexpr int32_t m1f_hdr_reals(int32_t msc, int32_t mdc, bool has_dspher) {
  return m1f_align4(kFS_Count + 2 * msc + (has_dspher ? mdc : 0));
}

// Compute Region B overlay reals: max(planes * ndir * msc, 11 * msc, 3 * msc + 8 * mdc).
// Keeping c = 3*msc + 8*mdc preserves 3 blocks/SM (12 warps/SM) on sm_61 for 3-plane WarpLane!
SWG_FN constexpr int32_t m1f_ovl_reals(int32_t msc, int32_t mdc, int32_t ndir, int32_t planes) {
  const int32_t a = planes * ndir * msc;
  const int32_t b = 11 * msc;
  const int32_t c = 3 * msc + 8 * mdc;
  const int32_t ab = a > b ? a : b;
  return m1f_align4(ab > c ? ab : c);
}

SWG_FN void m1f_store_i32(real* p, int32_t v) { std::memcpy(p, &v, sizeof(int32_t)); }
SWG_FN int32_t m1f_load_i32(const real* p) {
  int32_t v;
  std::memcpy(&v, p, sizeof(int32_t));
  return v;
}
SWG_FN void m1f_store_f64(real* p, double d) { std::memcpy(p, &d, sizeof(double)); }
SWG_FN double m1f_load_f64(const real* p) {
  double d;
  std::memcpy(&d, p, sizeof(double));
  return d;
}
SWG_FN bool m1f_finite(real x) { return math::detail::f32_to_u32(x - x) == 0u; }
SWG_FN real m1f_snan() { return math::detail::u32_to_f32(kM1SnanBits); }

// Non-contracted ADDDIS arithmetic (shared by m1pos_fast.h & m1pos_point.h; strict + prod bitwise parity, FINDINGS E22a).
SWG_FN real m1_ad_mul(real a, real b) {
#if defined(__CUDA_ARCH__)
  return __fmul_rn(a, b);
#else
  real p = a * b;
#if defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))
  __asm__("" : "+x"(p));
#elif defined(__GNUC__) && defined(__aarch64__)
  __asm__("" : "+w"(p));
#else
  volatile real vp = p;
  p = vp;
#endif
  return p;
#endif
}
SWG_FN real m1_ad_add(real a, real b) { return math::detail::add_f(a, b); }
SWG_FN real m1_ad_sub(real a, real b) { return math::detail::sub_f(a, b); }
SWG_FN real m1_ad_abs(real a) { return a < real(0) ? -a : a; }

SWG_FN bool m1f_sector_mask_bit(int32_t id, uint64_t mask_lo, uint64_t mask_hi, real cgo11, const real* ecos, const real* esin, real rdx0,
                                real rdx1, real rdy0, real rdy1) {
  if (id < 64) return ((mask_lo >> static_cast<uint32_t>(id)) & UINT64_C(1)) != 0ull;
  if (id < 128) return ((mask_hi >> static_cast<uint32_t>(id - 64)) & UINT64_C(1)) != 0ull;
  const real rdx_v[2] = {rdx0, rdx1};
  const real rdy_v[2] = {rdy0, rdy1};
  return t_anybin(cgo11, ecos[id], esin[id], rdx_v, rdy_v);
}

// Prod-only fast positive power and logistic sigmoid (NEVER called in StrictProfile; preserves 0/inf/NaN).
SWG_FN real m1f_prod_pow_pos(real x, real y) {
#if defined(__CUDA_ARCH__)
  if (x > real(0)) return __powf(x, y);
  if (x == real(0) && y > real(0)) return real(0);
  return ::powf(x, y);
#else
  return std::pow(x, y);
#endif
}

SWG_FN real m1f_prod_sigmoid(real x) {
#if defined(__CUDA_ARCH__)
  if (x >= real(0)) return real(1) / (real(1) + __expf(real(-2) * x));
  const real e = __expf(real(2) * x);
  return e / (real(1) + e);
#else
  return real(0.5) * (real(1) + std::tanh(x));
#endif
}

SWG_FN real m1f_prod_rsqrt(real x) {
#if defined(__CUDA_ARCH__)
  return rsqrtf(x);
#else
  return real(1) / std::sqrt(x);
#endif
}

SWG_FN real m1f_prod_div(real a, real b) {
#if defined(__CUDA_ARCH__)
  return __fdividef(a, b);
#else
  return a / b;
#endif
}

SWG_FN real m1f_prod_rcp(real b) {
#if defined(__CUDA_ARCH__)
  return __fdividef(real(1), b);
#else
  return real(1) / b;
#endif
}

SWG_FN real m1f_prod_exp(real x) {
#if defined(__CUDA_ARCH__)
  return __expf(x);
#else
  return std::exp(x);
#endif
}

// SWAN 41.51 swancom1.ftn:5819 MAX(0., x) -> maxss; returns true if value changed (uncovered arm).
SWG_FN bool m1f_max0_changed(real x, bool allow_neg_zero, real* out) {
  if (x > real(0)) {
    *out = x;
    return false;
  }
  const uint32_t u = math::detail::f32_to_u32(x);
  *out = real(0);
  if (allow_neg_zero && u == 0x80000000u) return false;
  return u != 0u;
}

// ---------------------------------------------------------------------------------------------------------
// Modular phase implementations for M1PosPointFn<LayoutPolicy, FpProfile, M, kMutants, kM1ModeFast, kVar>
// Hosted as static __noinline__ member functions on M1PosPointFn (see m1pos_point.h) so every device helper
// inherits M1PosPointFn<..., kMutants, M1PosModeE0, ...> in cuobjdump resource & SASS audits!
namespace m1fast_impl {

// ---- Helper 0: SPREDT (iter 1 only, isolated out of SINTGRL/SOLVE live ranges) --------------------------
template <class LayoutPolicy, class Lane>
SWG_FN void run_spredt(const M1PosFastViews* __restrict__ v, int32_t slot, int32_t itask) {
  Lane lane;
  const int64_t d_tk = static_cast<int64_t>(slot) * v->depth_task_stride;
  const int64_t d_pt = static_cast<int64_t>(slot) * v->depth_pt_stride;
  const TTaskGeom& g = v->geom[d_tk + itask];
  const TTaskState& st = v->tstate[d_tk + itask];
  M1PosCaseState& cs = v->cases[slot];
  const int32_t mdc = v->mdc, msc = v->msc, nb = v->nbins;
  const int64_t np = v->npoint;
  const int64_t kown = ldg_ro(&g.k[0]) - 1;
  const int64_t dkown = d_pt + kown;
  const int64_t k2m = ldg_ro(&g.k[1]) - 1;
  const int64_t k3m = ldg_ro(&g.k[2]) - 1;
  real* const base = v->ac2 + static_cast<int64_t>(slot) * np * nb;
  BinView<real, LayoutPolicy> own{base + kown * nb, mdc, msc};
  BinView<const real, LayoutPolicy> u2{base + k2m * nb, mdc, msc};
  BinView<const real, LayoutPolicy> u3{base + k3m * nb, mdc, msc};
  const real* const cg1 = v->cgo + dkown * msc;
  const real cgo11 = ldg_ro(&cg1[0]);
  const real* const ecos = v->ecos;
  const real* const esin = v->esin;
  const real rdx0 = ldg_ro(&g.rdx[0]), rdx1 = ldg_ro(&g.rdx[1]);
  const real rdy0 = ldg_ro(&g.rdy[0]), rdy1 = ldg_ro(&g.rdy[1]);
  const int32_t idcmin = ldg_ro(&st.idcmin), idcmax = ldg_ro(&st.idcmax);
  const int32_t ndir = idcmax - idcmin + 1;
  const int32_t id0 = t_wrap(idcmin, mdc) - 1;
  const uint64_t mask_lo = ldg_ro(&st.sector_mask_lo);
  const uint64_t mask_hi = ldg_ro(&st.sector_mask_hi);
  const int32_t srank = ldg_ro(&g.rank);

  uint32_t pred_cnt[1] = {0u};
  uint64_t pred_diag = kNoDiagPacked;
  const int32_t sec_bins = ndir * msc;
  lane.for_bins(sec_bins, [&](int32_t sb) {
    const int32_t dk = sb / msc;
    const int32_t is = sb - dk * msc;
    int32_t id = id0 + dk;
    if (id >= mdc) id -= mdc;
    if (!m1f_sector_mask_bit(id, mask_lo, mask_hi, cgo11, ecos, esin, rdx0, rdx1, rdy0, rdy1)) return;
    const real cg_is = ldg_ro(&cg1[is]);
    const real cax = cg_is * ldg_ro(&ecos[id]);
    const real cay = cg_is * ldg_ro(&esin[id]);
    const real cden = rdx0 * cax + rdy0 * cay;
    const real cnum = (rdx0 + rdx1) * cax + (rdy0 + rdy1) * cay;
    const real weig1 = cden / cnum;
    const real weig2 = real(1) - weig1;
    const real s = weig1 * u2(id, is) + weig2 * u3(id, is);
    if (s > real(0)) {
      own(id, is) = s;
    } else {
      if (s < real(0)) {
        ++pred_cnt[0];
        const uint64_t d = pack_first_diag(srank, kPhasePred, kTCntPredClamp, is * mdc + id);
        if (d < pred_diag) pred_diag = d;
      }
      own(id, is) = real(0);
    }
  });
  static constexpr int32_t kPredIds[1] = {kTCntPredClamp};
  lane.flush_counts_and_diag(cs.counters, kPredIds, pred_cnt, &cs.first_diag_packed, pred_diag, kNoDiagPacked);
  lane.barrier();
}

// ---- Helper 1: Phase 0/2a (DSPHER cttmp + WINDP1 ufric + coalesced SINTGRL + EMAX + URSELL + SSURF) ----
template <class LayoutPolicy, class FpProfile, class M, bool kMutants, class Lane>
SWG_FN void run_sintgrl(const M1PosFastViews* __restrict__ v, int32_t slot, int32_t itask, real* smem) {
  Lane lane;
  const int64_t d_tk = static_cast<int64_t>(slot) * v->depth_task_stride;
  const int64_t d_pt = static_cast<int64_t>(slot) * v->depth_pt_stride;
  const TTaskGeom& g = v->geom[d_tk + itask];
  M1PosCaseState& cs = v->cases[slot];
  const M1PosParams& mp = cs.mp;
  const int32_t mdc = v->mdc, msc = v->msc, nb = v->nbins;
  const int64_t np = v->npoint;
  const int64_t kown = ldg_ro(&g.k[0]) - 1;
  const int64_t dkown = d_pt + kown;
  real* const own_p = v->ac2 + (static_cast<int64_t>(slot) * np + kown) * nb;
  BinView<real, LayoutPolicy> own{own_p, mdc, msc};
  BinView<const real, LayoutPolicy> own_c{own_p, mdc, msc};
  real* const cols = v->cols + static_cast<int64_t>(slot) * v->ncols_dev * np;
  const bool lead = lane.leader();

  real* const scal = smem;
  real* const ovl = smem + v->smem_hdr_reals;
  real* const s_ef = ovl;                // [msc] survives into Phase 2 SWCAP
  real* const s_fs = ovl + msc;          // [msc]
  real* const s_fs2 = ovl + 2 * msc;     // [msc]
  real* const s_tmp = ovl + 3 * msc;     // [>= 8*msc and >= 8*mdc]

  // DSPHER cttmp into Region A if active
  const bool dspher = mp.dspher != 0 && !(kMutants && mp.mutant == kM1MutDspherSkip);
  if (dspher && v->cttmp_hdr_off >= 0) {
    const real tanlat = ldg_ro(&v->tanlat[kown]);
    const real rearth = mp.rearth;
    real* const s_cttmp = smem + v->cttmp_hdr_off;
    const real* const ecos = v->ecos;
    lane.for_bins(mdc, [=](int32_t id) { s_cttmp[id] = sph_cttmp(ldg_ro(&ecos[id]), tanlat, rearth); });
    if (lead) lane.count_add_u64(cs.counters, kM1CntDspher, 1ull);
  }

  // WINDP1 frozen lookup + COMPDA(K,JUSTAR)
  const int32_t iwind = mp.iwind, iwcap = mp.iwcap, wvar = mp.wvar;
  if (lead) {
    real ufric = real(1.e-15);
    if (iwind >= 1 && v->wpt) {
      const int64_t f_pt_off = static_cast<int64_t>(slot) * v->forcing_pt_stride;
      ufric = ldg_ro(&v->wpt[f_pt_off + kown].ufric[wvar]);
      if (iwind != 4) {
        const int32_t dc = mp.tgt[kM1TgtUSTAR];
        if (dc >= 0) cols[static_cast<int64_t>(dc) * np + kown] = ufric;
      }
    }
    scal[kFS_Ufric] = ufric;
    scal[kFS_WcapOn] = real(0);
    scal[kFS_TriadKind] = real(0);
    scal[kFS_Snl2Active] = real(0);
    scal[kFS_Snl2Uncov] = real(0);
  }

  // Coalesced SMEM-strip fold of AC2 -> s_fs[is] AND fused s_ef[is] (when iwcap == 7)
  // Up to strip=32 (1 single pass on cta 4-plane SMEM!); prod BlockLane uses 4 lanes/freq (4x reduction parallelism!).
  const bool need_ef = (iwcap == 7);
  const real pi2 = mp.pi2;
  const real ddir = mp.ddir;
  const real* const spcsig = v->spcsig;
  const int32_t avail_strip = v->smem_ovl_reals - 3 * msc;

  auto scan_fs_ef = [&](real* dst_fs) {
    const int32_t max_strip = (LayoutPolicy::is_dir_fast && mdc > 0 && avail_strip >= mdc) ? (avail_strip / mdc) : 0;
    const int32_t strip = (max_strip >= msc && msc <= 32)
                              ? msc
                              : ((max_strip >= 32) ? 32 : ((max_strip >= 16) ? 16 : ((max_strip >= 8) ? 8 : max_strip)));
    if constexpr (LayoutPolicy::is_dir_fast) {
      if (strip >= 4) {
        const int32_t lid = lane.lane_id();
        const int32_t lcnt = lane.lane_count();
        for (int32_t is0 = 0; is0 < msc; is0 += strip) {
          const int32_t cnt = (msc - is0 < strip) ? (msc - is0) : strip;
          const int32_t nload = cnt * mdc;
          const real* const src_p = own_p + is0 * mdc;
          // 100% full-warp contiguous coalesced load into SMEM (0 idle lanes, 0 integer div!)
          for (int32_t idx = lid; idx < nload; idx += lcnt) s_tmp[idx] = src_p[idx];
          lane.barrier();
#if defined(__CUDA_ARCH__)
          if constexpr (FpProfile::is_prod && Lane::is_block) {
            // Prod BlockLane: 4 threads per frequency, 100% of 128 threads active, 0 bank conflicts on mdc=36!
            const int32_t n_groups = lcnt >> 2;
            const int32_t sub = lid & 3;
            for (int32_t g0 = 0; g0 < cnt; g0 += n_groups) {
              const int32_t fi = g0 + (lid >> 2);
              real s = real(0);
              if (fi < cnt) {
                const real* const row = s_tmp + fi * mdc;
                for (int32_t id = sub; id < mdc; id += 4) s = s + row[id];
              }
              constexpr unsigned mask = 0xffffffffu;
              s = s + __shfl_xor_sync(mask, s, 1);
              s = s + __shfl_xor_sync(mask, s, 2);
              if (fi < cnt && sub == 0) {
                const int32_t is = is0 + fi;
                dst_fs[is] = s;
                if (need_ef) s_ef[is] = s * (ldg_ro(&spcsig[is]) * pi2 * ddir);
              }
            }
          } else
#endif
          {
            for (int32_t fi = lid; fi < cnt; fi += lcnt) {
              const int32_t is = is0 + fi;
              const real* const row = s_tmp + fi * mdc;
              real s = real(0);
              real ef = real(0);
              const real sig = ldg_ro(&spcsig[is]);
              if constexpr (FpProfile::is_prod) {
                int32_t id = 0;
                for (; id + 3 < mdc; id += 4) s = (((s + row[id]) + row[id + 1]) + row[id + 2]) + row[id + 3];
                for (; id < mdc; ++id) s = s + row[id];
                if (need_ef) ef = s * (sig * pi2 * ddir);
              } else {
                if (need_ef) {
                  for (int32_t id = 0; id < mdc; ++id) {
                    const real a = row[id];
                    s = s + a;
                    ef = ef + a * sig * pi2 * ddir;
                  }
                } else {
                  int32_t id = 0;
                  for (; id + 3 < mdc; id += 4) s = (((s + row[id]) + row[id + 1]) + row[id + 2]) + row[id + 3];
                  for (; id < mdc; ++id) s = s + row[id];
                }
              }
              dst_fs[is] = s;
              if (need_ef) s_ef[is] = ef;
            }
          }
          lane.barrier();
        }
        return;
      }
    }
    lane.for_bins(msc, [=](int32_t is) {
      real s = real(0), ef = real(0);
      const real sig = ldg_ro(&spcsig[is]);
      if constexpr (FpProfile::is_prod) {
        for (int32_t id = 0; id < mdc; ++id) s = s + own_c(id, is);
        if (need_ef) ef = s * (sig * pi2 * ddir);
      } else {
        for (int32_t id = 0; id < mdc; ++id) {
          const real a = own_c(id, is);
          s = s + a;
          if (need_ef) ef = ef + a * sig * pi2 * ddir;
        }
      }
      dst_fs[is] = s;
      if (need_ef) s_ef[is] = ef;
    });
    lane.barrier();
  };

  scan_fs_ef(s_fs);

  const real dep = ldg_ro(&v->dep2[dkown]);
  const real fxd = ldg_ro(&cs.params.frintf_x_ddir);
  const real frintf = ldg_ro(&cs.params.frintf);
  const real* const sp1 = v->sigpow6;
  const real* const sp2 = v->sigpow6 + msc;
  const real* const sp3 = v->sigpow6 + 2 * msc;
  const real* const sp5 = v->sigpow6 + 4 * msc;
  const real* const sh2 = v->sinh2 + dkown * msc;
  const real* const kw1 = v->kwave + dkown * msc;

  if (lead) {
    real etot = real(0);
    for (int32_t is = 0; is < msc; ++is) etot = etot + s_fs[is] * ldg_ro(&sp2[is]) * fxd;
    etot = etot + s_fs[msc - 1] * ldg_ro(&sp2[msc - 1]) * fxd * mp.pwtail6 / frintf;
    real resc = real(0), fac = real(0);
    if (mp.isurf >= 1) {
      const real t = mp.psurf2 * dep;
      const real emax = real(0.25) * (t * t);
      if (etot > emax) {
        fac = emax / etot;
        resc = real(1);
        etot = emax;
        lane.count_add_u64(cs.counters, kM1CntEmaxRescale, 1ull);
      }
    }
    scal[kFS_Etot] = etot;
    scal[kFS_Resc] = resc;
    scal[kFS_Fac] = fac;
  }
  lane.barrier();

  const bool resc = (scal[kFS_Resc] != real(0));
  if (resc) {
    const real fac = scal[kFS_Fac];
    uint32_t clamp[2] = {0u, 0u};
    lane.for_bins(nb, [&](int32_t bi) {
      const int32_t is = bi / mdc, id = bi - is * mdc;
      const real x = fac * own(id, is);
      real nv;
      // SWAN 41.51 swancom1.ftn:5819: AC2(:,:,K) = MAX(0., (EMAX/ETOT)*AC2(:,:,K)).
      // SOLMAT rescaling preserves IEEE -0.0f (-0.0f < 0 is false); SINTGRL MAX(0., x) normalises
      // -0.0f -> +0.0f identically in strict and prod (witnessed bit-exact on operational martianez:
      // 0/1,274,224 MAT payload diffs vs Nightly SWAN 41.51). Count -0.0f -> +0.0f on device in
      // kM1CntEmaxNegZero (AGENTS §3); keep any true x < 0 or NaN strictly fail-closed in kM1CntEmaxClamp.
      if (m1f_max0_changed(x, /*allow_neg_zero=*/true, &nv)) ++clamp[0];
      else if (math::detail::f32_to_u32(x) == 0x80000000u) ++clamp[1];
      own(id, is) = nv;
    });
    static constexpr int32_t kClampIds[2] = {kM1CntEmaxClamp, kM1CntEmaxNegZero};
    lane.flush_counts_and_diag(cs.counters, kClampIds, clamp, &cs.first_diag_packed, kNoDiagPacked, kNoDiagPacked);
    lane.barrier();
    // Recompute BOTH fs2 AND post-rescale ef (so SWCAP sees rescaled AC2 with 0 bit diff!)
    scan_fs_ef(s_fs2);
  }

  const real etot_chk = scal[kFS_Etot];
  const real* const fsr = resc ? s_fs2 : s_fs;
  if (etot_chk > real(0)) {
    lane.for_bins(msc, [=](int32_t is) {
      const real ad = fsr[is] * ldg_ro(&sp1[is]) * fxd;
      const real ed = s_fs[is] * ldg_ro(&sp2[is]) * fxd;
      const real s3 = ldg_ro(&sp3[is]);
      const real sh = ldg_ro(&sh2[is]);
      const real kw = ldg_ro(&kw1[is]);
      s_tmp[is] = ad;
      s_tmp[msc + is] = ad * ldg_ro(&sp2[is]);
      s_tmp[2 * msc + is] = ad * s3;
      s_tmp[3 * msc + is] = ad * ldg_ro(&sp5[is]);
      s_tmp[5 * msc + is] = ed * kw;
      if constexpr (FpProfile::is_prod) {
        const real inv_sh = m1f_prod_rcp(sh);
        s_tmp[4 * msc + is] = ed * m1f_prod_rsqrt(kw);
        s_tmp[6 * msc + is] = (ad * s3) * inv_sh;
        s_tmp[7 * msc + is] = ed * inv_sh;
      } else {
        s_tmp[4 * msc + is] = ed / sqrt_r(kw);
        s_tmp[6 * msc + is] = ad * s3 / sh;
        s_tmp[7 * msc + is] = ed / sh;
      }
    });
    lane.barrier();
  }

  // 8-lane parallel warp fold in EXACT serial SWAN order (8x faster critical path, 0 bit diff!)
  real m_actot = real(0), m_etot1 = real(0), m_etot2 = real(0), m_etot4 = real(0);
  real m_edrk = real(0), m_ektot = real(0), m_ub2 = real(0), m_ab2 = real(0);
  if (etot_chk > real(0)) {
#if defined(__CUDA_ARCH__)
    const int32_t lid = lane.lane_id();
    if (lid < warpSize) {
      real acc = real(0);
      if (lid < 8) {
        const real* const src = s_tmp + lid * msc;
        for (int32_t is = 0; is < msc; ++is) acc = acc + src[is];
      }
      constexpr unsigned mask = 0xffffffffu;
      m_actot = __shfl_sync(mask, acc, 0);
      m_etot1 = __shfl_sync(mask, acc, 1);
      m_etot2 = __shfl_sync(mask, acc, 2);
      m_etot4 = __shfl_sync(mask, acc, 3);
      m_edrk = __shfl_sync(mask, acc, 4);
      m_ektot = __shfl_sync(mask, acc, 5);
      m_ub2 = __shfl_sync(mask, acc, 6);
      m_ab2 = __shfl_sync(mask, acc, 7);
    }
#else
    if (lead) {
      for (int32_t is = 0; is < msc; ++is) {
        m_actot = m_actot + s_tmp[is];
        m_etot1 = m_etot1 + s_tmp[msc + is];
        m_etot2 = m_etot2 + s_tmp[2 * msc + is];
        m_etot4 = m_etot4 + s_tmp[3 * msc + is];
        m_edrk = m_edrk + s_tmp[4 * msc + is];
        m_ektot = m_ektot + s_tmp[5 * msc + is];
        m_ub2 = m_ub2 + s_tmp[6 * msc + is];
        m_ab2 = m_ab2 + s_tmp[7 * msc + is];
      }
    }
#endif
  }

  if (lead) {
    const real etot = etot_chk;
    real hs = real(0), ubot = real(0), tmbot = real(0);
    real abrbot = real(0.001f);  // SWAN 41.51 swancom1.ftn:5795 ABRBOT = 0.001 (SBOT IBOT = 3 reads it)
    real km_wam = real(10), km01 = real(10), sigm01 = real(10), sigm_10 = real(10);
    real actot, edrktot, ektot, etot1, etot2, etot4, sigm_wam;
    if (etot > real(0)) {
      const int32_t l = msc - 1;
      const real ad_l = fsr[l] * ldg_ro(&sp1[l]) * fxd;
      const real ed_l = s_fs[l] * ldg_ro(&sp2[l]) * fxd;
      const real kw_l = ldg_ro(&kw1[l]);
      actot = m_actot + mp.pwtail5 * ad_l / frintf;
      etot1 = m_etot1 + mp.pwtail7 * ed_l * ldg_ro(&sp1[l]) / frintf;
      edrktot = m_edrk + mp.pwtail5 * ed_l / (sqrt_r(kw_l) * frintf);
      ektot = m_ektot + mp.pwtail8 * ed_l * kw_l / frintf;
      etot2 = m_etot2;
      etot4 = m_etot4;
      if (etot1 > real(0)) sigm01 = etot1 / etot;
      if (ektot > real(0)) km01 = ektot / etot;
      if (actot > real(0)) sigm_10 = etot / actot;
      sigm_wam = real(0);
      if (edrktot > real(0)) {
        const real q = etot / edrktot;
        km_wam = q * q;
        sigm_wam = sqrt_r(mp.grav * km_wam * M::tanhf(km_wam * dep));
      }
      if (etot > real(1.e-20)) hs = real(4) * sqrt_r(etot);
      if (m_ub2 > real(0)) ubot = sqrt_r(m_ub2);
      if (m_ab2 > real(0)) abrbot = sqrt_r(real(2) * m_ab2);  // swancom1.ftn:5894
      if (m_ub2 > real(0) && m_ab2 > real(0)) {
        tmbot = mp.pi2 * sqrt_r(m_ab2 / m_ub2);
      } else {
        lane.count_add_u64(cs.counters, kTCntIntgrlUnderflow, 1ull);
      }
    } else {
      const real q2 = (mp.canary & kM1CanaryQ2Moments) ? m1f_snan() : real(0);
      actot = edrktot = ektot = etot1 = etot2 = etot4 = sigm_wam = q2;
      lane.count_add_u64(cs.counters, kM1CntQ2Zero, 1ull);
    }
    cols[static_cast<int64_t>(kColUBOT) * np + kown] = ubot;
    cols[static_cast<int64_t>(kColTMBOT) * np + kown] = tmbot;
    cols[static_cast<int64_t>(kColHS) * np + kown] = hs;
    scal[kFS_Hs] = hs;
    scal[kFS_Ubot] = ubot;
    // SBOT CFBOT of IBOT 2/3 + VARFR (swancom2.ftn:334-386, phys/m1pos_sbot.h; cold __noinline__ on CUDA), once per task
    if (mp.ibot >= 2) {
      real cfbot = real(0);
      if (mp.varfr != 0 && v->frcoef == nullptr) {
        lane.count_add_u64(cs.counters, kM1CntSbotDevUncovered, 1ull);  // VARFR plane not bound: fail closed
      } else {
        const real frc = mp.varfr != 0 ? ldg_ro(&v->frcoef[dkown]) : mp.frc_const;
        const M1SbotCf sc = m1_sbot_unpack(m1_sbot_cfbot_packed(mp.ibot, frc, mp.pbot4, ubot, abrbot, mp.grav));
        cfbot = sc.cfbot;
        lane.count_add_u64(cs.counters, kM1CntSbotCf, 1ull);
        if (sc.arm == 1) lane.count_add_u64(cs.counters, kM1CntSbotNewton, 1ull);
        if (sc.arm == 2) lane.count_add_u64(cs.counters, kM1CntSbotFw03, 1ull);
        if (sc.akn_default) lane.count_add_u64(cs.counters, kM1CntSbotAknDefault, 1ull);
        if (sc.noconv) lane.count_add_u64(cs.counters, kM1CntSbotNoConv, 1ull);
      }
      scal[kFS_Cfbot] = cfbot;
    }
    scal[kFS_Actot] = actot;
    scal[kFS_Edrktot] = edrktot;
    scal[kFS_Ektot] = ektot;
    scal[kFS_Etot1] = etot1;
    scal[kFS_Etot2] = etot2;
    scal[kFS_Etot4] = etot4;
    scal[kFS_KmWam] = km_wam;
    scal[kFS_Km01] = km01;
    scal[kFS_SigmWam] = sigm_wam;
    scal[kFS_Sigm10] = sigm_10;
    scal[kFS_Sigm01] = sigm01;

    // URSELL / BIPHAS under sweep-1 rule (swancom1.ftn:5904-5940)
    real urs = real(0), biph = real(0);
    if (mp.itriad > 0) {
      const int32_t swpdir = v->sweep + 1;
      const int32_t ix1 = ldg_ro(&g.ix), iy1 = ldg_ro(&g.iy);
      const bool urs_rule = (swpdir == 1) || (swpdir == 2 && ix1 == 1) || (swpdir == 3 && iy1 == 1) ||
                            (swpdir == 4 && ix1 == mp.mxc && iy1 == 1);
      if (urs_rule) {
        urs = nl_ursell(mp.grav, hs, sigm01, dep);
        if constexpr (FpProfile::is_prod && !kMutants) {
          biph = real(0.5) * mp.triad.pi * (M::tanhf(mp.triad.ptriad[3] / urs) - real(1));
        } else {
          biph = nl_biphas_t<kMutants>(mp.triad, urs);
        }
        cols[static_cast<int64_t>(kColURSELL) * np + kown] = urs;
        cols[static_cast<int64_t>(kColBIPH) * np + kown] = biph;
      } else {
        urs = cols[static_cast<int64_t>(kColURSELL) * np + kown];
        biph = cols[static_cast<int64_t>(kColBIPH) * np + kown];
      }
    } else {
      cols[static_cast<int64_t>(kColURSELL) * np + kown] = real(0);
      cols[static_cast<int64_t>(kColBIPH) * np + kown] = real(0);
    }

    // BRKPAR + FRABRE + SSURF scalars (DOUBLE precision site per SWAN 41.51 swancom2.ftn:2092-2155;
    // kept in leader even in prod for near-cancellation safety & audit_release.py FP64 positive control!)
    real hm = real(100);
    real qb = cols[static_cast<int64_t>(kColQB) * np + kown];
    if (mp.isurf >= 1) {
      hm = mp.psurf2 * dep;
      if (etot > real(0)) {
        int32_t arm = 0;
        qb = frabre(hm, etot, mp.kteta, &arm);
        if constexpr (kMutants) {
          if (arm == 1 && mp.mutant == kM1MutQbBranch) qb = real(0);
        }
        cols[static_cast<int64_t>(kColQB) * np + kown] = qb;
        lane.count_add_u64(cs.counters, arm == 0 ? kM1CntQbZero : (arm == 1 ? kM1CntQbPartial : kM1CntQbOne), 1ull);
      }
      SurfScalars ss = ssurf_scalars(etot, hm, qb, sigm01, mp.kteta, mp.psurf1, mp.pi);
      if constexpr (kMutants) {
        if (mp.mutant == kM1MutSurfDis) ss.temp2 = ss.temp2 * (1.0 + 0x1p-20);
      }
      m1f_store_f64(scal + kFS_SurfT1Lo, ss.temp1);
      m1f_store_f64(scal + kFS_SurfT2Lo, ss.temp2);
      lane.count_add_u64(cs.counters, ss.arm == 0 ? kM1CntSurfNone : (ss.arm == 1 ? kM1CntSurfBbLt1 : kM1CntSurfBbGe1), 1ull);
    }
    scal[kFS_Hm] = hm;
    scal[kFS_Qb] = qb;
    scal[kFS_Ursell] = urs;
    scal[kFS_Biphas] = biph;
  }
  lane.barrier();
}

// ---- Helper 2: Phase 2b (WNDPAR iter 1 + SWCAP IWCAP=7 Westhuysen OR kIsKomen IWCAP=1 Komen 1984) -----
template <class LayoutPolicy, class FpProfile, class M, bool kMutants, class Lane, bool kIsKomen = false>
SWG_FN void run_wind_wcap(const M1PosFastViews* __restrict__ v, int32_t slot, int32_t itask, real* smem) {
  Lane lane;
  const int64_t d_tk = static_cast<int64_t>(slot) * v->depth_task_stride;
  const int64_t d_pt = static_cast<int64_t>(slot) * v->depth_pt_stride;
  const TTaskGeom& g = v->geom[d_tk + itask];
  M1PosCaseState& cs = v->cases[slot];
  const M1PosParams& mp = cs.mp;
  const int32_t mdc = v->mdc, msc = v->msc, nb = v->nbins;
  const int64_t np = v->npoint;
  const int64_t kown = ldg_ro(&g.k[0]) - 1;
  const int64_t dkown = d_pt + kown;
  const bool lead = lane.leader();

  real* const scal = smem;
  real* const s_wcap = smem + kFS_Count;
  real* const s_alim = s_wcap + msc;
  const real* const s_ef = smem + v->smem_hdr_reals;  // computed by Phase 1 SINTGRL (0 global AC2 reads!)
  const real* const kw1 = v->kwave + dkown * msc;
  const real* const cg1 = v->cgo + dkown * msc;
  const real* const spcsig = v->spcsig;
  const int64_t f_pt_off = static_cast<int64_t>(slot) * v->forcing_pt_stride;
  const M1PosWPoint* const wpt = v->wpt ? (v->wpt + f_pt_off + kown) : nullptr;
  const int32_t iwind = mp.iwind, iwcap = mp.iwcap;

  if (iwind == 2 && wpt) {
    const int32_t idwmin = ldg_ro(&wpt->idwmin), idwmax = ldg_ro(&wpt->idwmax);
    const real wind10 = ldg_ro(&wpt->wind10[0]);
    const real sigpkd = ldg_ro(&wpt->sigpkd);
    if (lead) {
      const real* const own_p = v->ac2 + (static_cast<int64_t>(slot) * np + kown) * nb;
      BinView<const real, LayoutPolicy> own_c{own_p, mdc, msc};
      const real frintf = ldg_ro(&cs.params.frintf);
      const real etotw = windp2_etotw(own_c, spcsig, msc, mdc, idwmin, idwmax, sigpkd, mp.frinth, frintf, mp.ddir, mp.pwtail6);
      int32_t arms = 0;
      scal[kFS_Alpm] = wndpar_alpm<M>(etotw, wind10, mp.grav, mp.pwind5, mp.pwind6abs, mp.pwind10, ldg_ro(&wpt->alpmd), &arms);
      lane.count_add_u64(cs.counters, kM1CntWndpar, 1ull);
    }
    lane.barrier();
    const real alpm = scal[kFS_Alpm];
    lane.for_bins(msc, [=](int32_t is) { s_alim[is] = wndpar_alim1d<M>(alpm, ldg_ro(&kw1[is]), ldg_ro(&cg1[is]), ldg_ro(&spcsig[is]), sigpkd); });
    lane.barrier();
  }
  if (lead && iwind >= 1) lane.count_add_u64(cs.counters, kM1CntWindTasks, 1ull);

  if constexpr (kIsKomen) {
    (void)s_ef;
    if (iwcap == 1) {
      // SWAN 41.51 swancom2.ftn:2468-2493, 2611-2614 SWCAP (IWCAP=1 Komen 1984)
      const real etot = scal[kFS_Etot];
      WMoments mw{};
      mw.actot = scal[kFS_Actot];
      mw.edrktot = scal[kFS_Edrktot];
      mw.etot2 = scal[kFS_Etot2];
      mw.etot4 = scal[kFS_Etot4];
      mw.km_wam = scal[kFS_KmWam];
      mw.sigm_10 = scal[kFS_Sigm10];
      const bool drop_guard = kMutants && mp.mutant == kM1MutWcapGuard;
      const bool wcap_on = swcap7_active(etot, mw, drop_guard);
      if (lead) {
        lane.count_add_u64(cs.counters, wcap_on ? kM1CntWcapActive : kM1CntWcapSkipped, 1ull);
        if (wcap_on) lane.count_add_u64(cs.counters, kM1CntWcapKomen, 1ull);
        scal[kFS_WcapOn] = wcap_on ? real(1) : real(0);
        if (wcap_on) {
          const real stp_ov = math::detail::mul_f(mw.km_wam, sqrt_r(etot));
          const real stp_pm = sqrt_r(mp.pwcap2);
          const real n2 = math::detail::mul_f(real(2.0f), mp.pwcap9);
          real s_term;
          if constexpr (FpProfile::is_prod) {
            s_term = m1f_prod_pow_pos(stp_ov / stp_pm, n2);
          } else {
            s_term = M::powf(math::detail::div_f(stp_ov, stp_pm), n2);
          }
          if constexpr (kMutants) {
            if (mp.mutant == kM1MutSwcapKomen) s_term = math::detail::mul_f(s_term, real(1.0001f));
          }
          scal[kFS_WcapCk] = s_term;
        }
      }
      lane.barrier();
      if (wcap_on) {
        const real s_term = scal[kFS_WcapCk];
        const real pw1 = mp.pwcap1;
        const real pw10 = mp.pwcap10;
        const real n1 = mp.pwcap11;
        const real km_wam = mw.km_wam;
        const real sigm_10 = mw.sigm_10;
        const real om_pw10 = math::detail::sub_f(real(1.0f), pw10);
        lane.for_bins(msc, [=](int32_t is) {
          const real k = ldg_ro(&kw1[is]);
          const real k_ratio = math::detail::div_f(k, km_wam);
          const real k_pow = FpProfile::is_prod ? m1f_prod_pow_pos(k_ratio, n1) : M::powf(k_ratio, n1);
          const real k_term = math::detail::add_f(om_pw10, math::detail::mul_f(pw10, k_pow));
          const real c_k = math::detail::mul_f(math::detail::mul_f(pw1, k_term), s_term);
          s_wcap[is] = math::detail::mul_f(math::detail::mul_f(c_k, sigm_10), k_ratio);
        });
        lane.barrier();
      }
    }
  } else {
  if (iwcap == 7) {
    const real etot = scal[kFS_Etot];
    WMoments mw{};
    mw.actot = scal[kFS_Actot];
    mw.edrktot = scal[kFS_Edrktot];
    mw.etot2 = scal[kFS_Etot2];
    mw.etot4 = scal[kFS_Etot4];
    mw.km_wam = scal[kFS_KmWam];
    mw.sigm_10 = scal[kFS_Sigm10];
    const bool drop_guard = kMutants && mp.mutant == kM1MutWcapGuard;
    const bool wcap_on = swcap7_active(etot, mw, drop_guard);
    if (lead) {
      lane.count_add_u64(cs.counters, wcap_on ? kM1CntWcapActive : kM1CntWcapSkipped, 1ull);
      scal[kFS_WcapOn] = wcap_on ? real(1) : real(0);
      if (wcap_on) {
        // SWAN 41.51 swancom2.ftn:2557-2561: PWCAP10 == 0 -> C_K is completely independent of frequency IS!
        // Hoisting to leader eliminates 61 of 62 powf calls per point with 0 bit diff in strict!
        const real pwcap1 = real(3.00E-5), pwcap2 = real(3.02E-3);
        const real stp_ov = mw.km_wam * sqrt_r(etot);
        real c_k;
        if constexpr (FpProfile::is_prod) {
          const real r = stp_ov * m1f_prod_rsqrt(pwcap2);
          const real r2 = r * r;
          c_k = pwcap1 * (r2 * r2);
        } else {
          const real stp_pm = sqrt_r(pwcap2);
          c_k = pwcap1 * M::powf(stp_ov / stp_pm, real(4.));
        }
        scal[kFS_WcapCk] = c_k;
      }
    }
    lane.barrier();
    if (wcap_on) {
      const real c_k = scal[kFS_WcapCk];
      const real uf = scal[kFS_Ufric];
      const bool frozen = mp.frozen_p != 0 && v->fz_halfp != nullptr;
      const real* const fz_h = frozen ? (v->fz_halfp + (f_pt_off + kown) * msc) : nullptr;
      const real* const fz_p = frozen ? (v->fz_f2pow + (f_pt_off + kown) * msc) : nullptr;
      const real* const fz_f = frozen ? (v->fz_fac2 + (f_pt_off + kown) * msc) : nullptr;
      const real inv_pi2 = real(1.) / mp.pi2;
      const real inv_brkd = FpProfile::is_prod ? (real(1.) / mp.brkd) : real(0);
      const real inv_km_wam = FpProfile::is_prod ? (real(1.) / mw.km_wam) : real(0);
      const real ck_sigm10 = FpProfile::is_prod ? (c_k * mw.sigm_10) : real(0);
      const real pw1_u = mp.pwcap1;
      const real grav = mp.grav;
      const real brkd = mp.brkd;
      const real km_wam = mw.km_wam;
      const real sigm_10 = mw.sigm_10;

      lane.for_bins(msc, [=](int32_t is) {
        const real k = ldg_ro(&kw1[is]);
        const real cgo = ldg_ro(&cg1[is]);
        const real ef = s_ef[is];
        const real b = inv_pi2 * cgo * (k * k * k) * ef;
        real half_p, fac2, f2pow;
        if (frozen) {
          half_p = ldg_ro(&fz_h[is]);
          f2pow = ldg_ro(&fz_p[is]);
          fac2 = ldg_ro(&fz_f[is]);
        } else {
          const real sig = ldg_ro(&spcsig[is]);
          const real p = real(3.) + M::tanhf(real(25.76) * (uf * k / sig - real(0.1)));
          half_p = p * real(0.5);
          fac2 = sqrt_r(grav * k);
          f2pow = FpProfile::is_prod ? m1f_prod_pow_pos(fac2 / sig, half_p - real(1.)) : M::powf(fac2 / sig, half_p - real(1.));
        }
        if constexpr (FpProfile::is_prod) {
          const real bb = b * inv_brkd;
          const real fbr = m1f_prod_sigmoid(real(10.) * (sqrt_r(bb) - real(1.)));
          const real fac1 = m1f_prod_pow_pos(bb, half_p);
          const real term2 = ((real(1.) - fbr) * ck_sigm10) * (k * inv_km_wam);
          const real term1 = (((fbr * pw1_u) * fac1) * f2pow) * fac2;
          s_wcap[is] = term2 + term1;
        } else {
          const real bb = b / brkd;
          const real fbr = real(0.5) * (real(1.) + M::tanhf(real(10.) * (sqrt_r(bb) - real(1.))));
          const real fac1 = M::powf(bb, half_p);
          s_wcap[is] = math::frozen::eval_westhuysen_wcap_ordered(fbr, pw1_u, fac1, f2pow, fac2, c_k, sigm_10, k, km_wam);
        }
      });
      lane.barrier();
    }
  }
  }  // else (!kIsKomen)
}

// ---- Helper 3: Phase 3a-1 (Triads: SMEM-resident DCTA ITRIAD=5 with stored or OTF QTL2, or LTA ITRIAD=1) ----
template <class LayoutPolicy, class FpProfile, class M, bool kMutants, class Lane>
SWG_FN void run_triad(const M1PosFastViews* __restrict__ v, int32_t slot, int32_t itask, real* w, real* smem) {
  Lane lane;
  const int64_t d_tk = static_cast<int64_t>(slot) * v->depth_task_stride;
  const int64_t d_pt = static_cast<int64_t>(slot) * v->depth_pt_stride;
  const TTaskGeom& g = v->geom[d_tk + itask];
  const TTaskState& st = v->tstate[d_tk + itask];
  M1PosCaseState& cs = v->cases[slot];
  const M1PosParams& mp = cs.mp;
  const int32_t mdc = v->mdc, msc = v->msc, nb = v->nbins;
  const int64_t np = v->npoint;
  const int64_t kown = ldg_ro(&g.k[0]) - 1;
  const int64_t dkown = d_pt + kown;
  const bool lead = lane.leader();

  real* const scal = smem;
  const real urs = scal[kFS_Ursell];
  const real biph = scal[kFS_Biphas];
  const real smebrk = scal[kFS_Sigm01];
  const int32_t idcmin = ldg_ro(&st.idcmin), idcmax = ldg_ro(&st.idcmax);
  const int32_t ndir = idcmax - idcmin + 1;
  const real* const own_p = v->ac2 + (static_cast<int64_t>(slot) * np + kown) * nb;
  BinView<const real, LayoutPolicy> own_c{own_p, mdc, msc};

  if (mp.itriad == 1) {
    // SWLTA (ITRIAD=1): uses worker slot lta_buf_off + nl_tmp_off
    LtaPrepared lta_prep{};
    auto ac2_at = [=](int32_t id0, int32_t is0) -> real { return own_c(id0, is0); };
    const real* const qtl2 = v->lta_qtl2 + dkown * (2 * msc);
    const uint32_t tev = lta_prepare<kMutants>(lane, mp.triad, mdc, msc, ac2_at, v->spcsig, qtl2, smebrk, urs, biph, idcmin, idcmax,
                                               w + v->lta_buf_off, w + v->nl_tmp_off, &lta_prep);
    if (lead) {
      scal[kFS_TriadKind] = lta_prep.active ? real(1) : real(0);
      lane.count_add_u64(cs.counters, (tev & kNlEvTriadUrsOn) ? kM1CntTriadActive : kM1CntTriadSkipped, 1ull);
    }
    lane.barrier();
    return;
  }

  // SWDCTA (ITRIAD = 5, collinear): SWAN 41.51 swancom4.ftn:4296-4377
  const TriadConst& tc = mp.triad;
  if (urs < tc.ptriad[4]) {
    if (lead) {
      scal[kFS_TriadKind] = real(0);
      lane.count_add_u64(cs.counters, kM1CntTriadSkipped, 1ull);
    }
    lane.barrier();
    return;
  }

  const int32_t m4 = tc.msc4d;
  const real dep = ldg_ro(&v->dep2[dkown]);
  const real* const kw1 = v->kwave + dkown * msc;
  const real* const cg1 = v->cgo + dkown * msc;
  const real* const spcsig = v->spcsig;
  const real* const qtl1 = v->qtl1;

  // Stored QTL2 fast path vs on-the-fly wet-point regeneration fallback (R1 <= 7.2 GB!)
  // Both paths point strictly to global memory (never generic SMEM/global!) so nvcc emits direct global loads.
  const bool qtl2_stored = (v->dcta_qtl2 != nullptr);
  const real* qtl2_row = nullptr;
  if (qtl2_stored) {
    qtl2_row = v->dcta_qtl2 + dkown * static_cast<int64_t>(2 * m4);
  } else {
    // Both strict and prod call the exact same dcta_regen_qtl2 as m1_precompute_dcta_qtl2_kernel so
    // stored vs OTF QTL2 is 100% bitwise deterministic regardless of VRAM budget or GPU tenants (B3).
    real* const otf_tmp = w + v->nl_tmp_off;
    real* const kp_tmp = otf_tmp;
    real* const qtl2_tmp = otf_tmp + msc;
    dcta_regen_qtl2(lane, msc, m4, tc.ptriad[1], dep, kw1, cg1, qtl1, v->pair_is1, v->pair_is2, kp_tmp, qtl2_tmp);
    qtl2_row = qtl2_tmp;
    if (lead) lane.count_add_u64(cs.counters, kM1CntDctaOtfRegen, 1ull);
  }

  // SMEM planes: 3-plane [s_E, s_san, s_sap] on WarpLane, 4-plane on BlockLane (s_E ALWAYS SMEM -> pure LDS!).
  const int32_t tile = v->smem_ndir * msc;
  real* const s_E = smem + v->smem_hdr_reals;
  real* const s_san = s_E + tile;
  real* const s_sap = s_san + tile;
  const int32_t id0_base = t_wrap(idcmin, mdc) - 1;

  // Preload active sector energy E(dk, is) = AC2(id, is) * SPCSIG(is) ONCE into SMEM (0 bank conflicts!)
  lane.for_bins(ndir * msc, [=](int32_t idx) {
    const int32_t dk = idx / msc;
    const int32_t is = idx - dk * msc;
    int32_t id = id0_base + dk;
    if (id >= mdc) id -= mdc;
    s_E[dk * msc + is] = own_c(id, is) * ldg_ro(&spcsig[is]);
  });

  if (lead) {
    const real p_exp = tc.ptriad[1];
    const real km = smebrk / sqrt_r(tc.grav * dep);
    const real ft = dep * smebrk;
    const real ft2 = ft * ft;
    real beta;
    const real sinbph = math::strict::sinf(-biph);
    if constexpr (FpProfile::is_prod) {
      beta = (tc.ptriad[0] / ft2) * sinbph * m1f_prod_pow_pos(km, real(2) - p_exp);
    } else {
      beta = tc.ptriad[0] / ft2 * sinbph * math::strict::powf(km, real(2) - p_exp);
    }
    scal[kFS_DctaBeta] = beta;
    scal[kFS_TriadKind] = real(2);
    lane.count_add_u64(cs.counters, kM1CntTriadActive, 1ull);
  }
  lane.barrier();

  int32_t k1 = 0, k2 = 1;
  if constexpr (kMutants) {
    if (tc.mutant == 2) {
      k1 = 1;
      k2 = 0;
    }
  }
  const real* const q2_1 = qtl2_row + static_cast<int64_t>(m4) * k1;
  const real* const q2_2 = qtl2_row + static_cast<int64_t>(m4) * k2;
  const real frintf = tc.frintf;
  const real sig0 = ldg_ro(&spcsig[0]);

  // Unified (msc-1)-step DCTA pair accumulation in EXACT SWAN addition order (Part 1: is1<is, Part 2: is2>is).
  // Every frequency has identical trip count (msc-1) -> 100% warp convergence; 4-dir register tiling shares
  // each qtl1/qtl2 load across 4 directions (4x fewer L2 loads) and broadcasts s_E[other0] with 0 bank conflicts!
#if defined(__CUDA_ARCH__)
  const int32_t ws_cur = Lane::is_warp ? lane.lane_count() : warpSize;
  const int32_t nwarps = lane.lane_count() / ws_cur;
  const int32_t wid = lane.lane_id() / ws_cur;
  const int32_t wlid = lane.lane_id() - wid * ws_cur;
#else
  const int32_t ws_cur = 1;
  const int32_t nwarps = 1;
  const int32_t wid = 0;
  const int32_t wlid = 0;
#endif
  constexpr int32_t kTile = 3;
  for (int32_t dk0 = wid * kTile; dk0 < ndir; dk0 += nwarps * kTile) {
    const int32_t n_dk = (ndir - dk0 < kTile) ? (ndir - dk0) : kTile;
    for (int32_t is0 = wlid; is0 < msc; is0 += ws_cur) {
      const real sig_is = ldg_ro(&spcsig[is0]);
      real e_is[kTile];
      real san_a[kTile];
      real sap_a[kTile];
#if defined(__CUDA_ARCH__)
#pragma unroll
#endif
      for (int32_t u = 0; u < kTile; ++u) {
        e_is[u] = (u < n_dk) ? s_E[(dk0 + u) * msc + is0] : real(0);
        san_a[u] = real(0);
        sap_a[u] = real(0);
      }
      int32_t j_p1 = is0 - 1;
      int32_t j_p2 = (is0 * (2 * msc - 1 - is0)) / 2;
      for (int32_t step = 0; step < msc - 1; ++step) {
        const bool p1 = (step < is0);
        const int32_t other0 = p1 ? step : (step + 1);
        const int32_t j0 = p1 ? j_p1 : j_p2;
        if (p1) j_p1 += (msc - 2 - step);
        else ++j_p2;

        const real sig_o = ldg_ro(&spcsig[other0]);
        const real dsig = p1 ? (sig_is - sig_o) : (sig_o - sig_is);
        if (dsig > sig0) {
          const real wis = ldg_ro(&qtl1[j0]);
          const real omw = real(1) - wis;
          const int32_t is3 = static_cast<int32_t>(ldg_ro(&qtl1[j0 + m4]));
          const real q_a = qtl2_stored ? ldg_ro(&q2_1[j0]) : q2_1[j0];
          const real q_b = qtl2_stored ? ldg_ro(&q2_2[j0]) : q2_2[j0];
          const real q_n = p1 ? q_b : q_a;
          const real q_p = p1 ? q_a : q_b;
          if constexpr (FpProfile::is_prod) {
            const real qn_s = q_n * sig_o;
            const real qp_s = q_p * sig_o;
#if defined(__CUDA_ARCH__)
#pragma unroll
#endif
            for (int32_t u = 0; u < kTile; ++u) {
              if (u < n_dk) {
                const real* const erow = s_E + (dk0 + u) * msc;
                const real e_o = erow[other0];
                const real e3 = omw * erow[is3 - 1] + wis * erow[is3];
                san_a[u] = san_a[u] + (qn_s * e3) * e_is[u];
                sap_a[u] = sap_a[u] + (qp_s * e3) * e_o;
              }
            }
          } else {
#if defined(__CUDA_ARCH__)
#pragma unroll
#endif
            for (int32_t u = 0; u < kTile; ++u) {
              if (u < n_dk) {
                const real* const erow = s_E + (dk0 + u) * msc;
                const real e_o = erow[other0];
                const real e3 = omw * erow[is3 - 1] + wis * erow[is3];
                const real st_n = q_n * e3 * e_is[u];
                const real st_p = q_p * e3 * e_o;
                san_a[u] = san_a[u] + st_n * frintf * sig_o;
                sap_a[u] = sap_a[u] + st_p * frintf * sig_o;
              }
            }
          }
        }
      }
#if defined(__CUDA_ARCH__)
#pragma unroll
#endif
      for (int32_t u = 0; u < kTile; ++u) {
        if (u < n_dk) {
          const int32_t off = (dk0 + u) * msc + is0;
          if constexpr (FpProfile::is_prod) {
            s_san[off] = san_a[u] * frintf;
            s_sap[off] = sap_a[u] * frintf;
          } else {
            s_san[off] = san_a[u];
            s_sap[off] = sap_a[u];
          }
        }
      }
    }
  }
  lane.barrier();
}

// ---- Helper 4: Phase 3a-2 (SWSNL2 DIA prep — ONLY compiled in kSmemDia, 0 code in kSmemNoDia!) ---------
template <class LayoutPolicy, class FpProfile, class M, bool kMutants, class Lane>
SWG_FN void run_snl2(const M1PosFastViews* __restrict__ v, int32_t slot, int32_t itask, real* w, real* smem) {
  Lane lane;
  const int64_t d_tk = static_cast<int64_t>(slot) * v->depth_task_stride;
  const int64_t d_pt = static_cast<int64_t>(slot) * v->depth_pt_stride;
  const TTaskGeom& g = v->geom[d_tk + itask];
  const TTaskState& st = v->tstate[d_tk + itask];
  M1PosCaseState& cs = v->cases[slot];
  const M1PosParams& mp = cs.mp;
  const bool lead = lane.leader();
  real* const scal = smem;

  const real urs = scal[kFS_Ursell];
  if (!snl2_ursell_active(urs, mp.triad.ptriad[2])) {
    if (lead) {
      scal[kFS_Snl2Active] = real(0);
      lane.count_add_u64(cs.counters, kM1CntSnl2Skipped, 1ull);
    }
    lane.barrier();
    return;
  }

  const Snl2Const& q = mp.snl2;
  const int32_t mdc = v->mdc, msc = v->msc, nb = v->nbins;
  const int64_t np = v->npoint;
  const int64_t kown = ldg_ro(&g.k[0]) - 1;
  const int32_t iddlow = ldg_ro(&st.idcmin), iddtop = ldg_ro(&st.idcmax);
  const Snl2CompactGeom cg = snl2_compact_geom(q, mdc);
  const int32_t mx = cg.maxd;
  const int32_t idlow = iddlow - mx;
  const int32_t idhgh = iddtop + mx;
  const int32_t ue_c0 = idlow - mx;
  const int32_t ue_n = (idhgh + mx) - ue_c0 + 1;
  const int32_t sa_c0 = idlow;
  const int32_t sa_n = idhgh - idlow + 1;
  if (q.islow < q.msc4mi || q.ishgh > q.msc4ma || idlow < q.mdc4mi || idhgh > q.mdc4ma || (iddlow == 1 && iddtop == mdc) ||
      cg.sa_row0 < q.islow || q.isclw != 1 || ue_c0 - 1 + mdc < 0 || ue_n > cg.ue_w || sa_n > cg.sa_w || ue_n <= 0 || sa_n <= 0) {
    if (lead) {
      scal[kFS_Snl2Uncov] = real(1);
      lane.count_add_u64(cs.counters, kM1CntNlUncovered, 1ull);
    }
    lane.barrier();
    return;
  }

  // Tight dynamic stride (ue_n, sa_n) keeps DIA scratch L1/L2 hot and run_source 100% branchless!
  const int32_t off_sa1 = m1f_align4(cg.ue_rows * ue_n);
  const int32_t off_sa2 = off_sa1 + m1f_align4(cg.sa_rows * sa_n);
  real* const nl_base = w + v->nl_tmp_off;
  real* const ue = nl_base;
  real* const sa1 = nl_base + off_sa1;
  real* const sa2 = nl_base + off_sa2;

  const real dep = ldg_ro(&v->dep2[d_pt + kown]);
  const real kmespc = scal[kFS_KmWam];
  const real x = gt_sel(real(0.75) * dep * kmespc, real(0.5));
  const real x2 = gt_sel(q.snlcs3 * x, real(-1.e15));
  const real e_x2 = FpProfile::is_prod ? m1f_prod_exp(x2) : math::strict::expf(x2);
  const real cons = q.snlc1 * (real(1) + q.snlcs1 / x * (real(1) - q.snlcs2 * x) * e_x2);
  const real jacobi = q.jacobi;
  const real* const spcsig = v->spcsig;
  const real* const own_p = v->ac2 + (static_cast<int64_t>(slot) * np + kown) * nb;
  BinView<const real, LayoutPolicy> own_c{own_p, mdc, msc};
  const int32_t islow = q.islow, ishgh = q.ishgh;

  const int32_t n1 = (msc - islow + 1) * ue_n;
  lane.for_bins(n1, [=](int32_t i) {
    const int32_t r = i / ue_n;
    const int32_t cc = i - r * ue_n;
    const int32_t is = islow + r;
    real val = real(0);
    if (is >= 1) {
      int32_t id0 = (ue_c0 + cc) - 1;
      if (id0 < 0) id0 += mdc;
      while (id0 >= mdc) id0 -= mdc;
      val = own_c(id0, is - 1) * ldg_ro(&spcsig[is - 1]) * jacobi;
    }
    ue[r * ue_n + cc] = val;
  });
  lane.barrier();

  const real fachfr = q.fachfr;
  lane.for_bins(ue_n, [=](int32_t cc) {
    real cur = ue[(msc - islow) * ue_n + cc];
    for (int32_t is = msc + 1; is <= ishgh; ++is) {
      cur = cur * fachfr;
      ue[(is - islow) * ue_n + cc] = cur;
    }
  });
  lane.barrier();

  const int32_t isp = q.isp, isp1 = q.isp1, ism = q.ism, ism1 = q.ism1;
  int32_t idp = q.idp, idp1 = q.idp1;
  if constexpr (kMutants) {
    if (q.mutant == 1) {
      idp = -q.idp;
      idp1 = -q.idp1;
    }
  }
  const int32_t idm = q.idm, idm1 = q.idm1;
  const int32_t sa_row0 = cg.sa_row0;
  const real a1 = q.awg[0], a2 = q.awg[1], a3 = q.awg[2], a4 = q.awg[3];
  const real a5 = q.awg[4], a6 = q.awg[5], a7 = q.awg[6], a8 = q.awg[7];
  const real dal1 = q.dal1, dal2 = q.dal2, dal3 = q.dal3, pq2 = q.pquad2;
  const real* const af11 = v->af11;
  const int32_t msc4mi = q.msc4mi;
  const int32_t nsa = cg.sa_rows * sa_n;

  lane.for_bins(nsa, [=](int32_t i) {
    const int32_t r = i / sa_n;
    const int32_t cc = i - r * sa_n;
    const int32_t is = sa_row0 + r;
    const int32_t id = sa_c0 + cc;
    real s1 = real(0), s2 = real(0);
    if (is >= 1) {
      auto U = [=](int32_t rr, int32_t col) -> real { return ue[(rr - islow) * ue_n + (col - ue_c0)]; };
      const real e00 = U(is, id);
      if constexpr (FpProfile::is_prod) {
        if (e00 == real(0)) {
          sa1[r * sa_n + cc] = real(0);
          sa2[r * sa_n + cc] = real(0);
          return;
        }
      }
      const real ep1 = a1 * U(is + isp1, id + idp1) + a2 * U(is + isp1, id + idp) + a3 * U(is + isp, id + idp1) + a4 * U(is + isp, id + idp);
      const real em1 = a5 * U(is + ism1, id - idm1) + a6 * U(is + ism1, id - idm) + a7 * U(is + ism, id - idm1) + a8 * U(is + ism, id - idm);
      const real ep2 = a1 * U(is + isp1, id - idp1) + a2 * U(is + isp1, id - idp) + a3 * U(is + isp, id - idp1) + a4 * U(is + isp, id - idp);
      const real em2 = a5 * U(is + ism1, id + idm1) + a6 * U(is + ism1, id + idm) + a7 * U(is + ism, id + idm1) + a8 * U(is + ism, id + idm);
      const real factor = cons * ldg_ro(&af11[is - msc4mi]) * e00;
      if constexpr (FpProfile::is_prod) {
        const real fpq = factor * pq2;
        s1 = fpq * (e00 * (ep1 * dal1 + em1 * dal2) - ep1 * em1 * dal3);
        s2 = fpq * (e00 * (ep2 * dal1 + em2 * dal2) - ep2 * em2 * dal3);
      } else {
        const real sa1a = e00 * (ep1 * dal1 + em1 * dal2) * pq2;
        const real sa1b = sa1a - ep1 * em1 * dal3 * pq2;
        const real sa2a = e00 * (ep2 * dal1 + em2 * dal2) * pq2;
        const real sa2b = sa2a - ep2 * em2 * dal3 * pq2;
        s1 = factor * sa1b;
        s2 = factor * sa2b;
      }
    }
    sa1[r * sa_n + cc] = s1;
    sa2[r * sa_n + cc] = s2;
  });

  if (lead) {
    scal[kFS_Snl2Active] = real(1);
    m1f_store_i32(scal + kFS_Snl2SaRow0, sa_row0);
    m1f_store_i32(scal + kFS_Snl2SaStride, sa_n);
    m1f_store_i32(scal + kFS_Snl2SaC0, sa_c0);
    m1f_store_i32(scal + kFS_Snl2Idp, idp);
    m1f_store_i32(scal + kFS_Snl2Idp1, idp1);
    m1f_store_i32(scal + kFS_Snl2Off1, off_sa1);
    m1f_store_i32(scal + kFS_Snl2Off2, off_sa2);
    lane.count_add_u64(cs.counters, kM1CntSnl2Tasks, 1ull);
  }
  lane.barrier();
}

// ---- Helper 5a: Phase 3b-SOURCE (zero-div is-inner SOURCE -> SMEM s_p0=s_ra, s_p1=s_da) ----
// Exact same (dk, is) mapping as run_action -> ZERO barrier between run_source and run_action!
// Layout [dk * msc + is] keeps all 1D spectral tables coalesced, all direction predicates warp-uniform, & 0 bank conflicts!
template <class LayoutPolicy, class FpProfile, bool kMutants, bool kHasDia, class Lane, bool kIsKomen = false>
SWG_FN void run_source(const M1PosFastViews* __restrict__ v, int32_t slot, int32_t itask, const real* w, real* smem) {
  Lane lane;
  const int64_t d_tk = static_cast<int64_t>(slot) * v->depth_task_stride;
  const int64_t d_pt = static_cast<int64_t>(slot) * v->depth_pt_stride;
  const TTaskGeom& g = v->geom[d_tk + itask];
  const TTaskState& st = v->tstate[d_tk + itask];
  M1PosCaseState& cs = v->cases[slot];
  const M1PosParams& mp = cs.mp;
  const int32_t mdc = v->mdc, msc = v->msc, nb = v->nbins;
  const int64_t np = v->npoint;
  const int64_t kown = ldg_ro(&g.k[0]) - 1;
  const int64_t dkown = d_pt + kown;
  const int32_t idcmin = ldg_ro(&st.idcmin), idcmax = ldg_ro(&st.idcmax);
  const int32_t ndir = idcmax - idcmin + 1;
  const int32_t id0 = t_wrap(idcmin, mdc) - 1;
  const BinView<const real, LayoutPolicy> own_c{v->ac2 + (static_cast<int64_t>(slot) * np + kown) * nb, mdc, msc};

  const real* const scal = smem;
  const int32_t tile = v->smem_ndir * msc;
  real* const s_p0 = smem + v->smem_hdr_reals;  // output: s_ra (was s_E, dead)
  real* const s_p1 = s_p0 + tile;               // input: s_san -> output: s_da (safe in-place per bin!)
  const real* const s_tri_san = s_p1;
  const real* const s_tri_sap = s_p1 + tile;

  const bool wcap_on = (scal[kFS_WcapOn] != real(0));
  const int32_t triad_kind = static_cast<int32_t>(scal[kFS_TriadKind]);
  const bool snl2_on = kHasDia && (scal[kFS_Snl2Active] != real(0));
  const int32_t iwind = mp.iwind;
  if constexpr (kIsKomen) {
    if (lane.leader() && iwind == 3 && v->wpt) lane.count_add_u64(cs.counters, kM1CntSwind3, 1ull);
  }

  uint32_t src_cnt[2] = {0u, 0u};  // [0]=nonfinite, [1]=snl2_floor
  const int32_t sec_bins = ndir * msc;

  lane.for_bins(sec_bins, [&](int32_t sb) {
    const int32_t dk = sb / msc;
    const int32_t is = sb - dk * msc;
    int32_t id = id0 + dk;
    if (id >= mdc) id -= mdc;
    const int32_t idx = dk * msc + is;

    const real ac2cen = own_c(id, is);
    const real sig_is = ldg_ro(&v->spcsig[is]);
    real s_ra = real(0), s_da = real(0);

    // 1. SBOT (IBOT=1)
    if (mp.ibot >= 1 && v->sbot) {
      const SbotEntry e = v->sbot[dkown * msc + is];
      if (e.on) {
        // IBOT 2/3: FACB = CFBOT * (SPCSIG/SINH(KD))**2 (swancom2.ftn:520), non-contracted product
        real f = mp.ibot >= 2 ? math::detail::mul_f(scal[kFS_Cfbot], e.facb) : e.facb;
        if constexpr (kMutants) {
          if (mp.mutant == kM1MutSbotCoef) f = f * real(1.00000095367431640625);
        }
        s_da = s_da + f;
      }
    }

    // 2. SSURF (ISURF=1)
    if (mp.isurf >= 1) {
      const double t1 = m1f_load_f64(scal + kFS_SurfT1Lo);
      const double t2 = m1f_load_f64(scal + kFS_SurfT2Lo);
      s_da = s_da + static_cast<real>(t2);
      if constexpr (FpProfile::is_prod) {
        s_ra = s_ra + static_cast<real>(t1) * ac2cen;
      } else {
        if (t1 != 0.0) s_ra = s_ra + static_cast<real>(t1 * static_cast<double>(ac2cen));
      }
    }

    // 3. WIND (kIsKomen: IWIND=3 SWIND3 or IWIND=2 WNDPAR; WESTH: IWIND=5 SWIND5 or IWIND=2 WNDPAR)
    if constexpr (kIsKomen) {
      if (iwind == 3 && v->wpt) {
        // SWAN 41.51 swancom3.ftn:2066-2095 SWIND3 (AICELOC=0, IDRAG=1 Wu, PWIND(31)=0)
        const int64_t f_pt_off = static_cast<int64_t>(slot) * v->forcing_pt_stride;
        const M1PosWPoint* const wpt = v->wpt + f_pt_off + kown;
        if (w_in_range(id, ldg_ro(&wpt->idwmin), ldg_ro(&wpt->idwmax), mdc)) {
          const real temp1 = math::detail::mul_f(real(0.25f), mp.pwind9);
          real fac28 = real(28.0f);
          if constexpr (kMutants) {
            if (mp.mutant == kM1MutSwind3) fac28 = math::detail::mul_f(fac28, real(1.0001f));
          }
          const real temp2 = math::detail::mul_f(fac28, scal[kFS_Ufric]);
          const real cinv = math::detail::div_f(ldg_ro(&v->kwave[dkown * msc + is]), sig_is);
          const real temp3 = math::detail::mul_f(temp2, cinv);
          const real cosdif = math::detail::add_f(
              math::detail::mul_f(ldg_ro(&v->ecos[id]), ldg_ro(&wpt->ctw)),
              math::detail::mul_f(ldg_ro(&v->esin[id]), ldg_ro(&wpt->stw)));
          const real s0 = math::detail::mul_f(temp1, math::detail::sub_f(math::detail::mul_f(temp3, cosdif), real(1.0f)));
          const real pr = math::detail::mul_f(s0, sig_is);
          const real swineb = pr > real(0.0f) ? pr : real(0.0f);
          s_ra = math::detail::add_f(s_ra, math::detail::mul_f(swineb, ac2cen));
        }
      } else if (iwind == 2 && v->wpt) {
        const int64_t f_pt_off = static_cast<int64_t>(slot) * v->forcing_pt_stride;
        const M1PosWPoint* const wpt = v->wpt + f_pt_off + kown;
        const real cosdif = ldg_ro(&v->ecos[id]) * ldg_ro(&wpt->ctw) + ldg_ro(&v->esin[id]) * ldg_ro(&wpt->stw);
        real alimw = real(0);
        bool groww = false;
        if (w_in_range(id, ldg_ro(&wpt->idwmin), ldg_ro(&wpt->idwmax), mdc)) {
          const real* const dirdis = v->dirdis ? (v->dirdis + (f_pt_off + kown) * mdc) : nullptr;
          const real dd = (mp.dirdis_pow != 0 && dirdis) ? ldg_ro(&dirdis[id]) : (real(2) / mp.pi) * (cosdif * cosdif);
          alimw = smem[kFS_Count + msc + is] * dd;
          groww = ac2cen <= alimw;
        }
        const real twopi = real(2) * mp.pi;
        const real facta = mp.pwind1 * mp.pi * (mp.pwind9 * mp.pwind9) * (mp.pwind11 * mp.pwind11) / (mp.grav * mp.grav);
        const WndparBin r = wndpar_bin(groww, ac2cen, alimw, cosdif, sig_is, ldg_ro(&wpt->sigpkd), ldg_ro(&wpt->wind10[mp.wvar]),
                                       ldg_ro(&v->kwave[dkown * msc + is]), facta, twopi, mp.pwind2, mp.pwind3, mp.pwind4, mp.pwind9, mp.grav);
        s_ra = s_ra + r.exp_;
        s_da = s_da + r.imp_;
      }
    } else {
    if (iwind == 5 && v->wpt) {
      const int64_t f_pt_off = static_cast<int64_t>(slot) * v->forcing_pt_stride;
      const M1PosWPoint* const wpt = v->wpt + f_pt_off + kown;
      if (w_in_range(id, ldg_ro(&wpt->idwmin), ldg_ro(&wpt->idwmax), mdc)) {
        const real cosdif = ldg_ro(&v->ecos[id]) * ldg_ro(&wpt->ctw) + ldg_ro(&v->esin[id]) * ldg_ro(&wpt->stw);
        const real t3 = swind5_temp3(scal[kFS_Ufric], ldg_ro(&v->kwave[dkown * msc + is]), sig_is, mp.iwcap);
        const real swineb = swind5_swineb(t3, cosdif, sig_is, mp.iwcap);
        s_ra = s_ra + swineb * ac2cen;
      }
    } else if (iwind == 2 && v->wpt) {
      const int64_t f_pt_off = static_cast<int64_t>(slot) * v->forcing_pt_stride;
      const M1PosWPoint* const wpt = v->wpt + f_pt_off + kown;
      const real cosdif = ldg_ro(&v->ecos[id]) * ldg_ro(&wpt->ctw) + ldg_ro(&v->esin[id]) * ldg_ro(&wpt->stw);
      real alimw = real(0);
      bool groww = false;
      if (w_in_range(id, ldg_ro(&wpt->idwmin), ldg_ro(&wpt->idwmax), mdc)) {
        const real* const dirdis = v->dirdis ? (v->dirdis + (f_pt_off + kown) * mdc) : nullptr;
        const real dd = (mp.dirdis_pow != 0 && dirdis) ? ldg_ro(&dirdis[id]) : (real(2) / mp.pi) * (cosdif * cosdif);
        alimw = smem[kFS_Count + msc + is] * dd;
        groww = ac2cen <= alimw;
      }
      const real twopi = real(2) * mp.pi;
      const real facta = mp.pwind1 * mp.pi * (mp.pwind9 * mp.pwind9) * (mp.pwind11 * mp.pwind11) / (mp.grav * mp.grav);
      const WndparBin r = wndpar_bin(groww, ac2cen, alimw, cosdif, sig_is, ldg_ro(&wpt->sigpkd), ldg_ro(&wpt->wind10[mp.wvar]),
                                     ldg_ro(&v->kwave[dkown * msc + is]), facta, twopi, mp.pwind2, mp.pwind3, mp.pwind4, mp.pwind9, mp.grav);
      s_ra = s_ra + r.exp_;
      s_da = s_da + r.imp_;
    }
    }  // else (!kIsKomen)

    // 4. SWCAP (IWCAP=7 or IWCAP=1)
    if (wcap_on) s_da = s_da + smem[kFS_Count + is];

    // 5. TRIADS (DCTA in SMEM s_tri_san/s_tri_sap; or LTA in worker slot)
    if (triad_kind == 2) {
      const real bcg = scal[kFS_DctaBeta] * ldg_ro(&v->cgo[dkown * msc + is]);
      const real san_v = s_tri_san[idx];
      const real sap_v = s_tri_sap[idx];
      s_ra = s_ra + bcg * sap_v;
      if constexpr (FpProfile::is_prod) {
        s_da = s_da + m1f_prod_div(bcg * san_v, gt_sel(real(1.e-18), ac2cen));
      } else {
        s_da = s_da + bcg * san_v / gt_sel(real(1.e-18), ac2cen);
      }
    } else if (triad_kind == 1) {
      LtaPrepared lp;
      lp.sa = w + v->lta_buf_off;
      lp.sa3 = lp.sa + static_cast<int64_t>(mdc) * mp.triad.lta_rows;
      lp.active = true;
      real r0t = real(0), r1t = real(0);
      lta_bin(mp.triad, lp, mdc, id, is, sig_is, ldg_ro(&v->cgo[dkown * msc + is]), ac2cen, s_ra, s_da, r0t, r1t);
    }

    // 6. SWSNL2 (DIA — compiled ONLY in kSmemDia!; branchless plain coherent loads on sa1/sa2!)
    if constexpr (kHasDia) {
      if (snl2_on) {
        const Snl2Const& q = mp.snl2;
        const int32_t sa_row0 = m1f_load_i32(scal + kFS_Snl2SaRow0);
        const int32_t sa_n = m1f_load_i32(scal + kFS_Snl2SaStride);
        const int32_t sa_c0 = m1f_load_i32(scal + kFS_Snl2SaC0);
        const int32_t snl_idp = m1f_load_i32(scal + kFS_Snl2Idp);
        const int32_t snl_idp1 = m1f_load_i32(scal + kFS_Snl2Idp1);
        const real* const sa1 = w + v->nl_tmp_off + m1f_load_i32(scal + kFS_Snl2Off1);
        const real* const sa2 = w + v->nl_tmp_off + m1f_load_i32(scal + kFS_Snl2Off2);
        const int32_t I = is + 1;
        const int32_t J = idcmin + dk;
        auto S1 = [&](int32_t r, int32_t col) -> real { return sa1[(r - sa_row0) * sa_n + (col - sa_c0)]; };
        auto S2 = [&](int32_t r, int32_t col) -> real { return sa2[(r - sa_row0) * sa_n + (col - sa_c0)]; };
        const real sfnl = -real(2) * (S1(I, J) + S2(I, J)) + q.awg[0] * (S1(I - q.isp1, J - snl_idp1) + S2(I - q.isp1, J + snl_idp1)) +
                          q.awg[1] * (S1(I - q.isp1, J - snl_idp) + S2(I - q.isp1, J + snl_idp)) +
                          q.awg[2] * (S1(I - q.isp, J - snl_idp1) + S2(I - q.isp, J + snl_idp1)) +
                          q.awg[3] * (S1(I - q.isp, J - snl_idp) + S2(I - q.isp, J + snl_idp)) +
                          q.awg[4] * (S1(I - q.ism1, J + q.idm1) + S2(I - q.ism1, J - q.idm1)) +
                          q.awg[5] * (S1(I - q.ism1, J + q.idm) + S2(I - q.ism1, J - q.idm)) +
                          q.awg[6] * (S1(I - q.ism, J + q.idm1) + S2(I - q.ism, J - q.idm1)) +
                          q.awg[7] * (S1(I - q.ism, J + q.idm) + S2(I - q.ism, J - q.idm));
        const real sigpi = sig_is * q.jacobi;
        if (sfnl > real(0)) {
          if constexpr (FpProfile::is_prod) {
            s_ra = s_ra + m1f_prod_div(sfnl, sigpi);
          } else {
            s_ra = s_ra + sfnl / sigpi;
          }
        } else {
          const real x = ac2cen * sigpi;
          if (x < real(1.e-18)) ++src_cnt[1];
          if constexpr (FpProfile::is_prod) {
            s_da = s_da - m1f_prod_div(sfnl, gt_sel(x, real(1.e-18)));
          } else {
            s_da = s_da - sfnl / gt_sel(x, real(1.e-18));
          }
        }
      }
    }

    if (!m1f_finite(s_ra) || !m1f_finite(s_da)) ++src_cnt[0];
    s_p0[idx] = s_ra;
    s_p1[idx] = s_da;
  });

  static constexpr int32_t kSrcIds[2] = {kM1CntNonFinite, kM1CntSnl2Floor};
  lane.flush_counts_and_diag(cs.counters, kSrcIds, src_cnt, &cs.first_diag_packed, kNoDiagPacked, kNoDiagPacked);
}

// ---- Helper 5a-XNL: Phase 3b-SOURCE for kSmemMemnl4 (ADR-0008 FILNL3-only, ZERO DIA code/regs!) ----
// Reads generation-tagged XnlMemnl4View via swg::xnl_filnl3_bin_update (frozen m1pos_xnl_contract.h).
// Leaves run_source (kSmemDia / kSmemNoDia) 100% untouched -> 0 register, SMEM, or numerical impact on IQUAD=0/2!
template <class LayoutPolicy, class FpProfile, bool kMutants, class Lane>
SWG_FN void run_source_memnl4(const M1PosFastViews* __restrict__ v, int32_t slot, int32_t itask, const real* w,
                              real* smem) {
  Lane lane;
  const int64_t d_tk = static_cast<int64_t>(slot) * v->depth_task_stride;
  const int64_t d_pt = static_cast<int64_t>(slot) * v->depth_pt_stride;
  const TTaskGeom& g = v->geom[d_tk + itask];
  const TTaskState& st = v->tstate[d_tk + itask];
  M1PosCaseState& cs = v->cases[slot];
  const M1PosParams& mp = cs.mp;
  const int32_t mdc = v->mdc, msc = v->msc, nb = v->nbins;
  const int64_t np = v->npoint;
  const int64_t kown = ldg_ro(&g.k[0]) - 1;
  const int64_t dkown = d_pt + kown;
  const int32_t idcmin = ldg_ro(&st.idcmin), idcmax = ldg_ro(&st.idcmax);
  const int32_t ndir = idcmax - idcmin + 1;
  const int32_t id0 = t_wrap(idcmin, mdc) - 1;
  const BinView<const real, LayoutPolicy> own_c{v->ac2 + (static_cast<int64_t>(slot) * np + kown) * nb, mdc, msc};

  const real* const scal = smem;
  const int32_t tile = v->smem_ndir * msc;
  real* const s_p0 = smem + v->smem_hdr_reals;  // output: s_ra
  real* const s_p1 = s_p0 + tile;               // input: s_san -> output: s_da
  const real* const s_tri_san = s_p1;
  const real* const s_tri_sap = s_p1 + tile;

  const bool wcap_on = (scal[kFS_WcapOn] != real(0));
  const int32_t triad_kind = static_cast<int32_t>(scal[kFS_TriadKind]);
  const int32_t iwind = mp.iwind;
  const bool want_xnl = (mp.iquad == 51 || mp.iquad == 52 || mp.iquad == 53);
  const bool xnl_urs_ok = want_xnl && snl2_ursell_active(scal[kFS_Ursell], mp.triad.ptriad[2]);
  const bool bypass_gen = kMutants && (v->xnl_crown_mutant == phys::xnl::kXnlCrownMutStaleGen);
  const bool xnl_gen_ok = v->xnl_memnl4.active && (v->xnl_memnl4.memnl4 != nullptr) &&
                          (v->xnl_memnl4.generation == v->xnl_expected_gen);
  const bool must_be_hoisted =
      xnl_urs_ok && phys::xnl::xnl_should_recompute(ldg_ro(&cs.iter), v->sweep + 1, ldg_ro(&g.ix), ldg_ro(&g.iy),
                                                    mp.mxc, /*oned=*/false);
  const bool pt_gen_ok = (!must_be_hoisted) || (v->xnl_pt_gen == nullptr) ||
                         (ldg_ro(&v->xnl_pt_gen[static_cast<int64_t>(slot) * np + kown]) == v->xnl_expected_gen);
  const bool xnl_stale_err = xnl_urs_ok && !bypass_gen && (!xnl_gen_ok || !pt_gen_ok);
  const bool xnl_apply = xnl_urs_ok && !xnl_stale_err && (v->xnl_memnl4.memnl4 != nullptr);
  const real* const mem_pt =
      xnl_apply ? (v->xnl_memnl4.memnl4 + static_cast<int64_t>(slot) * v->xnl_memnl4.case_stride + kown * nb) : nullptr;

  if (lane.leader() && want_xnl) {
    if (!xnl_urs_ok) {
      lane.count_add_u64(cs.counters, kM1CntSnl2Skipped, 1ull);
    } else if (xnl_stale_err || !mem_pt) {
      lane.count_add_u64(cs.counters, kM1CntNlUncovered, 1ull);
    } else {
      lane.count_add_u64(cs.counters, kM1CntSnl2Tasks, 1ull);
    }
  }

  uint32_t src_cnt[2] = {0u, 0u};  // [0]=nonfinite, [1]=snl2_floor
  const int32_t sec_bins = ndir * msc;

  lane.for_bins(sec_bins, [&](int32_t sb) {
    const int32_t dk = sb / msc;
    const int32_t is = sb - dk * msc;
    int32_t id = id0 + dk;
    if (id >= mdc) id -= mdc;
    const int32_t idx = dk * msc + is;

    const real ac2cen = own_c(id, is);
    const real sig_is = ldg_ro(&v->spcsig[is]);
    real s_ra = real(0), s_da = real(0);

    // 1. SBOT (IBOT=1..3)
    if (mp.ibot >= 1 && v->sbot) {
      const SbotEntry e = v->sbot[dkown * msc + is];
      if (e.on) {
        real f = mp.ibot >= 2 ? math::detail::mul_f(scal[kFS_Cfbot], e.facb) : e.facb;
        if constexpr (kMutants) {
          if (mp.mutant == kM1MutSbotCoef) f = f * real(1.00000095367431640625);
        }
        s_da = s_da + f;
      }
    }

    // 2. SSURF (ISURF=1)
    if (mp.isurf >= 1) {
      const double t1 = m1f_load_f64(scal + kFS_SurfT1Lo);
      const double t2 = m1f_load_f64(scal + kFS_SurfT2Lo);
      s_da = s_da + static_cast<real>(t2);
      if constexpr (FpProfile::is_prod) {
        s_ra = s_ra + static_cast<real>(t1) * ac2cen;
      } else {
        if (t1 != 0.0) s_ra = s_ra + static_cast<real>(t1 * static_cast<double>(ac2cen));
      }
    }

    // 3. WIND (IWIND=5 SWIND5 or IWIND=2 WNDPAR)
    if (iwind == 5 && v->wpt) {
      const int64_t f_pt_off = static_cast<int64_t>(slot) * v->forcing_pt_stride;
      const M1PosWPoint* const wpt = v->wpt + f_pt_off + kown;
      if (w_in_range(id, ldg_ro(&wpt->idwmin), ldg_ro(&wpt->idwmax), mdc)) {
        const real cosdif = ldg_ro(&v->ecos[id]) * ldg_ro(&wpt->ctw) + ldg_ro(&v->esin[id]) * ldg_ro(&wpt->stw);
        const real t3 = swind5_temp3(scal[kFS_Ufric], ldg_ro(&v->kwave[dkown * msc + is]), sig_is, mp.iwcap);
        const real swineb = swind5_swineb(t3, cosdif, sig_is, mp.iwcap);
        s_ra = s_ra + swineb * ac2cen;
      }
    } else if (iwind == 2 && v->wpt) {
      const int64_t f_pt_off = static_cast<int64_t>(slot) * v->forcing_pt_stride;
      const M1PosWPoint* const wpt = v->wpt + f_pt_off + kown;
      const real cosdif = ldg_ro(&v->ecos[id]) * ldg_ro(&wpt->ctw) + ldg_ro(&v->esin[id]) * ldg_ro(&wpt->stw);
      real alimw = real(0);
      bool groww = false;
      if (w_in_range(id, ldg_ro(&wpt->idwmin), ldg_ro(&wpt->idwmax), mdc)) {
        const real* const dirdis = v->dirdis ? (v->dirdis + (f_pt_off + kown) * mdc) : nullptr;
        const real dd = (mp.dirdis_pow != 0 && dirdis) ? ldg_ro(&dirdis[id]) : (real(2) / mp.pi) * (cosdif * cosdif);
        alimw = smem[kFS_Count + msc + is] * dd;
        groww = ac2cen <= alimw;
      }
      const real twopi = real(2) * mp.pi;
      const real facta = mp.pwind1 * mp.pi * (mp.pwind9 * mp.pwind9) * (mp.pwind11 * mp.pwind11) / (mp.grav * mp.grav);
      const WndparBin r = wndpar_bin(groww, ac2cen, alimw, cosdif, sig_is, ldg_ro(&wpt->sigpkd), ldg_ro(&wpt->wind10[mp.wvar]),
                                     ldg_ro(&v->kwave[dkown * msc + is]), facta, twopi, mp.pwind2, mp.pwind3, mp.pwind4, mp.pwind9, mp.grav);
      s_ra = s_ra + r.exp_;
      s_da = s_da + r.imp_;
    }

    // 4. SWCAP (IWCAP=7)
    if (wcap_on) s_da = s_da + smem[kFS_Count + is];

    // 5. TRIADS (DCTA in SMEM s_tri_san/s_tri_sap; or LTA in worker slot)
    if (triad_kind == 2) {
      const real bcg = scal[kFS_DctaBeta] * ldg_ro(&v->cgo[dkown * msc + is]);
      const real san_v = s_tri_san[idx];
      const real sap_v = s_tri_sap[idx];
      s_ra = s_ra + bcg * sap_v;
      if constexpr (FpProfile::is_prod) {
        s_da = s_da + m1f_prod_div(bcg * san_v, gt_sel(real(1.e-18), ac2cen));
      } else {
        s_da = s_da + bcg * san_v / gt_sel(real(1.e-18), ac2cen);
      }
    } else if (triad_kind == 1) {
      LtaPrepared lp;
      lp.sa = w + v->lta_buf_off;
      lp.sa3 = lp.sa + static_cast<int64_t>(mdc) * mp.triad.lta_rows;
      lp.active = true;
      real r0t = real(0), r1t = real(0);
      lta_bin(mp.triad, lp, mdc, id, is, sig_is, ldg_ro(&v->cgo[dkown * msc + is]), ac2cen, s_ra, s_da, r0t, r1t);
    }

    // 6. ADR-0008 Hoisted XNL FILNL3 (SWAN 41.51 swancom4.ftn:2774-2780; frozen m1pos_xnl_contract.h)
    if (mem_pt) {
      const real mv = ldg_ro(&mem_pt[is * mdc + id]);
      if (mv <= real(0) && ac2cen < real(1.e-18)) ++src_cnt[1];
      if constexpr (kMutants) {
        if (v->xnl_crown_mutant == phys::xnl::kXnlMutFilnl3DropDiag) {
          real da_drop = s_da;
          swg::xnl_filnl3_bin_update(mv, ac2cen, &s_ra, &da_drop, nullptr, nullptr);
        } else {
          swg::xnl_filnl3_bin_update(mv, ac2cen, &s_ra, &s_da, nullptr, nullptr);
        }
      } else {
        swg::xnl_filnl3_bin_update(mv, ac2cen, &s_ra, &s_da, nullptr, nullptr);
      }
    }

    if (!m1f_finite(s_ra) || !m1f_finite(s_da)) ++src_cnt[0];
    s_p0[idx] = s_ra;
    s_p1[idx] = s_da;
  });

  static constexpr int32_t kSrcIds[2] = {kM1CntNonFinite, kM1CntSnl2Floor};
  lane.flush_counts_and_diag(cs.counters, kSrcIds, src_cnt, &cs.first_diag_packed, kNoDiagPacked, kNoDiagPacked);
}

// ---- Helper 5b1: Phase 3b-xy (zero-div is-inner ACTION STRSXY -> s_p0 += fxy2, s_p1 += fxy1) ----
// Matches run_source (dk, is) mapping identically -> ZERO barrier before, warp-uniform id/ecos/esin, 0 SMEM bank conflicts!
template <class LayoutPolicy, class FpProfile, bool kMutants, class Lane>
SWG_FN void run_action(const M1PosFastViews* __restrict__ v, int32_t slot, int32_t itask, real* smem) {
  Lane lane;
  const int64_t d_tk = static_cast<int64_t>(slot) * v->depth_task_stride;
  const int64_t d_pt = static_cast<int64_t>(slot) * v->depth_pt_stride;
  const TTaskGeom& g = v->geom[d_tk + itask];
  const TTaskState& st = v->tstate[d_tk + itask];
  M1PosCaseState& cs = v->cases[slot];
  const TParams& p = cs.params;
  const M1PosParams& mp = cs.mp;
  const int32_t mdc = v->mdc, msc = v->msc, nb = v->nbins;
  const int64_t np = v->npoint;
  const int64_t kown = ldg_ro(&g.k[0]) - 1;
  const int64_t dkown = d_pt + kown;
  const real* const base = v->ac2 + static_cast<int64_t>(slot) * np * nb;
  const int32_t st_flags = ldg_ro(&st.flags);
  const bool sordup = (st_flags & kTSordup) != 0;
  const bool kspher = (mp.kspher != 0);
  const bool omit_cl = kMutants && (mp.mutant == kM1MutCoslatOmit);
  const int32_t nstatc = ldg_ro(&p.nstatc);
  if (lane.leader() && nstatc == 1) lane.count_add_u64(cs.counters, kM1CntNstatTime, 1ull);
  const int32_t idcmin = ldg_ro(&st.idcmin), idcmax = ldg_ro(&st.idcmax);
  const int32_t ndir = idcmax - idcmin + 1;
  const int32_t id0 = t_wrap(idcmin, mdc) - 1;
  const int32_t tile = v->smem_ndir * msc;
  real* const s_p = smem + v->smem_hdr_reals;
  const real rdx0 = ldg_ro(&g.rdx[0]), rdx1 = ldg_ro(&g.rdx[1]);
  const real rdy0 = ldg_ro(&g.rdy[0]), rdy1 = ldg_ro(&g.rdy[1]);

  const int32_t sec_bins = ndir * msc;
  lane.for_bins(sec_bins, [&](int32_t sb) {
    const int32_t dk = sb / msc;
    const int32_t is = sb - dk * msc;
    int32_t id = id0 + dk;
    if (id >= mdc) id -= mdc;
    const int32_t idx = dk * msc + is;

    const real ec = ldg_ro(&v->ecos[id]), es = ldg_ro(&v->esin[id]);
    const real cg1_is = ldg_ro(&v->cgo[dkown * msc + is]);
    const real cax1 = cg1_is * ec, cay1 = cg1_is * es;
    const int64_t bo = static_cast<int64_t>(LayoutPolicy::off(id, is, mdc, msc));
    const real* const base_bo = base + bo;

    auto load_nb = [&](int32_t gi, real& a_o, real& cax_o, real& cay_o, int64_t& km_o) {
      km_o = static_cast<int64_t>(ldg_ro(&g.k[gi]) - 1);
      a_o = base_bo[km_o * nb];
      const real cgi = ldg_ro(&v->cgo[(d_pt + km_o) * msc + is]);
      cax_o = cgi * ec;
      cay_o = cgi * es;
    };

    real fxy1, fxy2;
    if (sordup) {
      const real xmu1 = rdx0 * cax1 + rdy0 * cay1, ymu1 = rdx1 * cax1 + rdy1 * cay1;
      const bool y_gt_x = (ymu1 > xmu1);
      fxy1 = y_gt_x ? (real(1.5) * xmu1 + real(1.5) * ymu1) : (real(1.5) * ymu1 + real(1.5) * xmu1);
      if (kspher) {
        real sx, sy, ai, caxi, cayi;
        int64_t km;
        load_nb(1, ai, caxi, cayi, km);
        sx = ai * caxi * rdx0 * real(2.0);
        sy = omit_cl ? (ai * cayi * rdy0 * real(2.0)) : (ai * cayi * rdy0 * ldg_ro(&v->coslat[km]) * real(2.0));
        load_nb(5, ai, caxi, cayi, km);
        sx = sx - ai * caxi * rdx0 * real(0.5);
        sy = sy - (omit_cl ? (ai * cayi * rdy0 * real(0.5)) : (ai * cayi * rdy0 * ldg_ro(&v->coslat[km]) * real(0.5)));
        load_nb(2, ai, caxi, cayi, km);
        sx = sx + ai * caxi * rdx1 * real(2.0);
        sy = sy + (omit_cl ? (ai * cayi * rdy1 * real(2.0)) : (ai * cayi * rdy1 * ldg_ro(&v->coslat[km]) * real(2.0)));
        load_nb(6, ai, caxi, cayi, km);
        sx = sx - ai * caxi * rdx1 * real(0.5);
        sy = sy - (omit_cl ? (ai * cayi * rdy1 * real(0.5)) : (ai * cayi * rdy1 * ldg_ro(&v->coslat[km]) * real(0.5)));
        if constexpr (FpProfile::is_prod) {
          fxy2 = omit_cl ? (sx + sy) : (sx + sy * m1f_prod_rcp(ldg_ro(&v->coslat[kown])));
        } else {
          fxy2 = omit_cl ? (sx + sy) : (sx + sy / ldg_ro(&v->coslat[kown]));
        }
      } else {
        real ai, caxi, cayi;
        int64_t km;
        if (y_gt_x) {
          load_nb(1, ai, caxi, cayi, km);
          fxy2 = ai * real(2.0) * (rdx0 * caxi + rdy0 * cayi);
          load_nb(5, ai, caxi, cayi, km);
          fxy2 = fxy2 - ai * real(0.5) * (rdx0 * caxi + rdy0 * cayi);
          load_nb(2, ai, caxi, cayi, km);
          fxy2 = fxy2 + ai * real(2.0) * (rdx1 * caxi + rdy1 * cayi);
          load_nb(6, ai, caxi, cayi, km);
          fxy2 = fxy2 - ai * real(0.5) * (rdx1 * caxi + rdy1 * cayi);
        } else {
          load_nb(2, ai, caxi, cayi, km);
          fxy2 = ai * real(2.0) * (rdx1 * caxi + rdy1 * cayi);
          load_nb(6, ai, caxi, cayi, km);
          fxy2 = fxy2 - ai * real(0.5) * (rdx1 * caxi + rdy1 * cayi);
          load_nb(1, ai, caxi, cayi, km);
          fxy2 = fxy2 + ai * real(2.0) * (rdx0 * caxi + rdy0 * cayi);
          load_nb(5, ai, caxi, cayi, km);
          fxy2 = fxy2 - ai * real(0.5) * (rdx0 * caxi + rdy0 * cayi);
        }
      }
    } else {
      fxy1 = (rdx0 + rdx1) * cax1 + (rdy0 + rdy1) * cay1;
      real a2, cax2, cay2, a3, cax3, cay3;
      int64_t k2m, k3m;
      load_nb(1, a2, cax2, cay2, k2m);
      load_nb(2, a3, cax3, cay3, k3m);
      if (kspher) {
        fxy2 = sph_bsbt_fxy2(rdx0, rdx1, rdy0, rdy1, cax2, cay2, a2, cax3, cay3, a3, ldg_ro(&v->coslat[kown]), ldg_ro(&v->coslat[k2m]),
                             ldg_ro(&v->coslat[k3m]), omit_cl);
      } else {
        fxy2 = rdx0 * cax2 * a2 + rdx1 * cax3 * a3 + rdy0 * cay2 * a2 + rdy1 * cay3 * a3;
      }
    }
    if constexpr (kMutants) {
      if (mp.mutant == kM1MutBsbtCoef) fxy1 = fxy1 * real(1.0000002384185791);
    }
    if (nstatc == 1) {
      // SWAN 41.51 swancom5.ftn:2177-2184 STRSXY: DOUBLE RDTIM site, ITERMX==1 reads AC2 else AC1
      const int32_t itermx = ldg_ro(&mp.itermx);
      double rdtim = ldg_ro(&p.rdtim);
      if constexpr (kMutants) {
        if (mp.mutant == kM1MutNstatRdtim) rdtim = 0.0;
      }
      const real acold =
          (itermx == 1) ? base_bo[kown * nb] : ldg_ro(&v->ac1[(static_cast<int64_t>(slot) * np + kown) * nb + bo]);
      s_p[idx] = static_cast<real>(static_cast<double>(s_p[idx] + fxy2) + static_cast<double>(acold) * rdtim);
      s_p[tile + idx] = static_cast<real>(static_cast<double>(s_p[tile + idx] + fxy1) + rdtim);
    } else {
      s_p[idx] = s_p[idx] + fxy2;
      s_p[tile + idx] = s_p[tile + idx] + fxy1;
    }
  });
  if constexpr (!Lane::is_block) lane.barrier();
}

// Single-source SANDL (PROPSC=3, SWAN 41.51 swancom5.ftn:2916-3021) FXY1/FXY2 evaluation for one spectral bin.
// Loads one stencil neighbor at a time (exact SWAN 2-statement order) to keep peak SMEM registers <= 96 on sm_61!
template <bool kMutants>
SWG_FN void m1pos_sandl_fxy(const TTaskGeom& g, const M1PosSlTask& sl, const real* ac2_bo, const real* ac1_bo, const real* cgo,
                            const real* cgo1, const real* coslat, int32_t msc, int32_t nb, int32_t is, real ec, real es, real rdx0,
                            real rdx1, real rdy0, real rdy1, bool kspher, bool omit_cl, real wavage, real ddir, int32_t mutant,
                            real& fxy1, real& fxy2) {
  auto cg_at = [&](const real* tbl, int64_t km) -> real { return ldg_ro(&tbl[km * msc + is]); };
  auto gk = [&](int32_t i) -> int64_t { return static_cast<int64_t>(ldg_ro(&g.k[i]) - 1); };
  auto sk = [&](int32_t i) -> int64_t { return static_cast<int64_t>(ldg_ro(&sl.k[i]) - 1); };
  auto cl = [&](int64_t km) -> real { return omit_cl ? real(1) : ldg_ro(&coslat[km]); };

  const int64_t k1 = gk(0);
  const real cg1_is = cg_at(cgo, k1);
  // SWAN 41.51 swancom5.ftn:2940-2941 SANDL (literal 0.83333 REAL*4)
  fxy1 = real(0.83333) * (rdx0 + rdx1) * (cg1_is * ec) + real(0.83333) * (rdy0 + rdy1) * (cg1_is * es);

  if (!kspher) {
    // SWAN 41.51 swancom5.ftn:2950-2971 SANDL Cartesian (exact 2-statement grouping, streaming neighbors)
    auto add_new = [&](int64_t km, real w_c, real rx, real ry, real& acc) {
      const real cg = cg_at(cgo, km), a = ac2_bo[km * nb];
      acc = acc + w_c * rx * (cg * ec) * a;
      acc = acc + w_c * ry * (cg * es) * a;
    };
    fxy2 = real(0);
    {
      const int64_t k2 = gk(1);
      const real cg = cg_at(cgo, k2), a = ac2_bo[k2 * nb];
      fxy2 = real(1.25) * rdx0 * (cg * ec) * a;
      fxy2 = fxy2 + real(1.25) * rdy0 * (cg * es) * a;
    }
    add_new(gk(2), real(1.25), rdx1, rdy1, fxy2);
    add_new(gk(5), real(-0.5), rdx0, rdy0, fxy2);
    add_new(gk(6), real(-0.5), rdx1, rdy1, fxy2);
    add_new(sk(0), real(0.08333), rdx0, rdy0, fxy2);
    add_new(sk(1), real(0.08333), rdx1, rdy1, fxy2);

    real old_t = real(0);
    {
      const int64_t k2 = gk(1), k5 = gk(4);
      const real c2 = cg_at(cgo1, k2), o2 = ldg_ro(&ac1_bo[k2 * nb]);
      const real c5 = cg_at(cgo1, k5), o5 = ldg_ro(&ac1_bo[k5 * nb]);
      old_t = (real(0.25) * rdx0) * ((c2 * ec) * o2 - (c5 * ec) * o5);
      old_t = old_t + (real(0.25) * rdy0) * ((c2 * es) * o2 - (c5 * es) * o5);
    }
    {
      const int64_t k3 = gk(2), k4 = gk(3);
      const real c3 = cg_at(cgo1, k3), o3 = ldg_ro(&ac1_bo[k3 * nb]);
      const real c4 = cg_at(cgo1, k4), o4 = ldg_ro(&ac1_bo[k4 * nb]);
      old_t = old_t + (real(0.25) * rdx1) * ((c3 * ec) * o3 - (c4 * ec) * o4);
      old_t = old_t + (real(0.25) * rdy1) * ((c3 * es) * o3 - (c4 * es) * o4);
    }
    fxy2 = fxy2 + old_t;
  } else {
    // SWAN 41.51 swancom5.ftn:2975-2998 SANDL Spherical (streaming neighbors)
    auto x_new = [&](int64_t km, real w_c, real rx) -> real { return w_c * rx * (cg_at(cgo, km) * ec) * ac2_bo[km * nb]; };
    auto y_new = [&](int64_t km, real w_c, real ry) -> real {
      return w_c * ry * (cg_at(cgo, km) * es) * ac2_bo[km * nb] * cl(km);
    };
    fxy2 = x_new(gk(1), real(1.25), rdx0);
    fxy2 = fxy2 + x_new(gk(2), real(1.25), rdx1);
    fxy2 = fxy2 + x_new(gk(5), real(-0.5), rdx0);
    fxy2 = fxy2 + x_new(gk(6), real(-0.5), rdx1);
    fxy2 = fxy2 + x_new(sk(0), real(0.08333), rdx0);
    fxy2 = fxy2 + x_new(sk(1), real(0.08333), rdx1);
    {
      const int64_t k2 = gk(1), k5 = gk(4);
      fxy2 = fxy2 + (real(0.25) * rdx0) * ((cg_at(cgo1, k2) * ec) * ldg_ro(&ac1_bo[k2 * nb]) -
                                           (cg_at(cgo1, k5) * ec) * ldg_ro(&ac1_bo[k5 * nb]));
    }
    {
      const int64_t k3 = gk(2), k4 = gk(3);
      fxy2 = fxy2 + (real(0.25) * rdx1) * ((cg_at(cgo1, k3) * ec) * ldg_ro(&ac1_bo[k3 * nb]) -
                                           (cg_at(cgo1, k4) * ec) * ldg_ro(&ac1_bo[k4 * nb]));
    }
    real fy = y_new(gk(1), real(1.25), rdy0);
    fy = fy + y_new(gk(2), real(1.25), rdy1);
    fy = fy + y_new(gk(5), real(-0.5), rdy0);
    fy = fy + y_new(gk(6), real(-0.5), rdy1);
    fy = fy + y_new(sk(0), real(0.08333), rdy0);
    fy = fy + y_new(sk(1), real(0.08333), rdy1);
    {
      const int64_t k2 = gk(1), k5 = gk(4);
      fy = fy + (real(0.25) * rdy0) * ((cg_at(cgo1, k2) * es) * ldg_ro(&ac1_bo[k2 * nb]) * cl(k2) -
                                       (cg_at(cgo1, k5) * es) * ldg_ro(&ac1_bo[k5 * nb]) * cl(k5));
    }
    {
      const int64_t k3 = gk(2), k4 = gk(3);
      fy = fy + (real(0.25) * rdy1) * ((cg_at(cgo1, k3) * es) * ldg_ro(&ac1_bo[k3 * nb]) * cl(k3) -
                                       (cg_at(cgo1, k4) * es) * ldg_ro(&ac1_bo[k4 * nb]) * cl(k4));
    }
    fxy2 = fxy2 + (omit_cl ? fy : (fy / ldg_ro(&coslat[k1])));
  }

  if (wavage > real(0)) {
    // SWAN 41.51 swancom5.ftn:2916-2936, 3000-3017 SANDL anti-GSE diffusion
    real dcg;
    if (is == 0) dcg = std::fabs(ldg_ro(&cgo[k1 * msc + 1]) - cg1_is);
    else if (is == msc - 1) dcg = std::fabs(cg1_is - ldg_ro(&cgo[k1 * msc + (msc - 2)]));
    else dcg = real(0.5) * std::fabs(ldg_ro(&cgo[k1 * msc + (is + 1)]) - ldg_ro(&cgo[k1 * msc + (is - 1)]));
    const real dss = (dcg * dcg) * wavage / real(12.0);
    const real cgd = cg1_is * ddir;
    const real dnn = (cgd * cgd) * wavage / real(12.0);
    const real c2 = ec * ec, s2 = es * es, cs = ec * es;
    const real dxx = dss * c2 + dnn * s2;
    const real dyy = dss * s2 + dnn * c2;
    const real dxy = (dss - dnn) * cs;
    const real o1 = ldg_ro(&ac1_bo[k1 * nb]);
    const real d11 = ldg_ro(&ac1_bo[gk(4) * nb]) - real(2.0) * o1 + ldg_ro(&ac1_bo[gk(1) * nb]);
    const real d12 = real(0.25) * (ldg_ro(&ac1_bo[sk(4) * nb]) - ldg_ro(&ac1_bo[sk(3) * nb]) -
                                   ldg_ro(&ac1_bo[sk(5) * nb]) + ldg_ro(&ac1_bo[sk(2) * nb]));
    const real d22 = ldg_ro(&ac1_bo[gk(3) * nb]) - real(2.0) * o1 + ldg_ro(&ac1_bo[gk(2) * nb]);
    fxy2 = fxy2 + dxx * (rdx0 * rdx0 * d11 + real(2.0) * rdx0 * rdx1 * d12 + rdx1 * rdx1 * d22) +
           real(2.0) * dxy * (rdx0 * rdy0 * d11 + rdx1 * rdy1 * d22 + (rdx0 * rdy1 + rdx1 * rdy0) * d12) +
           dyy * (rdy0 * rdy0 * d11 + real(2.0) * rdy0 * rdy1 * d12 + rdy1 * rdy1 * d22);
  }
  if constexpr (kMutants) {
    if (mutant == kM1MutSandlCoef) fxy1 = fxy1 * real(1.00000095367431640625);
    if (mutant == kM1MutBsbtCoef) fxy1 = fxy1 * real(1.0000002384185791);
  } else {
    (void)mutant;
  }
}

// Lean STRSD + SOLPRE per bin (hoisted sector_mask_lo/hi passed from caller -> 2 loads/point instead of 26!).
template <class LayoutPolicy>
SWG_FN void eval_strsd_solpre_lean(const M1PosFastViews* __restrict__ v, const TTaskGeom& g, const TParams& p, const M1PosParams& mp,
                                   int32_t mdc, int32_t msc, int64_t dkown, int32_t id, int32_t is, int32_t id_prev, int32_t id_next,
                                   bool cadzero, bool dspher, const real* s_cttmp, uint64_t mask_lo, uint64_t mask_hi,
                                   BinView<const real, LayoutPolicy> own_c, real cg1_is, real ca_is, real cx_is, real cy_is, real& imatra,
                                   real& imatda, real& imatla, real& imatua, uint32_t& strsd_packed, uint64_t& ev_diag) {
  imatla = real(0);
  imatua = real(0);
  const real ac2cen = own_c(id, is);
  const real rdx0 = ldg_ro(&g.rdx[0]), rdx1 = ldg_ro(&g.rdx[1]);
  const real rdy0 = ldg_ro(&g.rdy[0]), rdy1 = ldg_ro(&g.rdy[1]);
  const real cgo11 = ldg_ro(&v->cgo[dkown * msc]);
  const bool bin_cur = m1f_sector_mask_bit(id, mask_lo, mask_hi, cgo11, v->ecos, v->esin, rdx0, rdx1, rdy0, rdy1);
  if (bin_cur) {
    const bool bin1 = (mp.fulcir || id > 0) && m1f_sector_mask_bit(id_prev, mask_lo, mask_hi, cgo11, v->ecos, v->esin, rdx0, rdx1, rdy0, rdy1);
    const bool bin3 = (mp.fulcir || id < mdc - 1) && m1f_sector_mask_bit(id_next, mask_lo, mask_hi, cgo11, v->ecos, v->esin, rdx0, rdx1, rdy0, rdy1);
    const real c2 = sph_cad(cadzero, ca_is, cx_is, cy_is, ldg_ro(&v->esin[id]), ldg_ro(&v->ecos[id]), cg1_is, dspher,
                            s_cttmp ? s_cttmp[id] : real(0));
    const real c1 = (mp.fulcir || id > 0)
                        ? sph_cad(cadzero, ca_is, cx_is, cy_is, ldg_ro(&v->esin[id_prev]), ldg_ro(&v->ecos[id_prev]), cg1_is, dspher,
                                  s_cttmp ? s_cttmp[id_prev] : real(0))
                        : c2;
    const real c3 = (mp.fulcir || id < mdc - 1)
                        ? sph_cad(cadzero, ca_is, cx_is, cy_is, ldg_ro(&v->esin[id_next]), ldg_ro(&v->ecos[id_next]), cg1_is, dspher,
                                  s_cttmp ? s_cttmp[id_next] : real(0))
                        : c2;
    const real pnh = ldg_ro(&p.pnh), pn1 = ldg_ro(&p.pn1), pn2 = ldg_ro(&p.pn2);
    const int32_t iidm = (mp.fulcir || id > 0) ? (id_prev + 1) : 0;
    const int32_t iidp = (mp.fulcir || id < mdc - 1) ? (id_next + 1) : 0;
    const real a1 = (iidm != 0 && !bin1) ? own_c(id_prev, is) : real(0);
    const real a3 = (iidp != 0 && !bin3) ? own_c(id_next, is) : real(0);
    real pcd1, pcd2, pcd3;
    if (c1 > real(1.e-8) && c2 > real(1.e-8)) {
      pcd1 = pn2 * c1;
      pcd2 = pn1 * c2;
    } else if (c1 < real(-1.e-8) && c2 < real(-1.e-8)) {
      pcd1 = pn1 * c1;
      pcd2 = pn2 * c2;
    } else {
      pcd1 = pnh * c1;
      pcd2 = pnh * c2;
    }
    real rhs12 = real(0), diag12;
    if (iidm == 0 && c2 < real(0)) {
      strsd_packed += 1u;
      const uint64_t od = pack_first_diag(ldg_ro(&g.rank), kPhaseAction, kTCntStrsdLowOut, is * mdc + id);
      if (od < ev_diag) ev_diag = od;
      diag12 = -pcd1 - pcd2;
    } else {
      diag12 = -pcd2;
      if (bin1) imatla = imatla - pcd1;
      else rhs12 = pcd1 * a1;
    }
    if (c2 > real(1.e-8) && c3 > real(1.e-8)) {
      pcd2 = pn2 * c2;
      pcd3 = pn1 * c3;
    } else if (c2 < real(-1.e-8) && c3 < real(-1.e-8)) {
      pcd2 = pn1 * c2;
      pcd3 = pn2 * c3;
    } else {
      pcd2 = pnh * c2;
      pcd3 = pnh * c3;
    }
    real rhs23 = real(0), diag23;
    if (iidp == 0 && c2 > real(0)) {
      strsd_packed += (1u << 16);
      const uint64_t od = pack_first_diag(ldg_ro(&g.rank), kPhaseAction, kTCntStrsdUpOut, is * mdc + id);
      if (od < ev_diag) ev_diag = od;
      diag23 = pcd2 + pcd3;
    } else {
      diag23 = pcd2;
      if (bin3) imatua = imatua + pcd3;
      else rhs23 = -pcd3 * a3;
    }
    imatda = imatda + diag12 + diag23;
    imatra = imatra + rhs12 + rhs23;
  }

  // SOLPRE: PNUMS(30) under-relaxation ALFA + non-FULCIR identity row
  if (mp.pn30 > real(0) && p.nstatc == 0) {
    const real as = mp.pn30 * ldg_ro(&v->spcsig[is]);
    imatda = imatda + as;
    imatra = imatra + as * ac2cen;
  }
  if (!mp.fulcir && !bin_cur) {
    imatla = real(0);
    imatda = real(1);
    imatua = real(0);
    imatra = ac2cen;
  }
}

// Lean RESCALE + optional raw (act1, aold) staging for phase_post_dsxs + PHILIM + on-demand WINDP3 + single AC2 write ([dk*msc + is] -> 0 bank conflicts!).
template <class LayoutPolicy, class FpProfile, bool kMutants>
SWG_FN void finalize_freq_row_lean(const M1PosFastViews* __restrict__ v, const TTaskGeom& g, const TTaskState& st,
                                   const M1PosParams& mp, int32_t slot, int64_t kown, const real* smem,
                                   real* s_sol, real* s_aold, int32_t mdc, int32_t msc, int32_t ndir, int32_t id0, int32_t is,
                                   bool any_neg, BinView<real, LayoutPolicy> own, uint32_t& neg_cnt_out, uint32_t& resc_rows_out,
                                   uint32_t& lim_up, uint32_t& lim_dn, uint32_t& w3_cnt, uint64_t& ev_diag) {
  real factor = real(1);
  bool do_rescale = false;
  if (any_neg) {
    real atot = real(0), atotp = real(0);
    uint32_t neg_cnt = 0u;
    int32_t min_neg_id = mdc;
    int32_t id = id0;
    for (int32_t dk = 0; dk < ndir; ++dk) {
      const real a = s_sol[dk * msc + is];
      atot = atot + a;
      if (a < real(0)) {
        ++neg_cnt;
        if (id < min_neg_id) min_neg_id = id;
      } else {
        atotp = atotp + a;
      }
      if (++id == mdc) id = 0;
    }
    if (neg_cnt != 0u) {
      neg_cnt_out += neg_cnt;
      ++resc_rows_out;
      const uint64_t d = pack_first_diag(ldg_ro(&g.rank), kPhaseRescale, kTCntNegBins, is * mdc + min_neg_id);
      if (d < ev_diag) ev_diag = d;
      if (atotp < real(1.e-15)) atotp = real(1.e-15);
      factor = FpProfile::is_prod ? m1f_prod_div(atot, atotp) : (atot / atotp);
      do_rescale = true;
    }
  }

  const int64_t dkown = static_cast<int64_t>(slot) * v->depth_pt_stride + kown;
  const bool lim_on = (mp.limiter != 0) && !(kMutants && mp.mutant == kM1MutNoLimiter);
  const bool lim_low = lim_on && (smem[kFS_Qb] < mp.pn28);
  const real kw1_is = lim_on ? ldg_ro(&v->kwave[dkown * msc + is]) : real(0);
  const real cg1_is = lim_on ? ldg_ro(&v->cgo[dkown * msc + is]) : real(0);
  const real dac2mx_is =
      lim_on
          ? (FpProfile::is_prod
                 ? std::fabs(m1f_prod_div(mp.pn20 * real(0.0081),
                                          real(2) * ldg_ro(&v->spcsig[is]) * (kw1_is * kw1_is * kw1_is) * cg1_is))
                 : std::fabs((mp.pn20 * real(0.0081)) / (real(2) * ldg_ro(&v->spcsig[is]) * (kw1_is * kw1_is * kw1_is) * cg1_is)))
          : real(0);
  const uint64_t mask_lo = lim_on ? ldg_ro(&st.sector_mask_lo) : 0ull;
  const uint64_t mask_hi = lim_on ? ldg_ro(&st.sector_mask_hi) : 0ull;
  const bool w3_on = ((mp.iwind == 1 || mp.iwind == 2) && v->wpt != nullptr);
  const bool dsxs_on = (s_aold != nullptr);

  int32_t id = id0;
  for (int32_t dk = 0; dk < ndir; ++dk) {
    real a = s_sol[dk * msc + is];
    if (do_rescale) {
      if (a < real(0)) a = real(0);
      if (factor >= real(0)) a = factor * a;
    }
    const bool need_aold = (lim_on || w3_on || dsxs_on);
    const real aold = need_aold ? own(id, is) : real(0);
    if (dsxs_on) {
      // Zero-FP64, zero-extra-reg staging for __noinline__ phase_post_dsxs:
      // s_sol holds post-RESCALE act1, plane 2 (s_aold) holds pre-update aold (same column `is` -> 0 race).
      s_sol[dk * msc + is] = a;
      s_aold[dk * msc + is] = aold;
    }
    if (lim_on || w3_on) {
      if (lim_on && m1f_sector_mask_bit(id, mask_lo, mask_hi, ldg_ro(&v->cgo[dkown * msc]), v->ecos, v->esin, ldg_ro(&g.rdx[0]),
                                        ldg_ro(&g.rdx[1]), ldg_ro(&g.rdy[0]), ldg_ro(&g.rdy[1]))) {
        if (a > aold + dac2mx_is) {
          a = aold + dac2mx_is;
          ++lim_up;
        }
        if (lim_low && a < aold - dac2mx_is) {
          a = aold - dac2mx_is;
          ++lim_dn;
        }
      }
      if (w3_on) {
        const int64_t f_pt_off = static_cast<int64_t>(slot) * v->forcing_pt_stride;
        const M1PosWPoint* const wpt = v->wpt + f_pt_off + kown;
        real alimw = real(0);
        bool gw = false;
        if (w_in_range(id, ldg_ro(&wpt->idwmin), ldg_ro(&wpt->idwmax), mdc)) {
          const real cosdif = ldg_ro(&v->ecos[id]) * ldg_ro(&wpt->ctw) + ldg_ro(&v->esin[id]) * ldg_ro(&wpt->stw);
          const real* const dirdis = v->dirdis ? (v->dirdis + (f_pt_off + kown) * mdc) : nullptr;
          const real dd = (mp.dirdis_pow != 0 && dirdis) ? ldg_ro(&dirdis[id]) : (real(2) / mp.pi) * (cosdif * cosdif);
          alimw = smem[kFS_Count + msc + is] * dd;
          gw = aold <= alimw;
        }
        if (gw && a > alimw) {
          a = alimw;
          ++w3_cnt;
        }
        if (!gw && a < alimw) {
          a = alimw;
          ++w3_cnt;
        }
      }
    }
    own(id, is) = a;
    if (++id == mdc) id = 0;
  }
}

// ---- Helper 5b2: Phase 3b-th (SPROSD + STRSD + SOLPRE; WarpLane fuses Thomas forward elimination) ----
template <class LayoutPolicy, class FpProfile, bool kMutants, class Lane>
SWG_FN void run_strsd_solpre(const M1PosFastViews* __restrict__ v, int32_t slot, int32_t itask, real* smem) {
  Lane lane;
  const int64_t d_tk = static_cast<int64_t>(slot) * v->depth_task_stride;
  const int64_t d_pt = static_cast<int64_t>(slot) * v->depth_pt_stride;
  const TTaskGeom& g = v->geom[d_tk + itask];
  const TTaskState& st = v->tstate[d_tk + itask];
  M1PosCaseState& cs = v->cases[slot];
  const TParams& p = cs.params;
  const M1PosParams& mp = cs.mp;
  const int32_t mdc = v->mdc, msc = v->msc, nb = v->nbins;
  const int64_t np = v->npoint;
  const int64_t kown = ldg_ro(&g.k[0]) - 1;
  const int64_t dkown = d_pt + kown;
  const BinView<const real, LayoutPolicy> own_c{v->ac2 + (static_cast<int64_t>(slot) * np + kown) * nb, mdc, msc};

  const int32_t st_flags = ldg_ro(&st.flags);
  const bool cadzero = (st_flags & kTCadZero) != 0;
  const int32_t idcmin = ldg_ro(&st.idcmin), idcmax = ldg_ro(&st.idcmax);
  const int32_t ndir = idcmax - idcmin + 1;
  const int32_t id0 = t_wrap(idcmin, mdc) - 1;
  const uint64_t mask_lo = ldg_ro(&st.sector_mask_lo);
  const uint64_t mask_hi = ldg_ro(&st.sector_mask_hi);
  const bool dspher = (mp.dspher != 0) && !(kMutants && mp.mutant == kM1MutDspherSkip);
  const real* const s_cttmp = (dspher && v->cttmp_hdr_off >= 0) ? (smem + v->cttmp_hdr_off) : nullptr;
  const int32_t tile = v->smem_ndir * msc;
  real* const s_p = smem + v->smem_hdr_reals;

  uint32_t strsd_packed = 0u;
  uint32_t piv_ev = 0u;
  uint64_t ev_diag = kNoDiagPacked;

  if constexpr (Lane::is_block) {
    // BlockLane (128 threads): exact same sb mapping as run_action -> ZERO barrier before this!
    const int32_t sec_bins = ndir * msc;
    lane.for_bins(sec_bins, [&](int32_t sb) {
      const int32_t dk = sb / msc;
      const int32_t is = sb - dk * msc;
      int32_t id = id0 + dk;
      if (id >= mdc) id -= mdc;
      const int32_t id_prev = (id > 0) ? (id - 1) : (mdc - 1);
      const int32_t id_next = (id + 1 < mdc) ? (id + 1) : 0;
      const int32_t idx = dk * msc + is;

      const real cg1_is = ldg_ro(&v->cgo[dkown * msc + is]);
      real ca_is = real(0), cx_is = real(0), cy_is = real(0);
      if (!cadzero) {
        const real* const cl_is = v->cloc + d_pt * msc + is;
        const real cl2v = ldg_ro(&cl_is[static_cast<int64_t>(ldg_ro(&g.k[1]) - 1) * msc]);
        const real cl3v = ldg_ro(&cl_is[static_cast<int64_t>(ldg_ro(&g.k[2]) - 1) * msc]);
        const real cl4v = ldg_ro(&cl_is[static_cast<int64_t>(ldg_ro(&g.k[3]) - 1) * msc]);
        const real cl5v = ldg_ro(&cl_is[static_cast<int64_t>(ldg_ro(&g.k[4]) - 1) * msc]);
        cx_is = real(0.5) * ldg_ro(&g.rdx[0]) * (cl5v - cl2v) + real(0.5) * ldg_ro(&g.rdx[1]) * (cl4v - cl3v);
        cy_is = real(0.5) * ldg_ro(&g.rdy[0]) * (cl5v - cl2v) + real(0.5) * ldg_ro(&g.rdy[1]) * (cl4v - cl3v);
        ca_is = ldg_ro(&v->cgo_div_cloc[dkown * msc + is]);
      }

      real imatra = s_p[idx];
      real imatda = s_p[tile + idx];
      real imatla, imatua;
      eval_strsd_solpre_lean<LayoutPolicy>(v, g, p, mp, mdc, msc, dkown, id, is, id_prev, id_next, cadzero, dspher, s_cttmp, mask_lo,
                                           mask_hi, own_c, cg1_is, ca_is, cx_is, cy_is, imatra, imatda, imatla, imatua, strsd_packed,
                                           ev_diag);
      s_p[idx] = imatda;
      s_p[tile + idx] = imatua;
      s_p[2 * tile + idx] = imatra;
      s_p[3 * tile + idx] = imatla;
    });
    const uint32_t ev2[2] = {strsd_packed & 0xFFFFu, strsd_packed >> 16};
    static constexpr int32_t kIds2[2] = {kTCntStrsdLowOut, kTCntStrsdUpOut};
    lane.flush_counts_and_diag(cs.counters, kIds2, ev2, &cs.first_diag_packed, ev_diag, kNoDiagPacked);
    lane.barrier();
  } else {
    // WarpLane (32 threads = 1 lane/freq) & SerialLane: STRSD + SOLPRE + fused Thomas forward elimination!
    const int32_t lid = lane.lane_id();
    const int32_t lcnt = lane.lane_count();
    for (int32_t is = lid; is < msc; is += lcnt) {
      const real cg1_is = ldg_ro(&v->cgo[dkown * msc + is]);
      real ca_is = real(0), cx_is = real(0), cy_is = real(0);
      if (!cadzero) {
        const real* const cl_is = v->cloc + d_pt * msc + is;
        const real cl2v = ldg_ro(&cl_is[static_cast<int64_t>(ldg_ro(&g.k[1]) - 1) * msc]);
        const real cl3v = ldg_ro(&cl_is[static_cast<int64_t>(ldg_ro(&g.k[2]) - 1) * msc]);
        const real cl4v = ldg_ro(&cl_is[static_cast<int64_t>(ldg_ro(&g.k[3]) - 1) * msc]);
        const real cl5v = ldg_ro(&cl_is[static_cast<int64_t>(ldg_ro(&g.k[4]) - 1) * msc]);
        cx_is = real(0.5) * ldg_ro(&g.rdx[0]) * (cl5v - cl2v) + real(0.5) * ldg_ro(&g.rdx[1]) * (cl4v - cl3v);
        cy_is = real(0.5) * ldg_ro(&g.rdy[0]) * (cl5v - cl2v) + real(0.5) * ldg_ro(&g.rdy[1]) * (cl4v - cl3v);
        ca_is = ldg_ro(&v->cgo_div_cloc[dkown * msc + is]);
      }

      uint32_t piv_cnt = 0u;
      int32_t min_piv_id = mdc;

      int32_t id = id0;
      for (int32_t dk = 0; dk < ndir; ++dk) {
        const int32_t id_prev = (id > 0) ? (id - 1) : (mdc - 1);
        const int32_t id_next = (id + 1 < mdc) ? (id + 1) : 0;
        const int32_t idx = dk * msc + is;
        real imatra = s_p[idx];
        real imatda = s_p[tile + idx];
        real imatla, imatua;
        eval_strsd_solpre_lean<LayoutPolicy>(v, g, p, mp, mdc, msc, dkown, id, is, id_prev, id_next, cadzero, dspher, s_cttmp, mask_lo,
                                             mask_hi, own_c, cg1_is, ca_is, cx_is, cy_is, imatra, imatda, imatla, imatua, strsd_packed,
                                             ev_diag);

        if (dk > 0) {
          const int32_t pidx = idx - msc;
          if constexpr (FpProfile::is_prod) {
            imatda = imatda - imatla * s_p[pidx];
            imatra = imatra - imatla * s_p[tile + pidx];
          } else {
            bool pg = false;
            const real piv = t_pivot(s_p[pidx], &pg);
            if (pg) {
              ++piv_cnt;
              if (id_prev < min_piv_id) min_piv_id = id_prev;
            }
            const real temp = imatla / piv;
            imatda = imatda - temp * s_p[tile + pidx];
            imatra = imatra - temp * s_p[2 * tile + pidx];
          }
        }
        if constexpr (FpProfile::is_prod) {
          bool pg = false;
          const real piv = t_pivot(imatda, &pg);
          if (pg) {
            ++piv_cnt;
            if (id < min_piv_id) min_piv_id = id;
          }
          const real inv_d = m1f_prod_rcp(piv);
          s_p[idx] = imatua * inv_d;
          s_p[tile + idx] = imatra * inv_d;
        } else {
          s_p[idx] = imatda;
          s_p[tile + idx] = imatua;
          s_p[2 * tile + idx] = imatra;
        }
        if (++id == mdc) id = 0;
      }
      if (piv_cnt != 0u) {
        piv_ev += piv_cnt;
        const uint64_t pd = pack_first_diag(ldg_ro(&g.rank), kPhaseSolve, kTCntPivotGuard, is * mdc + min_piv_id);
        if (pd < ev_diag) ev_diag = pd;
      }
    }
    const uint32_t ev3[3] = {strsd_packed & 0xFFFFu, strsd_packed >> 16, piv_ev};
    static constexpr int32_t kIds3[3] = {kTCntStrsdLowOut, kTCntStrsdUpOut, kTCntPivotGuard};
    lane.flush_counts_and_diag(cs.counters, kIds3, ev3, &cs.first_diag_packed, ev_diag, kNoDiagPacked);
  }
}

// ---- Helper 5c: Phase 4 (Thomas solve -> s_sol in SMEM + any_neg flag in free plane[is]) ----
// Solution plane: s_p0 (strict), s_p1 (prod). Free flag slot: s_p1[is] (strict), s_p0[is] (prod)
// -> thread `is` ONLY accesses `dk * msc + is`, so `0 * msc + is` is 100% disjoint across threads: 0 barriers!
template <class LayoutPolicy, class FpProfile, class Lane>
SWG_FN void run_thomas(const M1PosFastViews* __restrict__ v, int32_t slot, int32_t itask, real* smem) {
  Lane lane;
  const int64_t d_tk = static_cast<int64_t>(slot) * v->depth_task_stride;
  const TTaskGeom& g = v->geom[d_tk + itask];
  const TTaskState& st = v->tstate[d_tk + itask];
  M1PosCaseState& cs = v->cases[slot];
  const int32_t mdc = v->mdc, msc = v->msc;
  const int32_t idcmin = ldg_ro(&st.idcmin), idcmax = ldg_ro(&st.idcmax);
  const int32_t ndir = idcmax - idcmin + 1;
  const int32_t id0 = t_wrap(idcmin, mdc) - 1;
  const int32_t tile = v->smem_ndir * msc;
  real* const s_p = smem + v->smem_hdr_reals;

  uint32_t piv_ev = 0u;
  uint64_t ev_diag = kNoDiagPacked;

  if constexpr (Lane::is_block) {
    lane.for_bins(msc, [&](int32_t is) {
      uint32_t piv_cnt = 0u;
      int32_t min_piv_id = mdc;
      int32_t id = id0;
      real da_prev = s_p[is];
      real ua_prev = s_p[tile + is];
      real ra_prev = s_p[2 * tile + is];
      if constexpr (FpProfile::is_prod) {
        bool pg0 = false;
        const real piv0 = t_pivot(da_prev, &pg0);
        if (pg0) {
          ++piv_cnt;
          if (id < min_piv_id) min_piv_id = id;
        }
        real inv_d = m1f_prod_rcp(piv0);
        s_p[is] = ua_prev * inv_d;
        s_p[tile + is] = ra_prev * inv_d;
        for (int32_t dk = 1; dk < ndir; ++dk) {
          if (++id == mdc) id = 0;
          const int32_t idx = dk * msc + is;
          const real temp = s_p[3 * tile + idx] * inv_d;
          const real da_c = s_p[idx] - temp * ua_prev;
          const real ra_c = s_p[2 * tile + idx] - temp * ra_prev;
          ua_prev = s_p[tile + idx];
          ra_prev = ra_c;
          bool pg = false;
          const real piv = t_pivot(da_c, &pg);
          if (pg) {
            ++piv_cnt;
            if (id < min_piv_id) min_piv_id = id;
          }
          inv_d = m1f_prod_rcp(piv);
          s_p[idx] = ua_prev * inv_d;
          s_p[tile + idx] = ra_c * inv_d;
        }
        bool any_neg = false;
        real x_next = s_p[tile + (ndir - 1) * msc + is];
        if (x_next < real(0)) any_neg = true;
        for (int32_t dk = ndir - 2; dk >= 0; --dk) {
          const int32_t idx = dk * msc + is;
          x_next = s_p[tile + idx] - s_p[idx] * x_next;
          s_p[tile + idx] = x_next;
          if (x_next < real(0)) any_neg = true;
        }
        s_p[is] = any_neg ? real(1) : real(0);
      } else {
        for (int32_t dk = 1; dk < ndir; ++dk) {
          const int32_t id_prev = id;
          if (++id == mdc) id = 0;
          const int32_t idx = dk * msc + is;
          bool pg = false;
          const real piv = t_pivot(da_prev, &pg);
          if (pg) {
            ++piv_cnt;
            if (id_prev < min_piv_id) min_piv_id = id_prev;
          }
          const real temp = s_p[3 * tile + idx] / piv;
          da_prev = s_p[idx] - temp * ua_prev;
          ra_prev = s_p[2 * tile + idx] - temp * ra_prev;
          ua_prev = s_p[tile + idx];
          s_p[idx] = da_prev;
          s_p[2 * tile + idx] = ra_prev;
        }
        bool any_neg = false;
        real x_next;
        {
          bool pg = false;
          const real piv = t_pivot(da_prev, &pg);
          if (pg) {
            ++piv_cnt;
            if (id < min_piv_id) min_piv_id = id;
          }
          x_next = ra_prev / piv;
          s_p[(ndir - 1) * msc + is] = x_next;
          if (x_next < real(0)) any_neg = true;
        }
        for (int32_t dk = ndir - 2; dk >= 0; --dk) {
          id = (id > 0) ? (id - 1) : (mdc - 1);
          const int32_t idx = dk * msc + is;
          bool pg = false;
          const real piv = t_pivot(s_p[idx], &pg);
          if (pg) {
            ++piv_cnt;
            if (id < min_piv_id) min_piv_id = id;
          }
          x_next = (s_p[2 * tile + idx] - s_p[tile + idx] * x_next) / piv;
          s_p[idx] = x_next;
          if (x_next < real(0)) any_neg = true;
        }
        s_p[tile + is] = any_neg ? real(1) : real(0);
      }
      if (piv_cnt != 0u) {
        piv_ev += piv_cnt;
        const uint64_t pd = pack_first_diag(ldg_ro(&g.rank), kPhaseSolve, kTCntPivotGuard, is * mdc + min_piv_id);
        if (pd < ev_diag) ev_diag = pd;
      }
    });
  } else {
    const int32_t lid = lane.lane_id();
    const int32_t lcnt = lane.lane_count();
    for (int32_t is = lid; is < msc; is += lcnt) {
      bool any_neg = false;
      if constexpr (FpProfile::is_prod) {
        real x_next = s_p[tile + (ndir - 1) * msc + is];
        if (x_next < real(0)) any_neg = true;
        for (int32_t dk = ndir - 2; dk >= 0; --dk) {
          const int32_t idx = dk * msc + is;
          x_next = s_p[tile + idx] - s_p[idx] * x_next;
          s_p[tile + idx] = x_next;
          if (x_next < real(0)) any_neg = true;
        }
        s_p[is] = any_neg ? real(1) : real(0);
      } else {
        uint32_t piv_cnt = 0u;
        int32_t min_piv_id = mdc;
        int32_t id_b = (id0 + ndir - 1) % mdc;
        const int32_t last_idx = (ndir - 1) * msc + is;
        bool pg = false;
        const real piv = t_pivot(s_p[last_idx], &pg);
        if (pg) {
          ++piv_cnt;
          if (id_b < min_piv_id) min_piv_id = id_b;
        }
        real x_next = s_p[2 * tile + last_idx] / piv;
        s_p[last_idx] = x_next;
        if (x_next < real(0)) any_neg = true;
        for (int32_t dk = ndir - 2; dk >= 0; --dk) {
          id_b = (id_b > 0) ? (id_b - 1) : (mdc - 1);
          const int32_t idx = dk * msc + is;
          bool pg2 = false;
          const real piv2 = t_pivot(s_p[idx], &pg2);
          if (pg2) {
            ++piv_cnt;
            if (id_b < min_piv_id) min_piv_id = id_b;
          }
          x_next = (s_p[2 * tile + idx] - s_p[tile + idx] * x_next) / piv2;
          s_p[idx] = x_next;
          if (x_next < real(0)) any_neg = true;
        }
        s_p[tile + is] = any_neg ? real(1) : real(0);
        if (piv_cnt != 0u) {
          piv_ev += piv_cnt;
          const uint64_t pd = pack_first_diag(ldg_ro(&g.rank), kPhaseSolve, kTCntPivotGuard, is * mdc + min_piv_id);
          if (pd < ev_diag) ev_diag = pd;
        }
      }
    }
  }
  const uint32_t ev1[1] = {piv_ev};
  static constexpr int32_t kIds1[1] = {kTCntPivotGuard};
  lane.flush_counts_and_diag(cs.counters, kIds1, ev1, &cs.first_diag_packed, ev_diag, kNoDiagPacked);
}

// ---- Helper 5d: Phase 6 (RESCALE + optional raw staging + PHILIM + on-demand WINDP3 -> single AC2 write) ----
template <class LayoutPolicy, class FpProfile, bool kMutants, class Lane>
SWG_FN void run_post_write(const M1PosFastViews* __restrict__ v, int32_t slot, int32_t itask, real* smem) {
  Lane lane;
  const int64_t d_tk = static_cast<int64_t>(slot) * v->depth_task_stride;
  const TTaskGeom& g = v->geom[d_tk + itask];
  const TTaskState& st = v->tstate[d_tk + itask];
  M1PosCaseState& cs = v->cases[slot];
  const M1PosParams& mp = cs.mp;
  const int32_t mdc = v->mdc, msc = v->msc, nb = v->nbins;
  const int64_t np = v->npoint;
  const int64_t kown = ldg_ro(&g.k[0]) - 1;
  BinView<real, LayoutPolicy> own{v->ac2 + (static_cast<int64_t>(slot) * np + kown) * nb, mdc, msc};

  const int32_t idcmin = ldg_ro(&st.idcmin), idcmax = ldg_ro(&st.idcmax);
  const int32_t ndir = idcmax - idcmin + 1;
  const int32_t id0 = t_wrap(idcmin, mdc) - 1;
  const int32_t tile = v->smem_ndir * msc;
  real* const s_p = smem + v->smem_hdr_reals;
  real* const s_sol = FpProfile::is_prod ? (s_p + tile) : s_p;
  const real* const s_flag = FpProfile::is_prod ? s_p : (s_p + tile);
  // Plane 2 (s_p + 2*tile) is completely free in both strict & prod (3-plane WarpLane & 4-plane BlockLane)!
  real* const s_aold = (mp.dsxs_fast != 0) ? (s_p + 2 * tile) : nullptr;

  uint32_t ev[5] = {0u, 0u, 0u, 0u, 0u};  // neg, resc_rows, lim_up, lim_dn, w3_clamp
  uint64_t ev_diag = kNoDiagPacked;

  lane.for_bins(msc, [&](int32_t is) {
    const bool any_neg = (s_flag[is] != real(0));
    finalize_freq_row_lean<LayoutPolicy, FpProfile, kMutants>(v, g, st, mp, slot, kown, smem, s_sol, s_aold, mdc, msc, ndir, id0, is,
                                                              any_neg, own, ev[0], ev[1], ev[2], ev[3], ev[4], ev_diag);
  });

  static constexpr int32_t kPostIds[5] = {kTCntNegBins, kTCntRescaledRows, kM1CntLimitUp, kM1CntLimitDown, kM1CntWindp3Clamp};
  lane.flush_counts_and_diag(cs.counters, kPostIds, ev, &cs.first_diag_packed, ev_diag, kNoDiagPacked);
  if (lane.leader()) lane.count_add_u64(cs.counters, kTCntSolved, 1ull);
}

// ---- Helper 5e: Separate __noinline__ DISSURF-only ADDDIS fold (JDSXS + JDISS + JLEAK, zero reg impact on phase_post_write!) ----
// Decouples FP64 SSURF + 3-lane WCAP/SSURF/SBOT fold live ranges from finalize_freq_row_lean so strict & prod keep <= 94 regs!
template <class FpProfile, bool kMutants, class Lane>
SWG_FN void run_post_dsxs(const M1PosFastViews* __restrict__ v, int32_t slot, int32_t itask, real* smem) {
  Lane lane;
  lane.barrier();
  const int64_t d_tk = static_cast<int64_t>(slot) * v->depth_task_stride;
  const int64_t d_pt = static_cast<int64_t>(slot) * v->depth_pt_stride;
  const TTaskGeom& g = v->geom[d_tk + itask];
  const TTaskState& st = v->tstate[d_tk + itask];
  M1PosCaseState& cs = v->cases[slot];
  const M1PosParams& mp = cs.mp;
  const int32_t mdc = v->mdc, msc = v->msc;
  const int64_t np = v->npoint;
  const int64_t kown = ldg_ro(&g.k[0]) - 1;
  const int64_t dkown = d_pt + kown;

  const int32_t idcmin = ldg_ro(&st.idcmin), idcmax = ldg_ro(&st.idcmax);
  const int32_t ndir = idcmax - idcmin + 1;
  const int32_t id0 = t_wrap(idcmin, mdc) - 1;
  const int32_t tile = v->smem_ndir * msc;
  real* const s_p = smem + v->smem_hdr_reals;
  const real* const s_sol = FpProfile::is_prod ? (s_p + tile) : s_p;
  const real* const s_aold = s_p + 2 * tile;

  const uint64_t mask_lo = ldg_ro(&st.sector_mask_lo);
  const uint64_t mask_hi = ldg_ro(&st.sector_mask_hi);
  const real cgo11 = ldg_ro(&v->cgo[dkown * msc]);
  const real rdx0 = ldg_ro(&g.rdx[0]), rdx1 = ldg_ro(&g.rdx[1]);
  const real rdy0 = ldg_ro(&g.rdy[0]), rdy1 = ldg_ro(&g.rdy[1]);
  const int32_t split = (id0 + ndir > mdc) ? (mdc - id0) : ndir;
  const bool need_diss = (mp.tgt[kM1TgtDISS] >= 0);
  const bool wcap_on = (smem[kFS_WcapOn] != real(0));
  const real* const s_wcap = smem + kFS_Count;
  const real cfbot = (mp.ibot >= 2) ? smem[kFS_Cfbot] : real(0);
  const real ddir_x_fr = m1_ad_mul(mp.ddir, mp.frintf);
  const double surf_t1 = m1f_load_f64(smem + kFS_SurfT1Lo);
  const real surf_d1s = m1_ad_add(real(0), static_cast<real>(m1f_load_f64(smem + kFS_SurfT2Lo)));

  uint32_t nf_local = 0u;
  // 3 parallel lanes fold ADISSIP(1) WCAP, ADISSIP(2) SSURF, ADISSIP(3) SBOT in exact SWAN 41.51
  // swancom5.ftn:5061-5074 order (IS outer, ID ascending inner); dead scal[kFS_Actot..kFS_Ektot] hold sums.
  lane.for_bins(3, [&](int32_t k) {
    real acc = real(0);
    auto eval_ssurf = [&](int32_t dk, int32_t is, real sdsdd) -> real {
      const real act1 = s_sol[dk * msc + is];
      if (!m1f_finite(act1)) {
        ++nf_local;
        return real(0);
      }
      real aold_eff = s_aold[dk * msc + is];
      if constexpr (kMutants) {
        if (mp.mutant == kM1MutDsxsPostSolveAold) aold_eff = act1;
      }
      const real rd0 = static_cast<real>(surf_t1 * static_cast<double>(aold_eff));
      const real d0s = m1_ad_sub(real(0), rd0);
      const real c = m1_ad_mul(sdsdd, m1_ad_add(d0s, m1_ad_mul(surf_d1s, act1)));
      if (!m1f_finite(c)) ++nf_local;
      return c;
    };
    if constexpr (kMutants) {
      if (k == 1 && mp.mutant == kM1MutDsxsIdOuterOrder) {
        for (int32_t dk = split; dk < ndir; ++dk) {
          const int32_t id = id0 + dk - mdc;
          if (!m1f_sector_mask_bit(id, mask_lo, mask_hi, cgo11, v->ecos, v->esin, rdx0, rdx1, rdy0, rdy1)) continue;
          for (int32_t is = 0; is < msc; ++is) {
            const real sig_is = ldg_ro(&v->spcsig[is]);
            const real sdsdd = m1_ad_mul(m1_ad_mul(ddir_x_fr, sig_is), sig_is);
            acc = m1_ad_add(acc, eval_ssurf(dk, is, sdsdd));
          }
        }
        for (int32_t dk = 0; dk < split; ++dk) {
          const int32_t id = id0 + dk;
          if (!m1f_sector_mask_bit(id, mask_lo, mask_hi, cgo11, v->ecos, v->esin, rdx0, rdx1, rdy0, rdy1)) continue;
          for (int32_t is = 0; is < msc; ++is) {
            const real sig_is = ldg_ro(&v->spcsig[is]);
            const real sdsdd = m1_ad_mul(m1_ad_mul(ddir_x_fr, sig_is), sig_is);
            acc = m1_ad_add(acc, eval_ssurf(dk, is, sdsdd));
          }
        }
        smem[kFS_Actot + k] = acc;
        return;
      }
    }
    if (k == 1 || need_diss) {
      for (int32_t is = 0; is < msc; ++is) {
        const real sig_is = ldg_ro(&v->spcsig[is]);
        const real sdsdd = m1_ad_mul(m1_ad_mul(ddir_x_fr, sig_is), sig_is);
        real dc_is = real(0);
        if (k == 0) {
          dc_is = wcap_on ? m1_ad_add(real(0), s_wcap[is]) : real(0);
        } else if (k == 2) {
          if (mp.ibot >= 1 && v->sbot) {
            const SbotEntry e = v->sbot[dkown * msc + is];
            if (e.on) {
              real f = (mp.ibot >= 2) ? math::detail::mul_f(cfbot, e.facb) : e.facb;
              if constexpr (kMutants) {
                if (mp.mutant == kM1MutSbotCoef) f = f * real(1.00000095367431640625);
              }
              dc_is = m1_ad_add(real(0), f);
            }
          }
        }
        auto fold_dk = [&](int32_t dk, int32_t id) {
          if (!m1f_sector_mask_bit(id, mask_lo, mask_hi, cgo11, v->ecos, v->esin, rdx0, rdx1, rdy0, rdy1)) return;
          real c;
          if (k == 1) {
            c = eval_ssurf(dk, is, sdsdd);
          } else {
            const real act1 = s_sol[dk * msc + is];
            if (!m1f_finite(act1)) return;
            c = m1_ad_mul(sdsdd, m1_ad_add(real(0), m1_ad_mul(dc_is, act1)));
            if (!m1f_finite(c)) ++nf_local;
          }
          acc = m1_ad_add(acc, c);
        };
        for (int32_t dk = split; dk < ndir; ++dk) fold_dk(dk, id0 + dk - mdc);
        for (int32_t dk = 0; dk < split; ++dk) fold_dk(dk, id0 + dk);
      }
    }
    if (!m1f_finite(acc)) ++nf_local;
    smem[kFS_Actot + k] = acc;
  });
  lane.barrier();
  if (lane.leader()) {
    lane_lead_read(lane);
    const real dis1 = smem[kFS_Actot + 0];
    const real dis2 = smem[kFS_Actot + 1];
    const real dis3 = smem[kFS_Actot + 2];
    real sum_d = m1_ad_add(real(0), dis1);
    sum_d = m1_ad_add(sum_d, dis2);
    sum_d = m1_ad_add(sum_d, dis3);
    sum_d = m1_ad_add(sum_d, real(0));
    if constexpr (kMutants) {
      if (mp.mutant == kM1MutJdissDropDis13) sum_d = dis2;
    }
    if (!m1f_finite(dis1) || !m1f_finite(dis2) || !m1f_finite(dis3) || !m1f_finite(sum_d)) ++nf_local;
    const int32_t dc_s = mp.tgt[kM1TgtDSXS];
    if (dc_s >= 0) {
      real* const p_dsxs = v->cols + (static_cast<int64_t>(slot) * v->ncols_dev + dc_s) * np + kown;
      const real nv_s = m1_ad_add(*p_dsxs, dis2);
      if (!m1f_finite(nv_s)) ++nf_local;
      *p_dsxs = nv_s;
    }
    const int32_t dc_d = mp.tgt[kM1TgtDISS];
    if (dc_d >= 0) {
      real* const p_diss = v->cols + (static_cast<int64_t>(slot) * v->ncols_dev + dc_d) * np + kown;
      const real nv_d = m1_ad_add(*p_diss, sum_d);
      if (!m1f_finite(nv_d)) ++nf_local;
      *p_diss = nv_d;
    }
    lane.count_add_u64(cs.counters, kM1CntAdddis, 1ull);
    lane_lead_write(lane);
  }
  const uint32_t ev_nf[1] = {nf_local};
  static constexpr int32_t kNfId[1] = {kM1CntNonFinite};
  lane.flush_counts_and_diag(cs.counters, kNfId, ev_nf, &cs.first_diag_packed, kNoDiagPacked, kNoDiagPacked);
  lane.barrier();
}

}  // namespace m1fast_impl
}  // namespace phys
}  // namespace swg
