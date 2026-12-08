// Unified Composed M1-POS / M1-POS+ Point Kernel (lane m1b-m1pos-integrate, ADR-0006 §1).
// Single-source CPU / CUDA PointFn composing ALL merged M1b physics families in exact SWAN 41.51 order:
//   Phase 0 : Early exits (SWOMPU :3289-3409), SWPSEL/SPROSD (transport_prep.h), DSPHER CTTMP + Q3 canary,
//             WINDP1 frozen lookup -> UFRIC/FPM, COMPDA(K,JUSTAR) = UFRIC (:3410-3421)
//   Phase 1 : SPREDT (transport_pred.h)
//   Phase 2 : SINTGRL (:5785-6030) with pre/post EMAX rescale, all M_WCAP + coastal + NL moments (+ Q2 canary),
//             sweep-1 URSELL/BIPHAS rule, BRKPAR/FRABRE (+ Q1 guard), COMPDA JQB/JUBOT/JPBOT/JURSEL/JBIPH/JHS,
//             SSURF DOUBLE scalars, WNDPAR ALPM/ALIM1D, SWCAP IWCAP=7 WCAP(IS)
//   Phase 3a: Nonlinear prep: SWLTA (ITRIAD=1) or on-the-fly wet-point SWDCTA (ITRIAD=5, no stored QTRI2!),
//             then SWSNL2 (IQUAD=2 behind URSELL < PTRIAD(3)) using consolidated compact src/phys/snl2.h
//   Phase 3b: Fused per-bin SOURCE (SBOT -> SSURF -> WIND -> SWCAP -> TRIAD -> SWSNL2)
//             -> ACTION (transport_action_bin(..., src_ra, src_da) on Cartesian non-LADDS; spherical/TRAC helper else)
//             -> SOLPRE (incl. PNUMS(30) under-relaxation ALFA + non-FULCIR identity + AC2OLD)
//   Phase 4 : SOLMAT + RESCALE (transport_solmat.h, transport_rescale.h)
//   Phase 5 : Unified non-contracted ADDDIS (all 8 live terms; prepared fast path == forced serial fold bitwise
//             in BOTH strict AND prod!)
//   Phase 6 : PHILIM (PNUMS(20) < 100 && MSC > 3) -> WINDP3 (IWIND 1/2)
//
// Compile-time isolation:
//   - template<bool kMutants>: kMutants = false compiles ALL mutant arms out of shipped strict & prod DSOs.
//   - template<M1PosMode kMode>: kM1ModeFast (no ADDDIS), kM1ModeAdddis (full ADDDIS), kM1ModeWcapProd
//     (wind+wcap+sph+ADDDIS, 0 FP64 in prod SASS).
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
#include "phys/m1pos_fast.h"
#include "phys/m1pos_sbot.h"
#include "phys/sbot.h"
#include "phys/snl2.h"
#include "phys/spherical.h"
#include "phys/ssurf.h"
#include "phys/swcap.h"
#include "phys/swind.h"
#include "phys/transport_action.h"
#include "phys/transport_pred.h"
#include "phys/transport_prep.h"
#include "phys/transport_rescale.h"
#include "phys/transport_solmat.h"
#include "phys/transport_solpre.h"
#include "phys/triad.h"
#include "phys/workspace.h"
#include "point/m1pos_model.h"

#if defined(__CUDA_ARCH__)
#define SWG_M1_UNROLL _Pragma("unroll")
#else
#define SWG_M1_UNROLL
#endif

namespace swg {
namespace phys {

SWG_FN real m1_snan() { return math::detail::u32_to_f32(kM1SnanBits); }
SWG_FN void m1_store_f64(real* p, double d) { std::memcpy(p, &d, sizeof(double)); }
SWG_FN double m1_load_f64(const real* p) {
  double d;
  std::memcpy(&d, p, sizeof(double));
  return d;
}
SWG_FN bool m1_finite(real x) { return math::detail::f32_to_u32(x - x) == 0u; }

// Non-contracted ADDDIS arithmetic (strict + prod bitwise parity, FINDINGS E22a).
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
SWG_FN real m1_ch_add(real a, real b) { return a + b; }
SWG_FN real m1_ch_sub(real a, real b) { return a - b; }

// SBOT CFBOT of IBOT = 2 (Collins) / IBOT = 3 (Madsen) + VARFR: phys/m1pos_sbot.h (single source, lane m3-varcf-b2).

// SWAN 41.51 swancom1.ftn:5819 MAX(0., x) -> maxss; returns true if value changed (uncovered arm).
// Under contracted prod FMA (allow_neg_zero=true), IEEE -0.0f (0x80000000) from SOLMAT passes RESCALE (a < 0)
// and is normalised to +0.0f with zero numerical value change; strictly negative values and NaNs ALWAYS flag!
SWG_FN bool m1_max0_changed(real x, bool allow_neg_zero, real* out) {
  if (x > real(0)) {
    *out = x;
    return false;
  }
  const uint32_t u = math::detail::f32_to_u32(x);
  *out = real(0);
  if (allow_neg_zero && u == 0x80000000u) return false;
  return u != 0u;
}

// Spherical + TRAC0/1 ACTION per bin (used when kspher != 0 or LADDS == 1; Cartesian non-LADDS calls
// transport_action_bin(..., src_ra, src_da) directly!).
struct M1ActionScalars {
  int32_t mdc, msc, nb, idcmin, idcmax, fulcir;
  bool sordup, cadzero, kspher, omit_coslat, mut_bsbt;
  real rdx0, rdx1, rdy0, rdy1;
  real cl1, cl2, cl3, cl6, cl7;
  real pnh, pn1, pn2;
};

template <class LayoutPolicy, bool kMutants, class Lane, class CadAt>
SWG_FN void m1pos_action_bin(int32_t bi, int32_t id, int32_t is, const M1ActionScalars& a, BinView<const real, LayoutPolicy> own,
                             BinView<const real, LayoutPolicy> u2, BinView<const real, LayoutPolicy> u3,
                             BinView<const real, LayoutPolicy> u6, BinView<const real, LayoutPolicy> u7, const real* cg1, const real* cg2,
                             const real* cg3, const real* cg6, const real* cg7, const real* ecos, const real* esin, const real* mask,
                             CadAt cad_at, Lane& lane, real& imatra, real& imatda, real& imatla, real& imatua, real& tr01, real& tr11,
                             real& tr02, real& tr12, uint32_t& out_counts_packed, uint32_t& min_out_tag) {
  // SWAN 41.51 swancom1.ftn:5373-5391 ACTION
  imatla = real(0);
  imatua = real(0);
  tr01 = real(0);
  tr11 = real(0);
  tr02 = real(0);
  tr12 = real(0);
  if (!t_in_sector(id + 1, a.idcmin, a.idcmax, a.mdc)) return;

  const real rdx0 = a.rdx0, rdx1 = a.rdx1, rdy0 = a.rdy0, rdy1 = a.rdy1;
  const real cax1 = cg1[is] * ecos[id], cay1 = cg1[is] * esin[id];
  const real cax2 = cg2[is] * ecos[id], cay2 = cg2[is] * esin[id];
  const real cax3 = cg3[is] * ecos[id], cay3 = cg3[is] * esin[id];
  const bool omit_cl = kMutants ? a.omit_coslat : false;
  real fxy1, fxy2;
  if (a.sordup) {
    const real cax6 = cg6[is] * ecos[id], cay6 = cg6[is] * esin[id];
    const real cax7 = cg7[is] * ecos[id], cay7 = cg7[is] * esin[id];
    const real xmu1 = rdx0 * cax1 + rdy0 * cay1, ymu1 = rdx1 * cax1 + rdy1 * cay1;
    const real a2 = u2(id, is), a3 = u3(id, is), a6 = u6(id, is), a7 = u7(id, is);
    if (ymu1 > xmu1) {
      fxy1 = real(1.5) * xmu1 + real(1.5) * ymu1;
      if (a.kspher) {
        fxy2 = sph_sordup_fxy2(rdx0, rdx1, rdy0, rdy1, a2, a3, a6, a7, cax2, cax3, cax6, cax7, cay2, cay3, cay6, cay7, a.cl1, a.cl2, a.cl3,
                               a.cl6, a.cl7, omit_cl);
      } else {
        const real xmu2 = rdx0 * cax2 + rdy0 * cay2, ymu3 = rdx1 * cax3 + rdy1 * cay3;
        const real xmu6 = rdx0 * cax6 + rdy0 * cay6, ymu7 = rdx1 * cax7 + rdy1 * cay7;
        fxy2 = a2 * real(2.0) * xmu2 - a6 * real(0.5) * xmu6 + a3 * real(2.0) * ymu3 - a7 * real(0.5) * ymu7;
      }
    } else {
      fxy1 = real(1.5) * ymu1 + real(1.5) * xmu1;
      if (a.kspher) {
        fxy2 = sph_sordup_fxy2(rdx0, rdx1, rdy0, rdy1, a2, a3, a6, a7, cax2, cax3, cax6, cax7, cay2, cay3, cay6, cay7, a.cl1, a.cl2, a.cl3,
                               a.cl6, a.cl7, omit_cl);
      } else {
        const real xmu2 = rdx0 * cax2 + rdy0 * cay2, ymu3 = rdx1 * cax3 + rdy1 * cay3;
        const real xmu6 = rdx0 * cax6 + rdy0 * cay6, ymu7 = rdx1 * cax7 + rdy1 * cay7;
        fxy2 = a3 * real(2.0) * ymu3 - a7 * real(0.5) * ymu7 + a2 * real(2.0) * xmu2 - a6 * real(0.5) * xmu6;
      }
    }
  } else {
    fxy1 = (rdx0 + rdx1) * cax1 + (rdy0 + rdy1) * cay1;
    const real a2 = u2(id, is), a3 = u3(id, is);
    if (a.kspher) {
      fxy2 = sph_bsbt_fxy2(rdx0, rdx1, rdy0, rdy1, cax2, cay2, a2, cax3, cay3, a3, a.cl1, a.cl2, a.cl3, omit_cl);
    } else {
      fxy2 = rdx0 * cax2 * a2 + rdx1 * cax3 * a3 + rdy0 * cay2 * a2 + rdy1 * cay3 * a3;
    }
  }
  if constexpr (kMutants) {
    if (a.mut_bsbt) fxy1 = fxy1 * real(1.0000002384185791);
  }
  imatra = imatra + fxy2;
  imatda = imatda + fxy1;
  tr01 = tr01 - fxy2;
  tr11 = tr11 + fxy1;

  // SWAN 41.51 swancom5.ftn:3950-4038 STRSD
  if (mask[id] != real(0)) {
    const real c2 = cad_at(id, is);
    int32_t iidm, iidp;
    real c1, c3, a1 = real(0), a3 = real(0);
    bool bin1, bin3;
    if (a.fulcir || id > 0) {
      iidm = id > 0 ? id : a.mdc;
      c1 = cad_at(iidm - 1, is);
      bin1 = mask[iidm - 1] != real(0);
      if (!bin1) a1 = own(iidm - 1, is);
    } else {
      iidm = 0;
      c1 = c2;
      bin1 = false;
    }
    if (a.fulcir || id < a.mdc - 1) {
      iidp = id < a.mdc - 1 ? id + 2 : 1;
      c3 = cad_at(iidp - 1, is);
      bin3 = mask[iidp - 1] != real(0);
      if (!bin3) a3 = own(iidp - 1, is);
    } else {
      iidp = 0;
      c3 = c2;
      bin3 = false;
    }
    real pcd1, pcd2, pcd3;
    if (c1 > real(1.e-8) && c2 > real(1.e-8)) {
      pcd1 = a.pn2 * c1;
      pcd2 = a.pn1 * c2;
    } else if (c1 < real(-1.e-8) && c2 < real(-1.e-8)) {
      pcd1 = a.pn1 * c1;
      pcd2 = a.pn2 * c2;
    } else {
      pcd1 = a.pnh * c1;
      pcd2 = a.pnh * c2;
    }
    real rhs12 = real(0), diag12;
    if (iidm == 0 && c2 < real(0)) {
      out_counts_packed += 1u;
      const uint32_t tag = (static_cast<uint32_t>(kTCntStrsdLowOut) << 24) | static_cast<uint32_t>(bi & 0xFFFFFF);
      if (tag < min_out_tag) min_out_tag = tag;
      diag12 = -pcd1 - pcd2;
    } else {
      diag12 = -pcd2;
      if (bin1) imatla = imatla - pcd1;
      else rhs12 = pcd1 * a1;
    }
    if (c2 > real(1.e-8) && c3 > real(1.e-8)) {
      pcd2 = a.pn2 * c2;
      pcd3 = a.pn1 * c3;
    } else if (c2 < real(-1.e-8) && c3 < real(-1.e-8)) {
      pcd2 = a.pn1 * c2;
      pcd3 = a.pn2 * c3;
    } else {
      pcd2 = a.pnh * c2;
      pcd3 = a.pnh * c3;
    }
    real rhs23 = real(0), diag23;
    if (iidp == 0 && c2 > real(0)) {
      out_counts_packed += (1u << 16);
      const uint32_t tag = (static_cast<uint32_t>(kTCntStrsdUpOut) << 24) | static_cast<uint32_t>(bi & 0xFFFFFF);
      if (tag < min_out_tag) min_out_tag = tag;
      diag23 = pcd2 + pcd3;
    } else {
      diag23 = pcd2;
      if (bin3) imatua = imatua + pcd3;
      else rhs23 = -pcd3 * a3;
    }
    imatda = imatda + diag12 + diag23;
    imatra = imatra + rhs12 + rhs23;
    tr02 = tr02 - rhs12 - rhs23;
    tr12 = tr12 + diag12 + diag23;
  }
  (void)lane;
}

// Unified ADDDIS column store (swancom5.ftn:5117-5147), scalar arguments (zero local arrays -> zero stack spills!).
template <class ColPtr>
SWG_FN void m1pos_adddis_store(real dis1, real dis2, real dis3, real gen1, real red1, real red2, real tr1, real tr2, real arad,
                               ColPtr col_ptr) {
  auto add = [&](int32_t t, real val) {
    real* const pc = col_ptr(t);
    if (pc) *pc = m1_ch_add(*pc, val);
  };
  const real z = real(0);
  add(kM1TgtDSXW, dis1);
  add(kM1TgtDSXS, dis2);
  add(kM1TgtDSXB, dis3);
  add(kM1TgtDSXL, z);
  add(kM1TgtDSXV, z);
  add(kM1TgtDSXT, z);
  add(kM1TgtDSXM, z);
  add(kM1TgtDSXI, z);
  real sum_d = m1_ch_add(z, dis1);
  sum_d = m1_ch_add(sum_d, dis2);
  sum_d = m1_ch_add(sum_d, dis3);
  sum_d = m1_ch_add(sum_d, z);
  sum_d = m1_ch_add(sum_d, z);
  sum_d = m1_ch_add(sum_d, z);
  sum_d = m1_ch_add(sum_d, z);
  sum_d = m1_ch_add(sum_d, z);
  add(kM1TgtDISS, sum_d);

  add(kM1TgtGSXW, gen1);
  add(kM1TgtGENR, m1_ch_add(z, gen1));

  add(kM1TgtRSXQ, red1);
  add(kM1TgtRSXT, red2);
  add(kM1TgtRSXB, z);
  add(kM1TgtRSXC, z);
  real sum_r = m1_ch_add(z, red1);
  sum_r = m1_ch_add(sum_r, red2);
  sum_r = m1_ch_add(sum_r, z);
  sum_r = m1_ch_add(sum_r, z);
  add(kM1TgtREDS, sum_r);

  add(kM1TgtTSXG, tr1);
  add(kM1TgtTSXT, tr2);
  add(kM1TgtTSXS, z);
  real sum_t = m1_ch_add(z, tr1);
  sum_t = m1_ch_add(sum_t, tr2);
  sum_t = m1_ch_add(sum_t, z);
  add(kM1TgtTRAN, sum_t);

  add(kM1TgtRADS, arad);
}

// Full SWAN-ordered serial ADDDIS reference fold (swancom5.ftn:5025-5148), zero local arrays -> zero stack spills!
// Every product uses m1_ad_mul and every intermediate add/sub uses m1_ad_add/m1_ad_sub so strict & prod match
// the prepared fast path bit-for-bit across all 8 live terms.
template <class LayoutPolicy, class ColPtr>
SWG_FN void m1pos_adddis_serial(BinView<const real, LayoutPolicy> own, const real* spcsig, int32_t mdc, int32_t msc,
                                const M1PosParams& mp, const real* mask, const real* w, bool wcap_on, int32_t idcmin, int32_t idcmax,
                                ColPtr col_ptr) {
  const M1PosWsOff& o = mp.ws;
  const int32_t nb = mdc * msc;
  const real* const wcap_c = w + o.wcap;
  real dis1 = real(0), dis2 = real(0), dis3 = real(0);
  real gen1 = real(0), red1 = real(0), red2 = real(0);
  real tr1 = real(0), tr2 = real(0), arad = real(0);
  real* const pleak = col_ptr(kM1TgtLEAK);
  real leak = pleak ? *pleak : real(0);
  const real ddir = mp.ddir, frintf = mp.frintf;
  for (int32_t isc = 0; isc < msc; ++isc) {
    const real dsdd = m1_ad_mul(m1_ad_mul(ddir, frintf), spcsig[isc]);
    const real sdsdd = m1_ad_mul(dsdd, spcsig[isc]);
    for (int32_t idc = 0; idc < mdc; ++idc) {
      if (mask[idc] == real(0)) continue;
      const int32_t idm = (idc - 1 + mdc) % mdc, idp = (idc + 1) % mdc;
      const real s1 = spcsig[isc];
      const real act1 = own(idc, isc);
      const real s2 = isc == 0 ? real(0) : spcsig[isc - 1];
      const real act2 = isc == 0 ? real(0) : own(idc, isc - 1);
      const real s3 = isc == msc - 1 ? real(0) : spcsig[isc + 1];
      const real act3 = isc == msc - 1 ? real(0) : own(idc, isc + 1);
      const real act4 = (!mp.fulcir && idc == 0) ? real(0) : own(idm, isc);
      const real act5 = (!mp.fulcir && idc == mdc - 1) ? real(0) : own(idp, isc);
      const int64_t bo = static_cast<int64_t>(LayoutPolicy::off(idc, isc, mdc, msc));
      const bool insec = t_in_sector(idc + 1, idcmin, idcmax, mdc);

      leak = m1_ad_add(leak, m1_ad_mul(m1_ad_mul(sdsdd, real(0)), act1));
      // MDISP = 8: 1=WCAP, 2=SSURF, 3=SBOT, 4..8=0
      {
        const real dc1 = (wcap_on && insec) ? m1_ad_add(real(0), wcap_c[isc]) : real(0);
        const real ac = m1_ad_mul(sdsdd, m1_ad_add(real(0), m1_ad_mul(dc1, act1)));
        dis1 = m1_ad_add(dis1, ac);
        arad = m1_ad_sub(arad, ac);
      }
      {
        const real ac = m1_ad_mul(sdsdd, m1_ad_add(w[o.d0s + bo], m1_ad_mul(w[o.d1s + bo], act1)));
        dis2 = m1_ad_add(dis2, ac);
        arad = m1_ad_sub(arad, ac);
      }
      {
        const real ac = m1_ad_mul(sdsdd, m1_ad_add(real(0), m1_ad_mul(w[o.d1b + bo], act1)));
        dis3 = m1_ad_add(dis3, ac);
        arad = m1_ad_sub(arad, ac);
      }
      const real z_dr = m1_ad_mul(sdsdd, m1_ad_add(real(0), m1_ad_mul(real(0), act1)));
      for (int32_t ii = 3; ii < 8; ++ii) arad = m1_ad_sub(arad, z_dr);
      // MGENR = 1: WIND
      {
        const real ac = m1_ad_mul(sdsdd, m1_ad_add(w[o.g0 + bo], m1_ad_mul(w[o.g1 + bo], act1)));
        gen1 = m1_ad_add(gen1, ac);
        arad = m1_ad_add(arad, ac);
      }
      // MREDS = 4: 1=DIA, 2=TRIAD, 3..4=0
      {
        const real ac = m1_ad_mul(sdsdd, m1_ad_add(w[o.r0q + bo], m1_ad_mul(w[o.r1q + bo], act1)));
        red1 = m1_ad_add(red1, m1_ad_abs(ac));
        arad = m1_ad_add(arad, ac);
      }
      {
        const real ac = m1_ad_mul(sdsdd, m1_ad_add(w[o.r0t + bo], m1_ad_mul(w[o.r1t + bo], act1)));
        red2 = m1_ad_add(red2, m1_ad_abs(ac));
        arad = m1_ad_add(arad, ac);
      }
      arad = m1_ad_add(arad, z_dr);
      arad = m1_ad_add(arad, z_dr);
      // MTRNP = 3: 1=XY, 2=theta, 3=sigma(0)
      {
        const real ac = m1_ad_mul(sdsdd, m1_ad_add(w[o.t01 + bo], m1_ad_mul(w[o.t11 + bo], act1)));
        tr1 = m1_ad_add(tr1, m1_ad_abs(ac));
        arad = m1_ad_sub(arad, ac);
      }
      {
        const real imatla = w[2 * nb + bo], imatua = w[3 * nb + bo];
        const real ac =
            m1_ad_mul(sdsdd, m1_ad_add(m1_ad_add(m1_ad_add(w[o.t02 + bo], m1_ad_mul(w[o.t12 + bo], act1)), m1_ad_mul(imatla, act4)),
                                       m1_ad_mul(imatua, act5)));
        tr2 = m1_ad_add(tr2, m1_ad_abs(ac));
        arad = m1_ad_sub(arad, ac);
      }
      {
        const real ac = m1_ad_mul(dsdd, m1_ad_add(m1_ad_add(m1_ad_add(real(0), m1_ad_mul(m1_ad_mul(real(0), s1), act1)),
                                                            m1_ad_mul(m1_ad_mul(real(0), s2), act2)),
                                                  m1_ad_mul(m1_ad_mul(real(0), s3), act3)));
        arad = m1_ad_sub(arad, ac);
      }
      arad = m1_ad_abs(arad);
    }
  }
  if (pleak) *pleak = leak;
  m1pos_adddis_store(dis1, dis2, dis3, gen1, red1, red2, tr1, tr2, arad, col_ptr);
}

template <class LayoutPolicy>
struct M1PosWorkspace {
  PointWorkspace<LayoutPolicy> pw;
  real* smem = nullptr;
  int32_t smem_reals = 0;
};

template <class LayoutPolicy, class FpProfile = ActiveFpProfile, class M = math::DefaultProfile, bool kMutants = false,
          M1PosMode kMode = kM1ModeFast, M1FastVariant kVar = M1FastVariant::kGeneric>
struct M1PosPointFn {
  static constexpr bool kHasMutants = kMutants;
  static constexpr bool kHasAdddis = (kMode != kM1ModeFast);
  static constexpr bool kHasCoastalNl = (kMode != kM1ModeWcapProd);
  static constexpr bool kIsSmemFast = (kMode == kM1ModeFast) && (kVar != M1FastVariant::kGeneric);
  static constexpr bool kHasDia = (kVar != M1FastVariant::kSmemNoDia);
  using Layout = LayoutPolicy;
  using Fp = FpProfile;
  using WorkspaceView = M1PosWorkspace<LayoutPolicy>;
  static constexpr bool kSmemResident = false;

  SWG_FN static int32_t serial_rank(const M1PosViews& v, int32_t task_idx) { return v.geom[task_idx].rank; }

  SWG_FN static M1PosWorkspace<LayoutPolicy> make_workspace(const M1PosViews& v, int32_t worker_slot, real* smem) {
    M1PosWorkspace<LayoutPolicy> mws;
    PointWorkspace<LayoutPolicy>& ws = mws.pw;
    const int32_t mdc = v.mdc, msc = v.msc, nb = v.nbins;
    real* const w = (v.slots && worker_slot >= 0 && v.slot_stride > 0)
                        ? (v.slots + static_cast<int64_t>(worker_slot) * v.slot_stride + v.slot_guard)
                        : nullptr;
    ws.slot_base = w;
    ws.slot_interior = w ? (v.slot_stride - 2 * v.slot_guard) : 0;
    ws.mdc = mdc;
    ws.msc = msc;
    ws.nbins = nb;
    if constexpr (!kIsSmemFast) {
      ws.ra = BinView<real, LayoutPolicy>{w, mdc, msc};
      ws.da = BinView<real, LayoutPolicy>{w + nb, mdc, msc};
      ws.la = BinView<real, LayoutPolicy>{w + 2 * nb, mdc, msc};
      ws.ua = BinView<real, LayoutPolicy>{w + 3 * nb, mdc, msc};
      ws.ca = w + 4 * nb;
      ws.cx = ws.ca + msc;
      ws.cy = ws.cx + msc;
      ws.fs = ws.cy + msc;
      ws.mask = ws.fs + msc;
    }
    mws.smem = smem;
    mws.smem_reals = smem ? v.smem_reals : 0;
    return mws;
  }

  template <class Lane>
  SWG_FN static void poison(const M1PosViews&, M1PosWorkspace<LayoutPolicy>& mws, Lane& lane, real val) {
    real* const sb = mws.pw.slot_base;
    if (sb && mws.pw.slot_interior > 0) {
      lane.for_bins(mws.pw.slot_interior, [=](int32_t i) { sb[i] = val; });
    }
    if (mws.smem && mws.smem_reals > 0) {
      real* const sm = mws.smem;
      lane.for_bins(mws.smem_reals, [=](int32_t i) { sm[i] = val; });
    }
    lane.barrier();
  }

  // Modular __noinline__ CUDA phase helpers (static members of M1PosPointFn -> audited in cuobjdump SASS/resources!).
  // NOTE: NEVER add __restrict__ to smem or w (triggers CUDA cicc GVN Load-PRE hoist across bar.sync 0!).
  template <class Lane>
  SWG_M1F_NOINLINE static void phase_spredt(const M1PosFastViews* __restrict__ vp, int32_t slot, int32_t itask) {
    m1fast_impl::run_spredt<LayoutPolicy, Lane>(vp, slot, itask);
  }
  template <class Lane>
  SWG_M1F_NOINLINE static void phase_sintgrl(const M1PosFastViews* __restrict__ vp, int32_t slot, int32_t itask, real* smem) {
    m1fast_impl::run_sintgrl<LayoutPolicy, FpProfile, M, kMutants, Lane>(vp, slot, itask, smem);
  }
  template <class Lane>
  SWG_M1F_NOINLINE static void phase_wind_wcap(const M1PosFastViews* __restrict__ vp, int32_t slot, int32_t itask, real* smem) {
    m1fast_impl::run_wind_wcap<LayoutPolicy, FpProfile, M, kMutants, Lane>(vp, slot, itask, smem);
  }
  template <class Lane>
  SWG_M1F_NOINLINE static void phase_triad(const M1PosFastViews* __restrict__ vp, int32_t slot, int32_t itask, real* w, real* smem) {
    m1fast_impl::run_triad<LayoutPolicy, FpProfile, M, kMutants, Lane>(vp, slot, itask, w, smem);
  }
  template <class Lane>
  SWG_M1F_NOINLINE static void phase_snl2(const M1PosFastViews* __restrict__ vp, int32_t slot, int32_t itask, real* w, real* smem) {
    m1fast_impl::run_snl2<LayoutPolicy, FpProfile, M, kMutants, Lane>(vp, slot, itask, w, smem);
  }
  template <class Lane>
  SWG_M1F_NOINLINE static void phase_source(const M1PosFastViews* __restrict__ vp, int32_t slot, int32_t itask, const real* w,
                                            real* smem) {
    m1fast_impl::run_source<LayoutPolicy, FpProfile, kMutants, kHasDia, Lane>(vp, slot, itask, w, smem);
  }
  template <class Lane>
  SWG_M1F_NOINLINE static void phase_action(const M1PosFastViews* __restrict__ vp, int32_t slot, int32_t itask, real* smem) {
    m1fast_impl::run_action<LayoutPolicy, FpProfile, kMutants, Lane>(vp, slot, itask, smem);
  }
  template <class Lane>
  SWG_M1F_NOINLINE static void phase_strsd_solpre(const M1PosFastViews* __restrict__ vp, int32_t slot, int32_t itask, real* smem) {
    m1fast_impl::run_strsd_solpre<LayoutPolicy, FpProfile, kMutants, Lane>(vp, slot, itask, smem);
  }
  template <class Lane>
  SWG_M1F_NOINLINE static void phase_thomas(const M1PosFastViews* __restrict__ vp, int32_t slot, int32_t itask, real* smem) {
    m1fast_impl::run_thomas<LayoutPolicy, FpProfile, Lane>(vp, slot, itask, smem);
  }
  template <class Lane>
  SWG_M1F_NOINLINE static void phase_post_write(const M1PosFastViews* __restrict__ vp, int32_t slot, int32_t itask, real* smem) {
    m1fast_impl::run_post_write<LayoutPolicy, FpProfile, kMutants, Lane>(vp, slot, itask, smem);
  }

  template <class Lane>
  SWG_FN static void run(const M1PosFastViews& v, CaseHandle c, TaskHandle th, M1PosWorkspace<LayoutPolicy>& mws, Lane& lane) {
    if constexpr (kIsSmemFast) {
      const int32_t slot = c.resident_slot;
      const int32_t itask = th.task_idx;
      const TTaskGeom& g = v.geom[itask];
      const TTaskState& st = v.tstate[itask];
      M1PosCaseState& cs = v.cases[slot];
      const bool lead = lane.leader();
      if (lead) lane.count_add_u64(cs.counters, kTCntTasks, 1ull);
      const int32_t st_flags = ldg_ro(&st.flags);
      if (st_flags & kTDry) {
        const int32_t nb = v.nbins;
        const int64_t np = v.npoint;
        const int64_t kown = ldg_ro(&g.k[0]) - 1;
        real* const own_p = v.ac2 + (static_cast<int64_t>(slot) * np + kown) * nb;
        lane.for_bins(nb, [=](int32_t bi) { own_p[bi] = real(0); });
        if (lead) {
          v.cols[(static_cast<int64_t>(slot) * v.ncols_dev + kColHS) * np + kown] = real(0);
          lane.count_add_u64(cs.counters, kTCntDryZeroed, 1ull);
        }
        return;
      }
      if (st_flags & kTNoUpwind) {
        if (lead) lane.count_add_u64(cs.counters, kTCntNoUpwind, 1ull);
        return;
      }
      if (st_flags & kTNoBins) {
        if (lead) lane.count_add_u64(cs.counters, kTCntNoBins, 1ull);
        return;
      }
#if defined(__CUDA_ARCH__)
      const M1PosFastViews* const vp = v.dev_self;
#else
      const M1PosFastViews* const vp = v.dev_self ? v.dev_self : &v;
#endif
      real* const w = mws.pw.slot_base;
      real* const smem = mws.smem;
      if (ldg_ro(&cs.predictor)) phase_spredt<Lane>(vp, slot, itask);
      phase_sintgrl<Lane>(vp, slot, itask, smem);
      if (ldg_ro(&cs.mp.iwind) >= 1 || ldg_ro(&cs.mp.iwcap) == 7) phase_wind_wcap<Lane>(vp, slot, itask, smem);
      {
        const int32_t itriad = ldg_ro(&cs.mp.itriad);
        if (itriad > 0 && (ldg_ro(&cs.mp.icur) == 0 || ldg_ro(&cs.iter) > 1)) {
          if (itriad == 5 && smem[kFS_Ursell] < ldg_ro(&cs.mp.triad.ptriad[4])) {
            if (lead) lane.count_add_u64(cs.counters, kM1CntTriadSkipped, 1ull);
          } else {
            phase_triad<Lane>(vp, slot, itask, w, smem);
          }
        }
      }
      if constexpr (kHasDia) {
        if (ldg_ro(&cs.mp.iquad) == 2) {
          if (!snl2_ursell_active(smem[kFS_Ursell], ldg_ro(&cs.mp.triad.ptriad[2]))) {
            if (lead) lane.count_add_u64(cs.counters, kM1CntSnl2Skipped, 1ull);
          } else {
            phase_snl2<Lane>(vp, slot, itask, w, smem);
            if (smem[kFS_Snl2Uncov] != real(0)) return;
          }
        }
      }
      phase_source<Lane>(vp, slot, itask, w, smem);
      phase_action<Lane>(vp, slot, itask, smem);
      phase_strsd_solpre<Lane>(vp, slot, itask, smem);
      phase_thomas<Lane>(vp, slot, itask, smem);
      phase_post_write<Lane>(vp, slot, itask, smem);
      return;
    } else {
    PointWorkspace<LayoutPolicy>& ws = mws.pw;
    using TBins = BinView<real, LayoutPolicy>;
    using TCBins = BinView<const real, LayoutPolicy>;
    const int32_t slot = c.resident_slot;
    const int32_t itask = th.task_idx;
    const TTaskGeom& g = v.geom[itask];
    const TTaskState& st = v.tstate[itask];
    M1PosCaseState& cs = v.cases[slot];
    const TParams& p = cs.params;
    const M1PosParams& mp = cs.mp;
    const M1PosWsOff& o = mp.ws;
    const int32_t nb = v.nbins, mdc = v.mdc, msc = v.msc;
    const int64_t np = v.npoint;
    const int64_t kown = ldg_ro(&g.k[0]) - 1;
    real* const base = v.ac2 + static_cast<int64_t>(slot) * np * nb;
    const TBins own{base + kown * nb, mdc, msc};
    const TCBins own_c{own.p, mdc, msc};
    real* const cols = v.cols + static_cast<int64_t>(slot) * v.ncols_dev * np;
    const bool lead = lane.leader();
    real* const w = ws.slot_base;
    real* const scal = w + o.scal;
    auto col_ptr = [=](int32_t t) -> real* {
      const int32_t dc = mp.tgt[t];
      return dc >= 0 ? cols + static_cast<int64_t>(dc) * np + kown : nullptr;
    };

    // ---- Phase 0: early exits (SWAN 41.51 swancom1.ftn:3289-3409 SWOMPU) ---------------------------------
    if (lead) lane.count_add_u64(cs.counters, kTCntTasks, 1ull);
    const int32_t st_flags = ldg_ro(&st.flags);
    if (st_flags & kTDry) {
      lane.for_bins(nb, [=](int32_t bi) {
        const int32_t is = bi / mdc, id = bi - is * mdc;
        own(id, is) = real(0);
      });
      if (lead) {
        cols[static_cast<int64_t>(kColHS) * np + kown] = real(0);
        lane.count_add_u64(cs.counters, kTCntDryZeroed, 1ull);
      }
      return;
    }
    if (st_flags & kTNoUpwind) {
      if (lead) lane.count_add_u64(cs.counters, kTCntNoUpwind, 1ull);
      return;
    }
    if (st_flags & kTNoBins) {
      if (lead) lane.count_add_u64(cs.counters, kTCntNoBins, 1ull);
      return;
    }

    const real* const cg1 = v.cgo + kown * msc;
    const real* const kw1 = v.kwave + kown * msc;
    const int32_t idcmin = ldg_ro(&st.idcmin), idcmax = ldg_ro(&st.idcmax);
    const bool cadzero = (st_flags & kTCadZero) != 0;
    const bool dspher = mp.dspher != 0 && !(kMutants && mp.mutant == kM1MutDspherSkip);
    const int64_t f_pt_off = static_cast<int64_t>(slot) * v.forcing_pt_stride;
    const M1PosWPoint* const wpt = v.wpt ? (v.wpt + f_pt_off + kown) : nullptr;
    const int32_t srank = ldg_ro(&g.rank);

    // ---- Phase 0: prep (SWPSEL mask + SPROSD ca/cx/cy) + DSPHER CTTMP + Q3 canary -----------------------
    {
      const real* const kw2 = v.kwave + static_cast<int64_t>(ldg_ro(&g.k[1]) - 1) * msc;
      const real* const kw3 = v.kwave + static_cast<int64_t>(ldg_ro(&g.k[2]) - 1) * msc;
      const real* const kw4 = v.kwave + static_cast<int64_t>(ldg_ro(&g.k[3]) - 1) * msc;
      const real* const kw5 = v.kwave + static_cast<int64_t>(ldg_ro(&g.k[4]) - 1) * msc;
      transport_prep_active(g, cadzero, mdc, msc, cg1, kw1, kw2, kw3, kw4, kw5, v.spcsig, v.ecos, v.esin, ws, lane);
    }
    if (dspher) {
      const real tanlat = ldg_ro(&v.tanlat[kown]);
      const real rearth = mp.rearth;
      real* const cttmp = w + o.cttmp;
      const real* const ecos = v.ecos;
      lane.for_bins(mdc, [=](int32_t id) { cttmp[id] = sph_cttmp(ecos[id], tanlat, rearth); });
      lane.barrier();
      if (lead) lane.count_add_u64(cs.counters, kM1CntDspher, 1ull);
    }
    const bool cad_mat = (mp.canary & kM1CanaryQ3Cad) != 0 && o.cad >= 0;
    if (cad_mat) {
      real* const cad = w + o.cad;
      const real snan = m1_snan();
      lane.for_bins(nb, [=](int32_t bi) { cad[bi] = snan; });
      lane.barrier();
      if (lead) {
        lane_lead_read(lane);
        const real* const ca = ws.ca;
        const real* const cx = ws.cx;
        const real* const cy = ws.cy;
        const real* const cttmp_c = w + o.cttmp;
        const real* const mask = ws.mask;
        for (int32_t id = 0; id < mdc; ++id) {
          if (!t_in_sector(id + 1, idcmin, idcmax, mdc) || mask[id] == real(0)) continue;
          int32_t ids[3] = {id, -1, -1};
          if (mp.fulcir || id > 0) ids[1] = id > 0 ? id - 1 : mdc - 1;
          if (mp.fulcir || id < mdc - 1) ids[2] = id < mdc - 1 ? id + 1 : 0;
          for (int32_t j = 0; j < 3; ++j) {
            if (ids[j] < 0) continue;
            const int32_t d = ids[j];
            for (int32_t is = 0; is < msc; ++is)
              cad[static_cast<int64_t>(LayoutPolicy::off(d, is, mdc, msc))] =
                  sph_cad(cadzero, ca[is], cx[is], cy[is], v.esin[d], v.ecos[d], cg1[is], dspher, dspher ? cttmp_c[d] : real(0));
          }
        }
        lane_lead_write(lane);
      }
      lane.barrier();
      lane_lanes_read_lead(lane);
    }

    // ---- WINDP1 frozen lookup: UFRIC, FPM; COMPDA(K,JUSTAR) = UFRIC (swancom1.ftn:3410-3421) ------------
    const int32_t iwind = mp.iwind, iwcap = mp.iwcap, wvar = mp.wvar;
    real ufric = real(1.e-15);
    if (iwind >= 1 && wpt) {
      ufric = ldg_ro(&wpt->ufric[wvar]);
      if (iwind != 4 && lead) {
        real* const pu = col_ptr(kM1TgtUSTAR);
        if (pu) *pu = ufric;
      }
    }

    // ---- Phase 1: SPREDT --------------------------------------------------------------------------------
    if (ldg_ro(&cs.predictor)) {
      const TCBins u2{base + static_cast<int64_t>(ldg_ro(&g.k[1]) - 1) * nb, mdc, msc};
      const TCBins u3{base + static_cast<int64_t>(ldg_ro(&g.k[2]) - 1) * nb, mdc, msc};
      uint32_t pred_cnt[1] = {0u};
      uint64_t pred_diag = kNoDiagPacked;
      transport_pred_run(g, st, mdc, nb, own, u2, u3, cg1, v.ecos, v.esin, ws, lane, pred_cnt[0], pred_diag);
      static constexpr int32_t kPredIds[1] = {kTCntPredClamp};
      lane.flush_counts_and_diag(cs.counters, kPredIds, pred_cnt, &cs.first_diag_packed, pred_diag, kNoDiagPacked);
    }

    // ---- Phase 2: SINTGRL (+ EMAX rescale, all moments, URSELL/BIPHAS, BRKPAR/FRABRE, JHS) --------------
    const real dep = ldg_ro(&v.dep2[kown]);
    const real fxd = ldg_ro(&p.frintf_x_ddir);
    const real frintf = ldg_ro(&p.frintf);
    {
      const real* const sp1 = v.sigpow6;
      const real* const sp2 = v.sigpow6 + msc;
      const real* const sp3 = v.sigpow6 + 2 * msc;
      const real* const sp5 = v.sigpow6 + 4 * msc;
      const real* const sh2 = v.sinh2 + kown * msc;
      real* const fs = ws.fs;
      real* const fs2 = w + o.fs2;
      lane.for_bins(msc, [=](int32_t is) {
        real s = real(0);
        for (int32_t id = 0; id < mdc; ++id) s = s + own_c(id, is);
        fs[is] = s;
      });
      lane.barrier();
      if (lead) {
        lane_lead_read(lane);
        real etot = real(0);
        for (int32_t is = 0; is < msc; ++is) etot = etot + fs[is] * sp2[is] * fxd;
        etot = etot + fs[msc - 1] * sp2[msc - 1] * fxd * mp.pwtail6 / frintf;
        real resc = real(0), fac = real(0);
        if constexpr (kHasCoastalNl) {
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
        }
        scal[kMS_Etot] = etot;
        scal[kMS_Resc] = resc;
        scal[kMS_Fac] = fac;
        lane_lead_write(lane);
      }
      lane.barrier();
      lane_lanes_read_lead(lane);
      const bool resc = kHasCoastalNl && scal[kMS_Resc] != real(0);
      if constexpr (kHasCoastalNl) {
        if (resc) {
          const real fac = scal[kMS_Fac];
          uint32_t clamp[2] = {0u, 0u};
          lane.for_bins(nb, [&](int32_t bi) {
            const int32_t is = bi / mdc, id = bi - is * mdc;
            const real x = fac * own(id, is);
            real nv;
            if (m1_max0_changed(x, FpProfile::is_prod, &nv)) ++clamp[0];
            // prod: the -0.0f -> +0.0f normalisation is a guard that changes bits: counted (AGENTS §3)
            else if (FpProfile::is_prod && math::detail::f32_to_u32(x) == 0x80000000u) ++clamp[1];
            own(id, is) = nv;
          });
          static constexpr int32_t kClampIds[2] = {kM1CntEmaxClamp, kM1CntEmaxNegZero};
          lane.flush_counts_and_diag(cs.counters, kClampIds, clamp, &cs.first_diag_packed, kNoDiagPacked, kNoDiagPacked);
          lane.barrier();
          lane.for_bins(msc, [=](int32_t is) {
            real s = real(0);
            for (int32_t id = 0; id < mdc; ++id) s = s + own_c(id, is);
            fs2[is] = s;
          });
          lane.barrier();
        }
      }
      const real etot_chk = scal[kMS_Etot];
      const real* const fsr = resc ? fs2 : fs;
      // Compute all 8 per-frequency moment terms in parallel across msc threads (eliminates 32 serial
      // sqrt + 96 serial divides on leader); w[0..8*msc-1] (or smem) is dead during Phase 2.
      real* const sbuf = (mws.smem && mws.smem_reals >= 8 * msc) ? mws.smem : w;
      if (etot_chk > real(0)) {
        lane.for_bins(msc, [=](int32_t is) {
          const real ad = fsr[is] * sp1[is] * fxd;
          const real ed = fs[is] * sp2[is] * fxd;
          const real s3 = sp3[is];
          const real sh = sh2[is];
          const real kw = kw1[is];
          sbuf[is] = ad;
          sbuf[msc + is] = ad * sp2[is];
          sbuf[2 * msc + is] = ad * s3;
          sbuf[3 * msc + is] = ad * sp5[is];
          sbuf[4 * msc + is] = ed / sqrt_r(kw);
          sbuf[5 * msc + is] = ed * kw;
          sbuf[6 * msc + is] = ad * s3 / sh;
          sbuf[7 * msc + is] = ed / sh;
        });
        lane.barrier();
      }
      if (lead) {
        lane_lead_read(lane);
        const real etot = etot_chk;
        real hs = real(0), ubot = real(0), tmbot = real(0);
        real abrbot = real(0.001f);  // SWAN 41.51 swancom1.ftn:5795 ABRBOT = 0.001 (SBOT IBOT = 3 reads it)
        real km_wam = real(10), km01 = real(10), sigm01 = real(10), sigm_10 = real(10);
        real actot, edrktot, ektot, etot1, etot2, etot4, sigm_wam;
        if (etot > real(0)) {
          actot = etot1 = etot2 = etot4 = edrktot = ektot = real(0);
          real ub2 = real(0), ab2 = real(0);
          for (int32_t is = 0; is < msc; ++is) {
            actot = actot + sbuf[is];
            etot1 = etot1 + sbuf[msc + is];
            etot2 = etot2 + sbuf[2 * msc + is];
            etot4 = etot4 + sbuf[3 * msc + is];
            edrktot = edrktot + sbuf[4 * msc + is];
            ektot = ektot + sbuf[5 * msc + is];
            ub2 = ub2 + sbuf[6 * msc + is];
            ab2 = ab2 + sbuf[7 * msc + is];
          }
          const int32_t l = msc - 1;
          const real ad_l = fsr[l] * sp1[l] * fxd;
          const real ed_l = fs[l] * sp2[l] * fxd;
          actot = actot + mp.pwtail5 * ad_l / frintf;
          etot1 = etot1 + mp.pwtail7 * ed_l * sp1[l] / frintf;
          edrktot = edrktot + mp.pwtail5 * ed_l / (sqrt_r(kw1[l]) * frintf);
          ektot = ektot + mp.pwtail8 * ed_l * kw1[l] / frintf;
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
          if (ub2 > real(0)) ubot = sqrt_r(ub2);
          if (ab2 > real(0)) abrbot = sqrt_r(real(2) * ab2);  // swancom1.ftn:5894
          if (ub2 > real(0) && ab2 > real(0)) {
            tmbot = mp.pi2 * sqrt_r(ab2 / ub2);
          } else {
            lane.count_add_u64(cs.counters, kTCntIntgrlUnderflow, 1ull);
          }
        } else {
          // Q2 (L0021): non-reset M_WCAP moments poisoned to sNaN under Q2 canary when ETOT <= 0
          const real q2 = (mp.canary & kM1CanaryQ2Moments) ? m1_snan() : real(0);
          actot = edrktot = ektot = etot1 = etot2 = etot4 = sigm_wam = q2;
          lane.count_add_u64(cs.counters, kM1CntQ2Zero, 1ull);
        }

        // SWAN 41.51 swancom1.ftn:5904-5940 URSELL / BIPHAS under the sweep-1 rule
        real urs = real(0), biph = real(0);
        if constexpr (kHasCoastalNl) {
          if (mp.itriad > 0) {
            const int32_t swpdir = v.sweep + 1;
            const int32_t ix1 = ldg_ro(&g.ix), iy1 = ldg_ro(&g.iy);
            const bool urs_rule = (swpdir == 1) || (swpdir == 2 && ix1 == 1) || (swpdir == 3 && iy1 == 1) ||
                                  (swpdir == 4 && ix1 == mp.mxc && iy1 == 1);
            if (urs_rule) {
              urs = nl_ursell(mp.grav, hs, sigm01, dep);
              biph = nl_biphas_t<kMutants>(mp.triad, urs);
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
        } else {
          cols[static_cast<int64_t>(kColURSELL) * np + kown] = real(0);
          cols[static_cast<int64_t>(kColBIPH) * np + kown] = real(0);
        }

        // BRKPAR + FRABRE (swancom1.ftn:5986-6013) + SSURF scalars
        real hm = real(100);
        real qb = cols[static_cast<int64_t>(kColQB) * np + kown];
        if constexpr (kHasCoastalNl) {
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
            m1_store_f64(scal + kMS_SurfTemp1Lo, ss.temp1);
            m1_store_f64(scal + kMS_SurfTemp2Lo, ss.temp2);
            lane.count_add_u64(cs.counters, ss.arm == 0 ? kM1CntSurfNone : (ss.arm == 1 ? kM1CntSurfBbLt1 : kM1CntSurfBbGe1), 1ull);
          }
        }

        // COMPDA writes in SWAN order (after WINDP1's JUSTAR write, so JPBOT aliasing col 1 wins!)
        cols[static_cast<int64_t>(kColUBOT) * np + kown] = ubot;
        cols[static_cast<int64_t>(kColTMBOT) * np + kown] = tmbot;
        cols[static_cast<int64_t>(kColHS) * np + kown] = hs;

        scal[kMS_Hm] = hm;
        scal[kMS_Qb] = qb;
        scal[kMS_Hs] = hs;
        scal[kMS_Ubot] = ubot;
        // SBOT CFBOT of IBOT 2/3 (swancom2.ftn:334-386; phys/m1pos_sbot.h), once per task, read by the SOURCE bins
        if constexpr (kHasCoastalNl) {
          if (mp.ibot >= 2) {
            if (mp.varfr != 0 && v.frcoef == nullptr) {
              scal[kMS_Cfbot] = real(0);
              lane.count_add_u64(cs.counters, kM1CntSbotDevUncovered, 1ull);  // VARFR plane not bound: fail closed
            } else {
              const real frc = mp.varfr != 0 ? ldg_ro(&v.frcoef[kown]) : mp.frc_const;
              const M1SbotCf sc = m1_sbot_unpack(m1_sbot_cfbot_packed(mp.ibot, frc, mp.pbot4, ubot, abrbot, mp.grav));
              scal[kMS_Cfbot] = sc.cfbot;
              lane.count_add_u64(cs.counters, kM1CntSbotCf, 1ull);
              if (sc.arm == 1) lane.count_add_u64(cs.counters, kM1CntSbotNewton, 1ull);
              if (sc.arm == 2) lane.count_add_u64(cs.counters, kM1CntSbotFw03, 1ull);
              if (sc.akn_default) lane.count_add_u64(cs.counters, kM1CntSbotAknDefault, 1ull);
              if (sc.noconv) lane.count_add_u64(cs.counters, kM1CntSbotNoConv, 1ull);
            }
          }
        } else {
          (void)abrbot;
        }
        scal[kMS_Actot] = actot;
        scal[kMS_Edrktot] = edrktot;
        scal[kMS_Ektot] = ektot;
        scal[kMS_Etot1] = etot1;
        scal[kMS_Etot2] = etot2;
        scal[kMS_Etot4] = etot4;
        scal[kMS_KmWam] = km_wam;
        scal[kMS_Km01] = km01;
        scal[kMS_SigmWam] = sigm_wam;
        scal[kMS_Sigm10] = sigm_10;
        scal[kMS_Sigm01] = sigm01;
        scal[kMS_Ursell] = urs;
        scal[kMS_Biphas] = biph;
        lane_lead_write(lane);
      }
      lane.barrier();
      lane_lanes_read_lead(lane);
    }

    // ---- Phase 2b: WNDPAR ALPM/ALIM1D + SWCAP IWCAP=7 WCAP(IS) ------------------------------------------
    if (iwind == 2 && wpt) {
      const int32_t idwmin = ldg_ro(&wpt->idwmin), idwmax = ldg_ro(&wpt->idwmax);
      const real wind10 = ldg_ro(&wpt->wind10[0]);
      const real sigpkd = ldg_ro(&wpt->sigpkd);
      if (lead) {
        lane_lead_read(lane);
        const real etotw = windp2_etotw(own_c, v.spcsig, msc, mdc, idwmin, idwmax, sigpkd, mp.frinth, frintf, mp.ddir, mp.pwtail6);
        int32_t arms = 0;
        scal[kMS_Alpm] = wndpar_alpm<M>(etotw, wind10, mp.grav, mp.pwind5, mp.pwind6abs, mp.pwind10, ldg_ro(&wpt->alpmd), &arms);
        lane.count_add_u64(cs.counters, kM1CntWndpar, 1ull);
        lane_lead_write(lane);
      }
      lane.barrier();
      lane_lanes_read_lead(lane);
      const real alpm = scal[kMS_Alpm];
      real* const alim1d = w + o.alim1d;
      const real* const spcsig = v.spcsig;
      lane.for_bins(msc, [=](int32_t is) { alim1d[is] = wndpar_alim1d<M>(alpm, kw1[is], cg1[is], spcsig[is], sigpkd); });
      lane.barrier();
    }
    if (lead && iwind >= 1) lane.count_add_u64(cs.counters, kM1CntWindTasks, 1ull);

    bool wcap_on = false;
    if (iwcap == 7) {
      WMoments mw;
      mw.actot = scal[kMS_Actot];
      mw.edrktot = scal[kMS_Edrktot];
      mw.ektot = scal[kMS_Ektot];
      mw.etot1 = scal[kMS_Etot1];
      mw.etot2 = scal[kMS_Etot2];
      mw.etot4 = scal[kMS_Etot4];
      mw.km_wam = scal[kMS_KmWam];
      mw.km01 = scal[kMS_Km01];
      mw.sigm_wam = scal[kMS_SigmWam];
      mw.sigm_10 = scal[kMS_Sigm10];
      mw.sigm01 = scal[kMS_Sigm01];
      mw.def = 0u;
      const real etot = scal[kMS_Etot];
      const bool drop_guard = kMutants && mp.mutant == kM1MutWcapGuard;
      wcap_on = swcap7_active(etot, mw, drop_guard);
      if (lead) lane.count_add_u64(cs.counters, wcap_on ? kM1CntWcapActive : kM1CntWcapSkipped, 1ull);
      if (wcap_on) {
        real* const wcap = w + o.wcap;
        const real* const spcsig = v.spcsig;
        const bool frozen = mp.frozen_p != 0 && v.fz_halfp != nullptr;
        const real* const fz_h = frozen ? (v.fz_halfp + (f_pt_off + kown) * msc) : nullptr;
        const real* const fz_p = frozen ? (v.fz_f2pow + (f_pt_off + kown) * msc) : nullptr;
        const real* const fz_f = frozen ? (v.fz_fac2 + (f_pt_off + kown) * msc) : nullptr;
        const real uf = ufric;
        lane.for_bins(msc, [=](int32_t is) {
          wcap[is] = swcap7_wcap<M>(own_c, is, mdc, spcsig[is], kw1[is], cg1[is], uf, etot, mw, mp.pi2, mp.ddir, mp.grav, mp.pwcap1,
                                    mp.brkd, frozen, frozen ? fz_h[is] : real(0), frozen ? fz_p[is] : real(0), frozen ? fz_f[is] : real(0));
        });
        lane.barrier();
      }
    }

    // ---- Phase 3a: Nonlinear prep (Triads LTA/DCTA_OTF, then DIA SWSNL2 behind Ursell gate) -------------
    LtaPrepared lta_prep;
    DctaPrepared dcta_prep;
    Snl2Prepared snl2_prep;
    if constexpr (kHasCoastalNl) {
      auto ac2_at = [=](int32_t id0, int32_t is0) -> real { return own_c(id0, is0); };
      const real urs = scal[kMS_Ursell];
      const real biph = scal[kMS_Biphas];
      const real smebrk = scal[kMS_Sigm01];
      if (mp.itriad > 0 && (mp.icur == 0 || cs.iter > 1)) {
        uint32_t tev = 0u;
        if (mp.itriad == 1) {
          const real* const qtl2 = v.lta_qtl2 + kown * (2 * msc);
          tev = lta_prepare<kMutants>(lane, mp.triad, mdc, msc, ac2_at, v.spcsig, qtl2, smebrk, urs, biph, idcmin, idcmax, w + o.tri_buf,
                                      w + o.nl_tmp, &lta_prep);
        } else if (mp.itriad == 5) {
          if (v.dcta_qtl2 != nullptr) {
            const real* const qtl2 = v.dcta_qtl2 + kown * static_cast<int64_t>(2 * mp.triad.msc4d);
            tev = dcta_prepare_with_qtl2<kMutants>(lane, mp.triad, mdc, msc, ac2_at, v.spcsig, v.qtl1, qtl2, smebrk, urs, biph, dep,
                                                   idcmin, idcmax, w + o.tri_buf, &dcta_prep);
          } else {
            real* const dcta_tmp =
                (mws.smem && static_cast<int64_t>(mws.smem_reals) >= dcta_otf_tmp_reals(msc, mp.triad.msc4d)) ? mws.smem : (w + o.nl_tmp);
            tev = dcta_prepare_otf<kMutants>(lane, mp.triad, mdc, msc, ac2_at, v.spcsig, kw1, cg1, v.qtl1, v.pair_is1, v.pair_is2, smebrk,
                                             urs, biph, dep, idcmin, idcmax, w + o.tri_buf, dcta_tmp, &dcta_prep);
            if (lead && (tev & kNlEvDctaPairs)) lane.count_add_u64(cs.counters, kM1CntDctaOtfRegen, 1ull);
          }
        }
        if (lead) lane.count_add_u64(cs.counters, (tev & kNlEvTriadUrsOn) ? kM1CntTriadActive : kM1CntTriadSkipped, 1ull);
      }
      if (mp.iquad == 2) {
        if (snl2_ursell_active(urs, mp.triad.ptriad[2])) {
          const uint32_t qev = snl2_prepare_compact<kMutants>(lane, mp.snl2, mdc, msc, ac2_at, v.spcsig, v.af11, dep, scal[kMS_KmWam],
                                                              idcmin, idcmax, w + o.nl_tmp, &snl2_prep);
          if (qev & kNlEvUncovered) {
            if (lead) lane.count_add_u64(cs.counters, kM1CntNlUncovered, 1ull);
            return;
          }
          if (lead) lane.count_add_u64(cs.counters, kM1CntSnl2Tasks, 1ull);
        } else {
          if (lead) lane.count_add_u64(cs.counters, kM1CntSnl2Skipped, 1ull);
        }
      }
    }

    // ---- Phase 3b: Fused per-bin SOURCE -> ACTION -> SOLPRE ---------------------------------------------
    {
      const int64_t k2m = static_cast<int64_t>(ldg_ro(&g.k[1]) - 1);
      const int64_t k3m = static_cast<int64_t>(ldg_ro(&g.k[2]) - 1);
      const int64_t k6m = static_cast<int64_t>(ldg_ro(&g.k[5]) - 1);
      const int64_t k7m = static_cast<int64_t>(ldg_ro(&g.k[6]) - 1);
      const TCBins u2{base + k2m * nb, mdc, msc};
      const TCBins u3{base + k3m * nb, mdc, msc};
      const TCBins u6{base + k6m * nb, mdc, msc};
      const TCBins u7{base + k7m * nb, mdc, msc};
      const real* const cg2 = v.cgo + k2m * msc;
      const real* const cg3 = v.cgo + k3m * msc;
      const real* const cg6 = v.cgo + k6m * msc;
      const real* const cg7 = v.cgo + k7m * msc;
      const bool sordup = (st_flags & kTSordup) != 0;
      const real rdx0 = ldg_ro(&g.rdx[0]), rdx1 = ldg_ro(&g.rdx[1]), rdy0 = ldg_ro(&g.rdy[0]), rdy1 = ldg_ro(&g.rdy[1]);

      const SbotEntry* const sbt = (kHasCoastalNl && mp.ibot >= 1 && v.sbot) ? (v.sbot + kown * msc) : nullptr;
      const bool sbot_cf = kHasCoastalNl && mp.ibot >= 2;  // IBOT 2/3: FACB = CFBOT * (SPCSIG/SINH(KD))**2 (swancom2.ftn:520)
      const real cfbot = sbot_cf ? scal[kMS_Cfbot] : real(0);
      SurfScalars ss{};
      if constexpr (kHasCoastalNl) {
        if (mp.isurf >= 1) {
          ss.temp1 = m1_load_f64(scal + kMS_SurfTemp1Lo);
          ss.temp2 = m1_load_f64(scal + kMS_SurfTemp2Lo);
        }
      }
      const int32_t idwmin = wpt ? ldg_ro(&wpt->idwmin) : 1;
      const int32_t idwmax = wpt ? ldg_ro(&wpt->idwmax) : 0;
      const real ctw = wpt ? ldg_ro(&wpt->ctw) : real(1);
      const real stw = wpt ? ldg_ro(&wpt->stw) : real(0);
      const real wind10 = wpt ? ldg_ro(&wpt->wind10[wvar]) : real(0);
      const real sigpkd = wpt ? ldg_ro(&wpt->sigpkd) : real(0);
      const real* const dirdis = (iwind == 2 && v.dirdis) ? (v.dirdis + (f_pt_off + kown) * mdc) : nullptr;
      const real* const alim1d_c = w + o.alim1d;
      const real* const wcap_c = w + o.wcap;
      const real* const spcsig = v.spcsig;
      const real* const ecos = v.ecos;
      const real* const esin = v.esin;
      const real* const mask_p = ws.mask;
      const real twopi = real(2) * mp.pi;
      const real facta = mp.pwind1 * mp.pi * (mp.pwind9 * mp.pwind9) * (mp.pwind11 * mp.pwind11) / (mp.grav * mp.grav);
      const real two_over_pi = real(2) / mp.pi;
      const bool dirdis_pow = mp.dirdis_pow != 0;

      // Hoist coslat only when spherical; construct only the chosen action struct inside its arm to cut register pressure!
      const bool use_direct_transport_action = !kHasAdddis && mp.kspher == 0 && !cad_mat;
      const real cl1 = mp.kspher ? ldg_ro(&v.coslat[kown]) : real(1);
      const real cl2 = mp.kspher ? ldg_ro(&v.coslat[k2m]) : real(1);
      const real cl3 = mp.kspher ? ldg_ro(&v.coslat[k3m]) : real(1);
      const real cl6 = (mp.kspher && sordup) ? ldg_ro(&v.coslat[k6m]) : real(1);
      const real cl7 = (mp.kspher && sordup) ? ldg_ro(&v.coslat[k7m]) : real(1);
      const real pnh = ldg_ro(&p.pnh), pn1 = ldg_ro(&p.pn1), pn2 = ldg_ro(&p.pn2);

      const real* const ca = ws.ca;
      const real* const cx = ws.cx;
      const real* const cy = ws.cy;
      const real* const cttmp_c = w + o.cttmp;
      const real* const cad_c = cad_mat ? (w + o.cad) : nullptr;
      auto cad_at = [=](int32_t id, int32_t is) -> real {
        if (cad_mat) return cad_c[static_cast<int64_t>(LayoutPolicy::off(id, is, mdc, msc))];
        return sph_cad(cadzero, ca[is], cx[is], cy[is], esin[id], ecos[id], cg1[is], dspher, dspher ? cttmp_c[id] : real(0));
      };

      uint32_t out_counts_packed = 0u, min_out_tag = 0xFFFFFFFFu;
      uint32_t src_cnt[2] = {0u, 0u};  // [0] = nonfinite, [1] = snl2_floor

      lane.for_bins(nb, [&](int32_t bi) {
        const int32_t is = bi / mdc, id = bi - is * mdc;
        const int64_t bo = static_cast<int64_t>(LayoutPolicy::off(id, is, mdc, msc));
        const real ac2cen = own_c(id, is);
        const bool insec = t_in_sector(id + 1, idcmin, idcmax, mdc);

        // ---- SOURCE (SWAN 41.51 swancom1.ftn:7293-7630) ----
        real s_ra = real(0), s_da = real(0);
        real d0s = real(0), d1s = real(0), d1b = real(0);
        real g0 = real(0), g1 = real(0);
        real r0q = real(0), r1q = real(0), r0t = real(0), r1t = real(0);
        bool groww = false;

        // 1. SBOT (IBOT=1)
        if constexpr (kHasCoastalNl) {
          if (insec && sbt) {
            const SbotEntry e = sbt[is];
            if (e.on) {
              real f = sbot_cf ? math::detail::mul_f(cfbot, e.facb) : e.facb;
              if constexpr (kMutants) {
                if (mp.mutant == kM1MutSbotCoef) f = f * real(1.00000095367431640625);
              }
              sbot_bin(f, s_da, d1b);
            }
          }
          // 2. SSURF (ISURF=1)
          if (insec && mp.isurf >= 1) ssurf_bin(ss, ac2cen, s_ra, s_da, d0s, d1s);
        }

        // 3. WIND (IWIND=2 WNDPAR or IWIND=5 SWIND5)
        if (iwind == 2) {
          const real cosdif = ecos[id] * ctw + esin[id] * stw;
          real alimw = real(0);
          if (w_in_range(id, idwmin, idwmax, mdc)) {
            const real dd = (dirdis_pow && dirdis) ? dirdis[id] : two_over_pi * (cosdif * cosdif);
            alimw = alim1d_c[is] * dd;
            groww = ac2cen <= alimw;
          }
          if (insec) {
            const WndparBin r = wndpar_bin(groww, ac2cen, alimw, cosdif, spcsig[is], sigpkd, wind10, kw1[is], facta, twopi, mp.pwind2,
                                           mp.pwind3, mp.pwind4, mp.pwind9, mp.grav);
            s_ra = s_ra + r.exp_;
            s_da = s_da + r.imp_;
            g0 = g0 + r.exp_;
            g1 = g1 - r.imp_;
          }
        } else if (iwind == 5) {
          if (insec && w_in_range(id, idwmin, idwmax, mdc)) {
            const real cosdif = ecos[id] * ctw + esin[id] * stw;
            const real temp3 = swind5_temp3(ufric, kw1[is], spcsig[is], iwcap);
            const real swineb = swind5_swineb(temp3, cosdif, spcsig[is], iwcap);
            const real wterm = swineb * ac2cen;
            s_ra = s_ra + wterm;
            g0 = g0 + wterm;
          }
        }
        if (o.groww >= 0) w[o.groww + bo] = groww ? real(1) : real(0);

        // 4. SWCAP (IWCAP=7)
        if (wcap_on && insec) s_da = s_da + wcap_c[is];

        // 5. TRIADS (SWLTA / SWDCTA) + 6. SWSNL2 (DIA)
        if constexpr (kHasCoastalNl) {
          if (insec) {
            if (lta_prep.active) {
              lta_bin(mp.triad, lta_prep, mdc, id, is, spcsig[is], cg1[is], ac2cen, s_ra, s_da, r0t, r1t);
            } else if (dcta_prep.active) {
              dcta_bin(dcta_prep, mdc, id, is, cg1[is], ac2cen, s_ra, s_da, r0t, r1t);
            }
            if (snl2_prep.active) {
              int32_t j_sec = 0;
              if (snl2_sector_j(id, idcmin, idcmax, mdc, &j_sec)) {
                bool fhit = false;
                snl2_bin(mp.snl2, snl2_prep, is + 1, j_sec, spcsig[is], ac2cen, s_ra, s_da, r0q, r1q, &fhit);
                if (fhit) ++src_cnt[1];
              }
            }
          }
        }

        if (!m1_finite(s_ra) || !m1_finite(s_da)) ++src_cnt[0];

        // ---- ACTION (exact SWAN order: SOURCE -> FXY -> STRSD) ----
        real imatra = s_ra, imatda = s_da, imatla = real(0), imatua = real(0);
        real t01 = real(0), t11 = real(0), t02 = real(0), t12 = real(0);
        if (use_direct_transport_action) {
          ActionScalars t_act{};
          t_act.mdc = mdc;
          t_act.msc = msc;
          t_act.nb = nb;
          t_act.idcmin = idcmin;
          t_act.idcmax = idcmax;
          t_act.fulcir = mp.fulcir;
          t_act.nstatc = p.nstatc;
          t_act.sordup = sordup;
          t_act.cadzero = cadzero;
          t_act.rdx0 = rdx0;
          t_act.rdx1 = rdx1;
          t_act.rdy0 = rdy0;
          t_act.rdy1 = rdy1;
          t_act.params = &p;
          transport_action_bin<LayoutPolicy, FpProfile, Lane, kMutants>(
              bi, id, is, t_act, own_c, u2, u3, u6, u7, v.ac1, 0, cg1, cg2, cg3, cg6, cg7, ecos, esin, w, lane, imatra, imatda, imatla,
              imatua, out_counts_packed, min_out_tag, s_ra, s_da);
        } else {
          M1ActionScalars m_act{};
          m_act.mdc = mdc;
          m_act.msc = msc;
          m_act.nb = nb;
          m_act.idcmin = idcmin;
          m_act.idcmax = idcmax;
          m_act.fulcir = mp.fulcir;
          m_act.sordup = sordup;
          m_act.cadzero = cadzero;
          m_act.kspher = mp.kspher != 0;
          m_act.omit_coslat = kMutants && mp.mutant == kM1MutCoslatOmit;
          m_act.mut_bsbt = kMutants && mp.mutant == kM1MutBsbtCoef;
          m_act.rdx0 = rdx0;
          m_act.rdx1 = rdx1;
          m_act.rdy0 = rdy0;
          m_act.rdy1 = rdy1;
          m_act.cl1 = cl1;
          m_act.cl2 = cl2;
          m_act.cl3 = cl3;
          m_act.cl6 = cl6;
          m_act.cl7 = cl7;
          m_act.pnh = pnh;
          m_act.pn1 = pn1;
          m_act.pn2 = pn2;
          m1pos_action_bin<LayoutPolicy, kMutants>(bi, id, is, m_act, own_c, u2, u3, u6, u7, cg1, cg2, cg3, cg6, cg7, ecos, esin, mask_p,
                                                   cad_at, lane, imatra, imatda, imatla, imatua, t01, t11, t02, t12, out_counts_packed,
                                                   min_out_tag);
        }

        // ---- SOLPRE (swancom1.ftn:6182-6225: under-relaxation ALFA + non-FULCIR identity + AC2OLD) ----
        if (mp.pn30 > real(0) && p.nstatc == 0 && insec) {
          const real as = mp.pn30 * spcsig[is];
          imatda = imatda + as;
          imatra = imatra + as * ac2cen;
        }
        transport_solpre_bin(id, is, mp.fulcir, own_c, mask_p, lane, imatra, imatda, imatla, imatua);
        if (o.aold >= 0) w[o.aold + bo] = ac2cen;

        w[bo] = imatra;
        w[nb + bo] = imatda;
        w[2 * nb + bo] = imatla;
        w[3 * nb + bo] = imatua;
        if constexpr (kHasAdddis) {
          if (mp.ladds) {
            w[o.d0s + bo] = d0s;
            w[o.d1s + bo] = d1s;
            w[o.d1b + bo] = d1b;
            w[o.g0 + bo] = g0;
            w[o.g1 + bo] = g1;
            w[o.r0q + bo] = r0q;
            w[o.r1q + bo] = r1q;
            w[o.r0t + bo] = r0t;
            w[o.r1t + bo] = r1t;
            w[o.t01 + bo] = t01;
            w[o.t11 + bo] = t11;
            w[o.t02 + bo] = t02;
            w[o.t12 + bo] = t12;
          }
        }
      });
      lane.barrier();
      {
        static constexpr int32_t kSrcIds[2] = {kM1CntNonFinite, kM1CntSnl2Floor};
        lane.flush_counts_and_diag(cs.counters, kSrcIds, src_cnt, &cs.first_diag_packed, kNoDiagPacked, kNoDiagPacked);
      }
      if (!mp.fulcir) {
        const uint32_t out_cnt[2] = {out_counts_packed & 0xFFFFu, out_counts_packed >> 16};
        const uint64_t out_diag = (min_out_tag != 0xFFFFFFFFu)
                                      ? ((static_cast<uint64_t>(static_cast<uint32_t>(srank >= 0 ? srank : 0)) << 32) |
                                         (static_cast<uint64_t>(kPhaseAction) << 28) | static_cast<uint64_t>(min_out_tag))
                                      : kNoDiagPacked;
        static constexpr int32_t kOutIds[2] = {kTCntStrsdLowOut, kTCntStrsdUpOut};
        lane.flush_counts_and_diag(cs.counters, kOutIds, out_cnt, &cs.first_diag_packed, out_diag, kNoDiagPacked);
      }
      if (lead) lane.count_add_u64(cs.counters, kTCntSolved, 1ull);
    }

    // ---- Phase 4: SOLMAT + RESCALE ----------------------------------------------------------------------
    {
      const TBins ra{w, mdc, msc}, da{w + nb, mdc, msc}, la{w + 2 * nb, mdc, msc}, ua{w + 3 * nb, mdc, msc};
      uint32_t p4_cnt[3] = {0u, 0u, 0u};
      uint64_t p4_diag = kNoDiagPacked;
      lane.for_bins(msc, [&](int32_t is) {
        transport_solmat_freq(is, mdc, idcmin, idcmax, srank, own, ra, da, la, ua, p4_cnt[0], p4_diag);
        transport_rescale_freq(is, mdc, idcmin, idcmax, srank, own, lane, p4_cnt[1], p4_cnt[2], p4_diag);
      });
      static constexpr int32_t kP4Ids[3] = {kTCntPivotGuard, kTCntNegBins, kTCntRescaledRows};
      lane.flush_counts_and_diag(cs.counters, kP4Ids, p4_cnt, &cs.first_diag_packed, p4_diag, kNoDiagPacked);
      lane.barrier();
    }

    // ---- Phase 5: Unified Non-Contracted ADDDIS (strict + prod bitwise parity!) -------------------------
    if constexpr (kHasAdddis) {
      if (mp.ladds) {
        const real ddir_a = mp.ddir, frintf_a = mp.frintf;
        const real* const spcsig_a = v.spcsig;
        const real* const mask_p = ws.mask;
        const bool fulcir_a = mp.fulcir != 0;
        real* const leakp = lead ? col_ptr(kM1TgtLEAK) : nullptr;
        uint32_t zbad = 0u;
        lane.for_bins(nb, [&](int32_t bi) {
          const int32_t isc = bi / mdc, idc = bi - isc * mdc;
          if (mask_p[idc] == real(0)) return;
          const real dsdd = m1_ad_mul(m1_ad_mul(ddir_a, frintf_a), spcsig_a[isc]);
          const real sdsdd = m1_ad_mul(dsdd, spcsig_a[isc]);
          const int32_t idm = (idc - 1 + mdc) % mdc, idp = (idc + 1) % mdc;
          const real act1 = own_c(idc, isc);
          const real s2 = isc == 0 ? real(0) : spcsig_a[isc - 1];
          const real act2 = isc == 0 ? real(0) : own_c(idc, isc - 1);
          const real s3 = isc == msc - 1 ? real(0) : spcsig_a[isc + 1];
          const real act3 = isc == msc - 1 ? real(0) : own_c(idc, isc + 1);
          const real act4 = (!fulcir_a && idc == 0) ? real(0) : own_c(idm, isc);
          const real act5 = (!fulcir_a && idc == mdc - 1) ? real(0) : own_c(idp, isc);
          const real zdr = m1_ad_mul(sdsdd, m1_ad_add(real(0), m1_ad_mul(real(0), act1)));
          const real ztr = m1_ad_mul(
              dsdd, m1_ad_add(m1_ad_add(m1_ad_add(real(0), m1_ad_mul(m1_ad_mul(real(0), spcsig_a[isc]), act1)),
                                        m1_ad_mul(m1_ad_mul(real(0), s2), act2)),
                              m1_ad_mul(m1_ad_mul(real(0), s3), act3)));
          const bool fin = m1_finite(act1) && m1_finite(act4) && m1_finite(act5);
          if (!fin || math::detail::f32_to_u32(zdr) != 0u || math::detail::f32_to_u32(ztr) != 0u) zbad = 1u;
        });
        if (lead) {
          const uint32_t lb = leakp ? math::detail::f32_to_u32(*leakp) : 0u;
          scal[kMS_AdddisSerial] = (lb == 0x80000000u || (lb & 0x7F800000u) == 0x7F800000u) ? real(1) : real(0);
          lane_lead_write(lane);
        }
        lane.barrier();
        lane_lanes_read_lead(lane);
        const bool use_serial = lane.any(zbad != 0u) || scal[kMS_AdddisSerial] != real(0) || mp.adddis_path == kM1AdddisPathForceSerial;
        if (use_serial) {
          if (lead) {
            lane_lead_read(lane);
            m1pos_adddis_serial<LayoutPolicy>(own_c, spcsig_a, mdc, msc, mp, mask_p, w, wcap_on, idcmin, idcmax, col_ptr);
            lane.count_add_u64(cs.counters, kM1CntAdddisSerial, 1ull);
            lane.count_add_u64(cs.counters, kM1CntAdddis, 1ull);
            lane_lead_write(lane);
          }
          lane.barrier();
        } else {
          // Pass 2 (parallel over nb): compute all 8 live ACONTR terms with explicit m1_ad_mul/m1_ad_add
          const real* const wcap_a = w + o.wcap;
          lane.for_bins(nb, [&](int32_t bi) {
            const int32_t isc = bi / mdc, idc = bi - isc * mdc;
            if (mask_p[idc] == real(0)) return;
            const real dsdd = m1_ad_mul(m1_ad_mul(ddir_a, frintf_a), spcsig_a[isc]);
            const real sdsdd = m1_ad_mul(dsdd, spcsig_a[isc]);
            const int32_t idm = (idc - 1 + mdc) % mdc, idp = (idc + 1) % mdc;
            const real act1 = own_c(idc, isc);
            const real act4 = (!fulcir_a && idc == 0) ? real(0) : own_c(idm, isc);
            const real act5 = (!fulcir_a && idc == mdc - 1) ? real(0) : own_c(idp, isc);
            const int64_t bo = static_cast<int64_t>(LayoutPolicy::off(idc, isc, mdc, msc));
            const bool insec = t_in_sector(idc + 1, idcmin, idcmax, mdc);
            const real dc1 = (wcap_on && insec) ? m1_ad_add(real(0), wcap_a[isc]) : real(0);
            const real c_dis1 = m1_ad_mul(sdsdd, m1_ad_add(real(0), m1_ad_mul(dc1, act1)));
            const real c_dis2 = m1_ad_mul(sdsdd, m1_ad_add(w[o.d0s + bo], m1_ad_mul(w[o.d1s + bo], act1)));
            const real c_dis3 = m1_ad_mul(sdsdd, m1_ad_add(real(0), m1_ad_mul(w[o.d1b + bo], act1)));
            const real c_gen1 = m1_ad_mul(sdsdd, m1_ad_add(w[o.g0 + bo], m1_ad_mul(w[o.g1 + bo], act1)));
            const real c_red1 = m1_ad_mul(sdsdd, m1_ad_add(w[o.r0q + bo], m1_ad_mul(w[o.r1q + bo], act1)));
            const real c_red2 = m1_ad_mul(sdsdd, m1_ad_add(w[o.r0t + bo], m1_ad_mul(w[o.r1t + bo], act1)));
            const real c_tr1 = m1_ad_mul(sdsdd, m1_ad_add(w[o.t01 + bo], m1_ad_mul(w[o.t11 + bo], act1)));
            const real imatla = w[2 * nb + bo], imatua = w[3 * nb + bo];
            const real c_tr2 =
                m1_ad_mul(sdsdd, m1_ad_add(m1_ad_add(m1_ad_add(w[o.t02 + bo], m1_ad_mul(w[o.t12 + bo], act1)), m1_ad_mul(imatla, act4)),
                                           m1_ad_mul(imatua, act5)));
            // Overwrite 8 disjoint workspace arrays in place
            w[o.d1s + bo] = c_dis1;
            w[o.d0s + bo] = c_dis2;
            w[o.d1b + bo] = c_dis3;
            w[o.g0 + bo] = c_gen1;
            w[o.r0q + bo] = c_red1;
            w[o.r0t + bo] = c_red2;
            w[o.t01 + bo] = c_tr1;
            w[o.t02 + bo] = c_tr2;
          });
          lane.barrier();
          // Pass 3 (9 parallel lanes in warp 0): exact SWAN (ISC outer, IDC inner) order with kFold=12 preloads.
          // Every operand is already rounded (no product in reach), so plain ch_add/ch_sub cannot contract in prod!
          lane.for_bins(9, [&](int32_t k) {
            constexpr int32_t kFold = 12;
            real acc = real(0);
            const real* const src = w + (k == 0 ? o.d1s : k == 1 ? o.d0s : k == 2 ? o.d1b : k == 3 ? o.g0 : k == 4 ? o.r0q : k == 5 ? o.r0t : k == 6 ? o.t01 : o.t02);
            for (int32_t isc = 0; isc < msc; ++isc) {
              for (int32_t id0 = 0; id0 < mdc; id0 += kFold) {
                real mk[kFold];
                SWG_M1_UNROLL
                for (int32_t u = 0; u < kFold; ++u) mk[u] = (id0 + u < mdc) ? mask_p[id0 + u] : real(0);
                if (k < 8) {
                  real v0[kFold];
                  SWG_M1_UNROLL
                  for (int32_t u = 0; u < kFold; ++u) {
                    const int32_t idc = id0 + u;
                    v0[u] = (idc < mdc) ? src[static_cast<int64_t>(LayoutPolicy::off(idc, isc, mdc, msc))] : real(0);
                  }
                  SWG_M1_UNROLL
                  for (int32_t u = 0; u < kFold; ++u) {
                    if (mk[u] == real(0)) continue;
                    acc = m1_ch_add(acc, k >= 4 ? m1_ad_abs(v0[u]) : v0[u]);
                  }
                } else {
                  // k == 8: ARADSTR chain (all 8 live terms + exact IEEE +0 identity for REDS 3..4)
                  SWG_M1_UNROLL
                  for (int32_t u = 0; u < kFold; ++u) {
                    if (mk[u] == real(0)) continue;
                    const int32_t idc = id0 + u;
                    const int64_t bo = static_cast<int64_t>(LayoutPolicy::off(idc, isc, mdc, msc));
                    acc = m1_ch_sub(acc, w[o.d1s + bo]);
                    acc = m1_ch_sub(acc, w[o.d0s + bo]);
                    acc = m1_ch_sub(acc, w[o.d1b + bo]);
                    acc = m1_ch_add(acc, w[o.g0 + bo]);
                    acc = m1_ch_add(acc, w[o.r0q + bo]);
                    acc = m1_ch_add(acc, w[o.r0t + bo]);
                    acc = m1_ch_add(acc, real(0));  // REDS(3..4) + (+0): maps -0 -> +0 (idempotent)
                    acc = m1_ch_sub(acc, w[o.t01 + bo]);
                    acc = m1_ch_sub(acc, w[o.t02 + bo]);
                    acc = m1_ad_abs(acc);
                  }
                }
              }
            }
            scal[kMS_Chain0 + k] = acc;
          });
          lane.barrier();
          if (lead) {
            lane_lead_read(lane);
            m1pos_adddis_store(scal[kMS_Chain0 + 0], scal[kMS_Chain0 + 1], scal[kMS_Chain0 + 2], scal[kMS_Chain0 + 3],
                               scal[kMS_Chain0 + 4], scal[kMS_Chain0 + 5], scal[kMS_Chain0 + 6], scal[kMS_Chain0 + 7],
                               scal[kMS_Chain0 + 8], col_ptr);
            lane.count_add_u64(cs.counters, kM1CntAdddis, 1ull);
            lane_lead_write(lane);
          }
          lane.barrier();
        }
      }
    }

    // ---- Phase 6: PHILIM (PNUMS(20) < 100 && MSC > 3) -> WINDP3 (IWIND 1/2) -----------------------------
    if constexpr (kHasCoastalNl) {
      if (mp.limiter && !(kMutants && mp.mutant == kM1MutNoLimiter)) {
        const real* const mask_p = ws.mask;
        const real qb_loc = scal[kMS_Qb];
        const bool low_on = qb_loc < mp.pn28;
        const real* const spcsig = v.spcsig;
        uint32_t lim[2] = {0u, 0u};
        lane.for_bins(nb, [&](int32_t bi) {
          const int32_t is = bi / mdc, id = bi - is * mdc;
          if (mask_p[id] == real(0)) return;
          const real k = kw1[is];
          const real dac2mx = std::fabs((mp.pn20 * real(0.0081)) / (real(2) * spcsig[is] * (k * k * k) * cg1[is]));
          const int64_t bo = static_cast<int64_t>(LayoutPolicy::off(id, is, mdc, msc));
          const real aold = w[o.aold + bo];
          real a = own(id, is);
          if (a > aold + dac2mx) {
            a = aold + dac2mx;
            own(id, is) = a;
            ++lim[0];
          }
          if (low_on && a < aold - dac2mx) {
            own(id, is) = aold - dac2mx;
            ++lim[1];
          }
        });
        static constexpr int32_t kLimIds[2] = {kM1CntLimitUp, kM1CntLimitDown};
        lane.flush_counts_and_diag(cs.counters, kLimIds, lim, &cs.first_diag_packed, kNoDiagPacked, kNoDiagPacked);
        lane.barrier();
      }
    }

    if ((iwind == 1 || iwind == 2) && wpt) {
      const int32_t idwmin = ldg_ro(&wpt->idwmin), idwmax = ldg_ro(&wpt->idwmax);
      const real ctw = ldg_ro(&wpt->ctw), stw = ldg_ro(&wpt->stw);
      const real* const alim1d_c = w + o.alim1d;
      const real* const groww_c = w + o.groww;
      const real* const dirdis = v.dirdis ? (v.dirdis + (f_pt_off + kown) * mdc) : nullptr;
      const real* const ecos = v.ecos;
      const real* const esin = v.esin;
      const bool dirdis_pow = mp.dirdis_pow != 0;
      const real two_over_pi = real(2) / mp.pi;
      uint32_t w3_cnt[1] = {0u};
      lane.for_bins(nb, [&](int32_t bi) {
        const int32_t is = bi / mdc, id = bi - is * mdc;
        if (!t_in_sector(id + 1, idcmin, idcmax, mdc)) return;
        const int64_t bo = static_cast<int64_t>(LayoutPolicy::off(id, is, mdc, msc));
        real alimw = real(0);
        if (w_in_range(id, idwmin, idwmax, mdc)) {
          const real cosdif = ecos[id] * ctw + esin[id] * stw;
          alimw = alim1d_c[is] * ((dirdis_pow && dirdis) ? dirdis[id] : two_over_pi * (cosdif * cosdif));
        }
        const bool gw = groww_c[bo] != real(0);
        const real ac2cen = own(id, is);
        if (gw && ac2cen > alimw) {
          own(id, is) = alimw;
          ++w3_cnt[0];
        }
        if (!gw && ac2cen < alimw) {
          own(id, is) = alimw;
          ++w3_cnt[0];
        }
      });
      static constexpr int32_t kW3Ids[1] = {kM1CntWindp3Clamp};
      lane.flush_counts_and_diag(cs.counters, kW3Ids, w3_cnt, &cs.first_diag_packed, kNoDiagPacked, kNoDiagPacked);
    }
    }  // else (!kIsSmemFast)
  }
};

}  // namespace phys

using phys::M1FastVariant;
using phys::M1PosFastViews;
using phys::M1PosPointFn;

}  // namespace swg
