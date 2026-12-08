// Triad source terms SWLTA (ITRIAD = 1) and SWDCTA (ITRIAD = 5, collinear), plus SINTGRL NL moments,
// Ursell / biphase update, REDC0/1(:,:,2) outputs, and on-the-fly wet-point DCTA QTL2 regeneration (R1 <= 7.2 GB).
// Provenance:
//   SWAN 41.51 swancom1.ftn:5785-5885, 5904-5919 SINTGRL (KM_WAM, SIGM01, URSELL, BIPHAS)
//   SWAN 41.51 swancom4.ftn:3611-3704            FAC3WW  (DCTA collinear QTRI1, QTRI2)
//   SWAN 41.51 swancom4.ftn:3711-4107            SWLTA   (LTA + REDC0/1(:,:,2) :4097,4101)
//   SWAN 41.51 swancom4.ftn:4127-4404            SWDCTA  (DCTA + REDC0/1(:,:,2) :4391,4396)
//
// Operation order = gfortran -O object code of the pinned oracle (left-to-right, no contraction, per-site
// maxss order via gt_sel). Transcendentals use swg::math::strict in every profile (NUMERIC §6.4).
// Compile-time mutant isolation: template<bool kMutants> compiles ALL mutant arms out when kMutants == false.
#pragma once
#include <cstdint>

#include "core/fn.h"
#include "core/policy.h"
#include "math/bits.h"
#include "math/strict.h"
#include "phys/snl2.h"

namespace swg {

struct TriadConst {
  int32_t itriad = 0;                 // 1 (LTA) or 5 (DCTA collinear); anything else is refused at admission
  real ptriad[10] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
  real pi = 0, grav = 0, ddir = 0, frintf = 0;
  // LTA (FAC3WW ITRIAD = 1 arm, swancom4.ftn:3306-3345); index [0] = (2)/(2,1), [1] = (3)/(3,1), [2] = (3,2)
  int32_t isp[2] = {0, 0}, isp1[2] = {0, 0};
  real wisp[2] = {0, 0}, wisp1[2] = {0, 0};
  int32_t ism[3] = {0, 0, 0}, ism1[3] = {0, 0, 0};
  real wism[3] = {0, 0, 0}, wism1[3] = {0, 0, 0};
  int32_t idw = -1;                   // SWLTA IDW (swancom4.ftn:3968-3974): NINT(PWDTH/(2*DDIR))
  int32_t fulcir = 1;
  int32_t lta_rows = 0;               // rows of SA / SA3: MSC + MAX(ISP1(2), ISP1(3))
  // DCTA
  int32_t msc4d = 0;
  int32_t mutant = 0;                 // validation-only (kMutants=true): 2 = DCTA QTRI2 weight swap,
                                      // 3 = LTA Ursell branch inverted, 4 = BIPHAS tanhf arg perturbed
};

// ---------------------------------------------------------------------------------------------------------
// SINTGRL moments used by the NL terms. SWAN 41.51 swancom1.ftn:5785-5885, 6025-6026 SINTGRL:
//   KMESPC = KM_WAM, SMEBRK = SIGM01. fs_pre = SUM(AC2,DIM=1) on SINTGRL entry (ETOT_DSIG, :5803) and
//   fs_post = the same after the optional EMAX rescale (ACTOT_DSIG, :5841); etot = ETOT after the rescale.
struct NlMoments {
  real kmespc = real(10), smebrk = real(10);
  bool etot_pos = false;
};

SWG_FN NlMoments nl_moments(int32_t msc, const real* fs_pre, const real* fs_post, real etot, const real* sigpow1, const real* sigpow2,
                            const real* kwave1, const real* pwtail, real frintf, real ddir) {
  NlMoments m;                          // KM_WAM = 10., SIGM01 = 10. (5785, 5788)
  if (!(etot > real(0))) return m;      // 5831
  m.etot_pos = true;
  const real fxd = frintf * ddir;       // FRINTF_X_DDIR (5802)
  real etot1 = real(0), edrk = real(0);
  for (int32_t is = 0; is < msc; ++is) etot1 = etot1 + (fs_post[is] * sigpow1[is] * fxd) * sigpow2[is];  // 5841,5843,5854
  for (int32_t is = 0; is < msc; ++is) edrk = edrk + (fs_pre[is] * sigpow2[is] * fxd) / sqrt_r(kwave1[is]);  // 5803,5847,5858
  const real ed_msc = fs_pre[msc - 1] * sigpow2[msc - 1] * fxd;  // ETOT_DSIG(MSC)
  etot1 = etot1 + pwtail[6] * ed_msc * sigpow1[msc - 1] / frintf;         // 5867-5868
  edrk = edrk + pwtail[4] * ed_msc / (sqrt_r(kwave1[msc - 1]) * frintf);  // 5871-5872
  if (etot1 > real(0)) m.smebrk = etot1 / etot;                           // 5879
  if (edrk > real(0)) {                                                   // 5882-5883 (x)**2. -> x*x
    const real r = etot / edrk;
    m.kmespc = r * r;
  }
  return m;
}

// SWAN 41.51 swancom1.ftn:5904-5919 SINTGRL: URSELL / BIPHAS (IBIPH = 1) under the sweep-1 rule.
SWG_FN real nl_ursell(real grav, real hs, real sigm01, real dep) {
  return (grav * hs) / (real(2.82842708) * (sigm01 * sigm01) * (dep * dep));  // 2.*SQRT(2.) folded; **2 = x*x
}

template <bool kMutants = true>
SWG_FN real nl_biphas_t(const TriadConst& t, real ursell) {
  real arg = t.ptriad[3] / ursell;
  if constexpr (kMutants) {
    if (t.mutant == 4) arg = arg * real(1.0001);
  }
  return real(0.5) * t.pi * (math::strict::tanhf(arg) - real(1));
}

// Legacy non-template entry point kept for nl_point.h (validation binary only).
SWG_FN real nl_biphas(const TriadConst& t, real ursell) { return nl_biphas_t<true>(t, ursell); }

SWG_FN int64_t lta_scratch_reals(const TriadConst& t, int32_t mdc, int32_t msc) {
  return 2 * static_cast<int64_t>(mdc) * t.lta_rows + msc;  // SA, SA3, ED
}
SWG_FN int64_t dcta_scratch_reals(int32_t mdc, int32_t msc) { return 2 * static_cast<int64_t>(mdc) * msc; }  // SAN, SAP
// On-the-fly DCTA temporary buffer (reusable with DIA scratch after dcta_prepare finishes): kp[msc] + qtl2[2*msc4d].
SWG_FN int64_t dcta_otf_tmp_reals(int32_t msc, int32_t msc4d) { return static_cast<int64_t>(msc) + 2 * static_cast<int64_t>(msc4d); }

// ---------------------------------------------------------------------------------------------------------
// On-the-fly wet-point DCTA QTL2 regeneration (SWAN 41.51 swancom4.ftn:3630-3700 FAC3WW).
// Eliminates the 3.97 GB QTRI2 table at 10^6 points (R1 <= 7.2 GB). Uses device-resident KWAVE(:,1), CGO(:,1),
// DEP2, QTRI1(MSC4D,2) and pair_is1/pair_is2 (0-based IS1<IS2 for each pair j=0..msc4d-1).
// Non-contracted mul_f/add_f for K3 interpolation guarantees bitwise parity (0 diffs) with host FAC3WW in
// BOTH strict AND prod profiles. Only msc calls to strict::powf(kw1[is], p) per active wet point.
template <class Lane>
SWG_FN void dcta_regen_qtl2(Lane& lane, int32_t msc, int32_t m4, real p, real dep, const real* kw1, const real* cg1, const real* qtl1,
                            const int16_t* pair_is1, const int16_t* pair_is2, real* kp_tmp, real* qtl2_out) {
  lane.for_bins(msc, [=](int32_t is) { kp_tmp[is] = math::strict::powf(ldg_ro(&kw1[is]), p); });
  lane.barrier();
  lane.for_bins(m4, [=](int32_t j) {
    const real wis = ldg_ro(&qtl1[j]);
    const int32_t is3 = static_cast<int32_t>(ldg_ro(&qtl1[j + m4]));
    if (is3 == 0) {
      qtl2_out[j] = real(0);
      qtl2_out[j + m4] = real(0);
      return;
    }
    const int32_t is1 = static_cast<int32_t>(ldg_ro(&pair_is1[j]));
    const int32_t is2 = static_cast<int32_t>(ldg_ro(&pair_is2[j]));
    const real k1 = ldg_ro(&kw1[is1]);
    const real k2 = ldg_ro(&kw1[is2]);
    const real cg_1 = ldg_ro(&cg1[is1]);
    const real cg_2 = ldg_ro(&cg1[is2]);
    const real one_m_wis = math::detail::sub_f(real(1), wis);
    const real k3 = math::detail::add_f(math::detail::mul_f(one_m_wis, ldg_ro(&kw1[is3 - 1])),
                                        math::detail::mul_f(wis, ldg_ro(&kw1[is3])));
    const real km = math::detail::add_f(math::detail::add_f(k1, k2), k3) / real(3);
    real a = math::detail::mul_f(km, dep);
    real ft;
    if (a > real(6)) {
      ft = real(1) / a;
    } else {
      a = math::detail::mul_f(a, a);
      ft = real(1) / (real(1) + a / (real(3) + a / (real(5) + a / (real(7) + a / (real(9) + a / real(11))))));
    }
    const real ft2 = math::detail::mul_f(ft, ft);
    const real f4 = math::detail::mul_f(ft2, ft2);
    qtl2_out[j] = math::detail::mul_f(math::detail::mul_f(f4, cg_1), kp_tmp[is1]);
    qtl2_out[j + m4] = math::detail::mul_f(math::detail::mul_f(f4, cg_2), kp_tmp[is2]);
  });
  lane.barrier();
}

// ---------------------------------------------------------------------------------------------------------
// Prepared LTA view (SA, SA3 in scratch) for fused per-bin accumulation.
struct LtaPrepared {
  const real* sa = nullptr;
  const real* sa3 = nullptr;
  bool active = false;
};

// SWAN 41.51 swancom4.ftn:3937-4070 SWLTA preparation (SA, SA3). ed_tmp needs >= msc reals (can overlap DIA scratch).
template <bool kMutants = false, class Lane, class Ac2At>
SWG_FN uint32_t lta_prepare(Lane& lane, const TriadConst& t, int32_t mdc, int32_t msc, Ac2At ac2_at, const real* spcsig,
                            const real* qtl2, real smebrk, real ursell, real biph, int32_t iddlow, int32_t iddtop, real* sa_buf,
                            real* ed_tmp, LtaPrepared* prep) {
  *prep = LtaPrepared{};
  const real pi = t.pi;
  const int32_t rows = t.lta_rows;
  real* const sa = sa_buf;
  real* const sa3 = sa_buf + static_cast<int64_t>(mdc) * rows;
  auto sat = [=](int32_t id, int32_t is) -> int64_t { return (id - 1) + static_cast<int64_t>(mdc) * (is - 1); };

  // 3944-3945 SA = 0., SA3 = 0.
  lane.for_bins(2 * mdc * rows, [=](int32_t i) { sa[i] = real(0); });
  lane.barrier();

  // 3949-3956 ISMAX
  int32_t ismax = 1;
  for (int32_t is = 1; is <= msc; ++is)
    if (spcsig[is - 1] < t.ptriad[1] * smebrk) ismax = is;
  {
    const int32_t c2 = msc + t.isp1[0], c3 = msc + t.isp1[1];
    const int32_t c = c2 < c3 ? c2 : c3;
    ismax = ismax < c ? ismax : c;
  }
  if (t.itriad == 1 && !(t.ptriad[1] != real(-1))) ismax = msc;

  // 3960 IF ( .NOT.URSELL.LT.PTRIAD(5) )
  bool on = !(ursell < t.ptriad[4]);
  if constexpr (kMutants) {
    if (t.mutant == 3) on = (ursell < t.ptriad[4]);
  }
  if (!on) return kNlEvTriadUrsOff;

  const real sinbph = math::strict::sinf(-biph);  // 3964
  const int32_t idw = t.idw;
  if (idw == -1) {
    lane.for_bins(msc, [=](int32_t k) {
      real s = real(0);
      for (int32_t id = 0; id < mdc; ++id) s = s + ac2_at(id, k);
      ed_tmp[k] = s * real(2) * pi * spcsig[k] * t.ddir;
    });
    lane.barrier();
  }
  const int32_t nii = iddtop - iddlow + 1;
  lane.for_bins(nii, [=](int32_t k) {
    const int32_t ii = iddlow + k;
    const int32_t id = (ii - 1 + mdc) % mdc + 1;
    auto E = [=](int32_t is) -> real { return ac2_at(id - 1, is - 1) * real(2) * pi * spcsig[is - 1]; };
    int32_t id1 = ii - idw, id2 = ii + idw;
    if (!t.fulcir) {
      id1 = id1 > 1 ? id1 : 1;
      id2 = id2 < mdc ? id2 : mdc;
    }
    auto ED = [=](int32_t is) -> real {
      if (idw == -1) return ed_tmp[is - 1];
      real s = real(0);
      for (int32_t iddum = id1; iddum <= id2; ++iddum) s = s + ac2_at((iddum - 1 + mdc) % mdc, is - 1);
      s = s * real(2) * pi * spcsig[is - 1];
      if (idw != 0) s = s * t.ddir;
      return s;
    };
    for (int32_t is = 1; is <= ismax; ++is) {
      const real e0 = E(is), ed0 = ED(is);
      real em, edm;
      if (is > -t.ism1[0]) {
        em = t.wism[0] * E(is + t.ism1[0]) + t.wism1[0] * E(is + t.ism[0]);
        edm = t.wism[0] * ED(is + t.ism1[0]) + t.wism1[0] * ED(is + t.ism[0]);
      } else {
        em = real(0);
        edm = real(0);
      }
      real ft = qtl2[is - 1] * sinbph;
      sa[sat(id, is)] = gt_sel(ft * (edm * (em - e0) - ed0 * em), real(0));
      real epm, edpm;
      if (is > -t.ism1[1]) {
        epm = t.wism[1] * E(is + t.ism1[1]) + t.wism1[1] * E(is + t.ism[1]);
        edpm = t.wism[1] * ED(is + t.ism1[1]) + t.wism1[1] * ED(is + t.ism[1]);
      } else {
        epm = real(0);
        edpm = real(0);
      }
      if (is > -t.ism1[2]) {
        em = t.wism[2] * E(is + t.ism1[2]) + t.wism1[2] * E(is + t.ism[2]);
        edm = t.wism[2] * ED(is + t.ism1[2]) + t.wism1[2] * ED(is + t.ism[2]);
      } else {
        em = real(0);
        edm = real(0);
      }
      const real ee1 = real(0.5) * (em * edpm + edm * epm);
      const real ee2 = real(0.5) * (e0 * edpm + ed0 * epm);
      const real ee3 = real(0.5) * (em * ed0 + edm * e0);
      ft = qtl2[(is - 1) + msc] * sinbph;
      sa3[sat(id, is)] = gt_sel(ft * (ee1 - ee2 - ee3), real(0));
    }
  });
  lane.barrier();
  prep->sa = sa;
  prep->sa3 = sa3;
  prep->active = true;
  return kNlEvTriadUrsOn | (idw != -1 ? kNlEvLtaIdw : 0u);
}

// SWAN 41.51 swancom4.ftn:4073-4105 SWLTA per-bin matrix & REDC0/1(:,:,2) update (id0, is0 are 0-based).
SWG_FN void lta_bin(const TriadConst& t, const LtaPrepared& p, int32_t mdc, int32_t id0, int32_t is0, real spcsig_i, real cg,
                    real ac2_val, real& imatra, real& imatda, real& redc0_t, real& redc1_t) {
  auto sat = [=](int32_t id1, int32_t is1) -> int64_t { return (id1 - 1) + static_cast<int64_t>(mdc) * (is1 - 1); };
  const int32_t id = id0 + 1, is = is0 + 1;
  const real sigpi = spcsig_i * real(2) * t.pi;
  real stri = p.sa[sat(id, is)] - real(2) * (t.wisp[0] * p.sa[sat(id, is + t.isp1[0])] + t.wisp1[0] * p.sa[sat(id, is + t.isp[0])]);
  stri = stri + p.sa3[sat(id, is)] - real(2) * (t.wisp[1] * p.sa3[sat(id, is + t.isp1[1])] + t.wisp1[1] * p.sa3[sat(id, is + t.isp[1])]);
  stri = cg * stri;
  if (stri > real(0)) {
    const real dq = stri / sigpi;
    imatra = imatra + dq;
    redc0_t = redc0_t + dq;
  } else {
    const real dq = stri / gt_sel(ac2_val * sigpi, real(1.e-18));
    imatda = imatda - dq;
    redc1_t = redc1_t + dq;
  }
}

// Standalone SWLTA entry point (backwards-compatible with nl_point.h; optionally writes REDC0/1(:,:,2)).
template <class Lane, bool kMutants = true>
SWG_FN uint32_t lta_point(Lane& lane, const TriadConst& t, int32_t mdc, int32_t msc, const real* ac2, const real* spcsig,
                          const real* cgo1, const real* qtl2, real smebrk, real ursell, real biph, int32_t iddlow, int32_t iddtop,
                          int32_t isstop, const int32_t* idcmin, const int32_t* idcmax, real* scratch, real* imatra, real* imatda,
                          real* redc0 = nullptr, real* redc1 = nullptr) {
  auto ac2_at = [=](int32_t id0, int32_t is0) -> real { return ac2[id0 + static_cast<int64_t>(mdc) * is0]; };
  real* const ed = scratch + 2 * static_cast<int64_t>(mdc) * t.lta_rows;
  LtaPrepared prep;
  const uint32_t ev = lta_prepare<kMutants>(lane, t, mdc, msc, ac2_at, spcsig, qtl2, smebrk, ursell, biph, iddlow, iddtop, scratch, ed, &prep);
  if (!prep.active) return ev;

  int32_t ndmax = 0;
  for (int32_t i = 1; i <= isstop; ++i) {
    const int32_t w = idcmax[i - 1] - idcmin[i - 1] + 1;
    if (w > ndmax) ndmax = w;
  }
  lane.for_bins(isstop * ndmax, [=](int32_t k) {
    const int32_t is = 1 + k / ndmax;
    const int32_t iddum = idcmin[is - 1] + k % ndmax;
    if (iddum > idcmax[is - 1]) return;
    const int32_t id0 = (iddum - 1 + mdc) % mdc;
    const int64_t b = id0 + static_cast<int64_t>(mdc) * (is - 1);
    real r0 = redc0 ? redc0[b] : real(0);
    real r1 = redc1 ? redc1[b] : real(0);
    lta_bin(t, prep, mdc, id0, is - 1, spcsig[is - 1], cgo1[is - 1], ac2[b], imatra[b], imatda[b], r0, r1);
    if (redc0) redc0[b] = r0;
    if (redc1) redc1[b] = r1;
  });
  lane.barrier();
  return ev;
}

// ---------------------------------------------------------------------------------------------------------
// Prepared DCTA view (SAN, SAP in scratch + beta) for fused per-bin accumulation.
struct DctaPrepared {
  const real* san = nullptr;
  const real* sap = nullptr;
  real beta = real(0);
  bool active = false;
};

// SWAN 41.51 swancom4.ftn:4296-4377 SWDCTA preparation given a QTL2 row (stored or on-the-fly regenerated).
template <bool kMutants = false, class Lane, class Ac2At>
SWG_FN uint32_t dcta_prepare_with_qtl2(Lane& lane, const TriadConst& t, int32_t mdc, int32_t msc, Ac2At ac2_at, const real* spcsig,
                                       const real* qtl1, const real* qtl2, real sigm, real ursell, real biph, real dep,
                                       int32_t iddlow, int32_t iddtop, real* san_sap_buf, DctaPrepared* prep) {
  *prep = DctaPrepared{};
  if (ursell < t.ptriad[4]) return kNlEvTriadUrsOff;  // 4306
  real* const san = san_sap_buf;
  real* const sap = san_sap_buf + static_cast<int64_t>(mdc) * msc;
  const int32_t m4 = t.msc4d;
  const real p = t.ptriad[1];
  const real sinbph = math::strict::sinf(-biph);  // 4310
  const real km = sigm / sqrt_r(t.grav * dep);    // 4314
  const real ft = dep * sigm;
  const real ft2 = ft * ft;
  const real beta = t.ptriad[0] / ft2 * sinbph * math::strict::powf(km, real(2) - p);  // 4317
  int32_t k1 = 0, k2 = 1;
  if constexpr (kMutants) {
    if (t.mutant == 2) {
      k1 = 1;
      k2 = 0;
    }
  }
  const int32_t nii = iddtop - iddlow + 1;
  const real frintf = t.frintf;
  const real sig0 = ldg_ro(&spcsig[0]);
  if (nii <= mdc) {
    // Exact SWAN 41.51 swancom4.ftn:4325-4362 addition order per active (id0, is0) bin:
    //   1) is1 = 1..is-1 with is2 = is (outer IS1 < IS hitting inner IS2 == IS in ascending IS1 order)
    //   2) is1 = is with is2 = is+1..msc (outer IS1 == IS sweeping inner IS2 in ascending IS2 order)
    // Parallelised across (is0 outer, k inner) -> 100% coalesced ac2/san/sap, broadcast qtl1/qtl2,
    // zero warp divergence within each frequency, zero global RMWs, bitwise identical to Fortran!
    const real* const q2_1 = qtl2 + static_cast<int64_t>(m4) * k1;
    const real* const q2_2 = qtl2 + static_cast<int64_t>(m4) * k2;
    lane.for_bins(msc * nii, [=](int32_t idx) {
      const int32_t is0 = idx / nii;
      const int32_t k = idx - is0 * nii;
      const int32_t is = is0 + 1;
      const int32_t id0 = (iddlow + k - 1 + mdc) % mdc;
      const real sig_is = ldg_ro(&spcsig[is0]);
      const real e_is = ac2_at(id0, is0) * sig_is;
      real san_acc = real(0), sap_acc = real(0);
      // Part 1: is1 = 1 .. is - 1, is2 = is
      int32_t j0 = is - 2;
      for (int32_t is1 = 1; is1 < is; ++is1) {
        const real sig1 = ldg_ro(&spcsig[is1 - 1]);
        if (sig_is - sig1 > sig0) {
          const real wis = ldg_ro(&qtl1[j0]);
          const int32_t is3 = static_cast<int32_t>(ldg_ro(&qtl1[j0 + m4]));
          const real e1 = ac2_at(id0, is1 - 1) * sig1;
          const real e3 = (real(1) - wis) * (ac2_at(id0, is3 - 1) * ldg_ro(&spcsig[is3 - 1])) +
                          wis * (ac2_at(id0, is3) * ldg_ro(&spcsig[is3]));
          const real stri1 = q2_1[j0] * e3 * e1;
          const real stri2 = q2_2[j0] * e3 * e_is;
          san_acc = san_acc + stri2 * frintf * sig1;
          sap_acc = sap_acc + stri1 * frintf * sig1;
        }
        j0 += (msc - 1 - is1);
      }
      // Part 2: is1 = is, is2 = is + 1 .. msc
      j0 = ((is - 1) * (2 * msc - is)) / 2;
      for (int32_t is2 = is + 1; is2 <= msc; ++is2, ++j0) {
        const real sig2 = ldg_ro(&spcsig[is2 - 1]);
        if (sig2 - sig_is > sig0) {
          const real wis = ldg_ro(&qtl1[j0]);
          const int32_t is3 = static_cast<int32_t>(ldg_ro(&qtl1[j0 + m4]));
          const real e2 = ac2_at(id0, is2 - 1) * sig2;
          const real e3 = (real(1) - wis) * (ac2_at(id0, is3 - 1) * ldg_ro(&spcsig[is3 - 1])) +
                          wis * (ac2_at(id0, is3) * ldg_ro(&spcsig[is3]));
          const real stri1 = q2_1[j0] * e3 * e_is;
          const real stri2 = q2_2[j0] * e3 * e2;
          san_acc = san_acc + stri1 * frintf * sig2;
          sap_acc = sap_acc + stri2 * frintf * sig2;
        }
      }
      const int64_t b = id0 + static_cast<int64_t>(mdc) * is0;
      san[b] = san_acc;
      sap[b] = sap_acc;
    });
  } else {
    lane.for_bins(2 * mdc * msc, [=](int32_t i) { san[i] = real(0); });  // 4301-4302
    lane.barrier();
    lane.for_bins(nii, [=](int32_t k) {
      const int32_t id0 = (iddlow + k - 1 + mdc) % mdc;
      auto E = [=](int32_t is) -> real { return ac2_at(id0, is - 1) * spcsig[is - 1]; };  // 4324
      int32_t j = 0;
      for (int32_t is1 = 1; is1 <= msc; ++is1) {
        const real sig1 = spcsig[is1 - 1];
        const real e1 = E(is1);
        for (int32_t is2 = is1 + 1; is2 <= msc; ++is2) {
          const real sig2 = spcsig[is2 - 1];
          const real e2 = E(is2);
          const real sig3 = sig2 - sig1;
          ++j;
          if (sig3 > sig0) {
            const real wis = qtl1[j - 1];
            const int32_t is3 = static_cast<int32_t>(qtl1[(j - 1) + m4]);
            const real e3 = (real(1) - wis) * E(is3) + wis * E(is3 + 1);
            const real stri1 = qtl2[(j - 1) + static_cast<int64_t>(m4) * k1] * e3 * e1;
            const real stri2 = qtl2[(j - 1) + static_cast<int64_t>(m4) * k2] * e3 * e2;
            const int64_t b1 = id0 + static_cast<int64_t>(mdc) * (is1 - 1);
            const int64_t b2 = id0 + static_cast<int64_t>(mdc) * (is2 - 1);
            san[b1] = san[b1] + stri1 * frintf * sig2;
            sap[b1] = sap[b1] + stri2 * frintf * sig2;
            san[b2] = san[b2] + stri2 * frintf * sig1;
            sap[b2] = sap[b2] + stri1 * frintf * sig1;
          }
        }
      }
    });
  }
  lane.barrier();
  prep->san = san;
  prep->sap = sap;
  prep->beta = beta;
  prep->active = true;
  return kNlEvTriadUrsOn | kNlEvDctaPairs;
}

// SWDCTA preparation with on-the-fly wet-point QTL2 regeneration (only when !(ursell < PTRIAD(5))).
// otf_tmp needs >= dcta_otf_tmp_reals(msc, msc4d) reals and is dead as soon as this call returns.
template <bool kMutants = false, class Lane, class Ac2At>
SWG_FN uint32_t dcta_prepare_otf(Lane& lane, const TriadConst& t, int32_t mdc, int32_t msc, Ac2At ac2_at, const real* spcsig,
                                 const real* kw1, const real* cg1, const real* qtl1, const int16_t* pair_is1, const int16_t* pair_is2,
                                 real sigm, real ursell, real biph, real dep, int32_t iddlow, int32_t iddtop, real* san_sap_buf,
                                 real* otf_tmp, DctaPrepared* prep) {
  *prep = DctaPrepared{};
  if (ursell < t.ptriad[4]) return kNlEvTriadUrsOff;  // skip QTL2 regeneration too when triads inactive!
  real* const kp_tmp = otf_tmp;
  real* const qtl2_tmp = otf_tmp + msc;
  dcta_regen_qtl2(lane, msc, t.msc4d, t.ptriad[1], dep, kw1, cg1, qtl1, pair_is1, pair_is2, kp_tmp, qtl2_tmp);
  return dcta_prepare_with_qtl2<kMutants>(lane, t, mdc, msc, ac2_at, spcsig, qtl1, qtl2_tmp, sigm, ursell, biph, dep, iddlow, iddtop,
                                          san_sap_buf, prep);
}

// SWAN 41.51 swancom4.ftn:4381-4399 SWDCTA per-bin matrix & REDC0/1(:,:,2) update (id0, is0 are 0-based).
SWG_FN void dcta_bin(const DctaPrepared& p, int32_t mdc, int32_t id0, int32_t is0, real cg, real ac2_val, real& imatra, real& imatda,
                     real& redc0_t, real& redc1_t) {
  const int64_t b = id0 + static_cast<int64_t>(mdc) * is0;
  const real dp = p.beta * cg * p.sap[b];  // 4389-4391
  imatra = imatra + dp;
  redc0_t = redc0_t + dp;
  const real dn = p.beta * cg * p.san[b] / gt_sel(real(1.e-18), ac2_val);  // 4393-4396 (reversed maxss)
  imatda = imatda + dn;
  redc1_t = redc1_t - dn;  // NOTE sign: REDC1 = REDC1 - STRI
}

// Standalone SWDCTA entry point with pre-stored QTL2 (backwards-compatible with nl_point.h; optional REDC0/1(:,:,2)).
template <class Lane, bool kMutants = true>
SWG_FN uint32_t dcta_point(Lane& lane, const TriadConst& t, int32_t mdc, int32_t msc, const real* ac2, const real* spcsig,
                           const real* cgo1, const real* qtl1, const real* qtl2, real sigm, real ursell, real biph, real dep,
                           int32_t iddlow, int32_t iddtop, int32_t isstop, const int32_t* idcmin, const int32_t* idcmax, real* scratch,
                           real* imatra, real* imatda, real* redc0 = nullptr, real* redc1 = nullptr) {
  auto ac2_at = [=](int32_t id0, int32_t is0) -> real { return ac2[id0 + static_cast<int64_t>(mdc) * is0]; };
  DctaPrepared prep;
  const uint32_t ev = dcta_prepare_with_qtl2<kMutants>(lane, t, mdc, msc, ac2_at, spcsig, qtl1, qtl2, sigm, ursell, biph, dep, iddlow, iddtop,
                                                       scratch, &prep);
  if (!prep.active) return ev;

  int32_t ndmax = 0;
  for (int32_t i = 1; i <= isstop; ++i) {
    const int32_t w = idcmax[i - 1] - idcmin[i - 1] + 1;
    if (w > ndmax) ndmax = w;
  }
  lane.for_bins(isstop * ndmax, [=](int32_t k) {
    const int32_t is = 1 + k / ndmax;
    const int32_t iddum = idcmin[is - 1] + k % ndmax;
    if (iddum > idcmax[is - 1]) return;
    const int32_t id0 = (iddum - 1 + mdc) % mdc;
    const int64_t b = id0 + static_cast<int64_t>(mdc) * (is - 1);
    real r0 = redc0 ? redc0[b] : real(0);
    real r1 = redc1 ? redc1[b] : real(0);
    dcta_bin(prep, mdc, id0, is - 1, cgo1[is - 1], ac2[b], imatra[b], imatda[b], r0, r1);
    if (redc0) redc0[b] = r0;
    if (redc1) redc1[b] = r1;
  });
  lane.barrier();
  return ev;
}

}  // namespace swg
