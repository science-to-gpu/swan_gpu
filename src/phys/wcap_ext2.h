// Extended whitecapping (IWCAP = 3, 4, 5) and surf breaking (ISURF = 7, IFRSRF = 1, IDISRF = 1)
// of SWAN 41.51 — standalone single-source CPU / CUDA header.
// Covers:
//   - IWCAP = 3 : Longuet-Higgins (1969) whitecapping (C_LH, underflow-safe EXP(A))
//   - IWCAP = 4 : Battjes & Janssen (1978) deep-water whitecapping (C_BJ + WCIMPL RHS/LHS compensation)
//   - IWCAP = 5 : Komen + Battjes-Janssen hybrid whitecapping (per-frequency C_BJ vs C_K switch + WCIMPL)
//   - ISURF = 7 : Saprykina et al. (2017) harmonic-asymmetry breaker index (BRKPAR + SINTGRL sweep-1 GAMBR)
//   - IFRSRF = 1: Frequency-dependent surf breaking FRFAC(IS) via SwanIntgratSpc (itype = 1)
//   - IDISRF = 1: Directional spreading breaker correction KTETA
//
// Provenance:
//   SWAN 41.51 swancom1.ftn:5964-5984  SINTGRL        (ISURF = 7 biphase GAMBR sweep-1 rule & HM)
//   SWAN 41.51 swancom2.ftn:1742-1766  FRABRE         (breaking wave fraction QB, strict expf)
//   SWAN 41.51 swancom2.ftn:2092-2195  SSURF          (DOUBLE PRECISION BB/WS/SbrD/SURFA0/1, IFRSRF=1 FRFAC)
//   SWAN 41.51 swancom2.ftn:2468-2668  SWCAP          (IWCAP = 3, 4, 5, WCIMPL, IMATDA/IMATRA/DISSC0/1)
//   SWAN 41.51 swancom2.ftn:3247-3329  BRKPAR         (ISURF = 7 E1/E2 harmonics & IDISRF = 1 KTETA)
//   SWAN 41.51 SwanIntgratSpc.ftn90:104-182           (itype = 1 trapezoidal spectral moment + tail)
//
// Zero dynamic allocation, zero STL, zero exceptions, zero virtuals, zero static locals.
// All `double` variables in SSURF strictly correspond to SWAN 41.51's explicit DOUBLE PRECISION site
// (swancom2.ftn:2041-2043). Compile-time mutant isolation via template<bool kMutants = false>.
#pragma once
#include <cstdint>

#include "core/fn.h"
#include "math/bits.h"
#include "math/math.h"
#include "math/strict.h"

namespace swg {
namespace phys {

enum WcapExt2Event : uint32_t {
  kWcap2EvZeroGuard = 1u << 0,
  kWcap2EvLhRan = 1u << 1,           // IWCAP = 3 Longuet-Higgins
  kWcap2EvBjRan = 1u << 2,           // IWCAP = 4 Battjes-Janssen
  kWcap2EvKbjRan = 1u << 3,          // IWCAP = 5 Komen + BJ
  kWcap2EvWcImplUsed = 1u << 4,      // HRMS < HM: implicit WCIMPL compensation applied
  kWcap2EvIsurf7Harmonic = 1u << 5,  // ISURF = 7: E2 > 0.35*E1 -> constant PSURF(4)
  kWcap2EvIsurf7Biphase = 1u << 6,   // ISURF = 7: biphase branch (BRCOEF = -1 -> SINTGRL)
  kWcap2EvIsurf7NegSlope = 1u << 7,  // ISURF = 7: BIPH >= 0 -> BRCOEF = 0
  kWcap2EvIfrsrfRan = 1u << 8,       // IFRSRF = 1: FRFAC(IS) computed via SwanIntgratSpc
  kWcap2EvIfrsrfTailErr = 1u << 9,   // PWTAIL(1) <= q guard hit (-999.)
  kWcap2EvIdisrfRan = 1u << 10,      // IDISRF = 1: KTETA computed
  kWcap2EvUnsupported = 1u << 11,
  kWcap2EvInactiveNan = 1u << 12,    // IWCAP = 5: neither C_BJ <= C_K nor C_BJ >= C_K (NaN -> MSGERR(2))
  kWcap2EvIfrsrfZeroEptot = 1u << 13,// IFRSRF = 1: EPTOT == 0 with ETOT0 > 1e-8 (unmasked SWAN division)
  kWcap2EvIsurf7EmptySpc = 1u << 14, // ISURF = 7: all-zero spectrum (ISIGM <= 0; Q1 oracle quirk flagged)
};

enum WcapExt2Mutant : int32_t {
  kWcap2MutNone = 0,
  kWcap2MutLhExp = 1,          // perturbs A in IWCAP = 3 Longuet-Higgins
  kWcap2MutBjDropImpl = 2,     // drops WCIMPL in IWCAP = 4 / 5
  kWcap2MutIsurf7Biph = 3,     // perturbs 0.3 -> 0.45 in ISURF = 7 biphase GAMBR
  kWcap2MutIfrsrfFlat = 4,     // forces FRFAC(IS) = 1.0 when IFRSRF = 1
  kWcap2MutIdisrfOne = 5,      // forces KTETA = 1.0 when IDISRF = 1
};

struct WcapExt2Moments {
  real etot = real(0.0f);
  real etot2 = real(0.0f);
  real etot4 = real(0.0f);
  real actot = real(0.0f);
  real edrktot = real(0.0f);
  real km_wam = real(10.0f);
  real km01 = real(10.0f);
  real sigm_10 = real(10.0f);
  real sigm01 = real(10.0f);
};

struct WcapExt2Const {
  int32_t iwcap = 3;             // 3=LHIG, 4=BJ, 5=KBJ
  real pi = real(3.14159265358979323846f);
  real grav = real(9.81f);
  // SWAN 41.51 PWCAP defaults (swanmain.ftn:1602-1623)
  real pwcap1 = real(2.36e-5f);  // Komen CDS2 (used by IWCAP=5)
  real pwcap2 = real(3.02e-3f);  // STPM
  real pwcap5 = real(1.0f);      // CFLHIG (IWCAP=3)
  real pwcap6 = real(0.88f);     // BJSTP (IWCAP=4, 5)
  real pwcap7 = real(1.0f);      // BJALF (IWCAP=4, 5)
  real pwcap8 = real(0.75f);     // KCONV (IWCAP=5)
  real pwcap9 = real(2.0f);      // POWST
  real pwcap10 = real(1.0f);     // DELTA
  real pwcap11 = real(1.0f);     // POWK
  int32_t mutant = kWcap2MutNone;
};

struct SurfExt2Const {
  int32_t isurf = 7;             // 7 = Saprykina et al. (2017) ASYM (or 1 for IFRSRF/IDISRF tests)
  int32_t idisrf = 0;            // 1 = directional spreading KTETA
  int32_t ifrsrf = 0;            // 1 = frequency-dependent breaking FRFAC(IS)
  int32_t igen = 3;
  real pi = real(3.14159265358979323846f);
  real pi2 = real(6.28318530717958647692f);
  real ddir = real(0.0f);
  real frintf = real(0.0f);
  real pwtail1 = real(4.0f);     // PWTAIL(1) for SwanIntgratSpc tail
  // PSURF defaults for BREAKING ASYM (swanpre1.ftn:2417-2439)
  real psurf1 = real(1.0f);      // ALPHA
  real psurf2 = real(0.73f);     // GAMMA (initial GAMBR / ISURF=1)
  real psurf4 = real(0.6f);      // GAMMA0 (ISURF=7)
  real psurf5 = real(0.8f);      // A (ISURF=7)
  real psurf15 = real(12.5f);    // SPREAD [deg] (IDISRF=1)
  real psurf16 = real(2.0f);     // POWER (IFRSRF=1)
  real psurf17 = real(0.0f);     // FMIN [Hz] (IFRSRF=1)
  real psurf18 = real(1000.0f);  // FMAX [Hz] (IFRSRF=1)
  int32_t mutant = kWcap2MutNone;
};

namespace detail {

SWG_FN real wc2_max(real a, real b) { return a > b ? a : b; }
SWG_FN real wc2_min(real a, real b) { return a < b ? a : b; }

SWG_FN int32_t wc2_wrap_id0(int32_t iddum, int32_t mdc) {
  const int32_t r = (iddum - 1 + mdc) % mdc;
  return r < 0 ? (r + mdc) : r;
}

struct Wc2FlatAc2 {
  const real* ac2;
  int32_t mdc;
  SWG_FN real operator()(int32_t id0, int32_t is0) const {
    return ac2[static_cast<int64_t>(id0) + static_cast<int64_t>(mdc) * is0];
  }
};

// SWAN 41.51 swancom2.ftn:1742-1766 FRABRE (strict expf in every profile, NUMERIC §6.4).
SWG_FN real wc2_frabre(real hm, real etot, real kteta) {
  using namespace math::detail;
  real b = real(0.0f);
  if (hm > real(0.0f) && etot >= real(0.0f)) {
    b = div_f(sqrt_f(div_f(mul_f(real(8.0f), etot), mul_f(hm, hm))), sqrt_f(kteta));
  }
  real qo = real(0.0f);
  if (b <= real(0.5f)) {
    qo = real(0.0f);
  } else if (b <= real(1.0f)) {
    const real t = sub_f(mul_f(real(2.0f), b), real(1.0f));
    qo = mul_f(t, t);
  }
  if (b <= real(0.2f)) return real(0.0f);
  if (b < real(1.0f)) {
    const real b2 = mul_f(b, b);
    const real z = math::strict::expf(div_f(sub_f(qo, real(1.0f)), b2));
    return sub_f(qo, div_f(mul_f(b2, sub_f(qo, z)), sub_f(b2, z)));
  }
  return real(1.0f);
}

}  // namespace detail

// =========================================================================================================
// 1. SWCAP IWCAP = 3 (Longuet-Higgins), 4 (Battjes-Janssen), 5 (Komen + BJ)
//    SWAN 41.51 swancom2.ftn:2468-2668 SWCAP
// =========================================================================================================
template <class Profile = math::Strict, bool kMutants = false>
SWG_FN uint32_t swcap_ext2_point(const WcapExt2Const& c, const WcapExt2Moments& m, int32_t mdc,
                                 int32_t isstop, const int32_t* idcmin, const int32_t* idcmax,
                                 const real* ac2, const real* spcsig, const real* kwave1,
                                 real* imatra, real* imatda, real* dissc0 = nullptr,
                                 real* dissc1 = nullptr) {
  using namespace math::detail;
  if (m.etot <= real(0.0f) || m.etot2 <= real(0.0f) || m.etot4 <= real(0.0f) ||
      m.actot <= real(0.0f) || m.edrktot <= real(0.0f)) {
    return kWcap2EvZeroGuard;                                                                    // :2468-2472
  }
  if (c.iwcap != 3 && c.iwcap != 4 && c.iwcap != 5) return kWcap2EvUnsupported;

  uint32_t ev = (c.iwcap == 3) ? kWcap2EvLhRan : ((c.iwcap == 4) ? kWcap2EvBjRan : kWcap2EvKbjRan);

  // Precompute scalars for IWCAP = 3, 4, 5
  real exp_a_lh = real(0.0f), sqrt_etot2 = real(0.0f);
  if (c.iwcap == 3) {                                                                            // :2516-2534
    real a_lh = div_f(mul_f(div_f(real(-1.0f), real(8.0f)), mul_f(c.grav, c.grav)), m.etot4);
    if constexpr (kMutants) {
      if (c.mutant == kWcap2MutLhExp) a_lh = mul_f(a_lh, real(1.1f));
    }
    exp_a_lh = Profile::expf(a_lh);
    sqrt_etot2 = sqrt_f(m.etot2);
  }

  real hrms = real(0.0f), hm = real(0.0f), qb_wc = real(0.0f), c_bj = real(0.0f);
  if (c.iwcap == 4 || c.iwcap == 5) {                                                            // :2495-2514
    hrms = sqrt_f(mul_f(real(8.0f), m.etot));
    hm = div_f(c.pwcap6, m.km01);
    qb_wc = detail::wc2_frabre(hm, m.etot, real(1.0f));
    if (hrms >= hm) {
      c_bj = div_f(c.pwcap7, c.pi);
    } else if (hrms > real(0.0f)) {
      c_bj = div_f(mul_f(mul_f(c.pwcap7, mul_f(hm, hm)), qb_wc), mul_f(c.pi, mul_f(hrms, hrms)));
    } else {
      c_bj = real(0.0f);
    }
  }

  real stp_ratio_pow = real(0.0f);
  if (c.iwcap == 5) {                                                                            // :2485-2491
    const real stp_ov = mul_f(m.km_wam, sqrt_f(m.etot));
    const real stp_pm = sqrt_f(c.pwcap2);
    stp_ratio_pow = Profile::powf(div_f(stp_ov, stp_pm), mul_f(real(2.0f), c.pwcap9));
  }

  for (int32_t is = 0; is < isstop; ++is) {                                                      // :2610-2667
    real wcap_is = real(0.0f);
    real wcimpl_is = real(0.0f);
    const real k = kwave1[is];
    if (c.iwcap == 3) {
      const real s2 = mul_f(spcsig[is], spcsig[is]);
      wcap_is = div_f(mul_f(mul_f(mul_f(c.pwcap5, exp_a_lh), sqrt_etot2), s2), c.grav);          // :2531
    } else {
      bool use_komen = false;
      bool use_bj = (c.iwcap == 4);
      real c_k = real(0.0f);
      if (c.iwcap == 5) {
        const real k_term = add_f(sub_f(real(1.0f), c.pwcap10),
                                  mul_f(c.pwcap10, Profile::powf(div_f(k, m.km_wam), c.pwcap11)));
        c_k = mul_f(mul_f(c.pwcap1, k_term), stp_ratio_pow);
        // Verbatim swancom2.ftn:2613-2632: NaN fails both <= and >= -> MSGERR(2) inactive!
        if (c_bj <= c_k) {
          use_komen = true;
        } else if (c_bj >= c_k) {
          use_bj = true;
        } else {
          ev |= kWcap2EvInactiveNan;
        }
      }
      if (use_komen) {
        wcap_is = mul_f(mul_f(c_k, m.sigm_10), div_f(k, m.km_wam));                              // :2614
      } else if (use_bj) {
        if (c.iwcap == 4) {
          wcap_is = mul_f(mul_f(c_bj, m.sigm01), div_f(k, m.km01));                              // :2619
        } else {
          wcap_is = mul_f(mul_f(c_bj, m.sigm_10), div_f(k, m.km_wam));                           // :2620
        }
        if (hrms < hm) {                                                                         // :2625-2628
          const real denom = sub_f(div_f(mul_f(hrms, hrms), mul_f(hm, hm)), qb_wc);
          wcimpl_is = mul_f(wcap_is, div_f(sub_f(real(1.0f), qb_wc), denom));
          if constexpr (kMutants) {
            if (c.mutant == kWcap2MutBjDropImpl) wcimpl_is = real(0.0f);
          }
          wcap_is = add_f(wcap_is, wcimpl_is);
          ev |= kWcap2EvWcImplUsed;
        }
      }
    }

    for (int32_t iddum = idcmin[is]; iddum <= idcmax[is]; ++iddum) {
      const int32_t id0 = detail::wc2_wrap_id0(iddum, mdc);
      const int64_t b = static_cast<int64_t>(id0) + static_cast<int64_t>(mdc) * is;
      imatda[b] = add_f(imatda[b], wcap_is);                                                     // :2645
      if (dissc1) dissc1[b] = add_f(dissc1[b], wcap_is);                                         // :2646
      if (c.iwcap == 4 || c.iwcap == 5) {                                                        // :2653-2667
        const real rhs = mul_f(wcimpl_is, ac2[b]);
        imatra[b] = add_f(imatra[b], rhs);
        if (dissc0) dissc0[b] = add_f(dissc0[b], rhs);
      }
    }
  }
  return ev;
}

// =========================================================================================================
// 2. SwanIntgratSpc (itype = 1, ecs = 1.) & IFRSRF = 1 FRFAC(IS)
//    SWAN 41.51 SwanIntgratSpc.ftn90:104-182 & swancom2.ftn:2160-2176
// =========================================================================================================
template <class Profile = math::Strict, class Ac2At>
SWG_FN real swan_intgrat_spc_type1(real p, real fmin, real fmax, int32_t mdc, int32_t msc,
                                   const real* spcsig, Ac2At ac2_at, real ddir, real pwtail1,
                                   uint32_t* ev = nullptr) {
  using namespace math::detail;
  const real q = add_f(p, real(1.0f));                                                           // :104
  real pmom = real(0.0f);                                                                        // :106
  for (int32_t is = 1; is < msc; ++is) {                                                         // :110-147 (2..MSC)
    const real s_prev = spcsig[is - 1];
    const real s_cur = spcsig[is];
    const real ds = sub_f(s_cur, s_prev);
    real cia = real(0.0f), cib = real(0.0f);
    if (s_prev >= fmin && s_cur <= fmax) {                                                       // :114-118
      cia = mul_f(mul_f(real(0.5f), Profile::powf(s_prev, q)), ds);
      cib = mul_f(mul_f(real(0.5f), Profile::powf(s_cur, q)), ds);
    } else if (s_cur > fmax) {                                                                   // :119-124
      const real dsf = sub_f(fmax, s_prev);
      const real fmax_q = Profile::powf(fmax, q);
      cib = div_f(mul_f(mul_f(real(0.5f), fmax_q), mul_f(dsf, dsf)), ds);
      cia = sub_f(mul_f(mul_f(real(0.5f), add_f(Profile::powf(s_prev, q), fmax_q)), dsf), cib);
    } else if (s_cur > fmin) {                                                                   // :125-130
      const real dsf = sub_f(s_cur, fmin);
      const real fmin_q = Profile::powf(fmin, q);
      cia = div_f(mul_f(mul_f(real(0.5f), fmin_q), mul_f(dsf, dsf)), ds);
      cib = sub_f(mul_f(mul_f(real(0.5f), add_f(Profile::powf(s_cur, q), fmin_q)), dsf), cia);
    }
    for (int32_t id = 0; id < mdc; ++id) {
      const real ead = add_f(mul_f(cia, ac2_at(id, is - 1)), mul_f(cib, ac2_at(id, is)));
      pmom = add_f(pmom, mul_f(ead, ddir));
    }
    if (s_cur > fmax) break;                                                                     // :145
  }

  if (fmax > spcsig[msc - 1] && msc > 3) {                                                       // :151-182
    if (pwtail1 <= q) {
      if (ev) *ev |= kWcap2EvIfrsrfTailErr;
      return real(-999.0f);
    }
    const real ftail = div_f(real(1.0f), sub_f(pwtail1, q));
    const real sig_m = spcsig[msc - 1];
    const real ctail = (fmax > real(100.0f))
                           ? real(0.0f)
                           : mul_f(Profile::powf(fmax, q), Profile::powf(div_f(sig_m, fmax), pwtail1));
    const real sig_m_q = sub_f(Profile::powf(sig_m, q), ctail);
    for (int32_t id = 0; id < mdc; ++id) {
      const real ehfr = mul_f(ac2_at(id, msc - 1), sig_m);
      pmom = add_f(pmom, mul_f(mul_f(mul_f(ehfr, sig_m_q), ddir), ftail));
    }
  }
  return pmom;
}

// Compute FRFAC(0..isstop-1) for IFRSRF == 1 (SWAN 41.51 swancom2.ftn:2160-2176).
template <class Profile = math::Strict, bool kMutants = false, class Ac2At>
SWG_FN uint32_t ssurf_ifrsrf_frfac(const SurfExt2Const& c, int32_t mdc, int32_t msc, int32_t isstop,
                                   const real* spcsig, Ac2At ac2_at, real* frfac_out) {
  using namespace math::detail;
  for (int32_t is = 0; is < isstop; ++is) frfac_out[is] = real(1.0f);
  if (c.ifrsrf != 1) return 0u;
  if constexpr (kMutants) {
    if (c.mutant == kWcap2MutIfrsrfFlat) return kWcap2EvIfrsrfRan;
  }
  uint32_t ev = kWcap2EvIfrsrfRan;
  const real pp = c.psurf16;
  const real fmin = mul_f(c.pi2, c.psurf17);
  const real fmax = mul_f(c.pi2, c.psurf18);
  const real etot0 = swan_intgrat_spc_type1<Profile>(real(0.0f), fmin, fmax, mdc, msc, spcsig, ac2_at, c.ddir, c.pwtail1, &ev);
  const real eptot = swan_intgrat_spc_type1<Profile>(pp, fmin, fmax, mdc, msc, spcsig, ac2_at, c.ddir, c.pwtail1, &ev);
  // Verbatim swancom2.ftn:2170-2175: FAC = ETOT0 / EPTOT computed unconditionally; flag zero-EPTOT if ETOT0 > 1e-8.
  const real fac = div_f(etot0, eptot);
  if (etot0 > real(1.0e-8f)) {
    if (eptot == real(0.0f)) ev |= kWcap2EvIfrsrfZeroEptot;
    for (int32_t is = 0; is < isstop; ++is) {
      frfac_out[is] = mul_f(fac, Profile::powf(spcsig[is], pp));
    }
  }
  return ev;
}

// =========================================================================================================
// 3. ISURF = 7 (Saprykina et al. 2017 ASYM) + IDISRF = 1 (KTETA) + IFRSRF = 1 (FRFAC) SSURF point kernel
//    SWAN 41.51 swancom2.ftn:3247-3329 BRKPAR, swancom1.ftn:5964-6012 SINTGRL, swancom2.ftn:2092-2195 SSURF
// =========================================================================================================
struct Isurf7Out {
  real brcoef_raw = real(0.0f);
  real gambr = real(0.73f);
  real kteta = real(1.0f);
  real hm = real(0.0f);
  real qb = real(0.0f);
  real e1 = real(0.0f);
  real e2 = real(0.0f);
  int32_t isigm = -1;
};

// BRKPAR ISURF = 7 + IDISRF = 1 (scratch_ed requires >= msc reals).
template <class Profile = math::Strict, bool kMutants = false, class Ac2At>
SWG_FN uint32_t brkpar_isurf7(const SurfExt2Const& c, int32_t mdc, int32_t msc, Ac2At ac2_at,
                              const real* spcsig, const real* ecos, const real* esin,
                              real* scratch_ed, Isurf7Out* out) {
  using namespace math::detail;
  uint32_t ev = 0u;
  Isurf7Out r{};
  if (c.isurf == 7) {                                                                            // :3247-3293
    real emax = real(0.0f);
    int32_t isigm = -1;
    for (int32_t is = 0; is < msc; ++is) {
      real s_ac = real(0.0f);
      for (int32_t id = 0; id < mdc; ++id) s_ac = add_f(s_ac, ac2_at(id, is));
      const real ed_is = mul_f(mul_f(s_ac, spcsig[is]), c.ddir);
      scratch_ed[is] = ed_is;
      if (ed_is > emax) {
        emax = ed_is;
        isigm = is + 1;  // 1-based Fortran ISIGM
      }
    }
    r.isigm = isigm;
    real e1 = real(0.0f), e2 = real(0.0f);
    if (isigm > 0) {                                                                             // :3265-3278
      e1 = scratch_ed[isigm - 1];
      const int32_t is2 = static_cast<int32_t>(div_f(Profile::logf(real(2.0f)), c.frintf));
      const real xis = Profile::expf(c.frintf);
      const real xis_p = Profile::powi(xis, is2);
      const real xis_p1 = Profile::powi(xis, is2 + 1);
      const real w2 = div_f(sub_f(real(2.0f), xis_p), sub_f(xis_p1, xis_p));
      const real w1 = sub_f(real(1.0f), w2);
      if (isigm + is2 < msc) {
        e2 = add_f(mul_f(w1, scratch_ed[isigm + is2 - 1]), mul_f(w2, scratch_ed[isigm + is2]));
      }
    }
    r.e1 = e1;
    r.e2 = e2;
    if (isigm <= 0) {                                                                            // :3285-3292
      r.brcoef_raw = real(0.0f);
      ev |= kWcap2EvIsurf7EmptySpc;
    } else if (e2 > mul_f(real(0.35f), e1)) {
      r.brcoef_raw = c.psurf4;
      ev |= kWcap2EvIsurf7Harmonic;
    } else {
      r.brcoef_raw = real(-1.0f);
      ev |= kWcap2EvIsurf7Biphase;
    }
  } else {
    r.brcoef_raw = c.psurf2;
  }

  if (c.idisrf == 1) {                                                                           // :3298-3329
    ev |= kWcap2EvIdisrfRan;
    real eex = real(0.0f), eey = real(0.0f), etots = real(0.0f);
    for (int32_t id = 0; id < mdc; ++id) {
      real ead = real(0.0f);
      for (int32_t is = 0; is < msc; ++is) {
        const real s1 = spcsig[is];
        ead = add_f(ead, mul_f(mul_f(s1, s1), ac2_at(id, is)));
      }
      etots = add_f(etots, ead);
      eex = add_f(eex, mul_f(ead, ecos[id]));
      eey = add_f(eey, mul_f(ead, esin[id]));
    }
    real dspr = real(0.0f);
    if (etots > real(0.0f)) {
      const real cdir = div_f(eex, etots);
      const real sdir = div_f(eey, etots);
      const real fac1 = detail::wc2_min(real(1.0f), sqrt_f(add_f(mul_f(cdir, cdir), mul_f(sdir, sdir))));
      dspr = sqrt_f(sub_f(real(2.0f), mul_f(real(2.0f), fac1)));
    }
    const real den = mul_f(div_f(c.psurf15, real(180.0f)), c.pi);
    r.kteta = detail::wc2_max(real(1.0f), div_f(dspr, den));
    if constexpr (kMutants) {
      if (c.mutant == kWcap2MutIdisrfOne) r.kteta = real(1.0f);
    }
  } else {
    r.kteta = real(1.0f);
  }
  *out = r;
  return ev;
}

// Full standalone point execution for ISURF = 7 + IFRSRF = 1 + IDISRF = 1.
// scratch_msc requires >= 2 * msc reals (ed[msc] + frfac[msc]).
template <class Profile = math::Strict, bool kMutants = false>
SWG_FN uint32_t ssurf_ext2_point(const SurfExt2Const& c, int32_t mdc, int32_t msc, int32_t isstop,
                                 const int32_t* idcmin, const int32_t* idcmax, const real* ac2,
                                 const real* spcsig, const real* ecos, const real* esin,
                                 real dep2, real etot, real smebrk, real biph,
                                 int32_t swpdir, int32_t ix, int32_t iy, int32_t mxc, int32_t iter,
                                 real* scratch_2msc, real& gambr_io, real& qb_io,
                                 real* imatra, real* imatda, real* dissc0 = nullptr,
                                 real* dissc1 = nullptr, Isurf7Out* out_info = nullptr) {
  using namespace math::detail;
  const detail::Wc2FlatAc2 ac2_at{ac2, mdc};
  real* const ed_buf = scratch_2msc;
  real* const frfac = scratch_2msc + msc;

  Isurf7Out info{};
  uint32_t ev = brkpar_isurf7<Profile, kMutants>(c, mdc, msc, ac2_at, spcsig, ecos, esin, ed_buf, &info);

  // SINTGRL ISURF = 7 sweep-1 GAMBR & HM (swancom1.ftn:5964-5987)
  real hm;
  if (c.isurf == 7) {
    const bool swp1 = (swpdir == 1) || (swpdir == 2 && ix == 1) || (swpdir == 3 && iy == 1) ||
                      (swpdir == 4 && ix == mxc && iy == 1);
    if (swp1) {
      real brc = info.brcoef_raw;
      if (brc < real(0.0f)) {
        if (biph < real(0.0f)) {
          real b_coef = real(0.3f);
          if constexpr (kMutants) {
            if (c.mutant == kWcap2MutIsurf7Biph) b_coef = real(0.45f);
          }
          brc = sub_f(c.psurf4, mul_f(mul_f(b_coef, c.psurf5), biph));                           // :5976
        } else {
          brc = real(0.0f);
          ev |= kWcap2EvIsurf7NegSlope;
        }
      }
      gambr_io = brc;
    }
    hm = mul_f(gambr_io, dep2);
  } else {
    hm = mul_f(info.brcoef_raw, dep2);
  }
  info.gambr = gambr_io;
  info.hm = hm;

  if (etot > real(0.0f)) qb_io = detail::wc2_frabre(hm, etot, info.kteta);
  info.qb = qb_io;
  if (out_info) *out_info = info;

  ev |= ssurf_ifrsrf_frfac<Profile, kMutants>(c, mdc, msc, isstop, spcsig, ac2_at, frfac);

  // SSURF DOUBLE PRECISION site (swancom2.ftn:2092-2195): literal IEEE division (no hidden HM > 0 guard!).
  // When HM == 0 and ETOT > 0, BB = +Inf -> full breaking WS = (PSURF(1)/PI) * SMEBRK, SbrD = 0.
  const double dhm = static_cast<double>(hm);
  const double dkt = static_cast<double>(info.kteta);
  const double bb = div_d(mul_d(8.0, static_cast<double>(etot)), mul_d(dkt, mul_d(dhm, dhm)));
  double surfa0 = 0.0, surfa1 = 0.0;
  const double dqb = static_cast<double>(qb_io);
  const double diff = sub_d(bb, dqb);
  const double abs_diff = diff < 0.0 ? -diff : diff;
  if (d2f_rn(bb) > real(0.0f) && d2f_rn(abs_diff) > real(0.0f)) {
    const double a_pi = div_d(static_cast<double>(c.psurf1), static_cast<double>(c.pi));
    double ws = 0.0, sbrd = 0.0;
    if (bb < 1.0) {
      ws = div_d(mul_d(mul_d(a_pi, dqb), static_cast<double>(smebrk)), bb);
      sbrd = div_d(mul_d(ws, sub_d(1.0, dqb)), diff);
    } else {
      ws = mul_d(a_pi, static_cast<double>(smebrk));
      sbrd = 0.0;
    }
    surfa0 = sbrd;
    surfa1 = add_d(ws, sbrd);
  }
  double temp1 = mul_d(surfa0, dkt);
  double temp2 = mul_d(surfa1, dkt);
  if (c.igen == 4 && iter > 1) {
    temp1 = 0.0;
    temp2 = 0.0;
  }

  for (int32_t is = 0; is < isstop; ++is) {
    const double df = static_cast<double>(frfac[is]);
    const double sa0 = mul_d(temp1, df);
    const double sa1 = mul_d(temp2, df);
    const real rs1 = d2f_rn(sa1);
    for (int32_t iddum = idcmin[is]; iddum <= idcmax[is]; ++iddum) {
      const int32_t id0 = detail::wc2_wrap_id0(iddum, mdc);
      const int64_t b = static_cast<int64_t>(id0) + static_cast<int64_t>(mdc) * is;
      imatda[b] = add_f(imatda[b], rs1);
      const real rd0 = d2f_rn(mul_d(sa0, static_cast<double>(ac2[b])));
      imatra[b] = add_f(imatra[b], rd0);
      if (dissc0) dissc0[b] = sub_f(dissc0[b], rd0);
      if (dissc1) dissc1[b] = add_f(dissc1[b], rs1);
    }
  }
  return ev;
}

}  // namespace phys
}  // namespace swg
