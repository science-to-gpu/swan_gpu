// Extended whitecapping formulations of SWAN 41.51 — standalone single-source CPU / CUDA header.
// Covers:
//   - IWCAP = 1 : Komen et al. (1984) whitecapping (GEN3 KOMEN, WCAP KOMEN)
//   - IWCAP = 2 : Janssen (1989, 1991) WAM4 whitecapping (GEN3 JANSSEN, WCAP JANSSEN)
//   - IWCAP = 7 : Alves & Banner (2003) / van der Westhuysen (2007) saturation breaking (GEN3 WESTH, WCAP AB)
//                 including optional opposing-current enhancement WCCUR (ICUR == 1 && IWCCUR == 1)
//
// Provenance:
//   SWAN 41.51 swancom2.ftn:2468-2472  SWCAP  (ETOT/ETOT2/ETOT4/ACTOT/EDRKTOT <= 0 guards)
//   SWAN 41.51 swancom2.ftn:2479-2493  SWCAP  (IWCAP = 1, 2: STP_OV, STP_PM, N1, N2, C_K)
//   SWAN 41.51 swancom2.ftn:2538-2604  SWCAP  (IWCAP = 7: C_K, EF, B, FBR, P, FAC1, FAC2, WCAP, WCCUR)
//   SWAN 41.51 swancom2.ftn:2610-2649  SWCAP  (IWCAP = 1, 2: WCAP = C_K * SIGM_10 * (KWAVE/KM_WAM); IMATDA/DISSC1)
//   SWAN 41.51 swancom2.ftn:2671-2686  SWCAP  (IWCAP = 7 && IWCCUR == 1: WCCUR accumulation)
//   SWAN 41.51 swanmain.ftn:1602-1635  SWINIT (default PWCAP parameters)
//   SWAN 41.51 swanpre1.ftn:2465-2521, 2916-2946 (GEN3/WCAP coefficient mapping, incl. PWCAP(1) for Janssen)
//
// Operation order matches pinned serial gfortran -O left-to-right IEEE-754 arithmetic via non-contracted
// swg::math::detail::{add_f,sub_f,mul_f,div_f,sqrt_f} and policy-dispatched swg::math::{Strict,Prod}.
// Compile-time mutant isolation: template<bool kMutants = false> eliminates ALL mutant branches when false.
// Zero STL, zero dynamic allocation, zero exceptions, zero virtuals, zero static locals, zero bare double.
#pragma once
#include <cstdint>

#include "core/fn.h"
#include "math/bits.h"
#include "math/math.h"
#include "math/strict.h"

namespace swg {
namespace phys {

enum WcapExtEvent : uint32_t {
  kWcapEvZeroGuard = 1u << 0,      // returned early on ETOT/ETOT2/ETOT4/ACTOT/EDRKTOT <= 0
  kWcapEvKomenRan = 1u << 1,       // IWCAP = 1 executed
  kWcapEvJanssenRan = 1u << 2,     // IWCAP = 2 executed
  kWcapEvWesthuysenRan = 1u << 3,  // IWCAP = 7 executed
  kWcapEvCurrentEnh = 1u << 4,     // IWCAP = 7 && ICUR == 1 && IWCCUR == 1 executed
  kWcapEvUnsupported = 1u << 5,    // fail closed for unsupported IWCAP
  kWcapEvCurMissingCas = 1u << 6,  // fail closed: IWCAP=7 && ICUR=1 && IWCCUR=1 with cas1 == nullptr
};

enum WcapExtMutant : int32_t {
  kWcapMutNone = 0,
  kWcapMutKomenN2 = 1,    // perturbs steepness exponent N2 in IWCAP = 1, 2
  kWcapMutWesthFbr = 2,   // perturbs FBR transition slope 10. -> 10.5 in IWCAP = 7
  kWcapMutCurDrop = 3,    // drops WCCUR enhancement in IWCAP = 7, IWCCUR = 1
};

// M_WCAP integral moments computed by SINTGRL (swancom1.ftn:5789-5884).
struct WcapExtMoments {
  real etot = real(0.0f);
  real etot2 = real(0.0f);
  real etot4 = real(0.0f);
  real actot = real(0.0f);
  real edrktot = real(0.0f);
  real km_wam = real(10.0f);
  real sigm_10 = real(10.0f);
};

// Constant whitecapping parameters (defaults from SWAN 41.51 swanmain.ftn:1602-1635).
struct WcapExtConst {
  int32_t iwcap = 1;               // 1=Komen, 2=Janssen, 7=Westhuysen(AB)
  int32_t icur = 0;                // 1 if ambient current is active
  int32_t iwccur = 0;              // 1 if WCAP AB CURRENT is enabled
  real pi2 = real(6.28318530717958647692f);
  real grav = real(9.81f);
  real ddir = real(0.0f);
  real pwcap1 = real(2.36e-5f);    // Komen CDS2 / Janssen PWCAP(3)*PWCAP(2)**PWCAP(9) / Westh CDS2=5.0E-5
  real pwcap2 = real(3.02e-3f);    // STPM (Pierson-Moskowitz steepness^2)
  real pwcap3 = real(4.5f);        // Janssen CDS1
  real pwcap4 = real(0.5f);        // Janssen DELTA
  real pwcap9 = real(2.0f);        // POWST
  real pwcap10 = real(1.0f);       // DELTA (1.0 Komen default per 41.41; 0.5 Janssen)
  real pwcap11 = real(1.0f);       // POWK
  real pwcap12 = real(1.75e-3f);   // BR (Westhuysen saturation threshold)
  real pwcap14 = real(0.8f);       // CDS3 (Westhuysen opposing current coefficient)
  int32_t mutant = kWcapMutNone;   // validation-only; ignored when kMutants == false

  SWG_FN static WcapExtConst make_komen(real ddir_rad, real cds2 = real(2.36e-5f), real stpm = real(3.02e-3f),
                                        real powst = real(2.0f), real delta = real(1.0f), real powk = real(1.0f)) {
    WcapExtConst c;
    c.iwcap = 1;
    c.ddir = ddir_rad;
    c.pwcap1 = cds2;
    c.pwcap2 = stpm;
    c.pwcap9 = powst;
    c.pwcap10 = delta;
    c.pwcap11 = powk;
    return c;
  }

  // SWAN 41.51 swanpre1.ftn:2485-2486, 2922-2923: PWCAP(1) = PWCAP(3) * PWCAP(2)**PWCAP(9), PWCAP(10) = PWCAP(4)
  template <class Profile = math::Strict>
  SWG_FN static WcapExtConst make_janssen(real ddir_rad, real cds1 = real(4.5f), real delta = real(0.5f),
                                          real stpm = real(3.02e-3f), real powst = real(2.0f), real powk = real(1.0f)) {
    WcapExtConst c;
    c.iwcap = 2;
    c.ddir = ddir_rad;
    c.pwcap2 = stpm;
    c.pwcap3 = cds1;
    c.pwcap4 = delta;
    c.pwcap9 = powst;
    c.pwcap1 = math::detail::mul_f(cds1, Profile::powf(stpm, powst));
    c.pwcap10 = delta;
    c.pwcap11 = powk;
    return c;
  }

  SWG_FN static WcapExtConst make_westhuysen(real ddir_rad, real cds2 = real(5.0e-5f), real br = real(1.75e-3f),
                                             int32_t icur_in = 0, int32_t iwccur_in = 0, real cds3 = real(0.8f)) {
    WcapExtConst c;
    c.iwcap = 7;
    c.icur = icur_in;
    c.iwccur = iwccur_in;
    c.ddir = ddir_rad;
    c.pwcap1 = cds2;
    c.pwcap12 = br;
    c.pwcap14 = cds3;
    return c;
  }
};

namespace detail {

SWG_FN int32_t wcap_ext_wrap_id0(int32_t iddum, int32_t mdc) {
  const int32_t r = (iddum - 1 + mdc) % mdc;
  return r < 0 ? (r + mdc) : r;
}

SWG_FN real wcap_ext_max(real a, real b) { return a > b ? a : b; }

}  // namespace detail

// SWAN 41.51 swancom2.ftn:2468-2472 SWCAP guards.
SWG_FN bool wcap_ext_active(const WcapExtMoments& m) {
  if (m.etot <= real(0.0f)) return false;
  if (m.etot2 <= real(0.0f)) return false;
  if (m.etot4 <= real(0.0f)) return false;
  if (m.actot <= real(0.0f)) return false;
  if (m.edrktot <= real(0.0f)) return false;
  return true;
}

// SWAN 41.51 swancom2.ftn:2485-2491 & :2552-2558: C_K(IS) for Komen (IWCAP=1), Janssen (IWCAP=2),
// and the non-breaking background dissipation inside Westhuysen (IWCAP=7).
template <class Profile = math::Strict, bool kMutants = false>
SWG_FN real wcap_ext_ck(real pwcap1, real pwcap2, real pwcap9, real pwcap10, real pwcap11,
                        real kwave, real km_wam, real etot, int32_t mutant = kWcapMutNone) {
  using namespace math::detail;
  const real stp_ov = mul_f(km_wam, sqrt_f(etot));
  const real stp_pm = sqrt_f(pwcap2);
  const real n1 = pwcap11;
  real n2 = mul_f(real(2.0f), pwcap9);
  if constexpr (kMutants) {
    if (mutant == kWcapMutKomenN2) n2 = add_f(n2, real(0.1f));
  }
  const real k_term = add_f(sub_f(real(1.0f), pwcap10), mul_f(pwcap10, Profile::powf(div_f(kwave, km_wam), n1)));
  const real s_term = Profile::powf(div_f(stp_ov, stp_pm), n2);
  return mul_f(mul_f(pwcap1, k_term), s_term);
}

// SWAN 41.51 swancom2.ftn:2479-2493, 2611-2614: WCAP(IS) for IWCAP = 1 (Komen) and IWCAP = 2 (Janssen).
template <class Profile = math::Strict, bool kMutants = false>
SWG_FN real wcap_ext_komen_janssen_is(const WcapExtConst& c, const WcapExtMoments& m, real kwave) {
  using namespace math::detail;
  const real c_k = wcap_ext_ck<Profile, kMutants>(
      c.pwcap1, c.pwcap2, c.pwcap9, c.pwcap10, c.pwcap11, kwave, m.km_wam, m.etot, c.mutant);
  return mul_f(mul_f(c_k, m.sigm_10), div_f(kwave, m.km_wam));
}

// SWAN 41.51 swancom2.ftn:2545-2592: live WCAP(IS) for IWCAP = 7 (Alves & Banner 2003 / Westhuysen 2007).
// Also writes FAC1 = (B / BRKD)**(P / 2.) when fac1_out != nullptr (for WCCUR).
template <class Profile = math::Strict, bool kMutants = false, class Ac2At>
SWG_FN real wcap_ext_westhuysen_is(const WcapExtConst& c, const WcapExtMoments& m, Ac2At ac2_at,
                                   int32_t is, int32_t mdc, real sig, real kwave, real cgo, real ufric,
                                   real* fac1_out = nullptr) {
  using namespace math::detail;
  // Local Komen background constants (swancom2.ftn:2545-2549)
  const real c_k = wcap_ext_ck<Profile, false>(
      real(3.00e-5f), real(3.02e-3f), real(2.0f), real(0.0f), real(1.0f), kwave, m.km_wam, m.etot, kWcapMutNone);

  // EF(IS) = SUM_{ID=1..MDC} AC2(ID,IS) * SPCSIG(IS) * PI2 * DDIR (:2568-2571)
  real ef = real(0.0f);
  for (int32_t id = 0; id < mdc; ++id) {
    ef = add_f(ef, mul_f(mul_f(mul_f(ac2_at(id, is), sig), c.pi2), c.ddir));
  }
  const real k3 = mul_f(mul_f(kwave, kwave), kwave);
  const real b = mul_f(mul_f(mul_f(div_f(real(1.0f), c.pi2), cgo), k3), ef);                    // :2575
  const real bb = div_f(b, c.pwcap12);                                                           // :2579, :2587
  real fbr_slope = real(10.0f);
  if constexpr (kMutants) {
    if (c.mutant == kWcapMutWesthFbr) fbr_slope = real(10.5f);
  }
  const real fbr = mul_f(real(0.5f), add_f(real(1.0f), Profile::tanhf(mul_f(fbr_slope, sub_f(sqrt_f(bb), real(1.0f))))));
  const real p_arg = mul_f(real(25.76f), sub_f(div_f(mul_f(ufric, kwave), sig), real(0.1f)));    // :2583
  const real p = add_f(real(3.0f), Profile::tanhf(p_arg));
  const real half_p = div_f(p, real(2.0f));
  const real fac1 = Profile::powf(bb, half_p);                                                   // :2587
  if (fac1_out) *fac1_out = fac1;
  const real fac2 = sqrt_f(mul_f(c.grav, kwave));                                                // :2588
  const real f2pow = Profile::powf(div_f(fac2, sig), sub_f(half_p, real(1.0f)));                 // :2591

  // Exact SWAN 41.51 left-to-right assembly (matches frozen_tables.h eval_westhuysen_wcap_ordered):
  //   term2 = (((1. - fbr) * c_k) * sigm_10) * (kwave / km_wam)
  //   term1 = (((fbr * pwcap1) * fac1) * f2pow) * fac2
  //   wcap  = term2 + term1
  const real term2 = mul_f(mul_f(mul_f(sub_f(real(1.0f), fbr), c_k), m.sigm_10), div_f(kwave, m.km_wam));
  const real term1 = mul_f(mul_f(mul_f(mul_f(fbr, c.pwcap1), fac1), f2pow), fac2);
  return add_f(term2, term1);
}

// SWAN 41.51 swancom2.ftn:2596-2601: opposing-current breaking WCCUR(ID,IS) for IWCAP = 7 && IWCCUR = 1.
template <bool kMutants = false>
SWG_FN real wcap_ext_westhuysen_cur(const WcapExtConst& c, real fac1, real cas_id_is, real sig) {
  using namespace math::detail;
  if constexpr (kMutants) {
    if (c.mutant == kWcapMutCurDrop) return real(0.0f);
  }
  const real ratio = detail::wcap_ext_max(div_f(cas_id_is, sig), real(0.0f));                    // :2598
  return mul_f(mul_f(c.pwcap14, fac1), ratio);                                                   // :2600
}

// Full SWAN 41.51 SWCAP point update for IWCAP in {1 (Komen), 2 (Janssen), 7 (Westhuysen + optional WCCUR)}.
// Updates IMATDA(ID,IS) and optionally DISSC1(ID,IS,1) across IS = 0..isstop-1, IDDUM = IDCMIN(IS)..IDCMAX(IS).
// cas1 may be nullptr unless (iwcap == 7 && icur == 1 && iwccur == 1).
template <class Profile = math::Strict, bool kMutants = false>
SWG_FN uint32_t swcap_ext_point(const WcapExtConst& c, const WcapExtMoments& m, int32_t mdc, int32_t isstop,
                                const int32_t* idcmin, const int32_t* idcmax, const real* ac2,
                                const real* spcsig, const real* kwave1, const real* cgo1, real ufric,
                                const real* cas1, real* imatda, real* dissc1 = nullptr) {
  using namespace math::detail;
  if (!wcap_ext_active(m)) return kWcapEvZeroGuard;                                              // :2468-2472

  if (c.iwcap == 1 || c.iwcap == 2) {
    const uint32_t ev = (c.iwcap == 1) ? kWcapEvKomenRan : kWcapEvJanssenRan;
    for (int32_t is = 0; is < isstop; ++is) {
      const real wcap_is = wcap_ext_komen_janssen_is<Profile, kMutants>(c, m, kwave1[is]);
      for (int32_t iddum = idcmin[is]; iddum <= idcmax[is]; ++iddum) {
        const int32_t id0 = detail::wcap_ext_wrap_id0(iddum, mdc);
        const int64_t b = static_cast<int64_t>(id0) + static_cast<int64_t>(mdc) * is;
        imatda[b] = add_f(imatda[b], wcap_is);                                                   // :2645
        if (dissc1) dissc1[b] = add_f(dissc1[b], wcap_is);                                       // :2646
      }
    }
    return ev;
  }

  if (c.iwcap == 7) {
    if (c.icur == 1 && c.iwccur == 1 && cas1 == nullptr) return kWcapEvCurMissingCas;  // fail closed
    uint32_t ev = kWcapEvWesthuysenRan;
    const bool do_cur = (c.icur == 1 && c.iwccur == 1);
    if (do_cur) ev |= kWcapEvCurrentEnh;
    auto ac2_at = [=](int32_t id0, int32_t is0) -> real {
      return ac2[static_cast<int64_t>(id0) + static_cast<int64_t>(mdc) * is0];
    };
    for (int32_t is = 0; is < isstop; ++is) {
      real fac1 = real(0.0f);
      const real sig = spcsig[is];
      const real wcap_is = wcap_ext_westhuysen_is<Profile, kMutants>(
          c, m, ac2_at, is, mdc, sig, kwave1[is], cgo1[is], ufric, &fac1);
      for (int32_t iddum = idcmin[is]; iddum <= idcmax[is]; ++iddum) {
        const int32_t id0 = detail::wcap_ext_wrap_id0(iddum, mdc);
        const int64_t b = static_cast<int64_t>(id0) + static_cast<int64_t>(mdc) * is;
        imatda[b] = add_f(imatda[b], wcap_is);                                                   // :2645
        if (dissc1) dissc1[b] = add_f(dissc1[b], wcap_is);                                       // :2646
        if (do_cur) {                                                                            // :2671-2685
          const real wccur = wcap_ext_westhuysen_cur<kMutants>(c, fac1, cas1[b], sig);
          imatda[b] = add_f(imatda[b], wccur);
          if (dissc1) dissc1[b] = add_f(dissc1[b], wccur);
        }
      }
    }
    return ev;
  }

  return kWcapEvUnsupported;
}

}  // namespace phys
}  // namespace swg
