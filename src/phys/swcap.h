// Whitecapping (SWCAP IWCAP = 7, van der Westhuysen 2007) and the M_WCAP moments of SINTGRL.
// Provenance:
//   SWAN 41.51 swancom1.ftn:5794-5897 SINTGRL  ETOT_DSIG ... ACTOT, ETOT1, ETOT2, ETOT4, EDRKTOT, EKTOT, tails,
//                                              SIGM01, KM01, SIGM_10, KM_WAM = (ETOT/EDRKTOT)**2., SIGM_WAM
//   SWAN 41.51 swancom2.ftn:2453-2457 SWCAP    IF (ETOT|ETOT2|ETOT4|ACTOT|EDRKTOT .LE. 0.) RETURN
//   SWAN 41.51 swancom2.ftn:2556-2592 SWCAP    IWCAP = 7: C_K, EF(IS), B, FBR, P, FAC1, FAC2, WCAP(IS)
//   SWAN 41.51 swancom2.ftn:2612-2618 SWCAP    IMATDA += WCAP(IS), DISSC1(ID,IS,1) += WCAP(IS) over IDCMIN..IDCMAX
//   pinned serial operation order: tests/math/bench_math_cuda.cu (swcap_ 0xccf15..0xcd08d, lane m1b-math)
//
// The moments are task-local (never module state): Q2 (L0021) — SWAN's static M_WCAP::ACTOT survives a
// zero-energy task; SWCAP returns on ETOT <= 0 before it reads any moment, so the value is dead. The Q2
// canary (kWCanaryQ2Moments) poisons the non-reset moments of zero-energy tasks to sNaN and proves it.
#pragma once
#include <cmath>
#include <cstdint>

#include "core/fn.h"
#include "core/policy.h"
#include "math/frozen_tables.h"
#include "math/math.h"
#include "point/windcap_model.h"

namespace swg {
namespace phys {

// M_WCAP moments of one task (order of WCapture::mw / savepoint pt.src.wcap.MWCAP)
struct WMoments {
  real actot, edrktot, ektot, etot1, etot2, etot4, km_wam, km01, sigm_wam, sigm_10, sigm01;
  uint32_t def;  // bit i: moment i was assigned in this task
};

// SINTGRL moments for ETOT > 0 (swancom1.ftn:5836-5883). fs[is] = SUM(AC2(:,IS,K)) (serial fold over ID).
// sp1, sp2, sp3, sp5 = SIGPOW(:,1), (:,2), (:,3), (:,5); kw = KWAVE(:,1). Leader only.
template <class M>
SWG_FN WMoments wcap_moments(const real* fs, const real* sp1, const real* sp2, const real* sp3, const real* sp5, const real* kw, int32_t msc,
                             real frintf_x_ddir, real frintf, real etot, real dep2, real grav, real pwtail5, real pwtail7, real pwtail8) {
  WMoments m;
  // swancom1.ftn:5789-5792: the reset moments
  m.km_wam = real(10.);
  m.km01 = real(10.);
  m.sigm01 = real(10.);
  m.sigm_10 = real(10.);
  m.def = (1u << 6) | (1u << 7) | (1u << 9) | (1u << 10);
  real actot = real(0), etot1 = real(0), etot2 = real(0), etot4 = real(0), edrktot = real(0), ektot = real(0);
  for (int32_t is = 0; is < msc; ++is) {
    const real actot_dsig = fs[is] * sp1[is] * frintf_x_ddir;
    actot = actot + actot_dsig;
  }
  for (int32_t is = 0; is < msc; ++is) etot1 = etot1 + (fs[is] * sp1[is] * frintf_x_ddir) * sp2[is];
  for (int32_t is = 0; is < msc; ++is) etot2 = etot2 + (fs[is] * sp1[is] * frintf_x_ddir) * sp3[is];
  for (int32_t is = 0; is < msc; ++is) etot4 = etot4 + (fs[is] * sp1[is] * frintf_x_ddir) * sp5[is];
  for (int32_t is = 0; is < msc; ++is) edrktot = edrktot + (fs[is] * sp2[is] * frintf_x_ddir) / std::sqrt(kw[is]);
  for (int32_t is = 0; is < msc; ++is) ektot = ektot + (fs[is] * sp2[is] * frintf_x_ddir) * kw[is];
  const int32_t l = msc - 1;
  const real actot_dsig_l = fs[l] * sp1[l] * frintf_x_ddir;
  const real etot_dsig_l = fs[l] * sp2[l] * frintf_x_ddir;
  actot = actot + pwtail5 * actot_dsig_l / frintf;
  etot1 = etot1 + pwtail7 * etot_dsig_l * sp1[l] / frintf;
  edrktot = edrktot + pwtail5 * etot_dsig_l / (std::sqrt(kw[l]) * frintf);
  ektot = ektot + pwtail8 * etot_dsig_l * kw[l] / frintf;
  m.actot = actot;
  m.etot1 = etot1;
  m.etot2 = etot2;
  m.etot4 = etot4;
  m.edrktot = edrktot;
  m.ektot = ektot;
  m.def |= 0x3Fu;  // ACTOT EDRKTOT EKTOT ETOT1 ETOT2 ETOT4
  if (etot1 > real(0.)) m.sigm01 = etot1 / etot;
  if (ektot > real(0.)) m.km01 = ektot / etot;
  if (actot > real(0.)) m.sigm_10 = etot / actot;
  m.sigm_wam = real(0);
  if (edrktot > real(0.)) {
    const real q = etot / edrktot;
    m.km_wam = q * q;  // ( ETOT / EDRKTOT )**2.  (gfortran: pow(x, 2.0) -> x*x)
    m.sigm_wam = std::sqrt(grav * m.km_wam * M::tanhf(m.km_wam * dep2));
    m.def |= 1u << 8;
  }
  return m;
}

// SWCAP IWCAP = 7 guards (swancom2.ftn:2453-2457)
SWG_FN bool swcap7_active(real etot, const WMoments& m, bool drop_etot_guard) {
  if (!drop_etot_guard && etot <= real(0.)) return false;
  if (m.etot2 <= real(0.)) return false;
  if (m.etot4 <= real(0.)) return false;
  if (m.actot <= real(0.)) return false;
  if (m.edrktot <= real(0.)) return false;
  return true;
}

// SWCAP IWCAP = 7 WCAP(IS) (swancom2.ftn:2556-2592). own(id,is) = AC2(:,:,K); one IS per call (any lane).
// frozen: half_p, f2pow, fac2 from math::frozen::build_westhuysen_p_tables (ForcingEpoch, IWIND = 5, IDRAG 1/2/4).
template <class M, class Bins>
SWG_FN real swcap7_wcap(const Bins& own, int32_t is, int32_t mdc, real sig, real k, real cgo, real ufric, real etot, const WMoments& m,
                        real pi2, real ddir, real grav, real pwcap1_user, real brkd, bool frozen, real half_p_f, real f2pow_f, real fac2_f) {
  using namespace math::detail;
  // C_K(IS) = PWCAP1 * (1. - PWCAP10 + PWCAP10 * (KWAVE/KM_WAM)**N1) * (STP_OV/STP_PM)**N2,
  //   PWCAP1 = 3.00E-5, PWCAP2 = 3.02E-3, PWCAP9 = 2., PWCAP10 = 0., PWCAP11 = 1. (local constants, 2557-2561)
  const real pwcap1 = real(3.00E-5), pwcap2 = real(3.02E-3), pwcap9 = real(2.), pwcap10 = real(0.), pwcap11 = real(1.);
  const real stp_ov = m.km_wam * std::sqrt(etot);
  const real stp_pm = std::sqrt(pwcap2);
  const real n1 = pwcap11;
  const real n2 = real(2.) * pwcap9;
  const real c_k = pwcap1 * (real(1.) - pwcap10 + pwcap10 * M::powf(k / m.km_wam, n1)) * M::powf(stp_ov / stp_pm, n2);
  // EF(IS) = SUM over ID of AC2*SPCSIG*PI2*DDIR (swancom2.ftn:2571-2574)
  real ef = real(0.);
  for (int32_t id = 0; id < mdc; ++id) ef = ef + own(id, is) * sig * pi2 * ddir;
  const real b = (real(1.) / pi2) * cgo * (k * k * k) * ef;
  const real bb = b / brkd;
  const real fbr = real(0.5) * (real(1.) + M::tanhf(real(10.) * (std::sqrt(bb) - real(1.))));
  real half_p, fac2, f2pow;
  if (frozen) {
    half_p = half_p_f;
    fac2 = fac2_f;
    f2pow = f2pow_f;
  } else {
    const real p = real(3.) + M::tanhf(real(25.76) * (ufric * k / sig - real(0.1)));
    half_p = p / real(2.);
    fac2 = std::sqrt(grav * k);
    f2pow = M::powf(fac2 / sig, half_p - real(1.));
  }
  const real fac1 = M::powf(bb, half_p);
  // WCAP = FBR*PWCAP(1)*FAC1*(FAC2/SIG)**(P/2.-1.)*FAC2 + (1.-FBR)*C_K*SIGM_10*(KWAVE/KM_WAM)
  return math::frozen::eval_westhuysen_wcap_ordered(fbr, pwcap1_user, fac1, f2pow, fac2, c_k, m.sigm_10, k, m.km_wam);
}

}  // namespace phys
}  // namespace swg
