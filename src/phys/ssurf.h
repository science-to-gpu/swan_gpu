// Depth-induced breaking, ISURF = 1 (Battjes-Janssen, constant gamma), single-source point code.
// Provenance:
//   SWAN 41.51 swancom2.ftn:1742-1766 FRABRE  fraction of breaking waves QB (REAL*4)
//   SWAN 41.51 swancom2.ftn:2092-2155 SSURF   BB, WS, SbrD, SURFA0/1, DISBK (DOUBLE PRECISION site)
//   SWAN 41.51 swancom2.ftn:2160-2195 SSURF   FRFAC = 1 (IFRSRF = 0), TEMP1/2 = SURFA0/1 * KTETA,
//                                             per sector bin IMATDA/IMATRA/DISSC0(:,:,2)/DISSC1(:,:,2)
//   SWAN 41.51 swancom2.ftn:3121-3123 BRKPAR  ISURF = 1: BRCOEF = PSURF(2) ; :3328 KTETA = 1 (IDISRF = 0)
// FRABRE's EXP is swg::math::strict::expf in every build profile (NUMERIC §6.4: transcendentals that decide a
// branch-dependent physical fraction stay bit-exact in prod).
#pragma once
#include <cstdint>

#include "core/fn.h"
#include "core/policy.h"
#include "math/strict.h"

namespace swg {
namespace phys {

// SWAN 41.51 swancom2.ftn:1742-1766 FRABRE. `arm` (witness): 0 = QB 0 (B <= 0.2), 1 = partial (0.2 < B < 1), 2 = QB 1.
SWG_FN real frabre(real hm, real etot, real kteta, int32_t* arm) {
  real b;
  if (hm > real(0) && etot >= real(0)) {
    b = sqrt_r(real(8) * etot / (hm * hm));
    b = b / sqrt_r(kteta);
  } else {
    b = real(0);
  }
  real qo = real(0);  // QO is assigned for B <= 1 only and read only for B < 1 (swancom2.ftn:1749-1753)
  if (b <= real(0.5)) {
    qo = real(0);
  } else if (b <= real(1)) {
    const real t = real(2) * b - real(1);
    qo = t * t;  // (2.*B - 1.)**2: constant integer power, inlined as one multiply by gfortran
  }
  real qbloc;
  if (b <= real(0.2)) {
    qbloc = real(0);
    *arm = 0;
  } else if (b < real(1)) {
    const real b2 = b * b;
    const real z = swg::math::strict::expf((qo - real(1)) / b2);
    qbloc = qo - b2 * (qo - z) / (b2 - z);  // QO - (B2*(QO-Z))/(B2-Z): left-to-right * and /
    *arm = 1;
  } else {
    qbloc = real(1);
    *arm = 2;
  }
  return qbloc;
}

// SSURF scalars of one point (ISURF = 1). DOUBLE PRECISION: SWAN's own site (swancom2.ftn:2041-2043).
struct SurfScalars {
  double temp1, temp2;  // SURFA0 * KTETA, SURFA1 * KTETA (FRFAC = 1 for IFRSRF = 0)
  real disbk;           // DISBK = -REAL(WS) (ETOT > 0) else 0
  int32_t arm;          // 0: no dissipation (BB <= 0 or BB = QB), 1: BB < 1, 2: BB >= 1
};

// SWAN 41.51 swancom2.ftn:2092-2155, 2177-2178 (ISURF = 1, IGEN = 3: the IGEN = 4 reset does not apply).
SWG_FN SurfScalars ssurf_scalars(real etot, real hm, real qb, real smebrk, real kteta, real psurf1, real pi) {
  SurfScalars s;
  const double dhm = static_cast<double>(hm);
  const double bb = 8.0 * static_cast<double>(etot) / (static_cast<double>(kteta) * (dhm * dhm));  // DBLE(HM)**2 = one multiply
  double surfa0 = 0.0, surfa1 = 0.0, ws = 0.0;
  const real fmean = smebrk;  // ISURF /= 6
  const double dqb = static_cast<double>(qb);
  if (static_cast<real>(bb) > real(0) && static_cast<real>(bb - dqb < 0.0 ? -(bb - dqb) : (bb - dqb)) > real(0)) {
    double sbrd;
    if (bb < 1.0) {
      ws = (static_cast<double>(psurf1) / static_cast<double>(pi)) * dqb * static_cast<double>(fmean) / bb;
      sbrd = ws * (1.0 - dqb) / (bb - dqb);
      s.arm = 1;
    } else {
      ws = (static_cast<double>(psurf1) / static_cast<double>(pi)) * static_cast<double>(fmean);
      sbrd = 0.0;
      s.arm = 2;
    }
    surfa0 = sbrd;
    surfa1 = ws + sbrd;
  } else {
    surfa0 = 0.0;
    surfa1 = 0.0;
    s.arm = 0;
  }
  s.disbk = etot > real(0) ? -static_cast<real>(ws) : real(0);
  s.temp1 = surfa0 * static_cast<double>(kteta);
  s.temp2 = surfa1 * static_cast<double>(kteta);
  return s;
}

// One sector bin (swancom2.ftn:2184-2193; FRFAC(IS) = 1. so SURFA0/1 = TEMP1/2 * 1.0D0 = TEMP1/2 exactly):
//   IMATDA += REAL(SURFA1) ; DIS0 = SURFA0 * DBLE(AC2) ; IMATRA += REAL(DIS0)
//   DISSC0(:,:,2) -= REAL(DIS0) ; DISSC1(:,:,2) += REAL(SURFA1)
SWG_FN void ssurf_bin(const SurfScalars& s, real ac2, real& imatra, real& imatda, real& dissc0_srf, real& dissc1_srf) {
  const double surfa0 = s.temp1 * 1.0;
  const double surfa1 = s.temp2 * 1.0;
  const real rs1 = static_cast<real>(surfa1);
  imatda = imatda + rs1;
  const double dis0 = surfa0 * static_cast<double>(ac2);
  const real rd0 = static_cast<real>(dis0);
  imatra = imatra + rd0;
  dissc0_srf = dissc0_srf - rd0;
  dissc1_srf = dissc1_srf + rs1;
}

}  // namespace phys
}  // namespace swg
