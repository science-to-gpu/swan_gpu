// Wind input of the structured scheme: WINDP1 (host-frozen), WNDPAR + WINDP2 + WINDP3 (PRECOR iteration 1,
// IWIND = 2) and SWIND5 (Yan, IWIND = 5 selected by GEN3 WESTH) on the device.
// Provenance:
//   SWAN 41.51 swancom1.ftn:1613-1645 SWCOMP PRECOR: iteration 1 runs IWIND=2, IWCAP=0, IQUAD=0, PNUMS(20)=1E22,
//                                     PNUMS(30)=0; iteration 2 restores the user's settings
//   SWAN 41.51 swancom1.ftn:3410-3421 SWOMPU  UFRIC = FPM = 1E-15; WINDP1; COMPDA(K,JUSTAR) = UFRIC (IWIND /= 4)
//   SWAN 41.51 swancom1.ftn:7417-7481 SOURCE  SWIND0 (PWIND(31) > 1E-20, refused), WNDPAR (IWIND 1/2), SWIND5 (IWIND 5)
//   SWAN 41.51 swancom1.ftn:3803-3804 SWOMPU  WINDP3 after the solve for IWIND 1/2
//   SWAN 41.51 swancom3.ftn:30-548     WNDPAR
//   SWAN 41.51 swancom3.ftn:549-1139   WINDP1
//   SWAN 41.51 swancom3.ftn:1140-1374  WINDP2
//   SWAN 41.51 swancom3.ftn:1378-1547  WINDP3
//   SWAN 41.51 swancom3.ftn:2693-2928  SWIND5
//
// WINDP1 depends on the point's wind and the spectral grid only (IDRAG 1/2, ICUR = 0): forcing-epoch frozen
// on the host with the oracle's libm (atan2f/cosf/sinf/sqrtf, K6 pin), once per variant (IWIND 1/2 vs >= 3).
// WNDPAR's depth/forcing-only terms (DND, SIGPKD, ALPMD) and DIRDIS (ITER = 1, IGEN = 3) likewise; the
// action-dependent terms (ETOTW, ALPM, GROWW, the source) are live on the device.
#pragma once
#include <cmath>
#include <cstdint>
#include <vector>

#include "core/fn.h"
#include "core/policy.h"
#include "math/frozen_tables.h"
#include "math/math.h"
#include "point/windcap_model.h"

namespace swg {
namespace phys {

// ---------------------------------------------------------------------------------------------------------
// host: WINDP1 (swancom3.ftn:780-1114) for one point, ICUR = 0, IDRAG in {1, 2}
struct WindP1In {
  int32_t iwind;  // 2 (variant 0) or >= 3 (variant 1)
  int32_t idrag;
  int32_t mdc;
  float awx, awy;              // VARWI ? (WX2, WY2) : (U10 COS WDIC, U10 SIN WDIC)
  float spcdir1, spcdirm;      // SPCDIR(1,1), SPCDIR(MDC,1)
  float pi, pi2, ddir, grav, cdcap, pwind12, pwind13;
};
struct WindP1Out {
  float wind10, thetaw, ufric, fpm;
  int32_t idwmin, idwmax;
};

inline int32_t f_nint(float x) { return static_cast<int32_t>(std::lround(x)); }  // Fortran NINT (half away from zero)

inline void windp1_host(const WindP1In& a, WindP1Out* o) {
  const float rwx = a.awx, rwy = a.awy;  // ICUR = 0 (swancom3.ftn:796-799)
  float wind10 = std::sqrt(rwx * rwx + rwy * rwy);
  float thetaw;
  if (wind10 > 0.f) {
    thetaw = std::atan2(rwy, rwx);
    thetaw = std::fmod(thetaw + a.pi2, a.pi2);  // MOD((THETAW + PI2), PI2)
  } else {
    thetaw = 0.f;
  }
  const float sdmean = 0.5f * (a.spcdir1 + a.spcdirm);
  if (thetaw < sdmean - a.pi) thetaw = thetaw + 2.f * a.pi;
  if (thetaw > sdmean + a.pi) thetaw = thetaw - 2.f * a.pi;
  int32_t idwmin, idwmax;
  if ((thetaw - 0.5f * a.pi) <= a.spcdir1) {
    if ((thetaw + 1.5f * a.pi) >= a.spcdirm) idwmin = 1;
    else idwmin = f_nint((thetaw + 1.5f * a.pi - a.spcdir1) / a.ddir) + 1;
  } else {
    idwmin = f_nint((thetaw - 0.5f * a.pi - a.spcdir1) / a.ddir) + 1;
  }
  if ((thetaw + 0.5f * a.pi) >= a.spcdirm) {
    if ((thetaw - 1.5f * a.pi) <= a.spcdir1) idwmax = a.mdc;
    else idwmax = f_nint((thetaw - 1.5f * a.pi - a.spcdir1) / a.ddir) + 1;
  } else {
    idwmax = f_nint((thetaw + 0.5f * a.pi - a.spcdir1) / a.ddir) + 1;
  }
  if (idwmin > idwmax) idwmax = a.mdc + idwmax;
  float ufric = 1.e-15f, fpm = 1.e-15f, cdrag;
  if (a.iwind == 1 || a.iwind == 2) {
    if (wind10 < a.pwind12) wind10 = a.pwind12;
    fpm = 2.f * a.pi * a.pwind13 * a.grav / wind10;
    if (a.idrag == 1) {
      if (wind10 > 7.5f) {
        cdrag = (0.8f + 0.065f * wind10) * 0.001f;
        cdrag = std::fmin(a.cdcap, cdrag);
      } else {
        cdrag = 0.0012875f;
      }
    } else {  // IDRAG = 2
      const float utl = wind10 / 31.5f;
      cdrag = (0.55f + 2.97f * utl + -1.49f * utl * utl) * 0.001f;
      cdrag = std::fmin(a.cdcap, cdrag);
    }
    ufric = std::sqrt(cdrag) * wind10;
    wind10 = wind10 * std::sqrt(((0.8f + 0.065f * wind10) * 0.001f) / ((0.8f + 0.065f * 15.f) * 0.001f));
  } else {
    if (a.idrag == 1) {
      if (wind10 > 7.5f) {
        cdrag = (0.8f + 0.065f * wind10) * 0.001f;
        cdrag = std::fmin(a.cdcap, cdrag);
      } else {
        cdrag = 0.0012875f;
      }
      ufric = std::sqrt(cdrag) * wind10;
    } else {  // IDRAG = 2
      const float utl = wind10 / 31.5f;
      cdrag = (0.55f + 2.97f * utl + -1.49f * utl * utl) * 0.001f;
      cdrag = std::fmin(a.cdcap, cdrag);
      if (wind10 > 50.7f) ufric = 1.9441f;
      else ufric = std::sqrt(cdrag) * wind10;
    }
    ufric = std::fmax(1.e-15f, ufric);  // swancom3.ftn:1111 MAX(1.E-15, UFRIC)
    fpm = a.grav / (28.0f * ufric);
  }
  o->wind10 = wind10;
  o->thetaw = thetaw;
  o->ufric = ufric;
  o->fpm = fpm;
  o->idwmin = idwmin;
  o->idwmax = idwmax;
}

// host: WNDPAR depth/forcing constants (swancom3.ftn:405-414, 432-433) for the variant-0 WIND10 of a point
inline void wndpar_frozen_host(float grav, float pi, float dep2, float wind10, float* sigpkd, float* alpmd) {
  const float twopi = 2.f * pi;
  const float dnd = std::fmin(50.f, grav * dep2 / (wind10 * wind10));
  const float sigpk = twopi * 0.13f * grav / wind10;
  *sigpkd = sigpk / std::tanh(0.833f * std::pow(dnd, 0.375f));
  *alpmd = 0.0081f + (0.013f - 0.0081f) * std::exp(-1.f * dnd);
}

// ---------------------------------------------------------------------------------------------------------
// device helpers
// ANYWND(ID): ID (0-based) is reached by IDDUM = IDWMIN..IDWMAX, ID = MOD(IDDUM-1+MDC,MDC)+1
SWG_FN bool w_in_range(int32_t id0, int32_t lo, int32_t hi, int32_t mdc) {
  if (hi < lo) return false;
  if (hi - lo + 1 >= mdc) return true;
  int32_t d = (id0 + 1 - lo) % mdc;
  if (d < 0) d += mdc;
  return lo + d <= hi;
}
SWG_FN int32_t w_wrap(int32_t iddum, int32_t mdc) { return ((iddum - 1 + mdc) % mdc + mdc) % mdc; }  // 0-based ID

// WINDP2 (swancom3.ftn:1300-1333): ETOTW over the wind sector above 0.7 FPM; serial fold (leader only)
template <class Bins>
SWG_FN real windp2_etotw(const Bins& own, const real* spcsig, int32_t msc, int32_t mdc, int32_t idwmin, int32_t idwmax, real fpm,
                         real frinth, real frintf, real ddir, real pwtail6) {
  int32_t isfpm = msc - 1;
  real facint = real(0);
  for (int32_t is = 0; is < msc; ++is) {
    const real sig = spcsig[is];
    if (frinth * sig > (real(0.7) * fpm)) {
      isfpm = is;
      facint = (frinth - real(0.7) * fpm / sig) / (frinth - real(1.) / frinth);
      break;
    }
  }
  real etotw = real(0), sig = real(0), atotd = real(0);
  for (int32_t is = isfpm; is < msc; ++is) {
    sig = spcsig[is];
    atotd = real(0);
    for (int32_t iddum = idwmin; iddum <= idwmax; ++iddum) atotd = atotd + own(w_wrap(iddum, mdc), is);
    if (is == isfpm) etotw = etotw + facint * frintf * (sig * sig) * ddir * atotd;
    else etotw = etotw + frintf * (sig * sig) * ddir * atotd;
  }
  etotw = etotw + pwtail6 * (sig * sig) * ddir * atotd;
  return etotw;
}

// WNDPAR ALPM (swancom3.ftn:396-408). *edml_arms: bit 0 = EDML took PWIND(10), bit 1 = EDML took 1.E-25.
template <class M>
SWG_FN real wndpar_alpm(real etotw, real wind10, real grav, real pwind5, real pwind6abs, real pwind10, real alpmd, int32_t* edml_arms) {
  const real w2 = wind10 * wind10;
  const real w4 = w2 * w2;  // WIND10**4 (gfortran: (x*x)*(x*x))
  real edml = (grav * grav * etotw) / w4;
  if (pwind10 < edml) {
    edml = pwind10;
    *edml_arms |= 1;
  }
  if (edml < real(1.e-25)) {
    edml = real(1.e-25);
    *edml_arms |= 2;
  }
  real alpm = pwind5 * M::powf(real(1.) / edml, pwind6abs);
  if (real(0.0081) > alpm) alpm = real(0.0081);
  real m = alpmd > alpm ? alpmd : alpm;  // MAX(ALPMD, ALPM)
  return real(0.155) < m ? real(0.155) : m;
}

// WNDPAR ALIM1D(IS) (swancom3.ftn:436-441)
template <class M>
SWG_FN real wndpar_alim1d(real alpm, real k, real cg, real sig, real sigpkd) {
  const real temp1 = alpm / (real(2.) * (k * k * k) * cg);
  real arg2 = sigpkd / sig;
  if (real(2.) < arg2) arg2 = real(2.);
  const real a4 = (arg2 * arg2) * (arg2 * arg2);
  const real temp2 = M::expf((real(-5.) / real(4.)) * a4);
  return temp1 * temp2 / sig;
}

// WNDPAR source of one bin (swancom3.ftn:466-528), AICELOC = 0
struct WndparBin {
  real exp_, imp_;
};
SWG_FN WndparBin wndpar_bin(bool groww, real ac2cen, real alimw, real cosdif, real sigma, real sigpkd, real wind10, real kwave, real facta,
                            real twopi, real pwind2, real pwind3, real pwind4, real pwind9, real grav) {
  WndparBin r{real(0), real(0)};
  const real sigtpi = sigma * twopi;
  const real cinv = kwave / sigma;
  const real factb = pwind2 * pwind9 * sigma / twopi;
  if (groww) {
    real adum;
    if (sigma >= (real(0.7) * sigpkd)) {
      const real wc = wind10 * cosdif;
      const real wc2 = wc * wc;
      adum = facta * (wc2 * wc2);
      const real q = adum / sigtpi;
      adum = real(0.) > q ? real(0.) : q;
    } else {
      adum = real(0.);
    }
    const real b0 = ((wind10 * cinv) * cosdif - pwind3);
    real bdum = real(0.) > b0 ? real(0.) : b0;
    bdum = factb * bdum * real(5.);
    r.exp_ = adum + bdum * ac2cen;
  } else if (ac2cen > real(0.)) {
    real tauinv;
    if (cosdif < real(0.)) {
      tauinv = real(0.);
    } else {
      const real cabs = cosdif < real(0) ? -cosdif : cosdif;
      tauinv = ((sigma * sigma) * wind10 * cabs) / (pwind4 * grav * (twopi * twopi));
    }
    r.exp_ = tauinv * alimw;
    r.imp_ = tauinv;
  }
  return r;
}

// SWIND5 TEMP3(IS) (swancom3.ftn:2885-2888) and the bin term (2897-2909), AICELOC = 0
SWG_FN real swind5_temp3(real ufric, real kwave, real sigma, int32_t iwcap) {
  real cof1 = real(0.04), cof2 = real(0.00544), cof3 = real(0.000055);
  if (iwcap == 7) {
    cof1 = real(0.04);
    cof2 = real(0.00552);
    cof3 = real(0.000052);
  }
  const real ustac1 = (ufric * kwave) / sigma;
  const real ustac2 = ustac1 * ustac1;
  return (cof1 * ustac2 + cof2 * ustac1 + cof3);
}
SWG_FN real swind5_swineb(real temp3, real cosdif, real sigma, int32_t iwcap) {
  const real cof4 = iwcap == 7 ? real(0.000302) : real(0.00031);
  const real s = temp3 * cosdif - cof4;
  const real t = s * sigma;
  return real(0.) > t ? real(0.) : t;
}

}  // namespace phys
}  // namespace swg
