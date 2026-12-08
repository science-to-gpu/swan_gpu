// Extended wind drag formulations of SWAN 41.51 (IDRAG = 1..6) — standalone single-source CPU / CUDA header.
// Covers:
//   - IDRAG = 1 : Wu (1982) linear drag with CDCAP
//   - IDRAG = 2 : Zijlema et al. (2012) / FIT quadratic drag (50.7 m/s UFRIC cap for IWIND >= 3)
//   - IDRAG = 3 : Cross-swell directional-spreading drag (DSPR [deg], piecewise linear A..E)
//   - IDRAG = 4 : Hwang (2011) ST6 drag (50.33 m/s cap, USCAP, post-cap SQRT(CDFAC) bias factor)
//   - IDRAG = 5 : Fan et al. (2012) wave-age Charnock drag (SURF_ROUGH_FAN, 5-iter Newton)
//   - IDRAG = 6 : ECMWF drag (SURF_ROUGH_ECMWF, init branch matching SWAN 41.51 swancom1.ftn:3414 UFRIC=1e-15;
//                 fails closed if a caller ever passes UST > 1e-10)
//
// Provenance:
//   SWAN 41.51 swancom3.ftn:764-771, 883-1116 WINDP1          (DSPR, IDRAG=1..6, Bouws IWIND=1/2, FPM)
//   SWAN 41.51 SdsBabanin.ftn90:2274-2416     SURF_ROUGH_FAN  (IDRAG=5: G=9.8, CAPA=0.4, PII=3.141517)
//   SWAN 41.51 SdsBabanin.ftn90:2419-2610     SURF_ROUGH_ECMWF(IDRAG=6: G=9.81, CAPA=0.4, PII=3.141517, AFA=0.01)
//
// Zero dynamic allocation, zero STL, zero exceptions, zero virtuals, zero static locals, zero bare double.
// Compile-time mutant isolation: template<bool kMutants = false> eliminates ALL mutant branches when false.
#pragma once
#include <cstdint>

#include "core/fn.h"
#include "math/bits.h"
#include "math/math.h"
#include "math/strict.h"

namespace swg {
namespace phys {

enum DragExtEvent : uint32_t {
  kDragEvWuRan = 1u << 0,
  kDragEvZijlemaRan = 1u << 1,
  kDragEvZijlemaCap50 = 1u << 2,    // WIND10 > 50.7 -> UFRIC = 1.9441
  kDragEvSwellRan = 1u << 3,
  kDragEvSwellCross = 1u << 4,      // DSPR == 50.0 exact cross-swell arm
  kDragEvHwangRan = 1u << 5,
  kDragEvHwangCap50 = 1u << 6,      // WIND10 > 50.33 -> UFRIC = 2.02558
  kDragEvFanRan = 1u << 7,
  kDragEvFanCalm = 1u << 8,         // U <= 0 guard
  kDragEvEcmwfInit = 1u << 9,        // UST <= 1e-10 verbatim SWAN 41.51 path (swancom1.ftn:3414 UFRIC=1e-15)
  kDragEvEcmwfUnreachable = 1u << 10,// UST > 1e-10 unreachable in SWAN 41.51 -> fail closed (no unsourced repairs)
  kDragEvUnsupported = 1u << 12,
};

enum DragExtMutant : int32_t {
  kDragMutNone = 0,
  kDragMutZijlemaRr = 1,    // perturbs RR (-1.49 -> -1.39) in IDRAG = 2
  kDragMutSwellNa = 2,      // perturbs NA (1.05 -> 1.15) in IDRAG = 3
  kDragMutHwangCdfac = 3,   // perturbs Hwang polynomial constant in IDRAG = 4
  kDragMutFanZch = 4,       // perturbs 0.023 -> 0.028 in SURF_ROUGH_FAN (IDRAG = 5)
  kDragMutEcmwfZ0 = 5,      // perturbs Z0FTN coeff (0.0185/0.085) in live SURF_ROUGH_ECMWF init path (IDRAG = 6)
};

struct DragExtConst {
  int32_t iwind = 5;
  int32_t idrag = 4;               // 1=Wu, 2=Zijlema/FIT, 3=Swell, 4=Hwang, 5=Fan, 6=ECMWF
  real pi = real(3.14159265358979323846f);
  real grav = real(9.81f);
  real ddir = real(0.0f);
  real frintf = real(0.0f);
  real cdcap = real(99999.0f);     // SWAN 41.51 swanmain.ftn:1270
  real uscap = real(99999.0f);     // SWAN 41.51 swanmain.ftn:1271
  real cdfac = real(1.0f);         // SWAN 41.51 swanmain.ftn:1647 (Hwang wind-bias factor)
  real pwind12 = real(1.0f);       // UMIN for IWIND=1,2
  real pwind13 = real(0.13f);      // CFPM for IWIND=1,2
  int32_t mutant = kDragMutNone;
};

struct DragExtOut {
  real wind10 = real(0.0f);
  real ufric = real(1.0e-15f);
  real cdrag = real(0.0f);
  real fpm = real(1.0e-15f);
  real dspr_deg = real(0.0f);
  int32_t ecmwf_iters = 0;
};

namespace detail {

SWG_FN real dext_abs(real x) {
  return math::detail::u32_to_f32(math::detail::f32_to_u32(x) & 0x7fffffffu);
}
SWG_FN real dext_max(real a, real b) { return a > b ? a : b; }
SWG_FN real dext_min(real a, real b) { return a < b ? a : b; }

// SWAN 41.51 swancom3.ftn:883-907: directional spreading DSPR [degrees] for IDRAG = 3.
template <class Ac2At>
SWG_FN real drag_swell_dspr_deg(int32_t mdc, int32_t msc, Ac2At ac2_at, const real* spcsig,
                                const real* spcdir_cos, const real* spcdir_sin, real pi) {
  using namespace math::detail;
  real eex = real(0.0f), eey = real(0.0f), etots = real(0.0f);
  for (int32_t id = 0; id < mdc; ++id) {
    real ead = real(0.0f);
    for (int32_t is = 0; is < msc; ++is) {
      const real s1 = spcsig[is];
      ead = add_f(ead, mul_f(mul_f(s1, s1), ac2_at(id, is)));
    }
    etots = add_f(etots, ead);
    eex = add_f(eex, mul_f(ead, spcdir_cos[id]));
    eey = add_f(eey, mul_f(ead, spcdir_sin[id]));
  }
  real dspr = real(0.0f);
  if (etots > real(0.0f)) {
    const real cosdir = div_f(eex, etots);
    const real sindir = div_f(eey, etots);
    const real fac = dext_min(real(1.0f), sqrt_f(add_f(mul_f(cosdir, cosdir), mul_f(sindir, sindir))));
    dspr = sqrt_f(sub_f(real(2.0f), mul_f(real(2.0f), fac)));
  }
  return div_f(mul_f(dspr, real(180.0f)), pi);
}

// SWAN 41.51 swancom3.ftn:942-988 & 1035-1081: IDRAG = 3 cross-swell drag coefficient.
template <class Profile, bool kMutants>
SWG_FN real drag_swell_cd(real wind10, real dspr_deg, real cdcap, int32_t mutant, uint32_t* ev) {
  using namespace math::detail;
  (void)mutant;
  const real uref1 = real(27.5f), uref2 = real(54.0f);
  real na = real(1.05f);
  if constexpr (kMutants) {
    if (mutant == kDragMutSwellNa) na = real(1.15f);
  }
  const real nb = real(1.25f), nc = real(1.4f);
  const real ca = real(0.7f), cb = real(1.1f), cc = real(6.0f);
  const real nsl1 = real(30.0f), nsh1 = real(80.0f), cs = real(50.0f);
  const real nd = real(2.3f), ne = real(10.0f), cd = real(8.2f), ce = real(2.5f);
  const real nsl2 = real(45.0f), nsh2 = real(55.0f);

  const real utl1 = div_f(wind10, uref1);
  const real utl2 = div_f(wind10, uref2);
  real a, b, c, d, e;
  if (dspr_deg != cs) {
    a = na; b = nb; c = nc; d = nd; e = ne;
    if (dspr_deg > nsl1 && dspr_deg < cs) {
      const real f1 = div_f(sub_f(dspr_deg, nsl1), sub_f(cs, nsl1));
      a = add_f(a, mul_f(f1, sub_f(ca, na)));
      b = add_f(b, mul_f(f1, sub_f(cb, nb)));
      c = add_f(c, mul_f(f1, sub_f(cc, nc)));
      if (dspr_deg > nsl2) {
        const real f2 = div_f(sub_f(dspr_deg, nsl2), sub_f(cs, nsl2));
        d = add_f(d, mul_f(f2, sub_f(cd, nd)));
        e = add_f(e, mul_f(f2, sub_f(ce, ne)));
      }
    } else if (dspr_deg > cs && dspr_deg < nsh1) {
      const real f1 = div_f(sub_f(dspr_deg, nsh1), sub_f(cs, nsh1));
      a = add_f(a, mul_f(f1, sub_f(ca, na)));
      b = add_f(b, mul_f(f1, sub_f(cb, nb)));
      c = add_f(c, mul_f(f1, sub_f(cc, nc)));
      if (dspr_deg < nsh2) {
        const real f2 = div_f(sub_f(dspr_deg, nsh2), sub_f(cs, nsh2));
        d = add_f(d, mul_f(f2, sub_f(cd, nd)));
        e = add_f(e, mul_f(f2, sub_f(ce, ne)));
      }
    }
  } else {
    a = ca; b = cb; c = cc; d = cd; e = ce;
    if (ev) *ev |= kDragEvSwellCross;
  }
  const real term1 = add_f(a, mul_f(b, Profile::powf(utl1, c)));
  const real term2 = mul_f(d, sub_f(real(1.0f), Profile::powf(utl2, e)));
  real cdr = dext_min(term1, term2);
  cdr = dext_max(real(0.7f), cdr);
  cdr = mul_f(cdr, real(0.001f));
  return dext_min(cdcap, cdr);
}

}  // namespace detail

// =========================================================================================================
// IDRAG = 5 — SURF_ROUGH_FAN (Fan et al. 2012, SWAN 41.51 SdsBabanin.ftn90:2274-2416)
// =========================================================================================================
template <class Profile = math::Strict, bool kMutants = false>
SWG_FN uint32_t drag_surf_rough_fan(real fpi, real u, int32_t mutant, real* ust_out, real* cd_out) {
  using namespace math::detail;
  (void)mutant;
  uint32_t ev = kDragEvFanRan;
  // Verbatim SWAN 41.51 constants (SdsBabanin.ftn90:2305-2307): note G=9.8 and PII=3.141517!
  const real g = real(9.8f);
  const real capa = real(0.4f);
  const real pii = real(3.141517f);

  real z0ftn, cdftn;
  if (u <= real(0.0f)) {                                                                         // :2322-2331
    *ust_out = real(0.000001f);
    *cd_out = real(0.000001f);
    return ev | kDragEvFanCalm;
  } else if (u <= real(12.5f)) {
    const real t = add_f(mul_f(mul_f(real(0.001f), u), u), mul_f(real(0.028f), u));
    z0ftn = mul_f(div_f(real(0.0185f), g), mul_f(t, t));
    const real ln = Profile::logf(div_f(real(10.0f), z0ftn));
    cdftn = mul_f(mul_f(real(0.4f), real(0.4f)), Profile::powi(ln, -2));
  } else {
    z0ftn = mul_f(sub_f(mul_f(real(0.085f), u), real(0.58f)), real(0.001f));
    const real ln = Profile::logf(div_f(real(10.0f), z0ftn));
    cdftn = mul_f(mul_f(real(0.4f), real(0.4f)), Profile::powi(ln, -2));
  }

  const real w_pk = mul_f(mul_f(real(2.0f), pii), fpi);
  const real cpeak = sqrt_f(div_f(mul_f(g, g), mul_f(w_pk, w_pk)));                              // :2337
  real x = mul_f(sqrt_f(cdftn), u);                                                              // :2349
  real zch_coef = real(0.023f);
  if constexpr (kMutants) {
    if (mutant == kDragMutFanZch) zch_coef = real(0.028f);
  }
  const real slope = mul_f(real(0.15f), div_f(u, real(12.5f)));                                  // :2360
  const real xx1_pow = Profile::powf(real(100.0f), slope);
  real zch = real(0.0f);
  for (int32_t i = 0; i < 5; ++i) {                                                              // :2353-2375
    const real wage = div_f(cpeak, x);
    zch = mul_f(div_f(zch_coef, xx1_pow), Profile::powf(wage, slope));                           // :2361
    const real lval = Profile::logf(div_f(mul_f(real(10.0f), g), mul_f(mul_f(x, x), zch)));
    const real fx = sub_f(mul_f(div_f(x, capa), lval), u);                                       // :2366
    if (detail::dext_abs(fx) >= real(0.001f)) {                                                  // :2368-2370
      const real denom = mul_f(div_f(real(1.0f), capa), sub_f(lval, real(2.0f)));
      x = sub_f(x, div_f(fx, denom));
    }
  }
  const real ust = x;
  real z0 = div_f(mul_f(mul_f(ust, ust), zch), g);                                               // :2379
  if (z0 < real(0.00001f)) z0 = real(0.00001f);                                                  // :2380
  const real cd = Profile::powi(mul_f(div_f(real(1.0f), capa), Profile::logf(div_f(real(10.0f), z0))), -2);
  *ust_out = ust;
  *cd_out = cd;
  return ev;
}

// =========================================================================================================
// IDRAG = 6 — SURF_ROUGH_ECMWF (SWAN 41.51 SdsBabanin.ftn90:2419-2490, swancom1.ftn:3414)
// In pristine SWAN 41.51, swancom1.ftn:3414 ALWAYS initializes UFRIC = 1.E-15 before WINDP1, so
// SURF_ROUGH_ECMWF ALWAYS takes the UST <= 1E-10 branch (lines :2486-2490). If any caller ever supplies
// ust_io > 1e-10, this routine fails closed (kDragEvEcmwfUnreachable) with zero unsourced repairs.
// =========================================================================================================
template <class Profile = math::Strict, bool kMutants = false>
SWG_FN uint32_t drag_surf_rough_ecmwf(real u, real& ust_io, real* cd_out, int32_t mutant,
                                      int32_t* iters_out = nullptr) {
  using namespace math::detail;
  (void)mutant;
  if (iters_out) *iters_out = 0;
  if (!(ust_io <= real(1.0e-10f))) {
    return kDragEvEcmwfUnreachable;
  }
  const real g = real(9.81f);                                                                    // :2466
  real c_lo = real(0.0185f);
  real c_hi = real(0.085f);
  if constexpr (kMutants) {
    if (mutant == kDragMutEcmwfZ0) {
      c_lo = real(0.0205f);
      c_hi = real(0.095f);
    }
  }
  real z0ftn, cdftn;
  if (u <= real(0.0f)) {                                                                         // :2474-2483
    z0ftn = real(0.000001f);
    cdftn = real(0.000001f);
  } else if (u <= real(12.5f)) {
    const real t = add_f(mul_f(mul_f(real(0.001f), u), u), mul_f(real(0.028f), u));
    z0ftn = mul_f(div_f(c_lo, g), mul_f(t, t));
    const real ln = Profile::logf(div_f(real(10.0f), z0ftn));
    cdftn = mul_f(mul_f(real(0.4f), real(0.4f)), Profile::powi(ln, -2));
  } else {
    z0ftn = mul_f(sub_f(mul_f(c_hi, u), real(0.58f)), real(0.001f));
    const real ln = Profile::logf(div_f(real(10.0f), z0ftn));
    cdftn = mul_f(mul_f(real(0.4f), real(0.4f)), Profile::powi(ln, -2));
  }
  (void)z0ftn;
  ust_io = mul_f(sqrt_f(cdftn), u);                                                              // :2487-2490
  if (cd_out) *cd_out = cdftn;
  return kDragEvEcmwfInit;
}

// =========================================================================================================
// Unified WINDP1 drag evaluation across IDRAG = 1..6 (SWAN 41.51 swancom3.ftn:883-1116)
// =========================================================================================================
template <class Profile = math::Strict, bool kMutants = false, class Ac2At>
SWG_FN uint32_t windp1_drag_ext(const DragExtConst& c, int32_t mdc, int32_t msc, Ac2At ac2_at,
                                const real* spcsig, const real* spcdir_cos, const real* spcdir_sin,
                                const real* kwave1, const real* genc0_1, const real* rdfsin,
                                real wind10_in, real fpi_in, real ust_prev, DragExtOut* out) {
  using namespace math::detail;
  uint32_t ev = 0u;
  DragExtOut r{};
  real wind10 = wind10_in;
  real cdrag = real(0.0f);
  real ufric = ust_prev;
  real fpm = real(1.0e-15f);

  if (c.idrag == 3) {
    r.dspr_deg = detail::drag_swell_dspr_deg(mdc, msc, ac2_at, spcsig, spcdir_cos, spcdir_sin, c.pi);
  }

  if (c.iwind == 1 || c.iwind == 2) {                                                            // :911-998
    if (wind10 < c.pwind12) wind10 = c.pwind12;
    fpm = div_f(mul_f(mul_f(mul_f(real(2.0f), c.pi), c.pwind13), c.grav), wind10);
    if (c.idrag == 1) {
      ev |= kDragEvWuRan;
      cdrag = (wind10 > real(7.5f))
                  ? detail::dext_min(c.cdcap, mul_f(add_f(real(0.8f), mul_f(real(0.065f), wind10)), real(0.001f)))
                  : real(0.0012875f);
    } else if (c.idrag == 2) {
      ev |= kDragEvZijlemaRan;
      real rr = real(-1.49f);
      if constexpr (kMutants) {
        if (c.mutant == kDragMutZijlemaRr) rr = real(-1.39f);
      }
      const real utl = div_f(wind10, real(31.5f));
      cdrag = detail::dext_min(
          c.cdcap,
          mul_f(add_f(add_f(real(0.55f), mul_f(real(2.97f), utl)), mul_f(mul_f(rr, utl), utl)), real(0.001f)));
    } else if (c.idrag == 3) {
      ev |= kDragEvSwellRan;
      cdrag = detail::drag_swell_cd<Profile, kMutants>(wind10, r.dspr_deg, c.cdcap, c.mutant, &ev);
    } else {
      ev |= kDragEvUnsupported;
    }
    ufric = mul_f(sqrt_f(cdrag), wind10);
    const real num = mul_f(add_f(real(0.8f), mul_f(real(0.065f), wind10)), real(0.001f));
    const real den = mul_f(add_f(real(0.8f), mul_f(real(0.065f), real(15.0f))), real(0.001f));
    wind10 = mul_f(wind10, sqrt_f(div_f(num, den)));                                             // :996-997
  } else if (c.iwind >= 3) {                                                                     // :999-1116
    if (c.idrag == 1) {
      ev |= kDragEvWuRan;
      cdrag = (wind10 > real(7.5f))
                  ? detail::dext_min(c.cdcap, mul_f(add_f(real(0.8f), mul_f(real(0.065f), wind10)), real(0.001f)))
                  : real(0.0012875f);
      ufric = mul_f(sqrt_f(cdrag), wind10);
    } else if (c.idrag == 2) {
      ev |= kDragEvZijlemaRan;
      real rr = real(-1.49f);
      if constexpr (kMutants) {
        if (c.mutant == kDragMutZijlemaRr) rr = real(-1.39f);
      }
      const real utl = div_f(wind10, real(31.5f));
      cdrag = detail::dext_min(
          c.cdcap,
          mul_f(add_f(add_f(real(0.55f), mul_f(real(2.97f), utl)), mul_f(mul_f(rr, utl), utl)), real(0.001f)));
      if (wind10 > real(50.7f)) {
        ufric = real(1.9441f);
        ev |= kDragEvZijlemaCap50;
      } else {
        ufric = mul_f(sqrt_f(cdrag), wind10);
      }
    } else if (c.idrag == 3) {
      ev |= kDragEvSwellRan;
      cdrag = detail::drag_swell_cd<Profile, kMutants>(wind10, r.dspr_deg, c.cdcap, c.mutant, &ev);
      ufric = mul_f(sqrt_f(cdrag), wind10);
    } else if (c.idrag == 4) {                                                                   // :1082-1098 Hwang
      ev |= kDragEvHwangRan;
      real c0 = real(8.058f);
      if constexpr (kMutants) {
        if (c.mutant == kDragMutHwangCdfac) c0 = real(8.558f);
      }
      const real w2 = mul_f(wind10, wind10);
      cdrag = mul_f(add_f(add_f(mul_f(real(-0.016f), w2), mul_f(real(0.967f), wind10)), c0), real(0.0001f));
      ufric = mul_f(sqrt_f(cdrag), wind10);
      if (wind10 > real(50.33f)) {
        ufric = real(2.02558f);
        ev |= kDragEvHwangCap50;
      }
      ufric = mul_f(detail::dext_min(c.uscap, ufric), sqrt_f(c.cdfac));
    } else if (c.idrag == 5) {                                                                   // :1099-1102 Fan
      ev |= drag_surf_rough_fan<Profile, kMutants>(fpi_in, wind10, c.mutant, &ufric, &cdrag);
      fpm = div_f(c.grav, mul_f(real(28.0f), ufric));
    } else if (c.idrag == 6) {                                                                   // :1103-1106 ECMWF
      (void)kwave1; (void)genc0_1; (void)rdfsin;
      ev |= drag_surf_rough_ecmwf<Profile, kMutants>(wind10, ufric, &cdrag, c.mutant, &r.ecmwf_iters);
    } else {
      ev |= kDragEvUnsupported;
    }

    if (c.idrag >= 1 && c.idrag < 5) {                                                           // :1111-1114
      ufric = detail::dext_max(real(1.0e-15f), ufric);
      fpm = div_f(c.grav, mul_f(real(28.0f), ufric));
    }
  }

  r.wind10 = wind10;
  r.ufric = ufric;
  r.cdrag = cdrag;
  r.fpm = fpm;
  if (out) *out = r;
  return ev;
}

}  // namespace phys
}  // namespace swg
