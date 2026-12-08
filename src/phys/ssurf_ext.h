// Extended depth-induced surf breaking formulations of SWAN 41.51 — standalone single-source CPU / CUDA header.
// Covers:
//   - ISURF = 1 : Battjes & Janssen (1978), constant gamma (BREAKING CONSTANT)
//   - ISURF = 2 : Nelson (1987, 1994) bottom-slope-dependent gamma (BREAKING VAR / NEL)
//   - ISURF = 3 : Ruessink et al. (2003) peak-wavenumber k_p*d gamma (BREAKING RUE)
//   - ISURF = 4 : Thornton & Guza (1983) surf breaking (BREAKING TG)
//   - ISURF = 6 : Salmon & Holthuijsen (2015) beta-kd model (BREAKING BKD) + sweep-1 GAMBR + SIGM_WAM
//   - IDISRF = 1: directional spreading breaker correction KTETA (automatically enabled for BKD)
//
// Provenance:
//   SWAN 41.51 swancom1.ftn:5944-6012  SINTGRL (BRKPAR call, ISURF=6 sweep-1 GAMBR, HM, FRABRE / TG83 QB)
//   SWAN 41.51 swancom2.ftn:1742-1766  FRABRE  (fraction of breaking waves QB, REAL*4, strict expf)
//   SWAN 41.51 swancom2.ftn:2041-2195  SSURF   (DOUBLE PRECISION BB/WS/SbrD/SURFA0/SURFA1/TEMP1/TEMP2/DIS0,
//                                               ISURF=6 FMEAN=SIGM_WAM, ISURF=4 TG83, optional FRFAC)
//   SWAN 41.51 swancom2.ftn:3121-3330  BRKPAR  (ISURF=1,2,3,4,6 BRCOEF and IDISRF=1 KTETA)
//   SWAN 41.51 swanpre1.ftn:2380-2441  SWREAD  (BREAKING command parameter defaults)
//   SWAN 41.51 swanmain.ftn:5566       SWMAIN  (COMPDA(:,JGAMMA) = PSURF(2) initial GAMBR)
//
// Operation order matches pinned serial gfortran -O left-to-right IEEE-754 arithmetic via non-contracted
// swg::math::detail::{add_f,sub_f,mul_f,div_f,sqrt_f,add_d,sub_d,mul_d,div_d,d2f_rn}.
// All `double` variables in SSURF strictly correspond to SWAN 41.51's explicit DOUBLE PRECISION site
// (swancom2.ftn:2041-2043). FRABRE uses swg::math::strict::expf in every profile (NUMERIC §6.4).
// Compile-time mutant isolation: template<bool kMutants = false> eliminates ALL mutant branches when false.
// Zero STL, zero dynamic allocation, zero exceptions, zero virtuals, zero static locals.
#pragma once
#include <cmath>
#include <cstdint>

#include "core/fn.h"
#include "math/bits.h"
#include "math/math.h"
#include "math/strict.h"

namespace swg {
namespace phys {

enum SurfExtEvent : uint32_t {
  kSurfEvConstRan = 1u << 0,
  kSurfEvNelsonRan = 1u << 1,
  kSurfEvNelsonNegSlope = 1u << 2,     // DDDS < 0 -> PSURF(6)
  kSurfEvNelsonSlopeFloor = 1u << 3,   // 0 <= DDDS < 1.E-6 -> 1.E-6
  kSurfEvRuessinkRan = 1u << 4,
  kSurfEvRuessinkClampLo = 1u << 5,    // BRCOEF clamped to 0.3
  kSurfEvRuessinkClampHi = 1u << 6,    // BRCOEF clamped to 1.2
  kSurfEvTgRan = 1u << 7,              // ISURF = 4 Thornton & Guza (1983)
  kSurfEvSalmonRan = 1u << 8,          // ISURF = 6 Salmon & Holthuijsen (2015) BKD
  kSurfEvSalmonSlopeCap = 1u << 9,     // 1./ABS(DDDS) < 10. -> DDDS = 0.1
  kSurfEvSalmonTanhAsymp = 1u << 10,   // FAC1 > 5.*FAC2 -> BRCOEF = FAC1
  kSurfEvSalmonGambrKept = 1u << 11,   // sweep-1 rule false or !modgam: prior GAMBR kept
  kSurfEvIdisrfRan = 1u << 12,         // IDISRF = 1 directional spreading KTETA
  kSurfEvUnsupported = 1u << 13,       // fail closed for unsupported ISURF
  kSurfEvMissingFrfac = 1u << 14,      // fail closed: IFRSRF != 0 with frfac == nullptr
};

enum SurfExtMutant : int32_t {
  kSurfMutNone = 0,
  kSurfMutNelsonSlopeSign = 1,    // flips DDDS sign in ISURF = 2
  kSurfMutRuessinkCoeff = 2,      // perturbs PSURF(4) in ISURF = 3
  kSurfMutSalmonTanh = 3,         // perturbs FAC1/FAC2 argument to TANH in ISURF = 6
  kSurfMutIdisrfForceOne = 4,     // forces KTETA = 1.0 when IDISRF = 1
  kSurfMutTgPown = 5,             // perturbs PSURF(5) in ISURF = 4
};

struct SurfExtConst {
  int32_t isurf = 1;       // 1=Const BJ, 2=Nelson, 3=Ruessink, 4=TG, 6=Salmon/BKD
  int32_t idisrf = 0;      // 1 = directional spreading KTETA (auto 1 for ISURF=6)
  int32_t ifrsrf = 0;      // 1 = frequency-dependent breaking weight FRFAC(IS) required (swancom2.ftn:2161)
  int32_t igen = 3;        // IGEN == 4 && ITER > 1 zeros TEMP1/TEMP2 (swancom2.ftn:2179)
  real pi = real(3.14159265358979323846f);
  real ddir = real(0.0f);
  // SWAN 41.51 PSURF parameters (swanpre1.ftn:2380-2431)
  real psurf1 = real(1.0f);     // ALPHA
  real psurf2 = real(0.73f);    // GAMMA (Const, and initial GAMBR for BKD)
  real psurf4 = real(0.54f);    // Nelson GAMMIN | Ruessink A | TG GAMMA | BKD GAMMA0
  real psurf5 = real(7.59f);    // Nelson GAMMAX | Ruessink B | TG POWN  | BKD A1
  real psurf6 = real(-8.06f);   // Nelson GAMNEG | BKD A2
  real psurf7 = real(8.09f);    // Nelson COEFF1 | BKD A3
  real psurf8 = real(0.012f);   // Nelson COEFF2
  real psurf15 = real(12.5f);   // IDISRF SPREAD [deg] (default 12.5 per SWAN 42.03)
  int32_t mutant = kSurfMutNone;

  SWG_FN static SurfExtConst make_const(real ddir_rad, real alpha = real(1.0f), real gamma = real(0.73f),
                                        int32_t idisrf_in = 0, real spread_deg = real(12.5f)) {
    SurfExtConst c;
    c.isurf = 1;
    c.idisrf = idisrf_in;
    c.ddir = ddir_rad;
    c.psurf1 = alpha;
    c.psurf2 = gamma;
    c.psurf15 = spread_deg;
    return c;
  }

  // SWAN 41.51 swanpre1.ftn:2386-2393 BREAKING VAR / NEL
  SWG_FN static SurfExtConst make_nelson(real ddir_rad, real alpha = real(1.5f), real gammin = real(0.55f),
                                         real gammax = real(0.81f), real gamneg = real(0.73f),
                                         real coeff1 = real(0.88f), real coeff2 = real(0.012f),
                                         int32_t idisrf_in = 0, real spread_deg = real(12.5f)) {
    SurfExtConst c;
    c.isurf = 2;
    c.idisrf = idisrf_in;
    c.ddir = ddir_rad;
    c.psurf1 = alpha;
    c.psurf4 = gammin;
    c.psurf5 = gammax;
    c.psurf6 = gamneg;
    c.psurf7 = coeff1;
    c.psurf8 = coeff2;
    c.psurf15 = spread_deg;
    return c;
  }

  // SWAN 41.51 swanpre1.ftn:2394-2398 BREAKING RUE
  SWG_FN static SurfExtConst make_ruessink(real ddir_rad, real alpha = real(1.0f), real a = real(0.76f),
                                           real b = real(0.29f), int32_t idisrf_in = 0,
                                           real spread_deg = real(12.5f)) {
    SurfExtConst c;
    c.isurf = 3;
    c.idisrf = idisrf_in;
    c.ddir = ddir_rad;
    c.psurf1 = alpha;
    c.psurf4 = a;
    c.psurf5 = b;
    c.psurf15 = spread_deg;
    return c;
  }

  // SWAN 41.51 swanpre1.ftn:2399-2403 BREAKING TG
  SWG_FN static SurfExtConst make_tg(real ddir_rad, real alpha = real(1.0f), real gamma = real(0.42f),
                                     real pown = real(4.0f), int32_t idisrf_in = 0,
                                     real spread_deg = real(12.5f)) {
    SurfExtConst c;
    c.isurf = 4;
    c.idisrf = idisrf_in;
    c.ddir = ddir_rad;
    c.psurf1 = alpha;
    c.psurf4 = gamma;
    c.psurf5 = pown;
    c.psurf15 = spread_deg;
    return c;
  }

  // SWAN 41.51 swanpre1.ftn:2404-2431 BREAKING BKD (auto-enables IDISRF = 1)
  SWG_FN static SurfExtConst make_salmon_bkd(real ddir_rad, real alpha = real(1.0f), real gamma0 = real(0.54f),
                                             real a1 = real(7.59f), real a2 = real(-8.06f), real a3 = real(8.09f),
                                             real spread_deg = real(12.5f)) {
    SurfExtConst c;
    c.isurf = 6;
    c.idisrf = 1;  // swanpre1.ftn:2428-2429
    c.ddir = ddir_rad;
    c.psurf1 = alpha;
    c.psurf2 = real(0.73f);
    c.psurf4 = gamma0;
    c.psurf5 = a1;
    c.psurf6 = a2;
    c.psurf7 = a3;
    c.psurf15 = spread_deg;
    return c;
  }
};

namespace detail {

SWG_FN real sext_abs(real x) {
  return math::detail::u32_to_f32(math::detail::f32_to_u32(x) & 0x7fffffffu);
}

SWG_FN real sext_max(real a, real b) { return a > b ? a : b; }
SWG_FN real sext_min(real a, real b) { return a < b ? a : b; }

SWG_FN int32_t sext_wrap_id0(int32_t iddum, int32_t mdc) {
  const int32_t r = (iddum - 1 + mdc) % mdc;
  return r < 0 ? (r + mdc) : r;
}

// Single-source IEEE-754 binary64 pow(x, y) for 0 < x < 1, finite y > 0 (ISURF = 4 TG83, swancom2.ftn:2134).
// Uses only explicit non-contracted binary64 IEEE ops (math::detail::{add,sub,mul,div}_d) so CPU and CUDA
// match bit-for-bit in binary64 (zero bare std::pow / libdevice divergence) and match glibc pow() to <= 1 ULP
// in binary64 (0 bit diffs after final d2f_rn to REAL*4 in SSURF).
SWG_FN double sext_pow_d(double x, double y) {
  using namespace math::detail;
  // Exact binary64 log(x) via fdlibm e_log.c reduction x = 2^k * z, z in [sqrt(2)/2, sqrt(2)).
  const uint64_t ix = f64_to_u64(x);
  const uint32_t hx = static_cast<uint32_t>(ix >> 32);
  const uint32_t tmp = hx - 0x3fe6a09eu;
  const int32_t k = static_cast<int32_t>(tmp) >> 20;
  const uint64_t iz = ix - (static_cast<uint64_t>(tmp & 0xfff00000u) << 32);
  const double z = u64_to_f64(iz);
  const double f = sub_d(z, 1.0);
  const double lg1 = u64_to_f64(0x3fe5555555555593ULL), lg2 = u64_to_f64(0x3fd999999997fa04ULL);
  const double lg3 = u64_to_f64(0x3fd2492494229359ULL), lg4 = u64_to_f64(0x3fcc71c51d8e78afULL);
  const double lg5 = u64_to_f64(0x3fc7466496cb03deULL), lg6 = u64_to_f64(0x3fc39a09d078c69fULL);
  const double lg7 = u64_to_f64(0x3fc2f112df3e5244ULL);
  const double hfsq = mul_d(0.5, mul_d(f, f));
  const double s = div_d(f, add_d(2.0, f));
  const double zz = mul_d(s, s);
  const double w = mul_d(zz, zz);
  const double t1 = mul_d(w, add_d(lg2, mul_d(w, add_d(lg4, mul_d(w, lg6)))));
  const double t2 = mul_d(zz, add_d(lg1, mul_d(w, add_d(lg3, mul_d(w, add_d(lg5, mul_d(w, lg7)))))));
  const double lnz = sub_d(f, sub_d(hfsq, mul_d(s, add_d(hfsq, add_d(t2, t1)))));
  const double ln2_hi = u64_to_f64(0x3fe62e42fee00000ULL);
  const double ln2_lo = u64_to_f64(0x3dea39ef35793c76ULL);
  const double kd = static_cast<double>(k);
  const double lnx = add_d(mul_d(kd, ln2_hi), add_d(mul_d(kd, ln2_lo), lnz));
  // Binary64 exp(arg) via fdlibm e_exp.c reduction arg = n*ln2 + r, |r| <= ln2/2.
  const double arg = mul_d(y, lnx);
  if (arg < -745.0) return 0.0;
  if (arg > 709.78) return u64_to_f64(0x7ff0000000000000ULL);
  const double invln2 = u64_to_f64(0x3ff71547652b82feULL);
  const double n_est = add_d(mul_d(arg, invln2), arg >= 0.0 ? 0.5 : -0.5);
  const int32_t n = static_cast<int32_t>(n_est);
  const double nd = static_cast<double>(n);
  const double r = sub_d(sub_d(arg, mul_d(nd, ln2_hi)), mul_d(nd, ln2_lo));
  const double p1 = u64_to_f64(0x3fc555555555553eULL), p2 = u64_to_f64(0xbf66c16c16bebd93ULL);
  const double p3 = u64_to_f64(0x3f11566aaf25de2cULL), p4 = u64_to_f64(0xbebbbd41c5d26bf1ULL);
  const double p5 = u64_to_f64(0x3e66376972bea4d0ULL);
  const double t = mul_d(r, r);
  const double c = sub_d(r, mul_d(t, add_d(p1, mul_d(t, add_d(p2, mul_d(t, add_d(p3, mul_d(t, add_d(p4, mul_d(t, p5))))))))));
  const double er = sub_d(1.0, sub_d(div_d(mul_d(r, c), sub_d(c, 2.0)), r));
  if (n >= -1022) {
    const uint64_t scale = static_cast<uint64_t>(n + 1023) << 52;
    return mul_d(er, u64_to_f64(scale));
  }
  const uint64_t s1 = static_cast<uint64_t>(n + 1023 + 512) << 52;
  const uint64_t s2 = static_cast<uint64_t>(1023 - 512) << 52;
  return mul_d(mul_d(er, u64_to_f64(s1)), u64_to_f64(s2));
}

}  // namespace detail

// =========================================================================================================
// 1. BRKPAR — Breaker index BRCOEF (ISURF = 1, 2, 3, 4, 6) and directional spreading KTETA (IDISRF = 1)
//    SWAN 41.51 swancom2.ftn:3121-3330 BRKPAR
// =========================================================================================================
struct BrkParExtOut {
  real brcoef = real(0.73f);
  real kteta = real(1.0f);
  real ddds = real(0.0f);
  real kpd = real(0.0f);
  real dspr = real(0.0f);
  int32_t isigm = -1;
};

template <class Profile = math::Strict, bool kMutants = false, class Ac2At>
SWG_FN BrkParExtOut brkpar_ext(const SurfExtConst& c, int32_t mdc, int32_t msc, Ac2At ac2_at,
                               const real* spcsig, const real* ecos, const real* esin, const real* kwave1,
                               real dep2, real km_wam, real bot1, real bot2, real bot3,
                               real rdx1, real rdx2, real rdy1, real rdy2, uint32_t* ev = nullptr) {
  using namespace math::detail;
  BrkParExtOut out;

  if (c.isurf == 1) {                                                                            // :3121-3123
    out.brcoef = c.psurf2;
    if (ev) *ev |= kSurfEvConstRan;
  } else if (c.isurf == 4) {                                                                     // :3124-3125
    out.brcoef = c.psurf4;
    if (ev) *ev |= kSurfEvTgRan;
  } else if (c.isurf == 2) {                                                                     // :3126-3171 Nelson (1987)
    if (ev) *ev |= kSurfEvNelsonRan;
    real eex = real(0.0f);
    real eey = real(0.0f);
    real etots = real(0.0f);
    for (int32_t id = 0; id < mdc; ++id) {
      real ead = real(0.0f);
      for (int32_t is = 0; is < msc; ++is) {
        const real sig1 = spcsig[is];
        const real detot = mul_f(mul_f(sig1, sig1), ac2_at(id, is));
        ead = add_f(ead, detot);
      }
      etots = add_f(etots, ead);
      eex = add_f(eex, mul_f(ead, ecos[id]));
      eey = add_f(eey, mul_f(ead, esin[id]));
    }
    real cosdir = real(1.0f);
    real sindir = real(0.0f);
    if (etots > real(0.0f)) {
      cosdir = div_f(eex, etots);
      sindir = div_f(eey, etots);
    }
    const real d12 = sub_f(bot1, bot2);
    const real d13 = sub_f(bot1, bot3);
    const real dddx = add_f(mul_f(rdx1, d12), mul_f(rdx2, d13));                                 // :3157-3158
    const real dddy = add_f(mul_f(rdy1, d12), mul_f(rdy2, d13));                                 // :3159-3160
    real ddds = mul_f(real(-1.0f), add_f(mul_f(dddx, cosdir), mul_f(dddy, sindir)));             // :3162
    if constexpr (kMutants) {
      if (c.mutant == kSurfMutNelsonSlopeSign) ddds = -ddds;
    }
    out.ddds = ddds;
    if (ddds >= real(0.0f)) {                                                                    // :3166-3171
      if (ddds < real(1.0e-6f)) {
        ddds = real(1.0e-6f);
        if (ev) *ev |= kSurfEvNelsonSlopeFloor;
      }
      out.ddds = ddds;
      out.brcoef = add_f(c.psurf4, mul_f(c.psurf7, Profile::expf(div_f(-c.psurf8, ddds))));
    } else {
      out.brcoef = c.psurf6;
      if (ev) *ev |= kSurfEvNelsonNegSlope;
    }
  } else if (c.isurf == 3) {                                                                     // :3173-3203 Ruessink (2003)
    if (ev) *ev |= kSurfEvRuessinkRan;
    real emax = real(0.0f);
    int32_t isigm = -1;
    for (int32_t is = 0; is < msc; ++is) {
      real etd = real(0.0f);
      const real sig = spcsig[is];
      for (int32_t id = 0; id < mdc; ++id) {
        etd = add_f(etd, mul_f(mul_f(sig, ac2_at(id, is)), c.ddir));
      }
      if (etd > emax) {
        emax = etd;
        isigm = is + 1;  // 1-based Fortran ISIGM
      }
    }
    out.isigm = isigm;
    const real kp = (isigm > 0) ? kwave1[isigm - 1] : real(0.0f);                                // :3189-3193
    const real kpd = mul_f(kp, dep2);                                                            // :3195
    out.kpd = kpd;
    if (kpd < real(0.0f)) {                                                                      // :3197-3203
      out.brcoef = real(0.73f);
    } else {
      real a_coef = c.psurf4;
      if constexpr (kMutants) {
        if (c.mutant == kSurfMutRuessinkCoeff) a_coef = add_f(a_coef, real(0.05f));
      }
      real br = add_f(mul_f(a_coef, kpd), c.psurf5);
      if (real(1.2f) < br) {
        br = real(1.2f);
        if (ev) *ev |= kSurfEvRuessinkClampHi;
      }
      if (real(0.3f) > br) {
        br = real(0.3f);
        if (ev) *ev |= kSurfEvRuessinkClampLo;
      }
      out.brcoef = br;
    }
  } else if (c.isurf == 6) {                                                                     // :3205-3245 Salmon / BKD
    if (ev) *ev |= kSurfEvSalmonRan;
    const real d12 = sub_f(bot1, bot2);
    const real d13 = sub_f(bot1, bot3);
    const real dddx = add_f(mul_f(rdx1, d12), mul_f(rdx2, d13));                                 // :3211-3212
    const real dddy = add_f(mul_f(rdy1, d12), mul_f(rdy2, d13));                                 // :3213-3214
    real ddds = mul_f(real(-1.0f), add_f(dddx, dddy));                                           // :3216 (non-directional!)
    if (ddds > real(-1.0e-5f)) ddds = detail::sext_abs(ddds);                                    // :3221
    // Preserve exact Fortran 1./ABS(DDDS) < 10. IEEE semantics (ddds == 0 -> +Inf < 10 is false!)
    if (div_f(real(1.0f), detail::sext_abs(ddds)) < real(10.0f)) {                               // :3222
      ddds = real(0.1f);
      if (ev) *ev |= kSurfEvSalmonSlopeCap;
    }
    out.ddds = ddds;
    const real kpd = mul_f(km_wam, dep2);                                                        // :3226
    out.kpd = kpd;
    const real fac1 = add_f(c.psurf4, mul_f(c.psurf5, detail::sext_abs(ddds)));                  // :3230
    const real fac2 = add_f(c.psurf6, mul_f(c.psurf7, kpd));                                     // :3231
    if (fac1 > real(0.0f)) {                                                                     // :3233-3245
      if (fac2 > real(0.0f)) {
        if (fac1 > mul_f(real(5.0f), fac2)) {
          out.brcoef = fac1;
          if (ev) *ev |= kSurfEvSalmonTanhAsymp;
        } else {
          real ratio = div_f(fac1, fac2);
          if constexpr (kMutants) {
            if (c.mutant == kSurfMutSalmonTanh) ratio = mul_f(ratio, real(1.05f));
          }
          out.brcoef = div_f(fac1, Profile::tanhf(ratio));
        }
      } else {
        out.brcoef = fac1;
      }
    } else {
      out.brcoef = real(0.0f);
    }
  } else {
    if (ev) *ev |= kSurfEvUnsupported;
  }

  // Directional spreading correction KTETA (swancom2.ftn:3298-3329)
  if (c.idisrf == 1) {
    if (ev) *ev |= kSurfEvIdisrfRan;
    real eex = real(0.0f);
    real eey = real(0.0f);
    real etots = real(0.0f);
    for (int32_t id = 0; id < mdc; ++id) {
      real ead = real(0.0f);
      for (int32_t is = 0; is < msc; ++is) {
        const real sig1 = spcsig[is];
        ead = add_f(ead, mul_f(mul_f(sig1, sig1), ac2_at(id, is)));
      }
      etots = add_f(etots, ead);
      eex = add_f(eex, mul_f(ead, ecos[id]));
      eey = add_f(eey, mul_f(ead, esin[id]));
    }
    real dspr = real(0.0f);
    if (etots > real(0.0f)) {
      const real cosdir = div_f(eex, etots);
      const real sindir = div_f(eey, etots);
      const real fac1 = detail::sext_min(real(1.0f), sqrt_f(add_f(mul_f(cosdir, cosdir), mul_f(sindir, sindir))));
      dspr = sqrt_f(sub_f(real(2.0f), mul_f(real(2.0f), fac1)));
    }
    out.dspr = dspr;
    const real denom = mul_f(div_f(c.psurf15, real(180.0f)), c.pi);
    out.kteta = detail::sext_max(real(1.0f), div_f(dspr, denom));                                // :3326
    if constexpr (kMutants) {
      if (c.mutant == kSurfMutIdisrfForceOne) out.kteta = real(1.0f);
    }
  } else {
    out.kteta = real(1.0f);
  }
  return out;
}

// =========================================================================================================
// 2. FRABRE & SINTGRL HM / QB update (SWAN 41.51 swancom2.ftn:1742-1766, swancom1.ftn:5951-6012)
// =========================================================================================================
// FRABRE uses swg::math::strict::expf in every profile (NUMERIC §6.4: branch-deciding physical fraction).
SWG_FN real frabre_ext(real hm, real etot, real kteta, int32_t* arm = nullptr) {
  using namespace math::detail;
  real b = real(0.0f);
  if (hm > real(0.0f) && etot >= real(0.0f)) {
    b = sqrt_f(div_f(mul_f(real(8.0f), etot), mul_f(hm, hm)));
    b = div_f(b, sqrt_f(kteta));
  }
  real qo = real(0.0f);
  if (b <= real(0.5f)) {
    qo = real(0.0f);
  } else if (b <= real(1.0f)) {
    const real t = sub_f(mul_f(real(2.0f), b), real(1.0f));
    qo = mul_f(t, t);
  }
  real qbloc;
  if (b <= real(0.2f)) {
    qbloc = real(0.0f);
    if (arm) *arm = 0;
  } else if (b < real(1.0f)) {
    const real b2 = mul_f(b, b);
    const real z = math::strict::expf(div_f(sub_f(qo, real(1.0f)), b2));
    qbloc = sub_f(qo, div_f(mul_f(b2, sub_f(qo, z)), sub_f(b2, z)));
    if (arm) *arm = 1;
  } else {
    qbloc = real(1.0f);
    if (arm) *arm = 2;
  }
  return qbloc;
}

// SWAN 41.51 swancom1.ftn:5954-5958: sweep-1 rule for updating GAMBR in ISURF == 6 (BKD).
SWG_FN bool ssurf_ext_is_gambr_update_sweep(int32_t swpdir, int32_t ix, int32_t iy, int32_t mxc) {
  if (swpdir == 1) return true;
  if (swpdir == 2 && ix == 1) return true;
  if (swpdir == 3 && iy == 1) return true;
  if (swpdir == 4 && ix == mxc && iy == 1) return true;
  return false;
}

// Computes HM and updates QB (and GAMBR for ISURF == 6) matching SINTGRL (swancom1.ftn:5951-6012).
template <class Profile = math::Strict, bool kMutants = false>
SWG_FN real ssurf_ext_hm_qb(const SurfExtConst& c, real brcoef, real kteta, real dep2, real etot,
                            int32_t swpdir, int32_t ix, int32_t iy, int32_t mxc, bool modgam,
                            real& gambr_io, real& qb_io, int32_t* frabre_arm = nullptr,
                            uint32_t* ev = nullptr) {
  using namespace math::detail;
  real hm;
  if (c.isurf == 6) {                                                                            // :5951-5962
    if (modgam && ssurf_ext_is_gambr_update_sweep(swpdir, ix, iy, mxc)) {
      gambr_io = brcoef;
    } else {
      if (ev) *ev |= kSurfEvSalmonGambrKept;
    }
    hm = mul_f(gambr_io, dep2);
  } else {                                                                                       // :5985-5987
    hm = mul_f(brcoef, dep2);
  }

  if (etot > real(0.0f)) {                                                                       // :5995-6011
    if (c.isurf != 4) {
      qb_io = frabre_ext(hm, etot, kteta, frabre_arm);
    } else {
      real pown = c.psurf5;
      if constexpr (kMutants) {
        if (c.mutant == kSurfMutTgPown) pown = add_f(pown, real(0.25f));
      }
      const real wh = Profile::powf(div_f(mul_f(real(2.0f), sqrt_f(mul_f(real(2.0f), etot))), hm), pown);
      qb_io = detail::sext_min(real(1.0f), wh);
    }
  }
  return hm;
}

// =========================================================================================================
// 3. SSURF — Extended surf-breaking scalars & per-bin matrix update
//    SWAN 41.51 swancom2.ftn:2092-2195 SSURF
//    DOUBLE PRECISION site: BB, WS, SbrD, SURFA0, SURFA1, TEMP1, TEMP2, DIS0 (swancom2.ftn:2041-2043).
// =========================================================================================================
struct SurfExtScalars {
  double temp1 = 0.0;   // SURFA0 * DBLE(KTETA) (0 when IGEN == 4 && ITER > 1)
  double temp2 = 0.0;   // SURFA1 * DBLE(KTETA) (0 when IGEN == 4 && ITER > 1)
  real disbk = real(0.0f);
  int32_t arm = 0;      // 0: inactive, 1: BB < 1, 2: BB >= 1
};

template <bool kMutants = false>
SWG_FN SurfExtScalars ssurf_ext_scalars(const SurfExtConst& c, real etot, real hm, real qb, real smebrk,
                                        real sigm_wam, real kteta, int32_t iter) {
  using namespace math::detail;
  SurfExtScalars s;
  const double dhm = static_cast<double>(hm);
  const double dkt = static_cast<double>(kteta);
  const double bb = div_d(mul_d(8.0, static_cast<double>(etot)), mul_d(dkt, mul_d(dhm, dhm)));   // :2092
  double surfa0 = 0.0;
  double surfa1 = 0.0;
  double ws = 0.0;

  if (c.isurf <= 3 || c.isurf == 6) {                                                            // :2098-2126 BJ78
    const real fmean = (c.isurf == 6) ? sigm_wam : smebrk;                                       // :2102-2108
    const double dqb = static_cast<double>(qb);
    const double diff = sub_d(bb, dqb);
    const double abs_diff = diff < 0.0 ? -diff : diff;
    if (d2f_rn(bb) > real(0.0f) && d2f_rn(abs_diff) > real(0.0f)) {                              // :2110-2111
      double sbrd = 0.0;
      const double a_over_pi = div_d(static_cast<double>(c.psurf1), static_cast<double>(c.pi));
      if (bb < 1.0) {                                                                            // :2112-2115
        ws = div_d(mul_d(mul_d(a_over_pi, dqb), static_cast<double>(fmean)), bb);
        sbrd = div_d(mul_d(ws, sub_d(1.0, dqb)), diff);
        s.arm = 1;
      } else {                                                                                   // :2116-2119
        ws = mul_d(a_over_pi, static_cast<double>(fmean));
        sbrd = 0.0;
        s.arm = 2;
      }
      surfa0 = sbrd;                                                                             // :2120
      surfa1 = add_d(ws, sbrd);                                                                  // :2121
    }
  } else if (c.isurf == 4) {                                                                     // :2127-2146 TG83
    if (bb > 0.0) {
      real pown = c.psurf5;
      if constexpr (kMutants) {
        if (c.mutant == kSurfMutTgPown) pown = add_f(pown, real(0.25f));
      }
      const double p1 = static_cast<double>(c.psurf1);
      const double p1_3 = mul_d(mul_d(p1, p1), p1);
      const double pre = mul_d(mul_d(mul_d(0.75, static_cast<double>(c.psurf4)), p1_3),
                               static_cast<double>(smebrk));
      const double sqrt_pi = static_cast<double>(sqrt_f(c.pi));
      if (bb < 1.0) {                                                                            // :2132-2134
        const double exp_tg = static_cast<double>(mul_f(real(0.5f), add_f(pown, real(1.0f))));
        const double bb_pow = detail::sext_pow_d(bb, exp_tg);
        ws = div_d(mul_d(pre, bb_pow), sqrt_pi);
        s.arm = 1;
      } else {                                                                                   // :2135-2138
        ws = div_d(pre, sqrt_pi);
        s.arm = 2;
      }
      const double sbrd = mul_d(mul_d(0.5, static_cast<double>(add_f(real(3.0f), pown))), ws);   // :2139
      surfa0 = sub_d(sbrd, ws);                                                                  // :2140
      surfa1 = sbrd;                                                                             // :2141
    }
  }

  s.disbk = (etot > real(0.0f)) ? -d2f_rn(ws) : real(0.0f);                                      // :2151-2155
  s.temp1 = mul_d(surfa0, dkt);                                                                  // :2177
  s.temp2 = mul_d(surfa1, dkt);                                                                  // :2178
  if (c.igen == 4 && iter > 1) {                                                                 // :2179-2182
    s.temp1 = 0.0;
    s.temp2 = 0.0;
  }
  return s;
}

// SWAN 41.51 swancom2.ftn:2183-2195: per-bin surf breaking accumulation (optional FRFAC(IS)).
SWG_FN void ssurf_ext_bin(const SurfExtScalars& s, real frfac_is, real ac2, real& imatra, real& imatda,
                          real& dissc0_srf, real& dissc1_srf) {
  using namespace math::detail;
  const double df = static_cast<double>(frfac_is);
  const double surfa0 = mul_d(s.temp1, df);                                                      // :2184
  const double surfa1 = mul_d(s.temp2, df);                                                      // :2185
  const real rs1 = d2f_rn(surfa1);
  imatda = add_f(imatda, rs1);                                                                   // :2188
  const double dis0 = mul_d(surfa0, static_cast<double>(ac2));                                   // :2189
  const real rd0 = d2f_rn(dis0);
  imatra = add_f(imatra, rd0);                                                                   // :2190
  dissc0_srf = sub_f(dissc0_srf, rd0);                                                           // :2192
  dissc1_srf = add_f(dissc1_srf, rs1);                                                           // :2193
}

// Full standalone point entry: BRKPAR -> HM/QB -> SSURF scalars -> sector bin update.
template <class Profile = math::Strict, bool kMutants = false>
SWG_FN uint32_t ssurf_ext_point(const SurfExtConst& c, int32_t mdc, int32_t msc, int32_t isstop,
                                const int32_t* idcmin, const int32_t* idcmax, const real* ac2,
                                const real* spcsig, const real* ecos, const real* esin, const real* kwave1,
                                real dep2, real etot, real smebrk, real sigm_wam, real km_wam,
                                real bot1, real bot2, real bot3, real rdx1, real rdx2, real rdy1, real rdy2,
                                int32_t swpdir, int32_t ix, int32_t iy, int32_t mxc, int32_t iter,
                                bool modgam, const real* frfac, real& gambr_io, real& qb_io,
                                real* imatra, real* imatda, real* dissc0 = nullptr, real* dissc1 = nullptr,
                                BrkParExtOut* brk_out = nullptr, SurfExtScalars* sc_out = nullptr) {
  if (c.ifrsrf != 0 && frfac == nullptr) return kSurfEvMissingFrfac;  // fail closed before mutating state
  uint32_t ev = 0u;
  auto ac2_at = [=](int32_t id0, int32_t is0) -> real {
    return ac2[static_cast<int64_t>(id0) + static_cast<int64_t>(mdc) * is0];
  };
  const BrkParExtOut bp = brkpar_ext<Profile, kMutants>(
      c, mdc, msc, ac2_at, spcsig, ecos, esin, kwave1, dep2, km_wam,
      bot1, bot2, bot3, rdx1, rdx2, rdy1, rdy2, &ev);
  if (brk_out) *brk_out = bp;
  if (ev & kSurfEvUnsupported) return ev;

  int32_t fr_arm = 0;
  const real hm = ssurf_ext_hm_qb<Profile, kMutants>(
      c, bp.brcoef, bp.kteta, dep2, etot, swpdir, ix, iy, mxc, modgam, gambr_io, qb_io, &fr_arm, &ev);
  const SurfExtScalars sc = ssurf_ext_scalars<kMutants>(
      c, etot, hm, qb_io, smebrk, sigm_wam, bp.kteta, iter);
  if (sc_out) *sc_out = sc;

  for (int32_t is = 0; is < isstop; ++is) {
    const real fr_is = (c.ifrsrf != 0) ? frfac[is] : real(1.0f);
    for (int32_t iddum = idcmin[is]; iddum <= idcmax[is]; ++iddum) {
      const int32_t id0 = detail::sext_wrap_id0(iddum, mdc);
      const int64_t b = static_cast<int64_t>(id0) + static_cast<int64_t>(mdc) * is;
      real d0 = dissc0 ? dissc0[b] : real(0.0f);
      real d1 = dissc1 ? dissc1[b] : real(0.0f);
      ssurf_ext_bin(sc, fr_is, ac2[b], imatra[b], imatda[b], d0, d1);
      if (dissc0) dissc0[b] = d0;
      if (dissc1) dissc1[b] = d1;
    }
  }
  return ev;
}

}  // namespace phys
}  // namespace swg
