// roi_extract.h -- single-source (cpu / cuda) swanout1-exact ROI point routines (lane m2-roi-extract, ADR-0005 §2.4).
//
// Every routine reproduces pristine serial SWAN 41.51 REAL*4 arithmetic operation by operation (gfortran -O, SSE,
// no contraction, no reassociation) with the explicit-rounding primitives of math/bits.h (__fadd_rn & co. on the
// device), so a strict build and a --fmad=true build give the same bits.  Fortran names are kept in comments.
//
// Sources (external/swan4151/swan4151):
//   SWOEXA  swanout1.ftn:3196-4939  spectral quantities (types 10, 11, 12, 53, 14, 13, 16; label 700 exceptions)
//   SWOINA  swanout1.ftn:4943-5146  action at the output point (exact node: ACLOC = 0. + 1.*AC2)
//   SWOEXD  swanout1.ftn:1467-2943  COMPDA quantities (depth 4, Ubot 6, Urms 34, Ssurf 55, Qb 8; INRHOG)
//   SWIPOL  swanout1.ftn:2944-3195  REAL*8 interpolation of a COMPDA column (exact node: weights 1, 0, 0, 0)
//   EQREAL  ocpmix.ftn:1959-2017    "equal within margins" (true for |a-b| <= TINY, also for NaN)
//   DEGCNV  swanser.ftn:4645-4762   nautical <-> cartesian degrees, MOD 360
//   ANGDEG  swanser.ftn:4864-4890   RADIAN * 180. / PI
//   atan2f  glibc 2.44 resolves gfortran's ATAN2 (REAL) to the CORE-MATH correctly rounded atan2f (INBOX
//           m1b-math 01:19Z): any correctly rounded implementation gives the same bits; atan2f_cr below is one.
#pragma once
#include <cstdint>

#include "core/fn.h"
#include "math/bits.h"
#include "roi/roi_capi.h"

namespace swg {
namespace roi {

namespace bx = swg::math::detail;

constexpr int32_t kMaxMsc = 64;   // plan create refuses larger spectral grids (CPU locals, device SMEM)
constexpr int32_t kMaxMdc = 360;

// SWAN output type numbers (IVTYPE) of SwgRoiQty, for messages and the oracle harness.
constexpr int32_t kIvtype[SWG_ROI_NQTY] = {10, 11, 12, 53, 13, 16, 8, 55, 6, 14, 4, 34};

// Everything a point task reads besides the state: POD, copied by value into kernels.
struct RoiConst {
  int32_t mxc, myc, mcgrd, mdc, msc;
  float ddir, frintf, frinth, pwtail1, pi, dnorth, alcq, depmin, rho, grav;
  int32_t bnaut, inrhog;
  float ovexcv[SWG_ROI_NQTY];
};

// SWIPOL corners of an exact node (ix, iy) (1-based JX1 = ix, JY1 = iy):
//   INDX(1) = KGRPNT(JX1,JY1), INDX(2) = KGRPNT(JX2,JY1), INDX(3) = KGRPNT(JX1,JY2), INDX(4) = KGRPNT(JX2,JY2),
//   JX2 = JX1+1 (= MXC on the last column), JY2 likewise (swanout1.ftn:3108-3141).
struct RoiNode {
  int32_t k[4];
};

// ---------------------------------------------------------------------------------------------------------------
// scalar helpers

SWG_FN float fabs_f(float x) { return bx::u32_to_f32(bx::f32_to_u32(x) & 0x7fffffffu); }
SWG_FN double fabs_d(double x) { return bx::u64_to_f64(bx::f64_to_u64(x) & 0x7fffffffffffffffULL); }
SWG_FN bool signbit_f(float x) { return (bx::f32_to_u32(x) >> 31) != 0u; }
SWG_FN float copysign_f(float mag, float sgn) {
  return bx::u32_to_f32((bx::f32_to_u32(mag) & 0x7fffffffu) | (bx::f32_to_u32(sgn) & 0x80000000u));
}
SWG_FN bool isnan_f(float x) { return bx::is_nan_u32(bx::f32_to_u32(x)); }
SWG_FN bool isinf_f(float x) { return (bx::f32_to_u32(x) & 0x7fffffffu) == 0x7f800000u; }

// Fortran MOD(A, P) for REAL = fmodf: exact (no rounding) on both backends.
SWG_FN float fmod_f(float a, float p) {
#if defined(__CUDA_ARCH__)
  return ::fmodf(a, p);
#else
  return std::fmod(a, p);
#endif
}

// EQREAL(REAL1, REAL2), ocpmix.ftn:2006-2016:
//   EPS = EPSILON(REAL1)*ABS(REAL1-REAL2); IF (EPS == 0) EPS = TINY(REAL1)
//   IF (ABS(REAL1-REAL2) .GT. TINY(REAL1)) THEN EQREAL = ABS(REAL1-REAL2) .LT. EPS  ELSE EQREAL = .TRUE.
// (the first branch can only be true for an infinite difference; a NaN difference takes the ELSE: .TRUE.)
SWG_FN bool eqreal(float a, float b) {
  const float tiny = bx::u32_to_f32(0x00800000u);     // TINY(1.)    = 2**-126
  const float epsilon = bx::u32_to_f32(0x34000000u);  // EPSILON(1.) = 2**-23
  const float d = fabs_f(bx::sub_f(a, b));
  float eps = bx::mul_f(epsilon, d);
  if (eps == 0.0f) eps = tiny;
  if (d > tiny) return d < eps;
  return true;
}

// DEGCNV(DEGREE), swanser.ftn:4745-4760.
SWG_FN float degcnv(float degree, int32_t bnaut, float dnorth) {
  float v = degree;
  if (bnaut) v = bx::sub_f(bx::add_f(180.0f, dnorth), degree);  // 180. + DNORTH - DEGREE
  if (v >= 360.0f) {
    v = fmod_f(v, 360.0f);
  } else if (v < 0.0f) {
    v = bx::add_f(fmod_f(v, 360.0f), 360.0f);
  }
  return v;
}

// SWOEXA type 13 (swanout1.ftn:3905-3914): IF (DIRDEG.LT.0.) DIRDEG = DIRDEG + 360.; VOQ = DEGCNV(DIRDEG).
// The explicit wrap is NOT subsumed by DEGCNV's normalisation in the nautical convention: for DIRDEG in (-180, -90)
// 180 + DNORTH - RN(DIRDEG + 360) and RN(180 + DNORTH - DIRDEG) - 360 round on different grids (tests/roi U3).
SWG_FN float dir_wrap_degcnv(float dirdeg, int32_t bnaut, float dnorth, int32_t& flags) {
  if (dirdeg < 0.0f) {
    dirdeg = bx::add_f(dirdeg, 360.0f);
    flags |= SWG_ROI_W_DIR_WRAP;
  }
  return degcnv(dirdeg, bnaut, dnorth);
}

// ANGDEG(RADIAN) = RADIAN * 180. / PI, swanser.ftn:4886.
SWG_FN float angdeg(float radian, float pi) { return bx::div_f(bx::mul_f(radian, 180.0f), pi); }

// ---------------------------------------------------------------------------------------------------------------
// correctly rounded atan2f
//
// Fast path: r = atan2 in binary64 (glibc: < 1 ulp; CUDA: <= 2 ulp, CUDA Math API appendix) is within 2^-51 |r| of
// the exact value t.  If r - e and r + e (e = 2^-47 |r|, 16x margin) round to the same float, RN(t) is that float
// (rounding is monotonic).  Otherwise (probability ~2^-23 per call) a double-double evaluation (~2^-100) decides
// with the same bracket at 2^-95; a bracket that still straddles a rounding boundary is counted (`undecided`).

struct dd {
  double hi, lo;
};

SWG_FN dd two_sum(double a, double b) {
  const double s = bx::add_d(a, b);
  const double bb = bx::sub_d(s, a);
  const double e = bx::add_d(bx::sub_d(a, bx::sub_d(s, bb)), bx::sub_d(b, bb));
  return dd{s, e};
}
SWG_FN dd fast_two_sum(double a, double b) {  // |a| >= |b|
  const double s = bx::add_d(a, b);
  return dd{s, bx::sub_d(b, bx::sub_d(s, a))};
}
SWG_FN dd two_prod(double a, double b) {
  const double p = bx::mul_d(a, b);
  return dd{p, bx::fma_d(a, b, -p)};
}
SWG_FN dd dd_add(dd a, dd b) {
  const dd s = two_sum(a.hi, b.hi);
  const dd t = two_sum(a.lo, b.lo);
  const dd v = fast_two_sum(s.hi, bx::add_d(s.lo, t.hi));
  return fast_two_sum(v.hi, bx::add_d(t.lo, v.lo));
}
SWG_FN dd dd_neg(dd a) { return dd{-a.hi, -a.lo}; }
SWG_FN dd dd_sub(dd a, dd b) { return dd_add(a, dd_neg(b)); }
SWG_FN dd dd_mul(dd a, dd b) {
  const dd p = two_prod(a.hi, b.hi);
  const double c = bx::add_d(p.lo, bx::add_d(bx::mul_d(a.hi, b.lo), bx::mul_d(a.lo, b.hi)));
  return fast_two_sum(p.hi, c);
}
SWG_FN dd dd_div(dd a, dd b) {
  const double q1 = bx::div_d(a.hi, b.hi);
  dd r = dd_sub(a, dd_mul(b, dd{q1, 0.0}));
  const double q2 = bx::div_d(r.hi, b.hi);
  r = dd_sub(r, dd_mul(b, dd{q2, 0.0}));
  const double q3 = bx::div_d(r.hi, b.hi);
  return dd_add(fast_two_sum(q1, q2), dd{q3, 0.0});
}
SWG_FN dd dd_sqrt(dd a) {  // a.hi > 0
#if defined(__CUDA_ARCH__)
  const double x = __dsqrt_rn(a.hi);
#else
  const double x = std::sqrt(a.hi);
#endif
  const dd r = dd_sub(a, two_prod(x, x));
  return fast_two_sum(x, bx::div_d(r.hi, bx::mul_d(2.0, x)));
}

// atan(z) for 0 <= z <= 1 in double-double: three angle halvings z <- z / (1 + sqrt(1 + z^2)) (z <= tan(pi/32))
// then 18 terms of the alternating series (u^2 <= 0.0097: truncation < 2^-120).
SWG_FN dd dd_atan01(dd z) {
  const dd one{1.0, 0.0};
  for (int32_t k = 0; k < 3; ++k) z = dd_div(z, dd_add(one, dd_sqrt(dd_add(one, dd_mul(z, z)))));
  const dd u2 = dd_mul(z, z);
  dd s{0.0, 0.0};
  for (int32_t n = 17; n >= 0; --n) {  // Horner: s = 1/(2n+1) - u2 * s
    const dd c = dd_div(one, dd{static_cast<double>(2 * n + 1), 0.0});
    s = dd_sub(c, dd_mul(u2, s));
  }
  const dd r = dd_mul(z, s);
  return dd{bx::mul_d(r.hi, 8.0), bx::mul_d(r.lo, 8.0)};  // undo the halvings (exact)
}

// Next float from f toward +inf (dir > 0) or -inf (dir < 0); f finite.
SWG_FN float next_toward(float f, double dir) {
  uint32_t u = bx::f32_to_u32(f);
  if ((u & 0x7fffffffu) == 0u) return dir > 0 ? bx::u32_to_f32(0x00000001u) : bx::u32_to_f32(0x80000001u);
  const bool neg = (u >> 31) != 0u;
  if ((dir > 0) != neg) {
    ++u;  // away from zero
  } else {
    --u;  // toward zero
  }
  return bx::u32_to_f32(u);
}

// Correctly rounded (nearest even) conversion of a normalized double-double to float.
SWG_FN float dd_to_f(dd a) {
  const float f = bx::d2f_rn(a.hi);
  const double d = bx::sub_d(a.hi, static_cast<double>(f));  // exact
  if (d == 0.0 || a.lo == 0.0) return f;
  const float nb = next_toward(f, d);
  const double mid = bx::mul_d(bx::add_d(static_cast<double>(f), static_cast<double>(nb)), 0.5);  // exact
  if (a.hi != mid) return f;  // |lo| <= ulp(hi)/2 cannot cross a midpoint that hi is not on
  return ((a.lo > 0.0) == (d > 0.0)) ? nb : f;
}

struct Atan2Result {
  float v;
  int32_t slow;       // 1: double-double path used
  int32_t undecided;  // 1: double-double bracket straddled a rounding boundary (v = its nearest estimate)
};

// Double-double path of atan2f_cr for finite nonzero x, y: |error| < 2^-100 relative [I] (dd_atan01), the rounding
// decision is bracketed by +-2^-95 |a|; `undecided` = the bracket straddles a rounding boundary (counted, never seen).
SWG_FN Atan2Result atan2f_dd(float y, float x) {
  const dd pi{0x1.921fb54442d18p+1, 0x1.1a62633145c07p-53};
  const dd pi_2{0x1.921fb54442d18p+0, 0x1.1a62633145c07p-54};
  const double ay = fabs_d(static_cast<double>(y));
  const double ax = fabs_d(static_cast<double>(x));
  const bool swap = ay > ax;
  const dd z = dd_div(dd{swap ? ax : ay, 0.0}, dd{swap ? ay : ax, 0.0});
  if (!swap && !signbit_f(x) && z.hi < 0x1p-30) {
    // Tiny ratio, x > 0: t = atan(z), z = |y|/x, lies in (z - z^3/3, z] with z^3/3 < 2^-61 z.  Every float rounding
    // boundary b != z is at least 2^-50 z away from z (y - b x is a nonzero multiple of 2^min(exp) with 24-bit y, x
    // and 25-bit b), so RN(t) = RN(z) -- except when z IS a midpoint b: then t < b and RN(t) rounds toward zero.
    // z (dd, error ~2^-104 z) decides RN(z); the midpoint test is exact (two_prod).
    const float f = dd_to_f(z);
    const double fz = static_cast<double>(f);
    const float fdown = (fz > z.hi || (fz == z.hi && z.lo < 0.0)) ? next_toward(f, -1.0) : f;
    const float fup = next_toward(fdown, 1.0);
    const double mid = bx::mul_d(bx::add_d(static_cast<double>(fdown), static_cast<double>(fup)), 0.5);  // exact
    const dd p = two_prod(mid, ax);
    const float v = (p.hi == ay && p.lo == 0.0) ? fdown : f;
    return Atan2Result{signbit_f(y) ? -v : v, 1, 0};
  }
  dd a = dd_atan01(z);
  if (swap) a = dd_sub(pi_2, a);
  if (signbit_f(x)) a = dd_sub(pi, a);
  if (signbit_f(y)) a = dd_neg(a);
  const double e2 = bx::mul_d(fabs_d(a.hi), 0x1p-95);
  const float g1 = dd_to_f(dd_sub(a, dd{e2, 0.0}));
  const float g2 = dd_to_f(dd_add(a, dd{e2, 0.0}));
  const int32_t und = bx::f32_to_u32(g1) == bx::f32_to_u32(g2) ? 0 : 1;
  return Atan2Result{dd_to_f(a), 1, und};
}

SWG_FN Atan2Result atan2f_cr(float y, float x) {
  // C99 Annex F special cases (glibc / CORE-MATH).  NaN: x86 SSE propagation (unreachable from SWOEXA: DIR is
  // only evaluated for ETOT > 0, where EEX and EEY are finite sums).
  const float kPi = bx::u32_to_f32(0x40490fdbu);       // RN(pi)
  const float kPi2 = bx::u32_to_f32(0x3fc90fdbu);      // RN(pi/2)
  const float kPi4 = bx::u32_to_f32(0x3f490fdbu);      // RN(pi/4)
  const float k3Pi4 = bx::u32_to_f32(0x4016cbe4u);     // RN(3pi/4)
  if (isnan_f(x) || isnan_f(y)) return Atan2Result{bx::x86_nan_prop_f(bx::f32_to_u32(y), bx::f32_to_u32(x)), 0, 0};
  if (y == 0.0f) {
    if (signbit_f(x)) return Atan2Result{copysign_f(kPi, y), 0, 0};
    return Atan2Result{y, 0, 0};
  }
  if (isinf_f(y)) {
    if (isinf_f(x)) return Atan2Result{copysign_f(signbit_f(x) ? k3Pi4 : kPi4, y), 0, 0};
    return Atan2Result{copysign_f(kPi2, y), 0, 0};
  }
  if (x == 0.0f) return Atan2Result{copysign_f(kPi2, y), 0, 0};
  if (isinf_f(x)) return Atan2Result{signbit_f(x) ? copysign_f(kPi, y) : copysign_f(0.0f, y), 0, 0};

  // fast path: double atan2 (glibc < 1 ulp, CUDA <= 2 ulp: relative error < 2^-50) bracketed by +-2^-47 |r|; the
  // float rounding of both bracket ends agrees -> it is the correctly rounded result
#if defined(__CUDA_ARCH__)
  const double r = ::atan2(static_cast<double>(y), static_cast<double>(x));
#else
  const double r = std::atan2(static_cast<double>(y), static_cast<double>(x));
#endif
  const double e = bx::mul_d(fabs_d(r), 0x1p-47);
  const float f1 = bx::d2f_rn(bx::sub_d(r, e));
  const float f2 = bx::d2f_rn(bx::add_d(r, e));
  if (bx::f32_to_u32(f1) == bx::f32_to_u32(f2)) return Atan2Result{f1, 0, 0};
  return atan2f_dd(y, x);
}

// ---------------------------------------------------------------------------------------------------------------
// SWOEXD / SWIPOL: COMPDA quantities at an exact node

// SWIPOL at an exact node (swanout1.ftn:3089-3170): corner 1 has weight SX1*SY1 = 1, corners 2-4 weight 0 (< 0.01:
// skipped by the wet/dry tests but still read by SUM(WW*FINP(INDX)), so a non-finite neighbour value propagates).
// col points at the column of one case: element k at col[k-1].
SWG_FN float swipol_node(const float* col, const RoiNode& n, const float* dep2, float depmin, float excval) {
  if (n.k[0] <= 1) return excval;                  // INDX(1) <= 1: WW(1) = 0 -> SUMWW = 0 <= 0.1 -> EXCVAL
  if (dep2[n.k[0] - 1] <= depmin) return excval;   // DEP2(INDX(1)) <= DEPMIN: OUTSID -> EXCVAL
  double s = 0.0;                                  // SUM(WW*FINP(INDX)) in REAL*8, WW = (1, 0, 0, 0)
  s = bx::add_d(s, bx::mul_d(1.0, static_cast<double>(col[n.k[0] - 1])));
  s = bx::add_d(s, bx::mul_d(0.0, static_cast<double>(col[n.k[1] - 1])));
  s = bx::add_d(s, bx::mul_d(0.0, static_cast<double>(col[n.k[2] - 1])));
  s = bx::add_d(s, bx::mul_d(0.0, static_cast<double>(col[n.k[3] - 1])));
  return bx::d2f_rn(bx::div_d(s, 1.0));            // / SUMWW, assigned to REAL FOUTP
}

// SWOEXA entry tests (swanout1.ftn:3336-3360) + SWOINA exception (4943-5146) at an exact node.
// dep = VOQ(IP,VOQR(4)) = SWIPOL(COMPDA(:,JDP2), OVEXCV(4)).
SWG_FN bool swoexa_wet(const RoiConst& c, const RoiNode& n, const float* dep2, float dep) {
  if (dep <= 0.0f) return false;                             // IF (DEP.LE.0.) GOTO 700
  if (eqreal(dep, c.ovexcv[SWG_ROI_DEP])) return false;      // IF (EQREAL(DEP,OVEXCV(4))) GOTO 700
  if (n.k[0] <= 1) return false;                             // SWOINA: WW(1) = 0 -> SUMWW <= 0.01 -> EXCPT
  if (dep2[n.k[0] - 1] <= c.depmin) return false;            // SWOINA: DEPXY(INDX(1)) <= DEPMIN -> EXCPT
  return true;
}

// ---------------------------------------------------------------------------------------------------------------
// SWOEXA spectral quantities: one pass over the spectrum in (ID outer, IS inner) order.  Every Fortran accumulator
// keeps its own sequence of operations; interleaving independent accumulators does not change any of them.

struct SpecAcc {
  float etot_hs;           // type 10: ETOT
  float aptot, eptot;      // type 11: APTOT, EPTOT (before FRINTF and tails)
  float etot_d, eex, eey;  // types 13 / 16: ETOT, EEX, EEY
  float etf_max, etf_second;
  int32_t idirm;           // type 14
  float eftail;            // EFTAIL = 1./(PWTAIL(1)-1.)
};

SWG_FN void spec_begin(SpecAcc& s, const RoiConst& c) {
  s.etot_hs = 0.0f;
  s.aptot = 0.0f;
  s.eptot = 0.0f;
  s.etot_d = 0.0f;
  s.eex = 0.0f;
  s.eey = 0.0f;
  s.etf_max = 0.0f;
  s.etf_second = 0.0f;
  s.idirm = -1;
  s.eftail = bx::div_f(1.0f, bx::sub_f(c.pwtail1, 1.0f));  // swanout1.ftn:3433
}

// One direction ID (0-based id) of the interpolated spectrum ACLOC(ID, 1..MSC).  row(is) returns AC2(ID,IS) of the
// node; ACLOC = 0. + 1.*AC2 (SWOINA, swanout1.ftn:5128-5131).  etd[is*etd_stride] accumulates ETD(IS) of types
// 12/53 (id order inside each IS, as in their ID-inner loops); the function returns ACLOC(ID,MSC) (TM01 tail).
template <class Row>
SWG_FN float spec_dir(SpecAcc& s, const RoiConst& c, const float* sig, const float* cosd, const float* sind,
                      int32_t id, const Row& row, float* etd, int32_t etd_stride) {
  float ead_d = 0.0f;  // types 13/16: EAD
  float etf = 0.0f;    // type 14: ETF
  float sa_prev = 0.0f;
  float a = 0.0f;
  for (int32_t is = 0; is < c.msc; ++is) {
    a = bx::add_f(0.0f, row(is));                             // ACLOC(ID,IS) = 0. + WW*AC2
    const float sg = sig[is];
    const float sa = bx::mul_f(sg, a);                        // SPCSIG(IS)*ACLOC(ID,IS)
    // type 11 (3613-3620): SIG2P = SPCSIG(IS)**2; APTOT += SIG2P*ACLOC; EPTOT += SPCSIG(IS)*SIG2P*ACLOC
    const float sig2p = bx::mul_f(sg, sg);
    s.aptot = bx::add_f(s.aptot, bx::mul_f(sig2p, a));
    s.eptot = bx::add_f(s.eptot, bx::mul_f(bx::mul_f(sg, sig2p), a));
    // types 12/53 (3757-3760, 3779-3782): ETD = ETD + SPCSIG(IS)*ACLOC(ID,IS)*DDIR
    float* e = etd + static_cast<int64_t>(is) * etd_stride;
    *e = bx::add_f(*e, bx::mul_f(sa, c.ddir));
    if (is > 0) {
      const float ds = bx::sub_f(sg, sig[is - 1]);            // DS = SPCSIG(IS)-SPCSIG(IS-1)
      // 0.5*(SPCSIG(IS)*ACLOC(ID,IS)+SPCSIG(IS-1)*ACLOC(ID,IS-1))*DS
      const float half = bx::mul_f(bx::mul_f(0.5f, bx::add_f(sa, sa_prev)), ds);
      s.etot_hs = bx::add_f(s.etot_hs, bx::mul_f(half, c.ddir));  // type 10 (3442-3445): EAD = half*DDIR
      ead_d = bx::add_f(ead_d, half);                              // types 13/16 (3874-3877): EDI = half
      etf = bx::add_f(etf, bx::mul_f(ds, bx::add_f(sa_prev, sa))); // type 14 (3836-3840): DS*(E1+E2)
    }
    sa_prev = sa;
  }
  const float sm = sig[c.msc - 1];
  if (c.msc > 3) {
    // type 10 tail (3446-3450): EHFR = ACLOC(ID,MSC)*SPCSIG(MSC); ETOT += DDIR*EHFR*SPCSIG(MSC)*EFTAIL
    const float ehfr = bx::mul_f(a, sm);
    s.etot_hs = bx::add_f(s.etot_hs, bx::mul_f(bx::mul_f(bx::mul_f(c.ddir, ehfr), sm), s.eftail));
    // types 13/16 tail (3879-3882): EAD = EAD + EHFR*SPCSIG(MSC)*EFTAIL
    ead_d = bx::add_f(ead_d, bx::mul_f(bx::mul_f(ehfr, sm), s.eftail));
  }
  ead_d = bx::mul_f(ead_d, c.ddir);                           // EAD = EAD * DDIR
  s.etot_d = bx::add_f(s.etot_d, ead_d);
  s.eex = bx::add_f(s.eex, bx::mul_f(ead_d, cosd[id]));       // EEX + EAD*SPCDIR(ID,2)
  s.eey = bx::add_f(s.eey, bx::mul_f(ead_d, sind[id]));       // EEY + EAD*SPCDIR(ID,3)
  if (etf > s.etf_max) {                                      // IF (ETF.GT.EMAX)
    s.etf_second = s.etf_max;
    s.etf_max = etf;
    s.idirm = id + 1;
  } else if (etf > s.etf_second) {
    s.etf_second = etf;
  }
  return a;
}

struct SpecOut {
  float hs, tm01, rtp, tps, dir, dspr, pdir;
  SwgRoiPeakWitness w;
  int32_t atan2_slow, atan2_undecided;
};

// After all directions.  tailv(id) returns ACLOC(ID,MSC) (spec_dir's return value), etd as in spec_dir.
template <class Tail>
SWG_FN void spec_finish(const SpecAcc& s, const RoiConst& c, const float* sig, const float* dir1, const Tail& tailv,
                        const float* etd, int32_t etd_stride, SpecOut& o) {
  const int32_t msc = c.msc;
  o.w.flags = SWG_ROI_W_WET;
  o.atan2_slow = 0;
  o.atan2_undecided = 0;
  // type 10 (3461-3465)
  o.hs = (s.etot_hs >= 0.0f) ? bx::mul_f(4.0f, bx::sqrt_f(s.etot_hs)) : 0.0f;
  // type 11 (3621-3650)
  {
    float aptot = bx::mul_f(s.aptot, c.frintf);
    float eptot = bx::mul_f(s.eptot, c.frintf);
    if (msc > 3) {
      float pptail = bx::sub_f(c.pwtail1, 1.0f);
      const float aptail =
          bx::div_f(1.0f, bx::mul_f(pptail, bx::add_f(1.0f, bx::mul_f(pptail, bx::sub_f(c.frinth, 1.0f)))));
      pptail = bx::sub_f(c.pwtail1, 2.0f);
      const float eptail =
          bx::div_f(1.0f, bx::mul_f(pptail, bx::add_f(1.0f, bx::mul_f(pptail, bx::sub_f(c.frinth, 1.0f)))));
      const float sm = sig[msc - 1];
      const float sig2p = bx::mul_f(sm, sm);                  // SIG2P of the last main-loop pass
      for (int32_t id = 0; id < c.mdc; ++id) {
        const float ahfr = bx::mul_f(sig2p, tailv(id));       // AHFR = SIG2P * ACLOC(ID,MSC)
        aptot = bx::add_f(aptot, bx::mul_f(aptail, ahfr));
        const float ehfr = bx::mul_f(sm, ahfr);               // EHFR = SPCSIG(MSC) * AHFR
        eptot = bx::add_f(eptot, bx::mul_f(eptail, ehfr));
      }
    }
    o.tm01 = (eptot > 0.0f) ? bx::div_f(bx::mul_f(bx::mul_f(2.0f, c.pi), aptot), eptot)  // 2.*PI * APTOT / EPTOT
                            : c.ovexcv[SWG_ROI_TM01];
  }
  // types 12 and 53 (3750-3818): one ISIGM search over the same ETD values
  {
    float emax = 0.0f, second = 0.0f;
    int32_t isigm = -1;
    for (int32_t is = 0; is < msc; ++is) {
      const float e = etd[static_cast<int64_t>(is) * etd_stride];
      if (e > emax) {
        second = emax;
        emax = e;
        isigm = is + 1;
      } else if (e > second) {
        second = e;
      }
    }
    o.w.isigm = isigm;
    o.w.etd_max = emax;
    o.w.etd_second = second;
    o.w.tps_e1 = o.w.tps_e2 = o.w.tps_e3 = 0.0f;
    o.w.tps_a = 0.0f;
    o.rtp = (isigm > 0) ? bx::div_f(bx::mul_f(2.0f, c.pi), sig[isigm - 1]) : c.ovexcv[SWG_ROI_RTP];
    if (isigm > 1 && isigm < msc) {
      const float sig1 = sig[isigm - 2];                      // SPCSIG(ISIGM-1)
      const float sig2 = sig[isigm];                          // SPCSIG(ISIGM+1)
      const float sig3 = sig[isigm - 1];                      // SPCSIG(ISIGM)
      const float e1 = etd[static_cast<int64_t>(isigm - 2) * etd_stride];  // EMAXD = ETD(ISIGM-1)
      const float e2 = etd[static_cast<int64_t>(isigm) * etd_stride];      // EMAXU = ETD(ISIGM+1)
      const float e3 = emax;
      const float p = bx::add_f(sig1, sig2);
      const float q = bx::div_f(bx::sub_f(e1, e2), bx::sub_f(sig1, sig2));
      const float r = bx::add_f(sig1, sig3);
      const float t = bx::div_f(bx::sub_f(e1, e3), bx::sub_f(sig1, sig3));
      const float aa = bx::div_f(bx::sub_f(t, q), bx::sub_f(r, p));
      float sigp = sig3;
      if (aa < 0.0f) {
        sigp = bx::div_f(bx::add_f(-q, bx::mul_f(p, aa)), bx::mul_f(2.0f, aa));  // (-Q+P*A)/(2.*A)
      } else {
        o.w.flags |= SWG_ROI_W_TPS_FIT_FLAT;
      }
      o.tps = bx::div_f(bx::mul_f(2.0f, c.pi), sigp);
      o.w.flags |= SWG_ROI_W_TPS_FIT;
      o.w.tps_e1 = e1;
      o.w.tps_e2 = e2;
      o.w.tps_e3 = e3;
      o.w.tps_a = aa;
    } else if (isigm == 1) {
      o.tps = bx::div_f(bx::mul_f(2.0f, c.pi), sig[0]);
      o.w.flags |= SWG_ROI_W_TPS_FIRST;
      o.w.tps_e1 = 0.0f;                                      // EMAXD = ED = 0 (first IS)
      o.w.tps_e2 = (msc > 1) ? etd[etd_stride] : emax;
      o.w.tps_e3 = emax;
    } else {
      o.tps = c.ovexcv[SWG_ROI_TPS];                          // ISIGM = MSC (last bin) or -1
      if (isigm == msc) {
        o.w.flags |= SWG_ROI_W_TPS_LAST;
        o.w.tps_e1 = (msc > 1) ? etd[static_cast<int64_t>(msc - 2) * etd_stride] : 0.0f;
        o.w.tps_e2 = emax;                                    // EMAXU = EMAX at IS = MSC
        o.w.tps_e3 = emax;
      }
    }
  }
  // type 14 (3843-3860)
  o.w.idirm = s.idirm;
  o.w.etf_max = s.etf_max;
  o.w.etf_second = s.etf_second;
  if (s.idirm > 0) {
    const float th = dir1[s.idirm - 1];
    const float deg = c.bnaut ? angdeg(th, c.pi) : angdeg(bx::add_f(c.alcq, th), c.pi);
    o.pdir = degcnv(deg, c.bnaut, c.dnorth);
  } else {
    o.pdir = c.ovexcv[SWG_ROI_PDIR];
  }
  // types 13 (3890-3906) and 16 (3961-3966): the same ETOT, EEX, EEY
  if (s.etot_d > 0.0f) {
    const Atan2Result at = atan2f_cr(s.eey, s.eex);
    o.atan2_slow = at.slow;
    o.atan2_undecided = at.undecided;
    if (at.slow) o.w.flags |= SWG_ROI_W_ATAN2_SLOW;
    if (at.undecided) o.w.flags |= SWG_ROI_W_ATAN2_UNDECIDED;
    float dirdeg = c.bnaut ? bx::div_f(bx::mul_f(at.v, 180.0f), c.pi)                       // ATAN2*180./PI
                           : bx::div_f(bx::mul_f(bx::add_f(c.alcq, at.v), 180.0f), c.pi);  // (ALCQ+ATAN2)*180./PI
    o.dir = dir_wrap_degcnv(dirdeg, c.bnaut, c.dnorth, o.w.flags);
    // FF = MIN(1., SQRT(EEX*EEX+EEY*EEY)/ETOT); DSPR = SQRT(2.-2.*FF)*180./PI
    const float rr = bx::div_f(bx::sqrt_f(bx::add_f(bx::mul_f(s.eex, s.eex), bx::mul_f(s.eey, s.eey))), s.etot_d);
    const float ff = (rr < 1.0f) ? rr : 1.0f;
    o.dspr = bx::div_f(bx::mul_f(bx::sqrt_f(bx::sub_f(2.0f, bx::mul_f(2.0f, ff))), 180.0f), c.pi);
  } else {
    o.dir = c.ovexcv[SWG_ROI_DIR];
    o.dspr = c.ovexcv[SWG_ROI_DSPR];
    o.w.flags |= SWG_ROI_W_CALM;
  }
}

// Label 700 (swanout1.ftn:4921-4929): every SWOEXA quantity gets its exception value.
SWG_FN void spec_exception(const RoiConst& c, SpecOut& o) {
  o.hs = c.ovexcv[SWG_ROI_HS];
  o.tm01 = c.ovexcv[SWG_ROI_TM01];
  o.rtp = c.ovexcv[SWG_ROI_RTP];
  o.tps = c.ovexcv[SWG_ROI_TPS];
  o.dir = c.ovexcv[SWG_ROI_DIR];
  o.dspr = c.ovexcv[SWG_ROI_DSPR];
  o.pdir = c.ovexcv[SWG_ROI_PDIR];
  o.w.isigm = -1;
  o.w.idirm = -1;
  o.w.flags = 0;
  o.w.etd_max = o.w.etd_second = o.w.tps_e1 = o.w.tps_e2 = o.w.tps_e3 = o.w.tps_a = 0.0f;
  o.w.etf_max = o.w.etf_second = 0.0f;
  o.atan2_slow = 0;
  o.atan2_undecided = 0;
}

// COMPDA quantities of one task (SWOEXD), independent of the SWOEXA wet test.
struct ColPtrs {
  const float* dep2;
  const float* qb;
  const float* dsxs;
  const float* ubot;
};

SWG_FN float col_quantity(int32_t q, const RoiConst& c, const RoiNode& n, const ColPtrs& p) {
  switch (q) {
    case SWG_ROI_DEP:  // 120: SWIPOL(COMPDA(1,JDP2), OVEXCV(4))
      return swipol_node(p.dep2, n, p.dep2, c.depmin, c.ovexcv[SWG_ROI_DEP]);
    case SWG_ROI_QB:   // Qb (2433-2446)
      return swipol_node(p.qb, n, p.dep2, c.depmin, c.ovexcv[SWG_ROI_QB]);
    case SWG_ROI_URMS: // Urms (1735-1749)
      return swipol_node(p.ubot, n, p.dep2, c.depmin, c.ovexcv[SWG_ROI_URMS]);
    case SWG_ROI_UBOT: {  // Ubot (1716-1733): RR = SQRT(2.); IF (.NOT.EQREAL(UBLOC,OVEXCV(6))) VOQ = RR*UBLOC
      const float ub = swipol_node(p.ubot, n, p.dep2, c.depmin, c.ovexcv[SWG_ROI_UBOT]);
      if (eqreal(ub, c.ovexcv[SWG_ROI_UBOT])) return ub;
      return bx::mul_f(bx::sqrt_f(2.0f), ub);
    }
    case SWG_ROI_DISSURF: {  // Ssurf (1822-1848): JDSXS <= 1 -> OVEXCV(55); INRHOG = 1 -> F1*RHO*GRAV
      float f1 = c.ovexcv[SWG_ROI_DISSURF];
      if (p.dsxs != nullptr) f1 = swipol_node(p.dsxs, n, p.dep2, c.depmin, c.ovexcv[SWG_ROI_DISSURF]);
      if (c.inrhog == 1 && !eqreal(f1, c.ovexcv[SWG_ROI_DISSURF])) f1 = bx::mul_f(bx::mul_f(f1, c.rho), c.grav);
      return f1;
    }
    default:
      return 0.0f;
  }
}

SWG_FN bool is_spectral(int32_t q) {
  return q == SWG_ROI_HS || q == SWG_ROI_TM01 || q == SWG_ROI_RTP || q == SWG_ROI_TPS || q == SWG_ROI_DIR ||
         q == SWG_ROI_DSPR || q == SWG_ROI_PDIR;
}

SWG_FN float spec_quantity(int32_t q, const SpecOut& o) {
  switch (q) {
    case SWG_ROI_HS: return o.hs;
    case SWG_ROI_TM01: return o.tm01;
    case SWG_ROI_RTP: return o.rtp;
    case SWG_ROI_TPS: return o.tps;
    case SWG_ROI_DIR: return o.dir;
    case SWG_ROI_DSPR: return o.dspr;
    case SWG_ROI_PDIR: return o.pdir;
    default: return 0.0f;
  }
}

// Spectrum element offset inside one point row.
SWG_FN int64_t spec_off(int32_t layout, int32_t id, int32_t is, int32_t mdc, int32_t msc) {
  return layout == SWG_ROI_LAYOUT_DIR_FAST ? static_cast<int64_t>(is) * mdc + id : static_cast<int64_t>(id) * msc + is;
}

}  // namespace roi
}  // namespace swg
