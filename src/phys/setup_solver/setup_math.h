// Scalar helpers of the setup/surfbeat port that the oracle takes from libm / the Fortran runtime.
//   asinf_cr  correctly rounded asinf (gfortran ASIN(real) -> glibc 2.44 asinf, CORE-MATH, correctly rounded);
//             verified exhaustively against the host libm over all 2^32 inputs on CPU and CUDA (tests/setup_solver).
//   atanf_cr  correctly rounded atanf = atan2f_cr(z, 1) (src/roi/roi_extract.h; exhaustively verified the same way)
//   nint_i    Fortran NINT(real)    (gfortran: lroundf, round half away from zero)
//   floor_i   Fortran FLOOR(real)   ceil_i  Fortran CEILING(real)   (finite arguments in integer range)
// Internal FP64 is the math library's own precision (as in src/math/strict.h and src/roi/roi_extract.h).
#pragma once
#include <cmath>
#include <cstdint>

#include "core/fn.h"
#include "math/bits.h"
#include "roi/roi_extract.h"

namespace swg {
namespace phys {
namespace smath {

namespace bx = swg::math::detail;

SWG_FN bool finite_f(float x) { return (bx::f32_to_u32(x) & 0x7f800000u) != 0x7f800000u; }
SWG_FN float fabs_f(float x) { return bx::u32_to_f32(bx::f32_to_u32(x) & 0x7fffffffu); }

// Double-double tail of asinf_cr: asin(x) = atan(x / sqrt((1 - x)(1 + x))) for 0 < |x| < 1 (|error| ~2^-100 relative).
SWG_FN float asinf_dd(float x, int32_t& undecided) {
  using roi::dd;
  const dd one{1.0, 0.0};
  const double ax = roi::fabs_d(static_cast<double>(x));
  const dd u = roi::dd_mul(roi::dd_sub(one, dd{ax, 0.0}), roi::dd_add(one, dd{ax, 0.0}));
  const dd z = roi::dd_div(dd{ax, 0.0}, roi::dd_sqrt(u));
  dd a;
  if (z.hi <= 1.0) {
    a = roi::dd_atan01(z);
  } else {
    const dd pi_2{0x1.921fb54442d18p+0, 0x1.1a62633145c07p-54};
    a = roi::dd_sub(pi_2, roi::dd_atan01(roi::dd_div(one, z)));
  }
  if (roi::signbit_f(x)) a = roi::dd_neg(a);
  const double e2 = bx::mul_d(roi::fabs_d(a.hi), 0x1p-95);
  const float g1 = roi::dd_to_f(roi::dd_sub(a, dd{e2, 0.0}));
  const float g2 = roi::dd_to_f(roi::dd_add(a, dd{e2, 0.0}));
  undecided = bx::f32_to_u32(g1) == bx::f32_to_u32(g2) ? 0 : 1;
  return roi::dd_to_f(a);
}

// Correctly rounded asinf.  Fast path: binary64 asin (glibc < 1 ulp, CUDA <= 2 ulp: relative error < 2^-50) bracketed by
// +-2^-47 |r|; both bracket ends rounding to the same float decide RN.  Otherwise the double-double path (bracket 2^-95).
SWG_FN float asinf_cr(float x, int32_t* undecided = nullptr) {
  const uint32_t ux = bx::f32_to_u32(x);
  const uint32_t ax = ux & 0x7fffffffu;
  if (ax > 0x7f800000u) return bx::u32_to_f32(bx::quiet_nan_u32(ux));  // NaN: quiet, payload kept
  if (ax > 0x3f800000u) return bx::u32_to_f32(0x7fc00000u);            // |x| > 1 (incl. inf): glibc asinf positive qNaN
  if (ax == 0x3f800000u) return bx::u32_to_f32((ux & 0x80000000u) | 0x3fc90fdbu);  // +-RN(pi/2)
  if (ax == 0u) return x;                                                // +-0
#if defined(__CUDA_ARCH__)
  const double r = ::asin(static_cast<double>(x));
#else
  const double r = std::asin(static_cast<double>(x));
#endif
  const double e = bx::mul_d(roi::fabs_d(r), 0x1p-47);
  const float f1 = bx::d2f_rn(bx::sub_d(r, e));
  const float f2 = bx::d2f_rn(bx::add_d(r, e));
  if (bx::f32_to_u32(f1) == bx::f32_to_u32(f2)) return f1;
  int32_t und = 0;
  const float v = asinf_dd(x, und);
  if (undecided) *undecided |= und;
  return v;
}

SWG_FN float atanf_cr(float z) { return roi::atan2f_cr(z, 1.0f).v; }

// Fortran NINT (lroundf): round half away from zero; |x| < 2^31.
SWG_FN float trunc_f(float x) {
#if defined(__CUDA_ARCH__)
  return ::truncf(x);
#else
  return std::trunc(x);
#endif
}
SWG_FN int32_t nint_i(float x) {
  const float t = trunc_f(x);
  const float d = bx::sub_f(x, t);  // exact
  int32_t n = static_cast<int32_t>(t);
  if (d >= 0.5f) n += 1;
  if (d <= -0.5f) n -= 1;
  return n;
}
SWG_FN int32_t floor_i(float x) {
  const int32_t t = static_cast<int32_t>(x);  // truncation
  return (static_cast<float>(t) > x) ? t - 1 : t;
}
SWG_FN int32_t ceil_i(float x) {
  const int32_t t = static_cast<int32_t>(x);
  return (static_cast<float>(t) < x) ? t + 1 : t;
}

}  // namespace smath
}  // namespace phys
}  // namespace swg
