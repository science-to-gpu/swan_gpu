// Unified policy-dispatched single-source math interface (lane m1b-math, ADR-0004 §3).
//
// Binary32 (`float` = SWAN default `REAL*4`, `swg::real`) transcendental API with explicit
// `swg::math::Strict` / `swg::math::Prod` profile tags AND compile-time default `SWG_MATH_PROD`
// (0 = Strict AOT build, 1 = Prod AOT build). Binary64 (`double`) is exposed only for SWAN's
// explicit DOUBLE PRECISION sites (`powi(double, int)`).
#pragma once
#include "core/fn.h"
#include "math/prod.h"
#include "math/strict.h"

namespace swg {
namespace math {

struct Strict {
  static constexpr bool is_strict = true;
  static constexpr const char* profile_name() { return "strict"; }
  SWG_FN static real tanhf(real x) { return strict::tanhf(x); }
  SWG_FN static real expf(real x) { return strict::expf(x); }
  SWG_FN static real logf(real x) { return strict::logf(x); }
  SWG_FN static real powf(real x, real y) { return strict::powf(x, y); }
  SWG_FN static real sinf(real x) { return strict::sinf(x); }
  SWG_FN static real powi(real x, int n) { return strict::powi(x, n); }
  SWG_FN static double powi(double x, int n) { return strict::powi(x, n); }
};

struct Prod {
  static constexpr bool is_strict = false;
  static constexpr const char* profile_name() { return "prod"; }
  SWG_FN static real tanhf(real x) { return prod::tanhf(x); }
  SWG_FN static real expf(real x) { return prod::expf(x); }
  SWG_FN static real logf(real x) { return prod::logf(x); }
  SWG_FN static real powf(real x, real y) { return prod::powf(x, y); }
  SWG_FN static real sinf(real x) { return prod::sinf(x); }
  SWG_FN static real powi(real x, int n) { return prod::powi(x, n); }
  SWG_FN static double powi(double x, int n) { return prod::powi(x, n); }
};

#if defined(SWG_MATH_PROD) && SWG_MATH_PROD
using DefaultProfile = Prod;
#else
using DefaultProfile = Strict;
#endif

template <typename Profile = DefaultProfile>
SWG_FN real tanhf(real x) {
  return Profile::tanhf(x);
}

template <typename Profile = DefaultProfile>
SWG_FN real expf(real x) {
  return Profile::expf(x);
}

template <typename Profile = DefaultProfile>
SWG_FN real logf(real x) {
  return Profile::logf(x);
}

template <typename Profile = DefaultProfile>
SWG_FN real powf(real x, real y) {
  return Profile::powf(x, y);
}

template <typename Profile = DefaultProfile>
SWG_FN real sinf(real x) {
  return Profile::sinf(x);
}

template <typename Profile = DefaultProfile>
SWG_FN real powi(real x, int n) {
  return Profile::powi(x, n);
}

template <typename Profile = DefaultProfile>
SWG_FN double powi(double x, int n) {
  return Profile::powi(x, n);
}

}  // namespace math
}  // namespace swg
