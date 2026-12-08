// Production native FP32 single-source CPU/CUDA math (lane m1b-math, ADR-0004 §3).
//
// Uses native CUDA FP32 libm (::tanhf, ::expf, ::logf, ::powf, ::sinf) on device and standard
// host libm on CPU — ZERO global -use_fast_math, IEEE special values preserved.
// Subject to per-routine end-to-end qualification against pristine serial SWAN 41.51 under
// pre-registered F1 tolerances (PROPOSED until m1b-tolerances passes and M1b physics lanes qualify).
#pragma once
#include <cmath>

#include "core/fn.h"
#include "math/strict.h"

namespace swg {
namespace math {
namespace prod {

SWG_FN float tanhf(float x) {
#if defined(__CUDA_ARCH__)
  return ::tanhf(x);
#else
  return std::tanh(x);
#endif
}

SWG_FN float expf(float x) {
#if defined(__CUDA_ARCH__)
  return ::expf(x);
#else
  return std::exp(x);
#endif
}

SWG_FN float logf(float x) {
#if defined(__CUDA_ARCH__)
  return ::logf(x);
#else
  return std::log(x);
#endif
}

SWG_FN float powf(float x, float y) {
#if defined(__CUDA_ARCH__)
  return ::powf(x, y);
#else
  return std::pow(x, y);
#endif
}

SWG_FN float sinf(float x) {
#if defined(__CUDA_ARCH__)
  return ::sinf(x);
#else
  return std::sin(x);
#endif
}

SWG_FN float powi(float x, int n) { return strict::powi(x, n); }
SWG_FN double powi(double x, int n) { return strict::powi(x, n); }

}  // namespace prod
}  // namespace math
}  // namespace swg
