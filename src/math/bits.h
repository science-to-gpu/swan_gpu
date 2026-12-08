// Low-level IEEE-754 bit manipulation and explicit-rounding FP primitives for single-source CPU/CUDA
// math (lane m1b-math, design §2 NUMERIC, ADR-0004 §3).
//
// Explicit __fma_rn / __dadd_rn / __dmul_rn / __ddiv_rn intrinsics on __CUDA_ARCH__ guarantee that
// swg::math::strict preserves the exact oracle FMA/non-FMA boundary regardless of whether the
// translation unit is compiled with --fmad=false (strict) or --fmad=true (prod).
// Explicit x86-64 SSE/AVX NaN payload & sign helpers guarantee raw 32-bit equality (zero NaN
// canonicalization) between CPU, CUDA, and host glibc 2.44.
#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>

#include "core/fn.h"

namespace swg {
namespace math {
namespace detail {

SWG_FN uint32_t f32_to_u32(float x) {
#if defined(__CUDA_ARCH__)
  return __float_as_uint(x);
#else
  uint32_t u = 0;
  std::memcpy(&u, &x, sizeof(u));
  return u;
#endif
}

SWG_FN float u32_to_f32(uint32_t u) {
#if defined(__CUDA_ARCH__)
  return __uint_as_float(u);
#else
  float x = 0.0f;
  std::memcpy(&x, &u, sizeof(x));
  return x;
#endif
}

SWG_FN uint64_t f64_to_u64(double x) {
#if defined(__CUDA_ARCH__)
  return static_cast<uint64_t>(__double_as_longlong(x));
#else
  uint64_t u = 0;
  std::memcpy(&u, &x, sizeof(u));
  return u;
#endif
}

SWG_FN double u64_to_f64(uint64_t u) {
#if defined(__CUDA_ARCH__)
  return __longlong_as_double(static_cast<long long>(u));
#else
  double x = 0.0;
  std::memcpy(&x, &u, sizeof(x));
  return x;
#endif
}

// Exact x86-64 SSE/AVX NaN encoding & propagation helpers (glibc 2.44 / libgcc 14.3 on x86-64):
//   - Quietening an sNaN sets bit 22 (0x00400000) while preserving sign bit and payload.
//   - Canonical invalid-operation NaN on x86-64 (0/0, Inf-Inf, log(-x)) is 0xffc00000 (-qNaN).
//   - Binary vaddss src2=b, src1=a returns quiet(a) if a is NaN, else quiet(b) if b is NaN.
SWG_FN bool is_nan_u32(uint32_t u) { return (u & 0x7fffffffu) > 0x7f800000u; }
SWG_FN uint32_t quiet_nan_u32(uint32_t u) { return u | 0x00400000u; }
SWG_FN bool is_nan_u64(uint64_t u) { return (u & 0x7fffffffffffffffULL) > 0x7ff0000000000000ULL; }
SWG_FN uint64_t quiet_nan_u64(uint64_t u) { return u | 0x0008000000000000ULL; }

SWG_FN float x86_nan_prop_f(uint32_t ua, uint32_t ub) {
  if (is_nan_u32(ua)) return u32_to_f32(quiet_nan_u32(ua));
  if (is_nan_u32(ub)) return u32_to_f32(quiet_nan_u32(ub));
  return u32_to_f32(0xffc00000u);
}

// Matches glibc 2.44 __math_invalidf(x) (libm.so.6+0xfb9e0): (x - x) / (x - x) on x86-64 SSE.
SWG_FN float x86_invalid_nan_f(uint32_t ux) {
  return u32_to_f32(is_nan_u32(ux) ? quiet_nan_u32(ux) : 0xffc00000u);
}

// IEEE-754 exact round-to-nearest-even FMA (never split even under --fmad=false / -ffp-contract=off).
SWG_FN double fma_d(double a, double b, double c) {
#if defined(__CUDA_ARCH__)
  return __fma_rn(a, b, c);
#else
  return std::fma(a, b, c);
#endif
}

SWG_FN float fma_f(float a, float b, float c) {
#if defined(__CUDA_ARCH__)
  return __fmaf_rn(a, b, c);
#else
  return std::fma(a, b, c);
#endif
}

// Non-contracted IEEE-754 round-to-nearest-even FP64 arithmetic (never fused even under --fmad=true).
SWG_FN double add_d(double a, double b) {
#if defined(__CUDA_ARCH__)
  return __dadd_rn(a, b);
#else
  return a + b;
#endif
}

SWG_FN double sub_d(double a, double b) {
#if defined(__CUDA_ARCH__)
  return __dadd_rn(a, -b);
#else
  return a - b;
#endif
}

SWG_FN double mul_d(double a, double b) {
#if defined(__CUDA_ARCH__)
  return __dmul_rn(a, b);
#else
  return a * b;
#endif
}

SWG_FN double div_d(double a, double b) {
#if defined(__CUDA_ARCH__)
  return __ddiv_rn(a, b);
#else
  return a / b;
#endif
}

SWG_FN float d2f_rn(double x) {
#if defined(__CUDA_ARCH__)
  return __double2float_rn(x);
#else
  return static_cast<float>(x);
#endif
}

SWG_FN float add_f(float a, float b) {
#if defined(__CUDA_ARCH__)
  return __fadd_rn(a, b);
#else
  return a + b;
#endif
}

SWG_FN float sub_f(float a, float b) {
#if defined(__CUDA_ARCH__)
  return __fsub_rn(a, b);
#else
  return a - b;
#endif
}

SWG_FN float mul_f(float a, float b) {
#if defined(__CUDA_ARCH__)
  return __fmul_rn(a, b);
#else
  return a * b;
#endif
}

SWG_FN float div_f(float a, float b) {
#if defined(__CUDA_ARCH__)
  return __fdiv_rn(a, b);
#else
  return a / b;
#endif
}

SWG_FN float sqrt_f(float a) {
#if defined(__CUDA_ARCH__)
  return __fsqrt_rn(a);
#else
  return std::sqrt(a);
#endif
}

}  // namespace detail
}  // namespace math
}  // namespace swg
