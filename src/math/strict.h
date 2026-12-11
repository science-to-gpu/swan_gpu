// Bit-exact strict single-source CPU/CUDA math matching pinned serial SWAN 41.51 on dev-host
// (glibc 2.44 x86_64 Zen 3 IFUNC targets, libgcc 14.3, lane m1b-math, ADR-0004 §3).
//
// Provenance of algorithms and tables:
//   - tanhf: glibc 2.44 sysdeps/ieee754/flt-32/s_tanhf.c (CORE-MATH FP64 Padé rational, 0 FMAs in
//            main body, fmaf tail for |x| < 2^-13; no IFUNC dispatch).
//   - expf:  glibc 2.44 sysdeps/ieee754/flt-32/e_expf.c + e_exp2f_data.c (Arm Optimized Routines,
//            IFUNC resolved to __expf_fma on AVX2+FMA hosts; 32-entry table, 5 FP64 FMAs).
//   - logf:  glibc 2.44 sysdeps/ieee754/flt-32/e_logf.c + e_logf_data.c (Arm Optimized Routines,
//            IFUNC resolved to __logf_fma; 16-entry table, FP64 FMAs).
//   - powf:  glibc 2.44 sysdeps/ieee754/flt-32/e_powf.c + e_powf_log2_data.c + e_exp2f_data.c
//            (Arm Optimized Routines, IFUNC resolved to __powf_fma; 16+32-entry tables, FP64 FMAs).
//   - sinf:  glibc 2.44 sysdeps/ieee754/flt-32/s_sinf.c + s_sincosf_data.c (Arm Optimized Routines,
//            IFUNC resolved to __sinf_fma; Payne-Hanek large reduction + FP64 FMA poly).
//   - powi:  libgcc 14.3 __powisf2 / __powidf2 (binary exponentiation by squaring).
//
// Every constant is pinned in exact IEEE-754 hex bit form verified against /lib64/libm.so.6.
// Raw 32-bit equality (including NaN sign/payload propagation and sNaN quietening) is preserved
// across CPU, CUDA, and glibc 2.44 with ZERO canonicalization.
// No allocation, I/O, exceptions, virtuals, STL, mutable globals, or static locals in device code.
#pragma once
#include <cstdint>

#include "math/bits.h"

namespace swg {
namespace math {
namespace strict {

namespace tables {

// Namespace-scope read-only tables: hardware __constant__ memory on __CUDA_ARCH__,
// inline constexpr on host (zero static locals inside device functions, swg-kernels subset).
#define SWG_EXP2F_TAB_INIT { \
  0x3ff0000000000000ULL, 0x3fefd9b0d3158574ULL, 0x3fefb5586cf9890fULL, 0x3fef9301d0125b51ULL, \
  0x3fef72b83c7d517bULL, 0x3fef54873168b9aaULL, 0x3fef387a6e756238ULL, 0x3fef1e9df51fdee1ULL, \
  0x3fef06fe0a31b715ULL, 0x3feef1a7373aa9cbULL, 0x3feedea64c123422ULL, 0x3feece086061892dULL, \
  0x3feebfdad5362a27ULL, 0x3feeb42b569d4f82ULL, 0x3feeab07dd485429ULL, 0x3feea47eb03a5585ULL, \
  0x3feea09e667f3bcdULL, 0x3fee9f75e8ec5f74ULL, 0x3feea11473eb0187ULL, 0x3feea589994cce13ULL, \
  0x3feeace5422aa0dbULL, 0x3feeb737b0cdc5e5ULL, 0x3feec49182a3f090ULL, 0x3feed503b23e255dULL, \
  0x3feee89f995ad3adULL, 0x3feeff76f2fb5e47ULL, 0x3fef199bdd85529cULL, 0x3fef3720dcef9069ULL, \
  0x3fef5818dcfba487ULL, 0x3fef7c97337b9b5fULL, 0x3fefa4afa2a490daULL, 0x3fefd0765b6e4540ULL, \
}

#define SWG_LOGF_INVC_INIT { \
  0x3ff661ec79f8f3beULL, 0x3ff571ed4aaf883dULL, 0x3ff49539f0f010b0ULL, 0x3ff3c995b0b80385ULL, \
  0x3ff30d190c8864a5ULL, 0x3ff25e227b0b8ea0ULL, 0x3ff1bb4a4a1a343fULL, 0x3ff12358f08ae5baULL, \
  0x3ff0953f419900a7ULL, 0x3ff0000000000000ULL, 0x3fee608cfd9a47acULL, 0x3feca4b31f026aa0ULL, \
  0x3feb2036576afce6ULL, 0x3fe9c2d163a1aa2dULL, 0x3fe886e6037841edULL, 0x3fe767dcf5534862ULL, \
}

#define SWG_LOGF_LOGC_INIT { \
  0xbfd57bf7808caadeULL, 0xbfd2bef0a7c06ddbULL, 0xbfd01eae7f513a67ULL, 0xbfcb31d8a68224e9ULL, \
  0xbfc6574f0ac07758ULL, 0xbfc1aa2bc79c8100ULL, 0xbfba4e76ce8c0e5eULL, 0xbfb1973c5a611cccULL, \
  0xbfa252f438e10c1eULL, 0x0000000000000000ULL, 0x3faaa5aa5df25984ULL, 0x3fbc5e53aa362eb4ULL, \
  0x3fc526e57720db08ULL, 0x3fcbc2860d224770ULL, 0x3fd1058bc8a07ee1ULL, 0x3fd4043057b6ee09ULL, \
}

#define SWG_POWF_LOG2C_INIT { \
  0xbfdefec65b963019ULL, 0xbfdb0b6832d4fca4ULL, 0xbfd7418b0a1fb77bULL, 0xbfd39de91a6dcf7bULL, \
  0xbfd01d9bf3f2b631ULL, 0xbfc97c1d1b3b7af0ULL, 0xbfc2f9e393af3c9fULL, 0xbfb960cbbf788d5cULL, \
  0xbfaa6f9db6475fceULL, 0x0000000000000000ULL, 0x3fb338ca9f24f53dULL, 0x3fc476a9543891baULL, \
  0x3fce840b4ac4e4d2ULL, 0x3fd40645f0c6651cULL, 0x3fd88e9c2c1b9ff8ULL, 0x3fdce0a44eb17bccULL, \
}

#define SWG_INV_PIO4_INIT { \
  0x000000a2u, 0x0000a2f9u, 0x00a2f983u, 0xa2f9836eu, \
  0xf9836e4eu, 0x836e4e44u, 0x6e4e4415u, 0x4e441529u, \
  0x441529fcu, 0x1529fc27u, 0x29fc2757u, 0xfc2757d1u, \
  0x2757d1f5u, 0x57d1f534u, 0xd1f534ddu, 0xf534ddc0u, \
  0x34ddc0dbu, 0xddc0db62u, 0xc0db6295u, 0xdb629599u, \
  0x6295993cu, 0x95993c43u, 0x993c4390u, 0x3c439041u, \
}

#define SWG_SINF_QSIGN_INIT { \
  0x3ff0000000000000ULL, 0xbff0000000000000ULL, \
  0xbff0000000000000ULL, 0x3ff0000000000000ULL, \
}

// glibc 2.44 __exp2f_data.tab (32 entries, verified at /lib64/libm.so.6+0x54c00).
inline constexpr uint64_t kExp2fTabHost[32] = SWG_EXP2F_TAB_INIT;
// glibc 2.44 __logf_data.tab (16 invc + 16 logc, verified at /lib64/libm.so.6+0x54e80).
inline constexpr uint64_t kLogfInvcHost[16] = SWG_LOGF_INVC_INIT;
inline constexpr uint64_t kLogfLogcHost[16] = SWG_LOGF_LOGC_INIT;
// glibc 2.44 __powf_log2_data.tab (16 log2c, verified at /lib64/libm.so.6+0x54fa0).
inline constexpr uint64_t kPowfLog2cHost[16] = SWG_POWF_LOG2C_INIT;
// glibc 2.44 __inv_pio4 & __sincosf_table signs (verified at /lib64/libm.so.6+0x55f60,+0x55fc0).
inline constexpr uint32_t kInvPio4Host[24] = SWG_INV_PIO4_INIT;
inline constexpr uint64_t kSinfQuadSignHost[4] = SWG_SINF_QSIGN_INIT;

#if defined(__CUDACC__)
static __constant__ const uint64_t kExp2fTabDev[32] = SWG_EXP2F_TAB_INIT;
static __constant__ const uint64_t kLogfInvcDev[16] = SWG_LOGF_INVC_INIT;
static __constant__ const uint64_t kLogfLogcDev[16] = SWG_LOGF_LOGC_INIT;
static __constant__ const uint64_t kPowfLog2cDev[16] = SWG_POWF_LOG2C_INIT;
static __constant__ const uint32_t kInvPio4Dev[24] = SWG_INV_PIO4_INIT;
static __constant__ const uint64_t kSinfQuadSignDev[4] = SWG_SINF_QSIGN_INIT;
#endif

#undef SWG_EXP2F_TAB_INIT
#undef SWG_LOGF_INVC_INIT
#undef SWG_LOGF_LOGC_INIT
#undef SWG_POWF_LOG2C_INIT
#undef SWG_INV_PIO4_INIT
#undef SWG_SINF_QSIGN_INIT

template <uint64_t kMutantXor = 0ULL>
SWG_FN uint64_t exp2f_tab(uint32_t i) {
  const uint32_t idx = i & 31u;
#if defined(__CUDA_ARCH__)
  const uint64_t v = kExp2fTabDev[idx];
#else
  const uint64_t v = kExp2fTabHost[idx];
#endif
  return v ^ ((kMutantXor != 0ULL && idx == 5u) ? kMutantXor : 0ULL);
}

SWG_FN double logf_invc(uint32_t i) {
  const uint32_t idx = i & 15u;
#if defined(__CUDA_ARCH__)
  return detail::u64_to_f64(kLogfInvcDev[idx]);
#else
  return detail::u64_to_f64(kLogfInvcHost[idx]);
#endif
}

template <uint64_t kMutantXor = 0ULL>
SWG_FN double logf_logc(uint32_t i) {
  const uint32_t idx = i & 15u;
#if defined(__CUDA_ARCH__)
  const uint64_t v = kLogfLogcDev[idx];
#else
  const uint64_t v = kLogfLogcHost[idx];
#endif
  return detail::u64_to_f64(v ^ ((kMutantXor != 0ULL && idx == 3u) ? kMutantXor : 0ULL));
}

template <uint64_t kMutantXor = 0ULL>
SWG_FN double powf_log2c(uint32_t i) {
  const uint32_t idx = i & 15u;
#if defined(__CUDA_ARCH__)
  const uint64_t v = kPowfLog2cDev[idx];
#else
  const uint64_t v = kPowfLog2cHost[idx];
#endif
  return detail::u64_to_f64(v ^ ((kMutantXor != 0ULL && idx == 3u) ? kMutantXor : 0ULL));
}

SWG_FN uint32_t inv_pio4(uint32_t i) {
#if defined(__CUDA_ARCH__)
  return kInvPio4Dev[i];
#else
  return kInvPio4Host[i];
#endif
}

SWG_FN uint64_t sinf_qsign(uint32_t i) {
#if defined(__CUDA_ARCH__)
  return kSinfQuadSignDev[i & 3u];
#else
  return kSinfQuadSignHost[i & 3u];
#endif
}

}  // namespace tables

// ---------------------------------------------------------------------------
// tanhf — glibc 2.44 CORE-MATH FP64 Padé rational (non-FMA body, fmaf small tail).
// Source: glibc 2.44 sysdeps/ieee754/flt-32/s_tanhf.c (verified at /lib64/libm.so.6+0xf6a30).
// SWAN 41.51 dynamic sites: swancom2.ftn:2579,2583 (SWCAP); swancom1.ftn:5884,5919,5930 (SINTGRL).
// ---------------------------------------------------------------------------
template <uint64_t kMutantXor = 0ULL>
SWG_FN float tanhf_impl(float x) {
  using namespace detail;
  const uint32_t ux = f32_to_u32(x);
  const uint32_t e = (ux >> 23) & 0xffu;

  if (e == 0xffu) {
    if ((ux << 9) == 0u) {
      return (ux >> 31) ? -1.0f : 1.0f;
    }
    // glibc tanhf+0x177: addss %xmm0, %xmm0 -> quiet NaN preserving sign & payload.
    return u32_to_f32(quiet_nan_u32(ux));
  }

  if (e <= 0x72u) {
    if (e <= 0x65u) {
      if ((ux << 1) == 0u) return x;  // preserve +/-0.0f
      const float ax = u32_to_f32(ux & 0x7fffffffu);
      const float nx = u32_to_f32(ux ^ 0x80000000u);
      return fma_f(ax, nx, x);
    }
    const float c = u32_to_f32(0xbeaaaaabu);  // -1/3f
    return fma_f(mul_f(mul_f(x, x), c), x, x);
  }

  const uint32_t au = ux << 1;
  if (au > 0x82205966u) {
    const uint32_t sgn_bit = ux & 0x80000000u;
    const float one = u32_to_f32(0x3f800000u | sgn_bit);
    const float tiny = u32_to_f32(0x33000000u | sgn_bit);
    return sub_f(one, tiny);
  }

  // Exact non-FMA FP64 Estrin evaluation of rational Padé approximant x * P(x^2) / Q(x^2).
  const double xd = static_cast<double>(x);
  const double z2 = mul_d(xd, xd);
  const double z4 = mul_d(z2, z2);
  const double z8 = mul_d(z4, z4);

  const double c_n1 = u64_to_f64(0x3fc30877b8b72d33ULL ^ kMutantXor);
  const double c_n5 = u64_to_f64(0x3e12533756e546f7ULL);
  const double c_n4 = u64_to_f64(0x3e9e0392b1db0018ULL);
  const double c_n3 = u64_to_f64(0x3f14101377abb729ULL);
  const double c_n2 = u64_to_f64(0x3f7694aa09ae9e5eULL);
  const double c_d1 = u64_to_f64(0x3fded99131b0ebeaULL);
  const double c_d5 = u64_to_f64(0x3e5a6f707c5c71abULL);
  const double c_d4 = u64_to_f64(0x3edb4e60b892578eULL);
  const double c_d3 = u64_to_f64(0x3f47cbdaca0e9fccULL);
  const double c_d2 = u64_to_f64(0x3fa0d27ed6c95a69ULL);
  const double c_n7 = u64_to_f64(0x3c9b06be534182deULL);
  const double c_n6 = u64_to_f64(0x3d6d62e5abe6ae8aULL);
  const double c_d7 = u64_to_f64(0x3d0ca8230677aa01ULL);
  const double c_d6 = u64_to_f64(0x3dc35a8b6e2cd94cULL);

  const double n01 = add_d(1.0, mul_d(c_n1, z2));
  const double n23 = add_d(c_n2, mul_d(c_n3, z2));
  const double n03 = add_d(n01, mul_d(z4, n23));
  const double n45 = add_d(c_n4, mul_d(c_n5, z2));
  const double n67 = add_d(c_n6, mul_d(c_n7, z2));
  const double n47 = add_d(n45, mul_d(z4, n67));

  const double d01 = add_d(1.0, mul_d(c_d1, z2));
  const double d23 = add_d(c_d2, mul_d(c_d3, z2));
  const double d03 = add_d(d01, mul_d(z4, d23));
  const double d45 = add_d(c_d4, mul_d(c_d5, z2));
  const double d67 = add_d(c_d6, mul_d(c_d7, z2));
  const double d47 = add_d(d45, mul_d(z4, d67));

  const double num = mul_d(xd, add_d(n03, mul_d(z8, n47)));
  const double den = add_d(d03, mul_d(z8, d47));
  return d2f_rn(div_d(num, den));
}

SWG_FN float tanhf(float x) { return tanhf_impl<0ULL>(x); }

// ---------------------------------------------------------------------------
// expf — glibc 2.44 __expf_fma (Arm Optimized Routines, 32-entry table, 5 FP64 FMAs).
// Source: glibc 2.44 sysdeps/ieee754/flt-32/e_expf.c (verified at /lib64/libm.so.6+0x107dd0).
// SWAN 41.51 dynamic sites: swancom2.ftn:1762 (FRABRE); swancom4.ftn:1412 (SWSNL2).
// ---------------------------------------------------------------------------
template <uint64_t kMutantXor = 0ULL>
SWG_FN float expf_impl(float x) {
  using namespace detail;
  const uint32_t ux = f32_to_u32(x);
  const uint32_t abstop = (ux >> 20) & 0x7ffu;

  if (abstop > 0x42au) {
    if (ux == 0xff800000u) return 0.0f;  // -Inf -> +0.0f
    if (abstop > 0x7f7u) {
      // __expf_fma+0xf0: vaddss %xmm0, %xmm0, %xmm0 -> +Inf stays +Inf, NaN preserves sign/payload.
      return (ux == 0x7f800000u) ? x : u32_to_f32(quiet_nan_u32(ux));
    }
    if (x > u32_to_f32(0x42b17217u)) {
      return u32_to_f32(0x7f800000u);  // +Inf overflow (x > 88.7228317f)
    }
    if (x < u32_to_f32(0xc2cff1b4u)) {
      return 0.0f;  // underflow to +0.0f (x < -103.972076f)
    }
    if (x < u32_to_f32(0xc2ce8ecfu)) {
      // __math_may_uflowf(0): 0x1a200000^2 rounds to +FLT_TRUE_MIN (0x00000001) in RN-even.
      const float f = u32_to_f32(0x1a200000u);
      return mul_f(f, f);
    }
  }

  const double xd = static_cast<double>(x);
  const double invln2_n = u64_to_f64(0x40471547652b82feULL);  // 32 / ln(2)
  const double shift = u64_to_f64(0x4338000000000000ULL);     // 1.5 * 2^52
  const double c0 = u64_to_f64(0x3ebc6af84b912394ULL);
  const double c1 = u64_to_f64(0x3f2ebfce50fac4f3ULL);
  const double c2 = u64_to_f64(0x3f962e42ff0c52d6ULL);

  const double kd = fma_d(invln2_n, xd, shift);
  const uint64_t ki = f64_to_u64(kd);
  const double kd_sub = sub_d(kd, shift);
  const double r = fma_d(invln2_n, xd, -kd_sub);

  const uint64_t t = tables::exp2f_tab<kMutantXor>(static_cast<uint32_t>(ki & 31u)) + (ki << 47);
  const double s = u64_to_f64(t);

  const double r2 = mul_d(r, r);
  const double y0 = fma_d(c0, r, c1);
  const double y1 = fma_d(c2, r, 1.0);
  const double y = fma_d(y0, r2, y1);
  return d2f_rn(mul_d(s, y));
}

SWG_FN float expf(float x) { return expf_impl<0ULL>(x); }

// ---------------------------------------------------------------------------
// logf — glibc 2.44 __logf_fma (Arm Optimized Routines, 16-entry table, FP64 FMAs).
// Source: glibc 2.44 sysdeps/ieee754/flt-32/e_logf.c (verified at /lib64/libm.so.6+0x1086d0).
// SWAN 41.51 sites: swancom4.ftn:3663 (FAC3WW); swancom3.ftn:2411 (SWIND4).
// ---------------------------------------------------------------------------
template <uint64_t kMutantXor = 0ULL>
SWG_FN float logf_impl(float x) {
  using namespace detail;
  uint32_t ix = f32_to_u32(x);
  if (ix == 0x3f800000u) return 0.0f;

  if ((ix - 0x00800000u) > 0x7effffffu) {
    if ((ix << 1) == 0u) return u32_to_f32(0xff800000u);  // logf(+-0) = -Inf
    if (ix == 0x7f800000u) return x;                      // logf(+Inf) = +Inf
    if ((ix << 1) > 0xfeffffffu || (ix & 0x80000000u)) {
      // __logf_fma+0xe0 -> __math_invalidf(x): NaN preserves quieted payload; negative -> 0xffc00000.
      return x86_invalid_nan_f(ix);
    }
    // Positive subnormal: scale up by 2^23 and subtract 23 from exponent
    ix = f32_to_u32(mul_f(x, u32_to_f32(0x4b000000u)));
    ix -= (23u << 23);
  }

  const uint32_t tmp = ix - 0x3f330000u;
  const uint32_t i = (tmp >> 19) & 15u;
  const int32_t k = static_cast<int32_t>(tmp) >> 23;
  const uint32_t iz = ix - (tmp & 0xff800000u);

  const double invc = tables::logf_invc(i);
  const double logc = tables::logf_logc<kMutantXor>(i);
  const double ln2 = u64_to_f64(0x3fe62e42fefa39efULL);
  const double a0 = u64_to_f64(0xbfd00ea348b88334ULL);
  const double a1 = u64_to_f64(0x3fd5575b0be00b6aULL);
  const double a2 = u64_to_f64(0xbfdffffef20a4123ULL);

  const double z = static_cast<double>(u32_to_f32(iz));
  const double r = fma_d(z, invc, -1.0);
  const double y0 = fma_d(static_cast<double>(k), ln2, logc);

  const double r2 = mul_d(r, r);
  const double p0 = fma_d(a1, r, a2);
  const double p = fma_d(a0, r2, p0);
  const double y = fma_d(p, r2, add_d(r, y0));
  return d2f_rn(y);
}

SWG_FN float logf(float x) { return logf_impl<0ULL>(x); }

// ---------------------------------------------------------------------------
// sinf — glibc 2.44 __sinf_fma (Arm Optimized Routines, Payne-Hanek + FP64 FMA poly).
// Source: glibc 2.44 sysdeps/ieee754/flt-32/s_sinf.c (verified at /lib64/libm.so.6+0x10ec70).
// SWAN 41.51 dynamic site: swancom4.ftn:4310 (SWDCTA SIN(-BIPH)).
// ---------------------------------------------------------------------------
template <uint64_t kMutantXor = 0ULL>
SWG_FN float sinf_impl(float x) {
  using namespace detail;
  const uint32_t ux = f32_to_u32(x);
  const uint32_t abstop = (ux >> 20) & 0x7ffu;

  if (abstop <= 0x3f3u) {
    if (abstop <= 0x397u) {
      return x;  // |x| < 2^-12: exact identity (preserves +/-0.0f and subnormals)
    }
    const double xd = static_cast<double>(x);
    const double x2 = mul_d(xd, xd);
    const double s0 = u64_to_f64(0xbfc555545995a603ULL ^ kMutantXor);
    const double s1 = u64_to_f64(0x3f81107605230bc4ULL);
    const double s2 = u64_to_f64(0xbf2994eb3774cf24ULL);
    const double t = fma_d(s2, x2, s1);
    const double x3 = mul_d(x2, xd);
    const double x5 = mul_d(x3, x2);
    const double r0 = fma_d(s0, x3, xd);
    return d2f_rn(fma_d(t, x5, r0));
  }

  double y = 0.0;
  uint32_t q = 0;
  uint32_t odd = 0;

  if (abstop <= 0x42eu) {
    const double xd = static_cast<double>(x);
    const double inv_pio2_24 = u64_to_f64(0x41645f306dc9c883ULL);
    const double pio2 = u64_to_f64(0x3ff921fb54442d18ULL);
    int32_t n = static_cast<int32_t>(mul_d(inv_pio2_24, xd));
    n = (n + 0x800000) >> 24;
    y = fma_d(-static_cast<double>(n), pio2, xd);
    q = static_cast<uint32_t>(n);
    odd = q & 1u;
  } else {
    if (abstop > 0x7f7u) {
      // __sinf_fma+0x1f0 -> __math_invalidf(x): +-Inf -> 0xffc00000, NaN -> quiet(ux).
      return x86_invalid_nan_f(ux);
    }
    const uint32_t shift = (ux >> 23) & 7u;
    const uint32_t mant = ((ux & 0x7fffffu) | 0x800000u) << shift;
    const uint32_t idx = (ux >> 26) & 15u;
    const uint32_t sgn = ux >> 31;
    const uint64_t r8 = static_cast<uint64_t>(mant);
    const uint64_t lo = static_cast<uint64_t>(tables::inv_pio4(idx + 8u)) * r8;
    const uint32_t hi = tables::inv_pio4(idx) * mant;
    const uint64_t mid = static_cast<uint64_t>(tables::inv_pio4(idx + 4u)) * r8;
    const uint64_t prod = ((lo >> 32) | (static_cast<uint64_t>(hi) << 32)) + mid;
    const uint64_t r_round = prod + 0x2000000000000000ULL;
    const uint32_t n = static_cast<uint32_t>(r_round >> 62);
    const int64_t rem = static_cast<int64_t>(prod - (r_round & 0xc000000000000000ULL));
    y = mul_d(static_cast<double>(rem), u64_to_f64(0x3c1921fb54442d18ULL));
    q = n + sgn;
    odd = n & 1u;
  }

  const double y2 = mul_d(y, y);
  if (odd == 0u) {
    const double sy = mul_d(u64_to_f64(tables::sinf_qsign(q & 3u)), y);
    const double s0 = u64_to_f64(0xbfc555545995a603ULL ^ kMutantXor);
    const double s1 = u64_to_f64(0x3f81107605230bc4ULL);
    const double s2 = u64_to_f64(0xbf2994eb3774cf24ULL);
    const double t = fma_d(s2, y2, s1);
    const double y3 = mul_d(sy, y2);
    const double y5 = mul_d(y3, y2);
    const double r0 = fma_d(s0, y3, sy);
    return d2f_rn(fma_d(t, y5, r0));
  } else {
    const uint64_t flip = (q & 2u) ? 0x8000000000000000ULL : 0ULL;
    const double c0 = u64_to_f64(0x3ff0000000000000ULL ^ flip);
    const double c1 = u64_to_f64((0xbfdffffffd0c621cULL ^ kMutantXor) ^ flip);
    const double c2 = u64_to_f64(0x3fa55553e1068f19ULL ^ flip);
    const double c3 = u64_to_f64(0xbf56c087e89a359dULL ^ flip);
    const double c4 = u64_to_f64(0x3ef99343027bf8c3ULL ^ flip);
    const double y4 = mul_d(y2, y2);
    const double y6 = mul_d(y4, y2);
    const double t0 = fma_d(c4, y2, c3);
    const double p0 = fma_d(c1, y2, c0);
    const double p1 = fma_d(c2, y4, p0);
    return d2f_rn(fma_d(t0, y6, p1));
  }
}

SWG_FN float sinf(float x) { return sinf_impl<0ULL>(x); }

// ---------------------------------------------------------------------------
// powf — glibc 2.44 __powf_fma (Arm Optimized Routines, 16-entry log2 + 32-entry exp2, FP64 FMAs).
// Source: glibc 2.44 sysdeps/ieee754/flt-32/e_powf.c (verified at /lib64/libm.so.6+0x108df0).
// SWAN 41.51 dynamic sites: swancom2.ftn:2558,2587,2591 (SWCAP); swancom4.ftn:4317 (SWDCTA).
// ---------------------------------------------------------------------------
namespace detail_powf {

SWG_FN int checkint(uint32_t iy) {
  const uint32_t e = (iy >> 23) & 0xffu;
  if (e < 0x7fu) return 0;
  if (e > 0x7fu + 23u) return 2;
  const uint32_t bit = 1u << ((0x7fu + 23u) - e);
  if (iy & (bit - 1u)) return 0;
  return (iy & bit) ? 1 : 2;
}

SWG_FN bool zeroinfnan(uint32_t ix) {
  return (2u * ix - 1u) >= (2u * 0x7f800000u - 1u);
}

template <uint64_t kMutantXor = 0ULL>
SWG_FN double log2_inline(uint32_t ix) {
  using namespace detail;
  const uint32_t tmp = ix - 0x3f330000u;
  const uint32_t i = (tmp >> 19) & 15u;
  const int32_t k = static_cast<int32_t>(tmp) >> 23;
  const uint32_t iz = ix - (tmp & 0xff800000u);

  const double invc = tables::logf_invc(i);
  const double logc = tables::powf_log2c<kMutantXor>(i);
  const double a0 = u64_to_f64(0x3fd27616c9496e0bULL);
  const double a1 = u64_to_f64(0xbfd71969a075c67aULL);
  const double a2 = u64_to_f64(0x3fdec70a6ca7baddULL);
  const double a3 = u64_to_f64(0xbfe7154748bef6c8ULL);
  const double a4 = u64_to_f64(0x3ff71547652ab82bULL);

  const double z = static_cast<double>(u32_to_f32(iz));
  const double r = fma_d(z, invc, -1.0);
  const double y0 = add_d(static_cast<double>(k), logc);

  const double r2 = mul_d(r, r);
  const double r4 = mul_d(r2, r2);
  const double p01 = fma_d(a0, r, a1);
  const double p23 = fma_d(a2, r, a3);
  const double y1 = fma_d(a4, r, y0);
  const double y2 = fma_d(p23, r2, y1);
  return fma_d(p01, r4, y2);
}

SWG_FN float exp2_inline(double xd, uint64_t sign_bias) {
  using namespace detail;
  const uint64_t top17 = f64_to_u64(xd) >> 47;
  if ((top17 & 0xffffu) > 0x80beu) {
    // Check overflow / underflow bounds (exact thresholds from __powf_fma at 0x108f80..0x109004)
    if (xd <= -150.0) {
      const float f = u32_to_f32(0x10000000u);
      return mul_f(sign_bias ? -f : f, f);
    }
    if (xd < -149.0) {
      const float f = u32_to_f32(0x1a200000u);
      return mul_f(sign_bias ? -f : f, f);
    }
    const double oflow_hi = u64_to_f64(0x405fffffffd1d571ULL);
    const double oflow_lo = u64_to_f64(0x405fffffffa3aae2ULL);
    const double oflow_eq = u64_to_f64(0x405fffffffa3aae3ULL);
    if (xd > oflow_lo) {
      if (xd > oflow_hi) {
        return sign_bias ? u32_to_f32(0xff800000u) : u32_to_f32(0x7f800000u);
      }
      if (xd == oflow_eq) {
        return sign_bias ? u32_to_f32(0xff7fffffu) : u32_to_f32(0x7f7fffffu);
      }
      // In round-to-nearest-even: 1.0f + 0x1p-25f == 1.0f -> returns +/-FLT_MAX
      const float eps = u32_to_f32(0x33000000u);
      if (sign_bias) {
        if (sub_f(-1.0f, eps) == -1.0f) return u32_to_f32(0xff7fffffu);
        return u32_to_f32(0xff800000u);
      } else {
        if (add_f(1.0f, eps) == 1.0f) return u32_to_f32(0x7f7fffffu);
        return u32_to_f32(0x7f800000u);
      }
    }
  }

  const double shift = u64_to_f64(0x42e8000000000000ULL);  // 1.5 * 2^(52-5) = 1.5 * 2^47
  const double c0 = u64_to_f64(0x3fac6af84b912394ULL);
  const double c1 = u64_to_f64(0x3fcebfce50fac4f3ULL);
  const double c2 = u64_to_f64(0x3fe62e42ff0c52d6ULL);

  const double kd = add_d(xd, shift);
  const uint64_t ki = f64_to_u64(kd);
  const double kd_sub = sub_d(kd, shift);
  const double r = sub_d(xd, kd_sub);

  const uint64_t t = tables::exp2f_tab(static_cast<uint32_t>(ki & 31u)) + ((ki + sign_bias) << 47);
  const double s = u64_to_f64(t);

  const double r2 = mul_d(r, r);
  const double y0 = fma_d(c0, r, c1);
  const double y1 = fma_d(c2, r, 1.0);
  const double y = fma_d(y0, r2, y1);
  return d2f_rn(mul_d(s, y));
}

}  // namespace detail_powf

template <uint64_t kMutantXor = 0ULL>
SWG_FN float powf_impl(float x, float y) {
  using namespace detail;
  using namespace detail_powf;

  uint32_t ix = f32_to_u32(x);
  const uint32_t iy = f32_to_u32(y);
  uint64_t sign_bias = 0;

  if ((ix - 0x00800000u) > 0x7effffffu || zeroinfnan(iy)) {
    // Special cases matching glibc 2.44 __powf_fma (+0x108f30..+0x1091ab) exact raw bits.
    if (zeroinfnan(iy)) {
      if ((2u * iy) == 0u) {
        // y == +-0: powf(sNaN, 0) = quiet(x), else 1.0f
        if (((ix ^ 0x00400000u) << 1) > 0xff800000u) return x86_nan_prop_f(ix, iy);
        return 1.0f;
      }
      if (ix == 0x3f800000u) {
        // x == 1.0f: powf(1, sNaN) = quiet(y), else 1.0f
        if (((iy ^ 0x00400000u) << 1) > 0xff800000u) return x86_nan_prop_f(ix, iy);
        return 1.0f;
      }
      if ((2u * ix) > 0xff000000u || (2u * iy) > 0xff000000u) {
        // __powf_fma+0x235: vaddss %xmm1, %xmm0, %xmm0 -> quiet(x) if x is NaN, else quiet(y).
        return x86_nan_prop_f(ix, iy);
      }
      if ((2u * ix) == 0x7f000000u) {
        return 1.0f;  // powf(-1, +-Inf) = 1.0f
      }
      if (((2u * ix) < 0x7f000000u) == ((iy & 0x80000000u) == 0u)) {
        return 0.0f;  // |x| < 1 && y == +Inf, or |x| > 1 && y == -Inf
      }
      return mul_f(y, y);  // +Inf
    }
    if (zeroinfnan(ix)) {
      if (is_nan_u32(ix)) {
        // __powf_fma+0x2b8..+0x2ff: vmulss x,x -> quiet(ix); if sign(ix) && checkint(iy)==1,
        // vxorps 0x80000000 flips the NaN sign bit; vdivss 1/x2 preserves the NaN bits.
        uint32_t x2_u = quiet_nan_u32(ix);
        if ((ix & 0x80000000u) && checkint(iy) == 1) {
          x2_u ^= 0x80000000u;
        }
        return u32_to_f32(x2_u);
      }
      float x2 = mul_f(x, x);
      if ((ix & 0x80000000u) && checkint(iy) == 1) {
        x2 = u32_to_f32(f32_to_u32(x2) ^ 0x80000000u);
      }
      if (iy & 0x80000000u) {
        return div_f(1.0f, x2);
      }
      return x2;
    }
    // x is negative or subnormal
    if (ix & 0x80000000u) {
      const int yint = checkint(iy);
      if (yint == 0) {
        // __powf_fma+0x288 -> __math_invalidf(x): finite negative x -> 0xffc00000.
        return x86_invalid_nan_f(ix);
      }
      if (yint == 1) {
        sign_bias = 0x10000ULL;
      }
      ix &= 0x7fffffffu;
    }
    if (ix < 0x00800000u) {
      // Positive subnormal base
      ix = f32_to_u32(mul_f(x, u32_to_f32(0x4b000000u))) & 0x7fffffffu;
      ix -= (23u << 23);
    }
  }

  const double logx = log2_inline<kMutantXor>(ix);
  const double ylogx = mul_d(static_cast<double>(y), logx);
  return exp2_inline(ylogx, sign_bias);
}

SWG_FN float powf(float x, float y) { return powf_impl<0ULL>(x, y); }

// ---------------------------------------------------------------------------
// powi — exact binary exponentiation matching libgcc __powisf2 / __powidf2.
// Source: libgcc/libgcc2.c (__powisf2 / __powidf2).
// ---------------------------------------------------------------------------
SWG_FN float powi(float x, int m) {
  using namespace detail;
  const uint32_t ux = f32_to_u32(x);
  if (m == 0) return 1.0f;
  if (m == 1) return x;
  if (is_nan_u32(ux)) return u32_to_f32(quiet_nan_u32(ux));
  unsigned int n = m < 0 ? -static_cast<unsigned int>(m) : static_cast<unsigned int>(m);
  float y = (n % 2u) ? x : 1.0f;
  while (n >>= 1) {
    x = mul_f(x, x);
    if (n % 2u) y = mul_f(y, x);
  }
  return m < 0 ? div_f(1.0f, y) : y;
}

SWG_FN double powi(double x, int m) {
  using namespace detail;
  const uint64_t ux = f64_to_u64(x);
  if (m == 0) return 1.0;
  if (m == 1) return x;
  if (is_nan_u64(ux)) return u64_to_f64(quiet_nan_u64(ux));
  unsigned int n = m < 0 ? -static_cast<unsigned int>(m) : static_cast<unsigned int>(m);
  double y = (n % 2u) ? x : 1.0;
  while (n >>= 1) {
    x = mul_d(x, x);
    if (n % 2u) y = mul_d(y, x);
  }
  return m < 0 ? div_d(1.0, y) : y;
}

}  // namespace strict
}  // namespace math
}  // namespace swg
