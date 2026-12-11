// Bit-exact single-source CPU/CUDA libm routines used by SWAN 41.51 SwanQCM.o (lane stage2-qcm-gen4, M-S2D).
//
// SwanQCM.o (pinned serial oracle bbd80445, gfortran 14.3 -O, x86-64 baseline: no FMA contraction) calls the
// glibc 2.44 entry points cosf, sinhf, atan2f, logf, tanhf, sinf (objdump: `nm SwanQCM.o | grep " U "`).
// logf/tanhf/sinf already live in math/strict.h (lane m1b-math). This header adds the three missing ones:
//
//   - cosf  : glibc 2.44 sysdeps/ieee754/flt-32/s_cosf.c + s_sincosf.h + sincosf_poly.h (Arm Optimized
//             Routines, IFUNC-resolved to __cosf_fma on AVX2+FMA hosts). Same reduction/poly as strict::sinf
//             (shared __sincosf_table / __inv_pio4 tables, FMA pattern of __sinf_fma), quadrant parity flipped.
//             SWAN 41.51 sites: SwanQCM.ftn90:3449,3451,3459,3461 (tukeywin), SwanQCM.ftn90:357-440 (SWQCINIT).
//   - sinhf : glibc 2.44 sysdeps/ieee754/flt-32/e_sinhf.c (CORE-MATH, correctly rounded) + e_sincoshf_data.c.
//             SWAN 41.51 sites: SwanQCM.ftn90:878 (SWQCDFT), 1543 (SWQCWIG), 2551 (SWQCSURF).
//   - atan2f: glibc 2.44 sysdeps/ieee754/flt-32/e_atan2f.c (CORE-MATH, correctly rounded).
//             SWAN 41.51 sites: SwanQCM.ftn90:1541 (SWQCWIG), 2549 (SWQCSURF).
//
// sinhf and atan2f are correctly rounded in glibc 2.44, so the unique RN result is reproduced by any correct
// evaluation; the C sources are transcribed operation by operation with explicit-rounding primitives
// (math/bits.h: never contracted under --fmad=true or -ffp-contract=fast) and verified exhaustively (sinhf,
// cosf: all 2^32 inputs) or on dense random/structured sets (atan2f) against /lib64/libm.so.6 by
// tests/qcm/test_qcm_math.cpp, and CUDA vs CPU on the device.
// No allocation, I/O, exceptions, virtuals, STL, mutable globals or static locals in device code.
#pragma once
#include <cstdint>

#include "core/fn.h"
#include "math/bits.h"
#include "math/strict.h"

namespace swg {
namespace phys {
namespace qcm {
namespace mathq {

namespace tables {

// glibc 2.44 sysdeps/ieee754/flt-32/e_sincoshf_data.c __sincoshf_tb (2^(i/32)/2, 32 entries).
#define SWG_QCM_SINHF_TB_INIT {                                                                          \
    0x3fe0000000000000ULL, 0x3fe059b0d3158574ULL, 0x3fe0b5586cf9890fULL, 0x3fe11301d0125b51ULL,        \
    0x3fe172b83c7d517bULL, 0x3fe1d4873168b9aaULL, 0x3fe2387a6e756238ULL, 0x3fe29e9df51fdee1ULL,        \
    0x3fe306fe0a31b715ULL, 0x3fe371a7373aa9cbULL, 0x3fe3dea64c123422ULL, 0x3fe44e086061892dULL,        \
    0x3fe4bfdad5362a27ULL, 0x3fe5342b569d4f82ULL, 0x3fe5ab07dd485429ULL, 0x3fe6247eb03a5585ULL,        \
    0x3fe6a09e667f3bcdULL, 0x3fe71f75e8ec5f74ULL, 0x3fe7a11473eb0187ULL, 0x3fe82589994cce13ULL,        \
    0x3fe8ace5422aa0dbULL, 0x3fe93737b0cdc5e5ULL, 0x3fe9c49182a3f090ULL, 0x3fea5503b23e255dULL,        \
    0x3feae89f995ad3adULL, 0x3feb7f76f2fb5e47ULL, 0x3fec199bdd85529cULL, 0x3fecb720dcef9069ULL,        \
    0x3fed5818dcfba487ULL, 0x3fedfc97337b9b5fULL, 0x3feea4afa2a490daULL, 0x3fef50765b6e4540ULL         \
  }

// glibc 2.44 e_atan2f.c accurate-path polynomial c[32][2] (hi, lo pairs, row major).
#define SWG_QCM_ATAN2F_C_INIT {                                                                          \
     0x1p+0,                -0x1.8c1dac5492248p-87, -0x1.5555555555555p-2,  -0x1.55553bf3a2abep-56,        \
     0x1.999999999999ap-3,  -0x1.99deed1ec9071p-57, -0x1.2492492492492p-3,  -0x1.fd99c8d18269ap-58,        \
     0x1.c71c71c71c717p-4,  -0x1.651eee4c4d9dp-61,  -0x1.745d1745d1649p-4,  -0x1.632683d6c44a6p-58,        \
     0x1.3b13b13b11c63p-4,   0x1.bf69c1f8af41dp-58, -0x1.11111110e6338p-4,   0x1.3c3e431e8bb68p-61,        \
     0x1.e1e1e1dc45c4ap-5,  -0x1.be2db05c77bbfp-59, -0x1.af286b8164b4fp-5,   0x1.a4673491f0942p-61,        \
     0x1.86185e9ad4846p-5,   0x1.e12e32d79fceep-59, -0x1.642c6d5161faep-5,   0x1.3ce76c1ca03fp-59,         \
     0x1.47ad6f277e5bfp-5,  -0x1.abd8d85bdb714p-60, -0x1.2f64a2ee8896dp-5,   0x1.ef87d4b615323p-61,        \
     0x1.1a6a2b31741b5p-5,   0x1.a5d9d973547eep-62, -0x1.07fbdad65e0a6p-5,  -0x1.65ac07f5d35f4p-61,        \
     0x1.ee9932a9a5f8bp-6,   0x1.f8b9623f6f55ap-61, -0x1.ce8b5b9584dc6p-6,   0x1.fe5af96e8ea2dp-61,        \
     0x1.ac9cb288087b7p-6,  -0x1.450cdfceaf5cap-60, -0x1.84b025351f3e6p-6,   0x1.579561b0d73dap-61,        \
     0x1.52f5b8ecdd52bp-6,   0x1.036bd2c6fba47p-60, -0x1.163a8c44909dcp-6,   0x1.18f735ffb9f16p-60,        \
     0x1.a400dce3eea6fp-7,  -0x1.c90569c0c1b5cp-61, -0x1.1caa78ae6db3ap-7,  -0x1.4c60f8161ea09p-61,        \
     0x1.52672453c0731p-8,   0x1.834efb598c338p-62, -0x1.5850c5be137cfp-9,  -0x1.445fc150ca7f5p-63,        \
     0x1.23eb98d22e1cap-10, -0x1.388fbaf1d783p-64,  -0x1.8f4e974a40741p-12,  0x1.271198a97da34p-66,        \
     0x1.a5cf2e9cf76e5p-14, -0x1.887eb4a63b665p-68, -0x1.420c270719e32p-16,  0x1.efd595b27888bp-71,        \
     0x1.3ba2d69b51677p-19, -0x1.4fb06829cdfc7p-73, -0x1.29b7e6f676385p-23, -0x1.a783b6de718fbp-77         \
  }

inline constexpr uint64_t kSinhfTbHost[32] = SWG_QCM_SINHF_TB_INIT;
inline constexpr double kAtan2fCHost[64] = SWG_QCM_ATAN2F_C_INIT;
#if defined(__CUDACC__)
static __constant__ const uint64_t kSinhfTbDev[32] = SWG_QCM_SINHF_TB_INIT;
static __constant__ const double kAtan2fCDev[64] = SWG_QCM_ATAN2F_C_INIT;
#endif
#undef SWG_QCM_SINHF_TB_INIT
#undef SWG_QCM_ATAN2F_C_INIT

SWG_FN uint64_t sinhf_tb(uint32_t i) {
#if defined(__CUDA_ARCH__)
  return kSinhfTbDev[i & 31u];
#else
  return kSinhfTbHost[i & 31u];
#endif
}

SWG_FN double atan2f_c(int32_t row, int32_t col) {
#if defined(__CUDA_ARCH__)
  return kAtan2fCDev[2 * row + col];
#else
  return kAtan2fCHost[2 * row + col];
#endif
}

}  // namespace tables

// ---------------------------------------------------------------------------------------------------------
// cosf — glibc 2.44 __cosf_fma (s_cosf.c). Small path |y| < pi/4: cosine polynomial of __sincosf_table[0];
// medium |y| < 120: reduce_fast (x - n*hpi contracted, as in __sinf_fma); large: reduce_large (Payne-Hanek).
// sinf_poly(x*s, x*x, p, n^1): the parity of the cosine is the sine's flipped (strict.h sinf: odd = n & 1).
// ---------------------------------------------------------------------------------------------------------
template <uint64_t kMutantXor = 0ULL>
SWG_FN float cosf_impl(float yin) {
  using namespace swg::math::detail;
  namespace st = swg::math::strict::tables;
  const uint32_t ux = f32_to_u32(yin);
  const uint32_t abstop = (ux >> 20) & 0x7ffu;

  const double c0b = u64_to_f64(0x3ff0000000000000ULL);
  const double c1b = u64_to_f64(0xbfdffffffd0c621cULL ^ kMutantXor);
  const double c2b = u64_to_f64(0x3fa55553e1068f19ULL);
  const double c3b = u64_to_f64(0xbf56c087e89a359dULL);
  const double c4b = u64_to_f64(0x3ef99343027bf8c3ULL);
  const double s1 = u64_to_f64(0xbfc555545995a603ULL);
  const double s2 = u64_to_f64(0x3f81107605230bc4ULL);
  const double s3 = u64_to_f64(0xbf2994eb3774cf24ULL);

  if (abstop <= 0x3f3u) {           // abstop12(y) < abstop12(pio4)
    if (abstop <= 0x397u) return 1.0f;  // |y| < 0x1p-12
    const double x = static_cast<double>(yin);
    const double x2 = mul_d(x, x);
    const double x4 = mul_d(x2, x2);
    const double cc2 = fma_d(c4b, x2, c3b);
    const double cc1 = fma_d(c1b, x2, c0b);
    const double x6 = mul_d(x4, x2);
    const double c = fma_d(c2b, x4, cc1);
    return d2f_rn(fma_d(cc2, x6, c));
  }

  double y = 0.0;
  uint32_t q = 0;
  uint32_t odd = 0;  // parity of sinf_poly's n = n ^ 1: 0 -> sine polynomial, 1 -> cosine polynomial
  if (abstop <= 0x42eu) {           // abstop12(y) < abstop12(120.0f)
    const double xd = static_cast<double>(yin);
    const double inv_pio2_24 = u64_to_f64(0x41645f306dc9c883ULL);
    const double pio2 = u64_to_f64(0x3ff921fb54442d18ULL);
    int32_t n = static_cast<int32_t>(mul_d(inv_pio2_24, xd));
    n = (n + 0x800000) >> 24;
    y = fma_d(-static_cast<double>(n), pio2, xd);
    q = static_cast<uint32_t>(n);
    odd = (q & 1u) ^ 1u;
  } else {
    if (abstop > 0x7f7u) return x86_invalid_nan_f(ux);  // __math_invalidf: +-Inf -> 0xffc00000, NaN -> quiet
    const uint32_t shift = (ux >> 23) & 7u;
    const uint32_t mant = ((ux & 0x7fffffu) | 0x800000u) << shift;
    const uint32_t idx = (ux >> 26) & 15u;
    const uint32_t sgn = ux >> 31;
    const uint64_t r8 = static_cast<uint64_t>(mant);
    const uint64_t lo = static_cast<uint64_t>(st::inv_pio4(idx + 8u)) * r8;
    const uint32_t hi = st::inv_pio4(idx) * mant;
    const uint64_t mid = static_cast<uint64_t>(st::inv_pio4(idx + 4u)) * r8;
    const uint64_t prod = ((lo >> 32) | (static_cast<uint64_t>(hi) << 32)) + mid;
    const uint64_t r_round = prod + 0x2000000000000000ULL;
    const uint32_t n = static_cast<uint32_t>(r_round >> 62);
    const int64_t rem = static_cast<int64_t>(prod - (r_round & 0xc000000000000000ULL));
    y = mul_d(static_cast<double>(rem), u64_to_f64(0x3c1921fb54442d18ULL));
    q = n + sgn;
    odd = (n & 1u) ^ 1u;
  }

  const double y2 = mul_d(y, y);
  if (odd == 0u) {
    const double sy = mul_d(u64_to_f64(st::sinf_qsign(q & 3u)), y);
    const double t = fma_d(s3, y2, s2);
    const double y3 = mul_d(sy, y2);
    const double y5 = mul_d(y3, y2);
    const double r0 = fma_d(s1, y3, sy);
    return d2f_rn(fma_d(t, y5, r0));
  }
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

SWG_FN float cosf(float x) { return cosf_impl<0ULL>(x); }

// ---------------------------------------------------------------------------------------------------------
// sinhf — glibc 2.44 e_sinhf.c (CORE-MATH, correctly rounded, Alexei Sibidanov).
// ---------------------------------------------------------------------------------------------------------
template <uint64_t kMutantXor = 0ULL>
SWG_FN float sinhf_impl(float x) {
  using namespace swg::math::detail;
  const double iln2 = 0x1.71547652b82fep+5;
  const double z = static_cast<double>(x);
  const uint32_t ux = f32_to_u32(x) << 1;
  if (ux > 0x8565a9f8u) {  // |x| >~ 89.4
    if (ux >= 0xff000000u) return add_f(x, x);                 // +-Inf, NaN (quietened)
    return (f32_to_u32(x) >> 31) ? -u32_to_f32(0x7f800000u) : u32_to_f32(0x7f800000u);  // __math_oflowf
  }
  if (ux < 0x7c000000u) {  // |x| < 0.125
    if (ux <= 0x74250bfeu) {  // |x| <= 0x1.250bfep-11
      if (ux < 0x66000000u) return fma_f(x, u32_to_f32(f32_to_u32(x) & 0x7fffffffu), x);  // |x| < 2^-24
      if (ux == 0x74250bfeu) {
        const float sgn = (f32_to_u32(x) >> 31) ? -1.0f : 1.0f;
        return add_f(mul_f(sgn, 0x1.250bfep-11f), mul_f(sgn, 0x1p-36f));
      }
      return add_f(mul_f(mul_f(x, 0x1.555556p-3f), mul_f(x, x)), x);
    }
    const double cp0 = 0x1.5555555555555p-3, cp1 = 0x1.11111111146e1p-7;
    const double cp2 = 0x1.a01a00930dda6p-13, cp3 = 0x1.71f92198aa6e9p-19;
    const double z2 = mul_d(z, z);
    const double z4 = mul_d(z2, z2);
    const double pa = add_d(cp0, mul_d(z2, cp1));
    const double pb = add_d(cp2, mul_d(z2, cp3));
    return d2f_rn(add_d(z, mul_d(mul_d(z2, z), add_d(pa, mul_d(z4, pb)))));
  }
  const double C0 = 1.0, C1 = 0x1.62e42fef4c4e7p-6, C2 = 0x1.ebfd1b232f475p-13, C3 = 0x1.c6b19384ecd93p-20;
  const double a = mul_d(iln2, z);
  const double ia = sub_d(add_d(a, 0x1.8p52), 0x1.8p52);  // roundeven_finite(a), |a| < 2^12
  double h = sub_d(a, ia);
  double h2 = mul_d(h, h);
  const int64_t jp = static_cast<int64_t>(f64_to_u64(add_d(ia, 0x1.8p52)));
  const int64_t jm = -jp;
  const double sp = u64_to_f64(tables::sinhf_tb(static_cast<uint32_t>(jp & 31)) +
                               (static_cast<uint64_t>(jp >> 5) << 52));
  const double sm = u64_to_f64(tables::sinhf_tb(static_cast<uint32_t>(jm & 31)) +
                               (static_cast<uint64_t>(jm >> 5) << 52));
  double te = add_d(C0, mul_d(h2, C2));
  double to = add_d(C1, mul_d(h2, C3));
  const double rp = mul_d(sp, add_d(te, mul_d(h, to)));
  const double rm = mul_d(sm, sub_d(te, mul_d(h, to)));
  double r = sub_d(rp, rm);
  float ub = d2f_rn(r);
  const float lb = d2f_rn(sub_d(r, mul_d(1.52e-10, r)));
  if (f32_to_u32(ub) != f32_to_u32(lb)) {
    const double iln2h = 0x1.7154765p+5;
    const double iln2l = 0x1.5c17f0bbbe88p-26;
    const double CH0 = 1.0, CH1 = 0x1.62e42fefa39efp-6, CH2 = 0x1.ebfbdff82c58fp-13,
                 CH3 = 0x1.c6b08d702e0edp-20, CH4 = 0x1.3b2ab6fb92e5ep-27, CH5 = 0x1.5d886e6d54203p-35,
                 CH6 = 0x1.430976b8ce6efp-43;
    h = add_d(sub_d(mul_d(iln2h, z), ia), mul_d(iln2l, z));
    h2 = mul_d(h, h);
    const double h4 = mul_d(h2, h2);
    te = add_d(add_d(CH0, mul_d(h2, CH2)), mul_d(h4, add_d(CH4, mul_d(h2, CH6))));
    to = add_d(CH1, mul_d(h2, add_d(CH3, mul_d(h2, CH5))));
    r = sub_d(mul_d(sp, add_d(te, mul_d(h, to))), mul_d(sm, sub_d(te, mul_d(h, to))));
    ub = d2f_rn(r);
  }
  return u32_to_f32(f32_to_u32(ub) ^ static_cast<uint32_t>(kMutantXor));
}

SWG_FN float sinhf(float x) { return sinhf_impl<0ULL>(x); }

// ---------------------------------------------------------------------------------------------------------
// atan2f — glibc 2.44 e_atan2f.c (CORE-MATH, correctly rounded, Paul Zimmermann et al.).
// ---------------------------------------------------------------------------------------------------------
namespace atan2_detail {

SWG_FN double fabs_d(double v) { return swg::math::detail::u64_to_f64(swg::math::detail::f64_to_u64(v) & 0x7fffffffffffffffULL); }

// muldd: (xh + xl) * (ch + cl) ~ return + *l  (e_atan2f.c muldd)
SWG_FN double muldd(double xh, double xl, double ch, double cl, double* l) {
  using namespace swg::math::detail;
  const double ahlh = mul_d(ch, xl);
  const double alhh = mul_d(cl, xh);
  const double ahhh = mul_d(ch, xh);
  double ahhl = fma_d(ch, xh, -ahhh);
  ahhl = add_d(ahhl, add_d(alhh, ahlh));
  const double chn = add_d(ahhh, ahhl);
  *l = add_d(sub_d(ahhh, chn), ahhl);
  return chn;
}

SWG_FN double polydd(double xh, double xl, int32_t n, double* l) {
  using namespace swg::math::detail;
  int32_t i = n - 1;
  double ch = tables::atan2f_c(i, 0);
  double cl = tables::atan2f_c(i, 1);
  while (--i >= 0) {
    ch = muldd(xh, xl, ch, cl, &cl);
    const double ci0 = tables::atan2f_c(i, 0);
    const double th = add_d(ch, ci0);
    const double tl = add_d(sub_d(ci0, th), ch);
    ch = th;
    cl = add_d(cl, add_d(tl, tables::atan2f_c(i, 1)));
  }
  *l = cl;
  return ch;
}

SWG_FN float atan2f_tiny(float y, float x) {
  using namespace swg::math::detail;
  const double dy = static_cast<double>(y);
  const double dx = static_cast<double>(x);
  const double z = div_d(dy, dx);
  double e = fma_d(-z, dx, dy);
  const double c = -0x1.5555555555555p-2;
  const double zz = mul_d(z, z);
  const double cz = mul_d(c, z);
  e = add_d(div_d(e, dx), mul_d(cz, zz));
  uint64_t t = f64_to_u64(z);
  if ((t & 0xfffffffULL) == 0ULL) {
    if (mul_d(z, e) > 0.0) t += 1ULL; else t -= 1ULL;
  }
  return d2f_rn(u64_to_f64(t));  // rf == 0 -> __math_uflowf(t >> 63) = signed zero of t: identical
}

// off[i] / offl[i] of e_atan2f.c: i = (uy>>31)*4 + (ux>>31)*2 + gt
SWG_FN double off_hi(uint32_t i) {
  const double pi = 0x1.921fb54442d18p+1, pi2 = 0x1.921fb54442d18p+0;
  switch (i & 7u) {
    case 0u: return 0.0;
    case 1u: return pi2;
    case 2u: return pi;
    case 3u: return pi2;
    case 4u: return -0.0;
    case 5u: return -pi2;
    case 6u: return -pi;
    default: return -pi2;
  }
}
SWG_FN double off_lo(uint32_t i) {
  const double pi2l = 0x1.1a62633145c07p-54;
  switch (i & 7u) {
    case 0u: return 0.0;
    case 1u: return pi2l;
    case 2u: return 2.0 * pi2l;
    case 3u: return pi2l;
    case 4u: return -0.0;
    case 5u: return -pi2l;
    case 6u: return -2.0 * pi2l;
    default: return -pi2l;
  }
}

}  // namespace atan2_detail

template <uint64_t kMutantXor = 0ULL>
SWG_FN float atan2f_impl(float y, float x) {
  using namespace swg::math::detail;
  using namespace atan2_detail;
  const double pi = 0x1.921fb54442d18p+1, pi2 = 0x1.921fb54442d18p+0;
  const uint32_t ux = f32_to_u32(x);
  const uint32_t uy = f32_to_u32(y);
  const uint32_t ax = ux & 0x7fffffffu;
  const uint32_t ay = uy & 0x7fffffffu;
  const double sgny = (uy >> 31) ? -1.0 : 1.0;
  if (ay >= (0xffu << 23) || ax >= (0xffu << 23)) {
    if (ay > (0xffu << 23)) return add_f(x, y);  // NaN (x86 addss propagation of x + y)
    if (ax > (0xffu << 23)) return add_f(x, y);
    const bool yinf = ay == (0xffu << 23);
    const bool xinf = ax == (0xffu << 23);
    if (yinf && xinf) {
      if (ux >> 31) return d2f_rn(mul_d(0x1.2d97c7f3321d2p+1, sgny));
      return d2f_rn(mul_d(0x1.921fb54442d18p-1, sgny));
    }
    if (xinf) {
      if (ux >> 31) return d2f_rn(mul_d(pi, sgny));
      return d2f_rn(mul_d(0.0, sgny));
    }
    if (yinf) return d2f_rn(mul_d(pi2, sgny));
  }
  if (ay == 0u) {
    if (ax == 0u) {
      const uint32_t i0 = (uy >> 31) * 4u + (ux >> 31) * 2u;
      if (ux >> 31) return d2f_rn(add_d(off_hi(i0), off_lo(i0)));
      return d2f_rn(off_hi(i0));
    }
    if (!(ux >> 31)) return d2f_rn(mul_d(0.0, sgny));
  }
  const uint32_t gt = ay > ax ? 1u : 0u;
  const uint32_t i = (uy >> 31) * 4u + (ux >> 31) * 2u + gt;
  const double zx = static_cast<double>(x);
  const double zy = static_cast<double>(y);
  const double mg = gt ? 1.0 : 0.0, mng = gt ? 0.0 : 1.0;
  double z = div_d(add_d(mul_d(mg, zx), mul_d(mng, zy)), add_d(mul_d(mg, zy), mul_d(mng, zx)));
  double r;
  const int32_t d = static_cast<int32_t>(ax) - static_cast<int32_t>(ay);
  if (d < (27 << 23) && d > (-(27 << 23))) {
    const double cn0c = 0x1p+0, cn1 = 0x1.40e0698f94c35p+1, cn2c = 0x1.248c5da347f0dp+1,
                 cn3 = 0x1.d873386572976p-1, cn4c = 0x1.46fa40b20f1dp-3, cn5 = 0x1.33f5e041eed0fp-7,
                 cn6c = 0x1.546bbf28667c5p-14;
    const double cd0c = 0x1p+0, cd1 = 0x1.6b8b143a3f6dap+1, cd2c = 0x1.8421201d18ed5p+1,
                 cd3 = 0x1.8221d086914ebp+0, cd4c = 0x1.670657e3a07bap-2, cd5 = 0x1.0f4951fd1e72dp-5,
                 cd6c = 0x1.b3874b8798286p-11;
    const double z2 = mul_d(z, z), z4 = mul_d(z2, z2), z8 = mul_d(z4, z4);
    double cn0 = add_d(cn0c, mul_d(z2, cn1));
    const double cn2 = add_d(cn2c, mul_d(z2, cn3));
    double cn4 = add_d(cn4c, mul_d(z2, cn5));
    const double cn6 = cn6c;
    cn0 = add_d(cn0, mul_d(z4, cn2));
    cn4 = add_d(cn4, mul_d(z4, cn6));
    cn0 = add_d(cn0, mul_d(z8, cn4));
    double cd0 = add_d(cd0c, mul_d(z2, cd1));
    const double cd2 = add_d(cd2c, mul_d(z2, cd3));
    double cd4 = add_d(cd4c, mul_d(z2, cd5));
    const double cd6 = cd6c;
    cd0 = add_d(cd0, mul_d(z4, cd2));
    cd4 = add_d(cd4, mul_d(z4, cd6));
    cd0 = add_d(cd0, mul_d(z8, cd4));
    r = div_d(cn0, cd0);
  } else {
    r = 1.0;
  }
  const double sg = gt ? -1.0 : 1.0;
  z = mul_d(z, sg);
  r = add_d(mul_d(z, r), off_hi(i));
  if (((f64_to_u64(r) + 8ULL) & 0xfffffffULL) <= 16ULL) {
    if (ay < ax && ((ax - ay) >> 23 >= 25u)) return atan2f_tiny(y, x);
    double zh, zl;
    if (gt == 0u) {
      zh = div_d(zy, zx);
      zl = div_d(fma_d(zh, -zx, zy), zx);
    } else {
      zh = div_d(zx, zy);
      zl = div_d(fma_d(zh, -zy, zx), zy);
    }
    double z2l;
    const double z2h = muldd(zh, zl, zh, zl, &z2l);
    double pl;
    double ph = polydd(z2h, z2l, 32, &pl);
    zh = mul_d(zh, sg);
    zl = mul_d(zl, sg);
    ph = muldd(zh, zl, ph, pl, &pl);
    const double sh = add_d(ph, off_hi(i));
    const double sl = add_d(add_d(add_d(sub_d(off_hi(i), sh), ph), pl), off_lo(i));
    const float rf = d2f_rn(sh);
    const double th = static_cast<double>(rf);
    const double dh = sub_d(sh, th);
    double tm = add_d(dh, sl);
    uint64_t tth = f64_to_u64(th);
    if (add_d(th, mul_d(th, 0x1p-60)) == sub_d(th, mul_d(th, 0x1p-60))) {
      tth &= 0x7ffULL << 52;
      tth -= 24ULL << 52;
      if (fabs_d(tm) > u64_to_f64(tth)) tm = mul_d(tm, 1.25); else tm = mul_d(tm, 0.75);
    }
    r = add_d(th, tm);
  }
  const float rf = d2f_rn(r);  // rf == 0 -> __math_uflowf(asuint(rf) >> 1): the same signed zero
  return u32_to_f32(f32_to_u32(rf) ^ static_cast<uint32_t>(kMutantXor));
}

SWG_FN float atan2f(float y, float x) { return atan2f_impl<0ULL>(y, x); }

}  // namespace mathq
}  // namespace qcm
}  // namespace phys
}  // namespace swg
