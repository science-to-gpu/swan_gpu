// SBOT bottom friction CFBOT of IBOT = 2 (Collins) and IBOT = 3 (Madsen) with VARFR, single-source CPU/CUDA point code
// (lane m3-varcf-b1 host port, made single-source by lane m3-varcf-b2).
//
//   SWAN 41.51 swancom2.ftn:334-386 SBOT
//     :341-347 IBOT=2  CFW = FRCOEF(KCGRD(1)) (VARFR) | PBOT(2);   CFBOT = CFW * UBOT(KCGRD(1)) / GRAV
//     :353-358 IBOT=3  AKN = FRCOEF(KCGRD(1)) (VARFR) | PBOT(5);   IF (.NOT. AKN.NE.0.) AKN = 0.001
//     :363-382         IF (ABRBOT/AKN > 1.57) XDUM = PBOT(4) + LOG10(ABRBOT/AKN); ADUM = 0.3; DO J = 1, 50
//                      { CDUM = ADUM; DDUM = (ADUM + LOG10(ADUM) - XDUM) / (1. + (1./ADUM)); ADUM = ADUM - DDUM;
//                      IF (ABS(CDUM - ADUM) < 1.E-4) EXIT }; FW = 1. / (16. * ADUM**2)   ELSE FW = 0.3
//     :383             CFBOT = UBOT(KCGRD(1)) * FW / (SQRT(2.) * GRAV)
//   UBOT / ABRBOT are the SINTGRL values of the same task (swancom1.ftn:5795-5796 defaults 0 / 0.001, :5893-5894).
//   The per-(point, IS) factor (SPCSIG/SINH(KD))**2 is the depth-epoch SBOT table (m1pos_case.cpp); FACB = CFBOT * factor
//   (swancom2.ftn:518-520) is formed in the SOURCE bins.
//
// REAL*4 in the oracle's operation order. LOG10 of a REAL*4 is the libm log10f the serial oracle calls (glibc 2.44 on
// dev-host), which is CORRECTLY ROUNDED: [M] all 2^31 non-negative finite floats equal (float)log10l(x) (lane
// m3-varcf-b2). m1_log10f below reproduces it bit for bit on CPU and CUDA: a binary64 evaluation (fdlibm e_log.c
// reduction and Lg1..Lg7 kernel, fdlibm e_log10.c log10(2) hi/lo split, every operation an explicit non-contracted
// IEEE op from math/bits.h, so CPU and device produce the same double), rounded once to binary32, plus the table of
// the inputs whose binary64 value lies on the wrong side of a binary32 rounding boundary. The table is derived and the
// whole function is proven by an exhaustive comparison over all 2^32 inputs against the host libm on CPU and on the
// device (tests/m1pos/m1pos_unit.cpp --log10f-exhaustive; ctest runs a strided subset plus every table entry).
// Special inputs follow glibc on x86-64: log10f(+-0) = -Inf, log10f(+Inf) = +Inf, NaN -> quiet(x) payload kept,
// negative (incl. -Inf) -> +qNaN 0x7fc00000 ([M] exhaustive).
//
// The Newton loop runs at most 50 steps (no allocation, no I/O); a non-converged loop keeps ADUM exactly as the oracle
// does (it only WRITEs a warning) and is counted (kM1CntSbotNoConv). On CUDA the evaluation lives in a __noinline__
// function (cold: once per wet task in the SINTGRL lead) so the hot kernels keep their register allocation.
#pragma once
#include <cstdint>

#include "core/fn.h"
#include "math/bits.h"

namespace swg {
namespace phys {

namespace sbot23 {

// Inputs (binary32 bits, ascending) whose binary64 evaluation rounds to the wrong binary32 neighbour, and the correctly
// rounded result bits (glibc 2.44 log10f). Derived exhaustively (2^32 inputs) by tests/m1pos/m1pos_unit.cpp.
#define SWG_M1_LOG10F_EXC_IN_INIT {0x0efeee7au}
#define SWG_M1_LOG10F_EXC_OUT_INIT {0xc1e99d23u}
constexpr int32_t kLog10fExcN = 1;

inline constexpr uint32_t kLog10fExcInHost[kLog10fExcN > 0 ? kLog10fExcN : 1] = SWG_M1_LOG10F_EXC_IN_INIT;
inline constexpr uint32_t kLog10fExcOutHost[kLog10fExcN > 0 ? kLog10fExcN : 1] = SWG_M1_LOG10F_EXC_OUT_INIT;
#if defined(__CUDACC__)
static __constant__ const uint32_t kLog10fExcInDev[kLog10fExcN > 0 ? kLog10fExcN : 1] = SWG_M1_LOG10F_EXC_IN_INIT;
static __constant__ const uint32_t kLog10fExcOutDev[kLog10fExcN > 0 ? kLog10fExcN : 1] = SWG_M1_LOG10F_EXC_OUT_INIT;
#endif
#undef SWG_M1_LOG10F_EXC_IN_INIT
#undef SWG_M1_LOG10F_EXC_OUT_INIT

SWG_FN uint32_t log10f_exc_in(int32_t i) {
#if defined(__CUDA_ARCH__)
  return kLog10fExcInDev[i];
#else
  return kLog10fExcInHost[i];
#endif
}
SWG_FN uint32_t log10f_exc_out(int32_t i) {
#if defined(__CUDA_ARCH__)
  return kLog10fExcOutDev[i];
#else
  return kLog10fExcOutHost[i];
#endif
}

// binary64 log10 of a positive normal binary32 given by its bits (no table correction).
// kadj: exponent offset of a scaled subnormal input (-23).
SWG_FN double log10_d_of_f32(uint32_t ix, int32_t kadj) {
  using namespace math::detail;
  // fdlibm e_log.c: x = 2^k * z, z in [sqrt(2)/2, sqrt(2)), f = z - 1 (exact), s = f / (2 + f)
  const uint32_t tmp = ix - 0x3f3504f3u;
  const int32_t k = (static_cast<int32_t>(tmp) >> 23) + kadj;
  const uint32_t iz = ix - (tmp & 0xff800000u);
  const double z = static_cast<double>(u32_to_f32(iz));
  const double f = sub_d(z, 1.0);
  const double lg1 = u64_to_f64(0x3fe5555555555593ULL), lg2 = u64_to_f64(0x3fd999999997fa04ULL);
  const double lg3 = u64_to_f64(0x3fd2492494229359ULL), lg4 = u64_to_f64(0x3fcc71c51d8e78afULL);
  const double lg5 = u64_to_f64(0x3fc7466496cb03deULL), lg6 = u64_to_f64(0x3fc39a09d078c69fULL);
  const double lg7 = u64_to_f64(0x3fc2f112df3e5244ULL);
  const double hfsq = mul_d(mul_d(0.5, f), f);
  const double s = div_d(f, add_d(2.0, f));
  const double zz = mul_d(s, s);
  const double w = mul_d(zz, zz);
  const double t1 = mul_d(w, add_d(lg2, mul_d(w, add_d(lg4, mul_d(w, lg6)))));
  const double t2 = mul_d(zz, add_d(lg1, mul_d(w, add_d(lg3, mul_d(w, add_d(lg5, mul_d(w, lg7)))))));
  const double r = add_d(t2, t1);
  const double lnz = sub_d(f, sub_d(hfsq, mul_d(s, add_d(hfsq, r))));
  // fdlibm e_log10.c: log10(x) = k*log10_2hi + (k*log10_2lo + ivln10*log(z)); k*log10_2hi is exact
  const double ivln10 = u64_to_f64(0x3fdbcb7b1526e50eULL);
  const double log10_2hi = u64_to_f64(0x3fd34413509f6000ULL);
  const double log10_2lo = u64_to_f64(0x3d59fef311f12b36ULL);
  const double kd = static_cast<double>(k);
  return add_d(mul_d(kd, log10_2hi), add_d(mul_d(kd, log10_2lo), mul_d(lnz, ivln10)));
}

// log10f without the hard-case table (exposed for the exhaustive derivation in m1pos_unit).
SWG_FN float log10f_raw(float x, bool* special) {
  using namespace math::detail;
  uint32_t ix = f32_to_u32(x);
  *special = false;
  if ((ix - 0x00800000u) > 0x7effffffu) {
    *special = true;
    if ((ix << 1) == 0u) return u32_to_f32(0xff800000u);                                   // +-0 -> -Inf
    if (ix == 0x7f800000u) return x;                                                        // +Inf
    if ((ix << 1) > 0xff000000u) return u32_to_f32(quiet_nan_u32(ix));                      // NaN: quiet(x)
    if (ix & 0x80000000u) return u32_to_f32(0x7fc00000u);                                   // negative, -Inf
    *special = false;
    ix = f32_to_u32(mul_f(x, u32_to_f32(0x4b000000u)));  // positive subnormal: x * 2^23 (exact)
    return d2f_rn(log10_d_of_f32(ix, -23));
  }
  return d2f_rn(log10_d_of_f32(ix, 0));
}

}  // namespace sbot23

// Correctly rounded binary32 log10 == glibc 2.44 log10f (see header comment).
SWG_FN float m1_log10f(float x) {
  bool special = false;
  const float r = sbot23::log10f_raw(x, &special);
  if (special || sbot23::kLog10fExcN == 0) return r;
  const uint32_t ix = math::detail::f32_to_u32(x);
  int32_t lo = 0, hi = sbot23::kLog10fExcN - 1;
  while (lo <= hi) {
    const int32_t mid = (lo + hi) >> 1;
    const uint32_t v = sbot23::log10f_exc_in(mid);
    if (v == ix) return math::detail::u32_to_f32(sbot23::log10f_exc_out(mid));
    if (v < ix) lo = mid + 1; else hi = mid - 1;
  }
  return r;
}

struct M1SbotCf {
  real cfbot;
  int32_t arm;  // 0 Collins, 1 Madsen Newton-Raphson, 2 Madsen FW = 0.3
  bool akn_default;
  bool noconv;
};

// SWAN 41.51 swancom2.ftn:334-386 (see header). frc = FRCOEF(KCGRD(1)) with VARFR, else PBOT(2) (IBOT 2) / PBOT(5) (IBOT 3).
SWG_FN M1SbotCf m1_sbot_cfbot(int32_t ibot, real frc, real pbot4, real ubot, real abrbot, real grav) {
  using namespace math::detail;
  M1SbotCf r{real(0), 0, false, false};
  if (ibot == 2) {
    r.cfbot = div_f(mul_f(frc, ubot), grav);  // swancom2.ftn:347
    return r;
  }
  real akn = frc;
  if (!(akn != real(0))) {  // swancom2.ftn:358 (a NaN AKN stays NaN, as in the oracle)
    akn = real(0.001f);
    r.akn_default = true;
  }
  real fw;
  if (div_f(abrbot, akn) > real(1.57f)) {  // swancom2.ftn:363
    const real xdum = add_f(pbot4, m1_log10f(div_f(abrbot, akn)));
    real adum = real(0.3f);
    bool conv = false;
    for (int32_t j = 1; j <= 50; ++j) {  // swancom2.ftn:370-377 DO 28
      const real cdum = adum;
      const real ddum = div_f(sub_f(add_f(adum, m1_log10f(adum)), xdum), add_f(real(1), div_f(real(1), adum)));
      adum = sub_f(adum, ddum);
      const real dd = sub_f(cdum, adum);
      if ((dd < real(0) ? -dd : dd) < real(1.e-4f)) {
        conv = true;
        break;
      }
    }
    r.noconv = !conv;
    fw = div_f(real(1), mul_f(real(16), mul_f(adum, adum)));  // swancom2.ftn:380
    r.arm = 1;
  } else {
    fw = real(0.3f);  // swancom2.ftn:382
    r.arm = 2;
  }
  // swancom2.ftn:384; SQRT(2.) = 0x3fb504f3 (correctly rounded, folded by gfortran)
  r.cfbot = div_f(mul_f(ubot, fw), mul_f(u32_to_f32(0x3fb504f3u), grav));
  return r;
}

// Packed form for the device call sites: CFBOT bits in [31:0], arm in [33:32], akn_default [34], noconv [35]. On CUDA a
// __noinline__ function returning one 64-bit value (register pair, no stack frame) keeps the cold Newton loop and the
// binary64 log10 out of the hot kernels' register allocation.
#if defined(__CUDACC__)
#define SWG_M1_SBOT_COLD __host__ __device__ inline __noinline__
#else
#define SWG_M1_SBOT_COLD inline
#endif
SWG_M1_SBOT_COLD uint64_t m1_sbot_cfbot_packed(int32_t ibot, real frc, real pbot4, real ubot, real abrbot, real grav) {
  const M1SbotCf r = m1_sbot_cfbot(ibot, frc, pbot4, ubot, abrbot, grav);
  return static_cast<uint64_t>(math::detail::f32_to_u32(r.cfbot)) | (static_cast<uint64_t>(r.arm & 3) << 32) |
         (r.akn_default ? (1ull << 34) : 0ull) | (r.noconv ? (1ull << 35) : 0ull);
}
SWG_FN M1SbotCf m1_sbot_unpack(uint64_t p) {
  M1SbotCf r;
  r.cfbot = math::detail::u32_to_f32(static_cast<uint32_t>(p & 0xffffffffull));
  r.arm = static_cast<int32_t>((p >> 32) & 3ull);
  r.akn_default = ((p >> 34) & 1ull) != 0ull;
  r.noconv = ((p >> 35) & 1ull) != 0ull;
  return r;
}

}  // namespace phys
}  // namespace swg
