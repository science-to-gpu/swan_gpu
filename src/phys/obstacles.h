// Sub-grid obstacles (NUMOBS > 0): geometry crossing, transmission, reflection, and transport attenuation.
// Provenance:
//   SWAN 41.51 ocpmix.ftn:2070-2078        EQREAL             EPSILON/TINY float equality
//   SWAN 41.51 swanser.ftn:2485-2548       SWOBST             populate CROSS(1:2, 1:MCGRD)
//   SWAN 41.51 swanser.ftn:2698-2759       TCROSS             structured grid-link vs obstacle-segment crossing
//   SWAN 41.51 SwanCrossObstacle.ftn90:85  SwanCrossObstacle  unstructured face vs obstacle-segment crossing
//   SWAN 41.51 swancom1.ftn:3513-3525      SWOMPU             sweep-direction LINK(1:2) lookup from CROSS
//   SWAN 41.51 swanser.ftn:3060-3342       SWTRCF             freeboard/quay, constant/Goda/d'Angremond/1D/2D TRCF
//   SWAN 41.51 swanser.ftn:3655-3788       REFLECT            specular/diffuse/freq-dependent reflection REFLSO
//   SWAN 41.51 swancom5.ftn:2133-2169      STRSXY             OBREDF transmission scaling in BSBT FXY2
//   SWAN 41.51 swancom1.ftn:7847           SOURCE             IMATRA += REFLSO
//
// Operation order matches serial SWAN 41.51 verbatim (left-to-right, no FMA contraction).
// Transcendentals match glibc 2.44 to 0 ULP on BOTH CPU and CUDA:
//   - sinf/expf/powf/tanhf: swg::math::strict::*
//   - atan2f:               swg::roi::atan2f_cr (CORE-MATH correctly rounded, src/roi/roi_extract.h)
//   - cosf:                 glibc 2.44 __cosf_fma reusing swg::math::strict::tables
//   - tanf:                 certified FP64 bracket + double-double fallback (CORE-MATH correctly rounded)
// Internal FP64 in those math wrappers is the math library's own precision (as in src/math/strict.h and
// src/roi/roi_extract.h). Single-source device subset (swg-kernels): raw pointers & PODs only, zero STL/alloc.
#pragma once
#include <cmath>
#include <cstdint>

#include "core/fn.h"
#include "core/policy.h"
#include "math/bits.h"
#include "math/strict.h"
#include "roi/roi_extract.h"

namespace swg {
namespace phys {

namespace obst_detail {

SWG_FN real fabs_r(real x) {
  return math::detail::u32_to_f32(math::detail::f32_to_u32(x) & 0x7fffffffu);
}

// Bit-exact glibc 2.44 __cosf_fma (Arm Optimized Routines s_cosf.c, verified at /lib64/libm.so.6+0x10a3b0).
SWG_FN real cos_r(real x) {
  using namespace swg::math::detail;
  const uint32_t ux = f32_to_u32(x);
  const uint32_t abstop = (ux >> 20) & 0x7ffu;

  if (abstop <= 0x3f3u) {
    if (abstop <= 0x397u) return real(1.0f);
    const double xd = static_cast<double>(x);
    const double x2 = mul_d(xd, xd);
    const double c0 = u64_to_f64(0x3ff0000000000000ULL);
    const double c1 = u64_to_f64(0xbfdffffffd0c621cULL);
    const double c2 = u64_to_f64(0x3fa55553e1068f19ULL);
    const double c3 = u64_to_f64(0xbf56c087e89a359dULL);
    const double c4 = u64_to_f64(0x3ef99343027bf8c3ULL);
    const double x4 = mul_d(x2, x2);
    const double x6 = mul_d(x4, x2);
    const double t0 = fma_d(c4, x2, c3);
    const double p0 = fma_d(c1, x2, c0);
    const double p1 = fma_d(c2, x4, p0);
    return d2f_rn(fma_d(t0, x6, p1));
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
    if (abstop > 0x7f7u) return x86_invalid_nan_f(ux);
    const uint32_t shift = (ux >> 23) & 7u;
    const uint32_t mant = ((ux & 0x7fffffu) | 0x800000u) << shift;
    const uint32_t idx = (ux >> 26) & 15u;
    const uint32_t sgn = ux >> 31;
    const uint64_t r8 = static_cast<uint64_t>(mant);
    const uint64_t lo = static_cast<uint64_t>(math::strict::tables::inv_pio4(idx + 8u)) * r8;
    const uint32_t hi = math::strict::tables::inv_pio4(idx) * mant;
    const uint64_t mid = static_cast<uint64_t>(math::strict::tables::inv_pio4(idx + 4u)) * r8;
    const uint64_t prod = ((lo >> 32) | (static_cast<uint64_t>(hi) << 32)) + mid;
    const uint64_t r_round = prod + 0x2000000000000000ULL;
    const uint32_t n = static_cast<uint32_t>(r_round >> 62);
    const int64_t rem = static_cast<int64_t>(prod - (r_round & 0xc000000000000000ULL));
    y = mul_d(static_cast<double>(rem), u64_to_f64(0x3c1921fb54442d18ULL));
    q = n + sgn;
    odd = n & 1u;
  }

  const double y2 = mul_d(y, y);
  if (odd != 0u) {
    const double sy = mul_d(u64_to_f64(math::strict::tables::sinf_qsign(q & 3u)), y);
    const double s0 = u64_to_f64(0xbfc555545995a603ULL);
    const double s1 = u64_to_f64(0x3f81107605230bc4ULL);
    const double s2 = u64_to_f64(0xbf2994eb3774cf24ULL);
    const double t = fma_d(s2, y2, s1);
    const double y3 = mul_d(sy, y2);
    const double y5 = mul_d(y3, y2);
    const double r0 = fma_d(s0, y3, sy);
    return d2f_rn(fma_d(t, y5, r0));
  }
  const uint64_t flip = (q & 2u) ? 0x8000000000000000ULL : 0ULL;
  const double c0 = u64_to_f64(0x3ff0000000000000ULL ^ flip);
  const double c1 = u64_to_f64(0xbfdffffffd0c621cULL ^ flip);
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

// Certified correctly rounded tanf matching glibc 2.44 CORE-MATH (0 ULP CPU == CUDA, zero libdevice calls).
// Fast path: 2-word Cody-Waite / Payne-Hanek reduction + degree-15/16 FP64 sin/cos (< 2^-50) bracketed by +-2^-45 |r|;
// slow path (~1 in 2^21): double-double sin/cos via swg::roi::dd (< 2^-95 rel error).
SWG_FN real tan_r(real x) {
  using namespace swg::math::detail;
  const uint32_t ux = f32_to_u32(x);
  const uint32_t ax = ux & 0x7fffffffu;
  if (ax >= 0x7f800000u) return x86_invalid_nan_f(ux);
  if (ax == 0u) return x;

  const double xd = static_cast<double>(x);
  double y = 0.0;
  uint32_t odd = 0u;
  const uint32_t abstop = (ux >> 20) & 0x7ffu;
  if (abstop < 0x490u) {
    // |x| < 2^19: 2-word Cody-Waite reduction mod pi/2 (full FP64 accuracy).
    const double scaled = mul_d(xd, 0.63661977236758134308);
    const int32_t q = static_cast<int32_t>(scaled >= 0.0 ? add_d(scaled, 0.5) : sub_d(scaled, 0.5));
    const double qd = static_cast<double>(q);
    const double y_hi = fma_d(-qd, 0x1.921fb54442d18p+0, xd);
    y = fma_d(-qd, 0x1.1a62633145c07p-54, y_hi);
    odd = static_cast<uint32_t>(q) & 1u;
  } else {
    const uint32_t shift = (ux >> 23) & 7u;
    const uint32_t mant = ((ux & 0x7fffffu) | 0x800000u) << shift;
    const uint32_t idx = (ux >> 26) & 15u;
    const uint64_t r8 = static_cast<uint64_t>(mant);
    const uint64_t lo = static_cast<uint64_t>(math::strict::tables::inv_pio4(idx + 8u)) * r8;
    const uint32_t hi = math::strict::tables::inv_pio4(idx) * mant;
    const uint64_t mid = static_cast<uint64_t>(math::strict::tables::inv_pio4(idx + 4u)) * r8;
    const uint64_t prod = ((lo >> 32) | (static_cast<uint64_t>(hi) << 32)) + mid;
    const uint64_t r_round = prod + 0x2000000000000000ULL;
    const uint32_t n = static_cast<uint32_t>(r_round >> 62);
    const int64_t rem = static_cast<int64_t>(prod - (r_round & 0xc000000000000000ULL));
    const double mag = mul_d(static_cast<double>(rem), u64_to_f64(0x3c1921fb54442d18ULL));
    y = (ux >> 31) ? -mag : mag;
    odd = n & 1u;
  }

  const double y2 = mul_d(y, y);
  double sp = fma_d(y2, -1.0 / 1307674368000.0, 1.0 / 6227020800.0);
  sp = fma_d(y2, sp, -1.0 / 39916800.0);
  sp = fma_d(y2, sp, 1.0 / 362880.0);
  sp = fma_d(y2, sp, -1.0 / 5040.0);
  sp = fma_d(y2, sp, 1.0 / 120.0);
  sp = fma_d(y2, sp, -1.0 / 6.0);
  const double sn = fma_d(mul_d(y, y2), sp, y);

  double cp = fma_d(y2, 1.0 / 20922789888000.0, -1.0 / 87178291200.0);
  cp = fma_d(y2, cp, 1.0 / 479001600.0);
  cp = fma_d(y2, cp, -1.0 / 3628800.0);
  cp = fma_d(y2, cp, 1.0 / 40320.0);
  cp = fma_d(y2, cp, -1.0 / 720.0);
  cp = fma_d(y2, cp, 1.0 / 24.0);
  cp = fma_d(y2, cp, -0.5);
  const double cs = fma_d(y2, cp, 1.0);

  const double r = (odd != 0u) ? div_d(-cs, sn) : div_d(sn, cs);
  const double ar = r < 0.0 ? -r : r;
  const double e = mul_d(ar, 0x1p-45);
  const float f1 = d2f_rn(sub_d(r, e));
  const float f2 = d2f_rn(add_d(r, e));
  if (f32_to_u32(f1) == f32_to_u32(f2)) return f1;

  // Rare midpoint tie-break in double-double (|x| < 2^19 covers all SWAN obstacle slopes).
  const swg::roi::dd pi_2{0x1.921fb54442d18p+0, 0x1.1a62633145c07p-54};
  const double sc_dd = mul_d(xd, 0.63661977236758134308);
  const int32_t q_dd = static_cast<int32_t>(sc_dd >= 0.0 ? add_d(sc_dd, 0.5) : sub_d(sc_dd, 0.5));
  const swg::roi::dd y_dd =
      swg::roi::dd_sub(swg::roi::dd{xd, 0.0}, swg::roi::dd_mul(swg::roi::dd{static_cast<double>(q_dd), 0.0}, pi_2));
  const swg::roi::dd y2_dd = swg::roi::dd_mul(y_dd, y_dd);
  swg::roi::dd sn_dd{1.0, 0.0};
  swg::roi::dd cs_dd{1.0, 0.0};
  for (int32_t k = 15; k >= 1; --k) {
    const double d_s = mul_d(static_cast<double>(2 * k), static_cast<double>(2 * k + 1));
    const double d_c = mul_d(static_cast<double>(2 * k - 1), static_cast<double>(2 * k));
    sn_dd = swg::roi::dd_sub(swg::roi::dd{1.0, 0.0},
                             swg::roi::dd_div(swg::roi::dd_mul(y2_dd, sn_dd), swg::roi::dd{d_s, 0.0}));
    cs_dd = swg::roi::dd_sub(swg::roi::dd{1.0, 0.0},
                             swg::roi::dd_div(swg::roi::dd_mul(y2_dd, cs_dd), swg::roi::dd{d_c, 0.0}));
  }
  sn_dd = swg::roi::dd_mul(y_dd, sn_dd);
  const swg::roi::dd res =
      (q_dd & 1) ? swg::roi::dd_neg(swg::roi::dd_div(cs_dd, sn_dd)) : swg::roi::dd_div(sn_dd, cs_dd);
  return swg::roi::dd_to_f(res);
}

// Correctly rounded atan2f matching glibc 2.44 CORE-MATH (0 ULP CPU == CUDA via swg::roi::atan2f_cr).
SWG_FN real atan2_r(real y, real x) { return swg::roi::atan2f_cr(y, x).v; }

SWG_FN real fmod_r(real a, real b) {
#if defined(__CUDA_ARCH__)
  return ::fmodf(a, b);
#else
  return std::fmod(a, b);
#endif
}

// SWAN 41.51 ocpmix.ftn:2070-2078 EQREAL (Fortran REAL*4: EPSILON(1.)=2^-23, TINY(1.)=2^-126).
SWG_FN bool eqreal(real real1, real real2) {
  const real eps_mach = math::detail::u32_to_f32(0x34000000u);  // 2^-23
  const real tiny_val = math::detail::u32_to_f32(0x00800000u);  // 2^-126
  const real diff = fabs_r(real1 - real2);
  real eps = eps_mach * diff;
  if (eps == real(0.0f)) eps = tiny_val;
  if (diff > tiny_val) {
    return diff < eps;
  }
  return true;
}

}  // namespace obst_detail

// Obstacle transmission formulation selector (OBSTMP%TRTYPE, swanpre1.ftn:1004-1120).
enum class ObstTransType : int32_t {
  kConst = 0,       // TRANS constant height transmission Kt
  kGoda = 1,        // DAM GODA (Goda & Seelig)
  kDangremond = 2,  // DAM DANG (d'Angremond & Van der Meer 1996)
  kFreq1D = 11,     // TRANS1D / TRFREQ (MSC values)
  kSpec2D = 12      // TRANS2D (MDC x MSC values)
};

// POD mirror of SWAN's OBSDAT node (swmod2.ftn / swanpre1.ftn:980-1287).
struct ObstacleDesc {
  int32_t trtype = 0;  // ObstTransType
  real trcoef[3] = {real(0.0f), real(0.0f), real(0.0f)};
  const real* trcf1d = nullptr;  // [msc] when trtype == 11
  const real* trcf2d = nullptr;  // [mdc * msc] (DirFast: is * mdc + id) when trtype == 12

  int32_t rftyp1 = 0;  // LREF:     0 = no reflection, 1 = reflection active
  int32_t rftyp2 = 0;  // LREFDIFF: 0 = specular (RSPEC), 1 = diffuse (RDIFF)
  int32_t rftyp3 = 0;  // LRFRD:    0 = constant REF0, 1 = frequency-dependent (RFD)
  real rfcoef[6] = {real(0.0f), real(0.0f), real(0.0f), real(0.0f), real(0.0f), real(0.0f)};

  int32_t fbtyp1 = 0;  // LFREE: 0/1 freeboard-dependent transmission/reflection
  int32_t fbtyp2 = 0;  // LQUAY: 0/1 quay-wall mode
  real fbcoef[3] = {real(0.0f), real(1.0f), real(1.0f)};  // HGT, GAMT, GAMR

  int32_t ncrpts = 0;
  const real* xcrp = nullptr;
  const real* ycrp = nullptr;
};

struct ObstFreeboardFactors {
  real fbt = real(1.0f);
  real fbr = real(1.0f);
};

// Check whether grid link (x1,y1)-(x2,y2) intersects obstacle segment (x3,y3)-(x4,y4).
// SWAN 41.51 swanser.ftn:2698-2759 TCROSS.
SWG_FN bool tcross(real x1, real x2, real x3, real x4, real y1, real y2, real y3, real y4,
                   bool* x1_on_obst = nullptr) {
  const real eps_mach = math::detail::u32_to_f32(0x34000000u);  // EPSILON(1.0f) = 2^-23
  const real tiny_val = math::detail::u32_to_f32(0x00800000u);  // TINY(1.0f)    = 2^-126

  real eps = eps_mach * sqrt_r((x2 - x1) * (x2 - x1) + (y2 - y1) * (y2 - y1));
  if (eps == real(0.0f)) eps = tiny_val;

  real a = x2 - x1;
  real b = real(0.0f);
  real c = real(0.0f);
  real d = real(0.0f);
  real e = real(0.0f);
  real f = real(0.0f);
  if (obst_detail::fabs_r(a) > tiny_val) {
    b = x4 - x3;
    c = x3 - x1;
    d = y2 - y1;
    e = y4 - y3;
    f = y3 - y1;
  } else {
    a = x4 - x3;
    b = x2 - x1;
    c = x1 - x3;
    d = y4 - y3;
    e = y2 - y1;
    f = y1 - y3;
  }

  const real div1 = (a * e) - (d * b);
  real miu = real(-1.0f);
  real lmbd = real(-1.0f);
  if (obst_detail::fabs_r(div1) <= tiny_val || obst_detail::fabs_r(a) <= tiny_val) {
    miu = real(-1.0f);
    lmbd = real(-1.0f);
  } else {
    miu = ((d * c) - (a * f)) / div1;
    lmbd = (c + (b * miu)) / a;
  }

  if (miu >= real(0.0f) && miu <= real(1.0f) && lmbd >= real(0.0f) && lmbd <= real(1.0f)) {
    const real abs_dx = obst_detail::fabs_r(x2 - x1);
    const bool on_obst = ((lmbd <= eps && abs_dx > eps) || (miu <= eps && abs_dx <= eps));
    if (x1_on_obst != nullptr) *x1_on_obst = on_obst;
    return true;
  }
  return false;
}

// Check whether an obstacle segment (xobs0,yobs0)-(xobs1,yobs1) crosses an unstructured face (xv0,yv0)-(xv1,yv1).
// SWAN 41.51 SwanCrossObstacle.ftn90:85-112 SwanCrossObstacle.
SWG_FN bool swan_cross_obstacle(real xv0, real xv1, real yv0, real yv1, real xobs0, real xobs1, real yobs0,
                                real yobs1) {
  const real a = xv0 - xobs0;
  const real b = yv0 - yobs0;
  const real c = xv1 - xv0;
  const real d = yv1 - yv0;
  const real e = xobs1 - xobs0;
  const real f = yobs1 - yobs0;
  const real det = e * d - f * c;
  if (!obst_detail::eqreal(det, real(0.0f))) {
    const real p = (a * d - b * c) / det;
    const real q = (a * f - b * e) / det;
    if (p < real(0.0f) || p > real(1.0f) || q < real(0.0f) || q > real(1.0f)) {
      return false;
    }
    return true;
  }
  return false;
}

// Populate CROSS(1:2, 1:mcgrd) stored as cross_out[(ind - 1) * 2 + (link - 1)], 1-based obstacle IDs (0 = none).
// SWAN 41.51 swanser.ftn:2485-2548 SWOBST.
SWG_FN void swobst_build_cross(int32_t mxc, int32_t myc, int32_t mcgrd, const int32_t* kgrpnt, const real* xcgrid,
                               const real* ycgrid, int32_t numobs, const ObstacleDesc* obsts, int32_t* cross_out) {
  for (int32_t i = 0; i < 2 * mcgrd; ++i) {
    cross_out[i] = 0;
  }
  if (numobs <= 0 || obsts == nullptr) return;

  for (int32_t jj = 1; jj <= numobs; ++jj) {
    const ObstacleDesc& ob = obsts[jj - 1];
    if (ob.ncrpts < 2 || ob.xcrp == nullptr || ob.ycrp == nullptr) continue;
    real x3 = ob.xcrp[0];
    real y3 = ob.ycrp[0];
    for (int32_t jp = 1; jp < ob.ncrpts; ++jp) {
      const real x4 = ob.xcrp[jp];
      const real y4 = ob.ycrp[jp];
      for (int32_t ix = 0; ix < mxc; ++ix) {
        for (int32_t iy = 0; iy < myc; ++iy) {
          const int32_t icc = kgrpnt[iy * mxc + ix];
          if (icc <= 1) continue;
          const real x1 = xcgrid[iy * mxc + ix];
          const real y1 = ycgrid[iy * mxc + ix];
          if (ix > 0) {
            const int32_t icgrd = kgrpnt[iy * mxc + (ix - 1)];
            if (icgrd > 1) {
              const real x2 = xcgrid[iy * mxc + (ix - 1)];
              const real y2 = ycgrid[iy * mxc + (ix - 1)];
              if (tcross(x1, x2, x3, x4, y1, y2, y3, y4)) {
                cross_out[(icc - 1) * 2 + 0] = jj;
              }
            }
          }
          if (iy > 0) {
            const int32_t icgrd = kgrpnt[(iy - 1) * mxc + ix];
            if (icgrd > 1) {
              const real x2 = xcgrid[(iy - 1) * mxc + ix];
              const real y2 = ycgrid[(iy - 1) * mxc + ix];
              if (tcross(x1, x2, x3, x4, y1, y2, y3, y4)) {
                cross_out[(icc - 1) * 2 + 1] = jj;
              }
            }
          }
        }
      }
      x3 = x4;
      y3 = y4;
    }
  }
}

// Map SWAN sweep direction (1..4) and 1-based stencil indices (k1, k2, k3 = KCGRD(1..3)) to LINK(1:2).
// SWAN 41.51 swancom1.ftn:3513-3525 SWOMPU.
SWG_FN void obstacle_sweep_links(int32_t swpdir, int32_t k1, int32_t k2, int32_t k3, const int32_t* cross,
                                 int32_t& link1_out, int32_t& link2_out) {
  if (swpdir == 1) {
    link1_out = cross[(k1 - 1) * 2 + 0];
    link2_out = cross[(k1 - 1) * 2 + 1];
  } else if (swpdir == 2) {
    link1_out = cross[(k2 - 1) * 2 + 0];
    link2_out = cross[(k1 - 1) * 2 + 1];
  } else if (swpdir == 3) {
    link1_out = cross[(k2 - 1) * 2 + 0];
    link2_out = cross[(k3 - 1) * 2 + 1];
  } else if (swpdir == 4) {
    link1_out = cross[(k1 - 1) * 2 + 0];
    link2_out = cross[(k3 - 1) * 2 + 1];
  } else {
    link1_out = 0;
    link2_out = 0;
  }
}

// Find the first obstacle polygon segment crossing grid link (x1,y1)-(x2,y2).
// SWAN 41.51 swanser.ftn:3274-3311 SWTRCF.
SWG_FN bool obstacle_find_crossing_segment(const ObstacleDesc& ob, real x1, real y1, real x2, real y2,
                                           bool unstructured, real& x3_out, real& y3_out, real& x4_out,
                                           real& y4_out) {
  if (ob.ncrpts < 2 || ob.xcrp == nullptr || ob.ycrp == nullptr) return false;
  real x3 = ob.xcrp[0];
  real y3 = ob.ycrp[0];
  for (int32_t jp = 1; jp < ob.ncrpts; ++jp) {
    const real x4 = ob.xcrp[jp];
    const real y4 = ob.ycrp[jp];
    const bool hit = unstructured ? swan_cross_obstacle(x1, x2, y1, y2, x3, x4, y3, y4)
                                  : tcross(x1, x2, x3, x4, y1, y2, y3, y4);
    if (hit) {
      x3_out = x3;
      y3_out = y3;
      x4_out = x4;
      y4_out = y4;
      return true;
    }
    x3 = x4;
    y3 = y4;
  }
  return false;
}

// Freeboard-dependent transmission/reflection modifiers (LFREE, LQUAY).
// SWAN 41.51 swanser.ftn:3077-3107 SWTRCF.
SWG_FN ObstFreeboardFactors obstacle_freeboard_factors(const ObstacleDesc& ob, real hsin, real wlev2_k1, real wlev,
                                                       real dep_upwind, real dep_k1) {
  ObstFreeboardFactors res;
  if (ob.fbtyp1 == 1) {
    const real hgt = ob.fbcoef[0];
    const real gamt = ob.fbcoef[1];
    const real gamr = ob.fbcoef[2];
    const real wathig = hgt - wlev2_k1 - wlev;
    const real fvh = wathig / hsin;
    res.fbt = real(0.5f) * (real(1.0f) - math::strict::tanhf(real(2.0f) * fvh / gamt));
    res.fbr = real(0.5f) * (real(1.0f) + math::strict::tanhf(real(2.0f) * fvh / gamr));
    if (ob.fbtyp2 == 1 && dep_upwind < dep_k1) {
      res.fbt = real(99999.0f);
      res.fbr = real(0.0f);
    }
  } else {
    res.fbt = real(1.0f);
    res.fbr = real(1.0f);
  }
  return res;
}

// Constant transmission coefficient (ITRAS = 0): action-density ratio TRCF = Kt^2.
// SWAN 41.51 swanser.ftn:3109-3114 SWTRCF.
SWG_FN real obstacle_trcf_const(const ObstacleDesc& ob, real fbt) {
  const real scaled = fbt * ob.trcoef[0];
  const real obhkt = scaled < real(1.0f) ? scaled : real(1.0f);
  return obhkt * obhkt;
}

// Goda & Seelig dam transmission (ITRAS = 1): action-density ratio TRCF = Kt^2.
// SWAN 41.51 swanser.ftn:3115-3142 SWTRCF.
SWG_FN real obstacle_trcf_goda(const ObstacleDesc& ob, real hsin, real wlev2_k1, real wlev, real pi) {
  const real hgt = ob.trcoef[0];
  const real ogam = ob.trcoef[1];
  const real obet = ob.trcoef[2];
  const real wathig = hgt - wlev2_k1 - wlev;
  real fvh = wathig / hsin;
  const real alow = -obet - ogam;
  const real bupl = ogam - obet;
  if (fvh < alow) fvh = alow;
  if (fvh > bupl) fvh = bupl;
  const real obhkt = real(0.5f) * (real(1.0f) - math::strict::sinf(pi * (fvh + obet) / (real(2.0f) * ogam)));
  return obhkt * obhkt;
}

// Peak frequency bin index (0-based) of incoming upwind spectrum for d'Angremond (ITRAS = 2).
// SWAN 41.51 swanser.ftn:3153-3165 SWTRCF.
template <class LayoutPolicy = DirFast>
SWG_FN int32_t obstacle_peak_freq_idx(int32_t mdc, int32_t msc, const real* spcsig, const real* ac2_upwind,
                                      real ddir) {
  real emax = real(0.0f);
  int32_t isigm = -1;
  for (int32_t is = 0; is < msc; ++is) {
    real etd = real(0.0f);
    const real sig = spcsig[is];
    for (int32_t id = 0; id < mdc; ++id) {
      etd = etd + sig * ac2_upwind[LayoutPolicy::off(id, is, mdc, msc)] * ddir;
    }
    if (etd > emax) {
      emax = etd;
      isigm = is;
    }
  }
  if (isigm < 0) isigm = msc - 1;
  return isigm;
}

// d'Angremond & Van der Meer (1996) dam transmission (ITRAS = 2): action-density ratio TRCF = Kt^2.
// SWAN 41.51 swanser.ftn:3143-3214 SWTRCF.
SWG_FN real obstacle_trcf_dangremond(const ObstacleDesc& ob, real hsin, real wlev2_k1, real wlev, real sig_peak,
                                     real pi) {
  const real hgt = ob.trcoef[0];
  const real slope = ob.trcoef[1];
  const real bk = ob.trcoef[2];
  const real wathig = hgt - wlev2_k1 - wlev;
  const real tp = real(2.0f) * pi / sig_peak;
  const real l0p_raw = real(1.5613f) * tp * tp;
  const real l0p = l0p_raw > real(1.0e-8f) ? l0p_raw : real(1.0e-8f);
  const real xi0p = obst_detail::tan_r(slope * pi / real(180.0f)) / sqrt_r(hsin / l0p);
  const real fvh = wathig / hsin;
  const real bvh = bk / hsin;

  real obhkt = real(0.0f);
  if (bvh == real(0.0f)) {
    obhkt = real(-0.40f) * fvh;
    if (obhkt < real(0.075f)) obhkt = real(0.075f);
    if (obhkt > real(0.900f)) obhkt = real(0.9f);
  } else if (bvh < real(8.0f)) {
    obhkt = real(-0.40f) * fvh +
            real(0.64f) * math::strict::powf(bvh, real(-0.31f)) * (real(1.0f) - math::strict::expf(real(-0.50f) * xi0p));
    if (obhkt < real(0.075f)) obhkt = real(0.075f);
    if (obhkt > real(0.900f)) obhkt = real(0.9f);
  } else if (bvh > real(12.0f)) {
    obhkt = real(-0.35f) * fvh +
            real(0.51f) * math::strict::powf(bvh, real(-0.65f)) * (real(1.0f) - math::strict::expf(real(-0.41f) * xi0p));
    const real hi_cap = real(0.93f) - real(0.006f) * bvh;
    if (obhkt > hi_cap) obhkt = hi_cap;
    if (obhkt < real(0.05f)) obhkt = real(0.05f);
  } else {
    // Exact gfortran -O folded constants from pinned swtrcf_ (.rodata 0x191450, 0x191454):
    //   0.64 * (8.**(-0.31))  = 0x3eabfc4f (0.3359093368f)
    //   0.51 * (12.**(-0.65)) = 0x3dcfb2b1 (0.1014150456f)
    const real k_fac1 = math::detail::u32_to_f32(0x3eabfc4fu);
    const real k_fac2 = math::detail::u32_to_f32(0x3dcfb2b1u);
    real fac1 = k_fac1 * (real(1.0f) - math::strict::expf(real(-0.50f) * xi0p)) - real(0.40f) * fvh;
    if (fac1 < real(0.075f)) fac1 = real(0.075f);
    if (fac1 > real(0.900f)) fac1 = real(0.9f);
    real fac2 = k_fac2 * (real(1.0f) - math::strict::expf(real(-0.41f) * xi0p)) - real(0.35f) * fvh;
    if (fac2 < real(0.050f)) fac2 = real(0.050f);
    if (fac2 > real(0.858f)) fac2 = real(0.858f);
    obhkt = real(3.0f) * fac1 - real(2.0f) * fac2 + bvh * (fac2 - fac1) / real(4.0f);
  }
  return obhkt * obhkt;
}

// Fill OBREDF(id, is) for one crossed obstacle link (ITRAS = 0, 1, 2, 11, 12) and return FBR for REFLECT.
// SWAN 41.51 swanser.ftn:3069-3252 SWTRCF.
template <class LayoutPolicy = DirFast>
SWG_FN void obstacle_compute_obredf(const ObstacleDesc& ob, int32_t mdc, int32_t msc, const real* spcsig,
                                    const real* ac2_upwind, real hs_upwind, real wlev2_k1, real wlev, real dep_upwind,
                                    real dep_k1, real ddir, real pi, real* obredf_link, real& fbr_out) {
  const real hsin = hs_upwind < real(1.0e-5f) ? real(1.0e-5f) : hs_upwind;
  const ObstFreeboardFactors fb = obstacle_freeboard_factors(ob, hsin, wlev2_k1, wlev, dep_upwind, dep_k1);
  fbr_out = fb.fbr;

  if (ob.trtype == 11) {
    for (int32_t is = 0; is < msc; ++is) {
      const real obhkt = ob.trcf1d[is];
      const real trcf = obhkt * obhkt;
      for (int32_t id = 0; id < mdc; ++id) {
        obredf_link[LayoutPolicy::off(id, is, mdc, msc)] = trcf;
      }
    }
  } else if (ob.trtype == 12) {
    for (int32_t is = 0; is < msc; ++is) {
      for (int32_t id = 0; id < mdc; ++id) {
        const real obhkt = ob.trcf2d[is * mdc + id];
        obredf_link[LayoutPolicy::off(id, is, mdc, msc)] = obhkt * obhkt;
      }
    }
  } else {
    real trcf = real(1.0f);
    if (ob.trtype == 0) {
      trcf = obstacle_trcf_const(ob, fb.fbt);
    } else if (ob.trtype == 1) {
      trcf = obstacle_trcf_goda(ob, hsin, wlev2_k1, wlev, pi);
    } else if (ob.trtype == 2) {
      const int32_t isigm = obstacle_peak_freq_idx<LayoutPolicy>(mdc, msc, spcsig, ac2_upwind, ddir);
      trcf = obstacle_trcf_dangremond(ob, hsin, wlev2_k1, wlev, spcsig[isigm], pi);
    }
    for (int32_t is = 0; is < msc; ++is) {
      for (int32_t id = 0; id < mdc; ++id) {
        obredf_link[LayoutPolicy::off(id, is, mdc, msc)] = trcf;
      }
    }
  }
}

// Build diffuse reflection directional filter PRDIF(0..maxidr) in caller-provided buffer (size >= mdc/2 + 1).
// SWAN 41.51 swanser.ftn:3655-3701 REFLECT.
SWG_FN int32_t obstacle_reflect_build_filter(int32_t mdc, int32_t lrefdiff, real pown, real ddir, real* prdif_out) {
  if (lrefdiff == 0) {
    prdif_out[0] = real(1.0f);
    return 0;
  }
  int32_t maxidr = mdc / 2;
  for (int32_t i = 1; i <= maxidr; ++i) {
    prdif_out[i] = real(0.0f);
  }
  prdif_out[0] = real(1.0f);
  real sumrd = real(1.0f);
  for (int32_t id = 1; id <= maxidr; ++id) {
    const real c = obst_detail::cos_r(static_cast<real>(id) * ddir);
    prdif_out[id] = math::strict::powf(c, pown);
    if (prdif_out[id] > real(0.01f)) {
      sumrd = sumrd + real(2.0f) * prdif_out[id];
    } else {
      maxidr = id - 1;
      break;
    }
  }
  for (int32_t id = 0; id <= maxidr; ++id) {
    prdif_out[id] = prdif_out[id] / sumrd;
  }
  return maxidr;
}

// Frequency-dependent reflection coefficient REF0 (LRFRD = 1).
// SWAN 41.51 swanser.ftn:3712-3718 REFLECT.
SWG_FN real obstacle_reflect_freq_coeff(real fd1, real fd2, real fd3, real fd4, real sig, real pi) {
  real ref0 = fd1 + fd2 / pi * obst_detail::atan2_r(pi * fd3 * (sig - fd4), fd2);
  if (ref0 > real(1.0f)) ref0 = real(1.0f);
  if (ref0 < real(0.0f)) ref0 = real(0.0f);
  return ref0;
}

// Compute obstacle reflection source contribution REFLSO for one crossed link and accumulate into reflso.
// SWAN 41.51 swanser.ftn:3315-3341 SWTRCF & swanser.ftn:3655-3788 REFLECT.
// zero_len_guard_cnt (optional): incremented whenever X4==X3 && Y4==Y3 (swanser.ftn:3668-3672 MSGERR).
template <class LayoutPolicy = DirFast>
SWG_FN void obstacle_reflect_link(const ObstacleDesc& ob, real fbr, int32_t mdc, int32_t msc, bool fulcir, real ddir,
                                  real pi, real x1, real y1, real x3, real y3, real x4, real y4, real rdx_link,
                                  real rdy_link, const real* spcsig, const real* spcdir_th, const uint8_t* anybin,
                                  const real* ac2_k1, const real* cax_k1, const real* cay_k1, const real* obredf_link,
                                  real* prdif_buf, real* reflso, bool* refltst_ok = nullptr,
                                  int32_t* zero_len_guard_cnt = nullptr) {
  const real dx_obs = x4 - x3;
  const real dy_obs = y4 - y3;
  if (dx_obs == real(0.0f) && dy_obs == real(0.0f)) {
    if (zero_len_guard_cnt != nullptr) *zero_len_guard_cnt = *zero_len_guard_cnt + 1;
    return;
  }

  const real beta = obst_detail::atan2_r(dy_obs, dx_obs);
  const real side = (x1 - x3) * dy_obs - (y1 - y3) * dx_obs;
  const real th_norm = side > real(0.0f) ? (beta + real(0.5f) * pi) : (beta - real(0.5f) * pi);

  const int32_t maxidr = obstacle_reflect_build_filter(mdc, ob.rftyp2, ob.rfcoef[1], ddir, prdif_buf);
  const real sqrtref = fbr * ob.rfcoef[0];
  real ref0 = sqrtref * sqrtref;
  const real two_pi = real(2.0f) * pi;

  for (int32_t is = 0; is < msc; ++is) {
    if (ob.rftyp3 == 1) {
      ref0 = obstacle_reflect_freq_coeff(ob.rfcoef[2], ob.rfcoef[3], ob.rfcoef[4], ob.rfcoef[5], spcsig[is], pi);
    }
    if (refltst_ok != nullptr) {
      for (int32_t id = 0; id < mdc; ++id) {
        if ((ref0 + obredf_link[LayoutPolicy::off(id, is, mdc, msc)]) > real(1.0f)) {
          *refltst_ok = false;
        }
      }
    }

    for (int32_t id = 0; id < mdc; ++id) {
      const int32_t bin_off = LayoutPolicy::off(id, is, mdc, msc);
      if (anybin[bin_off] == 0u) continue;

      real ac2ref = real(0.0f);
      const real th_out = spcdir_th[id];
      real th_inc = real(2.0f) * beta - th_out;
      if (th_inc < real(0.0f)) th_inc = th_inc + two_pi;

      real iang = obst_detail::fmod_r(th_inc - spcdir_th[0], two_pi) / ddir;
      if (iang < real(0.0f)) iang = iang + static_cast<real>(mdc);

      const int32_t id_i1_1b = 1 + static_cast<int32_t>(iang);
      int32_t id_i2_1b = id_i1_1b + 1;
      if (id_i2_1b > mdc) id_i2_1b = id_i2_1b - mdc;

      const real w2 = iang + real(1.0f) - static_cast<real>(id_i1_1b);
      const real w1 = real(1.0f) - w2;

      for (int32_t idr = -maxidr; idr <= maxidr; ++idr) {
        const int32_t abs_idr = idr < 0 ? -idr : idr;
        const real prw = prdif_buf[abs_idr];
        const int32_t ida_1b = id_i1_1b + idr;
        const int32_t idb_1b = id_i2_1b + idr;

        if (fulcir) {
          const int32_t ida0 = ((2 * mdc + ida_1b - 1) % mdc + mdc) % mdc;
          if (obst_detail::cos_r(th_norm - spcdir_th[ida0]) > real(0.0f)) {
            ac2ref = ac2ref + ref0 * w1 * prw * ac2_k1[LayoutPolicy::off(ida0, is, mdc, msc)];
          }
          const int32_t idb0 = ((2 * mdc + idb_1b - 1) % mdc + mdc) % mdc;
          if (obst_detail::cos_r(th_norm - spcdir_th[idb0]) > real(0.0f)) {
            ac2ref = ac2ref + ref0 * w2 * prw * ac2_k1[LayoutPolicy::off(idb0, is, mdc, msc)];
          }
        } else {
          if (ida_1b >= 1 && ida_1b <= mdc) {
            const int32_t ida0 = ida_1b - 1;
            if (obst_detail::cos_r(th_norm - spcdir_th[ida0]) > real(0.0f)) {
              ac2ref = ac2ref + ref0 * w1 * prw * ac2_k1[LayoutPolicy::off(ida0, is, mdc, msc)];
            }
          }
          if (idb_1b >= 1 && idb_1b <= mdc) {
            const int32_t idb0 = idb_1b - 1;
            if (obst_detail::cos_r(th_norm - spcdir_th[idb0]) > real(0.0f)) {
              ac2ref = ac2ref + ref0 * w2 * prw * ac2_k1[LayoutPolicy::off(idb0, is, mdc, msc)];
            }
          }
        }
      }

      reflso[bin_off] = reflso[bin_off] + ac2ref * (rdx_link * cax_k1[bin_off] + rdy_link * cay_k1[bin_off]);
    }
  }
}

// STRSXY upstream flux FXY2 with obstacle transmission factors TCF1 = OBREDF(id,is,1), TCF2 = OBREDF(id,is,2).
// SWAN 41.51 swancom5.ftn:2151-2169 STRSXY (Cartesian and spherical).
SWG_FN real obstacle_strsxy_fxy2(real rdx0, real rdx1, real rdy0, real rdy1, real cax2, real cay2, real a2, real tcf1,
                                 real cax3, real cay3, real a3, real tcf2, int32_t kspher = 0,
                                 real cl1 = real(1.0f), real cl2 = real(1.0f), real cl3 = real(1.0f)) {
  if (kspher == 0) {
    return rdx0 * cax2 * tcf1 * a2 + rdx1 * cax3 * tcf2 * a3 + rdy0 * cay2 * tcf1 * a2 + rdy1 * cay3 * tcf2 * a3;
  }
  real fxy2 = real(0.0f);
  fxy2 = fxy2 + rdx0 * cax2 * tcf1 * a2 + rdy0 * cay2 * tcf1 * a2 * cl2 / cl1;
  fxy2 = fxy2 + rdx1 * cax3 * tcf2 * a3 + rdy1 * cay3 * tcf2 * a3 * cl3 / cl1;
  return fxy2;
}

// Accumulate obstacle reflection source REFLSO into RHS IMATRA.
// SWAN 41.51 swancom1.ftn:7847 SOURCE.
SWG_FN void obstacle_apply_reflso(real reflso_bin, real& imatra) { imatra = imatra + reflso_bin; }

}  // namespace phys
}  // namespace swg
