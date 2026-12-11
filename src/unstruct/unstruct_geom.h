// Single-source CPU/CUDA ports of SWAN 41.51 OPTG=5 unstructured mesh routines.
// Provenance:
//   SWAN 41.51 SwanGridCell.ftn90:153-355       unstruct_cell_geom, unstruct_build_nextcell
//   SWAN 41.51 SwanCompUnstruc.ftn90:942-982    unstruct_in_sweep, unstruct_sph_scale_rdx
//   SWAN 41.51 SwanGradDepthorK.ftn90:111-390   unstruct_grad_depth_or_k (DOUBLE PRECISION area/x0/y0/x1/y1)
//   SWAN 41.51 SwanGradVel.ftn90:111-251        unstruct_grad_vel        (DOUBLE PRECISION area/x0/y0/x1/y1)
//   SWAN 41.51 SwanDispParm.ftn90:84-110        unstruct_disp_parm       (reuses phys::kscip1_point)
//   SWAN 41.51 SwanPropvelX.ftn90:81-115        unstruct_propvel_x
//   SWAN 41.51 SwanSweepSel.ftn90:133-374       unstruct_sweep_sel
//   SWAN 41.51 SwanPropvelS.ftn90:149-334       unstruct_propvel_s
//   SWAN 41.51 SwanTranspX.ftn90:105-160        unstruct_transp_x
//   SWAN 41.51 swancom5.ftn:3946-4038           unstruct_strsd
//   SWAN 41.51 swancom5.ftn:4574-4602           unstruct_spredt
//   SWAN 41.51 swancom1.ftn:6182-6225           unstruct_solpre
//   SWAN 41.51 SwanCompUnstruc.ftn90:1217-1228  unstruct_solmat_diag
//   SWAN 41.51 swancom1.ftn:6418-6465           unstruct_solmat_thomas
//   SWAN 41.51 swancom1.ftn:8289-8326           unstruct_rescale
//   SWAN 41.51 swancom1.ftn:7978-8002           unstruct_philim
//   SWAN 41.51 swancom3.ftn:1521-1536           unstruct_windp3
//   SWAN 41.51 SwanConvStopc.ftn90:129-268      unstruct_conv_stopc_vertex
//   SWAN 41.51 SwanConvAccur.ftn90:111-237      unstruct_conv_accur_vertex
//
// Operation order matches pinned serial gfortran -O left-to-right IEEE-754 arithmetic via
// swg::math::detail::{add_f,sub_f,mul_f,div_f,sqrt_f,add_d,sub_d,mul_d,div_d,d2f_rn}.
// Zero STL, zero dynamic allocation, zero exceptions, zero virtuals, zero static locals.
#pragma once
#include <cmath>
#include <cstdint>

#include "core/fn.h"
#include "core/policy.h"
#include "math/bits.h"
#include "math/strict.h"
#include "phys/mud_ice.h"
#include "unstruct/unstruct_model.h"

namespace swg {
namespace unstruct {

namespace detail {

SWG_FN real u_abs(real x) { return x < real(0.0f) ? -x : x; }
SWG_FN real u_min(real a, real b) { return a < b ? a : b; }
SWG_FN real u_max(real a, real b) { return a > b ? a : b; }
SWG_FN real u_copysign(real mag, real sgn) {
  const uint32_t m = math::detail::f32_to_u32(mag) & 0x7fffffffu;
  const uint32_t s = math::detail::f32_to_u32(sgn) & 0x80000000u;
  return math::detail::u32_to_f32(m | s);
}

SWG_FN int32_t u_wrap_id0(int32_t iddum, int32_t mdc) {
  int32_t r = (iddum - 1 + mdc) % mdc;
  if (r < 0) r += mdc;
  return r;
}

// Correctly-rounded binary32 atan2 matching glibc 2.44 atan2f on both CPU and CUDA.
// Internal FP64 is the math library's own precision (as in src/math/strict.h and src/phys/mud_ice.h).
SWG_FN real atan2_strict_r(real y, real x) {
  return math::detail::d2f_rn(::atan2(static_cast<double>(y), static_cast<double>(x)));
}

// Correctly-rounded binary32 tan matching glibc 2.44 tanf on both CPU and CUDA with zero local stack frame
// (avoids CUDA's __internal_trig_reduction_slowpathd 40-byte .local frame). Internal FP64 is math-lib precision.
SWG_FN real tan_strict_r(real x) {
  using namespace math::detail;
  const uint32_t ux = f32_to_u32(x);
  const uint32_t ax = ux & 0x7fffffffu;
  if (ax >= 0x7f800000u) return x86_invalid_nan_f(ux);
  if (ax == 0u) return x;
  const double xd = static_cast<double>(x);
  // Cody-Waite reduction modulo pi/2 to |y| <= pi/4 (exact for all latitudes & moderate angles).
  const double inv_pio2 = 0.6366197723675813430755350534900574;
  const double pio2_hi = 1.57079632679489655799898173427209258;
  const double pio2_lo = 6.12323399573676603586882014729198302e-17;
  const double kd = floor(add_d(mul_d(xd, inv_pio2), 0.5));
  const int64_t k = static_cast<int64_t>(kd);
  const double y = sub_d(sub_d(xd, mul_d(kd, pio2_hi)), mul_d(kd, pio2_lo));
  const double y2 = mul_d(y, y);
  // Degree-15 sin(y) and degree-14 cos(y) on |y| <= pi/4 (< 1e-16 relative error).
  double sp = -7.64716373181981641487e-13;
  sp = add_d(1.60590438368216133407e-10, mul_d(y2, sp));
  sp = add_d(-2.50521083854417202242e-08, mul_d(y2, sp));
  sp = add_d(2.75573192239858925107e-06, mul_d(y2, sp));
  sp = add_d(-1.98412698412698412525e-04, mul_d(y2, sp));
  sp = add_d(8.33333333333333321769e-03, mul_d(y2, sp));
  sp = add_d(-1.66666666666666657415e-01, mul_d(y2, sp));
  const double s = mul_d(y, add_d(1.0, mul_d(y2, sp)));

  double cp = -1.14707455977297245291e-11;
  cp = add_d(2.08767569878681001868e-09, mul_d(y2, cp));
  cp = add_d(-2.75573192239858882745e-07, mul_d(y2, cp));
  cp = add_d(2.48015873015873015657e-05, mul_d(y2, cp));
  cp = add_d(-1.38888888888888894192e-03, mul_d(y2, cp));
  cp = add_d(4.16666666666666643537e-02, mul_d(y2, cp));
  cp = add_d(-5.00000000000000000000e-01, mul_d(y2, cp));
  const double c = add_d(1.0, mul_d(y2, cp));
  const double t = ((k & 1) == 0) ? div_d(s, c) : div_d(-c, s);
  return d2f_rn(t);
}

// Bit-exact binary32 cos matching glibc 2.44 __cosf_fma (reuses mud_ice_detail::cos_r).
SWG_FN real cos_strict_r(real x) { return phys::mud_ice_detail::cos_r(x); }

// Bit-exact binary32 sinh matching glibc 2.44 CORE-MATH (reuses mud_ice_detail::sinh_r).
SWG_FN real sinh_strict_r(real x) { return phys::mud_ice_detail::sinh_r(x); }

// Fortran SIGN(1.e-20, rval) pivot guard (SwanCompUnstruc.ftn90:1221-1225, SOLMAT swancom1.ftn:6428).
SWG_FN real pivot_guard(real sp, uint32_t& cnt) {
  if (u_abs(sp) <= real(1.0e-20f)) {
    ++cnt;
    return u_copysign(real(1.0e-20f), sp);
  }
  return sp;
}

}  // namespace detail

// =========================================================================================================
// 1. SwanGridCell (SWAN 41.51 SwanGridCell.ftn90:153-226)
// =========================================================================================================
SWG_FN UnstructCellGeom unstruct_cell_geom(int32_t v1_1b, int32_t v2_1b, int32_t v3_1b,
                                           const real* vx, const real* vy, real pi) {
  using namespace math::detail;
  UnstructCellGeom g{};
  g.v[0] = v1_1b;
  g.v[1] = v2_1b;
  g.v[2] = v3_1b;
  const int32_t i0 = v1_1b - 1;
  const int32_t i1 = v2_1b - 1;
  const int32_t i2 = v3_1b - 1;

  const real vec12x = sub_f(vx[i1], vx[i0]);
  const real vec12y = sub_f(vy[i1], vy[i0]);
  const real vec13x = sub_f(vx[i2], vx[i0]);
  const real vec13y = sub_f(vy[i2], vy[i0]);
  g.area = mul_f(real(0.5f), detail::u_abs(sub_f(mul_f(vec12x, vec13y), mul_f(vec13x, vec12y))));

  real dx1 = -vec12x;
  real dy1 = -vec12y;
  real dx2 = -vec13x;
  real dy2 = -vec13y;

  for (int32_t j = 0; j < 3; ++j) {
    const real det = sub_f(mul_f(dy2, dx1), mul_f(dy1, dx2));
    const real rdet = div_f(real(1.0f), det);
    g.rdx1[j] = mul_f(dy2, rdet);
    g.rdy1[j] = mul_f(-dx2, rdet);
    g.rdx2[j] = mul_f(-dy1, rdet);
    g.rdy2[j] = mul_f(dx1, rdet);

    real th1 = detail::atan2_strict_r(dy1, dx1);
    const real th2 = detail::atan2_strict_r(dy2, dx2);
    real thdiff = sub_f(th1, th2);
    // SwanGridCell.ftn90:186-190: guard bound avoids infinite loop on malformed NaN inputs
    for (int32_t guard = 0; guard < 8; ++guard) {
      if (detail::u_abs(thdiff) <= pi) break;
      th1 = sub_f(th1, mul_f(detail::u_copysign(real(2.0f), thdiff), pi));
      thdiff = sub_f(th1, th2);
    }
    g.th1[j] = th1;
    g.th2[j] = th2;

    // Exact rotation order (SwanGridCell.ftn90:195-198)
    dx1 = sub_f(dx2, dx1);
    dy1 = sub_f(dy2, dy1);
    dx2 = sub_f(dx1, dx2);
    dy2 = sub_f(dy1, dy2);
  }

  // Centroid (SwanGridCell.ftn90:216-226)
  real xc = real(0.0f);
  real yc = real(0.0f);
  xc = add_f(xc, vx[i0]);
  yc = add_f(yc, vy[i0]);
  xc = add_f(xc, vx[i1]);
  yc = add_f(yc, vy[i1]);
  xc = add_f(xc, vx[i2]);
  yc = add_f(yc, vy[i2]);
  g.cx = div_f(xc, real(3.0f));
  g.cy = div_f(yc, real(3.0f));
  return g;
}

// SWAN 41.51 SwanCompUnstruc.ftn90:835, 1348: exact accumulated sdir for 1-based swpdir of n sweeps.
SWG_FN real unstruct_sweep_sdir(real asort, real pi, real pi2, int32_t swpdir, int32_t n) {
  using namespace math::detail;
  const real rn = static_cast<real>(n);
  real sdir = add_f(asort, div_f(pi, rn));
  const real step = div_f(pi2, rn);
  for (int32_t s = 2; s <= swpdir; ++s) {
    sdir = add_f(sdir, step);
  }
  return sdir;
}

// SWAN 41.51 SwanCompUnstruc.ftn90:954-982: true when cell is NOT cycled in sweep swpdir of n sweeps.
SWG_FN bool unstruct_in_sweep(real th1, real th2, real asort, real pi, real pi2,
                              int32_t swpdir, int32_t n, real sdir) {
  using namespace math::detail;
  if (th1 < asort && th2 < asort) {
    th1 = add_f(th1, pi2);
    th2 = add_f(th2, pi2);
  }
  const real asort_p = add_f(asort, pi2);
  if (th1 > asort_p && th2 > asort_p) {
    th1 = sub_f(th1, pi2);
    th2 = sub_f(th2, pi2);
  }
  const real half_span = div_f(pi, static_cast<real>(n));
  real thmin = sub_f(sdir, half_span);
  real thmax = add_f(sdir, half_span);
  if (th1 < asort && swpdir == n) {
    thmin = sub_f(thmin, pi2);
    thmax = sub_f(thmax, pi2);
  }
  if (th2 > asort_p && swpdir == 1) {
    thmin = add_f(thmin, pi2);
    thmax = add_f(thmax, pi2);
  }
  if ((thmin < th1 && thmax < th1) || (thmin > th2 && thmax > th2)) return false;
  return true;
}

// =========================================================================================================
// 2. SwanGradDepthorK (SWAN 41.51 SwanGradDepthorK.ftn90:111-390)
//    SWAN's own DOUBLE PRECISION site: area, x0, y0, x1, y1 are double!
// =========================================================================================================
template <bool kMutants = false>
SWG_FN void unstruct_grad_depth_or_k(int32_t ivert0, int32_t msc, int32_t irefr, int32_t itfre,
                                     int32_t icur, int32_t pnums32, int32_t kspher, real depmin,
                                     real grav, real degrad, real lendeg, real yoffs,
                                     const int32_t* vcell_ptr, const int32_t* vcell,
                                     const int32_t* vnextcell, const int32_t* vmarker,
                                     const real* vert_y, const real* coslat_opt,
                                     const UnstructCellGeom* cells, const real* dep2,
                                     const real* spcsig, int32_t mutant,
                                     real& dhdx, real& dhdy, real* dkdx, real* dkdy) {
  using namespace math::detail;
  dhdx = real(0.0f);
  dhdy = real(0.0f);
  if (dkdx && dkdy) {
    for (int32_t is = 0; is < msc; ++is) {
      dkdx[is] = real(0.0f);
      dkdy[is] = real(0.0f);
    }
  }
  if (irefr == 0 && (itfre == 0 || icur == 0)) return;
  if (vmarker[ivert0] == 1) return;  // boundary vertex (SwanGradDepthorK.ftn90:128)

  const int32_t ptr_lo = vcell_ptr[ivert0];
  const int32_t ptr_hi = vcell_ptr[ivert0 + 1];

  // Part 1: depth gradient (SwanGradDepthorK.ftn90:130-236)
  if ((irefr != 0 && pnums32 == 0) || (itfre != 0 && icur != 0)) {
    double area = 0.0;
    bool dry_hit = false;
    for (int32_t k = ptr_lo; k < ptr_hi; ++k) {
      const int32_t icell = vcell[k];
      const UnstructCellGeom& c0 = cells[icell];
      const real d0 = dep2[c0.v[0] - 1];
      const real d1 = dep2[c0.v[1] - 1];
      const real d2 = dep2[c0.v[2] - 1];
      if (d0 <= depmin || d1 <= depmin || d2 <= depmin) {
        dry_hit = true;
        break;
      }
      const double x0 = static_cast<double>(c0.cx);
      const double y0 = static_cast<double>(c0.cy);
      const real h0 = div_f(add_f(add_f(d0, d1), d2), real(3.0f));

      const int32_t jcell = vnextcell[k];
      if (jcell < 0) {
        dry_hit = true;
        break;
      }
      const UnstructCellGeom& c1 = cells[jcell];
      const real e0 = dep2[c1.v[0] - 1];
      const real e1 = dep2[c1.v[1] - 1];
      const real e2 = dep2[c1.v[2] - 1];
      if (e0 <= depmin || e1 <= depmin || e2 <= depmin) {
        dry_hit = true;
        break;
      }
      const double x1 = static_cast<double>(c1.cx);
      const double y1 = static_cast<double>(c1.cy);
      const real h1 = div_f(add_f(add_f(e0, e1), e2), real(3.0f));

      // SwanGradDepthorK.ftn90:194-202 (left-to-right non-contracted)
      area = sub_d(add_d(area, mul_d(x0, y1)), mul_d(x1, y0));
      dhdx = add_f(dhdx, mul_f(add_f(h0, h1), d2f_rn(sub_d(y1, y0))));
      dhdy = add_f(dhdy, mul_f(add_f(h0, h1), d2f_rn(sub_d(x1, x0))));
    }
    if (dry_hit) {
      dhdx = real(0.0f);
      dhdy = real(0.0f);
    } else if (!(area > 0.0)) {
      return;  // SwanGradDepthorK.ftn90:212-216 (returns early, leaves dhdx/dhdy as accumulated)
    } else {
      const real rarea = d2f_rn(area);
      dhdx = div_f(dhdx, rarea);
      dhdy = div_f(-dhdy, rarea);
      if constexpr (kMutants) {
        if (mutant == kUnsMutGradSignFlip) {
          dhdx = -dhdx;
          dhdy = -dhdy;
        }
      }
      if (kspher > 0) {
        const real cslat = coslat_opt ? coslat_opt[ivert0]
                                      : detail::cos_strict_r(mul_f(degrad, add_f(vert_y[ivert0], yoffs)));
        dhdx = div_f(dhdx, mul_f(cslat, lendeg));
        dhdy = div_f(dhdy, lendeg);
      }
    }
  }

  // Part 2: wave number gradient (SwanGradDepthorK.ftn90:238-388)
  if (irefr != 0 && pnums32 == 1 && dkdx && dkdy) {
    double area = 0.0;
    bool dry_hit = false;
    for (int32_t k = ptr_lo; k < ptr_hi; ++k) {
      const int32_t icell = vcell[k];
      const UnstructCellGeom& c0 = cells[icell];
      const real d0 = dep2[c0.v[0] - 1];
      const real d1 = dep2[c0.v[1] - 1];
      const real d2 = dep2[c0.v[2] - 1];
      if (d0 <= depmin || d1 <= depmin || d2 <= depmin) {
        dry_hit = true;
        break;
      }
      const double x0 = static_cast<double>(c0.cx);
      const double y0 = static_cast<double>(c0.cy);

      const int32_t jcell = vnextcell[k];
      if (jcell < 0) {
        dry_hit = true;
        break;
      }
      const UnstructCellGeom& c1 = cells[jcell];
      const real e0 = dep2[c1.v[0] - 1];
      const real e1 = dep2[c1.v[1] - 1];
      const real e2 = dep2[c1.v[2] - 1];
      if (e0 <= depmin || e1 <= depmin || e2 <= depmin) {
        dry_hit = true;
        break;
      }
      const double x1 = static_cast<double>(c1.cx);
      const double y1 = static_cast<double>(c1.cy);

      area = sub_d(add_d(area, mul_d(x0, y1)), mul_d(x1, y0));
      const real dy = d2f_rn(sub_d(y1, y0));
      const real dx = d2f_rn(sub_d(x1, x0));
      for (int32_t is = 0; is < msc; ++is) {
        const real sig = spcsig[is];
        const real k0_a = phys::kscip1_point(sig, d0, grav).k;
        const real k0_b = phys::kscip1_point(sig, d1, grav).k;
        const real k0_c = phys::kscip1_point(sig, d2, grav).k;
        const real k0 = div_f(add_f(add_f(k0_a, k0_b), k0_c), real(3.0f));
        const real k1_a = phys::kscip1_point(sig, e0, grav).k;
        const real k1_b = phys::kscip1_point(sig, e1, grav).k;
        const real k1_c = phys::kscip1_point(sig, e2, grav).k;
        const real k1 = div_f(add_f(add_f(k1_a, k1_b), k1_c), real(3.0f));
        const real ks = add_f(k0, k1);
        dkdx[is] = add_f(dkdx[is], mul_f(ks, dy));
        dkdy[is] = add_f(dkdy[is], mul_f(ks, dx));
      }
    }
    if (dry_hit) {
      for (int32_t is = 0; is < msc; ++is) {
        dkdx[is] = real(0.0f);
        dkdy[is] = real(0.0f);
      }
    } else if (!(area > 0.0)) {
      return;
    } else {
      const real rarea = d2f_rn(area);
      const real cslat = (kspher > 0) ? (coslat_opt ? coslat_opt[ivert0]
                                                    : detail::cos_strict_r(mul_f(degrad, add_f(vert_y[ivert0], yoffs))))
                                      : real(1.0f);
      const real cl_ld = mul_f(cslat, lendeg);
      for (int32_t is = 0; is < msc; ++is) {
        real gx = div_f(dkdx[is], rarea);
        real gy = div_f(-dkdy[is], rarea);
        if constexpr (kMutants) {
          if (mutant == kUnsMutGradSignFlip) {
            gx = -gx;
            gy = -gy;
          }
        }
        if (kspher > 0) {
          gx = div_f(gx, cl_ld);
          gy = div_f(gy, lendeg);
        }
        dkdx[is] = gx;
        dkdy[is] = gy;
      }
    }
  }
}

// =========================================================================================================
// 3. SwanGradVel (SWAN 41.51 SwanGradVel.ftn90:111-251)
// =========================================================================================================
SWG_FN void unstruct_grad_vel(int32_t ivert0, int32_t irefr, int32_t itfre, int32_t kspher,
                              real depmin, real degrad, real lendeg, real yoffs,
                              const int32_t* vcell_ptr, const int32_t* vcell,
                              const int32_t* vnextcell, const int32_t* vmarker,
                              const real* vert_y, const real* coslat_opt,
                              const UnstructCellGeom* cells, const real* dep2,
                              const real* ux2, const real* uy2,
                              real& duxdx, real& duxdy, real& duydx, real& duydy) {
  using namespace math::detail;
  duxdx = real(0.0f);
  duxdy = real(0.0f);
  duydx = real(0.0f);
  duydy = real(0.0f);
  if (itfre == 0 && irefr == 0) return;
  if (vmarker[ivert0] == 1) return;

  const int32_t ptr_lo = vcell_ptr[ivert0];
  const int32_t ptr_hi = vcell_ptr[ivert0 + 1];
  double area = 0.0;
  bool dry_hit = false;
  for (int32_t k = ptr_lo; k < ptr_hi; ++k) {
    const int32_t icell = vcell[k];
    const UnstructCellGeom& c0 = cells[icell];
    const int32_t a0 = c0.v[0] - 1, a1 = c0.v[1] - 1, a2 = c0.v[2] - 1;
    if (dep2[a0] <= depmin || dep2[a1] <= depmin || dep2[a2] <= depmin) {
      dry_hit = true;
      break;
    }
    const double x0 = static_cast<double>(c0.cx);
    const double y0 = static_cast<double>(c0.cy);
    const real ux0 = div_f(add_f(add_f(ux2[a0], ux2[a1]), ux2[a2]), real(3.0f));
    const real uy0 = div_f(add_f(add_f(uy2[a0], uy2[a1]), uy2[a2]), real(3.0f));

    const int32_t jcell = vnextcell[k];
    if (jcell < 0) {
      dry_hit = true;
      break;
    }
    const UnstructCellGeom& c1 = cells[jcell];
    const int32_t b0 = c1.v[0] - 1, b1 = c1.v[1] - 1, b2 = c1.v[2] - 1;
    if (dep2[b0] <= depmin || dep2[b1] <= depmin || dep2[b2] <= depmin) {
      dry_hit = true;
      break;
    }
    const double x1 = static_cast<double>(c1.cx);
    const double y1 = static_cast<double>(c1.cy);
    const real ux1 = div_f(add_f(add_f(ux2[b0], ux2[b1]), ux2[b2]), real(3.0f));
    const real uy1 = div_f(add_f(add_f(uy2[b0], uy2[b1]), uy2[b2]), real(3.0f));

    area = sub_d(add_d(area, mul_d(x0, y1)), mul_d(x1, y0));
    const real dy = d2f_rn(sub_d(y1, y0));
    const real dx = d2f_rn(sub_d(x1, x0));
    duxdx = add_f(duxdx, mul_f(add_f(ux0, ux1), dy));
    duydx = add_f(duydx, mul_f(add_f(uy0, uy1), dy));
    duxdy = add_f(duxdy, mul_f(add_f(ux0, ux1), dx));
    duydy = add_f(duydy, mul_f(add_f(uy0, uy1), dx));
  }
  if (dry_hit) {
    duxdx = real(0.0f);
    duxdy = real(0.0f);
    duydx = real(0.0f);
    duydy = real(0.0f);
    return;
  }
  if (!(area > 0.0)) return;
  const real rarea = d2f_rn(area);
  duxdx = div_f(duxdx, rarea);
  duxdy = div_f(-duxdy, rarea);
  duydx = div_f(duydx, rarea);
  duydy = div_f(-duydy, rarea);
  if (kspher > 0) {
    const real cslat = coslat_opt ? coslat_opt[ivert0]
                                  : detail::cos_strict_r(mul_f(degrad, add_f(vert_y[ivert0], yoffs)));
    const real cl_ld = mul_f(cslat, lendeg);
    duxdx = div_f(duxdx, cl_ld);
    duxdy = div_f(duxdy, lendeg);
    duydx = div_f(duydx, cl_ld);
    duydy = div_f(duydy, lendeg);
  }
}

// =========================================================================================================
// 4. SwanDispParm (SWAN 41.51 SwanDispParm.ftn90:84-110, IMUD = 0)
// =========================================================================================================
template <class Lane>
SWG_FN void unstruct_disp_parm(const int32_t vs0[3], int32_t msc, real depmin, real grav,
                               const real* dep2, const real* spcsig,
                               real* kwave, real* cgo, Lane& lane) {
  lane.for_bins(3 * msc, [=](int32_t idx) {
    const int32_t ic = idx / msc;
    const int32_t is = idx - ic * msc;
    const real deploc = dep2[vs0[ic]];
    if (deploc > depmin) {
      const phys::DispParams dp = phys::kscip1_point(spcsig[is], deploc, grav);
      kwave[idx] = dp.k;
      cgo[idx] = dp.cg;
    } else {
      kwave[idx] = real(-1.0f);
      cgo[idx] = real(0.0f);
    }
  });
}

// =========================================================================================================
// 5. SwanPropvelX (SWAN 41.51 SwanPropvelX.ftn90:81-115, IDIFFR = 0)
// =========================================================================================================
template <class Lane>
SWG_FN void unstruct_propvel_x(const int32_t vs0[3], int32_t mdc, int32_t msc, int32_t icur,
                               const real* cgo, const real* ecos, const real* esin,
                               const real* ux2, const real* uy2,
                               real* cax, real* cay, Lane& lane) {
  using namespace math::detail;
  const int32_t nb = mdc * msc;
  lane.for_bins(3 * nb, [=](int32_t idx) {
    const int32_t ic = idx / nb;
    const int32_t rem = idx - ic * nb;
    const int32_t is = rem / mdc;
    const int32_t id = rem - is * mdc;
    const real cg = cgo[ic * msc + is];
    real cx = mul_f(cg, ecos[id]);
    real cy = mul_f(cg, esin[id]);
    if (icur != 0 && ux2 && uy2) {
      cx = add_f(cx, ux2[vs0[ic]]);
      cy = add_f(cy, uy2[vs0[ic]]);
    }
    cax[idx] = cx;
    cay[idx] = cy;
  });
}

// =========================================================================================================
// 6. SwanSweepSel (SWAN 41.51 SwanSweepSel.ftn90:133-374) — executed by leader (small MDC*MSC loop)
// =========================================================================================================
struct UnstructSweepBounds {
  int32_t iddlow = 9999;
  int32_t iddtop = -9999;
  int32_t idtot = 0;
  int32_t isslow = 9999;
  int32_t isstop = -9999;
  int32_t istot = 0;
};

SWG_FN UnstructSweepBounds unstruct_sweep_sel(int32_t mdc, int32_t msc, int32_t icur, int32_t fulcir,
                                              const real* cax, const real* cay,
                                              real rdx0, real rdx1, real rdy0, real rdy1,
                                              int32_t* idcmin, int32_t* idcmax,
                                              real* anybin, int32_t* iscmin, int32_t* iscmax) {
  using namespace math::detail;
  UnstructSweepBounds b;
  b.iddlow = 9999;
  b.iddtop = -9999;
  b.idtot = 1;
  b.isslow = 9999;
  b.isstop = -9999;
  b.istot = 1;

  for (int32_t is = 0; is < msc; ++is) {
    idcmin[is] = 0;
    idcmax[is] = 0;
    for (int32_t id = 0; id < mdc; ++id) anybin[id + is * mdc] = real(0.0f);
  }
  for (int32_t id = 0; id < mdc; ++id) {
    iscmin[id] = 1;
    iscmax[id] = 1;
  }

  for (int32_t is = 0; is < msc; ++is) {
    int32_t idsum = 0;
    if (is == 0 || icur != 0) {
      for (int32_t id = 0; id < mdc; ++id) {
        const int32_t bi = id + is * mdc;
        const real caxloc = add_f(mul_f(cax[bi], rdx0), mul_f(cay[bi], rdy0));
        const real cayloc = add_f(mul_f(cax[bi], rdx1), mul_f(cay[bi], rdy1));
        if (caxloc >= real(0.0f) && cayloc >= real(0.0f)) {
          anybin[bi] = real(1.0f);
          ++idsum;
          if (is + 1 < b.isslow) b.isslow = is + 1;
          if (is + 1 > b.isstop) b.isstop = is + 1;
        }
      }
    } else {
      for (int32_t id = 0; id < mdc; ++id) {
        const real a0 = anybin[id];
        anybin[id + is * mdc] = a0;
        if (a0 != real(0.0f)) {
          ++idsum;
          if (is + 1 > b.isstop) b.isstop = is + 1;
        }
      }
    }

    int32_t idclow = 0;
    int32_t idchgh = 0;
    for (int32_t id = 0; id < mdc; ++id) {
      bool lowbin = false;
      bool hghbin = false;
      if (anybin[id + is * mdc] != real(0.0f)) {
        if (id == 0) {
          if (fulcir != 0) {
            if (anybin[(mdc - 1) + is * mdc] == real(0.0f)) lowbin = true;
          } else {
            lowbin = true;
          }
        } else {
          if (anybin[(id - 1) + is * mdc] == real(0.0f)) lowbin = true;
        }
        if (id == mdc - 1) {
          if (fulcir != 0) {
            if (anybin[0 + is * mdc] == real(0.0f)) hghbin = true;
          } else {
            hghbin = true;
          }
        } else {
          if (anybin[(id + 1) + is * mdc] == real(0.0f)) hghbin = true;
        }
      }
      if (lowbin) idclow = id + 1;
      if (hghbin) idchgh = id + 1;
    }

    idcmin[is] = 1;
    idcmax[is] = mdc;
    if (idsum == 0) {
      idcmin[is] = 9;
      idcmax[is] = -9;
    } else if (idsum != mdc) {
      if (idclow > idchgh) idclow = idclow - mdc;
      idcmin[is] = idclow;
      idcmax[is] = idchgh;
    }

    if (idsum != 0) {
      if (idcmin[is] < b.iddlow) b.iddlow = idcmin[is];
      if (idcmax[is] > b.iddtop) b.iddtop = idcmax[is];
    }
  }

  if (b.iddlow != 9999) {
    b.idtot = b.iddtop - b.iddlow + 1;
    if (icur > 0 && b.idtot < 3) {
      b.iddtop = b.iddtop + 1;
      if (b.idtot == 1) b.iddlow = b.iddlow - 1;
      b.idtot = 3;
    }
  } else {
    b.idtot = 0;
  }

  if (b.idtot > mdc) {
    b.iddlow = 1;
    b.iddtop = mdc;
    b.idtot = mdc;
  }

  if (b.isslow != 9999) {
    b.isslow = 1;
    if (icur > 0) {
      const int32_t m4 = msc < 4 ? msc : 4;
      if (m4 > b.isstop) b.isstop = m4;
    }
    b.istot = b.isstop - b.isslow + 1;
  } else {
    b.istot = 0;
  }

  if (b.idtot > 0) {
    for (int32_t iddum = b.iddlow; iddum <= b.iddtop; ++iddum) {
      const int32_t id0 = detail::u_wrap_id0(iddum, mdc);
      bool lowbin = false;
      int32_t isclow = 1, ischgh = 1;
      for (int32_t is = 0; is < msc; ++is) {
        if (anybin[id0 + is * mdc] != real(0.0f)) {
          if (!lowbin) {
            isclow = is + 1;
            lowbin = true;
          }
          ischgh = is + 1;
        }
      }
      if (lowbin) {
        iscmin[id0] = isclow;
        iscmax[id0] = ischgh;
      } else {
        iscmin[id0] = 0;
        iscmax[id0] = 0;
      }
    }
  }
  return b;
}

// =========================================================================================================
// 7. SwanPropvelS (SWAN 41.51 SwanPropvelS.ftn90:149-334)
// =========================================================================================================
template <bool kMutants = false, class Lane>
SWG_FN void unstruct_propvel_s(const int32_t vs0[3], int32_t mdc, int32_t msc,
                               int32_t irefr, int32_t itfre, int32_t dyndep, int32_t icur,
                               int32_t kspher, int32_t iddlow, int32_t iddtop,
                               real depmin, real ddir, real frintf, real pi2,
                               real degrad, real rearth, real yoffs, double rdtim,
                               const real pnums[36], const real* ux2, const real* uy2,
                               const real* dep1, const real* dep2,
                               const real* vert_y, const real* tanlat_opt,
                               const real* cax, const real* cay,
                               const real* kwave, const real* cgo, const real* spcsig,
                               const real* ecos, const real* esin,
                               const real* coscos, const real* sincos, const real* sinsin,
                               real rdx0, real rdx1, real rdy0, real rdy1,
                               real dhdx, real dhdy, const real* dkdx, const real* dkdy,
                               real duxdx, real duxdy, real duydx, real duydy,
                               int32_t mutant, real* cad, real* cas,
                               uint32_t& cad_clamps, uint32_t& cas_clamps, Lane& lane) {
  using namespace math::detail;
  const int32_t nb = mdc * msc;
  lane.for_bins(nb, [=](int32_t i) {
    cad[i] = real(0.0f);
    cas[i] = real(0.0f);
  });
  lane.barrier();

  if ((itfre == 0 || (dyndep == 0 && icur == 0)) && irefr == 0) return;

  const int32_t iv0 = vs0[0], iv1 = vs0[1], iv2 = vs0[2];
  const real d0 = dep2[iv0], d1 = dep2[iv1], d2 = dep2[iv2];
  if (d0 <= depmin || d1 <= depmin || d2 <= depmin) return;

  const int32_t id_span = (iddtop + 1) - (iddlow - 1) + 1;

  // Sigma-space velocity CAS (SwanPropvelS.ftn90:175-238)
  if (itfre != 0 && (dyndep != 0 || icur != 0)) {
    const real cs2 = (dyndep != 0 && dep1) ? d2f_rn(mul_d(static_cast<double>(sub_f(d0, dep1[iv0])), rdtim)) : real(0.0f);
    const real cs3 = (icur != 0 && ux2) ? mul_f(ux2[iv0], dhdx) : real(0.0f);
    const real cs4 = (icur != 0 && uy2) ? mul_f(uy2[iv0], dhdy) : real(0.0f);
    const bool do_cfl = (static_cast<int32_t>(pnums[32]) == 1);
    const real alpha_s = pnums[33];
    const real rdx_s = add_f(rdx0, rdx1);
    const real rdy_s = add_f(rdy0, rdy1);

    lane.for_bins(msc, [&](int32_t is) {
      const real kd = detail::u_min(real(30.0f), mul_f(kwave[is], d0));
      const real cs1 = div_f(mul_f(kwave[is], spcsig[is]), detail::sinh_strict_r(mul_f(real(2.0f), kd)));
      const real cs5 = mul_f(-cgo[is], kwave[is]);
      const real cs6 = mul_f(cs1, cs2);
      const real cs7 = mul_f(cs1, add_f(cs3, cs4));
      const real cs8 = mul_f(cs5, duxdx);
      const real cs9 = mul_f(cs5, add_f(duxdy, duydx));
      const real cs10 = mul_f(cs5, duydy);
      const real fac2 = mul_f(mul_f(alpha_s, frintf), spcsig[is]);

      for (int32_t k = 0; k < id_span; ++k) {
        const int32_t id0 = detail::u_wrap_id0((iddlow - 1) + k, mdc);
        const int32_t bi = id0 + is * mdc;
        real v = cs6;
        if (icur != 0) {
          v = add_f(add_f(add_f(add_f(v, cs7), mul_f(coscos[id0], cs8)), mul_f(sincos[id0], cs9)),
                    mul_f(sinsin[id0], cs10));
        }
        if (do_cfl) {
          const real fac = mul_f(fac2, add_f(detail::u_abs(mul_f(rdx_s, cax[bi])),
                                             detail::u_abs(mul_f(rdy_s, cay[bi]))));
          const real av = detail::u_abs(v);
          if (av > fac) {
            v = div_f(mul_f(v, fac), av);
            ++cas_clamps;
          }
        }
        cas[bi] = v;
      }
    });
    lane.barrier();
  }

  // Theta-space velocity CAD (SwanPropvelS.ftn90:242-333)
  if (irefr != 0) {
    const int32_t p32 = static_cast<int32_t>(pnums[31]);
    lane.for_bins(msc, [=](int32_t is) {
      real cd2, cd3;
      if (p32 == 0) {
        const real kd = detail::u_min(real(30.0f), mul_f(kwave[is], d0));
        const real cd1 = div_f(spcsig[is], detail::sinh_strict_r(mul_f(real(2.0f), kd)));
        cd2 = mul_f(cd1, dhdx);
        cd3 = mul_f(cd1, dhdy);
      } else {
        const real cd1 = div_f(-cgo[is], kwave[is]);
        cd2 = mul_f(cd1, dkdx[is]);
        cd3 = mul_f(cd1, dkdy[is]);
      }
      for (int32_t k = 0; k < id_span; ++k) {
        const int32_t id0 = detail::u_wrap_id0((iddlow - 1) + k, mdc);
        const int32_t bi = id0 + is * mdc;
        real v = sub_f(mul_f(esin[id0], cd2), mul_f(ecos[id0], cd3));
        if (icur != 0) {
          v = sub_f(add_f(add_f(v, mul_f(sincos[id0], sub_f(duxdx, duydy))), mul_f(sinsin[id0], duydx)),
                    mul_f(coscos[id0], duxdy));
        }
        cad[bi] = v;
      }
    });
    lane.barrier();

    // Spherical coordinates turning term (SwanPropvelS.ftn90:279-290 — all ID=1..MDC, IS=1..MSC!)
    const bool do_sph = (kspher > 0) && !(kMutants && mutant == kUnsMutSphTanlatDrop);
    if (do_sph) {
      const real tlat = tanlat_opt ? tanlat_opt[iv0]
                                   : detail::tan_strict_r(mul_f(degrad, add_f(vert_y[iv0], yoffs)));
      const real cd1 = div_f(tlat, rearth);
      lane.for_bins(nb, [=](int32_t bi) {
        const int32_t is = bi / mdc;
        const int32_t id0 = bi - is * mdc;
        const real cd2 = mul_f(cd1, ecos[id0]);
        const real proj = add_f(mul_f(cax[bi], ecos[id0]), mul_f(cay[bi], esin[id0]));
        cad[bi] = sub_f(cad[bi], mul_f(cd2, proj));
      });
      lane.barrier();
    }

    // Frequency-dependent refraction limiter (SwanPropvelS.ftn90:294-308)
    if (static_cast<int32_t>(pnums[28]) == 1) {
      const real frlim = mul_f(pi2, pnums[25]);
      const real pp = pnums[26];
      lane.for_bins(nb, [=](int32_t bi) {
        const int32_t is = bi / mdc;
        const real fac = detail::u_min(real(1.0f), math::strict::powf(div_f(spcsig[is], frlim), pp));
        cad[bi] = mul_f(fac, cad[bi]);
      });
      lane.barrier();
    }

    // Courant limiter on CAD (SwanPropvelS.ftn90:312-331)
    if (static_cast<int32_t>(pnums[34]) == 1) {
      const real fac2 = mul_f(pnums[35], ddir);
      const real rdx_s = add_f(rdx0, rdx1);
      const real rdy_s = add_f(rdy0, rdy1);
      lane.for_bins(msc, [&](int32_t is) {
        for (int32_t k = 0; k < id_span; ++k) {
          const int32_t id0 = detail::u_wrap_id0((iddlow - 1) + k, mdc);
          const int32_t bi = id0 + is * mdc;
          const real fac = mul_f(fac2, add_f(detail::u_abs(mul_f(rdx_s, cax[bi])),
                                             detail::u_abs(mul_f(rdy_s, cay[bi]))));
          const real av = detail::u_abs(cad[bi]);
          if (av > fac) {
            cad[bi] = div_f(mul_f(cad[bi], fac), av);
            ++cad_clamps;
          }
        }
      });
      lane.barrier();
    }
  }
}

// =========================================================================================================
// 8. SPREDT (SWAN 41.51 swancom5.ftn:4574-4602, NUMOBS = 0)
// =========================================================================================================
template <class Lane>
SWG_FN void unstruct_spredt(const int32_t vs0[3], int32_t mdc, int32_t nb, int32_t isstop,
                            int32_t acupda, const int32_t* idcmin, const int32_t* idcmax,
                            const real* anybin, const real* cax, const real* cay,
                            real rdx0, real rdx1, real rdy0, real rdy1,
                            real* ac2, Lane& lane) {
  using namespace math::detail;
  if (acupda == 0) return;
  const int64_t o0 = static_cast<int64_t>(vs0[0]) * nb;
  const int64_t o1 = static_cast<int64_t>(vs0[1]) * nb;
  const int64_t o2 = static_cast<int64_t>(vs0[2]) * nb;
  const real rdx_s = add_f(rdx0, rdx1);
  const real rdy_s = add_f(rdy0, rdy1);

  lane.for_bins(isstop, [=](int32_t is) {
    for (int32_t iddum = idcmin[is]; iddum <= idcmax[is]; ++iddum) {
      const int32_t id0 = detail::u_wrap_id0(iddum, mdc);
      const int32_t bi = id0 + is * mdc;
      if (anybin[bi] == real(0.0f)) continue;
      const real cden = add_f(mul_f(rdx0, cax[bi]), mul_f(rdy0, cay[bi]));
      const real cnum = add_f(mul_f(rdx_s, cax[bi]), mul_f(rdy_s, cay[bi]));
      const real weig1 = div_f(cden, cnum);
      const real weig2 = sub_f(real(1.0f), weig1);
      const real fac_a = mul_f(weig1, ac2[o1 + bi]);
      const real fac_b = mul_f(weig2, ac2[o2 + bi]);
      const real s = add_f(fac_a, fac_b);
      ac2[o0 + bi] = s > real(0.0f) ? s : real(0.0f);
    }
  });
  lane.barrier();
}

// =========================================================================================================
// 9. SwanTranspX (SWAN 41.51 SwanTranspX.ftn90:105-160, NUMOBS = 0 -> obredf = 1)
// =========================================================================================================
template <bool kMutants = false, class Lane>
SWG_FN void unstruct_transp_x(const int32_t vs0[3], int32_t mdc, int32_t nb,
                              int32_t isslow, int32_t isstop, int32_t kspher,
                              int32_t nstatc, int32_t itermx, double rdtim,
                              real coslat0, real coslat1, real coslat2,
                              real rdx0, real rdx1, real rdy0, real rdy1,
                              const int32_t* idcmin, const int32_t* idcmax,
                              const real* cax, const real* cay,
                              const real* ac2, const real* ac1,
                              int32_t mutant, real* amat_d, real* rhs, Lane& lane) {
  using namespace math::detail;
  real fac1 = real(1.0f);
  real fac2 = real(1.0f);
  if (kspher != 0 && !(kMutants && mutant == kUnsMutSphCoslatDrop)) {
    fac1 = div_f(coslat1, coslat0);
    fac2 = div_f(coslat2, coslat0);
  }
  int32_t u1 = vs0[1];
  int32_t u2 = vs0[2];
  if constexpr (kMutants) {
    if (mutant == kUnsMutTranspSwapUpwind) {
      const int32_t tmp = u1;
      u1 = u2;
      u2 = tmp;
    }
  }
  const int64_t o0 = static_cast<int64_t>(vs0[0]) * nb;
  const int64_t o1 = static_cast<int64_t>(u1) * nb;
  const int64_t o2 = static_cast<int64_t>(u2) * nb;
  const real rdx_s = add_f(rdx0, rdx1);
  const real rdy_s = add_f(rdy0, rdy1);
  const int32_t is_cnt = isstop - isslow + 1;
  if (is_cnt <= 0) return;

  lane.for_bins(is_cnt, [=](int32_t k) {
    const int32_t is = (isslow - 1) + k;
    for (int32_t iddum = idcmin[is]; iddum <= idcmax[is]; ++iddum) {
      const int32_t id0 = detail::u_wrap_id0(iddum, mdc);
      const int32_t bi = id0 + is * mdc;
      const real asum = add_f(mul_f(rdx_s, cax[bi]), mul_f(rdy_s, cay[bi]));
      const real t1 = mul_f(add_f(mul_f(rdx0, cax[nb + bi]), mul_f(mul_f(rdy0, cay[nb + bi]), fac1)),
                            ac2[o1 + bi]);
      const real t2 = mul_f(add_f(mul_f(rdx1, cax[2 * nb + bi]), mul_f(mul_f(rdy1, cay[2 * nb + bi]), fac2)),
                            ac2[o2 + bi]);
      const real rsum = add_f(t1, t2);
      real ad = add_f(amat_d[bi], asum);
      real rh = add_f(rhs[bi], rsum);
      if (nstatc == 1) {
        const real acold = (itermx == 1 || !ac1) ? ac2[o0 + bi] : ac1[o0 + bi];
        ad = d2f_rn(add_d(static_cast<double>(ad), rdtim));
        rh = d2f_rn(add_d(static_cast<double>(rh), mul_d(static_cast<double>(acold), rdtim)));
      }
      amat_d[bi] = ad;
      rhs[bi] = rh;
    }
  });
  lane.barrier();
}

// =========================================================================================================
// 10. STRSD (SWAN 41.51 swancom5.ftn:3946-4038)
// =========================================================================================================
template <class Lane>
SWG_FN void unstruct_strsd(int32_t ivert0, int32_t mdc, int32_t nb, int32_t isstop,
                           int32_t fulcir, real ddir, real pnums6,
                           const int32_t* idcmin, const int32_t* idcmax,
                           const real* anybin, const real* cad, const real* ac2,
                           real* amat_l, real* amat_d, real* amat_u, real* rhs, Lane& lane) {
  using namespace math::detail;
  const real pnh = div_f(real(1.0f), mul_f(real(2.0f), ddir));
  const real pn1 = mul_f(sub_f(real(1.0f), pnums6), pnh);
  const real pn2 = mul_f(add_f(real(1.0f), pnums6), pnh);
  const int64_t o0 = static_cast<int64_t>(ivert0) * nb;

  lane.for_bins(isstop, [=](int32_t is) {
    for (int32_t iddum = idcmin[is]; iddum <= idcmax[is]; ++iddum) {
      const int32_t id0 = detail::u_wrap_id0(iddum, mdc);
      const int32_t bi = id0 + is * mdc;
      if (anybin[bi] == real(0.0f)) continue;
      const real c2 = cad[bi];

      int32_t iidm = 0;
      real c1 = c2, a1 = real(0.0f);
      bool bin1 = false;
      if (fulcir != 0 || id0 > 0) {
        const int32_t idm0 = detail::u_wrap_id0(iddum - 1, mdc);
        iidm = idm0 + 1;
        c1 = cad[idm0 + is * mdc];
        bin1 = (anybin[idm0 + is * mdc] != real(0.0f));
        if (!bin1) a1 = ac2[o0 + idm0 + is * mdc];
      }

      int32_t iidp = 0;
      real c3 = c2, a3 = real(0.0f);
      bool bin3 = false;
      if (fulcir != 0 || id0 < mdc - 1) {
        const int32_t idp0 = detail::u_wrap_id0(iddum + 1, mdc);
        iidp = idp0 + 1;
        c3 = cad[idp0 + is * mdc];
        bin3 = (anybin[idp0 + is * mdc] != real(0.0f));
        if (!bin3) a3 = ac2[o0 + idp0 + is * mdc];
      }

      real pcd1, pcd2, pcd3;
      if (c1 > real(1.0e-8f) && c2 > real(1.0e-8f)) {
        pcd1 = mul_f(pn2, c1);
        pcd2 = mul_f(pn1, c2);
      } else if (c1 < real(-1.0e-8f) && c2 < real(-1.0e-8f)) {
        pcd1 = mul_f(pn1, c1);
        pcd2 = mul_f(pn2, c2);
      } else {
        pcd1 = mul_f(pnh, c1);
        pcd2 = mul_f(pnh, c2);
      }

      real rhs12 = real(0.0f);
      real diag12;
      if (iidm == 0 && c2 < real(0.0f)) {
        diag12 = sub_f(-pcd1, pcd2);
      } else {
        diag12 = -pcd2;
        if (bin1) amat_l[bi] = sub_f(amat_l[bi], pcd1);
        else rhs12 = mul_f(pcd1, a1);
      }

      if (c2 > real(1.0e-8f) && c3 > real(1.0e-8f)) {
        pcd2 = mul_f(pn2, c2);
        pcd3 = mul_f(pn1, c3);
      } else if (c2 < real(-1.0e-8f) && c3 < real(-1.0e-8f)) {
        pcd2 = mul_f(pn1, c2);
        pcd3 = mul_f(pn2, c3);
      } else {
        pcd2 = mul_f(pnh, c2);
        pcd3 = mul_f(pnh, c3);
      }

      real rhs23 = real(0.0f);
      real diag23;
      if (iidp == 0 && c2 > real(0.0f)) {
        diag23 = add_f(pcd2, pcd3);
      } else {
        diag23 = pcd2;
        if (bin3) amat_u[bi] = add_f(amat_u[bi], pcd3);
        else rhs23 = mul_f(-pcd3, a3);
      }

      amat_d[bi] = add_f(add_f(amat_d[bi], diag12), diag23);
      rhs[bi] = add_f(add_f(rhs[bi], rhs12), rhs23);
    }
  });
  lane.barrier();
}

// =========================================================================================================
// 11. SOLPRE (SWAN 41.51 swancom1.ftn:6182-6225)
// =========================================================================================================
template <class Lane>
SWG_FN void unstruct_solpre(int32_t ivert0, int32_t mdc, int32_t msc, int32_t isstop,
                            int32_t nstatc, int32_t icur, int32_t fulcir, real alfa,
                            const int32_t* idcmin, const int32_t* idcmax,
                            const real* anybin, const real* spcsig, const real* ac2,
                            real* ac2old, real* amat_l, real* amat_d, real* amat_u, real* rhs,
                            Lane& lane) {
  using namespace math::detail;
  const int32_t nb = mdc * msc;
  const int64_t o0 = static_cast<int64_t>(ivert0) * nb;

  if (alfa > real(0.0f) && nstatc == 0) {
    lane.for_bins(isstop, [=](int32_t is) {
      const real as = mul_f(alfa, spcsig[is]);
      for (int32_t iddum = idcmin[is]; iddum <= idcmax[is]; ++iddum) {
        const int32_t id0 = detail::u_wrap_id0(iddum, mdc);
        const int32_t bi = id0 + is * mdc;
        amat_d[bi] = add_f(amat_d[bi], as);
        rhs[bi] = add_f(rhs[bi], mul_f(as, ac2[o0 + bi]));
      }
    });
    lane.barrier();
  }

  const bool reset_off = (icur == 1 || fulcir == 0);
  lane.for_bins(nb, [=](int32_t bi) {
    const real a = ac2[o0 + bi];
    if (reset_off && anybin[bi] == real(0.0f)) {
      amat_l[bi] = real(0.0f);
      amat_d[bi] = real(1.0f);
      amat_u[bi] = real(0.0f);
      rhs[bi] = a;
    }
    ac2old[bi] = a;
  });
  lane.barrier();
}

// =========================================================================================================
// 12. SOLMAT diagonal (SwanCompUnstruc.ftn90:1217-1228) & Thomas (swancom1.ftn:6418-6465)
// =========================================================================================================
template <class Lane>
SWG_FN void unstruct_solmat_diag(int32_t ivert0, int32_t mdc, int32_t msc,
                                 const int32_t* idcmin, const int32_t* idcmax,
                                 real* amat_d, real* rhs, real* ac2,
                                 uint32_t& piv_cnt, Lane& lane) {
  using namespace math::detail;
  const int64_t o0 = static_cast<int64_t>(ivert0) * (mdc * msc);
  lane.for_bins(msc, [&](int32_t is) {
    for (int32_t iddum = idcmin[is]; iddum <= idcmax[is]; ++iddum) {
      const int32_t id0 = detail::u_wrap_id0(iddum, mdc);
      const int32_t bi = id0 + is * mdc;
      const real rval2 = detail::pivot_guard(amat_d[bi], piv_cnt);
      ac2[o0 + bi] = div_f(rhs[bi], rval2);
    }
  });
  lane.barrier();
}

template <class Lane>
SWG_FN void unstruct_solmat_thomas(int32_t ivert0, int32_t mdc, int32_t msc,
                                   const int32_t* idcmin, const int32_t* idcmax,
                                   real* amat_l, real* amat_d, real* amat_u, real* rhs,
                                   real* ac2, uint32_t& piv_cnt, Lane& lane) {
  using namespace math::detail;
  const int64_t o0 = static_cast<int64_t>(ivert0) * (mdc * msc);
  lane.for_bins(msc, [&](int32_t is) {
    const int32_t lo = idcmin[is];
    const int32_t hi = idcmax[is];
    if (lo > hi) return;
    for (int32_t iddum = lo + 1; iddum <= hi; ++iddum) {
      const int32_t id = detail::u_wrap_id0(iddum, mdc);
      const int32_t idm1 = detail::u_wrap_id0(iddum - 1, mdc);
      const int32_t bi = id + is * mdc;
      const int32_t bm = idm1 + is * mdc;
      const real temp = div_f(amat_l[bi], detail::pivot_guard(amat_d[bm], piv_cnt));
      amat_d[bi] = sub_f(amat_d[bi], mul_f(temp, amat_u[bm]));
      rhs[bi] = sub_f(rhs[bi], mul_f(temp, rhs[bm]));
    }
    {
      const int32_t id = detail::u_wrap_id0(hi, mdc);
      const int32_t bi = id + is * mdc;
      const real temp = detail::pivot_guard(amat_d[bi], piv_cnt);
      ac2[o0 + bi] = div_f(rhs[bi], temp);
    }
    for (int32_t j = 1; j <= hi - lo; ++j) {
      const int32_t id = detail::u_wrap_id0(hi - j, mdc);
      const int32_t idp1 = detail::u_wrap_id0(hi - j + 1, mdc);
      const int32_t bi = id + is * mdc;
      const int32_t bp = idp1 + is * mdc;
      const real temp = detail::pivot_guard(amat_d[bi], piv_cnt);
      ac2[o0 + bi] = div_f(sub_f(rhs[bi], mul_f(amat_u[bi], ac2[o0 + bp])), temp);
    }
  });
  lane.barrier();
}

// =========================================================================================================
// 13. RESCALE (SWAN 41.51 swancom1.ftn:8289-8326)
// =========================================================================================================
template <class Lane>
SWG_FN void unstruct_rescale(int32_t ivert0, int32_t mdc, int32_t msc, int32_t isstop,
                             const int32_t* idcmin, const int32_t* idcmax, real* ac2,
                             uint32_t& neg_cnt, uint32_t& row_cnt, Lane& lane) {
  using namespace math::detail;
  const int64_t o0 = static_cast<int64_t>(ivert0) * (mdc * msc);
  lane.for_bins(isstop, [&](int32_t is) {
    const int32_t lo = idcmin[is];
    const int32_t hi = idcmax[is];
    if (lo > hi) return;
    real atot = real(0.0f);
    real atotp = real(0.0f);
    uint32_t neg = 0u;
    for (int32_t iddum = lo; iddum <= hi; ++iddum) {
      const int32_t id0 = detail::u_wrap_id0(iddum, mdc);
      const real a = ac2[o0 + id0 + is * mdc];
      atot = add_f(atot, a);
      if (a < real(0.0f)) ++neg;
      else atotp = add_f(atotp, a);
    }
    if (neg != 0u) {
      neg_cnt += neg;
      ++row_cnt;
      if (atotp < real(1.0e-15f)) atotp = real(1.0e-15f);
      const real factor = div_f(atot, atotp);
      for (int32_t iddum = lo; iddum <= hi; ++iddum) {
        const int32_t id0 = detail::u_wrap_id0(iddum, mdc);
        const int64_t idx = o0 + id0 + is * mdc;
        if (ac2[idx] < real(0.0f)) ac2[idx] = real(0.0f);
        if (factor >= real(0.0f)) ac2[idx] = mul_f(factor, ac2[idx]);
      }
    }
  });
  lane.barrier();
}

// =========================================================================================================
// 14. PHILIM (SWAN 41.51 swancom1.ftn:7978-8002)
// =========================================================================================================
template <bool kMutants = false, class Lane>
SWG_FN void unstruct_philim(int32_t ivert0, int32_t mdc, int32_t msc,
                            real pn20, real pn28, real qbloc, int32_t mutant,
                            const real* anybin, const real* spcsig, const real* kwave,
                            const real* cgo, const real* ac2old, real* ac2,
                            uint32_t& lim_up, uint32_t& lim_dn, Lane& lane) {
  using namespace math::detail;
  if constexpr (kMutants) {
    if (mutant == kUnsMutDisablePhilim) return;
  }
  if (msc <= 3 || !(pn20 < real(100.0f))) return;
  const int64_t o0 = static_cast<int64_t>(ivert0) * (mdc * msc);
  const bool low_on = (qbloc < pn28);
  lane.for_bins(mdc * msc, [&](int32_t bi) {
    if (anybin[bi] == real(0.0f)) return;
    const int32_t is = bi / mdc;
    const real k = kwave[is];
    const real k3 = mul_f(mul_f(k, k), k);
    const real num = mul_f(pn20, real(0.0081f));
    const real den = mul_f(mul_f(mul_f(real(2.0f), spcsig[is]), k3), cgo[is]);
    const real dac2mx = detail::u_abs(div_f(num, den));
    const real aold = ac2old[bi];
    real a = ac2[o0 + bi];
    const real hi_lim = add_f(aold, dac2mx);
    if (a > hi_lim) {
      a = hi_lim;
      ac2[o0 + bi] = a;
      ++lim_up;
    }
    if (low_on) {
      const real lo_lim = sub_f(aold, dac2mx);
      if (a < lo_lim) {
        ac2[o0 + bi] = lo_lim;
        ++lim_dn;
      }
    }
  });
  lane.barrier();
}

// =========================================================================================================
// 15. WINDP3 (SWAN 41.51 swancom3.ftn:1521-1536)
// =========================================================================================================
template <class Lane>
SWG_FN void unstruct_windp3(int32_t ivert0, int32_t mdc, int32_t msc, int32_t isstop,
                            const int32_t* idcmin, const int32_t* idcmax,
                            const real* alimw, const real* groww, real* ac2,
                            uint32_t& clamp_cnt, Lane& lane) {
  const int64_t o0 = static_cast<int64_t>(ivert0) * (mdc * msc);
  lane.for_bins(isstop, [&](int32_t is) {
    for (int32_t iddum = idcmin[is]; iddum <= idcmax[is]; ++iddum) {
      const int32_t id0 = detail::u_wrap_id0(iddum, mdc);
      const int32_t bi = id0 + is * mdc;
      const bool gw = (groww[bi] != real(0.0f));
      const real lim = alimw[bi];
      const real a = ac2[o0 + bi];
      if (gw && a > lim) {
        ac2[o0 + bi] = lim;
        ++clamp_cnt;
      }
      if (!gw && a < lim) {
        ac2[o0 + bi] = lim;
        ++clamp_cnt;
      }
    }
  });
  lane.barrier();
}

// =========================================================================================================
// 16. SwanConvStopc & SwanConvAccur per-vertex step (SWAN 41.51 SwanConvStopc.ftn90:139-267,
//     SwanConvAccur.ftn90:127-236)
// =========================================================================================================
SWG_FN int32_t unstruct_conv_stopc_vertex(int32_t iv0, int32_t mdc, int32_t msc,
                                          real pi2, real frintf, real ddir,
                                          real pn1, real pn2, real pn3, real pn15, real pn16,
                                          uint8_t active, const real* spcsig, const real* ac2,
                                          real* hscurr, real* hsprev, real* hsdifc,
                                          real* tmcurr, real* tmprev, real* tmdifc,
                                          real* delhs, real* deltm) {
  using namespace math::detail;
  if (delhs) delhs[iv0] = real(0.0f);
  if (deltm) deltm[iv0] = real(0.0f);
  if (active == 0u) {
    hscurr[iv0] = real(1.0e-20f);
    tmcurr[iv0] = real(1.0e-20f);
    return 0;
  }

  const real hsprev0 = detail::u_max(real(1.0e-20f), hsprev[iv0]);
  hsprev[iv0] = detail::u_max(real(1.0e-20f), hscurr[iv0]);
  const real tmprev0 = detail::u_max(real(1.0e-20f), tmprev[iv0]);
  tmprev[iv0] = detail::u_max(real(1.0e-20f), tmcurr[iv0]);

  const int64_t o0 = static_cast<int64_t>(iv0) * (mdc * msc);
  real m0 = real(0.0f);
  real m1 = real(0.0f);
  for (int32_t is = 0; is < msc; ++is) {
    const real s = spcsig[is];
    const real s2 = mul_f(s, s);
    for (int32_t id = 0; id < mdc; ++id) {
      const real fact = mul_f(s2, ac2[o0 + id + is * mdc]);
      m0 = add_f(m0, fact);
      m1 = add_f(m1, mul_f(fact, s));
    }
  }
  m0 = mul_f(mul_f(m0, frintf), ddir);
  m1 = mul_f(mul_f(m1, frintf), ddir);

  if (m0 > real(0.0f)) hscurr[iv0] = detail::u_max(real(1.0e-20f), mul_f(real(4.0f), sqrt_f(m0)));
  else hscurr[iv0] = real(1.0e-20f);

  if (m1 > real(0.0f)) tmcurr[iv0] = detail::u_max(real(1.0e-20f), mul_f(pi2, div_f(m0, m1)));
  else tmcurr[iv0] = real(1.0e-20f);

  const real hsabs = detail::u_abs(sub_f(hscurr[iv0], hsprev[iv0]));
  const real tmabs = detail::u_abs(sub_f(tmcurr[iv0], tmprev[iv0]));
  if (delhs) delhs[iv0] = hsabs;
  if (deltm) deltm[iv0] = tmabs;

  const real hsdif0 = hsdifc[iv0];
  hsdifc[iv0] = mul_f(real(0.5f), sub_f(hscurr[iv0], hsprev0));
  const real hscurv = detail::u_abs(sub_f(hsdifc[iv0], hsdif0));

  const real tmdif0 = tmdifc[iv0];
  tmdifc[iv0] = mul_f(real(0.5f), sub_f(tmcurr[iv0], tmprev0));
  const real tmcurv = detail::u_abs(sub_f(tmdifc[iv0], tmdif0));

  const real hsrel = mul_f(pn1, hscurr[iv0]);
  const real curvah = mul_f(pn15, hscurr[iv0]);
  const real tmrel = mul_f(pn1, tmcurr[iv0]);
  const real curvat = mul_f(pn16, tmcurr[iv0]);

  const bool lconv = ((hsabs <= pn2) || (hsabs <= hsrel && hscurv <= curvah)) &&
                     (tmcurv <= curvat && tmabs <= detail::u_max(tmrel, pn3));
  return lconv ? 1 : 0;
}

SWG_FN int32_t unstruct_conv_accur_vertex(int32_t iv0, int32_t mdc, int32_t msc,
                                          real pi2, real frintf, real ddir,
                                          real pn1, real pn15, real pn16,
                                          real hsmean, real tmmean,
                                          uint8_t active, const real* spcsig, const real* ac2,
                                          real* hscurr, real* tmcurr,
                                          real* delhs, real* deltm) {
  using namespace math::detail;
  if (delhs) delhs[iv0] = real(0.0f);
  if (deltm) deltm[iv0] = real(0.0f);
  if (active == 0u) {
    hscurr[iv0] = real(1.0e-20f);
    tmcurr[iv0] = real(1.0e-20f);
    return 0;
  }

  const real hsprev = detail::u_max(real(1.0e-20f), hscurr[iv0]);
  const real tmprev = detail::u_max(real(1.0e-20f), tmcurr[iv0]);

  const int64_t o0 = static_cast<int64_t>(iv0) * (mdc * msc);
  real m0 = real(0.0f);
  real m1 = real(0.0f);
  for (int32_t is = 0; is < msc; ++is) {
    const real s = spcsig[is];
    const real s2 = mul_f(s, s);
    for (int32_t id = 0; id < mdc; ++id) {
      const real fact = mul_f(s2, ac2[o0 + id + is * mdc]);
      m0 = add_f(m0, fact);
      m1 = add_f(m1, mul_f(fact, s));
    }
  }
  m0 = mul_f(mul_f(m0, frintf), ddir);
  m1 = mul_f(mul_f(m1, frintf), ddir);

  if (m0 > real(0.0f)) hscurr[iv0] = detail::u_max(real(1.0e-20f), mul_f(real(4.0f), sqrt_f(m0)));
  else hscurr[iv0] = real(1.0e-20f);

  if (m1 > real(0.0f)) tmcurr[iv0] = detail::u_max(real(1.0e-20f), mul_f(pi2, div_f(m0, m1)));
  else tmcurr[iv0] = real(1.0e-20f);

  const real hsabs = detail::u_abs(sub_f(hscurr[iv0], hsprev));
  const real tmabs = detail::u_abs(sub_f(tmcurr[iv0], tmprev));
  if (delhs) delhs[iv0] = hsabs;
  if (deltm) deltm[iv0] = tmabs;

  const real hsrel = mul_f(pn1, hsprev);
  const real hsoval = mul_f(pn15, hsmean);
  const real tmrel = mul_f(pn1, tmprev);
  const real tmoval = mul_f(pn16, tmmean);

  const bool lconv = (hsabs <= detail::u_max(hsrel, hsoval)) && (tmabs <= detail::u_max(tmrel, tmoval));
  return lconv ? 1 : 0;
}

SWG_FN real unstruct_conv_pct(int32_t npacc, int32_t nwetp) {
  using namespace math::detail;
  if (nwetp <= 0) return real(0.0f);
  const real ratio = div_f(mul_f(static_cast<real>(npacc), real(10000.0f)), static_cast<real>(nwetp));
  const int32_t c = static_cast<int32_t>(std::ceil(ratio));
  return div_f(static_cast<real>(c), real(100.0f));
}

}  // namespace unstruct
}  // namespace swg
