// Curvilinear computational grids (OPTG = 3, `CGRID CURVILINEAR` + `READGRID COORDINATES`) of the structured scheme.
//
// In SWAN 41.51 the structured propagation scheme is ALREADY written for a general (curvilinear) quadrilateral grid:
// SWGEOM derives the 2x2 inverse Jacobian RDX/RDY of every task from the coordinates of the stencil points 1, 2, 3, and
// SPROSD / SWPSEL / STRSXY / SORDUP only ever see RDX/RDY. A regular grid (OPTG = 1) is the special case in which
// XCGRID/YCGRID are built by SWAN itself. What OPTG = 3 changes for the point kernels is therefore:
//   (a) the coordinates are read from a file and shifted by the offset of the first valid point (a SWAN DOUBLE site),
//   (b) RDX(2) and RDY(1) are no longer zero (the metric rotates with the grid lines), so every metric product of the
//       scheme is live in both components, and
//   (c) the spherical (KSPHER = 1) scaling uses COSLAT of point 1 of the task only (not of the neighbours).
// This header holds those pieces as single-source point functions, in the oracle's operation order.
//
// Provenance:
//   SWAN 41.51 swanpre1.ftn:5246-5297     SWDIM   offset of the first valid point (IX outer, IY inner loop):
//                                                  XOFFS = XCGRID(IX,IY); XCGRID(IX,IY) = 0.  (first valid point)
//                                                  XCGRID(IX,IY) = REAL(XCGRID(IX,IY) - DBLE(XOFFS))  (all others)
//   SWAN 41.51 swancom1.ftn:3040-3062     SWOMPU  stencil IXCGRD/IYCGRD(1..7) (points 2,3 upwind; 4,5 downwind)
//   SWAN 41.51 swancom5.ftn:34-209        SWGEOM  DX1 = X1-X2, DY1 = Y1-Y2, DX2 = X1-X3, DY2 = Y1-Y3 (KREPTX = 0, 2D)
//                                                  DET = DY2*DX1 - DY1*DX2
//                                                  RDX(1) = DY2/DET, RDY(1) = -DX2/DET, RDX(2) = -DY1/DET, RDY(2) = DX1/DET
//                                                  KSPHER > 0: RDY(IXY) = RDY(IXY)/LENDEG,
//                                                              RDX(IXY) = RDX(IXY)/(COSLAT(1)*LENDEG), IXY = 1, 2
//   SWAN 41.51 swancom5.ftn:562-566       SWPSEL  CAXMID = CAX*RDX(1) + CAY*RDY(1), CAYMID = CAX*RDX(2) + CAY*RDY(2)
//   SWAN 41.51 swancom5.ftn:1486-1489,1496-1512,1571-1572  SPROSD  centred stencil gradient of a point field F:
//                                                  DFDX = 0.5*RDX(1)*(F5-F2) + 0.5*RDX(2)*(F4-F3)
//                                                  DFDY = 0.5*RDY(1)*(F5-F2) + 0.5*RDY(2)*(F4-F3)
//   SWAN 41.51 swancom5.ftn:1695-1696,1721-1722  SPROSD  CFL limiter weights |(RDX(1)+RDX(2))*CAX| + |(RDY(1)+RDY(2))*CAY|
//                                                  (PNUMS(33) / PNUMS(35); both default 0 = off, swanmain.ftn:1591-1594)
//
// Not covered (fail closed in the case admission, never guessed here):
//   * KREPTX > 0 (repeating grid) and ONED (VIRT = 1.E6) branches of SWGEOM (swancom5.ftn:141-169, 172-182):
//     a curvilinear grid can be neither.
//   * SPREDT `OPTG.EQ.3 .AND. CCURV` (swancom5.ftn:4508-4600): CCURV is the opt-in `PROP ... CURV` keyword
//     (swanpre1.ftn:2206), default .FALSE. (swanmain.ftn:1344); none of the m4 fixtures sets it.
//   * Exception values (`EXC` in CGRID CURVILINEAR, KGRPNT = 1 points inside the grid): handled by the existing
//     KCGRD = 1 task flags; the m4 fixtures contain no exception point.
#pragma once
#include <cstdint>

#include "core/fn.h"

namespace swg {
namespace phys {

// ---- host: grid preparation (SWAN DOUBLE site) --------------------------------------------------------------------
// SWAN 41.51 swanpre1.ftn:5296-5297 SWDIM: XCGRID(IX,IY) = REAL(XCGRID(IX,IY) - DBLE(XOFFS)).
// The subtraction is a SWAN DOUBLE site (both operands widened, one rounding back to REAL).
inline float curv_offset_coord(float coord, float offs) { return static_cast<float>(static_cast<double>(coord) - static_cast<double>(offs)); }

// SWAN 41.51 swanpre1.ftn:5246-5297 SWDIM, OPTG = 3, no exception points: the first point of the IX-outer /
// IY-inner loop (IX = 1, IY = 1) becomes the offset and is set to 0. exactly; every other point is shifted.
// xc, yc: (MXC, MYC) column-major (Fortran order, IX fastest), overwritten in place; returns the offsets.
inline void curv_apply_offsets(int32_t mxc, int32_t myc, float* xc, float* yc, float* xoffs, float* yoffs) {
  *xoffs = xc[0];
  *yoffs = yc[0];
  for (int32_t ix = 0; ix < mxc; ++ix)      // DO 62 IX = 1, MXC
    for (int32_t iy = 0; iy < myc; ++iy) {  // DO 61 IY = 1, MYC
      const int64_t g = static_cast<int64_t>(iy) * mxc + ix;
      if (g == 0) {
        xc[g] = 0.f;  // swanpre1.ftn:5293
        yc[g] = 0.f;  // swanpre1.ftn:5294
      } else {
        xc[g] = curv_offset_coord(xc[g], *xoffs);  // swanpre1.ftn:5296
        yc[g] = curv_offset_coord(yc[g], *yoffs);  // swanpre1.ftn:5297
      }
    }
}

// ---- stencil ------------------------------------------------------------------------------------------------------
// SWAN 41.51 swancom1.ftn:3040-3062 SWOMPU: IXCGRD/IYCGRD of the stencil points IC = 1..7 (1-based grid indices),
// written to ixc[ic-1], iyc[ic-1]. KSX/KSY = -1/+1 by sweep (upwind = IX+KSX, IY+KSY).
SWG_FN void curv_stencil(int32_t ix, int32_t iy, int32_t ksx, int32_t ksy, int32_t ixc[7], int32_t iyc[7]) {
  ixc[0] = ix;            iyc[0] = iy;             // IC = 1
  ixc[1] = ix + ksx;      iyc[1] = iy;             // IC = 2 (upwind in x)        swancom1.ftn:3044-3045
  ixc[2] = ix;            iyc[2] = iy + ksy;       // IC = 3 (upwind in y)        swancom1.ftn:3046-3047
  ixc[3] = ix;            iyc[3] = iy - ksy;       // IC = 4 (downwind in y)      swancom1.ftn:3048-3049
  ixc[4] = ix - ksx;      iyc[4] = iy;             // IC = 5 (downwind in x)      swancom1.ftn:3050-3051
  ixc[5] = ix + 2 * ksx;  iyc[5] = iy;             // IC = 6 (PROPSC >= 2)        swancom1.ftn:3058-3059
  ixc[6] = ix;            iyc[6] = iy + 2 * ksy;   // IC = 7 (PROPSC >= 2)        swancom1.ftn:3060-3061
}

// ---- SWGEOM metric -----------------------------------------------------------------------------------------------
// Result of SWGEOM for one task: RDX(1:2), RDY(1:2) (0-based here) and DET for diagnostics.
struct CurvMetric {
  real rdx[2];
  real rdy[2];
  real det;
};

// SWAN 41.51 swancom5.ftn:170-192 SWGEOM, KREPTX = 0, .NOT.ONED (KSPHER scaling separate, curv_sph_scale).
// x1,y1 = XCGRID/YCGRID(IXCGRD(1),IYCGRD(1)); x2,y2 of IC = 2; x3,y3 of IC = 3 (offset coordinates, REAL).
SWG_FN CurvMetric curv_swgeom(real x1, real y1, real x2, real y2, real x3, real y3) {
  const real dx1 = x1 - x2;  // swancom5.ftn:170 DX1 = XCGRID(1) - XCGRID(2)
  const real dy1 = y1 - y2;  // swancom5.ftn:171 DY1 = YCGRID(1) - YCGRID(2)
  const real dx2 = x1 - x3;  // swancom5.ftn:183 DX2 = XCGRID(1) - XCGRID(3)
  const real dy2 = y1 - y3;  // swancom5.ftn:184 DY2 = YCGRID(1) - YCGRID(3)
  CurvMetric m;
  m.det = dy2 * dx1 - dy1 * dx2;  // swancom5.ftn:188 DET = DY2*DX1 - DY1*DX2  (two products, then one subtraction)
  m.rdx[0] = dy2 / m.det;         // swancom5.ftn:189 RDX(1) =  DY2/DET
  m.rdy[0] = -dx2 / m.det;        // swancom5.ftn:190 RDY(1) = -DX2/DET   (negation exact: (-DX2)/DET == -(DX2/DET))
  m.rdx[1] = -dy1 / m.det;        // swancom5.ftn:191 RDX(2) = -DY1/DET
  m.rdy[1] = dx1 / m.det;         // swancom5.ftn:192 RDY(2) =  DX1/DET
  return m;
}

// SWAN 41.51 swancom5.ftn:197-206 SWGEOM, KSPHER > 0: COSLAT(1) = COS(DEGRAD*(YCGRID(IX1,IY1)+YOFFS)) of point 1
// (host table, phys/spherical.h sph_point_tables), then DO IXY = 1, 2: RDY(IXY) = RDY(IXY)/LENDEG;
// RDX(IXY) = RDX(IXY)/(COSLAT(1)*LENDEG)  — the IXY loop order is kept (rdy before rdx in each pass).
SWG_FN void curv_sph_scale(real coslat1, real lendeg, CurvMetric& m) {
  for (int32_t ixy = 0; ixy < 2; ++ixy) {
    m.rdy[ixy] = m.rdy[ixy] / lendeg;               // swancom5.ftn:204
    m.rdx[ixy] = m.rdx[ixy] / (coslat1 * lendeg);   // swancom5.ftn:205
  }
}

// Branch witness of OPTG = 3: the metric is rotated (an off-diagonal component is non-zero). On a regular grid with
// ALPC = 0 SWGEOM gives RDX(2) = RDY(1) = 0 exactly (DY1 = DX2 = 0), so a Cartesian control never reports true.
SWG_FN bool curv_is_rotated(const CurvMetric& m) { return m.rdx[1] != real(0) || m.rdy[0] != real(0); }

// ---- metric applications -----------------------------------------------------------------------------------------
// SWAN 41.51 swancom5.ftn:563-564 SWPSEL: projection of a propagation velocity on the two stencil directions.
//   CAXMID = CAX(ID,IS,1)*RDX(1) + CAY(ID,IS,1)*RDY(1)
//   CAYMID = CAX(ID,IS,1)*RDX(2) + CAY(ID,IS,1)*RDY(2)
SWG_FN real curv_caxmid(real cax, real cay, const CurvMetric& m) { return cax * m.rdx[0] + cay * m.rdy[0]; }
SWG_FN real curv_caymid(real cax, real cay, const CurvMetric& m) { return cax * m.rdx[1] + cay * m.rdy[1]; }

// SWAN 41.51 swancom5.ftn:565 SWPSEL: the bin belongs to the sweep when both projections are >= 0.
SWG_FN bool curv_in_sweep(real cax, real cay, const CurvMetric& m) {
  const real caxmid = curv_caxmid(cax, cay, m);
  const real caymid = curv_caymid(cax, cay, m);
  return caxmid >= real(0) && caymid >= real(0);
}

// SWAN 41.51 swancom5.ftn:1486-1489 (depth), 1496-1512 (currents), 1571-1572 (phase speed) SPROSD: centred gradient
// of a point field on the curvilinear stencil, f2..f5 = F at IC = 2..5. Fortran evaluates 0.5*RDX(1)*(F5-F2) as
// (0.5*RDX(1))*(F5-F2), left to right; the two terms are added last.
SWG_FN real curv_ddx(const CurvMetric& m, real f2, real f3, real f4, real f5) {
  return real(0.5) * m.rdx[0] * (f5 - f2) + real(0.5) * m.rdx[1] * (f4 - f3);
}
SWG_FN real curv_ddy(const CurvMetric& m, real f2, real f3, real f4, real f5) {
  return real(0.5) * m.rdy[0] * (f5 - f2) + real(0.5) * m.rdy[1] * (f4 - f3);
}

// SWAN 41.51 swancom5.ftn:1695-1696 (= 1721-1722) SPROSD CFL limiter weight (PNUMS(33)/PNUMS(35) = 1 only):
//   ABS((RDX(1)+RDX(2))*CAX(ID,IS,1)) + ABS((RDY(1)+RDY(2))*CAY(ID,IS,1))
SWG_FN real curv_cfl_weight(const CurvMetric& m, real cax, real cay) {
  const real a = (m.rdx[0] + m.rdx[1]) * cax;
  const real b = (m.rdy[0] + m.rdy[1]) * cay;
  return (a < real(0) ? -a : a) + (b < real(0) ? -b : b);
}

}  // namespace phys
}  // namespace swg
