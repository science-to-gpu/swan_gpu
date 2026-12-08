// Spherical coordinates (KSPHER > 0, COORDINATES SPHERICAL CCM) of the structured scheme.
// Provenance:
//   SWAN 41.51 swancom5.ftn:194-207   SWGEOM  COSLAT(IC) = COS(DEGRAD*(YCGRID(IX,IY)+YOFFS)); RDY /= LENDEG;
//                                             RDX /= (COSLAT(1)*LENDEG)
//   SWAN 41.51 swanpre1.ftn:828       LENDEG = REARTH * PI / 180.   (COORDINATES SPHERICAL)
//   SWAN 41.51 swanmain.ftn:1276      DEGRAD = PI/180.
//   SWAN 41.51 swanser.ftn:162-166    READXY: YOFFS = first y coordinate read (the CGRID origin)
//   SWAN 41.51 swancom5.ftn:1761-1930 DSPHER  CAD(ID,IS,1) -= (CAX*ECOS + CAY*ESIN) * ECOS*TANLAT/REARTH
//   SWAN 41.51 swancom1.ftn:3397-3404 SWOMPU  DSPHER only for IREFR /= 0
//   SWAN 41.51 swancom5.ftn:2151-2167 STRSXY  BSBT FXY2, spherical branch
//   SWAN 41.51 swancom5.ftn:2469-2533 SORDUP  FXY2, spherical branch (both XNUM arms are the same expression)
//
// COSLAT is task-private here (a per-point table, never module state, docs/measurements/M1B_FIXTURES.md §6):
// SWGEOM skips KCGRD(IC) = 1 and leaves a stale COSLAT(IC) in SWAN; the scheme multiplies it with
// AC2(...,1) = 0 only when the stencil slot is the permanent-dry point, and the transport tables already
// downgrade / exit such stencils (TTaskState flags), so the stale value is never read by a task.
// Q3 (L0025): DSPHER updates CAD for all MDC directions, also those SPROSD did not write. This port
// evaluates CAD only for the directions STRSD reads (the sector and its two neighbours); the Q3 canary
// (kWCanaryQ3Cad) materialises CAD with every other slot poisoned to sNaN and proves none is read.
#pragma once
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

#include "core/fn.h"
#include "core/policy.h"
#include "point/tmodel.h"

namespace swg {
namespace phys {

// --- host: per-point tables (GridEpoch) -----------------------------------------------------------------
// kgrpnt (MXC,MYC) column-major, ycgrid likewise; out arrays indexed by k-1 (k = KGRPNT, 1 = outside).
// Points outside the grid keep 0: no task reads them (see the header comment).
inline void sph_point_tables(int32_t mxc, int32_t myc, const int32_t* kgrpnt, const float* ycgrid, int32_t npoint, float pi, float yoffs,
                             std::vector<float>* coslat, std::vector<float>* tanlat) {
  coslat->assign(static_cast<size_t>(npoint), 0.f);
  tanlat->assign(static_cast<size_t>(npoint), 0.f);
  const float degrad = pi / 180.f;  // swanmain.ftn:1276
  for (int32_t iy = 0; iy < myc; ++iy)
    for (int32_t ix = 0; ix < mxc; ++ix) {
      const size_t g = static_cast<size_t>(iy) * static_cast<size_t>(mxc) + static_cast<size_t>(ix);
      const int32_t k = kgrpnt[g];
      if (k <= 1 || k > npoint) continue;
      const float arg = degrad * (ycgrid[g] + yoffs);
      (*coslat)[static_cast<size_t>(k - 1)] = std::cos(arg);  // swancom5.ftn:199-200 (cosf of the oracle's libm)
      (*tanlat)[static_cast<size_t>(k - 1)] = std::tan(arg);  // swancom5.ftn:1915 (tanf)
    }
}

// LENDEG = REARTH * PI / 180. (swanpre1.ftn:828)
inline float sph_lendeg(float rearth, float pi) { return rearth * pi / 180.f; }

// SWGEOM spherical scaling of the four metrics of a task (swancom5.ftn:202-205, IXY = 1, 2 in order).
inline void sph_scale_metrics(float coslat1, float lendeg, real rdx[2], real rdy[2]) {
  for (int ixy = 0; ixy < 2; ++ixy) {
    rdy[ixy] = rdy[ixy] / lendeg;
    rdx[ixy] = rdx[ixy] / (coslat1 * lendeg);
  }
}

// --- device ----------------------------------------------------------------------------------------------
// DSPHER CTTMP(ID) = ECOS(ID) * TANLAT / REARTH (swancom5.ftn:1918)
SWG_FN real sph_cttmp(real ecos, real tanlat, real rearth) { return ecos * tanlat / rearth; }

// CAD(ID,IS,1) after SPROSD and (optionally) DSPHER, recomputed in the transport form
// CAD = (CGO/CLOC1) * (ESIN*DCDX - ECOS*DCDY) = ca * (esin*cx - ecos*cy)   (transport_prep.h)
// DSPHER: CAD = CAD - (CAX*ECOS + CAY*ESIN) * CTTMP, CAX = CGO(IS,1)*ECOS, CAY = CGO(IS,1)*ESIN
SWG_FN real sph_cad(bool cadzero, real ca_is, real cx_is, real cy_is, real e, real c, real cgo1, bool dspher, real cttmp) {
  real cad = cadzero ? real(0) : ca_is * (e * cx_is - c * cy_is);
  if (dspher) {
    const real cax = cgo1 * c, cay = cgo1 * e;
    cad = cad - (cax * c + cay * e) * cttmp;
  }
  return cad;
}

// STRSXY BSBT FXY2, spherical (swancom5.ftn:2158-2166, TRSCF = 1 since NUMOBS = 0):
//   DO IC = 2, 3: FXY2 = FXY2 + RDX(IC-1)*CAX(IC)*TRSCF*AC2(IC) + RDY(IC-1)*CAY(IC)*TRSCF*AC2(IC)*COSLAT(IC)/COSLAT(1)
SWG_FN real sph_bsbt_fxy2(real rdx0, real rdx1, real rdy0, real rdy1, real cax2, real cay2, real a2, real cax3, real cay3, real a3, real cl1,
                          real cl2, real cl3, bool omit_coslat) {
  const real tcf = real(1);
  real fxy2 = real(0);
  if (omit_coslat) {
    fxy2 = fxy2 + rdx0 * cax2 * tcf * a2 + rdy0 * cay2 * tcf * a2;
    fxy2 = fxy2 + rdx1 * cax3 * tcf * a3 + rdy1 * cay3 * tcf * a3;
    return fxy2;
  }
  fxy2 = fxy2 + rdx0 * cax2 * tcf * a2 + rdy0 * cay2 * tcf * a2 * cl2 / cl1;
  fxy2 = fxy2 + rdx1 * cax3 * tcf * a3 + rdy1 * cay3 * tcf * a3 * cl3 / cl1;
  return fxy2;
}

// SORDUP FXY2, spherical (swancom5.ftn:2480-2489 = 2511-2520)
SWG_FN real sph_sordup_fxy2(real rdx0, real rdx1, real rdy0, real rdy1, real a2, real a3, real a6, real a7, real cax2, real cax3, real cax6,
                            real cax7, real cay2, real cay3, real cay6, real cay7, real cl1, real cl2, real cl3, real cl6, real cl7,
                            bool omit_coslat) {
  if (omit_coslat) {
    return a2 * cax2 * rdx0 * real(2.0) - a6 * cax6 * rdx0 * real(0.5) + a3 * cax3 * rdx1 * real(2.0) - a7 * cax7 * rdx1 * real(0.5) +
           (a2 * cay2 * rdy0 * real(2.0) - a6 * cay6 * rdy0 * real(0.5) + a3 * cay3 * rdy1 * real(2.0) - a7 * cay7 * rdy1 * real(0.5));
  }
  return a2 * cax2 * rdx0 * real(2.0) - a6 * cax6 * rdx0 * real(0.5) + a3 * cax3 * rdx1 * real(2.0) - a7 * cax7 * rdx1 * real(0.5) +
         (a2 * cay2 * rdy0 * cl2 * real(2.0) - a6 * cay6 * rdy0 * cl6 * real(0.5) + a3 * cay3 * rdy1 * cl3 * real(2.0) -
          a7 * cay7 * rdy1 * cl7 * real(0.5)) /
             cl1;
}

}  // namespace phys
}  // namespace swg
