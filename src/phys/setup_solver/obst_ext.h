// Extended obstacle routines closing #44 D-M4-SCOPE (complementing src/phys/obstacles.h):
//   - SwanFindObstacles       SwanFindObstacles.ftn90:88-143   unstructured face vs obstacle crossing table
//   - SWOMPU obstacle BSBT    swancom1.ftn:3157-3235           PROPSL=2 (NLINK=4) and PROPSL=3 (NLINK=10) fallback
//   - SPREDT                  swancom5.ftn:4508-4603           curvilinear (OPTG=3 && CCURV, KSPHER) + regular OBREDF
//   - SWOBST point primitive  swanser.ftn:2485-2548            disjoint per-(ix,iy) helper for GPU parity with SWOBST
//
// Reuses swg::phys::tcross, swg::phys::swan_cross_obstacle, swg::phys::ObstacleDesc, and swg::phys::obst_detail::cos_r
// from src/phys/obstacles.h (0 ULP CPU == CUDA). Single-source device subset (swg-kernels): zero STL/alloc/I/O.
#pragma once
#include <cstdint>

#include "core/fn.h"
#include "phys/obstacles.h"

namespace swg {
namespace phys {
namespace setup {

// ---------------------------------------------------------------------------------------------------------------
// SwanFindObstacles (SWAN 41.51 SwanFindObstacles.ftn90:88-143)
//
// Unstructured face crossing table cross(1:nfaces): 1-based sequence number of the LAST obstacle j in 1..numobs
// whose polyline segment crosses interior face iface (FMARKER /= 1), or 0 if no crossing.
// Face vertex indices face_v1/face_v2 are 1-based into vertx/verty.

SWG_FN int32_t swan_find_obstacles_face(int32_t iface0, int32_t fmarker_val, int32_t vb_1b, int32_t ve_1b,
                                        const real* vertx, const real* verty, int32_t numobs,
                                        const ObstacleDesc* obsts) {
  (void)iface0;
  if (fmarker_val == 1 || numobs <= 0 || obsts == nullptr) return 0;
  const real xv0 = vertx[vb_1b - 1];
  const real yv0 = verty[vb_1b - 1];
  const real xv1 = vertx[ve_1b - 1];
  const real yv1 = verty[ve_1b - 1];
  int32_t hit_id = 0;
  for (int32_t j = 1; j <= numobs; ++j) {
    const ObstacleDesc& ob = obsts[j - 1];
    if (ob.ncrpts < 2 || ob.xcrp == nullptr || ob.ycrp == nullptr) continue;
    real xobs0 = ob.xcrp[0];
    real yobs0 = ob.ycrp[0];
    for (int32_t k = 1; k < ob.ncrpts; ++k) {
      const real xobs1 = ob.xcrp[k];
      const real yobs1 = ob.ycrp[k];
      if (swan_cross_obstacle(xv0, xv1, yv0, yv1, xobs0, xobs1, yobs0, yobs1)) {
        hit_id = j;
      }
      xobs0 = xobs1;
      yobs0 = yobs1;
    }
  }
  return hit_id;
}

SWG_FN void swan_find_obstacles_serial(int32_t nfaces, const int32_t* fmarker, const int32_t* face_v1,
                                       const int32_t* face_v2, const real* vertx, const real* verty, int32_t numobs,
                                       const ObstacleDesc* obsts, int32_t* cross_out) {
  for (int32_t i = 0; i < nfaces; ++i) {
    cross_out[i] =
        swan_find_obstacles_face(i, fmarker[i], face_v1[i], face_v2[i], vertx, verty, numobs, obsts);
  }
}

// ---------------------------------------------------------------------------------------------------------------
// SWOBST per-point crossing computation (SWAN 41.51 swanser.ftn:2485-2548)
//
// Evaluates CROSS(1, icc) (link to ix-1) and CROSS(2, icc) (link to iy-1) for one wet point (ix, iy) (0-based)
// over all obstacles jj = 1..numobs in exact ascending order so the last crossing obstacle wins (identical to
// swobst_build_cross in src/phys/obstacles.h, but embarrassingly parallel over (ix, iy) with disjoint writes).

SWG_FN void swobst_point_cross(int32_t ix, int32_t iy, int32_t mxc, const int32_t* kgrpnt, const real* xcgrid,
                               const real* ycgrid, int32_t numobs, const ObstacleDesc* obsts, int32_t* cross_out) {
  const int32_t icc = kgrpnt[iy * mxc + ix];
  if (icc <= 1) return;
  int32_t c1 = 0;
  int32_t c2 = 0;
  const real x1 = xcgrid[iy * mxc + ix];
  const real y1 = ycgrid[iy * mxc + ix];
  const bool has_x = (ix > 0 && kgrpnt[iy * mxc + (ix - 1)] > 1);
  const bool has_y = (iy > 0 && kgrpnt[(iy - 1) * mxc + ix] > 1);
  const real x2x = has_x ? xcgrid[iy * mxc + (ix - 1)] : real(0.0f);
  const real y2x = has_x ? ycgrid[iy * mxc + (ix - 1)] : real(0.0f);
  const real x2y = has_y ? xcgrid[(iy - 1) * mxc + ix] : real(0.0f);
  const real y2y = has_y ? ycgrid[(iy - 1) * mxc + ix] : real(0.0f);
  for (int32_t jj = 1; jj <= numobs; ++jj) {
    const ObstacleDesc& ob = obsts[jj - 1];
    if (ob.ncrpts < 2 || ob.xcrp == nullptr || ob.ycrp == nullptr) continue;
    real x3 = ob.xcrp[0];
    real y3 = ob.ycrp[0];
    for (int32_t jp = 1; jp < ob.ncrpts; ++jp) {
      const real x4 = ob.xcrp[jp];
      const real y4 = ob.ycrp[jp];
      if (has_x && tcross(x1, x2x, x3, x4, y1, y2x, y3, y4)) c1 = jj;
      if (has_y && tcross(x1, x2y, x3, x4, y1, y2y, y3, y4)) c2 = jj;
      x3 = x4;
      y3 = y4;
    }
  }
  cross_out[(icc - 1) * 2 + 0] = c1;
  cross_out[(icc - 1) * 2 + 1] = c2;
}

// ---------------------------------------------------------------------------------------------------------------
// SWOMPU higher-order obstacle BSBT fallback (SWAN 41.51 swancom1.ftn:3157-3235)
//
// When NUMOBS /= 0 and PROPSL /= 1:
//   - PROPSL == 3 (S&L / 3rd order): check NLINK = 10 stencil links from CROSS(1:2, KCGRD(1..10))
//   - PROPSL == 2 (2nd order):       check NLINK = 4  stencil links from CROSS(1:2, KCGRD(1..7))
// If any LINK(ILINK) > 0, falls back to first-order BSBT (returns PROPSL = 1).
// kcgrd holds 1-based grid point indices (length >= 10 for PROPSL==3, >= 7 for PROPSL==2).
// cross is Fortran CROSS(1:2, 1:MCGRD): cross[(ind - 1) * 2 + (dir - 1)].

SWG_FN int32_t swompu_obstacle_bsbt_fallback(int32_t numobs, int32_t propsl, int32_t swpdir, const int32_t* kcgrd,
                                             const int32_t* cross, int32_t* links_out = nullptr,
                                             int32_t* nlink_out = nullptr) {
  int32_t nlink = 0;
  bool hit = false;
  auto chk = [&](int32_t dir1b, int32_t kc_slot1b) {
    const int32_t ind = kcgrd[kc_slot1b - 1];
    const int32_t v = cross[(ind - 1) * 2 + (dir1b - 1)];
    if (links_out != nullptr) links_out[nlink] = v;
    ++nlink;
    if (v > 0) hit = true;
  };

  if (numobs != 0 && propsl != 1) {
    if (propsl == 3) {
      if (swpdir == 1) {
        chk(1, 1); chk(2, 1); chk(1, 2); chk(2, 2); chk(1, 3);
        chk(2, 3); chk(2, 4); chk(1, 5); chk(1, 6); chk(2, 7);
      } else if (swpdir == 2) {
        chk(1, 2); chk(2, 1); chk(1, 6); chk(2, 2); chk(1, 10);
        chk(2, 3); chk(2, 4); chk(1, 1); chk(1, 8); chk(2, 7);
      } else if (swpdir == 3) {
        chk(1, 2); chk(2, 3); chk(1, 6); chk(2, 10); chk(1, 10);
        chk(2, 7); chk(2, 1); chk(1, 1); chk(1, 8); chk(2, 9);
      } else if (swpdir == 4) {
        chk(1, 1); chk(2, 3); chk(1, 2); chk(2, 10); chk(1, 3);
        chk(2, 7); chk(2, 1); chk(1, 5); chk(1, 6); chk(2, 9);
      }
    } else if (propsl == 2) {
      if (swpdir == 1) {
        chk(1, 1); chk(2, 1); chk(1, 2); chk(2, 3);
      } else if (swpdir == 2) {
        chk(1, 2); chk(2, 1); chk(1, 6); chk(2, 3);
      } else if (swpdir == 3) {
        chk(1, 2); chk(2, 3); chk(1, 6); chk(2, 7);
      } else if (swpdir == 4) {
        chk(1, 1); chk(2, 3); chk(1, 2); chk(2, 7);
      }
    }
    if (propsl > 1 && hit) propsl = 1;
  }
  if (nlink_out != nullptr) *nlink_out = nlink;
  return propsl;
}

// ---------------------------------------------------------------------------------------------------------------
// SPREDT — stationary first-iteration action predictor with curvilinear & obstacle branches
// (SWAN 41.51 swancom5.ftn:4508-4603)

struct SpredtConst {
  int32_t mxc = 0, myc = 0, mcgrd = 0, mdc = 0, msc = 0;
  int32_t optg = 1;    // OPTG (3 = curvilinear)
  int32_t ccurv = 0;   // CCURV (logical 0/1)
  int32_t kspher = 0;  // KSPHER (>0 spherical)
  int32_t numobs = 0;  // NUMOBS (>0 use OBREDF)
  int32_t acupda = 1;  // ACUPDA (logical 0/1: 0 = Mode Noupdate)
  real degrad = real(0.017453292519943295f);
  real yoffs = real(0.0f);
  real lendeg = real(111319.49079327358f);
};

// Predict AC2(:,:,kcgrd[0]) at one point (swpdir in 1..4).
// Layouts (all Fortran column-major):
//   XCGRID/YCGRID: (ix - 1) + mxc * (iy - 1)        (ixcgrd[0..2], iycgrd[0..2] are 1-based)
//   CAX/CAY:       (id - 1) + mdc * ((is - 1) + msc * (ic - 1))   (ic = 1..3)
//   OBREDF:        (id - 1) + mdc * ((is - 1) + msc * (k - 1))    (k = 1..2)
//   AC2:           (id - 1) + mdc * ((is - 1) + msc * (ind - 1))  (kcgrd[0..2] are 1-based)
//   ANYBIN:        (id - 1) + mdc * (is - 1)                      (0/1 byte)
//   IDCMIN/IDCMAX: is - 1 (1-based wrap indices as in Fortran)
SWG_FN void spredt_point(const SpredtConst& c, int32_t swpdir, int32_t isstop, const int32_t kcgrd[3],
                         const int32_t ixcgrd[3], const int32_t iycgrd[3], const real rdx[2], const real rdy[2],
                         const real* xcgrid, const real* ycgrid, const real* cax, const real* cay,
                         const int32_t* idcmin, const int32_t* idcmax, const uint8_t* anybin, const real* obredf,
                         real* ac2) {
  const int32_t bin_stride = c.mdc * c.msc;
  const real* cax1 = cax + 0 * bin_stride;
  const real* cax2 = cax + 1 * bin_stride;
  const real* cay1 = cay + 0 * bin_stride;
  const real* cay3 = cay + 2 * bin_stride;
  const real* obr1 = (c.numobs > 0 && obredf != nullptr) ? (obredf + 0 * bin_stride) : nullptr;
  const real* obr2 = (c.numobs > 0 && obredf != nullptr) ? (obredf + 1 * bin_stride) : nullptr;
  real* ac1 = ac2 + static_cast<size_t>(kcgrd[0] - 1) * static_cast<size_t>(bin_stride);
  const real* ac2_n = ac2 + static_cast<size_t>(kcgrd[1] - 1) * static_cast<size_t>(bin_stride);
  const real* ac3_n = ac2 + static_cast<size_t>(kcgrd[2] - 1) * static_cast<size_t>(bin_stride);

  if (c.optg == 3 && c.ccurv != 0) {
    // swancom5.ftn:4514-4571
    const int32_t g1 = (iycgrd[0] - 1) * c.mxc + (ixcgrd[0] - 1);
    const int32_t g2 = (iycgrd[1] - 1) * c.mxc + (ixcgrd[1] - 1);
    const int32_t g3 = (iycgrd[2] - 1) * c.mxc + (ixcgrd[2] - 1);
    real idx = real(1.0f) / (xcgrid[g1] - xcgrid[g2]);
    real idy = real(1.0f) / (ycgrid[g1] - ycgrid[g3]);
    if (c.kspher > 0) {
      const real clat = obst_detail::cos_r(c.degrad * (ycgrid[g1] + c.yoffs));
      idx = idx / (clat * c.lendeg);
      idy = idy / c.lendeg;
    }
    int32_t nid[4];
    int32_t idcum = 0;
    for (int32_t idir = 1; idir <= 4; ++idir) {
      nid[idir - 1] = (c.mdc * idir) / 4 - idcum;
      idcum = (c.mdc * idir) / 4;
    }
    int32_t idmin = c.mdc + 1;
    int32_t idmax = 0;
    int32_t idir = 1;
    int32_t ncurid = 0;
    for (int32_t id = 1; id <= c.mdc; ++id) {
      if (idir == swpdir) {
        if (id < idmin) idmin = id;
        if (id > idmax) idmax = id;
      }
      ++ncurid;
      if (ncurid >= nid[idir - 1]) {
        ++idir;
        ncurid = 0;
      }
    }
    for (int32_t is = 0; is < c.msc; ++is) {
      for (int32_t id1b = idmin; id1b <= idmax; ++id1b) {
        const int32_t off = (id1b - 1) + c.mdc * is;
        const real tcf1 = (obr1 != nullptr) ? obr1[off] : real(1.0f);
        const real tcf2 = (obr2 != nullptr) ? obr2[off] : real(1.0f);
        const real cden = idx * cax1[off] + idy * cay1[off];
        const real cnum = (((idx * cax2[off]) * tcf1) * ac2_n[off]) + (((idy * cay3[off]) * tcf2) * ac3_n[off]);
        if (c.acupda != 0) ac1[off] = cnum / cden;
      }
    }
  } else {
    // swancom5.ftn:4574-4602
    for (int32_t is = 0; is < isstop; ++is) {
      const int32_t lo = idcmin[is];
      const int32_t hi = idcmax[is];
      for (int32_t iddum = lo; iddum <= hi; ++iddum) {
        // Fortran MOD(IDDUM - 1 + MDC, MDC) + 1 (C++ % matches Fortran MOD for same-sign dividends;
        // IDDUM - 1 + MDC >= 0 in SWAN, guard with + MDC if negative).
        int32_t rem = (iddum - 1 + c.mdc) % c.mdc;
        const int32_t id0 = rem;
        const int32_t off = id0 + c.mdc * is;
        if (anybin[off] != 0u) {
          const real cden = rdx[0] * cax1[off] + rdy[0] * cay1[off];
          const real cnum = (rdx[0] + rdx[1]) * cax1[off] + (rdy[0] + rdy[1]) * cay1[off];
          const real weig1 = cden / cnum;
          const real weig2 = real(1.0f) - weig1;
          const real tcf1 = (obr1 != nullptr) ? obr1[off] : real(1.0f);
          const real tcf2 = (obr2 != nullptr) ? obr2[off] : real(1.0f);
          const real fac_a = (tcf1 * weig1) * ac2_n[off];
          const real fac_b = (tcf2 * weig2) * ac3_n[off];
          if (c.acupda != 0) {
            const real sum = fac_a + fac_b;
            ac1[off] = (sum > real(0.0f)) ? sum : real(0.0f);
          }
        }
      }
    }
  }
}

}  // namespace setup
}  // namespace phys
}  // namespace swg
