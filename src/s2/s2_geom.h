// Stage-2 Full-SWAN Structured Executor — single-source CPU/CUDA geometry, propagation,
// spectral solvers, post-solve limiters, turbulence/Bragg/biphase/ADDDIS, and convergence helpers
// (lane stage2-s2-structured, M-S2W1).
//
// Zero local stack arrays on device, zero STL/allocation/I/O, exact SWAN 41.51 operation order.
#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>

#include "core/fn.h"
#include "math/bits.h"
#include "math/strict.h"
#include "phys/curvilinear.h"
#include "phys/currents.h"
#include "phys/diffraction.h"
#include "phys/drag_ext.h"
#include "phys/mud_ice.h"
#include "phys/obstacles.h"
#include "phys/swind_ext.h"
#include "s2/s2_model.h"

namespace swg {
namespace s2 {

SWG_FN real s2_abs(real x) {
  return math::detail::u32_to_f32(math::detail::f32_to_u32(x) & 0x7fffffffu);
}

SWG_FN real s2_sign(real a, real b) {
  const uint32_t ua = math::detail::f32_to_u32(a) & 0x7fffffffu;
  const uint32_t sb = math::detail::f32_to_u32(b) & 0x80000000u;
  return math::detail::u32_to_f32(ua | sb);
}

SWG_FN real s2_max(real a, real b) { return a > b ? a : b; }
SWG_FN real s2_min(real a, real b) { return a < b ? a : b; }

SWG_FN int32_t s2_wrap_id0(int32_t iddum, int32_t mdc) {
  int32_t r = (iddum - 1 + mdc) % mdc;
  if (r < 0) r += mdc;
  return r;
}

SWG_FN int32_t s2_kgrpnt(const int32_t* kgrpnt, int32_t mxc, int32_t ix1, int32_t iy1) {
  return kgrpnt[(iy1 - 1) * mxc + (ix1 - 1)];
}

SWG_FN real s2_grid_xy(const real* arr, int32_t mxc, int32_t ix1, int32_t iy1) {
  return arr[(iy1 - 1) * mxc + (ix1 - 1)];
}

SWG_FN bool s2_eqreal(real r1, real r2) {
  return s2_abs(math::detail::sub_f(r1, r2)) <= math::detail::mul_f(real(1.0e-5f), s2_max(s2_abs(r1), s2_abs(r2)));
}

SWG_FN bool s2_first_visit(int32_t swpdir, int32_t ix1, int32_t iy1, int32_t mxc, bool oned = false) {
  if (swpdir == 1) return true;
  if (swpdir == 2 && ix1 == 1) return true;
  if (!oned && swpdir == 3 && iy1 == 1) return true;
  if (!oned && swpdir == 4 && ix1 == mxc && iy1 == 1) return true;
  return false;
}

SWG_FN void s2_store_f64(real* dst, double v) { std::memcpy(dst, &v, sizeof(double)); }

SWG_FN double s2_load_f64(const real* src) {
  double v = 0.0;
  std::memcpy(&v, src, sizeof(double));
  return v;
}

SWG_FN int32_t s2_nint(real x) {
  return static_cast<int32_t>(x >= real(0.0f) ? (x + real(0.5f)) : (x - real(0.5f)));
}

SWG_FN real s2_fmod_pos(real a, real b) {
  const real q = static_cast<real>(static_cast<int32_t>(math::detail::div_f(a, b)));
  return math::detail::sub_f(a, math::detail::mul_f(q, b));
}

// =========================================================================================================
// 1. Stencil Builder — SWAN 41.51 swancom1.ftn:3040-3235 SWOMPU
//    Builds 1-based IXCGRD(1..13), IYCGRD(1..13), KCGRD(1..13), PROPSL, ICMAX, including KREPTX, ONED,
//    dry/old-dry fallback to BSBT, and obstacle-crossing fallback to BSBT.
// =========================================================================================================
SWG_FN void s2_build_stencil(const S2Params& p, const int32_t* kgrpnt, const real* dep1,
                                    const real* dep2, const int32_t* cross, int32_t swpdir, int32_t ksx,
                                    int32_t ksy, int32_t ix1, int32_t iy1, int32_t* ixc_out,
                                    int32_t* iyc_out, int32_t* kc_out, int32_t& propsl_out,
                                    int32_t& icmax_out) {
  for (int32_t i = 0; i < 13; ++i) {
    ixc_out[i] = 1;
    iyc_out[i] = 1;
    kc_out[i] = 1;
  }
  ixc_out[0] = ix1;
  iyc_out[0] = iy1;
  const int32_t k1 = s2_kgrpnt(kgrpnt, p.mxc, ix1, iy1);
  kc_out[0] = k1;
  if (k1 <= 1) {
    propsl_out = 0;
    icmax_out = 1;
    return;
  }

  ixc_out[1] = ix1 + ksx;
  iyc_out[1] = iy1;
  ixc_out[2] = ix1;
  iyc_out[2] = iy1 + ksy;
  ixc_out[3] = ix1;
  iyc_out[3] = iy1 - ksy;
  ixc_out[4] = ix1 - ksx;
  iyc_out[4] = iy1;

  int32_t propsl = p.propsc;
  int32_t icmax = 5;
  if (p.propsc > 1) {
    icmax = 7;
    ixc_out[5] = ix1 + 2 * ksx;
    iyc_out[5] = iy1;
    ixc_out[6] = ix1;
    iyc_out[6] = iy1 + 2 * ksy;
  }
  if (p.propsc == 3) {
    icmax = 13;
    ixc_out[7] = ix1 + 3 * ksx;
    iyc_out[7] = iy1;
    ixc_out[8] = ix1;
    iyc_out[8] = iy1 + 3 * ksy;
    ixc_out[9] = ix1 + ksx;
    iyc_out[9] = iy1 + ksy;
    ixc_out[10] = ix1 + ksx;
    iyc_out[10] = iy1 - ksy;
    ixc_out[11] = ix1 - ksx;
    iyc_out[11] = iy1 - ksy;
    ixc_out[12] = ix1 - ksx;
    iyc_out[12] = iy1 + ksy;
  }

  for (int32_t ic = 1; ic < icmax; ++ic) {  // Fortran IC = 2..ICMAX
    bool inside = true;
    if (ixc_out[ic] < 1) {
      if (p.kreptx > 0) {
        ixc_out[ic] += p.mxc;
      } else {
        if (ic <= 2) propsl = 0;
        else if (p.propsc > 1) propsl = 1;
        inside = false;
      }
    }
    if (ixc_out[ic] > p.mxc) {
      if (p.kreptx > 0) {
        ixc_out[ic] -= p.mxc;
      } else {
        if (ic <= 2) propsl = 0;
        else if (p.propsc > 1) propsl = 1;
        inside = false;
      }
    }
    if (iyc_out[ic] < 1 || iyc_out[ic] > p.myc) {
      if (p.oned == 0) {
        if (ic <= 2) propsl = 0;
        else if (p.propsc > 1) propsl = 1;
      }
      inside = false;
    }
    kc_out[ic] = inside ? s2_kgrpnt(kgrpnt, p.mxc, ixc_out[ic], iyc_out[ic]) : 1;
    if (p.propsc > 1) {
      if (dep2[kc_out[ic] - 1] <= p.depmin) propsl = 1;
      if (p.nstatc > 0 && dep1 && dep1[kc_out[ic] - 1] <= p.depmin) propsl = 1;
    }
  }
  if (propsl == 0) icmax = 1;
  else if (propsl == 1) icmax = 5;

  // Obstacle-crossing fallback to BSBT (SWAN 41.51 swancom1.ftn:3157-3235)
  if (p.numobs > 0 && cross != nullptr && propsl > 1) {
    auto cr = [&](int32_t link0, int32_t ic0) -> int32_t {
      const int32_t k = kc_out[ic0];
      return cross[2 * (k - 1) + link0];
    };
    bool hit = false;
    if (propsl == 3) {
      int32_t l[10] = {};
      if (swpdir == 1) {
        l[0] = cr(0, 0); l[1] = cr(1, 0); l[2] = cr(0, 1); l[3] = cr(1, 1); l[4] = cr(0, 2);
        l[5] = cr(1, 2); l[6] = cr(1, 3); l[7] = cr(0, 4); l[8] = cr(0, 5); l[9] = cr(1, 6);
      } else if (swpdir == 2) {
        l[0] = cr(0, 1); l[1] = cr(1, 0); l[2] = cr(0, 5); l[3] = cr(1, 1); l[4] = cr(0, 9);
        l[5] = cr(1, 2); l[6] = cr(1, 3); l[7] = cr(0, 0); l[8] = cr(0, 7); l[9] = cr(1, 6);
      } else if (swpdir == 3) {
        l[0] = cr(0, 1); l[1] = cr(1, 2); l[2] = cr(0, 5); l[3] = cr(1, 9); l[4] = cr(0, 9);
        l[5] = cr(1, 6); l[6] = cr(1, 0); l[7] = cr(0, 0); l[8] = cr(0, 7); l[9] = cr(1, 8);
      } else {
        l[0] = cr(0, 0); l[1] = cr(1, 2); l[2] = cr(0, 1); l[3] = cr(1, 9); l[4] = cr(0, 2);
        l[5] = cr(1, 6); l[6] = cr(1, 0); l[7] = cr(0, 4); l[8] = cr(0, 5); l[9] = cr(1, 8);
      }
      for (int32_t j = 0; j < 10; ++j) if (l[j] > 0) hit = true;
    } else if (propsl == 2) {
      int32_t l[4] = {};
      if (swpdir == 1) {
        l[0] = cr(0, 0); l[1] = cr(1, 0); l[2] = cr(0, 1); l[3] = cr(1, 2);
      } else if (swpdir == 2) {
        l[0] = cr(0, 1); l[1] = cr(1, 0); l[2] = cr(0, 5); l[3] = cr(1, 2);
      } else if (swpdir == 3) {
        l[0] = cr(0, 1); l[1] = cr(1, 2); l[2] = cr(0, 5); l[3] = cr(1, 6);
      } else {
        l[0] = cr(0, 0); l[1] = cr(1, 2); l[2] = cr(0, 1); l[3] = cr(1, 6);
      }
      for (int32_t j = 0; j < 4; ++j) if (l[j] > 0) hit = true;
    }
    if (hit) {
      propsl = 1;
      icmax = 5;
    }
  }
  propsl_out = propsl;
  icmax_out = icmax;
}

// =========================================================================================================
// 2. SWGEOM — SWAN 41.51 swancom5.ftn:141-207 (OPTG=1/3, KREPTX, ONED, KSPHER)
// =========================================================================================================
template <bool kMutants = false>
SWG_FN phys::CurvMetric s2_swgeom(const S2Params& p, const real* xcgrid, const real* ycgrid,
                                         const real* coslat, int32_t swpdir, const int32_t* ixc,
                                         const int32_t* iyc, int32_t k1) {
  using namespace math::detail;
  real dx1 = real(0.0f), dy1 = real(0.0f), dx2 = real(0.0f), dy2 = real(0.0f);
  if (p.kreptx > 0) {
    if (swpdir == 1 || swpdir == 4) {
      dx1 = mul_f(p.dx, p.cospc);
      dy1 = mul_f(p.dx, p.sinpc);
    } else {
      dx1 = mul_f(-p.dx, p.cospc);
      dy1 = mul_f(-p.dx, p.sinpc);
    }
    if (p.oned != 0) {
      constexpr real kVirt = real(1.0e6f);
      if (swpdir == 1 || swpdir == 3) {
        dx2 = mul_f(-kVirt, dy1);
        dy2 = mul_f(kVirt, dx1);
      } else {
        dx2 = mul_f(kVirt, dy1);
        dy2 = mul_f(-kVirt, dx1);
      }
    } else {
      if (swpdir <= 2) {
        dx2 = mul_f(-p.dy, p.sinpc);
        dy2 = mul_f(p.dy, p.cospc);
      } else {
        dx2 = mul_f(p.dy, p.sinpc);
        dy2 = mul_f(-p.dy, p.cospc);
      }
    }
  } else {
    const real x1 = s2_grid_xy(xcgrid, p.mxc, ixc[0], iyc[0]);
    const real y1 = s2_grid_xy(ycgrid, p.mxc, ixc[0], iyc[0]);
    const real x2 = s2_grid_xy(xcgrid, p.mxc, ixc[1], iyc[1]);
    const real y2 = s2_grid_xy(ycgrid, p.mxc, ixc[1], iyc[1]);
    dx1 = sub_f(x1, x2);
    dy1 = sub_f(y1, y2);
    if (p.oned != 0) {
      constexpr real kVirt = real(1.0e6f);
      if (swpdir == 1 || swpdir == 3) {
        dx2 = mul_f(-kVirt, dy1);
        dy2 = mul_f(kVirt, dx1);
      } else {
        dx2 = mul_f(kVirt, dy1);
        dy2 = mul_f(-kVirt, dx1);
      }
    } else {
      const real x3 = s2_grid_xy(xcgrid, p.mxc, ixc[2], iyc[2]);
      const real y3 = s2_grid_xy(ycgrid, p.mxc, ixc[2], iyc[2]);
      dx2 = sub_f(x1, x3);
      dy2 = sub_f(y1, y3);
    }
  }

  phys::CurvMetric m{};
  m.det = sub_f(mul_f(dy2, dx1), mul_f(dy1, dx2));
  m.rdx[0] = div_f(dy2, m.det);
  m.rdy[0] = div_f(-dx2, m.det);
  m.rdx[1] = div_f(-dy1, m.det);
  m.rdy[1] = div_f(dx1, m.det);

  if (p.kspher > 0) {
    const real cl1 = coslat[k1 - 1];
    phys::curv_sph_scale(cl1, p.lendeg, m);
  }
  if constexpr (kMutants) {
    if (p.mutant == kS2MutCurvCurr) {
      m.rdx[0] = mul_f(m.rdx[0], real(1.01f));
      m.rdy[1] = mul_f(m.rdy[1], real(1.01f));
    }
  }
  return m;
}

// =========================================================================================================
// 3. SWAPAR + SPROXY — SWAN 41.51 swancom5.ftn:4795-4830 (KSCIP1 + IMUD KSCIP2), :1060-1099 (SPROXY)
// =========================================================================================================
SWG_FN void s2_swapar_point(const S2Params& p, const real* spcsig, real deploc, real dmloc,
                                   real* kw_out, real* cg_out, real* dmw_out) {
  if (deploc <= p.depmin) {
    for (int32_t is = 0; is < p.msc; ++is) {
      kw_out[is] = real(-1.0f);
      cg_out[is] = real(0.0f);
      if (dmw_out) dmw_out[is] = real(0.0f);
    }
    return;
  }
  for (int32_t is = 0; is < p.msc; ++is) {
    const phys::DispParams dp = phys::kscip1_point(spcsig[is], deploc, p.grav);
    if (p.imud == 1) {
      const phys::MudDispResult mr = phys::kscip2_point(p.mud, spcsig[is], deploc, dmloc, dp);
      kw_out[is] = mr.disp.k;
      cg_out[is] = mr.disp.cg;
      if (dmw_out) dmw_out[is] = mr.dmw;
    } else {
      kw_out[is] = dp.k;
      cg_out[is] = dp.cg;
      if (dmw_out) dmw_out[is] = real(0.0f);
    }
  }
}

SWG_FN void s2_sproxy_vel(const S2Params& p, int32_t k_1b, real cg_val, real ecos, real esin,
                                 const real* difparam, const real* ux, const real* uy,
                                 real& cax_out, real& cay_out) {
  using namespace math::detail;
  if (k_1b <= 1) {
    cax_out = real(0.0f);
    cay_out = real(0.0f);
    return;
  }
  real cx = mul_f(cg_val, ecos);
  real cy = mul_f(cg_val, esin);
  if (p.idiffr == 1 && p.pdiffr[2] != real(0.0f) && difparam != nullptr) {
    const real dp = difparam[k_1b - 1];
    cx = mul_f(cx, dp);
    cy = mul_f(cy, dp);
  }
  if (p.icur == 1 && ux != nullptr && uy != nullptr) {
    cx = add_f(cx, ux[k_1b - 1]);
    cy = add_f(cy, uy[k_1b - 1]);
  }
  cax_out = cx;
  cay_out = cy;
}

// =========================================================================================================
// 4. SWPSEL — SWAN 41.51 swancom5.ftn:523-746
// =========================================================================================================
SWG_FN void s2_swpsel(const S2Params& p, const phys::CurvMetric& m, const real* cax1,
                             const real* cay1, uint8_t* anybin, int32_t* idcmin, int32_t* idcmax,
                             int32_t* sector, int32_t* iscmin, int32_t* iscmax, int32_t& iddlow,
                             int32_t& iddtop, int32_t& isslow, int32_t& isstop, int32_t& idtot,
                             int32_t& istot) {
  using namespace math::detail;
  const int32_t mdc = p.mdc;
  const int32_t msc = p.msc;
  for (int32_t is = 0; is < msc; ++is) {
    idcmin[is] = 0;
    idcmax[is] = 0;
    sector[is] = 0;
    for (int32_t id = 0; id < mdc; ++id) anybin[is * mdc + id] = 0u;
  }
  for (int32_t id = 0; id < mdc; ++id) {
    iscmin[id] = 1;
    iscmax[id] = 1;
  }

  idtot = 1;
  istot = 1;
  isslow = 9999;
  isstop = -9999;

  for (int32_t is = 0; is < msc; ++is) {
    int32_t idclow = 0;
    int32_t idchgh = 0;
    int32_t idsum = 0;
    for (int32_t id = 0; id < mdc; ++id) {
      const int32_t bi = is * mdc + id;
      if (is == 0 || p.icur > 0) {
        const real caxm = add_f(mul_f(cax1[bi], m.rdx[0]), mul_f(cay1[bi], m.rdy[0]));
        const real caym = add_f(mul_f(cax1[bi], m.rdx[1]), mul_f(cay1[bi], m.rdy[1]));
        if (caxm >= real(0.0f) && caym >= real(0.0f)) {
          anybin[bi] = 1u;
          ++idsum;
          if (is + 1 < isslow) isslow = is + 1;
          if (is + 1 > isstop) isstop = is + 1;
        }
      } else {
        anybin[bi] = anybin[id];
        if (anybin[id] != 0u) {
          ++idsum;
          if (is + 1 > isstop) isstop = is + 1;
        }
      }
    }

    for (int32_t id = 0; id < mdc; ++id) {
      bool lowbin = false;
      bool hghbin = false;
      if (anybin[is * mdc + id] != 0u) {
        if (id == 0) {
          if (p.fulcir != 0) {
            if (anybin[is * mdc + (mdc - 1)] == 0u) lowbin = true;
          } else {
            lowbin = true;
          }
        } else {
          if (anybin[is * mdc + (id - 1)] == 0u) lowbin = true;
        }
        if (id == mdc - 1) {
          if (p.fulcir != 0) {
            if (anybin[is * mdc + 0] == 0u) hghbin = true;
          } else {
            hghbin = true;
          }
        } else {
          if (anybin[is * mdc + (id + 1)] == 0u) hghbin = true;
        }
      }
      if (lowbin) {
        sector[is] += 1;
        idclow = id + 1;
      }
      if (hghbin) {
        sector[is] += 1;
        idchgh = id + 1;
      }
    }

    if (idsum == mdc) {
      idcmin[is] = 1;
      idcmax[is] = mdc;
      sector[is] = 1;
    } else if (idsum == 0) {
      idcmin[is] = 9;
      idcmax[is] = -9;
      sector[is] = 0;
    } else {
      if (idclow > idchgh) idclow -= mdc;
      idcmin[is] = idclow;
      idcmax[is] = idchgh;
    }
    if (sector[is] > 2) {
      idcmin[is] = 1;
      idcmax[is] = mdc;
    }
  }

  iddlow = 9999;
  iddtop = -9999;
  for (int32_t is = 0; is < msc; ++is) {
    if (sector[is] > 0) {
      if (idcmin[is] < iddlow) iddlow = idcmin[is];
      if (idcmax[is] > iddtop) iddtop = idcmax[is];
    }
  }

  for (int32_t iddum = iddlow; iddum <= iddtop; ++iddum) {
    const int32_t id = s2_wrap_id0(iddum, mdc);
    bool lowest = true;
    int32_t isclow = 0;
    int32_t ischgh = 0;
    for (int32_t is = 0; is < msc; ++is) {
      if (anybin[is * mdc + id] != 0u) {
        if (lowest) {
          isclow = is + 1;
          lowest = false;
        }
        ischgh = is + 1;
      }
    }
    if (!lowest) {
      iscmin[id] = isclow;
      iscmax[id] = ischgh;
    } else {
      iscmin[id] = 0;
      iscmax[id] = 0;
    }
  }

  if (iddlow != 9999) {
    idtot = (iddtop - iddlow) + 1;
    if (p.icur == 1 && idtot < 3) {
      iddtop += 1;
      if (idtot == 1) iddlow -= 1;
      idtot = 3;
    }
  } else {
    idtot = 0;
  }

  if (isslow != 9999) {
    isslow = 1;
    if (p.icur > 0) {
      const int32_t m4 = msc < 4 ? msc : 4;
      if (isstop < m4) isstop = m4;
    }
    istot = (isstop - isslow) + 1;
  } else {
    istot = 0;
  }

  if (idtot > mdc) {
    iddlow = 1;
    iddtop = mdc;
    idtot = mdc;
  }
}

// =========================================================================================================
// 5. WINDP1 — SWAN 41.51 swancom3.ftn:791-1116 (relative wind, IDWMIN/IDWMAX, IDRAG=1..6)
// =========================================================================================================
template <bool kMutants = false>
SWG_FN uint32_t s2_windp1_point(const S2Params& p, int32_t iwind_eff, int32_t k1,
                                       const real* ac2_pt, const real* spcsig, const real* spcdir,
                                       const real* kwave1, const real* wx2, const real* wy2,
                                       const real* ux2, const real* uy2, real& wind10_out,
                                       real& thetaw_out, real& ctw_out, real& stw_out,
                                       real& ufric_out, real& fpm_out, int32_t& idwmin_out,
                                       int32_t& idwmax_out) {
  using namespace math::detail;
  const int32_t mdc = p.mdc;
  const int32_t msc = p.msc;
  const real* const spc_th = spcdir;
  const real* const ecos = spcdir + mdc;
  const real* const esin = spcdir + 2 * mdc;

  real awx = real(0.0f), awy = real(0.0f);
  if (p.varwi != 0 && wx2 && wy2) {
    awx = wx2[k1 - 1];
    awy = wy2[k1 - 1];
  } else {
    awx = mul_f(p.u10, phys::qcm::mathq::cosf(p.wdic));
    awy = mul_f(p.u10, math::strict::sinf(p.wdic));
  }
  real rwx = awx, rwy = awy;
  if (p.icur != 0 && ux2 && uy2) {
    rwx = sub_f(awx, ux2[k1 - 1]);
    rwy = sub_f(awy, uy2[k1 - 1]);
  }
  const real w10_raw = sqrt_f(add_f(mul_f(rwx, rwx), mul_f(rwy, rwy)));
  real thetaw = real(0.0f);
  if (w10_raw > real(0.0f)) {
    const real a = swg::roi::atan2f_cr(rwy, rwx).v;
    thetaw = s2_fmod_pos(add_f(a, p.pi2), p.pi2);
  }

  const real sdmean = mul_f(real(0.5f), add_f(spc_th[0], spc_th[mdc - 1]));
  if (thetaw < sub_f(sdmean, p.pi)) thetaw = add_f(thetaw, mul_f(real(2.0f), p.pi));
  if (thetaw > add_f(sdmean, p.pi)) thetaw = sub_f(thetaw, mul_f(real(2.0f), p.pi));

  int32_t idwmin = 1;
  if (sub_f(thetaw, mul_f(real(0.5f), p.pi)) <= spc_th[0]) {
    if (add_f(thetaw, mul_f(real(1.5f), p.pi)) >= spc_th[mdc - 1]) {
      idwmin = 1;
    } else {
      idwmin = s2_nint(div_f(sub_f(add_f(thetaw, mul_f(real(1.5f), p.pi)), spc_th[0]), p.ddir)) + 1;
    }
  } else {
    idwmin = s2_nint(div_f(sub_f(sub_f(thetaw, mul_f(real(0.5f), p.pi)), spc_th[0]), p.ddir)) + 1;
  }

  int32_t idwmax = mdc;
  if (add_f(thetaw, mul_f(real(0.5f), p.pi)) >= spc_th[mdc - 1]) {
    if (sub_f(thetaw, mul_f(real(1.5f), p.pi)) <= spc_th[0]) {
      idwmax = mdc;
    } else {
      idwmax = s2_nint(div_f(sub_f(sub_f(thetaw, mul_f(real(1.5f), p.pi)), spc_th[0]), p.ddir)) + 1;
    }
  } else {
    idwmax = s2_nint(div_f(sub_f(add_f(thetaw, mul_f(real(0.5f), p.pi)), spc_th[0]), p.ddir)) + 1;
  }
  if (idwmin > idwmax) idwmax = mdc + idwmax;

  phys::DragExtConst dc = p.drag_ext;
  dc.iwind = iwind_eff;
  if constexpr (kMutants) {
    if (p.mutant == kS2MutWindExt && p.idrag >= 2) {
      if (p.idrag == 2) dc.mutant = phys::kDragMutZijlemaRr;
      else if (p.idrag == 3) dc.mutant = phys::kDragMutSwellNa;
      else if (p.idrag == 4) dc.mutant = phys::kDragMutHwangCdfac;
      else if (p.idrag == 5) dc.mutant = phys::kDragMutFanZch;
      else if (p.idrag == 6) dc.mutant = phys::kDragMutEcmwfZ0;
    }
  }
  auto ac2_at = [=](int32_t id0, int32_t is0) -> real {
    return ac2_pt[static_cast<int64_t>(id0) + static_cast<int64_t>(mdc) * is0];
  };
  phys::DragExtOut dout{};
  // SWAN 41.51 swancom1.ftn:3414 UFRIC = 1.E-15 before WINDP1, swanmain.ftn:1654 FPI = 1.0
  const uint32_t ev = phys::windp1_drag_ext<math::Strict, kMutants>(
      dc, mdc, msc, ac2_at, spcsig, ecos, esin, kwave1, nullptr, nullptr, w10_raw, real(1.0f),
      real(1.0e-15f), &dout);

  wind10_out = dout.wind10;
  thetaw_out = thetaw;
  ctw_out = phys::qcm::mathq::cosf(thetaw);
  stw_out = math::strict::sinf(thetaw);
  ufric_out = dout.ufric;
  fpm_out = dout.fpm;
  idwmin_out = idwmin;
  idwmax_out = idwmax;
  return ev;
}

// =========================================================================================================
// 6. Linear Solvers — Diagonal (IREFR==0 && ITFRE==0), SOLMAT, SOLMT1, SWSIP
// =========================================================================================================

// SWAN 41.51 swancom1.ftn:3662-3673 (IREFR==0 && ITFRE==0)
SWG_FN void s2_solve_diag(int32_t mdc, int32_t msc, const int32_t* idcmin, const int32_t* idcmax,
                                 const real* imatra, const real* imatda, real* ac2_pt) {
  using namespace math::detail;
  for (int32_t is = 0; is < msc; ++is) {
    for (int32_t iddum = idcmin[is]; iddum <= idcmax[is]; ++iddum) {
      const int32_t id = s2_wrap_id0(iddum, mdc);
      const int32_t b = is * mdc + id;
      const real sp = imatda[b];
      const real tmp = (s2_abs(sp) <= real(1.0e-20f)) ? s2_sign(real(1.0e-20f), sp) : sp;
      ac2_pt[b] = div_f(imatra[b], tmp);
    }
  }
}

// SWAN 41.51 swancom1.ftn:6418-6477 SOLMAT (per-IS Thomas tridiagonal)
SWG_FN void s2_solmat_is(int32_t is, int32_t mdc, int32_t id_min, int32_t id_max,
                                real* imatra, real* imatda, const real* imatla, const real* imatua,
                                real* ac2_pt) {
  using namespace math::detail;
  if (id_min > id_max) return;
  const int32_t row = is * mdc;
  for (int32_t iddum = id_min + 1; iddum <= id_max; ++iddum) {
    const int32_t id = s2_wrap_id0(iddum, mdc);
    const int32_t idm1 = s2_wrap_id0(iddum - 1, mdc);
    const real sp = imatda[row + idm1];
    const real den = (s2_abs(sp) <= real(1.0e-20f)) ? s2_sign(real(1.0e-20f), sp) : sp;
    const real tmp = div_f(imatla[row + id], den);
    imatda[row + id] = sub_f(imatda[row + id], mul_f(tmp, imatua[row + idm1]));
    imatra[row + id] = sub_f(imatra[row + id], mul_f(tmp, imatra[row + idm1]));
  }
  const int32_t id_last = s2_wrap_id0(id_max, mdc);
  const real sp_l = imatda[row + id_last];
  const real den_l = (s2_abs(sp_l) <= real(1.0e-20f)) ? s2_sign(real(1.0e-20f), sp_l) : sp_l;
  ac2_pt[row + id_last] = div_f(imatra[row + id_last], den_l);
  for (int32_t j = 1; j <= (id_max - id_min); ++j) {
    const int32_t id = s2_wrap_id0(id_max - j, mdc);
    const int32_t idp1 = s2_wrap_id0(id_max - j + 1, mdc);
    const real sp = imatda[row + id];
    const real den = (s2_abs(sp) <= real(1.0e-20f)) ? s2_sign(real(1.0e-20f), sp) : sp;
    ac2_pt[row + id] = div_f(sub_f(imatra[row + id], mul_f(imatua[row + id], ac2_pt[row + idp1])), den);
  }
}

// SWAN 41.51 swancom1.ftn:6677-6806 SOLMT1 (cyclic Thomas with ANYBLK zeroing)
SWG_FN void s2_solmt1(int32_t mdc, int32_t msc, int32_t isstop, int32_t iddlow, int32_t iddtop,
                             const int32_t* idcmin, const int32_t* idcmax, const uint8_t* anyblk,
                             real* imatra, real* imatda, real* imatla, real* imatua, real* icolu2,
                             real* ac2_pt) {
  using namespace math::detail;
  for (int32_t is = 0; is < isstop; ++is) {
    for (int32_t iddum = iddlow; iddum <= iddtop; ++iddum) {
      const int32_t id = s2_wrap_id0(iddum, mdc);
      const int32_t b = is * mdc + id;
      if (anyblk[b] != 0u) {
        imatla[b] = real(0.0f);
        imatda[b] = real(1.0f);
        imatua[b] = real(0.0f);
        imatra[b] = real(0.0f);
      }
    }
  }
  for (int32_t is = 0; is < msc; ++is) {
    const int32_t row = is * mdc;
    for (int32_t id = 0; id < mdc; ++id) icolu2[id] = real(0.0f);
    const int32_t idlow = (idcmin[is] <= idcmax[is]) ? idcmin[is] : 1;
    const int32_t idtop = (idcmin[is] <= idcmax[is]) ? idcmax[is] : mdc;
    real cormat = real(0.0f);
    if (idlow == 1 && idtop == mdc) {
      cormat = imatua[row + mdc - 1];
      icolu2[0] = imatla[row + 0];
    }
    const int32_t idtop_idx = s2_wrap_id0(idtop, mdc);
    for (int32_t iddum = idlow + 1; iddum <= idtop; ++iddum) {
      const int32_t id = s2_wrap_id0(iddum, mdc);
      const int32_t iidm = s2_wrap_id0(iddum - 1, mdc);
      const real sp = imatda[row + iidm];
      const real den = (s2_abs(sp) <= real(1.0e-20f)) ? s2_sign(real(1.0e-20f), sp) : sp;
      const real tmp = div_f(imatla[row + id], den);
      const real tmp1 = div_f(cormat, den);
      imatda[row + id] = sub_f(imatda[row + id], mul_f(tmp, imatua[row + iidm]));
      imatra[row + id] = sub_f(imatra[row + id], mul_f(tmp, imatra[row + iidm]));
      imatra[row + idtop_idx] = sub_f(imatra[row + idtop_idx], mul_f(tmp1, imatra[row + iidm]));
      cormat = sub_f(real(0.0f), mul_f(tmp1, imatua[row + iidm]));
      if (iddum < idtop - 1) {
        icolu2[id] = mul_f(-tmp, icolu2[iidm]);
      } else {
        imatua[row + id] = sub_f(imatua[row + id], mul_f(tmp, icolu2[iidm]));
      }
      if (iddum < idtop) {
        imatda[row + idtop_idx] = sub_f(imatda[row + idtop_idx], mul_f(tmp1, icolu2[iidm]));
      } else {
        imatda[row + idtop_idx] = sub_f(imatda[row + idtop_idx], mul_f(tmp1, imatua[row + iidm]));
      }
    }
    const real sp_t = imatda[row + idtop_idx];
    const real den_t = (s2_abs(sp_t) <= real(1.0e-20f)) ? s2_sign(real(1.0e-20f), sp_t) : sp_t;
    ac2_pt[row + idtop_idx] = div_f(imatra[row + idtop_idx], den_t);
    for (int32_t j = 1; j <= (idtop - idlow); ++j) {
      const int32_t iddum = idtop - j;
      const int32_t id = s2_wrap_id0(iddum, mdc);
      const int32_t iidp = s2_wrap_id0(iddum + 1, mdc);
      const real sp = imatda[row + id];
      const real den = (s2_abs(sp) <= real(1.0e-20f)) ? s2_sign(real(1.0e-20f), sp) : sp;
      const real num = sub_f(sub_f(imatra[row + id], mul_f(imatua[row + id], ac2_pt[row + iidp])),
                             mul_f(icolu2[id], ac2_pt[row + idtop_idx]));
      ac2_pt[row + id] = div_f(num, den);
    }
  }
}

// SWAN 41.51 swancom1.ftn:8530-8866 SWSIP (full per-IS IDMIN(IS)..IDMAX(IS) pentadiagonal Stone SIP)
// Returns packed (uint64_t(noconv) << 32) | uint32_t(ran_iters).
SWG_FN uint64_t s2_swsip(int32_t mdc, int32_t msc, int32_t isstop, const int32_t* idcmin,
                                const int32_t* idcmax, real reps, int32_t maxit,
                                const real* imatra, const real* imatda, const real* imatla,
                                const real* imatua, const real* imat5l, const real* imat6u,
                                const real* ac2old, real* cmatda, real* cmatla, real* cmatua,
                                real* cmat5l, real* cmat6u, real* res, real* loperi, real* upperi,
                                real* ac2_pt) {
  using namespace math::detail;
  const int32_t nb = mdc * msc;
  for (int32_t i = 0; i < nb; ++i) {
    res[i] = real(0.0f);
    cmatda[i] = real(0.0f);
    cmatla[i] = real(0.0f);
    cmatua[i] = real(0.0f);
    cmat5l[i] = real(0.0f);
    cmat6u[i] = real(0.0f);
  }
  for (int32_t is = 0; is < msc; ++is) {
    loperi[is] = real(0.0f);
    upperi[is] = real(0.0f);
  }
  for (int32_t is = 0; is < isstop; ++is) {
    if (idcmin[is] == 1 && idcmax[is] == mdc) {
      upperi[is] = imatla[is * mdc + 0];
      loperi[is] = imatua[is * mdc + (mdc - 1)];
    }
  }
  auto idmin_of = [&](int32_t is) -> int32_t { return (idcmin[is] <= idcmax[is]) ? idcmin[is] : 1; };
  auto idmax_of = [&](int32_t is) -> int32_t { return (idcmin[is] <= idcmax[is]) ? idcmax[is] : mdc; };

  constexpr real kAlfa = real(0.0f);
  constexpr real kSmall = real(1.0e-15f);
  constexpr real kUndflw = real(1.0e-15f);

  // Incomplete LU factorization (swancom1.ftn:8569-8638)
  real bnorm = real(0.0f);
  for (int32_t is = 0; is < isstop; ++is) {
    const int32_t idmin = idmin_of(is);
    const int32_t idmax = idmax_of(is);
    const bool has_s = (is > 0);
    for (int32_t iddum = idmin; iddum <= idmax; ++iddum) {
      const bool has_d = (iddum > idmin);
      const int32_t id = s2_wrap_id0(iddum, mdc);
      const int32_t b = is * mdc + id;
      const int32_t bs = (is - 1) * mdc + id;
      const int32_t bd = is * mdc + s2_wrap_id0(iddum - 1, mdc);
      real p1 = has_s ? mul_f(kAlfa, cmatua[bs]) : real(0.0f);
      real p2 = has_d ? mul_f(kAlfa, cmat6u[bd]) : real(0.0f);
      const real c5 = has_s ? div_f(imat5l[b], add_f(real(1.0f), p1)) : imat5l[b];
      const real cl = has_d ? div_f(imatla[b], add_f(real(1.0f), p2)) : imatla[b];
      if (has_s) p1 = mul_f(p1, c5);
      if (has_d) p2 = mul_f(p2, cl);
      real p3 = imatda[b];
      if (has_s) p3 = add_f(p3, p1);
      if (has_d) p3 = add_f(p3, p2);
      if (has_s) p3 = sub_f(p3, mul_f(c5, cmat6u[bs]));
      if (has_d) p3 = sub_f(p3, mul_f(cl, cmatua[bd]));
      p3 = add_f(p3, kSmall);
      const real cd = div_f(real(1.0f), p3);
      cmat5l[b] = c5;
      cmatla[b] = cl;
      cmatda[b] = cd;
      cmat6u[b] = mul_f(has_d ? sub_f(imat6u[b], p2) : imat6u[b], cd);
      cmatua[b] = mul_f(has_s ? sub_f(imatua[b], p1) : imatua[b], cd);
      bnorm = add_f(bnorm, mul_f(imatra[b], imatra[b]));
    }
  }
  bnorm = sqrt_f(bnorm);
  real epslin = mul_f(reps, bnorm);
  const real ueps = mul_f(mul_f(real(1000.0f), kUndflw), bnorm);
  if (epslin < ueps && bnorm > real(0.0f)) epslin = ueps;

  int32_t it = 0;
  int32_t iconv = 0;
  int32_t ran_iters = 0;
  while (iconv == 0 && it < maxit) {
    ++it;
    ++ran_iters;
    iconv = 1;
    real rnorm = real(0.0f);

    for (int32_t is = 0; is < isstop; ++is) {
      const int32_t idmin = idmin_of(is);
      const int32_t idmax = idmax_of(is);
      const bool has_s = (is > 0);
      const bool has_sp = (is + 1 < isstop);
      const int32_t iddl = s2_wrap_id0(idmin, mdc);
      const int32_t iddt = s2_wrap_id0(idmax, mdc);
      for (int32_t iddum = idmin; iddum <= idmax; ++iddum) {
        const bool has_d = (iddum > idmin);
        const bool has_dp = (iddum < idmax);
        const int32_t id = s2_wrap_id0(iddum, mdc);
        const int32_t b = is * mdc + id;
        real r = sub_f(imatra[b], mul_f(imatda[b], ac2_pt[b]));
        if (has_s) r = sub_f(r, mul_f(imat5l[b], ac2_pt[(is - 1) * mdc + id]));
        if (has_sp) r = sub_f(r, mul_f(imat6u[b], ac2_pt[(is + 1) * mdc + id]));
        if (has_d) r = sub_f(r, mul_f(imatla[b], ac2_pt[is * mdc + s2_wrap_id0(iddum - 1, mdc)]));
        if (has_dp) r = sub_f(r, mul_f(imatua[b], ac2_pt[is * mdc + s2_wrap_id0(iddum + 1, mdc)]));
        if (!has_d) r = sub_f(r, mul_f(upperi[is], ac2_pt[is * mdc + iddt]));
        if (!has_dp) r = sub_f(r, mul_f(loperi[is], ac2_pt[is * mdc + iddl]));
        rnorm = add_f(rnorm, mul_f(r, r));
        real rv = r;
        if (has_s) rv = sub_f(rv, mul_f(cmat5l[b], res[(is - 1) * mdc + id]));
        if (has_d) rv = sub_f(rv, mul_f(cmatla[b], res[is * mdc + s2_wrap_id0(iddum - 1, mdc)]));
        res[b] = mul_f(rv, cmatda[b]);
      }
    }

    if (rnorm > real(1.0e8f)) {
      it = maxit + 1;
      iconv = 0;
      break;
    }
    rnorm = sqrt_f(rnorm);

    for (int32_t is = isstop - 1; is >= 0; --is) {
      const int32_t idmin = idmin_of(is);
      const int32_t idmax = idmax_of(is);
      const bool has_sp = (is + 1 < isstop);
      for (int32_t iddum = idmax; iddum >= idmin; --iddum) {
        const bool has_dp = (iddum < idmax);
        const int32_t id = s2_wrap_id0(iddum, mdc);
        const int32_t b = is * mdc + id;
        real rv = res[b];
        if (has_sp) rv = sub_f(rv, mul_f(cmat6u[b], res[(is + 1) * mdc + id]));
        if (has_dp) rv = sub_f(rv, mul_f(cmatua[b], res[is * mdc + s2_wrap_id0(iddum + 1, mdc)]));
        if (has_sp || has_dp) res[b] = rv;
        ac2_pt[b] = add_f(ac2_pt[b], rv);
      }
    }
    if (rnorm > mul_f(kUndflw, kUndflw) && rnorm > epslin) iconv = 0;
  }

  if (iconv == 0) {
    for (int32_t i = 0; i < nb; ++i) ac2_pt[i] = ac2old[i];
  }
  return static_cast<uint64_t>(static_cast<uint32_t>(ran_iters)) |
         (static_cast<uint64_t>(iconv == 0 ? 1u : 0u) << 32);
}

// =========================================================================================================
// 7. Turbulence (STURBV) and Bragg Scattering (SWFB, SWBRAGG1/2/3, FILBRG)
// =========================================================================================================

// SWAN 41.51 swancom2.ftn:1148-1178 STURBV (Tolman's turbulent viscosity dissipation)
template <bool kMutants = false>
SWG_FN void s2_sturbv_point(const S2Params& p, int32_t isstop, const int32_t* idcmin,
                                   const int32_t* idcmax, real dep2, real viscloc,
                                   const real* kwave1, const real* sigpow2, real* imatda,
                                   real* dissc1_turb = nullptr) {
  using namespace math::detail;
  if (!(viscloc > real(0.0f)) || p.iturbv != 1) return;
  real ctb = p.turb.pturbv1;
  if constexpr (kMutants) {
    if (p.mutant == kS2MutSbotSpec) ctb = mul_f(ctb, real(1.1f));
  }
  for (int32_t is = 0; is < isstop; ++is) {
    const real xkd = mul_f(kwave1[is], dep2);
    const real xcl = s2_min(real(30.0f), xkd);
    const real th = math::strict::tanhf(xcl);
    const real ch = phys::mud_ice_detail::cosh_r(xcl);
    const real bracket = sub_f(th, div_f(xkd, mul_f(ch, ch)));
    const real cvisc = mul_f(div_f(mul_f(mul_f(mul_f(ctb, viscloc), kwave1[is]), sigpow2[is]), p.grav),
                             bracket);
    for (int32_t iddum = idcmin[is]; iddum <= idcmax[is]; ++iddum) {
      const int32_t id = s2_wrap_id0(iddum, p.mdc);
      const int32_t b = is * p.mdc + id;
      imatda[b] = add_f(imatda[b], cvisc);
      if (dissc1_turb) dissc1_turb[b] = add_f(dissc1_turb[b], cvisc);
    }
  }
}

// SWAN 41.51 SwanBraggScat.ftn90:865-938 SWFB
SWG_FN void s2_swfb_point(const S2Params& p, int32_t k1, real dep2, const real* kwave1,
                                 const real* ecos, const real* esin, const real* fb_all, real* fbd) {
  using namespace math::detail;
  const int32_t mdc = p.mdc;
  const int32_t msc = p.msc;
  const int32_t mkbx = p.brag.mkbx;
  const int32_t mkby = p.brag.mkby;
  const int64_t nfbd = static_cast<int64_t>(mdc) * mdc * msc;
  for (int64_t i = 0; i < nfbd; ++i) fbd[i] = real(0.0f);
  if (!fb_all || mkbx < 2 || mkby < 2) return;

  const real* const fb_pt = fb_all + static_cast<int64_t>(k1 - 1) * mkbx * mkby;
  real fmax = real(0.0f);
  for (int32_t j = 0; j < mkbx * mkby; ++j) {
    const real a = s2_abs(fb_pt[j]);
    if (a > fmax) fmax = a;
  }
  if (!(fmax > real(1.0e-6f))) return;

  const real kcuti = div_f(real(1.0f), p.brag.pbrag2);
  real kxo = mul_f(mul_f(real(-0.5f), static_cast<real>(mkbx)), p.brag.dkbx);
  if ((mkbx % 2) != 0) kxo = add_f(kxo, mul_f(real(0.5f), p.brag.dkbx));
  real kyo = mul_f(mul_f(real(-0.5f), static_cast<real>(mkby)), p.brag.dkby);
  if ((mkby % 2) != 0) kyo = add_f(kyo, mul_f(real(0.5f), p.brag.dkby));

  auto fb_at = [&](int32_t ik1, int32_t jk1) -> real {
    return fb_pt[(jk1 - 1) * mkbx + (ik1 - 1)];
  };

  for (int32_t is = 0; is < msc; ++is) {
    const real k = kwave1[is];
    const real kd = mul_f(k, dep2);
    if (kd < real(5.0f)) {
      const real kc = mul_f(kcuti, k);
      const real kcoff2 = mul_f(kc, kc);
      for (int32_t id = 0; id < mdc; ++id) {
        for (int32_t ida = 0; ida < mdc; ++ida) {
          const real lx = mul_f(k, sub_f(ecos[id], ecos[ida]));
          const real ly = mul_f(k, sub_f(esin[id], esin[ida]));
          if (add_f(mul_f(lx, lx), mul_f(ly, ly)) > kcoff2) {
            const real ikb = div_f(sub_f(lx, kxo), p.brag.dkbx);
            const real jkb = div_f(sub_f(ly, kyo), p.brag.dkby);
            int32_t ik = 1;
            real sxk2 = real(0.0f);
            if (!(ikb > real(0.0f))) {
              ik = 1;
              sxk2 = real(0.0f);
            } else if (!(ikb < static_cast<real>(mkbx - 1))) {
              ik = mkbx - 1;
              sxk2 = real(1.0f);
            } else {
              const int32_t ii = static_cast<int32_t>(ikb);
              sxk2 = sub_f(ikb, static_cast<real>(ii));
              ik = ii + 1;
            }
            int32_t jk = 1;
            real syk2 = real(0.0f);
            if (!(jkb > real(0.0f))) {
              jk = 1;
              syk2 = real(0.0f);
            } else if (!(jkb < static_cast<real>(mkby - 1))) {
              jk = mkby - 1;
              syk2 = real(1.0f);
            } else {
              const int32_t jj = static_cast<int32_t>(jkb);
              syk2 = sub_f(jkb, static_cast<real>(jj));
              jk = jj + 1;
            }
            const real sxk1 = sub_f(real(1.0f), sxk2);
            const real syk1 = sub_f(real(1.0f), syk2);
            const real t00 = mul_f(mul_f(sxk1, syk1), fb_at(ik, jk));
            const real t01 = mul_f(mul_f(sxk1, syk2), fb_at(ik, jk + 1));
            const real t10 = mul_f(mul_f(sxk2, syk1), fb_at(ik + 1, jk));
            const real t11 = mul_f(mul_f(sxk2, syk2), fb_at(ik + 1, jk + 1));
            fbd[(static_cast<int64_t>(is) * mdc + id) * mdc + ida] = add_f(add_f(add_f(t00, t01), t10), t11);
          }
        }
      }
    }
  }
}

// SWAN 41.51 SwanBraggScat.ftn90:1041-1244 SWBRAGG1 / SWBRAGG2
template <bool kMutants = false>
SWG_FN void s2_swbragg12_point(const S2Params& p, int32_t isstop, const int32_t* idcmin,
                                      const int32_t* idcmax, const real* ac2_pt, real dep2,
                                      const real* kwave1, const real* cgo1, const real* spcsig,
                                      const real* ecos, const real* esin, const real* fbd_pt,
                                      real* imatra, real* redc0_brag = nullptr) {
  using namespace math::detail;
  const int32_t mdc = p.mdc;
  if (!fbd_pt) return;
  for (int32_t is = 0; is < isstop; ++is) {
    const real k = kwave1[is];
    const real cg = cgo1[is];
    const real kd = mul_f(k, dep2);
    if (kd < real(5.0f)) {
      const real fac = div_f(spcsig[is], phys::diffrac_detail::sinh_r(mul_f(real(2.0f), kd)));
      real cf = div_f(mul_f(mul_f(p.pi2, mul_f(fac, fac)), mul_f(mul_f(k, k), k)), cg);
      if constexpr (kMutants) {
        if (p.mutant == kS2MutSbotSpec) cf = mul_f(cf, real(1.1f));
      }
      for (int32_t iddum = idcmin[is]; iddum <= idcmax[is]; ++iddum) {
        const int32_t id = s2_wrap_id0(iddum, mdc);
        real sb = real(0.0f);
        for (int32_t ida = 0; ida < mdc; ++ida) {
          const real cosdif = add_f(mul_f(ecos[id], ecos[ida]), mul_f(esin[id], esin[ida]));
          const real edif = sub_f(ac2_pt[is * mdc + ida], ac2_pt[is * mdc + id]);
          const real fbdif = fbd_pt[(static_cast<int64_t>(is) * mdc + id) * mdc + ida];
          sb = add_f(sb, mul_f(mul_f(mul_f(cosdif, cosdif), fbdif), edif));
        }
        sb = mul_f(mul_f(cf, p.ddir), sb);
        const int32_t b = is * mdc + id;
        imatra[b] = add_f(imatra[b], sb);
        if (redc0_brag) redc0_brag[b] = add_f(redc0_brag[b], sb);
      }
    }
  }
}

// SWAN 41.51 SwanBraggScat.ftn90:1338-1378 SWBRAGG3
template <bool kMutants = false>
SWG_FN void s2_swbragg3_point(const S2Params& p, const real* ac2_pt, real dep2,
                                     const real* kwave1, const real* cgo1, const real* spcsig,
                                     const real* ecos, const real* esin, const real* fbd_pt,
                                     real* membrg_pt) {
  using namespace math::detail;
  const int32_t mdc = p.mdc;
  const int32_t msc = p.msc;
  for (int32_t is = 0; is < msc; ++is) {
    const real k = kwave1[is];
    const real cg = cgo1[is];
    const real kd = mul_f(k, dep2);
    if (kd < real(5.0f) && fbd_pt) {
      const real fac = div_f(spcsig[is], phys::diffrac_detail::sinh_r(mul_f(real(2.0f), kd)));
      real cf = div_f(mul_f(mul_f(p.pi2, mul_f(fac, fac)), mul_f(mul_f(k, k), k)), cg);
      if constexpr (kMutants) {
        if (p.mutant == kS2MutSbotSpec) cf = mul_f(cf, real(1.1f));
      }
      for (int32_t id = 0; id < mdc; ++id) {
        real sb = real(0.0f);
        for (int32_t ida = 0; ida < mdc; ++ida) {
          const real cosdif = add_f(mul_f(ecos[id], ecos[ida]), mul_f(esin[id], esin[ida]));
          const real edif = sub_f(ac2_pt[is * mdc + ida], ac2_pt[is * mdc + id]);
          const real fbdif = fbd_pt[(static_cast<int64_t>(is) * mdc + id) * mdc + ida];
          sb = add_f(sb, mul_f(mul_f(mul_f(cosdif, cosdif), fbdif), edif));
        }
        membrg_pt[is * mdc + id] = mul_f(mul_f(cf, p.ddir), sb);
      }
    } else {
      for (int32_t id = 0; id < mdc; ++id) membrg_pt[is * mdc + id] = real(0.0f);
    }
  }
}

// SWAN 41.51 SwanBraggScat.ftn90:1458-1472 FILBRG
SWG_FN void s2_filbrg_point(int32_t mdc, int32_t isstop, const int32_t* idcmin,
                                   const int32_t* idcmax, const real* membrg_pt, real* imatra,
                                   real* redc0_brag = nullptr) {
  using namespace math::detail;
  for (int32_t is = 0; is < isstop; ++is) {
    for (int32_t iddum = idcmin[is]; iddum <= idcmax[is]; ++iddum) {
      const int32_t id = s2_wrap_id0(iddum, mdc);
      const int32_t b = is * mdc + id;
      imatra[b] = add_f(imatra[b], membrg_pt[b]);
      if (redc0_brag) redc0_brag[b] = add_f(redc0_brag[b], membrg_pt[b]);
    }
  }
}

// =========================================================================================================
// 8. Convergence Helpers — INSAC / SWSTPC / SACCUR (SWAN 41.51 swancom1.ftn:4678-5115, :9773-9932)
// =========================================================================================================
SWG_FN void s2_insac_point(const S2Params& p, int32_t k1, const real* ac2_all,
                                  const real* spcsig, const real* dep2, real* hsacc2, real* sacc2) {
  using namespace math::detail;
  const int32_t k0 = k1 - 1;
  if (dep2[k0] > p.depmin) {
    real sme_t = real(0.0f);
    real sme_b = real(0.0f);
    const real* const ac = ac2_all + static_cast<int64_t>(k0) * p.nb;
    for (int32_t is = 0; is < p.msc; ++is) {
      const real s = spcsig[is];
      const real s2 = mul_f(s, s);
      for (int32_t id = 0; id < p.mdc; ++id) {
        const real acs2 = mul_f(s2, ac[is * p.mdc + id]);
        const real acs3 = mul_f(s, acs2);
        sme_b = add_f(sme_b, acs2);
        sme_t = add_f(sme_t, acs3);
      }
    }
    sme_b = mul_f(mul_f(sme_b, p.frintf), p.ddir);
    sme_t = mul_f(mul_f(sme_t, p.frintf), p.ddir);
    if (sme_b <= real(0.0f)) {
      sacc2[k0] = real(1.0e-20f);
      hsacc2[k0] = real(1.0e-20f);
    } else {
      sacc2[k0] = s2_max(real(1.0e-20f), div_f(sme_t, sme_b));
      hsacc2[k0] = s2_max(real(1.0e-20f), mul_f(real(4.0f), sqrt_f(sme_b)));
    }
  } else {
    sacc2[k0] = real(0.0f);
    hsacc2[k0] = real(0.0f);
  }
}

// SWSTPC per-grid-point evaluation (SWAN 41.51 swancom1.ftn:9774-9912).
// Writes delhs/deltm, updates hsacc0/1/2, sacc0/1/2, hsdifc, tmdifc; sets wet_delta & conv_hit.
SWG_FN void s2_swstpc_point(const S2Params& p, int32_t k1, const real* ac2_all,
                                   const real* spcsig, const real* dep2, real* hsacc0, real* hsacc1,
                                   real* hsacc2, real* sacc0, real* sacc1, real* sacc2, real* hsdifc,
                                   real* tmdifc, real* delhs, real* deltm, int32_t& wet_delta,
                                   int32_t& conv_hit) {
  using namespace math::detail;
  const int32_t k0 = k1 - 1;
  wet_delta = 0;
  conv_hit = 0;
  if (delhs) delhs[k0] = real(0.0f);
  if (deltm) deltm[k0] = real(0.0f);

  if (!(dep2[k0] > p.depmin)) {
    hsacc0[k0] = real(0.0f);
    hsacc1[k0] = real(0.0f);
    sacc0[k0] = real(0.0f);
    sacc1[k0] = real(0.0f);
    return;
  }

  hsacc0[k0] = s2_max(real(1.0e-20f), hsacc1[k0]);
  hsacc1[k0] = s2_max(real(1.0e-20f), hsacc2[k0]);
  sacc0[k0] = s2_max(real(1.0e-20f), sacc1[k0]);
  sacc1[k0] = s2_max(real(1.0e-20f), sacc2[k0]);
  wet_delta = 1;

  real xmom0 = real(0.0f);
  real xmom1 = real(0.0f);
  const real* const ac = ac2_all + static_cast<int64_t>(k0) * p.nb;
  for (int32_t is = 0; is < p.msc; ++is) {
    const real s = spcsig[is];
    const real s2 = mul_f(s, s);
    for (int32_t id = 0; id < p.mdc; ++id) {
      const real acs2 = mul_f(s2, ac[is * p.mdc + id]);
      const real acs3 = mul_f(s, acs2);
      xmom0 = add_f(xmom0, acs2);
      xmom1 = add_f(xmom1, acs3);
    }
  }
  xmom0 = mul_f(mul_f(xmom0, p.frintf), p.ddir);
  xmom1 = mul_f(mul_f(xmom1, p.frintf), p.ddir);

  if (xmom0 > real(0.0f)) {
    hsacc2[k0] = s2_max(real(1.0e-20f), mul_f(real(4.0f), sqrt_f(xmom0)));
    sacc2[k0] = s2_max(real(1.0e-20f), div_f(xmom1, xmom0));
  } else if (p.iqcm != 0 && xmom0 < real(0.0f)) {
    hsacc2[k0] = real(-1.0f);
    wet_delta -= 1;
  } else {
    hsacc2[k0] = real(1.0e-20f);
    sacc2[k0] = real(1.0e-20f);
  }

  const real hsabs = s2_abs(sub_f(hsacc2[k0], hsacc1[k0]));
  const real hsrel = div_f(hsabs, hsacc2[k0]);
  const real tmabs = s2_abs(sub_f(div_f(p.pi2, sacc2[k0]), div_f(p.pi2, sacc1[k0])));
  const real tmrel = div_f(tmabs, sacc2[k0]);

  const real hsdifo = hsdifc[k0];
  hsdifc[k0] = mul_f(real(0.5f), sub_f(hsacc2[k0], hsacc0[k0]));
  const real hscurv = div_f(s2_abs(sub_f(hsdifc[k0], hsdifo)), hsacc2[k0]);

  const real tmdifo = tmdifc[k0];
  tmdifc[k0] = mul_f(real(0.5f), sub_f(sacc2[k0], sacc0[k0]));
  const real tmcurv = div_f(s2_abs(sub_f(tmdifc[k0], tmdifo)), sacc2[k0]);

  if (delhs) delhs[k0] = hsabs;
  if (deltm) {
    deltm[k0] = (s2_eqreal(sacc1[k0], real(1.0e-20f)) || s2_eqreal(sacc2[k0], real(1.0e-20f))) ? real(0.0f) : tmabs;
  }

  bool lconv = false;
  if (p.iqcm == 0) {
    lconv = (hsabs <= p.pnums[1] || (hsrel <= p.pnums[0] && hscurv <= p.pnums[14])) &&
            (tmcurv <= p.pnums[15] && (tmrel <= p.pnums[0] || tmabs <= p.pnums[2]));
  } else {
    if (hsacc1[k0] != real(1.0e-20f) && hsacc2[k0] != real(-1.0f)) {
      lconv = (hsrel <= p.pnums[0] || hsabs <= p.pnums[1]);
    }
  }
  conv_hit = lconv ? 1 : 0;
}

// SACCUR Phase 1: shift + compute new HSACC2/SACC2 (swancom1.ftn:4679-4741)
SWG_FN void s2_saccur_prep_point(const S2Params& p, int32_t k1, const real* ac2_all,
                                        const real* spcsig, const real* dep2, real* hsacc1,
                                        real* hsacc2, real* sacc1, real* sacc2) {
  using namespace math::detail;
  const int32_t k0 = k1 - 1;
  if (dep2[k0] > p.depmin) {
    hsacc1[k0] = s2_max(real(1.0e-20f), hsacc2[k0]);
    sacc1[k0] = s2_max(real(1.0e-20f), sacc2[k0]);
    real sme_t = real(0.0f);
    real sme_b = real(0.0f);
    const real* const ac = ac2_all + static_cast<int64_t>(k0) * p.nb;
    for (int32_t is = 0; is < p.msc; ++is) {
      const real s = spcsig[is];
      const real s2 = mul_f(s, s);
      for (int32_t id = 0; id < p.mdc; ++id) {
        const real acs2 = mul_f(s2, ac[is * p.mdc + id]);
        const real acs3 = mul_f(s, acs2);
        sme_b = add_f(sme_b, acs2);
        sme_t = add_f(sme_t, acs3);
      }
    }
    sme_b = mul_f(mul_f(sme_b, p.frintf), p.ddir);
    sme_t = mul_f(mul_f(sme_t, p.frintf), p.ddir);
    if (sme_b <= real(0.0f)) {
      sacc2[k0] = real(1.0e-20f);
      hsacc2[k0] = real(1.0e-20f);
    } else {
      sacc2[k0] = s2_max(real(1.0e-20f), div_f(sme_t, sme_b));
      hsacc2[k0] = s2_max(real(1.0e-20f), mul_f(real(4.0f), sqrt_f(sme_b)));
    }
  } else {
    hsacc1[k0] = real(0.0f);
    sacc1[k0] = real(0.0f);
  }
}

// SACCUR Phase 2: evaluate convergence hit using exact HSMN2/SMN2 means (swancom1.ftn:4812-4862)
SWG_FN int32_t s2_saccur_check_point(const S2Params& p, int32_t k1, const real* dep2,
                                            const real* hsacc1, const real* hsacc2, const real* sacc1,
                                            const real* sacc2, real hsmn2, real smn2, real* delhs,
                                            real* deltm) {
  using namespace math::detail;
  const int32_t k0 = k1 - 1;
  if (!(dep2[k0] > p.depmin)) {
    if (deltm) deltm[k0] = real(0.0f);
    if (delhs) delhs[k0] = real(0.0f);
    return 0;
  }
  const real tmrel = div_f(s2_abs(sub_f(sacc2[k0], sacc1[k0])), sacc1[k0]);
  const real tmabs = s2_abs(sub_f(div_f(p.pi2, sacc2[k0]), div_f(p.pi2, sacc1[k0])));
  const real tmoval = div_f(s2_abs(sub_f(sacc2[k0], sacc1[k0])), smn2);
  const real hsrel = div_f(s2_abs(sub_f(hsacc2[k0], hsacc1[k0])), hsacc1[k0]);
  const real hsabs = s2_abs(sub_f(hsacc2[k0], hsacc1[k0]));
  const real hsoval = div_f(s2_abs(sub_f(hsacc2[k0], hsacc1[k0])), hsmn2);
  if (deltm) {
    deltm[k0] = (s2_eqreal(sacc1[k0], real(1.0e-20f)) || s2_eqreal(sacc2[k0], real(1.0e-20f))) ? real(0.0f) : tmabs;
  }
  if (delhs) delhs[k0] = hsabs;
  return ((tmrel <= p.pnums[0] || tmoval <= p.pnums[15]) &&
          (hsrel <= p.pnums[0] || hsoval <= p.pnums[14])) ? 1 : 0;
}

}  // namespace s2
}  // namespace swg
