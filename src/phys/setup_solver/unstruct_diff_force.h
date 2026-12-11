// Unstructured mesh spectral integration, diffraction parameter & derivatives, and radiation-stress force:
// single-source SWG_FN point routines and exact serial reference executors (CUDA executors live in d_m4_cuda.cuh).
//
// Provenance (pristine SWAN 41.51, external/swan4151/swan4151):
//   SwanIntgratSpc    SwanIntgratSpc.ftn90:102-348     p-th spectral moment (itype = 1, 2, 3, 4 + tail)
//   SwanDiffPar       SwanDiffPar.ftn90:157-460        unstructured diffraction DIFPARAM, DIFPARDX, DIFPARDY
//   SwanComputeForce  SwanComputeForce.ftn90:142-338   unstructured wave-induced radiation-stress force fx, fy
//   KSCIP1            swanser.ftn:558-725              reused from src/phys/mud_ice.h (kscip1_point, 0 ULP)
//
// DOUBLE PRECISION sites (SWAN's own DOUBLE PRECISION declarations, preserved verbatim):
//   - SwanComputeForce.ftn90:92,111-114   area, x0, x1, y0, y1
//   - SwanDiffPar.ftn90:107,131-134       carea, x0, x1, y0, y1
// All other arithmetic is binary32 (`real`) in exact Fortran left-to-right order (-ffp-contract=off / --fmad=false).
// Transcendentals use zero-ULP strict helpers (swg::math::strict::{powf, sinf}, swg::phys::obst_detail::cos_r).
// Single-source device subset (swg-kernels): raw pointers & PODs only, zero STL/alloc/I/O.
#pragma once
#include <cstdint>

#include "core/fn.h"
#include "math/bits.h"
#include "math/strict.h"
#include "phys/mud_ice.h"
#include "phys/obstacles.h"

namespace swg {
namespace phys {
namespace setup {

enum : uint32_t {
  kUnstrEvTailPowerTooSmall = 1u << 0,  // SwanIntgratSpc.ftn90:155-158 MSGERR(2), returns -999.
  kUnstrEvNonPosDualArea = 1u << 1,     // SwanComputeForce.ftn90:295-299 MSGERR(2), skips vertex
  kUnstrEvDiffDeltaNeg = 1u << 2,       // SwanDiffPar.ftn90:358 delta <= -1. (DIFPARAM stays 1.)
  kUnstrEvDiffNonPosArea = 1u << 3,     // SwanDiffPar.ftn90:336,439 carea <= 0d0
};

// Flat CSR view of SWAN's SwanGridobjects vertex/cell connectivity (all vertex/cell IDs 1-based as in Fortran).
struct UnstructMeshView {
  int32_t nverts = 0;
  int32_t ncells = 0;
  const real* xcugrd = nullptr;          // [nverts]
  const real* ycugrd = nullptr;          // [nverts]
  const real* verty = nullptr;           // [nverts] vert(ivert)%attr(VERTY)
  const int32_t* vmarker = nullptr;      // [nverts] vert(ivert)%atti(VMARKER)
  const int32_t* vert_cell_off = nullptr;  // [nverts + 1] CSR offsets into vert_cell_id / vert_next_cell
  const int32_t* vert_cell_id = nullptr;   // [tot_vc] vert(ivert)%cell(jc)%atti(CELLID) (1-based)
  const int32_t* vert_next_cell = nullptr; // [tot_vc] vert(ivert)%cell(jc)%atti(NEXTCELL) (1-based)
  const int32_t* cell_v1 = nullptr;      // [ncells] 1-based vertex IDs
  const int32_t* cell_v2 = nullptr;      // [ncells]
  const int32_t* cell_v3 = nullptr;      // [ncells]
  const real* cell_cx = nullptr;         // [ncells] cell(icell)%attr(CELLCX) (real, promoted to double at use)
  const real* cell_cy = nullptr;         // [ncells] cell(icell)%attr(CELLCY)
  const real* cell_area = nullptr;       // [ncells] cell(icell)%attr(CELLAREA) (SwanDiffPar only)
};

struct UnstructConst {
  int32_t mdc = 0, msc = 0;
  int32_t kspher = 0;
  real depmin = real(0.05f);
  real grav = real(9.81f);
  real rho = real(1025.0f);
  real ddir = real(0.0f);
  real frintf = real(0.0f);
  real pwtail1 = real(4.0f);  // PWTAIL(1)
  real alcq = real(0.0f);     // ALCQ (SwanIntgratSpc itype==2)
  real degrad = real(0.017453292519943295f);
  real yoffs = real(0.0f);
  real lendeg = real(111319.49079327358f);
};

// ---------------------------------------------------------------------------------------------------------------
// SwanIntgratSpc (SWAN 41.51 SwanIntgratSpc.ftn90:102-348)
//
// Integrates p-th moment over [fmin, fmax] for one vertex spectrum acloc(id, is) = acloc[id + mdc * is].
// itype: 1 = relative freq, 2 = absolute freq, 3 = wave number, 4 = group velocity.

SWG_FN real swan_intgrat_spc(const UnstructConst& c, real p, real fmin, real fmax, const real* spcsig,
                             const real* theta, const real* wpar, const real* ecs, real uloc, real vloc,
                             const real* acloc, int32_t itype, uint32_t* ev_out = nullptr) {
  const real q = p + real(1.0f);
  real pmom = real(0.0f);

  if (itype == 1) {
    // SwanIntgratSpc.ftn90:110-182
    for (int32_t is = 1; is < c.msc; ++is) {
      const real s_prev = spcsig[is - 1];
      const real s_cur = spcsig[is];
      const real ds = s_cur - s_prev;
      real cia = real(0.0f);
      real cib = real(0.0f);
      if (s_prev >= fmin && s_cur <= fmax) {
        cia = (real(0.5f) * math::strict::powf(s_prev, q)) * ds;
        cib = (real(0.5f) * math::strict::powf(s_cur, q)) * ds;
      } else if (s_cur > fmax) {
        const real dsf = fmax - s_prev;
        const real fq = math::strict::powf(fmax, q);
        cib = ((real(0.5f) * fq) * (dsf * dsf)) / ds;
        cia = ((real(0.5f) * (math::strict::powf(s_prev, q) + fq)) * dsf) - cib;
      } else if (s_cur > fmin) {
        const real dsf = s_cur - fmin;
        const real fq = math::strict::powf(fmin, q);
        cia = ((real(0.5f) * fq) * (dsf * dsf)) / ds;
        cib = ((real(0.5f) * (math::strict::powf(s_cur, q) + fq)) * dsf) - cia;
      }
      for (int32_t id = 0; id < c.mdc; ++id) {
        const real ead = cia * acloc[id + c.mdc * (is - 1)] + cib * acloc[id + c.mdc * is];
        pmom = pmom + (ead * ecs[id]) * c.ddir;
      }
      if (s_cur > fmax) break;
    }
    if (fmax > spcsig[c.msc - 1]) {
      if (c.msc > 3) {
        if (c.pwtail1 <= q) {
          if (ev_out != nullptr) *ev_out |= kUnstrEvTailPowerTooSmall;
          return real(-999.0f);
        }
        const real ftail = real(1.0f) / (c.pwtail1 - q);
        const real sm = spcsig[c.msc - 1];
        const real ctail = (fmax > real(100.0f))
                               ? real(0.0f)
                               : (math::strict::powf(fmax, q) * math::strict::powf(sm / fmax, c.pwtail1));
        const real smq_m_ct = math::strict::powf(sm, q) - ctail;
        for (int32_t id = 0; id < c.mdc; ++id) {
          const real ehfr = (acloc[id + c.mdc * (c.msc - 1)] * sm) * ecs[id];
          pmom = pmom + ((ehfr * smq_m_ct) * c.ddir) * ftail;
        }
      }
    }
  } else if (itype == 2) {
    // SwanIntgratSpc.ftn90:186-262
    for (int32_t id = 0; id < c.mdc; ++id) {
      const real ang = theta[id] + c.alcq;
      const real us = uloc * obst_detail::cos_r(ang) + vloc * math::strict::sinf(ang);
      for (int32_t is = 1; is < c.msc; ++is) {
        const real s_prev = spcsig[is - 1];
        const real s_cur = spcsig[is];
        const real ds = s_cur - s_prev;
        real omeg1 = s_prev + wpar[is - 1] * us;
        real omeg2 = s_cur + wpar[is] * us;
        real cia = real(0.0f);
        real cib = real(0.0f);
        if (s_prev >= fmin && s_cur <= fmax) {
          cia = ((real(0.5f) * math::strict::powf(omeg1, p)) * s_prev) * ds;
          cib = ((real(0.5f) * math::strict::powf(omeg2, p)) * s_cur) * ds;
        } else if (s_cur > fmax) {
          const real dsf = fmax - s_prev;
          omeg2 = fmax + ((wpar[is] * dsf + wpar[is - 1] * (ds - dsf)) * us) / ds;
          const real o2p = math::strict::powf(omeg2, p);
          cib = (((real(0.5f) * o2p) * fmax) * (dsf * dsf)) / ds;
          cia = ((real(0.5f) * (math::strict::powf(omeg1, p) * s_prev + o2p * fmax)) * dsf) - cib;
        } else if (s_cur > fmin) {
          const real dsf = s_cur - fmin;
          omeg1 = fmin + ((wpar[is - 1] * dsf + wpar[is] * (ds - dsf)) * us) / ds;
          const real o1p = math::strict::powf(omeg1, p);
          cia = (((real(0.5f) * o1p) * fmin) * (dsf * dsf)) / ds;
          cib = ((real(0.5f) * (math::strict::powf(omeg2, p) * s_cur + o1p * fmin)) * dsf) - cia;
        }
        const real ead = cia * acloc[id + c.mdc * (is - 1)] + cib * acloc[id + c.mdc * is];
        pmom = pmom + (ead * ecs[id]) * c.ddir;
        if (s_cur > fmax) break;
      }
    }
    if (fmax > spcsig[c.msc - 1]) {
      if (c.msc > 3) {
        const real ftail = real(1.0f) / (c.pwtail1 - real(1.0f));
        const real sm = spcsig[c.msc - 1];
        const real ctail = (fmax > real(100.0f))
                               ? real(0.0f)
                               : (math::strict::powf(fmax, q) * math::strict::powf(sm / fmax, c.pwtail1));
        for (int32_t id = 0; id < c.mdc; ++id) {
          const real ang = theta[id] + c.alcq;
          const real us = uloc * obst_detail::cos_r(ang) + vloc * math::strict::sinf(ang);
          const real omeg2 = sm + wpar[c.msc - 1] * us;
          const real ehfr = (acloc[id + c.mdc * (c.msc - 1)] * sm) * ecs[id];
          pmom = pmom + ((ehfr * (math::strict::powf(omeg2, p) * sm - ctail)) * c.ddir) * ftail;
        }
      }
    }
  } else if (itype == 3 || itype == 4) {
    // SwanIntgratSpc.ftn90:266-342
    for (int32_t is = 1; is < c.msc; ++is) {
      const real s_prev = spcsig[is - 1];
      const real s_cur = spcsig[is];
      const real ds = s_cur - s_prev;
      real cia = real(0.0f);
      real cib = real(0.0f);
      if (s_prev >= fmin && s_cur <= fmax) {
        cia = ((real(0.5f) * math::strict::powf(wpar[is - 1], p)) * s_prev) * ds;
        cib = ((real(0.5f) * math::strict::powf(wpar[is], p)) * s_cur) * ds;
      } else if (s_cur > fmax) {
        const real dsf = fmax - s_prev;
        const real wloc = (wpar[is] * dsf + wpar[is - 1] * (ds - dsf)) / ds;
        const real wp = math::strict::powf(wloc, p);
        cib = (((real(0.5f) * wp) * fmax) * (dsf * dsf)) / ds;
        cia = ((real(0.5f) * (math::strict::powf(wpar[is - 1], p) * s_prev + wp * fmax)) * dsf) - cib;
      } else if (s_cur > fmin) {
        const real dsf = s_cur - fmin;
        const real wloc = (wpar[is - 1] * dsf + wpar[is] * (ds - dsf)) / ds;
        const real wp = math::strict::powf(wloc, p);
        cia = (((real(0.5f) * wp) * fmin) * (dsf * dsf)) / ds;
        cib = ((real(0.5f) * (math::strict::powf(wpar[is], p) * s_cur + wp * fmin)) * dsf) - cia;
      }
      for (int32_t id = 0; id < c.mdc; ++id) {
        const real ead = cia * acloc[id + c.mdc * (is - 1)] + cib * acloc[id + c.mdc * is];
        pmom = pmom + (ead * ecs[id]) * c.ddir;
      }
      if (s_cur > fmax) break;
    }
    if (fmax > spcsig[c.msc - 1]) {
      if (c.msc > 3) {
        const real ftail = real(1.0f) / (c.pwtail1 - real(1.0f));
        const real sm = spcsig[c.msc - 1];
        real ctail = real(0.0f);
        if (!(fmax > real(100.0f))) {
          if (itype == 3) {
            ctail = (math::strict::powf(real(1.0f) / c.grav, p) *
                     math::strict::powf(fmax, real(2.0f) * p + real(1.0f))) *
                    math::strict::powf(sm / fmax, c.pwtail1);
          } else {
            ctail = (math::strict::powf(real(0.5f) * c.grav, p) * math::strict::powf(fmax, real(1.0f) - p)) *
                    math::strict::powf(sm / fmax, c.pwtail1);
          }
        }
        const real wp_sm_m_ct = math::strict::powf(wpar[c.msc - 1], p) * sm - ctail;
        for (int32_t id = 0; id < c.mdc; ++id) {
          const real ehfr = (acloc[id + c.mdc * (c.msc - 1)] * sm) * ecs[id];
          pmom = pmom + ((ehfr * wp_sm_m_ct) * c.ddir) * ftail;
        }
      }
    }
  }
  return pmom;
}

// ---------------------------------------------------------------------------------------------------------------
// SwanDiffPar (SWAN 41.51 SwanDiffPar.ftn90:157-460)

// Stage 1: per-vertex hs, k, cg using caller scratch kloc_v[msc], cgloc_v[msc], ecs_ones[mdc] (SwanDiffPar.ftn90:170-212).
SWG_FN uint32_t swan_diffpar_moments_vertex(const UnstructConst& c, int32_t ivert0, const real* ac2, const real* dep2,
                                            const real* spcsig, const real* ecs_ones, real* kloc_v, real* cgloc_v,
                                            real& hs_out, real& k_out, real& cg_out) {
  hs_out = real(0.0f);
  k_out = real(10.0f);
  cg_out = real(0.0f);
  const real deploc = dep2[ivert0];
  if (deploc <= c.depmin) return 0u;

  for (int32_t is = 0; is < c.msc; ++is) {
    const DispParams dp = kscip1_point(spcsig[is], deploc, c.grav);
    kloc_v[is] = dp.k;
    cgloc_v[is] = dp.cg;
  }
  const real* acloc = ac2 + static_cast<size_t>(ivert0) * static_cast<size_t>(c.mdc * c.msc);
  uint32_t ev = 0u;
  const real etot = swan_intgrat_spc(c, real(0.0f), real(0.0f), real(1000.0f), spcsig, ecs_ones, kloc_v, ecs_ones,
                                     real(0.0f), real(0.0f), acloc, 1, &ev);
  const real ktot = swan_intgrat_spc(c, real(1.0f), real(0.0f), real(1000.0f), spcsig, ecs_ones, kloc_v, ecs_ones,
                                     real(0.0f), real(0.0f), acloc, 3, &ev);
  const real ctot = swan_intgrat_spc(c, real(1.0f), real(0.0f), real(1000.0f), spcsig, ecs_ones, cgloc_v, ecs_ones,
                                     real(0.0f), real(0.0f), acloc, 4, &ev);
  if (etot > real(0.0f)) {
    hs_out = real(4.0f) * sqrt_r(etot);
    k_out = ktot / etot;
    cg_out = ctot / etot;
  }
  return ev;
}

// Stage 2: per-vertex DIFPARAM(ivert) (SwanDiffPar.ftn90:216-362).
SWG_FN uint32_t swan_diffpar_param_vertex(const UnstructConst& c, const UnstructMeshView& m, int32_t ivert0,
                                          const real* dep2, const real* hs, const real* k_arr, const real* cg,
                                          real& difparam_out) {
  difparam_out = real(1.0f);
  if (m.vmarker[ivert0] == 1) return 0u;
  const real cslat = obst_detail::cos_r(c.degrad * (m.verty[ivert0] + c.yoffs));

  // SWAN 41.51 SwanDiffPar.ftn90:107,131-134 DOUBLE PRECISION carea, x0, x1, y0, y1
  double carea = 0.0;
  real dgxdx = real(0.0f);
  real dgydy = real(0.0f);
  const int32_t jc_lo = m.vert_cell_off[ivert0];
  const int32_t jc_hi = m.vert_cell_off[ivert0 + 1];

  for (int32_t jc = jc_lo; jc < jc_hi; ++jc) {
    const int32_t icell0 = m.vert_cell_id[jc] - 1;
    const int32_t v1 = m.cell_v1[icell0] - 1;
    const int32_t v2 = m.cell_v2[icell0] - 1;
    const int32_t v3 = m.cell_v3[icell0] - 1;
    if (dep2[v1] <= c.depmin || dep2[v2] <= c.depmin || dep2[v3] <= c.depmin) return 0u;

    const double x0 = static_cast<double>(m.cell_cx[icell0]);
    const double y0 = static_cast<double>(m.cell_cy[icell0]);
    const real area0 = m.cell_area[icell0];
    const real cg0 = ((cg[v1] + cg[v2]) + cg[v3]) / real(3.0f);
    const real k0 = ((k_arr[v1] + k_arr[v2]) + k_arr[v3]) / real(3.0f);
    real dhsdx = (real(0.5f) *
                  ((hs[v1] * (m.ycugrd[v2] - m.ycugrd[v3]) + hs[v2] * (m.ycugrd[v3] - m.ycugrd[v1])) +
                   hs[v3] * (m.ycugrd[v1] - m.ycugrd[v2]))) /
                 area0;
    real dhsdy = (real(0.5f) *
                  ((hs[v1] * (m.xcugrd[v3] - m.xcugrd[v2]) + hs[v2] * (m.xcugrd[v1] - m.xcugrd[v3])) +
                   hs[v3] * (m.xcugrd[v2] - m.xcugrd[v1]))) /
                 area0;
    if (c.kspher > 0) {
      dhsdx = dhsdx / (cslat * c.lendeg);
      dhsdy = dhsdy / c.lendeg;
    }
    const real dgx0 = (cg0 * dhsdx) / k0;
    const real dgy0 = (cg0 * dhsdy) / k0;

    const int32_t jcell0 = m.vert_next_cell[jc] - 1;
    const int32_t w1 = m.cell_v1[jcell0] - 1;
    const int32_t w2 = m.cell_v2[jcell0] - 1;
    const int32_t w3 = m.cell_v3[jcell0] - 1;
    const double x1 = static_cast<double>(m.cell_cx[jcell0]);
    const double y1 = static_cast<double>(m.cell_cy[jcell0]);
    const real area1 = m.cell_area[jcell0];
    const real cg1 = ((cg[w1] + cg[w2]) + cg[w3]) / real(3.0f);
    const real k1 = ((k_arr[w1] + k_arr[w2]) + k_arr[w3]) / real(3.0f);
    dhsdx = (real(0.5f) *
             ((hs[w1] * (m.ycugrd[w2] - m.ycugrd[w3]) + hs[w2] * (m.ycugrd[w3] - m.ycugrd[w1])) +
              hs[w3] * (m.ycugrd[w1] - m.ycugrd[w2]))) /
            area1;
    dhsdy = (real(0.5f) *
             ((hs[w1] * (m.xcugrd[w3] - m.xcugrd[w2]) + hs[w2] * (m.xcugrd[w1] - m.xcugrd[w3])) +
              hs[w3] * (m.xcugrd[w2] - m.xcugrd[w1]))) /
            area1;
    if (c.kspher > 0) {
      dhsdx = dhsdx / (cslat * c.lendeg);
      dhsdy = dhsdy / c.lendeg;
    }
    const real dgx1 = (cg1 * dhsdx) / k1;
    const real dgy1 = (cg1 * dhsdy) / k1;

    carea = (carea + x0 * y1) - x1 * y0;
    dgxdx = dgxdx + (dgx0 + dgx1) * static_cast<real>(y1 - y0);
    dgydy = dgydy + (dgy0 + dgy1) * static_cast<real>(x0 - x1);
  }

  if (carea > 0.0) {
    const real carea_f = static_cast<real>(carea);
    dgxdx = dgxdx / carea_f;
    dgydy = dgydy / carea_f;
    if (c.kspher > 0) {
      dgxdx = dgxdx / (cslat * c.lendeg);
      dgydy = dgydy / c.lendeg;
    }
    const real denom = (k_arr[ivert0] * cg[ivert0]) * hs[ivert0];
    const real delta = (denom > real(0.0f)) ? ((dgxdx + dgydy) / denom) : real(0.0f);
    if (delta > real(-1.0f)) {
      difparam_out = sqrt_r(real(1.0f) + delta);
      return 0u;
    }
    return kUnstrEvDiffDeltaNeg;
  }
  return kUnstrEvDiffNonPosArea;
}

// Stage 3: per-vertex DIFPARDX(ivert), DIFPARDY(ivert) (SwanDiffPar.ftn90:372-458).
SWG_FN uint32_t swan_diffpar_grad_vertex(const UnstructConst& c, const UnstructMeshView& m, int32_t ivert0,
                                         const real* dep2, const real* difparam, real& dx_out, real& dy_out) {
  dx_out = real(0.0f);
  dy_out = real(0.0f);
  if (m.vmarker[ivert0] == 1) return 0u;
  const real cslat = obst_detail::cos_r(c.degrad * (m.verty[ivert0] + c.yoffs));

  // SWAN 41.51 SwanDiffPar.ftn90:107,131-134 DOUBLE PRECISION carea, x0, x1, y0, y1
  double carea = 0.0;
  real dgxdx = real(0.0f);
  real dgydy = real(0.0f);
  const int32_t jc_lo = m.vert_cell_off[ivert0];
  const int32_t jc_hi = m.vert_cell_off[ivert0 + 1];

  for (int32_t jc = jc_lo; jc < jc_hi; ++jc) {
    const int32_t icell0 = m.vert_cell_id[jc] - 1;
    const int32_t v1 = m.cell_v1[icell0] - 1;
    const int32_t v2 = m.cell_v2[icell0] - 1;
    const int32_t v3 = m.cell_v3[icell0] - 1;
    if (dep2[v1] <= c.depmin || dep2[v2] <= c.depmin || dep2[v3] <= c.depmin) return 0u;

    const double x0 = static_cast<double>(m.cell_cx[icell0]);
    const double y0 = static_cast<double>(m.cell_cy[icell0]);
    const real difp0 = ((difparam[v1] + difparam[v2]) + difparam[v3]) / real(3.0f);

    const int32_t jcell0 = m.vert_next_cell[jc] - 1;
    const int32_t w1 = m.cell_v1[jcell0] - 1;
    const int32_t w2 = m.cell_v2[jcell0] - 1;
    const int32_t w3 = m.cell_v3[jcell0] - 1;
    const double x1 = static_cast<double>(m.cell_cx[jcell0]);
    const double y1 = static_cast<double>(m.cell_cy[jcell0]);
    const real difp1 = ((difparam[w1] + difparam[w2]) + difparam[w3]) / real(3.0f);

    carea = (carea + x0 * y1) - x1 * y0;
    dgxdx = dgxdx + (difp0 + difp1) * static_cast<real>(y1 - y0);
    dgydy = dgydy + (difp0 + difp1) * static_cast<real>(x0 - x1);
  }

  if (carea > 0.0) {
    const real carea_f = static_cast<real>(carea);
    dgxdx = dgxdx / carea_f;
    dgydy = dgydy / carea_f;
    if (c.kspher > 0) {
      dgxdx = dgxdx / (cslat * c.lendeg);
      dgydy = dgydy / c.lendeg;
    }
    dx_out = dgxdx;
    dy_out = dgydy;
    return 0u;
  }
  return kUnstrEvDiffNonPosArea;
}

// Exact serial reference executor of SwanDiffPar (SwanDiffPar.ftn90:157-460).
// Scratch: hs[nverts], k[nverts], cg[nverts], kloc[msc], cgloc[msc], ecs_ones[mdc].
SWG_FN uint32_t swan_diffpar_serial(const UnstructConst& c, const UnstructMeshView& m, const real* ac2,
                                    const real* dep2, const real* spcsig, real* hs_tmp, real* k_tmp, real* cg_tmp,
                                    real* kloc_tmp, real* cgloc_tmp, real* ecs_ones_tmp, real* difparam_out,
                                    real* difpardx_out, real* difpardy_out) {
  uint32_t ev = 0u;
  for (int32_t id = 0; id < c.mdc; ++id) ecs_ones_tmp[id] = real(1.0f);
  for (int32_t v = 0; v < m.nverts; ++v) {
    ev |= swan_diffpar_moments_vertex(c, v, ac2, dep2, spcsig, ecs_ones_tmp, kloc_tmp, cgloc_tmp, hs_tmp[v], k_tmp[v],
                                      cg_tmp[v]);
  }
  for (int32_t v = 0; v < m.nverts; ++v) {
    ev |= swan_diffpar_param_vertex(c, m, v, dep2, hs_tmp, k_tmp, cg_tmp, difparam_out[v]);
  }
  for (int32_t v = 0; v < m.nverts; ++v) {
    ev |= swan_diffpar_grad_vertex(c, m, v, dep2, difparam_out, difpardx_out[v], difpardy_out[v]);
  }
  return ev;
}

// ---------------------------------------------------------------------------------------------------------------
// SwanComputeForce (SWAN 41.51 SwanComputeForce.ftn90:142-338)

// Stage 1: per-vertex radiation stresses sxx, sxy, syy (SwanComputeForce.ftn90:155-214).
SWG_FN void swan_force_stress_vertex(const UnstructConst& c, int32_t ivert0, const real* ac2, const real* dep2,
                                     const real* hs, const real* spcsig, const real* spcdir, real& sxx_out,
                                     real& sxy_out, real& syy_out) {
  sxx_out = real(0.0f);
  sxy_out = real(0.0f);
  syy_out = real(0.0f);
  const real deploc = dep2[ivert0];
  if (deploc <= c.depmin || !(hs[ivert0] != real(0.0f))) return;

  const real* acloc = ac2 + static_cast<size_t>(ivert0) * static_cast<size_t>(c.mdc * c.msc);
  const real* sp4 = spcdir + 3 * c.mdc;  // cos^2
  const real* sp5 = spcdir + 4 * c.mdc;  // cos*sin
  const real* sp6 = spcdir + 5 * c.mdc;  // sin^2

  real sxxsums = real(0.0f);
  real sxysums = real(0.0f);
  real syysums = real(0.0f);
  for (int32_t is = 0; is < c.msc; ++is) {
    const real sig = spcsig[is];
    const real nloc = kscip1_point(sig, deploc, c.grav).n;
    real sxxsumd = real(0.0f);
    real sxysumd = real(0.0f);
    real syysumd = real(0.0f);
    for (int32_t id = 0; id < c.mdc; ++id) {
      const real a = acloc[id + c.mdc * is];
      sxxsumd = sxxsumd + (nloc * (sp4[id] + real(1.0f)) - real(0.5f)) * a;
      sxysumd = sxysumd + (nloc * sp5[id]) * a;
      syysumd = syysumd + (nloc * (sp6[id] + real(1.0f)) - real(0.5f)) * a;
    }
    const real sig2 = sig * sig;
    sxxsums = sxxsums + sxxsumd * sig2;
    sxysums = sxysums + sxysumd * sig2;
    syysums = syysums + syysumd * sig2;
  }
  sxx_out = (sxxsums * c.ddir) * c.frintf;
  sxy_out = (sxysums * c.ddir) * c.frintf;
  syy_out = (syysums * c.ddir) * c.frintf;
}

// Stage 2: per-vertex wave-induced force fx, fy from centroid dual gradient (SwanComputeForce.ftn90:218-324).
SWG_FN uint32_t swan_force_grad_vertex(const UnstructConst& c, const UnstructMeshView& m, int32_t ivert0,
                                       const real* dep2, const real* sxx, const real* sxy, const real* syy,
                                       real& fx_out, real& fy_out) {
  fx_out = real(0.0f);
  fy_out = real(0.0f);
  if (m.vmarker[ivert0] == 1) return 0u;

  // SWAN 41.51 SwanComputeForce.ftn90:92,111-114 DOUBLE PRECISION area, x0, x1, y0, y1
  double area = 0.0;
  real dsxxdx = real(0.0f);
  real dsxydx = real(0.0f);
  real dsxydy = real(0.0f);
  real dsyydy = real(0.0f);
  const int32_t jc_lo = m.vert_cell_off[ivert0];
  const int32_t jc_hi = m.vert_cell_off[ivert0 + 1];

  for (int32_t jc = jc_lo; jc < jc_hi; ++jc) {
    const int32_t icell0 = m.vert_cell_id[jc] - 1;
    const int32_t v1 = m.cell_v1[icell0] - 1;
    const int32_t v2 = m.cell_v2[icell0] - 1;
    const int32_t v3 = m.cell_v3[icell0] - 1;
    if (dep2[v1] <= c.depmin || dep2[v2] <= c.depmin || dep2[v3] <= c.depmin) return 0u;

    const double x0 = static_cast<double>(m.cell_cx[icell0]);
    const double y0 = static_cast<double>(m.cell_cy[icell0]);
    const real sxx0 = ((sxx[v1] + sxx[v2]) + sxx[v3]) / real(3.0f);
    const real sxy0 = ((sxy[v1] + sxy[v2]) + sxy[v3]) / real(3.0f);
    const real syy0 = ((syy[v1] + syy[v2]) + syy[v3]) / real(3.0f);

    const int32_t jcell0 = m.vert_next_cell[jc] - 1;
    const int32_t w1 = m.cell_v1[jcell0] - 1;
    const int32_t w2 = m.cell_v2[jcell0] - 1;
    const int32_t w3 = m.cell_v3[jcell0] - 1;
    const double x1 = static_cast<double>(m.cell_cx[jcell0]);
    const double y1 = static_cast<double>(m.cell_cy[jcell0]);
    const real sxx1 = ((sxx[w1] + sxx[w2]) + sxx[w3]) / real(3.0f);
    const real sxy1 = ((sxy[w1] + sxy[w2]) + sxy[w3]) / real(3.0f);
    const real syy1 = ((syy[w1] + syy[w2]) + syy[w3]) / real(3.0f);

    area = (area + x0 * y1) - x1 * y0;
    const real dy = static_cast<real>(y1 - y0);
    const real dx = static_cast<real>(x1 - x0);
    dsxxdx = dsxxdx + (sxx0 + sxx1) * dy;
    dsxydx = dsxydx + (sxy0 + sxy1) * dy;
    dsxydy = dsxydy + (sxy0 + sxy1) * dx;
    dsyydy = dsyydy + (syy0 + syy1) * dx;
  }

  if (area <= 0.0) return kUnstrEvNonPosDualArea;
  const real area_f = static_cast<real>(area);
  dsxxdx = dsxxdx / area_f;
  dsxydx = dsxydx / area_f;
  dsxydy = (-dsxydy) / area_f;
  dsyydy = (-dsyydy) / area_f;

  if (c.kspher > 0) {
    const real cslat = obst_detail::cos_r(c.degrad * (m.verty[ivert0] + c.yoffs));
    dsxxdx = dsxxdx / (cslat * c.lendeg);
    dsxydx = dsxydx / (cslat * c.lendeg);
    dsxydy = dsxydy / c.lendeg;
    dsyydy = dsyydy / c.lendeg;
  }

  fx_out = ((-c.rho) * c.grav) * (dsxxdx + dsxydy);
  fy_out = ((-c.rho) * c.grav) * (dsxydx + dsyydy);
  return 0u;
}

// Exact serial reference executor of SwanComputeForce (SwanComputeForce.ftn90:142-338).
// Scratch: sxx[nverts], sxy[nverts], syy[nverts].
SWG_FN uint32_t swan_compute_force_serial(const UnstructConst& c, const UnstructMeshView& m, const real* ac2,
                                          const real* dep2, const real* hs, const real* spcsig, const real* spcdir,
                                          real* sxx_tmp, real* sxy_tmp, real* syy_tmp, real* fx_out, real* fy_out) {
  for (int32_t v = 0; v < m.nverts; ++v) {
    swan_force_stress_vertex(c, v, ac2, dep2, hs, spcsig, spcdir, sxx_tmp[v], sxy_tmp[v], syy_tmp[v]);
  }
  uint32_t ev = 0u;
  for (int32_t v = 0; v < m.nverts; ++v) {
    ev |= swan_force_grad_vertex(c, m, v, dep2, sxx_tmp, sxy_tmp, syy_tmp, fx_out[v], fy_out[v]);
  }
  return ev;
}

}  // namespace setup
}  // namespace phys
}  // namespace swg
