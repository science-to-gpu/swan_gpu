// Complete single-source CPU/CUDA OPTG=5 unstructured vertex solver (SwanCompUnstruc celloop).
// Provenance:
//   SWAN 41.51 SwanCompUnstruc.ftn90:858-1333  vertloop / celloop orchestration
//   SWAN 41.51 swancom1.ftn:5785-6025          SINTGRL (EMAX rescale, moments, Ursell/Biphas, FRABRE, COMPDA)
//   SWAN 41.51 swancom1.ftn:7293-7635          SOURCE (OPTG==5 adds onto transport; SBOT -> SSURF -> SWIND -> SWCAP -> TRIAD -> SWSNL2)
//   SWAN 41.51 swancom2.ftn:332-542            SBOT (IBOT = 1, 2, 3 + VARFR)
//   SWAN 41.51 swancom2.ftn:2092-2195          SSURF (ISURF = 1, reuses phys/ssurf.h)
//   SWAN 41.51 swancom3.ftn:357-528,1521-1536  WNDPAR (IWIND = 1, 2 + ALIMW/GROWW) & WINDP3
//   SWAN 41.51 swancom3.ftn:1770-2914          SWIND0, SWIND3, SWIND5 (reuses phys/swind_ext.h)
//   SWAN 41.51 swancom2.ftn:2468-2686          SWCAP (IWCAP = 1, 2, 7, reuses phys/swcap_ext.h)
//   SWAN 41.51 swancom4.ftn:3968-4399          SWLTA (ITRIAD = 1) & SWDCTA (ITRIAD = 5, reuses phys/triad.h)
//   SWAN 41.51 swancom4.ftn:1420-1650          SWSNL2 (IQUAD = 2, reuses phys/snl2.h)
//
// Register-spill hygiene (sm_61 & sm_120 0-spill guarantee):
//   - All per-vertex working arrays live in pre-allocated worker-slot memory (v.slots), ZERO stack arrays.
//   - Phases are split into __noinline__ device helpers so ptxas allocates registers per phase.
//   - NEVER add __restrict__ to workspace / ac2 pointers across lane.barrier() (FINDINGS E32).
#pragma once
#include <cstdint>

#include "core/fn.h"
#include "core/lane.h"
#include "core/policy.h"
#include "math/bits.h"
#include "math/strict.h"
#include "phys/m1pos_sbot.h"
#include "phys/snl2.h"
#include "phys/ssurf.h"
#include "phys/swcap_ext.h"
#include "phys/swind_ext.h"
#include "phys/triad.h"
#include "unstruct/unstruct_geom.h"
#include "unstruct/unstruct_model.h"

namespace swg {
namespace unstruct {

#if defined(__CUDACC__)
#define SWG_UNS_NOINLINE __host__ __device__ __noinline__
#else
#define SWG_UNS_NOINLINE inline
#endif

namespace pt_detail {

// Safe double <-> pair of real(f32) bit packing in workspace scalar slots (SWAN's DOUBLE PRECISION SSURF).
SWG_FN void store_f64_pair(real* dst, double v) {
  const uint64_t u = math::detail::f64_to_u64(v);
  dst[0] = math::detail::u32_to_f32(static_cast<uint32_t>(u & 0xFFFFFFFFull));
  dst[1] = math::detail::u32_to_f32(static_cast<uint32_t>(u >> 32));
}

SWG_FN double load_f64_pair(const real* src) {
  const uint64_t lo = static_cast<uint64_t>(math::detail::f32_to_u32(src[0]));
  const uint64_t hi = static_cast<uint64_t>(math::detail::f32_to_u32(src[1]));
  return math::detail::u64_to_f64((hi << 32) | lo);
}

SWG_FN int32_t* ws_i32(real* w, int32_t off) { return reinterpret_cast<int32_t*>(w + off); }
SWG_FN const int32_t* ws_ci32(const real* w, int32_t off) { return reinterpret_cast<const int32_t*>(w + off); }

enum CellMetaIdx : int32_t {
  kCM_Vs0 = 0,
  kCM_Vs1 = 1,
  kCM_Vs2 = 2,
  kCM_Iddlow = 3,
  kCM_Iddtop = 4,
  kCM_Idtot = 5,
  kCM_Isslow = 6,
  kCM_Isstop = 7,
  kCM_Istot = 8,
  kCM_Swpnr = 9,
};

// SWAN 41.51 swancom3.ftn:357-528 WNDPAR (IWIND = 1 or 2) storing ALIMW and GROWW for WINDP3.
template <class Lane>
SWG_FN void run_wndpar_with_limits(const UnstructParams& p, int32_t eff_iwind, int32_t iter,
                                   int32_t ivert0, int32_t isstop, const int32_t* idcmin,
                                   const int32_t* idcmax, const UnstructWindPt& wp,
                                   const real* ac2_v, const real* spcsig, const real* ecos,
                                   const real* esin, const real* kwave1, const real* cgo1,
                                   real dep2, real aiceloc, real* alimw, real* groww,
                                   real* rhs, real* amat_d, Lane& lane) {
  using namespace math::detail;
  const int32_t mdc = p.mdc;
  const int32_t msc = p.msc;
  const int32_t nb = p.nb;
  const int32_t idwmin = wp.idwmin[0];
  const int32_t idwmax = wp.idwmax[0];
  const real wind10 = wp.wind10[0];
  const real ctw = wp.ctw[0];
  const real stw = wp.stw[0];

  // Zero ALIMW and GROWW (swancom3.ftn:357-362)
  lane.for_bins(nb, [=](int32_t bi) {
    alimw[bi] = real(0.0f);
    groww[bi] = real(0.0f);
  });
  lane.barrier();

  // Compute point scalars (Swancom3.ftn:368-409, 457) using phys::wndpar_ext_prepare
  phys::WindExtConst wc;
  wc.iwind = eff_iwind;
  wc.iwcap = p.iwcap;
  wc.igen = p.igen;
  wc.pi = p.pi;
  wc.pi2 = p.pi2;
  wc.grav = p.grav;
  wc.ddir = p.ddir;
  wc.xis = p.xis;
  wc.frinth = p.frinth;
  wc.frintf = p.frintf;
  wc.pwtail6 = p.pwtail[5];
  wc.icewind = p.icewind;
  wc.pwind1 = p.pwind[0];
  wc.pwind2 = p.pwind[1];
  wc.pwind3 = p.pwind[2];
  wc.pwind4 = p.pwind[3];
  wc.pwind5 = p.pwind[4];
  wc.pwind6 = p.pwind[5];
  wc.pwind9 = p.pwind[8];
  wc.pwind10 = p.pwind[9];
  wc.pwind11 = p.pwind[10];
  wc.pwind12 = p.pwind[11];
  wc.pwind13 = p.pwind[12];
  wc.pwind14 = p.pwind[13];
  wc.pwind15 = p.pwind[14];
  wc.pwind16 = p.pwind[15];
  wc.pwind17 = p.pwind[16];
  wc.pwind31 = p.pwind[30];

  auto ac2_at = [=](int32_t id0, int32_t is0) -> real {
    return ac2_v[id0 + is0 * mdc];
  };
  (void)ivert0;
  const phys::WndparExtState st =
      phys::wndpar_ext_prepare<math::Strict, false>(wc, mdc, msc, ac2_at, spcsig, idwmin, idwmax,
                                                    dep2, wind10, aiceloc, nullptr);

  // Fill ALIMW and GROWW across wind sector (swancom3.ftn:415-450)
  const bool gen3_iter1 = (iter == 1 && p.igen == 3);
  const real two_over_pi = div_f(real(2.0f), p.pi);
  lane.for_bins(isstop, [=](int32_t is) {
    const real sig = spcsig[is];
    const real k = kwave1[is];
    const real k3 = mul_f(mul_f(k, k), k);
    const real temp1 = div_f(st.alpm, mul_f(mul_f(real(2.0f), k3), cgo1[is]));
    const real arg2 = detail::u_min(real(2.0f), div_f(st.sigpkd, sig));
    const real a2 = mul_f(arg2, arg2);
    const real temp2 = math::strict::expf(mul_f(div_f(real(-5.0f), real(4.0f)), mul_f(a2, a2)));
    const real alim1d = div_f(mul_f(temp1, temp2), sig);
    for (int32_t iddum = idwmin; iddum <= idwmax; ++iddum) {
      const int32_t id0 = detail::u_wrap_id0(iddum, mdc);
      const real cosdif = add_f(mul_f(ecos[id0], ctw), mul_f(esin[id0], stw));
      real dirdis;
      if (gen3_iter1) {
        dirdis = mul_f(real(0.434917f), math::strict::powf(detail::u_max(real(0.0f), cosdif), real(0.6f)));
      } else {
        dirdis = mul_f(two_over_pi, mul_f(cosdif, cosdif));
      }
      const int32_t bi = id0 + is * mdc;
      const real al = mul_f(alim1d, dirdis);
      alimw[bi] = al;
      groww[bi] = (ac2_v[bi] <= al) ? real(1.0f) : real(0.0f);
    }
  });
  lane.barrier();

  // Accumulate WNDPAR linear/exponential source or dissipation across sweep sector (swancom3.ftn:459-528)
  const real pwind2 = p.pwind[1];
  const real pwind3 = p.pwind[2];
  const real pwind4 = p.pwind[3];
  const real pwind9 = p.pwind[8];
  const real grav = p.grav;
  const real twopi = st.twopi;
  const real twopi2 = mul_f(twopi, twopi);
  const real sig_thr = mul_f(real(0.7f), st.sigpkd);

  lane.for_bins(isstop, [=](int32_t is) {
    const real sigma = spcsig[is];
    const real sigtpi = mul_f(sigma, twopi);
    const real cinv = div_f(kwave1[is], sigma);
    const real factb = div_f(mul_f(mul_f(pwind2, pwind9), sigma), twopi);
    const real sig2 = mul_f(sigma, sigma);
    for (int32_t iddum = idcmin[is]; iddum <= idcmax[is]; ++iddum) {
      const int32_t id0 = detail::u_wrap_id0(iddum, mdc);
      const int32_t bi = id0 + is * mdc;
      const real ac2cen = ac2_v[bi];
      const real cosdif = add_f(mul_f(ecos[id0], ctw), mul_f(esin[id0], stw));
      if (groww[bi] != real(0.0f)) {
        real adum = real(0.0f);
        if (sigma >= sig_thr) {
          const real wc_v = mul_f(wind10, cosdif);
          const real wc2 = mul_f(wc_v, wc_v);
          const real raw = mul_f(st.facta, mul_f(wc2, wc2));
          adum = detail::u_max(real(0.0f), div_f(raw, sigtpi));
        }
        const real b0 = sub_f(mul_f(mul_f(wind10, cinv), cosdif), pwind3);
        const real bdum = mul_f(mul_f(factb, detail::u_max(real(0.0f), b0)), real(5.0f));
        real ds = add_f(adum, mul_f(bdum, ac2cen));
        if (aiceloc > real(0.0f)) ds = mul_f(ds, st.factor_on_sin);
        rhs[bi] = add_f(rhs[bi], ds);
      } else if (ac2cen > real(0.0f)) {
        real tauinv = real(0.0f);
        if (cosdif >= real(0.0f)) {
          tauinv = div_f(mul_f(mul_f(sig2, wind10), detail::u_abs(cosdif)),
                         mul_f(mul_f(pwind4, grav), twopi2));
        }
        real de = mul_f(tauinv, alimw[bi]);
        real di = tauinv;
        if (aiceloc > real(0.0f)) {
          de = mul_f(de, st.factor_on_sin);
          di = mul_f(di, st.factor_on_sin);
        }
        rhs[bi] = add_f(rhs[bi], de);
        amat_d[bi] = add_f(amat_d[bi], di);
      }
    }
  });
  lane.barrier();
}

// ---- Phase 0: Gradients (SwanGradDepthorK + optional SwanGradVel) ---------------------------------------
template <bool kMutants, class Lane>
SWG_UNS_NOINLINE void phase_grad(const UnstructDeviceViews* vp, int32_t ivert0, real* w, Lane lane) {
  const UnstructDeviceViews& v = *vp;
  const UnstructParams& p = v.p;
  if (lane.leader()) {
    const real* dep2 = v.compda + static_cast<int64_t>(p.jdp2) * p.nverts;
    real dhdx = real(0.0f), dhdy = real(0.0f);
    real* dkdx = w + v.ws.dkdx;
    real* dkdy = w + v.ws.dkdy;
    unstruct_grad_depth_or_k<kMutants>(
        ivert0, p.msc, p.irefr, p.itfre, p.icur, static_cast<int32_t>(p.pnums[31]), p.kspher,
        p.depmin, p.grav, p.degrad, p.lendeg, p.yoffs,
        v.vcell_ptr, v.vcell, v.vnextcell, v.vmarker, v.vert_y, v.coslat,
        v.cells, dep2, v.spcsig, p.mutant, dhdx, dhdy, dkdx, dkdy);
    real* scal = w + v.ws.scal;
    scal[kUWS_Dhdx] = dhdx;
    scal[kUWS_Dhdy] = dhdy;
    real duxdx = real(0.0f), duxdy = real(0.0f), duydx = real(0.0f), duydy = real(0.0f);
    if (p.icur != 0 && p.jvx2 >= 0 && p.jvy2 >= 0) {
      const real* ux2 = v.compda + static_cast<int64_t>(p.jvx2) * p.nverts;
      const real* uy2 = v.compda + static_cast<int64_t>(p.jvy2) * p.nverts;
      unstruct_grad_vel(ivert0, p.irefr, p.itfre, p.kspher, p.depmin, p.degrad, p.lendeg, p.yoffs,
                        v.vcell_ptr, v.vcell, v.vnextcell, v.vmarker, v.vert_y, v.coslat,
                        v.cells, dep2, ux2, uy2, duxdx, duxdy, duydx, duydy);
    }
    scal[kUWS_Duxdx] = duxdx;
    scal[kUWS_Duxdy] = duxdy;
    scal[kUWS_Duydx] = duydx;
    scal[kUWS_Duydy] = duydy;
  }
  lane.barrier();
}

// ---- Phase 1: Cell Prep (SwanDispParm + SwanPropvelX + spherical rdx/rdy + SwanSweepSel) ----------------
template <class Lane>
SWG_UNS_NOINLINE void phase_cell_prep(const UnstructDeviceViews* vp, int32_t ivert0,
                                      int32_t icell, int32_t swpnr, real* w, Lane lane) {
  using namespace math::detail;
  const UnstructDeviceViews& v = *vp;
  const UnstructParams& p = v.p;
  const UnstructWsLayout& o = v.ws;
  int32_t* cm = ws_i32(w, o.cell_meta);
  real* scal = w + o.scal;

  if (lane.leader()) {
    const UnstructCellGeom& cg = v.cells[icell];
    int32_t kloc = 0;
    for (int32_t k = 0; k < 3; ++k) {
      if (cg.v[k] == ivert0 + 1) {
        kloc = k;
        break;
      }
    }
    const int32_t v0 = ivert0;
    const int32_t v1 = cg.v[(kloc + 1) % 3] - 1;
    const int32_t v2 = cg.v[(kloc + 2) % 3] - 1;
    cm[kCM_Vs0] = v0;
    cm[kCM_Vs1] = v1;
    cm[kCM_Vs2] = v2;
    cm[kCM_Swpnr] = swpnr;

    real rdx0 = cg.rdx1[kloc];
    real rdx1 = cg.rdx2[kloc];
    real rdy0 = cg.rdy1[kloc];
    real rdy1 = cg.rdy2[kloc];
    real cl0 = real(1.0f), cl1 = real(1.0f), cl2 = real(1.0f);
    if (p.kspher > 0) {
      cl0 = v.coslat ? v.coslat[v0] : detail::cos_strict_r(mul_f(p.degrad, add_f(v.vert_y[v0], p.yoffs)));
      cl1 = v.coslat ? v.coslat[v1] : detail::cos_strict_r(mul_f(p.degrad, add_f(v.vert_y[v1], p.yoffs)));
      cl2 = v.coslat ? v.coslat[v2] : detail::cos_strict_r(mul_f(p.degrad, add_f(v.vert_y[v2], p.yoffs)));
      const real c1_ld = mul_f(cl0, p.lendeg);
      rdx0 = div_f(rdx0, c1_ld);
      rdx1 = div_f(rdx1, c1_ld);
      rdy0 = div_f(rdy0, p.lendeg);
      rdy1 = div_f(rdy1, p.lendeg);
    }
    scal[kUWS_Rdx0] = rdx0;
    scal[kUWS_Rdx1] = rdx1;
    scal[kUWS_Rdy0] = rdy0;
    scal[kUWS_Rdy1] = rdy1;
    scal[kUWS_Coslat0] = cl0;
    scal[kUWS_Coslat1] = cl1;
    scal[kUWS_Coslat2] = cl2;
  }
  lane.barrier();

  const int32_t* vs0 = cm + kCM_Vs0;
  const real* dep2 = v.compda + static_cast<int64_t>(p.jdp2) * p.nverts;
  real* kwave = w + o.kwave;
  real* cgo = w + o.cgo;
  unstruct_disp_parm(vs0, p.msc, p.depmin, p.grav, dep2, v.spcsig, kwave, cgo, lane);
  lane.barrier();

  const real* ux2 = (p.icur != 0 && p.jvx2 >= 0) ? (v.compda + static_cast<int64_t>(p.jvx2) * p.nverts) : nullptr;
  const real* uy2 = (p.icur != 0 && p.jvy2 >= 0) ? (v.compda + static_cast<int64_t>(p.jvy2) * p.nverts) : nullptr;
  unstruct_propvel_x(vs0, p.mdc, p.msc, p.icur, cgo, v.ecos, v.esin, ux2, uy2,
                     w + o.cax, w + o.cay, lane);
  lane.barrier();

  if (lane.leader()) {
    const UnstructSweepBounds sb = unstruct_sweep_sel(
        p.mdc, p.msc, p.icur, p.fulcir, w + o.cax, w + o.cay,
        scal[kUWS_Rdx0], scal[kUWS_Rdx1], scal[kUWS_Rdy0], scal[kUWS_Rdy1],
        ws_i32(w, o.idcmin), ws_i32(w, o.idcmax), w + o.anybin,
        ws_i32(w, o.iscmin), ws_i32(w, o.iscmax));
    cm[kCM_Iddlow] = sb.iddlow;
    cm[kCM_Iddtop] = sb.iddtop;
    cm[kCM_Idtot] = sb.idtot;
    cm[kCM_Isslow] = sb.isslow;
    cm[kCM_Isstop] = sb.isstop;
    cm[kCM_Istot] = sb.istot;
  }
  lane.barrier();
}

// ---- Phase 2: SwanPropvelS + optional SPREDT (iter == 1 cold start) -------------------------------------
template <bool kMutants, class Lane>
SWG_UNS_NOINLINE void phase_propvel_s_spredt(const UnstructDeviceViews* vp, int32_t ivert0,
                                             int32_t iter, real* w, Lane lane) {
  const UnstructDeviceViews& v = *vp;
  const UnstructParams& p = v.p;
  const UnstructWsLayout& o = v.ws;
  const int32_t* cm = ws_ci32(w, o.cell_meta);
  const real* scal = w + o.scal;
  const int32_t* vs0 = cm + kCM_Vs0;
  const real* dep2 = v.compda + static_cast<int64_t>(p.jdp2) * p.nverts;
  const real* dep1 = (p.dyndep != 0 && p.jdp1 >= 0) ? (v.compda + static_cast<int64_t>(p.jdp1) * p.nverts) : nullptr;
  const real* ux2 = (p.icur != 0 && p.jvx2 >= 0) ? (v.compda + static_cast<int64_t>(p.jvx2) * p.nverts) : nullptr;
  const real* uy2 = (p.icur != 0 && p.jvy2 >= 0) ? (v.compda + static_cast<int64_t>(p.jvy2) * p.nverts) : nullptr;

  uint32_t cad_cl = 0u, cas_cl = 0u;
  unstruct_propvel_s<kMutants>(
      vs0, p.mdc, p.msc, p.irefr, p.itfre, p.dyndep, p.icur, p.kspher,
      cm[kCM_Iddlow], cm[kCM_Iddtop], p.depmin, p.ddir, p.frintf, p.pi2,
      p.degrad, p.rearth, p.yoffs, p.rdtim, p.pnums, ux2, uy2, dep1, dep2,
      v.vert_y, v.tanlat, w + o.cax, w + o.cay, w + o.kwave, w + o.cgo,
      v.spcsig, v.ecos, v.esin, v.coscos, v.sincos, v.sinsin,
      scal[kUWS_Rdx0], scal[kUWS_Rdx1], scal[kUWS_Rdy0], scal[kUWS_Rdy1],
      scal[kUWS_Dhdx], scal[kUWS_Dhdy], w + o.dkdx, w + o.dkdy,
      scal[kUWS_Duxdx], scal[kUWS_Duxdy], scal[kUWS_Duydx], scal[kUWS_Duydy],
      p.mutant, w + o.cad, w + o.cas, cad_cl, cas_cl, lane);

  const uint32_t cad_tot = lane.reduce_add_u32(cad_cl);
  const uint32_t cas_tot = lane.reduce_add_u32(cas_cl);
  if (lane.leader() && v.counters) {
    lane.count_add_u64(v.counters, kUnsCntCadCflClamp, cad_tot);
    lane.count_add_u64(v.counters, kUnsCntCasCflClamp, cas_tot);
  }

  // SwanCompUnstruc.ftn90:1011-1020: first iteration stationary cold start predictor SPREDT
  if (iter == 1 && p.icond != 4 && p.nstatc == 0) {
    if (lane.leader() && p.jhs >= 0) {
      v.compda[static_cast<int64_t>(p.jhs) * p.nverts + ivert0] = real(0.0f);
    }
    lane.barrier();
    unstruct_spredt(vs0, p.mdc, p.nb, cm[kCM_Isstop], p.acupda,
                    ws_ci32(w, o.idcmin), ws_ci32(w, o.idcmax), w + o.anybin,
                    w + o.cax, w + o.cay,
                    scal[kUWS_Rdx0], scal[kUWS_Rdx1], scal[kUWS_Rdy0], scal[kUWS_Rdy1],
                    v.ac2, lane);
  }
}

// ---- Phase 3: SINTGRL (SWAN 41.51 swancom1.ftn:5785-6025) -----------------------------------------------
template <bool kMutants, class Lane>
SWG_UNS_NOINLINE void phase_sintgrl(const UnstructDeviceViews* vp, int32_t ivert0, real* w, Lane lane) {
  using namespace math::detail;
  const UnstructDeviceViews& v = *vp;
  const UnstructParams& p = v.p;
  const UnstructWsLayout& o = v.ws;
  const int32_t mdc = p.mdc, msc = p.msc, nb = p.nb;
  const int64_t nv = p.nverts;
  const int64_t o0 = static_cast<int64_t>(ivert0) * nb;
  real* ac2_v = v.ac2 + o0;
  real* fs = w + o.fs;
  real* fs2 = w + o.fs2;
  real* sbuf = w + o.sbuf;
  real* scal = w + o.scal;
  const real* kw1 = w + o.kwave;
  const real* sp1 = v.sigpow;
  const real* sp2 = v.sigpow + msc;
  const real* sp3 = v.sigpow + 2 * msc;
  const real* sp5 = v.sigpow + 4 * msc;
  const real dep = v.compda[static_cast<int64_t>(p.jdp2) * nv + ivert0];
  const real fxd = mul_f(p.frintf, p.ddir);

  // SUM(AC2(:,:,KCGRD(1)), DIM=1)
  lane.for_bins(msc, [=](int32_t is) {
    real s = real(0.0f);
    for (int32_t id = 0; id < mdc; ++id) s = add_f(s, ac2_v[id + is * mdc]);
    fs[is] = s;
  });
  lane.barrier();

  if (lane.leader()) {
    real etot = real(0.0f);
    for (int32_t is = 0; is < msc; ++is) {
      etot = add_f(etot, mul_f(mul_f(fs[is], sp2[is]), fxd));
    }
    const real etot_last = mul_f(mul_f(fs[msc - 1], sp2[msc - 1]), fxd);
    etot = add_f(etot, div_f(mul_f(etot_last, p.pwtail[5]), p.frintf));

    const real gdep = mul_f(p.psurf[1], dep);
    const real emax = mul_f(real(0.25f), mul_f(gdep, gdep));
    real resc = real(0.0f);
    real fac = real(0.0f);
    if (p.acupda != 0 && etot > emax && p.isurf >= 1) {
      fac = div_f(emax, etot);
      resc = real(1.0f);
      etot = emax;
      if (v.counters) lane.count_add_u64(v.counters, kUnsCntEmaxRescale, 1ull);
    }
    scal[kUWS_Etot] = etot;
    scal[kUWS_Resc] = resc;
    scal[kUWS_RescFac] = fac;
  }
  lane.barrier();

  const bool resc = (scal[kUWS_Resc] != real(0.0f));
  if (resc) {
    const real fac = scal[kUWS_RescFac];
    lane.for_bins(nb, [=](int32_t bi) {
      const real x = mul_f(fac, ac2_v[bi]);
      ac2_v[bi] = x > real(0.0f) ? x : real(0.0f);
    });
    lane.barrier();
    lane.for_bins(msc, [=](int32_t is) {
      real s = real(0.0f);
      for (int32_t id = 0; id < mdc; ++id) s = add_f(s, ac2_v[id + is * mdc]);
      fs2[is] = s;
    });
    lane.barrier();
  }

  const real etot_chk = scal[kUWS_Etot];
  const real* fsr = resc ? fs2 : fs;
  if (etot_chk > real(0.0f)) {
    lane.for_bins(msc, [=](int32_t is) {
      const real kd = detail::u_min(real(30.0f), mul_f(kw1[is], dep));
      const real sh = detail::sinh_strict_r(kd);
      const real sh2 = mul_f(sh, sh);
      const real ad = mul_f(mul_f(fsr[is], sp1[is]), fxd);
      const real ed = mul_f(mul_f(fs[is], sp2[is]), fxd);
      const real s3 = sp3[is];
      const real kw = kw1[is];
      sbuf[is] = ad;
      sbuf[msc + is] = mul_f(ad, sp2[is]);
      sbuf[2 * msc + is] = mul_f(ad, s3);
      sbuf[3 * msc + is] = mul_f(ad, sp5[is]);
      sbuf[4 * msc + is] = div_f(ed, sqrt_f(kw));
      sbuf[5 * msc + is] = mul_f(ed, kw);
      sbuf[6 * msc + is] = div_f(mul_f(ad, s3), sh2);
      sbuf[7 * msc + is] = div_f(ed, sh2);
    });
    lane.barrier();
  }

  if (lane.leader()) {
    const int32_t* cm = ws_ci32(w, o.cell_meta);
    const int32_t swpnr = cm[kCM_Swpnr];
    const real etot = etot_chk;
    real hs = real(0.0f), ubot = real(0.0f), tmbot = real(0.0f);
    real abrbot = real(0.001f);
    real km_wam = real(10.0f), km01 = real(10.0f), sigm01 = real(10.0f), sigm_10 = real(10.0f);
    real actot = real(0.0f), etot1 = real(0.0f), etot2 = real(0.0f), etot4 = real(0.0f);
    real edrktot = real(0.0f), ektot = real(0.0f), sigm_wam = real(0.0f);

    if (etot > real(0.0f)) {
      real ub2 = real(0.0f), ab2 = real(0.0f);
      for (int32_t is = 0; is < msc; ++is) {
        actot = add_f(actot, sbuf[is]);
        etot1 = add_f(etot1, sbuf[msc + is]);
        etot2 = add_f(etot2, sbuf[2 * msc + is]);
        etot4 = add_f(etot4, sbuf[3 * msc + is]);
        edrktot = add_f(edrktot, sbuf[4 * msc + is]);
        ektot = add_f(ektot, sbuf[5 * msc + is]);
        ub2 = add_f(ub2, sbuf[6 * msc + is]);
        ab2 = add_f(ab2, sbuf[7 * msc + is]);
      }
      const int32_t l = msc - 1;
      const real ad_l = mul_f(mul_f(fsr[l], sp1[l]), fxd);
      const real ed_l = mul_f(mul_f(fs[l], sp2[l]), fxd);
      actot = add_f(actot, div_f(mul_f(p.pwtail[4], ad_l), p.frintf));
      etot1 = add_f(etot1, div_f(mul_f(mul_f(p.pwtail[6], ed_l), sp1[l]), p.frintf));
      edrktot = add_f(edrktot, div_f(mul_f(p.pwtail[4], ed_l), mul_f(sqrt_f(kw1[l]), p.frintf)));
      ektot = add_f(ektot, div_f(mul_f(mul_f(p.pwtail[7], ed_l), kw1[l]), p.frintf));

      if (etot1 > real(0.0f)) sigm01 = div_f(etot1, etot);
      if (ektot > real(0.0f)) km01 = div_f(ektot, etot);
      if (actot > real(0.0f)) sigm_10 = div_f(etot, actot);
      if (edrktot > real(0.0f)) {
        const real q = div_f(etot, edrktot);
        km_wam = mul_f(q, q);
        sigm_wam = sqrt_f(mul_f(mul_f(p.grav, km_wam), math::strict::tanhf(mul_f(km_wam, dep))));
      }
      if (etot > real(1.0e-20f)) hs = mul_f(real(4.0f), sqrt_f(etot));
      if (ub2 > real(0.0f)) ubot = sqrt_f(ub2);
      if (ab2 > real(0.0f)) abrbot = sqrt_f(mul_f(real(2.0f), ab2));
      if (ub2 > real(0.0f) && ab2 > real(0.0f)) tmbot = mul_f(p.pi2, sqrt_f(div_f(ab2, ub2)));
    }

    // Ursell number and biphase: SWAN 41.51 swancom1.ftn:5904-5940
    // Because IXCGRD(1)=-9999, IYCGRD(1)=-9999 in SwanCompUnstruc, rule reduces strictly to swpnr == 1!
    real urs = real(0.0f), biph = real(0.0f);
    if (p.itriad > 0) {
      bool urs_rule = (swpnr == 1);
      if constexpr (kMutants) {
        if (p.mutant == kUnsMutBreakUrsellRule) urs_rule = true;
      }
      if (urs_rule) {
        urs = nl_ursell(p.grav, hs, sigm01, dep);
        biph = nl_biphas_t<false>(p.triad, urs);
        if (p.jursel >= 0) v.compda[static_cast<int64_t>(p.jursel) * nv + ivert0] = urs;
        if (p.jbiph >= 0) v.compda[static_cast<int64_t>(p.jbiph) * nv + ivert0] = biph;
      } else {
        if (p.jursel >= 0) urs = v.compda[static_cast<int64_t>(p.jursel) * nv + ivert0];
        if (p.jbiph >= 0) biph = v.compda[static_cast<int64_t>(p.jbiph) * nv + ivert0];
      }
    } else {
      if (p.jursel >= 0) v.compda[static_cast<int64_t>(p.jursel) * nv + ivert0] = real(0.0f);
      if (p.jbiph >= 0) v.compda[static_cast<int64_t>(p.jbiph) * nv + ivert0] = real(0.0f);
    }

    // BRKPAR + FRABRE (swancom1.ftn:5986-6013): runs even when ISURF == 0 with HM = 100.!
    const real kteta = real(1.0f);
    const real hm = (p.isurf >= 1) ? mul_f(p.psurf[1], dep) : real(100.0f);
    real qb = real(0.0f);
    if (p.jqb >= 0) v.compda[static_cast<int64_t>(p.jqb) * nv + ivert0] = real(0.0f);
    if (etot > real(0.0f)) {
      int32_t arm = 0;
      qb = phys::frabre(hm, etot, kteta, &arm);
      if (p.jqb >= 0) v.compda[static_cast<int64_t>(p.jqb) * nv + ivert0] = qb;
      if (v.counters) {
        lane.count_add_u64(v.counters, arm == 0 ? kUnsCntQbZero : (arm == 1 ? kUnsCntQbPartial : kUnsCntQbOne), 1ull);
      }
    }
    if (p.isurf == 1) {
      const phys::SurfScalars ss = phys::ssurf_scalars(etot, hm, qb, sigm01, kteta, p.psurf[0], p.pi);
      store_f64_pair(scal + kUWS_SurfTemp1Lo, ss.temp1);
      store_f64_pair(scal + kUWS_SurfTemp2Lo, ss.temp2);
    }

    // SBOT CFBOT (swancom2.ftn:333-386)
    real cfbot = real(0.0f);
    if (p.ibot == 1) {
      const real cj = (p.varfr != 0 && p.jfrc2 >= 0) ? v.compda[static_cast<int64_t>(p.jfrc2) * nv + ivert0] : p.pbot[2];
      cfbot = div_f(cj, mul_f(p.grav, p.grav));
    } else if (p.ibot == 2 || p.ibot == 3) {
      const real frc_const = (p.ibot == 2) ? p.pbot[1] : p.pbot[4];
      const real frc = (p.varfr != 0 && p.jfrc2 >= 0) ? v.compda[static_cast<int64_t>(p.jfrc2) * nv + ivert0] : frc_const;
      const phys::M1SbotCf sc = phys::m1_sbot_unpack(
          phys::m1_sbot_cfbot_packed(p.ibot, frc, p.pbot[3], ubot, abrbot, p.grav));
      cfbot = sc.cfbot;
    }

    // COMPDA writes (swancom1.ftn:5796-5896 & SwanCompUnstruc.ftn90:1034)
    if (p.jubot >= 0) v.compda[static_cast<int64_t>(p.jubot) * nv + ivert0] = ubot;
    if (p.jpbot >= 0) v.compda[static_cast<int64_t>(p.jpbot) * nv + ivert0] = tmbot;
    if (p.jhs >= 0) v.compda[static_cast<int64_t>(p.jhs) * nv + ivert0] = hs;

    scal[kUWS_Hs] = hs;
    scal[kUWS_Hm] = hm;
    scal[kUWS_Qb] = qb;
    scal[kUWS_Ubot] = ubot;
    scal[kUWS_Abrbot] = abrbot;
    scal[kUWS_Tmbot] = tmbot;
    scal[kUWS_Actot] = actot;
    scal[kUWS_Etot1] = etot1;
    scal[kUWS_Etot2] = etot2;
    scal[kUWS_Etot4] = etot4;
    scal[kUWS_Edrktot] = edrktot;
    scal[kUWS_Ektot] = ektot;
    scal[kUWS_KmWam] = km_wam;
    scal[kUWS_Km01] = km01;
    scal[kUWS_SigmWam] = sigm_wam;
    scal[kUWS_Sigm10] = sigm_10;
    scal[kUWS_Sigm01] = sigm01;
    scal[kUWS_Ursell] = urs;
    scal[kUWS_Biphas] = biph;
    scal[kUWS_Cfbot] = cfbot;
  }
  lane.barrier();
}

// ---- Phase 4: SwanTranspAc (zero amat/rhs -> SwanTranspX -> STRSD) --------------------------------------
template <bool kMutants, class Lane>
SWG_UNS_NOINLINE void phase_transp_ac(const UnstructDeviceViews* vp, int32_t ivert0, real* w, Lane lane) {
  const UnstructDeviceViews& v = *vp;
  const UnstructParams& p = v.p;
  const UnstructWsLayout& o = v.ws;
  const int32_t nb = p.nb;
  const int32_t* cm = ws_ci32(w, o.cell_meta);
  const real* scal = w + o.scal;
  const int32_t* vs0 = cm + kCM_Vs0;

  // SwanTranspAc.ftn90:117-118: zero matrix and rhs first
  real* amat_d = w + o.amat_d;
  real* amat_l = w + o.amat_l;
  real* amat_u = w + o.amat_u;
  real* rhs = w + o.rhs;
  lane.for_bins(nb, [=](int32_t i) {
    amat_d[i] = real(0.0f);
    amat_l[i] = real(0.0f);
    amat_u[i] = real(0.0f);
    rhs[i] = real(0.0f);
  });
  lane.barrier();

  unstruct_transp_x<kMutants>(
      vs0, p.mdc, nb, cm[kCM_Isslow], cm[kCM_Isstop], p.kspher, p.nstatc, p.itermx, p.rdtim,
      scal[kUWS_Coslat0], scal[kUWS_Coslat1], scal[kUWS_Coslat2],
      scal[kUWS_Rdx0], scal[kUWS_Rdx1], scal[kUWS_Rdy0], scal[kUWS_Rdy1],
      ws_ci32(w, o.idcmin), ws_ci32(w, o.idcmax), w + o.cax, w + o.cay,
      v.ac2, v.ac1, p.mutant, amat_d, rhs, lane);

  if (p.irefr != 0) {
    unstruct_strsd(ivert0, p.mdc, nb, cm[kCM_Isstop], p.fulcir, p.ddir, p.pnums[5],
                   ws_ci32(w, o.idcmin), ws_ci32(w, o.idcmax), w + o.anybin,
                   w + o.cad, v.ac2, amat_l, amat_d, amat_u, rhs, lane);
  }
}

// ---- Phase 5: Linear Sources (SBOT -> SSURF -> SWIND -> SWCAP; OPTG=5 ADDS onto transport!) -------------
template <class Lane>
SWG_UNS_NOINLINE void phase_source_lin(const UnstructDeviceViews* vp, int32_t ivert0,
                                       int32_t iter, int32_t eff_iwind, int32_t eff_iwcap,
                                       real* w, Lane lane) {
  using namespace math::detail;
  const UnstructDeviceViews& v = *vp;
  const UnstructParams& p = v.p;
  if (p.offsrc != 0) return;

  const UnstructWsLayout& o = v.ws;
  const int32_t mdc = p.mdc, nb = p.nb;
  const int64_t nv = p.nverts;
  const int32_t* cm = ws_ci32(w, o.cell_meta);
  const int32_t isstop = cm[kCM_Isstop];
  const int32_t* idcmin = ws_ci32(w, o.idcmin);
  const int32_t* idcmax = ws_ci32(w, o.idcmax);
  real* scal = w + o.scal;
  real* amat_d = w + o.amat_d;
  real* rhs = w + o.rhs;
  const real* kw1 = w + o.kwave;
  const real* cg1 = w + o.cgo;
  const real* ac2_v = v.ac2 + static_cast<int64_t>(ivert0) * nb;
  const real dep = v.compda[static_cast<int64_t>(p.jdp2) * nv + ivert0];
  // SWAN 41.51 swancom1.ftn:7316-7320: AICELOC = 0 when IICE == 0 and !VARAICE
  // (JAICE2 defaults to dummy column 1 in COMPDA when sea-ice is off; never read it!).
  const real aiceloc = real(0.0f);

  // 1. WINDP1 lookup & COMPDA(ivert, JUSTAR) = ufric (SwanCompUnstruc.ftn90:1101-1117)
  const int32_t wvar = (eff_iwind <= 2) ? 0 : 1;
  real ufric = real(1.0e-15f);
  if (eff_iwind > 0 && v.wind_pts) {
    ufric = v.wind_pts[ivert0].ufric[wvar];
    if (eff_iwind != 4 && lane.leader() && p.justar >= 0) {
      v.compda[static_cast<int64_t>(p.justar) * nv + ivert0] = ufric;
    }
  }
  if (lane.leader()) scal[kUWS_Ufric] = ufric;
  lane.barrier();

  // 2. SBOT (SWAN 41.51 swancom2.ftn:332-542)
  if (p.ibot >= 1 && p.ibot <= 3 && dep > real(0.0f)) {
    const real cfbot = scal[kUWS_Cfbot];
    const real* spcsig = v.spcsig;
    lane.for_bins(isstop, [=](int32_t is) {
      const real kd = mul_f(kw1[is], dep);
      if (kd < real(10.0f)) {
        const real q = div_f(spcsig[is], detail::sinh_strict_r(kd));
        const real facb = mul_f(cfbot, mul_f(q, q));
        for (int32_t iddum = idcmin[is]; iddum <= idcmax[is]; ++iddum) {
          const int32_t id0 = detail::u_wrap_id0(iddum, mdc);
          const int32_t bi = id0 + is * mdc;
          amat_d[bi] = add_f(amat_d[bi], facb);
        }
      }
    });
    lane.barrier();
  }

  // 3. SSURF (SWAN 41.51 swancom2.ftn:2092-2195, ISURF = 1)
  if (p.isurf == 1) {
    phys::SurfScalars ss{};
    ss.temp1 = load_f64_pair(scal + kUWS_SurfTemp1Lo);
    ss.temp2 = load_f64_pair(scal + kUWS_SurfTemp2Lo);
    lane.for_bins(isstop, [=](int32_t is) {
      for (int32_t iddum = idcmin[is]; iddum <= idcmax[is]; ++iddum) {
        const int32_t id0 = detail::u_wrap_id0(iddum, mdc);
        const int32_t bi = id0 + is * mdc;
        real d0 = real(0.0f), d1 = real(0.0f);
        phys::ssurf_bin(ss, ac2_v[bi], rhs[bi], amat_d[bi], d0, d1);
      }
    });
    lane.barrier();
  }

  // 4. SWIND (SWAN 41.51 swancom1.ftn:7417-7501)
  if (eff_iwind > 0 && v.wind_pts) {
    const UnstructWindPt wp = v.wind_pts[ivert0];
    if (eff_iwind == 1 || eff_iwind == 2) {
      run_wndpar_with_limits(p, eff_iwind, iter, ivert0, isstop, idcmin, idcmax, wp,
                             ac2_v, v.spcsig, v.ecos, v.esin, kw1, cg1, dep, aiceloc,
                             w + o.alimw, w + o.groww, rhs, amat_d, lane);
    } else if (eff_iwind == 3 || eff_iwind == 5) {
      // SWIND0 (optional AGROW) + SWIND3 / SWIND5 (leader runs clean single-source swind_ext.h loop or parallel over is)
      if (lane.leader()) {
        phys::WindExtConst wc;
        wc.iwind = eff_iwind;
        wc.iwcap = eff_iwcap;
        wc.igen = p.igen;
        wc.pi = p.pi;
        wc.pi2 = p.pi2;
        wc.grav = p.grav;
        wc.ddir = p.ddir;
        wc.xis = p.xis;
        wc.frinth = p.frinth;
        wc.frintf = p.frintf;
        wc.pwtail6 = p.pwtail[5];
        wc.icewind = p.icewind;
        wc.pwind9 = p.pwind[8];
        wc.pwind31 = p.pwind[30];
        if (wc.pwind31 > real(1.0e-20f)) {
          phys::swind0_point<math::Strict, false>(wc, mdc, isstop, idcmin, idcmax,
                                                  wp.idwmin[1], wp.idwmax[1], v.spcsig,
                                                  v.ecos, v.esin, wp.ctw[1], wp.stw[1],
                                                  ufric, aiceloc, rhs, nullptr);
        }
        if (eff_iwind == 3) {
          phys::swind3_point<false>(wc, mdc, isstop, idcmin, idcmax,
                                    wp.idwmin[1], wp.idwmax[1], ac2_v, v.spcsig,
                                    v.ecos, v.esin, kw1, wp.ctw[1], wp.stw[1],
                                    ufric, aiceloc, rhs, nullptr);
        } else {
          phys::swind5_ext_point<false>(wc, mdc, isstop, idcmin, idcmax,
                                        wp.idwmin[1], wp.idwmax[1], ac2_v, v.spcsig,
                                        v.ecos, v.esin, kw1, wp.ctw[1], wp.stw[1],
                                        ufric, aiceloc, rhs, nullptr);
        }
      }
      lane.barrier();
    }
  }

  // 5. SWCAP (SWAN 41.51 swancom2.ftn:2468-2686, IWCAP = 1, 2, 7)
  if (eff_iwcap == 1 || eff_iwcap == 2 || eff_iwcap == 7) {
    phys::WcapExtMoments wm;
    wm.etot = scal[kUWS_Etot];
    wm.etot2 = scal[kUWS_Etot2];
    wm.etot4 = scal[kUWS_Etot4];
    wm.actot = scal[kUWS_Actot];
    wm.edrktot = scal[kUWS_Edrktot];
    wm.km_wam = scal[kUWS_KmWam];
    wm.sigm_10 = scal[kUWS_Sigm10];
    if (phys::wcap_ext_active(wm)) {
      phys::WcapExtConst wc;
      wc.iwcap = eff_iwcap;
      wc.icur = p.icur;
      wc.iwccur = p.iwccur;
      wc.pi2 = p.pi2;
      wc.grav = p.grav;
      wc.ddir = p.ddir;
      wc.pwcap1 = p.pwcap[0];
      wc.pwcap2 = p.pwcap[1];
      wc.pwcap3 = p.pwcap[2];
      wc.pwcap4 = p.pwcap[3];
      wc.pwcap9 = p.pwcap[8];
      wc.pwcap10 = p.pwcap[9];
      wc.pwcap11 = p.pwcap[10];
      wc.pwcap12 = p.pwcap[11];
      wc.pwcap14 = p.pwcap[13];
      const real uf = scal[kUWS_Ufric];
      const real* spcsig = v.spcsig;
      auto ac2_at = [=](int32_t id0, int32_t is0) -> real { return ac2_v[id0 + is0 * mdc]; };
      lane.for_bins(isstop, [=](int32_t is) {
        real wcap_is;
        if (eff_iwcap == 1 || eff_iwcap == 2) {
          wcap_is = phys::wcap_ext_komen_janssen_is<math::Strict, false>(wc, wm, kw1[is]);
        } else {
          wcap_is = phys::wcap_ext_westhuysen_is<math::Strict, false>(
              wc, wm, ac2_at, is, mdc, spcsig[is], kw1[is], cg1[is], uf, nullptr);
        }
        for (int32_t iddum = idcmin[is]; iddum <= idcmax[is]; ++iddum) {
          const int32_t id0 = detail::u_wrap_id0(iddum, mdc);
          const int32_t bi = id0 + is * mdc;
          amat_d[bi] = add_f(amat_d[bi], wcap_is);
        }
      });
      lane.barrier();
    }
  }
}

// ---- Phase 6: Nonlinear Sources (TRIAD LTA/DCTA -> Ursell gate -> SWSNL2 DIA) ---------------------------
template <class Lane>
SWG_UNS_NOINLINE void phase_source_nl(const UnstructDeviceViews* vp, int32_t ivert0,
                                      int32_t iter, int32_t eff_iquad, real* w, Lane lane) {
  const UnstructDeviceViews& v = *vp;
  const UnstructParams& p = v.p;
  if (p.offsrc != 0) return;

  const UnstructWsLayout& o = v.ws;
  const int32_t mdc = p.mdc, msc = p.msc, nb = p.nb;
  const int64_t nv = p.nverts;
  const int32_t* cm = ws_ci32(w, o.cell_meta);
  const int32_t iddlow = cm[kCM_Iddlow];
  const int32_t iddtop = cm[kCM_Iddtop];
  const int32_t isstop = cm[kCM_Isstop];
  const int32_t* idcmin = ws_ci32(w, o.idcmin);
  const int32_t* idcmax = ws_ci32(w, o.idcmax);
  const real* scal = w + o.scal;
  const real* ac2_v = v.ac2 + static_cast<int64_t>(ivert0) * nb;
  const real dep = v.compda[static_cast<int64_t>(p.jdp2) * nv + ivert0];
  const real urs = scal[kUWS_Ursell];
  const real biph = scal[kUWS_Biphas];
  const real smebrk = scal[kUWS_Sigm01];

  // 1. Triads (SWAN 41.51 swancom1.ftn:7548-7588)
  if (p.itriad > 0 && (p.icur == 0 || iter > 1)) {
    const real* q2 = v.qtl2 + static_cast<int64_t>(ivert0) * p.qtl2_len;
    uint32_t tev = 0u;
    if (p.itriad == 1) {
      tev = lta_point<Lane, false>(lane, p.triad, mdc, msc, ac2_v, v.spcsig, w + o.cgo, q2,
                                   smebrk, urs, biph, iddlow, iddtop, isstop, idcmin, idcmax,
                                   w + o.nl_scratch, w + o.rhs, w + o.amat_d);
    } else if (p.itriad == 5) {
      tev = dcta_point<Lane, false>(lane, p.triad, mdc, msc, ac2_v, v.spcsig, w + o.cgo, v.qtl1, q2,
                                    smebrk, urs, biph, dep, iddlow, iddtop, isstop, idcmin, idcmax,
                                    w + o.nl_scratch, w + o.rhs, w + o.amat_d);
    }
    if (lane.leader() && v.counters) {
      lane.count_add_u64(v.counters, (tev & kNlEvTriadUrsOn) ? kUnsCntTriadActive : kUnsCntTriadSkipped, 1ull);
    }
  }

  // 2. Quadruplets SWSNL2 (SWAN 41.51 swancom1.ftn:7594-7630)
  if (eff_iquad == 2) {
    if (snl2_ursell_active(urs, p.triad.ptriad[2])) {
      const uint32_t qev = snl2_point<Lane, false>(
          lane, p.snl2, mdc, msc, ac2_v, v.spcsig, v.af11, dep, scal[kUWS_KmWam],
          iddlow, iddtop, isstop, idcmin, idcmax, w + o.nl_scratch, w + o.rhs, w + o.amat_d);
      if (lane.leader() && v.counters) {
        if (qev & kNlEvUncovered) lane.count_add_u64(v.counters, kUnsCntUncovered, 1ull);
        lane.count_add_u64(v.counters, kUnsCntSnl2Active, 1ull);
      }
    } else if (lane.leader() && v.counters) {
      lane.count_add_u64(v.counters, kUnsCntSnl2Skipped, 1ull);
    }
  }
}

// ---- Phase 7: Solve & Post (SOLPRE -> SOLMAT -> RESCALE -> PHILIM -> WINDP3) ----------------------------
template <bool kMutants, class Lane>
SWG_UNS_NOINLINE void phase_solve_post(const UnstructDeviceViews* vp, int32_t ivert0,
                                       int32_t eff_iwind, real eff_pn20, real eff_pn30,
                                       real* w, Lane lane) {
  const UnstructDeviceViews& v = *vp;
  const UnstructParams& p = v.p;
  if (p.acupda == 0) return;

  const UnstructWsLayout& o = v.ws;
  const int32_t* cm = ws_ci32(w, o.cell_meta);
  const int32_t isstop = cm[kCM_Isstop];
  const int32_t* idcmin = ws_ci32(w, o.idcmin);
  const int32_t* idcmax = ws_ci32(w, o.idcmax);
  const real* scal = w + o.scal;

  // SOLPRE (swancom1.ftn:6182-6225)
  unstruct_solpre(ivert0, p.mdc, p.msc, isstop, p.nstatc, p.icur, p.fulcir, eff_pn30,
                  idcmin, idcmax, w + o.anybin, v.spcsig, v.ac2,
                  w + o.ac2old, w + o.amat_l, w + o.amat_d, w + o.amat_u, w + o.rhs, lane);

  // SOLMAT (SwanCompUnstruc.ftn90:1211-1245)
  uint32_t piv = 0u;
  if (p.irefr == 0 && p.itfre == 0) {
    unstruct_solmat_diag(ivert0, p.mdc, p.msc, idcmin, idcmax, w + o.amat_d, w + o.rhs, v.ac2, piv, lane);
  } else {
    unstruct_solmat_thomas(ivert0, p.mdc, p.msc, idcmin, idcmax,
                           w + o.amat_l, w + o.amat_d, w + o.amat_u, w + o.rhs, v.ac2, piv, lane);
  }

  // RESCALE (swancom1.ftn:8289-8326)
  uint32_t neg = 0u, rows = 0u;
  if (p.brescl != 0) {
    unstruct_rescale(ivert0, p.mdc, p.msc, isstop, idcmin, idcmax, v.ac2, neg, rows, lane);
  }

  // PHILIM (swancom1.ftn:7978-8002)
  uint32_t lim_u = 0u, lim_d = 0u;
  if (eff_pn20 < real(100.0f)) {
    unstruct_philim<kMutants>(ivert0, p.mdc, p.msc, eff_pn20, p.pnums[27], scal[kUWS_Qb],
                              p.mutant, w + o.anybin, v.spcsig, w + o.kwave, w + o.cgo,
                              w + o.ac2old, v.ac2, lim_u, lim_d, lane);
  }

  // WINDP3 (swancom3.ftn:1521-1536)
  uint32_t w3 = 0u;
  if (eff_iwind == 1 || eff_iwind == 2) {
    unstruct_windp3(ivert0, p.mdc, p.msc, isstop, idcmin, idcmax,
                    w + o.alimw, w + o.groww, v.ac2, w3, lane);
  }

  // Flush counters once per cell
  const uint32_t c_in[6] = {piv, neg, rows, lim_u, lim_d, w3};
  uint32_t c_out[6] = {};
  lane.reduce_add_u32_array(c_in, c_out);
  if (lane.leader() && v.counters) {
    lane.count_add_u64(v.counters, kUnsCntPivotGuard, c_out[0]);
    lane.count_add_u64(v.counters, kUnsCntNegBins, c_out[1]);
    lane.count_add_u64(v.counters, kUnsCntRescaledRows, c_out[2]);
    lane.count_add_u64(v.counters, kUnsCntPhilimUp, c_out[3]);
    lane.count_add_u64(v.counters, kUnsCntPhilimDown, c_out[4]);
    lane.count_add_u64(v.counters, kUnsCntWindp3Clamp, c_out[5]);
  }
}

}  // namespace pt_detail

// =========================================================================================================
// Complete Single-Source Unstructured Vertex Step (SwanCompUnstruc.ftn90:858-1341)
// =========================================================================================================
template <bool kMutants, class Lane>
SWG_FN void unstruct_solve_vertex(const UnstructDeviceViews* vp, int32_t ivert0,
                                  const UnstructSweepArgs& sa, real* w, Lane lane) {
  const UnstructDeviceViews& v = *vp;
  const UnstructParams& p = v.p;
  if (v.active[ivert0] == 0u) return;

  if (lane.leader() && v.counters) lane.count_add_u64(v.counters, kUnsCntTasks, 1ull);

  pt_detail::phase_grad<kMutants>(vp, ivert0, w, lane);

  const int32_t ptr_lo = v.vcell_ptr[ivert0];
  const int32_t ptr_hi = v.vcell_ptr[ivert0 + 1];
  for (int32_t jc = ptr_lo; jc < ptr_hi; ++jc) {
    const int32_t icell = v.vcell[jc];
    const UnstructCellGeom& cg = v.cells[icell];
    int32_t kloc = 0;
    for (int32_t k = 0; k < 3; ++k) {
      if (cg.v[k] == ivert0 + 1) {
        kloc = k;
        break;
      }
    }

    // SwanCompUnstruc.ftn90:954-982: cycle celloop if cell does not intersect current sweep
    if (!unstruct_in_sweep(cg.th1[kloc], cg.th2[kloc], p.asort, p.pi, p.pi2,
                           sa.swpdir, sa.n_sweeps, sa.sdir)) {
      if (lane.leader() && v.counters) lane.count_add_u64(v.counters, kUnsCntCellsCycled, 1ull);
      continue;
    }

    // SwanCompUnstruc.ftn90:910-911: swpnr = 1 iff ALL cells of vertex still have updated == 0
    int32_t swpnr = 1;
    for (int32_t m = ptr_lo; m < ptr_hi; ++m) {
      if (v.updated[m] != 0) {
        swpnr = 0;
        break;
      }
    }

    if (lane.leader() && v.counters) lane.count_add_u64(v.counters, kUnsCntCellsProcessed, 1ull);

    pt_detail::phase_cell_prep(vp, ivert0, icell, swpnr, w, lane);

    const int32_t idtot = pt_detail::ws_ci32(w, v.ws.cell_meta)[pt_detail::kCM_Idtot];
    if (idtot > 0) {
      pt_detail::phase_propvel_s_spredt<kMutants>(vp, ivert0, sa.iter, w, lane);
      pt_detail::phase_sintgrl<kMutants>(vp, ivert0, w, lane);
      pt_detail::phase_transp_ac<kMutants>(vp, ivert0, w, lane);
      pt_detail::phase_source_lin(vp, ivert0, sa.iter, sa.eff_iwind, sa.eff_iwcap, w, lane);
      pt_detail::phase_source_nl(vp, ivert0, sa.iter, sa.eff_iquad, w, lane);
      pt_detail::phase_solve_post<kMutants>(vp, ivert0, sa.eff_iwind, sa.eff_pn20, sa.eff_pn30, w, lane);
    } else if (lane.leader() && v.counters) {
      lane.count_add_u64(v.counters, kUnsCntIdtotZero, 1ull);
    }

    // SwanCompUnstruc.ftn90:1330: tag updated vertex in present cell (unconditionally if not cycled)
    lane.barrier();
    if (lane.leader()) v.updated[jc] = icell + 1;
    lane.barrier();
  }
}

}  // namespace unstruct
}  // namespace swg
