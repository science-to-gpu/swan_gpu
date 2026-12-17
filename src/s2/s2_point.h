// Stage-2 Full-SWAN Structured Executor — single-source CPU/CUDA modular point solver
// (lane stage2-s2-structured, M-S2W1, L0298/L0317).
//
// Composes ALL merged Stage-2 single-source headers in exact SWAN 41.51 SWOMPU order
// (swancom1.ftn:3038-3820):
//   Phase 0 (s2_phase_prep)           : stencil, dry/upwind exits, SWAPAR, SPROXY, SWGEOM, SWPSEL,
//                                       SPROSD (+ PNUMS 29/33/35), DSPHER
//   Phase 1 (s2_phase_windp1_obs_pred): WINDP1 (IDRAG=1..6), LPREDT -> SWTRCF -> SPREDT
//   Phase 2 (s2_phase_sintgrl_obs)    : SINTGRL (+ EMAX rescale, URMSTOP, URSELL, IBIPH=0..3,
//                                       BRKPAR/FRABRE ISURF=1..4,6,7 + IDISRF), SWTRCF (post-HS)
//   Phase 3 (s2_phase_src_diss)       : SBOT (1..5), SMUD (1), SVEG (1,2), STURBV (1), SICE (3..6),
//                                       SSURF (1..4,6,7 + IFRSRF)
//   Phase 4 (s2_phase_src_wind_wcap)  : SWIND0 / SWIND0_NRL, WNDPAR / SWIND3 / SWIND4 / SWIND5 /
//                                       SWIND_DBYB+FILSIN, SWCAP (1..5,7,8) + SSWELL (ST6)
//   Phase 5 (s2_phase_src_nl_brag_obs): TRIAD (1,2,3,5,11), QUAD (1,2,3 + XNL hook),
//                                       BRAGG (1..4), REFLSO
//   Phase 6 (s2_phase_qcm)            : QCSOURCE (IQCM=1,2 / IGEN=4)
//   Phase 7 (s2_phase_action_solpre)  : STRSXY / SORDUP / SANDL + NSTATC RDTIM, STRSSI / STRSSB,
//                                       STRSD, SOLPRE (ALFA, !ANYBIN identity, AC2OLD)
//   Phase 8 (s2_phase_solve_post)     : DIAG / SOLMAT / SOLMT1 / SWSIP, RESCALE (BRESCL),
//                                       ADDDIS (LADDS), PHILIM / HJLIM, WINDP3
//
// CUDA zero-spill / zero-stack discipline:
//   - Every phase is SWG_S2_NOINLINE, passing S2SweepArgs and empty Lane BY VALUE.
//   - Zero local arrays on stack; all scratch lives in pre-allocated worker-slot global arenas.
//   - Never add __restrict__ to workspace pointers across lane.barrier().
#pragma once
#include <cstdint>

#include "core/fn.h"
#include "core/lane.h"
#include "math/bits.h"
#include "math/strict.h"
#include "phys/curvilinear.h"
#include "phys/currents.h"
#include "phys/diffraction.h"
#include "phys/drag_ext.h"
#include "phys/m1pos_sbot.h"
#include "phys/mud_ice.h"
#include "phys/nl_ext.h"
#include "phys/obstacles.h"
#include "phys/qcm/qcm.h"
#include "phys/sbot_ext.h"
#include "phys/snl2.h"
#include "phys/ssurf_ext.h"
#include "phys/st6.h"
#include "phys/swcap_ext.h"
#include "phys/swind_ext.h"
#include "phys/triad.h"
#include "phys/vegetation.h"
#include "phys/wcap_ext2.h"
#include "phys/xnl/xnl_eval.h"
#include "phys/xnl/xnl_mdia_exp.h"
#include "phys/xnl/xnl_types.h"
#include "s2/s2_geom.h"
#include "s2/s2_model.h"

#define SWG_S2_NOINLINE SWG_FN

namespace swg {
namespace s2 {

SWG_FN void s2_count_add(uint64_t* counters, int32_t id, uint64_t delta) {
  if (!counters || delta == 0ull) return;
#if defined(__CUDA_ARCH__)
  atomicAdd(reinterpret_cast<unsigned long long*>(&counters[id]),
            static_cast<unsigned long long>(delta));
#else
  counters[id] += delta;
#endif
}

SWG_FN void s2_i32_add(int32_t* ptr, int32_t delta) {
  if (!ptr || delta == 0) return;
#if defined(__CUDA_ARCH__)
  atomicAdd(ptr, delta);
#else
  *ptr += delta;
#endif
}

SWG_FN real* s2_col(real* compda, int32_t mcgrd, int32_t col0) {
  return (compda && col0 >= 0) ? (compda + static_cast<int64_t>(col0) * mcgrd) : nullptr;
}

SWG_FN const real* s2_col_c(const real* compda, int32_t mcgrd, int32_t col0) {
  return (compda && col0 >= 0) ? (compda + static_cast<int64_t>(col0) * mcgrd) : nullptr;
}

// Helper: ADDDIS plane pointer inside w + ws.adddis_base (33 contiguous nb planes):
//   0..7   DISSC0(1..8)    8..15  DISSC1(1..8)
//   16     GENC0(1)        17     GENC1(1)
//   18..21 REDC0(1..4)     22..25 REDC1(1..4)
//   26..28 TRAC0(1..3)     29..31 TRAC1(1..3)
//   32     LEAKC1
SWG_FN real* s2_ad_plane(real* w, const S2WsLayout& ws, int32_t nb, int32_t plane_id) {
  return (ws.adddis_base >= 0) ? (w + ws.adddis_base + static_cast<int64_t>(plane_id) * nb) : nullptr;
}

// Helper: evaluate SWTRCF obstacle transmission/reflection on current stencil (leader-only).
// SWAN 41.51 swancom1.ftn:3499-3540 SWOMPU + swanser.ftn:3030-3350 SWTRCF.
template <bool kMutants>
SWG_FN void s2_run_swtrcf_leader(const S2DeviceViews& v, S2SweepArgs sa, real* wr,
                                        int32_t* wi, const uint8_t* anybin) {
  const S2Params& p = v.p;
  const S2WsLayout& ws = v.ws;
  if (p.numobs <= 0 || !v.obsts || !v.cross) return;

  const int32_t mdc = p.mdc;
  const int32_t msc = p.msc;
  const int32_t nb = p.nb;
  real* const obredf = wr + ws.obredf;
  real* const reflso = wr + ws.reflso;
  real* const prdif = wr + ws.prdif;
  real* const scal = wr + ws.scal;
  int32_t* const meta = wi + ws.i_meta;
  const int32_t* const kc = meta + kS2I_Kcgrd0;
  const int32_t* const ixc = meta + kS2I_Ixc0;
  const int32_t* const iyc = meta + kS2I_Iyc0;

  for (int32_t i = 0; i < nb; ++i) {
    obredf[i] = real(1.0f);
    obredf[nb + i] = real(1.0f);
    reflso[i] = real(0.0f);
  }
  int32_t link1 = 0, link2 = 0;
  phys::obstacle_sweep_links(sa.swpdir, kc[0], kc[1], kc[2], v.cross, link1, link2);
  meta[kS2I_Link1] = link1;
  meta[kS2I_Link2] = link2;
  if (link1 == 0 && link2 == 0) return;

  s2_count_add(v.counters, kS2CntObstCross, 1ull);
  const real* const dep2 = s2_col_c(v.compda, p.mcgrd, p.jdp2);
  const real* const hs_arr = s2_col_c(v.compda, p.mcgrd, p.jhs);
  const real* const wlv2 = s2_col_c(v.compda, p.mcgrd, p.jwlv2);
  const real wlev2_k1 = (p.varwlv != 0 && wlv2) ? wlv2[kc[0] - 1] : real(0.0f);
  const real x1 = s2_grid_xy(v.xcgrid, p.mxc, ixc[0], iyc[0]);
  const real y1 = s2_grid_xy(v.ycgrid, p.mxc, ixc[0], iyc[0]);
  const real* const ac2_k1 =
      (p.lsrfb != 0 && p.srfb_ntf > 0 && v.ebig != nullptr)
          ? (v.ebig + static_cast<int64_t>(kc[0] - 1) * nb)
          : (v.ac2 + static_cast<int64_t>(kc[0] - 1) * nb);
  const real* const cax1 = wr + ws.cax1;
  const real* const cay1 = wr + ws.cay1;

  for (int32_t il = 0; il < 2; ++il) {
    const int32_t obs_1b = (il == 0) ? link1 : link2;
    if (obs_1b <= 0 || obs_1b > p.numobs) continue;
    const phys::ObstacleDesc& ob = v.obsts[obs_1b - 1];
    const int32_t k_up = (il == 0) ? kc[1] : kc[2];
    const real* const ac2_up = v.ac2 + static_cast<int64_t>(k_up - 1) * nb;
    real fbr = real(1.0f);
    real* const ob_link = obredf + static_cast<int64_t>(il) * nb;
    phys::obstacle_compute_obredf(ob, mdc, msc, v.spcsig, ac2_up, hs_arr[k_up - 1], wlev2_k1,
                                  p.wlev, dep2[k_up - 1], dep2[kc[0] - 1], p.ddir, p.pi, ob_link, fbr);
    if constexpr (kMutants) {
      if (p.mutant == kS2MutDifObsQcm) {
        for (int32_t bi = 0; bi < nb; ++bi) ob_link[bi] = real(1.0f);
      }
    }
    if (ob.rftyp1 != 0) {
      const real x2 = s2_grid_xy(v.xcgrid, p.mxc, ixc[il + 1], iyc[il + 1]);
      const real y2 = s2_grid_xy(v.ycgrid, p.mxc, ixc[il + 1], iyc[il + 1]);
      real x3 = real(0.0f), y3 = real(0.0f), x4 = real(0.0f), y4 = real(0.0f);
      if (phys::obstacle_find_crossing_segment(ob, x1, y1, x2, y2, false, x3, y3, x4, y4)) {
        const real rdx_l = (il == 0) ? scal[kS2S_Rdx0] : scal[kS2S_Rdx1];
        const real rdy_l = (il == 0) ? scal[kS2S_Rdy0] : scal[kS2S_Rdy1];
        // REFLTST (swanser.ftn:3719-3725) and the zero-length segment guard (swanser.ftn:3668-3672) both write
        // MSGERR/PRINT inside the sweep in SWAN: counted (kS2CntObstMsgErr) so the hosted solve fails closed
        bool refl_ok = true;
        int32_t zero_len = 0;
        phys::obstacle_reflect_link(ob, fbr, mdc, msc, p.fulcir != 0, p.ddir, p.pi, x1, y1, x3, y3,
                                    x4, y4, rdx_l, rdy_l, v.spcsig, v.spcdir, anybin, ac2_k1, cax1,
                                    cay1, ob_link, prdif, reflso, &refl_ok, &zero_len);
        if (!refl_ok || zero_len != 0) s2_count_add(v.counters, kS2CntObstMsgErr, 1ull);
      }
    }
  }
}

// =========================================================================================================
// Phase 0: Stencil, early exits, SWAPAR, SPROXY, SWGEOM, SWPSEL, SPROSD, DSPHER
// =========================================================================================================
template <bool kMutants, class Lane>
SWG_S2_NOINLINE void s2_phase_prep(const S2DeviceViews* vp, S2SweepArgs sa, int32_t ix1, int32_t iy1,
                                   int32_t slot_id, Lane lane) {
  using namespace math::detail;
  const S2DeviceViews& v = *vp;
  const S2Params& p = v.p;
  const S2WsLayout& ws = v.ws;
  real* const wr = v.slots_r + static_cast<int64_t>(slot_id) * ws.total_reals;
  int32_t* const wi = v.slots_i32 + static_cast<int64_t>(slot_id) * ws.total_i32;
  uint8_t* const wu = v.slots_u8 + static_cast<int64_t>(slot_id) * ws.total_u8;
  real* const scal = wr + ws.scal;
  int32_t* const meta = wi + ws.i_meta;
  int32_t* const kc = meta + kS2I_Kcgrd0;
  int32_t* const ixc = meta + kS2I_Ixc0;
  int32_t* const iyc = meta + kS2I_Iyc0;
  const int32_t mdc = p.mdc;
  const int32_t msc = p.msc;
  const int32_t nb = p.nb;

  const real* const dep1 = s2_col_c(v.compda, p.mcgrd, p.jdp1);
  const real* const dep2 = s2_col_c(v.compda, p.mcgrd, p.jdp2);

  if (lane.leader()) {
    s2_count_add(v.counters, kS2CntTasks, 1ull);
    int32_t propsl = 0, icmax = 1;
    s2_build_stencil(p, v.kgrpnt, dep1, dep2, v.cross, sa.swpdir, sa.ksx, sa.ksy, ix1, iy1,
                     ixc, iyc, kc, propsl, icmax);
    meta[kS2I_Propsl] = propsl;
    meta[kS2I_Icmax] = icmax;
    int32_t exit_code = 0;
    if (kc[0] <= 1 || dep2[kc[0] - 1] <= p.depmin) exit_code = 1;
    else if (kc[1] <= 1 || (p.oned == 0 && kc[2] <= 1)) exit_code = 2;
    meta[kS2I_EarlyExit] = exit_code;
  }
  lane.barrier();

  const int32_t exit_code = meta[kS2I_EarlyExit];
  const int32_t k1 = kc[0];
  if (exit_code == 1) {
    real* const own = v.ac2 + static_cast<int64_t>(k1 - 1) * nb;
    lane.for_bins(nb, [&](int32_t bi) { own[bi] = real(0.0f); });
    if (lane.leader()) {
      real* const hs_arr = s2_col(v.compda, p.mcgrd, p.jhs);
      if (hs_arr) hs_arr[k1 - 1] = real(0.0f);
      s2_count_add(v.counters, kS2CntDryZeroed, 1ull);
    }
    lane.barrier();
    return;
  }
  if (exit_code == 2) {
    if (lane.leader()) s2_count_add(v.counters, kS2CntNoUpwind, 1ull);
    return;
  }

  const int32_t propsl = meta[kS2I_Propsl];
  const int32_t icmax = meta[kS2I_Icmax];
  const real* const mud1 = s2_col_c(v.compda, p.mcgrd, p.jmudl1);
  const real* const mud2 = s2_col_c(v.compda, p.mcgrd, p.jmudl2);
  real* const kwave = wr + ws.kwave;
  real* const cgo = wr + ws.cgo;
  real* const dmw = wr + ws.dmw;

  // SWAPAR for stencil points 0..icmax-1 (parallel over ic)
  lane.for_bins(icmax, [&](int32_t ic) {
    const int32_t k = kc[ic];
    const real dm = (p.varmud != 0 && mud2) ? mud2[k - 1] : p.mud.dm_const;
    s2_swapar_point(p, v.spcsig, dep2[k - 1], dm, kwave + ic * msc, cgo + ic * msc,
                    (ic < 5) ? (dmw + ic * msc) : nullptr);
  });
  if (propsl == 3 && p.nstatc > 0 && ws.cgo_old >= 0) {
    real* const cgo_old = wr + ws.cgo_old;
    lane.for_bins(icmax, [&](int32_t ic) {
      const int32_t k = kc[ic];
      const real dm = (p.varmud != 0 && mud1) ? mud1[k - 1] : p.mud.dm_const;
      // Only CGO_old is needed for SANDL CAX1/CAY1; compute inline without extra kwave_old storage
      const real dloc = dep1[k - 1];
      for (int32_t is = 0; is < msc; ++is) {
        if (dloc <= p.depmin) {
          cgo_old[ic * msc + is] = real(0.0f);
        } else {
          const phys::DispParams dp = phys::kscip1_point(v.spcsig[is], dloc, p.grav);
          if (p.imud == 1) {
            cgo_old[ic * msc + is] = phys::kscip2_point(p.mud, v.spcsig[is], dloc, dm, dp).disp.cg;
          } else {
            cgo_old[ic * msc + is] = dp.cg;
          }
        }
      }
    });
  }
  lane.barrier();

  // SPROXY for central point IC=1 (cax1, cay1)
  real* const cax1 = wr + ws.cax1;
  real* const cay1 = wr + ws.cay1;
  const real* const ecos = v.spcdir + mdc;
  const real* const esin = v.spcdir + 2 * mdc;
  const real* const ux2 = s2_col_c(v.compda, p.mcgrd, p.jvx2);
  const real* const uy2 = s2_col_c(v.compda, p.mcgrd, p.jvy2);
  lane.for_bins(nb, [&](int32_t bi) {
    const int32_t is = bi / mdc;
    const int32_t id = bi - is * mdc;
    s2_sproxy_vel(p, k1, cgo[is], ecos[id], esin[id], v.difparam, ux2, uy2, cax1[bi], cay1[bi]);
  });
  lane.barrier();

  // SWGEOM + SWPSEL + SPROSD point gradients (leader)
  uint8_t* const anybin = wu + ws.u_anybin;
  int32_t* const idcmin = wi + ws.i_idcmin;
  int32_t* const idcmax = wi + ws.i_idcmax;
  int32_t* const sector = wi + ws.i_sector;
  int32_t* const iscmin = wi + ws.i_iscmin;
  int32_t* const iscmax = wi + ws.i_iscmax;

  if (lane.leader()) {
    const phys::CurvMetric m = s2_swgeom<kMutants>(p, v.xcgrid, v.ycgrid, v.coslat, sa.swpdir, ixc, iyc, k1);
    scal[kS2S_Rdx0] = m.rdx[0];
    scal[kS2S_Rdx1] = m.rdx[1];
    scal[kS2S_Rdy0] = m.rdy[0];
    scal[kS2S_Rdy1] = m.rdy[1];

    int32_t iddlow = 9999, iddtop = -9999, isslow = 9999, isstop = -9999, idtot = 0, istot = 0;
    s2_swpsel(p, m, cax1, cay1, anybin, idcmin, idcmax, sector, iscmin, iscmax,
              iddlow, iddtop, isslow, isstop, idtot, istot);
    meta[kS2I_Iddlow] = iddlow;
    meta[kS2I_Iddtop] = iddtop;
    meta[kS2I_Isslow] = isslow;
    meta[kS2I_Isstop] = isstop;
    meta[kS2I_Idtot] = idtot;
    meta[kS2I_Istot] = istot;

    // SPROSD zero-guard (swancom5.ftn:1422-1434)
    const bool cadzero =
        (kc[0] == 1) || (dep1[kc[0] - 1] <= p.depmin) ||
        (kc[1] == 1) || (dep1[kc[1] - 1] <= p.depmin) ||
        (kc[2] == 1) || (dep1[kc[2] - 1] <= p.depmin) ||
        (kc[3] == 1) || (dep1[kc[3] - 1] <= p.depmin) ||
        (kc[4] == 1) || (dep1[kc[4] - 1] <= p.depmin);
    meta[kS2I_CadZero] = cadzero ? 1 : 0;

    if (!cadzero) {
      const real dloc[5] = {dep2[kc[0] - 1], dep2[kc[1] - 1], dep2[kc[2] - 1], dep2[kc[3] - 1], dep2[kc[4] - 1]};
      const real ux[5] = {(p.icur == 1 && ux2) ? ux2[kc[0] - 1] : real(0.0f),
                          (p.icur == 1 && ux2) ? ux2[kc[1] - 1] : real(0.0f),
                          (p.icur == 1 && ux2) ? ux2[kc[2] - 1] : real(0.0f),
                          (p.icur == 1 && ux2) ? ux2[kc[3] - 1] : real(0.0f),
                          (p.icur == 1 && ux2) ? ux2[kc[4] - 1] : real(0.0f)};
      const real uy[5] = {(p.icur == 1 && uy2) ? uy2[kc[0] - 1] : real(0.0f),
                          (p.icur == 1 && uy2) ? uy2[kc[1] - 1] : real(0.0f),
                          (p.icur == 1 && uy2) ? uy2[kc[2] - 1] : real(0.0f),
                          (p.icur == 1 && uy2) ? uy2[kc[3] - 1] : real(0.0f),
                          (p.icur == 1 && uy2) ? uy2[kc[4] - 1] : real(0.0f)};
      const phys::CurrSprosdPoint sp = phys::curr_sprosd_point(m, dloc, ux, uy, (p.icur == 1 && p.iqcm == 0));
      scal[kS2S_Dhdx] = sp.dhdx;
      scal[kS2S_Dhdy] = sp.dhdy;
      scal[kS2S_Duxdx] = sp.duxdx;
      scal[kS2S_Duxdy] = sp.duxdy;
      scal[kS2S_Duydx] = sp.duydx;
      scal[kS2S_Duydy] = sp.duydy;
      scal[kS2S_Cast2] = (p.nstatc == 0 || p.dyndep == 0)
                             ? real(0.0f)
                             : static_cast<real>(static_cast<double>(sub_f(dloc[0], dep1[kc[0] - 1])) * p.rdtim);
      scal[kS2S_Cast3] = sp.cast3;
      scal[kS2S_Cast4] = sp.cast4;
    }
    if (idtot <= 0) {
      meta[kS2I_EarlyExit] = 3;
      s2_count_add(v.counters, kS2CntNoBins, 1ull);
    }
  }
  lane.barrier();

  if (meta[kS2I_EarlyExit] != 0) return;

  // SPROSD + DSPHER across (is, id) (parallel over nb)
  real* const cas1 = wr + ws.cas1;
  real* const cad1 = wr + ws.cad1;
  const bool cadzero = (meta[kS2I_CadZero] != 0);
  if (cadzero) {
    lane.for_bins(nb, [&](int32_t bi) {
      cas1[bi] = real(0.0f);
      cad1[bi] = real(0.0f);
    });
  } else {
    phys::CurvMetric m{};
    m.rdx[0] = scal[kS2S_Rdx0];
    m.rdx[1] = scal[kS2S_Rdx1];
    m.rdy[0] = scal[kS2S_Rdy0];
    m.rdy[1] = scal[kS2S_Rdy1];
    phys::CurrSprosdPoint sp{};
    sp.dhdx = scal[kS2S_Dhdx];
    sp.dhdy = scal[kS2S_Dhdy];
    sp.duxdx = scal[kS2S_Duxdx];
    sp.duxdy = scal[kS2S_Duxdy];
    sp.duydx = scal[kS2S_Duydx];
    sp.duydy = scal[kS2S_Duydy];
    sp.cast2 = scal[kS2S_Cast2];
    sp.cast3 = scal[kS2S_Cast3];
    sp.cast4 = scal[kS2S_Cast4];

    const real* const coscos = v.spcdir + 3 * mdc;
    const real* const sincos = v.spcdir + 4 * mdc;
    const real* const sinsin = v.spcdir + 5 * mdc;
    const real dloc1 = dep2[k1 - 1];
    const int32_t p32 = static_cast<int32_t>(p.pnums[31]);
    const int32_t p29 = static_cast<int32_t>(p.pnums[28]);
    const int32_t p33 = static_cast<int32_t>(p.pnums[32]);
    const int32_t p35 = static_cast<int32_t>(p.pnums[34]);
    const real dp_val = (p.idiffr == 1 && v.difparam) ? v.difparam[k1 - 1] : real(1.0f);
    const real dpx = (p.idiffr == 1 && v.difpardx) ? v.difpardx[k1 - 1] : real(0.0f);
    const real dpy = (p.idiffr == 1 && v.difpardy) ? v.difpardy[k1 - 1] : real(0.0f);
    const bool mut_dif = kMutants && (p.mutant == kS2MutDifObsQcm) && (p.idiffr == 1);

    lane.for_bins(nb, [&](int32_t bi) {
      const int32_t is = bi / mdc;
      const int32_t id = bi - is * mdc;
      const real kw[5] = {kwave[is], kwave[msc + is], kwave[2 * msc + is], kwave[3 * msc + is], kwave[4 * msc + is]};
      const real kd1 = s2_min(real(30.0f), mul_f(kw[0], dloc1));
      const real vlsinh = phys::diffrac_detail::sinh_r(mul_f(real(2.0f), kd1));
      const phys::CurrSprosdFreq sf = phys::curr_sprosd_freq(m, v.spcsig[is], kw, cgo[is], vlsinh);
      const real cad_tmp = (p32 == 0)
                               ? mul_f(sf.coef, sub_f(mul_f(esin[id], sp.dhdx), mul_f(ecos[id], sp.dhdy)))
                               : phys::curr_cad_tmp(sf, ecos[id], esin[id]);
      real cas_v = real(0.0f);
      real cad_v = real(0.0f);
      if (p.icur == 0) {
        cas_v = phys::curr_cas_nocur(sp, sf);
        if (p.idiffr == 1 && !mut_dif) {
          cad_v = phys::diffrac_adapt_cad_nocurrent(dp_val, dpx, dpy, cgo[is], ecos[id], esin[id], cad_tmp);
        } else {
          cad_v = cad_tmp;
        }
      } else {
        if (p.idiffr == 1 && !mut_dif) {
          phys::diffrac_adapt_cad_cas_current(dp_val, dpx, dpy, cgo[is], ecos[id], esin[id],
                                              coscos[id], sincos[id], sinsin[id], sf.cast1, sp.cast2,
                                              sp.cast3, sp.cast4, sf.cast5, cad_tmp, sp.duxdx,
                                              sp.duxdy, sp.duydx, sp.duydy, cas_v, cad_v);
        } else {
          cas_v = phys::curr_cas(sp, sf, coscos[id], sincos[id], sinsin[id]);
          cad_v = phys::curr_cad(sp, cad_tmp, coscos[id], sincos[id], sinsin[id]);
        }
      }

      if (p.itfre == 0) cas_v = real(0.0f);
      if (p.irefr == 0) cad_v = real(0.0f);
      if (p29 == 1) {
        const real frlim = mul_f(p.pi2, p.pnums[25]);
        const real fac = s2_min(real(1.0f), math::strict::powf(div_f(v.spcsig[is], frlim), p.pnums[26]));
        cad_v = mul_f(fac, cad_v);
      }
      if (p33 == 1) {
        if (p.lsrfb != 0 && p.srfb_ntf > 0 && p.srfb_sflog == 0) {
          // SWAN 41.51 swancom5.ftn:1686-1699 uniform IG frequency Courant limiter
          const real fac2 = mul_f(mul_f(p.pnums[33], p.pi2), p.srfb_dfiem);
          const real fac = mul_f(fac2, phys::curv_cfl_weight(m, cax1[bi], cay1[bi]));
          const real ac = s2_abs(cas_v);
          if (ac > fac) cas_v = div_f(mul_f(cas_v, fac), ac);
        } else {
          cas_v = phys::curr_cas_cfl(cas_v, p.pnums[33], p.frintf, v.spcsig[is], m, cax1[bi], cay1[bi]);
        }
      }
      if (p35 == 1) {
        const real wgt = phys::curv_cfl_weight(m, cax1[bi], cay1[bi]);
        const real fac = mul_f(mul_f(p.pnums[35], p.ddir), wgt);
        const real ac = s2_abs(cad_v);
        if (ac > fac) cad_v = div_f(mul_f(cad_v, fac), ac);
      }
      cas1[bi] = cas_v;
      cad1[bi] = cad_v;
    });
  }
  lane.barrier();

  // DSPHER (swancom1.ftn:3397-3406, swancom5.ftn:1913-1923)
  if (p.kspher > 0 && p.irefr != 0 && v.tanlat != nullptr) {
    const real tanlat = v.tanlat[k1 - 1];
    lane.for_bins(nb, [&](int32_t bi) {
      const int32_t id = bi % mdc;
      const real cttmp = div_f(mul_f(ecos[id], tanlat), p.rearth);
      cad1[bi] = phys::curr_dspher(cad1[bi], cax1[bi], cay1[bi], ecos[id], esin[id], cttmp);
    });
    lane.barrier();
  }
}

// =========================================================================================================
// Phase 1: WINDP1 + LPREDT (SWTRCF pre-pred + SPREDT)
// =========================================================================================================
template <bool kMutants, class Lane>
SWG_S2_NOINLINE void s2_phase_windp1_obs_pred(const S2DeviceViews* vp, S2SweepArgs sa, int32_t, int32_t,
                                              int32_t slot_id, Lane lane) {
  using namespace math::detail;
  const S2DeviceViews& v = *vp;
  const S2Params& p = v.p;
  const S2WsLayout& ws = v.ws;
  real* const wr = v.slots_r + static_cast<int64_t>(slot_id) * ws.total_reals;
  int32_t* const wi = v.slots_i32 + static_cast<int64_t>(slot_id) * ws.total_i32;
  uint8_t* const wu = v.slots_u8 + static_cast<int64_t>(slot_id) * ws.total_u8;
  int32_t* const meta = wi + ws.i_meta;
  if (meta[kS2I_EarlyExit] != 0) return;

  real* const scal = wr + ws.scal;
  const int32_t* const kc = meta + kS2I_Kcgrd0;
  const int32_t* const ixc = meta + kS2I_Ixc0;
  const int32_t* const iyc = meta + kS2I_Iyc0;
  const int32_t k1 = kc[0];
  const int32_t mdc = p.mdc;
  const int32_t msc = p.msc;
  const int32_t nb = p.nb;

  if (lane.leader()) {
    real ufric = real(1.0e-15f);
    real fpm = real(1.0e-15f);
    real wind10 = real(0.0f), thetaw = real(0.0f), ctw = real(1.0f), stw = real(0.0f);
    int32_t idwmin = 1, idwmax = 0;
    if (sa.iwind_eff >= 1) {
      const real* const wx2 = s2_col_c(v.compda, p.mcgrd, p.jwx2);
      const real* const wy2 = s2_col_c(v.compda, p.mcgrd, p.jwy2);
      const real* const ux2 = s2_col_c(v.compda, p.mcgrd, p.jvx2);
      const real* const uy2 = s2_col_c(v.compda, p.mcgrd, p.jvy2);
      const uint32_t wev = s2_windp1_point<kMutants>(
          p, sa.iwind_eff, k1, v.ac2 + static_cast<int64_t>(k1 - 1) * nb, v.spcsig, v.spcdir,
          wr + ws.kwave, wx2, wy2, ux2, uy2, wind10, thetaw, ctw, stw, ufric, fpm, idwmin, idwmax);
      if (wev & phys::kDragEvEcmwfUnreachable) s2_count_add(v.counters, kS2CntDragEcmwfErr, 1ull);
      if (sa.iwind_eff != 4) {
        real* const ustar = s2_col(v.compda, p.mcgrd, p.justar);
        if (ustar) ustar[k1 - 1] = ufric;
      }
    }
    scal[kS2S_Wind10] = wind10;
    scal[kS2S_Thetaw] = thetaw;
    scal[kS2S_Ctw] = ctw;
    scal[kS2S_Stw] = stw;
    scal[kS2S_Ufric] = ufric;
    scal[kS2S_Fpm] = fpm;
    meta[kS2I_Idwmin] = idwmin;
    meta[kS2I_Idwmax] = idwmax;

    const bool lpredt = (p.icond != 4 && sa.iter == 1 && p.nstatc == 0);
    meta[kS2I_Lpredt] = lpredt ? 1 : 0;
    if (lpredt) {
      real* const hs_arr = s2_col(v.compda, p.mcgrd, p.jhs);
      if (hs_arr) hs_arr[k1 - 1] = real(0.0f);
      // swancom1.ftn:3463 GOTO 333 -> SWTRCF before SPREDT
      s2_run_swtrcf_leader<kMutants>(v, sa, wr, wi, wu + ws.u_anybin);
    }
  }
  lane.barrier();

  if (meta[kS2I_Lpredt] == 0) return;

  // SPREDT (SWAN 41.51 swancom5.ftn:4508-4603)
  const real* const cax1 = wr + ws.cax1;
  const real* const cay1 = wr + ws.cay1;
  const real* const cgo = wr + ws.cgo;
  const real* const ecos = v.spcdir + mdc;
  const real* const esin = v.spcdir + 2 * mdc;
  const real* const ux2 = s2_col_c(v.compda, p.mcgrd, p.jvx2);
  const real* const uy2 = s2_col_c(v.compda, p.mcgrd, p.jvy2);
  const real* const obredf = (p.numobs > 0 && ws.obredf >= 0) ? (wr + ws.obredf) : nullptr;
  const uint8_t* const anybin = wu + ws.u_anybin;
  const int32_t* const idcmin = wi + ws.i_idcmin;
  const int32_t* const idcmax = wi + ws.i_idcmax;
  const int32_t isstop = meta[kS2I_Isstop];
  const int32_t k2 = kc[1];
  const int32_t k3 = kc[2];
  real* const ac1_pt = v.ac2 + static_cast<int64_t>(k1 - 1) * nb;
  const real* const ac2_pt = v.ac2 + static_cast<int64_t>(k2 - 1) * nb;
  const real* const ac3_pt = v.ac2 + static_cast<int64_t>(k3 - 1) * nb;

  if (p.optg == 3 && p.ccurv != 0) {
    real idx = div_f(real(1.0f), sub_f(s2_grid_xy(v.xcgrid, p.mxc, ixc[0], iyc[0]),
                                       s2_grid_xy(v.xcgrid, p.mxc, ixc[1], iyc[1])));
    real idy = div_f(real(1.0f), sub_f(s2_grid_xy(v.ycgrid, p.mxc, ixc[0], iyc[0]),
                                       s2_grid_xy(v.ycgrid, p.mxc, ixc[2], iyc[2])));
    if (p.kspher > 0 && v.coslat != nullptr) {
      const real clat = v.coslat[k1 - 1];
      idx = div_f(idx, mul_f(clat, p.lendeg));
      idy = div_f(idy, p.lendeg);
    }
    int32_t idmin = mdc + 1, idmax = 0, idir = 1, ncurid = 0;
    for (int32_t id1 = 1; id1 <= mdc; ++id1) {
      if (idir == sa.swpdir) {
        if (id1 < idmin) idmin = id1;
        if (id1 > idmax) idmax = id1;
      }
      ++ncurid;
      const int32_t nid_cur = (mdc * idir) / 4 - (mdc * (idir - 1)) / 4;
      if (ncurid >= nid_cur) {
        ++idir;
        ncurid = 0;
      }
    }
    lane.for_bins(nb, [&](int32_t bi) {
      const int32_t is = bi / mdc;
      const int32_t id = bi - is * mdc;
      const int32_t id1 = id + 1;
      if (id1 < idmin || id1 > idmax) return;
      const real tcf1 = obredf ? obredf[bi] : real(1.0f);
      const real tcf2 = obredf ? obredf[nb + bi] : real(1.0f);
      real cax2 = real(0.0f), cay2 = real(0.0f), cax3 = real(0.0f), cay3 = real(0.0f);
      s2_sproxy_vel(p, k2, cgo[msc + is], ecos[id], esin[id], v.difparam, ux2, uy2, cax2, cay2);
      s2_sproxy_vel(p, k3, cgo[2 * msc + is], ecos[id], esin[id], v.difparam, ux2, uy2, cax3, cay3);
      const real cden = add_f(mul_f(idx, cax1[bi]), mul_f(idy, cay1[bi]));
      const real cnum = add_f(mul_f(mul_f(mul_f(idx, cax2), tcf1), ac2_pt[bi]),
                              mul_f(mul_f(mul_f(idy, cay3), tcf2), ac3_pt[bi]));
      if (p.acupda != 0) ac1_pt[bi] = div_f(cnum, cden);
    });
  } else {
    const real rdx0 = scal[kS2S_Rdx0], rdx1 = scal[kS2S_Rdx1];
    const real rdy0 = scal[kS2S_Rdy0], rdy1 = scal[kS2S_Rdy1];
    lane.for_bins(nb, [&](int32_t bi) {
      const int32_t is = bi / mdc;
      if (is >= isstop) return;
      const int32_t id = bi - is * mdc;
      if (anybin[bi] == 0u) return;
      // Check in idcmin[is]..idcmax[is]
      bool in_r = false;
      for (int32_t dd = idcmin[is]; dd <= idcmax[is]; ++dd) {
        if (s2_wrap_id0(dd, mdc) == id) { in_r = true; break; }
      }
      if (!in_r) return;
      const real cden = add_f(mul_f(rdx0, cax1[bi]), mul_f(rdy0, cay1[bi]));
      const real cnum = add_f(mul_f(add_f(rdx0, rdx1), cax1[bi]), mul_f(add_f(rdy0, rdy1), cay1[bi]));
      const real w1 = div_f(cden, cnum);
      const real w2 = sub_f(real(1.0f), w1);
      const real tcf1 = obredf ? obredf[bi] : real(1.0f);
      const real tcf2 = obredf ? obredf[nb + bi] : real(1.0f);
      const real fa = mul_f(mul_f(tcf1, w1), ac2_pt[bi]);
      const real fb = mul_f(mul_f(tcf2, w2), ac3_pt[bi]);
      if (p.acupda != 0) ac1_pt[bi] = s2_max(real(0.0f), add_f(fa, fb));
    });
  }
  lane.barrier();
}

// =========================================================================================================
// Phase 2: SINTGRL (+ EMAX rescale, URMSTOP, URSELL, IBIPH=0..3, BRKPAR/FRABRE) + post-HS SWTRCF
// =========================================================================================================
template <bool kMutants, class Lane>
SWG_S2_NOINLINE void s2_phase_sintgrl_obs(const S2DeviceViews* vp, S2SweepArgs sa, int32_t ix1,
                                          int32_t iy1, int32_t slot_id, Lane lane) {
  using namespace math::detail;
  const S2DeviceViews& v = *vp;
  const S2Params& p = v.p;
  const S2WsLayout& ws = v.ws;
  real* const wr = v.slots_r + static_cast<int64_t>(slot_id) * ws.total_reals;
  int32_t* const wi = v.slots_i32 + static_cast<int64_t>(slot_id) * ws.total_i32;
  uint8_t* const wu = v.slots_u8 + static_cast<int64_t>(slot_id) * ws.total_u8;
  int32_t* const meta = wi + ws.i_meta;
  if (meta[kS2I_EarlyExit] != 0) return;

  real* const scal = wr + ws.scal;
  const int32_t* const kc = meta + kS2I_Kcgrd0;
  const int32_t k1 = kc[0];
  const int32_t mdc = p.mdc;
  const int32_t msc = p.msc;
  const int32_t nb = p.nb;
  real* const own = v.ac2 + static_cast<int64_t>(k1 - 1) * nb;
  const real* const dep2 = s2_col_c(v.compda, p.mcgrd, p.jdp2);
  const real dep = dep2[k1 - 1];
  const real fxd = mul_f(p.frintf, p.ddir);
  const real* const sp1 = v.sigpow;
  const real* const sp2 = v.sigpow + msc;
  const real* const sp3 = v.sigpow + 2 * msc;
  const real* const sp5 = v.sigpow + 4 * msc;
  const real* const kw1 = wr + ws.kwave;
  real* const fs = wr + ws.fs;
  real* const fs2 = wr + ws.fs2;
  real* const sbuf = wr + ws.sbuf;

  // Step 2a: SUM(AC2, DIM=1) + ETOT + optional EMAX rescale (swancom1.ftn:5802-5829)
  lane.for_bins(msc, [&](int32_t is) {
    real s = real(0.0f);
    for (int32_t id = 0; id < mdc; ++id) s = add_f(s, own[is * mdc + id]);
    fs[is] = s;
  });
  lane.barrier();

  if (lane.leader()) {
    real etot = real(0.0f);
    for (int32_t is = 0; is < msc; ++is) etot = add_f(etot, mul_f(mul_f(fs[is], sp2[is]), fxd));
    const real ed_last = mul_f(mul_f(fs[msc - 1], sp2[msc - 1]), fxd);
    etot = add_f(etot, div_f(mul_f(ed_last, p.pwtail[5]), p.frintf));
    const real t = mul_f(p.psurf[1], dep);
    const real emax = mul_f(real(0.25f), mul_f(t, t));
    real resc = real(0.0f), fac = real(0.0f);
    if (p.acupda != 0 && etot > emax && p.isurf >= 1 && p.iqcm == 0) {
      fac = div_f(emax, etot);
      resc = real(1.0f);
      etot = emax;
      s2_count_add(v.counters, kS2CntEmaxRescale, 1ull);
    }
    scal[kS2S_Etot] = etot;
    scal[kS2S_Resc] = resc;
    scal[kS2S_Fac] = fac;
  }
  lane.barrier();

  const bool resc = (scal[kS2S_Resc] != real(0.0f));
  if (resc) {
    const real fac = scal[kS2S_Fac];
    lane.for_bins(nb, [&](int32_t bi) { own[bi] = s2_max(real(0.0f), mul_f(fac, own[bi])); });
    lane.barrier();
    lane.for_bins(msc, [&](int32_t is) {
      real s = real(0.0f);
      for (int32_t id = 0; id < mdc; ++id) s = add_f(s, own[is * mdc + id]);
      fs2[is] = s;
    });
    lane.barrier();
  }

  const real etot = scal[kS2S_Etot];
  const real* const fsr = resc ? fs2 : fs;
  if (etot > real(0.0f)) {
    lane.for_bins(msc, [&](int32_t is) {
      const real kd = s2_min(real(30.0f), mul_f(kw1[is], dep));
      const real sh = phys::diffrac_detail::sinh_r(kd);
      const real th = math::strict::tanhf(kd);
      const real sh2 = mul_f(sh, sh);
      const real th2 = mul_f(th, th);
      const real ad = mul_f(mul_f(fsr[is], sp1[is]), fxd);
      const real ed = mul_f(mul_f(fs[is], sp2[is]), fxd);
      const real es2 = mul_f(ad, sp3[is]);
      sbuf[is] = ad;
      sbuf[msc + is] = mul_f(ad, sp2[is]);
      sbuf[2 * msc + is] = es2;
      sbuf[3 * msc + is] = mul_f(ad, sp5[is]);
      sbuf[4 * msc + is] = div_f(ed, sqrt_f(kw1[is]));
      sbuf[5 * msc + is] = mul_f(ed, kw1[is]);
      sbuf[6 * msc + is] = div_f(es2, sh2);
      sbuf[7 * msc + is] = div_f(ed, sh2);
      sbuf[8 * msc + is] = div_f(es2, th2);
    });
    lane.barrier();
  }

  // Leader: moments, URSELL/BIPHAS (IBIPH 0..3), BRKPAR/FRABRE (ISURF 1..4,6,7), COMPDA writes, SWTRCF
  if (lane.leader()) {
    real km_wam = real(10.0f), km01 = real(10.0f), sigm01 = real(10.0f), sigm_10 = real(10.0f);
    real sigm_wam = real(0.0f);
    real hs = real(0.0f), hm = real(0.1f), abrbot = real(0.001f);
    real ubot = real(0.0f), tmbot = real(0.0f), urmstop = real(0.0f);
    real actot = real(0.0f), etot1 = real(0.0f), etot2 = real(0.0f), etot4 = real(0.0f);
    real edrktot = real(0.0f), ektot = real(0.0f);

    real* const qb_arr = s2_col(v.compda, p.mcgrd, p.jqb);
    real* const ubot_arr = s2_col(v.compda, p.mcgrd, p.jubot);
    real* const tmbot_arr = s2_col(v.compda, p.mcgrd, p.jpbot);
    real* const hs_arr = s2_col(v.compda, p.mcgrd, p.jhs);
    real* const urs_arr = s2_col(v.compda, p.mcgrd, p.jursel);
    real* const biph_arr = s2_col(v.compda, p.mcgrd, p.jbiph);
    real* const gam_arr = s2_col(v.compda, p.mcgrd, p.jgamma);
    const real* const botlv = s2_col_c(v.compda, p.mcgrd, p.jbotlv);

    if (qb_arr) qb_arr[k1 - 1] = real(0.0f);
    if (ubot_arr) ubot_arr[k1 - 1] = real(0.0f);
    if (v.urmstop) v.urmstop[k1 - 1] = real(0.0f);
    if (tmbot_arr) tmbot_arr[k1 - 1] = real(0.0f);

    if (etot > real(0.0f)) {
      real ub2 = real(0.0f), ab2 = real(0.0f), ut2 = real(0.0f);
      for (int32_t is = 0; is < msc; ++is) {
        actot = add_f(actot, sbuf[is]);
        etot1 = add_f(etot1, sbuf[msc + is]);
        etot2 = add_f(etot2, sbuf[2 * msc + is]);
        etot4 = add_f(etot4, sbuf[3 * msc + is]);
        edrktot = add_f(edrktot, sbuf[4 * msc + is]);
        ektot = add_f(ektot, sbuf[5 * msc + is]);
        ub2 = add_f(ub2, sbuf[6 * msc + is]);
        ab2 = add_f(ab2, sbuf[7 * msc + is]);
        ut2 = add_f(ut2, sbuf[8 * msc + is]);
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
      if (ut2 > real(0.0f)) urmstop = sqrt_f(mul_f(real(2.0f), ut2));
    }
    if (ubot_arr) ubot_arr[k1 - 1] = ubot;
    if (tmbot_arr) tmbot_arr[k1 - 1] = tmbot;
    if (v.urmstop) v.urmstop[k1 - 1] = urmstop;

    // URSELL & BIPHAS (swancom1.ftn:5904-5940)
    real urs = real(0.0f), biph = real(0.0f);
    const real* const ecos = v.spcdir + mdc;
    const real* const esin = v.spcdir + 2 * mdc;
    auto ac2_at = [&](int32_t id0, int32_t is0) -> real { return own[is0 * mdc + id0]; };
    const real bot1 = botlv ? botlv[kc[0] - 1] : real(0.0f);
    const real bot2 = botlv ? botlv[kc[1] - 1] : real(0.0f);
    const real bot3 = botlv ? botlv[kc[2] - 1] : real(0.0f);

    if (p.itriad > 0 || p.isurf == 7) {
      if (s2_first_visit(sa.swpdir, ix1, iy1, p.mxc, false)) {
        urs = nl_ursell(p.grav, hs, sigm01, dep);
        if (urs_arr) urs_arr[k1 - 1] = urs;
        phys::BiphaseExtConst bc = p.biph_ext;
        if constexpr (kMutants) {
          if (p.mutant == kS2MutTriadBiph) {
            if (p.ibiph == 2) bc.mutant = phys::kSbotExtMutIbiph2Dell;
            else if (p.ibiph == 3) bc.mutant = phys::kSbotExtMutIbiph3Sign;
          }
        }
        real bval = real(0.0f);
        phys::biphase_ext_eval<math::Strict, kMutants>(
            bc, mdc, msc, ac2_at, sp1, ecos, esin, dep, urs, bot1, bot2, bot3,
            scal[kS2S_Rdx0], scal[kS2S_Rdx1], scal[kS2S_Rdy0], scal[kS2S_Rdy1], &bval);
        if (p.ibiph == 3) {
          if (v.bphtmp) v.bphtmp[k1 - 1] = bval;
          biph = biph_arr ? biph_arr[k1 - 1] : real(0.0f);
        } else {
          if (p.ibiph == 1 && kMutants && p.mutant == kS2MutTriadBiph) {
            bval = mul_f(bval, real(1.05f));
          }
          if (biph_arr) biph_arr[k1 - 1] = bval;
          biph = bval;
        }
      } else {
        urs = urs_arr ? urs_arr[k1 - 1] : real(0.0f);
        biph = biph_arr ? biph_arr[k1 - 1] : real(0.0f);
      }
    } else {
      if (urs_arr) urs_arr[k1 - 1] = real(0.0f);
      if (biph_arr) biph_arr[k1 - 1] = real(0.0f);
    }

    // BRKPAR + HM + FRABRE (swancom1.ftn:5944-6013)
    real kteta = real(1.0f);
    real qb_loc = real(0.0f);
    if (p.isurf > 0) {
      if (p.isurf == 7) {
        phys::SurfExt2Const sc2 = p.surf_ext2;
        if constexpr (kMutants) {
          if (p.mutant == kS2MutSurfExt) sc2.mutant = phys::kWcap2MutIsurf7Biph;
        }
        phys::Isurf7Out o7{};
        phys::brkpar_isurf7<math::Strict, kMutants>(sc2, mdc, msc, ac2_at, sp1, ecos, esin,
                                                    wr + ws.nl_scratch, &o7);
        kteta = o7.kteta;
        real gambr = gam_arr ? gam_arr[k1 - 1] : p.psurf[1];
        if (s2_first_visit(sa.swpdir, ix1, iy1, p.mxc, false)) {
          real brcoef = o7.brcoef_raw;
          if (brcoef < real(0.0f)) {
            if (biph < real(0.0f)) {
              real c3 = real(0.3f);
              if constexpr (kMutants) {
                if (p.mutant == kS2MutSurfExt) c3 = real(0.45f);
              }
              brcoef = sub_f(p.psurf[3], mul_f(mul_f(c3, p.psurf[4]), biph));
            } else {
              brcoef = real(0.0f);
            }
          }
          gambr = brcoef;
          if (gam_arr) gam_arr[k1 - 1] = gambr;
        }
        hm = mul_f(gambr, dep);
      } else {
        phys::SurfExtConst sc1 = p.surf_ext;
        if constexpr (kMutants) {
          if (p.mutant == kS2MutSurfExt) {
            if (p.isurf == 2) sc1.mutant = phys::kSurfMutNelsonSlopeSign;
            else if (p.isurf == 3) sc1.mutant = phys::kSurfMutRuessinkCoeff;
            else if (p.isurf == 4) sc1.mutant = phys::kSurfMutTgPown;
            else if (p.isurf == 6) sc1.mutant = phys::kSurfMutSalmonTanh;
            else if (p.idisrf == 1) sc1.mutant = phys::kSurfMutIdisrfForceOne;
          }
        }
        const phys::BrkParExtOut bo = phys::brkpar_ext<math::Strict, kMutants>(
            sc1, mdc, msc, ac2_at, sp1, ecos, esin, kw1, dep, km_wam, bot1, bot2, bot3,
            scal[kS2S_Rdx0], scal[kS2S_Rdx1], scal[kS2S_Rdy0], scal[kS2S_Rdy1]);
        kteta = bo.kteta;
        if (p.isurf == 6) {
          real gambr = gam_arr ? gam_arr[k1 - 1] : p.psurf[1];
          if (sa.modgam != 0 && s2_first_visit(sa.swpdir, ix1, iy1, p.mxc, false)) {
            gambr = bo.brcoef;
            if (gam_arr) gam_arr[k1 - 1] = gambr;
          }
          hm = mul_f(gambr, dep);
        } else {
          hm = mul_f(bo.brcoef, dep);
        }
      }
    } else {
      hm = real(100.0f);
    }

    if (etot > real(0.0f)) {
      if (p.isurf != 4) {
        qb_loc = phys::frabre_ext(hm, etot, kteta);
      } else {
        real pown = p.psurf[4];
        if constexpr (kMutants) {
          if (p.mutant == kS2MutSurfExt) pown = add_f(pown, real(0.5f));
        }
        const real wh = math::strict::powf(div_f(mul_f(real(2.0f), sqrt_f(mul_f(real(2.0f), etot))), hm), pown);
        qb_loc = s2_min(real(1.0f), wh);
      }
      if (qb_arr) qb_arr[k1 - 1] = qb_loc;
    }
    if (hs_arr) hs_arr[k1 - 1] = hs;

    // Save scalars for Phases 3..8
    scal[kS2S_Hs] = hs;
    scal[kS2S_Hm] = hm;
    scal[kS2S_Qb] = qb_loc;
    scal[kS2S_Ubot] = ubot;
    scal[kS2S_Abrbot] = abrbot;
    scal[kS2S_Tmbot] = tmbot;
    scal[kS2S_Urmstop] = urmstop;
    scal[kS2S_Actot] = actot;
    scal[kS2S_Etot1] = etot1;
    scal[kS2S_Etot2] = etot2;
    scal[kS2S_Etot4] = etot4;
    scal[kS2S_Edrktot] = edrktot;
    scal[kS2S_Ektot] = ektot;
    scal[kS2S_KmWam] = km_wam;
    scal[kS2S_Km01] = km01;
    scal[kS2S_SigmWam] = sigm_wam;
    scal[kS2S_Sigm10] = sigm_10;
    scal[kS2S_Sigm01] = sigm01;
    scal[kS2S_Ursell] = urs;
    scal[kS2S_Biphas] = biph;
    scal[kS2S_Kteta] = kteta;

    // SWAN 41.51 swancom1.ftn:3497-3540: SWTRCF after SINTGRL sets COMPDA(K1, JHS) = HS
    s2_run_swtrcf_leader<kMutants>(v, sa, wr, wi, wu + ws.u_anybin);
  }
  lane.barrier();
}

// =========================================================================================================
// Phase 3: SOURCE part 1 — Zero matrices, AICELOC/HICELOC, SBOT, SMUD, SVEG, STURBV, SICE, SSURF
// =========================================================================================================
template <bool kMutants, class Lane>
SWG_S2_NOINLINE void s2_phase_src_diss(const S2DeviceViews* vp, S2SweepArgs sa, int32_t ix1, int32_t iy1,
                                       int32_t slot_id, Lane lane) {
  using namespace math::detail;
  const S2DeviceViews& v = *vp;
  const S2Params& p = v.p;
  const S2WsLayout& ws = v.ws;
  real* const wr = v.slots_r + static_cast<int64_t>(slot_id) * ws.total_reals;
  int32_t* const wi = v.slots_i32 + static_cast<int64_t>(slot_id) * ws.total_i32;
  int32_t* const meta = wi + ws.i_meta;
  if (meta[kS2I_EarlyExit] != 0) return;

  const int32_t mdc = p.mdc;
  const int32_t msc = p.msc;
  const int32_t nb = p.nb;
  real* const imatra = wr + ws.imatra;
  real* const imatda = wr + ws.imatda;

  // Zero IMATRA/IMATDA (and ADDDIS source planes if LADDS != 0)
  lane.for_bins(nb, [&](int32_t bi) {
    imatra[bi] = real(0.0f);
    imatda[bi] = real(0.0f);
  });
  if (p.ladds != 0 && ws.adddis_base >= 0) {
    real* const ad = wr + ws.adddis_base;
    lane.for_bins(33 * nb, [&](int32_t i) { ad[i] = real(0.0f); });
  }
  lane.barrier();

  if (p.igen == 4) return;  // swancom1.ftn:3547 IF (IGEN.NE.4) CALL SOURCE

  if (lane.leader()) {
    real* const scal = wr + ws.scal;
    const int32_t* const kc = meta + kS2I_Kcgrd0;
    const int32_t k1 = kc[0];
    const int32_t isstop = meta[kS2I_Isstop];
    const int32_t* const idcmin = wi + ws.i_idcmin;
    const int32_t* const idcmax = wi + ws.i_idcmax;
    const real* const ac2_pt = v.ac2 + static_cast<int64_t>(k1 - 1) * nb;
    const real* const dep2 = s2_col_c(v.compda, p.mcgrd, p.jdp2);
    const real dep = dep2[k1 - 1];
    const real* const kw1 = wr + ws.kwave;
    const real* const cg1 = wr + ws.cgo;
    const real* const dmw1 = wr + ws.dmw;
    const real* const ecos = v.spcdir + mdc;
    const real* const esin = v.spcdir + 2 * mdc;

    // Resolve AICELOC & HICELOC strictly guarding COMPDA(:,1) aliasing (swancom1.ftn:7316-7333)
    real aiceloc = real(0.0f);
    if (p.varaice != 0 && p.jaice2 >= 0) {
      aiceloc = s2_col_c(v.compda, p.mcgrd, p.jaice2)[k1 - 1];
    } else if (p.iice >= 3) {
      aiceloc = p.pice1;
    }
    real hiceloc = real(0.0f);
    if (p.varhice != 0 && p.jhice2 >= 0) {
      hiceloc = s2_col_c(v.compda, p.mcgrd, p.jhice2)[k1 - 1];
    } else {
      hiceloc = p.pice2;
    }
    scal[kS2S_Aiceloc] = aiceloc;
    scal[kS2S_Hiceloc] = hiceloc;

    const bool has_ad = (ws.adddis_base >= 0);
    real* const d0_srf = p.ladds ? s2_ad_plane(wr, ws, nb, 1) : nullptr;
    real* const d1_srf = p.ladds ? s2_ad_plane(wr, ws, nb, 9) : nullptr;
    real* const d1_bot = p.ladds ? s2_ad_plane(wr, ws, nb, 10) : nullptr;
    real* const d1_veg = has_ad ? s2_ad_plane(wr, ws, nb, 12) : nullptr;
    real* const d1_trb = p.ladds ? s2_ad_plane(wr, ws, nb, 13) : nullptr;
    real* const d1_mud = has_ad ? s2_ad_plane(wr, ws, nb, 14) : nullptr;
    real* const d1_ice = has_ad ? s2_ad_plane(wr, ws, nb, 15) : nullptr;

    // 1. SBOT (IBOT = 1..5, swancom1.ftn:7336-7345, swancom2.ftn:330-548)
    if (p.ibot >= 1 && dep > p.depmin) {
      if (p.ibot <= 3) {
        real cfbot = real(0.0f);
        if (p.ibot == 1) {
          cfbot = div_f(p.pbot[2], mul_f(p.grav, p.grav));
        } else {
          const real* const frcoef = s2_col_c(v.compda, p.mcgrd, p.jfrc2);
          const real frc = (p.varfr != 0 && frcoef) ? frcoef[k1 - 1]
                                                    : ((p.ibot == 2) ? p.pbot[1] : p.pbot[4]);
          const phys::M1SbotCf sc = phys::m1_sbot_unpack(
              phys::m1_sbot_cfbot_packed(p.ibot, frc, p.pbot[3], scal[kS2S_Ubot], scal[kS2S_Abrbot], p.grav));
          cfbot = sc.cfbot;
        }
        if constexpr (kMutants) {
          if (p.mutant == kS2MutSbotSpec) cfbot = mul_f(cfbot, real(1.05f));
        }
        const real* const ux2 = s2_col_c(v.compda, p.mcgrd, p.jvx2);
        const real* const uy2 = s2_col_c(v.compda, p.mcgrd, p.jvy2);
        for (int32_t is = 0; is < isstop; ++is) {
          const real kd = mul_f(kw1[is], dep);
          if (kd < real(10.0f)) {
            const real s_sh = div_f(v.spcsig[is], phys::diffrac_detail::sinh_r(kd));
            const real s_sh2 = mul_f(s_sh, s_sh);
            const real facb = mul_f(cfbot, s_sh2);
            for (int32_t iddum = idcmin[is]; iddum <= idcmax[is]; ++iddum) {
              const int32_t id = s2_wrap_id0(iddum, mdc);
              real sboteo = facb;
              if (p.ibot == 2 && p.icur == 1 && p.pbot[0] > real(0.0f) && ux2 && uy2) {
                sboteo = phys::curr_sbot_collins(facb, p.pbot[0], ux2[k1 - 1], uy2[k1 - 1],
                                                 ecos[id], esin[id], s_sh2);
              }
              const int32_t b = is * mdc + id;
              imatda[b] = add_f(imatda[b], sboteo);
              if (d1_bot) d1_bot[b] = add_f(d1_bot[b], sboteo);
            }
          }
        }
      } else {
        phys::SbotExtConst sb = p.sbot_ext;
        if constexpr (kMutants) {
          if (p.mutant == kS2MutSbotSpec) {
            sb.mutant = (p.ibot == 4) ? phys::kSbotExtMutIbot4Clamp : phys::kSbotExtMutIbot5NoRip;
          }
        }
        real* const frc_col = s2_col(v.compda, p.mcgrd, p.jfrc2);
        real frc_io = frc_col ? frc_col[k1 - 1] : real(0.0f);
        phys::sbot_ext_point<math::Strict, kMutants>(
            sb, mdc, msc, isstop, idcmin, idcmax, ac2_pt, v.spcsig, ecos, esin, kw1, dep,
            scal[kS2S_Abrbot], scal[kS2S_Ubot], p.nstatc, p.it, sa.iter, sa.swpdir, ix1, iy1, p.mxc,
            (ws.sbot_cf >= 0) ? (wr + ws.sbot_cf) : nullptr, frc_io, imatda, d1_bot);
        if (p.ibot == 5 && frc_col) frc_col[k1 - 1] = frc_io;
      }
    }

    // 2. SMUD (IMUD == 1, swancom1.ftn:7349-7359)
    if (p.imud == 1) {
      if constexpr (kMutants) {
        if (p.mutant == kS2MutSbotSpec) {
          // Skip SMUD under mutant
        } else {
          phys::smud_apply_sector(mdc, msc, isstop, dep, idcmin, idcmax, kw1, dmw1, cg1, imatda, d1_mud);
        }
      } else {
        phys::smud_apply_sector(mdc, msc, isstop, dep, idcmin, idcmax, kw1, dmw1, cg1, imatda, d1_mud);
      }
    }

    // 3. SVEG (IVEG = 1, 2, swancom1.ftn:7363-7371)
    if (p.iveg > 0 && v.veg_layers && p.veg_ilmax > 0 && ws.sveget >= 0) {
      phys::VegParams vp_loc{};
      vp_loc.iveg = p.iveg;
      vp_loc.ilmax = p.veg_ilmax;
      vp_loc.layers = v.veg_layers;
      vp_loc.varnpl = (p.varnpl != 0);
      vp_loc.grav = p.grav;
      vp_loc.pi = p.pi;
      vp_loc.alfu = real(1.0f);
      const real* const npla2 = s2_col_c(v.compda, p.mcgrd, p.jnpla2);
      const real np_v = (p.varnpl != 0 && npla2) ? npla2[k1 - 1] : real(1.0f);
      real* const sveget = wr + ws.sveget;
      if (p.iveg == 1) {
        const phys::VegSuzukiResult vr =
            phys::sveg_suzuki_factor(vp_loc, dep, scal[kS2S_KmWam], scal[kS2S_Sigm01], scal[kS2S_Etot], np_v);
        real f = vr.sveg_fac;
        if constexpr (kMutants) {
          if (p.mutant == kS2MutSbotSpec) f = mul_f(f, real(1.1f));
        }
        for (int32_t is = 0; is < msc; ++is) sveget[is] = f;
      } else {
        phys::sveg_jacobsen_factors(vp_loc, mdc, msc, isstop, dep, np_v, p.ddir, p.frintf, v.spcsig,
                                    kw1, ac2_pt, sveget, (ws.fdd_tmp >= 0) ? (wr + ws.fdd_tmp) : nullptr);
        if constexpr (kMutants) {
          if (p.mutant == kS2MutSbotSpec) {
            for (int32_t is = 0; is < msc; ++is) sveget[is] = mul_f(sveget[is], real(1.1f));
          }
        }
      }
      phys::sveg_apply_sector(mdc, msc, isstop, idcmin, idcmax, sveget, imatda, d1_veg);
    }

    // 4. STURBV (ITURBV == 1, swancom1.ftn:7375-7382)
    if (p.iturbv == 1) {
      const real* const turb2 = s2_col_c(v.compda, p.mcgrd, p.jturb2);
      const real viscloc = (p.turb.vartur != 0 && turb2) ? turb2[k1 - 1] : p.turb.turb_const;
      s2_sturbv_point<kMutants>(p, isstop, idcmin, idcmax, dep, viscloc, kw1, v.sigpow + msc, imatda, d1_trb);
    }

    // 5. SICE (IICE >= 3, swancom1.ftn:7386-7395)
    if (p.iice >= 3) {
      phys::IceParams ip_loc = p.ice;
      if constexpr (kMutants) {
        if (p.mutant == kS2MutSbotSpec) {
          for (int32_t j = 0; j < 8; ++j) ip_loc.psice[j] = mul_f(ip_loc.psice[j], real(1.1f));
        }
      }
      phys::sice_apply_sector(ip_loc, mdc, msc, isstop, aiceloc, hiceloc, idcmin, idcmax, v.spcsig,
                              cg1, imatda, d1_ice);
    }

    // 6. SSURF (ISURF = 1, 2, 3, 4, 6, 7 + IFRSRF, swancom1.ftn:7399-7408)
    if (p.isurf >= 1) {
      const real* frfac = nullptr;
      if (p.ifrsrf != 0 && ws.frfac >= 0) {
        phys::SurfExt2Const s2c = p.surf_ext2;
        if constexpr (kMutants) {
          if (p.mutant == kS2MutSurfExt) s2c.mutant = phys::kWcap2MutIfrsrfFlat;
        }
        auto ac2_at = [&](int32_t id0, int32_t is0) -> real { return ac2_pt[is0 * mdc + id0]; };
        phys::ssurf_ifrsrf_frfac<math::Strict, kMutants>(s2c, mdc, msc, isstop, v.spcsig, ac2_at, wr + ws.frfac);
        frfac = wr + ws.frfac;
      }
      phys::SurfExtConst sc = p.surf_ext;
      if (p.isurf == 7) sc.isurf = 1;  // ISURF=7 uses BJ78 SSURF formula with its updated HM & KTETA!
      phys::SurfExtScalars ss = phys::ssurf_ext_scalars(
          sc, scal[kS2S_Etot], scal[kS2S_Hm], scal[kS2S_Qb], scal[kS2S_Sigm01], scal[kS2S_SigmWam],
          scal[kS2S_Kteta], sa.iter);
      if constexpr (kMutants) {
        if (p.mutant == kS2MutSurfExt && (p.isurf == 1 || p.isurf == 4)) {
          ss.temp2 *= 1.05;
        }
      }
      scal[kS2S_Disbk] = ss.disbk;
      for (int32_t is = 0; is < isstop; ++is) {
        const real frf = frfac ? frfac[is] : real(1.0f);
        if (d0_srf && d1_srf) {
          for (int32_t iddum = idcmin[is]; iddum <= idcmax[is]; ++iddum) {
            const int32_t id = s2_wrap_id0(iddum, mdc);
            const int32_t b = is * mdc + id;
            phys::ssurf_ext_bin(ss, frf, ac2_pt[b], imatra[b], imatda[b], d0_srf[b], d1_srf[b]);
          }
        } else {
          for (int32_t iddum = idcmin[is]; iddum <= idcmax[is]; ++iddum) {
            const int32_t id = s2_wrap_id0(iddum, mdc);
            const int32_t b = is * mdc + id;
            real z0 = real(0.0f), z1 = real(0.0f);
            phys::ssurf_ext_bin(ss, frf, ac2_pt[b], imatra[b], imatda[b], z0, z1);
          }
        }
      }
    }
  }
  lane.barrier();
}

// =========================================================================================================
// Phase 4: SOURCE part 2 — WIND (SWIND0, WNDPAR, SWIND3/4/5, ST6 DBYB+FILSIN) + SWCAP (1..5,7,8) + SSWELL
// =========================================================================================================
template <bool kMutants, class Lane>
SWG_S2_NOINLINE void s2_phase_src_wind_wcap(const S2DeviceViews* vp, S2SweepArgs sa, int32_t ix1,
                                            int32_t iy1, int32_t slot_id, Lane lane) {
  using namespace math::detail;
  const S2DeviceViews& v = *vp;
  const S2Params& p = v.p;
  const S2WsLayout& ws = v.ws;
  real* const wr = v.slots_r + static_cast<int64_t>(slot_id) * ws.total_reals;
  int32_t* const wi = v.slots_i32 + static_cast<int64_t>(slot_id) * ws.total_i32;
  int32_t* const meta = wi + ws.i_meta;
  if (meta[kS2I_EarlyExit] != 0 || p.igen == 4) return;

  if (lane.leader()) {
    real* const scal = wr + ws.scal;
    const int32_t* const kc = meta + kS2I_Kcgrd0;
    const int32_t k1 = kc[0];
    const int32_t mdc = p.mdc;
    const int32_t msc = p.msc;
    const int32_t nb = p.nb;
    const int32_t isstop = meta[kS2I_Isstop];
    const int32_t* const idcmin = wi + ws.i_idcmin;
    const int32_t* const idcmax = wi + ws.i_idcmax;
    const int32_t idwmin = meta[kS2I_Idwmin];
    const int32_t idwmax = meta[kS2I_Idwmax];
    const real* const ac2_pt = v.ac2 + static_cast<int64_t>(k1 - 1) * nb;
    const real* const dep2 = s2_col_c(v.compda, p.mcgrd, p.jdp2);
    const real dep = dep2[k1 - 1];
    const real* const kw1 = wr + ws.kwave;
    const real* const cg1 = wr + ws.cgo;
    const real* const ecos = v.spcdir + mdc;
    const real* const esin = v.spcdir + 2 * mdc;
    real* const imatra = wr + ws.imatra;
    real* const imatda = wr + ws.imatda;
    real* const g0 = p.ladds ? s2_ad_plane(wr, ws, nb, 16) : nullptr;
    real* const g1 = p.ladds ? s2_ad_plane(wr, ws, nb, 17) : nullptr;
    real* const d0_wc = p.ladds ? s2_ad_plane(wr, ws, nb, 0) : nullptr;
    real* const d1_wc = p.ladds ? s2_ad_plane(wr, ws, nb, 8) : nullptr;
    real* const d1_sw = p.ladds ? s2_ad_plane(wr, ws, nb, 11) : nullptr;

    const real wind10 = scal[kS2S_Wind10];
    const real ctw = scal[kS2S_Ctw];
    const real stw = scal[kS2S_Stw];
    real ufric = scal[kS2S_Ufric];
    const real aiceloc = scal[kS2S_Aiceloc];

    // Linear wind growth SWIND0 / SWIND0_NRL (swancom1.ftn:7412-7441)
    if (sa.iwind_eff >= 3 && p.pwind[30] > real(1.0e-20f)) {
      if (sa.iwind_eff != 8) {
        phys::WindExtConst wc = p.wind_ext;
        wc.iwind = sa.iwind_eff;
        if constexpr (kMutants) {
          if (p.mutant == kS2MutWindExt) wc.mutant = phys::kWindMutSwind0Filter;
        }
        phys::swind0_point<math::Strict, kMutants>(
            wc, mdc, isstop, idcmin, idcmax, idwmin, idwmax, v.spcsig, ecos, esin, ctw, stw,
            ufric, aiceloc, imatra, g0);
      } else if (v.memsina) {
        real* const mema = v.memsina + static_cast<int64_t>(k1 - 1) * nb;
        if (s2_first_visit(sa.swpdir, ix1, iy1, p.mxc, false)) {
          phys::st6_swind0_nrl<math::Strict>(p.st6, mdc, msc, idwmin, idwmax, v.spcsig, ecos, esin,
                                             kw1, ctw, stw, ufric, mema);
        }
        phys::st6_filsin(p.st6, mdc, isstop, idcmin, idcmax, idwmin, idwmax, mema, aiceloc, imatra, g0);
      }
    }

    // Main wind growth (swancom1.ftn:7443-7501)
    if (sa.iwind_eff == 1 || sa.iwind_eff == 2) {
      phys::WindExtConst wc = p.wind_ext;
      wc.iwind = sa.iwind_eff;
      if constexpr (kMutants) {
        if (p.mutant == kS2MutWindExt) wc.mutant = phys::kWindMutWndparAlpm;
      }
      auto ac2_at = [&](int32_t id0, int32_t is0) -> real { return ac2_pt[is0 * mdc + id0]; };
      const phys::WndparExtState st = phys::wndpar_ext_prepare<math::Strict, kMutants>(
          wc, mdc, msc, ac2_at, v.spcsig, idwmin, idwmax, dep, wind10, aiceloc);
      real* const alimw_buf = (ws.alimw >= 0) ? (wr + ws.alimw) : nullptr;
      real* const groww_buf = (ws.groww >= 0) ? (wr + ws.groww) : nullptr;
      if (alimw_buf && groww_buf) {
        for (int32_t bi = 0; bi < nb; ++bi) {
          alimw_buf[bi] = real(0.0f);
          groww_buf[bi] = real(0.0f);
        }
      }
      for (int32_t is = 0; is < isstop; ++is) {
        const real sigma = v.spcsig[is];
        const real k = kw1[is];
        const real cg = cg1[is];
        const real k3 = mul_f(mul_f(k, k), k);
        const real temp1 = div_f(st.alpm, mul_f(mul_f(real(2.0f), k3), cg));
        const real arg2 = s2_min(real(2.0f), div_f(st.sigpkd, sigma));
        const real a2 = mul_f(arg2, arg2);
        const real temp2 = math::strict::expf(mul_f(div_f(real(-5.0f), real(4.0f)), mul_f(a2, a2)));
        const real alim1d = div_f(mul_f(temp1, temp2), sigma);
        for (int32_t iddum = idcmin[is]; iddum <= idcmax[is]; ++iddum) {
          const int32_t id0 = s2_wrap_id0(iddum, mdc);
          const int32_t b = is * mdc + id0;
          const bool in_ws = phys::detail::wext_anywnd(id0, idwmin, idwmax, mdc);
          if (alimw_buf && groww_buf && in_ws) {
            const real cosdif = add_f(mul_f(ecos[id0], ctw), mul_f(esin[id0], stw));
            real dirdis;
            if (sa.iter == 1 && wc.igen == 3) {
              dirdis = mul_f(real(0.434917f), math::strict::powf(s2_max(real(0.0f), cosdif), real(0.6f)));
            } else {
              dirdis = mul_f(div_f(real(2.0f), wc.pi), mul_f(cosdif, cosdif));
            }
            const real aw = mul_f(alim1d, dirdis);
            alimw_buf[b] = aw;
            groww_buf[b] = (ac2_pt[b] <= aw) ? real(1.0f) : real(0.0f);
          }
          const phys::WndparExtBin wb = phys::wndpar_ext_bin<math::Strict>(
              wc, st, sa.iter, in_ws, ac2_pt[b], ecos[id0], esin[id0], ctw, stw, sigma, k, cg,
              wind10, aiceloc);
          imatra[b] = add_f(imatra[b], wb.exp_term);
          imatda[b] = add_f(imatda[b], wb.imp_term);
          if (g0) g0[b] = add_f(g0[b], wb.exp_term);
          if (g1) g1[b] = sub_f(g1[b], wb.imp_term);
        }
      }
    } else if (sa.iwind_eff == 3) {
      phys::WindExtConst wc = p.wind_ext;
      wc.iwind = 3;
      if constexpr (kMutants) {
        if (p.mutant == kS2MutWindExt) wc.mutant = phys::kWindMutSwind3Factor;
      }
      phys::swind3_point<kMutants>(
          wc, mdc, isstop, idcmin, idcmax, idwmin, idwmax, ac2_pt, v.spcsig, ecos, esin, kw1,
          ctw, stw, ufric, aiceloc, imatra, g0);
    } else if (sa.iwind_eff == 4) {
      phys::WindExtConst wc = p.wind_ext;
      wc.iwind = 4;
      if constexpr (kMutants) {
        if (p.mutant == kS2MutWindExt) wc.mutant = phys::kWindMutSwind4Zalp;
      }
      real* const ustar_col = s2_col(v.compda, p.mcgrd, p.justar);
      real* const zelen_col = s2_col(v.compda, p.mcgrd, p.jzel);
      real* const tauwv_col = s2_col(v.compda, p.mcgrd, p.jtauw);
      real ustar_io = ustar_col ? ustar_col[k1 - 1] : ufric;
      real zelen_io = zelen_col ? zelen_col[k1 - 1] : real(0.0f);
      real tauwv_io = tauwv_col ? tauwv_col[k1 - 1] : real(0.0f);
      phys::Swind4State s4{};
      phys::swind4_point<math::Strict, kMutants>(
          wc, mdc, msc, isstop, idcmin, idcmax, idwmin, idwmax, p.nstatc, p.it, p.icond, sa.iter,
          ac2_pt, v.spcsig, ecos, esin, kw1, wind10, ctw, stw, ufric, aiceloc,
          ustar_io, zelen_io, tauwv_io, imatra, g0, &s4);
      if (ustar_col) ustar_col[k1 - 1] = ustar_io;
      if (zelen_col) zelen_col[k1 - 1] = zelen_io;
      if (tauwv_col) tauwv_col[k1 - 1] = tauwv_io;
      ufric = s4.ufric;
      scal[kS2S_Ufric] = ufric;
    } else if (sa.iwind_eff == 5) {
      phys::WindExtConst wc = p.wind_ext;
      wc.iwind = 5;
      wc.iwcap = sa.iwcap_eff;
      if constexpr (kMutants) {
        if (p.mutant == kS2MutWindExt) wc.mutant = phys::kWindMutSwind5Cof1;
      }
      phys::swind5_ext_point<kMutants>(
          wc, mdc, isstop, idcmin, idcmax, idwmin, idwmax, ac2_pt, v.spcsig, ecos, esin, kw1,
          ctw, stw, ufric, aiceloc, imatra, g0);
    } else if (sa.iwind_eff == 8 && v.memsinb) {
      phys::St6Const stc = p.st6;
      if constexpr (kMutants) {
        if (p.mutant == kS2MutWindExt) stc.mutant = phys::kSt6MutDbybGdonel;
      }
      real* const memb = v.memsinb + static_cast<int64_t>(k1 - 1) * nb;
      const real* const mema = v.memsina ? (v.memsina + static_cast<int64_t>(k1 - 1) * nb) : nullptr;
      if (s2_first_visit(sa.swpdir, ix1, iy1, p.mxc, false)) {
        real* const zelen_col = s2_col(v.compda, p.mcgrd, p.jzel);
        real ze_tmp = zelen_col ? zelen_col[k1 - 1] : real(0.0f);
        const uint32_t sev = phys::st6_swind_dbyb<math::Strict, kMutants>(
            stc, mdc, msc, idwmin, idwmax, ac2_pt, v.spcsig, ecos, esin, kw1, cg1, mema,
            wind10, ctw, stw, ufric, wr + ws.nl_scratch, memb, &ze_tmp);
        if (zelen_col) zelen_col[k1 - 1] = ze_tmp;
        if (sev & phys::kSt6EvLfactorNanTau) s2_count_add(v.counters, kS2CntSt6Err, 1ull);
      }
      phys::st6_filsin(stc, mdc, isstop, idcmin, idcmax, idwmin, idwmax, memb, aiceloc, imatra, g0);
    }

    // Whitecapping SWCAP (IWCAP = 1..5, 7, 8) + ST6 SSWELL (swancom1.ftn:7507-7542)
    if (sa.iwcap_eff >= 1) {
      if (sa.iwcap_eff == 1 || sa.iwcap_eff == 2 || sa.iwcap_eff == 7) {
        phys::WcapExtConst wc = p.wcap_ext;
        wc.iwcap = sa.iwcap_eff;
        if constexpr (kMutants) {
          if (p.mutant == kS2MutWcapExt) {
            wc.mutant = (sa.iwcap_eff == 7) ? phys::kWcapMutWesthFbr : phys::kWcapMutKomenN2;
          }
        }
        phys::WcapExtMoments wm{};
        wm.etot = scal[kS2S_Etot];
        wm.etot2 = scal[kS2S_Etot2];
        wm.etot4 = scal[kS2S_Etot4];
        wm.actot = scal[kS2S_Actot];
        wm.edrktot = scal[kS2S_Edrktot];
        wm.km_wam = scal[kS2S_KmWam];
        wm.sigm_10 = scal[kS2S_Sigm10];
        phys::swcap_ext_point<math::Strict, kMutants>(
            wc, wm, mdc, isstop, idcmin, idcmax, ac2_pt, v.spcsig, kw1, cg1, ufric,
            (p.icur == 1 && p.iwccur == 1) ? (wr + ws.cas1) : nullptr, imatda, d1_wc);
      } else if (sa.iwcap_eff == 3 || sa.iwcap_eff == 4 || sa.iwcap_eff == 5) {
        phys::WcapExt2Const wc2 = p.wcap_ext2;
        wc2.iwcap = sa.iwcap_eff;
        if constexpr (kMutants) {
          if (p.mutant == kS2MutWcapExt) {
            wc2.mutant = (sa.iwcap_eff == 3) ? phys::kWcap2MutLhExp : phys::kWcap2MutBjDropImpl;
          }
        }
        phys::WcapExt2Moments wm2{};
        wm2.etot = scal[kS2S_Etot];
        wm2.etot2 = scal[kS2S_Etot2];
        wm2.etot4 = scal[kS2S_Etot4];
        wm2.actot = scal[kS2S_Actot];
        wm2.edrktot = scal[kS2S_Edrktot];
        wm2.km_wam = scal[kS2S_KmWam];
        wm2.km01 = scal[kS2S_Km01];
        wm2.sigm_10 = scal[kS2S_Sigm10];
        wm2.sigm01 = scal[kS2S_Sigm01];
        phys::swcap_ext2_point<math::Strict, kMutants>(
            wc2, wm2, mdc, isstop, idcmin, idcmax, ac2_pt, v.spcsig, kw1, imatra, imatda, d0_wc, d1_wc);
      } else if (sa.iwcap_eff == 8) {
        phys::St6Const stc = p.st6;
        if constexpr (kMutants) {
          if (p.mutant == kS2MutWcapExt) stc.mutant = phys::kSt6MutSwcap8DropT2;
        }
        phys::st6_swcap8<math::Strict, kMutants>(
            stc, mdc, msc, isstop, idcmin, idcmax, ac2_pt, v.spcsig, kw1, cg1,
            scal[kS2S_Etot], scal[kS2S_Etot2], scal[kS2S_Etot4], scal[kS2S_Actot], scal[kS2S_Edrktot],
            wr + ws.nl_scratch, imatda, d1_wc);
        const real urms = v.urmstop ? v.urmstop[k1 - 1] : scal[kS2S_Urmstop];
        if (stc.swell_model == phys::kSt6SwellZieger || stc.zieger) {
          phys::st6_sswell_zieger<kMutants>(
              stc, mdc, msc, isstop, idcmin, idcmax, ac2_pt, v.spcsig, kw1, cg1,
              wr + ws.nl_scratch, imatda, d1_sw);
        } else if (stc.swell_model == phys::kSt6SwellRogers) {
          phys::st6_sswell_rogers<kMutants>(
              stc, mdc, isstop, idcmin, idcmax, v.spcsig, kw1, scal[kS2S_Etot], urms, imatda, d1_sw);
        } else if (stc.swell_model == phys::kSt6SwellArdhuin) {
          phys::st6_sswell_ardhuin<kMutants>(
              stc, mdc, isstop, idcmin, idcmax, v.spcsig, ecos, esin, kw1, scal[kS2S_Etot], urms,
              ctw, stw, ufric, imatda, d1_sw);
        }
      }
    }
  }
  lane.barrier();
}

// =========================================================================================================
template <class Lane>
struct S2XnlLaneAdapter {
  Lane lane;
  SWG_FN int32_t begin() const { return lane.lane_id(); }
  SWG_FN int32_t stride() const { return lane.lane_count(); }
  SWG_FN void barrier() const { lane.barrier(); }
};

// =========================================================================================================
// Phase 5a: TRIADS (ITRIAD = 1, 2, 3, 5, 11; SWAN 41.51 swancom1.ftn:7548-7588)
// =========================================================================================================
template <bool kMutants, class Lane>
SWG_FN void s2_phase_src_triad(const S2DeviceViews* vp, S2SweepArgs sa, int32_t, int32_t,
                               int32_t slot_id, Lane lane) {
  const S2DeviceViews& v = *vp;
  const S2Params& p = v.p;
  if (p.igen == 4 || p.itriad <= 0 || !(p.icur == 0 || sa.iter > 1)) return;
  const S2WsLayout& ws = v.ws;
  real* const wr = v.slots_r + static_cast<int64_t>(slot_id) * ws.total_reals;
  int32_t* const wi = v.slots_i32 + static_cast<int64_t>(slot_id) * ws.total_i32;
  int32_t* const meta = wi + ws.i_meta;
  if (meta[kS2I_EarlyExit] != 0) return;

  real* const scal = wr + ws.scal;
  const int32_t k1 = meta[kS2I_Kcgrd0];
  const int32_t mdc = p.mdc;
  const int32_t msc = p.msc;
  const int32_t nb = p.nb;
  const int32_t isstop = meta[kS2I_Isstop];
  const int32_t iddlow = meta[kS2I_Iddlow];
  const int32_t iddtop = meta[kS2I_Iddtop];
  const int32_t* const idcmin = wi + ws.i_idcmin;
  const int32_t* const idcmax = wi + ws.i_idcmax;
  const real* const ac2_pt = v.ac2 + static_cast<int64_t>(k1 - 1) * nb;
  const real* const dep2 = s2_col_c(v.compda, p.mcgrd, p.jdp2);
  const real dep = dep2[k1 - 1];
  const real* const kw1 = wr + ws.kwave;
  const real* const cg1 = wr + ws.cgo;
  real* const imatra = wr + ws.imatra;
  real* const imatda = wr + ws.imatda;
  real* const r0_t = p.ladds ? s2_ad_plane(wr, ws, nb, 19) : nullptr;
  real* const r1_t = p.ladds ? s2_ad_plane(wr, ws, nb, 23) : nullptr;
  const real urs = scal[kS2S_Ursell];
  const real biph = scal[kS2S_Biphas];
  const real smebrk = scal[kS2S_Sigm01];

  auto ac2_at = [&](int32_t id0, int32_t is0) -> real { return ac2_pt[is0 * mdc + id0]; };

  if (p.itriad == 1 && v.qtl2 && ws.tri_buf >= 0) {
    TriadConst tc = p.triad;
    if constexpr (kMutants) {
      if (p.mutant == kS2MutTriadBiph) tc.mutant = 3;
    }
    const real* const qtl2 = v.qtl2 + static_cast<int64_t>(k1 - 1) * p.qtl2_len;
    LtaPrepared prep{};
    lta_prepare<kMutants>(lane, tc, mdc, msc, ac2_at, v.spcsig, qtl2, smebrk, urs, biph,
                          iddlow, iddtop, wr + ws.tri_buf, wr + ws.nl_scratch, &prep);
    if (prep.active) {
      if (lane.leader()) {
        if (r0_t && r1_t) {
          for (int32_t is = 0; is < isstop; ++is) {
            for (int32_t iddum = idcmin[is]; iddum <= idcmax[is]; ++iddum) {
              const int32_t id = s2_wrap_id0(iddum, mdc);
              const int32_t b = is * mdc + id;
              lta_bin(tc, prep, mdc, id, is, v.spcsig[is], cg1[is], ac2_pt[b],
                      imatra[b], imatda[b], r0_t[b], r1_t[b]);
            }
          }
        } else {
          for (int32_t is = 0; is < isstop; ++is) {
            for (int32_t iddum = idcmin[is]; iddum <= idcmax[is]; ++iddum) {
              const int32_t id = s2_wrap_id0(iddum, mdc);
              const int32_t b = is * mdc + id;
              real z0 = real(0.0f), z1 = real(0.0f);
              lta_bin(tc, prep, mdc, id, is, v.spcsig[is], cg1[is], ac2_pt[b],
                      imatra[b], imatda[b], z0, z1);
            }
          }
        }
      }
      lane.barrier();
    }
  } else if (p.itriad == 5 && v.qtl2 && v.qtl1 && ws.tri_buf >= 0) {
    TriadConst tc = p.triad;
    if constexpr (kMutants) {
      if (p.mutant == kS2MutTriadBiph) tc.mutant = 2;
    }
    const real* const qtl2 = v.qtl2 + static_cast<int64_t>(k1 - 1) * p.qtl2_len;
    DctaPrepared prep{};
    dcta_prepare_with_qtl2<kMutants>(lane, tc, mdc, msc, ac2_at, v.spcsig, v.qtl1, qtl2,
                                     smebrk, urs, biph, dep, iddlow, iddtop,
                                     wr + ws.tri_buf, &prep);
    if (prep.active) {
      if (lane.leader()) {
        if (r0_t && r1_t) {
          for (int32_t is = 0; is < isstop; ++is) {
            for (int32_t iddum = idcmin[is]; iddum <= idcmax[is]; ++iddum) {
              const int32_t id = s2_wrap_id0(iddum, mdc);
              const int32_t b = is * mdc + id;
              dcta_bin(prep, mdc, id, is, cg1[is], ac2_pt[b],
                       imatra[b], imatda[b], r0_t[b], r1_t[b]);
            }
          }
        } else {
          for (int32_t is = 0; is < isstop; ++is) {
            for (int32_t iddum = idcmin[is]; iddum <= idcmax[is]; ++iddum) {
              const int32_t id = s2_wrap_id0(iddum, mdc);
              const int32_t b = is * mdc + id;
              real z0 = real(0.0f), z1 = real(0.0f);
              dcta_bin(prep, mdc, id, is, cg1[is], ac2_pt[b],
                       imatra[b], imatda[b], z0, z1);
            }
          }
        }
      }
      lane.barrier();
    }
  } else if ((p.itriad == 2 || p.itriad == 3) && v.qtl1 && v.qtl1_is3 && ws.qtl2_pt >= 0) {
    phys::SpbConst sc = p.spb;
    if constexpr (kMutants) {
      if (p.mutant == kS2MutTriadBiph) sc.mutant = phys::kNlExtMutSpbCdifScale;
    }
    if (lane.leader()) {
      phys::spb_build_qtri2_point<math::Strict, kMutants>(sc, msc, v.spcsig, kw1, cg1, dep, wr + ws.qtl2_pt);
    }
    lane.barrier();
    phys::swftim_point<Lane, kMutants>(
        lane, sc, mdc, msc, ac2_pt, v.spcsig, v.qtl1, v.qtl1_is3, wr + ws.qtl2_pt,
        urs, biph, iddlow, iddtop, isstop, idcmin, idcmax, wr + ws.nl_scratch,
        imatra, imatda, r0_t, r1_t);
  } else if (p.itriad == 11 && ws.qtl2_pt >= 0) {
    if (lane.leader()) {
      phys::Lta11Const lc = p.lta11;
      if constexpr (kMutants) {
        if (p.mutant == kS2MutTriadBiph) lc.mutant = phys::kSbotExtMutLta11ExtraCg;
      }
      phys::lta11_build_qtri2_point(lc, msc, v.spcsig, kw1, cg1, dep, wr + ws.qtl2_pt);
      phys::lta11_point<kMutants>(
          lc, mdc, msc, ac2_pt, v.spcsig, cg1, wr + ws.qtl2_pt, smebrk, urs, biph,
          iddlow, iddtop, isstop, idcmin, idcmax, wr + ws.nl_scratch, imatra, imatda, r0_t, r1_t);
    }
    lane.barrier();
  }
}

// =========================================================================================================
// Phase 5b: DIA QUADRUPLETS (IQUAD = 1, 2, 3; SWAN 41.51 swancom1.ftn:7594-7666)
// =========================================================================================================
template <bool kMutants, class Lane>
SWG_FN void s2_phase_src_quad_dia(const S2DeviceViews* vp, S2SweepArgs sa, int32_t ix1, int32_t iy1,
                                  int32_t slot_id, Lane lane) {
  const S2DeviceViews& v = *vp;
  const S2Params& p = v.p;
  if (p.igen == 4 || !(sa.iquad_eff == 1 || sa.iquad_eff == 2 || sa.iquad_eff == 3)) return;
  const S2WsLayout& ws = v.ws;
  real* const wr = v.slots_r + static_cast<int64_t>(slot_id) * ws.total_reals;
  int32_t* const wi = v.slots_i32 + static_cast<int64_t>(slot_id) * ws.total_i32;
  int32_t* const meta = wi + ws.i_meta;
  if (meta[kS2I_EarlyExit] != 0) return;

  real* const scal = wr + ws.scal;
  if (!snl2_ursell_active(scal[kS2S_Ursell], p.triad.ptriad[2])) return;
  const int32_t k1 = meta[kS2I_Kcgrd0];
  const int32_t mdc = p.mdc;
  const int32_t msc = p.msc;
  const int32_t nb = p.nb;
  const int32_t isstop = meta[kS2I_Isstop];
  const int32_t iddlow = meta[kS2I_Iddlow];
  const int32_t iddtop = meta[kS2I_Iddtop];
  const int32_t* const idcmin = wi + ws.i_idcmin;
  const int32_t* const idcmax = wi + ws.i_idcmax;
  const real* const ac2_pt = v.ac2 + static_cast<int64_t>(k1 - 1) * nb;
  const real* const dep2 = s2_col_c(v.compda, p.mcgrd, p.jdp2);
  const real dep = dep2[k1 - 1];
  const real kmespc = scal[kS2S_KmWam];
  real* const imatra = wr + ws.imatra;
  real* const imatda = wr + ws.imatda;
  real* const r0_q = p.ladds ? s2_ad_plane(wr, ws, nb, 18) : nullptr;
  real* const r1_q = p.ladds ? s2_ad_plane(wr, ws, nb, 22) : nullptr;
  auto ac2_at = [&](int32_t id0, int32_t is0) -> real { return ac2_pt[is0 * mdc + id0]; };

  if (sa.iquad_eff == 1 && v.af11) {
    phys::DiaExtConst dq = p.dia_ext;
    if constexpr (kMutants) {
      if (p.mutant == kS2MutNlQuad) dq.mutant = phys::kNlExtMutSnl1DropDsnl;
    }
    phys::snl1_point<Lane, kMutants>(
        lane, dq, mdc, msc, ac2_pt, v.spcsig, v.af11, dep, kmespc, iddlow, iddtop, isstop,
        idcmin, idcmax, wr + ws.nl_scratch, imatra, imatda, r0_q, r1_q);
  } else if (sa.iquad_eff == 2 && v.af11) {
    Snl2Const sq = p.snl2;
    if constexpr (kMutants) {
      if (p.mutant == kS2MutNlQuad) sq.mutant = 1;
    }
    Snl2Prepared prep{};
    const uint32_t qev = snl2_prepare_compact<kMutants>(
        lane, sq, mdc, msc, ac2_at, v.spcsig, v.af11, dep, kmespc, iddlow, iddtop,
        wr + ws.nl_scratch, &prep);
    if (qev & kNlEvUncovered) {
      // Full-sector / PERCIR SWSNL2 (SWAN 41.51 swancom4.ftn:1415-1545; reached under OPTG=3/ICUR=1)
      using namespace math::detail;
      const int32_t mx = (sq.idm1 > sq.idp1) ? sq.idm1 : sq.idp1;
      const int32_t idlow = iddlow - mx;
      const int32_t idhgh = iddtop + mx;
      const bool percir = (iddlow == 1 && iddtop == mdc);
      const int32_t iiid = percir ? 0 : mx;
      const int32_t idclow = percir ? 1 : idlow;
      const int32_t idchgh = percir ? mdc : idhgh;
      const int32_t ue_c0 = idlow - iiid;
      const int32_t ue_w = (idhgh + iiid) - ue_c0 + 1;
      const int32_t ue_rows = sq.ishgh - sq.islow + 1;
      const int32_t s_max = (sq.isp1 > -sq.ism1) ? sq.isp1 : -sq.ism1;
      const int32_t sa_row0 = 1 - s_max;
      const int32_t sa_rows = sq.ischg - sa_row0 + 1;
      const int32_t sa_c0 = idlow;
      const int32_t sa_w = idhgh - idlow + 1;
      if (sq.islow < sq.msc4mi || sq.ishgh > sq.msc4ma || idlow < sq.mdc4mi || idhgh > sq.mdc4ma ||
          ue_w <= 0 || sa_w <= 0 || ue_w > mdc + 4 * mx + 1 || sa_w > mdc + 2 * mx + 1 || sa_row0 < sq.islow) {
        if (lane.leader()) s2_count_add(v.counters, kS2CntUncovered, 1ull);
      } else {
        real* const ue = wr + ws.nl_scratch;
        real* const sa1 = ue + static_cast<int64_t>(ue_rows) * ue_w;
        real* const sa2 = sa1 + static_cast<int64_t>(sa_rows) * sa_w;
        const int32_t islow = sq.islow;
        const int32_t ishgh = sq.ishgh;
        const real x = s2_max(mul_f(mul_f(real(0.75f), dep), kmespc), real(0.5f));
        const real x2 = s2_max(mul_f(sq.snlcs3, x), real(-1.0e15f));
        const real cons = mul_f(
            sq.snlc1,
            add_f(real(1.0f),
                  mul_f(mul_f(div_f(sq.snlcs1, x), sub_f(real(1.0f), mul_f(sq.snlcs2, x))),
                        math::strict::expf(x2))));
        const real jacobi = sq.jacobi;
        const int32_t n1 = (msc - islow + 1) * ue_w;
        lane.for_bins(n1, [&](int32_t i) {
          const int32_t r = i / ue_w;
          const int32_t cc = i - r * ue_w;
          const int32_t is = islow + r;
          real val = real(0.0f);
          if (is >= 1) {
            const int32_t id0 = s2_wrap_id0(ue_c0 + cc, mdc);
            val = mul_f(mul_f(ac2_pt[(is - 1) * mdc + id0], v.spcsig[is - 1]), jacobi);
          }
          ue[static_cast<int64_t>(r) * ue_w + cc] = val;
        });
        lane.barrier();
        lane.for_bins(ue_w, [&](int32_t cc) {
          for (int32_t is = msc + 1; is <= ishgh; ++is) {
            ue[static_cast<int64_t>(is - islow) * ue_w + cc] =
                mul_f(ue[static_cast<int64_t>(is - 1 - islow) * ue_w + cc], sq.fachfr);
          }
        });
        lane.barrier();
        const int32_t idp = (kMutants && sq.mutant == 1) ? -sq.idp : sq.idp;
        const int32_t idp1 = (kMutants && sq.mutant == 1) ? -sq.idp1 : sq.idp1;
        const int32_t nsa = sa_rows * sa_w;
        lane.for_bins(nsa, [&](int32_t i) {
          const int32_t r = i / sa_w;
          const int32_t cc = i - r * sa_w;
          const int32_t is = sa_row0 + r;
          const int32_t id = sa_c0 + cc;
          if (is < sq.isclw || id < idclow || id > idchgh) {
            sa1[static_cast<int64_t>(r) * sa_w + cc] = real(0.0f);
            sa2[static_cast<int64_t>(r) * sa_w + cc] = real(0.0f);
            return;
          }
          auto uat = [&](int32_t r_is, int32_t c_id) -> real {
            return ue[static_cast<int64_t>(r_is - islow) * ue_w + (c_id - ue_c0)];
          };
          const real e00 = uat(is, id);
          const real ep1 = add_f(add_f(add_f(mul_f(sq.awg[0], uat(is + sq.isp1, id + idp1)),
                                             mul_f(sq.awg[1], uat(is + sq.isp1, id + idp))),
                                       mul_f(sq.awg[2], uat(is + sq.isp, id + idp1))),
                                 mul_f(sq.awg[3], uat(is + sq.isp, id + idp)));
          const real em1 = add_f(add_f(add_f(mul_f(sq.awg[4], uat(is + sq.ism1, id - sq.idm1)),
                                             mul_f(sq.awg[5], uat(is + sq.ism1, id - sq.idm))),
                                       mul_f(sq.awg[6], uat(is + sq.ism, id - sq.idm1))),
                                 mul_f(sq.awg[7], uat(is + sq.ism, id - sq.idm)));
          const real ep2 = add_f(add_f(add_f(mul_f(sq.awg[0], uat(is + sq.isp1, id - idp1)),
                                             mul_f(sq.awg[1], uat(is + sq.isp1, id - idp))),
                                       mul_f(sq.awg[2], uat(is + sq.isp, id - idp1))),
                                 mul_f(sq.awg[3], uat(is + sq.isp, id - idp)));
          const real em2 = add_f(add_f(add_f(mul_f(sq.awg[4], uat(is + sq.ism1, id + sq.idm1)),
                                             mul_f(sq.awg[5], uat(is + sq.ism1, id + sq.idm))),
                                       mul_f(sq.awg[6], uat(is + sq.ism, id + sq.idm1))),
                                 mul_f(sq.awg[7], uat(is + sq.ism, id + sq.idm)));
          const real fac = mul_f(mul_f(cons, v.af11[is - sq.msc4mi]), e00);
          const real sa1a = mul_f(mul_f(e00, add_f(mul_f(ep1, sq.dal1), mul_f(em1, sq.dal2))), sq.pquad2);
          const real sa1b = sub_f(sa1a, mul_f(mul_f(mul_f(ep1, em1), sq.dal3), sq.pquad2));
          const real sa2a = mul_f(mul_f(e00, add_f(mul_f(ep2, sq.dal1), mul_f(em2, sq.dal2))), sq.pquad2);
          const real sa2b = sub_f(sa2a, mul_f(mul_f(mul_f(ep2, em2), sq.dal3), sq.pquad2));
          sa1[static_cast<int64_t>(r) * sa_w + cc] = mul_f(fac, sa1b);
          sa2[static_cast<int64_t>(r) * sa_w + cc] = mul_f(fac, sa2b);
        });
        lane.barrier();
        if (percir) {
          const int32_t nfold = (idhgh - mdc) * (sq.ischg - sq.isclw + 1);
          lane.for_bins(nfold, [&](int32_t fi) {
            const int32_t ns_c = sq.ischg - sq.isclw + 1;
            const int32_t id = fi / ns_c + 1;
            const int32_t is = sq.isclw + (fi - (id - 1) * ns_c);
            const int32_t id0 = 1 - id;
            const int64_t row = static_cast<int64_t>(is - sa_row0) * sa_w;
            sa1[row + (mdc + id - sa_c0)] = sa1[row + (id - sa_c0)];
            sa2[row + (mdc + id - sa_c0)] = sa2[row + (id - sa_c0)];
            sa1[row + (id0 - sa_c0)] = sa1[row + (mdc + id0 - sa_c0)];
            sa2[row + (id0 - sa_c0)] = sa2[row + (mdc + id0 - sa_c0)];
          });
          lane.barrier();
        }
        if (lane.leader()) {
          // SWAN 41.51 swancom4.ftn:1393-1400: SA1/SA2(MSC4MI:MSC4MA,MDC4MI:MDC4MA) are zero-initialized;
          // under PERCIR (IDDLOW=1,IDDTOP=MDC) when a row has IDCMIN(IS) < 1, J < IDLOW reads 0.0.
          auto s1at = [&](int32_t r_is, int32_t c_id) -> real {
            if (r_is < sa_row0 || r_is > sq.ischg || c_id < sa_c0 || c_id >= sa_c0 + sa_w) return real(0.0f);
            return sa1[static_cast<int64_t>(r_is - sa_row0) * sa_w + (c_id - sa_c0)];
          };
          auto s2at = [&](int32_t r_is, int32_t c_id) -> real {
            if (r_is < sa_row0 || r_is > sq.ischg || c_id < sa_c0 || c_id >= sa_c0 + sa_w) return real(0.0f);
            return sa2[static_cast<int64_t>(r_is - sa_row0) * sa_w + (c_id - sa_c0)];
          };
          for (int32_t is = 0; is < isstop; ++is) {
            const int32_t i1 = is + 1;
            const real sigpi = mul_f(v.spcsig[is], jacobi);
            for (int32_t j = idcmin[is]; j <= idcmax[is]; ++j) {
              const int32_t id0 = s2_wrap_id0(j, mdc);
              const int32_t b = is * mdc + id0;
              real sfnl = mul_f(real(-2.0f), add_f(s1at(i1, j), s2at(i1, j)));
              sfnl = add_f(sfnl, mul_f(sq.awg[0], add_f(s1at(i1 - sq.isp1, j - idp1), s2at(i1 - sq.isp1, j + idp1))));
              sfnl = add_f(sfnl, mul_f(sq.awg[1], add_f(s1at(i1 - sq.isp1, j - idp),  s2at(i1 - sq.isp1, j + idp))));
              sfnl = add_f(sfnl, mul_f(sq.awg[2], add_f(s1at(i1 - sq.isp,  j - idp1), s2at(i1 - sq.isp,  j + idp1))));
              sfnl = add_f(sfnl, mul_f(sq.awg[3], add_f(s1at(i1 - sq.isp,  j - idp),  s2at(i1 - sq.isp,  j + idp))));
              sfnl = add_f(sfnl, mul_f(sq.awg[4], add_f(s1at(i1 - sq.ism1, j + sq.idm1), s2at(i1 - sq.ism1, j - sq.idm1))));
              sfnl = add_f(sfnl, mul_f(sq.awg[5], add_f(s1at(i1 - sq.ism1, j + sq.idm),  s2at(i1 - sq.ism1, j - sq.idm))));
              sfnl = add_f(sfnl, mul_f(sq.awg[6], add_f(s1at(i1 - sq.ism,  j + sq.idm1), s2at(i1 - sq.ism,  j - sq.idm1))));
              sfnl = add_f(sfnl, mul_f(sq.awg[7], add_f(s1at(i1 - sq.ism,  j + sq.idm),  s2at(i1 - sq.ism,  j - sq.idm))));
              if (sfnl > real(0.0f)) {
                const real qpos = div_f(sfnl, sigpi);
                imatra[b] = add_f(imatra[b], qpos);
                if (r0_q) r0_q[b] = add_f(r0_q[b], qpos);
              } else {
                const real den = s2_max(real(1.0e-18f), mul_f(ac2_pt[b], sigpi));
                const real qneg = div_f(sfnl, den);
                imatda[b] = sub_f(imatda[b], qneg);
                if (r1_q) r1_q[b] = add_f(r1_q[b], qneg);
              }
            }
          }
        }
        lane.barrier();
      }
    } else if (prep.active) {
      if (lane.leader()) {
        if (r0_q && r1_q) {
          for (int32_t is = 0; is < isstop; ++is) {
            for (int32_t iddum = idcmin[is]; iddum <= idcmax[is]; ++iddum) {
              const int32_t id = s2_wrap_id0(iddum, mdc);
              int32_t j_sec = 0;
              if (snl2_sector_j(id, iddlow, iddtop, mdc, &j_sec)) {
                const int32_t b = is * mdc + id;
                snl2_bin(sq, prep, is + 1, j_sec, v.spcsig[is], ac2_pt[b],
                         imatra[b], imatda[b], r0_q[b], r1_q[b]);
              }
            }
          }
        } else {
          for (int32_t is = 0; is < isstop; ++is) {
            for (int32_t iddum = idcmin[is]; iddum <= idcmax[is]; ++iddum) {
              const int32_t id = s2_wrap_id0(iddum, mdc);
              int32_t j_sec = 0;
              if (snl2_sector_j(id, iddlow, iddtop, mdc, &j_sec)) {
                const int32_t b = is * mdc + id;
                real z0 = real(0.0f), z1 = real(0.0f);
                snl2_bin(sq, prep, is + 1, j_sec, v.spcsig[is], ac2_pt[b],
                         imatra[b], imatda[b], z0, z1);
              }
            }
          }
        }
      }
      lane.barrier();
    }
  } else if (sa.iquad_eff == 3 && v.af11 && v.memnl4) {
    phys::DiaExtConst dq = p.dia_ext;
    if constexpr (kMutants) {
      if (p.mutant == kS2MutNlQuad) dq.mutant = phys::kNlExtMutSnl3DropFold;
    }
    real* const mem = v.memnl4 + static_cast<int64_t>(k1 - 1) * nb;
    if (phys::snl3_should_recompute(sa.iter, sa.swpdir, ix1, iy1, p.mxc)) {
      phys::snl3_compute_memnl4<Lane, kMutants>(
          lane, dq, mdc, msc, ac2_at, v.spcsig, v.af11, dep, kmespc, wr + ws.nl_scratch, mem);
    }
    phys::filnl3_point(lane, mdc, isstop, idcmin, idcmax, ac2_pt, mem, imatra, imatda, r0_q, r1_q);
  }
}

// =========================================================================================================
// Phase 5c: MDIA / SWSNL8 QUADRUPLETS (IQUAD = 4, 8; SWAN 41.51 swancom1.ftn:7668-7731)
// =========================================================================================================
template <bool kMutants, class Lane>
SWG_FN void s2_phase_src_quad_mdia8(const S2DeviceViews* vp, S2SweepArgs sa, int32_t ix1, int32_t iy1,
                                    int32_t slot_id, Lane lane) {
  const S2DeviceViews& v = *vp;
  const S2Params& p = v.p;
  if (p.igen == 4 || !(sa.iquad_eff == 4 || sa.iquad_eff == 8)) return;
  const S2WsLayout& ws = v.ws;
  real* const wr = v.slots_r + static_cast<int64_t>(slot_id) * ws.total_reals;
  int32_t* const wi = v.slots_i32 + static_cast<int64_t>(slot_id) * ws.total_i32;
  const int32_t* const meta = wi + ws.i_meta;
  if (meta[kS2I_EarlyExit] != 0) return;

  real* const scal = wr + ws.scal;
  if (!snl2_ursell_active(scal[kS2S_Ursell], p.triad.ptriad[2])) return;
  using XnlLane = S2XnlLaneAdapter<Lane>;
  XnlLane xlane{lane};

  const int32_t k1 = meta[kS2I_Kcgrd0];
  const int32_t mdc = p.mdc;
  const int32_t msc = p.msc;
  const int32_t nb = p.nb;
  const int32_t isstop = meta[kS2I_Isstop];
  const int32_t* const idcmin = wi + ws.i_idcmin;
  const int32_t* const idcmax = wi + ws.i_idcmax;
  const real* const ac2_pt = v.ac2 + static_cast<int64_t>(k1 - 1) * nb;
  const real* const dep2 = s2_col_c(v.compda, p.mcgrd, p.jdp2);
  const real dep = dep2[k1 - 1];
  const real kmespc = scal[kS2S_KmWam];
  real* const imatra = wr + ws.imatra;
  real* const imatda = wr + ws.imatda;
  real* const r0_q = p.ladds ? s2_ad_plane(wr, ws, nb, 18) : nullptr;
  real* const r1_q = p.ladds ? s2_ad_plane(wr, ws, nb, 22) : nullptr;
  if (!v.memnl4 || !v.dia4_comps || !v.dia4_af11_pool) {
    if (lane.leader()) s2_count_add(v.counters, kS2CntXnlErr, 1ull);
    return;
  }
  real* const mem = v.memnl4 + static_cast<int64_t>(k1 - 1) * nb;
  const phys::xnl::Ac2FlatView ac2_at{ac2_pt, mdc};

  if (sa.iquad_eff == 4) {
    if (phys::xnl::dia48_should_recompute(sa.iter, sa.swpdir, ix1, iy1, p.mxc)) {
      if constexpr (kMutants) {
        if (p.mutant == kS2MutNlQuad) {
          const int32_t n_run = (p.mdia > 1) ? (p.mdia - 1) : 1;
          for (int32_t kk = 0; kk < n_run; ++kk) {
            phys::xnl::Dia4Comp q = v.dia4_comps[kk];
            q.mutant = phys::xnl::kXnlMutMdia4BiasCnl4;
            const uint32_t ev = phys::xnl::swsnl4_component<XnlLane, true>(
                xlane, q, kk + 1, mdc, msc, ac2_at, v.spcsig, v.dia4_af11_pool + q.af11_offset,
                dep, kmespc, wr + ws.nl_scratch, mem);
            if ((ev & (phys::xnl::kXnlEvRange4Fail | phys::xnl::kXnlEvUnsupported)) != 0u) {
              if (lane.leader()) s2_count_add(v.counters, kS2CntXnlErr, 1ull);
              return;
            }
          }
        } else {
          const uint32_t ev = phys::xnl::swsnl4_mdia_point<XnlLane, false>(
              xlane, v.dia4_comps, v.dia4_af11_pool, p.mdia, mdc, msc, ac2_at, v.spcsig, dep,
              kmespc, wr + ws.nl_scratch, mem);
          if ((ev & (phys::xnl::kXnlEvRange4Fail | phys::xnl::kXnlEvUnsupported)) != 0u) {
            if (lane.leader()) s2_count_add(v.counters, kS2CntXnlErr, 1ull);
            return;
          }
        }
      } else {
        const uint32_t ev = phys::xnl::swsnl4_mdia_point<XnlLane, false>(
            xlane, v.dia4_comps, v.dia4_af11_pool, p.mdia, mdc, msc, ac2_at, v.spcsig, dep,
            kmespc, wr + ws.nl_scratch, mem);
        if ((ev & (phys::xnl::kXnlEvRange4Fail | phys::xnl::kXnlEvUnsupported)) != 0u) {
          if (lane.leader()) s2_count_add(v.counters, kS2CntXnlErr, 1ull);
          return;
        }
      }
    }
  } else {
    if (phys::xnl::dia48_should_recompute(sa.iter, sa.swpdir, ix1, iy1, p.mxc)) {
      phys::xnl::Dia4Comp q = v.dia4_comps[0];
      if constexpr (kMutants) {
        if (p.mutant == kS2MutNlQuad) q.mutant = phys::xnl::kXnlMutSnl8DropFold;
      }
      const uint32_t ev = phys::xnl::swsnl8_compute_memnl4<XnlLane, kMutants>(
          xlane, q, mdc, msc, ac2_at, v.spcsig, v.dia4_af11_pool + q.af11_offset, dep, kmespc,
          wr + ws.nl_scratch, mem);
      if ((ev & (phys::xnl::kXnlEvRange4Fail | phys::xnl::kXnlEvUnsupported)) != 0u) {
        if (lane.leader()) s2_count_add(v.counters, kS2CntXnlErr, 1ull);
        return;
      }
    }
  }
  phys::xnl::xnl_filnl3_point<XnlLane, false>(xlane, mdc, isstop, idcmin, idcmax, ac2_pt, mem,
                                              imatra, imatda, r0_q, r1_q);
}

// =========================================================================================================
// Phase 5d: EXACT XNL / WRT QUADRUPLETS (IQUAD = 51, 52, 53) — 4 crisp zero-spill sub-stages!
// =========================================================================================================
SWG_FN int32_t s2_xnl_find_table(const S2DeviceViews& v, real dep) {
  using namespace math::detail;
  const phys::xnl::XnlConfig& cfg = v.p.xnl_cfg;
  const real eff_depth = (cfg.iquad == 1 || cfg.iquad == 2) ? cfg.q_maxdepth : dep;
  real s_dep_probe = real(0.0f);
  const int32_t key =
      phys::xnl::xnl_quantize_depth(cfg.iq_disp, eff_depth, cfg.q_dstep, cfg.q_maxdepth, &s_dep_probe);
  for (int32_t t = 0; t < v.xnl_num_tables; ++t) {
    if (v.xnl_tables[t].bq_key != key) continue;
    if (cfg.iq_disp > 1 && s2_abs(sub_f(v.xnl_tables[t].s_depth, s_dep_probe)) > real(0.09f)) continue;
    return t;
  }
  return -1;
}

SWG_FN phys::xnl::XnlSpectralView s2_xnl_point_spec(const S2DeviceViews& v, real* wr, int32_t ti) {
  phys::xnl::XnlSpectralView sp = v.xnl_specs[ti];
  if (v.p.xnl_cfg.iq_disp == 2 && v.ws.xnl_pt_q >= 0) {
    const int32_t msc = v.p.msc;
    const int32_t mdc = v.p.mdc;
    real* const pq = wr + v.ws.xnl_pt_q;
    sp.q_f = pq + 0 * msc;
    sp.q_df = pq + 1 * msc;
    sp.q_sig = pq + 2 * msc;
    sp.q_dsig = pq + 3 * msc;
    sp.q_k = pq + 4 * msc;
    sp.q_dk = pq + 5 * msc;
    sp.q_kpow = pq + 6 * msc;
    sp.q_cg = pq + 7 * msc;
    sp.q_a = pq + 8 * msc;
    sp.q_ad = pq + 8 * msc + mdc;
  }
  return sp;
}

template <class Lane>
SWG_FN void s2_phase_xnl_prep(const S2DeviceViews* vp, S2SweepArgs sa, int32_t ix1, int32_t iy1,
                              int32_t slot_id, Lane lane) {
  using namespace math::detail;
  const S2DeviceViews& v = *vp;
  const S2Params& p = v.p;
  if (p.igen == 4 || !(sa.iquad_eff == 51 || sa.iquad_eff == 52 || sa.iquad_eff == 53)) return;
  if (sa.xnl_hoisted && !sa.xnl_shadow) return;
  const S2WsLayout& ws = v.ws;
  real* const wr = v.slots_r + static_cast<int64_t>(slot_id) * ws.total_reals;
  int32_t* const wi = v.slots_i32 + static_cast<int64_t>(slot_id) * ws.total_i32;
  int32_t* const meta = wi + ws.i_meta;
  if (meta[kS2I_EarlyExit] != 0) return;

  real* const scal = wr + ws.scal;
  if (!snl2_ursell_active(scal[kS2S_Ursell], p.triad.ptriad[2])) {
    if (lane.leader()) meta[kS2I_XnlTabIdx] = -2;  // skip XNL
    lane.barrier();
    return;
  }
  if (!phys::xnl::xnl_config_admissible(p.xnl_cfg) || v.xnl_num_tables <= 0 || !v.memnl4 || ws.xnl_aquad < 0) {
    if (lane.leader()) s2_count_add(v.counters, kS2CntXnlErr, 1ull);
    return;
  }
  if (!phys::xnl::xnl_should_recompute(sa.iter, sa.swpdir, ix1, iy1, p.mxc, p.oned != 0)) {
    if (lane.leader()) meta[kS2I_XnlTabIdx] = -1;  // reuse cached MEMNL4
    lane.barrier();
    return;
  }

  const int32_t k1 = meta[kS2I_Kcgrd0];
  const int32_t mdc = p.mdc;
  const int32_t msc = p.msc;
  const int32_t nb = p.nb;
  const real* const dep2 = s2_col_c(v.compda, p.mcgrd, p.jdp2);
  const real dep = dep2[k1 - 1];
  const phys::xnl::XnlConfig& cfg = p.xnl_cfg;
  const real eff_depth = (cfg.iquad == 1 || cfg.iquad == 2) ? cfg.q_maxdepth : dep;

  if (eff_depth < cfg.q_mindepth) {
    real* const mem = (sa.xnl_hoisted && sa.xnl_shadow && v.xnl_shadow_ref)
                          ? (v.xnl_shadow_ref + static_cast<int64_t>(slot_id) * nb)
                          : (v.memnl4 + static_cast<int64_t>(k1 - 1) * nb);
    lane.for_bins(nb, [&](int32_t bi) { mem[bi] = real(0.0f); });
    if (lane.leader()) meta[kS2I_XnlTabIdx] = (sa.xnl_hoisted && sa.xnl_shadow) ? -3 : -1;
    lane.barrier();
    return;
  }

  if (lane.leader()) {
    const int32_t ti = s2_xnl_find_table(v, dep);
    meta[kS2I_XnlTabIdx] = ti;
    if (ti < 0) {
      s2_count_add(v.counters, kS2CntXnlErr, 1ull);
    } else {
      const real* const ac2_pt = v.ac2 + static_cast<int64_t>(k1 - 1) * nb;
      real* const aquad = wr + ws.xnl_aquad;
      real* const nspec = wr + ws.xnl_nspec;
      real* const cg_sc = wr + ws.xnl_cg;
      phys::xnl::xnl_transpose_swan_to_xnl(ac2_pt, aquad, mdc, msc);
      const phys::xnl::XnlSpectralView sp = s2_xnl_point_spec(v, wr, ti);
      if (cfg.iq_disp == 2 && ws.xnl_pt_q >= 0) {
        real* const pq = wr + ws.xnl_pt_q;
        phys::xnl::XnlSpectralView loc_sp{};
        phys::xnl::xnl_q_init_arrays(cfg, msc, mdc, v.spcsig[0], v.spcsig[msc - 1], eff_depth,
                                     pq + 0 * msc, pq + 1 * msc, pq + 2 * msc, pq + 3 * msc,
                                     pq + 4 * msc, pq + 5 * msc, pq + 6 * msc, pq + 7 * msc,
                                     nullptr, nullptr, pq + 8 * msc, pq + 8 * msc + mdc, &loc_sp);
      }
      real qn_max = real(-1.0e38f);
      for (int32_t ik = 0; ik < msc; ++ik) {
        cg_sc[ik] = phys::xnl::xnl_z_cmpcg(v.spcsig[ik], eff_depth, cfg.q_grav);
        for (int32_t ia = 0; ia < mdc; ++ia) {
          const int32_t b = ia * msc + ik;
          const real nv = mul_f(div_f(aquad[b], sp.q_k[ik]), cg_sc[ik]);
          nspec[b] = nv;
          if (ik == 0 && ia == 0) qn_max = nv;
          else if (nv > qn_max) qn_max = nv;
        }
      }
      scal[kS2S_Fac] = qn_max;
    }
  }
  lane.barrier();
}

template <bool kMutants, class Lane>
SWG_FN void s2_phase_xnl_stage1(const S2DeviceViews* vp, S2SweepArgs sa, int32_t, int32_t,
                                int32_t slot_id, Lane lane) {
  const S2DeviceViews& v = *vp;
  const S2Params& p = v.p;
  if (p.igen == 4 || !(sa.iquad_eff == 51 || sa.iquad_eff == 52 || sa.iquad_eff == 53)) return;
  if (sa.xnl_hoisted && !sa.xnl_shadow) return;
  const S2WsLayout& ws = v.ws;
  real* const wr = v.slots_r + static_cast<int64_t>(slot_id) * ws.total_reals;
  int32_t* const wi = v.slots_i32 + static_cast<int64_t>(slot_id) * ws.total_i32;
  uint8_t* const wu = v.slots_u8 + static_cast<int64_t>(slot_id) * ws.total_u8;
  const int32_t* const meta = wi + ws.i_meta;
  if (meta[kS2I_EarlyExit] != 0) return;
  const int32_t ti = meta[kS2I_XnlTabIdx];
  if (ti < 0) return;

  phys::xnl::XnlConfig cfg = p.xnl_cfg;
  if constexpr (kMutants) {
    if (p.mutant == kS2MutNlQuad) cfg.mutant = phys::xnl::kXnlMutWrtDropSym2;
  }
  const phys::xnl::XnlSpectralView sp = s2_xnl_point_spec(v, wr, ti);
  const phys::xnl::XnlTableView& tab = v.xnl_tables[ti];
  const phys::xnl::XnlPairScheduleView& sch = v.xnl_scheds[ti];
  const real* const nspec = wr + ws.xnl_nspec;
  real* const pair_t13 = wr + ws.xnl_pair_t13;
  real* const pair_d1 = wr + ws.xnl_pair_d1;
  real* const pair_d3 = wr + ws.xnl_pair_d3;
  uint8_t* const pair_act = wu + ws.u_xnl_pair_active;
  const real qn_max = wr[ws.scal + kS2S_Fac];

  lane.for_bins(sch.n_pairs, [&](int32_t pid) {
    uint32_t lev = 0u;
    phys::xnl::xnl_eval_pair_stage1<kMutants>(
        cfg, sp, tab, sch, nspec, qn_max, real(1.0f), pid,
        pair_t13, pair_d1, pair_d3, pair_act, &lev);
  });
  lane.barrier();
}

// ADR-0008 FILNL3-only sweep phase for hoisted XNL (checks generation-tagged XnlMemnl4View).
template <bool kMutants, class Lane>
SWG_FN void s2_phase_xnl_filnl3(const S2DeviceViews* vp, S2SweepArgs sa, int32_t ix1, int32_t iy1,
                                int32_t slot_id, Lane lane) {
  const S2DeviceViews& v = *vp;
  const S2Params& p = v.p;
  if (p.igen == 4 || !(sa.iquad_eff == 51 || sa.iquad_eff == 52 || sa.iquad_eff == 53)) return;
  const S2WsLayout& ws = v.ws;
  real* const wr = v.slots_r + static_cast<int64_t>(slot_id) * ws.total_reals;
  int32_t* const wi = v.slots_i32 + static_cast<int64_t>(slot_id) * ws.total_i32;
  const int32_t* const meta = wi + ws.i_meta;
  if (meta[kS2I_EarlyExit] != 0) return;

  const real* const scal = wr + ws.scal;
  if (!snl2_ursell_active(scal[kS2S_Ursell], p.triad.ptriad[2])) return;

  const int32_t k1 = meta[kS2I_Kcgrd0];
  const int32_t k0 = k1 - 1;
  const int32_t mdc = p.mdc;
  const int32_t nb = p.nb;
  const int32_t isstop = meta[kS2I_Isstop];
  const int32_t* const idcmin = wi + ws.i_idcmin;
  const int32_t* const idcmax = wi + ws.i_idcmax;

  const bool bypass_gen =
      kMutants && (sa.xnl_crown_mutant == phys::xnl::kXnlCrownMutStaleGen);
  const bool view_gen_ok = v.xnl_memnl4_view.active && (v.xnl_memnl4_view.memnl4 != nullptr) &&
                           (v.xnl_memnl4_view.generation == sa.xnl_expected_gen);
  const bool must_be_hoisted =
      phys::xnl::xnl_should_recompute(sa.iter, sa.swpdir, ix1, iy1, p.mxc, p.oned != 0);
  const bool pt_gen_ok =
      (!must_be_hoisted) || (!v.xnl_pt_gen) || (v.xnl_pt_gen[k0] == sa.xnl_expected_gen);
  if (!bypass_gen && (!view_gen_ok || (!sa.xnl_shadow && !pt_gen_ok))) {
    if (lane.leader()) s2_count_add(v.counters, kS2CntXnlErr, 1ull);
    lane.barrier();
    return;
  }

  const real* const mem_base = v.xnl_memnl4_view.memnl4 ? v.xnl_memnl4_view.memnl4 : v.memnl4;
  if (!mem_base) {
    if (lane.leader()) s2_count_add(v.counters, kS2CntXnlErr, 1ull);
    lane.barrier();
    return;
  }

  const real* const ac2_pt = v.ac2 + static_cast<int64_t>(k0) * nb;
  const real* const mem = mem_base + static_cast<int64_t>(k0) * nb;
  real* const imatra = wr + ws.imatra;
  real* const imatda = wr + ws.imatda;
  real* const r0_q = p.ladds ? s2_ad_plane(wr, ws, nb, 18) : nullptr;
  real* const r1_q = p.ladds ? s2_ad_plane(wr, ws, nb, 22) : nullptr;

  using XnlLane = S2XnlLaneAdapter<Lane>;
  XnlLane xlane{lane};
  const int32_t fil_mut = kMutants ? sa.xnl_crown_mutant : phys::xnl::kXnlMutNone;
  phys::xnl::xnl_filnl3_point<XnlLane, kMutants>(xlane, mdc, isstop, idcmin, idcmax, ac2_pt, mem,
                                                 imatra, imatda, r0_q, r1_q, fil_mut);
}

template <bool kMutants, class Lane>
SWG_FN void s2_phase_xnl_stage2_fin(const S2DeviceViews* vp, S2SweepArgs sa, int32_t ix1, int32_t iy1,
                                    int32_t slot_id, Lane lane) {
  using namespace math::detail;
  const S2DeviceViews& v = *vp;
  const S2Params& p = v.p;
  if (p.igen == 4 || !(sa.iquad_eff == 51 || sa.iquad_eff == 52 || sa.iquad_eff == 53)) return;
  if (sa.xnl_hoisted && !sa.xnl_shadow) {
    s2_phase_xnl_filnl3<kMutants>(vp, sa, ix1, iy1, slot_id, lane);
    return;
  }
  const S2WsLayout& ws = v.ws;
  real* const wr = v.slots_r + static_cast<int64_t>(slot_id) * ws.total_reals;
  int32_t* const wi = v.slots_i32 + static_cast<int64_t>(slot_id) * ws.total_i32;
  uint8_t* const wu = v.slots_u8 + static_cast<int64_t>(slot_id) * ws.total_u8;
  const int32_t* const meta = wi + ws.i_meta;
  if (meta[kS2I_EarlyExit] != 0) return;
  const int32_t ti = meta[kS2I_XnlTabIdx];
  if (ti == -2) return;

  const int32_t k1 = meta[kS2I_Kcgrd0];
  const int32_t mdc = p.mdc;
  const int32_t msc = p.msc;
  const int32_t nb = p.nb;
  const int32_t isstop = meta[kS2I_Isstop];
  const int32_t* const idcmin = wi + ws.i_idcmin;
  const int32_t* const idcmax = wi + ws.i_idcmax;
  const real* const ac2_pt = v.ac2 + static_cast<int64_t>(k1 - 1) * nb;
  real* const mem = v.memnl4 + static_cast<int64_t>(k1 - 1) * nb;
  real* const dst_mem = (sa.xnl_hoisted && sa.xnl_shadow && v.xnl_shadow_ref)
                            ? (v.xnl_shadow_ref + static_cast<int64_t>(slot_id) * nb)
                            : mem;
  real* const imatra = wr + ws.imatra;
  real* const imatda = wr + ws.imatda;
  real* const r0_q = p.ladds ? s2_ad_plane(wr, ws, nb, 18) : nullptr;
  real* const r1_q = p.ladds ? s2_ad_plane(wr, ws, nb, 22) : nullptr;

  if (ti >= 0) {
    phys::xnl::XnlConfig cfg = p.xnl_cfg;
    if constexpr (kMutants) {
      if (p.mutant == kS2MutNlQuad) cfg.mutant = phys::xnl::kXnlMutWrtDropSym2;
    }
    const phys::xnl::XnlSpectralView sp = s2_xnl_point_spec(v, wr, ti);
    const phys::xnl::XnlPairScheduleView& sch = v.xnl_scheds[ti];
    const real* const aquad = wr + ws.xnl_aquad;
    real* const xnl_out = wr + ws.xnl_out;
    const real* const cg_sc = wr + ws.xnl_cg;
    real* const dsig_sc = wr + ws.xnl_dsig;
    const real* const pair_t13 = wr + ws.xnl_pair_t13;
    const real* const pair_d1 = wr + ws.xnl_pair_d1;
    const real* const pair_d3 = wr + ws.xnl_pair_d3;
    const uint8_t* const pair_act = wu + ws.u_xnl_pair_active;
    const real* const dep2 = s2_col_c(v.compda, p.mcgrd, p.jdp2);
    const real dep = dep2[k1 - 1];

    lane.for_bins(nb, [&](int32_t bin) {
      phys::xnl::xnl_reduce_bin_stage2<kMutants>(
          cfg, sp, sch, cg_sc, pair_t13, pair_d1, pair_d3, pair_act, bin, xnl_out, nullptr);
    });
    lane.barrier();

    if (lane.leader()) {
      uint32_t fev = 0u;
      if (cfg.iq_tail == 1) {
        phys::xnl::xnl_q_addtail<kMutants>(xnl_out, nullptr, sp.q_sig, msc, mdc, cfg.ff_tail,
                                           cfg.qf_tail, &fev, cfg.mutant);
      }
      if (cfg.iq_dscale == 1) {
        const real q_dfac = phys::xnl::xnl_q_dscale<kMutants>(
            aquad, v.spcsig, v.spcdir, msc, mdc, dep, cfg.q_grav, dsig_sc, &fev, cfg.mutant);
        for (int32_t i = 0; i < nb; ++i) xnl_out[i] = mul_f(xnl_out[i], q_dfac);
      }
      phys::xnl::xnl_transpose_xnl_to_swan(xnl_out, dst_mem, mdc, msc);
    }
    lane.barrier();
  }

  // Validation shadow comparator: bit-compare hoisted MEMNL4 vs live in-sweep SWINTFXNL
  if (sa.xnl_hoisted && sa.xnl_shadow && (ti >= 0 || ti == -3) && v.xnl_shadow_stats && v.xnl_shadow_ref) {
    if (lane.leader()) {
      const real* const ref_mem = v.xnl_shadow_ref + static_cast<int64_t>(slot_id) * nb;
      uint64_t mm = 0ull;
      int32_t first_b = -1;
      uint32_t first_hb = 0u, first_rb = 0u;
      for (int32_t b = 0; b < nb; ++b) {
        const uint32_t hb = math::detail::f32_to_u32(mem[b]);
        const uint32_t rb = math::detail::f32_to_u32(ref_mem[b]);
        if (hb != rb) {
          if (mm == 0ull) {
            first_b = b;
            first_hb = hb;
            first_rb = rb;
          }
          ++mm;
        }
      }
#if defined(__CUDA_ARCH__)
      atomicAdd(reinterpret_cast<unsigned long long*>(&v.xnl_shadow_stats->shadow_bins_checked),
                static_cast<unsigned long long>(nb));
      if (mm > 0ull) {
        const unsigned long long prev = atomicAdd(
            reinterpret_cast<unsigned long long*>(&v.xnl_shadow_stats->shadow_mismatch),
            static_cast<unsigned long long>(mm));
        if (prev == 0ull) {
          v.xnl_shadow_stats->first_mismatch_pt = k1 - 1;
          v.xnl_shadow_stats->first_mismatch_bin = first_b;
          v.xnl_shadow_stats->first_hoist_bits = first_hb;
          v.xnl_shadow_stats->first_ref_bits = first_rb;
        }
      }
#else
      v.xnl_shadow_stats->shadow_bins_checked += static_cast<uint64_t>(nb);
      if (mm > 0ull) {
        if (v.xnl_shadow_stats->shadow_mismatch == 0ull) {
          v.xnl_shadow_stats->first_mismatch_pt = k1 - 1;
          v.xnl_shadow_stats->first_mismatch_bin = first_b;
          v.xnl_shadow_stats->first_hoist_bits = first_hb;
          v.xnl_shadow_stats->first_ref_bits = first_rb;
        }
        v.xnl_shadow_stats->shadow_mismatch += mm;
      }
#endif
    }
    lane.barrier();
    s2_phase_xnl_filnl3<kMutants>(vp, sa, ix1, iy1, slot_id, lane);
    return;
  }

  using XnlLane = S2XnlLaneAdapter<Lane>;
  XnlLane xlane{lane};
  const int32_t fil_mut = kMutants ? sa.xnl_crown_mutant : phys::xnl::kXnlMutNone;
  phys::xnl::xnl_filnl3_point<XnlLane, kMutants>(xlane, mdc, isstop, idcmin, idcmax, ac2_pt, mem,
                                                 imatra, imatda, r0_q, r1_q, fil_mut);
}

// =========================================================================================================
// Phase 5e: BRAGG SCATTERING (IBRAG = 1..4) + OBSTACLE REFLSO (swancom1.ftn:7782-7850)
// =========================================================================================================
template <bool kMutants, class Lane>
SWG_FN void s2_phase_src_brag_obs(const S2DeviceViews* vp, S2SweepArgs sa, int32_t ix1, int32_t iy1,
                                  int32_t slot_id, Lane lane) {
  using namespace math::detail;
  const S2DeviceViews& v = *vp;
  const S2Params& p = v.p;
  if (p.igen == 4 || !((p.ibrag >= 1 && p.ibrag <= 3) || p.numobs > 0)) return;
  const S2WsLayout& ws = v.ws;
  real* const wr = v.slots_r + static_cast<int64_t>(slot_id) * ws.total_reals;
  int32_t* const wi = v.slots_i32 + static_cast<int64_t>(slot_id) * ws.total_i32;
  uint8_t* const wu = v.slots_u8 + static_cast<int64_t>(slot_id) * ws.total_u8;
  const int32_t* const meta = wi + ws.i_meta;
  if (meta[kS2I_EarlyExit] != 0) return;

  const int32_t k1 = meta[kS2I_Kcgrd0];
  const int32_t mdc = p.mdc;
  const int32_t nb = p.nb;
  const int32_t isstop = meta[kS2I_Isstop];
  const int32_t* const idcmin = wi + ws.i_idcmin;
  const int32_t* const idcmax = wi + ws.i_idcmax;
  const real* const ac2_pt = v.ac2 + static_cast<int64_t>(k1 - 1) * nb;
  const real* const dep2 = s2_col_c(v.compda, p.mcgrd, p.jdp2);
  const real dep = dep2[k1 - 1];
  const real* const kw1 = wr + ws.kwave;
  const real* const cg1 = wr + ws.cgo;
  const real* const ecos = v.spcdir + mdc;
  const real* const esin = v.spcdir + 2 * mdc;
  real* const imatra = wr + ws.imatra;
  real* const r0_b = p.ladds ? s2_ad_plane(wr, ws, nb, 20) : nullptr;

  if (p.ibrag >= 1 && p.ibrag <= 3) {
    if (lane.leader()) {
      if (p.ibrag == 1 && v.fbdxy) {
        const real* const fbd_pt = v.fbdxy + static_cast<int64_t>(k1 - 1) * mdc * mdc * p.msc;
        s2_swbragg12_point<kMutants>(p, isstop, idcmin, idcmax, ac2_pt, dep, kw1, cg1, v.spcsig,
                                     ecos, esin, fbd_pt, imatra, r0_b);
      } else if (p.ibrag == 2 && ws.fbd >= 0) {
        real* const fbd = wr + ws.fbd;
        s2_swfb_point(p, k1, dep, kw1, ecos, esin, v.fb, fbd);
        s2_swbragg12_point<kMutants>(p, isstop, idcmin, idcmax, ac2_pt, dep, kw1, cg1, v.spcsig,
                                     ecos, esin, fbd, imatra, r0_b);
      } else if (p.ibrag == 3 && v.membrg && ws.fbd >= 0) {
        real* const mem = v.membrg + static_cast<int64_t>(k1 - 1) * nb;
        if (s2_first_visit(sa.swpdir, ix1, iy1, p.mxc, false)) {
          real* const fbd = wr + ws.fbd;
          s2_swfb_point(p, k1, dep, kw1, ecos, esin, v.fb, fbd);
          s2_swbragg3_point<kMutants>(p, ac2_pt, dep, kw1, cg1, v.spcsig, ecos, esin, fbd, mem);
        }
        s2_filbrg_point(mdc, isstop, idcmin, idcmax, mem, imatra, r0_b);
      }
    }
    lane.barrier();
  }

  if (p.numobs > 0 && ws.reflso >= 0) {
    const uint8_t* const anybin = wu + ws.u_anybin;
    const real* const reflso = wr + ws.reflso;
    lane.for_bins(nb, [&](int32_t bi) {
      if (anybin[bi] != 0u) imatra[bi] = add_f(imatra[bi], reflso[bi]);
    });
    lane.barrier();
  }
}

// =========================================================================================================
// Phase 6: QCSOURCE (IQCM = 1, 2 / IGEN = 4; swancom1.ftn:3589-3608)
// =========================================================================================================
template <bool kMutants, class Lane>
SWG_S2_NOINLINE void s2_phase_qcm(const S2DeviceViews* vp, S2SweepArgs sa, int32_t ix1, int32_t iy1,
                                  int32_t slot_id, Lane lane) {
  const S2DeviceViews& v = *vp;
  const S2Params& p = v.p;
  if (p.iqcm <= 0 && p.igen != 4) return;
  const S2WsLayout& ws = v.ws;
  real* const wr = v.slots_r + static_cast<int64_t>(slot_id) * ws.total_reals;
  int32_t* const wi = v.slots_i32 + static_cast<int64_t>(slot_id) * ws.total_i32;
  int32_t* const meta = wi + ws.i_meta;
  if (meta[kS2I_EarlyExit] != 0 || ws.qcm_r_base < 0 || ws.adddis_base < 0 || !v.qcm_slots) return;

  real* const scal = wr + ws.scal;
  const int32_t* const kc = meta + kS2I_Kcgrd0;
  const int32_t k1 = kc[0];
  const int32_t nb = p.nb;

  const phys::qcm::QcmConst& qc = (meta[kS2I_Propsl] == 1) ? v.qcm_p1 : v.qcm_p2;
  S2QcmSlot& qs_slot = v.qcm_slots[slot_id];

  if (lane.leader()) {
    phys::qcm::QcmPoint& qp = qs_slot.pt;
    qp.ix = ix1;
    qp.iy = iy1;
    qp.kcgrd[0] = kc[0];
    qp.kcgrd[1] = kc[1];
    qp.kcgrd[2] = kc[2];
    qp.kcgrd[3] = kc[3];
    qp.kcgrd[4] = kc[4];
    qp.xp = s2_grid_xy(v.xcgrid, p.mxc, ix1, iy1);
    qp.yp = s2_grid_xy(v.ycgrid, p.mxc, ix1, iy1);
    qp.rdx[0] = scal[kS2S_Rdx0];
    qp.rdx[1] = scal[kS2S_Rdx1];
    qp.rdy[0] = scal[kS2S_Rdy0];
    qp.rdy[1] = scal[kS2S_Rdy1];

    phys::qcm::QcmFields& qf = qs_slot.fields;
    qf.ac2 = v.ac2;
    qf.dep2 = s2_col_c(v.compda, p.mcgrd, p.jdp2);
    qf.ux2 = s2_col_c(v.compda, p.mcgrd, p.jvx2);
    qf.uy2 = s2_col_c(v.compda, p.mcgrd, p.jvy2);
    qf.kwave1 = wr + ws.kwave;
    qf.cgo1 = wr + ws.cgo;
    qf.idcmin = wi + ws.i_idcmin;
    qf.idcmax = wi + ws.i_idcmax;
    qf.isstop = meta[kS2I_Isstop];

    const phys::qcm::QcmWorkSizes qs =
        phys::qcm::qcm_work_sizes(qc.mkxc, qc.mkyc, qc.ncoz, p.msc, qc.mxd, qc.myd,
                                  2 * qc.ncoz * qc.ncoz, 2 * qc.myd * qc.mxd);
    real* qr = wr + ws.qcm_r_base;
    double* const wd = v.slots_f64 + static_cast<int64_t>(slot_id) * ws.total_f64;

    phys::qcm::QcmWork& qwk = qs_slot.wk;
    qwk.w = qr;     qr += s2_align8(qs.w);
    qwk.dwdx = qr;  qr += s2_align8(qs.plane);
    qwk.dwdy = qr;  qr += s2_align8(qs.plane);
    qwk.arr = qr;   qr += s2_align8(qs.plane);
    qwk.sigft = qr; qr += s2_align8(qs.sig);
    qwk.cgft = qr;  qr += s2_align8(qs.sig);
    qwk.uxft = qr;  qr += s2_align8(qs.cplx4);
    qwk.uyft = qr;  qr += s2_align8(qs.cplx4);
    qwk.dz = qr;    qr += s2_align8(qs.dz);
    qwk.disqc = qr; qr += s2_align8(qs.dgrid);
    qwk.wd = qr;    qr += s2_align8(qs.dgrid);
    qwk.scal = qr;
    qwk.cft = (ws.d_qcm_cft >= 0) ? (wd + ws.d_qcm_cft) : nullptr;
    qwk.rft = (ws.d_qcm_rft >= 0) ? (wd + ws.d_qcm_rft) : nullptr;
    qwk.sft = (ws.d_qcm_sft >= 0) ? (wd + ws.d_qcm_sft) : nullptr;
    qwk.wft = (ws.d_qcm_wft >= 0) ? (wd + ws.d_qcm_wft) : nullptr;
    qwk.cfd = (ws.d_qcm_cfd >= 0) ? (wd + ws.d_qcm_cfd) : nullptr;
    qwk.wfd = (ws.d_qcm_wfd >= 0) ? (wd + ws.d_qcm_wfd) : nullptr;

    phys::qcm::QcmSurfIn& qsin = qs_slot.sin;
    qsin.etot = scal[kS2S_Etot];
    qsin.hm = scal[kS2S_Hm];
    qsin.qb = scal[kS2S_Qb];
    qsin.smebrk = scal[kS2S_Sigm01];
    qsin.kteta = scal[kS2S_Kteta];

    phys::qcm::QcmMats& qmt = qs_slot.mats;
    qmt.imatra = wr + ws.imatra;
    qmt.imatda = wr + ws.imatda;
    qmt.dissc0 = s2_ad_plane(wr, ws, nb, 0);
    qmt.dissc1 = s2_ad_plane(wr, ws, nb, 8);
    qmt.mdisp = (p.ladds != 0) ? 8 : 0;
    qmt.genc0 = s2_ad_plane(wr, ws, nb, 16);
    qmt.genc1 = s2_ad_plane(wr, ws, nb, 17);
    qmt.mgenr = (p.ladds != 0) ? 1 : 0;
    qmt.redc0 = s2_ad_plane(wr, ws, nb, 18);
    qmt.redc1 = s2_ad_plane(wr, ws, nb, 22);
    qmt.mreds = (p.ladds != 0) ? 4 : 0;
    qmt.plqcs = nullptr;
    qmt.plwbrk = nullptr;
  }
  lane.barrier();

  real* const memq = v.memqcm ? (v.memqcm + static_cast<int64_t>(k1 - 1) * nb) : nullptr;
  real* const memqb = v.memqcb ? (v.memqcb + static_cast<int64_t>(k1 - 1) * nb) : nullptr;
  real* const db1 = v.disbk1 ? &v.disbk1[k1 - 1] : nullptr;

  const int32_t qst = phys::qcm::qcsource(
      lane, qc, qs_slot.pt, sa.iter, sa.swpdir, qs_slot.fields, qs_slot.sin, qs_slot.mats,
      qs_slot.wk, memq, memqb, db1);
  if (qst != phys::qcm::kQcmOk && lane.leader()) {
    s2_count_add(v.counters, kS2CntQcmErr, 1ull);
  }
  if constexpr (kMutants) {
    if (p.mutant == kS2MutDifObsQcm) {
      real* const imatra = wr + ws.imatra;
      lane.for_bins(nb, [&](int32_t bi) { imatra[bi] = math::detail::mul_f(imatra[bi], real(0.95f)); });
    }
  }
  lane.barrier();
}

// =========================================================================================================
// Phase 7a: ACTION spatial transport (STRSXY / SORDUP / SANDL + NSTATC RDTIM)
// =========================================================================================================
template <bool kMutants, class Lane>
SWG_FN void s2_phase_action_xy(const S2DeviceViews* vp, S2SweepArgs sa, int32_t, int32_t,
                               int32_t slot_id, Lane lane) {
  using namespace math::detail;
  (void)sa;
  const S2DeviceViews& v = *vp;
  const S2Params& p = v.p;
  const S2WsLayout& ws = v.ws;
  real* const wr = v.slots_r + static_cast<int64_t>(slot_id) * ws.total_reals;
  int32_t* const wi = v.slots_i32 + static_cast<int64_t>(slot_id) * ws.total_i32;
  uint8_t* const wu = v.slots_u8 + static_cast<int64_t>(slot_id) * ws.total_u8;
  const int32_t* const meta = wi + ws.i_meta;
  if (meta[kS2I_EarlyExit] != 0) return;

  const real* const scal = wr + ws.scal;
  const int32_t* const kc = meta + kS2I_Kcgrd0;
  const int32_t k1 = kc[0];
  const int32_t mdc = p.mdc;
  const int32_t msc = p.msc;
  const int32_t nb = p.nb;
  const int32_t propsl = meta[kS2I_Propsl];
  const int32_t isstop = meta[kS2I_Isstop];
  const int32_t* const idcmin = wi + ws.i_idcmin;
  const int32_t* const idcmax = wi + ws.i_idcmax;
  uint8_t* const anyblk = wu + ws.u_anyblk;

  real* const imatra = wr + ws.imatra;
  real* const imatda = wr + ws.imatda;
  real* const imatla = wr + ws.imatla;
  real* const imatua = wr + ws.imatua;
  real* const imat5l = wr + ws.imat5l;
  real* const imat6u = wr + ws.imat6u;
  const real* const cax1 = wr + ws.cax1;
  const real* const cay1 = wr + ws.cay1;
  const real* const cgo = wr + ws.cgo;
  const real* const cgo_old = (ws.cgo_old >= 0) ? (wr + ws.cgo_old) : nullptr;
  const real* const ecos = v.spcdir + mdc;
  const real* const esin = v.spcdir + 2 * mdc;
  const real* const ux2 = s2_col_c(v.compda, p.mcgrd, p.jvx2);
  const real* const uy2 = s2_col_c(v.compda, p.mcgrd, p.jvy2);
  const real* const ux1 = s2_col_c(v.compda, p.mcgrd, p.jvx1);
  const real* const uy1 = s2_col_c(v.compda, p.mcgrd, p.jvy1);
  const real* const obredf = (p.numobs > 0 && ws.obredf >= 0) ? (wr + ws.obredf) : nullptr;
  const real rdx0 = scal[kS2S_Rdx0], rdx1 = scal[kS2S_Rdx1];
  const real rdy0 = scal[kS2S_Rdy0], rdy1 = scal[kS2S_Rdy1];
  const real* const own = v.ac2 + static_cast<int64_t>(k1 - 1) * nb;
  real* const t0_1 = p.ladds ? s2_ad_plane(wr, ws, nb, 26) : nullptr;
  real* const t1_1 = p.ladds ? s2_ad_plane(wr, ws, nb, 29) : nullptr;

  auto bin_in_sweep = [&](int32_t id, int32_t is) -> bool {
    if (is >= isstop) return false;
    for (int32_t dd = idcmin[is]; dd <= idcmax[is]; ++dd) {
      if (s2_wrap_id0(dd, mdc) == id) return true;
    }
    return false;
  };

  // Zero off-diagonals + ANYBLK + spatial transport (STRSXY / SORDUP / SANDL) + RDTIM
  lane.for_bins(nb, [&](int32_t bi) {
    imatla[bi] = real(0.0f);
    imatua[bi] = real(0.0f);
    imat5l[bi] = real(0.0f);
    imat6u[bi] = real(0.0f);
    anyblk[bi] = 0u;
    const int32_t is = bi / mdc;
    const int32_t id = bi - is * mdc;
    if (!bin_in_sweep(id, is)) return;

    const real ec = ecos[id];
    const real es = esin[id];
    real fxy1 = real(0.0f), fxy2 = real(0.0f);

    if (propsl == 3) {
      // SANDL (SWAN 41.51 swancom5.ftn:2938-3030, WAVAGE == 0 enforced fail-closed!)
      const int32_t k2 = kc[1], k3 = kc[2], k4 = kc[3], k5 = kc[4];
      const int32_t k6 = kc[5], k7 = kc[6], k8 = kc[7], k9 = kc[8];
      real cx2, cy2, cx3, cy3, cx6, cy6, cx7, cy7, cx8, cy8, cx9, cy9;
      s2_sproxy_vel(p, k2, cgo[1 * msc + is], ec, es, v.difparam, ux2, uy2, cx2, cy2);
      s2_sproxy_vel(p, k3, cgo[2 * msc + is], ec, es, v.difparam, ux2, uy2, cx3, cy3);
      s2_sproxy_vel(p, k6, cgo[5 * msc + is], ec, es, v.difparam, ux2, uy2, cx6, cy6);
      s2_sproxy_vel(p, k7, cgo[6 * msc + is], ec, es, v.difparam, ux2, uy2, cx7, cy7);
      s2_sproxy_vel(p, k8, cgo[7 * msc + is], ec, es, v.difparam, ux2, uy2, cx8, cy8);
      s2_sproxy_vel(p, k9, cgo[8 * msc + is], ec, es, v.difparam, ux2, uy2, cx9, cy9);
      const real* const cgo1 = cgo_old ? cgo_old : cgo;
      const real* const u1x = ux1 ? ux1 : ux2;
      const real* const u1y = uy1 ? uy1 : uy2;
      real cx1_2, cy1_2, cx1_3, cy1_3, cx1_4, cy1_4, cx1_5, cy1_5;
      s2_sproxy_vel(p, k2, cgo1[1 * msc + is], ec, es, v.difparam, u1x, u1y, cx1_2, cy1_2);
      s2_sproxy_vel(p, k3, cgo1[2 * msc + is], ec, es, v.difparam, u1x, u1y, cx1_3, cy1_3);
      s2_sproxy_vel(p, k4, cgo1[3 * msc + is], ec, es, v.difparam, u1x, u1y, cx1_4, cy1_4);
      s2_sproxy_vel(p, k5, cgo1[4 * msc + is], ec, es, v.difparam, u1x, u1y, cx1_5, cy1_5);

      const real a2 = v.ac2[static_cast<int64_t>(k2 - 1) * nb + bi];
      const real a3 = v.ac2[static_cast<int64_t>(k3 - 1) * nb + bi];
      const real a6 = v.ac2[static_cast<int64_t>(k6 - 1) * nb + bi];
      const real a7 = v.ac2[static_cast<int64_t>(k7 - 1) * nb + bi];
      const real a8 = v.ac2[static_cast<int64_t>(k8 - 1) * nb + bi];
      const real a9 = v.ac2[static_cast<int64_t>(k9 - 1) * nb + bi];
      const real* const ac1_src = v.ac1 ? v.ac1 : v.ac2;
      const real b2 = ac1_src[static_cast<int64_t>(k2 - 1) * nb + bi];
      const real b3 = ac1_src[static_cast<int64_t>(k3 - 1) * nb + bi];
      const real b4 = ac1_src[static_cast<int64_t>(k4 - 1) * nb + bi];
      const real b5 = ac1_src[static_cast<int64_t>(k5 - 1) * nb + bi];

      fxy1 = add_f(mul_f(mul_f(real(0.83333f), add_f(rdx0, rdx1)), cax1[bi]),
                   mul_f(mul_f(real(0.83333f), add_f(rdy0, rdy1)), cay1[bi]));
      if (p.kspher == 0) {
        real s1 = mul_f(mul_f(mul_f(real(1.25f), rdx0), cx2), a2);
        s1 = add_f(s1, mul_f(mul_f(mul_f(real(1.25f), rdy0), cy2), a2));
        s1 = add_f(s1, mul_f(mul_f(mul_f(real(1.25f), rdx1), cx3), a3));
        s1 = add_f(s1, mul_f(mul_f(mul_f(real(1.25f), rdy1), cy3), a3));
        s1 = sub_f(s1, mul_f(mul_f(mul_f(real(0.5f), rdx0), cx6), a6));
        s1 = sub_f(s1, mul_f(mul_f(mul_f(real(0.5f), rdy0), cy6), a6));
        s1 = sub_f(s1, mul_f(mul_f(mul_f(real(0.5f), rdx1), cx7), a7));
        s1 = sub_f(s1, mul_f(mul_f(mul_f(real(0.5f), rdy1), cy7), a7));
        s1 = add_f(s1, mul_f(mul_f(mul_f(real(0.08333f), rdx0), cx8), a8));
        s1 = add_f(s1, mul_f(mul_f(mul_f(real(0.08333f), rdy0), cy8), a8));
        s1 = add_f(s1, mul_f(mul_f(mul_f(real(0.08333f), rdx1), cx9), a9));
        s1 = add_f(s1, mul_f(mul_f(mul_f(real(0.08333f), rdy1), cy9), a9));
        real s2 = mul_f(mul_f(real(0.25f), rdx0), sub_f(mul_f(cx1_2, b2), mul_f(cx1_5, b5)));
        s2 = add_f(s2, mul_f(mul_f(real(0.25f), rdy0), sub_f(mul_f(cy1_2, b2), mul_f(cy1_5, b5))));
        s2 = add_f(s2, mul_f(mul_f(real(0.25f), rdx1), sub_f(mul_f(cx1_3, b3), mul_f(cx1_4, b4))));
        s2 = add_f(s2, mul_f(mul_f(real(0.25f), rdy1), sub_f(mul_f(cy1_3, b3), mul_f(cy1_4, b4))));
        fxy2 = add_f(s1, s2);
      } else {
        const real cl1 = v.coslat[k1 - 1], cl2 = v.coslat[k2 - 1], cl3 = v.coslat[k3 - 1];
        const real cl4 = v.coslat[k4 - 1], cl5 = v.coslat[k5 - 1], cl6 = v.coslat[k6 - 1];
        const real cl7 = v.coslat[k7 - 1], cl8 = v.coslat[k8 - 1], cl9 = v.coslat[k9 - 1];
        real sx = mul_f(mul_f(mul_f(real(1.25f), rdx0), cx2), a2);
        sx = add_f(sx, mul_f(mul_f(mul_f(real(1.25f), rdx1), cx3), a3));
        sx = sub_f(sx, mul_f(mul_f(mul_f(real(0.5f), rdx0), cx6), a6));
        sx = sub_f(sx, mul_f(mul_f(mul_f(real(0.5f), rdx1), cx7), a7));
        sx = add_f(sx, mul_f(mul_f(mul_f(real(0.08333f), rdx0), cx8), a8));
        sx = add_f(sx, mul_f(mul_f(mul_f(real(0.08333f), rdx1), cx9), a9));
        sx = add_f(sx, mul_f(mul_f(real(0.25f), rdx0), sub_f(mul_f(cx1_2, b2), mul_f(cx1_5, b5))));
        sx = add_f(sx, mul_f(mul_f(real(0.25f), rdx1), sub_f(mul_f(cx1_3, b3), mul_f(cx1_4, b4))));
        real sy = mul_f(mul_f(mul_f(mul_f(real(1.25f), rdy0), cy2), a2), cl2);
        sy = add_f(sy, mul_f(mul_f(mul_f(mul_f(real(1.25f), rdy1), cy3), a3), cl3));
        sy = sub_f(sy, mul_f(mul_f(mul_f(mul_f(real(0.5f), rdy0), cy6), a6), cl6));
        sy = sub_f(sy, mul_f(mul_f(mul_f(mul_f(real(0.5f), rdy1), cy7), a7), cl7));
        sy = add_f(sy, mul_f(mul_f(mul_f(mul_f(real(0.08333f), rdy0), cy8), a8), cl8));
        sy = add_f(sy, mul_f(mul_f(mul_f(mul_f(real(0.08333f), rdy1), cy9), a9), cl9));
        sy = add_f(sy, mul_f(mul_f(real(0.25f), rdy0), sub_f(mul_f(mul_f(cy1_2, b2), cl2), mul_f(mul_f(cy1_5, b5), cl5))));
        sy = add_f(sy, mul_f(mul_f(real(0.25f), rdy1), sub_f(mul_f(mul_f(cy1_3, b3), cl3), mul_f(mul_f(cy1_4, b4), cl4))));
        fxy2 = add_f(sx, div_f(sy, cl1));
      }
    } else if (propsl == 2) {
      // SORDUP (SWAN 41.51 swancom5.ftn:2436-2546)
      const int32_t k2 = kc[1], k3 = kc[2], k6 = kc[5], k7 = kc[6];
      real cx2, cy2, cx3, cy3, cx6, cy6, cx7, cy7;
      s2_sproxy_vel(p, k2, cgo[1 * msc + is], ec, es, v.difparam, ux2, uy2, cx2, cy2);
      s2_sproxy_vel(p, k3, cgo[2 * msc + is], ec, es, v.difparam, ux2, uy2, cx3, cy3);
      s2_sproxy_vel(p, k6, cgo[5 * msc + is], ec, es, v.difparam, ux2, uy2, cx6, cy6);
      s2_sproxy_vel(p, k7, cgo[6 * msc + is], ec, es, v.difparam, ux2, uy2, cx7, cy7);
      const real xmu1 = add_f(mul_f(rdx0, cax1[bi]), mul_f(rdy0, cay1[bi]));
      const real ymu1 = add_f(mul_f(rdx1, cax1[bi]), mul_f(rdy1, cay1[bi]));
      const real a2 = v.ac2[static_cast<int64_t>(k2 - 1) * nb + bi];
      const real a3 = v.ac2[static_cast<int64_t>(k3 - 1) * nb + bi];
      const real a6 = v.ac2[static_cast<int64_t>(k6 - 1) * nb + bi];
      const real a7 = v.ac2[static_cast<int64_t>(k7 - 1) * nb + bi];
      const bool xnum = (ymu1 > xmu1);
      fxy1 = xnum ? add_f(mul_f(real(1.5f), xmu1), mul_f(real(1.5f), ymu1))
                  : add_f(mul_f(real(1.5f), ymu1), mul_f(real(1.5f), xmu1));
      if (p.kspher == 0) {
        const real xmu2 = add_f(mul_f(rdx0, cx2), mul_f(rdy0, cy2));
        const real ymu3 = add_f(mul_f(rdx1, cx3), mul_f(rdy1, cy3));
        const real xmu6 = add_f(mul_f(rdx0, cx6), mul_f(rdy0, cy6));
        const real ymu7 = add_f(mul_f(rdx1, cx7), mul_f(rdy1, cy7));
        if (xnum) {
          fxy2 = sub_f(add_f(sub_f(mul_f(mul_f(a2, real(2.0f)), xmu2), mul_f(mul_f(a6, real(0.5f)), xmu6)),
                             mul_f(mul_f(a3, real(2.0f)), ymu3)),
                       mul_f(mul_f(a7, real(0.5f)), ymu7));
        } else {
          fxy2 = sub_f(add_f(sub_f(mul_f(mul_f(a3, real(2.0f)), ymu3), mul_f(mul_f(a7, real(0.5f)), ymu7)),
                             mul_f(mul_f(a2, real(2.0f)), xmu2)),
                       mul_f(mul_f(a6, real(0.5f)), xmu6));
        }
      } else {
        const real cl1 = v.coslat[k1 - 1], cl2 = v.coslat[k2 - 1], cl3 = v.coslat[k3 - 1];
        const real cl6 = v.coslat[k6 - 1], cl7 = v.coslat[k7 - 1];
        real sx = sub_f(mul_f(mul_f(mul_f(a2, cx2), rdx0), real(2.0f)),
                        mul_f(mul_f(mul_f(a6, cx6), rdx0), real(0.5f)));
        sx = add_f(sx, mul_f(mul_f(mul_f(a3, cx3), rdx1), real(2.0f)));
        sx = sub_f(sx, mul_f(mul_f(mul_f(a7, cx7), rdx1), real(0.5f)));
        real sy = sub_f(mul_f(mul_f(mul_f(mul_f(a2, cy2), rdy0), cl2), real(2.0f)),
                        mul_f(mul_f(mul_f(mul_f(a6, cy6), rdy0), cl6), real(0.5f)));
        sy = add_f(sy, mul_f(mul_f(mul_f(mul_f(a3, cy3), rdy1), cl3), real(2.0f)));
        sy = sub_f(sy, mul_f(mul_f(mul_f(mul_f(a7, cy7), rdy1), cl7), real(0.5f)));
        fxy2 = add_f(sx, div_f(sy, cl1));
      }
    } else {
      // BSBT STRSXY (SWAN 41.51 swancom5.ftn:2133-2169, with OBREDF transmission factors)
      const int32_t k2 = kc[1], k3 = kc[2];
      real cx2, cy2, cx3, cy3;
      s2_sproxy_vel(p, k2, cgo[1 * msc + is], ec, es, v.difparam, ux2, uy2, cx2, cy2);
      s2_sproxy_vel(p, k3, cgo[2 * msc + is], ec, es, v.difparam, ux2, uy2, cx3, cy3);
      const real tcf1 = obredf ? obredf[bi] : real(1.0f);
      const real tcf2 = obredf ? obredf[nb + bi] : real(1.0f);
      const real a2 = v.ac2[static_cast<int64_t>(k2 - 1) * nb + bi];
      const real a3 = v.ac2[static_cast<int64_t>(k3 - 1) * nb + bi];
      fxy1 = add_f(mul_f(add_f(rdx0, rdx1), cax1[bi]), mul_f(add_f(rdy0, rdy1), cay1[bi]));
      if (p.kspher == 0) {
        fxy2 = add_f(add_f(add_f(mul_f(mul_f(mul_f(rdx0, cx2), tcf1), a2),
                                 mul_f(mul_f(mul_f(rdx1, cx3), tcf2), a3)),
                           mul_f(mul_f(mul_f(rdy0, cy2), tcf1), a2)),
                     mul_f(mul_f(mul_f(rdy1, cy3), tcf2), a3));
      } else {
        fxy2 = phys::obstacle_strsxy_fxy2(rdx0, rdx1, rdy0, rdy1, cx2, cy2, a2, tcf1, cx3, cy3, a3,
                                          tcf2, p.kspher, v.coslat[k1 - 1], v.coslat[k2 - 1], v.coslat[k3 - 1]);
      }
    }

    if (p.nstatc == 1) {
      const real acold = (p.itermx == 1 || !v.ac1) ? own[bi] : v.ac1[static_cast<int64_t>(k1 - 1) * nb + bi];
      const double ac_rd = static_cast<double>(acold) * p.rdtim;
      imatra[bi] = static_cast<real>(static_cast<double>(add_f(imatra[bi], fxy2)) + ac_rd);
      imatda[bi] = static_cast<real>(static_cast<double>(add_f(imatda[bi], fxy1)) + p.rdtim);
      if (t0_1) t0_1[bi] = static_cast<real>(static_cast<double>(sub_f(t0_1[bi], fxy2)) - ac_rd);
      if (t1_1) t1_1[bi] = static_cast<real>(static_cast<double>(add_f(t1_1[bi], fxy1)) + p.rdtim);
    } else {
      imatra[bi] = add_f(imatra[bi], fxy2);
      imatda[bi] = add_f(imatda[bi], fxy1);
      if (t0_1) t0_1[bi] = sub_f(t0_1[bi], fxy2);
      if (t1_1) t1_1[bi] = add_f(t1_1[bi], fxy1);
    }
  });
  lane.barrier();
}

// =========================================================================================================
// Phase 7b: ACTION spectral transport (STRSSI / STRSSB, STRSD) + SOLPRE
// =========================================================================================================
template <bool kMutants, class Lane>
SWG_FN void s2_phase_action_sd_solpre(const S2DeviceViews* vp, S2SweepArgs sa, int32_t, int32_t,
                                      int32_t slot_id, Lane lane) {
  using namespace math::detail;
  const S2DeviceViews& v = *vp;
  const S2Params& p = v.p;
  const S2WsLayout& ws = v.ws;
  real* const wr = v.slots_r + static_cast<int64_t>(slot_id) * ws.total_reals;
  int32_t* const wi = v.slots_i32 + static_cast<int64_t>(slot_id) * ws.total_i32;
  uint8_t* const wu = v.slots_u8 + static_cast<int64_t>(slot_id) * ws.total_u8;
  const int32_t* const meta = wi + ws.i_meta;
  if (meta[kS2I_EarlyExit] != 0) return;

  const real* const scal = wr + ws.scal;
  const int32_t k1 = meta[kS2I_Kcgrd0];
  const int32_t mdc = p.mdc;
  const int32_t msc = p.msc;
  const int32_t nb = p.nb;
  const int32_t isstop = meta[kS2I_Isstop];
  const int32_t* const idcmin = wi + ws.i_idcmin;
  const int32_t* const idcmax = wi + ws.i_idcmax;
  const int32_t* const iscmin = wi + ws.i_iscmin;
  const int32_t* const iscmax = wi + ws.i_iscmax;
  const uint8_t* const anybin = wu + ws.u_anybin;
  uint8_t* const anyblk = wu + ws.u_anyblk;

  real* const imatra = wr + ws.imatra;
  real* const imatda = wr + ws.imatda;
  real* const imatla = wr + ws.imatla;
  real* const imatua = wr + ws.imatua;
  real* const imat5l = wr + ws.imat5l;
  real* const imat6u = wr + ws.imat6u;
  real* const ac2old = wr + ws.ac2old;
  const real* const cax1 = wr + ws.cax1;
  const real* const cay1 = wr + ws.cay1;
  const real* const cas1 = wr + ws.cas1;
  const real* const cad1 = wr + ws.cad1;
  const real rdx0 = scal[kS2S_Rdx0], rdx1 = scal[kS2S_Rdx1];
  const real rdy0 = scal[kS2S_Rdy0], rdy1 = scal[kS2S_Rdy1];
  const real* const own = v.ac2 + static_cast<int64_t>(k1 - 1) * nb;
  real* const t0_2 = p.ladds ? s2_ad_plane(wr, ws, nb, 27) : nullptr;
  real* const t0_3 = p.ladds ? s2_ad_plane(wr, ws, nb, 28) : nullptr;
  real* const t1_2 = p.ladds ? s2_ad_plane(wr, ws, nb, 30) : nullptr;
  real* const t1_3 = p.ladds ? s2_ad_plane(wr, ws, nb, 31) : nullptr;
  real* const leak1 = p.ladds ? s2_ad_plane(wr, ws, nb, 32) : nullptr;

  auto bin_in_sweep = [&](int32_t id, int32_t is) -> bool {
    if (is >= isstop) return false;
    for (int32_t dd = idcmin[is]; dd <= idcmax[is]; ++dd) {
      if (s2_wrap_id0(dd, mdc) == id) return true;
    }
    return false;
  };

  // Frequency shift STRSSI / STRSSB (SWAN 41.51 swancom1.ftn:5439-5466)
  if ((p.dyndep != 0 || p.icur == 1) && p.itfre != 0) {
    const int32_t p8 = static_cast<int32_t>(p.pnums[7]);
    if (p8 == 1) {
      const real pn7 = p.pnums[6];
      lane.for_bins(nb, [&](int32_t bi) {
        const int32_t is = bi / mdc;
        const int32_t id = bi - is * mdc;
        if (iscmin[id] <= 0 || is + 1 < iscmin[id] || is + 1 > iscmax[id]) return;
        phys::CurrSsiIn in{};
        in.is1 = (is == 0);
        in.ism = (is == msc - 1);
        in.c2 = cas1[bi];
        in.c1 = in.is1 ? real(0.0f) : cas1[(is - 1) * mdc + id];
        in.c3 = in.ism ? in.c2 : cas1[(is + 1) * mdc + id];
        in.bin1 = !in.is1 && (anybin[(is - 1) * mdc + id] != 0u);
        in.bin3 = !in.ism && (anybin[(is + 1) * mdc + id] != 0u);
        in.a1 = (!in.is1 && !in.bin1) ? own[(is - 1) * mdc + id] : real(0.0f);
        in.a3 = (!in.ism && !in.bin3) ? own[(is + 1) * mdc + id] : real(0.0f);
        phys::curr_strssi_ds(is, msc, v.spcsig, &in.ds, &in.s1, &in.s3);
        in.pnums7 = pn7;
        phys::CurrSsiRow r{&imat5l[bi], &imatda[bi], &imat6u[bi], &imatra[bi],
                           t0_3 ? &t0_3[bi] : nullptr, t1_3 ? &t1_3[bi] : nullptr};
        phys::curr_strssi(in, r);
      });
    } else if (p8 == 2) {
      // STRSSB explicit frequency shift + CFL blocking (swancom5.ftn:3634-3743)
      const real pn1 = mul_f(real(0.5f), add_f(real(1.0f), p.pnums[6]));
      const real pn2 = mul_f(real(0.5f), sub_f(real(1.0f), p.pnums[6]));
      const real cflmax = p.pnums[18];
      lane.for_bins(nb, [&](int32_t bi) {
        const int32_t is = bi / mdc;
        const int32_t id = bi - is * mdc;
        if (!bin_in_sweep(id, is)) return;
        const real ds = (is == 0) ? sub_f(v.spcsig[1], v.spcsig[0])
                                  : ((is == msc - 1) ? sub_f(v.spcsig[msc - 1], v.spcsig[msc - 2])
                                                     : mul_f(real(0.5f), sub_f(v.spcsig[is + 1], v.spcsig[is - 1])));
        const real caxc = s2_abs(cax1[bi]);
        const real cayc = s2_abs(cay1[bi]);
        const real casc = s2_abs(cas1[bi]);
        const real tx = add_f(mul_f(rdx0, caxc), mul_f(rdx1, caxc));
        const real ty = add_f(mul_f(rdy0, cayc), mul_f(rdy1, cayc));
        const real ts = div_f(casc, ds);
        const real cfl = div_f(ts, s2_max(real(1.0e-20f), add_f(tx, ty)));
        if (cfl > cflmax) {
          anyblk[bi] = 1u;
          return;
        }
        real fl = real(0.0f), fr = real(0.0f);
        if (is == 0) {
          const real casr = mul_f(real(0.5f), add_f(cas1[bi], cas1[(is + 1) * mdc + id]));
          fr = mul_f(casr, (casr < real(0.0f)) ? own[(is + 1) * mdc + id] : own[bi]);
        } else if (is == msc - 1) {
          const real casl = cas1[(is - 1) * mdc + id];
          const real casr = cas1[bi];
          fl = mul_f(casl, (casl < real(0.0f)) ? own[bi] : own[(is - 1) * mdc + id]);
          fr = (casr < real(0.0f)) ? real(0.0f) : mul_f(casr, own[bi]);
        } else {
          const real casl = mul_f(real(0.5f), add_f(cas1[bi], cas1[(is - 1) * mdc + id]));
          const real casr = mul_f(real(0.5f), add_f(cas1[bi], cas1[(is + 1) * mdc + id]));
          fl = mul_f(casl, (casl < real(0.0f))
                               ? add_f(mul_f(pn1, own[bi]), mul_f(pn2, own[(is - 1) * mdc + id]))
                               : add_f(mul_f(pn1, own[(is - 1) * mdc + id]), mul_f(pn2, own[bi])));
          fr = mul_f(casr, (casr < real(0.0f))
                               ? add_f(mul_f(pn1, own[(is + 1) * mdc + id]), mul_f(pn2, own[bi]))
                               : add_f(mul_f(pn1, own[bi]), mul_f(pn2, own[(is + 1) * mdc + id])));
        }
        const real fsa = div_f(sub_f(fr, fl), ds);
        imatra[bi] = sub_f(imatra[bi], fsa);
        if (t0_3) t0_3[bi] = add_f(t0_3[bi], fsa);
      });
    }
    lane.barrier();
  }

  // Directional refraction STRSD (SWAN 41.51 swancom1.ftn:5472-5483, swancom5.ftn:3946-4080)
  if (p.irefr != 0) {
    const real pnh = div_f(real(1.0f), mul_f(real(2.0f), p.ddir));
    const real pn1 = mul_f(sub_f(real(1.0f), p.pnums[5]), pnh);
    const real pn2 = mul_f(add_f(real(1.0f), p.pnums[5]), pnh);
    lane.for_bins(nb, [&](int32_t bi) {
      const int32_t is = bi / mdc;
      const int32_t id = bi - is * mdc;
      if (!bin_in_sweep(id, is) || anybin[bi] == 0u) return;
      const real c2 = cad1[bi];
      int32_t iidm = 0, iidp = 0;
      real c1 = c2, c3 = c2, a1 = real(0.0f), a3 = real(0.0f);
      bool bin1 = false, bin3 = false;
      if (p.fulcir != 0 || id > 0) {
        iidm = (id > 0) ? id : mdc;
        c1 = cad1[is * mdc + (iidm - 1)];
        bin1 = (anybin[is * mdc + (iidm - 1)] != 0u);
        if (!bin1) a1 = own[is * mdc + (iidm - 1)];
      }
      if (p.fulcir != 0 || id < mdc - 1) {
        iidp = (id < mdc - 1) ? (id + 2) : 1;
        c3 = cad1[is * mdc + (iidp - 1)];
        bin3 = (anybin[is * mdc + (iidp - 1)] != 0u);
        if (!bin3) a3 = own[is * mdc + (iidp - 1)];
      }
      real pcd1, pcd2, pcd3;
      if (c1 > real(1.0e-8f) && c2 > real(1.0e-8f)) { pcd1 = mul_f(pn2, c1); pcd2 = mul_f(pn1, c2); }
      else if (c1 < real(-1.0e-8f) && c2 < real(-1.0e-8f)) { pcd1 = mul_f(pn1, c1); pcd2 = mul_f(pn2, c2); }
      else { pcd1 = mul_f(pnh, c1); pcd2 = mul_f(pnh, c2); }
      real rhs12 = real(0.0f), diag12;
      if (iidm == 0 && c2 < real(0.0f)) {
        diag12 = sub_f(-pcd1, pcd2);
        if (leak1) leak1[bi] = -c2;
      } else {
        diag12 = -pcd2;
        if (bin1) imatla[bi] = sub_f(imatla[bi], pcd1);
        else rhs12 = mul_f(pcd1, a1);
      }
      if (c2 > real(1.0e-8f) && c3 > real(1.0e-8f)) { pcd2 = mul_f(pn2, c2); pcd3 = mul_f(pn1, c3); }
      else if (c2 < real(-1.0e-8f) && c3 < real(-1.0e-8f)) { pcd2 = mul_f(pn1, c2); pcd3 = mul_f(pn2, c3); }
      else { pcd2 = mul_f(pnh, c2); pcd3 = mul_f(pnh, c3); }
      real rhs23 = real(0.0f), diag23;
      if (iidp == 0 && c2 > real(0.0f)) {
        diag23 = add_f(pcd2, pcd3);
        if (leak1) leak1[bi] = c2;
      } else {
        diag23 = pcd2;
        if (bin3) imatua[bi] = add_f(imatua[bi], pcd3);
        else rhs23 = mul_f(-pcd3, a3);
      }
      imatda[bi] = add_f(add_f(imatda[bi], diag12), diag23);
      imatra[bi] = add_f(add_f(imatra[bi], rhs12), rhs23);
      if (t0_2) t0_2[bi] = sub_f(sub_f(t0_2[bi], rhs12), rhs23);
      if (t1_2) t1_2[bi] = add_f(add_f(t1_2[bi], diag12), diag23);
    });
    lane.barrier();
  }

  // SOLPRE (SWAN 41.51 swancom1.ftn:6182-6225)
  if (p.acupda != 0) {
    lane.for_bins(nb, [&](int32_t bi) {
      const int32_t is = bi / mdc;
      const int32_t id = bi - is * mdc;
      const real a = own[bi];
      if (sa.pnums30_eff > real(0.0f) && p.nstatc == 0 && bin_in_sweep(id, is)) {
        const real as = mul_f(sa.pnums30_eff, v.spcsig[is]);
        imatda[bi] = add_f(imatda[bi], as);
        imatra[bi] = add_f(imatra[bi], mul_f(as, a));
      }
      if ((p.icur == 1 || p.fulcir == 0) && anybin[bi] == 0u) {
        imatla[bi] = real(0.0f);
        imatda[bi] = real(1.0f);
        imatua[bi] = real(0.0f);
        imatra[bi] = a;
        imat5l[bi] = real(0.0f);
        imat6u[bi] = real(0.0f);
      }
      ac2old[bi] = a;
    });
    lane.barrier();
  }
}

// SWAN 41.51 swancom1.ftn:8117 HJLIM: C_HJ = PI2**2 * 3.0 * 1.0E-7 * DT * SPCSIG(MSC)
// Exact gfortran -O instruction order with REAL*8 DT from TIMECOMM (swmod1.ftn:2993).
SWG_FN real s2_hjlim_c_hj(real pi2, double dt_d, real spcsig_msc) {
  using namespace math::detail;
  const real pref = mul_f(mul_f(mul_f(pi2, pi2), real(3.0f)), real(1.0e-7f));
  return static_cast<real>((static_cast<double>(pref) * dt_d) * static_cast<double>(spcsig_msc));
}

// =========================================================================================================
// Phase 8: Linear Solve (DIAG / SOLMAT / SOLMT1 / SWSIP), RESCALE, ADDDIS, PHILIM / HJLIM, WINDP3
// =========================================================================================================
template <bool kMutants, class Lane>
SWG_S2_NOINLINE void s2_phase_solve_post(const S2DeviceViews* vp, S2SweepArgs sa, int32_t, int32_t,
                                         int32_t slot_id, Lane lane) {
  using namespace math::detail;
  const S2DeviceViews& v = *vp;
  const S2Params& p = v.p;
  const S2WsLayout& ws = v.ws;
  real* const wr = v.slots_r + static_cast<int64_t>(slot_id) * ws.total_reals;
  int32_t* const wi = v.slots_i32 + static_cast<int64_t>(slot_id) * ws.total_i32;
  uint8_t* const wu = v.slots_u8 + static_cast<int64_t>(slot_id) * ws.total_u8;
  int32_t* const meta = wi + ws.i_meta;
  if (meta[kS2I_EarlyExit] != 0 || p.acupda == 0) return;

  real* const scal = wr + ws.scal;
  const int32_t* const kc = meta + kS2I_Kcgrd0;
  const int32_t k1 = kc[0];
  const int32_t mdc = p.mdc;
  const int32_t msc = p.msc;
  const int32_t nb = p.nb;
  const int32_t isstop = meta[kS2I_Isstop];
  const int32_t iddlow = meta[kS2I_Iddlow];
  const int32_t iddtop = meta[kS2I_Iddtop];
  const int32_t* const idcmin = wi + ws.i_idcmin;
  const int32_t* const idcmax = wi + ws.i_idcmax;
  const uint8_t* const anybin = wu + ws.u_anybin;
  const uint8_t* const anyblk = wu + ws.u_anyblk;
  real* const own = v.ac2 + static_cast<int64_t>(k1 - 1) * nb;
  real* const imatra = wr + ws.imatra;
  real* const imatda = wr + ws.imatda;
  real* const imatla = wr + ws.imatla;
  real* const imatua = wr + ws.imatua;
  real* const imat5l = wr + ws.imat5l;
  real* const imat6u = wr + ws.imat6u;
  const real* const ac2old = wr + ws.ac2old;

  // 1. Linear solve (SWAN 41.51 swancom1.ftn:3656-3733)
  if (p.irefr == 0 && p.itfre == 0) {
    if (lane.leader()) s2_solve_diag(mdc, msc, idcmin, idcmax, imatra, imatda, own);
  } else if ((p.dyndep != 0 || p.icur == 1) && p.pnums[7] != real(0.0f)) {
    const int32_t p8 = static_cast<int32_t>(p.pnums[7]);
    if (lane.leader()) {
      if (p8 == 1) {
        const uint64_t pk = s2_swsip(
            mdc, msc, isstop, idcmin, idcmax, p.pnums[11], s2_nint(p.pnums[13]),
            imatra, imatda, imatla, imatua, imat5l, imat6u, ac2old,
            wr + ws.sip_cmatda, wr + ws.sip_cmatla, wr + ws.sip_cmatua, wr + ws.sip_cmat5l,
            wr + ws.sip_cmat6u, wr + ws.sip_res, wr + ws.sip_loperi, wr + ws.sip_upperi, own);
        s2_count_add(v.counters, kS2CntSwsipIter, pk & 0xFFFFFFFFull);
        if ((pk >> 32) != 0ull) {
          s2_count_add(v.counters, kS2CntSwsipNoConv, 1ull);
          s2_i32_add(v.nocnv, 1);
        }
      } else {
        s2_solmt1(mdc, msc, isstop, iddlow, iddtop, idcmin, idcmax, anyblk,
                  imatra, imatda, imatla, imatua, wr + ws.icolu2, own);
      }
    }
  } else {
    lane.for_bins(msc, [&](int32_t is) {
      s2_solmat_is(is, mdc, idcmin[is], idcmax[is], imatra, imatda, imatla, imatua, own);
    });
  }
  lane.barrier();

  // 2. RESCALE (BRESCL != 0; SWAN 41.51 swancom1.ftn:3754, :8289-8326)
  bool do_rescale = (p.brescl != 0);
  if constexpr (kMutants) {
    if (p.mutant == kS2MutDifObsQcm && p.idiffr == 0 && p.numobs == 0 && p.iqcm == 0 && p.igen != 4) {
      do_rescale = !do_rescale;
    }
  }
  if (do_rescale) {
    lane.for_bins(isstop, [&](int32_t is) {
      real atot = real(0.0f), atotp = real(0.0f);
      bool neg = false;
      for (int32_t iddum = idcmin[is]; iddum <= idcmax[is]; ++iddum) {
        const int32_t id = s2_wrap_id0(iddum, mdc);
        const real a = own[is * mdc + id];
        atot = add_f(atot, a);
        if (a < real(0.0f)) neg = true;
        else atotp = add_f(atotp, a);
      }
      if (neg) {
        if (atotp < real(1.0e-15f)) atotp = real(1.0e-15f);
        const real fac = div_f(atot, atotp);
        for (int32_t iddum = idcmin[is]; iddum <= idcmax[is]; ++iddum) {
          const int32_t id = s2_wrap_id0(iddum, mdc);
          real a = own[is * mdc + id];
          if (a < real(0.0f)) a = real(0.0f);
          if (fac >= real(0.0f)) a = mul_f(fac, a);
          own[is * mdc + id] = a;
        }
        s2_count_add(v.counters, kS2CntRescaledRows, 1ull);
      }
    });
    lane.barrier();
  }

  // 3. ADDDIS (LADDS != 0; SWAN 41.51 swancom5.ftn:5025-5148, leader exact serial order)
  if (p.ladds != 0 && ws.adddis_base >= 0) {
    if (lane.leader()) {
      real dis[8] = {};
      real gen1 = real(0.0f);
      real red[4] = {};
      real tr[3] = {};
      real arad = real(0.0f);
      real* const pleak = s2_col(v.compda, p.mcgrd, p.jleak);
      real leak = pleak ? pleak[k1 - 1] : real(0.0f);
      for (int32_t is = 0; is < msc; ++is) {
        const real dsdd = mul_f(mul_f(p.ddir, p.frintf), v.spcsig[is]);
        const real sdsdd = mul_f(dsdd, v.spcsig[is]);
        const real s1 = v.spcsig[is];
        const real s2 = (is == 0) ? real(0.0f) : v.spcsig[is - 1];
        const real s3 = (is == msc - 1) ? real(0.0f) : v.spcsig[is + 1];
        for (int32_t id = 0; id < mdc; ++id) {
          const int32_t bi = is * mdc + id;
          if (anybin[bi] == 0u) continue;
          const int32_t idm = (id - 1 + mdc) % mdc;
          const int32_t idp = (id + 1) % mdc;
          const real act1 = own[bi];
          const real act2 = (is == 0) ? real(0.0f) : own[(is - 1) * mdc + id];
          const real act3 = (is == msc - 1) ? real(0.0f) : own[(is + 1) * mdc + id];
          const real act4 = (p.fulcir == 0 && id == 0) ? real(0.0f) : own[is * mdc + idm];
          const real act5 = (p.fulcir == 0 && id == mdc - 1) ? real(0.0f) : own[is * mdc + idp];

          leak = add_f(leak, mul_f(mul_f(sdsdd, s2_ad_plane(wr, ws, nb, 32)[bi]), act1));
#if defined(__CUDA_ARCH__)
#pragma unroll
#endif
          for (int32_t ii = 0; ii < 8; ++ii) {
            const real c0 = s2_ad_plane(wr, ws, nb, ii)[bi];
            const real c1 = s2_ad_plane(wr, ws, nb, 8 + ii)[bi];
            const real ac = mul_f(sdsdd, add_f(c0, mul_f(c1, act1)));
            dis[ii] = add_f(dis[ii], ac);
            arad = sub_f(arad, ac);
          }
          {
            const real ac = mul_f(sdsdd, add_f(s2_ad_plane(wr, ws, nb, 16)[bi],
                                               mul_f(s2_ad_plane(wr, ws, nb, 17)[bi], act1)));
            gen1 = add_f(gen1, ac);
            arad = add_f(arad, ac);
          }
#if defined(__CUDA_ARCH__)
#pragma unroll
#endif
          for (int32_t ii = 0; ii < 4; ++ii) {
            const real c0 = s2_ad_plane(wr, ws, nb, 18 + ii)[bi];
            const real c1 = s2_ad_plane(wr, ws, nb, 22 + ii)[bi];
            const real ac = mul_f(sdsdd, add_f(c0, mul_f(c1, act1)));
            red[ii] = add_f(red[ii], s2_abs(ac));
            arad = add_f(arad, ac);
          }
          {
            const real ac = mul_f(sdsdd, add_f(s2_ad_plane(wr, ws, nb, 26)[bi],
                                               mul_f(s2_ad_plane(wr, ws, nb, 29)[bi], act1)));
            tr[0] = add_f(tr[0], s2_abs(ac));
            arad = sub_f(arad, ac);
          }
          {
            const real ac = mul_f(sdsdd, add_f(add_f(add_f(s2_ad_plane(wr, ws, nb, 27)[bi],
                                                           mul_f(s2_ad_plane(wr, ws, nb, 30)[bi], act1)),
                                                     mul_f(imatla[bi], act4)),
                                               mul_f(imatua[bi], act5)));
            tr[1] = add_f(tr[1], s2_abs(ac));
            arad = sub_f(arad, ac);
          }
          {
            const real ac = mul_f(dsdd, add_f(add_f(add_f(s2_ad_plane(wr, ws, nb, 28)[bi],
                                                          mul_f(mul_f(s2_ad_plane(wr, ws, nb, 31)[bi], s1), act1)),
                                                    mul_f(mul_f(imat5l[bi], s2), act2)),
                                              mul_f(mul_f(imat6u[bi], s3), act3)));
            tr[2] = add_f(tr[2], s2_abs(ac));
            arad = sub_f(arad, ac);
          }
          arad = s2_abs(arad);
        }
      }
      auto add_c = [&](int32_t col0, real val) {
        real* const pc = s2_col(v.compda, p.mcgrd, col0);
        if (pc) pc[k1 - 1] = add_f(pc[k1 - 1], val);
      };
      if (pleak) pleak[k1 - 1] = leak;
      add_c(p.jdsxw, dis[0]); add_c(p.jdsxs, dis[1]); add_c(p.jdsxb, dis[2]); add_c(p.jdsxl, dis[3]);
      add_c(p.jdsxv, dis[4]); add_c(p.jdsxt, dis[5]); add_c(p.jdsxm, dis[6]); add_c(p.jdsxi, dis[7]);
      real sum_d = real(0.0f);
#if defined(__CUDA_ARCH__)
#pragma unroll
#endif
      for (int32_t ii = 0; ii < 8; ++ii) sum_d = add_f(sum_d, dis[ii]);
      add_c(p.jdiss, sum_d);
      add_c(p.jgsxw, gen1);
      add_c(p.jgenr, gen1);
      add_c(p.jrsxq, red[0]); add_c(p.jrsxt, red[1]); add_c(p.jrsxb, red[2]); add_c(p.jrsxc, red[3]);
      add_c(p.jreds, add_f(add_f(add_f(red[0], red[1]), red[2]), red[3]));
      add_c(p.jtsxg, tr[0]); add_c(p.jtsxt, tr[1]); add_c(p.jtsxs, tr[2]);
      add_c(p.jtran, add_f(add_f(tr[0], tr[1]), tr[2]));
      add_c(p.jrads, arad);
    }
    lane.barrier();
  }

  // 4. Limiter PHILIM / HJLIM (SWAN 41.51 swancom1.ftn:3791-3807, :7950-8143)
  if (sa.pnums20_eff < real(100.0f) && msc > 3) {
    const real qb_loc = scal[kS2S_Qb];
    const bool low_on = (qb_loc < p.pnums[27]);
    const real* const kw1 = wr + ws.kwave;
    const real* const cg1 = wr + ws.cgo;
    const bool use_hj = (sa.iwind_eff == 4 && p.nstatc == 1);
    const real* const ustar_col = s2_col_c(v.compda, p.mcgrd, p.justar);
    const real ustar_k1 = ustar_col ? ustar_col[k1 - 1] : scal[kS2S_Ufric];
    const real c_hj = s2_hjlim_c_hj(p.pi2, p.dt, v.spcsig[msc - 1]);
    const real spm_nond = mul_f(mul_f(p.pi2, real(5.6f)), real(1.0e-3f));

    lane.for_bins(nb, [&](int32_t bi) {
      if (anybin[bi] == 0u) return;
      const int32_t is = bi / mdc;
      const real s = v.spcsig[is];
      const real k = kw1[is];
      real dac2mx;
      if (use_hj) {
        const real uf = s2_max(ustar_k1, div_f(mul_f(p.grav, spm_nond), s));
        dac2mx = s2_abs(div_f(mul_f(c_hj, uf), mul_f(mul_f(mul_f(s, s), s), k)));
      } else {
        dac2mx = s2_abs(div_f(mul_f(sa.pnums20_eff, real(0.0081f)),
                              mul_f(mul_f(mul_f(real(2.0f), s), mul_f(mul_f(k, k), k)), cg1[is])));
      }
      const real ao = ac2old[bi];
      real a = own[bi];
      if (a > add_f(ao, dac2mx)) {
        a = add_f(ao, dac2mx);
        own[bi] = a;
        s2_count_add(v.counters, kS2CntLimitUp, 1ull);
      }
      if (low_on && a < sub_f(ao, dac2mx)) {
        own[bi] = sub_f(ao, dac2mx);
        s2_count_add(v.counters, kS2CntLimitDown, 1ull);
      }
    });
    lane.barrier();
  }

  // 5. WINDP3 (IWIND_eff in {1, 2}; SWAN 41.51 swancom1.ftn:3815, swancom3.ftn:1521-1536)
  if ((sa.iwind_eff == 1 || sa.iwind_eff == 2) && ws.alimw >= 0 && ws.groww >= 0) {
    const real* const alimw = wr + ws.alimw;
    const real* const groww = wr + ws.groww;
    lane.for_bins(isstop, [&](int32_t is) {
      for (int32_t iddum = idcmin[is]; iddum <= idcmax[is]; ++iddum) {
        const int32_t id = s2_wrap_id0(iddum, mdc);
        const int32_t b = is * mdc + id;
        const bool gw = (groww[b] != real(0.0f));
        const real a = own[b];
        const real al = alimw[b];
        if (gw && a > al) own[b] = al;
        if (!gw && a < al) own[b] = al;
      }
    });
    lane.barrier();
  }
}

// Unified point-task entry (called from CPU SerialLane loop).
template <bool kMutants, class Lane>
SWG_FN void s2_solve_point(const S2DeviceViews* vp, S2SweepArgs sa, int32_t ix1, int32_t iy1,
                           int32_t slot_id, Lane lane) {
  s2_phase_prep<kMutants>(vp, sa, ix1, iy1, slot_id, lane);
  s2_phase_windp1_obs_pred<kMutants>(vp, sa, ix1, iy1, slot_id, lane);
  s2_phase_sintgrl_obs<kMutants>(vp, sa, ix1, iy1, slot_id, lane);
  s2_phase_src_diss<kMutants>(vp, sa, ix1, iy1, slot_id, lane);
  s2_phase_src_wind_wcap<kMutants>(vp, sa, ix1, iy1, slot_id, lane);
  s2_phase_src_triad<kMutants>(vp, sa, ix1, iy1, slot_id, lane);
  s2_phase_src_quad_dia<kMutants>(vp, sa, ix1, iy1, slot_id, lane);
  s2_phase_src_quad_mdia8<kMutants>(vp, sa, ix1, iy1, slot_id, lane);
  s2_phase_xnl_prep(vp, sa, ix1, iy1, slot_id, lane);
  s2_phase_xnl_stage1<kMutants>(vp, sa, ix1, iy1, slot_id, lane);
  s2_phase_xnl_stage2_fin<kMutants>(vp, sa, ix1, iy1, slot_id, lane);
  s2_phase_src_brag_obs<kMutants>(vp, sa, ix1, iy1, slot_id, lane);
  s2_phase_qcm<kMutants>(vp, sa, ix1, iy1, slot_id, lane);
  s2_phase_action_xy<kMutants>(vp, sa, ix1, iy1, slot_id, lane);
  s2_phase_action_sd_solpre<kMutants>(vp, sa, ix1, iy1, slot_id, lane);
  s2_phase_solve_post<kMutants>(vp, sa, ix1, iy1, slot_id, lane);
}

}  // namespace s2
}  // namespace swg
