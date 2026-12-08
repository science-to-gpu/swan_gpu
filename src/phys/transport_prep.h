// Phase 0 (prep): SWOMPU early exits, SWPSEL direction mask (ANYBIN), and SPROSD refraction coeffs.
// Provenance:
//   SWAN 41.51 swancom1.ftn:3289-3297 SWOMPU (dry target -> AC2=0, JHS=0, RETURN)
//   SWAN 41.51 swancom1.ftn:3299-3300 SWOMPU (missing upwind -> RETURN untouched)
//   SWAN 41.51 swancom1.ftn:3409      SWOMPU (IDTOT == 0 -> RETURN untouched)
//   SWAN 41.51 swancom5.ftn:562-566   SWPSEL / swancom5.ftn:1072-1073 SPROXY (ANYBIN mask)
//   SWAN 41.51 swancom5.ftn:1422,1551-1593 SPROSD (DEP1 guard + CLOC gradients + CAD factor)
#pragma once
#include <cstdint>

#include "core/fn.h"
#include "core/handles.h"
#include "core/lane.h"
#include "core/policy.h"
#include "phys/phase_meta.h"
#include "phys/workspace.h"
#include "point/tmodel.h"

namespace swg {
namespace phys {

// ID = MOD(IDDUM-1+MDC, MDC) + 1 for 2-MDC <= IDDUM <= MDC (1-based ID)
SWG_FN int32_t t_wrap(int32_t iddum, int32_t mdc) { return iddum >= 1 ? iddum : iddum + mdc; }

// Is direction ID (1-based) visited by `DO IDDUM = IDCMIN, IDCMAX`?
SWG_FN bool t_in_sector(int32_t id, int32_t idcmin, int32_t idcmax, int32_t mdc) {
  return (id >= idcmin && id <= idcmax) || (id - mdc >= idcmin && id - mdc <= idcmax);
}

// SWAN 41.51 swancom5.ftn:562-566 SWPSEL (ICUR = 0: decided by IS = 1 for all frequencies)
//   CAXMID = CAX(ID,1,1)*RDX(1) + CAY(ID,1,1)*RDY(1); CAYMID = CAX(ID,1,1)*RDX(2) + CAY(ID,1,1)*RDY(2)
// with CAX = CGO(1,1)*ECOS(ID), CAY = CGO(1,1)*ESIN(ID) (swancom5.ftn:1072-1073 SPROXY)
SWG_FN bool t_anybin(real cgo11, real ecos, real esin, const real* rdx, const real* rdy) {
  const real cax = cgo11 * ecos;
  const real cay = cgo11 * esin;
  const real caxmid = cax * rdx[0] + cay * rdy[0];
  const real caymid = cax * rdx[1] + cay * rdy[1];
  return caxmid >= real(0) && caymid >= real(0);
}

// Phase 0 execution for active points (after dry / no_upwind / no_bins early exits).
template <class LayoutPolicy, class Lane>
SWG_FN void transport_prep_active(const TTaskGeom& g, bool cadzero, int32_t mdc, int32_t msc, const real* cg1, const real* kw1, const real* kw2,
                                  const real* kw3, const real* kw4, const real* kw5, const real* spcsig, const real* ecos, const real* esin,
                                  PointWorkspace<LayoutPolicy>& ws, Lane& lane) {
  const real cgo11 = cg1[0];
  const real rdx0 = g.rdx[0], rdx1 = g.rdx[1], rdy0 = g.rdy[0], rdy1 = g.rdy[1];
  real* const mask = ws.mask;
  lane.for_bins(mdc, [=](int32_t id) {
    const real rdx_v[2] = {rdx0, rdx1};
    const real rdy_v[2] = {rdy0, rdy1};
    mask[id] = t_anybin(cgo11, ecos[id], esin[id], rdx_v, rdy_v) ? real(1) : real(0);
  });
  // SWAN 41.51 swancom5.ftn:1551-1593 SPROSD, PNUMS(32) = 1, ICUR = 0:
  //   CLOCi = SPCSIG(IS)/KWAVE(IS,i)
  //   DCDX = 0.5*RDX(1)*(CLOC5-CLOC2) + 0.5*RDX(2)*(CLOC4-CLOC3);  DCDY likewise with RDY
  //   CAD(ID,IS,1) = (CGO(IS,1)/CLOC1) * (ESIN(ID)*DCDX - ECOS(ID)*DCDY)
  // guard swancom5.ftn:1422 (DEP1 of the five points): CAD = 0
  real* const ca = ws.ca;
  real* const cx = ws.cx;
  real* const cy = ws.cy;
  lane.for_bins(msc, [=](int32_t is) {
    if (cadzero) {
      ca[is] = real(0);
      cx[is] = real(0);
      cy[is] = real(0);
      return;
    }
    const real sig = spcsig[is];
    const real cloc1 = sig / kw1[is];
    const real cloc2 = sig / kw2[is];
    const real cloc3 = sig / kw3[is];
    const real cloc4 = sig / kw4[is];
    const real cloc5 = sig / kw5[is];
    cx[is] = real(0.5) * rdx0 * (cloc5 - cloc2) + real(0.5) * rdx1 * (cloc4 - cloc3);
    cy[is] = real(0.5) * rdy0 * (cloc5 - cloc2) + real(0.5) * rdy1 * (cloc4 - cloc3);
    ca[is] = cg1[is] / cloc1;
  });
  lane.barrier();
}

// --- Structured per-effective-branch metadata (ADR-0006 §1) ----------------------------------------
namespace meta_prep {

constexpr AccessDecl kDryAcc[] = {
    {"TTaskState.flags", true, false, "TTaskState[g,t]", EpochKind::kDepthEpoch, -1, false},
    {"AC2.own", false, true, "AC2[k]", EpochKind::kSameVisit, kPhasePrep, true},
    {"COMPDA.JHS", false, true, "COMPDA[k,JHS]", EpochKind::kSameVisit, kPhasePrep, true},
};

constexpr AccessDecl kNoUpwindAcc[] = {
    {"TTaskState.flags", true, false, "TTaskState[g,t]", EpochKind::kDepthEpoch, -1, false},
};

constexpr AccessDecl kNoBinsAcc[] = {
    {"TTaskState.flags", true, false, "TTaskState[g,t]", EpochKind::kDepthEpoch, -1, false},
};

constexpr AccessDecl kActiveAcc[] = {
    {"TTaskGeom.rdx_rdy", true, false, "TTaskGeom[t]", EpochKind::kGridGeom, -1, false},
    {"TTaskState.flags", true, false, "TTaskState[g,t]", EpochKind::kDepthEpoch, -1, false},
    {"CGO.stencil1", true, false, "CGO[g,k1]", EpochKind::kDepthEpoch, -1, false},
    {"KWAVE.stencil1_5", true, false, "KWAVE[g,k1..5]", EpochKind::kDepthEpoch, -1, false},
    {"SPCSIG", true, false, "SPCSIG", EpochKind::kImmutableSpec, -1, false},
    {"SPCDIR.ecos_esin", true, false, "SPCDIR", EpochKind::kImmutableSpec, -1, false},
    {"WS.mask", false, true, "WS.mask", EpochKind::kSameVisit, kPhasePrep, false},
    {"WS.ca_cx_cy", false, true, "WS.ca_cx_cy", EpochKind::kSameVisit, kPhasePrep, false},
};

constexpr ScratchDecl kActiveScratch[] = {
    {"WS.mask", ResidencyClass::kLatencyTile, kPhasePrep, kPhaseSolpre},
    {"WS.ca_cx_cy", ResidencyClass::kLatencyTile, kPhasePrep, kPhaseAction},
};

constexpr BranchMeta kBranches[] = {
    {"prep", kPhasePrep, "prep.dry", "SWAN 41.51 swancom1.ftn:3289-3297 SWOMPU", kDryAcc, 3, nullptr, 0, PubPoint::kTaskExit, false, false},
    {"prep", kPhasePrep, "prep.no_upwind", "SWAN 41.51 swancom1.ftn:3299-3300 SWOMPU", kNoUpwindAcc, 1, nullptr, 0, PubPoint::kNone, false, false},
    {"prep", kPhasePrep, "prep.no_bins", "SWAN 41.51 swancom1.ftn:3409 SWOMPU", kNoBinsAcc, 1, nullptr, 0, PubPoint::kNone, false, false},
    {"prep", kPhasePrep, "prep.active", "SWAN 41.51 swancom5.ftn:562-566,1422,1551-1593 SWPSEL/SPROSD", kActiveAcc, 8, kActiveScratch, 2,
     PubPoint::kTaskBarrier, false, true},
};

}  // namespace meta_prep
}  // namespace phys
}  // namespace swg
