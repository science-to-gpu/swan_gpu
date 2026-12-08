// Phase 3a (action): SOURCE zero-init + ACTION spatial (SORDUP / BSBT+RDTIM) + directional (STRSD).
// Provenance:
//   SWAN 41.51 swancom1.ftn:7293-7296 SOURCE (all sources off: IMATRA=0, IMATDA=0)
//   SWAN 41.51 swancom1.ftn:5373-5374 ACTION (IMATLA=0, IMATUA=0)
//   SWAN 41.51 swancom5.ftn:2446-2535 SORDUP (KSPHER=0)
//   SWAN 41.51 swancom5.ftn:2148-2193 STRSXY (BSBT, KSPHER=0, NUMOBS=0; DOUBLE RDTIM site :2183-2184)
//   SWAN 41.51 swancom5.ftn:3950-4038 STRSD  (IREFR/=0, PROPFL=0)
#pragma once
#include <cstdint>

#include "core/fn.h"
#include "core/handles.h"
#include "core/lane.h"
#include "core/policy.h"
#include "phys/phase_meta.h"
#include "phys/transport_prep.h"
#include "phys/workspace.h"
#include "point/tmodel.h"

namespace swg {
namespace phys {

// Value-copied task/param scalars hoisted once before Phase 3's bin loop so writes through ws.ra/da/la/ua
// cannot force the compiler to reload TTaskGeom / TTaskState / CaseState::params from global memory per bin.
// Rarely-used or branch-local scalars (p.pnh, p.pn1, p.pn2, p.mutant, p.rdtim) are read via ldg_ro(&p->...)
// (L1 RO cache, zero aliasing, zero extra register pressure in Phase 3).
struct ActionScalars {
  int32_t mdc, msc, nb, idcmin, idcmax;
  int32_t fulcir, nstatc;
  bool sordup, cadzero;
  real rdx0, rdx1, rdy0, rdy1;
  const TParams* params;  // sweep-immutable CaseState::params (disjoint 128B cache line from counters)
};

#if (defined(SWG_VALIDATION_MUTANTS) && SWG_VALIDATION_MUTANTS) || (defined(SWG_M1POS_MUTANTS) && SWG_M1POS_MUTANTS)
#define SWG_TA_MUTANTS 1
#else
#define SWG_TA_MUTANTS 0
#endif

// Per-bin SOURCE + ACTION assembly in registers (usable standalone or fused with SOLPRE in NoSpill).
// src_ra/src_da default to +0 (zero overhead for transport-only callers); M1b/M1-POS callers pass SOURCE outputs
// so SWAN 41.51 exact operation order (SOURCE -> FXY -> RHS12 -> RHS23) is preserved.
// kMutants: defaults to true for legacy transport callers; M1-POS release kernels pass false to compile out mutant arms.
template <class LayoutPolicy, class FpProfile, class Lane, bool kMutants = true>
SWG_FN void transport_action_bin(int32_t bi, int32_t id, int32_t is, const ActionScalars& a, BinView<const real, LayoutPolicy> own,
                                 BinView<const real, LayoutPolicy> u2, BinView<const real, LayoutPolicy> u3,
                                 BinView<const real, LayoutPolicy> u6, BinView<const real, LayoutPolicy> u7,
                                 const real* ac1_base, int64_t ac1_case_pt_off, const real* cg1, const real* cg2, const real* cg3, const real* cg6,
                                 const real* cg7, const real* ecos, const real* esin, const real* ws_base, Lane& lane,
                                 real& imatra, real& imatda, real& imatla, real& imatua, uint32_t& out_counts_packed, uint32_t& min_out_tag,
                                 real src_ra = real(0), real src_da = real(0)) {
  // SWAN 41.51 swancom1.ftn:7293-7296 SOURCE; swancom1.ftn:5373-5374 ACTION
  imatra = src_ra;
  imatda = src_da;
  imatla = real(0);
  imatua = real(0);
  if (!t_in_sector(id + 1, a.idcmin, a.idcmax, a.mdc)) return;

  const real rdx0 = a.rdx0, rdx1 = a.rdx1, rdy0 = a.rdy0, rdy1 = a.rdy1;
  const real cax1 = cg1[is] * ecos[id], cay1 = cg1[is] * esin[id];
  const real cax2 = cg2[is] * ecos[id], cay2 = cg2[is] * esin[id];
  const real cax3 = cg3[is] * ecos[id], cay3 = cg3[is] * esin[id];
#if SWG_TA_MUTANTS
  const int32_t mutant = kMutants ? ldg_ro(&a.params->mutant) : 0;
  real rhs_t0 = real(0), rhs_t1 = real(0), rhs_t2 = real(0), rhs_t3 = real(0);
  (void)mutant; (void)rhs_t0; (void)rhs_t1; (void)rhs_t2; (void)rhs_t3;
#endif
  real fxy1, fxy2;
  if (a.sordup) {
    // SWAN 41.51 swancom5.ftn:2446-2535 SORDUP (KSPHER = 0)
    const real cax6 = cg6[is] * ecos[id], cay6 = cg6[is] * esin[id];
    const real cax7 = cg7[is] * ecos[id], cay7 = cg7[is] * esin[id];
    const real xmu1 = rdx0 * cax1 + rdy0 * cay1, ymu1 = rdx1 * cax1 + rdy1 * cay1;
    const real xmu2 = rdx0 * cax2 + rdy0 * cay2;
    const real ymu3 = rdx1 * cax3 + rdy1 * cay3;
    const real xmu6 = rdx0 * cax6 + rdy0 * cay6;
    const real ymu7 = rdx1 * cax7 + rdy1 * cay7;
    if (ymu1 > xmu1) {
      lane_wit(lane, kTWSordupY);
      fxy1 = real(1.5) * xmu1 + real(1.5) * ymu1;
      const real t2 = u2(id, is) * real(2.0) * xmu2;
      const real t6 = -(u6(id, is) * real(0.5) * xmu6);
      const real t3 = u3(id, is) * real(2.0) * ymu3;
      const real t7 = -(u7(id, is) * real(0.5) * ymu7);
      fxy2 = ((t2 + t6) + t3) + t7;
#if SWG_TA_MUTANTS
      rhs_t0 = t2; rhs_t1 = t6; rhs_t2 = t3; rhs_t3 = t7;
#endif
    } else {
      lane_wit(lane, kTWSordupX);
      fxy1 = real(1.5) * ymu1 + real(1.5) * xmu1;
      const real t3 = u3(id, is) * real(2.0) * ymu3;
      const real t7 = -(u7(id, is) * real(0.5) * ymu7);
      const real t2 = u2(id, is) * real(2.0) * xmu2;
      const real t6 = -(u6(id, is) * real(0.5) * xmu6);
      fxy2 = ((t3 + t7) + t2) + t6;
#if SWG_TA_MUTANTS
      rhs_t0 = t3; rhs_t1 = t7; rhs_t2 = t2; rhs_t3 = t6;
#endif
    }
#if SWG_TA_MUTANTS
    if constexpr (kMutants) {
      if (mutant == kMutBsbtCoef) fxy1 = fxy1 * real(1.0000002384185791);
    }
#endif
    imatra = imatra + fxy2;
    imatda = imatda + fxy1;
  } else {
    // SWAN 41.51 swancom5.ftn:2148-2193 STRSXY (BSBT, KSPHER = 0, NUMOBS = 0: TCF = 1.)
    fxy1 = (rdx0 + rdx1) * cax1 + (rdy0 + rdy1) * cay1;
    const real a0 = rdx0 * cax2 * u2(id, is);
    const real a1 = rdx1 * cax3 * u3(id, is);
    const real a2 = rdy0 * cay2 * u2(id, is);
    const real a3 = rdy1 * cay3 * u3(id, is);
    fxy2 = ((a0 + a1) + a2) + a3;
#if SWG_TA_MUTANTS
    rhs_t0 = a0; rhs_t1 = a1; rhs_t2 = a2; rhs_t3 = a3;
    if constexpr (kMutants) {
      if (mutant == kMutBsbtCoef) fxy1 = fxy1 * real(1.0000002384185791);
    }
#endif
    if (a.nstatc == 1) {
      // RDTIM is REAL*8: (IMATRA + FXY2) is a REAL*4 sum, the product and the second sum are DOUBLE,
      // the store rounds back to REAL*4 (SWAN's own DOUBLE site, swancom5.ftn:2183-2184)
      lane_wit(lane, kTWBsbtTime);
      const BinView<const real, LayoutPolicy> old1{ac1_base + ac1_case_pt_off, a.mdc, a.msc};
      const real acold = old1(id, is);
      const double rdtim = ldg_ro(&a.params->rdtim);
#if SWG_TA_MUTANTS
      const real fxy2_eff = (kMutants && mutant == kMutSplitRhsOrder) ? (((a3 + a2) + a1) + a0) : fxy2;
      imatra = static_cast<real>(static_cast<double>(imatra + fxy2_eff) + static_cast<double>(acold) * rdtim);
#else
      imatra = static_cast<real>(static_cast<double>(imatra + fxy2) + static_cast<double>(acold) * rdtim);
#endif
      imatda = static_cast<real>(static_cast<double>(imatda + fxy1) + rdtim);
    } else {
      lane_wit(lane, kTWBsbtStat);
      imatra = imatra + fxy2;
      imatda = imatda + fxy1;
    }
  }
  // SWAN 41.51 swancom5.ftn:3950-4038 STRSD (IREFR /= 0, PROPFL = 0)
  const real* const ca = ws_base + 4 * a.nb;
  const real* const cx = ca + a.msc;
  const real* const cy = cx + a.msc;
  const real* const mask = cy + 2 * a.msc;
  if (mask[id] != real(0)) {
    const real e = esin[id], c = ecos[id];
    const real ca_is = ca[is], cx_is = cx[is], cy_is = cy[is];
    const real c2 = a.cadzero ? real(0) : ca_is * (e * cx_is - c * cy_is);
    int32_t iidm, iidp;
    real c1, c3, a1 = real(0), a3 = real(0);
    bool bin1, bin3;
    if (a.cadzero) lane_wit(lane, kTWCadZero);
    lane_wit(lane, id > 0 ? kTWLowInner : (a.fulcir ? kTWLowWrap : kTWLowEdge));
    lane_wit(lane, id < a.mdc - 1 ? kTWUpInner : (a.fulcir ? kTWUpWrap : kTWUpEdge));
    if (a.fulcir || id > 0) {
      iidm = id > 0 ? id : a.mdc;
      c1 = a.cadzero ? real(0) : ca_is * (esin[iidm - 1] * cx_is - ecos[iidm - 1] * cy_is);
      bin1 = mask[iidm - 1] != real(0);
      if (!bin1) a1 = own(iidm - 1, is);
    } else {
      iidm = 0;
      c1 = c2;
      bin1 = false;
      a1 = real(0);
    }
    if (a.fulcir || id < a.mdc - 1) {
      iidp = id < a.mdc - 1 ? id + 2 : 1;
      c3 = a.cadzero ? real(0) : ca_is * (esin[iidp - 1] * cx_is - ecos[iidp - 1] * cy_is);
      bin3 = mask[iidp - 1] != real(0);
      if (!bin3) a3 = own(iidp - 1, is);
    } else {
      iidp = 0;
      c3 = c2;
      bin3 = false;
      a3 = real(0);
    }
    const real pnh = ldg_ro(&a.params->pnh);
    const real pn1 = ldg_ro(&a.params->pn1);
    const real pn2 = ldg_ro(&a.params->pn2);
    real pcd1, pcd2, pcd3;
    if (c1 > real(1.e-8) && c2 > real(1.e-8)) {
      lane_wit(lane, kTW12Pos);
      pcd1 = pn2 * c1;
      pcd2 = pn1 * c2;
    } else if (c1 < real(-1.e-8) && c2 < real(-1.e-8)) {
      lane_wit(lane, kTW12Neg);
      pcd1 = pn1 * c1;
      pcd2 = pn2 * c2;
    } else {
      lane_wit(lane, kTW12Mix);
      pcd1 = pnh * c1;
      pcd2 = pnh * c2;
    }
    real rhs12 = real(0), diag12;
    if (iidm == 0 && c2 < real(0)) {
      out_counts_packed += 1u;
      const uint32_t tag = (static_cast<uint32_t>(kTCntStrsdLowOut) << 24) | static_cast<uint32_t>(bi & 0xFFFFFF);
      if (tag < min_out_tag) min_out_tag = tag;
      diag12 = -pcd1 - pcd2;
    } else {
      diag12 = -pcd2;
      if (bin1) {
        lane_wit(lane, kTWLowImpl);
        imatla = imatla - pcd1;
      } else {
        lane_wit(lane, kTWLowExpl);
        rhs12 = pcd1 * a1;
      }
    }
    if (c2 > real(1.e-8) && c3 > real(1.e-8)) {
      lane_wit(lane, kTW23Pos);
      pcd2 = pn2 * c2;
      pcd3 = pn1 * c3;
    } else if (c2 < real(-1.e-8) && c3 < real(-1.e-8)) {
      lane_wit(lane, kTW23Neg);
      pcd2 = pn1 * c2;
      pcd3 = pn2 * c3;
    } else {
      lane_wit(lane, kTW23Mix);
      pcd2 = pnh * c2;
      pcd3 = pnh * c3;
    }
    real rhs23 = real(0), diag23;
    if (iidp == 0 && c2 > real(0)) {
      out_counts_packed += (1u << 16);
      const uint32_t tag = (static_cast<uint32_t>(kTCntStrsdUpOut) << 24) | static_cast<uint32_t>(bi & 0xFFFFFF);
      if (tag < min_out_tag) min_out_tag = tag;
      diag23 = pcd2 + pcd3;
    } else {
      diag23 = pcd2;
      if (bin3) {
        lane_wit(lane, kTWUpImpl);
        imatua = imatua + pcd3;
      } else {
        lane_wit(lane, kTWUpExpl);
        rhs23 = -pcd3 * a3;
      }
    }
    imatda = imatda + diag12 + diag23;
#if SWG_TA_MUTANTS
    if (kMutants && mutant == kMutSplitRhsOrder && (a.sordup || a.nstatc == 0)) {
      imatra = src_ra + ((((rhs12 + rhs23) + rhs_t3) + (rhs_t2 + rhs_t1)) + rhs_t0);
    } else {
      imatra = imatra + rhs12 + rhs23;
    }
#else
    imatra = imatra + rhs12 + rhs23;
#endif
  }
}
#undef SWG_TA_MUTANTS

// --- Structured per-effective-branch metadata (ADR-0006 §1) ----------------------------------------
namespace meta_action {

constexpr AccessDecl kSordupAcc[] = {
    {"TTaskGeom.rdx_rdy", true, false, "TTaskGeom[t]", EpochKind::kGridGeom, -1, false},
    {"CGO.stencil1_2_3_6_7", true, false, "CGO[g,k1..7]", EpochKind::kDepthEpoch, -1, false},
    {"SPCDIR.ecos_esin", true, false, "SPCDIR", EpochKind::kImmutableSpec, -1, false},
    {"AC2.upwind2", true, false, "AC2[k2]", EpochKind::kSerialUpwind, -1, true},
    {"AC2.upwind3", true, false, "AC2[k3]", EpochKind::kSerialUpwind, -1, true},
    {"AC2.upwind6", true, false, "AC2[k6]", EpochKind::kSerialUpwind, -1, true},
    {"AC2.upwind7", true, false, "AC2[k7]", EpochKind::kSerialUpwind, -1, true},
    {"WS.ra_da_la_ua", false, true, "WS.matrix", EpochKind::kSameVisit, kPhaseAction, false},
};

constexpr AccessDecl kBsbtStatAcc[] = {
    {"TTaskGeom.rdx_rdy", true, false, "TTaskGeom[t]", EpochKind::kGridGeom, -1, false},
    {"CGO.stencil1_2_3", true, false, "CGO[g,k1..3]", EpochKind::kDepthEpoch, -1, false},
    {"SPCDIR.ecos_esin", true, false, "SPCDIR", EpochKind::kImmutableSpec, -1, false},
    {"AC2.upwind2", true, false, "AC2[k2]", EpochKind::kSerialUpwind, -1, true},
    {"AC2.upwind3", true, false, "AC2[k3]", EpochKind::kSerialUpwind, -1, true},
    {"WS.ra_da_la_ua", false, true, "WS.matrix", EpochKind::kSameVisit, kPhaseAction, false},
};

constexpr AccessDecl kBsbtNonstatAcc[] = {
    {"TTaskGeom.rdx_rdy", true, false, "TTaskGeom[t]", EpochKind::kGridGeom, -1, false},
    {"CGO.stencil1_2_3", true, false, "CGO[g,k1..3]", EpochKind::kDepthEpoch, -1, false},
    {"SPCDIR.ecos_esin", true, false, "SPCDIR", EpochKind::kImmutableSpec, -1, false},
    {"AC2.upwind2", true, false, "AC2[k2]", EpochKind::kSerialUpwind, -1, true},
    {"AC2.upwind3", true, false, "AC2[k3]", EpochKind::kSerialUpwind, -1, true},
    {"AC1.own", true, false, "AC1[k]", EpochKind::kStepEntry, -1, false},
    {"WS.ra_da_la_ua", false, true, "WS.matrix", EpochKind::kSameVisit, kPhaseAction, false},
};

constexpr AccessDecl kStrsdAcc[] = {
    {"WS.mask", true, false, "WS.mask", EpochKind::kSameVisit, kPhasePrep, false},
    {"WS.ca_cx_cy", true, false, "WS.ca_cx_cy", EpochKind::kSameVisit, kPhasePrep, false},
    {"AC2.own_offsector", true, false, "AC2[k]", EpochKind::kPriorSweep, -1, false},
    {"WS.ra_da_la_ua", true, true, "WS.matrix", EpochKind::kSameVisit, kPhaseAction, false},
};

constexpr ScratchDecl kScratch[] = {
    {"WS.ra_da_la_ua", ResidencyClass::kBulkScratch, kPhaseAction, kPhaseSolve},
};

constexpr BranchMeta kBranches[] = {
    {"action", kPhaseAction, "action.sordup", "SWAN 41.51 swancom5.ftn:2446-2535 SORDUP", kSordupAcc, 8, kScratch, 1,
     PubPoint::kTaskBarrier, false, true},
    {"action", kPhaseAction, "action.bsbt_stat", "SWAN 41.51 swancom5.ftn:2148-2193 STRSXY", kBsbtStatAcc, 6, kScratch, 1,
     PubPoint::kTaskBarrier, false, true},
    {"action", kPhaseAction, "action.bsbt_nonstat", "SWAN 41.51 swancom5.ftn:2148-2193 STRSXY (DOUBLE RDTIM :2183-2184)", kBsbtNonstatAcc, 7,
     kScratch, 1, PubPoint::kTaskBarrier, false, true},
    {"action", kPhaseAction, "action.strsd_refr", "SWAN 41.51 swancom5.ftn:3950-4038 STRSD", kStrsdAcc, 4, kScratch, 1,
     PubPoint::kTaskBarrier, false, true},
};

}  // namespace meta_action
}  // namespace phys
}  // namespace swg
