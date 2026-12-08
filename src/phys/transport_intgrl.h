// Phase 2 (intgrl): SINTGRL integral parameters and COMPDA column updates (ISURF=0, ITRIAD=0).
// Provenance:
//   SWAN 41.51 swancom1.ftn:5794-5897 SINTGRL
//   SWAN 41.51 swancom1.ftn:3491      SWOMPU (COMPDA(KCGRD(1), JHS) = HS)
//   FINDINGS S6: COMPDA(:,JPBOT) aliases column 1 (ALIAS1) unless requested.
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

struct IntgrlOut {
  real etot = real(0);
  real hs = real(0);
  real ubot = real(0);
  real tmbot = real(0);
  bool underflow = false;
};

template <class LayoutPolicy, class Lane>
SWG_FN IntgrlOut transport_intgrl_run(int32_t mdc, int32_t msc, int64_t np, int64_t kown, int32_t srank, const TParams& p,
                                      BinView<const real, LayoutPolicy> own, const real* sigpow1, const real* sigpow2, const real* sigpow3,
                                      const real* sh2, real* cols, PointWorkspace<LayoutPolicy>& ws, Lane& lane, uint64_t& loc_diag) {
  real* const fs = ws.fs;
  // SUM(AC2(:,:,K),DIM=1): serial fold over ID for each IS
  lane.for_bins(msc, [=](int32_t is) {
    real s = real(0);
    for (int32_t id = 0; id < mdc; ++id) s = s + own(id, is);
    fs[is] = s;
  });
  lane.barrier();  // required: every lane produced fs, the leader folds it
  IntgrlOut out;
  if (lane.leader()) {
    lane_lead_read(lane);
    const real frintf_x_ddir = p.frintf_x_ddir;
    const real pwtail6 = p.pwtail6;
    const real frintf = p.frintf;
    const real pi2 = p.pi2;
    // ETOT_DSIG(:) = SUM(AC2,DIM=1) * SIGPOW(:,2) * FRINTF_X_DDIR ; ETOT = SUM(ETOT_DSIG)
    real etot = real(0);
#if defined(SWG_VALIDATION_MUTANTS) && SWG_VALIDATION_MUTANTS
    const bool reorder_mut = (p.mutant == kMutSintgrlReorder);
    if (!reorder_mut) {
      for (int32_t is = 0; is < msc; ++is) etot = etot + fs[is] * sigpow2[is] * frintf_x_ddir;
    } else {
      for (int32_t is = msc - 1; is >= 0; --is) etot = etot + fs[is] * sigpow2[is] * frintf_x_ddir;
    }
#else
    for (int32_t is = 0; is < msc; ++is) etot = etot + fs[is] * sigpow2[is] * frintf_x_ddir;
#endif
    // ETOT = ETOT + ETOT_DSIG(MSC) * PWTAIL(6) / FRINTF
    etot = etot + fs[msc - 1] * sigpow2[msc - 1] * frintf_x_ddir * pwtail6 / frintf;
    real hs = real(0), ubot = real(0), tmbot = real(0);
    if (etot > real(0)) {
      // ACTOT_DSIG = SUM(AC2,DIM=1)*SIGPOW(:,1)*FRINTF_X_DDIR ; ETOT_SIG2_DSIG = ACTOT_DSIG*SIGPOW(:,3)
      // UB2 = SUM(ETOT_SIG2_DSIG/SINH_K_X_DEP_2) ; AB2 = SUM(ETOT_DSIG/SINH_K_X_DEP_2)
      real ub2 = real(0), ab2 = real(0);
#if defined(SWG_VALIDATION_MUTANTS) && SWG_VALIDATION_MUTANTS
      if (!reorder_mut) {
        for (int32_t is = 0; is < msc; ++is) {
          const real actot_dsig = fs[is] * sigpow1[is] * frintf_x_ddir;
          ub2 = ub2 + actot_dsig * sigpow3[is] / sh2[is];
        }
        for (int32_t is = 0; is < msc; ++is) ab2 = ab2 + fs[is] * sigpow2[is] * frintf_x_ddir / sh2[is];
      } else {
        for (int32_t is = msc - 1; is >= 0; --is) {
          const real actot_dsig = fs[is] * sigpow1[is] * frintf_x_ddir;
          ub2 = ub2 + actot_dsig * sigpow3[is] / sh2[is];
        }
        for (int32_t is = msc - 1; is >= 0; --is) ab2 = ab2 + fs[is] * sigpow2[is] * frintf_x_ddir / sh2[is];
      }
#else
      for (int32_t is = 0; is < msc; ++is) {
        const real actot_dsig = fs[is] * sigpow1[is] * frintf_x_ddir;
        ub2 = ub2 + actot_dsig * sigpow3[is] / sh2[is];
      }
      for (int32_t is = 0; is < msc; ++is) ab2 = ab2 + fs[is] * sigpow2[is] * frintf_x_ddir / sh2[is];
#endif
      if (etot > real(1.e-20)) hs = real(4) * sqrt_r(etot);
      if (ub2 > real(0)) ubot = sqrt_r(ub2);
      if (ub2 > real(0) && ab2 > real(0)) tmbot = pi2 * sqrt_r(ab2 / ub2);
      lane_wit(lane, kTWEtotPos);
      lane_wit(lane, etot > real(1.e-20) ? kTWHsSet : kTWHsTiny);
      if (ub2 > real(0) && ab2 > real(0)) {
        lane_wit(lane, kTWUbotTmbotSet);
      } else {
        out.underflow = true;
        const uint64_t d = pack_first_diag(srank, kPhaseIntgrl, kTCntIntgrlUnderflow, 0);
        if (d < loc_diag) loc_diag = d;
      }
    } else {
      lane_wit(lane, kTWEtotZero);
    }
    cols[static_cast<int64_t>(kColQB) * np + kown] = real(0);
    cols[static_cast<int64_t>(kColUBOT) * np + kown] = ubot;
    cols[static_cast<int64_t>(kColTMBOT) * np + kown] = tmbot;
    cols[static_cast<int64_t>(kColURSELL) * np + kown] = real(0);
    cols[static_cast<int64_t>(kColBIPH) * np + kown] = real(0);
    cols[static_cast<int64_t>(kColHS) * np + kown] = hs;  // swancom1.ftn:3491
    lane_lead_write(lane);
    out.etot = etot;
    out.hs = hs;
    out.ubot = ubot;
    out.tmbot = tmbot;
  }
  // No trailing barrier here in transport-only slice (L0037): no subsequent phase of this slice reads
  // cols or fs; kernel/task completion orders cols before downstream tasks. M1b source routines that
  // read HS/UBOT/TMBOT in parallel MUST add lane.barrier() + lane_lanes_read_lead(lane).
  return out;
}

// --- Structured per-effective-branch metadata (ADR-0006 §1) ----------------------------------------
namespace meta_intgrl {

constexpr AccessDecl kEtotPosAcc[] = {
    {"AC2.own", true, false, "AC2[k]", EpochKind::kSameVisit, kPhasePred, false},
    {"SIGPOW.1_3", true, false, "SIGPOW", EpochKind::kImmutableSpec, -1, false},
    {"SINH2.stencil1", true, false, "SINH2[g,k1]", EpochKind::kDepthEpoch, -1, false},
    {"WS.fs", true, true, "WS.fs", EpochKind::kSameVisit, kPhaseIntgrl, false},
    {"COMPDA.JHS", false, true, "COMPDA[k,JHS]", EpochKind::kSameVisit, kPhaseIntgrl, true},
    {"COMPDA.JUBOT", false, true, "COMPDA[k,JUBOT]", EpochKind::kSameVisit, kPhaseIntgrl, true},
    {"COMPDA.JPBOT", false, true, "COMPDA[k,ALIAS1]", EpochKind::kSameVisit, kPhaseIntgrl, true},
    {"COMPDA.JQB", false, true, "COMPDA[k,JQB]", EpochKind::kSameVisit, kPhaseIntgrl, true},
    {"COMPDA.JURSEL", false, true, "COMPDA[k,JURSEL]", EpochKind::kSameVisit, kPhaseIntgrl, true},
    {"COMPDA.JBIPH", false, true, "COMPDA[k,JBIPH]", EpochKind::kSameVisit, kPhaseIntgrl, true},
};

constexpr AccessDecl kEtotZeroAcc[] = {
    {"AC2.own", true, false, "AC2[k]", EpochKind::kSameVisit, kPhasePred, false},
    {"SIGPOW.2", true, false, "SIGPOW", EpochKind::kImmutableSpec, -1, false},
    {"WS.fs", true, true, "WS.fs", EpochKind::kSameVisit, kPhaseIntgrl, false},
    {"COMPDA.JHS", false, true, "COMPDA[k,JHS]", EpochKind::kSameVisit, kPhaseIntgrl, true},
    {"COMPDA.JUBOT", false, true, "COMPDA[k,JUBOT]", EpochKind::kSameVisit, kPhaseIntgrl, true},
    {"COMPDA.JPBOT", false, true, "COMPDA[k,ALIAS1]", EpochKind::kSameVisit, kPhaseIntgrl, true},
};

constexpr ScratchDecl kScratch[] = {
    {"WS.fs", ResidencyClass::kLatencyTile, kPhaseIntgrl, kPhaseIntgrl},
};

constexpr BranchMeta kBranches[] = {
    {"intgrl", kPhaseIntgrl, "intgrl.etot_pos", "SWAN 41.51 swancom1.ftn:5794-5897,3491 SINTGRL", kEtotPosAcc, 10, kScratch, 1,
     PubPoint::kTaskExit, true, false},
    {"intgrl", kPhaseIntgrl, "intgrl.etot_zero", "SWAN 41.51 swancom1.ftn:5794-5897,3491 SINTGRL", kEtotZeroAcc, 6, kScratch, 1,
     PubPoint::kTaskExit, true, false},
};

}  // namespace meta_intgrl
}  // namespace phys
}  // namespace swg
