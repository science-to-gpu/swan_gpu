// Phase 1 (pred): SPREDT first-guess predictor (stationary cold start ITER=1, ICOND!=4).
// Provenance:
//   SWAN 41.51 swancom1.ftn:3455-3465 SWOMPU (predictor trigger & JHS=0 overwritten by SINTGRL)
//   SWAN 41.51 swancom5.ftn:4574-4602 SPREDT (regular grid branch, NUMOBS=0: TCF=1.)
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

template <class LayoutPolicy, class Lane>
SWG_FN void transport_pred_run(const TTaskGeom& g, const TTaskState& st, int32_t mdc, int32_t nb, BinView<real, LayoutPolicy> own,
                               BinView<const real, LayoutPolicy> u2, BinView<const real, LayoutPolicy> u3, const real* cg1, const real* ecos,
                               const real* esin, const PointWorkspace<LayoutPolicy>& ws, Lane& lane, uint32_t& loc_pred_clamp,
                               uint64_t& loc_diag) {
  const real rdx0 = g.rdx[0], rdx1 = g.rdx[1], rdy0 = g.rdy[0], rdy1 = g.rdy[1];
  const int32_t idcmin = st.idcmin, idcmax = st.idcmax;
  const int32_t srank = g.rank;
  const real* const mask = ws.mask;
  lane.for_bins(nb, [&](int32_t bi) {
    const int32_t is = bi / mdc, id = bi - is * mdc;
    if (!t_in_sector(id + 1, idcmin, idcmax, mdc)) return;
    if (mask[id] == real(0)) return;
    const real cax = cg1[is] * ecos[id];
    const real cay = cg1[is] * esin[id];
    const real cden = rdx0 * cax + rdy0 * cay;
    const real cnum = (rdx0 + rdx1) * cax + (rdy0 + rdy1) * cay;
    const real weig1 = cden / cnum;
    const real weig2 = real(1) - weig1;
    const real fac_a = weig1 * u2(id, is);
    const real fac_b = weig2 * u3(id, is);
    const real s = fac_a + fac_b;
    // MAX(0., s) as gfortran evaluates it: s if s > 0, else +0 (also for NaN)
    if (s > real(0)) {
      lane_wit(lane, kTWPredPos);
      own(id, is) = s;
    } else {
      if (s < real(0)) {
        ++loc_pred_clamp;
        const uint64_t d = pack_first_diag(srank, kPhasePred, kTCntPredClamp, bi);
        if (d < loc_diag) loc_diag = d;
      } else {
        lane_wit(lane, kTWPredZero);
      }
      own(id, is) = real(0);
    }
  });
  lane.barrier();
}

// --- Structured per-effective-branch metadata (ADR-0006 §1) ----------------------------------------
namespace meta_pred {

constexpr AccessDecl kPredOnAcc[] = {
    {"WS.mask", true, false, "WS.mask", EpochKind::kSameVisit, kPhasePrep, false},
    {"TTaskGeom.rdx_rdy", true, false, "TTaskGeom[t]", EpochKind::kGridGeom, -1, false},
    {"CGO.stencil1", true, false, "CGO[g,k1]", EpochKind::kDepthEpoch, -1, false},
    {"SPCDIR.ecos_esin", true, false, "SPCDIR", EpochKind::kImmutableSpec, -1, false},
    {"AC2.upwind2", true, false, "AC2[k2]", EpochKind::kSerialUpwind, -1, true},
    {"AC2.upwind3", true, false, "AC2[k3]", EpochKind::kSerialUpwind, -1, true},
    {"AC2.own", false, true, "AC2[k]", EpochKind::kSameVisit, kPhasePred, true},
};

constexpr AccessDecl kPredOffAcc[] = {
    {"CaseState.predictor", true, false, "CaseState[c]", EpochKind::kIterStart, -1, false},
};

constexpr BranchMeta kBranches[] = {
    {"pred", kPhasePred, "pred.on", "SWAN 41.51 swancom1.ftn:3455-3465,swancom5.ftn:4574-4602 SPREDT", kPredOnAcc, 7, nullptr, 0,
     PubPoint::kTaskBarrier, false, true},
    {"pred", kPhasePred, "pred.off", "SWAN 41.51 swancom1.ftn:3455 SWOMPU", kPredOffAcc, 1, nullptr, 0, PubPoint::kNone, false, false},
};

}  // namespace meta_pred
}  // namespace phys
}  // namespace swg
