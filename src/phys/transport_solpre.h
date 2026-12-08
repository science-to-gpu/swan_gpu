// Phase 3b (solpre): SOLPRE off-sector identity rows (.NOT.FULCIR, PNUMS(30) = 0).
// Provenance:
//   SWAN 41.51 swancom1.ftn:6204-6217 SOLPRE
#pragma once
#include <cstdint>

#include "core/fn.h"
#include "core/lane.h"
#include "core/policy.h"
#include "phys/phase_meta.h"
#include "phys/workspace.h"
#include "point/tmodel.h"

namespace swg {
namespace phys {

template <class LayoutPolicy, class Lane>
SWG_FN void transport_solpre_bin(int32_t id, int32_t is, int32_t fulcir, BinView<const real, LayoutPolicy> own, const real* mask, Lane& lane,
                                 real& imatra, real& imatda, real& imatla, real& imatua) {
  // SWAN 41.51 swancom1.ftn:6204-6217 SOLPRE (.NOT.FULCIR; PNUMS(30) = 0): identity rows off-sector
  if (!fulcir && mask[id] == real(0)) {
    lane_wit(lane, kTWSolpreIdent);
    imatla = real(0);
    imatda = real(1);
    imatua = real(0);
    imatra = own(id, is);
  }
}

// --- Structured per-effective-branch metadata (ADR-0006 §1) ----------------------------------------
namespace meta_solpre {

constexpr AccessDecl kIdentAcc[] = {
    {"WS.mask", true, false, "WS.mask", EpochKind::kSameVisit, kPhasePrep, false},
    {"AC2.own", true, false, "AC2[k]", EpochKind::kSameVisit, kPhasePred, false},
    {"WS.ra_da_la_ua", true, true, "WS.matrix", EpochKind::kSameVisit, kPhaseAction, false},
};

constexpr AccessDecl kFulcirAcc[] = {
    {"WS.ra_da_la_ua", true, false, "WS.matrix", EpochKind::kSameVisit, kPhaseAction, false},
};

constexpr BranchMeta kBranches[] = {
    {"solpre", kPhaseSolpre, "solpre.ident", "SWAN 41.51 swancom1.ftn:6204-6217 SOLPRE", kIdentAcc, 3, nullptr, 0,
     PubPoint::kTaskBarrier, false, true},
    {"solpre", kPhaseSolpre, "solpre.fulcir", "SWAN 41.51 swancom1.ftn:6204-6217 SOLPRE", kFulcirAcc, 1, nullptr, 0,
     PubPoint::kTaskBarrier, false, false},
};

}  // namespace meta_solpre
}  // namespace phys
}  // namespace swg
