// Phase 4b (rescale): RESCALE negative-action removal with row-total conservation (BRESCL).
// Provenance:
//   SWAN 41.51 swancom1.ftn:8289-8326 RESCALE
#pragma once
#include <cstdint>

#include "core/fn.h"
#include "core/handles.h"
#include "core/lane.h"
#include "core/policy.h"
#include "phys/phase_meta.h"
#include "phys/transport_prep.h"
#include "point/tmodel.h"

namespace swg {
namespace phys {

template <class LayoutPolicy, class Lane>
SWG_FN void transport_rescale_freq(int32_t is, int32_t mdc, int32_t idcmin, int32_t idcmax, int32_t srank, BinView<real, LayoutPolicy> own,
                                   Lane& lane, uint32_t& loc_neg_bins, uint32_t& loc_rescaled_rows, uint64_t& loc_diag) {
  // SWAN 41.51 swancom1.ftn:8289-8326 RESCALE (BRESCL): negative action removed, row total conserved
  real atot = real(0), atotp = real(0);
  uint32_t neg_cnt = 0u;
  int32_t min_neg_id = mdc;
  for (int32_t iddum = idcmin; iddum <= idcmax; ++iddum) {
    const int32_t id = t_wrap(iddum, mdc) - 1;
    const real a = own(id, is);
    atot = atot + a;
    if (a < real(0)) {
      ++neg_cnt;
      if (id < min_neg_id) min_neg_id = id;
    } else {
      atotp = atotp + a;
    }
  }
  if (neg_cnt != 0u) {
    loc_neg_bins += neg_cnt;
    ++loc_rescaled_rows;
    const uint64_t d = pack_first_diag(srank, kPhaseRescale, kTCntNegBins, is * mdc + min_neg_id);
    if (d < loc_diag) loc_diag = d;
    lane_wit(lane, kTWRescNeg);
    if (atotp < real(1.e-15)) {
      lane_wit(lane, kTWRescFloor);
      atotp = real(1.e-15);
    }
    const real factor = atot / atotp;
    lane_wit(lane, factor >= real(0) ? kTWRescFacPos : kTWRescFacNeg);
    for (int32_t iddum = idcmin; iddum <= idcmax; ++iddum) {
      const int32_t id = t_wrap(iddum, mdc) - 1;
      if (own(id, is) < real(0)) own(id, is) = real(0);
      if (factor >= real(0)) own(id, is) = factor * own(id, is);
    }
  } else {
    lane_wit(lane, kTWRescNone);
  }
}

// --- Structured per-effective-branch metadata (ADR-0006 §1) ----------------------------------------
namespace meta_rescale {

constexpr AccessDecl kNegAcc[] = {
    {"AC2.own", true, true, "AC2[k]", EpochKind::kSameVisit, kPhaseSolve, true},
};

constexpr AccessDecl kNoneAcc[] = {
    {"AC2.own", true, false, "AC2[k]", EpochKind::kSameVisit, kPhaseSolve, false},
};

constexpr BranchMeta kBranches[] = {
    {"rescale", kPhaseRescale, "rescale.neg", "SWAN 41.51 swancom1.ftn:8289-8326 RESCALE", kNegAcc, 1, nullptr, 0,
     PubPoint::kTaskExit, false, false},
    {"rescale", kPhaseRescale, "rescale.none", "SWAN 41.51 swancom1.ftn:8289-8326 RESCALE", kNoneAcc, 1, nullptr, 0,
     PubPoint::kTaskExit, false, false},
};

}  // namespace meta_rescale
}  // namespace phys
}  // namespace swg
