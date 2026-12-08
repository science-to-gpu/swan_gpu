// Transport point kernel forwarding header (m1a-tmpl, ADR-0006 §1).
// The point kernel is now cleanly decomposed into named SWAN 41.51 phase headers under src/phys/:
//   phase_meta.h, workspace.h, transport_prep.h, transport_pred.h, transport_intgrl.h,
//   transport_action.h, transport_solpre.h, transport_solmat.h, transport_rescale.h,
//   transport_point.h.
#pragma once
#include "phys/transport_point.h"

namespace swg {

// Compatibility wrappers for the transport witness barrier-discipline contract (tests/m1a/m1a_admit.cpp).
template <class Lane>
SWG_FN void t_wit(const Lane& l, int32_t id) {
  lane_wit(l, id);
}
template <class Lane>
SWG_FN void t_lead_write(const Lane& l) {
  lane_lead_write(l);
}
template <class Lane>
SWG_FN void t_lanes_read_lead(const Lane& l) {
  lane_lanes_read_lead(l);
}
template <class Lane>
SWG_FN void t_lead_read(const Lane& l) {
  lane_lead_read(l);
}
inline void t_lanes_read_lead(const WitnessLane& l) {
  if (l.lead_dirty && l.w) l.w[l.barrier_err_slot > 0 ? l.barrier_err_slot : kTNumWitness] += 1ull;
}
inline void t_lead_read(const WitnessLane& l) {
  if (l.lanes_dirty && l.w) l.w[l.barrier_err_slot > 0 ? l.barrier_err_slot : kTNumWitness] += 1ull;
}

}  // namespace swg
