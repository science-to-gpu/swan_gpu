// Structured case data read from a capsule: grid, visitation metadata, spectral dimensions, dry mask.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

#include "capsule/capsule.h"
#include "sched/sched.h"

namespace swg {

struct CaseData {
  sched::StructGrid grid;            // kgrpnt points into the capsule
  sched::SweepBounds sweep[4];       // as exported by the host (SWEEP.*)
  int32_t mdc = 0, msc = 0, mcmvar = 0;
  int32_t propsc = 0;                // PROPSC: 1 BSBT, 2 SORDUP, 3 S&L
  bool slot1_zero = false;           // AC2(:,:,1) and COMPDA(1,JHS) are all +0 at dispatch
  int32_t jhs = 0;                   // COMPDA column of JHS (1-based)
  std::vector<uint8_t> dry;          // per compressed point (index k-1): COMPDA(k,JDP2) <= DEPMIN
  const float* ac2 = nullptr;        // AC2(MDC,MSC,MCGRD) at dispatch, points into the capsule
};

// Validates dimensions and cross-checks the host's sweep bounds against the independent serial
// derivation (sched::serial_sweep_bounds). Refuses unstructured capsules and anything inconsistent.
bool load_case(const Capsule& c, CaseData* out, std::string* err);

}  // namespace swg
