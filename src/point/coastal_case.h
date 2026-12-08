// Host side of the coastal slice (lane m1b-coastal-core): the inputs the coastal sources read beyond the
// transport input, the admission predicate, and the run tables (FAC4WW constants, AF11, SBOT factors,
// ADDDIS column map). The transport input/tables (tcase.h) are reused unchanged.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

#include "point/coastal_model.h"
#include "point/tcase.h"

namespace swg {

struct CInput {
  TInput t;                                     // load_tinput()
  std::vector<float> pbot, psurf, pquad, ptriad;  // option vectors (SWAN 41.51 swmod1.ftn)
  int32_t ifrsrf = -1, idisrf = -1, varfr = -1;   // -1: not exported by the host
  // ADDDIS targets in statement order (coastal_model.h kCSt*), then JLEAK
  int32_t jstmt[kCNumStmt] = {};
  int32_t jleak = 0;
};

// load_tinput() plus the coastal entries (PBOT, PSURF, PQUAD, PTRIAD, IFRSRF, IDISRF, VARFR, the ADDDIS
// column indices). Validates shapes and finiteness of what it copies.
bool load_cinput(const EntrySource& src, CInput* in, std::string* err);

// True only for configurations every branch of which is covered by an oracle fixture of this lane:
// IBOT in {0,1}, ISURF in {0,1}, IQUAD in {0,2} with at least one of them active, no wind/whitecapping/
// triads, stationary (NSTATC = 0), every transport condition (transport_admissible on the same input with the
// coastal options masked), and the coastal column/option conditions. Validates the current arrays.
bool coastal_admissible(const CInput& in, std::string* why);

struct CTables {
  CParams cp;
  std::vector<real> dep2;          // [npoint]
  std::vector<SbotEntry> sbot;     // [npoint][msc] (IBOT = 1)
  std::vector<real> af11;          // [ischg]
  std::vector<int32_t> xcol_j;     // COMPDA column (1-based) of every xslot
  int32_t ws_reals = 0;            // workspace reals of one task
  int64_t sbot_on = 0;             // (wet point, IS) entries with KD < 10
  int64_t percir_tasks = 0, sector_tasks = 0;
};

// FAC4WW (swancom4.ftn:237-454) in the oracle's operation order, host libm (cmake/oracle_pin.txt).
// Fills the SWSNL2 part of *cp and AF11(1..ISCHG).
bool coastal_fac4ww(const CInput& in, CParams* cp, std::vector<real>* af11, std::string* err);

// Builds the run tables from an admitted input and its transport tables. Fails closed on every per-task
// condition without a fixture (RANGE4 error line, compact-bound or MOD-argument violations).
bool build_coastal_tables(const CInput& in, const TTables& tab, CTables* out, std::string* err);

// D1 replay / gate helper: the coastal counters that fail a solve closed (kCUncovered), with names.
std::string coastal_uncovered_events(const unsigned long long cnt[kCNumCounters]);

}  // namespace swg
