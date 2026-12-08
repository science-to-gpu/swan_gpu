// Solve driver of the transport slice: SWCOMP's iteration loop (SWAN 41.51 swancom1.ftn:1487-2345)
// around the executor — per-iteration zero list, four sweeps, convergence record, SWSTPC, stop test.
// Host side; the device does the sweeps and the two raw moments per point.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

#include "point/tcase.h"
#include "point/texec.h"

namespace swg {

// execution order of the tasks of a sweep
enum : int32_t {
  kOrderLevels = 0,    // level by level, table order inside a level (the schedule itself)
  kOrderSerial = 1,    // the oracle's serial rank (cpu)
  kOrderShuffled = 2,  // level by level, random order inside every level (cpu)
  kOrderTopo = 3,      // random topological order of the read-after-write graph (cpu)
};

struct TSolveConfig {
  int32_t order = kOrderLevels;
  uint32_t seed = 1;
  int32_t kernel_mutant = 0;
  int32_t conv_mutant = 0;       // kConvMut* (gate deletion test for device INSAC/SWSTPC)
  int32_t force_iterations = 0;  // > 0: run exactly this many iterations (lockstep), no stop test
  std::vector<int32_t> initial_active;  // empty = all 0..ncase-1; otherwise explicit active slots
  // kTCntIntgrlUnderflow (SINTGRL ETOT > 0 with UB2 or AB2 not positive; UBOT / TMBOT keep 0. as in
  // swancom1.ftn SINTGRL) counts as a covered arm in finish(). Set ONLY by the coastal slice (tsession.cpp
  // coastal_), matching M1-POS / windcap / batch (m1pos_model.h kM1Uncovered, FINDINGS E38: rot-lin0 0/2,881,152
  // bit diffs vs serial). The event is still counted and reported; every other kTUncovered arm still fails
  // the solve closed. Pure transport (default false) keeps it uncovered (gate_m1a.py).
  bool cover_intgrl_underflow = false;
};

struct TIterRecord {
  int32_t iter = 0, iaccur = 0, wetgrd = 0;
  float accur = 0;
  float ratio = 0;          // REAL(IACCUR)*10000./REAL(WETGRD) before CEILING (swancom1.ftn SWSTPC)
  bool stop = false;        // the stop test of this iteration (swancom1.ftn:2348)
  int64_t nonfinite = 0;    // wet points with a non-finite moment (must be 0)
};

// convergence state of one case (HSAC*/SACC* of SWCOMP)
struct TConv {
  std::vector<float> hsac0, hsac1, hsac2, sacc0, sacc1, sacc2, hsdifc, tmdifc, delhs, deltm;
};

class TSolver {
 public:
  TSolver(const TInput& in, const TTables& tab, TExec* ex, const TSolveConfig& cfg, int32_t ncase);
  // solve entry: convergence arrays initialised, INSAC on the state the device holds
  bool begin(std::string* err);
  bool begin_iteration(std::string* err);  // next iteration for every unfinished case: zero list
  bool sweep(int s, std::string* err);
  bool end_iteration(std::string* err);    // moments, SWSTPC, stop test
  // end of the solve: fails when an arm of the point kernel without a fixture was taken (kTUncovered)
  bool finish(std::string* err);
  bool run(std::string* err);              // to the end of the solve, finish() included
  bool all_finished() const { return active_list_.empty(); }
  bool finished(int32_t icase) const {
    return icase < 0 || icase >= ncase_ || case_active_[static_cast<size_t>(icase)] == 0;
  }
  int32_t active_count() const { return static_cast<int32_t>(active_list_.size()); }
  const std::vector<int32_t>& active_cases() const { return active_list_; }
  int32_t case_status(int32_t icase) const {
    return (icase >= 0 && icase < ncase_) ? case_status_[static_cast<size_t>(icase)] : kCaseFailedDevice;
  }
  bool case_failed(int32_t icase) const {
    const int32_t st = case_status(icase);
    return st == kCaseFailedNonFinite || st == kCaseFailedUncovered || st == kCaseFailedDevice;
  }
  int64_t case_nonfinite(int32_t icase) const {
    return (icase >= 0 && icase < ncase_) ? case_nonfinite_[static_cast<size_t>(icase)] : 0;
  }
  int32_t failed_count() const {
    int32_t n = 0;
    for (int32_t c = 0; c < ncase_; ++c)
      if (case_failed(c)) ++n;
    return n;
  }
  bool is_fatal() const { return fatal_; }
  const std::string& fatal_error() const { return fatal_err_; }
  int32_t iteration() const { return iter_; }
  const std::vector<TIterRecord>& log(int32_t icase) const { return log_[static_cast<size_t>(icase)]; }
  const TConv& conv(int32_t icase) const { return conv_[static_cast<size_t>(icase)]; }
  // COMPDA(MCGRD,MCMVAR) as the oracle holds it at this point of the solve. On input `compda` holds
  // the solve-entry values; `devcols` = the device columns of the case ([kNumCols][npoint]).
  // `iters_begun` / `iters_done`: iterations of this case whose zero list / SWSTPC have run.
  // Atomic staging: downloads DELHS/DELTM into staging buffers BEFORE mutating `compda`; returns
  // false without touching `compda` on any copy failure, poisoned solver, or failed case slot.
  bool materialize(int32_t icase, const real* devcols, int32_t iters_begun, int32_t iters_done, float* compda,
                   std::string* err = nullptr) const;
  int32_t iters_begun(int32_t icase) const { return begun_[static_cast<size_t>(icase)]; }
  int32_t iters_done(int32_t icase) const { return static_cast<int32_t>(log_[static_cast<size_t>(icase)].size()); }
  uint32_t zero_colmask() const { return zero_mask_; }
  // execution order of sweep s in this iteration (empty = level order)
  const std::vector<int32_t>& order(int s) const { return order_[s]; }
  // attestation of a non-level order: sweeps that ran with an explicit order, tasks not at their level-order position
  int64_t order_sweeps() const { return order_sweeps_; }
  int64_t order_displaced() const { return order_displaced_; }

 private:
  bool make_orders(std::string* err);
  int64_t order_sweeps_ = 0, order_displaced_ = 0;
  const TInput& in_;
  const TTables& tab_;
  TExec* ex_;
  TSolveConfig cfg_;
  int32_t ncase_ = 1, iter_ = 0;
  bool dev_conv_ = false;
  bool fatal_ = false;
  std::string fatal_err_;
  std::vector<int32_t> active_list_;   // preallocated (capacity ncase_); ZERO alloc in loop!
  std::vector<uint8_t> case_active_;   // [ncase_] 1 = active, 0 = retired
  std::vector<int32_t> case_status_;   // [ncase_] CaseStatus per slot
  std::vector<int64_t> case_nonfinite_;  // [ncase_] wet nonfinite count on failed slot
  std::vector<int32_t> case_fail_iter_;  // [ncase_] iteration where slot failed
  uint32_t zero_mask_ = 0;
  ConvParams conv_params_{};
  std::vector<uint8_t> wet_, visited_;
  mutable std::vector<TConv> conv_;
  std::vector<real> mom_;  // used only when !dev_conv_ (legacy CExec/WExec)
  std::vector<ConvCaseSummary> conv_sum_;
  mutable std::vector<real> delhs_tmp_, deltm_tmp_;
  std::vector<std::vector<TIterRecord>> log_;
  std::vector<int32_t> begun_;
  std::vector<int32_t> order_[4];
  // work arrays of the random topological order, sized once (no allocation in the iteration loop)
  std::vector<int32_t> topo_at_, topo_indeg_, topo_ready_, topo_succ_, topo_sptr_;
};

// INSAC / SWSTPC on the raw moments of one case (exposed for the unit test)
void transport_insac(const TInput& in, const uint8_t* wet, const uint8_t* visited, const real* mom, TConv* c);
void transport_swstpc(const TInput& in, const uint8_t* wet, const uint8_t* visited, const real* mom, TConv* c, TIterRecord* rec);

}  // namespace swg
