// Iteration driver for the unified M1-POS / M1-POS+ slice (lanes m1b-m1pos-integrate & m6-fullphys-speed).
// Drives M1PosExec across iterations & 4 sweeps with:
//   - per-iteration JURSEL/JBIPH zeroing when ITRIAD > 0 (swancom1.ftn:1526-1533)
//   - all 5 PRECOR iter-1 overrides & iter-2 restores (swancom1.ftn:1619-1643)
//   - single-owner device INSAC/SWSTPC convergence & active_cases[] retirement (zero heap allocation in loop)
//   - fatal-latch on mid-step D2H/launch error + multi-slot wet-NaN isolation (mirrors TSolver)
//   - fail-closed uncovered-arm check
//   - atomic pack/materialize helpers for all ncols_dev COMPDA columns (including column-1 aliasing)
#pragma once
#include <cstdint>
#include <string>
#include <vector>

#include "point/m1pos_exec.h"
#include "point/tsolve.h"

namespace swg {

struct M1PosSolveConfig {
  int32_t order = kOrderLevels;
  uint32_t seed = 1;
  int32_t force_iterations = 0;  // 0 = SWAN stopping rule (SWSTPC + ITERMX)
  int32_t canary = kM1CanaryNone;
  bool frozen_p = true;
  int32_t adddis_path = kM1AdddisPathAuto;
  int32_t conv_mutant = kConvMutNone;
  std::vector<int32_t> initial_active;  // empty = 0..ncase-1
};

struct M1PosPrecorAttest {
  int32_t iter = 0;
  bool precor = false;
  int32_t iwind = 0;
  int32_t iwcap = 0;
  int32_t iquad = 0;
  real pn20 = real(0);
  real pn30 = real(0);
};

class M1PosSolver {
 public:
  M1PosSolver(const M1PosInput& in, const M1PosTables& tab, M1PosExec* ex, const M1PosSolveConfig& cfg, int32_t ncase = 1);

  bool begin(std::string* err);
  bool begin_iteration(std::string* err);
  bool sweep(int s, std::string* err);
  bool end_iteration(std::string* err);
  bool finish(std::string* err);
  bool run(std::string* err);

  bool all_finished() const { return active_list_.empty(); }
  bool is_fatal() const { return fatal_; }
  const std::string& fatal_error() const { return fatal_err_; }
  int32_t iteration() const { return iter_; }
  int32_t iters_begun(int32_t c) const { return begun_[static_cast<size_t>(c)]; }
  int32_t iters_done(int32_t c) const { return static_cast<int32_t>(log_[static_cast<size_t>(c)].size()); }
  int32_t case_status(int32_t c) const { return case_status_[static_cast<size_t>(c)]; }
  bool case_failed(int32_t c) const { return case_status_[static_cast<size_t>(c)] == kCaseFailedNonFinite; }
  int64_t case_nonfinite(int32_t c) const { return case_nonfinite_[static_cast<size_t>(c)]; }
  int32_t case_fail_iter(int32_t c) const { return case_fail_iter_[static_cast<size_t>(c)]; }
  const std::vector<TIterRecord>& log(int32_t c) const { return log_[static_cast<size_t>(c)]; }
  const std::vector<M1PosPrecorAttest>& precor_attest() const { return attest_; }
  int64_t order_sweeps() const { return order_sweeps_; }
  int64_t order_displaced() const { return order_displaced_; }

  // Pack host COMPDA into [ncols_dev][npoint] device buffer
  void pack_m1cols(const float* compda, real* devcols) const;
  // Atomically stage DELHS/DELTM (outside loop) and write [ncols_dev][npoint] + JDHS/JDTM back into host COMPDA
  // in exact SWAN order. Leaves caller `compda` untouched on error. [[nodiscard]] (review m6-fullphys-speed B1, lane
  // m2-post29-debt): a false return means `compda` still holds the pre-solve columns and must not be published.
  [[nodiscard]] bool materialize(int32_t icase, const real* devcols, int32_t iters_begun, int32_t iters_done, float* compda,
                   std::string* err = nullptr, const uint8_t* conv_mask_override = nullptr) const;

 private:
  bool make_orders(std::string* err);

  const M1PosInput& in_;
  const M1PosTables& tab_;
  M1PosExec* ex_ = nullptr;
  M1PosSolveConfig cfg_{};
  int32_t ncase_ = 1;
  int32_t iter_ = 0;
  bool dev_conv_ = false;
  bool fatal_ = false;
  std::string fatal_err_;
  uint32_t zero_mask_ = 0;
  ConvParams conv_params_{};
  std::vector<uint8_t> wet_, visited_;
  std::vector<TConv> conv_;
  std::vector<ConvCaseSummary> conv_sum_;
  mutable std::vector<real> delhs_tmp_, deltm_tmp_;
  std::vector<std::vector<TIterRecord>> log_;
  std::vector<M1PosPrecorAttest> attest_;
  std::vector<int32_t> begun_;
  std::vector<real> mom_;
  std::vector<int32_t> active_list_;
  std::vector<uint8_t> case_active_;
  std::vector<int32_t> case_status_;
  std::vector<int64_t> case_nonfinite_;
  std::vector<int32_t> case_fail_iter_;
  std::vector<int32_t> order_[4];
  std::vector<int32_t> topo_at_, topo_indeg_, topo_ready_, topo_succ_, topo_sptr_;
  int64_t order_sweeps_ = 0;
  int64_t order_displaced_ = 0;
};

}  // namespace swg
