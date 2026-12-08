// Phase spill replay & differential snapshot driver (ADR-0006 §1, §4).
//
// NEVER linked into swgcore, swgcore_prod, libswg_host.so, or libswg_host_prod.so!
// Compile-time split (ADR-0006 §4, B4 closure):
//   - Default / shipped (swg_spill_ro / swg_spill_ro_prod -> swg-replay / swg-replay-prod):
//     SpillReadOnly + PhaseSpillSinkRO ONLY; ZERO corrupt_* fields or mutation branches compiled!
//   - Validation-only (SWG_VALIDATION_MUTANTS=1 -> swg_spill_val -> swg-replay-val / test_tmpl_spill):
//     SpillPhase + PhaseSpillSink with corrupt_* fault-injection fields.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

#include "phys/workspace.h"
#include "point/tcase.h"
#include "point/tmodel.h"

namespace swg {

struct SpillRunOptions {
  std::string backend = "cpu";  // cpu | cuda
  std::string layout = "dir";   // dir | freq
  int32_t device_ordinal = 0;
  bool spill = true;            // true = SpillReadOnly/SpillPhase, false = NoSpill (for bitwise parity proof)
  int32_t logical_id = 0;
  int32_t resident_slot = 0;
  int32_t compact_ordinal = 0;
  uint64_t generation = 0;
  int32_t step = 0;
  int32_t iter = 1;
  int32_t sweep = 0;            // 0..3
#if defined(SWG_VALIDATION_MUTANTS) && SWG_VALIDATION_MUTANTS
  // Validation-only phase corruption / missing-handoff mutant injection (0 = none)
  int32_t corrupt_phase = 0;    // phys::kPhase*
  int32_t corrupt_bin = 0;
  real corrupt_delta = real(0);
  int32_t corrupt_zero = 0;
#endif
};

struct SpillSnapshot {
  std::string fp_profile;       // "strict" | "prod"
  std::string backend;
  std::string layout;
  int32_t mdc = 0, msc = 0, nbins = 0;
  phys::PhaseSpillHeader header{};
  // Canonical DirFast per-phase buffers
  std::vector<real> prep_mask;    // [mdc]
  std::vector<real> prep_ca;      // [msc]
  std::vector<real> prep_cx;      // [msc]
  std::vector<real> prep_cy;      // [msc]
  std::vector<real> pred_ac2;     // [nbins]
  std::vector<real> intgrl_ac2;   // [nbins]
  std::vector<real> intgrl_cols;  // [kNumCols]
  std::vector<real> action_mat;   // [4 * nbins]
  std::vector<real> solpre_mat;   // [4 * nbins]
  std::vector<real> solve_ac2;    // [nbins]
  std::vector<real> rescale_ac2;  // [nbins]
  std::vector<real> exit_ac2;     // [nbins]
  std::vector<real> exit_cols;    // [kNumCols]
  // Actual post-task output state (populated for BOTH SpillPhase and NoSpill)
  std::vector<real> final_ac2;    // [nbins]
  std::vector<real> final_cols;   // [kNumCols]
  unsigned long long final_counts[kTNumCounters] = {};
  uint64_t final_first_diag = kNoDiagPacked;
};

struct PhaseDiffEntry {
  std::string phase;
  std::string field;
  int64_t total_words = 0;
  int64_t bit_diffs = 0;
  int64_t first_bin = -1;
  real first_a = real(0), first_b = real(0);
  double max_abs = 0.0;
  double max_rel = 0.0;
  uint32_t max_ulp = 0;
};

struct SpillDiffReport {
  std::string profile_a, profile_b;
  std::string first_phase, first_field;
  int64_t first_bin = -1;
  int64_t total_bit_diffs = 0;
  int64_t event_flips = 0;
  std::vector<std::string> event_flip_notes;
  std::vector<PhaseDiffEntry> phases;
};

bool run_task_spill_cpu(const TInput& in, const TTables& tab, const TTask& t, const TParams& p, const real* ac2_in, const real* ac1_in,
                        const real* cols_in, const SpillRunOptions& opt, SpillSnapshot* out, std::string* err);

bool run_task_spill_cuda(const TInput& in, const TTables& tab, const TTask& t, const TParams& p, const real* ac2_in, const real* ac1_in,
                         const real* cols_in, const SpillRunOptions& opt, SpillSnapshot* out, std::string* err);

bool run_task_spill(const TInput& in, const TTables& tab, const TTask& t, const TParams& p, const real* ac2_in, const real* ac1_in,
                    const real* cols_in, const SpillRunOptions& opt, SpillSnapshot* out, std::string* err);

bool write_spill_snapshot(const std::string& path, const SpillSnapshot& snap, std::string* err);
bool read_spill_snapshot(const std::string& path, SpillSnapshot* snap, std::string* err);
SpillDiffReport diff_spill_snapshots(const SpillSnapshot& a, const SpillSnapshot& b);
std::string spill_diff_json(const SpillDiffReport& r);

}  // namespace swg
