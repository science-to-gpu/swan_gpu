// V2 lockstep (design §6): the solve of a capsule runs on a chosen executor next to the recorded
// state of the instrumented oracle (a second process; savepoint file with the full state after every
// sweep). After every sweep AC2 and the whole COMPDA table are compared bit for bit, after every
// iteration the convergence record. Two modes: free-running (errors would accumulate) and
// resynchronised (every sweep starts from the oracle's state, so each sweep is judged on its own).
#pragma once
#include <cstdint>
#include <string>
#include <vector>

#include "point/swgsp.h"
#include "point/tcase.h"
#include "point/texec.h"
#include "point/tsolve.h"

namespace swg {

struct LockstepOptions {
  int32_t isolve = 1;
  std::string backend = "cpu";  // cpu | cuda
  std::string executor = "levels";  // cuda: levels|graph|coop|queue; cpu: levels|serial|shuffled|topo
  std::string mapping = "cta";      // cuda: cta|warp|hybrid
  std::string layout = "dir";       // dir | freq
  int32_t device_ordinal = 0;
  int32_t max_slots = 0;
  TSolveConfig solve;
  bool resync = false;
  bool layout_freq = false;     // compat alias for layout = "freq"
  int32_t max_report = 6;
};

struct LockstepReport {
  int32_t iterations_oracle = 0, iterations_run = 0;
  int64_t sweeps = 0;
  int64_t ac2_words = 0, ac2_mismatch = 0;
  int64_t compda_words = 0, compda_mismatch = 0, masked_q1 = 0;
  int64_t conv_checks = 0, conv_mismatch = 0;
  int64_t visit_checks = 0, visit_mismatch = 0;
  int64_t record_errors = 0;       // missing / duplicate / extra oracle records of the solve
  int64_t nonfinite = 0;           // non-finite words met in a compared array (either side)
  int64_t uncovered = 0;           // 1 when the solve took an arm of the kernel without a fixture (TSolver::finish)
  int64_t iter_state_words = 0;    // words of iter.AC2 + iter.COMPDA compared (state after the convergence step)
  int64_t level_launches_expected = 0;  // iterations x levels of the four sweeps (the cuda executor launches once per level)
  int64_t order_sweeps = 0, order_displaced = 0;  // attestation of the task order that ran (TSolver::order_sweeps/displaced)
  bool same_iterations = false;
  std::vector<float> accur;        // ACCUR per iteration as computed here
  std::vector<std::string> first;  // first divergences
  uint32_t final_crc = 0;          // CRC-32 of the final AC2 + COMPDA (JQB column excluded)
  unsigned long long counters[kTNumCounters] = {};
  TExecReport exec;
  int64_t mismatches() const {
    return ac2_mismatch + compda_mismatch + conv_mismatch + visit_mismatch + record_errors + nonfinite + uncovered + (same_iterations ? 0 : 1);
  }
};

bool lockstep(const TInput& in, const TTables& tab, const SpFile& sp, const LockstepOptions& opt, LockstepReport* rep, std::string* err);
std::string lockstep_json(const LockstepReport& r);
std::string texec_report_json(const TExecReport& r);

std::unique_ptr<TExec> make_texec(const std::string& backend, std::string* err);
// device columns of a COMPDA table: [kNumCols][npoint]
void extract_cols(const TInput& in, const float* compda, std::vector<real>* cols);

}  // namespace swg
