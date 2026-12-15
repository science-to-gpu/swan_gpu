// Stage-2 Full-SWAN Structured Executor — CPU-only stub when SWG_CUDA=OFF.
// Lane stage2-s2-structured (M-S2W1).
#include "s2/s2_exec.h"

#include "s2/s2_case.h"

namespace swg {
namespace s2 {

bool s2_cuda_available() { return false; }

bool s2_solve_cuda(const S2Case& c, S2State* state, std::string* err, uint32_t /*perm_seed*/) {
  return s2_solve_cuda_xnl(c, S2XnlRunOptions{}, state, err, 0u);
}

bool s2_solve_cuda_xnl(const S2Case& c, const S2XnlRunOptions& /*xopt*/, S2State* state, std::string* err,
                       uint32_t /*perm_seed*/, S2IterLog* /*log*/) {
  if (!state) {
    if (err) *err = "s2_solve_cuda: null state pointer";
    return false;
  }
  if (!s2_admissible(c, err)) return false;
  if (err) *err = "s2_solve_cuda: built without CUDA support";
  return false;
}

bool s2_solve_prepared_cuda(const S2PreparedCase& pc, const S2StepInput& in, S2State* state, S2IterLog* /*log*/,
                            std::string* err) {
  if (!state) {
    if (err) *err = "s2_solve_prepared_cuda: null state pointer";
    return false;
  }
  if (!s2_step_admissible(pc, in, err)) return false;
  if (err) *err = "s2_solve_prepared_cuda: built without CUDA support";
  return false;
}

}  // namespace s2
}  // namespace swg
