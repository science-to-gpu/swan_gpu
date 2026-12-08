// Lane m1b-nl-triad: CUDA V0 runner stub for builds without the cuda backend.
#include "point/nl_v0.h"

namespace swg {
bool nl_v0_run_cuda(const NlV0Data&, const std::string&, int32_t, int32_t, NlV0Result*, double*, std::string* err) {
  if (err) *err = "nl_v0: built without CUDA";
  return false;
}
}  // namespace swg
