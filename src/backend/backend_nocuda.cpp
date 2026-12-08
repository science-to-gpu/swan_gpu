// Build without the cuda backend (cpu presets): no CUDA symbol, no CUDA context.
#include "backend/backend.h"

namespace swg {
std::unique_ptr<Backend> make_cuda_backend() { return nullptr; }
std::unique_ptr<Backend> make_cuda_backend(const ExecConfig&, std::string* err) {
  if (err) *err = "backend 'cuda' is not part of this build";
  return nullptr;
}
bool have_cuda_backend() { return false; }
bool run_empty_pointfn_cuda_smoke(int32_t, int32_t, int32_t, int32_t*, uint64_t*, std::string* err) {
  if (err) *err = "backend 'cuda' is not part of this build";
  return false;
}
}  // namespace swg
