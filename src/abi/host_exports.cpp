// libswg_host.so / libswg_host_prod.so anchor translation unit.
// Enforces ADR-0006 §4 K8 one-DSO-per-process diagnostic on load (C ABI calls also fail closed
// with SWG_ERR_STATE whenever > 1 libswg_host DSO is present in the address space).
#include <cstdio>
#include <string>

#include "abi/dso_guard.h"
#include "abi/swg.h"
#include "core/policy.h"

namespace {
__attribute__((constructor)) void swg_host_dso_load_check() {
  std::string err;
  if (!swg::check_single_dso_in_process(&err)) {
    std::fprintf(stderr, "[libswg:%s] %s\n", swg::ActiveFpProfile::name(), err.c_str());
  }
}
}  // namespace

extern "C" int32_t swg_host_anchor_unused(void);
extern "C" int32_t swg_host_anchor_unused(void) { return swg_abi_version(); }
