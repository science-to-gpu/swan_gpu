// Validation hooks provider (ADR-0002 row 2): the ONLY place that reads the hook variables. Linked
// into validation targets (same production objects + this object); never into a release target.
#include <cstdlib>

#include "abi/hooks.h"

namespace {

std::string env(const char* name, const char* dflt = "") {
  const char* v = std::getenv(name);
  return (v && *v) ? std::string(v) : std::string(dflt);
}

void read_hooks(swg::ValidationHooks* h) {
  h->admit_implemented = env("SWG_ADMIT") == "implemented";
  h->mutant = env("SWG_M1A_MUTANT");
  h->order = env("SWG_M1A_ORDER");
  h->seed = static_cast<uint32_t>(std::strtoul(env("SWG_M1A_SEED", "1").c_str(), nullptr, 10));
  h->fail_iter = std::strtol(env("SWG_M1A_FAIL_ITER", "0").c_str(), nullptr, 10);
  h->fail_dispatch = std::strtol(env("SWG_M1A_FAIL_DISPATCH", "0").c_str(), nullptr, 10);
  h->bridge_audit = env("SWG_BRIDGE_AUDIT", "0") == "1";
  h->force_upload = env("SWG_BRIDGE", "device") == "upload";
  h->seam = env("SWG_TEST_SEAM");
  h->seam_norestore = h->seam == "scribble-norestore";
  h->m1pos_backend = env("SWG_BACKEND");
  h->m1pos_executor = env("SWG_M1POS_EXECUTOR");
  h->m1pos_mapping = env("SWG_M1POS_MAPPING");
  h->m1pos_counters_fault = env("SWG_M1POS_COUNTERS_FAULT", "0") == "1";
  h->stage21_dump_dir = env("SWG_STAGE21_DUMP_DIR");
  h->stage21_dump_label = env("SWG_STAGE21_DUMP_LABEL");
  if (!h->seam.empty() && h->seam != "scribble" && !h->seam_norestore) {
    h->error = "SWG_TEST_SEAM must be scribble or scribble-norestore";
    h->seam.clear();
  }
}

const bool g_registered = (swg::set_validation_hooks(&read_hooks), true);

}  // namespace
