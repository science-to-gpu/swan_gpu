// Validation hooks of the hosted path (ADR-0002 row 2). The production objects only ASK for hooks;
// the environment variables that set them are read by src/abi/hooks_validation.cpp, an object that
// is linked into validation targets only (build/<preset>/val/libswg_host.so and the test
// executables that drive a hook). A release target does not contain that object: no provider is
// registered, the variables are not read anywhere and every hook keeps its default. This includes
// the seam test of lane m0-core (SWG_TEST_SEAM: pretended admission + perturbed host state; second-
// pass critic, finding B): in a release target nothing can switch it on.
#pragma once
#include <cstdint>
#include <string>

namespace swg {

struct ValidationHooks {
  bool admit_implemented = false;  // SWG_ADMIT=implemented: admit rows that are gpu-implemented, not yet gpu-validated
  std::string mutant;              // SWG_M1A_MUTANT=bsbt|early-task|drop-edge|dep2|skip-ac1|skip-scatter
  std::string order;               // SWG_M1A_ORDER=levels|serial|shuffled|topo (cpu executor)
  uint32_t seed = 1;               // SWG_M1A_SEED
  long fail_iter = 0;              // SWG_M1A_FAIL_ITER: abandon after n iterations of device progress
  long fail_dispatch = 0;          // SWG_M1A_FAIL_DISPATCH: ... only in this dispatch
  bool bridge_audit = false;       // SWG_BRIDGE_AUDIT=1: device state vs host state after the SNEXTI handoff
  bool force_upload = false;       // SWG_BRIDGE=upload: no device handoff
  // seam test (lane m0-core): the handle pretends admission, swg_advance perturbs every SWG_STATE array
  // the host sees ("simulated device progress that meets an unvalidated path") and returns
  // SWG_CPU_PATH; the host must restore its snapshot. seam_norestore: the mutant — swg_restore
  // reports success without restoring.
  std::string seam;                // SWG_TEST_SEAM value, "" = off; named in the run record as "seam-<value>"
  bool seam_norestore = false;
  // M1-POS slice backend / executor / mapping overrides (lane m1b-promote-debt; review m1b-m1pos §3.7): a release
  // M1PosSession never reads these variables, it runs the build's default (cuda + queue/cta, cpu + levels/cta).
  std::string m1pos_backend;   // SWG_BACKEND=cpu|cuda     ("" = build default)
  std::string m1pos_executor;  // SWG_M1POS_EXECUTOR=levels|graph|coop|queue
  std::string m1pos_mapping;   // SWG_M1POS_MAPPING=cta|warp
  bool m1pos_counters_fault = false;  // SWG_M1POS_COUNTERS_FAULT=1: read the counters of a case index the executor
                                      // does not have (fail-first witness of the checked m1_counters return)
  // lane stage21-val-dump (D-S21-H115, L0397): swg-serve run_stage21 writes the exact post-replacement state (KGRPNT,
  // COMPDA, AC2, meta.json) of every hour whose label matches into <stage21_dump_dir>/<label>/ right before the solve.
  std::string stage21_dump_dir;    // SWG_STAGE21_DUMP_DIR   ("" = off)
  std::string stage21_dump_label;  // SWG_STAGE21_DUMP_LABEL ("" = every hour)
  std::string error;               // a hook variable holds an invalid value: swg_create fails with SWG_ERR_ARG
};

using ValidationHooksFn = void (*)(ValidationHooks*);
// called by the static initializer of hooks_validation.cpp and by nothing else
void set_validation_hooks(ValidationHooksFn fn);
// false (and *out untouched = defaults) in a release target
bool validation_hooks(ValidationHooks* out);

}  // namespace swg
