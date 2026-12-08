// Transactional hosted session for the unified M1-POS / M1-POS+ slice (lane m1b-m1pos-integrate).
// Completely disjoint from src/abi/tsession.{h,cpp} (which keeps transport & coastal unchanged).
#pragma once
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "abi/hooks.h"
#include "point/m1pos_case.h"
#include "point/m1pos_exec.h"
#include "point/m1pos_solve.h"

namespace swg {

struct M1PosOutcome {
  bool solved = false;
  std::string backend;
  std::vector<TIterRecord> log;
  std::string why;
  std::string json;
};

// Backend / executor / mapping of a hosted M1-POS solve (review m1b-m1pos §3.7). Release objects read no
// environment variable: the defaults of the build apply (cuda: queue/cta, cpu: levels/cta); only the validation
// hooks provider (absent from release DSOs) can override them. ok=false + why on an invalid override.
struct M1PosRunChoice {
  bool ok = false;
  std::string backend, executor, mapping, why;
};
M1PosRunChoice m1pos_run_choice(const ValidationHooks& vh, bool have_cuda);

// Reads the device event counters of a finished solve (icase -1 = all cases). false + why when the executor
// cannot deliver them; the caller must abandon the solve (fail closed, never report unread counters as zero).
bool m1pos_collect_counters(M1PosExec* ex, int32_t icase, unsigned long long cnt[kM1NumCounters], std::string* why);

class M1PosSession {
 public:
  static M1PosSession& get();

  bool admit(const void* owner, const EntrySource& src, std::string* why, bool* busy);
  bool solve(const void* owner, int64_t dispatch, M1PosOutcome* out);
  bool to_host(const void* owner, float* ac2, float* compda, std::string* err);
  void not_on_device(const void* owner);
  void release(const void* owner);

 private:
  M1PosSession() = default;
  void drop();

  std::mutex mu_;
  const void* owner_ = nullptr;
  bool have_input_ = false;
  bool have_state_ = false;
  M1PosInput in_{};
  M1PosTables tab_{};
  std::unique_ptr<M1PosExec> exec_;
  std::unique_ptr<M1PosSolver> solver_;
};

}  // namespace swg
