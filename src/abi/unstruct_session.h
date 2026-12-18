// Transactional hosted session for the OPTG=5 unstructured mesh slice (lane stage2-host-abi-wire, M-S2W2).
// Wraps src/unstruct/ (Merge #51) with zero host buffer mutation before swg_sync(SWG_TO_HOST), explicit
// fail-closed WAVAGE guard, and zero getenv() calls in release objects (backend override via ValidationHooks only).
#pragma once
#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

#include "point/tsolve.h"
#include "unstruct/unstruct_case.h"

namespace swg {

// Dimension and COMPDA column-index scalars that swg_sync(SWG_TO_HOST) requires to match between the
// admitted OPTG=5 solve and the destination host spec before any buffer write occurs.
const std::vector<const char*>& unstruct_state_map_names();

struct UnstructOutcome {
  bool solved = false;
  std::string backend;
  std::vector<TIterRecord> log;
  std::string why;
  std::string json;
};

class UnstructSession {
 public:
  static UnstructSession& get();

  // release_only (lane v24-unstruct-promo): admit only unstruct_release_admissible cases. Forced on whenever the build
  // has no validation hooks or SWG_ADMIT != implemented; the flag can only narrow admission (mirrors S2Session).
  bool admit(const void* owner, const EntrySource& src, std::string* why, bool* busy, bool release_only = false);
  bool solve(const void* owner, int64_t dispatch, UnstructOutcome* out);
  bool to_host(const void* owner, float* ac2, float* compda, std::string* err);
  void not_on_device(const void* owner);
  void release(const void* owner);

 private:
  UnstructSession() = default;
  void drop();

  std::mutex mu_;
  const void* owner_ = nullptr;
  bool have_case_ = false;
  bool have_state_ = false;
  unstruct::UnstructCase case_{};
  unstruct::UnstructState staged_{};
};

}  // namespace swg
