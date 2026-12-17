// Transactional hosted session for the Stage-2 full-SWAN structured executor (lane stage2-s2-session-glue,
// M-S2G; executor: src/s2/, Merge #58 M-S2W1). Fourth slice of swg_create after Transport -> M1Pos -> Unstruct.
//
// Prepared-session contract (FINDINGS E46):
//   - the live host spec and every array it borrows are untrusted: s2_load_hosted validates every dimension in
//     size_t before any copy; s2_prepare_hosted builds an OWNED immutable S2PreparedCase (re-derived tables,
//     bit-compared host SwanQCM state, conflict-checked schedules, full s2_admissible) — the session publishes a
//     generation only after it succeeded, and a failed replacement leaves the previous generation intact;
//   - the generation is keyed by a byte-exact canonical record of every spec entry except the mutable step state
//     (AC2, AC1, COMPDA) and the clock (IT, TIMCO); the COMPDA columns its derived tables read (s2_depth_deps)
//     are re-checked bit for bit by s2_step_admissible on every step. Equal key -> warm reuse with 0 rebuilds;
//   - the mutable step state (AC2/AC1/COMPDA) is copied at admit into session-owned buffers, the solve writes
//     only session-owned staged buffers, and the host buffers change only in swg_sync(SWG_TO_HOST);
//   - no getenv() in release objects (backend override via ValidationHooks only).
// The public s2_solve_{cpu,cuda}(const S2Case&) entries are unaffected (full revalidation on every call).
#pragma once
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "point/tcase.h"
#include "point/tsolve.h"

namespace swg {
namespace s2 {
class S2PreparedCase;
struct S2HostedAux;
}  // namespace s2

// Dimension and COMPDA column-index scalars that swg_sync(SWG_TO_HOST) requires to match between the admitted
// Stage-2 solve and the destination host spec before any buffer write occurs.
const std::vector<const char*>& s2_state_map_names();

// SETUP2D PRINT record of one iteration (ran == 0: SETUP2D's SOR loop did not run in it)
struct S2PrintSetup {
  int32_t ran = 0, it = 0, iconv = 0, iamout = 0;
  float resm0 = 0.f, resm = 0.f, reps = 0.f;
};

struct S2Outcome {
  bool solved = false;
  std::string backend;
  std::vector<TIterRecord> log;
  std::vector<S2PrintSetup> setup_log;  // one entry per log entry
  std::string why;
  std::string json;
};

// Session counters (process lifetime; read by tests/s2/test_s2_session.cpp and the run record).
struct S2SessionStats {
  uint64_t admissions = 0;           // admitted creates (any stage)
  uint64_t generations_built = 0;    // successful s2_prepare_hosted publications
  uint64_t warm_reuses = 0;          // admits that reused the published generation (0 rebuilds)
  uint64_t failed_replacements = 0;  // a new generation failed: previous generation kept, create refused
  uint64_t solves = 0;               // completed staged solves (SOLVE + SRFBEAT)
  uint64_t generation = 0;           // id of the published generation (0 = none)
  double last_prepare_ms = 0.0;      // wall time of the last generation build (load + prepare)
  double last_solve_ms = 0.0;        // wall time of the last staged solve (executor only)
};

class S2Session {
 public:
  static S2Session& get();

  // Admits a SOLVE or SRFBEAT stage spec. *busy is set when another live handle owns the session.
  // release_only (lane v23-s2-obs-diffr): admit only the promoted release scope, s2_release_admissible() =
  // s2_admissible() AND s2_release_scope() (OBSTACLE / DIFFRACTION, src/s2/s2_case.h). The session enforces the release
  // scope by itself whenever no validation hooks are linked or SWG_ADMIT=implemented is not set (defense in depth):
  // the caller's flag can only narrow admission, never widen it.
  bool admit(const void* owner, const EntrySource& src, std::string* why, bool* busy, bool release_only = false);
  bool solve(const void* owner, int64_t dispatch, S2Outcome* out);
  // SOLVE stage: hands the staged AC2(MDC,MSC,MCGRD) / COMPDA(MCGRD,MCMVAR) over; sizes from the generation.
  bool to_host(const void* owner, float* ac2, float* compda, std::string* err);
  // SRFBEAT stage: hands the staged Ebig(MDC,NTF,MCGRD) over.
  bool srfb_to_host(const void* owner, float* ebig, int64_t mdc, int64_t ntf, int64_t mcgrd, std::string* err);
  // true while `owner` holds an admitted SRFBEAT-stage case
  bool owns_srfbeat(const void* owner);
  void not_on_device(const void* owner);
  void release(const void* owner);
  S2SessionStats stats();

 private:
  S2Session();
  ~S2Session();
  void drop_step();

  std::mutex mu_;
  const void* owner_ = nullptr;
  S2SessionStats stats_{};
  // published generation (immutable; survives release so the next step of the same configuration is warm)
  std::unique_ptr<const s2::S2PreparedCase> gen_;
  std::unique_ptr<s2::S2HostedAux> gen_aux_;
  std::vector<uint8_t> gen_key_;
  // step state of the admitted handle (owned copies of the host's AC2 / AC1 / COMPDA)
  bool have_step_ = false;
  bool srfbeat_ = false;
  std::vector<float> step_ac2_, step_ac1_, step_compda_;
  int32_t step_it_ = 1, step_modgam_ = 1;  // IT and MODGAM of the admitted step (S2StepInput)
  // staged result of the solve (written to the host only by to_host / srfb_to_host)
  bool have_state_ = false;
  std::vector<float> staged_ac2_, staged_compda_, staged_ebig_;
  int32_t staged_ntf_ = 0;
};

}  // namespace swg
