// Transport session: what the core keeps between the solves of one run (design §3, BRIDGE) — the
// executor with its arena, the frozen tables and the device-owned state. One per process, with ONE
// pending solve that is bound to its owner (the swg_handle): another live handle is refused as busy and
// touches nothing (ADR-0002 row 1). Every solve uploads its state from the host by default. The device
// state is the predecessor of the next solve only when the caller names it: to_host() returns a token
// for the end state it handed over, and the very next admit() of the process must present that token
// (swg_spec_put_predecessor: the host attests the SNEXTI chain). No buffer address identifies a case
// (second-pass critic, finding A). Calls are serialised by one mutex.
// A solve is transactional for the host: the host buffers are read at the start and written only by
// to_host() after the solve completed; a solve that is abandoned leaves them untouched.
#pragma once
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_set>
#include <vector>

#include "point/coastal_case.h"
#include "point/coastal_exec.h"
#include "point/tcase.h"
#include "point/texec.h"
#include "point/tsolve.h"

namespace swg {

struct TransportOutcome {
  bool solved = false;
  bool device_progress = false;      // tasks ran on the device before the solve was abandoned
  std::string why;                   // reason of a refusal / an abandoned solve
  std::string backend;               // cpu | cuda
  std::vector<TIterRecord> log;
  std::string json;                  // run-record fragment (object)
};

class TransportSession {
 public:
  static TransportSession& get();
  // admission predicate of the slice on the normalized state of this dispatch. Keeps the loaded
  // input for solve()/to_host(); the pointers are valid as long as the host spec is live.
  // *busy: another live owner holds the session (the caller reports SWG_ERR_BUSY).
  // predecessor: token the host attests for the state of this spec (0 = independent case: upload).
  // Whatever the outcome, the announcement of a solve ends the validity of the last token.
  bool admit(const void* owner, const EntrySource& src, int64_t predecessor, std::string* why, bool* busy = nullptr);
  bool solve(const void* owner, int64_t dispatch, TransportOutcome* out);
  // AC2 and COMPDA of the solved state into the host buffers. Does NOT arm a handoff token: the caller
  // must explicitly opt in via issue_token() (swg_state_token) before release() to enable device handoff.
  bool to_host(const void* owner, float* ac2, float* compda, std::string* err);
  // Opt-in handoff token for the synced end state of `owner` (third-pass critic A): generates an
  // independently unpredictable 63-bit OS-random positive token (never sequential, never reused) and
  // arms it for the ONE next admit(). Returns 0 if `owner` has no eligible synced end state.
  int64_t issue_token(const void* owner);
  // Expire any armed or eligible handoff token without disturbing a live owner's pending solve
  // (swg.h:69-78: a token is valid only for the ONE next swg_create of the process, even if busy).
  void expire_token();
  // a solve of `owner` runs on the host, not on the device: the device state is no predecessor any more
  void not_on_device(const void* owner);
  void release(const void* owner);  // the owner's handle is destroyed

 private:
  TInput in_;
  bool have_input_ = false;
  // lane m1b-coastal-core: the coastal slice (SBOT / SSURF / SWSNL2 / ADDDIS / PHILIM, stationary) is admitted
  // when the transport predicate refuses a deck whose only extra options are the coastal sources
  bool coastal_ = false;       // the pending solve is a coastal one (cin_ holds its input)
  bool exec_coastal_ = false;  // exec_ is a CExec created on ct_ (borrowed until the executor is destroyed)
  CInput cin_;
  CTables ct_;
  TTables tab_;
  std::unique_ptr<TExec> exec_;
  std::unique_ptr<TSolver> solver_;
  std::string backend_;
  bool exec_ac1_ = false;
  int32_t exec_scatter_ = 0;
  bool have_state_ = false;  // the device holds the end state of the solve of step state_it_
  bool synced_ = false;      // ... and the host received it
  bool token_eligible_ = false;      // synced handle may still opt in via issue_token() before release/next admit
  int32_t state_it_ = 0;
  int64_t solves_ = 0;
  const void* owner_ = nullptr;      // handle of the pending solve (admit .. release)
  int64_t chain_token_ = 0;          // armed unpredictable token of the synced end state; 0 = unrequested or consumed
  bool pred_attested_ = false;       // the pending solve presented exactly that token at admit()
  std::unordered_set<int64_t> issued_tokens_;  // every token ever issued in this process (no reuse)
  std::mutex mu_;                    // one ABI call at a time
  int64_t new_state_token();         // caller holds mu_
  void drop();  // forget the device state (next solve uploads); keeps nothing borrowed
};

}  // namespace swg
