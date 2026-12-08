// Small handles and per-case diagnostic / status records (ADR-0005, ADR-0006 §§1, 3).
// Explicitly separates logical case ID, resident slot index, and compact active ordinal so queue
// membership stays frozen per sweep while cases can retire, reorder, or hold sparse resident slots.
#pragma once
#include <cstdint>

#include "core/fn.h"

namespace swg {

// Small value handle passed to PointFn::run(...).
struct CaseHandle {
  int32_t logical_id = 0;       // caller's stable logical case identifier
  int32_t resident_slot = 0;    // stable slot index in device batch arena [0 .. capacity - 1]
  int32_t compact_ordinal = 0;  // dense position in the sweep's frozen active_cases[] [0 .. nactive - 1]
};

// Small value handle for one task execution.
struct TaskHandle {
  int32_t task_idx = 0;         // index in level-ordered sweep task table [0 .. ntasks - 1]
  int32_t serial_rank = 0;      // actual 1-based serial visit rank (for deterministic diagnostics/replay)
  int32_t worker_slot = 0;      // exclusive workspace fallback slot [0 .. nslots - 1], or -1 when SMEM-resident
};

// Per-case lifecycle status (ADR-0006 §3).
enum CaseStatus : int32_t {
  kCaseActive = 0,
  kCaseConverged = 1,
  kCaseMaxIter = 2,
  kCaseRetired = 3,
  kCaseFailedUncovered = 4,
  kCaseFailedNonFinite = 5,
  kCaseFailedDevice = 6,
};

// Reserved diagnostic margin record per case (ADR-0006 §3; populated by device SWSTPC in m1a-speed).
struct CaseMarginRecord {
  real hs_margin = real(0);
  real tm_margin = real(0);
  real accur_margin = real(0);
  int32_t flags = 0;
};

// Deterministic first-diagnostic encoding (ADR-0006 §3):
//   bits 63..32 : serial_rank (1-based visit rank; smaller rank wins)
//   bits 31..28 : phase_id    (0..15; earlier phase wins)
//   bits 27..24 : event_id    (0..15; counter/guard enum id)
//   bits 23..0  : bin_id      (0..16777215; earlier bin wins)
// Reduced across tasks with unsigned 64-bit min (UINT64_MAX = no diagnostic), which is associative
// and commutative, hence 100% deterministic across serial, shuffled, topo, levels, graph, coop, queue.
constexpr uint64_t kNoDiagPacked = 0xFFFFFFFFFFFFFFFFull;

struct FirstDiag {
  int32_t serial_rank = 0;
  int32_t phase_id = 0;
  int32_t event_id = 0;
  int32_t bin_id = 0;
  bool valid = false;
};

SWG_FN uint64_t pack_first_diag(int32_t serial_rank, int32_t phase_id, int32_t event_id, int32_t bin_id) {
  const uint64_t r = static_cast<uint64_t>(static_cast<uint32_t>(serial_rank >= 0 ? serial_rank : 0));
  const uint64_t ph = static_cast<uint64_t>(static_cast<uint32_t>(phase_id) & 0xFu);
  const uint64_t ev = static_cast<uint64_t>(static_cast<uint32_t>(event_id) & 0xFu);
  const uint64_t bn = static_cast<uint64_t>(static_cast<uint32_t>(bin_id >= 0 ? bin_id : 0) & 0xFFFFFFu);
  return (r << 32) | (ph << 28) | (ev << 24) | bn;
}

SWG_FN FirstDiag unpack_first_diag(uint64_t packed) {
  FirstDiag d;
  if (packed == kNoDiagPacked) return d;
  d.valid = true;
  d.serial_rank = static_cast<int32_t>(static_cast<uint32_t>((packed >> 32) & UINT64_C(0xFFFFFFFF)));
  d.phase_id = static_cast<int32_t>(static_cast<uint32_t>((packed >> 28) & UINT64_C(0xF)));
  d.event_id = static_cast<int32_t>(static_cast<uint32_t>((packed >> 24) & UINT64_C(0xF)));
  d.bin_id = static_cast<int32_t>(static_cast<uint32_t>(packed & UINT64_C(0xFFFFFF)));
  return d;
}

}  // namespace swg
