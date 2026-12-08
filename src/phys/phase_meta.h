// Structured per-effective-branch phase metadata for SWAN_GPU physics routines (ADR-0006 §1).
//
// Every phase header in src/phys/<routine>.h declares, for EVERY effective branch:
//   - resolved reads and writes
//   - alias groups (e.g. COMPDA(:,JPBOT) aliases column 1 ALIAS1 unless requested — FINDINGS S6)
//   - producing epoch/rank (frozen table, step entry, prior sweep, serial upwind RAW, same visit)
//   - scratch lifetime [first_phase .. last_phase] and residency class (LatencyTile vs BulkScratch)
//   - publication point (None, TaskBarrier, TaskExit, SweepEnd)
//   - cross-thread-group barrier obligations
//
// A boolean `reads_upwind` is insufficient because it misses WAR, WAW, and shared-state conflicts.
#pragma once
#include <cstdint>

namespace swg {
namespace phys {

// Logical phase identifiers (values 0..6 match legacy kPh* in point/tmodel.h).
enum PhaseId : int32_t {
  kPhaseAll = 0,
  kPhasePred = 1,     // SPREDT
  kPhaseIntgrl = 2,   // SINTGRL + JHS
  kPhaseAction = 3,   // SOURCE zero + SORDUP/BSBT + STRSD
  kPhaseSolpre = 4,   // SOLPRE off-sector identity rows
  kPhaseSolve = 5,    // SOLMAT Thomas tridiagonal solve
  kPhaseRescale = 6,  // RESCALE negative-action conservation
  kPhasePrep = 7,     // SWOMPU early exits + SWPSEL ANYBIN mask + SPROSD refraction coeffs
  kPhaseExit = 8,     // Final task exit snapshot
  kNumPhaseIds = 9,
};

// Execution order of phases within a single unsplit point visit (0 = earliest).
constexpr int32_t phase_exec_order(int32_t ph) {
  switch (ph) {
    case kPhasePrep: return 0;
    case kPhasePred: return 1;
    case kPhaseIntgrl: return 2;
    case kPhaseAction: return 3;
    case kPhaseSolpre: return 4;
    case kPhaseSolve: return 5;
    case kPhaseRescale: return 6;
    case kPhaseExit: return 7;
    default: return 8;
  }
}

inline const char* phase_name(int32_t ph) {
  switch (ph) {
    case kPhasePrep: return "prep";
    case kPhasePred: return "pred";
    case kPhaseIntgrl: return "intgrl";
    case kPhaseAction: return "action";
    case kPhaseSolpre: return "solpre";
    case kPhaseSolve: return "solve";
    case kPhaseRescale: return "rescale";
    case kPhaseExit: return "exit";
    case kPhaseAll: return "all";
    default: return "unknown";
  }
}

enum class ResidencyClass : uint8_t {
  kNone = 0,
  kLatencyTile = 1,  // small hot per-task state eligible for SMEM tile (mask, ca/cx/cy, fs)
  kBulkScratch = 2,  // large per-task scratch (ra/da/la/ua, future DIA/triad scratch) -> bounded slot
};

enum class EpochKind : uint8_t {
  kGridGeom = 0,       // immutable grid geometry (TTaskGeom: stencil k[0..6], rank, rdx, rdy)
  kDepthEpoch = 1,     // depth-keyed per-group tables (KWAVE, CGO, SINH2, TTaskState)
  kImmutableSpec = 2,  // spectral grid constants (SPCSIG, SIGPOW, ECOS, ESIN)
  kStepEntry = 3,      // step-entry frozen AC1
  kIterStart = 4,      // zeroed at iteration start (COMPDA zero list)
  kPriorSweep = 5,     // written by prior sweep or boundary scatter (own AC2 on entry)
  kSerialUpwind = 6,   // live AC2 from serial-rank upwind producer in the CURRENT sweep (RAW)
  kSameVisit = 7,      // written by an earlier phase of THIS point visit
};

enum class PubPoint : uint8_t {
  kNone = 0,         // private scratch only (no visibility outside calling thread)
  kTaskBarrier = 1,  // visible to peer lanes of the same worker after lane.barrier()
  kTaskExit = 2,     // visible to downstream tasks after lane.join_before_publish() / level end
  kSweepEnd = 3,     // visible to host / next sweep after sweep drain
};

struct AccessDecl {
  const char* resource;       // symbolic resource name (e.g. "AC2.own", "AC2.upwind2", "WS.ra")
  bool is_read;
  bool is_write;
  const char* alias_group;    // resolved alias class (e.g. "AC2[k]", "COMPDA[k,ALIAS1]")
  EpochKind producer_epoch;   // epoch / writer class of the version read (or produced by write)
  int32_t producer_phase;     // PhaseId if producer_epoch == kSameVisit, else -1
  bool requires_serial_rank;  // true if inter-task serial-order dependency (RAW/WAR/WAW) applies
};

struct ScratchDecl {
  const char* buffer;         // workspace buffer name
  ResidencyClass residency;   // LatencyTile vs BulkScratch
  int32_t first_phase;        // PhaseId where buffer is first written
  int32_t last_phase;         // PhaseId where buffer is last read
};

struct BranchMeta {
  const char* phase_name;
  int32_t phase_id;
  const char* branch_name;
  const char* provenance;     // SWAN 41.51 source file:lines ROUTINE
  const AccessDecl* accesses;
  int32_t n_accesses;
  const ScratchDecl* scratch;
  int32_t n_scratch;
  PubPoint publication;
  bool barrier_before_read;   // true when reading across thread groups (leader <-> parallel lanes)
  bool barrier_after_write;   // true when writes are consumed by a later phase in this visit
};

}  // namespace phys
}  // namespace swg
