// Exact-order level scheduling (design §4.1): the schedule must give every read the version it sees
// in the serial oracle. Pieces:
//   serial_visitation  — the tasks of one structured sweep in ACTUAL serial rank (the Fortran loop)
//   structural_accesses— which mutable locations a task reads/writes for a given stencil model
//   derive_conflicts   — RAW / WAR / WAW edges of an access trace, oriented by serial rank
//   levels_structured  — signed distance from the sweep start (anti-diagonals)
//   levels_from_conflicts — generic rule: level = 1 + max(level of predecessors), in serial rank
//   check_schedule     — proves a schedule against a conflict set (every edge strictly increases
//                        the level, every task exactly once) or names the first violation
// The conflict set can also come from outside (instrumented oracle audit, lane m0-oracle) in the text
// format documented at read_conflicts().
#pragma once
#include <cstdint>
#include <iosfwd>
#include <string>
#include <vector>

namespace swg::sched {

// Structured computational grid as SWAN holds it. Indices are SWAN's (1-based).
struct StructGrid {
  int32_t mxc = 0, myc = 0, mcgrd = 0;
  bool repeating_x = false;  // KREPTX > 0
  bool oned = false;         // ONED
  const int32_t* kgrpnt = nullptr;  // KGRPNT(MXC,MYC), Fortran order; 1 = permanent-dry slot
  int32_t kg(int32_t ix, int32_t iy) const { return kgrpnt[static_cast<int64_t>(iy - 1) * mxc + (ix - 1)]; }
};

// One sweep as SWCOMP sets it (swancom1.ftn:1741-1827): the serial loop is
//   DO IY = IY1, IY2, -IYSTEP ; DO IX = IX1, IX2, -KSX      (swancom1.ftn:1949-1990, NPROC = 1)
// and the upwind stencil slots are 2 = (IX+KSX, IY), 3 = (IX, IY+KSY) (swancom1.ftn:3040-3047).
struct SweepBounds {
  int32_t ix1 = 0, ix2 = 0, iy1 = 0, iy2 = 0, ksx = 0, ksy = 0, iystep = 0;
};

// Bounds of sweep 1..4 for the serial host (NPROC = 1, no halo: LMXF = LMXL = LMYF = LMYL = .TRUE.).
// SWAN 41.51 swancom1.ftn:1741-1827. The hosted run exports its own bounds in the capsule
// (SWEEP.*); this function is the independent second derivation they are checked against.
SweepBounds serial_sweep_bounds(int32_t mxc, int32_t myc, bool repeating_x, bool oned, int32_t sweep);

// Compressed index of stencil point (ix,iy) following SWOMPU's INSIDE logic
// (swancom1.ftn:3093-3133): x wraps on a repeating grid, anything else outside maps to slot 1.
int32_t stencil_point(const StructGrid& g, int32_t ix, int32_t iy);

// One point visit. `rank` is the position in the serial loop over the whole sub-rectangle (including
// visits of the permanent-dry slot, which are not tasks); tasks are stored in increasing rank.
struct Task {
  int32_t ix = 0, iy = 0;
  int32_t k = 0;      // KCGRD(1) = KGRPNT(ix,iy), > 1
  int32_t rank = 0;   // serial rank within the sweep (0-based)
};

struct Visitation {
  std::vector<Task> tasks;       // active tasks (k > 1) in serial rank order
  int64_t visits = 0;            // all loop iterations of the sub-rectangle
  int64_t slot1_visits = 0;      // iterations with KGRPNT = 1: SWOMPU only rewrites 0 into slot 1
};

// The serial loop of one sweep. Visits of the permanent-dry slot 1 are dropped from the task list:
// they write 0. to AC2(:,:,1) and COMPDA(1,JHS) (swancom1.ftn:3289-3297), which is a no-op exactly
// when slot 1 is all +0 at solve entry — the caller must have verified that (gate: SLOT1.ZERO).
Visitation serial_visitation(const StructGrid& g, const SweepBounds& b);

// Stencil model of a point task (which other points' mutable state it touches).
struct StencilModel {
  int32_t upwind_depth = 1;        // 1 BSBT (slots 2,3), 2 SORDUP (+6,7), 3 S&L (+8,9)
  bool axial_downwind = false;     // QCM SWQCWIG also reads slots 4,5 (downwind axial, current AC2)
  bool same_level_diagonal = false;// MUTANT ONLY: reads (IX+KSX, IY-KSY), a same-anti-diagonal point
};

constexpr int32_t kRead = 1, kWrite = 2;
struct Access {
  int32_t task = 0;      // index into Visitation::tasks
  int32_t mode = 0;      // kRead | kWrite
  int32_t array = 0;     // 0 = whole mutable point state (AC2 spectrum + JHS + per-point columns)
  int32_t point = 0;     // compressed point index (> 1; slot 1 is immutable and never listed)
};

// Access trace of a sweep in serial order: per task first its reads, then its write of the own point.
// Out-of-domain and slot-1 stencil points are not listed (immutable); with repeating_x the x index
// wraps (swancom1.ftn:3093-3116); in 1-D the y slots alias the own point (KSY = 0) and are skipped.
// The model is a superset of what a path may read (a dry or boundary task returns before reading).
std::vector<Access> structural_accesses(const StructGrid& g, const SweepBounds& b, const Visitation& v,
                                        const StencilModel& m);

constexpr int32_t kRAW = 1, kWAR = 2, kWAW = 3;
struct Conflict {
  int32_t from = 0, to = 0;  // task indices, from precedes to in serial rank
  int32_t kind = 0;          // kRAW (writer → reader), kWAR (reader → later writer), kWAW
  int32_t array = 0, point = 0;
};

// Conflict edges of an access trace given in serial order. A task's reads of a location it writes
// itself see its own entry version and need no edge (self alias).
std::vector<Conflict> derive_conflicts(const std::vector<Access>& trace);

struct Schedule {
  std::vector<int32_t> level_of;   // per task, 0-based level
  std::vector<int32_t> level_ptr;  // CSR over levels into `order`
  std::vector<int32_t> order;      // task indices sorted by (level, serial rank)
  int32_t nlevels() const { return level_ptr.empty() ? 0 : static_cast<int32_t>(level_ptr.size()) - 1; }
  int32_t max_width() const;
};
// CSR form of a level assignment; levels are compacted (empty levels removed) keeping their order.
Schedule schedule_from_levels(const std::vector<int32_t>& level_of);

// Signed distance from the sweep start: |ix - IX1| + |iy - IY1| (the anti-diagonal).
Schedule levels_structured(const SweepBounds& b, const Visitation& v);
// Generic builder: level(t) = 1 + max(level(pred)), predecessors taken from the conflict edges.
Schedule levels_from_conflicts(int32_t ntasks, const std::vector<Conflict>& conflicts);

struct CheckResult {
  bool ok = false;
  int64_t edges_checked = 0, violations = 0;
  std::string first_violation;  // empty when ok
};
// Proof obligation: (1) `order`/`level_ptr`/`level_of` describe a partition of all ntasks tasks, each
// exactly once; (2) every conflict edge goes from a lower to a strictly higher level; (3) edges are
// oriented by serial rank (from < to).
CheckResult check_schedule(const Schedule& s, int32_t ntasks, const std::vector<Conflict>& conflicts);

// Text exchange format of a conflict set — the interface with the access audit of the serial oracle
// (lane m0-oracle, tools/audit/conflicts.py; manager decisions 2026-12-05T02:56Z and T03:52Z).
// Lines starting with '#' are comments. The header names the version; the parser accepts 1 and 2 and
// refuses every other number. A new version is a new branch in read_conflicts, never a loosened old one.
//
// Version 1:
//   swg-conflicts 1
//   sweep <1..4> ntasks <n>
//   task <index> <ix> <iy> <k>                 n lines, index = 0..n-1 in serial rank order, k > 1
//   edge <from> <to> <RAW|WAR|WAW> <array> <point>
//   end
//
// Version 2 = version 1 plus optional records and optional trailing fields (a version-1 body is a valid
// version-2 body):
//   iter <n>                                   iteration the trace was taken in (before `sweep`)
//   sweep <s> ntasks <n> [nvisits <m>]         m = all visits of the sweep incl. the slot-1 visits
//   task <index> <ix> <iy> <k> [<rank>]        rank = 1-based serial visit rank (all tasks or none);
//                                              mesh task: ix = vertex, iy = 0, k = vertex
//   dry <rank> <ix> <iy>                       visit of the permanent-dry slot 1 — not a task
//   state <id> <static|heap|local> <name>      storage that is not point state (module, heap, saved)
//   edge <from> <to> <kind> <array> <point> [<is_lo> <is_hi> <dirmask_hex>]
//                                              array 0 = whole point state, j > 0 = COMPDA column j,
//                                              -1 = AC2 only; bin range = information (the checker
//                                              stays conservative and lets every edge constrain)
//   sedge <from> <to> <kind> <state-id> <scratch|flow>      edge between two tasks on a `state`
//   dedge <from_rank> <to_rank> <kind> <array>              edge on slot 1, endpoints by visit rank
// Kinds: RAW (from wrote, to reads), WAR (from read, to writes), WAW; "WAR*" is read as WAR.
struct DryVisit {
  int32_t rank = 0, ix = 0, iy = 0;
};
struct StateDecl {
  int32_t id = 0;
  std::string storage, name;
};
struct StateEdge {
  int32_t from = 0, to = 0, kind = 0;
  int32_t state = 0;   // index into ConflictFile::states
  bool flow = false;   // false = labelled scratch (task-local: lives in the per-task slot on the device)
};
struct DryEdge {
  int32_t from_rank = 0, to_rank = 0, kind = 0, array = 0;
};
struct BinRange {
  bool present = false;
  int32_t is_lo = 0, is_hi = 0;
  uint64_t dirmask = 0;
};
struct ConflictFile {
  int32_t version = 1;
  int32_t iter = 0;        // 0 = not given
  int32_t sweep = 0;
  int64_t nvisits = -1;    // -1 = not given
  std::vector<Task> tasks;
  std::vector<int32_t> visit_rank;  // per task; empty when the file gives no ranks
  std::vector<Conflict> conflicts;  // `edge` records
  std::vector<BinRange> bins;       // parallel to `conflicts`
  std::vector<DryVisit> dry;
  std::vector<StateDecl> states;
  std::vector<StateEdge> state_edges;
  std::vector<DryEdge> dry_edges;
};
bool read_conflicts(std::istream& in, ConflictFile* out, std::string* err);
void write_conflicts(std::ostream& out, int32_t sweep, const std::vector<Task>& tasks,
                     const std::vector<Conflict>& conflicts);

// Proof of a schedule against a whole conflict file (versions 1 and 2):
//  * `edge` records: as check_schedule.
//  * `sedge` labelled flow: a real task → task value flow; it must go to a strictly higher level.
//  * a state with at least one flow edge is SHARED: it cannot become a per-task slot, so every edge on
//    it (also the ones labelled scratch) must go to a strictly higher level — concurrent writers of a
//    shared location would race.
//  * `sedge` labelled scratch on a state without flow: task-local, no constraint (counted). A RAW edge
//    labelled scratch is refused: reading another task's value is a flow by definition.
//  * `dedge`: slot 1 is treated as immutable +0. Discharged (counted) only if the caller verified +0 at
//    solve entry (Slot1Proof), the array is one the proof covers (AC2 = -1, COMPDA column JHS) and every
//    writer of the edge is a slot-1 visit (which rewrites 0 and is not executed on the device). A task
//    that writes slot 1, or an array outside the proof, is a violation.
// The file must first be bound to the visitation it claims to describe (bind_conflict_file): the ranks
// that classify dedge endpoints as task or slot-1 visit are only trustworthy after that.
// What is proven about the permanent-dry slot 1 at solve entry: AC2(:,:,1) and COMPDA(1,jhs) are +0
// bit patterns (CaseData::slot1_zero) — exactly what a slot-1 visit rewrites (swancom1.ftn:3289-3297).
struct Slot1Proof {
  bool zero = false;
  int32_t jhs = 0;  // COMPDA column index of JHS (1-based), 0 = unknown
};
struct ConflictCheck {
  bool ok = false;
  int64_t task_edges = 0, flow_edges = 0, shared_state_edges = 0, scratch_edges = 0, dry_edges_discharged = 0;
  int64_t violations = 0;
  int32_t shared_states = 0;
  std::string first_violation;  // empty when ok
};
ConflictCheck check_conflict_file(const Schedule& s, const ConflictFile& f, const Slot1Proof& slot1);
// Binds a conflict file to the serial visitation of (grid, sweep bounds); false with *why otherwise:
//  * the task list is the serial task list (ix, iy, k), `nvisits` (if given) the visit count;
//  * every supplied task rank is the task's actual serial visit rank;
//  * every `dry` record names an actual slot-1 visit — its coordinates are re-derived from the sweep
//    bounds and its rank — and, when dry records are supplied, all slot-1 visits of the sweep are listed
//    exactly once;
//  * if the sweep has slot-1 visits (which the schedule drops), slot 1 must be proven +0 — also for a
//    file without any dedge (version 1 included).
bool bind_conflict_file(const StructGrid& g, const SweepBounds& b, const ConflictFile& f, const Slot1Proof& slot1, std::string* why);
// Every edge of the file that constrains a schedule (input of levels_from_conflicts): the `edge`
// records plus the edges on shared states (array = -2 - state index).
std::vector<Conflict> constraining_edges(const ConflictFile& f);

}  // namespace swg::sched
