// Conflict DAG of one sweep (design §4.5 EXEC, executor 4 and the random-topological CPU executor).
// The level schedule orders tasks by "level = 1 + max level of the predecessors"; the DAG keeps the
// predecessors themselves, so that an executor may start a task as soon as its own predecessors are
// complete — any topological order of this DAG gives every read its serial version (design §4.1).
//   dag_from_conflicts   — one edge per distinct (from, to) of a conflict set (RAW, WAR and WAW alike)
//   check_dag            — proof obligation: well-formed, acyclic by serial rank, indegrees exact, and
//                          EVERY conflict edge is an edge of the DAG (a dropped edge is named)
//   stencil_successors   — the fixed two-successor form of a structured sweep (downwind x / y task);
//                          usable only when dag_from_stencil() equals the DAG of the conflict set
//   random_topological_order — Kahn's algorithm with a seeded random pick among the ready tasks
// Task indices are indices in serial rank order (Visitation::tasks), as everywhere in sched.h.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

#include "sched/sched.h"

namespace swg::sched {

struct Dag {
  int32_t ntasks = 0;
  std::vector<int32_t> succ_ptr;  // CSR over tasks, ntasks + 1 entries
  std::vector<int32_t> succ;      // distinct successors of each task, ascending
  std::vector<int32_t> indeg;     // number of distinct predecessors of each task
  int64_t edges() const { return static_cast<int64_t>(succ.size()); }
};

// Builds the DAG of a conflict set. False (with *err) when an edge is malformed: index out of range,
// not oriented by serial rank (from >= to), or distinct edge count exceeds 32-bit CSR offsets — such
// a set has no serial meaning and is never repaired.
bool dag_from_conflicts(int32_t ntasks, const std::vector<Conflict>& conflicts, Dag* out, std::string* err);
// Checked 32-bit CSR prefix sum of per-task edge counts: accumulates in 64 bits and refuses (without
// wrapping or allocating) when the total exceeds INT32_MAX.
bool checked_csr_offsets(const int32_t* counts, size_t n, std::vector<int32_t>* offsets, std::string* err);

struct DagCheck {
  bool ok = false;
  int64_t edges_checked = 0, violations = 0;
  int32_t roots = 0, max_indeg = 0, max_outdeg = 0;
  int32_t critical_path = 0;      // tasks on the longest dependency chain (= levels of the generic builder)
  std::string first_violation;    // empty when ok
};
// Proof of a DAG against a conflict set:
//  (1) CSR well formed for `ntasks` tasks; every edge from < to (acyclic, oriented by serial rank);
//      successor lists strictly ascending (no duplicate edge);
//  (2) indeg[t] equals the number of edges into t (the queue's dependency counters start from it);
//  (3) every conflict edge (from, to) is an edge of the DAG — nothing is left to transitivity, so the
//      proof stays a set comparison.
DagCheck check_dag(const Dag& d, int32_t ntasks, const std::vector<Conflict>& conflicts);

// Fixed two-successor form of a structured sweep: the task at (ix - KSX, iy) reads this task's point as
// its stencil slot 2, the task at (ix, iy - KSY) as its slot 3 (swancom1.ftn:3040-3047). -1 = no such task.
struct StencilSucc {
  std::vector<int32_t> sx, sy;
};
StencilSucc stencil_successors(const StructGrid& g, const SweepBounds& b, const Visitation& v);
Dag dag_from_stencil(const StencilSucc& s);
bool same_dag(const Dag& a, const Dag& b);

// A random legal order: repeatedly picks one of the currently ready tasks with a seeded generator.
std::vector<int32_t> random_topological_order(const Dag& d, uint32_t seed);
// True when `order` is a permutation of the tasks in which every edge goes forward.
bool is_topological_order(const Dag& d, const std::vector<int32_t>& order, std::string* why);

}  // namespace swg::sched
