// Fail-closed limits of the launch layer (lane m1a-exec; critic review 2026-12-05). Host code, pure:
// nothing here touches a device, so every rule is unit-tested on the cpu (tests/exec/test_exec_guard).
//
// The executors index tasks, task instances, workers, tickets and queue slots with int32 on the device
// (src/sched/ready_queue.h, src/core/probe.h). Everything that feeds such an index is computed HERE in
// checked 64-bit arithmetic before anything is allocated or launched; a value that does not fit is a
// refusal with the limit named, never a wrapped number:
//   exec_shape       sizes of a problem (bins, state, widest level, instances = tasks x cases) and the
//                    structural validity of its tables (levels, points, rank order, conflict DAG)
//   plan_levels      slots of the launch-per-level executors (levels, graph)
//   plan_resident    blocks / workers / slots of the resident executors (coop, queue), incl. the bound
//                    of the queue's ticket counter: head ends at instances + workers
//   validate_active  the active-case list of a batch: in range, complete count, NO DUPLICATES — two
//                    entries with the same case slot would run one state twice with no conflict edge
//                    between the two instances (the cases of a batch are independent only if distinct)
#pragma once
#include <cstdint>
#include <string>
#include <vector>

#include "backend/backend.h"

namespace swg {

constexpr int64_t kI32Max = 2147483647;
// No arena region may exceed this (far above any device): keeps the arena's 64-bit sum of regions exact.
constexpr int64_t kMaxRegionBytes = int64_t(1) << 48;

// Checked arithmetic on non-negative int64: after any failure `ok` is false and results are 0.
struct Checked {
  bool ok = true;
  int64_t mul(int64_t a, int64_t b) {
    if (!ok || a < 0 || b < 0 || (a != 0 && b > INT64_MAX / a)) return fail();
    return a * b;
  }
  int64_t add(int64_t a, int64_t b) {
    if (!ok || a < 0 || b < 0 || a > INT64_MAX - b) return fail();
    return a + b;
  }
  // ceil(a / b), b > 0 — written without a + b - 1
  int64_t ceil_div(int64_t a, int64_t b) {
    if (!ok || a < 0 || b <= 0) return fail();
    return a / b + (a % b != 0 ? 1 : 0);
  }
  int64_t fail() {
    ok = false;
    return 0;
  }
};

struct ExecShape {
  int32_t maxw = 0, maxlev = 0, maxtasks = 0;  // widest level, most levels, most tasks of a sweep
  int64_t inst = 0;                            // task instances of the largest sweep: maxtasks x cases (<= INT32_MAX)
  int64_t widest_inst = 0;                     // instances of the widest level: maxw x cases
  int64_t state_reals = 0, state_bytes = 0;    // cases x points x bins
  int32_t stride = 0;                          // reals of a task slot incl. guards
  int64_t dag_entries = 0;                     // largest successor table (CSR targets or fixed form)
};

namespace limits_detail {
inline bool refuse(std::string* err, const std::string& why) {
  if (err) *err = why;
  return false;
}
inline std::string sweep_name(int s) { return "sweep " + std::to_string(s + 1); }
}  // namespace limits_detail

// Conflict DAG of one sweep as the queue / topological executors use it: index ranges, both successor
// forms, dependency counters equal to the incoming edges, the exact root set, no cycle.
// allow_unproven: only the cpu backends, for a DECLARED mutant experiment (ProbeProblem::dag_mutant).
inline bool validate_dag(const SweepTables& t, int s, bool allow_unproven, std::string* err) {
  using limits_detail::refuse;
  const std::string where = "conflict DAG of " + limits_detail::sweep_name(s) + ": ";
  const int64_t n = static_cast<int64_t>(t.tasks.size());
  if (!t.dag_proven && !allow_unproven) return refuse(err, where + "not proven against the conflict set (" + t.dag_violation + ")");
  if (static_cast<int64_t>(t.succ_ptr.size()) != n + 1 || static_cast<int64_t>(t.indeg.size()) != n)
    return refuse(err, where + "successor index / indegree table does not have one entry per task");
  if (static_cast<int64_t>(t.succ.size()) > kI32Max) return refuse(err, where + "more successor entries than a 32-bit index holds");
  if (t.succ_ptr[0] != 0 || t.succ_ptr[static_cast<size_t>(n)] != static_cast<int32_t>(t.succ.size()))
    return refuse(err, where + "successor index does not cover the successor table");
  for (int64_t i = 0; i < n; ++i)
    if (t.succ_ptr[static_cast<size_t>(i) + 1] < t.succ_ptr[static_cast<size_t>(i)]) return refuse(err, where + "successor index is not monotone at task " + std::to_string(i));
  std::vector<int32_t> incoming(static_cast<size_t>(n), 0);
  std::vector<int64_t> row_seen(static_cast<size_t>(n), -1);
  for (int64_t i = 0; i < n; ++i) {
    const int32_t b = t.succ_ptr[static_cast<size_t>(i)], e = t.succ_ptr[static_cast<size_t>(i) + 1];
    for (int32_t k = b; k < e; ++k) {
      const int32_t d = t.succ[static_cast<size_t>(k)];
      if (d < 0 || d >= n) return refuse(err, where + "successor " + std::to_string(d) + " is not a task");
      if (row_seen[static_cast<size_t>(d)] == i)
        return refuse(err, where + "duplicate successor " + std::to_string(d) + " in task " + std::to_string(i));
      row_seen[static_cast<size_t>(d)] = i;
      ++incoming[static_cast<size_t>(d)];
    }
  }
  for (int64_t i = 0; i < n; ++i)
    if (t.indeg[static_cast<size_t>(i)] != incoming[static_cast<size_t>(i)])
      return refuse(err, where + "indegree of task " + std::to_string(i) + " is " + std::to_string(t.indeg[static_cast<size_t>(i)]) + ", its incoming edges are " +
                             std::to_string(incoming[static_cast<size_t>(i)]));
  if (!t.succ2.empty()) {  // the fixed form, where present, must be the exact same graph (no duplicates)
    if (static_cast<int64_t>(t.succ2.size()) != 2 * n) return refuse(err, where + "fixed successor form does not have two entries per task");
    std::vector<int32_t> in2(static_cast<size_t>(n), 0);
    for (int64_t i = 0; i < n; ++i) {
      const int32_t a[2] = {t.succ2[static_cast<size_t>(2 * i)], t.succ2[static_cast<size_t>(2 * i) + 1]};
      for (const int32_t d : a) {
        if (d < -1 || d >= n) return refuse(err, where + "fixed-form successor " + std::to_string(d) + " is not a task");
        if (d >= 0) ++in2[static_cast<size_t>(d)];
      }
      if (a[0] >= 0 && a[1] == a[0])
        return refuse(err, where + "fixed successor form of task " + std::to_string(i) + " names duplicate successor " + std::to_string(a[0]));
      // exact set equality between the duplicate-free CSR row and the duplicate-free fixed row
      int32_t f[2] = {-1, -1};
      int32_t nf = 0;
      if (a[0] >= 0) f[nf++] = a[0];
      if (a[1] >= 0) f[nf++] = a[1];
      const int32_t b = t.succ_ptr[static_cast<size_t>(i)], e = t.succ_ptr[static_cast<size_t>(i) + 1];
      bool same = (e - b) == nf;
      if (same && nf == 1) {
        same = t.succ[static_cast<size_t>(b)] == f[0];
      } else if (same && nf == 2) {
        const int32_t c0 = t.succ[static_cast<size_t>(b)], c1 = t.succ[static_cast<size_t>(b) + 1];
        same = (c0 == f[0] && c1 == f[1]) || (c0 == f[1] && c1 == f[0]);
      }
      if (!same) return refuse(err, where + "fixed successor form of task " + std::to_string(i) + " differs from the successor table");
    }
    for (int64_t i = 0; i < n; ++i)
      if (in2[static_cast<size_t>(i)] != t.indeg[static_cast<size_t>(i)])
        return refuse(err, where + "indegree of task " + std::to_string(i) + " differs from the incoming edges of the fixed successor form");
  }
  // roots = exactly the tasks without predecessors, each once
  std::vector<uint8_t> is_root(static_cast<size_t>(n), 0);
  for (const int32_t r : t.roots) {
    if (r < 0 || r >= n) return refuse(err, where + "root " + std::to_string(r) + " is not a task");
    if (t.indeg[static_cast<size_t>(r)] != 0) return refuse(err, where + "root list names task " + std::to_string(r) + ", which has predecessors");
    if (is_root[static_cast<size_t>(r)]) return refuse(err, where + "root list names task " + std::to_string(r) + " twice");
    is_root[static_cast<size_t>(r)] = 1;
  }
  for (int64_t i = 0; i < n; ++i)
    if (t.indeg[static_cast<size_t>(i)] == 0 && !is_root[static_cast<size_t>(i)]) return refuse(err, where + "root list misses task " + std::to_string(i));
  // no cycle (Kahn): every task is released — the termination premise of the queue (ADR-0001 P5)
  std::vector<int32_t> stack(t.roots.begin(), t.roots.end());
  int64_t released = 0;
  while (!stack.empty()) {
    const int32_t i = stack.back();
    stack.pop_back();
    ++released;
    for (int32_t k = t.succ_ptr[static_cast<size_t>(i)]; k < t.succ_ptr[static_cast<size_t>(i) + 1]; ++k)
      if (--incoming[static_cast<size_t>(t.succ[static_cast<size_t>(k)])] == 0) stack.push_back(t.succ[static_cast<size_t>(k)]);
  }
  if (released != n) return refuse(err, where + "cycle: only " + std::to_string(released) + " of " + std::to_string(n) + " tasks can ever be released");
  return true;
}

// Sizes and structural validity of a problem, as the first step of every backend's create.
// need_dag: the executor runs by the conflict DAG (cpu topo, cuda queue). slot_guard: kSlotGuard.
inline bool exec_shape(const ProbeProblem& p, bool need_dag, bool allow_unproven_dag, int32_t slot_guard, ExecShape* out, std::string* err) {
  using limits_detail::refuse;
  ExecShape s;
  Checked c;
  if (p.ncase < 1) return refuse(err, "exec: a problem needs at least one case (ncase = " + std::to_string(p.ncase) + ")");
  if (p.npoint < 1) return refuse(err, "exec: invalid point count " + std::to_string(p.npoint));
  if (p.mdc < 1 || p.msc < 1 || p.nbins < 1 || c.mul(p.mdc, p.msc) != p.nbins)
    return refuse(err, "exec: bins per point (" + std::to_string(p.nbins) + ") are not MDC x MSC (" + std::to_string(p.mdc) + " x " + std::to_string(p.msc) + ")");
  if (!p.case_seed.empty() && static_cast<int64_t>(p.case_seed.size()) != p.ncase) return refuse(err, "exec: case seeds do not name every case");
  if (p.cost.smem_planes < 0 || p.cost.smem_planes > 2) return refuse(err, "exec: invalid cost model (shared-memory planes)");
  // workspace of a task: probe_workspace(nbins) = 2 nbins + 1 reals, plus the guards
  const int64_t stride = c.add(c.add(c.mul(2, p.nbins), 1), c.mul(2, slot_guard));
  if (!c.ok || stride > kI32Max) return refuse(err, "exec: bins per point (" + std::to_string(p.nbins) + ") exceed the 32-bit slot stride");
  s.stride = static_cast<int32_t>(stride);
  s.state_reals = c.mul(c.mul(p.ncase, p.npoint), p.nbins);
  s.state_bytes = c.mul(s.state_reals, static_cast<int64_t>(sizeof(real)));
  if (!c.ok || s.state_bytes > kMaxRegionBytes) return refuse(err, "exec: state of cases x points x bins does not fit (64-bit overflow or above the region limit)");
  for (int sw = 0; sw < 4; ++sw) {
    const SweepTables& t = p.sweep[sw];
    const std::string where = limits_detail::sweep_name(sw) + ": ";
    if (static_cast<int64_t>(t.tasks.size()) > kI32Max) return refuse(err, where + "more tasks than a 32-bit index holds");
    const int32_t n = static_cast<int32_t>(t.tasks.size());
    // level table: CSR over the tasks, covering them exactly; the declared width is the widest level
    if (t.level_ptr.empty()) {
      if (n != 0) return refuse(err, where + "tasks without a level table");
    } else {
      if (static_cast<int64_t>(t.level_ptr.size()) - 1 > kI32Max) return refuse(err, where + "more levels than a 32-bit index holds");
      if (t.level_ptr.front() != 0 || t.level_ptr.back() != n) return refuse(err, where + "level table does not cover the " + std::to_string(n) + " tasks");
      int32_t widest = 0;
      for (size_t l = 0; l + 1 < t.level_ptr.size(); ++l) {
        const int64_t w = static_cast<int64_t>(t.level_ptr[l + 1]) - t.level_ptr[l];
        if (w < 0) return refuse(err, where + "level table is not monotone at level " + std::to_string(l));
        widest = w > widest ? static_cast<int32_t>(w) : widest;
      }
      if (t.max_width != widest) return refuse(err, where + "declared level width " + std::to_string(t.max_width) + " is not the widest level (" + std::to_string(widest) + ")");
    }
    if (static_cast<int64_t>(t.rank_order.size()) != n) return refuse(err, where + "rank order does not name every task");
    std::vector<uint8_t> seen(static_cast<size_t>(n), 0);
    for (const int32_t r : t.rank_order) {
      if (r < 0 || r >= n || seen[static_cast<size_t>(r)]) return refuse(err, where + "rank order is not a permutation of the tasks");
      seen[static_cast<size_t>(r)] = 1;
    }
    for (int32_t i = 0; i < n; ++i) {
      const ProbeTask& k = t.tasks[static_cast<size_t>(i)];
      // 1-based compressed points; 1 = permanent-dry slot, also the "no such neighbour" value
      if (k.k < 1 || k.k > p.npoint || k.kx < 0 || k.kx > p.npoint || k.ky < 0 || k.ky > p.npoint || k.kd < 0 || k.kd > p.npoint)
        return refuse(err, where + "task " + std::to_string(i) + " names a point outside 1.." + std::to_string(p.npoint));
    }
    if (need_dag) {
      if (!validate_dag(t, sw, allow_unproven_dag, err)) return false;
      const int64_t entries = t.succ2.empty() ? static_cast<int64_t>(t.succ.size()) : c.add(c.mul(2, n), 2);
      if (!c.ok || entries > kI32Max) return refuse(err, where + "successor table exceeds the 32-bit index of the queue");
      s.dag_entries = entries > s.dag_entries ? entries : s.dag_entries;
    }
    s.maxw = t.max_width > s.maxw ? t.max_width : s.maxw;
    s.maxlev = t.nlevels() > s.maxlev ? t.nlevels() : s.maxlev;
    s.maxtasks = n > s.maxtasks ? n : s.maxtasks;
  }
  s.inst = c.mul(s.maxtasks, p.ncase);
  s.widest_inst = c.mul(s.maxw, p.ncase);
  if (!c.ok || s.inst > kI32Max)
    return refuse(err, "exec: " + std::to_string(s.maxtasks) + " tasks x " + std::to_string(p.ncase) + " cases = more task instances per sweep than the 32-bit indices of the executors hold (limit " +
                           std::to_string(kI32Max) + ")");
  *out = s;
  return true;
}

// Bytes of an arena region = count x element size, refused beyond kMaxRegionBytes.
inline bool region_bytes(int64_t count, int64_t elem, const char* what, uint64_t* bytes, std::string* err) {
  Checked c;
  const int64_t b = c.mul(count, elem);
  if (!c.ok || b > kMaxRegionBytes) return limits_detail::refuse(err, std::string("exec: region '") + what + "' does not fit (64-bit overflow or above the region limit)");
  *bytes = static_cast<uint64_t>(b);
  return true;
}

struct WorkerPlan {
  int32_t blocks = 0;   // resident executors: thread blocks of the one launch per sweep
  int32_t workers = 0;  // resident executors: blocks x workers per block
  int32_t nslots = 0;   // task slots in the arena (one per worker index a launch can produce)
};

// levels / graph: a launch has one worker per task instance of a level; with the warp mapping the
// workers of the last block are padding. warp_possible: mapping warp or hybrid.
inline bool plan_levels(const ExecShape& s, bool warp_possible, int32_t workers_per_block, int64_t max_grid_blocks, WorkerPlan* out, std::string* err) {
  Checked c;
  const int64_t wpb = warp_possible ? workers_per_block : 1;
  const int64_t slots = c.mul(c.ceil_div(s.widest_inst, wpb), wpb);
  if (!c.ok || slots > kI32Max || s.widest_inst > max_grid_blocks)
    return limits_detail::refuse(err, "exec: the widest level has " + std::to_string(s.widest_inst) + " task instances: more than one launch can hold (grid limit " +
                                          std::to_string(max_grid_blocks) + " blocks, 32-bit worker index)");
  out->blocks = 0;
  out->workers = 0;
  out->nslots = slots < 1 ? 1 : static_cast<int32_t>(slots);
  return true;
}

// coop / queue. requested: ExecConfig::workers (0 = default: the widest level's instances, capped by
// the blocks that can be resident). all_resident: coop (grid.sync needs every block resident).
// queue: the ticket counter ends at instances + workers, which must fit 32 bits.
inline bool plan_resident(const ExecShape& s, int64_t requested, int32_t workers_per_block, int64_t residency_blocks, int64_t max_grid_blocks, bool all_resident,
                          bool queue, WorkerPlan* out, std::string* err) {
  using limits_detail::refuse;
  Checked c;
  if (requested < 0) return refuse(err, "exec: workers = " + std::to_string(requested) + " is not a worker count (0 = default)");
  if (workers_per_block < 1 || residency_blocks < 1) return refuse(err, "exec: no block of this kernel can be resident on the device");
  int64_t want = requested > 0 ? requested : s.widest_inst;
  if (want < 1) want = 1;
  int64_t blocks = c.ceil_div(want, workers_per_block);
  if (requested == 0 && blocks > residency_blocks) blocks = residency_blocks;
  const int64_t workers = c.mul(blocks, workers_per_block);
  if (!c.ok || blocks > max_grid_blocks || workers > kI32Max)
    return refuse(err, "exec: workers = " + std::to_string(requested) + " needs " + std::to_string(blocks) + " blocks: more than one launch can hold (grid limit " +
                           std::to_string(max_grid_blocks) + " blocks, 32-bit worker index)");
  if (all_resident && blocks > residency_blocks)
    return refuse(err, "exec: workers = " + std::to_string(requested) + ": coop needs all " + std::to_string(blocks) + " blocks resident, the device holds " +
                           std::to_string(residency_blocks));
  if (queue && c.add(s.inst, workers) > kI32Max)
    return refuse(err, "exec: " + std::to_string(s.inst) + " task instances + " + std::to_string(workers) +
                           " workers exceed the queue's 32-bit ticket counter (it ends at instances + workers)");
  out->blocks = static_cast<int32_t>(blocks);
  out->workers = static_cast<int32_t>(workers);
  out->nslots = static_cast<int32_t>(workers);
  return true;
}

// Blocks of a helper launch with one thread per element (fill, seed, check kernels).
inline bool helper_blocks(int64_t elements, int32_t threads_per_block, int64_t max_grid_blocks, const char* what, std::string* err) {
  Checked c;
  const int64_t blocks = c.ceil_div(elements, threads_per_block);
  if (!c.ok || blocks > max_grid_blocks)
    return limits_detail::refuse(err, std::string("exec: helper launch '") + what + "' over " + std::to_string(elements) + " elements exceeds the grid limit of " +
                                          std::to_string(max_grid_blocks) + " blocks");
  return true;
}

// Checked launch geometry of one level (avoids narrow int32 `n + wpb - 1` overflow at boundary widths).
struct LevelShape {
  int32_t n = 0;
  int32_t blocks = 0;
  int32_t workers = 0;
};
inline bool level_launch_shape(int32_t count, int32_t nactive, bool warp, int32_t workers_per_block, LevelShape* out) {
  Checked c;
  const int64_t n = c.mul(count, nactive);
  const int64_t blocks = warp ? c.ceil_div(n, workers_per_block) : n;
  const int64_t workers = warp ? c.mul(blocks, workers_per_block) : n;
  if (!c.ok || n > kI32Max || blocks > kI32Max || workers > kI32Max) return false;
  out->n = static_cast<int32_t>(n);
  out->blocks = static_cast<int32_t>(blocks);
  out->workers = static_cast<int32_t>(workers);
  return true;
}

// Wide offset into the [active_cases[ncase], case_seeds[ncase]] table (avoids narrow int32 `ncase + b`).
inline size_t case_seed_offset(int32_t ncase, int32_t b) {
  return static_cast<size_t>(static_cast<uint64_t>(ncase) + static_cast<uint64_t>(b));
}

// Active-case list of the following sweeps. `seen` is caller-owned scratch of ncase bytes (sized at
// create: nothing is allocated here on the accepting path). Nothing is modified on a refusal.
inline bool validate_active(const int32_t* cases, int32_t n, int32_t ncase, std::vector<uint8_t>* seen, std::string* err) {
  using limits_detail::refuse;
  if (n < 0 || n > ncase) return refuse(err, "exec: active case count " + std::to_string(n) + " is outside 0.." + std::to_string(ncase));
  if (n > 0 && cases == nullptr) return refuse(err, "exec: null active case list with count " + std::to_string(n));
  if (static_cast<int64_t>(seen->size()) < ncase) return refuse(err, "exec: active-list scratch was not sized at create");
  for (int32_t i = 0; i < ncase; ++i) (*seen)[static_cast<size_t>(i)] = 0;
  for (int32_t i = 0; i < n; ++i) {
    const int32_t b = cases[i];
    if (b < 0 || b >= ncase) return refuse(err, "exec: active case " + std::to_string(b) + " (entry " + std::to_string(i) + ") is out of range 0.." + std::to_string(ncase - 1));
    if ((*seen)[static_cast<size_t>(b)])
      return refuse(err, "exec: duplicate active case " + std::to_string(b) + " (entry " + std::to_string(i) +
                             "): the cases of a batch are independent only if every entry names a different case slot");
    (*seen)[static_cast<size_t>(b)] = 1;
  }
  return true;
}

}  // namespace swg
