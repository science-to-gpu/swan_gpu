// Unified templated Executor<PointFn, LayoutPolicy, FpProfile> — host & CPU engine (ADR-0006 §1).
//
// Replaces the duplicated execution mechanics of Backend (probe) and TExec (transport) with ONE
// schedule/DAG/active-list/slot/chunking engine parameterized by PointFn, LayoutPolicy, FpProfile:
//   - Checked wide-int bounds on capacity*tasks, expanded CSR/DAG counts, workers, and tickets
//   - Checked sweep-frozen active_cases[] list (no 64-case cap; distinct resident slots;
//     separate logical_id / resident_slot / compact_ordinal via CaseHandle)
//   - Zero global slots when PointFn::kSmemResident is true; bounded exclusive fallback slots
//     min(ready_instances, admitted_workers) with chunking (never modulo aliasing)
//   - CPU modes: serial (rank order), levels (table order), shuffled (within levels), topo
//     (random topological order of conflict DAG), plus caller-supplied explicit task order
#pragma once
#include <chrono>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#include "backend/exec_limits.h"
#include "core/arena.h"
#include "core/device_caps.h"
#include "core/handles.h"
#include "core/lane.h"
#include "core/policy.h"

namespace swg {

// Sweep schedule + conflict DAG in level-contiguous task positions (0 .. ntasks-1).
// Shared by ProbePointFn, TransportPointFn, and generic PointFns.
struct SweepSchedule {
  int32_t ntasks = 0;
  std::vector<int32_t> level_ptr;   // CSR over levels into level-ordered tasks
  std::vector<int32_t> rank_order;  // indices into level-ordered tasks sorted by serial rank
  int32_t max_width = 0;
  std::vector<int32_t> succ_ptr;    // conflict DAG CSR offsets [ntasks + 1]
  std::vector<int32_t> succ;        // conflict DAG CSR targets
  std::vector<int32_t> indeg;       // initial indegree [ntasks]
  std::vector<int32_t> roots;       // zero-indegree tasks
  std::vector<int32_t> succ2;       // optional fixed stencil form [2*ntasks], -1 = none
  bool dag_proven = false;
  std::string dag_violation;
  int32_t nlevels() const { return level_ptr.empty() ? 0 : static_cast<int32_t>(level_ptr.size()) - 1; }
};

struct UnifiedExecConfig {
  std::string executor = "levels";  // cuda: levels|graph|coop|queue; cpu: serial|levels|shuffled|topo
  std::string mapping = "cta";      // cta | warp | hybrid
  std::string layout = "dir";       // dir | freq
  std::string queue_succ = "auto";  // auto | explicit
  int32_t device_ordinal = 0;       // session-specified CUDA device ordinal (never hardcoded 0)
  int32_t workers = 0;              // coop/queue: resident workers (0 = auto)
  int32_t max_slots = 0;            // levels/graph: optional fallback slot cap for chunking (0 = widest)
  int32_t hybrid_min = 256;         // hybrid: instances threshold to switch to warp mapping
  uint32_t seed = 1;                // cpu shuffled / topo PRNG seed
  bool check_each_sweep = false;    // queue: verify control words after every sweep
  int32_t stress = 0;               // queue test-only delay stress
  int32_t queue_mutant = 0;         // queue test-only protocol mutant
  int32_t poll_limit = 1 << 28;     // queue stall bound
  bool allow_zero_capacity = false; // true for transport capacity=0 tests; false for M0 probe guards
  size_t smem_cap_override = 0;     // optional dynamic SMEM byte cap (0 = use queried device opt-in limit)
};

struct UnifiedSweepStats {
  int32_t launches = 0;
  double wall_seconds = 0.0;
  const double* level_seconds = nullptr;
  int32_t nlevels = 0;
};

struct UnifiedExecMetrics {
  DeviceCaps caps;
  std::string executor, mapping, layout, profile, queue_succ;
  int32_t slots = 0;                // allocated global fallback slots (0 if SMEM-resident)
  int32_t slot_high_water = 0;      // max slots simultaneously used in one launch/chunk
  int32_t threads_per_block = 0;    // capability-derived threads per block
  int32_t workers = 0;              // coop/queue resident workers
  int32_t blocks = 0;               // coop/queue resident blocks
  int32_t residency_blocks = 0;     // occupancy * SMs
  int32_t smem_bytes = 0;           // dynamic shared memory per block
  double seconds_context = 0.0;
  double seconds_first_launch = 0.0;
  double seconds_graph_build = 0.0;
  double seconds_graph_update = 0.0;
  double seconds_transpose = 0.0;
  int32_t graph_nodes = 0;
  int64_t graph_device_bytes = 0;
  int32_t transposes = 0;
  uint64_t transpose_bytes = 0;     // out-of-place/SMEM conversion bytes charged at dispatch
  uint64_t h2d_after_create = 0;
  uint64_t d2h_in_solve = 0;
  uint64_t debug_launches = 0;
  uint64_t debug_d2h_transfers = 0;
  uint64_t canary_checks = 0;
  uint64_t queue_tasks = 0, queue_atomics = 0, queue_empty_polls = 0, queue_sweeps = 0;
  int32_t queue_failures = 0, queue_first_error = 0;
  uint64_t level_chunks = 0;        // total chunks launched across levels (== launches when unchunked)
};

// Generic SMEM-resident empty PointFn for declared generic instantiation & 0-slot proof (ADR-0006 §1).
struct EmptyViews {
  const int32_t* ranks = nullptr;
  unsigned long long* touched = nullptr;
};
struct EmptyWorkspace {};

template <class LayoutPolicy, class FpProfile = ActiveFpProfile, class SpillPolicy = NoSpill>
struct EmptyPointFn {
  using Layout = LayoutPolicy;
  using Fp = FpProfile;
  using Spill = SpillPolicy;
  using WorkspaceView = EmptyWorkspace;
  static constexpr bool kSmemResident = true;

  SWG_FN static int32_t serial_rank(const EmptyViews& v, int32_t task_idx) {
    return v.ranks ? v.ranks[task_idx] : task_idx + 1;
  }
  SWG_FN static EmptyWorkspace make_workspace(const EmptyViews&, int32_t /*worker_slot*/, real* /*smem*/) {
    return EmptyWorkspace{};
  }
  template <class Lane>
  SWG_FN static void poison(const EmptyViews&, EmptyWorkspace&, Lane&, real) {}

  template <class Lane>
  SWG_FN static void run(const EmptyViews& v, CaseHandle /*c*/, TaskHandle /*t*/, EmptyWorkspace& /*ws*/, Lane& lane) {
    if (v.touched && lane.leader()) lane.count(v.touched, 0);
  }
};

// Validate a SweepSchedule's conflict DAG (exact same invariants as exec_limits.h validate_dag).
inline bool validate_schedule_dag(const SweepSchedule& t, int s, bool allow_unproven, std::string* err) {
  using limits_detail::refuse;
  const std::string where = "conflict DAG of " + limits_detail::sweep_name(s) + ": ";
  const int64_t n = t.ntasks;
  if (n < 0 || n > kI32Max) return refuse(err, where + "invalid task count");
  if (!t.dag_proven && !allow_unproven) return refuse(err, where + "not proven against the conflict set (" + t.dag_violation + ")");
  if (static_cast<int64_t>(t.succ_ptr.size()) != n + 1 || static_cast<int64_t>(t.indeg.size()) != n)
    return refuse(err, where + "successor index / indegree table does not have one entry per task");
  if (static_cast<int64_t>(t.succ.size()) > kI32Max) return refuse(err, where + "more successor entries than a 32-bit index holds");
  if (t.succ_ptr[0] != 0 || t.succ_ptr[static_cast<size_t>(n)] != static_cast<int32_t>(t.succ.size()))
    return refuse(err, where + "successor index does not cover the successor table");
  for (int64_t i = 0; i < n; ++i)
    if (t.succ_ptr[static_cast<size_t>(i) + 1] < t.succ_ptr[static_cast<size_t>(i)])
      return refuse(err, where + "successor index is not monotone at task " + std::to_string(i));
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
      return refuse(err, where + "indegree of task " + std::to_string(i) + " is " + std::to_string(t.indeg[static_cast<size_t>(i)]) +
                             ", its incoming edges are " + std::to_string(incoming[static_cast<size_t>(i)]));
  if (!t.succ2.empty()) {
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
      int32_t f[2] = {-1, -1};
      int32_t nf = 0;
      if (a[0] >= 0) f[nf++] = a[0];
      if (a[1] >= 0) f[nf++] = a[1];
      const int32_t b = t.succ_ptr[static_cast<size_t>(i)], e = t.succ_ptr[static_cast<size_t>(i) + 1];
      bool same = (e - b) == nf;
      if (same && nf == 1) same = t.succ[static_cast<size_t>(b)] == f[0];
      else if (same && nf == 2) {
        const int32_t c0 = t.succ[static_cast<size_t>(b)], c1 = t.succ[static_cast<size_t>(b) + 1];
        same = (c0 == f[0] && c1 == f[1]) || (c0 == f[1] && c1 == f[0]);
      }
      if (!same) return refuse(err, where + "fixed successor form of task " + std::to_string(i) + " differs from the successor table");
    }
    for (int64_t i = 0; i < n; ++i)
      if (in2[static_cast<size_t>(i)] != t.indeg[static_cast<size_t>(i)])
        return refuse(err, where + "indegree of task " + std::to_string(i) + " differs from the incoming edges of the fixed successor form");
  }
  std::vector<uint8_t> is_root(static_cast<size_t>(n), 0);
  for (const int32_t r : t.roots) {
    if (r < 0 || r >= n) return refuse(err, where + "root " + std::to_string(r) + " is not a task");
    if (t.indeg[static_cast<size_t>(r)] != 0) return refuse(err, where + "root list names task " + std::to_string(r) + ", which has predecessors");
    if (is_root[static_cast<size_t>(r)]) return refuse(err, where + "root list names task " + std::to_string(r) + " twice");
    is_root[static_cast<size_t>(r)] = 1;
  }
  for (int64_t i = 0; i < n; ++i)
    if (t.indeg[static_cast<size_t>(i)] == 0 && !is_root[static_cast<size_t>(i)])
      return refuse(err, where + "root list misses task " + std::to_string(i));
  std::vector<int32_t> stack(t.roots.begin(), t.roots.end());
  int64_t released = 0;
  while (!stack.empty()) {
    const int32_t i = stack.back();
    stack.pop_back();
    ++released;
    for (int32_t k = t.succ_ptr[static_cast<size_t>(i)]; k < t.succ_ptr[static_cast<size_t>(i) + 1]; ++k)
      if (--incoming[static_cast<size_t>(t.succ[static_cast<size_t>(k)])] == 0) stack.push_back(t.succ[static_cast<size_t>(k)]);
  }
  if (released != n)
    return refuse(err, where + "cycle: only " + std::to_string(released) + " of " + std::to_string(n) + " tasks can ever be released");
  return true;
}

// Validate 4 sweep schedules and derive checked wide-int shape (capacity*tasks, widest_inst, CSR bounds).
inline bool validate_schedules(int32_t capacity, bool allow_zero_capacity, const SweepSchedule sched[4], bool need_dag, bool allow_unproven_dag,
                               int32_t slot_reals, int32_t slot_guard, ExecShape* out, std::string* err) {
  using limits_detail::refuse;
  ExecShape s;
  Checked c;
  if (capacity < (allow_zero_capacity ? 0 : 1))
    return refuse(err, "exec: a problem needs at least one case (ncase = " + std::to_string(capacity) + ")");
  if (slot_reals < 0 || slot_guard < 0) return refuse(err, "exec: negative slot geometry");
  const int64_t stride = slot_reals > 0 ? c.add(slot_reals, c.mul(2, slot_guard)) : 0;
  if (!c.ok || stride > kI32Max) return refuse(err, "exec: task slot stride exceeds 32-bit limit");
  s.stride = static_cast<int32_t>(stride);
  for (int sw = 0; sw < 4; ++sw) {
    const SweepSchedule& t = sched[sw];
    const std::string where = limits_detail::sweep_name(sw) + ": ";
    if (t.ntasks < 0 || t.ntasks > kI32Max) return refuse(err, where + "invalid task count");
    const int32_t n = t.ntasks;
    if (t.level_ptr.empty()) {
      if (n != 0) return refuse(err, where + "tasks without a level table");
    } else {
      if (static_cast<int64_t>(t.level_ptr.size()) - 1 > kI32Max) return refuse(err, where + "more levels than a 32-bit index holds");
      if (t.level_ptr.front() != 0 || t.level_ptr.back() != n)
        return refuse(err, where + "level table does not cover the " + std::to_string(n) + " tasks");
      int32_t widest = 0;
      for (size_t l = 0; l + 1 < t.level_ptr.size(); ++l) {
        const int64_t w = static_cast<int64_t>(t.level_ptr[l + 1]) - t.level_ptr[l];
        if (w < 0) return refuse(err, where + "level table is not monotone at level " + std::to_string(l));
        if (w > widest) widest = static_cast<int32_t>(w);
      }
      if (t.max_width != widest)
        return refuse(err, where + "declared level width " + std::to_string(t.max_width) + " is not the widest level (" + std::to_string(widest) + ")");
    }
    if (!t.rank_order.empty()) {
      if (static_cast<int64_t>(t.rank_order.size()) != n) return refuse(err, where + "rank order does not name every task");
      std::vector<uint8_t> seen(static_cast<size_t>(n), 0);
      for (const int32_t r : t.rank_order) {
        if (r < 0 || r >= n || seen[static_cast<size_t>(r)]) return refuse(err, where + "rank order is not a permutation of the tasks");
        seen[static_cast<size_t>(r)] = 1;
      }
    }
    if (need_dag) {
      if (!validate_schedule_dag(t, sw, allow_unproven_dag, err)) return false;
      const int64_t entries = t.succ2.empty() ? static_cast<int64_t>(t.succ.size()) : c.add(c.mul(2, n), 2);
      if (!c.ok || entries > kI32Max) return refuse(err, where + "successor table exceeds the 32-bit index of the queue");
      if (entries > s.dag_entries) s.dag_entries = entries;
    }
    if (t.max_width > s.maxw) s.maxw = t.max_width;
    if (t.nlevels() > s.maxlev) s.maxlev = t.nlevels();
    if (n > s.maxtasks) s.maxtasks = n;
  }
  s.inst = c.mul(s.maxtasks, capacity);
  s.widest_inst = c.mul(s.maxw, capacity);
  if (!c.ok || s.inst > kI32Max)
    return refuse(err, "exec: " + std::to_string(s.maxtasks) + " tasks x " + std::to_string(capacity) +
                           " cases = more task instances per sweep than the 32-bit indices of the executors hold (limit " + std::to_string(kI32Max) + ")");
  *out = s;
  return true;
}

// Bounded exclusive fallback slots for levels/graph with optional chunking (ADR-0006 §1).
// Returns nslots = 0 when smem_resident is true; otherwise min(widest_inst, admitted_slots) rounded
// up to workers_per_block so each chunk worker has an exclusive slot with zero modulo aliasing.
inline bool plan_levels_bounded(const ExecShape& s, bool smem_resident, bool warp_possible, int32_t workers_per_block, int32_t max_slots,
                                int64_t max_grid_blocks, WorkerPlan* out, std::string* err) {
  if (max_slots < 0) return limits_detail::refuse(err, "exec: negative max_slots");
  if (smem_resident) {
    WorkerPlan tmp;
    if (!plan_levels(s, warp_possible, workers_per_block, max_grid_blocks, &tmp, err)) return false;
    out->blocks = 0;
    out->workers = 0;
    out->nslots = 0;  // zero global fallback slots for SMEM-resident kernels!
    return true;
  }
  if (max_slots == 0) {
    return plan_levels(s, warp_possible, workers_per_block, max_grid_blocks, out, err);
  }
  Checked c;
  const int64_t wpb = warp_possible ? workers_per_block : 1;
  const int64_t eff = s.widest_inst < static_cast<int64_t>(max_slots) ? s.widest_inst : static_cast<int64_t>(max_slots);
  const int64_t slots = c.mul(c.ceil_div(eff, wpb), wpb);
  if (!c.ok || slots > kI32Max || eff > max_grid_blocks)
    return limits_detail::refuse(err, "exec: chunked level launch exceeds grid or 32-bit worker limit");
  out->blocks = 0;
  out->workers = 0;
  out->nslots = slots < 1 ? 1 : static_cast<int32_t>(slots);
  return true;
}

// --- Unified CPU Executor --------------------------------------------------------------------------
template <class PointFn, class LayoutPolicy, class FpProfile = ActiveFpProfile>
class CpuExecutor {
 public:
  enum class Mode { serial, levels, shuffled, topo };

  bool init(int32_t capacity, const SweepSchedule sched[4], const UnifiedExecConfig& cfg, int32_t slot_reals, int32_t slot_guard,
            int32_t smem_reals_per_worker, bool allow_unproven_dag, Arena* arena, std::string* err) {
    if (cfg.executor == "serial") mode_ = Mode::serial;
    else if (cfg.executor == "levels") mode_ = Mode::levels;
    else if (cfg.executor == "shuffled") mode_ = Mode::shuffled;
    else if (cfg.executor == "topo") mode_ = Mode::topo;
    else {
      if (err) *err = "cpu: unknown executor '" + cfg.executor + "' (serial | levels | shuffled | topo)";
      return false;
    }
    cfg_ = cfg;
    rng_ = cfg.seed ? cfg.seed : 1u;
    capacity_ = capacity;
    slot_guard_ = PointFn::kSmemResident ? 0 : slot_guard;
    smem_stride_ = smem_reals_per_worker;
    for (int s = 0; s < 4; ++s) sched_[s] = sched[s];

    ExecShape sh;
    const int32_t eff_slot_reals = PointFn::kSmemResident ? 0 : slot_reals;
    if (!validate_schedules(capacity, cfg.allow_zero_capacity, sched_, mode_ == Mode::topo, allow_unproven_dag, eff_slot_reals, slot_guard_, &sh, err))
      return false;
    shape_ = sh;
    stride_ = sh.stride;
    if (PointFn::kSmemResident || eff_slot_reals == 0) {
      nslots_ = 0;
    } else if (mode_ == Mode::shuffled) {
      int64_t want = sh.widest_inst > 0 ? sh.widest_inst : 1;
      if (cfg.max_slots > 0 && want > cfg.max_slots) want = cfg.max_slots;
      nslots_ = static_cast<int32_t>(want);
    } else {
      nslots_ = 1;
    }

    auto reg = [&](int* id, const char* name, int64_t count, int64_t elem) {
      uint64_t bytes = 0;
      if (!region_bytes(count, elem, name, &bytes, err)) return false;
      *id = arena->reserve(name, bytes);
      return true;
    };
    const int64_t inst = sh.inst > 0 ? sh.inst : 1;
    const int64_t order_cap = mode_ == Mode::topo ? inst : (sh.widest_inst > 0 ? sh.widest_inst : 1);
    const int32_t smem_slots = nslots_ > 0 ? nslots_ : 1;
    if (nslots_ > 0 && stride_ > 0) {
      if (!reg(&r_slots_, "task slots", static_cast<int64_t>(nslots_) * stride_, sizeof(real))) return false;
    } else {
      r_slots_ = -1;
    }
    if (smem_stride_ > 0) {
      if (!reg(&r_smem_, "worker smem planes", static_cast<int64_t>(smem_slots) * smem_stride_, sizeof(real))) return false;
    } else {
      r_smem_ = -1;
    }
    if (!reg(&r_perm_, "order scratch", order_cap, sizeof(int32_t)) ||
        !reg(&r_indeg_, "dependency counters (topo)", mode_ == Mode::topo ? inst : 1, sizeof(int32_t)) ||
        !reg(&r_times_, "level timers", sh.maxlev > 0 ? sh.maxlev : 1, sizeof(double)))
      return false;

    active_.resize(static_cast<size_t>(capacity_));
    logical_.resize(static_cast<size_t>(capacity_));
    for (int32_t b = 0; b < capacity_; ++b) {
      active_[static_cast<size_t>(b)] = b;
      logical_[static_cast<size_t>(b)] = b;
    }
    nactive_ = capacity_;
    seen_.assign(static_cast<size_t>(capacity_), 0);
    metrics_.caps = host_device_caps();
    metrics_.executor = cfg.executor;
    metrics_.mapping = "thread";
    metrics_.layout = LayoutPolicy::name();
    metrics_.profile = FpProfile::name();
    metrics_.slots = nslots_;
    metrics_.threads_per_block = 1;
    return true;
  }

  void post_commit(Arena* arena, uint32_t canary_bits) {
    arena_ = arena;
    canary_bits_ = canary_bits;
    if (kDebugChecks) fill_slots();
  }

  bool set_active(const int32_t* cases, int32_t n, std::string* err, const int32_t* logical_ids = nullptr) {
    if (!validate_active(cases, n, capacity_, &seen_, err)) return false;
    for (int32_t i = 0; i < n; ++i) {
      active_[static_cast<size_t>(i)] = cases[i];
      logical_[static_cast<size_t>(i)] = logical_ids ? logical_ids[i] : cases[i];
    }
    nactive_ = n;
    return true;
  }

  real* slots_ptr() const { return r_slots_ >= 0 ? static_cast<real*>(arena_->ptr(r_slots_)) : nullptr; }
  int32_t nslots() const { return nslots_; }
  int32_t slot_stride() const { return stride_; }
  int32_t slot_guard() const { return slot_guard_; }
  int32_t nactive() const { return nactive_; }
  const int32_t* active_cases() const { return active_.data(); }
  const int32_t* logical_ids() const { return logical_.data(); }
  const UnifiedExecMetrics& metrics() const { return metrics_; }
  UnifiedExecMetrics& metrics_mut() { return metrics_; }

  template <class Views, class Lane>
  bool run_sweep(int sweep, const Views& v, const int32_t* explicit_order, bool profile_levels, UnifiedSweepStats* st, Lane& lane,
                 std::string* err) {
    const SweepSchedule& s = sched_[sweep];
    double* times = static_cast<double*>(arena_->ptr(r_times_));
    real* smem_base = r_smem_ >= 0 ? static_cast<real*>(arena_->ptr(r_smem_)) : nullptr;
    const double t0 = now();
    st->launches = 0;
    st->level_seconds = nullptr;
    st->nlevels = s.nlevels();
    if (nactive_ == 0 || s.ntasks == 0) {
      st->wall_seconds = now() - t0;
      return true;
    }

    auto exec_one = [&](int32_t compact, int32_t task_idx, int32_t wslot) -> bool {
      const int32_t res_slot = active_[static_cast<size_t>(compact)];
      const int32_t log_id = logical_[static_cast<size_t>(compact)];
      const int32_t eff_slot = PointFn::kSmemResident ? -1 : wslot;
      real* smem = smem_base ? smem_base + static_cast<int64_t>(eff_slot >= 0 ? eff_slot : 0) * smem_stride_ : nullptr;
      CaseHandle ch{log_id, res_slot, compact};
      TaskHandle th{task_idx, PointFn::serial_rank(v, task_idx), eff_slot};
      auto ws = PointFn::make_workspace(v, eff_slot, smem);
      if (kDebugChecks) PointFn::poison(v, ws, lane, poison());
      PointFn::run(v, ch, th, ws, lane);
      return true;
    };

    if (explicit_order != nullptr) {
      // Explicit caller-specified task order (transport order-equivalence tests)
      for (int32_t i = 0; i < s.ntasks; ++i) {
        const int32_t it = explicit_order[i];
        if (it < 0 || it >= s.ntasks) {
          if (err) *err = "cpu executor: task order out of range";
          return false;
        }
        for (int32_t b = 0; b < nactive_; ++b) {
          exec_one(b, it, 0);
          if (kDebugChecks && !check_canaries(1, err)) return false;
        }
      }
      st->launches = s.nlevels();
    } else if (mode_ == Mode::serial) {
      for (int32_t b = 0; b < nactive_; ++b) {
        if (!s.rank_order.empty()) {
          for (int32_t r : s.rank_order) {
            exec_one(b, r, 0);
            if (kDebugChecks && !check_canaries(1, err)) return false;
          }
        } else {
          for (int32_t r = 0; r < s.ntasks; ++r) {
            exec_one(b, r, 0);
            if (kDebugChecks && !check_canaries(1, err)) return false;
          }
        }
      }
      st->launches = s.nlevels();
    } else if (mode_ == Mode::levels) {
      for (int32_t l = 0; l < s.nlevels(); ++l) {
        const double tl = profile_levels ? now() : 0.0;
        const int32_t first = s.level_ptr[static_cast<size_t>(l)];
        const int32_t count = s.level_ptr[static_cast<size_t>(l) + 1] - first;
        for (int32_t b = 0; b < nactive_; ++b) {
          for (int32_t j = 0; j < count; ++j) {
            exec_one(b, first + j, 0);
            if (kDebugChecks && !check_canaries(1, err)) return false;
          }
        }
        ++st->launches;
        ++metrics_.level_chunks;
        if (profile_levels) times[l] = now() - tl;
      }
    } else if (mode_ == Mode::shuffled) {
      int32_t* perm = static_cast<int32_t*>(arena_->ptr(r_perm_));
      for (int32_t l = 0; l < s.nlevels(); ++l) {
        const double tl = profile_levels ? now() : 0.0;
        const int32_t first = s.level_ptr[static_cast<size_t>(l)];
        const int32_t count = s.level_ptr[static_cast<size_t>(l) + 1] - first;
        const int32_t n = count * nactive_;
        for (int32_t i = 0; i < n; ++i) perm[i] = i;
        for (int32_t i = n - 1; i > 0; --i) {
          const int32_t j = static_cast<int32_t>(next_random() % static_cast<uint32_t>(i + 1));
          const int32_t tmp = perm[i];
          perm[i] = perm[j];
          perm[j] = tmp;
        }
        // Chunked exclusive slot assignment when nslots_ < n (never modulo aliasing within a chunk)
        const int32_t step = (!PointFn::kSmemResident && nslots_ > 0) ? nslots_ : n;
        for (int32_t off = 0; off < n; off += step) {
          const int32_t chunk = (n - off < step) ? (n - off) : step;
          for (int32_t ci = 0; ci < chunk; ++ci) {
            const int32_t pi = perm[off + ci];
            const int32_t slot = (!PointFn::kSmemResident && step == n) ? pi : ci;
            exec_one(pi / count, first + pi % count, slot);
          }
          if (kDebugChecks && !check_canaries(chunk, err)) return false;
          if (chunk > metrics_.slot_high_water) metrics_.slot_high_water = chunk;
          ++metrics_.level_chunks;
        }
        ++st->launches;
        if (profile_levels) times[l] = now() - tl;
      }
    } else {
      // mode_ == Mode::topo: random legal topological order over all active cases
      const int32_t nt = s.ntasks;
      int32_t* ready = static_cast<int32_t*>(arena_->ptr(r_perm_));
      int32_t* indeg = static_cast<int32_t*>(arena_->ptr(r_indeg_));
      int32_t nready = 0;
      for (int32_t b = 0; b < nactive_; ++b)
        for (int32_t t = 0; t < nt; ++t) {
          indeg[b * nt + t] = s.indeg[static_cast<size_t>(t)];
          if (indeg[b * nt + t] == 0) ready[nready++] = b * nt + t;
        }
      int64_t executed = 0;
      while (nready > 0) {
        const int32_t pick = static_cast<int32_t>(next_random() % static_cast<uint32_t>(nready));
        const int32_t inst = ready[pick];
        ready[pick] = ready[--nready];
        const int32_t b = inst / nt, t = inst - b * nt;
        exec_one(b, t, 0);
        if (kDebugChecks && !check_canaries(1, err)) return false;
        ++executed;
        for (int32_t e = s.succ_ptr[static_cast<size_t>(t)]; e < s.succ_ptr[static_cast<size_t>(t) + 1]; ++e) {
          const int32_t si = b * nt + s.succ[static_cast<size_t>(e)];
          if (--indeg[si] == 0) ready[nready++] = si;
        }
      }
      if (executed != static_cast<int64_t>(nt) * nactive_) {
        if (err) *err = "cpu-topo: the conflict DAG did not release every task (cycle?)";
        return false;
      }
      st->launches = s.nlevels();
    }
    if (mode_ != Mode::shuffled && !PointFn::kSmemResident && metrics_.slot_high_water < 1) metrics_.slot_high_water = 1;
    st->wall_seconds = now() - t0;
    st->level_seconds = (profile_levels && (mode_ == Mode::shuffled || mode_ == Mode::levels)) ? times : nullptr;
    return true;
  }

  template <class Views, class Lane>
  void run_single_task(const Views& v, CaseHandle ch, TaskHandle th, Lane& lane) {
    real* smem = r_smem_ >= 0 ? static_cast<real*>(arena_->ptr(r_smem_)) : nullptr;
    auto ws = PointFn::make_workspace(v, PointFn::kSmemResident ? -1 : 0, smem);
    if (kDebugChecks) PointFn::poison(v, ws, lane, poison());
    PointFn::run(v, ch, th, ws, lane);
  }

 private:
  static double now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
  }
  static real poison() { return std::numeric_limits<real>::quiet_NaN(); }
  uint32_t next_random() {
    rng_ ^= rng_ << 13;
    rng_ ^= rng_ >> 17;
    rng_ ^= rng_ << 5;
    return rng_;
  }
  void fill_slots() {
    if (r_slots_ >= 0 && nslots_ > 0 && stride_ > 0) {
      real* s = static_cast<real*>(arena_->ptr(r_slots_));
      real canary;
      std::memcpy(&canary, &canary_bits_, sizeof canary);
      for (int32_t i = 0; i < nslots_; ++i) {
        real* p = s + static_cast<int64_t>(i) * stride_;
        for (int32_t g = 0; g < slot_guard_; ++g) p[g] = canary;
        for (int32_t j = slot_guard_; j < stride_ - slot_guard_; ++j) p[j] = poison();
        for (int32_t g = stride_ - slot_guard_; g < stride_; ++g) p[g] = canary;
      }
    }
    if (r_smem_ >= 0 && smem_stride_ > 0) {
      const int32_t smem_slots = nslots_ > 0 ? nslots_ : 1;
      real* m = static_cast<real*>(arena_->ptr(r_smem_));
      for (int64_t j = 0; j < static_cast<int64_t>(smem_slots) * smem_stride_; ++j) m[j] = poison();
    }
  }
  bool check_canaries(int32_t used, std::string* err) {
    if (r_slots_ < 0 || slot_guard_ <= 0) return true;
    const real* s = static_cast<const real*>(arena_->ptr(r_slots_));
    for (int32_t i = 0; i < used && i < nslots_; ++i) {
      const real* p = s + static_cast<int64_t>(i) * stride_;
      for (int32_t g = 0; g < slot_guard_; ++g) {
        uint32_t a, b;
        std::memcpy(&a, &p[g], 4);
        std::memcpy(&b, &p[stride_ - 1 - g], 4);
        if (a != canary_bits_ || b != canary_bits_) {
          if (err) *err = "slot canary overwritten in slot " + std::to_string(i);
          return false;
        }
      }
      ++metrics_.canary_checks;
    }
    return true;
  }

  Mode mode_ = Mode::serial;
  UnifiedExecConfig cfg_;
  uint32_t rng_ = 1;
  int32_t capacity_ = 0, nactive_ = 0, nslots_ = 0, stride_ = 0, slot_guard_ = 0, smem_stride_ = 0;
  uint32_t canary_bits_ = kCanaryBits;
  SweepSchedule sched_[4];
  ExecShape shape_;
  Arena* arena_ = nullptr;
  int r_slots_ = -1, r_smem_ = -1, r_perm_ = -1, r_indeg_ = -1, r_times_ = -1;
  std::vector<int32_t> active_, logical_;
  std::vector<uint8_t> seen_;
  UnifiedExecMetrics metrics_;
};

}  // namespace swg
