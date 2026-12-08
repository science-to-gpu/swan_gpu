// Backend interface of the launch layer (design §2, §4.3, §4.5).
//   cpu  : serial rank (the oracle's loop order) | shuffled legal level order | random legal
//          topological order of the conflict DAG — no CUDA mechanics on the CPU
//   cuda : executors  levels (reference: one launch per level) | graph (CUDA-graph replay of the level
//          sequence) | coop (one resident cooperative launch per sweep, grid.sync per level) | queue
//          (one persistent launch per sweep, ready queue on the conflict DAG, src/sched/ready_queue.h)
//          mappings   cta (one thread block per task) | warp (one warp per task, several per block) |
//          hybrid (levels only: warp mapping on wide levels)
//          layouts    dir (SWAN's direction-fast bins) | freq (frequency-fast), through strided views
// Every variant must give the bytes of cpu serial; the reference executor stays levels + cta + dir
// until design §4.5's selection rule promotes another.
#pragma once
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "core/probe.h"

namespace swg {

struct SweepTables {
  std::vector<ProbeTask> tasks;     // level-contiguous (order of the proven schedule)
  std::vector<int32_t> level_ptr;   // CSR into tasks
  std::vector<int32_t> rank_order;  // indices into tasks, sorted by serial rank
  int32_t max_width = 0;
  // Conflict DAG of the sweep in task POSITIONS (indices into `tasks`), src/sched/dag.h.
  std::vector<int32_t> succ_ptr, succ, indeg, roots;
  std::vector<int32_t> succ2;       // fixed stencil form [task][2], -1 = none; empty unless it IS the DAG
  bool dag_proven = false;          // check_dag accepted the DAG against the sweep's conflict set
  std::string dag_violation;
  // Serial audit of the probe's reads: rank of the task that produced the version read through slot
  // x / y (kProducerEntry = version at sweep start, kProducerNoRead = the task does not read).
  std::vector<int32_t> producer_x, producer_y;
  int32_t nlevels() const { return level_ptr.empty() ? 0 : static_cast<int32_t>(level_ptr.size()) - 1; }
};

struct ProbeProblem {
  int32_t ncase = 1;                // batch dimension B: independent same-shape cases
  int32_t npoint = 0, mdc = 0, msc = 0, nbins = 0;
  SweepTables sweep[4];
  bool mutant = false;
  bool dag_mutant = false;          // declared experiment: a sweep's executor DAG misses a conflict edge (cpu only)
  uint64_t budget_bytes = 0;        // admission budget of the arena
  ProbeCost cost;                   // all zero = the M0 probe
  std::vector<int32_t> case_seed;   // per case: seed of the work hash (empty = case index)
};

// Execution variant. Unknown names are refused at create (never a guess).
struct ExecConfig {
  std::string executor = "levels";  // cuda: levels | graph | coop | queue;  cpu: serial | shuffled | topo
  std::string mapping = "cta";      // cta | warp | hybrid
  std::string layout = "dir";       // dir | freq
  std::string queue_succ = "auto";  // auto: fixed stencil form when it is the conflict DAG | explicit: CSR
  int32_t workers = 0;              // coop/queue: resident workers, 0 = min(residency, widest level x B)
  int32_t max_slots = 0;            // levels/graph: optional fallback slot cap for chunking (0 = widest)
  int32_t device_ordinal = 0;       // CUDA device ordinal from session spec (never hardcoded 0)
  int32_t hybrid_min = 256;         // hybrid: instances in a level from which the warp mapping is used
  uint32_t seed = 1;                // cpu shuffled / topo
  bool trace = false;               // read-producer trace (debug; adds a memset per sweep)
  bool check_each_sweep = false;    // queue: read the control words back after every sweep (tests)
  int32_t stress = 0;               // queue, test only: injected delays (0 = none)
  int32_t queue_mutant = 0;         // queue, test only: kRqMut* (src/sched/ready_queue.h)
  int32_t poll_limit = 1 << 28;     // queue: empty polls of one ticket before a stall is reported
  bool poison_witness = false;      // test only: every task reports whether its workspace was poisoned at its start
};

struct SweepStats {
  int32_t launches = 0;             // kernel launches (cuda) / level batches (cpu)
  double wall_seconds = 0.0;        // sweep start → all tasks complete
  const double* level_seconds = nullptr;  // per-level wall incl. sync, only in profile mode (levels executor)
  int32_t nlevels = 0;
};

struct BackendReport {
  std::string device;               // device/driver description (cuda) or "host"
  std::string arena_table;
  uint64_t arena_bytes = 0;
  uint64_t arena_allocations = 0;   // must be 1
  uint64_t arena_late_requests = 0; // must be 0: nothing is allocated after create
  int32_t slots = 0;                // per-task slots in the arena
  int32_t slot_high_water = 0;      // most slots used by one launch
  int32_t threads_per_block = 0;
  double seconds_context = 0.0, seconds_arena = 0.0, seconds_upload = 0.0;
  // debug builds only (SWG_DEBUG_CHECKS): slot fill + guard check launches and the 8-byte guard read-back
  // per level — not part of the release launch count or latency
  uint64_t debug_launches = 0, debug_d2h_transfers = 0;
  double seconds_first_launch = 0.0;  // first launch of the process + sync (cuda: includes the lazy module load)
  uint64_t canary_checks = 0;       // debug builds: slots checked after launches
  // --- lane m1a-exec ---
  std::string executor, mapping, layout, queue_succ;
  int32_t workers = 0;              // coop/queue: workers launched (blocks x workers per block)
  int32_t blocks = 0;               // coop/queue: thread blocks launched
  int32_t residency_blocks = 0;     // blocks of this kernel that can be resident at once (occupancy x SMs)
  int32_t smem_bytes = 0;           // dynamic shared memory per block
  double seconds_graph_build = 0.0; // graph: creation + instantiation of all sweep graphs
  double seconds_graph_update = 0.0;// graph: node updates after a change of the active case list
  int32_t graph_nodes = 0;
  int64_t graph_device_bytes = 0;   // graph: device memory taken outside the arena by creation + instantiation (free-memory difference)
  double seconds_transpose = 0.0;   // freq layout: device transposes at create and before the download
  int32_t transposes = 0;
  uint64_t transpose_bytes = 0;     // layout conversion bytes charged at dispatch
  uint64_t h2d_after_create = 0;    // host→device transfers after create (active-case list at iteration boundaries)
  uint64_t d2h_in_solve = 0;        // device→host transfers before the download (check_each_sweep, trace)
  // queue statistics over all sweeps
  uint64_t queue_tasks = 0, queue_atomics = 0, queue_empty_polls = 0, queue_sweeps = 0;
  int32_t queue_failures = 0, queue_first_error = 0;
  // poison witness (ExecConfig::poison_witness): tasks that use a workspace / those that found an
  // unpoisoned word at their start. Debug builds must report 0 of N; release builds do not poison.
  uint64_t witness_tasks = 0, witness_unpoisoned_tasks = 0;
};

class Backend {
 public:
  virtual ~Backend() = default;
  virtual const char* name() const = 0;
  // context, arena (admission test + the single allocation), upload of state and task tables
  virtual bool create(const ProbeProblem& p, const float* state0, std::string* err) = 0;
  // Active cases for the following sweeps (retirement at an iteration boundary). Default: all cases.
  // PRECONDITION, enforced here (src/backend/exec_limits.h validate_active): 0 <= n <= ncase, every entry
  // a case slot in range and NO slot named twice. The cases of a batch are independent task-graph
  // instances only if they are different states; a repeated slot would run one state twice with no
  // conflict edge between the two instances (silently wrong, a race on concurrent executors). A refused
  // call changes nothing: the previous active list stays in force (if a device transfer or graph update
  // fails and rollback also fails, the backend latches a terminal error so subsequent calls fail closed).
  // Case SEEDS may repeat; slots may not.
  virtual bool set_active(const int32_t* cases, int32_t n, std::string* err) = 0;
  // one sweep (0..3) of the schedule; profile_levels forces a sync after every level and times it
  virtual bool run_sweep(int sweep, bool profile_levels, SweepStats* st, std::string* err) = 0;
  // trace mode: producers seen by the tasks of the sweep just run, [case][task][4]
  virtual bool download_trace(int sweep, int32_t* out, std::string* err) = 0;
  virtual bool download(float* state, std::string* err) = 0;
  virtual bool counters(unsigned long long out[kNumCounters], std::string* err) = 0;
  virtual BackendReport report() const = 0;
  virtual void destroy() = 0;
};

// backend: "cpu" or "cuda". nullptr (with *err) for an unknown variant or a build without cuda.
std::unique_ptr<Backend> make_backend(const std::string& backend, const ExecConfig& cfg, std::string* err);
// M0 entry points (kept): cpu serial / shuffled, cuda reference executor
std::unique_ptr<Backend> make_cpu_backend(bool shuffled, uint32_t seed);
std::unique_ptr<Backend> make_cpu_backend(const ExecConfig& cfg, std::string* err);
// nullptr when the library was built without the cuda backend
std::unique_ptr<Backend> make_cuda_backend();
std::unique_ptr<Backend> make_cuda_backend(const ExecConfig& cfg, std::string* err);
bool have_cuda_backend();
// Generic SMEM-resident EmptyPointFn 0-global-slot smoke test on CUDA (ADR-0006 §1).
bool run_empty_pointfn_cuda_smoke(int32_t ntasks, int32_t ncase, int32_t device_ordinal, int32_t* out_slots, uint64_t* out_touched,
                                  std::string* err);

// slot layout shared by the backends: [guard][workspace][guard] reals; guards exist in debug builds
#if defined(SWG_DEBUG_CHECKS)
constexpr int32_t kSlotGuard = 16;
constexpr bool kDebugChecks = true;
#else
constexpr int32_t kSlotGuard = 0;
constexpr bool kDebugChecks = false;
#endif
constexpr uint32_t kCanaryBits = 0x5C5C5C5Cu;  // guard pattern (a finite float, never produced by the probe)

// Canonical (SWAN, direction-fast: bin = is*MDC + id) ↔ frequency-fast (bin = id*MSC + is), per point.
inline void permute_bins(const float* src, float* dst, int64_t npoints, int32_t mdc, int32_t msc, bool to_freq) {
  const int64_t nb = static_cast<int64_t>(mdc) * msc;
  for (int64_t p = 0; p < npoints; ++p)
    for (int32_t is = 0; is < msc; ++is)
      for (int32_t id = 0; id < mdc; ++id) {
        const int64_t c = p * nb + static_cast<int64_t>(is) * mdc + id, f = p * nb + static_cast<int64_t>(id) * msc + is;
        if (to_freq) dst[f] = src[c];
        else dst[c] = src[f];
      }
}

}  // namespace swg
