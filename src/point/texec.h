// Execution layer of the transport slice (m1a-transport + ADR-0006 §§1, 3):
// Thin adapter over the unified templated Executor<TransportPointFn<LayoutPolicy, FpProfile>, ...>.
//
// ADR-0006 upgrades:
//   - kTMaxCases = 64 cap and uint64_t casemask REMOVED: arbitrary VRAM-bounded batch capacity
//     driven by checked sweep-frozen active_cases[] (tested for capacities 0, 1, 63, 64, 65+).
//   - Per-case CaseState (logical_id, resident_slot, params, step, iter, predictor, PRECOR, MODGAM,
//     status, margin, exact per-case counters, deterministic serial-rank first diagnostic).
//   - Compile-time LayoutPolicy (DirFast / FreqFast) on BOTH CPU and CUDA, with canonical host I/O,
//     repeated download+resume, and layout conversion bytes/time charged at dispatch.
//   - All 4 CUDA executors (levels, graph, coop, queue) and mappings (cta, warp, hybrid) with
//     capability-derived block shapes and session device ordinal (ZERO hardcoded 128/32/device 0).
#pragma once
#include <cstdint>
#include <memory>
#include <string>

#include "phys/conv_reduce.h"
#include "point/tcase.h"
#include "point/tmodel.h"

namespace swg {

#if defined(SWG_DEBUG_CHECKS)
constexpr int32_t kTSlotGuard = 16;
constexpr bool kTDebugChecks = true;
#else
constexpr int32_t kTSlotGuard = 0;
constexpr bool kTDebugChecks = false;
#endif
constexpr uint32_t kTCanaryBits = 0x5C5C5C5Cu;  // guard pattern of a slot (debug builds)

struct TExecSpec {
  int32_t ncase = 1;                // batch capacity (>= 0; VRAM-bounded, NO 64-case cap)
  const TTables* tab = nullptr;     // tables, split geom/state, and conflict DAGs (borrowed until destroy)
  const real* spcsig = nullptr;     // [msc]
  bool ac1 = false;                 // second time level resident (nonstationary)
  int32_t max_scatter = 0;          // boundary spectra one handoff may scatter (per case)
  uint64_t budget_bytes = 0;        // published per-option budget (admission test)
  bool layout_freq = false;         // compat alias for layout = "freq"
  std::string executor = "levels";  // cuda: levels|graph|coop|queue; cpu: levels|serial|shuffled|topo
  std::string mapping = "";         // empty = backend default (CUDA §4.5 winner: "hybrid" for levels/graph, "cta" else; CPU: "thread")
  std::string layout = "";          // empty = backend default (CUDA §4.5 winner: "freq"; CPU: "dir"; explicit: dir|freq)
  std::string queue_succ = "auto";  // auto | explicit
  int32_t device_ordinal = 0;       // session-specified CUDA device ordinal (never hardcoded 0)
  int32_t workers = 0;              // coop/queue resident workers (0 = auto)
  int32_t max_slots = 0;            // levels/graph bounded fallback slot cap for chunking (0 = widest)
  int32_t hybrid_min = 256;         // hybrid mapping instance threshold
  uint32_t seed = 1;                // cpu shuffled / topo seed
  bool check_each_sweep = false;    // queue: verify control words after every sweep
  int32_t stress = 0;               // queue test-only delay stress
  int32_t queue_mutant = 0;         // queue test-only protocol mutant
  bool allow_unproven_dag = false;  // mutant runs only
  bool force_global_fallback = false; // test/diagnostic switch: bypass SMEM tile and exercise bounded global slots
  size_t smem_cap_override = 0;     // optional SMEM byte cap override (0 = queried device opt-in cap)
  bool enable_ab_split = false;     // opt-in diagnostic/ablation switch: OFF by default until physical DRAM traffic is certified
};

struct TExecReport {
  std::string device;
  std::string executor, mapping, layout, profile, queue_succ;
  std::string arena_table;
  uint64_t arena_bytes = 0, arena_allocations = 0, arena_late_requests = 0;
  int32_t slots = 0, slot_high_water = 0, threads_per_block = 0;
  int32_t workers = 0, blocks = 0, residency_blocks = 0, smem_bytes = 0;
  int32_t graph_nodes = 0, transposes = 0;
  int64_t graph_device_bytes = 0;
  double seconds_context = 0, seconds_arena = 0, seconds_upload = 0, seconds_first_launch = 0;
  double seconds_graph_build = 0, seconds_graph_update = 0, seconds_transpose = 0;
  uint64_t launches = 0;            // task launches (levels/graph/coop/queue sweep launches)
  uint64_t aux_launches = 0;        // column zeroing, moments, scatter, param sync
  uint64_t level_chunks = 0;        // total level chunks launched (== launches when unchunked)
  uint64_t h2d_transfers = 0, h2d_bytes = 0, d2h_transfers = 0, d2h_bytes = 0;
  uint64_t conv_d2h_transfers = 0, conv_d2h_bytes = 0;  // convergence record (part of d2h)
  uint64_t split_a_sweeps = 0;      // ADR-0006 §2 non-predictor sweeps executed via split A->B
  uint64_t transpose_bytes = 0, h2d_after_create = 0;
  uint64_t debug_launches = 0, canary_checks = 0;
  uint64_t queue_tasks = 0, queue_atomics = 0, queue_empty_polls = 0, queue_sweeps = 0;
  int32_t queue_failures = 0, queue_first_error = 0;
};

class TExec {
 public:
  virtual ~TExec() = default;
  virtual const char* name() const = 0;
  // context, admission test, single arena allocation, upload of split tables & schedules
  virtual bool create(const TExecSpec& spec, std::string* err) = 0;
  // state of one resident slot (canonical SWAN DirFast host layout); null leaves array unchanged
  virtual bool upload_state(int32_t icase, const real* ac2, const real* ac1, std::string* err) = 0;
  virtual bool upload_cols(int32_t icase, const real* cols, std::string* err) = 0;  // [kNumCols][npoint]
  virtual bool download_state(int32_t icase, real* ac2, real* ac1, real* cols, std::string* err) = 0;
  // Sweep-frozen active list (ADR-0006 §3): distinct resident slots [0..ncase-1], optional logical_ids.
  // Validated in full before any state/graph mutation; transactional rollback on CUDA graph update failure.
  virtual bool set_active(const int32_t* slots, int32_t n, std::string* err, const int32_t* logical_ids = nullptr) = 0;
  virtual int32_t active_count() const = 0;
  // Per-case private CaseState accessors (preserves counters unless reset_counters == true).
  virtual bool set_case_state(int32_t icase, const CaseState& cs, bool reset_counters, std::string* err) = 0;
  virtual bool get_case_state(int32_t icase, CaseState* cs, std::string* err) = 0;
  virtual bool reset_counters(std::string* err) = 0;
  // columns of `colmask` (bit c = column c) := 0 for all currently active cases (retired untouched)
  virtual bool zero_cols(uint32_t colmask, std::string* err) = 0;
  // one sweep (0..3) for currently active cases, broadcasting uniform TParams `p` when changed.
  // `order` (cpu backends only): explicit task order into level-ordered table; null = executor default.
  virtual bool sweep(int s, const TParams& p, const int32_t* order, std::string* err) = 0;
  // one sweep (0..3) using each active case's own private CaseState::params & predictor.
  virtual bool sweep_batch(int s, const int32_t* order, std::string* err) = 0;
  // convergence record: raw moments [ncase][npoint][2] of AC2 (legacy / direct unit-test helper)
  virtual bool moments(real* m, std::string* err) = 0;
  // Single-owner device INSAC / SWSTPC convergence reduction (ADR-0006 §3.4):
  //   has_device_conv : true for executors implementing device conv_begin/conv_step/download_conv_del;
  //                     false for legacy TExec subclasses (CExec, WExec, M1PosExec), which fall back to moments().
  //   conv_begin : initialize device 3-level convergence histories + INSAC (zero D2H!)
  //   conv_step  : coalesced moments + SWSTPC + reduction for active cases, compact 64B/case D2H
  //   download_conv_del : download DELHS/DELTM of one case on materialize() (outside iteration loop)
  virtual bool has_device_conv() const { return false; }
  virtual bool conv_begin(const ConvParams&, std::string* err) {
    if (err) *err = "device convergence not supported by this executor";
    return false;
  }
  virtual bool conv_step(const ConvParams&, int32_t, bool, ConvCaseSummary*, std::string* err) {
    if (err) *err = "device convergence not supported by this executor";
    return false;
  }
  virtual bool download_conv_del(int32_t, real*, real*, std::string* err) {
    if (err) *err = "device convergence not supported by this executor";
    return false;
  }
  // SNEXTI handoff (swanmain.ftn:7160-7228): AC1 := AC2 for every resident case; boundary spectra into AC2
  virtual bool copy_ac1(std::string* err) = 0;
  virtual bool scatter(int32_t icase, const int32_t* k, const real* spectra, int32_t n, std::string* err) = 0;
  // D1 single-task replay (design §6): runs ONE task on case 0 through the same kernel entry as a level.
  virtual bool replay_task(const TTask& t, const TParams& p, real* ac2, const real* ac1, real* cols, real* slot,
                           unsigned long long cnt[kTNumCounters], std::string* err) = 0;
  // branch witnesses of replay_task (cpu executor only; [kTNumWitness + 1], null = off)
  virtual void set_witness(unsigned long long*) {}
  // exact per-case counters & deterministic earliest FirstDiag for one resident slot
  virtual bool case_counters(int32_t icase, unsigned long long out[kTNumCounters], FirstDiag* first_diag, std::string* err) = 0;
  // aggregate counters summed across all resident slots [0..ncase-1]
  virtual bool counters(unsigned long long out[kTNumCounters], std::string* err) = 0;
  virtual TExecReport report() const = 0;
  // kernel launches so far, level launches + auxiliary ones (no allocation: usable inside the loop)
  virtual uint64_t launches() const = 0;
  virtual void destroy() = 0;
};

std::unique_ptr<TExec> make_texec_cpu();
std::unique_ptr<TExec> make_texec_cuda();  // nullptr when built without cuda
bool have_texec_cuda();

// Per-option memory budget of the slice (design §4.4, gate R1):
//   resident time levels (1 stationary, 2 nonstationary) + 0.5 state for geometry/tables/scratch + 300 MiB
uint64_t transport_budget_bytes(int32_t ncase, int32_t npoint, int32_t nbins, bool ac1);

}  // namespace swg
