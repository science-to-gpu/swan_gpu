// Runs the probe kernel on the real schedule of a capsule's structured grid (m0-core deliverable 5/6):
// capsule → case data → per-sweep visitation → signed-diagonal schedule → conflict proof → backend.
// Lane m1a-exec: the same runner drives every executor / mapping / layout variant, the cost model,
// batches with mixed case ids and retirement, the general-graph problems and the read-producer trace.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

#include "backend/backend.h"
#include "backend/probe_problem.h"
#include "capsule/capsule.h"

namespace swg {

struct ProbeOptions {
  std::string backend = "cpu-serial";  // cpu-serial | cpu-shuffled | cpu-topo | cuda
  int32_t ncase = 1;                   // batch size B
  int32_t case_offset = 0;             // seed id of the first case (case b of a batch == offset b, B=1)
  int32_t iterations = 1;              // each iteration = 4 sweeps
  uint32_t shuffle_seed = 1;
  bool mutant = false;                 // probe also reads a same-level neighbour (must be rejected)
  bool profile_levels = false;         // sync + time every level (first iteration only)
  double (*clock)() = nullptr;         // seconds since the process origin (for the S1 timeline)
  void (*solve_begin)() = nullptr;     // called when backend create() has returned / after the last sweep
  void (*solve_end)() = nullptr;
  // --- lane m1a-exec ---
  ExecConfig exec;                     // cuda: executor, mapping, layout, workers …; cpu: layout
  ProbeCost cost;                      // all zero = the M0 probe
  std::vector<int32_t> case_ids;       // seed id of every case slot (default: case_offset + b); mixed / reordered batches
  std::vector<int32_t> retire_after;   // per case slot: iterations it takes part in (default: all) — retirement
  bool trace = false;                  // check the read-producer trace against the serial audit after every sweep
  bool trace_dump = false;             // with trace: keep the producers seen in iteration 1 by the first active case (ProbeResult::trace_dump)
};

struct SweepRun {
  int32_t iteration = 0, sweep = 0, launches = 0;
  double wall_seconds = 0.0;
};
struct LevelSample {
  int32_t sweep = 0, level = 0, width = 0;
  double seconds = 0.0;
};

struct ProbeResult {
  int32_t mxc = 0, myc = 0, mcgrd = 0, mdc = 0, msc = 0, ncase = 0;
  bool slot1_zero = false;
  SweepSummary sweep[4];
  std::vector<float> state;            // [case][point][bin] after the last sweep
  uint32_t state_crc = 0;
  std::vector<uint32_t> case_crc;      // per case
  unsigned long long counters[kNumCounters] = {0, 0, 0, 0, 0, 0};
  BackendReport backend;
  std::string backend_name;
  std::vector<SweepRun> runs;
  std::vector<LevelSample> levels;
  uint64_t budget_bytes = 0;
  // timeline (seconds on ProbeOptions::clock; 0 when no clock was given)
  double t_case_loaded = 0, t_schedule_proven = 0, t_probe_state_built = 0, t_backend_created = 0, t_first_sweep_start = 0,
         t_first_sweep_done = 0, t_solve_done = 0;
  // --- lane m1a-exec ---
  int64_t trace_reads = 0, trace_mismatches = 0;   // reads compared with the serial audit / disagreeing
  std::string trace_first_mismatch;
  // trace_dump: 11 ints per task of iteration 1, first active case, sweeps in order: sweep (1..4), serial
  // index, rank, k, kx, ky, flags, producer rank seen for x and y at task start, for x and y at task end
  std::vector<int32_t> trace_dump;
  int32_t sweeps_run = 0;
};

bool run_probe(const Capsule& capsule, const ProbeOptions& opt, ProbeResult* out, std::string* err);
// General-graph path: synthetic irregular DAG or mesh-like problem (src/backend/probe_problem.h).
bool run_probe_general(const GeneralSpec& spec, const ProbeOptions& opt, ProbeResult* out, std::string* err);
// The common runner. `base` = initial spectra of one case (canonical bins) or null. The device runs
// only proven schedules and DAGs; `allow_unproven_on_cpu` admits a declared mutant on the cpu backends.
bool run_problem(ProbeProblem& p, const SweepSummary sum[4], const float* base, const ProbeOptions& opt, bool allow_unproven_on_cpu,
                 ProbeResult* out, std::string* err);

}  // namespace swg
