#include "backend/probe_run.h"

#include <algorithm>
#include <cstring>

#include "backend/exec_limits.h"
#include "capsule/crc32.h"
#include "core/case_data.h"
#include "sched/sched.h"

namespace swg {

bool run_problem(ProbeProblem& p, const SweepSummary sum[4], const float* base, const ProbeOptions& opt, bool allow_unproven_on_cpu,
                 ProbeResult* out, std::string* err) {
  auto tick = [&]() { return opt.clock ? opt.clock() : 0.0; };
  auto fail = [&](const std::string& why) {
    if (err) *err = why;
    return false;
  };
  ProbeResult& r = *out;
  if (opt.ncase < 1 || opt.iterations < 1 || opt.case_offset < 0) return fail("probe: batch and iterations must be >= 1");
  if (!opt.case_ids.empty() && static_cast<int64_t>(opt.case_ids.size()) != opt.ncase) return fail("probe: case_ids must name every case slot");
  if (!opt.retire_after.empty() && static_cast<int64_t>(opt.retire_after.size()) != opt.ncase) return fail("probe: retire_after must name every case slot");
  p.ncase = opt.ncase;
  p.cost = opt.cost;
  if (p.cost.smem_planes < 0 || p.cost.smem_planes > 2 || p.cost.rounds < 0 || p.cost.heavy_rounds < 0 || p.cost.heavy_permille < 0 ||
      p.cost.calm_permille < 0 || static_cast<int64_t>(p.cost.heavy_permille) + p.cost.calm_permille > 1000 || p.cost.sector_bins < 0 || p.cost.cluster < 0)
    return fail("probe: invalid cost model");
  if (p.cost.cluster == 0) p.cost.cluster = 1;
  // Bound implicit case seeds and iteration count in checked 64-bit arithmetic before allocating anything.
  Checked chk;
  if (opt.case_ids.empty()) {
    const int64_t last_seed = chk.add(opt.case_offset, static_cast<int64_t>(opt.ncase) - 1);
    if (!chk.ok || last_seed > kI32Max)
      return fail("probe: implicit case seeds starting at " + std::to_string(opt.case_offset) + " for " + std::to_string(opt.ncase) +
                  " cases exceed 32-bit int limit");
  }
  const int64_t total_sweeps = chk.mul(opt.iterations, 4);
  if (!chk.ok || total_sweeps > kI32Max) return fail("probe: iterations x 4 exceeds 32-bit limit");
  r.ncase = opt.ncase;
  r.mdc = p.mdc;
  r.msc = p.msc;
  bool all_proven = true, dags_proven = true;
  for (int s = 0; s < 4; ++s) {
    r.sweep[s] = sum[s];
    all_proven = all_proven && sum[s].proven;
    dags_proven = dags_proven && sum[s].dag_proven;
  }
  r.t_schedule_proven = tick();

  ExecConfig cfg = opt.exec;
  std::string backend;
  if (opt.backend == "cpu-serial" || opt.backend == "cpu-shuffled" || opt.backend == "cpu-topo") {
    backend = "cpu";
    cfg.executor = opt.backend.substr(4);
    cfg.seed = opt.shuffle_seed;
  } else if (opt.backend == "cuda") {
    backend = "cuda";
  } else {
    return fail("probe: unknown backend '" + opt.backend + "'");
  }
  cfg.trace = cfg.trace || opt.trace;
  const bool needs_dag = (backend == "cpu" && cfg.executor == "topo") || (backend == "cuda" && cfg.executor == "queue");
  // Never run an unproven schedule or DAG on the device. The cpu backends may run one only as a
  // declared mutant experiment (the point of which is to show the damage).
  const bool allowed = allow_unproven_on_cpu && backend == "cpu";
  if (!allowed) {
    for (int s = 0; s < 4; ++s) {
      if (!r.sweep[s].proven) return fail("probe: schedule of sweep " + std::to_string(s + 1) + " is not proven: " + r.sweep[s].violation);
      if (needs_dag && !r.sweep[s].dag_proven)
        return fail("probe: conflict DAG of sweep " + std::to_string(s + 1) + " is not proven: " + r.sweep[s].dag_violation);
    }
  }
  (void)all_proven;
  (void)dags_proven;

  // Checked admission (capacity x tasks, state size, slot stride, table/DAG shape) BEFORE materializing
  // batch state or host result buffers (critic r2 HIGH).
  p.case_seed.clear();
  ExecShape sh;
  if (!exec_shape(p, needs_dag, allowed, kSlotGuard, &sh, err)) return false;
  const int64_t budget = chk.add(chk.mul(sh.state_bytes, 3) / 2, int64_t(300) << 20);
  const int64_t trace_elems = cfg.trace ? chk.mul(sh.inst, 4) : 0;
  if (!chk.ok || sh.state_reals > kMaxRegionBytes / 8 || trace_elems > kMaxRegionBytes / static_cast<int64_t>(sizeof(int32_t)))
    return fail("probe: state of cases x points x bins does not fit");
  const uint64_t state_reals = static_cast<uint64_t>(sh.state_reals);
  // admission budget in the shape of gate R1 (baseline option set): 1.5 x state + 300 MiB
  p.budget_bytes = static_cast<uint64_t>(budget);
  r.budget_bytes = p.budget_bytes;

  std::string berr;
  std::unique_ptr<Backend> be = make_backend(backend, cfg, &berr);
  if (!be) return fail("probe: " + (berr.empty() ? "backend '" + opt.backend + "' is not part of this build" : berr));
  r.backend_name = be->name();

  p.case_seed.resize(static_cast<size_t>(p.ncase));
  for (int32_t b = 0; b < p.ncase; ++b)
    p.case_seed[static_cast<size_t>(b)] = opt.case_ids.empty() ? static_cast<int32_t>(static_cast<int64_t>(opt.case_offset) + b) : opt.case_ids[static_cast<size_t>(b)];

  // initial state: the base spectra plus a deterministic per-(case, point, bin) seed in [0,1);
  // the permanent-dry slot (point index 0) stays exactly as given
  const std::vector<float> state0 = probe_state0(p, base, p.case_seed);
  const size_t per_case = static_cast<size_t>(p.npoint) * static_cast<size_t>(p.nbins);
  // everything the loop and the download write into is sized here, before the backend exists: from the
  // moment create() returns until the last sweep is done the host allocates nothing (witnessed by the
  // caller's allocation counter between solve_begin and solve_end)
  r.runs.resize(static_cast<size_t>(total_sweeps));
  size_t nlev = 0, maxtasks = 0;
  for (const auto& t : p.sweep) {
    nlev += static_cast<size_t>(t.nlevels());
    maxtasks = std::max(maxtasks, t.tasks.size());
  }
  if (opt.profile_levels) r.levels.resize(nlev);
  r.state.resize(state_reals);
  r.case_crc.resize(static_cast<size_t>(p.ncase));
  std::vector<int32_t> trace_buf(static_cast<size_t>(trace_elems));
  std::vector<int32_t> active(static_cast<size_t>(p.ncase)), active_prev;
  active_prev.reserve(static_cast<size_t>(p.ncase));
  if (cfg.trace) r.trace_first_mismatch.reserve(256);
  if (cfg.trace && opt.trace_dump) {
    size_t all = 0;
    for (const auto& t : p.sweep) all += t.tasks.size();
    r.trace_dump.reserve(all * 11);
  }
  r.t_probe_state_built = tick();  // probe-only host work (synthetic B-case state, result buffers), not part of a real start

  if (!be->create(p, state0.data(), err)) return false;
  if (opt.solve_begin) opt.solve_begin();  // allocation witness window opens when create() has returned
  r.t_backend_created = tick();

  bool ok = true;
  size_t irun = 0, ilev = 0;
  for (int32_t b = 0; b < p.ncase; ++b) active_prev.push_back(b);
  for (int32_t it = 0; it < opt.iterations && ok; ++it) {
    // retirement at the iteration boundary: converged cases leave the batch, ids stay stable
    int32_t nact = 0;
    for (int32_t b = 0; b < p.ncase; ++b)
      if (opt.retire_after.empty() || opt.retire_after[static_cast<size_t>(b)] > it) active[static_cast<size_t>(nact++)] = b;
    if (nact == 0) break;
    if (static_cast<size_t>(nact) != active_prev.size() || !std::equal(active.begin(), active.begin() + nact, active_prev.begin())) {
      ok = be->set_active(active.data(), nact, err);
      active_prev.assign(active.begin(), active.begin() + nact);
      if (!ok) break;
    }
    for (int s = 0; s < 4 && ok; ++s) {
      SweepStats st;
      const bool profile = opt.profile_levels && it == 0;
      if (it == 0 && s == 0) r.t_first_sweep_start = tick();
      ok = be->run_sweep(s, profile, &st, err);
      if (it == 0 && s == 0) r.t_first_sweep_done = tick();
      if (!ok) break;
      r.runs[irun++] = {it + 1, s + 1, st.launches, st.wall_seconds};
      ++r.sweeps_run;
      if (profile && st.level_seconds)
        for (int32_t l = 0; l < st.nlevels; ++l) {
          const int32_t w = p.sweep[s].level_ptr[static_cast<size_t>(l) + 1] - p.sweep[s].level_ptr[static_cast<size_t>(l)];
          r.levels[ilev++] = {s + 1, l, w, st.level_seconds[l]};
        }
      if (cfg.trace) {
        // executor differential on read versions: every task must have seen, for each input, exactly
        // the producer the serial order gives it — at its start and still at its end
        ok = be->download_trace(s, trace_buf.data(), err);
        if (!ok) break;
        const SweepTables& t = p.sweep[s];
        const size_t nt = t.tasks.size();
        if (opt.trace_dump && it == 0) {
          const size_t c0 = static_cast<size_t>(active[0]);
          for (size_t ri = 0; ri < nt; ++ri) {  // serial order
            const size_t i = static_cast<size_t>(t.rank_order[ri]);
            const ProbeTask& task = t.tasks[i];
            const int32_t* tr = trace_buf.data() + (c0 * nt + i) * 4;
            const int32_t rec[11] = {s + 1, static_cast<int32_t>(ri), task.rank, task.k, task.kx, task.ky, task.flags, tr[0], tr[1], tr[2], tr[3]};
            r.trace_dump.insert(r.trace_dump.end(), rec, rec + 11);
          }
        }
        for (int32_t a = 0; a < nact; ++a) {
          const size_t c = static_cast<size_t>(active[static_cast<size_t>(a)]);
          for (size_t i = 0; i < nt; ++i) {
            const int32_t* tr = trace_buf.data() + (c * nt + i) * 4;
            const int32_t want[4] = {t.producer_x[i], t.producer_y[i], t.producer_x[i], t.producer_y[i]};
            for (int j = 0; j < 4; ++j) {
              ++r.trace_reads;
              if (tr[j] == want[j]) continue;
              if (r.trace_mismatches++ == 0)
                r.trace_first_mismatch = "iteration " + std::to_string(it + 1) + " sweep " + std::to_string(s + 1) + " case " + std::to_string(c) +
                                         " task rank " + std::to_string(t.tasks[i].rank) + (j % 2 ? " input y" : " input x") +
                                         (j < 2 ? " at start" : " at end") + ": producer " + std::to_string(tr[j]) + ", serial audit " +
                                         std::to_string(want[j]);
            }
          }
        }
      }
    }
  }
  if (opt.solve_end) opt.solve_end();
  r.t_solve_done = tick();
  r.runs.resize(irun);
  r.levels.resize(ilev);
  ok = ok && be->download(r.state.data(), err) && be->counters(r.counters, err);
  r.backend = be->report();
  be->destroy();
  if (!ok) return false;
  r.state_crc = crc32_update(0, r.state.data(), r.state.size() * sizeof(float));
  for (int32_t b = 0; b < p.ncase; ++b)
    r.case_crc[static_cast<size_t>(b)] = crc32_update(0, r.state.data() + static_cast<size_t>(b) * per_case, per_case * sizeof(float));
  return true;
}

bool run_probe(const Capsule& capsule, const ProbeOptions& opt, ProbeResult* out, std::string* err) {
  auto tick = [&]() { return opt.clock ? opt.clock() : 0.0; };
  if (opt.ncase < 1 || opt.iterations < 1 || opt.case_offset < 0) {
    if (err) *err = "probe: batch and iterations must be >= 1";
    return false;
  }
  CaseData cd;
  if (!load_case(capsule, &cd, err)) return false;
  if (!cd.slot1_zero) {
    // the schedule drops the rewrites of the permanent-dry slot; that is only legal if it is +0
    if (err) *err = "probe: permanent-dry slot 1 is not all +0 at dispatch; schedule precondition fails";
    return false;
  }
  ProbeResult& r = *out;
  r = ProbeResult();
  r.mxc = cd.grid.mxc;
  r.myc = cd.grid.myc;
  r.mcgrd = cd.grid.mcgrd;
  r.slot1_zero = cd.slot1_zero;
  r.t_case_loaded = tick();
  ProbeProblem p;
  SweepSummary sum[4];
  if (!build_structured_problem(cd, opt.mutant, &p, sum, err)) return false;
  return run_problem(p, sum, cd.ac2, opt, opt.mutant, out, err);
}

bool run_probe_general(const GeneralSpec& spec, const ProbeOptions& opt, ProbeResult* out, std::string* err) {
  auto tick = [&]() { return opt.clock ? opt.clock() : 0.0; };
  ProbeResult& r = *out;
  r = ProbeResult();
  ProbeProblem p;
  SweepSummary sum[4];
  if (!build_general_problem(spec, &p, sum, err)) return false;
  r.mcgrd = p.npoint;
  r.slot1_zero = true;  // point 1 of a synthetic problem is created as +0 and never written
  r.t_case_loaded = tick();
  return run_problem(p, sum, nullptr, opt, spec.drop_war_edge, out, err);
}

}  // namespace swg
