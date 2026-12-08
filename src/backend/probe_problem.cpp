#include "backend/probe_problem.h"

#include <algorithm>
#include <cmath>
#include <unordered_map>

#include "backend/exec_limits.h"
#include "sched/dag.h"
#include "sched/sched.h"

namespace swg {
namespace {

using sched::Conflict;

uint32_t rnd(uint32_t* s) {
  *s ^= *s << 13;
  *s ^= *s >> 17;
  *s ^= *s << 5;
  return *s;
}

// Is `to` reachable from `from` in the DAG without using the direct edge?
bool reachable_otherwise(const sched::Dag& d, int32_t from, int32_t to) {
  std::vector<uint8_t> seen(static_cast<size_t>(d.ntasks), 0);
  std::vector<int32_t> stack;
  for (int32_t e = d.succ_ptr[static_cast<size_t>(from)]; e < d.succ_ptr[static_cast<size_t>(from) + 1]; ++e) {
    const int32_t s = d.succ[static_cast<size_t>(e)];
    if (s != to && s < to) stack.push_back(s);
  }
  while (!stack.empty()) {
    const int32_t t = stack.back();
    stack.pop_back();
    if (seen[static_cast<size_t>(t)]) continue;
    seen[static_cast<size_t>(t)] = 1;
    for (int32_t e = d.succ_ptr[static_cast<size_t>(t)]; e < d.succ_ptr[static_cast<size_t>(t) + 1]; ++e) {
      const int32_t s = d.succ[static_cast<size_t>(e)];
      if (s == to) return true;
      if (s < to) stack.push_back(s);
    }
  }
  return false;
}

// Common part: proofs, positions, DAG in positions, fixed form, expected producers.
// by_rank: tasks in serial order (ProbeTask::rank set); conflicts and schedule on serial indices.
bool finish_sweep(const std::vector<ProbeTask>& by_rank, const std::vector<Conflict>& conflicts, const sched::Schedule& sch,
                  const sched::StencilSucc* stencil, bool drop_war_edge, SweepTables* t, SweepSummary* ss, std::string* err) {
  const int32_t n = static_cast<int32_t>(by_rank.size());
  const size_t un = static_cast<size_t>(n);
  // enabling rule (b): the level schedule is proven against the conflict set
  const sched::CheckResult chk = sched::check_schedule(sch, n, conflicts);
  ss->ntasks = n;
  ss->nlevels = sch.nlevels();
  ss->max_width = sch.max_width();
  ss->conflicts = static_cast<int64_t>(conflicts.size());
  ss->proven = chk.ok;
  ss->violation = chk.first_violation;
  for (const Conflict& c : conflicts) {
    ss->raw_edges += c.kind == sched::kRAW;
    ss->war_edges += c.kind == sched::kWAR;
    ss->waw_edges += c.kind == sched::kWAW;
  }
  // executor DAG: every distinct conflict pair; proven by check_dag (a dropped edge is named)
  sched::Dag d;
  if (!sched::dag_from_conflicts(n, conflicts, &d, err)) return false;
  if (drop_war_edge) {
    // MUTANT: remove one WAR pair that no other path implies, so that a legal order of the mutant DAG
    // can really run the later writer before the reader
    std::vector<std::pair<int32_t, int32_t>> war, other;
    for (const Conflict& c : conflicts) (c.kind == sched::kWAR ? war : other).emplace_back(c.from, c.to);
    std::sort(other.begin(), other.end());
    std::sort(war.begin(), war.end());
    bool dropped = false;
    for (const auto& e : war) {
      if (std::binary_search(other.begin(), other.end(), e) || reachable_otherwise(d, e.first, e.second)) continue;
      std::vector<Conflict> fewer;
      for (const Conflict& c : conflicts)
        if (!(c.from == e.first && c.to == e.second)) fewer.push_back(c);
      if (!sched::dag_from_conflicts(n, fewer, &d, err)) return false;
      dropped = true;
      break;
    }
    if (!dropped) {
      if (err) *err = "probe: no WAR edge that can be dropped with an effect (mutant not applicable)";
      return false;
    }
  }
  const sched::DagCheck dc = sched::check_dag(d, n, conflicts);
  ss->dag_edges = d.edges();
  ss->dag_roots = dc.roots;
  ss->dag_critical_path = dc.critical_path;
  ss->dag_max_indeg = dc.max_indeg;
  ss->dag_max_outdeg = dc.max_outdeg;
  ss->dag_proven = dc.ok;
  ss->dag_violation = dc.first_violation;
  t->dag_proven = dc.ok;
  t->dag_violation = dc.first_violation;

  // device order = level-contiguous positions
  t->level_ptr = sch.level_ptr;
  t->max_width = sch.max_width();
  t->tasks.resize(un);
  std::vector<int32_t> pos(un);
  for (size_t i = 0; i < un; ++i) {
    t->tasks[i] = by_rank[static_cast<size_t>(sch.order[i])];
    pos[static_cast<size_t>(sch.order[i])] = static_cast<int32_t>(i);
    if (t->tasks[i].flags & kTaskDry) ++ss->dry_tasks;
    else if (t->tasks[i].kx <= 1 || t->tasks[i].ky <= 1) ++ss->boundary_tasks;
  }
  t->rank_order = pos;  // tasks are indexed in serial rank, so this is "by rank → position"
  t->succ_ptr.assign(un + 1, 0);
  t->succ.resize(d.succ.size());
  t->indeg.assign(un, 0);
  for (size_t i = 0; i < un; ++i) {
    const size_t task = static_cast<size_t>(sch.order[i]);
    const int64_t next_off = static_cast<int64_t>(t->succ_ptr[i]) + (static_cast<int64_t>(d.succ_ptr[task + 1]) - d.succ_ptr[task]);
    if (next_off > kI32Max) {
      if (err) *err = "probe: successor offset exceeds 32-bit CSR limit";
      return false;
    }
    t->succ_ptr[i + 1] = static_cast<int32_t>(next_off);
    t->indeg[i] = d.indeg[task];
  }
  for (size_t i = 0; i < un; ++i) {
    const size_t task = static_cast<size_t>(sch.order[i]);
    int32_t o = t->succ_ptr[i];
    for (int32_t e = d.succ_ptr[task]; e < d.succ_ptr[task + 1]; ++e) t->succ[static_cast<size_t>(o++)] = pos[static_cast<size_t>(d.succ[static_cast<size_t>(e)])];
    std::sort(t->succ.begin() + t->succ_ptr[i], t->succ.begin() + t->succ_ptr[i + 1]);
  }
  t->roots.clear();
  for (size_t i = 0; i < un; ++i)
    if (t->indeg[i] == 0) t->roots.push_back(static_cast<int32_t>(i));
  // fixed stencil form only where it IS the conflict DAG
  t->succ2.clear();
  if (stencil && dc.ok && sched::same_dag(sched::dag_from_stencil(*stencil), d)) {
    t->succ2.assign(2 * un, -1);
    for (size_t i = 0; i < un; ++i) {
      const size_t task = static_cast<size_t>(sch.order[i]);
      if (stencil->sx[task] >= 0) t->succ2[2 * i] = pos[static_cast<size_t>(stencil->sx[task])];
      if (stencil->sy[task] >= 0) t->succ2[2 * i + 1] = pos[static_cast<size_t>(stencil->sy[task])];
    }
    ss->dag_fixed_form = true;
  }
  // serial audit of the probe's reads: last writer of each input in serial order
  t->producer_x.assign(un, kProducerNoRead);
  t->producer_y.assign(un, kProducerNoRead);
  std::unordered_map<int32_t, int32_t> last_writer;
  auto producer = [&](int32_t k) {
    const auto it = last_writer.find(k);
    return it == last_writer.end() ? kProducerEntry : it->second;
  };
  for (size_t r = 0; r < un; ++r) {
    const ProbeTask& task = by_rank[r];
    const size_t i = static_cast<size_t>(pos[r]);
    if (task.flags & kTaskDry) {
      last_writer[task.k] = task.rank;
    } else if (task.kx > 1 && task.ky > 1) {
      t->producer_x[i] = producer(task.kx);
      t->producer_y[i] = producer(task.ky);
      last_writer[task.k] = task.rank;
    }
  }
  return true;
}

// conflict set of what the probe reads and writes, tasks in serial order (a superset: dry and
// boundary tasks return before reading)
std::vector<Conflict> probe_conflicts(const std::vector<ProbeTask>& by_rank) {
  std::vector<sched::Access> trace;
  trace.reserve(by_rank.size() * 3);
  for (size_t t = 0; t < by_rank.size(); ++t) {
    const ProbeTask& task = by_rank[t];
    const int32_t ti = static_cast<int32_t>(t);
    if (task.kx > 1 && task.kx != task.k) trace.push_back({ti, sched::kRead, 0, task.kx});
    if (task.ky > 1 && task.ky != task.k) trace.push_back({ti, sched::kRead, 0, task.ky});
    trace.push_back({ti, sched::kWrite, 0, task.k});
  }
  return sched::derive_conflicts(trace);
}

}  // namespace

bool build_structured_problem(const CaseData& cd, bool mutant, ProbeProblem* p, SweepSummary sum[4], std::string* err) {
  Checked chk;
  const int64_t nbins64 = chk.mul(cd.mdc, cd.msc);
  const int64_t stride64 = chk.add(chk.add(chk.mul(2, nbins64), 1), chk.mul(2, kSlotGuard));
  if (cd.grid.mcgrd < 1 || cd.mdc < 1 || cd.msc < 1 || !chk.ok || nbins64 > kI32Max || stride64 > kI32Max) {
    if (err) *err = "probe: structured problem dimensions exceed 32-bit limits";
    return false;
  }
  p->npoint = cd.grid.mcgrd;
  p->mdc = cd.mdc;
  p->msc = cd.msc;
  p->nbins = static_cast<int32_t>(nbins64);
  p->mutant = mutant;
  for (int s = 0; s < 4; ++s) {
    const sched::SweepBounds& b = cd.sweep[s];
    const sched::Visitation v = sched::serial_visitation(cd.grid, b);
    const sched::Schedule sch = sched::levels_structured(b, v);
    sched::StencilModel model;
    model.upwind_depth = 1;  // the probe reads stencil slots 2 and 3
    model.same_level_diagonal = mutant;
    const std::vector<Conflict> conf = sched::derive_conflicts(sched::structural_accesses(cd.grid, b, v, model));
    std::vector<ProbeTask> by_rank(v.tasks.size());
    for (size_t i = 0; i < v.tasks.size(); ++i) {
      const sched::Task& task = v.tasks[i];
      ProbeTask pt;
      pt.k = task.k;
      pt.kx = sched::stencil_point(cd.grid, task.ix + b.ksx, task.iy);
      pt.ky = sched::stencil_point(cd.grid, task.ix, task.iy + b.ksy);
      pt.kd = sched::stencil_point(cd.grid, task.ix + b.ksx, task.iy - b.ksy);
      pt.flags = cd.dry[static_cast<size_t>(task.k - 1)] ? kTaskDry : 0;
      pt.rank = task.rank;
      by_rank[i] = pt;
    }
    const sched::StencilSucc st = sched::stencil_successors(cd.grid, b, v);
    sum[s] = SweepSummary();
    sum[s].visits = v.visits;
    sum[s].slot1_visits = v.slot1_visits;
    if (!finish_sweep(by_rank, conf, sch, &st, false, &p->sweep[s], &sum[s], err)) return false;
  }
  return true;
}

bool build_general_problem(const GeneralSpec& g, ProbeProblem* p, SweepSummary sum[4], std::string* err) {
  auto fail = [&](const std::string& why) {
    if (err) *err = why;
    return false;
  };
  if (g.mdc < 4 || g.msc < 1) return fail("probe: general problem needs MDC >= 4 and MSC >= 1");
  Checked chk;
  const int64_t nbins64 = chk.mul(g.mdc, g.msc);
  const int64_t stride64 = chk.add(chk.add(chk.mul(2, nbins64), 1), chk.mul(2, kSlotGuard));
  if (!chk.ok || nbins64 > kI32Max || stride64 > kI32Max)
    return fail("probe: MDC x MSC (" + std::to_string(g.mdc) + " x " + std::to_string(g.msc) + ") exceeds 32-bit bin/slot limit");
  p->mdc = g.mdc;
  p->msc = g.msc;
  p->nbins = static_cast<int32_t>(nbins64);
  p->mutant = false;
  p->dag_mutant = g.drop_war_edge;
  if (g.kind == "random") {
    if (g.ntasks < 1 || g.npoint < 3 || g.window < 1) return fail("probe: random problem needs ntasks >= 1, npoint >= 3, window >= 1");
    p->npoint = g.npoint;
    for (int s = 0; s < 4; ++s) {
      uint32_t rs = (g.seed + 1u) * 0x9E3779B1u + static_cast<uint32_t>(s) * 0x85EBCA6Bu;
      rs = rs ? rs : 1u;
      std::vector<ProbeTask> by_rank(static_cast<size_t>(g.ntasks));
      const uint64_t win_span = static_cast<uint64_t>(2) * static_cast<uint64_t>(g.window) + static_cast<uint64_t>(1);
      for (int32_t t = 0; t < g.ntasks; ++t) {
        // locality: the tasks walk through the points; reads and writes fall into a window around the
        // walk, so points are rewritten (WAW), read after an earlier write (RAW) and before a later one (WAR)
        const int32_t centre = static_cast<int32_t>((static_cast<int64_t>(t) * (g.npoint - 2)) / g.ntasks);
        auto near = [&]() {
          int64_t q = static_cast<int64_t>(centre) + static_cast<int64_t>(static_cast<uint64_t>(rnd(&rs)) % win_span) - static_cast<int64_t>(g.window);
          q = q < 0 ? -q : q;
          return static_cast<int32_t>(2 + q % static_cast<int64_t>(g.npoint - 1));  // compressed point 2..npoint
        };
        ProbeTask pt;
        pt.k = near();
        pt.kx = rnd(&rs) % 64u == 0u ? 1 : near();
        pt.ky = rnd(&rs) % 64u == 0u ? 1 : near();
        if (pt.kx == pt.k) pt.kx = 1;  // a task does not read its own point through an upwind slot
        if (pt.ky == pt.k) pt.ky = 1;
        pt.kd = 1;
        pt.flags = static_cast<int32_t>(rnd(&rs) % 1000u) < g.dry_permille ? kTaskDry : 0;
        pt.rank = t;
        by_rank[static_cast<size_t>(t)] = pt;
      }
      const std::vector<Conflict> conf = probe_conflicts(by_rank);
      const sched::Schedule sch = sched::levels_from_conflicts(g.ntasks, conf);
      sum[s] = SweepSummary();
      sum[s].visits = g.ntasks;
      if (!finish_sweep(by_rank, conf, sch, nullptr, g.drop_war_edge && s == 0, &p->sweep[s], &sum[s], err)) return false;
    }
    return true;
  }
  if (g.kind == "mesh") {
    if (g.nx < 2 || g.ny < 2) return fail("probe: mesh problem needs nx, ny >= 2");
    const int64_t nv64 = chk.mul(g.nx, g.ny);
    const int64_t np64 = chk.add(nv64, 1);
    if (!chk.ok || np64 > kI32Max)
      return fail("probe: mesh dimensions (" + std::to_string(g.nx) + " x " + std::to_string(g.ny) + ") exceed 32-bit vertex/point limit");
    const int32_t nv = static_cast<int32_t>(nv64);
    p->npoint = static_cast<int32_t>(np64);
    // jittered lattice, each quad split by a random diagonal
    uint32_t rs = (g.seed + 7u) * 0x9E3779B1u;
    rs = rs ? rs : 1u;
    std::vector<double> x(static_cast<size_t>(nv)), y(static_cast<size_t>(nv));
    for (int32_t j = 0; j < g.ny; ++j)
      for (int32_t i = 0; i < g.nx; ++i) {
        x[static_cast<size_t>(j * g.nx + i)] = i + 0.6 * (static_cast<double>(rnd(&rs) % 1000u) / 1000.0 - 0.5);
        y[static_cast<size_t>(j * g.nx + i)] = j + 0.6 * (static_cast<double>(rnd(&rs) % 1000u) / 1000.0 - 0.5);
      }
    std::vector<std::vector<int32_t>> ring(static_cast<size_t>(nv));
    auto link = [&](int32_t a, int32_t b) {
      ring[static_cast<size_t>(a)].push_back(b);
      ring[static_cast<size_t>(b)].push_back(a);
    };
    for (int32_t j = 0; j < g.ny; ++j)
      for (int32_t i = 0; i < g.nx; ++i) {
        const int32_t v = j * g.nx + i;
        if (i + 1 < g.nx) link(v, v + 1);
        if (j + 1 < g.ny) link(v, v + g.nx);
        if (i + 1 < g.nx && j + 1 < g.ny) {
          if (rnd(&rs) & 1u) link(v, v + g.nx + 1);
          else link(v + 1, v + g.nx);
        }
      }
    std::vector<uint8_t> dry(static_cast<size_t>(nv));
    for (int32_t v = 0; v < nv; ++v) dry[static_cast<size_t>(v)] = static_cast<int32_t>(rnd(&rs) % 1000u) < g.dry_permille;
    for (int s = 0; s < 4; ++s) {
      const double theta = (20.0 + 90.0 * s) * 3.14159265358979323846 / 180.0;
      const double cx = std::cos(theta), cy = std::sin(theta);
      std::vector<double> proj(static_cast<size_t>(nv));
      for (int32_t v = 0; v < nv; ++v) proj[static_cast<size_t>(v)] = x[static_cast<size_t>(v)] * cx + y[static_cast<size_t>(v)] * cy;
      // serial order: projection on the sweep direction, ties by vertex number
      std::vector<int32_t> order(static_cast<size_t>(nv));
      for (int32_t v = 0; v < nv; ++v) order[static_cast<size_t>(v)] = v;
      std::stable_sort(order.begin(), order.end(), [&](int32_t a, int32_t b) { return proj[static_cast<size_t>(a)] < proj[static_cast<size_t>(b)]; });
      std::vector<int32_t> rank_of(static_cast<size_t>(nv));
      for (int32_t r = 0; r < nv; ++r) rank_of[static_cast<size_t>(order[static_cast<size_t>(r)])] = r;
      std::vector<ProbeTask> by_rank(static_cast<size_t>(nv));
      std::vector<Conflict> ring_conf;
      for (int32_t r = 0; r < nv; ++r) {
        const int32_t v = order[static_cast<size_t>(r)];
        // neighbours by rank: the two most upwind ones are the inputs; where there is no second upwind
        // neighbour (and for every fourth vertex) the second input is the most DOWNWIND neighbour, whose
        // old version is read (one-ring reads in both directions → WAR edges)
        std::vector<int32_t> nb(ring[static_cast<size_t>(v)]);
        std::sort(nb.begin(), nb.end(), [&](int32_t a, int32_t b) { return rank_of[static_cast<size_t>(a)] < rank_of[static_cast<size_t>(b)]; });
        ProbeTask pt;
        pt.k = 2 + v;
        pt.kx = 1;
        pt.ky = 1;
        if (!nb.empty() && rank_of[static_cast<size_t>(nb[0])] < r) {
          pt.kx = 2 + nb[0];
          const bool second_upwind = nb.size() > 1 && rank_of[static_cast<size_t>(nb[1])] < r;
          pt.ky = (second_upwind && v % 4 != 0) ? 2 + nb[1] : 2 + nb.back();
          if (pt.ky == pt.kx) pt.ky = 1;
        }
        pt.kd = 1;
        pt.flags = dry[static_cast<size_t>(v)] ? kTaskDry : 0;
        pt.rank = r;
        by_rank[static_cast<size_t>(r)] = pt;
        // full one-ring conflict graph oriented by rank (design §4.1): a superset of the probe's reads
        for (int32_t u : nb)
          if (rank_of[static_cast<size_t>(u)] > r) ring_conf.push_back({r, rank_of[static_cast<size_t>(u)], sched::kRAW, 0, 2 + v});
      }
      std::vector<Conflict> conf = probe_conflicts(by_rank);
      conf.insert(conf.end(), ring_conf.begin(), ring_conf.end());
      const sched::Schedule sch = sched::levels_from_conflicts(nv, conf);
      sum[s] = SweepSummary();
      sum[s].visits = nv;
      if (!finish_sweep(by_rank, conf, sch, nullptr, g.drop_war_edge && s == 0, &p->sweep[s], &sum[s], err)) return false;
    }
    return true;
  }
  if (g.kind == "chain" || g.kind == "fan") {
    // chain: every front holds exactly one task (and the ready queue is empty while it runs); sweep 2
    //        has no task at all, sweep 4 a single one.
    // fan:   a hub point rewritten every (window + 1) tasks; between two hub tasks `window` tasks read
    //        the hub: fan-out `window` from a hub task, fan-in `window` (WAR) into the next one.
    if (g.ntasks < 1 || g.window < 1) return fail("probe: chain/fan problem needs ntasks >= 1 and window >= 1");
    const bool fan = g.kind == "fan";
    const int32_t m = g.window;
    const int64_t np64 = chk.add(fan ? m : g.ntasks, 3);
    if (!chk.ok || np64 > kI32Max) return fail("probe: chain/fan dimensions exceed 32-bit point limit");
    p->npoint = static_cast<int32_t>(np64);
    for (int s = 0; s < 4; ++s) {
      const int32_t n = fan ? g.ntasks : (s == 1 ? 0 : s == 3 ? 1 : g.ntasks);
      std::vector<ProbeTask> by_rank(static_cast<size_t>(n));
      for (int32_t t = 0; t < n; ++t) {
        ProbeTask pt;
        if (fan) {
          const int32_t j = t % (m + 1);  // 0 = hub task, 1..m = readers of the hub
          pt.k = j == 0 ? 2 : 2 + j;
          pt.kx = j == 0 ? (t == 0 ? 1 : 3 + (t / (m + 1) + s) % m) : 2;
          pt.ky = j == 0 ? (t == 0 ? 1 : 3 + (t / (m + 1) + s + 1) % m) : 2;
          if (m == 1 && j == 0 && t > 0) pt.kx = pt.ky = 3;
        } else {
          pt.k = 2 + t + 1;
          pt.kx = t >= 1 ? 2 + t : 1;      // the point of the task before
          pt.ky = t >= 2 ? 2 + t - 1 : (t == 1 ? 2 + t : 1);
        }
        pt.kd = 1;
        pt.flags = 0;
        pt.rank = t;
        by_rank[static_cast<size_t>(t)] = pt;
      }
      const std::vector<Conflict> conf = probe_conflicts(by_rank);
      const sched::Schedule sch = sched::levels_from_conflicts(n, conf);
      sum[s] = SweepSummary();
      sum[s].visits = n;
      if (!finish_sweep(by_rank, conf, sch, nullptr, g.drop_war_edge && s == 0, &p->sweep[s], &sum[s], err)) return false;
    }
    return true;
  }
  return fail("probe: unknown general problem kind '" + g.kind + "' (random | mesh | chain | fan)");
}

std::vector<float> probe_state0(const ProbeProblem& p, const float* base, const std::vector<int32_t>& case_ids) {
  const size_t per_case = static_cast<size_t>(p.npoint) * static_cast<size_t>(p.nbins);
  std::vector<float> state0(per_case * static_cast<size_t>(p.ncase));
  for (int32_t b = 0; b < p.ncase; ++b) {
    const uint32_t id = static_cast<uint32_t>(case_ids[static_cast<size_t>(b)]);
    for (size_t i = 0; i < per_case; ++i) {
      const uint32_t point = static_cast<uint32_t>(i / static_cast<size_t>(p.nbins));
      float v = base ? base[i] : 0.0f;
      if (point != 0) v = v + static_cast<float>(probe_hash(id, point, static_cast<uint32_t>(i % static_cast<size_t>(p.nbins))) >> 20) / 4096.0f;
      state0[static_cast<size_t>(b) * per_case + i] = v;
    }
  }
  return state0;
}

}  // namespace swg
