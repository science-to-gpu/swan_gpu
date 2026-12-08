// The ready-queue protocol (src/sched/ready_queue.h, the same rq_step the CUDA kernel runs) driven by
// real host threads on real conflict DAGs. Task data (point values and writer stamps) is PLAIN memory:
// the only thing that orders a task's reads and writes against other tasks is the protocol.
//   * plain build:  results and read-producer traces must equal the serial run for G = 1..16 workers,
//                   with injected delays; the early-publish mutant must be caught.
//   * -fsanitize=thread build (SWG_TSAN): ThreadSanitizer tracks happens-before through the atomics
//                   with the memory orders the protocol asks for; any data race on the plain task data
//                   is a missing release/acquire edge and fails the run.
//   * SWG_RQ_WEAK_ORDERS (negative control, TSan only): every order is relaxed — TSan must report a race.
// Usage: test_queue_threads [--quick]
#include <chrono>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#include "../core/check.h"
#include "sched/dag.h"
#include "sched/ready_queue.h"
#include "sched/sched.h"

namespace {

using swg::sched::Access;
using swg::sched::Conflict;
using swg::sched::Dag;

struct HostAtomics {
#if defined(SWG_RQ_WEAK_ORDERS)
  static constexpr int kAcqRel = __ATOMIC_RELAXED, kAcq = __ATOMIC_RELAXED, kRel = __ATOMIC_RELAXED;
#else
  static constexpr int kAcqRel = __ATOMIC_ACQ_REL, kAcq = __ATOMIC_ACQUIRE, kRel = __ATOMIC_RELEASE;
#endif
  static int32_t fetch_add_relaxed(int32_t* p, int32_t v) { return __atomic_fetch_add(p, v, __ATOMIC_RELAXED); }
  static int32_t fetch_sub_acq_rel(int32_t* p, int32_t v) { return __atomic_fetch_sub(p, v, kAcqRel); }
  static int32_t load_acquire(const int32_t* p) { return __atomic_load_n(p, kAcq); }
  static int32_t load_relaxed(const int32_t* p) { return __atomic_load_n(p, __ATOMIC_RELAXED); }
  static void store_release(int32_t* p, int32_t v) { __atomic_store_n(p, v, kRel); }
  static void store_relaxed(int32_t* p, int32_t v) { __atomic_store_n(p, v, __ATOMIC_RELAXED); }
};

uint32_t mix(uint32_t a, uint32_t b) {
  uint32_t h = (a ^ 0x9E3779B9u) * 0x85EBCA6Bu + b;
  h ^= h >> 15;
  h *= 0xC2B2AE35u;
  h ^= h >> 13;
  return h;
}
uint32_t rnd(uint32_t* s) {
  *s ^= *s << 13;
  *s ^= *s >> 17;
  *s ^= *s << 5;
  return *s;
}

// One task: reads up to two points, writes one. Point 0 is immutable (never written).
struct TaskDef {
  int32_t w = 0, r1 = 0, r2 = 0;
};
struct Problem {
  int32_t npoint = 0;
  std::vector<TaskDef> tasks;  // in serial rank
  std::vector<Conflict> conflicts;
  Dag dag;
  std::vector<int32_t> roots;
};

bool finish(Problem* p) {
  std::vector<Access> trace;
  for (size_t t = 0; t < p->tasks.size(); ++t) {
    const TaskDef& d = p->tasks[t];
    const int32_t ti = static_cast<int32_t>(t);
    if (d.r1 > 0 && d.r1 != d.w) trace.push_back({ti, swg::sched::kRead, 0, d.r1});
    if (d.r2 > 0 && d.r2 != d.w) trace.push_back({ti, swg::sched::kRead, 0, d.r2});
    trace.push_back({ti, swg::sched::kWrite, 0, d.w});
  }
  p->conflicts = swg::sched::derive_conflicts(trace);
  std::string err;
  if (!swg::sched::dag_from_conflicts(static_cast<int32_t>(p->tasks.size()), p->conflicts, &p->dag, &err)) return false;
  p->roots.clear();
  for (int32_t t = 0; t < p->dag.ntasks; ++t)
    if (p->dag.indeg[static_cast<size_t>(t)] == 0) p->roots.push_back(t);
  return swg::sched::check_dag(p->dag, p->dag.ntasks, p->conflicts).ok;
}

// irregular: random points with a locality window; points are rewritten (WAW) and read before a later
// write (WAR) as well as after an earlier one (RAW)
Problem random_problem(int32_t ntasks, int32_t npoint, int32_t window, uint32_t seed) {
  Problem p;
  p.npoint = npoint;
  uint32_t s = seed ? seed : 1u;
  for (int32_t t = 0; t < ntasks; ++t) {
    const int32_t centre = static_cast<int32_t>((static_cast<int64_t>(t) * (npoint - 1)) / (ntasks > 1 ? ntasks : 1));
    auto near = [&]() {
      int32_t q = centre + static_cast<int32_t>(rnd(&s) % static_cast<uint32_t>(2 * window + 1)) - window;
      q = q < 0 ? -q : q;
      return 1 + q % (npoint - 1);
    };
    TaskDef d;
    d.w = near();
    d.r1 = (rnd(&s) % 16u == 0u) ? 0 : near();
    d.r2 = (rnd(&s) % 16u == 0u) ? 0 : near();
    p.tasks.push_back(d);
  }
  return p;
}
[[maybe_unused]] Problem lattice_problem(int32_t nx, int32_t ny) {  // the structured stencil
  Problem p;
  p.npoint = nx * ny + 1;
  for (int32_t y = 0; y < ny; ++y)
    for (int32_t x = 0; x < nx; ++x) p.tasks.push_back({1 + y * nx + x, x > 0 ? y * nx + x : 0, y > 0 ? 1 + (y - 1) * nx + x : 0});
  return p;
}
[[maybe_unused]] Problem fan_problem(int32_t n, bool in) {  // fan-out: task 0 feeds n readers; fan-in: n writers, then n readers of them feeding one
  Problem p;
  p.npoint = n + 3;
  if (!in) {
    p.tasks.push_back({1, 0, 0});
    for (int32_t i = 0; i < n; ++i) p.tasks.push_back({2 + i, 1, 0});
  } else {
    for (int32_t i = 0; i < n; ++i) p.tasks.push_back({1, 2 + i % 2, 0});  // WAW chain on point 1 with two read points
    for (int32_t i = 0; i < n; ++i) p.tasks.push_back({2 + i, 1, 0});      // all read the last version of point 1 …
    p.tasks.push_back({1, 2, 3});                                          // … and this write must wait for all of them (WAR fan-in)
  }
  return p;
}

struct Outcome {
  std::vector<uint32_t> value;     // [case][point]
  std::vector<int32_t> seen;       // [case][task][2]: stamp (writer rank, -1 = entry version) seen for r1, r2
  std::vector<int32_t> runs;       // [case][task]
  int32_t ctl[swg::kRqCtlWords] = {0, 0, 0, 0};
  uint64_t empty_polls = 0, atomics = 0;
};

uint32_t entry_value(int32_t icase, int32_t point) { return mix(static_cast<uint32_t>(icase) * 7919u + 17u, static_cast<uint32_t>(point)); }

// the task body on plain memory
inline void run_task(const Problem& p, int32_t icase, int32_t task, uint32_t* value, int32_t* stamp, int32_t* seen, int32_t* runs, uint32_t delay) {
  const TaskDef& d = p.tasks[static_cast<size_t>(task)];
  uint32_t* v = value + static_cast<size_t>(icase) * static_cast<size_t>(p.npoint);
  int32_t* st = stamp + static_cast<size_t>(icase) * static_cast<size_t>(p.npoint);
  const size_t it = static_cast<size_t>(icase) * p.tasks.size() + static_cast<size_t>(task);
  const uint32_t a = v[d.r1], b = v[d.r2], own = v[d.w];
  seen[2 * it] = d.r1 > 0 && d.r1 != d.w ? st[d.r1] : -2;
  seen[2 * it + 1] = d.r2 > 0 && d.r2 != d.w ? st[d.r2] : -2;
  for (uint32_t i = 0; i < delay; ++i) std::this_thread::yield();  // widen the window between read and write
  v[d.w] = mix(mix(mix(own, a), b), static_cast<uint32_t>(task));
  st[d.w] = task;
  ++runs[it];
}

Outcome serial(const Problem& p, int32_t ncase) {
  Outcome o;
  const size_t np = static_cast<size_t>(p.npoint), nt = p.tasks.size();
  o.value.resize(np * static_cast<size_t>(ncase));
  std::vector<int32_t> stamp(np * static_cast<size_t>(ncase), -1);
  o.seen.assign(2 * nt * static_cast<size_t>(ncase), -2);
  o.runs.assign(nt * static_cast<size_t>(ncase), 0);
  for (int32_t c = 0; c < ncase; ++c) {
    for (int32_t k = 0; k < p.npoint; ++k) o.value[static_cast<size_t>(c) * np + static_cast<size_t>(k)] = entry_value(c, k);
    for (int32_t t = 0; t < static_cast<int32_t>(nt); ++t) run_task(p, c, t, o.value.data(), stamp.data(), o.seen.data(), o.runs.data(), 0);
  }
  return o;
}

Outcome threaded(const Problem& p, int32_t ncase, int workers, uint32_t seed, int32_t mutant, bool fixed_form, bool delays) {
  Outcome o;
  const size_t np = static_cast<size_t>(p.npoint), nt = p.tasks.size();
  const int32_t ntasks = static_cast<int32_t>(nt), n = ntasks * ncase, nroots = static_cast<int32_t>(p.roots.size());
  o.value.resize(np * static_cast<size_t>(ncase));
  std::vector<int32_t> stamp(np * static_cast<size_t>(ncase), -1);
  o.seen.assign(2 * nt * static_cast<size_t>(ncase), -2);
  o.runs.assign(nt * static_cast<size_t>(ncase), 0);
  for (int32_t c = 0; c < ncase; ++c)
    for (int32_t k = 0; k < p.npoint; ++k) o.value[static_cast<size_t>(c) * np + static_cast<size_t>(k)] = entry_value(c, k);
  // seed (single thread, before the workers exist)
  std::vector<int32_t> slot(static_cast<size_t>(n > 0 ? n : 1)), indeg(static_cast<size_t>(n > 0 ? n : 1));
  for (int32_t i = 0; i < n; ++i) {
    slot[static_cast<size_t>(i)] = swg::rq_seed_slot(i, p.roots.data(), nroots, ntasks, ncase);
    indeg[static_cast<size_t>(i)] = p.dag.indeg[static_cast<size_t>(i % ntasks)];
  }
  o.ctl[swg::kRqTail] = nroots * ncase;
  std::vector<int32_t> fixed;
  if (fixed_form) {
    fixed.assign(2 * nt, -1);
    for (size_t t = 0; t < nt; ++t)
      for (int32_t e = p.dag.succ_ptr[t]; e < p.dag.succ_ptr[t + 1]; ++e) fixed[2 * t + static_cast<size_t>(e - p.dag.succ_ptr[t])] = p.dag.succ[static_cast<size_t>(e)];
  }
  const int32_t dummy = -1;
  swg::RqShared q;
  q.ctl = o.ctl;
  q.slot = slot.data();
  q.indeg = indeg.data();
  q.indeg0 = p.dag.indeg.data();
  q.succ_ptr = fixed_form ? nullptr : p.dag.succ_ptr.data();
  q.succ = fixed_form ? fixed.data() : (p.dag.succ.empty() ? &dummy : p.dag.succ.data());
  q.ntasks = ntasks > 0 ? ntasks : 1;
  q.n = n;
  q.poll_check_mask = 63;
  q.poll_limit = 0;
  q.mutant = mutant;
  std::vector<uint64_t> polls(static_cast<size_t>(workers), 0), atomics(static_cast<size_t>(workers), 0);
  auto body = [&](int id) {
    swg::RqWorker w;
    uint32_t s = mix(seed, static_cast<uint32_t>(id) + 1u) | 1u;
    for (;;) {
      const int32_t r = swg::rq_step<HostAtomics>(w, q);
      if (r == swg::kRqStepExit) break;
      if (r == swg::kRqStepIdle) {
        std::this_thread::yield();
      } else if (r == swg::kRqStepRun) {
        const uint32_t delay = delays ? (rnd(&s) % 8u == 0u ? 1u + rnd(&s) % 3u : 0u) : 0u;
        run_task(p, w.inst / q.ntasks, w.inst % q.ntasks, o.value.data(), stamp.data(), o.seen.data(), o.runs.data(), delay);
      } else if (delays && rnd(&s) % 64u == 0u) {
        std::this_thread::yield();  // delayed arrivals, reservations and publications
      }
    }
    polls[static_cast<size_t>(id)] = w.empty_polls;
    atomics[static_cast<size_t>(id)] = w.atomics;
  };
  std::vector<std::thread> th;
  for (int i = 0; i < workers; ++i) th.emplace_back(body, i);
  for (auto& t : th) t.join();
  for (int i = 0; i < workers; ++i) {
    o.empty_polls += polls[static_cast<size_t>(i)];
    o.atomics += atomics[static_cast<size_t>(i)];
  }
  return o;
}

bool same(const Outcome& a, const Outcome& b) { return a.value == b.value && a.seen == b.seen && a.runs == b.runs; }

}  // namespace

int main(int argc, char** argv) {
  const bool quick = argc > 1 && std::string(argv[1]) == "--quick";
#if defined(SWG_RQ_WEAK_ORDERS)
  // negative control: relaxed orders everywhere; under TSan this run must report a data race
  (void)quick;
  (void)&same;
  (void)&serial;
  Problem p = random_problem(4000, 400, 6, 5);
  CHECK(finish(&p));
  (void)threaded(p, 2, 8, 1, 0, false, true);
  std::printf("weak-order control ran (a data-race report is expected from ThreadSanitizer)\n");
  return t::finish("test_queue_threads[weak]");
#else
  struct Named {
    const char* name;
    Problem p;
    bool fixed_ok;
  };
  std::vector<Named> problems;
  problems.push_back({"random 3000 tasks / 300 points", random_problem(3000, 300, 5, 11), false});
  problems.push_back({"random 1500 tasks / 40 points (deep)", random_problem(1500, 40, 3, 12), false});
  problems.push_back({"random 2000 tasks / 1500 points (wide)", random_problem(2000, 1500, 200, 13), false});
  problems.push_back({"stencil 40 x 30", lattice_problem(40, 30), true});
  problems.push_back({"stencil 200 x 1 (one-task fronts)", lattice_problem(200, 1), true});
  problems.push_back({"fan-out 1 -> 500", fan_problem(500, false), false});
  problems.push_back({"fan-in 500 -> 1 (WAR)", fan_problem(500, true), false});
  problems.push_back({"empty sweep", Problem{2, {}, {}, {}, {}}, false});
  const int worker_counts[] = {1, 2, 3, 8, 16};
  const int repeats = quick ? 2 : 6;
  uint64_t runs = 0, polls = 0, atomics = 0, tasks = 0;
  for (auto& np : problems) {
    CHECK(finish(&np.p));
    const int32_t nt = static_cast<int32_t>(np.p.tasks.size());
    for (int32_t ncase : {1, 3}) {
      const Outcome ref = serial(np.p, ncase);
      for (int g : worker_counts)
        for (int rep = 0; rep < repeats; ++rep) {
          const bool fixed = np.fixed_ok && rep % 2 == 1;
          const Outcome o = threaded(np.p, ncase, g, static_cast<uint32_t>(100 * g + rep), 0, fixed, rep % 3 != 2);
          const bool ok = same(o, ref) && swg::rq_final_ok(o.ctl, nt * ncase, g);
          CHECK(ok);
          if (!ok) std::printf("  %s B=%d G=%d rep %d: differs from serial (ctl %d %d %d %d)\n", np.name, ncase, g, rep, o.ctl[0], o.ctl[1], o.ctl[2], o.ctl[3]);
          ++runs;
          polls += o.empty_polls;
          atomics += o.atomics;
          tasks += static_cast<uint64_t>(nt) * static_cast<uint64_t>(ncase);
        }
    }
    std::printf("  %-40s tasks %5d edges %6lld roots %4zu  ok\n", np.name, nt, static_cast<long long>(np.p.dag.edges()), np.p.roots.size());
  }
  std::printf("threads: %llu runs, %llu task executions, %.2f atomics per task, %.2f empty polls per task\n",
              static_cast<unsigned long long>(runs), static_cast<unsigned long long>(tasks),
              tasks ? static_cast<double>(atomics) / static_cast<double>(tasks) : 0.0, tasks ? static_cast<double>(polls) / static_cast<double>(tasks) : 0.0);
#if !defined(SWG_TSAN)
  // MUTANT (plain build only — it is a deliberate race): a queue that publishes at the first arrival
  // must be caught by the trace/result comparison
  {
    Problem p = fan_problem(500, true);
    CHECK(finish(&p));
    const Outcome ref = serial(p, 1);
    int caught = 0, tried = 0;
    for (uint32_t sd = 1; sd <= 40 && caught == 0; ++sd, ++tried) {
      const Outcome o = threaded(p, 1, 8, sd, swg::kRqMutEarlyPublish, false, true);
      caught += !same(o, ref) || !swg::rq_final_ok(o.ctl, static_cast<int32_t>(p.tasks.size()), 8);
    }
    std::printf("  mutant early publish: %s after %d run(s)\n", caught ? "CAUGHT" : "NOT CAUGHT", tried + (caught ? 1 : 0));
    CHECK(caught > 0);
  }
#endif
  return t::finish("test_queue_threads");
#endif
}
