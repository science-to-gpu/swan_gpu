// Exhaustive check of the ready-queue protocol (src/sched/ready_queue.h) on small graphs: every DAG
// with up to 4 tasks under 1..3 workers and 2 lanes, every DAG with 5 tasks under 2 workers, the
// shapes design §4.5 names (fan-in, fan-out, one-task fronts, empty sweep, batch of independent cases,
// retirement, G = 1, more workers than tasks) — and the protocol mutants, each of which must be rejected.
// Usage: test_queue_model [--json FILE]
#include <cstdio>
#include <string>
#include <type_traits>

#include "../core/check.h"
#include "queue_model.h"

namespace {

static_assert(std::has_unique_object_representations<qm::State>::value, "State must hash by its bytes");

// DAG number `code` on n tasks: bit of pair (i < j) set → edge i → j
qm::Graph dag(int n, uint32_t code) {
  qm::Graph g;
  g.ntasks = n;
  g.succ.assign(static_cast<size_t>(n), {});
  int bit = 0;
  for (int i = 0; i < n; ++i)
    for (int j = i + 1; j < n; ++j, ++bit)
      if (code & (1u << bit)) g.succ[static_cast<size_t>(i)].push_back(j);
  return g;
}
qm::Graph chain(int n) {
  qm::Graph g;
  g.ntasks = n;
  g.succ.assign(static_cast<size_t>(n), {});
  for (int i = 0; i + 1 < n; ++i) g.succ[static_cast<size_t>(i)].push_back(i + 1);
  return g;
}
qm::Graph fan_out(int n) {  // 0 → 1..n-1
  qm::Graph g;
  g.ntasks = n;
  g.succ.assign(static_cast<size_t>(n), {});
  for (int i = 1; i < n; ++i) g.succ[0].push_back(i);
  return g;
}
qm::Graph fan_in(int n) {  // 0..n-2 → n-1
  qm::Graph g;
  g.ntasks = n;
  g.succ.assign(static_cast<size_t>(n), {});
  for (int i = 0; i + 1 < n; ++i) g.succ[static_cast<size_t>(i)].push_back(n - 1);
  return g;
}
qm::Graph lattice(int nx, int ny, bool fixed) {  // structured stencil: (x,y) → (x+1,y), (x,y+1)
  qm::Graph g;
  g.ntasks = nx * ny;
  g.fixed_form = fixed;
  g.succ.assign(static_cast<size_t>(g.ntasks), {});
  for (int y = 0; y < ny; ++y)
    for (int x = 0; x < nx; ++x) {
      if (x + 1 < nx) g.succ[static_cast<size_t>(y * nx + x)].push_back(y * nx + x + 1);
      if (y + 1 < ny) g.succ[static_cast<size_t>(y * nx + x)].push_back((y + 1) * nx + x);
    }
  return g;
}

struct Tally {
  uint64_t graphs = 0, states = 0, transitions = 0, finals = 0;
};

void expect_ok(const qm::Graph& g, int workers, int lanes, Tally* t, const char* what) {
  qm::Options o;
  o.workers = workers;
  o.lanes = lanes;
  const qm::Result r = qm::check(g, o);
  ++t->graphs;
  t->states += r.states;
  t->transitions += r.transitions;
  t->finals += r.finals;
  CHECK(r.ok);
  if (!r.ok) std::printf("  %s (W=%d L=%d): %s\n", what, workers, lanes, r.violation.c_str());
}

// the mutant must be rejected; returns the violation text
std::string expect_caught(const qm::Graph& g, int workers, int lanes, int32_t mutant, bool drop_join, const char* expect, const char* what) {
  qm::Options o;
  o.workers = workers;
  o.lanes = lanes;
  o.mutant = mutant;
  o.drop_join = drop_join;
  const qm::Result r = qm::check(g, o);
  const bool caught = !r.ok && r.violation.find(expect) != std::string::npos;
  CHECK(caught);
  std::printf("  mutant %-34s %s: %s\n", what, caught ? "CAUGHT" : "NOT CAUGHT", r.violation.c_str());
  return r.violation;
}

}  // namespace

int main(int argc, char** argv) {
  std::string json_path;
  for (int i = 1; i + 1 < argc; ++i)
    if (std::string(argv[i]) == "--json") json_path = argv[i + 1];

  Tally all, t4, t5, shapes;
  // every DAG with 1..4 tasks, W = 1, 2, 3, two lanes
  for (int n = 1; n <= 4; ++n)
    for (uint32_t code = 0; code < (1u << (n * (n - 1) / 2)); ++code)
      for (int w = 1; w <= 3; ++w) expect_ok(dag(n, code), w, 2, &t4, "all DAGs n<=4");
  // every DAG with 5 tasks, two workers, one lane (the lane join is covered above)
  for (uint32_t code = 0; code < (1u << 10); ++code) expect_ok(dag(5, code), 2, 1, &t5, "all DAGs n=5");
  // named shapes
  {
    qm::Graph empty;
    empty.ntasks = 0;
    expect_ok(empty, 1, 2, &shapes, "empty sweep W=1");
    expect_ok(empty, 3, 2, &shapes, "empty sweep W=3");
    expect_ok(chain(1), 3, 2, &shapes, "one task, three workers");
    expect_ok(chain(7), 1, 2, &shapes, "one-task fronts (chain 7) G=1");
    expect_ok(chain(7), 3, 1, &shapes, "one-task fronts (chain 7) W=3");
    expect_ok(fan_out(7), 1, 1, &shapes, "fan-out 1→6 G=1");
    expect_ok(fan_out(7), 3, 1, &shapes, "fan-out 1→6 W=3");
    expect_ok(fan_in(7), 1, 1, &shapes, "fan-in 6→1 G=1");
    expect_ok(fan_in(7), 3, 1, &shapes, "fan-in 6→1 W=3");
    expect_ok(fan_in(5), 4, 1, &shapes, "fan-in 4→1 W=4");
    expect_ok(lattice(3, 2, true), 2, 2, &shapes, "stencil 3x2 fixed form");
    expect_ok(lattice(3, 3, true), 2, 1, &shapes, "stencil 3x3 fixed form");
    expect_ok(lattice(3, 3, false), 3, 1, &shapes, "stencil 3x3 explicit");
    expect_ok(lattice(4, 2, true), 3, 1, &shapes, "stencil 4x2 fixed form W=3");
    // batch: independent cases share one queue; retirement = fewer active cases
    qm::Graph batch = lattice(2, 2, true);
    batch.ncase = 3;
    expect_ok(batch, 2, 1, &shapes, "batch of 3 cases, stencil 2x2");
    batch.ncase = 2;
    expect_ok(batch, 3, 1, &shapes, "batch after one case retired");
    qm::Graph bdag = dag(4, 0x2Du);
    bdag.ncase = 2;
    expect_ok(bdag, 2, 2, &shapes, "batch of 2 cases, DAG 0x2d, two lanes");
  }
  all.graphs = t4.graphs + t5.graphs + shapes.graphs;
  all.states = t4.states + t5.states + shapes.states;
  all.transitions = t4.transitions + t5.transitions + shapes.transitions;
  all.finals = t4.finals + t5.finals + shapes.finals;
  std::printf("model: %llu configurations, %llu states, %llu transitions, %llu final states — all invariants hold\n",
              static_cast<unsigned long long>(all.graphs), static_cast<unsigned long long>(all.states),
              static_cast<unsigned long long>(all.transitions), static_cast<unsigned long long>(all.finals));

  // mutants: the checker must reject each one
  const std::string m1 = expect_caught(fan_in(3), 2, 1, swg::kRqMutEarlyPublish, false, "I1", "publish at first arrival");
  const std::string m2 = expect_caught(chain(3), 2, 1, swg::kRqMutUnpublishedRead, false, "I3", "reservation = publication");
  const std::string m3 = expect_caught(chain(3), 2, 1, swg::kRqMutEmptyExit, false, "I5", "empty = done");
  const std::string m4 = expect_caught(chain(2), 2, 2, 0, true, "I1", "leader does not join its lanes");
  // the early-publish mutant is invisible on graphs without fan-in (control: it must then pass)
  {
    qm::Options o;
    o.mutant = swg::kRqMutEarlyPublish;
    CHECK(qm::check(chain(4), o).ok);
  }

  if (!json_path.empty()) {
    if (std::FILE* f = std::fopen(json_path.c_str(), "w")) {
      std::fprintf(f,
                   "{\"tool\":\"test_queue_model\",\"configurations\":%llu,\"states\":%llu,\"transitions\":%llu,\"final_states\":%llu,"
                   "\"all_dags_le4\":{\"configurations\":%llu,\"states\":%llu},\"all_dags_5\":{\"configurations\":%llu,\"states\":%llu},"
                   "\"shapes\":{\"configurations\":%llu,\"states\":%llu},\"failures\":%d,"
                   "\"mutants\":{\"early_publish\":\"%s\",\"unpublished_read\":\"%s\",\"empty_exit\":\"%s\",\"drop_join\":\"%s\"}}\n",
                   static_cast<unsigned long long>(all.graphs), static_cast<unsigned long long>(all.states),
                   static_cast<unsigned long long>(all.transitions), static_cast<unsigned long long>(all.finals),
                   static_cast<unsigned long long>(t4.graphs), static_cast<unsigned long long>(t4.states),
                   static_cast<unsigned long long>(t5.graphs), static_cast<unsigned long long>(t5.states),
                   static_cast<unsigned long long>(shapes.graphs), static_cast<unsigned long long>(shapes.states), t::failures(), m1.c_str(),
                   m2.c_str(), m3.c_str(), m4.c_str());
      std::fclose(f);
    }
  }
  return t::finish("test_queue_model");
}
