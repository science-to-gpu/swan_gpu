// Conflict DAG (src/sched/dag.h): built from a conflict set, proven against it, the fixed stencil form
// accepted only where it equals the conflict DAG, random topological orders legal, mutants rejected.
#include <cstdio>
#include <random>
#include <string>
#include <vector>

#include "../core/check.h"
#include "sched/dag.h"
#include "sched/sched.h"

namespace {

using namespace swg::sched;

struct Grid {
  std::vector<int32_t> kgrpnt;
  StructGrid g;
  Grid(int32_t mxc, int32_t myc, bool repeating, bool oned, double excluded, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> u(0.0, 1.0);
    kgrpnt.assign(static_cast<size_t>(mxc) * static_cast<size_t>(myc), 1);
    int32_t next = 2;
    for (auto& k : kgrpnt)
      if (u(rng) >= excluded) k = next++;
    g.mxc = mxc;
    g.myc = myc;
    g.mcgrd = next - 1;
    g.repeating_x = repeating;
    g.oned = oned;
    g.kgrpnt = kgrpnt.data();
  }
};

}  // namespace

int main() {
  const struct { int32_t mxc, myc; bool rep, oned; double excl; int32_t depth; bool expect_stencil; } cases[] = {
      {14, 11, false, false, 0.25, 1, true},   // BSBT stencil, dry holes: the fixed form is the conflict DAG
      {30, 20, false, false, 0.0, 1, true},
      {20, 1, false, true, 0.0, 1, true},      // 1-D
      {14, 11, false, false, 0.25, 2, false},  // SORDUP reads two deep: more edges than the fixed form holds
      {10, 7, true, false, 0.1, 1, false},     // repeating grid: wrapped read → WAR edge outside the stencil form
  };
  uint32_t seed = 7;
  for (const auto& c : cases) {
    Grid grid(c.mxc, c.myc, c.rep, c.oned, c.excl, seed++);
    for (int s = 1; s <= 4; ++s) {
      const SweepBounds b = serial_sweep_bounds(c.mxc, c.myc, c.rep, c.oned, s);
      const Visitation v = serial_visitation(grid.g, b);
      StencilModel m;
      m.upwind_depth = c.depth;
      const std::vector<Conflict> conf = derive_conflicts(structural_accesses(grid.g, b, v, m));
      const int32_t n = static_cast<int32_t>(v.tasks.size());
      Dag d;
      std::string err;
      CHECK(dag_from_conflicts(n, conf, &d, &err));
      const DagCheck chk = check_dag(d, n, conf);
      CHECK(chk.ok && chk.edges_checked == static_cast<int64_t>(conf.size()));
      // the generic level builder and the DAG agree on the critical path
      CHECK(chk.critical_path == levels_from_conflicts(n, conf).nlevels() || n == 0);
      // fixed stencil form: accepted exactly when it IS the conflict DAG
      const Dag st = dag_from_stencil(stencil_successors(grid.g, b, v));
      CHECK(same_dag(st, d) == c.expect_stencil);
      if (!c.expect_stencil) CHECK(!check_dag(st, n, conf).ok);  // and the checker names the missing edge
      // random topological orders are legal and differ from each other
      const std::vector<int32_t> o1 = random_topological_order(d, 1), o2 = random_topological_order(d, 2);
      CHECK(is_topological_order(d, o1, &err) && is_topological_order(d, o2, &err));
      if (n > 20 && !c.oned) CHECK(o1 != o2);
      // MUTANT: drop one edge of every kind present → the checker rejects the DAG and names the edge
      for (int kind = kRAW; kind <= kWAW; ++kind) {
        size_t victim = conf.size();
        for (size_t i = 0; i < conf.size() && victim == conf.size(); ++i)
          if (conf[i].kind == kind) victim = i;
        if (victim == conf.size()) continue;
        std::vector<Conflict> fewer;
        for (size_t i = 0; i < conf.size(); ++i)
          if (!(conf[i].from == conf[victim].from && conf[i].to == conf[victim].to)) fewer.push_back(conf[i]);
        Dag dm;
        CHECK(dag_from_conflicts(n, fewer, &dm, &err));
        const DagCheck bad = check_dag(dm, n, conf);
        CHECK(!bad.ok && bad.first_violation.find("missing in the executor DAG") != std::string::npos);
      }
      // a backward order is refused
      if (d.edges() > 0) {
        std::vector<int32_t> rev(o1.rbegin(), o1.rend());
        CHECK(!is_topological_order(d, rev, &err));
      }
    }
  }
  // WAR edges exist on the repeating grid (the case the fixed form cannot hold)
  {
    Grid grid(10, 7, true, false, 0.0, 3);
    const SweepBounds b = serial_sweep_bounds(10, 7, true, false, 1);
    const Visitation v = serial_visitation(grid.g, b);
    int war = 0;
    for (const Conflict& c : derive_conflicts(structural_accesses(grid.g, b, v, StencilModel{}))) war += c.kind == kWAR;
    CHECK(war > 0);
  }
  // malformed conflict sets are refused, never repaired
  {
    Dag d;
    std::string err;
    CHECK(!dag_from_conflicts(3, {{2, 1, kRAW, 0, 5}}, &d, &err) && err.find("serial rank") != std::string::npos);
    CHECK(!dag_from_conflicts(3, {{0, 3, kRAW, 0, 5}}, &d, &err) && err.find("out of range") != std::string::npos);
    CHECK(dag_from_conflicts(3, {{0, 1, kRAW, 0, 5}, {0, 1, kWAW, 0, 5}, {1, 2, kWAR, 0, 6}}, &d, &err));
    CHECK(d.edges() == 2 && d.indeg[1] == 1 && d.indeg[2] == 1);  // RAW + WAW on the same pair = one edge
    // corrupted indegree / duplicate / backward edge are caught by the checker
    Dag bad = d;
    bad.indeg[2] = 0;
    CHECK(!check_dag(bad, 3, {}).ok);
    bad = d;
    bad.succ = {2, 1};
    CHECK(!check_dag(bad, 3, {}).ok);
    CHECK(dag_from_conflicts(0, {}, &d, &err) && check_dag(d, 0, {}).ok && random_topological_order(d, 1).empty());
    // checked 64-bit CSR offset accumulation at INT32_MAX boundary
    std::vector<int32_t> offs;
    const int32_t fit[2] = {2147483647, 0}, over[2] = {2147483647, 1};
    CHECK(checked_csr_offsets(fit, 2, &offs, &err) && offs.size() == 3 && offs[2] == 2147483647);
    CHECK(!checked_csr_offsets(over, 2, &offs, &err) && err.find("32-bit") != std::string::npos);
  }
  return t::finish("test_dag");
}
