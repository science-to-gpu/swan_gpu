// Unstructured (OPTG=5) sweep DAG (src/sched/unstruct_dag.h, ADR-0007): SWAN 41.51 vertex lists and graph
// fronts ported, the exact read DAG built from the serial flist order, proven acyclic, level-respecting and
// zero-conflict under permuted-within-level replay — on synthetic jittered meshes and on the committed
// fixture meshes (argv: case directories holding <dir>.node / <dir>.ele). Mutants must be rejected.
#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

#include "../core/check.h"
#include "sched/unstruct_dag.h"

namespace {

using namespace swg::sched::unstruct;
namespace sc = swg::sched;

size_t uz(int32_t i) { return static_cast<size_t>(i); }

// Jittered (nx+1) x (ny+1) vertex lattice, quads split along alternating diagonals, cells counter-clockwise
// (the generator of tests/cases/m4_unstruct_prop/mkdecks.py).
Mesh lattice(int32_t nx, int32_t ny, float lx, float ly) {
  Mesh m;
  m.nverts = (nx + 1) * (ny + 1);
  m.ncells = 2 * nx * ny;
  const double dx = static_cast<double>(lx) / nx, dy = static_cast<double>(ly) / ny;
  for (int32_t j = 0; j <= ny; ++j)
    for (int32_t i = 0; i <= nx; ++i) {
      double x = i * dx, y = j * dy;
      if (i > 0 && i < nx && j > 0 && j < ny) {
        x += 0.22 * dx * std::sin(1.7 * i + 0.9 * j);
        y += 0.20 * dy * std::cos(0.8 * i - 1.3 * j);
      }
      m.x.push_back(static_cast<float>(x));
      m.y.push_back(static_cast<float>(y));
    }
  auto vid = [nx](int32_t i, int32_t j) { return j * (nx + 1) + i; };
  for (int32_t j = 0; j < ny; ++j)
    for (int32_t i = 0; i < nx; ++i) {
      const int32_t a = vid(i, j), b = vid(i + 1, j), c = vid(i + 1, j + 1), d = vid(i, j + 1);
      const int32_t tri_a[6] = {a, b, c, a, c, d}, tri_b[6] = {a, b, d, b, c, d};
      const int32_t* tri = (i + j) % 2 == 0 ? tri_a : tri_b;
      for (int32_t q = 0; q < 6; ++q) m.cellv.push_back(tri[q]);
    }
  return m;
}

// SWAN's sort direction from one boundary direction in degrees (swanmain.ftn:4259-4262, Cartesian
// convention): ATMP = PI2 * (ATMP/360 - NINT(ATMP/360)), REAL*4.
float asort_of(float deg) {
  const float pi2 = 2.0f * (4.0f * std::atan(1.0f));
  const float altmp = deg / 360.0f;
  return pi2 * (altmp - std::round(altmp));  // NINT: half away from zero
}

struct Totals {
  int64_t sweeps = 0, tasks = 0, reads = 0, levels = 0, same_front = 0;
};

// Builds and proves one sweep; returns the number of levels (0 on failure).
int32_t prove(const Mesh& m, const SweepInput& in, const char* what, int32_t perms, uint32_t seed, Totals* tot,
              const Fronts* f) {
  Schedule s;
  std::string err;
  const bool built = build_schedule(m, in, &s, &err);
  CHECK(built);
  if (!built) {
    std::printf("  %s: build failed: %s\n", what, err.c_str());
    return 0;
  }
  const ScheduleCheck c = check_schedule(m, in, s, perms, seed);
  CHECK(c.ok);
  CHECK(c.level_violations == 0 && c.same_level_pairs == 0 && c.replay_mismatches == 0);
  CHECK(c.permutations == perms);
  CHECK(c.reads == s.raw_edges + s.war_edges);
  if (!c.ok) std::printf("  %s: %s\n", what, c.first_violation.c_str());
  const int64_t sf = f ? same_front_reads(m, in, *f) : -1;
  std::printf("  %-34s tasks %5zu reads %6lld (RAW %5lld WAR %5lld) edges %6lld levels %4d max_width %4d "
              "mean_width %7.2f swan_fronts %4d swan_same_front_reads %lld\n",
              what, s.tasks.size(), static_cast<long long>(c.reads), static_cast<long long>(s.raw_edges),
              static_cast<long long>(s.war_edges), static_cast<long long>(s.dag.edges()), s.nlevels(), s.max_width,
              s.mean_width, f ? f->nfront() : -1, static_cast<long long>(sf));
  if (tot) {
    ++tot->sweeps;
    tot->tasks += static_cast<int64_t>(s.tasks.size());
    tot->reads += c.reads;
    tot->levels += s.nlevels();
    if (sf > 0) tot->same_front += sf;
  }
  return s.nlevels();
}

bool is_permutation_of(const std::vector<int32_t>& v, int32_t n) {
  if (v.size() != uz(n)) return false;
  std::vector<uint8_t> seen(uz(n), 0);
  for (int32_t x : v) {
    if (x < 0 || x >= n || seen[uz(x)]) return false;
    seen[uz(x)] = 1;
  }
  return true;
}

// Every sweep of a mesh as SWAN 41.51 runs it: nsweep sweeps on flist(:,s) for iterations < ITSWP, then
// (FULCIR) one full-circle sweep on flist(:,1); plus random dry and partial-intersection variants.
void prove_mesh(const char* name, const Mesh& m, int32_t nsweep, float asort, uint32_t seed, Totals* tot) {
  std::printf("%s: nverts %d ncells %d nsweep %d asort %.7f\n", name, m.nverts, m.ncells, nsweep,
              static_cast<double>(asort));
  std::vector<std::vector<int32_t>> vlist;
  const float shifted = swan_vertlist(m, nsweep, asort, &vlist);
  CHECK(vlist.size() == uz(nsweep));
  CHECK(std::fabs(static_cast<double>(shifted - (asort - 4.0f * std::atan(1.0f) / static_cast<float>(nsweep)))) < 1e-6);
  std::mt19937 rng(seed);
  for (int32_t s = 0; s < nsweep; ++s) {
    CHECK(is_permutation_of(vlist[uz(s)], m.nverts));
    const Fronts f = swan_graph_fronts(m, vlist[uz(s)]);
    CHECK(is_permutation_of(f.flist, m.nverts));
    CHECK(f.fptr.front() == 0 && f.fptr.back() == m.nverts);
    // flist is level-major and keeps vlist order inside a level
    bool level_major = true;
    for (int32_t l = 0; l < f.nfront(); ++l)
      for (int32_t p = f.fptr[uz(l)]; p < f.fptr[uz(l) + 1]; ++p)
        if (f.level[uz(f.flist[uz(p)])] != l + 1) level_major = false;
    CHECK(level_major);
    SweepInput in;
    in.order = f.flist;
    char what[96];
    std::snprintf(what, sizeof what, "sweep %d/%d (flist)", s + 1, nsweep);
    prove(m, in, what, 8, seed + static_cast<uint32_t>(s), tot, &f);
    // any serial order gives a valid DAG: the vlist order itself
    SweepInput iv;
    iv.order = vlist[uz(s)];
    std::snprintf(what, sizeof what, "sweep %d/%d (vlist order)", s + 1, nsweep);
    prove(m, iv, what, 4, seed + 100u + static_cast<uint32_t>(s), nullptr, nullptr);
    // dry strip + partial cell/sweep intersection: subsets of the conservative reads
    SweepInput dv = in;
    dv.active.assign(uz(m.nverts), 1);
    for (int32_t v = 0; v < m.nverts; ++v)
      if (m.x[uz(v)] > 0.8f * m.x[uz(m.nverts - 1)] || (rng() % 10u) == 0u) dv.active[uz(v)] = 0;
    dv.cell_in_sweep.assign(m.vcell.size(), 0);
    for (auto& b : dv.cell_in_sweep) b = static_cast<uint8_t>((rng() % 3u) != 0u);
    std::snprintf(what, sizeof what, "sweep %d/%d (dry + cell mask)", s + 1, nsweep);
    prove(m, dv, what, 8, seed + 200u + static_cast<uint32_t>(s), nullptr, &f);
  }
  // iterations >= ITSWP with FULCIR: n = 1, the list of sweep 1, every cell in the sweep
  const Fronts f1 = swan_graph_fronts(m, vlist[0]);
  SweepInput one;
  one.order = f1.flist;
  prove(m, one, "n=1 full circle (flist(:,1))", 8, seed + 300u, tot, &f1);
}

// Deletion sensitivity: a schedule with one dependency removed must be rejected.
void mutants(const Mesh& m, float asort) {
  std::vector<std::vector<int32_t>> vlist;
  swan_vertlist(m, 3, asort, &vlist);
  const Fronts f = swan_graph_fronts(m, vlist[0]);
  SweepInput in;
  in.order = f.flist;
  Schedule s;
  std::string err;
  CHECK(build_schedule(m, in, &s, &err));
  CHECK(check_schedule(m, in, s, 4, 7u).ok);
  CHECK(!s.conflicts.empty());
  if (s.conflicts.empty()) return;
  // M1: drop one conflict edge from the DAG (levels untouched) -> check_dag names it
  {
    Schedule d = s;
    std::vector<sc::Conflict> c = s.conflicts;
    const sc::Conflict gone = c[c.size() / 2];
    std::vector<sc::Conflict> kept;
    for (const sc::Conflict& x : c)
      if (!(x.from == gone.from && x.to == gone.to)) kept.push_back(x);
    CHECK(sc::dag_from_conflicts(static_cast<int32_t>(s.tasks.size()), kept, &d.dag, &err));
    const ScheduleCheck r = check_schedule(m, in, d, 0, 7u);
    CHECK(!r.ok);
    std::printf("  mutant dropped-edge: rejected=%d (%s)\n", !r.ok, r.first_violation.c_str());
  }
  // M2: put the head of one edge into the level of its tail (same-level conflict) -> level + replay reject
  {
    Schedule d = s;
    const sc::Conflict e = s.conflicts.front();
    d.level_of[uz(e.to)] = d.level_of[uz(e.from)];
    // rebuild a consistent level CSR for the mutated levels
    const int32_t nlev = d.nlevels();
    d.level_ptr.assign(uz(nlev) + 1, 0);
    for (int32_t l : d.level_of) ++d.level_ptr[uz(l) + 1];
    for (size_t l = 0; l < uz(nlev); ++l) d.level_ptr[l + 1] += d.level_ptr[l];
    std::vector<int32_t> fill(d.level_ptr.begin(), d.level_ptr.end() - 1);
    for (size_t k = 0; k < d.level_of.size(); ++k) d.level_tasks[uz(fill[uz(d.level_of[k])]++)] = static_cast<int32_t>(k);
    const ScheduleCheck r = check_schedule(m, in, d, 32, 11u);
    CHECK(!r.ok);
    CHECK(r.level_violations > 0 && r.same_level_pairs > 0);
    std::printf("  mutant merged-level: rejected=%d level_violations=%lld replay_mismatches=%lld\n", !r.ok,
                static_cast<long long>(r.level_violations), static_cast<long long>(r.replay_mismatches));
  }
  // M3: SWAN's own OpenMP graph fronts (vu(1) only) used as the schedule: reported, must be rejected
  //     whenever it leaves a same-front read (the WAR / vu(2)-only boundary edges it ignores)
  {
    Schedule d = s;
    for (size_t k = 0; k < d.tasks.size(); ++k) d.level_of[k] = f.level[uz(d.tasks[k])] - 1;
    const int32_t nlev = f.nfront();
    d.level_ptr.assign(uz(nlev) + 1, 0);
    for (int32_t l : d.level_of) ++d.level_ptr[uz(l) + 1];
    for (size_t l = 0; l < uz(nlev); ++l) d.level_ptr[l + 1] += d.level_ptr[l];
    std::vector<int32_t> fill(d.level_ptr.begin(), d.level_ptr.end() - 1);
    for (size_t k = 0; k < d.level_of.size(); ++k) d.level_tasks[uz(fill[uz(d.level_of[k])]++)] = static_cast<int32_t>(k);
    const int64_t sf = same_front_reads(m, in, f);
    const ScheduleCheck r = check_schedule(m, in, d, 8, 13u);
    CHECK(r.ok == (sf == 0));
    std::printf("  SWAN graph fronts as schedule: same_front_reads=%lld ok=%d\n", static_cast<long long>(sf), r.ok);
  }
  // M4: malformed inputs fail closed
  {
    SweepInput bad = in;
    bad.order.back() = bad.order.front();
    Schedule d;
    CHECK(!build_schedule(m, bad, &d, &err));
    SweepInput badm = in;
    badm.cell_in_sweep.assign(3, 1);
    CHECK(!build_schedule(m, badm, &d, &err));
  }
}

void unit() {
  Mesh m;
  m.nverts = 4;
  m.ncells = 2;
  m.x = {0.f, 1.f, 1.f, 0.f};
  m.y = {0.f, 0.f, 1.f, 1.f};
  m.cellv = {0, 1, 2, 0, 2, 3};
  std::string err;
  CHECK(finalize_mesh(&m, &err));
  int32_t a = -1, b = -1;
  CHECK(upwave_pair(m, 0, 0, &a, &b) && a == 1 && b == 2);  // l=1: vu = v(2), v(3)
  CHECK(upwave_pair(m, 0, 1, &a, &b) && a == 2 && b == 0);  // l=2: vu = v(3), v(1)
  CHECK(upwave_pair(m, 0, 2, &a, &b) && a == 0 && b == 1);  // l=3: vu = v(1), v(2)
  CHECK(!upwave_pair(m, 0, 3, &a, &b));
  CHECK(m.vcell_ptr == (std::vector<int32_t>{0, 2, 3, 5, 6}));
  // order 0,1,2,3: vertex 2 reads 0,1 (cell 0) and 3,0 (cell 1) — 1 RAW from 0, 1 RAW from 1, WAR to 3
  SweepInput in;
  in.order = {0, 1, 2, 3};
  Schedule s;
  CHECK(build_schedule(m, in, &s, &err));
  CHECK(s.raw_edges + s.war_edges == 10);  // 0:{1,2,3} 1:{2,0} 2:{0,1,3} 3:{0,2}
  CHECK(s.nlevels() == 4);                 // 0-2-3 chain plus 0-1-2: fully serial
  CHECK(check_schedule(m, in, s, 4, 1u).ok);
  // cell 1 outside the sweep at vertex 2 (CSR entry 4): 2 no longer reads 3; 3 still reads 2 (same edge)
  SweepInput mk = in;
  mk.cell_in_sweep.assign(m.vcell.size(), 1);
  mk.cell_in_sweep[4] = 0;
  Schedule sm;
  CHECK(build_schedule(m, mk, &sm, &err));
  CHECK(sm.raw_edges + sm.war_edges == 9);
  CHECK(sm.dag.edges() == s.dag.edges());
  CHECK(check_schedule(m, mk, sm, 4, 2u).ok);
  // malformed meshes are refused
  Mesh d = m;
  d.vcell_ptr.clear();
  d.vcell.clear();
  d.cellv = {0, 1, 1, 0, 2, 3};
  CHECK(!finalize_mesh(&d, &err));
  Mesh o = m;
  o.vcell_ptr.clear();
  o.vcell.clear();
  o.cellv = {0, 1, 4, 0, 2, 3};
  CHECK(!finalize_mesh(&o, &err));
  Mesh lone = m;
  lone.vcell_ptr.clear();
  lone.vcell.clear();
  lone.nverts = 5;
  lone.x.push_back(2.f);
  lone.y.push_back(2.f);
  CHECK(!finalize_mesh(&lone, &err));  // vertex without a cell
}

}  // namespace

int main(int argc, char** argv) {
  unit();
  Totals tot;
  const float asort = asort_of(25.0f);  // the fixtures' boundary direction (BOUNDSPEC ... PAR 1.2 9.0 15. 25.)
  {
    Mesh m = lattice(8, 6, 1000.f, 750.f);
    std::string err;
    CHECK(finalize_mesh(&m, &err));
    prove_mesh("lattice 8x6", m, 3, asort, 1u, &tot);
    prove_mesh("lattice 8x6", m, 4, asort_of(-140.0f), 2u, &tot);
    mutants(m, asort);
  }
  {
    Mesh m = lattice(24, 16, 3000.f, 2000.f);
    std::string err;
    CHECK(finalize_mesh(&m, &err));
    prove_mesh("lattice 24x16", m, 3, asort, 3u, &tot);
    mutants(m, asort_of(200.0f));
  }
  // committed fixture meshes: tests/cases/m4_unstruct_<case>/m4_unstruct_<case>.{node,ele}
  for (int a = 1; a < argc; ++a) {
    std::string dir = argv[a];
    while (!dir.empty() && dir.back() == '/') dir.pop_back();
    const std::string base = dir.substr(dir.find_last_of('/') + 1);
    Mesh m;
    std::vector<int32_t> marker;
    std::string err;
    const bool ok = read_triangle(dir + "/" + base + ".node", dir + "/" + base + ".ele", &m, &marker, &err);
    CHECK(ok);
    if (!ok) {
      std::printf("%s: %s\n", base.c_str(), err.c_str());
      continue;
    }
    int32_t west = 0;
    for (int32_t k : marker) west += k == 2 ? 1 : 0;
    CHECK(west > 0);  // BOUNDSPEC SIDE 2 exists
    const int32_t nsweep = base.find("prop") != std::string::npos ? 4 : 3;  // swanmain.ftn:4024-4029
    prove_mesh(base.c_str(), m, nsweep, asort, 17u + static_cast<uint32_t>(a), &tot);
    mutants(m, asort);
  }
  std::printf("totals: sweeps %lld tasks %lld reads %lld levels %lld swan_same_front_reads %lld\n",
              static_cast<long long>(tot.sweeps), static_cast<long long>(tot.tasks), static_cast<long long>(tot.reads),
              static_cast<long long>(tot.levels), static_cast<long long>(tot.same_front));
  return t::finish("test_unstruct_dag");
}
