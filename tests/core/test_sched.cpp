// Schedule + conflict checker tests (lane m0-core deliverable 4). Includes deliberately wrong
// schedules that the checker must reject, and an execution test that shows a rejected schedule
// really changes results while an accepted one cannot.
#include <algorithm>
#include <cstdint>
#include <random>
#include <sstream>
#include <vector>

#include "check.h"
#include "sched/sched.h"

using namespace swg::sched;

namespace {

struct Grid {
  StructGrid g;
  std::vector<int32_t> kgrpnt;
};

// KGRPNT like SWAN builds it: excluded points share index 1, the others are numbered from 2.
Grid make_grid(int32_t mxc, int32_t myc, bool repeating, bool oned, double dry_fraction, uint32_t seed) {
  Grid r;
  std::mt19937 rng(seed);
  std::uniform_real_distribution<double> u(0.0, 1.0);
  r.kgrpnt.assign(static_cast<size_t>(mxc) * static_cast<size_t>(myc), 1);
  int32_t next = 2;
  for (auto& k : r.kgrpnt)
    if (u(rng) >= dry_fraction) k = next++;
  r.g.mxc = mxc;
  r.g.myc = myc;
  r.g.mcgrd = next - 1;
  r.g.repeating_x = repeating;
  r.g.oned = oned;
  r.g.kgrpnt = r.kgrpnt.data();
  return r;
}

uint64_t mix(uint64_t a, uint64_t b) {
  a ^= b + 0x9E3779B97F4A7C15ull + (a << 6) + (a >> 2);
  return a * 0xBF58476D1CE4E5B9ull;
}

// Toy Gauss–Seidel: a task replaces its point value by a hash of everything the stencil model reads.
// Executes the tasks in the given order and returns the final state.
std::vector<uint64_t> execute(const StructGrid& g, const SweepBounds& b, const Visitation& v,
                              const StencilModel& m, const std::vector<int32_t>& order) {
  std::vector<uint64_t> state(static_cast<size_t>(g.mcgrd) + 1);
  for (size_t k = 0; k < state.size(); ++k) state[k] = mix(k, 12345);
  const std::vector<Access> trace = structural_accesses(g, b, v, m);
  std::vector<size_t> first(v.tasks.size() + 1, 0);
  for (const Access& a : trace) ++first[static_cast<size_t>(a.task) + 1];
  for (size_t t = 0; t < v.tasks.size(); ++t) first[t + 1] += first[t];
  for (int32_t t : order) {
    const size_t ti = static_cast<size_t>(t);
    uint64_t h = state[static_cast<size_t>(v.tasks[ti].k)];
    for (size_t i = first[ti]; i < first[ti + 1]; ++i)
      if (trace[i].mode == kRead) h = mix(h, state[static_cast<size_t>(trace[i].point)]);
    state[static_cast<size_t>(v.tasks[ti].k)] = h;
  }
  return state;
}

std::vector<int32_t> serial_order(size_t n) {
  std::vector<int32_t> o(n);
  for (size_t i = 0; i < n; ++i) o[i] = static_cast<int32_t>(i);
  return o;
}

// legal level order with every level internally permuted
std::vector<int32_t> shuffled_level_order(const Schedule& s, uint32_t seed) {
  std::vector<int32_t> o(s.order);
  std::mt19937 rng(seed);
  for (int32_t l = 0; l < s.nlevels(); ++l)
    std::shuffle(o.begin() + s.level_ptr[static_cast<size_t>(l)], o.begin() + s.level_ptr[static_cast<size_t>(l) + 1], rng);
  return o;
}

void test_visitation_order() {
  // 4 x 3 wet grid, sweep 3 (KSX = KSY = +1): DO IY = 2,1,-1 ; DO IX = 3,1,-1
  Grid gr = make_grid(4, 3, false, false, 0.0, 1);
  const SweepBounds b = serial_sweep_bounds(4, 3, false, false, 3);
  CHECK(b.ix1 == 3 && b.ix2 == 1 && b.iy1 == 2 && b.iy2 == 1 && b.ksx == 1 && b.ksy == 1 && b.iystep == 1);
  const Visitation v = serial_visitation(gr.g, b);
  const int32_t expect[6][2] = {{3, 2}, {2, 2}, {1, 2}, {3, 1}, {2, 1}, {1, 1}};
  CHECK(v.tasks.size() == 6 && v.visits == 6 && v.slot1_visits == 0);
  for (size_t i = 0; i < v.tasks.size() && i < 6; ++i)
    CHECK(v.tasks[i].ix == expect[i][0] && v.tasks[i].iy == expect[i][1] && v.tasks[i].rank == static_cast<int32_t>(i));
  // sweep 1 never visits column 1 / row 1 on a non-repeating grid, a repeating grid visits column 1
  const SweepBounds b1 = serial_sweep_bounds(4, 3, false, false, 1);
  CHECK(b1.ix1 == 2 && b1.ix2 == 4 && b1.iy1 == 2 && b1.iy2 == 3);
  CHECK(serial_visitation(gr.g, b1).tasks.size() == 6);
  const SweepBounds b1r = serial_sweep_bounds(4, 3, true, false, 1);
  CHECK(b1r.ix1 == 1 && serial_visitation(gr.g, b1r).tasks.size() == 8);
  const SweepBounds b2r = serial_sweep_bounds(4, 3, true, false, 2);
  CHECK(b2r.ix1 == 4 && b2r.ix2 == 1);
  // 1-D: one row, KSY = 0, every sweep is a chain along x
  const SweepBounds b1d = serial_sweep_bounds(5, 1, false, true, 4);
  CHECK(b1d.iy1 == 1 && b1d.iy2 == 1 && b1d.ksy == 0 && b1d.iystep == 1 && b1d.ix1 == 2 && b1d.ix2 == 5);
}

void test_slot1_dropped() {
  Grid gr = make_grid(9, 7, false, false, 0.3, 7);
  for (int32_t sweep = 1; sweep <= 4; ++sweep) {
    const SweepBounds b = serial_sweep_bounds(9, 7, false, false, sweep);
    const Visitation v = serial_visitation(gr.g, b);
    CHECK(v.visits == 8 * 6);
    CHECK(v.slot1_visits > 0);
    CHECK(static_cast<int64_t>(v.tasks.size()) + v.slot1_visits == v.visits);
    for (const Task& t : v.tasks) CHECK(t.k > 1);
    for (size_t i = 1; i < v.tasks.size(); ++i) CHECK(v.tasks[i].rank > v.tasks[i - 1].rank);
    // slot 1 is immutable: it never appears as a conflict location
    StencilModel m;
    m.upwind_depth = 3;
    m.axial_downwind = true;
    for (const Access& a : structural_accesses(gr.g, b, v, m)) CHECK(a.point > 1);
  }
}

void test_schedules_prove(int32_t mxc, int32_t myc, bool repeating, bool oned, double dry, uint32_t seed) {
  Grid gr = make_grid(mxc, myc, repeating, oned, dry, seed);
  for (int32_t sweep = 1; sweep <= 4; ++sweep) {
    const SweepBounds b = serial_sweep_bounds(mxc, myc, repeating, oned, sweep);
    const Visitation v = serial_visitation(gr.g, b);
    const int32_t n = static_cast<int32_t>(v.tasks.size());
    for (int32_t depth = 1; depth <= 3; ++depth)
      for (int down = 0; down < 2; ++down) {
        StencilModel m;
        m.upwind_depth = depth;
        m.axial_downwind = down != 0;
        const std::vector<Conflict> conf = derive_conflicts(structural_accesses(gr.g, b, v, m));
        const Schedule s = levels_structured(b, v);
        const CheckResult rs = check_schedule(s, n, conf);
        CHECK(rs.ok);
        if (!rs.ok) std::printf("  structured rejected: %s (grid %dx%d rep=%d 1d=%d sweep %d depth %d down %d)\n",
                                rs.first_violation.c_str(), mxc, myc, repeating, oned, sweep, depth, down);
        CHECK(rs.edges_checked == static_cast<int64_t>(conf.size()));
        const Schedule gsch = levels_from_conflicts(n, conf);
        CHECK(check_schedule(gsch, n, conf).ok);
        CHECK(gsch.nlevels() <= s.nlevels());  // the generic rule is the tightest legal levelling
        // execution: serial rank order == any legal order within levels, for both schedules
        const std::vector<uint64_t> ref = execute(gr.g, b, v, m, serial_order(v.tasks.size()));
        CHECK(execute(gr.g, b, v, m, shuffled_level_order(s, seed + 11)) == ref);
        CHECK(execute(gr.g, b, v, m, shuffled_level_order(gsch, seed + 13)) == ref);
      }
  }
}

void test_full_rectangle_matches_generic() {
  // fully wet, non-repeating, first order: the generic levels ARE the anti-diagonals
  Grid gr = make_grid(11, 8, false, false, 0.0, 3);
  for (int32_t sweep = 1; sweep <= 4; ++sweep) {
    const SweepBounds b = serial_sweep_bounds(11, 8, false, false, sweep);
    const Visitation v = serial_visitation(gr.g, b);
    StencilModel m;
    const std::vector<Conflict> conf = derive_conflicts(structural_accesses(gr.g, b, v, m));
    const Schedule s = levels_structured(b, v), gsch = levels_from_conflicts(static_cast<int32_t>(v.tasks.size()), conf);
    CHECK(s.level_of == gsch.level_of);
    CHECK(s.nlevels() == 10 + 7 - 1);
    CHECK(s.max_width() == 7);
  }
}

void test_wrong_schedules_rejected() {
  Grid gr = make_grid(12, 9, false, false, 0.1, 21);
  const SweepBounds b = serial_sweep_bounds(12, 9, false, false, 1);
  const Visitation v = serial_visitation(gr.g, b);
  const int32_t n = static_cast<int32_t>(v.tasks.size());
  StencilModel m;
  const std::vector<Conflict> conf = derive_conflicts(structural_accesses(gr.g, b, v, m));
  const Schedule good = levels_structured(b, v);
  CHECK(check_schedule(good, n, conf).ok);

  // (a) two neighbouring anti-diagonals merged into one level
  std::vector<int32_t> merged(good.level_of);
  for (auto& l : merged) l /= 2;
  const CheckResult ra = check_schedule(schedule_from_levels(merged), n, conf);
  CHECK(!ra.ok && ra.violations > 0);
  CHECK(ra.first_violation.find("do not increase") != std::string::npos);
  // ...and it really is wrong: some legal-looking order of that schedule changes the result
  const std::vector<uint64_t> ref = execute(gr.g, b, v, m, serial_order(v.tasks.size()));
  bool differs = false;
  for (uint32_t seed = 0; seed < 8 && !differs; ++seed)
    differs = execute(gr.g, b, v, m, shuffled_level_order(schedule_from_levels(merged), seed)) != ref;
  CHECK(differs);

  // (b) one task moved one level up (a single missing edge)
  std::vector<int32_t> moved(good.level_of);
  size_t victim = 0;
  for (size_t t = 0; t < moved.size(); ++t)
    if (moved[t] > 0) { victim = t; break; }
  moved[victim] -= 1;
  CHECK(!check_schedule(schedule_from_levels(moved), n, conf).ok);

  // (c) a task scheduled twice / a task never scheduled
  Schedule dup = good;
  dup.order[1] = dup.order[0];
  const CheckResult rc = check_schedule(dup, n, conf);
  CHECK(!rc.ok);
  CHECK(rc.first_violation.find("more than once") != std::string::npos || rc.first_violation.find("level_of") != std::string::npos);
  Schedule shortened = good;
  shortened.order.pop_back();
  CHECK(!check_schedule(shortened, n, conf).ok);

  // (d) an edge against serial rank is malformed input, not a schedule
  std::vector<Conflict> backwards(conf);
  backwards.push_back({5, 2, kRAW, 0, 3});
  const CheckResult rd = check_schedule(good, n, backwards);
  CHECK(!rd.ok && rd.first_violation.find("serial rank") != std::string::npos);
}

void test_repeating_seam() {
  // repeating grid: the first target of a row reads the wrapped tail with its pre-update value
  // (WAR edge first -> last of the row). Anti-diagonals from the sweep start satisfy it; levels
  // measured from the wrong x end ("reversed wrapped ordering") do not.
  Grid gr = make_grid(10, 6, true, false, 0.0, 5);
  for (int32_t sweep = 1; sweep <= 4; ++sweep) {
    const SweepBounds b = serial_sweep_bounds(10, 6, true, false, sweep);
    const Visitation v = serial_visitation(gr.g, b);
    const int32_t n = static_cast<int32_t>(v.tasks.size());
    StencilModel m;
    m.upwind_depth = 2;
    const std::vector<Conflict> conf = derive_conflicts(structural_accesses(gr.g, b, v, m));
    bool has_war = false;
    for (const Conflict& c : conf) has_war = has_war || c.kind == kWAR;
    CHECK(has_war);
    CHECK(check_schedule(levels_structured(b, v), n, conf).ok);
    std::vector<int32_t> reversed(v.tasks.size());
    for (size_t t = 0; t < v.tasks.size(); ++t) {
      const int32_t dx = v.tasks[t].ix - b.ix2, dy = v.tasks[t].iy - b.iy1;
      reversed[t] = (dx < 0 ? -dx : dx) + (dy < 0 ? -dy : dy);
    }
    const CheckResult r = check_schedule(schedule_from_levels(reversed), n, conf);
    CHECK(!r.ok);
  }
}

void test_same_level_mutant() {
  // MUTANT stencil: a task that reads a point of its own anti-diagonal. The structured schedule must
  // be rejected for that conflict set, executing it must change bytes, and the generic builder must
  // still produce a (deeper) schedule that is correct.
  Grid gr = make_grid(12, 9, false, false, 0.0, 9);
  const SweepBounds b = serial_sweep_bounds(12, 9, false, false, 2);
  const Visitation v = serial_visitation(gr.g, b);
  const int32_t n = static_cast<int32_t>(v.tasks.size());
  StencilModel m;
  m.same_level_diagonal = true;
  const std::vector<Conflict> conf = derive_conflicts(structural_accesses(gr.g, b, v, m));
  const Schedule s = levels_structured(b, v);
  const CheckResult r = check_schedule(s, n, conf);
  CHECK(!r.ok);
  CHECK(r.first_violation.find("WAR") != std::string::npos);
  const std::vector<uint64_t> ref = execute(gr.g, b, v, m, serial_order(v.tasks.size()));
  bool differs = false;
  for (uint32_t seed = 0; seed < 8 && !differs; ++seed) differs = execute(gr.g, b, v, m, shuffled_level_order(s, seed)) != ref;
  CHECK(differs);
  const Schedule gsch = levels_from_conflicts(n, conf);
  CHECK(check_schedule(gsch, n, conf).ok);
  CHECK(gsch.nlevels() > s.nlevels());
  for (uint32_t seed = 0; seed < 4; ++seed) CHECK(execute(gr.g, b, v, m, shuffled_level_order(gsch, seed)) == ref);
}

void test_oned_chain() {
  Grid gr = make_grid(17, 1, false, true, 0.0, 2);
  for (int32_t sweep = 1; sweep <= 4; ++sweep) {
    const SweepBounds b = serial_sweep_bounds(17, 1, false, true, sweep);
    const Visitation v = serial_visitation(gr.g, b);
    CHECK(v.tasks.size() == 16);
    StencilModel m;
    m.upwind_depth = 2;
    const std::vector<Conflict> conf = derive_conflicts(structural_accesses(gr.g, b, v, m));
    const Schedule s = levels_structured(b, v);
    CHECK(s.nlevels() == 16 && s.max_width() == 1);
    CHECK(check_schedule(s, 16, conf).ok);
    // the virtual transverse point aliases the own point: no edge may name a task with itself
    for (const Conflict& c : conf) CHECK(c.from != c.to);
  }
}

void test_conflict_file() {
  Grid gr = make_grid(6, 5, true, false, 0.2, 4);
  const SweepBounds b = serial_sweep_bounds(6, 5, true, false, 4);
  const Visitation v = serial_visitation(gr.g, b);
  StencilModel m;
  const std::vector<Conflict> conf = derive_conflicts(structural_accesses(gr.g, b, v, m));
  std::stringstream ss;
  write_conflicts(ss, 4, v.tasks, conf);
  ConflictFile f;
  std::string err;
  CHECK(read_conflicts(ss, &f, &err));
  CHECK(f.sweep == 4 && f.tasks.size() == v.tasks.size() && f.conflicts.size() == conf.size());
  bool same = f.conflicts.size() == conf.size();
  for (size_t i = 0; same && i < conf.size(); ++i)
    same = f.conflicts[i].from == conf[i].from && f.conflicts[i].to == conf[i].to && f.conflicts[i].kind == conf[i].kind &&
           f.conflicts[i].point == conf[i].point;
  CHECK(same);
  CHECK(check_schedule(levels_structured(b, v), static_cast<int32_t>(f.tasks.size()), f.conflicts).ok);
  // malformed inputs are refused
  const char* bad[] = {"", "swg-conflicts 2\nend\n", "swg-conflicts 3\nsweep 1 ntasks 0\nend\n", "swg-conflicts 1\nsweep 1 ntasks 1\ntask 0 2 2 5\n",
                       "swg-conflicts 1\nsweep 1 ntasks 2\ntask 0 2 2 5\nend\n",
                       "swg-conflicts 1\nsweep 1 ntasks 1\ntask 0 2 2 5\nedge 0 0 XXX 0 5\nend\n",
                       "swg-conflicts 1\nsweep 1 ntasks 1\ntask 0 2 2 1\nend\n",
                       "swg-conflicts 1\nsweep 9 ntasks 0\nend\n"};
  for (const char* text : bad) {
    std::stringstream in(text);
    ConflictFile g;
    CHECK(!read_conflicts(in, &g, &err));
  }
}

// swg-conflicts 2 (interface with the access audit, manager decision 2026-12-05T03:52Z)
bool parse(const std::string& text, ConflictFile* f, std::string* err = nullptr) {
  std::stringstream in(text);
  std::string e;
  const bool ok = read_conflicts(in, f, &e);
  if (err) *err = e;
  return ok;
}

const Slot1Proof Z{true, 26}, NZ{false, 26};  // slot 1 proven +0 (AC2 and COMPDA column 26 = JHS) / not proven

void test_conflicts_v2() {
  // four tasks of sweep 1 on a 2x2 block: serial rank (2,2) (3,2) (2,3) (3,3) → anti-diagonal levels 0 1 1 2;
  // six visits: ranks 3 and 6 are visits of the permanent-dry slot 1
  const std::string head = "swg-conflicts 2\n# comment\niter 2\nsweep 1 ntasks 4 nvisits 6\n"
                           "task 0 2 2 5 1\ntask 1 3 2 6 2\ntask 2 2 3 8 4\ntask 3 3 3 9 5\n"
                           "dry 3 4 2\ndry 6 4 3\n"
                           "state 7 static __m_x_MOD_tmp\nstate 9 heap SWCOMP@swancom1.f:1204\n"
                           "edge 0 1 RAW 0 5 1 32 1ff\nedge 0 2 RAW -1 5\nedge 1 3 RAW 3 6 0 0 1\n";
  const Schedule diag = schedule_from_levels({0, 1, 1, 2});
  ConflictFile f;
  std::string err;
  CHECK(parse(head + "sedge 1 2 WAW 7 scratch\nsedge 0 1 WAR* 9 scratch\ndedge 3 6 WAW -1\nend\n", &f, &err));
  CHECK(f.version == 2 && f.iter == 2 && f.sweep == 1 && f.nvisits == 6 && f.tasks.size() == 4 && f.dry.size() == 2);
  CHECK(f.visit_rank == std::vector<int32_t>({1, 2, 4, 5}));
  CHECK(f.conflicts.size() == 3 && f.bins.size() == 3 && f.bins[0].present && f.bins[0].is_lo == 1 && f.bins[0].is_hi == 32 &&
        f.bins[0].dirmask == 0x1ffull && !f.bins[1].present && f.conflicts[1].array == -1 && f.bins[2].present && f.bins[2].is_hi == 0);
  CHECK(f.states.size() == 2 && f.state_edges.size() == 2 && f.state_edges[0].state == 0 && f.state_edges[1].state == 1 &&
        f.state_edges[1].kind == kWAR && !f.state_edges[0].flow && f.dry_edges.size() == 1);
  ConflictCheck r = check_conflict_file(diag, f, Z);
  CHECK(r.ok && r.task_edges == 3 && r.scratch_edges == 2 && r.flow_edges == 0 && r.shared_state_edges == 0 && r.shared_states == 0 &&
        r.dry_edges_discharged == 1);
  CHECK(constraining_edges(f).size() == 3);
  // slot-1 edges are discharged only by the verified +0 of slot 1
  r = check_conflict_file(diag, f, NZ);
  CHECK(!r.ok && r.violations == 1 && r.first_violation.find("not proven +0") != std::string::npos);

  // MUTANT: a real flow between two tasks of one anti-diagonal must reject the structured schedule,
  // and the generic builder over the constraining edges must give a schedule that passes
  CHECK(parse(head + "sedge 1 2 RAW 7 flow\nend\n", &f, &err));
  r = check_conflict_file(diag, f, Z);
  CHECK(!r.ok && r.flow_edges == 1 && r.shared_states == 1 && r.first_violation.find("do not increase") != std::string::npos &&
        r.first_violation.find("__m_x_MOD_tmp") != std::string::npos);
  const std::vector<Conflict> ce = constraining_edges(f);
  CHECK(ce.size() == 4 && ce[3].array == -2);
  const Schedule gen = levels_from_conflicts(4, ce);
  CHECK(gen.nlevels() == 3 && gen.level_of == std::vector<int32_t>({0, 1, 2, 2}) && check_conflict_file(gen, f, Z).ok);
  // the same edge labelled scratch (WAW) is task-local and leaves the anti-diagonal schedule valid
  CHECK(parse(head + "sedge 1 2 WAW 7 scratch\nend\n", &f, &err) && check_conflict_file(diag, f, Z).ok);
  // a state with one flow edge is shared: its "scratch" edges constrain too (concurrent writers would race)
  CHECK(parse(head + "sedge 0 1 RAW 7 flow\nsedge 1 2 WAW 7 scratch\nend\n", &f, &err));
  r = check_conflict_file(diag, f, Z);
  CHECK(!r.ok && r.flow_edges == 1 && r.shared_state_edges == 1 && r.scratch_edges == 0 && r.violations == 1 &&
        r.first_violation.find("WAW edge 1 -> 2 on shared state 7") != std::string::npos);
  // ... while a flow that follows the levels passes
  CHECK(parse(head + "sedge 0 1 RAW 7 flow\nsedge 1 3 WAW 7 scratch\nend\n", &f, &err) && check_conflict_file(diag, f, Z).ok);
  // reading another task's value can never be scratch
  CHECK(parse(head + "sedge 0 3 RAW 9 scratch\nend\n", &f, &err));
  r = check_conflict_file(diag, f, Z);
  CHECK(!r.ok && r.first_violation.find("cannot be labelled scratch") != std::string::npos);
  // slot 1: a slot-1 visit writes and a task reads → discharged; a task that writes slot 1 → violation
  CHECK(parse(head + "dedge 3 4 RAW -1\ndedge 1 3 WAR 26\nend\n", &f, &err));
  r = check_conflict_file(diag, f, Z);
  CHECK(r.ok && r.dry_edges_discharged == 2);
  for (const char* d : {"dedge 2 3 RAW -1\n", "dedge 3 4 WAR -1\n", "dedge 2 3 WAW -1\n", "dedge 1 2 RAW -1\n"}) {
    CHECK(parse(head + d + "end\n", &f, &err));
    r = check_conflict_file(diag, f, Z);
    CHECK(!r.ok && r.first_violation.find("a task writes the permanent-dry slot 1") != std::string::npos);
  }
  // a version-1 body is a valid version-2 body and means the same
  const std::string body = "sweep 1 ntasks 2\ntask 0 2 2 5\ntask 1 3 2 6\nedge 0 1 RAW 0 5\nend\n";
  ConflictFile f1, f2;
  CHECK(parse("swg-conflicts 1\n" + body, &f1) && parse("swg-conflicts 2\n" + body, &f2));
  CHECK(f1.version == 1 && f2.version == 2 && f1.tasks.size() == f2.tasks.size() && f1.conflicts.size() == f2.conflicts.size() &&
        f1.visit_rank.empty() && f2.visit_rank.empty() && f1.nvisits == -1 && f2.iter == 0 && f2.bins.size() == 1 && !f2.bins[0].present);
  // mesh task (ix = vertex, iy = 0, k = vertex)
  CHECK(parse("swg-conflicts 2\nsweep 1 ntasks 2\ntask 0 17 0 17 1\ntask 1 23 0 23 2\nedge 0 1 RAW 0 17\nend\n", &f, &err) && f.tasks[1].iy == 0);
  // refused: version-2 records under a version-1 header, and malformed version-2 files
  const std::string v1 = "swg-conflicts 1\nsweep 1 ntasks 2\ntask 0 2 2 5\ntask 1 3 2 6\n";
  const std::string v2 = "swg-conflicts 2\nsweep 1 ntasks 2 nvisits 3\ntask 0 2 2 5 1\ntask 1 3 2 6 2\ndry 3 4 2\nstate 1 static a\n";
  const std::string bad[] = {
      v1 + "dry 3 4 2\nend\n", v1 + "state 1 static a\nend\n", v1 + "sedge 0 1 WAW 1 scratch\nend\n", v1 + "dedge 1 2 WAW 0\nend\n",
      v1 + "edge 0 1 RAW 0 5 1 32 ff\nend\n", v1 + "edge 0 1 WAR* 0 5\nend\n", v1 + "edge 0 1 RAW -1 5\nend\n",
      "swg-conflicts 1\niter 1\nsweep 1 ntasks 0\nend\n", "swg-conflicts 1\nsweep 1 ntasks 0 nvisits 4\nend\n",
      "swg-conflicts 1\nsweep 1 ntasks 1\ntask 0 2 2 5 1\nend\n",
      v2 + "sedge 0 1 WAW 2 scratch\nend\n",                          // undeclared state
      v2 + "sedge 0 1 WAW 1 private\nend\n",                          // unknown label
      v2 + "state 1 heap b\nend\n",                                   // state id twice
      v2 + "state 2 stack b\nend\n",                                  // unknown storage
      v2 + "dedge 3 9 WAW 0\nend\n",                                  // endpoint is no declared visit
      v2 + "dry 3 5 2\nend\n",                                        // dry rank twice
      v2 + "dry 2 5 2\nend\n",                                        // rank is a task and a dry visit
      v2 + "dry 4 5 2\nend\n",                                        // beyond nvisits
      v2 + "edge 0 1 RAW 0 5 1 32\nend\n", v2 + "edge 0 1 RAW 0 5 3 2 ff\nend\n", v2 + "edge 0 1 RAW 0 5 1 2 xyz\nend\n",
      v2 + "edge 0 1 RAW -2 5\nend\n", v2 + "iter 2\nend\n",
      "swg-conflicts 2\nsweep 1 ntasks 2\ntask 0 2 2 5 1\ntask 1 3 2 6\nend\n",   // ranks on some tasks only
      "swg-conflicts 2\nsweep 1 ntasks 2\ntask 0 2 2 5 2\ntask 1 3 2 6 1\nend\n", // ranks not increasing
      "swg-conflicts 2\nsweep 1 ntasks 2 nvisits 1\ntask 0 2 2 5\ntask 1 3 2 6\nend\n",
      "swg-conflicts 2\niter 1\niter 2\nsweep 1 ntasks 0\nend\n", "swg-conflicts 2\niter 0\nsweep 1 ntasks 0\nend\n",
      "swg-conflicts 2\nsweep 1 ntasks 0\n"};
  for (const std::string& text : bad) {
    ConflictFile g;
    CHECK(!parse(text, &g, &err) && !err.empty());
  }
  CHECK(parse(v2 + "end\n", &f, &err));  // the common prefix of the refused files is itself valid
}

// Binding of a conflict file to the serial visitation (critic review m0-core-2026-12-05, BLOCKER): the
// ranks that tell tasks from slot-1 visits must be the real ones, the dry records the real slot-1 visits.
void test_conflict_binding() {
  // 4x3 grid, (3,2) and (3,3) excluded. Sweep 1 visits (2,2) (3,2) (4,2) (2,3) (3,3) (4,3) = ranks 1..6:
  // tasks at ranks 1, 3, 4, 6; slot-1 visits at ranks 2 and 5.
  Grid gr;
  gr.kgrpnt = {2, 3, 4, 5, 6, 7, 1, 8, 9, 10, 1, 11};
  gr.g.mxc = 4;
  gr.g.myc = 3;
  gr.g.mcgrd = 11;
  gr.g.kgrpnt = gr.kgrpnt.data();
  const SweepBounds b = serial_sweep_bounds(4, 3, false, false, 1);
  const Visitation v = serial_visitation(gr.g, b);
  CHECK(v.visits == 6 && v.slot1_visits == 2 && v.tasks.size() == 4 && v.tasks[1].rank == 2 && v.tasks[3].rank == 5);
  const Schedule diag = levels_structured(b, v);
  const std::string tasks = "task 0 2 2 7 1\ntask 1 4 2 8 3\ntask 2 2 3 10 4\ntask 3 4 3 11 6\n";
  const std::string head = "swg-conflicts 2\nsweep 1 ntasks 4 nvisits 6\n" + tasks + "dry 2 3 2\ndry 5 3 3\n";
  ConflictFile f;
  std::string err, why;
  CHECK(parse(head + "dedge 2 5 WAW -1\ndedge 2 5 WAW 26\nend\n", &f, &err) && bind_conflict_file(gr.g, b, f, Z, &why));
  ConflictCheck r = check_conflict_file(diag, f, Z);
  CHECK(r.ok && r.dry_edges_discharged == 2);
  // a task (rank 1) writes slot 1 and the slot-1 visit at rank 2 follows: never dischargeable
  CHECK(parse(head + "dedge 1 2 RAW -1\nend\n", &f, &err) && bind_conflict_file(gr.g, b, f, Z, &why));
  r = check_conflict_file(diag, f, Z);
  CHECK(!r.ok && r.first_violation.find("a task writes the permanent-dry slot 1") != std::string::npos);
  // REGRESSION (critic's rank swap): same tasks, coordinates and counts, only the rank labels 1 and 2
  // exchanged. The edge check alone is fooled (it sees a slot-1 visit as the writer) — the binding must
  // refuse the file.
  const std::string swapped = "swg-conflicts 2\nsweep 1 ntasks 4 nvisits 6\ntask 0 2 2 7 2\ntask 1 4 2 8 3\ntask 2 2 3 10 4\ntask 3 4 3 11 6\n"
                              "dry 1 3 2\ndry 5 3 3\ndedge 1 2 RAW -1\nend\n";
  CHECK(parse(swapped, &f, &err));
  CHECK(check_conflict_file(diag, f, Z).ok);  // why the binding is a separate, mandatory proof step
  CHECK(!bind_conflict_file(gr.g, b, f, Z, &why) && why.find("carries visit rank 2, its serial visit rank is 1") != std::string::npos);
  // dry records: wrong coordinates, a task's visit, outside the sweep, incomplete, wrong visit count
  struct Bad {
    std::string text, expect;
  };
  const std::string h0 = "swg-conflicts 2\nsweep 1 ntasks 4 nvisits 6\n" + tasks;
  const std::string unranked = "swg-conflicts 2\nsweep 1 ntasks 4\ntask 0 2 2 7\ntask 1 4 2 8\ntask 2 2 3 10\ntask 3 4 3 11\n";
  const Bad bad[] = {{h0 + "dry 2 4 2\ndry 5 3 3\nend\n", "that visit is at (3,2)"},
                     {h0 + "dry 2 3 3\ndry 5 3 2\nend\n", "that visit is at (3,2)"},
                     {unranked + "dry 3 4 2\ndry 5 3 3\nend\n", "is not a visit of the permanent-dry slot 1"},
                     {unranked + "dry 2 3 2\ndry 9 3 3\nend\n", "is outside the sweep"},
                     {h0 + "dry 2 3 2\nend\n", "lists 1 of the 2 slot-1 visits"},
                     {"swg-conflicts 2\nsweep 1 ntasks 4 nvisits 7\n" + tasks + "dry 2 3 2\ndry 5 3 3\nend\n", "the file has 7 visits, the sweep 6"},
                     {"swg-conflicts 2\nsweep 1 ntasks 4\ntask 0 2 2 7\ntask 1 4 2 8\ntask 2 2 3 10\ntask 3 4 3 12\nend\n", "task 3"}};
  for (const Bad& x : bad) {
    CHECK(parse(x.text, &f, &err));
    why.clear();
    CHECK(!bind_conflict_file(gr.g, b, f, Z, &why) && why.find(x.expect) != std::string::npos);
  }
  // REGRESSION (slot 1 not +0, version 1): the schedule drops the slot-1 visits, so the +0 proof is needed
  // even when the file carries no edge on slot 1 at all
  StencilModel m;
  std::stringstream v1;
  write_conflicts(v1, 1, v.tasks, derive_conflicts(structural_accesses(gr.g, b, v, m)));
  CHECK(read_conflicts(v1, &f, &err) && f.version == 1 && f.dry_edges.empty());
  CHECK(check_conflict_file(diag, f, NZ).ok);  // no dedge: the edge check has nothing to object to
  CHECK(bind_conflict_file(gr.g, b, f, Z, &why));
  CHECK(!bind_conflict_file(gr.g, b, f, NZ, &why) && why.find("drops 2 visits of the permanent-dry slot 1, but slot 1 is not proven +0") != std::string::npos);
  {  // a sweep without slot-1 visits drops nothing and needs no proof
    Grid wet = make_grid(4, 3, false, false, 0.0, 1);
    const Visitation vw = serial_visitation(wet.g, b);
    std::stringstream w1;
    write_conflicts(w1, 1, vw.tasks, derive_conflicts(structural_accesses(wet.g, b, vw, m)));
    ConflictFile fw;
    CHECK(vw.slot1_visits == 0 && read_conflicts(w1, &fw, &err) && bind_conflict_file(wet.g, b, fw, NZ, &why));
  }
  // REGRESSION (unsupported dedge array): the +0 proof covers AC2 and COMPDA(1,JHS), nothing else
  for (const char* d : {"dedge 2 5 WAW 0\n", "dedge 2 5 WAW 25\n", "dedge 2 5 RAW 1\n"}) {
    CHECK(parse(head + d + "end\n", &f, &err) && bind_conflict_file(gr.g, b, f, Z, &why));
    r = check_conflict_file(diag, f, Z);
    CHECK(!r.ok && r.dry_edges_discharged == 0 && r.first_violation.find("covers AC2 (-1) and COMPDA column JHS only") != std::string::npos);
  }
  CHECK(parse(head + "dedge 2 5 WAW 26\nend\n", &f, &err));
  CHECK(check_conflict_file(diag, f, Z).ok && !check_conflict_file(diag, f, Slot1Proof{true, 0}).ok);  // JHS column unknown: not provable
}

}  // namespace

int main() {
  test_conflict_binding();
  test_conflicts_v2();
  test_visitation_order();
  test_slot1_dropped();
  test_full_rectangle_matches_generic();
  const struct { int32_t mxc, myc; bool rep, oned; double dry; } cases[] = {
      {7, 5, false, false, 0.0}, {13, 9, false, false, 0.25}, {9, 6, true, false, 0.0}, {9, 6, true, false, 0.2},
      {4, 4, true, false, 0.0},  {3, 3, true, false, 0.0},    {2, 3, true, false, 0.0}, {24, 1, false, true, 0.0},
      {24, 1, false, true, 0.2}, {8, 1, true, true, 0.0},     {99, 89, false, false, 0.45}};
  uint32_t seed = 100;
  for (const auto& c : cases) test_schedules_prove(c.mxc, c.myc, c.rep, c.oned, c.dry, seed++);
  test_wrong_schedules_rejected();
  test_repeating_seam();
  test_same_level_mutant();
  test_oned_chain();
  test_conflict_file();
  return t::finish("test_sched");
}
