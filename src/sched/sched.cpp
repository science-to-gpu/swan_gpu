#include "sched/sched.h"

#include <algorithm>
#include <istream>
#include <ostream>
#include <sstream>
#include <unordered_map>

namespace swg::sched {
namespace {

// Trip count of the Fortran loop DO I = first, last, step.
int64_t do_trips(int32_t first, int32_t last, int32_t step) {
  if (step == 0) return 0;
  const int64_t n = (static_cast<int64_t>(last) - first + step) / step;
  return n > 0 ? n : 0;
}

int32_t iabs(int32_t v) { return v < 0 ? -v : v; }

}  // namespace

int32_t stencil_point(const StructGrid& g, int32_t ix, int32_t iy) {
  if (ix < 1) {
    if (!g.repeating_x) return 1;
    ix += g.mxc;
  }
  if (ix > g.mxc) {
    if (!g.repeating_x) return 1;
    ix -= g.mxc;
  }
  if (ix < 1 || ix > g.mxc) return 1;  // wrapped more than once (MXC smaller than the stencil reach)
  if (iy < 1 || iy > g.myc) return 1;
  return g.kg(ix, iy);
}

SweepBounds serial_sweep_bounds(int32_t mxc, int32_t myc, bool repeating_x, bool oned, int32_t sweep) {
  SweepBounds b;
  // swancom1.ftn:1741-1815: sweeps 1,4 run x upward (KSX = -1), sweeps 1,2 run y upward (KSY = -1)
  b.ksx = (sweep == 1 || sweep == 4) ? -1 : +1;
  b.ksy = (sweep == 1 || sweep == 2) ? -1 : +1;
  if (b.ksx < 0) {
    b.ix1 = repeating_x ? 1 : 2;
    b.ix2 = mxc;
  } else {
    b.ix1 = repeating_x ? mxc : mxc - 1;
    b.ix2 = 1;
  }
  if (b.ksy < 0) {
    b.iy1 = 2;
    b.iy2 = myc;
  } else {
    b.iy1 = myc - 1;
    b.iy2 = 1;
  }
  b.iystep = b.ksy;
  if (oned) {  // swancom1.ftn:1821-1826
    b.iy1 = 1;
    b.iy2 = 1;
    b.ksy = 0;
    b.iystep = 1;
  }
  return b;
}

Visitation serial_visitation(const StructGrid& g, const SweepBounds& b) {
  Visitation v;
  const int32_t ystep = -b.iystep, xstep = -b.ksx;
  const int64_t ny = do_trips(b.iy1, b.iy2, ystep), nx = do_trips(b.ix1, b.ix2, xstep);
  int32_t rank = 0;
  for (int64_t j = 0; j < ny; ++j) {
    const int32_t iy = b.iy1 + static_cast<int32_t>(j) * ystep;
    for (int64_t i = 0; i < nx; ++i, ++rank) {
      const int32_t ix = b.ix1 + static_cast<int32_t>(i) * xstep;
      ++v.visits;
      const int32_t k = g.kg(ix, iy);
      if (k <= 1) {
        ++v.slot1_visits;
        continue;
      }
      v.tasks.push_back({ix, iy, k, rank});
    }
  }
  return v;
}

std::vector<Access> structural_accesses(const StructGrid& g, const SweepBounds& b, const Visitation& v,
                                        const StencilModel& m) {
  std::vector<Access> trace;
  trace.reserve(v.tasks.size() * static_cast<size_t>(2 * m.upwind_depth + 2));
  for (size_t t = 0; t < v.tasks.size(); ++t) {
    const Task& task = v.tasks[t];
    const int32_t ti = static_cast<int32_t>(t);
    auto read = [&](int32_t ix, int32_t iy) {
      const int32_t k = stencil_point(g, ix, iy);
      if (k <= 1 || k == task.k) return;  // immutable slot 1, or the own point (self alias)
      trace.push_back({ti, kRead, 0, k});
    };
    for (int32_t d = 1; d <= m.upwind_depth; ++d) {
      read(task.ix + d * b.ksx, task.iy);
      read(task.ix, task.iy + d * b.ksy);
    }
    if (m.axial_downwind) {
      read(task.ix - b.ksx, task.iy);
      read(task.ix, task.iy - b.ksy);
    }
    if (m.same_level_diagonal) read(task.ix + b.ksx, task.iy - b.ksy);
    trace.push_back({ti, kWrite, 0, task.k});
  }
  return trace;
}

std::vector<Conflict> derive_conflicts(const std::vector<Access>& trace) {
  struct Loc {
    int32_t last_writer = -1;
    std::vector<int32_t> readers;  // readers since the last write
  };
  std::unordered_map<int64_t, Loc> locs;
  std::vector<Conflict> out;
  for (const Access& a : trace) {
    Loc& l = locs[(static_cast<int64_t>(a.array) << 32) | static_cast<uint32_t>(a.point)];
    if (a.mode & kRead) {
      if (l.last_writer >= 0 && l.last_writer != a.task) out.push_back({l.last_writer, a.task, kRAW, a.array, a.point});
      if (l.readers.empty() || l.readers.back() != a.task) l.readers.push_back(a.task);
    }
    if (a.mode & kWrite) {
      for (int32_t r : l.readers)
        if (r != a.task) out.push_back({r, a.task, kWAR, a.array, a.point});
      if (l.last_writer >= 0 && l.last_writer != a.task) out.push_back({l.last_writer, a.task, kWAW, a.array, a.point});
      l.readers.clear();
      l.last_writer = a.task;
    }
  }
  return out;
}

int32_t Schedule::max_width() const {
  int32_t w = 0;
  for (int32_t l = 0; l < nlevels(); ++l) w = std::max(w, level_ptr[static_cast<size_t>(l) + 1] - level_ptr[static_cast<size_t>(l)]);
  return w;
}

Schedule schedule_from_levels(const std::vector<int32_t>& level_of_in) {
  Schedule s;
  const size_t n = level_of_in.size();
  s.level_of.assign(n, 0);
  if (n == 0) {
    s.level_ptr.assign(1, 0);
    return s;
  }
  // compact the used level values to 0..L-1, keeping their order
  std::vector<int32_t> used(level_of_in);
  std::sort(used.begin(), used.end());
  used.erase(std::unique(used.begin(), used.end()), used.end());
  for (size_t t = 0; t < n; ++t)
    s.level_of[t] = static_cast<int32_t>(std::lower_bound(used.begin(), used.end(), level_of_in[t]) - used.begin());
  const size_t nl = used.size();
  s.level_ptr.assign(nl + 1, 0);
  for (size_t t = 0; t < n; ++t) ++s.level_ptr[static_cast<size_t>(s.level_of[t]) + 1];
  for (size_t l = 0; l < nl; ++l) s.level_ptr[l + 1] += s.level_ptr[l];
  s.order.assign(n, 0);
  std::vector<int32_t> fill(s.level_ptr.begin(), s.level_ptr.end() - 1);
  for (size_t t = 0; t < n; ++t)  // increasing task index = increasing serial rank inside a level
    s.order[static_cast<size_t>(fill[static_cast<size_t>(s.level_of[t])]++)] = static_cast<int32_t>(t);
  return s;
}

Schedule levels_structured(const SweepBounds& b, const Visitation& v) {
  std::vector<int32_t> lev(v.tasks.size());
  for (size_t t = 0; t < v.tasks.size(); ++t)
    lev[t] = iabs(v.tasks[t].ix - b.ix1) + iabs(v.tasks[t].iy - b.iy1);
  return schedule_from_levels(lev);
}

Schedule levels_from_conflicts(int32_t ntasks, const std::vector<Conflict>& conflicts) {
  std::vector<int32_t> lev(static_cast<size_t>(ntasks), 0);
  // edges sorted by target: predecessors (lower rank) are final when a task is reached
  std::vector<Conflict> e(conflicts);
  std::sort(e.begin(), e.end(), [](const Conflict& a, const Conflict& c) { return a.to < c.to; });
  for (const Conflict& c : e) {
    if (c.from < 0 || c.to < 0 || c.from >= ntasks || c.to >= ntasks || c.from >= c.to) continue;  // checker reports these
    const size_t to = static_cast<size_t>(c.to), from = static_cast<size_t>(c.from);
    lev[to] = std::max(lev[to], lev[from] + 1);
  }
  return schedule_from_levels(lev);
}

CheckResult check_schedule(const Schedule& s, int32_t ntasks, const std::vector<Conflict>& conflicts) {
  CheckResult r;
  auto violate = [&](const std::string& why) {
    if (r.violations++ == 0) r.first_violation = why;
  };
  const size_t n = static_cast<size_t>(ntasks < 0 ? 0 : ntasks);
  // (1) partition: every task exactly once, CSR consistent with level_of
  if (ntasks < 0 || s.level_of.size() != n || s.order.size() != n || s.level_ptr.empty() ||
      s.level_ptr.front() != 0 || s.level_ptr.back() != ntasks) {
    violate("schedule arrays do not describe " + std::to_string(ntasks) + " tasks");
    return r;
  }
  std::vector<uint8_t> seen(n, 0);
  for (int32_t l = 0; l < s.nlevels(); ++l) {
    const int32_t b = s.level_ptr[static_cast<size_t>(l)], e = s.level_ptr[static_cast<size_t>(l) + 1];
    if (e < b || b < 0 || e > ntasks) {
      violate("level " + std::to_string(l) + " has an invalid range");
      return r;
    }
    for (int32_t i = b; i < e; ++i) {
      const int32_t t = s.order[static_cast<size_t>(i)];
      if (t < 0 || t >= ntasks) { violate("order holds an invalid task index " + std::to_string(t)); continue; }
      if (seen[static_cast<size_t>(t)]++) violate("task " + std::to_string(t) + " is scheduled more than once");
      if (s.level_of[static_cast<size_t>(t)] != l)
        violate("task " + std::to_string(t) + " is listed in level " + std::to_string(l) + " but level_of says " +
                std::to_string(s.level_of[static_cast<size_t>(t)]));
    }
  }
  for (size_t t = 0; t < n; ++t)
    if (!seen[t]) violate("task " + std::to_string(t) + " is never scheduled");
  // (2),(3) every edge strictly increases the level and follows serial rank
  static const char* const kKind[] = {"?", "RAW", "WAR", "WAW"};
  for (const Conflict& c : conflicts) {
    ++r.edges_checked;
    const char* kind = (c.kind >= kRAW && c.kind <= kWAW) ? kKind[c.kind] : kKind[0];
    const std::string edge = std::string(kind) + " edge " + std::to_string(c.from) + " -> " + std::to_string(c.to) +
                             " on array " + std::to_string(c.array) + " point " + std::to_string(c.point);
    if (c.kind < kRAW || c.kind > kWAW) { violate(edge + ": unknown kind"); continue; }
    if (c.from < 0 || c.to < 0 || c.from >= ntasks || c.to >= ntasks) { violate(edge + ": task index out of range"); continue; }
    if (c.from >= c.to) { violate(edge + ": not oriented by serial rank"); continue; }
    const int32_t lf = s.level_of[static_cast<size_t>(c.from)], lt = s.level_of[static_cast<size_t>(c.to)];
    if (lf >= lt) violate(edge + ": levels " + std::to_string(lf) + " -> " + std::to_string(lt) + " do not increase");
  }
  r.ok = r.violations == 0;
  return r;
}

void write_conflicts(std::ostream& out, int32_t sweep, const std::vector<Task>& tasks,
                     const std::vector<Conflict>& conflicts) {
  static const char* const kKind[] = {"?", "RAW", "WAR", "WAW"};
  out << "swg-conflicts 1\n";
  out << "sweep " << sweep << " ntasks " << tasks.size() << "\n";
  for (size_t t = 0; t < tasks.size(); ++t)
    out << "task " << t << ' ' << tasks[t].ix << ' ' << tasks[t].iy << ' ' << tasks[t].k << "\n";
  for (const Conflict& c : conflicts)
    out << "edge " << c.from << ' ' << c.to << ' ' << kKind[(c.kind >= kRAW && c.kind <= kWAW) ? c.kind : 0] << ' '
        << c.array << ' ' << c.point << "\n";
  out << "end\n";
}

namespace {

int32_t parse_kind(const std::string& kind) {
  return kind == "RAW" ? kRAW : (kind == "WAR" || kind == "WAR*") ? kWAR : kind == "WAW" ? kWAW : 0;
}

std::vector<uint8_t> shared_states(const ConflictFile& f) {
  std::vector<uint8_t> shared(f.states.size(), 0);
  for (const StateEdge& e : f.state_edges)
    if (e.flow && e.state >= 0 && static_cast<size_t>(e.state) < shared.size()) shared[static_cast<size_t>(e.state)] = 1;
  return shared;
}

}  // namespace

bool read_conflicts(std::istream& in, ConflictFile* out, std::string* err) {
  auto fail = [&](int lineno, const std::string& why) {
    if (err) *err = "conflicts line " + std::to_string(lineno) + ": " + why;
    return false;
  };
  *out = ConflictFile();
  std::string line;
  int lineno = 0;
  bool header = false, sized = false, ended = false, any_rank = false, any_bins = false;
  int64_t ntasks = -1;
  std::vector<int32_t> sedge_ids;  // raw state ids of the sedge records, resolved after the last line
  while (std::getline(in, line)) {
    ++lineno;
    if (line.empty() || line[0] == '#') continue;
    if (ended) return fail(lineno, "content after 'end'");
    std::istringstream ls(line);
    std::string word, extra;
    ls >> word;
    const bool v2 = out->version == 2;
    if (!header) {
      int version = 0;
      if (word != "swg-conflicts" || !(ls >> version) || (ls >> extra)) return fail(lineno, "expected 'swg-conflicts <version>'");
      if (version != 1 && version != 2) return fail(lineno, "unsupported swg-conflicts version " + std::to_string(version) + " (this parser reads 1 and 2)");
      out->version = version;
      header = true;
    } else if (word == "iter") {
      if (!v2) return fail(lineno, "record 'iter' needs swg-conflicts 2");
      if (sized || out->iter != 0 || !(ls >> out->iter) || out->iter < 1 || (ls >> extra)) return fail(lineno, "expected one 'iter <n>' before 'sweep'");
    } else if (word == "sweep") {
      std::string key;
      if (sized || !(ls >> out->sweep >> key >> ntasks) || key != "ntasks" || out->sweep < 1 || out->sweep > 4 || ntasks < 0 || ntasks > INT32_MAX)
        return fail(lineno, "expected 'sweep <1..4> ntasks <n>'");
      if (ls >> key) {
        if (!v2 || key != "nvisits" || !(ls >> out->nvisits) || out->nvisits < ntasks || out->nvisits > INT32_MAX || (ls >> extra))
          return fail(lineno, v2 ? "expected 'sweep <1..4> ntasks <n> [nvisits <m>]' with m >= n" : "expected 'sweep <1..4> ntasks <n>'");
      }
      sized = true;
    } else if (word == "task") {
      long long idx = -1;
      Task t;
      if (!sized || !(ls >> idx >> t.ix >> t.iy >> t.k)) return fail(lineno, "malformed task line");
      long long rank = 0;
      const bool has_rank = static_cast<bool>(ls >> rank);
      if (has_rank && (!v2 || rank < 1 || rank > INT32_MAX || (ls >> extra))) return fail(lineno, v2 ? "malformed task rank" : "malformed task line");
      if (!has_rank && !ls.eof()) return fail(lineno, "malformed task line");
      if (idx != static_cast<long long>(out->tasks.size())) return fail(lineno, "task indices must be 0..n-1 in order");
      if (t.k <= 1) return fail(lineno, "task on the permanent-dry slot");
      if (!out->tasks.empty() && has_rank != any_rank) return fail(lineno, "either every task carries a visit rank or none");
      any_rank = has_rank;
      if (has_rank) {
        if (!out->visit_rank.empty() && rank <= out->visit_rank.back()) return fail(lineno, "task visit ranks must increase");
        out->visit_rank.push_back(static_cast<int32_t>(rank));
      }
      t.rank = static_cast<int32_t>(idx);
      out->tasks.push_back(t);
    } else if (word == "edge") {
      Conflict c;
      BinRange br;
      std::string kind, mask;
      if (!sized || !(ls >> c.from >> c.to >> kind >> c.array >> c.point)) return fail(lineno, "malformed edge line");
      if (ls >> br.is_lo) {
        if (!v2 || !(ls >> br.is_hi >> mask) || (ls >> extra) || br.is_lo < 0 || br.is_hi < br.is_lo || mask.empty() || mask.size() > 16 ||
            mask.find_first_not_of("0123456789abcdefABCDEF") != std::string::npos)
          return fail(lineno, v2 ? "malformed bin range '<is_lo> <is_hi> <dirmask_hex>'" : "malformed edge line");
        br.dirmask = std::stoull(mask, nullptr, 16);
        br.present = true;
        any_bins = true;
      } else if (!ls.eof()) {
        return fail(lineno, "malformed edge line");
      }
      c.kind = parse_kind(kind);
      if (c.kind == 0 || (!v2 && kind == "WAR*")) return fail(lineno, "unknown edge kind '" + kind + "'");
      if (c.array < (v2 ? -1 : 0)) return fail(lineno, "invalid array id");
      out->conflicts.push_back(c);
      out->bins.push_back(br);
    } else if (v2 && word == "dry") {
      DryVisit d;
      if (!sized || !(ls >> d.rank >> d.ix >> d.iy) || d.rank < 1 || (ls >> extra)) return fail(lineno, "malformed dry line");
      out->dry.push_back(d);
    } else if (v2 && word == "state") {
      StateDecl d;
      if (!(ls >> d.id >> d.storage >> d.name) || (ls >> extra)) return fail(lineno, "malformed state line");
      if (d.storage != "static" && d.storage != "heap" && d.storage != "local") return fail(lineno, "unknown state storage '" + d.storage + "'");
      for (const StateDecl& o : out->states)
        if (o.id == d.id) return fail(lineno, "state id " + std::to_string(d.id) + " declared twice");
      out->states.push_back(d);
    } else if (v2 && word == "sedge") {
      StateEdge e;
      std::string kind, label;
      int32_t id = 0;
      if (!sized || !(ls >> e.from >> e.to >> kind >> id >> label) || (ls >> extra)) return fail(lineno, "malformed sedge line");
      e.kind = parse_kind(kind);
      if (e.kind == 0) return fail(lineno, "unknown edge kind '" + kind + "'");
      if (label != "scratch" && label != "flow") return fail(lineno, "sedge label must be scratch or flow");
      e.flow = label == "flow";
      out->state_edges.push_back(e);
      sedge_ids.push_back(id);
    } else if (v2 && word == "dedge") {
      DryEdge e;
      std::string kind;
      if (!sized || !(ls >> e.from_rank >> e.to_rank >> kind >> e.array) || (ls >> extra)) return fail(lineno, "malformed dedge line");
      e.kind = parse_kind(kind);
      if (e.kind == 0) return fail(lineno, "unknown edge kind '" + kind + "'");
      out->dry_edges.push_back(e);
    } else if (word == "end") {
      if (ls >> extra) return fail(lineno, "malformed end line");
      ended = true;
    } else if (word == "dry" || word == "state" || word == "sedge" || word == "dedge") {
      return fail(lineno, "record '" + word + "' needs swg-conflicts 2");
    } else {
      return fail(lineno, "unknown record '" + word + "'");
    }
  }
  if (!header) return fail(lineno, "empty conflict file");
  if (!ended) return fail(lineno, "missing 'end' (truncated file)");
  if (!sized) return fail(lineno, "missing 'sweep' line");
  if (static_cast<int64_t>(out->tasks.size()) != ntasks) return fail(lineno, "task count does not match the header");
  if (!any_bins) out->bins.assign(out->conflicts.size(), BinRange());
  // version-2 cross checks (all vacuous for a version-1 file)
  const int64_t limit = out->nvisits >= 0 ? out->nvisits : INT32_MAX;
  if (!out->visit_rank.empty() && out->visit_rank.back() > limit) return fail(lineno, "task visit rank beyond nvisits");
  std::vector<int32_t> dry_ranks;
  dry_ranks.reserve(out->dry.size());
  for (const DryVisit& d : out->dry) dry_ranks.push_back(d.rank);
  std::sort(dry_ranks.begin(), dry_ranks.end());
  if (std::adjacent_find(dry_ranks.begin(), dry_ranks.end()) != dry_ranks.end()) return fail(lineno, "a dry visit rank occurs twice");
  if (!dry_ranks.empty() && dry_ranks.back() > limit) return fail(lineno, "dry visit rank beyond nvisits");
  for (const int32_t r : dry_ranks)
    if (std::binary_search(out->visit_rank.begin(), out->visit_rank.end(), r)) return fail(lineno, "visit rank " + std::to_string(r) + " is both a task and a dry visit");
  if (out->nvisits >= 0 && static_cast<int64_t>(out->tasks.size() + out->dry.size()) > out->nvisits) return fail(lineno, "more tasks and dry visits than nvisits");
  for (size_t i = 0; i < out->state_edges.size(); ++i) {
    int32_t index = -1;
    for (size_t k = 0; k < out->states.size(); ++k)
      if (out->states[k].id == sedge_ids[i]) index = static_cast<int32_t>(k);
    if (index < 0) return fail(lineno, "sedge names the undeclared state " + std::to_string(sedge_ids[i]));
    out->state_edges[i].state = index;
  }
  for (const DryEdge& e : out->dry_edges)
    for (const int32_t r : {e.from_rank, e.to_rank})
      if (!std::binary_search(dry_ranks.begin(), dry_ranks.end(), r) && !std::binary_search(out->visit_rank.begin(), out->visit_rank.end(), r))
        return fail(lineno, "dedge endpoint rank " + std::to_string(r) + " is neither a declared dry visit nor a task rank");
  return true;
}

bool bind_conflict_file(const StructGrid& g, const SweepBounds& b, const ConflictFile& f, const Slot1Proof& slot1, std::string* why) {
  auto fail = [&](const std::string& text) {
    if (why) *why = text;
    return false;
  };
  const Visitation v = serial_visitation(g, b);
  if (v.tasks.size() != f.tasks.size()) return fail("the task list is not the serial visitation of this sweep (task count)");
  for (size_t i = 0; i < v.tasks.size(); ++i)
    if (v.tasks[i].ix != f.tasks[i].ix || v.tasks[i].iy != f.tasks[i].iy || v.tasks[i].k != f.tasks[i].k)
      return fail("the task list is not the serial visitation of this sweep (task " + std::to_string(i) + ")");
  if (f.nvisits >= 0 && f.nvisits != v.visits)
    return fail("the file has " + std::to_string(f.nvisits) + " visits, the sweep " + std::to_string(v.visits));
  if (!f.visit_rank.empty()) {
    if (f.visit_rank.size() != v.tasks.size()) return fail("task visit ranks are incomplete");
    for (size_t i = 0; i < v.tasks.size(); ++i)
      if (f.visit_rank[i] != v.tasks[i].rank + 1)
        return fail("task " + std::to_string(i) + " carries visit rank " + std::to_string(f.visit_rank[i]) + ", its serial visit rank is " +
                    std::to_string(v.tasks[i].rank + 1));
  }
  if (!f.dry.empty()) {
    // rank → coordinates by the loop of serial_visitation (swancom1.ftn:1949-1990)
    const int32_t ystep = -b.iystep, xstep = -b.ksx;
    const int64_t nx = do_trips(b.ix1, b.ix2, xstep);
    std::vector<int32_t> ranks;
    ranks.reserve(f.dry.size());
    for (const DryVisit& d : f.dry) {
      const std::string name = "dry visit rank " + std::to_string(d.rank) + " at (" + std::to_string(d.ix) + "," + std::to_string(d.iy) + ")";
      if (d.rank < 1 || d.rank > v.visits) return fail(name + " is outside the sweep");
      const int32_t iy = b.iy1 + static_cast<int32_t>((d.rank - 1) / nx) * ystep, ix = b.ix1 + static_cast<int32_t>((d.rank - 1) % nx) * xstep;
      if (ix != d.ix || iy != d.iy) return fail(name + ": that visit is at (" + std::to_string(ix) + "," + std::to_string(iy) + ")");
      if (g.kg(ix, iy) != 1) return fail(name + " is not a visit of the permanent-dry slot 1");
      ranks.push_back(d.rank);
    }
    std::sort(ranks.begin(), ranks.end());
    if (std::adjacent_find(ranks.begin(), ranks.end()) != ranks.end()) return fail("a dry visit rank occurs twice");
    if (static_cast<int64_t>(ranks.size()) != v.slot1_visits)
      return fail("the file lists " + std::to_string(ranks.size()) + " of the " + std::to_string(v.slot1_visits) + " slot-1 visits of the sweep");
  }
  if (v.slot1_visits > 0 && !slot1.zero)
    return fail("the schedule drops " + std::to_string(v.slot1_visits) + " visits of the permanent-dry slot 1, but slot 1 is not proven +0 at solve entry");
  return true;
}

ConflictCheck check_conflict_file(const Schedule& s, const ConflictFile& f, const Slot1Proof& slot1) {
  static const char* const kKind[] = {"?", "RAW", "WAR", "WAW"};
  ConflictCheck r;
  auto violate = [&](const std::string& why) {
    if (r.violations++ == 0) r.first_violation = why;
  };
  const int32_t ntasks = static_cast<int32_t>(f.tasks.size());
  const CheckResult base = check_schedule(s, ntasks, f.conflicts);
  r.task_edges = base.edges_checked;
  r.violations = base.violations;
  r.first_violation = base.first_violation;
  if (s.level_of.size() != f.tasks.size()) return r;  // no partition: nothing else can be judged
  // edges on non-point state
  const std::vector<uint8_t> shared = shared_states(f);
  for (const uint8_t b : shared) r.shared_states += b;
  for (const StateEdge& e : f.state_edges) {
    const StateDecl& st = f.states[static_cast<size_t>(e.state)];
    const bool is_shared = shared[static_cast<size_t>(e.state)] != 0;
    const std::string edge = std::string(kKind[e.kind]) + " edge " + std::to_string(e.from) + " -> " + std::to_string(e.to) + " on " +
                             (is_shared ? "shared " : "scratch ") + "state " + std::to_string(st.id) + " (" + st.storage + " " + st.name + ")";
    if (e.from < 0 || e.to < 0 || e.from >= ntasks || e.to >= ntasks) { violate(edge + ": task index out of range"); continue; }
    if (e.from >= e.to) { violate(edge + ": not oriented by serial rank"); continue; }
    if (!e.flow && e.kind == kRAW) { violate(edge + ": a RAW edge cannot be labelled scratch (reading another task's value is a flow)"); continue; }
    if (!is_shared) { ++r.scratch_edges; continue; }
    ++(e.flow ? r.flow_edges : r.shared_state_edges);
    const int32_t lf = s.level_of[static_cast<size_t>(e.from)], lt = s.level_of[static_cast<size_t>(e.to)];
    if (lf >= lt) violate(edge + ": levels " + std::to_string(lf) + " -> " + std::to_string(lt) + " do not increase");
  }
  // edges on the permanent-dry slot 1
  for (const DryEdge& e : f.dry_edges) {
    const bool from_task = std::binary_search(f.visit_rank.begin(), f.visit_rank.end(), e.from_rank);
    const bool to_task = std::binary_search(f.visit_rank.begin(), f.visit_rank.end(), e.to_rank);
    const std::string edge = std::string(kKind[e.kind]) + " edge on slot 1, visit ranks " + std::to_string(e.from_rank) + " -> " + std::to_string(e.to_rank) +
                             ", array " + std::to_string(e.array);
    if (e.from_rank >= e.to_rank) { violate(edge + ": not oriented by serial rank"); continue; }
    const bool task_writes = (e.kind == kRAW && from_task) || (e.kind == kWAR && to_task) || (e.kind == kWAW && (from_task || to_task));
    if (task_writes) { violate(edge + ": a task writes the permanent-dry slot 1 (it cannot be treated as immutable zero)"); continue; }
    if (e.array != -1 && !(slot1.jhs > 0 && e.array == slot1.jhs)) {
      violate(edge + ": the +0 proof of slot 1 covers AC2 (-1) and COMPDA column JHS only");
      continue;
    }
    if (!slot1.zero) { violate(edge + ": slot 1 is not proven +0 at solve entry"); continue; }
    ++r.dry_edges_discharged;
  }
  r.ok = r.violations == 0;
  return r;
}

std::vector<Conflict> constraining_edges(const ConflictFile& f) {
  std::vector<Conflict> out = f.conflicts;
  const std::vector<uint8_t> shared = shared_states(f);
  for (const StateEdge& e : f.state_edges)
    if (shared[static_cast<size_t>(e.state)]) {
      Conflict c;
      c.from = e.from;
      c.to = e.to;
      c.kind = e.kind;
      c.array = -2 - e.state;
      out.push_back(c);
    }
  return out;
}

}  // namespace swg::sched
