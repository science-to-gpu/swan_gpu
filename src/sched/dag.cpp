#include "sched/dag.h"

#include <algorithm>
#include <climits>
#include <unordered_map>

namespace swg::sched {
namespace {

uint32_t xorshift32(uint32_t* s) {
  uint32_t x = *s;
  x ^= x << 13;
  x ^= x >> 17;
  x ^= x << 5;
  *s = x;
  return x;
}

std::string edge_text(int32_t from, int32_t to) { return std::to_string(from) + " -> " + std::to_string(to); }

bool dag_from_pairs(int32_t ntasks, std::vector<std::pair<int32_t, int32_t>> e, Dag* out, std::string* err) {
  std::sort(e.begin(), e.end());
  e.erase(std::unique(e.begin(), e.end()), e.end());
  if (e.size() > static_cast<size_t>(INT32_MAX)) {
    if (err) *err = "dag: distinct edge count (" + std::to_string(e.size()) + ") exceeds 32-bit CSR offset limit";
    return false;
  }
  const size_t n = static_cast<size_t>(ntasks);
  std::vector<int32_t> counts(n, 0);
  for (const auto& p : e) ++counts[static_cast<size_t>(p.first)];
  Dag d;
  d.ntasks = ntasks;
  if (!checked_csr_offsets(counts.data(), n, &d.succ_ptr, err)) return false;
  d.indeg.assign(n, 0);
  d.succ.resize(e.size());
  for (size_t i = 0; i < e.size(); ++i) {  // sorted by (from, to): already in CSR order
    d.succ[i] = e[i].second;
    ++d.indeg[static_cast<size_t>(e[i].second)];
  }
  *out = std::move(d);
  return true;
}

}  // namespace

bool checked_csr_offsets(const int32_t* counts, size_t n, std::vector<int32_t>* offsets, std::string* err) {
  int64_t total = 0;
  for (size_t t = 0; t < n; ++t) {
    if (counts[t] < 0) {
      if (err) *err = "dag: negative out-degree at task " + std::to_string(t);
      return false;
    }
    if (static_cast<int64_t>(counts[t]) > static_cast<int64_t>(INT32_MAX) - total) {
      if (err) *err = "dag: distinct edge count exceeds 32-bit CSR offset limit";
      return false;
    }
    total += counts[t];
  }
  offsets->resize(n + 1);
  (*offsets)[0] = 0;
  int64_t acc = 0;
  for (size_t t = 0; t < n; ++t) {
    acc += counts[t];
    (*offsets)[t + 1] = static_cast<int32_t>(acc);
  }
  return true;
}

bool dag_from_conflicts(int32_t ntasks, const std::vector<Conflict>& conflicts, Dag* out, std::string* err) {
  if (ntasks < 0) {
    if (err) *err = "dag: negative task count";
    return false;
  }
  std::vector<std::pair<int32_t, int32_t>> e;
  e.reserve(conflicts.size());
  for (const Conflict& c : conflicts) {
    if (c.from < 0 || c.to < 0 || c.from >= ntasks || c.to >= ntasks) {
      if (err) *err = "dag: edge " + edge_text(c.from, c.to) + " has a task index out of range";
      return false;
    }
    if (c.from >= c.to) {
      if (err) *err = "dag: edge " + edge_text(c.from, c.to) + " is not oriented by serial rank";
      return false;
    }
    e.emplace_back(c.from, c.to);
  }
  return dag_from_pairs(ntasks, std::move(e), out, err);
}

DagCheck check_dag(const Dag& d, int32_t ntasks, const std::vector<Conflict>& conflicts) {
  DagCheck r;
  auto violate = [&](const std::string& why) {
    if (r.violations++ == 0) r.first_violation = why;
  };
  const size_t n = static_cast<size_t>(ntasks < 0 ? 0 : ntasks);
  if (ntasks < 0 || d.ntasks != ntasks || d.succ_ptr.size() != n + 1 || d.indeg.size() != n || d.succ_ptr.front() != 0 ||
      d.succ_ptr.back() != static_cast<int32_t>(d.succ.size())) {
    violate("dag arrays do not describe " + std::to_string(ntasks) + " tasks");
    return r;
  }
  // (1) CSR, orientation, no duplicates; (2) indegrees recounted
  std::vector<int32_t> indeg(n, 0);
  for (size_t t = 0; t < n; ++t) {
    const int32_t b = d.succ_ptr[t], e = d.succ_ptr[t + 1];
    if (e < b || b < 0 || e > static_cast<int32_t>(d.succ.size())) {
      violate("task " + std::to_string(t) + " has an invalid successor range");
      return r;
    }
    r.max_outdeg = std::max(r.max_outdeg, e - b);
    for (int32_t i = b; i < e; ++i) {
      const int32_t s = d.succ[static_cast<size_t>(i)];
      if (s < 0 || s >= ntasks) { violate("edge " + edge_text(static_cast<int32_t>(t), s) + ": successor out of range"); continue; }
      if (s <= static_cast<int32_t>(t)) violate("edge " + edge_text(static_cast<int32_t>(t), s) + " is not oriented by serial rank");
      if (i > b && d.succ[static_cast<size_t>(i) - 1] >= s) violate("successors of task " + std::to_string(t) + " are not strictly ascending");
      ++indeg[static_cast<size_t>(s)];
    }
  }
  for (size_t t = 0; t < n; ++t) {
    if (indeg[t] != d.indeg[t])
      violate("task " + std::to_string(t) + ": indegree " + std::to_string(d.indeg[t]) + " but " + std::to_string(indeg[t]) + " edges arrive");
    r.max_indeg = std::max(r.max_indeg, indeg[t]);
    r.roots += indeg[t] == 0;
  }
  if (r.violations) return r;
  // longest chain (edges go forward in index, so one pass in index order is a topological pass)
  std::vector<int32_t> depth(n, 1);
  for (size_t t = 0; t < n; ++t) {
    r.critical_path = std::max(r.critical_path, depth[t]);
    for (int32_t i = d.succ_ptr[t]; i < d.succ_ptr[t + 1]; ++i) {
      const size_t s = static_cast<size_t>(d.succ[static_cast<size_t>(i)]);
      depth[s] = std::max(depth[s], depth[t] + 1);
    }
  }
  // (3) every conflict edge is an edge of the DAG
  static const char* const kKind[] = {"?", "RAW", "WAR", "WAW"};
  for (const Conflict& c : conflicts) {
    ++r.edges_checked;
    const char* kind = (c.kind >= kRAW && c.kind <= kWAW) ? kKind[c.kind] : kKind[0];
    const std::string edge = std::string(kind) + " edge " + edge_text(c.from, c.to) + " on array " + std::to_string(c.array) + " point " +
                             std::to_string(c.point);
    if (c.kind < kRAW || c.kind > kWAW) { violate(edge + ": unknown kind"); continue; }
    if (c.from < 0 || c.to < 0 || c.from >= ntasks || c.to >= ntasks) { violate(edge + ": task index out of range"); continue; }
    if (c.from >= c.to) { violate(edge + ": not oriented by serial rank"); continue; }
    const auto b = d.succ.begin() + d.succ_ptr[static_cast<size_t>(c.from)], e = d.succ.begin() + d.succ_ptr[static_cast<size_t>(c.from) + 1];
    if (!std::binary_search(b, e, c.to)) violate(edge + ": missing in the executor DAG");
  }
  r.ok = r.violations == 0;
  return r;
}

StencilSucc stencil_successors(const StructGrid& g, const SweepBounds& b, const Visitation& v) {
  StencilSucc s;
  const size_t n = v.tasks.size();
  s.sx.assign(n, -1);
  s.sy.assign(n, -1);
  std::unordered_map<int64_t, int32_t> at;  // (ix, iy) → task
  at.reserve(n * 2);
  auto key = [&](int32_t ix, int32_t iy) { return static_cast<int64_t>(iy) * (static_cast<int64_t>(g.mxc) + 2) + ix; };
  for (size_t t = 0; t < n; ++t) at[key(v.tasks[t].ix, v.tasks[t].iy)] = static_cast<int32_t>(t);
  for (size_t t = 0; t < n; ++t) {
    const Task& task = v.tasks[t];
    const int32_t dx = task.ix - b.ksx, dy = task.iy - b.ksy;  // downwind neighbours (no wrap: see header)
    if (dx >= 1 && dx <= g.mxc) {
      const auto it = at.find(key(dx, task.iy));
      if (it != at.end()) s.sx[t] = it->second;
    }
    if (b.ksy != 0 && dy >= 1 && dy <= g.myc) {
      const auto it = at.find(key(task.ix, dy));
      if (it != at.end()) s.sy[t] = it->second;
    }
  }
  return s;
}

Dag dag_from_stencil(const StencilSucc& s) {
  std::vector<std::pair<int32_t, int32_t>> e;
  for (size_t t = 0; t < s.sx.size(); ++t) {
    if (s.sx[t] >= 0) e.emplace_back(static_cast<int32_t>(t), s.sx[t]);
    if (s.sy[t] >= 0) e.emplace_back(static_cast<int32_t>(t), s.sy[t]);
  }
  Dag d;
  if (s.sx.size() > static_cast<size_t>(INT32_MAX) || !dag_from_pairs(static_cast<int32_t>(s.sx.size()), std::move(e), &d, nullptr)) return Dag{};
  return d;
}

bool same_dag(const Dag& a, const Dag& b) {
  return a.ntasks == b.ntasks && a.succ_ptr == b.succ_ptr && a.succ == b.succ && a.indeg == b.indeg;
}

std::vector<int32_t> random_topological_order(const Dag& d, uint32_t seed) {
  std::vector<int32_t> order, ready, indeg(d.indeg);
  order.reserve(static_cast<size_t>(d.ntasks));
  for (int32_t t = 0; t < d.ntasks; ++t)
    if (indeg[static_cast<size_t>(t)] == 0) ready.push_back(t);
  uint32_t rng = seed ? seed : 1u;
  while (!ready.empty()) {
    const size_t pick = xorshift32(&rng) % ready.size();
    const int32_t t = ready[pick];
    ready[pick] = ready.back();
    ready.pop_back();
    order.push_back(t);
    for (int32_t i = d.succ_ptr[static_cast<size_t>(t)]; i < d.succ_ptr[static_cast<size_t>(t) + 1]; ++i) {
      const int32_t s = d.succ[static_cast<size_t>(i)];
      if (--indeg[static_cast<size_t>(s)] == 0) ready.push_back(s);
    }
  }
  return order;
}

bool is_topological_order(const Dag& d, const std::vector<int32_t>& order, std::string* why) {
  const size_t n = static_cast<size_t>(d.ntasks);
  auto fail = [&](const std::string& s) {
    if (why) *why = s;
    return false;
  };
  if (order.size() != n) return fail("order has " + std::to_string(order.size()) + " entries for " + std::to_string(n) + " tasks");
  std::vector<int32_t> pos(n, -1);
  for (size_t i = 0; i < n; ++i) {
    const int32_t t = order[i];
    if (t < 0 || t >= d.ntasks) return fail("order holds an invalid task " + std::to_string(t));
    if (pos[static_cast<size_t>(t)] >= 0) return fail("task " + std::to_string(t) + " appears twice");
    pos[static_cast<size_t>(t)] = static_cast<int32_t>(i);
  }
  for (size_t t = 0; t < n; ++t)
    for (int32_t i = d.succ_ptr[t]; i < d.succ_ptr[t + 1]; ++i) {
      const int32_t s = d.succ[static_cast<size_t>(i)];
      if (pos[t] >= pos[static_cast<size_t>(s)]) return fail("edge " + edge_text(static_cast<int32_t>(t), s) + " goes backwards");
    }
  return true;
}

}  // namespace swg::sched
