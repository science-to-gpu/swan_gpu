// Exact upwind level DAG of SWAN 41.51's unstructured (OPTG=5) sweeps — see unstruct_dag.h and ADR-0007.
#include "sched/unstruct_dag.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <random>
#include <sstream>

namespace swg::sched::unstruct {

namespace {

size_t uz(int32_t i) { return static_cast<size_t>(i); }
int32_t i32(size_t i) { return static_cast<int32_t>(i); }

bool fail(std::string* err, const std::string& msg) {
  if (err) *err = msg;
  return false;
}

// One read of a sweep: task vertex `k` reads AC2 of neighbour `u` (both active).
struct Read {
  int32_t k = 0, u = 0;
};

// Validates the sweep input against the mesh: order a permutation, active/mask sizes.
bool check_input(const Mesh& m, const SweepInput& in, std::string* err) {
  const size_t n = uz(m.nverts);
  if (in.order.size() != n) return fail(err, "sweep order has " + std::to_string(in.order.size()) +
                                                 " entries, mesh has " + std::to_string(n) + " vertices");
  std::vector<uint8_t> seen(n, 0);
  for (int32_t v : in.order) {
    if (v < 0 || v >= m.nverts) return fail(err, "sweep order names vertex " + std::to_string(v) + " out of range");
    if (seen[uz(v)]) return fail(err, "sweep order names vertex " + std::to_string(v) + " twice");
    seen[uz(v)] = 1;
  }
  if (!in.active.empty() && in.active.size() != n) return fail(err, "active mask has the wrong size");
  if (!in.cell_in_sweep.empty() && in.cell_in_sweep.size() != m.vcell.size())
    return fail(err, "cell_in_sweep has " + std::to_string(in.cell_in_sweep.size()) + " entries, vertex-cell CSR has " +
                         std::to_string(m.vcell.size()));
  return true;
}

bool is_active(const SweepInput& in, int32_t v) { return in.active.empty() || in.active[uz(v)] != 0; }

// All reads of a sweep, grouped by reader vertex in ascending vertex order, each (k, u) once, neighbours
// in first-seen order (cells in CSR order, vu(1) before vu(2)). Derived from the mesh alone.
std::vector<Read> derive_reads(const Mesh& m, const SweepInput& in) {
  std::vector<Read> reads;
  std::vector<int32_t> stamp(uz(m.nverts), -1);
  for (int32_t k = 0; k < m.nverts; ++k) {
    if (!is_active(in, k)) continue;  // SwanCompUnstruc.ftn90:858 — an inactive vertex is not visited
    for (int32_t e = m.vcell_ptr[uz(k)]; e < m.vcell_ptr[uz(k) + 1]; ++e) {
      if (!in.cell_in_sweep.empty() && in.cell_in_sweep[uz(e)] == 0) continue;  // :980-981 CYCLE celloop
      int32_t vu[2] = {-1, -1};
      if (!upwave_pair(m, m.vcell[uz(e)], k, &vu[0], &vu[1])) continue;  // excluded by finalize_mesh
      for (int32_t u : vu) {
        if (!is_active(in, u) || stamp[uz(u)] == k) continue;  // inactive: AC2 = 0, not written in the sweep
        stamp[uz(u)] = k;
        reads.push_back({k, u});
      }
    }
  }
  return reads;
}

uint64_t mix(uint64_t h, uint64_t v) {  // splitmix64-style combiner for the replay "solver"
  uint64_t z = h ^ (v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2));
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

}  // namespace

bool finalize_mesh(Mesh* m, std::string* err) {
  if (!m) return fail(err, "null mesh");
  if (m->nverts <= 0 || m->ncells <= 0) return fail(err, "mesh without vertices or cells");
  const size_t n = uz(m->nverts), nc = uz(m->ncells);
  if (m->x.size() != n || m->y.size() != n) return fail(err, "vertex coordinate arrays have the wrong size");
  if (m->cellv.size() != 3 * nc) return fail(err, "cell connectivity has the wrong size");
  for (size_t c = 0; c < nc; ++c) {
    const int32_t* v = &m->cellv[3 * c];
    for (int l = 0; l < 3; ++l)
      if (v[l] < 0 || v[l] >= m->nverts)
        return fail(err, "cell " + std::to_string(c) + " names vertex " + std::to_string(v[l]) + " out of range");
    if (v[0] == v[1] || v[1] == v[2] || v[0] == v[2]) return fail(err, "cell " + std::to_string(c) + " is degenerate");
  }
  if (m->vcell_ptr.empty()) {
    std::vector<int32_t> cnt(n + 1, 0);
    for (int32_t v : m->cellv) ++cnt[uz(v) + 1];
    for (size_t j = 0; j < n; ++j) cnt[j + 1] += cnt[j];
    m->vcell_ptr = cnt;
    m->vcell.assign(3 * nc, -1);
    std::vector<int32_t> fill(cnt.begin(), cnt.end() - 1);
    for (size_t c = 0; c < nc; ++c)
      for (size_t l = 0; l < 3; ++l) m->vcell[uz(fill[uz(m->cellv[3 * c + l])]++)] = i32(c);
  }
  if (m->vcell_ptr.size() != n + 1 || m->vcell_ptr[0] != 0) return fail(err, "vertex-cell CSR malformed");
  for (size_t j = 0; j < n; ++j) {
    if (m->vcell_ptr[j + 1] <= m->vcell_ptr[j])
      return fail(err, "vertex " + std::to_string(j) + " has no cell (or CSR not ascending)");
  }
  if (uz(m->vcell_ptr[n]) != m->vcell.size()) return fail(err, "vertex-cell CSR size mismatch");
  for (size_t j = 0; j < n; ++j)
    for (int32_t e = m->vcell_ptr[j]; e < m->vcell_ptr[j + 1]; ++e) {
      const int32_t c = m->vcell[uz(e)];
      int32_t a = 0, b = 0;
      if (c < 0 || c >= m->ncells || !upwave_pair(*m, c, i32(j), &a, &b))
        return fail(err, "vertex-cell CSR entry " + std::to_string(e) + " does not contain vertex " + std::to_string(j));
    }
  return true;
}

bool upwave_pair(const Mesh& m, int32_t cell, int32_t k, int32_t* vu1, int32_t* vu2) {
  const size_t b = 3 * uz(cell);
  for (size_t l = 0; l < 3; ++l) {
    if (m.cellv[b + l] == k) {  // k = v(l+1): vu(1) = v(mod(l+1,3)+1), vu(2) = v(mod(l+2,3)+1)
      *vu1 = m.cellv[b + (l + 1) % 3];
      *vu2 = m.cellv[b + (l + 2) % 3];
      return true;
    }
  }
  return false;
}

float swan_vertlist(const Mesh& m, int32_t nsweep, float asort_in, std::vector<std::vector<int32_t>>* vlist) {
  // PI = 4*ATAN(1) in REAL*4 (SWAN's PI, PI2 = 2*PI); every operation below is REAL*4 as in the Fortran.
  if (nsweep <= 0) {  // SWAN sets nsweep >= 1 (swanmain.ftn:4019-4033)
    vlist->clear();
    return asort_in;
  }
  const float pi = 4.0f * std::atan(1.0f);
  const float pi2 = 2.0f * pi;
  const float rn = static_cast<float>(nsweep);
  const float asort = asort_in - pi / rn;  // SwanVertlist.ftn90:178
  float sdir = asort + pi / rn;            // :182
  const size_t n = uz(m.nverts);
  vlist->assign(uz(nsweep), std::vector<int32_t>(n));
  std::vector<float> dist(n);
  for (int32_t s = 0; s < nsweep; ++s) {
    const float cs = std::cos(sdir), sn = std::sin(sdir);
    for (size_t j = 0; j < n; ++j) {
      const float a = m.x[j] * cs;  // :185 dist = VERTX*cos(sdir) + VERTY*sin(sdir)
      const float b = m.y[j] * sn;
      dist[j] = a + b;
    }
    sdir = sdir + pi2 / rn;  // :187
    std::vector<int32_t>& vl = (*vlist)[uz(s)];
    for (size_t j = 0; j < n; ++j) vl[j] = i32(j);
    for (size_t j = 0; j + 1 < n; ++j) {  // :193-212 selection sort, MINLOC = first minimum
      size_t k = j;
      for (size_t i = j + 1; i < n; ++i)
        if (dist[i] < dist[k]) k = i;
      if (k != j) {
        std::swap(dist[j], dist[k]);
        std::swap(vl[j], vl[k]);
      }
    }
  }
  return asort;
}

Fronts swan_graph_fronts(const Mesh& m, const std::vector<int32_t>& vlist) {
  const size_t n = uz(m.nverts);
  Fronts f;
  std::vector<int32_t> pos(n, 0);
  for (size_t j = 0; j < n; ++j) pos[uz(vlist[j])] = i32(j);  // SwanVertlist.ftn90:231-239
  f.level.assign(n, 0);
  for (size_t j = 0; j < n; ++j) {  // :244-277
    const int32_t k = vlist[j];
    int32_t lmax = 0;
    for (int32_t e = m.vcell_ptr[uz(k)]; e < m.vcell_ptr[uz(k) + 1]; ++e) {
      int32_t vu1 = 0, vu2 = 0;
      if (!upwave_pair(m, m.vcell[uz(e)], k, &vu1, &vu2)) continue;
      if (pos[uz(vu1)] < pos[uz(k)]) lmax = std::max(lmax, f.level[uz(vu1)]);  // only vu(1): :257-266
    }
    f.level[uz(k)] = lmax + 1;
  }
  const int32_t nlevel = n ? *std::max_element(f.level.begin(), f.level.end()) : 0;
  f.fptr.assign(uz(nlevel) + 1, 0);
  for (size_t j = 0; j < n; ++j) ++f.fptr[uz(f.level[j])];  // fcount, :297-305 (level l counted at l)
  for (size_t l = 0; l < uz(nlevel); ++l) f.fptr[l + 1] += f.fptr[l];
  std::vector<int32_t> fill(f.fptr.begin(), f.fptr.end() - 1);
  f.flist.assign(n, -1);
  for (size_t j = 0; j < n; ++j) {  // :325-339 in vlist order
    const int32_t k = vlist[j];
    f.flist[uz(fill[uz(f.level[uz(k)] - 1)]++)] = k;
  }
  return f;
}

bool build_schedule(const Mesh& m, const SweepInput& in, Schedule* out, std::string* err) {
  if (!out) return fail(err, "null schedule");
  *out = Schedule{};
  if (!check_input(m, in, err)) return false;
  const size_t n = uz(m.nverts);
  out->task_of.assign(n, -1);
  for (int32_t v : in.order)
    if (is_active(in, v)) {
      out->task_of[uz(v)] = i32(out->tasks.size());
      out->tasks.push_back(v);
    }
  const int32_t ntasks = i32(out->tasks.size());
  // conflicts: one per distinct (reader, neighbour), in task order of the reader
  std::vector<int32_t> stamp(n, -1);
  for (int32_t t = 0; t < ntasks; ++t) {
    const int32_t k = out->tasks[uz(t)];
    for (int32_t e = m.vcell_ptr[uz(k)]; e < m.vcell_ptr[uz(k) + 1]; ++e) {
      if (!in.cell_in_sweep.empty() && in.cell_in_sweep[uz(e)] == 0) continue;
      int32_t vu[2] = {-1, -1};
      if (!upwave_pair(m, m.vcell[uz(e)], k, &vu[0], &vu[1])) return fail(err, "vertex-cell CSR inconsistent");
      for (int32_t u : vu) {
        const int32_t tu = out->task_of[uz(u)];
        if (tu < 0 || stamp[uz(u)] == t) continue;
        stamp[uz(u)] = t;
        sched::Conflict c;
        c.array = 0;  // AC2
        c.point = u;
        if (tu < t) {  // u visited earlier: k reads its new value (write u -> read k)
          c.from = tu;
          c.to = t;
          c.kind = sched::kRAW;
          ++out->raw_edges;
        } else {  // u visited later: k must read its old value before u writes it
          c.from = t;
          c.to = tu;
          c.kind = sched::kWAR;
          ++out->war_edges;
        }
        out->conflicts.push_back(c);
      }
    }
  }
  if (!sched::dag_from_conflicts(ntasks, out->conflicts, &out->dag, err)) return false;
  // levels: edges go forward in task order, so one pass in task order finalizes every level
  out->level_of.assign(uz(ntasks), 0);
  int32_t nlev = ntasks > 0 ? 1 : 0;
  for (int32_t t = 0; t < ntasks; ++t) {
    const int32_t lt = out->level_of[uz(t)];
    nlev = std::max(nlev, lt + 1);
    for (int32_t p = out->dag.succ_ptr[uz(t)]; p < out->dag.succ_ptr[uz(t) + 1]; ++p) {
      int32_t& ls = out->level_of[uz(out->dag.succ[uz(p)])];
      ls = std::max(ls, lt + 1);
    }
  }
  out->level_ptr.assign(uz(nlev) + 1, 0);
  for (int32_t l : out->level_of) ++out->level_ptr[uz(l) + 1];
  for (size_t l = 0; l < uz(nlev); ++l) {
    out->max_width = std::max(out->max_width, out->level_ptr[l + 1]);
    out->level_ptr[l + 1] += out->level_ptr[l];
  }
  std::vector<int32_t> fill(out->level_ptr.begin(), out->level_ptr.end() - 1);
  out->level_tasks.assign(uz(ntasks), -1);
  for (int32_t t = 0; t < ntasks; ++t) out->level_tasks[uz(fill[uz(out->level_of[uz(t)])]++)] = t;
  out->mean_width = nlev > 0 ? static_cast<double>(ntasks) / static_cast<double>(nlev) : 0.0;
  return true;
}

ScheduleCheck check_schedule(const Mesh& m, const SweepInput& in, const Schedule& s, int32_t permutations,
                             uint32_t seed) {
  ScheduleCheck r;
  auto violate = [&r](const std::string& why) {
    if (r.first_violation.empty()) r.first_violation = why;
  };
  std::string err;
  if (!check_input(m, in, &err)) {
    violate("input: " + err);
    return r;
  }
  const size_t n = uz(m.nverts);
  // tasks = active vertices in serial order, re-derived
  std::vector<int32_t> task_of(n, -1), tasks;
  for (int32_t v : in.order)
    if (is_active(in, v)) {
      task_of[uz(v)] = i32(tasks.size());
      tasks.push_back(v);
    }
  if (tasks != s.tasks || task_of != s.task_of) {
    violate("task list is not the active vertices in serial order");
    return r;
  }
  const int32_t ntasks = i32(tasks.size());
  if (s.level_of.size() != uz(ntasks) || s.level_ptr.empty() || s.level_ptr.front() != 0 ||
      uz(s.level_ptr.back()) != uz(ntasks) || s.level_tasks.size() != uz(ntasks)) {
    violate("level CSR malformed");
    return r;
  }
  {  // level CSR consistent with level_of, each task exactly once
    std::vector<uint8_t> once(uz(ntasks), 0);
    for (size_t l = 0; l + 1 < s.level_ptr.size(); ++l)
      for (int32_t p = s.level_ptr[l]; p < s.level_ptr[l + 1]; ++p) {
        const int32_t t = s.level_tasks[uz(p)];
        if (t < 0 || t >= ntasks || once[uz(t)] || uz(s.level_of[uz(t)]) != l) {
          violate("level CSR disagrees with level_of at position " + std::to_string(p));
          return r;
        }
        once[uz(t)] = 1;
      }
  }
  // (a) DAG against the re-derived conflicts
  const std::vector<Read> reads = derive_reads(m, in);
  r.reads = static_cast<int64_t>(reads.size());
  std::vector<sched::Conflict> conf;
  conf.reserve(reads.size());
  for (const Read& rd : reads) {
    const int32_t tk = task_of[uz(rd.k)], tu = task_of[uz(rd.u)];
    sched::Conflict c;
    c.from = std::min(tk, tu);
    c.to = std::max(tk, tu);
    c.kind = tu < tk ? sched::kRAW : sched::kWAR;
    c.point = rd.u;
    conf.push_back(c);
    // (b) / (c)
    const int32_t lf = s.level_of[uz(c.from)], lt = s.level_of[uz(c.to)];
    if (lf >= lt) {
      ++r.level_violations;
      if (lf == lt) ++r.same_level_pairs;
      violate("read of vertex " + std::to_string(rd.u) + " by vertex " + std::to_string(rd.k) + ": levels " +
              std::to_string(lf) + " -> " + std::to_string(lt));
    }
  }
  const sched::DagCheck dc = sched::check_dag(s.dag, ntasks, conf);
  if (!dc.ok) violate("dag: " + dc.first_violation);
  // (d) replay: serial vs permuted within level
  std::vector<int32_t> rptr(n + 1, 0);
  for (const Read& rd : reads) ++rptr[uz(rd.k) + 1];
  for (size_t j = 0; j < n; ++j) rptr[j + 1] += rptr[j];  // reads are grouped by k ascending
  std::vector<uint64_t> init(n);
  for (size_t j = 0; j < n; ++j) init[j] = mix(0x5157414eULL + seed, j);
  auto run = [&](const std::vector<int32_t>& seq, std::vector<uint64_t>* val, std::vector<uint8_t>* ver) {
    *val = init;
    ver->assign(reads.size(), 0);
    std::vector<uint8_t> written(n, 0);
    for (int32_t t : seq) {
      const int32_t k = tasks[uz(t)];
      uint64_t h = (*val)[uz(k)];
      for (int32_t q = rptr[uz(k)]; q < rptr[uz(k) + 1]; ++q) {
        const int32_t u = reads[uz(q)].u;
        (*ver)[uz(q)] = written[uz(u)];
        h = mix(h, (*val)[uz(u)]);
      }
      (*val)[uz(k)] = h;
      written[uz(k)] = 1;
    }
  };
  std::vector<int32_t> serial(uz(ntasks));
  for (int32_t t = 0; t < ntasks; ++t) serial[uz(t)] = t;
  std::vector<uint64_t> v0, v1;
  std::vector<uint8_t> w0, w1;
  run(serial, &v0, &w0);
  std::mt19937 rng(seed);
  for (int32_t p = 0; p < permutations; ++p) {
    std::vector<int32_t> seq(s.level_tasks);
    for (size_t l = 0; l + 1 < s.level_ptr.size(); ++l)
      std::shuffle(seq.begin() + s.level_ptr[l], seq.begin() + s.level_ptr[l + 1], rng);
    run(seq, &v1, &w1);
    ++r.permutations;
    for (size_t j = 0; j < n; ++j)
      if (v1[j] != v0[j]) {
        ++r.replay_mismatches;
        violate("replay: vertex " + std::to_string(j) + " differs in permutation " + std::to_string(p));
      }
    for (size_t q = 0; q < w0.size(); ++q)
      if (w1[q] != w0[q]) {
        ++r.replay_mismatches;
        violate("replay: read " + std::to_string(q) + " saw another version in permutation " + std::to_string(p));
      }
  }
  r.ok = r.first_violation.empty();
  return r;
}

int64_t same_front_reads(const Mesh& m, const SweepInput& in, const Fronts& f) {
  int64_t cnt = 0;
  for (const Read& rd : derive_reads(m, in))
    if (f.level[uz(rd.k)] == f.level[uz(rd.u)]) ++cnt;
  return cnt;
}

bool read_triangle(const std::string& node_path, const std::string& ele_path, Mesh* m,
                   std::vector<int32_t>* marker, std::string* err) {
  *m = Mesh{};
  marker->clear();
  auto next_line = [](std::ifstream& f, std::istringstream* ss) {  // skips empty and '#' lines
    std::string line;
    while (std::getline(f, line)) {
      const size_t p = line.find_first_not_of(" \t\r");
      if (p == std::string::npos || line[p] == '#') continue;
      ss->clear();
      ss->str(line);
      return true;
    }
    return false;
  };
  std::ifstream fn(node_path), fe(ele_path);
  if (!fn) return fail(err, "cannot open " + node_path);
  if (!fe) return fail(err, "cannot open " + ele_path);
  std::istringstream ss;
  long nv = 0, dim = 0, nattr = 0, nbmark = 0;
  if (!next_line(fn, &ss) || !(ss >> nv >> dim >> nattr >> nbmark) || nv <= 0 || dim != 2 || nattr < 0 ||
      (nbmark != 0 && nbmark != 1) || nv > std::numeric_limits<int32_t>::max())
    return fail(err, node_path + ": bad header");
  m->nverts = static_cast<int32_t>(nv);
  m->x.resize(uz(m->nverts));
  m->y.resize(uz(m->nverts));
  marker->assign(uz(m->nverts), 0);
  for (int32_t j = 0; j < m->nverts; ++j) {
    long id = 0;
    std::string xs, ys;
    if (!next_line(fn, &ss) || !(ss >> id >> xs >> ys) || id != j + 1)
      return fail(err, node_path + ": bad vertex line " + std::to_string(j + 1));
    char* e1 = nullptr;
    char* e2 = nullptr;
    m->x[uz(j)] = std::strtof(xs.c_str(), &e1);  // REAL*4, correctly rounded like gfortran's list-directed read
    m->y[uz(j)] = std::strtof(ys.c_str(), &e2);
    if (*e1 != '\0' || *e2 != '\0') return fail(err, node_path + ": bad coordinate on line " + std::to_string(j + 1));
    std::string dum;
    for (long a = 0; a < nattr; ++a)
      if (!(ss >> dum)) return fail(err, node_path + ": missing attribute on line " + std::to_string(j + 1));
    long mk = 0;
    if (nbmark == 1 && !(ss >> mk)) return fail(err, node_path + ": missing marker on line " + std::to_string(j + 1));
    (*marker)[uz(j)] = static_cast<int32_t>(mk);
  }
  long nc = 0, nn = 0, ca = 0;
  if (!next_line(fe, &ss) || !(ss >> nc >> nn >> ca) || nc <= 0 || nn != 3 || ca < 0 ||
      nc > std::numeric_limits<int32_t>::max() / 3)
    return fail(err, ele_path + ": bad header");
  m->ncells = static_cast<int32_t>(nc);
  m->cellv.resize(3 * uz(m->ncells));
  for (int32_t c = 0; c < m->ncells; ++c) {
    long id = 0, a = 0, b = 0, d = 0;
    if (!next_line(fe, &ss) || !(ss >> id >> a >> b >> d) || id != c + 1 || a < 1 || b < 1 || d < 1 || a > nv ||
        b > nv || d > nv)
      return fail(err, ele_path + ": bad cell line " + std::to_string(c + 1));
    m->cellv[3 * uz(c)] = static_cast<int32_t>(a - 1);
    m->cellv[3 * uz(c) + 1] = static_cast<int32_t>(b - 1);
    m->cellv[3 * uz(c) + 2] = static_cast<int32_t>(d - 1);
  }
  return finalize_mesh(m, err);
}

}  // namespace swg::sched::unstruct
