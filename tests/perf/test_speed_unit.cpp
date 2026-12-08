// Comprehensive unit, proof & mutant verification suite for lane m1a-speed (r1 closure):
//   1. B1: full-warp 0xffffffffu reduction preserves lane 31 count/diag after divergent for_bins,
//          while partial-mask mutant (modeling sm_70+/sm_120 __activemask()) drops lane 31!
//   2. B2: fast O(V+E) build_tables() produces 100% bit-identical SweepSchedule/TTables vs sched::*
//          oracle reference, and meets <= 21.4 ms median host S1 target on Haringvliet!
//   3. B3 + ADR-0006 §2.4 (Class A #4 closure): REAL execution-instrumented access traces via
//          TraceLane binding resolved addresses, aliases (incl. JPBOT -> ALIAS1), versions,
//          last writers/readers, ranks, SMEM tiles, and dry-exit JHS writes against BranchMeta,
//          PLUS exact bitset DAG transitive reachability (can_reach) conflict proof across all 2N
//          split nodes (retaining Astra's 3-task disconnected-chain counterexample, dropped SMEM
//          tile, dropped dry JHS, corrupted alias, and broken A->B WAR negatives!).
//   4. ADR-0006 §2.4: shuffled within-level AND 3 random topological CPU runs of the full
//          interleaved 2N-node split DAG (A + B) match unsplit serial reference bit-for-bit!
//   5. ADR-0006 §2.4 + Class A #5/#7: split is OFF by default everywhere (`split_a_sweeps == 0`);
//          opt-in split matches unsplit bit-for-bit; kMutSplitEarlyPub, PURE RHS-associativity
//          kMutSplitRhsOrder (ZERO added constant!), and kMutSintgrlReorder are ALL KILLED!
//   6. ADR-0006 §2.4 + ADR-0001: deadlock-freedom stress on opt-in split queue (workers=1, auto
//          full residency, stress=3 delayed fan-in + check_each_sweep) -> 0 failures, 0 word diffs!
//   7. Dynamic SMEM tile sizing (max_sector_dirs != hardcoded) + automatic global fallback
//          (smem_cap_override=1024 AND force_global_fallback=true -> slots>0, 0 word diffs!).
//   8. ADR-0006 §3.4: single-owner device INSAC/SWSTPC bitwise parity vs host reference across dir &
//          freq, compact 64B/case D2H, CaseMarginRecord, isolated kCaseFailedNonFinite on NaN
//          poisoned slot (healthy peer untouched!), and kConvMutDropIaccur wrong-count mutant killed!
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <queue>
#include <random>
#include <set>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "capsule/capsule.h"
#include "core/lane.h"
#include "core/policy.h"
#include "phys/conv_reduce.h"
#include "phys/transport_point.h"
#include "point/tcase.h"
#include "point/texec.h"
#include "point/tmodel.h"
#include "point/tsolve.h"
#include "sched/dag.h"
#include "sched/sched.h"

namespace swg {
#if defined(SWG_HAVE_CUDA)
struct B1MaskTestOut {
  uint64_t fixed_count = 0;
  uint64_t fixed_diag = 0;
  uint64_t partial_mutant_count = 0;
};
bool run_b1_warp_mask_test(int32_t device_ordinal, B1MaskTestOut* out, std::string* err);
#endif
}  // namespace swg

namespace {

double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

uint32_t fbits(float x) {
  uint32_t u = 0;
  std::memcpy(&u, &x, sizeof(u));
  return u;
}

size_t diff_words(const std::vector<float>& a, const std::vector<float>& b) {
  if (a.size() != b.size()) return std::max(a.size(), b.size());
  size_t d = 0;
  for (size_t i = 0; i < a.size(); ++i)
    if (fbits(a[i]) != fbits(b[i])) ++d;
  return d;
}

struct CheckRec {
  std::string name;
  bool ok = false;
  std::string detail;
};

struct Runner {
  std::vector<CheckRec> recs;
  int failed = 0;

  void check(const std::string& name, bool ok, const std::string& detail) {
    recs.push_back(CheckRec{name, ok, detail});
    if (!ok) ++failed;
    std::printf("%-64s %-4s  %s\n", name.c_str(), ok ? "ok" : "FAIL", detail.c_str());
  }

  bool write_json(const std::string& path) const {
    std::ofstream os(path);
    if (!os) return false;
    os << "{\"pass\":" << (failed == 0 ? "true" : "false") << ",\"total\":" << recs.size() << ",\"failed\":" << failed << ",\"checks\":[\n";
    for (size_t i = 0; i < recs.size(); ++i) {
      std::string det;
      for (char ch : recs[i].detail) {
        if (ch == '"' || ch == '\\') det.push_back('\\');
        det.push_back(ch);
      }
      os << "  {\"name\":\"" << recs[i].name << "\",\"ok\":" << (recs[i].ok ? "true" : "false") << ",\"detail\":\"" << det << "\"}"
         << (i + 1 < recs.size() ? "," : "") << "\n";
    }
    os << "]}\n";
    return true;
  }
};

void extract_cols_host(const swg::TInput& in, std::vector<swg::real>* cols) {
  cols->assign(static_cast<size_t>(swg::kNumCols) * static_cast<size_t>(in.mcgrd), 0.f);
  const int32_t jc[swg::kNumCols] = {in.jhs, in.jubot, in.jpbot, in.jqb, in.jursel, in.jbiph};
  for (int32_t j = 0; j < swg::kNumCols; ++j)
    std::memcpy(&(*cols)[static_cast<size_t>(j) * static_cast<size_t>(in.mcgrd)], in.col(jc[j]),
                static_cast<size_t>(in.mcgrd) * sizeof(swg::real));
}

bool run_solve_case(const swg::TInput& in, const swg::TTables& tab, const std::string& backend, const std::string& executor,
                    const std::string& mapping, const std::string& layout, int32_t iters, int32_t mutant, bool force_fallback,
                    size_t smem_cap, bool enable_ab_split, int32_t workers, int32_t stress, bool check_each_sweep, std::vector<swg::real>* ac2_out,
                    std::vector<swg::real>* cols_out, swg::TExecReport* rep_out, std::string* err) {
  std::unique_ptr<swg::TExec> ex = (backend == "cuda") ? swg::make_texec_cuda() : swg::make_texec_cpu();
  if (!ex) {
    if (err) *err = "backend unavailable: " + backend;
    return false;
  }
  swg::TExecSpec sp;
  sp.ncase = 1;
  sp.tab = &tab;
  sp.spcsig = in.spcsig;
  sp.ac1 = (in.nstatc == 1);
  sp.budget_bytes = swg::transport_budget_bytes(1, in.mcgrd, in.nbins(), sp.ac1);
  sp.executor = executor;
  sp.mapping = mapping;
  sp.layout = layout;
  sp.force_global_fallback = force_fallback;
  sp.smem_cap_override = smem_cap;
  sp.enable_ab_split = enable_ab_split;
  sp.workers = workers;
  sp.stress = stress;
  sp.check_each_sweep = check_each_sweep;
  if (!ex->create(sp, err)) return false;

  std::vector<swg::real> cols0;
  extract_cols_host(in, &cols0);
  if (!ex->upload_state(0, in.ac2, sp.ac1 ? in.ac1 : nullptr, err) || !ex->upload_cols(0, cols0.data(), err)) return false;

  swg::TSolveConfig cfg;
  cfg.force_iterations = iters;
  cfg.kernel_mutant = mutant;
  swg::TSolver solver(in, tab, ex.get(), cfg, 1);
  if (!solver.begin(err)) return false;
  for (int it = 0; it < iters; ++it) {
    if (!solver.begin_iteration(err)) return false;
    for (int s = 0; s < 4; ++s) {
      if (!solver.sweep(s, err)) return false;
    }
    if (!solver.end_iteration(err)) return false;
  }
  if (!solver.finish(err)) return false;

  ac2_out->assign(static_cast<size_t>(in.mcgrd) * static_cast<size_t>(in.nbins()), 0.f);
  cols_out->assign(static_cast<size_t>(swg::kNumCols) * static_cast<size_t>(in.mcgrd), 0.f);
  if (!ex->download_state(0, ac2_out->data(), nullptr, cols_out->data(), err)) return false;
  if (rep_out) *rep_out = ex->report();
  return true;
}

// =========================================================================
// Class A #4: Real Execution-Instrumented Access Tracer (TraceLane) +
//             Exact Bitset DAG Transitive Reachability Conflict Auditor
// =========================================================================

struct ElemVer {
  uint32_t version = 0;
  int32_t last_writer_node = -1;
  int32_t last_writer_rank = -1;
  int32_t last_writer_phase = -1;
  std::vector<int32_t> readers_since_write;
};

struct ObservedAccessKey {
  std::string branch;
  std::string resource;
  std::string alias_group;
  bool is_write = false;
  bool operator<(const ObservedAccessKey& o) const {
    if (branch != o.branch) return branch < o.branch;
    if (resource != o.resource) return resource < o.resource;
    if (alias_group != o.alias_group) return alias_group < o.alias_group;
    return is_write < o.is_write;
  }
};

struct ObservedAccessStats {
  uint64_t count = 0;
  bool saw_prior_version = false;   // version == 0 && last_writer == -1
  bool saw_same_visit = false;      // last_writer == cur_node
  bool saw_upwind_writer = false;   // last_writer >= 0 && last_writer != cur_node
  bool rank_order_viol = false;     // last_writer_rank >= cur_rank on cross-node read
  uintptr_t sample_addr = 0;
  int64_t sample_k = -1;
  std::set<int32_t> access_phases;
  std::set<int32_t> same_visit_writer_phases;
  std::unordered_set<uintptr_t> unique_addrs;
  uint64_t smem_seen_bits[128] = {};
};

struct DepPairHash {
  size_t operator()(const std::pair<int32_t, int32_t>& p) const {
    return (static_cast<size_t>(static_cast<uint32_t>(p.first)) << 32) ^ static_cast<size_t>(static_cast<uint32_t>(p.second));
  }
};

struct FastTraceKey {
  const char* branch = nullptr;
  const char* field = nullptr;
  const char* alias = nullptr;
  bool is_write = false;
  bool operator==(const FastTraceKey& o) const {
    return branch == o.branch && field == o.field && alias == o.alias && is_write == o.is_write;
  }
};

struct FastTraceKeyHash {
  size_t operator()(const FastTraceKey& k) const {
    size_t h = reinterpret_cast<uintptr_t>(k.branch);
    h ^= reinterpret_cast<uintptr_t>(k.field) * 0x9e3779b97f4a7c15ULL;
    h ^= reinterpret_cast<uintptr_t>(k.alias) * 0xbf58476d1ce4e5b9ULL;
    return h ^ static_cast<size_t>(k.is_write);
  }
};

struct TraceCollector {
  uintptr_t ac2_lo = 0, ac2_hi = 0;
  uintptr_t cols_lo = 0, cols_hi = 0;
  uintptr_t smem1_lo = 0, smem1_hi = 0;
  uintptr_t smem2_lo = 0, smem2_hi = 0;
  std::vector<ElemVer> ac2_ver;
  std::vector<ElemVer> cols_ver;
  std::vector<ElemVer> smem1_ver;
  std::vector<ElemVer> smem2_ver;
  std::unordered_map<uintptr_t, ElemVer> other_ver;

  int32_t cur_node = -1;
  int32_t cur_rank = -1;
  int32_t cur_phase = -1;
  const char* cur_branch_ptr = "";
  std::string cur_branch;
  std::set<std::string> branches_seen;
  std::map<ObservedAccessKey, ObservedAccessStats> access_summary;
  std::unordered_map<FastTraceKey, ObservedAccessStats*, FastTraceKeyHash> fast_stats;
  std::unordered_set<std::pair<int32_t, int32_t>, DepPairHash> obs_raw, obs_war, obs_waw;
  uint64_t total_events = 0;

  void init(const swg::real* ac2_ptr, size_t ac2_n, const swg::real* cols_ptr, size_t cols_n, const swg::real* s1 = nullptr,
            size_t s1_n = 0, const swg::real* s2 = nullptr, size_t s2_n = 0) {
    ac2_lo = reinterpret_cast<uintptr_t>(ac2_ptr);
    ac2_hi = ac2_lo + ac2_n * sizeof(swg::real);
    cols_lo = reinterpret_cast<uintptr_t>(cols_ptr);
    cols_hi = cols_lo + cols_n * sizeof(swg::real);
    smem1_lo = s1 ? reinterpret_cast<uintptr_t>(s1) : 0;
    smem1_hi = s1 ? (smem1_lo + s1_n * sizeof(swg::real)) : 0;
    smem2_lo = s2 ? reinterpret_cast<uintptr_t>(s2) : 0;
    smem2_hi = s2 ? (smem2_lo + s2_n * sizeof(swg::real)) : 0;
    ac2_ver.assign(ac2_n, ElemVer{});
    cols_ver.assign(cols_n, ElemVer{});
    smem1_ver.assign(s1_n, ElemVer{});
    smem2_ver.assign(s2_n, ElemVer{});
    other_ver.clear();
    obs_raw.clear();
    obs_war.clear();
    obs_waw.clear();
    branches_seen.clear();
    access_summary.clear();
    fast_stats.clear();
    total_events = 0;
    cur_phase = -1;
    cur_branch_ptr = "";
    cur_branch.clear();
  }

  void begin_node(int32_t node_id, int32_t serial_rank) {
    cur_node = node_id;
    cur_rank = serial_rank;
    cur_phase = -1;
    cur_branch_ptr = "";
    cur_branch.clear();
    // Reset worker-private SMEM versions between tasks (disjoint SMEM slices per worker on GPU),
    // while keeping ALL shared global memory versions (AC2, COMPDA, tables) persistent!
    for (auto& e : smem1_ver) {
      e.version = 0;
      e.last_writer_node = -1;
      e.last_writer_rank = -1;
      e.last_writer_phase = -1;
      e.readers_since_write.clear();
    }
    for (auto& e : smem2_ver) {
      e.version = 0;
      e.last_writer_node = -1;
      e.last_writer_rank = -1;
      e.last_writer_phase = -1;
      e.readers_since_write.clear();
    }
  }

  ElemVer& slot_for(uintptr_t addr, int32_t* smem_idx_out) {
    if (smem_idx_out) *smem_idx_out = -1;
    if (addr >= ac2_lo && addr < ac2_hi) {
      return ac2_ver[static_cast<size_t>((addr - ac2_lo) / sizeof(swg::real))];
    }
    if (addr >= cols_lo && addr < cols_hi) {
      return cols_ver[static_cast<size_t>((addr - cols_lo) / sizeof(swg::real))];
    }
    if (smem1_lo != 0 && addr >= smem1_lo && addr < smem1_hi) {
      const size_t idx = static_cast<size_t>((addr - smem1_lo) / sizeof(swg::real));
      if (smem_idx_out) *smem_idx_out = static_cast<int32_t>(idx);
      return smem1_ver[idx];
    }
    if (smem2_lo != 0 && addr >= smem2_lo && addr < smem2_hi) {
      const size_t idx = static_cast<size_t>((addr - smem2_lo) / sizeof(swg::real));
      if (smem_idx_out) *smem_idx_out = static_cast<int32_t>(idx);
      return smem2_ver[idx];
    }
    return other_ver[addr];
  }

  void record_branch(const char* b) {
    cur_branch_ptr = b ? b : "";
    cur_branch = cur_branch_ptr;
    if (!cur_branch.empty()) branches_seen.insert(cur_branch);
  }

  void record_phase(int32_t ph) { cur_phase = ph; }

  ObservedAccessStats& stats_for(const char* field, const char* alias, bool wr) {
    const FastTraceKey fk{cur_branch_ptr, field ? field : "", alias ? alias : "", wr};
    auto it = fast_stats.find(fk);
    if (it != fast_stats.end()) return *(it->second);
    ObservedAccessKey key{cur_branch, fk.field, fk.alias, wr};
    ObservedAccessStats& st = access_summary[key];
    fast_stats.emplace(fk, &st);
    return st;
  }

  void record_access(const char* field, const char* alias, uintptr_t addr, int64_t point_k, bool is_read, bool is_write) {
    ++total_events;
    int32_t smem_idx = -1;
    ElemVer& ev = slot_for(addr, &smem_idx);
    auto record_dir = [&](bool wr) {
      ObservedAccessStats& st = stats_for(field, alias, wr);
      ++st.count;
      if (st.sample_addr == 0) {
        st.sample_addr = addr;
        st.sample_k = point_k;
      }
      if (cur_phase >= 0) st.access_phases.insert(cur_phase);
      if (smem_idx >= 0 && smem_idx < 8192) {
        const uint64_t bit = UINT64_C(1) << (static_cast<uint32_t>(smem_idx) & 63u);
        uint64_t& word = st.smem_seen_bits[static_cast<size_t>(smem_idx) >> 6];
        if ((word & bit) == 0ull) {
          word |= bit;
          st.unique_addrs.insert(addr);
        }
      } else if (st.unique_addrs.size() < 4096) {
        st.unique_addrs.insert(addr);
      }
      if (!wr) {
        if (ev.last_writer_node < 0 && ev.version == 0) {
          st.saw_prior_version = true;
        } else if (ev.last_writer_node == cur_node) {
          st.saw_same_visit = true;
          if (ev.last_writer_phase >= 0) st.same_visit_writer_phases.insert(ev.last_writer_phase);
        } else {
          st.saw_upwind_writer = true;
          if (ev.last_writer_rank >= cur_rank) st.rank_order_viol = true;
          obs_raw.emplace(ev.last_writer_node, cur_node);
        }
        if (ev.readers_since_write.empty() || ev.readers_since_write.back() != cur_node)
          ev.readers_since_write.push_back(cur_node);
      } else {
        for (int32_t r : ev.readers_since_write) {
          if (r != cur_node) obs_war.emplace(r, cur_node);
        }
        if (ev.last_writer_node >= 0 && ev.last_writer_node != cur_node) {
          obs_waw.emplace(ev.last_writer_node, cur_node);
        }
        ev.readers_since_write.clear();
        ++ev.version;
        ev.last_writer_node = cur_node;
        ev.last_writer_rank = cur_rank;
        ev.last_writer_phase = cur_phase;
        st.saw_same_visit = true;
      }
    };
    if (is_read) record_dir(false);
    if (is_write) record_dir(true);
  }
};

struct TraceLane : swg::SerialLane {
  static constexpr bool kTrace = true;
  TraceCollector* tc = nullptr;
  void trace_branch(const char* b) const {
    if (tc) tc->record_branch(b);
  }
  void trace_phase(int32_t ph) const {
    if (tc) tc->record_phase(ph);
  }
  void trace_access(const char* field, const char* alias, uintptr_t addr, int64_t point_k, bool is_read, bool is_write) const {
    if (tc) tc->record_access(field, alias, addr, point_k, is_read, is_write);
  }
};

// Verify EVERY dynamically observed execution trace event against BranchMeta:
//   - resource, alias_group, read/write direction
//   - STRICT resolved epoch enforcement (NEVER accept same-visit writes when declared prior-sweep!)
//   - STRICT producer_phase & ScratchDecl [born_phase, dead_phase] enforcement
//   - Element-level SMEM tracing granularity (>= 32 resolved element addresses per SMEM resource)
//   - Rank monotonicity on cross-node upwind reads
bool verify_trace_binding_real(const std::vector<swg::phys::BranchMeta>& metas, const TraceCollector& tc,
                               const std::vector<std::string>& required_branches, std::string* why) {
  std::unordered_map<std::string, const swg::phys::BranchMeta*> by_name;
  for (const auto& bm : metas) {
    if (!bm.branch_name || !bm.provenance || bm.n_accesses <= 0 || !bm.accesses) {
      if (why) *why = "malformed BranchMeta entry";
      return false;
    }
    by_name[bm.branch_name] = &bm;
  }
  for (const auto& req : required_branches) {
    if (!tc.branches_seen.count(req)) {
      if (why) *why = "required branch never executed in trace: " + req;
      return false;
    }
  }
  if (tc.access_summary.empty()) {
    if (why) *why = "empty execution trace";
    return false;
  }
  for (const auto& kv : tc.access_summary) {
    const ObservedAccessKey& obs = kv.first;
    const ObservedAccessStats& st = kv.second;
    auto it = by_name.find(obs.branch);
    if (it == by_name.end()) {
      if (why) *why = "executed branch missing from BranchMeta: " + obs.branch;
      return false;
    }
    const swg::phys::BranchMeta* m = it->second;
    const swg::phys::AccessDecl* matched = nullptr;
    for (int32_t i = 0; i < m->n_accesses; ++i) {
      const auto& a = m->accesses[i];
      const bool dir_ok = obs.is_write ? a.is_write : a.is_read;
      if (dir_ok && std::string(a.resource) == obs.resource && std::string(a.alias_group) == obs.alias_group) {
        matched = &a;
        break;
      }
    }
    if (!matched) {
      if (why)
        *why = "undeclared " + std::string(obs.is_write ? "WRITE" : "READ") + " '" + obs.resource + "' (alias '" + obs.alias_group +
               "') in branch '" + obs.branch + "'";
      return false;
    }
    const swg::phys::ScratchDecl* sdecl = nullptr;
    if (m->scratch && m->n_scratch > 0) {
      for (int32_t si = 0; si < m->n_scratch; ++si) {
        if (std::string(m->scratch[si].buffer) == obs.resource) {
          sdecl = &m->scratch[si];
          break;
        }
      }
    }
    // Element-level SMEM resolution check: SMEM.* MUST trace per-element addresses, NEVER a collapsed base pointer!
    if (obs.resource.rfind("SMEM.", 0) == 0) {
      if (!sdecl) {
        if (why) *why = "SMEM resource '" + obs.resource + "' missing ScratchDecl in '" + obs.branch + "'";
        return false;
      }
      if (st.unique_addrs.size() < 32) {
        if (why)
          *why = "collapsed SMEM trace for '" + obs.resource + "' in '" + obs.branch +
                 "' (unique_addrs=" + std::to_string(st.unique_addrs.size()) + " < 32)";
        return false;
      }
      for (int32_t ph : st.access_phases) {
        if (ph < sdecl->first_phase || ph > sdecl->last_phase) {
          if (why)
            *why = "SMEM phase window violation for '" + obs.resource + "' in '" + obs.branch + "' (phase=" + std::to_string(ph) + ")";
          return false;
        }
      }
    }
    // Check write phase binding
    if (obs.is_write) {
      if (matched->producer_phase >= 0) {
        if (st.access_phases.empty()) {
          if (why) *why = "write missing traced phase for '" + obs.resource + "' in '" + obs.branch + "'";
          return false;
        }
        if (sdecl) {
          if (!st.access_phases.count(matched->producer_phase)) {
            if (why) *why = "scratch write producer_phase mismatch for '" + obs.resource + "' in '" + obs.branch + "'";
            return false;
          }
        } else {
          for (int32_t ph : st.access_phases) {
            if (ph != matched->producer_phase) {
              if (why)
                *why = "write producer_phase mismatch for '" + obs.resource + "' in '" + obs.branch + "' (observed=" + std::to_string(ph) +
                       " declared=" + std::to_string(matched->producer_phase) + ")";
              return false;
            }
          }
        }
      }
    } else {
      // Check resolved version/epoch, producer_phase & rank monotonicity on reads
      if (st.rank_order_viol) {
        if (why) *why = "rank violation on read '" + obs.resource + "' in '" + obs.branch + "'";
        return false;
      }
      if (matched->producer_epoch == swg::phys::EpochKind::kPriorSweep || matched->producer_epoch == swg::phys::EpochKind::kDepthEpoch ||
          matched->producer_epoch == swg::phys::EpochKind::kImmutableSpec || matched->producer_epoch == swg::phys::EpochKind::kStepEntry) {
        if (st.saw_upwind_writer) {
          if (why)
            *why = "epoch violation: expected immutable/prior-sweep read for '" + obs.resource + "' in '" + obs.branch +
                   "' but saw same-sweep upwind writer";
          return false;
        }
        if (st.saw_same_visit) {
          if (why)
            *why = "epoch violation: expected immutable/prior-sweep read for '" + obs.resource + "' in '" + obs.branch +
                   "' but saw same-visit writer";
          return false;
        }
        if (!st.saw_prior_version) {
          if (why) *why = "epoch violation: prior-sweep/immutable read never observed prior version for '" + obs.resource + "'";
          return false;
        }
      } else if (matched->producer_epoch == swg::phys::EpochKind::kSameVisit) {
        if (st.saw_upwind_writer) {
          if (why) *why = "same-visit scratch read saw cross-node writer for '" + obs.resource + "' in '" + obs.branch + "'";
          return false;
        }
        if (st.saw_prior_version) {
          if (why) *why = "same-visit scratch read saw uninitialized prior version for '" + obs.resource + "' in '" + obs.branch + "'";
          return false;
        }
        if (!st.saw_same_visit) {
          if (why) *why = "same-visit read never observed same-visit writer for '" + obs.resource + "' in '" + obs.branch + "'";
          return false;
        }
        if (matched->producer_phase >= 0) {
          if (!st.same_visit_writer_phases.count(matched->producer_phase)) {
            if (why) *why = "same-visit read producer_phase mismatch for '" + obs.resource + "' in '" + obs.branch + "'";
            return false;
          }
          for (int32_t wph : st.same_visit_writer_phases) {
            if (sdecl) {
              if (wph < sdecl->first_phase || wph > sdecl->last_phase) {
                if (why) *why = "same-visit scratch writer phase out of ScratchDecl window for '" + obs.resource + "'";
                return false;
              }
            } else if (wph != matched->producer_phase) {
              if (why) *why = "same-visit non-scratch writer phase mismatch for '" + obs.resource + "'";
              return false;
            }
          }
        }
      } else if (matched->producer_epoch == swg::phys::EpochKind::kSerialUpwind) {
        if (st.saw_same_visit) {
          if (why) *why = "serial-upwind read saw same-visit writer for '" + obs.resource + "' in '" + obs.branch + "'";
          return false;
        }
      }
    }
  }
  return true;
}

// Exact bitset transitive reachability over ANY DAG `adj` (size V).
struct ExactDagReach {
  int32_t V = 0;
  size_t words = 0;
  bool acyclic = false;
  std::vector<int32_t> topo;
  std::vector<uint64_t> bits;  // [V * words]

  void build(int32_t n_nodes, const std::vector<std::vector<int32_t>>& adj) {
    V = n_nodes;
    words = (static_cast<size_t>(V) + 63u) / 64u;
    std::vector<int32_t> indeg(static_cast<size_t>(V), 0);
    for (int32_t u = 0; u < V; ++u)
      for (int32_t v : adj[static_cast<size_t>(u)]) ++indeg[static_cast<size_t>(v)];
    topo.clear();
    topo.reserve(static_cast<size_t>(V));
    std::queue<int32_t> q;
    for (int32_t u = 0; u < V; ++u)
      if (indeg[static_cast<size_t>(u)] == 0) q.push(u);
    while (!q.empty()) {
      const int32_t u = q.front();
      q.pop();
      topo.push_back(u);
      for (int32_t v : adj[static_cast<size_t>(u)])
        if (--indeg[static_cast<size_t>(v)] == 0) q.push(v);
    }
    acyclic = (static_cast<int32_t>(topo.size()) == V);
    bits.assign(static_cast<size_t>(V) * words, 0ull);
    if (!acyclic) return;
    // Reverse topological pass: reach[u] = {u} U union_{v in adj[u]} reach[v]
    for (int32_t ti = V - 1; ti >= 0; --ti) {
      const int32_t u = topo[static_cast<size_t>(ti)];
      uint64_t* ru = bits.data() + static_cast<size_t>(u) * words;
      ru[static_cast<size_t>(u) >> 6] |= (UINT64_C(1) << (static_cast<uint32_t>(u) & 63u));
      for (int32_t v : adj[static_cast<size_t>(u)]) {
        const uint64_t* rv = bits.data() + static_cast<size_t>(v) * words;
        for (size_t w = 0; w < words; ++w) ru[w] |= rv[w];
      }
    }
  }

  bool can_reach(int32_t u, int32_t v) const {
    if (!acyclic || u < 0 || u >= V || v < 0 || v >= V) return false;
    return ((bits[static_cast<size_t>(u) * words + (static_cast<size_t>(v) >> 6)] >> (static_cast<uint32_t>(v) & 63u)) & UINT64_C(1)) != 0ull;
  }
};

// Audit ANY explicit DAG against observed RAW, WAR, and WAW dependency pairs using EXACT can_reach(u, v)!
struct ConflictAuditRes {
  bool acyclic = false;
  int64_t raw_checked = 0, war_checked = 0, waw_checked = 0;
  int64_t raw_viol = 0, war_viol = 0, waw_viol = 0;
};

ConflictAuditRes audit_dag_exact_conflicts(int32_t V, const std::vector<std::vector<int32_t>>& adj,
                                           const std::unordered_set<std::pair<int32_t, int32_t>, DepPairHash>& obs_raw,
                                           const std::unordered_set<std::pair<int32_t, int32_t>, DepPairHash>& obs_war,
                                           const std::unordered_set<std::pair<int32_t, int32_t>, DepPairHash>& obs_waw) {
  ExactDagReach reach;
  reach.build(V, adj);
  ConflictAuditRes r;
  r.acyclic = reach.acyclic;
  for (const auto& e : obs_raw) {
    ++r.raw_checked;
    if (!reach.can_reach(e.first, e.second)) ++r.raw_viol;
  }
  for (const auto& e : obs_war) {
    ++r.war_checked;
    if (!reach.can_reach(e.first, e.second)) ++r.war_viol;
  }
  for (const auto& e : obs_waw) {
    ++r.waw_checked;
    if (!reach.can_reach(e.first, e.second)) ++r.waw_viol;
  }
  return r;
}

// Explicit 2N-node split DAG builder (node i = A(i), node N + i = B(i)) for one sweep.
struct SplitDag {
  int32_t n = 0;
  std::vector<std::vector<int32_t>> adj;
  std::vector<int32_t> indeg;
};

SplitDag build_split_dag(const swg::TTables& tab, int s, bool include_ab_edge) {
  SplitDag res;
  const auto& geom = tab.level_geom[s];
  const auto& sc = tab.exec_sched[s];
  const int32_t N = static_cast<int32_t>(geom.size());
  res.n = N;
  res.adj.assign(static_cast<size_t>(2 * N), {});
  res.indeg.assign(static_cast<size_t>(2 * N), 0);

  if (!sc.succ2.empty()) {
    for (int32_t u = 0; u < N; ++u) {
      for (int e = 0; e < 2; ++e) {
        const int32_t v = sc.succ2[static_cast<size_t>(2 * u + e)];
        if (v >= 0 && v < N) {
          res.adj[static_cast<size_t>(N + u)].push_back(N + v);
          ++res.indeg[static_cast<size_t>(N + v)];
        }
      }
    }
  } else {
    for (int32_t u = 0; u < N; ++u) {
      for (int32_t p = sc.succ_ptr[static_cast<size_t>(u)]; p < sc.succ_ptr[static_cast<size_t>(u + 1)]; ++p) {
        const int32_t v = sc.succ[static_cast<size_t>(p)];
        if (v >= 0 && v < N) {
          res.adj[static_cast<size_t>(N + u)].push_back(N + v);
          ++res.indeg[static_cast<size_t>(N + v)];
        }
      }
    }
  }
  if (include_ab_edge) {
    for (int32_t i = 0; i < N; ++i) {
      res.adj[static_cast<size_t>(i)].push_back(N + i);
      ++res.indeg[static_cast<size_t>(N + i)];
    }
  }
  return res;
}

// Execute one full non-predictor split sweep (all A(i) then all B(i) in level order) under TraceLane
// to collect REAL runtime access traces, resolved versions/writers, and observed RAW/WAR/WAW edges.
void trace_real_split_sweep(const swg::TInput& in, const swg::TTables& tab, int s, bool include_synthetic_dry, bool with_ac1,
                            TraceCollector* tc) {
  const int32_t np = tab.npoint, mdc = tab.mdc, msc = tab.msc, nb = mdc * msc;
  std::vector<swg::real> ac2(in.ac2, in.ac2 + static_cast<size_t>(np) * static_cast<size_t>(nb));
  std::vector<swg::real> ac1;
  if (with_ac1) {
    if (in.ac1) ac1.assign(in.ac1, in.ac1 + static_cast<size_t>(np) * static_cast<size_t>(nb));
    else ac1 = ac2;
  }
  std::vector<swg::real> cols;
  extract_cols_host(in, &cols);
  std::vector<swg::TTaskState> tstate_copy = tab.level_state[s];
  if (include_synthetic_dry && !tstate_copy.empty()) {
    // Ensure at least one dry task executes through split_b.dry_exit even if deck has 0 dry cells
    bool has_dry = false;
    for (const auto& ts : tstate_copy)
      if (ts.flags & swg::kTDry) has_dry = true;
    if (!has_dry) tstate_copy.back().flags |= swg::kTDry;
  }

  swg::CaseState cs{};
  cs.params = tab.params;
  cs.params.predictor = 0;
  cs.params.stop_after = swg::kPhAll;
  if (with_ac1) {
    cs.params.nstatc = 1;
    cs.params.rdtim = 1.0 / 600.0;
  }
  cs.predictor = 0;
  cs.first_diag_packed = swg::kNoDiagPacked;

  const int32_t ndir = tab.max_sector_dirs > 0 ? tab.max_sector_dirs : 1;
  const int32_t smem_reals = (4 * ndir + 3) * msc;
  std::vector<swg::real> smem_buf(static_cast<size_t>(smem_reals), 0.f);
  std::vector<swg::real> split_a_tmp(static_cast<size_t>(3 * msc), 0.f);

  swg::TViews v{};
  v.ac2 = ac2.data();
  v.ac1 = with_ac1 ? ac1.data() : nullptr;
  v.cols = cols.data();
  v.cases = &cs;
  v.kwave = tab.kwave.data();
  v.cgo = tab.cgo.data();
  v.sinh2 = tab.sinh2.data();
  v.cloc = tab.cloc.data();
  v.cgo_div_cloc = tab.cgo_div_cloc.data();
  v.spcsig = in.spcsig;
  v.sigpow = tab.sigpow.data();
  v.ecos = tab.ecos.data();
  v.esin = tab.esin.data();
  v.npoint = np;
  v.mdc = mdc;
  v.msc = msc;
  v.nbins = nb;
  v.smem_ndir = ndir;
  v.smem_reals = smem_reals;

  const swg::CaseHandle ch{0, 0, 0};
  // Advance 1 real untraced predictor iteration (sweeps 0..3) so interior AC2 has authentic
  // post-iter-1 wave energy before tracing the non-predictor split sweep (matching production iter >= 2,
  // exercising BOTH etot > 0 SINTGRL paths [all 3*msc SMEM elements] AND Thomas/RESCALE!).
  {
    swg::SerialLane warm_lane;
    using WarmUnsplitFn = swg::phys::TransportPointFn<swg::DirFast, swg::StrictProfile, swg::NoSpill, swg::SharedGroup, true, false>;
    cs.predictor = (in.nstatc == 0 && in.icond != 4) ? 1 : 0;
    cs.params.predictor = cs.predictor;
    for (int ws_i = 0; ws_i < 4; ++ws_i) {
      v.geom = tab.level_geom[ws_i].data();
      v.tstate = tab.level_state[ws_i].data();
      v.ntasks = static_cast<int32_t>(tab.level_geom[ws_i].size());
      v.sweep = ws_i;
      for (int32_t i = 0; i < v.ntasks; ++i) {
        auto ws = WarmUnsplitFn::make_workspace(v, -1, smem_buf.data());
        WarmUnsplitFn::run(v, ch, swg::TaskHandle{i, v.geom[i].rank, -1}, ws, warm_lane);
      }
    }
    cs.predictor = 0;
    cs.params.predictor = 0;
  }

  v.geom = tab.level_geom[s].data();
  v.tstate = tstate_copy.data();
  v.ntasks = static_cast<int32_t>(tab.level_geom[s].size());
  v.sweep = s;

  tc->init(ac2.data(), ac2.size(), cols.data(), cols.size(), smem_buf.data(), smem_buf.size(), split_a_tmp.data(), split_a_tmp.size());
  TraceLane lane;
  lane.tc = tc;
  using SplitBFn = swg::phys::TransportPointFn<swg::DirFast, swg::StrictProfile, swg::NoSpill, swg::SharedGroup, true, true>;
  const int32_t N = v.ntasks;

  // Node A(i): 0 .. N-1
  for (int32_t i = 0; i < N; ++i) {
    if (v.tstate[i].flags & (swg::kTDry | swg::kTNoUpwind | swg::kTNoBins)) continue;
    tc->begin_node(i, v.geom[i].rank);
    const int64_t kown = v.geom[i].k[0] - 1;
    swg::phys::detail::run_split_a_task<swg::DirFast, swg::StrictProfile>(v, v.geom[i], cs, 0, 0, kown, split_a_tmp.data(), lane);
  }
  // Node B(i): N .. 2N-1 (in level order, guaranteed topological order of sweep DAG)
  for (int32_t i = 0; i < N; ++i) {
    tc->begin_node(N + i, v.geom[i].rank);
    auto ws = SplitBFn::make_workspace(v, -1, smem_buf.data());
    SplitBFn::run(v, ch, swg::TaskHandle{i, v.geom[i].rank, -1}, ws, lane);
  }
}

// Run CPU split 2N-node DAG in either shuffled-within-level or random topological interleaved order!
bool run_cpu_split_dag_order(const swg::TInput& in, const swg::TTables& tab, int32_t iters, bool random_topo, uint32_t seed,
                             std::vector<swg::real>* ac2_out, std::vector<swg::real>* cols_out,
                             unsigned long long cnt_out[swg::kTNumCounters]) {
  const int32_t np = tab.npoint, mdc = tab.mdc, msc = tab.msc, nb = mdc * msc;
  ac2_out->assign(in.ac2, in.ac2 + static_cast<size_t>(np) * static_cast<size_t>(nb));
  extract_cols_host(in, cols_out);
  std::vector<swg::real> ac1_vec;
  if (in.nstatc == 1 && in.ac1) ac1_vec.assign(in.ac1, in.ac1 + static_cast<size_t>(np) * static_cast<size_t>(nb));

  swg::CaseState cs{};
  cs.logical_id = 0;
  cs.resident_slot = 0;
  cs.group_id = 0;
  cs.params = tab.params;
  cs.first_diag_packed = swg::kNoDiagPacked;

  const int32_t ndir = tab.max_sector_dirs > 0 ? tab.max_sector_dirs : 1;
  const int32_t smem_reals = (4 * ndir + 3) * msc;
  std::vector<swg::real> smem_buf(static_cast<size_t>(smem_reals), 0.f);
  std::vector<swg::real> split_a_tmp(static_cast<size_t>(3 * msc), 0.f);

  std::mt19937 rng(seed);
  swg::SerialLane lane;

  using UnsplitFn = swg::phys::TransportPointFn<swg::DirFast, swg::StrictProfile, swg::NoSpill, swg::SharedGroup, true, false>;
  using SplitBFn = swg::phys::TransportPointFn<swg::DirFast, swg::StrictProfile, swg::NoSpill, swg::SharedGroup, true, true>;

  for (int it = 0; it < iters; ++it) {
    for (int32_t zc : in.zero_cols) {
      int32_t slot_c = -1;
      const int32_t jc[swg::kNumCols] = {in.jhs, in.jubot, in.jpbot, in.jqb, in.jursel, in.jbiph};
      for (int32_t j = 0; j < swg::kNumCols; ++j)
        if (jc[j] == zc) slot_c = j;
      if (slot_c >= 0) {
        std::fill(cols_out->begin() + static_cast<size_t>(slot_c) * static_cast<size_t>(np),
                  cols_out->begin() + static_cast<size_t>(slot_c + 1) * static_cast<size_t>(np), 0.f);
      }
    }
    const int32_t pred = (in.nstatc == 0 && in.icond != 4 && it == 0) ? 1 : 0;
    cs.predictor = pred;
    cs.params.predictor = pred;
    cs.params.stop_after = swg::kPhAll;

    for (int s = 0; s < 4; ++s) {
      swg::TViews v{};
      v.ac2 = ac2_out->data();
      v.ac1 = ac1_vec.empty() ? nullptr : ac1_vec.data();
      v.cols = cols_out->data();
      v.cases = &cs;
      v.kwave = tab.kwave.data();
      v.cgo = tab.cgo.data();
      v.sinh2 = tab.sinh2.data();
      v.cloc = tab.cloc.data();
      v.cgo_div_cloc = tab.cgo_div_cloc.data();
      v.spcsig = in.spcsig;
      v.sigpow = tab.sigpow.data();
      v.ecos = tab.ecos.data();
      v.esin = tab.esin.data();
      v.geom = tab.level_geom[s].data();
      v.tstate = tab.level_state[s].data();
      v.npoint = np;
      v.mdc = mdc;
      v.msc = msc;
      v.nbins = nb;
      v.ntasks = static_cast<int32_t>(tab.level_geom[s].size());
      v.sweep = s;
      v.smem_ndir = ndir;
      v.smem_reals = smem_reals;

      const swg::CaseHandle ch{0, 0, 0};
      const int32_t N = v.ntasks;
      if (pred != 0) {
        const auto& sc = tab.exec_sched[s];
        for (int32_t l = 0; l < sc.nlevels(); ++l) {
          std::vector<int32_t> ord;
          for (int32_t t = sc.level_ptr[static_cast<size_t>(l)]; t < sc.level_ptr[static_cast<size_t>(l + 1)]; ++t) ord.push_back(t);
          std::shuffle(ord.begin(), ord.end(), rng);
          for (int32_t itask : ord) {
            auto ws = UnsplitFn::make_workspace(v, -1, smem_buf.data());
            UnsplitFn::run(v, ch, swg::TaskHandle{itask, v.geom[itask].rank, -1}, ws, lane);
          }
        }
      } else if (!random_topo) {
        std::vector<int32_t> a_ord(static_cast<size_t>(N));
        for (int32_t i = 0; i < N; ++i) a_ord[static_cast<size_t>(i)] = i;
        std::shuffle(a_ord.begin(), a_ord.end(), rng);
        for (int32_t itask : a_ord) {
          const int32_t fl = v.tstate[itask].flags;
          if (fl & (swg::kTDry | swg::kTNoUpwind | swg::kTNoBins)) continue;
          const int64_t kown = v.geom[itask].k[0] - 1;
          swg::phys::detail::run_split_a_task<swg::DirFast, swg::StrictProfile>(v, v.geom[itask], cs, 0, 0, kown, split_a_tmp.data(), lane);
        }
        const auto& sc = tab.exec_sched[s];
        for (int32_t l = 0; l < sc.nlevels(); ++l) {
          std::vector<int32_t> ord;
          for (int32_t t = sc.level_ptr[static_cast<size_t>(l)]; t < sc.level_ptr[static_cast<size_t>(l + 1)]; ++t) ord.push_back(t);
          std::shuffle(ord.begin(), ord.end(), rng);
          for (int32_t itask : ord) {
            auto ws = SplitBFn::make_workspace(v, -1, smem_buf.data());
            SplitBFn::run(v, ch, swg::TaskHandle{itask, v.geom[itask].rank, -1}, ws, lane);
          }
        }
      } else {
        SplitDag dag = build_split_dag(tab, s, true);
        std::vector<int32_t> deg = dag.indeg;
        std::vector<int32_t> ready;
        ready.reserve(static_cast<size_t>(2 * N));
        for (int32_t u = 0; u < 2 * N; ++u)
          if (deg[static_cast<size_t>(u)] == 0) ready.push_back(u);
        int32_t done = 0;
        while (!ready.empty()) {
          std::uniform_int_distribution<size_t> dist(0, ready.size() - 1);
          const size_t pick = dist(rng);
          const int32_t u = ready[pick];
          ready[pick] = ready.back();
          ready.pop_back();
          if (u < N) {
            const int32_t fl = v.tstate[u].flags;
            if (!(fl & (swg::kTDry | swg::kTNoUpwind | swg::kTNoBins))) {
              const int64_t kown = v.geom[u].k[0] - 1;
              swg::phys::detail::run_split_a_task<swg::DirFast, swg::StrictProfile>(v, v.geom[u], cs, 0, 0, kown, split_a_tmp.data(), lane);
            }
          } else {
            const int32_t itask = u - N;
            auto ws = SplitBFn::make_workspace(v, -1, smem_buf.data());
            SplitBFn::run(v, ch, swg::TaskHandle{itask, v.geom[itask].rank, -1}, ws, lane);
          }
          ++done;
          for (int32_t nxt : dag.adj[static_cast<size_t>(u)]) {
            if (--deg[static_cast<size_t>(nxt)] == 0) ready.push_back(nxt);
          }
        }
        if (done != 2 * N) return false;
      }
    }
  }
  std::memcpy(cnt_out, cs.counters, swg::kTNumCounters * sizeof(unsigned long long));
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  std::string cap_sordup, cap_bsbt, cap_rot, json_out;
  bool run_cuda = false;
  int32_t device = 0;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto next = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : ""; };
    if (a == "--capsule") cap_sordup = next();
    else if (a == "--bsbt-capsule") cap_bsbt = next();
    else if (a == "--rot-capsule") cap_rot = next();
    else if (a == "--cuda") run_cuda = true;
    else if (a == "--device") device = std::atoi(next().c_str());
    else if (a == "--json") json_out = next();
    else {
      std::fprintf(stderr, "unknown arg: %s\n", a.c_str());
      return 2;
    }
  }
  if (cap_sordup.empty()) {
    std::fprintf(stderr, "usage: test_speed_unit --capsule <sordup.swgc> [--bsbt-capsule <bsbt.swgc>] [--rot-capsule <rot.swgc>] [--cuda] [--json out.json]\n");
    return 2;
  }

  Runner R;
  swg::Capsule cap;
  swg::TInput in;
  swg::TTables tab;
  std::string err;
  if (!cap.load(cap_sordup, &err)) {
    std::fprintf(stderr, "load failed: %s\n", err.c_str());
    return 1;
  }
  swg::CapsuleSource src(cap);
  if (!swg::load_tinput(src, &in, &err)) {
    std::fprintf(stderr, "load_tinput failed: %s\n", err.c_str());
    return 1;
  }

  swg::Capsule cap_b;
  swg::TInput in_b;
  swg::TTables tab_b;
  bool have_bsbt = false;
  if (!cap_bsbt.empty() && cap_b.load(cap_bsbt, &err)) {
    swg::CapsuleSource sb(cap_b);
    if (swg::load_tinput(sb, &in_b, &err) && swg::build_tables(in_b, swg::TBuildOptions{}, &tab_b, &err)) have_bsbt = true;
  }

  // =========================================================================
  // 1. B2: Fast build_tables() equivalence vs sched::* oracle + timing <= 21.4 ms
  // =========================================================================
  {
    std::vector<double> tb_ms;
    bool ok = true;
    for (int r = 0; r < 9; ++r) {
      swg::TTables t_tmp;
      const double t0 = now_s();
      ok = ok && swg::build_tables(in, swg::TBuildOptions{}, &t_tmp, &err);
      tb_ms.push_back((now_s() - t0) * 1e3);
      if (r == 0) tab = std::move(t_tmp);
    }
    std::sort(tb_ms.begin(), tb_ms.end());
    const double med_ms = tb_ms[tb_ms.size() / 2];

    bool sched_eq = ok;
    swg::sched::StencilModel sm;
    sm.upwind_depth = (in.propsc == 2) ? 2 : 1;
    for (int s = 0; s < 4 && sched_eq; ++s) {
      const auto& sc = tab.exec_sched[s];
      const swg::sched::Visitation vis = swg::sched::serial_visitation(in.grid, in.sweep[s]);
      const std::vector<swg::sched::Access> trace = swg::sched::structural_accesses(in.grid, in.sweep[s], vis, sm);
      const std::vector<swg::sched::Conflict> conflicts = swg::sched::derive_conflicts(trace);
      const swg::sched::Schedule ref_sched = swg::sched::levels_structured(in.sweep[s], vis);
      const swg::sched::CheckResult cr = swg::sched::check_schedule(ref_sched, static_cast<int32_t>(vis.tasks.size()), conflicts);
      swg::sched::Dag ref_dag;
      std::string derr;
      const bool dok = swg::sched::dag_from_conflicts(static_cast<int32_t>(vis.tasks.size()), conflicts, &ref_dag, &derr);
      const swg::sched::DagCheck dc = swg::sched::check_dag(ref_dag, static_cast<int32_t>(vis.tasks.size()), conflicts);
      const swg::sched::StencilSucc ref_ss = swg::sched::stencil_successors(in.grid, in.sweep[s], vis);
      const swg::sched::Dag ref_sd = swg::sched::dag_from_stencil(ref_ss);
      if (!cr.ok || !dok || !dc.ok || sc.level_ptr != ref_sched.level_ptr || sc.ntasks != static_cast<int32_t>(vis.tasks.size()))
        sched_eq = false;
      if (sched_eq) {
        std::vector<int32_t> inv(static_cast<size_t>(sc.ntasks), -1);
        for (int32_t li = 0; li < sc.ntasks; ++li) inv[static_cast<size_t>(ref_sched.order[static_cast<size_t>(li)])] = li;
        if (sc.succ_ptr.size() != static_cast<size_t>(sc.ntasks) + 1 || sc.succ.size() != ref_dag.succ.size()) sched_eq = false;
        for (int32_t li = 0; li < sc.ntasks && sched_eq; ++li) {
          const int32_t si = ref_sched.order[static_cast<size_t>(li)];
          if (sc.indeg[static_cast<size_t>(li)] != ref_dag.indeg[static_cast<size_t>(si)]) {
            sched_eq = false;
            break;
          }
          std::vector<int32_t> exp_succ;
          for (int32_t e = ref_dag.succ_ptr[static_cast<size_t>(si)]; e < ref_dag.succ_ptr[static_cast<size_t>(si) + 1]; ++e)
            exp_succ.push_back(inv[static_cast<size_t>(ref_dag.succ[static_cast<size_t>(e)])]);
          std::sort(exp_succ.begin(), exp_succ.end());
          const int32_t sb = sc.succ_ptr[static_cast<size_t>(li)];
          const int32_t se = sc.succ_ptr[static_cast<size_t>(li) + 1];
          if (se - sb != static_cast<int32_t>(exp_succ.size())) {
            sched_eq = false;
            break;
          }
          for (size_t j = 0; j < exp_succ.size(); ++j) {
            if (sc.succ[static_cast<size_t>(sb) + j] != exp_succ[j]) {
              sched_eq = false;
              break;
            }
          }
          if (!sc.succ2.empty()) {
            const int32_t ex0 = ref_ss.sx[static_cast<size_t>(si)] >= 0 ? inv[static_cast<size_t>(ref_ss.sx[static_cast<size_t>(si)])] : -1;
            const int32_t ex1 = ref_ss.sy[static_cast<size_t>(si)] >= 0 ? inv[static_cast<size_t>(ref_ss.sy[static_cast<size_t>(si)])] : -1;
            if (sc.succ2[static_cast<size_t>(2 * li)] != ex0 || sc.succ2[static_cast<size_t>(2 * li + 1)] != ex1) {
              sched_eq = false;
              break;
            }
          }
        }
        const bool same_sd = (ref_dag.succ_ptr == ref_sd.succ_ptr && ref_dag.succ == ref_sd.succ);
        if (same_sd == sc.succ2.empty()) sched_eq = false;
      }
    }

    size_t cloc_diffs = 0;
    for (int32_t k = 0; k < tab.npoint; ++k) {
      for (int32_t is = 0; is < tab.msc; ++is) {
        const size_t idx = static_cast<size_t>(k) * static_cast<size_t>(tab.msc) + static_cast<size_t>(is);
        const float exp_cl = in.spcsig[is] / tab.kwave[idx];
        const float exp_ca = tab.cgo[idx] / exp_cl;
        if (fbits(tab.cloc[idx]) != fbits(exp_cl) || fbits(tab.cgo_div_cloc[idx]) != fbits(exp_ca)) ++cloc_diffs;
      }
    }
    R.check("B2.build_tables_fast_sched_and_cloc_exact", sched_eq && cloc_diffs == 0 && med_ms <= 21.4,
            "med_ms=" + std::to_string(med_ms) + " (<=21.4) sched_eq=" + std::to_string(sched_eq) +
                " cloc_diffs=" + std::to_string(cloc_diffs) + " max_sector_dirs=" + std::to_string(tab.max_sector_dirs));
  }

  // =========================================================================
  // 2. B3 + ADR-0006 §2.4 (Class A #4): REAL Execution-Instrumented Access Trace
  //    Binding (aliases, versions, addresses, ranks, SMEM tiles, dry JHS) +
  //    EXACT Bitset DAG Reachability Conflict Audit & Disconnected-Chain Negative!
  // =========================================================================
  {
    const auto unsplit_meta = swg::phys::all_transport_branches();
    const auto split_meta = swg::phys::all_transport_split_branches();

    // Trace REAL execution of SORDUP sweep 0 (with dry exit exercised) and BSBT+AC1 sweep 0!
    TraceCollector tc_sordup, tc_bsbt;
    trace_real_split_sweep(in, tab, 0, true, false, &tc_sordup);
    if (have_bsbt) {
      trace_real_split_sweep(in_b, tab_b, 0, true, true, &tc_bsbt);
    }

    std::string why_s, why_b;
    const bool bind_sordup =
        verify_trace_binding_real(split_meta, tc_sordup, {"split_a.sintgrl_nonpred", "split_b.sordup_nonpred", "split_b.dry_exit"}, &why_s);
    const bool bind_bsbt =
        !have_bsbt ||
        verify_trace_binding_real(split_meta, tc_bsbt, {"split_a.sintgrl_nonpred", "split_b.bsbt_nonpred", "split_b.dry_exit"}, &why_b);

    // Helper to build a mutated BranchMeta dropping a single (branch, resource) declaration
    auto drop_decl = [&](const std::string& bname, const std::string& res_name, std::vector<swg::phys::AccessDecl>* storage) {
      auto copy = split_meta;
      for (auto& bm : copy) {
        if (std::string(bm.branch_name) == bname) {
          storage->clear();
          for (int32_t i = 0; i < bm.n_accesses; ++i) {
            if (std::string(bm.accesses[i].resource) != res_name) storage->push_back(bm.accesses[i]);
          }
          bm.accesses = storage->data();
          bm.n_accesses = static_cast<int32_t>(storage->size());
        }
      }
      return copy;
    };

    // Negative mutant (a): drop working-tile SMEM.sintgrl_3msc from split_a -> MUST FAIL!
    std::vector<swg::phys::AccessDecl> st_smem_a, st_smem_b, st_dry_jhs, st_alias, st_upw;
    std::string neg_smem_a, neg_smem_b, neg_dry_jhs, neg_alias, neg_upw;
    const auto m_no_smem_a = drop_decl("split_a.sintgrl_nonpred", "SMEM.sintgrl_3msc", &st_smem_a);
    const bool caught_smem_a = !verify_trace_binding_real(m_no_smem_a, tc_sordup, {"split_a.sintgrl_nonpred"}, &neg_smem_a);

    // Negative mutant (b): drop working-tile SMEM.sector_tile from split_b.sordup_nonpred -> MUST FAIL!
    const auto m_no_smem_b = drop_decl("split_b.sordup_nonpred", "SMEM.sector_tile", &st_smem_b);
    const bool caught_smem_b = !verify_trace_binding_real(m_no_smem_b, tc_sordup, {"split_b.sordup_nonpred"}, &neg_smem_b);

    // Negative mutant (c): drop dry COMPDA.JHS from split_b.dry_exit -> MUST FAIL!
    const auto m_no_dry_jhs = drop_decl("split_b.dry_exit", "COMPDA.JHS", &st_dry_jhs);
    const bool caught_dry_jhs = !verify_trace_binding_real(m_no_dry_jhs, tc_sordup, {"split_b.dry_exit"}, &neg_dry_jhs);

    // Negative mutant (d): corrupt JPBOT alias COMPDA[k,ALIAS1] -> COMPDA[k,JPBOT] -> MUST FAIL!
    auto m_bad_alias = split_meta;
    for (auto& bm : m_bad_alias) {
      if (std::string(bm.branch_name) == "split_a.sintgrl_nonpred") {
        st_alias.assign(bm.accesses, bm.accesses + bm.n_accesses);
        for (auto& a : st_alias) {
          if (std::string(a.resource) == "COMPDA.JPBOT") a.alias_group = "COMPDA[k,JPBOT]";
        }
        bm.accesses = st_alias.data();
      }
    }
    const bool caught_alias = !verify_trace_binding_real(m_bad_alias, tc_sordup, {"split_a.sintgrl_nonpred"}, &neg_alias);

    // Negative mutant (e): drop AC2.upwind2 from split_b.sordup_nonpred -> MUST FAIL!
    const auto m_no_upw = drop_decl("split_b.sordup_nonpred", "AC2.upwind2", &st_upw);
    const bool caught_upw = !verify_trace_binding_real(m_no_upw, tc_sordup, {"split_b.sordup_nonpred"}, &neg_upw);

    // Negative mutant (f) (Astra Pass-2 exact probe): flip SMEM.sector_tile epoch kSameVisit -> kPriorSweep -> MUST FAIL!
    std::vector<swg::phys::AccessDecl> st_epoch, st_phase;
    std::string neg_epoch, neg_phase;
    auto m_bad_epoch = split_meta;
    for (auto& bm : m_bad_epoch) {
      if (std::string(bm.branch_name) == "split_b.sordup_nonpred") {
        st_epoch.assign(bm.accesses, bm.accesses + bm.n_accesses);
        for (auto& a : st_epoch) {
          if (std::string(a.resource) == "SMEM.sector_tile") a.producer_epoch = swg::phys::EpochKind::kPriorSweep;
        }
        bm.accesses = st_epoch.data();
      }
    }
    const bool caught_epoch = !verify_trace_binding_real(m_bad_epoch, tc_sordup, {"split_b.sordup_nonpred"}, &neg_epoch);

    // Negative mutant (g): flip SMEM.sintgrl_3msc producer_phase kPhaseIntgrl -> kPhasePred -> MUST FAIL!
    auto m_bad_phase = split_meta;
    for (auto& bm : m_bad_phase) {
      if (std::string(bm.branch_name) == "split_a.sintgrl_nonpred") {
        st_phase.assign(bm.accesses, bm.accesses + bm.n_accesses);
        for (auto& a : st_phase) {
          if (std::string(a.resource) == "SMEM.sintgrl_3msc") a.producer_phase = swg::phys::kPhasePred;
        }
        bm.accesses = st_phase.data();
      }
    }
    const bool caught_phase = !verify_trace_binding_real(m_bad_phase, tc_sordup, {"split_a.sintgrl_nonpred"}, &neg_phase);

    // Verify element-level resolved SMEM granularity (never collapsed to 1 base pointer!)
    size_t uniq_smem_a_r = 0, uniq_smem_a_w = 0, uniq_smem_b_r = 0, uniq_smem_b_w = 0;
    auto get_uniq = [&](const std::string& b, const std::string& r, const std::string& al, bool wr) -> size_t {
      auto it = tc_sordup.access_summary.find(ObservedAccessKey{b, r, al, wr});
      return it != tc_sordup.access_summary.end() ? it->second.unique_addrs.size() : 0u;
    };
    uniq_smem_a_r = get_uniq("split_a.sintgrl_nonpred", "SMEM.sintgrl_3msc", "SMEM.sintgrl", false);
    uniq_smem_a_w = get_uniq("split_a.sintgrl_nonpred", "SMEM.sintgrl_3msc", "SMEM.sintgrl", true);
    uniq_smem_b_r = get_uniq("split_b.sordup_nonpred", "SMEM.sector_tile", "SMEM.sector_tile", false);
    uniq_smem_b_w = get_uniq("split_b.sordup_nonpred", "SMEM.sector_tile", "SMEM.sector_tile", true);
    const bool smem_elem_ok = (uniq_smem_a_r == static_cast<size_t>(3 * tab.msc) &&
                               uniq_smem_a_w == static_cast<size_t>(3 * tab.msc) &&
                               uniq_smem_b_r >= static_cast<size_t>(4 * tab.msc) &&
                               uniq_smem_b_w >= static_cast<size_t>(4 * tab.msc));

    R.check("B3.branch_meta_trace_binding_and_negative_mutants",
            !unsplit_meta.empty() && bind_sordup && bind_bsbt && smem_elem_ok && caught_smem_a && caught_smem_b && caught_dry_jhs &&
                caught_alias && caught_upw && caught_epoch && caught_phase,
            "events=" + std::to_string(tc_sordup.total_events) + " branches=" + std::to_string(tc_sordup.branches_seen.size()) +
                " smem_a_uniq=" + std::to_string(uniq_smem_a_w) + "/" + std::to_string(uniq_smem_a_r) +
                " smem_b_uniq=" + std::to_string(uniq_smem_b_w) + "/" + std::to_string(uniq_smem_b_r) +
                " smem_a=" + std::to_string(caught_smem_a) + " smem_b=" + std::to_string(caught_smem_b) +
                " dry_jhs=" + std::to_string(caught_dry_jhs) + " alias=" + std::to_string(caught_alias) +
                " upw=" + std::to_string(caught_upw) + " epoch=" + std::to_string(caught_epoch) +
                " phase=" + std::to_string(caught_phase) +
                (why_s.empty() ? "" : (" why_s=" + why_s)) + (why_b.empty() ? "" : (" why_b=" + why_b)));

    // Exact bitset transitive-reachability audit of the REAL traced SORDUP 2N split DAG across sweep 0
    // (plus structural exact-reachability across all 4 sweeps) AND BOTH negative mutants:
    //   (1) drop A->B edge on real sweep -> war_viol > 0!
    //   (2) Astra's exact 3-task disconnected-chain counterexample (B0->B2, B2 reads B1) -> raw_viol == 1!
    TraceCollector tc_s0_clean;
    trace_real_split_sweep(in, tab, 0, false, false, &tc_s0_clean);
    const SplitDag dag0_good = build_split_dag(tab, 0, true);
    const SplitDag dag0_noab = build_split_dag(tab, 0, false);
    const ConflictAuditRes res_good =
        audit_dag_exact_conflicts(2 * dag0_good.n, dag0_good.adj, tc_s0_clean.obs_raw, tc_s0_clean.obs_war, tc_s0_clean.obs_waw);
    const ConflictAuditRes res_noab =
        audit_dag_exact_conflicts(2 * dag0_noab.n, dag0_noab.adj, tc_s0_clean.obs_raw, tc_s0_clean.obs_war, tc_s0_clean.obs_waw);

    // Verify all 4 sweeps have 0 structural RAW/WAR/WAW violations under exact bitset reachability
    bool all4_ok = res_good.acyclic && res_good.raw_viol == 0 && res_good.war_viol == 0 && res_good.waw_viol == 0 &&
                   res_good.raw_checked > 0 && res_good.war_checked > 0;
    int64_t tot_nodes = 0;
    for (int s = 0; s < 4; ++s) {
      const SplitDag ds = build_split_dag(tab, s, true);
      tot_nodes += 2 * ds.n;
      const auto& geom = tab.level_geom[s];
      const auto& st = tab.level_state[s];
      std::vector<int32_t> writer_of(static_cast<size_t>(tab.npoint), -1);
      std::unordered_set<std::pair<int32_t, int32_t>, DepPairHash> s_raw, s_war, s_waw;
      for (int32_t i = 0; i < ds.n; ++i) {
        const int32_t k0 = geom[static_cast<size_t>(i)].k[0] - 1;
        if (k0 >= 0 && k0 < tab.npoint) {
          if (writer_of[static_cast<size_t>(k0)] >= 0) s_waw.emplace(ds.n + writer_of[static_cast<size_t>(k0)], ds.n + i);
          writer_of[static_cast<size_t>(k0)] = i;
        }
      }
      for (int32_t i = 0; i < ds.n; ++i) {
        const int32_t fl = st[static_cast<size_t>(i)].flags;
        if (fl & (swg::kTDry | swg::kTNoUpwind | swg::kTNoBins)) continue;
        s_war.emplace(i, ds.n + i);
        const int nup = (fl & swg::kTSordup) ? 4 : 2;
        const int slots_up[4] = {1, 2, 5, 6};
        for (int u = 0; u < nup; ++u) {
          const int32_t ku = geom[static_cast<size_t>(i)].k[slots_up[u]] - 1;
          if (ku < 0 || ku >= tab.npoint) continue;
          const int32_t prod = writer_of[static_cast<size_t>(ku)];
          if (prod >= 0 && prod != i && geom[static_cast<size_t>(prod)].rank < geom[static_cast<size_t>(i)].rank)
            s_raw.emplace(ds.n + prod, ds.n + i);
        }
      }
      const ConflictAuditRes sr = audit_dag_exact_conflicts(2 * ds.n, ds.adj, s_raw, s_war, s_waw);
      if (!sr.acyclic || sr.raw_viol != 0 || sr.war_viol != 0 || sr.waw_viol != 0) all4_ok = false;
    }

    // Astra's exact 3-task disconnected-chain counterexample:
    //   Nodes: A0=0, A1=1, A2=2, B0=3, B1=4, B2=5
    //   Edges: A0->B0, A1->B1, A2->B2, B0->B2 ONLY (so Kahn level(B1)=1 < level(B2)=2, yet B1 does NOT reach B2!)
    //   Actual conflict: B2 reads AC2 written by B1 -> obs_raw = {(B1=4, B2=5)}!
    std::vector<std::vector<int32_t>> dc_adj(6);
    dc_adj[0].push_back(3);
    dc_adj[1].push_back(4);
    dc_adj[2].push_back(5);
    dc_adj[3].push_back(5);  // B0 -> B2 only
    std::unordered_set<std::pair<int32_t, int32_t>, DepPairHash> dc_raw{{4, 5}}, dc_war{{0, 3}, {1, 4}, {2, 5}}, dc_waw;
    const ConflictAuditRes dc_res = audit_dag_exact_conflicts(6, dc_adj, dc_raw, dc_war, dc_waw);
    const bool caught_disconnected = dc_res.acyclic && dc_res.raw_viol == 1 && dc_res.war_viol == 0 && dc_res.waw_viol == 0;

    R.check("split_dag.2N_conflict_audit_and_broken_AB_edge_mutant",
            all4_ok && res_noab.war_viol > 0 && caught_disconnected,
            "2N_nodes=" + std::to_string(tot_nodes) + " traced_raw=" + std::to_string(res_good.raw_checked) +
                " traced_war=" + std::to_string(res_good.war_checked) + " raw_v=" + std::to_string(res_good.raw_viol) +
                " war_v=" + std::to_string(res_good.war_viol) + " waw_v=" + std::to_string(res_good.waw_viol) +
                " broken_AB_war=" + std::to_string(res_noab.war_viol) +
                " disconnected_3task_raw_viol=" + std::to_string(dc_res.raw_viol));
  }

  // =========================================================================
  // 3. ADR-0006 §2.4: Shuffled Within-Level + 3 Random Topological CPU Split Runs
  // =========================================================================
  std::vector<swg::real> ref_ac2, ref_cols;
  {
    swg::TExecReport ref_rep;
    const bool ref_ok = run_solve_case(in, tab, "cpu", "levels", "cta", "dir", 3, swg::kMutNone, false, 0, false, 0, 0, false, &ref_ac2,
                                       &ref_cols, &ref_rep, &err);
    std::vector<swg::real> shuf_ac2, shuf_cols;
    unsigned long long shuf_cnt[swg::kTNumCounters]{};
    const bool shuf_ok = ref_ok && run_cpu_split_dag_order(in, tab, 3, false, 1337u, &shuf_ac2, &shuf_cols, shuf_cnt);
    const size_t d_shuf_a = diff_words(shuf_ac2, ref_ac2), d_shuf_c = diff_words(shuf_cols, ref_cols);
    R.check("split_cpu.shuffled_within_level_bitwise_vs_unsplit_serial", shuf_ok && d_shuf_a == 0 && d_shuf_c == 0,
            "ac2_diffs=" + std::to_string(d_shuf_a) + " cols_diffs=" + std::to_string(d_shuf_c));

    bool topo_all_ok = ref_ok;
    size_t max_da = 0, max_dc = 0;
    const uint32_t seeds[3] = {101u, 2029u, 99991u};
    for (uint32_t sd : seeds) {
      std::vector<swg::real> ta, tc;
      unsigned long long tcnt[swg::kTNumCounters]{};
      const bool ok = run_cpu_split_dag_order(in, tab, 3, true, sd, &ta, &tc, tcnt);
      const size_t da = diff_words(ta, ref_ac2), dc = diff_words(tc, ref_cols);
      max_da = std::max(max_da, da);
      max_dc = std::max(max_dc, dc);
      if (!ok || da != 0 || dc != 0) topo_all_ok = false;
    }
    R.check("split_cpu.3x_random_interleaved_2N_topo_bitwise", topo_all_ok,
            "3 seeds max_ac2_diffs=" + std::to_string(max_da) + " max_cols_diffs=" + std::to_string(max_dc));
  }

  if (have_bsbt) {
    std::vector<swg::real> ra, rc, ta, tc;
    unsigned long long tcnt[swg::kTNumCounters]{};
    swg::TExecReport rr;
    const bool ok = run_solve_case(in_b, tab_b, "cpu", "levels", "cta", "dir", 3, swg::kMutNone, false, 0, false, 0, 0, false, &ra, &rc, &rr,
                                   &err) &&
                    run_cpu_split_dag_order(in_b, tab_b, 3, true, 777u, &ta, &tc, tcnt);
    const size_t da = diff_words(ta, ra), dc = diff_words(tc, rc);
    R.check("split_cpu.bsbt_random_interleaved_2N_topo_bitwise", ok && da == 0 && dc == 0,
            "ac2_diffs=" + std::to_string(da) + " cols_diffs=" + std::to_string(dc));
  }

  // Rotated deck + sheared non-orthogonal grid proving dynamic max_sector_dirs > MDC/4 (never hardcoded!)
  {
    std::string detail;
    bool ok = true;
    if (!cap_rot.empty()) {
      swg::Capsule cr;
      swg::TInput inr;
      swg::TTables tabr;
      ok = cr.load(cap_rot, &err);
      if (ok) {
        swg::CapsuleSource sr(cr);
        ok = swg::load_tinput(sr, &inr, &err) && swg::build_tables(inr, swg::TBuildOptions{}, &tabr, &err);
      }
      ok = ok && tabr.max_sector_dirs > 0;
      detail += "rot_max_dirs=" + std::to_string(tabr.max_sector_dirs) + " ";
    }
    const size_t nxy = static_cast<size_t>(in.mxc) * static_cast<size_t>(in.myc);
    std::vector<float> xc_sh(nxy), yc_sh(nxy);
    for (size_t i = 0; i < nxy; ++i) {
      xc_sh[i] = in.xcgrid[i] + 0.45f * in.ycgrid[i];
      yc_sh[i] = in.ycgrid[i];
    }
    swg::TInput in_sh = in;
    in_sh.xcgrid = xc_sh.data();
    in_sh.ycgrid = yc_sh.data();
    swg::TTables tab_sh;
    const bool ok_sh = swg::build_tables(in_sh, swg::TBuildOptions{}, &tab_sh, &err);
    const bool gt_quarter = ok_sh && tab_sh.max_sector_dirs > tab_sh.mdc / 4;
    size_t sh_diffs = 0;
    int32_t sh_slots = -1;
    bool ok_gpu_sh = true;
#if defined(SWG_HAVE_CUDA)
    if (run_cuda && gt_quarter) {
      std::vector<swg::real> ca, cc, ga, gc;
      swg::TExecReport rc, rg;
      ok_gpu_sh = run_solve_case(in_sh, tab_sh, "cpu", "levels", "cta", "dir", 2, swg::kMutNone, false, 0, false, 0, 0, false, &ca, &cc, &rc, &err) &&
                  run_solve_case(in_sh, tab_sh, "cuda", "queue", "warp", "freq", 2, swg::kMutNone, false, 0, false, 0, 0, false, &ga, &gc, &rg, &err);
      sh_diffs = diff_words(ga, ca) + diff_words(gc, cc);
      sh_slots = rg.slots;
      ok_gpu_sh = ok_gpu_sh && sh_diffs == 0 && sh_slots == 0 && rg.split_a_sweeps == 0;
    }
#endif
    detail += "sheared_mdc=" + std::to_string(tab_sh.mdc) + " sheared_max_dirs=" + std::to_string(tab_sh.max_sector_dirs) +
              " (>mdc/4=" + std::to_string(tab_sh.mdc / 4) + ") slots=" + std::to_string(sh_slots) + " diffs=" + std::to_string(sh_diffs);
    R.check("smem.dynamic_max_sector_dirs_exceeds_mdc_quarter", ok && gt_quarter && ok_gpu_sh, detail);
  }

#if defined(SWG_HAVE_CUDA)
  if (run_cuda) {
    // =======================================================================
    // 4. B1: CUDA full-warp 0xffffffffu vs partial-mask mutant test
    // =======================================================================
    {
      swg::B1MaskTestOut bo;
      const bool ok = swg::run_b1_warp_mask_test(device, &bo, &err);
      R.check("B1.cuda_full_warp_mask_preserves_lane31_and_partial_drops",
              ok && bo.fixed_count == 32ull && bo.fixed_diag == 42ull && bo.partial_mutant_count == 31ull,
              "fixed_cnt=" + std::to_string(bo.fixed_count) + " fixed_diag=" + std::to_string(bo.fixed_diag) +
                  " partial_mut_cnt=" + std::to_string(bo.partial_mutant_count));
    }

    // =======================================================================
    // 5. Dynamic SMEM Tile Sizing + Default Split OFF + Opt-in Split + Fallback
    // =======================================================================
    {
      std::vector<swg::real> def_a, def_c, opt_a, opt_c, fb1_a, fb1_c, fb2_a, fb2_c;
      swg::TExecReport r_def, r_opt, r_fb1, r_fb2;
      // Default (enable_ab_split = false): MUST have slots == 0 and split_a_sweeps == 0!
      const bool ok0 = run_solve_case(in, tab, "cuda", "levels", "hybrid", "freq", 3, swg::kMutNone, false, 0, false, 0, 0, false, &def_a,
                                      &def_c, &r_def, &err);
      // Opt-in split (enable_ab_split = true): MUST have slots == 0 and split_a_sweeps == 8!
      const bool ok1 = run_solve_case(in, tab, "cuda", "queue", "warp", "freq", 3, swg::kMutNone, false, 0, true, 0, 0, false, &opt_a,
                                      &opt_c, &r_opt, &err);
      // Forced global fallback + 1 KiB SMEM cap override -> slots > 0, split_a_sweeps == 0!
      const bool ok2 = run_solve_case(in, tab, "cuda", "queue", "warp", "freq", 3, swg::kMutNone, true, 0, true, 0, 0, false, &fb1_a,
                                      &fb1_c, &r_fb1, &err);
      const bool ok3 = run_solve_case(in, tab, "cuda", "queue", "warp", "freq", 3, swg::kMutNone, false, 1024, true, 0, 0, false, &fb2_a,
                                      &fb2_c, &r_fb2, &err);
      const size_t d_def = diff_words(def_a, ref_ac2) + diff_words(def_c, ref_cols);
      const size_t d_opt = diff_words(opt_a, ref_ac2) + diff_words(opt_c, ref_cols);
      const size_t d_fb1 = diff_words(fb1_a, ref_ac2) + diff_words(fb1_c, ref_cols);
      const size_t d_fb2 = diff_words(fb2_a, ref_ac2) + diff_words(fb2_c, ref_cols);
      R.check("smem.resident_0slots_and_cap_override_fallback_bitwise",
              ok0 && ok1 && ok2 && ok3 && r_def.slots == 0 && r_def.split_a_sweeps == 0 && r_opt.slots == 0 && r_opt.split_a_sweeps == 8 &&
                  r_fb1.slots > 0 && r_fb1.split_a_sweeps == 0 && r_fb2.slots > 0 && r_fb2.split_a_sweeps == 0 &&
                  (d_def + d_opt + d_fb1 + d_fb2) == 0,
              "def_slots=" + std::to_string(r_def.slots) + " def_split_a=" + std::to_string(r_def.split_a_sweeps) +
                  " opt_split_a=" + std::to_string(r_opt.split_a_sweeps) + " fb_slots=" + std::to_string(r_fb1.slots) +
                  " cap1k_slots=" + std::to_string(r_fb2.slots) + " diffs=" + std::to_string(d_def + d_opt + d_fb1 + d_fb2));
    }

    // =======================================================================
    // 6. ADR-0006 §2.4 Mutants on GPU: EarlyPub, PURE RhsOrder (0 added const!), SintgrlReorder
    // =======================================================================
    {
      std::vector<swg::real> a_ep, c_ep, a_ro, c_ro, a_ro_def, c_ro_def, a_sr, c_sr;
      swg::TExecReport r_ep, r_ro, r_ro_def, r_sr;
      const bool ok_ep = run_solve_case(in, tab, "cuda", "queue", "warp", "freq", 3, swg::kMutSplitEarlyPub, false, 0, true, 0, 0, false,
                                        &a_ep, &c_ep, &r_ep, &err);
      const bool ok_ro = run_solve_case(in, tab, "cuda", "queue", "warp", "freq", 3, swg::kMutSplitRhsOrder, false, 0, true, 0, 0, false,
                                        &a_ro, &c_ro, &r_ro, &err);
      const bool ok_ro_def = run_solve_case(in, tab, "cuda", "levels", "hybrid", "freq", 3, swg::kMutSplitRhsOrder, false, 0, false, 0, 0, false,
                                            &a_ro_def, &c_ro_def, &r_ro_def, &err);
      const bool ok_sr = run_solve_case(in, tab, "cuda", "queue", "warp", "freq", 3, swg::kMutSintgrlReorder, false, 0, true, 0, 0, false,
                                        &a_sr, &c_sr, &r_sr, &err);
      const size_t dep_c = diff_words(c_ep, ref_cols);
      const size_t dro_a = diff_words(a_ro, ref_ac2);
      const size_t dro_def_a = diff_words(a_ro_def, ref_ac2);
      const size_t dsr_c = diff_words(c_sr, ref_cols);
      R.check("mutant.split_early_pub_killed_by_compda_diff", ok_ep && r_ep.split_a_sweeps == 8 && dep_c > 0,
              "split_a=" + std::to_string(r_ep.split_a_sweeps) + " compda_diffs=" + std::to_string(dep_c));
      R.check("mutant.split_rhs_order_killed_by_ac2_diff",
              ok_ro && ok_ro_def && r_ro.split_a_sweeps == 8 && r_ro_def.split_a_sweeps == 0 && dro_a > 0 && dro_def_a > 0,
              "pure_assoc_split_ac2_diffs=" + std::to_string(dro_a) + " unsplit_ac2_diffs=" + std::to_string(dro_def_a));
      R.check("mutant.sintgrl_reorder_killed_by_compda_diff", ok_sr && r_sr.split_a_sweeps == 8 && dsr_c > 0,
              "split_a=" + std::to_string(r_sr.split_a_sweeps) + " compda_diffs=" + std::to_string(dsr_c));
    }

    // =======================================================================
    // 7. ADR-0006 §2.4 + ADR-0001 Deadlock-Freedom Stress on Opt-In Split Queue
    // =======================================================================
    {
      std::vector<swg::real> a1, c1, af, cf, as, cs;
      swg::TExecReport r1, rf, rs;
      const bool ok1 = run_solve_case(in, tab, "cuda", "queue", "warp", "freq", 3, swg::kMutNone, false, 0, true, 1, 0, true, &a1, &c1, &r1, &err);
      const bool okf = run_solve_case(in, tab, "cuda", "queue", "warp", "freq", 3, swg::kMutNone, false, 0, true, 0, 3, true, &af, &cf, &rf, &err);
      const bool oks = run_solve_case(in, tab, "cuda", "queue", "cta", "freq", 3, swg::kMutNone, false, 0, true, 0, 3, true, &as, &cs, &rs, &err);
      const size_t d1 = diff_words(a1, ref_ac2) + diff_words(c1, ref_cols);
      const size_t df = diff_words(af, ref_ac2) + diff_words(cf, ref_cols);
      const size_t ds = diff_words(as, ref_ac2) + diff_words(cs, ref_cols);
      R.check("split_queue.deadlock_stress_1worker_full_res_delayed_fanin",
              ok1 && okf && oks && r1.queue_failures == 0 && rf.queue_failures == 0 && rs.queue_failures == 0 &&
                  r1.split_a_sweeps == 8 && rf.split_a_sweeps == 8 && rs.split_a_sweeps == 8 && d1 == 0 && df == 0 && ds == 0,
              "w1_fail=" + std::to_string(r1.queue_failures) + " full_w=" + std::to_string(rf.workers) +
                  " stress3_fail=" + std::to_string(rs.queue_failures) + " diffs=" + std::to_string(d1 + df + ds));
    }

    // =======================================================================
    // 8. ADR-0006 §3.4 Device INSAC/SWSTPC Parity, Margin, Isolation & Mutant
    // =======================================================================
    {
      auto run_conv_check = [&](const std::string& lay) -> bool {
        auto ex_cpu = swg::make_texec_cpu();
        auto ex_gpu = swg::make_texec_cuda();
        swg::TExecSpec sp;
        sp.ncase = 1;
        sp.tab = &tab;
        sp.spcsig = in.spcsig;
        sp.ac1 = (in.nstatc == 1);
        sp.budget_bytes = swg::transport_budget_bytes(1, in.mcgrd, in.nbins(), sp.ac1);
        sp.executor = "levels";
        sp.mapping = "cta";
        sp.layout = lay;
        if (!ex_cpu->create(sp, &err) || !ex_gpu->create(sp, &err)) return false;
        std::vector<swg::real> cols0;
        extract_cols_host(in, &cols0);
        if (!ex_cpu->upload_state(0, in.ac2, nullptr, &err) || !ex_cpu->upload_cols(0, cols0.data(), &err) ||
            !ex_gpu->upload_state(0, in.ac2, nullptr, &err) || !ex_gpu->upload_cols(0, cols0.data(), &err))
          return false;

        swg::ConvParams cp{};
        cp.frintf = in.frintf;
        cp.ddir = in.ddir;
        cp.pi2 = 2.0f * in.pi;
        cp.p1 = in.pnums[0];
        cp.p2 = in.pnums[1];
        cp.p3 = in.pnums[2];
        cp.p4 = in.pnums[3];
        cp.p15 = in.pnums[14];
        cp.p16 = in.pnums[15];
        cp.p21 = in.pnums[20];
        cp.itermx = in.itermx;
        if (!ex_cpu->conv_begin(cp, &err) || !ex_gpu->conv_begin(cp, &err)) return false;

        swg::TParams p = tab.params;
        p.stop_after = swg::kPhAll;
        for (int it = 1; it <= 4; ++it) {
          p.predictor = (in.nstatc == 0 && in.icond != 4 && it == 1) ? 1 : 0;
          for (int s = 0; s < 4; ++s) {
            if (!ex_cpu->sweep(s, p, nullptr, &err) || !ex_gpu->sweep(s, p, nullptr, &err)) return false;
          }
          swg::ConvCaseSummary sc{}, sg{};
          if (!ex_cpu->conv_step(cp, it, true, &sc, &err) || !ex_gpu->conv_step(cp, it, true, &sg, &err)) return false;
          if (sc.wetgrd != sg.wetgrd || sc.iaccur != sg.iaccur || fbits(sc.ratio) != fbits(sg.ratio) ||
              fbits(sc.accur) != fbits(sg.accur) || sc.stop != sg.stop || sg.nonfinite != 0u)
            return false;
        }
        swg::CaseState csg{};
        if (!ex_gpu->get_case_state(0, &csg, &err)) return false;
        const auto rep = ex_gpu->report();
        const bool margin_ok = std::isfinite(csg.margin.hs_margin) && std::isfinite(csg.margin.tm_margin) &&
                               std::isfinite(csg.margin.accur_margin) && rep.conv_d2h_bytes == 4ull * sizeof(swg::ConvCaseSummary);
        swg::ConvParams cpm = cp;
        cpm.mutant = swg::kConvMutDropIaccur;
        swg::ConvCaseSummary s_ref{}, s_mut{};
        if (!ex_cpu->conv_step(cp, 5, true, &s_ref, &err) || !ex_gpu->conv_step(cpm, 5, true, &s_mut, &err)) return false;
        return margin_ok && s_ref.iaccur > 0 && s_mut.iaccur == s_ref.iaccur - 1;
      };
      const bool dir_ok = run_conv_check("dir");
      const bool freq_ok = run_conv_check("freq");
      R.check("conv.device_insac_swstpc_bitwise_margin_d2h_and_mutant", dir_ok && freq_ok,
              "dir_ok=" + std::to_string(dir_ok) + " freq_ok=" + std::to_string(freq_ok) + " d2h=64B/case/iter");

      auto ex_b2 = swg::make_texec_cuda();
      swg::TExecSpec sp;
      sp.ncase = 2;
      sp.tab = &tab;
      sp.spcsig = in.spcsig;
      sp.ac1 = false;
      sp.budget_bytes = swg::transport_budget_bytes(2, in.mcgrd, in.nbins(), false);
      sp.executor = "queue";
      sp.mapping = "warp";
      sp.layout = "freq";
      bool iso_ok = ex_b2->create(sp, &err);
      std::vector<swg::real> cols0;
      extract_cols_host(in, &cols0);
      const size_t nspec = static_cast<size_t>(in.mcgrd) * static_cast<size_t>(in.nbins());
      std::vector<swg::real> bad_ac2(in.ac2, in.ac2 + nspec);
      int32_t wet_k = -1;
      for (int32_t k = 0; k < tab.npoint; ++k) {
        if ((tab.conv_mask[static_cast<size_t>(k)] & (swg::kConvMaskVisited | swg::kConvMaskWet)) ==
            (swg::kConvMaskVisited | swg::kConvMaskWet)) {
          wet_k = k;
          break;
        }
      }
      if (wet_k >= 0) bad_ac2[static_cast<size_t>(wet_k) * static_cast<size_t>(in.nbins())] = std::numeric_limits<float>::quiet_NaN();
      iso_ok = iso_ok && wet_k >= 0 && ex_b2->upload_state(0, in.ac2, nullptr, &err) && ex_b2->upload_cols(0, cols0.data(), &err) &&
               ex_b2->upload_state(1, bad_ac2.data(), nullptr, &err) && ex_b2->upload_cols(1, cols0.data(), &err);
      swg::ConvParams cp{};
      cp.frintf = in.frintf;
      cp.ddir = in.ddir;
      cp.pi2 = 2.0f * in.pi;
      cp.p1 = in.pnums[0];
      cp.p2 = in.pnums[1];
      cp.p3 = in.pnums[2];
      cp.p4 = in.pnums[3];
      cp.p15 = in.pnums[14];
      cp.p16 = in.pnums[15];
      cp.p21 = in.pnums[20];
      cp.itermx = in.itermx;
      swg::ConvCaseSummary s2[2]{};
      swg::CaseState cs0{}, cs1{};
      iso_ok = iso_ok && ex_b2->conv_begin(cp, &err) && ex_b2->conv_step(cp, 1, true, s2, &err) &&
               ex_b2->get_case_state(0, &cs0, &err) && ex_b2->get_case_state(1, &cs1, &err);
      const bool isolated = iso_ok && s2[0].nonfinite == 0u && cs0.status == swg::kCaseActive && s2[1].nonfinite > 0u &&
                            cs1.status == swg::kCaseFailedNonFinite && (cs1.margin.flags & swg::phys::kConvMarginNonFinite) != 0 &&
                            (cs0.margin.flags & swg::phys::kConvMarginNonFinite) == 0;
      R.check("conv.case_local_nan_failure_isolated_from_healthy_peer", isolated,
              "slot0_status=" + std::to_string(cs0.status) + " nf0=" + std::to_string(s2[0].nonfinite) +
                  " slot1_status=" + std::to_string(cs1.status) + " nf1=" + std::to_string(s2[1].nonfinite));
    }
  }
#else
  (void)run_cuda;
  (void)device;
#endif

  std::printf("test_speed_unit: %zu checks, %d failures\n", R.recs.size(), R.failed);
  if (!json_out.empty() && !R.write_json(json_out)) {
    std::fprintf(stderr, "failed writing %s\n", json_out.c_str());
    return 1;
  }
  return R.failed == 0 ? 0 : 1;
}
