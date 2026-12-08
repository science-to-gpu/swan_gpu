// test_exec_guard — the backend boundary fails closed (critic review 2026-12-05, lane m1a-exec):
//   active  an active-case list with a duplicate, an out-of-range entry or a wrong count is refused on
//           every executor — at G=1 and with concurrent workers — and the refusal changes nothing:
//           the sweeps that follow give the bytes of a run that never made the call
//   limits  queue cardinality and launch arithmetic: worker counts, task-instance counts and tables that
//           do not fit the 32-bit indices of the device are refused BEFORE anything is allocated
//           (fabricated small tables, no large allocation); structurally wrong tables are refused
//   math    the checked arithmetic itself at its boundaries (src/backend/exec_limits.h)
//   poison  debug builds: every task starts from a poisoned workspace, shared-memory planes included
//           (witness inside the task); release builds: the witness must see unpoisoned words (control)
// usage: test_exec_guard [--backend cpu|cuda] [--sections active,limits,math,poison] [--json FILE]
// Exit status 0 = every check passed, 1 = a check failed, 2 = usage.
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "backend/backend.h"
#include "backend/exec_limits.h"
#include "backend/probe_problem.h"
#include "backend/probe_run.h"
#include "sched/dag.h"
#include "sched/ready_queue.h"

#if defined(SWG_HAVE_CUDA)
#include <cuda_runtime_api.h>
#endif

namespace {

#if defined(SWG_HAVE_CUDA)
// Test-only link-time interposer state for CUDA API fault injection (ADR-0006 §4: kept strictly in test_exec_guard).
struct CudaWrapState {
  bool armed = false;
  int h2d_fail_remaining = 0;
  int graph_call = 0;
  int graph_fail_on = 0;
  int graph_fail_remaining = 0;
  uint64_t h2d_ok_calls = 0;
  uint64_t h2d_ok_bytes = 0;
};
CudaWrapState g_cuda_wrap;

struct ScopedCudaFault {
  ScopedCudaFault(int h2d_fail, int graph_fail_on, int graph_fail_rem) {
    g_cuda_wrap = CudaWrapState{};
    g_cuda_wrap.armed = true;
    g_cuda_wrap.h2d_fail_remaining = h2d_fail;
    g_cuda_wrap.graph_fail_on = graph_fail_on;
    g_cuda_wrap.graph_fail_remaining = graph_fail_rem;
  }
  ~ScopedCudaFault() { g_cuda_wrap.armed = false; }
  uint64_t h2d_ok_calls() const { return g_cuda_wrap.h2d_ok_calls; }
  uint64_t h2d_ok_bytes() const { return g_cuda_wrap.h2d_ok_bytes; }
};
#endif

using swg::Backend;
using swg::ExecConfig;
using swg::ProbeProblem;

int g_checks = 0, g_failed = 0;
std::string g_json;

std::string jstr(const std::string& s) {
  std::string o = "\"";
  for (const char ch : s) {
    const unsigned char c = static_cast<unsigned char>(ch);
    if (c == '"' || c == '\\') { o += '\\'; o += ch; }
    else if (c < 0x20) o += ' ';
    else o += ch;
  }
  return o + "\"";
}

void check(const std::string& name, bool ok, const std::string& evidence) {
  ++g_checks;
  g_failed += ok ? 0 : 1;
  std::printf("%-78s %s%s%s\n", name.c_str(), ok ? "ok" : "FAIL", evidence.empty() ? "" : "  — ", evidence.c_str());
  g_json += std::string(g_json.empty() ? "" : ",") + "{\"check\":" + jstr(name) + ",\"pass\":" + (ok ? "true" : "false") + ",\"evidence\":" + jstr(evidence) + "}";
}

struct Variant {
  std::string text, backend;
  ExecConfig cfg;
};

Variant variant(const std::string& backend, const std::string& executor, const std::string& mapping = "cta", int32_t workers = 0,
                const std::string& succ = "auto") {
  Variant v;
  v.backend = backend;
  v.cfg.executor = executor;
  v.cfg.mapping = mapping;
  v.cfg.workers = workers;
  v.cfg.queue_succ = succ;
  v.cfg.check_each_sweep = executor == "queue";
  v.cfg.poll_limit = 1 << 24;
  v.text = backend + ":" + executor + ":" + mapping + (workers ? ":workers=" + std::to_string(workers) : "") + (succ != "auto" ? ":succ=" + succ : "");
  return v;
}

std::vector<Variant> variants(const std::string& backend) {
  if (backend == "cpu") return {variant("cpu", "serial"), variant("cpu", "shuffled"), variant("cpu", "topo")};
  return {variant("cuda", "levels"),          variant("cuda", "levels", "warp"),      variant("cuda", "levels", "hybrid"),
          variant("cuda", "graph"),           variant("cuda", "coop"),                variant("cuda", "coop", "warp"),
          variant("cuda", "queue", "cta", 1), variant("cuda", "queue", "warp", 1),    // G = 1
          variant("cuda", "queue"),           variant("cuda", "queue", "warp"),       // concurrent G (default: min(residency, widest level x B))
          variant("cuda", "queue", "cta", 8), variant("cuda", "queue", "cta", 0, "explicit")};
}

struct Small {
  ProbeProblem p;
  std::vector<float> state0;
  size_t reals = 0;
};

// small general problem with RAW, WAR and WAW edges; B cases with different seeds
bool build_small(int32_t ncase, int32_t smem_planes, Small* s, std::string* err) {
  swg::GeneralSpec g;
  g.kind = "random";
  g.ntasks = 500;
  g.npoint = 260;
  g.window = 30;
  g.mdc = 12;
  g.msc = 8;
  swg::SweepSummary sum[4];
  if (!swg::build_general_problem(g, &s->p, sum, err)) return false;
  for (int i = 0; i < 4; ++i)
    if (!sum[i].proven || !sum[i].dag_proven) {
      *err = "small problem: schedule or DAG not proven";
      return false;
    }
  s->p.ncase = ncase;
  s->p.cost.rounds = 2;
  s->p.cost.heavy_rounds = 12;
  s->p.cost.heavy_permille = 60;
  s->p.cost.calm_permille = 250;
  s->p.cost.cluster = 8;
  s->p.cost.smem_planes = smem_planes;
  s->p.case_seed.resize(static_cast<size_t>(ncase));
  for (int32_t b = 0; b < ncase; ++b) s->p.case_seed[static_cast<size_t>(b)] = 3 + 2 * b;
  s->reals = static_cast<size_t>(ncase) * static_cast<size_t>(s->p.npoint) * static_cast<size_t>(s->p.nbins);
  s->p.budget_bytes = s->reals * 4 * 3 / 2 + (300ull << 20);
  s->state0 = swg::probe_state0(s->p, nullptr, s->p.case_seed);
  return true;
}

bool iteration(Backend* be, std::string* err) {
  for (int sw = 0; sw < 4; ++sw) {
    swg::SweepStats st;
    if (!be->run_sweep(sw, false, &st, err)) return false;
  }
  return true;
}

size_t differing_words(const std::vector<float>& a, const std::vector<float>& b) {
  size_t n = 0;
  for (size_t i = 0; i < a.size() && i < b.size(); ++i) {
    uint32_t x, y;
    std::memcpy(&x, &a[i], 4);
    std::memcpy(&y, &b[i], 4);
    n += x != y;
  }
  return n + (a.size() > b.size() ? a.size() - b.size() : b.size() - a.size());
}

// One iteration with every case, then `calls` on the active list, then one more iteration.
// calls: lists to pass to set_active in order; `expect_ok[i]` says whether call i must be accepted.
struct Call {
  std::vector<int32_t> list;
  int32_t n;          // count passed (may differ from list.size() for the count tests)
  bool null_pointer;  // pass nullptr instead of the list
  bool expect_ok;
  const char* keyword;  // required in the refusal text
};

bool reference(const Small& s, const std::vector<Call>& valid_calls, std::vector<float>* out, std::string* err) {
  ExecConfig cfg;
  cfg.executor = "serial";
  std::unique_ptr<Backend> be = swg::make_backend("cpu", cfg, err);
  if (!be || !be->create(s.p, s.state0.data(), err) || !iteration(be.get(), err)) return false;
  for (const Call& c : valid_calls)
    if (!be->set_active(c.list.data(), c.n, err)) return false;
  out->assign(s.reals, 0.0f);
  return iteration(be.get(), err) && be->download(out->data(), err);
}

void section_active(const std::string& backend) {
  Small s;
  std::string err;
  if (!build_small(3, 2, &s, &err)) {
    check("active.problem", false, err);
    return;
  }
  // references from cpu serial: (A) two iterations with all cases, (B) second iteration with cases [0,1]
  std::vector<float> ref_all, ref_01;
  const Call valid01 = {{0, 1}, 2, false, true, ""};
  if (!reference(s, {}, &ref_all, &err) || !reference(s, {valid01}, &ref_01, &err)) {
    check("active.reference", false, err);
    return;
  }
  check("active.reference_runs_differ", differing_words(ref_all, ref_01) > 0, std::to_string(differing_words(ref_all, ref_01)) + " words between all-active and [0,1]");
  const std::vector<Call> bad = {
      {{0, 0}, 2, false, false, "duplicate"},       {{1, 1}, 2, false, false, "duplicate"},    {{0, 1, 0}, 3, false, false, "duplicate"},
      {{2, 0, 2}, 3, false, false, "duplicate"},    {{2, 2, 2}, 3, false, false, "duplicate"}, {{0, 3}, 2, false, false, "range"},
      {{-1}, 1, false, false, "range"},             {{0, 1, 2, 0}, 4, false, false, "count"},  {{0}, -1, false, false, "count"},
      {{0}, 1, true, false, "null"},                {{INT_MAX, 0}, 2, false, false, "range"},  {{INT_MIN}, 1, false, false, "range"},
  };
  for (const Variant& v : variants(backend)) {
    for (int mode = 0; mode < 2; ++mode) {  // 0: refusals while all cases are active; 1: after a valid [0,1]
      const std::string name = "active." + v.text + (mode == 0 ? ".refused_from_all_active" : ".refused_after_valid_subset");
      std::string e;
      std::unique_ptr<Backend> be = swg::make_backend(v.backend, v.cfg, &e);
      if (!be || !be->create(s.p, s.state0.data(), &e) || !iteration(be.get(), &e)) {
        check(name, false, "setup: " + e);
        continue;
      }
      if (mode == 1 && !be->set_active(valid01.list.data(), valid01.n, &e)) {
        check(name, false, "valid list [0,1] refused: " + e);
        continue;
      }
      int accepted = 0, wrong_text = 0;
      std::string first;
      for (const Call& c : bad) {
        std::string why;
        const bool ok = be->set_active(c.null_pointer ? nullptr : c.list.data(), c.n, &why);
        if (ok) {
          ++accepted;
          if (first.empty()) {
            first = "ACCEPTED [";
            for (size_t i = 0; i < c.list.size(); ++i) first += (i ? "," : "") + std::to_string(c.list[i]);
            first += "] n=" + std::to_string(c.n);
          }
          break;  // the backend now holds an illegal active list: stop here and show the damage
        }
        if (why.find(c.keyword) == std::string::npos) {
          ++wrong_text;
          if (first.empty()) first = "refusal without '" + std::string(c.keyword) + "': " + why;
        }
      }
      std::vector<float> got(s.reals, 0.0f);
      std::string e2;
      const bool ran = iteration(be.get(), &e2) && be->download(got.data(), &e2);
      const std::vector<float>& want = mode == 0 ? ref_all : ref_01;
      const size_t diff = ran ? differing_words(got, want) : 0;
      const bool pass = accepted == 0 && wrong_text == 0 && ran && diff == 0;
      check(name, pass,
            pass ? std::to_string(bad.size()) + " illegal lists refused, bytes == run without the calls"
                 : (first.empty() ? "" : first + "; ") + (ran ? std::to_string(diff) + " of " + std::to_string(s.reals) + " state words differ from the legal run" : "run failed: " + e2));
    }
    // a legal reordered subset still works: distinct slots in any order
    std::string e;
    std::unique_ptr<Backend> be = swg::make_backend(v.backend, v.cfg, &e);
    const int32_t reordered[2] = {1, 0};
    std::vector<float> got(s.reals, 0.0f);
    const bool ok = be && be->create(s.p, s.state0.data(), &e) && iteration(be.get(), &e) && be->set_active(reordered, 2, &e) && iteration(be.get(), &e) &&
                    be->download(got.data(), &e);
    check("active." + v.text + ".legal_reordered_subset_runs", ok && differing_words(got, ref_01) == 0, ok ? "bytes == [0,1]" : e);
  }
  // Failed H2D / partial graph-node update on retirement (critic r2/r3 HIGH):
  //   (a) transient failure rolls back device/graph/host state so subsequent sweeps match unchanged control
  //   (b) persistent failure (rollback also fails) latches fatal_ so every subsequent call fails closed
  //   (c) distinguishable retirement [0,1] -> [1] ensures missing prefix restore changes device output
  //   (d) transfer accounting counts every successful prefix H2D copy (initial + rollback) at the copy site
  if (backend == "cuda") {
#if defined(SWG_HAVE_CUDA)
    Small s2;
    if (!build_small(2, 2, &s2, &err)) {
      check("active.fault_inject.problem", false, err);
      return;
    }
    std::vector<float> ref_unchanged;
    if (!reference(s2, {}, &ref_unchanged, &err)) {
      check("active.fault_inject.reference", false, err);
      return;
    }
    // Distinguishable target slot [1] (NOT [0], which would leave the device active prefix unchanged!).
    const int32_t shrink[1] = {1};
    for (const char* ex_c : {"levels", "graph", "coop", "queue"}) {
      const std::string ex = ex_c;
      // (1) transient H2D failure on [0,1] -> [1]: refused, rolled back (1 H2D restore = 8 B), next iter == unchanged [0,1]
      {
        ExecConfig cfg;
        cfg.executor = ex;
        cfg.check_each_sweep = ex == "queue";
        cfg.poll_limit = 1 << 24;
        std::string e;
        std::unique_ptr<Backend> be = swg::make_backend("cuda", cfg, &e);
        const bool setup_ok = be && be->create(s2.p, s2.state0.data(), &e) && iteration(be.get(), &e);
        std::string why;
        bool set_ok = true;
        uint64_t wrap_h2d_ok = 0, wrap_h2d_bytes = 0;
        if (setup_ok) {
          ScopedCudaFault fault(/*h2d_fail=*/1, /*graph_fail_on=*/0, /*graph_fail_rem=*/0);
          set_ok = be->set_active(shrink, 1, &why);
          wrap_h2d_ok = fault.h2d_ok_calls();
          wrap_h2d_bytes = fault.h2d_ok_bytes();
        }
        const swg::BackendReport rep = setup_ok ? be->report() : swg::BackendReport();
        std::vector<float> got(s2.reals, 0.0f);
        std::string e2;
        const bool cont_ok = setup_ok && !set_ok && iteration(be.get(), &e2) && be->download(got.data(), &e2);
        const size_t diff = cont_ok ? differing_words(got, ref_unchanged) : s2.reals;
        const bool h2d_ok = rep.h2d_after_create == 1 && wrap_h2d_ok == 1 && wrap_h2d_bytes == 8;
        check("active.cuda:" + ex + ".h2d_transient_fail_rolls_back", setup_ok && !set_ok && cont_ok && diff == 0 && h2d_ok,
              cont_ok ? ("refused (" + why + "), h2d=" + std::to_string(rep.h2d_after_create) + " (wrap=" + std::to_string(wrap_h2d_ok) + "/" +
                         std::to_string(wrap_h2d_bytes) + "B), diff=" + std::to_string(diff))
                      : ("setup=" + e + " cont=" + e2));
      }
      // (2) persistent H2D failure (rollback also fails): refused AND latches fatal_ (sweep/download/set_active fail closed)
      {
        ExecConfig cfg;
        cfg.executor = ex;
        cfg.check_each_sweep = ex == "queue";
        cfg.poll_limit = 1 << 24;
        std::string e;
        std::unique_ptr<Backend> be = swg::make_backend("cuda", cfg, &e);
        const bool setup_ok = be && be->create(s2.p, s2.state0.data(), &e) && iteration(be.get(), &e);
        std::string why, esw, edl, esa;
        bool set_ok = true;
        uint64_t wrap_h2d_ok = 0;
        if (setup_ok) {
          ScopedCudaFault fault(/*h2d_fail=*/99, /*graph_fail_on=*/0, /*graph_fail_rem=*/0);
          set_ok = be->set_active(shrink, 1, &why);
          wrap_h2d_ok = fault.h2d_ok_calls();
        }
        const swg::BackendReport rep = setup_ok ? be->report() : swg::BackendReport();
        swg::SweepStats st;
        const bool sw_ok = setup_ok ? be->run_sweep(0, false, &st, &esw) : true;
        std::vector<float> got(s2.reals, 0.0f);
        const bool dl_ok = setup_ok ? be->download(got.data(), &edl) : true;
        const bool sa2_ok = setup_ok ? be->set_active(shrink, 1, &esa) : true;
        check("active.cuda:" + ex + ".h2d_persistent_fail_latches_fatal",
              setup_ok && !set_ok && !sw_ok && !dl_ok && !sa2_ok && rep.h2d_after_create == 0 && wrap_h2d_ok == 0,
              "h2d=" + std::to_string(rep.h2d_after_create) + " | set=" + why + " | sweep=" + esw + " | dl=" + edl);
      }
    }
    // (3) transient partial graph-node update failure on [0,1] -> [1]:
    //     4 B new-prefix H2D + 8 B rollback-prefix H2D => h2d_after_create == 2, recovered state == unchanged [0,1]
    {
      ExecConfig cfg;
      cfg.executor = "graph";
      std::string e;
      std::unique_ptr<Backend> be = swg::make_backend("cuda", cfg, &e);
      const bool setup_ok = be && be->create(s2.p, s2.state0.data(), &e) && iteration(be.get(), &e);
      std::string why, e2;
      bool set_ok = true;
      uint64_t wrap_h2d_ok = 0, wrap_h2d_bytes = 0;
      if (setup_ok) {
        ScopedCudaFault fault(/*h2d_fail=*/0, /*graph_fail_on=*/2, /*graph_fail_rem=*/1);
        set_ok = be->set_active(shrink, 1, &why);
        wrap_h2d_ok = fault.h2d_ok_calls();
        wrap_h2d_bytes = fault.h2d_ok_bytes();
      }
      const swg::BackendReport rep = setup_ok ? be->report() : swg::BackendReport();
      std::vector<float> got(s2.reals, 0.0f);
      const bool cont_ok = setup_ok && !set_ok && iteration(be.get(), &e2) && be->download(got.data(), &e2);
      const size_t diff = cont_ok ? differing_words(got, ref_unchanged) : s2.reals;
      const bool h2d_ok = rep.h2d_after_create == 2 && wrap_h2d_ok == 2 && wrap_h2d_bytes == 12;
      check("active.cuda:graph.partial_node_fail_rolls_back", setup_ok && !set_ok && cont_ok && diff == 0 && h2d_ok,
            cont_ok ? ("refused (" + why + "), h2d=" + std::to_string(rep.h2d_after_create) + " (wrap=" + std::to_string(wrap_h2d_ok) + "/" +
                       std::to_string(wrap_h2d_bytes) + "B), diff=" + std::to_string(diff) + "/" + std::to_string(s2.reals))
                    : ("setup=" + e + " cont=" + e2));
    }
    // (3b) 12-task chain (720 words at B=2): transient partial graph-node update failure on [0,1] -> [1]
    {
      swg::GeneralSpec g;
      g.kind = "chain";
      g.ntasks = 12;
      g.mdc = 6;
      g.msc = 4;  // 15 points x 24 bins x 2 cases = 720 words
      Small sc;
      swg::SweepSummary sum[4];
      std::string e;
      bool built = swg::build_general_problem(g, &sc.p, sum, &e);
      if (built) {
        sc.p.ncase = 2;
        sc.p.case_seed = {10, 11};
        sc.reals = static_cast<size_t>(sc.p.ncase) * static_cast<size_t>(sc.p.npoint) * static_cast<size_t>(sc.p.nbins);
        sc.p.budget_bytes = sc.reals * 4 * 3 / 2 + (300ull << 20);
        sc.state0 = swg::probe_state0(sc.p, nullptr, sc.p.case_seed);
      }
      std::vector<float> ref_chain;
      const bool ref_ok = built && reference(sc, {}, &ref_chain, &e);
      ExecConfig cfg;
      cfg.executor = "graph";
      std::unique_ptr<Backend> be = ref_ok ? swg::make_backend("cuda", cfg, &e) : nullptr;
      const bool setup_ok = ref_ok && be && be->create(sc.p, sc.state0.data(), &e) && iteration(be.get(), &e);
      std::string why, e2;
      bool set_ok = true;
      uint64_t wrap_h2d_ok = 0, wrap_h2d_bytes = 0;
      if (setup_ok) {
        ScopedCudaFault fault(/*h2d_fail=*/0, /*graph_fail_on=*/2, /*graph_fail_rem=*/1);
        set_ok = be->set_active(shrink, 1, &why);
        wrap_h2d_ok = fault.h2d_ok_calls();
        wrap_h2d_bytes = fault.h2d_ok_bytes();
      }
      const swg::BackendReport rep = setup_ok ? be->report() : swg::BackendReport();
      std::vector<float> got(sc.reals, 0.0f);
      const bool cont_ok = setup_ok && !set_ok && iteration(be.get(), &e2) && be->download(got.data(), &e2);
      const size_t diff = cont_ok ? differing_words(got, ref_chain) : sc.reals;
      const bool h2d_ok = rep.h2d_after_create == 2 && wrap_h2d_ok == 2 && wrap_h2d_bytes == 12;
      check("active.cuda:graph.partial_node_fail_chain720_rolls_back", setup_ok && !set_ok && cont_ok && sc.reals == 720 && diff == 0 && h2d_ok,
            cont_ok ? ("refused (" + why + "), h2d=" + std::to_string(rep.h2d_after_create) + " (wrap=" + std::to_string(wrap_h2d_ok) + "/" +
                       std::to_string(wrap_h2d_bytes) + "B), diff=" + std::to_string(diff) + "/" + std::to_string(sc.reals))
                    : ("setup=" + e + " cont=" + e2));
    }
    // (4) persistent partial graph-node failure (rollback fails): latches fatal_
    {
      ExecConfig cfg;
      cfg.executor = "graph";
      std::string e;
      std::unique_ptr<Backend> be = swg::make_backend("cuda", cfg, &e);
      const bool setup_ok = be && be->create(s2.p, s2.state0.data(), &e) && iteration(be.get(), &e);
      std::string why, esw, edl;
      bool set_ok = true;
      if (setup_ok) {
        ScopedCudaFault fault(/*h2d_fail=*/0, /*graph_fail_on=*/2, /*graph_fail_rem=*/99);
        set_ok = be->set_active(shrink, 1, &why);
      }
      swg::SweepStats st;
      const bool sw_ok = setup_ok ? be->run_sweep(0, false, &st, &esw) : true;
      std::vector<float> got(s2.reals, 0.0f);
      const bool dl_ok = setup_ok ? be->download(got.data(), &edl) : true;
      check("active.cuda:graph.partial_node_persistent_fail_latches_fatal", setup_ok && !set_ok && !sw_ok && !dl_ok,
            "set=" + why + " | sweep=" + esw + " | dl=" + edl);
    }
    // (5) empty active set (n=0) followed by reactivation (prefix upload) matches cpu-serial
    {
      std::vector<float> ref_empty_then_0;
      const Call c_empty = {{}, 0, true, true, ""}, c_zero = {{0}, 1, false, true, ""};
      bool ref_ok = true;
      {
        ExecConfig rcfg;
        rcfg.executor = "serial";
        std::unique_ptr<Backend> ref = swg::make_backend("cpu", rcfg, &err);
        ref_empty_then_0.assign(s2.reals, 0.0f);
        ref_ok = ref && ref->create(s2.p, s2.state0.data(), &err) && iteration(ref.get(), &err) && ref->set_active(nullptr, 0, &err) &&
                 iteration(ref.get(), &err) && ref->set_active(c_zero.list.data(), 1, &err) && iteration(ref.get(), &err) &&
                 ref->download(ref_empty_then_0.data(), &err);
      }
      (void)c_empty;
      for (const char* ex_c : {"levels", "graph", "coop", "queue"}) {
        const std::string ex = ex_c;
        ExecConfig cfg;
        cfg.executor = ex;
        cfg.check_each_sweep = ex == "queue";
        cfg.poll_limit = 1 << 24;
        std::string e;
        std::unique_ptr<Backend> be = swg::make_backend("cuda", cfg, &e);
        std::vector<float> got(s2.reals, 0.0f);
        const bool ok = ref_ok && be && be->create(s2.p, s2.state0.data(), &e) && iteration(be.get(), &e) && be->set_active(nullptr, 0, &e) &&
                        iteration(be.get(), &e) && be->set_active(c_zero.list.data(), 1, &e) && iteration(be.get(), &e) && be->download(got.data(), &e);
        const swg::BackendReport rep = ok ? be->report() : swg::BackendReport();
        check("active.cuda:" + ex + ".retire_to_zero_and_reactivate_prefix",
              ok && differing_words(got, ref_empty_then_0) == 0 && rep.h2d_after_create == 1,
              ok ? ("h2d=" + std::to_string(rep.h2d_after_create) + " diff=" + std::to_string(differing_words(got, ref_empty_then_0))) : e);
      }
    }
#endif
  }
}

// --- limits ------------------------------------------------------------------------------------------

// A valid problem made of `ntasks` boundary tasks (no access, one level, no edges) with tiny spectra.
ProbeProblem flat_problem(int32_t ntasks, int32_t ncase) {
  ProbeProblem p;
  p.ncase = ncase;
  p.npoint = 3;
  p.mdc = 4;
  p.msc = 1;
  p.nbins = 4;
  for (auto& t : p.sweep) {
    t.tasks.resize(static_cast<size_t>(ntasks));
    for (int32_t i = 0; i < ntasks; ++i) t.tasks[static_cast<size_t>(i)] = swg::ProbeTask{2, 1, 1, 1, 0, i};
    t.level_ptr = {0, ntasks};
    t.rank_order.resize(static_cast<size_t>(ntasks));
    for (int32_t i = 0; i < ntasks; ++i) t.rank_order[static_cast<size_t>(i)] = i;
    t.max_width = ntasks;
    t.succ_ptr.assign(static_cast<size_t>(ntasks) + 1, 0);
    t.indeg.assign(static_cast<size_t>(ntasks), 0);
    t.roots = t.rank_order;
    t.dag_proven = true;
    t.producer_x.assign(static_cast<size_t>(ntasks), swg::kProducerNoRead);
    t.producer_y.assign(static_cast<size_t>(ntasks), swg::kProducerNoRead);
  }
  p.budget_bytes = 64ull << 20;  // small: whatever this test provokes can never become a large allocation
  return p;
}

// create must be refused with `keyword` in the text and without an allocation
void expect_refused(const std::string& name, const Variant& v, const ProbeProblem& p, const char* keyword) {
  std::string e;
  std::unique_ptr<Backend> be = swg::make_backend(v.backend, v.cfg, &e);
  if (!be) {
    check(name, false, "no backend: " + e);
    return;
  }
  // a full-size initial state, so that a backend that wrongly accepts the problem reads valid memory
  const size_t reals = static_cast<size_t>(p.ncase > 0 ? p.ncase : 1) * static_cast<size_t>(p.npoint > 3 ? p.npoint : 3) * (static_cast<size_t>(p.nbins > 0 ? p.nbins : 0) + 1);
  const std::vector<float> state0(reals, 0.0f);
  const bool created = be->create(p, state0.data(), &e);
  const swg::BackendReport r = be->report();
  const bool pass = !created && e.find(keyword) != std::string::npos && r.arena_allocations == 0;
  check(name, pass, created ? "ACCEPTED (create returned true)" : "refused: " + e + " | allocations " + std::to_string(r.arena_allocations));
}

void section_limits(const std::string& backend) {
  // (1) worker counts that overflow the block rounding / the 32-bit ticket counter (queue, coop)
  if (backend == "cuda") {
    std::string err;
    Small s;
    if (!build_small(2, 2, &s, &err)) {
      check("limits.problem", false, err);
      return;
    }
    for (const char* ex : {"queue", "coop"})
      for (const char* mp : {"cta", "warp"}) {
        // not representable: block rounding, 32-bit worker index or the queue's ticket counter overflow
        for (const int32_t w : {INT_MAX, INT_MAX - 1, INT_MAX - 3, INT_MAX - 500})
          expect_refused(std::string("limits.cuda:") + ex + ":" + mp + ".workers=" + std::to_string(w) + "_refused_before_allocation", variant("cuda", ex, mp, w),
                         s.p, "workers");
        // representable but absurd (2^30 workers): coop is refused by residency, the queue by the arena budget
        expect_refused(std::string("limits.cuda:") + ex + ":" + mp + ".workers=2^30_refused_before_allocation", variant("cuda", ex, mp, 1 << 30), s.p,
                       std::string(ex) == "coop" ? "resident" : "budget");
      }
    {
      const Variant v = variant("cuda", "queue", "cta", -5);
      expect_refused("limits.cuda:queue:cta.workers=-5_refused", v, s.p, "workers");
    }
  }
  // (2) task instances = tasks x cases beyond 32 bits: 65536 x 65536 (tables of 1.5 MB, state of 3 MB)
  {
    const ProbeProblem big = flat_problem(65536, 65536);
    for (const Variant& v : variants(backend)) expect_refused("limits." + v.text + ".instances_2^32_refused_before_allocation", v, big, "instances");
    const ProbeProblem edge = flat_problem(46341, 46341);  // 46341^2 = 2^31 + 4 * 1088 + ... > INT32_MAX by 0.0002 %
    for (const Variant& v : variants(backend)) expect_refused("limits." + v.text + ".instances_just_above_int32_refused", v, edge, "instances");
  }
  // (3) structurally wrong tables: each one is refused by name, never interpreted
  {
    struct Bad {
      const char* name;
      const char* keyword;
      void (*damage)(ProbeProblem&);
    };
    const Bad bads[] = {
        {"level_table_does_not_cover_the_tasks", "level", [](ProbeProblem& p) { p.sweep[1].level_ptr.back() -= 1; }},
        {"level_table_not_monotone", "level", [](ProbeProblem& p) { p.sweep[0].level_ptr = {0, 5, 3, static_cast<int32_t>(p.sweep[0].tasks.size())}; }},
        {"declared_width_smaller_than_the_widest_level", "width", [](ProbeProblem& p) { p.sweep[2].max_width -= 1; }},
        {"task_point_out_of_range", "point", [](ProbeProblem& p) { p.sweep[0].tasks[3].k = p.npoint + 1; }},
        {"task_upwind_point_negative", "point", [](ProbeProblem& p) { p.sweep[3].tasks[1].kx = -7; }},
        {"rank_order_not_a_permutation", "rank", [](ProbeProblem& p) { p.sweep[0].rank_order[0] = p.sweep[0].rank_order[1]; }},
        {"bins_not_mdc_times_msc", "bins", [](ProbeProblem& p) { p.nbins += 1; }},
        {"no_cases", "case", [](ProbeProblem& p) { p.ncase = 0; }},
        {"negative_points", "point", [](ProbeProblem& p) { p.npoint = -3; }},
    };
    for (const Bad& b : bads)
      for (const Variant& v : variants(backend)) {
        ProbeProblem p = flat_problem(64, 2);
        b.damage(p);
        expect_refused(std::string("limits.") + v.text + ".table." + b.name, v, p, b.keyword);
      }
    // the conflict DAG of the executors that run by it (cpu topo, cuda queue)
    const Bad dags[] = {
        {"successor_out_of_range", "successor", [](ProbeProblem& p) { p.sweep[0].succ[0] = static_cast<int32_t>(p.sweep[0].tasks.size()); }},
        {"successor_index_not_monotone", "successor", [](ProbeProblem& p) { p.sweep[0].succ_ptr[1] = 5; p.sweep[0].succ_ptr[2] = 1; }},
        {"indegree_one_too_low", "indegree", [](ProbeProblem& p) { p.sweep[0].indeg[1] -= 1; }},
        {"indegree_one_too_high", "indegree", [](ProbeProblem& p) { p.sweep[0].indeg[1] += 1; }},
        {"root_list_names_a_task_with_predecessors", "root", [](ProbeProblem& p) { p.sweep[0].roots.push_back(1); }},
        {"root_list_misses_a_root", "root", [](ProbeProblem& p) { p.sweep[0].roots.clear(); }},
        {"cycle", "cycle", [](ProbeProblem& p) {
           auto& t = p.sweep[0];  // 0 -> 1 -> 2 -> 0 in a table whose counters are consistent
           t.succ_ptr = {0, 1, 2, 3};
           t.succ = {1, 2, 0};
           t.indeg = {1, 1, 1};
           t.roots.clear();
           t.succ2.clear();
         }},
        {"dag_not_proven", "proven", [](ProbeProblem& p) { p.sweep[2].dag_proven = false; p.sweep[2].dag_violation = "test"; }},
    };
    for (const Bad& b : dags)
      for (const Variant& v : variants(backend)) {
        if (v.cfg.executor != "topo" && v.cfg.executor != "queue") continue;
        // chain 0 -> 1 -> 2 (three tasks, three levels)
        ProbeProblem p = flat_problem(3, 2);
        for (auto& t : p.sweep) {
          t.level_ptr = {0, 1, 2, 3};
          t.max_width = 1;
          t.succ_ptr = {0, 1, 2, 2};
          t.succ = {1, 2};
          t.indeg = {0, 1, 1};
          t.roots = {0};
          t.succ2 = {1, -1, 2, -1, -1, -1};
        }
        b.damage(p);
        expect_refused(std::string("limits.") + v.text + ".dag." + b.name, v, p, b.keyword);
      }
    // 4-task bipartite negative fixture (critic r2 HIGH): CSR rows [2,2] and [3,3] vs fixed [2,3] and [2,3]
    // have matching total incoming counts [0,0,2,2] and row lengths, yet describe a different DAG.
    {
      auto make_bipartite4 = []() {
        ProbeProblem p = flat_problem(4, 2);
        for (auto& t : p.sweep) {
          t.level_ptr = {0, 2, 4};
          t.max_width = 2;
          t.succ_ptr = {0, 2, 4, 4, 4};
          t.succ = {2, 3, 2, 3};
          t.indeg = {0, 0, 2, 2};
          t.roots = {0, 1};
          t.succ2 = {2, 3, 2, 3, -1, -1, -1, -1};
        }
        return p;
      };
      for (const Variant& v : variants(backend)) {
        if (v.cfg.executor != "topo" && v.cfg.executor != "queue") continue;
        {
          ProbeProblem p = make_bipartite4();
          p.sweep[0].succ = {2, 2, 3, 3};  // duplicate CSR targets, fixed form still [2,3],[2,3]
          expect_refused("limits." + v.text + ".dag.duplicate_csr_vs_fixed_4task", v, p, "duplicate");
        }
        {
          ProbeProblem p = make_bipartite4();
          p.sweep[0].succ = {2, 2, 3, 3};
          p.sweep[0].succ2.clear();  // duplicate CSR targets without fixed form
          expect_refused("limits." + v.text + ".dag.duplicate_csr_no_fixed_4task", v, p, "duplicate");
        }
        {
          ProbeProblem p = make_bipartite4();
          p.sweep[0].succ2 = {2, 2, 3, 3, -1, -1, -1, -1};  // duplicate fixed targets
          expect_refused("limits." + v.text + ".dag.duplicate_fixed_4task", v, p, "duplicate");
        }
        {
          // intact control must still be accepted and run
          ProbeProblem p = make_bipartite4();
          std::string e;
          std::unique_ptr<Backend> be = swg::make_backend(v.backend, v.cfg, &e);
          const std::vector<float> state0(static_cast<size_t>(p.ncase) * static_cast<size_t>(p.npoint) * static_cast<size_t>(p.nbins), 0.25f);
          std::vector<float> got(state0.size(), 0.0f);
          const bool ok = be && be->create(p, state0.data(), &e) && iteration(be.get(), &e) && be->download(got.data(), &e);
          check("limits." + v.text + ".dag.control_valid_bipartite_4task", ok && differing_words(got, state0) == 0, ok ? "ok" : e);
        }
      }
    }
    // (4) signed int32 dimension/seed overflows and admission before state materialization (host / UBSan)
    if (backend == "cpu") {
      {
        swg::GeneralSpec g;
        g.kind = "chain";
        g.ntasks = 4;
        g.mdc = 65536;
        g.msc = 65536;
        ProbeProblem p;
        swg::SweepSummary sum[4];
        std::string e;
        const bool built = swg::build_general_problem(g, &p, sum, &e);
        check("limits.host.chain_mdc_msc_overflow_refused", !built && !e.empty(), built ? "ACCEPTED" : e);
      }
      {
        swg::GeneralSpec g;
        g.kind = "mesh";
        g.nx = 65536;
        g.ny = 65536;
        g.mdc = 4;
        g.msc = 1;
        ProbeProblem p;
        swg::SweepSummary sum[4];
        std::string e;
        const bool built = swg::build_general_problem(g, &p, sum, &e);
        check("limits.host.mesh_nx_ny_overflow_refused", !built && !e.empty(), built ? "ACCEPTED" : e);
      }
      {
        swg::GeneralSpec g;
        g.kind = "chain";
        g.ntasks = INT_MAX;
        g.mdc = 4;
        g.msc = 1;
        ProbeProblem p;
        swg::SweepSummary sum[4];
        std::string e;
        const bool built = swg::build_general_problem(g, &p, sum, &e);
        check("limits.host.chain_ntasks_overflow_refused", !built && !e.empty(), built ? "ACCEPTED" : e);
      }
      {
        swg::GeneralSpec g;
        g.kind = "chain";
        g.ntasks = 4;
        g.mdc = 4;
        g.msc = 1;
        swg::ProbeOptions opt;
        opt.backend = "cpu-serial";
        opt.ncase = 2;
        opt.case_offset = INT_MAX;
        opt.iterations = 1;
        swg::ProbeResult res;
        std::string e;
        const bool ran = swg::run_probe_general(g, opt, &res, &e);
        check("limits.host.case_offset_int32_overflow_refused", !ran && !e.empty(), ran ? "ACCEPTED" : e);
      }
      {
        // capacity x tasks > INT32_MAX must be refused BEFORE materializing state0 / result state
        ProbeProblem p = flat_problem(65536, 1);
        swg::SweepSummary sum[4];
        for (int s = 0; s < 4; ++s) {
          sum[s].ntasks = 65536;
          sum[s].nlevels = 1;
          sum[s].max_width = 65536;
          sum[s].proven = true;
          sum[s].dag_proven = true;
        }
        swg::ProbeOptions opt;
        opt.backend = "cpu-serial";
        opt.ncase = 65536;
        opt.iterations = 1;
        opt.clock = []() { return 1.0; };
        swg::ProbeResult res;
        std::string e;
        const bool ran = swg::run_problem(p, sum, nullptr, opt, false, &res, &e);
        const bool no_materialize = res.t_probe_state_built == 0.0 && res.state.empty();
        check("limits.host.instances_refused_before_state_materialization", !ran && no_materialize && e.find("instances") != std::string::npos,
              (ran ? "ACCEPTED" : e) + " | t_state=" + std::to_string(res.t_probe_state_built) + " state_size=" + std::to_string(res.state.size()));
      }
    }
    // control: the undamaged fabricated problems are accepted and run
    for (const Variant& v : variants(backend)) {
      ProbeProblem p = flat_problem(64, 2);
      std::string e;
      std::unique_ptr<Backend> be = swg::make_backend(v.backend, v.cfg, &e);
      const std::vector<float> state0(static_cast<size_t>(p.ncase) * static_cast<size_t>(p.npoint) * static_cast<size_t>(p.nbins), 0.25f);
      std::vector<float> got(state0.size(), 0.0f);
      unsigned long long cnt[swg::kNumCounters];
      const bool ok = be && be->create(p, state0.data(), &e) && iteration(be.get(), &e) && be->download(got.data(), &e) && be->counters(cnt, &e);
      check("limits." + v.text + ".control_valid_flat_problem_runs", ok && cnt[swg::kCntTasks] == 4ull * 64ull * 2ull && differing_words(got, state0) == 0,
            ok ? std::to_string(cnt[swg::kCntTasks]) + " tasks counted" : e);
    }
  }
}

// --- math: the checked arithmetic and the plans at their boundaries (no backend, no allocation) ------

void section_math() {
  using swg::Checked;
  using swg::kI32Max;
  {
    Checked c;
    const bool a = c.mul(3037000500LL, 3037000500LL) == 0 && !c.ok;  // > INT64_MAX
    Checked d;
    const bool b = d.add(INT64_MAX, 1) == 0 && !d.ok;
    Checked e;
    // the rounding the old code did as (want + wpb - 1) / wpb in int32: INT_MAX workers, 4 per block
    const bool r = e.ceil_div(kI32Max, 4) == 536870912 && e.ceil_div(0, 4) == 0 && e.ceil_div(1, 4) == 1 && e.ceil_div(8, 4) == 2 && e.ceil_div(INT64_MAX, 1) == INT64_MAX && e.ok;
    Checked f;
    const bool z = f.ceil_div(5, 0) == 0 && !f.ok;
    Checked g;
    const bool neg = g.mul(-1, 5) == 0 && !g.ok;
    Checked h;
    (void)h.mul(INT64_MAX, 2);
    const bool sticky = h.add(1, 1) == 0 && !h.ok;  // a failed chain stays failed
    check("math.checked_mul_add_ceil_div", a && b && r && z && neg && sticky, "");
  }
  swg::ExecShape sh;
  sh.maxw = 67;
  sh.maxtasks = 5125;
  sh.widest_inst = 536;  // Haringvliet, B = 8
  sh.inst = 41000;
  const int64_t grid = kI32Max;
  auto resident = [&](int64_t req, int32_t wpb, int64_t residency, bool all, bool queue, swg::WorkerPlan* pl, std::string* e) {
    return swg::plan_resident(sh, req, wpb, residency, grid, all, queue, pl, e);
  };
  {
    swg::WorkerPlan pl;
    std::string e;
    bool ok = resident(0, 1, 140, false, true, &pl, &e) && pl.blocks == 140 && pl.workers == 140 && pl.nslots == 140;        // default, capped by residency
    ok = ok && resident(0, 4, 112, true, false, &pl, &e) && pl.blocks == 112 && pl.workers == 448;                          // warp
    ok = ok && resident(0, 1, 850, false, true, &pl, &e) && pl.blocks == 536;                                                // not capped
    ok = ok && resident(1, 4, 112, false, true, &pl, &e) && pl.blocks == 1 && pl.workers == 4;                               // G = 1 block
    ok = ok && resident(3 * 140, 1, 140, false, true, &pl, &e) && pl.blocks == 420;                                          // queue beyond residency: allowed
    ok = ok && !resident(3 * 140, 1, 140, true, false, &pl, &e) && e.find("resident") != std::string::npos;                  // coop: refused
    ok = ok && !resident(-1, 1, 140, false, true, &pl, &e) && e.find("workers") != std::string::npos;
    ok = ok && !resident(0, 1, 0, false, true, &pl, &e);                                                                     // nothing can be resident
    check("math.plan_resident_defaults_and_residency", ok, e);
  }
  {
    swg::WorkerPlan pl;
    std::string e;
    // INT_MAX warp workers: 536870912 blocks x 4 = 2^31 workers — the int32 rounding overflow of the old code
    bool ok = !resident(kI32Max, 4, 112, false, true, &pl, &e) && e.find("workers") != std::string::npos;
    ok = ok && !resident(kI32Max - 3, 4, 112, false, true, &pl, &e);  // 2147483644 workers + 41000 instances
    // ticket counter: instances + workers <= INT32_MAX exactly at the boundary
    ok = ok && resident(kI32Max - 41000, 1, 140, false, true, &pl, &e) && pl.workers == kI32Max - 41000;
    ok = ok && !resident(kI32Max - 40999, 1, 140, false, true, &pl, &e) && e.find("ticket") != std::string::npos;
    ok = ok && resident(kI32Max - 40999, 1, kI32Max, true, false, &pl, &e);  // coop has no ticket counter
    // grid limit of the device
    ok = ok && !swg::plan_resident(sh, 70000, 1, 140, 65535, false, true, &pl, &e) && e.find("grid") != std::string::npos;
    ok = ok && swg::plan_resident(sh, 65535, 1, 140, 65535, false, true, &pl, &e);
    check("math.plan_resident_int32_boundaries", ok, e);
  }
  {
    swg::WorkerPlan pl;
    std::string e;
    swg::ExecShape w = sh;
    w.widest_inst = 2147483644;
    bool ok = swg::plan_levels(w, true, 4, grid, &pl, &e) && pl.nslots == 2147483644;
    w.widest_inst = 2147483645;  // padded to 2^31 warp workers
    ok = ok && !swg::plan_levels(w, true, 4, grid, &pl, &e);
    ok = ok && swg::plan_levels(w, false, 4, grid, &pl, &e) && pl.nslots == 2147483645;
    w.widest_inst = 65536;
    ok = ok && !swg::plan_levels(w, false, 4, 65535, &pl, &e) && e.find("grid") != std::string::npos;
    w.widest_inst = 0;
    ok = ok && swg::plan_levels(w, true, 4, grid, &pl, &e) && pl.nslots == 1;
    check("math.plan_levels_int32_boundaries", ok, e);
  }
  {
    std::string e;
    uint64_t b = 0;
    bool ok = swg::region_bytes(int64_t(1) << 45, 8, "x", &b, &e) && b == (uint64_t(1) << 48);
    ok = ok && !swg::region_bytes((int64_t(1) << 45) + 1, 8, "x", &b, &e);
    ok = ok && !swg::region_bytes(int64_t(1) << 62, 8, "x", &b, &e);  // 64-bit overflow
    ok = ok && !swg::region_bytes(-1, 8, "x", &b, &e);
    ok = ok && swg::helper_blocks(static_cast<int64_t>(kI32Max) * 256, 256, grid, "h", &e);
    ok = ok && !swg::helper_blocks(static_cast<int64_t>(kI32Max) * 256 + 1, 256, grid, "h", &e);
    check("math.region_bytes_and_helper_blocks", ok, e);
  }
  {
    // instances: 46340^2 = 2147395600 fits, 46341^2 does not (tables of 4.4 MB, nothing else)
    std::string e;
    swg::ExecShape a, b;
    const ProbeProblem fits = flat_problem(46340, 46340), over = flat_problem(46341, 46341);
    bool ok = swg::exec_shape(fits, true, false, 0, &a, &e) && a.inst == 2147395600LL && a.widest_inst == 2147395600LL && a.maxw == 46340;
    ok = ok && !swg::exec_shape(over, true, false, 0, &b, &e) && e.find("instances") != std::string::npos;
    // the queue helpers at that boundary: last seeded slot and the end-of-sweep invariant
    const int32_t n = 2147395600;
    ok = ok && swg::rq_seed_slot(n - 1, fits.sweep[0].roots.data(), 46340, 46340, 46340) == n - 1 && swg::rq_seed_slot(n, fits.sweep[0].roots.data(), 46340, 46340, 46340) == swg::kRqEmpty &&
         swg::rq_seed_slot(-1, fits.sweep[0].roots.data(), 46340, 46340, 46340) == swg::kRqEmpty;
    const int32_t top[4] = {INT_MAX, INT_MAX - 5, INT_MAX - 5, 0};  // head, tail, done, error
    ok = ok && swg::rq_final_ok(top, INT_MAX - 5, 5) && !swg::rq_final_ok(top, INT_MAX - 5, 6) && !swg::rq_final_ok(top, INT_MAX - 5, INT_MAX);
    check("math.instances_boundary_and_queue_helpers", ok, e);
  }
  {
    std::string e;
    std::vector<uint8_t> seen(3, 0), small(1, 0);
    const int32_t good[3] = {2, 0, 1}, dup[3] = {2, 0, 2};
    bool ok = swg::validate_active(good, 3, 3, &seen, &e) && swg::validate_active(nullptr, 0, 3, &seen, &e) && !swg::validate_active(dup, 3, 3, &seen, &e) &&
              e.find("duplicate") != std::string::npos && !swg::validate_active(good, 3, 3, &small, &e) && swg::validate_active(good, 3, 3, &seen, &e);
    check("math.validate_active", ok, e);
  }
  {
    // critic r2 MEDIUM: narrow int32 addition boundaries without giant allocations
    swg::LevelShape ls;
    bool ok = swg::level_launch_shape(2147483644, 1, true, 4, &ls) && ls.n == 2147483644 && ls.blocks == 536870911 && ls.workers == 2147483644;
    ok = ok && !swg::level_launch_shape(2147483645, 1, true, 4, &ls);  // padded workers = 2^31 -> refused
    ok = ok && swg::level_launch_shape(2147483645, 1, false, 4, &ls) && ls.n == 2147483645 && ls.blocks == 2147483645 && ls.workers == 2147483645;
    ok = ok && swg::level_launch_shape(0, 1, true, 4, &ls) && ls.n == 0 && ls.blocks == 0 && ls.workers == 0;
    // wide case_seed_offset: capacity + seed_index near INT32_MAX must not overflow int32
    const size_t off = swg::case_seed_offset(INT_MAX, INT_MAX - 1);
    ok = ok && off == (static_cast<size_t>(INT_MAX) + static_cast<size_t>(INT_MAX - 1));
    // checked CSR offset accumulation at INT32_MAX boundary without building a giant CSR
    std::vector<int32_t> offs;
    std::string e;
    const int32_t fit_counts[2] = {INT_MAX, 0};
    const int32_t over_counts1[2] = {INT_MAX, 1};
    const int32_t over_counts2[2] = {1073741824, 1073741824};  // 2^30 + 2^30 = 2^31
    ok = ok && swg::sched::checked_csr_offsets(fit_counts, 2, &offs, &e) && offs.size() == 3 && offs[0] == 0 && offs[1] == INT_MAX && offs[2] == INT_MAX;
    ok = ok && !swg::sched::checked_csr_offsets(over_counts1, 2, &offs, &e) && e.find("32-bit") != std::string::npos;
    ok = ok && !swg::sched::checked_csr_offsets(over_counts2, 2, &offs, &e) && e.find("32-bit") != std::string::npos;
    check("math.narrow_int32_addition_boundaries", ok, e);
  }
}

// --- poison: per-task initialisation witness ----------------------------------------------------------

void section_poison(const std::string& backend) {
  for (const int32_t planes : {0, 2}) {
    Small s;
    std::string err;
    if (!build_small(2, planes, &s, &err)) {
      check("poison.problem", false, err);
      return;
    }
    std::vector<float> ref;
    if (!reference(s, {}, &ref, &err)) {
      check("poison.reference", false, err);
      return;
    }
    for (Variant v : variants(backend)) {
      v.cfg.poison_witness = true;
      std::string e;
      std::unique_ptr<Backend> be = swg::make_backend(v.backend, v.cfg, &e);
      std::vector<float> got(s.reals, 0.0f);
      unsigned long long cnt[swg::kNumCounters];
      const bool ran = be && be->create(s.p, s.state0.data(), &e) && iteration(be.get(), &e) && iteration(be.get(), &e) && be->download(got.data(), &e) &&
                       be->counters(cnt, &e);
      const swg::BackendReport r = ran ? be->report() : swg::BackendReport();
      size_t nonfinite = 0;
      for (const float x : got) nonfinite += !(x - x == 0.0f);
      const std::string name = "poison." + v.text + ".smem_planes=" + std::to_string(planes);
      const std::string ev = ran ? std::to_string(r.witness_unpoisoned_tasks) + " of " + std::to_string(r.witness_tasks) + " tasks started on an unpoisoned workspace, " +
                                       std::to_string(differing_words(got, ref)) + " words differ from cpu serial, " + std::to_string(nonfinite) + " non-finite"
                                 : "run failed: " + e;
      if (swg::kDebugChecks) {
        // every task that uses a workspace found all of it poisoned; the task initialises what it reads (no NaN out)
        check(name + ".debug_every_task_starts_poisoned", ran && r.witness_tasks > 0 && r.witness_unpoisoned_tasks == 0 && nonfinite == 0 && differing_words(got, ref) == 0, ev);
      } else {
        // control: without poisoning the witness must see used workspaces (it is not blind)
        check(name + ".release_control_witness_sees_unpoisoned", ran && r.witness_tasks > 0 && r.witness_unpoisoned_tasks > 0 && differing_words(got, ref) == 0, ev);
      }
    }
  }
}

// --- freq_readback: intermediate download() -> sweep() -> download() on frequency-fast layout --------

void section_freq_readback(const std::string& backend) {
  auto run_case = [&](int32_t ncase, bool retire, const std::string& tag) {
    swg::GeneralSpec g;
    g.kind = "chain";
    g.ntasks = 12;
    g.mdc = 6;
    g.msc = 4;  // 15 points x 24 bins = 360 words/case (23,400 words at B=65)
    ProbeProblem p;
    swg::SweepSummary sum[4];
    std::string err;
    if (!swg::build_general_problem(g, &p, sum, &err)) {
      check("freq_readback." + tag + ".problem", false, err);
      return;
    }
    p.ncase = ncase;
    p.case_seed.resize(static_cast<size_t>(ncase));
    for (int32_t b = 0; b < ncase; ++b) p.case_seed[static_cast<size_t>(b)] = 10 + b;
    const size_t reals = static_cast<size_t>(ncase) * static_cast<size_t>(p.npoint) * static_cast<size_t>(p.nbins);
    p.budget_bytes = reals * 4 * 3 / 2 + (300ull << 20);
    const std::vector<float> state0 = swg::probe_state0(p, nullptr, p.case_seed);
    std::vector<int32_t> subset;
    if (retire) {
      for (int32_t b = ncase - 1; b >= 0; b -= 2) subset.push_back(b);  // reversed sparse slots
    }
    // cpu-serial (dir) reference: iter 1 -> download -> (optional retire) -> iter 2 -> download
    std::vector<float> ref1(reals, 0.0f), ref2(reals, 0.0f);
    {
      ExecConfig rcfg;
      rcfg.executor = "serial";
      rcfg.layout = "dir";
      std::unique_ptr<Backend> ref = swg::make_backend("cpu", rcfg, &err);
      bool ok = ref && ref->create(p, state0.data(), &err) && iteration(ref.get(), &err) && ref->download(ref1.data(), &err);
      if (ok && retire) ok = ref->set_active(subset.data(), static_cast<int32_t>(subset.size()), &err);
      ok = ok && iteration(ref.get(), &err) && ref->download(ref2.data(), &err);
      if (!ok) {
        check("freq_readback." + tag + ".reference", false, err);
        return;
      }
    }
    const std::vector<std::string> execs =
        backend == "cpu" ? std::vector<std::string>{"serial", "shuffled", "topo"} : std::vector<std::string>{"levels", "graph", "coop", "queue"};
    for (const std::string& ex : execs) {
      ExecConfig cfg;
      cfg.executor = ex;
      cfg.layout = "freq";
      cfg.check_each_sweep = ex == "queue";
      cfg.poll_limit = 1 << 24;
      std::string e;
      std::unique_ptr<Backend> be = swg::make_backend(backend, cfg, &e);
      std::vector<float> got1(reals, 0.0f), got2(reals, 0.0f), got2b(reals, 0.0f);
      bool ok = be && be->create(p, state0.data(), &e) && iteration(be.get(), &e) && be->download(got1.data(), &e);
      if (ok && retire) ok = be->set_active(subset.data(), static_cast<int32_t>(subset.size()), &e);
      ok = ok && iteration(be.get(), &e) && be->download(got2.data(), &e) && be->download(got2b.data(), &e);
      const size_t d1 = ok ? differing_words(got1, ref1) : reals;
      const size_t d2 = ok ? differing_words(got2, ref2) : reals;
      const size_t d2b = ok ? differing_words(got2b, ref2) : reals;
      check("freq_readback." + backend + ":" + ex + ":freq." + tag, ok && d1 == 0 && d2 == 0 && d2b == 0,
            ok ? ("iter1 diff=" + std::to_string(d1) + " iter2 diff=" + std::to_string(d2) + " repeat_dl diff=" + std::to_string(d2b) + " of " + std::to_string(reals))
               : ("failed: " + e));
    }
  };
  run_case(1, false, "B1_download_sweep_download");
  run_case(65, true, "B65_retire_download_sweep_download");
}

}  // namespace

#if defined(SWG_HAVE_CUDA)
extern "C" {
cudaError_t __real_cudaMemcpy(void* dst, const void* src, size_t count, cudaMemcpyKind kind);
cudaError_t __real_cudaGraphExecKernelNodeSetParams(cudaGraphExec_t hGraphExec, cudaGraphNode_t node, const cudaKernelNodeParams* pNodeParams);

cudaError_t __wrap_cudaMemcpy(void* dst, const void* src, size_t count, cudaMemcpyKind kind) {
  if (g_cuda_wrap.armed && kind == cudaMemcpyHostToDevice) {
    if (g_cuda_wrap.h2d_fail_remaining > 0) {
      --g_cuda_wrap.h2d_fail_remaining;
      return cudaErrorUnknown;
    }
    const cudaError_t e = __real_cudaMemcpy(dst, src, count, kind);
    if (e == cudaSuccess) {
      ++g_cuda_wrap.h2d_ok_calls;
      g_cuda_wrap.h2d_ok_bytes += static_cast<uint64_t>(count);
    }
    return e;
  }
  return __real_cudaMemcpy(dst, src, count, kind);
}

cudaError_t __wrap_cudaGraphExecKernelNodeSetParams(cudaGraphExec_t hGraphExec, cudaGraphNode_t node, const cudaKernelNodeParams* pNodeParams) {
  if (g_cuda_wrap.armed && g_cuda_wrap.graph_fail_on > 0) {
    ++g_cuda_wrap.graph_call;
    if (g_cuda_wrap.graph_call >= g_cuda_wrap.graph_fail_on && g_cuda_wrap.graph_fail_remaining > 0) {
      --g_cuda_wrap.graph_fail_remaining;
      return cudaErrorUnknown;
    }
  }
  return __real_cudaGraphExecKernelNodeSetParams(hGraphExec, node, pNodeParams);
}
}
#endif

int main(int argc, char** argv) {
  std::string backend = "cpu", sections = "active,limits,math,poison,freq_readback", json;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--backend" && i + 1 < argc) backend = argv[++i];
    else if (a == "--sections" && i + 1 < argc) sections = argv[++i];
    else if (a == "--json" && i + 1 < argc) json = argv[++i];
    else {
      std::fprintf(stderr, "usage: test_exec_guard [--backend cpu|cuda] [--sections active,limits,math,poison] [--json FILE]\n");
      return 2;
    }
  }
  if (backend != "cpu" && backend != "cuda") return 2;
  if (backend == "cuda") {
    // shared-machine rule (skill swg-gpu): a CUDA context only under scripts/gpu_run.sh
    const char* be = std::getenv("SWG_BACKEND");
    if ((be && std::string(be) == "cpu") || !std::getenv("SWG_GPU_LOCK_HELD")) {
      std::fprintf(stderr, "test_exec_guard: the cuda backend must run under scripts/gpu_run.sh\n");
      return 2;
    }
    if (!swg::have_cuda_backend()) {
      std::fprintf(stderr, "test_exec_guard: this build has no cuda backend\n");
      return 2;
    }
  }
  const std::string list = "," + sections + ",";
  if (list.find(",active,") != std::string::npos) section_active(backend);
  if (list.find(",limits,") != std::string::npos) section_limits(backend);
  if (list.find(",math,") != std::string::npos) section_math();
  if (list.find(",poison,") != std::string::npos) section_poison(backend);
  if (list.find(",freq_readback,") != std::string::npos) section_freq_readback(backend);
  std::printf("test_exec_guard %s: %d checks, %d failed\n", backend.c_str(), g_checks, g_failed);
  if (!json.empty()) {
    const std::string doc = std::string("{\"tool\":\"test_exec_guard\",\"backend\":") + jstr(backend) + ",\"sections\":" + jstr(sections) + ",\"debug_checks\":" +
                            (swg::kDebugChecks ? "true" : "false") + ",\"checks\":" + std::to_string(g_checks) + ",\"failed\":" + std::to_string(g_failed) +
                            ",\"results\":[" + g_json + "]}\n";
    std::FILE* f = std::fopen(json.c_str(), "wb");
    if (!f || std::fwrite(doc.data(), 1, doc.size(), f) != doc.size() || std::fclose(f) != 0) {
      std::fprintf(stderr, "test_exec_guard: cannot write %s\n", json.c_str());
      return 2;
    }
  }
  return g_failed == 0 ? 0 : 1;
}
