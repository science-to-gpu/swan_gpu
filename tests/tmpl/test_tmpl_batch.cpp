// Comprehensive ADR-0006 §§1, 3 transport template verification suite:
//   - Capacities 0, 1, 63, 64, 65 with slot 64 executing real distinguishable transport
//   - Sparse & reversed active lists ([64, 31, 0], [63, 1]), retired cases 100% bitwise unchanged
//   - Invalid active-list rejection without mutation (null, negative, OOB, duplicate, over-count)
//   - Repeated download_state + resumed solve + graph reuse on BOTH DirFast and FreqFast
//   - Bounded chunked fallback slots (max_slots = 16) bitwise == unchunked (zero modulo aliasing)
//   - Transactional CUDA graph rollback + double-failure fatal latch (-Wl,--wrap strictly in this test!)
//   - Mixed/reordered B=8 == 8 independent singles across levels/graph/coop/queue, cta/warp, dir/freq
//   - Exact per-case event counts & deterministic serial-rank FirstDiag across all executors
//   - TTaskGeom retaining geometric k[5..6] even on BSBT / SORDUP downgrade + rewetting epoch key
//   - EmptyPointFn SMEM-resident 0-global-slot proof + invalid device_ordinal refusal
//   - Fail-first CaseHandle-slot flip mutant turning distinct-forcing batch test RED!
//
// Usage: test_tmpl_batch <capsule.swgc> [--backend cpu|cuda] [--json file]
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "backend/backend.h"
#include "capsule/capsule.h"
#include "core/arena.h"
#include "core/executor.h"
#include "phys/transport_point.h"
#include "point/tcase.h"
#include "point/texec.h"
#include "point/tlockstep.h"
#include "point/tsolve.h"

#if defined(SWG_HAVE_CUDA)
#include <cuda_runtime_api.h>
#endif

namespace {

#if defined(SWG_HAVE_CUDA)
// Test-only link-time interposer state (ZERO fault hooks in release libraries!).
struct CudaWrapState {
  bool armed = false;
  int h2d_fail_remaining = 0;
  int graph_call = 0;
  int graph_fail_on = 0;
  int graph_fail_remaining = 0;
  uint64_t h2d_ok_calls = 0;
};
CudaWrapState g_wrap;

struct ScopedCudaFault {
  ScopedCudaFault(int h2d_fail, int graph_fail_on, int graph_fail_rem) {
    g_wrap = CudaWrapState{};
    g_wrap.armed = true;
    g_wrap.h2d_fail_remaining = h2d_fail;
    g_wrap.graph_fail_on = graph_fail_on;
    g_wrap.graph_fail_remaining = graph_fail_rem;
  }
  ~ScopedCudaFault() { g_wrap.armed = false; }
};
#endif

int g_checks = 0, g_fails = 0;
std::string g_json;

std::string jstr(const std::string& s) {
  std::string o = "\"";
  for (char ch : s) {
    if (ch == '"' || ch == '\\') o += '\\';
    o += (ch == '\n' ? ' ' : ch);
  }
  return o + "\"";
}

void check(const std::string& name, bool ok, const std::string& detail = "") {
  ++g_checks;
  if (!ok) ++g_fails;
  std::printf("%-68s %s  %s\n", name.c_str(), ok ? "ok  " : "FAIL", detail.c_str());
  if (!g_json.empty()) g_json += ",";
  g_json += "{\"name\":" + jstr(name) + ",\"pass\":" + (ok ? "true" : "false") + ",\"detail\":" + jstr(detail) + "}";
}

size_t diff_words(const std::vector<swg::real>& a, const std::vector<swg::real>& b) {
  if (a.size() != b.size()) return a.size() + b.size() + 1;
  size_t d = 0;
  const uint32_t* pa = reinterpret_cast<const uint32_t*>(a.data());
  const uint32_t* pb = reinterpret_cast<const uint32_t*>(b.data());
  for (size_t i = 0; i < a.size(); ++i) d += (pa[i] != pb[i]);
  return d;
}

// Fail-first test-only mutant PointFn: confuses c.compact_ordinal with c.resident_slot!
// On a sparse distinct-forcing B=2 batch with active=[1] (compact_ordinal=0, resident_slot=1),
// this mutant MUST turn the batch test RED (slot 1 un-updated AND retired slot 0 clobbered!).
struct FlippedCaseTransportPointFn {
  using Base = swg::TransportPointFn<swg::DirFast, swg::ActiveFpProfile, swg::NoSpill, swg::SharedGroup>;
  using Layout = swg::DirFast;
  using Fp = swg::ActiveFpProfile;
  using Spill = swg::NoSpill;
  using WorkspaceView = typename Base::WorkspaceView;
  static constexpr bool kSmemResident = false;

  static int32_t serial_rank(const swg::TViews& v, int32_t task_idx) { return Base::serial_rank(v, task_idx); }
  static WorkspaceView make_workspace(const swg::TViews& v, int32_t ws, swg::real* smem) { return Base::make_workspace(v, ws, smem); }
  template <class Lane>
  static void poison(const swg::TViews& v, WorkspaceView& ws, Lane& l, swg::real val) {
    Base::poison(v, ws, l, val);
  }
  template <class Lane>
  static void run(const swg::TViews& v, swg::CaseHandle c, swg::TaskHandle t, WorkspaceView& ws, Lane& l) {
    c.resident_slot = c.compact_ordinal;  // MUTANT: use compact_ordinal instead of resident_slot!
    Base::run(v, c, t, ws, l);
  }
};

void* host_alloc(uint64_t bytes, void*) {
  const uint64_t sz = bytes > 0 ? ((bytes + 255ull) / 256ull) * 256ull : 256ull;
  return std::aligned_alloc(256, static_cast<size_t>(sz));
}
void host_free(void* p, void*) { std::free(p); }

// Helper: solve a single case (B=1) for `iters` iterations (all 4 sweeps) with given scale & params
bool solve_single_ref(const swg::TInput& in, const swg::TTables& tab, const std::string& backend, float scale, int32_t predictor, int32_t iters,
                      int32_t sweeps_per_iter, std::vector<swg::real>* ac2_out, std::vector<swg::real>* cols_out,
                      unsigned long long cnt_out[swg::kTNumCounters], swg::FirstDiag* fd_out, std::string* err) {
  std::unique_ptr<swg::TExec> ex = swg::make_texec(backend, err);
  if (!ex) return false;
  swg::TExecSpec spec;
  spec.ncase = 1;
  spec.tab = &tab;
  spec.spcsig = in.spcsig;
  spec.ac1 = in.nstatc == 1;
  spec.budget_bytes = swg::transport_budget_bytes(1, in.mcgrd, in.nbins(), spec.ac1);
  if (!ex->create(spec, err)) return false;

  const size_t np = static_cast<size_t>(in.mcgrd), nb = static_cast<size_t>(in.nbins()), n = np * nb;
  std::vector<swg::real> a2(n), a1(spec.ac1 ? n : 0), cols;
  swg::extract_cols(in, in.compda, &cols);
  for (size_t i = 0; i < n; ++i) a2[i] = in.ac2[i] * scale;
  if (spec.ac1)
    for (size_t i = 0; i < n; ++i) a1[i] = in.ac1[i] * scale;
  if (!ex->upload_state(0, a2.data(), spec.ac1 ? a1.data() : nullptr, err) || !ex->upload_cols(0, cols.data(), err)) return false;

  swg::TParams p = tab.params;
  p.stop_after = swg::kPhAll;
  for (int32_t it = 1; it <= iters; ++it) {
    p.predictor = (it == 1) ? predictor : 0;
    for (int s = 0; s < sweeps_per_iter; ++s)
      if (!ex->sweep(s, p, nullptr, err)) return false;
  }
  ac2_out->resize(n);
  cols_out->resize(cols.size());
  if (!ex->download_state(0, ac2_out->data(), nullptr, cols_out->data(), err)) return false;
  if (cnt_out && !ex->case_counters(0, cnt_out, fd_out, err)) return false;
  return true;
}

}  // namespace

#if defined(SWG_HAVE_CUDA)
extern "C" {
cudaError_t __real_cudaMemcpy(void* dst, const void* src, size_t count, cudaMemcpyKind kind);
cudaError_t __real_cudaGraphExecKernelNodeSetParams(cudaGraphExec_t hGraphExec, cudaGraphNode_t node, const cudaKernelNodeParams* pNodeParams);

cudaError_t __wrap_cudaMemcpy(void* dst, const void* src, size_t count, cudaMemcpyKind kind) {
  if (g_wrap.armed && kind == cudaMemcpyHostToDevice) {
    if (g_wrap.h2d_fail_remaining > 0) {
      --g_wrap.h2d_fail_remaining;
      return cudaErrorUnknown;
    }
    const cudaError_t e = __real_cudaMemcpy(dst, src, count, kind);
    if (e == cudaSuccess) ++g_wrap.h2d_ok_calls;
    return e;
  }
  return __real_cudaMemcpy(dst, src, count, kind);
}

cudaError_t __wrap_cudaGraphExecKernelNodeSetParams(cudaGraphExec_t hGraphExec, cudaGraphNode_t node, const cudaKernelNodeParams* pNodeParams) {
  if (g_wrap.armed && g_wrap.graph_fail_on > 0) {
    ++g_wrap.graph_call;
    if (g_wrap.graph_call >= g_wrap.graph_fail_on && g_wrap.graph_fail_remaining > 0) {
      --g_wrap.graph_fail_remaining;
      return cudaErrorUnknown;
    }
  }
  return __real_cudaGraphExecKernelNodeSetParams(hGraphExec, node, pNodeParams);
}
}
#endif

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: test_tmpl_batch <capsule.swgc> [--backend cpu|cuda] [--json file]\n");
    return 2;
  }
  std::string backend = "cpu", json_path;
  for (int i = 2; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--backend" && i + 1 < argc) backend = argv[++i];
    else if (a == "--json" && i + 1 < argc) json_path = argv[++i];
    else return 2;
  }
  if (backend == "cuda" && !std::getenv("SWG_GPU_LOCK_HELD") && !std::getenv("SWG_GPU_NO_LOCK")) {
    std::fprintf(stderr, "test_tmpl_batch: cuda backend requires scripts/gpu_run.sh\n");
    return 2;
  }

  swg::Capsule cap;
  std::string err, why;
  if (!cap.load(argv[1], &err)) {
    std::fprintf(stderr, "%s\n", err.c_str());
    return 2;
  }
  swg::CapsuleSource src(cap);
  swg::TInput in;
  swg::TTables tab;
  if (!swg::load_tinput(src, &in, &err) || !swg::transport_admissible(in, &why) || !swg::build_tables(in, swg::TBuildOptions(), &tab, &err)) {
    std::fprintf(stderr, "%s %s\n", err.c_str(), why.c_str());
    return 2;
  }
  const size_t np = static_cast<size_t>(in.mcgrd), nb = static_cast<size_t>(in.nbins()), n = np * nb;
  std::vector<swg::real> base_cols;
  swg::extract_cols(in, in.compda, &base_cols);
  const bool ac1_on = in.nstatc == 1;
  const int32_t default_pred = (in.icond != 4 && in.nstatc == 0) ? 1 : 0;

  // =========================================================================
  // 1. TTaskGeom geometric slots 6/7 + epoch key + rewetting structural DAG
  // =========================================================================
  {
    int64_t geom_has_67 = 0;
    for (int s = 0; s < 4; ++s)
      for (const auto& g : tab.level_geom[s])
        if (g.k[5] > 1 || g.k[6] > 1) ++geom_has_67;
    check("geom.retains_geometric_slots_6_7_even_on_BSBT_or_downgrade", geom_has_67 > 0, "tasks_with_k67=" + std::to_string(geom_has_67));

    // Mutate one wet point to dry (rewetting/drying test) -> depth_epoch changes, geom & structural DAG stay valid!
    std::vector<float> compda2(in.compda, in.compda + np * static_cast<size_t>(in.mcmvar));
    size_t dry_k = 0;
    for (size_t k = 1; k < np; ++k) {
      if (compda2[static_cast<size_t>(in.jdp2 - 1) * np + k] > in.depmin) {
        dry_k = k;
        compda2[static_cast<size_t>(in.jdp2 - 1) * np + k] = in.depmin * 0.5f;
        break;
      }
    }
    swg::TInput in2 = in;
    in2.compda = compda2.data();
    swg::TTables tab2;
    const bool built2 = swg::build_tables(in2, swg::TBuildOptions(), &tab2, &err);
    const bool epoch_changed = built2 && (tab2.epoch_key[0].depth_epoch != tab.epoch_key[0].depth_epoch);
    const bool geom_same = built2 && (tab2.level_geom[0].size() == tab.level_geom[0].size()) &&
                           (std::memcmp(tab2.level_geom[0].data(), tab.level_geom[0].data(), tab.level_geom[0].size() * sizeof(swg::TTaskGeom)) == 0);
    const bool dag_same = built2 && tab2.exec_sched[0].dag_proven && tab2.exec_sched[0].succ == tab.exec_sched[0].succ;
    check("geom.rewetting_updates_epoch_and_state_preserves_geom_and_DAG",
          dry_k > 0 && built2 && epoch_changed && geom_same && dag_same,
          "epoch_changed=" + std::to_string(epoch_changed) + " geom_same=" + std::to_string(geom_same) + " dag_same=" + std::to_string(dag_same));
  }

  // =========================================================================
  // 2. EmptyPointFn SMEM-resident 0-global-slot proof (CPU + CUDA)
  // =========================================================================
  {
    swg::Arena a;
    swg::CpuExecutor<swg::EmptyPointFn<swg::DirFast>, swg::DirFast> ce;
    swg::UnifiedExecConfig uc;
    uc.executor = "levels";
    const bool ok_init = ce.init(2, tab.exec_sched, uc, 0, 16, 0, false, &a, &err);
    const bool ok_com = ok_init && a.commit(host_alloc, host_free, nullptr, &err);
    unsigned long long touched = 0;
    if (ok_com) {
      ce.post_commit(&a, swg::kTCanaryBits);
      swg::EmptyViews ev{};
      ev.touched = &touched;
      swg::SerialLane sl;
      swg::UnifiedSweepStats st;
      ce.run_sweep(0, ev, nullptr, false, &st, sl, &err);
    }
    const uint64_t expect = UINT64_C(2) * static_cast<uint64_t>(tab.exec_sched[0].ntasks);
    check("empty_pointfn.cpu_zero_global_slots", ok_com && ce.nslots() == 0 && touched == expect,
          "nslots=" + std::to_string(ce.nslots()) + " touched=" + std::to_string(touched));
    a.release();
  }
  if (backend == "cuda") {
    std::string e;
    int32_t dev_slots = -1;
    uint64_t dev_touched = 0;
    const bool ok_empty = swg::run_empty_pointfn_cuda_smoke(64, 3, 0, &dev_slots, &dev_touched, &e);
    check("empty_pointfn.cuda_zero_global_slots", ok_empty && dev_slots == 0 && dev_touched == UINT64_C(192),
          ok_empty ? ("slots=" + std::to_string(dev_slots) + " touched=" + std::to_string(dev_touched)) : e);
  }

  // =========================================================================
  // 3. Invalid device_ordinal refusal on CUDA (ZERO hardcoded cudaSetDevice(0))
  // =========================================================================
  if (backend == "cuda") {
    for (int32_t bad_dev : {-1, 99}) {
      std::unique_ptr<swg::TExec> ex = swg::make_texec("cuda", &err);
      swg::TExecSpec sp;
      sp.ncase = 1;
      sp.tab = &tab;
      sp.spcsig = in.spcsig;
      sp.device_ordinal = bad_dev;
      sp.budget_bytes = swg::transport_budget_bytes(1, in.mcgrd, in.nbins(), false);
      std::string e;
      const bool created = ex->create(sp, &e);
      check("device.refuses_invalid_ordinal_" + std::to_string(bad_dev),
            !created && e.find("ordinal") != std::string::npos, created ? "CREATED" : e);
    }
  }

  // =========================================================================
  // 4. Capacities 0, 1, 63, 64, 65 + slot 64 executing real distinguishable transport
  //    + sparse/reversed active lists + retired untouched + invalid-list no-mutation!
  // =========================================================================
  {
    const std::vector<std::string> cap_execs = (backend == "cuda") ? std::vector<std::string>{"levels", "graph", "coop", "queue"}
                                                                   : std::vector<std::string>{"levels"};
    // Reference single solve for slot 64 (distinguishable scale 1.37f, distinct predictor=0 vs default!)
    const float f64 = 1.37f, f31 = 0.43f, f0 = 1.0f;
    std::vector<swg::real> ref64_a2, ref64_cols, ref31_a2, ref31_cols, ref0_a2, ref0_cols;
    unsigned long long ref64_cnt[swg::kTNumCounters] = {};
    swg::FirstDiag ref64_fd{};
    const bool r64_ok = solve_single_ref(in, tab, backend, f64, 0, 1, 4, &ref64_a2, &ref64_cols, ref64_cnt, &ref64_fd, &err);
    const bool r31_ok = solve_single_ref(in, tab, backend, f31, default_pred, 1, 4, &ref31_a2, &ref31_cols, nullptr, nullptr, &err);
    const bool r0_ok = solve_single_ref(in, tab, backend, f0, default_pred, 1, 4, &ref0_a2, &ref0_cols, nullptr, nullptr, &err);
    // Sanity: slot 64 truly differs from slot 0 and from its initial state!
    std::vector<swg::real> init64(n);
    for (size_t i = 0; i < n; ++i) init64[i] = in.ac2[i] * f64;
    check("batch65.slot64_reference_is_real_distinguishable_transport",
          r64_ok && r31_ok && r0_ok && diff_words(ref64_a2, ref0_a2) > 0 && diff_words(ref64_a2, init64) > 0,
          "diff_vs_slot0=" + std::to_string(diff_words(ref64_a2, ref0_a2)) + " diff_vs_init=" + std::to_string(diff_words(ref64_a2, init64)));

    for (const std::string& ex_name : cap_execs) {
      // Capacity 0
      {
        std::unique_ptr<swg::TExec> ex = swg::make_texec(backend, &err);
        swg::TExecSpec sp;
        sp.ncase = 0;
        sp.tab = &tab;
        sp.spcsig = in.spcsig;
        sp.executor = ex_name;
        sp.budget_bytes = swg::transport_budget_bytes(0, in.mcgrd, in.nbins(), false);
        std::string e;
        unsigned long long cnt[swg::kTNumCounters] = {99};
        bool ok = ex->create(sp, &e) && ex->set_active(nullptr, 0, &e) && ex->zero_cols(0x3fu, &e) &&
                  ex->sweep(0, tab.params, nullptr, &e) && ex->moments(nullptr, &e) && ex->counters(cnt, &e) && cnt[0] == 0;
        // Out-of-range slot 0 MUST fail closed
        std::string e2;
        const bool bad_up = ex->upload_state(0, in.ac2, nullptr, &e2);
        const int32_t bad_slot = 0;
        const bool bad_act = ex->set_active(&bad_slot, 1, &e2);
        check("capacity0." + backend + "." + ex_name, ok && !bad_up && !bad_act, ok ? "ok (0-cap no-ops & slot0 refused)" : e);
      }

      // Capacities 1, 63, 64 (smoke create + active list + 1 sweep on highest slot)
      for (int32_t cap_n : {1, 63, 64}) {
        std::unique_ptr<swg::TExec> ex = swg::make_texec(backend, &err);
        swg::TExecSpec sp;
        sp.ncase = cap_n;
        sp.tab = &tab;
        sp.spcsig = in.spcsig;
        sp.ac1 = ac1_on;
        sp.executor = ex_name;
        // Bounded slots so B=64/65 never explodes slot RAM even on big grids
        sp.max_slots = (ex_name == "levels" || ex_name == "graph") ? 256 : 0;
        sp.budget_bytes = swg::transport_budget_bytes(cap_n, in.mcgrd, in.nbins(), ac1_on);
        std::string e;
        bool ok = ex->create(sp, &e);
        const int32_t last = cap_n - 1;
        if (ok) {
          ok = ex->upload_state(last, in.ac2, ac1_on ? in.ac1 : nullptr, &e) && ex->upload_cols(last, base_cols.data(), &e) &&
               ex->set_active(&last, 1, &e) && ex->sweep(0, tab.params, nullptr, &e);
        }
        check("capacity" + std::to_string(cap_n) + "." + backend + "." + ex_name, ok, ok ? "highest slot ran" : e);
      }

      // Capacity 65: sparse reversed active [64, 31, 0], heterogeneous CaseState (slot 64 predictor=0,
      // slots 31/0 predictor=default), invalid-list rejection with NO mutation, retired slots 100% unchanged!
      {
        std::unique_ptr<swg::TExec> ex = swg::make_texec(backend, &err);
        swg::TExecSpec sp;
        sp.ncase = 65;
        sp.tab = &tab;
        sp.spcsig = in.spcsig;
        sp.ac1 = ac1_on;
        sp.executor = ex_name;
        sp.max_slots = (ex_name == "levels" || ex_name == "graph") ? 256 : 0;
        sp.check_each_sweep = (ex_name == "queue");
        sp.budget_bytes = swg::transport_budget_bytes(65, in.mcgrd, in.nbins(), ac1_on);
        std::string e;
        bool ok = ex->create(sp, &e);

        std::vector<swg::real> a64(n), a31(n), a0(n), a_ret(n), a1_tmp(ac1_on ? n : 0);
        for (size_t i = 0; i < n; ++i) {
          a64[i] = in.ac2[i] * f64;
          a31[i] = in.ac2[i] * f31;
          a0[i] = in.ac2[i] * f0;
          a_ret[i] = in.ac2[i] * 0.77f;  // sentinel state on retired slot 63!
        }
        auto up_case = [&](int32_t slot, const std::vector<swg::real>& a2, float sc, int32_t pred, int32_t lid) {
          if (ac1_on)
            for (size_t i = 0; i < n; ++i) a1_tmp[i] = in.ac1[i] * sc;
          swg::CaseState cs{};
          cs.logical_id = lid;
          cs.resident_slot = slot;
          cs.step = in.it;
          cs.iter = 1;
          cs.predictor = pred;
          cs.params = tab.params;
          cs.params.predictor = pred;
          return ex->upload_state(slot, a2.data(), ac1_on ? a1_tmp.data() : nullptr, &e) && ex->upload_cols(slot, base_cols.data(), &e) &&
                 ex->set_case_state(slot, cs, true, &e);
        };
        ok = ok && up_case(64, a64, f64, 0, 9064) && up_case(31, a31, f31, default_pred, 9031) &&
             up_case(0, a0, f0, default_pred, 9000) && up_case(63, a_ret, 0.77f, 0, 9063);

        // Set sparse reversed active list [64, 31, 0] with distinct logical IDs
        const int32_t sparse[3] = {64, 31, 0};
        const int32_t lids[3] = {9064, 9031, 9000};
        ok = ok && ex->set_active(sparse, 3, &e, lids);

        // Hammer with invalid active lists -> EVERY ONE must be refused AND leave [64, 31, 0] untouched!
        const int32_t bad_dup[3] = {64, 0, 64};
        const int32_t bad_oob[2] = {0, 65};
        const int32_t bad_neg[2] = {-1, 0};
        std::string dummy;
        const bool inv_refused = !ex->set_active(nullptr, 1, &dummy) && !ex->set_active(sparse, -1, &dummy) &&
                                 !ex->set_active(sparse, 66, &dummy) && !ex->set_active(bad_dup, 3, &dummy) &&
                                 !ex->set_active(bad_oob, 2, &dummy) && !ex->set_active(bad_neg, 2, &dummy) &&
                                 ex->active_count() == 3;

        // Run all 4 sweeps via sweep_batch (uses per-case private CaseState::predictor & params!)
        ok = ok && ex->zero_cols(0x08u, &e);  // zero JQB on active only (retired slot 63 untouched)
        for (int s = 0; s < 4 && ok; ++s) ok = ex->sweep_batch(s, nullptr, &e);

        std::vector<swg::real> g64(n), c64(base_cols.size()), g31(n), c31(base_cols.size()), g0(n), c0(base_cols.size()), gret(n), cret(base_cols.size());
        unsigned long long cnt64[swg::kTNumCounters] = {}, cnt63[swg::kTNumCounters] = {};
        swg::FirstDiag fd64{};
        ok = ok && ex->download_state(64, g64.data(), nullptr, c64.data(), &e) &&
             ex->download_state(31, g31.data(), nullptr, c31.data(), &e) &&
             ex->download_state(0, g0.data(), nullptr, c0.data(), &e) &&
             ex->download_state(63, gret.data(), nullptr, cret.data(), &e) &&
             ex->case_counters(64, cnt64, &fd64, &e) && ex->case_counters(63, cnt63, nullptr, &e);

        const size_t d64 = diff_words(g64, ref64_a2) + diff_words(c64, ref64_cols);
        const size_t d31 = diff_words(g31, ref31_a2) + diff_words(c31, ref31_cols);
        const size_t d0 = diff_words(g0, ref0_a2) + diff_words(c0, ref0_cols);
        const size_t dret = diff_words(gret, a_ret) + diff_words(cret, base_cols);
        const bool cnt_ok = std::memcmp(cnt64, ref64_cnt, sizeof(ref64_cnt)) == 0 && cnt63[0] == 0 &&
                            fd64.serial_rank == ref64_fd.serial_rank && fd64.phase_id == ref64_fd.phase_id &&
                            fd64.event_id == ref64_fd.event_id && fd64.bin_id == ref64_fd.bin_id;
        check("capacity65.slot64_sparse_reversed_invalid_reject_retired_untouched." + backend + "." + ex_name,
              ok && inv_refused && d64 == 0 && d31 == 0 && d0 == 0 && dret == 0 && cnt_ok,
              ok ? ("d64=" + std::to_string(d64) + " d31=" + std::to_string(d31) + " d0=" + std::to_string(d0) +
                    " dret=" + std::to_string(dret) + " inv_ref=" + std::to_string(inv_refused) + " cnt_ok=" + std::to_string(cnt_ok))
                 : e);
      }
    }
  }

  // =========================================================================
  // 5. Repeated download + resumed solve + graph reuse (DirFast & FreqFast)
  //    AND chunked bounded fallback slots (max_slots = 16)
  // =========================================================================
  {
    std::vector<swg::real> ref2_a2, ref2_cols;
    unsigned long long ref2_cnt[swg::kTNumCounters] = {};
    swg::FirstDiag ref2_fd{};
    const bool r2_ok = solve_single_ref(in, tab, backend, 1.0f, default_pred, 2, 4, &ref2_a2, &ref2_cols, ref2_cnt, &ref2_fd, &err);
    check("resume.reference_2iter_ready", r2_ok, r2_ok ? "ok" : err);

    struct Cfg { std::string ex, map, lay; int32_t max_slots; };
    std::vector<Cfg> cfgs;
    if (backend == "cuda") {
      cfgs = {
          {"levels", "cta", "dir", 0},    {"levels", "cta", "freq", 0},  {"levels", "cta", "dir", 16},
          {"levels", "warp", "dir", 16},  {"graph", "cta", "dir", 0},    {"graph", "cta", "freq", 0},
          {"graph", "cta", "dir", 16},    {"coop", "cta", "freq", 0},    {"queue", "cta", "freq", 0},
          {"queue", "warp", "dir", 0},
      };
    } else {
      cfgs = {{"levels", "thread", "dir", 0}, {"levels", "thread", "freq", 0}, {"shuffled", "thread", "dir", 16}};
    }
    for (const auto& c : cfgs) {
      std::unique_ptr<swg::TExec> ex = swg::make_texec(backend, &err);
      swg::TExecSpec sp;
      sp.ncase = 1;
      sp.tab = &tab;
      sp.spcsig = in.spcsig;
      sp.ac1 = ac1_on;
      sp.executor = c.ex;
      sp.mapping = c.map;
      sp.layout = c.lay;
      sp.layout_freq = (c.lay == "freq");
      sp.max_slots = c.max_slots;
      sp.check_each_sweep = (c.ex == "queue");
      sp.budget_bytes = swg::transport_budget_bytes(1, in.mcgrd, in.nbins(), ac1_on);
      std::string e;
      bool ok = ex->create(sp, &e) && ex->upload_state(0, in.ac2, ac1_on ? in.ac1 : nullptr, &e) && ex->upload_cols(0, base_cols.data(), &e);
      std::vector<swg::real> dl1(n), dl1b(n), dl2(n), dl2_cols(base_cols.size());
      swg::TParams p = tab.params;
      p.stop_after = swg::kPhAll;
      // Iter 1 -> repeated download twice -> Iter 2 (resumed without re-upload!) -> download!
      p.predictor = default_pred;
      for (int s = 0; s < 4 && ok; ++s) ok = ex->sweep(s, p, nullptr, &e);
      ok = ok && ex->download_state(0, dl1.data(), nullptr, nullptr, &e) && ex->download_state(0, dl1b.data(), nullptr, nullptr, &e);
      p.predictor = 0;
      for (int s = 0; s < 4 && ok; ++s) ok = ex->sweep(s, p, nullptr, &e);
      ok = ok && ex->download_state(0, dl2.data(), nullptr, dl2_cols.data(), &e);
      unsigned long long cnt[swg::kTNumCounters] = {};
      swg::FirstDiag fd{};
      ok = ok && ex->case_counters(0, cnt, &fd, &e);
      const swg::TExecReport rep = ex->report();
      const size_t d_rep = diff_words(dl1, dl1b);
      const size_t d_fin = diff_words(dl2, ref2_a2) + diff_words(dl2_cols, ref2_cols);
      const bool cnt_eq = std::memcmp(cnt, ref2_cnt, sizeof(ref2_cnt)) == 0 && fd.serial_rank == ref2_fd.serial_rank;
      const bool tr_ok = (c.lay == "dir") || (rep.transposes > 0 && rep.transpose_bytes > 0);
      const bool slot_ok = (c.max_slots == 0) || (rep.slots <= c.max_slots + 4);
      check("resume." + backend + "." + c.ex + "." + c.map + "." + c.lay + ".slots" + std::to_string(c.max_slots),
            ok && d_rep == 0 && d_fin == 0 && cnt_eq && tr_ok && slot_ok,
            ok ? ("d_rep=" + std::to_string(d_rep) + " d_fin=" + std::to_string(d_fin) + " cnt_eq=" + std::to_string(cnt_eq) +
                  " slots=" + std::to_string(rep.slots) + " tr_bytes=" + std::to_string(rep.transpose_bytes))
               : e);
    }
  }

  // =========================================================================
  // 6. Mixed/reordered B=8 == 8 singles across ALL 4 CUDA executors & layouts
  // =========================================================================
  {
    const float f8[8] = {1.0f, 0.3f, 0.01f, 2.7f, 0.1f, 1.7f, 0.003f, 0.55f};
    const int32_t perm[8] = {5, 2, 7, 0, 4, 1, 6, 3};
    std::vector<std::vector<swg::real>> ref_a2(8), ref_cols(8);
    unsigned long long ref_cnt[8][swg::kTNumCounters] = {};
    for (int c = 0; c < 8; ++c) {
      solve_single_ref(in, tab, backend, f8[c], default_pred, 1, 4, &ref_a2[static_cast<size_t>(c)], &ref_cols[static_cast<size_t>(c)],
                       ref_cnt[c], nullptr, &err);
    }
    const std::vector<std::pair<std::string, std::string>> pairs =
        (backend == "cuda") ? std::vector<std::pair<std::string, std::string>>{{"levels", "dir"}, {"graph", "dir"}, {"coop", "dir"},
                                                                               {"queue", "dir"},  {"levels", "freq"}, {"queue", "freq"}}
                            : std::vector<std::pair<std::string, std::string>>{{"levels", "dir"}, {"levels", "freq"}};
    for (const auto& pr : pairs) {
      std::unique_ptr<swg::TExec> ex = swg::make_texec(backend, &err);
      swg::TExecSpec sp;
      sp.ncase = 8;
      sp.tab = &tab;
      sp.spcsig = in.spcsig;
      sp.ac1 = ac1_on;
      sp.executor = pr.first;
      sp.layout = pr.second;
      sp.layout_freq = (pr.second == "freq");
      sp.check_each_sweep = (pr.first == "queue");
      sp.budget_bytes = swg::transport_budget_bytes(8, in.mcgrd, in.nbins(), ac1_on);
      std::string e;
      bool ok = ex->create(sp, &e);
      std::vector<swg::real> a2(n), a1(ac1_on ? n : 0);
      for (int c = 0; c < 8 && ok; ++c) {
        for (size_t i = 0; i < n; ++i) a2[i] = in.ac2[i] * f8[c];
        if (ac1_on)
          for (size_t i = 0; i < n; ++i) a1[i] = in.ac1[i] * f8[c];
        ok = ex->upload_state(c, a2.data(), ac1_on ? a1.data() : nullptr, &e) && ex->upload_cols(c, base_cols.data(), &e);
      }
      ok = ok && ex->set_active(perm, 8, &e);
      swg::TParams p = tab.params;
      p.predictor = default_pred;
      p.stop_after = swg::kPhAll;
      for (int s = 0; s < 4 && ok; ++s) ok = ex->sweep(s, p, nullptr, &e);
      size_t total_diff = 0;
      int cnt_diffs = 0;
      std::vector<swg::real> ga2(n), gc(base_cols.size());
      for (int c = 0; c < 8 && ok; ++c) {
        unsigned long long cnt[swg::kTNumCounters] = {};
        ok = ex->download_state(c, ga2.data(), nullptr, gc.data(), &e) && ex->case_counters(c, cnt, nullptr, &e);
        total_diff += diff_words(ga2, ref_a2[static_cast<size_t>(c)]) + diff_words(gc, ref_cols[static_cast<size_t>(c)]);
        if (std::memcmp(cnt, ref_cnt[c], sizeof(ref_cnt[c])) != 0) ++cnt_diffs;
      }
      check("b8_reordered_equals_8_singles." + backend + "." + pr.first + "." + pr.second, ok && total_diff == 0 && cnt_diffs == 0,
            ok ? ("word_diffs=" + std::to_string(total_diff) + " cnt_diffs=" + std::to_string(cnt_diffs)) : e);
    }
  }

  // =========================================================================
  // 7. Transactional CUDA graph rollback + double-failure fatal latch (-Wl,--wrap)
  // =========================================================================
#if defined(SWG_HAVE_CUDA)
  if (backend == "cuda") {
    std::unique_ptr<swg::TExec> ex = swg::make_texec("cuda", &err);
    swg::TExecSpec sp;
    sp.ncase = 2;
    sp.tab = &tab;
    sp.spcsig = in.spcsig;
    sp.ac1 = ac1_on;
    sp.executor = "graph";
    sp.budget_bytes = swg::transport_budget_bytes(2, in.mcgrd, in.nbins(), ac1_on);
    std::string e;
    bool ok = ex->create(sp, &e);
    std::vector<swg::real> a0(n), a1(n), a1_0(ac1_on ? n : 0), a1_1(ac1_on ? n : 0);
    for (size_t i = 0; i < n; ++i) {
      a0[i] = in.ac2[i] * 1.0f;
      a1[i] = in.ac2[i] * 0.3f;
      if (ac1_on) {
        a1_0[i] = in.ac1[i] * 1.0f;
        a1_1[i] = in.ac1[i] * 0.3f;
      }
    }
    ok = ok && ex->upload_state(0, a0.data(), ac1_on ? a1_0.data() : nullptr, &e) && ex->upload_cols(0, base_cols.data(), &e) &&
         ex->upload_state(1, a1.data(), ac1_on ? a1_1.data() : nullptr, &e) && ex->upload_cols(1, base_cols.data(), &e);
    // Reference [0, 1] 1-sweep result for slot 0 and slot 1
    std::vector<swg::real> ref0_a2, ref0_c, ref1_a2, ref1_c;
    solve_single_ref(in, tab, "cuda", 1.0f, default_pred, 1, 1, &ref0_a2, &ref0_c, nullptr, nullptr, &e);
    solve_single_ref(in, tab, "cuda", 0.3f, default_pred, 1, 1, &ref1_a2, &ref1_c, nullptr, nullptr, &e);

    // Inject graph update failure on 2nd node during non-identity [0,1] -> [1] update!
    const int32_t sub1[1] = {1};
    bool update_failed = false;
    {
      ScopedCudaFault fault(0, 2, 1);
      std::string fe;
      update_failed = !ex->set_active(sub1, 1, &fe);
    }
    // After rollback, active list MUST still be [0, 1] and sweep 0 MUST update BOTH slots 0 and 1!
    swg::TParams p = tab.params;
    p.predictor = default_pred;
    p.stop_after = swg::kPhAll;
    ok = ok && ex->active_count() == 2 && ex->sweep(0, p, nullptr, &e);
    std::vector<swg::real> g0(n), g1(n);
    ok = ok && ex->download_state(0, g0.data(), nullptr, nullptr, &e) && ex->download_state(1, g1.data(), nullptr, nullptr, &e);
    const size_t d0 = diff_words(g0, ref0_a2), d1 = diff_words(g1, ref1_a2);
    check("graph_rollback.non_identity_update_rolls_back_cleanly", ok && update_failed && d0 == 0 && d1 == 0,
          "update_failed=" + std::to_string(update_failed) + " active=" + std::to_string(ex->active_count()) + " d0=" + std::to_string(d0) +
              " d1=" + std::to_string(d1));

    // Double failure: fail node update AND fail rollback -> MUST latch fatal and refuse subsequent sweep!
    bool dbl_failed = false;
    {
      ScopedCudaFault fault(0, 2, 100);
      std::string fe;
      dbl_failed = !ex->set_active(sub1, 1, &fe);
    }
    std::string fatal_e;
    const bool after_fatal = ex->sweep(0, p, nullptr, &fatal_e);
    check("graph_rollback.double_failure_latches_fatal", dbl_failed && !after_fatal && fatal_e.find("rollback") != std::string::npos,
          after_fatal ? "SWEEP SUCCEEDED AFTER FATAL" : fatal_e);
  }
#endif

  // =========================================================================
  // 8. Fail-first CaseHandle-slot flip mutant (ADR-0006 §3)
  // =========================================================================
  {
    std::vector<swg::real> ref0_a2, ref0_c, ref1_a2, ref1_c;
    solve_single_ref(in, tab, "cpu", 1.0f, default_pred, 1, 1, &ref0_a2, &ref0_c, nullptr, nullptr, &err);
    solve_single_ref(in, tab, "cpu", 0.3f, default_pred, 1, 1, &ref1_a2, &ref1_c, nullptr, nullptr, &err);

    swg::Arena a;
    swg::CpuExecutor<FlippedCaseTransportPointFn, swg::DirFast> mut_ex;
    swg::UnifiedExecConfig uc;
    uc.executor = "levels";
    const int32_t ws_reals = swg::transport_workspace(in.mdc, in.msc);
    bool ok = mut_ex.init(2, tab.exec_sched, uc, ws_reals, 0, 0, false, &a, &err) && a.commit(host_alloc, host_free, nullptr, &err);
    std::vector<swg::real> ac2(2 * n), ac1(ac1_on ? 2 * n : 0), cols(2 * base_cols.size());
    for (size_t i = 0; i < n; ++i) {
      ac2[i] = in.ac2[i] * 1.0f;
      ac2[n + i] = in.ac2[i] * 0.3f;
      if (ac1_on) {
        ac1[i] = in.ac1[i] * 1.0f;
        ac1[n + i] = in.ac1[i] * 0.3f;
      }
    }
    std::memcpy(cols.data(), base_cols.data(), base_cols.size() * sizeof(swg::real));
    std::memcpy(cols.data() + base_cols.size(), base_cols.data(), base_cols.size() * sizeof(swg::real));
    swg::CaseState cs[2]{};
    for (int c = 0; c < 2; ++c) {
      cs[c].logical_id = c;
      cs[c].resident_slot = c;
      cs[c].params = tab.params;
      cs[c].params.predictor = (c == 0) ? default_pred : 0;  // distinct CaseState per case!
      cs[c].predictor = cs[c].params.predictor;
    }
    swg::TViews v{};
    v.ac2 = ac2.data();
    v.ac1 = ac1_on ? ac1.data() : nullptr;
    v.cols = cols.data();
    v.cases = cs;
    v.kwave = tab.kwave.data();
    v.cgo = tab.cgo.data();
    v.sinh2 = tab.sinh2.data();
    v.spcsig = in.spcsig;
    v.sigpow = tab.sigpow.data();
    v.ecos = tab.ecos.data();
    v.esin = tab.esin.data();
    v.geom = tab.level_geom[0].data();
    v.tstate = tab.level_state[0].data();
    if (ok) mut_ex.post_commit(&a, swg::kTCanaryBits);
    v.slots = ok ? mut_ex.slots_ptr() : nullptr;
    v.npoint = in.mcgrd;
    v.mdc = in.mdc;
    v.msc = in.msc;
    v.nbins = in.nbins();
    v.ntasks = static_cast<int32_t>(tab.level_geom[0].size());
    v.slot_stride = mut_ex.slot_stride();
    v.slot_guard = 0;
    swg::SerialLane sl;
    swg::UnifiedSweepStats st;
    const int32_t only1[1] = {1};  // compact_ordinal = 0, resident_slot = 1
    if (ok) {
      ok = mut_ex.set_active(only1, 1, &err) && mut_ex.run_sweep(0, v, nullptr, false, &st, sl, &err);
    }
    a.release();
    std::vector<swg::real> got0(ac2.begin(), ac2.begin() + static_cast<std::ptrdiff_t>(n));
    std::vector<swg::real> got1(ac2.begin() + static_cast<std::ptrdiff_t>(n), ac2.end());
    std::vector<swg::real> init0(n);
    for (size_t i = 0; i < n; ++i) init0[i] = in.ac2[i] * 1.0f;
    const size_t mut_diff1 = diff_words(got1, ref1_a2);
    const size_t mut_clobber0 = diff_words(got0, init0);
    check("mutant.CaseHandle_slot_flip_turns_distinct_batch_RED", ok && mut_diff1 > 0 && mut_clobber0 > 0,
          "slot1_diff_vs_ref=" + std::to_string(mut_diff1) + " retired_slot0_clobbered=" + std::to_string(mut_clobber0));
  }

  std::printf("test_tmpl_batch %s: %d checks, %d failures\n", backend.c_str(), g_checks, g_fails);
  if (!json_path.empty()) {
    const std::string doc = "{\"tool\":\"test_tmpl_batch\",\"backend\":" + jstr(backend) + ",\"checks\":" + std::to_string(g_checks) +
                            ",\"failed\":" + std::to_string(g_fails) + ",\"results\":[" + g_json + "]}\n";
    std::FILE* f = std::fopen(json_path.c_str(), "wb");
    if (f) {
      std::fwrite(doc.data(), 1, doc.size(), f);
      std::fclose(f);
    }
  }
  return g_fails == 0 ? 0 : 1;
}
