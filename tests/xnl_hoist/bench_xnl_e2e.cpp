// Real End-to-End 2D 100x100 IQUAD=51 SWAN Iteration Benchmark (ADR-0008 G3: >= 20x vs legacy in-level S2).
//
// Usage:
//   bench_xnl_e2e <capsule.swgc> --arm legacy-s2|hoist-s2|hoist-m1pos [--warmup W] [--repeats R]
//   bench_xnl_e2e <capsule.swgc> --verify [--json out.json]
//
// Prints `us_per_pt=<val>` for direct use by `tools/xnl_bench/run_xnl_bench.py --trials 10` (paired ABBA).
// Tracks host heap `operator new` allocations inside the M1-POS iteration loop (asserts 0 loop allocs).
#include <cuda_runtime_api.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <new>
#include <string>
#include <vector>

#include "capsule/capsule.h"
#include "point/m1pos_case.h"
#include "point/m1pos_exec.h"
#include "point/m1pos_solve.h"
#include "s2/s2_case.h"
#include "s2/s2_exec.h"
#include "s2/s2_xnl_hoist.h"

#pragma GCC diagnostic ignored "-Wmismatched-new-delete"
namespace {
std::atomic<unsigned long long> g_heap_news{0};
}
void* operator new(std::size_t n) {
  g_heap_news.fetch_add(1, std::memory_order_relaxed);
  if (void* p = std::malloc(n ? n : 1)) return p;
  throw std::bad_alloc();
}
void* operator new[](std::size_t n) { return ::operator new(n); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }

namespace {

using swg::real;

uint32_t fbits(real x) {
  uint32_t u = 0u;
  std::memcpy(&u, &x, sizeof(u));
  return u;
}

int64_t count_bit_diffs(const std::vector<real>& a, const std::vector<real>& b, int64_t* nonfinite_out = nullptr) {
  int64_t diffs = 0;
  int64_t nf = 0;
  if (a.size() != b.size() || a.empty()) {
    if (nonfinite_out) *nonfinite_out = 1;
    return 1;
  }
  for (size_t i = 0; i < a.size(); ++i) {
    if (!std::isfinite(a[i]) || !std::isfinite(b[i])) ++nf;
    if (fbits(a[i]) != fbits(b[i])) ++diffs;
  }
  if (nonfinite_out) *nonfinite_out = nf;
  return diffs;
}

double now_ms() {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

struct M1RunResult {
  double med_ms = 0.0;
  int32_t iters = 0;
  uint32_t crown_ev = 0u;
  uint64_t plan_bytes = 0ull;
  unsigned long long loop_news = 0ull;
  std::vector<real> ac2;
};

bool run_m1pos_arm(const swg::M1PosInput& in, const swg::M1PosTables& tab, int32_t warmup, int32_t repeats,
                   M1RunResult* out, std::string* err) {
  auto ex = swg::make_m1pos_exec("cuda", tab.mode, false, err);
  if (!ex) return false;
  swg::TExecSpec spec;
  spec.tab = &tab.t;
  spec.spcsig = in.t.spcsig;
  spec.ncase = 1;
  spec.ac1 = (in.t.nstatc == 1 && in.t.ac1 != nullptr);
  spec.executor = "levels";
  spec.mapping = "cta";
  spec.budget_bytes = swg::m1pos_budget_bytes(
      1, 1, tab.t.npoint, tab.t.mdc, tab.t.msc, tab.base.ncols_dev, tab.ws_reals, tab.t.max_width, !tab.sbot.empty(),
      !tab.coslat.empty(), tab.base.iwind != 0, tab.forcing.frozen_p_ok, tab.base.itriad, tab.base.triad.msc4d,
      static_cast<int32_t>(tab.af11.size()), spec.ac1, tab.has_dyndep_itfre, tab.has_sl, 1, tab.base.iquad,
      tab.xnl_plan_bytes);
  swg::M1PosExecOptions eopt;
  eopt.ndepth = 1;
  eopt.nforcing = 1;
  if (!ex->create_m1pos(spec, tab, eopt, err)) return false;

  const size_t nbin = static_cast<size_t>(tab.t.npoint) * static_cast<size_t>(tab.t.mdc) * static_cast<size_t>(tab.t.msc);
  std::vector<real> devcols(static_cast<size_t>(tab.base.ncols_dev) * static_cast<size_t>(tab.t.npoint));

  auto run_once = [&](double* elapsed_ms, unsigned long long* loop_news_out) -> bool {
    swg::M1PosSolveConfig scfg;
    swg::M1PosSolver solver(in, tab, ex.get(), scfg, 1);
    solver.pack_m1cols(in.t.compda, devcols.data());
    if (!ex->clear_state(err)) return false;
    if (!ex->upload_state(0, in.t.ac2, spec.ac1 ? in.t.ac1 : nullptr, err)) return false;
    if (!ex->upload_m1cols(0, devcols.data(), err)) return false;
    if (!ex->reset_counters(err)) return false;
    if (!solver.begin(err)) return false;
    cudaDeviceSynchronize();
    const auto n0 = g_heap_news.load(std::memory_order_relaxed);
    const double t0 = now_ms();
    const bool ok = solver.run(err);
    cudaDeviceSynchronize();
    const double t1 = now_ms();
    const auto n1 = g_heap_news.load(std::memory_order_relaxed);
    if (!ok) return false;
    if (elapsed_ms) *elapsed_ms = (t1 - t0);
    if (loop_news_out) *loop_news_out = (n1 - n0);
    out->iters = solver.iteration();
    return true;
  };

  for (int32_t w = 0; w < warmup; ++w) {
    if (!run_once(nullptr, nullptr)) return false;
  }
  std::vector<double> times;
  times.reserve(static_cast<size_t>(repeats));
  unsigned long long max_news = 0ull;
  for (int32_t r = 0; r < repeats; ++r) {
    double dt = 0.0;
    unsigned long long ln = 0ull;
    if (!run_once(&dt, &ln)) return false;
    times.push_back(dt);
    if (ln > max_news) max_news = ln;
  }
  std::sort(times.begin(), times.end());
  out->med_ms = times[times.size() / 2];
  out->loop_news = max_news;
  out->crown_ev = ex->xnl_crown_events();
  out->plan_bytes = ex->xnl_plan_device_bytes();
  out->ac2.assign(nbin, real(0.0f));
  if (!ex->download_state(0, out->ac2.data(), nullptr, nullptr, err)) return false;
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr,
                 "Usage: bench_xnl_e2e <capsule.swgc> (--arm legacy-s2|hoist-s2|hoist-m1pos | --verify) "
                 "[--warmup W] [--repeats R] [--json out.json]\n");
    return 2;
  }
  const std::string cap_path = argv[1];
  std::string arm;
  std::string json_path;
  bool verify = false;
  int32_t warmup = 0;
  int32_t repeats = 1;

  for (int i = 2; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--arm" && i + 1 < argc) arm = argv[++i];
    else if (a == "--verify") verify = true;
    else if (a == "--warmup" && i + 1 < argc) warmup = std::atoi(argv[++i]);
    else if (a == "--repeats" && i + 1 < argc) repeats = std::atoi(argv[++i]);
    else if (a == "--json" && i + 1 < argc) json_path = argv[++i];
    else {
      std::fprintf(stderr, "Unknown arg: %s\n", a.c_str());
      return 2;
    }
  }

  // Initialize CUDA context before any timed solve so driver startup is not charged to the solve.
  if (cudaFree(0) != cudaSuccess) {
    std::fprintf(stderr, "FATAL: CUDA init failed\n");
    return 2;
  }

  std::string err;
  swg::s2::S2Case s2c{};
  if (!swg::s2::s2_load_capsule_file(cap_path, &s2c, &err) || !swg::s2::s2_admissible(s2c, &err)) {
    std::fprintf(stderr, "S2 load/admit failed: %s\n", err.c_str());
    return 2;
  }
  const int32_t n_pts = std::max(1, s2c.p.mcgrd - 1);

  if (arm == "legacy-s2" || arm == "hoist-s2") {
    swg::s2::S2XnlRunOptions xopt{};
    xopt.enable_hoist = (arm == "hoist-s2");
    xopt.enable_shadow = false;
    swg::s2::S2State st{};
    for (int32_t w = 0; w < warmup; ++w) {
      if (!swg::s2::s2_solve_cuda_xnl(s2c, xopt, &st, &err)) {
        std::fprintf(stderr, "s2_solve_cuda_xnl failed: %s\n", err.c_str());
        return 2;
      }
    }
    std::vector<double> iter_times, full_times;
    iter_times.reserve(static_cast<size_t>(std::max(1, repeats)));
    full_times.reserve(static_cast<size_t>(std::max(1, repeats)));
    for (int32_t r = 0; r < std::max(1, repeats); ++r) {
      cudaDeviceSynchronize();
      const double t0 = now_ms();
      if (!swg::s2::s2_solve_cuda_xnl(s2c, xopt, &st, &err)) {
        std::fprintf(stderr, "s2_solve_cuda_xnl failed: %s\n", err.c_str());
        return 2;
      }
      cudaDeviceSynchronize();
      full_times.push_back(now_ms() - t0);
      iter_times.push_back(st.stats.iter_wall_ms);
    }
    if (arm == "hoist-s2" &&
        ((st.stats.xnl_crown_events & swg::phys::xnl::kXnlCrown2RingRan) == 0u ||
         (st.stats.xnl_crown_events & swg::phys::xnl::kXnlCrownPullPFallback) != 0u)) {
      std::fprintf(stderr, "FATAL: hoist-s2 did not run 2-Ring cleanly (crown_ev=%u)!\n", st.stats.xnl_crown_events);
      return 1;
    }
    std::sort(iter_times.begin(), iter_times.end());
    std::sort(full_times.begin(), full_times.end());
    // Apples-to-apples pure-iteration boundary matching M1PosSolver::run() (Astra A10)!
    const double med_ms = iter_times[iter_times.size() / 2];
    const double full_med_ms = full_times[full_times.size() / 2];
    const int32_t iters = std::max(1, st.stats.iters_run);
    const double us_per_pt = (med_ms * 1000.0) / (static_cast<double>(n_pts) * static_cast<double>(iters));
    std::printf("arm=%s boundary=pure_iter n_pts=%d iters=%d med_ms=%.4f full_ms=%.4f us_per_pt=%.6f crown_ev=%u plan_bytes=%llu\n",
                arm.c_str(), n_pts, iters, med_ms, full_med_ms, us_per_pt, st.stats.xnl_crown_events,
                static_cast<unsigned long long>(st.stats.xnl_plan_device_bytes));
    return 0;
  }

  swg::Capsule cap;
  if (!cap.load(cap_path, &err)) {
    std::fprintf(stderr, "Capsule::load failed: %s\n", err.c_str());
    return 2;
  }
  swg::M1PosInput m1_in;
  if (!swg::load_m1pos_input(swg::CapsuleSource(cap), &m1_in, &err) ||
      !swg::m1pos_admissible_for_status(m1_in, swg::FeatureStatus::GpuImplemented, &err)) {
    std::fprintf(stderr, "M1-POS load/admit failed: %s\n", err.c_str());
    return 2;
  }
  swg::M1PosTables m1_tab;
  swg::M1PosBuildOptions bopt;
  if (!swg::build_m1pos_tables(m1_in, bopt, &m1_tab, &err)) {
    std::fprintf(stderr, "M1-POS build_m1pos_tables failed: %s\n", err.c_str());
    return 2;
  }

  if (arm == "hoist-m1pos") {
    M1RunResult mr{};
    if (!run_m1pos_arm(m1_in, m1_tab, warmup, std::max(1, repeats), &mr, &err)) {
      std::fprintf(stderr, "hoist-m1pos failed: %s\n", err.c_str());
      return 2;
    }
    if ((mr.crown_ev & swg::phys::xnl::kXnlCrown2RingRan) == 0u ||
        (mr.crown_ev & swg::phys::xnl::kXnlCrownPullPFallback) != 0u) {
      std::fprintf(stderr, "FATAL: hoist-m1pos did not run 2-Ring cleanly (crown_ev=%u)!\n", mr.crown_ev);
      return 1;
    }
    if (mr.loop_news != 0ull) {
      std::fprintf(stderr, "FATAL: hoist-m1pos had %llu host heap allocs inside solve loop!\n", mr.loop_news);
      return 1;
    }
    const int32_t iters = std::max(1, mr.iters);
    const double us_per_pt = (mr.med_ms * 1000.0) / (static_cast<double>(n_pts) * static_cast<double>(iters));
    std::printf("arm=hoist-m1pos boundary=pure_iter n_pts=%d iters=%d med_ms=%.4f us_per_pt=%.6f crown_ev=%u plan_bytes=%llu loop_news=%llu\n",
                n_pts, iters, mr.med_ms, us_per_pt, mr.crown_ev,
                static_cast<unsigned long long>(mr.plan_bytes), mr.loop_news);
    return 0;
  }

  if (verify) {
    swg::s2::S2XnlRunOptions xleg{}, xhst{};
    xleg.enable_hoist = false;
    xleg.enable_shadow = false;
    xhst.enable_hoist = true;
    xhst.enable_shadow = false;

    swg::s2::S2State st_leg{}, st_hst{};
    cudaDeviceSynchronize();
    const double t_l0 = now_ms();
    if (!swg::s2::s2_solve_cuda_xnl(s2c, xleg, &st_leg, &err)) {
      std::fprintf(stderr, "verify legacy-s2 failed: %s\n", err.c_str());
      return 2;
    }
    cudaDeviceSynchronize();
    const double leg_full_ms = now_ms() - t_l0;
    const double leg_ms = st_leg.stats.iter_wall_ms;

    const double t_h0 = now_ms();
    if (!swg::s2::s2_solve_cuda_xnl(s2c, xhst, &st_hst, &err)) {
      std::fprintf(stderr, "verify hoist-s2 failed: %s\n", err.c_str());
      return 2;
    }
    cudaDeviceSynchronize();
    const double hst_full_ms = now_ms() - t_h0;
    const double hst_ms = st_hst.stats.iter_wall_ms;

    M1RunResult mr{};
    if (!run_m1pos_arm(m1_in, m1_tab, 0, 1, &mr, &err)) {
      std::fprintf(stderr, "verify hoist-m1pos failed: %s\n", err.c_str());
      return 2;
    }

    int64_t nf_s2 = 0, nf_m1 = 0;
    const int64_t diff_s2_leg = count_bit_diffs(st_hst.ac2, st_leg.ac2, &nf_s2);
    const int64_t diff_m1_leg = count_bit_diffs(mr.ac2, st_leg.ac2, &nf_m1);
    const int64_t diff_m1_s2 = count_bit_diffs(mr.ac2, st_hst.ac2);
    const bool s2_2ring = ((st_hst.stats.xnl_crown_events & swg::phys::xnl::kXnlCrown2RingRan) != 0u) &&
                          ((st_hst.stats.xnl_crown_events & swg::phys::xnl::kXnlCrownPullPFallback) == 0u);
    const bool m1_2ring = ((mr.crown_ev & swg::phys::xnl::kXnlCrown2RingRan) != 0u) &&
                          ((mr.crown_ev & swg::phys::xnl::kXnlCrownPullPFallback) == 0u);
    const bool ok = (diff_s2_leg == 0) && (diff_m1_leg == 0) && (diff_m1_s2 == 0) &&
                    (nf_s2 == 0) && (nf_m1 == 0) && s2_2ring && m1_2ring && (mr.loop_news == 0ull);

    std::printf(
        "[%s] E2E %dx%d (pure_iter boundary, N=%d, MSC=%d, MDC=%d, IQUAD=%d): legacy_s2=%.2f ms (full=%.2f), "
        "hoist_s2=%.2f ms (%.2fx, full=%.2f), hoist_m1pos=%.2f ms (%.2fx) | "
        "bit_diffs: s2_vs_leg=%lld m1_vs_leg=%lld m1_vs_s2=%lld | 2ring_ev=%u/%u loop_news=%llu\n",
        ok ? "PASS" : "FAIL", s2c.p.mxc, s2c.p.myc, n_pts, s2c.p.msc, s2c.p.mdc, s2c.p.iquad, leg_ms, leg_full_ms,
        hst_ms, leg_ms / std::max(1e-6, hst_ms), hst_full_ms, mr.med_ms, leg_ms / std::max(1e-6, mr.med_ms),
        static_cast<long long>(diff_s2_leg), static_cast<long long>(diff_m1_leg),
        static_cast<long long>(diff_m1_s2), st_hst.stats.xnl_crown_events, mr.crown_ev, mr.loop_news);

    if (!json_path.empty()) {
      std::ofstream jf(json_path);
      jf << "{\n"
         << "  \"timing_boundary\": \"pure_iter\",\n"
         << "  \"mxc\": " << s2c.p.mxc << ", \"myc\": " << s2c.p.myc << ", \"n_pts\": " << n_pts << ",\n"
         << "  \"msc\": " << s2c.p.msc << ", \"mdc\": " << s2c.p.mdc << ", \"iquad\": " << s2c.p.iquad << ",\n"
         << "  \"bins_compared\": " << st_hst.ac2.size() << ",\n"
         << "  \"legacy_s2_ms\": " << leg_ms << ", \"hoist_s2_ms\": " << hst_ms << ", \"hoist_m1pos_ms\": " << mr.med_ms << ",\n"
         << "  \"legacy_s2_full_ms\": " << leg_full_ms << ", \"hoist_s2_full_ms\": " << hst_full_ms << ",\n"
         << "  \"hoist_s2_speedup_vs_legacy_s2\": " << (leg_ms / std::max(1e-6, hst_ms)) << ",\n"
         << "  \"hoist_m1pos_speedup_vs_legacy_s2\": " << (leg_ms / std::max(1e-6, mr.med_ms)) << ",\n"
         << "  \"diff_hoist_s2_vs_legacy_s2\": " << diff_s2_leg << ",\n"
         << "  \"diff_hoist_m1pos_vs_legacy_s2\": " << diff_m1_leg << ",\n"
         << "  \"diff_hoist_m1pos_vs_hoist_s2\": " << diff_m1_s2 << ",\n"
         << "  \"s2_crown_events\": " << st_hst.stats.xnl_crown_events << ",\n"
         << "  \"m1pos_crown_events\": " << mr.crown_ev << ",\n"
         << "  \"m1pos_loop_allocs\": " << mr.loop_news << ",\n"
         << "  \"pass\": " << (ok ? "true" : "false") << "\n"
         << "}\n";
    }
    return ok ? 0 : 1;
  }

  std::fprintf(stderr, "Must specify --arm or --verify\n");
  return 2;
}
