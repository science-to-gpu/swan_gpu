// E2 Roofline Microbenchmark for ADR-0008 Mode-1 Strict 2-Ring SMEM CUDA Engine (lane xnl-strict-core).
//
// Measures on locked idle GPU (MSC=31, MDC=36, N_pts=10,000, warmup discarded, >= 5 repeats):
//   1. Arm A (L2/RO-cache rotation-uniform broadcast, kStageRecs=false) across blockDim.x in {96,128,160,192,256}
//   2. Arm B (1-class <= 1,440 B SMEM staging, kStageRecs=true) across blockDim.x in {64,128,256}
//   3. Auto occupancy-selected xnl_hoist_launch_2ring across IQUAD=51 (deep), IQUAD=52 (WAM dscale),
//      and IQUAD=53 (10 m finite depth + 50-key sloping beach depth-sorted)
//   4. Head-to-head comparison vs legacy xnl_cuda.cuh (tiled in 256-pt chunks to avoid 9.1 GB OOM!)
//      + exact 0-bit-diff cross-check between 2-Ring and legacy xnl_cuda.cuh!
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "math/bits.h"
#include "phys/xnl/xnl_2ring.h"
#include "phys/xnl/xnl_2ring_cuda.cuh"
#include "phys/xnl/xnl_cuda.cuh"
#include "phys/xnl/xnl_plan_build.h"
#include "phys/xnl/xnl_plan_contract.h"
#include "phys/xnl/xnl_tables.h"

using namespace swg;
using namespace swg::phys::xnl;

namespace {

constexpr real kPiSwan = real(3.1415927410125732421875f);
constexpr real kGrav = real(9.81f);
constexpr real kDepMin = real(0.05f);
constexpr real kPwTail1 = real(4.0f);

#define CUDA_OK(expr)                                                                                  \
  do {                                                                                                 \
    const cudaError_t _e = (expr);                                                                     \
    if (_e != cudaSuccess) {                                                                           \
      std::fprintf(stderr, "CUDA ERROR at %s:%d: %s (%d)\n", __FILE__, __LINE__, cudaGetErrorString(_e), \
                   static_cast<int>(_e));                                                              \
      std::exit(2);                                                                                    \
    }                                                                                                  \
  } while (0)

void build_grid(int32_t msc, int32_t mdc, real fmin, real fmax,
                std::vector<real>& sigma, std::vector<real>& dir_rad) {
  sigma.resize(static_cast<size_t>(msc));
  const real q = std::pow(fmax / fmin, real(1.0f) / static_cast<real>(msc - 1));
  for (int32_t is = 0; is < msc; ++is) {
    sigma[static_cast<size_t>(is)] = real(2.0f) * kPiSwan * fmin * std::pow(q, static_cast<real>(is));
  }
  dir_rad.resize(static_cast<size_t>(mdc));
  const real ddir = real(2.0f) * kPiSwan / static_cast<real>(mdc);
  for (int32_t id = 0; id < mdc; ++id) {
    dir_rad[static_cast<size_t>(id)] = static_cast<real>(id) * ddir;
  }
}

void fill_spectrum(int32_t mdc, int32_t msc, const real* spcsig, const real* dir_rad,
                   real fp_hz, real th0_rad, real spread_p, real scale, real swell_amp,
                   real* out_ac2) {
  for (int32_t is = 0; is < msc; ++is) {
    const real f = spcsig[is] / (real(2.0f) * kPiSwan);
    const real r = f / fp_hz;
    const real r4 = r * r * r * r;
    const real pm = std::exp(-1.25f / r4) / (r4 * r);
    const real sig_j = (f <= fp_hz) ? 0.07f : 0.09f;
    const real g_exp = std::exp(-0.5f * ((f - fp_hz) / (sig_j * fp_hz)) * ((f - fp_hz) / (sig_j * fp_hz)));
    const real ef = scale * pm * std::pow(3.3f, g_exp);
    const real f_sw = 0.095f;
    const real rs = f / f_sw;
    const real ef_sw = swell_amp * std::exp(-12.0f * (rs - 1.0f) * (rs - 1.0f));
    for (int32_t id = 0; id < mdc; ++id) {
      const real dth = dir_rad[id] - th0_rad;
      const real c = std::cos(0.5f * dth);
      const real d1 = std::pow(c * c, spread_p);
      const real dth2 = dir_rad[id] - (th0_rad + 0.9f);
      const real c2 = std::cos(0.5f * dth2);
      const real d2 = std::pow(c2 * c2, 4.0f);
      const real e2d = ef * d1 + ef_sw * d2;
      out_ac2[is * mdc + id] = e2d / spcsig[is];
    }
  }
}

struct ArmResult {
  std::string name;
  int32_t n_pts = 0;
  int32_t block_threads = 0;
  int32_t smem_bytes = 0;
  int32_t active_ctas_per_sm = 0;
  double med_ms = 0.0;
  double min_ms = 0.0;
  double max_ms = 0.0;
  double us_per_pt = 0.0;
  double pts_per_sec = 0.0;
  int64_t bit_diffs_vs_legacy = -1;
};

template <class LaunchFn>
void time_cuda_fn(int32_t warmup, int32_t repeats, LaunchFn&& fn,
                  double& med_ms, double& min_ms, double& max_ms) {
  for (int32_t i = 0; i < warmup; ++i) {
    fn();
    CUDA_OK(cudaDeviceSynchronize());
  }
  cudaEvent_t ev0, ev1;
  CUDA_OK(cudaEventCreate(&ev0));
  CUDA_OK(cudaEventCreate(&ev1));
  std::vector<double> times(static_cast<size_t>(repeats));
  for (int32_t r = 0; r < repeats; ++r) {
    CUDA_OK(cudaEventRecord(ev0, 0));
    fn();
    CUDA_OK(cudaEventRecord(ev1, 0));
    CUDA_OK(cudaEventSynchronize(ev1));
    float ms = 0.0f;
    CUDA_OK(cudaEventElapsedTime(&ms, ev0, ev1));
    times[static_cast<size_t>(r)] = static_cast<double>(ms);
  }
  CUDA_OK(cudaEventDestroy(ev0));
  CUDA_OK(cudaEventDestroy(ev1));
  std::sort(times.begin(), times.end());
  min_ms = times.front();
  max_ms = times.back();
  med_ms = times[times.size() / 2];
}

}  // namespace

int main(int argc, char** argv) {
  int32_t n_pts = 10000;
  int32_t repeats = 5;
  std::string json_path;
  std::string single_arm;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--n-pts") == 0 && i + 1 < argc) n_pts = std::atoi(argv[++i]);
    if (std::strcmp(argv[i], "--npts") == 0 && i + 1 < argc) n_pts = std::atoi(argv[++i]);
    if (std::strcmp(argv[i], "--repeats") == 0 && i + 1 < argc) repeats = std::atoi(argv[++i]);
    if (std::strcmp(argv[i], "--json") == 0 && i + 1 < argc) json_path = argv[++i];
    if (std::strcmp(argv[i], "--single-arm") == 0 && i + 1 < argc) single_arm = argv[++i];
  }

  DeviceCaps caps{};
  if (!xnl_query_device_caps(-1, &caps)) {
    std::fprintf(stderr, "FATAL: failed to query CUDA DeviceCaps\n");
    return 2;
  }
  // Initialize CUDA context before timing plan build+upload so cold driver init is not charged to plan51.
  CUDA_OK(cudaFree(0));

  constexpr int32_t kMsc = 31;
  constexpr int32_t kMdc = 36;
  constexpr int32_t kNb = kMsc * kMdc;
  std::vector<real> sig, dir;
  build_grid(kMsc, kMdc, 0.04f, 1.0f, sig, dir);

  // Build 16 distinct realistic JONSWAP+swell spectra (including wrapped 0/360 deg peaks) tiled across n_pts.
  std::vector<real> templates(16u * kNb, real(0.0f));
  for (int32_t t = 0; t < 16; ++t) {
    const real fp = 0.10f + 0.012f * static_cast<real>(t);
    const real th0 = static_cast<real>(t) * (real(2.0f) * kPiSwan / real(16.0f)) + 0.03f;
    const real sp = 2.0f + static_cast<real>(t % 4);
    const real sc = 0.08f + 0.01f * static_cast<real>(t % 5);
    const real sw = (t % 3 == 0) ? 0.03f : 0.0f;
    fill_spectrum(kMdc, kMsc, sig.data(), dir.data(), fp, th0, sp, sc, sw,
                  templates.data() + static_cast<size_t>(t) * kNb);
  }
  std::vector<real> h_ac2(static_cast<size_t>(n_pts) * kNb);
  for (int32_t p = 0; p < n_pts; ++p) {
    std::memcpy(h_ac2.data() + static_cast<size_t>(p) * kNb,
                templates.data() + static_cast<size_t>(p & 15) * kNb, kNb * sizeof(real));
  }

  std::vector<real> h_dep51(static_cast<size_t>(n_pts), real(2000.0f));
  std::vector<int32_t> h_pt(static_cast<size_t>(n_pts)), h_cs(static_cast<size_t>(n_pts), 0),
      h_tb(static_cast<size_t>(n_pts), 0);
  for (int32_t p = 0; p < n_pts; ++p) h_pt[static_cast<size_t>(p)] = p;

  const XnlConfig cfg51 = xnl_make_config(1, 3, kGrav, -kPwTail1, kDepMin, real(0.0f), real(0.0f), kPiSwan);
  XnlRingPlan plan51;
  const auto tb0 = std::chrono::steady_clock::now();
  const XnlPlanStatus ps = plan51.build_and_upload<false>(cfg51, sig.data(), dir.data(), kMsc, kMdc,
                                                          h_dep51.data(), 1);
  const auto tb1 = std::chrono::steady_clock::now();
  const double plan51_build_ms = std::chrono::duration<double, std::milli>(tb1 - tb0).count();
  if (ps != XnlPlanStatus::kOk) {
    std::fprintf(stderr, "FATAL: plan51 build_and_upload failed (%d)\n", static_cast<int>(ps));
    return 2;
  }

  // Device buffers for 2-Ring (0 B/pt pair scratch!)
  real *d_ac2 = nullptr, *d_mem = nullptr, *d_dep = nullptr;
  int32_t *d_pt = nullptr, *d_cs = nullptr, *d_tb = nullptr;
  CUDA_OK(cudaMalloc(&d_ac2, h_ac2.size() * sizeof(real)));
  CUDA_OK(cudaMalloc(&d_mem, h_ac2.size() * sizeof(real)));
  CUDA_OK(cudaMalloc(&d_dep, h_dep51.size() * sizeof(real)));
  CUDA_OK(cudaMalloc(&d_pt, h_pt.size() * sizeof(int32_t)));
  CUDA_OK(cudaMalloc(&d_cs, h_cs.size() * sizeof(int32_t)));
  CUDA_OK(cudaMalloc(&d_tb, h_tb.size() * sizeof(int32_t)));
  CUDA_OK(cudaMemcpy(d_ac2, h_ac2.data(), h_ac2.size() * sizeof(real), cudaMemcpyHostToDevice));
  CUDA_OK(cudaMemcpy(d_dep, h_dep51.data(), h_dep51.size() * sizeof(real), cudaMemcpyHostToDevice));
  CUDA_OK(cudaMemcpy(d_pt, h_pt.data(), h_pt.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
  CUDA_OK(cudaMemcpy(d_cs, h_cs.data(), h_cs.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
  CUDA_OK(cudaMemcpy(d_tb, h_tb.data(), h_tb.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

  XnlHoistLaunchArgs args{};
  args.n_work = n_pts;
  args.work_pt_idx = d_pt;
  args.work_case_idx = d_cs;
  args.work_table_idx = d_tb;
  args.ac2 = d_ac2;
  args.memnl4 = d_mem;
  args.depth = d_dep;
  args.elide_dead_tail = true;

  if (!single_arm.empty()) {
    if (single_arm == "2ring") {
      XnlLaunchConfig lcfg{};
      double med_ms = 0, min_ms = 0, max_ms = 0;
      time_cuda_fn(1, std::max(1, repeats), [&]() {
        const XnlPlanStatus st =
            xnl_hoist_launch_2ring_tuned<false, false>(plan51.device_view(), args, 0, 0, false, &lcfg);
        if (st != XnlPlanStatus::kOk) std::exit(2);
      }, med_ms, min_ms, max_ms);
      const double us = (med_ms * 1000.0) / static_cast<double>(n_pts);
      std::printf("arm=2ring n_pts=%d blk=%d smem=%d ctas_sm=%d med_ms=%.4f us_per_pt=%.6f\n",
                  n_pts, lcfg.block_threads, lcfg.smem_bytes, lcfg.active_ctas_per_sm, med_ms, us);
      cudaFree(d_ac2); cudaFree(d_mem); cudaFree(d_dep); cudaFree(d_pt); cudaFree(d_cs); cudaFree(d_tb);
      return 0;
    }
    if (single_arm == "legacy") {
      XnlDatabase db51;
      db51.init<false>(cfg51, sig.data(), kMsc, kMdc, h_dep51.data(), 1);
      XnlDeviceTable dtab51;
      dtab51.upload(db51.grid_specs[0], db51.tables[0], db51.schedules[0]);
      const int32_t tile = 256;
      XnlDeviceWorkspace ws51;
      ws51.allocate(tile, kMsc, kMdc, db51.schedules[0].n_pairs, false);
      real *d_sig = nullptr, *d_ang = nullptr, *d_xnl_tmp = nullptr, *d_mem_leg = nullptr;
      uint32_t* d_ev_leg = nullptr;
      CUDA_OK(cudaMalloc(&d_sig, sig.size() * sizeof(real)));
      CUDA_OK(cudaMalloc(&d_ang, dir.size() * sizeof(real)));
      CUDA_OK(cudaMalloc(&d_xnl_tmp, static_cast<size_t>(tile) * kNb * sizeof(real)));
      CUDA_OK(cudaMalloc(&d_mem_leg, static_cast<size_t>(tile) * kNb * sizeof(real)));
      CUDA_OK(cudaMalloc(&d_ev_leg, static_cast<size_t>(tile) * sizeof(uint32_t)));
      CUDA_OK(cudaMemcpy(d_sig, sig.data(), sig.size() * sizeof(real), cudaMemcpyHostToDevice));
      CUDA_OK(cudaMemcpy(d_ang, dir.data(), dir.size() * sizeof(real), cudaMemcpyHostToDevice));
      double med_ms = 0, min_ms = 0, max_ms = 0;
      time_cuda_fn(0, std::max(1, repeats), [&]() {
        for (int32_t off = 0; off < n_pts; off += tile) {
          const int32_t cnt = (off + tile <= n_pts) ? tile : (n_pts - off);
          CUDA_OK(xnl_launch_gpu<false>(cfg51, dtab51, ws51, cnt, d_sig, d_ang,
                                        d_ac2 + static_cast<size_t>(off) * kNb, true,
                                        d_dep + off, nullptr, false, d_xnl_tmp, nullptr, d_mem_leg, d_ev_leg, 0));
        }
      }, med_ms, min_ms, max_ms);
      const double us = (med_ms * 1000.0) / static_cast<double>(n_pts);
      std::printf("arm=legacy n_pts=%d med_ms=%.4f us_per_pt=%.6f\n", n_pts, med_ms, us);
      cudaFree(d_sig); cudaFree(d_ang); cudaFree(d_xnl_tmp); cudaFree(d_mem_leg); cudaFree(d_ev_leg);
      cudaFree(d_ac2); cudaFree(d_mem); cudaFree(d_dep); cudaFree(d_pt); cudaFree(d_cs); cudaFree(d_tb);
      return 0;
    }
    std::fprintf(stderr, "unknown --single-arm: %s\n", single_arm.c_str());
    return 2;
  }

  std::printf("=== E2 Roofline Microbenchmark: %s (SMs=%d, MSC=%d, MDC=%d, N_pts=%d, repeats=%d) ===\n",
              caps.description().c_str(), caps.sm_count, kMsc, kMdc, n_pts, repeats);
  std::printf("Plan51: build+upload=%.2f ms, records=%zu, slab=%.2f MiB, global_pair_scratch=0 B/pt\n",
              plan51_build_ms, plan51.host.records.size(),
              static_cast<double>(plan51.device_allocated_bytes()) / (1024.0 * 1024.0));

  // Legacy xnl_cuda.cuh baseline on 256-pt tiles (running 10,000 pts total) + exact 0-bit-diff cross-check on first 16 pts!
  double legacy_us_per_pt = 0.0;
  size_t legacy_pair_scratch_bytes_per_pt = 0;
  std::vector<real> legacy_first16(16u * kNb, real(0.0f));
  {
    XnlDatabase db51;
    db51.init<false>(cfg51, sig.data(), kMsc, kMdc, h_dep51.data(), 1);
    XnlDeviceTable dtab51;
    dtab51.upload(db51.grid_specs[0], db51.tables[0], db51.schedules[0]);
    const int32_t tile = 256;
    XnlDeviceWorkspace ws51;
    ws51.allocate(tile, kMsc, kMdc, db51.schedules[0].n_pairs, false);
    legacy_pair_scratch_bytes_per_pt = static_cast<size_t>(db51.schedules[0].n_pairs) * (3u * sizeof(real) + 1u);

    real *d_sig = nullptr, *d_ang = nullptr, *d_xnl_tmp = nullptr, *d_mem_leg = nullptr;
    uint32_t* d_ev_leg = nullptr;
    CUDA_OK(cudaMalloc(&d_sig, sig.size() * sizeof(real)));
    CUDA_OK(cudaMalloc(&d_ang, dir.size() * sizeof(real)));
    CUDA_OK(cudaMalloc(&d_xnl_tmp, static_cast<size_t>(tile) * kNb * sizeof(real)));
    CUDA_OK(cudaMalloc(&d_mem_leg, static_cast<size_t>(tile) * kNb * sizeof(real)));
    CUDA_OK(cudaMalloc(&d_ev_leg, static_cast<size_t>(tile) * sizeof(uint32_t)));
    CUDA_OK(cudaMemcpy(d_sig, sig.data(), sig.size() * sizeof(real), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_ang, dir.data(), dir.size() * sizeof(real), cudaMemcpyHostToDevice));

    // Measure legacy across full n_pts in 256-pt tiles (2 repeats for quick exact measurement)
    double med_ms = 0, min_ms = 0, max_ms = 0;
    time_cuda_fn(1, 3, [&]() {
      for (int32_t off = 0; off < n_pts; off += tile) {
        const int32_t cnt = (off + tile <= n_pts) ? tile : (n_pts - off);
        CUDA_OK(xnl_launch_gpu<false>(cfg51, dtab51, ws51, cnt, d_sig, d_ang,
                                      d_ac2 + static_cast<size_t>(off) * kNb, true,
                                      d_dep + off, nullptr, false, d_xnl_tmp, nullptr, d_mem_leg, d_ev_leg, 0));
      }
    }, med_ms, min_ms, max_ms);
    legacy_us_per_pt = (med_ms * 1000.0) / static_cast<double>(n_pts);

    // Grab first 16 points from legacy for 0-bit-diff cross-check
    CUDA_OK(xnl_launch_gpu<false>(cfg51, dtab51, ws51, 16, d_sig, d_ang, d_ac2, true,
                                  d_dep, nullptr, false, d_xnl_tmp, nullptr, d_mem_leg, d_ev_leg, 0));
    CUDA_OK(cudaDeviceSynchronize());
    CUDA_OK(cudaMemcpy(legacy_first16.data(), d_mem_leg, 16u * kNb * sizeof(real), cudaMemcpyDeviceToHost));

    std::printf("[LEGACY xnl_cuda.cuh] IQUAD=51 deep: med=%.2f ms (%.1f us/pt, %.0f pts/s), pair_scratch=%zu B/pt (%.2f MB/pt)\n",
                med_ms, legacy_us_per_pt, 1.0e6 / legacy_us_per_pt,
                legacy_pair_scratch_bytes_per_pt,
                static_cast<double>(legacy_pair_scratch_bytes_per_pt) / (1024.0 * 1024.0));

    cudaFree(d_sig); cudaFree(d_ang); cudaFree(d_xnl_tmp); cudaFree(d_mem_leg); cudaFree(d_ev_leg);
  }

  std::vector<ArmResult> results;
  auto run_arm = [&](const std::string& name, bool stage_recs, int32_t blk_override) {
    XnlLaunchConfig lcfg{};
    double med_ms = 0, min_ms = 0, max_ms = 0;
    auto launch = [&]() {
      const XnlPlanStatus st = stage_recs
          ? xnl_hoist_launch_2ring_tuned<false, true>(plan51.device_view(), args, 0, blk_override, false, &lcfg)
          : xnl_hoist_launch_2ring_tuned<false, false>(plan51.device_view(), args, 0, blk_override, false, &lcfg);
      if (st != XnlPlanStatus::kOk) {
        std::fprintf(stderr, "FATAL: arm %s launch failed (%d)\n", name.c_str(), static_cast<int>(st));
        std::exit(2);
      }
    };
    time_cuda_fn(1, repeats, launch, med_ms, min_ms, max_ms);

    std::vector<real> got16(16u * kNb);
    CUDA_OK(cudaMemcpy(got16.data(), d_mem, 16u * kNb * sizeof(real), cudaMemcpyDeviceToHost));
    int64_t diffs = 0;
    for (size_t i = 0; i < got16.size(); ++i) {
      if (math::detail::f32_to_u32(got16[i]) != math::detail::f32_to_u32(legacy_first16[i])) ++diffs;
    }

    ArmResult ar{};
    ar.name = name;
    ar.n_pts = n_pts;
    ar.block_threads = lcfg.block_threads;
    ar.smem_bytes = lcfg.smem_bytes;
    ar.active_ctas_per_sm = lcfg.active_ctas_per_sm;
    ar.med_ms = med_ms;
    ar.min_ms = min_ms;
    ar.max_ms = max_ms;
    ar.us_per_pt = (med_ms * 1000.0) / static_cast<double>(n_pts);
    ar.pts_per_sec = 1.0e6 / ar.us_per_pt;
    ar.bit_diffs_vs_legacy = diffs;
    results.push_back(ar);

    std::printf("[%-24s] blk=%3d smem=%5d B ctas/SM=%d | med=%7.2f ms (%.2f..%.2f) | %6.2f us/pt | %7.0f pts/s | vs_leg=%5.2fx | diffs=%lld\n",
                name.c_str(), ar.block_threads, ar.smem_bytes, ar.active_ctas_per_sm,
                ar.med_ms, ar.min_ms, ar.max_ms, ar.us_per_pt, ar.pts_per_sec,
                legacy_us_per_pt / ar.us_per_pt, static_cast<long long>(diffs));
  };

  // Sweep Arm A (L2/RO-cache rotation-uniform broadcast) across block sizes (<= 256 per __launch_bounds__)
  for (int32_t blk : {96, 128, 160, 192, 256}) {
    run_arm("ArmA_L2_blk" + std::to_string(blk), false, blk);
  }
  // Sweep Arm B (1-class SMEM staging <= 1,440 B) across block sizes
  for (int32_t blk : {64, 128, 256}) {
    run_arm("ArmB_SMEM_blk" + std::to_string(blk), true, blk);
  }
  // Auto occupancy-selected default API (xnl_hoist_launch_2ring)
  run_arm("Auto_2Ring_IQ51_deep", false, 0);

  // Also benchmark IQUAD=52 (WAM depth scaling @ 10 m) and IQUAD=53 (10 m finite depth)!
  double iq52_us = 0.0, iq53_10m_us = 0.0, plan53_build_ms = 0.0;
  {
    const XnlConfig cfg52 = xnl_make_config(2, 3, kGrav, -kPwTail1, kDepMin, real(0.0f), real(0.0f), kPiSwan);
    std::vector<real> h_dep10(static_cast<size_t>(n_pts), real(10.0f));
    CUDA_OK(cudaMemcpy(d_dep, h_dep10.data(), h_dep10.size() * sizeof(real), cudaMemcpyHostToDevice));
    XnlRingPlan plan52;
    plan52.build_and_upload<false>(cfg52, sig.data(), dir.data(), kMsc, kMdc, h_dep10.data(), 1);
    XnlLaunchConfig lc{};
    double med = 0, mn = 0, mx = 0;
    time_cuda_fn(1, repeats, [&]() {
      xnl_hoist_launch_2ring_tuned<false, false>(plan52.device_view(), args, 0, 0, false, &lc);
    }, med, mn, mx);
    iq52_us = (med * 1000.0) / static_cast<double>(n_pts);
    std::printf("[%-24s] blk=%3d smem=%5d B ctas/SM=%d | med=%7.2f ms (%.2f..%.2f) | %6.2f us/pt | %7.0f pts/s\n",
                "Auto_2Ring_IQ52_10m", lc.block_threads, lc.smem_bytes, lc.active_ctas_per_sm,
                med, mn, mx, iq52_us, 1.0e6 / iq52_us);

    const XnlConfig cfg53 = xnl_make_config(3, 3, kGrav, -kPwTail1, kDepMin, real(0.0f), real(0.0f), kPiSwan);
    XnlRingPlan plan53;
    const auto t3a = std::chrono::steady_clock::now();
    plan53.build_and_upload<false>(cfg53, sig.data(), dir.data(), kMsc, kMdc, h_dep10.data(), 1);
    const auto t3b = std::chrono::steady_clock::now();
    plan53_build_ms = std::chrono::duration<double, std::milli>(t3b - t3a).count();
    time_cuda_fn(1, repeats, [&]() {
      xnl_hoist_launch_2ring_tuned<false, false>(plan53.device_view(), args, 0, 0, false, &lc);
    }, med, mn, mx);
    iq53_10m_us = (med * 1000.0) / static_cast<double>(n_pts);
    std::printf("[%-24s] blk=%3d smem=%5d B ctas/SM=%d | med=%7.2f ms (%.2f..%.2f) | %6.2f us/pt | %7.0f pts/s | build=%.2f ms (slab=%.2f MiB)\n",
                "Auto_2Ring_IQ53_10m", lc.block_threads, lc.smem_bytes, lc.active_ctas_per_sm,
                med, mn, mx, iq53_10m_us, 1.0e6 / iq53_10m_us, plan53_build_ms,
                static_cast<double>(plan53.device_allocated_bytes()) / (1024.0 * 1024.0));
  }

  if (!json_path.empty()) {
    std::ofstream jf(json_path);
    if (jf) {
      jf << "{\n";
      jf << "  \"device\": \"" << caps.description() << "\",\n";
      jf << "  \"sm_count\": " << caps.sm_count << ",\n";
      jf << "  \"msc\": " << kMsc << ", \"mdc\": " << kMdc << ", \"n_pts\": " << n_pts << ",\n";
      jf << "  \"plan51_build_upload_ms\": " << plan51_build_ms << ",\n";
      jf << "  \"plan51_slab_bytes\": " << plan51.device_allocated_bytes() << ",\n";
      jf << "  \"plan53_10m_build_upload_ms\": " << plan53_build_ms << ",\n";
      jf << "  \"global_pair_scratch_bytes_per_pt\": 0,\n";
      jf << "  \"legacy_pair_scratch_bytes_per_pt\": " << legacy_pair_scratch_bytes_per_pt << ",\n";
      jf << "  \"legacy_iq51_us_per_pt\": " << legacy_us_per_pt << ",\n";
      jf << "  \"iq52_10m_us_per_pt\": " << iq52_us << ",\n";
      jf << "  \"iq53_10m_us_per_pt\": " << iq53_10m_us << ",\n";
      jf << "  \"arms\": [\n";
      for (size_t i = 0; i < results.size(); ++i) {
        const auto& r = results[i];
        jf << "    {\"name\": \"" << r.name << "\", \"blk\": " << r.block_threads
           << ", \"smem_bytes\": " << r.smem_bytes << ", \"active_ctas_per_sm\": " << r.active_ctas_per_sm
           << ", \"med_ms\": " << r.med_ms << ", \"min_ms\": " << r.min_ms << ", \"max_ms\": " << r.max_ms
           << ", \"us_per_pt\": " << r.us_per_pt << ", \"pts_per_sec\": " << r.pts_per_sec
           << ", \"speedup_vs_legacy\": " << (legacy_us_per_pt / r.us_per_pt)
           << ", \"bit_diffs_vs_legacy\": " << r.bit_diffs_vs_legacy << "}"
           << ((i + 1 < results.size()) ? "," : "") << "\n";
      }
      jf << "  ]\n}\n";
    }
  }

  cudaFree(d_ac2); cudaFree(d_mem); cudaFree(d_dep); cudaFree(d_pt); cudaFree(d_cs); cudaFree(d_tb);

  // Verify G3 committed gate & 0 bit diffs on Auto_2Ring_IQ51_deep
  const auto& auto_arm = results.back();
  const bool pass = (auto_arm.bit_diffs_vs_legacy == 0) &&
                    (auto_arm.us_per_pt <= 250.0) &&
                    ((legacy_us_per_pt / auto_arm.us_per_pt) >= 5.0) &&
                    (auto_arm.active_ctas_per_sm >= 3);
  std::printf("=== E2 BENCH SUMMARY: auto=%.2f us/pt (%.0f pts/s, %.2fx vs legacy, ctas/SM=%d, diffs=%lld) -> %s ===\n",
              auto_arm.us_per_pt, auto_arm.pts_per_sec, legacy_us_per_pt / auto_arm.us_per_pt,
              auto_arm.active_ctas_per_sm, static_cast<long long>(auto_arm.bit_diffs_vs_legacy),
              pass ? "PASS" : "FAIL");
  return pass ? 0 : 1;
}
