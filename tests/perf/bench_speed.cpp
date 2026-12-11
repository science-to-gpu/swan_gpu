// Performance benchmark & sub-phase profiler for lane m1a-speed (strict & prod).
// Measures:
//   - Matched EmptyPointFn executor overhead (--mode empty) on real sweep schedules
//   - Transport solve with exact per-phase breakdown: zero_cols, sweeps[0..3], conv_step, total
//   - Real capsules (Haringvliet SORDUP/BSBT) AND synthetic Cartesian Canairy-geometry (291x195, 36x31, BSBT)
// RTX 5090 Checkpoint 2 hooks (lane m2-cp2-hooks, scripts/cp2_sm120.sh stages P2 / P3):
//   --profile-iter <k>  1-indexed solver iteration k in [1, --iters] (iteration 1 is the predictor; k >= 2 is a steady
//                       iteration) bracketed by cudaDeviceSynchronize + cudaProfilerStart / cudaDeviceSynchronize +
//                       cudaProfilerStop, so `ncu --replay-mode app-range --profile-from-start off` captures exactly that
//                       iteration (P2 DRAM bytes).  Refused with rc 2 (before any device work) when not a decimal integer in
//                       [1, iters], outside --mode transport/canairy-geom, on --backend cpu or in a build without CUDA.
//                       Omitted: no profiler call at all (zero overhead, identical code path).
//   --smem-cap <bytes>  caps the dynamic shared-memory opt-in limit of the transport executor (P3 48 KiB control run);
//                       strict decimal integer > 0, echoed as "smem_cap" (0 = queried device opt-in limit).
// JSON (one line on stdout): ... "smem_bytes", "global_slots" (== "slots": global workspace slots, 0 when the point
// workspace is shared-memory resident), "split_a_sweeps", "crc0", "all_slots_crc", "profile_iter" (0 = no range),
// "smem_cap", "device".
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#if defined(SWG_HAVE_CUDA)
#include <cuda_runtime_api.h>
#if __has_include(<cuda_profiler_api.h>)
#include <cuda_profiler_api.h>
#else
// The conda CUDA 12.9 toolkit of dev-host ships libcudart (which exports cudaProfilerStart / cudaProfilerStop,
// libcudart.so.12) but not the cuda-profiler-api header package: same declarations as that header (CUDARTAPI is empty on Linux).
extern "C" cudaError_t cudaProfilerStart(void);
extern "C" cudaError_t cudaProfilerStop(void);
#endif
#endif

#include "capsule/capsule.h"
#include "capsule/crc32.h"
#include "core/policy.h"
#include "point/tcase.h"
#include "point/texec.h"
#include "point/tsolve.h"

namespace swg {
#if defined(SWG_HAVE_CUDA)
bool speed_cuda_sync(std::string* err);
struct EmptyBenchOut {
  double median_ms = 0.0;
  double min_ms = 0.0;
  int32_t slots = 0;
  int32_t blocks = 0;
  int32_t workers = 0;
  int32_t tpb = 0;
  uint64_t touched = 0;
  std::vector<double> iter_ms;
};
bool run_empty_pointfn_bench(const TTables& tab, int32_t batch, const std::string& executor, const std::string& mapping, int32_t device_ordinal,
                             int32_t iters, EmptyBenchOut* out, std::string* err);
#endif
}  // namespace swg

namespace {

double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

// Strict decimal parse of a CLI integer: digits only (no sign, blanks, exponent or trailing text), no overflow.
bool parse_u64(const std::string& s, unsigned long long* out) {
  if (s.empty() || s.size() > 19) return false;
  unsigned long long v = 0;
  for (const char c : s) {
    if (c < '0' || c > '9') return false;
    v = v * 10ull + static_cast<unsigned long long>(c - '0');
  }
  *out = v;
  return true;
}

// JSON string body: escapes quote / backslash, drops control bytes (device names are free text).
std::string json_str(const std::string& s) {
  std::string o;
  for (const char c : s) {
    if (c == '"' || c == '\\') {
      o += '\\';
      o += c;
    } else if (static_cast<unsigned char>(c) >= 0x20u) {
      o += c;
    }
  }
  return o;
}

double median_of(std::vector<double> v) {
  if (v.empty()) return 0.0;
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

// Synthetic Cartesian Canairy-geometry deck (291x195, ~47,981 wet ocean points matching Canairy's
// MCGRD, 36x31 spectral grid, BSBT) so Canairy geometry is benchmarked cleanly in transport-only mode.
struct CanairySynth {
  std::vector<int32_t> kgrpnt;
  std::vector<float> xc, yc, spcsig, spcdir, compda, ac2;
  swg::TInput in;

  void build(int32_t propsc) {
    const int32_t mxc = 291, myc = 195, mdc = 36, msc = 31;
    // Create an island mask so active points match Canairy MCGRD = 47,981 (including slot 1)
    const int32_t total_cells = mxc * myc;  // 56,745
    kgrpnt.assign(static_cast<size_t>(total_cells), 1);
    xc.resize(static_cast<size_t>(total_cells));
    yc.resize(static_cast<size_t>(total_cells));
    int32_t next_k = 2;
    const int32_t target_mcgrd = 47981;
    for (int32_t iy = 1; iy <= myc; ++iy) {
      for (int32_t ix = 1; ix <= mxc; ++ix) {
        const size_t idx = static_cast<size_t>(iy - 1) * static_cast<size_t>(mxc) + static_cast<size_t>(ix - 1);
        xc[idx] = static_cast<float>(ix - 1) * 500.0f;
        yc[idx] = static_cast<float>(iy - 1) * 500.0f;
        // Elliptical island centered in the grid carving ~8,765 land cells
        const float dx = (static_cast<float>(ix) - 145.0f) / 68.0f;
        const float dy = (static_cast<float>(iy) - 97.0f) / 41.0f;
        if (dx * dx + dy * dy > 1.0f && next_k <= target_mcgrd) {
          kgrpnt[idx] = next_k++;
        }
      }
    }
    const int32_t mcgrd = next_k - 1;
    const float pi = 3.14159265358979323846f;
    const float ddir = 2.0f * pi / static_cast<float>(mdc);
    const float f_lo = 0.04f, f_hi = 1.0f;
    const float frintf = std::log(f_hi / f_lo) / static_cast<float>(msc - 1);
    spcsig.resize(static_cast<size_t>(msc));
    for (int32_t is = 0; is < msc; ++is) spcsig[static_cast<size_t>(is)] = 2.0f * pi * f_lo * std::exp(static_cast<float>(is) * frintf);
    spcdir.assign(static_cast<size_t>(6 * mdc), 0.0f);
    for (int32_t id = 0; id < mdc; ++id) {
      const float th = (static_cast<float>(id) + 0.5f) * ddir;
      spcdir[static_cast<size_t>(id)] = th;
      spcdir[static_cast<size_t>(mdc + id)] = std::cos(th);
      spcdir[static_cast<size_t>(2 * mdc + id)] = std::sin(th);
    }
    const int32_t mcmvar = 12;
    compda.assign(static_cast<size_t>(mcgrd) * static_cast<size_t>(mcmvar), 0.0f);
    // Depth column JDP1=1, JDP2=2: gently sloping bathymetry 5..80 m
    for (int32_t k = 1; k < mcgrd; ++k) {
      const float d = 8.0f + 72.0f * (static_cast<float>(k % 195) / 195.0f);
      compda[static_cast<size_t>(k)] = d;
      compda[static_cast<size_t>(mcgrd) + static_cast<size_t>(k)] = d;
    }
    const int32_t nb = mdc * msc;
    ac2.assign(static_cast<size_t>(mcgrd) * static_cast<size_t>(nb), 0.0f);
    // Boundary wave energy on west/south borders + gentle interior seed
    for (int32_t iy = 1; iy <= myc; ++iy) {
      for (int32_t ix = 1; ix <= mxc; ++ix) {
        const int32_t k = kgrpnt[static_cast<size_t>(iy - 1) * static_cast<size_t>(mxc) + static_cast<size_t>(ix - 1)];
        if (k <= 1) continue;
        const float amp = (ix <= 2 || iy <= 2) ? 0.05f : 0.002f;
        for (int32_t is = 0; is < msc; ++is) {
          const float sf = std::exp(-0.25f * static_cast<float>((is - 10) * (is - 10)));
          for (int32_t id = 0; id < mdc; ++id) {
            ac2[static_cast<size_t>(k - 1) * static_cast<size_t>(nb) + static_cast<size_t>(is * mdc + id)] = amp * sf;
          }
        }
      }
    }

    in = swg::TInput{};
    in.optg = 1;
    in.mxc = mxc;
    in.myc = myc;
    in.mcgrd = mcgrd;
    in.mdc = mdc;
    in.msc = msc;
    in.mcmvar = mcmvar;
    in.propsc = propsc;
    in.propfl = 0;
    in.nstatc = 0;
    in.itermx = 15;
    in.icond = 0;
    in.irefr = 1;
    in.brescl = 1;
    in.fulcir = 1;
    in.csetup = 1;
    in.depmin = 0.05f;
    in.ddir = ddir;
    in.frintf = frintf;
    in.grav = 9.81f;
    in.pi = pi;
    in.pnums.assign(40, 0.0f);
    in.pnums[0] = 0.02f;
    in.pnums[1] = 0.02f;
    in.pnums[2] = 0.02f;
    in.pnums[3] = 98.0f;
    in.pnums[5] = 0.5f;
    in.pnums[14] = 0.005f;
    in.pnums[15] = 0.005f;
    in.pnums[20] = 1.0f;
    in.pwtail.assign(8, 0.0f);
    in.pwtail[5] = 0.25f;
    in.jdp1 = 1;
    in.jdp2 = 2;
    in.jhs = 3;
    in.jubot = 4;
    in.jpbot = 5;
    in.jqb = 6;
    in.jursel = 7;
    in.jbiph = 8;
    in.jdhs = 9;
    in.jdtm = 10;
    in.zero_cols = {in.jqb};
    in.kgrpnt = kgrpnt.data();
    in.xcgrid = xc.data();
    in.ycgrid = yc.data();
    in.spcsig = spcsig.data();
    in.spcdir = spcdir.data();
    in.compda = compda.data();
    in.ac2 = ac2.data();
    in.grid.mxc = mxc;
    in.grid.myc = myc;
    in.grid.mcgrd = mcgrd;
    in.grid.kgrpnt = kgrpnt.data();
    in.grid.repeating_x = false;
    in.grid.oned = false;
    for (int s = 0; s < 4; ++s) in.sweep[s] = swg::sched::serial_sweep_bounds(mxc, myc, false, false, s + 1);
  }
};

}  // namespace

int main(int argc, char** argv) {
  std::string mode = "transport";
  std::string cap_path;
  std::string backend = "cuda";
  std::string executor = "queue";
  std::string mapping = "warp";
  std::string layout = "freq";
  int32_t batch = 1;
  int32_t iters = 6;
  int32_t device = 0;
  int32_t propsc = 1;  // for canairy-geom
  bool split_phase = false;
  bool force_fallback = false;
  bool enable_ab_split = false;
  size_t smem_cap = 0;
  int32_t profile_iter = 0;  // 0 = no cudaProfilerStart/Stop range (default, zero overhead)
  bool have_profile_iter = false, have_smem_cap = false;
  std::string profile_iter_arg, smem_cap_arg;

  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto next = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : ""; };
    if (a == "--mode") mode = next();
    else if (a == "--capsule") cap_path = next();
    else if (a == "--backend") backend = next();
    else if (a == "--executor") executor = next();
    else if (a == "--mapping") mapping = next();
    else if (a == "--layout") layout = next();
    else if (a == "--batch") batch = std::atoi(next().c_str());
    else if (a == "--iters") iters = std::atoi(next().c_str());
    else if (a == "--device") device = std::atoi(next().c_str());
    else if (a == "--propsc") propsc = std::atoi(next().c_str());
    else if (a == "--split-phase") split_phase = true;
    else if (a == "--force-fallback") force_fallback = true;
    else if (a == "--enable-ab-split") enable_ab_split = true;
    else if (a == "--smem-cap") {
      have_smem_cap = true;
      smem_cap_arg = next();
    } else if (a == "--profile-iter") {
      have_profile_iter = true;
      profile_iter_arg = next();
    }
    else {
      std::fprintf(stderr, "unknown arg: %s\n", a.c_str());
      return 2;
    }
  }

  // Fail-closed CLI checks of the CP2 hooks BEFORE any capsule load or device work (rc 2 = usage refusal).
  if (have_smem_cap) {
    unsigned long long v = 0;
    if (!parse_u64(smem_cap_arg, &v) || v == 0ull) {
      std::fprintf(stderr, "bench_speed: --smem-cap needs a decimal byte count > 0, got '%s'\n", smem_cap_arg.c_str());
      return 2;
    }
    smem_cap = static_cast<size_t>(v);
  }
  if (have_profile_iter) {
    const std::string& v_s = profile_iter_arg;
    unsigned long long v = 0;
    if (!parse_u64(v_s, &v) || v < 1ull || iters < 1 || v > static_cast<unsigned long long>(iters)) {
      std::fprintf(stderr, "bench_speed: --profile-iter needs an integer k with 1 <= k <= --iters (%d), got '%s'\n", iters, v_s.c_str());
      return 2;
    }
    if (mode != "transport" && mode != "canairy-geom") {
      std::fprintf(stderr, "bench_speed: --profile-iter is defined for --mode transport / canairy-geom only (got %s)\n", mode.c_str());
      return 2;
    }
    if (backend != "cuda") {
      std::fprintf(stderr, "bench_speed: --profile-iter brackets a CUDA iteration: refused on --backend %s\n", backend.c_str());
      return 2;
    }
#if !defined(SWG_HAVE_CUDA)
    std::fprintf(stderr, "bench_speed: --profile-iter refused: this build has no CUDA (cudaProfilerStart/Stop unavailable)\n");
    return 2;
#endif
    profile_iter = static_cast<int32_t>(v);
  }

  swg::Capsule cap;
  std::unique_ptr<CanairySynth> synth;
  swg::TInput in;
  std::string err;
  if (mode == "canairy-geom" || mode == "canairy-empty") {
    synth.reset(new CanairySynth());
    synth->build(propsc);
    in = synth->in;
  } else {
    if (cap_path.empty()) {
      std::fprintf(stderr, "bench_speed: --capsule required for mode %s\n", mode.c_str());
      return 2;
    }
    if (!cap.load(cap_path, &err)) {
      std::fprintf(stderr, "bench_speed: %s\n", err.c_str());
      return 1;
    }
    swg::CapsuleSource src(cap);
    if (!swg::load_tinput(src, &in, &err)) {
      std::fprintf(stderr, "bench_speed: %s\n", err.c_str());
      return 1;
    }
  }

  const double t_tb0 = now_s();
  swg::TTables tab;
  if (!swg::build_tables(in, swg::TBuildOptions{}, &tab, &err)) {
    std::fprintf(stderr, "bench_speed: build_tables: %s\n", err.c_str());
    return 1;
  }
  const double build_tables_ms = (now_s() - t_tb0) * 1e3;

  if (mode == "empty" || mode == "canairy-empty") {
#if defined(SWG_HAVE_CUDA)
    swg::EmptyBenchOut eo;
    if (!swg::run_empty_pointfn_bench(tab, batch, executor, mapping, device, iters, &eo, &err)) {
      std::fprintf(stderr, "bench_speed empty: %s\n", err.c_str());
      return 1;
    }
    std::printf("{\"binary_kind\":\"static_core\",\"mode\":\"%s\",\"profile\":\"%s\",\"executor\":\"%s\",\"mapping\":\"%s\",\"batch\":%d,\"mcgrd\":%d,\"max_sector_dirs\":%d,"
                "\"build_tables_ms\":%.3f,\"median_ms\":%.4f,\"min_ms\":%.4f,\"slots\":%d,\"blocks\":%d,\"workers\":%d,\"tpb\":%d,\"touched\":%llu}\n",
                mode.c_str(), swg::ActiveFpProfile::name(), executor.c_str(), mapping.c_str(), batch, in.mcgrd, tab.max_sector_dirs,
                build_tables_ms, eo.median_ms, eo.min_ms, eo.slots, eo.blocks, eo.workers, eo.tpb,
                static_cast<unsigned long long>(eo.touched));
    return 0;
#else
    std::fprintf(stderr, "bench_speed: empty mode requires CUDA\n");
    return 2;
#endif
  }

  const double t_full0 = now_s();
  std::unique_ptr<swg::TExec> ex = (backend == "cuda") ? swg::make_texec_cuda() : swg::make_texec_cpu();
  if (!ex) {
    std::fprintf(stderr, "bench_speed: backend %s unavailable\n", backend.c_str());
    return 2;
  }
  swg::TExecSpec sp;
  sp.ncase = batch;
  sp.tab = &tab;
  sp.spcsig = in.spcsig;
  sp.ac1 = (in.nstatc == 1);
  sp.budget_bytes = swg::transport_budget_bytes(batch, in.mcgrd, in.nbins(), sp.ac1);
  sp.executor = executor;
  sp.mapping = mapping;
  sp.layout = layout;
  sp.device_ordinal = device;
  sp.force_global_fallback = force_fallback;
  sp.smem_cap_override = smem_cap;
  sp.enable_ab_split = enable_ab_split;
  if (!ex->create(sp, &err)) {
    std::fprintf(stderr, "bench_speed: create: %s\n", err.c_str());
    return 1;
  }

  const size_t nspec = static_cast<size_t>(in.mcgrd) * static_cast<size_t>(in.nbins());
  std::vector<swg::real> a2(nspec), cols(static_cast<size_t>(swg::kNumCols) * static_cast<size_t>(in.mcgrd));
  const int32_t jcol[swg::kNumCols] = {in.jhs, in.jubot, in.jpbot, in.jqb, in.jursel, in.jbiph};
  for (int32_t j = 0; j < swg::kNumCols; ++j)
    std::memcpy(&cols[static_cast<size_t>(j) * static_cast<size_t>(in.mcgrd)], in.col(jcol[j]),
                static_cast<size_t>(in.mcgrd) * sizeof(swg::real));
  static constexpr float kF[8] = {1.0f, 0.9f, 0.8f, 0.7f, 0.6f, 0.5f, 0.4f, 0.3f};
  for (int32_t c = 0; c < batch; ++c) {
    const float f = kF[c % 8];
    for (size_t i = 0; i < nspec; ++i) a2[i] = in.ac2[i] * f;
    if (!ex->upload_state(c, a2.data(), sp.ac1 ? in.ac1 : nullptr, &err) || !ex->upload_cols(c, cols.data(), &err)) {
      std::fprintf(stderr, "bench_speed: upload: %s\n", err.c_str());
      return 1;
    }
  }

  swg::TSolveConfig cfg;
  cfg.force_iterations = iters;
  swg::TSolver solver(in, tab, ex.get(), cfg, batch);
  if (!solver.begin(&err)) {
    std::fprintf(stderr, "bench_speed: begin: %s\n", err.c_str());
    return 1;
  }

  std::vector<double> iter_ms, zero_ms, sweeps_ms, conv_ms;
  auto dev_sync = [&]() -> bool {
#if defined(SWG_HAVE_CUDA)
    if (backend == "cuda") return swg::speed_cuda_sync(&err);
#endif
    return true;
  };
  if (!dev_sync()) return 1;
  // Profiler range around exactly one solver iteration (P2): only reached with --profile-iter on a CUDA build + backend.
  auto profiler = [&](bool start) -> bool {
#if defined(SWG_HAVE_CUDA)
    if (!dev_sync()) return false;
    const cudaError_t e = start ? cudaProfilerStart() : cudaProfilerStop();
    if (e != cudaSuccess) {
      err = std::string(start ? "cudaProfilerStart: " : "cudaProfilerStop: ") + cudaGetErrorString(e);
      return false;
    }
    return true;
#else
    (void)start;
    err = "no CUDA profiler in this build";
    return false;
#endif
  };

  for (int it = 0; it < iters; ++it) {
    if (profile_iter > 0 && it + 1 == profile_iter && !profiler(true)) {
      std::fprintf(stderr, "bench_speed: %s\n", err.c_str());
      return 1;
    }
    const double t0 = now_s();
    if (!solver.begin_iteration(&err)) {
      std::fprintf(stderr, "bench_speed: begin_iteration: %s\n", err.c_str());
      return 1;
    }
    double t1 = t0;
    if (split_phase) {
      if (!dev_sync()) return 1;
      t1 = now_s();
    }
    for (int s = 0; s < 4; ++s) {
      if (!solver.sweep(s, &err)) {
        std::fprintf(stderr, "bench_speed: sweep: %s\n", err.c_str());
        return 1;
      }
    }
    double t2 = t1;
    if (split_phase) {
      if (!dev_sync()) return 1;
      t2 = now_s();
    }
    if (!solver.end_iteration(&err)) {
      std::fprintf(stderr, "bench_speed: end_iteration: %s\n", err.c_str());
      return 1;
    }
    if (!dev_sync()) return 1;
    const double t3 = now_s();
    if (profile_iter > 0 && it + 1 == profile_iter && !profiler(false)) {
      std::fprintf(stderr, "bench_speed: %s\n", err.c_str());
      return 1;
    }
    if (it > 0) {  // skip iter 1 (predictor + warmup) for steady-state medians
      iter_ms.push_back((t3 - t0) * 1e3);
      if (split_phase) {
        zero_ms.push_back((t1 - t0) * 1e3);
        sweeps_ms.push_back((t2 - t1) * 1e3);
        conv_ms.push_back((t3 - t2) * 1e3);
      }
    }
  }
  if (!solver.finish(&err)) {
    std::fprintf(stderr, "bench_speed: finish: %s\n", err.c_str());
    return 1;
  }
  // Download and hash ALL slots (AC2 + 6 COMPDA columns + DELHS + DELTM) so multi-case ablations
  // verify bitwise parity across every case slot and convergence array, not just slot 0 AC2!
  uint32_t crc0 = 0u;
  uint32_t all_slots_crc = 0u;
  std::vector<swg::real> delhs(static_cast<size_t>(in.mcgrd)), deltm(static_cast<size_t>(in.mcgrd));
  for (int32_t c = 0; c < batch; ++c) {
    if (!ex->download_state(c, a2.data(), nullptr, cols.data(), &err) ||
        !ex->download_conv_del(c, delhs.data(), deltm.data(), &err)) {
      std::fprintf(stderr, "bench_speed: download slot %d: %s\n", c, err.c_str());
      return 1;
    }
    if (c == 0) crc0 = swg::crc32_update(0u, a2.data(), a2.size() * sizeof(swg::real));
    all_slots_crc = swg::crc32_update(all_slots_crc, a2.data(), a2.size() * sizeof(swg::real));
    all_slots_crc = swg::crc32_update(all_slots_crc, cols.data(), cols.size() * sizeof(swg::real));
    all_slots_crc = swg::crc32_update(all_slots_crc, delhs.data(), delhs.size() * sizeof(swg::real));
    all_slots_crc = swg::crc32_update(all_slots_crc, deltm.data(), deltm.size() * sizeof(swg::real));
  }
  const double full_run_ms = (now_s() - t_full0) * 1e3;
  const swg::TExecReport rep = ex->report();

  std::printf("{\"binary_kind\":\"static_core\",\"mode\":\"%s\",\"profile\":\"%s\",\"backend\":\"%s\",\"executor\":\"%s\",\"mapping\":\"%s\",\"layout\":\"%s\","
              "\"split_enabled\":%s,\"batch\":%d,\"iters\":%d,\"mcgrd\":%d,\"mdc\":%d,\"msc\":%d,\"max_sector_dirs\":%d,"
              "\"build_tables_ms\":%.3f,\"median_ms\":%.4f,\"min_ms\":%.4f,\"full_run_ms\":%.4f,\"zero_ms\":%.4f,\"sweeps_ms\":%.4f,\"conv_ms\":%.4f,"
              "\"slots\":%d,\"smem_bytes\":%d,\"blocks\":%d,\"workers\":%d,\"tpb\":%d,\"arena_bytes\":%llu,"
              "\"conv_d2h_bytes\":%llu,\"split_a_sweeps\":%llu,\"transpose_ms\":%.3f,\"crc0\":%u,\"all_slots_crc\":%u,"
              "\"global_slots\":%d,\"profile_iter\":%d,\"smem_cap\":%llu,\"device\":\"%s\"}\n",
              mode.c_str(), swg::ActiveFpProfile::name(), backend.c_str(), rep.executor.c_str(), rep.mapping.c_str(), rep.layout.c_str(),
              enable_ab_split ? "true" : "false", batch, iters, in.mcgrd, in.mdc, in.msc, tab.max_sector_dirs, build_tables_ms, median_of(iter_ms),
              iter_ms.empty() ? 0.0 : *std::min_element(iter_ms.begin(), iter_ms.end()), full_run_ms,
              median_of(zero_ms), median_of(sweeps_ms), median_of(conv_ms), rep.slots, rep.smem_bytes, rep.blocks, rep.workers,
              rep.threads_per_block, static_cast<unsigned long long>(rep.arena_bytes),
              static_cast<unsigned long long>(rep.conv_d2h_bytes), static_cast<unsigned long long>(rep.split_a_sweeps),
              rep.seconds_transpose * 1e3, crc0, all_slots_crc, rep.slots, profile_iter,
              static_cast<unsigned long long>(smem_cap), json_str(rep.device).c_str());
  return 0;
}
