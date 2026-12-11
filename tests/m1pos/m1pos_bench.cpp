// Locked paired timing harness for P1 (B=1) and P2 (B=8 with 8 DISTINCT wind forcings!)
// (lane m1b-m1pos-integrate, ADR-0006 §3).
#include <algorithm>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#if defined(SWG_HAVE_CUDA)
#include <cuda_runtime_api.h>
#if defined(__has_include) && __has_include(<cuda_profiler_api.h>)
#include <cuda_profiler_api.h>
#else
extern "C" cudaError_t cudaProfilerStart(void);
extern "C" cudaError_t cudaProfilerStop(void);
#endif
#endif

#include "capsule/capsule.h"
#include "capsule/crc32.h"
#include "core/policy.h"
#include "point/m1pos_case.h"
#include "point/m1pos_exec.h"
#include "point/m1pos_solve.h"

namespace {
double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

bool parse_strict_i32(const char* s, int32_t min_val, int32_t* out) {
  if (!s || *s < '0' || *s > '9') return false;
  errno = 0;
  char* end = nullptr;
  const long v = std::strtol(s, &end, 10);
  if (errno != 0 || end == s || *end != '\0' || v < static_cast<long>(min_val) || v > static_cast<long>(INT32_MAX)) return false;
  *out = static_cast<int32_t>(v);
  return true;
}
}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr,
                 "usage: m1pos_bench <capsule.swgc> [--backend cuda|cpu] [--executor levels|graph|coop|queue] "
                 "[--mapping cta|warp|hybrid] [--qtl2 auto|stored|otf] [--profile-iter K] [--batch 1|8] "
                 "[--distinct-forcing] [--warmup 1] [--runs 5] [--json out.json]\n");
    return 2;
  }
  const std::string cap_path = argv[1];
  std::string backend = "cuda", executor = "levels", mapping = "cta", qtl2_str = "auto", json_path;
  int32_t batch = 1, warmup = 1, runs = 5, profile_iter = 0;
  bool distinct_forcing = false;
  for (int i = 2; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--backend" && i + 1 < argc) backend = argv[++i];
    else if (a == "--executor" && i + 1 < argc) executor = argv[++i];
    else if (a == "--mapping" && i + 1 < argc) mapping = argv[++i];
    else if (a == "--qtl2" && i + 1 < argc) qtl2_str = argv[++i];
    else if (a == "--json" && i + 1 < argc) json_path = argv[++i];
    else if (a == "--batch" && i + 1 < argc) {
      if (!parse_strict_i32(argv[++i], 1, &batch)) {
        std::fprintf(stderr, "invalid --batch value: %s\n", argv[i]);
        return 2;
      }
    } else if (a == "--warmup" && i + 1 < argc) {
      if (!parse_strict_i32(argv[++i], 0, &warmup)) {
        std::fprintf(stderr, "invalid --warmup value: %s\n", argv[i]);
        return 2;
      }
    } else if (a == "--runs" && i + 1 < argc) {
      if (!parse_strict_i32(argv[++i], 1, &runs)) {
        std::fprintf(stderr, "invalid --runs value: %s\n", argv[i]);
        return 2;
      }
    } else if (a == "--profile-iter") {
      if (i + 1 >= argc || !parse_strict_i32(argv[++i], 1, &profile_iter)) {
        std::fprintf(stderr, "invalid --profile-iter value (must be integer >= 1)\n");
        return 2;
      }
    } else if (a == "--distinct-forcing") distinct_forcing = true;
  }
  swg::M1Qtl2Mode qtl2_mode = swg::M1Qtl2Mode::Auto;
  if (qtl2_str == "stored") qtl2_mode = swg::M1Qtl2Mode::ForceStored;
  else if (qtl2_str == "otf") qtl2_mode = swg::M1Qtl2Mode::ForceOtf;
  else if (qtl2_str != "auto") {
    std::fprintf(stderr, "unknown --qtl2 mode: %s\n", qtl2_str.c_str());
    return 2;
  }

  swg::Capsule cap;
  std::string err;
  if (!cap.load(cap_path, &err)) {
    std::fprintf(stderr, "capsule load failed: %s\n", err.c_str());
    return 2;
  }
  swg::M1PosInput in;
  if (!swg::load_m1pos_input(swg::CapsuleSource(cap), &in, &err) || !swg::m1pos_admissible(in, &err)) {
    std::fprintf(stderr, "input error: %s\n", err.c_str());
    return 2;
  }
  swg::M1PosTables tab;
  swg::M1PosBuildOptions bopt;
  if (!swg::build_m1pos_tables(in, bopt, &tab, &err)) {
    std::fprintf(stderr, "table build failed: %s\n", err.c_str());
    return 2;
  }
  auto ex = swg::make_m1pos_exec(backend, tab.mode, false, &err);
  if (!ex) {
    std::fprintf(stderr, "exec create failed: %s\n", err.c_str());
    return 2;
  }

  const int32_t nforcing = (distinct_forcing && batch > 1) ? batch : 1;
  swg::TExecSpec spec;
  spec.ncase = batch;
  spec.tab = &tab.t;
  spec.spcsig = in.t.spcsig;
  spec.executor = executor;
  spec.mapping = mapping;
  spec.budget_bytes = swg::m1pos_budget_bytes(
      batch, nforcing, in.t.mcgrd, in.t.mdc, in.t.msc, tab.base.ncols_dev, tab.ws_reals, tab.t.max_width, !tab.sbot.empty(),
      !tab.coslat.empty(), tab.base.iwind != 0, tab.forcing.frozen_p_ok, tab.base.itriad, tab.base.triad.msc4d,
      static_cast<int32_t>(tab.af11.size()), /*has_ac1=*/false, tab.has_dyndep_itfre, tab.has_sl);
  // S7 / E51(d) (Review #5): m1pos_budget_bytes sizes the worker scratch slots for the RESIDENT executors (queue / coop:
  // <= 2048 workers). levels / graph instead reserve one exclusive fallback slot per task instance of the widest level
  // (plan_levels, backend/exec_limits.h: ceil(max_width * B / wpb) * wpb slots of ws_reals + 2 * kTSlotGuard reals), which
  // under-predicted the arena by 2.2-3.8 % at B >= 256 on haringvliet01 (graph refused at admission). Add the difference
  // (wpb <= 32 workers per block bounds the rounding), so the bench budget is never below the arena the executor reserves.
  if (executor == "levels" || executor == "graph") {
    const uint64_t wi = static_cast<uint64_t>(tab.t.max_width > 0 ? tab.t.max_width : 1) * static_cast<uint64_t>(batch);
    const uint64_t lv = (wi + 31ull) / 32ull * 32ull;
    const uint64_t resident = std::min<uint64_t>(wi, 2048ull);
    const uint64_t stride_b = static_cast<uint64_t>(tab.ws_reals + 2 * swg::kTSlotGuard) * sizeof(swg::real);
    if (lv > resident) spec.budget_bytes += ((lv - resident) * stride_b + 255ull) & ~255ull;
  }
  if (tab.base.itriad == 5 && tab.base.triad.msc4d > 0 && qtl2_mode != swg::M1Qtl2Mode::ForceOtf) {
    const uint64_t q2_b = static_cast<uint64_t>(in.t.mcgrd) * static_cast<uint64_t>(2 * tab.base.triad.msc4d) * sizeof(swg::real);
    constexpr uint64_t kStoredSoftCap = 256ull * 1024ull * 1024ull;
    if (qtl2_mode == swg::M1Qtl2Mode::ForceStored || q2_b <= kStoredSoftCap) {
      spec.budget_bytes += (q2_b + 255ull) & ~255ull;
    }
  }
  swg::M1PosExecOptions eopt;
  eopt.nforcing = nforcing;
  eopt.qtl2_mode = qtl2_mode;
  if (!ex->create_m1pos(spec, tab, eopt, &err)) {
    std::fprintf(stderr, "create_m1pos failed: %s\n", err.c_str());
    return 2;
  }

  // Upload B distinct wind forcings (scaled speed + rotated direction) when --distinct-forcing is active!
  if (nforcing > 1 && in.t.iwind != 0) {
    const size_t np = static_cast<size_t>(in.t.mcgrd);
    std::vector<float> wx(np), wy(np);
    for (int32_t c = 0; c < batch; ++c) {
      const float scale = 0.85f + 0.05f * static_cast<float>(c);  // 0.85 .. 1.20
      const float dth = (static_cast<float>(c) - 3.5f) * 0.08f;   // -0.28 .. +0.28 rad
      const float cs = std::cos(dth), sn = std::sin(dth);
      swg::M1PosForcing f;
      if (in.varwi != 0) {
        const float* bwx = in.t.col(in.jwx2);
        const float* bwy = in.t.col(in.jwy2);
        for (size_t k = 0; k < np; ++k) {
          wx[k] = scale * (bwx[k] * cs - bwy[k] * sn);
          wy[k] = scale * (bwx[k] * sn + bwy[k] * cs);
        }
        if (!swg::build_m1pos_forcing(in, tab.t, wx.data(), wy.data(), in.u10, in.wdic, true, &f, &err)) {
          std::fprintf(stderr, "forcing build failed: %s\n", err.c_str());
          return 2;
        }
      } else {
        if (!swg::build_m1pos_forcing(in, tab.t, nullptr, nullptr, in.u10 * scale, in.wdic + dth, false, &f, &err)) {
          std::fprintf(stderr, "forcing build failed: %s\n", err.c_str());
          return 2;
        }
      }
      if (!ex->upload_forcing(c, f, &err)) {
        std::fprintf(stderr, "upload_forcing failed: %s\n", err.c_str());
        return 2;
      }
    }
  }

  swg::M1PosSolveConfig cfg;
  const size_t np = static_cast<size_t>(in.t.mcgrd);
  const size_t n_ac2 = np * static_cast<size_t>(in.t.nbins());
  std::vector<swg::real> init_cols(static_cast<size_t>(tab.base.ncols_dev) * np);
  {
    swg::M1PosSolver tmp(in, tab, ex.get(), cfg, batch);
    tmp.pack_m1cols(in.t.compda, init_cols.data());
  }

  std::vector<double> times;
  std::vector<int32_t> case_iters(static_cast<size_t>(batch), 0);
  std::vector<uint32_t> case_crcs(static_cast<size_t>(batch), 0);
  std::vector<float> out_ac2(n_ac2);

  for (int32_t rep_i = 0; rep_i < warmup + runs; ++rep_i) {
    for (int32_t c = 0; c < batch; ++c) {
      if (!ex->upload_state(c, in.t.ac2, nullptr, &err) || !ex->upload_m1cols(c, init_cols.data(), &err)) {
        std::fprintf(stderr, "upload failed: %s\n", err.c_str());
        return 2;
      }
    }
    swg::M1PosSolver solver(in, tab, ex.get(), cfg, batch);
    if (!ex->reset_counters(&err)) return 2;
    const double t0 = now();
    if (!solver.begin(&err)) {
      std::fprintf(stderr, "solve begin failed: %s\n", err.c_str());
      return 2;
    }
    if (profile_iter > 0 && rep_i == warmup) {
      bool profiled_target = false;
      while (!solver.all_finished()) {
        const bool prof_this = (solver.iteration() + 1 == profile_iter);
        if (prof_this) profiled_target = true;
#if defined(SWG_HAVE_CUDA)
        if (prof_this && backend == "cuda") {
          cudaDeviceSynchronize();
          cudaProfilerStart();
        }
#endif
        bool ok_step = solver.begin_iteration(&err);
        for (int s = 0; ok_step && s < 4; ++s) ok_step = solver.sweep(s, &err);
        if (ok_step) ok_step = solver.end_iteration(&err);
#if defined(SWG_HAVE_CUDA)
        if (prof_this && backend == "cuda") {
          cudaDeviceSynchronize();
          cudaProfilerStop();
        }
#endif
        if (!ok_step) {
          std::fprintf(stderr, "solve failed: %s\n", err.c_str());
          return 2;
        }
      }
      if (!profiled_target) {
        std::fprintf(stderr, "--profile-iter %d was never reached (solve finished at iteration %d)\n", profile_iter, solver.iteration());
        return 2;
      }
    } else if (!solver.run(&err)) {
      std::fprintf(stderr, "solve failed: %s\n", err.c_str());
      return 2;
    }
    const double dt = now() - t0;
    if (rep_i >= warmup) times.push_back(dt);
    // fail-closed uncovered-event counters (outside the timed region), exactly as the hosted session does
    if (!solver.finish(&err)) {
      std::fprintf(stderr, "solve finish failed: %s\n", err.c_str());
      return 2;
    }
    if (rep_i == warmup + runs - 1) {
      for (int32_t c = 0; c < batch; ++c) {
        case_iters[static_cast<size_t>(c)] = solver.iters_done(c);
        if (!ex->download_state(c, out_ac2.data(), nullptr, nullptr, &err)) {
          std::fprintf(stderr, "download failed: %s\n", err.c_str());
          return 2;
        }
        case_crcs[static_cast<size_t>(c)] = swg::crc32_update(0, out_ac2.data(), out_ac2.size() * sizeof(float));
      }
    }
  }

  std::vector<double> sorted = times;
  std::sort(sorted.begin(), sorted.end());
  const double median = sorted[sorted.size() / 2];
  const double tmin = sorted.front(), tmax = sorted.back();
  int64_t total_case_iters = 0;
  for (int32_t it : case_iters) total_case_iters += it;
  std::vector<uint32_t> uniq_crc = case_crcs;
  std::sort(uniq_crc.begin(), uniq_crc.end());
  uniq_crc.erase(std::unique(uniq_crc.begin(), uniq_crc.end()), uniq_crc.end());
  const double ns_per_pt_sweep =
      (total_case_iters > 0) ? (median * 1e9) / (static_cast<double>(total_case_iters) * 4.0 * static_cast<double>(in.t.mcgrd)) : 0.0;
  const swg::TExecReport rep = ex->report();

  std::string out = "{\"ok\":true,\"backend\":\"" + backend + "\",\"executor\":\"" + executor + "\",\"mapping\":\"" + mapping +
                    "\",\"fp_profile\":\"" + std::string(swg::ActiveFpProfile::name()) + "\",\"qtl2_mode\":\"" + qtl2_str +
                    "\",\"stored_qtl2\":" + std::string(ex->stored_qtl2_active() ? "true" : "false") +
                    ",\"no_dia\":" + std::string(ex->no_dia_active() ? "true" : "false") +
                    ",\"smem_tile\":" + std::string(ex->smem_tile_active() ? "true" : "false") +
                    ",\"profile_iter\":" + std::to_string(profile_iter) +
                    ",\"workers\":" + std::to_string(rep.workers) + ",\"blocks\":" + std::to_string(rep.blocks) +
                    ",\"residency_blocks\":" + std::to_string(rep.residency_blocks) +
                    ",\"smem_bytes\":" + std::to_string(rep.smem_bytes) +
                    ",\"conv_d2h_transfers\":" + std::to_string(rep.conv_d2h_transfers) +
                    ",\"conv_d2h_bytes\":" + std::to_string(rep.conv_d2h_bytes) +
                    ",\"batch\":" + std::to_string(batch) +
                    ",\"distinct_forcing\":" + std::string(nforcing > 1 ? "true" : "false") +
                    ",\"unique_case_crcs\":" + std::to_string(uniq_crc.size()) +
                    ",\"mcgrd\":" + std::to_string(in.t.mcgrd) + ",\"mdc\":" + std::to_string(in.t.mdc) + ",\"msc\":" + std::to_string(in.t.msc) +
                    ",\"total_case_iters\":" + std::to_string(total_case_iters) +
                    ",\"median_s\":" + std::to_string(median) + ",\"min_s\":" + std::to_string(tmin) + ",\"max_s\":" + std::to_string(tmax) +
                    ",\"per_case_median_s\":" + std::to_string(median / static_cast<double>(batch)) +
                    ",\"ns_per_pt_sweep\":" + std::to_string(ns_per_pt_sweep) +
                    ",\"arena_bytes\":" + std::to_string(rep.arena_bytes) + ",\"case_iters\":[";
  for (size_t i = 0; i < case_iters.size(); ++i) out += (i ? "," : "") + std::to_string(case_iters[i]);
  out += "],\"case_ac2_crc32\":[";
  for (size_t i = 0; i < case_crcs.size(); ++i) {
    char b[16];
    std::snprintf(b, sizeof b, "%08x", case_crcs[i]);
    out += (i ? ",\"" : "\"") + std::string(b) + "\"";
  }
  out += "],\"runs_s\":[";
  for (size_t i = 0; i < times.size(); ++i) out += (i ? "," : "") + std::to_string(times[i]);
  out += "]}\n";

  if (!json_path.empty()) {
    std::FILE* f = std::fopen(json_path.c_str(), "wb");
    if (f) { std::fwrite(out.data(), 1, out.size(), f); std::fclose(f); }
  }
  std::fputs(out.c_str(), stdout);
  return (nforcing > 1 && uniq_crc.size() != static_cast<size_t>(batch)) ? 1 : 0;
}
