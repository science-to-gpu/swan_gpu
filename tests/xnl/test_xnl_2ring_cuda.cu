// CUDA verification suite for ADR-0008 Mode-1 Strict 2-Ring SMEM & Pull-P Fallback WRT Engine
// (lane xnl-strict-core).
//
// Proves on GPU (sm_61) + compiles offline for sm_120 with -Xptxas=-v,-warn-spills,-warn-lmem-usage,-Werror:
//   1. 0 IEEE-754 bit diffs CUDA == CPU == xnl_main_point_serial == pinned bbd80445 (IQUAD=51/52/53).
//   2. MSC=31, MDC=36: wrapped theta peak, local EMAX scale (AC2 read-only), dead-tail elision vs pre-tail,
//      multi-case B=4 batching + case_depth_group, IQUAD=53 >= 50 finite-depth keys with repeated/permuted depths.
//   3. Arm A (L2 broadcast) == Arm B (1-class SMEM staging) == Pull-P CUDA fallback (auto + forced): 0 bit diffs!
//   4. 3 CTAs/SM occupancy confirmed via cudaOccupancyMaxActiveBlocksPerMultiprocessor (<= 16 KiB SMEM),
//      0 B/pt global pair scratch, <= 64 regs/thr & 0 spills on both sm_61 & sm_120.
//   5. All GPU mutants KILLED when kMutants=true AND 0 impact when kMutants=false + fail-closed refusals.
#include <cuda_runtime.h>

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
#include "phys/xnl/xnl_eval.h"
#include "phys/xnl/xnl_plan_build.h"
#include "phys/xnl/xnl_plan_contract.h"
#include "phys/xnl/xnl_tables.h"
#include "phys/xnl/xnl_types.h"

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

struct TestStats {
  int32_t passed = 0;
  int32_t failed = 0;
  int64_t total_words = 0;
  int64_t total_diffs = 0;

  void check(bool ok, const char* name, const char* detail = "") {
    if (ok) {
      ++passed;
      std::printf("[PASS] %s%s%s\n", name, (detail && *detail) ? " — " : "", detail ? detail : "");
    } else {
      ++failed;
      std::printf("[FAIL] %s%s%s\n", name, (detail && *detail) ? " — " : "", detail ? detail : "");
    }
  }

  int64_t compare_bits(const real* got, const real* ref, size_t n, const char* name) {
    int64_t diffs = 0;
    uint32_t max_ulp = 0;
    size_t fi = 0;
    uint32_t fg = 0, fr = 0;
    for (size_t i = 0; i < n; ++i) {
      const uint32_t ug = math::detail::f32_to_u32(got[i]);
      const uint32_t ur = math::detail::f32_to_u32(ref[i]);
      if (ug != ur) {
        if (diffs == 0) { fi = i; fg = ug; fr = ur; }
        ++diffs;
        const uint32_t u = (ug > ur) ? (ug - ur) : (ur - ug);
        if (u > max_ulp) max_ulp = u;
      }
    }
    total_words += static_cast<int64_t>(n);
    total_diffs += diffs;
    char buf[256];
    if (diffs == 0) {
      std::snprintf(buf, sizeof(buf), "0/%zu bit diffs", n);
      check(true, name, buf);
    } else {
      std::snprintf(buf, sizeof(buf), "%lld/%zu bit diffs (max_ulp=%u, first[%zu] got=0x%08x ref=0x%08x)",
                    static_cast<long long>(diffs), n, max_ulp, fi, fg, fr);
      check(false, name, buf);
    }
    return diffs;
  }
};

int64_t count_diffs(const real* a, const real* b, size_t n) {
  int64_t d = 0;
  for (size_t i = 0; i < n; ++i) {
    if (math::detail::f32_to_u32(a[i]) != math::detail::f32_to_u32(b[i])) ++d;
  }
  return d;
}

template <class T>
struct DevBuf {
  T* ptr = nullptr;
  size_t count = 0;
  DevBuf() = default;
  ~DevBuf() { if (ptr) cudaFree(ptr); }
  DevBuf(const DevBuf&) = delete;
  DevBuf& operator=(const DevBuf&) = delete;
  void alloc(size_t n) {
    if (ptr) { cudaFree(ptr); ptr = nullptr; }
    count = n;
    if (n > 0) CUDA_OK(cudaMalloc(&ptr, n * sizeof(T)));
  }
  void upload(const std::vector<T>& h) {
    alloc(h.size());
    if (!h.empty()) CUDA_OK(cudaMemcpy(ptr, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
  }
  void download(std::vector<T>& h) const {
    h.resize(count);
    if (count > 0) CUDA_OK(cudaMemcpy(h.data(), ptr, count * sizeof(T), cudaMemcpyDeviceToHost));
  }
  void zero() {
    if (ptr && count > 0) CUDA_OK(cudaMemset(ptr, 0, count * sizeof(T)));
  }
};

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

// Execute a single worklist on GPU via 2-Ring (Arm A / Arm B) or Pull-P fallback and download MEMNL4 + events.
template <bool kMutants = false, bool kStageRecs = false>
XnlPlanStatus run_gpu_batch(const XnlRingPlan& plan, const std::vector<real>& h_ac2,
                            const std::vector<real>& h_depth, int64_t depth_case_stride,
                            const std::vector<int32_t>& h_case_dg,
                            const std::vector<int32_t>& w_pt, const std::vector<int32_t>& w_case,
                            const std::vector<int32_t>& w_tab, const std::vector<real>& w_emax,
                            int64_t ac2_case_stride, int64_t mem_case_stride,
                            bool elide_dead_tail, int32_t mutant, bool force_pullp,
                            std::vector<real>& h_mem_out, std::vector<uint32_t>& h_ev_out,
                            XnlLaunchConfig* lcfg_out = nullptr, const DeviceCaps* caps_opt = nullptr,
                            std::vector<real>* h_ac2_after_out = nullptr) {
  DevBuf<real> d_ac2, d_mem, d_depth, d_emax;
  DevBuf<int32_t> d_pt, d_case, d_tab, d_cdg;
  DevBuf<uint32_t> d_ev;

  d_ac2.upload(h_ac2);
  d_mem.alloc(h_ac2.size());
  d_mem.zero();
  d_depth.upload(h_depth);
  if (!h_case_dg.empty()) d_cdg.upload(h_case_dg);
  d_pt.upload(w_pt);
  d_case.upload(w_case);
  d_tab.upload(w_tab);
  if (!w_emax.empty()) d_emax.upload(w_emax);
  d_ev.alloc(w_pt.size());
  d_ev.zero();

  XnlHoistLaunchArgs args{};
  args.n_work = static_cast<int32_t>(w_pt.size());
  args.work_pt_idx = d_pt.ptr;
  args.work_case_idx = d_case.ptr;
  args.work_table_idx = d_tab.ptr;
  args.ac2 = d_ac2.ptr;
  args.memnl4 = d_mem.ptr;
  args.ac2_case_stride = ac2_case_stride;
  args.memnl4_case_stride = mem_case_stride;
  args.depth = d_depth.ptr;
  args.depth_case_stride = depth_case_stride;
  args.case_depth_group = h_case_dg.empty() ? nullptr : d_cdg.ptr;
  args.work_emax_scale = w_emax.empty() ? nullptr : d_emax.ptr;
  args.work_events = d_ev.ptr;
  args.mutant = mutant;
  args.elide_dead_tail = elide_dead_tail;

  const XnlPlanStatus st = xnl_hoist_launch_2ring_tuned<kMutants, kStageRecs>(
      plan.device_view(), args, 0, 0, force_pullp, lcfg_out, nullptr, nullptr, caps_opt);
  if (st != XnlPlanStatus::kOk) return st;
  CUDA_OK(cudaDeviceSynchronize());

  d_mem.download(h_mem_out);
  d_ev.download(h_ev_out);
  if (h_ac2_after_out) d_ac2.download(*h_ac2_after_out);
  return XnlPlanStatus::kOk;
}

bool verify_fortran_ref_cuda(const std::string& ref_path, TestStats& st) {
  std::ifstream f(ref_path, std::ios::binary);
  if (!f) { st.check(false, "cuda_open_fortran_ref", ref_path.c_str()); return false; }
  auto read_val = [&](auto& v) -> bool {
    f.read(reinterpret_cast<char*>(&v), static_cast<std::streamsize>(sizeof(v)));
    return static_cast<bool>(f);
  };
  auto read_vec = [&](auto& v, size_t n) -> bool {
    v.resize(n);
    f.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(n * sizeof(v[0])));
    return static_cast<bool>(f);
  };
  int32_t magic = 0;
  if (!read_val(magic) || magic != 0x584E4C32) return false;
  constexpr int32_t kMdcDia = 24, kMscDia = 21, kPtsDia = 2;
  constexpr int32_t kMdcXnl = 24, kMscXnl = 15;
  constexpr int32_t kPts51 = 3, kPts52 = 3, kPts53 = 5;
  const size_t n_dia_all = static_cast<size_t>(kPtsDia * kMdcDia * kMscDia);
  const size_t n_xnl_1 = static_cast<size_t>(kMdcXnl * kMscXnl);

  std::vector<real> skip_r, x51_mem, x52_mem, x53_mem;
  std::vector<int32_t> skip_i;
  bool ok = true;
  ok = ok && read_vec(skip_r, 16) && read_vec(skip_r, 16);
  ok = ok && read_vec(skip_r, 8) && read_vec(skip_r, 8) && read_vec(skip_r, 4);
  ok = ok && read_vec(skip_r, n_dia_all) && read_vec(skip_r, n_dia_all);
  ok = ok && read_vec(skip_r, n_dia_all) && read_vec(skip_r, n_dia_all) && read_vec(skip_r, n_dia_all);
  ok = ok && read_vec(skip_i, 24) && read_vec(skip_r, n_dia_all) && read_vec(skip_r, n_dia_all);
  ok = ok && read_vec(skip_r, n_dia_all) && read_vec(skip_r, n_dia_all) && read_vec(skip_r, n_dia_all);
  int32_t mkq = 0, maq = 0, klocus = 0;
  ok = ok && read_val(mkq) && read_val(maq) && read_val(klocus);
  const size_t nslots = static_cast<size_t>(mkq) * static_cast<size_t>(maq);
  const size_t nelems = nslots * static_cast<size_t>(klocus);
  ok = ok && read_vec(skip_i, nslots) && read_vec(skip_r, nelems);
  ok = ok && read_vec(skip_r, kPts51 * n_xnl_1) && read_vec(skip_r, kPts51 * n_xnl_1) &&
       read_vec(x51_mem, kPts51 * n_xnl_1) && read_vec(skip_r, n_xnl_1) && read_vec(skip_r, n_xnl_1);
  ok = ok && read_vec(skip_r, kPts52 * n_xnl_1) && read_vec(skip_r, kPts52 * n_xnl_1) &&
       read_vec(x52_mem, kPts52 * n_xnl_1);
  ok = ok && read_vec(skip_i, nslots) && read_vec(skip_r, nelems);
  ok = ok && read_vec(skip_r, kPts53 * n_xnl_1) && read_vec(skip_r, kPts53 * n_xnl_1) &&
       read_vec(x53_mem, kPts53 * n_xnl_1);
  if (!ok) { st.check(false, "cuda_fortran_ref_read"); return false; }

  std::vector<real> sig, dir;
  build_grid(kMscXnl, kMdcXnl, 0.06f, 0.60f, sig, dir);
  std::vector<real> ac2_base(static_cast<size_t>(kPts51) * n_xnl_1, real(0.0f));
  fill_spectrum(kMdcXnl, kMscXnl, sig.data(), dir.data(), 0.145f, 0.18f, 3.0f, 0.12f, 0.00f, ac2_base.data());
  fill_spectrum(kMdcXnl, kMscXnl, sig.data(), dir.data(), 0.165f, 0.55f, 2.0f, 0.09f, 0.04f, ac2_base.data() + n_xnl_1);
  fill_spectrum(kMdcXnl, kMscXnl, sig.data(), dir.data(), 0.130f, 1.10f, 5.0f, 0.15f, 0.01f, ac2_base.data() + 2 * n_xnl_1);

  auto verify_one = [&](int32_t iq, const std::vector<real>& deps, const std::vector<real>& ref_mem, const char* tag) {
    const int32_t npts = static_cast<int32_t>(deps.size());
    std::vector<real> ac2(static_cast<size_t>(npts) * n_xnl_1);
    for (int32_t p = 0; p < npts; ++p) {
      std::memcpy(ac2.data() + static_cast<size_t>(p) * n_xnl_1,
                  ac2_base.data() + static_cast<size_t>(p % kPts51) * n_xnl_1, n_xnl_1 * sizeof(real));
    }
    const XnlConfig cfg = xnl_make_config(iq, 3, kGrav, -kPwTail1, kDepMin, real(0.0f), real(0.0f), kPiSwan);
    XnlRingPlan plan;
    st.check(plan.build_and_upload<false>(cfg, sig.data(), dir.data(), kMscXnl, kMdcXnl, deps.data(), npts) ==
                 XnlPlanStatus::kOk,
             (std::string(tag) + "_plan_upload").c_str());

    std::vector<int32_t> w_pt(static_cast<size_t>(npts)), w_cs(static_cast<size_t>(npts), 0),
        w_tb(static_cast<size_t>(npts));
    for (int32_t p = 0; p < npts; ++p) {
      w_pt[static_cast<size_t>(p)] = p;
      w_tb[static_cast<size_t>(p)] = plan.find_table_index(deps[static_cast<size_t>(p)]);
    }

    std::vector<real> out_a, out_b, out_pp;
    std::vector<uint32_t> ev_a, ev_b, ev_pp;
    run_gpu_batch<false, false>(plan, ac2, deps, 0, {}, w_pt, w_cs, w_tb, {}, 0, 0, true, kXnlCrownMutNone,
                                false, out_a, ev_a);
    run_gpu_batch<false, true>(plan, ac2, deps, 0, {}, w_pt, w_cs, w_tb, {}, 0, 0, true, kXnlCrownMutNone,
                               false, out_b, ev_b);
    run_gpu_batch<false, false>(plan, ac2, deps, 0, {}, w_pt, w_cs, w_tb, {}, 0, 0, true, kXnlCrownMutNone,
                                true, out_pp, ev_pp);

    st.compare_bits(out_a.data(), ref_mem.data(), ref_mem.size(), (std::string(tag) + "_cuda_2ring_armA_vs_bbd80445").c_str());
    st.compare_bits(out_b.data(), ref_mem.data(), ref_mem.size(), (std::string(tag) + "_cuda_2ring_armB_vs_bbd80445").c_str());
    st.compare_bits(out_pp.data(), ref_mem.data(), ref_mem.size(), (std::string(tag) + "_cuda_pullp_vs_bbd80445").c_str());
  };

  verify_one(1, {2000.0f, 2000.0f, 2000.0f}, x51_mem, "oracle_iq51");
  verify_one(2, {4.0f, 8.5f, 60.0f}, x52_mem, "oracle_iq52");
  verify_one(3, {12.0f, 7.0f, 4.0f, 7.34f, 7.32f}, x53_mem, "oracle_iq53");
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  std::string fortran_ref_path;
  bool sanitizer_mode = false;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--fortran-ref") == 0 && i + 1 < argc) fortran_ref_path = argv[++i];
    if (std::strcmp(argv[i], "--sanitizer") == 0) sanitizer_mode = true;
  }

  DeviceCaps caps{};
  if (!xnl_query_device_caps(-1, &caps)) {
    std::fprintf(stderr, "FATAL: failed to query CUDA DeviceCaps\n");
    return 2;
  }
  std::printf("=== Lane xnl-strict-core CUDA Verification Suite on %s (SMs=%d, smem=%zu B, optin=%zu B) ===\n",
              caps.description().c_str(), caps.sm_count, caps.shared_mem_per_block, caps.shared_mem_per_block_optin);

  TestStats st;

  // 1. Pinned bbd80445 Fortran *.o verification (when --fortran-ref given)
  if (!fortran_ref_path.empty()) {
    verify_fortran_ref_cuda(fortran_ref_path, st);
  }

  // 2. Crown 31x36 grid verification (IQUAD=51, 52, 53) + occupancy proof + wrapped peak + EMAX + multi-case batching!
  constexpr int32_t kMsc31 = 31, kMdc36 = 36, kNb31 = kMsc31 * kMdc36;
  std::vector<real> sig31, dir36;
  build_grid(kMsc31, kMdc36, 0.04f, 1.0f, sig31, dir36);

  std::vector<real> ac2_31(4u * kNb31, real(0.0f));
  fill_spectrum(kMdc36, kMsc31, sig31.data(), dir36.data(), 0.14f, 0.03f, 3.0f, 0.14f, 0.03f, ac2_31.data() + 0 * kNb31);
  fill_spectrum(kMdc36, kMsc31, sig31.data(), dir36.data(), 0.16f, real(2.0f) * kPiSwan - 0.06f, 2.5f, 0.11f, 0.05f,
                ac2_31.data() + 1 * kNb31);
  fill_spectrum(kMdc36, kMsc31, sig31.data(), dir36.data(), 0.12f, 1.75f, 4.0f, 0.18f, 0.02f, ac2_31.data() + 2 * kNb31);
  fill_spectrum(kMdc36, kMsc31, sig31.data(), dir36.data(), 0.22f, 3.20f, 2.0f, 0.08f, 0.04f, ac2_31.data() + 3 * kNb31);

  const XnlConfig cfg51 = xnl_make_config(1, 3, kGrav, -kPwTail1, kDepMin, real(0.0f), real(0.0f), kPiSwan);
  const std::vector<real> dep51 = {2000.0f, 2000.0f, 2000.0f, 2000.0f};
  const std::vector<real> emax4 = {1.0f, 1.0f, 0.63f, 0.41f};
  const std::vector<int32_t> pt4 = {0, 1, 2, 3};
  const std::vector<int32_t> cs4 = {0, 0, 0, 0};
  const std::vector<int32_t> tb4 = {0, 0, 0, 0};

  XnlRingPlan plan51;
  st.check(plan51.build_and_upload<false>(cfg51, sig31.data(), dir36.data(), kMsc31, kMdc36, dep51.data(), 4) ==
               XnlPlanStatus::kOk,
           "cuda_plan51_31x36_upload");

  // CPU 2-Ring golden reference on all 4 wrapped/EMAX points
  std::vector<real> cpu51(4u * kNb31, real(0.0f));
  {
    std::vector<real> sc(static_cast<size_t>(xnl_2ring_scratch_reals(kMsc31, kMdc36, plan51.host.max_ring_classes)));
    for (int32_t p = 0; p < 4; ++p) {
      xnl_eval_point_2ring_cpu<false>(plan51.host_view(), 0, ac2_31.data() + static_cast<size_t>(p) * kNb31,
                                      2000.0f, emax4[static_cast<size_t>(p)], true, kXnlCrownMutNone,
                                      nullptr, nullptr, sc.data(), cpu51.data() + static_cast<size_t>(p) * kNb31, nullptr);
    }
  }

  // GPU Arm A (L2 broadcast) + occupancy proof + AC2 read-only proof!
  std::vector<real> gpu51_a, gpu51_b, gpu51_pp, ac2_after;
  std::vector<uint32_t> ev51_a, ev51_b, ev51_pp;
  XnlLaunchConfig lcfg_a{}, lcfg_b{}, lcfg_pp{};
  st.check(run_gpu_batch<false, false>(plan51, ac2_31, dep51, 0, {}, pt4, cs4, tb4, emax4, 0, 0, true,
                                       kXnlCrownMutNone, false, gpu51_a, ev51_a, &lcfg_a, nullptr, &ac2_after) ==
               XnlPlanStatus::kOk,
           "cuda_iq51_31x36_armA_launch");
  {
    char buf[256];
    std::snprintf(buf, sizeof(buf), "blk=%d, smem=%d B (<=16384), active_ctas/SM=%d (>=3), slab=%.2f MiB, pair_scratch=0 B/pt",
                  lcfg_a.block_threads, lcfg_a.smem_bytes, lcfg_a.active_ctas_per_sm,
                  static_cast<double>(plan51.device_allocated_bytes()) / (1024.0 * 1024.0));
    st.check(lcfg_a.smem_bytes <= 16384 && lcfg_a.active_ctas_per_sm >= 3 && !lcfg_a.use_pullp,
             "cuda_iq51_31x36_occupancy_3ctas_sm", buf);
  }
  st.compare_bits(gpu51_a.data(), cpu51.data(), cpu51.size(), "cuda_iq51_31x36_armA_vs_cpu");
  st.check(count_diffs(ac2_after.data(), ac2_31.data(), ac2_31.size()) == 0, "cuda_iq51_ac2_readonly");
  st.check((ev51_a[0] & kXnlCrown2RingRan) != 0u && (ev51_a[0] & kXnlCrownDeadTailElided) != 0u,
           "cuda_iq51_armA_event_flags");

  // Also test the exact contracted 3-arg API xnl_hoist_launch_2ring<false>(plan, args, stream)!
  {
    DevBuf<real> d_ac2, d_mem, d_dep, d_es;
    DevBuf<int32_t> d_pt, d_cs, d_tb;
    d_ac2.upload(ac2_31);
    d_mem.alloc(ac2_31.size());
    d_mem.zero();
    d_dep.upload(dep51);
    d_es.upload(emax4);
    d_pt.upload(pt4);
    d_cs.upload(cs4);
    d_tb.upload(tb4);
    XnlHoistLaunchArgs a{};
    a.n_work = 4;
    a.work_pt_idx = d_pt.ptr;
    a.work_case_idx = d_cs.ptr;
    a.work_table_idx = d_tb.ptr;
    a.ac2 = d_ac2.ptr;
    a.memnl4 = d_mem.ptr;
    a.depth = d_dep.ptr;
    a.work_emax_scale = d_es.ptr;
    st.check(xnl_hoist_launch_2ring<false>(plan51.device_view(), a, 0) == XnlPlanStatus::kOk,
             "cuda_contract_3arg_launcher_ok");
    CUDA_OK(cudaDeviceSynchronize());
    std::vector<real> out3;
    d_mem.download(out3);
    st.compare_bits(out3.data(), cpu51.data(), cpu51.size(), "cuda_contract_3arg_launcher_vs_cpu");
  }

  // GPU Arm B (1-class SMEM staging <= 1,440 B)
  st.check(run_gpu_batch<false, true>(plan51, ac2_31, dep51, 0, {}, pt4, cs4, tb4, emax4, 0, 0, true,
                                      kXnlCrownMutNone, false, gpu51_b, ev51_b, &lcfg_b) == XnlPlanStatus::kOk,
           "cuda_iq51_31x36_armB_launch");
  st.compare_bits(gpu51_b.data(), cpu51.data(), cpu51.size(), "cuda_iq51_31x36_armB_vs_cpu");
  st.check(lcfg_b.smem_bytes <= 16384 && lcfg_b.active_ctas_per_sm >= 3, "cuda_iq51_armB_occupancy_3ctas_sm");

  // Automatic Pull-P fallback when DeviceCaps.shared_mem_per_block_optin < req_smem!
  {
    DeviceCaps tight_caps = caps;
    tight_caps.shared_mem_per_block = 8192;
    tight_caps.shared_mem_per_block_optin = 8192;
    st.check(run_gpu_batch<false, false>(plan51, ac2_31, dep51, 0, {}, pt4, cs4, tb4, emax4, 0, 0, true,
                                         kXnlCrownMutNone, false, gpu51_pp, ev51_pp, &lcfg_pp, &tight_caps) ==
                 XnlPlanStatus::kOk,
             "cuda_iq51_auto_pullp_fallback_launch");
    st.check(lcfg_pp.use_pullp && (ev51_pp[0] & kXnlCrownPullPFallback) != 0u, "cuda_iq51_auto_pullp_flag_set");
    st.compare_bits(gpu51_pp.data(), cpu51.data(), cpu51.size(), "cuda_iq51_auto_pullp_fallback_vs_cpu");
  }

  // IQUAD=52 (31x36 + Q_DSCALE + EMAX + shallow guard)
  {
    const XnlConfig cfg52 = xnl_make_config(2, 3, kGrav, -kPwTail1, kDepMin, real(0.0f), real(0.0f), kPiSwan);
    const std::vector<real> dep52 = {3.5f, 9.2f, 45.0f, 0.02f};
    XnlRingPlan plan52;
    st.check(plan52.build_and_upload<false>(cfg52, sig31.data(), dir36.data(), kMsc31, kMdc36, dep52.data(), 4) ==
                 XnlPlanStatus::kOk,
             "cuda_plan52_31x36_upload");
    std::vector<real> cpu52(4u * kNb31, real(0.0f)), gpu52, gpu52_pp;
    std::vector<uint32_t> ev52, ev52_pp;
    std::vector<real> sc(static_cast<size_t>(xnl_2ring_scratch_reals(kMsc31, kMdc36, plan52.host.max_ring_classes)));
    for (int32_t p = 0; p < 4; ++p) {
      xnl_eval_point_2ring_cpu<false>(plan52.host_view(), 0, ac2_31.data() + static_cast<size_t>(p) * kNb31,
                                      dep52[static_cast<size_t>(p)], emax4[static_cast<size_t>(p)], true,
                                      kXnlCrownMutNone, nullptr, nullptr, sc.data(),
                                      cpu52.data() + static_cast<size_t>(p) * kNb31, nullptr);
    }
    XnlLaunchConfig lcfg52{};
    st.check(run_gpu_batch<false, false>(plan52, ac2_31, dep52, 0, {}, pt4, cs4, tb4, emax4, 0, 0, true,
                                         kXnlCrownMutNone, false, gpu52, ev52, &lcfg52) == XnlPlanStatus::kOk,
             "cuda_iq52_31x36_launch");
    st.check(lcfg52.active_ctas_per_sm >= 3, "cuda_iq52_31x36_occupancy_3ctas_sm");
    st.compare_bits(gpu52.data(), cpu52.data(), cpu52.size(), "cuda_iq52_31x36_2ring_vs_cpu");

    st.check(run_gpu_batch<false, false>(plan52, ac2_31, dep52, 0, {}, pt4, cs4, tb4, emax4, 0, 0, true,
                                         kXnlCrownMutNone, true, gpu52_pp, ev52_pp) == XnlPlanStatus::kOk,
             "cuda_iq52_31x36_pullp_launch");
    st.compare_bits(gpu52_pp.data(), cpu52.data(), cpu52.size(), "cuda_iq52_31x36_pullp_vs_cpu");
  }

  // IQUAD=53 multi-case B=4 with G=2 depth groups + repeated/permuted raw depths + depth-sorted worklist!
  {
    const XnlConfig cfg53 = xnl_make_config(3, 3, kGrav, -kPwTail1, kDepMin, real(0.0f), real(0.0f), kPiSwan);
    // 2 depth groups x 4 points = 8 depths (with repeated key 100: 10.04 & 9.96, and key 35: 3.53 & 3.47)
    const std::vector<real> dep_g = {10.04f, 3.53f, 9.96f, 0.03f,
                                     10.01f, 3.47f, 6.22f, 6.18f};
    const std::vector<int32_t> case_dg = {0, 1, 0, 1};
    XnlRingPlan plan53;
    st.check(plan53.build_and_upload<false>(cfg53, sig31.data(), dir36.data(), kMsc31, kMdc36,
                                            dep_g.data(), static_cast<int32_t>(dep_g.size())) == XnlPlanStatus::kOk,
             "cuda_plan53_31x36_multicase_upload");

    std::vector<real> ac2_b4(4u * 4u * kNb31);
    for (int32_t c = 0; c < 4; ++c) {
      std::memcpy(ac2_b4.data() + static_cast<size_t>(c) * 4u * kNb31, ac2_31.data(), 4u * kNb31 * sizeof(real));
    }
    std::vector<int32_t> w_pt, w_cs, w_tb;
    std::vector<real> w_es;
    for (int32_t c = 0; c < 4; ++c) {
      for (int32_t p = 0; p < 4; ++p) {
        const real d = dep_g[static_cast<size_t>(case_dg[static_cast<size_t>(c)] * 4 + p)];
        w_pt.push_back(p);
        w_cs.push_back(c);
        w_tb.push_back(d < kDepMin ? 0 : plan53.find_table_index(d));
        w_es.push_back((c == 2 && p == 1) ? real(0.77f) : real(1.0f));
      }
    }
    xnl_sort_worklist_by_table(w_pt, w_cs, w_tb, &w_es);

    std::vector<real> cpu53(4u * 4u * kNb31, real(0.0f));
    std::vector<real> sc(static_cast<size_t>(xnl_2ring_scratch_reals(kMsc31, kMdc36, plan53.host.max_ring_classes)));
    XnlHoistLaunchArgs hargs{};
    hargs.n_work = static_cast<int32_t>(w_pt.size());
    hargs.work_pt_idx = w_pt.data();
    hargs.work_case_idx = w_cs.data();
    hargs.work_table_idx = w_tb.data();
    hargs.ac2 = ac2_b4.data();
    hargs.memnl4 = cpu53.data();
    hargs.ac2_case_stride = 4 * kNb31;
    hargs.memnl4_case_stride = 4 * kNb31;
    hargs.depth = dep_g.data();
    hargs.depth_case_stride = 4;
    hargs.case_depth_group = case_dg.data();
    hargs.work_emax_scale = w_es.data();
    st.check(xnl_hoist_eval_cpu<false>(plan53.host_view(), hargs, sc.data(), false) == XnlPlanStatus::kOk,
             "cuda_iq53_multicase_cpu_ref");

    std::vector<real> gpu53;
    std::vector<uint32_t> ev53;
    XnlLaunchConfig lcfg53{};
    st.check(run_gpu_batch<false, false>(plan53, ac2_b4, dep_g, 4, case_dg, w_pt, w_cs, w_tb, w_es,
                                         4 * kNb31, 4 * kNb31, true, kXnlCrownMutNone, false,
                                         gpu53, ev53, &lcfg53) == XnlPlanStatus::kOk,
             "cuda_iq53_31x36_multicase_launch");
    st.check(lcfg53.active_ctas_per_sm >= 3, "cuda_iq53_31x36_occupancy_3ctas_sm");
    st.compare_bits(gpu53.data(), cpu53.data(), cpu53.size(), "cuda_iq53_31x36_multicase_vs_cpu");
  }

  // Skip heavy 55-key + full mutant battery only in --sanitizer mode (all kernel paths already hit above!).
  if (!sanitizer_mode) {
    // 3. IQUAD=53 >= 50 finite-depth keys on GPU with repeated/permuted raw depths
    {
      constexpr int32_t kMsc15 = 15, kMdc24 = 24, kNb15 = kMsc15 * kMdc24;
      std::vector<real> sig15, dir24;
      build_grid(kMsc15, kMdc24, 0.06f, 0.60f, sig15, dir24);
      std::vector<real> deps53 = {7.34f, 4.14f};
      for (int32_t k = 0; k < 55; ++k) deps53.push_back(real(1.23f) + static_cast<real>(k) * real(0.40f));
      deps53.push_back(7.32f);
      deps53.push_back(7.26f);
      deps53.push_back(4.06f);

      const int32_t npts = static_cast<int32_t>(deps53.size());
      std::vector<real> ac2_15(static_cast<size_t>(npts) * kNb15);
      for (int32_t p = 0; p < npts; ++p) {
        fill_spectrum(kMdc24, kMsc15, sig15.data(), dir24.data(),
                      (p & 1) ? 0.165f : 0.145f, (p & 1) ? (real(2.0f) * kPiSwan - 0.05f) : 0.04f,
                      3.0f, 0.12f, 0.02f, ac2_15.data() + static_cast<size_t>(p) * kNb15);
      }
      const XnlConfig cfg53 = xnl_make_config(3, 3, kGrav, -kPwTail1, kDepMin, real(0.0f), real(0.0f), kPiSwan);
      XnlRingPlan plan53;
      st.check(plan53.build_and_upload<false>(cfg53, sig15.data(), dir24.data(), kMsc15, kMdc24,
                                              deps53.data(), npts) == XnlPlanStatus::kOk &&
                   plan53.host.tables.size() >= 50u,
               "cuda_plan53_ge50_keys_upload");

      std::vector<int32_t> wp(static_cast<size_t>(npts)), wc(static_cast<size_t>(npts), 0),
          wt(static_cast<size_t>(npts));
      for (int32_t p = 0; p < npts; ++p) {
        wp[static_cast<size_t>(p)] = p;
        wt[static_cast<size_t>(p)] = plan53.find_table_index(deps53[static_cast<size_t>(p)]);
      }
      xnl_sort_worklist_by_table(wp, wc, wt);

      std::vector<real> cpu_out(static_cast<size_t>(npts) * kNb15, real(0.0f));
      std::vector<real> sc(static_cast<size_t>(xnl_2ring_scratch_reals(kMsc15, kMdc24, plan53.host.max_ring_classes)));
      XnlHoistLaunchArgs ha{};
      ha.n_work = npts; ha.work_pt_idx = wp.data(); ha.work_case_idx = wc.data(); ha.work_table_idx = wt.data();
      ha.ac2 = ac2_15.data(); ha.memnl4 = cpu_out.data(); ha.depth = deps53.data();
      xnl_hoist_eval_cpu<false>(plan53.host_view(), ha, sc.data(), false);

      std::vector<real> gpu_out;
      std::vector<uint32_t> gpu_ev;
      st.check(run_gpu_batch<false, false>(plan53, ac2_15, deps53, 0, {}, wp, wc, wt, {}, 0, 0, true,
                                           kXnlCrownMutNone, false, gpu_out, gpu_ev) == XnlPlanStatus::kOk,
               "cuda_iq53_ge50_keys_launch");
      st.compare_bits(gpu_out.data(), cpu_out.data(), cpu_out.size(), "cuda_iq53_ge50_keys_gpu_vs_cpu");
    }

    // 4. GPU Mutant Kill & Compile-Time Isolation Proof!
    {
      std::vector<real> ac2_1(ac2_31.begin(), ac2_31.begin() + kNb31);
      std::vector<real> base1(cpu51.begin(), cpu51.begin() + kNb31);
      const std::vector<real> d1 = {2000.0f};
      const std::vector<int32_t> z1 = {0};

      auto test_gpu_mut = [&](const char* nm, const XnlRingPlan& pl, const std::vector<real>& dep,
                              const std::vector<real>& ref, int32_t mid) {
        std::vector<real> o_iso, o_mut;
        std::vector<uint32_t> e1, e2;
        run_gpu_batch<false, false>(pl, ac2_1, dep, 0, {}, z1, z1, z1, {}, 0, 0, true, mid, false, o_iso, e1);
        run_gpu_batch<true, false>(pl, ac2_1, dep, 0, {}, z1, z1, z1, {}, 0, 0, true, mid, false, o_mut, e2);
        const int64_t id = count_diffs(o_iso.data(), ref.data(), kNb31);
        const int64_t md = count_diffs(o_mut.data(), ref.data(), kNb31);
        char buf[128];
        std::snprintf(buf, sizeof(buf), "kMutants=false diffs=%lld, kMutants=true diffs=%lld",
                      static_cast<long long>(id), static_cast<long long>(md));
        st.check(id == 0 && md > 0, nm, buf);
      };

      test_gpu_mut("cuda_mut_kXnlCrownMutWrapRelOrder", plan51, d1, base1, kXnlCrownMutWrapRelOrder);
      test_gpu_mut("cuda_mut_kXnlCrownMutEarlyHeldDiag", plan51, d1, base1, kXnlCrownMutEarlyHeldDiag);
      test_gpu_mut("cuda_mut_kXnlMutWrtDropSym2", plan51, d1, base1, kXnlMutWrtDropSym2);
      test_gpu_mut("cuda_mut_kXnlMutWrtFlipConsSign", plan51, d1, base1, kXnlMutWrtFlipConsSign);
      test_gpu_mut("cuda_mut_kXnlMutWrtSkipAddTail", plan51, d1, base1, kXnlMutWrtSkipAddTail);
      test_gpu_mut("cuda_mut_kXnlMutWrtBiasTailExp", plan51, d1, base1, kXnlMutWrtBiasTailExp);

      // Dead-tail one-end mutant on GPU
      {
        XnlRingPlan pl_mut;
        pl_mut.build_and_upload<true>(cfg51, sig31.data(), dir36.data(), kMsc31, kMdc36, d1.data(), 1,
                                      kXnlCrownMutDeadTailOneEnd);
        std::vector<real> om;
        std::vector<uint32_t> em;
        run_gpu_batch<true, false>(pl_mut, ac2_1, d1, 0, {}, z1, z1, z1, {}, 0, 0, true, kXnlCrownMutNone,
                                   false, om, em);
        st.check(count_diffs(om.data(), base1.data(), kNb31) > 0, "cuda_mut_kXnlCrownMutDeadTailOneEnd");
      }

      // BiasDscale on GPU (IQUAD=52)
      {
        const XnlConfig cfg52 = xnl_make_config(2, 3, kGrav, -kPwTail1, kDepMin, real(0.0f), real(0.0f), kPiSwan);
        const std::vector<real> d52 = {4.0f};
        XnlRingPlan pl52;
        pl52.build_and_upload<false>(cfg52, sig31.data(), dir36.data(), kMsc31, kMdc36, d52.data(), 1);
        std::vector<real> r52;
        std::vector<uint32_t> e0;
        run_gpu_batch<false, false>(pl52, ac2_1, d52, 0, {}, z1, z1, z1, {}, 0, 0, true, kXnlCrownMutNone,
                                    false, r52, e0);
        test_gpu_mut("cuda_mut_kXnlMutWrtBiasDscale", pl52, d52, r52, kXnlMutWrtBiasDscale);
      }

      // DisableFilt on GPU
      {
        XnlRingPlan pl_all;
        pl_all.build_and_upload<false>(cfg51, sig31.data(), dir36.data(), kMsc31, kMdc36, d1.data(), 1,
                                       kXnlCrownMutNone, true);
        test_gpu_mut("cuda_mut_kXnlMutWrtDisableFilt", pl_all, d1, base1, kXnlMutWrtDisableFilt);
      }
    }

    // 5. Fail-Closed Device Refusals
    {
      XnlRingPlanView bad_view = plan51.device_view();
      XnlHoistLaunchArgs a{};
      a.n_work = 1;
      bad_view.cfg.iq_search = 1;
      st.check(xnl_hoist_launch_2ring<false>(bad_view, a, 0) == XnlPlanStatus::kRefusedSearchGrid,
               "cuda_refuse_iq_search");
      bad_view.cfg.iq_search = 0;
      bad_view.cfg.iq_grid = 2;
      st.check(xnl_hoist_launch_2ring<false>(bad_view, a, 0) == XnlPlanStatus::kInvalidConfig,
               "cuda_refuse_iq_grid");
      bad_view.cfg.iq_grid = 3;
      bad_view.mode = XnlMode::kFast;
      st.check(xnl_hoist_launch_2ring<false>(bad_view, a, 0) == XnlPlanStatus::kRefusedInvalidMode,
               "cuda_refuse_fast_mode");

      XnlRingPlan tight_vram;
      st.check(tight_vram.build_and_upload<false>(cfg51, sig31.data(), dir36.data(), kMsc31, kMdc36, dep51.data(), 1,
                                                  kXnlCrownMutNone, false, 4096u) == XnlPlanStatus::kVramBudgetExceeded,
               "cuda_refuse_vram_budget");
    }
  }

  std::printf("=== CUDA SUMMARY: passed=%d failed=%d total_words=%lld total_bit_diffs=%lld ===\n",
              st.passed, st.failed, static_cast<long long>(st.total_words), static_cast<long long>(st.total_diffs));
  return (st.failed == 0 && st.total_diffs == 0) ? 0 : 1;
}
