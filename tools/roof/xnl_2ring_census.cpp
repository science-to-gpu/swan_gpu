// tools/roof/xnl_2ring_census.cpp — Standalone CPU-only C++17 first-principles plan & dynamic work
// census for SWAN_GPU ADR-0008 Mode-1 Strict 2-Ring XNL (IQUAD = 51, 52, 53).
//
// Authority:
//   docs/measurements/XNL_2RING_ROOFLINE_DRAFT.md (§3, §4, §5, §6, §8, §9 Q9)
//   docs/adr/ADR-0004-roofline-fp-and-host-fixes.md
//   docs/adr/ADR-0008-exact-xnl-wrt-gpu.md
//
// Source provenance (directly instantiated / mirrored, zero CUDA headers or runtime):
//   - Plan & SMEM contract: src/phys/xnl/xnl_plan_contract.h:76-93,183-197
//   - Plan builder & slab footprint: src/phys/xnl/xnl_plan_build.h:399-415,498-928
//   - Per-point setup & active predicates: src/phys/xnl/xnl_2ring.h:99-106,382-425,679-918
//   - 2-Ring CUDA warp schedule, barriers & Q_DSCALE pass:
//       src/phys/xnl/xnl_2ring_cuda.cuh:185-271,336-428,482-854,860-941
//   - Service dispersion / group-velocity / step helpers: src/phys/xnl/xnl_eval.h:61-115
//   - Reference 31x36 spectral grid & 16-spectrum workload generator:
//       tests/xnl/bench_xnl_2ring.cu:36-90,157-189,385-404
//
// Build (CPU-only, zero CUDA):
//   g++ -O2 -std=c++17 -Wall -Wextra -Werror -Isrc tools/roof/xnl_2ring_census.cpp -o <bin>
//
// Usage:
//   xnl_2ring_census [--out PATH] [--selftest]
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "math/bits.h"
#include "phys/xnl/xnl_2ring.h"
#include "phys/xnl/xnl_eval.h"
#include "phys/xnl/xnl_plan_build.h"
#include "phys/xnl/xnl_plan_contract.h"
#include "phys/xnl/xnl_tables.h"

namespace {

using swg::real;
using namespace swg::phys::xnl;

// Exact constants from tests/xnl/bench_xnl_2ring.cu:36-39,157-164.
constexpr real kPiSwan = real(3.1415927410125732421875f);
constexpr real kGrav = real(9.81f);
constexpr real kDepMin = real(0.05f);
constexpr real kPwTail1 = real(4.0f);
constexpr double kFreqLowHzNom = 0.04;
constexpr double kFreqHighHzNom = 1.0;
constexpr real kFreqLowHz = static_cast<real>(kFreqLowHzNom);
constexpr real kFreqHighHz = static_cast<real>(kFreqHighHzNom);
constexpr int32_t kMsc = 31;
constexpr int32_t kMdc = 36;
constexpr int32_t kNumTemplates = 16;
constexpr int32_t kWarpSize = 32;
constexpr int32_t kMaxSmemDa = 28;  // src/phys/xnl/xnl_2ring_cuda.cuh:591

// Verbatim spectral grid builder from tests/xnl/bench_xnl_2ring.cu:51-63.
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

// Verbatim JONSWAP + swell spectrum generator from tests/xnl/bench_xnl_2ring.cu:65-90.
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

struct OpCounts {
  int64_t mul = 0;
  int64_t add = 0;  // add + sub
  int64_t div = 0;
  int64_t sqrt = 0;
  int64_t exp = 0;
  int64_t pow = 0;
  int64_t sinh = 0;

  void add_from(const OpCounts& o) {
    mul += o.mul;
    add += o.add;
    div += o.div;
    sqrt += o.sqrt;
    exp += o.exp;
    pow += o.pow;
    sinh += o.sinh;
  }

  int64_t sfu_total() const { return div + sqrt + exp + pow + sinh; }
  int64_t all_total() const { return mul + add + sfu_total(); }
};

// Exact FP32/SFU op census of xnl_z_wnumb (src/phys/xnl/xnl_eval.h:62-82).
OpCounts count_z_wnumb_ops(real w, real d, real grav) {
  using namespace swg::math::detail;
  OpCounts c{};
  if (d <= real(0.0f) || w <= real(0.0f)) return c;
  // omega = (w * w) / grav; y = omega * d; return x / d;
  c.mul += 2;
  c.div += 2;
  const real omega = div_f(mul_f(w, w), grav);
  const real y = mul_f(omega, d);
  if (!(y > real(15.0f))) {
    // 9 Horner mul-add steps + 1/p + (y + 1/p) + y*(...) + sqrt(xx)
    c.mul += 10;
    c.add += 10;
    c.div += 1;
    c.sqrt += 1;
  }
  return c;
}

// Exact FP32/SFU op census of xnl_z_cmpcg (src/phys/xnl/xnl_eval.h:85-95).
OpCounts count_z_cmpcg_ops(real sigma, real depth, real grav) {
  using namespace swg::math::detail;
  OpCounts c = count_z_wnumb_ops(sigma, depth, grav);
  if (depth <= real(0.0f) || sigma <= real(0.0f)) return c;
  const real k = xnl_z_wnumb(sigma, depth, grav);
  const real dk = mul_f(depth, k);
  c.mul += 1;
  if (dk > real(30.0f)) {
    // grav / (2 * sigma)
    c.mul += 1;
    c.div += 1;
  } else {
    // s2 = sinh(2 * dk); (sigma / k) * (0.5 + dk / s2)
    c.mul += 2;
    c.add += 1;
    c.div += 2;
    c.sinh += 1;
  }
  return c;
}

// Exact FP32/SFU op census of xnl_z_steps (src/phys/xnl/xnl_eval.h:98-115).
OpCounts count_z_steps_ops(int32_t nx) {
  OpCounts c{};
  if (nx <= 1) return c;
  c.add += (nx - 2);
  c.mul += (nx - 2);
  if (nx >= 4) {
    c.mul += 2;
    c.div += 2;
  }
  return c;
}

struct ModeCensus {
  std::string mode;
  int32_t iquad_swan = 0;
  int32_t iquad_cfg = 0;
  real raw_depth = real(0.0f);
  real eff_depth = real(0.0f);
  int32_t nkq = 0;
  int32_t naq = 0;
  int32_t nbins = 0;
  int32_t isig_tail = 0;
  int32_t n_tail = 0;
  int32_t tail_bins = 0;
  int32_t max_ring_classes = 0;
  int32_t smem_bytes = 0;
  uint64_t plan_hash = 0;

  // Static plan & ring counts
  size_t slab = 0;
  size_t live = 0;
  size_t n_records_total = 0;
  size_t n_records_live = 0;
  size_t n_records_dead = 0;
  int64_t rings_total = 0;
  int64_t rings_dead_tail = 0;
  int64_t rings_krat_skipped = 0;
  int64_t r_d = 0;
  int64_t r_o = 0;
  int64_t classes_total = 0;
  int64_t classes_diag = 0;
  int64_t classes_off = 0;
  int64_t classes_live = 0;
  int64_t sp = 0;
  int64_t sl = 0;
  int64_t wt = 0;
  int64_t ws_static_max_nloc = 0;
  int64_t ws_static = 0;  // Exact 100%-active SIMT-mirrored warp-locus steps (eval_locus_t13_fast:185-271)

  // Dynamic 16-spectrum sums & means (iq_filt=1)
  int64_t dp_sum16 = 0;
  int64_t dl_sum16 = 0;
  int64_t active_warps_sum16 = 0;
  int64_t ws_max_nloc_sum16 = 0;
  int64_t ws_sum16 = 0;  // Exact SIMT-mirrored warp-locus step sum across 16 templates
  double dp = 0.0;
  double dl = 0.0;
  double active_warps = 0.0;
  double ws_max_nloc = 0.0;
  double ws = 0.0;

  // Barrier counts
  int64_t sync_p0 = 0;
  int64_t sync_p1 = 0;
  int64_t sync_p2 = 0;
  int64_t sync_dscale = 0;
  int64_t sync = 0;

  // Auxiliary global memory traffic & exact Phase-0 / k_xnl_apply_dscale op counts
  int64_t xq = 0;
  int64_t dscale_serial_bins = 0;
  int64_t kernel_launches = 0;
  OpCounts xf_p0{};
  OpCounts xf_dscale{};
  int64_t xf_mul = 0;
  int64_t xf_add = 0;
  int64_t xf_sfu = 0;
  int64_t xf = 0;
};

// Map (wt_i, lane) to (c, ia1_0) identically to eval_ring_cuda (src/phys/xnl/xnl_2ring_cuda.cuh:350-375).
inline void decode_warp_lane(int32_t wt_i, int32_t lane, int32_t cc, int32_t naq,
                             int32_t& c_out, int32_t& ia1_0_out) {
  const int32_t full_chunks = naq / kWarpSize;
  const int32_t rem = naq % kWarpSize;
  const int32_t t_pairs = cc * rem;
  const int32_t t_warps = (t_pairs + kWarpSize - 1) / kWarpSize;
  if (wt_i < t_warps) {
    const int32_t t_idx = wt_i * kWarpSize + lane;
    if (t_idx < t_pairs) {
      c_out = t_idx / rem;
      ia1_0_out = full_chunks * kWarpSize + (t_idx % rem);
    } else {
      c_out = 0;
      ia1_0_out = -1;
    }
  } else {
    const int32_t u = wt_i - t_warps;
    const int32_t ch = (full_chunks == 1) ? 0 : (u % full_chunks);
    c_out = (full_chunks == 1) ? u : (u / full_chunks);
    ia1_0_out = ch * kWarpSize + lane;
  }
}

bool run_mode_census(const std::string& mode_name, int32_t iquad_cfg, real raw_depth,
                     const std::vector<real>& sig, const std::vector<real>& dir,
                     const std::vector<real>& templates, bool run_cpu_smoke, ModeCensus& out) {
  using namespace swg::math::detail;
  out = ModeCensus{};
  out.mode = mode_name;
  out.iquad_cfg = iquad_cfg;
  out.iquad_swan = 50 + iquad_cfg;
  out.raw_depth = raw_depth;

  const XnlConfig cfg = xnl_make_config(iquad_cfg, 3, kGrav, -kPwTail1, kDepMin, real(0.0f), real(0.0f), kPiSwan);
  XnlRingPlanHost plan;
  const XnlPlanStatus st = plan.build<false>(cfg, sig.data(), dir.data(), kMsc, kMdc, &raw_depth, 1);
  if (st != XnlPlanStatus::kOk) {
    std::fprintf(stderr, "FATAL: XnlRingPlanHost::build failed for %s (status=%d)\n",
                 mode_name.c_str(), static_cast<int>(st));
    return false;
  }

  const XnlRingPlanView pv = plan.view();
  const int32_t nkq = pv.nkq;
  const int32_t naq = pv.naq;
  const int32_t nbins = nkq * naq;
  const real eff_depth = (cfg.iquad == 1 || cfg.iquad == 2) ? cfg.q_maxdepth : raw_depth;
  const bool elide_dead_tail = true;  // tests/xnl/bench_xnl_2ring.cu:220

  out.eff_depth = eff_depth;
  out.nkq = nkq;
  out.naq = naq;
  out.nbins = nbins;
  out.isig_tail = pv.isig_tail;
  out.n_tail = nkq - (pv.isig_tail - 1);
  out.tail_bins = out.n_tail * naq;
  out.max_ring_classes = pv.max_ring_classes;
  out.smem_bytes = xnl_2ring_smem_bytes(nkq, naq, pv.max_ring_classes);
  out.plan_hash = pv.plan_hash;
  out.slab = plan.device_bytes();
  out.n_records_total = plan.records.size();

  if (run_cpu_smoke) {
    // Prove the built plan evaluates cleanly on CPU (spectrum 0, all outputs finite).
    std::vector<real> scratch(static_cast<size_t>(xnl_2ring_scratch_reals(nkq, naq, pv.max_ring_classes)),
                              real(0.0f));
    std::vector<real> memnl4(static_cast<size_t>(nbins), real(0.0f));
    uint32_t ev = 0u;
    const XnlPlanStatus est = xnl_eval_point_2ring_cpu<false>(
        pv, 0, templates.data(), raw_depth, real(1.0f), elide_dead_tail, kXnlCrownMutNone,
        nullptr, nullptr, scratch.data(), memnl4.data(), &ev);
    if (est != XnlPlanStatus::kOk) {
      std::fprintf(stderr, "FATAL: xnl_eval_point_2ring_cpu failed for %s (status=%d)\n",
                   mode_name.c_str(), static_cast<int>(est));
      return false;
    }
    for (int32_t i = 0; i < nbins; ++i) {
      if (!std::isfinite(memnl4[static_cast<size_t>(i)])) {
        std::fprintf(stderr, "FATAL: non-finite memnl4[%d] in CPU smoke for %s\n", i, mode_name.c_str());
        return false;
      }
    }
  }

  // Exact Phase-0 per-point spectral setup (src/phys/xnl/xnl_2ring.h:382-425).
  std::vector<real> s_qk(static_cast<size_t>(nkq));
  std::vector<real> s_qdk(static_cast<size_t>(nkq));
  std::vector<real> s_qkpow(static_cast<size_t>(nkq));
  std::vector<real> s_cg(static_cast<size_t>(nkq));
  std::vector<real> s_qsig(static_cast<size_t>(nkq));
  std::vector<real> nspec_sw(static_cast<size_t>(nbins));

  const real* sigma_in = nullptr;
  real angle_delta = real(0.0f);
  ring_detail::resolve_sigma_and_delta(pv, nullptr, nullptr, &sigma_in, &angle_delta);
  (void)ring_detail::prep_point_nspec_swan(pv, templates.data(), real(1.0f), eff_depth, sigma_in,
                                           s_qk.data(), s_qdk.data(), s_qkpow.data(), s_cg.data(), s_qsig.data(),
                                           nspec_sw.data());

  // 1. Static plan, ring, static-warp & barrier census (src/phys/xnl/xnl_2ring_cuda.cuh:593-798).
  std::vector<uint8_t> rec_live(plan.records.size(), 0u);
  struct LiveRingInfo {
    int32_t ik1 = 0;
    int32_t ik3 = 0;
    uint32_t cls_off = 0;
    int32_t cc = 0;
  };
  std::vector<LiveRingInfo> live_rings;

  // Barriers:
  //   Phase 0 (xnl_2ring_cuda.cuh:533, 541 if iq_disp!=1, 573, 582)
  //   Phase 1 (xnl_2ring_cuda.cuh:634, 743 per live ring; :770 if diag_live && cc<=28 && rend>rbeg+1; :796 per ik1)
  //   Phase 2 (xnl_2ring_cuda.cuh:830, 837 if iq_tail==1)
  //   Q_DSCALE (xnl_2ring_cuda.cuh:896, 933 if iq_dscale==1)
  out.sync_p0 = 3 + ((cfg.iq_disp != 1) ? 1 : 0);
  out.sync_p1 = 0;
  out.sync_p2 = (cfg.iq_tail == 1) ? 2 : 0;
  out.sync_dscale = (cfg.iq_dscale == 1) ? 2 : 0;

  for (int32_t ik1 = 1; ik1 <= nkq; ++ik1) {
    const uint32_t rbeg = pv.row_ring_offset[ik1 - 1];
    const uint32_t rend = pv.row_ring_offset[ik1];
    for (uint32_t r = rbeg; r < rend; ++r) {
      const XnlRingDesc& rd = pv.rings[r];
      ++out.rings_total;
      out.classes_total += static_cast<int64_t>(rd.class_count);

      if ((rd.flags & 1u) != 0u && elide_dead_tail && cfg.iq_tail == 1) {
        ++out.rings_dead_tail;
        continue;
      }
      const int32_t ik3 = static_cast<int32_t>(rd.ik3);
      if ((ik3 != ik1) && cfg.iq_filt != 0) {
        const real k_rat = eval_detail::max_f(
            div_f(s_qk[static_cast<size_t>(ik1 - 1)], s_qk[static_cast<size_t>(ik3 - 1)]),
            div_f(s_qk[static_cast<size_t>(ik3 - 1)], s_qk[static_cast<size_t>(ik1 - 1)]));
        if (k_rat > cfg.qf_krat) {
          ++out.rings_krat_skipped;
          continue;
        }
      }

      const int32_t cc = static_cast<int32_t>(rd.class_count);
      live_rings.push_back(LiveRingInfo{ik1, ik3, rd.class_offset, cc});
      if (ik3 == ik1) {
        ++out.r_d;
        out.classes_diag += cc;
      } else {
        ++out.r_o;
        out.classes_off += cc;
      }
      out.sync_p1 += 2;  // :634 + :743

      for (int32_t c = 0; c < cc; ++c) {
        const XnlClassDesc& cd = pv.classes[rd.class_offset + static_cast<uint32_t>(c)];
        for (uint32_t il = 0; il < static_cast<uint32_t>(cd.nloc); ++il) {
          rec_live[cd.rec_offset + il] = 1u;
        }
        for (int32_t ia1_0 = 0; ia1_0 < naq; ++ia1_0) {
          bool ok = (cd.nloc > 0u) &&
                    ring_detail::class_active_for_ia1(static_cast<int32_t>(cd.s_delta_a), ia1_0 + 1, naq);
          if (ok && cfg.iq_filt != 0) {
            const int32_t ia3_0 = ring_detail::wrap0_fast(ia1_0 + static_cast<int32_t>(cd.s_delta_a), naq);
            const real a_dif = sub_f(
                real(180.0f),
                eval_detail::abs_f(sub_f(real(180.0f),
                                         eval_detail::abs_f(sub_f(pv.base_spec.q_ad[ia1_0],
                                                                  pv.base_spec.q_ad[ia3_0])))));
            if (a_dif > cfg.qf_dmax) ok = false;
          }
          if (ok) {
            ++out.sp;
            out.sl += static_cast<int64_t>(cd.nloc);
          }
        }
      }

      // Static warp geometry matching eval_ring_cuda (src/phys/xnl/xnl_2ring_cuda.cuh:341-375).
      const int32_t full_chunks = naq / kWarpSize;
      const int32_t rem = naq % kWarpSize;
      const int32_t t_pairs = cc * rem;
      const int32_t t_warps = (t_pairs + kWarpSize - 1) / kWarpSize;
      const int32_t total_warps = cc * full_chunks + t_warps;
      out.wt += total_warps;

      for (int32_t wt_i = 0; wt_i < total_warps; ++wt_i) {
        int32_t max_all = 0;
        int32_t max_unmir = 0;
        int32_t max_mir = 0;
        for (int32_t lane = 0; lane < kWarpSize; ++lane) {
          int32_t c = 0;
          int32_t ia1_0 = -1;
          decode_warp_lane(wt_i, lane, cc, naq, c, ia1_0);
          if (ia1_0 < 0) continue;
          const XnlClassDesc& cd = pv.classes[rd.class_offset + static_cast<uint32_t>(c)];
          bool ok = (cd.nloc > 0u) &&
                    ring_detail::class_active_for_ia1(static_cast<int32_t>(cd.s_delta_a), ia1_0 + 1, naq);
          if (ok && cfg.iq_filt != 0) {
            const int32_t ia3_0 = ring_detail::wrap0_fast(ia1_0 + static_cast<int32_t>(cd.s_delta_a), naq);
            const real a_dif = sub_f(
                real(180.0f),
                eval_detail::abs_f(sub_f(real(180.0f),
                                         eval_detail::abs_f(sub_f(pv.base_spec.q_ad[ia1_0],
                                                                  pv.base_spec.q_ad[ia3_0])))));
            if (a_dif > cfg.qf_dmax) ok = false;
          }
          if (!ok) continue;
          const int32_t nloc = static_cast<int32_t>(cd.nloc);
          const bool mirrored = (cd.itrans == 2u || cd.itrans == 6u);
          if (nloc > max_all) max_all = nloc;
          if (mirrored) {
            if (nloc > max_mir) max_mir = nloc;
          } else {
            if (nloc > max_unmir) max_unmir = nloc;
          }
        }
        out.ws_static_max_nloc += max_all;
        out.ws_static += (max_unmir + max_mir);
      }
    }

    // Step C barriers (src/phys/xnl/xnl_2ring_cuda.cuh:758-796).
    const bool diag_live =
        (rbeg < rend) && (static_cast<int32_t>(pv.rings[rbeg].ik3) == ik1) &&
        !(((pv.rings[rbeg].flags & 1u) != 0u) && elide_dead_tail && (cfg.iq_tail == 1));
    if (diag_live) {
      const int32_t diag_cc = static_cast<int32_t>(pv.rings[rbeg].class_count);
      if (diag_cc <= kMaxSmemDa && rend > rbeg + 1u) {
        out.sync_p1 += 1;  // :770 reload da_sm
      }
    }
    out.sync_p1 += 1;  // :796 end of row ik1
  }

  out.sync = out.sync_p0 + out.sync_p1 + out.sync_p2 + out.sync_dscale;
  out.classes_live = out.classes_diag + out.classes_off;
  for (uint8_t u : rec_live) out.n_records_live += static_cast<size_t>(u);
  out.n_records_dead = out.n_records_total - out.n_records_live;
  out.live = out.slab - out.n_records_dead * sizeof(XnlRec48);

  // 2. Dynamic 16-spectrum census mirroring eval_ring_cuda<false, false> (xnl_2ring_cuda.cuh:336-428)
  //    and eval_locus_t13_fast<false> SIMT !mirrored / mirrored branch split (:185-271).
  for (int32_t t = 0; t < kNumTemplates; ++t) {
    const real* const ac2_pt = templates.data() + static_cast<size_t>(t) * static_cast<size_t>(nbins);
    const real qn_max = ring_detail::prep_point_nspec_swan(
        pv, ac2_pt, real(1.0f), eff_depth, sigma_in,
        s_qk.data(), s_qdk.data(), s_qkpow.data(), s_cg.data(), s_qsig.data(), nspec_sw.data());

    for (const LiveRingInfo& lr : live_rings) {
      const real qn_min_3 = mul_f(mul_f(cfg.qf_frac, qn_max), s_qkpow[static_cast<size_t>(lr.ik3 - 1)]);
      const int32_t cc = lr.cc;
      const int32_t full_chunks = naq / kWarpSize;
      const int32_t rem = naq % kWarpSize;
      const int32_t t_pairs = cc * rem;
      const int32_t t_warps = (t_pairs + kWarpSize - 1) / kWarpSize;
      const int32_t total_warps = cc * full_chunks + t_warps;

      for (int32_t wt_i = 0; wt_i < total_warps; ++wt_i) {
        bool any_pass = false;
        int32_t max_all = 0;
        int32_t max_unmir = 0;
        int32_t max_mir = 0;
        for (int32_t lane = 0; lane < kWarpSize; ++lane) {
          int32_t c = 0;
          int32_t ia1_0 = -1;
          decode_warp_lane(wt_i, lane, cc, naq, c, ia1_0);
          if (ia1_0 < 0) continue;

          const XnlClassDesc& cd = pv.classes[lr.cls_off + static_cast<uint32_t>(c)];
          const int32_t s_da = static_cast<int32_t>(cd.s_delta_a);
          const int32_t nloc = static_cast<int32_t>(cd.nloc);
          const int32_t ia3_0 = ring_detail::wrap0_fast(ia1_0 + s_da, naq);
          const real qn1 = nspec_sw[static_cast<size_t>((lr.ik1 - 1) * naq + ia1_0)];
          const real qn3 = nspec_sw[static_cast<size_t>((lr.ik3 - 1) * naq + ia3_0)];

          bool pass = (nloc > 0) && ring_detail::class_active_for_ia1(s_da, ia1_0 + 1, naq);
          if (pass && cfg.iq_filt != 0) {
            const real a_dif = sub_f(
                real(180.0f),
                eval_detail::abs_f(sub_f(real(180.0f),
                                         eval_detail::abs_f(sub_f(pv.base_spec.q_ad[ia1_0],
                                                                  pv.base_spec.q_ad[ia3_0])))));
            if (a_dif > cfg.qf_dmax || (qn1 < qn_min_3 && qn3 < qn_min_3)) pass = false;
          }
          if (pass) {
            any_pass = true;
            ++out.dp_sum16;
            out.dl_sum16 += nloc;
            const bool mirrored = (cd.itrans == 2u || cd.itrans == 6u);
            if (nloc > max_all) max_all = nloc;
            if (mirrored) {
              if (nloc > max_mir) max_mir = nloc;
            } else {
              if (nloc > max_unmir) max_unmir = nloc;
            }
          }
        }
        if (any_pass) {
          ++out.active_warps_sum16;
          out.ws_max_nloc_sum16 += max_all;
          out.ws_sum16 += (max_unmir + max_mir);
        }
      }
    }
  }

  out.dp = static_cast<double>(out.dp_sum16) / static_cast<double>(kNumTemplates);
  out.dl = static_cast<double>(out.dl_sum16) / static_cast<double>(kNumTemplates);
  out.active_warps = static_cast<double>(out.active_warps_sum16) / static_cast<double>(kNumTemplates);
  out.ws_max_nloc = static_cast<double>(out.ws_max_nloc_sum16) / static_cast<double>(kNumTemplates);
  out.ws = static_cast<double>(out.ws_sum16) / static_cast<double>(kNumTemplates);

  // 3. Exact Phase-0 dispersion/cg/kpow/steps op census (src/phys/xnl/xnl_2ring_cuda.cuh:521-542).
  for (int32_t ik = 0; ik < nkq; ++ik) {
    out.xf_p0.add_from(count_z_cmpcg_ops(sigma_in[ik], eff_depth, cfg.q_grav));
    if (cfg.iq_disp != 1) {
      out.xf_p0.add_from(count_z_wnumb_ops(pv.base_spec.q_sig[ik], eff_depth, cfg.q_grav));
      out.xf_p0.div += 1;  // qk0 / s_qk[ik]
      out.xf_p0.pow += 1;  // powf(..., 7.5f)
    }
  }
  if (cfg.iq_disp != 1) {
    out.xf_p0.add_from(count_z_steps_ops(nkq));
  }

  // 4. Exact k_xnl_apply_dscale extra traffic & op census (src/phys/xnl/xnl_2ring_cuda.cuh:860-941).
  out.kernel_launches = 1 + ((cfg.iq_dscale == 1) ? 1 : 0);
  if (cfg.iq_dscale == 1) {
    out.dscale_serial_bins = nbins;
    // ac2 R (nbins*4) + memnl4 R/W (2*nbins*4) + work_pt/case/table R (3*4) + depth R (4).
    out.xq = static_cast<int64_t>(3u * static_cast<size_t>(nbins) * sizeof(real) +
                                  3u * sizeof(int32_t) + sizeof(real));
    out.xf_dscale.add_from(count_z_steps_ops(nkq));
    for (int32_t ik = 0; ik < nkq; ++ik) {
      out.xf_dscale.add_from(count_z_wnumb_ops(sigma_in[ik], raw_depth, cfg.q_grav));
      out.xf_dscale.sqrt += 1;
      out.xf_dscale.div += 1;
    }
    // Serial (isig, iang) summation (:904-914): 3 mul + 2 add per bin.
    out.xf_dscale.mul += static_cast<int64_t>(nbins) * 3;
    out.xf_dscale.add += static_cast<int64_t>(nbins) * 2;
    // Scalar q_dfac (:916-930): verify exact k_xnl_apply_dscale sum0 > 0 across all 16 templates.
    std::vector<real> s_dsig(static_cast<size_t>(nkq), real(0.0f));
    xnl_z_steps(sigma_in, s_dsig.data(), nkq);
    int32_t positive_sum0_templates = 0;
    for (int32_t t = 0; t < kNumTemplates; ++t) {
      const real* const ac2_pt = templates.data() + static_cast<size_t>(t) * static_cast<size_t>(nbins);
      real sum0 = real(0.0f);
      for (int32_t isig = 0; isig < nkq; ++isig) {
        const real dsig = s_dsig[static_cast<size_t>(isig)];
        const int32_t row = isig * naq;
        for (int32_t iang = 0; iang < naq; ++iang) {
          const real dnn = mul_f(mul_f(ac2_pt[row + iang], dsig), angle_delta);
          sum0 = add_f(sum0, dnn);
        }
      }
      if (sum0 > real(0.0f)) ++positive_sum0_templates;
    }
    if (positive_sum0_templates != kNumTemplates) {
      std::fprintf(stderr, "FATAL: unexpected zero-energy template in Q_DSCALE census (%d/%d)\n",
                   positive_sum0_templates, kNumTemplates);
      return false;
    }
    out.xf_dscale.mul += 7;
    out.xf_dscale.add += 2;
    out.xf_dscale.div += 4;
    out.xf_dscale.exp += 1;
    // Coalesced scale loop (:938-940): 1 mul per bin.
    out.xf_dscale.mul += static_cast<int64_t>(nbins);
  }

  out.xf_mul = out.xf_p0.mul + out.xf_dscale.mul;
  out.xf_add = out.xf_p0.add + out.xf_dscale.add;
  out.xf_sfu = out.xf_p0.sfu_total() + out.xf_dscale.sfu_total();
  out.xf = out.xf_mul + out.xf_add + out.xf_sfu;

  return true;
}

bool selftest_invariants(const ModeCensus res[3]) {
  auto fail = [](const char* msg) {
    std::fprintf(stderr, "SELFTEST FAIL: %s\n", msg);
    return false;
  };
  for (int i = 0; i < 3; ++i) {
    const ModeCensus& r = res[i];
    if (r.nbins != r.nkq * r.naq) return fail("nbins != nkq * naq");
    if (r.tail_bins != r.n_tail * r.naq) return fail("tail_bins != n_tail * naq");
    if (r.smem_bytes <= 0 || r.smem_bytes != xnl_2ring_smem_bytes(r.nkq, r.naq, r.max_ring_classes)) {
      return fail("smem_bytes mismatch");
    }
    if (r.live > r.slab) return fail("live > slab");
    if (r.slab - r.live != r.n_records_dead * sizeof(XnlRec48)) return fail("slab - live != dead_recs * 48");
    if (r.n_records_live + r.n_records_dead != r.n_records_total) return fail("record count sum mismatch");
    if (r.r_d + r.r_o + r.rings_dead_tail + r.rings_krat_skipped != r.rings_total) {
      return fail("ring count sum mismatch");
    }
    if (r.classes_diag + r.classes_off != r.classes_live) return fail("class count sum mismatch");
    if (r.dp_sum16 <= 0 || r.dp > static_cast<double>(r.sp)) return fail("dp out of range");
    if (r.dl_sum16 <= 0 || r.dl > static_cast<double>(r.sl)) return fail("dl out of range");
    if (r.active_warps_sum16 <= 0 || r.active_warps > static_cast<double>(r.wt)) return fail("active_warps range");
    if (r.ws_max_nloc_sum16 > r.ws_sum16) return fail("ws_max_nloc > ws");
    if (r.ws_static_max_nloc > r.ws_static) return fail("ws_static_max_nloc > ws_static");
    if (r.ws > static_cast<double>(r.ws_static)) return fail("dynamic ws > static ws");
    if (static_cast<double>(kWarpSize) * r.ws < r.dl) return fail("rho_w < 1.0");
    if (static_cast<double>(kWarpSize) * static_cast<double>(r.ws_static) < static_cast<double>(r.sl)) {
      return fail("static rho_w < 1.0");
    }
    if (r.sync != r.sync_p0 + r.sync_p1 + r.sync_p2 + r.sync_dscale) return fail("sync sum mismatch");
    if (r.xf != r.xf_mul + r.xf_add + r.xf_sfu) return fail("xf sum mismatch");
    if (r.xf != r.xf_p0.all_total() + r.xf_dscale.all_total()) return fail("xf breakdown mismatch");
    if (!std::isfinite(r.dp) || !std::isfinite(r.dl) || !std::isfinite(r.ws) || !std::isfinite(r.active_warps)) {
      return fail("non-finite dynamic mean");
    }
  }
  // Cross-mode invariants (IQ51 == res[0], IQ52 == res[1], IQ53 == res[2]).
  if (res[0].slab != res[1].slab || res[0].live != res[1].live) return fail("IQ51 != IQ52 slab/live");
  if (res[0].dp_sum16 != res[1].dp_sum16 || res[0].dl_sum16 != res[1].dl_sum16 || res[0].ws_sum16 != res[1].ws_sum16) {
    return fail("IQ51 != IQ52 dynamic 2-ring work");
  }
  if (res[1].sync != res[0].sync + 2) return fail("IQ52 sync != IQ51 sync + 2");
  if (res[0].xq != 0 || res[2].xq != 0 || res[1].xq <= 0) return fail("xq mode contract mismatch");
  if (res[2].slab <= res[0].slab || res[2].r_o <= res[0].r_o) return fail("IQ53 should exceed IQ51 plan size");
  if (res[2].sync_p0 != res[0].sync_p0 + 1) return fail("IQ53 sync_p0 != IQ51 sync_p0 + 1");
  return true;
}

std::string fmt_double(double v) {
  if (!std::isfinite(v)) {
    std::fprintf(stderr, "FATAL: refusing to serialize non-finite double\n");
    std::exit(2);
  }
  std::ostringstream oss;
  oss << std::setprecision(15) << v;
  std::string s = oss.str();
  if (s.find('.') == std::string::npos && s.find('e') == std::string::npos && s.find('E') == std::string::npos) {
    s += ".0";
  }
  return s;
}

std::string fmt_hex64(uint64_t v) {
  char buf[20];
  std::snprintf(buf, sizeof(buf), "%016llx", static_cast<unsigned long long>(v));
  return std::string(buf);
}

void write_opcounts_json(std::ostringstream& os, const OpCounts& c) {
  os << "{"
     << "\"mul\": " << c.mul << ", "
     << "\"add\": " << c.add << ", "
     << "\"div\": " << c.div << ", "
     << "\"sqrt\": " << c.sqrt << ", "
     << "\"exp\": " << c.exp << ", "
     << "\"pow\": " << c.pow << ", "
     << "\"sinh\": " << c.sinh << ", "
     << "\"total\": " << c.all_total()
     << "}";
}

std::string emit_json(const ModeCensus res[3]) {
  const int64_t nbins = static_cast<int64_t>(kMsc) * static_cast<int64_t>(kMdc);
  const int64_t ac2_bytes = nbins * static_cast<int64_t>(sizeof(real));
  const int64_t memnl4_bytes = nbins * static_cast<int64_t>(sizeof(real));
  const int64_t depth_bytes = static_cast<int64_t>(sizeof(real));
  const int64_t q_comp_state_bytes = ac2_bytes + memnl4_bytes + depth_bytes;
  const int64_t worklist_meta_bytes = 3 * static_cast<int64_t>(sizeof(int32_t));
  const int64_t work_events_bytes = static_cast<int64_t>(sizeof(uint32_t));
  const int64_t q_exec_state_bytes = q_comp_state_bytes + worklist_meta_bytes + work_events_bytes;

  std::ostringstream os;
  os << "{\n";
  os << "  \"schema\": \"swg-xnl-2ring-census/1\",\n";
  os << "  \"provenance\": {\n";
  os << "    \"plan_builder\": \"src/phys/xnl/xnl_plan_build.h\",\n";
  os << "    \"plan_contract\": \"src/phys/xnl/xnl_plan_contract.h\",\n";
  os << "    \"evaluator\": \"src/phys/xnl/xnl_2ring.h\",\n";
  os << "    \"cuda_kernel\": \"src/phys/xnl/xnl_2ring_cuda.cuh\",\n";
  os << "    \"service_math\": \"src/phys/xnl/xnl_eval.h\",\n";
  os << "    \"workload_generator\": \"tests/xnl/bench_xnl_2ring.cu\"\n";
  os << "  },\n";
  os << "  \"grid\": {\n";
  os << "    \"msc\": " << kMsc << ",\n";
  os << "    \"mdc\": " << kMdc << ",\n";
  os << "    \"nbins\": " << nbins << ",\n";
  os << "    \"f_low_hz\": " << fmt_double(kFreqLowHzNom) << ",\n";
  os << "    \"f_high_hz\": " << fmt_double(kFreqHighHzNom) << ",\n";
  os << "    \"pwtail1\": " << fmt_double(static_cast<double>(kPwTail1)) << ",\n";
  os << "    \"n_templates\": " << kNumTemplates << ",\n";
  os << "    \"warp_size\": " << kWarpSize << ",\n";
  os << "    \"sizeof_real\": " << sizeof(real) << ",\n";
  os << "    \"sizeof_int32\": " << sizeof(int32_t) << ",\n";
  os << "    \"sizeof_rec48\": " << sizeof(XnlRec48) << ",\n";
  os << "    \"max_smem_da\": " << kMaxSmemDa << "\n";
  os << "  },\n";
  os << "  \"per_point_bytes\": {\n";
  os << "    \"ac2_bytes\": " << ac2_bytes << ",\n";
  os << "    \"memnl4_bytes\": " << memnl4_bytes << ",\n";
  os << "    \"depth_bytes\": " << depth_bytes << ",\n";
  os << "    \"q_comp_state_bytes\": " << q_comp_state_bytes << ",\n";
  os << "    \"worklist_meta_bytes\": " << worklist_meta_bytes << ",\n";
  os << "    \"work_events_bytes\": " << work_events_bytes << ",\n";
  os << "    \"q_exec_state_bytes\": " << q_exec_state_bytes << "\n";
  os << "  },\n";
  os << "  \"modes\": {\n";
  for (int i = 0; i < 3; ++i) {
    const ModeCensus& r = res[i];
    os << "    \"" << r.mode << "\": {\n";
    os << "      \"iquad_swan\": " << r.iquad_swan << ",\n";
    os << "      \"iquad_cfg\": " << r.iquad_cfg << ",\n";
    os << "      \"raw_depth_m\": " << fmt_double(static_cast<double>(r.raw_depth)) << ",\n";
    os << "      \"eff_depth_m\": " << fmt_double(static_cast<double>(r.eff_depth)) << ",\n";
    os << "      \"plan_hash_hex\": \"" << fmt_hex64(r.plan_hash) << "\",\n";
    os << "      \"nkq\": " << r.nkq << ",\n";
    os << "      \"naq\": " << r.naq << ",\n";
    os << "      \"nbins\": " << r.nbins << ",\n";
    os << "      \"isig_tail\": " << r.isig_tail << ",\n";
    os << "      \"n_tail\": " << r.n_tail << ",\n";
    os << "      \"tail_bins\": " << r.tail_bins << ",\n";
    os << "      \"max_ring_classes\": " << r.max_ring_classes << ",\n";
    os << "      \"smem_bytes\": " << r.smem_bytes << ",\n";
    os << "      \"slab\": " << r.slab << ",\n";
    os << "      \"live\": " << r.live << ",\n";
    os << "      \"n_records_total\": " << r.n_records_total << ",\n";
    os << "      \"n_records_live\": " << r.n_records_live << ",\n";
    os << "      \"n_records_dead\": " << r.n_records_dead << ",\n";
    os << "      \"rings_total\": " << r.rings_total << ",\n";
    os << "      \"rings_dead_tail\": " << r.rings_dead_tail << ",\n";
    os << "      \"rings_krat_skipped\": " << r.rings_krat_skipped << ",\n";
    os << "      \"r_d\": " << r.r_d << ",\n";
    os << "      \"r_o\": " << r.r_o << ",\n";
    os << "      \"classes_total\": " << r.classes_total << ",\n";
    os << "      \"classes_diag\": " << r.classes_diag << ",\n";
    os << "      \"classes_off\": " << r.classes_off << ",\n";
    os << "      \"classes_live\": " << r.classes_live << ",\n";
    os << "      \"sp\": " << r.sp << ",\n";
    os << "      \"sl\": " << r.sl << ",\n";
    os << "      \"wt\": " << r.wt << ",\n";
    os << "      \"ws_static_max_nloc\": " << r.ws_static_max_nloc << ",\n";
    os << "      \"ws_static\": " << r.ws_static << ",\n";
    os << "      \"dp_sum16\": " << r.dp_sum16 << ",\n";
    os << "      \"dl_sum16\": " << r.dl_sum16 << ",\n";
    os << "      \"active_warps_sum16\": " << r.active_warps_sum16 << ",\n";
    os << "      \"ws_max_nloc_sum16\": " << r.ws_max_nloc_sum16 << ",\n";
    os << "      \"ws_sum16\": " << r.ws_sum16 << ",\n";
    os << "      \"dp\": " << fmt_double(r.dp) << ",\n";
    os << "      \"dl\": " << fmt_double(r.dl) << ",\n";
    os << "      \"active_warps\": " << fmt_double(r.active_warps) << ",\n";
    os << "      \"ws_max_nloc\": " << fmt_double(r.ws_max_nloc) << ",\n";
    os << "      \"ws\": " << fmt_double(r.ws) << ",\n";
    os << "      \"sync_p0\": " << r.sync_p0 << ",\n";
    os << "      \"sync_p1\": " << r.sync_p1 << ",\n";
    os << "      \"sync_p2\": " << r.sync_p2 << ",\n";
    os << "      \"sync_dscale\": " << r.sync_dscale << ",\n";
    os << "      \"sync\": " << r.sync << ",\n";
    os << "      \"xq\": " << r.xq << ",\n";
    os << "      \"dscale_serial_bins\": " << r.dscale_serial_bins << ",\n";
    os << "      \"kernel_launches\": " << r.kernel_launches << ",\n";
    os << "      \"xf_p0\": ";
    write_opcounts_json(os, r.xf_p0);
    os << ",\n";
    os << "      \"xf_dscale\": ";
    write_opcounts_json(os, r.xf_dscale);
    os << ",\n";
    os << "      \"xf_mul\": " << r.xf_mul << ",\n";
    os << "      \"xf_add\": " << r.xf_add << ",\n";
    os << "      \"xf_sfu\": " << r.xf_sfu << ",\n";
    os << "      \"xf\": " << r.xf << "\n";
    os << "    }" << ((i < 2) ? "," : "") << "\n";
  }
  os << "  }\n";
  os << "}\n";
  return os.str();
}

}  // namespace

int main(int argc, char** argv) {
  std::string out_path;
  bool selftest = false;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--out") == 0) {
      if (i + 1 >= argc) {
        std::fprintf(stderr, "xnl_2ring_census: --out requires a path\n");
        return 2;
      }
      out_path = argv[++i];
    } else if (std::strcmp(argv[i], "--selftest") == 0) {
      selftest = true;
    } else if (std::strcmp(argv[i], "-h") == 0 || std::strcmp(argv[i], "--help") == 0) {
      std::printf("Usage: xnl_2ring_census [--out PATH] [--selftest]\n");
      return 0;
    } else {
      std::fprintf(stderr, "xnl_2ring_census: unknown option '%s'\n", argv[i]);
      return 2;
    }
  }

  std::vector<real> sig, dir;
  build_grid(kMsc, kMdc, kFreqLowHz, kFreqHighHz, sig, dir);

  const int32_t kNb = kMsc * kMdc;
  std::vector<real> templates(static_cast<size_t>(kNumTemplates) * static_cast<size_t>(kNb), real(0.0f));
  for (int32_t t = 0; t < kNumTemplates; ++t) {
    const real fp = real(0.10f) + real(0.012f) * static_cast<real>(t);
    const real th0 = static_cast<real>(t) * (real(2.0f) * kPiSwan / real(16.0f)) + real(0.03f);
    const real sp = real(2.0f) + static_cast<real>(t % 4);
    const real sc = real(0.08f) + real(0.01f) * static_cast<real>(t % 5);
    const real sw = (t % 3 == 0) ? real(0.03f) : real(0.0f);
    fill_spectrum(kMdc, kMsc, sig.data(), dir.data(), fp, th0, sp, sc, sw,
                  templates.data() + static_cast<size_t>(t) * static_cast<size_t>(kNb));
  }

  // Exact three modes of tests/xnl/bench_xnl_2ring.cu:180-189,385-404.
  const struct {
    const char* name;
    int32_t iquad_cfg;
    real depth;
  } kSpecs[3] = {
      {"IQ51", 1, real(2000.0f)},
      {"IQ52", 2, real(10.0f)},
      {"IQ53", 3, real(10.0f)},
  };

  ModeCensus res[3];
  for (int i = 0; i < 3; ++i) {
    if (!run_mode_census(kSpecs[i].name, kSpecs[i].iquad_cfg, kSpecs[i].depth, sig, dir, templates, selftest, res[i])) {
      return 1;
    }
  }

  if (selftest && !selftest_invariants(res)) {
    return 1;
  }

  const std::string json = emit_json(res);
  if (!out_path.empty()) {
    std::ofstream f(out_path, std::ios::binary | std::ios::trunc);
    if (!f) {
      std::fprintf(stderr, "xnl_2ring_census: failed to open '%s' for writing\n", out_path.c_str());
      return 1;
    }
    f << json;
    if (!f.good()) {
      std::fprintf(stderr, "xnl_2ring_census: write error on '%s'\n", out_path.c_str());
      return 1;
    }
  } else {
    std::fwrite(json.data(), 1, json.size(), stdout);
  }
  return 0;
}
