// ADR-0008 Mode-2 FastExact Plan Builders, Device Views, Opt-In Guards, Conservation Diagnostics, & Lag State.
//
// Authority:
//   docs/adr/ADR-0008-exact-xnl-wrt-gpu.md (Decision 1-3, Gates G2 & G3)
//   docs/consortium/XNL_WRT_RESOLUTION.md
//   Frozen contracts: src/phys/xnl/xnl_plan_contract.h, src/point/m1pos_xnl_contract.h
//
// Provenance:
//   SWAN 41.51 mod_xnl4v5.ftn90:841-1060   xnl_main
//   SWAN 41.51 mod_xnl4v5.ftn90:1657-1781  q_chkcons (conservation diagnostics)
//   SWAN 41.51 mod_xnl4v5.ftn90:3028-3508  q_getlocus (6-case symmetry transforms)
//   SWAN 41.51 mod_xnl4v5.ftn90:4217-4634  q_makegrid (locus/weight construction)
//   SWAN 41.51 mod_xnl4v5.ftn90:6572-6933  q_t13v4
//   SWAN 41.51 mod_xnl4v5.ftn90:7308-7741  q_xnl4v4
//
// Policy:
//   - Mode 2 (XnlMode::kFast) is EXPLICIT OPT-IN ONLY (SWG_XNL_MODE=fast or API) and merges behind
//     gpu-implemented. Default is ALWAYS XnlMode::kStrict (0 bit diffs vs bbd80445).
//   - NO Gamba-Tharkabhushanam projection (ADR-0008 Decision 3): exact structural pairwise Action
//     antisymmetry is preserved by construction; pre-tail, Q_CHKCONS, and post-tail residuals are all reported.
//   - Device-callable section strictly obeys swg-kernels (PODs + raw pointers, zero STL/alloc/I/O/bare double).
#pragma once
#include <cstdint>

#include "core/fn.h"
#include "core/policy.h"
#include "math/bits.h"
#include "math/strict.h"
#include "phys/xnl/xnl_eval.h"
#include "phys/xnl/xnl_plan_contract.h"
#include "phys/xnl/xnl_types.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

#include "phys/xnl/xnl_tables.h"

namespace swg {
namespace phys {
namespace xnl {

// Number of directional sectors used by F2 certified 3-norm active-support pruning (6 x 60 deg = 360 deg).
inline constexpr int32_t kXnlFastNumSectors = 6;
// Bias applied to signed relative radial index stored in XnlRec48::{ik2, ik4} for F1 deep collapse.
inline constexpr int32_t kXnlFastRelIkBias = 128;

namespace fast_detail {

// Hardware-FMA helper for Mode 2 (emits single FFMA even under --fmad=false while keeping Mode 1 untouched).
SWG_FN real fma_f(real a, real b, real c) {
#if defined(__CUDA_ARCH__)
  return __fmaf_rn(a, b, c);
#else
  return a * b + c;
#endif
}

SWG_FN real fabs_f(real x) { return eval_detail::abs_f(x); }
SWG_FN real fmax_f(real a, real b) { return a > b ? a : b; }
SWG_FN real fmin_f(real a, real b) { return a < b ? a : b; }

SWG_FN int32_t wrap_dir_1b(int32_t a, int32_t naq) {
  int32_t r = (a - 1) % naq;
  if (r < 0) r += naq;
  return r + 1;
}

}  // namespace fast_detail

// =========================================================================================================
// 1. Explicit Opt-In Admission & Environment Mode Parser (kills kXnlCrownMutSilentFast!)
// =========================================================================================================

// Returns the CPU-de-risked, G2-locked Mode-2 knobs (ADR-0008 Min 0-45 sweep).
// Note: F3 coarse iq_lump/active_gl failed G2 (27%-14,166% vs 1%/2% due to SWAN 30-pt q_symmetry boundary)
// and is therefore locked OFF; exact 30-pt locus + F1 + F2 3-norm 6-sector certified pruning + F4 E3b ships.
SWG_FN XnlFastKnobs xnl_fast_default_knobs() {
  XnlFastKnobs k{};
  k.enable_f1_deep_collapse = true;
  k.enable_f2_class_pruning = true;
  k.enable_f3_lump_quadrature = false;  // Dropped by CPU de-risk (never loosen G2 tolerances!)
  k.enable_f4_froude_ladder = true;
  k.enable_f5_stationary_lag = false;   // Opt-in via SWG_XNL_LAG=2 or explicit API flag
  k.lump_nodes = 0;
  k.lag_stride = 1;
  k.prune_eps = real(5.0e-6f);          // Locked 3-norm certified threshold (all 10 spectra + 14 depths A,E,P<=1.05x M1!)
  return k;
}

// Fail-closed opt-in gate for Mode 2 (XnlMode::kFast).
// Under template<bool kMutants = false>, mutant branch is eliminated at compile time.
template <bool kMutants = false>
SWG_FN XnlPlanStatus xnl_fast_check_opt_in(const XnlConfig& cfg, XnlMode requested_mode, bool explicit_opt_in,
                                           int32_t mutant = kXnlCrownMutNone) {
  if (cfg.iq_search != 0) return XnlPlanStatus::kRefusedSearchGrid;
  if (!xnl_crown_strict_admissible(cfg)) return XnlPlanStatus::kInvalidConfig;
  if constexpr (kMutants) {
    // Mutant 105: illegally activates fast mode even without explicit opt-in!
    if (mutant == kXnlCrownMutSilentFast) {
      return XnlPlanStatus::kOk;
    }
  }
  if (requested_mode != XnlMode::kFast || !explicit_opt_in) {
    return XnlPlanStatus::kRefusedInvalidMode;
  }
  return XnlPlanStatus::kOk;
}

// Fail-closed parser for SWG_XNL_MODE string ("strict" / "" / nullptr -> kStrict; "fast" -> kFast).
SWG_FN XnlPlanStatus xnl_parse_mode_str(const char* s, XnlMode* mode_out, bool* explicit_opt_in_out) {
  if (!mode_out || !explicit_opt_in_out) return XnlPlanStatus::kRuntimeError;
  *mode_out = XnlMode::kStrict;
  *explicit_opt_in_out = false;
  if (s == nullptr || s[0] == '\0') return XnlPlanStatus::kOk;

  auto streq = [](const char* a, const char* b) -> bool {
    int32_t i = 0;
    while (a[i] != '\0' && b[i] != '\0') {
      if (a[i] != b[i]) return false;
      ++i;
    }
    return a[i] == b[i];
  };
  if (streq(s, "strict")) {
    *mode_out = XnlMode::kStrict;
    *explicit_opt_in_out = false;
    return XnlPlanStatus::kOk;
  }
  if (streq(s, "fast")) {
    *mode_out = XnlMode::kFast;
    *explicit_opt_in_out = true;
    return XnlPlanStatus::kOk;
  }
  return XnlPlanStatus::kRefusedInvalidMode;
}

// =========================================================================================================
// 2. Device-Safe POD Views for Mode-2 Deep F1 Plan & Finite-Depth F4 Froude-Shifted Ladder
// =========================================================================================================

// Immutable device POD view of the F1 deep-water lambda^7.5 collapsed table (~39 classes, ~36 KB).
// Reuses frozen XnlRec48 verbatim:
//   ik2/ik4 = static_cast<uint8_t>(rel_ik + kXnlFastRelIkBias) (0 => below k_min sentinel)
//   t2/t4   = (k_m_ref / k_ref)^(qk_tail - 1)
//   zz      = zz at mid-spectrum reference ring ik_ref
struct XnlFastDeepPlanView {
  XnlConfig cfg{};
  XnlSpectralView base_spec{};
  int32_t nkq = 0;
  int32_t naq = 0;
  int32_t ik_ref = 1;
  int32_t isig_tail = 0;       // 0-based last freq index < ff_tail * f_max
  int32_t max_dk = 0;          // <= 4 for default qf_krat=2.5, MSC=31
  int32_t max_amem = 0;        // <= naq/2 + 1
  int32_t n_classes = 0;       // ~39 canonical classes
  int32_t n_records = 0;       // ~760 XnlRec48 records (~36 KB)
  uint64_t plan_hash = 0;

  const XnlClassDesc* classes = nullptr;   // [n_classes]
  const XnlRec48* records = nullptr;       // [n_records]
  const int16_t* class_lookup = nullptr;   // [(max_dk + 1) * max_amem] -> class idx or -1
  const real* lam75 = nullptr;             // [nkq] (q_k[i] / q_k[ik_ref-1])^7.5
  const real* tail_scale = nullptr;        // [nkq] (q_k[i] / q_k[nkq-1])^(qk_tail - 1)
};

// Immutable device POD view of the F4 Froude-Shifted Finite-Depth Ladder (M=16 masters, 0 bathy rebuilds!).
// Embeds frozen XnlFroudeLadderView verbatim!
// Reuses frozen XnlRec48 verbatim:
//   ik2/ik4 = master 1-based radial index in 0..n_ext (0 => below master k_min)
//   t2/t4   = (k_m_master)^(qk_tail - 1)
//   zz      = zz at master depth h_m
struct XnlFastFroudePlanView {
  XnlFroudeLadderView ladder{};  // Frozen contract struct (n_masters <= 16, ref_depths[16], master_plan)
  int32_t nkq = 0;
  int32_t naq = 0;
  int32_t isig_tail = 0;         // 0-based last freq index < ff_tail * f_max
  int32_t s_min = 0;
  int32_t s_max = 0;
  int32_t n_ext = 0;             // nkq + (s_max - s_min) <= 255
  int32_t max_dk = 0;            // uniform max_dk across all masters
  int32_t max_amem = 0;
  real h_base = real(10.0f);
  real log_r2_inv = real(1.0f);  // 1 / (2 * ln(r))
  real peak_k_exp = real(8.0f);  // conservation-invariant analytical peak-k scalar exponent
  uint64_t build_count = 0;      // monotonic counter proving ZERO rebuilds across bathy updates!

  // Flat resident pools across all M masters:
  //   k_ext_flat[m * n_ext + j0]: master wavenumber k at master m, 0-based extended freq j0
  //   class_lookup[((m * n_ext + j1_0) * (max_dk + 1) + dk) * max_amem + (amem - 1)] -> flat class idx or -1
  //   shift_r_m15[s - s_min]: precomputed r^{-15*s} (exact Froude zz scale)
  //   shift_r_m2[s - s_min]:  precomputed r^{-2*s}  (exact Froude k scale)
  //   shift_r_p2[s - s_min]:  precomputed r^{+2*s}  (exact Froude depth scale)
  //   inv_kmax_m_pow[m * (s_max - s_min + 1) + (s - s_min)]: (k_ext[m, nkq-1 + (s-s_min)])^{-(qk_tail-1)}
  const real* k_ext_flat = nullptr;
  const int32_t* class_lookup = nullptr;
  const real* shift_r_m15 = nullptr;
  const real* shift_r_m2 = nullptr;
  const real* shift_r_p2 = nullptr;
  const real* inv_kmax_m_pow = nullptr;
};

// O(1) device-safe zero-rebuild Froude depth lookup (pure registers, zero allocation, zero table rebuilds).
struct XnlFroudeLookup {
  int32_t master_m = 0;
  int32_t shift_s = 0;
  int32_t idx_off = 0;        // shift_s - s_min (physical 1-based ik -> master 1-based j = ik + idx_off)
  real zz_scale = real(1.0f); // r^{-15 * shift_s}
  real k_scale = real(1.0f);  // r^{-2 * shift_s}
  real h_eff = real(10.0f);   // ref_depths[master_m] * r^{+2 * shift_s}
  bool clamped = false;       // true iff depth fell outside [depth_min, depth_max]
};

SWG_FN XnlFroudeLookup xnl_froude_lookup_depth(const XnlFastFroudePlanView& fv, real depth) {
  XnlFroudeLookup res{};
  const int32_t M = fv.ladder.n_masters;
  if (M <= 0) return res;

  real d_clamped = depth;
  if (d_clamped < fv.ladder.depth_min) {
    d_clamped = fv.ladder.depth_min;
    res.clamped = true;
  } else if (d_clamped > fv.ladder.depth_max) {
    d_clamped = fv.ladder.depth_max;
    res.clamped = true;
  }

#if defined(__CUDA_ARCH__)
  const real ln_rat = logf(d_clamped / fv.h_base);
#else
  const real ln_rat = math::strict::logf(math::detail::div_f(d_clamped, fv.h_base));
#endif
  const real u = math::detail::mul_f(ln_rat, fv.log_r2_inv);
  const real qf = math::detail::mul_f(u, static_cast<real>(M));
  // Round-to-nearest integer matching std::llround
  const int32_t q = (qf >= real(0.0f)) ? static_cast<int32_t>(math::detail::add_f(qf, real(0.5f)))
                                       : -static_cast<int32_t>(math::detail::add_f(-qf, real(0.5f)));
  int32_t s = q / M;
  int32_t m = q % M;
  if (m < 0) {
    m += M;
    --s;
  }
  if (s < fv.s_min) {
    s = fv.s_min;
    m = 0;
    res.clamped = true;
  } else if (s > fv.s_max) {
    s = fv.s_max;
    m = M - 1;
    res.clamped = true;
  }

  const int32_t off = s - fv.s_min;
  res.master_m = m;
  res.shift_s = s;
  res.idx_off = off;
  res.zz_scale = fv.shift_r_m15[off];
  res.k_scale = fv.shift_r_m2[off];
  res.h_eff = math::detail::mul_f(fv.ladder.ref_depths[m], fv.shift_r_p2[off]);
  return res;
}

// Dynamic SMEM calculator for the Mode-2 zero-global-pair-scratch CUDA kernel (~10.4 KiB at MSC=31, MDC=36 -> 4 CTAs/SM!).
SWG_FN int32_t xnl_fast_smem_bytes(int32_t nkq, int32_t naq, int32_t n_warps = 4) {
  auto align16 = [](int32_t b) -> int32_t { return (b + 15) & ~15; };
  const int32_t nbins = nkq * naq;
  int32_t bytes = 128;                                                                  // s_meta(32) + s_scal(32) + s_wred(64)
  bytes += align16(nbins * static_cast<int32_t>(sizeof(real)));                         // s_nspec [nkq * naq]
  bytes += align16(nbins * static_cast<int32_t>(sizeof(real)));                         // s_xnl   [nkq * naq]
  bytes += align16(nkq * static_cast<int32_t>(sizeof(real)));                           // s_nhat  [nkq]
  bytes += align16(9 * nkq * static_cast<int32_t>(sizeof(real)));                       // q_k, q_dk, q_kpow, q_cg, q_sig, q_dsig, jac, lam75, tail_scale
  bytes += align16(n_warps * naq * static_cast<int32_t>(sizeof(uint8_t)));              // s_active_ia [n_warps * naq]
  bytes += align16(n_warps * 64);                                                       // s_warp_job [n_warps * 64 B]
  return bytes;
}

// Lean SMEM calculator for Class-Outer Active-Pair Compaction Deep F1+F2 kernel (<= 12 KiB at 31x36 -> 4 CTAs/SM = 1024 thr/SM!).
SWG_FN int32_t xnl_fast_deep_smem_bytes(int32_t nkq, int32_t naq, int32_t n_warps = 8) {
  auto align16 = [](int32_t b) -> int32_t { return (b + 15) & ~15; };
  const int32_t nbins = nkq * naq;
  int32_t bytes = 96 + align16(n_warps * 4 * static_cast<int32_t>(sizeof(real)));       // s_meta(64) + s_scal(32) + s_wred
  bytes += align16(nbins * static_cast<int32_t>(sizeof(real)));                         // s_nspec [nkq * naq]
  bytes += align16(nbins * static_cast<int32_t>(sizeof(real)));                         // s_xnl   [nkq * naq]
  bytes += align16(nkq * static_cast<int32_t>(sizeof(real)));                           // s_nhat  [nkq]
  bytes += align16(32 * static_cast<int32_t>(sizeof(XnlRec48)));                        // s_recs  [32 * 48 = 1536 B]
  bytes += align16(nkq * static_cast<int32_t>(sizeof(real))) * 2;                       // s_ring_A, s_ring_B [nkq]
  bytes += align16(nkq * static_cast<int32_t>(sizeof(uint8_t)));                        // s_ring_ok [nkq]
  bytes += align16(512 * static_cast<int32_t>(sizeof(uint16_t)));                       // s_queue [512 * 2 = 1024 B]
  return bytes;
}

// =========================================================================================================
// 3. Conservation Diagnostics (ADR-0008 Decision 3: pre-tail, Q_CHKCONS, and post-tail — NO G-T projection!)
// =========================================================================================================
struct XnlConsTriplet {
  real action_rel = real(0.0f);
  real energy_rel = real(0.0f);
  real px_rel = real(0.0f);
  real py_rel = real(0.0f);
  real pvec_rel = real(0.0f);
};

struct XnlConservationReport {
  XnlConsTriplet pretail_phys{};     // Physical (sigma, theta) pre-tail integral (dsig * dtheta)
  XnlConsTriplet q_chkcons{};        // SWAN 41.51 mod_xnl4v5.ftn90:1756-1776 verbatim Q_CHKCONS (q_dk * q_delta)
  XnlConsTriplet posttail_phys{};    // Physical (sigma, theta) post-tail integral (dsig * dtheta)
};

// =========================================================================================================
// 4. Arm F5: Stationary Lag m=2 Controller (enforces >= 2 fresh confirming iterations before STOPC!)
// =========================================================================================================
struct XnlStationaryLagState {
  int32_t lag_stride = 1;            // 1 = every iter (default), 2 = stationary lag
  int32_t min_fresh_confirm = 2;     // ADR-0008: >= 2 fresh confirming iters before STOPC
  int32_t iter = 0;
  int32_t fresh_confirm_streak = 0;
  int32_t fresh_evals = 0;
  int32_t reused_evals = 0;
  bool last_was_fresh = false;
};

SWG_FN bool xnl_lag_begin_iter(XnlStationaryLagState* st, bool near_stopc, uint32_t* events) {
  if (!st) return true;
  ++st->iter;
  const bool need_fresh = (st->lag_stride <= 1) || (st->iter == 1) ||
                          (((st->iter - 1) % st->lag_stride) == 0) || near_stopc ||
                          (st->fresh_confirm_streak > 0);
  st->last_was_fresh = need_fresh;
  if (need_fresh) {
    ++st->fresh_evals;
  } else {
    ++st->reused_evals;
    if (events) *events |= kXnlCrownFastLagReused;
  }
  return need_fresh;
}

SWG_FN bool xnl_lag_check_stopc(XnlStationaryLagState* st, bool stopc_met) {
  if (!st) return stopc_met;
  if (!stopc_met) {
    st->fresh_confirm_streak = 0;
    return false;
  }
  if (st->last_was_fresh) {
    ++st->fresh_confirm_streak;
  } else {
    // Reached STOPC on a lagged step -> MUST force >= min_fresh_confirm fresh confirming iters!
    st->fresh_confirm_streak = 0;
    return false;
  }
  return (st->fresh_confirm_streak >= st->min_fresh_confirm);
}

// =========================================================================================================
// 5. Host-Side Plan Builders & Conservation Reporter (host-only structs; never called from device code)
// =========================================================================================================

inline XnlConsTriplet xnl_compute_cons_sig_host(const XnlSpectralView& sp, const real* xnl_xnl_layout,
                                                bool use_q_chkcons_weight) {
  double sa = 0.0, aa = 0.0, se = 0.0, ae = 0.0, sx = 0.0, ax = 0.0, sy = 0.0, ay = 0.0, am = 0.0;
  for (int32_t ik = 0; ik < sp.nkq; ++ik) {
    // SWAN Q_CHKCONS (mod_xnl4v5.ftn90:1762): qq = q_delta * q_dk(ik)
    // Physical (sigma, theta) integral: qq = q_delta * q_dsig(ik)
    const double dw = use_q_chkcons_weight ? static_cast<double>(sp.q_dk[ik]) : static_cast<double>(sp.q_dsig[ik]);
    const double qq = static_cast<double>(sp.q_delta) * dw;
    const double sig = static_cast<double>(sp.q_sig[ik]);
    const double kk = static_cast<double>(sp.q_k[ik]);
    for (int32_t ia = 0; ia < sp.naq; ++ia) {
      const double s = static_cast<double>(xnl_xnl_layout[static_cast<size_t>(ia * sp.nkq + ik)]);
      const double ca = std::cos(static_cast<double>(sp.q_a[ia]));
      const double sn = std::sin(static_cast<double>(sp.q_a[ia]));
      sa += s * qq;
      aa += std::fabs(s) * qq;
      se += s * sig * qq;
      ae += std::fabs(s) * sig * qq;
      sx += s * kk * ca * qq;
      ax += std::fabs(s * kk * ca) * qq;
      sy += s * kk * sn * qq;
      ay += std::fabs(s * kk * sn) * qq;
      am += std::fabs(s) * kk * qq;
    }
  }
  XnlConsTriplet r{};
  r.action_rel = static_cast<real>(aa > 0.0 ? std::fabs(sa) / aa : 0.0);
  r.energy_rel = static_cast<real>(ae > 0.0 ? std::fabs(se) / ae : 0.0);
  r.px_rel = static_cast<real>(ax > 0.0 ? std::fabs(sx) / ax : 0.0);
  r.py_rel = static_cast<real>(ay > 0.0 ? std::fabs(sy) / ay : 0.0);
  r.pvec_rel = static_cast<real>(am > 0.0 ? std::hypot(sx, sy) / am : 0.0);
  return r;
}

inline XnlConservationReport xnl_compute_conservation_report(const XnlSpectralView& sp,
                                                             const real* xnl_pretail_xnl,
                                                             const real* xnl_posttail_xnl) {
  XnlConservationReport rep{};
  if (xnl_pretail_xnl) {
    rep.pretail_phys = xnl_compute_cons_sig_host(sp, xnl_pretail_xnl, false);
    rep.q_chkcons = xnl_compute_cons_sig_host(sp, xnl_pretail_xnl, true);
  }
  if (xnl_posttail_xnl) {
    rep.posttail_phys = xnl_compute_cons_sig_host(sp, xnl_posttail_xnl, false);
  }
  return rep;
}

inline uint64_t xnl_fnv1a_u64(const void* data, size_t len, uint64_t seed = 14695981039346656037ULL) {
  const auto* p = static_cast<const uint8_t*>(data);
  uint64_t h = seed;
  for (size_t i = 0; i < len; ++i) {
    h ^= static_cast<uint64_t>(p[i]);
    h *= 1099511628211ULL;
  }
  return h;
}

// Owning host F1 Deep Collapsed Plan (~39 canonical classes, ~760 XnlRec48 records, ~36 KB).
struct XnlFastDeepPlanHost {
  XnlConfig cfg{};
  XnlSpectralHost sp;
  int32_t ik_ref = 1;
  int32_t isig_tail = 0;
  int32_t max_dk = 0;
  int32_t max_amem = 0;
  uint64_t plan_hash = 0;

  std::vector<XnlClassDesc> classes;
  std::vector<XnlRec48> records;
  std::vector<int16_t> class_lookup;
  std::vector<real> lam75;
  std::vector<real> tail_scale;

  XnlPlanStatus build(const XnlConfig& cfg_in, int32_t nkq, int32_t naq, real sigma0, real sigma_last,
                      const XnlFastKnobs& knobs = xnl_fast_default_knobs()) {
    using namespace math::detail;
    if (cfg_in.iq_search != 0) return XnlPlanStatus::kRefusedSearchGrid;
    if (!xnl_crown_strict_admissible(cfg_in) || cfg_in.iq_disp != 1) return XnlPlanStatus::kInvalidConfig;
    if (nkq <= 0 || naq <= 0 || nkq > 120 || naq > 255) return XnlPlanStatus::kIndexWidthOverflow;

    cfg = cfg_in;
    if (knobs.enable_f3_lump_quadrature && knobs.lump_nodes > 0) {
      cfg.iq_lump = knobs.lump_nodes;
    } else {
      cfg.iq_lump = 0;
    }

    if (!sp.build(cfg, nkq, naq, sigma0, sigma_last, cfg.q_maxdepth)) {
      return XnlPlanStatus::kInvalidConfig;
    }
    const XnlSpectralView& sv = sp.view;

    isig_tail = 0;
    const real sig_tail = mul_f(cfg.ff_tail, sv.q_sig[nkq - 1]);
    for (int32_t i = 0; i < nkq; ++i) {
      if (sv.q_sig[i] < sig_tail) isig_tail = i;
    }

    ik_ref = (nkq >= 2) ? (nkq / 2) : 1;
    const real k_ref = sv.q_k[ik_ref - 1];
    const real lkf = math::strict::logf(sv.q_kfac);
    const real qk_m1 = sub_f(sv.qk_tail, real(1.0f));

    lam75.resize(static_cast<size_t>(nkq));
    tail_scale.resize(static_cast<size_t>(nkq));
    for (int32_t i = 0; i < nkq; ++i) {
      lam75[static_cast<size_t>(i)] = math::strict::powf(div_f(sv.q_k[i], k_ref), real(7.5f));
      tail_scale[static_cast<size_t>(i)] = math::strict::powf(div_f(sv.q_k[i], sv.q_k[nkq - 1]), qk_m1);
    }

    max_dk = 0;
    for (int32_t dk = 0; dk < nkq; ++dk) {
      if (math::strict::powf(sv.q_kfac, static_cast<real>(dk)) <= mul_f(cfg.qf_krat, real(1.001f))) {
        max_dk = dk;
      }
    }
    max_amem = sv.iamax;
    class_lookup.assign(static_cast<size_t>((max_dk + 1) * max_amem), static_cast<int16_t>(-1));
    classes.clear();
    records.clear();

    tab_detail::LocusWork lw(cfg.mlocus);
    const real a1_rad = mul_f(sv.q_ad[sv.iaref - 1], cfg.dera);
    const real k1x = mul_f(k_ref, std::cos(a1_rad));
    const real k1y = mul_f(k_ref, math::strict::sinf(a1_rad));

    for (int32_t dk = 0; dk <= max_dk; ++dk) {
      const real kk3 = mul_f(k_ref, math::strict::powf(sv.q_kfac, static_cast<real>(dk)));
      for (int32_t iaq3 = sv.iag1; iaq3 <= sv.iag2; ++iaq3) {
        if (dk == 0 && iaq3 == sv.iag1) continue;
        const real a_dif = fast_detail::fabs_f(sub_f(sv.q_ad[iaq3 - 1], sv.q_ad[sv.iaref - 1]));
        if (a_dif > add_f(cfg.qf_dmax, real(0.01f))) continue;

        const real a3_rad = mul_f(sv.q_ad[iaq3 - 1], cfg.dera);
        const real k3x = mul_f(kk3, std::cos(a3_rad));
        const real k3y = mul_f(kk3, math::strict::sinf(a3_rad));

        if (!tab_detail::xnl_q_cmplocus<false>(cfg, lw, cfg.q_maxdepth, k1x, k1y, k3x, k3y)) {
          return XnlPlanStatus::kRuntimeError;
        }
        if (!tab_detail::xnl_q_modify(cfg, lw, k1x, k1y, k3x, k3y)) {
          return XnlPlanStatus::kRuntimeError;
        }

        XnlClassDesc cd{};
        cd.ik1 = static_cast<uint16_t>(ik_ref);
        cd.ik3 = static_cast<uint16_t>(dk);
        cd.s_delta_a = static_cast<int16_t>(iaq3 - sv.iaref);
        cd.itrans = 1u;
        cd.rec_offset = static_cast<uint32_t>(records.size());
        cd.z_sum_abs = real(0.0f);

        int32_t nz = 0;
        for (int32_t il = 0; il < lw.nlocus; ++il) {
          const real zz = div_f(mul_f(mul_f(lw.cple_mod[il], lw.ds_mod[il]), lw.sym_mod[il]), lw.jac_mod[il]);
          if (cfg.iq_compact == 1 && fast_detail::fabs_f(zz) <= real(1.0e-15f)) continue;

          auto pack_leg = [&](real km, real ka, uint8_t& ik_enc, uint8_t& ia_out,
                              real& w1, real& w2, real& w3, real& w4, real& t_base) -> bool {
            const real wa_f = add_f(div_f(sub_f(ka, sv.q_ang1), sv.q_deltad), real(1.0f));
            const int32_t ia_raw = static_cast<int32_t>(std::floor(wa_f));
            const real wa = sub_f(wa_f, static_cast<real>(ia_raw));
            ia_out = static_cast<uint8_t>(fast_detail::wrap_dir_1b(ia_raw, naq));

            if (km <= real(1.0e-20f)) {
              ik_enc = 0u;  // sentinel: always below k_min
              w1 = w2 = w3 = w4 = real(0.0f);
              t_base = real(0.0f);
              return true;
            }
            const real ratio = div_f(km, k_ref);
            const real f_rel = div_f(math::strict::logf(ratio), lkf);
            const int32_t r_int = static_cast<int32_t>(std::floor(f_rel));
            const int32_t enc = r_int + kXnlFastRelIkBias;
            if (enc <= 0 || enc > 255) {
              if (enc <= 0) {
                ik_enc = 0u;
                w1 = w2 = w3 = w4 = real(0.0f);
                t_base = real(0.0f);
                return true;
              }
              return false;
            }
            const real frac = sub_f(f_rel, static_cast<real>(r_int));
            const real wk = div_f(sub_f(math::strict::powf(sv.q_kfac, frac), real(1.0f)),
                                  sub_f(sv.q_kfac, real(1.0f)));
            ik_enc = static_cast<uint8_t>(enc);
            w1 = mul_f(sub_f(real(1.0f), wk), sub_f(real(1.0f), wa));
            w2 = mul_f(wk, sub_f(real(1.0f), wa));
            w3 = mul_f(sub_f(real(1.0f), wk), wa);
            w4 = mul_f(wk, wa);
            t_base = math::strict::powf(ratio, qk_m1);
            return true;
          };

          XnlRec48 r{};
          if (!pack_leg(lw.k2m_mod[il], lw.k2a_mod[il], r.ik2, r.ia2, r.w1k2, r.w2k2, r.w3k2, r.w4k2, r.t2)) {
            return XnlPlanStatus::kIndexWidthOverflow;
          }
          if (!pack_leg(lw.k4m_mod[il], lw.k4a_mod[il], r.ik4, r.ia4, r.w1k4, r.w2k4, r.w3k4, r.w4k4, r.t4)) {
            return XnlPlanStatus::kIndexWidthOverflow;
          }
          r.zz = zz;
          records.push_back(r);
          cd.z_sum_abs = add_f(cd.z_sum_abs, fast_detail::fabs_f(zz));
          ++nz;
        }
        cd.nloc = static_cast<uint8_t>(nz);
        const int32_t amem = iaq3 - sv.iaref + 1;
        class_lookup[static_cast<size_t>(dk * max_amem + (amem - 1))] = static_cast<int16_t>(classes.size());
        classes.push_back(cd);
      }
    }

    plan_hash = xnl_fnv1a_u64(records.data(), records.size() * sizeof(XnlRec48));
    return XnlPlanStatus::kOk;
  }

  XnlFastDeepPlanView view() const {
    XnlFastDeepPlanView v{};
    v.cfg = cfg;
    v.base_spec = sp.view;
    v.nkq = sp.view.nkq;
    v.naq = sp.view.naq;
    v.ik_ref = ik_ref;
    v.isig_tail = isig_tail;
    v.max_dk = max_dk;
    v.max_amem = max_amem;
    v.n_classes = static_cast<int32_t>(classes.size());
    v.n_records = static_cast<int32_t>(records.size());
    v.plan_hash = plan_hash;
    v.classes = classes.data();
    v.records = records.data();
    v.class_lookup = class_lookup.data();
    v.lam75 = lam75.data();
    v.tail_scale = tail_scale.data();
    return v;
  }
};

// Owning host F4 Froude-Shifted Finite-Depth Ladder (M=16 masters covering [0.5 m, 500 m], ZERO bathy rebuilds!).
struct XnlFastFroudePlanHost {
  XnlConfig cfg{};
  XnlSpectralHost base_sp;
  int32_t n_masters = 16;
  int32_t isig_tail = 0;
  int32_t s_min = 0;
  int32_t s_max = 0;
  int32_t n_ext = 0;
  int32_t max_dk = 0;
  int32_t max_amem = 0;
  real depth_min = real(0.5f);
  real depth_max = real(500.0f);
  real h_base = real(10.0f);
  real log_r2_inv = real(1.0f);
  real peak_k_exp = real(8.0f);
  real ref_depths[16] = {};
  uint64_t plan_hash = 0;
  uint64_t build_count = 0;

  std::vector<XnlDepthTableMeta> tables;
  std::vector<XnlClassDesc> classes;
  std::vector<XnlRec48> records;
  std::vector<real> k_ext_flat;
  std::vector<int32_t> class_lookup;
  std::vector<real> shift_r_m15;
  std::vector<real> shift_r_m2;
  std::vector<real> shift_r_p2;
  std::vector<real> inv_kmax_m_pow;

  XnlPlanStatus build(const XnlConfig& cfg_in, int32_t nkq, int32_t naq, real sigma0, real sigma_last,
                      int32_t masters_m = 16, real d_min = real(0.5f), real d_max = real(500.0f),
                      real h_base_in = real(10.0f), const XnlFastKnobs& knobs = xnl_fast_default_knobs()) {
    using namespace math::detail;
    if (cfg_in.iq_search != 0) return XnlPlanStatus::kRefusedSearchGrid;
    if (!xnl_crown_strict_admissible(cfg_in) || cfg_in.iq_disp != 2) return XnlPlanStatus::kInvalidConfig;
    if (masters_m < 1 || masters_m > 16 || nkq <= 0 || naq <= 0 || naq > 255) {
      return XnlPlanStatus::kInvalidConfig;
    }

    cfg = cfg_in;
    if (knobs.enable_f3_lump_quadrature && knobs.lump_nodes > 0) {
      cfg.iq_lump = knobs.lump_nodes;
    } else {
      cfg.iq_lump = 0;
    }

    n_masters = masters_m;
    depth_min = d_min;
    depth_max = d_max;
    h_base = h_base_in;

    if (!base_sp.build(cfg, nkq, naq, sigma0, sigma_last, h_base)) {
      return XnlPlanStatus::kInvalidConfig;
    }
    const XnlSpectralView& bsv = base_sp.view;
    const real r = bsv.q_ffac;
    const double log_r2 = 2.0 * std::log(static_cast<double>(r));
    log_r2_inv = static_cast<real>(1.0 / log_r2);

    isig_tail = 0;
    const real sig_tail = mul_f(cfg.ff_tail, bsv.q_sig[nkq - 1]);
    for (int32_t i = 0; i < nkq; ++i) {
      if (bsv.q_sig[i] < sig_tail) isig_tail = i;
    }

    s_min = static_cast<int32_t>(std::floor(std::log(static_cast<double>(depth_min) * 0.9 / static_cast<double>(h_base)) / log_r2));
    s_max = static_cast<int32_t>(std::ceil(std::log(static_cast<double>(depth_max) * 1.1 / static_cast<double>(h_base)) / log_r2));
    n_ext = nkq + (s_max - s_min);
    if (n_ext > 255) return XnlPlanStatus::kIndexWidthOverflow;

    const int32_t n_shifts = s_max - s_min + 1;
    shift_r_m15.resize(static_cast<size_t>(n_shifts));
    shift_r_m2.resize(static_cast<size_t>(n_shifts));
    shift_r_p2.resize(static_cast<size_t>(n_shifts));
    for (int32_t si = 0; si < n_shifts; ++si) {
      const int32_t s = s_min + si;
      shift_r_m15[static_cast<size_t>(si)] = static_cast<real>(std::pow(static_cast<double>(r), -15.0 * static_cast<double>(s)));
      shift_r_m2[static_cast<size_t>(si)] = static_cast<real>(std::pow(static_cast<double>(r), -2.0 * static_cast<double>(s)));
      shift_r_p2[static_cast<size_t>(si)] = static_cast<real>(std::pow(static_cast<double>(r), +2.0 * static_cast<double>(s)));
    }

    const real sig_ext_0 = mul_f(bsv.q_sig[0], math::strict::powf(r, static_cast<real>(s_min)));
    const real sig_ext_last = mul_f(bsv.q_sig[nkq - 1], math::strict::powf(r, static_cast<real>(s_max)));
    const real qk_m1 = sub_f(bsv.qk_tail, real(1.0f));
    const real krat_build = mul_f(cfg.qf_krat, real(1.03f));  // 3% margin for depth quantization

    // Pass 1: build extended spectral grids & find uniform max_dk and active max_amem across all masters
    std::vector<XnlSpectralHost> sp_ext(static_cast<size_t>(n_masters));
    max_dk = 0;
    max_amem = 1;
    for (int32_t iaq3 = bsv.iag1; iaq3 <= bsv.iag2; ++iaq3) {
      const real a_dif = fast_detail::fabs_f(sub_f(bsv.q_ad[iaq3 - 1], bsv.q_ad[bsv.iaref - 1]));
      if (a_dif <= add_f(cfg.qf_dmax, real(0.01f))) {
        const int32_t am = iaq3 - bsv.iaref + 1;
        if (am > max_amem) max_amem = am;
      }
    }
    k_ext_flat.resize(static_cast<size_t>(n_masters * n_ext));
    inv_kmax_m_pow.resize(static_cast<size_t>(n_masters * n_shifts));

    for (int32_t m = 0; m < n_masters; ++m) {
      ref_depths[m] = static_cast<real>(static_cast<double>(h_base) *
                                        std::pow(static_cast<double>(r), 2.0 * static_cast<double>(m) /
                                                                             static_cast<double>(n_masters)));
      if (!sp_ext[static_cast<size_t>(m)].build(cfg, n_ext, naq, sig_ext_0, sig_ext_last, ref_depths[m])) {
        return XnlPlanStatus::kRuntimeError;
      }
      const XnlSpectralView& spm = sp_ext[static_cast<size_t>(m)].view;
      for (int32_t j = 0; j < n_ext; ++j) {
        k_ext_flat[static_cast<size_t>(m * n_ext + j)] = spm.q_k[j];
      }
      for (int32_t si = 0; si < n_shifts; ++si) {
        const real kmax_m = spm.q_k[nkq - 1 + si];
        inv_kmax_m_pow[static_cast<size_t>(m * n_shifts + si)] = math::strict::powf(kmax_m, -qk_m1);
      }
      for (int32_t j1 = 1; j1 <= n_ext; ++j1) {
        for (int32_t j3 = j1; j3 <= n_ext; ++j3) {
          if (div_f(spm.q_k[j3 - 1], spm.q_k[j1 - 1]) <= krat_build) {
            if (j3 - j1 > max_dk) max_dk = j3 - j1;
          } else {
            break;
          }
        }
      }
    }

    tables.clear();
    tables.resize(static_cast<size_t>(n_masters));
    classes.clear();
    records.clear();
    const size_t per_master_lkp = static_cast<size_t>(n_ext) * static_cast<size_t>(max_dk + 1) * static_cast<size_t>(max_amem);
    class_lookup.assign(static_cast<size_t>(n_masters) * per_master_lkp, -1);

    // Pass 2: build each master table (parallelizable across masters, deterministic flat concatenation)
    tab_detail::LocusWork lw(cfg.mlocus);
    for (int32_t m = 0; m < n_masters; ++m) {
      const XnlSpectralView& spm = sp_ext[static_cast<size_t>(m)].view;
      XnlDepthTableMeta& tm = tables[static_cast<size_t>(m)];
      tm.bq_key = m;
      tm.s_depth = ref_depths[m];
      tm.first_raw_depth = ref_depths[m];
      tm.rec_base = static_cast<uint32_t>(records.size());
      tm.class_base = static_cast<uint32_t>(classes.size());
      tm.ring_base = 0u;

      const real a1_rad = mul_f(spm.q_ad[spm.iaref - 1], cfg.dera);
      for (int32_t j1 = 1; j1 <= n_ext; ++j1) {
        const real kk1 = spm.q_k[j1 - 1];
        const real k1x = mul_f(kk1, std::cos(a1_rad));
        const real k1y = mul_f(kk1, math::strict::sinf(a1_rad));

        const int32_t j3_hi = (j1 + max_dk < n_ext) ? (j1 + max_dk) : n_ext;
        for (int32_t j3 = j1; j3 <= j3_hi; ++j3) {
          const real kk3 = spm.q_k[j3 - 1];
          if (div_f(kk3, kk1) > krat_build) break;

          for (int32_t iaq3 = spm.iag1; iaq3 <= spm.iag2; ++iaq3) {
            if (j3 == j1 && iaq3 == spm.iag1) continue;
            const real a_dif = fast_detail::fabs_f(sub_f(spm.q_ad[iaq3 - 1], spm.q_ad[spm.iaref - 1]));
            if (a_dif > add_f(cfg.qf_dmax, real(0.01f))) continue;

            const real a3_rad = mul_f(spm.q_ad[iaq3 - 1], cfg.dera);
            const real k3x = mul_f(kk3, std::cos(a3_rad));
            const real k3y = mul_f(kk3, math::strict::sinf(a3_rad));

            if (!tab_detail::xnl_q_cmplocus<false>(cfg, lw, ref_depths[m], k1x, k1y, k3x, k3y)) {
              return XnlPlanStatus::kRuntimeError;
            }
            if (!tab_detail::xnl_q_modify(cfg, lw, k1x, k1y, k3x, k3y)) {
              return XnlPlanStatus::kRuntimeError;
            }

            XnlClassDesc cd{};
            cd.ik1 = static_cast<uint16_t>(j1);
            cd.ik3 = static_cast<uint16_t>(j3);
            cd.s_delta_a = static_cast<int16_t>(iaq3 - spm.iaref);
            cd.itrans = 1u;
            cd.rec_offset = static_cast<uint32_t>(records.size());
            cd.z_sum_abs = real(0.0f);

            int32_t nz = 0;
            for (int32_t il = 0; il < lw.nlocus; ++il) {
              const real zz = div_f(mul_f(mul_f(lw.cple_mod[il], lw.ds_mod[il]), lw.sym_mod[il]), lw.jac_mod[il]);
              if (cfg.iq_compact == 1 && fast_detail::fabs_f(zz) <= real(1.0e-15f)) continue;

              auto pack_m = [&](real km, real ka, uint8_t& ik_m, uint8_t& ia_out,
                                real& w1, real& w2, real& w3, real& w4, real& tkp) {
                const real wa_f = add_f(div_f(sub_f(ka, spm.q_ang1), spm.q_deltad), real(1.0f));
                const int32_t ia_raw = static_cast<int32_t>(std::floor(wa_f));
                const real wa = sub_f(wa_f, static_cast<real>(ia_raw));
                ia_out = static_cast<uint8_t>(fast_detail::wrap_dir_1b(ia_raw, naq));

                if (km <= spm.q_k[0]) {
                  ik_m = 0u;
                  w1 = w2 = w3 = w4 = real(0.0f);
                  tkp = real(0.0f);
                  return;
                }
                tkp = math::strict::powf(km, qk_m1);
                if (km >= spm.q_k[n_ext - 1]) {
                  ik_m = static_cast<uint8_t>(n_ext);
                  w1 = sub_f(real(1.0f), wa);
                  w2 = real(0.0f);
                  w3 = wa;
                  w4 = real(0.0f);
                  return;
                }
                int32_t jpos = 1;
                while (jpos <= n_ext && km > spm.q_k[jpos - 1]) ++jpos;
                const real dk_seg = sub_f(spm.q_k[jpos - 1], spm.q_k[jpos - 2]);
                const real wk = div_f(sub_f(km, spm.q_k[jpos - 2]), dk_seg);
                ik_m = static_cast<uint8_t>(jpos - 1);
                w1 = mul_f(sub_f(real(1.0f), wk), sub_f(real(1.0f), wa));
                w2 = mul_f(wk, sub_f(real(1.0f), wa));
                w3 = mul_f(sub_f(real(1.0f), wk), wa);
                w4 = mul_f(wk, wa);
              };

              XnlRec48 rec{};
              pack_m(lw.k2m_mod[il], lw.k2a_mod[il], rec.ik2, rec.ia2, rec.w1k2, rec.w2k2, rec.w3k2, rec.w4k2, rec.t2);
              pack_m(lw.k4m_mod[il], lw.k4a_mod[il], rec.ik4, rec.ia4, rec.w1k4, rec.w2k4, rec.w3k4, rec.w4k4, rec.t4);
              rec.zz = zz;
              records.push_back(rec);
              cd.z_sum_abs = add_f(cd.z_sum_abs, fast_detail::fabs_f(zz));
              ++nz;
            }
            cd.nloc = static_cast<uint8_t>(nz);
            const int32_t amem = iaq3 - spm.iaref + 1;
            const size_t lidx = static_cast<size_t>(m) * per_master_lkp +
                                static_cast<size_t>(((j1 - 1) * (max_dk + 1) + (j3 - j1)) * max_amem + (amem - 1));
            class_lookup[lidx] = static_cast<int32_t>(classes.size());
            classes.push_back(cd);
          }
        }
      }
      tm.n_records = static_cast<int32_t>(records.size() - tm.rec_base);
      tm.n_classes = static_cast<int32_t>(classes.size() - tm.class_base);
      tm.n_rings = 0;
    }

    plan_hash = xnl_fnv1a_u64(records.data(), records.size() * sizeof(XnlRec48));
    ++build_count;
    return XnlPlanStatus::kOk;
  }

  XnlFastFroudePlanView view() const {
    XnlFastFroudePlanView v{};
    v.ladder.n_masters = n_masters;
    v.ladder.freq_ratio = base_sp.view.q_ffac;
    v.ladder.depth_min = depth_min;
    v.ladder.depth_max = depth_max;
    for (int32_t m = 0; m < 16; ++m) v.ladder.ref_depths[m] = ref_depths[m];
    v.ladder.master_plan.cfg = cfg;
    v.ladder.master_plan.mode = XnlMode::kFast;
    v.ladder.master_plan.nkq = base_sp.view.nkq;
    v.ladder.master_plan.naq = base_sp.view.naq;
    v.ladder.master_plan.isig_tail = isig_tail;
    v.ladder.master_plan.n_tables = n_masters;
    v.ladder.master_plan.plan_hash = plan_hash;
    v.ladder.master_plan.base_spec = base_sp.view;
    v.ladder.master_plan.tables = tables.data();
    v.ladder.master_plan.classes = classes.data();
    v.ladder.master_plan.records = records.data();

    v.nkq = base_sp.view.nkq;
    v.naq = base_sp.view.naq;
    v.isig_tail = isig_tail;
    v.s_min = s_min;
    v.s_max = s_max;
    v.n_ext = n_ext;
    v.max_dk = max_dk;
    v.max_amem = max_amem;
    v.h_base = h_base;
    v.log_r2_inv = log_r2_inv;
    v.peak_k_exp = peak_k_exp;
    v.build_count = build_count;
    v.k_ext_flat = k_ext_flat.data();
    v.class_lookup = class_lookup.data();
    v.shift_r_m15 = shift_r_m15.data();
    v.shift_r_m2 = shift_r_m2.data();
    v.shift_r_p2 = shift_r_p2.data();
    v.inv_kmax_m_pow = inv_kmax_m_pow.data();
    return v;
  }
};

}  // namespace xnl
}  // namespace phys
}  // namespace swg
