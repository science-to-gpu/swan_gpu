// Host-side active-only XnlRec48 OpenMP plan builder & RAII host/device container for ADR-0008 Mode-1 Strict
// 2-Ring SMEM zero-global-scratch WRT engine (IQUAD = 51, 52, 53).
//
// Authority:
//   docs/adr/ADR-0008-exact-xnl-wrt-gpu.md
//   docs/consortium/XNL_WRT_RESOLUTION.md
//   src/phys/xnl/xnl_plan_contract.h (frozen manager contract)
//
// Provenance:
//   SWAN 41.51 mod_xnl4v5.ftn90:459-839    xnl_init (serial grid-order depth scan & first-raw-depth key lock)
//   SWAN 41.51 mod_xnl4v5.ftn90:1062-1187  q_addtail (isig_tail reference & dead-tail threshold)
//   SWAN 41.51 mod_xnl4v5.ftn90:2381-2600  q_ctrgrid (quantized bq_key, s_depth, abs(z_depth-s_depth)<=0.09)
//   SWAN 41.51 mod_xnl4v5.ftn90:3028-3508  q_getlocus (6-case symmetry & ibeta rotation table)
//   SWAN 41.51 mod_xnl4v5.ftn90:4217-4634  q_makegrid (verbatim bilinear weights, zz, t2, t4 compaction)
//   SWAN 41.51 mod_xnl4v5.ftn90:7586-7617  q_xnl4v4 (a_dif / k_rat static reachability bounds)
//
// Host-only header (never compiled into __CUDA_ARCH__ device code). Zero in-loop allocation:
// XnlRingPlan uploads all resident tables in ONE contiguous 16-byte-aligned device slab after checking
// the pre-solve VRAM budget fail-closed.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(_OPENMP)
#include <omp.h>
#endif

#if defined(__CUDACC__) || defined(SWG_HAVE_CUDA)
#include <cuda_runtime.h>
#endif

#include "math/bits.h"
#include "math/strict.h"
#include "phys/xnl/xnl_eval.h"
#include "phys/xnl/xnl_plan_contract.h"
#include "phys/xnl/xnl_tables.h"
#include "phys/xnl/xnl_types.h"

namespace swg {
namespace phys {
namespace xnl {

namespace plan_detail {

// Count logical CPUs listed in SWG_CPUS (e.g. "0,1,6,7" or "0-3,6-9") so OpenMP never exceeds lane CPU quota.
inline int32_t parse_cpu_list_count(const char* s) {
  if (!s || !*s) return 0;
  int32_t count = 0;
  const char* p = s;
  while (*p) {
    while (*p == ' ' || *p == ',' || *p == '\t') ++p;
    if (!*p) break;
    char* end1 = nullptr;
    const long a = std::strtol(p, &end1, 10);
    if (end1 == p) break;
    p = end1;
    if (*p == '-') {
      ++p;
      char* end2 = nullptr;
      const long b = std::strtol(p, &end2, 10);
      if (end2 == p) break;
      p = end2;
      if (b >= a) count += static_cast<int32_t>(b - a + 1);
    } else {
      ++count;
    }
  }
  return count;
}

inline int32_t resolve_omp_threads(int32_t requested) {
#if defined(_OPENMP)
  int32_t n = requested > 0 ? requested : omp_get_max_threads();
  const int32_t swg_lim = parse_cpu_list_count(std::getenv("SWG_CPUS"));
  if (swg_lim > 0 && n > swg_lim) n = swg_lim;
  const char* omp_env = std::getenv("OMP_NUM_THREADS");
  if (omp_env && *omp_env) {
    const int32_t env_n = static_cast<int32_t>(std::strtol(omp_env, nullptr, 10));
    if (env_n > 0 && env_n < n) n = env_n;
  }
  return n > 0 ? n : 1;
#else
  (void)requested;
  return 1;
#endif
}

inline uint64_t fnv1a_bytes(uint64_t h, const void* data, size_t n) {
  const auto* p = static_cast<const uint8_t*>(data);
  for (size_t i = 0; i < n; ++i) {
    h ^= static_cast<uint64_t>(p[i]);
    h *= 1099511628211ULL;
  }
  return h;
}

template <class T>
inline uint64_t fnv1a_val(uint64_t h, const T& v) {
  return fnv1a_bytes(h, &v, sizeof(T));
}

inline uint64_t fnv1a_f32(uint64_t h, real v) {
  const uint32_t bits = math::detail::f32_to_u32(v);
  return fnv1a_val(h, bits);
}

inline size_t align_up_16(size_t b) { return (b + 15u) & ~size_t(15u); }

// Wrap signed Fortran 1-based direction index into [1, naq] for uint8_t XnlRec48 storage (iq_grid == 3).
inline uint8_t wrap_ia_1_to_naq(int32_t ia, int32_t naq) {
  int32_t m = (ia - 1) % naq;
  if (m < 0) m += naq;
  return static_cast<uint8_t>(m + 1);
}

// Compute 1-based isig_tail matching SWAN 41.51 mod_xnl4v5.ftn90:1151-1154 (q_addtail).
inline int32_t compute_isig_tail_1based(const real* q_sig, int32_t nkq, real ff_tail) {
  using namespace math::detail;
  const real sig_tail = mul_f(ff_tail, q_sig[nkq - 1]);
  int32_t isig_tail = 1;  // 1-based fallback matches xnl_eval.h 0-based default 0
  for (int32_t ik = 1; ik <= nkq; ++ik) {
    if (q_sig[ik - 1] < sig_tail) isig_tail = ik;
  }
  return isig_tail;
}

// Exact static reachability test for angular offset iadif (0..naq/2) across all ia1 in 1..naq.
// Checking all ia1 avoids any 1-ULP FP32 edge miss when 360/naq is not an exact integer.
inline bool iadif_reachable(const real* q_ad, int32_t naq, int32_t iadif, real qf_dmax) {
  using namespace math::detail;
  for (int32_t ia1 = 1; ia1 <= naq; ++ia1) {
    for (int32_t sgn = -1; sgn <= 1; sgn += 2) {
      int32_t ia3 = ((ia1 - 1 + sgn * iadif) % naq + naq) % naq + 1;
      const real a_dif = sub_f(
          real(180.0f),
          eval_detail::abs_f(sub_f(real(180.0f), eval_detail::abs_f(sub_f(q_ad[ia1 - 1], q_ad[ia3 - 1])))));
      if (!(a_dif > qf_dmax)) return true;
      if (iadif == 0) break;
    }
  }
  return false;
}

// Build verbatim XnlRec48 locus records for one canonical slot (ik1, ik3, iaq3 = iaref + iadif).
// Exact SWAN 41.51 mod_xnl4v5.ftn90:4377-4550 q_makegrid arithmetic and compaction.
template <bool kMutants>
inline bool build_canonical_slot(const XnlConfig& cfg, const XnlSpectralView& sp, real s_depth,
                                 int32_t ikq1, int32_t ikq3, int32_t iaq3, tab_detail::LocusWork& lw,
                                 std::vector<XnlRec48>& out_recs, real& z_sum_abs_out) {
  using namespace math::detail;
  out_recs.clear();
  z_sum_abs_out = real(0.0f);

  const int32_t nkq = sp.nkq;
  const int32_t naq = sp.naq;
  const real kk1 = sp.q_k[ikq1 - 1];
  const real a1_rad = mul_f(sp.q_ad[sp.iaref - 1], cfg.dera);
  const real k1x = mul_f(kk1, std::cos(a1_rad));
  const real k1y = mul_f(kk1, math::strict::sinf(a1_rad));

  const real kk3 = sp.q_k[ikq3 - 1];
  const real a3_rad = mul_f(sp.q_ad[iaq3 - 1], cfg.dera);
  const real k3x = mul_f(kk3, std::cos(a3_rad));
  const real k3y = mul_f(kk3, math::strict::sinf(a3_rad));

  if (!tab_detail::xnl_q_cmplocus<kMutants>(cfg, lw, s_depth, k1x, k1y, k3x, k3y)) return false;
  if (!tab_detail::xnl_q_modify(cfg, lw, k1x, k1y, k3x, k3y)) return false;
  tab_detail::xnl_q_weight(cfg, sp, lw);

  out_recs.reserve(static_cast<size_t>(lw.nlocus));
  real z_sum = real(0.0f);

  for (int32_t iloc = 0; iloc < lw.nlocus; ++iloc) {
    int32_t ik2 = static_cast<int32_t>(std::floor(lw.wk_k2[iloc]));
    int32_t ia2 = static_cast<int32_t>(std::floor(lw.wa_k2[iloc]));
    real wk = sub_f(lw.wk_k2[iloc], static_cast<real>(ik2));
    real wa = sub_f(lw.wa_k2[iloc], static_cast<real>(ia2));
    real w1k2 = mul_f(sub_f(real(1.0f), wk), sub_f(real(1.0f), wa));
    real w2k2 = mul_f(wk, sub_f(real(1.0f), wa));
    real w3k2 = mul_f(sub_f(real(1.0f), wk), wa);
    real w4k2 = mul_f(wk, wa);

    int32_t ik4 = static_cast<int32_t>(std::floor(lw.wk_k4[iloc]));
    int32_t ia4 = static_cast<int32_t>(std::floor(lw.wa_k4[iloc]));
    wk = sub_f(lw.wk_k4[iloc], static_cast<real>(ik4));
    wa = sub_f(lw.wa_k4[iloc], static_cast<real>(ia4));
    real w1k4 = mul_f(sub_f(real(1.0f), wk), sub_f(real(1.0f), wa));
    real w2k4 = mul_f(wk, sub_f(real(1.0f), wa));
    real w3k4 = mul_f(sub_f(real(1.0f), wk), wa);
    real w4k4 = mul_f(wk, wa);

    if (cfg.iq_interp == 2) {
      tab_detail::xnl_q_nearest(nkq, ik2, ia2, w1k2, w2k2, w3k2, w4k2);
      tab_detail::xnl_q_nearest(nkq, ik4, ia4, w1k4, w2k4, w3k4, w4k4);
    }

    // mod_xnl4v5.ftn90:4480-4495 (iq_geom == 0 enforced by plan admission)
    if (ik2 == 0) {
      ik2 = 1;
      w1k2 = add_f(w1k2, w2k2);
      w2k2 = real(0.0f);
      w3k2 = add_f(w3k2, w4k2);
      w4k2 = real(0.0f);
    }
    if (ik4 == 0) {
      ik4 = 1;
      w1k4 = add_f(w1k4, w2k4);
      w2k4 = real(0.0f);
      w3k4 = add_f(w3k4, w4k4);
      w4k4 = real(0.0f);
    }

    // mod_xnl4v5.ftn90:4501 left-to-right: ((cple_mod * ds_mod) * sym_mod) / jac_mod
    const real zz = div_f(mul_f(mul_f(lw.cple_mod[iloc], lw.ds_mod[iloc]), lw.sym_mod[iloc]),
                          lw.jac_mod[iloc]);
    if (cfg.iq_compact == 1 && !(eval_detail::abs_f(zz) > real(1.0e-15f))) {
      continue;
    }
    if (ik2 < 0 || ik2 > nkq || ik4 < 0 || ik4 > nkq) return false;

    XnlRec48 rec{};
    rec.ik2 = static_cast<uint8_t>(ik2);
    rec.ia2 = wrap_ia_1_to_naq(ia2, naq);
    rec.ik4 = static_cast<uint8_t>(ik4);
    rec.ia4 = wrap_ia_1_to_naq(ia4, naq);
    rec.w1k2 = w1k2;
    rec.w2k2 = w2k2;
    rec.w3k2 = w3k2;
    rec.w4k2 = w4k2;
    rec.w1k4 = w1k4;
    rec.w2k4 = w2k4;
    rec.w3k4 = w3k4;
    rec.w4k4 = w4k4;
    rec.zz = zz;
    rec.t2 = lw.wt_k2[iloc];
    rec.t4 = lw.wt_k4[iloc];
    out_recs.push_back(rec);

    const real wsum2 = add_f(add_f(eval_detail::abs_f(w1k2), eval_detail::abs_f(w2k2)),
                             add_f(eval_detail::abs_f(w3k2), eval_detail::abs_f(w4k2)));
    const real wsum4 = add_f(add_f(eval_detail::abs_f(w1k4), eval_detail::abs_f(w2k4)),
                             add_f(eval_detail::abs_f(w3k4), eval_detail::abs_f(w4k4)));
    const real wb = eval_detail::max_f(mul_f(wsum2, eval_detail::abs_f(rec.t2)),
                                       mul_f(wsum4, eval_detail::abs_f(rec.t4)));
    z_sum = add_f(z_sum, mul_f(eval_detail::abs_f(zz), wb));
  }

  z_sum_abs_out = z_sum;
  return true;
}

}  // namespace plan_detail

// =========================================================================================================
// 1. Host Owning 2-Ring XNL Plan (active-only XnlRec48, OpenMP parallel, exact SWAN provenance)
// =========================================================================================================
struct XnlRingPlanHost {
  XnlConfig cfg{};
  XnlMode mode = XnlMode::kStrict;
  int32_t nkq = 0;
  int32_t naq = 0;
  int32_t isig_tail = 0;
  int32_t max_ring_classes = 0;
  uint64_t plan_hash = 0;

  XnlSpectralHost base_spec_host{};
  // Exact caller input sigma[0..nkq-1] + angle_delta (= angle[1] - angle[0]) at index nkq.
  // Bound via view().base_spec.q_xk (distinguished cleanly from q_init because sigma[0] > 0 while q_init q_xk[0] == 0)
  // so 3-arg xnl_hoist_launch_2ring(plan, args, stream) reproduces z_cmpcg(sigma) and q_dscale(sigma, angle) bit-for-bit!
  std::vector<real> sigma_in_and_delta;
  std::vector<real> sigma_in;
  std::vector<real> angle_in;

  std::vector<XnlDepthTableMeta> tables;
  std::vector<uint32_t> table_first_raw_depth_bits;
  std::vector<XnlRingDesc> rings;
  std::vector<XnlClassDesc> classes;
  std::vector<XnlRec48> records;
  std::vector<int16_t> ibeta_tab;
  std::vector<uint32_t> row_ring_offset;

  // Fast O(1) depth key lookup tables on host:
  //   - key_to_table: bq_key -> first table index (deep IQUAD=51/52 or single-grid lookup)
  //   - key_and_first_bits_to_table: (bq_key, first_raw_depth_bits) -> exact table index (IQUAD=53 provenance)
  std::unordered_map<int32_t, int32_t> key_to_table;
  std::unordered_map<uint64_t, int32_t> key_and_first_bits_to_table;

  static uint64_t make_key_first_id(int32_t bq_key, uint32_t first_raw_depth_bits) noexcept {
    return (static_cast<uint64_t>(static_cast<uint32_t>(bq_key)) << 32) |
           static_cast<uint64_t>(first_raw_depth_bits);
  }

  // Deterministic full-content provenance hash over ALL config, spectral, metadata, and table arrays.
  uint64_t compute_content_hash() const {
    uint64_t h = 14695981039346656037ULL;
    h = plan_detail::fnv1a_val(h, cfg.iquad);
    h = plan_detail::fnv1a_val(h, cfg.iq_grid);
    h = plan_detail::fnv1a_val(h, cfg.iq_disp);
    h = plan_detail::fnv1a_val(h, cfg.iq_cple);
    h = plan_detail::fnv1a_val(h, cfg.iq_dscale);
    h = plan_detail::fnv1a_val(h, cfg.iq_filt);
    h = plan_detail::fnv1a_val(h, cfg.iq_compact);
    h = plan_detail::fnv1a_val(h, cfg.iq_interp);
    h = plan_detail::fnv1a_val(h, cfg.iq_locus);
    h = plan_detail::fnv1a_val(h, cfg.iq_mod);
    h = plan_detail::fnv1a_val(h, cfg.iq_sym);
    h = plan_detail::fnv1a_val(h, cfg.iq_tail);
    h = plan_detail::fnv1a_val(h, cfg.nlocus0);
    h = plan_detail::fnv1a_val(h, nkq);
    h = plan_detail::fnv1a_val(h, naq);
    h = plan_detail::fnv1a_val(h, isig_tail);
    h = plan_detail::fnv1a_val(h, max_ring_classes);
    h = plan_detail::fnv1a_f32(h, cfg.qf_krat);
    h = plan_detail::fnv1a_f32(h, cfg.qf_dmax);
    h = plan_detail::fnv1a_f32(h, cfg.qf_frac);
    h = plan_detail::fnv1a_f32(h, cfg.ff_tail);
    h = plan_detail::fnv1a_f32(h, cfg.q_dstep);
    h = plan_detail::fnv1a_f32(h, cfg.q_mindepth);
    h = plan_detail::fnv1a_f32(h, cfg.q_maxdepth);
    h = plan_detail::fnv1a_f32(h, cfg.q_grav);
    h = plan_detail::fnv1a_f32(h, cfg.qf_tail);
    for (real v : sigma_in) h = plan_detail::fnv1a_f32(h, v);
    for (real v : angle_in) h = plan_detail::fnv1a_f32(h, v);
    for (real v : sigma_in_and_delta) h = plan_detail::fnv1a_f32(h, v);
    h = plan_detail::fnv1a_val(h, tables.size());
    for (const auto& m : tables) {
      h = plan_detail::fnv1a_val(h, m.bq_key);
      h = plan_detail::fnv1a_f32(h, m.s_depth);
      h = plan_detail::fnv1a_f32(h, m.first_raw_depth);
      h = plan_detail::fnv1a_val(h, m.n_records);
      h = plan_detail::fnv1a_val(h, m.n_classes);
      h = plan_detail::fnv1a_val(h, m.n_rings);
      h = plan_detail::fnv1a_val(h, m.rec_base);
      h = plan_detail::fnv1a_val(h, m.class_base);
      h = plan_detail::fnv1a_val(h, m.ring_base);
    }
    h = plan_detail::fnv1a_val(h, table_first_raw_depth_bits.size());
    if (!table_first_raw_depth_bits.empty()) {
      h = plan_detail::fnv1a_bytes(h, table_first_raw_depth_bits.data(),
                                   table_first_raw_depth_bits.size() * sizeof(uint32_t));
    }
    h = plan_detail::fnv1a_val(h, rings.size());
    for (const auto& r : rings) {
      h = plan_detail::fnv1a_val(h, r.ik1);
      h = plan_detail::fnv1a_val(h, r.ik3);
      h = plan_detail::fnv1a_val(h, r.class_offset);
      h = plan_detail::fnv1a_val(h, r.class_count);
      h = plan_detail::fnv1a_val(h, r.flags);
    }
    h = plan_detail::fnv1a_val(h, classes.size());
    for (const auto& cl : classes) {
      h = plan_detail::fnv1a_val(h, cl.ik1);
      h = plan_detail::fnv1a_val(h, cl.ik3);
      h = plan_detail::fnv1a_val(h, cl.s_delta_a);
      h = plan_detail::fnv1a_val(h, cl.itrans);
      h = plan_detail::fnv1a_val(h, cl.nloc);
      h = plan_detail::fnv1a_val(h, cl.rec_offset);
      h = plan_detail::fnv1a_f32(h, cl.z_sum_abs);
    }
    h = plan_detail::fnv1a_val(h, records.size());
    for (const auto& rec : records) {
      h = plan_detail::fnv1a_val(h, rec.ik2);
      h = plan_detail::fnv1a_val(h, rec.ia2);
      h = plan_detail::fnv1a_val(h, rec.ik4);
      h = plan_detail::fnv1a_val(h, rec.ia4);
      h = plan_detail::fnv1a_f32(h, rec.w1k2);
      h = plan_detail::fnv1a_f32(h, rec.w2k2);
      h = plan_detail::fnv1a_f32(h, rec.w3k2);
      h = plan_detail::fnv1a_f32(h, rec.w4k2);
      h = plan_detail::fnv1a_f32(h, rec.w1k4);
      h = plan_detail::fnv1a_f32(h, rec.w2k4);
      h = plan_detail::fnv1a_f32(h, rec.w3k4);
      h = plan_detail::fnv1a_f32(h, rec.w4k4);
      h = plan_detail::fnv1a_f32(h, rec.zz);
      h = plan_detail::fnv1a_f32(h, rec.t2);
      h = plan_detail::fnv1a_f32(h, rec.t4);
    }
    h = plan_detail::fnv1a_val(h, ibeta_tab.size());
    if (!ibeta_tab.empty()) {
      h = plan_detail::fnv1a_bytes(h, ibeta_tab.data(), ibeta_tab.size() * sizeof(int16_t));
    }
    h = plan_detail::fnv1a_val(h, row_ring_offset.size());
    if (!row_ring_offset.empty()) {
      h = plan_detail::fnv1a_bytes(h, row_ring_offset.data(), row_ring_offset.size() * sizeof(uint32_t));
    }
    return h;
  }

  bool empty() const { return tables.empty(); }

  // Exact device memory footprint in bytes (16-byte aligned sub-buffers in one contiguous slab).
  size_t device_bytes() const {
    if (tables.empty()) return 0u;
    using plan_detail::align_up_16;
    size_t b = 0u;
    // base_spec arrays: q_f, q_df, q_sig, q_dsig, q_k, q_dk, q_kpow, q_cg (8 * nkq)
    //                   q_xk (sigma_in_and_delta: nkq+1), q_sk (nkq+1), q_a (naq), q_ad (naq)
    b += 8u * align_up_16(static_cast<size_t>(nkq) * sizeof(real));
    b += 2u * align_up_16(static_cast<size_t>(nkq + 1) * sizeof(real));
    b += 2u * align_up_16(static_cast<size_t>(naq) * sizeof(real));
    b += align_up_16(tables.size() * sizeof(XnlDepthTableMeta));
    b += align_up_16(rings.size() * sizeof(XnlRingDesc));
    b += align_up_16(classes.size() * sizeof(XnlClassDesc));
    b += align_up_16(records.size() * sizeof(XnlRec48));
    b += align_up_16(ibeta_tab.size() * sizeof(int16_t));
    b += align_up_16(row_ring_offset.size() * sizeof(uint32_t));
    return b;
  }

  // Host POD view (exact frozen XnlRingPlanView ABI; rebinds base_spec pointers so copy/move is 100% safe!).
  XnlRingPlanView view() const {
    XnlRingPlanView v{};
    v.cfg = cfg;
    v.mode = mode;
    v.nkq = nkq;
    v.naq = naq;
    v.isig_tail = isig_tail;
    v.max_ring_classes = max_ring_classes;
    v.n_tables = static_cast<int32_t>(tables.size());
    v.plan_hash = plan_hash;
    v.base_spec = base_spec_host.view;
    v.base_spec.q_f = base_spec_host.q_f.empty() ? nullptr : base_spec_host.q_f.data();
    v.base_spec.q_df = base_spec_host.q_df.empty() ? nullptr : base_spec_host.q_df.data();
    v.base_spec.q_sig = base_spec_host.q_sig.empty() ? nullptr : base_spec_host.q_sig.data();
    v.base_spec.q_dsig = base_spec_host.q_dsig.empty() ? nullptr : base_spec_host.q_dsig.data();
    v.base_spec.q_k = base_spec_host.q_k.empty() ? nullptr : base_spec_host.q_k.data();
    v.base_spec.q_dk = base_spec_host.q_dk.empty() ? nullptr : base_spec_host.q_dk.data();
    v.base_spec.q_kpow = base_spec_host.q_kpow.empty() ? nullptr : base_spec_host.q_kpow.data();
    v.base_spec.q_cg = base_spec_host.q_cg.empty() ? nullptr : base_spec_host.q_cg.data();
    v.base_spec.q_xk = !sigma_in_and_delta.empty()
                           ? sigma_in_and_delta.data()
                           : (base_spec_host.q_xk.empty() ? nullptr : base_spec_host.q_xk.data());
    v.base_spec.q_sk = base_spec_host.q_sk.empty() ? nullptr : base_spec_host.q_sk.data();
    v.base_spec.q_a = base_spec_host.q_a.empty() ? nullptr : base_spec_host.q_a.data();
    v.base_spec.q_ad = base_spec_host.q_ad.empty() ? nullptr : base_spec_host.q_ad.data();
    v.tables = tables.empty() ? nullptr : tables.data();
    v.rings = rings.empty() ? nullptr : rings.data();
    v.classes = classes.empty() ? nullptr : classes.data();
    v.records = records.empty() ? nullptr : records.data();
    v.ibeta_tab = ibeta_tab.empty() ? nullptr : ibeta_tab.data();
    v.row_ring_offset = row_ring_offset.empty() ? nullptr : row_ring_offset.data();
    return v;
  }

  // Exact SWAN 41.51 Q_CTRGRID depth-key lookup (mod_xnl4v5.ftn90:2381-2556).
  // Returns table index in [0, n_tables-1], or -1 if missing/invalid.
  int32_t find_table_index(real depth) const {
    using namespace math::detail;
    if (tables.empty() || !xnl_crown_strict_admissible(cfg)) return -1;
    const real d_eff = (cfg.iquad == 1 || cfg.iquad == 2) ? cfg.q_maxdepth : depth;
    if (d_eff < cfg.q_mindepth) return -1;
    real s_dep_probe = real(0.0f);
    const int32_t key = xnl_quantize_depth(cfg.iq_disp, d_eff, cfg.q_dstep, cfg.q_maxdepth, &s_dep_probe);
    const auto it = key_to_table.find(key);
    if (it == key_to_table.end()) return -1;
    const int32_t tid = it->second;
    // mod_xnl4v5.ftn90:2551: abs(z_depth - s_depth) > 0.09 and iq_disp > 1 -> invalid
    if (cfg.iq_disp > 1 && eval_detail::abs_f(sub_f(tables[static_cast<size_t>(tid)].s_depth, s_dep_probe)) > real(0.09f)) {
      return -1;
    }
    return tid;
  }

  // Exact per-case provenance depth-table lookup matching BOTH bq_key AND first_raw_depth_bits (IQUAD=53).
  // For deep IQUAD=51/52 (single table), delegates to find_table_index.
  int32_t find_table_index_exact(real depth, uint32_t expected_first_raw_depth_bits) const {
    using namespace math::detail;
    if (tables.empty() || !xnl_crown_strict_admissible(cfg)) return -1;
    if (cfg.iquad == 1 || cfg.iquad == 2) return find_table_index(depth);
    if (depth < cfg.q_mindepth) return -1;
    real s_dep_probe = real(0.0f);
    const int32_t key = xnl_quantize_depth(cfg.iq_disp, depth, cfg.q_dstep, cfg.q_maxdepth, &s_dep_probe);
    const auto it = key_and_first_bits_to_table.find(make_key_first_id(key, expected_first_raw_depth_bits));
    if (it == key_and_first_bits_to_table.end()) return -1;
    const int32_t tid = it->second;
    if (tid < 0 || static_cast<size_t>(tid) >= tables.size()) return -1;
    if (cfg.iq_disp > 1 && eval_detail::abs_f(sub_f(tables[static_cast<size_t>(tid)].s_depth, s_dep_probe)) > real(0.09f)) {
      return -1;
    }
    if (f32_to_u32(tables[static_cast<size_t>(tid)].first_raw_depth) != expected_first_raw_depth_bits) {
      return -1;
    }
    return tid;
  }

  // Build Mode-1 Strict active-only XnlRec48 plan across one or more independent depth groups.
  // Each depth group runs its OWN exact SWAN serial grid-order scan to lock (bq_key, first_raw_depth_bits);
  // distinct raw depths sharing a 0.1 m bq_key across different groups receive distinct resident tables!
  // Strong fail-closed guarantee: on any refusal/error, *this is left bit-unchanged.
  template <bool kMutants = false>
  XnlPlanStatus build_groups(const XnlConfig& cfg_in, const real* sig_in, const real* ang_in,
                             int32_t nkq_in, int32_t naq_in,
                             const std::vector<std::pair<const real*, int32_t>>& depth_groups,
                             int32_t mutant = kXnlCrownMutNone, bool include_all_pairs = false,
                             size_t max_vram_bytes = 0, int32_t max_threads = 0) {
    using namespace math::detail;

    // 1. Fail-closed admission checks (L0314 + ADR-0008).
    if (cfg_in.iq_search != 0) return XnlPlanStatus::kRefusedSearchGrid;
    if (!xnl_crown_strict_admissible(cfg_in)) return XnlPlanStatus::kInvalidConfig;
    if (cfg_in.iq_geom != 0) return XnlPlanStatus::kInvalidConfig;
    if (cfg_in.iq_interp != 1 && cfg_in.iq_interp != 2) return XnlPlanStatus::kInvalidConfig;
    if (sig_in == nullptr || nkq_in <= 1 || naq_in <= 1 || depth_groups.empty()) {
      return XnlPlanStatus::kInvalidConfig;
    }
    if (nkq_in > 255 || naq_in > 255 || cfg_in.klocus > 255 || cfg_in.nlocus0 > 255) {
      return XnlPlanStatus::kIndexWidthOverflow;
    }

    int32_t eff_mutant = kXnlCrownMutNone;
    if constexpr (kMutants) {
      eff_mutant = (mutant != kXnlCrownMutNone) ? mutant : cfg_in.mutant;
    } else {
      (void)mutant;
    }

    XnlConfig c = cfg_in;
    if constexpr (kMutants) {
      if (eff_mutant >= 1 && eff_mutant <= 14) c.mutant = eff_mutant;
    }

    const bool disable_filt =
        include_all_pairs || (c.iq_filt == 0) || (kMutants && eff_mutant == kXnlMutWrtDisableFilt);

    // 2. Per-group serial grid-order pre-scan to lock the EXACT first raw depth hitting each bq_key in each group.
    //    Preserves SWAN 41.51 xnl_init:798 -> q_ctrgrid:2594-2596 provenance bit-for-bit even when two distinct
    //    depth groups share a rounded 0.1 m bq_key with different seeding raw depths!
    struct KeySeed {
      int32_t bq_key = 99999;
      real s_depth = real(2000.0f);
      real first_raw_depth = real(2000.0f);
      uint32_t first_raw_depth_bits = 0u;
      real min_raw_depth = real(2000.0f);
    };
    std::vector<KeySeed> seeds;
    std::unordered_map<int32_t, int32_t> seed_map_key;
    std::unordered_map<uint64_t, int32_t> seed_map_exact;

    for (const auto& grp : depth_groups) {
      const real* const depths = grp.first;
      const int32_t ndepth = grp.second;
      if (depths == nullptr || ndepth <= 0) {
        if (depth_groups.size() == 1u) return XnlPlanStatus::kInvalidConfig;
        continue;
      }
      std::vector<KeySeed> local_seeds;
      std::unordered_map<int32_t, int32_t> local_map;
      for (int32_t id = 0; id < ndepth; ++id) {
        const real d_raw = (c.iquad == 1 || c.iquad == 2) ? c.q_maxdepth : depths[id];
        if (d_raw < c.q_mindepth) continue;
        real s_dep = c.q_maxdepth;
        const int32_t key = xnl_quantize_depth(c.iq_disp, d_raw, c.q_dstep, c.q_maxdepth, &s_dep);
        const auto it = local_map.find(key);
        if (it == local_map.end()) {
          const int32_t idx = static_cast<int32_t>(local_seeds.size());
          local_map.emplace(key, idx);
          local_seeds.push_back(KeySeed{key, s_dep, d_raw, f32_to_u32(d_raw), d_raw});
        } else {
          KeySeed& s = local_seeds[static_cast<size_t>(it->second)];
          if (d_raw < s.min_raw_depth) s.min_raw_depth = d_raw;
          if constexpr (kMutants) {
            if (eff_mutant == kXnlCrownMutSwapFirstRawDepth) {
              s.first_raw_depth = d_raw;  // ILLEGAL mutant: uses last raw depth instead of first
              s.first_raw_depth_bits = f32_to_u32(d_raw);
            }
          }
        }
        if (c.iquad == 1 || c.iquad == 2) break;  // single deep table
      }
      for (const KeySeed& ls : local_seeds) {
        const uint64_t exact_id = make_key_first_id(ls.bq_key, ls.first_raw_depth_bits);
        const auto eit = seed_map_exact.find(exact_id);
        if (eit == seed_map_exact.end()) {
          const int32_t tid = static_cast<int32_t>(seeds.size());
          seed_map_exact.emplace(exact_id, tid);
          seed_map_key.emplace(ls.bq_key, tid);  // first table for single-grid lookup
          seeds.push_back(ls);
        } else {
          KeySeed& dst = seeds[static_cast<size_t>(eit->second)];
          if (ls.min_raw_depth < dst.min_raw_depth) dst.min_raw_depth = ls.min_raw_depth;
        }
      }
      if ((c.iquad == 1 || c.iquad == 2) && !seeds.empty()) break;
    }
    if (seeds.empty()) return XnlPlanStatus::kInvalidDepthKey;

    // 3. Build base spectral frame (deep / q_maxdepth for 51/52, or first seed for 53 base_spec).
    XnlSpectralHost tmp_base;
    const real base_depth = (c.iquad == 1 || c.iquad == 2) ? c.q_maxdepth : seeds[0].first_raw_depth;
    if (!tmp_base.build(c, nkq_in, naq_in, sig_in[0], sig_in[nkq_in - 1], base_depth)) {
      return XnlPlanStatus::kInvalidConfig;
    }

    const int32_t tmp_isig_tail = plan_detail::compute_isig_tail_1based(tmp_base.q_sig.data(), nkq_in, c.ff_tail);

    // Precompute exact SWAN ibeta table for iq_grid == 3 (mod_xnl4v5.ftn90:3325,3394).
    std::vector<int16_t> tmp_ibeta(static_cast<size_t>(naq_in), 0);
    for (int32_t ia1 = 1; ia1 <= naq_in; ++ia1) {
      tmp_ibeta[static_cast<size_t>(ia1 - 1)] = static_cast<int16_t>(
          static_cast<int32_t>(add_f(div_f(tmp_base.q_ad[static_cast<size_t>(ia1 - 1)], tmp_base.view.q_deltad),
                                     real(0.01f))));
    }

    // Precompute reachable angular offsets iadif in 0..naq/2 (independent of depth!).
    const int32_t nhalf = naq_in / 2;
    std::vector<uint8_t> iadif_ok(static_cast<size_t>(nhalf + 1), 0u);
    for (int32_t d = 0; d <= nhalf; ++d) {
      if (disable_filt || plan_detail::iadif_reachable(tmp_base.q_ad.data(), naq_in, d, c.qf_dmax)) {
        iadif_ok[static_cast<size_t>(d)] = 1u;
      }
    }

    // 4. Per-table spectral frames (at exact first_raw_depth) + active-only locus worklist!
    const int32_t n_tables = static_cast<int32_t>(seeds.size());
    std::vector<XnlSpectralHost> key_specs(static_cast<size_t>(n_tables));

    struct SlotJob {
      int32_t tid = 0;
      int32_t ik1 = 0;
      int32_t ik3 = 0;
      int32_t iadif = 0;
    };
    std::vector<SlotJob> jobs;

    for (int32_t tid = 0; tid < n_tables; ++tid) {
      const KeySeed& s = seeds[static_cast<size_t>(tid)];
      if (!key_specs[static_cast<size_t>(tid)].build(c, nkq_in, naq_in, sig_in[0], sig_in[nkq_in - 1],
                                                     s.first_raw_depth)) {
        return XnlPlanStatus::kInvalidConfig;
      }
      const XnlSpectralView& sp = key_specs[static_cast<size_t>(tid)].view;

      // For IQUAD=53 (iq_disp == 2), k_rat(ik1, ik3; d) increases monotonically with depth d.
      // Compute sound lower-bound wavenumbers at d_lo = max(q_mindepth, min(min_raw_depth, s_depth - q_dstep))
      // so NO raw depth quantizing to bq_key can ever pass k_rat at runtime while being pruned at build time!
      std::vector<real> qk_lo(static_cast<size_t>(nkq_in));
      if (c.iq_disp == 1) {
        for (int32_t ik = 0; ik < nkq_in; ++ik) qk_lo[static_cast<size_t>(ik)] = sp.q_k[ik];
      } else {
        real d_lo = sub_f(s.s_depth, c.q_dstep);
        if (s.min_raw_depth < d_lo) d_lo = s.min_raw_depth;
        if (d_lo < c.q_mindepth) d_lo = c.q_mindepth;
        for (int32_t ik = 0; ik < nkq_in; ++ik) {
          qk_lo[static_cast<size_t>(ik)] = xnl_z_wnumb(sp.q_sig[ik], d_lo, c.q_grav);
        }
      }
      // Tiny 0.2% (1.002x) margin on finite-depth Hunt Padé lower bound; runtime ALWAYS enforces exact k_rat <= qf_krat!
      const real krat_build_lim = (c.iq_disp == 1) ? c.qf_krat : mul_f(c.qf_krat, real(1.002f));

      for (int32_t ik1 = 1; ik1 <= nkq_in; ++ik1) {
        for (int32_t ik3 = ik1; ik3 <= nkq_in; ++ik3) {
          if (!disable_filt) {
            const real k_rat_lo = eval_detail::max_f(
                div_f(qk_lo[static_cast<size_t>(ik1 - 1)], qk_lo[static_cast<size_t>(ik3 - 1)]),
                div_f(qk_lo[static_cast<size_t>(ik3 - 1)], qk_lo[static_cast<size_t>(ik1 - 1)]));
            if (k_rat_lo > krat_build_lim) continue;
          }
          for (int32_t iadif = 0; iadif <= nhalf; ++iadif) {
            if (ik1 == ik3 && iadif == 0) continue;  // self-pair (t13 == 0 identically)
            if (!iadif_ok[static_cast<size_t>(iadif)]) continue;
            jobs.push_back(SlotJob{tid, ik1, ik3, iadif});
          }
        }
      }
    }

    // 5. OpenMP parallel active-only locus generation (re-entrant per-thread LocusWork, deterministic packing!).
    const size_t n_jobs = jobs.size();
    std::vector<std::vector<XnlRec48>> job_recs(n_jobs);
    std::vector<real> job_zsum(n_jobs, real(0.0f));
    int32_t any_fail = 0;
    const int32_t n_threads = plan_detail::resolve_omp_threads(max_threads);

#if defined(_OPENMP)
#pragma omp parallel num_threads(n_threads) reduction(| : any_fail)
    {
      tab_detail::LocusWork lw(c.mlocus);
#pragma omp for schedule(dynamic, 16)
      for (int64_t j = 0; j < static_cast<int64_t>(n_jobs); ++j) {
        if (any_fail) continue;
        const SlotJob& jb = jobs[static_cast<size_t>(j)];
        const XnlSpectralView& sp = key_specs[static_cast<size_t>(jb.tid)].view;
        const int32_t iaq3 = sp.iaref + jb.iadif;
        real zsum = real(0.0f);
        if (!plan_detail::build_canonical_slot<kMutants>(
                c, sp, seeds[static_cast<size_t>(jb.tid)].s_depth, jb.ik1, jb.ik3, iaq3, lw,
                job_recs[static_cast<size_t>(j)], zsum)) {
          any_fail = 1;
        } else {
          job_zsum[static_cast<size_t>(j)] = zsum;
        }
      }
    }
#else
    (void)n_threads;
    {
      tab_detail::LocusWork lw(c.mlocus);
      for (size_t j = 0; j < n_jobs; ++j) {
        const SlotJob& jb = jobs[j];
        const XnlSpectralView& sp = key_specs[static_cast<size_t>(jb.tid)].view;
        const int32_t iaq3 = sp.iaref + jb.iadif;
        real zsum = real(0.0f);
        if (!plan_detail::build_canonical_slot<kMutants>(
                c, sp, seeds[static_cast<size_t>(jb.tid)].s_depth, jb.ik1, jb.ik3, iaq3, lw,
                job_recs[j], zsum)) {
          any_fail = 1;
          break;
        }
        job_zsum[j] = zsum;
      }
    }
#endif
    if (any_fail) return XnlPlanStatus::kRuntimeError;

    // 6. Deterministic canonical packing into flat tables[], rings[], classes[], records[], row_ring_offset[].
    //    Classes within every ring are sorted in strictly ascending s_delta_a so the 2-Ring & Pull-P evaluators
    //    achieve exact Fortran ascending absolute ia1/ia3 order in O(class_count) with ZERO sorting registers!
    std::vector<XnlDepthTableMeta> tmp_tables(static_cast<size_t>(n_tables));
    std::vector<XnlRingDesc> tmp_rings;
    std::vector<XnlClassDesc> tmp_classes;
    std::vector<XnlRec48> tmp_records;
    std::vector<uint32_t> tmp_row_ring_offset(static_cast<size_t>(n_tables) * static_cast<size_t>(nkq_in + 1), 0u);

    int32_t max_diag_classes = 0;
    int32_t max_off_classes = 0;

    size_t j_cur = 0;
    for (int32_t tid = 0; tid < n_tables; ++tid) {
      XnlDepthTableMeta& meta = tmp_tables[static_cast<size_t>(tid)];
      meta.bq_key = seeds[static_cast<size_t>(tid)].bq_key;
      meta.s_depth = seeds[static_cast<size_t>(tid)].s_depth;
      meta.first_raw_depth = seeds[static_cast<size_t>(tid)].first_raw_depth;
      meta.rec_base = static_cast<uint32_t>(tmp_records.size());
      meta.class_base = static_cast<uint32_t>(tmp_classes.size());
      meta.ring_base = static_cast<uint32_t>(tmp_rings.size());

      const size_t row_base = static_cast<size_t>(tid) * static_cast<size_t>(nkq_in + 1);
      for (int32_t ik1 = 1; ik1 <= nkq_in; ++ik1) {
        tmp_row_ring_offset[row_base + static_cast<size_t>(ik1 - 1)] = static_cast<uint32_t>(tmp_rings.size());

        while (j_cur < n_jobs && jobs[j_cur].tid == tid && jobs[j_cur].ik1 == ik1) {
          const int32_t ik3 = jobs[j_cur].ik3;
          std::vector<XnlClassDesc> ring_cls;

          while (j_cur < n_jobs && jobs[j_cur].tid == tid && jobs[j_cur].ik1 == ik1 && jobs[j_cur].ik3 == ik3) {
            const int32_t iadif = jobs[j_cur].iadif;
            const auto& recs = job_recs[j_cur];
            const real zsum = job_zsum[j_cur];
            ++j_cur;

            if (recs.empty()) continue;
            if (recs.size() > 255u) return XnlPlanStatus::kIndexWidthOverflow;

            const uint32_t rec_off = static_cast<uint32_t>(tmp_records.size());
            tmp_records.insert(tmp_records.end(), recs.begin(), recs.end());
            const uint8_t nloc = static_cast<uint8_t>(recs.size());

            if (iadif == 0) {
              // Only possible for ik3 > ik1 -> itrans == 1
              XnlClassDesc cd{};
              cd.ik1 = static_cast<uint16_t>(ik1);
              cd.ik3 = static_cast<uint16_t>(ik3);
              cd.s_delta_a = 0;
              cd.itrans = 1u;
              cd.nloc = nloc;
              cd.rec_offset = rec_off;
              cd.z_sum_abs = zsum;
              ring_cls.push_back(cd);
            } else {
              // Both -iadif and +iadif share the exact same canonical XnlRec48 slice rec_off!
              XnlClassDesc cd_neg{};
              cd_neg.ik1 = static_cast<uint16_t>(ik1);
              cd_neg.ik3 = static_cast<uint16_t>(ik3);
              cd_neg.s_delta_a = static_cast<int16_t>(-iadif);
              cd_neg.itrans = (ik1 == ik3) ? 6u : 2u;
              cd_neg.nloc = nloc;
              cd_neg.rec_offset = rec_off;
              cd_neg.z_sum_abs = zsum;
              ring_cls.push_back(cd_neg);

              XnlClassDesc cd_pos{};
              cd_pos.ik1 = static_cast<uint16_t>(ik1);
              cd_pos.ik3 = static_cast<uint16_t>(ik3);
              cd_pos.s_delta_a = static_cast<int16_t>(+iadif);
              cd_pos.itrans = (ik1 == ik3) ? 5u : 1u;
              cd_pos.nloc = nloc;
              cd_pos.rec_offset = rec_off;
              cd_pos.z_sum_abs = zsum;
              ring_cls.push_back(cd_pos);
            }
          }

          if (!ring_cls.empty()) {
            std::sort(ring_cls.begin(), ring_cls.end(),
                      [](const XnlClassDesc& a, const XnlClassDesc& b) { return a.s_delta_a < b.s_delta_a; });

            XnlRingDesc rd{};
            rd.ik1 = static_cast<uint16_t>(ik1);
            rd.ik3 = static_cast<uint16_t>(ik3);
            rd.class_offset = static_cast<uint32_t>(tmp_classes.size());
            rd.class_count = static_cast<uint16_t>(ring_cls.size());

            // Dead-tail elision flag (bit 0: both_above_tail_ref).
            // Exact when cfg.iq_tail == 1 because Q_ADDTAIL reads ONLY isig_tail and overwrites
            // isig = isig_tail + 1 .. nkq; pairs with BOTH endpoints > isig_tail never touch <= isig_tail!
            bool dead_tail = (c.iq_tail == 1) && (ik1 > tmp_isig_tail) && (ik3 > tmp_isig_tail);
            if constexpr (kMutants) {
              if (eff_mutant == kXnlCrownMutDeadTailOneEnd) {
                // ILLEGAL mutant: marks ring dead-tail when only ONE endpoint exceeds isig_tail!
                dead_tail = (c.iq_tail == 1) && ((ik1 > tmp_isig_tail) || (ik3 > tmp_isig_tail));
              }
            }
            rd.flags = dead_tail ? 1u : 0u;

            tmp_classes.insert(tmp_classes.end(), ring_cls.begin(), ring_cls.end());
            tmp_rings.push_back(rd);

            const int32_t cc = static_cast<int32_t>(ring_cls.size());
            if (ik1 == ik3) {
              if (cc > max_diag_classes) max_diag_classes = cc;
            } else {
              if (cc > max_off_classes) max_off_classes = cc;
            }
          }
        }
      }
      tmp_row_ring_offset[row_base + static_cast<size_t>(nkq_in)] = static_cast<uint32_t>(tmp_rings.size());

      meta.n_records = static_cast<int32_t>(static_cast<uint32_t>(tmp_records.size()) - meta.rec_base);
      meta.n_classes = static_cast<int32_t>(static_cast<uint32_t>(tmp_classes.size()) - meta.class_base);
      meta.n_rings = static_cast<int32_t>(static_cast<uint32_t>(tmp_rings.size()) - meta.ring_base);
    }

    // Ensure xnl_2ring_smem_bytes's max_diag = max_ring_classes - 1 >= max_diag_classes AND max_ring_classes >= max_off_classes.
    int32_t tmp_max_ring_classes = max_off_classes;
    if (max_diag_classes + 1 > tmp_max_ring_classes) tmp_max_ring_classes = max_diag_classes + 1;
    if (tmp_max_ring_classes < 2) tmp_max_ring_classes = 2;

    // Fable B2: GPU Q_ADDTAIL parks n_tail = nkq - (isig_tail - 1) factors in s_ring_cur[naq * max_ring_classes].
    const int32_t n_tail = nkq_in - (tmp_isig_tail - 1);
    if (c.iq_tail == 1 && n_tail > naq_in * tmp_max_ring_classes) {
      return XnlPlanStatus::kSmemBudgetExceeded;
    }

    std::vector<uint32_t> tmp_first_bits(static_cast<size_t>(n_tables), 0u);
    for (int32_t tid = 0; tid < n_tables; ++tid) {
      tmp_first_bits[static_cast<size_t>(tid)] = seeds[static_cast<size_t>(tid)].first_raw_depth_bits;
    }

    // 7. Capture exact caller sigma_in and angle_in (for bit-exact z_cmpcg & q_dscale).
    std::vector<real> tmp_sig_in(sig_in, sig_in + nkq_in);
    std::vector<real> tmp_ang_in(static_cast<size_t>(naq_in));
    if (ang_in != nullptr) {
      for (int32_t ia = 0; ia < naq_in; ++ia) tmp_ang_in[static_cast<size_t>(ia)] = ang_in[ia];
    } else {
      for (int32_t ia = 0; ia < naq_in; ++ia) tmp_ang_in[static_cast<size_t>(ia)] = tmp_base.q_a[static_cast<size_t>(ia)];
    }
    std::vector<real> tmp_sig_delta(static_cast<size_t>(nkq_in + 1));
    for (int32_t ik = 0; ik < nkq_in; ++ik) tmp_sig_delta[static_cast<size_t>(ik)] = tmp_sig_in[static_cast<size_t>(ik)];
    tmp_sig_delta[static_cast<size_t>(nkq_in)] = sub_f(tmp_ang_in[1], tmp_ang_in[0]);

    // 8. Pre-commit VRAM budget check (if caller specified max_vram_bytes > 0).
    if (max_vram_bytes > 0u) {
      using plan_detail::align_up_16;
      size_t need = 0u;
      need += 8u * align_up_16(static_cast<size_t>(nkq_in) * sizeof(real));
      need += 2u * align_up_16(static_cast<size_t>(nkq_in + 1) * sizeof(real));
      need += 2u * align_up_16(static_cast<size_t>(naq_in) * sizeof(real));
      need += align_up_16(tmp_tables.size() * sizeof(XnlDepthTableMeta));
      need += align_up_16(tmp_rings.size() * sizeof(XnlRingDesc));
      need += align_up_16(tmp_classes.size() * sizeof(XnlClassDesc));
      need += align_up_16(tmp_records.size() * sizeof(XnlRec48));
      need += align_up_16(tmp_ibeta.size() * sizeof(int16_t));
      need += align_up_16(tmp_row_ring_offset.size() * sizeof(uint32_t));
      if (need > max_vram_bytes) return XnlPlanStatus::kVramBudgetExceeded;
    }

    // 9. Atomic commit on success only + full-content provenance hash.
    cfg = c;
    mode = XnlMode::kStrict;
    nkq = nkq_in;
    naq = naq_in;
    isig_tail = tmp_isig_tail;
    max_ring_classes = tmp_max_ring_classes;
    base_spec_host = std::move(tmp_base);
    sigma_in_and_delta = std::move(tmp_sig_delta);
    sigma_in = std::move(tmp_sig_in);
    angle_in = std::move(tmp_ang_in);
    tables = std::move(tmp_tables);
    table_first_raw_depth_bits = std::move(tmp_first_bits);
    rings = std::move(tmp_rings);
    classes = std::move(tmp_classes);
    records = std::move(tmp_records);
    ibeta_tab = std::move(tmp_ibeta);
    row_ring_offset = std::move(tmp_row_ring_offset);
    key_to_table = std::move(seed_map_key);
    key_and_first_bits_to_table = std::move(seed_map_exact);
    plan_hash = compute_content_hash();
    return XnlPlanStatus::kOk;
  }

  // Build Mode-1 Strict active-only XnlRec48 plan for IQUAD = 51, 52, or 53 (single depth array).
  template <bool kMutants = false>
  XnlPlanStatus build(const XnlConfig& cfg_in, const real* sig_in, const real* ang_in,
                      int32_t nkq_in, int32_t naq_in, const real* depths, int32_t ndepth,
                      int32_t mutant = kXnlCrownMutNone, bool include_all_pairs = false,
                      size_t max_vram_bytes = 0, int32_t max_threads = 0) {
    if (depths == nullptr || ndepth <= 0) return XnlPlanStatus::kInvalidConfig;
    const std::vector<std::pair<const real*, int32_t>> one_group{{depths, ndepth}};
    return build_groups<kMutants>(cfg_in, sig_in, ang_in, nkq_in, naq_in, one_group, mutant,
                                  include_all_pairs, max_vram_bytes, max_threads);
  }

  // Convenience overload when caller uses canonical q_init directions (ang_in == nullptr).
  template <bool kMutants = false>
  XnlPlanStatus build(const XnlConfig& cfg_in, const real* sig_in, int32_t nkq_in, int32_t naq_in,
                      const real* depths, int32_t ndepth, int32_t mutant = kXnlCrownMutNone,
                      bool include_all_pairs = false, size_t max_vram_bytes = 0, int32_t max_threads = 0) {
    return build<kMutants>(cfg_in, sig_in, nullptr, nkq_in, naq_in, depths, ndepth, mutant,
                           include_all_pairs, max_vram_bytes, max_threads);
  }
};

// Stable host worklist depth-sorter for L2 table locality on IQUAD = 53.
// Sorts parallel arrays (work_pt_idx, work_case_idx, work_table_idx, optional work_emax_scale)
// by ascending work_table_idx so adjacent CTAs share the same resident depth table in L2!
inline void xnl_sort_worklist_by_table(std::vector<int32_t>& work_pt_idx,
                                       std::vector<int32_t>& work_case_idx,
                                       std::vector<int32_t>& work_table_idx,
                                       std::vector<real>* work_emax_scale = nullptr) {
  const size_t n = work_table_idx.size();
  if (n <= 1u) return;
  std::vector<size_t> perm(n);
  for (size_t i = 0; i < n; ++i) perm[i] = i;
  std::stable_sort(perm.begin(), perm.end(),
                   [&](size_t a, size_t b) { return work_table_idx[a] < work_table_idx[b]; });
  auto apply = [&](auto& vec) {
    if (vec.size() != n) return;
    std::decay_t<decltype(vec)> tmp(n);
    for (size_t i = 0; i < n; ++i) tmp[i] = vec[perm[i]];
    vec.swap(tmp);
  };
  apply(work_pt_idx);
  apply(work_case_idx);
  apply(work_table_idx);
  if (work_emax_scale && !work_emax_scale->empty()) apply(*work_emax_scale);
}

// =========================================================================================================
// 2. Unified Host + Device RAII Container XnlRingPlan (single contiguous device slab, zero in-loop alloc!)
// =========================================================================================================
struct XnlRingPlan {
  XnlRingPlanHost host{};

  XnlRingPlan() = default;
  ~XnlRingPlan() { release_device(); }
  XnlRingPlan(const XnlRingPlan&) = delete;
  XnlRingPlan& operator=(const XnlRingPlan&) = delete;

  XnlRingPlan(XnlRingPlan&& other) noexcept
      : host(std::move(other.host))
#if defined(__CUDACC__) || defined(SWG_HAVE_CUDA)
        ,
        d_slab_(other.d_slab_),
        d_slab_bytes_(other.d_slab_bytes_),
        d_view_(other.d_view_)
#endif
  {
#if defined(__CUDACC__) || defined(SWG_HAVE_CUDA)
    other.d_slab_ = nullptr;
    other.d_slab_bytes_ = 0u;
    other.d_view_ = XnlRingPlanView{};
#endif
  }

  XnlRingPlan& operator=(XnlRingPlan&& other) noexcept {
    if (this != &other) {
      release_device();
      host = std::move(other.host);
#if defined(__CUDACC__) || defined(SWG_HAVE_CUDA)
      d_slab_ = other.d_slab_;
      d_slab_bytes_ = other.d_slab_bytes_;
      d_view_ = other.d_view_;
      other.d_slab_ = nullptr;
      other.d_slab_bytes_ = 0u;
      other.d_view_ = XnlRingPlanView{};
#endif
    }
    return *this;
  }

  template <bool kMutants = false>
  XnlPlanStatus build_host(const XnlConfig& cfg_in, const real* sig_in, const real* ang_in,
                           int32_t nkq_in, int32_t naq_in, const real* depths, int32_t ndepth,
                           int32_t mutant = kXnlCrownMutNone, bool include_all_pairs = false,
                           size_t max_vram_bytes = 0, int32_t max_threads = 0) {
    release_device();
    return host.build<kMutants>(cfg_in, sig_in, ang_in, nkq_in, naq_in, depths, ndepth, mutant,
                                include_all_pairs, max_vram_bytes, max_threads);
  }

  XnlRingPlanView host_view() const { return host.view(); }
  size_t device_bytes() const { return host.device_bytes(); }
  int32_t find_table_index(real depth) const { return host.find_table_index(depth); }

#if defined(__CUDACC__) || defined(SWG_HAVE_CUDA)
  // Upload the resident plan in ONE contiguous 16-byte-aligned device slab after fail-closed VRAM check.
  // Zero in-loop allocations: called once during pre-solve setup.
  XnlPlanStatus upload_to_device(size_t max_vram_bytes = 0) {
    if (host.empty()) return XnlPlanStatus::kInvalidConfig;
    const size_t need = host.device_bytes();
    if (need == 0u) return XnlPlanStatus::kInvalidConfig;
    if (max_vram_bytes > 0u && need > max_vram_bytes) return XnlPlanStatus::kVramBudgetExceeded;

    size_t free_b = 0u, total_b = 0u;
    if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
      // Leave at least 32 MiB headroom for CUDA runtime / spectral state.
      constexpr size_t kHeadroom = 32u * 1024u * 1024u;
      if (free_b <= kHeadroom || need > (free_b - kHeadroom)) {
        return XnlPlanStatus::kVramBudgetExceeded;
      }
    }

    // Stage into a single contiguous host buffer for ONE H2D transfer (fast startup S1!).
    std::vector<uint8_t> h_slab(need, 0u);
    uint8_t* d_new = nullptr;
    if (cudaMalloc(&d_new, need) != cudaSuccess) {
      return XnlPlanStatus::kVramBudgetExceeded;
    }

    size_t off = 0u;
    auto stage = [&](const auto& vec) -> const typename std::decay_t<decltype(vec)>::value_type* {
      using T = typename std::decay_t<decltype(vec)>::value_type;
      const size_t bytes = vec.size() * sizeof(T);
      if (bytes == 0u) return nullptr;
      std::memcpy(h_slab.data() + off, vec.data(), bytes);
      const T* dptr = reinterpret_cast<const T*>(d_new + off);
      off += plan_detail::align_up_16(bytes);
      return dptr;
    };

    XnlRingPlanView dv = host.view();
    dv.base_spec.q_f = stage(host.base_spec_host.q_f);
    dv.base_spec.q_df = stage(host.base_spec_host.q_df);
    dv.base_spec.q_sig = stage(host.base_spec_host.q_sig);
    dv.base_spec.q_dsig = stage(host.base_spec_host.q_dsig);
    dv.base_spec.q_k = stage(host.base_spec_host.q_k);
    dv.base_spec.q_dk = stage(host.base_spec_host.q_dk);
    dv.base_spec.q_kpow = stage(host.base_spec_host.q_kpow);
    dv.base_spec.q_cg = stage(host.base_spec_host.q_cg);
    dv.base_spec.q_xk = stage(host.sigma_in_and_delta);
    dv.base_spec.q_sk = stage(host.base_spec_host.q_sk);
    dv.base_spec.q_a = stage(host.base_spec_host.q_a);
    dv.base_spec.q_ad = stage(host.base_spec_host.q_ad);

    dv.tables = stage(host.tables);
    dv.rings = stage(host.rings);
    dv.classes = stage(host.classes);
    dv.records = stage(host.records);
    dv.ibeta_tab = stage(host.ibeta_tab);
    dv.row_ring_offset = stage(host.row_ring_offset);

    if (cudaMemcpy(d_new, h_slab.data(), need, cudaMemcpyHostToDevice) != cudaSuccess) {
      cudaFree(d_new);
      return XnlPlanStatus::kRuntimeError;
    }

    release_device();
    d_slab_ = d_new;
    d_slab_bytes_ = need;
    d_view_ = dv;
    return XnlPlanStatus::kOk;
  }

  template <bool kMutants = false>
  XnlPlanStatus build_and_upload(const XnlConfig& cfg_in, const real* sig_in, const real* ang_in,
                                 int32_t nkq_in, int32_t naq_in, const real* depths, int32_t ndepth,
                                 int32_t mutant = kXnlCrownMutNone, bool include_all_pairs = false,
                                 size_t max_vram_bytes = 0, int32_t max_threads = 0) {
    const XnlPlanStatus st = build_host<kMutants>(cfg_in, sig_in, ang_in, nkq_in, naq_in, depths, ndepth,
                                                  mutant, include_all_pairs, max_vram_bytes, max_threads);
    if (st != XnlPlanStatus::kOk) return st;
    return upload_to_device(max_vram_bytes);
  }

  const XnlRingPlanView& device_view() const { return d_view_; }
  bool device_ready() const { return d_slab_ != nullptr; }
  size_t device_allocated_bytes() const { return d_slab_bytes_; }

  void release_device() {
    if (d_slab_) {
      cudaFree(d_slab_);
      d_slab_ = nullptr;
    }
    d_slab_bytes_ = 0u;
    d_view_ = XnlRingPlanView{};
  }

 private:
  uint8_t* d_slab_ = nullptr;
  size_t d_slab_bytes_ = 0u;
  XnlRingPlanView d_view_{};
#else
  void release_device() {}
  bool device_ready() const { return false; }
  size_t device_allocated_bytes() const { return 0u; }
#endif
};

}  // namespace xnl
}  // namespace phys
}  // namespace swg
