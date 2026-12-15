// ADR-0008 Pre-Sweep Whole-Grid XNL Hoisting Engine for Stage-2 Structured Executor (S2).
//
// Authority: docs/adr/ADR-0008-exact-xnl-wrt-gpu.md & docs/consortium/XNL_WRT_RESOLUTION.md.
// Frozen contracts consumed (read-only):
//   - src/phys/xnl/xnl_plan_contract.h
//   - src/point/m1pos_xnl_contract.h
//
// Provenance:
//   - SWAN 41.51 swancom1.ftn:1741-1815, 7739-7745 (first-visit sets F_1..F_4 when KREPTX==0 && !LPREDT)
//   - SWAN 41.51 swancom1.ftn:5802-5940            (pure local SINTGRL EMAX/ETOT rescale & URSELL < PTRIAD(3))
//   - SWAN 41.51 swancom4.ftn:2774-2780, 2978      (SWINTFXNL + FILNL3)
//
// Design:
//   - Computes exact first-visit sets F_1..F_4 once per solve, sorted by (tab_idx, bq_key, pt_idx) for L2 locality.
//   - Evaluates pure local xnl_hoist_input() reproducing SWAN's exact EMAX/ETOT rescale factor & URSELL gate
//     WITHOUT mutating AC2.
//   - Runs <= 4 whole-set parallel hoisted passes per iteration (F_1 before Sweep 1, ..., F_4 before Sweep 4),
//     writing generation-tagged MEMNL4 while sweeps run FILNL3-only.
//   - Pluggable evaluator hook XnlHoistEvalFn defaults to Lane A's 2-Ring SMEM engine
//     (Xnl2RingCpuAdapter / Xnl2RingCudaAdapter, 0 B/pt global pair scratch, 0 bit diffs vs bbd80445).
//   - Compile-time mutant isolation via template<bool kMutants=false>.
#pragma once
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "core/fn.h"
#include "math/bits.h"
#include "math/strict.h"
#include "phys/snl2.h"
#include "phys/xnl/xnl_2ring_adapter.h"
#include "phys/xnl/xnl_eval.h"
#include "phys/xnl/xnl_plan_build.h"
#include "phys/xnl/xnl_plan_contract.h"
#include "phys/xnl/xnl_tables.h"
#include "phys/xnl/xnl_types.h"
#include "point/m1pos_xnl_contract.h"
#include "s2/s2_geom.h"
#include "s2/s2_model.h"

#if defined(__CUDACC__)
#include <cuda_runtime.h>
#endif

namespace swg {
namespace s2 {

// Pluggable hoisted-XNL evaluator hook consumed by both S2 and M1-POS executors.
// Consumes frozen phys::xnl::XnlHoistLaunchArgs (depth-sorted F_s worklist, strided AC2/MEMNL4,
// optional work_emax_scale) so Lane A's xnl_2ring_cuda.cuh drops in cleanly with 1 line at integration!
using XnlHoistEvalFn = phys::xnl::XnlPlanStatus (*)(const phys::xnl::XnlHoistLaunchArgs& args, void* backend_ctx,
                                                    void* stream_or_null, std::string* err);

// Extended run options for S2 XNL hoisting tests & validation harnesses.
struct S2XnlRunOptions {
  bool enable_hoist = true;          // true = use pre-sweep hoisting whenever xnl_check_hoist_admissible == kAdmitted
  bool enable_shadow = false;        // validation shadow comparator: bit-check hoisted MEMNL4 vs live in-sweep SWINTFXNL
  bool allow_fast_opt_in = false;    // explicit gpu-implemented opt-in for SWG_XNL_MODE=fast
  bool force_stale_gen = false;      // validation-only: inject stale generation mismatch to test kXnlCrownMutStaleGen
  const char* mode_override = nullptr; // optional explicit SWG_XNL_MODE string (null => read env / strict default)
  const char* lag_override = nullptr;  // optional explicit SWG_XNL_LAG string (null => read env / lag=1 default)
  int32_t crown_mutant = phys::xnl::kXnlCrownMutNone;  // active ONLY under SWG_S2_MUTANTS=1
  XnlHoistEvalFn eval_fn = nullptr;  // null => default serial/CUDA backend
  void* eval_ctx = nullptr;          // opaque context forwarded to eval_fn
};

// =========================================================================================================
// 1. Pure Local SINTGRL Hoist Prep (ZERO mutation of AC2; zero stack arrays; single-source CPU/CUDA)
//    SWAN 41.51 swancom1.ftn:5802-5940 SINTGRL
// =========================================================================================================
template <bool kMutants = false>
SWG_FN XnlHoistPointPrep xnl_hoist_input(const real* ac2_pt, int32_t mdc, int32_t msc, real dep,
                                         const real* sigpow1, const real* sigpow2, real frintf, real ddir,
                                         real grav, real pwtail6, real pwtail7, real psurf2, real ptriad3,
                                         int32_t acupda, int32_t isurf, int32_t iqcm, int32_t itriad,
                                         int32_t crown_mutant = phys::xnl::kXnlCrownMutNone) {
  using namespace math::detail;
  XnlHoistPointPrep out{};
  out.eligible = false;
  out.emax_rescaled = false;
  out.emax_scale = real(1.0f);
  out.ursell = real(0.0f);

  const real fxd = mul_f(frintf, ddir);

  // Step 1: ETOT in exact SWAN 41.51 swancom1.ftn:5802-5809 order (zero stack arrays!)
  real etot = real(0.0f);
  real ed_last = real(0.0f);
  for (int32_t is = 0; is < msc; ++is) {
    real s = real(0.0f);
    const int32_t row = is * mdc;
    for (int32_t id = 0; id < mdc; ++id) {
      s = add_f(s, ac2_pt[row + id]);
    }
    const real ed = mul_f(mul_f(s, sigpow2[is]), fxd);
    etot = add_f(etot, ed);
    if (is == msc - 1) ed_last = ed;
  }
  etot = add_f(etot, div_f(mul_f(ed_last, pwtail6), frintf));

  // Step 2: Local EMAX/ETOT rescale factor WITHOUT mutating AC2 (swancom1.ftn:5813-5829)
  const real t = mul_f(psurf2, dep);
  const real emax = mul_f(real(0.25f), mul_f(t, t));
  bool resc = false;
  real fac = real(1.0f);
  if (acupda != 0 && etot > emax && isurf >= 1 && iqcm == 0) {
    bool drop_rescale = false;
    if constexpr (kMutants) {
      if (crown_mutant == phys::xnl::kXnlCrownMutDropPreRescale) drop_rescale = true;
    } else {
      (void)crown_mutant;
    }
    if (!drop_rescale) {
      fac = div_f(emax, etot);
      resc = true;
      etot = emax;
    }
  }

  // Step 3: Exact URSELL number (swancom1.ftn:5841-5940) — non-zero ONLY when ITRIAD > 0 || ISURF == 7!
  real urs = real(0.0f);
  if (itriad > 0 || isurf == 7) {
    if (etot > real(0.0f)) {
      real etot1 = real(0.0f);
      for (int32_t is = 0; is < msc; ++is) {
        real s = real(0.0f);
        const int32_t row = is * mdc;
        if (resc) {
          for (int32_t id = 0; id < mdc; ++id) {
            const real v_sc = mul_f(fac, ac2_pt[row + id]);
            s = add_f(s, (v_sc > real(0.0f)) ? v_sc : real(0.0f));
          }
        } else {
          for (int32_t id = 0; id < mdc; ++id) s = add_f(s, ac2_pt[row + id]);
        }
        const real ad = mul_f(mul_f(s, sigpow1[is]), fxd);
        etot1 = add_f(etot1, mul_f(ad, sigpow2[is]));
      }
      // Note SWAN swancom1.ftn:5867 uses pre-rescale ETOT_DSIG(MSC) = ed_last for the tail!
      etot1 = add_f(etot1, div_f(mul_f(mul_f(pwtail7, ed_last), sigpow1[msc - 1]), frintf));
      const real sigm01 = (etot1 > real(0.0f)) ? div_f(etot1, etot) : real(10.0f);
      const real hs = (etot > real(1.0e-20f)) ? mul_f(real(4.0f), sqrt_f(etot)) : real(0.0f);
      // Exact SWAN 41.51 swancom1.ftn:5913-5914 URSELL (matches nl_ursell bit-for-bit)
      const real num = mul_f(grav, hs);
      const real den = mul_f(mul_f(real(2.82842708f), mul_f(sigm01, sigm01)), mul_f(dep, dep));
      urs = div_f(num, den);
    }
  }

  out.emax_rescaled = resc;
  out.emax_scale = fac;
  out.ursell = urs;
  out.eligible = snl2_ursell_active(urs, ptriad3);
  return out;
}

// Helper: read one AC2 bin with on-the-fly EMAX rescale (0 bit diff vs SINTGRL MAX(0., fac*AC2)).
// For IEEE-754 RN, 0 < emax < etot => div_f(emax, etot) < 1.0f strictly; scale == 1.0f => raw unmutated read.
SWG_FN real xnl_hoist_scaled_ac2(real raw_val, real emax_scale) {
  if (emax_scale < real(1.0f)) {
    const real v = math::detail::mul_f(emax_scale, raw_val);
    return (v > real(0.0f)) ? v : real(0.0f);
  }
  return raw_val;
}

// =========================================================================================================
// 2. Host First-Visit Worklist Builder F_1..F_4 (depth-sorted for L2 locality; SWAN swancom1.ftn:1741-1815, 7739-7745)
// =========================================================================================================
struct S2XnlHoistEntry {
  int32_t pt_idx = 0;    // 0-based grid point index k0 in [0..mcgrd-1]
  int32_t ix1 = 1;       // 1-based IX
  int32_t iy1 = 1;       // 1-based IY
  int32_t tab_idx = -1;  // resident table index in [0..n_tables-1], or -1 if eff_depth < q_mindepth
  int32_t bq_key = 99999;
};

struct S2XnlHoistPlan {
  std::vector<S2XnlHoistEntry> sets[4];   // F_1 (idx 0) .. F_4 (idx 3), sorted by (tab_idx, bq_key, pt_idx)
  std::vector<int32_t> set_pt_idx[4];     // flat [n_s] 0-based pt index
  std::vector<int32_t> set_tab_idx[4];    // flat [n_s] table index (-1 => shallow zero)
  std::vector<XnlHoistEpoch> pt_epoch;    // [mcgrd] first-visit epoch of every point (pairwise disjoint proof)
  int32_t total_points = 0;
  bool valid = false;
};

inline int32_t s2_xnl_find_table_host(const phys::xnl::XnlConfig& cfg, const phys::xnl::XnlDatabase& db, real dep) {
  const real eff_depth = (cfg.iquad == 1 || cfg.iquad == 2) ? cfg.q_maxdepth : dep;
  real s_dep_probe = real(0.0f);
  const int32_t key =
      phys::xnl::xnl_quantize_depth(cfg.iq_disp, eff_depth, cfg.q_dstep, cfg.q_maxdepth, &s_dep_probe);
  for (size_t t = 0; t < db.tables.size(); ++t) {
    if (db.tables[t].bq_key != key) continue;
    if (cfg.iq_disp > 1 && s2_abs(math::detail::sub_f(db.tables[t].s_depth, s_dep_probe)) > real(0.09f)) continue;
    return static_cast<int32_t>(t);
  }
  return -1;
}

template <bool kMutants = false>
inline phys::xnl::XnlPlanStatus s2_build_xnl_hoist_plan(
    const S2Case& c, const real* compda, int32_t crown_mutant, S2XnlHoistPlan* out, std::string* err,
    const phys::xnl::XnlRingPlanHost* ring_plan_override = nullptr) {
  using phys::xnl::XnlPlanStatus;
  if (!out) {
    if (err) *err = "s2_build_xnl_hoist_plan: null output";
    return XnlPlanStatus::kRuntimeError;
  }
  *out = S2XnlHoistPlan{};
  const S2Params& p = c.p;
  if (!(p.iquad == 51 || p.iquad == 52 || p.iquad == 53)) return XnlPlanStatus::kInvalidConfig;
  if (p.xnl_cfg.iq_search != 0) return XnlPlanStatus::kRefusedSearchGrid;
  if (!phys::xnl::xnl_crown_strict_admissible(p.xnl_cfg)) return XnlPlanStatus::kInvalidConfig;

  const int32_t mc = p.mcgrd;
  const int32_t mdc = p.mdc;
  const int32_t msc = p.msc;
  const int32_t nb = p.nb;
  const real* const dep1 = (p.jdp1 >= 0) ? (compda + static_cast<size_t>(p.jdp1) * static_cast<size_t>(mc)) : nullptr;
  const real* const dep2 = (p.jdp2 >= 0) ? (compda + static_cast<size_t>(p.jdp2) * static_cast<size_t>(mc)) : nullptr;
  const real* const mud2 = (p.jmudl2 >= 0) ? (compda + static_cast<size_t>(p.jmudl2) * static_cast<size_t>(mc)) : nullptr;
  const real* const ux2 = (p.jvx2 >= 0) ? (compda + static_cast<size_t>(p.jvx2) * static_cast<size_t>(mc)) : nullptr;
  const real* const uy2 = (p.jvy2 >= 0) ? (compda + static_cast<size_t>(p.jvy2) * static_cast<size_t>(mc)) : nullptr;
  const int32_t* const cross_ptr = c.cross.empty() ? nullptr : c.cross.data();
  const real* const coslat = c.coslat.empty() ? nullptr : c.coslat.data();
  if (!dep2) {
    if (err) *err = "s2_build_xnl_hoist_plan: missing DEP2 column";
    return XnlPlanStatus::kRuntimeError;
  }

  out->pt_epoch.assign(static_cast<size_t>(mc), XnlHoistEpoch::kNone);

  // Scratch for exact IDTOT > 0 check (matches s2_phase_prep bit-for-bit when IDIFFR == 0)
  std::vector<real> kw_tmp(static_cast<size_t>(msc), real(0.0f));
  std::vector<real> cg_tmp(static_cast<size_t>(msc), real(0.0f));
  std::vector<real> cax1(static_cast<size_t>(nb), real(0.0f));
  std::vector<real> cay1(static_cast<size_t>(nb), real(0.0f));
  std::vector<uint8_t> anybin(static_cast<size_t>(nb), 0u);
  std::vector<int32_t> idcmin(static_cast<size_t>(msc), 0);
  std::vector<int32_t> idcmax(static_cast<size_t>(msc), 0);
  std::vector<int32_t> sector(static_cast<size_t>(msc), 0);
  std::vector<int32_t> iscmin(static_cast<size_t>(mdc), 0);
  std::vector<int32_t> iscmax(static_cast<size_t>(mdc), 0);
  const real* const ecos = c.spcdir.data() + mdc;
  const real* const esin = c.spcdir.data() + 2 * mdc;

  const bool skip_bnd_mutant = kMutants && (crown_mutant == phys::xnl::kXnlCrownMutSkipBndStrip);

  for (int32_t s = 0; s < 4; ++s) {
    const int32_t swpdir = s + 1;
    if (skip_bnd_mutant && swpdir > 1) continue;  // Mutant: drop Sweep 2/3/4 boundary hoist strips!
    const S2SweepSched& sc = c.sched[s];
    const size_t ntasks = sc.level_ix.size();
    for (size_t ti = 0; ti < ntasks; ++ti) {
      const int32_t ix1 = sc.level_ix[ti];
      const int32_t iy1 = sc.level_iy[ti];
      if (!phys::xnl::xnl_should_recompute(1, swpdir, ix1, iy1, p.mxc, p.oned != 0)) continue;

      int32_t ixc[13] = {}, iyc[13] = {}, kc[13] = {};
      int32_t propsl = 0, icmax = 1;
      s2_build_stencil(p, c.kgrpnt.data(), dep1 ? dep1 : dep2, dep2, cross_ptr, swpdir, sc.ksx, sc.ksy,
                       ix1, iy1, ixc, iyc, kc, propsl, icmax);
      const int32_t k1 = kc[0];
      if (k1 <= 1 || dep2[k1 - 1] <= p.depmin) continue;
      if (kc[1] <= 1 || (p.oned == 0 && kc[2] <= 1)) continue;

      // Exact IDTOT > 0 check (matches SWPSEL early exit in swancom1.ftn:3409)
      if (p.idiffr == 0) {
        const real dm = (p.varmud != 0 && mud2) ? mud2[k1 - 1] : p.mud.dm_const;
        s2_swapar_point(p, c.spcsig.data(), dep2[k1 - 1], dm, kw_tmp.data(), cg_tmp.data(), nullptr);
        for (int32_t bi = 0; bi < nb; ++bi) {
          const int32_t is = bi / mdc;
          const int32_t id = bi - is * mdc;
          s2_sproxy_vel(p, k1, cg_tmp[static_cast<size_t>(is)], ecos[id], esin[id], nullptr, ux2, uy2,
                        cax1[static_cast<size_t>(bi)], cay1[static_cast<size_t>(bi)]);
        }
        const phys::CurvMetric m =
            s2_swgeom<false>(p, c.xcgrid.data(), c.ycgrid.data(), coslat, swpdir, ixc, iyc, k1);
        int32_t iddlow = 9999, iddtop = -9999, isslow = 9999, isstop = -9999, idtot = 0, istot = 0;
        s2_swpsel(p, m, cax1.data(), cay1.data(), anybin.data(), idcmin.data(), idcmax.data(),
                  sector.data(), iscmin.data(), iscmax.data(), iddlow, iddtop, isslow, isstop, idtot, istot);
        if (idtot <= 0) continue;
      }

      const int32_t k0 = k1 - 1;
      if (out->pt_epoch[static_cast<size_t>(k0)] != XnlHoistEpoch::kNone) {
        if (err) *err = "s2_build_xnl_hoist_plan: point visited in multiple first-visit sets F_s";
        return XnlPlanStatus::kRuntimeError;
      }
      out->pt_epoch[static_cast<size_t>(k0)] = static_cast<XnlHoistEpoch>(swpdir);

      const real dep = dep2[k0];
      const real eff_depth = (p.xnl_cfg.iquad == 1 || p.xnl_cfg.iquad == 2) ? p.xnl_cfg.q_maxdepth : dep;
      int32_t tab_idx = -1;
      int32_t bq_key = -1;
      if (eff_depth >= p.xnl_cfg.q_mindepth) {
        const phys::xnl::XnlRingPlanHost* const rplan =
            ring_plan_override ? ring_plan_override : c.xnl_ring_plan.get();
        if (rplan && !rplan->empty()) {
          tab_idx = rplan->find_table_index(dep);
          if (tab_idx < 0) {
            if (err) *err = "s2_build_xnl_hoist_plan: missing 2-Ring depth table key for dep=" + std::to_string(dep);
            return XnlPlanStatus::kInvalidDepthKey;
          }
          bq_key = rplan->tables[static_cast<size_t>(tab_idx)].bq_key;
        } else {
          tab_idx = s2_xnl_find_table_host(p.xnl_cfg, c.xnl_db, dep);
          if (tab_idx < 0) {
            if (err) *err = "s2_build_xnl_hoist_plan: missing depth table key for dep=" + std::to_string(dep);
            return XnlPlanStatus::kInvalidDepthKey;
          }
          bq_key = c.xnl_db.tables[static_cast<size_t>(tab_idx)].bq_key;
        }
      }

      S2XnlHoistEntry e{};
      e.pt_idx = k0;
      e.ix1 = ix1;
      e.iy1 = iy1;
      e.tab_idx = tab_idx;
      e.bq_key = bq_key;
      out->sets[s].push_back(e);
    }

    // Sort F_s by (tab_idx, bq_key, pt_idx) for L2 table locality on finite-depth IQUAD=53
    std::sort(out->sets[s].begin(), out->sets[s].end(),
              [](const S2XnlHoistEntry& a, const S2XnlHoistEntry& b) {
                if (a.tab_idx != b.tab_idx) return a.tab_idx < b.tab_idx;
                if (a.bq_key != b.bq_key) return a.bq_key < b.bq_key;
                return a.pt_idx < b.pt_idx;
              });

    out->set_pt_idx[s].resize(out->sets[s].size());
    out->set_tab_idx[s].resize(out->sets[s].size());
    for (size_t i = 0; i < out->sets[s].size(); ++i) {
      out->set_pt_idx[s][i] = out->sets[s][i].pt_idx;
      out->set_tab_idx[s][i] = out->sets[s][i].tab_idx;
    }
    out->total_points += static_cast<int32_t>(out->sets[s].size());
  }

  out->valid = true;
  return XnlPlanStatus::kOk;
}

// =========================================================================================================
// 3. S2 CPU Pre-Sweep Hoist Driver (runs F_s before Sweep s via Xnl2RingCpuAdapter by default)
// =========================================================================================================
struct S2XnlHoistCpuScratch {
  std::vector<int32_t> work_pt;
  std::vector<int32_t> work_case;
  std::vector<int32_t> work_tab;
  std::vector<real> work_scale;
  std::vector<uint32_t> work_ev;
  std::vector<uint64_t> pt_gen;  // [mcgrd] generation stamped ONLY for eligible hoisted points
};

template <bool kMutants = false>
inline phys::xnl::XnlPlanStatus s2_xnl_hoist_pass_cpu(
    const S2Params& p, const S2XnlHoistPlan& plan, int32_t iter, int32_t sweep0, const real* ac2,
    const real* compda, const real* sigpow, real* memnl4, uint64_t* generation, int32_t crown_mutant,
    XnlHoistEvalFn eval_fn, void* eval_ctx, S2XnlHoistCpuScratch* scr, XnlHoistShadowStats* stats,
    uint64_t* passes_out, uint64_t* pts_out, std::string* err) {
  using phys::xnl::XnlPlanStatus;
  const auto& entries = plan.sets[sweep0];
  if (entries.empty()) {
    // Still bump generation so sweep s has a distinct epoch tag even when F_s is empty (e.g. ONED F_3/F_4).
    *generation += 1ull;
    return XnlPlanStatus::kOk;
  }

  const int32_t mc = p.mcgrd;
  const int32_t mdc = p.mdc;
  const int32_t msc = p.msc;
  const int32_t nb = p.nb;
  const real* const dep2 = compda + static_cast<size_t>(p.jdp2) * static_cast<size_t>(mc);
  const real* const sp1 = sigpow;
  const real* const sp2 = sigpow + msc;

  scr->work_pt.clear();
  scr->work_case.clear();
  scr->work_tab.clear();
  scr->work_scale.clear();
  scr->work_ev.clear();
  if (static_cast<int32_t>(scr->pt_gen.size()) != mc) scr->pt_gen.assign(static_cast<size_t>(mc), 0ull);

  (void)iter;
  const uint64_t next_gen = *generation + 1ull;
  for (const S2XnlHoistEntry& e : entries) {
    const int32_t k0 = e.pt_idx;
    const real* const ac2_pt = ac2 + static_cast<int64_t>(k0) * nb;
    const XnlHoistPointPrep prep = xnl_hoist_input<kMutants>(
        ac2_pt, mdc, msc, dep2[k0], sp1, sp2, p.frintf, p.ddir, p.grav, p.pwtail[5], p.pwtail[6],
        p.psurf[1], p.triad.ptriad[2], p.acupda, p.isurf, p.iqcm, p.itriad, crown_mutant);
    if (!prep.eligible) {
      // Critique #10 P0 #3(c): NEVER stamp pt_gen for skipped / URSELL-skipped points!
      if (stats) stats->points_skipped_ursell += 1ull;
      continue;
    }
    scr->pt_gen[static_cast<size_t>(k0)] = next_gen;
    if (prep.emax_rescaled && stats) stats->points_emax_rescaled += 1ull;
    scr->work_pt.push_back(k0);
    scr->work_case.push_back(0);
    scr->work_tab.push_back(e.tab_idx);
    scr->work_scale.push_back(prep.emax_scale);
  }

  const int32_t nw = static_cast<int32_t>(scr->work_pt.size());
  *generation = next_gen;
  if (nw == 0) return XnlPlanStatus::kOk;

  scr->work_ev.assign(static_cast<size_t>(nw), 0u);
  phys::xnl::XnlHoistLaunchArgs args{};
  args.n_work = nw;
  args.work_pt_idx = scr->work_pt.data();
  args.work_case_idx = scr->work_case.data();
  args.work_table_idx = scr->work_tab.data();
  args.ac2 = ac2;
  args.memnl4 = memnl4;
  args.ac2_case_stride = static_cast<int64_t>(mc) * nb;
  args.memnl4_case_stride = static_cast<int64_t>(mc) * nb;
  args.depth = dep2;
  args.depth_case_stride = mc;
  args.case_depth_group = nullptr;
  args.work_emax_scale = scr->work_scale.data();
  args.work_events = scr->work_ev.data();
  args.mutant = kMutants ? crown_mutant : phys::xnl::kXnlCrownMutNone;
  args.elide_dead_tail = (p.xnl_cfg.iq_tail == 1);

  const XnlPlanStatus st = eval_fn(args, eval_ctx, nullptr, err);
  if (st != XnlPlanStatus::kOk) return st;

  if (stats) stats->points_hoisted += static_cast<uint64_t>(nw);
  if (passes_out) *passes_out += 1ull;
  if (pts_out) *pts_out += static_cast<uint64_t>(nw);
  return XnlPlanStatus::kOk;
}

// =========================================================================================================
// 4. CUDA Pre-Sweep Hoist Prep Kernel (0 cudaMalloc in loop, 0 spills on sm_61 & sm_120!)
//    Default GPU hoisted backend is phys::xnl::Xnl2RingCudaAdapter (src/phys/xnl/xnl_2ring_adapter.h).
// =========================================================================================================
#if defined(__CUDACC__)

// Pure local hoist-prep kernel over F_s (or active_cases x F_s for M1-POS batching).
// Evaluates xnl_hoist_input() per work item WITHOUT mutating AC2, outputs per-item emax_scale (> 0 always,
// NO negative-scale ambiguity!) and eligible flag, and stamps pt_gen ONLY for eligible items.
template <bool kMutants = false>
__global__ __launch_bounds__(128) void k_xnl_hoist_prep_points(
    int32_t n_cand, const int32_t* __restrict__ cand_pt_idx, const int32_t* __restrict__ cand_case_idx,
    const int32_t* __restrict__ cand_tab_idx, const int32_t* __restrict__ case_depth_group,
    const real* __restrict__ ac2, int64_t ac2_case_stride, const real* __restrict__ depth,
    int64_t depth_case_stride, const real* __restrict__ sigpow1, const real* __restrict__ sigpow2,
    int32_t mdc, int32_t msc, real frintf, real ddir, real grav, real pwtail6, real pwtail7,
    real psurf2, real ptriad3, int32_t acupda, int32_t isurf, int32_t iqcm, int32_t itriad,
    int32_t crown_mutant, uint64_t next_gen, uint64_t* __restrict__ pt_gen, int64_t pt_gen_case_stride,
    real* __restrict__ out_emax_scale, uint8_t* __restrict__ out_eligible,
    unsigned long long* __restrict__ counters3) {
  const int32_t idx = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
  if (idx >= n_cand) return;

  const int32_t pt = cand_pt_idx[idx];
  const int32_t cs = cand_case_idx ? cand_case_idx[idx] : 0;
  const int32_t dg = case_depth_group ? case_depth_group[cs] : 0;
  const int32_t nb = mdc * msc;
  const real* const ac2_pt = ac2 + static_cast<int64_t>(cs) * ac2_case_stride + static_cast<int64_t>(pt) * nb;
  const real dep = depth[static_cast<int64_t>(dg) * depth_case_stride + pt];

  const XnlHoistPointPrep prep = xnl_hoist_input<kMutants>(
      ac2_pt, mdc, msc, dep, sigpow1, sigpow2, frintf, ddir, grav, pwtail6, pwtail7, psurf2, ptriad3,
      acupda, isurf, iqcm, itriad, crown_mutant);

  // Critique #10 P0 #3(c): NO negative-scale ambiguity; stamp pt_gen ONLY when prep.eligible is true!
  out_emax_scale[idx] = prep.eligible ? prep.emax_scale : real(1.0f);
  out_eligible[idx] = prep.eligible ? uint8_t{1} : uint8_t{0};
  if (prep.eligible) {
    if (pt_gen) pt_gen[static_cast<int64_t>(cs) * pt_gen_case_stride + pt] = next_gen;
    if (counters3) {
      atomicAdd(&counters3[0], 1ull);
      if (prep.emax_rescaled) atomicAdd(&counters3[2], 1ull);
    }
  } else {
    if (counters3) atomicAdd(&counters3[1], 1ull);
  }
  (void)cand_tab_idx;
}

#endif  // __CUDACC__

}  // namespace s2
}  // namespace swg
