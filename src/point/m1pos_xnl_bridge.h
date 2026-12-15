// ADR-0008 M1-POS Pre-Sweep XNL Hoisting Bridge & kSmemMemnl4 (FILNL3-Only) Specialization.
//
// Authority: docs/adr/ADR-0008-exact-xnl-wrt-gpu.md & docs/consortium/XNL_WRT_RESOLUTION.md.
// Frozen contracts consumed (read-only):
//   - src/phys/xnl/xnl_plan_contract.h
//   - src/point/m1pos_xnl_contract.h
//
// Architectural invariants:
//   1. Partial specialization of M1PosPointFn<..., kM1ModeFast, M1FastVariant::kSmemMemnl4> lives here
//      without editing src/phys/m1pos_point.h or touching kSmemDia / kSmemNoDia (0 register/SMEM/bit impact
//      on IQUAD=0/2!).
//   2. Pre-sweep hoisting builds exact first-visit sets F_1..F_4 per depth slot g = 0..ndepth-1 from
//      TTables::level_tasks/level_state (matching SWAN 41.51 swancom1.ftn:1741-1815, 7739-7745), sorted
//      by (tab_idx, bq_key, pt_idx) for L2 locality.
//   3. Supports B=1..64 multi-case batching, active_cases[], and both G=1 (shared depth) & G=B (distinct
//      per-case depth slots via upload_depth_slot).
//   4. Pluggable s2::XnlHoistEvalFn hook (defaulting to xnl_hoist_eval_{cpu,cuda}_default) so Lane A's
//      2-Ring CUDA evaluator drops in cleanly with 1 line at integration.
//   5. Zero cudaMalloc and zero per-iteration H2D transfers inside the solve loop on CUDA.
#pragma once
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "phys/m1pos_fast.h"
#include "phys/m1pos_point.h"
#include "phys/xnl/xnl_2ring_adapter.h"
#include "point/m1pos_case.h"
#include "point/m1pos_xnl_contract.h"
#include "s2/s2_xnl_hoist.h"

#if defined(__CUDACC__)
#include <cuda_runtime.h>
#endif

namespace swg {
namespace phys {

// =========================================================================================================
// 1. Partial Specialization: M1PosPointFn<..., kM1ModeFast, M1FastVariant::kSmemMemnl4> (FILNL3-only!)
//    Compiles ZERO DIA code/regs/workspace, uses swg::xnl_filnl3_bin_update via m1fast_impl::run_source_memnl4.
// =========================================================================================================
template <class LayoutPolicy, class FpProfile, class M, bool kMutants>
struct M1PosPointFn<LayoutPolicy, FpProfile, M, kMutants, kM1ModeFast, M1FastVariant::kSmemMemnl4> {
  using Layout = LayoutPolicy;
  using Fp = FpProfile;
  using Spill = NoSpill;
  using WorkspaceView = M1PosWorkspace<LayoutPolicy>;
  static constexpr bool kSmemResident = false;

  SWG_FN static int32_t serial_rank(const M1PosFastViews& v, int32_t task_idx) {
    return ldg_ro(&v.geom[task_idx].rank);
  }
  SWG_FN static M1PosWorkspace<LayoutPolicy> make_workspace(const M1PosFastViews& v, int32_t worker_slot, real* smem) {
    M1PosWorkspace<LayoutPolicy> mws;
    PointWorkspace<LayoutPolicy>& ws = mws.pw;
    const int32_t mdc = v.mdc, msc = v.msc, nb = v.nbins;
    real* const w = (v.slots && worker_slot >= 0 && v.slot_stride > 0)
                        ? (v.slots + static_cast<int64_t>(worker_slot) * v.slot_stride + v.slot_guard)
                        : nullptr;
    ws.slot_base = w;
    ws.slot_interior = w ? (v.slot_stride - 2 * v.slot_guard) : 0;
    ws.mdc = mdc;
    ws.msc = msc;
    ws.nbins = nb;
    mws.smem = smem;
    mws.smem_reals = smem ? v.smem_reals : 0;
    return mws;
  }
  template <class Lane>
  SWG_FN static void poison(const M1PosFastViews&, M1PosWorkspace<LayoutPolicy>& mws, Lane& lane, real qnan) {
    real* const sb = mws.pw.slot_base;
    if (sb && mws.pw.slot_interior > 0) {
      lane.for_bins(mws.pw.slot_interior, [=](int32_t i) { sb[i] = qnan; });
    }
    if (mws.smem && mws.smem_reals > 0) {
      real* const sm = mws.smem;
      lane.for_bins(mws.smem_reals, [=](int32_t i) { sm[i] = qnan; });
    }
    lane.barrier();
  }

  template <class Lane>
  SWG_M1F_NOINLINE static void phase_spredt(const M1PosFastViews* __restrict__ vp, int32_t slot, int32_t itask) {
    m1fast_impl::run_spredt<LayoutPolicy, Lane>(vp, slot, itask);
  }
  template <class Lane>
  SWG_M1F_NOINLINE static void phase_sintgrl(const M1PosFastViews* __restrict__ vp, int32_t slot, int32_t itask, real* smem) {
    m1fast_impl::run_sintgrl<LayoutPolicy, FpProfile, M, kMutants, Lane>(vp, slot, itask, smem);
  }
  template <class Lane>
  SWG_M1F_NOINLINE static void phase_wind_wcap(const M1PosFastViews* __restrict__ vp, int32_t slot, int32_t itask, real* smem) {
    m1fast_impl::run_wind_wcap<LayoutPolicy, FpProfile, M, kMutants, Lane>(vp, slot, itask, smem);
  }
  template <class Lane>
  SWG_M1F_NOINLINE static void phase_triad(const M1PosFastViews* __restrict__ vp, int32_t slot, int32_t itask, real* w, real* smem) {
    m1fast_impl::run_triad<LayoutPolicy, FpProfile, M, kMutants, Lane>(vp, slot, itask, w, smem);
  }
  template <class Lane>
  SWG_M1F_NOINLINE static void phase_source_memnl4(const M1PosFastViews* __restrict__ vp, int32_t slot, int32_t itask, const real* w,
                                                   real* smem) {
    m1fast_impl::run_source_memnl4<LayoutPolicy, FpProfile, kMutants, Lane>(vp, slot, itask, w, smem);
  }
  template <class Lane>
  SWG_M1F_NOINLINE static void phase_action(const M1PosFastViews* __restrict__ vp, int32_t slot, int32_t itask, real* smem) {
    m1fast_impl::run_action<LayoutPolicy, FpProfile, kMutants, Lane>(vp, slot, itask, smem);
  }
  template <class Lane>
  SWG_M1F_NOINLINE static void phase_strsd_solpre(const M1PosFastViews* __restrict__ vp, int32_t slot, int32_t itask, real* smem) {
    m1fast_impl::run_strsd_solpre<LayoutPolicy, FpProfile, kMutants, Lane>(vp, slot, itask, smem);
  }
  template <class Lane>
  SWG_M1F_NOINLINE static void phase_thomas(const M1PosFastViews* __restrict__ vp, int32_t slot, int32_t itask, real* smem) {
    m1fast_impl::run_thomas<LayoutPolicy, FpProfile, Lane>(vp, slot, itask, smem);
  }
  template <class Lane>
  SWG_M1F_NOINLINE static void phase_post_write(const M1PosFastViews* __restrict__ vp, int32_t slot, int32_t itask, real* smem) {
    m1fast_impl::run_post_write<LayoutPolicy, FpProfile, kMutants, Lane>(vp, slot, itask, smem);
  }
  template <class Lane>
  SWG_M1F_NOINLINE static void phase_post_dsxs(const M1PosFastViews* __restrict__ vp, int32_t slot, int32_t itask, real* smem) {
    m1fast_impl::run_post_dsxs<FpProfile, kMutants, Lane>(vp, slot, itask, smem);
  }

  template <class Lane>
  SWG_FN static void run(const M1PosFastViews& v, CaseHandle c, TaskHandle th, M1PosWorkspace<LayoutPolicy>& mws, Lane& lane) {
    const int32_t slot = c.resident_slot;
    const int32_t itask = th.task_idx;
    const int64_t d_tk = static_cast<int64_t>(slot) * v.depth_task_stride;
    const TTaskGeom& g = v.geom[d_tk + itask];
    const TTaskState& st = v.tstate[d_tk + itask];
    M1PosCaseState& cs = v.cases[slot];
    const bool lead = lane.leader();
    if (lead) lane.count_add_u64(cs.counters, kTCntTasks, 1ull);
    const int32_t st_flags = ldg_ro(&st.flags);
    if (st_flags & kTDry) {
      const int32_t nb = v.nbins;
      const int64_t np = v.npoint;
      const int64_t kown = ldg_ro(&g.k[0]) - 1;
      real* const own_p = v.ac2 + (static_cast<int64_t>(slot) * np + kown) * nb;
      lane.for_bins(nb, [=](int32_t bi) { own_p[bi] = real(0); });
      if (lead) {
        v.cols[(static_cast<int64_t>(slot) * v.ncols_dev + kColHS) * np + kown] = real(0);
        lane.count_add_u64(cs.counters, kTCntDryZeroed, 1ull);
      }
      return;
    }
    if (st_flags & kTNoUpwind) {
      if (lead) lane.count_add_u64(cs.counters, kTCntNoUpwind, 1ull);
      return;
    }
    if (st_flags & kTNoBins) {
      if (lead) lane.count_add_u64(cs.counters, kTCntNoBins, 1ull);
      return;
    }
#if defined(__CUDA_ARCH__)
    const M1PosFastViews* const vp = v.dev_self;
#else
    const M1PosFastViews* const vp = v.dev_self ? v.dev_self : &v;
#endif
    real* const w = mws.pw.slot_base;
    real* const smem = mws.smem;
    if (ldg_ro(&cs.predictor)) phase_spredt<Lane>(vp, slot, itask);
    phase_sintgrl<Lane>(vp, slot, itask, smem);
    if (ldg_ro(&cs.mp.iwind) >= 1 || ldg_ro(&cs.mp.iwcap) == 7) phase_wind_wcap<Lane>(vp, slot, itask, smem);
    {
      const int32_t itriad = ldg_ro(&cs.mp.itriad);
      if (itriad > 0 && (ldg_ro(&cs.mp.icur) == 0 || ldg_ro(&cs.iter) > 1)) {
        if (itriad == 5 && smem[kFS_Ursell] < ldg_ro(&cs.mp.triad.ptriad[4])) {
          if (lead) lane.count_add_u64(cs.counters, kM1CntTriadSkipped, 1ull);
        } else {
          phase_triad<Lane>(vp, slot, itask, w, smem);
        }
      }
    }
    phase_source_memnl4<Lane>(vp, slot, itask, w, smem);
    phase_action<Lane>(vp, slot, itask, smem);
    phase_strsd_solpre<Lane>(vp, slot, itask, smem);
    phase_thomas<Lane>(vp, slot, itask, smem);
    phase_post_write<Lane>(vp, slot, itask, smem);
    if (ldg_ro(&cs.mp.dsxs_fast) != 0) phase_post_dsxs<Lane>(vp, slot, itask, smem);
  }
};

}  // namespace phys

// =========================================================================================================
// 2. Host First-Visit Sets F_1..F_4 per Depth Slot (matches SWAN 41.51 swancom1.ftn:1741-1815, 7739-7745)
// =========================================================================================================
struct M1PosXnlDepthEntry {
  int32_t pt_idx = 0;   // 0-based grid point index (k1 - 1)
  int32_t tab_idx = -1; // -1 => shallow (< q_mindepth -> zero MEMNL4), >= 0 => xnl_db table index
  int32_t bq_key = 99999;
};

struct M1PosXnlDepthPlan {
  std::vector<M1PosXnlDepthEntry> sets[4];
  int32_t max_set_len = 0;
  bool valid = false;
};

template <bool kMutants = false>
inline phys::xnl::XnlPlanStatus m1pos_build_xnl_depth_plan(const M1PosTables& tab,
                                                           const phys::xnl::XnlRingPlanHost& plan,
                                                           const phys::xnl::XnlConfig& cfg, int32_t crown_mutant,
                                                           M1PosXnlDepthPlan* out, std::string* err) {
  using phys::xnl::XnlPlanStatus;
  if (!out) {
    if (err) *err = "m1pos_build_xnl_depth_plan: null out";
    return XnlPlanStatus::kRuntimeError;
  }
  *out = M1PosXnlDepthPlan{};
  if (!phys::xnl::xnl_crown_strict_admissible(cfg) || plan.empty()) {
    if (err) *err = "m1pos_build_xnl_depth_plan: XnlConfig inadmissible or empty XnlRingPlanHost";
    return XnlPlanStatus::kRefusedSearchGrid;
  }
  const int32_t np = tab.t.npoint;
  const int32_t mxc = tab.base.mxc;

  // R1 (Astra A1 / Fable A1): run THIS slot's own serial grid-order depth scan over dep2[1..np-1]
  // to determine the exact SWAN first-raw-depth bits for each quantized bq_key (IQUAD=53 provenance!).
  std::unordered_map<int32_t, uint32_t> slot_first_raw_bits;
  const bool exact_raw_match =
      (cfg.iquad == 3) && !(kMutants && crown_mutant == phys::xnl::kXnlCrownMutSwapFirstRawDepth);
  if (exact_raw_match && static_cast<int32_t>(tab.dep2.size()) >= np) {
    for (int32_t k0 = 1; k0 < np; ++k0) {
      const real d_raw = tab.dep2[static_cast<size_t>(k0)];
      if (d_raw < cfg.q_mindepth) continue;
      real s_dep_tmp = cfg.q_maxdepth;
      const int32_t kkey = phys::xnl::xnl_quantize_depth(cfg.iq_disp, d_raw, cfg.q_dstep, cfg.q_maxdepth, &s_dep_tmp);
      slot_first_raw_bits.emplace(kkey, math::detail::f32_to_u32(d_raw));
    }
  }

  for (int32_t s = 0; s < 4; ++s) {
    if constexpr (kMutants) {
      if (crown_mutant == phys::xnl::kXnlCrownMutSkipBndStrip && s > 0) continue;
    } else {
      (void)crown_mutant;
    }
    const auto& ltk = tab.t.level_tasks[s];
    const auto& lst = tab.t.level_state[s];
    if (ltk.size() != lst.size()) {
      if (err) *err = "m1pos_build_xnl_depth_plan: level_tasks / level_state size mismatch";
      return XnlPlanStatus::kRuntimeError;
    }
    for (size_t i = 0; i < ltk.size(); ++i) {
      if ((lst[i].flags & (kTDry | kTNoUpwind | kTNoBins)) != 0) continue;
      const int32_t k1 = ltk[i].k[0];
      if (k1 <= 1 || k1 > np) continue;
      if (!phys::xnl::xnl_should_recompute(2, s + 1, ltk[i].ix, ltk[i].iy, mxc, /*oned=*/false)) continue;
      const int32_t k0 = k1 - 1;
      const real dep = tab.dep2[static_cast<size_t>(k0)];
      const real eff_depth = (cfg.iquad == 1 || cfg.iquad == 2) ? cfg.q_maxdepth : dep;
      int32_t ti = -1;
      int32_t key = -1;
      if (eff_depth >= cfg.q_mindepth) {
        if (exact_raw_match) {
          real s_dep_probe = cfg.q_maxdepth;
          const int32_t probe_key =
              phys::xnl::xnl_quantize_depth(cfg.iq_disp, dep, cfg.q_dstep, cfg.q_maxdepth, &s_dep_probe);
          const auto fit = slot_first_raw_bits.find(probe_key);
          if (fit == slot_first_raw_bits.end()) {
            if (err) *err = "m1pos_build_xnl_depth_plan: missing serial first-raw-depth scan entry";
            return XnlPlanStatus::kInvalidDepthKey;
          }
          ti = plan.find_table_index_exact(dep, fit->second);
        } else {
          ti = plan.find_table_index(dep);
        }
        if (ti < 0) {
          if (err) {
            *err = "m1pos_build_xnl_depth_plan: depth dep=" + std::to_string(dep) +
                   " (exact bq_key + first_raw_depth_bits) not found in resident 2-Ring XnlRingPlanHost "
                   "(pass per-group depths via xnl_extra_depth_groups / xnl_extra_depths for heterogeneous G=B IQUAD=53)";
          }
          return XnlPlanStatus::kInvalidDepthKey;
        }
        key = plan.tables[static_cast<size_t>(ti)].bq_key;
      }
      out->sets[s].push_back(M1PosXnlDepthEntry{k0, ti, key});
    }
    std::sort(out->sets[s].begin(), out->sets[s].end(), [](const M1PosXnlDepthEntry& a, const M1PosXnlDepthEntry& b) {
      if (a.tab_idx != b.tab_idx) return a.tab_idx < b.tab_idx;
      if (a.bq_key != b.bq_key) return a.bq_key < b.bq_key;
      return a.pt_idx < b.pt_idx;
    });
    const int32_t sz = static_cast<int32_t>(out->sets[s].size());
    if (sz > out->max_set_len) out->max_set_len = sz;
  }
  out->valid = true;
  return XnlPlanStatus::kOk;
}

// =========================================================================================================
// 3. CPU Pre-Sweep Hoist Driver for M1-POS (Lane A 2-Ring default; multi-case active_cases[], G=1 or G=B)
// =========================================================================================================
struct M1PosXnlCpuState {
  std::vector<M1PosXnlDepthPlan> depth_plans;  // [ndepth]
  std::vector<real> spcsig_copy;               // [msc] host copy for validation mutant plan rebuilds
  std::unique_ptr<phys::xnl::XnlRingPlanHost> mut_plan;
  std::shared_ptr<const phys::xnl::XnlRingPlanHost> active_plan_owner;
  const phys::xnl::XnlRingPlanHost* active_plan = nullptr;
  phys::xnl::Xnl2RingCpuAdapter default_ctx{};
  std::vector<int32_t> work_pt, work_case, work_tab, case_dg;
  std::vector<real> work_scale;
  std::vector<uint32_t> work_ev;
  std::vector<uint64_t> pt_gen;  // [cap * np] stamped with monotonic hoist generation ONLY for eligible points
  uint64_t generation = 0;
  int32_t crown_mutant = phys::xnl::kXnlCrownMutNone;
  bool force_stale_gen = false;
  s2::XnlHoistEvalFn custom_eval_fn = nullptr;
  void* custom_eval_ctx = nullptr;

  bool init(const M1PosTables& tab, int32_t ndepth, int32_t cap, bool enable_mutants, const real* spcsig,
            std::string* err) {
    depth_plans.clear();
    mut_plan.reset();
    active_plan_owner = tab.xnl_ring_plan;
    active_plan = active_plan_owner.get();
    if (!active_plan || active_plan->empty()) {
      if (err) *err = "M1PosXnlCpuState::init: missing or empty XnlRingPlanHost";
      return false;
    }
    if (!spcsig) {
      if (err) *err = "M1PosXnlCpuState::init: null spcsig";
      return false;
    }
    spcsig_copy.assign(spcsig, spcsig + tab.t.msc);
    default_ctx = phys::xnl::Xnl2RingCpuAdapter{};
    if (default_ctx.init(active_plan, false, err) != phys::xnl::XnlPlanStatus::kOk) return false;
    generation = 0;

    const int32_t cap_a = (cap > 0 ? cap : 1);
    case_dg.resize(static_cast<size_t>(cap_a), 0);
    for (int32_t c = 0; c < cap; ++c) case_dg[static_cast<size_t>(c)] = (ndepth > 1) ? c : 0;
    pt_gen.assign(static_cast<size_t>(cap_a) * static_cast<size_t>(tab.t.npoint), 0ull);

    depth_plans.resize(static_cast<size_t>(ndepth > 1 ? ndepth : 1));
    M1PosXnlDepthPlan base_plan{};
    const phys::xnl::XnlPlanStatus st =
        enable_mutants ? m1pos_build_xnl_depth_plan<true>(tab, *active_plan, tab.xnl_cfg, crown_mutant, &base_plan, err)
                       : m1pos_build_xnl_depth_plan<false>(tab, *active_plan, tab.xnl_cfg, 0, &base_plan, err);
    if (st != phys::xnl::XnlPlanStatus::kOk) return false;
    for (auto& dp : depth_plans) dp = base_plan;
    const size_t max_w_cpu = static_cast<size_t>(cap_a) * static_cast<size_t>(tab.t.npoint > 0 ? tab.t.npoint : 1);
    work_pt.reserve(max_w_cpu);
    work_case.reserve(max_w_cpu);
    work_tab.reserve(max_w_cpu);
    work_scale.reserve(max_w_cpu);
    work_ev.reserve(max_w_cpu);
    return true;
  }
};

template <bool kMutants>
inline bool m1pos_xnl_hoist_cpu(M1PosXnlCpuState& xs, const M1PosTables& tab, const M1PosParams& mp, int32_t iter,
                                int32_t sweep0, int32_t ndepth, const int32_t* active_cases, int32_t nactive,
                                const real* ac2, const real* dep2, const real* sigpow6, real* memnl4,
                                std::string* err) {
  const int32_t np = tab.t.npoint;
  const int32_t mdc = tab.t.mdc;
  const int32_t msc = tab.t.msc;
  const int32_t nb = mdc * msc;
  const real* const sp1 = sigpow6;
  const real* const sp2 = sigpow6 + msc;

  xs.work_pt.clear();
  xs.work_case.clear();
  xs.work_tab.clear();
  xs.work_scale.clear();

  (void)iter;
  xs.generation += 1ull;
  const uint64_t gen_stamp = xs.generation;  // Fable B3: monotonic per-executor hoist generation (never wraps across NSTATC steps!)
  for (int32_t a = 0; a < nactive; ++a) {
    const int32_t cs = active_cases[a];
    const int32_t dg = (ndepth > 1) ? cs : 0;
    const auto& entries = xs.depth_plans[static_cast<size_t>(dg)].sets[sweep0];
    const real* const ac2_c = ac2 + static_cast<int64_t>(cs) * np * nb;
    const real* const dep_g = dep2 + static_cast<int64_t>(dg) * np;
    for (const M1PosXnlDepthEntry& e : entries) {
      const int32_t k0 = e.pt_idx;
      const XnlHoistPointPrep prep = s2::xnl_hoist_input<kMutants>(
          ac2_c + static_cast<int64_t>(k0) * nb, mdc, msc, dep_g[k0], sp1, sp2, mp.frintf, mp.ddir, mp.grav,
          mp.pwtail6, mp.pwtail7, mp.psurf2, mp.triad.ptriad[2], /*acupda=*/1, mp.isurf, /*iqcm=*/0, mp.itriad,
          xs.crown_mutant);
      if (!prep.eligible) continue;  // Critique #10 P0 #3(c): NEVER stamp pt_gen for skipped points!
      xs.pt_gen[static_cast<size_t>(cs) * static_cast<size_t>(np) + static_cast<size_t>(k0)] = gen_stamp;
      xs.work_pt.push_back(k0);
      xs.work_case.push_back(cs);
      xs.work_tab.push_back(e.tab_idx);
      xs.work_scale.push_back(prep.emax_scale);
    }
  }

  const int32_t nw = static_cast<int32_t>(xs.work_pt.size());
  if (nw == 0) return true;

  xs.work_ev.assign(static_cast<size_t>(nw), 0u);
  phys::xnl::XnlHoistLaunchArgs args{};
  args.n_work = nw;
  args.work_pt_idx = xs.work_pt.data();
  args.work_case_idx = xs.work_case.data();
  args.work_table_idx = xs.work_tab.data();
  args.ac2 = ac2;
  args.memnl4 = memnl4;
  args.ac2_case_stride = static_cast<int64_t>(np) * nb;
  args.memnl4_case_stride = static_cast<int64_t>(np) * nb;
  args.depth = dep2;
  args.depth_case_stride = np;
  args.case_depth_group = (ndepth > 1) ? xs.case_dg.data() : nullptr;
  args.work_emax_scale = xs.work_scale.data();
  args.work_events = xs.work_ev.data();
  args.mutant = kMutants ? xs.crown_mutant : phys::xnl::kXnlCrownMutNone;
  args.elide_dead_tail = (tab.xnl_cfg.iq_tail == 1);

  const s2::XnlHoistEvalFn fn =
      xs.custom_eval_fn ? xs.custom_eval_fn : &phys::xnl::Xnl2RingCpuAdapter::eval_hook<kMutants>;
  void* const ctx = xs.custom_eval_fn ? xs.custom_eval_ctx : static_cast<void*>(&xs.default_ctx);
  return fn(args, ctx, nullptr, err) == phys::xnl::XnlPlanStatus::kOk;
}

// =========================================================================================================
// 4. CUDA Pre-Sweep Hoist State & Driver for M1-POS (Lane A 2-Ring default, 0 B/pt scratch, 0 loop cudaMalloc!)
// =========================================================================================================
#if defined(__CUDACC__)

// 1-thread kernel updating M1PosFastViews::xnl_memnl4 & xnl_pt_gen on device without H2D inside solve loop.
static __global__ void m1_set_xnl_view_kernel(phys::M1PosFastViews* dv, const real* memnl4, int64_t case_stride,
                                              uint64_t gen, uint64_t expected_gen, int32_t iquad,
                                              phys::xnl::XnlMode mode, bool active, int32_t crown_mutant,
                                              const uint64_t* pt_gen) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  dv->xnl_memnl4.memnl4 = memnl4;
  dv->xnl_memnl4.case_stride = case_stride;
  dv->xnl_memnl4.generation = gen;
  dv->xnl_memnl4.iquad = iquad;
  dv->xnl_memnl4.mode = mode;
  dv->xnl_memnl4.active = active;
  dv->xnl_expected_gen = expected_gen;
  dv->xnl_crown_mutant = crown_mutant;
  dv->xnl_pt_gen = pt_gen;
}

struct M1PosXnlCudaState {
  std::vector<M1PosXnlDepthPlan> depth_plans;  // [ndepth]
  std::vector<real> spcsig_copy;               // [msc] host copy for validation mutant plan rebuilds
  std::unique_ptr<phys::xnl::XnlRingPlanHost> mut_plan;
  std::shared_ptr<const phys::xnl::XnlRingPlanHost> active_plan_owner;
  const phys::xnl::XnlRingPlanHost* active_plan = nullptr;
  phys::xnl::Xnl2RingCudaAdapter default_ctx{};

  int32_t* d_case_dg = nullptr;
  int32_t* d_work_pt[4] = {nullptr, nullptr, nullptr, nullptr};
  int32_t* d_work_case[4] = {nullptr, nullptr, nullptr, nullptr};
  int32_t* d_work_tab[4] = {nullptr, nullptr, nullptr, nullptr};
  real* d_work_scale = nullptr;
  uint8_t* d_work_elig = nullptr;
  uint32_t* d_work_ev = nullptr;
  uint64_t* d_pt_gen = nullptr;  // [cap * np] per-point iter stamped ONLY for eligible hoisted points
  size_t pt_gen_count = 0u;
  int32_t work_cap = 0;          // max items per sweep across all cases (<= cap * np)
  int32_t cur_nwork[4] = {0, 0, 0, 0};
  struct WorkItem {
    int32_t tab_idx;
    int32_t bq_key;
    int32_t cs;
    int32_t pt;
  };
  std::vector<WorkItem> h_items;
  std::vector<int32_t> h_pt_buf, h_cs_buf, h_tb_buf;
  bool worklist_dirty = true;

  uint64_t generation = 0;
  int32_t crown_mutant = phys::xnl::kXnlCrownMutNone;
  bool force_stale_gen = false;
  s2::XnlHoistEvalFn custom_eval_fn = nullptr;
  void* custom_eval_ctx = nullptr;

  M1PosXnlCudaState() = default;
  ~M1PosXnlCudaState() { release(); }
  M1PosXnlCudaState(const M1PosXnlCudaState&) = delete;
  M1PosXnlCudaState& operator=(const M1PosXnlCudaState&) = delete;

  void release() {
    default_ctx.release();
    mut_plan.reset();
    active_plan_owner.reset();
    active_plan = nullptr;
    depth_plans.clear();
    auto freep = [](auto*& p) {
      if (p) {
        cudaFree(p);
        p = nullptr;
      }
    };
    freep(d_case_dg);
    for (int s = 0; s < 4; ++s) {
      freep(d_work_pt[s]);
      freep(d_work_case[s]);
      freep(d_work_tab[s]);
      cur_nwork[s] = 0;
    }
    freep(d_work_scale);
    freep(d_work_elig);
    freep(d_work_ev);
    freep(d_pt_gen);
    pt_gen_count = 0u;
    work_cap = 0;
    worklist_dirty = true;
    generation = 0;
  }

  static uint64_t estimate_extra_vram(const M1PosTables& tab, int32_t cap) {
    const uint64_t np = static_cast<uint64_t>(tab.t.npoint > 0 ? tab.t.npoint : 1);
    const uint64_t max_w = static_cast<uint64_t>(cap > 0 ? cap : 1) * np;
    // 0 B/pt global pair scratch! Only resident 2-Ring slab + worklist + pt_gen + case_dg.
    const uint64_t wl_b =
        max_w * (12ull * sizeof(int32_t) + sizeof(real) + sizeof(uint8_t) + sizeof(uint32_t) + sizeof(uint64_t)) +
        static_cast<uint64_t>(cap > 0 ? cap : 1) * sizeof(int32_t);
    return tab.xnl_plan_bytes + wl_b;
  }

  bool init(const M1PosTables& tab, int32_t ndepth, int32_t cap, bool enable_mutants, const real* h_spcsig,
            cudaStream_t stream, std::string* err) {
    release();
    if (!tab.xnl_ring_plan || tab.xnl_ring_plan->empty()) {
      if (err) *err = "m1pos_xnl_cuda: missing or empty XnlRingPlanHost";
      return false;
    }
    active_plan_owner = tab.xnl_ring_plan;
    active_plan = active_plan_owner.get();
    if (!h_spcsig) {
      if (err) *err = "m1pos_xnl_cuda: null spcsig";
      return false;
    }
    spcsig_copy.assign(h_spcsig, h_spcsig + tab.t.msc);
    const int32_t np = tab.t.npoint;

    auto alloc = [&](auto*& p, size_t n, const char* tag) -> bool {
      const cudaError_t e = cudaMalloc(&p, (n > 0 ? n : 1) * sizeof(*p));
      if (e != cudaSuccess) {
        if (err) *err = std::string("m1pos_xnl_cuda malloc ") + tag + ": " + cudaGetErrorString(e);
        return false;
      }
      return true;
    };

    std::vector<int32_t> h_dg(static_cast<size_t>(cap > 0 ? cap : 1), 0);
    for (int32_t c = 0; c < cap; ++c) h_dg[static_cast<size_t>(c)] = (ndepth > 1) ? c : 0;
    if (!alloc(d_case_dg, h_dg.size(), "case_dg")) { release(); return false; }
    if (cudaMemcpyAsync(d_case_dg, h_dg.data(), h_dg.size() * sizeof(int32_t),
                        cudaMemcpyHostToDevice, stream) != cudaSuccess) {
      if (err) *err = "m1pos_xnl_cuda H2D case_dg failed";
      release();
      return false;
    }

    depth_plans.resize(static_cast<size_t>(ndepth > 1 ? ndepth : 1));
    M1PosXnlDepthPlan base_plan{};
    const phys::xnl::XnlPlanStatus st =
        enable_mutants ? m1pos_build_xnl_depth_plan<true>(tab, *active_plan, tab.xnl_cfg, crown_mutant, &base_plan, err)
                       : m1pos_build_xnl_depth_plan<false>(tab, *active_plan, tab.xnl_cfg, 0, &base_plan, err);
    if (st != phys::xnl::XnlPlanStatus::kOk) {
      release();
      return false;
    }
    for (auto& dp : depth_plans) dp = base_plan;

    // Pre-allocate full worklist & pt_gen capacity [cap * np] so upload_depth_slot / set_active never call cudaMalloc!
    work_cap = (cap > 0 ? cap : 1) * (np > 0 ? np : 1);
    pt_gen_count = static_cast<size_t>(work_cap);
    for (int s = 0; s < 4; ++s) {
      if (!alloc(d_work_pt[s], static_cast<size_t>(work_cap), "work_pt") ||
          !alloc(d_work_case[s], static_cast<size_t>(work_cap), "work_case") ||
          !alloc(d_work_tab[s], static_cast<size_t>(work_cap), "work_tab")) {
        release();
        return false;
      }
    }
    if (!alloc(d_work_scale, static_cast<size_t>(work_cap), "work_scale") ||
        !alloc(d_work_elig, static_cast<size_t>(work_cap), "work_elig") ||
        !alloc(d_work_ev, static_cast<size_t>(work_cap), "work_ev") ||
        !alloc(d_pt_gen, pt_gen_count, "pt_gen")) {
      release();
      return false;
    }
    h_items.reserve(static_cast<size_t>(work_cap));
    h_pt_buf.reserve(static_cast<size_t>(work_cap));
    h_cs_buf.reserve(static_cast<size_t>(work_cap));
    h_tb_buf.reserve(static_cast<size_t>(work_cap));
    if (cudaMemsetAsync(d_pt_gen, 0, pt_gen_count * sizeof(uint64_t), stream) != cudaSuccess) {
      if (err) *err = "m1pos_xnl_cuda memset pt_gen failed";
      release();
      return false;
    }

    const phys::xnl::XnlPlanStatus ist = default_ctx.init_from_host_plan(*active_plan, enable_mutants, 0u, err);
    if (ist != phys::xnl::XnlPlanStatus::kOk) {
      release();
      return false;
    }
    default_ctx.set_work_eligible(d_work_elig);
    worklist_dirty = true;
    return true;
  }

  bool clear_runtime_state(cudaStream_t stream, std::string* err) {
    // Keep generation monotonic across steps/clears so NSTATC step n+1 never wraps onto an earlier step's stamp (Fable B3).
    if (d_pt_gen && pt_gen_count > 0u) {
      if (cudaMemsetAsync(d_pt_gen, 0, pt_gen_count * sizeof(uint64_t), stream) != cudaSuccess) {
        if (err) *err = "m1pos_xnl_cuda clear pt_gen failed";
        return false;
      }
    }
    return default_ctx.reset_crown_events(static_cast<void*>(stream), err) == phys::xnl::XnlPlanStatus::kOk;
  }

  bool sync_worklists_if_dirty(int32_t ndepth, const int32_t* active_cases, int32_t nactive, cudaStream_t stream,
                               std::string* err) {
    if (!worklist_dirty) return true;
    for (int s = 0; s < 4; ++s) {
      h_items.clear();
      for (int32_t a = 0; a < nactive; ++a) {
        const int32_t cs = active_cases[a];
        const int32_t dg = (ndepth > 1) ? cs : 0;
        const auto& entries = depth_plans[static_cast<size_t>(dg)].sets[s];
        for (const auto& e : entries) h_items.push_back(WorkItem{e.tab_idx, e.bq_key, cs, e.pt_idx});
      }
      std::sort(h_items.begin(), h_items.end(), [](const WorkItem& a, const WorkItem& b) {
        if (a.tab_idx != b.tab_idx) return a.tab_idx < b.tab_idx;
        if (a.bq_key != b.bq_key) return a.bq_key < b.bq_key;
        if (a.cs != b.cs) return a.cs < b.cs;
        return a.pt < b.pt;
      });
      const int32_t nw = static_cast<int32_t>(h_items.size());
      cur_nwork[s] = nw;
      if (nw > work_cap) {
        if (err) *err = "m1pos_xnl_cuda: worklist exceeds pre-allocated capacity";
        return false;
      }
      if (nw == 0) continue;
      h_pt_buf.resize(static_cast<size_t>(nw));
      h_cs_buf.resize(static_cast<size_t>(nw));
      h_tb_buf.resize(static_cast<size_t>(nw));
      for (int32_t i = 0; i < nw; ++i) {
        h_pt_buf[static_cast<size_t>(i)] = h_items[static_cast<size_t>(i)].pt;
        h_cs_buf[static_cast<size_t>(i)] = h_items[static_cast<size_t>(i)].cs;
        h_tb_buf[static_cast<size_t>(i)] = h_items[static_cast<size_t>(i)].tab_idx;
      }
      const size_t bytes = static_cast<size_t>(nw) * sizeof(int32_t);
      if (cudaMemcpyAsync(d_work_pt[s], h_pt_buf.data(), bytes, cudaMemcpyHostToDevice, stream) != cudaSuccess ||
          cudaMemcpyAsync(d_work_case[s], h_cs_buf.data(), bytes, cudaMemcpyHostToDevice, stream) != cudaSuccess ||
          cudaMemcpyAsync(d_work_tab[s], h_tb_buf.data(), bytes, cudaMemcpyHostToDevice, stream) != cudaSuccess) {
        if (err) *err = "m1pos_xnl_cuda: H2D worklist upload failed";
        return false;
      }
    }
    worklist_dirty = false;
    return true;
  }
};

template <bool kMutants>
inline bool m1pos_xnl_hoist_cuda(M1PosXnlCudaState& xs, const M1PosTables& tab, const M1PosParams& mp, int32_t iter,
                                 int32_t sweep0, int32_t ndepth, const int32_t* active_cases, int32_t nactive,
                                 const real* d_ac2, const real* d_dep2, const real* d_sigpow6, real* d_memnl4,
                                 cudaStream_t stream, std::string* err) {
  if (!xs.sync_worklists_if_dirty(ndepth, active_cases, nactive, stream, err)) return false;
  xs.generation += 1ull;
  const int32_t nw = xs.cur_nwork[sweep0];
  if (nw <= 0) return true;

  (void)iter;
  const int32_t np = tab.t.npoint;
  const int32_t mdc = tab.t.mdc;
  const int32_t msc = tab.t.msc;
  const int32_t nb = mdc * msc;
  const int32_t g_prep = (nw + 127) / 128;
  const uint64_t gen_stamp = xs.generation;  // Fable B3: monotonic per-executor hoist generation
  s2::k_xnl_hoist_prep_points<kMutants><<<static_cast<unsigned>(g_prep), 128, 0, stream>>>(
      nw, xs.d_work_pt[sweep0], xs.d_work_case[sweep0], xs.d_work_tab[sweep0],
      (ndepth > 1) ? xs.d_case_dg : nullptr, d_ac2, static_cast<int64_t>(np) * nb, d_dep2, np, d_sigpow6,
      d_sigpow6 + msc, mdc, msc, mp.frintf, mp.ddir, mp.grav, mp.pwtail6, mp.pwtail7, mp.psurf2, mp.triad.ptriad[2],
      /*acupda=*/1, mp.isurf, /*iqcm=*/0, mp.itriad, xs.crown_mutant, gen_stamp, xs.d_pt_gen, np, xs.d_work_scale,
      xs.d_work_elig, nullptr);

  phys::xnl::XnlHoistLaunchArgs args{};
  args.n_work = nw;
  args.work_pt_idx = xs.d_work_pt[sweep0];
  args.work_case_idx = xs.d_work_case[sweep0];
  args.work_table_idx = xs.d_work_tab[sweep0];
  args.ac2 = d_ac2;
  args.memnl4 = d_memnl4;
  args.ac2_case_stride = static_cast<int64_t>(np) * nb;
  args.memnl4_case_stride = static_cast<int64_t>(np) * nb;
  args.depth = d_dep2;
  args.depth_case_stride = np;
  args.case_depth_group = (ndepth > 1) ? xs.d_case_dg : nullptr;
  args.work_emax_scale = xs.d_work_scale;
  args.work_events = xs.d_work_ev;
  args.mutant = kMutants ? xs.crown_mutant : phys::xnl::kXnlCrownMutNone;
  args.elide_dead_tail = (tab.xnl_cfg.iq_tail == 1);

  const s2::XnlHoistEvalFn fn =
      xs.custom_eval_fn ? xs.custom_eval_fn : &phys::xnl::Xnl2RingCudaAdapter::eval_hook;
  void* const ctx = xs.custom_eval_fn ? xs.custom_eval_ctx : static_cast<void*>(&xs.default_ctx);
  return fn(args, ctx, static_cast<void*>(stream), err) == phys::xnl::XnlPlanStatus::kOk;
}

#endif  // __CUDACC__

}  // namespace swg
