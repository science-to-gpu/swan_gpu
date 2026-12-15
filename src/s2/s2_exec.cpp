// Stage-2 Full-SWAN Structured Executor — CPU backend (single-source parity with CUDA backend).
// Integrates ALL 69 structured release-2-full options (SP-C/D/F/G/H + XNL 4/8/51..53 + QCM/GEN4 +
// SETUP 1/2 + SURFBEAT LSRFB=1).
// Lane stage2-s2-structured (M-S2W1; compiled with -ffp-contract=off).
#include "s2/s2_exec.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <vector>

#include "abi/swg_xnl_mode.h"
#include "core/lane.h"
#include "phys/setup_solver/setup2d.h"
#include "phys/setup_solver/surfbeat.h"
#include "s2/s2_case.h"
#include "s2/s2_point.h"
#include "s2/s2_xnl_hoist.h"
#include "sched/sched.h"

#ifndef SWG_S2_MUTANTS
#define SWG_S2_MUTANTS 0
#endif

namespace swg {
namespace s2 {

namespace {

// Shared body of the public (fully revalidating) and the prepared entries. The caller has admitted `c` and the
// step state `in` (s2_admissible / s2_step_admissible); the step state is copied into transactional buffers and
// `state` / `log` are written only when the solve completes cleanly.
bool s2_solve_cpu_impl(const S2Case& c, const S2StepInput& in, const S2XnlRunOptions& xopt, S2State* state,
                       S2IterLog* log, std::string* err, uint32_t perm_seed) {
  const auto t0 = std::chrono::steady_clock::now();
  const S2Params& p = c.p;
  const bool has_qcm = (p.iqcm > 0 || p.igen == 4);
  const bool has_xnl = (p.iquad == 51 || p.iquad == 52 || p.iquad == 53);
  constexpr bool kM = (SWG_S2_MUTANTS != 0);

  const int32_t eff_crown_mutant =
      (xopt.crown_mutant != phys::xnl::kXnlCrownMutNone) ? xopt.crown_mutant : p.xnl_crown_mutant;
  if (!kM && eff_crown_mutant != phys::xnl::kXnlCrownMutNone) {
    if (err) *err = "s2_solve_cpu: crown mutants are compiled out of release build";
    return false;
  }

  // ADR-0008 explicit fail-closed SWG_XNL_MODE & SWG_XNL_LAG validation BEFORE touching state.
  abi::XnlModeConfig xnl_mode_cfg{};
  if (has_xnl) {
    const char* mode_s = xopt.mode_override ? xopt.mode_override : std::getenv("SWG_XNL_MODE");
    const char* lag_s = xopt.lag_override ? xopt.lag_override : std::getenv("SWG_XNL_LAG");
    const phys::xnl::XnlPlanStatus ms = abi::parse_xnl_env_options<kM>(
        mode_s, lag_s, p.nstatc == 0, xopt.allow_fast_opt_in, eff_crown_mutant, &xnl_mode_cfg, err);
    if (ms != phys::xnl::XnlPlanStatus::kOk) return false;
    if (xnl_mode_cfg.mode == phys::xnl::XnlMode::kFast) {
      if (err) {
        *err = (p.iquad == 53)
                   ? "SWG_XNL_MODE=fast refused fail-closed for IQUAD=53: F4 Froude ladder fails G2 against M1(h_exact) "
                     "due to SWAN 0.01 m q_symmetry cliffs (research-only in tests/xnl_fast)"
                   : "SWG_XNL_MODE=fast refused fail-closed in S2 solver: Deep F1+F2 achieves ~1.68x single-eval vs "
                     "real 38 us/pt Mode-1 2-Ring (< 3.0x G3 threshold; standalone research in tests/xnl_fast)";
      }
      return false;
    }
  }

  // Build XNL host view arrays if active
  int32_t max_xnl_pairs = 0;
  std::vector<phys::xnl::XnlSpectralView> xnl_specs;
  std::vector<phys::xnl::XnlTableView> xnl_tables;
  std::vector<phys::xnl::XnlPairScheduleView> xnl_scheds;
  if (has_xnl) {
    const size_t nt = c.xnl_db.tables.size();
    xnl_specs.resize(nt);
    xnl_tables.resize(nt);
    xnl_scheds.resize(nt);
    for (size_t i = 0; i < nt; ++i) {
      xnl_specs[i] = s2_bound_xnl_spec(c.xnl_db.grid_specs[i]);
      xnl_tables[i] = c.xnl_db.tables[i].view();
      xnl_scheds[i] = c.xnl_db.schedules[i].view();
      if (xnl_scheds[i].n_pairs > max_xnl_pairs) max_xnl_pairs = xnl_scheds[i].n_pairs;
    }
  }

  // Build exact first-visit hoisting plan F_1..F_4 (sorted by depth key for L2 locality) when admissible.
  // Keep in-level fallback when SETUP mutates depth between iterations (p.lsetup != 0) or ring plan unavailable.
  phys::xnl::XnlRingPlanHost mut_ring_plan{};
  const phys::xnl::XnlRingPlanHost* active_ring_plan = c.xnl_ring_plan.get();
  if constexpr (kM) {
    if (has_xnl && active_ring_plan && phys::xnl::xnl_mutant_affects_plan_build(eff_crown_mutant)) {
      const real* const dep2_in = in.compda + static_cast<size_t>(p.jdp2) * static_cast<size_t>(p.mcgrd);
      const phys::xnl::XnlPlanStatus mst = mut_ring_plan.build<true>(
          p.xnl_cfg, c.spcsig.data(), c.spcdir.data(), p.msc, p.mdc, dep2_in + 1, p.mcgrd - 1, eff_crown_mutant);
      if (mst != phys::xnl::XnlPlanStatus::kOk) {
        if (err) *err = "s2_solve_cpu: mutant XnlRingPlanHost::build failed";
        return false;
      }
      active_ring_plan = &mut_ring_plan;
    }
  }
  S2XnlHoistPlan hoist_plan{};
  const bool hoist_candidate = has_xnl && xopt.enable_hoist && (p.kreptx == 0) && (p.lsetup == 0) &&
                               (p.idiffr == 0) && (active_ring_plan != nullptr) &&
                               phys::xnl::xnl_crown_strict_admissible(p.xnl_cfg);
  if (hoist_candidate) {
    const phys::xnl::XnlPlanStatus hp =
        s2_build_xnl_hoist_plan<kM>(c, in.compda, eff_crown_mutant, &hoist_plan, err, active_ring_plan);
    if (hp != phys::xnl::XnlPlanStatus::kOk) return false;
  }
  const bool precor_flag = (p.iwind >= 3 && p.nstatc == 0 && p.icond != 4);
  const bool lpredt_hits_xnl = (p.icond != 4 && p.nstatc == 0 && !precor_flag);
  const bool need_inlevel_xnl = has_xnl && (!hoist_plan.valid || xopt.enable_shadow || lpredt_hits_xnl);

  const phys::qcm::QcmConst bound_qcm = s2_bound_qcm(c);
  const std::vector<phys::ObstacleDesc> bound_obsts = s2_bound_obsts(c);

  const S2WsLayout ws = s2_build_ws_layout(
      p, has_qcm ? &bound_qcm : nullptr,
      c.dia4_comps.empty() ? nullptr : c.dia4_comps.data(),
      static_cast<int32_t>(c.dia4_comps.size()), max_xnl_pairs, need_inlevel_xnl);

  // Transactional local buffers (caller `state` untouched until solve succeeds cleanly)
  std::vector<real> ac2_buf(in.ac2, in.ac2 + in.nac2);
  std::vector<real> compda_buf(in.compda, in.compda + in.ncompda);
  S2IterLog log_buf;
  std::vector<real> setpda_buf((p.lsetup > 0) ? static_cast<size_t>(p.mcgrd) * phys::setup::kMstpda : 0,
                               real(0.0f));

  // SLOT1.ZERO: explicitly zero dry sentinel KGRPNT == 1 in AC2 and COMPDA(1, JHS)
  for (int32_t b = 0; b < p.nb; ++b) ac2_buf[static_cast<size_t>(b)] = real(0.0f);
  if (p.jhs >= 0) compda_buf[static_cast<size_t>(p.jhs) * static_cast<size_t>(p.mcgrd) + 0] = real(0.0f);

  const int32_t mc = p.mcgrd;
  const size_t nac = static_cast<size_t>(mc) * static_cast<size_t>(p.nb);

  // Persistent auxiliary arrays across sweeps / iterations
  std::vector<real> urmstop(static_cast<size_t>(mc), real(0.0f));
  std::vector<real> bphtmp(static_cast<size_t>(mc), real(0.0f));
  std::vector<real> memnl4((p.iquad >= 3) ? nac : 0, real(0.0f));
  std::vector<real> memsina((p.iwind == 8) ? nac : 0, real(0.0f));
  std::vector<real> memsinb((p.iwind == 8) ? nac : 0, real(0.0f));
  std::vector<real> membrg((p.ibrag == 3) ? nac : 0, real(0.0f));
  std::vector<real> memqcm((p.iqcm > 0) ? nac : 0, real(0.0f));
  std::vector<real> memqcb((p.isurf > 0 && p.igen == 4) ? nac : 0, real(0.0f));
  std::vector<real> disbk0(has_qcm ? static_cast<size_t>(mc) : 0, real(0.0f));
  std::vector<real> disbk1(has_qcm ? static_cast<size_t>(mc) : 0, real(0.0f));

  // Diffraction buffers (SWAN 41.51 swancom1.ftn:1675 DIFPAR)
  std::vector<real> dif_k((p.idiffr == 1) ? static_cast<size_t>(mc) : 0, real(10.0f));
  std::vector<real> dif_cg((p.idiffr == 1) ? static_cast<size_t>(mc) : 0, real(0.0f));
  std::vector<real> dif_en_a((p.idiffr == 1) ? static_cast<size_t>(mc) : 0, real(0.0f));
  std::vector<real> dif_en_b((p.idiffr == 1) ? static_cast<size_t>(mc) : 0, real(0.0f));
  std::vector<real> difparam((p.idiffr == 1) ? static_cast<size_t>(mc) : 0, real(1.0f));
  std::vector<real> difpardx((p.idiffr == 1) ? static_cast<size_t>(mc) : 0, real(0.0f));
  std::vector<real> difpardy((p.idiffr == 1) ? static_cast<size_t>(mc) : 0, real(0.0f));

  // Convergence arrays (SWAN 41.51 swancom1.ftn:1144-1151)
  std::vector<real> hsacc0(static_cast<size_t>(mc), real(0.0f));
  std::vector<real> hsacc1(static_cast<size_t>(mc), real(99999.0f));
  std::vector<real> hsacc2(static_cast<size_t>(mc), real(0.0f));
  std::vector<real> sacc0(static_cast<size_t>(mc), real(0.0f));
  std::vector<real> sacc1(static_cast<size_t>(mc), real(0.0f));
  std::vector<real> sacc2(static_cast<size_t>(mc), real(0.0f));
  std::vector<real> hsdifc(static_cast<size_t>(mc), real(0.0f));
  std::vector<real> tmdifc(static_cast<size_t>(mc), real(0.0f));

  // Single worker slot workspace (zero-initialized once per solve so QCM sigft/cgft/uxft/uyft start zero)
  std::vector<real> slots_r(static_cast<size_t>(ws.total_reals), real(0.0f));
  std::vector<int32_t> slots_i32(static_cast<size_t>(ws.total_i32), 0);
  std::vector<uint8_t> slots_u8(static_cast<size_t>(ws.total_u8), 0);
  std::vector<double> slots_f64(static_cast<size_t>(ws.total_f64), 0.0);
  S2QcmSlot qcm_slot{};

  uint64_t counters[kS2NumCounters] = {};
  int32_t nocnv = 0;

  // ADR-0008 hoisted XNL runtime state & shadow comparator buffers
  S2XnlHoistCpuScratch hoist_scr{};
  if (hoist_plan.valid) hoist_scr.pt_gen.assign(static_cast<size_t>(mc), 0ull);
  std::vector<real> xnl_shadow_ref((hoist_plan.valid && xopt.enable_shadow) ? static_cast<size_t>(p.nb) : 0,
                                   real(0.0f));
  XnlHoistShadowStats shadow_stats{};
  uint64_t xnl_generation = 0ull;
  uint64_t xnl_hoist_passes = 0ull;
  uint64_t xnl_hoist_points = 0ull;
  uint64_t xnl_inlevel_points = 0ull;

  // Default CPU hoisted backend: Lane A's exact 2-Ring engine (0 bit diffs vs bbd80445, 0 B/pt scratch!).
  phys::xnl::Xnl2RingCpuAdapter default_xnl_ctx{};
  if (hoist_plan.valid && active_ring_plan) {
    if (default_xnl_ctx.init(active_ring_plan, false, err) != phys::xnl::XnlPlanStatus::kOk) return false;
    if constexpr (kM) {
      if (p.mutant == kS2MutNlQuad) default_xnl_ctx.cfg_mutant_override = phys::xnl::kXnlMutWrtDropSym2;
    }
  }
  const XnlHoistEvalFn eval_fn = xopt.eval_fn ? xopt.eval_fn : &phys::xnl::Xnl2RingCpuAdapter::eval_hook<kM>;
  void* const eval_ctx = xopt.eval_fn ? xopt.eval_ctx : static_cast<void*>(&default_xnl_ctx);

  S2DeviceViews v{};
  v.p = p;
  v.p.it = in.it;  // step counter of this solve (the generation's p.it is the IT it was built at)
  v.ws = ws;
  v.kgrpnt = c.kgrpnt.data();
  v.xcgrid = c.xcgrid.data();
  v.ycgrid = c.ycgrid.data();
  v.spcsig = c.spcsig.data();
  v.spcdir = c.spcdir.data();
  v.sigpow = c.sigpow.data();
  v.coslat = c.coslat.empty() ? nullptr : c.coslat.data();
  v.tanlat = c.tanlat.empty() ? nullptr : c.tanlat.data();
  v.af11 = c.af11.empty() ? nullptr : c.af11.data();
  v.qtl1 = c.qtl1.empty() ? nullptr : c.qtl1.data();
  v.qtl2 = c.qtl2.empty() ? nullptr : c.qtl2.data();
  v.qtl1_is3 = c.qtl1_is3.empty() ? nullptr : c.qtl1_is3.data();
  v.pair_is1 = c.pair_is1.empty() ? nullptr : c.pair_is1.data();
  v.pair_is2 = c.pair_is2.empty() ? nullptr : c.pair_is2.data();
  v.veg_layers = c.veg_layers.empty() ? nullptr : c.veg_layers.data();
  v.obsts = bound_obsts.empty() ? nullptr : bound_obsts.data();
  v.cross = c.cross.empty() ? nullptr : c.cross.data();
  v.fb = c.fb.empty() ? nullptr : c.fb.data();
  v.fbdxy = c.fbdxy.empty() ? nullptr : c.fbdxy.data();
  v.qcm_p1 = bound_qcm;
  v.qcm_p2 = bound_qcm;
  if (has_qcm) {
    v.qcm_p1.propsl = 1;
    v.qcm_p2.propsl = 2;
    v.qcm_p1.kgrpgl = c.kgrpnt.data();
    v.qcm_p2.kgrpgl = c.kgrpnt.data();
    v.qcm_p1.disbk0 = disbk0.data();
    v.qcm_p2.disbk0 = disbk0.data();
  }
  v.dia4_comps = c.dia4_comps.empty() ? nullptr : c.dia4_comps.data();
  v.dia4_af11_pool = c.dia4_af11_pool.empty() ? nullptr : c.dia4_af11_pool.data();
  v.xnl_num_tables = static_cast<int32_t>(xnl_tables.size());
  v.xnl_specs = xnl_specs.empty() ? nullptr : xnl_specs.data();
  v.xnl_tables = xnl_tables.empty() ? nullptr : xnl_tables.data();
  v.xnl_scheds = xnl_scheds.empty() ? nullptr : xnl_scheds.data();
  v.ebig = c.ebig.empty() ? nullptr : c.ebig.data();

  v.ac2 = ac2_buf.data();
  v.ac1 = (in.nac1 > 0) ? in.ac1 : nullptr;
  v.compda = compda_buf.data();
  v.urmstop = urmstop.data();
  v.bphtmp = bphtmp.data();
  v.memnl4 = memnl4.empty() ? nullptr : memnl4.data();
  v.memsina = memsina.empty() ? nullptr : memsina.data();
  v.memsinb = memsinb.empty() ? nullptr : memsinb.data();
  v.membrg = membrg.empty() ? nullptr : membrg.data();
  v.memqcm = memqcm.empty() ? nullptr : memqcm.data();
  v.memqcb = memqcb.empty() ? nullptr : memqcb.data();
  v.disbk0 = disbk0.empty() ? nullptr : disbk0.data();
  v.disbk1 = disbk1.empty() ? nullptr : disbk1.data();
  v.dif_k = dif_k.empty() ? nullptr : dif_k.data();
  v.dif_cg = dif_cg.empty() ? nullptr : dif_cg.data();
  v.dif_en_a = dif_en_a.empty() ? nullptr : dif_en_a.data();
  v.dif_en_b = dif_en_b.empty() ? nullptr : dif_en_b.data();
  v.difparam = difparam.empty() ? nullptr : difparam.data();
  v.difpardx = difpardx.empty() ? nullptr : difpardx.data();
  v.difpardy = difpardy.empty() ? nullptr : difpardy.data();
  v.hsacc0 = hsacc0.data();
  v.hsacc1 = hsacc1.data();
  v.hsacc2 = hsacc2.data();
  v.sacc0 = sacc0.data();
  v.sacc1 = sacc1.data();
  v.sacc2 = sacc2.data();
  v.hsdifc = hsdifc.data();
  v.tmdifc = tmdifc.data();
  v.slots_r = slots_r.data();
  v.slots_i32 = slots_i32.data();
  v.slots_u8 = slots_u8.data();
  v.slots_f64 = slots_f64.empty() ? nullptr : slots_f64.data();
  v.qcm_slots = has_qcm ? &qcm_slot : nullptr;
  v.counters = counters;
  v.nocnv = &nocnv;
  v.xnl_pt_gen = hoist_scr.pt_gen.empty() ? nullptr : hoist_scr.pt_gen.data();
  v.xnl_shadow_ref = xnl_shadow_ref.empty() ? nullptr : xnl_shadow_ref.data();
  v.xnl_shadow_stats = (hoist_plan.valid && xopt.enable_shadow) ? &shadow_stats : nullptr;

  const size_t mcu = static_cast<size_t>(mc);
  real* const dep2 = compda_buf.data() + static_cast<size_t>(p.jdp2) * mcu;
  const real* const depsav = (p.jdpsav >= 0) ? (compda_buf.data() + static_cast<size_t>(p.jdpsav) * mcu) : nullptr;
  real* const setup2 = (p.jsetup >= 0) ? (compda_buf.data() + static_cast<size_t>(p.jsetup) * mcu) : nullptr;
  real* const delhs = (p.jdhs >= 0) ? (compda_buf.data() + static_cast<size_t>(p.jdhs) * mcu) : nullptr;
  real* const deltm = (p.jdtm >= 0) ? (compda_buf.data() + static_cast<size_t>(p.jdtm) * mcu) : nullptr;

  // INSAC initialization before iteration loop (SWAN 41.51 swancom1.ftn:1438)
  for (int32_t ix = 1; ix <= p.mxc; ++ix) {
    for (int32_t iy = 1; iy <= p.myc; ++iy) {
      const int32_t k1 = s2_kgrpnt(c.kgrpnt.data(), p.mxc, ix, iy);
      s2_insac_point(p, k1, v.ac2, v.spcsig, dep2, v.hsacc2, v.sacc2);
    }
  }

  int32_t modgam = in.modgam;  // SWCOMM4 MODGAM at entry (SAVE: carries over between COMPUTEs)
  bool converged = false;
  real accur = real(0.0f);
  int32_t iters_run = 0;
  int32_t final_nwet = 0;
  int32_t final_iaccur = 0;
  uint32_t setup_ev = 0u;
  int32_t setup_csetup = 1;
  int32_t setup_sor_iters = 0;

  std::vector<int32_t> perm_ix, perm_iy;
  const SerialLane lane{};
  const auto t_iter0 = std::chrono::steady_clock::now();

  for (int32_t iter = 1; iter <= p.itermx; ++iter) {
    S2SetupLine iter_setup;  // SETUP2D PRINT record of this iteration (host PRINT path only)
    iters_run = iter;
    nocnv = 0;

    // Iteration-start array resets (SWAN 41.51 swancom1.ftn:1496-1590)
    for (int32_t k0 = 0; k0 < mc; ++k0) {
      s2_init_iter_point(v, k0);
    }

    // DIFPAR diffraction pass at start of iteration (SWAN 41.51 swancom1.ftn:1675)
    if (p.idiffr == 1) {
      const phys::DiffracGrid dg = s2_make_diffrac_grid(v);
      phys::diffrac_solve_grid<DirFast>(p.diffrac, dg, p.mdc, p.msc, v.spcsig, v.ac2, v.dif_k,
                                        v.dif_cg, v.dif_en_a, v.dif_en_b, v.difparam, v.difpardx,
                                        v.difpardy);
      counters[kS2CntDiffracPasses] += 1u;
    }

    // SWBIPM spatial biphase smoothing for IBIPH=3 (SWAN 41.51 swancom1.ftn:1681, swancom4.ftn:5772-5895)
    if (p.ibiph == 3 && p.jhsibc >= 0 && p.jbiph >= 0) {
      const real* const hsibc = compda_buf.data() + static_cast<size_t>(p.jhsibc) * mcu;
      real* const biphas = compda_buf.data() + static_cast<size_t>(p.jbiph) * mcu;
      int32_t k_cnt = 0;
      real kw_sum = real(0.0f);
      if (p.ptriad[8] != real(0.0f)) {
        for (int32_t iy = p.myc; iy >= 1; --iy) {
          for (int32_t ix = 1; ix <= p.mxc; ++ix) {
            const int32_t k1 = s2_kgrpnt(c.kgrpnt.data(), p.mxc, ix, iy);
            int32_t hit = 0;
            real kw1 = real(0.0f);
            s2_swbipm_kw_point(p, k1, v.ac2, v.spcsig, dep2, hsibc, hit, kw1);
            if (hit) {
              k_cnt += 1;
              kw_sum = math::detail::add_f(kw_sum, kw1);
            }
          }
        }
      }
      int32_t mlx = 0, mly = 0;
      s2_swbipm_compute_box(p, k_cnt, kw_sum, mlx, mly);
      for (int32_t iy = 1; iy <= p.myc; ++iy) {
        for (int32_t ix = 1; ix <= p.mxc; ++ix) {
          s2_swbipm_smooth_point(p, c.kgrpnt.data(), ix, iy, mlx, mly, v.bphtmp, biphas);
        }
      }
    }

    // 4 level-scheduled Gauss-Seidel sweeps (SWAN 41.51 swancom1.ftn:1694-2150)
    const bool lpredt_iter = (p.icond != 4 && iter == 1 && p.nstatc == 0);
    for (int32_t s = 0; s < 4; ++s) {
      const S2SweepSched& sc = c.sched[s];
      S2SweepArgs sa = s2_make_sweep_args(p, iter, sc.swpdir, sc.ksx, sc.ksy, modgam);
      const XnlHoistRefusal hr =
          xnl_check_hoist_admissible(sa.iquad_eff, iter, lpredt_iter, p.kreptx, p.xnl_cfg);
      const bool do_hoist = has_xnl && hoist_plan.valid && (hr == XnlHoistRefusal::kAdmitted);
      if (do_hoist) {
        const phys::xnl::XnlPlanStatus hs = s2_xnl_hoist_pass_cpu<kM>(
            p, hoist_plan, iter, s, v.ac2, v.compda, v.sigpow, v.memnl4, &xnl_generation,
            eff_crown_mutant, eval_fn, eval_ctx, &hoist_scr, &shadow_stats, &xnl_hoist_passes,
            &xnl_hoist_points, err);
        if (hs != phys::xnl::XnlPlanStatus::kOk) return false;
        uint32_t ev_pass = default_xnl_ctx.crown_events_or;
        for (uint32_t evw : hoist_scr.work_ev) ev_pass |= evw;
        if ((ev_pass & phys::xnl::kXnlCrownNonFiniteGuard) != 0u) {
          if (err) *err = "s2_solve_cpu: kXnlCrownNonFiniteGuard triggered (fail-closed)";
          return false;
        }
        v.xnl_memnl4_view.memnl4 = v.memnl4;
        v.xnl_memnl4_view.case_stride = static_cast<int64_t>(mc) * p.nb;
        v.xnl_memnl4_view.generation = xnl_generation;
        v.xnl_memnl4_view.iquad = sa.iquad_eff;
        v.xnl_memnl4_view.mode = xnl_mode_cfg.mode;
        v.xnl_memnl4_view.active = true;
        sa.xnl_hoisted = true;
        sa.xnl_shadow = xopt.enable_shadow;
        sa.xnl_expected_gen = xopt.force_stale_gen ? (xnl_generation + 99ull) : xnl_generation;
        sa.xnl_crown_mutant = eff_crown_mutant;
      } else {
        v.xnl_memnl4_view.active = false;
        sa.xnl_hoisted = false;
        sa.xnl_shadow = false;
        if (has_xnl && (sa.iquad_eff == 51 || sa.iquad_eff == 52 || sa.iquad_eff == 53)) {
          xnl_inlevel_points += static_cast<uint64_t>(sc.level_ix.size());
        }
      }
      const int32_t* ix_arr = sc.level_ix.data();
      const int32_t* iy_arr = sc.level_iy.data();
      if (perm_seed != 0u) {
        s2_permute_levels(sc, perm_seed, iter, &perm_ix, &perm_iy);
        ix_arr = perm_ix.data();
        iy_arr = perm_iy.data();
      }
      const size_t nlev = (sc.level_ptr.size() > 1) ? (sc.level_ptr.size() - 1) : 0;
      for (size_t lv = 0; lv < nlev; ++lv) {
        const int32_t beg = sc.level_ptr[lv];
        const int32_t end = sc.level_ptr[lv + 1];
        for (int32_t idx = beg; idx < end; ++idx) {
          s2_solve_point<kM>(&v, sa, ix_arr[idx], iy_arr[idx], 0, lane);
        }
      }
    }

    // Fail-closed runtime error check
    if (counters[kS2CntQcmErr] > 0 || counters[kS2CntSt6Err] > 0 ||
        counters[kS2CntUncovered] > 0 || counters[kS2CntXnlErr] > 0) {
      if (err) {
        *err = "s2_solve_cpu: runtime physics error counter triggered (qcm=" +
               std::to_string(counters[kS2CntQcmErr]) + ", st6=" +
               std::to_string(counters[kS2CntSt6Err]) + ", xnl=" +
               std::to_string(counters[kS2CntXnlErr]) + ", uncovered=" +
               std::to_string(counters[kS2CntUncovered]) + ")";
      }
      return false;
    }

    // Wave-induced setup SETUPP / SETUP2D (SWAN 41.51 swancom1.ftn:2255)
    if (p.lsetup > 0) {
      phys::setup::SetupIo io{v.kgrpnt, v.ac2, v.xcgrid, v.ycgrid, v.spcsig, v.spcdir,
                              depsav,   dep2,  setup2,   setpda_buf.data()};
      const phys::setup::SetupResult sr = phys::setup::setupp_serial(p.setup_c, io);
      setup_ev |= sr.ev;
      setup_csetup = sr.csetup;
      setup_sor_iters = sr.sor_iters;
      iter_setup = s2_setup_line(sr.sor_ran, sr.sor_iters, sr.sor_iconv, sr.sor_iamout, sr.sor_resm0, sr.sor_resm,
                                 sr.sor_reps);
      if ((sr.ev & (phys::setup::kSetupEvNoRefPoint | phys::setup::kSetupEvDegenerate)) != 0u) {
        counters[kS2CntSetupErr] += 1u;
        if (err) *err = "s2_solve_cpu: SETUPP failed closed (ev=" + std::to_string(sr.ev) + ")";
        return false;
      }
    }

    // Convergence check (SWAN 41.51 swancom1.ftn:2270-2285)
    if (p.pnums[20] == real(0.0f)) {
      for (int32_t ix = 1; ix <= p.mxc; ++ix) {
        for (int32_t iy = 1; iy <= p.myc; ++iy) {
          const int32_t k1 = s2_kgrpnt(c.kgrpnt.data(), p.mxc, ix, iy);
          s2_saccur_prep_point(p, k1, v.ac2, v.spcsig, dep2, v.hsacc1, v.hsacc2, v.sacc1, v.sacc2);
        }
      }
      real hsmn2 = real(0.0f);
      real smn2 = real(0.0f);
      int32_t nindx = 0;
      for (int32_t ix = 1; ix <= p.mxc; ++ix) {
        for (int32_t iy = 1; iy <= p.myc; ++iy) {
          const int32_t k1 = s2_kgrpnt(c.kgrpnt.data(), p.mxc, ix, iy);
          if (dep2[k1 - 1] > p.depmin) {
            hsmn2 = math::detail::add_f(hsmn2, v.hsacc2[k1 - 1]);
            smn2 = math::detail::add_f(smn2, v.sacc2[k1 - 1]);
            ++nindx;
          }
        }
      }
      if (nindx > 0) {
        hsmn2 = math::detail::div_f(hsmn2, static_cast<real>(nindx));
        smn2 = math::detail::div_f(smn2, static_cast<real>(nindx));
      } else {
        hsmn2 = real(1.0f);
        smn2 = real(1.0f);
      }
      int32_t iaccur = 0;
      for (int32_t ix = 1; ix <= p.mxc; ++ix) {
        for (int32_t iy = 1; iy <= p.myc; ++iy) {
          const int32_t k1 = s2_kgrpnt(c.kgrpnt.data(), p.mxc, ix, iy);
          iaccur += s2_saccur_check_point(p, k1, dep2, v.hsacc1, v.hsacc2, v.sacc1, v.sacc2,
                                          hsmn2, smn2, delhs, deltm);
        }
      }
      final_nwet = nindx;
      final_iaccur = iaccur;
      accur = (nindx > 0) ? math::detail::div_f(math::detail::mul_f(static_cast<real>(iaccur), real(100.0f)),
                                                static_cast<real>(nindx))
                          : real(100.0f);
    } else {
      int32_t wetgrd = 0;
      int32_t iaccur = 0;
      for (int32_t ix = 1; ix <= p.mxc; ++ix) {
        for (int32_t iy = 1; iy <= p.myc; ++iy) {
          const int32_t k1 = s2_kgrpnt(c.kgrpnt.data(), p.mxc, ix, iy);
          int32_t wd = 0, ch = 0;
          s2_swstpc_point(p, k1, v.ac2, v.spcsig, dep2, v.hsacc0, v.hsacc1, v.hsacc2,
                          v.sacc0, v.sacc1, v.sacc2, v.hsdifc, v.tmdifc, delhs, deltm, wd, ch);
          wetgrd += wd;
          iaccur += ch;
        }
      }
      final_nwet = wetgrd;
      final_iaccur = iaccur;
      if (wetgrd > 0) {
        const real pct100 = math::detail::div_f(
            math::detail::mul_f(static_cast<real>(iaccur), real(10000.0f)),
            static_cast<real>(wetgrd));
        accur = math::detail::div_f(static_cast<real>(s2_ceil_i32(pct100)), real(100.0f));
      } else {
        accur = real(100.0f);
      }
    }

    log_buf.push(accur, final_nwet, final_iaccur, iter_setup);

    // QCM bulk dissipation handoff to next iteration (SWAN 41.51 swancom1.ftn:2333)
    if (p.isurf > 0 && p.igen == 4) {
      std::memcpy(disbk0.data(), disbk1.data(), static_cast<size_t>(mc) * sizeof(real));
    }

    // Salmon BKD MODGAM update (SWAN 41.51 swancom1.ftn:2347)
    if (modgam != 0 && accur >= p.pnums[36]) modgam = 0;

    // SWAN 41.51 swancom1.ftn:2352 termination check
    if ((iter != 1 || p.pnums[20] == real(0.0f)) && accur >= p.pnums[3]) {
      converged = true;
      break;
    }
  }

  // Post-Pass-1 Surfbeat pipeline: SwanIEMmeanwav + SwanIEMncalc + SwanIEMsrfbeat + SwanIEMinitig
  // (SWAN 41.51 swanmain.ftn:787-797, 484)
  S2SurfbeatOut srfb_out{};
  if (p.lsrfb != 0 && p.srfb_ntf < 0) {
    const phys::srfb::IemConst& ic = p.iem_c;
    const real* const hsibc = compda_buf.data() + static_cast<size_t>(p.jhsibc) * mcu;
    real* const hs_arr = compda_buf.data() + static_cast<size_t>(p.jhs) * mcu;

    const int32_t nf_est = phys::srfb::iem_meanwav_nf(ic, v.spcsig);
    int32_t nf = 0;
    srfb_out.freq.assign(static_cast<size_t>(std::max(1, nf_est)), real(0.0f));
    srfb_out.e0.assign(static_cast<size_t>(p.mdc) * static_cast<size_t>(std::max(1, nf_est)), real(0.0f));
    std::vector<real> sp1(static_cast<size_t>(p.msc), real(0.0f));
    std::vector<real> sp2(static_cast<size_t>(std::max(1, nf_est)), real(0.0f));
    uint32_t ev = phys::srfb::iem_meanwav_serial(
        ic, v.kgrpnt, v.ac2, hsibc, v.spcsig, hs_arr, nf,
        srfb_out.freq.data(), srfb_out.e0.data(), sp1.data(), sp2.data());

    const int32_t nnf_cap = std::max(1, phys::smath::ceil_i((srfb_out.freq[static_cast<size_t>(nf - 1)] / ic.pi2) / ic.dfiem) + 2);
    std::vector<int32_t> iwt(static_cast<size_t>(p.mdc * nf), 0);
    std::vector<int32_t> itt(static_cast<size_t>(p.mdc * nf), 0);
    std::vector<int32_t> iss(static_cast<size_t>(nnf_cap), 0);
    std::vector<int32_t> iw_tmp(static_cast<size_t>(nnf_cap), 0);
    const phys::srfb::IemNcalcResult nr = phys::srfb::iem_ncalc_exec(
        ic, nf, srfb_out.freq.data(), srfb_out.e0.data(), iwt.data(), itt.data(), iss.data(), iw_tmp.data());
    ev |= nr.ev;
    if ((ev & phys::srfb::kSrfbEvTooMuchMissing) != 0u) {
      if (err) *err = "s2_solve_cpu: SwanIEMncalc failed closed (e_trs > 0.1)";
      return false;
    }

    const int32_t ntf = nr.ntf;
    const size_t npts = static_cast<size_t>(p.mxc) * static_cast<size_t>(p.myc);
    std::vector<real> sc_cg(static_cast<size_t>(mc), real(0.0f));
    std::vector<real> sc_n(static_cast<size_t>(mc), real(0.0f));
    std::vector<real> sc_th(npts), sc_ct(npts), sc_st(npts), sc_cgx(npts), sc_kblx(npts);
    std::vector<real> sc_f1(npts), sc_f2(npts), sc_f3(npts);
    std::vector<int32_t> sc_jdl(static_cast<size_t>(p.mxc), 0);
    std::vector<real> sc_w0(static_cast<size_t>(p.mxc), real(0.0f));
    std::vector<real> sc_w1(static_cast<size_t>(p.mxc), real(0.0f));
    phys::srfb::IemSrfbeatScratch sc{sc_cg.data(), sc_n.data(), sc_th.data(), sc_ct.data(),
                                     sc_st.data(), sc_cgx.data(), sc_kblx.data(), sc_f1.data(),
                                     sc_f2.data(), sc_f3.data(), sc_jdl.data(), sc_w0.data(),
                                     sc_w1.data()};
    srfb_out.ebig_bound.assign(static_cast<size_t>(p.mdc) * static_cast<size_t>(ntf) * static_cast<size_t>(mc),
                               real(0.0f));
    ev |= phys::srfb::iem_srfbeat_serial(
        ic, ntf, nr.nif, nr.nff, iwt.data(), itt.data(), iss.data(), srfb_out.freq.data(),
        srfb_out.e0.data(), hs_arr, v.ac2, dep2, v.spcdir, v.kgrpnt, v.spcsig, sc,
        srfb_out.ebig_bound.data());

    // SwanIEMinitig preparation for Pass 2
    phys::srfb::IemInitigHeader ihdr = phys::srfb::iem_initig_plan(ic, ntf, v.spcsig[0]);
    const int32_t msc_ig = ihdr.msc_ig;
    srfb_out.ig_spcsig.assign(static_cast<size_t>(msc_ig), real(0.0f));
    srfb_out.ig_sigpow.assign(static_cast<size_t>(msc_ig * 6), real(0.0f));
    const size_t nspec_ig = static_cast<size_t>(p.mdc) * static_cast<size_t>(msc_ig) * static_cast<size_t>(mc);
    srfb_out.ig_ac2.assign(nspec_ig, real(0.0f));
    srfb_out.ig_ebig.assign(nspec_ig, real(0.0f));
    std::vector<real> freqs_tmp(static_cast<size_t>(std::max(1, ntf)), real(0.0f));
    std::vector<real> is1(static_cast<size_t>(std::max(1, ntf)), real(0.0f));
    std::vector<real> is2(static_cast<size_t>(std::max(1, msc_ig)), real(0.0f));
    ev |= phys::srfb::iem_initig_serial(
        ic, ntf, nf, v.spcsig[0], v.kgrpnt, srfb_out.freq.data(), srfb_out.ebig_bound.data(),
        ihdr, srfb_out.ig_spcsig.data(), srfb_out.ig_sigpow.data(), srfb_out.ig_ac2.data(),
        srfb_out.ig_ebig.data(), freqs_tmp.data(), is1.data(), is2.data());

    srfb_out.computed = true;
    srfb_out.ntf = ntf;
    srfb_out.nf = nf;
    srfb_out.nif = nr.nif;
    srfb_out.nff = nr.nff;
    srfb_out.msc_ig = ihdr.msc_ig;
    srfb_out.frintf_ig = ihdr.frintf_ig;
    srfb_out.frinth_ig = ihdr.frinth_ig;
    srfb_out.ev = ev;
  }

  const auto t1 = std::chrono::steady_clock::now();
  state->ac2 = std::move(ac2_buf);
  state->compda = std::move(compda_buf);
  state->setpda = std::move(setpda_buf);
  state->srfb = std::move(srfb_out);
  state->stats = S2SolveStats{};
  state->stats.iters_run = iters_run;
  state->stats.converged = converged;
  state->stats.final_accur = accur;
  state->stats.final_nwet = final_nwet;
  state->stats.final_iaccur = final_iaccur;
  state->stats.inocnv = nocnv;
  state->stats.setup_ev = setup_ev;
  state->stats.setup_csetup = setup_csetup;
  state->stats.setup_sor_iters = setup_sor_iters;
  state->stats.wall_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
  state->stats.iter_wall_ms = std::chrono::duration<double, std::milli>(t1 - t_iter0).count();
  for (int32_t i = 0; i < kS2NumCounters; ++i) state->stats.counters[i] = counters[i];
  state->stats.xnl_hoist_passes = xnl_hoist_passes;
  state->stats.xnl_hoist_points = xnl_hoist_points;
  state->stats.xnl_inlevel_points = xnl_inlevel_points;
  state->stats.xnl_generation = xnl_generation;
  state->stats.xnl_crown_events = default_xnl_ctx.crown_events_or;
  state->stats.xnl_plan_device_bytes = active_ring_plan ? static_cast<uint64_t>(active_ring_plan->device_bytes()) : 0ull;
  state->stats.xnl_shadow = shadow_stats;
  if (log) *log = std::move(log_buf);
  return true;
}

}  // namespace

S2StepInput s2_case_step_input(const S2Case& c) {
  S2StepInput in;
  in.ac2 = c.ac2_init.data();
  in.nac2 = c.ac2_init.size();
  in.ac1 = c.ac1_init.empty() ? nullptr : c.ac1_init.data();
  in.nac1 = c.ac1_init.size();
  in.compda = c.compda_init.data();
  in.ncompda = c.compda_init.size();
  in.it = c.p.it;
  in.modgam = 1;  // MODGAM's initial value (swmod1.ftn:2726): a capsule carries one COMPUTE
  return in;
}

bool s2_solve_cpu(const S2Case& c, S2State* state, std::string* err, uint32_t perm_seed) {
  return s2_solve_cpu_xnl(c, S2XnlRunOptions{}, state, err, perm_seed);
}

bool s2_solve_cpu_xnl(const S2Case& c, const S2XnlRunOptions& xopt, S2State* state, std::string* err,
                      uint32_t perm_seed, S2IterLog* log) {
  if (!state) {
    if (err) *err = "s2_solve_cpu: null state pointer";
    return false;
  }
  // Fail-closed admission BEFORE touching any byte of caller state (full revalidation on every call).
  if (!s2_admissible(c, err)) return false;
  return s2_solve_cpu_impl(c, s2_case_step_input(c), xopt, state, log, err, perm_seed);
}

bool s2_solve_prepared_cpu(const S2PreparedCase& pc, const S2StepInput& in, S2State* state, S2IterLog* log,
                           std::string* err) {
  if (!state) {
    if (err) *err = "s2_solve_prepared_cpu: null state pointer";
    return false;
  }
  if (pc.stage() != S2Stage::Solve) {
    if (err) *err = "s2_solve_prepared_cpu: generation was prepared for the SRFBEAT stage";
    return false;
  }
  if (!s2_step_admissible(pc, in, err)) return false;
  return s2_solve_cpu_impl(pc.c(), in, S2XnlRunOptions{}, state, log, err, 0u);
}

namespace {

bool all_finite_vec_real(const std::vector<real>& v) {
  for (const real x : v) {
    if (!std::isfinite(x)) return false;
  }
  return true;
}

bool bit_eq_real_arr(const real* a, const real* b, size_t n) {
  return n == 0u || std::memcmp(a, b, n * sizeof(real)) == 0;
}

bool bit_eq_i32_arr(const int32_t* a, const int32_t* b, size_t n) {
  return n == 0u || std::memcmp(a, b, n * sizeof(int32_t)) == 0;
}

}  // namespace

bool s2_surfbeat_stage_prepared(const S2PreparedCase& pc, const S2HostedAux& aux, const S2StepInput& in,
                                std::vector<real>* ebig, int32_t* ntf_out, std::string* err) {
  auto no = [&](const std::string& m) {
    if (err) *err = "s2 SRFBEAT fail-closed: " + m;
    return false;
  };
  if (!ebig || !ntf_out) return no("null output");
  if (pc.stage() != S2Stage::Srfbeat) return no("generation was not prepared for the SRFBEAT stage");
  if (!aux.have_srfb_idx) return no("host SwanIEMncalc products missing");
  if (!s2_step_admissible(pc, in, err)) return false;
  const S2Case& c = pc.c();
  const S2Params& p = c.p;
  if (p.lsrfb != 1 || p.jhs < 0 || p.jhsibc < 0 || p.jdp2 < 0) return no("LSRFB columns not allocated");
  const phys::srfb::IemConst& ic = p.iem_c;
  const size_t mcu = static_cast<size_t>(p.mcgrd);
  const size_t mdcu = static_cast<size_t>(p.mdc);

  // SwanIEMmeanwav (SwanIEM.ftn90:412-485) on a private copy of the step's HS column
  std::vector<real> hs(in.compda + static_cast<size_t>(p.jhs) * mcu, in.compda + static_cast<size_t>(p.jhs + 1) * mcu);
  const real* const hsibc = in.compda + static_cast<size_t>(p.jhsibc) * mcu;
  const real* const dep2 = in.compda + static_cast<size_t>(p.jdp2) * mcu;
  const int32_t nf_est = phys::srfb::iem_meanwav_nf(ic, c.spcsig.data());
  if (nf_est < 1 || nf_est > (1 << 24)) return no("SwanIEMmeanwav nf out of range");
  std::vector<real> freq(static_cast<size_t>(nf_est), real(0.0f));
  std::vector<real> e0(mdcu * static_cast<size_t>(nf_est), real(0.0f));
  std::vector<real> sp1(static_cast<size_t>(p.msc), real(0.0f));
  std::vector<real> sp2(static_cast<size_t>(nf_est), real(0.0f));
  int32_t nf = 0;
  uint32_t ev = phys::srfb::iem_meanwav_serial(ic, c.kgrpnt.data(), in.ac2, hsibc, c.spcsig.data(), hs.data(), nf,
                                               freq.data(), e0.data(), sp1.data(), sp2.data());
  if (nf != nf_est) return no("SwanIEMmeanwav nf inconsistent");
  // The host already ran SwanIEMmeanwav: HS, nf, freq and E0 must be bit-identical
  if (!bit_eq_real_arr(hs.data(), in.compda + static_cast<size_t>(p.jhs) * mcu, mcu)) {
    return no("host HS column differs from SwanIEMmeanwav");
  }
  if (aux.srfb_nf != nf || aux.srfb_freq.size() != static_cast<size_t>(nf) ||
      aux.srfb_e0.size() != mdcu * static_cast<size_t>(nf) ||
      !bit_eq_real_arr(aux.srfb_freq.data(), freq.data(), static_cast<size_t>(nf)) ||
      !bit_eq_real_arr(aux.srfb_e0.data(), e0.data(), mdcu * static_cast<size_t>(nf))) {
    return no("host SwanIEMmeanwav nf/freq/E0 differ from the recomputation");
  }

  // SwanIEMncalc (SwanIEM.ftn90:583-676)
  const int32_t nnf_cap =
      std::max(1, phys::smath::ceil_i((freq[static_cast<size_t>(nf - 1)] / ic.pi2) / ic.dfiem) + 2);
  std::vector<int32_t> iwt(mdcu * static_cast<size_t>(nf), 0);
  std::vector<int32_t> itt(mdcu * static_cast<size_t>(nf), 0);
  std::vector<int32_t> iss(static_cast<size_t>(nnf_cap), 0);
  std::vector<int32_t> iw_tmp(static_cast<size_t>(nnf_cap), 0);
  const phys::srfb::IemNcalcResult nr =
      phys::srfb::iem_ncalc_exec(ic, nf, freq.data(), e0.data(), iwt.data(), itt.data(), iss.data(), iw_tmp.data());
  ev |= nr.ev;
  if ((ev & phys::srfb::kSrfbEvTooMuchMissing) != 0u) return no("SwanIEMncalc e_trs > 0.1");
  if (nr.ntf < 1 || nr.nif < 0 || nr.nff < 0 || static_cast<size_t>(nr.nif) > iwt.size() ||
      static_cast<size_t>(nr.nff) > iss.size()) {
    return no("SwanIEMncalc extents out of range");
  }
  if (aux.srfb_ntf != nr.ntf || aux.srfb_nif != nr.nif || aux.srfb_nff != nr.nff ||
      aux.srfb_iwt.size() != static_cast<size_t>(nr.nif) || aux.srfb_itt.size() != static_cast<size_t>(nr.nif) ||
      aux.srfb_iss.size() != static_cast<size_t>(nr.nff) ||
      !bit_eq_i32_arr(aux.srfb_iwt.data(), iwt.data(), static_cast<size_t>(nr.nif)) ||
      !bit_eq_i32_arr(aux.srfb_itt.data(), itt.data(), static_cast<size_t>(nr.nif)) ||
      !bit_eq_i32_arr(aux.srfb_iss.data(), iss.data(), static_cast<size_t>(nr.nff))) {
    return no("host SwanIEMncalc ntf/nif/nff/iwt/itt/iss differ from the recomputation");
  }

  // SwanIEMsrfbeat (SwanIEM.ftn90:680ff)
  const int32_t mc = p.mcgrd;
  const size_t npts = static_cast<size_t>(p.mxc) * static_cast<size_t>(p.myc);
  std::vector<real> sc_cg(mcu, real(0.0f)), sc_n(mcu, real(0.0f));
  std::vector<real> sc_th(npts), sc_ct(npts), sc_st(npts), sc_cgx(npts), sc_kblx(npts);
  std::vector<real> sc_f1(npts), sc_f2(npts), sc_f3(npts);
  std::vector<int32_t> sc_jdl(static_cast<size_t>(p.mxc), 0);
  std::vector<real> sc_w0(static_cast<size_t>(p.mxc), real(0.0f)), sc_w1(static_cast<size_t>(p.mxc), real(0.0f));
  phys::srfb::IemSrfbeatScratch sc{sc_cg.data(), sc_n.data(), sc_th.data(), sc_ct.data(), sc_st.data(),
                                   sc_cgx.data(), sc_kblx.data(), sc_f1.data(), sc_f2.data(), sc_f3.data(),
                                   sc_jdl.data(), sc_w0.data(), sc_w1.data()};
  std::vector<real> eb(mdcu * static_cast<size_t>(nr.ntf) * static_cast<size_t>(mc), real(0.0f));
  ev |= phys::srfb::iem_srfbeat_serial(ic, nr.ntf, nr.nif, nr.nff, iwt.data(), itt.data(), iss.data(), freq.data(),
                                       e0.data(), hs.data(), in.ac2, dep2, c.spcdir.data(), c.kgrpnt.data(),
                                       c.spcsig.data(), sc, eb.data());
  if (!all_finite_vec_real(eb)) return no("non-finite Ebig");
  *ebig = std::move(eb);
  *ntf_out = nr.ntf;
  return true;
}

bool s2_audit_read_versions_cpu(const S2Case& c, uint32_t perm_seed, S2ReadVersionAudit* out,
                                std::string* err) {
  if (!out) {
    if (err) *err = "s2_audit_read_versions_cpu: null output";
    return false;
  }
  if (!s2_admissible(c, err)) return false;

  const S2Params& p = c.p;
  const int32_t mc = p.mcgrd;
  const real* const dep1 = c.compda_init.data() + static_cast<size_t>(p.jdp1) * static_cast<size_t>(mc);
  const real* const dep2 = c.compda_init.data() + static_cast<size_t>(p.jdp2) * static_cast<size_t>(mc);
  const int32_t* const cross_ptr = c.cross.empty() ? nullptr : c.cross.data();

  sched::StructGrid sg{};
  sg.mxc = p.mxc;
  sg.myc = p.myc;
  sg.mcgrd = mc;
  sg.repeating_x = (p.kreptx > 0);
  sg.oned = (p.oned != 0);
  sg.kgrpnt = c.kgrpnt.data();

  S2ReadVersionAudit res{};
  const size_t ngrid = static_cast<size_t>(p.mxc) * static_cast<size_t>(p.myc);
  std::vector<int32_t> grid_to_tid(ngrid, -1);

  auto collect_reads = [&](const int32_t kc[13], int32_t propsl, int32_t out_reads[9]) -> int32_t {
    int32_t nr = 0;
    auto push_k = [&](int32_t k) {
      if (k <= 1) return;
      for (int32_t j = 0; j < nr; ++j) {
        if (out_reads[j] == k) return;
      }
      out_reads[nr++] = k;
    };
    push_k(kc[0]);
    push_k(kc[1]);
    push_k(kc[2]);
    if (propsl >= 2) {
      push_k(kc[5]);
      push_k(kc[6]);
    }
    if (propsl == 3) {
      push_k(kc[7]);
      push_k(kc[8]);
    }
    if (p.iqcm > 0 || p.igen == 4) {
      push_k(kc[3]);
      push_k(kc[4]);
    }
    return nr;
  };

  for (int32_t sw = 1; sw <= 4; ++sw) {
    const S2SweepSched& sc = c.sched[sw - 1];
    const sched::SweepBounds b = sched::serial_sweep_bounds(p.mxc, p.myc, sg.repeating_x, sg.oned, sw);
    const sched::Visitation vis = sched::serial_visitation(sg, b);
    const int32_t ntasks = static_cast<int32_t>(vis.tasks.size());
    std::fill(grid_to_tid.begin(), grid_to_tid.end(), -1);
    for (int32_t tid = 0; tid < ntasks; ++tid) {
      const int32_t ix = vis.tasks[static_cast<size_t>(tid)].ix;
      const int32_t iy = vis.tasks[static_cast<size_t>(tid)].iy;
      grid_to_tid[static_cast<size_t>(iy - 1) * static_cast<size_t>(p.mxc) + static_cast<size_t>(ix - 1)] = tid;
    }

    // 1. Trace exact serial sweep read versions using runtime s2_build_stencil()
    std::vector<int32_t> ser_ver(static_cast<size_t>(mc + 1), 0);
    std::vector<int32_t> task_reads(static_cast<size_t>(ntasks) * 9u, 0);
    std::vector<int32_t> task_exp_ver(static_cast<size_t>(ntasks) * 9u, 0);
    std::vector<int32_t> task_nreads(static_cast<size_t>(ntasks), 0);
    std::vector<int32_t> task_write_k(static_cast<size_t>(ntasks), 0);

    for (int32_t tid = 0; tid < ntasks; ++tid) {
      const int32_t ix = vis.tasks[static_cast<size_t>(tid)].ix;
      const int32_t iy = vis.tasks[static_cast<size_t>(tid)].iy;
      int32_t ixc[13] = {}, iyc[13] = {};
      int32_t kc[13] = {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1};
      int32_t propsl = p.propsc, icmax = 1;
      s2_build_stencil(p, c.kgrpnt.data(), dep1, dep2, cross_ptr, sw, sc.ksx, sc.ksy, ix, iy,
                       ixc, iyc, kc, propsl, icmax);
      const bool active = (kc[0] > 1) && (dep2[kc[0] - 1] > p.depmin) &&
                          (kc[1] > 1) && (p.oned != 0 || kc[2] > 1);
      if (kc[0] > 1 && dep2[kc[0] - 1] <= p.depmin) {
        // Dry point zeros own AC2/COMPDA (writes kc[0] without neighbor reads)
        task_write_k[static_cast<size_t>(tid)] = kc[0];
        ser_ver[static_cast<size_t>(kc[0])] = tid + 1;
        continue;
      }
      if (!active) continue;
      int32_t rbuf[9] = {};
      const int32_t nr = collect_reads(kc, propsl, rbuf);
      task_nreads[static_cast<size_t>(tid)] = nr;
      for (int32_t r = 0; r < nr; ++r) {
        task_reads[static_cast<size_t>(tid) * 9u + static_cast<size_t>(r)] = rbuf[r];
        task_exp_ver[static_cast<size_t>(tid) * 9u + static_cast<size_t>(r)] = ser_ver[static_cast<size_t>(rbuf[r])];
      }
      task_write_k[static_cast<size_t>(tid)] = kc[0];
      ser_ver[static_cast<size_t>(kc[0])] = tid + 1;
    }

    // 2. Replay level-scheduled (and optionally permuted-within-level) order
    std::vector<int32_t> lix, liy;
    s2_permute_levels(sc, perm_seed, 1, &lix, &liy);
    std::vector<int32_t> lev_ver(static_cast<size_t>(mc + 1), 0);
    std::vector<int32_t> written_in_level(static_cast<size_t>(mc + 1), -1);
    const size_t nlev = sc.level_ptr.size() - 1;
    for (size_t lv = 0; lv < nlev; ++lv) {
      const int32_t beg = sc.level_ptr[lv];
      const int32_t end = sc.level_ptr[lv + 1];
      // Check WAW within level
      for (int32_t i = beg; i < end; ++i) {
        const int32_t tid = grid_to_tid[static_cast<size_t>(liy[static_cast<size_t>(i)] - 1) *
                                            static_cast<size_t>(p.mxc) +
                                        static_cast<size_t>(lix[static_cast<size_t>(i)] - 1)];
        const int32_t wk = task_write_k[static_cast<size_t>(tid)];
        if (wk > 1) {
          if (written_in_level[static_cast<size_t>(wk)] >= 0) ++res.waw_conflicts;
          written_in_level[static_cast<size_t>(wk)] = tid;
        }
      }
      // Check read versions AND absence of intra-level RAW/WAR
      for (int32_t i = beg; i < end; ++i) {
        const int32_t tid = grid_to_tid[static_cast<size_t>(liy[static_cast<size_t>(i)] - 1) *
                                            static_cast<size_t>(p.mxc) +
                                        static_cast<size_t>(lix[static_cast<size_t>(i)] - 1)];
        const int32_t nr = task_nreads[static_cast<size_t>(tid)];
        for (int32_t r = 0; r < nr; ++r) {
          const int32_t rk = task_reads[static_cast<size_t>(tid) * 9u + static_cast<size_t>(r)];
          const int32_t exp_v = task_exp_ver[static_cast<size_t>(tid) * 9u + static_cast<size_t>(r)];
          ++res.total_reads_checked;
          if (lev_ver[static_cast<size_t>(rk)] != exp_v) ++res.version_mismatches;
          const int32_t w_tid = written_in_level[static_cast<size_t>(rk)];
          if (w_tid >= 0 && w_tid != tid) ++res.intra_level_hazards;
        }
      }
      // Commit writes at level barrier & clear scratch
      for (int32_t i = beg; i < end; ++i) {
        const int32_t tid = grid_to_tid[static_cast<size_t>(liy[static_cast<size_t>(i)] - 1) *
                                            static_cast<size_t>(p.mxc) +
                                        static_cast<size_t>(lix[static_cast<size_t>(i)] - 1)];
        const int32_t wk = task_write_k[static_cast<size_t>(tid)];
        if (wk > 1) {
          lev_ver[static_cast<size_t>(wk)] = tid + 1;
          written_in_level[static_cast<size_t>(wk)] = -1;
        }
      }
    }
    for (int32_t k = 2; k <= mc; ++k) {
      if (lev_ver[static_cast<size_t>(k)] != ser_ver[static_cast<size_t>(k)]) {
        ++res.final_ver_mismatches;
      }
    }
  }

  *out = res;
  if (!res.ok() && err) {
    *err = "s2_audit_read_versions_cpu failed: reads=" + std::to_string(res.total_reads_checked) +
           " ver_mm=" + std::to_string(res.version_mismatches) +
           " waw=" + std::to_string(res.waw_conflicts) +
           " intra=" + std::to_string(res.intra_level_hazards) +
           " final_mm=" + std::to_string(res.final_ver_mismatches);
  }
  return res.ok();
}

}  // namespace s2
}  // namespace swg
