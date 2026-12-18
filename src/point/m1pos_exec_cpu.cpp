// CPU executor of the unified M1-POS / M1-POS+ slice (lanes m1b-m1pos-integrate & m6-fullphys-speed).
// Supports conditional stored DCTA QTL2 (Auto / ForceStored / ForceOtf) and single-owner INSAC/SWSTPC
// convergence reduction (src/phys/conv_reduce.h).
// Compiled twice:
//   - SWG_M1POS_MUTANTS=0 (swgcore / swgcore_prod -> libswg_host[_prod].so): kMutants=false, 0 mutant code
//   - SWG_M1POS_MUTANTS=1 (swg_m1pos_val[_prod] -> val/libswg_host[_prod].so & tests): kMutants=true
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "core/arena.h"
#include "core/executor.h"
#include "core/lane.h"
#include "phys/conv_reduce.h"
#include "phys/m1pos_point.h"
#include "phys/transport_point.h"
#include "point/m1pos_exec.h"
#include "point/m1pos_xnl_bridge.h"

#ifndef SWG_M1POS_MUTANTS
#define SWG_M1POS_MUTANTS 0
#endif

namespace swg {
namespace {

double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

void* host_alloc(uint64_t bytes, void*) {
  const uint64_t sz = bytes > 0 ? ((bytes + 255ull) / 256ull) * 256ull : 256ull;
  return std::aligned_alloc(256, static_cast<size_t>(sz));
}
void host_free(void* p, void*) { std::free(p); }

template <bool kMutants, M1PosMode kMode>
class CpuM1PosExec final : public M1PosExec {
 public:
  using L = DirFast;
  using PointFn = M1PosPointFn<L, ActiveFpProfile, math::DefaultProfile, kMutants, kMode, M1FastVariant::kGeneric>;
  using XnlPointFn = std::conditional_t<
      kMode == kM1ModeFast,
      M1PosPointFn<L, ActiveFpProfile, math::DefaultProfile, kMutants, kMode, M1FastVariant::kSmemMemnl4>, PointFn>;

  ~CpuM1PosExec() override { destroy(); }
  const char* name() const override { return "cpu"; }
  int32_t ncols_dev() const override { return ncols_; }
  int32_t slot_reals() const override { return xnl_active_ ? eff_slot_reals_ : (tab_ ? tab_->ws_reals : 0); }
  M1PosMode mode() const override { return kMode; }
  int32_t ndepth() const override { return ndepth_; }
  bool stored_qtl2_active() const override { return stored_qtl2_; }
  bool no_dia_active() const override { return false; }
  bool smem_tile_active() const override { return xnl_active_; }
  bool xnl_memnl4_active() const override { return xnl_active_; }
  uint64_t xnl_generation() const override { return xnl_state_ ? xnl_state_->generation : 0ull; }
  uint32_t xnl_crown_events() const override {
    return xnl_state_ ? xnl_state_->default_ctx.crown_events_or : 0u;
  }
  uint64_t xnl_plan_device_bytes() const override {
    return (xnl_state_ && xnl_state_->active_plan) ? static_cast<uint64_t>(xnl_state_->active_plan->device_bytes()) : 0ull;
  }
  bool set_xnl_crown_mutant(int32_t mut, std::string* err) override {
    if (!kMutants && mut != phys::xnl::kXnlCrownMutNone) {
      return fail(err, "XNL crown mutants are compiled out of release build");
    }
    if (!xnl_active_ || !xnl_state_) return fail(err, "XNL hoisted mode not active");
    xnl_state_->crown_mutant = mut;
    xnl_state_->mut_plan.reset();
    xnl_state_->active_plan_owner = tab_->xnl_ring_plan;
    xnl_state_->active_plan = xnl_state_->active_plan_owner.get();
    if constexpr (kMutants) {
      if (phys::xnl::xnl_mutant_affects_plan_build(mut)) {
        auto mp = std::make_unique<phys::xnl::XnlRingPlanHost>();
        const phys::xnl::XnlPlanStatus pst = mp->build<true>(
            tab_->xnl_cfg, xnl_state_->spcsig_copy.data(), tab_->xnl_spcdir.data(), msc_, mdc_,
            (np_ > 1) ? (tab_->dep2.data() + 1) : nullptr, (np_ > 1) ? (np_ - 1) : 0, mut);
        if (pst != phys::xnl::XnlPlanStatus::kOk) {
          return fail(err, "mutant XnlRingPlanHost::build failed");
        }
        xnl_state_->active_plan = mp.get();
        xnl_state_->mut_plan = std::move(mp);
      }
    }
    if (xnl_state_->default_ctx.init(xnl_state_->active_plan, false, err) != phys::xnl::XnlPlanStatus::kOk) {
      return false;
    }
    for (int32_t d = 0; d < ndepth_; ++d) {
      if (m1pos_build_xnl_depth_plan<kMutants>(*tab_, *xnl_state_->active_plan, tab_->xnl_cfg, mut,
                                               &xnl_state_->depth_plans[static_cast<size_t>(d)], err) !=
          phys::xnl::XnlPlanStatus::kOk) {
        return false;
      }
    }
    return true;
  }
  void set_xnl_force_stale_gen(bool enable) override {
    if (xnl_state_) xnl_state_->force_stale_gen = enable;
  }
  void set_xnl_eval_hook(M1PosXnlEvalFn fn, void* ctx) override {
    if (xnl_state_) {
      xnl_state_->custom_eval_fn = fn;
      xnl_state_->custom_eval_ctx = ctx;
    }
  }

  bool create_m1pos(const TExecSpec& spec, const M1PosTables& tab, const M1PosExecOptions& opt, std::string* err) override {
    const double t0 = now();
    s_ = spec;
    tab_ = &tab;
    opt_ = opt;
    stored_qtl2_ = false;
    if (spec.tab != &tab.t) return fail(err, "TExecSpec::tab must point to M1PosTables::t");
    if (!kMutants && (tab.base.mutant != kM1MutNone || tab.t.params.mutant != 0))
      return fail(err, "gate mutants are compiled out of this build");
    if (spec.ncase < 0) return fail(err, "negative ncase");
    if (spec.max_scatter != 0) return fail(err, "M1-POS does not support scatter");
    if (tab.base.dsxs_fast != 0 && opt.adddis_path == kM1AdddisPathForceSerial)
      return fail(err, "kM1AdddisPathForceSerial requires generic kM1ModeAdddis tables (build with force_generic_adddis=true)");
    if ((tab.has_sl || (tab.t.params.nstatc == 1 && tab.base.itermx > 1)) && !spec.ac1)
      return fail(err, "nonstationary ITERMX>1 or PROPSC=3 requires spec.ac1 = true");
    const std::string lay = spec.layout_freq ? std::string("freq") : (spec.layout.empty() ? std::string("dir") : spec.layout);
    if (lay != "dir") return fail(err, "m1pos runs the dir layout only");

    const TTables& t = tab.t;
    np_ = t.npoint;
    mdc_ = t.mdc;
    msc_ = t.msc;
    nb_ = mdc_ * msc_;
    cap_ = spec.ncase;
    ncols_ = tab.base.ncols_dev;
    nforcing_ = (opt.nforcing > 1) ? opt.nforcing : 1;
    if (nforcing_ != 1 && nforcing_ != cap_) return fail(err, "nforcing must be 1 or ncase");
    ndepth_ = (opt.ndepth > 1) ? opt.ndepth : 1;
    if (ndepth_ != 1 && ndepth_ != cap_) return fail(err, "ndepth must be 1 or ncase");
    const bool has_wind = tab.base.iwind != 0;
    const bool has_wcap = tab.forcing.frozen_p_ok;
    if (ndepth_ > 1) {
      if (tab.has_sl || tab.has_dyndep_itfre) return fail(err, "ndepth > 1 does not support PROPSC=3 or DYNDEP+ITFRE");
      if ((has_wind || has_wcap) && nforcing_ != cap_)
        return fail(err, "ndepth > 1 with wind/wcap requires nforcing == ncase");
      if (tab.sched_token == 0) return fail(err, "ndepth > 1 requires a base-topology template sched_token");
    }
    for (int s = 0; s < 4; ++s) base_ntasks_[s] = static_cast<int32_t>(t.level_geom[s].size());

    UnifiedExecConfig ucfg;
    ucfg.executor = spec.executor.empty() ? "levels" : spec.executor;
    ucfg.mapping = "thread";
    ucfg.layout = L::name();
    ucfg.max_slots = spec.max_slots;
    ucfg.seed = spec.seed;
    ucfg.allow_zero_capacity = true;
    xnl_active_ = false;
    xnl_exec_.reset();
    xnl_state_.reset();
    eff_slot_reals_ = tab.ws_reals;
    if (tab.has_xnl) {
      if constexpr (kMode != kM1ModeFast) {
        return fail(err, "IQUAD=51/52/53 hoisted XNL requires kM1ModeFast");
      }
      if (t.cloc.empty() || t.cgo_div_cloc.empty()) {
        return fail(err, "IQUAD=51/52/53 hoisted XNL requires CLOC/CGO_DIV_CLOC tables");
      }
      xnl_active_ = true;
      const bool has_dspher = (tab.base.dspher != 0);
      smem_ndir_ = t.max_sector_dirs > 0 ? t.max_sector_dirs : 1;
      smem_planes_ = 3;
      smem_hdr_reals_ = phys::m1f_hdr_reals(msc_, mdc_, has_dspher);
      smem_ovl_reals_ = phys::m1f_ovl_reals(msc_, mdc_, smem_ndir_, smem_planes_);
      cttmp_hdr_off_ = has_dspher ? (phys::kFS_Count + 2 * msc_) : -1;
      int64_t compact_reals = 0;
      lta_buf_off_ = -1;
      if (tab.base.itriad == 1) {
        lta_buf_off_ = 0;
        compact_reals += 2 * static_cast<int64_t>(mdc_) * static_cast<int64_t>(tab.base.triad.lta_rows);
      }
      int64_t nl_need = 0;
      if (tab.base.itriad == 1 && msc_ > nl_need) nl_need = msc_;
      if (tab.base.itriad == 5) {
        const int64_t otf = dcta_otf_tmp_reals(msc_, tab.base.triad.msc4d);
        if (otf > nl_need) nl_need = otf;
      }
      nl_tmp_off_ = static_cast<int32_t>(compact_reals);
      compact_reals += nl_need;
      eff_slot_reals_ = static_cast<int32_t>(compact_reals);
      const int32_t eff_guard = eff_slot_reals_ > 0 ? kTSlotGuard : 0;
      const int32_t want_smem = smem_hdr_reals_ + smem_ovl_reals_;
      xnl_exec_ = std::make_unique<CpuExecutor<XnlPointFn, L, ActiveFpProfile>>();
      if (!xnl_exec_->init(cap_, t.exec_sched, ucfg, eff_slot_reals_, eff_guard, want_smem, spec.allow_unproven_dag,
                           &arena_, err)) {
        return false;
      }
    } else {
      if (!exec_.init(cap_, t.exec_sched, ucfg, tab.ws_reals, kTSlotGuard, 0, spec.allow_unproven_dag, &arena_, err))
        return false;
    }

    const int64_t rsz = static_cast<int64_t>(sizeof(real));
    const int64_t cap_alloc = cap_ > 0 ? cap_ : 1;
    const int64_t gd = static_cast<int64_t>(ndepth_);
    uint64_t ac2_b = 0, ac1_b = 0, memnl4_b = 0, cols_b = 0, cs_b = 0, dep_b = 0, tbl_b = 0, sp_tbl_b = 0, spec_b = 0,
             sbot_b = 0, sph_b = 0;
    uint64_t wpt_b = 0, dd_b = 0, fz_b = 0, af_b = 0, q1_b = 0, pair_b = 0, lta_b = 0, chist_b = 0, frc_b = 0;
    uint64_t cas_b = 0, cgo1_b = 0;
    // SBOT IBOT 2/3 with VARFR (lane m3-varcf-b1, swancom2.ftn:342-357): the FRCOEF plane COMPDA(:,JFRC2) must be bound
    if (tab.base.varfr != 0 && static_cast<int32_t>(tab.frcoef.size()) != np_) {
      if (err) *err = "m1pos cpu: VARFR with IBOT 2/3 but no FRCOEF plane of npoint values in the tables";
      return false;
    }
    if (!region_bytes(static_cast<int64_t>(cap_) * np_, static_cast<int64_t>(nb_) * rsz, "AC2", &ac2_b, err) ||
        !region_bytes(spec.ac1 ? static_cast<int64_t>(cap_) * np_ : 0, static_cast<int64_t>(nb_) * rsz, "AC1", &ac1_b, err) ||
        !region_bytes(xnl_active_ ? static_cast<int64_t>(cap_) * np_ : 0, static_cast<int64_t>(nb_) * rsz, "MEMNL4", &memnl4_b, err) ||
        !region_bytes(static_cast<int64_t>(cap_) * ncols_, static_cast<int64_t>(np_) * rsz, "columns", &cols_b, err) ||
        !region_bytes(cap_alloc, static_cast<int64_t>(sizeof(M1PosCaseState)), "M1PosCaseState", &cs_b, err) ||
        !region_bytes(gd * np_, rsz, "DEP2", &dep_b, err) ||
        !region_bytes(gd * np_, static_cast<int64_t>(msc_) * rsz, "wave tables", &tbl_b, err) ||
        !region_bytes(xnl_active_ ? gd * np_ : 0, static_cast<int64_t>(msc_) * rsz, "SPROSD tables", &sp_tbl_b, err) ||
        !region_bytes(static_cast<int64_t>(7 * msc_ + 2 * mdc_), rsz, "spectral tables", &spec_b, err) ||
        !region_bytes(gd * static_cast<int64_t>(tab.sbot.size()), static_cast<int64_t>(sizeof(SbotEntry)), "SBOT", &sbot_b, err) ||
        !region_bytes(static_cast<int64_t>(tab.coslat.size()), rsz, "COSLAT", &sph_b, err) ||
        !region_bytes(gd * static_cast<int64_t>(tab.frcoef.size()), rsz, "FRCOEF", &frc_b, err) ||
        !region_bytes(static_cast<int64_t>(tab.cas.size()), rsz, "CAS", &cas_b, err) ||
        !region_bytes(static_cast<int64_t>(tab.cgo_dep1.size()), rsz, "CGO_DEP1", &cgo1_b, err) ||
        !region_bytes(has_wind ? static_cast<int64_t>(nforcing_) * np_ : 0, static_cast<int64_t>(sizeof(M1PosWPoint)), "WPoint", &wpt_b, err) ||
        !region_bytes(has_wind ? static_cast<int64_t>(nforcing_) * np_ : 0, static_cast<int64_t>(mdc_) * rsz, "DIRDIS", &dd_b, err) ||
        !region_bytes(has_wcap ? static_cast<int64_t>(nforcing_) * np_ : 0, static_cast<int64_t>(msc_) * rsz, "frozen P", &fz_b, err) ||
        !region_bytes(static_cast<int64_t>(tab.af11.size()), rsz, "AF11", &af_b, err) ||
        !region_bytes(static_cast<int64_t>(tab.qtl1.size()), rsz, "QTL1", &q1_b, err) ||
        !region_bytes(static_cast<int64_t>(tab.pair_is1.size()), static_cast<int64_t>(sizeof(int16_t)), "DCTA pairs", &pair_b, err) ||
        !region_bytes(gd * static_cast<int64_t>(tab.lta_qtl2.size()), rsz, "LTA QTL2", &lta_b, err) ||
        !region_bytes(static_cast<int64_t>(cap_) * kConvNumArrays, static_cast<int64_t>(np_) * rsz, "convergence history", &chist_b, err))
      return false;

    r_ac2_ = arena_.reserve("AC2 [B][k][is][id]", ac2_b);
    r_ac1_ = spec.ac1 ? arena_.reserve("AC1 [B][k][is][id]", ac1_b) : -1;
    r_memnl4_ = xnl_active_ ? arena_.reserve("MEMNL4 [B][k][is][id]", memnl4_b) : -1;
    r_cols_ = arena_.reserve("columns [B][ncols][k]", cols_b);
    r_cases_ = arena_.reserve("M1PosCaseState [B]", cs_b);
    r_convhist_ = arena_.reserve("conv history [B][10][k]", chist_b);
    r_convmask_ = arena_.reserve("conv mask [Gd][k]", static_cast<uint64_t>(gd * (np_ > 0 ? np_ : 1)));
    r_dep_ = arena_.reserve("DEP2 [Gd][k]", dep_b);
    r_kwave_ = arena_.reserve("KWAVE [Gd][k][is]", tbl_b);
    r_cgo_ = arena_.reserve("CGO [Gd][k][is]", tbl_b);
    r_sinh2_ = arena_.reserve("SINH2 [Gd][k][is]", tbl_b);
    r_cloc_ = xnl_active_ ? arena_.reserve("CLOC [Gd][k][is]", sp_tbl_b) : -1;
    r_ca_ = xnl_active_ ? arena_.reserve("CGO/CLOC [Gd][k][is]", sp_tbl_b) : -1;
    r_spec_ = arena_.reserve("spectral tables", spec_b);
    r_sbot_ = arena_.reserve("SBOT [Gd][k][is]", sbot_b);
    r_frcoef_ = arena_.reserve("FRCOEF [Gd][k]", frc_b);
    r_coslat_ = arena_.reserve("COSLAT [k]", sph_b);
    r_tanlat_ = arena_.reserve("TANLAT [k]", sph_b);
    r_cas_ = cas_b > 0 ? arena_.reserve("CAS [k][is]", cas_b) : -1;
    r_cgo1_ = cgo1_b > 0 ? arena_.reserve("CGO_DEP1 [k][is]", cgo1_b) : -1;
    r_wpt_ = arena_.reserve("WPoint [Gf][k]", wpt_b);
    r_dirdis_ = arena_.reserve("DIRDIS [Gf][k][id]", dd_b);
    r_fzh_ = arena_.reserve("frozen P/2 [Gf][k][is]", fz_b);
    r_fzp_ = arena_.reserve("frozen f2pow [Gf][k][is]", fz_b);
    r_fzf_ = arena_.reserve("frozen fac2 [Gf][k][is]", fz_b);
    r_af11_ = arena_.reserve("AF11 [is]", af_b);
    r_qtl1_ = arena_.reserve("DCTA QTL1 [2*msc4d]", q1_b);
    r_pis1_ = arena_.reserve("DCTA pair_is1", pair_b);
    r_pis2_ = arena_.reserve("DCTA pair_is2", pair_b);
    r_lta_ = arena_.reserve("LTA QTL2 [Gd][k][2*msc]", lta_b);
    for (int s = 0; s < 4; ++s) {
      r_geom_[s] = arena_.reserve("task geom sweep " + std::to_string(s + 1),
                                  static_cast<uint64_t>(gd) * t.level_geom[s].size() * sizeof(TTaskGeom));
      r_tstate_[s] = arena_.reserve("task state sweep " + std::to_string(s + 1),
                                    static_cast<uint64_t>(gd) * t.level_state[s].size() * sizeof(TTaskState));
      r_sl_[s] = tab.has_sl ? arena_.reserve("SL task sweep " + std::to_string(s + 1), tab.sl_tasks[s].size() * sizeof(M1PosSlTask)) : -1;
    }

    r_dcta_qtl2_ = -1;
    if (tab.base.itriad == 5 && tab.base.triad.msc4d > 0 && opt.qtl2_mode != M1Qtl2Mode::ForceOtf) {
      uint64_t q2_b = 0;
      if (region_bytes(gd * np_, static_cast<int64_t>(2 * tab.base.triad.msc4d) * rsz, "DCTA QTL2", &q2_b, nullptr)) {
        const uint64_t q2_aligned = (q2_b + 255ull) & ~255ull;
        constexpr uint64_t kSoftCapBytes = 256ull * 1024ull * 1024ull;
        const bool want_store = (opt.qtl2_mode == M1Qtl2Mode::ForceStored) ||
                                (q2_b <= kSoftCapBytes && (spec.budget_bytes == 0 || arena_.planned_bytes() + q2_aligned <= spec.budget_bytes));
        if (want_store) {
          r_dcta_qtl2_ = arena_.reserve("DCTA QTL2 [Gd][k][2*msc4d]", q2_b);
          stored_qtl2_ = true;
        }
      }
    }

    if (xnl_active_ && spec.budget_bytes > 0 && arena_.planned_bytes() + tab.xnl_plan_bytes > spec.budget_bytes) {
      return fail(err, "arena + XNL plan bytes exceed spec.budget_bytes");
    }
    if (!arena_.admit(spec.budget_bytes, err)) return false;
    if (!arena_.commit(host_alloc, host_free, nullptr, err)) return false;
    if (xnl_active_) {
      xnl_exec_->post_commit(&arena_, kTCanaryBits);
    } else {
      exec_.post_commit(&arena_, kTCanaryBits);
    }
    const double t1 = now();
    rep_.seconds_arena = t1 - t0;

    const size_t dep_slot_b = static_cast<size_t>(np_) * sizeof(real);
    const size_t tbl_slot_b = static_cast<size_t>(np_) * static_cast<size_t>(msc_) * sizeof(real);
    const size_t sbot_slot_b = tab.sbot.size() * sizeof(SbotEntry);
    const size_t frc_slot_b = tab.frcoef.size() * sizeof(real);
    const size_t lta_slot_b = tab.lta_qtl2.size() * sizeof(real);
    for (int32_t d = 0; d < ndepth_; ++d) {
      std::memcpy(static_cast<real*>(arena_.ptr(r_dep_)) + static_cast<size_t>(d) * static_cast<size_t>(np_), tab.dep2.data(), dep_slot_b);
      std::memcpy(static_cast<real*>(arena_.ptr(r_kwave_)) + static_cast<size_t>(d) * static_cast<size_t>(np_) * static_cast<size_t>(msc_),
                  t.kwave.data(), tbl_slot_b);
      std::memcpy(static_cast<real*>(arena_.ptr(r_cgo_)) + static_cast<size_t>(d) * static_cast<size_t>(np_) * static_cast<size_t>(msc_),
                  t.cgo.data(), tbl_slot_b);
      std::memcpy(static_cast<real*>(arena_.ptr(r_sinh2_)) + static_cast<size_t>(d) * static_cast<size_t>(np_) * static_cast<size_t>(msc_),
                  t.sinh2.data(), tbl_slot_b);
      if (r_cloc_ >= 0 && r_ca_ >= 0) {
        std::memcpy(static_cast<real*>(arena_.ptr(r_cloc_)) + static_cast<size_t>(d) * static_cast<size_t>(np_) * static_cast<size_t>(msc_),
                    t.cloc.data(), tbl_slot_b);
        std::memcpy(static_cast<real*>(arena_.ptr(r_ca_)) + static_cast<size_t>(d) * static_cast<size_t>(np_) * static_cast<size_t>(msc_),
                    t.cgo_div_cloc.data(), tbl_slot_b);
      }
      if (np_ > 0) {
        uint8_t* cm = static_cast<uint8_t*>(arena_.ptr(r_convmask_)) + static_cast<size_t>(d) * static_cast<size_t>(np_);
        if (static_cast<int32_t>(t.conv_mask.size()) == np_) std::memcpy(cm, t.conv_mask.data(), static_cast<size_t>(np_));
        else std::memset(cm, 0, static_cast<size_t>(np_));
      }
      if (sbot_slot_b > 0)
        std::memcpy(static_cast<SbotEntry*>(arena_.ptr(r_sbot_)) + static_cast<size_t>(d) * tab.sbot.size(), tab.sbot.data(), sbot_slot_b);
      if (frc_slot_b > 0)
        std::memcpy(static_cast<real*>(arena_.ptr(r_frcoef_)) + static_cast<size_t>(d) * tab.frcoef.size(), tab.frcoef.data(), frc_slot_b);
      if (lta_slot_b > 0)
        std::memcpy(static_cast<real*>(arena_.ptr(r_lta_)) + static_cast<size_t>(d) * tab.lta_qtl2.size(), tab.lta_qtl2.data(), lta_slot_b);
      for (int s = 0; s < 4; ++s) {
        std::memcpy(static_cast<TTaskGeom*>(arena_.ptr(r_geom_[s])) + static_cast<size_t>(d) * t.level_geom[s].size(),
                    t.level_geom[s].data(), t.level_geom[s].size() * sizeof(TTaskGeom));
        std::memcpy(static_cast<TTaskState*>(arena_.ptr(r_tstate_[s])) + static_cast<size_t>(d) * t.level_state[s].size(),
                    t.level_state[s].data(), t.level_state[s].size() * sizeof(TTaskState));
      }
    }
    real* sp = static_cast<real*>(arena_.ptr(r_spec_));
    std::memcpy(sp, spec.spcsig, static_cast<size_t>(msc_) * sizeof(real));
    std::memcpy(sp + msc_, tab.sigpow6.data(), static_cast<size_t>(6 * msc_) * sizeof(real));
    std::memcpy(sp + 7 * msc_, t.ecos.data(), static_cast<size_t>(mdc_) * sizeof(real));
    std::memcpy(sp + 7 * msc_ + mdc_, t.esin.data(), static_cast<size_t>(mdc_) * sizeof(real));
    if (sph_b > 0) {
      std::memcpy(arena_.ptr(r_coslat_), tab.coslat.data(), sph_b);
      std::memcpy(arena_.ptr(r_tanlat_), tab.tanlat.data(), sph_b);
    }
    if (cas_b > 0) std::memcpy(arena_.ptr(r_cas_), tab.cas.data(), cas_b);
    if (cgo1_b > 0) std::memcpy(arena_.ptr(r_cgo1_), tab.cgo_dep1.data(), cgo1_b);
    if (af_b > 0) std::memcpy(arena_.ptr(r_af11_), tab.af11.data(), af_b);
    if (q1_b > 0) std::memcpy(arena_.ptr(r_qtl1_), tab.qtl1.data(), q1_b);
    if (pair_b > 0) {
      std::memcpy(arena_.ptr(r_pis1_), tab.pair_is1.data(), pair_b);
      std::memcpy(arena_.ptr(r_pis2_), tab.pair_is2.data(), pair_b);
    }
    for (int s = 0; s < 4; ++s) {
      if (r_sl_[s] >= 0 && !tab.sl_tasks[s].empty())
        std::memcpy(arena_.ptr(r_sl_[s]), tab.sl_tasks[s].data(), tab.sl_tasks[s].size() * sizeof(M1PosSlTask));
    }
    if (stored_qtl2_ && np_ > 0) {
      precompute_dcta_qtl2_slot(0);
      const size_t q2_slot_b = static_cast<size_t>(np_) * static_cast<size_t>(2 * tab.base.triad.msc4d) * sizeof(real);
      for (int32_t d = 1; d < ndepth_; ++d) {
        std::memcpy(static_cast<real*>(arena_.ptr(r_dcta_qtl2_)) + static_cast<size_t>(d) * static_cast<size_t>(np_) * static_cast<size_t>(2 * tab.base.triad.msc4d),
                    arena_.ptr(r_dcta_qtl2_), q2_slot_b);
      }
    }
    if (ac2_b > 0) std::memset(arena_.ptr(r_ac2_), 0, ac2_b);
    if (ac1_b > 0) std::memset(arena_.ptr(r_ac1_), 0, ac1_b);
    if (memnl4_b > 0) std::memset(arena_.ptr(r_memnl4_), 0, memnl4_b);
    if (cols_b > 0) std::memset(arena_.ptr(r_cols_), 0, cols_b);
    if (xnl_active_) {
      xnl_state_ = std::make_unique<M1PosXnlCpuState>();
      if (!xnl_state_->init(tab, ndepth_, cap_, kMutants, static_cast<const real*>(arena_.ptr(r_spec_)), err)) {
        destroy();
        return false;
      }
    }
    M1PosCaseState* cs = static_cast<M1PosCaseState*>(arena_.ptr(r_cases_));
    for (int32_t c = 0; c < cap_alloc; ++c) {
      cs[c] = M1PosCaseState{};
      cs[c].logical_id = c;
      cs[c].resident_slot = c;
      cs[c].params = t.params;
      cs[c].mp = tab.base;
      cs[c].first_diag_packed = kNoDiagPacked;
    }
    created_ = true;
    resident_sched_token_ = tab.sched_token;
    if (has_wind && !tab.forcing.wpt.empty()) {
      for (int32_t f = 0; f < nforcing_; ++f)
        if (!upload_forcing(f, tab.forcing, err)) return false;
    }
    rep_.seconds_upload = now() - t1;
    synced_ = false;
    return true;
  }

  bool upload_depth_slot(int32_t icase, const M1PosTables& tab, std::string* err) override {
    if (!created_) return fail(err, "not created");
    if (icase < 0 || icase >= ndepth_) return fail(err, "depth slot out of range");
    if (tab.sched_token == 0 || tab.sched_token != resident_sched_token_)
      return fail(err, "upload_depth_slot requires matching base-topology sched_token");
    const TTables& t = tab.t;
    if (t.npoint != np_ || t.mdc != mdc_ || t.msc != msc_ || tab.base.ncols_dev != ncols_ || tab.mode != kMode)
      return fail(err, "upload_depth_slot grid/mode mismatch");
    if (tab.base.iwind != tab_->base.iwind || tab.base.iwcap != tab_->base.iwcap ||
        tab.forcing.frozen_p_ok != tab_->forcing.frozen_p_ok || tab.base.ibot != tab_->base.ibot ||
        tab.base.itriad != tab_->base.itriad || tab.base.iquad != tab_->base.iquad || tab.base.triad.msc4d != tab_->base.triad.msc4d ||
        tab.base.dsxs_fast != tab_->base.dsxs_fast || tab.has_dyndep_itfre || tab.has_sl || tab.sbot.size() != tab_->sbot.size() ||
        tab.frcoef.size() != tab_->frcoef.size() || tab.lta_qtl2.size() != tab_->lta_qtl2.size() ||
        tab.coslat.size() != tab_->coslat.size())
      return fail(err, "upload_depth_slot physics/table shape mismatch");
    const size_t unp = static_cast<size_t>(np_), umsc = static_cast<size_t>(msc_);
    if (tab.dep2.size() != unp || t.kwave.size() != unp * umsc || t.cgo.size() != unp * umsc || t.sinh2.size() != unp * umsc ||
        t.conv_mask.size() != unp)
      return fail(err, "upload_depth_slot depth array size mismatch");
    for (int s = 0; s < 4; ++s) {
      if (static_cast<int32_t>(t.level_geom[s].size()) != base_ntasks_[s] ||
          static_cast<int32_t>(t.level_state[s].size()) != base_ntasks_[s])
        return fail(err, "upload_depth_slot task count mismatch");
    }
    const size_t sc = static_cast<size_t>(icase);
    // Pre-validate XNL depth plan BEFORE mutating any arena buffer (atomic fail-closed on missing bq_key/first_raw_depth_bits!)
    M1PosXnlDepthPlan new_dp{};
    if (xnl_active_ && xnl_state_) {
      if (m1pos_build_xnl_depth_plan<kMutants>(tab, *xnl_state_->active_plan, tab_->xnl_cfg, xnl_state_->crown_mutant,
                                               &new_dp, err) != phys::xnl::XnlPlanStatus::kOk) {
        return false;
      }
    }
    std::memcpy(static_cast<real*>(arena_.ptr(r_dep_)) + sc * unp, tab.dep2.data(), unp * sizeof(real));
    std::memcpy(static_cast<real*>(arena_.ptr(r_kwave_)) + sc * unp * umsc, t.kwave.data(), unp * umsc * sizeof(real));
    std::memcpy(static_cast<real*>(arena_.ptr(r_cgo_)) + sc * unp * umsc, t.cgo.data(), unp * umsc * sizeof(real));
    std::memcpy(static_cast<real*>(arena_.ptr(r_sinh2_)) + sc * unp * umsc, t.sinh2.data(), unp * umsc * sizeof(real));
    if (r_cloc_ >= 0 && r_ca_ >= 0) {
      if (t.cloc.size() != unp * umsc || t.cgo_div_cloc.size() != unp * umsc)
        return fail(err, "upload_depth_slot SPROSD table size mismatch");
      std::memcpy(static_cast<real*>(arena_.ptr(r_cloc_)) + sc * unp * umsc, t.cloc.data(), unp * umsc * sizeof(real));
      std::memcpy(static_cast<real*>(arena_.ptr(r_ca_)) + sc * unp * umsc, t.cgo_div_cloc.data(), unp * umsc * sizeof(real));
    }
    if (np_ > 0) std::memcpy(static_cast<uint8_t*>(arena_.ptr(r_convmask_)) + sc * unp, t.conv_mask.data(), unp);
    if (!tab.sbot.empty())
      std::memcpy(static_cast<SbotEntry*>(arena_.ptr(r_sbot_)) + sc * tab.sbot.size(), tab.sbot.data(),
                  tab.sbot.size() * sizeof(SbotEntry));
    if (!tab.frcoef.empty())
      std::memcpy(static_cast<real*>(arena_.ptr(r_frcoef_)) + sc * tab.frcoef.size(), tab.frcoef.data(),
                  tab.frcoef.size() * sizeof(real));
    if (!tab.lta_qtl2.empty())
      std::memcpy(static_cast<real*>(arena_.ptr(r_lta_)) + sc * tab.lta_qtl2.size(), tab.lta_qtl2.data(),
                  tab.lta_qtl2.size() * sizeof(real));
    for (int s = 0; s < 4; ++s) {
      const size_t nt = static_cast<size_t>(base_ntasks_[s]);
      std::memcpy(static_cast<TTaskGeom*>(arena_.ptr(r_geom_[s])) + sc * nt, t.level_geom[s].data(), nt * sizeof(TTaskGeom));
      std::memcpy(static_cast<TTaskState*>(arena_.ptr(r_tstate_[s])) + sc * nt, t.level_state[s].data(), nt * sizeof(TTaskState));
    }
    if (stored_qtl2_ && np_ > 0) precompute_dcta_qtl2_slot(icase);
    if (xnl_active_ && xnl_state_) {
      xnl_state_->depth_plans[sc] = std::move(new_dp);
    }
    return true;
  }

  void set_options(const M1PosExecOptions& o) override {
    opt_.canary = o.canary;
    opt_.frozen_p = o.frozen_p;
    opt_.adddis_path = o.adddis_path;
    synced_ = false;
  }

  bool upload_forcing(int32_t icase, const M1PosForcing& f, std::string* err) override {
    if (!created_) return fail(err, "not created");
    if (icase < 0 || icase >= nforcing_) return fail(err, "forcing slot out of range");
    if (tab_->base.iwind == 0) return true;
    const size_t unp = static_cast<size_t>(np_), umdc = static_cast<size_t>(mdc_), umsc = static_cast<size_t>(msc_);
    if (f.wpt.size() != unp || f.dirdis.size() != unp * umdc) return fail(err, "malformed forcing tables");
    std::memcpy(static_cast<M1PosWPoint*>(arena_.ptr(r_wpt_)) + static_cast<size_t>(icase) * unp, f.wpt.data(),
                unp * sizeof(M1PosWPoint));
    std::memcpy(static_cast<real*>(arena_.ptr(r_dirdis_)) + static_cast<size_t>(icase) * unp * umdc, f.dirdis.data(),
                unp * umdc * sizeof(real));
    if (tab_->forcing.frozen_p_ok) {
      if (f.fz_halfp.size() != unp * umsc) return fail(err, "malformed frozen P tables");
      const size_t off = static_cast<size_t>(icase) * unp * umsc;
      std::memcpy(static_cast<real*>(arena_.ptr(r_fzh_)) + off, f.fz_halfp.data(), unp * umsc * sizeof(real));
      std::memcpy(static_cast<real*>(arena_.ptr(r_fzp_)) + off, f.fz_f2pow.data(), unp * umsc * sizeof(real));
      std::memcpy(static_cast<real*>(arena_.ptr(r_fzf_)) + off, f.fz_fac2.data(), unp * umsc * sizeof(real));
    }
    return true;
  }

  bool upload_state(int32_t icase, const real* ac2, const real* ac1, std::string* err) override {
    if (!check_case(icase, err)) return false;
    if (ac1) {
      if (r_ac1_ < 0) return fail(err, "AC1 not allocated (spec.ac1 == false)");
      std::memcpy(ac1_case(icase), ac1, state_case_bytes());
    }
    if (ac2) std::memcpy(ac2_case(icase), ac2, state_case_bytes());
    return true;
  }
  bool copy_ac1(std::string* err) override {
    if (!created_) return fail(err, "not created");
    if (r_ac1_ < 0) return fail(err, "AC1 not allocated (spec.ac1 == false)");
    if (cap_ > 0 && state_case_bytes() > 0)
      std::memcpy(arena_.ptr(r_ac1_), arena_.ptr(r_ac2_), static_cast<size_t>(cap_) * state_case_bytes());
    ++rep_.aux_launches;
    return true;
  }
  bool upload_m1cols(int32_t icase, const real* cols, std::string* err) override {
    if (!check_case(icase, err)) return false;
    std::memcpy(cols_case(icase), cols, m1cols_case_bytes());
    return true;
  }
  bool download_m1cols(int32_t icase, real* cols, std::string* err) override {
    if (!check_case(icase, err)) return false;
    std::memcpy(cols, cols_case(icase), m1cols_case_bytes());
    return true;
  }
  bool download_state(int32_t icase, real* ac2, real* ac1, real* cols, std::string* err) override {
    if (!check_case(icase, err)) return false;
    if (ac1) {
      if (r_ac1_ < 0) return fail(err, "AC1 not allocated (spec.ac1 == false)");
      std::memcpy(ac1, ac1_case(icase), state_case_bytes());
    }
    if (ac2) std::memcpy(ac2, ac2_case(icase), state_case_bytes());
    if (cols) std::memcpy(cols, cols_case(icase), static_cast<size_t>(kNumCols) * static_cast<size_t>(np_) * sizeof(real));
    return true;
  }
  bool set_active(const int32_t* slots, int32_t n, std::string* err, const int32_t* logical_ids = nullptr) override {
    if (!created_) return fail(err, "not created");
    if (xnl_active_) {
      if (!xnl_exec_->set_active(slots, n, err, logical_ids)) return false;
    } else {
      if (!exec_.set_active(slots, n, err, logical_ids)) return false;
    }
    synced_ = false;
    return true;
  }
  int32_t active_count() const override { return created_ ? active_n() : 0; }
  bool reset_counters(std::string* err) override {
    if (!created_) return fail(err, "not created");
    M1PosCaseState* cs = static_cast<M1PosCaseState*>(arena_.ptr(r_cases_));
    for (int32_t c = 0; c < cap_; ++c) {
      cs[c].first_diag_packed = kNoDiagPacked;
      std::memset(cs[c].counters, 0, sizeof(cs[c].counters));
    }
    if (xnl_state_) {
      xnl_state_->default_ctx.crown_events_or = phys::xnl::kXnlCrownNone;
      std::fill(xnl_state_->pt_gen.begin(), xnl_state_->pt_gen.end(), 0ull);
    }
    return true;
  }
  bool zero_cols(uint32_t colmask, std::string* err) override {
    if (!created_) return fail(err, "not created");
    const int32_t nact = active_n();
    const uint32_t mask = (colmask & ((1u << kNumCols) - 1u)) | (tab_->extra_zero << kNumCols);
    if (nact == 0 || mask == 0) return true;
    const int32_t* act = active_ptr();
    for (int32_t i = 0; i < nact; ++i) {
      real* base = cols_case(act[i]);
      for (int32_t c = 0; c < ncols_; ++c)
        if ((mask >> c) & 1u) std::memset(base + static_cast<size_t>(c) * static_cast<size_t>(np_), 0, static_cast<size_t>(np_) * sizeof(real));
    }
    ++rep_.aux_launches;
    return true;
  }
  bool set_iter_params(int32_t iter, const TParams& tp, const M1PosParams& mp, std::string* err) override {
    if (!created_) return fail(err, "not created");
    if (!kMutants && (tp.mutant != 0 || mp.mutant != kM1MutNone)) return fail(err, "gate mutants are compiled out of this build");
    if (mp.dsxs_fast != 0 && mp.adddis_path == kM1AdddisPathForceSerial)
      return fail(err, "kM1AdddisPathForceSerial requires generic kM1ModeAdddis tables (build with force_generic_adddis=true)");
    const int32_t nact = active_n();
    if (nact == 0) return true;
    M1PosCaseState* cs = static_cast<M1PosCaseState*>(arena_.ptr(r_cases_));
    const int32_t* act = active_ptr();
    for (int32_t i = 0; i < nact; ++i) {
      M1PosCaseState& c = cs[act[i]];
      c.iter = iter;
      c.params = tp;
      c.predictor = tp.predictor;
      c.precor_active = (tab_->precor && iter == 1 && mp.mutant != kM1MutPrecorDrop) ? 1 : 0;
      c.mp = mp;
    }
    last_tp_ = tp;
    last_mp_ = mp;
    last_iter_ = iter;
    synced_ = true;
    return true;
  }
  bool sweep(int s, const TParams& p, const int32_t* order, std::string* err) override {
    if (!created_) return fail(err, "not created");
    if (s < 0 || s >= 4) return fail(err, "sweep out of range");
    if (!synced_) {
      const int32_t it = p.predictor ? 1 : 2;
      const M1PosParams mp = m1pos_iter_params(*tab_, it, opt_.canary, opt_.frozen_p, opt_.adddis_path);
      if (!set_iter_params(it, p, mp, err)) return false;
    }
    return sweep_batch(s, order, err);
  }
  bool sweep_batch(int s, const int32_t* order, std::string* err) override {
    if (!created_) return fail(err, "not created");
    if (fatal_) return fail(err, fatal_err_.c_str());
    if (s < 0 || s >= 4) return fail(err, "sweep out of range");
    if (active_n() == 0) return true;
    if (xnl_active_ && xnl_state_) {
      const bool run_xnl = (last_mp_.iquad == 51 || last_mp_.iquad == 52 || last_mp_.iquad == 53);
      if (run_xnl) {
        const real* const sp = static_cast<const real*>(arena_.ptr(r_spec_));
        if (!m1pos_xnl_hoist_cpu<kMutants>(*xnl_state_, *tab_, last_mp_, last_iter_, s, ndepth_, active_ptr(),
                                           active_n(), static_cast<const real*>(arena_.ptr(r_ac2_)),
                                           static_cast<const real*>(arena_.ptr(r_dep_)), sp + msc_,
                                           static_cast<real*>(arena_.ptr(r_memnl4_)), err)) {
          return false;
        }
        uint32_t ev_mask = xnl_state_->default_ctx.crown_events_or;
        for (uint32_t evw : xnl_state_->work_ev) ev_mask |= evw;
        if ((ev_mask & phys::xnl::kXnlCrownNonFiniteGuard) != 0u) {
          fatal_ = true;
          fatal_err_ = "m1pos cpu: kXnlCrownNonFiniteGuard triggered (fail-closed)";
          return fail(err, fatal_err_.c_str());
        }
      }
      M1PosFastViews v = views(s);
      v.xnl_memnl4.memnl4 = static_cast<const real*>(arena_.ptr(r_memnl4_));
      v.xnl_memnl4.case_stride = static_cast<int64_t>(np_) * nb_;
      v.xnl_memnl4.generation = xnl_state_->generation;
      v.xnl_memnl4.iquad = last_mp_.iquad;
      v.xnl_memnl4.mode = phys::xnl::XnlMode::kStrict;
      v.xnl_memnl4.active = run_xnl;
      v.xnl_expected_gen = xnl_state_->force_stale_gen ? (xnl_state_->generation + 99ull) : xnl_state_->generation;
      v.xnl_crown_mutant = xnl_state_->crown_mutant;
      v.xnl_pt_gen = xnl_state_->pt_gen.empty() ? nullptr : xnl_state_->pt_gen.data();
      SerialLane lane;
      UnifiedSweepStats st;
      if (!xnl_exec_->run_sweep(s, v, order, false, &st, lane, err)) return false;
      rep_.launches += static_cast<uint64_t>(st.launches);
      return true;
    }
    const M1PosFastViews v = views(s);
    SerialLane lane;
    UnifiedSweepStats st;
    if (!exec_.run_sweep(s, v, order, false, &st, lane, err)) return false;
    rep_.launches += static_cast<uint64_t>(st.launches);
    return true;
  }
  bool moments(real* m, std::string* err) override {
    if (!created_) return fail(err, "not created");
    if (cap_ == 0) return true;
    const real* ac2 = static_cast<const real*>(arena_.ptr(r_ac2_));
    const real* spcsig = static_cast<const real*>(arena_.ptr(r_spec_));
    const size_t n = static_cast<size_t>(cap_) * static_cast<size_t>(np_);
    for (size_t i = 0; i < n; ++i)
      phys::transport_moments(BinView<const real, L>{ac2 + i * static_cast<size_t>(nb_), mdc_, msc_}, spcsig, mdc_, msc_, &m[2 * i],
                              &m[2 * i + 1]);
    ++rep_.aux_launches;
    ++rep_.d2h_transfers;
    ++rep_.conv_d2h_transfers;
    rep_.d2h_bytes += n * 2 * sizeof(real);
    rep_.conv_d2h_bytes += n * 2 * sizeof(real);
    return true;
  }

  bool has_device_conv() const override { return true; }
  bool conv_begin(const ConvParams& cp, std::string* err) override {
    if (!created_) return fail(err, "not created");
    if (!kMutants && cp.mutant != kConvMutNone) return fail(err, "convergence mutants are not compiled into release builds");
    if (cap_ == 0) return true;
    const real* ac2 = static_cast<const real*>(arena_.ptr(r_ac2_));
    const real* spcsig = static_cast<const real*>(arena_.ptr(r_spec_));
    const uint8_t* mask = static_cast<const uint8_t*>(arena_.ptr(r_convmask_));
    real* hist = static_cast<real*>(arena_.ptr(r_convhist_));
    const int64_t np = np_;
    int64_t mask_stride = (ndepth_ > 1) ? np : 0;
    if constexpr (kMutants) {
      if (tab_->base.mutant == kM1MutConvMaskStrideZero) mask_stride = 0;
    }
    for (int32_t c = 0; c < cap_; ++c) {
      real* hc = hist + static_cast<int64_t>(c) * kConvNumArrays * np;
      const real* ac = ac2 + static_cast<int64_t>(c) * np * nb_;
      const uint8_t* mc = mask + static_cast<int64_t>(c) * mask_stride;
      for (int64_t k = 0; k < np; ++k) {
        const uint8_t m = mc[k];
        real m0 = real(0), m1 = real(0);
        if ((m & (kConvMaskVisited | kConvMaskWet)) == (kConvMaskVisited | kConvMaskWet)) {
          phys::transport_moments(BinView<const real, L>{ac + k * nb_, mdc_, msc_}, spcsig, mdc_, msc_, &m0, &m1);
        }
        phys::conv_insac_point(k, np, m, m0, m1, cp, hc);
      }
    }
    ++rep_.aux_launches;
    return true;
  }
  bool conv_step(const ConvParams& cp, int32_t iter, bool force_active, ConvCaseSummary* out_all_cases, std::string* err) override {
    if (!created_) return fail(err, "not created");
    if (!kMutants && cp.mutant != kConvMutNone) return fail(err, "convergence mutants are not compiled into release builds");
    const int32_t nact = active_n();
    if (cap_ == 0 || nact == 0) return true;
    const real* ac2 = static_cast<const real*>(arena_.ptr(r_ac2_));
    const real* spcsig = static_cast<const real*>(arena_.ptr(r_spec_));
    const uint8_t* mask = static_cast<const uint8_t*>(arena_.ptr(r_convmask_));
    real* hist = static_cast<real*>(arena_.ptr(r_convhist_));
    const int32_t* act = active_ptr();
    const int64_t np = np_;
    int64_t mask_stride = (ndepth_ > 1) ? np : 0;
    if constexpr (kMutants) {
      if (tab_->base.mutant == kM1MutConvMaskStrideZero) mask_stride = 0;
    }
    for (int32_t i = 0; i < nact; ++i) {
      const int32_t slot = act[i];
      real* hc = hist + static_cast<int64_t>(slot) * kConvNumArrays * np;
      const real* ac = ac2 + static_cast<int64_t>(slot) * np * nb_;
      const uint8_t* mc = mask + static_cast<int64_t>(slot) * mask_stride;
      ConvCaseSummary sum{};
      for (int64_t k = 0; k < np; ++k) {
        const uint8_t m = mc[k];
        real m0 = real(0), m1 = real(0);
        if ((m & (kConvMaskVisited | kConvMaskWet)) == (kConvMaskVisited | kConvMaskWet)) {
          phys::transport_moments(BinView<const real, L>{ac + k * nb_, mdc_, msc_}, spcsig, mdc_, msc_, &m0, &m1);
        }
        const phys::ConvPointOut po = phys::conv_swstpc_point(k, np, m, m0, m1, cp, hc);
        sum.wetgrd += po.wet;
        sum.iaccur += po.acc;
        sum.nonfinite += po.nonfinite;
        if (po.hs_margin_bits < sum.hs_margin_bits) sum.hs_margin_bits = po.hs_margin_bits;
        if (po.tm_margin_bits < sum.tm_margin_bits) sum.tm_margin_bits = po.tm_margin_bits;
      }
      phys::conv_finalize_summary(cp, iter, force_active, &sum, nullptr);
      if (out_all_cases) out_all_cases[slot] = sum;
    }
    ++rep_.aux_launches;
    ++rep_.d2h_transfers;
    ++rep_.conv_d2h_transfers;
    const uint64_t bytes = static_cast<uint64_t>(nact) * sizeof(ConvCaseSummary);
    rep_.d2h_bytes += bytes;
    rep_.conv_d2h_bytes += bytes;
    return true;
  }
  bool download_conv_del(int32_t icase, real* delhs, real* deltm, std::string* err) override {
    if (!check_case(icase, err)) return false;
    const real* hc = static_cast<const real*>(arena_.ptr(r_convhist_)) + static_cast<int64_t>(icase) * kConvNumArrays * np_;
    const size_t bytes = static_cast<size_t>(np_) * sizeof(real);
    if (delhs) std::memcpy(delhs, hc + static_cast<int64_t>(phys::kConvDelhs) * np_, bytes);
    if (deltm) std::memcpy(deltm, hc + static_cast<int64_t>(phys::kConvDeltm) * np_, bytes);
    return true;
  }

  bool case_counters(int32_t icase, unsigned long long out[kTNumCounters], FirstDiag* first_diag, std::string* err) override {
    if (!check_case(icase, err)) return false;
    const M1PosCaseState& cs = static_cast<const M1PosCaseState*>(arena_.ptr(r_cases_))[icase];
    if (out) std::memcpy(out, cs.counters, kTNumCounters * sizeof(unsigned long long));
    if (first_diag) *first_diag = unpack_first_diag(cs.first_diag_packed);
    return true;
  }
  bool counters(unsigned long long out[kTNumCounters], std::string* err) override {
    if (!created_) return fail(err, "not created");
    std::memset(out, 0, kTNumCounters * sizeof(unsigned long long));
    const M1PosCaseState* cs = static_cast<const M1PosCaseState*>(arena_.ptr(r_cases_));
    for (int32_t c = 0; c < cap_; ++c)
      for (int32_t i = 0; i < kTNumCounters; ++i) out[i] += cs[c].counters[i];
    return true;
  }
  bool m1_counters(int32_t icase, unsigned long long out[kM1NumCounters], std::string* err) override {
    if (!created_) return fail(err, "not created");
    if (fatal_) return fail(err, fatal_err_.c_str());
    if (icase >= cap_) return fail(err, "case index out of range");
    if (xnl_active_ && xnl_state_) {
      uint32_t ev_mask = xnl_state_->default_ctx.crown_events_or;
      for (uint32_t evw : xnl_state_->work_ev) ev_mask |= evw;
      if ((ev_mask & phys::xnl::kXnlCrownNonFiniteGuard) != 0u) {
        fatal_ = true;
        fatal_err_ = "m1pos cpu: kXnlCrownNonFiniteGuard triggered (fail-closed)";
        return fail(err, fatal_err_.c_str());
      }
    }
    std::memset(out, 0, kM1NumCounters * sizeof(unsigned long long));
    const M1PosCaseState* cs = static_cast<const M1PosCaseState*>(arena_.ptr(r_cases_));
    for (int32_t c = 0; c < cap_; ++c) {
      if (icase >= 0 && c != icase) continue;
      for (int32_t i = 0; i < kM1NumCounters; ++i) out[i] += cs[c].counters[i];
    }
    return true;
  }
  uint64_t launches() const override { return rep_.launches + rep_.aux_launches; }
  TExecReport report() const override {
    TExecReport r = rep_;
    const UnifiedExecMetrics& m = xnl_active_ ? xnl_exec_->metrics() : exec_.metrics();
    r.executor = m.executor;
    r.mapping = m.mapping;
    r.layout = m.layout;
    r.profile = m.profile;
    r.arena_table = arena_.table(s_.budget_bytes);
    r.arena_bytes = arena_.planned_bytes();
    r.arena_allocations = arena_.allocations();
    r.arena_late_requests = arena_.late_requests();
    r.slots = m.slots;
    r.slot_high_water = m.slot_high_water;
    r.threads_per_block = m.threads_per_block;
    r.level_chunks = m.level_chunks;
    r.canary_checks = m.canary_checks;
    return r;
  }
  void destroy() override {
    xnl_state_.reset();
    xnl_exec_.reset();
    xnl_active_ = false;
    arena_.release();
    created_ = false;
    synced_ = false;
    fatal_ = false;
    fatal_err_.clear();
    resident_sched_token_ = 0;
  }

 private:
  int32_t active_n() const { return xnl_active_ ? xnl_exec_->nactive() : exec_.nactive(); }
  const int32_t* active_ptr() const { return xnl_active_ ? xnl_exec_->active_cases() : exec_.active_cases(); }
  void precompute_dcta_qtl2_slot(int32_t d) {
    const int32_t m4 = tab_->base.triad.msc4d;
    const real p_exp = tab_->base.triad.ptriad[1];
    const int64_t off_pt = static_cast<int64_t>(d) * np_;
    const uint8_t* cmask = static_cast<const uint8_t*>(arena_.ptr(r_convmask_)) + off_pt;
    std::vector<real> kp(static_cast<size_t>(msc_));
    SerialLane sl;
    real* dst_base = static_cast<real*>(arena_.ptr(r_dcta_qtl2_)) + off_pt * static_cast<int64_t>(2 * m4);
    const real* dep2 = static_cast<const real*>(arena_.ptr(r_dep_)) + off_pt;
    const real* kw = static_cast<const real*>(arena_.ptr(r_kwave_)) + off_pt * msc_;
    const real* cg = static_cast<const real*>(arena_.ptr(r_cgo_)) + off_pt * msc_;
    const real* q1 = static_cast<const real*>(arena_.ptr(r_qtl1_));
    const int16_t* p1 = static_cast<const int16_t*>(arena_.ptr(r_pis1_));
    const int16_t* p2 = static_cast<const int16_t*>(arena_.ptr(r_pis2_));
    for (int32_t k = 0; k < np_; ++k) {
      real* dst = dst_base + static_cast<int64_t>(k) * static_cast<int64_t>(2 * m4);
      if ((cmask[k] & kConvMaskWet) == 0) {
        std::memset(dst, 0, static_cast<size_t>(2 * m4) * sizeof(real));
      } else {
        dcta_regen_qtl2(sl, msc_, m4, p_exp, dep2[k], kw + static_cast<int64_t>(k) * msc_, cg + static_cast<int64_t>(k) * msc_, q1, p1,
                        p2, kp.data(), dst);
      }
    }
  }
  static bool fail(std::string* err, const char* m) {
    if (err) *err = std::string("m1pos cpu executor: ") + m;
    return false;
  }
  bool check_case(int32_t icase, std::string* err) const {
    if (!created_) return fail(err, "not created");
    if (icase < 0 || icase >= cap_) return fail(err, "case index out of range");
    return true;
  }
  size_t state_case_bytes() const { return static_cast<size_t>(np_) * static_cast<size_t>(nb_) * sizeof(real); }
  size_t m1cols_case_bytes() const { return static_cast<size_t>(ncols_) * static_cast<size_t>(np_) * sizeof(real); }
  real* ac2_case(int32_t c) { return static_cast<real*>(arena_.ptr(r_ac2_)) + static_cast<size_t>(c) * static_cast<size_t>(np_) * static_cast<size_t>(nb_); }
  real* ac1_case(int32_t c) { return static_cast<real*>(arena_.ptr(r_ac1_)) + static_cast<size_t>(c) * static_cast<size_t>(np_) * static_cast<size_t>(nb_); }
  real* cols_case(int32_t c) { return static_cast<real*>(arena_.ptr(r_cols_)) + static_cast<size_t>(c) * static_cast<size_t>(ncols_) * static_cast<size_t>(np_); }

  M1PosFastViews views(int s) const {
    M1PosFastViews v;
    const real* sp = static_cast<const real*>(arena_.ptr(r_spec_));
    v.ac2 = static_cast<real*>(arena_.ptr(r_ac2_));
    v.ac1 = (r_ac1_ >= 0) ? static_cast<const real*>(arena_.ptr(r_ac1_)) : nullptr;
    v.cols = static_cast<real*>(arena_.ptr(r_cols_));
    v.cases = static_cast<M1PosCaseState*>(arena_.ptr(r_cases_));
    v.depth_pt_stride = (ndepth_ > 1) ? static_cast<int64_t>(np_) : 0;
    v.depth_task_stride = (ndepth_ > 1) ? static_cast<int64_t>(base_ntasks_[s]) : 0;
    if constexpr (kMutants) {
      if (tab_->base.mutant == kM1MutDepthPtStrideZero) v.depth_pt_stride = 0;
      if (tab_->base.mutant == kM1MutDepthTaskStrideZero) v.depth_task_stride = 0;
    }
    v.dep2 = static_cast<const real*>(arena_.ptr(r_dep_));
    v.kwave = static_cast<const real*>(arena_.ptr(r_kwave_));
    v.cgo = static_cast<const real*>(arena_.ptr(r_cgo_));
    v.sinh2 = static_cast<const real*>(arena_.ptr(r_sinh2_));
    v.spcsig = sp;
    v.sigpow6 = sp + msc_;
    v.ecos = sp + 7 * msc_;
    v.esin = sp + 7 * msc_ + mdc_;
    v.sbot = tab_->sbot.empty() ? nullptr : static_cast<const SbotEntry*>(arena_.ptr(r_sbot_));
    v.frcoef = tab_->frcoef.empty() ? nullptr : static_cast<const real*>(arena_.ptr(r_frcoef_));
    v.coslat = tab_->coslat.empty() ? nullptr : static_cast<const real*>(arena_.ptr(r_coslat_));
    v.tanlat = tab_->tanlat.empty() ? nullptr : static_cast<const real*>(arena_.ptr(r_tanlat_));
    v.forcing_pt_stride = (nforcing_ > 1) ? static_cast<int64_t>(np_) : 0;
    v.wpt = (tab_->base.iwind != 0) ? static_cast<const M1PosWPoint*>(arena_.ptr(r_wpt_)) : nullptr;
    v.dirdis = (tab_->base.iwind != 0) ? static_cast<const real*>(arena_.ptr(r_dirdis_)) : nullptr;
    v.fz_halfp = tab_->forcing.frozen_p_ok ? static_cast<const real*>(arena_.ptr(r_fzh_)) : nullptr;
    v.fz_f2pow = tab_->forcing.frozen_p_ok ? static_cast<const real*>(arena_.ptr(r_fzp_)) : nullptr;
    v.fz_fac2 = tab_->forcing.frozen_p_ok ? static_cast<const real*>(arena_.ptr(r_fzf_)) : nullptr;
    v.af11 = tab_->af11.empty() ? nullptr : static_cast<const real*>(arena_.ptr(r_af11_));
    v.qtl1 = tab_->qtl1.empty() ? nullptr : static_cast<const real*>(arena_.ptr(r_qtl1_));
    v.pair_is1 = tab_->pair_is1.empty() ? nullptr : static_cast<const int16_t*>(arena_.ptr(r_pis1_));
    v.pair_is2 = tab_->pair_is2.empty() ? nullptr : static_cast<const int16_t*>(arena_.ptr(r_pis2_));
    v.lta_qtl2 = tab_->lta_qtl2.empty() ? nullptr : static_cast<const real*>(arena_.ptr(r_lta_));
    v.dcta_qtl2 = (r_dcta_qtl2_ >= 0) ? static_cast<const real*>(arena_.ptr(r_dcta_qtl2_)) : nullptr;
    v.geom = static_cast<const TTaskGeom*>(arena_.ptr(r_geom_[s]));
    v.tstate = static_cast<const TTaskState*>(arena_.ptr(r_tstate_[s]));
    v.cas = (r_cas_ >= 0) ? static_cast<const real*>(arena_.ptr(r_cas_)) : nullptr;
    v.cgo_dep1 = (r_cgo1_ >= 0) ? static_cast<const real*>(arena_.ptr(r_cgo1_)) : (tab_->has_sl ? v.cgo : nullptr);
    v.sl_task = (r_sl_[s] >= 0) ? static_cast<const M1PosSlTask*>(arena_.ptr(r_sl_[s])) : nullptr;
    v.slots = xnl_active_ ? xnl_exec_->slots_ptr() : exec_.slots_ptr();
    v.npoint = np_;
    v.mdc = mdc_;
    v.msc = msc_;
    v.nbins = nb_;
    v.ntasks = (ndepth_ > 1) ? base_ntasks_[s] : static_cast<int32_t>(tab_->t.level_geom[s].size());
    v.sweep = s;
    v.ncols_dev = ncols_;
    v.slot_stride = xnl_active_ ? xnl_exec_->slot_stride() : exec_.slot_stride();
    v.slot_guard = (xnl_active_ && eff_slot_reals_ == 0) ? 0 : kTSlotGuard;
    if (xnl_active_) {
      v.cloc = (r_cloc_ >= 0) ? static_cast<const real*>(arena_.ptr(r_cloc_)) : nullptr;
      v.cgo_div_cloc = (r_ca_ >= 0) ? static_cast<const real*>(arena_.ptr(r_ca_)) : nullptr;
      v.smem_ndir = smem_ndir_;
      v.smem_hdr_reals = smem_hdr_reals_;
      v.smem_ovl_reals = smem_ovl_reals_;
      v.smem_planes = smem_planes_;
      v.nl_tmp_off = nl_tmp_off_;
      v.lta_buf_off = lta_buf_off_;
      v.cttmp_hdr_off = cttmp_hdr_off_;
    }
    return v;
  }

  TExecSpec s_{};
  const M1PosTables* tab_ = nullptr;
  M1PosExecOptions opt_{};
  int32_t np_ = 0, mdc_ = 0, msc_ = 0, nb_ = 0, cap_ = 0, ncols_ = kNumCols, nforcing_ = 1, ndepth_ = 1;
  int32_t base_ntasks_[4] = {0, 0, 0, 0};
  int32_t eff_slot_reals_ = 0, smem_ndir_ = 0, smem_hdr_reals_ = 0, smem_ovl_reals_ = 0, smem_planes_ = 0;
  int32_t nl_tmp_off_ = 0, lta_buf_off_ = -1, cttmp_hdr_off_ = -1;
  uint64_t resident_sched_token_ = 0;
  bool created_ = false, synced_ = false, stored_qtl2_ = false, xnl_active_ = false, fatal_ = false;
  std::string fatal_err_;
  int32_t last_iter_ = 0;
  TParams last_tp_{};
  M1PosParams last_mp_{};
  Arena arena_;
  CpuExecutor<PointFn, L, ActiveFpProfile> exec_;
  std::unique_ptr<CpuExecutor<XnlPointFn, L, ActiveFpProfile>> xnl_exec_;
  std::unique_ptr<M1PosXnlCpuState> xnl_state_;
  int r_ac2_ = -1, r_ac1_ = -1, r_memnl4_ = -1, r_cols_ = -1, r_cases_ = -1, r_convhist_ = -1, r_convmask_ = -1;
  int r_dep_ = -1, r_kwave_ = -1, r_cgo_ = -1, r_sinh2_ = -1, r_cloc_ = -1, r_ca_ = -1, r_spec_ = -1;
  int r_sbot_ = -1, r_frcoef_ = -1, r_coslat_ = -1, r_tanlat_ = -1, r_cas_ = -1, r_cgo1_ = -1;
  int r_wpt_ = -1, r_dirdis_ = -1, r_fzh_ = -1, r_fzp_ = -1, r_fzf_ = -1;
  int r_af11_ = -1, r_qtl1_ = -1, r_pis1_ = -1, r_pis2_ = -1, r_lta_ = -1, r_dcta_qtl2_ = -1;
  int r_geom_[4] = {-1, -1, -1, -1}, r_tstate_[4] = {-1, -1, -1, -1}, r_sl_[4] = {-1, -1, -1, -1};
  TExecReport rep_{};
};

}  // namespace

#if SWG_M1POS_MUTANTS
std::unique_ptr<M1PosExec> make_m1pos_exec_cpu_mut(M1PosMode mode) {
  switch (mode) {
    case kM1ModeAdddis: return std::make_unique<CpuM1PosExec<true, kM1ModeAdddis>>();
    case kM1ModeWcapProd: return std::make_unique<CpuM1PosExec<true, kM1ModeWcapProd>>();
    case kM1ModeFast:
    default: return std::make_unique<CpuM1PosExec<true, kM1ModeFast>>();
  }
}
#else
std::unique_ptr<M1PosExec> make_m1pos_exec_cpu(M1PosMode mode) {
  switch (mode) {
    case kM1ModeAdddis: return std::make_unique<CpuM1PosExec<false, kM1ModeAdddis>>();
    case kM1ModeWcapProd: return std::make_unique<CpuM1PosExec<false, kM1ModeWcapProd>>();
    case kM1ModeFast:
    default: return std::make_unique<CpuM1PosExec<false, kM1ModeFast>>();
  }
}
#endif

}  // namespace swg
