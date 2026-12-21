// CUDA executor of the unified M1-POS / M1-POS+ slice (lanes m1b-m1pos-integrate & m6-fullphys-speed).
// Features:
//   - Single arena allocation, levels/graph/coop/queue executors, cta/warp/hybrid mappings
//   - Register-tight SMEM-resident modular kM1ModeFast (kSmemDia & IQUAD=0 kSmemNoDia, 0 spills)
//   - Capability-derived DeviceCaps SMEM sizing (0 hardcoded card literals)
//   - Conditional GPU-precomputed stored DCTA QTL2 with automatic OTF fallback (R1 <= 7.2 GB)
//   - Single-owner device INSAC / SWSTPC convergence reduction (src/phys/conv_reduce.h, 64 B/case D2H)
//   - Per-case distinct forcing stride (P2 B=8), atomic staging, fatal latch
// Compiled twice:
//   - SWG_M1POS_MUTANTS=0 (swgcore / swgcore_prod -> libswg_host[_prod].so): kMutants=false, 0 mutant code
//   - SWG_M1POS_MUTANTS=1 (swg_m1pos_val[_prod] -> val/libswg_host[_prod].so & tests): kMutants=true
#ifndef SWG_M1POS_MUTANTS
#define SWG_M1POS_MUTANTS 0
#endif

#include <cuda_runtime.h>

#include <chrono>
#include <cstddef>
#include <cstring>
#include <memory>
#include <string>
#include <type_traits>
#include <vector>

#include "core/arena.h"
#include "core/executor_cuda.cuh"
#include "phys/conv_reduce.h"
#include "phys/m1pos_point.h"
#include "phys/transport_point.h"
#include "point/m1pos_exec.h"
#include "point/m1pos_xnl_bridge.h"

namespace swg {
namespace {

__global__ void m1_zero_cols_kernel(real* cols, const int32_t* active_cases, int32_t nactive, int32_t ncols, int32_t npoint,
                                    uint32_t colmask) {
  const int64_t per_case = static_cast<int64_t>(ncols) * npoint;
  const int64_t total = static_cast<int64_t>(nactive) * per_case;
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= total) return;
  const int32_t compact = static_cast<int32_t>(i / per_case);
  const int64_t rem = i - static_cast<int64_t>(compact) * per_case;
  const int32_t col = static_cast<int32_t>(rem / npoint);
  if ((colmask >> col) & 1u) cols[static_cast<int64_t>(active_cases[compact]) * per_case + rem] = real(0);
}

__global__ void m1_sync_params_kernel(M1PosCaseState* cases, const int32_t* active_cases, int32_t nactive, int32_t iter,
                                      int32_t precor_active, TParams tp, M1PosParams mp) {
  const int32_t i = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
  if (i >= nactive) return;
  M1PosCaseState& c = cases[active_cases[i]];
  c.iter = iter;
  c.params = tp;
  c.predictor = tp.predictor;
  c.precor_active = precor_active;
  c.mp = mp;
}

__global__ void m1_reset_counters_kernel(M1PosCaseState* cases, int32_t capacity) {
  const int32_t i = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
  if (i >= capacity) return;
  cases[i].first_diag_packed = kNoDiagPacked;
  for (int32_t k = 0; k < kM1NumCounters; ++k) cases[i].counters[k] = 0ull;
}

__global__ void m1_conv_finalize_kernel(ConvCaseSummary* summaries, const int32_t* active_cases, int32_t nactive, ConvParams cp,
                                        int32_t iter, int32_t force_active) {
  const int32_t i = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
  if (i >= nactive) return;
  const int32_t slot = active_cases[i];
  phys::conv_finalize_summary(cp, iter, force_active != 0, &summaries[slot], nullptr);
}

// Bit-exact GPU precomputation of stored DCTA QTL2 [npoint][2*msc4d] using dcta_regen_qtl2 (0 bit diffs vs OTF!).
__global__ void m1_precompute_dcta_qtl2_kernel(int32_t npoint, int32_t msc, int32_t m4, real p_exp, const uint8_t* conv_mask,
                                               const real* dep2, const real* kwave, const real* cgo, const real* qtl1,
                                               const int16_t* pair_is1, const int16_t* pair_is2, real* qtl2_out) {
  extern __shared__ real s_kp[];
  BlockLane lane;
  for (int32_t k = static_cast<int32_t>(blockIdx.x); k < npoint; k += static_cast<int32_t>(gridDim.x)) {
    real* const dst = qtl2_out + static_cast<int64_t>(k) * static_cast<int64_t>(2 * m4);
    if ((conv_mask[k] & kConvMaskWet) == 0) {
      lane.for_bins(2 * m4, [=](int32_t j) { dst[j] = real(0); });
      lane.barrier();
    } else {
      dcta_regen_qtl2(lane, msc, m4, p_exp, dep2[k], kwave + static_cast<int64_t>(k) * msc, cgo + static_cast<int64_t>(k) * msc, qtl1, pair_is1,
                      pair_is2, s_kp, dst);
    }
  }
}

// Sparse boundary AC2 scatter for cold-start Stage-21 solves (avoids 221 MB H2D of zeros per hour).
__global__ void m1_scatter_bpt_ac2_kernel(real* ac2_dst, const int32_t* bpt_k0, const real* bpt_vals,
                                          int32_t nbpt, int32_t nbin) {
  const int32_t b = static_cast<int32_t>(blockIdx.x);
  if (b >= nbpt) return;
  real* const dst = ac2_dst + static_cast<int64_t>(bpt_k0[b]) * static_cast<int64_t>(nbin);
  const real* const src = bpt_vals + static_cast<int64_t>(b) * static_cast<int64_t>(nbin);
  for (int32_t i = static_cast<int32_t>(threadIdx.x); i < nbin; i += static_cast<int32_t>(blockDim.x)) dst[i] = src[i];
}

double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

// ctx (optional): a cudaError_t* that receives the exact cudaMalloc status, so a failed arena commit can name it (lane
// sm120-slot-harden A6: the hero bench scores ONLY a typed cudaErrorMemoryAllocation as capacity, never e.g. InvalidValue).
void* device_alloc(uint64_t bytes, void* ctx) {
  void* p = nullptr;
  const uint64_t sz = bytes > 0 ? bytes : 256ull;
  const cudaError_t e = cudaMalloc(&p, static_cast<size_t>(sz));
  if (ctx) *static_cast<cudaError_t*>(ctx) = e;
  return e == cudaSuccess ? p : nullptr;
}
void device_free(void* p, void*) { cudaFree(p); }

template <bool kMutants, M1PosMode kMode>
class CudaM1PosExec final : public M1PosExec {
 public:
  using L = DirFast;
  using PointFn = M1PosPointFn<L, ActiveFpProfile, math::DefaultProfile, kMutants, kMode, M1FastVariant::kGeneric>;
  using SmemPointFn = std::conditional_t<kMode == kM1ModeFast,
                                         M1PosPointFn<L, ActiveFpProfile, math::DefaultProfile, kMutants, kMode, M1FastVariant::kSmemDia>,
                                         PointFn>;
  using SplitBPointFn =
      std::conditional_t<kMode == kM1ModeFast,
                         M1PosPointFn<L, ActiveFpProfile, math::DefaultProfile, kMutants, kMode, M1FastVariant::kSmemNoDia>, PointFn>;
  using XnlPointFn =
      std::conditional_t<kMode == kM1ModeFast,
                         M1PosPointFn<L, ActiveFpProfile, math::DefaultProfile, kMutants, kMode, M1FastVariant::kSmemMemnl4>, PointFn>;
  using XnlExecT =
      std::conditional_t<kMode == kM1ModeFast,
                         CudaExecutor<XnlPointFn, M1PosFastViews, L, ActiveFpProfile, XnlPointFn, XnlPointFn>,
                         CudaExecutor<PointFn, M1PosFastViews, L, ActiveFpProfile, SmemPointFn, SplitBPointFn>>;
  using KomenSmemDiaFn =
      std::conditional_t<kMode == kM1ModeFast,
                         M1PosPointFn<L, ActiveFpProfile, math::DefaultProfile, kMutants, kMode, M1FastVariant::kSmemKomenDia>, PointFn>;
  using KomenSmemNoDiaFn =
      std::conditional_t<kMode == kM1ModeFast,
                         M1PosPointFn<L, ActiveFpProfile, math::DefaultProfile, kMutants, kMode, M1FastVariant::kSmemKomenNoDia>, PointFn>;
  using KomenExecT =
      std::conditional_t<kMode == kM1ModeFast,
                         CudaExecutor<PointFn, M1PosFastViews, L, ActiveFpProfile, KomenSmemDiaFn, KomenSmemNoDiaFn>,
                         CudaExecutor<PointFn, M1PosFastViews, L, ActiveFpProfile, SmemPointFn, SplitBPointFn>>;

  ~CudaM1PosExec() override { destroy(); }
  const char* name() const override { return "cuda"; }
  int32_t ncols_dev() const override { return ncols_; }
  int32_t slot_reals() const override { return eff_slot_reals_; }
  M1PosMode mode() const override { return kMode; }
  int32_t ndepth() const override { return ndepth_; }
  uint64_t graph_updates() const override { return graph_updates_; }
  uint64_t graph_rebuilds() const override { return graph_rebuilds_; }
  bool stored_qtl2_active() const override { return stored_qtl2_; }
  bool no_dia_active() const override { return no_dia_active_; }
  bool smem_tile_active() const override { return smem_tile_; }
  bool xnl_memnl4_active() const override { return xnl_active_; }
  uint64_t xnl_generation() const override { return xnl_state_ ? xnl_state_->generation : 0ull; }
  uint32_t xnl_crown_events() const override {
    if (!xnl_state_ || !xnl_state_->default_ctx.ready()) return 0u;
    uint32_t mask = 0u;
    std::string ign;
    (void)xnl_state_->default_ctx.fetch_crown_events(&mask, static_cast<void*>(stream_), &ign);
    return mask;
  }
  uint64_t xnl_plan_device_bytes() const override {
    return xnl_state_ ? static_cast<uint64_t>(xnl_state_->default_ctx.device_allocated_bytes()) : 0ull;
  }
  bool set_xnl_crown_mutant(int32_t mut, std::string* err) override {
    if (!kMutants && mut != phys::xnl::kXnlCrownMutNone) {
      return fail(err, "XNL crown mutants are compiled out of release build");
    }
    if (!xnl_active_ || !xnl_state_) return fail(err, "XNL hoisted mode not active");
    xnl_state_->crown_mutant = mut;
    const phys::xnl::XnlRingPlanHost* prev_plan = xnl_state_->active_plan;
    xnl_state_->mut_plan.reset();
    xnl_state_->active_plan_owner = tab_->xnl_ring_plan;
    xnl_state_->active_plan = xnl_state_->active_plan_owner.get();
    bool need_reupload = (prev_plan != xnl_state_->active_plan);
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
        need_reupload = true;
      }
    }
    if (need_reupload) {
      if (xnl_state_->default_ctx.init_from_host_plan(*xnl_state_->active_plan, kMutants, 0u, err) !=
          phys::xnl::XnlPlanStatus::kOk) {
        return false;
      }
      xnl_state_->default_ctx.set_work_eligible(xnl_state_->d_work_elig);
    }
    for (int32_t d = 0; d < ndepth_; ++d) {
      if (m1pos_build_xnl_depth_plan<kMutants>(*tab_, *xnl_state_->active_plan, tab_->xnl_cfg, mut,
                                               &xnl_state_->depth_plans[static_cast<size_t>(d)], err) !=
          phys::xnl::XnlPlanStatus::kOk) {
        return false;
      }
    }
    xnl_state_->worklist_dirty = true;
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
    return create_m1pos_impl(spec, tab, opt, false, 0, err);
  }

  bool create_m1pos_rebindable(const TExecSpec& spec, const M1PosTables& tab, const M1PosExecOptions& opt, int32_t max_bpts,
                               std::string* err) override {
    return create_m1pos_impl(spec, tab, opt, true, max_bpts, err);
  }

  bool create_m1pos_impl(const TExecSpec& spec, const M1PosTables& tab, const M1PosExecOptions& opt, bool reserve_rebind_max,
                         int32_t max_bpts, std::string* err) {
    destroy();
    struct FailCleanup {
      CudaM1PosExec* self;
      bool armed = true;
      ~FailCleanup() {
        if (armed) self->destroy();
      }
    } cleanup{this};

    s_ = spec;
    tab_ = &tab;
    opt_ = opt;
    rebind_reserved_ = reserve_rebind_max;
    max_bpts_ = (reserve_rebind_max && max_bpts > 0) ? max_bpts : 0;
    stored_qtl2_ = false;
    no_dia_active_ = false;
    smem_tile_ = false;
    xnl_active_ = false;
    smem_ndir_ = 0;
    smem_hdr_reals_ = 0;
    smem_ovl_reals_ = 0;
    smem_planes_ = 0;
    smem_otf_off_ = -1;
    nl_tmp_off_ = 0;
    lta_buf_off_ = -1;
    cttmp_hdr_off_ = -1;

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
    ucfg.mapping = spec.mapping.empty() ? "cta" : spec.mapping;
    ucfg.layout = L::name();
    ucfg.queue_succ = spec.queue_succ.empty() ? "auto" : spec.queue_succ;
    ucfg.device_ordinal = spec.device_ordinal;
    ucfg.workers = spec.workers;
    ucfg.max_slots = spec.max_slots;
    ucfg.hybrid_min = spec.hybrid_min;
    ucfg.check_each_sweep = spec.check_each_sweep;
    ucfg.stress = spec.stress;
    ucfg.queue_mutant = spec.queue_mutant;
    ucfg.allow_zero_capacity = true;
    ucfg.smem_cap_override = spec.smem_cap_override;

    // Query DeviceCaps upfront (ZERO hardcoded card literals — closing Fable §3.7!)
    DeviceCaps pre_caps;
    if (!cuda_exec::query_device_caps(ucfg.device_ordinal, &pre_caps, nullptr, err)) return false;
    if (!ok(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking), "create non-blocking stream", err)) return false;
    if (tab.has_xnl) {
      if constexpr (kMode != kM1ModeFast) {
        return fail(err, "IQUAD=51/52/53 hoisted XNL requires kM1ModeFast");
      }
      xnl_exec_ = std::make_unique<XnlExecT>();
      xnl_exec_->set_stream(stream_);
    } else {
      exec_.set_stream(stream_);
    }
    size_t smem_lim = pre_caps.shared_mem_per_block_optin > 0 ? pre_caps.shared_mem_per_block_optin : pre_caps.shared_mem_per_block;
    if (spec.smem_cap_override > 0 && spec.smem_cap_override < smem_lim) smem_lim = spec.smem_cap_override;
    const size_t cmd_b = (ucfg.executor == "queue") ? size_t(16) : size_t(0);

    // Determine whether SMEM-resident modular kM1ModeFast fits safely within DeviceCaps SMEM limit.
    // DYNDEP=1 + ITFRE=1 (SWSIP) and PROPSC=3 (S&L) route cleanly to kGeneric (0 extra regs/SMEM when unused!).
    const bool has_dspher = (tab.base.dspher != 0);
    const bool has_q3_cad = (tab.base.ws.cad >= 0) || ((opt.canary & kM1CanaryQ3Cad) != 0);
    const int32_t ndir_cand = t.max_sector_dirs > 0 ? t.max_sector_dirs : 1;
    const bool can_try_smem = (kMode == kM1ModeFast) && !spec.force_global_fallback && !has_q3_cad && !tab.has_dyndep_itfre && !tab.has_sl &&
                              (msc_ > 0) && !t.cloc.empty() && !t.cgo_div_cloc.empty();

    int32_t want_smem = 0;
    eff_slot_reals_ = tab.ws_reals;
    int32_t eff_slot_guard = kTSlotGuard;

    if (can_try_smem) {
      // 3 SMEM planes on WarpLane (15.5 KB/block -> 3 blocks/SM = 12 warps/SM on sm_61; s_E always pure SMEM LDS!)
      // and 4 SMEM planes on BlockLane (no trailing barrier between run_source/run_action/run_strsd_solpre).
      const int32_t planes = (ucfg.mapping == "warp") ? 3 : 4;
      const int32_t hdr = phys::m1f_hdr_reals(msc_, mdc_, has_dspher);
      const int32_t ovl = phys::m1f_ovl_reals(msc_, mdc_, ndir_cand, planes);
      const int32_t base_need = hdr + ovl;
      const int32_t stride_reals = cuda_exec::smem_worker_stride(base_need);
      const bool fits = (stride_reals > 0) && (cmd_b + static_cast<size_t>(stride_reals) * sizeof(real) <= smem_lim);
      if (fits) {
        smem_tile_ = true;
        smem_ndir_ = ndir_cand;
        smem_hdr_reals_ = hdr;
        smem_ovl_reals_ = ovl;
        smem_planes_ = planes;
        cttmp_hdr_off_ = has_dspher ? (phys::kFS_Count + 2 * msc_) : -1;
        want_smem = base_need;

        // Compile-time IQUAD=0 / XNL / KOMEN specialization when neither base nor PRECOR-restored uses DIA!
        no_dia_active_ = tab.has_xnl || ((tab.base.iquad == 0) && (tab.precor_saved.iquad == 0));
        xnl_active_ = tab.has_xnl;
        komen_active_ = (kMode == kM1ModeFast) && !xnl_active_ &&
                        (tab.base.iwind == 3 || tab.precor_saved.iwind == 3 || tab.base.iwcap == 1 || tab.precor_saved.iwcap == 1);
        if (komen_active_) {
          komen_exec_ = std::make_unique<KomenExecT>();
          komen_exec_->set_stream(stream_);
        }

        // Compact global worker slot: ONLY nl_tmp (DIA / OTF DCTA) + optional LTA buffer (0 B when unused!)
        int64_t compact_reals = 0;
        if (tab.base.itriad == 1) {
          lta_buf_off_ = 0;
          compact_reals += 2 * static_cast<int64_t>(mdc_) * static_cast<int64_t>(tab.base.triad.lta_rows);
        }
        int64_t nl_need = 0;
        if (!no_dia_active_) {
          const int64_t dia = snl2_compact_scratch_reals(tab.base.snl2, mdc_);
          if (dia > nl_need) nl_need = dia;
        }
        if (tab.base.itriad == 1 && msc_ > nl_need) nl_need = msc_;
        if (tab.base.itriad == 5) {
          const int64_t otf = dcta_otf_tmp_reals(msc_, tab.base.triad.msc4d);
          if (otf > nl_need) nl_need = otf;
        }
        nl_tmp_off_ = static_cast<int32_t>(compact_reals);
        compact_reals += nl_need;
        eff_slot_reals_ = static_cast<int32_t>(compact_reals);
        eff_slot_guard = eff_slot_reals_ > 0 ? kTSlotGuard : 0;
      }
    }

    if (!smem_tile_) {
      if (tab.has_xnl) {
        return fail(err, "IQUAD=51/52/53 hoisted XNL requires SMEM-resident kSmemMemnl4 tile (insufficient SMEM or fallback forced)");
      }
      // Global-slot fallback (kM1ModeAdddis / kM1ModeWcapProd / forced fallback / Q3 canary / tiny SMEM):
      // For kMode != kM1ModeFast, size auxiliary SMEM strictly from DeviceCaps (0 hardcoded card literals).
      // For kMode == kM1ModeFast fallback, set want_smem = 0 so CudaExecutor selects kGeneric PointFn!
      if constexpr (kMode != kM1ModeFast) {
        const size_t aux_cap = smem_lim / 4;
        const int32_t msc8 = 8 * msc_;
        if (msc8 > 0 && cmd_b + static_cast<size_t>(cuda_exec::smem_worker_stride(msc8)) * sizeof(real) <= aux_cap) want_smem = msc8;
        if (tab.base.itriad == 5) {
          const int64_t dcta_need = dcta_otf_tmp_reals(msc_, tab.base.triad.msc4d);
          if (dcta_need > want_smem && dcta_need <= 0x3FFFFFFFll) {
            const int32_t ds = cuda_exec::smem_worker_stride(static_cast<int32_t>(dcta_need));
            if (cmd_b + static_cast<size_t>(ds) * sizeof(real) <= aux_cap) want_smem = static_cast<int32_t>(dcta_need);
          }
        }
      } else {
        want_smem = 0;
      }
    }

    smem_reals_ = want_smem;
    const bool reserve_sched_max = reserve_rebind_max && (ndepth_ == 1);
    if (xnl_active_) {
      if (!xnl_exec_->plan_and_reserve(cap_, t.exec_sched, ucfg, eff_slot_reals_, eff_slot_guard, smem_reals_, 0, &arena_, err, false,
                                       reserve_sched_max, reserve_sched_max ? np_ : 0))
        return false;
      const int32_t max_w = xnl_exec_->workers_primary() > xnl_exec_->workers_split() ? xnl_exec_->workers_primary() : xnl_exec_->workers_split();
      if (eff_slot_reals_ > 0 && max_w > 0 && xnl_exec_->nslots() < max_w) {
        const std::string msg = "cuda: m1pos xnl worker count (" + std::to_string(max_w) +
                                ") exceeds allocated task slots (" + std::to_string(xnl_exec_->nslots()) + ")";
        return fail(err, msg.c_str());
      }
    } else if (komen_active_) {
      if (!komen_exec_->plan_and_reserve(cap_, t.exec_sched, ucfg, eff_slot_reals_, eff_slot_guard, smem_reals_, 0, &arena_, err,
                                         no_dia_active_, reserve_sched_max, reserve_sched_max ? np_ : 0))
        return false;
      const int32_t max_w =
          komen_exec_->workers_primary() > komen_exec_->workers_split() ? komen_exec_->workers_primary() : komen_exec_->workers_split();
      if (eff_slot_reals_ > 0 && max_w > 0 && komen_exec_->nslots() < max_w) {
        const std::string msg = "cuda: m1pos komen worker count (" + std::to_string(max_w) +
                                ") exceeds allocated task slots (" + std::to_string(komen_exec_->nslots()) + ")";
        return fail(err, msg.c_str());
      }
    } else {
      if (!exec_.plan_and_reserve(cap_, t.exec_sched, ucfg, eff_slot_reals_, eff_slot_guard, smem_reals_, 0, &arena_, err, no_dia_active_,
                                  reserve_sched_max, reserve_sched_max ? np_ : 0))
        return false;
      const int32_t max_w = exec_.workers_primary() > exec_.workers_split() ? exec_.workers_primary() : exec_.workers_split();
      if (eff_slot_reals_ > 0 && max_w > 0 && exec_.nslots() < max_w) {
        const std::string msg = "cuda: m1pos worker count (" + std::to_string(max_w) +
                                ") exceeds allocated task slots (" + std::to_string(exec_.nslots()) + ")";
        return fail(err, msg.c_str());
      }
    }

    const DeviceCaps& caps = exec_caps();
    rep_.device = caps.name + " sm_" + std::to_string(caps.cc_major) + std::to_string(caps.cc_minor);
    rep_.seconds_context = exec_metrics().seconds_context;
    const double t1 = now();

    const int64_t rsz = static_cast<int64_t>(sizeof(real));
    const int64_t cap_alloc = cap_ > 0 ? cap_ : 1;
    const int64_t gd = static_cast<int64_t>(ndepth_);
    const bool need_sprosd_tbl = smem_tile_ && !t.cloc.empty() && !t.cgo_div_cloc.empty();

    uint64_t ac2_b = 0, ac1_b = 0, memnl4_b = 0, cols_b = 0, cs_b = 0, dep_b = 0, tbl_b = 0, sp_tbl_b = 0, spec_b = 0, sbot_b = 0, sph_b = 0, frc_b = 0;
    uint64_t cas_b = 0, cgo1_b = 0;
    // SBOT IBOT 2/3 with VARFR (lane m3-varcf-b2, swancom2.ftn:342-357): the FRCOEF plane COMPDA(:,JFRC2) must be bound
    if (tab.base.varfr != 0 && static_cast<int32_t>(tab.frcoef.size()) != np_) {
      if (err) *err = "m1pos cuda: VARFR with IBOT 2/3 but no FRCOEF plane of npoint values in the tables";
      return false;
    }
    uint64_t wpt_b = 0, dd_b = 0, fz_b = 0, af_b = 0, q1_b = 0, pair_b = 0, lta_b = 0, mom_b = 0;
    uint64_t chist_b = 0, csum_b = 0, views_b = 0;
    if (!region_bytes(static_cast<int64_t>(cap_) * np_, static_cast<int64_t>(nb_) * rsz, "AC2", &ac2_b, err) ||
        !region_bytes(spec.ac1 ? static_cast<int64_t>(cap_) * np_ : 0, static_cast<int64_t>(nb_) * rsz, "AC1", &ac1_b, err) ||
        !region_bytes(xnl_active_ ? static_cast<int64_t>(cap_) * np_ : 0, static_cast<int64_t>(nb_) * rsz, "MEMNL4", &memnl4_b, err) ||
        !region_bytes(static_cast<int64_t>(cap_) * ncols_, static_cast<int64_t>(np_) * rsz, "columns", &cols_b, err) ||
        !region_bytes(cap_alloc, static_cast<int64_t>(sizeof(M1PosCaseState)), "M1PosCaseState", &cs_b, err) ||
        !region_bytes(gd * np_, rsz, "DEP2", &dep_b, err) ||
        !region_bytes(gd * np_, static_cast<int64_t>(msc_) * rsz, "wave tables", &tbl_b, err) ||
        !region_bytes(need_sprosd_tbl ? gd * np_ : 0, static_cast<int64_t>(msc_) * rsz, "SPROSD tables", &sp_tbl_b, err) ||
        !region_bytes(static_cast<int64_t>(7 * msc_ + 2 * mdc_), rsz, "spectral tables", &spec_b, err) ||
        !region_bytes(gd * static_cast<int64_t>(tab.sbot.size()), static_cast<int64_t>(sizeof(SbotEntry)), "SBOT", &sbot_b, err) ||
        !region_bytes(gd * static_cast<int64_t>(tab.frcoef.size()), rsz, "FRCOEF", &frc_b, err) ||
        !region_bytes(static_cast<int64_t>(tab.coslat.size()), rsz, "COSLAT", &sph_b, err) ||
        !region_bytes(static_cast<int64_t>(tab.cas.size()), rsz, "CAS", &cas_b, err) ||
        !region_bytes(static_cast<int64_t>(tab.cgo_dep1.size()), rsz, "CGO_DEP1", &cgo1_b, err) ||
        !region_bytes(has_wind ? static_cast<int64_t>(nforcing_) * np_ : 0, static_cast<int64_t>(sizeof(M1PosWPoint)), "WPoint", &wpt_b, err) ||
        !region_bytes(has_wind ? static_cast<int64_t>(nforcing_) * np_ : 0, static_cast<int64_t>(mdc_) * rsz, "DIRDIS", &dd_b, err) ||
        !region_bytes(has_wcap ? static_cast<int64_t>(nforcing_) * np_ : 0, static_cast<int64_t>(msc_) * rsz, "frozen P", &fz_b, err) ||
        !region_bytes(static_cast<int64_t>(tab.af11.size()), rsz, "AF11", &af_b, err) ||
        !region_bytes(static_cast<int64_t>(tab.qtl1.size()), rsz, "QTL1", &q1_b, err) ||
        !region_bytes(static_cast<int64_t>(tab.pair_is1.size()), static_cast<int64_t>(sizeof(int16_t)), "DCTA pairs", &pair_b, err) ||
        !region_bytes(gd * static_cast<int64_t>(tab.lta_qtl2.size()), rsz, "LTA QTL2", &lta_b, err) ||
        !region_bytes(static_cast<int64_t>(cap_) * np_, static_cast<int64_t>(2) * rsz, "convergence record", &mom_b, err) ||
        !region_bytes(static_cast<int64_t>(cap_) * kConvNumArrays, static_cast<int64_t>(np_) * rsz, "convergence history", &chist_b, err) ||
        !region_bytes(cap_alloc, static_cast<int64_t>(sizeof(ConvCaseSummary)), "convergence summary", &csum_b, err) ||
        !region_bytes(4, static_cast<int64_t>(sizeof(M1PosFastViews)), "sweep views", &views_b, err))
      return false;

    // Capability-derived coalesced convergence kernel tile & warps-per-block (0 card literals, mirrors texec_cuda.cu)
    const int32_t ws = caps.warp_size > 0 ? caps.warp_size : 1;
    conv_smem_per_warp_ = static_cast<size_t>(ws) * static_cast<size_t>(ws + 1) * sizeof(real);
    use_conv_smem_ = (conv_smem_per_warp_ > 0) && (conv_smem_per_warp_ <= caps.shared_mem_per_block);
    conv_wpb_ = 1;
    if (use_conv_smem_) {
      const size_t half_smem = caps.shared_mem_per_block / 2;
      const int32_t cands[3] = {2, 4, 8};
      for (int ci = 0; ci < 3; ++ci) {
        const int32_t w = cands[ci];
        if (w * ws <= caps.max_threads_per_block && static_cast<size_t>(w) * conv_smem_per_warp_ <= half_smem) conv_wpb_ = w;
      }
    }

    if (cap_ > 0) {
      if (!helper_blocks(static_cast<int64_t>(cap_) * ncols_ * np_, exec_helper_threads(), caps.max_grid_x, "zero cols", err) ||
          !helper_blocks(static_cast<int64_t>(cap_) * np_, exec_helper_threads(), caps.max_grid_x, "moments", err) ||
          !helper_blocks(cap_, exec_helper_threads(), caps.max_grid_x, "sync params", err))
        return false;
    }

    r_ac2_ = arena_.reserve("AC2 [B][k][is][id]", ac2_b);
    r_ac1_ = spec.ac1 ? arena_.reserve("AC1 [B][k][is][id]", ac1_b) : -1;
    r_memnl4_ = xnl_active_ ? arena_.reserve("MEMNL4 [B][k][is][id]", memnl4_b) : -1;
    r_cols_ = arena_.reserve("columns [B][ncols][k]", cols_b);
    r_cases_ = arena_.reserve("M1PosCaseState [B]", cs_b);
    r_convhist_ = arena_.reserve("conv history [B][10][k]", chist_b);
    r_convsum_ = arena_.reserve("conv summary [B]", csum_b);
    r_convmask_ = arena_.reserve("conv mask [Gd][k]", static_cast<uint64_t>(gd * (np_ > 0 ? np_ : 1)));
    r_dep_ = arena_.reserve("DEP2 [Gd][k]", dep_b);
    r_kwave_ = arena_.reserve("KWAVE [Gd][k][is]", tbl_b);
    r_cgo_ = arena_.reserve("CGO [Gd][k][is]", tbl_b);
    r_sinh2_ = arena_.reserve("SINH2 [Gd][k][is]", tbl_b);
    r_cloc_ = need_sprosd_tbl ? arena_.reserve("CLOC [Gd][k][is]", sp_tbl_b) : -1;
    r_ca_ = need_sprosd_tbl ? arena_.reserve("CGO/CLOC [Gd][k][is]", sp_tbl_b) : -1;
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
    r_mom_ = arena_.reserve("convergence record [B][k][2]", mom_b);
    r_views_ = arena_.reserve("sweep views [4]", views_b);
    for (int s = 0; s < 4; ++s) {
      const size_t geom_n = (ndepth_ > 1) ? (static_cast<size_t>(gd) * t.level_geom[s].size())
                                          : (reserve_rebind_max && static_cast<size_t>(np_) > t.level_geom[s].size() ? static_cast<size_t>(np_)
                                                                                                                    : t.level_geom[s].size());
      const size_t st_n = (ndepth_ > 1) ? (static_cast<size_t>(gd) * t.level_state[s].size())
                                        : (reserve_rebind_max && static_cast<size_t>(np_) > t.level_state[s].size() ? static_cast<size_t>(np_)
                                                                                                                    : t.level_state[s].size());
      const size_t sl_n = reserve_rebind_max && static_cast<size_t>(np_) > tab.sl_tasks[s].size() ? static_cast<size_t>(np_) : tab.sl_tasks[s].size();
      r_geom_[s] = arena_.reserve("task geom sweep " + std::to_string(s + 1), geom_n * sizeof(TTaskGeom));
      r_tstate_[s] = arena_.reserve("task state sweep " + std::to_string(s + 1), st_n * sizeof(TTaskState));
      r_sl_[s] = tab.has_sl ? arena_.reserve("SL task sweep " + std::to_string(s + 1), sl_n * sizeof(M1PosSlTask)) : -1;
    }
    r_bpt_idx_ = (max_bpts_ > 0) ? arena_.reserve("sparse bpt idx", static_cast<uint64_t>(max_bpts_) * sizeof(int32_t)) : -1;
    r_bpt_vals_ = (max_bpts_ > 0) ? arena_.reserve("sparse bpt AC2", static_cast<uint64_t>(max_bpts_) * static_cast<uint64_t>(nb_) * sizeof(real)) : -1;

    size_t free_b = 0, total_b = 0;
    if (!ok(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo", err)) return false;

    // Conditional stored DCTA QTL2 (preserves R1 <= 7.2 GB via 256 MiB soft cap + budget/VRAM check!)
    r_dcta_qtl2_ = -1;
    if (tab.base.itriad == 5 && tab.base.triad.msc4d > 0 && opt.qtl2_mode != M1Qtl2Mode::ForceOtf) {
      uint64_t q2_b = 0;
      if (region_bytes(gd * np_, static_cast<int64_t>(2 * tab.base.triad.msc4d) * rsz, "DCTA QTL2", &q2_b, nullptr)) {
        const uint64_t q2_aligned = (q2_b + 255ull) & ~255ull;
        constexpr uint64_t kSoftCapBytes = 256ull * 1024ull * 1024ull;  // 256 MiB -> 10^6-pt (3.97 GB) always OTF!
        constexpr uint64_t kVramHeadroom = 64ull * 1024ull * 1024ull;
        bool want_store = false;
        if (opt.qtl2_mode == M1Qtl2Mode::ForceStored) {
          want_store = true;
        } else {
          const uint64_t projected = arena_.planned_bytes() + q2_aligned;
          const bool under_cap = (q2_b <= kSoftCapBytes);
          const bool under_budget = (spec.budget_bytes == 0) || (projected <= spec.budget_bytes);
          const bool under_free = (static_cast<uint64_t>(free_b) > kVramHeadroom) &&
                                  (projected <= static_cast<uint64_t>(free_b) - kVramHeadroom);
          want_store = under_cap && under_budget && under_free;
        }
        if (want_store) {
          r_dcta_qtl2_ = arena_.reserve("DCTA QTL2 [Gd][k][2*msc4d]", q2_b);
          stored_qtl2_ = true;
        }
      }
    }

    // Pre-solve VRAM admission for MEMNL4 + resident XNL plan/chunk buffers (ADR-0008)
    if (xnl_active_) {
      const uint64_t xnl_extra = M1PosXnlCudaState::estimate_extra_vram(tab, cap_);
      const uint64_t total_proj = arena_.planned_bytes() + xnl_extra;
      if (spec.budget_bytes > 0 && total_proj > spec.budget_bytes) {
        return fail(err, "pre-solve VRAM admission refused: arena + MEMNL4 + XNL plan exceed budget_bytes");
      }
      if (total_proj > static_cast<uint64_t>(free_b)) {
        return fail(err, "pre-solve VRAM admission refused: arena + MEMNL4 + XNL plan exceed free VRAM");
      }
    }
    if (!arena_.admit(spec.budget_bytes, err)) return false;
    if (!arena_.admit(static_cast<uint64_t>(free_b), err)) return false;
    alloc_err_ = cudaSuccess;
    if (!arena_.commit(device_alloc, device_free, &alloc_err_, err)) {
      if (err && alloc_err_ != cudaSuccess)
        *err += std::string(": ") + cudaGetErrorName(alloc_err_) + " (" + cudaGetErrorString(alloc_err_) + ")";
      return false;
    }
    const double t2 = now();
    rep_.seconds_arena = t2 - t1;

    const size_t dep_slot_b = static_cast<size_t>(np_) * sizeof(real);
    const size_t tbl_slot_b = static_cast<size_t>(np_) * static_cast<size_t>(msc_) * sizeof(real);
    const size_t sp_slot_b = need_sprosd_tbl ? tbl_slot_b : size_t(0);
    const size_t sbot_slot_b = tab.sbot.size() * sizeof(SbotEntry);
    const size_t frc_slot_b = tab.frcoef.size() * sizeof(real);
    const size_t lta_slot_b = tab.lta_qtl2.size() * sizeof(real);
    auto d2d_replicate = [&](void* base, size_t slot_b, const char* what) -> bool {
      if (ndepth_ <= 1 || slot_b == 0) return true;
      char* p = static_cast<char*>(base);
      for (int32_t d = 1; d < ndepth_; ++d) {
        if (!ok(cudaMemcpyAsync(p + static_cast<size_t>(d) * slot_b, p, slot_b, cudaMemcpyDeviceToDevice, stream_), what, err))
          return false;
      }
      return true;
    };

    if (!h2d_async(arena_.ptr(r_dep_), tab.dep2.data(), dep_slot_b, "DEP2", err) ||
        !h2d_async(arena_.ptr(r_kwave_), t.kwave.data(), tbl_slot_b, "KWAVE", err) ||
        !h2d_async(arena_.ptr(r_cgo_), t.cgo.data(), tbl_slot_b, "CGO", err) ||
        !h2d_async(arena_.ptr(r_sinh2_), t.sinh2.data(), tbl_slot_b, "SINH2", err))
      return false;
    if (!d2d_replicate(arena_.ptr(r_dep_), dep_slot_b, "rep DEP2") ||
        !d2d_replicate(arena_.ptr(r_kwave_), tbl_slot_b, "rep KWAVE") ||
        !d2d_replicate(arena_.ptr(r_cgo_), tbl_slot_b, "rep CGO") ||
        !d2d_replicate(arena_.ptr(r_sinh2_), tbl_slot_b, "rep SINH2"))
      return false;
    if (need_sprosd_tbl) {
      if (!h2d_async(arena_.ptr(r_cloc_), t.cloc.data(), sp_slot_b, "CLOC", err) ||
          !h2d_async(arena_.ptr(r_ca_), t.cgo_div_cloc.data(), sp_slot_b, "CGO/CLOC", err) ||
          !d2d_replicate(arena_.ptr(r_cloc_), sp_slot_b, "rep CLOC") ||
          !d2d_replicate(arena_.ptr(r_ca_), sp_slot_b, "rep CGO/CLOC"))
        return false;
    }
    if (np_ > 0) {
      if (static_cast<int32_t>(t.conv_mask.size()) == np_) {
        if (!h2d_async(arena_.ptr(r_convmask_), t.conv_mask.data(), static_cast<size_t>(np_), "conv mask", err) ||
            !d2d_replicate(arena_.ptr(r_convmask_), static_cast<size_t>(np_), "rep conv mask"))
          return false;
      } else {
        if (!ok(cudaMemsetAsync(arena_.ptr(r_convmask_), 0, static_cast<size_t>(gd * np_), stream_), "clear conv mask", err)) return false;
      }
    }

    std::vector<real> sp(static_cast<size_t>(7 * msc_ + 2 * mdc_));
    std::memcpy(sp.data(), spec.spcsig, static_cast<size_t>(msc_) * sizeof(real));
    std::memcpy(sp.data() + msc_, tab.sigpow6.data(), static_cast<size_t>(6 * msc_) * sizeof(real));
    std::memcpy(sp.data() + 7 * msc_, t.ecos.data(), static_cast<size_t>(mdc_) * sizeof(real));
    std::memcpy(sp.data() + 7 * msc_ + mdc_, t.esin.data(), static_cast<size_t>(mdc_) * sizeof(real));
    if (!h2d(arena_.ptr(r_spec_), sp.data(), spec_b, "spectral tables", err)) return false;
    if (sbot_slot_b > 0 &&
        (!h2d_async(arena_.ptr(r_sbot_), tab.sbot.data(), sbot_slot_b, "SBOT", err) ||
         !d2d_replicate(arena_.ptr(r_sbot_), sbot_slot_b, "rep SBOT")))
      return false;
    if (frc_slot_b > 0 &&
        (!h2d_async(arena_.ptr(r_frcoef_), tab.frcoef.data(), frc_slot_b, "FRCOEF", err) ||
         !d2d_replicate(arena_.ptr(r_frcoef_), frc_slot_b, "rep FRCOEF")))
      return false;
    if (sph_b > 0) {
      if (!h2d_async(arena_.ptr(r_coslat_), tab.coslat.data(), sph_b, "COSLAT", err) ||
          !h2d_async(arena_.ptr(r_tanlat_), tab.tanlat.data(), sph_b, "TANLAT", err))
        return false;
    }
    if (cas_b > 0 && !h2d_async(arena_.ptr(r_cas_), tab.cas.data(), cas_b, "CAS", err)) return false;
    if (cgo1_b > 0 && !h2d_async(arena_.ptr(r_cgo1_), tab.cgo_dep1.data(), cgo1_b, "CGO_DEP1", err)) return false;
    if (af_b > 0 && !h2d_async(arena_.ptr(r_af11_), tab.af11.data(), af_b, "AF11", err)) return false;
    if (q1_b > 0 && !h2d_async(arena_.ptr(r_qtl1_), tab.qtl1.data(), q1_b, "QTL1", err)) return false;
    if (pair_b > 0) {
      if (!h2d_async(arena_.ptr(r_pis1_), tab.pair_is1.data(), pair_b, "DCTA pair_is1", err) ||
          !h2d_async(arena_.ptr(r_pis2_), tab.pair_is2.data(), pair_b, "DCTA pair_is2", err))
        return false;
    }
    if (lta_slot_b > 0 &&
        (!h2d_async(arena_.ptr(r_lta_), tab.lta_qtl2.data(), lta_slot_b, "LTA QTL2", err) ||
         !d2d_replicate(arena_.ptr(r_lta_), lta_slot_b, "rep LTA QTL2")))
      return false;
    for (int s = 0; s < 4; ++s) {
      const size_t g_b = t.level_geom[s].size() * sizeof(TTaskGeom);
      const size_t ts_b = t.level_state[s].size() * sizeof(TTaskState);
      if (!h2d_async(arena_.ptr(r_geom_[s]), t.level_geom[s].data(), g_b, "task geom", err) ||
          !h2d_async(arena_.ptr(r_tstate_[s]), t.level_state[s].data(), ts_b, "task state", err) ||
          !d2d_replicate(arena_.ptr(r_geom_[s]), g_b, "rep task geom") ||
          !d2d_replicate(arena_.ptr(r_tstate_[s]), ts_b, "rep task state"))
        return false;
      if (r_sl_[s] >= 0 && !tab.sl_tasks[s].empty() &&
          !h2d_async(arena_.ptr(r_sl_[s]), tab.sl_tasks[s].data(), tab.sl_tasks[s].size() * sizeof(M1PosSlTask), "SL task", err))
        return false;
    }

    // Precompute stored DCTA QTL2 on device (0 bit diffs vs OTF, < 0.5 ms on Haringvliet!)
    if (stored_qtl2_ && np_ > 0) {
      if (!launch_precompute_dcta_qtl2(0, err)) return false;
      const size_t q2_slot_b = static_cast<size_t>(np_) * static_cast<size_t>(2 * tab.base.triad.msc4d) * sizeof(real);
      if (!d2d_replicate(arena_.ptr(r_dcta_qtl2_), q2_slot_b, "rep DCTA QTL2")) return false;
    }

    std::vector<M1PosCaseState> init(static_cast<size_t>(cap_alloc));
    for (int32_t c = 0; c < cap_alloc; ++c) {
      M1PosCaseState& cs = init[static_cast<size_t>(c)];
      cs.logical_id = c;
      cs.resident_slot = c;
      cs.params = t.params;
      cs.mp = tab.base;
      cs.first_diag_packed = kNoDiagPacked;
    }
    if (!h2d(arena_.ptr(r_cases_), init.data(), cs_b, "M1PosCaseState", err)) return false;
    if (ac2_b > 0 && !ok(cudaMemsetAsync(arena_.ptr(r_ac2_), 0, static_cast<size_t>(ac2_b), stream_), "clear AC2", err)) return false;
    if (ac1_b > 0 && !ok(cudaMemsetAsync(arena_.ptr(r_ac1_), 0, static_cast<size_t>(ac1_b), stream_), "clear AC1", err)) return false;
    if (memnl4_b > 0 && !ok(cudaMemsetAsync(arena_.ptr(r_memnl4_), 0, static_cast<size_t>(memnl4_b), stream_), "clear MEMNL4", err))
      return false;
    if (cols_b > 0 && !ok(cudaMemsetAsync(arena_.ptr(r_cols_), 0, static_cast<size_t>(cols_b), stream_), "clear columns", err)) return false;
    if (xnl_active_) {
      xnl_state_ = std::make_unique<M1PosXnlCudaState>();
      if (!xnl_state_->init(tab, ndepth_, cap_, kMutants, spec.spcsig, stream_, err)) {
        return false;
      }
    }
    host_active_cases_.resize(static_cast<size_t>(cap_ > 0 ? cap_ : 0));
    for (int32_t c = 0; c < cap_; ++c) host_active_cases_[static_cast<size_t>(c)] = c;
    last_mp_ = tab.base;

    // Upload immutable sweep views [0..3] to device global memory (for 0-stack __noinline__ phase calls!)
    M1PosFastViews hv[4];
    for (int s = 0; s < 4; ++s) hv[s] = views(s);
    if (!h2d(arena_.ptr(r_views_), hv, sizeof(hv), "sweep views", err)) return false;

    created_ = true;
    resident_sched_token_ = tab.sched_token;
    if (has_wind) {
      if (!tab.forcing.wpt.empty()) {
        for (int32_t f = 0; f < nforcing_; ++f)
          if (!upload_forcing_impl(f, tab.forcing, /*do_sync=*/false, err)) return false;
      } else {
        if (wpt_b > 0 && !ok(cudaMemsetAsync(arena_.ptr(r_wpt_), 0, static_cast<size_t>(wpt_b), stream_), "clear WPoint", err)) return false;
        if (dd_b > 0 && !ok(cudaMemsetAsync(arena_.ptr(r_dirdis_), 0, static_cast<size_t>(dd_b), stream_), "clear DIRDIS", err)) return false;
        if (fz_b > 0) {
          if (!ok(cudaMemsetAsync(arena_.ptr(r_fzh_), 0, static_cast<size_t>(fz_b), stream_), "clear fz_h", err) ||
              !ok(cudaMemsetAsync(arena_.ptr(r_fzp_), 0, static_cast<size_t>(fz_b), stream_), "clear fz_p", err) ||
              !ok(cudaMemsetAsync(arena_.ptr(r_fzf_), 0, static_cast<size_t>(fz_b), stream_), "clear fz_f", err))
            return false;
        }
      }
    }
    if (xnl_active_) {
      if (!xnl_exec_->upload_and_finalize(nullptr, kTCanaryBits, [this](int s) { return this->views(s); }, err)) return false;
    } else if (komen_active_) {
      if (!komen_exec_->upload_and_finalize(nullptr, kTCanaryBits, [this](int s) { return this->views(s); }, err)) return false;
    } else {
      if (!exec_.upload_and_finalize(nullptr, kTCanaryBits, [this](int s) { return this->views(s); }, err)) return false;
    }
    if (!sync_stream("sync after upload", err)) return false;

    conv_sum_stage_.assign(static_cast<size_t>(cap_alloc), ConvCaseSummary{});
    delhs_stage_.assign(static_cast<size_t>(np_ > 0 ? np_ : 1), real(0));
    deltm_stage_.assign(static_cast<size_t>(np_ > 0 ? np_ : 1), real(0));
    rep_.seconds_upload = now() - t2;
    synced_ = false;
    cleanup.armed = false;
    return true;
  }

  bool upload_depth_slot(int32_t icase, const M1PosTables& tab, std::string* err) override {
    if (!created_) return fail(err, "not created");
    if (exec_is_fatal()) return fail(err, exec_fatal_error().c_str());
    const TTables& t = tab.t;
    if (tab.mode != kMode || tab.base.iwind != tab_->base.iwind || tab.base.iwcap != tab_->base.iwcap ||
        tab.forcing.frozen_p_ok != tab_->forcing.frozen_p_ok ||
        tab.base.ibot != tab_->base.ibot || tab.base.itriad != tab_->base.itriad || tab.base.iquad != tab_->base.iquad ||
        tab.base.triad.msc4d != tab_->base.triad.msc4d || tab.base.dsxs_fast != tab_->base.dsxs_fast || tab.has_dyndep_itfre || tab.has_sl ||
        tab.coslat.size() != tab_->coslat.size())
      return fail(err, "upload_depth_slot physics/table shape mismatch");
    const size_t unp = static_cast<size_t>(np_), umsc = static_cast<size_t>(msc_);
    if (tab.dep2.size() != unp || t.kwave.size() != unp * umsc || t.cgo.size() != unp * umsc || t.sinh2.size() != unp * umsc ||
        t.conv_mask.size() != unp)
      return fail(err, "upload_depth_slot depth array size mismatch");
    if (r_cloc_ >= 0 && (t.cloc.size() != unp * umsc || t.cgo_div_cloc.size() != unp * umsc))
      return fail(err, "upload_depth_slot SPROSD table size mismatch");
    M1PosDepthSlotUpload u;
    u.sched_token = tab.sched_token;
    u.npoint = t.npoint;
    u.mdc = t.mdc;
    u.msc = t.msc;
    u.ncols_dev = tab.base.ncols_dev;
    u.max_sector_dirs = t.max_sector_dirs;
    u.dep2 = tab.dep2.data();
    u.kwave = t.kwave.data();
    u.cgo = t.cgo.data();
    u.sinh2 = t.sinh2.data();
    u.cloc = t.cloc.empty() ? nullptr : t.cloc.data();
    u.cgo_div_cloc = t.cgo_div_cloc.empty() ? nullptr : t.cgo_div_cloc.data();
    u.conv_mask = t.conv_mask.data();
    u.sbot = tab.sbot.empty() ? nullptr : tab.sbot.data();
    u.sbot_count = tab.sbot.size();
    u.frcoef = tab.frcoef.empty() ? nullptr : tab.frcoef.data();
    u.frcoef_count = tab.frcoef.size();
    u.lta_qtl2 = tab.lta_qtl2.empty() ? nullptr : tab.lta_qtl2.data();
    u.lta_count = tab.lta_qtl2.size();
    for (int s = 0; s < 4; ++s) {
      u.ntasks[s] = static_cast<int32_t>(t.level_geom[s].size());
      if (t.level_state[s].size() != t.level_geom[s].size()) return fail(err, "upload_depth_slot geom/state size mismatch");
      u.geom[s] = t.level_geom[s].data();
      u.tstate[s] = t.level_state[s].data();
    }
    // R1/R2 (Astra A1/A2): pre-validate XNL depth-key + first_raw_depth_bits BEFORE mutating any device buffer!
    M1PosXnlDepthPlan new_dp{};
    if (xnl_active_ && xnl_state_) {
      if (m1pos_build_xnl_depth_plan<kMutants>(tab, *xnl_state_->active_plan, tab_->xnl_cfg, xnl_state_->crown_mutant,
                                               &new_dp, err) != phys::xnl::XnlPlanStatus::kOk) {
        return false;
      }
    }
    if (!upload_depth_slot_ptrs_impl(icase, u, /*do_sync=*/true, err)) return false;
    if (xnl_active_ && xnl_state_) {
      xnl_state_->depth_plans[static_cast<size_t>(icase)] = std::move(new_dp);
      xnl_state_->worklist_dirty = true;
    }
    return true;
  }

  bool upload_depth_slot_ptrs(int32_t icase, const M1PosDepthSlotUpload& u, bool do_sync, std::string* err) override {
    if (!created_) return fail(err, "not created");
    if (exec_is_fatal()) return fail(err, exec_fatal_error().c_str());
    // R2 (Astra A2 / Fable A2): refuse raw pointer depth upload fail-closed when XNL is active BEFORE touching GPU memory!
    if (xnl_active_) return fail(err, "m1pos: upload_depth_slot_ptrs unsupported with XNL active");
    return upload_depth_slot_ptrs_impl(icase, u, do_sync, err);
  }

  bool upload_depth_slot_ptrs_impl(int32_t icase, const M1PosDepthSlotUpload& u, bool do_sync, std::string* err) {
    if (!created_) return fail(err, "not created");
    if (exec_is_fatal()) return fail(err, exec_fatal_error().c_str());
    if (icase < 0 || icase >= ndepth_) return fail(err, "depth slot out of range");
    if (u.sched_token == 0 || u.sched_token != resident_sched_token_)
      return fail(err, "upload_depth_slot requires matching base-topology sched_token");
    if (u.npoint != np_ || u.mdc != mdc_ || u.msc != msc_ || u.ncols_dev != ncols_)
      return fail(err, "upload_depth_slot grid mismatch");
    if (smem_tile_ && u.max_sector_dirs > smem_ndir_)
      return fail(err, "upload_depth_slot max_sector_dirs exceeds SMEM tile");
    if (u.sbot_count != tab_->sbot.size() || u.frcoef_count != tab_->frcoef.size() || u.lta_count != tab_->lta_qtl2.size())
      return fail(err, "upload_depth_slot physics table size mismatch");
    if (!u.dep2 || !u.kwave || !u.cgo || !u.sinh2 || !u.conv_mask)
      return fail(err, "upload_depth_slot null depth buffer");
    if (r_cloc_ >= 0 && (!u.cloc || !u.cgo_div_cloc))
      return fail(err, "upload_depth_slot null SPROSD buffer");
    for (int s = 0; s < 4; ++s) {
      if (u.ntasks[s] != base_ntasks_[s]) return fail(err, "upload_depth_slot task count mismatch");
      if (base_ntasks_[s] > 0 && (!u.geom[s] || !u.tstate[s])) return fail(err, "upload_depth_slot null task buffer");
    }

    const size_t sc = static_cast<size_t>(icase);
    const size_t unp = static_cast<size_t>(np_), umsc = static_cast<size_t>(msc_);
    const size_t dep_slot_b = unp * sizeof(real);
    const size_t tbl_slot_b = unp * umsc * sizeof(real);
    if (!h2d_async(static_cast<real*>(arena_.ptr(r_dep_)) + sc * unp, u.dep2, dep_slot_b, "slot DEP2", err) ||
        !h2d_async(static_cast<real*>(arena_.ptr(r_kwave_)) + sc * unp * umsc, u.kwave, tbl_slot_b, "slot KWAVE", err) ||
        !h2d_async(static_cast<real*>(arena_.ptr(r_cgo_)) + sc * unp * umsc, u.cgo, tbl_slot_b, "slot CGO", err) ||
        !h2d_async(static_cast<real*>(arena_.ptr(r_sinh2_)) + sc * unp * umsc, u.sinh2, tbl_slot_b, "slot SINH2", err))
      return false;
    if (r_cloc_ >= 0 && r_ca_ >= 0) {
      if (!h2d_async(static_cast<real*>(arena_.ptr(r_cloc_)) + sc * unp * umsc, u.cloc, tbl_slot_b, "slot CLOC", err) ||
          !h2d_async(static_cast<real*>(arena_.ptr(r_ca_)) + sc * unp * umsc, u.cgo_div_cloc, tbl_slot_b, "slot CGO/CLOC", err))
        return false;
    }
    if (np_ > 0 && !h2d_async(static_cast<uint8_t*>(arena_.ptr(r_convmask_)) + sc * unp, u.conv_mask, unp, "slot conv mask", err))
      return false;
    if (u.sbot_count > 0 &&
        !h2d_async(static_cast<SbotEntry*>(arena_.ptr(r_sbot_)) + sc * u.sbot_count, u.sbot, u.sbot_count * sizeof(SbotEntry),
                   "slot SBOT", err))
      return false;
    if (u.frcoef_count > 0 &&
        !h2d_async(static_cast<real*>(arena_.ptr(r_frcoef_)) + sc * u.frcoef_count, u.frcoef, u.frcoef_count * sizeof(real),
                   "slot FRCOEF", err))
      return false;
    if (u.lta_count > 0 &&
        !h2d_async(static_cast<real*>(arena_.ptr(r_lta_)) + sc * u.lta_count, u.lta_qtl2, u.lta_count * sizeof(real),
                   "slot LTA", err))
      return false;
    for (int s = 0; s < 4; ++s) {
      const size_t nt = static_cast<size_t>(base_ntasks_[s]);
      if (nt == 0) continue;
      if (!h2d_async(static_cast<TTaskGeom*>(arena_.ptr(r_geom_[s])) + sc * nt, u.geom[s], nt * sizeof(TTaskGeom), "slot geom", err) ||
          !h2d_async(static_cast<TTaskState*>(arena_.ptr(r_tstate_[s])) + sc * nt, u.tstate[s], nt * sizeof(TTaskState), "slot tstate", err))
        return false;
    }
    if (stored_qtl2_ && np_ > 0 && !launch_precompute_dcta_qtl2(icase, err)) return false;
    if (do_sync && !sync_stream("sync upload depth slot", err)) return false;
    return true;
  }

  // Zero-allocation in-place table/schedule rebind for a new water level (WLEV) on the same basin/grid.
  bool rebind_tables(const M1PosTables& tab, std::string* err) override {
    if (!created_) return fail(err, "not created");
    if (ndepth_ > 1) return fail(err, "rebind_tables is for ndepth == 1; use upload_depth_slot for ndepth > 1");
    if (!rebind_reserved_) return fail(err, "executor was not created with rebind capacity");
    if (exec_is_fatal()) return fail(err, exec_fatal_error().c_str());
    if (!kMutants && (tab.base.mutant != kM1MutNone || tab.t.params.mutant != 0))
      return fail(err, "gate mutants are compiled out of this build");

    const TTables& t = tab.t;
    if (t.npoint != np_ || t.mdc != mdc_ || t.msc != msc_ || tab.base.ncols_dev != ncols_ || tab.mode != kMode)
      return fail(err, "rebind grid/mode mismatch");
    if (tab.base.iwind != tab_->base.iwind || tab.base.iwcap != tab_->base.iwcap ||
        tab.forcing.frozen_p_ok != tab_->forcing.frozen_p_ok || tab.base.ibot != tab_->base.ibot ||
        tab.base.itriad != tab_->base.itriad || tab.base.iquad != tab_->base.iquad || tab.base.triad.msc4d != tab_->base.triad.msc4d ||
        tab.has_dyndep_itfre != tab_->has_dyndep_itfre || tab.has_sl != tab_->has_sl || tab.sbot.size() != tab_->sbot.size() ||
        tab.lta_qtl2.size() != tab_->lta_qtl2.size() || tab.cas.size() != tab_->cas.size() || tab.cgo_dep1.size() != tab_->cgo_dep1.size())
      return fail(err, "rebind physics/table shape mismatch");
    const bool want_no_dia = smem_tile_ && (tab.has_xnl || ((tab.base.iquad == 0) && (tab.precor_saved.iquad == 0)));
    if (want_no_dia != no_dia_active_)
      return fail(err, "rebind IQUAD/DIA specialization mismatch");
    if (tab.has_xnl != xnl_active_)
      return fail(err, "rebind XNL specialization mismatch");
    const bool want_komen = (kMode == kM1ModeFast) && smem_tile_ && !tab.has_xnl &&
                            (tab.base.iwind == 3 || tab.precor_saved.iwind == 3 || tab.base.iwcap == 1 || tab.precor_saved.iwcap == 1);
    if (want_komen != komen_active_)
      return fail(err, "rebind KOMEN specialization mismatch");
    if (smem_tile_ && t.max_sector_dirs > smem_ndir_) return fail(err, "rebind max_sector_dirs exceeds SMEM tile");
    for (int s = 0; s < 4; ++s) {
      if (t.level_geom[s].size() * sizeof(TTaskGeom) > arena_.bytes(r_geom_[s]) ||
          t.level_state[s].size() * sizeof(TTaskState) > arena_.bytes(r_tstate_[s]))
        return fail(err, "rebind task table exceeds reserved capacity");
      if (r_sl_[s] >= 0 && tab.sl_tasks[s].size() * sizeof(M1PosSlTask) > arena_.bytes(r_sl_[s]))
        return fail(err, "rebind SL task table exceeds reserved capacity");
    }

    // R1 (Astra A1 / Fable A1): pre-validate XNL plan + exact (bq_key, first_raw_depth_bits) BEFORE mutating GPU state!
    M1PosXnlDepthPlan rebind_dp{};
    if (xnl_active_ && xnl_state_) {
      if (!tab.xnl_ring_plan || tab.xnl_ring_plan->empty()) {
        return fail(err, "rebind missing XnlRingPlanHost");
      }
      if (m1pos_build_xnl_depth_plan<kMutants>(tab, *tab.xnl_ring_plan, tab.xnl_cfg, xnl_state_->crown_mutant,
                                               &rebind_dp, err) != phys::xnl::XnlPlanStatus::kOk) {
        return false;
      }
    }

    if (!sync_stream("sync before rebind", err)) return false;
    // D-S21-SPEED (lane stage21-fast-rebind): the resident level/queue schedule is kept when the new tables carry the
    // same template token (m1pos_fast_rebind: sched[]/exec_sched[] are the template's, byte for byte); a failed rebind
    // leaves no token, so the next rebind re-uploads everything.
    const bool keep_sched = tab.sched_token != 0 && tab.sched_token == resident_sched_token_;
    resident_sched_token_ = 0;

    const size_t dep_b = static_cast<size_t>(np_) * sizeof(real);
    const size_t tbl_b = static_cast<size_t>(np_) * static_cast<size_t>(msc_) * sizeof(real);
    if (!h2d(arena_.ptr(r_dep_), tab.dep2.data(), dep_b, "rebind DEP2", err) ||
        !h2d(arena_.ptr(r_kwave_), t.kwave.data(), tbl_b, "rebind KWAVE", err) ||
        !h2d(arena_.ptr(r_cgo_), t.cgo.data(), tbl_b, "rebind CGO", err) ||
        !h2d(arena_.ptr(r_sinh2_), t.sinh2.data(), tbl_b, "rebind SINH2", err))
      return false;
    if (r_cloc_ >= 0 && r_ca_ >= 0) {
      if (t.cloc.size() * sizeof(real) != tbl_b || t.cgo_div_cloc.size() * sizeof(real) != tbl_b)
        return fail(err, "rebind SPROSD table size mismatch");
      if (!h2d(arena_.ptr(r_cloc_), t.cloc.data(), tbl_b, "rebind CLOC", err) ||
          !h2d(arena_.ptr(r_ca_), t.cgo_div_cloc.data(), tbl_b, "rebind CGO/CLOC", err))
        return false;
    }
    if (np_ > 0) {
      if (static_cast<int32_t>(t.conv_mask.size()) == np_) {
        if (!h2d(arena_.ptr(r_convmask_), t.conv_mask.data(), static_cast<size_t>(np_), "rebind conv mask", err)) return false;
      } else {
        if (!ok(cudaMemsetAsync(arena_.ptr(r_convmask_), 0, static_cast<size_t>(np_), stream_), "rebind clear conv mask", err)) return false;
      }
    }
    if (!tab.sbot.empty() && !h2d(arena_.ptr(r_sbot_), tab.sbot.data(), tab.sbot.size() * sizeof(SbotEntry), "rebind SBOT", err)) return false;
    if (!tab.lta_qtl2.empty() && !h2d(arena_.ptr(r_lta_), tab.lta_qtl2.data(), tab.lta_qtl2.size() * sizeof(real), "rebind LTA", err))
      return false;
    if (r_cas_ >= 0 && !tab.cas.empty() && !h2d(arena_.ptr(r_cas_), tab.cas.data(), tab.cas.size() * sizeof(real), "rebind CAS", err))
      return false;
    if (r_cgo1_ >= 0 && !tab.cgo_dep1.empty() &&
        !h2d(arena_.ptr(r_cgo1_), tab.cgo_dep1.data(), tab.cgo_dep1.size() * sizeof(real), "rebind CGO_DEP1", err))
      return false;
    for (int s = 0; s < 4; ++s) {
      if (!h2d(arena_.ptr(r_geom_[s]), t.level_geom[s].data(), t.level_geom[s].size() * sizeof(TTaskGeom), "rebind task geom", err) ||
          !h2d(arena_.ptr(r_tstate_[s]), t.level_state[s].data(), t.level_state[s].size() * sizeof(TTaskState), "rebind task state", err))
        return false;
      if (r_sl_[s] >= 0 && !tab.sl_tasks[s].empty() &&
          !h2d(arena_.ptr(r_sl_[s]), tab.sl_tasks[s].data(), tab.sl_tasks[s].size() * sizeof(M1PosSlTask), "rebind SL task", err))
        return false;
    }

    if (stored_qtl2_ && np_ > 0) {
      const DeviceCaps& caps = exec_caps();
      const unsigned bt = static_cast<unsigned>(caps.point_block_threads());
      const unsigned gx = static_cast<unsigned>(np_ < caps.max_grid_x ? np_ : caps.max_grid_x);
      const size_t kp_smem = static_cast<size_t>(msc_) * sizeof(real);
      m1_precompute_dcta_qtl2_kernel<<<gx, bt, kp_smem, stream_>>>(
          np_, msc_, tab.base.triad.msc4d, tab.base.triad.ptriad[1], static_cast<const uint8_t*>(arena_.ptr(r_convmask_)),
          static_cast<const real*>(arena_.ptr(r_dep_)), static_cast<const real*>(arena_.ptr(r_kwave_)),
          static_cast<const real*>(arena_.ptr(r_cgo_)), static_cast<const real*>(arena_.ptr(r_qtl1_)),
          static_cast<const int16_t*>(arena_.ptr(r_pis1_)), static_cast<const int16_t*>(arena_.ptr(r_pis2_)),
          static_cast<real*>(arena_.ptr(r_dcta_qtl2_)));
      ++rep_.aux_launches;
      if (!ok(cudaGetLastError(), "rebind precompute DCTA QTL2", err)) return false;
    }

    tab_ = &tab;
    s_.tab = &tab.t;
    if (xnl_active_ && xnl_state_) {
      const bool hash_diff =
          !xnl_state_->active_plan || (xnl_state_->active_plan->plan_hash != tab.xnl_ring_plan->plan_hash);
      // Always retain/refresh active_plan_owner & active_plan even on equal hashes so pointers never dangle!
      xnl_state_->mut_plan.reset();
      xnl_state_->active_plan_owner = tab.xnl_ring_plan;
      xnl_state_->active_plan = xnl_state_->active_plan_owner.get();
      if (hash_diff) {
        if (xnl_state_->default_ctx.init_from_host_plan(*xnl_state_->active_plan, kMutants, 0u, err) !=
            phys::xnl::XnlPlanStatus::kOk) {
          return false;
        }
        xnl_state_->default_ctx.set_work_eligible(xnl_state_->d_work_elig);
      }
      xnl_state_->depth_plans[0] = std::move(rebind_dp);
      xnl_state_->worklist_dirty = true;
    }

    const int64_t cap_alloc = cap_ > 0 ? cap_ : 1;
    std::vector<M1PosCaseState> init(static_cast<size_t>(cap_alloc));
    for (int32_t c = 0; c < cap_alloc; ++c) {
      M1PosCaseState& cs = init[static_cast<size_t>(c)];
      cs.logical_id = c;
      cs.resident_slot = c;
      cs.params = t.params;
      cs.mp = tab.base;
      cs.first_diag_packed = kNoDiagPacked;
    }
    if (!h2d(arena_.ptr(r_cases_), init.data(), static_cast<size_t>(cap_alloc) * sizeof(M1PosCaseState), "rebind M1PosCaseState", err))
      return false;

    M1PosFastViews hv[4];
    for (int s = 0; s < 4; ++s) hv[s] = views(s);
    if (!h2d(arena_.ptr(r_views_), hv, sizeof(hv), "rebind sweep views", err)) return false;

    if (keep_sched) {
      ++sched_rebinds_kept_;
    } else {
      if (xnl_active_) {
        if (!xnl_exec_->rebind_schedules(t.exec_sched, [this](int s) { return this->views(s); }, err)) return false;
      } else if (komen_active_) {
        if (!komen_exec_->rebind_schedules(t.exec_sched, [this](int s) { return this->views(s); }, err)) return false;
      } else {
        if (!exec_.rebind_schedules(t.exec_sched, [this](int s) { return this->views(s); }, err)) return false;
      }
      if (s_.executor == "graph") ++graph_rebuilds_;
    }
    if (!sync_stream("sync after rebind", err)) return false;
    resident_sched_token_ = tab.sched_token;
    synced_ = false;
    return true;
  }

  bool bind_thread(std::string* err) const override {
    if (!created_) return fail(err, "not created");
    return ok(cudaSetDevice(s_.device_ordinal), "cudaSetDevice", err);
  }
  bool sync_exec_stream(std::string* err) const override {
    if (!created_) return fail(err, "not created");
    return sync_stream("sync stream", err);
  }

  bool upload_state_sparse_impl(int32_t icase, const int32_t* bpt_k0, const real* bpt_vals, int32_t nbpt, bool do_sync, std::string* err) {
    if (!check_case(icase, err)) return false;
    if (exec_is_fatal()) return fail(err, exec_fatal_error().c_str());
    if (r_bpt_idx_ < 0 || r_bpt_vals_ < 0 || nbpt < 0 || nbpt > max_bpts_)
      return fail(err, "sparse boundary upload exceeds reserved bpt capacity");
    if (state_case_bytes() > 0 &&
        !ok(cudaMemsetAsync(ac2_case(icase), 0, state_case_bytes(), stream_), "clear sparse AC2", err))
      return false;
    if (nbpt > 0) {
      if (!h2d_async(arena_.ptr(r_bpt_idx_), bpt_k0, static_cast<size_t>(nbpt) * sizeof(int32_t), "sparse bpt idx", err) ||
          !h2d_async(arena_.ptr(r_bpt_vals_), bpt_vals, static_cast<size_t>(nbpt) * static_cast<size_t>(nb_) * sizeof(real),
                     "sparse bpt AC2", err))
        return false;
      const unsigned ht = static_cast<unsigned>(exec_helper_threads());
      m1_scatter_bpt_ac2_kernel<<<static_cast<unsigned>(nbpt), ht, 0, stream_>>>(
          ac2_case(icase), static_cast<const int32_t*>(arena_.ptr(r_bpt_idx_)),
          static_cast<const real*>(arena_.ptr(r_bpt_vals_)), nbpt, nb_);
      ++rep_.aux_launches;
      if (!ok(cudaGetLastError(), "scatter sparse AC2", err)) return false;
      if (do_sync && !sync_stream("sync sparse AC2", err)) return false;
    }
    return true;
  }
  bool upload_state_sparse(int32_t icase, const int32_t* bpt_k0, const real* bpt_vals, int32_t nbpt, std::string* err) override {
    return upload_state_sparse_impl(icase, bpt_k0, bpt_vals, nbpt, /*do_sync=*/true, err);
  }
  bool upload_state_sparse_async(int32_t icase, const int32_t* bpt_k0, const real* bpt_vals, int32_t nbpt, std::string* err) override {
    return upload_state_sparse_impl(icase, bpt_k0, bpt_vals, nbpt, /*do_sync=*/false, err);
  }

  bool clear_state(std::string* err) override {
    if (!created_) return fail(err, "not created");
    if (exec_is_fatal()) return fail(err, exec_fatal_error().c_str());
    const size_t ac2_b = static_cast<size_t>(cap_) * state_case_bytes();
    const size_t cols_b = static_cast<size_t>(cap_) * m1cols_case_bytes();
    if (ac2_b > 0 && !ok(cudaMemsetAsync(arena_.ptr(r_ac2_), 0, ac2_b, stream_), "clear AC2", err)) return false;
    if (r_memnl4_ >= 0 && ac2_b > 0 && !ok(cudaMemsetAsync(arena_.ptr(r_memnl4_), 0, ac2_b, stream_), "clear MEMNL4", err))
      return false;
    if (cols_b > 0 && !ok(cudaMemsetAsync(arena_.ptr(r_cols_), 0, cols_b, stream_), "clear columns", err)) return false;
    if (xnl_active_ && xnl_state_ && !xnl_state_->clear_runtime_state(stream_, err)) return false;
    return sync_stream("sync clear state", err);
  }

  bool roi_view(int32_t icase, int32_t jqb, int32_t jdsxs, int32_t jubot, void** out_stream, const float** out_ac2,
                const float** out_dep2, const float** out_qb, const float** out_dsxs, const float** out_ubot, std::string* err) const override {
    if (!check_case(icase, err)) return false;
    if (exec_is_fatal()) return fail(err, exec_fatal_error().c_str());
    const float* base_cols = static_cast<const float*>(arena_.ptr(r_cols_)) +
                             static_cast<size_t>(icase) * static_cast<size_t>(ncols_) * static_cast<size_t>(np_);
    const float* d_dsxs = nullptr;
    if (jdsxs > 1) {
      const int32_t dc = tab_->base.tgt[kM1TgtDSXS];
      if (dc < 0 || dc >= ncols_) return fail(err, "DISSURF requested but JDSXS is not in device columns");
      d_dsxs = base_cols + static_cast<size_t>(dc) * static_cast<size_t>(np_);
    }
    *out_stream = static_cast<void*>(stream_);
    *out_ac2 = static_cast<const float*>(arena_.ptr(r_ac2_)) +
               static_cast<size_t>(icase) * static_cast<size_t>(np_) * static_cast<size_t>(nb_);
    *out_dep2 = static_cast<const float*>(arena_.ptr(r_dep_)) +
                ((ndepth_ > 1) ? static_cast<size_t>(icase) * static_cast<size_t>(np_) : size_t(0));
    *out_qb = (jqb > 1) ? (base_cols + static_cast<size_t>(kColQB) * static_cast<size_t>(np_)) : nullptr;
    *out_dsxs = d_dsxs;
    *out_ubot = (jubot > 1) ? (base_cols + static_cast<size_t>(kColUBOT) * static_cast<size_t>(np_)) : nullptr;
    return true;
  }

  void set_options(const M1PosExecOptions& o) override {
    opt_.canary = o.canary;
    opt_.frozen_p = o.frozen_p;
    opt_.adddis_path = o.adddis_path;
    synced_ = false;
  }

  bool upload_forcing(int32_t icase, const M1PosForcing& f, std::string* err) override {
    return upload_forcing_impl(icase, f, /*do_sync=*/true, err);
  }
  bool upload_forcing_impl(int32_t icase, const M1PosForcing& f, bool do_sync, std::string* err) {
    if (!created_) return fail(err, "not created");
    if (exec_is_fatal()) return fail(err, exec_fatal_error().c_str());
    if (icase < 0 || icase >= nforcing_) return fail(err, "forcing slot out of range");
    if (tab_->base.iwind == 0) return true;
    const size_t unp = static_cast<size_t>(np_), umdc = static_cast<size_t>(mdc_), umsc = static_cast<size_t>(msc_);
    if (f.wpt.size() != unp || f.dirdis.size() != unp * umdc) return fail(err, "malformed forcing tables");
    M1PosForcingUpload u;
    u.wpt = f.wpt.data();
    u.dirdis = f.dirdis.data();
    if (tab_->forcing.frozen_p_ok) {
      if (f.fz_halfp.size() != unp * umsc || f.fz_f2pow.size() != unp * umsc || f.fz_fac2.size() != unp * umsc)
        return fail(err, "malformed frozen P tables");
      u.fz_halfp = f.fz_halfp.data();
      u.fz_f2pow = f.fz_f2pow.data();
      u.fz_fac2 = f.fz_fac2.data();
    }
    return upload_forcing_ptrs(icase, u, do_sync, err);
  }
  bool upload_forcing_ptrs(int32_t icase, const M1PosForcingUpload& u, bool do_sync, std::string* err) override {
    if (!created_) return fail(err, "not created");
    if (exec_is_fatal()) return fail(err, exec_fatal_error().c_str());
    if (icase < 0 || icase >= nforcing_) return fail(err, "forcing slot out of range");
    if (tab_->base.iwind == 0) return true;
    if (!u.wpt || !u.dirdis) return fail(err, "null forcing buffer");
    const size_t unp = static_cast<size_t>(np_), umdc = static_cast<size_t>(mdc_), umsc = static_cast<size_t>(msc_);
    if (!h2d_async(static_cast<M1PosWPoint*>(arena_.ptr(r_wpt_)) + static_cast<size_t>(icase) * unp, u.wpt,
                   unp * sizeof(M1PosWPoint), "WPoint", err) ||
        !h2d_async(static_cast<real*>(arena_.ptr(r_dirdis_)) + static_cast<size_t>(icase) * unp * umdc, u.dirdis,
                   unp * umdc * sizeof(real), "DIRDIS", err))
      return false;
    if (tab_->forcing.frozen_p_ok) {
      if (!u.fz_halfp || !u.fz_f2pow || !u.fz_fac2) return fail(err, "null frozen P buffer");
      const size_t off = static_cast<size_t>(icase) * unp * umsc;
      if (!h2d_async(static_cast<real*>(arena_.ptr(r_fzh_)) + off, u.fz_halfp, unp * umsc * sizeof(real), "frozen P/2", err) ||
          !h2d_async(static_cast<real*>(arena_.ptr(r_fzp_)) + off, u.fz_f2pow, unp * umsc * sizeof(real), "frozen f2pow", err) ||
          !h2d_async(static_cast<real*>(arena_.ptr(r_fzf_)) + off, u.fz_fac2, unp * umsc * sizeof(real), "frozen fac2", err))
        return false;
    }
    if (do_sync && !sync_stream("sync upload forcing", err)) return false;
    return true;
  }

  bool upload_state(int32_t icase, const real* ac2, const real* ac1, std::string* err) override {
    if (!check_case(icase, err)) return false;
    if (exec_is_fatal()) return fail(err, exec_fatal_error().c_str());
    if (ac1) {
      if (r_ac1_ < 0) return fail(err, "AC1 not allocated (spec.ac1 == false)");
      if (!h2d(ac1_case(icase), ac1, state_case_bytes(), "AC1", err)) return false;
    }
    return !ac2 || h2d(ac2_case(icase), ac2, state_case_bytes(), "AC2", err);
  }
  bool copy_ac1(std::string* err) override {
    if (!created_) return fail(err, "not created");
    if (exec_is_fatal()) return fail(err, exec_fatal_error().c_str());
    if (r_ac1_ < 0) return fail(err, "AC1 not allocated (spec.ac1 == false)");
    if (cap_ > 0 && state_case_bytes() > 0) {
      if (!ok(cudaMemcpyAsync(arena_.ptr(r_ac1_), arena_.ptr(r_ac2_), static_cast<size_t>(cap_) * state_case_bytes(),
                              cudaMemcpyDeviceToDevice, stream_),
              "copy_ac1", err))
        return false;
    }
    ++rep_.aux_launches;
    return true;
  }
  bool upload_m1cols(int32_t icase, const real* cols, std::string* err) override {
    if (!check_case(icase, err)) return false;
    if (exec_is_fatal()) return fail(err, exec_fatal_error().c_str());
    return h2d(cols_case(icase), cols, m1cols_case_bytes(), "columns", err);
  }
  bool upload_m1cols_async(int32_t icase, const real* cols, std::string* err) override {
    if (!check_case(icase, err)) return false;
    if (exec_is_fatal()) return fail(err, exec_fatal_error().c_str());
    return h2d_async(cols_case(icase), cols, m1cols_case_bytes(), "columns", err);
  }
  bool download_m1cols(int32_t icase, real* cols, std::string* err) override {
    if (!check_case(icase, err)) return false;
    if (exec_is_fatal()) return fail(err, exec_fatal_error().c_str());
    const size_t n = static_cast<size_t>(ncols_) * static_cast<size_t>(np_);
    std::vector<real> stg(n);
    if (!d2h(stg.data(), cols_case(icase), n * sizeof(real), "columns", err)) return false;
    if (n > 0) std::memcpy(cols, stg.data(), n * sizeof(real));
    return true;
  }
  bool download_state(int32_t icase, real* ac2, real* ac1, real* cols, std::string* err) override {
    if (!check_case(icase, err)) return false;
    if (exec_is_fatal()) return fail(err, exec_fatal_error().c_str());
    if (ac1 && r_ac1_ < 0) return fail(err, "AC1 not allocated (spec.ac1 == false)");
    const size_t n = static_cast<size_t>(np_) * static_cast<size_t>(nb_);
    const size_t nc = static_cast<size_t>(kNumCols) * static_cast<size_t>(np_);
    std::vector<real> stg_ac2, stg_ac1, stg_cols;
    if (ac2) {
      stg_ac2.resize(n);
      if (!d2h(stg_ac2.data(), ac2_case(icase), n * sizeof(real), "AC2", err)) return false;
    }
    if (ac1) {
      stg_ac1.resize(n);
      if (!d2h(stg_ac1.data(), ac1_case(icase), n * sizeof(real), "AC1", err)) return false;
    }
    if (cols) {
      stg_cols.resize(nc);
      if (!d2h(stg_cols.data(), cols_case(icase), nc * sizeof(real), "columns", err)) return false;
    }
    if (ac2 && n > 0) std::memcpy(ac2, stg_ac2.data(), n * sizeof(real));
    if (ac1 && n > 0) std::memcpy(ac1, stg_ac1.data(), n * sizeof(real));
    if (cols && nc > 0) std::memcpy(cols, stg_cols.data(), nc * sizeof(real));
    return true;
  }
  bool set_active(const int32_t* slots, int32_t n, std::string* err, const int32_t* logical_ids = nullptr) override {
    if (!created_) return fail(err, "not created");
    const int32_t prev = exec_nactive();
    if (xnl_active_) {
      if (!xnl_exec_->set_active(slots, n, [this](int s) { return this->views(s); }, err, logical_ids)) return false;
    } else if (komen_active_) {
      if (!komen_exec_->set_active(slots, n, [this](int s) { return this->views(s); }, err, logical_ids)) return false;
    } else {
      if (!exec_.set_active(slots, n, [this](int s) { return this->views(s); }, err, logical_ids)) return false;
    }
    host_active_cases_.assign(slots, slots + (n > 0 ? n : 0));
    if (xnl_state_) xnl_state_->worklist_dirty = true;
    if (s_.executor == "graph" && n != prev) ++graph_updates_;
    synced_ = false;
    return true;
  }
  int32_t active_count() const override { return created_ ? exec_nactive() : 0; }
  bool reset_counters(std::string* err) override {
    if (!created_) return fail(err, "not created");
    if (exec_is_fatal()) return fail(err, exec_fatal_error().c_str());
    if (cap_ == 0) return true;
    const unsigned ht = static_cast<unsigned>(exec_helper_threads());
    m1_reset_counters_kernel<<<static_cast<unsigned>((cap_ + static_cast<int32_t>(ht) - 1) / static_cast<int32_t>(ht)), ht, 0, stream_>>>(
        cases(), cap_);
    ++rep_.aux_launches;
    if (!ok(cudaGetLastError(), "reset counters", err)) return false;
    if (xnl_active_ && xnl_state_ && !xnl_state_->clear_runtime_state(stream_, err)) return false;
    return sync_stream("sync reset counters", err);
  }
  bool zero_cols(uint32_t colmask, std::string* err) override {
    if (!created_) return fail(err, "not created");
    if (exec_is_fatal()) return fail(err, exec_fatal_error().c_str());
    const int32_t nact = exec_nactive();
    const uint32_t mask = (colmask & ((1u << kNumCols) - 1u)) | (tab_->extra_zero << kNumCols);
    if (nact == 0 || mask == 0) return true;
    const int64_t total = static_cast<int64_t>(nact) * ncols_ * np_;
    const unsigned ht = static_cast<unsigned>(exec_helper_threads());
    m1_zero_cols_kernel<<<static_cast<unsigned>((total + ht - 1) / ht), ht, 0, stream_>>>(static_cast<real*>(arena_.ptr(r_cols_)),
                                                                                           exec_case_list_dev(), nact, ncols_, np_, mask);
    ++rep_.aux_launches;
    return ok(cudaGetLastError(), "zero columns", err);
  }
  bool set_iter_params(int32_t iter, const TParams& tp, const M1PosParams& mp, std::string* err) override {
    if (!created_) return fail(err, "not created");
    if (!kMutants && (tp.mutant != 0 || mp.mutant != kM1MutNone)) return fail(err, "gate mutants are compiled out of this build");
    if (mp.dsxs_fast != 0 && mp.adddis_path == kM1AdddisPathForceSerial)
      return fail(err, "kM1AdddisPathForceSerial requires generic kM1ModeAdddis tables (build with force_generic_adddis=true)");
    if (exec_is_fatal()) return fail(err, exec_fatal_error().c_str());
    const int32_t nact = exec_nactive();
    if (nact == 0) return true;
    const int32_t precor_act = (tab_->precor && iter == 1 && mp.mutant != kM1MutPrecorDrop) ? 1 : 0;
    const unsigned ht = static_cast<unsigned>(exec_helper_threads());
    m1_sync_params_kernel<<<static_cast<unsigned>((nact + static_cast<int32_t>(ht) - 1) / static_cast<int32_t>(ht)), ht, 0, stream_>>>(
        cases(), exec_case_list_dev(), nact, iter, precor_act, tp, mp);
    ++rep_.aux_launches;
    if (!ok(cudaGetLastError(), "sync case params", err)) return false;
    last_mp_ = mp;
    last_iter_ = iter;
    synced_ = true;
    return true;
  }
  bool sweep(int s, const TParams& p, const int32_t* order, std::string* err) override {
    if (!created_) return fail(err, "not created");
    if (order) return fail(err, "the cuda executor runs the level/DAG schedule only");
    if (s < 0 || s >= 4) return fail(err, "sweep out of range");
    if (!synced_) {
      const int32_t it = p.predictor ? 1 : 2;
      const M1PosParams mp = m1pos_iter_params(*tab_, it, opt_.canary, opt_.frozen_p, opt_.adddis_path);
      if (!set_iter_params(it, p, mp, err)) return false;
    }
    return sweep_batch(s, nullptr, err);
  }
  bool sweep_batch(int s, const int32_t* order, std::string* err) override {
    if (!created_) return fail(err, "not created");
    if (exec_is_fatal()) return fail(err, exec_fatal_error().c_str());
    if (order) return fail(err, "the cuda executor runs the level/DAG schedule only");
    if (exec_nactive() == 0) return true;
    if (xnl_active_ && xnl_state_) {
      const bool run_xnl = (last_mp_.iquad == 51 || last_mp_.iquad == 52 || last_mp_.iquad == 53);
      if (run_xnl) {
        const real* const d_sp = static_cast<const real*>(arena_.ptr(r_spec_));
        if (!m1pos_xnl_hoist_cuda<kMutants>(*xnl_state_, *tab_, last_mp_, last_iter_, s, ndepth_,
                                            host_active_cases_.data(), exec_nactive(),
                                            static_cast<const real*>(arena_.ptr(r_ac2_)),
                                            static_cast<const real*>(arena_.ptr(r_dep_)), d_sp + msc_,
                                            static_cast<real*>(arena_.ptr(r_memnl4_)), stream_, err)) {
          return false;
        }
      }
      const uint64_t gen = xnl_state_->generation;
      const uint64_t exp_gen = xnl_state_->force_stale_gen ? (gen + 99ull) : gen;
      phys::M1PosFastViews* const d_vs = static_cast<phys::M1PosFastViews*>(arena_.ptr(r_views_)) + s;
      m1_set_xnl_view_kernel<<<1, 1, 0, stream_>>>(
          d_vs, static_cast<const real*>(arena_.ptr(r_memnl4_)), static_cast<int64_t>(np_) * nb_, gen, exp_gen,
          last_mp_.iquad, phys::xnl::XnlMode::kStrict, run_xnl, xnl_state_->crown_mutant, xnl_state_->d_pt_gen);
      if (!ok(cudaGetLastError(), "set xnl view", err)) return false;
      const M1PosFastViews v = views(s);
      UnifiedSweepStats st;
      if (!xnl_exec_->run_sweep(s, v, false, &st, err, false, false)) return false;
      rep_.launches += static_cast<uint64_t>(st.launches);
      return true;
    }
    const M1PosFastViews v = views(s);
    UnifiedSweepStats st;
    if (komen_active_) {
      if (!komen_exec_->run_sweep(s, v, false, &st, err, false, no_dia_active_)) return false;
    } else {
      if (!exec_.run_sweep(s, v, false, &st, err, false, no_dia_active_)) return false;
    }
    rep_.launches += static_cast<uint64_t>(st.launches);
    return true;
  }

  bool moments(real* m, std::string* err) override {
    if (!created_) return fail(err, "not created");
    if (exec_is_fatal()) return fail(err, exec_fatal_error().c_str());
    if (cap_ == 0) return true;
    const int64_t n = static_cast<int64_t>(cap_) * np_;
    const int32_t ws = exec_caps().warp_size;
    if (use_conv_smem_) {
      const unsigned bt = static_cast<unsigned>(conv_wpb_ * ws);
      const size_t smem = conv_smem_per_warp_ * static_cast<size_t>(conv_wpb_);
      const int64_t warps = (n + ws - 1) / ws;
      const unsigned blocks = static_cast<unsigned>((warps + conv_wpb_ - 1) / conv_wpb_);
      phys::conv_cuda::moments_dir_smem_kernel<<<blocks, bt, smem, stream_>>>(
          static_cast<const real*>(arena_.ptr(r_ac2_)), static_cast<const real*>(arena_.ptr(r_spec_)),
          static_cast<real*>(arena_.ptr(r_mom_)), n, mdc_, msc_);
    } else {
      const unsigned ht = static_cast<unsigned>(exec_helper_threads());
      const unsigned blocks = static_cast<unsigned>((n + ht - 1) / ht);
      phys::conv_cuda::moments_direct_kernel<L><<<blocks, ht, 0, stream_>>>(
          static_cast<const real*>(arena_.ptr(r_ac2_)), static_cast<const real*>(arena_.ptr(r_spec_)),
          static_cast<real*>(arena_.ptr(r_mom_)), n, mdc_, msc_);
    }
    ++rep_.aux_launches;
    if (!ok(cudaGetLastError(), "moments kernel", err)) return false;
    const size_t bytes = static_cast<size_t>(n) * 2 * sizeof(real);
    if (!d2h(m, arena_.ptr(r_mom_), bytes, "convergence record", err)) return false;
    ++rep_.conv_d2h_transfers;
    rep_.conv_d2h_bytes += bytes;
    return true;
  }

  // Single-owner device INSAC / SWSTPC convergence (src/phys/conv_reduce.h: 0 per-iter moments D2H, 64 B/case summary!)
  bool has_device_conv() const override { return true; }

  bool conv_begin(const ConvParams& cp, std::string* err) override {
    if (!created_) return fail(err, "not created");
    if (exec_is_fatal()) return fail(err, exec_fatal_error().c_str());
    if (!kMutants && cp.mutant != kConvMutNone) return fail(err, "convergence mutants are not compiled into release builds");
    if (cap_ == 0) return true;
    const int32_t ws = exec_caps().warp_size;
    int64_t mask_stride = (ndepth_ > 1) ? static_cast<int64_t>(np_) : 0;
    if constexpr (kMutants) {
      if (tab_->base.mutant == kM1MutConvMaskStrideZero) mask_stride = 0;
    }
    if (use_conv_smem_) {
      const unsigned bt = static_cast<unsigned>(conv_wpb_ * ws);
      const size_t smem = conv_smem_per_warp_ * static_cast<size_t>(conv_wpb_);
      const int64_t wpc = (np_ + ws - 1) / ws;
      const int64_t warps = static_cast<int64_t>(cap_) * wpc;
      const unsigned blocks = static_cast<unsigned>((warps + conv_wpb_ - 1) / conv_wpb_);
      phys::conv_cuda::insac_dir_smem_kernel<<<blocks, bt, smem, stream_>>>(
          static_cast<const real*>(arena_.ptr(r_ac2_)), static_cast<const real*>(arena_.ptr(r_spec_)),
          static_cast<const uint8_t*>(arena_.ptr(r_convmask_)), static_cast<real*>(arena_.ptr(r_convhist_)),
          cap_, np_, mdc_, msc_, cp, mask_stride);
    } else {
      const int64_t total = static_cast<int64_t>(cap_) * np_;
      const unsigned ht = static_cast<unsigned>(exec_helper_threads());
      const unsigned blocks = static_cast<unsigned>((total + ht - 1) / ht);
      phys::conv_cuda::insac_direct_kernel<L><<<blocks, ht, 0, stream_>>>(
          static_cast<const real*>(arena_.ptr(r_ac2_)), static_cast<const real*>(arena_.ptr(r_spec_)),
          static_cast<const uint8_t*>(arena_.ptr(r_convmask_)), static_cast<real*>(arena_.ptr(r_convhist_)),
          cap_, np_, mdc_, msc_, cp, mask_stride);
    }
    ++rep_.aux_launches;
    if (!ok(cudaGetLastError(), "conv_begin INSAC", err)) {
      exec_latch_fatal("m1pos cuda: conv_begin INSAC failed; convergence history invalidated (" + (err ? *err : std::string("unknown")) + ")");
      return false;
    }
    return true;
  }

  bool conv_step(const ConvParams& cp, int32_t iter, bool force_active, ConvCaseSummary* out_all_cases, std::string* err) override {
    if (!created_) return fail(err, "not created");
    if (exec_is_fatal()) return fail(err, exec_fatal_error().c_str());
    if (!kMutants && cp.mutant != kConvMutNone) return fail(err, "convergence mutants are not compiled into release builds");
    const int32_t nact = exec_nactive();
    if (cap_ == 0 || nact == 0) return true;
    const int32_t ws = exec_caps().warp_size;
    const unsigned ht = static_cast<unsigned>(exec_helper_threads());
    const unsigned cblocks = static_cast<unsigned>((static_cast<int64_t>(nact) + ht - 1) / ht);
    ConvCaseSummary* d_sum = static_cast<ConvCaseSummary*>(arena_.ptr(r_convsum_));
    const int32_t* d_act = exec_case_list_dev();

    phys::conv_cuda::swstpc_reset_summaries_kernel<<<cblocks, ht, 0, stream_>>>(d_sum, d_act, nact);
    if (!ok(cudaGetLastError(), "conv_step reset", err)) {
      exec_latch_fatal("m1pos cuda: conv_step reset failed (" + (err ? *err : std::string("unknown")) + ")");
      return false;
    }

    int64_t mask_stride = (ndepth_ > 1) ? static_cast<int64_t>(np_) : 0;
    if constexpr (kMutants) {
      if (tab_->base.mutant == kM1MutConvMaskStrideZero) mask_stride = 0;
    }
    if (use_conv_smem_) {
      const unsigned bt = static_cast<unsigned>(conv_wpb_ * ws);
      const size_t smem = conv_smem_per_warp_ * static_cast<size_t>(conv_wpb_);
      const int64_t wpc = (np_ + ws - 1) / ws;
      const int64_t warps = static_cast<int64_t>(nact) * wpc;
      const unsigned blocks = static_cast<unsigned>((warps + conv_wpb_ - 1) / conv_wpb_);
      phys::conv_cuda::swstpc_dir_smem_kernel<<<blocks, bt, smem, stream_>>>(
          static_cast<const real*>(arena_.ptr(r_ac2_)), static_cast<const real*>(arena_.ptr(r_spec_)),
          static_cast<const uint8_t*>(arena_.ptr(r_convmask_)), d_act, nact,
          static_cast<real*>(arena_.ptr(r_convhist_)), d_sum, np_, mdc_, msc_, cp, mask_stride);
    } else {
      const int64_t wpc = (np_ + ws - 1) / ws;
      const int64_t warps = static_cast<int64_t>(nact) * wpc;
      const int32_t wpb = exec_helper_threads() / ws;
      const unsigned blocks = static_cast<unsigned>((warps + wpb - 1) / wpb);
      phys::conv_cuda::swstpc_direct_kernel<L><<<blocks, ht, 0, stream_>>>(
          static_cast<const real*>(arena_.ptr(r_ac2_)), static_cast<const real*>(arena_.ptr(r_spec_)),
          static_cast<const uint8_t*>(arena_.ptr(r_convmask_)), d_act, nact,
          static_cast<real*>(arena_.ptr(r_convhist_)), d_sum, np_, mdc_, msc_, cp, mask_stride);
    }
    if (!ok(cudaGetLastError(), "conv_step SWSTPC", err)) {
      exec_latch_fatal("m1pos cuda: conv_step SWSTPC failed after history shift (" + (err ? *err : std::string("unknown")) + ")");
      return false;
    }

    m1_conv_finalize_kernel<<<cblocks, ht, 0, stream_>>>(d_sum, d_act, nact, cp, iter, force_active ? 1 : 0);
    if (!ok(cudaGetLastError(), "conv_step finalize", err)) {
      exec_latch_fatal("m1pos cuda: conv_step finalize failed after history shift (" + (err ? *err : std::string("unknown")) + ")");
      return false;
    }
    rep_.aux_launches += 3;

    const uint64_t bytes = static_cast<uint64_t>(cap_) * sizeof(ConvCaseSummary);
    if (out_all_cases) {
      if (!d2h(conv_sum_stage_.data(), d_sum, static_cast<size_t>(bytes), "convergence summary", err)) {
        exec_latch_fatal("m1pos cuda: conv_step summary download failed after history shift; plan poisoned (" +
                         (err ? *err : std::string("unknown")) + ")");
        return false;
      }
      std::memcpy(out_all_cases, conv_sum_stage_.data(), static_cast<size_t>(bytes));
      ++rep_.conv_d2h_transfers;
      rep_.conv_d2h_bytes += bytes;
    }
    return true;
  }

  bool download_conv_del(int32_t icase, real* delhs, real* deltm, std::string* err) override {
    if (!check_case(icase, err)) return false;
    if (exec_is_fatal()) return fail(err, exec_fatal_error().c_str());
    const real* hc = static_cast<const real*>(arena_.ptr(r_convhist_)) + static_cast<int64_t>(icase) * kConvNumArrays * np_;
    const size_t bytes = static_cast<size_t>(np_) * sizeof(real);
    if (delhs && !d2h(delhs_stage_.data(), hc + static_cast<int64_t>(phys::kConvDelhs) * np_, bytes, "DELHS", err)) return false;
    if (deltm && !d2h(deltm_stage_.data(), hc + static_cast<int64_t>(phys::kConvDeltm) * np_, bytes, "DELTM", err)) return false;
    if (delhs && bytes > 0) std::memcpy(delhs, delhs_stage_.data(), bytes);
    if (deltm && bytes > 0) std::memcpy(deltm, deltm_stage_.data(), bytes);
    return true;
  }

  bool check_xnl_crown_fatal(std::string* err) {
    if (!xnl_active_ || !xnl_state_ || !xnl_state_->default_ctx.ready()) return true;
    uint32_t mask = phys::xnl::kXnlCrownNone;
    std::string ferr;
    if (xnl_state_->default_ctx.fetch_crown_events(&mask, static_cast<void*>(stream_), &ferr) !=
        phys::xnl::XnlPlanStatus::kOk) {
      exec_latch_fatal("m1pos cuda: fetch_crown_events failed (" + ferr + ")");
      return fail(err, exec_fatal_error().c_str());
    }
    if ((mask & phys::xnl::kXnlCrownNonFiniteGuard) != 0u) {
      exec_latch_fatal("m1pos cuda: kXnlCrownNonFiniteGuard triggered (fail-closed)");
      return fail(err, exec_fatal_error().c_str());
    }
    return true;
  }

  bool case_counters(int32_t icase, unsigned long long out[kTNumCounters], FirstDiag* first_diag, std::string* err) override {
    if (!check_case(icase, err)) return false;
    if (exec_is_fatal()) return fail(err, exec_fatal_error().c_str());
    if (!check_xnl_crown_fatal(err)) return false;
    if (!exec_queue_verify(err)) return false;
    M1PosCaseState cs{};
    if (!d2h(&cs, cases() + icase, sizeof(M1PosCaseState), "M1PosCaseState", err)) return false;
    if (out) std::memcpy(out, cs.counters, kTNumCounters * sizeof(unsigned long long));
    if (first_diag) *first_diag = unpack_first_diag(cs.first_diag_packed);
    return true;
  }
  bool counters(unsigned long long out[kTNumCounters], std::string* err) override {
    if (!created_) return fail(err, "not created");
    if (exec_is_fatal()) return fail(err, exec_fatal_error().c_str());
    if (!check_xnl_crown_fatal(err)) return false;
    std::memset(out, 0, kTNumCounters * sizeof(unsigned long long));
    if (!exec_queue_verify(err)) return false;
    if (!exec_download_xstats(err)) return false;
    if (cap_ == 0) return true;
    std::vector<M1PosCaseState> cs(static_cast<size_t>(cap_));
    if (!d2h(cs.data(), cases(), static_cast<size_t>(cap_) * sizeof(M1PosCaseState), "M1PosCaseState", err)) return false;
    for (int32_t c = 0; c < cap_; ++c)
      for (int32_t i = 0; i < kTNumCounters; ++i) out[i] += cs[static_cast<size_t>(c)].counters[i];
    return true;
  }
  bool m1_counters(int32_t icase, unsigned long long out[kM1NumCounters], std::string* err) override {
    if (!created_) return fail(err, "not created");
    if (exec_is_fatal()) return fail(err, exec_fatal_error().c_str());
    if (icase >= cap_) return fail(err, "case index out of range");
    if (!check_xnl_crown_fatal(err)) return false;
    std::memset(out, 0, kM1NumCounters * sizeof(unsigned long long));
    if (!exec_queue_verify(err)) return false;
    if (!exec_download_xstats(err)) return false;
    if (cap_ == 0) return true;
    std::vector<M1PosCaseState> cs(static_cast<size_t>(cap_));
    if (!d2h(cs.data(), cases(), static_cast<size_t>(cap_) * sizeof(M1PosCaseState), "M1PosCaseState", err)) return false;
    for (int32_t c = 0; c < cap_; ++c) {
      if (icase >= 0 && c != icase) continue;
      for (int32_t i = 0; i < kM1NumCounters; ++i) out[i] += cs[static_cast<size_t>(c)].counters[i];
    }
    return true;
  }
  uint64_t launches() const override { return rep_.launches + rep_.aux_launches; }
  TExecReport report() const override {
    TExecReport r = rep_;
    const UnifiedExecMetrics& m = exec_metrics();
    r.executor = m.executor;
    r.mapping = m.mapping;
    r.layout = m.layout;
    r.profile = m.profile;
    r.queue_succ = m.queue_succ;
    r.arena_table = arena_.table(s_.budget_bytes);
    r.arena_bytes = arena_.planned_bytes();
    r.arena_allocations = arena_.allocations();
    r.arena_late_requests = arena_.late_requests();
    r.slots = m.slots;
    r.slot_high_water = m.slot_high_water;
    r.threads_per_block = m.threads_per_block;
    r.workers = m.workers;
    r.blocks = m.blocks;
    r.residency_blocks = m.residency_blocks;
    r.smem_bytes = m.smem_bytes;
    r.graph_nodes = m.graph_nodes;
    r.graph_device_bytes = m.graph_device_bytes;
    r.seconds_first_launch = m.seconds_first_launch;
    r.seconds_graph_build = m.seconds_graph_build;
    r.seconds_graph_update = m.seconds_graph_update;
    r.h2d_after_create = m.h2d_after_create;
    r.level_chunks = m.level_chunks;
    r.debug_launches = m.debug_launches;
    r.canary_checks = m.canary_checks;
    r.queue_tasks = m.queue_tasks;
    r.queue_atomics = m.queue_atomics;
    r.queue_empty_polls = m.queue_empty_polls;
    r.queue_sweeps = m.queue_sweeps;
    r.queue_failures = m.queue_failures;
    r.queue_first_error = m.queue_first_error;
    return r;
  }
  void destroy() override {
    if (xnl_exec_) xnl_exec_->destroy_graphs();
    if (komen_exec_) komen_exec_->destroy_graphs();
    exec_.destroy_graphs();
    if (stream_) {
      cudaStreamSynchronize(stream_);
      if (xnl_exec_) xnl_exec_->set_stream(nullptr);
      if (komen_exec_) komen_exec_->set_stream(nullptr);
      exec_.set_stream(nullptr);
    }
    xnl_state_.reset();
    xnl_exec_.reset();
    xnl_active_ = false;
    komen_exec_.reset();
    komen_active_ = false;
    host_active_cases_.clear();
    arena_.release();
    if (stream_) {
      cudaStreamDestroy(stream_);
      stream_ = nullptr;
    }
    created_ = false;
    synced_ = false;
    rebind_reserved_ = false;
    resident_sched_token_ = 0;
  }

  bool device_state(const real*& ac2, const real*& cols, void*& stream, std::string* err) const override {
    ac2 = cols = nullptr;
    stream = nullptr;
    if (!check_case(0, err)) return false;
    if (exec_is_fatal()) return fail(err, exec_fatal_error().c_str());
    ac2 = static_cast<const real*>(arena_.ptr(r_ac2_));
    cols = static_cast<const real*>(arena_.ptr(r_cols_));
    stream = static_cast<void*>(stream_);
    return true;
  }

 private:
  int32_t exec_nactive() const { return xnl_active_ ? xnl_exec_->nactive() : (komen_active_ ? komen_exec_->nactive() : exec_.nactive()); }
  const int32_t* exec_case_list_dev() const {
    return xnl_active_ ? xnl_exec_->case_list_dev() : (komen_active_ ? komen_exec_->case_list_dev() : exec_.case_list_dev());
  }
  bool exec_is_fatal() const { return xnl_active_ ? xnl_exec_->is_fatal() : (komen_active_ ? komen_exec_->is_fatal() : exec_.is_fatal()); }
  const std::string& exec_fatal_error() const {
    return xnl_active_ ? xnl_exec_->fatal_error() : (komen_active_ ? komen_exec_->fatal_error() : exec_.fatal_error());
  }
  void exec_latch_fatal(const std::string& m) {
    if (xnl_active_) xnl_exec_->latch_fatal(m);
    else if (komen_active_) komen_exec_->latch_fatal(m);
    else exec_.latch_fatal(m);
  }
  const DeviceCaps& exec_caps() const { return xnl_active_ ? xnl_exec_->caps() : (komen_active_ ? komen_exec_->caps() : exec_.caps()); }
  int32_t exec_helper_threads() const {
    return xnl_active_ ? xnl_exec_->helper_threads() : (komen_active_ ? komen_exec_->helper_threads() : exec_.helper_threads());
  }
  const UnifiedExecMetrics& exec_metrics() const {
    return xnl_active_ ? xnl_exec_->metrics() : (komen_active_ ? komen_exec_->metrics() : exec_.metrics());
  }
  bool exec_queue_verify(std::string* err) {
    return xnl_active_ ? xnl_exec_->queue_verify(err) : (komen_active_ ? komen_exec_->queue_verify(err) : exec_.queue_verify(err));
  }
  bool exec_download_xstats(std::string* err) {
    return xnl_active_ ? xnl_exec_->download_xstats(err)
                       : (komen_active_ ? komen_exec_->download_xstats(err) : exec_.download_xstats(err));
  }
  static bool fail(std::string* err, const char* m) {
    if (err) *err = std::string("m1pos cuda executor: ") + m;
    return false;
  }
  static bool ok(cudaError_t e, const char* what, std::string* err) {
    if (e == cudaSuccess) return true;
    if (err) *err = std::string("m1pos cuda ") + what + ": " + cudaGetErrorString(e);
    return false;
  }
  bool sync_stream(const char* what, std::string* err) const {
    return ok(stream_ ? cudaStreamSynchronize(stream_) : cudaDeviceSynchronize(), what, err);
  }
  bool h2d_async(void* dst, const void* src, size_t bytes, const char* what, std::string* err) {
    if (bytes == 0) return true;
    if (!ok(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, stream_), what, err)) return false;
    ++rep_.h2d_transfers;
    rep_.h2d_bytes += bytes;
    return true;
  }
  bool h2d(void* dst, const void* src, size_t bytes, const char* what, std::string* err) {
    if (bytes == 0) return true;
    if (!ok(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, stream_), what, err) ||
        !ok(cudaStreamSynchronize(stream_), what, err))
      return false;
    ++rep_.h2d_transfers;
    rep_.h2d_bytes += bytes;
    return true;
  }
  bool launch_precompute_dcta_qtl2(int32_t d, std::string* err) {
    if (!stored_qtl2_ || np_ <= 0) return true;
    const DeviceCaps& caps = exec_caps();
    const unsigned bt = static_cast<unsigned>(caps.point_block_threads());
    const unsigned gx = static_cast<unsigned>(np_ < caps.max_grid_x ? np_ : caps.max_grid_x);
    const size_t kp_smem = static_cast<size_t>(msc_) * sizeof(real);
    const int64_t off_pt = static_cast<int64_t>(d) * np_;
    const int32_t m4 = tab_->base.triad.msc4d;
    m1_precompute_dcta_qtl2_kernel<<<gx, bt, kp_smem, stream_>>>(
        np_, msc_, m4, tab_->base.triad.ptriad[1],
        static_cast<const uint8_t*>(arena_.ptr(r_convmask_)) + off_pt,
        static_cast<const real*>(arena_.ptr(r_dep_)) + off_pt,
        static_cast<const real*>(arena_.ptr(r_kwave_)) + off_pt * msc_,
        static_cast<const real*>(arena_.ptr(r_cgo_)) + off_pt * msc_,
        static_cast<const real*>(arena_.ptr(r_qtl1_)),
        static_cast<const int16_t*>(arena_.ptr(r_pis1_)), static_cast<const int16_t*>(arena_.ptr(r_pis2_)),
        static_cast<real*>(arena_.ptr(r_dcta_qtl2_)) + off_pt * static_cast<int64_t>(2 * m4));
    ++rep_.aux_launches;
    return ok(cudaGetLastError(), "precompute DCTA QTL2", err);
  }
  bool d2h(void* dst, const void* src, size_t bytes, const char* what, std::string* err) {
    if (bytes == 0) return true;
    if (!ok(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToHost, stream_), what, err) ||
        !ok(cudaStreamSynchronize(stream_), what, err))
      return false;
    ++rep_.d2h_transfers;
    rep_.d2h_bytes += bytes;
    return true;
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
  M1PosCaseState* cases() { return static_cast<M1PosCaseState*>(arena_.ptr(r_cases_)); }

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
    v.geom = static_cast<const TTaskGeom*>(arena_.ptr(r_geom_[s]));
    v.tstate = static_cast<const TTaskState*>(arena_.ptr(r_tstate_[s]));
    v.cas = (r_cas_ >= 0) ? static_cast<const real*>(arena_.ptr(r_cas_)) : nullptr;
    v.cgo_dep1 = (r_cgo1_ >= 0) ? static_cast<const real*>(arena_.ptr(r_cgo1_)) : (tab_->has_sl ? v.cgo : nullptr);
    v.sl_task = (r_sl_[s] >= 0) ? static_cast<const M1PosSlTask*>(arena_.ptr(r_sl_[s])) : nullptr;
    v.slots = xnl_active_ ? xnl_exec_->slots_ptr() : (komen_active_ ? komen_exec_->slots_ptr() : exec_.slots_ptr());
    v.npoint = np_;
    v.mdc = mdc_;
    v.msc = msc_;
    v.nbins = nb_;
    v.ntasks = (ndepth_ > 1) ? base_ntasks_[s] : static_cast<int32_t>(tab_->t.level_geom[s].size());
    v.sweep = s;
    v.ncols_dev = ncols_;
    v.slot_stride = xnl_active_ ? xnl_exec_->slot_stride() : (komen_active_ ? komen_exec_->slot_stride() : exec_.slot_stride());
    v.slot_guard = xnl_active_ ? xnl_exec_->slot_guard() : (komen_active_ ? komen_exec_->slot_guard() : exec_.slot_guard());
    v.smem_reals = smem_reals_;
    // Extended fast-path views
    v.cloc = (r_cloc_ >= 0) ? static_cast<const real*>(arena_.ptr(r_cloc_)) : nullptr;
    v.cgo_div_cloc = (r_ca_ >= 0) ? static_cast<const real*>(arena_.ptr(r_ca_)) : nullptr;
    v.dcta_qtl2 = (r_dcta_qtl2_ >= 0) ? static_cast<const real*>(arena_.ptr(r_dcta_qtl2_)) : nullptr;
    v.dev_self = static_cast<const M1PosFastViews*>(arena_.ptr(r_views_)) + s;
    v.smem_ndir = smem_ndir_;
    v.smem_hdr_reals = smem_hdr_reals_;
    v.smem_ovl_reals = smem_ovl_reals_;
    v.smem_planes = smem_planes_;
    v.smem_otf_off = smem_otf_off_;
    v.nl_tmp_off = nl_tmp_off_;
    v.lta_buf_off = lta_buf_off_;
    v.cttmp_hdr_off = cttmp_hdr_off_;
    if (xnl_active_ && xnl_state_) {
      v.xnl_memnl4.memnl4 = static_cast<const real*>(arena_.ptr(r_memnl4_));
      v.xnl_memnl4.case_stride = static_cast<int64_t>(np_) * nb_;
      v.xnl_memnl4.generation = xnl_state_->generation;
      v.xnl_memnl4.iquad = last_mp_.iquad;
      v.xnl_memnl4.mode = phys::xnl::XnlMode::kStrict;
      v.xnl_memnl4.active = (last_mp_.iquad == 51 || last_mp_.iquad == 52 || last_mp_.iquad == 53);
      v.xnl_expected_gen = xnl_state_->force_stale_gen ? (xnl_state_->generation + 99ull) : xnl_state_->generation;
      v.xnl_crown_mutant = xnl_state_->crown_mutant;
      v.xnl_pt_gen = xnl_state_->d_pt_gen;
    }
    return v;
  }

  TExecSpec s_{};
  const M1PosTables* tab_ = nullptr;
  M1PosExecOptions opt_{};
  int32_t np_ = 0, mdc_ = 0, msc_ = 0, nb_ = 0, cap_ = 0, ncols_ = kNumCols, nforcing_ = 1, ndepth_ = 1, smem_reals_ = 0;
  int32_t base_ntasks_[4] = {0, 0, 0, 0};
  int32_t eff_slot_reals_ = 0, smem_ndir_ = 0, smem_hdr_reals_ = 0, smem_ovl_reals_ = 0, smem_planes_ = 0;
  int32_t smem_otf_off_ = -1, nl_tmp_off_ = 0, lta_buf_off_ = -1, cttmp_hdr_off_ = -1;
  int32_t conv_wpb_ = 1;
  size_t conv_smem_per_warp_ = 0;
  bool use_conv_smem_ = false;
  bool created_ = false, synced_ = false, stored_qtl2_ = false, no_dia_active_ = false, smem_tile_ = false, rebind_reserved_ = false,
       xnl_active_ = false, komen_active_ = false;
  M1PosParams last_mp_{};
  int32_t last_iter_ = 1;
  std::vector<int32_t> host_active_cases_;
  uint64_t resident_sched_token_ = 0;  // M1PosTables::sched_token of the schedule resident on the device (0 = unknown)
  int64_t sched_rebinds_kept_ = 0;
  uint64_t graph_updates_ = 0, graph_rebuilds_ = 0;
  cudaStream_t stream_ = nullptr;
  cudaError_t alloc_err_ = cudaSuccess;  // exact cudaMalloc status of the arena commit (device_alloc ctx; A6)
  Arena arena_;
  CudaExecutor<PointFn, M1PosFastViews, L, ActiveFpProfile, SmemPointFn, SplitBPointFn> exec_;
  std::unique_ptr<XnlExecT> xnl_exec_;
  std::unique_ptr<KomenExecT> komen_exec_;
  std::unique_ptr<M1PosXnlCudaState> xnl_state_;
  int r_ac2_ = -1, r_ac1_ = -1, r_memnl4_ = -1, r_cols_ = -1, r_cases_ = -1, r_convhist_ = -1, r_convsum_ = -1, r_convmask_ = -1;
  int r_dep_ = -1, r_kwave_ = -1, r_cgo_ = -1, r_sinh2_ = -1, r_cloc_ = -1, r_ca_ = -1, r_spec_ = -1;
  int r_sbot_ = -1, r_frcoef_ = -1, r_coslat_ = -1, r_tanlat_ = -1, r_cas_ = -1, r_cgo1_ = -1;
  int r_wpt_ = -1, r_dirdis_ = -1, r_fzh_ = -1, r_fzp_ = -1, r_fzf_ = -1;
  int r_af11_ = -1, r_qtl1_ = -1, r_pis1_ = -1, r_pis2_ = -1, r_lta_ = -1, r_dcta_qtl2_ = -1, r_mom_ = -1, r_views_ = -1;
  int r_geom_[4] = {-1, -1, -1, -1}, r_tstate_[4] = {-1, -1, -1, -1}, r_sl_[4] = {-1, -1, -1, -1};
  int r_bpt_idx_ = -1, r_bpt_vals_ = -1;
  int32_t max_bpts_ = 0;
  std::vector<ConvCaseSummary> conv_sum_stage_;
  std::vector<real> delhs_stage_, deltm_stage_;
  TExecReport rep_{};
};

}  // namespace

#if SWG_M1POS_MUTANTS
std::unique_ptr<M1PosExec> make_m1pos_exec_cuda_mut(M1PosMode mode) {
  switch (mode) {
    case kM1ModeAdddis: return std::make_unique<CudaM1PosExec<true, kM1ModeAdddis>>();
    case kM1ModeWcapProd: return std::make_unique<CudaM1PosExec<true, kM1ModeWcapProd>>();
    case kM1ModeFast:
    default: return std::make_unique<CudaM1PosExec<true, kM1ModeFast>>();
  }
}
#else
std::unique_ptr<M1PosExec> make_m1pos_exec_cuda(M1PosMode mode) {
  switch (mode) {
    case kM1ModeAdddis: return std::make_unique<CudaM1PosExec<false, kM1ModeAdddis>>();
    case kM1ModeWcapProd: return std::make_unique<CudaM1PosExec<false, kM1ModeWcapProd>>();
    case kM1ModeFast:
    default: return std::make_unique<CudaM1PosExec<false, kM1ModeFast>>();
  }
}

bool m1pos_cuda_create_stream_rebindable(M1PosExec* exec, const TExecSpec& spec, const M1PosTables& tab, const M1PosExecOptions& opt,
                                         int32_t max_bpts, std::string* err) {
  if (!exec) {
    if (err) *err = "m1pos cuda rebind: null executor";
    return false;
  }
  return exec->create_m1pos_rebindable(spec, tab, opt, max_bpts, err);
}

bool m1pos_cuda_upload_state_sparse(M1PosExec* exec, int32_t icase, const int32_t* bpt_k0, const real* bpt_vals,
                                    int32_t nbpt, std::string* err) {
  if (!exec) {
    if (err) *err = "m1pos cuda sparse_upload: null executor";
    return false;
  }
  return exec->upload_state_sparse(icase, bpt_k0, bpt_vals, nbpt, err);
}

bool m1pos_cuda_rebind_tables(M1PosExec* exec, const M1PosTables& tab, std::string* err) {
  if (!exec) {
    if (err) *err = "m1pos cuda rebind: null executor";
    return false;
  }
  return exec->rebind_tables(tab, err);
}

bool m1pos_cuda_bind_thread(const M1PosExec* exec, std::string* err) {
  if (!exec) {
    if (err) *err = "m1pos cuda bind_thread: null executor";
    return false;
  }
  return exec->bind_thread(err);
}

bool m1pos_cuda_clear_state(M1PosExec* exec, std::string* err) {
  if (!exec) {
    if (err) *err = "m1pos cuda clear_state: null executor";
    return false;
  }
  return exec->clear_state(err);
}

bool m1pos_cuda_roi_view(const M1PosExec* exec, int32_t icase, int32_t jqb, int32_t jdsxs, int32_t jubot, void** out_stream,
                         const float** out_ac2, const float** out_dep2, const float** out_qb, const float** out_dsxs,
                         const float** out_ubot, std::string* err) {
  if (!exec) {
    if (err) *err = "m1pos cuda roi_view: null executor";
    return false;
  }
  return exec->roi_view(icase, jqb, jdsxs, jubot, out_stream, out_ac2, out_dep2, out_qb, out_dsxs, out_ubot, err);
}

bool m1pos_cuda_upload_state_sparse_async(M1PosExec* exec, int32_t icase, const int32_t* bpt_k0, const real* bpt_vals,
                                          int32_t nbpt, std::string* err) {
  if (!exec) {
    if (err) *err = "m1pos cuda sparse_upload_async: null executor";
    return false;
  }
  return exec->upload_state_sparse_async(icase, bpt_k0, bpt_vals, nbpt, err);
}

bool m1pos_cuda_upload_depth_slot_async(M1PosExec* exec, int32_t icase, const M1PosDepthSlotUpload& u, std::string* err) {
  if (!exec) {
    if (err) *err = "m1pos cuda upload_depth_slot_async: null executor";
    return false;
  }
  return exec->upload_depth_slot_ptrs(icase, u, /*do_sync=*/false, err);
}

bool m1pos_cuda_upload_forcing_async(M1PosExec* exec, int32_t icase, const M1PosForcingUpload& u, std::string* err) {
  if (!exec) {
    if (err) *err = "m1pos cuda upload_forcing_async: null executor";
    return false;
  }
  return exec->upload_forcing_ptrs(icase, u, /*do_sync=*/false, err);
}

bool m1pos_cuda_upload_m1cols_async(M1PosExec* exec, int32_t icase, const real* cols, std::string* err) {
  if (!exec) {
    if (err) *err = "m1pos cuda upload_m1cols_async: null executor";
    return false;
  }
  return exec->upload_m1cols_async(icase, cols, err);
}

bool m1pos_cuda_stream_sync(const M1PosExec* exec, std::string* err) {
  if (!exec) {
    if (err) *err = "m1pos cuda stream_sync: null executor";
    return false;
  }
  return exec->sync_exec_stream(err);
}

bool m1pos_cuda_host_alloc(size_t bytes, void** out, std::string* err) {
  if (!out) return false;
  *out = nullptr;
  if (bytes == 0) return true;
  const cudaError_t e = cudaHostAlloc(out, bytes, cudaHostAllocDefault);
  if (e != cudaSuccess) {
    if (err) *err = std::string("m1pos cudaHostAlloc: ") + cudaGetErrorString(e);
    return false;
  }
  return true;
}

void m1pos_cuda_host_free(void* ptr) {
  if (ptr) cudaFreeHost(ptr);
}

bool m1pos_cuda_device_sync(std::string* err) {
  const cudaError_t e = cudaDeviceSynchronize();
  if (e != cudaSuccess) {
    if (err) *err = std::string("m1pos cudaDeviceSynchronize: ") + cudaGetErrorString(e);
    return false;
  }
  return true;
}
#endif

}  // namespace swg
