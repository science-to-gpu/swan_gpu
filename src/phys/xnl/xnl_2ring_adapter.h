// ADR-0008 Unified Typed 2-Ring SMEM Adapter (CPU + CUDA, Single-TU CUDA Instantiation).
//
// Authority:
//   docs/adr/ADR-0008-exact-xnl-wrt-gpu.md
//   docs/consortium/XNL_WRT_RESOLUTION.md
//   src/phys/xnl/xnl_plan_contract.h (frozen)
//
// Closes Standing Critique #10 P0 #3 integration-seam invariants:
//   - Owns resident 2-Ring device slab lifetime via RAII (uploaded ONCE per case/session in ONE contiguous
//     16-byte-aligned slab, ZERO cudaMalloc in solve loop, cleanly freed on teardown).
//   - Single-TU CUDA instantiation: release DSOs (libswg_host.so, libswg_host_prod.so) compile ONLY
//     kMutants=false (ZERO mutant symbols/kernels); validation targets link swg_xnl_val providing the
//     kMutants=true weak implementation -> ZERO duplicate symbols across all static/shared libs.
//   - Explicit separate XnlCrownEvent telemetry (kXnlCrown2RingRan / kXnlCrownPullPFallback /
//     kXnlCrownDeadTailElided / kXnlCrownNonFiniteGuard) — ZERO bitfield collision with legacy XnlEvent!
//   - Explicit per-work eligibility array (uint8_t: 1=eligible, 0=skip) — ZERO negative-scale ambiguity!
#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "phys/xnl/xnl_2ring.h"
#include "phys/xnl/xnl_plan_build.h"
#include "phys/xnl/xnl_plan_contract.h"

namespace swg {
namespace phys {
namespace xnl {

// =========================================================================================================
// 1. CPU 2-Ring Adapter (default strict Mode-1 CPU backend for BOTH S2 and M1-POS; zero transpose!)
// =========================================================================================================
struct Xnl2RingCpuAdapter {
  const XnlRingPlanHost* plan = nullptr;
  XnlRingPlanView plan_view{};
  std::vector<real> scratch;
  int32_t cfg_mutant_override = kXnlCrownMutNone;  // legacy XnlMutant (1..14) override when kMutants==true
  bool use_pullp = false;
  uint32_t crown_events_or = kXnlCrownNone;

  XnlPlanStatus init(const XnlRingPlanHost* host_plan, bool force_pullp = false,
                     std::string* err = nullptr) {
    plan = nullptr;
    plan_view = XnlRingPlanView{};
    scratch.clear();
    crown_events_or = kXnlCrownNone;
    use_pullp = force_pullp;
    if (!host_plan || host_plan->empty()) {
      if (err) *err = "Xnl2RingCpuAdapter::init: null or empty XnlRingPlanHost";
      return XnlPlanStatus::kInvalidConfig;
    }
    if (host_plan->cfg.iq_search != 0) {
      if (err) *err = "Xnl2RingCpuAdapter::init: iq_search != 0 refused (L0314)";
      return XnlPlanStatus::kRefusedSearchGrid;
    }
    if (!xnl_crown_strict_admissible(host_plan->cfg)) {
      if (err) *err = "Xnl2RingCpuAdapter::init: inadmissible XnlConfig";
      return XnlPlanStatus::kInvalidConfig;
    }
    plan = host_plan;
    plan_view = plan->view();
    const int32_t need_reals = use_pullp
        ? xnl_pullp_scratch_reals(plan_view.nkq, plan_view.naq)
        : xnl_2ring_scratch_reals(plan_view.nkq, plan_view.naq, plan_view.max_ring_classes);
    scratch.assign(static_cast<size_t>(need_reals > 0 ? need_reals : 1), real(0.0f));
    return XnlPlanStatus::kOk;
  }

  void reset_crown_events() noexcept { crown_events_or = kXnlCrownNone; }
  uint32_t crown_events() const noexcept { return crown_events_or; }

  template <bool kMutants>
  XnlPlanStatus eval(const XnlHoistLaunchArgs& args, std::string* err) {
    if (!plan || plan->empty()) {
      if (err) *err = "Xnl2RingCpuAdapter::eval: uninitialized";
      return XnlPlanStatus::kRuntimeError;
    }
    if (args.n_work <= 0) return XnlPlanStatus::kOk;
    if (plan_view.n_tables == 0 || scratch.empty()) {
      const XnlPlanStatus ist = init(plan, use_pullp, err);
      if (ist != XnlPlanStatus::kOk) return ist;
    }
    XnlHoistLaunchArgs a = args;
    if constexpr (kMutants) {
      if (a.mutant == kXnlCrownMutNone && cfg_mutant_override != kXnlCrownMutNone) {
        a.mutant = cfg_mutant_override;
      }
    } else {
      a.mutant = kXnlCrownMutNone;
    }
    const XnlPlanStatus st = xnl_hoist_eval_cpu<kMutants>(
        plan_view, a, scratch.data(), use_pullp, nullptr, nullptr, &crown_events_or);
    if (st != XnlPlanStatus::kOk && err) {
      *err = "Xnl2RingCpuAdapter::eval failed (status=" + std::to_string(static_cast<int32_t>(st)) + ")";
    }
    return st;
  }

  template <bool kMutants>
  static XnlPlanStatus eval_hook(const XnlHoistLaunchArgs& args, void* backend_ctx,
                                 void* /*stream_or_null*/, std::string* err) {
    if (!backend_ctx) {
      if (err) *err = "Xnl2RingCpuAdapter::eval_hook: null backend_ctx";
      return XnlPlanStatus::kRuntimeError;
    }
    return static_cast<Xnl2RingCpuAdapter*>(backend_ctx)->eval<kMutants>(args, err);
  }
};

// =========================================================================================================
// 2. CUDA 2-Ring Adapter (opaque PIMPL, compiled in ONE TU per library -> zero duplicate symbols!)
//    - Release builds link xnl_2ring_adapter_cuda.cu ONLY (kMutants=false, 0 mutant kernels in release DSOs!).
//    - Validation builds additionally link swg_xnl_val (xnl_2ring_adapter_val_cuda.cu, kMutants=true).
// =========================================================================================================
struct Xnl2RingCudaState;

class Xnl2RingCudaAdapter {
 public:
  Xnl2RingCudaAdapter() = default;
  ~Xnl2RingCudaAdapter();
  Xnl2RingCudaAdapter(const Xnl2RingCudaAdapter&) = delete;
  Xnl2RingCudaAdapter& operator=(const Xnl2RingCudaAdapter&) = delete;

  // Upload host_plan ONCE into ONE contiguous 16-byte-aligned device slab (zero in-loop cudaMalloc!).
  XnlPlanStatus init_from_host_plan(const XnlRingPlanHost& host_plan, bool allow_mutants,
                                    size_t max_vram_bytes, std::string* err);
  void release();
  bool ready() const noexcept;
  size_t device_allocated_bytes() const noexcept;

  // Optional legacy XnlMutant override (1..14) when allow_mutants==true in validation builds.
  void set_cfg_mutant_override(int32_t mut) noexcept;

  // Optional per-work eligibility array on device (1=eligible, 0=skip without touching MEMNL4).
  void set_work_eligible(const uint8_t* d_work_eligible) noexcept;

  // Reset / fetch device-verified XnlCrownEvent bitmask (SEPARATE from legacy XnlEvent!).
  XnlPlanStatus reset_crown_events(void* stream_or_null, std::string* err);
  XnlPlanStatus fetch_crown_events(uint32_t* out_mask, void* stream_or_null, std::string* err) const;

  // Execute 2-Ring SMEM (or automatic Pull-P fallback if SMEM > DeviceCaps) on stream.
  XnlPlanStatus eval(const XnlHoistLaunchArgs& args, void* stream_or_null, std::string* err);
  static XnlPlanStatus eval_hook(const XnlHoistLaunchArgs& args, void* backend_ctx,
                                 void* stream_or_null, std::string* err);

 private:
  Xnl2RingCudaState* state_ = nullptr;
};

// Weak validation-only hook implemented ONLY in xnl_2ring_adapter_val_cuda.cu (swg_xnl_val).
// Resolves to nullptr in shipped release DSOs (libswg_host.so, libswg_host_prod.so) -> 0 mutant code!
XnlPlanStatus xnl_2ring_cuda_launch_val_impl(const XnlRingPlanView& plan, const XnlHoistLaunchArgs& args,
                                             const void* caps_ptr, const uint8_t* d_work_eligible,
                                             uint32_t* d_crown_events_or, void* stream_or_null,
                                             std::string* err) __attribute__((weak));

// Helper: returns true iff `mutant` affects XnlRingPlanHost build (locus/dead-tail/first-raw-depth).
inline bool xnl_mutant_affects_plan_build(int32_t mutant) noexcept {
  return (mutant == kXnlMutWrtBiasWebb) || (mutant == kXnlMutWrtBiasHh) ||
         (mutant == kXnlMutWrtForceDeepDisp) || (mutant == kXnlMutWrtDisableFilt) ||
         (mutant == kXnlCrownMutDeadTailOneEnd) || (mutant == kXnlCrownMutSwapFirstRawDepth);
}

}  // namespace xnl
}  // namespace phys
}  // namespace swg
