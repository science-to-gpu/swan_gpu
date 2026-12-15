// ADR-0008 Single-TU Release CUDA Instantiation of Xnl2RingCudaAdapter (kMutants = false ONLY!).
//
// Compiled ONCE into swgcore, swgcore_val, and swgcore_prod with --fmad=false and
// -Xptxas=-warn-spills,-warn-lmem-usage,-Werror -> ZERO mutant kernels in release DSOs,
// ZERO duplicate symbols across static/shared libraries, <= 64 regs & 0 spills on sm_61 & sm_120.
#include "phys/xnl/xnl_2ring_adapter.h"

#include <cuda_runtime.h>

#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include "core/device_caps.h"
#include "phys/xnl/xnl_2ring_cuda.cuh"

namespace swg {
namespace phys {
namespace xnl {

struct Xnl2RingCudaState {
  uint8_t* d_slab = nullptr;
  size_t d_slab_bytes = 0u;
  XnlRingPlanView d_view{};
  uint32_t* d_crown_events_or = nullptr;
  DeviceCaps caps{};
  bool caps_valid = false;
  bool allow_mutants = false;
  int32_t cfg_mutant_override = kXnlCrownMutNone;
  const uint8_t* d_work_eligible = nullptr;

  ~Xnl2RingCudaState() { release(); }

  void release() {
    if (d_slab) {
      cudaFree(d_slab);
      d_slab = nullptr;
    }
    if (d_crown_events_or) {
      cudaFree(d_crown_events_or);
      d_crown_events_or = nullptr;
    }
    d_slab_bytes = 0u;
    d_view = XnlRingPlanView{};
    caps_valid = false;
    allow_mutants = false;
    cfg_mutant_override = kXnlCrownMutNone;
    d_work_eligible = nullptr;
  }
};

Xnl2RingCudaAdapter::~Xnl2RingCudaAdapter() { release(); }

void Xnl2RingCudaAdapter::release() {
  if (state_) {
    delete state_;
    state_ = nullptr;
  }
}

bool Xnl2RingCudaAdapter::ready() const noexcept {
  return state_ != nullptr && state_->d_slab != nullptr;
}

size_t Xnl2RingCudaAdapter::device_allocated_bytes() const noexcept {
  return state_ ? state_->d_slab_bytes : 0u;
}

void Xnl2RingCudaAdapter::set_cfg_mutant_override(int32_t mut) noexcept {
  if (state_) state_->cfg_mutant_override = mut;
}

void Xnl2RingCudaAdapter::set_work_eligible(const uint8_t* d_work_eligible) noexcept {
  if (state_) state_->d_work_eligible = d_work_eligible;
}

XnlPlanStatus Xnl2RingCudaAdapter::init_from_host_plan(const XnlRingPlanHost& host_plan, bool allow_mutants,
                                                       size_t max_vram_bytes, std::string* err) {
  release();
  if (host_plan.cfg.iq_search != 0) {
    if (err) *err = "Xnl2RingCudaAdapter: iq_search != 0 refused fail-closed (L0314)";
    return XnlPlanStatus::kRefusedSearchGrid;
  }
  if (!xnl_crown_strict_admissible(host_plan.cfg) || host_plan.empty()) {
    if (err) *err = "Xnl2RingCudaAdapter: inadmissible or empty XnlRingPlanHost";
    return XnlPlanStatus::kInvalidConfig;
  }

  if (host_plan.nkq <= 1 || host_plan.naq <= 1 || host_plan.nkq > 255 || host_plan.naq > 255) {
    if (err) *err = "Xnl2RingCudaAdapter: invalid nkq/naq dimensions";
    return XnlPlanStatus::kInvalidConfig;
  }
  const size_t nkq_u = static_cast<size_t>(host_plan.nkq);
  const size_t naq_u = static_cast<size_t>(host_plan.naq);
  const auto& bsh = host_plan.base_spec_host;
  if (bsh.q_f.size() != nkq_u || bsh.q_df.size() != nkq_u || bsh.q_sig.size() != nkq_u || bsh.q_dsig.size() != nkq_u ||
      bsh.q_k.size() != nkq_u || bsh.q_dk.size() != nkq_u || bsh.q_kpow.size() != nkq_u || bsh.q_cg.size() != nkq_u ||
      host_plan.sigma_in_and_delta.size() != nkq_u + 1u || bsh.q_sk.size() != nkq_u + 1u ||
      bsh.q_a.size() != naq_u || bsh.q_ad.size() != naq_u || host_plan.ibeta_tab.size() != naq_u ||
      host_plan.row_ring_offset.size() != host_plan.tables.size() * (nkq_u + 1u)) {
    if (err) *err = "Xnl2RingCudaAdapter: host plan array size mismatch";
    return XnlPlanStatus::kInvalidConfig;
  }

  const size_t need = host_plan.device_bytes();
  if (need == 0u || need > std::numeric_limits<size_t>::max() - sizeof(uint32_t)) {
    if (err) *err = "Xnl2RingCudaAdapter: invalid device_bytes";
    return XnlPlanStatus::kInvalidConfig;
  }
  const size_t total_need = need + sizeof(uint32_t);
  if (max_vram_bytes > 0u && total_need > max_vram_bytes) {
    if (err) *err = "Xnl2RingCudaAdapter: resident 2-Ring slab exceeds max_vram_bytes";
    return XnlPlanStatus::kVramBudgetExceeded;
  }

  size_t free_b = 0u, total_b = 0u;
  if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
    constexpr size_t kHeadroom = 32u * 1024u * 1024u;
    if (free_b <= kHeadroom || total_need > (free_b - kHeadroom)) {
      if (err) *err = "Xnl2RingCudaAdapter: insufficient free VRAM for 2-Ring slab";
      return XnlPlanStatus::kVramBudgetExceeded;
    }
  }

  DeviceCaps caps{};
  if (!xnl_query_device_caps(-1, &caps)) {
    if (err) *err = "Xnl2RingCudaAdapter: failed to query CUDA DeviceCaps";
    return XnlPlanStatus::kRuntimeError;
  }

  // Astra A4 (RAII exception safety): allocate owning state FIRST and attach every device buffer immediately!
  std::unique_ptr<Xnl2RingCudaState> st = std::make_unique<Xnl2RingCudaState>();
  // Stage ONE contiguous 16-byte-aligned host slab for ONE H2D transfer (fast startup S1, zero loop alloc!).
  std::vector<uint8_t> h_slab(need, 0u);

  const cudaError_t e_slab = cudaMalloc(&st->d_slab, need);
  if (e_slab != cudaSuccess) {
    if (err) *err = std::string("Xnl2RingCudaAdapter: cudaMalloc slab failed: ") + cudaGetErrorString(e_slab);
    return XnlPlanStatus::kVramBudgetExceeded;
  }
  st->d_slab_bytes = need;

  const cudaError_t e_ev = cudaMalloc(&st->d_crown_events_or, sizeof(uint32_t));
  if (e_ev != cudaSuccess) {
    if (err) *err = std::string("Xnl2RingCudaAdapter: cudaMalloc crown_events failed: ") + cudaGetErrorString(e_ev);
    return XnlPlanStatus::kVramBudgetExceeded;
  }
  if (cudaMemset(st->d_crown_events_or, 0, sizeof(uint32_t)) != cudaSuccess) {
    if (err) *err = "Xnl2RingCudaAdapter: cudaMemset crown_events failed";
    return XnlPlanStatus::kRuntimeError;
  }

  // Astra A3: overflow-safe slab bounds validation BEFORE every memcpy and cudaMemcpy!
  size_t off = 0u;
  bool stage_ok = true;
  auto stage = [&](const auto& vec) -> const typename std::decay_t<decltype(vec)>::value_type* {
    using T = typename std::decay_t<decltype(vec)>::value_type;
    if (!stage_ok) return nullptr;
    if (vec.empty()) return nullptr;
    if (vec.size() > (std::numeric_limits<size_t>::max() / sizeof(T))) {
      stage_ok = false;
      return nullptr;
    }
    const size_t bytes = vec.size() * sizeof(T);
    if (bytes > std::numeric_limits<size_t>::max() - 15u) {
      stage_ok = false;
      return nullptr;
    }
    const size_t aligned = plan_detail::align_up_16(bytes);
    if (off > need || aligned > need - off || bytes > need - off) {
      stage_ok = false;
      return nullptr;
    }
    std::memcpy(h_slab.data() + off, vec.data(), bytes);
    const T* dptr = reinterpret_cast<const T*>(st->d_slab + off);
    off += aligned;
    return dptr;
  };

  XnlRingPlanView dv = host_plan.view();
  dv.base_spec.q_f = stage(host_plan.base_spec_host.q_f);
  dv.base_spec.q_df = stage(host_plan.base_spec_host.q_df);
  dv.base_spec.q_sig = stage(host_plan.base_spec_host.q_sig);
  dv.base_spec.q_dsig = stage(host_plan.base_spec_host.q_dsig);
  dv.base_spec.q_k = stage(host_plan.base_spec_host.q_k);
  dv.base_spec.q_dk = stage(host_plan.base_spec_host.q_dk);
  dv.base_spec.q_kpow = stage(host_plan.base_spec_host.q_kpow);
  dv.base_spec.q_cg = stage(host_plan.base_spec_host.q_cg);
  dv.base_spec.q_xk = stage(host_plan.sigma_in_and_delta);
  dv.base_spec.q_sk = stage(host_plan.base_spec_host.q_sk);
  dv.base_spec.q_a = stage(host_plan.base_spec_host.q_a);
  dv.base_spec.q_ad = stage(host_plan.base_spec_host.q_ad);

  dv.tables = stage(host_plan.tables);
  dv.rings = stage(host_plan.rings);
  dv.classes = stage(host_plan.classes);
  dv.records = stage(host_plan.records);
  dv.ibeta_tab = stage(host_plan.ibeta_tab);
  dv.row_ring_offset = stage(host_plan.row_ring_offset);

  if (!stage_ok || off > need) {
    if (err) *err = "Xnl2RingCudaAdapter: slab bounds overflow while staging resident 2-Ring plan";
    return XnlPlanStatus::kRuntimeError;
  }

  const cudaError_t e_cp = cudaMemcpy(st->d_slab, h_slab.data(), need, cudaMemcpyHostToDevice);
  if (e_cp != cudaSuccess) {
    if (err) *err = std::string("Xnl2RingCudaAdapter: H2D slab copy failed: ") + cudaGetErrorString(e_cp);
    return XnlPlanStatus::kRuntimeError;
  }

  st->d_view = dv;
  st->caps = caps;
  st->caps_valid = true;
  st->allow_mutants = allow_mutants;
  state_ = st.release();
  return XnlPlanStatus::kOk;
}

XnlPlanStatus Xnl2RingCudaAdapter::reset_crown_events(void* stream_or_null, std::string* err) {
  if (!state_ || !state_->d_crown_events_or) return XnlPlanStatus::kOk;
  const cudaStream_t stream = static_cast<cudaStream_t>(stream_or_null);
  const cudaError_t e = cudaMemsetAsync(state_->d_crown_events_or, 0, sizeof(uint32_t), stream);
  if (e != cudaSuccess) {
    if (err) *err = std::string("Xnl2RingCudaAdapter::reset_crown_events failed: ") + cudaGetErrorString(e);
    return XnlPlanStatus::kRuntimeError;
  }
  return XnlPlanStatus::kOk;
}

XnlPlanStatus Xnl2RingCudaAdapter::fetch_crown_events(uint32_t* out_mask, void* stream_or_null,
                                                      std::string* err) const {
  if (!out_mask) return XnlPlanStatus::kRuntimeError;
  *out_mask = kXnlCrownNone;
  if (!state_ || !state_->d_crown_events_or) return XnlPlanStatus::kOk;
  const cudaStream_t stream = static_cast<cudaStream_t>(stream_or_null);
  if (stream != nullptr) {
    const cudaError_t es = cudaStreamSynchronize(stream);
    if (es != cudaSuccess) {
      if (err) *err = std::string("Xnl2RingCudaAdapter::fetch_crown_events sync: ") + cudaGetErrorString(es);
      return XnlPlanStatus::kRuntimeError;
    }
  }
  const cudaError_t e = cudaMemcpy(out_mask, state_->d_crown_events_or, sizeof(uint32_t), cudaMemcpyDeviceToHost);
  if (e != cudaSuccess) {
    if (err) *err = std::string("Xnl2RingCudaAdapter::fetch_crown_events d2h: ") + cudaGetErrorString(e);
    return XnlPlanStatus::kRuntimeError;
  }
  return XnlPlanStatus::kOk;
}

XnlPlanStatus Xnl2RingCudaAdapter::eval(const XnlHoistLaunchArgs& args, void* stream_or_null, std::string* err) {
  if (!state_ || !state_->d_slab) {
    if (err) *err = "Xnl2RingCudaAdapter::eval: uninitialized";
    return XnlPlanStatus::kRuntimeError;
  }
  if (args.n_work <= 0) return XnlPlanStatus::kOk;

  XnlHoistLaunchArgs a = args;
  const int32_t eff_mut = (a.mutant != kXnlCrownMutNone) ? a.mutant : state_->cfg_mutant_override;
  const bool want_val_kernel = (eff_mut != kXnlCrownMutNone) &&
                               (eff_mut != kXnlMutFilnl3DropDiag) &&
                               (eff_mut != kXnlCrownMutSilentFast) &&
                               (eff_mut != kXnlCrownMutDropPreRescale) &&
                               (eff_mut != kXnlCrownMutSkipBndStrip) &&
                               (eff_mut != kXnlCrownMutStaleGen);
  if (want_val_kernel) {
    if (!state_->allow_mutants || !xnl_2ring_cuda_launch_val_impl) {
      if (err) *err = "Xnl2RingCudaAdapter: XNL mutants are compiled out of release build";
      return XnlPlanStatus::kRuntimeError;
    }
    a.mutant = eff_mut;
    return xnl_2ring_cuda_launch_val_impl(state_->d_view, a, &state_->caps, state_->d_work_eligible,
                                          state_->d_crown_events_or, stream_or_null, err);
  }

  // Release fast path: kMutants = false ALWAYS!
  a.mutant = kXnlCrownMutNone;
  const cudaStream_t stream = static_cast<cudaStream_t>(stream_or_null);
  const XnlPlanStatus st = xnl_hoist_launch_2ring_tuned<false, false>(
      state_->d_view, a, stream, 0, false, nullptr, nullptr, nullptr,
      state_->caps_valid ? &state_->caps : nullptr, state_->d_work_eligible, state_->d_crown_events_or);
  if (st != XnlPlanStatus::kOk && err) {
    *err = "Xnl2RingCudaAdapter::eval launch failed (status=" + std::to_string(static_cast<int32_t>(st)) + ")";
  }
  return st;
}

XnlPlanStatus Xnl2RingCudaAdapter::eval_hook(const XnlHoistLaunchArgs& args, void* backend_ctx,
                                             void* stream_or_null, std::string* err) {
  if (!backend_ctx) {
    if (err) *err = "Xnl2RingCudaAdapter::eval_hook: null backend_ctx";
    return XnlPlanStatus::kRuntimeError;
  }
  return static_cast<Xnl2RingCudaAdapter*>(backend_ctx)->eval(args, stream_or_null, err);
}

}  // namespace xnl
}  // namespace phys
}  // namespace swg
