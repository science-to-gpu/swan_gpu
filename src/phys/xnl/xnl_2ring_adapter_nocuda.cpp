// ADR-0008 CPU-only stub for Xnl2RingCudaAdapter when built without SWG_CUDA.
#include "phys/xnl/xnl_2ring_adapter.h"

namespace swg {
namespace phys {
namespace xnl {

struct Xnl2RingCudaState {};

Xnl2RingCudaAdapter::~Xnl2RingCudaAdapter() { release(); }
void Xnl2RingCudaAdapter::release() {
  if (state_) {
    delete state_;
    state_ = nullptr;
  }
}
bool Xnl2RingCudaAdapter::ready() const noexcept { return false; }
size_t Xnl2RingCudaAdapter::device_allocated_bytes() const noexcept { return 0u; }
void Xnl2RingCudaAdapter::set_cfg_mutant_override(int32_t) noexcept {}
void Xnl2RingCudaAdapter::set_work_eligible(const uint8_t*) noexcept {}

XnlPlanStatus Xnl2RingCudaAdapter::init_from_host_plan(const XnlRingPlanHost&, bool, size_t, std::string* err) {
  if (err) *err = "Xnl2RingCudaAdapter: CUDA backend not compiled";
  return XnlPlanStatus::kRuntimeError;
}

XnlPlanStatus Xnl2RingCudaAdapter::reset_crown_events(void*, std::string*) { return XnlPlanStatus::kOk; }

XnlPlanStatus Xnl2RingCudaAdapter::fetch_crown_events(uint32_t* out_mask, void*, std::string*) const {
  if (out_mask) *out_mask = kXnlCrownNone;
  return XnlPlanStatus::kOk;
}

XnlPlanStatus Xnl2RingCudaAdapter::eval(const XnlHoistLaunchArgs&, void*, std::string* err) {
  if (err) *err = "Xnl2RingCudaAdapter: CUDA backend not compiled";
  return XnlPlanStatus::kRuntimeError;
}

XnlPlanStatus Xnl2RingCudaAdapter::eval_hook(const XnlHoistLaunchArgs&, void*, void*, std::string* err) {
  if (err) *err = "Xnl2RingCudaAdapter: CUDA backend not compiled";
  return XnlPlanStatus::kRuntimeError;
}

}  // namespace xnl
}  // namespace phys
}  // namespace swg
