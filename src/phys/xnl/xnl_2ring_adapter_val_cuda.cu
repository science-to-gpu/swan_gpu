// ADR-0008 Validation-Only CUDA Instantiation of Xnl2RingCudaAdapter (kMutants = true).
//
// Linked ONLY into validation targets (swg_xnl_val -> val/libswg_host[_prod].so, test_xnl_hoist_val,
// test_s2_exec_val); NEVER linked into shipped release DSOs (libswg_host.so, libswg_host_prod.so)!
#include "phys/xnl/xnl_2ring_adapter.h"

#include <cuda_runtime.h>

#include <string>

#include "core/device_caps.h"
#include "phys/xnl/xnl_2ring_cuda.cuh"

namespace swg {
namespace phys {
namespace xnl {

XnlPlanStatus xnl_2ring_cuda_launch_val_impl(const XnlRingPlanView& plan, const XnlHoistLaunchArgs& args,
                                             const void* caps_ptr, const uint8_t* d_work_eligible,
                                             uint32_t* d_crown_events_or, void* stream_or_null,
                                             std::string* err) {
  const cudaStream_t stream = static_cast<cudaStream_t>(stream_or_null);
  const DeviceCaps* caps = static_cast<const DeviceCaps*>(caps_ptr);
  const XnlPlanStatus st = xnl_hoist_launch_2ring_tuned<true, false>(
      plan, args, stream, 0, false, nullptr, nullptr, nullptr, caps, d_work_eligible, d_crown_events_or);
  if (st != XnlPlanStatus::kOk && err) {
    *err = "xnl_2ring_cuda_launch_val_impl failed (status=" + std::to_string(static_cast<int32_t>(st)) + ")";
  }
  return st;
}

}  // namespace xnl
}  // namespace phys
}  // namespace swg
