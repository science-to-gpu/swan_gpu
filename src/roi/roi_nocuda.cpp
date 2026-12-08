// roi_nocuda.cpp -- cuda entry points of a cpu-only build: every call refuses with SWG_ROI_E_NOBACKEND.
#include "roi/roi_internal.h"

namespace swg {
namespace roi {

int32_t cuda_available() { return 0; }
int32_t cuda_plan_init(SwgRoiPlan* p) {
  p->err = "CUDA backend not compiled in";
  return SWG_ROI_E_NOBACKEND;
}
void cuda_plan_free(SwgRoiPlan* /*p*/) {}
int32_t cuda_plan_outputs(SwgRoiPlan* /*p*/, SwgRoiOutputs* /*out*/) { return SWG_ROI_E_NOBACKEND; }
int32_t cuda_extract(SwgRoiPlan* /*p*/, const SwgRoiState* /*s*/, const int32_t* /*active*/, int32_t /*nactive*/,
                     const SwgRoiOutputs* /*out*/, void* /*stream*/) {
  return SWG_ROI_E_NOBACKEND;
}
int32_t cuda_download(SwgRoiPlan* /*p*/, const SwgRoiOutputs* /*dev*/, int32_t /*nactive*/,
                      const SwgRoiOutputs* /*host*/, void* /*stream*/) {
  return SWG_ROI_E_NOBACKEND;
}
int32_t cuda_plan_synchronize(SwgRoiPlan* /*p*/, int32_t /*blocking*/, int32_t* /*complete*/) {
  return SWG_ROI_E_NOBACKEND;
}
int32_t cuda_plan_stream_wait(SwgRoiPlan* /*p*/, void* /*stream*/) { return SWG_ROI_E_NOBACKEND; }
int32_t cuda_counters(SwgRoiPlan* /*p*/, SwgRoiCounters* /*out*/) { return SWG_ROI_E_NOBACKEND; }
int32_t cuda_budget(int64_t /*reserve*/, int64_t* /*budget*/, int64_t* /*total*/) { return SWG_ROI_E_NOBACKEND; }

int32_t cuda_dev_alloc(int64_t /*bytes*/, void** /*ptr*/) { return SWG_ROI_E_NOBACKEND; }
int32_t cuda_dev_free(void* /*ptr*/) { return SWG_ROI_E_NOBACKEND; }
int32_t cuda_dev_copy(void* /*dst*/, const void* /*src*/, int64_t /*bytes*/, int32_t /*kind*/) {
  return SWG_ROI_E_NOBACKEND;
}
int32_t cuda_dev_copy_async(void* /*dst*/, const void* /*src*/, int64_t /*bytes*/, int32_t /*kind*/, void* /*stream*/) {
  return SWG_ROI_E_NOBACKEND;
}
int32_t cuda_dev_stream_create(void** /*stream*/) { return SWG_ROI_E_NOBACKEND; }
int32_t cuda_dev_stream_destroy(void* /*stream*/) { return SWG_ROI_E_NOBACKEND; }
int32_t cuda_dev_stream_synchronize(void* /*stream*/) { return SWG_ROI_E_NOBACKEND; }
int32_t cuda_dev_stream_order(void* /*consumer*/, void* /*producer*/) { return SWG_ROI_E_NOBACKEND; }
int32_t cuda_selftest_atan2(int32_t /*force_dd*/, const float* /*y*/, const float* /*x*/, int32_t /*n*/,
                            float* /*out*/, int32_t* /*flags*/) {
  return SWG_ROI_E_NOBACKEND;
}

}  // namespace roi
}  // namespace swg
