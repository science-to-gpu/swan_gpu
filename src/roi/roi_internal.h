// roi_internal.h -- plan object shared by the cpu (roi_cpu.cpp) and cuda (roi_cuda.cu / roi_nocuda.cpp) backends.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

#include "roi/roi_capi.h"
#include "roi/roi_extract.h"

struct SwgRoiPlan {
  int32_t backend = SWG_ROI_BACKEND_CPU;
  swg::roi::RoiConst c{};
  int32_t capacity = 0, n_roi = 0, nqty = 0, n_sparse = 0, spec_layout = 0;
  int32_t want_wet_mask = 0, want_witness = 0;
  int32_t need_spec = 0;                 // a spectral quantity, the wet mask or the witness is requested
  int32_t need_qb = 0, need_dsxs = 0, need_ubot = 0;
  std::vector<float> sig, cosd, sind, dir1;   // SPCSIG, SPCDIR(:,2), SPCDIR(:,3), SPCDIR(:,1)
  std::vector<swg::roi::RoiNode> nodes;       // [n_roi]
  std::vector<int32_t> qty, sparse;
  std::vector<uint8_t> seen;                  // [capacity] scratch for duplicate detection (host, allocated once)
  // plan-owned outputs: host vectors (cpu plan) or device memory (cuda plan)
  std::vector<float> h_values, h_sparse;
  std::vector<uint8_t> h_mask;
  std::vector<SwgRoiPeakWitness> h_witness;
  SwgRoiCounters counters{};                  // cpu plan counters (cuda: on the device)
  std::string err;
  void* cuda = nullptr;                       // roi_cuda.cu state (CudaPlan*)
};

namespace swg {
namespace roi {

// cpu backend entry (roi_cpu.cpp)
int32_t cpu_extract(SwgRoiPlan* p, const SwgRoiState* s, const int32_t* active, int32_t nactive,
                    const SwgRoiOutputs* out);

// cuda backend entries (roi_cuda.cu, or roi_nocuda.cpp: every call returns SWG_ROI_E_NOBACKEND)
int32_t cuda_available();
int32_t cuda_plan_init(SwgRoiPlan* p);
void cuda_plan_free(SwgRoiPlan* p);
int32_t cuda_plan_outputs(SwgRoiPlan* p, SwgRoiOutputs* out);
int32_t cuda_extract(SwgRoiPlan* p, const SwgRoiState* s, const int32_t* active, int32_t nactive,
                     const SwgRoiOutputs* out, void* stream);
int32_t cuda_download(SwgRoiPlan* p, const SwgRoiOutputs* dev, int32_t nactive, const SwgRoiOutputs* host,
                      void* stream);
int32_t cuda_plan_synchronize(SwgRoiPlan* p, int32_t blocking, int32_t* complete);
int32_t cuda_plan_stream_wait(SwgRoiPlan* p, void* stream);
int32_t cuda_counters(SwgRoiPlan* p, SwgRoiCounters* out);
int32_t cuda_budget(int64_t reserve, int64_t* budget, int64_t* total);
int32_t cuda_dev_alloc(int64_t bytes, void** ptr);
int32_t cuda_dev_free(void* ptr);
int32_t cuda_dev_copy(void* dst, const void* src, int64_t bytes, int32_t kind);
int32_t cuda_dev_copy_async(void* dst, const void* src, int64_t bytes, int32_t kind, void* stream);
int32_t cuda_dev_stream_create(void** stream);
int32_t cuda_dev_stream_destroy(void* stream);
int32_t cuda_dev_stream_synchronize(void* stream);
int32_t cuda_dev_stream_order(void* consumer, void* producer);
// test entry (tests/roi/roi_unit.cpp): device atan2f_cr / atan2f_dd on host arrays (allocates; not an extraction path)
int32_t cuda_selftest_atan2(int32_t force_dd, const float* y, const float* x, int32_t n, float* out, int32_t* flags);

}  // namespace roi
}  // namespace swg
