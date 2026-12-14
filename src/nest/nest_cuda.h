// CUDA parent → nest boundary extractor (lane m1b-canairy-serve). Same point functions as the CPU
// reference (nest_point.h). One launch per extraction: one CTA per output location, threads stride
// over the MDC*MSC bins, the EFAC maximum is an exact block reduction (max is order-independent).
//
// Memory: plan (mip*sizeof(PlanPoint)) + SPCSIG + outputs (status, FACTOR as computed, values) are
// allocated once by prepare(); run() allocates nothing. AC2/DEP2 are device pointers owned by the caller
// (the parent's device state). Transfers per extraction: none inside run(); fetch_head() copies status +
// FACTOR (8 bytes per location) to the host, which turns FACTOR into the value a nest reads (E18.8
// text, finalize()), and fetch_values() copies the table only when a host copy is requested.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

#include "nest/nest_handoff.h"

namespace swg {
namespace nest {

struct DeviceNestBnd {  // device-resident boundary of one job (file-equivalent values)
  int32_t* status = nullptr;
  float* facout = nullptr;
  float* values = nullptr;  // [mip][msc][mdc]
  int32_t* nonfinite = nullptr;
};

class CudaExtractor {
 public:
  CudaExtractor() = default;
  ~CudaExtractor();
  CudaExtractor(const CudaExtractor&) = delete;
  CudaExtractor& operator=(const CudaExtractor&) = delete;

  static bool available(std::string* why);  // a CUDA device is usable (cpu-only builds: false)
  // uploads the plan and allocates the outputs (the only allocations)
  std::string prepare(const NestPlan& plan);
  // one extraction from device AC2 (mcgrd*mdc*msc floats) and DEP2 (mcgrd floats); async on stream 0
  std::string run(const float* d_ac2, const float* d_dep2);
  // stream-ordered extraction on an opaque cudaStream_t (nullptr = stream 0); never touches stream 0 when non-null
  std::string run_stream(const float* d_ac2, const float* d_dep2, void* cuda_stream);
  std::string sync();
  std::string sync_stream(void* cuda_stream);
  std::string fetch_raw(ExtractRaw* raw);  // status + FACTOR + values (+ non-finite count)
  // async D2H on cuda_stream followed by cudaStreamSynchronize(cuda_stream) (no cudaDeviceSynchronize)
  std::string fetch_raw_stream(ExtractRaw* raw, void* cuda_stream);
  // status + FACTOR as computed + non-finite count only (8 bytes per location)
  std::string fetch_head(std::vector<int32_t>* status, std::vector<float>* facout, int64_t* nonfinite);
  std::string fetch_head_stream(std::vector<int32_t>* status, std::vector<float>* facout, int64_t* nonfinite,
                                void* cuda_stream);
  const DeviceNestBnd& device() const { return out_; }
  int64_t bytes_device() const { return bytes_; }
  std::string ptx_free_note() const;  // build provenance (arch, PTX policy)

 private:
  void release();
  PlanPoint* d_pts_ = nullptr;
  float* d_sig_ = nullptr;
  DeviceNestBnd out_;
  ExtractScalars sc_{};
  int32_t mip_ = 0;
  int64_t nbin_ = 0, bytes_ = 0;
};

// raw device buffer helpers for the tools and swg-serve (no-ops returning errors in cpu-only builds)
std::string dev_alloc(void** p, size_t bytes);
std::string dev_free(void* p);
// test build only (SWG_NEST_FAULT): the n-th device allocation from now fails as out-of-memory, n = 0
// disarms; *pending = the countdown that was armed. Other builds: an error, nothing armed.
std::string dev_fault_arm(int64_t n, int64_t* pending);
std::string dev_upload(void* dst, const void* src, size_t bytes);
std::string dev_download(void* dst, const void* src, size_t bytes);
std::string dev_scale(float* d, int64_t n, float s);  // d[i] = d[i] * s  (test-state derivation)
std::string dev_add(float* d, int64_t n, float s);    // d[i] = d[i] + s
std::string dev_sync();                                // wait for every queued device operation
std::string dev_stream_create(void** stream);          // create a cudaStreamNonBlocking stream
std::string dev_stream_destroy(void* stream);          // destroy stream (nullptr = no-op)
std::string dev_stream_sync(void* stream);             // cudaStreamSynchronize(stream)
std::string dev_copy(void* dst, const void* src, size_t bytes);
std::string dev_info(std::string* name, int* cc_major, int* cc_minor, size_t* free_b, size_t* total_b);
// page-lock an existing host buffer (cudaHostRegister) so the copies from/to it run at DMA speed; no device memory.
// cpu-only builds: a no-op returning "". host_unpin(nullptr) is a no-op.
std::string host_pin(void* p, size_t bytes);
void host_unpin(void* p);

}  // namespace nest
}  // namespace swg
