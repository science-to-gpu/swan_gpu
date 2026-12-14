// cpu-only builds: the CUDA extractor reports that it is unavailable (lane m1b-canairy-serve).
#include "nest/nest_cuda.h"

namespace swg {
namespace nest {

namespace {
const char* kNo = "built without CUDA (SWG_CUDA=OFF)";
}

bool CudaExtractor::available(std::string* why) {
  if (why) *why = kNo;
  return false;
}
CudaExtractor::~CudaExtractor() {}
void CudaExtractor::release() {}
std::string CudaExtractor::prepare(const NestPlan&) { return kNo; }
std::string CudaExtractor::run(const float*, const float*) { return kNo; }
std::string CudaExtractor::run_stream(const float*, const float*, void*) { return kNo; }
std::string CudaExtractor::sync() { return kNo; }
std::string CudaExtractor::sync_stream(void*) { return kNo; }
std::string CudaExtractor::fetch_raw(ExtractRaw*) { return kNo; }
std::string CudaExtractor::fetch_raw_stream(ExtractRaw*, void*) { return kNo; }
std::string CudaExtractor::fetch_head(std::vector<int32_t>*, std::vector<float>*, int64_t*) { return kNo; }
std::string CudaExtractor::fetch_head_stream(std::vector<int32_t>*, std::vector<float>*, int64_t*, void*) { return kNo; }
std::string CudaExtractor::ptx_free_note() const { return kNo; }
std::string dev_alloc(void**, size_t) { return kNo; }
std::string dev_free(void*) { return kNo; }
std::string dev_fault_arm(int64_t, int64_t* pending) {
  *pending = 0;
  return kNo;
}
std::string dev_upload(void*, const void*, size_t) { return kNo; }
std::string dev_download(void*, const void*, size_t) { return kNo; }
std::string dev_copy(void*, const void*, size_t) { return kNo; }
std::string dev_scale(float*, int64_t, float) { return kNo; }
std::string dev_add(float*, int64_t, float) { return kNo; }
std::string dev_sync() { return kNo; }
std::string dev_stream_create(void** stream) {
  if (stream) *stream = nullptr;
  return kNo;
}
std::string dev_stream_destroy(void*) { return kNo; }
std::string dev_stream_sync(void*) { return kNo; }
std::string dev_info(std::string*, int*, int*, size_t*, size_t*) { return kNo; }
std::string host_pin(void*, size_t) { return ""; }
void host_unpin(void*) {}

}  // namespace nest
}  // namespace swg
