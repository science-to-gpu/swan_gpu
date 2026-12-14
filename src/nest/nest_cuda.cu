// CUDA parent → nest boundary extractor (lane m1b-canairy-serve). See nest_cuda.h.
// Built with the strict device flags of the project (--fmad=false, IEEE divide), native code only.
#include "nest/nest_cuda.h"

#include <cuda_runtime.h>

#include <cmath>
#include <cstring>

namespace swg {
namespace nest {

namespace {
constexpr int kThreads = 128;  // threads per location; bins are strided (MDC*MSC = 1116 for Canairy)

std::string cerr(const char* what, cudaError_t e) {
  return std::string("cuda ") + what + ": " + cudaGetErrorString(e);
}

#if defined(SWG_NEST_FAULT) && SWG_NEST_FAULT != 0
int64_t g_fault_countdown = 0;  // test build only (swg-serve_fault): the n-th allocation from arming fails
#endif
// every device allocation of the lane goes through here (extractor buffers and swg-serve's own)
cudaError_t nest_malloc(void** p, size_t bytes) {
#if defined(SWG_NEST_FAULT) && SWG_NEST_FAULT != 0
  if (g_fault_countdown > 0 && --g_fault_countdown == 0) {
    *p = nullptr;
    return cudaErrorMemoryAllocation;
  }
#endif
  return cudaMalloc(p, bytes);
}

// One CTA = one output location (SWSPEC loop over IP, swanout2.ftn:2077-2118).
__global__ void __launch_bounds__(kThreads) nest_extract_kernel(const PlanPoint* __restrict__ pts, const float* __restrict__ ac2,
                                                               const float* __restrict__ dep2, const float* __restrict__ spcsig,
                                                               ExtractScalars sc, int64_t nbin, int32_t* __restrict__ status,
                                                               float* __restrict__ facout, float* __restrict__ values,
                                                               int32_t* __restrict__ nonfinite) {
  __shared__ PlanPoint q;
  __shared__ int32_t st;
  __shared__ float wmax[kThreads / 32];
  __shared__ int32_t wbad[kThreads / 32];
  const int ip = blockIdx.x;
  const int tid = threadIdx.x;
  if (tid == 0) {
    q = pts[ip];
    float dep = 0.0f;
    st = point_status(q, dep2, sc, &dep);
  }
  __syncthreads();
  float* row = values + static_cast<int64_t>(ip) * nbin;
  if (st == kNoData) {
#if SWG_NEST_MUTANT != 4
    for (int64_t b = tid; b < nbin; b += kThreads) row[b] = 0.0f;
#endif
    if (tid == 0) {
      status[ip] = kNoData;
      facout[ip] = 0.0f;
    }
    return;
  }
  // pass 1: EFAC = MAX over the spectrum (swanser.ftn:5554-5563); exact in any order
  float m = 0.0f;
  int32_t bad = 0;
  for (int64_t b = tid; b < nbin; b += kThreads) {
    const float e = bin_energy(q, ac2, nbin, b, spcsig[b / sc.mdc], sc.ofac);
    if (!isfinite(e)) bad = 1;
    const float t = efac_term(e);
    m = t > m ? t : m;
  }
  for (int off = 16; off > 0; off >>= 1) {
    const float o = __shfl_down_sync(0xffffffffu, m, off);
    m = o > m ? o : m;
    bad |= __shfl_down_sync(0xffffffffu, bad, off);
  }
  if ((tid & 31) == 0) {
    wmax[tid >> 5] = m;
    wbad[tid >> 5] = bad;
  }
  __syncthreads();
  if (tid == 0) {
    float mm = wmax[0];
    int32_t bb = wbad[0];
    for (int w = 1; w < kThreads / 32; ++w) {
      mm = wmax[w] > mm ? wmax[w] : mm;
      bb |= wbad[w];
    }
    wmax[0] = mm;
    wbad[0] = bb;
  }
  __syncthreads();
  const float emax = wmax[0];
  if (wbad[0] || !(emax > 1.e-10f)) {
    // non-finite spectrum (reported, extraction fails on the host) or ZERO (swanser.ftn:5564-5566)
#if SWG_NEST_MUTANT != 4
    for (int64_t b = tid; b < nbin; b += kThreads) row[b] = 0.0f;
#endif
    if (tid == 0) {
      if (wbad[0]) atomicAdd(nonfinite, 1);
      status[ip] = wbad[0] ? kNoData : kZero;
      facout[ip] = 0.0f;
    }
    return;
  }
  const float efac = efac_scale(emax, sc);
  // pass 2: NINT(ACLOC/EFAC) (swanser.ftn:5573-5576), recomputing ECLL (same operations, same bits)
  for (int64_t b = tid; b < nbin; b += kThreads) {
    const float e = bin_energy(q, ac2, nbin, b, spcsig[b / sc.mdc], sc.ofac);
    row[value_index(b % sc.mdc, b / sc.mdc, sc.mdc, sc.msc)] = quantize(e, efac);
  }
  if (tid == 0) {
    status[ip] = kFactor;
    facout[ip] = factor_out(efac, sc);
  }
}

__global__ void scale_kernel(float* d, int64_t n, float s) {
  for (int64_t i = blockIdx.x * int64_t(blockDim.x) + threadIdx.x; i < n; i += int64_t(gridDim.x) * blockDim.x) d[i] = d[i] * s;
}
__global__ void add_kernel(float* d, int64_t n, float s) {
  for (int64_t i = blockIdx.x * int64_t(blockDim.x) + threadIdx.x; i < n; i += int64_t(gridDim.x) * blockDim.x) d[i] = d[i] + s;
}
}  // namespace

bool CudaExtractor::available(std::string* why) {
  int n = 0;
  const cudaError_t e = cudaGetDeviceCount(&n);
  if (e != cudaSuccess || n < 1) {
    if (why) *why = e != cudaSuccess ? cerr("device count", e) : "no CUDA device";
    return false;
  }
  return true;
}

CudaExtractor::~CudaExtractor() { release(); }

void CudaExtractor::release() {
  cudaFree(d_pts_);
  cudaFree(d_sig_);
  cudaFree(out_.status);
  cudaFree(out_.facout);
  cudaFree(out_.values);
  cudaFree(out_.nonfinite);
  d_pts_ = nullptr;
  d_sig_ = nullptr;
  out_ = DeviceNestBnd{};
  bytes_ = 0;
}

std::string CudaExtractor::prepare(const NestPlan& plan) {
  release();
  if (plan.mip < 1 || plan.mdc < 1 || plan.msc < 1 ||
      plan.pts.size() != static_cast<size_t>(plan.mip) ||
      plan.spcsig.size() != static_cast<size_t>(plan.msc))
    return "extractor: invalid NestPlan";
  mip_ = plan.mip;
  nbin_ = int64_t(plan.mdc) * plan.msc;
  sc_ = plan.sc;
  const size_t up = static_cast<size_t>(mip_);
  cudaError_t e;
  struct A {
    void** p;
    size_t b;
  };
  const A allocs[] = {{reinterpret_cast<void**>(&d_pts_), up * sizeof(PlanPoint)},
                      {reinterpret_cast<void**>(&d_sig_), plan.spcsig.size() * 4},
                      {reinterpret_cast<void**>(&out_.status), up * 4},
                      {reinterpret_cast<void**>(&out_.facout), up * 4},
                      {reinterpret_cast<void**>(&out_.values), up * static_cast<size_t>(nbin_) * 4},
                      {reinterpret_cast<void**>(&out_.nonfinite), 4}};
  for (const A& a : allocs) {
    if ((e = nest_malloc(a.p, a.b)) != cudaSuccess) {
      release();
      return cerr("malloc", e);
    }
    bytes_ += static_cast<int64_t>(a.b);
  }
  // Sync stream 0 after uploading plan buffers so subsequent run_stream() calls on
  // cudaStreamNonBlocking streams cannot race with the initial H2D/memset.
  if ((e = cudaMemcpy(d_pts_, plan.pts.data(), up * sizeof(PlanPoint), cudaMemcpyHostToDevice)) != cudaSuccess ||
      (e = cudaMemcpy(d_sig_, plan.spcsig.data(), plan.spcsig.size() * 4, cudaMemcpyHostToDevice)) != cudaSuccess ||
      (e = cudaMemset(out_.values, 0, up * static_cast<size_t>(nbin_) * 4)) != cudaSuccess ||
      (e = cudaStreamSynchronize(0)) != cudaSuccess) {
    release();
    return cerr("upload plan", e);
  }
  return "";
}

std::string CudaExtractor::run_stream(const float* d_ac2, const float* d_dep2, void* cuda_stream) {
  if (!d_pts_) return "extractor not prepared";
  if (!d_ac2 || !d_dep2) return "extractor: null device input pointer";
  const cudaStream_t stream = static_cast<cudaStream_t>(cuda_stream);
  cudaError_t e = cudaMemsetAsync(out_.nonfinite, 0, 4, stream);
  if (e != cudaSuccess) return cerr("memset", e);
  nest_extract_kernel<<<mip_, kThreads, 0, stream>>>(d_pts_, d_ac2, d_dep2, d_sig_, sc_, nbin_, out_.status,
                                                     out_.facout, out_.values, out_.nonfinite);
  if ((e = cudaGetLastError()) != cudaSuccess) return cerr("launch", e);
  return "";
}

std::string CudaExtractor::run(const float* d_ac2, const float* d_dep2) {
  return run_stream(d_ac2, d_dep2, nullptr);
}

std::string CudaExtractor::sync() {
  const cudaError_t e = cudaDeviceSynchronize();
  return e == cudaSuccess ? "" : cerr("sync", e);
}

std::string CudaExtractor::sync_stream(void* cuda_stream) {
  const cudaError_t e = cudaStreamSynchronize(static_cast<cudaStream_t>(cuda_stream));
  return e == cudaSuccess ? "" : cerr("sync stream", e);
}

std::string CudaExtractor::fetch_raw(ExtractRaw* raw) {
  if (!d_pts_) return "extractor not prepared";
  if (!raw) return "extractor: null output";
  raw->resize(mip_, nbin_);
  int32_t nf = 0;
  cudaError_t e;
  if ((e = cudaMemcpy(raw->status.data(), out_.status, static_cast<size_t>(mip_) * 4, cudaMemcpyDeviceToHost)) != cudaSuccess ||
      (e = cudaMemcpy(raw->facout.data(), out_.facout, static_cast<size_t>(mip_) * 4, cudaMemcpyDeviceToHost)) != cudaSuccess ||
      (e = cudaMemcpy(raw->values.data(), out_.values, raw->values.size() * 4, cudaMemcpyDeviceToHost)) != cudaSuccess ||
      (e = cudaMemcpy(&nf, out_.nonfinite, 4, cudaMemcpyDeviceToHost)) != cudaSuccess)
    return cerr("fetch", e);
  raw->nonfinite = nf;
  for (int32_t s : raw->status) {
    if (s == kZero) ++raw->n_zero;
    else if (s == kFactor) ++raw->n_factor;
  }
  return "";
}

std::string CudaExtractor::fetch_raw_stream(ExtractRaw* raw, void* cuda_stream) {
  if (!d_pts_) return "extractor not prepared";
  if (!raw) return "extractor: null output";
  raw->resize(mip_, nbin_);
  int32_t nf = 0;
  const cudaStream_t stream = static_cast<cudaStream_t>(cuda_stream);
  cudaError_t e;
  if ((e = cudaMemcpyAsync(raw->status.data(), out_.status, static_cast<size_t>(mip_) * 4, cudaMemcpyDeviceToHost,
                           stream)) != cudaSuccess ||
      (e = cudaMemcpyAsync(raw->facout.data(), out_.facout, static_cast<size_t>(mip_) * 4, cudaMemcpyDeviceToHost,
                           stream)) != cudaSuccess ||
      (e = cudaMemcpyAsync(raw->values.data(), out_.values, raw->values.size() * 4, cudaMemcpyDeviceToHost,
                           stream)) != cudaSuccess ||
      (e = cudaMemcpyAsync(&nf, out_.nonfinite, 4, cudaMemcpyDeviceToHost, stream)) != cudaSuccess) {
    (void)cudaStreamSynchronize(stream);
    return cerr("fetch stream", e);
  }
  if ((e = cudaStreamSynchronize(stream)) != cudaSuccess) return cerr("fetch stream sync", e);
  raw->nonfinite = nf;
  for (int32_t s : raw->status) {
    if (s == kZero) ++raw->n_zero;
    else if (s == kFactor) ++raw->n_factor;
  }
  return "";
}

std::string CudaExtractor::fetch_head(std::vector<int32_t>* status, std::vector<float>* facout, int64_t* nonfinite) {
  if (!d_pts_) return "extractor not prepared";
  if (!status || !facout || !nonfinite) return "extractor: null output";
  status->resize(static_cast<size_t>(mip_));
  facout->resize(static_cast<size_t>(mip_));
  int32_t nf = 0;
  cudaError_t e;
  if ((e = cudaMemcpy(status->data(), out_.status, static_cast<size_t>(mip_) * 4, cudaMemcpyDeviceToHost)) != cudaSuccess ||
      (e = cudaMemcpy(facout->data(), out_.facout, static_cast<size_t>(mip_) * 4, cudaMemcpyDeviceToHost)) != cudaSuccess ||
      (e = cudaMemcpy(&nf, out_.nonfinite, 4, cudaMemcpyDeviceToHost)) != cudaSuccess)
    return cerr("fetch head", e);
  *nonfinite = nf;
  return "";
}

std::string CudaExtractor::fetch_head_stream(std::vector<int32_t>* status, std::vector<float>* facout,
                                             int64_t* nonfinite, void* cuda_stream) {
  if (!d_pts_) return "extractor not prepared";
  if (!status || !facout || !nonfinite) return "extractor: null output";
  status->resize(static_cast<size_t>(mip_));
  facout->resize(static_cast<size_t>(mip_));
  int32_t nf = 0;
  const cudaStream_t stream = static_cast<cudaStream_t>(cuda_stream);
  cudaError_t e;
  if ((e = cudaMemcpyAsync(status->data(), out_.status, static_cast<size_t>(mip_) * 4, cudaMemcpyDeviceToHost,
                           stream)) != cudaSuccess ||
      (e = cudaMemcpyAsync(facout->data(), out_.facout, static_cast<size_t>(mip_) * 4, cudaMemcpyDeviceToHost,
                           stream)) != cudaSuccess ||
      (e = cudaMemcpyAsync(&nf, out_.nonfinite, 4, cudaMemcpyDeviceToHost, stream)) != cudaSuccess) {
    (void)cudaStreamSynchronize(stream);
    return cerr("fetch head stream", e);
  }
  if ((e = cudaStreamSynchronize(stream)) != cudaSuccess) return cerr("fetch head stream sync", e);
  *nonfinite = nf;
  return "";
}

std::string CudaExtractor::ptx_free_note() const { return "native SASS only (CMAKE_CUDA_ARCHITECTURES <arch>-real)"; }

std::string dev_alloc(void** p, size_t bytes) {
  const cudaError_t e = nest_malloc(p, bytes);
  return e == cudaSuccess ? "" : cerr("malloc", e);
}
std::string dev_fault_arm(int64_t n, int64_t* pending) {
#if defined(SWG_NEST_FAULT) && SWG_NEST_FAULT != 0
  *pending = g_fault_countdown;
  g_fault_countdown = n;
  return "";
#else
  (void)n;
  *pending = 0;
  return "fault injection is not compiled in (SWG_NEST_FAULT)";
#endif
}
std::string dev_free(void* p) {
  const cudaError_t e = cudaFree(p);
  return e == cudaSuccess ? "" : cerr("free", e);
}
std::string dev_upload(void* dst, const void* src, size_t bytes) {
  const cudaError_t e = cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice);
  return e == cudaSuccess ? "" : cerr("upload", e);
}
std::string dev_download(void* dst, const void* src, size_t bytes) {
  const cudaError_t e = cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToHost);
  return e == cudaSuccess ? "" : cerr("download", e);
}
std::string dev_copy(void* dst, const void* src, size_t bytes) {
  const cudaError_t e = cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToDevice);
  return e == cudaSuccess ? "" : cerr("copy", e);
}
std::string dev_scale(float* d, int64_t n, float s) {
  scale_kernel<<<1024, 256>>>(d, n, s);
  const cudaError_t e = cudaGetLastError();
  return e == cudaSuccess ? "" : cerr("scale", e);
}
std::string dev_add(float* d, int64_t n, float s) {
  add_kernel<<<256, 256>>>(d, n, s);
  const cudaError_t e = cudaGetLastError();
  return e == cudaSuccess ? "" : cerr("add", e);
}
std::string host_pin(void* p, size_t bytes) {
  const cudaError_t e = cudaHostRegister(p, bytes, cudaHostRegisterDefault);
  return e == cudaSuccess ? "" : cerr("host register", e);
}
void host_unpin(void* p) {
  if (p) (void)cudaHostUnregister(p);
}
std::string dev_sync() {
  const cudaError_t e = cudaDeviceSynchronize();
  return e == cudaSuccess ? "" : cerr("sync", e);
}
std::string dev_stream_create(void** stream) {
  if (!stream) return "cuda stream create: null output";
  cudaStream_t s = nullptr;
  const cudaError_t e = cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking);
  if (e != cudaSuccess) {
    *stream = nullptr;
    return cerr("stream create", e);
  }
  *stream = static_cast<void*>(s);
  return "";
}
std::string dev_stream_destroy(void* stream) {
  if (!stream) return "";
  const cudaError_t e = cudaStreamDestroy(static_cast<cudaStream_t>(stream));
  return e == cudaSuccess ? "" : cerr("stream destroy", e);
}
std::string dev_stream_sync(void* stream) {
  const cudaError_t e = cudaStreamSynchronize(static_cast<cudaStream_t>(stream));
  return e == cudaSuccess ? "" : cerr("stream sync", e);
}
std::string dev_info(std::string* name, int* cc_major, int* cc_minor, size_t* free_b, size_t* total_b) {
  int dev = 0;
  cudaDeviceProp prop;
  cudaError_t e;
  if ((e = cudaGetDevice(&dev)) != cudaSuccess || (e = cudaGetDeviceProperties(&prop, dev)) != cudaSuccess)
    return cerr("device", e);
  *name = prop.name;
  *cc_major = prop.major;
  *cc_minor = prop.minor;
  if ((e = cudaMemGetInfo(free_b, total_b)) != cudaSuccess) return cerr("meminfo", e);
  return "";
}

}  // namespace nest
}  // namespace swg
