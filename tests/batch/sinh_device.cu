// Test-only device half of the bathy_sinhf proof (lane m2-inverse-engine): evaluates batch::bathy_sinhf inside a
// CUDA kernel for a range of float bit patterns; batch_unit --sinh-device compares every result with the host
// evaluation (itself proven == glibc sinhf by tests/batch/sinhf_exhaustive.cpp). Never linked into a release library.
#include <cuda_runtime.h>

#include <cstdint>
#include <string>

#include "batch/batch_bathy.h"

namespace {
__global__ void sinh_kernel(uint32_t u0, uint32_t n, float* out) {
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  out[i] = swg::batch::bathy_sinhf(__uint_as_float(u0 + i));
}
}  // namespace

// out: host buffer of n floats; dev: device scratch of >= n floats (caller-owned, reused across chunks)
bool batch_sinh_device(uint32_t u0, uint32_t n, float* dev, float* out, std::string* err) {
  sinh_kernel<<<(n + 255) / 256, 256>>>(u0, n, dev);
  cudaError_t e = cudaGetLastError();
  if (e == cudaSuccess) e = cudaMemcpy(out, dev, static_cast<size_t>(n) * 4, cudaMemcpyDeviceToHost);
  if (e != cudaSuccess) {
    if (err) *err = cudaGetErrorString(e);
    return false;
  }
  return true;
}

bool batch_sinh_alloc(float** dev, size_t n, std::string* err) {
  const cudaError_t e = cudaMalloc(reinterpret_cast<void**>(dev), n * 4);
  if (e != cudaSuccess && err) *err = cudaGetErrorString(e);
  return e == cudaSuccess;
}
void batch_sinh_free(float* dev) { cudaFree(dev); }
