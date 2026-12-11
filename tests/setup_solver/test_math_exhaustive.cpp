// Exhaustive check (all 2^32 inputs) of smath::asinf_cr and smath::atanf_cr against the host libm (glibc asinf/atanf,
// which serial SWAN 41.51 calls through gfortran ASIN/ATAN).  CPU build: port evaluated on the host.  CUDA build: port
// evaluated on the device in chunks and compared with the host libm.  Exit 0 only with 0 differing words.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <thread>
#include <vector>

#include "phys/setup_solver/setup_math.h"

namespace sm = swg::phys::smath;

static uint32_t bits(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  return u;
}
static float fl(uint32_t u) {
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

#ifdef __CUDACC__
__global__ void k_eval(uint32_t base, uint32_t n, int fn, uint32_t* out, int* und) {
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float x = swg::math::detail::u32_to_f32(base + i);
  int32_t u = 0;
  const float y = fn == 0 ? sm::asinf_cr(x, &u) : sm::atanf_cr(x);
  if (u) atomicOr(und, 1);
  out[i] = swg::math::detail::f32_to_u32(y);
}
#endif

int main() {
  const char* names[2] = {"asinf", "atanf"};
  int fails = 0;
  for (int fn = 0; fn < 2; ++fn) {
    uint64_t ndiff = 0;
    int undecided = 0;
#ifdef __CUDACC__
    const uint32_t chunk = 1u << 26;
    uint32_t* d_out = nullptr;
    int* d_und = nullptr;
    if (cudaMalloc(&d_out, chunk * 4u) != cudaSuccess || cudaMalloc(&d_und, 4) != cudaSuccess) return 2;
    cudaMemset(d_und, 0, 4);
    std::vector<uint32_t> h(chunk);
    for (uint64_t base = 0; base < (1ull << 32); base += chunk) {
      k_eval<<<chunk / 256, 256>>>(static_cast<uint32_t>(base), chunk, fn, d_out, d_und);
      if (cudaMemcpy(h.data(), d_out, chunk * 4u, cudaMemcpyDeviceToHost) != cudaSuccess) return 2;
      for (uint32_t i = 0; i < chunk; ++i) {
        const float x = fl(static_cast<uint32_t>(base + i));
        const uint32_t ref = bits(fn == 0 ? ::asinf(x) : ::atanf(x));
        if (ref != h[i]) {
          if (ndiff < 5) std::printf("  [DIFF] %s(0x%08x): libm 0x%08x cuda 0x%08x\n", names[fn], bits(x), ref, h[i]);
          ++ndiff;
        }
      }
    }
    cudaMemcpy(&undecided, d_und, 4, cudaMemcpyDeviceToHost);
    cudaFree(d_out);
    cudaFree(d_und);
#else
    const unsigned nt = 2;
    std::vector<uint64_t> nd(nt, 0);
    std::vector<int> un(nt, 0);
    std::vector<std::thread> th;
    for (unsigned t = 0; t < nt; ++t)
      th.emplace_back([&, t]() {
        for (uint64_t v = t; v < (1ull << 32); v += nt) {
          const float x = fl(static_cast<uint32_t>(v));
          int32_t u = 0;
          const float y = fn == 0 ? sm::asinf_cr(x, &u) : sm::atanf_cr(x);
          un[t] |= u;
          const uint32_t ref = bits(fn == 0 ? ::asinf(x) : ::atanf(x));
          if (ref != bits(y)) {
            if (nd[t] < 3) std::printf("  [DIFF] %s(0x%08x): libm 0x%08x port 0x%08x\n", names[fn], bits(x), ref, bits(y));
            ++nd[t];
          }
        }
      });
    for (auto& x : th) x.join();
    for (unsigned t = 0; t < nt; ++t) {
      ndiff += nd[t];
      undecided |= un[t];
    }
#endif
    std::printf("[math_exhaustive] %s: 2^32 inputs, %llu differing words, undecided %d\n", names[fn],
                static_cast<unsigned long long>(ndiff), undecided);
    if (ndiff != 0 || undecided != 0) ++fails;
  }
  return fails == 0 ? 0 : 1;
}
