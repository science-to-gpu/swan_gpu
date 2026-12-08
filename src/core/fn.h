// Single-source device subset (skill swg-kernels): the same point functions build for cuda and cpu.
// No allocation, I/O, exceptions, virtuals, STL, statics or globals in SWG_FN code.
#pragma once
#include <cmath>
#include <cstdint>

#if defined(__CUDACC__)
#define SWG_FN __host__ __device__ inline
#else
#define SWG_FN inline
#endif

namespace swg {

// Default real kind of the compute path (SWAN: default REAL = 4 bytes). Sensitivity builds switch it
// here; SWAN's own DOUBLE sites use `double` explicitly with the source line cited.
using real = float;

// Math goes through these wrappers so strict/fast and fp32/fp64 builds switch in one place.
// Strict build: IEEE divide and sqrt, no contraction (-ffp-contract=off / --fmad=false).
SWG_FN real sqrt_r(real x) { return std::sqrt(x); }

// Read-only cached load for sweep-immutable device metadata (CaseState::params, TTaskGeom, TTaskState).
// Uses __ldg on CUDA (L1 RO cache, zero aliasing with workspace/state stores) and plain load on CPU.
template <class T>
SWG_FN T ldg_ro(const T* p) {
#if defined(__CUDA_ARCH__)
  return __ldg(p);
#else
  return *p;
#endif
}

}  // namespace swg
