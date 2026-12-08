// tools/roof/occ.cpp — occupancy record of a card from NVIDIA's host-only occupancy calculator (lane m0-roof, H3).
//
// Host code only: includes cuda_occupancy.h (shipped with the CUDA toolkit), never calls the driver or the GPU.
// Input: the card's device record (from the constants file, i.e. from cudaGetDeviceProperties in the measured holds)
// and a list of CTA footprints. Output (stdout, JSON): the allocation granularities and limits the calculator uses
// for that compute capability, and for every footprint the vendor's resident CTAs per SM.
// No card constant lives here: every number comes from argv or from the vendor header.
//
// Usage: occ MAJOR MINOR MAX_THR_BLOCK MAX_THR_SM REGS_BLOCK REGS_SM WARP SMEM_BLOCK SMEM_SM SMS SMEM_OPTIN RESERVED
//            THREADS:REGS:SMEM [...]
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_occupancy.h>

static long arg(char** v, int i) { return std::strtol(v[i], nullptr, 10); }

int main(int argc, char** argv) {
  if (argc < 13) {
    std::fprintf(stderr, "usage: occ MAJOR MINOR MAX_THR_BLOCK MAX_THR_SM REGS_BLOCK REGS_SM WARP SMEM_BLOCK SMEM_SM SMS SMEM_OPTIN RESERVED [T:R:S ...]\n");
    return 2;
  }
  cudaOccDeviceProp p;
  p.computeMajor = (int)arg(argv, 1);
  p.computeMinor = (int)arg(argv, 2);
  p.maxThreadsPerBlock = (int)arg(argv, 3);
  p.maxThreadsPerMultiprocessor = (int)arg(argv, 4);
  p.regsPerBlock = (int)arg(argv, 5);
  p.regsPerMultiprocessor = (int)arg(argv, 6);
  p.warpSize = (int)arg(argv, 7);
  p.sharedMemPerBlock = (size_t)arg(argv, 8);
  p.sharedMemPerMultiprocessor = (size_t)arg(argv, 9);
  p.numSms = (int)arg(argv, 10);
  p.sharedMemPerBlockOptin = (size_t)arg(argv, 11);
  p.reservedSharedMemPerBlock = (size_t)arg(argv, 12);

  int smem_unit = 0, max_regs = 0, reg_unit = 0, subparts = 0, max_blocks = 0;
  size_t smem_sm_pref = 0, smem_block_default = 0, smem_block_optin = 0;
  cudaOccDeviceState state;
  if (cudaOccSMemAllocationGranularity(&smem_unit, &p) != CUDA_OCC_SUCCESS ||
      cudaOccRegAllocationMaxPerThread(&max_regs, &p) != CUDA_OCC_SUCCESS ||
      cudaOccRegAllocationGranularity(&reg_unit, &p) != CUDA_OCC_SUCCESS ||
      cudaOccSubPartitionsPerMultiprocessor(&subparts, &p) != CUDA_OCC_SUCCESS ||
      cudaOccMaxBlocksPerMultiprocessor(&max_blocks, &p) != CUDA_OCC_SUCCESS ||
      cudaOccSMemPerMultiprocessor(&smem_sm_pref, &p, &state) != CUDA_OCC_SUCCESS ||
      cudaOccSMemPerBlock(&smem_block_default, &p, FUNC_SHMEM_LIMIT_DEFAULT, 0) != CUDA_OCC_SUCCESS ||
      cudaOccSMemPerBlock(&smem_block_optin, &p, FUNC_SHMEM_LIMIT_OPTIN, p.sharedMemPerBlock + 1) != CUDA_OCC_SUCCESS) {
    std::fprintf(stderr, "occ: compute capability %d.%d unknown to this cuda_occupancy.h\n", p.computeMajor, p.computeMinor);
    return 1;
  }
  cudaOccPartitionedGCSupport gc;
  cudaOccPartitionedGlobalCachingModeSupport(&gc, &p);
  std::printf("{\"source\": \"cuda_occupancy.h (header %d.%d), host-only calculator\", \"compute\": \"%d.%d\", ", __CUDA_OCC_MAJOR__, __CUDA_OCC_MINOR__,
              p.computeMajor, p.computeMinor);
  std::printf("\"max_blocks_per_sm\": %d, \"reg_alloc_unit\": %d, \"reg_alloc_granularity\": \"warp\", \"max_regs_per_thread\": %d, ", max_blocks,
              reg_unit, max_regs);
  std::printf("\"sub_partitions_per_sm\": %d, \"smem_alloc_unit\": %d, \"smem_per_sm_for_occupancy\": %zu, ", subparts, smem_unit, smem_sm_pref);
  std::printf("\"smem_per_block_default_limit\": %zu, \"smem_per_block_optin_limit\": %zu, \"reserved_smem_per_block\": %zu, ", smem_block_default,
              smem_block_optin, p.reservedSharedMemPerBlock);
  std::printf("\"partitioned_global_caching_supported\": %s, \"partitioned_global_caching_modelled\": \"off (default attributes)\", \"probes_threads_regs_smem\": {",
              gc == PARTITIONED_GC_SUPPORTED ? "true" : "false");
  for (int i = 13; i < argc; ++i) {
    int t = 0, r = 0;
    long s = 0;
    if (std::sscanf(argv[i], "%d:%d:%ld", &t, &r, &s) != 3) {
      std::fprintf(stderr, "occ: bad footprint %s\n", argv[i]);
      return 2;
    }
    cudaOccFuncAttributes fa;  // default attributes: no opt-in, partitioned caching off, no block barrier count
    fa.maxThreadsPerBlock = 1 << 30;
    fa.numRegs = r;
    fa.sharedSizeBytes = (size_t)s;
    cudaOccResult res;
    const cudaOccError e = cudaOccMaxActiveBlocksPerMultiprocessor(&res, &p, &fa, &state, t, 0);
    std::printf("%s\"%d:%d:%ld\": %d", i > 13 ? ", " : "", t, r, s, e == CUDA_OCC_SUCCESS ? res.activeBlocksPerMultiprocessor : -1);
  }
  std::printf("}}\n");
  return 0;
}
