// Device capability record and capability-derived launch geometry (ADR-0003 §3, ADR-0006 §1).
// ZERO hardcoded 128/32 block-shape literals or cudaSetDevice(0) in executor/kernel code:
// block dimensions and warps-per-block are derived from the queried DeviceCaps, and device ordinal
// comes from the session specification.
#pragma once
#include <cstddef>
#include <cstdint>
#include <string>

namespace swg {

struct DeviceCaps {
  int32_t device_ordinal = 0;
  std::string name;
  int32_t cc_major = 0;
  int32_t cc_minor = 0;
  int32_t sm_count = 1;
  int32_t warp_size = 1;                  // queried from prop.warpSize on CUDA (1 on host CPU)
  int32_t max_threads_per_block = 1;      // queried from prop.maxThreadsPerBlock
  int32_t max_threads_per_sm = 1;         // queried from prop.maxThreadsPerMultiProcessor
  int64_t max_grid_x = 1;                 // queried from prop.maxGridSize[0]
  size_t shared_mem_per_block = 0;        // queried from prop.sharedMemPerBlock
  size_t shared_mem_per_block_optin = 0;  // queried from cudaDevAttrMaxSharedMemoryPerBlockOptin (>= shared_mem_per_block)
  size_t shared_mem_per_sm = 0;           // queried from prop.sharedMemPerMultiprocessor
  bool cooperative_launch = false;        // queried from cudaDevAttrCooperativeLaunch
  int32_t driver_version = 0;
  int32_t runtime_version = 0;

  // Capability-derived CTA thread count for one point task: 4 warps when the device supports it,
  // clamped to [warp_size, max_threads_per_block]. On NVIDIA GPUs (warp_size = 32, max = 1024),
  // this derives 4 * prop.warpSize = 128 without any architecture literal.
  int32_t point_block_threads() const {
    const int32_t w = warp_size > 0 ? warp_size : 1;
    const int32_t lim = max_threads_per_block >= w ? max_threads_per_block : w;
    int32_t want = w * 4;
    if (want > lim) want = (lim / w) * w;
    return want > 0 ? want : 1;
  }

  // Capability-derived thread count for 1-D auxiliary/helper kernels (fill, seed, moments, zero, scatter):
  // 8 warps clamped to [warp_size, max_threads_per_block]. On NVIDIA GPUs: 8 * prop.warpSize = 256.
  int32_t helper_block_threads() const {
    const int32_t w = warp_size > 0 ? warp_size : 1;
    const int32_t lim = max_threads_per_block >= w ? max_threads_per_block : w;
    int32_t want = w * 8;
    if (want > lim) want = (lim / w) * w;
    return want > 0 ? want : 1;
  }

  int32_t warps_per_block(int32_t block_threads) const {
    const int32_t w = warp_size > 0 ? warp_size : 1;
    const int32_t n = block_threads / w;
    return n > 0 ? n : 1;
  }

  std::string description() const {
    if (cc_major <= 0) return name.empty() ? "host cpu" : name;
    return name + " sm_" + std::to_string(cc_major) + std::to_string(cc_minor) + " driver-cuda " + std::to_string(driver_version) + " runtime " +
           std::to_string(runtime_version);
  }
};

inline DeviceCaps host_device_caps() {
  DeviceCaps c;
  c.device_ordinal = -1;
  c.name = "host cpu";
  c.sm_count = 1;
  c.warp_size = 1;
  c.max_threads_per_block = 1;
  c.max_threads_per_sm = 1;
  c.max_grid_x = 2147483647;
  return c;
}

}  // namespace swg
