// CUDA helpers for tests/perf/bench_speed: matched EmptyPointFn executor overhead across all 4
// executors (levels, graph, coop, queue) x mappings (cta, warp) on real sweep schedules, plus
// device sync helper for accurate per-phase wall timing.
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <string>
#include <vector>

#include "core/arena.h"
#include "core/executor_cuda.cuh"
#include "point/tcase.h"

namespace swg {

namespace {
void* dev_alloc(uint64_t bytes, void*) {
  void* p = nullptr;
  const uint64_t sz = bytes > 0 ? bytes : 256ull;
  return cudaMalloc(&p, static_cast<size_t>(sz)) == cudaSuccess ? p : nullptr;
}
void dev_free(void* p, void*) { cudaFree(p); }
double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
}  // namespace

bool speed_cuda_sync(std::string* err) {
  const cudaError_t e = cudaDeviceSynchronize();
  if (e != cudaSuccess) {
    if (err) *err = std::string("cudaDeviceSynchronize: ") + cudaGetErrorString(e);
    return false;
  }
  return true;
}

struct EmptyBenchOut {
  double median_ms = 0.0;
  double min_ms = 0.0;
  int32_t slots = 0;
  int32_t blocks = 0;
  int32_t workers = 0;
  int32_t tpb = 0;
  uint64_t touched = 0;
  std::vector<double> iter_ms;
};

bool run_empty_pointfn_bench(const TTables& tab, int32_t batch, const std::string& executor, const std::string& mapping, int32_t device_ordinal,
                             int32_t iters, EmptyBenchOut* out, std::string* err) {
  using Fn = EmptyPointFn<DirFast, ActiveFpProfile, NoSpill>;
  Arena arena;
  CudaExecutor<Fn, EmptyViews, DirFast, ActiveFpProfile> ex;
  UnifiedExecConfig ucfg;
  ucfg.executor = executor;
  ucfg.mapping = mapping;
  ucfg.layout = "dir";
  ucfg.queue_succ = "auto";
  ucfg.device_ordinal = device_ordinal;
  ucfg.allow_zero_capacity = true;

  if (!ex.plan_and_reserve(batch, tab.exec_sched, ucfg, 0, 0, 0, 0, &arena, err)) return false;
  const int r_touched = arena.reserve("touched", sizeof(unsigned long long));
  if (!arena.commit(dev_alloc, dev_free, nullptr, err)) return false;

  auto make_v = [&](int /*s*/) {
    EmptyViews v;
    v.ranks = nullptr;
    v.touched = static_cast<unsigned long long*>(arena.ptr(r_touched));
    return v;
  };
  if (cudaMemset(arena.ptr(r_touched), 0, sizeof(unsigned long long)) != cudaSuccess) {
    if (err) *err = "cudaMemset touched failed";
    return false;
  }
  if (!ex.upload_and_finalize(nullptr, 0u, make_v, err)) return false;

  // 1 warmup iteration + `iters` measured iterations (4 sweeps per iter)
  out->iter_ms.clear();
  for (int it = 0; it <= iters; ++it) {
    if (!speed_cuda_sync(err)) return false;
    const double t0 = now_s();
    for (int s = 0; s < 4; ++s) {
      UnifiedSweepStats st;
      if (!ex.run_sweep(s, make_v(s), false, &st, err)) return false;
    }
    if (!speed_cuda_sync(err)) return false;
    const double dt_ms = (now_s() - t0) * 1e3;
    if (it > 0) out->iter_ms.push_back(dt_ms);
  }
  unsigned long long touched = 0;
  if (cudaMemcpy(&touched, arena.ptr(r_touched), sizeof(touched), cudaMemcpyDeviceToHost) != cudaSuccess) {
    if (err) *err = "cudaMemcpy touched failed";
    return false;
  }
  ex.destroy_graphs();
  arena.release();

  std::vector<double> sorted = out->iter_ms;
  std::sort(sorted.begin(), sorted.end());
  out->median_ms = sorted.empty() ? 0.0 : sorted[sorted.size() / 2];
  out->min_ms = sorted.empty() ? 0.0 : sorted.front();
  out->slots = ex.metrics().slots;
  out->blocks = ex.metrics().blocks;
  out->workers = ex.metrics().workers;
  out->tpb = ex.metrics().threads_per_block;
  out->touched = static_cast<uint64_t>(touched);
  return true;
}

namespace {

// B1 verification kernel: runs a divergent for_bins loop (odd lane count = 31) where lane 31 takes a
// different path than lanes 0..30, then flushes a per-lane event count (1 per lane = 32 total) through
// BOTH real WarpLane::flush_counts_and_diag (0xffffffffu + __syncwarp) AND a simulated pre-fix
// partial-mask mutant (mask = 0x7fffffffu dropping lane 31, modeling independent thread scheduling
// divergence under __activemask() on sm_70+/sm_120!).
__global__ void b1_warp_mask_kernel(unsigned long long* fixed_cnt, unsigned long long* fixed_diag, unsigned long long* partial_cnt) {
  WarpLane lane;
  const int32_t lid = lane.lane_id();
  uint32_t loc_cnt[1] = {0u};
  // Deliberate divergent branch before reduction (models divergent for_bins tail on sm_70+/sm_120)
  lane.for_bins(31, [&](int32_t) { loc_cnt[0] += 1u; });
  if (lid == 31) loc_cnt[0] += 1u;  // lane 31 also observed 1 event (total MUST be 32!)

  static constexpr int32_t kIds[1] = {0};
  const uint64_t my_diag = (lid == 31) ? 42ull : 1000ull;
  lane.flush_counts_and_diag(fixed_cnt, kIds, loc_cnt, fixed_diag, my_diag, 0xFFFFFFFFFFFFFFFFull);

  // Mutant simulation: partial mask (drops lane 31, exactly what __activemask() can do on sm_70+/sm_120)
  const unsigned bad_mask = 0x7fffffffu;
  if (lid < 31) {
    uint32_t s = loc_cnt[0];
    for (int off = 16; off > 0; off >>= 1) s += __shfl_down_sync(bad_mask, s, static_cast<unsigned>(off));
    if (lid == 0) atomicAdd(partial_cnt, static_cast<unsigned long long>(s));
  }
}

}  // namespace

struct B1MaskTestOut {
  uint64_t fixed_count = 0;
  uint64_t fixed_diag = 0;
  uint64_t partial_mutant_count = 0;
};

bool run_b1_warp_mask_test(int32_t device_ordinal, B1MaskTestOut* out, std::string* err) {
  if (cudaSetDevice(device_ordinal) != cudaSuccess) {
    if (err) *err = "cudaSetDevice failed";
    return false;
  }
  unsigned long long* dev = nullptr;
  if (cudaMalloc(&dev, 3 * sizeof(unsigned long long)) != cudaSuccess) {
    if (err) *err = "cudaMalloc failed";
    return false;
  }
  unsigned long long init[3] = {0ull, 0xFFFFFFFFFFFFFFFFull, 0ull};
  if (cudaMemcpy(dev, init, sizeof(init), cudaMemcpyHostToDevice) != cudaSuccess) {
    cudaFree(dev);
    if (err) *err = "cudaMemcpy H2D failed";
    return false;
  }
  b1_warp_mask_kernel<<<1, 32>>>(dev, dev + 1, dev + 2);
  const cudaError_t e1 = cudaGetLastError();
  const cudaError_t e2 = cudaDeviceSynchronize();
  unsigned long long res[3] = {0ull, 0ull, 0ull};
  const cudaError_t e3 = cudaMemcpy(res, dev, sizeof(res), cudaMemcpyDeviceToHost);
  cudaFree(dev);
  if (e1 != cudaSuccess || e2 != cudaSuccess || e3 != cudaSuccess) {
    if (err) *err = "b1_warp_mask_kernel execution failed";
    return false;
  }
  out->fixed_count = static_cast<uint64_t>(res[0]);
  out->fixed_diag = static_cast<uint64_t>(res[1]);
  out->partial_mutant_count = static_cast<uint64_t>(res[2]);
  return true;
}

}  // namespace swg
