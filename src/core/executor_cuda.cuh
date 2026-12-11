// Unified templated CUDA Executor<PointFn, LayoutPolicy, FpProfile> (ADR-0001, ADR-0006 §§1, 3).
//
// ONE CUDA kernel/executor suite for ProbePointFn, TransportPointFn, and generic PointFns:
//   - levels : one launch per level (chunked when ready_instances > admitted fallback slots)
//   - graph  : one CUDA graph per sweep, kernel nodes chained in level order, transactional
//              node updates + rollback on set_active failure (fatal latch on rollback failure)
//   - coop   : one cooperative launch per sweep; ALL blocks (including empty workers) reach grid.sync()
//   - queue  : one persistent launch per sweep on ADR-0001 ready queue (src/sched/ready_queue.h);
//              lane.join_before_publish() joins every producing lane before queue arrival/publication;
//              membership frozen per sweep (compact_ordinal * ntasks + task), full epoch reseed
//
// ZERO hardcoded 128/32 literals (block shape derived from DeviceCaps; warp geometry from warpSize).
// ZERO hardcoded cudaSetDevice(0) (device ordinal from session config).
// ZERO global fallback slots when PointFn::kSmemResident is true; bounded exclusive fallback slots
// with chunking (never modulo aliasing) otherwise.
#pragma once
#include <cooperative_groups.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#include "core/executor.h"
#include "sched/ready_queue.h"

namespace swg {
namespace cuda_exec {

// Queue control words beyond rq_step's four (src/sched/ready_queue.h).
enum : int32_t { kCtlFailures = 4, kCtlFirstError = 5, kCtlExpect = 6, kCtlWorkers = 7, kCtlWords = 8 };
constexpr int32_t kRqErrCounts = 100;
enum : int32_t { kXStatBadGuards = 0, kXStatQueueAtomics = 1, kXStatQueueEmptyPolls = 2, kXStatSmemCanaryChecks = 3, kXStatWords = 4 };
// Debug-only 16-byte-aligned head+tail SMEM guard words per worker (0 bytes & 0 instructions in release builds).
constexpr int32_t kSmemDebugGuard = kDebugChecks ? 4 : 0;
// Pad per-worker SMEM payload to 16 bytes (4 reals) so debug head/tail canaries and every worker's
// SMEM slice stay strictly 16-byte aligned even for odd MSC (e.g. Canairy 36x31: 3*31=93 -> 96 reals).
SWG_FN constexpr int32_t align_reals_16b(int32_t n) { return n > 0 ? (((n + 3) / 4) * 4) : 0; }
SWG_FN constexpr int32_t smem_worker_stride(int32_t payload_reals) {
  return payload_reals > 0 ? (align_reals_16b(payload_reals) + 2 * kSmemDebugGuard) : 0;
}

// Device-scope atomics with explicit memory orders (ADR-0001 §8, ADR-0003 §3, FINDINGS E17).
// Diagnostic 20305 ("Fall back to use membar" on < sm_70) suppressed ONLY for these atomics.
#pragma nv_diag_suppress 20305
struct DevAtomics {
  __device__ static int32_t fetch_add_relaxed(int32_t* p, int32_t v) { return __nv_atomic_fetch_add(p, v, __NV_ATOMIC_RELAXED, __NV_THREAD_SCOPE_DEVICE); }
  __device__ static int32_t fetch_sub_acq_rel(int32_t* p, int32_t v) { return __nv_atomic_fetch_sub(p, v, __NV_ATOMIC_ACQ_REL, __NV_THREAD_SCOPE_DEVICE); }
  __device__ static int32_t load_acquire(int32_t* p) { return __nv_atomic_load_n(p, __NV_ATOMIC_ACQUIRE, __NV_THREAD_SCOPE_DEVICE); }
  __device__ static int32_t load_relaxed(int32_t* p) { return __nv_atomic_load_n(p, __NV_ATOMIC_RELAXED, __NV_THREAD_SCOPE_DEVICE); }
  __device__ static void store_release(int32_t* p, int32_t v) { __nv_atomic_store_n(p, v, __NV_ATOMIC_RELEASE, __NV_THREAD_SCOPE_DEVICE); }
  __device__ static void store_relaxed(int32_t* p, int32_t v) { __nv_atomic_store_n(p, v, __NV_ATOMIC_RELAXED, __NV_THREAD_SCOPE_DEVICE); }
};

__device__ inline uint32_t stress_hash(uint32_t a, uint32_t b, uint32_t c) {
  uint32_t h = a * 0x9E3779B1u ^ (b + 0x7F4A7C15u) * 0x85EBCA6Bu ^ (c + 0x165667B1u) * 0xC2B2AE35u;
  h ^= h >> 15;
  h *= 0x2C1B3C6Du;
  h ^= h >> 12;
  h *= 0x297A2D39u;
  h ^= h >> 15;
  return h;
}

__device__ inline int32_t stress_delay(int32_t* word, uint32_t n) {
  int32_t s = 0;
  for (uint32_t i = 0; i < n; ++i) s += DevAtomics::load_relaxed(word);
  return s;
}

#if defined(SWG_DEBUG_CHECKS)
template <class PointFn, class Views, class Lane>
__device__ inline void exec_point_task(const Views& v, CaseHandle ch, int32_t task_idx, int32_t worker_slot, Lane& lane, real* raw_smem,
                                       int32_t smem_reals, real poison, uint32_t canary_bits, unsigned long long* xstats) {
  const int32_t eff_slot = PointFn::kSmemResident ? -1 : worker_slot;
  TaskHandle th{task_idx, PointFn::serial_rank(v, task_idx), eff_slot};
  const bool has_smem_guard = (raw_smem != nullptr && smem_reals > 0);
  const int32_t aligned_reals = align_reals_16b(smem_reals);
  // Keep payload_smem strictly in the shared address space (never fold nullptr + kSmemDebugGuard -> literal 16,
  // which breaks ptxas shared-space lowering on BlockLane where local_worker_id() == 0).
  real* const payload_smem = has_smem_guard ? (raw_smem + kSmemDebugGuard) : nullptr;
  if (has_smem_guard) {
    const real canary = __uint_as_float(canary_bits);
    if (lane.leader()) {
      for (int32_t g = 0; g < kSmemDebugGuard; ++g) raw_smem[g] = canary;
      for (int32_t p = smem_reals; p < aligned_reals + kSmemDebugGuard; ++p) raw_smem[kSmemDebugGuard + p] = canary;
    }
    lane.barrier();
  }
  auto ws = PointFn::make_workspace(v, eff_slot, payload_smem);
  PointFn::poison(v, ws, lane, poison);
  PointFn::run(v, ch, th, ws, lane);
  if (has_smem_guard) {
    lane.barrier();
    if (lane.leader()) {
      unsigned long long bad = 0ull;
      for (int32_t g = 0; g < kSmemDebugGuard; ++g) {
        if (__float_as_uint(raw_smem[g]) != canary_bits) ++bad;
      }
      for (int32_t p = smem_reals; p < aligned_reals + kSmemDebugGuard; ++p) {
        if (__float_as_uint(raw_smem[kSmemDebugGuard + p]) != canary_bits) ++bad;
      }
      if (bad != 0ull) atomicAdd(&xstats[kXStatBadGuards], bad);
      atomicAdd(&xstats[kXStatSmemCanaryChecks], 1ull);
    }
    lane.barrier();
  }
}
#else
template <class PointFn, class Views, class Lane>
__device__ inline void exec_point_task(const Views& v, CaseHandle ch, int32_t task_idx, int32_t worker_slot, Lane& lane, real* smem, real poison) {
  (void)poison;
  const int32_t eff_slot = PointFn::kSmemResident ? -1 : worker_slot;
  TaskHandle th{task_idx, PointFn::serial_rank(v, task_idx), eff_slot};
  auto ws = PointFn::make_workspace(v, eff_slot, smem);
  PointFn::run(v, ch, th, ws, lane);
}
#endif

// levels / graph kernel: one chunk of a level. Worker wi in [0, chunk_n) handles instance
// gi = offset + wi, with exclusive fallback slot wi (zero modulo aliasing).
template <class PointFn, class Views, class Lane>
__global__ void level_kernel(Views v, const int32_t* case_list, const int32_t* logical_ids, int32_t first, int32_t count, int32_t offset,
                             int32_t chunk_n, int32_t smem_reals_per_worker, real poison
#if defined(SWG_DEBUG_CHECKS)
                             , uint32_t canary_bits, unsigned long long* xstats
#endif
) {
  extern __shared__ real s_mem[];
  Lane lane;
  const int32_t wi = Lane::worker_id();
  if (wi >= chunk_n) return;
  const uint32_t gi = static_cast<uint32_t>(offset) + static_cast<uint32_t>(wi);
  const uint32_t ucount = static_cast<uint32_t>(count);
  const int32_t compact = (gi < ucount) ? 0 : static_cast<int32_t>(gi / ucount);
  const int32_t task_idx = first + static_cast<int32_t>(gi - static_cast<uint32_t>(compact) * ucount);
  const int32_t slot = case_list[compact];
  const int32_t log_id = logical_ids ? logical_ids[compact] : slot;
  const int32_t smem_stride = smem_worker_stride(smem_reals_per_worker);
#if defined(SWG_DEBUG_CHECKS)
  real* const raw_smem = s_mem + static_cast<int64_t>(Lane::local_worker_id()) * smem_stride;
  exec_point_task<PointFn>(v, CaseHandle{log_id, slot, compact}, task_idx, wi, lane, raw_smem, smem_reals_per_worker, poison, canary_bits, xstats);
#else
  real* const smem = smem_reals_per_worker > 0 ? s_mem + static_cast<int64_t>(Lane::local_worker_id()) * smem_stride : nullptr;
  exec_point_task<PointFn>(v, CaseHandle{log_id, slot, compact}, task_idx, wi, lane, smem, poison);
#endif
}

// coop kernel: one cooperative launch per sweep. ALL blocks (including empty workers where wi >= n)
// execute the level loop uniformly and reach grid.sync() on every level (ADR-0006 §1).
template <class PointFn, class Views, class Lane>
__global__ void coop_kernel(Views v, const int32_t* case_list, const int32_t* logical_ids, const int32_t* level_ptr, int32_t nlevels,
                            int32_t nactive, int32_t nworkers, int32_t smem_reals_per_worker, real poison
#if defined(SWG_DEBUG_CHECKS)
                            , uint32_t canary_bits, unsigned long long* xstats
#endif
) {
  extern __shared__ real s_mem[];
  cooperative_groups::grid_group grid = cooperative_groups::this_grid();
  Lane lane;
  const int32_t wi = Lane::worker_id();
  const int32_t smem_stride = smem_worker_stride(smem_reals_per_worker);
#if defined(SWG_DEBUG_CHECKS)
  real* const raw_smem = s_mem + static_cast<int64_t>(Lane::local_worker_id()) * smem_stride;
#else
  real* const smem = smem_reals_per_worker > 0 ? s_mem + static_cast<int64_t>(Lane::local_worker_id()) * smem_stride : nullptr;
#endif
  for (int32_t l = 0; l < nlevels; ++l) {
    const int32_t first = level_ptr[l];
    const int32_t count = level_ptr[l + 1] - first;
    const int64_t n = static_cast<int64_t>(count) * static_cast<int64_t>(nactive);
    for (int64_t i = wi; i < n; i += nworkers) {
      const int32_t compact = static_cast<int32_t>(i / count);
      const int32_t task_idx = first + static_cast<int32_t>(i % count);
      const int32_t slot = case_list[compact];
      const int32_t log_id = logical_ids ? logical_ids[compact] : slot;
#if defined(SWG_DEBUG_CHECKS)
      exec_point_task<PointFn>(v, CaseHandle{log_id, slot, compact}, task_idx, wi, lane, raw_smem, smem_reals_per_worker, poison, canary_bits, xstats);
#else
      exec_point_task<PointFn>(v, CaseHandle{log_id, slot, compact}, task_idx, wi, lane, smem, poison);
#endif
      lane.barrier();  // exclusive worker workspace safe before reuse
    }
    grid.sync();
  }
}

// queue kernel: one persistent launch per sweep (ADR-0001). Dynamic shared memory holds the
// worker command mailbox s_cmd[workers_per_block] (16-byte aligned, zero hardcoded warp counts!)
// followed by per-worker SMEM planes. Every producing lane joins via lane.join_before_publish()
// before the leader executes queue arrival and publication.
template <class PointFn, class Views, class Lane>
__global__ void queue_kernel(Views v, const int32_t* case_list, const int32_t* logical_ids, RqShared q, int32_t stress, unsigned long long* xstats,
                             int32_t cmd_reals_pad, int32_t smem_reals_per_worker, real poison
#if defined(SWG_DEBUG_CHECKS)
                             , uint32_t canary_bits
#endif
) {
  extern __shared__ unsigned char s_raw[];
  int32_t* const s_cmd = reinterpret_cast<int32_t*>(s_raw);
  real* const s_planes = reinterpret_cast<real*>(s_raw + static_cast<size_t>(cmd_reals_pad) * sizeof(real));
  Lane lane;
  const int32_t wi = Lane::worker_id();
  const int32_t loc = Lane::local_worker_id();
  const int32_t smem_stride = smem_worker_stride(smem_reals_per_worker);
#if defined(SWG_DEBUG_CHECKS)
  real* const smem = s_planes + static_cast<int64_t>(loc) * smem_stride;
#else
  real* const smem = smem_reals_per_worker > 0 ? s_planes + static_cast<int64_t>(loc) * smem_stride : nullptr;
#endif
  RqWorker w;
  for (;;) {
    if (lane.leader()) {
      int32_t r;
      do {
        r = rq_step<DevAtomics>(w, q);
        if (stress & 1) {
          const uint32_t h = stress_hash(static_cast<uint32_t>(w.ticket), static_cast<uint32_t>(w.pc), static_cast<uint32_t>(wi) + w.atomics);
          if ((h & 7u) == 0u) (void)stress_delay(&q.ctl[kRqError], (h >> 8) % 400u);
        }
      } while (r == kRqStepAgain || r == kRqStepIdle);
      s_cmd[loc] = (r == kRqStepRun) ? w.inst : -1;
    }
    lane.barrier();  // broadcast: leader's acquire strongly-happens-before any lane touches task data
    const int32_t inst = s_cmd[loc];
    if (inst < 0) break;
    const int32_t compact = inst / q.ntasks;
    const int32_t task_idx = inst - compact * q.ntasks;
    const int32_t slot = case_list[compact];
    const int32_t log_id = logical_ids ? logical_ids[compact] : slot;
#if defined(SWG_DEBUG_CHECKS)
    exec_point_task<PointFn>(v, CaseHandle{log_id, slot, compact}, task_idx, wi, lane, smem, smem_reals_per_worker, poison, canary_bits, xstats);
#else
    exec_point_task<PointFn>(v, CaseHandle{log_id, slot, compact}, task_idx, wi, lane, smem, poison);
#endif
    if ((stress & 2) && lane.leader()) {
      const uint32_t h = stress_hash(static_cast<uint32_t>(inst), 0x5151u, static_cast<uint32_t>(stress));
      if ((h & 3u) == 0u) (void)stress_delay(&q.ctl[kRqError], (h >> 8) % 3000u);
    }
    lane.join_before_publish();  // join: every producing lane finishes before queue arrival/publication
  }
  if (lane.leader()) {
    atomicAdd(&xstats[kXStatQueueAtomics], static_cast<unsigned long long>(w.atomics));
    atomicAdd(&xstats[kXStatQueueEmptyPolls], static_cast<unsigned long long>(w.empty_polls));
  }
}

// Queue epoch seeding: checks previous sweep's rq_final_ok, latches errors, reseeds every mutable word.
static __global__ void queue_seed_kernel(int32_t* ctl, int32_t* slot, int32_t* indeg, const int32_t* indeg0, const int32_t* roots, int32_t nroots,
                                         int32_t ntasks, int32_t nactive, int32_t workers) {
  const int64_t n = static_cast<int64_t>(ntasks) * static_cast<int64_t>(nactive);
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) {
    indeg[i] = indeg0[i % ntasks];
    slot[i] = rq_seed_slot(static_cast<int32_t>(i), roots, nroots, ntasks, nactive);
  }
  if (i == 0) {
    if (ctl[kCtlExpect] >= 0 && !rq_final_ok(ctl, ctl[kCtlExpect], ctl[kCtlWorkers])) {
      ctl[kCtlFailures] += 1;
      if (ctl[kCtlFirstError] == 0) ctl[kCtlFirstError] = (ctl[kRqError] != kRqOk) ? ctl[kRqError] : kRqErrCounts;
    }
    ctl[kRqHead] = 0;
    ctl[kRqTail] = nroots * nactive;
    ctl[kRqDone] = 0;
    ctl[kRqError] = kRqOk;
    ctl[kCtlExpect] = static_cast<int32_t>(n);
    ctl[kCtlWorkers] = workers;
  }
}

// SMEM-tiled layout transpose (dir <-> freq) for one spectrum per block.
static __global__ void transpose_bins_kernel(real* state, int32_t mdc, int32_t msc, int32_t to_freq) {
  extern __shared__ real s_buf[];
  const int32_t nb = mdc * msc;
  real* const sp = state + static_cast<int64_t>(blockIdx.x) * nb;
  for (int32_t i = static_cast<int32_t>(threadIdx.x); i < nb; i += static_cast<int32_t>(blockDim.x)) s_buf[i] = sp[i];
  __syncthreads();
  for (int32_t i = static_cast<int32_t>(threadIdx.x); i < nb; i += static_cast<int32_t>(blockDim.x)) {
    const int32_t is = i / mdc, id = i - is * mdc;
    if (to_freq) sp[id * msc + is] = s_buf[i];
    else sp[i] = s_buf[id * msc + is];
  }
}

// Out-of-place transpose (src -> dst, safe even when spectrum > SMEM or during staged copy).
static __global__ void transpose_bins_oop_kernel(const real* src, real* dst, int64_t npoints, int32_t mdc, int32_t msc, int32_t to_freq) {
  const int32_t nb = mdc * msc;
  const int64_t total = npoints * static_cast<int64_t>(nb);
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int64_t p = idx / nb;
  const int32_t b = static_cast<int32_t>(idx - p * nb);
  const int32_t is = b / mdc, id = b - is * mdc;
  if (to_freq) dst[p * nb + id * msc + is] = src[p * nb + b];
  else dst[p * nb + b] = src[p * nb + id * msc + is];
}

static __global__ void slot_fill_kernel(real* slots, int64_t n, int32_t stride, int32_t guard, real canary, real nan) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const int32_t pos = static_cast<int32_t>(i % stride);
  slots[i] = (pos < guard || pos >= stride - guard) ? canary : nan;
}

static __global__ void slot_check_kernel(const real* slots, int64_t n, int32_t stride, int32_t guard, unsigned int canary_bits,
                                         unsigned long long* bad) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const int32_t pos = static_cast<int32_t>(i % stride);
  if (pos < guard || pos >= stride - guard) {
    if (__float_as_uint(slots[i]) != canary_bits) atomicAdd(bad, 1ull);
  }
}

inline bool query_device_caps(int32_t device_ordinal, DeviceCaps* caps, double* seconds_context, std::string* err) {
  const auto t0 = std::chrono::steady_clock::now();
  int dev_count = 0;
  cudaError_t e = cudaGetDeviceCount(&dev_count);
  if (e != cudaSuccess) {
    if (err) *err = std::string("cuda: cudaGetDeviceCount: ") + cudaGetErrorString(e);
    return false;
  }
  if (device_ordinal < 0 || device_ordinal >= dev_count) {
    if (err)
      *err = "cuda: device ordinal " + std::to_string(device_ordinal) + " out of range 0.." + std::to_string(dev_count - 1);
    return false;
  }
  e = cudaSetDevice(device_ordinal);
  if (e != cudaSuccess) {
    if (err) *err = std::string("cuda: cudaSetDevice: ") + cudaGetErrorString(e);
    return false;
  }
  e = cudaFree(nullptr);
  if (e != cudaSuccess) {
    if (err) *err = std::string("cuda: context creation: ") + cudaGetErrorString(e);
    return false;
  }
  cudaDeviceProp prop;
  e = cudaGetDeviceProperties(&prop, device_ordinal);
  if (e != cudaSuccess) {
    if (err) *err = std::string("cuda: cudaGetDeviceProperties: ") + cudaGetErrorString(e);
    return false;
  }
  int driver = 0, runtime = 0, coop_ok = 0, smem_optin = 0;
  cudaDriverGetVersion(&driver);
  cudaRuntimeGetVersion(&runtime);
  cudaDeviceGetAttribute(&coop_ok, cudaDevAttrCooperativeLaunch, device_ordinal);
  if (cudaDeviceGetAttribute(&smem_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, device_ordinal) != cudaSuccess || smem_optin <= 0)
    smem_optin = static_cast<int>(prop.sharedMemPerBlock);
  caps->device_ordinal = device_ordinal;
  caps->name = prop.name;
  caps->cc_major = prop.major;
  caps->cc_minor = prop.minor;
  caps->sm_count = prop.multiProcessorCount;
  caps->warp_size = prop.warpSize;
  caps->max_threads_per_block = prop.maxThreadsPerBlock;
  caps->max_threads_per_sm = prop.maxThreadsPerMultiProcessor;
  caps->max_grid_x = prop.maxGridSize[0];
  caps->shared_mem_per_block = static_cast<size_t>(prop.sharedMemPerBlock);
  caps->shared_mem_per_block_optin =
      static_cast<size_t>(smem_optin) > caps->shared_mem_per_block ? static_cast<size_t>(smem_optin) : caps->shared_mem_per_block;
  caps->shared_mem_per_sm = static_cast<size_t>(prop.sharedMemPerMultiprocessor);
  caps->cooperative_launch = coop_ok != 0;
  caps->driver_version = driver;
  caps->runtime_version = runtime;
  if (seconds_context)
    *seconds_context = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  return true;
}

}  // namespace cuda_exec

// --- Unified CUDA Executor -------------------------------------------------------------------------
template <class PointFn, class Views, class LayoutPolicy, class FpProfile = ActiveFpProfile, class SmemPointFn = PointFn,
          class SplitBPointFn = SmemPointFn>
class CudaExecutor {
 public:
  enum class Exec { levels, graph, coop, queue };
  enum class Map { cta, warp, hybrid };

  ~CudaExecutor() { destroy_graphs(); }

  void set_stream(cudaStream_t st) { stream_ = st; }
  cudaStream_t stream() const { return stream_; }

  // Phase 1: parse config, query DeviceCaps for cfg.device_ordinal, validate schedules, compute slot
  // plan, and reserve executor regions in `arena` (caller reserves problem regions in the same arena
  // before ONE commit!). When `reserve_rebind_max` is true, reserves worst-case schedule capacity
  // for `max_ntasks_hint` so `rebind_schedules()` can update schedules in place with ZERO allocations.
  bool plan_and_reserve(int32_t capacity, const SweepSchedule sched[4], const UnifiedExecConfig& cfg, int32_t slot_reals, int32_t slot_guard,
                        int32_t smem_reals_per_worker, int32_t extra_case_ints, Arena* arena, std::string* err, bool enable_split_b = false,
                        bool reserve_rebind_max = false, int32_t max_ntasks_hint = 0) {
    cfg_ = cfg;
    capacity_ = capacity;
    nactive_ = capacity;
    eff_slot_reals_ = PointFn::kSmemResident ? 0 : slot_reals;
    slot_guard_ = PointFn::kSmemResident ? 0 : slot_guard;
    smem_reals_ = smem_reals_per_worker;
    smem_stride_reals_ = cuda_exec::smem_worker_stride(smem_reals_);
    last_smem_canary_checks_ = 0;
    split_b_enabled_ = enable_split_b && (smem_reals_ > 0);
    rebind_reserved_ = reserve_rebind_max;
    max_ntasks_reserved_ = 0;
    residency_primary_ = 0;
    residency_split_ = 0;
    extra_case_ints_ = extra_case_ints;
    fatal_ = false;
    fatal_err_.clear();
    queue_ran_ = false;
    first_launch_done_ = false;
    metrics_ = UnifiedExecMetrics{};
    for (int s = 0; s < 4; ++s) sched_[s] = sched[s];

    if (!parse_config(err)) return false;
    if (!cuda_exec::query_device_caps(cfg.device_ordinal, &caps_, &metrics_.seconds_context, err)) return false;

    ExecShape sh;
    const int32_t eff_slot_reals = eff_slot_reals_;
    if (!validate_schedules(capacity, cfg.allow_zero_capacity, sched_, exec_ == Exec::queue, false, eff_slot_reals, slot_guard_, &sh, err))
      return false;
    shape_ = sh;
    stride_ = sh.stride;
    int32_t max_nt = max_ntasks_hint;
    for (int s = 0; s < 4; ++s)
      if (sched_[s].ntasks > max_nt) max_nt = sched_[s].ntasks;
    max_ntasks_reserved_ = max_nt;

    // Capability-derived launch geometry (ZERO hardcoded 128/32/49152 literals!)
    cta_block_threads_ = caps_.point_block_threads();
    helper_threads_ = caps_.helper_block_threads();
    const int32_t default_wpb = caps_.warps_per_block(cta_block_threads_);
    size_t smem_lim = caps_.shared_mem_per_block_optin > 0 ? caps_.shared_mem_per_block_optin : caps_.shared_mem_per_block;
    if (cfg_.smem_cap_override > 0 && cfg_.smem_cap_override < smem_lim) smem_lim = cfg_.smem_cap_override;

    auto active_fn = [&](bool warp_lane, bool split_b) -> const void* {
      if (smem_reals_ > 0) {
        if (split_b) {
          if (exec_ == Exec::coop) {
            return warp_lane ? reinterpret_cast<const void*>(cuda_exec::coop_kernel<SplitBPointFn, Views, WarpLane>)
                             : reinterpret_cast<const void*>(cuda_exec::coop_kernel<SplitBPointFn, Views, BlockLane>);
          }
          if (exec_ == Exec::queue) {
            return warp_lane ? reinterpret_cast<const void*>(cuda_exec::queue_kernel<SplitBPointFn, Views, WarpLane>)
                             : reinterpret_cast<const void*>(cuda_exec::queue_kernel<SplitBPointFn, Views, BlockLane>);
          }
          return warp_lane ? reinterpret_cast<const void*>(cuda_exec::level_kernel<SplitBPointFn, Views, WarpLane>)
                           : reinterpret_cast<const void*>(cuda_exec::level_kernel<SplitBPointFn, Views, BlockLane>);
        }
        if (exec_ == Exec::coop) {
          return warp_lane ? reinterpret_cast<const void*>(cuda_exec::coop_kernel<SmemPointFn, Views, WarpLane>)
                           : reinterpret_cast<const void*>(cuda_exec::coop_kernel<SmemPointFn, Views, BlockLane>);
        }
        if (exec_ == Exec::queue) {
          return warp_lane ? reinterpret_cast<const void*>(cuda_exec::queue_kernel<SmemPointFn, Views, WarpLane>)
                           : reinterpret_cast<const void*>(cuda_exec::queue_kernel<SmemPointFn, Views, BlockLane>);
        }
        return warp_lane ? reinterpret_cast<const void*>(cuda_exec::level_kernel<SmemPointFn, Views, WarpLane>)
                         : reinterpret_cast<const void*>(cuda_exec::level_kernel<SmemPointFn, Views, BlockLane>);
      }
      if (exec_ == Exec::coop) {
        return warp_lane ? reinterpret_cast<const void*>(cuda_exec::coop_kernel<PointFn, Views, WarpLane>)
                         : reinterpret_cast<const void*>(cuda_exec::coop_kernel<PointFn, Views, BlockLane>);
      }
      if (exec_ == Exec::queue) {
        return warp_lane ? reinterpret_cast<const void*>(cuda_exec::queue_kernel<PointFn, Views, WarpLane>)
                         : reinterpret_cast<const void*>(cuda_exec::queue_kernel<PointFn, Views, BlockLane>);
      }
      return warp_lane ? reinterpret_cast<const void*>(cuda_exec::level_kernel<PointFn, Views, WarpLane>)
                       : reinterpret_cast<const void*>(cuda_exec::level_kernel<PointFn, Views, BlockLane>);
    };
    auto set_optin_smem = [&](const void* fn, size_t bytes, std::string* e) -> bool {
      if (bytes <= caps_.shared_mem_per_block) return true;
      return ok(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(bytes)), "opt-in dynamic shared memory", e);
    };

    // Select occupancy-optimal warps-per-block for WarpLane dynamically via DeviceCaps + occupancy query
    // (when smem_reals_ > 0 or low-width concurrency, smaller wpb spreads warps across all SMs and fits
    // larger per-warp SMEM tiles without any card literal).
    wpb_warp_ = default_wpb;
    if (map_ == Map::warp || (map_ == Map::hybrid && smem_reals_ > 0)) {
      const int32_t max_wpb_dev = caps_.warps_per_block(caps_.max_threads_per_block);
      const int32_t ws = caps_.warp_size > 0 ? caps_.warp_size : 1;
      const void* wfn = active_fn(true, split_b_enabled_);
      const int64_t peak_work = static_cast<int64_t>(sh.maxw) * static_cast<int64_t>(capacity_ > 0 ? capacity_ : 1);
      const bool low_conc = (map_ == Map::warp) && (peak_work <= static_cast<int64_t>(caps_.sm_count) * 4);
      int32_t best_wpb = 0;
      int64_t best_warps = -1;
      const int32_t cands[3] = {1, 2, default_wpb};
      for (int ci = 0; ci < 3; ++ci) {
        const int32_t w = cands[ci];
        if (w <= 0 || w > max_wpb_dev) continue;
        if (ci > 0 && w == cands[ci - 1]) continue;
        const int32_t pad = ((w + 3) / 4) * 4;
        const size_t sb =
            static_cast<size_t>(smem_stride_reals_) * sizeof(real) * static_cast<size_t>(w) +
            (exec_ == Exec::queue ? static_cast<size_t>(pad) * sizeof(real) : size_t(0));
        if (sb > smem_lim) continue;
        if (!set_optin_smem(wfn, sb, err)) return false;
        int psm = 0;
        if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&psm, wfn, w * ws, sb) != cudaSuccess || psm <= 0) continue;
        const int64_t dev_warps = static_cast<int64_t>(psm) * static_cast<int64_t>(w) * static_cast<int64_t>(caps_.sm_count);
        if (low_conc && w == 1 && dev_warps > 0) {
          best_wpb = 1;
          best_warps = dev_warps;
          break;
        }
        if (dev_warps > best_warps) {
          best_warps = dev_warps;
          best_wpb = w;
        }
      }
      if (best_wpb > 0) wpb_warp_ = best_wpb;
    }
    warp_block_threads_ = wpb_warp_ * (caps_.warp_size > 0 ? caps_.warp_size : 1);
    block_threads_ = (map_ == Map::warp) ? warp_block_threads_ : cta_block_threads_;

    // Dynamic SMEM per block (for queue, prepend 16B-aligned command mailbox for local workers)
    cmd_pad_reals_cta_ = 4;  // 16 bytes for 1 int32
    const int32_t cmd_ints_warp = ((wpb_warp_ + 3) / 4) * 4;
    cmd_pad_reals_warp_ = cmd_ints_warp;  // 16B aligned
    smem_cta_ = static_cast<size_t>(smem_stride_reals_) * sizeof(real);
    smem_warp_ = smem_cta_ * static_cast<size_t>(wpb_warp_);
    qsmem_cta_ = static_cast<size_t>(cmd_pad_reals_cta_) * sizeof(real) + smem_cta_;
    qsmem_warp_ = static_cast<size_t>(cmd_pad_reals_warp_) * sizeof(real) + smem_warp_;

    const size_t active_smem = (exec_ == Exec::queue) ? (map_ == Map::warp ? qsmem_warp_ : qsmem_cta_)
                                                      : (map_ == Map::warp ? smem_warp_ : smem_cta_);
    const size_t check_smem = (map_ == Map::hybrid) ? (smem_warp_ > smem_cta_ ? smem_warp_ : smem_cta_) : active_smem;
    if (check_smem > smem_lim)
      return fail(err, "cuda: required dynamic shared memory (" + std::to_string(check_smem) + " B) exceeds per-block limit (" +
                           std::to_string(smem_lim) + " B)");
    if (map_ == Map::hybrid) {
      if (!set_optin_smem(active_fn(false, false), smem_cta_, err) || !set_optin_smem(active_fn(true, false), smem_warp_, err)) return false;
      if (split_b_enabled_ &&
          (!set_optin_smem(active_fn(false, true), smem_cta_, err) || !set_optin_smem(active_fn(true, true), smem_warp_, err)))
        return false;
    } else {
      if (!set_optin_smem(active_fn(map_ == Map::warp, false), active_smem, err)) return false;
      if (split_b_enabled_ && !set_optin_smem(active_fn(map_ == Map::warp, true), active_smem, err)) return false;
    }
    if (exec_ == Exec::graph && split_b_enabled_) {
      if (!set_optin_smem(reinterpret_cast<const void*>(cuda_exec::level_kernel<SmemPointFn, Views, BlockLane>), smem_cta_, err) ||
          !set_optin_smem(reinterpret_cast<const void*>(cuda_exec::level_kernel<SmemPointFn, Views, WarpLane>), smem_warp_, err))
        return false;
    }

    const int32_t wpb = (map_ == Map::warp) ? wpb_warp_ : 1;
    WorkerPlan plan;
    blocks_split_ = 0;
    workers_split_ = 0;
    if (exec_ == Exec::coop || exec_ == Exec::queue) {
      int per_sm = 0;
      const void* fn = active_fn(map_ == Map::warp, false);
      if (!ok(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, fn, block_threads_, active_smem), "occupancy query", err)) return false;
      residency_primary_ = per_sm * caps_.sm_count;
      metrics_.residency_blocks = residency_primary_;
      if (exec_ == Exec::coop && !caps_.cooperative_launch) return fail(err, "cuda: the device does not support cooperative launches");
      if (!plan_resident(sh, cfg_.workers, wpb, residency_primary_, caps_.max_grid_x, exec_ == Exec::coop, exec_ == Exec::queue, &plan, err))
        return false;
      blocks_ = plan.blocks;
      workers_ = plan.workers;
      nslots_ = (PointFn::kSmemResident || eff_slot_reals == 0) ? 0 : plan.nslots;
      if (rebind_reserved_ && !PointFn::kSmemResident && eff_slot_reals > 0) {
        const int64_t cap_w = static_cast<int64_t>(residency_primary_) * static_cast<int64_t>(wpb);
        const int64_t max_work = static_cast<int64_t>(max_ntasks_reserved_) * static_cast<int64_t>(capacity_ > 0 ? capacity_ : 1);
        const int32_t worst = static_cast<int32_t>(cap_w < max_work ? cap_w : max_work);
        if (worst > nslots_) nslots_ = worst;
      }
      if (split_b_enabled_) {
        int per_sm_s = 0;
        const void* fns = active_fn(map_ == Map::warp, true);
        if (!ok(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm_s, fns, block_threads_, active_smem), "split occupancy query", err))
          return false;
        residency_split_ = per_sm_s * caps_.sm_count;
        WorkerPlan splan;
        if (!plan_resident(sh, cfg_.workers, wpb, residency_split_, caps_.max_grid_x, exec_ == Exec::coop, exec_ == Exec::queue, &splan, err)) return false;
        blocks_split_ = splan.blocks;
        workers_split_ = splan.workers;
        metrics_.residency_blocks = residency_split_;
        if (!SplitBPointFn::kSmemResident && eff_slot_reals > 0) {
          int32_t need = splan.nslots > splan.workers ? splan.nslots : splan.workers;
          if (rebind_reserved_) {
            const int64_t cap_w = static_cast<int64_t>(residency_split_) * static_cast<int64_t>(wpb);
            const int64_t max_work = static_cast<int64_t>(max_ntasks_reserved_) * static_cast<int64_t>(capacity_ > 0 ? capacity_ : 1);
            const int32_t worst = static_cast<int32_t>(cap_w < max_work ? cap_w : max_work);
            if (worst > need) need = worst;
          }
          if (need > nslots_) nslots_ = need;
        }
      } else {
        residency_split_ = residency_primary_;
        blocks_split_ = blocks_;
        workers_split_ = workers_;
      }
    } else {
      if (!plan_levels_bounded(sh, PointFn::kSmemResident || eff_slot_reals == 0, map_ != Map::cta, wpb_warp_, cfg_.max_slots, caps_.max_grid_x,
                               &plan, err))
        return false;
      blocks_ = 0;
      workers_ = 0;
      nslots_ = plan.nslots;
    }

    const int64_t rebind_inst =
        rebind_reserved_ ? (static_cast<int64_t>(capacity_ > 0 ? capacity_ : 1) * static_cast<int64_t>(max_ntasks_reserved_)) : int64_t(0);
    const int64_t inst = (sh.inst > rebind_inst ? sh.inst : rebind_inst) > 0 ? (sh.inst > rebind_inst ? sh.inst : rebind_inst) : 1;
    if (nslots_ > 0 && stride_ > 0 &&
        !helper_blocks(static_cast<int64_t>(nslots_) * stride_, helper_threads_, caps_.max_grid_x, "slot fill", err))
      return false;
    if (!helper_blocks(inst, helper_threads_, caps_.max_grid_x, "queue seed", err)) return false;

    bool reg_ok = true;
    auto reg = [&](const std::string& name, int64_t count, int64_t elem) {
      uint64_t bytes = 0;
      if (!reg_ok || !region_bytes(count, elem, name.c_str(), &bytes, err)) {
        reg_ok = false;
        return -1;
      }
      return arena->reserve(name, bytes);
    };

    if (nslots_ > 0 && stride_ > 0) r_slots_ = reg("task slots", static_cast<int64_t>(nslots_) * stride_, sizeof(real));
    else r_slots_ = -1;
    // Active map buffer layout: [active_cases (cap)] [extra_case_ints (cap if requested)] [logical_ids (cap)]
    // Note: keep [active_cases][extra_case_ints] contiguous at offset 0 and capacity so existing case_seed_offset works!
    const int64_t cap_alloc = capacity_ > 0 ? capacity_ : 1;
    const int64_t case_words = static_cast<int64_t>(2 + (extra_case_ints_ > 0 ? 1 : 0)) * cap_alloc;
    r_cases_ = reg("active cases + logical ids", case_words, sizeof(int32_t));
    r_xstats_ = reg("executor stats", cuda_exec::kXStatWords, sizeof(unsigned long long));
    if (exec_ == Exec::coop) {
      for (int s = 0; s < 4; ++s) {
        const int64_t nlev_cap = rebind_reserved_
                                     ? std::max<int64_t>(static_cast<int64_t>(sched_[s].level_ptr.size()),
                                                         static_cast<int64_t>(max_ntasks_reserved_) + 2)
                                     : static_cast<int64_t>(sched_[s].level_ptr.size());
        r_levels_[s] = reg("level table sweep " + std::to_string(s + 1), nlev_cap, sizeof(int32_t));
      }
    }
    if (exec_ == Exec::queue) {
      r_qctl_ = reg("queue control", cuda_exec::kCtlWords, sizeof(int32_t));
      r_qslot_ = reg("queue slots", inst, sizeof(int32_t));
      r_qindeg_ = reg("queue dependency counters", inst, sizeof(int32_t));
      for (int s = 0; s < 4; ++s) {
        const SweepSchedule& t = sched_[s];
        fixed_[s] = (cfg_.queue_succ == "auto") && !t.succ2.empty();
        const int64_t nt_cap = rebind_reserved_ ? std::max<int64_t>(static_cast<int64_t>(t.indeg.size()), max_ntasks_reserved_)
                                                : static_cast<int64_t>(t.indeg.size());
        const int64_t rt_cap = rebind_reserved_ ? std::max<int64_t>(static_cast<int64_t>(t.roots.size()), max_ntasks_reserved_)
                                                : static_cast<int64_t>(t.roots.size());
        r_qindeg0_[s] = reg("queue indegrees sweep " + std::to_string(s + 1), nt_cap + 1, sizeof(int32_t));
        r_qroots_[s] = reg("queue roots sweep " + std::to_string(s + 1), rt_cap + 1, sizeof(int32_t));
        if (fixed_[s]) {
          const int64_t s2_cap =
              rebind_reserved_ ? std::max<int64_t>(static_cast<int64_t>(t.succ2.size()), 2 * static_cast<int64_t>(max_ntasks_reserved_))
                               : static_cast<int64_t>(t.succ2.size());
          r_qsucc_[s] = reg("queue successors (fixed) sweep " + std::to_string(s + 1), s2_cap + 2, sizeof(int32_t));
        } else {
          const int64_t sp_cap = rebind_reserved_
                                     ? std::max<int64_t>(static_cast<int64_t>(t.succ_ptr.size()), static_cast<int64_t>(max_ntasks_reserved_) + 2)
                                     : static_cast<int64_t>(t.succ_ptr.size());
          const int64_t sc_cap =
              rebind_reserved_ ? std::max<int64_t>(static_cast<int64_t>(t.succ.size()), 6 * static_cast<int64_t>(max_ntasks_reserved_))
                               : static_cast<int64_t>(t.succ.size());
          r_qsuccptr_[s] = reg("queue successor index sweep " + std::to_string(s + 1), sp_cap, sizeof(int32_t));
          r_qsucc_[s] = reg("queue successors (CSR) sweep " + std::to_string(s + 1), sc_cap + 1, sizeof(int32_t));
        }
      }
    }
    if (!reg_ok) return false;

    seen_.assign(static_cast<size_t>(capacity_), 0);
    level_seconds_.assign(static_cast<size_t>(sh.maxlev > 0 ? sh.maxlev : 1), 0.0);
    host_cases_.assign(static_cast<size_t>(case_words), 0);
    staged_cases_.assign(static_cast<size_t>(cap_alloc), 0);
    staged_logical_.assign(static_cast<size_t>(cap_alloc), 0);
    for (int32_t b = 0; b < capacity_; ++b) {
      host_cases_[static_cast<size_t>(b)] = b;
      host_cases_[logical_offset(b)] = b;
    }

    metrics_.caps = caps_;
    metrics_.executor = cfg_.executor;
    metrics_.mapping = cfg_.mapping;
    metrics_.layout = LayoutPolicy::name();
    metrics_.profile = FpProfile::name();
    metrics_.queue_succ = (exec_ != Exec::queue) ? ""
                          : (fixed_[0] && fixed_[1] && fixed_[2] && fixed_[3]) ? "fixed"
                          : (fixed_[0] || fixed_[1] || fixed_[2] || fixed_[3]) ? "mixed"
                                                                               : "csr";
    metrics_.slots = nslots_;
    metrics_.threads_per_block = block_threads_;
    metrics_.workers = split_b_enabled_ ? workers_split_ : workers_;
    metrics_.blocks = split_b_enabled_ ? blocks_split_ : blocks_;
    metrics_.smem_bytes = static_cast<int32_t>(active_smem);
    arena_ = arena;
    return true;
  }

  // Phase 2: after arena->commit(), upload schedule tables, active list, queue control, and build graphs.
  template <class ViewsForSweepFn>
  bool upload_and_finalize(const int32_t* extra_case_data, uint32_t canary_bits, ViewsForSweepFn views_fn, std::string* err) {
    canary_bits_ = canary_bits;
    last_smem_canary_checks_ = 0;
    if (extra_case_ints_ > 0 && extra_case_data) {
      for (int32_t b = 0; b < capacity_; ++b) host_cases_[extra_offset(b)] = extra_case_data[b];
    }
    if (!up(r_cases_, host_cases_.data(), host_cases_.size() * sizeof(int32_t), "upload cases", err)) return false;
    if (!ok(stream_ ? cudaMemsetAsync(arena_->ptr(r_xstats_), 0, cuda_exec::kXStatWords * sizeof(unsigned long long), stream_)
                    : cudaMemset(arena_->ptr(r_xstats_), 0, cuda_exec::kXStatWords * sizeof(unsigned long long)),
            "clear xstats", err))
      return false;
    for (int s = 0; s < 4; ++s) {
      const SweepSchedule& t = sched_[s];
      if (exec_ == Exec::coop && !up(r_levels_[s], t.level_ptr.data(), t.level_ptr.size() * sizeof(int32_t), "upload levels", err)) return false;
      if (exec_ == Exec::queue) {
        if (!up(r_qindeg0_[s], t.indeg.data(), t.indeg.size() * sizeof(int32_t), "upload indegrees", err) ||
            !up(r_qroots_[s], t.roots.data(), t.roots.size() * sizeof(int32_t), "upload roots", err))
          return false;
        if (fixed_[s]) {
          if (!up(r_qsucc_[s], t.succ2.data(), t.succ2.size() * sizeof(int32_t), "upload successors", err)) return false;
        } else {
          if (!up(r_qsuccptr_[s], t.succ_ptr.data(), t.succ_ptr.size() * sizeof(int32_t), "upload successor index", err) ||
              !up(r_qsucc_[s], t.succ.data(), t.succ.size() * sizeof(int32_t), "upload successors", err))
            return false;
        }
      }
    }
    if (exec_ == Exec::queue) {
      const int32_t ctl0[cuda_exec::kCtlWords] = {0, 0, 0, 0, 0, 0, -1, 0};
      if (!up(r_qctl_, ctl0, sizeof ctl0, "init queue control", err)) return false;
    }
    if (exec_ == Exec::graph && !build_graphs(views_fn, err)) return false;
    created_ = true;
    return true;
  }

  // Zero-allocation in-place schedule update on the executor's dedicated stream (lane m2-stage21-serve):
  // re-uploads level/queue schedule tables into pre-reserved arena regions without any cudaMalloc/cudaFree.
  template <class ViewsForSweepFn>
  bool rebind_schedules(const SweepSchedule sched[4], ViewsForSweepFn views_fn, std::string* err) {
    if (!created_) return fail(err, "cuda: rebind_schedules called before upload_and_finalize");
    if (!rebind_reserved_) return fail(err, "cuda: executor was not created with rebind capacity reserved");
    if (fatal_) return fail(err, fatal_err_);
    if (!sync_stream("sync before schedule rebind", err)) return false;

    ExecShape sh;
    if (!validate_schedules(capacity_, cfg_.allow_zero_capacity, sched, exec_ == Exec::queue, false, eff_slot_reals_, slot_guard_, &sh, err))
      return false;

    const int32_t wpb = (map_ == Map::warp) ? wpb_warp_ : 1;
    int32_t new_blocks = blocks_, new_workers = workers_;
    int32_t new_blocks_split = blocks_split_, new_workers_split = workers_split_;
    if (exec_ == Exec::coop || exec_ == Exec::queue) {
      WorkerPlan plan;
      if (!plan_resident(sh, cfg_.workers, wpb, residency_primary_, caps_.max_grid_x, exec_ == Exec::coop, exec_ == Exec::queue, &plan, err))
        return false;
      new_blocks = plan.blocks;
      new_workers = plan.workers;
      if (!PointFn::kSmemResident && eff_slot_reals_ > 0 && new_workers > nslots_)
        return fail(err, "cuda: rebind worker count exceeds reserved task slots");
      if (split_b_enabled_) {
        WorkerPlan splan;
        if (!plan_resident(sh, cfg_.workers, wpb, residency_split_, caps_.max_grid_x, exec_ == Exec::coop, exec_ == Exec::queue, &splan, err))
          return false;
        new_blocks_split = splan.blocks;
        new_workers_split = splan.workers;
        if (!SplitBPointFn::kSmemResident && eff_slot_reals_ > 0 && new_workers_split > nslots_)
          return fail(err, "cuda: rebind split worker count exceeds reserved task slots");
      } else {
        new_blocks_split = new_blocks;
        new_workers_split = new_workers;
      }
    }

    auto fits = [&](int r, uint64_t need, const char* what) -> bool {
      if (r < 0 || need > arena_->bytes(r)) {
        return fail(err, std::string("cuda: rebind ") + what + " (" + std::to_string(need) + " B) exceeds reserved region (" +
                             std::to_string(r >= 0 ? arena_->bytes(r) : 0ull) + " B)");
      }
      return true;
    };
    if (exec_ == Exec::queue) {
      const uint64_t inst_b = static_cast<uint64_t>(sh.inst > 0 ? sh.inst : 1) * sizeof(int32_t);
      if (!fits(r_qslot_, inst_b, "queue slots") || !fits(r_qindeg_, inst_b, "queue indeg")) return false;
      if (!helper_blocks(sh.inst > 0 ? sh.inst : 1, helper_threads_, caps_.max_grid_x, "queue seed", err)) return false;
    }
    for (int s = 0; s < 4; ++s) {
      const SweepSchedule& t = sched[s];
      if (exec_ == Exec::coop && !fits(r_levels_[s], t.level_ptr.size() * sizeof(int32_t), "level table")) return false;
      if (exec_ == Exec::queue) {
        const bool fx = (cfg_.queue_succ == "auto") && !t.succ2.empty();
        if (fx != fixed_[s]) return fail(err, "cuda: rebind changed queue successor mode");
        if (!fits(r_qindeg0_[s], t.indeg.size() * sizeof(int32_t), "queue indeg0") ||
            !fits(r_qroots_[s], t.roots.size() * sizeof(int32_t), "queue roots"))
          return false;
        if (fx) {
          if (!fits(r_qsucc_[s], t.succ2.size() * sizeof(int32_t), "queue succ2")) return false;
        } else {
          if (!fits(r_qsuccptr_[s], t.succ_ptr.size() * sizeof(int32_t), "queue succ_ptr") ||
              !fits(r_qsucc_[s], t.succ.size() * sizeof(int32_t), "queue succ"))
            return false;
        }
      }
    }

    for (int s = 0; s < 4; ++s) {
      const SweepSchedule& t = sched[s];
      if (exec_ == Exec::coop && !up(r_levels_[s], t.level_ptr.data(), t.level_ptr.size() * sizeof(int32_t), "rebind levels", err)) return false;
      if (exec_ == Exec::queue) {
        if (!up(r_qindeg0_[s], t.indeg.data(), t.indeg.size() * sizeof(int32_t), "rebind indegrees", err) ||
            !up(r_qroots_[s], t.roots.data(), t.roots.size() * sizeof(int32_t), "rebind roots", err))
          return false;
        if (fixed_[s]) {
          if (!up(r_qsucc_[s], t.succ2.data(), t.succ2.size() * sizeof(int32_t), "rebind successors", err)) return false;
        } else {
          if (!up(r_qsuccptr_[s], t.succ_ptr.data(), t.succ_ptr.size() * sizeof(int32_t), "rebind successor index", err) ||
              !up(r_qsucc_[s], t.succ.data(), t.succ.size() * sizeof(int32_t), "rebind successors", err))
            return false;
        }
      }
    }
    if (exec_ == Exec::queue) {
      const int32_t ctl0[cuda_exec::kCtlWords] = {0, 0, 0, 0, 0, 0, -1, 0};
      if (!up(r_qctl_, ctl0, sizeof ctl0, "rebind queue control", err)) return false;
      queue_ran_ = false;
    }

    for (int s = 0; s < 4; ++s) sched_[s] = sched[s];
    shape_ = sh;
    blocks_ = new_blocks;
    workers_ = new_workers;
    blocks_split_ = new_blocks_split;
    workers_split_ = new_workers_split;
    metrics_.workers = split_b_enabled_ ? workers_split_ : workers_;
    metrics_.blocks = split_b_enabled_ ? blocks_split_ : blocks_;
    if (static_cast<int32_t>(level_seconds_.size()) < sh.maxlev)
      level_seconds_.assign(static_cast<size_t>(sh.maxlev > 0 ? sh.maxlev : 1), 0.0);

    if (exec_ == Exec::graph) {
      for (int s = 0; s < 4; ++s) {
        if (gexec_[s]) cudaGraphExecDestroy(gexec_[s]);
        if (graph_[s]) cudaGraphDestroy(graph_[s]);
        gexec_[s] = nullptr;
        graph_[s] = nullptr;
        gnodes_[s].clear();
        gnode_meta_[s].clear();
      }
      if (!build_graphs(views_fn, err)) {
        latch_fatal("cuda: graph rebuild failed during schedule rebind (" + (err ? *err : std::string("unknown")) + ")");
        return false;
      }
    }
    return sync_stream("sync after schedule rebind", err);
  }

  // Transactional active-list update (ADR-0006 §3, m1a-exec H2): validates full list before mutation,
  // uploads only the active prefix, patches CUDA graphs transactionally, rolls back on failure, and
  // latches fatal_ if rollback fails.
  template <class ViewsForSweepFn>
  bool set_active(const int32_t* cases, int32_t n, ViewsForSweepFn views_fn, std::string* err, const int32_t* logical_ids = nullptr) {
    if (fatal_) return fail(err, fatal_err_);
    if (!validate_active(cases, n, capacity_, &seen_, err)) return false;
    for (int32_t i = 0; i < n; ++i) {
      staged_cases_[static_cast<size_t>(i)] = cases[i];
      staged_logical_[static_cast<size_t>(i)] = logical_ids ? logical_ids[i] : cases[i];
    }
    const bool next_custom_logical = custom_logical_ || (logical_ids != nullptr);
    if (n > 0) {
      if (!upload_active_prefix(staged_cases_.data(), n, err)) {
        std::string rb_err;
        if (nactive_ > 0 && !upload_active_prefix(host_cases_.data(), nactive_, &rb_err))
          latch_fatal("cuda: active-case upload failed and rollback failed (" + rb_err + ")");
        return false;
      }
      if (next_custom_logical) {
        if (!upload_logical_prefix(staged_logical_.data(), n, err)) {
          std::string rb_err;
          bool rb_ok = true;
          if (nactive_ > 0) {
            if (!upload_active_prefix(host_cases_.data(), nactive_, &rb_err)) rb_ok = false;
            if (custom_logical_ && !upload_logical_prefix(host_cases_.data() + logical_offset(0), nactive_, &rb_err)) rb_ok = false;
          }
          if (!rb_ok) latch_fatal("cuda: logical-id upload failed and rollback failed (" + rb_err + ")");
          return false;
        }
      }
    }
    if (exec_ == Exec::graph) {
      const double t0 = now();
      int fail_s = -1;
      size_t fail_idx = 0;
      for (int s = 0; s < 4 && fail_s < 0; ++s) {
        const Views v = views_fn(s);
        for (size_t ni = 0; ni < gnode_meta_[s].size(); ++ni) {
          if (!update_graph_node(s, ni, v, n, next_custom_logical, err)) {
            fail_s = s;
            fail_idx = ni;
            break;
          }
        }
      }
      if (fail_s >= 0) {
        bool rb_ok = true;
        std::string rb_err;
        for (int s = 0; s <= fail_s; ++s) {
          const Views v = views_fn(s);
          const size_t lim = (s == fail_s) ? fail_idx : gnode_meta_[s].size();
          for (size_t ni = 0; ni < lim; ++ni)
            if (!update_graph_node(s, ni, v, nactive_, custom_logical_, &rb_err)) rb_ok = false;
        }
        if (n > 0 && nactive_ > 0) {
          if (!upload_active_prefix(host_cases_.data(), nactive_, &rb_err)) rb_ok = false;
          if (next_custom_logical && !upload_logical_prefix(host_cases_.data() + logical_offset(0), nactive_, &rb_err))
            rb_ok = false;
        }
        if (!rb_ok) latch_fatal("cuda: graph node update failed and rollback failed (" + rb_err + ")");
        return false;
      }
      metrics_.seconds_graph_update += now() - t0;
    }
    for (int32_t i = 0; i < n; ++i) {
      host_cases_[static_cast<size_t>(i)] = staged_cases_[static_cast<size_t>(i)];
      host_cases_[logical_offset(i)] = staged_logical_[static_cast<size_t>(i)];
    }
    custom_logical_ = next_custom_logical;
    nactive_ = n;
    return true;
  }

  bool run_sweep(int sweep, const Views& v, bool profile_levels, UnifiedSweepStats* st, std::string* err, bool sync_sweep = true,
                 bool split_b = false) {
    if (fatal_) return fail(err, fatal_err_);
    const SweepSchedule& s = sched_[sweep];
    const int32_t* cl = case_list_dev();
    const int32_t* lid = custom_logical_ ? logical_list_dev() : nullptr;
    const bool use_sb = split_b && split_b_enabled_;
    const double t0 = now();
    st->launches = 0;
    st->level_seconds = nullptr;
    st->nlevels = s.nlevels();
    if (nactive_ == 0 || s.ntasks == 0) {
      st->wall_seconds = now() - t0;
      return true;
    }

    const bool graph_unsplit_fallback = (exec_ == Exec::graph && split_b_enabled_ && !use_sb);
    const bool run_levels_loop = (exec_ == Exec::levels || graph_unsplit_fallback);
    if (run_levels_loop) {
      for (int32_t l = 0; l < s.nlevels(); ++l) {
        const double tl = profile_levels ? now() : 0.0;
        const int32_t first = s.level_ptr[static_cast<size_t>(l)];
        const int32_t count = s.level_ptr[static_cast<size_t>(l) + 1] - first;
        const int64_t total_n = static_cast<int64_t>(count) * static_cast<int64_t>(nactive_);
        if (total_n <= 0) continue;
        const bool warp = (map_ == Map::warp) || (map_ == Map::hybrid && total_n >= cfg_.hybrid_min);
        const int64_t step = (!PointFn::kSmemResident && nslots_ > 0) ? static_cast<int64_t>(nslots_) : total_n;
        for (int64_t off = 0; off < total_n; off += step) {
          const int32_t chunk_n = static_cast<int32_t>((total_n - off < step) ? (total_n - off) : step);
          LevelShape ls;
          if (!level_launch_shape(chunk_n, 1, warp, wpb_warp_, &ls)) return fail(err, "cuda: level chunk shape overflow");
          if (ls.blocks == 0) continue;
          const size_t smem = warp ? smem_warp_ : smem_cta_;
          if (kDebugChecks && !fill_slots(err)) return false;
          const double tf = first_launch_done_ ? 0.0 : now();
          if (use_sb) {
            if (warp) {
              cuda_exec::level_kernel<SplitBPointFn, Views, WarpLane>
                  <<<static_cast<unsigned>(ls.blocks), static_cast<unsigned>(warp_block_threads_), smem, stream_>>>(
                      v, cl, lid, first, count, static_cast<int32_t>(off), chunk_n, smem_reals_, poison_value()
#if defined(SWG_DEBUG_CHECKS)
                      , canary_bits_, xstats_ptr()
#endif
                  );
            } else {
              cuda_exec::level_kernel<SplitBPointFn, Views, BlockLane>
                  <<<static_cast<unsigned>(ls.blocks), static_cast<unsigned>(cta_block_threads_), smem, stream_>>>(
                      v, cl, lid, first, count, static_cast<int32_t>(off), chunk_n, smem_reals_, poison_value()
#if defined(SWG_DEBUG_CHECKS)
                      , canary_bits_, xstats_ptr()
#endif
                  );
            }
          } else if (smem_reals_ > 0) {
            if (warp) {
              cuda_exec::level_kernel<SmemPointFn, Views, WarpLane>
                  <<<static_cast<unsigned>(ls.blocks), static_cast<unsigned>(warp_block_threads_), smem, stream_>>>(
                      v, cl, lid, first, count, static_cast<int32_t>(off), chunk_n, smem_reals_, poison_value()
#if defined(SWG_DEBUG_CHECKS)
                      , canary_bits_, xstats_ptr()
#endif
                  );
            } else {
              cuda_exec::level_kernel<SmemPointFn, Views, BlockLane>
                  <<<static_cast<unsigned>(ls.blocks), static_cast<unsigned>(cta_block_threads_), smem, stream_>>>(
                      v, cl, lid, first, count, static_cast<int32_t>(off), chunk_n, smem_reals_, poison_value()
#if defined(SWG_DEBUG_CHECKS)
                      , canary_bits_, xstats_ptr()
#endif
                  );
            }
          } else {
            if (warp) {
              cuda_exec::level_kernel<PointFn, Views, WarpLane>
                  <<<static_cast<unsigned>(ls.blocks), static_cast<unsigned>(warp_block_threads_), smem, stream_>>>(
                      v, cl, lid, first, count, static_cast<int32_t>(off), chunk_n, smem_reals_, poison_value()
#if defined(SWG_DEBUG_CHECKS)
                      , canary_bits_, xstats_ptr()
#endif
                  );
            } else {
              cuda_exec::level_kernel<PointFn, Views, BlockLane>
                  <<<static_cast<unsigned>(ls.blocks), static_cast<unsigned>(cta_block_threads_), smem, stream_>>>(
                      v, cl, lid, first, count, static_cast<int32_t>(off), chunk_n, smem_reals_, poison_value()
#if defined(SWG_DEBUG_CHECKS)
                      , canary_bits_, xstats_ptr()
#endif
                  );
            }
          }
          if (!ok(cudaGetLastError(), "launch", err)) return false;
          ++st->launches;
          ++metrics_.level_chunks;
          if (!first_launch_done_) {
            if (!sync_stream("sync after first launch", err)) return false;
            metrics_.seconds_first_launch = now() - tf;
            first_launch_done_ = true;
          }
          if (nslots_ > 0 && ls.workers > metrics_.slot_high_water) metrics_.slot_high_water = ls.workers;
          if (kDebugChecks && (!sync_stream("sync after launch", err) || !check_slots(ls.workers, err))) return false;
        }
        if (profile_levels) {
          if (!sync_stream("sync (profile)", err)) return false;
          level_seconds_[static_cast<size_t>(l)] = now() - tl;
        }
      }
    } else {
      if (kDebugChecks && !fill_slots(err)) return false;
      if (exec_ == Exec::graph) {
        const double tf = first_launch_done_ ? 0.0 : now();
        if (!ok(cudaGraphLaunch(gexec_[sweep], stream_), "graph launch", err)) return false;
        if (!first_launch_done_) {
          if (!sync_stream("sync after first graph launch", err)) return false;
          metrics_.seconds_first_launch = now() - tf;
          first_launch_done_ = true;
        }
        st->launches = 1;
        if (nslots_ > 0) metrics_.slot_high_water = nslots_;
      } else if (exec_ == Exec::coop) {
        Views vv = v;
        const int32_t* lp = static_cast<const int32_t*>(arena_->ptr(r_levels_[sweep]));
        const int32_t cur_blocks = use_sb ? blocks_split_ : blocks_;
        const int32_t cur_workers = use_sb ? workers_split_ : workers_;
        if (stride_ > 0 && cur_workers > nslots_)
          return fail(err, "cuda: coop worker count (" + std::to_string(cur_workers) + ") exceeds allocated task slots (" +
                               std::to_string(nslots_) + ")");
        int32_t nlev = s.nlevels(), nact = nactive_, nw = cur_workers, smr = smem_reals_;
        real poison = poison_value();
#if defined(SWG_DEBUG_CHECKS)
        uint32_t cb = canary_bits_;
        unsigned long long* xs = xstats_ptr();
        void* args[11] = {&vv, &cl, &lid, &lp, &nlev, &nact, &nw, &smr, &poison, &cb, &xs};
#else
        void* args[9] = {&vv, &cl, &lid, &lp, &nlev, &nact, &nw, &smr, &poison};
#endif
        const void* fn = use_sb
                             ? ((map_ == Map::warp) ? reinterpret_cast<const void*>(cuda_exec::coop_kernel<SplitBPointFn, Views, WarpLane>)
                                                    : reinterpret_cast<const void*>(cuda_exec::coop_kernel<SplitBPointFn, Views, BlockLane>))
                             : ((smem_reals_ > 0)
                                    ? ((map_ == Map::warp) ? reinterpret_cast<const void*>(cuda_exec::coop_kernel<SmemPointFn, Views, WarpLane>)
                                                           : reinterpret_cast<const void*>(cuda_exec::coop_kernel<SmemPointFn, Views, BlockLane>))
                                    : ((map_ == Map::warp) ? reinterpret_cast<const void*>(cuda_exec::coop_kernel<PointFn, Views, WarpLane>)
                                                           : reinterpret_cast<const void*>(cuda_exec::coop_kernel<PointFn, Views, BlockLane>)));
        const double tf = first_launch_done_ ? 0.0 : now();
        if (!ok(cudaLaunchCooperativeKernel(fn, dim3(static_cast<unsigned>(cur_blocks)), dim3(static_cast<unsigned>(block_threads_)), args,
                                            map_ == Map::warp ? smem_warp_ : smem_cta_, stream_),
                "cooperative launch", err))
          return false;
        if (!first_launch_done_) {
          if (!sync_stream("sync after first coop launch", err)) return false;
          metrics_.seconds_first_launch = now() - tf;
          first_launch_done_ = true;
        }
        st->launches = 1;
        if (nslots_ > 0) metrics_.slot_high_water = cur_workers;
      } else {
        const int32_t nt = s.ntasks;
        const int32_t n = static_cast<int32_t>(static_cast<int64_t>(nt) * static_cast<int64_t>(nactive_));
        const int32_t cur_blocks = use_sb ? blocks_split_ : blocks_;
        const int32_t cur_workers = use_sb ? workers_split_ : workers_;
        if (stride_ > 0 && cur_workers > nslots_)
          return fail(err, "cuda: queue worker count (" + std::to_string(cur_workers) + ") exceeds allocated task slots (" +
                               std::to_string(nslots_) + ")");
        RqShared q;
        q.ctl = static_cast<int32_t*>(arena_->ptr(r_qctl_));
        q.slot = static_cast<int32_t*>(arena_->ptr(r_qslot_));
        q.indeg = static_cast<int32_t*>(arena_->ptr(r_qindeg_));
        q.indeg0 = static_cast<const int32_t*>(arena_->ptr(r_qindeg0_[sweep]));
        q.succ_ptr = fixed_[sweep] ? nullptr : static_cast<const int32_t*>(arena_->ptr(r_qsuccptr_[sweep]));
        q.succ = static_cast<const int32_t*>(arena_->ptr(r_qsucc_[sweep]));
        q.ntasks = nt;
        q.n = n;
        q.poll_check_mask = 255;
        q.poll_limit = cfg_.poll_limit;
        q.mutant = cfg_.queue_mutant;
        const unsigned seed_blocks = static_cast<unsigned>((static_cast<int64_t>(n) + helper_threads_ - 1) / helper_threads_);
        cuda_exec::queue_seed_kernel<<<seed_blocks, static_cast<unsigned>(helper_threads_), 0, stream_>>>(
            q.ctl, q.slot, q.indeg, q.indeg0, static_cast<const int32_t*>(arena_->ptr(r_qroots_[sweep])), static_cast<int32_t>(s.roots.size()), nt,
            nactive_, cur_workers);
        if (!ok(cudaGetLastError(), "queue seed launch", err)) return false;
        unsigned long long* xs = static_cast<unsigned long long*>(arena_->ptr(r_xstats_));
        const double tf = first_launch_done_ ? 0.0 : now();
        if (use_sb) {
          if (map_ == Map::warp) {
            cuda_exec::queue_kernel<SplitBPointFn, Views, WarpLane>
                <<<static_cast<unsigned>(cur_blocks), static_cast<unsigned>(block_threads_), qsmem_warp_, stream_>>>(
                    v, cl, lid, q, cfg_.stress, xs, cmd_pad_reals_warp_, smem_reals_, poison_value()
#if defined(SWG_DEBUG_CHECKS)
                    , canary_bits_
#endif
                );
          } else {
            cuda_exec::queue_kernel<SplitBPointFn, Views, BlockLane>
                <<<static_cast<unsigned>(cur_blocks), static_cast<unsigned>(block_threads_), qsmem_cta_, stream_>>>(
                    v, cl, lid, q, cfg_.stress, xs, cmd_pad_reals_cta_, smem_reals_, poison_value()
#if defined(SWG_DEBUG_CHECKS)
                    , canary_bits_
#endif
                );
          }
        } else if (smem_reals_ > 0) {
          if (map_ == Map::warp) {
            cuda_exec::queue_kernel<SmemPointFn, Views, WarpLane>
                <<<static_cast<unsigned>(cur_blocks), static_cast<unsigned>(block_threads_), qsmem_warp_, stream_>>>(
                    v, cl, lid, q, cfg_.stress, xs, cmd_pad_reals_warp_, smem_reals_, poison_value()
#if defined(SWG_DEBUG_CHECKS)
                    , canary_bits_
#endif
                );
          } else {
            cuda_exec::queue_kernel<SmemPointFn, Views, BlockLane>
                <<<static_cast<unsigned>(cur_blocks), static_cast<unsigned>(block_threads_), qsmem_cta_, stream_>>>(
                    v, cl, lid, q, cfg_.stress, xs, cmd_pad_reals_cta_, smem_reals_, poison_value()
#if defined(SWG_DEBUG_CHECKS)
                    , canary_bits_
#endif
                );
          }
        } else {
          if (map_ == Map::warp) {
            cuda_exec::queue_kernel<PointFn, Views, WarpLane>
                <<<static_cast<unsigned>(cur_blocks), static_cast<unsigned>(block_threads_), qsmem_warp_, stream_>>>(
                    v, cl, lid, q, cfg_.stress, xs, cmd_pad_reals_warp_, smem_reals_, poison_value()
#if defined(SWG_DEBUG_CHECKS)
                    , canary_bits_
#endif
                );
          } else {
            cuda_exec::queue_kernel<PointFn, Views, BlockLane>
                <<<static_cast<unsigned>(cur_blocks), static_cast<unsigned>(block_threads_), qsmem_cta_, stream_>>>(
                    v, cl, lid, q, cfg_.stress, xs, cmd_pad_reals_cta_, smem_reals_, poison_value()
#if defined(SWG_DEBUG_CHECKS)
                    , canary_bits_
#endif
                );
          }
        }
        if (!ok(cudaGetLastError(), "queue launch", err)) return false;
        if (!first_launch_done_) {
          if (!sync_stream("sync after first queue launch", err)) return false;
          metrics_.seconds_first_launch = now() - tf;
          first_launch_done_ = true;
        }
        st->launches = 2;
        if (nslots_ > 0) metrics_.slot_high_water = cur_workers;
        metrics_.queue_tasks += static_cast<uint64_t>(n);
        ++metrics_.queue_sweeps;
        queue_ran_ = true;
      }
    }
    const bool must_sync = sync_sweep || profile_levels || kDebugChecks || (exec_ == Exec::queue && cfg_.check_each_sweep);
    if (must_sync && !sync_stream("sync at sweep end", err)) return false;
    st->wall_seconds = now() - t0;
    if (!run_levels_loop && kDebugChecks && !check_slots(nslots_, err)) return false;
    if (exec_ == Exec::queue && cfg_.check_each_sweep && !queue_verify(err)) return false;
    st->level_seconds = (profile_levels && exec_ == Exec::levels) ? level_seconds_.data() : nullptr;
    return true;
  }

  // Single-task D1 replay through the EXACT same level_kernel entry (ADR-0006 §1).
  bool run_single_task(const Views& v, int32_t single_case_dev_slot, std::string* err, bool use_smem = true) {
    if (fatal_) return fail(err, fatal_err_);
    if (single_case_dev_slot < 0 || single_case_dev_slot >= capacity_)
      return fail(err, "cuda: replay slot out of range");
    const int32_t* cl = case_list_dev();
    const bool swapped = (host_cases_[0] != single_case_dev_slot);
    if (swapped && !upload_active_prefix(&single_case_dev_slot, 1, err)) return false;
    const size_t smem = use_smem ? smem_cta_ : size_t(0);
    const int32_t smr = use_smem ? smem_reals_ : 0;
    if (use_smem && smem_reals_ > 0) {
      cuda_exec::level_kernel<SmemPointFn, Views, BlockLane><<<1u, static_cast<unsigned>(cta_block_threads_), smem, stream_>>>(
          v, cl, nullptr, 0, 1, 0, 1, smr, poison_value()
#if defined(SWG_DEBUG_CHECKS)
          , canary_bits_, xstats_ptr()
#endif
      );
    } else {
      cuda_exec::level_kernel<PointFn, Views, BlockLane><<<1u, static_cast<unsigned>(cta_block_threads_), smem, stream_>>>(
          v, cl, nullptr, 0, 1, 0, 1, smr, poison_value()
#if defined(SWG_DEBUG_CHECKS)
          , canary_bits_, xstats_ptr()
#endif
      );
    }
    ++metrics_.debug_launches;
    const bool run_ok = ok(cudaGetLastError(), "replay launch", err) && sync_stream("sync after replay", err);
    if (swapped) {
      std::string rb_err;
      if (!upload_active_prefix(&host_cases_[0], 1, run_ok ? err : &rb_err)) {
        latch_fatal("cuda: replay active-slot restore failed (" + (run_ok && err ? *err : rb_err) + ")");
        return false;
      }
    }
    return run_ok;
  }

  // Layout transpose helper (charges bytes & wall time at dispatch).
  bool transpose_in_place(real* dev_state, int64_t npoints, int32_t mdc, int32_t msc, bool to_freq, std::string* err) {
    if (npoints <= 0) return true;
    const size_t smem = static_cast<size_t>(mdc) * static_cast<size_t>(msc) * sizeof(real);
    if (smem > caps_.shared_mem_per_block) return fail(err, "cuda: spectrum too large for the transpose plane");
    if (npoints > caps_.max_grid_x) return fail(err, "cuda: points exceed the grid limit of the transpose launch");
    const double t0 = now();
    cuda_exec::transpose_bins_kernel<<<static_cast<unsigned>(npoints), static_cast<unsigned>(cta_block_threads_), smem, stream_>>>(
        dev_state, mdc, msc, to_freq ? 1 : 0);
    if (!ok(cudaGetLastError(), "transpose launch", err) || !sync_stream("transpose", err)) return false;
    metrics_.seconds_transpose += now() - t0;
    ++metrics_.transposes;
    metrics_.transpose_bytes += 2ull * static_cast<uint64_t>(npoints) * static_cast<uint64_t>(mdc) * static_cast<uint64_t>(msc) * sizeof(real);
    return true;
  }

  bool queue_verify(std::string* err) {
    if (!queue_ran_) return true;
    int32_t ctl[cuda_exec::kCtlWords];
    if (!down(ctl, arena_->ptr(r_qctl_), sizeof ctl, "download queue control", err)) return false;
    if (cfg_.check_each_sweep) ++metrics_.d2h_in_solve;
    int32_t failures = ctl[cuda_exec::kCtlFailures], first = ctl[cuda_exec::kCtlFirstError];
    if (!rq_final_ok(ctl, ctl[cuda_exec::kCtlExpect], ctl[cuda_exec::kCtlWorkers])) {
      ++failures;
      if (first == 0) first = (ctl[kRqError] != kRqOk) ? ctl[kRqError] : cuda_exec::kRqErrCounts;
    }
    metrics_.queue_failures = failures;
    metrics_.queue_first_error = first;
    if (failures == 0) return true;
    return fail(err, "cuda: ready queue failed in " + std::to_string(failures) + " sweep(s), first code " + std::to_string(first) + " (head " +
                         std::to_string(ctl[kRqHead]) + " tail " + std::to_string(ctl[kRqTail]) + " done " + std::to_string(ctl[kRqDone]) + " of " +
                         std::to_string(ctl[cuda_exec::kCtlExpect]) + " instances, " + std::to_string(ctl[cuda_exec::kCtlWorkers]) + " workers)");
  }

  bool download_xstats(std::string* err) {
    if (!created_) return true;
    unsigned long long xs[cuda_exec::kXStatWords];
    if (!down(xs, arena_->ptr(r_xstats_), sizeof xs, "download xstats", err)) return false;
    metrics_.queue_atomics = xs[cuda_exec::kXStatQueueAtomics];
    metrics_.queue_empty_polls = xs[cuda_exec::kXStatQueueEmptyPolls];
    return true;
  }

  void latch_fatal(const std::string& why) {
    if (!fatal_) {
      fatal_ = true;
      fatal_err_ = why;
    }
  }
  bool is_fatal() const { return fatal_; }
  const std::string& fatal_error() const { return fatal_err_; }

  void destroy_graphs() {
    if (created_) {
      if (stream_) cudaStreamSynchronize(stream_);
      else cudaDeviceSynchronize();
    }
    for (int s = 0; s < 4; ++s) {
      if (gexec_[s]) cudaGraphExecDestroy(gexec_[s]);
      if (graph_[s]) cudaGraphDestroy(graph_[s]);
      gexec_[s] = nullptr;
      graph_[s] = nullptr;
      gnodes_[s].clear();
      gnode_meta_[s].clear();
    }
    created_ = false;
    fatal_ = false;
    fatal_err_.clear();
  }

  const DeviceCaps& caps() const { return caps_; }
  const UnifiedExecMetrics& metrics() const { return metrics_; }
  UnifiedExecMetrics& metrics_mut() { return metrics_; }
  real* slots_ptr() const { return r_slots_ >= 0 ? static_cast<real*>(arena_->ptr(r_slots_)) : nullptr; }
  unsigned long long* xstats_ptr() const { return static_cast<unsigned long long*>(arena_->ptr(r_xstats_)); }
  uint32_t canary_bits() const { return canary_bits_; }
  bool check_smem_guards(std::string* err) { return kDebugChecks ? check_slots(0, err) : true; }
  const int32_t* case_list_dev() const { return static_cast<const int32_t*>(arena_->ptr(r_cases_)); }
  const int32_t* extra_case_dev() const {
    return extra_case_ints_ > 0 ? case_list_dev() + (capacity_ > 0 ? capacity_ : 1) : nullptr;
  }
  const int32_t* logical_list_dev() const { return case_list_dev() + logical_offset(0); }
  int32_t nslots() const { return nslots_; }
  int32_t workers_primary() const { return workers_; }
  int32_t workers_split() const { return workers_split_; }
  int32_t slot_stride() const { return stride_; }
  int32_t slot_guard() const { return slot_guard_; }
  int32_t nactive() const { return nactive_; }
  int32_t block_threads() const { return block_threads_; }
  int32_t helper_threads() const { return helper_threads_; }
  Exec exec_mode() const { return exec_; }
  Map map_mode() const { return map_; }

 private:
  struct GraphNodeMeta {
    int32_t level = 0;
    int32_t chunk_idx = 0;
  };
  struct LevelChunkLaunch {
    int32_t first = 0, count = 0, offset = 0, chunk_n = 0, blocks = 0, workers = 0;
    bool warp = false;
    size_t smem = 0;
    void* fn = nullptr;
  };

  size_t extra_offset(int32_t b) const {
    return static_cast<size_t>(static_cast<uint64_t>(capacity_ > 0 ? capacity_ : 1) + static_cast<uint64_t>(b));
  }
  size_t logical_offset(int32_t b) const {
    const uint64_t cap = static_cast<uint64_t>(capacity_ > 0 ? capacity_ : 1);
    const uint64_t base = (extra_case_ints_ > 0 ? 2ull : 1ull) * cap;
    return static_cast<size_t>(base + static_cast<uint64_t>(b));
  }

  static double now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
  }
  static real poison_value() { return std::numeric_limits<real>::quiet_NaN(); }
  static bool fail(std::string* err, const std::string& why) {
    if (err) *err = why;
    return false;
  }
  static bool ok(cudaError_t e, const char* what, std::string* err) {
    if (e == cudaSuccess) return true;
    if (err) *err = std::string("cuda: ") + what + ": " + cudaGetErrorString(e);
    return false;
  }
  bool sync_stream(const char* what, std::string* err) const {
    return ok(stream_ ? cudaStreamSynchronize(stream_) : cudaDeviceSynchronize(), what, err);
  }
  bool up(int region, const void* src, size_t bytes, const char* what, std::string* err) {
    if (bytes == 0) return true;
    if (stream_) {
      return ok(cudaMemcpyAsync(arena_->ptr(region), src, bytes, cudaMemcpyHostToDevice, stream_), what, err) &&
             ok(cudaStreamSynchronize(stream_), what, err);
    }
    return ok(cudaMemcpy(arena_->ptr(region), src, bytes, cudaMemcpyHostToDevice), what, err);
  }
  bool down(void* dst, const void* src, size_t bytes, const char* what, std::string* err) {
    if (bytes == 0) return true;
    if (stream_) {
      return ok(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToHost, stream_), what, err) &&
             ok(cudaStreamSynchronize(stream_), what, err);
    }
    return ok(cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToHost), what, err);
  }
  bool upload_active_prefix(const int32_t* src, int32_t n, std::string* err) {
    if (n <= 0) return true;
    if (!up(r_cases_, src, static_cast<size_t>(n) * sizeof(int32_t), "upload active cases", err)) return false;
    ++metrics_.h2d_after_create;
    return true;
  }
  bool upload_logical_prefix(const int32_t* src, int32_t n, std::string* err) {
    if (n <= 0) return true;
    int32_t* dst = static_cast<int32_t*>(arena_->ptr(r_cases_)) + logical_offset(0);
    if (stream_) {
      if (!ok(cudaMemcpyAsync(dst, src, static_cast<size_t>(n) * sizeof(int32_t), cudaMemcpyHostToDevice, stream_), "upload logical ids", err) ||
          !ok(cudaStreamSynchronize(stream_), "sync upload logical ids", err))
        return false;
    } else {
      if (!ok(cudaMemcpy(dst, src, static_cast<size_t>(n) * sizeof(int32_t), cudaMemcpyHostToDevice), "upload logical ids", err)) return false;
    }
    ++metrics_.h2d_after_create;
    return true;
  }
  bool parse_config(std::string* err) {
    if (cfg_.executor == "levels") exec_ = Exec::levels;
    else if (cfg_.executor == "graph") exec_ = Exec::graph;
    else if (cfg_.executor == "coop") exec_ = Exec::coop;
    else if (cfg_.executor == "queue") exec_ = Exec::queue;
    else return fail(err, "cuda: unknown executor '" + cfg_.executor + "' (levels | graph | coop | queue)");
    if (cfg_.mapping == "cta") map_ = Map::cta;
    else if (cfg_.mapping == "warp") map_ = Map::warp;
    else if (cfg_.mapping == "hybrid") map_ = Map::hybrid;
    else return fail(err, "cuda: unknown mapping '" + cfg_.mapping + "' (cta | warp | hybrid)");
    if (map_ == Map::hybrid && exec_ != Exec::levels && exec_ != Exec::graph)
      return fail(err, "cuda: the hybrid mapping exists for the levels and graph executors only");
    if (cfg_.queue_succ != "auto" && cfg_.queue_succ != "explicit")
      return fail(err, "cuda: unknown queue_succ '" + cfg_.queue_succ + "' (auto | explicit)");
    if ((cfg_.queue_mutant != 0 || cfg_.stress != 0) && exec_ != Exec::queue)
      return fail(err, "cuda: queue test options need the queue executor");
    return true;
  }

  int32_t chunks_for_level(int sweep, int32_t l) const {
    const SweepSchedule& s = sched_[sweep];
    const int32_t count = s.level_ptr[static_cast<size_t>(l) + 1] - s.level_ptr[static_cast<size_t>(l)];
    const int64_t max_n = static_cast<int64_t>(count) * static_cast<int64_t>(capacity_);
    if (max_n <= 0 || PointFn::kSmemResident || nslots_ <= 0 || max_n <= nslots_) return 1;
    return static_cast<int32_t>((max_n + nslots_ - 1) / nslots_);
  }

  LevelChunkLaunch chunk_launch(int sweep, int32_t l, int32_t chunk_idx, int32_t nactive) const {
    const SweepSchedule& s = sched_[sweep];
    LevelChunkLaunch ll;
    ll.first = s.level_ptr[static_cast<size_t>(l)];
    ll.count = s.level_ptr[static_cast<size_t>(l) + 1] - ll.first;
    const int64_t total_n = static_cast<int64_t>(ll.count) * static_cast<int64_t>(nactive);
    const int64_t step = (!PointFn::kSmemResident && nslots_ > 0) ? static_cast<int64_t>(nslots_) : total_n;
    const int64_t off = step > 0 ? static_cast<int64_t>(chunk_idx) * step : 0;
    const int64_t rem = total_n - off;
    ll.offset = static_cast<int32_t>(off);
    ll.chunk_n = (rem <= 0) ? 0 : static_cast<int32_t>((rem < step) ? rem : step);
    ll.warp = (map_ == Map::warp) || (map_ == Map::hybrid && total_n >= cfg_.hybrid_min);
    LevelShape ls;
    (void)level_launch_shape(ll.chunk_n, 1, ll.warp, wpb_warp_, &ls);
    ll.blocks = ls.blocks;
    ll.workers = ls.workers;
    ll.smem = ll.warp ? smem_warp_ : smem_cta_;
    ll.fn = split_b_enabled_
                ? (ll.warp ? reinterpret_cast<void*>(cuda_exec::level_kernel<SplitBPointFn, Views, WarpLane>)
                           : reinterpret_cast<void*>(cuda_exec::level_kernel<SplitBPointFn, Views, BlockLane>))
                : ((smem_reals_ > 0)
                       ? (ll.warp ? reinterpret_cast<void*>(cuda_exec::level_kernel<SmemPointFn, Views, WarpLane>)
                                  : reinterpret_cast<void*>(cuda_exec::level_kernel<SmemPointFn, Views, BlockLane>))
                       : (ll.warp ? reinterpret_cast<void*>(cuda_exec::level_kernel<PointFn, Views, WarpLane>)
                                  : reinterpret_cast<void*>(cuda_exec::level_kernel<PointFn, Views, BlockLane>)));
    return ll;
  }

  template <class ViewsForSweepFn>
  bool build_graphs(ViewsForSweepFn views_fn, std::string* err) {
    const double t0 = now();
    size_t free_before = 0, free_after = 0, total = 0;
    if (!ok(cudaMemGetInfo(&free_before, &total), "cudaMemGetInfo", err)) return false;
    for (int s = 0; s < 4; ++s) {
      const SweepSchedule& t = sched_[s];
      gnodes_[s].clear();
      gnode_meta_[s].clear();
      if (!ok(cudaGraphCreate(&graph_[s], 0), "graph create", err)) return false;
      Views v = views_fn(s);
      const int32_t* cl = case_list_dev();
      const int32_t* lid = custom_logical_ ? logical_list_dev() : nullptr;
      int32_t smr = smem_reals_;
      for (int32_t l = 0; l < t.nlevels(); ++l) {
        const int32_t nch = chunks_for_level(s, l);
        for (int32_t ci = 0; ci < nch; ++ci) {
          LevelChunkLaunch ll = chunk_launch(s, l, ci, nactive_);
          real poison = poison_value();
#if defined(SWG_DEBUG_CHECKS)
          uint32_t cb = canary_bits_;
          unsigned long long* xs = xstats_ptr();
          void* args[11] = {&v, &cl, &lid, &ll.first, &ll.count, &ll.offset, &ll.chunk_n, &smr, &poison, &cb, &xs};
#else
          void* args[9] = {&v, &cl, &lid, &ll.first, &ll.count, &ll.offset, &ll.chunk_n, &smr, &poison};
#endif
          cudaKernelNodeParams kp = cudaKernelNodeParams();
          kp.func = ll.fn;
          kp.gridDim = dim3(static_cast<unsigned>(ll.blocks > 0 ? ll.blocks : 1));
          kp.blockDim = dim3(static_cast<unsigned>(ll.warp ? warp_block_threads_ : cta_block_threads_));
          kp.sharedMemBytes = static_cast<unsigned>(ll.smem);
          kp.kernelParams = args;
          const cudaGraphNode_t* dep = gnodes_[s].empty() ? nullptr : &gnodes_[s].back();
          cudaGraphNode_t node = nullptr;
          if (!ok(cudaGraphAddKernelNode(&node, graph_[s], dep, dep ? 1 : 0, &kp), "graph add node", err)) return false;
          gnodes_[s].push_back(node);
          gnode_meta_[s].push_back(GraphNodeMeta{l, ci});
          ++metrics_.graph_nodes;
        }
      }
      if (!ok(cudaGraphInstantiate(&gexec_[s], graph_[s], 0), "graph instantiate", err)) return false;
    }
    metrics_.seconds_graph_build = now() - t0;
    if (!ok(cudaMemGetInfo(&free_after, &total), "cudaMemGetInfo", err)) return false;
    metrics_.graph_device_bytes = static_cast<int64_t>(free_before) - static_cast<int64_t>(free_after);
    return true;
  }

  bool update_graph_node(int s, size_t ni, Views v, int32_t nactive, bool use_logical, std::string* err) {
    const GraphNodeMeta& meta = gnode_meta_[s][ni];
    LevelChunkLaunch ll = chunk_launch(s, meta.level, meta.chunk_idx, nactive);
    const int32_t* cl = case_list_dev();
    const int32_t* lid = use_logical ? logical_list_dev() : nullptr;
    int32_t smr = smem_reals_;
    real poison = poison_value();
#if defined(SWG_DEBUG_CHECKS)
    uint32_t cb = canary_bits_;
    unsigned long long* xs = xstats_ptr();
    void* args[11] = {&v, &cl, &lid, &ll.first, &ll.count, &ll.offset, &ll.chunk_n, &smr, &poison, &cb, &xs};
#else
    void* args[9] = {&v, &cl, &lid, &ll.first, &ll.count, &ll.offset, &ll.chunk_n, &smr, &poison};
#endif
    cudaKernelNodeParams kp = cudaKernelNodeParams();
    kp.func = ll.fn;
    kp.gridDim = dim3(static_cast<unsigned>(ll.blocks > 0 ? ll.blocks : 1));
    kp.blockDim = dim3(static_cast<unsigned>(ll.warp ? warp_block_threads_ : cta_block_threads_));
    kp.sharedMemBytes = static_cast<unsigned>(ll.smem);
    kp.kernelParams = args;
    return ok(cudaGraphExecKernelNodeSetParams(gexec_[s], gnodes_[s][ni], &kp), "graph node update", err);
  }

  bool fill_slots(std::string* err) {
    if (r_slots_ < 0 || nslots_ <= 0 || stride_ <= 0) return true;
    const int64_t n = static_cast<int64_t>(nslots_) * static_cast<int64_t>(stride_);
    real canary;
    std::memcpy(&canary, &canary_bits_, sizeof canary);
    const unsigned blocks = static_cast<unsigned>((n + helper_threads_ - 1) / helper_threads_);
    cuda_exec::slot_fill_kernel<<<blocks, static_cast<unsigned>(helper_threads_), 0, stream_>>>(
        static_cast<real*>(arena_->ptr(r_slots_)), n, stride_, slot_guard_, canary, poison_value());
    ++metrics_.debug_launches;
    return ok(cudaGetLastError(), "slot fill", err);
  }

  bool check_slots(int32_t used, std::string* err) {
    const bool chk_global = (r_slots_ >= 0 && slot_guard_ > 0 && used > 0);
    const bool chk_smem = (kDebugChecks && smem_reals_ > 0);
    if (!chk_global && !chk_smem) return true;
    int32_t chk_n = 0;
    if (chk_global) {
      chk_n = used < nslots_ ? used : nslots_;
      const int64_t n = static_cast<int64_t>(chk_n) * static_cast<int64_t>(stride_);
      unsigned long long* bad = static_cast<unsigned long long*>(arena_->ptr(r_xstats_)) + cuda_exec::kXStatBadGuards;
      const unsigned blocks = static_cast<unsigned>((n + helper_threads_ - 1) / helper_threads_);
      cuda_exec::slot_check_kernel<<<blocks, static_cast<unsigned>(helper_threads_), 0, stream_>>>(
          static_cast<const real*>(arena_->ptr(r_slots_)), n, stride_, slot_guard_, canary_bits_, bad);
      if (!ok(cudaGetLastError(), "slot check", err)) return false;
      ++metrics_.debug_launches;
    }
    unsigned long long xs[cuda_exec::kXStatWords] = {};
    if (!down(xs, arena_->ptr(r_xstats_), sizeof xs, "slot check download", err))
      return false;
    ++metrics_.debug_d2h_transfers;
    if (chk_global) metrics_.canary_checks += static_cast<uint64_t>(chk_n);
    if (chk_smem) {
      const uint64_t smem_tot = static_cast<uint64_t>(xs[cuda_exec::kXStatSmemCanaryChecks]);
      if (smem_tot >= last_smem_canary_checks_) {
        metrics_.canary_checks += (smem_tot - last_smem_canary_checks_);
        last_smem_canary_checks_ = smem_tot;
      }
    }
    if (xs[cuda_exec::kXStatBadGuards] != 0ull)
      return fail(err, "cuda: " + std::to_string(xs[cuda_exec::kXStatBadGuards]) +
                           (chk_global && !chk_smem ? " slot guard words overwritten" : " slot/SMEM guard words overwritten"));
    return true;
  }

  UnifiedExecConfig cfg_;
  DeviceCaps caps_;
  cudaStream_t stream_ = nullptr;
  Exec exec_ = Exec::levels;
  Map map_ = Map::cta;
  int32_t capacity_ = 0, nactive_ = 0, nslots_ = 0, stride_ = 0, eff_slot_reals_ = 0, slot_guard_ = 0, smem_reals_ = 0,
          smem_stride_reals_ = 0, extra_case_ints_ = 0;
  int32_t max_ntasks_reserved_ = 0, residency_primary_ = 0, residency_split_ = 0;
  bool rebind_reserved_ = false;
  uint64_t last_smem_canary_checks_ = 0;
  int32_t block_threads_ = 1, cta_block_threads_ = 1, warp_block_threads_ = 1, helper_threads_ = 1, wpb_warp_ = 1;
  int32_t workers_ = 0, blocks_ = 0, workers_split_ = 0, blocks_split_ = 0;
  bool split_b_enabled_ = false;
  int32_t cmd_pad_reals_cta_ = 4, cmd_pad_reals_warp_ = 4;
  size_t smem_cta_ = 0, smem_warp_ = 0, qsmem_cta_ = 0, qsmem_warp_ = 0;
  uint32_t canary_bits_ = kCanaryBits;
  bool custom_logical_ = false;
  bool queue_ran_ = false, created_ = false, first_launch_done_ = false, fatal_ = false;
  std::string fatal_err_;
  SweepSchedule sched_[4];
  ExecShape shape_;
  Arena* arena_ = nullptr;
  int r_slots_ = -1, r_cases_ = -1, r_xstats_ = -1, r_levels_[4] = {-1, -1, -1, -1};
  int r_qctl_ = -1, r_qslot_ = -1, r_qindeg_ = -1;
  int r_qindeg0_[4] = {-1, -1, -1, -1}, r_qroots_[4] = {-1, -1, -1, -1}, r_qsuccptr_[4] = {-1, -1, -1, -1}, r_qsucc_[4] = {-1, -1, -1, -1};
  bool fixed_[4] = {false, false, false, false};
  cudaGraph_t graph_[4] = {nullptr, nullptr, nullptr, nullptr};
  cudaGraphExec_t gexec_[4] = {nullptr, nullptr, nullptr, nullptr};
  std::vector<cudaGraphNode_t> gnodes_[4];
  std::vector<GraphNodeMeta> gnode_meta_[4];
  std::vector<double> level_seconds_;
  std::vector<int32_t> host_cases_, staged_cases_, staged_logical_;
  std::vector<uint8_t> seen_;
  UnifiedExecMetrics metrics_;
};

}  // namespace swg
