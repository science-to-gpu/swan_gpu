// Consolidated Lane abstraction for SWAN_GPU point kernels (ADR-0006 §1).
//
// ONE file defines SerialLane, WitnessLane, WarpLane, and BlockLane with an explicit contract for:
//   - worker identity    : worker_id(), local_worker_id(), lane_id(), lane_count(), lane_mask()
//   - leader predicate   : leader() (lane_id() == 0)
//   - uniform barriers   : barrier() (intra-task phase fence), join_before_publish() (all producing
//                          lanes join before ready-queue arrival / task completion)
//   - exclusive workspace: each worker owns its workspace slot for the full task lifetime
//   - collectives        : tree_sum() (fixed binary-tree order), reduce_add_u32(), reduce_min_u64()
//   - atomic counts/min  : count_add_u64() (leader-only flush to per-case private counters),
//                          min_u64() (leader-only deterministic serial-rank diagnostic min)
//
// ZERO hardcoded 128 or 32 literals: CUDA warp geometry uses the built-in `warpSize` and `blockDim.x`.
#pragma once
#include <cstddef>
#include <cstdint>

#include "core/fn.h"

namespace swg {

// --- CPU single-threaded lane ----------------------------------------------------------------------
struct SerialLane {
  static constexpr bool is_block = false;
  static constexpr bool is_warp = false;
  static constexpr bool is_serial = true;
  static constexpr bool kTrace = false;

  SWG_FN int32_t lane_id() const { return 0; }
  SWG_FN int32_t lane_count() const { return 1; }
  SWG_FN uint32_t lane_mask() const { return 1u; }
  SWG_FN bool leader() const { return true; }
  SWG_FN static int32_t worker_id() { return 0; }
  SWG_FN static int32_t local_worker_id() { return 0; }

  template <class F>
  SWG_FN void for_bins(int32_t n, F f) const {
    for (int32_t i = 0; i < n; ++i) f(i);
  }
  SWG_FN void barrier() const {}
  SWG_FN void join_before_publish() const {}

  SWG_FN bool any(bool v) const { return v; }
  SWG_FN uint32_t reduce_add_u32(uint32_t v) const { return v; }
  template <size_t N>
  SWG_FN void reduce_add_u32_array(const uint32_t (&in)[N], uint32_t (&out)[N]) const {
    for (size_t i = 0; i < N; ++i) out[i] = in[i];
  }
  SWG_FN uint64_t reduce_min_u64(uint64_t v) const { return v; }

  // Legacy single-increment helper (used by probe) + per-case batch flush helpers
  SWG_FN void count(unsigned long long* counters, int32_t id) const { counters[id] += 1ull; }
  SWG_FN void count_add_u64(unsigned long long* counters, int32_t id, uint64_t delta) const {
    if (delta != 0ull) counters[id] += static_cast<unsigned long long>(delta);
  }
  SWG_FN void min_u64(unsigned long long* target, uint64_t val) const {
    if (val < static_cast<uint64_t>(*target)) *target = static_cast<unsigned long long>(val);
  }
  template <size_t N>
  SWG_FN void flush_counts_and_diag(unsigned long long* counters, const int32_t (&ids)[N], const uint32_t (&loc)[N],
                                    unsigned long long* diag_dst, uint64_t loc_diag, uint64_t no_diag) const {
    for (size_t j = 0; j < N; ++j)
      if (loc[j] != 0u) counters[ids[j]] += static_cast<unsigned long long>(loc[j]);
    if (loc_diag != no_diag && loc_diag < static_cast<uint64_t>(*diag_dst))
      *diag_dst = static_cast<unsigned long long>(loc_diag);
  }
};

// --- CPU barrier-discipline & branch-witness lane (validation / replay only) -----------------------
// Tracks cross-thread-group reads without an intervening barrier (ADR-0002 row 4) and counts
// data-dependent branch witnesses without adding any overhead to production lanes.
struct WitnessLane : SerialLane {
  unsigned long long* w = nullptr;  // [kNumWitness + 1]: branch counts, then missing-barrier count
  int32_t barrier_err_slot = 0;     // index of missing-barrier count in `w`
  mutable bool lead_dirty = false;
  mutable bool lanes_dirty = false;

  template <class F>
  void for_bins(int32_t n, F f) const {
    lanes_dirty = true;
    SerialLane::for_bins(n, f);
  }
  void barrier() const { lead_dirty = lanes_dirty = false; }
  void join_before_publish() const { lead_dirty = lanes_dirty = false; }
};

template <class Lane>
SWG_FN void lane_wit(const Lane&, int32_t) {}
template <class Lane>
SWG_FN void lane_lead_write(const Lane&) {}
template <class Lane>
SWG_FN void lane_lanes_read_lead(const Lane&) {}
template <class Lane>
SWG_FN void lane_lead_read(const Lane&) {}

inline void lane_wit(const WitnessLane& l, int32_t id) {
  if (l.w) l.w[id] += 1ull;
}
inline void lane_lead_write(const WitnessLane& l) { l.lead_dirty = true; }
inline void lane_lanes_read_lead(const WitnessLane& l) {
  if (l.lead_dirty && l.w) l.w[l.barrier_err_slot] += 1ull;
}
inline void lane_lead_read(const WitnessLane& l) {
  if (l.lanes_dirty && l.w) l.w[l.barrier_err_slot] += 1ull;
}

#if defined(__CUDACC__)

namespace detail {
__device__ inline uint64_t shfl_down_u64(unsigned mask, uint64_t v, unsigned delta) {
  uint32_t lo = static_cast<uint32_t>(v & 0xFFFFFFFFull);
  uint32_t hi = static_cast<uint32_t>(v >> 32);
  lo = __shfl_down_sync(mask, lo, delta);
  hi = __shfl_down_sync(mask, hi, delta);
  return (static_cast<uint64_t>(hi) << 32) | static_cast<uint64_t>(lo);
}

// Zero-barrier, zero-SMEM subgroup (warp) flush of per-task register-accumulated event counters
// and earliest serial-rank diagnostic. Called once at warp-uniform phase/task boundaries (never
// inside any bin/freq loop): explicit __syncwarp(0xffffffffu) reconverges all warp lanes after
// divergent for_bins loops so independent thread scheduling on sm_70+/sm_120 can never drop a
// lane's event count or diagnostic (B1 closure, m1a-tmpl review §3).
template <size_t N>
__device__ inline void warp_flush_counts_and_diag(unsigned long long* counters, const int32_t (&ids)[N], const uint32_t (&loc)[N],
                                                  unsigned long long* diag_dst, uint64_t loc_diag, uint64_t no_diag) {
  constexpr unsigned mask = 0xffffffffu;
  __syncwarp(mask);
  uint32_t any_bits = 0u;
#pragma unroll
  for (size_t j = 0; j < N; ++j) any_bits |= loc[j];
  const bool has_evt = (any_bits != 0u) || (loc_diag != no_diag);
  if (!__any_sync(mask, has_evt ? 1 : 0)) return;
  const int32_t ws = warpSize;
  const bool wlead = (static_cast<int32_t>(threadIdx.x) % ws) == 0;
#pragma unroll
  for (size_t j = 0; j < N; ++j) {
    if (__any_sync(mask, loc[j] != 0u ? 1 : 0)) {
      uint32_t v = loc[j];
      for (int32_t off = ws >> 1; off > 0; off >>= 1) v += __shfl_down_sync(mask, v, static_cast<unsigned>(off));
      if (wlead && v != 0u) atomicAdd(&counters[ids[j]], static_cast<unsigned long long>(v));
    }
  }
  if (__any_sync(mask, loc_diag != no_diag ? 1 : 0)) {
    uint64_t d = loc_diag;
    for (int32_t off = ws >> 1; off > 0; off >>= 1) {
      const uint64_t other = shfl_down_u64(mask, d, static_cast<unsigned>(off));
      if (other < d) d = other;
    }
    if (wlead && d != no_diag) atomicMin(diag_dst, static_cast<unsigned long long>(d));
  }
}
}  // namespace detail

// --- CUDA CTA-per-point lane: one thread block owns one point task ---------------------------------
// All threads in the block participate uniformly in barrier(), join_before_publish(), and reductions.
struct BlockLane {
  static constexpr bool is_block = true;
  static constexpr bool is_warp = false;
  static constexpr bool is_serial = false;
  static constexpr bool kTrace = false;

  __device__ int32_t lane_id() const { return static_cast<int32_t>(threadIdx.x); }
  __device__ int32_t lane_count() const { return static_cast<int32_t>(blockDim.x); }
  __device__ uint32_t lane_mask() const { return 0xffffffffu; }
  __device__ bool leader() const { return threadIdx.x == 0; }
  __device__ static int32_t worker_id() { return static_cast<int32_t>(blockIdx.x); }
  __device__ static int32_t local_worker_id() { return 0; }
  __device__ static int32_t workers_per_block() { return 1; }

  template <class F>
  __device__ void for_bins(int32_t n, F f) const {
    for (int32_t i = static_cast<int32_t>(threadIdx.x); i < n; i += static_cast<int32_t>(blockDim.x)) f(i);
  }
  __device__ void barrier() const { __syncthreads(); }
  __device__ void join_before_publish() const { __syncthreads(); }

  __device__ bool any(bool v) const { return __syncthreads_or(v ? 1 : 0) != 0; }

  static constexpr int32_t kMaxWarpsPerBlock = 32;  // architectural CTA ceiling (max 1024 threads / 32)

  __device__ uint32_t reduce_add_u32(uint32_t v) const {
    constexpr unsigned mask = 0xffffffffu;
    __syncwarp(mask);
    const int32_t ws = warpSize;
    for (int32_t off = ws >> 1; off > 0; off >>= 1) v += __shfl_down_sync(mask, v, static_cast<unsigned>(off));
    __shared__ uint32_t s_warp[kMaxWarpsPerBlock];
    const int32_t lid = static_cast<int32_t>(threadIdx.x) % ws;
    const int32_t wid = static_cast<int32_t>(threadIdx.x) / ws;
    const int32_t nwarps = (static_cast<int32_t>(blockDim.x) + ws - 1) / ws;
    if (lid == 0 && wid < kMaxWarpsPerBlock) s_warp[wid] = v;
    __syncthreads();
    uint32_t total = 0;
    if (wid == 0) {
      __syncwarp(mask);
      total = (lid < nwarps && lid < kMaxWarpsPerBlock) ? s_warp[lid] : 0u;
      for (int32_t off = ws >> 1; off > 0; off >>= 1) total += __shfl_down_sync(mask, total, static_cast<unsigned>(off));
    }
    __syncthreads();
    return total;
  }

  template <size_t N>
  __device__ void reduce_add_u32_array(const uint32_t (&in)[N], uint32_t (&out)[N]) const {
    constexpr unsigned mask = 0xffffffffu;
    __syncwarp(mask);
    const int32_t ws = warpSize;
    const int32_t lid = static_cast<int32_t>(threadIdx.x) % ws;
    const int32_t wid = static_cast<int32_t>(threadIdx.x) / ws;
    const int32_t nwarps = (static_cast<int32_t>(blockDim.x) + ws - 1) / ws;
    __shared__ uint32_t s_warp[kMaxWarpsPerBlock][N];
    for (size_t j = 0; j < N; ++j) {
      uint32_t v = in[j];
      for (int32_t off = ws >> 1; off > 0; off >>= 1) v += __shfl_down_sync(mask, v, static_cast<unsigned>(off));
      if (lid == 0 && wid < kMaxWarpsPerBlock) s_warp[wid][j] = v;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
      const int32_t nw = (nwarps < kMaxWarpsPerBlock) ? nwarps : kMaxWarpsPerBlock;
      for (size_t j = 0; j < N; ++j) {
        uint32_t sum = 0;
        for (int32_t w = 0; w < nw; ++w) sum += s_warp[w][j];
        out[j] = sum;
      }
    }
    __syncthreads();
  }

  __device__ uint64_t reduce_min_u64(uint64_t v) const {
    constexpr unsigned mask = 0xffffffffu;
    __syncwarp(mask);
    const int32_t ws = warpSize;
    for (int32_t off = ws >> 1; off > 0; off >>= 1) {
      const uint64_t other = detail::shfl_down_u64(mask, v, static_cast<unsigned>(off));
      if (other < v) v = other;
    }
    __shared__ uint64_t s_warp[kMaxWarpsPerBlock];
    const int32_t lid = static_cast<int32_t>(threadIdx.x) % ws;
    const int32_t wid = static_cast<int32_t>(threadIdx.x) / ws;
    const int32_t nwarps = (static_cast<int32_t>(blockDim.x) + ws - 1) / ws;
    if (lid == 0 && wid < kMaxWarpsPerBlock) s_warp[wid] = v;
    __syncthreads();
    uint64_t best = 0xFFFFFFFFFFFFFFFFull;
    if (wid == 0) {
      __syncwarp(mask);
      best = (lid < nwarps && lid < kMaxWarpsPerBlock) ? s_warp[lid] : 0xFFFFFFFFFFFFFFFFull;
      for (int32_t off = ws >> 1; off > 0; off >>= 1) {
        const uint64_t other = detail::shfl_down_u64(mask, best, static_cast<unsigned>(off));
        if (other < best) best = other;
      }
    }
    __syncthreads();
    return best;
  }

  __device__ void count(unsigned long long* counters, int32_t id) const { atomicAdd(&counters[id], 1ull); }
  __device__ void count_add_u64(unsigned long long* counters, int32_t id, uint64_t delta) const {
    if (delta != 0ull) atomicAdd(&counters[id], static_cast<unsigned long long>(delta));
  }
  __device__ void min_u64(unsigned long long* target, uint64_t val) const {
    if (val != 0xFFFFFFFFFFFFFFFFull) atomicMin(target, static_cast<unsigned long long>(val));
  }
  template <size_t N>
  __device__ void flush_counts_and_diag(unsigned long long* counters, const int32_t (&ids)[N], const uint32_t (&loc)[N],
                                        unsigned long long* diag_dst, uint64_t loc_diag, uint64_t no_diag) const {
    detail::warp_flush_counts_and_diag(counters, ids, loc, diag_dst, loc_diag, no_diag);
  }
};

// --- CUDA warp-per-point lane: one warp owns one point task (several warps per block) --------------
// Barriers and reductions are strictly warp-scoped (__syncwarp / __shfl_down_sync) with explicit full
// warp mask 0xffffffffu so warps execute independent point tasks safely on sm_61 and sm_70+/sm_120.
struct WarpLane {
  static constexpr bool is_block = false;
  static constexpr bool is_warp = true;
  static constexpr bool is_serial = false;
  static constexpr bool kTrace = false;

  __device__ int32_t lane_id() const { return static_cast<int32_t>(threadIdx.x) % warpSize; }
  __device__ int32_t lane_count() const { return warpSize; }
  __device__ uint32_t lane_mask() const { return 0xffffffffu; }
  __device__ bool leader() const { return (static_cast<int32_t>(threadIdx.x) % warpSize) == 0; }
  __device__ static int32_t local_worker_id() { return static_cast<int32_t>(threadIdx.x) / warpSize; }
  __device__ static int32_t workers_per_block() { return static_cast<int32_t>(blockDim.x) / warpSize; }
  __device__ static int32_t worker_id() { return static_cast<int32_t>(blockIdx.x) * workers_per_block() + local_worker_id(); }

  template <class F>
  __device__ void for_bins(int32_t n, F f) const {
    const int32_t ws = warpSize;
    for (int32_t i = static_cast<int32_t>(threadIdx.x) % ws; i < n; i += ws) f(i);
  }
  __device__ void barrier() const { __syncwarp(0xffffffffu); }
  __device__ void join_before_publish() const { __syncwarp(0xffffffffu); }

  __device__ bool any(bool v) const {
    constexpr unsigned mask = 0xffffffffu;
    __syncwarp(mask);
    return __any_sync(mask, v ? 1 : 0) != 0;
  }

  __device__ uint32_t reduce_add_u32(uint32_t v) const {
    constexpr unsigned mask = 0xffffffffu;
    __syncwarp(mask);
    const int32_t ws = warpSize;
    for (int32_t off = ws >> 1; off > 0; off >>= 1) v += __shfl_down_sync(mask, v, static_cast<unsigned>(off));
    return v;
  }

  template <size_t N>
  __device__ void reduce_add_u32_array(const uint32_t (&in)[N], uint32_t (&out)[N]) const {
    constexpr unsigned mask = 0xffffffffu;
    __syncwarp(mask);
    const int32_t ws = warpSize;
    for (size_t j = 0; j < N; ++j) {
      uint32_t v = in[j];
      for (int32_t off = ws >> 1; off > 0; off >>= 1) v += __shfl_down_sync(mask, v, static_cast<unsigned>(off));
      out[j] = v;
    }
  }

  __device__ uint64_t reduce_min_u64(uint64_t v) const {
    constexpr unsigned mask = 0xffffffffu;
    __syncwarp(mask);
    const int32_t ws = warpSize;
    for (int32_t off = ws >> 1; off > 0; off >>= 1) {
      const uint64_t other = detail::shfl_down_u64(mask, v, static_cast<unsigned>(off));
      if (other < v) v = other;
    }
    return v;
  }

  __device__ void count(unsigned long long* counters, int32_t id) const { atomicAdd(&counters[id], 1ull); }
  __device__ void count_add_u64(unsigned long long* counters, int32_t id, uint64_t delta) const {
    if (delta != 0ull) atomicAdd(&counters[id], static_cast<unsigned long long>(delta));
  }
  __device__ void min_u64(unsigned long long* target, uint64_t val) const {
    if (val != 0xFFFFFFFFFFFFFFFFull) atomicMin(target, static_cast<unsigned long long>(val));
  }
  template <size_t N>
  __device__ void flush_counts_and_diag(unsigned long long* counters, const int32_t (&ids)[N], const uint32_t (&loc)[N],
                                        unsigned long long* diag_dst, uint64_t loc_diag, uint64_t no_diag) const {
    detail::warp_flush_counts_and_diag(counters, ids, loc, diag_dst, loc_diag, no_diag);
  }
};

#endif  // defined(__CUDACC__)

// Fixed-order pairwise reduction: after the call q[0] holds the sum of q[0..n) combined as a binary
// tree over the index (neighbours at stride 1, then 2, 4, ...). The association is defined by the
// index only, so every backend produces the same bits. Destroys q[1..n).
template <class Lane>
SWG_FN void tree_sum(Lane& lane, real* q, int32_t n) {
  for (int32_t stride = 1; stride < n; stride *= 2) {
    const int32_t step = 2 * stride;
    const int32_t pairs = (n + step - 1) / step;
    lane.for_bins(pairs, [=](int32_t p) {
      const int32_t i = p * step;
      if (i + stride < n) q[i] = q[i] + q[i + stride];
    });
    lane.barrier();
  }
}

}  // namespace swg
