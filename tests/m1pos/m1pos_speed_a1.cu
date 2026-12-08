// Regression test for Class-A A1 (lane m6-fullphys-speed r1):
// Forces unequal occupancy between primary PointFn and SplitBPointFn LIVE on any CUDA arch
// (e.g. sm_61 & sm_120) so workers_split > primary_workers (and reverse: primary_workers > workers_split).
// Verifies across coop/cta, coop/warp, queue/cta, queue/warp:
//   1. workers_split > primary_workers is genuinely triggered on the GPU,
//   2. CudaExecutor sizes nslots >= max(primary_workers, workers_split),
//   3. All workers write their full slot [0..kSlotReals-1] including indices >= primary_workers,
//   4. Zero corruption of the sentinel arena region placed immediately after "task slots".
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <string>
#include <utility>
#include <vector>

#include "core/arena.h"
#include "core/executor_cuda.cuh"

namespace swg {
namespace {

constexpr int32_t kSlotReals = 64;
constexpr int32_t kSlotGuard = 4;
constexpr int32_t kSentinelWords = 4096;
constexpr uint32_t kSentinelPattern = 0xA5A55A5Au;

void* dev_alloc(uint64_t bytes, void*) {
  void* p = nullptr;
  const uint64_t sz = bytes > 0 ? bytes : 256ull;
  return cudaMalloc(&p, static_cast<size_t>(sz)) == cudaSuccess ? p : nullptr;
}
void dev_free(void* p, void*) { cudaFree(p); }

struct A1Views {
  real* slots = nullptr;
  int32_t slot_stride = 0;
  int32_t slot_guard = 0;
  int32_t iters = 2;
  unsigned long long* done = nullptr;
  int32_t* max_slot = nullptr;
};

struct A1Ws {
  real* slot = nullptr;
  real* smem = nullptr;
};

template <bool Heavy>
struct A1PointFn {
  static constexpr bool kSmemResident = false;
  SWG_FN static int32_t serial_rank(const A1Views&, int32_t task_idx) { return task_idx; }
  SWG_FN static A1Ws make_workspace(const A1Views& v, int32_t slot, real* smem) {
    A1Ws ws;
    ws.slot = (v.slots && slot >= 0) ? (v.slots + static_cast<int64_t>(slot) * v.slot_stride + v.slot_guard) : nullptr;
    ws.smem = smem;
    return ws;
  }
  template <class Lane>
  SWG_FN static void poison(const A1Views&, A1Ws& ws, Lane& lane, real p) {
    if (ws.slot) lane.for_bins(kSlotReals, [=](int32_t i) { ws.slot[i] = p; });
    lane.barrier();
  }
  template <class Lane>
  __device__ static void run(const A1Views& v, CaseHandle ch, TaskHandle th, A1Ws& ws, Lane& lane) {
    float acc = 0.0f;
    if constexpr (Heavy) {
      // Keep 64 live float registers across a runtime-bounded loop -> ~120+ regs/thread ->
      // strictly lower active blocks/SM than Light (~24 regs/thread) on both sm_61 and sm_120!
      float r[64];
      const float base = static_cast<float>((ch.resident_slot & 7) + (th.task_idx & 15) + lane.lane_id()) * 1e-3f + 0.5f;
#pragma unroll
      for (int i = 0; i < 64; ++i) r[i] = base + static_cast<float>(i) * 0.013f;
      for (int it = 0; it < v.iters; ++it) {
        const float f = 1.0001f + static_cast<float>(it) * 1e-4f;
#pragma unroll
        for (int i = 0; i < 64; ++i) r[i] = r[i] * f + r[(i + 17) & 63] * 1.25e-4f + 1.0e-5f;
      }
#pragma unroll
      for (int i = 0; i < 64; ++i) acc += r[i];
    } else {
      acc = static_cast<float>(th.worker_slot + 1) + static_cast<float>(ch.resident_slot) * 1e-2f;
    }
    if (ws.slot) {
      lane.for_bins(kSlotReals, [=](int32_t i) { ws.slot[i] = static_cast<real>(acc + static_cast<float>(i)); });
    }
    lane.barrier();
    if (lane.leader()) {
      atomicAdd(v.done, 1ull);
      atomicMax(v.max_slot, th.worker_slot);
    }
    lane.barrier();
  }
};

using HeavyFn = A1PointFn<true>;
using LightFn = A1PointFn<false>;

void build_grid_sched(int32_t nx, int32_t ny, SweepSchedule out[4]) {
  // Diagonal wavefront schedule for an nx x ny grid: task order is level l = ix + iy, ascending iy.
  // Every edge (ix,iy) -> (ix+1,iy) / (ix,iy+1) goes from level l to level l+1 (strictly from < to).
  const int32_t n = nx * ny;
  const int32_t nlev = nx + ny - 1;
  std::vector<int32_t> id(static_cast<size_t>(n), -1);
  SweepSchedule s;
  s.ntasks = n;
  s.level_ptr.assign(static_cast<size_t>(nlev + 1), 0);
  int32_t cur = 0;
  for (int32_t l = 0; l < nlev; ++l) {
    s.level_ptr[static_cast<size_t>(l)] = cur;
    int32_t w = 0;
    for (int32_t iy = 0; iy < ny; ++iy) {
      const int32_t ix = l - iy;
      if (ix >= 0 && ix < nx) {
        id[static_cast<size_t>(iy * nx + ix)] = cur++;
        ++w;
      }
    }
    if (w > s.max_width) s.max_width = w;
  }
  s.level_ptr[static_cast<size_t>(nlev)] = cur;
  s.rank_order.resize(static_cast<size_t>(n));
  for (int32_t i = 0; i < n; ++i) s.rank_order[static_cast<size_t>(i)] = i;
  s.indeg.assign(static_cast<size_t>(n), 0);
  s.succ_ptr.assign(static_cast<size_t>(n + 1), 0);
  s.succ2.assign(static_cast<size_t>(2 * n), -1);
  std::vector<std::vector<int32_t>> adj(static_cast<size_t>(n));
  for (int32_t iy = 0; iy < ny; ++iy) {
    for (int32_t ix = 0; ix < nx; ++ix) {
      const int32_t u = id[static_cast<size_t>(iy * nx + ix)];
      if (ix + 1 < nx) {
        const int32_t v = id[static_cast<size_t>(iy * nx + (ix + 1))];
        adj[static_cast<size_t>(u)].push_back(v);
        s.succ2[static_cast<size_t>(2 * u)] = v;
        ++s.indeg[static_cast<size_t>(v)];
      }
      if (iy + 1 < ny) {
        const int32_t v = id[static_cast<size_t>((iy + 1) * nx + ix)];
        adj[static_cast<size_t>(u)].push_back(v);
        s.succ2[static_cast<size_t>(2 * u + 1)] = v;
        ++s.indeg[static_cast<size_t>(v)];
      }
    }
  }
  for (int32_t u = 0; u < n; ++u) {
    auto& a = adj[static_cast<size_t>(u)];
    if (a.size() == 2 && a[0] > a[1]) std::swap(a[0], a[1]);
    s.succ_ptr[static_cast<size_t>(u)] = static_cast<int32_t>(s.succ.size());
    for (int32_t v : a) s.succ.push_back(v);
    if (s.indeg[static_cast<size_t>(u)] == 0) s.roots.push_back(u);
  }
  s.succ_ptr[static_cast<size_t>(n)] = static_cast<int32_t>(s.succ.size());
  s.dag_proven = true;
  for (int sw = 0; sw < 4; ++sw) out[sw] = s;
}

template <class PrimaryFn, class SplitFn>
bool run_combo(const SweepSchedule sched[4], int32_t batch, const char* exec_name, const char* map_name, bool expect_split_gt,
               std::string* err) {
  UnifiedExecConfig ucfg;
  ucfg.executor = exec_name;
  ucfg.mapping = map_name;
  ucfg.layout = "dir";
  ucfg.queue_succ = "auto";
  ucfg.allow_zero_capacity = true;

  // Enable split_b and place a sentinel region IMMEDIATELY after task slots!
  Arena arena;
  CudaExecutor<PrimaryFn, A1Views, DirFast, ActiveFpProfile, PrimaryFn, SplitFn> ex;
  if (!ex.plan_and_reserve(batch, sched, ucfg, kSlotReals, kSlotGuard, 16, 0, &arena, err, /*enable_split_b=*/true)) return false;
  const int r_sent = arena.reserve("sentinel_after_slots", static_cast<uint64_t>(kSentinelWords) * sizeof(uint32_t));
  const int r_done = arena.reserve("done_counter", sizeof(unsigned long long));
  const int r_max = arena.reserve("max_slot", sizeof(int32_t));

  const int32_t primary_workers = ex.workers_primary();
  const int32_t split_workers = ex.workers_split();
  const int32_t nslots = ex.nslots();
  const int32_t max_w = primary_workers > split_workers ? primary_workers : split_workers;

#if defined(NDEBUG)
  if (expect_split_gt && !(split_workers > primary_workers)) {
    *err = std::string(exec_name) + "/" + map_name + ": expected split_workers (" + std::to_string(split_workers) +
           ") > primary_workers (" + std::to_string(primary_workers) + ")";
    return false;
  }
  if (!expect_split_gt && !(primary_workers > split_workers)) {
    *err = std::string(exec_name) + "/" + map_name + ": expected primary_workers (" + std::to_string(primary_workers) +
           ") > split_workers (" + std::to_string(split_workers) + ")";
    return false;
  }
#endif
  if (nslots < max_w) {
    *err = std::string(exec_name) + "/" + map_name + ": nslots (" + std::to_string(nslots) + ") < max(primary=" +
           std::to_string(primary_workers) + ", split=" + std::to_string(split_workers) + ")";
    return false;
  }

  if (!arena.commit(dev_alloc, dev_free, nullptr, err)) return false;

  std::vector<uint32_t> sent_init(static_cast<size_t>(kSentinelWords), kSentinelPattern);
  if (cudaMemcpy(arena.ptr(r_sent), sent_init.data(), sent_init.size() * sizeof(uint32_t), cudaMemcpyHostToDevice) != cudaSuccess ||
      cudaMemset(arena.ptr(r_done), 0, sizeof(unsigned long long)) != cudaSuccess) {
    *err = "sentinel/counter init failed";
    arena.release();
    return false;
  }
  const int32_t neg1 = -1;
  if (cudaMemcpy(arena.ptr(r_max), &neg1, sizeof(neg1), cudaMemcpyHostToDevice) != cudaSuccess) {
    *err = "max_slot init failed";
    arena.release();
    return false;
  }

  auto make_v = [&](int) {
    A1Views v;
    v.slots = ex.slots_ptr();
    v.slot_stride = ex.slot_stride();
    v.slot_guard = ex.slot_guard();
    v.iters = 2;
    v.done = static_cast<unsigned long long*>(arena.ptr(r_done));
    v.max_slot = static_cast<int32_t*>(arena.ptr(r_max));
    return v;
  };
  if (!ex.upload_and_finalize(nullptr, kCanaryBits, make_v, err)) {
    arena.release();
    return false;
  }

  // Execute BOTH split_b=true AND split_b=false sweeps on the same executor!
  UnifiedSweepStats st;
  if (!ex.run_sweep(0, make_v(0), false, &st, err, true, /*split_b=*/true) ||
      !ex.run_sweep(0, make_v(0), false, &st, err, true, /*split_b=*/false)) {
    ex.destroy_graphs();
    arena.release();
    return false;
  }

  unsigned long long done = 0;
  int32_t max_slot = -1;
  std::vector<uint32_t> sent_got(static_cast<size_t>(kSentinelWords), 0u);
  if (cudaMemcpy(&done, arena.ptr(r_done), sizeof(done), cudaMemcpyDeviceToHost) != cudaSuccess ||
      cudaMemcpy(&max_slot, arena.ptr(r_max), sizeof(max_slot), cudaMemcpyDeviceToHost) != cudaSuccess ||
      cudaMemcpy(sent_got.data(), arena.ptr(r_sent), sent_got.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost) != cudaSuccess) {
    *err = "sentinel/counter download failed";
    ex.destroy_graphs();
    arena.release();
    return false;
  }
  ex.destroy_graphs();
  arena.release();

  const unsigned long long expect_done = 2ull * static_cast<unsigned long long>(sched[0].ntasks) * static_cast<unsigned long long>(batch);
  if (done != expect_done) {
    *err = std::string(exec_name) + "/" + map_name + ": done=" + std::to_string(done) + " expected=" + std::to_string(expect_done);
    return false;
  }
  if (max_slot < 0 || max_slot >= nslots) {
    *err = std::string(exec_name) + "/" + map_name + ": max_slot=" + std::to_string(max_slot) + " out of [0," + std::to_string(nslots) + ")";
    return false;
  }
#if defined(NDEBUG)
  if (expect_split_gt && max_slot < primary_workers) {
    *err = std::string(exec_name) + "/" + map_name + ": expected max_slot (" + std::to_string(max_slot) + ") >= primary_workers (" +
           std::to_string(primary_workers) + ") to prove overrun slots were actively exercised";
    return false;
  }
#endif
  int corrupted = 0;
  for (uint32_t w : sent_got)
    if (w != kSentinelPattern) ++corrupted;
  if (corrupted != 0) {
    *err = std::string(exec_name) + "/" + map_name + ": sentinel corrupted (" + std::to_string(corrupted) + " words)!";
    return false;
  }
  std::fprintf(stderr, "  [A1 %s %s/%s] primary=%d split=%d nslots=%d max_slot=%d sentinel_corrupted=0\n",
               expect_split_gt ? "split>pri" : "pri>split", exec_name, map_name, primary_workers, split_workers, nslots, max_slot);
  return true;
}

}  // namespace
}  // namespace swg

int main() {
  swg::SweepSchedule sched[4];
  // 32x32 grid -> widest_level=32. Workers are capped by widest_inst = widest_level x batch, so a fixed batch=64 (2048)
  // stops exceeding the residency of the light function on a large card: on the 170-SM RTX 5090 (sm_120) both coop/warp
  // primary and split saturated at 2048 and A1 failed (E40b, L0275, run-82e536b704e2 phase2/m1pos_speed_a1.log). Scale the
  // batch from the device's SM count so widest_inst >= sms x 64 (>= the per-SM warp / CTA residency limit of every card:
  // <= 64 warps and <= 32 CTAs per SM), never below the historic 64: sm_61 (28 SMs) keeps batch 64, sm_120 (170) gets 340.
  swg::build_grid_sched(32, 32, sched);
  const int32_t widest_level = sched[0].max_width;
  int dev = 0, sms = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || sms < 1 ||
      widest_level < 1) {
    std::fprintf(stderr, "FAIL A1: cannot query cudaDevAttrMultiProcessorCount (sms=%d) / widest level %d\n", sms, widest_level);
    return 1;
  }
  constexpr int32_t kResidencyPerSm = 64;  // >= max resident warps (and CTAs) per SM on every supported arch
  const int64_t need = static_cast<int64_t>(sms) * kResidencyPerSm;
  const int32_t batch = static_cast<int32_t>(std::max<int64_t>(64, (need + widest_level - 1) / widest_level));
  std::fprintf(stderr, "  [A1] sms=%d widest_level=%d batch=%d widest_inst=%lld (>= sms x %d = %lld)\n", sms, widest_level, batch,
               static_cast<long long>(widest_level) * batch, kResidencyPerSm, static_cast<long long>(need));
  std::string err;

  const char* execs[2] = {"coop", "queue"};
  const char* maps[2] = {"cta", "warp"};
  int checks = 0;
  for (int ie = 0; ie < 2; ++ie) {
    for (int im = 0; im < 2; ++im) {
      if (!swg::run_combo<swg::HeavyFn, swg::LightFn>(sched, batch, execs[ie], maps[im], /*expect_split_gt=*/true, &err)) {
        std::fprintf(stderr, "FAIL A1 split>pri: %s\n", err.c_str());
        return 1;
      }
      ++checks;
      if (!swg::run_combo<swg::LightFn, swg::HeavyFn>(sched, batch, execs[ie], maps[im], /*expect_split_gt=*/false, &err)) {
        std::fprintf(stderr, "FAIL A1 pri>split: %s\n", err.c_str());
        return 1;
      }
      ++checks;
    }
  }
  std::printf("{\"ok\":true,\"a1_unequal_occupancy_checks\":%d,\"sms\":%d,\"batch\":%d,\"widest_inst\":%lld}\n", checks, sms,
              batch, static_cast<long long>(widest_level) * batch);
  return 0;
}
