// tools/roof/roofbench.cu — card constants for the roofline speed gates (lane m0-roof, ADR-0003 §2).
//
// Measures, on whatever card the process runs on, the constants of T_opt:
//   mem.*    sustained global-memory bandwidth (read / write / copy / in-place update; lane stride 1 word,
//            MDC words = direction-fast bins, per-thread streams), cache-resident read, shared memory
//   arith.*  FP32 (and FP64) rates per operation class with all SMs busy (".thr") and the dependent-chain
//            latency of one lane on an otherwise idle device (".lat1"), incl. the Thomas-type recurrences
//   fn.*     transcendentals SWAN uses, native FP32 and FP64 (cost class of an oracle-exact implementation)
//   mix.*    the oracle's per-bin operation mix (roofmix.cu), strict and with FMA contraction
//   dep.*    cost of ordering two dependent groups: host launch + sync, launch without sync, on-device
//            hand-off inside a running kernel (flag spin, fenced, atomic word), cooperative grid barrier
//   xfer.*   host<->device transfer latency and rate;  s1: context creation, first launch (module load)
//
// Truthfulness of a microbenchmark: every kernel's result is consumed and compared with a host reference
// (bitwise for IEEE operations and integer checksums, tolerance for library functions), and every
// benchmark is timed at n and 2n — the time must double (a dropped loop does not). The benchmark
// "selftest.dead_work" is deliberately broken (result not consumed) and must be flagged by these checks.
//
// No literal of any card: sizes derive from cudaDeviceProp. Usage: roofbench --out FILE [--reps N]
//   [--target-ms T] [--only PREFIX[,PREFIX…]] [--mdc N] [--quick]
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

#if defined(__linux__)
#include <sys/mman.h>
#endif

#include "roof_common.h"

#ifndef ROOF_BUILD_INFO
#define ROOF_BUILD_INFO "unknown"
#endif

namespace {

double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

struct GpuTimer {
  cudaEvent_t a = nullptr, b = nullptr;
  void init() {
    if (!a) {
      cudaEventCreate(&a);
      cudaEventCreate(&b);
    }
  }
  template <class F>
  double time(F&& fn) {
    init();
    cudaError_t e = cudaEventRecord(a, 0);
    if (e != cudaSuccess) { std::fprintf(stderr, "roofbench: cudaEventRecord(a): %s\n", cudaGetErrorString(e)); std::exit(3); }
    fn();
    e = cudaEventRecord(b, 0);
    if (e != cudaSuccess) { std::fprintf(stderr, "roofbench: cudaEventRecord(b): %s\n", cudaGetErrorString(e)); std::exit(3); }
    e = cudaEventSynchronize(b);
    if (e != cudaSuccess) { std::fprintf(stderr, "roofbench: cudaEventSynchronize: %s\n", cudaGetErrorString(e)); std::exit(3); }
    float ms = 0.0f;
    e = cudaEventElapsedTime(&ms, a, b);
    if (e != cudaSuccess) { std::fprintf(stderr, "roofbench: cudaEventElapsedTime: %s\n", cudaGetErrorString(e)); std::exit(3); }
    return static_cast<double>(ms) * 1e-3;
  }
} g_gt;

void die(const char* what, cudaError_t e) {
  std::fprintf(stderr, "roofbench: %s: %s\n", what, cudaGetErrorString(e));
  std::exit(3);
}
#define CK(call) \
  do { \
    cudaError_t e_ = (call); \
    if (e_ != cudaSuccess) die(#call, e_); \
  } while (0)

struct Options {
  std::string out;
  std::vector<std::string> only;
  int reps = 10;
  double target_s = 0.020;  // run time of the n-sized run (the 2n run takes twice that)
  int mdc = 36;             // direction bins of the "direction-fast" stride (a problem shape, not a card value)
  int mem_bs = 0;           // 0 = tune: threads per block of the bandwidth kernels
  int mem_mult = 0;         // 0 = tune: blocks per SM of the bandwidth kernels
} g_opt;

struct Device {
  cudaDeviceProp p;
  int driver = 0, runtime = 0;
  size_t free_b = 0, total_b = 0;
  int sms = 0, warp = 0, tpm = 0;  // SMs, warp size, max resident threads per SM
} g_dev;

bool selected(const std::string& name) {
  if (g_opt.only.empty()) return true;
  for (const auto& p : g_opt.only)
    if (name.compare(0, p.size(), p) == 0) return true;
  return false;
}

// ------------------------------------------------------------------------------------------------ records
struct Rec {
  std::string name, unit, ops, config, note, check;
  double units_per_n = 0;
  long long n = 0;
  std::vector<double> t1, t2;
  bool check_ok = true;
  bool expect_fail = false;
};
std::vector<Rec> g_recs;

double vmin(const std::vector<double>& v) { return *std::min_element(v.begin(), v.end()); }
double vmed(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  const size_t n = v.size();
  return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

// Times run_s(n) and run_s(2n) (returning elapsed seconds — GPU hardware events for device kernels,
// host steady_clock for host-launch/transfer benchmarks), `reps` times each, interleaved.
Rec measure_s(const std::string& name, const std::string& unit, double units_per_n, const std::string& ops,
              const std::string& config, long long n0, long long nmax, const std::function<double(long long)>& run_s,
              const std::function<bool(long long, std::string*)>& check) {
  Rec r;
  r.name = name;
  r.unit = unit;
  r.units_per_n = units_per_n;
  r.ops = ops;
  r.config = config;
  long long n = n0;
  run_s(n);  // warm-up (also the first launch of this kernel)
  for (int pass = 0; pass < 6; ++pass) {
    const double t = run_s(n);
    if (t >= 0.5 * g_opt.target_s || n >= nmax) {
      if (t > 0 && n < nmax) n = std::max<long long>(1, std::min<long long>(nmax, static_cast<long long>(std::llround(n * g_opt.target_s / t))));
      break;
    }
    const double f = t > 0 ? std::min(64.0, 1.2 * g_opt.target_s / t) : 64.0;
    n = std::min<long long>(nmax, std::max<long long>(n + 1, static_cast<long long>(n * f)));
  }
  r.n = n;
  // settle: let the card's clock reach steady state for this kernel
  for (const double t0 = now(); now() - t0 < 8.0 * g_opt.target_s;) run_s(n);
  std::string why;
  for (int i = 0; i < g_opt.reps; ++i) {
    r.t1.push_back(run_s(n));
    if (!check(n, &why)) r.check_ok = false;
    r.t2.push_back(run_s(2 * n));
    if (!check(2 * n, &why)) r.check_ok = false;
  }
  const double scale = vmin(r.t2) / vmin(r.t1);
  char buf[160];
  std::snprintf(buf, sizeof buf, "scale(2n/n)=%.3f", scale);
  r.check = (r.check_ok ? std::string("result ok; ") : std::string("RESULT MISMATCH (") + why + "); ") + buf;
  if (scale < 1.8 || scale > 2.2) r.check_ok = false;
  std::fprintf(stderr, "  %-34s %s  %.4g s/%s best  n=%lld %s\n", name.c_str(), r.check_ok ? "ok  " : "FAIL", vmin(r.t2) / (2.0 * n * units_per_n),
               unit.c_str(), n, r.check.c_str());
  return r;
}

Rec measure(const std::string& name, const std::string& unit, double units_per_n, const std::string& ops,
            const std::string& config, long long n0, long long nmax, const std::function<void(long long)>& run,
            const std::function<bool(long long, std::string*)>& check) {
  return measure_s(name, unit, units_per_n, ops, config, n0, nmax,
                   [&](long long n) {
                     const double t0 = now();
                     run(n);
                     return now() - t0;
                   },
                   check);
}

// ------------------------------------------------------------------------------------------------ memory
// a[i] = i for the whole array (uint32 wraps); sum of one pass over n words is n(n-1)/2 mod 2^32.
__global__ void k_fill(uint32_t* a, uint32_t chunk) {
  uint32_t* const base = a + static_cast<uint64_t>(blockIdx.x) * chunk;
  const uint32_t g0 = static_cast<uint32_t>(static_cast<uint64_t>(blockIdx.x) * chunk);
  for (uint32_t i = threadIdx.x; i < chunk; i += blockDim.x) base[i] = g0 + i;
}
// lane stride 1 word: a warp reads 32 consecutive words per load
__global__ void k_read(const uint32_t* a, uint32_t chunk, int passes, uint32_t* out) {
  const uint32_t* const base = a + static_cast<uint64_t>(blockIdx.x) * chunk;
  const uint32_t bs = blockDim.x;
  uint32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
  for (int p = 0; p < passes; ++p)
    for (uint32_t i = threadIdx.x; i < chunk; i += 4 * bs) {
      s0 += base[i];
      s1 += base[i + bs];
      s2 += base[i + 2 * bs];
      s3 += base[i + 3 * bs];
    }
  out[blockIdx.x * bs + threadIdx.x] = s0 + s1 + s2 + s3;
}
// 8-byte lanes: a warp moves 256 B per instruction
__global__ void k_read64(const unsigned long long* a, uint32_t chunk2, int passes, uint32_t* out) {
  const unsigned long long* const base = a + static_cast<uint64_t>(blockIdx.x) * chunk2;
  const uint32_t bs = blockDim.x;
  // each 64-bit accumulator keeps the two 32-bit word sums apart until the end (end-around carry fold)
  unsigned long long s0 = 0, s1 = 0, s2 = 0, s3 = 0;
  uint32_t acc = 0;
  for (int p = 0; p < passes; ++p) {
    for (uint32_t i = threadIdx.x; i < chunk2; i += 4 * bs) {
      const unsigned long long v0 = base[i], v1 = base[i + bs], v2 = base[i + 2 * bs], v3 = base[i + 3 * bs];
      s0 += v0 & 0xFFFFFFFFull;
      s1 += v0 >> 32;
      s2 += v1 & 0xFFFFFFFFull;
      s3 += v1 >> 32;
      s0 += v2 & 0xFFFFFFFFull;
      s1 += v2 >> 32;
      s2 += v3 & 0xFFFFFFFFull;
      s3 += v3 >> 32;
    }
    acc += static_cast<uint32_t>(s0) + static_cast<uint32_t>(s1) + static_cast<uint32_t>(s2) + static_cast<uint32_t>(s3);
    s0 = s1 = s2 = s3 = 0;
  }
  out[blockIdx.x * bs + threadIdx.x] = acc;
}
__global__ void k_copy64(unsigned long long* dst, const unsigned long long* src, uint32_t chunk2, int passes) {
  unsigned long long* const d = dst + static_cast<uint64_t>(blockIdx.x) * chunk2;
  const unsigned long long* const s = src + static_cast<uint64_t>(blockIdx.x) * chunk2;
  const uint32_t bs = blockDim.x;
  const unsigned long long inc = 0x0000000100000001ull;
  for (int p = 0; p < passes; ++p)
    for (uint32_t i = threadIdx.x; i < chunk2; i += 4 * bs) {
      d[i] = s[i] + inc * static_cast<unsigned>(p);
      d[i + bs] = s[i + bs] + inc * static_cast<unsigned>(p);
      d[i + 2 * bs] = s[i + 2 * bs] + inc * static_cast<unsigned>(p);
      d[i + 3 * bs] = s[i + 3 * bs] + inc * static_cast<unsigned>(p);
    }
}
// lane stride `L` words: thread j of the block reads rows j, j+bs, … of an [rows][L] view, each row in order
__global__ void k_read_rows(const uint32_t* a, uint32_t chunk, uint32_t L, int passes, uint32_t* out) {
  const uint32_t* const base = a + static_cast<uint64_t>(blockIdx.x) * chunk;
  const uint32_t bs = blockDim.x, rows = chunk / L;
  uint32_t s = 0;
  for (int p = 0; p < passes; ++p)
    for (uint32_t r = threadIdx.x; r < rows; r += bs) {
      const uint32_t* const row = base + r * L;
      for (uint32_t c = 0; c < L; ++c) s += row[c];
    }
  out[blockIdx.x * bs + threadIdx.x] = s;
}
__global__ void k_write(uint32_t* a, uint32_t chunk, int passes) {
  uint32_t* const base = a + static_cast<uint64_t>(blockIdx.x) * chunk;
  const uint32_t g0 = static_cast<uint32_t>(static_cast<uint64_t>(blockIdx.x) * chunk);
  const uint32_t bs = blockDim.x;
  for (int p = 0; p < passes; ++p)
    for (uint32_t i = threadIdx.x; i < chunk; i += 4 * bs) {
      base[i] = g0 + i + static_cast<uint32_t>(p);
      base[i + bs] = g0 + i + bs + static_cast<uint32_t>(p);
      base[i + 2 * bs] = g0 + i + 2 * bs + static_cast<uint32_t>(p);
      base[i + 3 * bs] = g0 + i + 3 * bs + static_cast<uint32_t>(p);
    }
}
__global__ void k_copy(uint32_t* dst, const uint32_t* src, uint32_t chunk, int passes) {
  uint32_t* const d = dst + static_cast<uint64_t>(blockIdx.x) * chunk;
  const uint32_t* const s = src + static_cast<uint64_t>(blockIdx.x) * chunk;
  const uint32_t bs = blockDim.x;
  for (int p = 0; p < passes; ++p)
    for (uint32_t i = threadIdx.x; i < chunk; i += 4 * bs) {
      d[i] = s[i] + static_cast<uint32_t>(p);
      d[i + bs] = s[i + bs] + static_cast<uint32_t>(p);
      d[i + 2 * bs] = s[i + 2 * bs] + static_cast<uint32_t>(p);
      d[i + 3 * bs] = s[i + 3 * bs] + static_cast<uint32_t>(p);
    }
}
__global__ void k_update(uint32_t* a, uint32_t chunk, int passes) {
  uint32_t* const base = a + static_cast<uint64_t>(blockIdx.x) * chunk;
  const uint32_t bs = blockDim.x;
  for (int p = 0; p < passes; ++p)
    for (uint32_t i = threadIdx.x; i < chunk; i += 4 * bs) {
      base[i] += 1u;
      base[i + bs] += 1u;
      base[i + 2 * bs] += 1u;
      base[i + 3 * bs] += 1u;
    }
}
__global__ void k_update_rows(uint32_t* a, uint32_t chunk, uint32_t L, int passes) {
  uint32_t* const base = a + static_cast<uint64_t>(blockIdx.x) * chunk;
  const uint32_t bs = blockDim.x, rows = chunk / L;
  for (int p = 0; p < passes; ++p)
    for (uint32_t r = threadIdx.x; r < rows; r += bs) {
      uint32_t* const row = base + r * L;
      for (uint32_t c = 0; c < L; ++c) row[c] += 1u;
    }
}
// shared memory: words move between the two halves of a per-block array, +1 per move (exact check)
__global__ void k_smem(uint32_t* out, int iters, int half) {
  extern __shared__ uint32_t s[];
  const int bs = static_cast<int>(blockDim.x), t = static_cast<int>(threadIdx.x);
  for (int i = t; i < half; i += bs) {
    s[i] = static_cast<uint32_t>(i);
    s[half + i] = 0u;
  }
  for (int it = 0; it < iters; ++it) {
    for (int i = t; i < half; i += bs) s[half + i] = s[i] + 1u;
    for (int i = t; i < half; i += bs) s[i] = s[half + i] + 1u;
  }
  uint32_t acc = 0;
  for (int i = t; i < half; i += bs) acc += s[i];
  out[blockIdx.x * blockDim.x + threadIdx.x] = acc;
}

uint32_t sum_first(uint64_t n) {  // sum of i for i in [0, n) mod 2^32
  const uint64_t a = n % 2 == 0 ? n / 2 : n, b = n % 2 == 0 ? n - 1 : (n - 1) / 2;
  return static_cast<uint32_t>(a) * static_cast<uint32_t>(b);
}

std::string g_mem_tuning;  // JSON rows of the configuration sweep

// Bandwidth kernels are measured in the configuration (threads per block, blocks per SM) that gives the
// highest rate for each kind: BW* is the best sustained rate of the card, not the rate of one arbitrary
// launch shape. The sweep is recorded in the output.
void bench_memory() {
  const uint32_t L = static_cast<uint32_t>(g_opt.mdc);
  // two arrays; at most 2^28 words each, at most a third of the free memory together
  const uint64_t words = std::min<uint64_t>(1ull << 28, g_dev.free_b / 3 / 4 / 2);
  const int max_threads = g_dev.sms * g_dev.tpm;
  uint32_t *a = nullptr, *b = nullptr, *out = nullptr;
  CK(cudaMalloc(&a, words * 4));
  CK(cudaMalloc(&b, words * 4));
  CK(cudaMalloc(&out, static_cast<size_t>(max_threads) * 4));
  std::vector<uint32_t> hout(static_cast<size_t>(max_threads));
  struct Cfg {
    int bs, mult, grid;
    uint32_t chunk;
    uint64_t n;
  };
  auto make = [&](int bs, int mult) {
    Cfg c;
    c.bs = bs;
    c.mult = mult;
    c.grid = g_dev.sms * mult;
    const uint64_t unit = 8ull * bs * L;  // unrolled loops, whole rows, 8-byte lanes
    c.chunk = static_cast<uint32_t>(words / c.grid / unit * unit);
    c.n = static_cast<uint64_t>(c.chunk) * c.grid;
    return c;
  };
  std::vector<Cfg> cands;
  if (g_opt.mem_bs > 0 && g_opt.mem_mult > 0) {
    cands.push_back(make(g_opt.mem_bs, g_opt.mem_mult));
  } else {
    for (int bs = g_dev.warp; bs <= g_dev.p.maxThreadsPerBlock; bs *= 2)
      for (int mult = 1; bs * mult <= g_dev.tpm; mult *= 2) cands.push_back(make(bs, mult));
  }
  for (const Cfg& c : cands)
    if (c.chunk == 0) {
      std::fprintf(stderr, "roofbench: not enough free device memory for the bandwidth arrays\n");
      std::exit(3);
    }
  auto fill = [&](const Cfg& c) {
    k_fill<<<c.grid, c.bs>>>(a, c.chunk);
    k_fill<<<c.grid, c.bs>>>(b, c.chunk);
    CK(cudaDeviceSynchronize());
  };
  auto out_sum = [&](const Cfg& c) {
    const size_t nt = static_cast<size_t>(c.grid) * c.bs;
    CK(cudaMemcpy(hout.data(), out, nt * 4, cudaMemcpyDeviceToHost));
    uint32_t s = 0;
    for (size_t i = 0; i < nt; ++i) s += hout[i];
    return s;
  };
  auto array_sum = [&](const Cfg& c, const uint32_t* arr) {  // untimed verification pass
    k_read<<<c.grid, c.bs>>>(arr, c.chunk, 1, out);
    CK(cudaDeviceSynchronize());
    return out_sum(c);
  };
  auto expect = [&](uint32_t got, uint32_t want, std::string* why) {
    if (got == want) return true;
    char m[96];
    std::snprintf(m, sizeof m, "checksum %08x != %08x", got, want);
    *why = m;
    return false;
  };
  enum Kind { kRead, kRead64, kRows, kStream, kWrite, kCopy, kCopy64, kUpdate, kUpdateRows, kNumKinds };
  const char* names[kNumKinds] = {"mem.read_coalesced", "mem.read_coalesced64", "mem.read_rows_mdc", "mem.read_stream", "mem.write_coalesced",
                                  "mem.copy_coalesced", "mem.copy_coalesced64", "mem.update_coalesced", "mem.update_rows_mdc"};
  const double sides[kNumKinds] = {1, 1, 1, 1, 1, 2, 2, 2, 2};  // bytes counted per array byte (read + write = 2)
  auto launch_async = [&](Kind k, const Cfg& c, int p) {
    switch (k) {
      case kRead: k_read<<<c.grid, c.bs>>>(a, c.chunk, p, out); break;
      case kRead64: k_read64<<<c.grid, c.bs>>>(reinterpret_cast<unsigned long long*>(a), c.chunk / 2, p, out); break;
      case kRows: k_read_rows<<<c.grid, c.bs>>>(a, c.chunk, L, p, out); break;
      case kStream: k_read_rows<<<c.grid, c.bs>>>(a, c.chunk, c.chunk / static_cast<uint32_t>(c.bs), p, out); break;
      case kWrite: k_write<<<c.grid, c.bs>>>(a, c.chunk, p); break;
      case kCopy: k_copy<<<c.grid, c.bs>>>(b, a, c.chunk, p); break;
      case kCopy64: k_copy64<<<c.grid, c.bs>>>(reinterpret_cast<unsigned long long*>(b), reinterpret_cast<unsigned long long*>(a), c.chunk / 2, p); break;
      case kUpdate: k_update<<<c.grid, c.bs>>>(a, c.chunk, p); break;
      case kUpdateRows: k_update_rows<<<c.grid, c.bs>>>(a, c.chunk, L, p); break;
      default: break;
    }
  };
  auto launch = [&](Kind k, const Cfg& c, int p) {
    launch_async(k, c, p);
    CK(cudaDeviceSynchronize());
  };
  for (int ki = 0; ki < kNumKinds; ++ki) {
    const Kind k = static_cast<Kind>(ki);
    if (!selected(names[ki])) continue;
    // configuration sweep: best of three two-pass runs per candidate
    size_t best = 0;
    double best_rate = 0;
    for (size_t ci = 0; ci < cands.size(); ++ci) {
      const Cfg& c = cands[ci];
      fill(c);
      launch(k, c, 1);
      double t = 1e30;
      for (int r = 0; r < 3; ++r) {
        const double t0 = now();
        launch(k, c, 2);
        t = std::min(t, now() - t0);
      }
      const double rate = 2.0 * c.n * 4.0 * sides[ki] / t;
      char row[160];
      std::snprintf(row, sizeof row, "%s{\"name\": \"%s\", \"threads_per_block\": %d, \"blocks_per_sm\": %d, \"bytes_per_s\": %.6g}", g_mem_tuning.empty() ? "" : ",\n  ",
                    names[ki], c.bs, c.mult, rate);
      g_mem_tuning += row;
      if (rate > best_rate) {
        best_rate = rate;
        best = ci;
      }
    }
    const Cfg c = cands[best];
    fill(c);
    const uint32_t s0 = sum_first(c.n), n32 = static_cast<uint32_t>(c.n);
    char cfg[200];
    std::snprintf(cfg, sizeof cfg, "grid %d x %d threads (%d blocks per SM, best of %zu configurations), array %.1f MiB%s", c.grid, c.bs, c.mult, cands.size(),
                  c.n * 4.0 / (1 << 20), sides[ki] > 1 ? ", read + write counted" : "");
    uint32_t done = 0;
    g_recs.push_back(measure_s(names[ki], "byte", c.n * 4.0 * sides[ki], "", cfg, 1, 4096,
                               [&](long long p) {
                                 const double dt = g_gt.time([&]() { launch_async(k, c, static_cast<int>(p)); });
                                 done += static_cast<uint32_t>(p);
                                 return dt;
                               },
                             [&](long long p, std::string* w) {
                               const uint32_t pp = static_cast<uint32_t>(p);
                               switch (k) {
                                 case kRead: case kRead64: case kRows: case kStream: return expect(out_sum(c), s0 * pp, w);
                                 case kWrite: return expect(array_sum(c, a), s0 + n32 * (pp - 1u), w);
                                 case kCopy: case kCopy64: return expect(array_sum(c, b), s0 + n32 * (pp - 1u), w);
                                 default: return expect(array_sum(c, a), s0 + n32 * done, w);
                               }
                             }));
  }
  // cache-resident read: a quarter of the reported L2 (or 64 KiB per SM when the device reports none)
  if (selected("mem.read_cached")) {
    const int bs = 256;
    const uint64_t l2 = g_dev.p.l2CacheSize > 0 ? static_cast<uint64_t>(g_dev.p.l2CacheSize) : 65536ull * g_dev.sms;
    const int cgrid = g_dev.sms;
    const uint32_t cchunk = static_cast<uint32_t>(l2 / 4 / 4 / cgrid / (4ull * bs) * (4ull * bs));
    if (cchunk > 0) {
      const uint64_t cn = static_cast<uint64_t>(cchunk) * cgrid;
      k_fill<<<cgrid, bs>>>(a, cchunk);
      CK(cudaDeviceSynchronize());
      const uint32_t cs0 = sum_first(cn);
      char c2[160];
      std::snprintf(c2, sizeof c2, "grid %d x %d threads, array %.1f KiB (reported L2 %.0f KiB)", cgrid, bs, cn * 4.0 / 1024, g_dev.p.l2CacheSize / 1024.0);
      auto csum = [&]() {
        CK(cudaMemcpy(hout.data(), out, static_cast<size_t>(cgrid) * bs * 4, cudaMemcpyDeviceToHost));
        uint32_t s = 0;
        for (int i = 0; i < cgrid * bs; ++i) s += hout[static_cast<size_t>(i)];
        return s;
      };
      g_recs.push_back(measure_s("mem.read_cached", "byte", cn * 4.0, "", c2, 64, 1 << 24,
                                 [&](long long p) { return g_gt.time([&]() { k_read<<<cgrid, bs>>>(a, cchunk, static_cast<int>(p), out); }); },
                               [&](long long p, std::string* w) { return expect(csum(), cs0 * static_cast<uint32_t>(p), w); }));
    }
  }
  CK(cudaFree(a));
  CK(cudaFree(b));
  // shared memory
  if (selected("smem.move")) {
    const int bs = 256;
    const int half = static_cast<int>(g_dev.p.sharedMemPerBlock / 4 / 2 / 2 / bs * bs);  // half of half the block limit
    const int sgrid = g_dev.sms * 2;
    const size_t smem = static_cast<size_t>(half) * 2 * 4;
    char c3[160];
    std::snprintf(c3, sizeof c3, "grid %d x %d threads, %zu B shared per block", sgrid, bs, smem);
    auto ssum = [&]() {
      CK(cudaMemcpy(hout.data(), out, static_cast<size_t>(sgrid) * bs * 4, cudaMemcpyDeviceToHost));
      uint32_t s = 0;
      for (int i = 0; i < sgrid * bs; ++i) s += hout[static_cast<size_t>(i)];
      return s;
    };
    // per block: sum over i<half of (i + 2*iters)
    g_recs.push_back(measure_s("smem.move", "byte", 2.0 * half * 8.0 * sgrid, "", c3, 64, 1 << 26,
                               [&](long long it) { return g_gt.time([&]() { k_smem<<<sgrid, bs, smem>>>(out, static_cast<int>(it), half); }); },
                             [&](long long it, std::string* w) {
                               const uint32_t per = sum_first(static_cast<uint64_t>(half)) + static_cast<uint32_t>(half) * 2u * static_cast<uint32_t>(it);
                               return expect(ssum(), per * static_cast<uint32_t>(sgrid), w);
                             }));
  }
  CK(cudaFree(out));
}

// ------------------------------------------------------------------------------------------------ arithmetic
// One body = Op::step; a loop iteration runs 32 bodies. The same code is the host reference.
#define ROOF_OP(NAME, T, OPS, BODY) \
  struct NAME { \
    typedef T real_t; \
    static const char* ops() { return OPS; } \
    __host__ __device__ static inline void step(T& x, T& y, const T c0, const T c1, const T c2, const T c3) { BODY } \
  };
ROOF_OP(OpAdd, float, "add:2", x = x + c0; x = x - c1; (void)y; (void)c2; (void)c3;)
ROOF_OP(OpMul, float, "mul:2", x = x * c0; x = x * c1; (void)y; (void)c2; (void)c3;)
ROOF_OP(OpDiv, float, "div:2", x = c0 / x; x = c1 / x; (void)y; (void)c2; (void)c3;)
ROOF_OP(OpMulAdd, float, "mul:1,add:1", x = x * c0 + c1; (void)y; (void)c2; (void)c3;)
ROOF_OP(OpFma, float, "fma:1", x = fmaf(x, c0, c1); (void)y; (void)c2; (void)c3;)
ROOF_OP(OpSqrtAdd, float, "sqrt:1,add:1", x = sqrtf(x + c0); (void)y; (void)c1; (void)c2; (void)c3;)
// SWAN 41.51 swancom1.ftn:6418-6465 SOLMAT — the three recurrences of the Thomas algorithm:
//   forward, right-hand side only (factors known):  RA(i) = RA(i) - TEMP(i)*RA(i-1)
ROOF_OP(OpFwdRhs, float, "mul:1,add:1", x = c0 - c1 * x; (void)y; (void)c2; (void)c3;)
//   back substitution:  X(i) = (RA(i) - UA(i)*X(i+1)) / DA(i)
ROOF_OP(OpBack, float, "mul:1,add:1,div:1", x = (c0 - c1 * x) / c2; (void)y; (void)c3;)
//   forward, full elimination:  TEMP = LA/DA(i-1); DA(i) = DA(i) - TEMP*UA(i-1); RA(i) = RA(i) - TEMP*RA(i-1)
ROOF_OP(OpFwdFull, float, "div:1,mul:2,add:2", const float t = c0 / x; x = c1 - t * c2; y = c3 - t * y;)
// fast variants (FMA contraction; reciprocal instead of the divide)
ROOF_OP(OpFwdRhsFma, float, "fma:1", x = fmaf(-c1, x, c0); (void)y; (void)c2; (void)c3;)
ROOF_OP(OpBackFma, float, "fma:1,div:1", x = fmaf(-c1, x, c0) / c2; (void)y; (void)c3;)
ROOF_OP(OpBackFmaRecip, float, "fma:1,mul:1", x = fmaf(-c1, x, c0) * c3; (void)y; (void)c2;)
// FP64 (SWAN's DOUBLE sites; cost class of oracle-exact library functions)
ROOF_OP(OpDAdd, double, "dadd:2", x = x + c0; x = x - c1; (void)y; (void)c2; (void)c3;)
ROOF_OP(OpDMul, double, "dmul:2", x = x * c0; x = x * c1; (void)y; (void)c2; (void)c3;)
ROOF_OP(OpDDiv, double, "ddiv:2", x = c0 / x; x = c1 / x; (void)y; (void)c2; (void)c3;)
ROOF_OP(OpDMulAdd, double, "dmul:1,dadd:1", x = x * c0 + c1; (void)y; (void)c2; (void)c3;)

template <class T>
__host__ __device__ inline T chain_seed_x(int tid) { return static_cast<T>(1) + static_cast<T>(tid & 1023) * static_cast<T>(1.0 / 4096.0); }
template <class T>
__host__ __device__ inline T chain_seed_y(int tid) { return static_cast<T>(0.5) + static_cast<T>(tid & 255) * static_cast<T>(1.0 / 1024.0); }

template <class Op>
__global__ void k_chain(typename Op::real_t* out, int iters, typename Op::real_t c0, typename Op::real_t c1, typename Op::real_t c2,
                        typename Op::real_t c3, int dead) {
  typedef typename Op::real_t T;
  const int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  T x = chain_seed_x<T>(tid), y = chain_seed_y<T>(tid);
#define ROOF_STEP8 \
  Op::step(x, y, c0, c1, c2, c3); Op::step(x, y, c0, c1, c2, c3); Op::step(x, y, c0, c1, c2, c3); Op::step(x, y, c0, c1, c2, c3); \
  Op::step(x, y, c0, c1, c2, c3); Op::step(x, y, c0, c1, c2, c3); Op::step(x, y, c0, c1, c2, c3); Op::step(x, y, c0, c1, c2, c3);
  for (int i = 0; i < iters; ++i) {  // 32 bodies per iteration: loop control is 2 of 34+ instructions
    ROOF_STEP8 ROOF_STEP8 ROOF_STEP8 ROOF_STEP8
  }
#undef ROOF_STEP8
  // dead != 0 is the self-test mutant: the result is not consumed, the compiler may drop the loop
  out[2 * tid] = dead ? chain_seed_x<T>(tid) : x;
  out[2 * tid + 1] = dead ? chain_seed_y<T>(tid) : y;
}
template <class Op>
__global__ void k_chain_dead(typename Op::real_t* out, int iters, typename Op::real_t c0, typename Op::real_t c1, typename Op::real_t c2,
                             typename Op::real_t c3) {
  typedef typename Op::real_t T;
  const int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  T x = chain_seed_x<T>(tid), y = chain_seed_y<T>(tid);
  for (int i = 0; i < iters; ++i) Op::step(x, y, c0, c1, c2, c3);
  out[2 * tid] = chain_seed_x<T>(tid);  // result of the loop not consumed
  out[2 * tid + 1] = chain_seed_y<T>(tid);
}
template <class Op>
void h_chain(int tid, long long iters, typename Op::real_t c0, typename Op::real_t c1, typename Op::real_t c2, typename Op::real_t c3,
             typename Op::real_t* xy) {
  typedef typename Op::real_t T;
  volatile T vc0 = c0, vc1 = c1, vc2 = c2, vc3 = c3;  // run-time values on the host as on the device
  const T k0 = vc0, k1 = vc1, k2 = vc2, k3 = vc3;
  T x = chain_seed_x<T>(tid), y = chain_seed_y<T>(tid);
  for (long long i = 0; i < 32 * iters; ++i) Op::step(x, y, k0, k1, k2, k3);
  xy[0] = x;
  xy[1] = y;
}

enum Mode { kThr = 0, kLat1 = 1, kWarp1 = 2 };

template <class Op>
void bench_chain(const std::string& name, Mode mode, double c0, double c1, double c2, double c3, bool dead = false) {
  typedef typename Op::real_t T;
  if (!selected(name)) return;
  const int bs = mode == kThr ? 256 : (mode == kLat1 ? 1 : g_dev.warp);
  const int grid = mode == kThr ? g_dev.sms * std::max(1, g_dev.tpm / bs) : 1;
  const int nthreads = grid * bs;
  T* out = nullptr;
  CK(cudaMalloc(&out, static_cast<size_t>(nthreads) * 2 * sizeof(T)));
  std::vector<T> hout(static_cast<size_t>(nthreads) * 2);
  const T k0 = static_cast<T>(c0), k1 = static_cast<T>(c1), k2 = static_cast<T>(c2), k3 = static_cast<T>(c3);
  char cfg[120];
  std::snprintf(cfg, sizeof cfg, "grid %d x %d threads, 32 bodies per loop iteration", grid, bs);
  Rec r = measure_s(name, "body", 32.0 * nthreads, Op::ops(), cfg, 256, 1ll << 26,
                    [&](long long it) {
                      return g_gt.time([&]() {
                        if (dead) k_chain_dead<Op><<<grid, bs>>>(out, static_cast<int>(32 * it), k0, k1, k2, k3);
                        else k_chain<Op><<<grid, bs>>>(out, static_cast<int>(it), k0, k1, k2, k3, 0);
                      });
                    },
                  [&](long long it, std::string* why) {
                    CK(cudaMemcpy(hout.data(), out, hout.size() * sizeof(T), cudaMemcpyDeviceToHost));
                    const int sample[6] = {0, 1, nthreads / 3, nthreads / 2, nthreads - 2, nthreads - 1};
                    for (int s = 0; s < 6; ++s) {
                      const int tid = std::min(std::max(sample[s], 0), nthreads - 1);
                      T xy[2];
                      h_chain<Op>(tid, it, k0, k1, k2, k3, xy);
                      if (std::memcmp(xy, &hout[static_cast<size_t>(2 * tid)], 2 * sizeof(T)) != 0) {
                        char m[160];
                        std::snprintf(m, sizeof m, "thread %d: device %.9g/%.9g host %.9g/%.9g", tid, static_cast<double>(hout[static_cast<size_t>(2 * tid)]),
                                      static_cast<double>(hout[static_cast<size_t>(2 * tid + 1)]), static_cast<double>(xy[0]), static_cast<double>(xy[1]));
                        *why = m;
                        return false;
                      }
                    }
                    return true;
                  });
  r.expect_fail = dead;
  if (dead) r.note = "self-test mutant: the kernel does not consume its result; must be flagged";
  g_recs.push_back(r);
  CK(cudaFree(out));
}

// ---- library functions: independent calls on pseudo-random arguments in [lo, lo + 2^24*scale)
#define ROOF_FN(NAME, T, OPS, EXPR) \
  struct NAME { \
    typedef T real_t; \
    static const char* ops() { return OPS; } \
    __host__ __device__ static inline T f(T a, T b) { (void)b; return EXPR; } \
  };
ROOF_FN(FnBase, float, "base:1", a)
ROOF_FN(FnExp, float, "base:1,exp:1", expf(a))
ROOF_FN(FnLog, float, "base:1,log:1", logf(a))
ROOF_FN(FnLog10, float, "base:1,log10:1", log10f(a))
ROOF_FN(FnPow, float, "base:1,pow:1", powf(a, b))
ROOF_FN(FnSinh, float, "base:1,sinh:1", sinhf(a))
ROOF_FN(FnCosh, float, "base:1,cosh:1", coshf(a))
ROOF_FN(FnTanh, float, "base:1,tanh:1", tanhf(a))
ROOF_FN(FnSin, float, "base:1,sin:1", sinf(a))
ROOF_FN(FnCos, float, "base:1,cos:1", cosf(a))
ROOF_FN(FnAtan2, float, "base:1,atan2:1", atan2f(a, b))
ROOF_FN(FnSqrt, float, "base:1,sqrt:1", sqrtf(a))
ROOF_FN(FnDivI, float, "base:1,div:1", b / a)
ROOF_FN(FnDBase, double, "dbase:1", a)
ROOF_FN(FnDExp, double, "dbase:1,dexp:1", exp(a))
ROOF_FN(FnDLog, double, "dbase:1,dlog:1", log(a))
ROOF_FN(FnDPow, double, "dbase:1,dpow:1", pow(a, b))
ROOF_FN(FnDSinh, double, "dbase:1,dsinh:1", sinh(a))
ROOF_FN(FnDTanh, double, "dbase:1,dtanh:1", tanh(a))

template <class Fn, class T>
__host__ __device__ inline T fn_loop(int tid, long long iters, T lo, T scale, T b) {
  uint32_t s = static_cast<uint32_t>(tid) * 2654435761u + 12345u;
  T acc = static_cast<T>(0);
  for (long long i = 0; i < iters; ++i) {
    s = s * 1664525u + 1013904223u;
    const T a = lo + static_cast<T>(s >> 8) * scale;
    acc = acc + Fn::f(a, b);
  }
  return acc;
}
template <class Fn>
__global__ void k_fn(typename Fn::real_t* out, int iters, typename Fn::real_t lo, typename Fn::real_t scale, typename Fn::real_t b) {
  const int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  out[tid] = fn_loop<Fn, typename Fn::real_t>(tid, iters, lo, scale, b);
}

template <class Fn>
void bench_fn(const std::string& name, double lo, double hi, double b) {
  typedef typename Fn::real_t T;
  if (!selected(name)) return;
  const int bs = 256;
  const int grid = g_dev.sms * std::max(1, g_dev.tpm / bs);
  const int nthreads = grid * bs;
  T* out = nullptr;
  CK(cudaMalloc(&out, static_cast<size_t>(nthreads) * sizeof(T)));
  std::vector<T> hout(static_cast<size_t>(nthreads));
  const T tlo = static_cast<T>(lo), tscale = static_cast<T>((hi - lo) / 16777216.0), tb = static_cast<T>(b);
  char cfg[120];
  std::snprintf(cfg, sizeof cfg, "grid %d x %d threads, arguments in [%g, %g)", grid, bs, lo, hi);
  g_recs.push_back(measure_s(name, "body", static_cast<double>(nthreads), Fn::ops(), cfg, 256, 1ll << 28,
                             [&](long long it) { return g_gt.time([&]() { k_fn<Fn><<<grid, bs>>>(out, static_cast<int>(it), tlo, tscale, tb); }); },
                           [&](long long it, std::string* why) {
                             CK(cudaMemcpy(hout.data(), out, hout.size() * sizeof(T), cudaMemcpyDeviceToHost));
                             const int sample[4] = {0, nthreads / 3, nthreads / 2, nthreads - 1};
                             for (int s = 0; s < 4; ++s) {
                               volatile T vlo = tlo, vsc = tscale, vb = tb;
                               const double h = static_cast<double>(fn_loop<Fn, T>(sample[s], it, vlo, vsc, vb));
                               const double d = static_cast<double>(hout[static_cast<size_t>(sample[s])]);
                               // library functions differ from the host libm in the last bits: tolerance
                               if (!(std::fabs(d - h) <= 2e-3 * std::fabs(h) + 1e-30) || !std::isfinite(d)) {
                                 char m[120];
                                 std::snprintf(m, sizeof m, "thread %d: device %.9g host %.9g", sample[s], d, h);
                                 *why = m;
                                 return false;
                               }
                             }
                             return true;
                           }));
  CK(cudaFree(out));
}

// ---- the oracle's per-bin mix (roofmix.cu)
void bench_mix(const std::string& name, bool fma) {
  if (!selected(name)) return;
  const int bs = 256;
  const int grid = g_dev.sms * std::max(1, g_dev.tpm / bs);
  const int nthreads = grid * bs;
  float* out = nullptr;
  CK(cudaMalloc(&out, static_cast<size_t>(nthreads) * ROOF_MIX_NOUT * sizeof(float)));
  std::vector<float> hout(static_cast<size_t>(nthreads) * ROOF_MIX_NOUT);
  // direction cosines of three neighbouring bins, grid metric, propagation factors, input increments
  const float k[ROOF_MIX_NCONST] = {0.8660254f, 0.5f,   0.9396926f, 0.3420201f, 0.7660444f, 0.6427876f, 1.25e-3f, 2.5e-4f, -1.5e-4f, 1.1e-3f, 0.37f, 0.5f,
                                    0.5f,       0.25f,  1.0e-4f,    -2.0e-4f,   3.0e-7f,    2.0e-7f,    1.0e-7f,  4.0e-7f, 5.0e-7f,  1.0e-6f, 2.0e-6f, 1.5e-6f};
  char cfg[120];
  std::snprintf(cfg, sizeof cfg, "grid %d x %d threads, %s", grid, bs, fma ? "FMA contraction on (--fmad=true)" : "strict (--fmad=false)");
  g_recs.push_back(measure_s(name, "body", static_cast<double>(nthreads), ROOF_MIX_OPS, cfg, 256, 1ll << 26,
                             [&](long long it) {
                               return g_gt.time([&]() {
                                 if (fma) roofmix_fma::launch(out, static_cast<int>(it), k, grid, bs);
                                 else roofmix_strict::launch(out, static_cast<int>(it), k, grid, bs);
                               });
                             },
                           [&](long long it, std::string* why) {
                             CK(cudaMemcpy(hout.data(), out, hout.size() * sizeof(float), cudaMemcpyDeviceToHost));
                             const int sample[4] = {0, nthreads / 3, nthreads / 2, nthreads - 1};
                             for (int s = 0; s < 4; ++s) {
                               float h[ROOF_MIX_NOUT];
                               roofmix_strict::host(sample[s], static_cast<int>(it), k, h);  // strict host reference for both
                               const float* d = &hout[static_cast<size_t>(sample[s]) * ROOF_MIX_NOUT];
                               for (int j = 0; j < ROOF_MIX_NOUT; ++j) {
                                 const bool ok = fma ? std::fabs(static_cast<double>(d[j]) - h[j]) <= 1e-3 * std::fabs(static_cast<double>(h[j])) + 1e-12
                                                     : std::memcmp(&d[j], &h[j], sizeof(float)) == 0;
                                 if (!ok) {
                                   char m[120];
                                   std::snprintf(m, sizeof m, "thread %d out %d: device %.9g host %.9g", sample[s], j, static_cast<double>(d[j]), static_cast<double>(h[j]));
                                   *why = m;
                                   return false;
                                 }
                               }
                             }
                             return true;
                           }));
  CK(cudaFree(out));
}

void bench_arith() {
  // all SMs busy
  bench_chain<OpAdd>("arith.add.thr", kThr, 0.75, 0.5, 0, 0);
  bench_chain<OpMul>("arith.mul.thr", kThr, 1.25, 0.8, 0, 0);
  bench_chain<OpDiv>("arith.div.thr", kThr, 3.0, 3.0, 0, 0);
  bench_chain<OpMulAdd>("arith.muladd.thr", kThr, 0.5, 1.0, 0, 0);
  bench_chain<OpFma>("arith.fma.thr", kThr, 0.5, 1.0, 0, 0);
  bench_chain<OpSqrtAdd>("arith.sqrtadd.thr", kThr, 2.0, 0, 0, 0);
  bench_chain<OpFwdRhs>("arith.fwd_rhs.thr", kThr, 1.0, 0.5, 0, 0);
  bench_chain<OpBack>("arith.back.thr", kThr, 1.0, 0.5, 1.5, 0);
  bench_chain<OpFwdFull>("arith.fwd_full.thr", kThr, 0.5, 2.0, 0.5, 1.0);
  bench_chain<OpDAdd>("arith.dadd.thr", kThr, 0.75, 0.5, 0, 0);
  bench_chain<OpDMul>("arith.dmul.thr", kThr, 1.25, 0.8, 0, 0);
  bench_chain<OpDDiv>("arith.ddiv.thr", kThr, 3.0, 3.0, 0, 0);
  bench_chain<OpDMulAdd>("arith.dmuladd.thr", kThr, 0.5, 1.0, 0, 0);
  // one lane alone: dependent-chain latency
  bench_chain<OpAdd>("arith.add.lat1", kLat1, 0.75, 0.5, 0, 0);
  bench_chain<OpMul>("arith.mul.lat1", kLat1, 1.25, 0.8, 0, 0);
  bench_chain<OpDiv>("arith.div.lat1", kLat1, 3.0, 3.0, 0, 0);
  bench_chain<OpMulAdd>("arith.muladd.lat1", kLat1, 0.5, 1.0, 0, 0);
  bench_chain<OpFma>("arith.fma.lat1", kLat1, 0.5, 1.0, 0, 0);
  bench_chain<OpSqrtAdd>("arith.sqrtadd.lat1", kLat1, 2.0, 0, 0, 0);
  bench_chain<OpFwdRhs>("arith.fwd_rhs.lat1", kLat1, 1.0, 0.5, 0, 0);
  bench_chain<OpBack>("arith.back.lat1", kLat1, 1.0, 0.5, 1.5, 0);
  bench_chain<OpFwdFull>("arith.fwd_full.lat1", kLat1, 0.5, 2.0, 0.5, 1.0);
  bench_chain<OpFwdRhsFma>("arith.fwd_rhs_fma.lat1", kLat1, 1.0, 0.5, 0, 0);
  bench_chain<OpBackFma>("arith.back_fma.lat1", kLat1, 1.0, 0.5, 1.5, 0);
  bench_chain<OpBackFmaRecip>("arith.back_fma_recip.lat1", kLat1, 1.0, 0.5, 1.5, 1.0 / 1.5);
  // one warp alone (the 32 frequency chains of a point run as one warp)
  bench_chain<OpAdd>("arith.add.warp1", kWarp1, 0.75, 0.5, 0, 0);
  bench_chain<OpFwdRhs>("arith.fwd_rhs.warp1", kWarp1, 1.0, 0.5, 0, 0);
  bench_chain<OpBack>("arith.back.warp1", kWarp1, 1.0, 0.5, 1.5, 0);
  // library functions
  bench_fn<FnBase>("fn.base.thr", 0.5, 10, 1.0);
  bench_fn<FnExp>("fn.exp.thr", -10, 3, 0);
  bench_fn<FnLog>("fn.log.thr", 0.01, 100, 0);
  bench_fn<FnLog10>("fn.log10.thr", 0.01, 100, 0);
  bench_fn<FnPow>("fn.pow.thr", 0.01, 10, 1.7);
  bench_fn<FnSinh>("fn.sinh.thr", 0.01, 6, 0);
  bench_fn<FnCosh>("fn.cosh.thr", 0.01, 6, 0);
  bench_fn<FnTanh>("fn.tanh.thr", 0.01, 6, 0);
  bench_fn<FnSin>("fn.sin.thr", 0.01, 3.1, 0);
  bench_fn<FnCos>("fn.cos.thr", -1.5, 1.5, 0);
  bench_fn<FnAtan2>("fn.atan2.thr", 0.01, 10, 1.0);
  bench_fn<FnSqrt>("fn.sqrt.thr", 0.01, 100, 0);
  bench_fn<FnDivI>("fn.div.thr", 0.5, 10, 1.0);
  bench_fn<FnDBase>("fn.dbase.thr", 0.5, 10, 1.0);
  bench_fn<FnDExp>("fn.dexp.thr", -10, 3, 0);
  bench_fn<FnDLog>("fn.dlog.thr", 0.01, 100, 0);
  bench_fn<FnDPow>("fn.dpow.thr", 0.01, 10, 1.7);
  bench_fn<FnDSinh>("fn.dsinh.thr", 0.01, 6, 0);
  bench_fn<FnDTanh>("fn.dtanh.thr", 0.01, 6, 0);
  bench_mix("mix.transport_bin.strict.thr", false);
  bench_mix("mix.transport_bin.fma.thr", true);
  // self-test: dead work must be flagged by the tool's own checks
  bench_chain<OpAdd>("selftest.dead_work", kThr, 0.75, 0.5, 0, 0, true);
}

// ------------------------------------------------------------------------------------------------ width scaling
// Measures coalesced read+write DRAM update and strict transport arithmetic mix across a portable grid-width
// sweep (1 CTA up to 4*SMs CTAs, 4*warp threads/CTA). Used by topt.py to fit and validate held-out width
// efficiency for the reachability-certified architectural bound (L, U) (ADR-0004 §1).
void bench_width() {
  const int bs = 4 * g_dev.warp;
  const int S = g_dev.sms;
  struct WCfg { const char* tag; int grid; };
  const WCfg wcfgs[] = {
      {"w1", 1},
      {"w2", 2},
      {"w4", 4},
      {"q1", std::max(1, S / 4)},
      {"q2", std::max(1, S / 2)},
      {"q3", std::max(1, (3 * S) / 4)},
      {"s1", S},
      {"s2", 2 * S},
      {"s4", 4 * S},
  };
  const float kmix[ROOF_MIX_NCONST] = {0.8660254f, 0.5f,   0.9396926f, 0.3420201f, 0.7660444f, 0.6427876f, 1.25e-3f, 2.5e-4f, -1.5e-4f, 1.1e-3f, 0.37f, 0.5f,
                                       0.5f,       0.25f,  1.0e-4f,    -2.0e-4f,   3.0e-7f,    2.0e-7f,    1.0e-7f,  4.0e-7f, 5.0e-7f,  1.0e-6f, 2.0e-6f, 1.5e-6f};
  // 1. Strict transport mix across widths
  for (const WCfg& wc : wcfgs) {
    const std::string name = std::string("width.mix_strict.") + wc.tag;
    if (!selected(name)) continue;
    const int grid = wc.grid;
    const int nthreads = grid * bs;
    float* out = nullptr;
    CK(cudaMalloc(&out, static_cast<size_t>(nthreads) * ROOF_MIX_NOUT * sizeof(float)));
    std::vector<float> hout(static_cast<size_t>(nthreads) * ROOF_MIX_NOUT);
    char cfg[160];
    std::snprintf(cfg, sizeof cfg, "grid %d x %d threads, width_ctas=%d, strict (--fmad=false)", grid, bs, grid);
    g_recs.push_back(measure_s(name, "body", static_cast<double>(nthreads), ROOF_MIX_OPS, cfg, 256, 1ll << 26,
                               [&](long long it) {
                                 return g_gt.time([&]() { roofmix_strict::launch(out, static_cast<int>(it), kmix, grid, bs); });
                               },
                             [&](long long it, std::string* why) {
                               CK(cudaMemcpy(hout.data(), out, hout.size() * sizeof(float), cudaMemcpyDeviceToHost));
                               const int sample[4] = {0, nthreads / 3, nthreads / 2, nthreads - 1};
                               for (int s = 0; s < 4; ++s) {
                                 float h[ROOF_MIX_NOUT];
                                 roofmix_strict::host(sample[s], static_cast<int>(it), kmix, h);
                                 const float* d = &hout[static_cast<size_t>(sample[s]) * ROOF_MIX_NOUT];
                                 for (int j = 0; j < ROOF_MIX_NOUT; ++j) {
                                   if (std::memcmp(&d[j], &h[j], sizeof(float)) != 0) {
                                     char m[120];
                                     std::snprintf(m, sizeof m, "thread %d out %d: device %.9g host %.9g", sample[s], j, static_cast<double>(d[j]), static_cast<double>(h[j]));
                                     *why = m;
                                     return false;
                                   }
                                 }
                               }
                               return true;
                             }));
    CK(cudaFree(out));
  }
  // 2. Coalesced in-place read+write DRAM update across widths (array >= max(64 MiB, 4*L2) so every pass hits DRAM)
  bool any_mem = false;
  for (const WCfg& wc : wcfgs)
    if (selected(std::string("width.mem_update.") + wc.tag)) any_mem = true;
  if (any_mem) {
    const uint64_t l2 = g_dev.p.l2CacheSize > 0 ? static_cast<uint64_t>(g_dev.p.l2CacheSize) : 0ull;
    const uint64_t target_bytes = std::min<uint64_t>(std::max<uint64_t>(64ull << 20, 4ull * l2), g_dev.free_b / 4);
    const uint64_t max_words = target_bytes / 4;
    const int max_grid = 4 * S;
    uint32_t *a = nullptr, *out = nullptr;
    CK(cudaMalloc(&a, max_words * 4));
    CK(cudaMalloc(&out, static_cast<size_t>(max_grid) * bs * 4));
    std::vector<uint32_t> hout(static_cast<size_t>(max_grid) * bs);
    for (const WCfg& wc : wcfgs) {
      const std::string name = std::string("width.mem_update.") + wc.tag;
      if (!selected(name)) continue;
      const int grid = wc.grid;
      const uint64_t unit = 4ull * bs;
      const uint32_t chunk = static_cast<uint32_t>(max_words / grid / unit * unit);
      if (chunk == 0) {
        std::fprintf(stderr, "roofbench: not enough device memory for width.mem_update\n");
        std::exit(3);
      }
      const uint64_t nw = static_cast<uint64_t>(chunk) * grid;
      k_fill<<<grid, bs>>>(a, chunk);
      CK(cudaDeviceSynchronize());
      const uint32_t s0 = sum_first(nw), n32 = static_cast<uint32_t>(nw);
      uint32_t done = 0;
      char cfg[160];
      std::snprintf(cfg, sizeof cfg, "grid %d x %d threads, width_ctas=%d, array %.1f MiB, read + write counted", grid, bs, grid, nw * 4.0 / (1 << 20));
      g_recs.push_back(measure_s(name, "byte", nw * 4.0 * 2.0, "", cfg, 1, 4096,
                                 [&](long long p) {
                                   const double dt = g_gt.time([&]() { k_update<<<grid, bs>>>(a, chunk, static_cast<int>(p)); });
                                   done += static_cast<uint32_t>(p);
                                   return dt;
                                 },
                               [&](long long, std::string* why) {
                                 k_read<<<grid, bs>>>(a, chunk, 1, out);
                                 CK(cudaDeviceSynchronize());
                                 const size_t nt = static_cast<size_t>(grid) * bs;
                                 CK(cudaMemcpy(hout.data(), out, nt * 4, cudaMemcpyDeviceToHost));
                                 uint32_t s = 0;
                                 for (size_t i = 0; i < nt; ++i) s += hout[i];
                                 const uint32_t want = s0 + n32 * done;
                                 if (s == want) return true;
                                 char m[96];
                                 std::snprintf(m, sizeof m, "checksum %08x != %08x", s, want);
                                 *why = m;
                                 return false;
                               }));
    }
    CK(cudaFree(a));
    CK(cudaFree(out));
  }
}

// ------------------------------------------------------------------------------------------------ dependency
constexpr unsigned kLcgA = 1664525u, kLcgC = 1013904223u;
constexpr unsigned kSpinLimit = 1u << 28;
constexpr unsigned kPoison = 0xFFFFFFFFu;

__global__ void k_step(unsigned* acc) {
  if (blockIdx.x == 0 && threadIdx.x == 0) acc[0] = acc[0] * kLcgA + kLcgC;
}

// On-device hand-off: G resident blocks pass a token round robin; hop k is done by block k % G, which
// waits until the token says k, applies one dependent update to `acc` (written by the previous hop on
// another block) and publishes k+1. The final acc equals LCG^hops(seed) only if every hop saw its
// predecessor's write. mode 0: volatile stores, no fence (not a defined ordering; reported only)
//                       mode 1: store acc, __threadfence(), store token (release); volatile polling
//                       mode 2: one 64-bit word (hop<<32 | acc) published by atomicExch; volatile polling
//                       mode 3: acc store, __threadfence(), token published by atomicAdd
__global__ void k_relay(unsigned* token, unsigned* acc, unsigned long long* word, unsigned hops, int mode, int barriers, unsigned* fail) {
  const unsigned G = gridDim.x, me = blockIdx.x;
  __shared__ unsigned sh_a;
  __shared__ int sh_dead;
  if (threadIdx.x == 0) sh_dead = 0;
  __syncthreads();
  for (unsigned k = me; k < hops; k += G) {
    if (threadIdx.x == 0) {
      unsigned spins = 0, a = 0;
      if (mode == 2) {
        unsigned long long w;
        while (static_cast<unsigned>((w = *static_cast<volatile unsigned long long*>(word)) >> 32) != k) {
          if (static_cast<unsigned>(w >> 32) == kPoison || ++spins > kSpinLimit) { sh_dead = 1; break; }
        }
        a = static_cast<unsigned>(w);
      } else {
        unsigned tk;
        while ((tk = *static_cast<volatile unsigned*>(token)) != k) {
          if (tk == kPoison || ++spins > kSpinLimit) { sh_dead = 1; break; }
        }
        a = *static_cast<volatile unsigned*>(acc);
      }
      sh_a = a;
    }
    if (barriers) __syncthreads();
    if (barriers) __syncthreads();  // the task's lanes would work between these two barriers
    if (threadIdx.x == 0) {
      if (sh_dead) {
        *static_cast<volatile unsigned*>(fail) = 1u;
        *static_cast<volatile unsigned*>(token) = kPoison;
        atomicExch(word, static_cast<unsigned long long>(kPoison) << 32);
      } else {
        const unsigned a = sh_a * kLcgA + kLcgC;
        if (mode == 0) {
          *static_cast<volatile unsigned*>(acc) = a;
          *static_cast<volatile unsigned*>(token) = k + 1u;
        } else if (mode == 1) {
          *static_cast<volatile unsigned*>(acc) = a;
          __threadfence();
          *static_cast<volatile unsigned*>(token) = k + 1u;
        } else if (mode == 2) {
          atomicExch(word, (static_cast<unsigned long long>(k + 1u) << 32) | a);
        } else {
          *static_cast<volatile unsigned*>(acc) = a;
          __threadfence();
          atomicAdd(token, 1u);
        }
      }
    }
    if (barriers) __syncthreads();
    if (sh_dead) return;
  }
}

// Cooperative barrier over the whole grid: every block's leader adds 1 to a counter and waits until all G
// blocks of the level have arrived; at level l block l % G applies the dependent update before arriving.
__global__ void k_gridbar(unsigned* count, unsigned* acc, unsigned levels, unsigned* fail) {
  const unsigned G = gridDim.x;
  __shared__ int sh_dead;
  if (threadIdx.x == 0) sh_dead = 0;
  __syncthreads();
  for (unsigned l = 0; l < levels; ++l) {
    if (threadIdx.x == 0) {
      if (blockIdx.x == l % G) {
        const unsigned a = *static_cast<volatile unsigned*>(acc) * kLcgA + kLcgC;
        *static_cast<volatile unsigned*>(acc) = a;
        __threadfence();
      }
      atomicAdd(count, 1u);
      const unsigned want = G * (l + 1u);
      unsigned spins = 0, c;
      while ((c = *static_cast<volatile unsigned*>(count)) < want) {
        if (++spins > kSpinLimit) {
          sh_dead = 1;
          *static_cast<volatile unsigned*>(fail) = 1u;
          atomicExch(count, 0xF0000000u);
          break;
        }
      }
      if (c >= 0xF0000000u) sh_dead = 1;
    }
    __syncthreads();
    if (sh_dead) return;
  }
}
// block-local barrier cost
__global__ void k_syncthreads(unsigned* out, int iters) {
  __shared__ unsigned s;
  if (threadIdx.x == 0) s = 0;
  __syncthreads();
  for (int i = 0; i < iters; ++i) {
    if (threadIdx.x == static_cast<unsigned>(i) % blockDim.x) s = s * kLcgA + kLcgC;
    __syncthreads();
  }
  if (threadIdx.x == 0) out[blockIdx.x] = s;
}

// Dependent data round trip of one lane: a value is stored and loaded back before the next step
// (volatile: the compiler must not forward the store). where 0: shared memory, 1: global memory.
__global__ void k_roundtrip(float* out, float* g, int iters, float c0, int where) {
  extern __shared__ float sh[];
  volatile float* const m = where ? g + 64 * blockIdx.x : sh;
  float x = 1.0f;
  for (int i = 0; i < iters; ++i) {
    m[i & 63] = x;
    x = m[i & 63] + c0;
  }
  out[blockIdx.x] = x;
}

unsigned lcg_pow(unsigned seed, long long n) {
  unsigned a = seed;
  for (long long i = 0; i < n; ++i) a = a * kLcgA + kLcgC;
  return a;
}

void warmup_clocks(double seconds) {
  float* w = nullptr;
  const int wgrid = g_dev.sms * std::max(1, g_dev.tpm / 256);
  CK(cudaMalloc(&w, static_cast<size_t>(wgrid) * 256 * 2 * sizeof(float)));
  const double tw = now();
  while (now() - tw < seconds) {
    k_chain<OpAdd><<<wgrid, 256>>>(w, 20000, 0.75f, 0.5f, 0.0f, 0.0f, 0);
    CK(cudaDeviceSynchronize());
  }
  CK(cudaFree(w));
}

void bench_dep() {
  unsigned* d = nullptr;  // d[0] token/count, d[1] acc, d[2] fail, d[4..5] 64-bit word, d[8..] per-block out
  const int nout = g_dev.sms * 8;
  CK(cudaMalloc(&d, (8 + static_cast<size_t>(nout)) * sizeof(unsigned)));
  std::vector<unsigned> h(8 + static_cast<size_t>(nout));
  const unsigned seed = 2463534242u;
  auto reset = [&]() {
    std::fill(h.begin(), h.end(), 0u);
    h[1] = seed;
    h[4] = seed;  // low half of the 64-bit word = acc, high half = hop 0
    CK(cudaMemcpy(d, h.data(), h.size() * sizeof(unsigned), cudaMemcpyHostToDevice));
  };
  auto fetch = [&]() { CK(cudaMemcpy(h.data(), d, h.size() * sizeof(unsigned), cudaMemcpyDeviceToHost)); };
  const int lanes = 4 * g_dev.warp;

  // (a) on-device hand-off, grid barrier, round-trip, syncthreads FIRST (while card is in steady P0 clock
  // right after bench_memory; host_launch runs last so its idle gaps cannot downclock device relays)
  struct RCfg { const char* tag; int grid, bs, mode, barriers; const char* what; };
  const int G2 = 2, GS = g_dev.sms, G2S = 2 * g_dev.sms;
  const RCfg rc[] = {
      {"relaxed.g2", G2, 1, 0, 0, "volatile stores, no fence (ordering not defined by the CUDA memory model)"},
      {"relaxed.gsm", GS, 1, 0, 0, "volatile stores, no fence (ordering not defined by the CUDA memory model)"},
      {"fence.g2", G2, 1, 1, 0, "acc store, __threadfence, token store; volatile polling"},
      {"fence.gsm", GS, 1, 1, 0, "acc store, __threadfence, token store; volatile polling"},
      {"fence.g2sm", G2S, 1, 1, 0, "acc store, __threadfence, token store; volatile polling"},
      {"atomic_word.g2", G2, 1, 2, 0, "one 64-bit word (hop, value) by atomicExch; volatile polling"},
      {"atomic_word.gsm", GS, 1, 2, 0, "one 64-bit word (hop, value) by atomicExch; volatile polling"},
      {"atomic_word.g2sm", G2S, 1, 2, 0, "one 64-bit word (hop, value) by atomicExch; volatile polling"},
      {"fence_atomic.gsm", GS, 1, 3, 0, "acc store, __threadfence, token by atomicAdd; volatile polling"},
      {"task_fence.gsm", GS, lanes, 1, 1, "as fence, leader of a block of lanes, three __syncthreads per hop"},
      {"task_atomic_word.gsm", GS, lanes, 2, 1, "as atomic_word, leader of a block of lanes, three __syncthreads per hop"},
  };
  for (const RCfg& c : rc) {
    const std::string name = std::string("dep.relay.") + c.tag;
    if (!selected(name)) continue;
    char cfg[200];
    std::snprintf(cfg, sizeof cfg, "%d resident blocks x %d threads; %s", c.grid, c.bs, c.what);
    g_recs.push_back(measure_s(name, "hop", 1.0, "", cfg, 1024, 1 << 26,
                               [&](long long n) {
                                 reset();
                                 return g_gt.time([&]() {
                                   k_relay<<<c.grid, c.bs>>>(d, d + 1, reinterpret_cast<unsigned long long*>(d + 4), static_cast<unsigned>(n), c.mode, c.barriers, d + 2);
                                 });
                               },
                             [&](long long n, std::string* why) {
                               fetch();
                               const unsigned got = c.mode == 2 ? h[4] : h[1];
                               if (h[2] == 0 && got == lcg_pow(seed, n)) return true;
                               *why = h[2] ? "spin limit reached" : "dependent update chain broken";
                               return false;
                             }));
  }
  // (b) cooperative grid barrier
  struct BCfg { const char* tag; int grid, bs; };
  const BCfg bc[] = {{"gsm.lead", GS, 1}, {"gsm.lanes", GS, lanes}, {"g2sm.lanes", G2S, lanes}};
  for (const BCfg& c : bc) {
    const std::string name = std::string("dep.grid_barrier.") + c.tag;
    if (!selected(name)) continue;
    char cfg[160];
    std::snprintf(cfg, sizeof cfg, "%d resident blocks x %d threads; atomic arrival counter, volatile polling, one __syncthreads per level", c.grid, c.bs);
    g_recs.push_back(measure_s(name, "hop", 1.0, "", cfg, 1024, (0xE0000000u / static_cast<unsigned>(c.grid)) / 2,
                               [&](long long n) {
                                 reset();
                                 return g_gt.time([&]() { k_gridbar<<<c.grid, c.bs>>>(d, d + 1, static_cast<unsigned>(n), d + 2); });
                               },
                             [&](long long n, std::string* why) {
                               fetch();
                               if (h[2] == 0 && h[1] == lcg_pow(seed, n) && h[0] == static_cast<unsigned>(c.grid) * static_cast<unsigned>(n)) return true;
                               *why = h[2] ? "spin limit reached" : "barrier order or arrival count wrong";
                               return false;
                             }));
  }
  // (c) dependent data round trip through shared and through global memory, one lane alone
  for (int where = 0; where <= 1; ++where) {
    const std::string name = where ? "dep.roundtrip_global.lat1" : "dep.roundtrip_shared.lat1";
    if (!selected(name)) continue;
    float* g = nullptr;
    CK(cudaMalloc(&g, 256 * sizeof(float)));
    g_recs.push_back(measure_s(name, "body", 1.0, "add:1,roundtrip:1", "1 block x 1 thread; volatile store, load of the same word, add", 1024, 1 << 24,
                               [&](long long n) {
                                 return g_gt.time([&]() { k_roundtrip<<<1, 1, 64 * sizeof(float)>>>(g + 128, g, static_cast<int>(n), 0.5f, where); });
                               },
                             [&](long long n, std::string* why) {
                               float got = 0, x = 1.0f;
                               CK(cudaMemcpy(&got, g + 128, sizeof got, cudaMemcpyDeviceToHost));
                               volatile float c = 0.5f;
                               for (long long i = 0; i < n; ++i) x = x + c;
                               if (std::memcmp(&got, &x, sizeof x) == 0) return true;
                               *why = "round-trip chain value differs";
                               return false;
                             }));
    CK(cudaFree(g));
  }
  // (d) block-local barrier
  for (int busy = 0; busy <= 1; ++busy) {
    const std::string name = busy ? "dep.syncthreads.all_sms" : "dep.syncthreads.alone";
    if (!selected(name)) continue;
    const int grid = busy ? g_dev.sms * std::max(1, g_dev.tpm / lanes) : 1;
    char cfg[120];
    std::snprintf(cfg, sizeof cfg, "grid %d x %d threads", grid, lanes);
    g_recs.push_back(measure_s(name, "barrier", busy ? static_cast<double>(grid) : 1.0, "", cfg, 1024, 1 << 28,
                               [&](long long n) {
                                 return g_gt.time([&]() { k_syncthreads<<<grid, lanes>>>(d + 8, static_cast<int>(n)); });
                               },
                             [&](long long n, std::string* why) {
                               fetch();
                               const unsigned want = lcg_pow(0u, n);
                               for (int b = 0; b < std::min(grid, nout); ++b)
                                 if (h[8 + static_cast<size_t>(b)] != want) {
                                   *why = "barrier-ordered update chain broken";
                                   return false;
                                 }
                               return true;
                             }));
  }
  // (e) host launch + sync per dependent group, and launches in stream order with one sync at the end
  struct LCfg { const char* tag; int grid, bs; };
  const LCfg lc[2] = {{"1x1", 1, 1}, {"level", g_dev.sms, lanes}};
  for (const LCfg& c : lc) {
    for (int sync = 1; sync >= 0; --sync) {
      const std::string name = std::string(sync ? "dep.host_launch_sync." : "dep.host_launch_nosync.") + c.tag;
      if (!selected(name)) continue;
      char cfg[120];
      std::snprintf(cfg, sizeof cfg, "grid %d x %d threads per launch, %s", c.grid, c.bs, sync ? "cudaDeviceSynchronize after each launch" : "one synchronize at the end");
      g_recs.push_back(measure(name, "hop", 1.0, "", cfg, 64, 1 << 22,
                               [&](long long n) {
                                 reset();
                                 for (long long i = 0; i < n; ++i) {
                                   k_step<<<c.grid, c.bs>>>(d + 1);
                                   if (sync) CK(cudaDeviceSynchronize());
                                 }
                                 CK(cudaDeviceSynchronize());
                               },
                               [&](long long n, std::string* why) {
                                 fetch();
                                 if (h[1] == lcg_pow(seed, n)) return true;
                                 *why = "dependent update chain broken";
                                 return false;
                               }));
    }
  }
  CK(cudaFree(d));
}

// ------------------------------------------------------------------------------------------------ transfers
void bench_xfer() {
  const size_t sizes[3] = {4096, 1u << 20, 64u << 20};
  const char* tags[3] = {"4k", "1m", "64m"};
  void* dev = nullptr;
  CK(cudaMalloc(&dev, sizes[2]));
  for (int pinned = 0; pinned <= 1; ++pinned) {
    unsigned char *src = nullptr, *dst = nullptr;
    if (pinned) {
      CK(cudaHostAlloc(reinterpret_cast<void**>(&src), sizes[2], cudaHostAllocDefault));
      CK(cudaHostAlloc(reinterpret_cast<void**>(&dst), sizes[2], cudaHostAllocDefault));
    } else {
      // pageable host memory in its best state: aligned to the huge-page size and advised to use huge pages
      // (page placement of a plain malloc changes the copy rate by up to 20 % from process to process)
      const size_t huge = size_t(2) << 20;
      src = static_cast<unsigned char*>(std::aligned_alloc(huge, sizes[2]));
      dst = static_cast<unsigned char*>(std::aligned_alloc(huge, sizes[2]));
      if (!src || !dst) {
        std::fprintf(stderr, "roofbench: host allocation failed\n");
        std::exit(2);
      }
#if defined(__linux__)
      madvise(src, sizes[2], MADV_HUGEPAGE);
      madvise(dst, sizes[2], MADV_HUGEPAGE);
#endif
    }
    uint32_t s = 12345u;
    for (size_t i = 0; i < sizes[2]; ++i) {
      s = s * kLcgA + kLcgC;
      src[i] = static_cast<unsigned char>(s >> 24);
    }
    std::memset(dst, 0, sizes[2]);
    for (int k = 0; k < 3; ++k)
      for (int dir = 0; dir <= 1; ++dir) {
        const std::string name = std::string("xfer.") + (dir ? "d2h." : "h2d.") + (pinned ? "pinned." : "pageable.") + tags[k];
        if (!selected(name)) continue;
        const size_t nb = sizes[k];
        CK(cudaMemcpy(dev, src, nb, cudaMemcpyHostToDevice));
        g_recs.push_back(measure(name, "byte", static_cast<double>(nb), "", std::string("blocking cudaMemcpy, ") + std::to_string(nb) + " B per call" + (pinned ? "" : ", huge-page aligned"), 1, 1 << 22,
                                 [&](long long n) {
                                   for (long long i = 0; i < n; ++i) {
                                     if (dir) CK(cudaMemcpy(dst, dev, nb, cudaMemcpyDeviceToHost));
                                     else CK(cudaMemcpy(dev, src, nb, cudaMemcpyHostToDevice));
                                   }
                                 },
                                 [&](long long, std::string* why) {
                                   CK(cudaMemcpy(dst, dev, nb, cudaMemcpyDeviceToHost));
                                   if (std::memcmp(dst, src, nb) == 0) return true;
                                   *why = "round trip differs";
                                   return false;
                                 }));
      }
    if (pinned) {
      CK(cudaFreeHost(src));
      CK(cudaFreeHost(dst));
    } else {
      std::free(src);
      std::free(dst);
    }
  }
  CK(cudaFree(dev));
}

// ------------------------------------------------------------------------------------------------ output
std::string jstr(const std::string& s) {
  std::string o = "\"";
  for (char c : s) {
    if (c == '"' || c == '\\') o += '\\';
    if (static_cast<unsigned char>(c) < 0x20) continue;
    o += c;
  }
  return o + "\"";
}
void jarr(FILE* f, const std::vector<double>& v) {
  std::fputc('[', f);
  for (size_t i = 0; i < v.size(); ++i) std::fprintf(f, "%s%.9g", i ? ", " : "", v[i]);
  std::fputc(']', f);
}

}  // namespace

int main(int argc, char** argv) {
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) {
        std::fprintf(stderr, "roofbench: %s needs a value\n", a.c_str());
        std::exit(2);
      }
      return argv[++i];
    };
    if (a == "--out") g_opt.out = next();
    else if (a == "--reps") g_opt.reps = std::atoi(next().c_str());
    else if (a == "--target-ms") g_opt.target_s = std::atof(next().c_str()) * 1e-3;
    else if (a == "--mdc") g_opt.mdc = std::atoi(next().c_str());
    else if (a == "--mem-bs") g_opt.mem_bs = std::atoi(next().c_str());
    else if (a == "--mem-mult") g_opt.mem_mult = std::atoi(next().c_str());
    else if (a == "--quick") {
      g_opt.reps = 3;
      g_opt.target_s = 0.005;
    } else if (a == "--only") {
      std::string v = next();
      size_t p = 0;
      while (p <= v.size()) {
        const size_t q = v.find(',', p);
        g_opt.only.push_back(v.substr(p, q == std::string::npos ? std::string::npos : q - p));
        if (q == std::string::npos) break;
        p = q + 1;
      }
    } else {
      std::fprintf(stderr, "usage: roofbench --out FILE [--reps N] [--target-ms T] [--only PREFIX,…] [--mdc N] [--quick]\n");
      return 2;
    }
  }
  if (g_opt.out.empty() || g_opt.reps < 1 || g_opt.mdc < 1) {
    std::fprintf(stderr, "roofbench: --out FILE is required, --reps and --mdc must be >= 1\n");
    return 2;
  }
  // S1 floor of this process: context creation, first launch (module load)
  const double t0 = now();
  CK(cudaSetDeviceFlags(cudaDeviceScheduleSpin));
  CK(cudaSetDevice(0));
  CK(cudaFree(nullptr));
  const double t_ctx = now() - t0;
  CK(cudaGetDeviceProperties(&g_dev.p, 0));
  cudaDriverGetVersion(&g_dev.driver);
  cudaRuntimeGetVersion(&g_dev.runtime);
  CK(cudaMemGetInfo(&g_dev.free_b, &g_dev.total_b));
  g_dev.sms = g_dev.p.multiProcessorCount;
  g_dev.warp = g_dev.p.warpSize;
  g_dev.tpm = g_dev.p.maxThreadsPerMultiProcessor;
  unsigned* tiny = nullptr;
  const double t1 = now();
  CK(cudaMalloc(&tiny, 64));
  const double t_alloc = now() - t1;
  CK(cudaMemset(tiny, 0, 64));
  const double t2 = now();
  k_step<<<1, 1>>>(tiny);
  CK(cudaGetLastError());
  CK(cudaDeviceSynchronize());
  const double t_first = now() - t2;
  const double t3 = now();
  k_step<<<1, 1>>>(tiny);
  CK(cudaDeviceSynchronize());
  const double t_second = now() - t3;
  CK(cudaFree(tiny));
  std::fprintf(stderr, "roofbench: %s, %d SMs, context %.1f ms, first launch %.3f ms\n", g_dev.p.name, g_dev.sms, t_ctx * 1e3, t_first * 1e3);

  const bool any = g_opt.only.empty() || !(g_opt.only.size() == 1 && g_opt.only[0] == "none");
  if (any) {
    // warm-up: bring even a cold idle card to steady P0 boost clock before the first benchmark
    warmup_clocks(2.0);
    bench_memory();
    bench_dep();
    bench_arith();
    bench_width();
    bench_xfer();
  }

  FILE* f = std::fopen(g_opt.out.c_str(), "w");
  if (!f) {
    std::fprintf(stderr, "roofbench: cannot write %s\n", g_opt.out.c_str());
    return 2;
  }
  const cudaDeviceProp& p = g_dev.p;
  // nominal memory bandwidth from the device's own report: memory clock x bus width, two transfers per
  // clock (double data rate) [I: holds for DDR-signalled graphics memory; override in the model if not]
  const double nominal_bw = static_cast<double>(p.memoryClockRate) * 1e3 * p.memoryBusWidth * 2.0 / 8.0;
  std::fprintf(f, "{\n \"schema\": \"swg-roof-constants 1\",\n \"build\": %s,\n", jstr(ROOF_BUILD_INFO).c_str());
  std::fprintf(f, " \"device\": {\"name\": %s, \"arch_major\": %d, \"arch_minor\": %d, \"sms\": %d, \"warp\": %d,\n", jstr(p.name).c_str(), p.major, p.minor,
               p.multiProcessorCount, p.warpSize);
  std::fprintf(f, "  \"max_threads_per_sm\": %d, \"max_threads_per_block\": %d, \"regs_per_block\": %d, \"regs_per_sm\": %d,\n", p.maxThreadsPerMultiProcessor,
               p.maxThreadsPerBlock, p.regsPerBlock, p.regsPerMultiprocessor);
  std::fprintf(f, "  \"shared_mem_per_block\": %zu, \"shared_mem_per_block_optin\": %zu, \"shared_mem_per_sm\": %zu, \"l2_cache_bytes\": %d,\n", p.sharedMemPerBlock,
               p.sharedMemPerBlockOptin, p.sharedMemPerMultiprocessor, p.l2CacheSize);
  std::fprintf(f, "  \"total_mem_bytes\": %zu, \"free_mem_bytes_at_start\": %zu, \"clock_khz\": %d, \"memory_clock_khz\": %d, \"memory_bus_bits\": %d,\n",
               g_dev.total_b, g_dev.free_b, p.clockRate, p.memoryClockRate, p.memoryBusWidth);
  std::fprintf(f, "  \"nominal_bandwidth_bytes_per_s\": %.6g, \"driver_cuda\": %d, \"runtime_cuda\": %d},\n", nominal_bw, g_dev.driver, g_dev.runtime);
  std::fprintf(f, " \"options\": {\"reps\": %d, \"target_s\": %g, \"mdc\": %d},\n", g_opt.reps, g_opt.target_s, g_opt.mdc);
  std::fprintf(f, " \"s1\": {\"context_s\": %.9g, \"first_alloc_s\": %.9g, \"first_launch_s\": %.9g, \"second_launch_s\": %.9g},\n", t_ctx, t_alloc, t_first,
               t_second);
  std::fprintf(f, " \"memory_tuning\": [\n  %s\n ],\n", g_mem_tuning.c_str());
  std::fprintf(f, " \"results\": [\n");
  int bad = 0, mutant_caught = 0, mutants = 0;
  for (size_t i = 0; i < g_recs.size(); ++i) {
    const Rec& r = g_recs[i];
    const double w2 = 2.0 * static_cast<double>(r.n) * r.units_per_n;
    const double best = vmin(r.t2) / w2, med = vmed(r.t2) / w2;
    const double diff = (vmin(r.t2) - vmin(r.t1)) / (static_cast<double>(r.n) * r.units_per_n);
    if (r.expect_fail) {
      ++mutants;
      if (!r.check_ok) ++mutant_caught;
    } else if (!r.check_ok) {
      ++bad;
    }
    std::fprintf(f, "  {\"name\": %s, \"unit\": %s, \"ops\": %s, \"config\": %s, \"n\": %lld, \"units_per_n\": %.9g,\n", jstr(r.name).c_str(), jstr(r.unit).c_str(),
                 jstr(r.ops).c_str(), jstr(r.config).c_str(), r.n, r.units_per_n);
    std::fprintf(f, "   \"s_per_unit_best\": %.9g, \"s_per_unit_median\": %.9g, \"s_per_unit_diff\": %.9g, \"scale_2n_over_n\": %.6g,\n", best, med, diff,
                 vmin(r.t2) / vmin(r.t1));
    std::fprintf(f, "   \"check_ok\": %s, \"expect_fail\": %s, \"check\": %s, \"note\": %s,\n   \"t_n\": ", r.check_ok ? "true" : "false",
                 r.expect_fail ? "true" : "false", jstr(r.check).c_str(), jstr(r.note).c_str());
    jarr(f, r.t1);
    std::fprintf(f, ",\n   \"t_2n\": ");
    jarr(f, r.t2);
    std::fprintf(f, "}%s\n", i + 1 < g_recs.size() ? "," : "");
  }
  std::fprintf(f, " ],\n \"failed_checks\": %d, \"selftest_mutants\": %d, \"selftest_mutants_caught\": %d\n}\n", bad, mutants, mutant_caught);
  std::fclose(f);
  std::fprintf(stderr, "roofbench: %zu results, %d failed checks, dead-work mutant %s\n", g_recs.size(), bad,
               mutants == 0 ? "not run" : (mutant_caught == mutants ? "caught" : "NOT CAUGHT"));
  return (bad == 0 && mutant_caught == mutants) ? 0 : 1;
}
