// CUDA exhaustive 2^32 unary (tanhf, expf, logf, sinf) + site-stratified recorded/stress bivariate
// math verification & genuine 1-ULP mutant tests (lane m1b-math, design §2 NUMERIC, ADR-0004 §3).
//
// Strict verification checks RAW 32-bit equality (ZERO NaN canonicalization — exact NaN payload,
// sign, and quiet-bit parity between CUDA, CPU, and host glibc 2.44).
// Fail-closed on missing/empty/truncated capture files and on any hot call site missing from ANY ONE
// deck (`--deck=<label>:<dir>` + `--require-deck-site=<label>:<fn>:0x<off>:<min>`, deck_sites.h).
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <string>
#include <thread>
#include <vector>

#include "deck_sites.h"
#include "math/frozen_tables.h"
#include "math/math.h"

namespace {

using swg_math_test::Deck;
using swg_math_test::DeckSiteCounts;
using swg_math_test::DeckSiteReq;

#define CUDA_CHECK(call)                                                                     \
  do {                                                                                       \
    cudaError_t _e = (call);                                                                 \
    if (_e != cudaSuccess) {                                                                 \
      std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,                     \
                   cudaGetErrorString(_e));                                                  \
      std::exit(2);                                                                          \
    }                                                                                        \
  } while (0)

struct ArgRecF32 {
  uint32_t site_off;
  uint32_t a_bits;
  uint32_t b_bits;
  uint32_t r_bits;
};

enum class Mutant : int {
  None = 0,
  Table1Ulp = 1,
  NanToZero = 2,
  NegZeroFlip = 3,
};

enum class UnaryOp : int {
  Tanhf = 0,
  Expf = 1,
  Logf = 2,
  Sinf = 3,
};

inline uint32_t f2u(float x) {
  uint32_t u = 0;
  std::memcpy(&u, &x, 4);
  return u;
}

inline float u2f(uint32_t u) {
  float x = 0.0f;
  std::memcpy(&x, &u, 4);
  return x;
}

inline bool is_nan_u32(uint32_t u) { return (u & 0x7fffffffu) > 0x7f800000u; }
inline bool is_finite_u32(uint32_t u) { return (u & 0x7f800000u) != 0x7f800000u; }

// Monotonic IEEE-754 binary32 ULP distance across signed zero (fixes -minsub vs -0.0f = 1 ULP).
inline uint32_t ulp_dist_f32(uint32_t a, uint32_t b) {
  if (a == b) return 0u;
  auto ordered = [](uint32_t u) -> uint32_t {
    const uint32_t mag = u & 0x7fffffffu;
    return (u & 0x80000000u) ? (0x80000000u - mag) : (0x80000000u + mag);
  };
  const uint32_t oa = ordered(a);
  const uint32_t ob = ordered(b);
  return oa > ob ? (oa - ob) : (ob - oa);
}

__device__ inline uint32_t apply_mutant_dev(uint32_t /*in_u*/, uint32_t got_u, int mutant) {
  if (mutant == 0 || mutant == 1) return got_u;
  if (mutant == 2) {
    if ((got_u & 0x7fffffffu) > 0x7f800000u) return 0x00000000u;
  } else if (mutant == 3) {
    if (got_u == 0x80000000u) return 0x00000000u;
  }
  return got_u;
}

__global__ void eval_unary_chunk_kernel(uint32_t base_u,
                                        uint32_t count,
                                        int op,
                                        int mutant,
                                        uint32_t* out_strict,
                                        uint32_t* out_prod) {
  const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= count) return;
  const uint32_t u = base_u + idx;
  const float x = __uint_as_float(u);
  float rs = 0.0f, rp = 0.0f;
  if (op == 0) {
    rs = swg::math::strict::tanhf(x);
    rp = swg::math::prod::tanhf(x);
  } else if (op == 1) {
    rs = swg::math::strict::expf(x);
    rp = swg::math::prod::expf(x);
  } else if (op == 2) {
    rs = swg::math::strict::logf(x);
    rp = swg::math::prod::logf(x);
  } else {
    rs = swg::math::strict::sinf(x);
    rp = swg::math::prod::sinf(x);
  }
  out_strict[idx] = apply_mutant_dev(u, __float_as_uint(rs), mutant);
  out_prod[idx] = __float_as_uint(rp);
}

__global__ void eval_unary_list_kernel(const uint32_t* in_a,
                                       uint32_t count,
                                       int op,
                                       int mutant,
                                       uint32_t* out_strict,
                                       uint32_t* out_prod) {
  const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= count) return;
  const uint32_t u = in_a[idx];
  const float x = __uint_as_float(u);
  float rs = 0.0f, rp = 0.0f;
  if (op == 0) {
    rs = swg::math::strict::tanhf(x);
    rp = swg::math::prod::tanhf(x);
  } else if (op == 1) {
    rs = swg::math::strict::expf(x);
    rp = swg::math::prod::expf(x);
  } else if (op == 2) {
    rs = swg::math::strict::logf(x);
    rp = swg::math::prod::logf(x);
  } else {
    rs = swg::math::strict::sinf(x);
    rp = swg::math::prod::sinf(x);
  }
  out_strict[idx] = apply_mutant_dev(u, __float_as_uint(rs), mutant);
  out_prod[idx] = __float_as_uint(rp);
}

__global__ void eval_powf_list_kernel(const uint32_t* in_a,
                                      const uint32_t* in_b,
                                      uint32_t count,
                                      int mutant,
                                      uint32_t* out_strict,
                                      uint32_t* out_prod) {
  const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= count) return;
  const uint32_t ua = in_a[idx];
  const uint32_t ub = in_b[idx];
  const float x = __uint_as_float(ua);
  const float y = __uint_as_float(ub);
  // Genuine 1 binary64 ULP perturbation (1ULL, NOT bit 29!)
  const float rs = (mutant == 1) ? swg::math::strict::powf_impl<1ULL>(x, y)
                                 : swg::math::strict::powf(x, y);
  const float rp = swg::math::prod::powf(x, y);
  out_strict[idx] = apply_mutant_dev(ua, __float_as_uint(rs), mutant);
  out_prod[idx] = __float_as_uint(rp);
}

__global__ void eval_powi_list_kernel(const uint32_t* in_a,
                                      const int* in_n,
                                      uint32_t count,
                                      uint32_t* out_strict) {
  const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= count) return;
  out_strict[idx] = __float_as_uint(swg::math::strict::powi(__uint_as_float(in_a[idx]), in_n[idx]));
}

__global__ void read_frozen_table_kernel(const float* d_tbl, uint32_t n, uint32_t* d_out) {
  const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < n) d_out[idx] = __float_as_uint(d_tbl[idx]);
}

inline uint64_t mix64(uint64_t z) {
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

struct CmpStats {
  uint64_t total = 0;
  uint64_t exact_mismatches = 0;
  uint64_t nan_vs_num = 0;
  uint64_t signed_zero_mismatch = 0;
  uint64_t nan_payload_diff = 0;
  uint32_t max_ulp = 0;
  double max_rel_err = 0.0;
  double max_abs_err = 0.0;
  uint64_t hash_ref = 0ULL;  // raw 32-bit hash (ZERO NaN canonicalization)
  uint64_t hash_got = 0ULL;  // raw 32-bit hash (ZERO NaN canonicalization)
  uint32_t first_bad_in = 0;
  uint32_t first_bad_ref = 0;
  uint32_t first_bad_got = 0;
};

inline void accum_cmp(CmpStats& st, uint32_t in_bits, uint32_t ref_u, uint32_t got_u) {
  ++st.total;
  // Raw 32-bit hashing: ZERO NaN canonicalization.
  st.hash_ref += mix64((static_cast<uint64_t>(in_bits) << 32) | ref_u);
  st.hash_got += mix64((static_cast<uint64_t>(in_bits) << 32) | got_u);

  const bool rn = is_nan_u32(ref_u);
  const bool gn = is_nan_u32(got_u);
  if (rn || gn) {
    if (rn != gn) {
      if (st.nan_vs_num == 0 && st.exact_mismatches == 0 && st.nan_payload_diff == 0) {
        st.first_bad_in = in_bits;
        st.first_bad_ref = ref_u;
        st.first_bad_got = got_u;
      }
      ++st.nan_vs_num;
    } else if (ref_u != got_u) {
      if (st.nan_vs_num == 0 && st.exact_mismatches == 0 && st.nan_payload_diff == 0) {
        st.first_bad_in = in_bits;
        st.first_bad_ref = ref_u;
        st.first_bad_got = got_u;
      }
      ++st.nan_payload_diff;
    }
    return;
  }

  if (ref_u != got_u) {
    if (st.exact_mismatches == 0 && st.nan_vs_num == 0 && st.nan_payload_diff == 0) {
      st.first_bad_in = in_bits;
      st.first_bad_ref = ref_u;
      st.first_bad_got = got_u;
    }
    ++st.exact_mismatches;
    if ((ref_u & 0x7fffffffu) == 0u && (got_u & 0x7fffffffu) == 0u) {
      ++st.signed_zero_mismatch;
    }
    const uint32_t d = ulp_dist_f32(ref_u, got_u);
    if (d > st.max_ulp) st.max_ulp = d;
    if (is_finite_u32(ref_u) && is_finite_u32(got_u)) {
      double dr = static_cast<double>(u2f(ref_u));
      double dg = static_cast<double>(u2f(got_u));
      double ae = std::fabs(dg - dr);
      if (ae > st.max_abs_err) st.max_abs_err = ae;
      if (dr != 0.0) {
        double re = ae / std::fabs(dr);
        if (re > st.max_rel_err) st.max_rel_err = re;
      }
    }
  }
}

void merge_stats(CmpStats& dst, const CmpStats& p) {
  if (dst.exact_mismatches == 0 && dst.nan_vs_num == 0 && dst.nan_payload_diff == 0 &&
      (p.exact_mismatches > 0 || p.nan_vs_num > 0 || p.nan_payload_diff > 0)) {
    dst.first_bad_in = p.first_bad_in;
    dst.first_bad_ref = p.first_bad_ref;
    dst.first_bad_got = p.first_bad_got;
  }
  dst.total += p.total;
  dst.exact_mismatches += p.exact_mismatches;
  dst.nan_vs_num += p.nan_vs_num;
  dst.signed_zero_mismatch += p.signed_zero_mismatch;
  dst.nan_payload_diff += p.nan_payload_diff;
  if (p.max_ulp > dst.max_ulp) dst.max_ulp = p.max_ulp;
  if (p.max_rel_err > dst.max_rel_err) dst.max_rel_err = p.max_rel_err;
  if (p.max_abs_err > dst.max_abs_err) dst.max_abs_err = p.max_abs_err;
  dst.hash_ref += p.hash_ref;
  dst.hash_got += p.hash_got;
}

bool read_recorded_f32_strict(const std::string& path, std::vector<ArgRecF32>& out) {
  std::ifstream ifs(path, std::ios::binary | std::ios::ate);
  if (!ifs) {
    std::fprintf(stderr, "ERROR: missing or unreadable capture file: %s\n", path.c_str());
    return false;
  }
  const std::streamoff sz = ifs.tellg();
  if (sz <= 0 || (static_cast<uint64_t>(sz) % sizeof(ArgRecF32)) != 0u) {
    std::fprintf(stderr, "ERROR: invalid or empty capture file %s (bytes=%lld)\n",
                 path.c_str(), static_cast<long long>(sz));
    return false;
  }
  ifs.seekg(0, std::ios::beg);
  const size_t n = static_cast<size_t>(sz) / sizeof(ArgRecF32);
  const size_t prev = out.size();
  out.resize(prev + n);
  if (!ifs.read(reinterpret_cast<char*>(out.data() + prev), sz)) {
    std::fprintf(stderr, "ERROR: short read on capture file: %s\n", path.c_str());
    return false;
  }
  return true;
}

template <typename HostRefFn>
std::pair<CmpStats, CmpStats> run_unary_gpu_exhaustive(UnaryOp op,
                                                       HostRefFn host_ref,
                                                       int n_threads,
                                                       bool quick,
                                                       Mutant mutant) {
  if (quick) {
    std::vector<uint32_t> inputs = {
      0x00000000u, 0x80000000u, 0x00000001u, 0x80000001u, 0x007fffffu, 0x807fffffu,
      0x00800000u, 0x80800000u, 0x33000000u, 0xb3000000u, 0x39000000u, 0xb9000000u,
      0x3f800000u, 0xbf800000u, 0x3fc00000u, 0x41102cb3u, 0xc1102cb3u, 0x42b17217u,
      0x42b17218u, 0xc2ce8ecfu, 0xc2ce8ed0u, 0xc2cff1b4u, 0xc2cff1b5u, 0x42f00000u,
      0xc2f00000u, 0x4b000000u, 0x7f7fffffu, 0xff7fffffu, 0x7f800000u, 0xff800000u,
      0x7fc00000u, 0xffc00000u, 0x7fc12345u, 0xffc12345u, 0x7f800001u, 0x7f812345u,
      0xff812345u, 0x7fffffffu, 0xffffffffu,
    };
    const uint32_t n_stride = 1u << 20;
    inputs.reserve(inputs.size() + n_stride);
    for (uint32_t k = 0; k < n_stride; ++k) inputs.push_back(k << 12);
    const uint32_t n = static_cast<uint32_t>(inputs.size());

    uint32_t *d_in = nullptr, *d_s = nullptr, *d_p = nullptr;
    CUDA_CHECK(cudaMalloc(&d_in, n * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_s, n * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_p, n * sizeof(uint32_t)));
    CUDA_CHECK(cudaMemcpy(d_in, inputs.data(), n * sizeof(uint32_t), cudaMemcpyHostToDevice));
    eval_unary_list_kernel<<<(n + 255u) / 256u, 256u>>>(
        d_in, n, static_cast<int>(op), static_cast<int>(mutant), d_s, d_p);
    CUDA_CHECK(cudaGetLastError());
    std::vector<uint32_t> h_s(n), h_p(n);
    CUDA_CHECK(cudaMemcpy(h_s.data(), d_s, n * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_p.data(), d_p, n * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(d_in));
    CUDA_CHECK(cudaFree(d_s));
    CUDA_CHECK(cudaFree(d_p));

    CmpStats st_s, st_p;
    for (uint32_t i = 0; i < n; ++i) {
      uint32_t ru = f2u(host_ref(u2f(inputs[i])));
      accum_cmp(st_s, inputs[i], ru, h_s[i]);
      accum_cmp(st_p, inputs[i], ru, h_p[i]);
    }
    return {st_s, st_p};
  }

  constexpr uint32_t kChunk = 1u << 24;
  constexpr uint32_t kNumChunks = 256u;

  uint32_t *d_s = nullptr, *d_p = nullptr;
  CUDA_CHECK(cudaMalloc(&d_s, kChunk * sizeof(uint32_t)));
  CUDA_CHECK(cudaMalloc(&d_p, kChunk * sizeof(uint32_t)));
  std::vector<uint32_t> h_s(kChunk), h_p(kChunk);

  CmpStats total_s, total_p;
  for (uint32_t c = 0; c < kNumChunks; ++c) {
    const uint32_t base_u = c * kChunk;
    eval_unary_chunk_kernel<<<kChunk / 256u, 256u>>>(
        base_u, kChunk, static_cast<int>(op), static_cast<int>(mutant), d_s, d_p);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpy(h_s.data(), d_s, kChunk * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_p.data(), d_p, kChunk * sizeof(uint32_t), cudaMemcpyDeviceToHost));

    std::vector<CmpStats> ps(static_cast<size_t>(n_threads));
    std::vector<CmpStats> pp(static_cast<size_t>(n_threads));
    std::vector<std::thread> ths;
    const uint32_t sub = kChunk / static_cast<uint32_t>(n_threads);
    for (int t = 0; t < n_threads; ++t) {
      uint32_t lo = static_cast<uint32_t>(t) * sub;
      uint32_t hi = (t + 1 == n_threads) ? kChunk : (lo + sub);
      ths.emplace_back([&, t, lo, hi]() {
        CmpStats ls, lp;
        for (uint32_t i = lo; i < hi; ++i) {
          uint32_t u = base_u + i;
          uint32_t ru = f2u(host_ref(u2f(u)));
          accum_cmp(ls, u, ru, h_s[i]);
          accum_cmp(lp, u, ru, h_p[i]);
        }
        ps[static_cast<size_t>(t)] = ls;
        pp[static_cast<size_t>(t)] = lp;
      });
    }
    for (auto& th : ths) th.join();
    for (int t = 0; t < n_threads; ++t) {
      merge_stats(total_s, ps[static_cast<size_t>(t)]);
      merge_stats(total_p, pp[static_cast<size_t>(t)]);
    }
  }
  CUDA_CHECK(cudaFree(d_s));
  CUDA_CHECK(cudaFree(d_p));
  return {total_s, total_p};
}

std::pair<CmpStats, CmpStats> run_recorded_unary_gpu(UnaryOp op,
                                                     const char* fn,
                                                     const std::vector<Deck>& decks,
                                                     Mutant mutant,
                                                     bool& io_ok,
                                                     DeckSiteCounts& site_counts) {
  std::vector<uint32_t> in_a, refs;
  io_ok = true;
  for (const auto& deck : decks) {
    std::vector<ArgRecF32> recs;
    if (!read_recorded_f32_strict(deck.dir + "/" + fn + ".bin", recs)) {
      io_ok = false;
      continue;
    }
    auto& deck_sites = site_counts[deck.label][fn];
    for (const auto& rec : recs) {
      ++deck_sites[rec.site_off];
      in_a.push_back(rec.a_bits);
      refs.push_back(rec.r_bits);
    }
  }
  CmpStats st_s, st_p;
  if (in_a.empty()) return {st_s, st_p};
  const uint32_t n = static_cast<uint32_t>(in_a.size());
  uint32_t *d_a = nullptr, *d_s = nullptr, *d_p = nullptr;
  CUDA_CHECK(cudaMalloc(&d_a, n * sizeof(uint32_t)));
  CUDA_CHECK(cudaMalloc(&d_s, n * sizeof(uint32_t)));
  CUDA_CHECK(cudaMalloc(&d_p, n * sizeof(uint32_t)));
  CUDA_CHECK(cudaMemcpy(d_a, in_a.data(), n * sizeof(uint32_t), cudaMemcpyHostToDevice));
  eval_unary_list_kernel<<<(n + 255u) / 256u, 256u>>>(
      d_a, n, static_cast<int>(op), static_cast<int>(mutant), d_s, d_p);
  CUDA_CHECK(cudaGetLastError());
  std::vector<uint32_t> h_s(n), h_p(n);
  CUDA_CHECK(cudaMemcpy(h_s.data(), d_s, n * sizeof(uint32_t), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(h_p.data(), d_p, n * sizeof(uint32_t), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaFree(d_a));
  CUDA_CHECK(cudaFree(d_s));
  CUDA_CHECK(cudaFree(d_p));
  for (uint32_t i = 0; i < n; ++i) {
    accum_cmp(st_s, in_a[i], refs[i], h_s[i]);
    accum_cmp(st_p, in_a[i], refs[i], h_p[i]);
  }
  return {st_s, st_p};
}

std::pair<CmpStats, CmpStats> run_powf_gpu(const std::vector<Deck>& decks,
                                           bool include_stress,
                                           Mutant mutant,
                                           bool& io_ok,
                                           DeckSiteCounts& site_counts) {
  std::vector<uint32_t> in_a, in_b, refs;
  io_ok = true;

  if (include_stress) {
    const uint32_t edge_x[] = {
      0x00000000u, 0x80000000u, 0x00000001u, 0x80000001u, 0x00000010u, 0x007fffffu,
      0x00800000u, 0x80800000u, 0x3e000000u, 0xbe000000u, 0x3f000000u, 0xbf000000u,
      0x3f7fffffu, 0x3f800000u, 0x3f800001u, 0xbf800000u, 0x40000000u, 0xc0000000u,
      0x40400000u, 0xc0400000u, 0x41200000u, 0x4f000000u, 0x7f7fffffu, 0xff7fffffu,
      0x7f800000u, 0xff800000u, 0x7fc00000u, 0xffc00000u, 0x7fc12345u, 0xffc12345u,
      0x7f800001u, 0x7f812345u, 0xff812345u, 0x7fffffffu, 0xffffffffu,
    };
    const uint32_t edge_y[] = {
      0x00000000u, 0x80000000u, 0x00000001u, 0x80000001u, 0x3e800000u, 0xbe800000u,
      0x3ec00000u, 0x3f000000u, 0xbf000000u, 0x3f19999au, 0x3f2aaaaau, 0x3f800000u,
      0xbf800000u, 0x3faaaaabu, 0x3fc00000u, 0x40000000u, 0xc0000000u, 0x40400000u,
      0xc0400000u, 0x40800000u, 0xc0800000u, 0x42fe0000u, 0xc3160000u,
      0x4affffffu, 0x4b000000u, 0x4b000001u, 0x4b000002u, 0x4b7fffffu, 0x4b800000u, 0x4b800001u,
      0xcaffffffu, 0xcb000000u, 0xcb000001u, 0xcb800000u,
      0x7f7fffffu, 0xff7fffffu, 0x7f800000u, 0xff800000u, 0x7fc00000u, 0xffc00000u,
      0x7fc12345u, 0xffc12345u, 0x7f800001u, 0x7f812345u, 0xff812345u, 0x7fffffffu, 0xffffffffu,
    };
    for (uint32_t ux : edge_x) {
      for (uint32_t uy : edge_y) {
        in_a.push_back(ux);
        in_b.push_back(uy);
        refs.push_back(f2u(std::pow(u2f(ux), u2f(uy))));
      }
    }
    // Exact 1-binary64-ULP witness for kPowfLog2c[3] (volatile prevents MPFR constant-folding):
    {
      const volatile uint32_t vwx = 0x3f4b161eu;
      const volatile uint32_t vwy = 0xba836786u;
      const uint32_t wx = vwx, wy = vwy;
      in_a.push_back(wx);
      in_b.push_back(wy);
      refs.push_back(f2u(std::pow(u2f(wx), u2f(wy))));
    }

    uint64_t rng = 0x123456789abcdef0ULL;
    auto next_u32 = [&]() -> uint32_t {
      rng ^= rng >> 12;
      rng ^= rng << 25;
      rng ^= rng >> 27;
      return static_cast<uint32_t>((rng * 2685821657736338717ULL) >> 32);
    };
    for (int i = 0; i < 200000; ++i) {
      float x = 0.0f, y = 0.0f;
      const int mode = i % 5;
      if (mode == 0) {
        uint32_t bx = 0x0da00000u + (next_u32() % (0x42480000u - 0x0da00000u));
        uint32_t by = 0x3f800000u + (next_u32() % 0x00800001u);
        x = u2f(bx);
        y = u2f(by);
      } else if (mode == 1) {
        x = u2f(next_u32() & 0x00ffffffu);
        y = 0.01f + static_cast<float>(next_u32() & 0xffffu) * (4.0f / 65536.0f);
      } else if (mode == 2) {
        x = 1.999f + static_cast<float>(next_u32() & 0xffffu) * (0.002f / 65536.0f);
        float sign = (next_u32() & 1u) ? 1.0f : -1.0f;
        y = sign * (126.0f + static_cast<float>(next_u32() & 0xffffu) * (25.0f / 65536.0f));
      } else if (mode == 3) {
        x = -u2f(0x3a000000u + (next_u32() % 0x08000000u));
        y = static_cast<float>(static_cast<int>(next_u32() % 41u) - 20);
      } else {
        x = u2f(next_u32() & 0x7f7fffffu);
        y = u2f((next_u32() & 0x42ffffffu) | ((next_u32() & 1u) << 31));
      }
      in_a.push_back(f2u(x));
      in_b.push_back(f2u(y));
      refs.push_back(f2u(std::pow(x, y)));
    }
  }

  for (const auto& deck : decks) {
    std::vector<ArgRecF32> recs;
    if (!read_recorded_f32_strict(deck.dir + "/powf.bin", recs)) {
      io_ok = false;
      continue;
    }
    auto& deck_sites = site_counts[deck.label]["powf"];
    for (const auto& rec : recs) {
      ++deck_sites[rec.site_off];
      in_a.push_back(rec.a_bits);
      in_b.push_back(rec.b_bits);
      refs.push_back(rec.r_bits);
    }
  }

  CmpStats st_s, st_p;
  if (in_a.empty()) return {st_s, st_p};
  const uint32_t n = static_cast<uint32_t>(in_a.size());
  uint32_t *d_a = nullptr, *d_b = nullptr, *d_s = nullptr, *d_p = nullptr;
  CUDA_CHECK(cudaMalloc(&d_a, n * sizeof(uint32_t)));
  CUDA_CHECK(cudaMalloc(&d_b, n * sizeof(uint32_t)));
  CUDA_CHECK(cudaMalloc(&d_s, n * sizeof(uint32_t)));
  CUDA_CHECK(cudaMalloc(&d_p, n * sizeof(uint32_t)));
  CUDA_CHECK(cudaMemcpy(d_a, in_a.data(), n * sizeof(uint32_t), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_b, in_b.data(), n * sizeof(uint32_t), cudaMemcpyHostToDevice));
  eval_powf_list_kernel<<<(n + 255u) / 256u, 256u>>>(
      d_a, d_b, n, static_cast<int>(mutant), d_s, d_p);
  CUDA_CHECK(cudaGetLastError());
  std::vector<uint32_t> h_s(n), h_p(n);
  CUDA_CHECK(cudaMemcpy(h_s.data(), d_s, n * sizeof(uint32_t), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(h_p.data(), d_p, n * sizeof(uint32_t), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaFree(d_a));
  CUDA_CHECK(cudaFree(d_b));
  CUDA_CHECK(cudaFree(d_s));
  CUDA_CHECK(cudaFree(d_p));
  for (uint32_t i = 0; i < n; ++i) {
    accum_cmp(st_s, in_a[i], refs[i], h_s[i]);
    accum_cmp(st_p, in_a[i], refs[i], h_p[i]);
  }
  return {st_s, st_p};
}

CmpStats run_powi_gpu() {
  const uint32_t bases_u[] = {
    0x00000000u, 0x80000000u, 0x3f800000u, 0xbf800000u, f2u(1.09999907f), f2u(10.0f),
    f2u(0.37f), f2u(-2.5f), f2u(1e-10f), f2u(1e10f), 0x7f800000u, 0xff800000u,
    0x7fc12345u, 0xffc12345u, 0x7f812345u, 0xff812345u,
  };
  std::vector<uint32_t> in_a, refs;
  std::vector<int> in_n;
  for (uint32_t ux : bases_u) {
    float x = u2f(ux);
    for (int n = -8; n <= 8; ++n) {
      in_a.push_back(ux);
      in_n.push_back(n);
      refs.push_back(f2u(__builtin_powif(x, n)));
    }
  }
  const uint32_t count = static_cast<uint32_t>(in_a.size());
  uint32_t *d_a = nullptr, *d_s = nullptr;
  int* d_n = nullptr;
  CUDA_CHECK(cudaMalloc(&d_a, count * sizeof(uint32_t)));
  CUDA_CHECK(cudaMalloc(&d_n, count * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&d_s, count * sizeof(uint32_t)));
  CUDA_CHECK(cudaMemcpy(d_a, in_a.data(), count * sizeof(uint32_t), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_n, in_n.data(), count * sizeof(int), cudaMemcpyHostToDevice));
  eval_powi_list_kernel<<<(count + 255u) / 256u, 256u>>>(d_a, d_n, count, d_s);
  CUDA_CHECK(cudaGetLastError());
  std::vector<uint32_t> h_s(count);
  CUDA_CHECK(cudaMemcpy(h_s.data(), d_s, count * sizeof(uint32_t), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaFree(d_a));
  CUDA_CHECK(cudaFree(d_n));
  CUDA_CHECK(cudaFree(d_s));
  CmpStats st;
  for (uint32_t i = 0; i < count; ++i) accum_cmp(st, in_a[i], refs[i], h_s[i]);
  return st;
}

bool check_frozen_table_gpu(Mutant mutant) {
  float kw[2] = {0.5f, 2.0f};
  float dep[1] = {4.0f};
  float sh2[2] = {}, th2[2] = {};
  swg::math::frozen::build_sintgrl_kd_tables(1, 2, kw, dep, sh2, th2);
  if (mutant == Mutant::Table1Ulp) sh2[0] = u2f(f2u(sh2[0]) ^ 1u);
  float* d_tbl = nullptr;
  uint32_t* d_out = nullptr;
  CUDA_CHECK(cudaMalloc(&d_tbl, 2 * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_out, 2 * sizeof(uint32_t)));
  CUDA_CHECK(cudaMemcpy(d_tbl, sh2, 2 * sizeof(float), cudaMemcpyHostToDevice));
  read_frozen_table_kernel<<<1, 32>>>(d_tbl, 2, d_out);
  CUDA_CHECK(cudaGetLastError());
  uint32_t h_out[2] = {};
  CUDA_CHECK(cudaMemcpy(h_out, d_out, 2 * sizeof(uint32_t), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaFree(d_tbl));
  CUDA_CHECK(cudaFree(d_out));
  return h_out[0] == f2u(std::sinh(2.0f) * std::sinh(2.0f)) &&
         h_out[1] == f2u(std::sinh(8.0f) * std::sinh(8.0f));
}

void print_row(const char* name, const CmpStats& st) {
  const double pct = st.total ? (100.0 * static_cast<double>(st.exact_mismatches) / static_cast<double>(st.total)) : 0.0;
  std::printf(
      "%-24s total=%10llu mismatch=%10llu (%7.4f%%) nan_vs_num=%llu nan_pay=%llu neg0=%llu max_ulp=%u "
      "max_rel=%.3e hash_ref=0x%016llx hash_got=0x%016llx\n",
      name,
      static_cast<unsigned long long>(st.total),
      static_cast<unsigned long long>(st.exact_mismatches),
      pct,
      static_cast<unsigned long long>(st.nan_vs_num),
      static_cast<unsigned long long>(st.nan_payload_diff),
      static_cast<unsigned long long>(st.signed_zero_mismatch),
      st.max_ulp,
      st.max_rel_err,
      static_cast<unsigned long long>(st.hash_ref),
      static_cast<unsigned long long>(st.hash_got));
}

void write_json_entry(FILE* f, const char* name, const CmpStats& st, bool comma) {
  const double pct = st.total ? (100.0 * static_cast<double>(st.exact_mismatches) / static_cast<double>(st.total)) : 0.0;
  std::fprintf(
      f,
      "    \"%s\": {\"total\": %llu, \"exact_mismatches\": %llu, \"mismatch_pct\": %.6f, "
      "\"nan_vs_num\": %llu, \"signed_zero_mismatch\": %llu, \"nan_payload_diff\": %llu, "
      "\"max_ulp\": %u, \"max_rel_err\": %.6e, \"max_abs_err\": %.6e, "
      "\"hash_ref\": \"0x%016llx\", \"hash_got\": \"0x%016llx\"}%s\n",
      name,
      static_cast<unsigned long long>(st.total),
      static_cast<unsigned long long>(st.exact_mismatches),
      pct,
      static_cast<unsigned long long>(st.nan_vs_num),
      static_cast<unsigned long long>(st.signed_zero_mismatch),
      static_cast<unsigned long long>(st.nan_payload_diff),
      st.max_ulp,
      st.max_rel_err,
      st.max_abs_err,
      static_cast<unsigned long long>(st.hash_ref),
      static_cast<unsigned long long>(st.hash_got),
      comma ? "," : "");
}

}  // namespace

int main(int argc, char** argv) {
  bool quick = false;
  int threads = 2;
  Mutant mutant = Mutant::None;
  std::string json_out;
  std::vector<Deck> decks;
  std::vector<DeckSiteReq> site_reqs;

  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--quick") quick = true;
    else if (a.rfind("--threads=", 0) == 0) threads = std::max(1, std::atoi(a.c_str() + 10));
    else if (a == "--mutant=table1ulp") mutant = Mutant::Table1Ulp;
    else if (a == "--mutant=nan_to_zero") mutant = Mutant::NanToZero;
    else if (a == "--mutant=negzero_flip") mutant = Mutant::NegZeroFlip;
    else if (a.rfind("--json-out=", 0) == 0) json_out = a.substr(11);
    else if (a.rfind("--deck=", 0) == 0) {
      if (!swg_math_test::parse_deck(a.substr(7), decks)) return 2;
    } else if (a.rfind("--require-deck-site=", 0) == 0) {
      if (!swg_math_test::parse_deck_site_req(a.substr(20), site_reqs)) return 2;
    } else {
      std::fprintf(stderr, "Unknown argument: %s\n", a.c_str());
      return 2;
    }
  }

  if (!swg_math_test::validate_deck_reqs(decks, site_reqs)) return 2;

  cudaDeviceProp prop{};
  CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
  std::printf("# GPU: %s (sm_%d%d, %d SMs)\n", prop.name, prop.major, prop.minor,
              prop.multiProcessorCount);

  auto [st_tanh_s, st_tanh_p] = run_unary_gpu_exhaustive(
      UnaryOp::Tanhf, [](float x) { return std::tanh(x); }, threads, quick, mutant);
  auto [st_exp_s, st_exp_p] = run_unary_gpu_exhaustive(
      UnaryOp::Expf, [](float x) { return std::exp(x); }, threads, quick, mutant);
  auto [st_log_s, st_log_p] = run_unary_gpu_exhaustive(
      UnaryOp::Logf, [](float x) { return std::log(x); }, threads, quick, mutant);
  auto [st_sin_s, st_sin_p] = run_unary_gpu_exhaustive(
      UnaryOp::Sinf, [](float x) { return std::sin(x); }, threads, quick, mutant);

  bool io_t = true, io_e = true, io_l = true, io_s = true, io_p = true, io_pa = true;
  DeckSiteCounts site_counts;  // deck -> fn -> site -> records (never summed across decks)
  DeckSiteCounts dummy_sites;

  auto [rec_tanh_s, rec_tanh_p] = run_recorded_unary_gpu(UnaryOp::Tanhf, "tanhf", decks, mutant, io_t, site_counts);
  auto [rec_exp_s, rec_exp_p] = run_recorded_unary_gpu(UnaryOp::Expf, "expf", decks, mutant, io_e, site_counts);
  auto [rec_log_s, rec_log_p] = run_recorded_unary_gpu(UnaryOp::Logf, "logf", decks, mutant, io_l, site_counts);
  auto [rec_sin_s, rec_sin_p] = run_recorded_unary_gpu(UnaryOp::Sinf, "sinf", decks, mutant, io_s, site_counts);
  auto [rec_pow_s, rec_pow_p] = run_powf_gpu(decks, false, mutant, io_p, site_counts);
  auto [all_pow_s, all_pow_p] = run_powf_gpu(decks, true, mutant, io_pa, dummy_sites);
  auto st_powi_s = run_powi_gpu();
  const bool frozen_gpu_ok = check_frozen_table_gpu(mutant);

  if (!(io_t && io_e && io_l && io_s && io_p && io_pa)) {
    std::printf("RESULT=IO_ERROR\n");
    return 2;
  }

  // Fail closed if any required hot site is missing or below its minimum in ANY ONE deck.
  if (!swg_math_test::check_deck_sites(site_reqs, site_counts)) {
    std::printf("RESULT=SITE_COVERAGE_FAIL\n");
    return 2;
  }

  print_row("gpu.strict.tanhf.all", st_tanh_s);
  print_row("gpu.prod.tanhf.all", st_tanh_p);
  print_row("gpu.strict.expf.all", st_exp_s);
  print_row("gpu.prod.expf.all", st_exp_p);
  print_row("gpu.strict.logf.all", st_log_s);
  print_row("gpu.prod.logf.all", st_log_p);
  print_row("gpu.strict.sinf.all", st_sin_s);
  print_row("gpu.prod.sinf.all", st_sin_p);
  print_row("gpu.strict.tanhf.rec", rec_tanh_s);
  print_row("gpu.prod.tanhf.rec", rec_tanh_p);
  print_row("gpu.strict.expf.rec", rec_exp_s);
  print_row("gpu.prod.expf.rec", rec_exp_p);
  print_row("gpu.strict.logf.rec", rec_log_s);
  print_row("gpu.prod.logf.rec", rec_log_p);
  print_row("gpu.strict.sinf.rec", rec_sin_s);
  print_row("gpu.prod.sinf.rec", rec_sin_p);
  print_row("gpu.strict.powf.rec", rec_pow_s);
  print_row("gpu.prod.powf.rec", rec_pow_p);
  print_row("gpu.strict.powf.stress", all_pow_s);
  print_row("gpu.prod.powf.stress", all_pow_p);
  print_row("gpu.strict.powi", st_powi_s);
  std::printf("frozen_tables_gpu_ok=%d\n", frozen_gpu_ok ? 1 : 0);

  auto count_bad = [](const CmpStats& s) -> uint64_t {
    return s.exact_mismatches + s.nan_vs_num + s.nan_payload_diff;
  };
  const uint64_t strict_exact =
      st_tanh_s.exact_mismatches + st_exp_s.exact_mismatches + st_log_s.exact_mismatches +
      st_sin_s.exact_mismatches + rec_tanh_s.exact_mismatches + rec_exp_s.exact_mismatches +
      rec_log_s.exact_mismatches + rec_sin_s.exact_mismatches + rec_pow_s.exact_mismatches +
      all_pow_s.exact_mismatches + st_powi_s.exact_mismatches;
  const uint64_t strict_nan_num =
      st_tanh_s.nan_vs_num + st_exp_s.nan_vs_num + st_log_s.nan_vs_num +
      st_sin_s.nan_vs_num + rec_tanh_s.nan_vs_num + rec_exp_s.nan_vs_num +
      rec_log_s.nan_vs_num + rec_sin_s.nan_vs_num + rec_pow_s.nan_vs_num +
      all_pow_s.nan_vs_num + st_powi_s.nan_vs_num;
  const uint64_t strict_nan_pay =
      st_tanh_s.nan_payload_diff + st_exp_s.nan_payload_diff + st_log_s.nan_payload_diff +
      st_sin_s.nan_payload_diff + rec_tanh_s.nan_payload_diff + rec_exp_s.nan_payload_diff +
      rec_log_s.nan_payload_diff + rec_sin_s.nan_payload_diff + rec_pow_s.nan_payload_diff +
      all_pow_s.nan_payload_diff + st_powi_s.nan_payload_diff;
  const uint64_t strict_neg0 =
      st_tanh_s.signed_zero_mismatch + st_exp_s.signed_zero_mismatch + st_log_s.signed_zero_mismatch +
      st_sin_s.signed_zero_mismatch + rec_tanh_s.signed_zero_mismatch + rec_exp_s.signed_zero_mismatch +
      rec_log_s.signed_zero_mismatch + rec_sin_s.signed_zero_mismatch + rec_pow_s.signed_zero_mismatch +
      all_pow_s.signed_zero_mismatch + st_powi_s.signed_zero_mismatch;
  const uint64_t strict_bad =
      count_bad(st_tanh_s) + count_bad(st_exp_s) + count_bad(st_log_s) + count_bad(st_sin_s) +
      count_bad(rec_tanh_s) + count_bad(rec_exp_s) + count_bad(rec_log_s) + count_bad(rec_sin_s) +
      count_bad(rec_pow_s) + count_bad(all_pow_s) + count_bad(st_powi_s);

  if (!json_out.empty()) {
    FILE* f = std::fopen(json_out.c_str(), "w");
    if (!f) {
      std::fprintf(stderr, "ERROR: cannot open %s for writing\n", json_out.c_str());
      return 2;
    }
    std::fprintf(f, "{\n");
    std::fprintf(f, "  \"device\": \"%s\",\n", prop.name);
    std::fprintf(f, "  \"sm\": \"sm_%d%d\",\n", prop.major, prop.minor);
    std::fprintf(f, "  \"mode\": \"%s\",\n", quick ? "quick" : "exhaustive_2p32");
    std::fprintf(f, "  \"raw_bit_equality\": true,\n");
    std::fprintf(f, "  \"strict_pass\": %s,\n", (strict_bad == 0 && frozen_gpu_ok) ? "true" : "false");
    std::fprintf(f, "  \"decks\": [");
    for (size_t i = 0; i < decks.size(); ++i) {
      std::fprintf(f, "\"%s\"%s", decks[i].label.c_str(), (i + 1 < decks.size()) ? ", " : "");
    }
    std::fprintf(f, "],\n");
    std::fprintf(f, "  \"deck_site_requirements\": [");
    for (size_t i = 0; i < site_reqs.size(); ++i) {
      std::fprintf(f, "\"%s:%s:0x%x:%llu\"%s", site_reqs[i].deck.c_str(), site_reqs[i].fn.c_str(),
                   site_reqs[i].site_off, static_cast<unsigned long long>(site_reqs[i].min_count),
                   (i + 1 < site_reqs.size()) ? ", " : "");
    }
    std::fprintf(f, "],\n");
    std::fprintf(f, "  \"recorded_site_counts_by_deck\": {\n");
    size_t deck_idx = 0;
    for (const auto& [deck_label, fmap] : site_counts) {
      std::fprintf(f, "    \"%s\": {\n", deck_label.c_str());
      size_t fn_idx = 0;
      for (const auto& [fn_name, smap] : fmap) {
        std::fprintf(f, "      \"%s\": {", fn_name.c_str());
        size_t s_idx = 0;
        for (const auto& [off, cnt] : smap) {
          std::fprintf(f, "\"0x%x\": %llu%s", off, static_cast<unsigned long long>(cnt),
                       (++s_idx < smap.size()) ? ", " : "");
        }
        std::fprintf(f, "}%s\n", (++fn_idx < fmap.size()) ? "," : "");
      }
      std::fprintf(f, "    }%s\n", (++deck_idx < site_counts.size()) ? "," : "");
    }
    std::fprintf(f, "  },\n");
    std::fprintf(f, "  \"results\": {\n");
    write_json_entry(f, "strict.tanhf.all", st_tanh_s, true);
    write_json_entry(f, "prod.tanhf.all", st_tanh_p, true);
    write_json_entry(f, "strict.expf.all", st_exp_s, true);
    write_json_entry(f, "prod.expf.all", st_exp_p, true);
    write_json_entry(f, "strict.logf.all", st_log_s, true);
    write_json_entry(f, "prod.logf.all", st_log_p, true);
    write_json_entry(f, "strict.sinf.all", st_sin_s, true);
    write_json_entry(f, "prod.sinf.all", st_sin_p, true);
    write_json_entry(f, "strict.tanhf.recorded", rec_tanh_s, true);
    write_json_entry(f, "prod.tanhf.recorded", rec_tanh_p, true);
    write_json_entry(f, "strict.expf.recorded", rec_exp_s, true);
    write_json_entry(f, "prod.expf.recorded", rec_exp_p, true);
    write_json_entry(f, "strict.logf.recorded", rec_log_s, true);
    write_json_entry(f, "prod.logf.recorded", rec_log_p, true);
    write_json_entry(f, "strict.sinf.recorded", rec_sin_s, true);
    write_json_entry(f, "prod.sinf.recorded", rec_sin_p, true);
    write_json_entry(f, "strict.powf.recorded", rec_pow_s, true);
    write_json_entry(f, "prod.powf.recorded", rec_pow_p, true);
    write_json_entry(f, "strict.powf.stress", all_pow_s, true);
    write_json_entry(f, "prod.powf.stress", all_pow_p, true);
    write_json_entry(f, "strict.powi", st_powi_s, false);
    std::fprintf(f, "  }\n}\n");
    if (std::fclose(f) != 0) {
      std::fprintf(stderr, "ERROR: cannot write %s\n", json_out.c_str());
      return 2;
    }
  }

  if (strict_bad > 0 || !frozen_gpu_ok) {
    std::printf("RESULT=FAIL (strict_bad=%llu exact=%llu nan_vs_num=%llu nan_payload=%llu neg0=%llu frozen_gpu_ok=%d)\n",
                static_cast<unsigned long long>(strict_bad),
                static_cast<unsigned long long>(strict_exact),
                static_cast<unsigned long long>(strict_nan_num),
                static_cast<unsigned long long>(strict_nan_pay),
                static_cast<unsigned long long>(strict_neg0),
                frozen_gpu_ok ? 1 : 0);
    return 1;
  }
  std::printf("RESULT=PASS\n");
  return 0;
}
