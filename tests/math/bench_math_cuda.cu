// Single-profile AOT GPU throughput & real Haringvliet iteration-2 math slice benchmark
// (lane m1b-math, ADR-0002 §4, ADR-0004 §3, HIGH 5, MEDIUM 9).
//
// Built as TWO separate AOT executables with distinct compile-time profiles & ELF build IDs:
//   - bench_math_cuda_strict (-DSWG_MATH_PROD=0 -DSWG_MATH_PROFILE_ID="strict")
//   - bench_math_cuda_prod   (-DSWG_MATH_PROD=1 -DSWG_MATH_PROFILE_ID="prod")
//
// Replays REAL Haringvliet iteration-2 serial schedule (587 levels), real point mapping,
// real inputs, real branch masks, and compares the output of EVERY timed launch mode (WCAP full and
// WCAP frozenP, each level-scheduled AND flat-residual; SINTGRL SIGM_WAM, SINTGRL BIPHAS, FRABRE QB,
// SWSNL2 DIA CONS, SWDCTA BETA) against its exact serial oracle output bits.
//
// Fail-closed rules (Astra pass-2 findings 1, 2, 4):
//   - the replay reader accepts only MSC == 32 (record and kernel stride), an exact file size and
//     in-range visit fields (exit 2);
//   - every replay group (swcap, sigm, biph, frabre, dia, dcta) must have visits (exit 2);
//   - every output buffer is poisoned before its checked launch; an active word that still holds the
//     poison counts as `unwritten`; the flat-residual output is compared with serial and must equal
//     the level-scheduled output word for word; after the timing loop every output buffer must still
//     equal its checked readback (exit 1 in both profiles);
//   - strict additionally requires 0 mismatches vs serial everywhere (exit 1).
// `--mutant=zero_flat|skip_flat|zero_timed` are deletion probes of exactly these checks (gate use).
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
#include <vector>

#include "har_replay_fmt.h"
#include "math/frozen_tables.h"
#include "math/math.h"

#ifndef SWG_MATH_PROFILE_ID
#if defined(SWG_MATH_PROD) && SWG_MATH_PROD
#define SWG_MATH_PROFILE_ID "prod"
#else
#define SWG_MATH_PROFILE_ID "strict"
#endif
#endif

namespace {

using Profile = swg::math::DefaultProfile;

#define CUDA_CHECK(call)                                                                     \
  do {                                                                                       \
    cudaError_t _e = (call);                                                                 \
    if (_e != cudaSuccess) {                                                                 \
      std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,                     \
                   cudaGetErrorString(_e));                                                  \
      std::exit(2);                                                                          \
    }                                                                                        \
  } while (0)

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

struct FidelitySummary {
  uint64_t count = 0;
  uint64_t mismatches = 0;
  uint64_t nan_vs_num = 0;
  uint64_t unwritten = 0;  // active output words that still hold the poison pattern
  uint32_t max_ulp = 0;
  double max_rel_err = 0.0;
  uint32_t first_bad_idx = 0;
  uint32_t first_bad_ref = 0;
  uint32_t first_bad_got = 0;
};

// Output buffers are filled with this pattern before every checked launch (cudaMemset 0xff).
constexpr uint32_t kPoisonWord = 0xffffffffu;

void accum_fid(FidelitySummary& f, uint32_t idx, uint32_t ref_u, uint32_t got_u) {
  ++f.count;
  if (got_u == kPoisonWord) ++f.unwritten;
  if (ref_u == got_u) return;
  if (f.mismatches == 0 && f.nan_vs_num == 0) {
    f.first_bad_idx = idx;
    f.first_bad_ref = ref_u;
    f.first_bad_got = got_u;
  }
  const bool rn = is_nan_u32(ref_u);
  const bool gn = is_nan_u32(got_u);
  if (rn != gn) {
    ++f.nan_vs_num;
    ++f.mismatches;
    return;
  }
  ++f.mismatches;
  if (rn && gn) return;
  const uint32_t d = ulp_dist_f32(ref_u, got_u);
  if (d > f.max_ulp) f.max_ulp = d;
  if (is_finite_u32(ref_u) && is_finite_u32(got_u)) {
    const double dr = static_cast<double>(u2f(ref_u));
    const double dg = static_cast<double>(u2f(got_u));
    if (dr != 0.0) {
      const double re = std::fabs(dg - dr) / std::fabs(dr);
      if (re > f.max_rel_err) f.max_rel_err = re;
    }
  }
}

// ---------------- Part 1: Pure throughput kernels (single AOT Profile) ----------------

__global__ void thr_base_kernel(int iters, float* sink) {
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  float x0 = 0.35f + 1e-6f * static_cast<float>(tid & 1023);
  float x1 = 0.65f + 1e-6f * static_cast<float>((tid + 37) & 1023);
  float x2 = 1.15f + 1e-6f * static_cast<float>((tid + 73) & 1023);
  float x3 = 1.85f + 1e-6f * static_cast<float>((tid + 111) & 1023);
  for (int i = 0; i < iters; ++i) {
    x0 = x0 * 0.999999f + 1e-6f;
    x1 = x1 * 0.999999f + 1e-6f;
    x2 = x2 * 0.999999f + 1e-6f;
    x3 = x3 * 0.999999f + 1e-6f;
  }
  sink[tid] = x0 + x1 + x2 + x3;
}

template <int Op>
__global__ void thr_fn_kernel(int iters, float* sink) {
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  float x0 = 0.35f + 1e-5f * static_cast<float>(tid & 1023);
  float x1 = 0.65f + 1e-5f * static_cast<float>((tid + 37) & 1023);
  float x2 = 1.15f + 1e-5f * static_cast<float>((tid + 73) & 1023);
  float x3 = 1.85f + 1e-5f * static_cast<float>((tid + 111) & 1023);
  const float p0 = 1.45f, p1 = 1.65f, p2 = 1.25f, p3 = 1.85f;
  float acc = 0.0f;
  for (int i = 0; i < iters; ++i) {
    if constexpr (Op == 0) {
      acc += Profile::tanhf(x0);
      acc += Profile::tanhf(x1);
      acc += Profile::tanhf(x2);
      acc += Profile::tanhf(x3);
    } else if constexpr (Op == 1) {
      acc += Profile::powf(x0, p0);
      acc += Profile::powf(x1, p1);
      acc += Profile::powf(x2, p2);
      acc += Profile::powf(x3, p3);
    } else if constexpr (Op == 2) {
      acc += Profile::expf(-x0);
      acc += Profile::expf(-x1);
      acc += Profile::expf(-x2);
      acc += Profile::expf(-x3);
    } else if constexpr (Op == 3) {
      acc += Profile::logf(x0 + 1.0f);
      acc += Profile::logf(x1 + 1.0f);
      acc += Profile::logf(x2 + 1.0f);
      acc += Profile::logf(x3 + 1.0f);
    } else {
      acc += Profile::sinf(x0);
      acc += Profile::sinf(x1);
      acc += Profile::sinf(x2);
      acc += Profile::sinf(x3);
    }
    x0 = x0 * 0.999999f + 1e-6f;
    x1 = x1 * 0.999999f + 1e-6f;
    x2 = x2 * 0.999999f + 1e-6f;
    x3 = x3 * 0.999999f + 1e-6f;
  }
  sink[tid] = acc;
}

// ---------------- Part 2: Real Haringvliet Westhuysen SWCAP kernel ----------------
// Exact SWAN 41.51 swancom2.ftn:2575-2592 (swcap_ 0xccf15..0xcd08d) operation order.
struct WesthuysenInputs {
  const float* ef;            // [n_tasks * 32]
  const float* kwave;         // [n_pts * 32]
  const float* cgo;           // [n_pts * 32]
  const float* spcsig;        // [32]
  const float* ufric;         // [n_pts]
  const float* c_k;           // [n_tasks * 32]
  const float* sigm_10;       // [n_tasks]
  const float* km_wam;        // [n_tasks]
  const float* frozen_hp;     // [n_pts * 32] P/2
  const float* frozen_f2pow;  // [n_pts * 32] (FAC2/SPCSIG)^(P/2-1)  (NOT pre-multiplied by FAC2!)
  const float* frozen_fac2;   // [n_pts * 32] FAC2 = SQRT(GRAV*KWAVE)
  const int* task_pt;         // [n_tasks] real wet point index
  const int* task_isstop;     // [n_tasks] real ISSTOP
  const uint32_t* task_flags; // [n_tasks] real SWCAP active mask
  float* out_wcap;            // [n_tasks * 32]
  float grav;
  float pi2_inv;
  float brkd;
  float pwcap1;
};

template <bool FrozenP>
__global__ void swcap_westhuysen_level_kernel(WesthuysenInputs in, int task_off, int n_level_tasks) {
  using namespace swg::math::detail;
  const int local_task = blockIdx.x;
  if (local_task >= n_level_tasks) return;
  const int task = task_off + local_task;
  const int is = threadIdx.x;
  if (is >= in.task_isstop[task]) return;
  if ((in.task_flags[task] & SWG_HAR_FLAG_SWCAP) == 0u) return;

  const int ip = in.task_pt[task];
  const int bin_idx = task * 32 + is;
  const int pt_idx = ip * 32 + is;

  const float k = in.kwave[pt_idx];
  const float cgo = in.cgo[pt_idx];
  const float sig = in.spcsig[is];
  const float ef = in.ef[bin_idx];

  // swancom2.ftn:2575 (swcap_ 0xccf15..0xccf3f): ((1/PI2) * CGO) * ((K*K)*K) * EF / BRKD
  const float k2 = mul_f(k, k);
  const float k3 = mul_f(k2, k);
  const float b = mul_f(mul_f(mul_f(in.pi2_inv, cgo), k3), ef);
  const float b_over_br = div_f(b, in.brkd);

  // swancom2.ftn:2579 (swcap_ 0xccf51..0xccf78): 0.5 * (1. + TANH(10. * (SQRT(B/BRKD) - 1.)))
  const float fbr_arg = mul_f(sub_f(sqrt_f(b_over_br), 1.0f), 10.0f);
  const float fbr = mul_f(add_f(Profile::tanhf(fbr_arg), 1.0f), 0.5f);

  float half_p = 0.0f;
  float fac2_pow = 0.0f;
  float fac2 = 0.0f;
  if constexpr (FrozenP) {
    half_p = in.frozen_hp[pt_idx];
    fac2_pow = in.frozen_f2pow[pt_idx];
    fac2 = in.frozen_fac2[pt_idx];
  } else {
    // swancom2.ftn:2583 (swcap_ 0xccf99..0xccfd3)
    const float uf = in.ufric[ip];
    const float p_arg = mul_f(sub_f(div_f(mul_f(uf, k), sig), 0.1f), 25.76f);
    const float p = add_f(Profile::tanhf(p_arg), 3.0f);
    half_p = mul_f(p, 0.5f);
    // swancom2.ftn:2588,2591 (swcap_ 0xccffa..0xcd029)
    fac2 = sqrt_f(mul_f(in.grav, k));
    fac2_pow = Profile::powf(div_f(fac2, sig), sub_f(half_p, 1.0f));
  }

  // swancom2.ftn:2587 (swcap_ 0xccfe6): FAC1 = (B/BRKD)**(P/2.)
  const float fac1 = Profile::powf(b_over_br, half_p);

  // swancom2.ftn:2590-2592 (swcap_ 0xcd03d..0xcd088): exact serial order of BOTH terms!
  in.out_wcap[bin_idx] = swg::math::frozen::eval_westhuysen_wcap_ordered(
      fbr, in.pwcap1, fac1, fac2_pow, fac2, in.c_k[bin_idx],
      in.sigm_10[task], k, in.km_wam[task]);
}

// ---------------- Part 3: Real Haringvliet SINTGRL + FRABRE + DIA + DCTA kernel ----------------
struct PerPointDynInputs {
  const uint32_t* flags;
  const float* sintgrl_km_wam;
  const float* sintgrl_dep;
  const float* sintgrl_ursell;
  const float* frabre_b;
  const float* dia_x;
  const float* dcta_km;
  const float* dcta_biph;
  const float* dcta_ft2;
  float* out_sigm_wam;
  float* out_biphas;
  float* out_qbloc;
  float* out_cons;
  float* out_beta;
  int n_visits;
  float grav;
  float half_pi;
  float snlc1;
  float snlcs1;
  float snlcs2;
  float snlcs3;
  float ptriad1;
  float ptriad2;
  float ptriad4;
};

__global__ void per_point_dyn_kernel(PerPointDynInputs in) {
  using namespace swg::math::detail;
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= in.n_visits) return;
  const uint32_t fl = in.flags[idx];

  // 1. SINTGRL SIGM_WAM (swancom1.ftn:5884): SQRT(GRAV * KM_WAM * TANH(KM_WAM * DEP2))
  if (fl & SWG_HAR_FLAG_SINTGRL_SIGM) {
    const float km = in.sintgrl_km_wam[idx];
    const float dep = in.sintgrl_dep[idx];
    const float th = Profile::tanhf(mul_f(km, dep));
    in.out_sigm_wam[idx] = sqrt_f(mul_f(mul_f(in.grav, km), th));
  }

  // 2. SINTGRL BIPHAS (swancom1.ftn:5918-5919): 0.5*PI * (TANH(PTRIAD(4)/URSELL) - 1.)
  if (fl & SWG_HAR_FLAG_SINTGRL_BIPH) {
    const float ur = in.sintgrl_ursell[idx];
    const float th = Profile::tanhf(div_f(in.ptriad4, ur));
    in.out_biphas[idx] = mul_f(in.half_pi, sub_f(th, 1.0f));
  }

  // 3. FRABRE (swancom2.ftn:1749-1766): exact branch condition on real B
  if (fl & SWG_HAR_FLAG_FRABRE) {
    const float b = in.frabre_b[idx];
    float qo = 0.0f;
    if (b <= 0.5f) {
      qo = 0.0f;
    } else if (b <= 1.0f) {
      const float t = sub_f(mul_f(2.0f, b), 1.0f);
      qo = mul_f(t, t);
    }
    float qb = 0.0f;
    if (b <= 0.2f) {
      qb = 0.0f;
    } else if (b < 1.0f) {
      const float b2 = mul_f(b, b);
      const float z = Profile::expf(div_f(sub_f(qo, 1.0f), b2));
      qb = sub_f(qo, div_f(mul_f(b2, sub_f(qo, z)), sub_f(b2, z)));
    } else {
      qb = 1.0f;
    }
    in.out_qbloc[idx] = qb;
  }

  // 4. SWSNL2 DIA (swancom4.ftn:1411-1412): SNLC1 * (1. + SNLCS1/X * (1.-SNLCS2*X) * EXP(X2))
  if (fl & SWG_HAR_FLAG_DIA) {
    const float x = in.dia_x[idx];
    float x2 = mul_f(in.snlcs3, x);
    if (x2 < -1.0e15f) x2 = -1.0e15f;
    const float ex = Profile::expf(x2);
    const float term = mul_f(mul_f(div_f(in.snlcs1, x), sub_f(1.0f, mul_f(in.snlcs2, x))), ex);
    in.out_cons[idx] = mul_f(in.snlc1, add_f(1.0f, term));
  }

  // 5. SWDCTA (swancom4.ftn:4310,4317): PTRIAD(1) / FT2 * SIN(-BIPH) * KM**(2.-P)
  if (fl & SWG_HAR_FLAG_DCTA) {
    const float sinbph = Profile::sinf(-in.dcta_biph[idx]);
    const float kmpow = Profile::powf(in.dcta_km[idx], sub_f(2.0f, in.ptriad2));
    in.out_beta[idx] = mul_f(mul_f(div_f(in.ptriad1, in.dcta_ft2[idx]), sinbph), kmpow);
  }
}

struct Stats {
  double median_ms = 0.0;
  double min_ms = 0.0;
  double max_ms = 0.0;
  double iqr_ms = 0.0;
};

Stats summarize(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  Stats s;
  const size_t n = v.size();
  s.min_ms = v.front();
  s.max_ms = v.back();
  s.median_ms = (n % 2) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
  s.iqr_ms = v[(3 * n) / 4] - v[n / 4];
  return s;
}

template <typename Fn>
double time_once_ms(Fn&& fn, cudaEvent_t e0, cudaEvent_t e1) {
  CUDA_CHECK(cudaEventRecord(e0));
  fn();
  CUDA_CHECK(cudaEventRecord(e1));
  CUDA_CHECK(cudaEventSynchronize(e1));
  float ms = 0.0f;
  CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
  return static_cast<double>(ms);
}

bool load_replay(const std::string& path, HarReplayHeader& hdr, std::vector<HarVisitRec>& visits) {
  std::ifstream ifs(path, std::ios::binary | std::ios::ate);
  if (!ifs) {
    std::fprintf(stderr, "ERROR: cannot open replay file: %s\n", path.c_str());
    return false;
  }
  const std::streamoff fsz = ifs.tellg();
  ifs.seekg(0, std::ios::beg);
  if (fsz < static_cast<std::streamoff>(sizeof(hdr)) ||
      !ifs.read(reinterpret_cast<char*>(&hdr), sizeof(hdr))) {
    std::fprintf(stderr, "ERROR: truncated replay header: %s\n", path.c_str());
    return false;
  }
  if (hdr.magic != SWG_HAR_REPLAY_MAGIC || hdr.version != SWG_HAR_REPLAY_VER) {
    std::fprintf(stderr, "ERROR: invalid replay header (magic=0x%x ver=%u)\n", hdr.magic, hdr.version);
    return false;
  }
  // HarVisitRec arrays and the device kernels use the fixed stride SWG_HAR_MSC_MAX (= Haringvliet's
  // MSC). Any other MSC would index host/device buffers of size n*MSC with stride 32: refuse it.
  if (hdr.msc != SWG_HAR_MSC_MAX) {
    std::fprintf(stderr, "ERROR: invalid replay header: msc=%u unsupported (record and kernel stride is %u)\n",
                 hdr.msc, SWG_HAR_MSC_MAX);
    return false;
  }
  constexpr uint32_t kMaxCount = 4000000u;  // keeps every n*8*32 index inside int32
  if (hdr.n_visits == 0 || hdr.n_visits > kMaxCount || hdr.mcgrd == 0 || hdr.mcgrd > kMaxCount ||
      hdr.mxc == 0 || hdr.myc == 0 || hdr.mxc > kMaxCount || hdr.myc > kMaxCount) {
    std::fprintf(stderr, "ERROR: invalid replay header (visits=%u mcgrd=%u mxc=%u myc=%u)\n",
                 hdr.n_visits, hdr.mcgrd, hdr.mxc, hdr.myc);
    return false;
  }
  const float hdr_f[] = {hdr.grav, hdr.pi, hdr.pi2, hdr.pwcap1, hdr.brkd, hdr.snlc1, hdr.snlcs1,
                         hdr.snlcs2, hdr.snlcs3, hdr.ptriad1, hdr.ptriad2, hdr.ptriad4};
  for (float v : hdr_f) {
    if (!is_finite_u32(f2u(v))) {
      std::fprintf(stderr, "ERROR: invalid replay header: non-finite constant\n");
      return false;
    }
  }
  for (uint32_t is = 0; is < hdr.msc; ++is) {
    if (!is_finite_u32(f2u(hdr.spcsig[is])) || !(hdr.spcsig[is] > 0.0f)) {
      std::fprintf(stderr, "ERROR: invalid replay header: SPCSIG(%u) not finite positive\n", is + 1);
      return false;
    }
  }
  const uint64_t want_sz = sizeof(hdr) + static_cast<uint64_t>(hdr.n_visits) * sizeof(HarVisitRec);
  if (static_cast<uint64_t>(fsz) != want_sz) {
    std::fprintf(stderr, "ERROR: replay file size %lld != header + %u visit records (%llu bytes)\n",
                 static_cast<long long>(fsz), hdr.n_visits, static_cast<unsigned long long>(want_sz));
    return false;
  }
  visits.resize(hdr.n_visits);
  if (!ifs.read(reinterpret_cast<char*>(visits.data()),
                static_cast<std::streamsize>(visits.size() * sizeof(HarVisitRec)))) {
    std::fprintf(stderr, "ERROR: truncated replay visit array\n");
    return false;
  }
  constexpr uint32_t kKnownFlags =
      SWG_HAR_FLAG_SWCAP | SWG_HAR_FLAG_SINTGRL_SIGM | SWG_HAR_FLAG_SINTGRL_BIPH |
      SWG_HAR_FLAG_FRABRE | SWG_HAR_FLAG_DIA | SWG_HAR_FLAG_DCTA;
  for (size_t i = 0; i < visits.size(); ++i) {
    const auto& v = visits[i];
    if (v.sweep < 1 || v.sweep > 4 ||
        v.ix < 1 || v.ix > static_cast<int32_t>(hdr.mxc) ||
        v.iy < 1 || v.iy > static_cast<int32_t>(hdr.myc) ||
        v.kcgrd < 1 || v.kcgrd > static_cast<int32_t>(hdr.mcgrd) ||
        v.isstop < 0 || v.isstop > static_cast<int32_t>(hdr.msc) ||
        (v.flags & ~kKnownFlags) != 0u) {
      std::fprintf(stderr,
                   "ERROR: invalid replay visit %zu (sweep=%d ix=%d iy=%d kcgrd=%d isstop=%d flags=0x%x)\n",
                   i, v.sweep, v.ix, v.iy, v.kcgrd, v.isstop, v.flags);
      return false;
    }
  }
  return true;
}

enum class Mutant : int {
  None = 0,
  ZeroFlat = 1,   // zero the flat-residual WCAP outputs after their checked launch
  SkipFlat = 2,   // never launch the checked flat-residual WCAP (buffers keep the poison)
  ZeroTimed = 3,  // zero one flat-residual WCAP output after the timing loop
};

const char* mutant_name(Mutant m) {
  switch (m) {
    case Mutant::ZeroFlat: return "zero_flat";
    case Mutant::SkipFlat: return "skip_flat";
    case Mutant::ZeroTimed: return "zero_timed";
    default: return "none";
  }
}

uint64_t count_word_diffs(const std::vector<float>& a, const std::vector<float>& b) {
  uint64_t n = (a.size() == b.size()) ? 0u : 1u;
  const size_t m = std::min(a.size(), b.size());
  for (size_t i = 0; i < m; ++i) n += (f2u(a[i]) != f2u(b[i])) ? 1u : 0u;
  return n;
}

}  // namespace

int main(int argc, char** argv) {
  std::string json_out;
  std::string replay_path;
  int repeats = 11;
  Mutant mutant = Mutant::None;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a.rfind("--json-out=", 0) == 0) json_out = a.substr(11);
    else if (a == "--mutant=zero_flat") mutant = Mutant::ZeroFlat;
    else if (a == "--mutant=skip_flat") mutant = Mutant::SkipFlat;
    else if (a == "--mutant=zero_timed") mutant = Mutant::ZeroTimed;
    else if (a.rfind("--replay=", 0) == 0) replay_path = a.substr(9);
    else if (a.rfind("--repeats=", 0) == 0) repeats = std::max(3, std::atoi(a.c_str() + 10));
    else {
      std::fprintf(stderr, "Unknown arg: %s\n", a.c_str());
      return 2;
    }
  }
  if (replay_path.empty()) {
    std::fprintf(stderr, "ERROR: --replay=<har_iter2.bin> is required (no synthetic benchmark allowed)\n");
    return 2;
  }

  HarReplayHeader hdr{};
  std::vector<HarVisitRec> raw_visits;
  if (!load_replay(replay_path, hdr, raw_visits)) return 2;

  cudaDeviceProp prop{};
  CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
  std::printf("# GPU: %s (sm_%d%d, %d SMs) profile=%s visits=%u msc=%u\n",
              prop.name, prop.major, prop.minor, prop.multiProcessorCount,
              SWG_MATH_PROFILE_ID, hdr.n_visits, hdr.msc);

  // Reconstruct Haringvliet's EXACT anti-diagonal level schedule from real (sweep, ix, iy).
  std::vector<HarVisitRec> visits;
  std::vector<int> lvl_widths;
  {
    std::map<std::pair<int, int>, std::vector<size_t>> by_level;
    for (size_t i = 0; i < raw_visits.size(); ++i) {
      const auto& v = raw_visits[i];
      int diag = 0;
      if (v.sweep == 1) diag = (v.ix - 2) + (v.iy - 2);
      else if (v.sweep == 2) diag = (static_cast<int>(hdr.mxc) - 1 - v.ix) + (v.iy - 2);
      else if (v.sweep == 3) diag = (static_cast<int>(hdr.mxc) - 1 - v.ix) + (static_cast<int>(hdr.myc) - 1 - v.iy);
      else diag = (v.ix - 2) + (static_cast<int>(hdr.myc) - 1 - v.iy);
      by_level[{v.sweep, diag}].push_back(i);
    }
    visits.reserve(raw_visits.size());
    lvl_widths.reserve(by_level.size());
    for (const auto& [key, idxs] : by_level) {
      lvl_widths.push_back(static_cast<int>(idxs.size()));
      for (size_t idx : idxs) visits.push_back(raw_visits[idx]);
    }
  }
  const int n_levels = static_cast<int>(lvl_widths.size());
  const int n_har_visits = static_cast<int>(visits.size());
  const int n_har_pts = static_cast<int>(hdr.mcgrd);
  const int kMsc = static_cast<int>(hdr.msc);

  // Verify real point-level invariance of UFRIC/KWAVE/CGO across sweeps in Haringvliet (IWIND=5, IDRAG=1).
  std::vector<float> base_kwave(static_cast<size_t>(n_har_pts * kMsc), 0.0f);
  std::vector<float> base_cgo(static_cast<size_t>(n_har_pts * kMsc), 0.0f);
  std::vector<float> base_ufric(static_cast<size_t>(n_har_pts), 0.0f);
  std::vector<uint8_t> pt_seen(static_cast<size_t>(n_har_pts), 0);
  uint64_t pt_invariance_diffs = 0;
  uint64_t cnt_swcap = 0, cnt_sigm = 0, cnt_biph = 0, cnt_frabre = 0, cnt_dia = 0, cnt_dcta = 0;
  uint64_t cnt_swcap_words = 0;  // sum of ISSTOP over SWCAP visits = checked WCAP words per case
  uint64_t ref_poison_words = 0;
  for (const auto& v : visits) {
    if (v.flags & SWG_HAR_FLAG_SWCAP) {
      ++cnt_swcap;
      cnt_swcap_words += static_cast<uint64_t>(v.isstop);
      for (int is = 0; is < v.isstop; ++is) ref_poison_words += (v.ref_wcap[is] == kPoisonWord) ? 1u : 0u;
    }
    if ((v.flags & SWG_HAR_FLAG_SINTGRL_SIGM) && v.ref_sigm_wam == kPoisonWord) ++ref_poison_words;
    if ((v.flags & SWG_HAR_FLAG_SINTGRL_BIPH) && v.ref_biphas == kPoisonWord) ++ref_poison_words;
    if ((v.flags & SWG_HAR_FLAG_FRABRE) && v.ref_qbloc == kPoisonWord) ++ref_poison_words;
    if ((v.flags & SWG_HAR_FLAG_DIA) && v.ref_cons == kPoisonWord) ++ref_poison_words;
    if ((v.flags & SWG_HAR_FLAG_DCTA) && v.ref_beta == kPoisonWord) ++ref_poison_words;
    if (v.flags & SWG_HAR_FLAG_SINTGRL_SIGM) ++cnt_sigm;
    if (v.flags & SWG_HAR_FLAG_SINTGRL_BIPH) ++cnt_biph;
    if (v.flags & SWG_HAR_FLAG_FRABRE) ++cnt_frabre;
    if (v.flags & SWG_HAR_FLAG_DIA) ++cnt_dia;
    if (v.flags & SWG_HAR_FLAG_DCTA) ++cnt_dcta;
    if ((v.flags & SWG_HAR_FLAG_SWCAP) == 0u) continue;
    const int pt = v.kcgrd - 1;  // 0-based
    if (pt < 0 || pt >= n_har_pts) {
      std::fprintf(stderr, "ERROR: kcgrd out of range: %d\n", v.kcgrd);
      return 2;
    }
    if (!pt_seen[static_cast<size_t>(pt)]) {
      pt_seen[static_cast<size_t>(pt)] = 1;
      base_ufric[static_cast<size_t>(pt)] = v.ufric;
      for (int is = 0; is < kMsc; ++is) {
        base_kwave[static_cast<size_t>(pt * kMsc + is)] = v.kwave[is];
        base_cgo[static_cast<size_t>(pt * kMsc + is)] = v.cgo[is];
      }
    } else {
      if (f2u(base_ufric[static_cast<size_t>(pt)]) != f2u(v.ufric)) ++pt_invariance_diffs;
      for (int is = 0; is < kMsc; ++is) {
        if (f2u(base_kwave[static_cast<size_t>(pt * kMsc + is)]) != f2u(v.kwave[is])) ++pt_invariance_diffs;
      }
    }
  }
  std::printf("# schedule: levels=%d visits=%d swcap=%llu sigm=%llu biph=%llu frabre=%llu dia=%llu dcta=%llu inv_diffs=%llu\n",
              n_levels, n_har_visits,
              static_cast<unsigned long long>(cnt_swcap),
              static_cast<unsigned long long>(cnt_sigm),
              static_cast<unsigned long long>(cnt_biph),
              static_cast<unsigned long long>(cnt_frabre),
              static_cast<unsigned long long>(cnt_dia),
              static_cast<unsigned long long>(cnt_dcta),
              static_cast<unsigned long long>(pt_invariance_diffs));
  if (pt_invariance_diffs != 0) {
    std::fprintf(stderr, "ERROR: UFRIC/KWAVE changed within Haringvliet iter 2!\n");
    return 1;
  }
  // Fail closed on an empty replay group: a group without visits would be "exact" with n=0.
  {
    const struct { const char* name; uint64_t n; } groups[] = {
        {"swcap", cnt_swcap}, {"sigm", cnt_sigm}, {"biph", cnt_biph},
        {"frabre", cnt_frabre}, {"dia", cnt_dia}, {"dcta", cnt_dcta}, {"swcap_words", cnt_swcap_words}};
    bool census_ok = true;
    for (const auto& g : groups) {
      if (g.n == 0) {
        std::fprintf(stderr, "ERROR: replay group %s has no visits (n=0)\n", g.name);
        census_ok = false;
      }
    }
    if (ref_poison_words != 0) {
      std::fprintf(stderr, "ERROR: %llu serial reference words equal the poison pattern 0x%08x\n",
                   static_cast<unsigned long long>(ref_poison_words), kPoisonWord);
      census_ok = false;
    }
    if (!census_ok) {
      std::printf("RESULT=REPLAY_CENSUS_FAIL\n");
      return 2;
    }
  }

  cudaEvent_t e0, e1;
  CUDA_CHECK(cudaEventCreate(&e0));
  CUDA_CHECK(cudaEventCreate(&e1));

  // ---------- Part 1: Pure throughput (single AOT Profile) ----------
  const int thr_blocks = prop.multiProcessorCount * 8;
  const int thr_tpb = 256;
  const int thr_threads = thr_blocks * thr_tpb;
  const int thr_iters = 512;
  const double total_ops = static_cast<double>(thr_threads) * static_cast<double>(thr_iters) * 4.0;

  float* d_sink = nullptr;
  CUDA_CHECK(cudaMalloc(&d_sink, static_cast<size_t>(thr_threads) * sizeof(float)));
  for (int w = 0; w < 3; ++w) {
    thr_base_kernel<<<thr_blocks, thr_tpb>>>(thr_iters, d_sink);
    thr_fn_kernel<1><<<thr_blocks, thr_tpb>>>(thr_iters, d_sink);
  }
  CUDA_CHECK(cudaDeviceSynchronize());

  std::vector<double> t_base, t_tanh, t_pow, t_exp, t_log, t_sin;
  for (int r = 0; r < repeats; ++r) {
    t_base.push_back(time_once_ms([&]() { thr_base_kernel<<<thr_blocks, thr_tpb>>>(thr_iters, d_sink); }, e0, e1));
    t_tanh.push_back(time_once_ms([&]() { thr_fn_kernel<0><<<thr_blocks, thr_tpb>>>(thr_iters, d_sink); }, e0, e1));
    t_pow.push_back(time_once_ms([&]() { thr_fn_kernel<1><<<thr_blocks, thr_tpb>>>(thr_iters, d_sink); }, e0, e1));
    t_exp.push_back(time_once_ms([&]() { thr_fn_kernel<2><<<thr_blocks, thr_tpb>>>(thr_iters, d_sink); }, e0, e1));
    t_log.push_back(time_once_ms([&]() { thr_fn_kernel<3><<<thr_blocks, thr_tpb>>>(thr_iters, d_sink); }, e0, e1));
    t_sin.push_back(time_once_ms([&]() { thr_fn_kernel<4><<<thr_blocks, thr_tpb>>>(thr_iters, d_sink); }, e0, e1));
  }
  CUDA_CHECK(cudaFree(d_sink));

  const double base_ms = summarize(t_base).median_ms;
  auto net_s_per_op = [&](const std::vector<double>& tv) -> double {
    double net_ms = std::max(1e-6, summarize(tv).median_ms - base_ms);
    return (net_ms * 1e-3) / total_ops;
  };
  const double spo_tanh = net_s_per_op(t_tanh);
  const double spo_pow = net_s_per_op(t_pow);
  const double spo_exp = net_s_per_op(t_exp);
  const double spo_log = net_s_per_op(t_log);
  const double spo_sin = net_s_per_op(t_sin);

  std::printf("\n=== Part 1: Device Throughput (%s AOT build) ===\n", SWG_MATH_PROFILE_ID);
  std::printf("  tanhf: %.3e s/op (%6.2f Gops/s)\n", spo_tanh, 1e-9 / spo_tanh);
  std::printf("  powf:  %.3e s/op (%6.2f Gops/s)\n", spo_pow, 1e-9 / spo_pow);
  std::printf("  expf:  %.3e s/op (%6.2f Gops/s)\n", spo_exp, 1e-9 / spo_exp);
  std::printf("  logf:  %.3e s/op (%6.2f Gops/s)\n", spo_log, 1e-9 / spo_log);
  std::printf("  sinf:  %.3e s/op (%6.2f Gops/s)\n", spo_sin, 1e-9 / spo_sin);

  // Build host frozen Westhuysen P tables using strict allowlist (Haringvliet: IWIND=5, IDRAG=1)
  std::vector<float> base_fhp(static_cast<size_t>(n_har_pts * kMsc), 0.0f);
  std::vector<float> base_ff2p(static_cast<size_t>(n_har_pts * kMsc), 0.0f);
  std::vector<float> base_ff2(static_cast<size_t>(n_har_pts * kMsc), 0.0f);
  if (!swg::math::frozen::build_westhuysen_p_tables(
          5, 1, static_cast<size_t>(n_har_pts), static_cast<size_t>(kMsc), hdr.grav,
          base_ufric.data(), base_kwave.data(), hdr.spcsig,
          base_fhp.data(), base_ff2p.data(), base_ff2.data())) {
    std::fprintf(stderr, "ERROR: build_westhuysen_p_tables rejected Haringvliet (5, 1)!\n");
    return 2;
  }

  struct SliceResult {
    Stats full_lvl, froz_lvl, full_flat, froz_flat, per_pt_dyn;
    FidelitySummary fid_wcap_full, fid_wcap_froz;            // level-scheduled launches
    FidelitySummary fid_wcap_flat_full, fid_wcap_flat_froz;  // flat-residual launches
    FidelitySummary fid_sigm, fid_biph, fid_frabre, fid_dia, fid_dcta, fid_combined;
    uint64_t flat_vs_levels_full = 0;  // differing words, flat-residual vs level-scheduled output
    uint64_t flat_vs_levels_froz = 0;
    uint64_t timed_output_diffs = 0;   // words changed between the checked readback and after timing
  };

  auto run_batch = [&](int B) -> SliceResult {
    const int n_pts = n_har_pts * B;
    const int n_tasks = n_har_visits * B;

    std::vector<float> h_kw(static_cast<size_t>(n_pts * kMsc));
    std::vector<float> h_cgo(static_cast<size_t>(n_pts * kMsc));
    std::vector<float> h_uf(static_cast<size_t>(n_pts));
    std::vector<float> h_fhp(static_cast<size_t>(n_pts * kMsc));
    std::vector<float> h_ff2p(static_cast<size_t>(n_pts * kMsc));
    std::vector<float> h_ff2(static_cast<size_t>(n_pts * kMsc));
    for (int b = 0; b < B; ++b) {
      std::copy(base_kwave.begin(), base_kwave.end(), h_kw.begin() + static_cast<ptrdiff_t>(b * n_har_pts * kMsc));
      std::copy(base_cgo.begin(), base_cgo.end(), h_cgo.begin() + static_cast<ptrdiff_t>(b * n_har_pts * kMsc));
      std::copy(base_ufric.begin(), base_ufric.end(), h_uf.begin() + static_cast<ptrdiff_t>(b * n_har_pts));
      std::copy(base_fhp.begin(), base_fhp.end(), h_fhp.begin() + static_cast<ptrdiff_t>(b * n_har_pts * kMsc));
      std::copy(base_ff2p.begin(), base_ff2p.end(), h_ff2p.begin() + static_cast<ptrdiff_t>(b * n_har_pts * kMsc));
      std::copy(base_ff2.begin(), base_ff2.end(), h_ff2.begin() + static_cast<ptrdiff_t>(b * n_har_pts * kMsc));
    }

    // Replicate level-by-level so level l has contiguous width lvl_widths[l] * B
    std::vector<float> h_ef(static_cast<size_t>(n_tasks * kMsc), 0.0f);
    std::vector<float> h_ck(static_cast<size_t>(n_tasks * kMsc), 0.0f);
    std::vector<uint32_t> h_ref_wcap(static_cast<size_t>(n_tasks * kMsc), 0u);
    std::vector<float> h_sig10(static_cast<size_t>(n_tasks), 0.0f);
    std::vector<float> h_kmw(static_cast<size_t>(n_tasks), 0.0f);
    std::vector<int> h_tpt(static_cast<size_t>(n_tasks), 0);
    std::vector<int> h_isstop(static_cast<size_t>(n_tasks), 0);
    std::vector<uint32_t> h_flags(static_cast<size_t>(n_tasks), 0u);

    std::vector<float> h_skm(static_cast<size_t>(n_tasks), 0.0f), h_sdep(static_cast<size_t>(n_tasks), 0.0f);
    std::vector<float> h_sur(static_cast<size_t>(n_tasks), 0.0f), h_frb(static_cast<size_t>(n_tasks), 0.0f);
    std::vector<float> h_dx(static_cast<size_t>(n_tasks), 0.0f), h_dkm(static_cast<size_t>(n_tasks), 0.0f);
    std::vector<float> h_dbp(static_cast<size_t>(n_tasks), 0.0f), h_dft2(static_cast<size_t>(n_tasks), 0.0f);
    std::vector<uint32_t> h_ref_sigm(static_cast<size_t>(n_tasks), 0u), h_ref_biph(static_cast<size_t>(n_tasks), 0u);
    std::vector<uint32_t> h_ref_qb(static_cast<size_t>(n_tasks), 0u), h_ref_cons(static_cast<size_t>(n_tasks), 0u);
    std::vector<uint32_t> h_ref_beta(static_cast<size_t>(n_tasks), 0u);

    int dst_t = 0, src_off = 0;
    for (int l = 0; l < n_levels; ++l) {
      const int w = lvl_widths[static_cast<size_t>(l)];
      for (int b = 0; b < B; ++b) {
        for (int k = 0; k < w; ++k) {
          const auto& v = visits[static_cast<size_t>(src_off + k)];
          const int t = dst_t++;
          h_tpt[static_cast<size_t>(t)] = b * n_har_pts + (v.kcgrd - 1);
          h_isstop[static_cast<size_t>(t)] = v.isstop;
          h_flags[static_cast<size_t>(t)] = v.flags;
          h_sig10[static_cast<size_t>(t)] = v.sigm_10;
          h_kmw[static_cast<size_t>(t)] = v.km_wam_wcap;
          for (int is = 0; is < kMsc; ++is) {
            h_ef[static_cast<size_t>(t * kMsc + is)] = v.ef[is];
            h_ck[static_cast<size_t>(t * kMsc + is)] = v.c_k[is];
            h_ref_wcap[static_cast<size_t>(t * kMsc + is)] = v.ref_wcap[is];
          }
          h_skm[static_cast<size_t>(t)] = v.sintgrl_km_wam;
          h_sdep[static_cast<size_t>(t)] = v.sintgrl_dep;
          h_sur[static_cast<size_t>(t)] = v.sintgrl_ursell;
          h_frb[static_cast<size_t>(t)] = v.frabre_b;
          h_dx[static_cast<size_t>(t)] = v.dia_x;
          h_dkm[static_cast<size_t>(t)] = v.dcta_km;
          h_dbp[static_cast<size_t>(t)] = v.dcta_biph;
          h_dft2[static_cast<size_t>(t)] = v.dcta_ft2;
          h_ref_sigm[static_cast<size_t>(t)] = v.ref_sigm_wam;
          h_ref_biph[static_cast<size_t>(t)] = v.ref_biphas;
          h_ref_qb[static_cast<size_t>(t)] = v.ref_qbloc;
          h_ref_cons[static_cast<size_t>(t)] = v.ref_cons;
          h_ref_beta[static_cast<size_t>(t)] = v.ref_beta;
        }
      }
      src_off += w;
    }

    float *d_ef, *d_kw, *d_cgo, *d_sig, *d_uf, *d_ck, *d_sig10, *d_kmw;
    float *d_fhp, *d_ff2p, *d_ff2, *d_out_full, *d_out_froz, *d_out_flat_full, *d_out_flat_froz;
    int *d_tpt, *d_isstop;
    uint32_t* d_flags;
    CUDA_CHECK(cudaMalloc(&d_ef, h_ef.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_kw, h_kw.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_cgo, h_cgo.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_sig, static_cast<size_t>(kMsc) * 4));
    CUDA_CHECK(cudaMalloc(&d_uf, h_uf.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_ck, h_ck.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_sig10, h_sig10.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_kmw, h_kmw.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_fhp, h_fhp.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_ff2p, h_ff2p.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_ff2, h_ff2.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_tpt, h_tpt.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_isstop, h_isstop.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_flags, h_flags.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_out_full, h_ef.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_out_froz, h_ef.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_out_flat_full, h_ef.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_out_flat_froz, h_ef.size() * 4));

    CUDA_CHECK(cudaMemcpy(d_ef, h_ef.data(), h_ef.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_kw, h_kw.data(), h_kw.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_cgo, h_cgo.data(), h_cgo.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sig, hdr.spcsig, static_cast<size_t>(kMsc) * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_uf, h_uf.data(), h_uf.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ck, h_ck.data(), h_ck.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sig10, h_sig10.data(), h_sig10.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_kmw, h_kmw.data(), h_kmw.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_fhp, h_fhp.data(), h_fhp.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ff2p, h_ff2p.data(), h_ff2p.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ff2, h_ff2.data(), h_ff2.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_tpt, h_tpt.data(), h_tpt.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_isstop, h_isstop.data(), h_isstop.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_flags, h_flags.data(), h_flags.size() * 4, cudaMemcpyHostToDevice));

    const float pi2_inv = 1.0f / hdr.pi2;
    WesthuysenInputs win{d_ef, d_kw, d_cgo, d_sig, d_uf, d_ck, d_sig10, d_kmw,
                         d_fhp, d_ff2p, d_ff2, d_tpt, d_isstop, d_flags, d_out_full,
                         hdr.grav, pi2_inv, hdr.brkd, hdr.pwcap1};

    auto launch_levels = [&](auto froz_tag, float* dst) {
      constexpr bool Froz = decltype(froz_tag)::value;
      WesthuysenInputs cur = win;
      cur.out_wcap = dst;
      int off = 0;
      for (int l = 0; l < n_levels; ++l) {
        const int w = lvl_widths[static_cast<size_t>(l)] * B;
        swcap_westhuysen_level_kernel<Froz><<<w, 32>>>(cur, off, w);
        off += w;
      }
    };
    auto launch_flat = [&](auto froz_tag, float* dst) {
      constexpr bool Froz = decltype(froz_tag)::value;
      WesthuysenInputs cur = win;
      cur.out_wcap = dst;
      swcap_westhuysen_level_kernel<Froz><<<n_tasks, 32>>>(cur, 0, n_tasks);
    };

    // Part 3 buffers
    float *d_skm, *d_sdep, *d_sur, *d_frb, *d_dx, *d_dkm, *d_dbp, *d_dft2;
    float *d_osigm, *d_obiph, *d_oqb, *d_ocons, *d_obeta;
    CUDA_CHECK(cudaMalloc(&d_skm, h_skm.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_sdep, h_sdep.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_sur, h_sur.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_frb, h_frb.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_dx, h_dx.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_dkm, h_dkm.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_dbp, h_dbp.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_dft2, h_dft2.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_osigm, h_skm.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_obiph, h_skm.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_oqb, h_skm.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_ocons, h_skm.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_obeta, h_skm.size() * 4));
    CUDA_CHECK(cudaMemcpy(d_skm, h_skm.data(), h_skm.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sdep, h_sdep.data(), h_sdep.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sur, h_sur.data(), h_sur.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_frb, h_frb.data(), h_frb.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_dx, h_dx.data(), h_dx.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_dkm, h_dkm.data(), h_dkm.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_dbp, h_dbp.data(), h_dbp.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_dft2, h_dft2.data(), h_dft2.size() * 4, cudaMemcpyHostToDevice));

    PerPointDynInputs pin{d_flags, d_skm, d_sdep, d_sur, d_frb, d_dx, d_dkm, d_dbp, d_dft2,
                          d_osigm, d_obiph, d_oqb, d_ocons, d_obeta, n_tasks,
                          hdr.grav, 0.5f * hdr.pi, hdr.snlc1, hdr.snlcs1, hdr.snlcs2, hdr.snlcs3,
                          hdr.ptriad1, hdr.ptriad2, hdr.ptriad4};

    // Poison every output buffer, then execute EVERY timed launch mode once for the exact serial
    // comparison: no check below can be satisfied by stale or unwritten device memory.
    const size_t wcap_bytes = h_ef.size() * 4;
    const size_t pt_bytes = h_skm.size() * 4;
    float* const wcap_outs[4] = {d_out_full, d_out_froz, d_out_flat_full, d_out_flat_froz};
    float* const pt_outs[5] = {d_osigm, d_obiph, d_oqb, d_ocons, d_obeta};
    for (float* d : wcap_outs) CUDA_CHECK(cudaMemset(d, 0xff, wcap_bytes));
    for (float* d : pt_outs) CUDA_CHECK(cudaMemset(d, 0xff, pt_bytes));

    launch_levels(std::false_type{}, d_out_full);
    launch_levels(std::true_type{}, d_out_froz);
    if (mutant != Mutant::SkipFlat) {
      launch_flat(std::false_type{}, d_out_flat_full);
      launch_flat(std::true_type{}, d_out_flat_froz);
    }
    per_point_dyn_kernel<<<(n_tasks + 255) / 256, 256>>>(pin);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    if (mutant == Mutant::ZeroFlat) {
      CUDA_CHECK(cudaMemset(d_out_flat_full, 0, wcap_bytes));
      CUDA_CHECK(cudaMemset(d_out_flat_froz, 0, wcap_bytes));
    }

    auto read_outputs = [&](std::vector<std::vector<float>>& host) {
      host.assign(9, std::vector<float>());
      for (int i = 0; i < 4; ++i) {
        host[static_cast<size_t>(i)].resize(h_ef.size());
        CUDA_CHECK(cudaMemcpy(host[static_cast<size_t>(i)].data(), wcap_outs[i], wcap_bytes, cudaMemcpyDeviceToHost));
      }
      for (int i = 0; i < 5; ++i) {
        host[static_cast<size_t>(4 + i)].resize(h_skm.size());
        CUDA_CHECK(cudaMemcpy(host[static_cast<size_t>(4 + i)].data(), pt_outs[i], pt_bytes, cudaMemcpyDeviceToHost));
      }
    };
    std::vector<std::vector<float>> chk;
    read_outputs(chk);
    const std::vector<float>& h_out_full = chk[0];
    const std::vector<float>& h_out_froz = chk[1];
    const std::vector<float>& h_out_flat_full = chk[2];
    const std::vector<float>& h_out_flat_froz = chk[3];
    const std::vector<float>& h_osigm = chk[4];
    const std::vector<float>& h_obiph = chk[5];
    const std::vector<float>& h_oqb = chk[6];
    const std::vector<float>& h_ocons = chk[7];
    const std::vector<float>& h_obeta = chk[8];

    SliceResult sr;
    sr.flat_vs_levels_full = count_word_diffs(h_out_flat_full, h_out_full);
    sr.flat_vs_levels_froz = count_word_diffs(h_out_flat_froz, h_out_froz);
    for (int t = 0; t < n_tasks; ++t) {
      const uint32_t fl = h_flags[static_cast<size_t>(t)];
      if (fl & SWG_HAR_FLAG_SWCAP) {
        const int istop = h_isstop[static_cast<size_t>(t)];
        for (int is = 0; is < istop; ++is) {
          const uint32_t idx = static_cast<uint32_t>(t * kMsc + is);
          accum_fid(sr.fid_wcap_full, idx, h_ref_wcap[idx], f2u(h_out_full[idx]));
          accum_fid(sr.fid_wcap_froz, idx, h_ref_wcap[idx], f2u(h_out_froz[idx]));
          accum_fid(sr.fid_wcap_flat_full, idx, h_ref_wcap[idx], f2u(h_out_flat_full[idx]));
          accum_fid(sr.fid_wcap_flat_froz, idx, h_ref_wcap[idx], f2u(h_out_flat_froz[idx]));
        }
      }
      if (fl & SWG_HAR_FLAG_SINTGRL_SIGM) {
        accum_fid(sr.fid_sigm, static_cast<uint32_t>(t), h_ref_sigm[static_cast<size_t>(t)], f2u(h_osigm[static_cast<size_t>(t)]));
        accum_fid(sr.fid_combined, static_cast<uint32_t>(t), h_ref_sigm[static_cast<size_t>(t)], f2u(h_osigm[static_cast<size_t>(t)]));
      }
      if (fl & SWG_HAR_FLAG_SINTGRL_BIPH) {
        accum_fid(sr.fid_biph, static_cast<uint32_t>(t), h_ref_biph[static_cast<size_t>(t)], f2u(h_obiph[static_cast<size_t>(t)]));
        accum_fid(sr.fid_combined, static_cast<uint32_t>(t), h_ref_biph[static_cast<size_t>(t)], f2u(h_obiph[static_cast<size_t>(t)]));
      }
      if (fl & SWG_HAR_FLAG_FRABRE) {
        accum_fid(sr.fid_frabre, static_cast<uint32_t>(t), h_ref_qb[static_cast<size_t>(t)], f2u(h_oqb[static_cast<size_t>(t)]));
        accum_fid(sr.fid_combined, static_cast<uint32_t>(t), h_ref_qb[static_cast<size_t>(t)], f2u(h_oqb[static_cast<size_t>(t)]));
      }
      if (fl & SWG_HAR_FLAG_DIA) {
        accum_fid(sr.fid_dia, static_cast<uint32_t>(t), h_ref_cons[static_cast<size_t>(t)], f2u(h_ocons[static_cast<size_t>(t)]));
        accum_fid(sr.fid_combined, static_cast<uint32_t>(t), h_ref_cons[static_cast<size_t>(t)], f2u(h_ocons[static_cast<size_t>(t)]));
      }
      if (fl & SWG_HAR_FLAG_DCTA) {
        accum_fid(sr.fid_dcta, static_cast<uint32_t>(t), h_ref_beta[static_cast<size_t>(t)], f2u(h_obeta[static_cast<size_t>(t)]));
        accum_fid(sr.fid_combined, static_cast<uint32_t>(t), h_ref_beta[static_cast<size_t>(t)], f2u(h_obeta[static_cast<size_t>(t)]));
      }
    }

    // Interleaved timing (within this AOT profile)
    std::vector<double> v_fl, v_pl, v_ff, v_pf, v_dyn;
    for (int r = 0; r < repeats; ++r) {
      v_fl.push_back(time_once_ms([&]() { launch_levels(std::false_type{}, d_out_full); }, e0, e1));
      v_pl.push_back(time_once_ms([&]() { launch_levels(std::true_type{}, d_out_froz); }, e0, e1));
      v_ff.push_back(time_once_ms([&]() { launch_flat(std::false_type{}, d_out_flat_full); }, e0, e1));
      v_pf.push_back(time_once_ms([&]() { launch_flat(std::true_type{}, d_out_flat_froz); }, e0, e1));
      v_dyn.push_back(time_once_ms([&]() {
        per_point_dyn_kernel<<<(n_tasks + 255) / 256, 256>>>(pin);
      }, e0, e1));
    }
    sr.full_lvl = summarize(v_fl);
    sr.froz_lvl = summarize(v_pl);
    sr.full_flat = summarize(v_ff);
    sr.froz_flat = summarize(v_pf);
    sr.per_pt_dyn = summarize(v_dyn);

    // The timed launches must have reproduced the checked outputs word for word.
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    if (mutant == Mutant::ZeroTimed) CUDA_CHECK(cudaMemset(d_out_flat_full, 0, wcap_bytes));
    {
      std::vector<std::vector<float>> post;
      read_outputs(post);
      for (size_t i = 0; i < post.size(); ++i) sr.timed_output_diffs += count_word_diffs(post[i], chk[i]);
    }

    CUDA_CHECK(cudaFree(d_ef));
    CUDA_CHECK(cudaFree(d_kw));
    CUDA_CHECK(cudaFree(d_cgo));
    CUDA_CHECK(cudaFree(d_sig));
    CUDA_CHECK(cudaFree(d_uf));
    CUDA_CHECK(cudaFree(d_ck));
    CUDA_CHECK(cudaFree(d_sig10));
    CUDA_CHECK(cudaFree(d_kmw));
    CUDA_CHECK(cudaFree(d_fhp));
    CUDA_CHECK(cudaFree(d_ff2p));
    CUDA_CHECK(cudaFree(d_ff2));
    CUDA_CHECK(cudaFree(d_tpt));
    CUDA_CHECK(cudaFree(d_isstop));
    CUDA_CHECK(cudaFree(d_flags));
    CUDA_CHECK(cudaFree(d_out_full));
    CUDA_CHECK(cudaFree(d_out_froz));
    CUDA_CHECK(cudaFree(d_out_flat_full));
    CUDA_CHECK(cudaFree(d_out_flat_froz));
    CUDA_CHECK(cudaFree(d_skm));
    CUDA_CHECK(cudaFree(d_sdep));
    CUDA_CHECK(cudaFree(d_sur));
    CUDA_CHECK(cudaFree(d_frb));
    CUDA_CHECK(cudaFree(d_dx));
    CUDA_CHECK(cudaFree(d_dkm));
    CUDA_CHECK(cudaFree(d_dbp));
    CUDA_CHECK(cudaFree(d_dft2));
    CUDA_CHECK(cudaFree(d_osigm));
    CUDA_CHECK(cudaFree(d_obiph));
    CUDA_CHECK(cudaFree(d_oqb));
    CUDA_CHECK(cudaFree(d_ocons));
    CUDA_CHECK(cudaFree(d_obeta));
    return sr;
  };

  auto b1 = run_batch(1);
  auto b8 = run_batch(8);

  auto print_fid = [](const char* label, const FidelitySummary& f) {
    std::printf("  %-18s n=%8llu mismatch=%8llu max_ulp=%2u max_rel=%.3e",
                label,
                static_cast<unsigned long long>(f.count),
                static_cast<unsigned long long>(f.mismatches),
                f.max_ulp, f.max_rel_err);
    if (f.mismatches > 0) {
      std::printf(" [first@%u ref=0x%08x got=0x%08x]", f.first_bad_idx, f.first_bad_ref, f.first_bad_got);
    }
    if (f.unwritten > 0) std::printf(" [unwritten=%llu]", static_cast<unsigned long long>(f.unwritten));
    std::printf("\n");
  };
  auto print_slice = [&](int B, const SliceResult& s) {
    std::printf("\n=== Real Haringvliet Iter-2 Replay (%s AOT, B=%d, %d visits, %d levels) ===\n",
                SWG_MATH_PROFILE_ID, B, n_har_visits * B, n_levels);
    print_fid("WCAP.full", s.fid_wcap_full);
    print_fid("WCAP.frozenP", s.fid_wcap_froz);
    print_fid("WCAP.flat.full", s.fid_wcap_flat_full);
    print_fid("WCAP.flat.frozenP", s.fid_wcap_flat_froz);
    print_fid("SINTGRL.sigm_wam", s.fid_sigm);
    print_fid("SINTGRL.biphas", s.fid_biph);
    print_fid("FRABRE.qbloc", s.fid_frabre);
    print_fid("SWSNL2.cons", s.fid_dia);
    print_fid("SWDCTA.beta", s.fid_dcta);
    print_fid("COMBINED.per_pt", s.fid_combined);
    std::printf("  %d-level WCAP (ms/iter): full=%.4f frozenP=%.4f\n",
                n_levels, s.full_lvl.median_ms, s.froz_lvl.median_ms);
    std::printf("  flat-res WCAP  (ms/iter): full=%.4f frozenP=%.4f\n",
                s.full_flat.median_ms, s.froz_flat.median_ms);
    std::printf("  SINTGRL+FRABRE+DIA+DCTA (ms/iter): %.4f\n", s.per_pt_dyn.median_ms);
    std::printf("  flat_vs_levels word diffs: full=%llu frozenP=%llu; timed_output word diffs=%llu\n",
                static_cast<unsigned long long>(s.flat_vs_levels_full),
                static_cast<unsigned long long>(s.flat_vs_levels_froz),
                static_cast<unsigned long long>(s.timed_output_diffs));
  };
  print_slice(1, b1);
  print_slice(8, b8);

  // ---- Verdict (computed before the JSON is written; the JSON carries it) ----
  uint64_t serial_mismatch = 0, flat_vs_levels = 0, unwritten = 0, timed_diffs = 0, count_errors = 0;
  {
    const struct { const SliceResult* s; uint64_t B; } batches[] = {{&b1, 1}, {&b8, 8}};
    for (const auto& bt : batches) {
      const SliceResult& s = *bt.s;
      const FidelitySummary* all[] = {&s.fid_wcap_full, &s.fid_wcap_froz, &s.fid_wcap_flat_full,
                                      &s.fid_wcap_flat_froz, &s.fid_sigm, &s.fid_biph, &s.fid_frabre,
                                      &s.fid_dia, &s.fid_dcta};
      for (const FidelitySummary* f : all) {
        serial_mismatch += f->mismatches;
        unwritten += f->unwritten;
      }
      flat_vs_levels += s.flat_vs_levels_full + s.flat_vs_levels_froz;
      timed_diffs += s.timed_output_diffs;
      // Every flagged visit (and every WCAP word below ISSTOP) must have been compared, B times.
      const struct { const FidelitySummary* f; uint64_t want; } counts[] = {
          {&s.fid_wcap_full, cnt_swcap_words}, {&s.fid_wcap_froz, cnt_swcap_words},
          {&s.fid_wcap_flat_full, cnt_swcap_words}, {&s.fid_wcap_flat_froz, cnt_swcap_words},
          {&s.fid_sigm, cnt_sigm}, {&s.fid_biph, cnt_biph}, {&s.fid_frabre, cnt_frabre},
          {&s.fid_dia, cnt_dia}, {&s.fid_dcta, cnt_dcta},
          {&s.fid_combined, cnt_sigm + cnt_biph + cnt_frabre + cnt_dia + cnt_dcta}};
      for (const auto& c : counts) {
        if (c.f->count != c.want * bt.B || c.f->count == 0) ++count_errors;
      }
    }
  }
  bool pass = (flat_vs_levels == 0 && unwritten == 0 && timed_diffs == 0 && count_errors == 0);
  if constexpr (Profile::is_strict) {
    if (serial_mismatch != 0) pass = false;
  }

  if (!json_out.empty()) {
    FILE* f = std::fopen(json_out.c_str(), "w");
    if (!f) {
      std::fprintf(stderr, "ERROR: cannot write %s\n", json_out.c_str());
      return 2;
    }
    auto dump_st = [&](const char* k, const Stats& s, bool comma) {
      std::fprintf(f, "      \"%s\": {\"median_ms\": %.6f, \"iqr_ms\": %.6f, \"min_ms\": %.6f, \"max_ms\": %.6f}%s\n",
                   k, s.median_ms, s.iqr_ms, s.min_ms, s.max_ms, comma ? "," : "");
    };
    auto dump_fid = [&](const char* k, const FidelitySummary& fd, bool comma) {
      std::fprintf(f,
                   "      \"%s\": {\"count\": %llu, \"mismatches\": %llu, \"nan_vs_num\": %llu, "
                   "\"unwritten\": %llu, \"max_ulp\": %u, \"max_rel_err\": %.6e}%s\n",
                   k,
                   static_cast<unsigned long long>(fd.count),
                   static_cast<unsigned long long>(fd.mismatches),
                   static_cast<unsigned long long>(fd.nan_vs_num),
                   static_cast<unsigned long long>(fd.unwritten),
                   fd.max_ulp, fd.max_rel_err, comma ? "," : "");
    };
    auto dump_batch = [&](const char* label, const SliceResult& s, bool comma) {
      std::fprintf(f, "    \"%s\": {\n", label);
      dump_fid("fid_wcap_full_vs_serial", s.fid_wcap_full, true);
      dump_fid("fid_wcap_frozenP_vs_serial", s.fid_wcap_froz, true);
      dump_fid("fid_wcap_flat_full_vs_serial", s.fid_wcap_flat_full, true);
      dump_fid("fid_wcap_flat_frozenP_vs_serial", s.fid_wcap_flat_froz, true);
      std::fprintf(f, "      \"flat_vs_levels_word_diffs\": {\"full\": %llu, \"frozenP\": %llu},\n",
                   static_cast<unsigned long long>(s.flat_vs_levels_full),
                   static_cast<unsigned long long>(s.flat_vs_levels_froz));
      std::fprintf(f, "      \"timed_output_word_diffs\": %llu,\n",
                   static_cast<unsigned long long>(s.timed_output_diffs));
      dump_fid("fid_sintgrl_sigm_vs_serial", s.fid_sigm, true);
      dump_fid("fid_sintgrl_biph_vs_serial", s.fid_biph, true);
      dump_fid("fid_frabre_vs_serial", s.fid_frabre, true);
      dump_fid("fid_dia_vs_serial", s.fid_dia, true);
      dump_fid("fid_dcta_vs_serial", s.fid_dcta, true);
      dump_fid("fid_combined_per_pt_vs_serial", s.fid_combined, true);
      dump_st("swcap_levels_full", s.full_lvl, true);
      dump_st("swcap_levels_frozenP", s.froz_lvl, true);
      dump_st("swcap_flat_full", s.full_flat, true);
      dump_st("swcap_flat_frozenP", s.froz_flat, true);
      dump_st("sintgrl_frabre_dia_dcta", s.per_pt_dyn, false);
      std::fprintf(f, "    }%s\n", comma ? "," : "");
    };
    std::fprintf(f, "{\n");
    std::fprintf(f, "  \"profile\": \"%s\",\n", SWG_MATH_PROFILE_ID);
    std::fprintf(f, "  \"device\": \"%s\",\n", prop.name);
    std::fprintf(f, "  \"sm\": \"sm_%d%d\",\n", prop.major, prop.minor);
    std::fprintf(f, "  \"repeats\": %d,\n", repeats);
    std::fprintf(f, "  \"mutant\": \"%s\",\n", mutant_name(mutant));
    std::fprintf(f, "  \"verdict\": \"%s\",\n", pass ? "PASS" : "FAIL");
    std::fprintf(f, "  \"checks\": {\"serial_mismatch\": %llu, \"flat_vs_levels\": %llu, \"unwritten\": %llu, \"timed_diffs\": %llu, \"count_errors\": %llu},\n",
                 static_cast<unsigned long long>(serial_mismatch),
                 static_cast<unsigned long long>(flat_vs_levels),
                 static_cast<unsigned long long>(unwritten),
                 static_cast<unsigned long long>(timed_diffs),
                 static_cast<unsigned long long>(count_errors));
    std::fprintf(f, "  \"replay_real_haringvliet\": {\"msc\": %d, \"levels\": %d, \"visits\": %d, \"swcap_words\": %llu, \"swcap_active\": %llu, \"sintgrl_sigm_active\": %llu, \"sintgrl_biph_active\": %llu, \"frabre_active\": %llu, \"dia_active\": %llu, \"dcta_active\": %llu},\n",
                 kMsc, n_levels, n_har_visits,
                 static_cast<unsigned long long>(cnt_swcap_words),
                 static_cast<unsigned long long>(cnt_swcap),
                 static_cast<unsigned long long>(cnt_sigm),
                 static_cast<unsigned long long>(cnt_biph),
                 static_cast<unsigned long long>(cnt_frabre),
                 static_cast<unsigned long long>(cnt_dia),
                 static_cast<unsigned long long>(cnt_dcta));
    std::fprintf(f, "  \"throughput_s_per_op\": {\n");
    std::fprintf(f, "    \"tanhf\": %.6e, \"powf\": %.6e, \"expf\": %.6e, \"logf\": %.6e, \"sinf\": %.6e\n",
                 spo_tanh, spo_pow, spo_exp, spo_log, spo_sin);
    std::fprintf(f, "  },\n");
    std::fprintf(f, "  \"haringvliet_slice\": {\n");
    dump_batch("B1", b1, true);
    dump_batch("B8", b8, false);
    std::fprintf(f, "  }\n}\n");
    if (std::fclose(f) != 0) {
      std::fprintf(stderr, "ERROR: cannot write %s\n", json_out.c_str());
      return 2;
    }
  }

  CUDA_CHECK(cudaEventDestroy(e0));
  CUDA_CHECK(cudaEventDestroy(e1));

  std::printf("RESULT=%s (profile=%s mutant=%s serial_mismatch=%llu flat_vs_levels=%llu unwritten=%llu "
              "timed_diffs=%llu count_errors=%llu)\n",
              pass ? "PASS" : "FAIL", SWG_MATH_PROFILE_ID, mutant_name(mutant),
              static_cast<unsigned long long>(serial_mismatch),
              static_cast<unsigned long long>(flat_vs_levels),
              static_cast<unsigned long long>(unwritten),
              static_cast<unsigned long long>(timed_diffs),
              static_cast<unsigned long long>(count_errors));
  if (!pass) {
    std::fprintf(stderr, "ERROR: %s AOT build failed the Haringvliet replay checks (see RESULT line)\n",
                 SWG_MATH_PROFILE_ID);
    return 1;
  }
  return 0;
}
