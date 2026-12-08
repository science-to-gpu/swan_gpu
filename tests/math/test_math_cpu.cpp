// CPU exhaustive 2^32 unary + recorded/stress bivariate math verification, frozen-table
// contract regressions & genuine 1-ULP mutant tests (lane m1b-math, design §2 NUMERIC, ADR-0004 §3).
// Oracle-recorded arguments come per deck (`--deck=<label>:<dir>`); every hot call site must be present
// in EACH deck that executes it (`--require-deck-site=<label>:<fn>:0x<off>:<min>`, deck_sites.h).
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

struct ArgRecF32 {
  uint32_t site_off;
  uint32_t a_bits;
  uint32_t b_bits;
  uint32_t r_bits;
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

enum class Mutant {
  None,
  Table1Ulp,
  NanToZero,
  NegZeroFlip,
};

inline uint64_t mix64(uint64_t z) {
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

struct UnaryStats {
  uint64_t total = 0;
  uint64_t exact_mismatches = 0;      // non-NaN bit mismatches (incl. signed zero)
  uint64_t nan_vs_num = 0;            // one is NaN and the other is not
  uint64_t signed_zero_mismatch = 0;  // +0 vs -0
  uint64_t nan_payload_diff = 0;      // both NaN, different raw 32-bit patterns
  uint32_t max_ulp = 0;
  uint64_t hash_ref = 0ULL;           // raw 32-bit hash (ZERO NaN canonicalization)
  uint64_t hash_got = 0ULL;           // raw 32-bit hash (ZERO NaN canonicalization)
  uint32_t first_bad_in = 0;
  uint32_t first_bad_ref = 0;
  uint32_t first_bad_got = 0;
};

inline void record_cmp(UnaryStats& st, uint32_t in_bits, uint32_t ref_u, uint32_t got_u) {
  ++st.total;
  // Raw 32-bit hashing: NO NaN canonicalization.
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
  }
}

inline uint32_t apply_mutant(uint32_t /*in_u*/, uint32_t got_u, Mutant m) {
  if (m == Mutant::None || m == Mutant::Table1Ulp) return got_u;
  if (m == Mutant::NanToZero) {
    if (is_nan_u32(got_u)) return 0x00000000u;
  } else if (m == Mutant::NegZeroFlip) {
    if (got_u == 0x80000000u) return 0x00000000u;
  }
  return got_u;
}

template <typename RefFn, typename GotFn>
UnaryStats run_unary_exhaustive(RefFn ref_fn,
                                GotFn got_fn,
                                int n_threads,
                                bool quick,
                                Mutant mutant) {
  const uint64_t total_n = quick ? (1ULL << 20) : (1ULL << 32);
  const uint64_t step = quick ? (1ULL << 12) : 1ULL;
  if (quick) {
    UnaryStats st;
    const uint32_t specials[] = {
      0x00000000u, 0x80000000u, 0x00000001u, 0x80000001u, 0x007fffffu, 0x807fffffu,
      0x00800000u, 0x80800000u, 0x33000000u, 0xb3000000u, 0x39000000u, 0xb9000000u,
      0x3f800000u, 0xbf800000u, 0x3fc00000u, 0x41102cb3u, 0xc1102cb3u, 0x42b17217u,
      0x42b17218u, 0xc2ce8ecfu, 0xc2ce8ed0u, 0xc2cff1b4u, 0xc2cff1b5u, 0x42f00000u,
      0xc2f00000u, 0x4b000000u, 0x7f7fffffu, 0xff7fffffu, 0x7f800000u, 0xff800000u,
      0x7fc00000u, 0xffc00000u, 0x7fc12345u, 0xffc12345u, 0x7f800001u, 0x7f812345u,
      0xff812345u, 0x7fffffffu, 0xffffffffu,
    };
    for (uint32_t u : specials) {
      float x = u2f(u);
      uint32_t ru = f2u(ref_fn(x));
      uint32_t gu = apply_mutant(u, f2u(got_fn(x)), mutant);
      record_cmp(st, u, ru, gu);
    }
    for (uint64_t k = 0; k < total_n; ++k) {
      uint32_t u = static_cast<uint32_t>(k * step);
      float x = u2f(u);
      uint32_t ru = f2u(ref_fn(x));
      uint32_t gu = apply_mutant(u, f2u(got_fn(x)), mutant);
      record_cmp(st, u, ru, gu);
    }
    return st;
  }

  std::vector<UnaryStats> partial(static_cast<size_t>(n_threads));
  std::vector<std::thread> threads;
  const uint64_t chunk = (uint64_t{1} << 32) / static_cast<uint64_t>(n_threads);
  for (int t = 0; t < n_threads; ++t) {
    uint64_t lo = static_cast<uint64_t>(t) * chunk;
    uint64_t hi = (t + 1 == n_threads) ? (uint64_t{1} << 32) : (lo + chunk);
    threads.emplace_back([&, t, lo, hi]() {
      UnaryStats local;
      for (uint64_t v = lo; v < hi; ++v) {
        uint32_t u = static_cast<uint32_t>(v);
        float x = u2f(u);
        uint32_t ru = f2u(ref_fn(x));
        uint32_t gu = apply_mutant(u, f2u(got_fn(x)), mutant);
        record_cmp(local, u, ru, gu);
      }
      partial[static_cast<size_t>(t)] = local;
    });
  }
  for (auto& th : threads) th.join();

  UnaryStats merged;
  for (int t = 0; t < n_threads; ++t) {
    const auto& p = partial[static_cast<size_t>(t)];
    if (merged.exact_mismatches == 0 && merged.nan_vs_num == 0 && merged.nan_payload_diff == 0 &&
        (p.exact_mismatches > 0 || p.nan_vs_num > 0 || p.nan_payload_diff > 0)) {
      merged.first_bad_in = p.first_bad_in;
      merged.first_bad_ref = p.first_bad_ref;
      merged.first_bad_got = p.first_bad_got;
    }
    merged.total += p.total;
    merged.exact_mismatches += p.exact_mismatches;
    merged.nan_vs_num += p.nan_vs_num;
    merged.signed_zero_mismatch += p.signed_zero_mismatch;
    merged.nan_payload_diff += p.nan_payload_diff;
    if (p.max_ulp > merged.max_ulp) merged.max_ulp = p.max_ulp;
    merged.hash_ref += p.hash_ref;
    merged.hash_got += p.hash_got;
  }
  return merged;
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

// Oracle-recorded unary arguments of every deck vs the recorded oracle result bits (FAIL CLOSED on a
// missing/empty file). Raw 32-bit equality like the exhaustive sweep.
template <typename GotFn>
UnaryStats test_recorded_unary(const char* fn,
                               GotFn got_fn,
                               const std::vector<Deck>& decks,
                               Mutant mutant,
                               bool& io_ok,
                               DeckSiteCounts& site_counts) {
  UnaryStats st;
  for (const auto& deck : decks) {
    std::vector<ArgRecF32> recs;
    if (!read_recorded_f32_strict(deck.dir + "/" + fn + ".bin", recs)) {
      io_ok = false;
      continue;
    }
    auto& deck_sites = site_counts[deck.label][fn];
    for (const auto& rec : recs) {
      ++deck_sites[rec.site_off];
      const uint32_t gu = apply_mutant(rec.a_bits, f2u(got_fn(u2f(rec.a_bits))), mutant);
      record_cmp(st, rec.a_bits, rec.r_bits, gu);
    }
  }
  return st;
}

UnaryStats test_powf_stress(const std::vector<Deck>& decks,
                            Mutant mutant,
                            bool& io_ok,
                            DeckSiteCounts& site_counts) {
  UnaryStats st;
  io_ok = true;

  // 1. Special, NaN-payload, parity-near-2^23/2^24 & edge value Cartesian product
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
      float x = u2f(ux), y = u2f(uy);
      uint32_t ru = f2u(std::pow(x, y));
      // Genuine 1 binary64 ULP perturbation (1ULL, NOT bit 29!)
      float got = (mutant == Mutant::Table1Ulp)
                      ? swg::math::strict::powf_impl<1ULL>(x, y)
                      : swg::math::strict::powf(x, y);
      uint32_t gu = apply_mutant(ux, f2u(got), mutant);
      record_cmp(st, ux, ru, gu);
    }
  }

  // Exact 1-binary64-ULP witness for kPowfLog2c[3]: flipping bit 0 (1ULL) shifts output by 1 f32 ULP.
  // Use volatile to prevent GCC from constant-folding std::pow via MPFR instead of calling glibc libm.
  {
    const volatile uint32_t vwx = 0x3f4b161eu;
    const volatile uint32_t vwy = 0xba836786u;
    const uint32_t wx = vwx;
    const uint32_t wy = vwy;
    const float x = u2f(wx), y = u2f(wy);
    const uint32_t ru = f2u(std::pow(x, y));
    const float got = (mutant == Mutant::Table1Ulp)
                          ? swg::math::strict::powf_impl<1ULL>(x, y)
                          : swg::math::strict::powf(x, y);
    record_cmp(st, wx, ru, apply_mutant(wx, f2u(got), mutant));
  }

  // 2. Dense Westhuysen / DCTA / WNDPAR / overflow / underflow stress grid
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
      int yi = static_cast<int>(next_u32() % 41u) - 20;
      y = static_cast<float>(yi);
    } else {
      x = u2f(next_u32() & 0x7f7fffffu);
      y = u2f((next_u32() & 0x42ffffffu) | ((next_u32() & 1u) << 31));
    }
    uint32_t ru = f2u(std::pow(x, y));
    float got = (mutant == Mutant::Table1Ulp)
                    ? swg::math::strict::powf_impl<1ULL>(x, y)
                    : swg::math::strict::powf(x, y);
    uint32_t gu = apply_mutant(f2u(x), f2u(got), mutant);
    record_cmp(st, f2u(x), ru, gu);
  }

  // 3. Oracle-recorded Haringvliet & Canairy powf arguments (FAIL CLOSED on missing/empty file)
  for (const auto& deck : decks) {
    std::vector<ArgRecF32> recs;
    if (!read_recorded_f32_strict(deck.dir + "/powf.bin", recs)) {
      io_ok = false;
      continue;
    }
    auto& deck_sites = site_counts[deck.label]["powf"];
    for (const auto& rec : recs) {
      ++deck_sites[rec.site_off];
      float x = u2f(rec.a_bits), y = u2f(rec.b_bits);
      float got = (mutant == Mutant::Table1Ulp)
                      ? swg::math::strict::powf_impl<1ULL>(x, y)
                      : swg::math::strict::powf(x, y);
      uint32_t gu = apply_mutant(rec.a_bits, f2u(got), mutant);
      record_cmp(st, rec.a_bits, rec.r_bits, gu);
    }
  }
  return st;
}

UnaryStats test_powi() {
  UnaryStats st;
  const uint32_t bases_u[] = {
    0x00000000u, 0x80000000u, 0x3f800000u, 0xbf800000u, f2u(1.09999907f), f2u(10.0f),
    f2u(0.37f), f2u(-2.5f), f2u(1e-10f), f2u(1e10f), 0x7f800000u, 0xff800000u,
    0x7fc12345u, 0xffc12345u, 0x7f812345u, 0xff812345u,
  };
  for (uint32_t ux : bases_u) {
    float x = u2f(ux);
    for (int n = -8; n <= 8; ++n) {
      float ref = __builtin_powif(x, n);
      float got = swg::math::strict::powi(x, n);
      record_cmp(st, ux, f2u(ref), f2u(got));
    }
  }
  return st;
}

bool run_contract_and_frozen_regressions(Mutant mutant) {
  bool ok = true;

  // 1. Signed-zero ULP distance ordering regression (MEDIUM 10)
  const uint32_t d_neg = ulp_dist_f32(0x80000001u, 0x80000000u);  // -minsub vs -0.0f
  const uint32_t d_pos = ulp_dist_f32(0x00000001u, 0x00000000u);  // +minsub vs +0.0f
  const uint32_t d_cross = ulp_dist_f32(0x80000001u, 0x00000001u);  // -minsub vs +minsub
  if (d_neg != 1u || d_pos != 1u || d_cross != 2u) {
    std::fprintf(stderr, "FAIL: ulp_dist_f32 signed-zero ordering (%u, %u, %u)\n",
                 d_neg, d_pos, d_cross);
    ok = false;
  }

  // 2. WCAP exact rounding order witness (BLOCKER 1 — Haringvliet 10th bin, swancom2.ftn:2590)
  // Serial swcap_ 0xcd07a/0xcd07e computes (a * pow) * fac2 == 0x38d0548b, NOT a * (pow * fac2) == 0x38d0548c.
  {
    const float a_prod = 0.00011104567965958267f;  // FBR * PWCAP(1) * FAC1
    const float pow_v = 1.0095551013946533f;       // (FAC2/SPCSIG)**(P/2 - 1)
    const float fac2 = 0.8861163258552551f;        // SQRT(GRAV*KWAVE)
    // Pass fbr=1, pwcap1=a_prod, fac1=1 so t1_0*t1_1 == a_prod exactly, tail == 0.0f.
    const float got = swg::math::frozen::eval_westhuysen_wcap_ordered(
        1.0f, a_prod, 1.0f, pow_v, fac2, 0.0f, 1.0f, 1.0f, 1.0f);
    const float regrouped = a_prod * (pow_v * fac2);
    const uint32_t u_got = f2u(got);
    const uint32_t u_reg = f2u(regrouped);
    if (u_got != 0x38d0548bu || u_reg != 0x38d0548cu) {
      std::fprintf(stderr, "FAIL: WCAP rounding witness got=0x%08x (want 0x38d0548b) reg=0x%08x\n",
                   u_got, u_reg);
      ok = false;
    }
  }

  // 3. Westhuysen P freeze allowlist negative tests (BLOCKER 2)
  // Allowed: ONLY IWIND=5 (Yan) with IDRAG in {1, 2, 4}.
  for (int idrag : {1, 2, 4}) {
    if (!swg::math::frozen::can_freeze_westhuysen_p(5, idrag)) {
      std::fprintf(stderr, "FAIL: allowlist rejected proved (5, %d)\n", idrag);
      ok = false;
    }
  }
  // Refused: IWIND=4 (Janssen live USTAR!), IWIND=3 (Snyder), IWIND=0,1,2,8,99, and IDRAG=3,5,6!
  const int bad_pairs[][2] = {
    {4, 1}, {4, 2}, {4, 4}, {4, 3}, {4, 5}, {4, 6},  // Janssen (BLOCKER 2!)
    {3, 1}, {3, 2}, {3, 4},                           // Snyder
    {5, 3}, {5, 5}, {5, 6}, {5, 0}, {5, 7}, {5, -1},  // Live/unknown drag
    {0, 1}, {1, 1}, {2, 1}, {8, 4}, {-1, 1}, {99, 1}, // Unproved IWIND
  };
  for (const auto& pair : bad_pairs) {
    float dummy_in[1] = {1.0f};
    float out_hp[1] = {0.0f}, out_pow[1] = {0.0f}, out_f2[1] = {0.0f};
    const bool allowed = swg::math::frozen::can_freeze_westhuysen_p(pair[0], pair[1]);
    const bool built = swg::math::frozen::build_westhuysen_p_tables(
        pair[0], pair[1], 1, 1, 9.81f, dummy_in, dummy_in, dummy_in, out_hp, out_pow, out_f2);
    if (allowed || built) {
      std::fprintf(stderr, "FAIL: allowlist failed to refuse (IWIND=%d, IDRAG=%d)\n",
                   pair[0], pair[1]);
      ok = false;
    }
  }

  // 4. SBOT KD=0 (+Inf), KD=-0.5 (finite positive), KD=10 (0), DEP2=0 (dry 0) (MEDIUM 7)
  {
    const float kw[4] = {0.0f, -0.5f, 10.0f, 1.0f};
    const float dep[4] = {1.0f, 1.0f, 1.0f, 0.0f};
    const float sig[1] = {1.0f};
    float out[4] = {};
    swg::math::frozen::build_sbot_sig_over_sinh_sq(4, 1, kw, dep, sig, out);
    const float expect_neg = (1.0f / std::sinh(-0.5f)) * (1.0f / std::sinh(-0.5f));
    if (f2u(out[0]) != 0x7f800000u || f2u(out[1]) != f2u(expect_neg) ||
        f2u(out[2]) != 0x00000000u || f2u(out[3]) != 0x00000000u) {
      std::fprintf(stderr, "FAIL: SBOT edge regression got=(0x%08x, 0x%08x, 0x%08x, 0x%08x)\n",
                   f2u(out[0]), f2u(out[1]), f2u(out[2]), f2u(out[3]));
      ok = false;
    }
  }

  // 5. Frozen SINTGRL table + genuine 1-binary32-ULP mutant check
  {
    float kw[2] = {0.5f, 2.0f};
    float dep[1] = {4.0f};
    float sh2[2] = {}, th2[2] = {};
    swg::math::frozen::build_sintgrl_kd_tables(1, 2, kw, dep, sh2, th2);
    if (mutant == Mutant::Table1Ulp) sh2[0] = u2f(f2u(sh2[0]) ^ 1u);
    if (f2u(sh2[0]) != f2u(std::sinh(2.0f) * std::sinh(2.0f)) ||
        f2u(th2[1]) != f2u(std::tanh(8.0f) * std::tanh(8.0f))) {
      ok = false;
    }
  }

  return ok;
}

void print_stats(const char* name, const UnaryStats& st) {
  std::printf(
      "%-12s total=%llu exact_mismatch=%llu nan_vs_num=%llu negzero_mismatch=%llu "
      "nan_payload_diff=%llu max_ulp=%u hash_ref=0x%016llx hash_got=0x%016llx\n",
      name,
      static_cast<unsigned long long>(st.total),
      static_cast<unsigned long long>(st.exact_mismatches),
      static_cast<unsigned long long>(st.nan_vs_num),
      static_cast<unsigned long long>(st.signed_zero_mismatch),
      static_cast<unsigned long long>(st.nan_payload_diff),
      st.max_ulp,
      static_cast<unsigned long long>(st.hash_ref),
      static_cast<unsigned long long>(st.hash_got));
  if (st.exact_mismatches > 0 || st.nan_vs_num > 0 || st.nan_payload_diff > 0) {
    std::printf("  FIRST_BAD: in=0x%08x (%g) ref=0x%08x (%g) got=0x%08x (%g)\n",
                st.first_bad_in, u2f(st.first_bad_in),
                st.first_bad_ref, u2f(st.first_bad_ref),
                st.first_bad_got, u2f(st.first_bad_got));
  }
}

}  // namespace

int main(int argc, char** argv) {
  bool quick = false;
  int threads = 2;
  Mutant mutant = Mutant::None;
  std::vector<Deck> decks;
  std::vector<DeckSiteReq> site_reqs;

  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--quick") quick = true;
    else if (a.rfind("--threads=", 0) == 0) threads = std::max(1, std::atoi(a.c_str() + 10));
    else if (a == "--mutant=table1ulp") mutant = Mutant::Table1Ulp;
    else if (a == "--mutant=nan_to_zero") mutant = Mutant::NanToZero;
    else if (a == "--mutant=negzero_flip") mutant = Mutant::NegZeroFlip;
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

  auto s_tanh = run_unary_exhaustive(
      [](float x) { return std::tanh(x); },
      [](float x) { return swg::math::strict::tanhf(x); },
      threads, quick, mutant);
  auto s_exp = run_unary_exhaustive(
      [](float x) { return std::exp(x); },
      [](float x) { return swg::math::strict::expf(x); },
      threads, quick, mutant);
  auto s_log = run_unary_exhaustive(
      [](float x) { return std::log(x); },
      [](float x) { return swg::math::strict::logf(x); },
      threads, quick, mutant);
  auto s_sin = run_unary_exhaustive(
      [](float x) { return std::sin(x); },
      [](float x) { return swg::math::strict::sinf(x); },
      threads, quick, mutant);

  bool io_ok = true;
  DeckSiteCounts site_counts;  // deck -> fn -> site -> records (never summed across decks)
  auto s_pow = test_powf_stress(decks, mutant, io_ok, site_counts);
  auto s_powi = test_powi();
  auto r_tanh = test_recorded_unary(
      "tanhf", [](float x) { return swg::math::strict::tanhf(x); }, decks, mutant, io_ok, site_counts);
  auto r_exp = test_recorded_unary(
      "expf", [](float x) { return swg::math::strict::expf(x); }, decks, mutant, io_ok, site_counts);
  auto r_log = test_recorded_unary(
      "logf", [](float x) { return swg::math::strict::logf(x); }, decks, mutant, io_ok, site_counts);
  auto r_sin = test_recorded_unary(
      "sinf", [](float x) { return swg::math::strict::sinf(x); }, decks, mutant, io_ok, site_counts);

  print_stats("strict.tanhf", s_tanh);
  print_stats("strict.expf", s_exp);
  print_stats("strict.logf", s_log);
  print_stats("strict.sinf", s_sin);
  print_stats("strict.powf", s_pow);
  print_stats("strict.powi", s_powi);
  if (!decks.empty()) {
    print_stats("rec.tanhf", r_tanh);
    print_stats("rec.expf", r_exp);
    print_stats("rec.logf", r_log);
    print_stats("rec.sinf", r_sin);
  }

  if (!io_ok) {
    std::printf("RESULT=IO_ERROR\n");
    return 2;
  }

  // Fail closed if any required hot site is missing or below its minimum in ANY ONE deck.
  if (!swg_math_test::check_deck_sites(site_reqs, site_counts)) {
    std::printf("RESULT=SITE_COVERAGE_FAIL\n");
    return 2;
  }

  const bool frozen_ok = run_contract_and_frozen_regressions(mutant);
  std::printf("frozen_tables_ok=%d\n", frozen_ok ? 1 : 0);

  const uint64_t exact_bad = s_tanh.exact_mismatches + s_exp.exact_mismatches +
                             s_log.exact_mismatches + s_sin.exact_mismatches +
                             s_pow.exact_mismatches + s_powi.exact_mismatches +
      r_tanh.exact_mismatches + r_exp.exact_mismatches + r_log.exact_mismatches + r_sin.exact_mismatches;
  const uint64_t nan_num_bad = s_tanh.nan_vs_num + s_exp.nan_vs_num +
                               s_log.nan_vs_num + s_sin.nan_vs_num +
                               s_pow.nan_vs_num + s_powi.nan_vs_num +
      r_tanh.nan_vs_num + r_exp.nan_vs_num + r_log.nan_vs_num + r_sin.nan_vs_num;
  const uint64_t nan_pay_bad = s_tanh.nan_payload_diff + s_exp.nan_payload_diff +
                               s_log.nan_payload_diff + s_sin.nan_payload_diff +
                               s_pow.nan_payload_diff + s_powi.nan_payload_diff +
      r_tanh.nan_payload_diff + r_exp.nan_payload_diff + r_log.nan_payload_diff + r_sin.nan_payload_diff;
  const uint64_t neg0_bad = s_tanh.signed_zero_mismatch + s_exp.signed_zero_mismatch +
                            s_log.signed_zero_mismatch + s_sin.signed_zero_mismatch +
                            s_pow.signed_zero_mismatch + s_powi.signed_zero_mismatch +
      r_tanh.signed_zero_mismatch + r_exp.signed_zero_mismatch + r_log.signed_zero_mismatch + r_sin.signed_zero_mismatch;
  const uint64_t bad = exact_bad + nan_num_bad + nan_pay_bad;

  if (bad > 0 || !frozen_ok) {
    std::printf("RESULT=FAIL (bad=%llu exact=%llu nan_vs_num=%llu nan_payload=%llu neg0=%llu frozen_ok=%d)\n",
                static_cast<unsigned long long>(bad),
                static_cast<unsigned long long>(exact_bad),
                static_cast<unsigned long long>(nan_num_bad),
                static_cast<unsigned long long>(nan_pay_bad),
                static_cast<unsigned long long>(neg0_bad),
                frozen_ok ? 1 : 0);
    return 1;
  }
  std::printf("RESULT=PASS\n");
  return 0;
}
