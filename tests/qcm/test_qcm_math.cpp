// Bit-exact verification of single-source QCM libm ports (cosf, sinhf, atan2f in src/phys/qcm/qcm_math.h)
// against host glibc libm (lane stage2-qcm-gen4, M-S2D).
// Modes:
//   --quick       structured edge + exponent-band + 2M PRNG sweep + live mutant kills (< 1 s; ctest default)
//   --exhaustive  full 2^32 check for cosf & sinhf + 16M PRNG check for atan2f + live mutant kills
//   --json <path> write structured evidence JSON
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

#include "phys/qcm/qcm_math.h"

namespace {

namespace mq = swg::phys::qcm::mathq;

uint32_t f2u(float x) {
  uint32_t u = 0;
  std::memcpy(&u, &x, sizeof(u));
  return u;
}

float u2f(uint32_t u) {
  float x = 0.0f;
  std::memcpy(&x, &u, sizeof(x));
  return x;
}

bool bits_eq(float a, float b) {
  if (std::isnan(a) && std::isnan(b)) return true;
  return f2u(a) == f2u(b);
}

struct Stat {
  uint64_t tested = 0;
  uint64_t mismatches = 0;
  uint32_t first_x = 0, first_y = 0, first_got = 0, first_ref = 0;
};

void check_unary(bool is_sinh, uint32_t u, Stat& st) {
  const float x = u2f(u);
  const float got = is_sinh ? mq::sinhf(x) : mq::cosf(x);
  const float ref = is_sinh ? ::sinhf(x) : ::cosf(x);
  ++st.tested;
  if (!bits_eq(got, ref)) {
    if (st.mismatches == 0) {
      st.first_x = u;
      st.first_got = f2u(got);
      st.first_ref = f2u(ref);
    }
    ++st.mismatches;
  }
}

void check_atan2(uint32_t uy, uint32_t ux, Stat& st) {
  const float y = u2f(uy);
  const float x = u2f(ux);
  const float got = mq::atan2f(y, x);
  const float ref = ::atan2f(y, x);
  ++st.tested;
  if (!bits_eq(got, ref)) {
    if (st.mismatches == 0) {
      st.first_y = uy;
      st.first_x = ux;
      st.first_got = f2u(got);
      st.first_ref = f2u(ref);
    }
    ++st.mismatches;
  }
}

std::vector<uint32_t> build_unary_corpus(uint64_t rng_count) {
  std::vector<uint32_t> xs;
  xs.reserve(static_cast<size_t>(rng_count + 200000));
  // Special bit patterns: +/-0, smallest/largest subnormals & normals, +/-1, +/-pi/4..1000, sinh thresholds, Inf, NaN
  const uint32_t specials[] = {
      0x00000000u, 0x80000000u, 0x00000001u, 0x80000001u, 0x007fffffu, 0x807fffffu, 0x00800000u, 0x80800000u,
      0x34000000u, 0x39800000u, 0x3b800000u, 0x3e800000u, 0x3f000000u, 0x3f490fdbu, 0x3f800000u, 0x3fc90fdbu,
      0x40490fdbu, 0x40c90fdbu, 0x41100000u, 0x41900000u, 0x42b00f33u, 0x42b17218u, 0x42b2d4fcu, 0x42b2d4fdu,
      0x43000000u, 0x4b000000u, 0x5f000000u, 0x7f7fffffu, 0x7f800000u, 0xff800000u, 0x7fc00000u, 0xffc00001u,
  };
  for (uint32_t s : specials) {
    for (int d = -4; d <= 4; ++d) {
      xs.push_back(s + static_cast<uint32_t>(d));
      xs.push_back((s ^ 0x80000000u) + static_cast<uint32_t>(d));
    }
  }
  // Every exponent band x 512 mantissa samples (both signs)
  for (uint32_t sign = 0; sign <= 1; ++sign) {
    for (uint32_t exp = 0; exp < 256; ++exp) {
      for (uint32_t k = 0; k < 256; ++k) {
        const uint32_t m = (k * 32897u) & 0x007fffffu;
        xs.push_back((sign << 31) | (exp << 23) | m);
      }
    }
  }
  // Dense sweep near sinhf/cosf regime boundaries (0..20, 88..90, pi multiples)
  const float pivots[] = {0.0f, 0.25f, 0.78539816f, 1.5707963f, 3.14159265f, 9.0f, 88.722839f, 89.415985f, 120.0f};
  for (float p : pivots) {
    const uint32_t bu = f2u(p);
    for (int d = -2048; d <= 2048; ++d) {
      xs.push_back(bu + static_cast<uint32_t>(d));
      xs.push_back((bu ^ 0x80000000u) + static_cast<uint32_t>(d));
    }
  }
  std::mt19937_64 rng(0x51C0DE42ULL);
  for (uint64_t i = 0; i < rng_count; ++i) {
    xs.push_back(static_cast<uint32_t>(rng()));
  }
  return xs;
}

}  // namespace

int main(int argc, char** argv) {
  bool exhaustive = false;
  std::string json_path;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--exhaustive") == 0) {
      exhaustive = true;
    } else if (std::strcmp(argv[i], "--quick") == 0) {
      exhaustive = false;
    } else if (std::strcmp(argv[i], "--json") == 0 && i + 1 < argc) {
      json_path = argv[++i];
    }
  }

  Stat st_cos, st_sinh, st_atan2;

  if (exhaustive) {
    for (uint64_t u = 0; u < (1ULL << 32); ++u) {
      check_unary(false, static_cast<uint32_t>(u), st_cos);
      check_unary(true, static_cast<uint32_t>(u), st_sinh);
    }
  } else {
    const std::vector<uint32_t> xs = build_unary_corpus(1000000ULL);
    for (uint32_t u : xs) {
      check_unary(false, u, st_cos);
      check_unary(true, u, st_sinh);
    }
  }

  // atan2f: cartesian product of special/edge values + dense random pairs (including equal/near-equal magnitudes)
  const uint32_t a_edge[] = {
      0x00000000u, 0x80000000u, 0x00000001u, 0x80000001u, 0x00800000u, 0x80800000u,
      0x34000000u, 0xb4000000u, 0x3f000000u, 0xbf000000u, 0x3f800000u, 0xbf800000u,
      0x40000000u, 0xc0000000u, 0x40490fdbu, 0xc0490fdbu, 0x7f7fffffu, 0xff7fffffu,
      0x7f800000u, 0xff800000u, 0x7fc00000u, 0xffc00000u,
  };
  for (uint32_t uy : a_edge) {
    for (uint32_t ux : a_edge) {
      check_atan2(uy, ux, st_atan2);
    }
  }
  const uint64_t atan_rng = exhaustive ? 16000000ULL : 2000000ULL;
  std::mt19937_64 rng(0xA7A2F00DULL);
  for (uint64_t k = 0; k < atan_rng; ++k) {
    const uint64_t v = rng();
    uint32_t uy = static_cast<uint32_t>(v);
    uint32_t ux = static_cast<uint32_t>(v >> 32);
    if ((k & 3u) == 1u) {
      // Moderate near-equal exponents (stresses accurate path & critical roundings)
      const uint32_t ey = 0x70u + static_cast<uint32_t>(v % 32u);
      const uint32_t ex = 0x70u + static_cast<uint32_t>((v >> 8) % 32u);
      uy = (uy & 0x807fffffu) | (ey << 23);
      ux = (ux & 0x807fffffu) | (ex << 23);
    } else if ((k & 3u) == 2u) {
      // Exact or near-exact |y| == |x| diagonals
      ux = (ux & 0x80000000u) | ((uy & 0x7fffffffu) + static_cast<uint32_t>((v % 5u) - 2u));
    }
    check_atan2(uy, ux, st_atan2);
  }

  // Live mutant kill checks (kMutantXor must flip bits on all three functions)
  const bool mut_cos_killed = !bits_eq(mq::cosf_impl<1ULL << 40>(0.25f), ::cosf(0.25f));
  const bool mut_sinh_killed = !bits_eq(mq::sinhf_impl<1ULL>(1.2345f), ::sinhf(1.2345f));
  const bool mut_atan2_killed = !bits_eq(mq::atan2f_impl<1ULL>(1.2345f, 2.3456f), ::atan2f(1.2345f, 2.3456f));
  const int mutants_killed = (mut_cos_killed ? 1 : 0) + (mut_sinh_killed ? 1 : 0) + (mut_atan2_killed ? 1 : 0);

  const bool pass = (st_cos.mismatches == 0) && (st_sinh.mismatches == 0) && (st_atan2.mismatches == 0) &&
                    (mutants_killed == 3);

  std::printf("test_qcm_math (%s): cosf %llu/%llu mismatches, sinhf %llu/%llu mismatches, "
              "atan2f %llu/%llu mismatches, mutants %d/3 killed -> %s\n",
              exhaustive ? "exhaustive" : "quick",
              static_cast<unsigned long long>(st_cos.mismatches), static_cast<unsigned long long>(st_cos.tested),
              static_cast<unsigned long long>(st_sinh.mismatches), static_cast<unsigned long long>(st_sinh.tested),
              static_cast<unsigned long long>(st_atan2.mismatches), static_cast<unsigned long long>(st_atan2.tested),
              mutants_killed, pass ? "PASS" : "FAIL");
  if (st_cos.mismatches)
    std::printf("  FAIL cosf first: x=%08x got=%08x ref=%08x\n", st_cos.first_x, st_cos.first_got, st_cos.first_ref);
  if (st_sinh.mismatches)
    std::printf("  FAIL sinhf first: x=%08x got=%08x ref=%08x\n", st_sinh.first_x, st_sinh.first_got, st_sinh.first_ref);
  if (st_atan2.mismatches)
    std::printf("  FAIL atan2f first: y=%08x x=%08x got=%08x ref=%08x\n", st_atan2.first_y, st_atan2.first_x,
                st_atan2.first_got, st_atan2.first_ref);

  if (!json_path.empty()) {
    std::ofstream jf(json_path);
    jf << "{\n"
       << "  \"mode\": \"" << (exhaustive ? "exhaustive" : "quick") << "\",\n"
       << "  \"cosf_tested\": " << st_cos.tested << ",\n"
       << "  \"cosf_mismatches\": " << st_cos.mismatches << ",\n"
       << "  \"sinhf_tested\": " << st_sinh.tested << ",\n"
       << "  \"sinhf_mismatches\": " << st_sinh.mismatches << ",\n"
       << "  \"atan2f_tested\": " << st_atan2.tested << ",\n"
       << "  \"atan2f_mismatches\": " << st_atan2.mismatches << ",\n"
       << "  \"mutants_killed\": " << mutants_killed << ",\n"
       << "  \"mutants_total\": 3,\n"
       << "  \"verdict\": \"" << (pass ? "PASS" : "FAIL") << "\"\n"
       << "}\n";
  }

  return pass ? 0 : 1;
}
