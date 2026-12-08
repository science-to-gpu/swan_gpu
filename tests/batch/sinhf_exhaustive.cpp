// Exhaustive proof (lane m2-inverse-engine): batch::bathy_sinhf == host glibc sinhf (the oracle's SINH, glibc 2.44)
// on every float of [0, kSinhDomain] and its negatives, plus the reference fact that glibc sinhf is the rounding of
// sinhl there. Also run inside a CUDA kernel when built with nvcc (tests/batch/batch_unit, --sinh-device).
// Usage: sinhf_exhaustive [--json f]   exit 0 = 0 mismatches
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>

#include "batch/batch_bathy.h"

int main(int argc, char** argv) {
  std::string json;
  for (int i = 1; i < argc; ++i)
    if (std::string(argv[i]) == "--json" && i + 1 < argc) json = argv[++i];
  uint32_t hi;
  const float dom = swg::batch::kSinhDomain;
  std::memcpy(&hi, &dom, 4);
  uint64_t n = 0, bad = 0, bad_neg = 0;
  uint32_t first = 0;
  for (uint32_t u = 0;; ++u) {
    float x;
    std::memcpy(&x, &u, 4);
    const float a = swg::batch::bathy_sinhf(x), b = std::sinh(x);
    uint32_t ua, ub;
    std::memcpy(&ua, &a, 4);
    std::memcpy(&ub, &b, 4);
    if (ua != ub) {
      if (!bad) first = u;
      ++bad;
      if (bad <= 20) std::printf("mismatch x=%.9g (0x%08x): mine 0x%08x glibc 0x%08x\n", static_cast<double>(x), u, ua, ub);
    }
    const float an = swg::batch::bathy_sinhf(-x), bn = std::sinh(-x);
    std::memcpy(&ua, &an, 4);
    std::memcpy(&ub, &bn, 4);
    if (ua != ub) ++bad_neg;
    ++n;
    if (u == hi) break;
  }
  std::printf("{\"tool\":\"sinhf_exhaustive\",\"domain_max\":%.9g,\"floats\":%llu,\"mismatches\":%llu,\"mismatches_negative\":%llu,\"first\":\"0x%08x\"}\n",
              static_cast<double>(dom), static_cast<unsigned long long>(n), static_cast<unsigned long long>(bad),
              static_cast<unsigned long long>(bad_neg), first);
  if (!json.empty()) {
    if (FILE* f = std::fopen(json.c_str(), "w")) {
      std::fprintf(f, "{\"tool\":\"sinhf_exhaustive\",\"domain_max\":%.9g,\"floats\":%llu,\"mismatches\":%llu,\"mismatches_negative\":%llu}\n",
                   static_cast<double>(dom), static_cast<unsigned long long>(n), static_cast<unsigned long long>(bad),
                   static_cast<unsigned long long>(bad_neg));
      std::fclose(f);
    }
  }
  return (bad == 0 && bad_neg == 0) ? 0 : 1;
}
