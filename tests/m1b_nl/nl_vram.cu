// Lane m1b-nl-triad: R1 VRAM measurement of the NL slice at 10^6 points (ROADMAP §1 R1, mandatory TRIAD
// measurement). Reserves the exact SWAN 41.51 allocation shapes in ONE arena and commits it with ONE cudaMalloc,
// reporting cudaMemGetInfo before / after (the measured device footprint incl. allocator rounding):
//   AC2    (MDC, MSC, MCGRD) REAL                         swanmain.ftn (stationary: no AC1)
//   QTRI2  (MSC4D, MCGRD, 2) REAL  ITRIAD=5 collinear: MSC4D = MSC(MSC-1)/2   swanmain.ftn:4473-4480
//          (MSC,   MCGRD, 2) REAL  ITRIAD=1
//   QTRI1  (MSC4D, 2)              ITRIAD=5
//   DIA scratch UE/SA1/SA2 3 x MSCMAX x MDCMAX per resident worker slot (FAC4WW, lambda = 0.25), triad scratch
//   (SAN/SAP or SA/SA3/ED) shares the slot (max of the two).
// Usage: nl_vram <npoints> <mdc> <msc> <itriad 0|1|5> <slots> [--no-alloc]
// Prints one JSON line. Exit 0 = committed (or --no-alloc), 3 = cudaMalloc refused (reported, not an error).
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#include "core/arena.h"

namespace {
void* dev_alloc(uint64_t bytes, void*) {
  void* p = nullptr;
  return cudaMalloc(&p, bytes) == cudaSuccess ? p : nullptr;
}
void dev_free(void* p, void*) { cudaFree(p); }
}  // namespace

int main(int argc, char** argv) {
  if (argc < 6) {
    std::fprintf(stderr, "usage: nl_vram <npoints> <mdc> <msc> <itriad> <slots> [--no-alloc]\n");
    return 2;
  }
  const int64_t np = std::atoll(argv[1]);
  const int64_t mdc = std::atoll(argv[2]), msc = std::atoll(argv[3]);
  const int itriad = std::atoi(argv[4]);
  const int64_t slots = std::atoll(argv[5]);
  const bool alloc = !(argc > 6 && std::strcmp(argv[6], "--no-alloc") == 0);
  // FAC4WW index ranges for lambda = 0.25 on a logarithmic grid with 1.05 < XIS < 1.12 (ISP = 2, ISM = -2,
  // IDP1 = 2, IDM1 = 4 at DDIR = 10 deg; the harness prints the real FAC4WW values per deck)
  const int64_t isp1 = 3, ism1 = -3, mx = 4;
  const int64_t mscmax = (msc + isp1 - ism1) - (1 + ism1) + 1;
  const int64_t mdcmax = (2 * mdc + mx) - (1 - mdc - mx) + 1;
  const int64_t dia = 3 * mscmax * mdcmax;
  const int64_t msc4d = itriad == 5 ? msc * (msc - 1) / 2 : itriad == 1 ? msc : 0;
  const int64_t tri = itriad == 5 ? 2 * mdc * msc : itriad == 1 ? 2 * mdc * (msc + 3) + msc : 0;
  const int64_t slot_reals = dia > tri ? dia : tri;
  const uint64_t b_ac2 = static_cast<uint64_t>(np * mdc * msc) * 4u;
  const uint64_t b_q2 = static_cast<uint64_t>(np * msc4d * 2) * 4u;
  const uint64_t b_q1 = static_cast<uint64_t>(itriad == 5 ? msc4d * 2 : 0) * 4u;
  const uint64_t b_slots = static_cast<uint64_t>(slots * slot_reals) * 4u;
  swg::Arena a;
  a.reserve("AC2 (MDC,MSC,MCGRD)", b_ac2);
  if (b_q2) a.reserve("QTRI2 (MSC4D,MCGRD,2)", b_q2);
  if (b_q1) a.reserve("QTRI1 (MSC4D,2)", b_q1);
  a.reserve("NL worker slots (DIA UE/SA1/SA2 | triad scratch)", b_slots);
  size_t free0 = 0, total = 0, free1 = 0;
  int committed = 0;
  std::string why;
  if (alloc) {
    if (cudaMemGetInfo(&free0, &total) != cudaSuccess) {
      std::fprintf(stderr, "cudaMemGetInfo failed\n");
      return 2;
    }
    committed = a.commit(dev_alloc, dev_free, nullptr, &why) ? 1 : 0;
    cudaMemGetInfo(&free1, &total);
  }
  std::printf(
      "{\"npoints\":%lld,\"mdc\":%lld,\"msc\":%lld,\"itriad\":%d,\"msc4d\":%lld,\"slots\":%lld,\"slot_reals\":%lld,"
      "\"bytes\":{\"ac2\":%llu,\"qtri2\":%llu,\"qtri1\":%llu,\"slots\":%llu,\"planned_total\":%llu},"
      "\"measured\":{\"alloc\":%s,\"committed\":%d,\"total_device\":%zu,\"free_before\":%zu,\"free_after\":%zu,\"device_delta\":%lld},"
      "\"budget_r1\":7200000000,\"excess_vs_r1\":%lld}\n",
      static_cast<long long>(np), static_cast<long long>(mdc), static_cast<long long>(msc), itriad, static_cast<long long>(msc4d),
      static_cast<long long>(slots), static_cast<long long>(slot_reals), static_cast<unsigned long long>(b_ac2),
      static_cast<unsigned long long>(b_q2), static_cast<unsigned long long>(b_q1), static_cast<unsigned long long>(b_slots),
      static_cast<unsigned long long>(a.planned_bytes()), alloc ? "true" : "false", committed, total, free0, free1,
      static_cast<long long>(free0) - static_cast<long long>(free1),
      static_cast<long long>(a.planned_bytes()) - 7200000000LL);
  a.release();
  return (alloc && !committed) ? 3 : 0;
}
