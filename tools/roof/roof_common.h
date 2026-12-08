// tools/roof — shared declarations of the card-constant microbenchmarks (lane m0-roof, ADR-0003).
// Nothing in this directory names a card: every size comes from the device record at run time.
#pragma once
#include <cstdint>

// The "oracle operation mix" body lives in roofmix.cu, which is compiled twice from the same source:
// once strict (--fmad=false, namespace roofmix_strict) and once with FMA contraction (--fmad=true,
// namespace roofmix_fma). Operation counts per body are counted by hand from that source (see there).
#define ROOF_MIX_OPS "mul:46,add:30,cmp:5"
#define ROOF_MIX_NCONST 24
#define ROOF_MIX_NOUT 4

namespace roofmix_strict {
void launch(float* out, int iters, const float* consts, int grid, int block);
void host(int tid, int iters, const float* consts, float* out4);
}  // namespace roofmix_strict
namespace roofmix_fma {
void launch(float* out, int iters, const float* consts, int grid, int block);
void host(int tid, int iters, const float* consts, float* out4);
}  // namespace roofmix_fma
