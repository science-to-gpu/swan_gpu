#pragma once
#include <cstdint>
#include <array>
#include "adjoint/contract/mode.h"
namespace swg::adj {
enum Counter {
  kAdjCntPivotGuard, kAdjCntSingularity, kAdjCntMadsenLimit,
  kAdjCntReplayMismatch, kAdjCntZeroInactive, kAdjCntCount
};
enum Site {
  WetScheme, Sector, Dispersion, Bottom, CadSign, SurfGuard, SurfGe1, NegativeFactor,
  LowLimiter, Triad, Quad, Madsen, Pivot, WindBand, WindGrowth,
  JumpEnd, Predictor, Emax, NegativeBin, Floor, Limiter, WindLimit, Split, Last
};
// Track independent, ordered bit streams per site. Padding bits are not events.
// A changed visit count or a relocated flip must not cancel an opposite flip.
struct Stream {
  uint64_t hash = 14695981039346656037ull, bits = 0, count = 0, ones = 0;
  void add(bool b) {
    bits |= uint64_t(b) << (count & 63);
    ones += b;
    if ((++count & 63) == 0) {
      hash = (hash ^ bits) * 1099511628211ull;
      bits = 0;
    }
  }
  uint64_t digest() const { return ((hash ^ bits) * 1099511628211ull) ^ count; }
};
struct Census {
  uint64_t n_delta_nonfinite=0,n_delta_clamped=0,shifted=0,blocks=0,bypassed=0;
  uint64_t dia_floor=0,dia_live=0,dcta_floor=0,dcta_live=0,bb_zero=0,bb_live=0;
  double max_ratio=0,min_dia=0,min_dcta=0,min_bb=0;
  uint64_t shift_bits=0,illcond=0;
  void arm(double x,bool live,uint64_t& floor,uint64_t& active,double& smallest) {
    if(live) {
      if(!active||x<smallest) smallest=x;
      ++active;
    } else ++floor;
  }
};
struct Trace {
  Linearization linear{};
  Census stats{};
  bool census=false;
  // State-dependent source decisions needed by the fixed-point
  // certificate, separate from the S0 ordered jump census.
  bool certify_pass=false;
  Stream source_arms;
  std::array<uint64_t,kAdjCntCount> counters{};
  std::array<Stream,Last> branch{};
  bool mark(Site site, bool b) { branch[site].add(b); return b; }
  bool valid() const {
    return !(stats.n_delta_nonfinite || counters[kAdjCntPivotGuard] || counters[kAdjCntSingularity] ||
             counters[kAdjCntMadsenLimit] || counters[kAdjCntReplayMismatch]);
  }
};
} // namespace swg::adj
