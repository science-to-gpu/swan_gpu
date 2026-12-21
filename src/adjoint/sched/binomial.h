#pragma once
#include <algorithm>
#include <cstdint>

namespace swg::adj::cpu {
// ADR-0009 §2.1. Maximum interval C(c+r,c) for c starts and r
// recomputations. Saturate at n (the only comparison the split needs).
inline int capacity(int c,int r,int n) {
  int64_t v=1;
  for(int j=1;j<=std::min(c,r);++j) {
    v=v*(std::max(c,r)+j)/j;
    if(v>=n) return n;
  }
  return int(v);
}
inline int split(int n,int c) {
  int r=1;
  while(capacity(c,r,n)<n) ++r;
  // C(c+r,c) = C(c+r-1,c) + C(c+r-1,c-1).
  return std::max(1,n-capacity(c-1,r,n));
}
} // namespace swg::adj::cpu
