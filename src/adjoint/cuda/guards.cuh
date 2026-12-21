#pragma once
#include "adjoint/resident/view.h"

namespace swg::adj::gpu {
__device__ inline void add(unsigned long long& counter,unsigned count=1) {
  if(count) atomicAdd(&counter,static_cast<unsigned long long>(count));
}
__device__ inline void add_cta(unsigned& counter,unsigned count=1) {
  if(!count) return;
#ifdef __CUDA_ARCH__
  atomicAdd(&counter,count);
#else
  counter+=count;
#endif
}
__device__ inline void max_cta(unsigned& target,unsigned val) {
#ifdef __CUDA_ARCH__
  atomicMax(&target,val);
#else
  if(val>target) target=val;
#endif
}
__device__ inline void verify(Counts& c,real x,real y) {
  if(!isfinite(x)||__float_as_uint(x)!=__float_as_uint(y)) add(c.diff);
}
template<class T> __device__ inline T square(T x) { return x*x; }
__device__ inline Acc sq(Acc x) { return x*x; }
__device__ inline Acc root_bar(real x,Acc b) { return b*Acc(.5f)/sqrt(Acc(x)); }

// ADR-0009 §5. The guarded solution is never published. The caller
// invalidates the entire transaction even when the bad bin has a zero seed.
__device__ inline bool shifted(const Row<real>* y,Shift* t,RowBar<real>* b,
                               int L,int D,int N,real* old,int* guards,int k) {
  for(int r=0;r<N;++r) {
    t[r].r=b[r].x;
    if(r) {
      real f=y[r-1].u/t[r-1].d;
      t[r].d-=f*y[r].l;
      t[r].r-=f*t[r-1].r;
    }
    if(!isfinite(t[r].d)||fabsf(t[r].d)<=1.e-20f) { guards[k]=1; return false; }
  }
  real w=0;
  for(int r=N-1;r>=0;--r) {
    w=(t[r].r-(r+1<N?y[r+1].l*w:0.f))/t[r].d;
#ifdef SWG_ADJ_TEST_TRIP_W
    // Test DSO only. Trip the actual shifted-Thomas visit on a wind+DIA deck.
    if(r==N-1) w=__int_as_float(0x7f800000);
#endif
#ifndef SWG_ADJ_TEST_NO_W_GUARD
    if(!isfinite(w)) { guards[k]=1; return false; }
#endif
    b[r].r+=w;
    b[r].d-=w*y[r].x;
    if(r) b[r].l-=w*y[r-1].x;
    if(r+1<N) b[r].u-=w*y[r+1].x;
#ifdef SWG_ADJ_TEST_NO_OLD
    (void)L; (void)D; (void)old;
#else
    old[dir(L,r,D)]+=t[r].shift*w;
#endif
  }
  return true;
}
} // namespace swg::adj::gpu
