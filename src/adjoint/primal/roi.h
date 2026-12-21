#pragma once
#include "adjoint/primal/tables.h"

namespace swg::adj {
// SWAN 41.51 swanout1.ftn:3433-3465 type 10. Exact wet grid node,
// no interpolation. DISSURF (1822-1848) uses the carried column at INRHOG=0.
template<class T> T roi_energy(const TInput& t,const T* a) {
  T e{};
  auto sig=t.spcsig;
  float tail=1.f/(t.pwtail[0]-1.f);
  for(int d=0;d<t.mdc;++d) {
    T prev=sig[0]*a[d];
    for(int i=1;i<t.msc;++i) {
      T v=sig[i]*a[i*t.mdc+d];
      T half=0.5f*(v+prev)*(sig[i]-sig[i-1]);
      e=e+half*t.ddir;
      prev=v;
    }
    if(t.msc>3) e=e+t.ddir*(a[(t.msc-1)*t.mdc+d]*sig[t.msc-1])*sig[t.msc-1]*tail;
  }
  return e;
}
template<class T> T roi_hs(const TInput& t,const T* a) {
  return 4.f*ops<T>::sqrt_r(roi_energy(t,a));
}
template<class T> T roi_dissurf(T dsxs,bool inrhog,float rho,float grav) {
  return inrhog?dsxs*rho*grav:dsxs;
}
} // namespace swg::adj
