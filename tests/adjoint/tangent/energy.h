#pragma once
#include "trajectory.h"
#include <array>

namespace swg::adj {
// §5 R2' only. Lift the swanout1:3433-3465 quadrature (including
// the high-frequency tail) to FP64, applied to strict FP32 AC2.
struct Energy {
  std::vector<double> weight;
  explicit Energy(const TInput& t):weight(t.msc) {
    auto s=t.spcsig;
    for(int i=1;i<t.msc;++i) {
      double f=.5*(double(s[i])-s[i-1])*t.ddir;
      weight[i-1]+=f*s[i-1];
      weight[i]+=f*s[i];
    }
    int l=t.msc-1;
    if(t.msc>3) weight[l]+=double(t.ddir)*s[l]*s[l]/(double(t.pwtail[0])-1.);
    for(double w:weight) require(w>0&&std::isfinite(w),"energy weight");
  }
  template<class T> double height(const TInput& t,const T* a,double* radius=nullptr) const {
    double e=0,u=0;
    for(int i=0;i<t.msc;++i) {
      double z=0;
      for(int d=0;d<t.mdc;++d) {
        float v=value(a[i*t.mdc+d]);
        require(v>=0&&std::isfinite(v),"invalid AC2");
        z+=v;
        // Larger half-spacing also covers the asymmetric power-of-two interval.
        if(radius) u+=weight[i]*.5*(double(std::nextafter(v,INFINITY))-v);
      }
      e+=weight[i]*z;
    }
    require(e>0&&std::isfinite(e)&&u<e,"nonpositive ROI energy");
    if(radius) *radius=std::nextafter(u*(1.+t.nbins()*0x1p-51),INFINITY);
    return 4.*std::sqrt(e);
  }
  std::array<double,4> loss(const TInput& t,const std::vector<int>& roi,const State<float>& x) const {
    std::array<double,4> y{};
    for(int p:roi) {
      double u;
      double h=height(t,&x.a[size_t(p)*t.nbins()],&u);
      y[0]+=h; y[1]+=h*h;
      // Exact lower-endpoint loss change, rationalized to avoid cancellation.
      y[2]+=16.*u/(h+std::sqrt(h*h-16.*u)); y[3]+=16.*u;
    }
    for(int j:{2,3}) y[j]*=1.+roi.size()*0x1p-51;
    for(double v:y) require(v>0&&std::isfinite(v),"invalid loss/interval");
    return y;
  }
  double seed(const TInput& t,const float* a,bool squared,double* bar) const {
    double h=height(t,a),be=squared?16.:8./h;
    for(int j=0;j<t.nbins();++j) bar[j]=be*weight[j/t.mdc];
    return squared?h*h:h;
  }
};

inline uint64_t fingerprint(const void* ptr,size_t n,uint64_t h=14695981039346656037ull) {
  auto x=static_cast<const unsigned char*>(ptr);
  for(size_t i=0;i<n;++i) h=(h^x[i])*1099511628211ull;
  return h;
}
template<class T> uint64_t signature(const std::vector<T>& v) {
  return fingerprint(v.data(),sizeof(T)*v.size());
}
} // namespace swg::adj
