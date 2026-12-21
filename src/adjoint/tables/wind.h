#pragma once
#include "adjoint/contract/adj_contract.h"
#include "adjoint/ops/adj_ops.h"

namespace swg::adj {
// SWAN 41.51 swancom3.ftn:780-1114 WINDP1, m1pos_case.cpp:625-711.
// wind_x/y denote Cartesian 10 m components. The integer sector bounds and
// the number of wraps are frozen. Only the rounded THETAW feeds sin/cos.
template<class T> struct Wind {
  T x{},y{},angle{},ct{},st{},speed{},uf[2]{};
};
inline float drag_value(const M1PosInput& in,float u) {
  if(in.idrag==1) return u>7.5f ? (.8f+.065f*u)*.001f : .0012875f;
  float r=u/31.5f;
  return (.55f+2.97f*r+(-1.49f*r)*r)*.001f;
}
template<class T> Wind<T> wind_table(const M1PosInput& in,const M1PosWPoint& wp,
                                     int p,double dx,double dy,Trace& tr) {
  Wind<T> w;
  float x=in.varwi?in.t.col(in.jwx2)[p]:in.u10*std::cos(in.wdic);
  float y=in.varwi?in.t.col(in.jwy2)[p]:in.u10*std::sin(in.wdic);
  w.x=seed<T>(x,dx); w.y=seed<T>(y,dy);
  T u=ops<T>::sqrt_r(w.x*w.x+w.y*w.y);
  if(u==T(0)) {
    if(dx||dy) ++tr.counters[kAdjCntSingularity];
    w.angle=T(0);
  } else w.angle=ops<T>::atan2(w.y,w.x,wp.thetaw);
  w.ct=ops<T>::cosf(w.angle); w.st=ops<T>::sin_host(w.angle);
  for(int j=0;j<2;++j) {
    T v=(!j&&u<in.pwind[11])?T(in.pwind[11]):u;
    T r=v/31.5f;
    T cd=in.idrag==1 ? (v>7.5f?(.8f+.065f*v)*.001f:T(.0012875f))
                     : (.55f+2.97f*r+(-1.49f*r)*r)*.001f;
    if((in.idrag!=1||v>7.5f)&&cd>=in.cdcap) cd=T(in.cdcap);
    T uf=ops<T>::sqrt_r(cd)*v;
    if(j&&in.idrag==2&&v>50.7f) uf=T(1.9441f);
    if(j&&uf<1.e-15f) uf=T(1.e-15f);
    w.uf[j]=uf;
    if(!j) w.speed=v*ops<T>::sqrt_r(((.8f+.065f*v)*.001f)/((.8f+.065f*15.f)*.001f));
  }
  return w;
}

struct WindBar { double speed=0,uf[2]{},ct=0,st=0; };
inline double direction_slope(float co,double bar) {
  if(!bar||co<0) return 0;
  differentiable(co>0,"live COSDIF**0.6 at zero");
  return bar*.434917f*.6f*std::pow(double(co),double(.6f)-1.);
}
inline void pull_wind(const M1PosInput& in,const Wind<float>& w,WindBar b,double& x,double& y) {
  if(!(b.speed||b.uf[0]||b.uf[1]||b.ct||b.st)) return;
  float r2=w.x*w.x+w.y*w.y,u=std::sqrt(r2);
  differentiable(u>0,"calm WINDP1 angle");
  double bu=0;
  for(int j=0;j<2;++j) {
    if(!j&&u<in.pwind[11]) continue;
    if(!j) {
      float den=(.8f+.065f*15.f)*.001f,q=((.8f+.065f*u)*.001f)/den;
      bu+=b.speed*std::sqrt(q)+b.speed*u*.5/std::sqrt(double(q))/den*.001f*.065f;
    }
    if(j&&((in.idrag==2&&u>50.7f)||w.uf[1]<=1.e-15f)) continue;
    float cd=drag_value(in,u);
    bool fixed=in.idrag==1&&u<=7.5f;
    double dc=0;
    if(!fixed&&cd>=in.cdcap) cd=in.cdcap;
    else if(!fixed) {
      float r=u/31.5f;
      dc=in.idrag==1 ? double(.001f)*.065f :
         .001f*(double(2.97f)+double(-1.49f)*r+(-1.49f*r))/31.5;
    }
    bu+=b.uf[j]*std::sqrt(cd)+b.uf[j]*u*.5/std::sqrt(double(cd))*dc;
  }
  double ba=b.st*std::cos(double(w.angle))-b.ct*std::sin(double(w.angle));
  double br=bu*.5/std::sqrt(double(r2)),den=double(w.x)*w.x+double(w.y)*w.y;
  x+=br*2.*w.x-ba*w.y/den;
  y+=br*2.*w.y+ba*w.x/den;
}
} // namespace swg::adj
