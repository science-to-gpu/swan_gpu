#pragma once
#include "adjoint/point/stage_a/stage_b_sources.h"

namespace swg::adj {
// SWAN 41.51 swancom3.ftn:1867 SWIND3, swancom2.ftn:2453-2511 SWCAP.
inline void pull_swind3(const M1PosParams& mp,float uf,float k,float sig,float co,float old,
                        double br,int i,int j,SourceBars& w) {
  float c=.25f*mp.pwind9,u=28.f*uf,x=k/sig,pr=c*((u*x)*co-1.f)*sig;
  if(pr<=0) return;
  w.old[j]+=br*pr;
  double q=br*old*sig*c;
  w.uf+=q*co*x*28.;
  w.k[i]+=q*co*u/sig;
  w.cosdif+=q*(u*x);
}
inline void pull_wcap1(const Point<float>& z,const Tables<float>& a,const M1PosParams& mp,
                       int p,int i,double b,SourceBars& w) {
  if(!b) return;
  float k=a.k[p*z.nf+i],km=z.mw.km_wam,sm=z.mw.sigm_10;
  float root=std::sqrt(z.etot),pm=std::sqrt(mp.pwcap2),arg=(km*root)/pm,n=2.f*mp.pwcap9;
  float term=ops<float>::powf(arg,n),r=k/km;
  float c=mp.pwcap1*((1.f-mp.pwcap10)+mp.pwcap10*ops<float>::powf(r,mp.pwcap11));
  double bt=b*r*sm*c;
  double br=b*(c*term*sm)+b*r*sm*term*mp.pwcap1*mp.pwcap10*pow_slope(r,mp.pwcap11);
  double bs=bt*pow_slope(arg,n)/pm;
  w.sm10+=b*r*(c*term);
  w.k[i]+=br/km;
  w.km+=bs*root-br*k/sq(km);
  w.E+=sqrt_bar(z.etot,bs*km);
}
} // namespace swg::adj
