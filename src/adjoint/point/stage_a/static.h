#pragma once
#include "adjoint/tables/lta.h"
#include "adjoint/primal/point.h"
#include "adjoint/primal/roi.h"

namespace swg::adj {
struct TableBars {
  std::vector<double> k,cg,s2,facb,gx,gy,depth,fpm,alpmd;
  std::vector<WindBar> wind;
  std::vector<double> wind_x,wind_y,friction,lta;
  double gamma=0,alpha=0,cf=0,gamma_c=0;
  explicit TableBars(const TTables& t): k(size_t(t.npoint)*t.msc),cg(k.size()),s2(k.size()),
    facb(k.size()),gx(k.size()),gy(k.size()),depth(t.npoint),fpm(t.npoint),alpmd(t.npoint),
    wind(t.npoint),wind_x(t.npoint),wind_y(t.npoint),friction(t.npoint) {}
};
inline double sq(double x) { return x*x; }
inline double sqrt_bar(float x,double b) { return b*0.5/std::sqrt(double(x)); }

// swanser.ftn:558 KSCIP1. Propagate through the explicit polynomial and
// hyperbolic quotient at rounded operands, including duplicated subexpressions.
inline double pull_kscip1(float d,float s,float g,double bk,double bc) {
  float root=std::sqrt(d/g),z=s*root;
  if(z>=2.5f) return 0;
  if(z<1.e-6f)
    return -bk*z/sq(d)+sqrt_bar(d/g,bk/d*s+bc*g)/g;
  float u=z*z,p2=u*u,p3=u*u*u,p4=p2*p2;
  float pol=1.f+0.666f*u+0.445f*p2-0.105f*p3+0.272f*p4;
  float den=u+1.f/pol, q=g*d/den,c=std::sqrt(q),k=s/c,kd=k*d;
  float sh=std::sinh(2.f*kd),f=2.f*kd/sh,n=0.5f*(1.f+f);
  double bf=0.5*bc*c;
  double bkd=2.*(bf/sh-bf*(2.f*kd)/sq(sh)*std::cosh(double(2.f*kd)));
  bk+=bkd*d;
  double bq=sqrt_bar(q,bc*n-bk*s/sq(c)), bu=-bq*(g*d)/sq(den);
  double bp=-bu/sq(pol);
  double bp2=bp*0.445f-bp*0.105f*u+bp*0.272f*(2.*p2);
  bu+=bp*0.666f-bp*0.105f*p2+bp2*(2.*u);
  return bkd*k+bq/den*g+sqrt_bar(d/g,bu*(2.*z)*s)/g;
}

// One gather and one depth pass after all 4K sweeps. Coordinates in
// KGRPNT are Fortran 1-based, with sentinel slot 1 never differentiated.
inline void finish_tables(const M1PosInput& in,const M1PosTables& b,TableBars& v,bool omit_xy=false) {
  const auto& t=in.t;
  auto at=[&](int x,int y) {
    return x<0||y<0||x>=t.mxc||y>=t.myc?0:t.kgrpnt[x+y*t.mxc]-1;
  };
  float gg=t.grav*t.grav,cf=t.ibot==1?in.pbot[2]/gg:0.f;
  for(int y=0;y<t.myc;++y) for(int x=0;x<t.mxc;++x) {
    int p=at(x,y);
    float d=b.dep2[p];
    if(!p||d<=t.depmin) continue;
    if(v.fpm[p]||v.alpmd[p]) {
      float u=b.forcing.wpt[p].wind10[0],dnd=t.grav*d/(u*u);
      float pk=2.f*t.pi*.13f*t.grav/u;
      float den=ops<float>::tanhf(.833f*ops<float>::powf(std::min(dnd,50.f),.375f));
      v.wind[p].speed-=v.fpm[p]/den*(2.f*t.pi*.13f*t.grav)/sq(u);
      if(dnd<=50.f) {
        float arg=.833f*ops<float>::powf(dnd,.375f);
        double ba=-v.fpm[p]*pk/sq(ops<float>::tanhf(arg))/sq(std::cosh(double(arg)));
        double bx=ba*.833f*.375*std::pow(double(dnd),-.625)
                 -v.alpmd[p]*(.013f-.0081f)*std::exp(double(-dnd));
        v.depth[p]+=bx/(u*u)*t.grav;
        v.wind[p].speed-=bx*(t.grav*d)/sq(u*u)*2.*u;
      }
    }
    if(t.iwind) {
      Trace tr;
      auto w=wind_table<float>(in,b.forcing.wpt[p],p,0,0,tr);
      pull_wind(in,w,v.wind[p],v.wind_x[p],v.wind_y[p]);
    }
    if(!v.lta.empty()) pull_lta_table(b.base.triad,t,d,&b.t.kwave[p*t.msc],
                                      &v.lta[2*p*t.msc],&v.k[p*t.msc],v.depth[p]);
    int l=at(x-1,y),r=at(x+1,y),u=at(x,y-1),w=at(x,y+1);
    for(int i=0;i<t.msc;++i) {
      int j=p*t.msc+i;
      float s=t.spcsig[i],k=b.t.kwave[j],kd=k*d;
      double cl=v.gx[l*t.msc+i]-v.gx[r*t.msc+i]+v.gy[u*t.msc+i]-v.gy[w*t.msc+i];
      if(!omit_xy) v.k[j]-=cl*s/sq(k);
      // swancom1 SINTGRL SINH2 and swancom2.ftn:517-523 SBOT
      double bsh=0;
      if(kd<30.f) {
        float sh=std::sinh(kd);
        bsh=2.*sh*v.s2[j];
        if(t.ibot&&b.sbot[j].on) {
          float q=s/sh;
          double bf=v.facb[j];
          if(t.ibot==1) {
            v.cf+=bf*(q*q)/gg;
            bf*=cf;
          }
          bsh-=2.*q*bf*s/sq(sh);
        }
      }
      double bkd=bsh==0?0:bsh*std::cosh(double(kd));
      v.k[j]+=bkd*d;
      v.depth[p]+=bkd*k+pull_kscip1(d,s,t.grav,v.k[j],v.cg[j]);
    }
  }
}

// swanout1.ftn:3433-3465 HS. The terminal spectral bar is direction
// major in the reduction only, storage is [frequency][direction].
inline void seed_hs(const TInput& t,const float* a,double seed,double* bar,Trace& tr) {
  if(!seed) return;
  float e=roi_energy(t,a);
  if(!(e>0)) { ++tr.counters[kAdjCntSingularity]; return; }
  double be=sqrt_bar(e,4*seed);
  auto s=t.spcsig;
  for(int d=0;d<t.mdc;++d) {
    int j=d+(t.msc-1)*t.mdc;
    if(t.msc>3) bar[j]+=be*(1.f/(t.pwtail[0]-1.f))*s[t.msc-1]*t.ddir*s[t.msc-1];
    for(int i=t.msc-1;i>0;--i,j-=t.mdc) {
      double b=be*t.ddir*(s[i]-s[i-1])*0.5;
      bar[j]+=b*s[i]; bar[j-t.mdc]+=b*s[i-1];
    }
  }
}
} // namespace swg::adj
