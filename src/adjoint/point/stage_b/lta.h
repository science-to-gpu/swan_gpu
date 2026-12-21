#pragma once
#include "adjoint/point/stage_a/stage_b_sources.h"

namespace swg::adj {
// SWAN 41.51 swancom4.ftn:3937-4105 SWLTA. First reverse the signed
// matrix split and the two upper-frequency stencils. Then undo the two
// positive-arm source products and their distinct directional averages.
inline void pull_lta(const Point<float>& z,const Tables<float>& a,const M1PosTables& b,
                     int p,int L,int N,const double* bp,const double* bn,SourceBars& v,TableBars& tab) {
  auto& t=b.base.triad;
  int D=z.nd,m=z.nf;
  auto sig=a.sig.data(),q=a.qtl2.data()+2*p*m;
  if(tab.lta.empty()) tab.lta.resize(a.qtl2.size());
  auto bq=tab.lta.data()+2*p*m;
  float sb=ops<float>::sinf(-z.biph);
  double bsin=0;
  std::vector<double> bar(2*t.lta_rows);
  for(int r=0;r<N;++r) {
    int ii=L+r,d=dir(L,r,D);
    std::fill(bar.begin(),bar.end(),0.);
    for(int i=0;i<m;++i) {
      int bin=i*D+d;
      auto term=[&](int n) {
        auto sa=(n?z.lta.sa3:z.lta.sa)+bin;
        return 2.f*(t.wisp[n]*sa[t.isp1[n]*D]+t.wisp1[n]*sa[t.isp[n]*D]);
      };
      float h=z.lta.sa[bin]-term(0)+z.lta.sa3[bin]-term(1);
      float cg=a.cg[p*m+i],stri=cg*h,sp=sig[i]*2.f*t.pi,den=z.old[bin]*sp;
      double bs;
      if(stri>0) bs=bp[bin]/sp;
      else {
        bs=-bn[bin]/std::max(den,1.e-18f);
        if(den>1.e-18f) v.old[bin]+=bn[bin]*stri/sq(den)*sp;
      }
      v.cg[i]+=bs*h;
      for(int n=0;n<2;++n) {
        auto dst=bar.data()+n*t.lta_rows+i;
        dst[0]+=bs*cg;
        dst[t.isp1[n]]-=bs*cg*2.*t.wisp[n];
        dst[t.isp[n]]-=bs*cg*2.*t.wisp1[n];
      }
    }
    int lo=t.idw==-1?1:ii-t.idw,hi=t.idw==-1?D:ii+t.idw;
    if(!t.fulcir) { lo=std::max(lo,1); hi=std::min(hi,D); }
    auto E=[&](int i,bool avg) {
      float u=0;
      if(avg) for(int j=lo;j<=hi;++j) u+=z.old[i*D+Sources<float>::w_wrap(j,D)];
      else u=z.old[i*D+d];
      u=u*2.f*t.pi*sig[i];
      return avg&&t.idw?u*t.ddir:u;
    };
    auto send=[&](int i,double be,double bed) {
      v.old[i*D+d]+=be*sig[i]*t.pi*2.;
      for(int j=lo;j<=hi;++j)
        v.old[i*D+Sources<float>::w_wrap(j,D)]+=bed*(t.idw?t.ddir:1.f)*sig[i]*t.pi*2.;
    };
    for(int i=0;i<m;++i) {
      auto interp=[&](int n,bool avg) {
        return i+1>-t.ism1[n]?t.wism[n]*E(i+t.ism1[n],avg)+t.wism1[n]*E(i+t.ism[n],avg):0.f;
      };
      auto back=[&](int n,double be,double bed) {
        if(i+1>-t.ism1[n]) {
          send(i+t.ism1[n],be*t.wism[n],bed*t.wism[n]);
          send(i+t.ism[n],be*t.wism1[n],bed*t.wism1[n]);
        }
      };
      float e=E(i,false),ed=E(i,true);
      if(z.lta.sa[i*D+d]>0) {
        float u=interp(0,false),ud=interp(0,true);
        double bf=bar[i]*(ud*(u-e)-ed*u),bh=bar[i]*(q[i]*sb);
        bq[i]+=bf*sb; bsin+=bf*q[i];
        send(i,-bh*ud,-bh*u);
        back(0,bh*ud-bh*ed,bh*(u-e));
      }
      if(z.lta.sa3[i*D+d]>0) {
        float u=interp(2,false),ud=interp(2,true),w=interp(1,false),wd=interp(1,true);
        float h=.5f*(u*wd+ud*w)-.5f*(e*wd+ed*w)-.5f*(u*ed+ud*e);
        double by=bar[i+t.lta_rows],bf=by*h,bh=by*(q[m+i]*sb)*.5;
        bq[m+i]+=bf*sb; bsin+=bf*q[m+i];
        send(i,-bh*wd-bh*ud,-bh*w-bh*u);
        back(1,bh*ud-bh*ed,bh*u-bh*e);
        back(2,bh*wd-bh*ed,bh*w-bh*e);
      }
    }
  }
  v.biph-=bsin*std::cos(double(-z.biph));
}
} // namespace swg::adj
