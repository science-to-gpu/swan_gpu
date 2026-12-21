#pragma once
#include "adjoint/point/stage_a/moments.h"
#include "adjoint/point/stage_a/pull.h"

namespace swg::adj {
// SWAN 41.51 swancom4.ftn:1367-1548 SWSNL2. Compact work contains
// UE, SA1, SA2 of exactly this visit. No matrix or interpolation tape.
inline void pull_dia(const Point<float>& z,const Tables<float>& a,int p,const Snl2Const& q,
                     int L,int N,const RowBar<double>* rows,const double* bq0,const double* bq1,double* old,
                     TableBars& v,MomentBar& w,double* work) {
  if(!z.dia.active) return;
  auto g=snl2_compact_geom(q,z.nd);
  const auto& s=z.dia;
  int r[]={q.isp1,q.isp1,q.isp,q.isp,q.ism1,q.ism1,q.ism,q.ism};
  int c[]={q.idp1,q.idp,q.idp1,q.idp,-q.idm1,-q.idm,-q.idm1,-q.idm};
  int sa_n=N+2*g.maxd,ue_n=sa_n+2*g.maxd,ue0=s.sa_c0-g.maxd;
  auto S=[&](int i,int d){return (i-s.sa_row0)*s.sa_w+d-s.sa_c0;};
  auto U=[&](int i,int d){return (i-q.islow)*g.ue_w+d-ue0;};
  std::fill_n(work,z.work.size(),0.);
  auto b1=work+g.off_sa1,b2=work+g.off_sa2;
  for(int i=1;i<=z.nf;++i) for(int j=0;j<N;++j) {
    int d=L+j,o=S(i,d),bin=(i-1)*z.nd+dir(L,j,z.nd);
    const auto& row=rows[(i-1)*z.W+j];
    float y=-2.f*(s.sa1[o]+s.sa2[o]);
    for(int h=0;h<8;++h)
      y+=q.awg[h]*(s.sa1[S(i-r[h],d-c[h])]+s.sa2[S(i-r[h],d+c[h])]);
    float sigpi=a.sig[i-1]*q.jacobi,x=z.old[bin]*sigpi;
    double by;
    if(y>0) by=(row.r+bq0[bin])/sigpi;
    else {
      by=(bq1[bin]-row.d)/(x>1.e-18f?x:1.e-18f);
      if(x>1.e-18f) old[bin]+=(row.d-bq1[bin])*y/sq(x)*sigpi;
    }
    b1[o]-=2.*by; b2[o]-=2.*by;
    for(int h=0;h<8;++h) {
      b1[S(i-r[h],d-c[h])]+=by*q.awg[h];
      b2[S(i-r[h],d+c[h])]+=by*q.awg[h];
    }
  }
  float dep=a.dep[p],k=z.mw.km_wam,x=std::max(0.75f*dep*k,0.5f);
  float x2=std::max(q.snlcs3*x,-1.e15f),ex=ops<float>::expf(x2);
  float u=q.snlcs1/x,t=1.f-q.snlcs2*x,cons=q.snlc1*(1.f+u*t*ex);
  double bc=0;
  auto ue=z.work.data();
  for(int i=1;i<g.sa_row0+g.sa_rows;++i) for(int d=s.sa_c0;d<s.sa_c0+sa_n;++d) {
    for(int sign:{1,-1}) {
      double b=(sign==1?b1:b2)[S(i,d)];
      if(!b) continue;
      auto part=[&](int h){return q.awg[h]*ue[U(i+r[h],d+sign*c[h])];};
      float ep=part(0)+part(1)+part(2)+part(3),em=part(4)+part(5)+part(6)+part(7);
      float e=ue[U(i,d)],af=a.af11[i-q.msc4mi],fac=cons*af*e;
      float sum=ep*q.dal1+em*q.dal2,term=e*sum*q.pquad2-ep*em*q.dal3*q.pquad2;
      double bf=b*term,bt=b*fac*q.pquad2;
      bc+=bf*e*af;
      work[U(i,d)]+=bf*(cons*af)+bt*sum;
      double bp=bt*e*q.dal1-bt*q.dal3*em,bm=bt*e*q.dal2-bt*q.dal3*ep;
      for(int h=0;h<8;++h) work[U(i+r[h],d+sign*c[h])]+=(h<4?bp:bm)*q.awg[h];
    }
  }
  for(int d=ue0;d<ue0+ue_n;++d) {
    for(int i=q.ishgh;i>z.nf;--i) work[U(i-1,d)]+=work[U(i,d)]*q.fachfr;
    for(int i=1;i<=z.nf;++i)
      old[(i-1)*z.nd+(d-1+z.nd)%z.nd]+=work[U(i,d)]*q.jacobi*a.sig[i-1];
  }
  if(x>0.5f) {
    double b=bc*q.snlc1,bx=-b*ex*(double(t)*q.snlcs1/sq(x)+double(u)*q.snlcs2);
    if(x2>-1.e15f) bx+=b*(u*t)*std::exp(double(x2))*q.snlcs3;
    w.km_wam+=bx*(0.75f*dep); v.depth[p]+=bx*k*0.75;
  }
}
} // namespace swg::adj
