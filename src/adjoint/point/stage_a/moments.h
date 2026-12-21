#pragma once
#include "adjoint/point/stage_a/static.h"

namespace swg::adj {
struct MomentBar {
  double temp1=0,temp2=0,qb=0,hm=0,E=0,sigm01=0,sm10=0,km_wam=0,ub2=0,ab2=0;
};

// SWAN 41.51 swancom2.ftn:1742-1766. One explicit update, including QO.
inline void pull_frabre(float hm,float E,float kt,MomentBar& w) {
  if(!(hm>0 && E>0 && w.qb!=0)) return;
  float n=8.f*E,d=hm*hm,x=n/d,u=std::sqrt(kt),b=std::sqrt(x)/u;
  if(b<=0.2f||b>=1.f) return;
  float t=2.f*b-1.f,q=b>0.5f?t*t:0.f,b2=b*b,arg=(q-1.f)/b2;
  float z=ops<float>::expf(arg),num=b2*(q-z),den=b2-z;
  double bn=-1./den,bd=num/sq(den);
  double bz=-bd-bn*b2,ba=bz*std::exp(double(arg));
  double bq=1.+bn*b2+ba/b2,bb2=bd+bn*(q-z)-ba*(q-1.f)/sq(b2);
  double bb=2.*b*bb2+(b>0.5f?4.*t*bq:0.);
  double bx=sqrt_bar(x,(w.qb*bb)/u);
  w.E+=bx/d*8.;
  w.hm-=bx*n/sq(d)*2.*hm;
}

// swancom2.ftn:2092-2155. SSURF guards cast the differences to REAL.
inline void pull_ssurf(const Point<float>& z,const Tables<float>& a,const M1PosParams& mp,
                       MomentBar& w,TableBars& v) {
  double h=z.hm,Q=z.qb,kt=mp.kteta,f=z.mw.sigm01,c=double(a.alpha)/mp.pi;
  double b=8.*z.etot/(kt*(h*h));
  if(!(float(b)>0 && float(std::fabs(b-Q))>0)) return;
  double bw=w.temp2*kt,bs=(w.temp1+w.temp2)*kt;
  if(b<1.) {
    double ws=c*Q*f/b,bu=bs/(b-Q),bd=-bs*(ws*(1.-Q))/sq(b-Q);
    bw+=bu*(1.-Q);
    w.qb+=-bu*ws-bd+bw/b*f*c;
    double bb=bd-bw*(c*Q*f)/sq(b);
    w.E+=8.*bb/(kt*(h*h));
    w.hm-=bb*(8.*z.etot)/sq(kt*(h*h))*kt*2.*h;
    w.sigm01+=bw/b*(c*Q);
    v.alpha+=bw/b*f*Q/mp.pi;
  } else {
    w.sigm01+=bw*c;
    v.alpha+=bw*f/mp.pi;
  }
}

// swancom1.ftn:5785-6030. e feeds the energy sums even after EMAX.
// l feeds the action sums. old initially holds the post-cap seeds and
// becomes the pre-cap (post-SPREDT) bar on return.
inline void pull_moments(const Point<float>& z,const Tables<float>& a,const M1PosTables& b,
                         const M1PosParams& mp,int p,MomentBar w,TableBars& v,double* old) {
  const auto& m=z.mw;
  int nf=z.nf,D=z.nd,l=nf-1;
  auto sig=b.sigpow6.data(),s2=sig+nf,s3=sig+2*nf;
  float fxd=b.t.params.frintf_x_ddir,fr=b.t.params.frintf;
  double bt=0,br=0,bact=0;
  if(z.etot>0) {
    if(m.actot>0) { w.E+=w.sm10/m.actot; bact=-w.sm10*z.etot/sq(m.actot); }
    if(m.etot1>0) {
      bt=w.sigm01/z.etot;
      w.E-=w.sigm01*m.etot1/sq(z.etot);
    }
    if(m.edrktot>0) {
      double bq=2.*(z.etot/m.edrktot)*w.km_wam;
      w.E+=bq/m.edrktot; br=-bq*z.etot/sq(m.edrktot);
    }
  }
  double be=z.capped?0:w.E,bmax=z.capped?w.E:0,bfac=0;
  for(int i=0;i<nf;++i) {
    int t=p*nf+i;
    double bad=bact+bt*s2[i],bed=0;
    if(z.etot>0) {
      float ad=z.f[i].l*sig[i]*fxd,ed=z.f[i].e*s2[i]*fxd;
      float sh=a.s2[t],k=a.k[t],root=std::sqrt(k);
      double broot=-br*ed/sq(root);
      bed=br/root+w.ab2/sh;
      bad+=w.ub2/sh*s3[i];
      v.s2[t]-=(w.ab2*ed+w.ub2*(ad*s3[i]))/sq(sh);
      if(i==l) {
        bad+=bact/fr*mp.pwtail5;
        bed+=bt/fr*sig[i]*mp.pwtail7+br/(root*fr)*mp.pwtail5;
        broot-=br*(mp.pwtail5*ed)/sq(root*fr)*fr;
      }
      v.k[t]+=sqrt_bar(k,broot);
    }
    for(int d=0;d<D;++d) {
      int j=i*D+d;
      double bl=old[j]+bad*fxd*sig[i];
      if(z.capped) {
        if(z.old[j]>0) { bfac+=bl*z.predicted[j]; bl*=z.fac; }
        else bl=0;
      }
      old[j]=bl+bed*fxd*s2[i];
    }
  }
  if(z.capped) {
    be-=bfac*z.emax/sq(z.energy);
    bmax+=bfac/z.energy;
  }
  w.hm+=0.5*z.hm*bmax;
  v.depth[p]+=w.hm*a.gamma;
  double add_gamma=w.hm*a.dep[p]-v.gamma_c;
  double next_gamma=v.gamma+add_gamma;
  v.gamma_c=(next_gamma-v.gamma)-add_gamma;
  v.gamma=next_gamma;
  for(int i=0;i<nf;++i) {
    double sum=be*fxd*s2[i];
    if(i==l) sum+=be/fr*mp.pwtail6*fxd*s2[i];
    for(int d=0;d<D;++d) old[i*D+d]+=sum;
  }
}
} // namespace swg::adj
