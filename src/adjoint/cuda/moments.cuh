#pragma once
#include "adjoint/cuda/guards.cuh"
#include "math/math.h"

namespace swg::adj::gpu {
// SWAN 41.51 swancom2.ftn:1742-1766. One explicit update, including QO.
__device__ inline void pull_frabre(real hm,real E,real kt,Moment& w) {
  if(!(hm>0 && E>0 && w.qb!=0)) return;
  real n=8.f*E,d=hm*hm,x=n/d,u=sqrt(kt),b=sqrt(x)/u;
  if(b<=0.2f||b>=1.f) return;
  real t=2.f*b-1.f,q=b>0.5f?t*t:0.f,b2=b*b,arg=(q-1.f)/b2;
  real z=math::Strict::expf(arg),num=b2*(q-z),den=b2-z;
  Acc bn=-Acc(1.)/den,bd=num/sq(den);
  Acc bz=-bd-bn*b2,ba=bz*exp(Acc(arg));
  Acc bq=Acc(1.)+bn*b2+ba/b2,bb2=bd+bn*(q-z)-ba*(q-1.f)/sq(b2);
  Acc bb=Acc(2.)*b*bb2+(b>0.5f?Acc(4.)*t*bq:Acc(0.));
  Acc bx=root_bar(x,(w.qb*bb)/u);
  w.E+=bx/d*Acc(8.);
  w.hm-=bx*n/sq(d)*Acc(2.)*hm;
}

// swancom2.ftn:2092-2155. SSURF guards cast the differences to REAL.
__device__ inline void pull_ssurf(const Slot& z,const Data& a,const M1PosParams& mp,
                       Moment& w,Param& v) {
  // FRABRE's constant-zero arm makes both SSURF factors identically
  // zero. It has no live path even when a tiny BB would square to zero.
  if(z.etot>0&&z.qb==0&&z.hm>0&&sqrtf(8.f*z.etot/(z.hm*z.hm))/sqrtf(mp.kteta)<=.2f) return;
  Acc h=z.hm,Q=z.qb,kt=mp.kteta,f=z.mw.sigm01,c=Acc(a.alpha)/mp.pi;
  Acc b=Acc(8.)*z.etot/(kt*(h*h));
  if(!(real(b)>0 && real(fabs(b-Q))>0)) return;
  Acc bw=w.temp2*kt,bs=(w.temp1+w.temp2)*kt;
  if(b<Acc(1.)) {
    Acc ws=c*Q*f/b,bu=bs/(b-Q),bd=-bs*(ws*(Acc(1.)-Q))/sq(b-Q);
    bw+=bu*(Acc(1.)-Q);
    w.qb+=-bu*ws-bd+bw/b*f*c;
    Acc bb=bd-bw*(c*Q*f)/sq(b);
    w.E+=Acc(8.)*bb/(kt*(h*h));
    w.hm-=bb*(Acc(8.)*z.etot)/sq(kt*(h*h))*kt*Acc(2.)*h;
    w.sigm01+=bw/b*(c*Q);
    v.alpha+=bw/b*f*Q/mp.pi;
  } else {
    w.sigm01+=bw*c;
    v.alpha+=bw*f/mp.pi;
  }
}

// SWAN 41.51 swancom2.ftn:334-386 SBOT. Keep the rounded pre-update
// operands of every executed step. This is not a converged-root derivative.
__device__ inline void pull_bottom(const Slot& z,const Data& a,const M1PosParams& mp,
                        int p,Acc seed,Moment& w,Param& v,Counts& counts) {
  if(!seed) return;
  real ub=z.ub2>0?sqrt(z.ub2):0.f;
  real abr=z.ab2>0?sqrt(2.f*z.ab2):.001f,fr=a.friction[p];
  Acc bu=0,bfr=0;
  if(mp.ibot==2) {
    bu=seed/mp.grav*fr;
    bfr=seed/mp.grav*ub;
  } else {
    real kn=fr==0?.001f:fr,ratio=abr/kn,fw=.3f;
    Acc b=seed/(math::detail::u32_to_f32(0x3fb504f3u)*mp.grav);
    if(ratio>1.57f) {
      auto tape=z.steps;
      real x=mp.pbot4+phys::m1_log10f(ratio),u=.3f;
      int count=0;
      bool converged=false;
      while(count<50) {
        real n=u+phys::m1_log10f(u)-x,d=1.f+1.f/u;
        tape[count++]={u,n,d};
        real prev=u;
        u=u-n/d;
        if(abs(prev-u)<1.e-4f) { converged=true; break; }
      }
      if(!converged) { add(counts.newton); return; }
      fw=1.f/(16.f*(u*u));
      Acc ba=-b*ub/sq(16.f*(u*u))*Acc(16.)*Acc(2.)*u,bx=0;
      while(count) {
        auto [r,n,d]=tape[--count];
        Acc bn=-ba/d,bd=ba*n/sq(d);
        bx-=bn;
        ba+=bn+bn/(r*log(Acc(10.)))-bd/sq(r);
      }
      Acc br=bx/(ratio*log(Acc(10.)));
      if(fr!=0) bfr=-br*abr/sq(kn);
      if(z.ab2>0) w.ab2+=root_bar(2.f*z.ab2,br/kn)*Acc(2.);
    }
    bu=b*fw;
  }
  if(z.ub2>0) w.ub2+=root_bar(z.ub2,bu);
  if(mp.varfr) v.friction+=bfr;
  else v.cf+=bfr;
}

// SINTGRL reverse, swancom1.ftn:5785-6030. Fresh QB overwrites its
// seed only on ETOT>0. SSURF sees both column carry and own sources.
template<bool Fast=false>
__device__ inline void scalars(Slot& z,const Data& a,const M1PosParams& mp,int p) {
  auto& v=a.bars;
  auto col=[&](int c)->real& {return v.x.col[c*a.npoint+p];};
  auto& w=z.moment;
  Acc bcf=0,b1=0,b2=0;
  auto parts=z.partial;
#pragma unroll 4
  for(int i=0;i<z.nf;++i) {
    auto& h=parts[i];
    if constexpr(!Fast) bcf+=h.bcf;
    b1+=h.temp1; b2+=h.temp2;
  }
  w.temp1=b1; w.temp2=b2;
  if constexpr(!Fast) if(mp.ibot>=2) pull_bottom(z,a,mp,p,bcf,w,v.param[p],*a.counts);
  if(mp.isurf) pull_ssurf(z,a,mp,w,v.param[p]);
    if(mp.isurf&&z.etot>0) {
      w.qb+=col(kColQB); col(kColQB)=0;
      pull_frabre(z.hm,z.etot,mp.kteta,w);
    }
    if(z.etot>1.e-20f) w.E+=root_bar(z.etot,Acc(4.)*col(kColHS));
    if(z.ub2>0) {
      w.ub2+=root_bar(z.ub2,col(kColUBOT));
      if(z.ab2>0&&col(kColTMBOT)!=0) {
        Acc bc=root_bar(z.ab2/z.ub2,mp.pi2*col(kColTMBOT));
        w.ab2+=bc/z.ub2; w.ub2-=(bc/z.ub2)*(Acc(z.ab2)/z.ub2);
      }
    }
    col(kColHS)=col(kColUBOT)=col(kColTMBOT)=0;
    if(!mp.itriad) col(kColURSELL)=col(kColBIPH)=0;
}

// e feeds energy, l feeds post-cap action. Combine the ordered
// direction partials on the leader before publishing the predictor.
__device__ inline void moment_bar(Slot& z,const Data& a,const M1PosParams& mp,int p,
                                  bool cold,const TTaskGeom& g,int L,int N,Epoch post) {
  BlockLane lane;
  auto& v=a.bars;
  const auto& w=z.moment;
  const auto& m=z.mw;
  int nf=z.nf,D=z.nd,l=nf-1;
  auto sig=a.sigpow6,s2=sig+nf,s3=sig+2*nf;
  real fxd=a.params.frintf_x_ddir,fr=a.params.frintf;
  lane.for_bins(nf,[&](int i) {
    Acc E=w.E;
  Acc bt=0,br=0,bact=0;
  if(z.etot>0) {
    if(m.actot>0) { E+=w.sm10/m.actot; bact=-(w.sm10/m.actot)*(Acc(z.etot)/m.actot); }
    if(m.etot1>0) {
      bt=w.sigm01/z.etot;
      E-=bt*(Acc(m.etot1)/z.etot);
    }
    if(m.edrktot>0) {
      Acc bq=Acc(2.)*(z.etot/m.edrktot)*w.km_wam;
      E+=bq/m.edrktot; br=-(bq/m.edrktot)*(Acc(z.etot)/m.edrktot);
    }
  }
  if(!i) z.be=E;
    int t=p*nf+i;
    Acc bad=bact+bt*s2[i],bed=0;
    if(z.etot>0) {
      real ad=z.f[i].l*sig[i]*fxd,ed=z.f[i].e*s2[i]*fxd;
      real sh=a.s2[t],k=a.k[t],root=sqrt(k);
      Acc broot=-br*ed/sq(root);
      bed=br/root+w.ab2/sh;
      bad+=w.ub2/sh*s3[i];
      v.s2[t]-=(w.ab2*ed+w.ub2*(ad*s3[i]))/sq(sh);
      if(i==l) {
        bad+=bact/fr*mp.pwtail5;
        bed+=bt/fr*sig[i]*mp.pwtail7+br/(root*fr)*mp.pwtail5;
        broot-=br*(mp.pwtail5*ed)/sq(root*fr)*fr;
      }
      v.k[t]+=root_bar(k,broot);
    }

    real bl0=real(bad*fxd*sig[i]),bed0=real(bed*fxd*s2[i]),partial=0;
    z.partial[i].alpm=bl0; z.partial[i].fpm=bed0;
    if(z.capped) for(int d=0;d<D;++d) {
      int j=i*D+d;
      real bl=z.bo[j]+bl0;
      if(z.old[j]>0) { partial+=bl*z.predicted[j]; bl*=z.fac; }
      else bl=0;
      z.bo[j]=bl+bed0;
    }
    z.partial[i].fac=partial;
  });
  lane.barrier();
  if(lane.leader()) {
    Acc bmax=0;
    if(z.capped) {
      Acc bfac=0;
      for(int i=0;i<nf;++i) bfac+=z.partial[i].fac;
      bmax=z.be+bfac/z.energy;
      z.be=-bfac*z.emax/sq(z.energy);
    }
    Acc bh=w.hm+.5f*z.hm*bmax;
    v.param[p].depth+=bh*a.gamma;
    v.param[p].gamma+=bh*a.dep[p];
  }
  lane.barrier();
  lane.for_bins(nf,[&](int i) {
    Acc sum=z.be*fxd*s2[i];
    if(i==l) sum+=z.be/fr*mp.pwtail6*fxd*s2[i];
    z.partial[i].u=real(sum);
  });
  lane.barrier();
  lane.for_bins(z.nb,[&](int j) {
    auto& h=z.partial[j/D];
    real b=z.bo[j];
    if(!z.capped) b=b+h.alpm+h.fpm;
    v.x.a[size_t(p)*z.nb+j]=b+h.u;
  });
  if(!cold) return;
  lane.barrier();
  lane.for_bins(nf,[&](int i) {
    auto bx=v.x.a+size_t(p)*z.nb+i*D;
    real bcg=0;
    for(int r=0;r<N;++r) {
      int d=dir(L,r,D);
      real pred=z.mask[d]&&z.predicted[i*D+d]>0?bx[d]:0.f;
      v.P[(p*z.W+r)*nf+i]=pred;
      if(!z.mask[d]) continue;
      auto up=[&](int u){return post.a[size_t(g.k[u]-1)*z.nb+i*D+d];};
      bcg+=pull_weight(g,a.cg[p*nf+i],a.ecos[d],a.esin[d],up(1),up(2),pred);
      bx[d]=0;
    }
    v.cg[p*nf+i]+=bcg;
  });
}
} // namespace swg::adj::gpu
