#pragma once
#include "adjoint/cuda/guards.cuh"
#include "math/math.h"

namespace swg::adj::gpu {
// SWAN 41.51 swancom1.ftn:5785-6030 SINTGRL. One ordered fold per
// frequency, then one leader fold. Preserve both pre- and post-cap sums.
__device__ inline void moments(Slot& z,const Data& a,const M1PosParams& mp,int p) {
  BlockLane lane;
  int m=z.nf,D=z.nd,l=m-1;
  auto sig=a.sigpow6,s2=sig+m,s3=sig+2*m,s5=sig+4*m;
  auto kw=&a.k[p*m],sh=&a.s2[p*m];
  real fxd=a.params.frintf_x_ddir,fr=a.params.frintf,dep=a.dep[p];
  lane.for_bins(m,[&](int i) {
    real e=0;
    auto pred=z.predicted+i*D;
#pragma unroll 4
    for(int id=0;id<D;++id) e+=pred[id];
    z.f[i].e=e;
  });
  lane.barrier();
  if(lane.leader()) {
    real energy=0;
    for(int i=0;i<m;++i) energy+=z.f[i].e*s2[i]*fxd;
    z.energy=energy+z.f[l].e*s2[l]*fxd*mp.pwtail6/fr;
    z.hm=mp.isurf?a.gamma*dep:100.f;
    z.emax=.25f*(z.hm*z.hm);
    z.capped=mp.isurf&&z.energy>z.emax;
    z.etot=z.capped?z.emax:z.energy;
    z.fac=z.capped?z.emax/z.energy:0.f;
  }
  lane.barrier();
  lane.for_bins(m,[&](int i) {
    z.f[i].l=z.f[i].e;
    if(z.capped) {
      real sum=0;
      for(int id=0;id<D;++id) {
        int j=i*D+id;
        real v=z.predicted[j]*z.fac;
        z.old[j]=v>0?v:0.f;
        sum+=z.old[j];
      }
      z.f[i].l=sum;
    }
  });

  lane.barrier();
  if(!z.capped) lane.for_bins(z.nb,[&](int j){z.old[j]=z.predicted[j];});
  lane.barrier();
  // Compute independent products in parallel. The direction workspace
  // is disjoint from the following solve and is dead after this fold.
  auto partial=z.partial;
  if(z.etot>0) lane.for_bins(m,[&](int i) {
    real ad=z.f[i].l*sig[i]*fxd,ed=z.f[i].e*s2[i]*fxd;
    auto& t=partial[i];
    t.temp1=ad; t.temp2=ad*s2[i]; t.bcf=ad*s3[i]; t.fac=ad*s5[i];
    t.ct=ed/sqrtf(kw[i]); t.st=ed*kw[i];
    t.uf=ad*s3[i]/sh[i]; t.km=ed/sh[i];
  });
  lane.barrier();
  if(!lane.leader()) return;
  auto& w=z.mw;
  w={};
  w.km_wam=w.km01=w.sigm01=w.sigm_10=10.f;
  z.ub2=z.ab2=0;
  if(z.etot<=0) return;
  real act=0,e1=0,e2=0,e4=0,er=0,ek=0,ub=0,ab=0;

#pragma unroll 4
  for(int i=0;i<m;++i) {
    auto& t=partial[i];
    act+=t.temp1; e1+=t.temp2; e2+=t.bcf; e4+=t.fac;
    er+=t.ct; ek+=t.st; ub+=t.uf; ab+=t.km;
  }
  w.actot=act; w.etot1=e1; w.etot2=e2; w.etot4=e4;
  w.edrktot=er; w.ektot=ek; z.ub2=ub; z.ab2=ab;
  real ad=z.f[l].l*sig[l]*fxd,ed=z.f[l].e*s2[l]*fxd;
  w.actot+=mp.pwtail5*ad/fr;
  w.etot1+=mp.pwtail7*ed*sig[l]/fr;
  w.edrktot+=mp.pwtail5*ed/(sqrtf(kw[l])*fr);
  w.ektot+=mp.pwtail8*ed*kw[l]/fr;
  if(w.etot1>0) w.sigm01=w.etot1/z.etot;
  if(w.ektot>0) w.km01=w.ektot/z.etot;
  if(w.actot>0) w.sigm_10=z.etot/w.actot;
  if(w.edrktot>0) {
    real q=z.etot/w.edrktot;
    w.km_wam=q*q;
    w.sigm_wam=sqrtf(mp.grav*w.km_wam*math::strict::tanhf(w.km_wam*dep));
  }
}

// SWAN 41.51 swancom1.ftn:6418-6465 SOLMAT, :8289-8326 RESCALE.
__device__ inline Scale<real> solve(Row<real>* y,int N,Counts& counts) {
  auto pivot=[&](real x) {
    if(isfinite(x)&&fabsf(x)>1.e-20f) return x;
    add(counts.pivot);
    return copysignf(1.e-20f,x);
  };
  for(int r=1;r<N;++r) {
    auto& a=y[r]; auto& b=y[r-1];
    a.t=a.l/pivot(b.d);
    a.d-=a.t*b.u; a.r-=a.t*b.r;
  }
  for(int r=N-1;r>=0;--r) {
    auto& a=y[r];
    a.n=r+1<N?a.r-a.u*y[r+1].x:a.r;
    a.x=a.n/pivot(a.d);
  }
  Scale<real> s{};
  for(int r=0;r<N;++r) {
    real x=y[r].x; s.total+=x;
    if(x<0) s.negative=true;
    else s.positive+=x;
  }
  if(s.negative) s.factor=s.total/(s.positive<1.e-15f?1.e-15f:s.positive);
  return s;
}

// SWAN 41.51 swancom5.ftn:5025-5148 ADDDIS. Fold each chain in ISC/IDC
// order and commit in statement order (in particular, alias column 1).
__device__ inline void adddis(Slot& z,const M1PosParams& mp,const Data& a,const TTaskState& st) {
  auto col=[&](int j)->real& { return z.col[j]; };
  real dis1{},dis2{},dis3{},gen1{},red1{},red2{},tr1{},tr2{},arad{};
  int D=z.nd;
  for(int i=0;i<z.nf;++i) {
    real s=mp.ddir*mp.frintf*a.sig[i]*a.sig[i];
    for(int id=0;id<D;++id) {
      if(!z.mask[id]) continue;
      int j=id+D*i;
      auto& c=z.terms[j];
      int r=id+1-st.idcmin;
      if(r>=D) r-=D;
      bool active=r>=0 && r<=st.idcmax-st.idcmin;
      auto& row=z.rows[i*z.W+(active?r:0)];
      real v=z.solved[j];
      real left=(id==0&&!mp.fulcir)?real(0):z.solved[i*D+(id+D-1)%D];
      real right=(id==D-1&&!mp.fulcir)?real(0):z.solved[i*D+(id+1)%D];
      real d1=s*(real(0)+(active?z.f[i].cap:real(0))*v);
      real d2=s*(c.d0s+c.d1s*v),d3=s*(real(0)+c.d1b*v),g=s*(c.g0+c.g1*v);
      real q=s*(c.r0q+c.r1q*v),t=s*(c.r0t+c.r1t*v),x=s*(c.t01+c.t11*v);
      real y=s*(c.t02+c.t12*v+(active?row.l:real(0))*left+(active?row.u:real(0))*right);
      dis1=dis1+d1; dis2=dis2+d2; dis3=dis3+d3; gen1=gen1+g;
      red1=red1+fabsf(q); red2=red2+fabsf(t); tr1=tr1+fabsf(x); tr2=tr2+fabsf(y);
      arad=fabsf(arad-d1-d2-d3+g+q+t+real(0)-x-y);
    }
  }
  auto add=[&](int target,real amount) {
    int j=mp.tgt[target];
    if(j>=0) col(j)=col(j)+amount;
  };
  add(kM1TgtDSXW,dis1); add(kM1TgtDSXS,dis2); add(kM1TgtDSXB,dis3);
  for(int j=kM1TgtDSXL;j<=kM1TgtDSXI;++j) add(j,real(0));
  add(kM1TgtDISS,real(0)+dis1+dis2+dis3+real(0));
  add(kM1TgtGSXW,gen1); add(kM1TgtGENR,real(0)+gen1);
  add(kM1TgtRSXQ,red1); add(kM1TgtRSXT,red2);
  add(kM1TgtRSXB,real(0)); add(kM1TgtRSXC,real(0)); add(kM1TgtREDS,real(0)+red1+red2+real(0));
  add(kM1TgtTSXG,tr1); add(kM1TgtTSXT,tr2); add(kM1TgtTSXS,real(0));
  add(kM1TgtTRAN,real(0)+tr1+tr2+real(0)); add(kM1TgtRADS,arad);
}

// SWAN 41.51 swancom1.ftn:3289-3542 SWOMPU, :7293-7630 SOURCE.
// Pre supplies only the owner. Post supplies all completed upstream reads.
template<bool Backward,bool Fast=false>
__device__ inline void replay(const Data& a,Slot& z,const M1PosParams& mp,
    const TTaskGeom& g,const TTaskState& st,int sweep,bool predictor,Epoch pre,Epoch post) {
  using namespace phys;
  using M=math::Strict;
  BlockLane lane;
  int p=g.k[0]-1,n=a.npoint,m=z.nf,D=z.nd,nb=z.nb;
  int L=st.idcmin,H=st.idcmax,N=H-L+1;
  auto col=[&](int c)->real& {return z.col[c];};
  const auto* wp=mp.iwind?&a.wpt[p]:nullptr;
  real uf=wp?a.wind[p].uf[mp.wvar]:1.e-15f;
  auto ec=a.ecos,es=a.esin;
  auto cg=&a.cg[p*m],kw=&a.k[p*m];
  auto up=[&](int r,int j){return post.a[size_t(g.k[r]-1)*nb+j];};
  lane.for_bins(mp.ncols_dev,[&](int c) {
    col(c)=(!sweep&&((a.zero>>c)&1u))?0.f:pre.col[c*n+p];
  });
  if constexpr(Backward) if(lane.leader()) {
    z.cta_shifted=z.cta_clamped=z.cta_max_ratio=z.cta_philim=0;
    z.cta_dia_floor=z.cta_dcta_floor=z.cta_bb_zero=0;
  }
  lane.for_bins(D,[&](int d){ z.mask[d]=t_anybin(cg[0],ec[d],es[d],g.rdx,g.rdy); });
  lane.barrier();
  lane.for_bins(nb,[&](int j) {
    int i=j/D,d=j-i*D;
    real v=pre.a[size_t(p)*nb+j];
    if(predictor&&z.mask[d]&&t_in_sector(d+1,L,H,D)) {
      auto w=spredt_weight(g,cg[i],ec[d],es[d]);
      v=w.w*up(1,j)+w.v*up(2,j);
      v=v>0?v:0.f;
    }
    // Keep the pre-EMAX operand immutable through the cap and SPREDT pulls.
    z.predicted[j]=v;
  });
  lane.barrier();
  moments(z,a,mp,p);
  lane.barrier();
  auto& w=z.mw;
  real dep=a.dep[p];
  auto ac=[&](int d,int i){return z.old[i*D+d];};
  // WINDP2 swancom3.ftn:1300-1333. Preserve the IDDUM reduction.
  if constexpr(!Fast) if(mp.iwind==2) {
    lane.for_bins(m,[&](int i) {
      real sum=0;
      for(int r=wp->idwmin;r<=wp->idwmax;++r) sum+=ac(w_wrap(r,D),i);
      z.f[i].wind=sum;
    });
    lane.barrier();
  }
  if(lane.leader()) {
    if(wp&&mp.tgt[kM1TgtUSTAR]>=0) col(mp.tgt[kM1TgtUSTAR])=uf;
    real hs=col(kColHS)=z.etot>1.e-20f?4.f*sqrtf(z.etot):0.f;
    real ubot=col(kColUBOT)=z.ub2>0?sqrtf(z.ub2):0.f;
    col(kColTMBOT)=z.ub2>0&&z.ab2>0?mp.pi2*sqrtf(z.ab2/z.ub2):0.f;
    if(mp.itriad) {
      if(!sweep||(sweep==1&&g.ix==1)||(sweep==2&&g.iy==1)||(sweep==3&&g.ix==mp.mxc&&g.iy==1)) {
        real u=col(kColURSELL)=mp.grav*hs/(2.82842708f*(w.sigm01*w.sigm01)*(dep*dep));
        col(kColBIPH)=.5f*mp.triad.pi*(M::tanhf(mp.triad.ptriad[3]/u)-1.f);
      }
    } else col(kColURSELL)=col(kColBIPH)=0;
    z.urs=col(kColURSELL); z.biph=col(kColBIPH);
    int arm;
    if(mp.isurf&&z.etot>0) col(kColQB)=frabre(z.hm,z.etot,mp.kteta,&arm);
    z.qb=col(kColQB);
    z.surf=mp.isurf?ssurf_scalars(z.etot,z.hm,z.qb,w.sigm01,mp.kteta,a.alpha,mp.pi):SurfScalars{};
    if constexpr(!Fast) if(mp.ibot>=2) {
      real abr=z.ab2>0?sqrtf(2.f*z.ab2):.001f;
      auto c=m1_sbot_cfbot(mp.ibot,a.friction[p],mp.pbot4,ubot,abr,mp.grav);
      if(c.noconv) add(a.counts->newton);
      z.cfbot=c.cfbot;
    }
    if constexpr(!Fast) if(mp.iwind==2) {
      z.start=m-1;
      z.facint=0;
      z.crossed=false;
      for(int i=0;i<m;++i) if(mp.frinth*a.sig[i]>.7f*a.sigpkd[p]) {
        z.start=i;
        z.facint=(mp.frinth-.7f*a.sigpkd[p]/a.sig[i])/(mp.frinth-1.f/mp.frinth);
        z.crossed=true;
        break;
      }
      real e=0;
      for(int i=z.start;i<m;++i) {
        real s=a.sig[i],scale=i==z.start?z.facint*mp.frintf:mp.frintf;
        e+=scale*(s*s)*mp.ddir*z.f[i].wind;
      }
      e+=mp.pwtail6*(a.sig[m-1]*a.sig[m-1])*mp.ddir*z.f[m-1].wind;
      z.etotw=e;
      int arms=0;
      z.alpm=wndpar_alpm<M>(e,a.wind[p].speed,mp.grav,mp.pwind5,mp.pwind6abs,mp.pwind10,a.alpmd[p],&arms);
    }
  }
  lane.barrier();
  bool cap=mp.iwcap&&swcap7_active(z.etot,w,false);
  lane.for_bins(m,[&](int i) {
    if constexpr(!Fast) if(mp.iwind==2) z.f[i].alim=wndpar_alim1d<M>(z.alpm,kw[i],cg[i],a.sig[i],a.sigpkd[p]);
    else if(mp.limiter) z.f[i].alim=fabsf(mp.pn20*.0081f/(2.f*a.sig[i]*(kw[i]*kw[i]*kw[i])*cg[i]));
    if constexpr(Fast) if(mp.limiter) z.f[i].alim=fabsf(mp.pn20*.0081f/(2.f*a.sig[i]*(kw[i]*kw[i]*kw[i])*cg[i]));
    if(wp&&mp.iwind==5) z.f[i].wind=swind5_temp3(uf,kw[i],a.sig[i],mp.iwcap);
    z.f[i].cap=0;
    if(!cap) return;
    if(Fast||mp.iwcap==7) {
      bool frozen=mp.frozen_p&&a.hp;
      int j=p*m+i;
      if constexpr(Backward) {
        if(z.f[i].l<1.e-20f) {
          real ef=0;
          for(int d=0;d<D;++d) ef+=ac(d,i)*a.sig[i]*mp.pi2*mp.ddir;
          real bb=(1.f/mp.pi2)*cg[i]*(kw[i]*kw[i]*kw[i])*ef/mp.brkd;
          if(bb<=0) add_cta(z.cta_bb_zero);
        }
      }
      z.f[i].cap=swcap7_wcap<M>(ac,i,D,a.sig[i],kw[i],cg[i],uf,z.etot,w,mp.pi2,mp.ddir,mp.grav,
        mp.pwcap1,mp.brkd,frozen,frozen?a.hp[j]:0.f,frozen?a.fp[j]:0.f,frozen?a.f2[j]:0.f);
    } else if constexpr(!Fast) {
      real stp=w.km_wam*sqrtf(z.etot);
      real term=M::powf(stp/sqrtf(mp.pwcap2),2.f*mp.pwcap9);
      real kr=kw[i]/w.km_wam;
      z.f[i].cap=mp.pwcap1*((1.f-mp.pwcap10)+mp.pwcap10*M::powf(kr,mp.pwcap11))*term*w.sigm_10*kr;
    }
  });
  LtaPrepared lta{};
  DctaPrepared dcta{};
  Snl2Prepared dia{};
  unsigned events=0;
  if constexpr(!Fast) if(mp.itriad==1)
    events|=lta_prepare(lane,mp.triad,D,m,ac,a.sig,&a.qtl2[p*2*m],
                         w.sigm01,z.urs,z.biph,L,H,z.tri,z.work,&lta);
  if(mp.itriad==5)
    events|=dcta_prepare_with_qtl2(lane,mp.triad,D,m,ac,a.sig,a.qtl1,
      &a.qtl2[p*2*mp.triad.msc4d],w.sigm01,z.urs,z.biph,dep,L,H,z.tri,&dcta);
  lane.barrier();
  if(mp.iquad==2&&z.urs<mp.triad.ptriad[2])
    events|=snl2_prepare_compact(lane,mp.snl2,D,m,ac,a.sig,a.af11,dep,w.km_wam,L,H,z.work,&dia);
  if(lane.leader()) {
    z.lta=lta; z.dcta=dcta; z.dia=dia;
    if(events&kNlEvUncovered) add(a.counts->invalid);
  }
  if(Backward||z.capped||z.solved!=z.predicted||(!Fast&&mp.ladds)) {
    lane.for_bins(nb,[&](int j){ z.solved[j]=z.old[j]; if constexpr(!Fast) if(mp.ladds) z.terms[j]={}; });
  }
  lane.barrier();
  bool sord=st.flags&kTSordup,zero=st.flags&kTCadZero;
  real facta=mp.pwind1*mp.pi*(mp.pwind9*mp.pwind9)*(mp.pwind11*mp.pwind11)/(mp.grav*mp.grav);
  lane.for_bins(m,[&](int i) {
    auto& h=z.f[i];
    real sig=a.sig[i];
    if(!zero) {
      auto cl=[&](int r) {return sig/a.k[(g.k[r]-1)*m+i];};
      real dx=cl(4)-cl(1),dy=cl(3)-cl(2);
      h.cx=0.5f*g.rdx[0]*dx+0.5f*g.rdx[1]*dy;
      h.cy=0.5f*g.rdy[0]*dx+0.5f*g.rdy[1]*dy;
      h.ca=cg[i]/cl(0);
    } else h.cx=h.cy=h.ca=real(0);
  });
  lane.barrier();
  lane.for_bins(m*N,[&](int off) {
      int i=off/N,r=off%N,d=dir(L,r,D),j=i*D+d;
      auto& h=z.f[i];
      real sig=a.sig[i];
      Bin c{};
      Row<real> y{};
      real v=z.old[j];
      if(mp.ibot&&a.sbot[p*m+i].on) {
        real fac=a.facb[p*m+i];
        if constexpr(!Fast) if(mp.ibot>=2) fac=z.cfbot*fac;
        y.d=y.d+fac;
        c.d1b=c.d1b+fac;
      }
      ssurf_bin(z.surf,v,y.r,y.d,c.d0s,c.d1s);
      if(wp) {
        bool in=w_in_range(d,wp->idwmin,wp->idwmax,D);
        real co=ec[d]*a.wind[p].ct+es[d]*a.wind[p].st;
        if constexpr(!Fast) {
          if(mp.iwind==2) {
            if(in) {
              real dd=mp.dirdis_pow?a.dirdis[p*D+d]:real(2)/mp.pi*(co*co);
              c.alim=h.alim*dd;
              c.grow=v<=c.alim;
            }
            auto wind=wndpar_bin(c.grow,v,c.alim,co,sig,a.sigpkd[p],a.wind[p].speed,kw[i],
              facta,2.f*mp.pi,mp.pwind2,mp.pwind3,mp.pwind4,mp.pwind9,mp.grav);
            y.r=y.r+wind.exp_; y.d=y.d+wind.imp_;
            c.g0=c.g0+wind.exp_; c.g1=c.g1-wind.imp_;
          } else if(in) {
            real rate;
            if(mp.iwind==3) {
              real pr=0.25f*mp.pwind9*((28.f*uf*(kw[i]/sig))*co-1.f)*sig;
              rate=pr>real(0)?pr:real(0);
            } else rate=swind5_swineb(h.wind,co,sig,mp.iwcap);
            y.r=y.r+rate*v;
            c.g0=c.g0+rate*v;
          }
        } else if(in) {
          real rate=swind5_swineb(h.wind,co,sig,mp.iwcap);
          y.r=y.r+rate*v;
          c.g0=c.g0+rate*v;
        }
      }
      if(cap) y.d=y.d+h.cap;
      if constexpr(!Fast) if(z.lta.active) lta_bin(mp.triad,z.lta,D,d,i,sig,cg[i],v,y.r,y.d,c.r0t,c.r1t);
      if constexpr(Backward) if(z.dcta.active&&v<1.e-18f) add_cta(z.cta_dcta_floor);
      if(z.dcta.active) dcta_bin(z.dcta,D,d,i,cg[i],v,y.r,y.d,c.r0t,c.r1t);
      if(z.dia.active) {
        bool floor=false;
        snl2_bin(mp.snl2,z.dia,i+1,L+r,sig,v,y.r,y.d,c.r0q,c.r1q,&floor);
        if constexpr(Backward) if(floor||(c.r0q==0&&v*(sig*mp.snl2.jacobi)<=1.e-18f)) add_cta(z.cta_dia_floor);
      }
      auto edge=[&](int q) {
        return action_edge(g,(q==2||q==6),a.cg[(g.k[q]-1)*m+i],ec[d],es[d],up(q,j),q>=5);
      };
      auto e2=edge(1),e3=edge(2);
      real x=cg[i]*ec[d],u=cg[i]*es[d],diag,rhs;
      if(sord) {
        auto e6=edge(5),e7=edge(6);
        real mu=g.rdx[0]*x+g.rdy[0]*u,nu=g.rdx[1]*x+g.rdy[1]*u;
        diag=nu>mu ? 1.5f*mu+1.5f*nu : 1.5f*nu+1.5f*mu;
        rhs=nu>mu ? e2.t*e2.m-e6.t*e6.m+e3.t*e3.m-e7.t*e7.m
                  : e3.t*e3.m-e7.t*e7.m+e2.t*e2.m-e6.t*e6.m;
      } else {
        diag=(g.rdx[0]+g.rdx[1])*x+(g.rdy[0]+g.rdy[1])*u;
        rhs=e2.x*up(1,j)+e3.x*up(2,j)+e2.y*up(1,j)+e3.y*up(2,j);
      }
      y.r=y.r+rhs; y.d=y.d+diag;
      c.t01=real(0)-rhs; c.t11=real(0)+diag;
      if(z.mask[d]) {
        bool hasl=mp.fulcir||d>0,hasr=mp.fulcir||d<D-1;
        int dl=(d+D-1)%D,dr=(d+1)%D;
        auto cad_at=[&](int dd){return zero?real(0):h.ca*(es[dd]*h.cx-ec[dd]*h.cy);};
        real mid=cad_at(d),left=hasl?cad_at(dl):mid,right=hasr?cad_at(dr):mid;
        Side lo=side(a.params,left,mid),hi=side(a.params,mid,right);
        real r1{},r2{},d1=-lo.right*mid,d2=hi.left*mid;
        if(!hasl&&mid<real(0)) d1=-lo.left*left-lo.right*mid;
        else if(hasl&&z.mask[dl]) y.l=real(0)-lo.left*left;
        else r1=lo.left*left*(hasl?z.old[i*D+dl]:real(0));
        if(!hasr&&mid>real(0)) d2=hi.left*mid+hi.right*right;
        else if(hasr&&z.mask[dr]) y.u=real(0)+hi.right*right;
        else r2=-hi.right*right*(hasr?z.old[i*D+dr]:real(0));
        y.d=y.d+d1+d2; y.r=y.r+r1+r2;
        c.t02=real(0)-r1-r2; c.t12=real(0)+d1+d2;
      }
      if(mp.pn30>0) {
        real as=mp.pn30*sig;
        y.d=y.d+as; y.r=y.r+as*v;
      }
      if(!mp.fulcir&&!z.mask[d]) { y={}; y.r=v; y.d=real(1); }
      z.rows[i*z.W+r]=y;
      if constexpr(Backward) {
        z.tmp[i*z.W+r].d=y.d;
        z.tmp[i*z.W+r].shift=c.r1q;
      }
      if constexpr(!Fast) if(mp.ladds||mp.iwind==2) z.terms[j]=c;
  });
  lane.barrier();
  lane.for_bins(m,[&](int i) {
    auto& h=z.f[i];
    auto row=&z.rows[i*z.W];
    h.scale=solve(row,N,*a.counts);
    for(int r=0;r<N;++r) {
      real x=row[r].x;
      if(h.scale.negative) {
        if(x<0) x=0;
        if(h.scale.factor>=0) x*=h.scale.factor;
      }
      z.solved[i*D+dir(L,r,D)]=x;
    }
  });
  lane.barrier();
  if constexpr(!Fast) {
    if(mp.ladds&&lane.leader()) adddis(z,mp,a,st);
    lane.barrier();
  }
}

// swancom1.ftn PHILIM, swancom3.ftn WINDP3.
template<bool Fast=false>
__device__ inline real output(const Data& a,const Slot& z,const M1PosParams& mp,
                              int p,int i,int d,int L,int H) {
  int j=i*z.nd+d;
  real x=z.solved[j];
  if(mp.limiter&&z.mask[d]) {
    real lim=z.f[i].alim;
    if(x>z.old[j]+lim) x=z.old[j]+lim;
    if(z.qb<mp.pn28&&x<z.old[j]-lim) x=z.old[j]-lim;
  }
  if constexpr(!Fast) if(mp.iwind==2&&phys::t_in_sector(d+1,L,H,z.nd)) {
    auto& c=z.terms[j];
    if(c.grow?x>c.alim:x<c.alim) x=c.alim;
  }
  return x;
}
} // namespace swg::adj::gpu
