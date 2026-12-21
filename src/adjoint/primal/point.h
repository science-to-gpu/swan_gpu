#pragma once
#include <algorithm>
#include "adjoint/primal/tables.h"
#include "adjoint/primal/transport.h"
#include "phys/transport_prep.h"
#include "adjoint/primal/implicit.h"

namespace swg::adj {
// One reusable CPU point slot. r,d are overwritten by the exact Thomas pass.
// State arrays are SWAN direction-fast. Row and message arrays are sector-fast.
template<class T> struct Point {
  using M=Sources<T>;
  using D=WideT<T>;
  struct Bin {
    T d0s,d1s,d1b,g0,g1,r0q,r1q,r0t,r1t,t01,t11,t02,t12,alim;
    bool grow;
  };
  struct Freq { T e,l,ca,cx,cy,cap,alim; Scale<T> scale; };
  int nd,nf,W,nb;
  std::vector<T> predicted,old,solved,cad,work,tri;
  std::vector<uint8_t> mask;
  std::vector<Bin> terms;
  std::vector<Row<T>> rows,assembled;
  std::vector<LinearRow> tmp;
  std::vector<Freq> f;
  typename M::Snl2Prepared dia;
  typename M::LtaPrepared lta;
  typename M::DctaPrepared dcta;
  typename M::SurfScalars surf;
  typename M::WMoments mw;
  T energy,etot,emax,fac,ub2,ab2,hm,qb,urs,biph,cfbot,alpm;
  bool capped;
  explicit Point(const M1PosTables& b): nd(b.t.mdc),nf(b.t.msc),W(b.t.max_sector_dirs),nb(nd*nf),
    predicted(nb),old(nb),solved(nb),cad(nb),work(b.ws_reals),tri(b.ws_reals),
    mask(nd),terms(nb),rows(W*nf),assembled(W*nf),tmp(W),f(nf) {}
};

// SWAN 41.51 swancom1.ftn:5785-6030 SINTGRL. Keep both row sums live.
template<class T>
void moments(Point<T>& z,const Tables<T>& a,const M1PosTables& b,const M1PosParams& mp,
             int p,Trace& tr) {
  using M=Sources<T>;
  int m=z.nf,D=z.nd,l=m-1;
  auto sig=b.sigpow6.data(),s2=sig+m,s3=sig+2*m,s5=sig+4*m;
  auto kw=&a.k[p*m], sh=&a.s2[p*m];
  float fxd=b.t.params.frintf_x_ddir,fr=b.t.params.frintf;
  T dep=a.dep[p];
  z.energy=T(0);
  for(int i=0;i<m;++i) {
    T e=T(0);
    for(int id=0;id<D;++id) e=e+z.predicted[i*D+id];
    z.f[i].e=e;
    z.energy=z.energy+e*s2[i]*fxd;
  }
  z.energy=z.energy+z.f[l].e*s2[l]*fxd*mp.pwtail6/fr;
  z.hm=mp.isurf?a.gamma*dep:T(100);
  z.emax=0.25f*(z.hm*z.hm);
  z.capped=tr.mark(Emax,mp.isurf&&z.energy>z.emax);
  z.etot=z.capped?z.emax:z.energy;
  z.fac=z.capped?z.emax/z.energy:T(0);
  auto& w=z.mw;
  w={};
  w.km_wam=w.km01=w.sigm01=w.sigm_10=T(10);
  z.ub2=z.ab2=T(0);
  for(int i=0;i<m;++i) {
    T sum=T(0);
    if(z.capped) {
      for(int id=0;id<D;++id) {
        int j=i*D+id;
        T v=z.fac*z.predicted[j];
        z.old[j]=v>T(0)?v:T(0);
        sum=sum+z.old[j];
      }
    } else {
      sum=z.f[i].e;
      std::copy_n(&z.predicted[i*D],D,&z.old[i*D]);
    }
    z.f[i].l=sum;
    if(z.etot<=T(0)) continue;
    T ad=sum*sig[i]*fxd,ed=z.f[i].e*s2[i]*fxd;
    w.actot=w.actot+ad;
    w.etot1=w.etot1+ad*s2[i];
    w.etot2=w.etot2+ad*s3[i];
    w.etot4=w.etot4+ad*s5[i];
    w.edrktot=w.edrktot+ed/M::sqrt_r(kw[i]);
    w.ektot=w.ektot+ed*kw[i];
    z.ub2=z.ub2+ad*s3[i]/sh[i];
    z.ab2=z.ab2+ed/sh[i];
  }
  if(z.etot<=T(0)) return;
  T ad=z.f[l].l*sig[l]*fxd,ed=z.f[l].e*s2[l]*fxd;
  w.actot=w.actot+mp.pwtail5*ad/fr;
  w.etot1=w.etot1+mp.pwtail7*ed*sig[l]/fr;
  w.edrktot=w.edrktot+mp.pwtail5*ed/(M::sqrt_r(kw[l])*fr);
  w.ektot=w.ektot+mp.pwtail8*ed*kw[l]/fr;
  if(w.etot1>T(0)) w.sigm01=w.etot1/z.etot;
  if(w.ektot>T(0)) w.km01=w.ektot/z.etot;
  if(w.actot>T(0)) w.sigm_10=z.etot/w.actot;
  if(w.edrktot>T(0)) {
    T q=z.etot/w.edrktot;
    w.km_wam=q*q;
    w.sigm_wam=M::sqrt_r(mp.grav*w.km_wam*M::tanhf(w.km_wam*dep));
  }
}

// SWAN 41.51 swancom5.ftn:5025-5148 ADDDIS. Fold each chain in ISC/IDC
// order and commit in statement order (in particular, alias column 1).
template<class T,class Column> void adddis(Point<T>& z,const M1PosParams& mp,
    const Tables<T>& a,const TTaskState& st,Column col) {
  using M=ops<T>;
  T dis1{},dis2{},dis3{},gen1{},red1{},red2{},tr1{},tr2{},arad{};
  int D=z.nd;
  for(int i=0;i<z.nf;++i) {
    T s=mp.ddir*mp.frintf*a.sig[i]*a.sig[i];
    for(int id=0;id<D;++id) {
      if(!z.mask[id]) continue;
      int j=id+D*i;
      auto& c=z.terms[j];
      int r=id+1-st.idcmin;
      if(r>=D) r-=D;
      bool active=r>=0 && r<=st.idcmax-st.idcmin;
      auto& row=z.rows[i*z.W+(active?r:0)];
      T v=z.solved[j];
      T left=(id==0&&!mp.fulcir)?T(0):z.solved[i*D+(id+D-1)%D];
      T right=(id==D-1&&!mp.fulcir)?T(0):z.solved[i*D+(id+1)%D];
      T d1=s*(T(0)+(active?z.f[i].cap:T(0))*v);
      T d2=s*(c.d0s+c.d1s*v),d3=s*(T(0)+c.d1b*v),g=s*(c.g0+c.g1*v);
      T q=s*(c.r0q+c.r1q*v),t=s*(c.r0t+c.r1t*v),x=s*(c.t01+c.t11*v);
      T y=s*(c.t02+c.t12*v+(active?row.l:T(0))*left+(active?row.u:T(0))*right);
      dis1=dis1+d1; dis2=dis2+d2; dis3=dis3+d3; gen1=gen1+g;
      red1=red1+M::abs(q); red2=red2+M::abs(t); tr1=tr1+M::abs(x); tr2=tr2+M::abs(y);
      arad=M::abs(arad-d1-d2-d3+g+q+t+T(0)-x-y);
    }
  }
  auto add=[&](int target,T amount) {
    int j=mp.tgt[target];
    if(j>=0) col(j)=col(j)+amount;
  };
  add(kM1TgtDSXW,dis1); add(kM1TgtDSXS,dis2); add(kM1TgtDSXB,dis3);
  for(int j=kM1TgtDSXL;j<=kM1TgtDSXI;++j) add(j,T(0));
  add(kM1TgtDISS,T(0)+dis1+dis2+dis3+T(0));
  add(kM1TgtGSXW,gen1); add(kM1TgtGENR,T(0)+gen1);
  add(kM1TgtRSXQ,red1); add(kM1TgtRSXT,red2);
  add(kM1TgtRSXB,T(0)); add(kM1TgtRSXC,T(0)); add(kM1TgtREDS,T(0)+red1+red2+T(0));
  add(kM1TgtTSXG,tr1); add(kM1TgtTSXT,tr2); add(kM1TgtTSXS,T(0));
  add(kM1TgtTRAN,T(0)+tr1+tr2+T(0)); add(kM1TgtRADS,arad);
}

// SWAN 41.51 swancom1.ftn:3289-3542 SWOMPU, :7293-7630 SOURCE.
// Own reads are from pre. Every mutable neighbor is an upstream post read.
// For a live sweep pre and post can alias: there is exactly one owner write.
template<class T>
void adj_point_primal(const M1PosTables& b,const Tables<T>& a,const M1PosParams& mp,
                      int sweep,int task,bool predictor,const State<T>& pre,const State<T>& post,
                      State<T>& out,Point<T>& z,Trace& tr) {
  using M=Sources<T>;
  auto& t=b.t;
  if constexpr(!std::is_same_v<T,float>) tr.linear.check(b.base.iquad,b.base.iwind);
  auto& g=t.level_geom[sweep][task];
  auto& st=t.level_state[sweep][task];
  int p=g.k[0]-1,n=t.npoint,m=t.msc,D=t.mdc,nb=z.nb;
  int L=st.idcmin,H=st.idcmax,N=H-L+1;
  T* own=out.a.data()+size_t(p)*nb;
  auto col=[&](int c)->T& {return out.col[c*n+p];};
  if(&out!=&pre) {
    std::copy_n(pre.a.data()+size_t(p)*nb,nb,own);
    for(int c=0;c<mp.ncols_dev;++c) col(c)=pre.col[c*n+p];
  }
  for(int j=0;j<5;++j) tr.mark(WetScheme,(st.flags>>j)&1);
  if(st.flags&kTDry) {
    std::fill_n(own,nb,T(0)); col(kColHS)=T(0); return;
  }
  if(st.flags&(kTNoUpwind|kTNoBins)) return;
  require(N>0 && N<=z.W,"sector exceeds W");
  const auto* wp=mp.iwind?&b.forcing.wpt[p]:nullptr;
  T uf=wp?a.wind[p].uf[mp.wvar]:T(1.e-15f);
  if(wp && mp.tgt[kM1TgtUSTAR]>=0) col(mp.tgt[kM1TgtUSTAR])=uf;
  auto ec=t.ecos.data(),es=t.esin.data();
  auto cg=&a.cg[p*m],kw=&a.k[p*m];
  auto up=[&](int r,int j){return post.a[size_t(g.k[r]-1)*nb+j];};
  std::copy_n(own,nb,z.predicted.data());
  for(int d=0;d<D;++d) {
    z.mask[d]=tr.mark(Sector,phys::t_anybin(value(cg[0]),ec[d],es[d],g.rdx,g.rdy));
    tr.mark(Sector,phys::t_in_sector(d+1,L,H,D));
  }
  if(predictor) for(int r=0;r<N;++r) {
    int d=dir(L,r,D);
    if(z.mask[d]) for(int i=0;i<m;++i) {
      auto w=spredt_weight(g,cg[i],ec[d],es[d]);
      int j=i*D+d;
      T v=w.w*up(1,j)+w.v*up(2,j);
      z.predicted[j]=tr.mark(Predictor,v>T(0))?v:T(0);
    }
  }

  moments(z,a,b,mp,p,tr);
  auto& w=z.mw;
  T dep=a.dep[p];
  if(tr.certify_pass) {
    auto& arms=tr.source_arms;
    arms.add(z.etot>T(0)); arms.add(z.etot>T(1.e-20f));
    arms.add(z.ub2>T(0)); arms.add(z.ab2>T(0));
    arms.add(w.actot>T(0)); arms.add(w.etot1>T(0)); arms.add(w.ektot>T(0));
    arms.add(w.edrktot>T(0));
    if(z.capped) for(auto v:z.old) arms.add(v>T(0));
  }
  T hs=col(kColHS)=z.etot>T(1.e-20)?4.f*M::sqrt_r(z.etot):T(0);
  T ubot=col(kColUBOT)=z.ub2>T(0)?M::sqrt_r(z.ub2):T(0);
  col(kColTMBOT)=z.ub2>T(0)&&z.ab2>T(0)?mp.pi2*M::sqrt_r(z.ab2/z.ub2):T(0);
  if(mp.itriad) {
    if(!sweep || (sweep==1&&g.ix==1) || (sweep==2&&g.iy==1) ||
        (sweep==3&&g.ix==mp.mxc&&g.iy==1)) {
      T u=col(kColURSELL)=mp.grav*hs/(T(2.82842708)*(w.sigm01*w.sigm01)*(dep*dep));
      if(u==T(0)) {
        tr.counters[perturb(u)==0?kAdjCntZeroInactive:kAdjCntSingularity]++;
        col(kColBIPH)=T(0.5)*mp.triad.pi*(T(math::strict::tanhf(mp.triad.ptriad[3]/value(u)))-T(1));
      } else col(kColBIPH)=T(0.5)*mp.triad.pi*(M::tanhf(mp.triad.ptriad[3]/u)-T(1));
    }
  } else col(kColURSELL)=col(kColBIPH)=T(0);
  z.urs=col(kColURSELL); z.biph=col(kColBIPH);
  if(mp.isurf&&z.etot>T(0)) {
    int arm;
    col(kColQB)=M::frabre(z.hm,z.etot,mp.kteta,&arm);
    if(tr.certify_pass) {
      tr.source_arms.add(arm==0); tr.source_arms.add(arm==2);
      tr.source_arms.add(M::sqrt_r(8.f*z.etot/(z.hm*z.hm))/M::sqrt_r(T(mp.kteta))>T(.5f));
    }
  }
  z.qb=col(kColQB);
  z.surf={};
  if(mp.isurf) z.surf=M::ssurf_scalars(z.etot,z.hm,z.qb,w.sigm01,mp.kteta,a.alpha,mp.pi);
  tr.mark(SurfGuard,z.surf.arm!=0); tr.mark(SurfGe1,z.surf.arm==2);
  if(mp.ibot>=2) {
    T abr=z.ab2>T(0)?M::sqrt_r(T(2)*z.ab2):T(0.001f);
    auto c=M::m1_sbot_cfbot(mp.ibot,a.friction[p],mp.pbot4,ubot,abr,mp.grav,tr);
    tr.mark(Madsen,c.arm==1); tr.mark(Madsen,false);
    z.cfbot=c.cfbot;
  }

  auto ac=[&](int d,int i){return z.old[i*D+d];};
  if(mp.iwind==2) {
    T e=M::windp2_etotw(ac,a.sig.data(),m,D,wp->idwmin,wp->idwmax,a.sigpkd[p],
                        mp.frinth,mp.frintf,mp.ddir,mp.pwtail6);
    int arms=0;
    z.alpm=M::wndpar_alpm(e,a.wind[p].speed,mp.grav,mp.pwind5,mp.pwind6abs,mp.pwind10,a.alpmd[p],&arms);
    for(int i=0;i<m;++i) {
      tr.mark(WindBand,a.sig[i]*mp.frinth>0.7f*a.sigpkd[p]);
      z.f[i].alim=M::wndpar_alim1d(z.alpm,kw[i],cg[i],a.sig[i],a.sigpkd[p]);
    }
  }
  bool cap=mp.iwcap && M::swcap7_active(z.etot,w,false);
  if(tr.certify_pass) tr.source_arms.add(cap);
  for(int i=0;i<m;++i) {
    z.f[i].cap=T(0);
    if(!cap) continue;
    if(mp.iwcap==7) {
      bool frozen=mp.frozen_p && !a.hp.empty();
      int j=p*m+i;
      z.f[i].cap=M::swcap7_wcap(ac,i,D,a.sig[i],kw[i],cg[i],uf,z.etot,w,mp.pi2,mp.ddir,mp.grav,
        mp.pwcap1,mp.brkd,frozen,frozen?a.hp[j]:T(0),frozen?a.fp[j]:T(0),frozen?a.f2[j]:T(0),
        tr.census?&tr.stats:nullptr);
    } else {
      T stp=w.km_wam*M::sqrt_r(z.etot);
      T term=M::powf(stp/M::sqrt_r(mp.pwcap2),2.f*mp.pwcap9);
      T kr=kw[i]/w.km_wam;
      z.f[i].cap=mp.pwcap1*((1.f-mp.pwcap10)+mp.pwcap10*M::powf(kr,mp.pwcap11))*term*w.sigm_10*kr;
    }
  }
  SerialLane lane;
  z.dia={}; z.lta={}; z.dcta={};
  if(mp.itriad && tr.mark(Triad,!(z.urs<mp.triad.ptriad[4]))) {
    if(mp.itriad==1) M::lta_prepare(lane,mp.triad,D,m,ac,a.sig.data(),&a.qtl2[p*2*m],
      w.sigm01,z.urs,z.biph,L,H,z.tri.data(),z.work.data(),&z.lta);
    else M::dcta_prepare_with_qtl2(lane,mp.triad,D,m,ac,a.sig.data(),a.qtl1.data(),
      &a.qtl2[p*2*mp.triad.msc4d],w.sigm01,z.urs,z.biph,dep,L,H,z.tri.data(),&z.dcta);
  }
  if(mp.iquad==2 && tr.mark(Quad,z.urs<mp.triad.ptriad[2])) {
    if(tr.certify_pass) tr.source_arms.add(.75f*dep*w.km_wam>T(.5f));
    auto ev=M::snl2_prepare_compact(lane,mp.snl2,D,m,ac,a.sig.data(),a.af11.data(),dep,
                                   w.km_wam,L,H,z.work.data(),&z.dia);
    require(!(ev&kNlEvUncovered),"DIA range");
  }

  bool sord=st.flags&kTSordup,zero=st.flags&kTCadZero;
  T facta=mp.pwind1*mp.pi*(mp.pwind9*mp.pwind9)*(mp.pwind11*mp.pwind11)/(mp.grav*mp.grav);
  z.solved=z.old;
  if(mp.ladds) std::fill(z.terms.begin(),z.terms.end(),typename Point<T>::Bin{});
  for(int i=0;i<m;++i) {
    auto& h=z.f[i];
    T sig=a.sig[i];
    if(!zero) {
      auto cl=[&](int r) {return sig/a.k[(g.k[r]-1)*m+i];};
      T dx=cl(4)-cl(1),dy=cl(3)-cl(2);
      h.cx=0.5f*g.rdx[0]*dx+0.5f*g.rdx[1]*dy;
      h.cy=0.5f*g.rdy[0]*dx+0.5f*g.rdy[1]*dy;
      h.ca=cg[i]/cl(0);
    } else h.cx=h.cy=h.ca=T(0);
    for(int d=0;d<D;++d) {
      T v=z.cad[i*D+d]=zero?T(0):h.ca*(es[d]*h.cx-ec[d]*h.cy);
      tr.mark(CadSign,v>T(1.e-8)); tr.mark(CadSign,v<T(-1.e-8));
    }
    auto row=&z.rows[i*z.W];
    for(int r=0;r<N;++r) {
      int d=dir(L,r,D),j=i*D+d;
      auto& c=z.terms[j]; c={};
      auto& y=row[r]; y={};
      T v=z.old[j];
      if(mp.ibot&&b.sbot[p*m+i].on) {
        T fac=a.facb[p*m+i];
        if(mp.ibot>=2) fac=z.cfbot*fac;
        y.d=y.d+fac;
        c.d1b=c.d1b+fac;
      }
      M::ssurf_bin(z.surf,v,y.r,y.d,c.d0s,c.d1s);
      if(wp) {
        bool in=M::w_in_range(d,wp->idwmin,wp->idwmax,D);
        T co=ec[d]*a.wind[p].ct+es[d]*a.wind[p].st;
        if(mp.iwind==2) {
          if(in) {
            T dd=mp.dirdis_pow?a.dirdis[p*D+d]:T(2)/mp.pi*(co*co);
            c.alim=h.alim*dd;
            c.grow=tr.mark(WindGrowth,v<=c.alim);
          }
          tr.mark(WindBand,sig>=0.7f*a.sigpkd[p]);
          auto wind=M::wndpar_bin(c.grow,v,c.alim,co,sig,a.sigpkd[p],a.wind[p].speed,kw[i],
            facta,2.f*mp.pi,mp.pwind2,mp.pwind3,mp.pwind4,mp.pwind9,mp.grav);
          y.r=y.r+wind.exp_; y.d=y.d+wind.imp_;
          c.g0=c.g0+wind.exp_; c.g1=c.g1-wind.imp_;
        } else if(in) {
          T rate;
          if(mp.iwind==3) {
            T pr=0.25f*mp.pwind9*((28.f*uf*(kw[i]/sig))*co-1.f)*sig;
            rate=pr>T(0)?pr:T(0);
          } else rate=M::swind5_swineb(M::swind5_temp3(uf,kw[i],sig,mp.iwcap),co,sig,mp.iwcap);
          y.r=y.r+rate*v;
          c.g0=c.g0+rate*v;
        }
      }
      if(cap) y.d=y.d+h.cap;
      if(z.lta.active) M::lta_bin(mp.triad,z.lta,D,d,i,sig,cg[i],v,y.r,y.d,c.r0t,c.r1t);
      if(z.dcta.active) M::dcta_bin(z.dcta,D,d,i,cg[i],v,y.r,y.d,c.r0t,c.r1t);
      if(tr.certify_pass) {
        if(z.dcta.active) tr.source_arms.add(v>=T(1.e-18f));
        if(z.lta.active) {
          tr.source_arms.add(sig<mp.triad.ptriad[1]*w.sigm01);
          tr.source_arms.add(z.lta.sa[j]>T(0)); tr.source_arms.add(z.lta.sa3[j]>T(0));
          tr.source_arms.add(c.r0t>T(0)); tr.source_arms.add(v*(sig*2.f*mp.pi)>T(1.e-18f));
        }
      }
      if(tr.census&&z.dcta.active) {
        auto& n=tr.stats;
        n.arm(value(v),value(v)>=1.e-18f,n.dcta_floor,n.dcta_live,n.min_dcta);
      }
      if(z.dia.active) {
        bool floor=false;
        M::snl2_bin(mp.snl2,z.dia,i+1,L+r,sig,v,y.r,y.d,c.r0q,c.r1q,&floor);
        tr.mark(Floor,floor); tr.mark(Split,c.r0q>T(0));
        if(tr.census&&value(c.r0q)==0) {
          auto& n=tr.stats;
          float arg=value(v)*(value(sig)*mp.snl2.jacobi);
          n.arm(arg,arg>1.e-18f,n.dia_floor,n.dia_live,n.min_dia);
        }
      }

      auto edge=[&](int q) {
        return action_edge(g,(q==2||q==6),a.cg[(g.k[q]-1)*m+i],ec[d],es[d],up(q,j),q>=5);
      };
      auto e2=edge(1),e3=edge(2);
      T x=cg[i]*ec[d],u=cg[i]*es[d],diag,rhs;
      if(sord) {
        auto e6=edge(5),e7=edge(6);
        T mu=g.rdx[0]*x+g.rdy[0]*u,nu=g.rdx[1]*x+g.rdy[1]*u;
        diag=nu>mu ? 1.5f*mu+1.5f*nu : 1.5f*nu+1.5f*mu;
        rhs=nu>mu ? e2.t*e2.m-e6.t*e6.m+e3.t*e3.m-e7.t*e7.m
                  : e3.t*e3.m-e7.t*e7.m+e2.t*e2.m-e6.t*e6.m;
      } else {
        diag=(g.rdx[0]+g.rdx[1])*x+(g.rdy[0]+g.rdy[1])*u;
        rhs=e2.x*up(1,j)+e3.x*up(2,j)+e2.y*up(1,j)+e3.y*up(2,j);
      }
      y.r=y.r+rhs; y.d=y.d+diag;
      c.t01=T(0)-rhs; c.t11=T(0)+diag;
      if(z.mask[d]) {
        bool hasl=mp.fulcir||d>0,hasr=mp.fulcir||d<D-1;
        int dl=(d+D-1)%D,dr=(d+1)%D;
        T mid=z.cad[j],left=hasl?z.cad[i*D+dl]:mid,right=hasr?z.cad[i*D+dr]:mid;
        Side lo=side(t.params,left,mid),hi=side(t.params,mid,right);
        T r1{},r2{},d1=-lo.right*mid,d2=hi.left*mid;
        if(!hasl&&mid<T(0)) d1=-lo.left*left-lo.right*mid;
        else if(hasl&&z.mask[dl]) y.l=T(0)-lo.left*left;
        else r1=lo.left*left*(hasl?z.old[i*D+dl]:T(0));
        if(!hasr&&mid>T(0)) d2=hi.left*mid+hi.right*right;
        else if(hasr&&z.mask[dr]) y.u=T(0)+hi.right*right;
        else r2=-hi.right*right*(hasr?z.old[i*D+dr]:T(0));
        y.d=y.d+d1+d2; y.r=y.r+r1+r2;
        c.t02=T(0)-r1-r2; c.t12=T(0)+d1+d2;
      }
      if(mp.pn30>0) {
        T as=mp.pn30*sig;
        y.d=y.d+as; y.r=y.r+as*v;
      }
      if(!mp.fulcir&&!z.mask[d]) { y={}; y.r=v; y.d=T(1); }
    }
    if(tr.linear.implicit()&&z.dia.active) std::copy_n(row,N,&z.assembled[i*z.W]);
    thomas(row,N,tr);
    if constexpr(!std::is_same_v<T,float>) linear_solve(z,a,mp,i,L,N,tr);
    h.scale=rescale(row,N,tr);
    for(int r=0;r<N;++r) z.solved[i*D+dir(L,r,D)]=scaled(h.scale,row[r].x);
  }
  if(mp.ladds) adddis(z,mp,a,st,col);
  std::copy_n(z.solved.data(),nb,own);
  // swancom1.ftn PHILIM, swancom3.ftn WINDP3
  if(mp.limiter) {
    bool low=tr.mark(LowLimiter,z.qb<mp.pn28);
    for(int i=0;i<m;++i) {
      T k=kw[i];
      T lim=M::abs((mp.pn20*T(0.0081))/(2.f*a.sig[i]*(k*k*k)*cg[i]));
      for(int d=0;d<D;++d) if(z.mask[d]) {
        int j=i*D+d;
        if(tr.mark(Limiter,own[j]>z.old[j]+lim)) own[j]=z.old[j]+lim;
        if(tr.mark(Limiter,low&&own[j]<z.old[j]-lim)) own[j]=z.old[j]-lim;
      }
    }
  }
  if(mp.iwind==2) for(int i=0;i<m;++i) for(int r=0;r<N;++r) {
    int j=i*D+dir(L,r,D);
    auto& c=z.terms[j];
    if(tr.mark(WindLimit,c.grow ? own[j]>c.alim : own[j]<c.alim)) own[j]=c.alim;
  }
}
} // namespace swg::adj
