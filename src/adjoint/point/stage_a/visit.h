#pragma once
#include "adjoint/point/stage_a/dag.h"
#include "adjoint/point/stage_a/dia.h"
#include "adjoint/point/stage_a/depth.h"
#include "adjoint/point/stage_b/bottom.h"

namespace swg::adj {
struct Visit {
  Point<float> z;
  DepthSources extra;
  std::vector<double> old,cad,work,q0,q1,sgn;
  std::vector<RowBar<double>> rows;
  using Diagnostic=DiagnosticBar;
  std::vector<Diagnostic> diag;
  explicit Visit(const M1PosTables& b): z(b),extra(z.nd,z.nf),old(z.nb),cad(z.nb),work(z.work.size()),
      q0(z.nb),q1(z.nb),sgn(z.nb),rows(z.rows.size()),diag(z.nb) {}

  // ADR-0009 §5. Independent transpose solve. D is frozen, and is
  // point-local like the PHILIM old path. R still only sees publish().
  void shifted(int i,int L,int N,RowBar<double>* br,Trace& tr) {
    auto w=z.tmp.data();
    auto y=&z.rows[i*z.W];
    for(int r=0;r<N;++r) {
      w[r].r=br[r].x;
      if(r) {
        double f=y[r-1].u/checked_pivot(w[r-1].d,tr);
        w[r].d-=f*y[r].l;
        w[r].r-=f*w[r-1].r;
      }
    }
    double v=0;
    for(int r=N-1;r>=0;--r) {
      v=(w[r].r-(r+1<N?y[r+1].l*v:0.))/checked_pivot(w[r].d,tr);
      require(std::isfinite(v),"invalid shifted transpose");
      auto xp=[&](int j) {
#ifdef SWG_ADJ_GATE
        if(tr.linear.fault==Linearization::ShiftXp)
          return y[j].x/(1.+w[j].shift);
#endif
        return double(y[j].x);
      };
      br[r].r+=v;
      br[r].d-=v*xp(r);
      if(r) br[r].l-=v*xp(r-1);
      if(r+1<N) br[r].u-=v*xp(r+1);
#ifdef SWG_ADJ_GATE
      if(tr.linear.fault!=Linearization::NoOldBar)
#endif
        old[i*z.nd+dir(L,r,z.nd)]+=w[r].shift*v;
    }
  }

  // SWAN 41.51 swancom5.ftn:5025-5148 ADDDIS. Seeds add on aliased
  // columns. ARAD has an absolute value at each step of the recurrence.
  template<class Column>
  void diagnostics(const M1PosParams& mp,const Tables<float>& a,int L,int N,
                   Column col,double* bx) {
    auto tgt=[&](int j) {return mp.tgt[j]<0?0.:col(mp.tgt[j]);};
    double surf=tgt(kM1TgtDSXS)+tgt(kM1TgtDISS),bot=tgt(kM1TgtDSXB)+tgt(kM1TgtDISS);
    double wc=tgt(kM1TgtDSXW)+tgt(kM1TgtDISS),gen=tgt(kM1TgtGSXW)+tgt(kM1TgtGENR);
    double tri=tgt(kM1TgtRSXT)+tgt(kM1TgtREDS);
    double quad=tgt(kM1TgtRSXQ)+tgt(kM1TgtREDS);
    double xy=tgt(kM1TgtTSXG)+tgt(kM1TgtTRAN),th=tgt(kM1TgtTSXT)+tgt(kM1TgtTRAN);
    double bar=tgt(kM1TgtRADS);
    int D=z.nd;
    auto bin=[&](int j,bool reverse,float& rad){
      int d=j%D,i=j/D;
      if(!z.mask[d]) return;
      int r=d+1-L;
      if(r>=D) r-=D;
      bool inside=r>=0&&r<N;
      auto& c=z.terms[j];
      float v=z.solved[j],s=mp.ddir*mp.frintf*a.sig[i]*a.sig[i];
      int l=i*D+(d+D-1)%D,h=i*D+(d+1)%D;
      bool hl=d>0||mp.fulcir,hr=d<D-1||mp.fulcir;
      auto& row=z.rows[i*z.W+(inside?r:0)];
      float left=hl?z.solved[l]:0,right=hr?z.solved[h]:0;
      float lo=inside?row.l:0,hi=inside?row.u:0;
      float x=s*(c.t01+c.t11*v),y=s*(c.t02+c.t12*v+lo*left+hi*right),q=s*(c.r0q+c.r1q*v);
      float g=s*(c.g0+c.g1*v),t=s*(c.r0t+c.r1t*v);
      float cap=inside?z.f[i].cap:0.f;
      if(!reverse) {
        rad=rad-s*(cap*v)-s*(c.d0s+c.d1s*v)-s*(c.d1b*v)+g+q+t-x-y;
        sgn[j]=std::signbit(rad)?-1.:1.;
        rad=std::fabs(rad);
        return;
      }
      if(bar) bar*=sgn[j];
      double bs=s*(surf-bar),bb=s*(bot-bar),bq=s*((std::signbit(q)?-quad:quad)+bar);
      double bw=s*(wc-bar),bg=s*(gen+bar),bt=s*((std::signbit(t)?-tri:tri)+bar);
      double tx=s*((std::signbit(x)?-xy:xy)-bar),ty=s*((std::signbit(y)?-th:th)-bar);
      if(inside) {
        diag[j]={bs,bs*v,bb*v,tx,tx*v,ty,ty*v,ty*left,ty*right,bw*v,bg,bg*v,bt,bt*v};
        q0[j]=bq; q1[j]=bq*v;
      }
      bx[j]+=bw*cap+bg*c.g1+bt*c.r1t+bs*c.d1s+bb*c.d1b+bq*c.r1q+tx*c.t11+ty*c.t12;
      if(hl) bx[l]+=ty*lo;
      if(hr) bx[h]+=ty*hi;
    };
    float rad=0;
    if(bar) for(int j=0;j<z.nb;++j) bin(j,false,rad);
    for(int j=z.nb-1;j>=0;--j) bin(j,true,rad);
  }

  void reverse(const M1PosTables& b,const Tables<float>& a,const M1PosParams& mp,const sched::SweepBounds& bounds,int s,int task,
               bool cold,const State<float>& post,State<double>& bar,TableBars& v,
               double* R,double* P,Trace& tr,bool scatter_xy=false) {
    tr.linear.check(b.base.iquad,b.base.iwind);
    auto& t=b.t;
    auto& g=t.level_geom[s][task];
    auto& st=t.level_state[s][task];
    int p=g.k[0]-1,n=t.npoint,m=z.nf,D=z.nd,nb=z.nb,L=st.idcmin,N=st.idcmax-L+1;
    auto col=[&](int c)->double& {return bar.col[c*n+p];};
    auto bx=&bar.a[size_t(p)*nb];
    if(st.flags&kTDry) { std::fill_n(bx,nb,0.); col(kColHS)=0; return; }
    if(st.flags&(kTNoUpwind|kTNoBins)) return;
    std::fill(old.begin(),old.end(),0.);
    std::fill(cad.begin(),cad.end(),0.);
    std::fill(diag.begin(),diag.end(),Diagnostic{});
    std::fill(q0.begin(),q0.end(),0.);
    std::fill(q1.begin(),q1.end(),0.);
    bool sord=st.flags&kTSordup;
    if(mp.iwind) {
      extra.unlimit(z,mp,L,N,bx);
    }
    // PHILIM, swancom1.ftn. Reverse the low test before the upper test.
    if(mp.limiter) for(int i=0;i<m;++i) {
      int o=p*m+i;
      float k=a.k[o],cg=a.cg[o],ss=2.f*a.sig[i],u=ss*(k*k*k),den=u*cg;
      float num=mp.pn20*0.0081f,lim=std::fabs(num/den);
      double bl=0;
      for(int d=0;d<D;++d) if(z.mask[d]) {
        int j=i*D+d;
        bool hi=z.solved[j]>z.old[j]+lim;
        bool lo=z.qb<mp.pn28&&(hi?z.old[j]+lim:z.solved[j])<z.old[j]-lim;
        if(hi||lo) { bl+=lo?-bx[j]:bx[j]; old[j]+=bx[j]; bx[j]=0; }
      }
      double bd=-(std::signbit(num/den)?-bl:bl)*num/sq(den);
      v.cg[o]+=bd*u;
      v.k[o]+=bd*cg*ss*((k*k)+2.*k*k);
    }
    if(mp.ladds) diagnostics(mp,a,L,N,col,bx);
    MomentBar w;
    double bcf=0;
    for(int i=0;i<m;++i) {
      int o=p*m+i;
      auto row=&z.rows[i*z.W];
      auto br=&rows[i*z.W];
      for(int r=0;r<N;++r) {
        int j=i*D+dir(L,r,D);
        br[r]={0,0,0,0,bx[j]}; bx[j]=0;
      }
      pull_scale(z.f[i].scale,row,br,N);
      if(prepare_shift(z,a,mp,i,L,N,tr)) shifted(i,L,N,br,tr);
      else tr.counters[kAdjCntPivotGuard]+=pull_thomas(row,br,N);
      for(int r=0;r<N;++r) {
        int d=dir(L,r,D),j=i*D+d,idx=i*z.W+r;
        const auto& c=diag[j];
        auto& y=br[r];
        R[idx]=publish(y,!mp.fulcir&&!z.mask[d],c.t01,old[j]);
        if(mp.pn30>0) old[j]+=y.r*(mp.pn30*a.sig[i]);
        if(z.mask[d]) {
          bool hl=mp.fulcir||d>0,hr=mp.fulcir||d<D-1;
          int l=i*D+(d+D-1)%D,h=i*D+(d+1)%D;
          pull_side(t.params,hl,hr,z.mask[l%D],z.mask[h%D],z.cad[hl?l:j],z.cad[j],z.cad[hr?h:j],
                    z.old[l],z.old[h],y.r-c.t02,y.d+c.t12,y.l+c.l,y.u+c.u,
                    cad[l],cad[j],cad[h],old[l],old[h]);
        }
        double bd=y.d+c.t11;
        for(int axis=0;axis<2;++axis) if(sord)
          v.cg[o]+=1.5*bd*g.rdx[axis]*t.ecos[d]+1.5*bd*g.rdy[axis]*t.esin[d];
        if(!sord)
          v.cg[o]+=bd*(g.rdx[0]+g.rdx[1])*t.ecos[d]+bd*(g.rdy[0]+g.rdy[1])*t.esin[d];
        if(mp.ibot&&b.sbot[o].on) {
          double bf=y.d+c.bot;
          if(mp.ibot>=2) { bcf+=bf*a.facb[o]; bf*=z.cfbot; }
          v.facb[o]+=bf;
        }
        w.temp2+=y.d+c.s1;
        w.temp1+=(y.r-c.s0)*z.old[j];
        old[j]+=(y.r-c.s0)*z.surf.temp1;
      }
      // SPROSD. The scatter reference uses the four actual KCGRD slots,
      // independently of Cartesian signs and the final plane gather.
      if(!(st.flags&kTCadZero)) {
        auto& f=z.f[i];
        double bc=0,bcx=0,bcy=0;
        for(int d=0;d<D;++d) {
          double q=cad[i*D+d];
          bc+=q*(t.esin[d]*f.cx-t.ecos[d]*f.cy);
          bcx+=q*f.ca*t.esin[d]; bcy-=q*f.ca*t.ecos[d];
        }
        float sig=a.sig[i],cl=sig/a.k[o];
        v.cg[o]+=bc/cl; v.k[o]+=bc*a.cg[o]/sq(cl)*sig/sq(a.k[o]);
        double dx=bcx*(0.5f*g.rdx[0])+bcy*(0.5f*g.rdy[0]);
        double dy=bcx*(0.5f*g.rdx[1])+bcy*(0.5f*g.rdy[1]);
        if(scatter_xy) {
          auto add=[&](int q,double seed) {
            int u=(g.k[q]-1)*m+i;
            if(g.k[q]>1) v.k[u]-=seed*sig/sq(a.k[u]);
          };
          add(4,dx); add(1,-dx); add(3,dy); add(2,-dy);
        } else {
          v.gx[o]+=-bounds.ksx*dx;
          v.gy[o]+=-bounds.ksy*dy;
        }
      }
    }
    for(int j=0;j<nb;++j) old[j]+=bx[j];
    pull_dia(z,a,p,mp.snl2,L,N,rows.data(),q0.data(),q1.data(),old.data(),v,w,work.data());
    if(mp.ibot>=2) pull_bottom(z,a,mp,p,bcf,w,v,tr);
    if(mp.iwind||mp.itriad) extra.pull(z,a,b,mp,g,s,L,N,rows.data(),diag.data(),col,v,w,old.data());
    if(mp.isurf) pull_ssurf(z,a,mp,w,v);
    if(mp.isurf&&z.etot>0) {
      w.qb+=col(kColQB); col(kColQB)=0;
      pull_frabre(z.hm,z.etot,mp.kteta,w);
    }
    if(z.etot>1.e-20f) w.E+=sqrt_bar(z.etot,4.*col(kColHS));
    if(z.ub2>0) {
      w.ub2+=sqrt_bar(z.ub2,col(kColUBOT));
      if(z.ab2>0) {
        double bc=sqrt_bar(z.ab2/z.ub2,mp.pi2*col(kColTMBOT));
        w.ab2+=bc/z.ub2; w.ub2-=bc*z.ab2/sq(z.ub2);
      }
    }
    col(kColHS)=col(kColUBOT)=col(kColTMBOT)=0;
    if(!mp.itriad) col(kColURSELL)=col(kColBIPH)=0;
    pull_moments(z,a,b,mp,p,w,v,old.data());
    if(cold) for(int r=0;r<N;++r) {
      int d=dir(L,r,D);
      if(z.mask[d]) for(int i=0;i<m;++i) {
        int j=i*D+d,idx=i*z.W+r;
        P[idx]=z.predicted[j]>0?old[j]:0.;
        auto up=[&](int u){return post.a[size_t(g.k[u]-1)*nb+j];};
        v.cg[p*m+i]+=pull_weight(g,a.cg[p*m+i],t.ecos[d],t.esin[d],up(1),up(2),P[idx]);
        old[j]=0;
      }
    }
    std::copy_n(old.data(),nb,bx);
  }
};
} // namespace swg::adj
