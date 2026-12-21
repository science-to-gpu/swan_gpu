#pragma once
#include "adjoint/cuda/replay.cuh"
#include "adjoint/cuda/sources.cuh"
#include "adjoint/cuda/moments.cuh"
#include "adjoint/cuda/dia.cuh"

namespace swg::adj::gpu {
// SWAN 41.51 swancom5.ftn:2158-2535,4574-4602. Reverse transport
// edges, always in serial child-role order (2,3,6,7), including points
// never visited by this sweep.
__device__ inline void gather(const Data& a,const Graph& graph,Epoch post,int p,int i,bool cold,bool boundary) {
  auto& v=a.bars;
  int D=a.mdc,m=a.msc,W=a.W,k=p*m+i;
  real bcg=0;
  for(int h=0;h<4;++h) {
    int task=graph.child[p].task[h];
    if(task<0) continue;
    auto& g=graph.geom[task];
    auto& st=graph.state[task];
    int o=(g.k[0]-1)*m+i;
    for(int r=0;r<=st.idcmax-st.idcmin;++r) {
      int d=dir(st.idcmin,r,D),idx=((g.k[0]-1)*W+r)*m+i,j=k*D+d;
      pull_edge(g,st.flags&kTSordup,h%2,h>=2,a.cg[k],a.cg[o],a.ecos[d],a.esin[d],
                post.a[j],v.R[idx],cold?v.P[idx]:0.f,v.x.a[j],bcg);
    }
    if(boundary&&!i) add(a.counts->edges);
  }
  v.cg[k]+=bcg;
}
  // SWAN 41.51 swancom5.ftn:5025-5148 ADDDIS. Seeds add on aliased
  // columns. ARAD has an absolute value at each step of the recurrence.
__device__ inline void diagnostics(Slot& z,const M1PosParams& mp,const Data& a,int p,int L,int N,real* bx) {
    auto col=[&](int c){return a.bars.x.col[c*a.npoint+p];};
    auto diag=z.diag;
    auto q0=z.q0,q1=z.q1,sgn=z.sgn;
    auto tgt=[&](int j) {return mp.tgt[j]<0?0.f:col(mp.tgt[j]);};
    real surf=tgt(kM1TgtDSXS)+tgt(kM1TgtDISS),bot=tgt(kM1TgtDSXB)+tgt(kM1TgtDISS);
    real wc=tgt(kM1TgtDSXW)+tgt(kM1TgtDISS),gen=tgt(kM1TgtGSXW)+tgt(kM1TgtGENR);
    real tri=tgt(kM1TgtRSXT)+tgt(kM1TgtREDS);
    real quad=tgt(kM1TgtRSXQ)+tgt(kM1TgtREDS);
    real xy=tgt(kM1TgtTSXG)+tgt(kM1TgtTRAN),th=tgt(kM1TgtTSXT)+tgt(kM1TgtTRAN);
    real bar=tgt(kM1TgtRADS);
    int D=z.nd;
    auto bin=[&](int j,bool reverse,real& rad){
      int d=j%D,i=j/D;
      if(!z.mask[d]) return;
      int r=d+1-L;
      if(r>=D) r-=D;
      bool inside=r>=0&&r<N;
      auto& c=z.terms[j];
      real v=z.solved[j],s=mp.ddir*mp.frintf*a.sig[i]*a.sig[i];
      int l=i*D+(d+D-1)%D,h=i*D+(d+1)%D;
      bool hl=d>0||mp.fulcir,hr=d<D-1||mp.fulcir;
      auto& row=z.rows[i*z.W+(inside?r:0)];
      real left=hl?z.solved[l]:0,right=hr?z.solved[h]:0;
      real lo=inside?row.l:0,hi=inside?row.u:0;
      real x=s*(c.t01+c.t11*v),y=s*(c.t02+c.t12*v+lo*left+hi*right),q=s*(c.r0q+c.r1q*v);
      real g=s*(c.g0+c.g1*v),t=s*(c.r0t+c.r1t*v);
      real cap=inside?z.f[i].cap:0.f;
      if(!reverse) {
        rad=rad-s*(cap*v)-s*(c.d0s+c.d1s*v)-s*(c.d1b*v)+g+q+t-x-y;
        sgn[j]=signbit(rad)?-1.f:1.f;
        rad=fabs(rad);
        return;
      }
      if(bar) bar*=sgn[j];
      real bs=s*(surf-bar),bb=s*(bot-bar),bq=s*((signbit(q)?-quad:quad)+bar);
      real bw=s*(wc-bar),bg=s*(gen+bar),bt=s*((signbit(t)?-tri:tri)+bar);
      real tx=s*((signbit(x)?-xy:xy)-bar),ty=s*((signbit(y)?-th:th)-bar);
      if(inside) {
        diag[j]={bs,bs*v,bb*v,tx,tx*v,ty,ty*v,ty*left,ty*right,bw*v,bg,bg*v,bt,bt*v};
        q0[j]=bq; q1[j]=bq*v;
      }
      bx[j]+=bw*cap+bg*c.g1+bt*c.r1t+bs*c.d1s+bb*c.d1b+bq*c.r1q+tx*c.t11+ty*c.t12;
      if(hl) bx[l]+=ty*lo;
      if(hr) bx[h]+=ty*hi;
    };
    if(!(bar||surf||bot||wc||gen||tri||quad||xy||th)) return;
    real rad=0;
    if(bar) for(int j=0;j<z.nb;++j) bin(j,false,rad);
    for(int j=z.nb-1;j>=0;--j) bin(j,true,rad);
  }

// swancom1.ftn PHILIM and swancom3.ftn WINDP3. Both PHILIM
// projections consume the saved unprojected solve and its old operand.
__device__ inline void unlimit(const Data& a,Slot& z,const M1PosParams& mp,
                               int p,int i,int L,int N,real* bx) {
  int D=z.nd,o=p*z.nf+i;
  if(mp.iwind==2) for(int r=0;r<N;++r) {
    int j=i*D+dir(L,r,D);
    auto& c=z.terms[j];
    bool clipped=c.grow?z.solved[j]>c.alim:z.solved[j]<c.alim;
    z.lim[j]=clipped?bx[j]:0.f;
    if(clipped) bx[j]=0.f;
  }
  if(!mp.limiter) return;
  real k=a.k[o],cg=a.cg[o],ss=2.f*a.sig[i],u=ss*(k*k*k),den=u*cg;
  real num=mp.pn20*.0081f,lim=fabsf(num/den),bl=0;
  for(int d=0;d<D;++d) if(z.mask[d]) {
    int j=i*D+d;
    bool hi=z.solved[j]>z.old[j]+lim;
    bool lo=z.qb<mp.pn28&&(hi?z.old[j]+lim:z.solved[j])<z.old[j]-lim;
    if(hi||lo) { add(a.counts->philim); bl+=lo?-bx[j]:bx[j]; z.bo[j]+=bx[j]; bx[j]=0; }
  }
  Acc bd=-Acc(signbit(num/den)?-bl:bl)*num/sq(den);
  a.bars.cg[o]+=bd*u;
  a.bars.k[o]+=bd*cg*ss*((k*k)+Acc(2)*k*k);
}

// SOLMAT, SOLPRE, STRSD and SPROSD. Rows retain the elimination
// coefficients, numerator and raw solution through the RESCALE transpose.
__device__ inline void transport(const Data& a,Slot& z,const M1PosParams& mp,
    const Graph& graph,const TTaskGeom& g,const TTaskState& st,int p,int i,real* bx) {
  auto& v=a.bars;
  int D=z.nd,L=st.idcmin,N=st.idcmax-L+1,o=p*z.nf+i;
  auto y=z.rows+i*z.W;
  auto b=z.br+i*z.W;
  auto t=z.tmp+i*z.W;
  auto& h=z.partial[i];
  for(int r=0;r<N;++r) {
    int j=i*D+dir(L,r,D);
    b[r]={0,0,0,0,bx[j]}; bx[j]=0;
  }
  pull_scale(z.f[i].scale,y,b,N);
  if(prepare(t,z,a,L,N,mp.fulcir)) {
    if(!shifted(y,t,b,L,D,N,z.bo+i*D,v.guards,o)) {
#ifndef SWG_ADJ_TEST_DROP_PIVOT
      add(a.counts->pivot);
#endif
      return;
    }
  } else add(a.counts->pivot,pull_thomas(y,b,N));
  bool sord=st.flags&kTSordup;
  real bcg=0,bfac=0;
  for(int r=0;r<N;++r) {
    int d=dir(L,r,D),j=i*D+d;
    Diagnostic c=mp.ladds?z.diag[j]:Diagnostic{};
    auto& u=b[r];
    v.R[(p*z.W+r)*z.nf+i]=publish(u,!mp.fulcir&&!z.mask[d],c.t01,z.bo[j]);
    if(mp.pn30>0) z.bo[j]+=u.r*(mp.pn30*a.sig[i]);
    if(z.mask[d]) {
      bool hl=mp.fulcir||d>0,hr=mp.fulcir||d<D-1;
      int l=i*D+(d+D-1)%D,rgt=i*D+(d+1)%D;
      pull_side(a.params,hl,hr,z.mask[l%D],z.mask[rgt%D],z.cad[hl?l:j],z.cad[j],z.cad[hr?rgt:j],
                z.old[l],z.old[rgt],u.r-c.t02,u.d+c.t12,u.l+c.l,u.u+c.u,
                z.bcad[l],z.bcad[j],z.bcad[rgt],z.bo[l],z.bo[rgt]);
    }
    real bd=u.d+c.t11;
    if(sord) {
      for(int axis=0;axis<2;++axis)
        bcg+=1.5f*bd*g.rdx[axis]*a.ecos[d]+1.5f*bd*g.rdy[axis]*a.esin[d];
    } else bcg+=bd*(g.rdx[0]+g.rdx[1])*a.ecos[d]+bd*(g.rdy[0]+g.rdy[1])*a.esin[d];
    if(mp.ibot&&a.sbot[o].on) {
      real bf=u.d+c.bot;
      if(mp.ibot>=2) { h.bcf+=bf*a.facb[o]; bf*=z.cfbot; }
      bfac+=bf;
    }
    h.temp2+=u.d+c.s1;
    h.temp1+=(u.r-c.s0)*z.old[j];
    z.bo[j]+=(u.r-c.s0)*real(z.surf.temp1);
  }
  v.facb[o]+=bfac;
  v.cg[o]+=bcg;
  if(!(st.flags&kTCadZero)) {
    auto& f=z.f[i];
    real bc=0,bcx=0,bcy=0;
    for(int d=0;d<D;++d) {
      real q=z.bcad[i*D+d];
      bc+=q*(a.esin[d]*f.cx-a.ecos[d]*f.cy);
      bcx+=q*f.ca*a.esin[d]; bcy-=q*f.ca*a.ecos[d];
    }
    real sig=a.sig[i],cl=sig/a.k[o];
    v.cg[o]+=Acc(bc)/cl;
    v.k[o]+=Acc(bc)*a.cg[o]/sq(cl)*sig/sq(a.k[o]);
    v.gx[o]+=-graph.sx*.5f*(Acc(bcx)*g.rdx[0]+Acc(bcy)*g.rdy[0]);
    v.gy[o]+=-graph.sy*.5f*(Acc(bcx)*g.rdx[1]+Acc(bcy)*g.rdy[1]);
  }

}

__device__ inline void reverse(const Data& a,Slot& z,const M1PosParams& mp,const Graph& graph,
     const TTaskGeom& g,const TTaskState& st,int s,bool cold,Epoch post) {
  BlockLane lane;
  int p=g.k[0]-1,L=st.idcmin,N=st.idcmax-L+1;
  auto bx=a.bars.x.a+size_t(p)*z.nb;
  if(lane.leader()) z.moment={};
  lane.for_bins(z.nb,[&](int j) {
    z.bo[j]=z.bcad[j]=0;
    if(mp.ladds) { z.q0[j]=z.q1[j]=0; z.diag[j]={}; }
  });
  lane.barrier();
  lane.for_bins(z.nf,[&](int i) {
    z.partial[i]={};
    unlimit(a,z,mp,p,i,L,N,bx);
  });
  lane.barrier();
  damping(a,z,mp.snl2,p,L,N);
  if(mp.ladds&&lane.leader()) diagnostics(z,mp,a,p,L,N,bx);
  lane.barrier();
  lane.for_bins(z.nf,[&](int i){ transport(a,z,mp,graph,g,st,p,i,bx); });
  lane.barrier();
  lane.for_bins(z.nb,[&](int j){z.bo[j]+=bx[j];});
  lane.barrier();
  dia_bar(z,a,mp.snl2,p,L,N);
  if(mp.iwind||mp.itriad) sources(z,a,mp,g,s,L,N);
  if(lane.leader()) scalars(z,a,mp,p);
  lane.barrier();
  moment_bar(z,a,mp,p,cold,g,L,N,post);
}
} // namespace swg::adj::gpu
