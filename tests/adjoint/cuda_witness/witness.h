#pragma once
#include "adjoint/point/stage_a/dag.h"
#include "adjoint/point/stage_a/pull.h"

// Recorded linear subgraph of a real cold sweep. Source and limiter
// coefficients are frozen. The FP64 CPU witness uses identical operands.
namespace swg::adj::witness {
struct Freq {
  Scale<real> scale;
  real ca,cx,cy,as,ca_cloc,fac,energy,emax,sig2;
  bool shifted;
};
struct View {
  TParams t;
  int W,ksx,ksy;
  const TTaskGeom* geom;
  const TTaskState* st;
  const Children* child;
  const real *cg,*post,*ec,*es,*old,*cad,*predicted;
  const uint8_t *mask,*positive,*clamp;
  const Row<real>* row;
  const Freq* freq;
  const adj_acc_t* reference_shift; // CPU only
};
template<class A> struct Bars {
  A *state,*R,*P,*cad;
  RowBar<A>* row;
  adj_acc_t *gx,*gy,*cg;
  int* guards;
};

// One exclusive (point,frequency) writer. Other threads can read only
// completed levels, always in SWAN child-role order 2,3,6,7.
template<class A> SWG_FN A gather(View u,Bars<A> v,int q,int i) {
  int D=u.t.mdc,m=u.t.msc,k=q*m+i;
  A bcg=0;
  for(int h=0;h<4;++h) {
    int task=u.child[q].task[h];
    if(task<0) continue;
    const auto& g=u.geom[task];
    const auto& st=u.st[task];
    int o=(g.k[0]-1)*m+i;
    for(int r=0;r<=st.idcmax-st.idcmin;++r) {
      int d=dir(st.idcmin,r,D),idx=o*u.W+r,j=k*D+d;
      pull_edge(g,st.flags&kTSordup,h%2,h>=2,u.cg[k],u.cg[o],u.ec[d],u.es[d],
                u.post[j],v.R[idx],v.P[idx],v.state[j],bcg);
    }
  }
  return bcg;
}

template<class A> SWG_FN void task(View u,Bars<A> v,int j,int i) {
  const auto& g=u.geom[j];
  const auto& st=u.st[j];
  int p=g.k[0]-1,m=u.t.msc,D=u.t.mdc,W=u.W,k=p*m+i;
  int L=st.idcmin,N=st.idcmax-L+1;
  A bcg=gather(u,v,p,i);
  auto state=v.state+k*D;
  if(st.flags&kTDry) for(int d=0;d<D;++d) state[d]=0;
  if(st.flags&(kTDry|kTNoUpwind|kTNoBins)) { v.cg[k]=bcg; return; }
  const auto& f=u.freq[k];
  auto mask=u.mask+p*D;
  auto y=u.row+k*W;
  auto b=v.row+k*W;
  for(int r=0;r<N;++r) {
    int d=dir(L,r,D);
    A x=state[d];
    bool clipped=u.clamp[k*D+d];
    b[r]={0,0,0,0,clipped?A(0):x};
    if(!clipped) state[d]=0;
  }
  pull_scale(f.scale,y,b,N);
  if(!f.shifted) v.guards[k]=pull_thomas(y,b,N);
  else {
    // Recorded D replaces the unused numerator field in shifted rows.
    // b.d and b.r are the private elimination scratch of this owner.
    for(int r=0;r<N;++r) {
      A shift=y[r].n;
      if constexpr(std::is_same_v<A,adj_acc_t>) shift=u.reference_shift[k*W+r];
      b[r].d=A(y[r].t)+shift;
      b[r].r=b[r].x;
      if(r) {
        A c=y[r-1].u/b[r-1].d;
        b[r].d-=c*y[r].l;
        b[r].r-=c*b[r-1].r;
      }
      if(!(b[r].d>A(1.e-20f)||b[r].d<A(-1.e-20f))) { v.guards[k]=1; return; }
    }
    A w=0;
    for(int r=N-1;r>=0;--r) {
      w=(b[r].r-(r+1<N?y[r+1].l*w:A(0)))/b[r].d;
      b[r].r=w; b[r].d=-w*y[r].x;
      if(r) b[r].l=-w*y[r-1].x;
      if(r+1<N) b[r].u=-w*y[r+1].x;
      A shift=y[r].n;
      if constexpr(std::is_same_v<A,adj_acc_t>) shift=u.reference_shift[k*W+r];
      state[dir(L,r,D)]+=shift*w;
    }
  }
  auto cad=u.cad+k*D;
  auto bar=v.cad+k*D;
  for(int r=0;r<N;++r) {
    int d=dir(L,r,D);
    auto& z=b[r];
    v.R[k*W+r]=publish(z,!u.t.fulcir&&!mask[d],A(0),state[d]);
    state[d]+=z.r*f.as;
    if(st.flags&kTSordup) {
      for(int h=0;h<2;++h)
        bcg+=(A(1.5)*z.d*g.rdx[h])*u.ec[d]+(A(1.5)*z.d*g.rdy[h])*u.es[d];
    } else bcg+=z.d*(g.rdx[0]+g.rdx[1])*u.ec[d]+z.d*(g.rdy[0]+g.rdy[1])*u.es[d];
    if(mask[d]) {
      int l=(d+D-1)%D,h=(d+1)%D;
      bool hl=u.t.fulcir||d>0,hr=u.t.fulcir||d<D-1;
      pull_side(u.t,hl,hr,mask[l],mask[h],cad[hl?l:d],cad[d],cad[hr?h:d],
                u.old[k*D+l],u.old[k*D+h],z.r,z.d,z.l,z.u,
                bar[l],bar[d],bar[h],state[l],state[h]);
    }
  }
  A cx=0,cy=0,ca=0;
  for(int d=0;d<D;++d) {
    cx+=bar[d]*f.ca*u.es[d]; cy-=bar[d]*f.ca*u.ec[d];
    ca+=bar[d]*(u.es[d]*f.cx-u.ec[d]*f.cy);
  }
  // FP64 only in own-table accumulators after the direction reduction.
  v.gx[k]+=adj_acc_t(-u.ksx)*0.5*(g.rdx[0]*adj_acc_t(cx)+g.rdy[0]*adj_acc_t(cy));
  v.gy[k]+=adj_acc_t(-u.ksy)*0.5*(g.rdx[1]*adj_acc_t(cx)+g.rdy[1]*adj_acc_t(cy));
  v.cg[k]+=bcg;
  if(!(st.flags&kTCadZero)) v.cg[k]+=adj_acc_t(ca)/u.freq[k].ca_cloc;
}
// Separate across-frequency EMAX reduction before any P publication.
// No conditional barrier: a whole CTA owns the point.
template<class A> SWG_FN A cap_partial(View u,Bars<A> v,int j,int i) {
  int p=u.geom[j].k[0]-1,k=p*u.t.msc+i;
  if(u.freq[k].fac==0) return A(0);
  A b=0;
  for(int d=0;d<u.t.mdc;++d) {
    int a=k*u.t.mdc+d;
    if(u.old[a]>0) b+=v.state[a]*u.predicted[a];
  }
  return b;
}
template<class A> SWG_FN A energy_bar(View u,int j,const A* partial) {
  int k=(u.geom[j].k[0]-1)*u.t.msc;
  auto& f=u.freq[k];
  if(f.fac==0) return A(0);
  adj_acc_t bf=0;
  for(int i=0;i<u.t.msc;++i) bf+=partial[i];
  return A(-(bf/f.energy)*(adj_acc_t(f.emax)/f.energy));
}
template<class A> SWG_FN void predictor(View u,Bars<A> v,int j,int i,A be) {
  const auto& g=u.geom[j];
  const auto& st=u.st[j];
  if(st.flags&(kTDry|kTNoUpwind|kTNoBins)) return;
  int p=g.k[0]-1,m=u.t.msc,D=u.t.mdc,W=u.W,k=p*m+i;
  int L=st.idcmin,N=st.idcmax-L+1;
  auto state=v.state+k*D;
  auto mask=u.mask+p*D;
  auto& f=u.freq[k];
  A bcg=0;
  if(f.fac!=0) {
    A e=be*u.t.frintf_x_ddir*f.sig2;
    if(i==m-1) e+=be/u.t.frintf*u.t.pwtail6*u.t.frintf_x_ddir*f.sig2;
    for(int d=0;d<D;++d) state[d]=e+(u.old[k*D+d]>0?state[d]*f.fac:A(0));
  }
  for(int r=0;r<N;++r) {
    int d=dir(L,r,D);
    if(!mask[d]) continue;
    A pred=u.positive[k*D+d]?state[d]:A(0);
    v.P[k*W+r]=pred;
    state[d]=0;
    bcg+=pull_weight(g,u.cg[k],u.ec[d],u.es[d],u.post[((g.k[1]-1)*m+i)*D+d],
                    u.post[((g.k[2]-1)*m+i)*D+d],pred);
  }
  v.cg[k]+=bcg;
}
void launch(View u,Bars<real> v,const int* order,int n,bool boundary);
} // namespace swg::adj::witness
