#pragma once
#include "adjoint/cuda/guards.cuh"

namespace swg::adj::gpu {
// SWAN 41.51 swancom4.ftn:1367-1548 SWSNL2. Transpose two sparse
// stencils by gathering at SA and UE owners. A wrapped UE image is a
// separate producer until the final fold into its physical direction.
struct Stencil {
  const Snl2Const& q;
  const Slot& z;
  Snl2CompactGeom g;
  int L,N;
  __device__ int row(int h) const { return h<2?q.isp1:h<4?q.isp:h<6?q.ism1:q.ism; }
  __device__ int col(int h) const { return h<4?(h&1?q.idp:q.idp1):-(h&1?q.idm:q.idm1); }
  __device__ int S(int i,int d) const { return (i-g.sa_row0)*g.sa_w+d-L+g.maxd; }
  __device__ int U(int i,int d) const { return (i-q.islow)*g.ue_w+d-L+2*g.maxd; }
  __device__ void parts(int i,int d,int sign,real& ep,real& em) const {
    auto part=[&](int h){return q.awg[h]*z.work[U(i+row(h),d+sign*col(h))];};
    ep=part(0)+part(1)+part(2)+part(3);
    em=part(4)+part(5)+part(6)+part(7);
  }
  __device__ real damping(int i,int d,real coef) const {
    real e=z.work[U(i,d)],b=0;
    for(int s=1;s>=-1;s-=2) {
      real ep,em;
      parts(i,d,s,ep,em);
      real sum=ep*q.dal1+em*q.dal2;
      real term=e*sum*q.pquad2-ep*em*q.dal3*q.pquad2;
      b+=coef*term+(coef*e)*sum*q.pquad2;
    }
    return 2.f*b;
  }
};

__device__ inline real cons_dia(const Snl2Const& q,real dep,real k) {
  real x=fmaxf(.75f*dep*k,.5f),x2=fmaxf(q.snlcs3*x,-1.e15f);
  return q.snlc1*(1.f+(q.snlcs1/x)*(1.f-q.snlcs2*x)*math::strict::expf(x2));
}

inline constexpr real kDiaShiftThresholdRatio = real(0.5);

// Evaluate the two compact stencils AND thresholded shifts cooperatively
// across all CTA threads before each frequency owner factors its system.
__device__ inline void damping(const Data& a,Slot& z,const Snl2Const& q,int p,int L,int N,bool full) {
  if(!a.implicit||!z.dia.active) return;
  Stencil op{q,z,snl2_compact_geom(q,z.nd),L,N};
  real c=cons_dia(q,a.dep[p],z.mw.km_wam);
  BlockLane{}.for_bins(z.nf*N,[&](int off){
    int i=off/N,r=off%N,d=dir(L,r,z.nd);
    auto& t=z.tmp[i*z.W+r];
    real pat=-t.shift;
    t.shift=0;
    if(!full&&!z.mask[d]) return;
    if(!isfinite(pat)||pat<0) { add(a.counts->nonfinite); return; }
    real raw=op.damping(i+1,L+r,c*a.af11[i+1-q.msc4mi])-pat;
    real diag=t.d;
    if(!isfinite(raw)||!isfinite(diag)||!(diag>0.f)) { add(a.counts->nonfinite); return; }
    // Stability-thresholded selective shift: for M_ii > 0 and raw >= 0,
    // D(r) = max(0, (raw - r*M_ii)/(1+r)), r = 0.50, enforces |mu(D)| <= r.
    real excess=raw-kDiaShiftThresholdRatio*diag;
    real shift=excess>0.f?excess/(real(1)+kDiaShiftThresholdRatio):0.f;
    t.shift=shift;
    t.d+=shift;
    if(shift>0.f) {
      real rel=shift/diag;
      if(!isfinite(rel)||!isfinite(t.d)) { add(a.counts->nonfinite); return; }
      add_cta(z.cta_shifted,1);
      max_cta(z.cta_max_ratio,__float_as_uint(rel));
    }
    if(raw<0) add_cta(z.cta_clamped,1);
  });
}

__device__ inline void dia_bar(Slot& z,const Data& a,const Snl2Const& q,int p,int L,int N) {
  if(!z.dia.active) return;
  BlockLane lane;
  auto g=snl2_compact_geom(q,z.nd);
  Stencil op{q,z,g,L,N};
  auto& s=z.dia;
  int m=z.nf,D=z.nd,ns=N+2*g.maxd,nu=ns+2*g.maxd;
  // Thomas rows are dead here; keep small by[m*N] in SMEM z.rows even when
  // z.bwork falls back to global memory at 24 KiB (disjoint from bar = bwork + m*N).
  auto by=reinterpret_cast<real*>(z.rows);
  lane.for_bins(m*N,[&](int off) {
    int i=off/N+1,r=off%N,d=L+r,o=op.S(i,d),j=(i-1)*D+dir(L,r,D);
    auto& b=z.br[(i-1)*z.W+r];
    real y=-2.f*(s.sa1[o]+s.sa2[o]);
    for(int h=0;h<8;++h)
      y+=q.awg[h]*(s.sa1[op.S(i-op.row(h),d-op.col(h))]+s.sa2[op.S(i-op.row(h),d+op.col(h))]);
    real sp=a.sig[i-1]*q.jacobi,x=z.old[j]*sp;
    if(y>0) by[off]=(b.r+(a.next.ladds?z.q0[j]:0.f))/sp;
    else {
      by[off]=((a.next.ladds?z.q1[j]:0.f)-b.d)/(x>1.e-18f?x:1.e-18f);
      if(x>1.e-18f) z.bo[j]-=by[off]*(y/x)*sp;
    }
  });
  lane.barrier();
  real dep=a.dep[p],k=z.mw.km_wam,c=cons_dia(q,dep,k);
  int area=ns*q.ischg;
  auto bar=z.bwork+m*N;
  auto seed=[&](int i,int d) {
    return i>0&&i<=m&&d>=L&&d<L+N?by[(i-1)*N+d-L]:0.f;
  };
  lane.for_bins(area,[&](int j) {
    int i=j/ns+1,d=s.sa_c0+j%ns;
    real e=z.work[op.U(i,d)],af=a.af11[i-q.msc4mi],fac=c*af*e;
    real own=0,bc=0;
    for(int side=0;side<2;++side) {
      int sign=side?-1:1;
      real b=-2.f*seed(i,d);
      for(int h=0;h<8;++h) b+=q.awg[h]*seed(i+op.row(h),d+sign*op.col(h));
      real ep,em;
      op.parts(i,d,sign,ep,em);
      real sum=ep*q.dal1+em*q.dal2,term=e*sum*q.pquad2-ep*em*q.dal3*q.pquad2;
      real bf=b*term,bt=b*fac*q.pquad2;
      bc+=bf*e*af;
      own+=bf*(c*af)+bt*sum;
      bar[(2*side)*area+j]=bt*e*q.dal1-bt*q.dal3*em;
      bar[(2*side+1)*area+j]=bt*e*q.dal2-bt*q.dal3*ep;
    }
    bar[4*area+j]=own; bar[5*area+j]=bc;
  });
  lane.barrier();
  auto ue=bar+6*area;
  lane.for_bins(nu*q.ishgh,[&](int j) {
    int i=j/nu+1,d=j%nu-g.maxd;
    real v=i<=q.ischg&&d>=0&&d<ns?bar[4*area+(i-1)*ns+d]:0.f;
    for(int h=0;h<8;++h) {
      int y=i-op.row(h);
      if(y<1||y>q.ischg) continue;
      for(int side=0;side<2;++side) {
        int x=d-(side?-1:1)*op.col(h);
        if(x>=0&&x<ns) v+=q.awg[h]*bar[(2*side+(h>=4))*area+(y-1)*ns+x];
      }
    }
    ue[j]=v;
  });
  lane.barrier();
  lane.for_bins(nu,[&](int d) {
    for(int i=q.ishgh;i>m;--i) ue[(i-2)*nu+d]+=ue[(i-1)*nu+d]*q.fachfr;
  });
  lane.for_bins(m,[&](int i) {
    real bc=0;
    for(int j=i;j<area;j+=m) bc+=bar[5*area+j];
    z.aux[i]=bc;
  });
  lane.barrier();
  lane.for_bins(m*D,[&](int j) {
    int i=j/D,d=j%D;
    int start=(d+1-L+2*g.maxd+D)%D;
    for(int h=start;h<nu;h+=D) z.bo[j]+=ue[i*nu+h]*q.jacobi*a.sig[i];
  });
  if(lane.leader()) {
    real x=fmaxf(.75f*dep*k,.5f),x2=fmaxf(q.snlcs3*x,-1.e15f);
    if(x>.5f) {
      Acc bc=0;
      for(int i=0;i<m;++i) bc+=z.aux[i];
      real ex=math::strict::expf(x2),u=q.snlcs1/x,t=1.f-q.snlcs2*x;
      Acc b=bc*q.snlc1,bx=-b*ex*(Acc(t)*q.snlcs1/sq(x)+Acc(u)*q.snlcs2);
      if(x2>-1.e15f) bx+=b*(u*t)*exp(Acc(x2))*q.snlcs3;
      z.moment.km_wam+=bx*(.75f*dep); a.bars.param[p].depth+=bx*k*.75f;
    }
  }
  lane.barrier();
}
} // namespace swg::adj::gpu
