#pragma once
#include "adjoint/primal/tables.h"
#include "adjoint/primal/transport.h"

namespace swg::adj {
// SWAN 41.51 swancom4.ftn:1469-1510 SWSNL2. Partial in UE units,
// holding the two interpolated partners and CONS fixed. Both product
// terms are live. Conversion to action tendency cancels sigma*J.
struct DiaPartial {
  float e,factor,coefficient,sum[2],term[2],pquad2;
  double damping() const {
    auto partial=[&](int i) {
      return double(coefficient)*term[i]+double(factor)*sum[i]*pquad2;
    };
    return 2.*(partial(0)+partial(1));
  }
};
template<class Z,class T>
DiaPartial local_dia(const Z& z,const Tables<T>& a,const Snl2Const& q,int i,int d) {
  auto g=snl2_compact_geom(q,z.nd);
  auto U=[&](int r,int c) { return value(z.work[(r-q.islow)*g.ue_w+c-z.dia.sa_c0+g.maxd]); };
  DiaPartial x{};
  x.e=U(i,d);
  x.coefficient=value(z.dia.cons)*value(a.af11[i-q.msc4mi]);
  x.factor=x.coefficient*x.e;
  x.pquad2=q.pquad2;
  const auto* w=q.awg;
  for(int j=0;j<2;++j) {
    int s=j?-1:1;
    float ep=w[0]*U(i+q.isp1,d+s*q.idp1)+w[1]*U(i+q.isp1,d+s*q.idp)
            +w[2]*U(i+q.isp,d+s*q.idp1)+w[3]*U(i+q.isp,d+s*q.idp);
    float em=w[4]*U(i+q.ism1,d-s*q.idm1)+w[5]*U(i+q.ism1,d-s*q.idm)
            +w[6]*U(i+q.ism,d-s*q.idm1)+w[7]*U(i+q.ism,d-s*q.idm);
    x.sum[j]=ep*q.dal1+em*q.dal2;
    x.term[j]=x.e*x.sum[j]*q.pquad2-ep*em*q.dal3*q.pquad2;
  }
  return x;
}

inline constexpr double kDiaShiftThresholdRatio = 0.5;

inline double checked_shift(double damping,double pat,double diag,Trace& tr) {
  auto& c=tr.stats;
  double raw=damping-pat;
  if(!std::isfinite(damping)||!std::isfinite(pat)||!std::isfinite(raw)||
     !std::isfinite(diag)||!(diag>0.)) {
    ++c.n_delta_nonfinite;
    throw std::runtime_error("nonfinite DIA shift or nonpositive diagonal");
  }
  require(pat>=0,"wrong Patankar sign");
  c.n_delta_clamped+=raw<0;
  // Stability-thresholded selective shift: for M_ii > 0 and raw >= 0, enforces
  // |mu(D)| <= r (r = 0.50), leaving locally contractive rows (0 <= raw <= r*M_ii) unshifted.
  double D=std::max(0.,(raw-kDiaShiftThresholdRatio*diag)/(1.+kDiaShiftThresholdRatio));
#ifdef SWG_ADJ_GATE
  D*=tr.linear.scale;
  if(tr.linear.fault==Linearization::FlipD) D=-D;
#endif
  double ratio=D/std::abs(diag);
  if(!std::isfinite(ratio)||!std::isfinite(diag+D)) {
    ++c.n_delta_nonfinite;
    throw std::runtime_error("invalid shifted diagonal");
  }
  require(D>=0,"negative DIA shift");
  c.shifted+=D>0;
  c.max_ratio=std::max(c.max_ratio,ratio);
  uint64_t bits;
  std::memcpy(&bits,&D,sizeof(bits));
  c.shift_bits+=bits; // independent of forward/reverse task order
  return D;
}

// One CPU point slot. Never save D on a sweep tape. The uneliminated
// diagonal must be captured before thomas overwrites it.
struct LinearRow { double shift,d,r; };
template<class Z,class T>
bool prepare_shift(Z& z,const Tables<T>& a,const M1PosParams& mp,int i,int L,int N,Trace& tr) {
  if(!tr.linear.implicit()||!z.dia.active) return false;
  require(mp.iquad==2,"DIA controls");
  bool live=false;
  for(int r=0;r<N;++r) {
    int d=dir(L,r,z.nd),j=i*z.nd+d;
    auto& w=z.tmp[r];
    w.shift=0;
    w.d=value(z.assembled[i*z.W+r].d);
    if(mp.fulcir||z.mask[d]) {
      auto x=local_dia(z,a,mp.snl2,i+1,L+r);
      // swancom4.ftn:1520-1548. Same REDC1 as the signed split,
      // including rounded SIGPI and the 1e-18 floor.
      w.shift=checked_shift(x.damping(),-double(value(z.terms[j].r1q)),w.d,tr);
      w.d+=w.shift;
      live|=w.shift!=0;
    }
  }
  if(live) ++tr.stats.blocks;
  else ++tr.stats.bypassed;
  return live;
}

inline double checked_pivot(double x,Trace& tr) {
  if(!std::isfinite(x)||std::abs(x)<=1.e-20f) {
    ++tr.counters[kAdjCntPivotGuard];
    throw std::runtime_error("invalid shifted pivot");
  }
  return x;
}

// ADR-0009 §5. Replace only the derivative payload at the *raw* xp.
// The anchored test solves against M + delta M + D for the same block.
template<class Z,class T>
void linear_solve(Z& z,const Tables<T>& a,const M1PosParams& mp,int i,int L,int N,Trace& tr) {
  if(!prepare_shift(z,a,mp,i,L,N,tr)) return;
  auto y=&z.rows[i*z.W],m=&z.assembled[i*z.W];
  auto w=z.tmp.data();
  auto coeff=[](T x) {
    if constexpr(std::is_same_v<T,anc>) return x.shifted();
    else return double(value(x));
  };
  for(int r=0;r<N;++r) {
    auto& v=m[r];
    double rhs=perturb(v.r)-perturb(v.d)*value(y[r].x);
    if(r) rhs-=perturb(v.l)*value(y[r-1].x);
    if(r+1<N) rhs-=perturb(v.u)*value(y[r+1].x);
#ifdef SWG_ADJ_GATE
    if(tr.linear.fault!=Linearization::NoRhs)
#endif
      rhs+=w[r].shift*perturb(z.old[i*z.nd+dir(L,r,z.nd)]);
    w[r].r=rhs;
    if constexpr(std::is_same_v<T,anc>) w[r].d+=perturb(v.d);
    if(r) {
      double f=coeff(v.l)/checked_pivot(w[r-1].d,tr);
      w[r].d-=f*coeff(m[r-1].u);
      w[r].r-=f*w[r-1].r;
    }
  }
  double dx=0;
  for(int r=N-1;r>=0;--r) {
    dx=(w[r].r-coeff(m[r].u)*dx)/checked_pivot(w[r].d,tr);
    require(std::isfinite(dx),"invalid shifted tangent");
    y[r].x=T(value(y[r].x),dx);
  }
}
} // namespace swg::adj
