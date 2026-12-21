#pragma once
#include "adjoint/roi/node.h"
#include "adjoint/point/stage_a/sweep.h"
#include "point/m1pos_solve.h"
#include "phys/transport_point.h"
#include <numeric>

namespace swg::adj::cpu {
using X=State<float>;
using Bar=State<double>;
using Vector=std::vector<double>;
inline void finite(double v) { ensure(std::isfinite(v),Status::nonfinite,"nonfinite adjoint"); }
inline double norm(const X& x,const Bar& b) {
  double n=0;
  auto scan=[&](auto& y,auto& by) {
    for(size_t j=0;j<y.size();++j) {
      finite(by[j]);
      double v=std::abs(y[j]*by[j]);
      finite(v); n=std::max(n,v);
    }
  };
  scan(x.a,b.a); scan(x.col,b.col);
  return n;
}

// SWAN 41.51 swancom1.ftn:1526-1533 SWCOMP. Applied at the beginning
// of each iteration. A checkpoint is the state BEFORE this projection.
template<class T> void project(const TInput& t,const M1PosTables& b,State<T>& x) {
  int ids[]={t.jhs,t.jubot,t.jpbot,t.jqb,t.jursel,t.jbiph};
  for(int j=0;j<b.base.ncols_dev;++j) {
    bool zero=j<kNumCols ? (std::find(t.zero_cols.begin(),t.zero_cols.end(),ids[j])!=t.zero_cols.end() ||
                 (t.itriad && (j==kColURSELL||j==kColBIPH))) : (b.extra_zero>>(j-kNumCols))&1;
    if(zero) std::fill_n(&x.col[j*t.mcgrd],t.mcgrd,T(0));
  }
}

// Match the serial INSAC and SWSTPC tests (m1pos_solve.cpp:95-115,280-305).
struct Stop {
  TConv cv;
  std::vector<uint8_t> wet,seen;
  std::vector<float> mom;
  const TInput& t;
  void sample(const X& x) {
    for(int p=0;p<t.mcgrd;++p)
      phys::transport_moments(BinView<const real,DirFast>{x.a.data()+size_t(p)*t.nbins(),t.mdc,t.msc},
                              t.spcsig,t.mdc,t.msc,&mom[2*p],&mom[2*p+1]);
  }
  Stop(const TInput& in,const M1PosTables& b,const X& x)
      :wet(in.mcgrd),seen(in.mcgrd),mom(in.mcgrd*2),t(in) {
    for(int p=0;p<t.mcgrd;++p) {
      wet[p]=b.dep2[p]>t.depmin; seen[p]=b.t.conv_mask[p]&1;
    }
    for(auto* a:{&cv.hsac1,&cv.hsac2,&cv.sacc1,&cv.sacc2,&cv.hsac0,&cv.sacc0,
                 &cv.hsdifc,&cv.tmdifc,&cv.delhs,&cv.deltm})
      a->assign(t.mcgrd,a==&cv.hsac1?99999.f:0.f);
    sample(x);
    transport_insac(t,wet.data(),seen.data(),mom.data(),&cv);
  }
  bool converged(int k,const X& x) {
    sample(x);
    TIterRecord r{};
    r.iter=k;
    transport_swstpc(t,wet.data(),seen.data(),mom.data(),&cv,&r);
    ensure(!r.nonfinite,Status::nonfinite,"nonfinite convergence");
    return (k>1||t.pnums[20]==0.f)&&r.accur>=t.pnums[3];
  }
};

// Inputs borrow a single immutable admitted table epoch. BC spectra are
// packed by distinct BGRIDP rows in first-occurrence order. The warm initial
// state follows SWAN 41.51 SNEXTI. Prescribed rows replace hotfile rows.
struct Model {
  const M1PosInput& in;
  const M1PosTables& b;
  const TInput& t;
  std::vector<int> boundary;
  std::vector<Reverse> dag;
  Trace trace;
  Tables<float> a;
  Model(const M1PosInput& input,const M1PosTables& tables):in(input),b(tables),t(in.t) {
    admit(in);
    require(t.have_bgridp&&t.mcgrd==b.t.npoint,"missing boundary or table epoch");
    std::vector<bool> used(t.mcgrd);
    for(int j=0;j<t.nbgrpt;++j) {
      int p=t.bgridp[6*j]-1;
      require(p>0&&p<t.mcgrd,"BGRIDP");
      if(!used[p]) boundary.push_back(p);
      used[p]=true;
    }
    for(int s=0;s<4;++s) dag.emplace_back(b.t,s);
    a=Tables<float>(in,b,Direction(t.mcgrd),0,trace);
    require(trace.valid(),"static replay differs");
  }
  bool cold(int k) const { return k==1&&t.icond!=4; }
  template<class T> State<T> start(const Direction* v=nullptr,double h=0) const {
    State<T> x(b);
    std::vector<float> cols(x.col.size());
    M1PosSolver solver(in,b,nullptr,{});
    solver.pack_m1cols(t.compda,cols.data());
    std::copy(cols.begin(),cols.end(),x.col.begin());
    std::copy_n(t.ac2,x.a.size(),x.a.begin());
    if(v&&!v->initial_ac2.empty()) {
      require(t.icond==4&&v->initial_ac2.size()==x.a.size(),"initial AC2 shape");
      for(size_t j=t.nbins();j<x.a.size();++j) x.a[j]=seed<T>(t.ac2[j],h*v->initial_ac2[j]);
    }
    if(v&&!v->initial_ac2.empty())
      for(int p:boundary) std::copy_n(t.ac2+size_t(p)*t.nbins(),t.nbins(),x.a.begin()+size_t(p)*t.nbins());
    if(v&&!v->bc_spec.empty()) {
      require(v->bc_spec.size()==boundary.size()*t.nbins(),"BC shape");
      size_t j=0;
      for(int p:boundary) for(int i=0;i<t.nbins();++i) {
        size_t o=size_t(p)*t.nbins()+i;
        x.a[o]=seed<T>(t.ac2[o],h*v->bc_spec[j++]);
      }
    }
    return x;
  }
  template<class T> void sweep(int step,State<T>& x,Point<T>& z,const Tables<T>& tab,Trace& tr) const {
    int k=step/4+1,s=step%4;
    auto mp=m1pos_iter_params(b,k,0,true);
    for(int j=0;j<int(b.t.level_geom[s].size());++j)
      adj_point_primal(b,tab,mp,s,j,cold(k),x,x,x,z,tr);
    require(tr.valid(),"invalid primal sweep");
  }
  template<class T> State<T> forward(int steps,const Direction& v,double h,Trace& tr) const {
    Tables<T> tab(in,b,v,h,tr);
    auto x=start<T>(&v,h);
    Point<T> slot(b);
    for(int i=0;i<steps;++i) {
      if(!(i%4)) project(t,b,x);
      sweep(i,x,slot,tab,tr);
    }
    return x;
  }
  Direction gradient(TableBars& v,const Bar& bar,Linearization lin) const {
    finish_tables(in,b,v);
    Direction g(t.mcgrd);
    g.depth=std::move(v.depth);
    g.wlev=std::accumulate(g.depth.begin()+1,g.depth.end(),0.);
    g.friction=std::move(v.friction);
    g.wind_x=std::move(v.wind_x); g.wind_y=std::move(v.wind_y);
    g.alpha=v.alpha; g.gamma=v.gamma; g.cf=v.cf;
    for(int p:boundary) {
      auto y=bar.a.begin()+size_t(p)*t.nbins();
      g.bc_spec.insert(g.bc_spec.end(),y,y+t.nbins());
    }
    if(t.icond==4&&lin.mode!=Mode::ift) {
      g.initial_ac2=bar.a;
      std::fill_n(g.initial_ac2.begin(),t.nbins(),0.);
#ifndef SWG_ADJ_TEST_BGRIDP_LEAK
      for(int p:boundary) std::fill_n(g.initial_ac2.begin()+size_t(p)*t.nbins(),t.nbins(),0.);
#endif
#ifdef SWG_ADJ_GATE
      if(lin.fault==Linearization::NoInitial)
        std::fill(g.initial_ac2.begin(),g.initial_ac2.end(),0.);
#endif
    }
    for(auto* x:{&g.depth,&g.wind_x,&g.wind_y,&g.friction,&g.bc_spec,&g.initial_ac2})
      for(double d:*x) finite(d);
    for(double d:{g.cf,g.wlev,g.gamma,g.alpha}) finite(d);
    return g;
  }
};
} // namespace swg::adj::cpu
