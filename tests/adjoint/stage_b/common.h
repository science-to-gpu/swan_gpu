#pragma once
#include "adjoint/exec_cpu/batch.h"
#include "stage_a/dot.h"
#include <map>

namespace swg::adj::test {
using namespace cpu;
using Q=Quantity;
constexpr const char* names[]={"HS","HS2","TM01","DIR","DSPR","QB","DISSURF","UBOT","URMS","AC2"};
inline int point(const Model& m,int x,int y) { return m.t.kgrpnt[x+y*m.t.mxc]-1; }
inline Node target(const Model& m,Q q,int x=6,int y=3) { return {q,point(m,x,y),8*m.t.mdc}; }
inline void check(const Result& r) {
  require(r.status==SWG_ADJ_OK,"status "+std::to_string(r.status)+" "+r.reason);
  require(r.report.trace.valid()&&r.report.boundary_edges>0&&!r.output.empty(),"incomplete adjoint");
}
inline bool empty(const Result& r) {
  const auto& g=r.grad;
  return r.output.empty()&&g.depth.empty()&&g.bc_spec.empty()&&g.initial_ac2.empty()&&
         g.wind_x.empty()&&g.wind_y.empty()&&g.friction.empty()&&!g.alpha&&!g.gamma&&!g.cf&&!g.wlev;
}
template<class T> bool equal_bits(const std::vector<T>& x,const std::vector<T>& y) {
  return x.size()==y.size()&&(x.empty()||!std::memcmp(x.data(),y.data(),x.size()*sizeof(T)));
}
inline void same(const Result& a,const Result& b) {
  check(a); check(b);
  auto& x=a.grad; auto& y=b.grad;
  require(a.report.K==b.report.K&&equal_bits(a.output,b.output)&&equal_bits(x.depth,y.depth)&&
          equal_bits(x.wind_x,y.wind_x)&&equal_bits(x.wind_y,y.wind_y)&&
          equal_bits(x.friction,y.friction)&&equal_bits(x.bc_spec,y.bc_spec)&&
          equal_bits(x.initial_ac2,y.initial_ac2)&&
          equal_bits(Vector{x.cf,x.alpha,x.gamma,x.wlev},Vector{y.cf,y.alpha,y.gamma,y.wlev}),"bit diff");
}
inline double parity(const Direction& a,const Direction& b) {
  double worst=0;
  auto block=[&](auto& x,auto& y) {
    Residual r;
    r.vectors(x,y);
    worst=std::max(worst,r.rel());
  };
  block(a.depth,b.depth); block(a.friction,b.friction);
  block(a.wind_x,b.wind_x); block(a.wind_y,b.wind_y);
  block(a.bc_spec,b.bc_spec); block(a.initial_ac2,b.initial_ac2);
  for(auto u:{std::pair{a.cf,b.cf},{a.alpha,b.alpha},{a.gamma,b.gamma},{a.wlev,b.wlev}}) {
    Residual r; r.pair(u.first,u.second);
    worst=std::max(worst,r.rel());
  }
  require(worst<=1.e-12,"pull vs scatter");
  return worst;
}
inline void pair(Dot& dot,const Direction& v,const Direction& g) {
  auto add=[&](auto& x,auto& y) {
    for(size_t j=0;j<x.size();++j) dot.rhs(x[j],y.at(j));
  };
  add(v.depth,g.depth); add(v.friction,g.friction);
  add(v.wind_x,g.wind_x); add(v.wind_y,g.wind_y);
  add(v.bc_spec,g.bc_spec); add(v.initial_ac2,g.initial_ac2);
  dot.rhs(v.wlev,g.wlev); dot.rhs(v.cf,g.cf); dot.rhs(v.alpha,g.alpha); dot.rhs(v.gamma,g.gamma);
}
} // namespace swg::adj::test
