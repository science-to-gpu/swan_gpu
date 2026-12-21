#pragma once
#include "adjoint/point/stage_a/sweep.h"
#include "tangent/trajectory.h"

namespace swg::adj {
struct Dot {
  double a=0,b=0,sa=0,sb=0;
  void lhs(double v,double w) { a+=v*w; sa+=std::abs(v*w); }
  void rhs(double v,double w) { b+=v*w; sb+=std::abs(v*w); }
  double scale() const { return std::max(sa,sb); }
  double error() const { return scale()?std::fabs(a-b)/scale():std::fabs(a-b); }
  bool live() const { return scale()>0&&std::abs(a)>=.1*scale(); }
  void check(double tol) const {
    if(!std::isfinite(scale())||!(error()<=tol)) {
      std::cerr<<std::setprecision(17)<<"dot "<<a<<" vs "<<b<<" scale "<<scale()<<" residual "<<error()<<"\n";
      require(false,"dot gate");
    }
  }
  void print() const { std::cout<<"["<<a<<","<<b<<","<<scale()<<","<<error()<<"]"; }
  void tables(const Direction& v,const TableBars& t) {
    for(size_t p=1;p<v.depth.size();++p) rhs(v.depth[p],t.depth[p]);
    rhs(v.gamma,t.gamma); rhs(v.alpha,t.alpha); rhs(v.cf,t.cf);
  }
  void state(const State<tan>& x,const State<double>& y,bool left) {
    auto add=[&](auto& u,auto& v) {
      for(size_t j=0;j<u.size();++j) {
        if(left) lhs(u[j].d,v[j]);
        else rhs(u[j].d,v[j]);
      }
    };
    add(x.a,y.a); add(x.col,y.col);
  }
};
struct Residual {
  double diff=0,norm=0;
  void pair(double x,double y) {
    require(std::isfinite(x)&&std::isfinite(y),"nonfinite bar");
    diff=std::max(diff,std::abs(x-y));
    norm=std::max(norm,std::max(std::abs(x),std::abs(y)));
  }
  void vectors(const std::vector<double>& x,const std::vector<double>& y) {
    require(x.size()==y.size(),"shape");
    for(size_t i=0;i<x.size();++i) pair(x[i],y[i]);
  }
  double rel() const { return norm?diff/norm:diff; }
};
struct Noise {
  uint32_t seed;
  double operator()() {
    seed=1664525u*seed+1013904223u;
    return double(seed)*0x1p-31-1.;
  }
};
} // namespace swg::adj
