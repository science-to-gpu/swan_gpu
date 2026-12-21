#pragma once
#include "adjoint/ops/adj_ops.h"
#include "point/tmodel.h"

namespace swg::adj {
// SWAN 41.51 swancom5.ftn:2158-2166,2446-2535. Expose both BSBT
// products. SORDUP forms the sum first and scales *a*, never CG.
template<class T> struct Edge { T x,y,m,t; };
template<class T>
SWG_FN Edge<T> action_edge(const TTaskGeom& g,int j,T cg,real ec,real es,T a,
                            bool far,bool spherical=false,real clq=1,real clp=1) {
  T x=g.rdx[j]*(cg*ec), y=g.rdy[j]*(cg*es);
  T t=a*(far ? real(0.5) : real(2));
  if (spherical) y=y*clq/clp;
  return {x,y,x+y,t};
}
// SWAN 41.51 swancom5.ftn:4574-4602 SPREDT
template<class T> struct Weight { T n,d,w,v; };
template<class T>
SWG_FN Weight<T> spredt_weight(const TTaskGeom& g,T cg,real ec,real es) {
  T x=cg*ec,y=cg*es;
  T n=g.rdx[0]*x+g.rdy[0]*y;
  T d=(g.rdx[0]+g.rdx[1])*x+(g.rdy[0]+g.rdy[1])*y;
  T w=n/d;
  return {n,d,w,T(1)-w};
}
SWG_FN int dir(int first,int j,int D) {
  int id=first+j-1;
  return id<0?id+D:id;
}
template<class T> struct Row {
  T r,d,l,u,t,n,x;
};
template<class T> T pivot(T d,Trace& tr) {
  if (tr.mark(Pivot,std::fabs(value(d))<=1.e-20f)) {
    ++tr.counters[kAdjCntPivotGuard];
    return T(std::copysign(1.e-20f,value(d)));
  }
  return d;
}
// SWAN 41.51 swancom1.ftn:6418-6465 SOLMAT, with executed rounded operands.
template<class T> void thomas(Row<T>* row,int count,Trace& tr) {
  for (int j=1;j<count;++j) {
    auto& p=row[j-1]; auto& a=row[j];
    a.t=a.l/pivot(p.d,tr);
    a.d=a.d-a.t*p.u;
    a.r=a.r-a.t*p.r;
  }
  for (int j=count-1;j>=0;--j) {
    auto& a=row[j];
    a.n=j==count-1?a.r:a.r-a.u*row[j+1].x;
    a.x=a.n/pivot(a.d,tr);
  }
}
template<class T> struct Scale { T total,positive,factor; bool negative; };
// SWAN 41.51 swancom1.ftn:8289-8326 RESCALE
template<class T> Scale<T> rescale(Row<T>* row,int n,Trace& tr) {
  Scale<T> s{};
  for (int j=0;j<n;++j) {
    T x=row[j].x;
    s.total=s.total+x;
    if (tr.mark(NegativeBin,x<T(0))) s.negative=true;
    else s.positive=s.positive+x;
  }
  if (s.negative) {
    T den=tr.mark(Floor,s.positive<T(1.e-15))?T(1.e-15):s.positive;
    s.factor=s.total/den;
  }
  tr.mark(NegativeFactor,s.negative && s.factor<T(0));
  return s;
}
template<class T> T scaled(const Scale<T>& s,T x) {
  if (!s.negative) return x;
  T p=x<T(0)?T(0):x;
  return s.factor>=T(0)?s.factor*p:p;
}
// SWAN 41.51 swancom5.ftn STRSD (phys/m1pos_point.h:1499-1547).
struct Side { real left,right; };
template<class T> SWG_FN Side side(const TParams& p,T x,T y) {
  if (x>T(1.e-8) && y>T(1.e-8)) return {p.pn2,p.pn1};
  if (x<T(-1.e-8) && y<T(-1.e-8)) return {p.pn1,p.pn2};
  return {p.pnh,p.pnh};
}
} // namespace swg::adj
