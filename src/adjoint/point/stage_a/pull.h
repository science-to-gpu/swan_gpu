#pragma once
#include "adjoint/primal/transport.h"

namespace swg::adj {
template<class A> struct RowBar { A r,d,l,u,x; };

// SWAN 41.51 swancom1.ftn:6418-6465. Transpose the executed two recurrences,
// not a solve against the original matrix. Separate b/d and n/d divisions
// keep FP32 intermediates representable for small, unguarded pivots.
template<class A>
SWG_FN int pull_thomas(const Row<real>* a,RowBar<A>* b,int n) {
  int guards=0;
  for(int j=0;j<n;++j) {
    real d=a[j].d;
    bool ok=::fabsf(d)>1.e-20f;
    if(!ok) { ++guards; d=::copysignf(1.e-20f,d); }
    A z=b[j].x/d;
    b[j].r+=z;
    if(ok) {
      if constexpr(sizeof(A)==sizeof(real)) b[j].d-=z*a[j].x;
      else b[j].d-=z*(A(a[j].n)/d);
    }
    if(j+1<n) {
      b[j].u-=z*a[j+1].x;
      b[j+1].x-=z*a[j].u;
    }
  }
  for(int j=n-1;j>0;--j) {
    int i=j-1;
    real d=a[i].d;
    bool ok=::fabsf(d)>1.e-20f;
    if(!ok) { ++guards; d=::copysignf(1.e-20f,d); }
    A bt=-a[i].u*b[j].d-a[i].r*b[j].r;
    A q=bt/d;
    b[i].u-=a[j].t*b[j].d;
    b[i].r-=a[j].t*b[j].r;
    b[j].l+=q;
    if(ok) {
      if constexpr(sizeof(A)==sizeof(real)) b[i].d-=q*a[j].t;
      else b[i].d-=q*(A(a[j].l)/d);
    }
  }
  return guards;
}

// SOLPRE swancom1.ftn:6204-6217 replaces the row. ADDDIS bar_t01
// has a separate path from before that replacement.
template<class A>
SWG_FN A publish(RowBar<A>& bar,bool identity,A bar_t01,A& old) {
  if(identity) {
    old+=bar.r;
    bar.r=bar.d=bar.l=bar.u=A(0);
  }
  return bar.r-bar_t01;
}

// Transpose one child use with the child's metric and scheme. Packed
// P contains zero on predictor ties, exits, masked bins and warm steps.
template<class A>
SWG_FN void pull_edge(const TTaskGeom& g,bool sord,int axis,bool far,real cg,real child_cg,
                      real ec,real es,real action,A R,A P,A& ba,A& bcg) {
  auto e=action_edge(g,axis,cg,ec,es,action,far);
  A mu;
  if(sord) {
    A b=far?-R:R;
    ba+=(b*e.m)*(far?real(0.5):real(2));
    mu=b*e.t;
  } else {
    ba+=R*e.x;
    ba+=R*e.y;
    mu=R*action;
  }
  bcg+=(mu*g.rdx[axis])*ec+(mu*g.rdy[axis])*es;
  if(!far && P!=A(0)) {
    auto w=spredt_weight(g,child_cg,ec,es);
    ba+=P*(axis?w.v:w.w);
  }
}

template<class A>
SWG_FN A pull_weight(const TTaskGeom& g,real cg,real ec,real es,real u2,real u3,A P) {
  auto w=spredt_weight(g,cg,ec,es);
  A bw=P*u2-P*u3;
  A bn=bw/w.d, bd=-bn*(A(w.n)/w.d);
  A bx=bn*g.rdx[0]+bd*(g.rdx[0]+g.rdx[1]);
  A by=bn*g.rdy[0]+bd*(g.rdy[0]+g.rdy[1]);
  return bx*ec+by*es;
}
} // namespace swg::adj

namespace swg::adj {
// swancom1.ftn:8289-8326. A negative factor keeps projected positives
// unscaled. A tie at zero follows !(x < 0), including signed zero.
template<class A>
SWG_FN void pull_scale(Scale<real> s,const Row<real>* a,RowBar<A>* b,int n) {
  if(!s.negative) return;
  real den=s.positive<1.e-15f?1.e-15f:s.positive;
  A bf=0;
  if(s.factor>=0) for(int j=0;j<n;++j) if(!(a[j].x<0)) bf+=b[j].x*a[j].x;
  A bt=bf/den,bp=s.positive<1.e-15f?A(0):-bt*(A(s.total)/den);
  for(int j=0;j<n;++j)
    b[j].x=bt+(a[j].x<0?A(0):bp+b[j].x*(s.factor<0?real(1):s.factor));
}

// STRSD swancom5.ftn. Reverse one masked row, accumulating the three
// CAD coefficients and the two old-action contributions separately.
template<class A>
SWG_FN void pull_side(const TParams& par,bool hl,bool hr,bool ml,bool mr,
                      real left,real mid,real right,real al,real ar,
                      A br,A bd,A bl,A bu,A& l,A& m,A& r,A& left_old,A& right_old) {
  Side lo=side(par,left,mid),hi=side(par,mid,right);
  m+=bd*hi.left-bd*lo.right;
  if(!hl&&mid<0) m-=bd*lo.left;
  else if(hl&&ml) l-=bl*lo.left;
  else if(hl) { l+=br*al*lo.left; left_old+=br*(lo.left*left); }
  if(!hr&&mid>0) m+=bd*hi.right;
  else if(hr&&mr) r+=bu*hi.right;
  else if(hr) { r-=br*ar*hi.right; right_old-=br*(hi.right*right); }
}
} // namespace swg::adj
