#pragma once
#include "adjoint/point/stage_a/static.h"
#include "roi/roi_extract.h"
#include <limits>

namespace swg::adj {
// SWAN 41.51 swanout1.ftn SWOEXA, exact wet nodes. The action index is
// direction-fast. Angles and their differentials are in degrees.
enum class Quantity { HS,HS2,TM01,DIR,DSPR,QB,DISSURF,UBOT,URMS,AC2,RTP,PDIR,TPS };
struct Node {
  Quantity q;
  int p,bin=0;
};
struct Convention {
  float dnorth=90,alcq=0,rho=0;
  bool inrhog=false;
};
inline float period_tail(float p,float frinth) {
  return 1.f/(p*(1.f+p*(frinth-1.f)));
}
template<class T> struct Moments {
  T A{},E{},C{},S{},M{};
  float ta,te,th;
  Moments(const M1PosInput& in,const T* a) {
    auto& t=in.t;
    auto s=t.spcsig;
    int D=t.mdc,m=t.msc;
    // swanout1.ftn:3613-3650,3874-3889. The direction integral
    // accumulates DDIR after the frequency reduction, unlike HS.
    ta=period_tail(t.pwtail[0]-1.f,in.frinth);
    te=period_tail(t.pwtail[0]-2.f,in.frinth);
    th=1.f/(t.pwtail[0]-1.f);
    for(int d=0;d<D;++d) {
      T prev{},w{};
      for(int i=0;i<m;++i) {
        T x=a[i*D+d],v=s[i]*x;
        float ss=s[i]*s[i];
        A=A+ss*x; E=E+(s[i]*ss)*x;
        if(i) w=w+.5f*(v+prev)*(s[i]-s[i-1]);
        prev=v;
      }
      if(m>3) w=w+prev*s[m-1]*th;
      w=w*t.ddir;
      M=M+w; C=C+w*t.spcdir[D+d]; S=S+w*t.spcdir[2*D+d];
    }
    A=A*t.frintf; E=E*t.frintf;
    if(m>3) for(int d=0;d<D;++d) {
      T ah=(s[m-1]*s[m-1])*a[(m-1)*D+d];
      A=A+ta*ah; E=E+te*(s[m-1]*ah);
    }
  }
  T angular(Quantity q,const M1PosInput& in,Convention c) const {
    float pi=in.t.pi;
    T r2=C*C+S*S;
    differentiable(M>0.f && r2>0.f,"zero circular resultant");
    if(q==Quantity::DIR) {
      auto at=roi::atan2f_cr(value(S),value(C));
      differentiable(!at.undecided,"angle rounding");
      T phi=ops<T>::atan2(S,C,at.v);
      T deg=(in.bnaut?phi:c.alcq+phi)*180.f/pi;
      int32_t flags=0;
      return seed<T>(roi::dir_wrap_degcnv(value(deg),in.bnaut,c.dnorth,flags),
                     (in.bnaut?-1.:1.)*perturb(deg));
    }
    T rr=ops<T>::sqrt_r(r2)/M;
    differentiable(rr<1.f,"unit circular resultant");
    return ops<T>::sqrt_r(2.f-2.f*rr)*180.f/pi;
  }
};
inline int node_column(const M1PosTables& b,Quantity q,float& factor,Convention c) {
  factor=1;
  switch(q) {
    case Quantity::QB: require(b.base.isurf,"QB unavailable"); return kColQB;
    case Quantity::DISSURF: {
      int id=b.base.tgt[kM1TgtDSXS];
      require(b.base.ladds&&id>=kNumCols,"JDSXS unavailable");
      if(c.inrhog) { require(c.rho>0,"density"); factor=c.rho; }
      return id;
    }
    case Quantity::UBOT: factor=std::sqrt(2.f); return kColUBOT;
    case Quantity::URMS: return kColUBOT;
    case Quantity::RTP: case Quantity::PDIR: case Quantity::TPS: throw Nondiff("argmax ROI");
    case Quantity::HS: case Quantity::HS2: case Quantity::DIR: case Quantity::DSPR:
    case Quantity::TM01: case Quantity::AC2: return -1;
  }
  throw std::invalid_argument("quantity");
}
inline void check_node(const M1PosTables& b,Node n) {
  require(n.p>0&&n.p<b.t.npoint&&(b.t.conv_mask[n.p]&2),"invalid wet point");
  require(n.bin>=0&&n.bin<b.t.mdc*b.t.msc,"action bin");
}
template<class T> T node(const M1PosInput& in,const M1PosTables& b,const State<T>& x,
                         Node n,Convention c={}) {
  check_node(b,n);
  const auto& t=in.t;
  auto a=x.a.data()+size_t(n.p)*t.nbins();
  float f;
  int col=node_column(b,n.q,f,c);
  if(col>=0) {
    T u=f*x.col[col*t.mcgrd+n.p];
    return n.q==Quantity::DISSURF&&c.inrhog?u*t.grav:u;
  }
  if(n.q==Quantity::AC2) return a[n.bin];
  if(n.q==Quantity::HS||n.q==Quantity::HS2) {
    T h=roi_hs(t,a);
    differentiable(h>0.f,"zero HS");
    return n.q==Quantity::HS?h:h*h;
  }
  Moments<T> r(in,a);
  if(n.q==Quantity::TM01) {
    differentiable(r.E>0.f,"zero TM01 denominator");
    return (2.f*t.pi)*r.A/r.E;
  }
  return r.angular(n.q,in,c);
}

// swanout1.ftn:1716-1749,1822-1848,3433-3465,3613-3650,3874-3966.
// Transpose the two quadratures separately at rounded operands.
inline void pull_node(const M1PosInput& in,const M1PosTables& b,const State<float>& x,
                      Node n,double w,State<double>& bar,Trace& tr,Convention c={}) {
  check_node(b,n);
  auto& t=in.t;
  int D=t.mdc,m=t.msc;
  float f;
  int col=node_column(b,n.q,f,c);
  if(!w) return;
  if(col>=0) {
    if(n.q==Quantity::DISSURF&&c.inrhog) w*=t.grav;
    bar.col[col*t.mcgrd+n.p]+=w*f;
    return;
  }
  size_t o=size_t(n.p)*t.nbins();
  auto a=x.a.data()+o,s=t.spcsig;
  auto y=bar.a.data()+o;
  if(n.q==Quantity::AC2) { y[n.bin]+=w; return; }
  if(n.q==Quantity::HS||n.q==Quantity::HS2) {
    float h=roi_hs(t,a);
    differentiable(h>0,"zero HS");
    seed_hs(t,a,n.q==Quantity::HS?w:2.*w*h,y,tr);
    return;
  }
  Moments<float> r(in,a);
  if(n.q==Quantity::TM01) {
    differentiable(r.E>0,"zero TM01 denominator");
    double ba=w/r.E*(2.f*t.pi),be=-w*(2.f*t.pi*r.A)/sq(r.E);
    for(int i=0;i<m;++i) {
      float u=s[i]*s[i];
      double h=ba*t.frintf*u+be*t.frintf*(s[i]*u);
      if(m>3&&i==m-1) h+=(ba*r.ta+be*r.te*s[i])*u;
      for(int d=0;d<D;++d) y[i*D+d]+=h;
    }
    return;
  }
  float C=r.C,S=r.S,M=r.M,r2=C*C+S*S;
  differentiable(M>0&&r2>0,"zero circular resultant");
  float fraction=std::sqrt(r2)/M;
  if(fraction<=std::sqrt(std::numeric_limits<float>::epsilon())||
     (n.q==Quantity::DSPR&&1.f-fraction<=std::sqrt(std::numeric_limits<float>::epsilon())))
    ++tr.stats.illcond;
  double bc,bs,bm=0;
  double u=w/t.pi*180.;
  if(n.q==Quantity::DIR) {
    differentiable(!roi::atan2f_cr(S,C).undecided,"angle rounding");
    double bphi=(in.bnaut?-u:u)/(sq(C)+sq(S));
    bc=-bphi*S; bs=bphi*C;
  } else {
    float R=std::sqrt(r2),ratio=R/M;
    differentiable(ratio<1.f,"unit circular resultant");
    double b=-2.*sqrt_bar(2.f-2.f*ratio,u),br2=sqrt_bar(r2,b/M);
    bc=br2*2.*C; bs=br2*2.*S; bm=-b*R/sq(M);
  }
  for(int d=0;d<D;++d) {
    double h=(bm+bc*t.spcdir[D+d]+bs*t.spcdir[2*D+d])*t.ddir;
    int j=(m-1)*D+d;
    if(m>3) y[j]+=h*r.th*s[m-1]*s[m-1];
    for(int i=m-1;i>0;--i,j-=D) {
      double z=h*(s[i]-s[i-1])*.5;
      y[j]+=z*s[i]; y[j-D]+=z*s[i-1];
    }
  }
}
} // namespace swg::adj
