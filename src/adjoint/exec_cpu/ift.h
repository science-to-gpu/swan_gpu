#pragma once
#include "adjoint/exec_cpu/reverse.h"

namespace swg::adj::cpu {
struct NotCertified : std::runtime_error { using std::runtime_error::runtime_error; };
inline void certify(bool ok,const char* why) { if(!ok) throw NotCertified(why); }
inline double dot(const Vector& a,const Vector& b) {
  double sum=std::inner_product(a.begin(),a.end(),b.begin(),0.);
  finite(sum);
  return sum;
}
inline void axpy(Vector& y,double h,const Vector& x) {
  for(size_t j=0;j<x.size();++j) y[j]+=h*x[j];
}

// ADR-0009 §2.1. Restarted GMRES(16) with two classical Gram-Schmidt
// passes. Reserve the last matvec for a true residual, including after
// a happy breakdown. The rotated estimate alone never authorizes output.
template<class Apply> Vector gmres(const Vector& b,Apply A,Certificate& cert) {
  constexpr int M=16;
  Vector x(b.size()),r=b;
  double beta=std::sqrt(dot(b,b)),ref=beta;
  if(!ref) return x;
  cert.residual=1;
  while(cert.matvecs<63) {
    std::vector<Vector> V;
    double H[M+1][M]{},g[M+1]{},cs[M]{},sn[M]{};
    g[0]=beta;
    for(double& u:r) u/=beta;
    V.push_back(r);
    int n=0;
    while(n<M&&cert.matvecs<63) {
      int j=n++;
      auto v=A(V[j]); ++cert.matvecs;
      for(int pass=0;pass<2;++pass) {
        double h[M]{};
        for(int i=0;i<=j;++i) h[i]=dot(V[i],v);
        for(int i=0;i<=j;++i) { H[i][j]+=h[i]; axpy(v,-h[i],V[i]); }
      }
      double sub=H[j+1][j]=std::sqrt(dot(v,v));
      for(int i=0;i<j;++i) {
        double u=H[i][j],w=H[i+1][j];
        H[i][j]=cs[i]*u+sn[i]*w;
        H[i+1][j]=cs[i]*w-sn[i]*u;
      }
      double den=std::hypot(H[j][j],sub);
      certify(den>0&&std::isfinite(den),"singular Hessenberg");
      cs[j]=H[j][j]/den; sn[j]=sub/den; H[j][j]=den;
      g[j+1]=-sn[j]*g[j]; g[j]*=cs[j];
      // Resolve the small parameter signal even when the orthogonal
      // residual estimate crosses the certification threshold early.
      if(!sub||std::abs(g[j+1])<=1.e-12*ref) break;
      for(double& u:v) u/=sub;
      V.push_back(std::move(v));
    }
    for(int i=n-1;i>=0;--i) {
      for(int j=i+1;j<n;++j) g[i]-=H[i][j]*g[j];
      g[i]/=H[i][i]; finite(g[i]);
      axpy(x,g[i],V[i]);
    }
    r=b;
    axpy(r,-1.,A(x)); ++cert.matvecs;
    beta=std::sqrt(dot(r,r));
    cert.residual=beta/ref;
    if(cert.residual<=1.e-6) return x;
  }
  throw NotCertified("Krylov residual");
}

inline double scaled_defect(const X& x,const X& y) {
  double peak=0;
  auto block=[&](auto& a,auto& b) {
    double d=0,s=0;
    for(size_t i=0;i<a.size();++i) {
      finite(a[i]); finite(b[i]);
      d=std::max(d,std::abs(double(a[i])-b[i]));
      s=std::max({s,std::abs(double(a[i])),std::abs(double(b[i]))});
    }
    if(s) peak=std::max(peak,d/s);
  };
  block(x.a,y.a); block(x.col,y.col);
  return peak;
}
inline bool same_branches(const Trace& a,const Trace& b) {
  if(a.source_arms.count!=b.source_arms.count||
     a.source_arms.digest()!=b.source_arms.digest()) return false;
  for(int j=0;j<Last;++j) {
    auto& x=a.branch[j]; auto& y=b.branch[j];
    if(x.count!=y.count||x.ones!=y.ones||x.digest()!=y.digest()) return false;
  }
  return true;
}

// The free action bins are precisely the solver-owned sectors. Unvisited
// bins are inputs, including the incoming half of a prescribed boundary.
// Never include their identity rows in (I-J^T). Columns are part of X.
struct Free {
  std::vector<uint8_t> active;
  size_t count=0;
  explicit Free(const Model& m):active(size_t(m.t.mcgrd)*m.t.mdc) {
    for(int s=0;s<4;++s) for(size_t j=0;j<m.b.t.level_geom[s].size();++j) {
      auto& st=m.b.t.level_state[s][j];
      if(st.flags&(kTDry|kTNoUpwind|kTNoBins)) continue;
      int p=m.b.t.level_geom[s][j].k[0]-1;
      for(int d=st.idcmin;d<=st.idcmax;++d) {
        auto& bit=active[p*m.t.mdc+dir(d,0,m.t.mdc)];
        if(!bit) { bit=1; count+=m.t.msc; }
      }
    }
  }
  template<class F> void visit(const TInput& t,F fn) const {
    for(int p=1;p<t.mcgrd;++p) for(int i=0;i<t.msc;++i)
      for(int d=0;d<t.mdc;++d)
        fn(size_t(p)*t.nbins()+i*t.mdc+d,active[p*t.mdc+d]);
  }
  Vector pack(const TInput& t,const Bar& x) const {
    Vector y;
    y.reserve(count+x.col.size());
    visit(t,[&](size_t j,bool free){ if(free) y.push_back(x.a[j]); });
    y.insert(y.end(),x.col.begin(),x.col.end());
    return y;
  }
  Bar unpack(const Model& m,const Vector& v) const {
    Bar y(m.b);
    size_t i=0;
    visit(m.t,[&](size_t j,bool free){ if(free) y.a[j]=v[i++]; });
    std::copy(v.begin()+count,v.end(),y.col.begin());
    return y;
  }
};

inline void fixed_point(const Request& req,Result& result) {
  auto& m=req.model;
  auto& rep=result.report;
  auto& cert=rep.cert;
  certify(!req.K,"IFT requires the natural stop");
  auto x=m.start<float>();
  Stop stop(m.t,m.b,x);
  Point<float> slot(m.b);
  Trace prev;
  std::vector<X> pass;
  pass.reserve(5);
  for(int k=1;k<=m.t.itermx;++k) {
    Trace tr;
    tr.certify_pass=true;
    pass.clear();
    pass.push_back(x);
    project(m.t,m.b,x);
    for(int s=0;s<4;++s) {
      m.sweep(4*(k-1)+s,x,slot,m.a,tr);
      pass.push_back(x);
    }
    rep.K=k;
    cert.defect=scaled_defect(pass.front(),x);
    cert.clamps=tr.branch[Limiter].ones+tr.branch[WindLimit].ones;
    if(cert.defect<=1.e-6&&!cert.clamps&&k>1)
      cert.passes=same_branches(prev,tr)?cert.passes+1:1;
    else cert.passes=0;
    prev=tr;
    if(stop.converged(k,x)) { cert.converged=k<m.t.itermx; break; }
  }
  certify(cert.converged&&cert.passes>=3,"stationary pass certificate");
  project(m.t,m.b,pass[0]);
  Free free(m);
  Bar seed(m.b);
  terminal(req,x,seed,result);
  SweepBar rev(m.t,m.b,m.a,Linearization{});
  auto pull=[&](const Vector& v,TableBars& tab) {
    Bar y=free.unpack(m,v);
    for(int s=3;s>=0;--s)
      rev.run(m.dag[s],s,rep.K,false,pass[s],pass[s+1],y,tab,req.scatter);
    project(m.t,m.b,y);
    return y;
  };
  auto apply=[&](const Vector& v) {
    TableBars tab(m.b.t);
    auto w=v;
    axpy(w,-1.,free.pack(m.t,pull(v,tab)));
    return w;
  };
  auto lambda=gmres(free.pack(m.t,seed),apply,cert);
  TableBars tab(m.b.t);
  auto y=pull(lambda,tab);
  free.visit(m.t,[&](size_t j,bool owned){ y.a[j]=owned?0.:y.a[j]+seed.a[j]; });
  result.grad=m.gradient(tab,y,req.linear);
  rep.trace=rev.tr;
  rep.boundary_edges=rev.boundary_edges;
}
} // namespace swg::adj::cpu
