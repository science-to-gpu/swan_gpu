#pragma once
#include "replay/driver.h"
#include "adjoint/primal/point.h"
#include "adjoint/primal/roi.h"
#include <iostream>
#include <iomanip>
#include <fstream>

namespace swg::adj {
// SWAN 41.51 swancom1.ftn:1526-1533. Mirror zero_cols on primal
// and tangent columns. Same projection is its own transpose.
template<class T> void reset_columns(const TInput& t,const M1PosTables& b,State<T>& state) {
  int ids[]={t.jhs,t.jubot,t.jpbot,t.jqb,t.jursel,t.jbiph};
  for(int j=0;j<b.base.ncols_dev;++j) {
    bool zero=j<kNumCols ? (std::find(t.zero_cols.begin(),t.zero_cols.end(),ids[j])!=t.zero_cols.end() ||
                 (t.itriad && (j==kColURSELL||j==kColBIPH))) : (b.extra_zero>>(j-kNumCols))&1;
    if(zero) std::fill_n(&state.col[j*t.mcgrd],t.mcgrd,T(0));
  }
}
template<class T> State<T> start(Fixture& f) {
  State<T> x(f.b);
  auto& t=f.in.t;
  std::copy_n(t.ac2,x.a.size(),x.a.begin());
  M1PosSolver solver(f.in,f.b,nullptr,{});
  std::vector<float> col(x.col.size());
  solver.pack_m1cols(t.compda,col.data());
  std::copy(col.begin(),col.end(),x.col.begin());
  return x;
}
template<class T> void sweep(Fixture& f,const Tables<T>& a,State<T>& x,Point<T>& z,
                             int k,int s,Trace& tr) {
  auto mp=m1pos_iter_params(f.b,k,0,true);
  bool cold=k==1&&f.in.t.icond!=4;
  for(int j=0;j<int(f.b.t.level_geom[s].size());++j)
    adj_point_primal(f.b,a,mp,s,j,cold,x,x,x,z,tr);
}

struct Probe {
  Direction v;
  int peak=0;
  std::vector<int> roi;
  void load(const char* path) {
    std::ifstream in(path);
    for(auto& q:v.depth) require(bool(in>>q)&&std::isfinite(q),"direction input");
    std::string extra;
    require(!(in>>extra)&&in.eof()&&v.depth.at(peak)==1,"direction size or peak");
  }
  explicit Probe(Fixture& f,int index): v(f.b.t.npoint) {
    // Phase 0 probes.py b7303c5. Stable wet mask, x fastest.
    const auto& t=f.in.t;
    int centers[][6]={{30,5,36,15,10,15},{36,20,43,17,10,20},{45,44,53,39,10,44}};
    int* centersXY=centers[t.myc==31?0:t.myc==41?1:2];
    int i=index>=6?(index-6)%3:(index>0&&index<4?index-1:0);
    int cx=centersXY[2*i],cy=centersXY[2*i+1];
    if(index>=9) --cx;
    if(index>=12) ++cy;
    require(cx<t.mxc && cy<t.myc,"probe grid");
    peak=t.kgrpnt[cx+cy*t.mxc]-1;
    for(int j=0;j<t.mxc*t.myc;++j) {
      int p=t.kgrpnt[j]-1;
      if(p<=0) continue;
      if(index==0) v.depth[p]=1;
      if(f.b.dep2[p]<=0.26f) continue;
      roi.push_back(p);
      if(index>0&&index<4) {
        double x=(j%t.mxc-cx)/4.,y=(j/t.mxc-cy)/5.;
        v.depth[p]=std::exp(-0.5*(x*x+y*y));
      }
      if(index>=6 && p==peak) v.depth[p]=1;
    }
    if(index==4) v.gamma=1;
    if(index==5) v.cf=1;
    require(!roi.empty() && (index==4||index==5||v.depth.at(peak)==1),"invalid probe");
  }
};

struct Loss {
  double hs2=0,hs=0,ds=0;
  double jhs2=0,jhs=0,jds=0;
  bool valid() const {
    return std::isfinite(hs2)&&std::isfinite(hs)&&std::isfinite(ds)&&
           std::isfinite(jhs2)&&std::isfinite(jhs)&&std::isfinite(jds);
  }
  void print() const {
    if(!valid()) { std::cout<<"null"; return; }
    std::cout<<"["<<hs2<<","<<hs<<","<<ds<<","<<jhs2<<","<<jhs<<","<<jds<<"]";
  }
};
template<class T> Loss observe(const Fixture& f,const Probe& probe,const State<T>& x,int only=-1) {
  auto& t=f.in.t;
  int ds=f.b.base.tgt[kM1TgtDSXS];
  Loss y;
  for(int p:probe.roi) {
    if(only>=0 && only!=p) continue;
    T h=roi_hs(t,&x.a[size_t(p)*t.nbins()]);
    double hv=value(h),hd=perturb(h);
    y.hs2+=hv*hv; y.hs+=hv; y.jhs2+=2*hv*hd; y.jhs+=hd;
    if(ds>=0) {
      T d=roi_dissurf(x.col[ds*t.mcgrd+p],false,0,0);
      y.ds+=value(d); y.jds+=perturb(d);
    }
  }
  return y;
}
inline void trace_json(const Trace& tr) {
  std::cout<<"{\"controls\":[";
  for(int j=0;j<Last;++j) {
    auto& x=tr.branch[j];
    std::cout<<(j?",":"")<<"["<<x.digest()<<","<<x.ones<<","<<x.count<<"]";
  }
  std::cout<<"],\"kink_start\":"<<JumpEnd+1<<",\"counters\":[";
  for(int j=0;j<kAdjCntCount;++j) std::cout<<(j?",":"")<<tr.counters[j];
  std::cout<<"]}";
}
} // namespace swg::adj
