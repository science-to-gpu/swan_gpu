#pragma once
#include "adjoint/point/stage_a/visit.h"

namespace swg::adj {
struct SweepBar {
  const M1PosTables& b;
  const TInput& in;
  const Tables<float>& a;
  Visit slot;
  State<float> scratch;
  std::vector<double> R,P;
  Trace tr;
  uint64_t visits=0,boundary_edges=0,cold_positive=0;
  explicit SweepBar(const TInput& input,const M1PosTables& tables,const Tables<float>& primals,
                    Linearization linear={})
    : b(tables),in(input),a(primals),slot(b),scratch(b),
      R(size_t(b.t.npoint)*b.t.msc*b.t.max_sector_dirs),P(R.size()) {
    linear.check(input.iquad,input.iwind);
    tr.linear=linear;
    require(!input.nstatc&&!input.kspher&&!input.icur&&!input.dyndep&&input.propsc<=2,
            "outside stationary Cartesian sweep");
  }
  void run(const Reverse& dag,int s,int k,bool cold,const State<float>& pre,
           const State<float>& post,State<double>& bar,TableBars& v,bool scatter=false) {
    auto& t=b.t;
    auto mp=m1pos_iter_params(b,k,0,true);
    int D=t.mdc,m=t.msc,W=t.max_sector_dirs,nb=D*m;
    if(cold) std::fill(P.begin(),P.end(),0.);
    auto edge=[&](int q,int task,int role) {
      auto& g=t.level_geom[s][task];
      auto& st=t.level_state[s][task];
      int p=g.k[0]-1;
      bool sord=st.flags&kTSordup;
      for(int i=0;i<m;++i) for(int r=0;r<=st.idcmax-st.idcmin;++r) {
        int d=dir(st.idcmin,r,D);
        size_t msg=(size_t(p)*m+i)*W+r,off=size_t(q)*nb+i*D+d;
        pull_edge(g,sord,role%2,role>=2,a.cg[q*m+i],a.cg[p*m+i],t.ecos[d],t.esin[d],
                  post.a[off],R[msg],cold?P[msg]:0.,bar.a[off],v.cg[q*m+i]);
        if(cold&&P[msg]&&role<2) ++cold_positive;
      }
    };
    auto gather=[&](int q,bool boundary) {
      for(int h=0;h<4;++h) {
        int j=dag.children[q].task[h];
        if(j>=0) { edge(q,j,h); boundary_edges+=boundary; }
      }
    };
    for(int j:scatter?dag.serial:dag.order) {
      auto& g=t.level_geom[s][j];
      int p=g.k[0]-1;
      if(!scatter) gather(p,false);
      adj_point_primal(b,a,mp,s,j,cold,pre,post,scratch,slot.z,tr);
      // ADR-0009 G1. Refuse stale checkpoint payloads before using
      // any of the reconstructed operands for the transpose.
      size_t own=size_t(p)*nb;
      if(std::memcmp(scratch.a.data()+own,post.a.data()+own,nb*sizeof(float)))
        ++tr.counters[kAdjCntReplayMismatch];
      for(int c=0;c<mp.ncols_dev;++c) {
        size_t o=size_t(c)*t.npoint+p;
        if(std::memcmp(&scratch.col[o],&post.col[o],sizeof(float)))
          ++tr.counters[kAdjCntReplayMismatch];
      }
      size_t off=size_t(p)*m*W;
      slot.reverse(b,a,mp,in.sweep[s],s,j,cold,post,bar,v,R.data()+off,cold?P.data()+off:nullptr,tr,scatter);
      ++visits;
      auto flags=t.level_state[s][j].flags;
      if(scatter && !(flags&(kTDry|kTNoUpwind|kTNoBins))) {
        for(int h=0;h<((flags&kTSordup)?4:2);++h) {
          int q=g.k[h<2?h+1:h+3]-1;
          if(q>0) { edge(q,j,h); boundary_edges+=dag.owner[q]<0; }
        }
      }
    }
#ifdef SWG_ADJ_GATE
    if(tr.linear.fault!=Linearization::NoBoundary)
#endif
    if(!scatter) for(int p:dag.boundary) gather(p,true);
    require(tr.valid(),"guard or replay failure");
  }
};
} // namespace swg::adj
