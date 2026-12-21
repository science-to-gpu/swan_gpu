// CPU mixed-precision witness, independent sweep storage and serial traversal.
// Compare every prescribed boundary cotangent to the production CUDA DSO.
// The separate FP64 CPU implementation checks the derivative independently.
#include "adjoint/driver/model.h"
#include "adjoint/resident/epoch.h"
#include "core/lane.h"
#include <iostream>

namespace swg::adj::gpu {
using BlockLane=SerialLane;
using std::isfinite;
using std::max;
using std::min;
using std::sqrt;
using std::signbit;
struct Index { unsigned x,y; };
static Index blockIdx{}, threadIdx{}, blockDim{1,1}, gridDim{1,1};
inline void atomicAdd(unsigned long long* p,unsigned long long n) { *p+=n; }
inline void atomicMax(unsigned* p,unsigned n) { *p=max(*p,n); }
inline unsigned __float_as_uint(float f) { unsigned i; std::memcpy(&i,&f,sizeof(i)); return i; }
}
#include "adjoint/cuda/visit.cuh"
#include "adjoint/cuda/terminal.cuh"

using namespace swg;
using namespace swg::adj;
using namespace swg::adj::gpu;

void compare_seeds(const driver::Deck& deck,Quantity q,const std::vector<State<real>>& states) {
  auto& m=*deck.base;
  auto& t=m.t;
  int n=t.mcgrd,nb=t.nbins(),nm=n*t.msc;
  int na=n*nb,nc=n*m.b.base.ncols_dev;
  // Same typed scratch layout as the device, with host addresses.
  std::vector<char> storage(32u<<20);
  Layout l(storage.data(),storage.size());
  Data a{};
  epoch(l,a,m);
  a.convention=deck.convention;
  a.steps=int(states.size())-1;
  Counts counts{};
  a.counts=&counts;
  auto z=l.scratch(m.b);
  auto& v=a.bars;
  v.x={l.take<real>(na),l.take<real>(nc)};
  v.R=l.take<real>(nm*a.W);
  v.P=l.take<real>(nm*a.W);
  v.guards=l.take<int>(nm);
  for(auto p:{&v.k,&v.cg,&v.s2,&v.facb,&v.gx,&v.gy}) *p=l.take<Acc>(nm);
  v.param=l.take<Param>(n);
  std::vector<Seed> seeds;
  std::vector<int> offsets(n+1);
  for(int p=0;p<n;++p) {
    if(std::find(deck.roi.begin(),deck.roi.end(),p)!=deck.roi.end()) {
      real factor;
      int col=node_column(m.b,q,factor,deck.convention);
      seeds.push_back({{q,p},1.f,factor,col,int(seeds.size()),0});
    }
    offsets[p+1]=int(seeds.size());
  }
  require(seeds.size()==deck.roi.size(),"ROI");
  a.seeds=seeds.data(); a.offsets=offsets.data(); a.output=l.take<real>(seeds.size());
  auto state=[&](int i){return Epoch{states[i].a.data(),states[i].col.data()};};
  for(int p=0;p<n;++p) {
    blockIdx.x=p;
    terminal<false>(&a,state(a.steps),na,nc,{});
  }
  for(int i=a.steps-1;i>=0;--i) {
    auto post=state(i+1);
    int s=i%4;
    auto& graph=a.graph[s];
    bool cold=m.cold(i/4+1);
    auto& mp=i<4?a.first:a.next;
    for(int j=int(m.b.t.level_geom[s].size())-1;j>=0;--j) {
      auto& g=graph.geom[j];
      auto& st=graph.state[j];
      int p=g.k[0]-1;
      for(int f=0;f<t.msc;++f) gather(a,graph,post,p,f,cold,false);
      require(!(st.flags&kTDry),"expected wet coastal fixture");
      if(st.flags&(kTNoUpwind|kTNoBins)) continue;
      replay<true>(a,z,mp,g,st,s,cold,state(i),post);
      for(int k=0;k<nb;++k)
        verify(counts,output(a,z,mp,p,k/t.mdc,k%t.mdc,st.idcmin,st.idcmax),post.a[p*nb+k]);
      reverse(a,z,mp,graph,g,st,s,cold,post);
    }
    for(int p:m.dag[s].boundary)
      for(int f=0;f<t.msc;++f) gather(a,graph,post,p,f,cold,true);
    if(!s) for(int j=0;j<nc;++j) if((a.zero>>(j/n))&1u) v.x.col[j]=0;
  }
  require(!counts.diff&&!counts.invalid&&!counts.pivot&&!counts.nondiff&&counts.edges,"mixed replay");
  for(int p:m.boundary)
    std::cout.write(reinterpret_cast<const char*>(v.x.a+p*nb),nb*sizeof(real));
}

int main(int argc,char** argv) try {
  require(argc==2,"capsule");
  driver::Config cfg{};
  cfg.capsule_path=argv[1];
  cfg.batch_size=cfg.n_groups=1;
  cfg.iwind=cfg.iquad=-1;
  cfg.obs_mask=SWG_ADJ_OBS_HS|SWG_ADJ_OBS_DIR|SWG_ADJ_OBS_DSPR|SWG_ADJ_OBS_DISSURF;
  cfg.param_mask=SWG_ADJ_PARAM_BC_SPEC;
  int roi[]={24,33,42};
  cfg.roi_nodes=roi; cfg.n_roi=3;
  driver::Deck deck(cfg);
  auto& m=*deck.base;
  require(m.t.mxc==9&&m.t.myc==7&&m.t.itermx==4&&m.t.icond==0,"fixture");
  std::vector<State<real>> states{m.start<real>()};
  Point<real> slot(m.b);
  Trace trace;
  for(int i=0;i<4*m.t.itermx;++i) {
    states.push_back(states.back());
    if(!(i%4)) cpu::project(m.t,m.b,states.back());
    m.sweep(i,states.back(),slot,m.a,trace);
  }
  for(auto q:{Quantity::HS,Quantity::DIR,Quantity::DSPR,Quantity::DISSURF})
    compare_seeds(deck,q,states);
  return std::cout?0:1;
} catch(const std::exception& e) { std::cerr<<e.what()<<"\n"; return 2; }
