#include "stage_a/dot.h"
namespace a=swg::adj;
using namespace swg;

// Run one of eight independent pairs against the natural tape, including
// the prescribed-boundary block. Recheck a sweep and an iteration in isolation.
int main(int argc,char** argv) try {
  a::require(argc==3,"capsule pair");
  int id=std::stoi(argv[2]);
  a::require(id>=0&&id<8,"pair index");
  a::Fixture f(argv[1]);
  auto& b=f.b;
  auto& t=f.in.t;
  auto& mp=b.base;
  a::Trace tr;
  a::Probe probe(f,id<6?id:1);
  if(id==6) { probe.v=a::Direction(t.mcgrd); probe.v.alpha=1; }
  if(id==7) probe.v=a::Direction(t.mcgrd);
  a::Tables<float> tab(f.in,b,probe.v,0,tr);
  a::Tables<a::tan> dual(f.in,b,probe.v,1,tr);
  a::SweepBar rev(t,b,tab);
  std::vector<a::Reverse> dags;
  int64_t edges=0;
  for(int s=0;s<4;++s) { dags.emplace_back(b.t,s); edges+=dags.back().checked; }
  std::vector<a::State<float>> tape;
  tape.reserve(90);
  int K=f.run(0,[&](int,int s,auto& pre,auto& post){
    if(!s) tape.push_back(pre);
    tape.push_back(post);
  });
  a::require(K==15&&int(tape.size())==5*K&&t.icond!=4,"natural trajectory");
  auto x=a::start<a::tan>(f);
  a::Point<a::tan> slot(b);
  a::Noise noise{731u+uint32_t(id)};
  if(id==7) {
    for(int q:dags[0].boundary) if(b.dep2[q]>t.depmin)
      for(int j=0;j<t.nbins();++j) {
        auto& z=x.a[size_t(q)*t.nbins()+j];
        z.d=z.v*(1.+0.25*noise());
      }
  }
  auto start=x;
  a::Dot sweep,iter,full,mutant;
  a::Compare cmp;
  for(int k=1;k<=K;++k) {
    a::reset_columns(t,b,x);
    for(int s=0;s<4;++s) {
      a::sweep(f,dual,x,slot,k,s,tr);
      auto& expected=tape[5*(k-1)+s+1];
      cmp.compare(x.a,expected.a,"AC2",k,s);
      cmp.compare(x.col,expected.col,"COL",k,s);
      if(k!=1||(s!=0&&s!=3)) continue;
      a::State<double> seed(b);
      for(size_t j=0;j<x.a.size();++j) seed.a[j]=x.a[j].d;
      auto& dot=s?iter:sweep;
      dot.state(x,seed,true);
      a::TableBars tmp(b.t);
      for(int j=s;j>=0;--j) rev.run(dags[j],j,1,true,tape[j],tape[j+1],seed,tmp);
      a::reset_columns(t,b,seed);
      a::finish_tables(f.in,b,tmp);
      dot.state(start,seed,false); dot.tables(probe.v,tmp);
      dot.check(1.e-8);
    }
  }
  a::require(!cmp.mismatch&&tr.valid(),"tangent replay");
  a::State<double> seed(b);
  int ds=mp.tgt[kM1TgtDSXS];
  a::require(ds>=kNumCols,"DSXS missing");
  for(int p:probe.roi) {
    size_t off=size_t(p)*t.nbins();
    auto hs=a::roi_hs(t,&x.a[off]);
    size_t o=size_t(ds)*t.mcgrd+p;
    // Alternating HS, DSXS, mixed and Jv-aligned terminal seeds.
    double wh=id==2||id==6?0.:id==1?1.:id==3?noise():hs.d;
    double wd=id==1||id==7?0.:id==2?1.:id==6?x.col[o].d:0.1*noise();
    full.lhs(hs.d,wh); full.lhs(x.col[o].d,wd);
    a::seed_hs(t,&tape.back().a[off],wh,&seed.a[off],tr);
    seed.col[o]=wd;
  }
  auto bar=seed;
  a::TableBars v(b.t);
  auto back=[&](auto& state,auto& tables,bool scatter){
    for(int k=K;k>=1;--k) {
      for(int s=3;s>=0;--s) {
        int i=5*(k-1)+s;
        rev.run(dags[s],s,k,k==1,tape[i],tape[i+1],state,tables,scatter);
      }
      a::reset_columns(t,b,state);
    }
  };
  back(bar,v,false);
  auto omit=v;
  a::finish_tables(f.in,b,v);
  full.state(start,bar,false); full.tables(probe.v,v);
  full.check(1.e-8);
  a::require(full.scale()>0&&iter.scale()>0&&sweep.scale()>0,"zero pairing");
  a::finish_tables(f.in,b,omit,true);
  mutant.a=full.a; mutant.sa=full.sa;
  mutant.state(start,bar,false); mutant.tables(probe.v,omit);
  if(id==1) a::require(mutant.error()>1.e-8,"gx/gy mutant survived");
  a::TableBars scat(b.t);
  back(seed,scat,true);
  a::finish_tables(f.in,b,scat);
  a::Residual ac,col,dep,params;
  ac.vectors(bar.a,seed.a); col.vectors(bar.col,seed.col); dep.vectors(v.depth,scat.depth);
  params.pair(v.gamma,scat.gamma); params.pair(v.cf,scat.cf); params.pair(v.alpha,scat.alpha);
  double residual=std::max({ac.rel(),col.rel(),dep.rel(),params.rel()});
  a::require(tr.valid()&&rev.tr.valid()&&rev.boundary_edges&&rev.cold_positive,"reverse coverage");
  std::cout<<std::setprecision(17)<<"{\"build\":\""<<SWG_BUILD_ID<<"\",\"pair\":"<<id
    <<",\"K\":"<<K<<",\"edges_checked\":"<<edges<<",\"boundary_edges\":"<<rev.boundary_edges
    <<",\"positive_predictor_uses\":"<<rev.cold_positive<<",\"mismatch\":"<<cmp.mismatch
    <<",\"scatter_rel_inf\":"<<residual<<",\"scatter_fields\":["<<ac.rel()<<","<<col.rel()<<","
    <<dep.rel()<<","<<params.rel()<<"],\"sweep\":"; sweep.print();
  std::cout<<",\"iteration\":"; iter.print();
  std::cout<<",\"full\":"; full.print();
  std::cout<<",\"drop_xy\":"; mutant.print();
  std::cout<<"}\n";
  a::require(residual<=1.e-12,"scatter");
  return 0;
} catch(const std::exception& e){ std::cerr<<e.what()<<"\n"; return 2; }
