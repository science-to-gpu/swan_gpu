#include "trajectory.h"
namespace a=swg::adj;
template<class T> void run(a::Fixture& f,int K,int index,double h,const char* direction) {
  a::Probe probe(f,index);
  if(direction) probe.load(direction);
  a::Trace trace;
#ifdef SWG_ADJ_GATE
  // Mathematical G3a only. Never an admitted derivative on the wind decks.
  trace.linear.oracle_audit=true;
#endif
  a::Tables<T> tab(f.in,f.b,probe.v,h,trace);
  a::Point<T> slot(f.b);
  auto x=a::start<T>(f);
  std::cout<<std::setprecision(17)<<"{\"build\":\""<<SWG_BUILD_ID<<"\",\"K\":"<<K
    <<",\"direction\":"<<index<<",\"h\":"<<h<<",\"peak\":"<<probe.peak<<",\"growth\":[";
  a::Loss local;
  for(int k=1;k<=K;++k) {
    a::reset_columns(f.in.t,f.b,x);
    if(k==2) {
      // Local derivative at fixed incoming state, including all table paths.
      auto pre=x;
      auto mp=swg::m1pos_iter_params(f.b,k,0,true);
      auto& geom=f.b.t.level_geom[0];
      int j=0;
      a::Trace loc; loc.linear=trace.linear;
      while(j<int(geom.size()) && geom[j].k[0]!=probe.peak+1) {
        a::adj_point_primal(f.b,tab,mp,0,j,false,pre,pre,pre,slot,loc);
        ++j;
      }
      for(auto& q:pre.a) q=T(a::value(q));
      for(auto& q:pre.col) q=T(a::value(q));
      if(j<int(geom.size())) {
        a::adj_point_primal(f.b,tab,mp,0,j,false,pre,pre,pre,slot,loc);
        local=a::observe(f,probe,pre,probe.peak);
      }
    }
    for(int s=0;s<4;++s) a::sweep(f,tab,x,slot,k,s,trace);
    double norm=0;
    for(const auto* arr:{&x.a,&x.col}) for(auto q:*arr) {
      double d=std::fabs(a::perturb(q));
      if(!std::isfinite(d)||!std::isfinite(a::value(q))) { norm=INFINITY; break; }
      norm=std::max(norm,d);
    }
    std::cout<<(k==1?"":",");
    if(std::isfinite(norm)) std::cout<<norm/std::abs(h);
    else std::cout<<"null";
    std::cout<<std::flush;
  }
  std::cout<<"],\"local\":"; local.print();
  std::cout<<",\"loss\":"; a::observe(f,probe,x).print();
  std::cout<<",\"trace\":"; a::trace_json(trace);
  std::cout<<"}\n";
}
int main(int argc,char** argv) try {
  a::require(argc==5||argc==6,"capsule K direction tan|signed_h [compressed_vector]");
  a::Fixture f(argv[1]);
  int K=std::stoi(argv[2]),index=std::stoi(argv[3]);
  if(std::string(argv[4])=="tan") run<a::tan>(f,K,index,1.,argc==6?argv[5]:nullptr);
  else run<a::anc>(f,K,index,std::stod(argv[4]),argc==6?argv[5]:nullptr);
  return 0;
} catch(const std::exception& e){ std::cerr<<e.what()<<"\n"; return 2; }
