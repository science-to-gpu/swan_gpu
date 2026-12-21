#include "tangent/trajectory.h"
namespace a=swg::adj;
int main(int argc,char** argv) try {
  a::require(argc==2,"capsule");
  a::Fixture f(argv[1]);
  a::Compare cmp;
  a::Trace tr;
  a::Direction v(f.b.t.npoint);
  a::Tables<float> tab(f.in,f.b,v,0,tr);
  a::Point<float> z(f.b);
  a::State<float> out(f.b);
  auto live=a::start<float>(f);
  uint64_t tampers=0;
  auto& t=f.b.t;
  int k=f.run(0,[&](int it,int s,const auto& pre,const auto& post) {
    auto mp=swg::m1pos_iter_params(f.b,it,0,true);
    out=pre;
    if(!s) a::reset_columns(f.in.t,f.b,live);
    for(int j=0;j<int(t.level_geom[s].size());++j) {
      a::adj_point_primal(f.b,tab,mp,s,j,it==1,pre,post,out,z,tr);
      ++cmp.visits;
    }
    cmp.compare(out.a,post.a,"AC2",it,s);
    cmp.compare(out.col,post.col,"cols",it,s);
    a::Trace chain;
    a::sweep(f,tab,live,z,it,s,chain);
    cmp.compare(live.a,post.a,"live AC2",it,s);
    cmp.compare(live.col,post.col,"live cols",it,s);
    a::require(chain.valid() && !cmp.mismatch,"replay mismatch");
    if(it==1 && !s) {
      for(auto* arr:{&out.a,&out.col}) {
        auto& ref=arr==&out.a?post.a:post.col;
        auto& q=(*arr)[arr->size()/2];
        q=std::nextafter(q,INFINITY);
        a::Compare negative;
        negative.compare(*arr,ref,"intentional tamper",it,s);
        tampers+=negative.mismatch==1;
      }
    }
  });
  a::require(k>=2 && tr.valid() && cmp.visits>0 && tampers==2,"R1 failure");
  std::cout<<"{\"build\":\""<<SWG_BUILD_ID<<"\",\"K\":"<<k<<",\"sweeps\":"<<k*4
     <<",\"prefixes\":[1,2,"<<k<<"],\"visits\":"<<cmp.visits<<",\"ncols\":"<<f.b.base.ncols_dev
     <<",\"W\":"<<t.max_sector_dirs<<",\"compared_per_path\":"<<cmp.compared/2
     <<",\"tables_checked\":"<<tab.checked<<",\"replay_mismatch\":"<<cmp.mismatch
     <<",\"tampers_rejected\":"<<tampers<<",\"trace\":";
  a::trace_json(tr);
  std::cout<<"}\n";
  return 0;
} catch(const std::exception& e){ std::cerr<<e.what()<<"\n"; return 2; }
