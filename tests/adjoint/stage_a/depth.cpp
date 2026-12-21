// Fixed-K depth VJP for the three S0 capsules. The full tape is a CPU
// verification convenience. GPU execution never allocates this trajectory.
#include "stage_a/dot.h"
namespace a=swg::adj;
using namespace swg;

int main(int argc,char** argv) try {
  a::require(argc==4,"capsule K (0 for natural) HS|HS2|DISSURF");
  a::Fixture f(argv[1]);
  auto& b=f.b;
  auto& t=f.in.t;
  int force=std::stoi(argv[2]);
  std::string qty=argv[3];
  int ds=b.base.tgt[kM1TgtDSXS];
  a::require(qty=="HS"||qty=="HS2"||(qty=="DISSURF"&&ds>=kNumCols),"loss");
  a::Trace tr;
  a::Probe probe(f,1);
  a::Tables<float> tab(f.in,b,probe.v,0,tr);
  a::SweepBar rev(t,b,tab);
  std::vector<a::Reverse> dags;
  for(int s=0;s<4;++s) dags.emplace_back(b.t,s);
  std::vector<a::State<float>> tape;
  tape.reserve(90);
  int K=f.run(force,[&](int k,int s,auto& pre,auto& post){
    a::require(k<=18,"S0 tape limit");
    if(!s) tape.push_back(pre);
    tape.push_back(post);
  });
  a::require(int(tape.size())==5*K&&t.icond!=4,"cold trajectory");
  a::TableBars v(b.t);
  a::State<double> bar(b);
  for(int p:probe.roi) {
    size_t off=size_t(p)*t.nbins();
    if(qty=="DISSURF") bar.col[ds*t.mcgrd+p]=1.;
    else {
      auto x=&tape.back().a[off];
      auto h=a::roi_hs(t,x);
      a::seed_hs(t,x,qty=="HS"?1.:2.*h,&bar.a[off],tr);
    }
  }
  std::cout<<std::setprecision(17)<<"{\"build\":\""<<SWG_BUILD_ID<<"\",\"K\":"<<K
    <<",\"qty\":\""<<qty<<"\",\"reverse_norm\":[";
  for(int k=K;k>=1;--k) {
    for(int s=3;s>=0;--s) {
      int id=5*(k-1)+s;
      rev.run(dags[s],s,k,k==1,tape[id],tape[id+1],bar,v);
    }
    a::reset_columns(t,b,bar);
    double mx=0;
    for(const auto* arr:{&bar.a,&bar.col}) for(double x:*arr) {
      a::require(std::isfinite(x),"nonfinite cotangent");
      mx=std::max(mx,std::abs(x));
    }
    std::cout<<(k==K?"":",")<<mx<<std::flush;
  }
  a::finish_tables(f.in,b,v);
  a::require(tr.valid()&&rev.tr.valid(),"gradient invalid");
  std::cout<<"],\"zero_hs\":"<<tr.counters[a::kAdjCntZeroInactive]<<",\"gamma\":"<<v.gamma
           <<",\"cf\":"<<v.cf<<",\"depth\":[";
  for(int p=0;p<t.mcgrd;++p) {
    a::require(std::isfinite(v.depth[p]),"nonfinite depth");
    std::cout<<(p?",":"")<<v.depth[p];
  }
  std::cout<<"],\"directions\":[";
  for(int i=0;i<14;++i) {
    a::Probe d(f,i);
    a::Dot dot;
    dot.tables(d.v,v);
    std::cout<<(i?",":"")<<"["<<dot.b<<","<<dot.sb<<"]";
  }
  std::cout<<"]}\n";
  return 0;
} catch(const std::exception& e){ std::cerr<<e.what()<<"\n"; return 2; }
