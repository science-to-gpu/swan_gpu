// Fixed-K RN32 FD on a fresh, unmodified M1PosSolver for every endpoint.
// Counter disagreements veto jumps. Agreement alone never grants eligibility.
#include "trajectory.h"
#include <array>
namespace a=swg::adj;
using namespace swg;

struct Input {
  std::vector<float> col;
  double origin,actual;
  Input(a::Fixture& f,const a::Probe& p,int index,double h) {
    auto& t=f.in.t;
    float w;
    int bot,dp3;
    a::require(f.cap.get_f32("WLEV",&w)&&f.cap.get_i32("JBOTLV",&bot)&&f.cap.get_i32("JDP3",&dp3),"depth ids");
    col.assign(t.compda,t.compda+size_t(t.mcgrd)*t.mcmvar);
    auto at=[&](int j,int i)->float& {return col.at((j-1)*t.mcgrd+i);};
    origin=index==0?w:index==4?f.in.psurf[1]:index==5?f.in.pbot[2]:at(bot,p.peak);
    actual=float(origin+h);
    if(index==4) f.in.psurf[1]=float(actual);
    else if(index==5) f.in.pbot[2]=float(actual);
    else {
      if(!index) w=float(actual);
      for(int i=1;i<t.mcgrd;++i) {
        auto& b=at(bot,i);
        if(index) b=float(double(b)+p.v.depth[i]*h);
        for(int j:{t.jdp1,t.jdp2,dp3}) at(j,i)=b+w;
      }
    }
    t.compda=col.data();
    f.rebuild();
  }
};

static double ulp(float x) { x=std::fabs(x); return double(std::nextafter(x,INFINITY))-x; }
void endpoint(const char* path,int K,int index,double h,bool gpu,const char* vector=nullptr) {
  a::Fixture f(path);
  a::Probe p(f,index);
  if(vector) p.load(vector);
  Input input(f,p,index,h);
  auto& b=f.b;
  auto& t=f.in.t;
  auto& err=f.err;
  a::Trace tr;
  a::Tables<float> tables(f.in,b,p.v,0,tr);
  a::require(tr.valid(),"perturbed table mismatch");
  std::cout<<"{\"build\":\""<<SWG_BUILD_ID<<"\",\"dir\":"<<index<<",\"h\":"<<h
           <<",\"theta\":"<<input.actual<<",\"K\":"<<K;
  if(!gpu) {
    auto x=a::start<float>(f);
    a::Point<float> z(b);
    for(int k=1;k<=K;++k) {
      a::reset_columns(t,b,x);
      for(int s=0;s<4;++s) a::sweep(f,tables,x,z,k,s,tr);
    }
    a::require(tr.valid(),"trace invalid");
    std::cout<<",\"loss\":"; a::observe(f,p,x).print();
    std::cout<<",\"trace\":"; a::trace_json(tr);
    std::cout<<"}\n"<<std::flush;
    return;
  }
  auto ex=make_m1pos_exec("cuda",b.mode,false,&err);
  a::require(bool(ex),err);
  TExecSpec spec{};
  spec.tab=&b.t; spec.ncase=1; spec.spcsig=t.spcsig;
  spec.executor="queue"; spec.mapping="cta"; spec.budget_bytes=f.budget();
  a::require(ex->create_m1pos(spec,b,{},&err),err);
  M1PosSolveConfig cfg; cfg.force_iterations=K;
  M1PosSolver solver(f.in,b,ex.get(),cfg);
  auto x=a::start<float>(f);
  a::require(ex->upload_state(0,x.a.data(),nullptr,&err)&&ex->upload_m1cols(0,x.col.data(),&err)
          &&ex->reset_counters(&err)&&solver.begin(&err),err);
  std::cout<<",\"backend\":\""<<ex->name()<<"\",\"tables\":";
  a::trace_json(tr);
  std::cout<<",\"history\":[";
  for(int k=0;k<K;++k) {
    a::require(solver.begin_iteration(&err),err);
    for(int s=0;s<4;++s) a::require(solver.sweep(s,&err),err);
    a::require(solver.end_iteration(&err),err);
    unsigned long long c[kM1NumCounters]={};
    a::require(ex->m1_counters(0,c,&err),err);
    std::cout<<(k?",":"")<<"["<<int(solver.log(0).back().stop);
    for(int j:{int(kTCntDryZeroed),int(kTCntNoUpwind),int(kTCntNoBins),int(kTCntPivotGuard),
       int(kM1CntSurfBbGe1),int(kM1CntSurfNone),int(kM1CntTriadActive),int(kM1CntSnl2Tasks),
       int(kM1CntLimitUp),int(kM1CntLimitDown),int(kTCntNegBins),int(kM1CntEmaxRescale),
       int(kM1CntSnl2Floor),int(kM1CntWindp3Clamp)}) std::cout<<","<<c[j];
    std::cout<<"]";
  }
  a::require(solver.all_finished() && solver.finish(&err) && !solver.case_failed(0),err);
  a::require(ex->download_state(0,x.a.data(),nullptr,nullptr,&err)&&ex->download_m1cols(0,x.col.data(),&err),err);
  auto y=a::observe(f,p,x);
  a::require(y.valid(),"nonfinite loss");
  std::cout<<"],\"loss\":"; y.print();
  double u2=0,uh=0,ud=0;
  int ds=b.base.tgt[kM1TgtDSXS];
  for(int j:p.roi) {
    a::require(b.dep2[j]>t.depmin,"dry ROI");
    float hs=a::roi_hs(t,&x.a[size_t(j)*t.nbins()]);
    u2+=2.*hs*ulp(hs); uh+=ulp(hs);
    if(ds>=0) ud+=ulp(x.col[ds*t.mcgrd+j]);
  }
  std::cout<<",\"ulp\":["<<u2<<","<<uh<<","<<ud<<"]}\n"<<std::flush;
}

int main(int argc,char** argv) try {
  a::require(argc==7||argc==8,"capsule K index first_exp last_exp cuda|trace or h file single");
  int K=std::stoi(argv[2]),index=std::stoi(argv[3]);
  bool gpu=std::string(argv[6])=="cuda";
  a::require(!gpu || std::getenv("SWG_GPU_LOCK_HELD"),"GPU lock required");
  std::cout<<std::setprecision(17);
  if(std::string(argv[6])=="single") {
    endpoint(argv[1],K,index,std::stod(argv[4]),false,argc==8?argv[7]:nullptr);
    return 0;
  }
  a::require(gpu||std::string(argv[6])=="trace","unknown mode");
  for(int i=std::stoi(argv[4]);i<=std::stoi(argv[5]);++i) {
    if(!i) endpoint(argv[1],K,index,0,gpu);
    else for(int s:{1,-1}) endpoint(argv[1],K,index,std::ldexp(double(s),-i),gpu);
  }
  return 0;
} catch(const std::exception& e){ std::cerr<<e.what()<<"\n"; return 2; }
