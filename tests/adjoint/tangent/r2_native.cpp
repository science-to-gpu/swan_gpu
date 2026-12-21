// Unmodified strict native M1PosSolver at forced K. A separate observer
// build repeats each solve and must reproduce every terminal state bit.
#include "energy.h"
#ifdef SWG_ADJ_OBSERVER
#include "ordered.h"
#endif
namespace a=swg::adj;
using namespace swg;

int main(int argc,char** argv) try {
  a::require(argc>=3&&std::getenv("SWG_GPU_LOCK_HELD"),"use gpu_run: capsule K vectors...");
  a::Fixture f(argv[1]);
  int K=std::stoi(argv[2]);
  auto& t=f.in.t; auto& b=f.b; auto& err=f.err;
  a::Probe probe(f,1);
  a::Energy energy(t);
  int bot,dp3;
  float w;
  a::require(f.cap.get_f32("WLEV",&w)&&f.cap.get_i32("JBOTLV",&bot)&&f.cap.get_i32("JDP3",&dp3),"depth ids");
  auto dep=b.dep2;
  auto orig=t.compda;
  std::vector<float> col(orig,orig+size_t(t.mcgrd)*t.mcmvar);
  t.compda=col.data();
#ifdef SWG_ADJ_OBSERVER
  a::Observer observer(f,K);
#endif
  std::cout<<std::setprecision(17);
  auto run=[&](int index,double h) {
    for(int p=1;p<t.mcgrd;++p) {
      float d=float(double(dep[p])+h*probe.v.depth[p]);
      a::require((dep[p]>t.depmin)==(d>t.depmin),"wet mask flip");
      if(d==dep[p]) continue;
      col[(bot-1)*t.mcgrd+p]=d-w;
      for(int j:{t.jdp1,t.jdp2,dp3}) col[(j-1)*t.mcgrd+p]=d;
    }
    f.rebuild();
    auto ex=make_m1pos_exec("cuda",b.mode,false,&err);
    a::require(ex&&std::string(ex->name())=="cuda","native GPU required");
    TExecSpec spec{};
    spec.tab=&b.t; spec.ncase=1; spec.spcsig=t.spcsig;
    spec.executor="queue"; spec.mapping="cta"; spec.budget_bytes=f.budget();
#ifdef SWG_ADJ_OBSERVER
    observer.reset();
    spec.force_global_fallback=true;
#endif
    a::require(ex->create_m1pos(spec,b,{},&err),err);
    M1PosSolveConfig cfg; cfg.force_iterations=K;
    M1PosSolver solver(f.in,b,ex.get(),cfg);
    auto x=a::start<float>(f);
    a::require(ex->upload_state(0,x.a.data(),nullptr,&err)&&ex->upload_m1cols(0,x.col.data(),&err)
          &&ex->reset_counters(&err)&&solver.begin(&err),err);
    for(int k=0;k<K;++k) {
      a::require(solver.begin_iteration(&err),err);
      for(int s=0;s<4;++s) a::require(solver.sweep(s,&err),err);
      a::require(solver.end_iteration(&err),err);
    }
    a::require(solver.all_finished()&&solver.finish(&err)&&!solver.case_failed(0)&&solver.iteration()==K,err);
    unsigned long long cnt[kM1NumCounters]={};
    a::require(ex->m1_counters(0,cnt,&err)&&!cnt[kTCntPivotGuard]&&!cnt[kM1CntNonFinite],"invalid solve");
    a::require(ex->download_state(0,x.a.data(),nullptr,nullptr,&err)&&ex->download_m1cols(0,x.col.data(),&err),err);
    auto y=energy.loss(t,probe.roi,x);
    x.a.insert(x.a.end(),x.col.begin(),x.col.end());
    for(float v:x.a) a::require(std::isfinite(v),"nonfinite state");
    std::cout<<"{\"build\":\""<<SWG_BUILD_ID<<"\",\"backend\":\""<<ex->name()<<"\",\"K\":"<<K
             <<",\"state\":"<<a::signature(x.a)<<",\"theta\":"<<a::signature(b.dep2)
             <<",\"vector\":"<<a::signature(probe.v.depth)<<",\"index\":"<<index<<",\"h\":"<<h
             <<",\"loss\":["<<y[0]<<","<<y[1]<<"],\"radius\":["<<y[2]<<","<<y[3]<<"],\"active\":["
             <<cnt[kM1CntLimitUp]<<","<<cnt[kM1CntLimitDown]<<","<<cnt[kM1CntSnl2Tasks]<<","
             <<cnt[kM1CntTriadActive]<<","<<cnt[kM1CntSurfBbGe1]<<","<<cnt[kTCntPivotGuard]<<"]";
#ifdef SWG_ADJ_OBSERVER
    observer.compare(f,cnt);
#endif
    std::cout<<"}\n"<<std::flush;
    std::copy_n(orig,col.size(),col.data());
  };
  run(0,0.);
  for(int i=3;i<argc;++i) {
    std::ifstream in(argv[i],std::ios::binary);
    auto& v=probe.v.depth;
    in.read(reinterpret_cast<char*>(v.data()),sizeof(double)*v.size());
    a::require(in&&in.peek()==EOF,"direction shape");
    for(size_t j=0;j<v.size();++j)
      a::require(std::isfinite(v[j])&&std::abs(v[j])<=1&&(v[j]==0||(j>0&&dep[j]>.26f)),"direction");
    for(int e=3;e<=16;++e) for(int sign:{1,-1}) run(i-2,std::ldexp(double(sign),-e));
  }
  return 0;
} catch(const std::exception& e){ std::cerr<<e.what()<<"\n"; return 2; }
