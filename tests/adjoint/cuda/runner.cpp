#include "adjoint/resident/engine.h"
#include "stage_b/common.h"
#include <random>
#include <chrono>
#include <cuda_runtime_api.h>

// The runners link both the native and S2 archives with --wrap.
// Count every explicit allocation/free from plan completion through
// all repetitions, including any made between sweeps.
static uint64_t calls;
extern "C" cudaError_t __real_cudaMalloc(void**,size_t);
extern "C" cudaError_t __real_cudaFree(void*);
extern "C" cudaError_t __wrap_cudaMalloc(void** ptr,size_t bytes) {
  ++calls;
  return __real_cudaMalloc(ptr,bytes);
}
extern "C" cudaError_t __wrap_cudaFree(void* ptr) {
  ++calls;
  return __real_cudaFree(ptr);
}
#include <iomanip>

using namespace swg::adj;
using namespace swg::adj::test;
using Real=swg::real;
namespace dev=swg::adj::gpu;

namespace {
template<class T> void compare(const std::vector<T>& x,const std::vector<T>& y,const char* label) {
  require(equal_bits(x,y),std::string(label)+" bit diff");
}
template<class T> std::vector<T> load(std::ifstream& in) {
  uint64_t bytes=0;
  require(bool(in.read(reinterpret_cast<char*>(&bytes),8))&&bytes%sizeof(T)==0&&bytes<(1ull<<32),"bad reference");
  std::vector<T> x(bytes/sizeof(T));
  if(bytes) require(bool(in.read(reinterpret_cast<char*>(x.data()),bytes)),"short reference");
  return x;
}
struct Quality {
  double dot=0,l2=0,cosine=1;
  int families=0;
  void block(const Vector& g,const Vector& ref,double scale,const char* name,double limit=.002) {
    require(g.size()==ref.size(),"gradient shape");
    double xx=0,yy=0,xy=0,dd=0;
    for(size_t j=0;j<g.size();++j) {
      double x=g[j]/scale,y=ref[j];
      require(std::isfinite(x)&&std::isfinite(y),"nonfinite gradient");
      xx+=x*x; yy+=y*y; xy+=x*y; dd+=(x-y)*(x-y);
    }
    if(!yy&&!xx) return;
    require(xx>0&&yy>0,std::string(name)+" inactive gradient");
    double rel=std::sqrt(dd/yy),cos=xy/std::sqrt(xx*yy);
    std::mt19937 rng(4711);
    double error=0;
    for(int k=0;k<8;++k) {
      Dot p;
      for(size_t j=0;j<g.size();++j) {
        double v=k?(rng()&1?1.:-1.):ref[j];
        p.lhs(v,ref[j]); p.rhs(v,g[j]/scale);
      }
      require(std::isfinite(p.error())&&(k||p.live()),"invalid dot");
      error=std::max(error,p.error());
    }
    std::cerr<<name<<" rel="<<rel<<" cosine="<<cos<<" dot="<<error<<"\n";
    require(rel<=limit&&cos>=.999&&error<=.001,"mixed gradient");
    dot=std::max(dot,error); l2=std::max(l2,rel); cosine=std::min(cosine,cos); ++families;
  }
  void score(const dev::Result& out,const std::string& path,int c) {
    std::ifstream in(path,std::ios::binary);
    auto& x=out.gradients.at(c);
    compare(out.outputs.at(c),load<Real>(in),"ROI");
    auto scalars=load<double>(in);
    auto depth=load<double>(in),wind=load<double>(in),wy=load<double>(in),cf=load<double>(in);
    auto bc=load<double>(in),hot=load<double>(in);
    require(scalars.size()==4&&in.peek()==EOF,"reference trailing bytes");
    double scale=std::ldexp(1.,c%4);
    block(x.depth,depth,scale,"depth");
    block({x.wlev},{scalars[1]},scale,"wlev");
    Vector w=x.wind_x,f=x.friction;
    w.insert(w.end(),x.wind_y.begin(),x.wind_y.end());
    wind.insert(wind.end(),wy.begin(),wy.end());
    f.push_back(x.cf); cf.push_back(scalars[0]);
    block(w,wind,scale,"wind",.003);
    block(f,cf,scale,"cf",.003);
    block(x.bc_spec,bc,scale,"bc_spec");
    block(x.initial_ac2,hot,scale,"initial_ac2");
    block({x.alpha,x.gamma},{scalars[2],scalars[3]},scale,"psurf");
  }
};
void good(const dev::Result& r) {
  auto& v=r.metrics;
  std::cerr<<"status="<<int(r.status)<<" "<<r.reason<<" fwd="<<v.forward_ms<<" bwd="<<v.backward_ms
           <<" plan="<<v.plan<<" recomputed="<<v.recomputed<<"\n";
  for(auto& c:v.counts)
    std::cerr<<"replay="<<c.diff<<" invalid="<<c.invalid<<" nondiff="<<c.nondiff<<" pivot="<<c.pivot
             <<" nonfinite="<<c.nonfinite<<" shifted="<<c.shifted<<" edges="<<c.edges<<"\n";
  require(r.status==SWG_ADJ_OK,"device failure");
}
void bytes(const dev::Result& r,const std::string& path,bool write) {
  std::ofstream out;
  std::ifstream in;
  if(write) out.open(path,std::ios::binary); else in.open(path,std::ios::binary);
  auto field=[&](auto& v) {
    using T=typename std::decay_t<decltype(v)>::value_type;
    if(write) {
      uint64_t n=v.size()*sizeof(T);
      out.write(reinterpret_cast<const char*>(&n),8);
      if(n) out.write(reinterpret_cast<const char*>(v.data()),n);
    } else compare(v,load<T>(in),"determinism");
  };
  for(size_t i=0;i<r.outputs.size();++i) {
    auto& x=r.gradients[i];
    Vector scalars{x.cf,x.wlev,x.alpha,x.gamma};
    field(r.outputs[i]); field(scalars); field(x.depth); field(x.wind_x); field(x.wind_y);
    field(x.friction); field(x.bc_spec); field(x.initial_ac2);
  }
  for(auto& d:r.depth) field(d);
  if(write) { out.close(); require(bool(out),"write result"); }
  else require(in.peek()==EOF,"trailing result");
}
Real as_float(unsigned u) { Real v; std::memcpy(&v,&u,4); return v; }
} // namespace

int main(int argc,char** argv) try {
  require(argc==10&&std::getenv("SWG_GPU_LOCK_HELD"),"use gpu_run: prefix mode K B G tape repeats perms action");
  auto startup=std::chrono::steady_clock::now();
  std::string prefix=argv[1],tape=argv[6],action=argv[9];
  Fixture f((prefix+".0001.swgc").c_str());
  swg::M1PosRebindTemplate topology;
  if(std::stoi(argv[5])>1)
    require(swg::m1pos_rebind_template_build(f.in,&f.b,&topology,&f.err),f.err);
  Model m(f.in,f.b);
  int K=std::stoi(argv[3]),B=std::stoi(argv[4]),G=std::stoi(argv[5]);
  int reps=std::stoi(argv[7]),perms=std::stoi(argv[8]);
  dev::Options opt{};
  opt.K=K; opt.mode=parse_mode(argv[2]); opt.groups=G;
  if(action=="natural") opt.K=0;
  if(tape=="full") opt.tape=dev::Tape::Full;
  else if(tape=="spill") opt.tape=dev::Tape::Pinned;
  else opt.starts=std::stoi(tape);
  Linearization lin; lin.mode=opt.mode;
  Request req{m,{},opt.K,0,lin};
  if(m.t.mxc==9) {
    for(int q=0;q<10;++q) {
      if(q==int(Q::DISSURF)&&!m.b.base.ladds) continue;
      req.loss.push_back({target(m,Q(q)),.1*(q+1)});
    }
  } else {
    Probe points(f,1);
    for(int p:points.roi) req.loss.push_back({{Q::HS,p},1.});
  }
  std::cout<<std::setprecision(17);
  std::cerr<<std::setprecision(9);
  if(action=="singular") {
    require(K==2,"WESTH fixture K");
    req.loss={ {target(m,Q::HS),1.}, {{Q::AC2,point(m,0,0),12},1.} };
  }
  if(action=="argmax") {
    for(auto q:{Q::RTP,Q::PDIR,Q::TPS}) {
      req.loss[0].at.q=q;
      auto r=dev::Engine({req},opt).run();
      require(r.status==SWG_ADJ_E_NONDIFF&&r.gradients.empty()&&r.outputs.empty(),"argmax leaked");
    }
    std::cout<<"{\"build\":\""<<SWG_BUILD_ID<<"\",\"argmax_refused\":3}\n";
    return 0;
  }
  std::vector<Request> batch;
  for(int j=0;j<B;++j) {
    batch.push_back(req);
    for(auto& u:batch.back().loss) u.weight*=std::ldexp(1.,j%4);
  }
  dev::Engine engine(batch,opt);
  if(action=="unstable"||action=="singular") {
    auto r=engine.run();
    require(r.status==(action=="unstable"?SWG_ADJ_E_UNSTABLE:SWG_ADJ_E_NONDIFF)&&
            r.gradients.empty()&&r.outputs.empty()&&r.depth.empty(),"refusal failed");
    std::cout<<"{\"build\":\""<<SWG_BUILD_ID<<"\",\"refusal\":\""<<action<<"\"}\n";
    return 0;
  }
#ifdef SWG_ADJ_TEST
  if(action=="guard") {
    require(engine.guard_tripped(),"unflagged nonfinite w");
    std::cout<<"{\"build\":\""<<SWG_BUILD_ID<<"\",\"device_guard\":1}\n"; return 0;
  }
#endif
  require(calls>0,"allocator probe disconnected");
  uint64_t planned=calls;
  bool timing=action=="speed";
  auto init=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-startup).count();
  auto native=engine.run(true); good(native);
  auto start=engine.download(0);
  auto result=engine.run(); good(result);
  auto& stats=result.metrics;
  size_t compared=0;
  double ratio=0;
  Quality score;
  bool partial=action=="short"||action=="short_compare";
  require(stats.stops==std::vector<int>(B,K),"stop drift");
  for(int j=0;j<B;++j) {
    auto state=engine.download(j);
    compare(state.a,start.a,"taped AC2"); compare(state.col,start.col,"taped columns");
    if(!partial) {
      std::ifstream ref(prefix+".oracle.bin",std::ios::binary);
      size_t count=state.a.size()-m.t.nbins();
      std::vector<Real> refa(count);
      require(bool(ref.read(reinterpret_cast<char*>(refa.data()),4*count)),"short oracle");
      require(!std::memcmp(refa.data(),state.a.data()+m.t.nbins(),4*count),"serial AC2 bit diff");
      compared+=count;
      if(!timing) score.score(result,prefix+".ref",j);
    }
    auto& c=stats.counts.at(j);
    require(c.edges&&as_float(c.terminal)>0,"no boundary pull or terminal seed");
    ratio=std::max(ratio,double(as_float(c.peak))/as_float(c.terminal));
    if(G>1) compare(result.depth.at(j),result.gradients[j].depth,"group B");
  }
  if(G==1) {
    Vector sum(m.t.mcgrd);
    for(auto& g:result.gradients) for(size_t j=0;j<sum.size();++j) sum[j]+=g.depth[j];
#ifndef SWG_ADJ_NARROW
    compare(sum,result.depth[0],"group 1");
#endif
  }
  std::string path=prefix+"."+argv[2]+"."+argv[3]+"."+argv[4]+"."+argv[5]+".gold";
  if(!timing) {
    if(B>1) {
      dev::Result first;
      first.outputs.push_back(result.outputs.front());
      first.gradients.push_back(result.gradients.front());
      first.depth.push_back(first.gradients.front().depth);
      bytes(first,prefix+"."+argv[2]+"."+argv[3]+".1.1.gold",false);
    }
    bytes(result,path,action!="compare"&&action!="short_compare"&&action!="natural");
  }
  require(calls==planned,"in-loop allocation");
  std::cout<<"{\"build\":\""<<SWG_BUILD_ID<<"\",\"mode\":\""<<argv[2]<<"\",\"K\":"<<K
           <<",\"B\":"<<B<<",\"G\":"<<G<<",\"tape\":\""<<tape<<"\",\"compared\":"<<compared
           <<",\"dot\":"<<score.dot<<",\"l2\":"<<score.l2<<",\"cos\":"<<score.cosine
           <<",\"families\":"<<score.families<<",\"weighted\":"<<ratio<<",\"shifted\":"<<stats.counts[0].shifted
           <<",\"n_delta_nonfinite\":"<<stats.counts[0].nonfinite<<",\"clamped\":"<<stats.counts[0].clamped
           <<",\"max_ratio\":"<<as_float(stats.counts[0].max_ratio)<<",\"edges\":"<<stats.counts[0].edges
           <<",\"replay_diffs\":"<<stats.counts[0].diff<<",\"arena\":"<<stats.arena<<",\"plan\":"<<stats.plan
           <<",\"late\":"<<stats.late<<",\"pinned\":"<<stats.pinned<<",\"spill_bytes\":"<<stats.spill_bytes
           <<",\"d2d\":"<<stats.d2d<<",\"recomputed\":"<<stats.recomputed
           <<",\"launches\":["<<stats.forward_launches<<","<<stats.reverse_launches<<"]"
           <<",\"init_ms\":"<<init<<",\"warmup_ms\":["<<native.metrics.forward_ms<<","<<stats.forward_ms<<","<<stats.backward_ms<<"]"
           <<",\"reps\":"<<reps<<",\"perms\":"<<perms<<",\"samples\":[";
  for(int i=0;i<reps+perms;++i) {
    if(timing&&!(i%2)) { native=engine.run(true); good(native); }
    auto run=engine.run(false,i>=reps?unsigned(i-reps+1):0u);
    good(run);
    if(timing&&i%2) { native=engine.run(true); good(native); }
    if(!timing) bytes(run,path,false);
    std::cout<<(i?",":"")<<"["<<native.metrics.forward_ms<<","<<run.metrics.forward_ms<<","<<run.metrics.backward_ms<<"]"<<std::flush;
  }
  require(calls==planned,"in-loop allocation");
  auto late=calls-planned;
  if(B==4&&!timing) {
    // The first case was compared with the single-case gold above.
    // Re-evaluate the other three loss vectors independently. Scaling
    // a previous gradient would miss subnormal and rounding differences.
    auto single=opt; single.groups=1; single.tape=dev::Tape::Full;
    for(int j=1;j<B;++j) {
      auto r=dev::Engine({batch.at(j)},single).run();
      good(r);
      auto& x=result.gradients.at(j);
      auto& y=r.gradients.at(0);
      compare(result.outputs.at(j),r.outputs.at(0),"batch ROI");
      compare(x.depth,y.depth,"batch depth");
      compare(x.wind_x,y.wind_x,"batch wind x");
      compare(x.wind_y,y.wind_y,"batch wind y");
      compare(x.friction,y.friction,"batch friction");
      compare(x.bc_spec,y.bc_spec,"batch boundary");
      compare(x.initial_ac2,y.initial_ac2,"batch hot");
      compare(Vector{x.cf,x.wlev,x.alpha,x.gamma},Vector{y.cf,y.wlev,y.alpha,y.gamma},"batch scalars");
    }
  }
  std::cout<<"],\"singles\":"<<(B==4&&!timing?4:0)<<",\"loop_alloc_free\":"<<late<<"}\n";
  return 0;
} catch(const std::exception& e) { std::cerr<<e.what()<<"\n"; return 2; }
