#include "adjoint/resident/engine.h"
#include "adjoint/resident/epoch.h"
#include "adjoint/cuda/kernels.h"

#include "adjoint/resident/native_plan.h"
#include <chrono>
#include <limits>

#ifdef SWG_ADJ_CUDA
// DSO-private static link hook. The native arena has one allocation
// (m1pos_exec_cuda.cu:106-116). Keep its base only during create to
// initialize the convergence record padding before the first full D2H.
namespace {
struct Capture {
  size_t bytes;
  char* base=nullptr;
  static thread_local Capture* current;
  explicit Capture(size_t size):bytes(size) { current=this; }
  ~Capture() { current=nullptr; }
};
thread_local Capture* Capture::current=nullptr;
thread_local uint64_t allocations=0;
}
extern "C" cudaError_t __real_cudaMalloc(void**,size_t);
extern "C" cudaError_t __wrap_cudaMalloc(void** ptr,size_t bytes) {
  ++allocations;
  auto rc=__real_cudaMalloc(ptr,bytes);
  auto c=Capture::current;
  if(c&&rc==cudaSuccess&&c->bytes==bytes&&!c->base) c->base=static_cast<char*>(*ptr);
  return rc;
}
#endif

namespace swg::adj::gpu {
namespace {
using Clock=std::chrono::steady_clock;
double elapsed(Clock::time_point t) {
  return std::chrono::duration<double,std::milli>(Clock::now()-t).count();
}
Epoch read(Field x) { return {x.a,x.col}; }
template<class T> std::vector<T> host(const T* src,size_t n) {
  std::vector<T> v(n);
  if(n) check(cudaMemcpy(v.data(),src,n*sizeof(T),cudaMemcpyDeviceToHost));
  return v;
}
real bits(unsigned u) { real f; std::memcpy(&f,&u,sizeof(f)); return f; }
size_t product(size_t n,size_t width) {
  require(width&&n<=std::numeric_limits<size_t>::max()/width,"size overflow");
  return n*width;
}
} // namespace

// Independent dimension accounting. Only single-point/single-case region
// sizes are needed here. There are no CUDA calls, solver or B-sized buffers.
Footprint footprint(const cpu::Model& m,int B,int seeds,const Options& opt) {
  Footprint f;
  auto& b=m.b;
  auto& t=m.t;
  int G=opt.groups;
  int K=opt.K?opt.K:t.itermx;
  ensure(B>0&&(G==B||G==1)&&K>0&&K<=INT32_MAX/4&&seeds>=0&&
         int64_t(B)*t.mcgrd<=INT32_MAX/t.nbins(),Status::invalid,"dimensions overflow");
  int steps=4*K;
  size_t c=opt.tape==Tape::Full?steps:opt.tape==Tape::Pinned?2:std::min(steps,opt.starts)+2;
  size_t n=t.mcgrd,nm=n*t.msc,na=nm*t.mdc,nc=n*b.base.ncols_dev;
  size_t stride=product(na+nc,B);
  f.forward=native_bytes(b,B,G,f.ac2_offset,f.col_offset,f.summary_offset);
  Layout one;
  one.scratch(b);
  f.workspace=product(one.plan.arena,product(b.t.max_width,B));
  Layout meta;
  Data d{};
  epoch(meta,d,m);
  meta.take<Seed>(seeds); meta.take<int>(n+1);
  Layout tape;
  tape.take<real>(product(stride,c+1)); // private immutable X_K
  f.checkpoints=tape.plan.arena;
  if(opt.tape==Tape::Pinned) f.pinned=product(stride,product(steps,sizeof(real)));
  Layout common;
  common.take<Slot>(product(b.t.max_width,B));
  common.take<Data>(B);
  common.take<Counts>(B);
  common.take<Acc>(G*n);
  Layout bars;
  bars.take<real>(seeds);
  bars.take<real>(m.boundary.size()*t.nbins());
  bars.take<Acc>(6);
  bars.take<Acc>(n); bars.take<Acc>(n);
  bars.take<real>(na); bars.take<real>(nc);
  bars.take<real>(nm*d.W);
  if(t.icond!=4) bars.take<real>(nm*d.W);
  bars.take<int>(nm);
  for(int j=0;j<6;++j) bars.take<Acc>(nm);
  if(t.itriad==1) { bars.take<Acc>(nm*2); bars.take<Acc>(nm); }
  bars.take<Param>(n);
  f.bars=product(bars.plan.arena,B);
  Plan total;
  total.forward=f.forward;
  for(uint64_t bytes:{f.workspace,f.checkpoints,common.plan.arena,f.bars,product(meta.plan.arena,B)})
    total.add("resident",bytes,1);
  f.resident=total.arena;
  return f;
}

SwgAdjStatus status(const Counts& c) {
  if(c.diff) return SWG_ADJ_E_INTERNAL;
  if(c.pivot||c.nondiff) return SWG_ADJ_E_NONDIFF;
  if(c.invalid||c.nonfinite) return SWG_ADJ_E_NONFINITE;
  if(c.newton||(c.terminal&&bits(c.peak)>1.e6*bits(c.terminal))) return SWG_ADJ_E_UNSTABLE;
  if(c.first_increment&&c.last_increment>1.e6*c.first_increment) return SWG_ADJ_E_CERTIFICATE;
  return SWG_ADJ_OK;
}

namespace {
struct Fence {
  cudaEvent_t event{};
  cudaStream_t caller,worker;
  Fence(uintptr_t stream,cudaStream_t own):caller(reinterpret_cast<cudaStream_t>(stream)),worker(own) {
    check(cudaEventCreateWithFlags(&event,cudaEventDisableTiming));
    try {
      check(cudaEventRecord(event,caller));
      check(cudaStreamWaitEvent(worker,event,0));
    } catch(...) { cudaEventDestroy(event); throw; }
  }
  void finish() {
    check(cudaEventRecord(event,worker));
    check(cudaStreamWaitEvent(caller,event,0));
    check(cudaStreamSynchronize(worker));
  }
  ~Fence() { cudaEventDestroy(event); }
};
} // namespace

struct Engine::Impl {
  std::vector<cpu::Request> requests;
  const cpu::Model& m;
  Options opt;
  Schedule schedule;
  int B,G,n,blocks=0,seeds=0;
  size_t na,nc,stride,reset=0,reset_bytes=0,bytes=0,pinned=0;
  Memory mem;
  std::unique_ptr<M1PosExec> ex;
  std::vector<Data> data;
  std::vector<int> stops;
  std::vector<cpu::X> initial;
  Data* device=nullptr;
  Slot* slots=nullptr;
  Counts* counters=nullptr;
  Acc* depth=nullptr;
  real* tape=nullptr;
  Epoch native{},end{};
  Footprint plan;
  bool consumed=false,ready=false;
  Dispatch dispatch{};
  SwgAdjStatus admission=SWG_ADJ_OK;
  std::string err;
  Metrics metrics;

  Impl(const std::vector<cpu::Request>& q,Options options)
      :requests(q),m(q.at(0).model),opt(options),schedule(opt.K?opt.K:m.t.itermx,opt.tape,opt.starts),
       B(int(q.size())),G(opt.groups),n(m.t.mcgrd),na(size_t(n)*m.t.nbins()),
       nc(size_t(n)*m.b.base.ncols_dev),stride(product(na+nc,B)),data(B),stops(B,opt.K) {
    require(B>0&&(G==1||G==B)&&na<=INT32_MAX&&nc<=INT32_MAX,"batch dimensions");
    auto& b=m.b;
    auto& t=m.t;
    require(opt.K<=t.itermx&&b.t.max_sector_dirs>0&&b.t.max_sector_dirs<=t.mdc,"solver dimensions");
    for(auto& r:q) {
      auto& u=r.model;
      auto& v=u.t;
      Linearization lin; lin.mode=opt.mode;
      admission=lin.status(v.iquad,v.iwind);
      if(admission!=SWG_ADJ_OK) return;
      for(int k:{1,2}) {
        auto mp=m1pos_iter_params(u.b,k,0,true);
        ensure(mp.iwind!=2||!mp.limiter,Status::unsupported,"combined WINDP3 and PHILIM");
      }
      require((opt.roi||!r.loss.empty())&&r.loss.size()<=INT32_MAX&&(!r.K||r.K==opt.K),"missing seeds or invalid stop");
      require(r.linear.mode==opt.mode,"inconsistent mode");
      seeds=std::max(seeds,int(r.loss.size()));
      for(auto seed:r.loss) {
        check_node(u.b,seed.at);
        require(std::isfinite(seed.weight)&&std::isfinite(real(seed.weight)),"invalid seed");
        real f;
        try { node_column(u.b,seed.at.q,f,r.convention); }
        catch(const Nondiff&) { admission=SWG_ADJ_E_NONDIFF; return; }
      }
      if(&u!=&m) {
        require(u.b.sched_token==b.sched_token&&b.sched_token&&v.mcgrd==n&&
                v.mxc==t.mxc&&v.myc==t.myc&&v.mdc==t.mdc&&v.msc==t.msc&&v.icond==t.icond&&
                u.a.sig==m.a.sig&&u.b.t.ecos==b.t.ecos&&u.b.t.esin==b.t.esin&&
                u.b.ws_reals==b.ws_reals&&u.b.t.max_sector_dirs==b.t.max_sector_dirs&&
                u.b.precor==b.precor&&projection(u)==projection(m)&&opt.K<=v.itermx&&
                !std::memcmp(&b.base,&u.b.base,sizeof(b.base))&&
                !std::memcmp(&b.t.params,&u.b.t.params,sizeof(b.t.params))&&
                std::equal(t.kgrpnt,t.kgrpnt+size_t(t.mxc)*t.myc,v.kgrpnt),"incompatible batch");
        if(G==1) require(u.b.dep2==b.dep2&&u.b.frcoef==b.frcoef,"group depth mismatch");
        for(int s=0;s<4;++s)
          require(u.dag[s].ptr==m.dag[s].ptr&&u.dag[s].boundary==m.dag[s].boundary,"batch schedule mismatch");
      }
    }
    plan=footprint(m,B,seeds,opt);
    bytes=plan.resident; pinned=plan.pinned;
    ensure((!opt.device_limit||bytes+plan.forward<=opt.device_limit)&&
           (!opt.pinned_limit||pinned<=opt.pinned_limit),Status::oom,"arena exceeds plan");
    ex=make_m1pos_exec("cuda",b.mode,false,&err);
    require(ex&&std::string(ex->name())=="cuda","CUDA required");
    TExecSpec spec{};
    spec.tab=&b.t; spec.ncase=B; spec.spcsig=t.spcsig;
    spec.workers=workers(b.t,B);
    spec.executor="queue"; spec.mapping="cta"; spec.layout="dir";
    check(cudaGetDevice(&spec.device_ordinal));
    cudaDeviceProp caps{};
    check(cudaGetDeviceProperties(&caps,spec.device_ordinal));
    require(B<=caps.maxGridSize[1],"batch grid limit");
    M1PosExecOptions o;
    o.ndepth=G; o.nforcing=t.iwind?B:1;
    spec.budget_bytes=plan.forward;
    o.qtl2_mode=stored(b,G)?M1Qtl2Mode::ForceStored:M1Qtl2Mode::ForceOtf;
    size_t available,total;
    check(cudaMemGetInfo(&available,&total));
    ensure(available>=plan.forward+bytes,Status::oom,"insufficient free device memory");
#ifdef SWG_ADJ_CUDA
    Capture native_arena(plan.forward);
#endif
    if(!ex->create_m1pos(spec,b,o,&err))
      throw Failure(err.find("out of memory")!=std::string::npos?Status::oom:Status::cuda,err);
    ensure(ex->report().arena_bytes==plan.forward,Status::internal,"forward arena differs from dimension plan");
    for(int j=0;j<B;++j) {
      auto& u=q[j].model;
      if(&u!=&m) {
        if(G>1) require(ex->upload_depth_slot(j,u.b,&err),err);
        if(t.iwind) require(ex->upload_forcing(j,u.b.forcing,&err),err);
      }
      initial.push_back(u.start<real>());
    }
    void* stream=nullptr;
    require(ex->device_state(native.a,native.col,stream,&err)&&stream,err);
    size_t smem=std::min(size_t(caps.sharedMemPerBlock),size_t(caps.sharedMemPerMultiprocessor/(B==1?3:4)));
    dispatch={static_cast<cudaStream_t>(stream),B,caps.warpSize*4,smem};
#ifdef SWG_ADJ_CUDA
    Capture::current=nullptr;
    auto length=B*sizeof(ConvCaseSummary);
    auto base=native_arena.base;
    ensure(base&&length<=plan.forward&&plan.summary_offset<=plan.forward-length&&
           plan.ac2_offset<plan.col_offset&&plan.col_offset<plan.summary_offset,
           Status::internal,"convergence arena");
    // Match the executor's actual device_state before touching any native bytes.
    ensure(base+plan.ac2_offset==reinterpret_cast<const char*>(native.a)&&
           base+plan.col_offset==reinterpret_cast<const char*>(native.col),
           Status::internal,"native AC2/column offset mismatch");
    // conv_reduce.h:65-77 is alignas(64). Its members occupy 40 bytes.
    // m1pos_exec_cuda.cu:1490 copies the whole record, including padding.
    check(cudaMemsetAsync(native_arena.base+plan.summary_offset,0,length,dispatch.stream));
#endif
    blocks=caps.multiProcessorCount*4;
    mem.allocate(bytes,pinned);
    Layout live(mem.device,bytes);
    layout(live);
    require(live.plan.arena==bytes,"plan mismatch");
    check(cudaStreamSynchronize(dispatch.stream));
  }

  void layout(Layout& l) {
    tape=l.take<real>(product(stride,schedule.device_slots()+1));
    end=read(slot(schedule.device_slots()));
    std::vector<Slot> fields(product(size_t(m.b.t.max_width),B));
    for(auto& z:fields) z=l.scratch(m.b);
    slots=l.take(fields.size(),fields.data());
    for(int j=0;j<B;++j) {
      auto& r=requests[j];
      auto& d=data[j];
      epoch(l,d,r.model);
      d.group=opt.group_map?opt.group_map[j]:(G==1?0:j);
      d.steps=4*stops[j];
      d.implicit=opt.mode==Mode::dia_implicit;
      d.convention=r.convention;
      std::vector<Seed> list(seeds);
      std::vector<int> offsets(n+1);
      for(auto& u:r.loss) ++offsets[u.at.p+1];
      std::partial_sum(offsets.begin(),offsets.end(),offsets.begin());
      auto next=offsets;
      int index=0;
      for(auto& seed:r.loss) {
        real factor;
        int col=node_column(r.model.b,seed.at.q,factor,r.convention);
        list[next[seed.at.p]++]={seed.at,real(seed.weight),factor,col,index,opt.roi?index%opt.roi:0};
        ++index;
      }
      d.offsets=l.copy(offsets);
      d.seeds=l.copy(list); d.nseed=index;
    }
    reset=l.plan.arena;
    depth=l.take<Acc>(size_t(G)*n);
    counters=l.take<Counts>(B);
    for(int j=0;j<B;++j) {
      auto& d=data[j];
      if(l.base) d.counts=counters+j;
      d.output=l.take<real>(seeds);
      d.bc=l.take<real>(size_t(d.nbpt)*m.t.nbins());
      d.totals=l.take<Acc>(6);
      d.previous=l.take<Acc>(n); d.increment=l.take<Acc>(n);
      auto& v=d.bars;
      v.x={l.take<real>(na),l.take<real>(nc)};
      size_t nm=size_t(n)*d.msc;
      v.R=l.take<real>(nm*d.W);
      v.P=d.icond!=4?l.take<real>(nm*d.W):nullptr;
      v.guards=l.take<int>(nm);
      for(auto ptr:{&v.k,&v.cg,&v.s2,&v.facb,&v.gx,&v.gy}) *ptr=l.take<Acc>(nm);
      v.lta=d.next.itriad==1?l.take<Acc>(nm*2):nullptr;
      d.lta_k=v.lta?l.take<Acc>(nm):nullptr;
      v.param=l.take<Param>(n);
    }
    reset_bytes=l.plan.arena-reset;
    device=l.take(data.size(),data.data());
  }

  Field slot(int index,bool spill=false) const {
    auto base=spill?static_cast<real*>(mem.pinned):tape;
    auto ptr=base+size_t(index)*stride;
    return {ptr,ptr+B*na};
  }
  void copy(Field dst,Epoch src,cudaMemcpyKind kind=cudaMemcpyDeviceToDevice) {
    check(cudaMemcpyAsync(dst.a,src.a,B*na*sizeof(real),kind,dispatch.stream));
    check(cudaMemcpyAsync(dst.col,src.col,B*nc*sizeof(real),kind,dispatch.stream));
    (kind==cudaMemcpyDeviceToDevice?metrics.d2d:metrics.spill_bytes)+=stride*sizeof(real);
  }
  void reset_forward() {
    std::vector<int> active(B);
    for(int j=0;j<B;++j) {
      active[j]=j;
      require(ex->upload_state(j,initial[j].a.data(),nullptr,&err)&&
              ex->upload_m1cols(j,initial[j].col.data(),&err),err);
    }
    require(ex->set_active(active.data(),B,&err)&&ex->reset_counters(&err),err);
    check(cudaStreamSynchronize(dispatch.stream));
  }
  void forward(bool untaped) {
    ready=false; consumed=false; metrics.counts.assign(B,Counts{});
    reset_forward();
    M1PosSolveConfig cfg; cfg.force_iterations=opt.K;
    M1PosSolver solver(m.in,m.b,ex.get(),cfg,B);
    auto before=ex->report();
    auto start=Clock::now();
    require(solver.begin(&err),err);
    for(int i=0;i<schedule.steps&&!solver.all_finished();++i) {
      int at=schedule.save[i];
      if(!untaped&&at>=0) {
        bool spill=opt.tape==Tape::Pinned;
        copy(slot(at,spill),native,spill?cudaMemcpyDeviceToHost:cudaMemcpyDeviceToDevice);
      }
      if(!(i%4)) require(solver.begin_iteration(&err),err);
      require(solver.sweep(i%4,&err),err);
      if(i%4==3) require(solver.end_iteration(&err),err);
    }
    require(solver.all_finished()&&solver.finish(&err),err);
    check(cudaStreamSynchronize(dispatch.stream));
    if(!untaped) {
      copy(slot(schedule.device_slots()),native);
      check(cudaStreamSynchronize(dispatch.stream));
    }
    metrics.forward_ms=elapsed(start);
    auto after=ex->report();
    metrics.forward_launches=after.launches+after.aux_launches-before.launches-before.aux_launches;
    metrics.late=after.arena_late_requests;
    metrics.arena=bytes+after.arena_bytes; metrics.plan=plan.resident+plan.forward;
    metrics.pinned=pinned;
    require(metrics.arena==metrics.plan&&!metrics.late,"forward allocation");
    for(int j=0;j<B;++j) {
      unsigned long long c[kM1NumCounters]{};
      stops[j]=solver.iters_done(j);
      data[j].steps=stops[j]*4;
      ensure(ex->m1_counters(j,c,&err),Status::cuda,err);
      auto& count=metrics.counts[j];
      count.pivot=c[kTCntPivotGuard];
      count.invalid=c[kM1CntNonFinite]+solver.case_failed(j);
      ensure(stops[j]>0&&(!opt.K||stops[j]==opt.K),Status::internal,"wrong K");
    }
    metrics.stops=stops;
    check(cudaMemcpyAsync(device,data.data(),sizeof(Data)*B,cudaMemcpyHostToDevice,dispatch.stream));
    check(cudaMemcpyAsync(counters,metrics.counts.data(),sizeof(Counts)*B,cudaMemcpyHostToDevice,dispatch.stream));
    check(cudaStreamSynchronize(dispatch.stream));
    ready=!untaped;
  }

  // Recompute in a private slot. Never restore through the native view.
  void advance(Launch& l,Field dst,int first,int end) {
    l.pre=l.post=read(dst); l.dest=dst;
    for(int i=first;i<end;++i) {
      l.step=i;
      auto& dag=m.dag[i%4];
      if(!(i%4)) for(int c=0;c<data[0].ncols;++c) if((data[0].zero>>c)&1u) {
        if(opt.K) check(cudaMemset2DAsync(dst.col+c*n,nc*sizeof(real),0,n*sizeof(real),B,dispatch.stream));
        else for(int j=0;j<B;++j) if(i<data[j].steps)
          check(cudaMemsetAsync(dst.col+j*nc+c*n,0,n*sizeof(real),dispatch.stream));
      }
      for(int h=int(dag.ptr.size())-1;h>0;--h) {
        l.begin=dag.ptr[h-1]; l.width=dag.ptr[h]-l.begin;
        if(!l.width) continue;
        dispatch.level(l,false);
        ++metrics.reverse_launches;
      }
    }
  }
  void backward(unsigned permutation,IO inputs={},IO outputs={}) {
    ensure(ready,Status::lease,"no forward tape");
    // Early stop or repeat VJP: regenerate from protected slot 0. No replay
    // writes to X_K, the spill, slot 0 or the native executor state.
    int K=*std::max_element(stops.begin(),stops.end());
    const bool taped=!consumed&&4*K==schedule.steps;
    consumed=true;
    Schedule replay(K,opt.tape,opt.starts,taped);
    Launch l{device,slots,end,end,{},na,nc,0,0,0,permutation};
    auto start=Clock::now();
    check(cudaMemsetAsync(static_cast<char*>(mem.device)+reset,0,reset_bytes,dispatch.stream));
    dispatch.seed(l,n,inputs);
    dispatch.check(l,true,false,blocks);
    metrics.reverse_launches=2; metrics.recomputed=replay.recomputed;
    Epoch post=end;
    for(auto op:replay.actions) {
      if(op.first!=op.last) {
        auto dst=slot(op.to);
        copy(dst,read(slot(op.from)));
        advance(l,dst,op.first,op.last);
#ifdef SWG_ADJ_TEST_BAD_SLOT
        check(cudaMemsetAsync(dst.a,0,B*na*sizeof(real),dispatch.stream));
#endif
        continue;
      }
      int i=op.first;
      l.step=i; l.post=post;
      if(opt.tape==Tape::Pinned) {
        auto dst=slot(i%2);
        copy(dst,read(slot(op.from,true)),cudaMemcpyHostToDevice);
        l.pre=read(dst);
      } else l.pre=read(slot(op.from));
      auto& dag=m.dag[i%4];
      for(size_t h=1;h<dag.ptr.size();++h) {
        l.begin=dag.ptr[h-1]; l.width=dag.ptr[h]-l.begin;
        if(!l.width) continue;
        dispatch.level(l,true);
        ++metrics.reverse_launches;
      }
      l.width=int(dag.boundary.size());
      dispatch.boundary(l);
      dispatch.check(l,false,!(i%4),blocks);
      metrics.reverse_launches+=1+(l.width>0);
      if(!(i%4)) {
        dispatch.increments(device,m.t.mxc*m.t.myc,i);
        metrics.reverse_launches+=2;
      }
      if(opt.tape==Tape::Binomial&&i) {
        auto dst=slot(schedule.c+1);
        copy(dst,l.pre);
        post=read(dst);
      } else post=l.pre;
    }
    dispatch.finish_tables(device,m.t.mxc*m.t.myc,n,G,depth);
    metrics.reverse_launches+=3;
    if(opt.roi) {
      dispatch.publish(device,n,m.t.nbins(),G,outputs);
      metrics.reverse_launches+=2;
    }
    check(cudaGetLastError());
    check(cudaStreamSynchronize(dispatch.stream));
    metrics.backward_ms=elapsed(start);
    metrics.counts=host(counters,B);
  }

  Result collect() {
    Result out;
    out.metrics=metrics;
    for(auto& c:metrics.counts) {
      out.status=status(c);
      if(out.status!=SWG_ADJ_OK) { out.reason="CUDA reverse guard"; return out; }
    }
    for(int j=0;j<B;++j) {
      auto& d=data[j];
      out.outputs.push_back(host(d.output,d.nseed));
      auto& g=out.gradients.emplace_back(n);
      auto values=host(d.bars.param,n);
      for(int p=0;p<n;++p) {
        auto& v=values[p];
        g.depth[p]=v.depth; g.wind_x[p]=v.wx; g.wind_y[p]=v.wy; g.friction[p]=v.friction;
      }
      auto sums=host(d.totals,4);
      g.cf=sums[0]; g.wlev=sums[1]; g.alpha=sums[2]; g.gamma=sums[3];
      auto bc=host(d.bc,size_t(d.nbpt)*m.t.nbins());
      g.bc_spec.assign(bc.begin(),bc.end());
      if(d.icond==4) {
        auto hot=host(d.bars.x.a,na);
        g.initial_ac2.assign(hot.begin(),hot.end());
      }
    }
    for(int j=0;j<G;++j) {
      auto group=host(depth+size_t(j)*n,n);
      out.depth.emplace_back(group.begin(),group.end());
    }
    out.status=SWG_ADJ_OK;
    return out;
  }
};

Engine::Engine(const std::vector<cpu::Request>& q,Options opt):impl(std::make_unique<Impl>(q,opt)) {}
Engine::~Engine()=default;
Metrics Engine::forward(IO outputs,bool retain,uintptr_t stream) {
  auto& x=*impl;
  if(x.admission!=SWG_ADJ_OK) throw Failure(Status(x.admission),"forward admission");
#ifdef SWG_ADJ_CUDA
  const auto before=allocations;
#endif
  Fence fence(stream,x.dispatch.stream);
  x.metrics={};
  x.forward(!retain);
  Launch job{x.device,x.slots,x.native,x.native,{},x.na,x.nc,0,0,0,0};
  x.dispatch.seed(job,x.n,outputs,true);
  check(cudaGetLastError());
  fence.finish();
#ifdef SWG_ADJ_CUDA
  ensure(before==allocations,Status::internal,"in-loop device allocation");
#endif
  x.metrics.counts=host(x.counters,x.B);
  return x.metrics;
}
Metrics Engine::backward(IO inputs,IO outputs,uintptr_t stream) {
  auto& x=*impl;
#ifdef SWG_ADJ_CUDA
  const auto before=allocations;
#endif
  Fence fence(stream,x.dispatch.stream);
  x.backward(0,inputs,outputs);
  fence.finish();
#ifdef SWG_ADJ_CUDA
  ensure(before==allocations,Status::internal,"in-loop device allocation");
#endif
  return x.metrics;
}
Result Engine::run(bool untaped,unsigned permutation) {
  Result out;
  if(impl->admission!=SWG_ADJ_OK) { out.status=impl->admission; return out; }
  try {
    impl->metrics={};
    impl->forward(untaped);
    if(untaped) { out.metrics=impl->metrics; out.status=SWG_ADJ_OK; return out; }
    impl->backward(permutation);
    return impl->collect();
  } catch(const Failure& e) { out.status=e.code; out.reason=e.what(); }
    catch(const std::bad_alloc&) { out.status=SWG_ADJ_E_OOM; }
    catch(const std::exception& e) { out.status=SWG_ADJ_E_INTERNAL; out.reason=e.what(); }
  out.metrics=impl->metrics;
  return out;
}
cpu::X Engine::download(int j) const {
  require(impl->admission==SWG_ADJ_OK&&j>=0&&j<impl->B,"invalid download");
  cpu::X x(impl->m.b);
  auto& err=impl->err;
  require(impl->ex->download_state(j,x.a.data(),nullptr,nullptr,&err)&&
          impl->ex->download_m1cols(j,x.col.data(),&err),err);
  return x;
}
#ifdef SWG_ADJ_TEST
Result Engine::local(const cpu::X& start,const cpu::X& end,int step) {
  auto& x=*impl;
  require(x.admission==SWG_ADJ_OK&&x.B==1&&x.m.dag[0].order.size()==1&&
          (step==0||step==4)&&x.opt.tape==Tape::Full,"not a local visit");
  auto stream=x.dispatch.stream;
  auto upload=[&](int i,const cpu::X& y) {
    auto dst=x.slot(i);
    require(y.a.size()==x.na&&y.col.size()==x.nc,"local state");
    check(cudaMemcpyAsync(dst.a,y.a.data(),x.na*sizeof(real),cudaMemcpyHostToDevice,stream));
    check(cudaMemcpyAsync(dst.col,y.col.data(),x.nc*sizeof(real),cudaMemcpyHostToDevice,stream));
    return read(dst);
  };
  auto pre=upload(0,start),post=upload(1,end);
  check(cudaMemsetAsync(static_cast<char*>(x.mem.device)+x.reset,0,x.reset_bytes,stream));
  Launch job{x.device,x.slots,pre,post,{},x.na,x.nc,step,0,1,0};
  x.dispatch.seed(job,x.n);
  x.dispatch.level(job,true);
  job.width=int(x.m.dag[0].boundary.size());
  x.dispatch.boundary(job);
  x.dispatch.finish_tables(x.device,x.m.t.mxc*x.m.t.myc,x.n,1,x.depth);
  check(cudaStreamSynchronize(stream));
  x.metrics.counts=host(x.counters,1);
  return x.collect();
}
bool Engine::guard_tripped() {
  auto guard=impl->data.at(0).bars.guards;
  auto s=impl->dispatch.stream;
  check(cudaMemsetAsync(guard,0,sizeof(int),s));
  guard_test(s,impl->slots,guard);
  check(cudaStreamSynchronize(s));
  return host(guard,1).front()==1;
}
#endif
} // namespace swg::adj::gpu
