#include "adjoint/resident/engine.h"
#include "adjoint/resident/epoch.h"
#include "adjoint/cuda/kernels.h"

#include "adjoint/resident/native_plan.h"
#include "sched/ready_queue.h"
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
uint32_t projection_tables(const M1PosInput& in,const M1PosTables& b) {
  auto& t=in.t;
  int ids[]={t.jhs,t.jubot,t.jpbot,t.jqb,t.jursel,t.jbiph};
  uint32_t mask=b.extra_zero<<kNumCols;
  for(int j=0;j<kNumCols;++j)
    if(std::find(t.zero_cols.begin(),t.zero_cols.end(),ids[j])!=t.zero_cols.end()||
       (t.itriad&&(j==kColURSELL||j==kColBIPH))) mask|=1u<<j;
  return mask;
}
cpu::X make_start_state(const M1PosInput& in,const M1PosTables& b) {
  cpu::X x(b);
  M1PosSolver solver(in,b,nullptr,{});
  solver.pack_m1cols(in.t.compda,x.col.data());
  std::copy_n(in.t.ac2,x.a.size(),x.a.begin());
  return x;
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
  size_t max_tasks=0;
  for(int s=0;s<4;++s) {
    auto& e=b.t.exec_sched[s];
    auto& r=m.dag[s];
    max_tasks=std::max(max_tasks,size_t(e.ntasks));
    common.take<int32_t>(e.indeg.size());
    common.take<int32_t>(e.roots.size());
    common.take<int32_t>(e.succ_ptr.size());
    common.take<int32_t>(e.succ.size());
    common.take<int32_t>(r.rev_indeg.size());
    common.take<int32_t>(r.rev_roots.size());
    common.take<int32_t>(r.rev_succ_ptr.size());
    common.take<int32_t>(r.rev_succ.size());
  }
  common.take<int32_t>(8); // kCtlWords
  common.take<int32_t>(product(max_tasks,B)); // q_slot
  common.take<int32_t>(product(max_tasks,B)); // q_indeg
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
  const cpu::Model* cur_m=nullptr;
  const M1PosInput* cur_in=nullptr;
  const M1PosTables* cur_b=nullptr;
  const M1PosTables* create_b=nullptr;
  uint32_t create_zero=0;
  Options opt;
  std::vector<int> group_map_owned;
  Schedule schedule;
  int B,G,n,blocks=0,seeds=0,sm_count=0;
  size_t na,nc,stride,reset=0,reset_bytes=0,bytes=0,pinned=0,untaped_bytes=0;
  Memory mem,untaped_mem;
  bool resident_ready=false;
  std::unique_ptr<M1PosExec> ex;
  std::vector<Data> data;
  std::vector<int> stops;
  std::vector<cpu::X> initial;
  Data* device=nullptr;
  Slot* slots=nullptr;
  Counts* counters=nullptr;
  Acc* depth=nullptr;
  real* tape=nullptr;
  QueueState q_state{};
  QueueSweep fwd_q[4]{},rev_q[4]{};
  int q_workers_fwd[4]{},q_workers_rev[4]{};
  int q_workers_fwd_fast[4]{},q_workers_rev_fast[4]{};
  bool fast_first=false,fast_next=false;
  Epoch native{},end{};
  Footprint plan;
  bool consumed=false,ready=false;
  Dispatch dispatch{};
  SwgAdjStatus admission=SWG_ADJ_OK;
  std::string err;
  Metrics metrics;

  void check_batch_models(const std::vector<cpu::Request>& q) {
    auto& m0=q.at(0).model;
    auto& b=m0.b;
    auto& t=m0.t;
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
      if(&u!=&m0) {
        require((G==1||(u.b.sched_token==b.sched_token&&b.sched_token))&&v.mcgrd==n&&
                v.mxc==t.mxc&&v.myc==t.myc&&v.mdc==t.mdc&&v.msc==t.msc&&v.icond==t.icond&&
                u.a.sig==m0.a.sig&&u.b.t.ecos==b.t.ecos&&u.b.t.esin==b.t.esin&&
                u.b.ws_reals==b.ws_reals&&u.b.t.max_sector_dirs==b.t.max_sector_dirs&&
                u.b.precor==b.precor&&projection(u)==projection(m0)&&opt.K<=v.itermx&&
                !std::memcmp(&b.base,&u.b.base,sizeof(b.base))&&
                !std::memcmp(&b.t.params,&u.b.t.params,sizeof(b.t.params))&&
                std::equal(t.kgrpnt,t.kgrpnt+size_t(t.mxc)*t.myc,v.kgrpnt),"incompatible batch");
        if(G==1) require(u.b.dep2==b.dep2&&u.b.frcoef==b.frcoef,"group depth mismatch");
        for(int s=0;s<4;++s)
          require(u.dag[s].ptr==m0.dag[s].ptr&&u.dag[s].boundary==m0.dag[s].boundary&&
                  u.dag[s].order==m0.dag[s].order&&u.dag[s].rev_succ_ptr==m0.dag[s].rev_succ_ptr&&
                  u.dag[s].rev_succ==m0.dag[s].rev_succ,"batch schedule mismatch");
      }
    }
  }

  void init_native(const std::vector<const M1PosInput*>& ins,const std::vector<const M1PosTables*>& tabs,bool need_resident) {
    auto& b=*tabs.at(0);
    auto& t=ins.at(0)->t;
    create_b=&b;
    cur_in=ins.at(0);
    cur_b=&b;
    create_zero=projection_tables(*cur_in,b);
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
    ensure(available>=plan.forward+(need_resident?bytes:size_t(0)),Status::oom,"insufficient free device memory");
#ifdef SWG_ADJ_CUDA
    Capture native_arena(plan.forward);
#endif
    if(!ex->create_m1pos(spec,b,o,&err))
      throw Failure(err.find("out of memory")!=std::string::npos?Status::oom:Status::cuda,err);
    ensure(ex->report().arena_bytes==plan.forward,Status::internal,"forward arena differs from dimension plan");
    initial.clear();
    initial.reserve(B);
    for(int j=0;j<B;++j) {
      if(j>0) {
        if(G>1) require(ex->upload_depth_slot(j,*tabs[j],&err),err);
        if(t.iwind) require(ex->upload_forcing(j,tabs[j]->forcing,&err),err);
      }
      initial.push_back(make_start_state(*ins[j],*tabs[j]));
    }
    void* stream=nullptr;
    require(ex->device_state(native.a,native.col,stream,&err)&&stream,err);
    size_t smem=std::min(size_t(caps.sharedMemPerBlock),size_t(caps.sharedMemPerMultiprocessor/(B==1?3:4)));
    dispatch={static_cast<cudaStream_t>(stream),B,caps.warpSize*4,smem,smem};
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
    sm_count=caps.multiProcessorCount;
    blocks=sm_count*4;
  }

  void init_queue_workers() {
    auto is_fast=[](const M1PosParams& mp) {
      return !mp.ladds&&mp.ibot<=1&&mp.itriad!=1&&(mp.iwind==0||mp.iwind==5)&&(mp.iwcap==0||mp.iwcap==7);
    };
    fast_first=is_fast(data[0].first);
    fast_next=is_fast(data[0].next);
    int max_slots=B*cur_b->t.max_width;
    for(int s=0;s<4;++s) {
      q_workers_fwd[s]=dispatch.queue_workers(max_slots,fwd_q[s].ntasks,sm_count,false,false);
      q_workers_rev[s]=dispatch.queue_workers(max_slots,rev_q[s].ntasks,sm_count,true,false);
      q_workers_fwd_fast[s]=dispatch.queue_workers(max_slots,fwd_q[s].ntasks,sm_count,false,true);
      q_workers_rev_fast[s]=dispatch.queue_workers(max_slots,rev_q[s].ntasks,sm_count,true,true);
      require(int64_t(B)*fwd_q[s].ntasks+std::max(q_workers_fwd[s],q_workers_fwd_fast[s])<=INT32_MAX&&
              int64_t(B)*rev_q[s].ntasks+std::max(q_workers_rev[s],q_workers_rev_fast[s])<=INT32_MAX,"queue ticket overflow");
    }
  }

  void init_untaped_meta(const std::vector<cpu::Seed>& loss,Convention conv) {
    auto& in=*cur_in;
    auto& b=*cur_b;
    auto& t=in.t;
    std::vector<real> sig(t.spcsig,t.spcsig+t.msc);
    std::vector<Seed> list(seeds);
    std::vector<int> offsets(n+1);
    for(auto& u:loss) ++offsets[u.at.p+1];
    std::partial_sum(offsets.begin(),offsets.end(),offsets.begin());
    auto next=offsets;
    int index=0;
    for(auto& seed:loss) {
      real factor;
      int col=node_column(b,seed.at.q,factor,conv);
      list[next[seed.at.p]++]={seed.at,real(seed.weight),factor,col,index,opt.roi?index%opt.roi:0};
      ++index;
    }
    auto build=[&](Layout& l) {
      counters=l.take<Counts>(B);
      const real* d_sig=l.copy(sig);
      const real* d_spcdir=l.take(3*size_t(t.mdc),t.spcdir);
      const int* d_offsets=l.copy(offsets);
      const Seed* d_seeds=l.copy(list);
      for(int j=0;j<B;++j) {
        Data d{};
        d.npoint=t.mcgrd; d.mdc=t.mdc; d.msc=t.msc; d.W=b.t.max_sector_dirs;
        d.ncols=b.base.ncols_dev; d.icond=t.icond; d.mxc=t.mxc; d.myc=t.myc;
        d.idrag=in.idrag; d.bnaut=in.bnaut;
        d.grav=t.grav; d.pi=t.pi; d.ddir=t.ddir; d.frintf=t.frintf; d.frinth=in.frinth;
        d.tail=t.pwtail[0]; d.convention=conv;
        d.sig=d_sig; d.spcdir=d_spcdir; d.offsets=d_offsets; d.seeds=d_seeds; d.nseed=index;
        d.steps=4*stops[j];
        if(l.base) d.counts=counters+j;
        data[j]=d;
      }
      device=l.take(data.size(),data.data());
    };
    Layout dry;
    build(dry);
    untaped_bytes=dry.plan.arena;
    untaped_mem.allocate(untaped_bytes,0);
    std::vector<char> stage;
    Layout live(untaped_mem.device,dry.plan.arena,&stage);
    build(live);
    live.flush(dispatch.stream);
    require(live.plan.arena==dry.plan.arena,"untaped meta mismatch");
  }

  void upload_resident() {
    std::vector<char> stage;
    Layout live(mem.device,bytes,&stage);
    layout(live);
    live.flush(dispatch.stream);
    require(live.plan.arena==bytes,"plan mismatch");
    init_queue_workers();
    check(cudaStreamSynchronize(dispatch.stream));
  }

  Impl(const std::vector<cpu::Request>& q,Options options)
      :requests(q),cur_m(&q.at(0).model),cur_in(&q.at(0).model.in),cur_b(&q.at(0).model.b),
       opt(options),schedule(opt.K?opt.K:cur_m->t.itermx,opt.tape,opt.starts),
       B(int(q.size())),G(opt.groups),n(cur_m->t.mcgrd),na(size_t(n)*cur_m->t.nbins()),
       nc(size_t(n)*cur_m->b.base.ncols_dev),stride(product(na+nc,B)),data(B),stops(B,opt.K) {
    if(opt.group_map) {
      group_map_owned.assign(opt.group_map,opt.group_map+B);
      opt.group_map=group_map_owned.data();
    }
    require(B>0&&(G==1||G==B)&&na<=INT32_MAX&&nc<=INT32_MAX,"batch dimensions");
    auto& b=cur_m->b;
    auto& t=cur_m->t;
    require(opt.K<=t.itermx&&b.t.max_sector_dirs>0&&b.t.max_sector_dirs<=t.mdc,"solver dimensions");
    check_batch_models(q);
    if(admission!=SWG_ADJ_OK) return;
    plan=footprint(*cur_m,B,seeds,opt);
    std::vector<const M1PosInput*> ins(B);
    std::vector<const M1PosTables*> tabs(B);
    for(int j=0;j<B;++j) { ins[j]=&q[j].model.in; tabs[j]=&q[j].model.b; }
    init_native(ins,tabs,true);
    mem.allocate(bytes,pinned);
    resident_ready=true;
    upload_resident();
  }

  Impl(const std::vector<const M1PosInput*>& ins,const std::vector<const M1PosTables*>& tabs,
       const std::vector<cpu::Seed>& loss,Convention conv,const Footprint& planned,Options options)
      :cur_in(ins.at(0)),cur_b(tabs.at(0)),opt(options),
       schedule(opt.K?opt.K:ins.at(0)->t.itermx,opt.tape,opt.starts),
       B(int(ins.size())),G(opt.groups),n(ins.at(0)->t.mcgrd),na(size_t(n)*ins.at(0)->t.nbins()),
       nc(size_t(n)*tabs.at(0)->base.ncols_dev),stride(product(na+nc,B)),data(B),stops(B,opt.K),plan(planned) {
    if(opt.group_map) {
      group_map_owned.assign(opt.group_map,opt.group_map+B);
      opt.group_map=group_map_owned.data();
    }
    require(B>0&&int(tabs.size())==B&&(G==1||G==B)&&na<=INT32_MAX&&nc<=INT32_MAX,"batch dimensions");
    auto& b=*tabs[0];
    auto& t=ins[0]->t;
    require(opt.K<=t.itermx&&b.t.max_sector_dirs>0&&b.t.max_sector_dirs<=t.mdc,"solver dimensions");
    Linearization lin; lin.mode=opt.mode;
    admission=lin.status(t.iquad,t.iwind);
    if(admission!=SWG_ADJ_OK) return;
    for(int k:{1,2}) {
      auto mp=m1pos_iter_params(b,k,0,true);
      ensure(mp.iwind!=2||!mp.limiter,Status::unsupported,"combined WINDP3 and PHILIM");
    }
    require((opt.roi||!loss.empty())&&loss.size()<=INT32_MAX,"missing seeds");
    seeds=int(loss.size());
    for(auto seed:loss) {
      check_node(b,seed.at);
      require(std::isfinite(seed.weight)&&std::isfinite(real(seed.weight)),"invalid seed");
      real f;
      try { node_column(b,seed.at.q,f,conv); }
      catch(const Nondiff&) { admission=SWG_ADJ_E_NONDIFF; return; }
    }
    for(int j=1;j<B;++j) {
      auto& ub=*tabs[j];
      auto& vt=ins[j]->t;
      require((G==1||(ub.sched_token==b.sched_token&&b.sched_token))&&vt.mcgrd==n&&
              vt.mxc==t.mxc&&vt.myc==t.myc&&vt.mdc==t.mdc&&vt.msc==t.msc&&vt.icond==t.icond&&
              ub.ws_reals==b.ws_reals&&ub.t.max_sector_dirs==b.t.max_sector_dirs&&
              ub.precor==b.precor&&projection_tables(*ins[j],ub)==projection_tables(*ins[0],b)&&
              opt.K<=vt.itermx&&!std::memcmp(&b.base,&ub.base,sizeof(b.base))&&
              !std::memcmp(&b.t.params,&ub.t.params,sizeof(b.t.params))&&
              std::equal(t.kgrpnt,t.kgrpnt+size_t(t.mxc)*t.myc,vt.kgrpnt),"incompatible batch");
      if(G==1) require(ub.dep2==b.dep2&&ub.frcoef==b.frcoef,"group depth mismatch");
    }
    init_native(ins,tabs,false);
    init_untaped_meta(loss,conv);
    resident_ready=false;
    check(cudaStreamSynchronize(dispatch.stream));
  }

  bool try_update_forward(const std::vector<const M1PosInput*>& ins,
                          const std::vector<const M1PosTables*>& tabs,
                          bool depth_changed,bool wind_changed,bool ac2_changed,
                          std::string* why) {
    if(admission!=SWG_ADJ_OK||int(ins.size())!=B||int(tabs.size())!=B||!create_b) return false;
    auto& cb=*create_b;
    for(int j=0;j<B;++j) {
      auto& ub=*tabs[j];
      auto& vt=ins[j]->t;
      if(vt.mcgrd!=n||vt.mdc!=cb.t.mdc||vt.msc!=cb.t.msc||vt.icond!=cur_in->t.icond||
         ub.ws_reals!=cb.ws_reals||ub.t.max_sector_dirs!=cb.t.max_sector_dirs||
         ub.precor!=cb.precor||projection_tables(*ins[j],ub)!=create_zero||
         std::memcmp(&cb.base,&ub.base,sizeof(cb.base))!=0||
         std::memcmp(&cb.t.params,&ub.t.params,sizeof(cb.t.params))!=0) return false;
      if(G==1&&j>0&&(ub.dep2!=tabs[0]->dep2||ub.frcoef!=tabs[0]->frcoef)) return false;
    }
    if(depth_changed) {
      if(G==1) {
        if(!ex->upload_depth_slot(0,*tabs[0],why)) return false;
      } else {
        for(int j=0;j<B;++j) if(!ex->upload_depth_slot(j,*tabs[j],why)) return false;
      }
    }
    if(cb.base.iwind&&(wind_changed||depth_changed)) {
      for(int j=0;j<B;++j) if(!ex->upload_forcing(j,tabs[j]->forcing,why)) return false;
    }
    if(ac2_changed||depth_changed||wind_changed) {
      for(int j=0;j<B;++j) initial[j]=make_start_state(*ins[j],*tabs[j]);
    }
    cur_in=ins[0];
    cur_b=tabs[0];
    ready=false; consumed=false;
    return true;
  }

  bool sync_resident(const std::vector<cpu::Request>& q) {
    if(admission!=SWG_ADJ_OK||int(q.size())!=B||!create_b) return false;
    check_batch_models(q);
    if(admission!=SWG_ADJ_OK) return false;
    auto& m0=q[0].model;
    if(m0.b.t.max_width!=create_b->t.max_width||
       m0.b.ws_reals!=create_b->ws_reals||
       m0.b.t.max_sector_dirs!=create_b->t.max_sector_dirs||
       std::memcmp(&m0.b.base,&create_b->base,sizeof(create_b->base))!=0) return false;
    auto np=footprint(m0,B,seeds,opt);
    if(np.resident!=bytes||np.pinned!=pinned||np.forward!=plan.forward) return false;
    std::vector<cpu::Request> copy(q);
    requests.swap(copy);
    cur_m=&requests[0].model;
    cur_in=&cur_m->in;
    cur_b=&cur_m->b;
    if(!resident_ready) {
      // Release tiny untaped metadata buffer FIRST so peak VRAM <= plan.device_bytes.
      untaped_mem.release();
      untaped_bytes=0;
      size_t available,total;
      check(cudaMemGetInfo(&available,&total));
      ensure(available>=bytes,Status::oom,"insufficient free device memory");
      mem.allocate(bytes,pinned);
      resident_ready=true;
    }
    upload_resident();
    ready=false; consumed=false;
    return true;
  }

  void layout(Layout& l) {
    auto& m=*cur_m;
    // Phase 1: all uninitialized device regions (zero host-staging traffic).
    tape=l.take<real>(product(stride,schedule.device_slots()+1));
    end=read(slot(schedule.device_slots()));
    std::vector<Slot> fields(product(size_t(m.b.t.max_width),B));
    for(auto& z:fields) z=l.scratch(m.b);
    size_t max_tasks=0;
    for(int s=0;s<4;++s) max_tasks=std::max(max_tasks,size_t(m.b.t.exec_sched[s].ntasks));
    q_state.slot=l.take<int32_t>(product(max_tasks,B));
    q_state.indeg=l.take<int32_t>(product(max_tasks,B));
    reset=l.plan.arena;
    q_state.ctl=l.take<int32_t>(8);
    depth=l.take<Acc>(size_t(G)*n);
    counters=l.take<Counts>(B);
    for(int j=0;j<B;++j) {
      auto& d=data[j];
      d={};
      if(l.base) d.counts=counters+j;
      d.output=l.take<real>(seeds);
      d.bc=l.take<real>(requests[j].model.boundary.size()*m.t.nbins());
      d.totals=l.take<Acc>(6);
      d.previous=l.take<Acc>(n); d.increment=l.take<Acc>(n);
      auto& v=d.bars;
      v.x={l.take<real>(na),l.take<real>(nc)};
      size_t nm=size_t(n)*m.t.msc;
      int W=m.b.t.max_sector_dirs;
      v.R=l.take<real>(nm*W);
      v.P=m.t.icond!=4?l.take<real>(nm*W):nullptr;
      v.guards=l.take<int>(nm);
      for(auto ptr:{&v.k,&v.cg,&v.s2,&v.facb,&v.gx,&v.gy}) *ptr=l.take<Acc>(nm);
      v.lta=m.b.base.itriad==1?l.take<Acc>(nm*2):nullptr;
      d.lta_k=v.lta?l.take<Acc>(nm):nullptr;
      v.param=l.take<Param>(n);
    }
    reset_bytes=l.plan.arena-reset;
    // Phase 2: all host-initialized arrays contiguous for single-shot staged async H2D.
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
    for(int s=0;s<4;++s) {
      auto& e=m.b.t.exec_sched[s];
      auto& r=m.dag[s];
      fwd_q[s]={l.copy(e.indeg),l.copy(e.roots),l.copy(e.succ_ptr),l.copy(e.succ),e.ntasks,int32_t(e.roots.size())};
      rev_q[s]={l.copy(r.rev_indeg),l.copy(r.rev_roots),l.copy(r.rev_succ_ptr),l.copy(r.rev_succ),e.ntasks,int32_t(r.rev_roots.size())};
    }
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
    ensure(untaped||resident_ready,Status::internal,"taped forward without resident arena");
    ready=false; consumed=false; metrics.counts.assign(B,Counts{});
    reset_forward();
    M1PosSolveConfig cfg; cfg.force_iterations=opt.K;
    M1PosSolver solver(*cur_in,*cur_b,ex.get(),cfg,B);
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
    metrics.plan=plan.resident+plan.forward;
    metrics.allocated_bytes=(resident_ready?bytes:untaped_bytes)+after.arena_bytes;
    metrics.arena=resident_ready?(bytes+after.arena_bytes):metrics.allocated_bytes;
    metrics.pinned=resident_ready?pinned:0;
    require((resident_ready?metrics.arena==metrics.plan:metrics.arena<=metrics.plan)&&!metrics.late,"forward allocation");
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
      int s=i%4;
      auto& dag=cur_m->dag[s];
      if(!(i%4)) for(int c=0;c<data[0].ncols;++c) if((data[0].zero>>c)&1u) {
        if(opt.K) check(cudaMemset2DAsync(dst.col+c*n,nc*sizeof(real),0,n*sizeof(real),B,dispatch.stream));
        else for(int j=0;j<B;++j) if(i<data[j].steps)
          check(cudaMemsetAsync(dst.col+j*nc+c*n,0,n*sizeof(real),dispatch.stream));
      }
      bool fast=i<4?fast_first:fast_next;
      int w=fast?q_workers_fwd_fast[s]:q_workers_fwd[s];
      if(!l.permutation&&w>0&&fwd_q[s].ntasks>0) {
        dispatch.sweep_queue(l,q_state,fwd_q[s],w,false,fast);
        metrics.reverse_launches+=2;
      } else {
        for(int h=int(dag.ptr.size())-1;h>0;--h) {
          l.begin=dag.ptr[h-1]; l.width=dag.ptr[h]-l.begin;
          if(!l.width) continue;
          dispatch.level(l,false);
          ++metrics.reverse_launches;
        }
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
    // Zero-copy physical slot table for Tape::Binomial: {phys[0..c], spare}
    // is a permutation of {0..c+1} with phys[0]==0, protecting post_phys
    // without ever copying B*(na+nc) into slot(c+1).
    const int nphys=schedule.c+1;
    std::vector<int> phys(nphys);
    for(int k=0;k<nphys;++k) phys[k]=k;
    int spare=schedule.c+1;
    int post_phys=schedule.device_slots();
    Epoch post=end;
    auto need_increments=[&](int step) {
      if(step==0||step==4) return true;
      for(int j=0;j<B;++j) if(step==data[j].steps-4) return true;
      return false;
    };
    for(auto op:replay.actions) {
      if(op.first!=op.last) {
        int dst_slot=op.to,src_slot=op.from;
        if(opt.tape==Tape::Binomial) {
          if(phys[op.to]==post_phys) std::swap(phys[op.to],spare);
          dst_slot=phys[op.to];
          src_slot=phys[op.from];
        }
        auto dst=slot(dst_slot);
        copy(dst,read(slot(src_slot)));
        advance(l,dst,op.first,op.last);
#ifdef SWG_ADJ_TEST_BAD_SLOT
        check(cudaMemsetAsync(dst.a,0,B*na*sizeof(real),dispatch.stream));
#endif
        continue;
      }
      int i=op.first;
      l.step=i; l.post=post;
      int pre_phys=op.from;
      if(opt.tape==Tape::Pinned) {
        auto dst=slot(i%2);
        copy(dst,read(slot(op.from,true)),cudaMemcpyHostToDevice);
        l.pre=read(dst);
      } else {
        if(opt.tape==Tape::Binomial) pre_phys=phys[op.from];
        l.pre=read(slot(pre_phys));
      }
      int s=i%4;
      auto& dag=cur_m->dag[s];
      bool fast=i<4?fast_first:fast_next;
      int w=fast?q_workers_rev_fast[s]:q_workers_rev[s];
      if(!l.permutation&&w>0&&rev_q[s].ntasks>0) {
        dispatch.sweep_queue(l,q_state,rev_q[s],w,true,fast);
        metrics.reverse_launches+=2;
      } else {
        for(size_t h=1;h<dag.ptr.size();++h) {
          l.begin=dag.ptr[h-1]; l.width=dag.ptr[h]-l.begin;
          if(!l.width) continue;
          dispatch.level(l,true);
          ++metrics.reverse_launches;
        }
      }
      l.width=int(dag.boundary.size());
      dispatch.boundary(l);
      dispatch.check(l,false,!(i%4),blocks);
      metrics.reverse_launches+=1+(l.width>0);
      if(!(i%4)&&need_increments(i)) {
        dispatch.increments(device,cur_m->t.mxc*cur_m->t.myc,i);
        metrics.reverse_launches+=2;
      }
      post=l.pre;
      if(opt.tape==Tape::Binomial) post_phys=pre_phys;
    }
    dispatch.finish_tables(device,cur_m->t.mxc*cur_m->t.myc,n,G,depth);
    metrics.reverse_launches+=3;
    if(opt.roi) {
      dispatch.publish(device,n,cur_m->t.nbins(),G,outputs);
      metrics.reverse_launches+=2;
    }
    check(cudaGetLastError());
    check(cudaStreamSynchronize(dispatch.stream));
    metrics.backward_ms=elapsed(start);
    auto ctl=host(q_state.ctl,8);
    ensure(ctl[4]==0&&rq_final_ok(ctl.data(),ctl[6],ctl[7]),Status::internal,"ready-queue invariant failed");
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
      auto bc=host(d.bc,size_t(d.nbpt)*cur_m->t.nbins());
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
Engine::Engine(const std::vector<const M1PosInput*>& ins,const std::vector<const M1PosTables*>& tabs,
               const std::vector<cpu::Seed>& loss,Convention conv,const Footprint& planned,Options opt)
    :impl(std::make_unique<Impl>(ins,tabs,loss,conv,planned,opt)) {}
Engine::~Engine()=default;
bool Engine::has_resident() const { return impl->resident_ready; }
bool Engine::try_update_forward(const std::vector<const M1PosInput*>& ins,
                                const std::vector<const M1PosTables*>& tabs,
                                bool depth_changed,bool wind_changed,bool ac2_changed,std::string* why) {
  return impl->try_update_forward(ins,tabs,depth_changed,wind_changed,ac2_changed,why);
}
bool Engine::sync_resident(const std::vector<cpu::Request>& q) {
  return impl->sync_resident(q);
}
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
  cpu::X x(*impl->cur_b);
  auto& err=impl->err;
  require(impl->ex->download_state(j,x.a.data(),nullptr,nullptr,&err)&&
          impl->ex->download_m1cols(j,x.col.data(),&err),err);
  return x;
}
#ifdef SWG_ADJ_TEST
Result Engine::local(const cpu::X& start,const cpu::X& end,int step) {
  auto& x=*impl;
  require(x.admission==SWG_ADJ_OK&&x.resident_ready&&x.B==1&&x.cur_m->dag[0].order.size()==1&&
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
  job.width=int(x.cur_m->dag[0].boundary.size());
  x.dispatch.boundary(job);
  x.dispatch.finish_tables(x.device,x.cur_m->t.mxc*x.cur_m->t.myc,x.n,1,x.depth);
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
