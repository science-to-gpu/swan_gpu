#include "adjoint/cuda/kernels.h"
#include "adjoint/cuda/visit.cuh"
#include "adjoint/cuda/terminal.cuh"
#include "adjoint/cuda/tables.cuh"
#include "sched/ready_queue.h"
#include <algorithm>

namespace swg::adj::gpu {
namespace {
enum : int32_t { kCtlFailures = 4, kCtlFirstError = 5, kCtlExpect = 6, kCtlWorkers = 7, kCtlWords = 8 };
constexpr int32_t kRqErrCounts = 100;

#pragma nv_diag_suppress 20305
struct DevAtomics {
  __device__ static int32_t fetch_add_relaxed(int32_t* p,int32_t v) { return __nv_atomic_fetch_add(p,v,__NV_ATOMIC_RELAXED,__NV_THREAD_SCOPE_DEVICE); }
  __device__ static int32_t fetch_sub_acq_rel(int32_t* p,int32_t v) { return __nv_atomic_fetch_sub(p,v,__NV_ATOMIC_ACQ_REL,__NV_THREAD_SCOPE_DEVICE); }
  __device__ static int32_t load_acquire(int32_t* p) { return __nv_atomic_load_n(p,__NV_ATOMIC_ACQUIRE,__NV_THREAD_SCOPE_DEVICE); }
  __device__ static int32_t load_relaxed(int32_t* p) { return __nv_atomic_load_n(p,__NV_ATOMIC_RELAXED,__NV_THREAD_SCOPE_DEVICE); }
  __device__ static void store_release(int32_t* p,int32_t v) { __nv_atomic_store_n(p,v,__NV_ATOMIC_RELEASE,__NV_THREAD_SCOPE_DEVICE); }
  __device__ static void store_relaxed(int32_t* p,int32_t v) { __nv_atomic_store_n(p,v,__NV_ATOMIC_RELAXED,__NV_THREAD_SCOPE_DEVICE); }
};
} // namespace

__device__ inline Epoch offset_case(Epoch x,const Launch& l,int c) {
  return {x.a+size_t(c)*l.na,x.col+size_t(c)*l.nc};
}
__device__ inline Epoch offset(Epoch x,const Launch& l) {
  return offset_case(x,l,int(blockIdx.y));
}

// ADR-0009 §2.3. One block per task, one stream per DAG. Forward
// recomputation visits the certified levels in reverse of reverse order.
// Place the loop-carried operands in shared memory when the device
// permits it. The global slot remains a shape-independent fallback.
template<class T> __device__ bool stage(T*& ptr,size_t n,char*& free,size_t& left) {
  size_t need=(n*sizeof(T)+15)&~size_t(15);
  if(left>=need) {
    ptr=reinterpret_cast<T*>(free);
    free+=need; left-=need;
    return true;
  }
  return false;
}
template<bool Backward,bool Fast=false>
__device__ inline void run_task(const Launch& l,int c,int j,const Slot& slot,char* storage,size_t bytes) {
  BlockLane lane;
  int s=l.step%4;
  const auto& a=l.cases[c];
  if(l.step>=a.steps) return;
  auto& graph=a.graph[s];
  auto& z=*reinterpret_cast<Slot*>(storage);
  static_assert(sizeof(Slot)%sizeof(unsigned)==0);
  lane.for_bins(sizeof(Slot)/sizeof(unsigned),[&](int i) {
    reinterpret_cast<unsigned*>(&z)[i]=reinterpret_cast<const unsigned*>(&slot)[i];
  });
  lane.barrier();
  auto& g=graph.geom[j];
  auto& st=graph.state[j];
  int p=g.k[0]-1;
  bool cold=l.step<4&&a.icond!=4;
  auto& mp=l.step<4?a.first:a.next;
  if(lane.leader()) {
    size_t hdr=(sizeof(Slot)+15)&~size_t(15);
    char* base=storage+hdr;
    size_t left=bytes>hdr?bytes-hdr:0;
    // Persistent SMEM allocations across all phases of replay + reverse.
    stage(z.f,z.nf,base,left);
    stage(z.old,z.nb,base,left);
    if constexpr(Backward) {
      stage(z.bo,z.nb,base,left);
      stage(z.partial,z.nf,base,left);
    }
    stage(z.col,a.ncols,base,left);
    stage(z.mask,z.nd,base,left);
    // Overlay region:
    //  - Backward: {rows, tmp, solved/bcad} live through transport, dead before
    //    dia_bar where z.bwork reuses the exact same region. z.bcg/z.bk are only
    //    live in gather_cta (before replay writes z.tmp) and sources/dcta_bar
    //    (after dia_bar/transport are dead), so they safely alias z.tmp!
    //  - Forward: z.partial is only live in moments(); {rows, work} reuse it.
    if constexpr(!Backward) {
      if(stage(z.solved,z.nb,base,left)) z.predicted=z.solved;
    }
    char* ovl=base;
    size_t ovl_left=left;
    if constexpr(!Backward) {
      char* pb=ovl; size_t pl=ovl_left;
      stage(z.partial,z.nf,pb,pl);
    }
    stage(z.rows,z.W*z.nf,base,left);
    if constexpr(Backward) {
      if(stage(z.tmp,z.W*z.nf,base,left)) {
        // z.W*z.nf*sizeof(Shift) >= 12*nf bytes >= 8*nf bytes for bcg+bk
        z.bcg=reinterpret_cast<real*>(z.tmp);
        z.bk=z.bcg+z.nf;
      }
      if(stage(z.solved,z.nb,base,left)) z.bcad=z.solved;
      if(mp.iquad==2&&!(st.flags&(kTDry|kTNoUpwind|kTNoBins))) {
        auto sg=snl2_compact_geom(mp.snl2,z.nd);
        int N=st.idcmax-st.idcmin+1,ns=N+2*sg.maxd,nu=ns+2*sg.maxd;
        size_t nbw=size_t(z.nf)*N+6*size_t(ns)*mp.snl2.ischg+size_t(nu)*mp.snl2.ishgh;
        size_t bneed=(nbw*sizeof(real)+15)&~size_t(15);
        if(ovl_left>=bneed) {
          z.bwork=reinterpret_cast<real*>(ovl);
          size_t used=size_t(base-ovl);
          if(bneed>used) {
            size_t extra=bneed-used;
            base+=extra; left-=extra;
          }
        }
      }
      stage(z.br,z.W*z.nf,base,left);
    }
    if(mp.iquad==2&&mp.itriad!=1) {
      size_t nw=size_t(snl2_compact_scratch_reals(mp.snl2,z.nd));
      stage(z.work,nw,base,left);
    }
    if constexpr(Backward) stage(z.predicted,z.nb,base,left);
  }
  lane.barrier();
  Epoch pre=offset_case(l.pre,l,c),post=offset_case(l.post,l,c);
  if constexpr(Backward) {
    gather_cta(a,z,graph,post,p,cold);
    lane.barrier();
  }
  bool dry=st.flags&kTDry;
  bool run=!(st.flags&(kTDry|kTNoUpwind|kTNoBins));
  if(run) replay<Backward,Fast>(a,z,mp,g,st,s,cold,pre,post);
  if constexpr(Backward) {
    lane.for_bins(z.nb,[&](int k) {
      size_t off=size_t(p)*z.nb+k;
      real v=run?output<Fast>(a,z,mp,p,k/z.nd,k%z.nd,st.idcmin,st.idcmax):(dry?0.f:pre.a[off]);
      verify(*a.counts,v,post.a[off]);
      if(dry) a.bars.x.a[off]=0;
    });
  } else {
    const bool inplace=(l.dest.a==l.pre.a);
    if(run&&inplace&&!z.capped&&mp.iwind!=2) {
      int L=st.idcmin,N=st.idcmax-L+1;
      lane.for_bins(z.nf*N,[&](int idx) {
        int i=idx/N,r=idx%N,d=dir(L,r,z.nd);
        size_t off=size_t(p)*z.nb+i*z.nd+d;
        l.dest.a[size_t(c)*l.na+off]=output<Fast>(a,z,mp,p,i,d,L,st.idcmax);
      });
    } else if(!inplace||run||dry) {
      lane.for_bins(z.nb,[&](int k) {
        size_t off=size_t(p)*z.nb+k;
        l.dest.a[size_t(c)*l.na+off]=run?output<Fast>(a,z,mp,p,k/z.nd,k%z.nd,st.idcmin,st.idcmax):(dry?0.f:pre.a[off]);
      });
    }
  }
  lane.for_bins(a.ncols,[&](int col) {
    int off=col*a.npoint+p;
    bool zero=(dry&&col==kColHS)||(!s&&((a.zero>>col)&1u));
    real v=run?z.col[col]:(zero?0.f:pre.col[off]);
    if constexpr(Backward) {
      verify(*a.counts,v,post.col[off]);
      if(dry&&col==kColHS) a.bars.x.col[off]=0;
    } else l.dest.col[size_t(c)*l.nc+off]=v;
  });
  if constexpr(Backward) {
    lane.barrier();
    if(run) reverse<Fast>(a,z,mp,graph,g,st,s,cold,post);
  }
}
template<bool Backward>
__global__ void visit(Launch l,size_t bytes) {
  int c=int(blockIdx.y);
  int s=l.step%4;
  const auto& a=l.cases[c];
  if(l.step>=a.steps) return;
  auto& graph=a.graph[s];
  int x=int(blockIdx.x);
  if(l.permutation) {
    unsigned h=l.permutation*2654435761u+unsigned(l.begin)*2246822519u;
    if(h&1) x=l.width-1-x;
    x=int((unsigned(x)+(h>>1))%unsigned(l.width));
  }
  int j=graph.order[l.begin+x];
  extern __shared__ __align__(16) char storage[];
  run_task<Backward>(l,c,j,l.slots[size_t(c)*gridDim.x+blockIdx.x],storage,bytes);
}
__global__ void queue_seed_kernel(int32_t* ctl,int32_t* slot,int32_t* indeg,const int32_t* indeg0,
                                  const int32_t* roots,int32_t nroots,int32_t ntasks,int32_t nactive,int32_t workers) {
  const int64_t n=int64_t(ntasks)*int64_t(nactive);
  const int64_t i=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;
  if(i<n) {
    indeg[i]=indeg0[i%ntasks];
    slot[i]=rq_seed_slot(int32_t(i),roots,nroots,ntasks,nactive);
  }
  if(i==0) {
    if(ctl[kCtlExpect]>=0&&!rq_final_ok(ctl,ctl[kCtlExpect],ctl[kCtlWorkers])) {
      ctl[kCtlFailures]+=1;
      if(ctl[kCtlFirstError]==0) ctl[kCtlFirstError]=(ctl[kRqError]!=kRqOk)?ctl[kRqError]:kRqErrCounts;
    }
    ctl[kRqHead]=0;
    ctl[kRqTail]=nroots*nactive;
    ctl[kRqDone]=0;
    ctl[kRqError]=kRqOk;
    ctl[kCtlExpect]=int32_t(n);
    ctl[kCtlWorkers]=workers;
  }
}
// Persistent ADR-0001 ready-queue sweep kernel: one launch per sweep for
// both forward recomputation and reverse pullback, strictly bit-exact with
// level execution while eliminating inter-level barriers and tail waves.
template<bool Backward,bool Fast=false>
__global__ void visit_queue(Launch l,QueueState qs,QueueSweep sw,int32_t n,size_t bytes) {
  extern __shared__ __align__(16) char storage[];
  constexpr size_t qhdr=(16+sizeof(RqWorker)+15)&~size_t(15);
  BlockLane lane;
  if(lane.leader()) *reinterpret_cast<RqWorker*>(storage+16)=RqWorker{};
  lane.barrier();
  for(;;) {
    if(lane.leader()) {
      RqShared q{qs.ctl,qs.slot,qs.indeg,sw.indeg0,sw.succ_ptr,sw.succ,sw.ntasks,n,63,1<<29,0};
      auto* swk=reinterpret_cast<RqWorker*>(storage+16);
      RqWorker w=*swk;
      int32_t r;
      do {
        r=rq_step<DevAtomics>(w,q);
      } while(r==kRqStepAgain||r==kRqStepIdle);
      *swk=w;
      *reinterpret_cast<int32_t*>(storage)=(r==kRqStepRun)?w.inst:-1;
    }
    lane.barrier(); // broadcast s_cmd and publish leader's load_acquire to all threads
    const int32_t inst=*reinterpret_cast<const int32_t*>(storage);
    if(inst<0) break;
    const int32_t c=inst/sw.ntasks;
    const int32_t j=inst-c*sw.ntasks;
    run_task<Backward,Fast>(l,c,j,l.slots[blockIdx.x],storage+qhdr,bytes>qhdr?bytes-qhdr:0);
    lane.barrier(); // join all global writes before queue arrival/publication
  }
}
__global__ void unvisited(Launch l) {
  const auto& a=l.cases[blockIdx.y];
  if(l.step>=a.steps) return;
  auto& g=a.graph[l.step%4];
  int p=g.boundary[blockIdx.x];
  BlockLane{}.for_bins(a.msc,[&](int i){
    gather(a,g,offset(l.post,l),p,i,l.step<4&&a.icond!=4,true);
  });
}

void Dispatch::level(Launch job,bool backward) const {
  dim3 grid(job.width,batch);
  size_t sm=backward?shared:shared_fwd;
  if(backward) visit<true><<<grid,threads,sm,stream>>>(job,sm);
  else visit<false><<<grid,threads,sm,stream>>>(job,sm);
}
int Dispatch::queue_workers(int max_slots,int ntasks,int sm_count,bool backward,bool fast) const {
  if(ntasks<=0||max_slots<=0||sm_count<=0) return 0;
  size_t sm=backward?shared:shared_fwd;
  int occ=0;
  cudaError_t rc=backward
    ?(fast?cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ,visit_queue<true,true>,threads,sm)
          :cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ,visit_queue<true,false>,threads,sm))
    :(fast?cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ,visit_queue<false,true>,threads,sm)
          :cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ,visit_queue<false,false>,threads,sm));
  if(rc!=cudaSuccess||occ<=0) return 0;
  int64_t total=int64_t(batch)*ntasks;
  int64_t cap=std::min<int64_t>({int64_t(max_slots),int64_t(sm_count)*occ,total});
  return int(cap);
}
void Dispatch::sweep_queue(Launch job,QueueState q,QueueSweep sw,int workers,bool backward,bool fast) const {
  if(sw.ntasks<=0||workers<=0) return;
  size_t sm=backward?shared:shared_fwd;
  int32_t n=batch*sw.ntasks;
  int seed_blocks=(n+255)/256;
  queue_seed_kernel<<<seed_blocks,256,0,stream>>>(q.ctl,q.slot,q.indeg,sw.indeg0,sw.roots,sw.nroots,sw.ntasks,batch,workers);
  if(backward) {
    if(fast) visit_queue<true,true><<<workers,threads,sm,stream>>>(job,q,sw,n,sm);
    else visit_queue<true,false><<<workers,threads,sm,stream>>>(job,q,sw,n,sm);
  } else {
    if(fast) visit_queue<false,true><<<workers,threads,sm,stream>>>(job,q,sw,n,sm);
    else visit_queue<false,false><<<workers,threads,sm,stream>>>(job,q,sw,n,sm);
  }
}
void Dispatch::boundary(Launch job) const {
#ifdef SWG_ADJ_TEST_NO_BOUNDARY
  (void)job;
#else
  if(job.width) unvisited<<<dim3(job.width,batch),threads,0,stream>>>(job);
#endif
}
void Dispatch::seed(Launch job,int n,IO io,bool output) const {
  dim3 grid((n+threads-1)/threads,batch);
  if(io.view[9].ptr) spectrum<<<grid,threads,0,stream>>>(job.cases,job.post,job.na,io.view[9],output);
  if(output) terminal<true><<<grid,threads,0,stream>>>(job.cases,job.post,job.na,job.nc,io);
  else terminal<false><<<grid,threads,0,stream>>>(job.cases,job.post,job.na,job.nc,io);
}
void Dispatch::increments(const Data* cases,int cells,int step) const {
  finish<true><<<dim3((cells+threads-1)/threads,batch),threads,0,stream>>>(cases,cells,step);
  tail<<<dim3(1,batch),1,0,stream>>>(cases,step);
}
void Dispatch::check(Launch job,bool last,bool project,int blocks) const {
  norm<<<dim3(blocks,batch),threads,0,stream>>>(job.cases,job.pre,job.na,job.nc,last,project,job.step);
}
// Final scalar reductions use the canonical wet-point index, as does WLEV.
// Compact the prescribed spectra in first-occurrence BGRIDP order.
__global__ void pack(const Data* cases) {
  const auto& a=cases[blockIdx.y];
  int index=int(blockIdx.x*blockDim.x+threadIdx.x);
  int nb=a.msc*a.mdc;
  if(!index) {
    Acc cf=0,alpha=0,gamma=0,wlev=0,wx=0,wy=0;
    for(int p=1;p<a.npoint;++p) {
      auto& v=a.bars.param[p];
      wx+=v.wx; wy+=v.wy;
      cf+=v.cf; alpha+=v.alpha; gamma+=v.gamma; wlev+=v.depth;
    }
    a.totals[4]=wx; a.totals[5]=wy;
    a.totals[0]=cf; a.totals[1]=wlev; a.totals[2]=alpha; a.totals[3]=gamma;
    if(!isfinite(cf)||!isfinite(alpha)||!isfinite(gamma)||!isfinite(wlev)) add(a.counts->invalid);
  }
  // SNEXTI overwrites the hotfile on each distinct BGRIDP row.
  for(int j=index;j<a.nbpt*nb;j+=int(blockDim.x*gridDim.x)) {
    auto& hot=a.bars.x.a[a.boundary[j/nb]*nb+j%nb];
    a.bc[j]=hot;
#ifndef SWG_ADJ_TEST_BGRIDP_LEAK
    if(a.icond==4) hot=0;
#endif
  }
  if(a.icond==4) for(int j=index;j<nb;j+=int(blockDim.x*gridDim.x)) a.bars.x.a[j]=0;
}

void Dispatch::finish_tables(const Data* cases,int cells,int n,int groups,Acc* depths) const {
  finish<false><<<dim3((cells+threads-1)/threads,batch),threads,0,stream>>>(cases,cells,0);
  pack<<<dim3((n+threads-1)/threads,batch),threads,0,stream>>>(cases);
  combine<<<dim3((n+threads-1)/threads,groups),threads,0,stream>>>(cases,batch,groups,n,depths);
}
// SoA writes go directly into the caller's device tensors. Group sums
// have one owner per output element and visit logical cases in ascending order.
__global__ void export_groups(const Data* cases,int B,int n,IO out) {
  int p=int(blockIdx.x*blockDim.x+threadIdx.x),g=int(blockIdx.y);
  if(p>=n) return;
  Acc dep=0,cf=0,alpha=0,gamma=0,wlev=0;
  int owner=0;
  for(int j=0;j<B;++j) if(cases[j].group==g) {
    owner=j;
    auto& a=cases[j];
    dep+=a.bars.param[p].depth;
    if(out.spatial_friction) cf+=a.bars.param[p].friction;
    if(!p) {
      if(!out.spatial_friction) cf+=a.totals[0];
      wlev+=a.totals[1]; alpha+=a.totals[2]; gamma+=a.totals[3];
    }
  }
  auto& stats=*cases[owner].counts;
  size_t o=size_t(g)*n+p;
  store(out.view[0],o,dep,stats);
  if(out.spatial_friction||!p) store(out.view[2],out.spatial_friction?o:g,cf,stats);
  if(!p) {
    store(out.view[1],g,wlev,stats);
    store(out.view[6],2*g,alpha,stats); store(out.view[6],2*g+1,gamma,stats);
  }
}
__global__ void export_cases(const Data* cases,int n,int nb,IO out) {
  auto& a=cases[blockIdx.y];
  auto& stats=*a.counts;
  size_t p=size_t(blockIdx.x)*blockDim.x+threadIdx.x,j=blockIdx.y;
  if(p<size_t(n)&&out.spatial_wind) {
    store(out.view[3],2*j*n+p,a.bars.param[p].wx,stats);
    store(out.view[3],(2*j+1)*n+p,a.bars.param[p].wy,stats);
  } else if(!p&&!out.spatial_wind) {
    store(out.view[3],2*j,a.totals[4],stats); store(out.view[3],2*j+1,a.totals[5],stats);
  }
  if(out.view[4].ptr) for(size_t i=p;i<size_t(a.nbpt)*nb;i+=blockDim.x*gridDim.x)
    store(out.view[4],j*a.nbpt*nb+i,a.bc[i],stats);
  if(out.view[5].ptr) for(size_t i=p;i<size_t(n)*nb;i+=blockDim.x*gridDim.x)
    store(out.view[5],j*n*nb+i,a.bars.x.a[i],stats);
}
void Dispatch::publish(const Data* cases,int n,int nb,int groups,IO out) const {
  int blocks=(n+threads-1)/threads;
  export_groups<<<dim3(blocks,groups),threads,0,stream>>>(cases,batch,n,out);
  export_cases<<<dim3(blocks,batch),threads,0,stream>>>(cases,n,nb,out);
}
#ifdef SWG_ADJ_TEST
// Use a normal finite pivot and finite RHS, overflowing only w.
__global__ void overflow(Slot* slots,int* guards) {
  auto& z=slots[0];
  z.tmp[0]={0,1.e-10f,0};
  z.rows[0]={};
  z.br[0]={0,0,0,0,1.e35f};
  z.bo[0]=0;
  shifted(z.rows,z.tmp,z.br,1,1,1,z.bo,guards,0);
}
void guard_test(cudaStream_t stream,Slot* slots,int* guards) {
  overflow<<<1,1,0,stream>>>(slots,guards);
}
#endif
} // namespace swg::adj::gpu
