#include "adjoint/cuda/kernels.h"
#include "adjoint/cuda/visit.cuh"
#include "adjoint/cuda/terminal.cuh"
#include "adjoint/cuda/tables.cuh"

namespace swg::adj::gpu {
__device__ inline Epoch offset(Epoch x,const Launch& l) {
  return {x.a+blockIdx.y*l.na,x.col+blockIdx.y*l.nc};
}

// ADR-0009 §2.3. One block per task, one stream per DAG. Forward
// recomputation visits the certified levels in reverse of reverse order.
// Place the loop-carried operands in shared memory when the device
// permits it. The global slot remains a shape-independent fallback.
template<class T> __device__ void stage(T*& ptr,size_t n,char*& free,size_t& left) {
  size_t need=n*sizeof(T);
  if(left>=need) {
    ptr=reinterpret_cast<T*>(free);
    free+=need; left-=need;
  }
}
template<bool Backward>
__global__ void visit(Launch l,size_t bytes) {
  BlockLane lane;
  int s=l.step%4;
  const auto& a=l.cases[blockIdx.y];
  if(l.step>=a.steps) return;
  auto& graph=a.graph[s];
  extern __shared__ __align__(16) char storage[];
  auto& z=*reinterpret_cast<Slot*>(storage);
  auto& slot=l.slots[blockIdx.y*gridDim.x+blockIdx.x];
  static_assert(sizeof(Slot)%sizeof(unsigned)==0);
  lane.for_bins(sizeof(Slot)/sizeof(unsigned),[&](int i) {
    reinterpret_cast<unsigned*>(&z)[i]=reinterpret_cast<const unsigned*>(&slot)[i];
  });
  lane.barrier();
  if(lane.leader()) {
    char* base=storage+sizeof(Slot);
    size_t left=bytes-sizeof(Slot);
    stage(z.f,z.nf,base,left);
    stage(z.rows,z.W*z.nf,base,left);
    stage(z.partial,z.nf,base,left);
    stage(z.old,z.nb,base,left);
    if(Backward) {
      stage(z.bo,z.nb,base,left);
      stage(z.tmp,z.W*z.nf,base,left);
      stage(z.br,z.W*z.nf,base,left);
    }
    if(Backward) stage(z.bcad,z.nb,base,left);
    stage(z.cad,z.nb,base,left);
    stage(z.solved,z.nb,base,left);

    stage(z.col,a.ncols,base,left);
    stage(z.bcg,z.nf,base,left);
    stage(z.bk,z.nf,base,left);
    stage(z.mask,z.nd,base,left);
  }
  lane.barrier();
  int x=blockIdx.x;
  if(l.permutation) {
    unsigned h=l.permutation*2654435761u+unsigned(l.begin)*2246822519u;
    if(h&1) x=l.width-1-x;
    x=int((unsigned(x)+(h>>1))%unsigned(l.width));
  }
  int j=graph.order[l.begin+x];
  auto& g=graph.geom[j];
  auto& st=graph.state[j];
  int p=g.k[0]-1;
  bool cold=l.step<4&&a.icond!=4;
  auto& mp=l.step<4?a.first:a.next;
  Epoch pre=offset(l.pre,l),post=offset(l.post,l);
  if constexpr(Backward) {
    lane.for_bins(a.msc,[&](int i){ gather(a,graph,post,p,i,cold,false); });
    lane.barrier();
  }
  bool dry=st.flags&kTDry;
  bool run=!(st.flags&(kTDry|kTNoUpwind|kTNoBins));
  if(run) replay<Backward>(a,z,mp,g,st,s,cold,pre,post);
  lane.for_bins(z.nb,[&](int k) {
    size_t off=size_t(p)*z.nb+k;
    real v=run?output(a,z,mp,p,k/z.nd,k%z.nd,st.idcmin,st.idcmax):(dry?0.f:pre.a[off]);
    if constexpr(Backward) {
      verify(*a.counts,v,post.a[off]);
      if(dry) a.bars.x.a[off]=0;
    } else l.dest.a[blockIdx.y*l.na+off]=v;
  });
  lane.for_bins(a.ncols,[&](int c) {
    int off=c*a.npoint+p;
    bool zero=(dry&&c==kColHS)||(!s&&((a.zero>>c)&1u));
    real v=run?z.col[c]:(zero?0.f:pre.col[off]);
    if constexpr(Backward) {
      verify(*a.counts,v,post.col[off]);
      if(dry&&c==kColHS) a.bars.x.col[off]=0;
    } else l.dest.col[blockIdx.y*l.nc+off]=v;
  });
  if constexpr(Backward) {
    lane.barrier();
    if(run) reverse(a,z,mp,graph,g,st,s,cold,post);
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
  if(backward) visit<true><<<grid,threads,shared,stream>>>(job,shared);
  else visit<false><<<grid,threads,shared,stream>>>(job,shared);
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
