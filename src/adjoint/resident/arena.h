#pragma once
#include "adjoint/resident/view.h"
#include "adjoint/contract/plan.h"
#include <cuda_runtime_api.h>

namespace swg::adj::gpu {
inline void check(cudaError_t status) {
  if(status!=cudaSuccess) throw Failure(status==cudaErrorMemoryAllocation?Status::oom:Status::cuda,cudaGetErrorString(status));
}
struct Memory {
  void* device=nullptr;
  void* pinned=nullptr;
  void release() {
    if(device) { cudaFree(device); device=nullptr; }
    if(pinned) { cudaFreeHost(pinned); pinned=nullptr; }
  }
  ~Memory() { release(); }
  void allocate(size_t size,size_t spill) {
    release();
    check(cudaMalloc(&device,size));
    if(spill) check(cudaHostAlloc(&pinned,spill,cudaHostAllocDefault));
  }
};
// Execute the same layout twice. The dry run resolves all sizes. The
// materializing run must consume exactly that byte count.
struct Layout {
  Plan plan;
  char* base;
  size_t limit;
  std::vector<char>* stage=nullptr;
  size_t stage_lo=SIZE_MAX,stage_hi=0;
  explicit Layout(void* ptr=nullptr,size_t bytes=0,std::vector<char>* host_stage=nullptr)
      :base(static_cast<char*>(ptr)),limit(bytes),stage(host_stage) {}
  template<class T> T* take(size_t n,const T* init=nullptr) {
    if(!n) return nullptr;
    auto offset=plan.arena;
    plan.add("resident",n,sizeof(T));
    if(!base) return nullptr;
    require(plan.arena<=limit,"resident arena overflow");
    auto out=reinterpret_cast<T*>(base+offset);
    if(init) {
#ifdef SWG_ADJ_TEST_HOST_REPLAY
      std::memcpy(out,init,n*sizeof(T));
#else
      if(stage) {
        size_t len=n*sizeof(T);
        if(stage_lo==SIZE_MAX) stage_lo=offset;
        require(offset>=stage_lo,"non-monotonic staged layout");
        size_t rel=offset-stage_lo;
        if(rel+len>stage->size()) stage->resize(rel+len);
        std::memcpy(stage->data()+rel,init,len);
        stage_hi=std::max(stage_hi,offset+len);
      } else check(cudaMemcpy(out,init,n*sizeof(T),cudaMemcpyHostToDevice));
#endif
    }
    return out;
  }
  void flush(cudaStream_t stream) {
#ifndef SWG_ADJ_TEST_HOST_REPLAY
    if(stage&&stage_lo!=SIZE_MAX&&stage_hi>stage_lo) {
      check(cudaMemcpyAsync(base+stage_lo,stage->data(),stage_hi-stage_lo,cudaMemcpyHostToDevice,stream));
      check(cudaStreamSynchronize(stream));
      stage->clear();
      stage_lo=SIZE_MAX; stage_hi=0;
    }
#else
    (void)stream;
#endif
  }
  template<class T> const T* copy(const std::vector<T>& x) { return take(x.size(),x.data()); }
  Slot scratch(const M1PosTables& b) {
    Slot z{};
    z.nd=b.t.mdc; z.nf=b.t.msc; z.W=b.t.max_sector_dirs; z.nb=z.nd*z.nf;
    size_t m=z.nf,nb=z.nb,rows=m*z.W,work=b.ws_reals;
    z.mask=take<uint8_t>(z.nd);
    for(auto buf:{&z.predicted,&z.old,&z.solved,&z.cad,&z.bo,&z.bcad,&z.q0,&z.q1,
                  &z.sgn,&z.bp,&z.bn,&z.lim}) *buf=take<real>(nb);
    z.work=take<real>(work); z.tri=take<real>(work);
    z.col=take<real>(b.base.ncols_dev);
    z.terms=take<Bin>(nb); z.rows=take<Row<real>>(rows); z.tmp=take<Shift>(rows);
    z.f=take<Frequency>(m); z.br=take<RowBar<real>>(rows);
    z.diag=take<Diagnostic>(nb); z.steps=take<Step>(50);
    z.partial=take<Partial>(m);
    z.bk=take<real>(m); z.bcg=take<real>(m);
    auto& t=b.base.triad;
    z.aux=take<real>(2*std::max(m,size_t(std::max(t.lta_rows,0))));
    z.freq_ids=take<int32_t>(2*m);
    if(b.base.itriad==5) z.bq=take<real>((7+3*size_t(z.W))*size_t(t.msc4d));
    if(b.base.iquad==2) {
      auto g=snl2_compact_geom(b.base.snl2,z.nd);
      z.bwork=take<real>(rows+6*size_t(g.sa_rows)*g.sa_w+size_t(g.ue_rows)*g.ue_w);
    }
    return z;
  }
};
} // namespace swg::adj::gpu
