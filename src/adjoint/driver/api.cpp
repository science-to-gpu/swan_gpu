// ADR-0009 §§2.6, 5. Frozen v1 entry, shared by strict CPU and CUDA.
// Opaque handles are monotonically issued IDs, never caller-dereferenced pointers.
#include "adjoint/driver/lease.h"
#include <atomic>
#include <cstdio>
#include <map>
#include <mutex>

namespace swg::adj::driver {
namespace {
struct Engine {
  Deck deck;
  std::mutex mutex;
#ifdef SWG_ADJ_CUDA
  std::unique_ptr<CachedCuda> cache;
#endif
  std::map<SwgAdjLease*,std::unique_ptr<Lease>> leases;
  bool closed=false;
  explicit Engine(const Config& c):deck(c) {}
};
std::mutex registry_mutex;
std::map<SwgAdjEngine*,std::shared_ptr<Engine>> registry;
std::atomic<uintptr_t> next_handle{1};
thread_local char diagnostic[SWG_ADJ_DETAIL_LEN]{};
template<class Handle> Handle* issue() {
  auto id=next_handle.fetch_add(1);
  ensure(id&&id<UINTPTR_MAX/2,Status::internal,"handle exhaustion");
  return reinterpret_cast<Handle*>(id);
}
template<class F> int invoke(F fn) noexcept {
  auto fail=[](int code,const char* why) {
    std::snprintf(diagnostic,sizeof(diagnostic),"%s",why);
    return code;
  };
  try { fn(); return SWG_ADJ_OK; }
  catch(const Failure& e) { return fail(e.code,e.what()); }
  catch(const Nondiff& e) { return fail(SWG_ADJ_E_NONDIFF,e.what()); }
  catch(const cpu::NotCertified& e) { return fail(SWG_ADJ_E_CERTIFICATE,e.what()); }
  catch(const std::bad_alloc& e) { return fail(SWG_ADJ_E_OOM,e.what()); }
  catch(const std::overflow_error& e) { return fail(SWG_ADJ_E_UNSTABLE,e.what()); }
  catch(const std::exception& e) { return fail(SWG_ADJ_E_INTERNAL,e.what()); }
  catch(...) { return fail(SWG_ADJ_E_INTERNAL,"unknown exception"); }
}
template<class F> int locked(const SwgAdjEngine* handle,F fn) noexcept {
  return invoke([&]{
    std::shared_ptr<Engine> e;
    {
      std::lock_guard<std::mutex> guard(registry_mutex);
      auto it=registry.find(const_cast<SwgAdjEngine*>(handle));
      ensure(it!=registry.end(),Status::lease,"unknown engine");
      e=it->second;
    }
    std::lock_guard<std::mutex> guard(e->mutex);
    ensure(!e->closed,Status::lease,"closed engine");
    Device device(e->deck.cfg);
    fn(*e);
  });
}
void check_telemetry(const Config& cfg,const Record& rec) {
#ifdef SWG_ADJ_CUDA
  if(cfg.backend) for(auto p:{rec.status,rec.steps}) if(p) {
    cudaPointerAttributes a{};
    gpu::check(cudaPointerGetAttributes(&a,p));
    valid(a.type==cudaMemoryTypeHost,"CUDA telemetry requires pinned host storage");
  }
#else
  (void)cfg; (void)rec;
#endif
}
template<class Req> int execute(SwgAdjEngine* h,const Req* req,SwgAdjLease* lease,
                                SwgAdjLease** out,Receipt* receipt) noexcept {
  constexpr bool forward=std::is_same_v<Req,SwgAdjForwardRequest>;
  if(out) *out=nullptr;
  return locked(h,[&](Engine& e) {
    header(req);
    auto& r=*req;
    auto& deck=e.deck;
    auto& cfg=deck.cfg;
    const Tensor* dst;
    unsigned count,inputs;
    if constexpr(forward) {
      dst=r.outputs; count=r.n_outputs; inputs=r.n_params;
    } else {
      dst=r.grads; count=r.n_grads; inputs=r.n_cotangents;
    }
    valid(count<=16&&inputs<=16,"descriptor count");
    Receipt report;
    reset(report);
    report.mode_requested=r.mode; report.mode_executed=cfg.mode;
    report.stream_handle_observed=r.stream_handle;
    Record log{report,r.case_status,r.case_k,0};
    bool output_receipt=false;
    int rc=invoke([&]{
      if(receipt) { header(receipt); output_receipt=true; }
      valid(!r.flags&&!r.reserved0&&r.mode==cfg.mode,"request flags or mode");
      observables(r.obs_mask); parameters(r.param_mask);
      valid(!(r.obs_mask&~cfg.obs_mask)&&!(r.param_mask&~cfg.param_mask),"unconfigured mask");
      Spans spans;
      if constexpr(forward) {
        int B=r.batch_size,G=r.n_groups;
        valid(B>0&&B<=cfg.batch_size&&G>0&&G<=cfg.n_groups&&flag(r.retain_lease)&&(!r.retain_lease||out),
              "active shape or retain flag");
        supported(G==1||G==B,"v1 needs G=1 or G=B");
        Tensors params(deck,spans,r.params,inputs,r.param_mask,false,false,B,G);
        Tensors outputs(deck,spans,dst,count,r.obs_mask,true,true,B,G);
        spans.host(r.case_groups,B,false);
        log.B=B;
        check_telemetry(cfg,log);
        log.begin(spans,r.case_capacity);
        if(cfg.backend) {
          auto& plan=deck.plan;
          uint64_t copies=e.leases.size()+1;
          ensure((!cfg.vram_budget_bytes||plan.device_bytes<=cfg.vram_budget_bytes/copies)&&
                 (!cfg.host_budget_bytes||plan.host_pinned_bytes<=cfg.host_budget_bytes/copies),
                 Status::oom,"live leases exceed memory budget");
        }
        auto values=params.download(r.stream_handle);
#ifdef SWG_ADJ_CUDA
        std::unique_ptr<CachedCuda> reuse=cfg.backend?std::move(e.cache):nullptr;
        auto tape=std::make_unique<Lease>(deck,r,std::move(reuse));
#else
        auto tape=std::make_unique<Lease>(deck,r);
#endif
        tape->prepare(values,r.retain_lease);
        tape->forward(outputs,r.retain_lease,log);
        if(r.retain_lease) {
          auto id=issue<SwgAdjLease>();
          e.leases.emplace(id,std::move(tape));
          *out=id;
        }
#ifdef SWG_ADJ_CUDA
        else if(cfg.backend&&tape->recycle_ok&&tape->cached&&!e.cache) {
          e.cache=std::move(tape->cached);
        }
#endif
      } else {
        auto it=e.leases.find(lease);
        ensure(it!=e.leases.end(),Status::lease,"foreign or released lease");
        auto& tape=*it->second;
        valid(!(r.param_mask&~tape.params)&&!(r.obs_mask&~tape.obs)&&flag(r.release_lease),"lease mask or release flag");
        Tensors seeds(deck,spans,r.cotangents,inputs,r.obs_mask,true,false,tape.B,tape.G);
        Tensors gradients(deck,spans,dst,count,r.param_mask,false,true,tape.B,tape.G);
        log.B=tape.B;
        check_telemetry(cfg,log);
        log.begin(spans,r.case_capacity);
        tape.backward(seeds,gradients,log);
        if(r.release_lease) {
#ifdef SWG_ADJ_CUDA
          if(cfg.backend&&tape.recycle_ok&&tape.cached&&!e.cache) e.cache=std::move(tape.cached);
#endif
          e.leases.erase(it);
        }
      }
    });
    log.finish(rc);
    report.status=rc;
    if(rc) {
      scrub(cfg,dst,count,r.stream_handle);
      std::snprintf(report.detail,sizeof(report.detail),"%s",diagnostic);
    }
    if(output_receipt) *receipt=report;
    if(rc) throw Failure(Status(rc),report.detail);
  });
}
} // namespace
} // namespace swg::adj::driver

using namespace swg::adj::driver;
extern "C" {
uint32_t swg_adj_abi_version() { return SWG_ADJ_ABI_VERSION; }
const char* swg_adj_strerror(int32_t code) {
  switch(code) {
#define ADJ_ERROR(x) case x: return #x
    ADJ_ERROR(SWG_ADJ_OK);
    ADJ_ERROR(SWG_ADJ_E_INVALID);
    ADJ_ERROR(SWG_ADJ_E_ABI_MISMATCH);
    ADJ_ERROR(SWG_ADJ_E_UNSUPPORTED);
    ADJ_ERROR(SWG_ADJ_E_UNSTABLE);
    ADJ_ERROR(SWG_ADJ_E_NONDIFF);
    ADJ_ERROR(SWG_ADJ_E_NONFINITE);
    ADJ_ERROR(SWG_ADJ_E_OOM);
    ADJ_ERROR(SWG_ADJ_E_LEASE);
    ADJ_ERROR(SWG_ADJ_E_CUDA);
    ADJ_ERROR(SWG_ADJ_E_INTERNAL);
    ADJ_ERROR(SWG_ADJ_E_CERTIFICATE);
#undef ADJ_ERROR
    default: return "Unknown adjoint status";
  }
}
const char* swg_adj_last_error(const SwgAdjEngine*) { return diagnostic; }
int32_t swg_adj_default_config(Config* c,size_t size) {
  if(!c) return SWG_ADJ_E_INVALID;
  if(size!=sizeof(*c)) return SWG_ADJ_E_ABI_MISMATCH;
  reset(*c);
  c->batch_size=c->n_groups=1;
  c->iquad=c->iwind=-1;
  c->obs_mask=SWG_ADJ_OBS_HS; c->param_mask=SWG_ADJ_PARAM_DEPTH;
  return SWG_ADJ_OK;
}
int32_t swg_adj_plan(const Config* c,Plan* out) {
  return invoke([&]{ header(c); header(out); *out=Deck(*c).plan; });
}
int32_t swg_adj_create(const Config* c,SwgAdjEngine** out) {
  return invoke([&]{
    valid(out,"null engine destination");
    *out=nullptr;
    header(c);
    auto e=std::make_shared<Engine>(*c);
    swg::adj::ensure(e->deck.plan.fits_vram,swg::adj::Status::oom,"device or pinned memory budget");
    Device device(*c);
    auto id=issue<SwgAdjEngine>();
    std::lock_guard<std::mutex> guard(registry_mutex);
    registry.emplace(id,std::move(e));
    *out=id;
  });
}
int32_t swg_adj_get_bc_nodes(const SwgAdjEngine* h,int32_t* out,uint32_t capacity,uint32_t* count) {
  return locked(h,[&](Engine& e) {
    auto& nodes=e.deck.base->boundary;
    valid(!count||aligned(count),"count alignment");
    if(count) *count=uint32_t(nodes.size());
    if(!out) { valid(!capacity&&count,"boundary size query"); return; }
    valid(aligned(out)&&capacity>=nodes.size(),"boundary capacity");
    std::copy(nodes.begin(),nodes.end(),out);
  });
}
int32_t swg_adj_forward(SwgAdjEngine* h,const SwgAdjForwardRequest* r,SwgAdjLease** out,Receipt* receipt) {
  return execute(h,r,nullptr,out,receipt);
}
int32_t swg_adj_backward(SwgAdjEngine* h,SwgAdjLease* lease,const SwgAdjBackwardRequest* r,Receipt* receipt) {
  return execute(h,r,lease,nullptr,receipt);
}
int32_t swg_adj_zero_buffer(SwgAdjEngine* h,const View* v,uintptr_t stream) {
  return locked(h,[&](Engine& e){header(v); zero(e.deck.cfg,*v,stream);});
}
int32_t swg_adj_wait(SwgAdjEngine* h,uintptr_t stream) {
  return locked(h,[&](Engine& e){wait(e.deck.cfg,stream);});
}
int32_t swg_adj_release(SwgAdjEngine* h,SwgAdjLease* lease) {
  return locked(h,[&](Engine& e){
    auto it=e.leases.find(lease);
    swg::adj::ensure(it!=e.leases.end(),swg::adj::Status::lease,"unknown lease");
#ifdef SWG_ADJ_CUDA
    if(e.deck.cfg.backend&&it->second->recycle_ok&&it->second->cached&&!e.cache)
      e.cache=std::move(it->second->cached);
#endif
    e.leases.erase(it);
  });
}
int32_t swg_adj_destroy(SwgAdjEngine* h) {
  return locked(h,[&](Engine& e){
    swg::adj::ensure(e.leases.empty(),swg::adj::Status::lease,"live leases");
#ifdef SWG_ADJ_CUDA
    e.cache.reset();
#endif
    std::lock_guard<std::mutex> guard(registry_mutex);
    e.closed=true;
    registry.erase(h);
  });
}
}
