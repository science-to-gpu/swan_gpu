#pragma once
#include "adjoint/exec_cpu/ift.h"

namespace swg::adj::cpu {
// Publish all outputs at once. The caller cannot observe partially
// accumulated table, initial-state or ROI gradients on a late failure.
template<class Run> Result transaction(Run run) {
  Result r;
  try {
    run(r);
    require(r.report.trace.valid(),"invalid adjoint");
    r.status=SWG_ADJ_OK;
    return r;
  } catch(const Nondiff& e) { r.status=SWG_ADJ_E_NONDIFF; r.reason=e.what(); }
    catch(const NotCertified& e) { r.status=SWG_ADJ_E_CERTIFICATE; r.reason=e.what(); }
    catch(const std::overflow_error& e) { r.status=SWG_ADJ_E_UNSTABLE; r.reason=e.what(); }
    catch(const Failure& e) { r.status=e.code; r.reason=e.what(); }
    catch(const std::bad_alloc& e) { r.status=SWG_ADJ_E_OOM; r.reason=e.what(); }
    catch(const std::exception& e) {
#ifdef SWG_ADJ_GATE
      // Preserve the frozen S1 injected-invalid-checkpoint witness contract.
      r.status=SWG_ADJ_E_INVALID;
#else
      r.status=SWG_ADJ_E_INTERNAL;
#endif
      r.reason=e.what();
    }
  r.grad=Direction(0); r.output.clear();
  return r;
}

inline Result evaluate(const Request& q) {
  auto& t=q.model.t;
  auto status=q.linear.mode==Mode::ift?Linearization{}.status(t.iquad,t.iwind):
                                      q.linear.status(t.iquad,t.iwind);
  if(status!=SWG_ADJ_OK) { Result r; r.status=status; return r; }
  return transaction([&](Result& r) {
    require(q.K>=0&&q.K<=t.itermx,"iteration count");
    if(q.linear.mode==Mode::ift) {
#ifdef SWG_ADJ_GATE
      if(q.linear.fault==Linearization::Fallback) {
        Request fallback=q;
        fallback.linear=Linearization{};
        ReverseRun(fallback,r).run();
        return;
      }
#endif
      fixed_point(q,r);
    } else ReverseRun(q,r).run();
  });
}

struct Batch {
  SwgAdjStatus status=SWG_ADJ_E_INVALID;
  std::vector<Result> cases;
  std::vector<Vector> depth;
};
// CPU reference: tile size one, no cap on case count. G=1 requests
// share the bathymetry epoch. Case-specific forcing/initial conditions
// may differ, but the depth coordinates and ordered wet grid must agree.
inline Batch batch(const std::vector<Request>& requests,size_t groups) {
  Batch out;
  if(requests.empty()||(groups!=1&&groups!=requests.size())) return out;
  auto& first=requests.front().model;
  out.depth.resize(groups);
  for(size_t i=0;i<requests.size();++i) {
    auto& q=requests[i];
    auto& m=q.model;
    if(groups==1&&(&first!=&m)) {
      auto& t=m.t;
      if(t.mxc!=first.t.mxc||t.myc!=first.t.myc||m.b.dep2!=first.b.dep2||
         !std::equal(t.kgrpnt,t.kgrpnt+size_t(t.mxc)*t.myc,first.t.kgrpnt)) return {};
    }
    auto r=evaluate(q);
    if(r.status!=SWG_ADJ_OK) { Batch failed; failed.status=r.status; return failed; }
    auto& d=out.depth[groups==1?0:i];
    if(d.empty()) d.assign(m.t.mcgrd,0.);
    for(size_t j=0;j<d.size();++j) {
      d[j]+=r.grad.depth[j];
      if(!std::isfinite(d[j])) return {};
    }
    out.cases.push_back(std::move(r));
  }
  out.status=SWG_ADJ_OK;
  return out;
}
} // namespace swg::adj::cpu
