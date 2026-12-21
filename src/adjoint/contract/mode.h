#pragma once
#include "adjoint/abi/adj_capi.h"
#include <stdexcept>
#include <string>
#include <vector>

namespace swg::adj {
// ADR-0009 §5. A P result is a preconditioned sensitivity, never the
// derivative of the finite-K algorithm. No automatic mode selection.
enum class Mode { discrete, dia_implicit, ift };
// Only the C header defines SWG_ADJ_* names. Exception codes are scoped,
// checked against every frozen ABI value, and never implicitly converted.
enum class Status : int32_t {
  ok=0,
  invalid=-1,
  abi_mismatch=-2,
  unsupported=-3,
  unstable=-4,
  nondiff=-5,
  nonfinite=-6,
  oom=-7,
  lease=-8,
  cuda=-9,
  internal=-10,
  certificate=-11
};
static_assert(int(Status::ok)==SWG_ADJ_OK);
static_assert(int(Status::invalid)==SWG_ADJ_E_INVALID);
static_assert(int(Status::abi_mismatch)==SWG_ADJ_E_ABI_MISMATCH);
static_assert(int(Status::unsupported)==SWG_ADJ_E_UNSUPPORTED);
static_assert(int(Status::unstable)==SWG_ADJ_E_UNSTABLE);
static_assert(int(Status::nondiff)==SWG_ADJ_E_NONDIFF);
static_assert(int(Status::nonfinite)==SWG_ADJ_E_NONFINITE);
static_assert(int(Status::oom)==SWG_ADJ_E_OOM);
static_assert(int(Status::lease)==SWG_ADJ_E_LEASE);
static_assert(int(Status::cuda)==SWG_ADJ_E_CUDA);
static_assert(int(Status::internal)==SWG_ADJ_E_INTERNAL);
static_assert(int(Status::certificate)==SWG_ADJ_E_CERTIFICATE);

struct Failure : std::runtime_error {
  SwgAdjStatus code;
  Failure(Status s,const std::string& msg):std::runtime_error(msg),code(static_cast<SwgAdjStatus>(s)) {}
};
inline void ensure(bool ok,Status code,const std::string& why) {
  if(!ok) throw Failure(code,why);
}
inline Mode parse_mode(const std::string& mode) {
  if(mode=="ift") return Mode::ift;
  if(mode=="discrete") return Mode::discrete;
  if(mode=="dia_implicit") return Mode::dia_implicit;
  throw std::invalid_argument("SWG_ADJ_E_UNSUPPORTED");
}
struct Linearization {
  Mode mode=Mode::discrete;
#ifdef SWG_ADJ_GATE
  // Only test targets may audit the refused derivative, vary D or inject faults.
  double scale=1.;
  bool oracle_audit=false;
  enum Fault { None, NoRhs, NoOldBar, ShiftXp, FlipD, Leak, NoNewton, NoBoundary, NoInitial, NoCheckpoint, Fallback } fault=None;
#endif
  SwgAdjStatus status(int q,int wind) const {
    if(q!=0&&q!=2) return SWG_ADJ_E_UNSUPPORTED;
    if(mode==Mode::dia_implicit) return SWG_ADJ_OK;
    if(mode!=Mode::discrete) return SWG_ADJ_E_UNSUPPORTED;
#ifdef SWG_ADJ_GATE
    if(oracle_audit||fault==Leak) return SWG_ADJ_OK;
#endif
    return q==2&&wind?SWG_ADJ_E_UNSTABLE:SWG_ADJ_OK;
  }
  void check(int q,int wind) const {
    auto rc=status(q,wind);
    if(rc==SWG_ADJ_E_UNSTABLE) throw std::runtime_error("SWG_ADJ_E_UNSTABLE");
    if(rc!=SWG_ADJ_OK) throw std::runtime_error("SWG_ADJ_E_UNSUPPORTED");
  }
  bool implicit() const { return mode==Mode::dia_implicit; }
};
// Do not expose a partial gradient on any failure, including a late guard.
// The caller supplies the requested computation, never a fallback.
template<class Evaluate>
SwgAdjStatus differentiate(int q,int wind,std::vector<double>& output,Evaluate evaluate,
                     Linearization request={}) {
  output.clear();
  auto rc=request.status(q,wind);
  if(rc!=SWG_ADJ_OK) return rc;
  std::vector<double> pending;
  evaluate(request,pending);
  output.swap(pending);
  return SWG_ADJ_OK;
}
} // namespace swg::adj
