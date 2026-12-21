#pragma once
#include "adjoint/contract/adj_types.h"
#include "adjoint/trace/adj_trace.h"
#include "point/m1pos_case.h"
#include <stdexcept>

namespace swg::adj {
struct Nondiff : std::runtime_error { using std::runtime_error::runtime_error; };
inline void differentiable(bool ok,const char* why) { if(!ok) throw Nondiff(why); }
inline void require(bool ok, const std::string& msg) {
  if (!ok) throw std::runtime_error(msg);
}
inline void require(bool ok,const char* msg) { if(!ok) throw std::runtime_error(msg); }
// Stationary strict CPU scope. SWIND2 is entered through PRECOR only.
inline void admit(const M1PosInput& in) {
  std::string reason;
  require(m1pos_admissible_for_status(in, FeatureStatus::GpuValidated, &reason),reason);
  const auto& t = in.t;
  require(!t.nstatc && !t.kspher && !t.icur && t.propsc <= 2 && (t.isurf == 0 || t.isurf == 1) && !t.dyndep &&
          t.ibot >= 0 && t.ibot <= 3 && (t.iquad == 0 || t.iquad == 2) &&
          (t.itriad == 0 || t.itriad == 1 || t.itriad == 5) &&
          (t.iwind == 0 || t.iwind == 2 || t.iwind == 3 || t.iwind == 5) &&
          (t.iwcap == 0 || t.iwcap == 1 || t.iwcap == 7), "outside stationary adjoint tuple");
}
template<class T> struct State {
  std::vector<T> a, col;
  explicit State(const M1PosTables& b)
      : a(size_t(b.t.npoint)*b.t.msc*b.t.mdc), col(size_t(b.t.npoint)*b.base.ncols_dev) {}
};
} // namespace swg::adj
