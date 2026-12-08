// Phase 4a (solmat): SOLMAT direction-implicit Thomas tridiagonal solve per frequency.
// Provenance:
//   SWAN 41.51 swancom1.ftn:6418-6465 SOLMAT (pivot guard :6428, :6443, :6457)
#pragma once
#include <cmath>
#include <cstdint>

#include "core/fn.h"
#include "core/handles.h"
#include "core/lane.h"
#include "core/policy.h"
#include "phys/phase_meta.h"
#include "phys/transport_prep.h"
#include "phys/workspace.h"
#include "point/tmodel.h"

namespace swg {
namespace phys {

// SIGN(1.E-20, SP) guard of SOLMAT (swancom1.ftn:6428, 6443, 6457)
SWG_FN real t_pivot(real sp, bool* guarded) {
  if (std::fabs(sp) <= real(1.e-20)) {
    *guarded = true;
    return std::copysign(real(1.e-20), sp);
  }
  return sp;
}

template <class LayoutPolicy>
SWG_FN void transport_solmat_freq(int32_t is, int32_t mdc, int32_t idcmin, int32_t idcmax, int32_t srank, BinView<real, LayoutPolicy> own,
                                  BinView<real, LayoutPolicy> ra, BinView<real, LayoutPolicy> da, BinView<real, LayoutPolicy> la,
                                  BinView<real, LayoutPolicy> ua, uint32_t& loc_pivot_guard, uint64_t& loc_diag) {
  uint32_t piv_cnt = 0u;
  int32_t min_piv_id = mdc;
  for (int32_t iddum = idcmin + 1; iddum <= idcmax; ++iddum) {
    const int32_t id = t_wrap(iddum, mdc) - 1, idm1 = t_wrap(iddum - 1, mdc) - 1;
    bool g = false;
    const real temp = la(id, is) / t_pivot(da(idm1, is), &g);
    if (g) {
      ++piv_cnt;
      if (idm1 < min_piv_id) min_piv_id = idm1;
    }
    da(id, is) = da(id, is) - temp * ua(idm1, is);
    ra(id, is) = ra(id, is) - temp * ra(idm1, is);
  }
  {
    const int32_t id = t_wrap(idcmax, mdc) - 1;
    bool g = false;
    const real temp = t_pivot(da(id, is), &g);
    if (g) {
      ++piv_cnt;
      if (id < min_piv_id) min_piv_id = id;
    }
    own(id, is) = ra(id, is) / temp;
  }
  for (int32_t j = 1; j <= idcmax - idcmin; ++j) {
    const int32_t id = t_wrap(idcmax - j, mdc) - 1, idp1 = t_wrap(idcmax - j + 1, mdc) - 1;
    bool g = false;
    const real temp = t_pivot(da(id, is), &g);
    if (g) {
      ++piv_cnt;
      if (id < min_piv_id) min_piv_id = id;
    }
    own(id, is) = (ra(id, is) - ua(id, is) * own(idp1, is)) / temp;
  }
  if (piv_cnt != 0u) {
    loc_pivot_guard += piv_cnt;
    const uint64_t d = pack_first_diag(srank, kPhaseSolve, kTCntPivotGuard, is * mdc + min_piv_id);
    if (d < loc_diag) loc_diag = d;
  }
}

// --- Structured per-effective-branch metadata (ADR-0006 §1) ----------------------------------------
namespace meta_solmat {

constexpr AccessDecl kThomasAcc[] = {
    {"WS.ra_da_la_ua", true, true, "WS.matrix", EpochKind::kSameVisit, kPhaseSolpre, false},
    {"AC2.own", false, true, "AC2[k]", EpochKind::kSameVisit, kPhaseSolve, true},
};

constexpr BranchMeta kBranches[] = {
    {"solve", kPhaseSolve, "solmat.thomas", "SWAN 41.51 swancom1.ftn:6418-6465 SOLMAT", kThomasAcc, 2, nullptr, 0,
     PubPoint::kTaskExit, false, false},
};

}  // namespace meta_solmat
}  // namespace phys
}  // namespace swg
