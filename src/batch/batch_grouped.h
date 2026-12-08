// G > 1 / G = B execution of the coastal point (lane m2-inverse-engine, ADR-0005 §2.2, ADR-0006 §3 IndexedGroup):
// GroupedCoastalFn wraps the unchanged single-source CoastalPointFn (src/phys/coastal_point.h). Per task it resolves
// the table set of the task's resident case slot ONCE (case_set[slot], one dependent load) and rebases the
// depth-epoch views — KWAVE/CGO/SINH2 [set][k][is], task state [set][sweep tasks], DEP2 [set][k], SBOT [set][k][is] —
// and the per-set breaking parameters PSURF(1..2); the geometry, spectral tables, AF11 and workspace are shared.
// Every arithmetic operation of the point is CoastalPointFn's: a grouped task computes exactly what the coastal
// executor computes with that set's tables (bitwise; tests/batch).
//
// Layout of the per-set tables (one arena region each, set stride in elements):
//   kwave/cgo/sinh2/sbot  set * tbl_stride (= npoint * msc)
//   dep2                  set * dep_stride (= npoint)
//   tstate                set * ts_stride (= sum of the 4 sweeps' tasks); the sweep's offset is in v.tstate already
#pragma once
#include <cstdint>

#include "core/fn.h"
#include "core/handles.h"
#include "core/policy.h"
#include "phys/coastal_point.h"
#include "point/coastal_model.h"

namespace swg {
namespace batch {

struct BViews : CViews {
  const int32_t* case_set = nullptr;   // [capacity] physical table set of every resident slot
  const real* set_psurf = nullptr;     // [nsets][2] PSURF(1), PSURF(2) of every set
  int64_t tbl_stride = 0, dep_stride = 0, ts_stride = 0;
  int32_t mutant = 0;                  // validation builds only (SWG_BATCH_MUTANTS): 5 = kBMutBaseGamma
};

template <class LayoutPolicy, class FpProfile = ActiveFpProfile>
struct GroupedCoastalFn {
  using Inner = CoastalPointFn<LayoutPolicy, FpProfile, false>;
  static constexpr bool kHasMutants = false;
  using Layout = LayoutPolicy;
  using Fp = FpProfile;
  using Spill = NoSpill;
  using Group = IndexedGroup;
  using WorkspaceView = typename Inner::WorkspaceView;
  static constexpr bool kSmemResident = Inner::kSmemResident;

  SWG_FN static int32_t serial_rank(const BViews& v, int32_t task_idx) { return v.geom[task_idx].rank; }

  SWG_FN static WorkspaceView make_workspace(const BViews& v, int32_t worker_slot, real* smem) {
    return Inner::make_workspace(v, worker_slot, smem);
  }

  template <class Lane>
  SWG_FN static void poison(const BViews& v, WorkspaceView& ws, Lane& lane, real val) {
    Inner::poison(v, ws, lane, val);
  }

  template <class Lane>
  SWG_FN static void run(const BViews& v, CaseHandle c, TaskHandle th, WorkspaceView& ws, Lane& lane) {
    const int64_t g = IndexedGroup::group_of(c.resident_slot, v.case_set);
    CViews w = v;  // slice: the coastal views with this set's epoch tables
    w.kwave = v.kwave + g * v.tbl_stride;
    w.cgo = v.cgo + g * v.tbl_stride;
    w.sinh2 = v.sinh2 + g * v.tbl_stride;
    w.tstate = v.tstate + g * v.ts_stride;
    w.dep2 = v.dep2 + g * v.dep_stride;
    if (v.sbot) w.sbot = v.sbot + g * v.tbl_stride;
#if defined(SWG_BATCH_MUTANTS) && SWG_BATCH_MUTANTS
    if (v.mutant != 5) {  // kBMutBaseGamma keeps the base PSURF (validation builds only)
      w.cp.psurf1 = v.set_psurf[2 * g];
      w.cp.psurf2 = v.set_psurf[2 * g + 1];
    }
#else
    w.cp.psurf1 = v.set_psurf[2 * g];
    w.cp.psurf2 = v.set_psurf[2 * g + 1];
#endif
    Inner::run(w, c, th, ws, lane);
  }
};

}  // namespace batch
}  // namespace swg
