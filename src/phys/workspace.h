// Typed PointWorkspace and compile-time SpillPolicy for SWAN_GPU physics phases (ADR-0006 §1).
//
// - PointWorkspace<LayoutPolicy>: typed views into the worker's exclusive workspace (BulkScratch
//   matrices ra/da/la/ua + LatencyTile vectors ca/cx/cy/fs/mask).
// - NoSpill (production/release): all spill calls are empty inline no-ops -> zero spill code, zero
//   register pressure, zero overhead in libswg_host.so and libswg_host_prod.so.
// - SpillPhase (validation targets ONLY): lossless capture of metadata (case/generation, step/iter/
//   sweep, serial rank, masks, bands, pre/post guard state, events) and canonical per-phase arrays.
#pragma once
#include <cstdint>

#include "core/fn.h"
#include "core/handles.h"
#include "core/lane.h"
#include "core/policy.h"
#include "phys/phase_meta.h"
#include "point/tmodel.h"

namespace swg {
namespace phys {

template <class LayoutPolicy>
struct PointWorkspace {
  using Bins = BinView<real, LayoutPolicy>;
  Bins ra{nullptr, 0, 0};
  Bins da{nullptr, 0, 0};
  Bins la{nullptr, 0, 0};
  Bins ua{nullptr, 0, 0};
  real* ca = nullptr;
  real* cx = nullptr;
  real* cy = nullptr;
  real* fs = nullptr;
  real* mask = nullptr;
  real* slot_base = nullptr;
  int32_t slot_interior = 0;
  real* smem_tile = nullptr;  // sector-compact dynamic SMEM tile (null -> global fallback slot_base)
  int32_t smem_ndir = 0;      // dynamic max(idcmax - idcmin + 1) capacity of smem_tile
  int32_t smem_reals = 0;     // total reals owned by this worker in smem_tile
  int32_t mdc = 0;
  int32_t msc = 0;
  int32_t nbins = 0;
};

// Validation-only phase snapshot sink (ONLY referenced when SpillPolicy == SpillPhase;
// NEVER instantiated in release libraries libswg_host.so / libswg_host_prod.so).
struct PhaseSpillHeader {
  int32_t logical_id = 0;
  int32_t resident_slot = 0;
  int32_t compact_ordinal = 0;
  uint64_t generation = 0;
  int32_t step = 0;
  int32_t iter = 0;
  int32_t sweep = 0;
  int32_t serial_rank = 0;
  int32_t task_idx = 0;
  int32_t ix = 0;
  int32_t iy = 0;
  int32_t kown = 0;
  int32_t flags = 0;
  int32_t idcmin = 0;
  int32_t idcmax = 0;
  int32_t pre_guard_ok = 1;
  int32_t post_guard_ok = 1;
  uint32_t phase_mask = 0;
  real etot = real(0);
  real hs = real(0);
  real ubot = real(0);
  real tmbot = real(0);
  unsigned long long first_diag_packed = kNoDiagPacked;
  unsigned long long counts[kTNumCounters] = {};
};

// Read-only phase snapshot sink (shipped swg-replay / swg-replay-prod under SpillReadOnly;
// contains ZERO corruption/mutant fields or mutation machinery!).
struct PhaseSpillSinkRO {
  int32_t target_slot = 0;       // resident_slot to capture (-1 = capture every slot)
  int32_t target_task = 0;       // task_idx to capture (-1 = capture every task)
  uint64_t generation = 0;       // epoch / generation identifier recorded into header
  PhaseSpillHeader* header = nullptr;
  // Canonical DirFast (is*mdc + id) snapshot buffers (null = skip that payload)
  real* prep_mask = nullptr;     // [mdc]
  real* prep_ca = nullptr;       // [msc]
  real* prep_cx = nullptr;       // [msc]
  real* prep_cy = nullptr;       // [msc]
  real* pred_ac2 = nullptr;      // [nbins]
  real* intgrl_ac2 = nullptr;    // [nbins]
  real* intgrl_cols = nullptr;   // [kNumCols]
  real* action_mat = nullptr;    // [4 * nbins]: ra, da, la, ua
  real* solpre_mat = nullptr;    // [4 * nbins]: ra, da, la, ua
  real* solve_ac2 = nullptr;     // [nbins]
  real* rescale_ac2 = nullptr;   // [nbins]
  real* exit_ac2 = nullptr;      // [nbins]
  real* exit_cols = nullptr;     // [kNumCols]
};

#if defined(SWG_VALIDATION_MUTANTS) && SWG_VALIDATION_MUTANTS
// Validation-only phase snapshot + corruption sink (NEVER compiled into release DSOs or shipped swg-replay!).
struct PhaseSpillSink : PhaseSpillSinkRO {
  // when corrupt_phase != 0, corrupts one bin/word right after that phase executes so V2 / phase
  // snapshot tests prove detection at the exact first consuming phase.
  int32_t corrupt_phase = 0;
  int32_t corrupt_bin = 0;       // 0-based canonical bin or index
  real corrupt_delta = real(0);  // added to target word (or sets mask/ca to 0 if corrupt_zero != 0)
  int32_t corrupt_zero = 0;      // != 0: zero out the targeted handoff word (missing-handoff mutant)
};
#endif

// Compile-time spill helper: completely eliminated in NoSpill builds.
template <class SpillPolicy>
struct SpillOps {
  template <class Lane>
  SWG_FN static void begin_task(void*, CaseHandle, TaskHandle, const TTaskGeom&, const TTaskState&, const CaseState&, int32_t, Lane&) {}
  template <class LayoutPolicy, class Lane>
  SWG_FN static void on_prep(void*, CaseHandle, TaskHandle, PointWorkspace<LayoutPolicy>&, Lane&) {}
  template <class LayoutPolicy, class Lane>
  SWG_FN static void on_pred(void*, CaseHandle, TaskHandle, BinView<real, LayoutPolicy>, Lane&) {}
  template <class LayoutPolicy, class Lane>
  SWG_FN static void on_intgrl(void*, CaseHandle, TaskHandle, BinView<real, LayoutPolicy>, real*, int64_t, int64_t, real, real, real, real,
                               Lane&) {}
  template <class LayoutPolicy, class Lane>
  SWG_FN static void on_action(void*, CaseHandle, TaskHandle, PointWorkspace<LayoutPolicy>&, Lane&) {}
  template <class LayoutPolicy, class Lane>
  SWG_FN static void on_solpre(void*, CaseHandle, TaskHandle, PointWorkspace<LayoutPolicy>&, Lane&) {}
  template <class LayoutPolicy, class Lane>
  SWG_FN static void on_solve(void*, CaseHandle, TaskHandle, BinView<real, LayoutPolicy>, Lane&) {}
  template <class LayoutPolicy, class Lane>
  SWG_FN static void on_rescale(void*, CaseHandle, TaskHandle, BinView<real, LayoutPolicy>, Lane&) {}
  template <class LayoutPolicy, class Lane>
  SWG_FN static void on_exit(void*, CaseHandle, TaskHandle, BinView<real, LayoutPolicy>, const real*, int64_t, int64_t, const CaseState&, Lane&) {}
};

// Strictly read-only phase snapshot capture (shipped swg-replay & swg-replay-prod): ZERO mutation
// branches, ZERO writes to workspace/AC2/COMPDA, ZERO corrupt_* fields!
template <>
struct SpillOps<SpillReadOnly> {
  SWG_FN static PhaseSpillSinkRO* active_sink(void* raw, CaseHandle c, TaskHandle th) {
    if (!raw) return nullptr;
    PhaseSpillSinkRO* s = static_cast<PhaseSpillSinkRO*>(raw);
    if (s->target_slot >= 0 && s->target_slot != c.resident_slot) return nullptr;
    if (s->target_task >= 0 && s->target_task != th.task_idx) return nullptr;
    return s;
  }

  template <class Lane>
  SWG_FN static void begin_task(void* raw, CaseHandle c, TaskHandle th, const TTaskGeom& g, const TTaskState& st, const CaseState& cs,
                                int32_t sweep, Lane& lane) {
    PhaseSpillSinkRO* s = active_sink(raw, c, th);
    if (!s || !s->header) return;
    if (lane.leader()) {
      PhaseSpillHeader& h = *s->header;
      h.logical_id = c.logical_id;
      h.resident_slot = c.resident_slot;
      h.compact_ordinal = c.compact_ordinal;
      h.generation = s->generation;
      h.step = cs.step;
      h.iter = cs.iter;
      h.sweep = sweep + 1;
      h.serial_rank = g.rank;
      h.task_idx = th.task_idx;
      h.ix = g.ix;
      h.iy = g.iy;
      h.kown = g.k[0];
      h.flags = st.flags;
      h.idcmin = st.idcmin;
      h.idcmax = st.idcmax;
      h.pre_guard_ok = 1;
      h.post_guard_ok = 1;
      h.phase_mask = 0;
      h.first_diag_packed = kNoDiagPacked;
      for (int32_t i = 0; i < kTNumCounters; ++i) h.counts[i] = 0;
    }
    lane.barrier();
  }

  template <class LayoutPolicy, class Lane>
  SWG_FN static void on_prep(void* raw, CaseHandle c, TaskHandle th, const PointWorkspace<LayoutPolicy>& ws, Lane& lane) {
    PhaseSpillSinkRO* s = active_sink(raw, c, th);
    if (!s) return;
    if (s->prep_mask) {
      real* const dst = s->prep_mask;
      const real* const src = ws.mask;
      lane.for_bins(ws.mdc, [=](int32_t id) { dst[id] = src[id]; });
    }
    if (s->prep_ca && s->prep_cx && s->prep_cy) {
      real* const da = s->prep_ca;
      real* const dx = s->prep_cx;
      real* const dy = s->prep_cy;
      const real* const sa = ws.ca;
      const real* const sx = ws.cx;
      const real* const sy = ws.cy;
      lane.for_bins(ws.msc, [=](int32_t is) {
        da[is] = sa[is];
        dx[is] = sx[is];
        dy[is] = sy[is];
      });
    }
    if (s->header && lane.leader()) s->header->phase_mask |= (1u << kPhasePrep);
    lane.barrier();
  }

  template <class LayoutPolicy, class Lane>
  SWG_FN static void on_pred(void* raw, CaseHandle c, TaskHandle th, BinView<real, LayoutPolicy> own, Lane& lane) {
    PhaseSpillSinkRO* s = active_sink(raw, c, th);
    if (!s) return;
    const int32_t mdc = own.mdc, nb = own.mdc * own.msc;
    if (s->pred_ac2) {
      real* const dst = s->pred_ac2;
      lane.for_bins(nb, [=](int32_t i) {
        const int32_t is = i / mdc, id = i - is * mdc;
        dst[i] = own(id, is);
      });
    }
    if (s->header && lane.leader()) s->header->phase_mask |= (1u << kPhasePred);
    lane.barrier();
  }

  template <class LayoutPolicy, class Lane>
  SWG_FN static void on_intgrl(void* raw, CaseHandle c, TaskHandle th, BinView<real, LayoutPolicy> own, const real* cols, int64_t np, int64_t kown,
                               real etot, real hs, real ubot, real tmbot, Lane& lane) {
    PhaseSpillSinkRO* s = active_sink(raw, c, th);
    if (!s) return;
    const int32_t mdc = own.mdc, nb = own.mdc * own.msc;
    if (s->intgrl_ac2) {
      real* const dst = s->intgrl_ac2;
      lane.for_bins(nb, [=](int32_t i) {
        const int32_t is = i / mdc, id = i - is * mdc;
        dst[i] = own(id, is);
      });
    }
    if (lane.leader()) {
      if (s->intgrl_cols) {
        for (int32_t j = 0; j < kNumCols; ++j) s->intgrl_cols[j] = cols[static_cast<int64_t>(j) * np + kown];
      }
      if (s->header) {
        s->header->etot = etot;
        s->header->hs = hs;
        s->header->ubot = ubot;
        s->header->tmbot = tmbot;
        s->header->phase_mask |= (1u << kPhaseIntgrl);
      }
    }
    lane.barrier();
  }

  template <class LayoutPolicy, class Lane>
  SWG_FN static void on_action(void* raw, CaseHandle c, TaskHandle th, const PointWorkspace<LayoutPolicy>& ws, Lane& lane) {
    PhaseSpillSinkRO* s = active_sink(raw, c, th);
    if (!s) return;
    const int32_t mdc = ws.mdc, nb = ws.nbins;
    if (s->action_mat) {
      real* const dst = s->action_mat;
      const auto ra = ws.ra, da = ws.da, la = ws.la, ua = ws.ua;
      lane.for_bins(nb, [=](int32_t i) {
        const int32_t is = i / mdc, id = i - is * mdc;
        dst[i] = ra(id, is);
        dst[nb + i] = da(id, is);
        dst[2 * nb + i] = la(id, is);
        dst[3 * nb + i] = ua(id, is);
      });
    }
    if (s->header && lane.leader()) s->header->phase_mask |= (1u << kPhaseAction);
    lane.barrier();
  }

  template <class LayoutPolicy, class Lane>
  SWG_FN static void on_solpre(void* raw, CaseHandle c, TaskHandle th, const PointWorkspace<LayoutPolicy>& ws, Lane& lane) {
    PhaseSpillSinkRO* s = active_sink(raw, c, th);
    if (!s) return;
    const int32_t mdc = ws.mdc, nb = ws.nbins;
    if (s->solpre_mat) {
      real* const dst = s->solpre_mat;
      const auto ra = ws.ra, da = ws.da, la = ws.la, ua = ws.ua;
      lane.for_bins(nb, [=](int32_t i) {
        const int32_t is = i / mdc, id = i - is * mdc;
        dst[i] = ra(id, is);
        dst[nb + i] = da(id, is);
        dst[2 * nb + i] = la(id, is);
        dst[3 * nb + i] = ua(id, is);
      });
    }
    if (s->header && lane.leader()) s->header->phase_mask |= (1u << kPhaseSolpre);
    lane.barrier();
  }

  template <class LayoutPolicy, class Lane>
  SWG_FN static void on_solve(void* raw, CaseHandle c, TaskHandle th, BinView<real, LayoutPolicy> own, Lane& lane) {
    PhaseSpillSinkRO* s = active_sink(raw, c, th);
    if (!s) return;
    const int32_t mdc = own.mdc, nb = own.mdc * own.msc;
    if (s->solve_ac2) {
      real* const dst = s->solve_ac2;
      lane.for_bins(nb, [=](int32_t i) {
        const int32_t is = i / mdc, id = i - is * mdc;
        dst[i] = own(id, is);
      });
    }
    if (s->header && lane.leader()) s->header->phase_mask |= (1u << kPhaseSolve);
    lane.barrier();
  }

  template <class LayoutPolicy, class Lane>
  SWG_FN static void on_rescale(void* raw, CaseHandle c, TaskHandle th, BinView<real, LayoutPolicy> own, Lane& lane) {
    PhaseSpillSinkRO* s = active_sink(raw, c, th);
    if (!s) return;
    const int32_t mdc = own.mdc, nb = own.mdc * own.msc;
    if (s->rescale_ac2) {
      real* const dst = s->rescale_ac2;
      lane.for_bins(nb, [=](int32_t i) {
        const int32_t is = i / mdc, id = i - is * mdc;
        dst[i] = own(id, is);
      });
    }
    if (s->header && lane.leader()) s->header->phase_mask |= (1u << kPhaseRescale);
    lane.barrier();
  }

  template <class LayoutPolicy, class Lane>
  SWG_FN static void on_exit(void* raw, CaseHandle c, TaskHandle th, BinView<real, LayoutPolicy> own, const real* cols, int64_t np, int64_t kown,
                             const CaseState& cs, Lane& lane) {
    PhaseSpillSinkRO* s = active_sink(raw, c, th);
    if (!s) return;
    const int32_t mdc = own.mdc, nb = own.mdc * own.msc;
    if (s->exit_ac2) {
      real* const dst = s->exit_ac2;
      lane.for_bins(nb, [=](int32_t i) {
        const int32_t is = i / mdc, id = i - is * mdc;
        dst[i] = own(id, is);
      });
    }
    if (lane.leader()) {
      if (s->exit_cols) {
        for (int32_t j = 0; j < kNumCols; ++j) s->exit_cols[j] = cols[static_cast<int64_t>(j) * np + kown];
      }
      if (s->header) {
        s->header->first_diag_packed = cs.first_diag_packed;
        for (int32_t i = 0; i < kTNumCounters; ++i) s->header->counts[i] = cs.counters[i];
        s->header->phase_mask |= (1u << kPhaseExit);
      }
    }
    lane.barrier();
  }
};

#if defined(SWG_VALIDATION_MUTANTS) && SWG_VALIDATION_MUTANTS
template <>
struct SpillOps<SpillPhase> {
  SWG_FN static PhaseSpillSink* active_sink(void* raw, CaseHandle c, TaskHandle th) {
    if (!raw) return nullptr;
    PhaseSpillSink* s = static_cast<PhaseSpillSink*>(raw);
    if (s->target_slot >= 0 && s->target_slot != c.resident_slot) return nullptr;
    if (s->target_task >= 0 && s->target_task != th.task_idx) return nullptr;
    return s;
  }

  template <class Lane>
  SWG_FN static void begin_task(void* raw, CaseHandle c, TaskHandle th, const TTaskGeom& g, const TTaskState& st, const CaseState& cs,
                                int32_t sweep, Lane& lane) {
    SpillOps<SpillReadOnly>::begin_task(raw, c, th, g, st, cs, sweep, lane);
  }

  template <class LayoutPolicy, class Lane>
  SWG_FN static void on_prep(void* raw, CaseHandle c, TaskHandle th, PointWorkspace<LayoutPolicy>& ws, Lane& lane) {
    PhaseSpillSink* s = active_sink(raw, c, th);
    if (!s) return;
    if (s->corrupt_phase == kPhasePrep && lane.leader()) {
      const int32_t b = s->corrupt_bin;
      if (s->corrupt_zero) {
        if (b >= 0 && b < ws.msc) ws.ca[b] = real(0);
      } else if (b >= 0 && b < ws.msc) {
        ws.ca[b] = ws.ca[b] + s->corrupt_delta;
      }
    }
    lane.barrier();
    SpillOps<SpillReadOnly>::on_prep(raw, c, th, ws, lane);
  }

  template <class LayoutPolicy, class Lane>
  SWG_FN static void on_pred(void* raw, CaseHandle c, TaskHandle th, BinView<real, LayoutPolicy> own, Lane& lane) {
    PhaseSpillSink* s = active_sink(raw, c, th);
    if (!s) return;
    const int32_t mdc = own.mdc, nb = own.mdc * own.msc;
    if (s->corrupt_phase == kPhasePred && lane.leader()) {
      const int32_t b = s->corrupt_bin;
      if (b >= 0 && b < nb) {
        const int32_t is = b / mdc, id = b - is * mdc;
        own(id, is) = s->corrupt_zero ? real(0) : (own(id, is) + s->corrupt_delta);
      }
    }
    lane.barrier();
    SpillOps<SpillReadOnly>::on_pred(raw, c, th, own, lane);
  }

  template <class LayoutPolicy, class Lane>
  SWG_FN static void on_intgrl(void* raw, CaseHandle c, TaskHandle th, BinView<real, LayoutPolicy> own, real* cols, int64_t np, int64_t kown,
                               real etot, real hs, real ubot, real tmbot, Lane& lane) {
    PhaseSpillSink* s = active_sink(raw, c, th);
    if (!s) return;
    if (s->corrupt_phase == kPhaseIntgrl && lane.leader()) {
      const int64_t off = static_cast<int64_t>(kColHS) * np + kown;
      cols[off] = s->corrupt_zero ? real(0) : (cols[off] + s->corrupt_delta);
    }
    lane.barrier();
    const real hs_eff = (s->corrupt_phase == kPhaseIntgrl) ? cols[static_cast<int64_t>(kColHS) * np + kown] : hs;
    SpillOps<SpillReadOnly>::on_intgrl(raw, c, th, own, cols, np, kown, etot, hs_eff, ubot, tmbot, lane);
  }

  template <class LayoutPolicy, class Lane>
  SWG_FN static void on_action(void* raw, CaseHandle c, TaskHandle th, PointWorkspace<LayoutPolicy>& ws, Lane& lane) {
    PhaseSpillSink* s = active_sink(raw, c, th);
    if (!s) return;
    const int32_t mdc = ws.mdc, nb = ws.nbins;
    if (s->corrupt_phase == kPhaseAction && lane.leader()) {
      const int32_t b = s->corrupt_bin;
      if (b >= 0 && b < nb) {
        const int32_t is = b / mdc, id = b - is * mdc;
        ws.ra(id, is) = s->corrupt_zero ? real(0) : (ws.ra(id, is) + s->corrupt_delta);
      }
    }
    lane.barrier();
    SpillOps<SpillReadOnly>::on_action(raw, c, th, ws, lane);
  }

  template <class LayoutPolicy, class Lane>
  SWG_FN static void on_solpre(void* raw, CaseHandle c, TaskHandle th, PointWorkspace<LayoutPolicy>& ws, Lane& lane) {
    PhaseSpillSink* s = active_sink(raw, c, th);
    if (!s) return;
    const int32_t mdc = ws.mdc, nb = ws.nbins;
    if (s->corrupt_phase == kPhaseSolpre && lane.leader()) {
      const int32_t b = s->corrupt_bin;
      if (b >= 0 && b < nb) {
        const int32_t is = b / mdc, id = b - is * mdc;
        ws.da(id, is) = s->corrupt_zero ? real(0) : (ws.da(id, is) + s->corrupt_delta);
      }
    }
    lane.barrier();
    SpillOps<SpillReadOnly>::on_solpre(raw, c, th, ws, lane);
  }

  template <class LayoutPolicy, class Lane>
  SWG_FN static void on_solve(void* raw, CaseHandle c, TaskHandle th, BinView<real, LayoutPolicy> own, Lane& lane) {
    PhaseSpillSink* s = active_sink(raw, c, th);
    if (!s) return;
    const int32_t mdc = own.mdc, nb = own.mdc * own.msc;
    if (s->corrupt_phase == kPhaseSolve && lane.leader()) {
      const int32_t b = s->corrupt_bin;
      if (b >= 0 && b < nb) {
        const int32_t is = b / mdc, id = b - is * mdc;
        own(id, is) = s->corrupt_zero ? real(0) : (own(id, is) + s->corrupt_delta);
      }
    }
    lane.barrier();
    SpillOps<SpillReadOnly>::on_solve(raw, c, th, own, lane);
  }

  template <class LayoutPolicy, class Lane>
  SWG_FN static void on_rescale(void* raw, CaseHandle c, TaskHandle th, BinView<real, LayoutPolicy> own, Lane& lane) {
    PhaseSpillSink* s = active_sink(raw, c, th);
    if (!s) return;
    const int32_t mdc = own.mdc, nb = own.mdc * own.msc;
    if (s->corrupt_phase == kPhaseRescale && lane.leader()) {
      const int32_t b = s->corrupt_bin;
      if (b >= 0 && b < nb) {
        const int32_t is = b / mdc, id = b - is * mdc;
        own(id, is) = s->corrupt_zero ? real(0) : (own(id, is) + s->corrupt_delta);
      }
    }
    lane.barrier();
    SpillOps<SpillReadOnly>::on_rescale(raw, c, th, own, lane);
  }

  template <class LayoutPolicy, class Lane>
  SWG_FN static void on_exit(void* raw, CaseHandle c, TaskHandle th, BinView<real, LayoutPolicy> own, const real* cols, int64_t np, int64_t kown,
                             const CaseState& cs, Lane& lane) {
    SpillOps<SpillReadOnly>::on_exit(raw, c, th, own, cols, np, kown, cs, lane);
  }
};
#endif  // SWG_VALIDATION_MUTANTS

}  // namespace phys
}  // namespace swg
