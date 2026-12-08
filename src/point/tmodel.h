// Transport slice data model (m1a-transport + ADR-0006 §§1, 3):
// POD structs shared by host builders, unified Executor, and phase-structured src/phys/*.h kernels.
//
// ADR-0006 §3 upgrades:
//   - TTask split into shared immutable TTaskGeom (ALWAYS retaining geometric stencil slots 6/7 even
//     on scheme downgrade, actual serial rank, SWGEOM metrics) and epoch-keyed per-group TTaskState
//     (flags, effective scheme, sector bounds/masks, keyed by depth/forcing/param/sweep epochs).
//   - Per-case CaseState (alignas(128)) isolating private params, step, iter, predictor, PRECOR,
//     MODGAM, status, reserved margin record, exact per-case counters, and deterministic serial-rank
//     first diagnostic.
//   - Compile-time LayoutPolicy (DirFast/FreqFast), GroupPolicy (SharedGroup G=1), FpProfile, SpillPolicy.
#pragma once
#include <cstddef>
#include <cstdint>

#include "core/fn.h"
#include "core/handles.h"
#include "core/policy.h"

namespace swg {

// Device counters (events, never values). Accumulated per case in CaseState::counters[].
enum : int32_t {
  kTCntTasks = 0,        // point tasks executed (active visits, k > 1)
  kTCntDryZeroed,        // swancom1.ftn:3289 dry target: spectrum and JHS zeroed
  kTCntNoUpwind,         // swancom1.ftn:3299 upwind point missing: early return
  kTCntNoBins,           // IDTOT = 0: no direction of this sweep at the point
  kTCntSolved,           // tasks that reached the solve
  kTCntPredClamp,        // SPREDT MAX(0.,x) changed a value (x < 0)
  kTCntPivotGuard,       // SOLMAT |pivot| <= 1e-20 replaced by SIGN(1e-20,pivot)
  kTCntNegBins,          // RESCALE: negative bins found (= increments of NRSCAL)
  kTCntRescaledRows,     // RESCALE: (IS) rows rescaled
  kTCntStrsdLowOut,      // STRSD: outflow through the lower edge of a directional sector (ID = 1, CAD < 0)
  kTCntStrsdUpOut,       // STRSD: outflow through the upper edge of a directional sector (ID = MDC, CAD > 0)
  kTCntIntgrlUnderflow,  // SINTGRL: ETOT > 0 but UB2 or AB2 not positive (UBOT / TMBOT keep 0.)
  kTNumCounters
};

// Human-readable counter names for D1 event-flip diff & diagnostics.
inline const char* transport_counter_name(int32_t id) {
  static const char* const kNames[kTNumCounters] = {
      "tasks",      "dry_zeroed",    "no_upwind",     "no_bins",        "solved",          "pred_clamp",
      "pivot_guard","neg_bins",      "rescaled_rows", "strsd_low_out",  "strsd_up_out",    "intgrl_underflow",
  };
  return (id >= 0 && id < kTNumCounters) ? kNames[id] : "unknown";
}

// Arms of the point kernel no oracle fixture of the lane exercises. An event on one of them fails the
// solve closed (TSolver::finish -> whole-solve Fortran path); it is never computed and kept.
constexpr int32_t kTUncovered[] = {kTCntPredClamp, kTCntPivotGuard, kTCntStrsdLowOut, kTCntStrsdUpOut, kTCntIntgrlUnderflow};
constexpr int32_t kTNumUncovered = 5;

// Branch witnesses: one id per data-dependent arm of the point kernel. Counted only by WitnessLane.
enum : int32_t {
  kTWPredPos = 0, kTWPredZero,
  kTWEtotZero, kTWEtotPos, kTWHsSet, kTWHsTiny, kTWUbotTmbotSet,
  kTWSordupY, kTWSordupX, kTWBsbtStat, kTWBsbtTime,
  kTWCadZero, kTWLowWrap, kTWLowInner, kTWLowEdge, kTWUpWrap, kTWUpInner, kTWUpEdge,
  kTW12Pos, kTW12Neg, kTW12Mix, kTW23Pos, kTW23Neg, kTW23Mix,
  kTWLowImpl, kTWLowExpl, kTWUpImpl, kTWUpExpl,
  kTWSolpreIdent,
  kTWRescNone, kTWRescNeg, kTWRescFloor, kTWRescFacNeg, kTWRescFacPos,
  kTNumWitness
};

// Task state flags (epoch-dependent per group).
constexpr int32_t kTDry = 1;       // COMPDA(k,JDP2) <= DEPMIN
constexpr int32_t kTNoUpwind = 2;  // KCGRD(2) <= 1 or KCGRD(3) <= 1
constexpr int32_t kTNoBins = 4;    // SWPSEL: IDTOT = 0
constexpr int32_t kTCadZero = 8;   // SPROSD guard (DEP1 of the five-point stencil): CAD = 0
constexpr int32_t kTSordup = 16;   // PROPSL = 2 after the boundary/dry downgrades, else BSBT

// --- Split TTask (ADR-0006 §3) ---------------------------------------------------------------------
// Shared immutable grid geometry of one active visit.
// ALWAYS retains true geometric stencil slots k[5], k[6] (KCGRD(6), KCGRD(7)) even when effective
// PROPSL downgrades to BSBT, preserving rewetting safety and immutable grid identity.
struct TTaskGeom {
  int32_t k[7];         // KCGRD(1..7): own, +x, +y, -y, -x, +2x, +2y (1-based; 1 = outside/slot1)
  int32_t rank;         // actual 1-based serial visit rank inside the sweep (oracle KEY(7))
  int32_t ix, iy;       // IXCGRD(1), IYCGRD(1)
  real rdx[2], rdy[2];  // SWGEOM metrics (0 when k[1] <= 1 or k[2] <= 1)
};

// Epoch-keyed per-group dynamic state of one active visit.
struct TTaskState {
  int32_t flags;            // kTDry | kTNoUpwind | kTNoBins | kTCadZero | kTSordup (effective scheme)
  int32_t idcmin, idcmax;   // SWPSEL sector bounds in IDDUM numbering (may be <= 0: wraps)
  uint64_t sector_mask_lo;  // bitmask of ANYBIN directions 0..63 (for diagnostics / fast inspection)
  uint64_t sector_mask_hi;  // bitmask of ANYBIN directions 64..127
};

// Key identifying the exact (depth, forcing, param, sweep) epoch that produced a TTaskState array.
struct TTaskEpochKey {
  uint64_t depth_epoch = 0;    // digest of DEP1, DEP2, DEPMIN
  uint64_t forcing_epoch = 0;  // digest of forcing (0 for no-forcing transport slice)
  uint64_t param_epoch = 0;    // digest of PROPSC, NSTATC, SPCSIG, SPCDIR, PNUMS, PWTAIL, GRAV, PI, DDIR, FRINTF
  int32_t sweep = 0;           // 0..3
  bool operator==(const TTaskEpochKey& o) const {
    return depth_epoch == o.depth_epoch && forcing_epoch == o.forcing_epoch && param_epoch == o.param_epoch && sweep == o.sweep;
  }
  bool operator!=(const TTaskEpochKey& o) const { return !(*this == o); }
};

// Combined convenience view (used by D1 single-task replay & legacy inspection helpers).
struct TTask {
  int32_t k[7];     // KCGRD(1..7) (always retains geometric slots 6/7)
  int32_t flags;
  int32_t idcmin, idcmax;
  int32_t rank;
  int32_t ix, iy;
  real rdx[2], rdy[2];
};

inline TTaskGeom task_geom_of(const TTask& t) {
  TTaskGeom g{};
  for (int i = 0; i < 7; ++i) g.k[i] = t.k[i];
  g.rank = t.rank;
  g.ix = t.ix;
  g.iy = t.iy;
  g.rdx[0] = t.rdx[0];
  g.rdx[1] = t.rdx[1];
  g.rdy[0] = t.rdy[0];
  g.rdy[1] = t.rdy[1];
  return g;
}

inline TTaskState task_state_of(const TTask& t, uint64_t mask_lo = 0, uint64_t mask_hi = 0) {
  TTaskState s{};
  s.flags = t.flags;
  s.idcmin = t.idcmin;
  s.idcmax = t.idcmax;
  s.sector_mask_lo = mask_lo;
  s.sector_mask_hi = mask_hi;
  return s;
}

// Per-point columns the transport solve writes (device mirror of the COMPDA columns named).
enum : int32_t {
  kColHS = 0,    // JHS
  kColUBOT,      // JUBOT
  kColTMBOT,     // JPBOT (aliases column 1 unless the column was requested — FINDINGS S6)
  kColQB,        // JQB: zeroed only (quirk Q1: never computed with ISURF = 0)
  kColURSELL,    // JURSEL: SINTGRL writes 0 (ITRIAD = 0, ISURF /= 7)
  kColBIPH,      // JBIPH: likewise
  kNumCols
};

// Phases of a point task, for replay (stop_after) and divergence reports.
enum : int32_t {
  kPhAll = 0,
  kPhPred,     // after SPREDT            (oracle savepoint pt.pred)
  kPhIntgrl,   // after SINTGRL + JHS     (pt.intgrl)
  kPhAction,   // after SOURCE + ACTION   (pt.action)
  kPhSolpre,   // after SOLPRE            (pt.solpre)
  kPhSolve,    // after SOLMAT            (pt.solve)
  kPhRescale,  // after RESCALE           (pt.rescale)
};

SWG_FN bool valid_stop_after(int32_t stop_after) {
  return stop_after >= kPhAll && stop_after <= kPhRescale;
}

// Mutants (gate deletion tests; 0 = none). Each must turn the gate red.
enum : int32_t {
  kMutNone = 0,
  kMutBsbtCoef = 1,       // BSBT/SORDUP: diagonal coefficient x (1 + 2^-22)
  kMutSintgrlReorder = 2, // SINTGRL: reverse frequency fold order (must be caught by V2!)
  kMutSplitEarlyPub = 3,  // ADR-0006 §2.4: breaks A->B edge by running B before A (must be caught by V2!)
  kMutSplitRhsOrder = 4,  // ADR-0006 §2.4: reorders STRSD rhs before spatial fxy2 (must be caught by V2!)
};

struct TParams {
  int32_t mdc, msc, nbins, npoint;
  int32_t fulcir;      // FULCIR
  int32_t nstatc;      // NSTATC: 1 = nonstationary (BSBT with the time term, ACOLD = AC1)
  int32_t predictor;   // this iteration runs SPREDT first (ICOND /= 4, ITER = 1, NSTATC = 0)
  int32_t stop_after;  // kPh*: replay only
  int32_t mutant;      // kMut*
  real pnh, pn1, pn2;  // STRSD: 1/(2 DDIR), (1 - PNUMS(6)) PNH, (1 + PNUMS(6)) PNH
  real frintf_x_ddir;  // FRINTF * DDIR
  real frintf, pwtail6, pi2;
  double rdtim;        // RDTIM = 1/DT — REAL*8 in SWAN (swmod1.ftn:1623): the time terms are DOUBLE sites
};

// Private per-case state in device arena (ADR-0006 §3).
// Cache-line isolated (alignas(128)) so distinct cases in a batch never contend on counters or diagnostics.
struct alignas(128) CaseState {
  int32_t logical_id = 0;       // caller's logical case id
  int32_t resident_slot = 0;    // stable slot index [0 .. capacity - 1]
  int32_t group_id = 0;         // bathymetry/table group (0 for G=1 SharedGroup)
  int32_t step = 0;             // SWAN time step IT
  int32_t iter = 0;             // per-case iteration counter (NEVER authorizes mid-epoch refill!)
  int32_t predictor = 0;        // per-case predictor active flag (ICOND!=4 && iter==1 && nstatc==0)
  int32_t precor_active = 0;    // per-case PRECOR substitution flag (iter 1 vs restored iter 2+)
  int32_t icond = 0;            // SWAN ICOND (4 = warm start continuation)
  int32_t status = kCaseActive; // CaseStatus
  real modgam = real(0);        // per-case MODGAM saved state (FINDINGS #54)
  TParams params{};             // per-case parameters (allows distinct rdtim/predictor/etc. per case)
  CaseMarginRecord margin{};    // reserved diagnostic margin record (populated in m1a-speed)
  unsigned long long first_diag_packed = kNoDiagPacked;  // deterministic earliest diagnostic by serial_rank
  unsigned long long counters[kTNumCounters] = {};       // exact per-case event counts
};
static_assert(offsetof(CaseState, first_diag_packed) >= 128,
              "CaseState::first_diag_packed & counters must occupy a separate 128B cache line from read-only params");

// Logical view of one spectrum A(ID,IS): aliases core/policy.h BinView / DirFast / FreqFast.
template <class T, class L>
using TBinView = BinView<T, L>;

// Small pointer-backed views passed by value into Executor kernels (ADR-0006 §1).
struct TViews {
  real* ac2 = nullptr;                 // [capacity][npoint][nbins], compile-time LayoutPolicy
  const real* ac1 = nullptr;           // same layout; nonstationary only (else null)
  real* cols = nullptr;                // [capacity][kNumCols][npoint]
  CaseState* cases = nullptr;          // [capacity] private per-case state & exact per-case counters
  const int32_t* case_group = nullptr; // unused under SharedGroup (G=1 zero-overhead direct view)
  const real* kwave = nullptr;         // [G][npoint][msc]
  const real* cgo = nullptr;           // [G][npoint][msc]
  const real* sinh2 = nullptr;         // [G][npoint][msc]
  const real* cloc = nullptr;          // [G][npoint][msc] SPCSIG/KWAVE (exact depth-epoch precompute)
  const real* cgo_div_cloc = nullptr;  // [G][npoint][msc] CGO/CLOC (exact depth-epoch precompute)
  const real* spcsig = nullptr;        // [msc]
  const real* sigpow = nullptr;        // [3][msc]: SIGPOW(:,1..3)
  const real* ecos = nullptr;          // [mdc] SPCDIR(:,2)
  const real* esin = nullptr;          // [mdc] SPCDIR(:,3)
  const TTaskGeom* geom = nullptr;     // [ntasks] shared immutable geometry (level-contiguous)
  const TTaskState* tstate = nullptr;  // [G][ntasks] epoch-keyed per-group task state
  real* slots = nullptr;               // bounded exclusive fallback workspace slots
  int32_t npoint = 0, mdc = 0, msc = 0, nbins = 0;
  int32_t ntasks = 0, sweep = 0;
  int32_t slot_stride = 0, slot_guard = 0;
  int32_t smem_ndir = 0, smem_reals = 0;  // > 0: sector-compact SMEM tile sized from max(idcmax-idcmin+1)
  void* spill = nullptr;               // validation-only PhaseSpillSink* (ignored when SpillPolicy == NoSpill)
};

// Workspace of one task (reals, without guards):
//   ra, da, la, ua [nbins]  IMATRA, IMATDA, IMATLA, IMATUA (BulkScratch)
//   ca, cx, cy [msc]        CAD = ca * (ESIN cx - ECOS cy) (LatencyTile, SPROSD)
//   fs [msc]                per-IS direction folds of own spectrum (LatencyTile, SINTGRL)
//   mask [mdc]              ANYBIN(ID) as 0/1 (LatencyTile, SWPSEL)
SWG_FN int32_t transport_workspace(int32_t mdc, int32_t msc) { return 4 * mdc * msc + 4 * msc + mdc; }

}  // namespace swg
