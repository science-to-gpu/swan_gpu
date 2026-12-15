// Frozen Manager Contract (ADR-0008): Pre-Sweep XNL Hoisting & M1-POS FILNL3 Executor Interface.
//
// Authority: docs/adr/ADR-0008-exact-xnl-wrt-gpu.md & docs/consortium/XNL_WRT_RESOLUTION.md.
// Ownership: Manager-frozen BEFORE parallel lane fan-out. Lanes consume this header verbatim and MUST NOT edit it.
// Single-source device subset (swg-kernels): POD structs & raw pointers only, zero STL/alloc/I/O/globals/bare double.
#pragma once
#include <cstdint>

#include "core/fn.h"
#include "core/policy.h"
#include "math/strict.h"
#include "phys/xnl/xnl_plan_contract.h"

namespace swg {

// First-visit sweep epochs for SWAN 41.51 swancom1.ftn:7739-7745 (KREPTX == 0, !LPREDT).
// Every wet point evaluates SWINTFXNL at most once per iteration at its exact first-visit sweep:
//   Sweep 1 (F1): interior wet points visited in sweep 1
//   Sweep 2 (F2): IX == 1 boundary column
//   Sweep 3 (F3): IY == 1 boundary row (when !oned)
//   Sweep 4 (F4): (IX == MXC && IY == 1) corner point (when !oned)
enum class XnlHoistEpoch : int32_t {
  kNone = 0,
  kSweep1Interior = 1,
  kSweep2WestCol = 2,
  kSweep3SouthRow = 3,
  kSweep4SeCorner = 4,
};

// Explicit fail-closed reasons why pre-sweep hoisting cannot run for a deck/iteration.
enum class XnlHoistRefusal : int32_t {
  kAdmitted = 0,
  kNotXnlIquad = 1,          // IQUAD not in {51, 52, 53}
  kLpredtIter1 = 2,          // stationary cold-start iter==1 with SPREDT active -> stay in-level for iter 1
  kKreptxNonZero = 3,        // KREPTX != 0 visits IX==1 twice -> fail closed / stay in-level
  kSearchGridForbidden = 4,  // L0314: iq_search != 0 refused across all entries
  kExternalCfgForbidden = 5, // L0314: external xnl4v5.cfg refused
  kNonFullCircle = 6,        // iq_grid != 3 or iq_sym != 1 -> stay in-level / CPU fallback
  kUnqualifiedMode = 7,      // invalid SWG_XNL_MODE or unauthorized fast-mode request
  kPlanUnavailable = 8,      // resident plan missing or VRAM budget exceeded
};

// Pure local hoist-eligibility predicate (zero side effects; matches swancom1.ftn:1621-1815, 7739-7745).
SWG_FN XnlHoistRefusal xnl_check_hoist_admissible(int32_t iquad, int32_t iter, bool lpredt, int32_t kreptx,
                                                  const phys::xnl::XnlConfig& cfg) {
  if (iquad != 51 && iquad != 52 && iquad != 53) return XnlHoistRefusal::kNotXnlIquad;
  if (cfg.iquad != (iquad - 50)) return XnlHoistRefusal::kNotXnlIquad;
  if (cfg.iq_search != 0) return XnlHoistRefusal::kSearchGridForbidden;
  if (!phys::xnl::xnl_crown_strict_admissible(cfg)) return XnlHoistRefusal::kNonFullCircle;
  if (kreptx != 0) return XnlHoistRefusal::kKreptxNonZero;
  if (lpredt && iter == 1) return XnlHoistRefusal::kLpredtIter1;
  return XnlHoistRefusal::kAdmitted;
}

// Pure local input preparation result for one (point, case) prior to Sweep s.
// Replicates SWAN's exact SINTGRL EMAX/ETOT rescale factor & URSELL < PTRIAD(3) gate WITHOUT mutating AC2.
struct XnlHoistPointPrep {
  bool eligible = false;          // true iff point is wet, >= DEPMIN, active in F_s, and URSELL < PTRIAD(3)
  bool emax_rescaled = false;     // true iff ISURF >= 1 && ETOT > EMAX fired locally
  real emax_scale = real(1.0f);   // exact EMAX / ETOT factor applied on-the-fly when reading AC2
  real ursell = real(0.0f);       // local Ursell number for diagnostics / parity proof
};

// Generation-tagged MEMNL4 binding passed into M1-POS (kSmemMemnl4) and S2 FILNL3 consumers.
// Every hoisted pass increments generation; consumer asserts expected_gen == generation (guards stale reuse).
struct XnlMemnl4View {
  const real* memnl4 = nullptr;      // [B * case_stride], layout (id0 + mdc * is0) per point
  int64_t case_stride = 0;           // mcgrd * mdc * msc
  uint64_t generation = 0;           // monotonic tag incremented on every hoisted MEMNL4 write
  int32_t iquad = 0;                 // 51, 52, or 53
  phys::xnl::XnlMode mode = phys::xnl::XnlMode::kStrict;
  bool active = false;
};

// Shadow-validation counters for D1 localization (compiled into validation builds / tests).
// When shadow validation runs, in-sweep evaluation compares bit-for-bit against hoisted MEMNL4.
struct XnlHoistShadowStats {
  uint64_t points_hoisted = 0;
  uint64_t points_skipped_ursell = 0;
  uint64_t points_emax_rescaled = 0;
  uint64_t shadow_bins_checked = 0;
  uint64_t shadow_mismatch = 0;      // MUST be 0 on all Mode-1 strict decks!
  int32_t first_mismatch_pt = -1;
  int32_t first_mismatch_bin = -1;
  uint32_t first_hoist_bits = 0;
  uint32_t first_ref_bits = 0;
};

// Exact SWAN 41.51 FILNL3 sign-split contribution for one spectral bin (swancom4.ftn:2774-2780).
// Shared single-source helper so M1-POS kSmemMemnl4 and S2 execute identical IEEE-754 operations.
SWG_FN void xnl_filnl3_bin_update(real memnl4_val, real ac2_val, real* imatra, real* imatda,
                                  real* redc0, real* redc1) {
  using namespace swg::math::detail;
  if (memnl4_val > real(0.0f)) {
    *imatra = add_f(*imatra, memnl4_val);
    if (redc0) *redc0 = add_f(*redc0, memnl4_val);
  } else {
    const real denom = ac2_val > real(1.0e-18f) ? ac2_val : real(1.0e-18f);
    const real ratio = div_f(memnl4_val, denom);
    *imatda = sub_f(*imatda, ratio);
    if (redc1) *redc1 = add_f(*redc1, ratio);
  }
}

}  // namespace swg
