// Frozen Manager Contract (ADR-0008): Exact Nonlinear 4-Wave Physics (XNL / WRT) Plan & Evaluator ABI.
//
// Authority: docs/adr/ADR-0008-exact-xnl-wrt-gpu.md & docs/consortium/XNL_WRT_RESOLUTION.md.
// Ownership: Manager-frozen BEFORE parallel lane fan-out. Lanes consume this header verbatim and MUST NOT edit it.
// Single-source device subset (swg-kernels): POD structs & raw pointers only, zero STL/alloc/I/O/globals/bare double.
#pragma once
#include <cstdint>

#include "core/fn.h"
#include "core/policy.h"
#include "math/strict.h"
#include "phys/xnl/xnl_types.h"

namespace swg {
namespace phys {
namespace xnl {

// Explicit, never-silent XNL execution contract (ADR-0008 §1).
// Default is ALWAYS kStrict (0 IEEE-754 bit diffs vs pinned serial SWAN 41.51 bbd80445).
// kFast requires explicit opt-in (SWG_XNL_MODE=fast or API) and merges behind gpu-implemented.
enum class XnlMode : int32_t {
  kStrict = 0,
  kFast = 1,
};

// Fail-closed status codes returned by XNL plan builders, validators, and hoisted launchers.
enum class XnlPlanStatus : int32_t {
  kOk = 0,
  kInvalidConfig = 1,          // iquad not in {1,2,3} or iq_grid != 3 or iq_sym != 1
  kRefusedSearchGrid = 2,      // L0314: iq_search != 0 refused across every callable entry
  kRefusedExternalCfg = 3,     // L0314: external xnl4v5.cfg override refused
  kRefusedInvalidMode = 4,     // unknown SWG_XNL_MODE string or unauthorized fast mode
  kIndexWidthOverflow = 5,     // nkq or naq exceeds XnlRec48 uint8_t range without wide plan
  kVramBudgetExceeded = 6,     // required resident table/state memory exceeds pre-solve budget
  kSmemBudgetExceeded = 7,     // 2-Ring SMEM exceeds DeviceCaps opt-in (caller routes to Pull-P fallback)
  kInvalidDepthKey = 8,        // point depth key absent from resident plan
  kRuntimeError = 9,           // CUDA launch/copy or null-pointer contract violation
};

// Extended event / guard bitmask for ADR-0008 Mode 1 & Mode 2 paths (extends XnlEvent).
enum XnlCrownEvent : uint32_t {
  kXnlCrownNone = 0u,
  kXnlCrown2RingRan = 1u << 0,
  kXnlCrownPullPFallback = 1u << 1,
  kXnlCrownDeadTailElided = 1u << 2,
  kXnlCrownFastDeepCollapse = 1u << 3,
  kXnlCrownFastClassPruned = 1u << 4,
  kXnlCrownFastLumpActive = 1u << 5,
  kXnlCrownFastFroudeLadder = 1u << 6,
  kXnlCrownFastLagReused = 1u << 7,
  kXnlCrownFastBathyGuardFallback = 1u << 8,
  kXnlCrownNonFiniteGuard = 1u << 9,
};

// Compile-time mutant IDs for ADR-0008 (active ONLY under template<bool kMutants = true>).
enum XnlCrownMutant : int32_t {
  kXnlCrownMutNone = 0,
  kXnlCrownMutWrapRelOrder = 101,      // reduces equal-freq ia1 by relative delta instead of absolute ia1
  kXnlCrownMutEarlyHeldDiag = 102,     // drains ia1 > a before ik3 > ik1 outgoing updates
  kXnlCrownMutDeadTailOneEnd = 103,    // elides pair when only ONE endpoint exceeds isig_tail+1 (illegal)
  kXnlCrownMutSwapFirstRawDepth = 104, // uses last raw depth instead of first raw depth for IQUAD=53 key
  kXnlCrownMutSilentFast = 105,        // activates fast mode silently without opt-in flag
  kXnlCrownMutDropPreRescale = 106,    // skips local SINTGRL EMAX/ETOT rescale in hoist prep
  kXnlCrownMutSkipBndStrip = 107,      // skips Sweep-2/3/4 boundary hoist strip
  kXnlCrownMutStaleGen = 108,          // bypasses MEMNL4 generation tag check
};

// Strict contract predicate for 2-Ring / rotation-uniform full-circle SWAN XNL execution.
SWG_FN bool xnl_crown_strict_admissible(const XnlConfig& cfg) {
  return xnl_config_admissible(cfg) && (cfg.iq_grid == 3) && (cfg.iq_sym == 1);
}

// Verbatim 48-byte locus record (ADR-0008 Decision 1: 4 x uint8_t indices + 11 x float verbatim SWAN values).
// Stores exact precomputed bilinear weights, zz, and tail multipliers with zero FP reconstruction risk.
// Valid when nkq <= 255 and naq <= 255 (checked fail-closed by plan builder; SWAN default MSC=31, MDC=36).
struct alignas(16) XnlRec48 {
  uint8_t ik2;  // 0..nkq (0 => below k_min, wt_k2 == 0)
  uint8_t ia2;  // 1..naq (canonical iaref=1 frame; rotated by ibeta at runtime)
  uint8_t ik4;  // 0..nkq
  uint8_t ia4;  // 1..naq
  real w1k2;
  real w2k2;
  real w3k2;
  real w4k2;
  real w1k4;
  real w2k4;
  real w3k4;
  real w4k4;
  real zz;
  real t2;
  real t4;
};
static_assert(sizeof(XnlRec48) == 48, "XnlRec48 must remain exactly 48 bytes");

// Canonical rotation-uniform class descriptor for a fixed outer frequency ring ik1 and inner ring ik3.
// All MDC rotations of (ik1, ik3, s_delta_a) share rec_offset, nloc, itrans, and amem identically.
struct XnlClassDesc {
  uint16_t ik1;        // 1-based Fortran radial index 1..nkq
  uint16_t ik3;        // 1-based Fortran radial index ik1..nkq
  int16_t s_delta_a;   // signed angular offset (ia3 - ia1) wrapped to [-naq/2, +naq/2]
  uint8_t itrans;      // 1..6 exact SWAN Q_GETLOCUS transform case
  uint8_t nloc;        // 0..klocus active compacted locus records
  uint32_t rec_offset; // start index into XnlRec48 pool for this table
  real z_sum_abs;      // sum(|zz| * weight_bound) over locus (used by Mode 2 certified class pruning)
};

// Per-(ik1, ik3) ring header inside a single depth table.
struct XnlRingDesc {
  uint16_t ik1;           // 1..nkq
  uint16_t ik3;           // ik1..nkq
  uint32_t class_offset;  // start index in classes[]
  uint16_t class_count;   // number of signed angular offsets (<= 14 for ik3==ik1, <= 15 for ik3>ik1)
  uint16_t flags;         // bit 0: both_above_tail_ref (dead-tail elidable when iq_tail==1)
};

// Exact-order provenance record for a finite-depth (or deep) table key.
struct XnlDepthTableMeta {
  int32_t bq_key = 99999;          // 99999 (deep) or SWAN quantized depth key jdep
  real s_depth = real(2000.0f);    // SWAN stepped depth used for locus construction
  real first_raw_depth = real(2000.0f); // exact first raw grid depth hitting bq_key (SWAN provenance)
  int32_t n_records = 0;           // active XnlRec48 count in this key's slice
  int32_t n_classes = 0;           // active XnlClassDesc count
  int32_t n_rings = 0;             // active XnlRingDesc count
  uint32_t rec_base = 0;           // base offset into plan's flat XnlRec48 pool
  uint32_t class_base = 0;         // base offset into plan's flat XnlClassDesc pool
  uint32_t ring_base = 0;          // base offset into plan's flat XnlRingDesc pool
};

// Immutable POD view of a host-built, GPU-resident Mode-1 (or Mode-2) 2-Ring XNL plan.
// Zero per-point global pair scratch required: only AC2 input, MEMNL4 output, and per-point metadata!
struct XnlRingPlanView {
  XnlConfig cfg{};
  XnlMode mode = XnlMode::kStrict;
  int32_t nkq = 0;             // MSC
  int32_t naq = 0;             // MDC
  int32_t isig_tail = 0;       // last 1-based freq index < ff_tail * f_max (dead-tail threshold)
  int32_t max_ring_classes = 0;// <= 15 for default 75 deg / MDC=36
  int32_t n_tables = 0;        // 1 (IQUAD=51/52) or number of unique depth keys (IQUAD=53)
  uint64_t plan_hash = 0;      // FNV-1a / SHA-truncated provenance hash of spectral grid + cfg + keys

  // Constant spectral grid arrays (deep / base frame; IQUAD=53 recomputes per-point q_k/q_dk/q_kpow/q_cg).
  XnlSpectralView base_spec{};

  // Flat resident pools across all tables (indexed via tables[tid]).
  const XnlDepthTableMeta* tables = nullptr;  // [n_tables]
  const XnlRingDesc* rings = nullptr;         // flat across all tables
  const XnlClassDesc* classes = nullptr;      // flat across all tables
  const XnlRec48* records = nullptr;          // flat across all tables

  // Precomputed rotation wrap table & ring boundaries:
  //   ibeta_tab[ia1 - 1] (0-based): SWAN ibeta for 1-based direction ia1.
  //   row_ring_offset[tid * (nkq + 1) + (ik1 - 1)]: start index into rings[] for table tid, row ik1.
  const int16_t* ibeta_tab = nullptr;         // [naq]
  const uint32_t* row_ring_offset = nullptr;  // [n_tables * (nkq + 1)]
};

// Mode-2 (Fast) configuration flags & Froude-shifted ladder view (merges behind gpu-implemented).
struct XnlFastKnobs {
  bool enable_f1_deep_collapse = true;     // deep lambda^7.5 shift-invariant table (~40 classes)
  bool enable_f2_class_pruning = true;     // certified Zsum_class active-support pruning
  bool enable_f3_lump_quadrature = true;   // product quadrature lumping (n_lump nodes)
  bool enable_f4_froude_ladder = true;     // M=9 Froude-shifted master tables (0 rebuilds on bathy update)
  bool enable_f5_stationary_lag = false;   // opt-in lag m=2 (requires >=2 fresh confirming iters)
  int32_t lump_nodes = 12;                 // qualified in min 0-45 CPU sweep ({8, 12, 16})
  int32_t lag_stride = 1;                  // 1 = every iter (default), 2 = stationary lag
  real prune_eps = real(1.0e-4f);          // cumulative omitted source budget relative to max|S|
};

// Compact Froude-shifted finite-depth master ladder view (Mode 2 F4, ADR-0008 Decision 2).
// Depths h and h * r^2 share identical dimensionless k_tilde nodes shifted by 1 radial index:
//   zz_{h * r^2}(i1, i3) = r^{-15} * zz_h(i1 + 1, i3 + 1), zero spectrum/output remap!
struct XnlFroudeLadderView {
  int32_t n_masters = 0;            // M = 9 interleaved masters (or fallback per-key ladder)
  real freq_ratio = real(1.0f);     // SWAN geometric frequency ratio r = sigma[1] / sigma[0]
  real depth_min = real(0.5f);      // qualified ladder lower depth bound (m)
  real depth_max = real(500.0f);    // qualified ladder upper depth bound (m)
  real ref_depths[16] = {};         // master base depths h_m (m), m = 0..n_masters-1
  XnlRingPlanView master_plan{};    // resident master plan (n_tables == n_masters)
};

// Dynamic shared-memory calculator for the 2-Ring CUDA kernel (zero hardcoded arch constants).
// Layout: nspec[nkq*naq] + xnl[nkq*naq] + s_ring_diag[naq*max_diag] + s_ring_cur[naq*max_off] + pt_q[4*nkq].
SWG_FN int32_t xnl_2ring_smem_bytes(int32_t nkq, int32_t naq, int32_t max_ring_classes) {
  const int32_t nbins = nkq * naq;
  const int32_t max_diag = (max_ring_classes > 1) ? (max_ring_classes - 1) : 1;
  const int32_t max_off = (max_ring_classes > 0) ? max_ring_classes : 1;
  // Align each sub-buffer to 16 bytes for clean vector/shared access.
  auto align16 = [](int32_t b) -> int32_t { return (b + 15) & ~15; };
  int32_t bytes = 0;
  bytes += align16(nbins * static_cast<int32_t>(sizeof(real)));          // s_nspec
  bytes += align16(nbins * static_cast<int32_t>(sizeof(real)));          // s_xnl
  bytes += align16(naq * max_diag * static_cast<int32_t>(sizeof(real))); // s_ring_diag
  bytes += align16(naq * max_off * static_cast<int32_t>(sizeof(real)));  // s_ring_cur
  bytes += align16(5 * nkq * static_cast<int32_t>(sizeof(real)));        // q_k, q_dk, q_kpow, q_cg, q_sig
  bytes += align16(64);                                                  // reduction / scalar scratch
  return bytes;
}

// Unified hoisted-pass launch descriptor consumed by both S2 and M1-POS executors.
struct XnlHoistLaunchArgs {
  // Active point-case worklist for this sweep's first-visit set F_s (depth-sorted for L2 locality).
  int32_t n_work = 0;
  const int32_t* work_pt_idx = nullptr;     // [n_work] 0-based grid point index (0..mcgrd-1)
  const int32_t* work_case_idx = nullptr;   // [n_work] 0-based case index in [0..B-1]
  const int32_t* work_table_idx = nullptr;  // [n_work] prevalidated table index in [0..n_tables-1]

  // Strided multi-case spectral state (AC2 read-only; MEMNL4 written).
  // Element layout per case c, point p, dir id0 (0..naq-1), freq is0 (0..nkq-1):
  //   offset = c * ac2_case_stride + p * (naq * nkq) + is0 * naq + id0.
  const real* ac2 = nullptr;
  real* memnl4 = nullptr;
  int64_t ac2_case_stride = 0;
  int64_t memnl4_case_stride = 0;

  // Per-point physical depth & optional pre-evaluated local EMAX rescale factor (1.0f if no rescale).
  // Pure local prep ensures AC2 itself is NOT mutated prior to sweep SINTGRL!
  const real* depth = nullptr;             // [depth_case_stride * G]
  int64_t depth_case_stride = 0;
  const int32_t* case_depth_group = nullptr; // [B] maps case c -> depth group g (null => 0)
  const real* work_emax_scale = nullptr;   // [n_work] optional (null => 1.0f); local EMAX/ETOT factor

  // Diagnostics & compile-time mutant ID (ignored when template<bool kMutants=false>).
  uint32_t* work_events = nullptr;         // [n_work] optional per-work event bitmask
  int32_t mutant = kXnlCrownMutNone;
  bool elide_dead_tail = true;             // exact when cfg.iq_tail == 1 and diagnostic pre-tail not requested
};

}  // namespace xnl
}  // namespace phys
}  // namespace swg
