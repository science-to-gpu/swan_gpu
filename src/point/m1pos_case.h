// Host side of the unified M1-POS / M1-POS+ slice (lane m1b-m1pos-integrate, ADR-0006 §§1, 3).
// Loads all M1b inputs, enforces fail-closed admission, builds epoch-bound host tables (compiled with
// -ffp-contract=off in BOTH strict and prod profiles), supports per-case forcing tables for B=8 P2,
// and implements all 5 PRECOR iter-1 overrides & iter-2 restores.
#pragma once
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "abi/gate.h"
#include "phys/xnl/xnl_plan_build.h"
#include "phys/xnl/xnl_tables.h"
#include "point/m1pos_model.h"
#include "point/tcase.h"

namespace swg {

struct M1PosInput {
  TInput t;
  std::vector<float> pbot;    // PBOT(>=3; SWAN exports SIZE(PBOT) = MBOT; IBOT 2/3 need >= 5: PBOT(2) cfw, PBOT(4) Mf, PBOT(5) kn)
  std::vector<float> psurf;   // PSURF(>=2)
  std::vector<float> pwind;   // PWIND(40)
  std::vector<float> pwcap;   // PWCAP(15)
  std::vector<float> pquad;   // PQUAD(>=5)
  std::vector<float> ptriad;  // PTRIAD(>=10)
  int32_t ifrsrf = -1;
  int32_t idisrf = -1;
  int32_t varfr = -1;
  int32_t idrag = 0;
  int32_t iwccur = 0;
  int32_t varwi = 0;
  int32_t jwx2 = 0, jwy2 = 0, jaice2 = 0;
  int32_t jtgt[kM1NumTargets] = {};
  float u10 = 0.f, wdic = 0.f, alpc = 0.f, frinth = 0.f, rearth = 0.f;
  // Newly exported host scalars (swghost.f90 PUT_CASE; absent in legacy capsules unless supplied)
  bool have_yoffs = false;
  float yoffs = 0.f;
  bool have_xoffs = false;
  float xoffs = 0.f;
  bool have_cdcap = false;
  float cdcap = 0.f;
  bool have_tcoll = false;
  int32_t tcoll = 0;
  bool have_msc4d = false;
  int32_t msc4d = 0;
  bool have_icewind = false;
  float icewind = 0.f;
  // lane m1b-promote-debt (swghost.f90 PUT_CASE next to DNORTH; absent in older capsules)
  bool have_bnaut = false;   // SET NAUTICAL convention: 0 Cartesian, 1 Nautical (validated in {0, 1})
  int32_t bnaut = 0;
  bool have_nbspec = false;  // number of boundary spectra (SWCOMM2 NBSPEC); M1-POS refuses an unexported NBSPEC
  int32_t nbspec = 0;
  // lane m3-varcf-b1 (swghost.f90 PUT_CASE JFRC2/JFRC3; absent in older capsules): COMPDA column of the variable
  // friction coefficient FRCOEF (VARFR, swanpre1.ftn:4351-4357, swanmain.ftn:5214-5219); 1 (= unused) otherwise
  bool have_jfrc2 = false;
  int32_t jfrc2 = 1;
  bool have_jfrc3 = false;
  int32_t jfrc3 = 1;
  // lane m3-nstat-fullphys (SP-B): optional WAVAGE anti-GSE wave age (default 0. when not exported by host)
  bool have_wavage = false;
  float wavage = 0.f;
  // ADR-0008 exact XNL/WRT (IQUAD=51/52/53) authoritative L0314 guards & optional mode overrides
  bool have_xnl_iq_search = false;
  int32_t xnl_iq_search = 0;
  bool have_xnl_cfg_present = false;
  int32_t xnl_cfg_present = 0;
  const char* xnl_mode_override = nullptr;  // nullptr -> read SWG_XNL_MODE (defaults to strict)
  const char* xnl_lag_override = nullptr;   // nullptr -> read SWG_XNL_LAG (defaults to 1)
  bool xnl_allow_fast_opt_in = false;       // explicit opt-in required for SWG_XNL_MODE=fast
};

struct M1PosBuildOptions {
  TBuildOptions tb;
  int32_t mutant = kM1MutNone;
  bool q3_canary = false;
  // D-S21-SPEED: skip the default forcing epoch (tab.forcing tables left empty, frozen_p_ok still set) when the
  // caller uploads build_m1pos_forcing output for every solved case (Stage-21 CUDA rebind). IWIND == 0: no effect.
  bool skip_forcing = false;
  // Disable SMEM DISSURF-only (dsxs_fast) routing and build generic kM1ModeAdddis tables (used for forced-serial
  // ADDDIS reference checks and generic-v3 benchmarks).
  bool force_generic_adddis = false;
  // Optional extra depths (e.g. G=B multi-case IQUAD=53 depth palette) registered into xnl_ring_plan at table build.
  // For heterogeneous IQUAD=53 G=B batches where cases may share a 0.1 m bq_key with distinct seeding raw depths,
  // prefer xnl_extra_depth_groups (one full serial grid depth vector per extra case); flat xnl_extra_depths whose
  // length is a multiple of (npoint - 1) is also split into per-case depth groups automatically.
  std::vector<real> xnl_extra_depths;
  std::vector<std::vector<real>> xnl_extra_depth_groups;
};

// Forcing-epoch frozen tables (can be shared G_f=1 or per-case G_f=B for heterogeneous P2 batches).
struct M1PosForcing {
  std::vector<M1PosWPoint> wpt;  // [npoint]
  std::vector<real> dirdis;      // [npoint * mdc]
  std::vector<real> fz_halfp;    // [npoint * msc]
  std::vector<real> fz_f2pow;    // [npoint * msc]
  std::vector<real> fz_fac2;     // [npoint * msc]
  bool frozen_p_ok = false;
};

struct M1PosTables {
  TTables t;
  std::vector<real> sigpow6;     // [6 * msc]
  std::vector<real> dep2;        // [npoint]
  std::vector<SbotEntry> sbot;   // [npoint * msc] (empty if ibot == 0); IBOT 2/3: facb = (SPCSIG/SINH(KD))**2
  std::vector<real> frcoef;      // [npoint] COMPDA(:,JFRC2) (IBOT 2/3 with VARFR; empty otherwise)
  std::vector<real> coslat;      // [npoint] (empty if kspher == 0)
  std::vector<real> tanlat;      // [npoint] (empty if kspher == 0)
  std::vector<real> af11;        // [snl2.mscmax] (empty if iquad == 0)
  std::vector<real> qtl1;        // DCTA [2 * msc4d] (empty if itriad != 5)
  std::vector<int16_t> pair_is1; // DCTA [msc4d] 0-based IS1
  std::vector<int16_t> pair_is2; // DCTA [msc4d] 0-based IS2
  std::vector<real> lta_qtl2;    // LTA [npoint * 2 * msc] (empty if itriad != 1)
  // lane m3-nstat-fullphys (SP-B): DYNDEP=1 + ITFRE=1 SPROSD CAS & PROPSC=3 S&L tables (empty when unused)
  std::vector<real> cas;         // [npoint * msc] SPROSD CAS(k,is) = CAST1*CAST2 (empty when !has_dyndep_itfre)
  std::vector<real> cgo_dep1;    // [npoint * msc] SWAPAR(DEP1) CGO for PROPSC=3 (empty when !has_sl or DEP1==DEP2)
  std::vector<M1PosSlTask> sl_tasks[4];  // [ntasks] level-ordered 13-pt stencil + PROPSL==3 flag (empty when !has_sl)
  M1PosForcing forcing;          // default case-0 / shared forcing epoch
  M1PosParams base{};
  M1PosPrecorState precor_saved{};
  bool precor = false;           // IWIND >= 3 && NSTATC == 0 && ICOND != 4
  bool has_dyndep_itfre = false; // (DYNDEP || ICUR) && ITFRE != 0 && INT(PNUMS(8)) == 1 -> STRSSI + SWSIP
  bool has_sl = false;           // PROPSC == 3 (S&L third-order nonstationary scheme)
  // ADR-0008 hoisted XNL/WRT (IQUAD=51/52/53) 2-Ring host plan & slab VRAM estimate (empty when IQUAD not in 51..53)
  bool has_xnl = false;
  phys::xnl::XnlConfig xnl_cfg{};
  std::shared_ptr<const phys::xnl::XnlRingPlanHost> xnl_ring_plan;
  std::vector<real> xnl_spcdir;  // [mdc] spectral angles in radians (preserved for mutant plan rebuilds)
  uint64_t xnl_plan_bytes = 0;
  M1PosMode mode = kM1ModeFast;
  int32_t nextra = 0;            // distinct extra device columns beyond kNumCols
  int32_t extra_j[kM1MaxExtraCols] = {};
  uint32_t extra_zero = 0;       // bit i -> extra_j[i] in zero_cols
  int32_t ws_reals = 0;
  int64_t sbot_on = 0;
  int64_t sph_checked = 0;
  int64_t dspher_points = 0;
  int64_t snl2_sector_tasks = 0;
  int64_t sl_active_tasks = 0;
  int64_t sl_downgraded_tasks = 0;
  float sl_max_myu = 0.f;
  // D-S21-SPEED (lane stage21-fast-rebind): != 0 iff sched[]/exec_sched[] (and every other depth-independent field)
  // are those of the M1PosRebindTemplate with this token (m1pos_fast_rebind); build_m1pos_tables leaves 0. The CUDA
  // rebind skips the schedule re-upload when the executor's resident schedule carries the same token.
  uint64_t sched_token = 0;
  uint64_t rebind_stamp = 0;  // != 0: unique id of the m1pos_fast_rebind call that produced the per-hour fields
};

bool load_m1pos_input(const EntrySource& src, M1PosInput* out, std::string* err);
// What the M1-POS implementation computes (option domains, host exports, column aliasing). Kernel-level unit
// tests of synthetic decks use this; it is NOT an admission predicate.
bool m1pos_supported(const M1PosInput& in, std::string* why);
// Admission of a solve at an explicit promotion level (lane/validation replay tools & admission unit tests):
// m1pos_supported AND every arm has an oracle fixture (review m1b-m1pos-2026-12-07 §3.4) AND unpromoted SP-B
// combinations (NSTATC!=0, ICOND==4, DYNDEP!=0, PROPSC==3) require admit_from <= FeatureStatus::GpuImplemented.
bool m1pos_admissible_for_status(const M1PosInput& in, FeatureStatus admit_from, std::string* why);
// Shared admission predicate called by EVERY entry (hosted session, swg-serve, FullPhysEngine, m1pos_bench):
// derives admit_from strictly from validation_hooks() (always GpuValidated in release binaries; GpuImplemented
// ONLY in validation targets with SWG_ADMIT=implemented).
bool m1pos_admissible(const M1PosInput& in, std::string* why);
// TANH saturation of the frozen Westhuysen P table: tanhf(x) == 1.0f for every float x >= kTanhOneF (0x41102cb4).
constexpr float kTanhOneF = 9.01091385f;
float westhuysen_tanh(float arg);
bool build_m1pos_forcing(const M1PosInput& in, const TTables& t, const float* wx_col, const float* wy_col, float u10, float wdic,
                         bool varwi, M1PosForcing* out, std::string* err);
bool build_m1pos_tables(const M1PosInput& in, const M1PosBuildOptions& opt, M1PosTables* out, std::string* err);

// ---- D-S21-SPEED (lane stage21-fast-rebind): Stage-21 base-topology fast rebind ----------------------------------
// The Stage-21 hour h differs from the base capsule ONLY in COMPDA (DEP1/DEP2/DEP3 = BOTLEV_h + WLEV_h, wind) and,
// with a wet_mask, in KGRPNT_h, which keeps the base slot number of every surviving cell and sets masked/removed cells
// to 1 (stage21_bind_wet_mask). Everything build_m1pos_tables derives from the grid alone (visitation, level schedule,
// conflict set, DAG, CSR/succ2, SWGEOM metrics, spherical factors, nonlinear constants, parameters) is therefore
// computed ONCE from the base and only the depth-dependent fields are rewritten in place every hour:
//   * KGRPNT_h == KGRPNT_base: the result is identical, field for field, to build_m1pos_tables (unit-tested).
//   * KGRPNT_h a strict subset: the base schedule is kept (a superset of the hour's tasks); a task whose own cell is
//     masked ("orphan") gets flags = kTNoUpwind (the point function returns before reading or writing any state:
//     identical to SWAN never visiting it), every surviving task is identical to the hour's full build (neighbour slots
//     of masked cells read as 1; the serial rank is the grid-visit rank, independent of the mask), and the base DAG restricted to the
//     surviving tasks contains every conflict edge of the hour's own DAG (same structural stencil, subset of points).
//   * SWPSEL: a task's sector is reused from the base ONLY when it is provably independent of CGO(1) (axis-aligned
//     metrics, (RDX1 == 0 || RDY1 == 0) && (RDX2 == 0 || RDY2 == 0), and CGO(1) inside the interval where no product
//     of the CAXMID/CAYMID chain can underflow, overflow or change sign); every other task runs the exact SWPSEL.
// Any condition the fast path does not reproduce (an arm build_m1pos_tables would refuse, a non-finite value, options
// outside the template's domain) makes m1pos_fast_rebind return false, and the caller runs build_m1pos_tables, which
// reproduces the exact result or error message.
struct M1PosRebindTask {
  int32_t kc[7] = {1, 1, 1, 1, 1, 1, 1};  // base KCGRD(1..7) (TTask::k)
  int32_t rank = 0, ix = 0, iy = 0;
  int32_t pos = 0;                         // position in the level order (sched.order)
  uint8_t outside = 0;                     // bit ic (2..7): stencil point ic is outside the grid
  uint8_t has_geom = 0;                    // base KC(2) > 1 && KC(3) > 1: SWGEOM metrics below are evaluated
  uint8_t geom_finite = 0;                 // all four unscaled metrics finite
  uint8_t sec_cached = 0;                  // sector below is CGO(1)-invariant on [cg_lo, cg_hi]
  real rdx[2] = {0, 0}, rdy[2] = {0, 0};   // SWGEOM (swancom5.ftn:170-192), unscaled
  real rdx_f[2] = {0, 0}, rdy_f[2] = {0, 0};    // final metrics of an active task (KSPHER: sph_scale_metrics)
  real rdx0_f[2] = {0, 0}, rdy0_f[2] = {0, 0};  // final metrics of a task without metrics (0, scaled when KSPHER)
  double cg_lo = 0.0, cg_hi = -1.0;
  int32_t idcmin = 9, idcmax = -9, idtot = 0;
  uint64_t mask_lo = 0, mask_hi = 0;
  int32_t sec_errors = 0, sec_zeros = 0;
};

struct M1PosRebindTemplate {
  uint64_t token = 0;                  // process-unique, != 0 once built
  M1PosTables base;                    // depth-independent fields of the base build (per-hour arrays cleared)
  std::vector<M1PosRebindTask> task[4];  // serial task order of the base visitation
  std::vector<int32_t> kgrpnt_base;    // [MXC*MYC]
  std::vector<real> coslat_base, tanlat_base;  // [npoint] (KSPHER > 0)
  TDepthConst dc;
  TInput tview;                        // the transport view build_m1pos_tables hands to build_tables (base arrays)
  // identity of the borrowed base arrays the template was derived from (an hour must borrow the same ones)
  const float* xcgrid = nullptr;
  const float* ycgrid = nullptr;
  const float* spcsig = nullptr;
  const float* spcdir = nullptr;
  int32_t mxc = 0, myc = 0, mcgrd = 0, mdc = 0, msc = 0, propsc = 1;
  uint64_t base_param_ep = 0;
  int64_t ntasks_cached = 0, ntasks_geom = 0;  // diagnostics: tasks with a CGO-invariant sector / with metrics
};

// Per-worker scratch of m1pos_fast_rebind (reused across hours, no per-hour allocation after the first).
struct M1PosRebindScratch {
  std::vector<uint8_t> slot_on;  // [npoint]
  std::vector<uint8_t> anybin;   // [mdc]
  std::vector<float> sinh_kd;    // [msc]
  // delta reference: slot states of the previous successful call into prev_out (valid while prev_out still carries
  // prev_stamp), and per task whether its last record came from the exact SWPSEL (CGO-dependent: always rebuilt)
  std::vector<uint8_t> prev_state, cur_state;
  std::vector<uint8_t> task_exact[4];
  const M1PosTables* prev_out = nullptr;
  uint64_t prev_stamp = 0, prev_token = 0;
  bool prev_valid = false;
  int64_t fast = 0, fallback = 0, exact_swpsel = 0, tasks_rebuilt = 0;
  double phase_ms[6] = {0, 0, 0, 0, 0, 0};  // cumulative: subset/structure, depth+SBOT, masks+epochs, tasks, checks+sph, forcing+SNL2
};

// Builds the template from the base input and its build_m1pos_tables(in, {}) result. Returns false (with *why) when
// the deck is outside the fast-rebind domain (PROPSC 3, DYNDEP+ITFRE, ITRIAD 1, mutants, unproven base schedule,
// ONED/KREPTX); callers then always run build_m1pos_tables. On success base_tab->sched_token = tpl->token.
bool m1pos_rebind_template_build(const M1PosInput& in, M1PosTables* base_tab, M1PosRebindTemplate* tpl, std::string* why);
// Rewrites *out in place for the hour input `in` (same capsule as the template's base; COMPDA and optionally KGRPNT
// replaced). true: *out equals the build described above and out->sched_token == tpl.token. false: not applicable
// (*why says which condition); *out is left with sched_token = 0 and MUST be rebuilt by build_m1pos_tables.
bool m1pos_fast_rebind(const M1PosRebindTemplate& tpl, const M1PosInput& in, const M1PosBuildOptions& opt, M1PosTables* out,
                       M1PosRebindScratch* scr, std::string* why);

// Applies all 5 PRECOR iter-1 overrides (iter == 1) or restores user values from precor_saved (iter >= 2).
// If mutant == kM1MutPrecorDrop, iter-1 overrides are intentionally skipped (gate mutant).
M1PosParams m1pos_iter_params(const M1PosTables& tab, int32_t iter, int32_t canary, bool frozen_p, int32_t adddis_path = kM1AdddisPathAuto);

// Host reference of DCTA QTRI2 for one wet/dry point (used in V0 bitwise proof against on-the-fly dcta_regen_qtl2).
void m1pos_dcta_qtl2_ref_point(const M1PosTables& tab, int32_t msc, const float* spcsig, float grav, float dep, float depmin,
                               real* out_qtl2);

// Uncovered-event summary; empty string when clean.
std::string m1pos_uncovered_events(const unsigned long long cnt[kM1NumCounters]);

// Exact COMPDA column target names in kM1Tgt* order.
const char* const* m1pos_target_names();

// Integer scalar names that define COMPDA/grid state mapping for swg_sync(SWG_TO_HOST).
const std::vector<const char*>& m1pos_state_map_names();

// Stored DCTA QTL2 [k][2*msc4d] soft cap of the M1-POS executors (m1pos_exec_cpu.cpp / m1pos_exec_cuda.cu kSoftCapBytes):
// a deck whose stored QTL2 is larger always runs the on-the-fly QTL2 (10^6-pt DCTA: 3.97 GB -> OTF, R1 <= 7.2 GB).
constexpr uint64_t kM1Qtl2StoredSoftCapBytes = 256ull * 1024ull * 1024ull;

// Memory budget of one M1-POS executor arena (an upper bound of the arena the cpu and cuda executors plan; review
// m6-fullphys-speed B8, lane m2-post29-debt). Every region of m1pos_exec_{cpu,cuda} is counted with its 256-byte arena
// alignment: AC2, columns, case states, convergence history [B][kConvNumArrays][k] + summary [B] + mask [k] (INSAC /
// SWSTPC on the device), convergence record, depth tables, CLOC + CGO/CLOC (SMEM-tile SPROSD tables), spectral tables,
// SBOT (+ the IBOT 2/3 VARFR FRCOEF plane [k], counted with SBOT), COSLAT/TANLAT, forcing epochs, AF11, DCTA QTL1 +
// pairs, LTA QTL2, the 4 sweep views, the 4 task geometry/state tables, the worker slots, the cuda queue executor's
// schedule (executor_cuda.cuh plan_and_reserve: queue slots + dependency counters 2 x 4 B per task instance = 8*B*np,
// and per sweep the indegree, root and successor tables, <= 4 x (4 + 4 + 12) B per task = 80*np; lane m3-varcf-b1,
// closes review #30 Class-B #2 D-30-B2: above B*np ~ 8.4M these outgrew the 64 MiB slack), plus the stored DCTA QTL2
// allowance when it is <= kM1Qtl2StoredSoftCapBytes (so hosted, serve and batch arenas may keep QTL2 stored exactly
// like the bench/lockstep tools) and a 64 MiB schedule slack.
// Non-decreasing in ncase and nforcing (FullPhysEngine::max_cases relies on it) and in npoint except where the stored
// QTL2 crosses the soft cap (above it the executors run OTF and the allowance is dropped).
uint64_t m1pos_budget_bytes(int32_t ncase, int32_t nforcing, int32_t npoint, int32_t mdc, int32_t msc, int32_t ncols_dev,
                            int32_t ws_reals, int32_t max_width, bool has_sbot, bool has_sph, bool has_wind, bool has_wcap,
                            int32_t itriad, int32_t msc4d, int32_t af11_len, bool has_ac1 = false, bool has_dyndep_itfre = false,
                            bool has_sl = false, int32_t ndepth = 1, int32_t iquad = 0, uint64_t xnl_plan_bytes = 0);

}  // namespace swg
