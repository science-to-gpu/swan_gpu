// Host side of the transport slice: the normalized state as the solver needs it (TInput), the
// admission predicate (which configurations the slice is validated for), and the per-epoch tables
// (wave-number tables, task tables with stencil, geometry and direction sector, level schedules).
#pragma once
#include <cstdint>
#include <string>
#include <vector>

#include "capsule/capsule.h"
#include "core/executor.h"
#include "point/tmodel.h"
#include "sched/dag.h"
#include "sched/sched.h"

namespace swg {

// Named entries of a normalized state: a capsule (replay) or the live host spec (C ABI).
class EntrySource {
 public:
  virtual ~EntrySource() = default;
  // data pointer of the entry (and its meta), nullptr when absent
  virtual const void* find(const std::string& name, EntryMeta* meta) const = 0;
  // enumerate all declared entry names (used by load_tinput to validate every declared FP32/FP64 entry)
  virtual void list_names(std::vector<std::string>* names) const { (void)names; }
};

class CapsuleSource final : public EntrySource {
 public:
  explicit CapsuleSource(const Capsule& c) : c_(c) {}
  const void* find(const std::string& name, EntryMeta* meta) const override;
  void list_names(std::vector<std::string>* names) const override;

 private:
  const Capsule& c_;
};

struct TInput {
  // dimensions
  int32_t optg = 0, mxc = 0, myc = 0, mcgrd = 0, mdc = 0, msc = 0, mcmvar = 0;
  // options (SWAN names, effective values)
  int32_t oned = 0, kreptx = 0, kspher = 0, parll = 0, nproc = 1;
  int32_t propsc = 0, propfl = -1, nstatc = 0, itermx = 0, icond = 0, igen = 0;
  int32_t iwind = 0, iwcap = 0, iquad = 0, itriad = 0, ibot = 0, isurf = 0, icur = 0, lsetup = 0, idiffr = 0;
  int32_t numobs = 0, iveg = 0, imud = 0, iice = 0, iturbv = 0, ibrag = 0, iqcm = 0, lsrfb = 0;
  int32_t irefr = 0, itfre = 0, dyndep = 0, acupda = 0, brescl = 0, ladds = 0, fulcir = 0, csetup = 1;
  int32_t nptst = 0, itest = 0, it = 0, mtc = 0;
  int32_t ibiph = -1, itrace = -1;  // biphase model (SWBIPM runs for 3 whatever ITRIAD is); subroutine trace count
  int32_t out_qb = -1;  // 1 = an output request reads QB, 0 = none, -1 = the host did not say
  float depmin = 0, ddir = 0, frintf = 0, grav = 0, pi = 0;
  double rdtim = 0, dt = 0, timco = 0;  // REAL*8 in SWAN
  bool have_rdtim = false, have_dt = false, have_timco = false;
  std::vector<float> pnums, pwtail;
  // COMPDA columns (1-based)
  int32_t jdp1 = 0, jdp2 = 0, jhs = 0, jubot = 0, jpbot = 0, jqb = 0, jursel = 0, jbiph = 0, jdhs = 0, jdtm = 0;
  std::vector<int32_t> zero_cols;  // distinct columns SWCOMP zeroes at the start of every iteration
  // arrays (borrowed)
  const int32_t* kgrpnt = nullptr;
  const float* xcgrid = nullptr;
  const float* ycgrid = nullptr;
  const float* spcsig = nullptr;
  const float* spcdir = nullptr;  // (MDC,6)
  const float* sigpow = nullptr;  // (MSC,6) when the host exported it, else null
  const float* compda = nullptr;  // (MCGRD,MCMVAR)
  const float* ac2 = nullptr;     // (MDC,MSC,MCGRD)
  const float* ac1 = nullptr;     // same shape, or null when not allocated
  // boundary grid points (swanmain.ftn SWPREP): BGRIDP(6*NBGRPT), entry i = (point, flag, weight, k1, -, k2)
  int32_t nbgrpt = 0;
  const int32_t* bgridp = nullptr;
  bool have_bgridp = false;       // the host exported the list (an empty list counts)
  sched::SweepBounds sweep[4];
  sched::StructGrid grid;

  int32_t nbins() const { return mdc * msc; }
  const float* col(int32_t j) const { return compda + static_cast<int64_t>(j - 1) * mcgrd; }
};

// Reads and validates the structural part. Refuses anything inconsistent (dimensions, shapes) and every
// non-finite value among what it copies or the tables are built from: the scalars, the option vectors, every
// other declared REAL entry of the source, the grid and spectral arrays and COMPDA. The state arrays AC2/AC1
// stay borrowed and are NOT scanned here: whether they are finite is a property of their contents at
// admission, and transport_admissible() checks exactly that — so a load followed by an admission reads the
// state once. A loaded input is not an admitted one.
bool load_tinput(const EntrySource& src, TInput* in, std::string* err);

// The integer scalars that say where the solve's state lives in the host arrays: the dimensions of
// AC2/COMPDA and every COMPDA column index the slice reads, writes or zeroes (the names load_tinput
// requires). A destination of the solved state must declare the same values (swg_sync, finding E).
const std::vector<const char*>& transport_state_map_names();

// The admission predicate of the transport slice: true only for configurations every branch of which
// is covered by an oracle fixture of lane m1a-transport. *why names the first reason on refusal.
// Every call validates the CURRENT contents of every array the input borrows (AC2, AC1, COMPDA, grid,
// spectral axes) and its scalars: a TInput carries no "already checked" state, so a copy, a rebound pointer
// or a buffer rewritten since the load cannot be admitted on an earlier scan (fifth-pass critic E).
bool transport_admissible(const TInput& in, std::string* why);

struct TTables {
  int32_t npoint = 0, msc = 0, mdc = 0;
  std::vector<real> kwave, cgo, sinh2;   // [point][is]
  std::vector<real> cloc, cgo_div_cloc;  // [point][is]: SPCSIG/KWAVE and CGO/CLOC (exact SPROSD depth-epoch precompute)
  std::vector<real> sigpow;              // [3][is]
  std::vector<real> ecos, esin;          // [id]
  std::vector<uint8_t> conv_mask;        // [npoint] bit 0 = visited (kgrpnt), bit 1 = wet (dep2 > depmin)
  std::vector<TTask> tasks[4];           // active visits in serial order
  sched::Schedule sched[4];              // anti-diagonal levels (design §4.1)
  std::vector<TTask> level_tasks[4];     // tasks in (level, serial rank) order (compat / inspection)
  // ADR-0006 §3 split geometry + epoch-keyed state + conflict DAG for unified Executor
  std::vector<TTaskGeom> level_geom[4];  // shared immutable geometry (always retains geometric k[5..6])
  std::vector<TTaskState> level_state[4];// epoch-keyed per-group dynamic state (wetness/scheme/sector)
  TTaskEpochKey epoch_key[4];            // (depth, forcing, param, sweep) epoch key per sweep
  SweepSchedule exec_sched[4];           // unified executor schedule + proven conflict DAG
  int64_t visits[4] = {0, 0, 0, 0};      // all loop iterations incl. the slot-1 visits
  int64_t swpsel_errors = 0;             // sectors for which SWPSEL would print an error line
  // table-side branch witnesses and arms without a fixture (the latter refuse the build)
  int64_t kscip_arms[4] = {0, 0, 0, 0};  // KSCIP1 per (wet point, IS): deep, intermediate, shallow (SND < 1e-6), SND exactly on a threshold
  int64_t sectors = 0, sector_single = 0, swpsel_zero = 0;  // sectors with bins; of one direction; with a projection exactly +-0
  int32_t max_width = 0, max_levels = 0;
  int32_t max_sector_dirs = 0;           // dynamic max(idcmax - idcmin + 1) across active tasks (NEVER MDC/4!)
  int32_t max_sector_dirs_sweep[4] = {0, 0, 0, 0};
  TParams params;                        // case constants (predictor/stop_after/mutant = 0)
  // proof of the schedule against the conflict set of the scheme's stencil (design §4.1)
  int64_t proof_edges = 0, proof_violations = 0, n_raw = 0, n_war = 0, n_waw = 0;
  std::string proof_first;               // first violation, empty when proven
  std::string mutant_note;               // what a schedule mutant changed
};

// mutant switch for the gate: SPROSD guard evaluated on DEP2 instead of DEP1
struct TBuildOptions {
  bool mutant_sprosd_dep2 = false;
  // schedule mutants (sweep 1): one task moved into the first level (it reads its upwind points from
  // the wrong time level); one dependency edge dropped before the levels are derived
  bool mutant_early_task = false;
  bool mutant_drop_edge = false;
  bool allow_unproven = false;  // mutant runs only: build although the proof fails
};

// SWAN 41.51 swanser.ftn:558 KSCIP1 for one depth (N and ND are not needed)
// arms (optional): [0] deep, [1] intermediate, [2] shallow, [3] SND exactly 2.5 or 1e-6 — counted per IS
void kscip1(int32_t msc, const float* sig, float d, float grav, float* k, float* cg, int64_t* arms = nullptr);

bool build_tables(const TInput& in, const TBuildOptions& opt, TTables* out, std::string* err);

// ---- D-S21-SPEED (lane stage21-fast-rebind): exact building blocks of build_tables, shared with the Stage-21 fast
// rebind (m1pos_case.h m1pos_fast_rebind). Every value is evaluated by the SAME expressions in the SAME order as
// build_tables; only loop-invariant per-IS values (deep-water KSCIP1 branch, dry-point CLOC/CGO-CLOC) are hoisted.
struct TDepthConst {
  int32_t msc = 0;
  float grav = 0.f, depmin = 0.f;
  float kd_clamp = 30.f, sinh_clamp = 0.f;  // SINH(30.) of the runtime libm (volatile argument, never folded)
  std::vector<float> sig;                    // SPCSIG
  std::vector<float> k_deep, cg_deep;        // KSCIP1 SND >= 2.5: SIG*SIG/GRAV, 0.5*GRAV/SIG (swanser.ftn:705-707)
  std::vector<float> cl_deep, ca_deep;       // SIG/K_DEEP, CG_DEEP/CL_DEEP (transport_prep.h:70-77)
  std::vector<float> cl_dry, ca_dry;         // dry point: SIG/(-1.), 0./CL_DRY (build_tables dry branch)
};
void depth_const_init(const TInput& in, TDepthConst* c);
// One point's rows of KWAVE, CGO, SINH(MIN(30,KD))**2, CLOC, CGO/CLOC exactly as build_tables writes them (dry point:
// -1 / 0 / 0 / SIG/(-1) / 0/CLOC). sinh_kd (optional, [msc]): the SINH(MIN(30,KD)) value of every wet IS (the SBOT
// factor SPCSIG/SINH(KD) for KD < 10 reuses it bit for bit). arms: KSCIP1 arm counters as kscip1().
void depth_row_exact(const TDepthConst& c, float d, float* kw, float* cg, float* s2, float* cl, float* ca, float* sinh_kd,
                     int64_t* arms);
// SWAN 41.51 swancom5.ftn:523-745 SWPSEL (ICUR = 0) of one task exactly as build_tables evaluates it. anybin must
// hold MDC entries. Returns IDTOT; *errors / *zeros advance exactly as in build_tables.
int32_t swpsel_sector_exact(const TInput& in, const float* ecos, const float* esin, float cgo11, const float* rdx, const float* rdy,
                            std::vector<uint8_t>& anybin, int32_t* idcmin, int32_t* idcmax, int64_t* errors, int64_t* zeros);
// The two FNV-1a epoch digests of build_tables (depth epoch over DEPMIN, DEP1, DEP2; param epoch over the options,
// spectral axes, KGRPNT, XCGRID, YCGRID) for the given input.
uint64_t tables_depth_epoch(const TInput& in, bool mutant_sprosd_dep2);
uint64_t tables_param_epoch(const TInput& in);
int64_t tables_first_nonfinite_f32(const float* a, int64_t n);

}  // namespace swg
