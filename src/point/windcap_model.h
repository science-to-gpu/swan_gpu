// Data model of the wind/whitecapping/spherical slice (lane m1b-wind-cap-sph, ADR-0006 §§1, 3).
//
// Extends the transport slice (point/tmodel.h) by
//   - per-point epoch-frozen forcing tables (WINDP1 for both PRECOR variants, WNDPAR depth/forcing
//     constants, DIRDIS, spherical COSLAT/TANLAT) built once on the host with the oracle's libm (K6 pin),
//   - per-iteration source parameters WParams (PRECOR iteration-1 substitution IWIND=2, IWCAP=0
//     selected per iteration, SWAN 41.51 swancom1.ftn:1613-1645),
//   - extra device COMPDA columns (JUSTAR and the ADDDIS targets) next to the six transport columns,
//   - extra exact per-case event counters.
// POD only: shared by host builders, the executors and the src/phys/{swind,swcap,spherical,windcap_point}.h kernels.
#pragma once
#include <cstddef>
#include <cstdint>

#include "core/fn.h"
#include "core/handles.h"
#include "core/policy.h"
#include "point/tmodel.h"

namespace swg {

// ---- counters: the transport ids [0, kTNumCounters) keep their meaning, the slice adds its own ----------
enum : int32_t {
  kWCntWindTasks = kTNumCounters,  // tasks that ran a wind source (WNDPAR or SWIND5)
  kWCntWndpar,                     // tasks that ran WNDPAR (PRECOR iteration 1, IWIND = 2)
  kWCntGrowBins,                   // WNDPAR bins with GROWW = .TRUE. (SWAN physics, event count only)
  kWCntWindp3Clamp,                // WINDP3 bins whose action was replaced by ALIMW (SWAN physics, swancom3.ftn:1527-1530)
  kWCntWcapActive,                 // SWCAP IWCAP = 7 passed its guards (ETOT, ETOT2, ETOT4, ACTOT, EDRKTOT > 0)
  kWCntWcapSkipped,                // SWCAP returned on a guard (swancom2.ftn:2453-2457)
  kWCntQ2Zero,                     // zero-energy tasks (ETOT <= 0): the M_WCAP moments are not defined (quirk Q2)
  kWCntDspher,                     // tasks that ran DSPHER (KSPHER > 0, IREFR /= 0)
  kWCntAdddis,                     // tasks that ran ADDDIS (LADDS)
  kWCntEdmlCap,                    // WNDPAR EDML = MIN(PWIND(10), ...) took PWIND(10) (swancom3.ftn:396)
  kWCntEdmlFloor,                  // WNDPAR EDML = MAX(1.E-25, ...) took 1.E-25 (swancom3.ftn:397)
  kWCntAdddisSerial,               // ADDDIS tasks folded by the full serial reference (structural zero terms not +0)
  kWCntNonfiniteSource,            // non-finite IMATRA/IMATDA after SOURCE (must stay 0; fails the solve closed)
  kWNumCounters
};

inline const char* windcap_counter_name(int32_t id) {
  static const char* const kNames[kWNumCounters - kTNumCounters] = {
      "wind_tasks", "wndpar_tasks", "groww_bins", "windp3_clamp", "wcap_active", "wcap_skipped",
      "q2_zero_energy", "dspher_tasks", "adddis_tasks", "edml_cap", "edml_floor", "adddis_serial", "nonfinite_source"};
  if (id >= 0 && id < kTNumCounters) return transport_counter_name(id);
  return (id >= kTNumCounters && id < kWNumCounters) ? kNames[id - kTNumCounters] : "unknown";
}

// Arms without an oracle fixture of this lane: an event fails the solve closed (never computed and kept).
// Both EDML arms are exercised bit-exactly by the V0 fixtures (m1b_wcap_calm: every iteration-1 task takes the
// 1.E-25 floor; m1b_wind_cap: both arms) and stay plain event counters.
constexpr int32_t kWUncovered[] = {kWCntNonfiniteSource};
constexpr int32_t kWNumUncovered = 1;
// Transport arms that the transport slice keeps uncovered (tmodel.h kTUncovered) but this slice's fixtures witness:
// SINTGRL UB2/AB2 <= 0 with ETOT > 0 (swancom1.ftn:5789-5796 initialise UBOT = TMBOT = 0, ABRBOT = 0.001;
// 5892-5895 assign them only for positive UB2/AB2). m1b_wind_cap takes it at near-empty upwind points from
// iteration 7 on (245 events in the full solve); fixture m1b_wind_cap_uf (SWG_SP_POINTS, iterations 7:15) holds
// the tasks and wc_points compares the arm per task against the oracle's own witness
// (ETOT > 0 and UBOT == 0, or ABRBOT == 0.001). Every other kTUncovered arm still fails closed.
constexpr int32_t kWCoveredTransportArms[] = {kTCntIntgrlUnderflow};
constexpr int32_t kWNumCoveredTransportArms = 1;

// ---- ADDDIS / JUSTAR column targets (SWAN 41.51 swancom1.ftn:3420, 3755-3790; swancom5.ftn:5120-5148) ----
enum : int32_t {
  kWTgtUSTAR = 0,  // COMPDA(K,JUSTAR) = UFRIC (WINDP1, IWIND /= 4)
  kWTgtLEAK,       // LEAKXY
  kWTgtDSXW,       // DSXWCP  (ADISSIP(1) whitecapping)
  kWTgtDSXS,       // DSXSRF  (2 surf)
  kWTgtDSXB,       // DSXBOT  (3 bottom)
  kWTgtDSXL,       // DSXSWL  (4 swell)
  kWTgtDSXV,       // DSXVEG  (5)
  kWTgtDSXT,       // DSXTUR  (6)
  kWTgtDSXM,       // DSXMUD  (7)
  kWTgtDSXI,       // DSXICE  (8)
  kWTgtDISS,       // DISSXY  (SUM(ADISSIP))
  kWTgtGSXW,       // GSXWND  (AGENERT(1))
  kWTgtGENR,       // GENRXY  (SUM(AGENERT))
  kWTgtRSXQ,       // RSXQUA
  kWTgtRSXT,       // RSXTRI
  kWTgtRSXB,       // RSXBRA
  kWTgtRSXC,       // RSXSQC
  kWTgtREDS,       // REDSXY
  kWTgtTSXG,       // TSXGEO
  kWTgtTSXT,       // TSXSPT
  kWTgtTSXS,       // TSXSPS
  kWTgtTRAN,       // TRANXY
  kWTgtRADS,       // RADSXY
  kWNumTargets
};
constexpr int32_t kWMaxExtraCols = kWNumTargets;           // distinct COMPDA columns beyond the six transport ones
constexpr int32_t kWNumCols = kNumCols + kWMaxExtraCols;  // device columns per case
// ADDDIS slice counts (swmod1.ftn: MDISP = 8, MGENR = 1, MREDS = 4, MTRNP = 3)
constexpr int32_t kWMDISP = 8, kWMGENR = 1, kWMREDS = 4, kWMTRNP = 3;

// ---- canary / mutant switches (gate deletion tests; 0 = none) -------------------------------------------
enum : int32_t {
  kWCanaryQ3Cad = 1,      // Q3: SPROSD/DSPHER CAD materialised per task, every slot STRSD must not read = sNaN
  kWCanaryQ2Moments = 2,  // Q2: M_WCAP moments of a zero-energy task (ETOT <= 0) = sNaN
};
enum : int32_t {
  kWMutNone = 0,
  kWMutCoslatOmitted = 1,    // spherical FXY2 without the COSLAT(IC)/COSLAT(1) factors
  kWMutDspherSkipped = 2,    // DSPHER not applied
  kWMutPrecorDropped = 3,    // PRECOR iteration-1 switch dropped (iteration 1 runs IWIND=5/IWCAP=7)
  kWMutWcapGuardDropped = 4, // SWCAP: IF (ETOT.LE.0.) RETURN removed
  kWMutDirdisCorrupt = 5,    // frozen DIRDIS table: one ULP up on every entry (host builder)
  kWMutFrozenPCorrupt = 6,   // frozen Westhuysen P/2 table: one ULP up on every entry (host builder, prod)
  kWPathAdddisSerial = 7,    // NOT a mutant: forces the ADDDIS reference fold (gate: both fold paths bit-identical)
};
constexpr uint32_t kWSnanBits = 0x7FA00000u;  // signalling NaN of the canaries (oracle canary patches use the same)

// Per-iteration source parameters (uniform across the active cases of a sweep).
struct WParams {
  int32_t iwind;         // effective IWIND of this iteration (PRECOR: 2 in iteration 1)
  int32_t iwcap;         // effective IWCAP (PRECOR: 0 in iteration 1)
  int32_t wvar;          // forcing-table variant: 0 = WINDP1 under IWIND 1/2, 1 = WINDP1 under IWIND >= 3
  int32_t dirdis_pow;    // WNDPAR: ITER = 1 and IGEN = 3 (0.434917*MAX(0,COSDIF)**0.6, frozen table)
  int32_t ladds;         // ADDDIS runs
  int32_t dspher;        // KSPHER > 0 and IREFR /= 0
  int32_t kspher;        // spherical FXY2 (SORDUP / STRSXY)
  int32_t canary;        // kWCanary* bits (validation)
  int32_t wmutant;       // kWMut* (gate deletion tests)
  int32_t frozen_p;      // SWCAP evaluates P from the frozen tables (prod profile only)
  int32_t fulcir;
  int32_t tgt[kWNumTargets];  // device column (0 .. kWNumCols-1) of every ADDDIS/JUSTAR target, -1 = none
  // SWAN constants (as REAL*4, the oracle's values)
  real grav, pi, pi2, ddir, frintf, frinth, rearth;
  real pwind1, pwind2, pwind3, pwind4, pwind5, pwind6abs, pwind9, pwind10, pwind11;
  real pwcap1, brkd;     // PWCAP(1), PWCAP(12)
  real pwtail4, pwtail5, pwtail6, pwtail7, pwtail8;
};

// Epoch-frozen per-point forcing values (built on the host; SWAN 41.51 swancom3.ftn:549-1139 WINDP1,
// swancom3.ftn:405-414 WNDPAR). Index = COMPDA point k-1.
struct WPoint {
  real ufric[2];  // UFRIC of WINDP1 for variant 0 (IWIND 1/2) and 1 (IWIND >= 3)
  real fpm[2];    // FPM   of WINDP1 (variant 1: GRAV/(28 UFRIC); variant 0: overwritten by WNDPAR)
  real wind10[2]; // WIND10 after WINDP1 (variant 0: clamped to PWIND(12) and rescaled, swancom3.ftn:1037-1038)
  real thetaw;    // THETAW (radians, wrapped around SDMEAN)
  real ctw, stw;  // COS(THETAW), SIN(THETAW) (WNDPAR / SWIND5)
  real sigpkd;    // WNDPAR SIGPKD (= FPM after WNDPAR), variant 0 forcing + depth epoch
  real alpmd;     // WNDPAR ALPMD = 0.0081 + (0.013-0.0081)*EXP(-DND)
  real dep2;      // DEP2 of the point (SIGM_WAM)
  int32_t idwmin, idwmax;  // IDWMIN, IDWMAX (IDDUM numbering, IDWMAX may exceed MDC)
};

// Private per-case state (alignas(128)): transport params + the slice's params + exact counters.
struct alignas(128) WCaseState {
  int32_t logical_id = 0;
  int32_t resident_slot = 0;
  int32_t predictor = 0;
  int32_t iter = 0;
  TParams params{};
  WParams wp{};
  alignas(128) unsigned long long first_diag_packed = kNoDiagPacked;
  unsigned long long counters[kWNumCounters] = {};
};

// Phase capture of one replayed task (validation builds of the V0 replay only; never in a sweep).
struct WCapture {
  int32_t nb;
  int32_t have_src_wcap, wcap_active, have_mw;
  real ufric_src, fpm_src;  // UFRIC, FPM after SOURCE's wind term (pt.src.wind.UFRIC/FPM)
  real mw[11];              // ACTOT EDRKTOT EKTOT ETOT1 ETOT2 ETOT4 KM_WAM KM01 SIGM_WAM SIGM_10 SIGM01
  int32_t mwdef[11];
  // [nb] arrays (DirFast canonical order is,id)
  real* cad;                                         // CAD after SPROSD+DSPHER (only directions STRSD reads)
  real* cad_in;                                      // CAD of SPROSD before DSPHER
  real* pred_ac2;                                    // own spectrum after SPREDT
  real* wind_ra; real* wind_da;                      // IMATRA/IMATDA after the wind term
  real* wcap_ra; real* wcap_da;                      // after SWCAP
  real* src_ra; real* src_da; real* gen0; real* gen1; real* dis1;  // after SOURCE
  real* alimw; real* groww;                          // WNDPAR ALIMW / GROWW (0/1)
  real* act_ra; real* act_da; real* act_la; real* act_ua;          // after ACTION
  real* tr01; real* tr11; real* tr02; real* tr12;                  // TRAC0/TRAC1 slices 1, 2
  real* spre_ra; real* spre_da; real* spre_la; real* spre_ua;      // after SOLPRE
  real* solve_ac2; real* resc_ac2; real* exit_ac2;
  real* cols_intgrl;  // [kWNumCols] own point after SINTGRL + JHS
  real* cols_adddis;  // [kWNumCols] after ADDDIS
  real* cols_exit;    // [kWNumCols]
};

// Small pointer views passed by value into the Executor kernels.
struct WViews {
  real* ac2 = nullptr;                 // [capacity][npoint][nbins] (DirFast)
  real* cols = nullptr;                // [capacity][kWNumCols][npoint]
  WCaseState* cases = nullptr;         // [capacity]
  const int32_t* case_group = nullptr; // unused (SharedGroup, G = 1)
  const real* kwave = nullptr;         // [npoint][msc]
  const real* cgo = nullptr;           // [npoint][msc]
  const real* sinh2 = nullptr;         // [npoint][msc]
  const real* spcsig = nullptr;        // [msc]
  const real* sigpow = nullptr;        // [6][msc]: SIGPOW(:,1..6)
  const real* ecos = nullptr;          // [mdc]
  const real* esin = nullptr;          // [mdc]
  const WPoint* wpt = nullptr;         // [npoint]
  const real* dirdis = nullptr;        // [npoint][mdc] frozen DIRDIS (iteration 1, IGEN = 3)
  const real* fz_halfp = nullptr;      // [npoint][msc] frozen P/2           (prod, frozen_p)
  const real* fz_f2pow = nullptr;      // [npoint][msc] (FAC2/SIG)**(P/2-1)  (prod, frozen_p)
  const real* fz_fac2 = nullptr;       // [npoint][msc] SQRT(GRAV*KWAVE)     (prod, frozen_p)
  const real* coslat = nullptr;        // [npoint] COS(DEGRAD*(YCGRID+YOFFS)) (KSPHER > 0)
  const real* tanlat = nullptr;        // [npoint] TAN(DEGRAD*(YCGRID+YOFFS)) (KSPHER > 0, DSPHER)
  const TTaskGeom* geom = nullptr;     // [ntasks] (spherical RDX/RDY already include LENDEG and COSLAT(1))
  const TTaskState* tstate = nullptr;  // [ntasks]
  real* slots = nullptr;
  WCapture* cap = nullptr;             // V0 replay only
  int32_t npoint = 0, mdc = 0, msc = 0, nbins = 0;
  int32_t ntasks = 0, sweep = 0;
  int32_t slot_stride = 0, slot_guard = 0;
};

// Workspace of one task (reals):
//   ra, da, la, ua [nb]               IMATRA, IMATDA, IMATLA, IMATUA
//   ca, cx, cy, fs [msc], mask [mdc]  transport PointWorkspace part
//   wcap, alim1d [msc]                SWCAP WCAP(IS) / WNDPAR ALIM1D(IS)
//   cttmp [mdc]                       DSPHER ECOS(ID)*TANLAT/REARTH
//   scal [32]                         leader-published scalars (ETOT, M_WCAP moments, ALPM, flags)
//   groww, gen0, gen1 [nb]            WNDPAR GROWW (0/1), GENC0/GENC1 slice 1
//   tr01, tr11, tr02, tr12 [nb]       TRAC0/TRAC1 slices 1, 2 (ADDDIS)
//   cad [nb]                          materialised CAD (Q3 canary / capture only)
constexpr int32_t kWScal = 32;
SWG_FN int32_t windcap_workspace(int32_t mdc, int32_t msc) { return 12 * mdc * msc + 6 * msc + 2 * mdc + kWScal; }

// leader scalars in scal[]
enum : int32_t {
  kWsEtot = 0, kWsActot, kWsEdrktot, kWsEktot, kWsEtot1, kWsEtot2, kWsEtot4, kWsKmWam, kWsKm01, kWsSigmWam, kWsSigm10, kWsSigm01,
  kWsMwDef,   // bit mask of defined moments (bit i = mw[i], order of WCapture::mw)
  kWsAlpm,    // WNDPAR ALPM
  kWsWcapOn,  // 1 = SWCAP passed its guards
  kWsCk,      // (unused slot kept for alignment)
  kWsAdddisSerial,  // 1 = the LEAK column is -0 / NaN / Inf: ADDDIS folds with the serial reference
};

}  // namespace swg
