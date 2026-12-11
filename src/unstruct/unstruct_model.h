// Unstructured OPTG=5 GPU executor data model, POD device views, workspace layout, and diagnostics.
// Provenance:
//   SWAN 41.51 SwanCompUnstruc.ftn90, SwanGridCell.ftn90, SwanGridobjects.ftn90, SwanCompdata.ftn90
//   ADR-0007 (docs/adr/ADR-0007-unstructured-optg5.md)
// Single-source device subset (swg-kernels): POD structs & raw pointers only; zero STL, allocation,
// exceptions, virtuals, or bare double outside SWAN's own DOUBLE PRECISION sites (RDTIM).
#pragma once
#include <cstdint>

#include "core/fn.h"
#include "core/policy.h"
#include "phys/snl2.h"
#include "phys/triad.h"

namespace swg {
namespace unstruct {

// Compile-time mutant isolation: validation-only mutants are completely eliminated when kMutants == false.
enum UnstructMutant : int32_t {
  kUnsMutNone = 0,
  kUnsMutDropDagEdge = 1,       // merges adjacent DAG levels (violates RAW/WAR serial order)
  kUnsMutSphCoslatDrop = 2,     // omits COSLAT(2,3)/COSLAT(1) spherical scaling in SwanTranspX
  kUnsMutGradSignFlip = 3,      // flips sign of dhdy in SwanGradDepthorK
  kUnsMutTranspSwapUpwind = 4,  // swaps upwave vertices iv2/iv3 in SwanTranspX
  kUnsMutDisableFguess = 5,     // disables GEN2 first-guess (fguess) on iter == 1
  kUnsMutBreakUrsellRule = 6,   // ignores swpnr == 1 Ursell/biphase rule in SINTGRL
  kUnsMutSphTanlatDrop = 7,     // omits spherical tan(lat)/R turning rate in SwanPropvelS
  kUnsMutDisablePhilim = 8,     // disables PHILIM action limiter
};

// Explicit device guard / event counters (AGENTS §3: every guard that changes a value is counted).
enum UnstructCounter : int32_t {
  kUnsCntTasks = 0,
  kUnsCntCellsProcessed = 1,
  kUnsCntCellsCycled = 2,
  kUnsCntIdtotZero = 3,
  kUnsCntPivotGuard = 4,
  kUnsCntNegBins = 5,
  kUnsCntRescaledRows = 6,
  kUnsCntPhilimUp = 7,
  kUnsCntPhilimDown = 8,
  kUnsCntWindp3Clamp = 9,
  kUnsCntEmaxRescale = 10,
  kUnsCntQbZero = 11,
  kUnsCntQbPartial = 12,
  kUnsCntQbOne = 13,
  kUnsCntTriadActive = 14,
  kUnsCntTriadSkipped = 15,
  kUnsCntSnl2Active = 16,
  kUnsCntSnl2Skipped = 17,
  kUnsCntCadCflClamp = 18,
  kUnsCntCasCflClamp = 19,
  kUnsCntUncovered = 20,
  kUnsNumCounters = 21,
};

// Cell geometry computed identically to SWAN 41.51 SwanGridCell.ftn90:153-226.
struct UnstructCellGeom {
  int32_t v[3];    // 1-based vertex ids CELLV1..CELLV3
  real rdx1[3];    // cell%geom(j)%rdx1 for local corner j = 0,1,2
  real rdx2[3];    // cell%geom(j)%rdx2
  real rdy1[3];    // cell%geom(j)%rdy1
  real rdy2[3];    // cell%geom(j)%rdy2
  real th1[3];     // cell%geom(j)%th1
  real th2[3];     // cell%geom(j)%th2
  real cx;         // CELLCX
  real cy;         // CELLCY
  real area;       // CELLAREA
};

// Host-frozen WINDP1 + WNDPAR depth/forcing parameters per vertex (variant 0: IWIND=1/2, variant 1: IWIND>=3).
struct UnstructWindPt {
  real wind10[2];
  real thetaw[2];
  real ctw[2];
  real stw[2];
  real ufric[2];
  real fpm[2];
  int32_t idwmin[2];
  int32_t idwmax[2];
  real sigpkd;  // WNDPAR variant-0 SIGPKD
  real alpmd;   // WNDPAR variant-0 ALPMD
};

// Immutable case parameters copied once per solve (POD, safe for device constant/by-value transfer).
struct UnstructParams {
  int32_t nverts = 0;
  int32_t ncells = 0;
  int32_t nnz = 0;
  int32_t mdc = 0;
  int32_t msc = 0;
  int32_t nb = 0;
  int32_t mcmvar = 0;
  int32_t nsweep = 0;
  int32_t itswp = 4;
  int32_t itermx = 1;
  int32_t nstatc = 0;
  int32_t icond = 0;
  int32_t kspher = 0;
  int32_t igen = 3;
  int32_t iwind = 0;
  int32_t idrag = 1;
  int32_t iwcap = 0;
  int32_t iwccur = 0;
  int32_t iquad = 0;
  int32_t itriad = 0;
  int32_t ibiph = 0;
  int32_t isurf = 0;
  int32_t ifrsrf = 0;
  int32_t idisrf = 0;
  int32_t ibot = 0;
  int32_t icur = 0;
  int32_t irefr = 0;
  int32_t itfre = 0;
  int32_t imud = 0;
  int32_t fulcir = 1;
  int32_t acupda = 1;
  int32_t brescl = 1;
  int32_t offsrc = 0;
  int32_t ladds = 0;
  int32_t dyndep = 0;
  int32_t varwi = 0;
  int32_t varfr = 0;
  int32_t tcoll = 0;
  int32_t fguess = 0;     // IWIND > 2 && NSTATC == 0 && ICOND != 4 (SwanCompUnstruc.ftn90:665)
  int32_t stop_mode = 1;  // int(PNUMS(21)): 0 = SwanConvAccur, 1 = SwanConvStopc
  int32_t mutant = kUnsMutNone;

  real depmin = real(0.05f);
  real ddir = real(0.0f);
  real frintf = real(0.0f);
  real frinth = real(0.0f);
  real grav = real(9.81f);
  real rho = real(1025.0f);
  real pi = real(3.14159274f);
  real pi2 = real(6.28318548f);
  real rearth = real(6366197.5f);
  real lendeg = real(0.0f);
  real degrad = real(0.0f);
  real yoffs = real(0.0f);
  real u10 = real(0.0f);
  real wdic = real(0.0f);
  real cdcap = real(99999.0f);
  real icewind = real(0.0f);
  bool have_wavage = false;   // true ONLY when WAVAGE is explicitly provided (never default-admitted)
  real wavage = real(-1.0f);  // SWAN 41.51 SwanTranspAc.ftn90:135 anti-GSE; fail-closed unless explicitly 0
  real asort = real(0.0f);
  real xis = real(0.0f);
  double rdtim = 0.0;  // SWAN 41.51 DOUBLE PRECISION RDTIM (swmod1.ftn)

  real pnums[36] = {};
  real pwind[40] = {};
  real pwcap[15] = {};
  real pbot[10] = {};
  real psurf[10] = {};
  real ptriad[10] = {};
  real pquad[10] = {};
  real pwtail[8] = {};

  // 0-based COMPDA column indices (-1 if unused/unavailable)
  int32_t jdp1 = -1;
  int32_t jdp2 = -1;
  int32_t jhs = -1;
  int32_t jubot = -1;
  int32_t jpbot = -1;
  int32_t jqb = -1;
  int32_t jursel = -1;
  int32_t jbiph = -1;
  int32_t justar = -1;
  int32_t jzel = -1;
  int32_t jtauw = -1;
  int32_t jdhs = -1;
  int32_t jdtm = -1;
  int32_t jwx2 = -1;
  int32_t jwy2 = -1;
  int32_t jvx2 = -1;
  int32_t jvy2 = -1;
  int32_t jfrc2 = -1;
  int32_t jaice2 = -1;
  int32_t jmudl2 = -1;

  int32_t qtl2_len = 0;
  Snl2Const snl2;
  TriadConst triad;
};

// Scalar slots inside each worker slot (ws + ws_off.scal).
enum UnstructWsScal : int32_t {
  kUWS_Dhdx = 0,
  kUWS_Dhdy = 1,
  kUWS_Duxdx = 2,
  kUWS_Duxdy = 3,
  kUWS_Duydx = 4,
  kUWS_Duydy = 5,
  kUWS_Rdx0 = 6,
  kUWS_Rdx1 = 7,
  kUWS_Rdy0 = 8,
  kUWS_Rdy1 = 9,
  kUWS_Coslat0 = 10,
  kUWS_Coslat1 = 11,
  kUWS_Coslat2 = 12,
  kUWS_Etot = 13,
  kUWS_Hs = 14,
  kUWS_Hm = 15,
  kUWS_Qb = 16,
  kUWS_Ubot = 17,
  kUWS_Abrbot = 18,
  kUWS_Tmbot = 19,
  kUWS_Actot = 20,
  kUWS_Etot1 = 21,
  kUWS_Etot2 = 22,
  kUWS_Etot4 = 23,
  kUWS_Edrktot = 24,
  kUWS_Ektot = 25,
  kUWS_KmWam = 26,
  kUWS_Km01 = 27,
  kUWS_SigmWam = 28,
  kUWS_Sigm10 = 29,
  kUWS_Sigm01 = 30,
  kUWS_Ursell = 31,
  kUWS_Biphas = 32,
  kUWS_SurfTemp1Lo = 33,
  kUWS_SurfTemp1Hi = 34,
  kUWS_SurfTemp2Lo = 35,
  kUWS_SurfTemp2Hi = 36,
  kUWS_Cfbot = 37,
  kUWS_Ufric = 38,
  kUWS_Resc = 39,
  kUWS_RescFac = 40,
  kUWS_Count = 48,
};

// Precomputed per-worker-slot workspace offsets (in units of `real`, all 16-aligned).
// Eliminates ALL large local arrays from CUDA device stack -> 0 register spills on sm_61 & sm_120!
struct UnstructWsLayout {
  int32_t scal = 0;        // [kUWS_Count]
  int32_t cax = 0;         // [3 * nb]
  int32_t cay = 0;         // [3 * nb]
  int32_t cad = 0;         // [nb]
  int32_t cas = 0;         // [nb]
  int32_t amat_d = 0;      // [nb] amat(:,:,1) main diagonal
  int32_t amat_l = 0;      // [nb] amat(:,:,4) lower theta diagonal
  int32_t amat_u = 0;      // [nb] amat(:,:,5) upper theta diagonal
  int32_t rhs = 0;         // [nb]
  int32_t ac2old = 0;      // [nb]
  int32_t alimw = 0;       // [nb]
  int32_t groww = 0;       // [nb] stored as 0.0f / 1.0f
  int32_t anybin = 0;      // [nb] stored as 0.0f / 1.0f
  int32_t kwave = 0;       // [3 * msc]
  int32_t cgo = 0;         // [3 * msc]
  int32_t dkdx = 0;        // [msc]
  int32_t dkdy = 0;        // [msc]
  int32_t fs = 0;          // [msc]
  int32_t fs2 = 0;         // [msc]
  int32_t sbuf = 0;        // [8 * msc]
  int32_t nl_scratch = 0;  // [nl_reals] shared sequentially by triad / snl2
  int32_t idcmin = 0;      // [msc] int32_t stored in real slot (sizeof(int32_t) == sizeof(real) == 4)
  int32_t idcmax = 0;      // [msc]
  int32_t iscmin = 0;      // [mdc]
  int32_t iscmax = 0;      // [mdc]
  int32_t cell_meta = 0;   // [16] int32_t (vs[0..2], iddlow, iddtop, idtot, isslow, isstop, istot, swpnr)
  int32_t total_reals = 0;
};

SWG_FN int32_t uns_align16(int32_t n) { return (n + 15) & ~15; }

inline UnstructWsLayout make_unstruct_ws_layout(const UnstructParams& p) {
  UnstructWsLayout o;
  int32_t cur = 0;
  auto alloc = [&](int32_t n) -> int32_t {
    const int32_t off = cur;
    cur += uns_align16(n);
    return off;
  };
  const int32_t nb = p.nb;
  const int32_t msc = p.msc;
  const int32_t mdc = p.mdc;
  o.scal = alloc(kUWS_Count);
  o.cax = alloc(3 * nb);
  o.cay = alloc(3 * nb);
  o.cad = alloc(nb);
  o.cas = alloc(nb);
  o.amat_d = alloc(nb);
  o.amat_l = alloc(nb);
  o.amat_u = alloc(nb);
  o.rhs = alloc(nb);
  o.ac2old = alloc(nb);
  o.alimw = alloc(nb);
  o.groww = alloc(nb);
  o.anybin = alloc(nb);
  o.kwave = alloc(3 * msc);
  o.cgo = alloc(3 * msc);
  o.dkdx = alloc(msc);
  o.dkdy = alloc(msc);
  o.fs = alloc(msc);
  o.fs2 = alloc(msc);
  o.sbuf = alloc(8 * msc);
  int64_t nl_r = 0;
  if (p.iquad == 2) {
    const int64_t q_r = snl2_scratch_reals(p.snl2);
    if (q_r > nl_r) nl_r = q_r;
  }
  if (p.itriad == 1) {
    const int64_t t_r = lta_scratch_reals(p.triad, mdc, msc);
    if (t_r > nl_r) nl_r = t_r;
  } else if (p.itriad == 5) {
    const int64_t t_r = dcta_scratch_reals(mdc, msc);
    if (t_r > nl_r) nl_r = t_r;
  }
  o.nl_scratch = alloc(static_cast<int32_t>(nl_r > 0 ? nl_r : 16));
  o.idcmin = alloc(msc);
  o.idcmax = alloc(msc);
  o.iscmin = alloc(mdc);
  o.iscmax = alloc(mdc);
  o.cell_meta = alloc(16);
  o.total_reals = cur;
  return o;
}

// Per-iteration sweep execution arguments (passed by value to kernel).
struct UnstructSweepArgs {
  const int32_t* level_verts = nullptr;  // 0-based vertex IDs in this DAG level
  int32_t level_count = 0;
  int32_t slot_offset = 0;               // for chunked launches if level_count > n_slots
  int32_t iter = 1;                      // 1-based iteration counter
  int32_t swpdir = 1;                    // 1-based sweep direction
  int32_t n_sweeps = 1;                  // n = nsweep or 1
  real sdir = real(0.0f);                // exact SwanCompUnstruc accumulated sdir
  int32_t eff_iwind = 0;                 // effective IWIND (2 on fguess iter 1)
  int32_t eff_iwcap = 0;                 // effective IWCAP (0 on fguess iter 1)
  int32_t eff_iquad = 0;                 // effective IQUAD (0 on fguess iter 1)
  real eff_pn20 = real(0.1f);            // effective PNUMS(20) (1e22 on fguess iter 1)
  real eff_pn30 = real(0.0f);            // effective PNUMS(30) (0 on fguess iter 1)
};

// Tiny convergence record transferred device -> host once per iteration.
struct UnstructConvRecord {
  real accur = real(-9999.0f);
  int32_t nwetp = 0;
  int32_t npacc = 0;
};

// All device-accessible pointers bound for the solve (allocated once, zero allocation inside sweep loop).
struct UnstructDeviceViews {
  UnstructParams p;
  UnstructWsLayout ws;

  // Read-only mesh topology & geometry
  const int32_t* vcell_ptr = nullptr;   // [nverts + 1] 0-based CSR offsets
  const int32_t* vcell = nullptr;       // [nnz] 0-based cell ids
  const int32_t* vnextcell = nullptr;   // [nnz] 0-based next CCW cell id (-1 if none)
  const int32_t* vmarker = nullptr;     // [nverts] VMARKER
  const real* vert_x = nullptr;         // [nverts]
  const real* vert_y = nullptr;         // [nverts]
  const real* coslat = nullptr;         // [nverts] (or nullptr if KSPHER == 0)
  const real* tanlat = nullptr;         // [nverts] (or nullptr if KSPHER == 0)
  const UnstructCellGeom* cells = nullptr;  // [ncells]

  // Read-only spectral grid & physics tables
  const real* spcsig = nullptr;         // [msc]
  const real* spcdir_th = nullptr;      // [mdc]
  const real* ecos = nullptr;           // [mdc]
  const real* esin = nullptr;           // [mdc]
  const real* coscos = nullptr;         // [mdc]
  const real* sincos = nullptr;         // [mdc]
  const real* sinsin = nullptr;         // [mdc]
  const real* sigpow = nullptr;         // [6 * msc] column-major SIGPOW(MSC, 6)
  const UnstructWindPt* wind_pts = nullptr;  // [nverts] (or nullptr if IWIND == 0)
  const real* af11 = nullptr;           // FAC4WW AF11
  const real* qtl1 = nullptr;           // FAC3WW QTRI1
  const real* qtl2 = nullptr;           // [nverts * qtl2_len]

  // Mutable solve state
  real* ac2 = nullptr;                  // [nverts * nb]
  const real* ac1 = nullptr;            // [nverts * nb] or nullptr
  real* compda = nullptr;               // [mcmvar * nverts] column-major COMPDA(nverts, MCMVAR)
  uint8_t* active = nullptr;            // [nverts] 1 = dep2 > depmin
  int32_t* updated = nullptr;           // [nnz] 0 = untagged, cell_id+1 = tagged

  // Convergence state arrays (SwanCompUnstruc.ftn90:424-429)
  real* hscurr = nullptr;               // [nverts]
  real* hsprev = nullptr;               // [nverts]
  real* hsdifc = nullptr;               // [nverts]
  real* tmcurr = nullptr;               // [nverts]
  real* tmprev = nullptr;               // [nverts]
  real* tmdifc = nullptr;               // [nverts]
  int32_t* conv_flags = nullptr;        // [nverts] 0/1 converged flag per vertex

  // Pre-allocated per-worker-slot scratch & counters
  real* slots = nullptr;                // [n_slots * ws.total_reals]
  int32_t n_slots = 0;
  unsigned long long* counters = nullptr;  // [kUnsNumCounters]
};

}  // namespace unstruct
}  // namespace swg
