/* roi_capi.h -- C ABI of the direct-VRAM swanout1-exact ROI observable extractor (lane m2-roi-extract,
 * ADR-0005 §2.4, docs/CANAIRY_WAVES_HANDOFF.md §5 ABI requirements (a)-(f)).
 *
 * What it computes: for every (resident case slot, ROI node, quantity) the value pristine serial SWAN 41.51 would
 * write for that computational-grid node in BLOCK 'COMPGRID' output (SWOEXD swanout1.ftn:1467 + SWOEXA
 * swanout1.ftn:3196 + SWIPOL swanout1.ftn:2944 + SWOINA swanout1.ftn:4943), bit for bit (strict REAL*4 operation
 * order, explicit-rounding primitives, correctly rounded atan2f = glibc 2.44 CORE-MATH), straight from the resident
 * AC2 / COMPDA views: no disk I/O, no full-grid transfer.  Only the compact result leaves the device.
 *
 * Scope (everything else is REFUSED at plan create, fail closed):
 *   - ROI = computational-grid NODES (ix, iy), node index = ix + iy*MXC (0-based).  SWAN's compressed index k
 *     cannot identify a node (every exception node maps to k = 1), and SWIPOL reads the +x/+y neighbours.
 *     Off-grid points (SWOINA bilinear action interpolation) are not admitted yet.
 *   - regular grid (OPTG = 1), not 1-D, no repeating x, ICUR = 0, IQCM = 0, ALCQ = 0, integration windows
 *     OUTPAR(6/7/8/10) = 0 (quantity [0, inf] integrals), stationary or nonstationary state alike.
 *
 * Quantities (SWAN output type numbers IVTYPE in brackets):
 *   HS [10] TM01 [11] RTP [12] TPS [53] DIR [13] DSPR [16] QB [8] DISSURF [55] UBOT [6]   (the 9 canonical)
 *   PDIR [14] (ABI req. a, parity-gated: validated against SWAN's PkDir block output), DEP [4], URMS [34].
 * A value equal to the quantity's exception value OVEXCV means "undefined" exactly as in SWAN (SWAN's MATLAB block
 * writer replaces it by the NaN pattern 0x7F800001; the extractor delivers the OVEXCV number itself).
 *
 * Memory: every plan allocates once at create (device buffers sized for `capacity` slots); swg_roi_extract
 * allocates nothing, makes one H2D of the active-slot list (4 B per active case) and launches one kernel.
 */
#ifndef SWG_ROI_CAPI_H
#define SWG_ROI_CAPI_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define SWG_ROI_ABI_VERSION 1

#if defined(__GNUC__)
#define SWG_ROI_API __attribute__((visibility("default")))
#else
#define SWG_ROI_API
#endif

/* ---- status codes ---------------------------------------------------------------------------------------- */
enum {
  SWG_ROI_OK = 0,
  SWG_ROI_E_ARG = -1,          /* null pointer, bad size, bad enum value */
  SWG_ROI_E_UNSUPPORTED = -2,  /* option outside the validated scope (fail closed) */
  SWG_ROI_E_RANGE = -3,        /* index out of range (node, slot, sparse index) */
  SWG_ROI_E_DUPLICATE = -4,    /* duplicate active slot / quantity */
  SWG_ROI_E_COLUMN = -5,       /* a requested quantity needs a COMPDA column the state does not provide */
  SWG_ROI_E_NOBACKEND = -6,    /* backend not compiled in (e.g. CUDA in a cpu build) */
  SWG_ROI_E_DEVICE = -7,       /* CUDA runtime error */
  SWG_ROI_E_VRAM = -8,         /* the request does not fit the VRAM budget */
  SWG_ROI_E_ABI = -9           /* abi_version mismatch */
};

enum { SWG_ROI_BACKEND_CPU = 0, SWG_ROI_BACKEND_CUDA = 1 };

/* Spectrum layouts.  DIR_FAST = SWAN's own AC2(MDC,MSC,·) order (offset is*MDC + id);
 * FREQ_FAST = offset id*MSC + is (libswg FreqFast LayoutPolicy; C row-major [MDC][MSC]). */
enum { SWG_ROI_LAYOUT_DIR_FAST = 0, SWG_ROI_LAYOUT_FREQ_FAST = 1 };

typedef enum SwgRoiQty {
  SWG_ROI_HS = 0,       /* Hsig    [10]  4 sqrt(m0), trapezoid + tail                   OVEXCV -9    */
  SWG_ROI_TM01 = 1,     /* Tm01    [11]  2 pi m0/m1 with tails (ICUR = 0 path)          OVEXCV -9    */
  SWG_ROI_RTP = 2,      /* RTpeak  [12]  2 pi / SPCSIG(ISIGM), bin peak                 OVEXCV -9    */
  SWG_ROI_TPS = 3,      /* TPsmoo  [53]  parabolic 3-bin peak; last bin -> OVEXCV         OVEXCV -9    */
  SWG_ROI_DIR = 4,      /* Dir     [13]  energy-weighted mean direction (BNAUT, DEGCNV)  OVEXCV -999  */
  SWG_ROI_DSPR = 5,     /* Dspr    [16]  directional spread                             OVEXCV -9    */
  SWG_ROI_QB = 6,       /* Qb      [8]   COMPDA(JQB)                                    OVEXCV -1    */
  SWG_ROI_DISSURF = 7,  /* Ssurf   [55]  COMPDA(JDSXS) (x RHO GRAV when INRHOG = 1)     OVEXCV -9    */
  SWG_ROI_UBOT = 8,     /* Ubot    [6]   SQRT(2.) COMPDA(JUBOT)                          OVEXCV -10   */
  SWG_ROI_PDIR = 9,     /* PkDir   [14]  direction of the peak direction bin (ABI req. a) OVEXCV -999 */
  SWG_ROI_DEP = 10,     /* Depth   [4]   COMPDA(JDP2)                                   OVEXCV -99   */
  SWG_ROI_URMS = 11,    /* Urms    [34]  COMPDA(JUBOT)                                  OVEXCV -9    */
  SWG_ROI_NQTY = 12
} SwgRoiQty;

/* ---- inputs ---------------------------------------------------------------------------------------------- */

/* Computational grid and spectral axes (host memory; copied into the plan at create). */
typedef struct SwgRoiGrid {
  int32_t abi_version;        /* SWG_ROI_ABI_VERSION */
  int32_t mxc, myc;           /* MXC, MYC */
  int32_t mcgrd;              /* MCGRD: rows of the state views (SWAN compressed index k = 1..MCGRD) */
  int32_t mdc, msc;           /* MDC, MSC */
  const int32_t* kgrpnt;      /* KGRPNT(MXC,MYC), ix fastest, values 1..MCGRD (<= 1: no active point) */
  const float* spcsig;        /* SPCSIG(MSC) */
  const float* spcdir;        /* SPCDIR(MDC,6): column 1 = theta (rad), 2 = cos, 3 = sin */
} SwgRoiGrid;

/* SWAN module values at output time (SWCOMM3 / OUTP_DATA); the caller copies them from the host model. */
typedef struct SwgRoiSwanParams {
  int32_t abi_version;
  float ddir;                 /* DDIR */
  float frintf;               /* FRINTF = ALOG(SHIG/SLOW)/(MSC-1) */
  float frinth;               /* FRINTH = SQRT(EXP(FRINTF)) */
  float pwtail1;              /* PWTAIL(1) */
  float pi;                   /* PI (SWCOMM3) */
  float dnorth;               /* DNORTH (90 unless SET NOR) */
  float alcq;                 /* ALCQ (must be 0: rotated grids are refused) */
  float depmin;               /* DEPMIN */
  float rho, grav;            /* RHO, GRAV (DISSURF when INRHOG = 1) */
  int32_t bnaut;              /* BNAUT: 1 = nautical, 0 = cartesian convention */
  int32_t inrhog;             /* INRHOG: 1 = dissipation in W/m2 (x RHO GRAV), 0 = m2/s */
  float ovexcv[SWG_ROI_NQTY]; /* exception value of every quantity (swg_roi_default_params fills SWAN's) */
  /* option guard: anything but the validated value is refused (fail closed) */
  int32_t optg;               /* must be 1 (regular) */
  int32_t oned;               /* must be 0 */
  int32_t kreptx;             /* must be 0 */
  int32_t icur;               /* must be 0 (TM01 type 11 is the ICUR = 0 path) */
  int32_t iqcm;               /* must be 0 */
  int32_t outpar_window;      /* must be 0: OUTPAR(6,7,8,10) = 0, integration over [0, inf] */
} SwgRoiSwanParams;

/* What to extract (host memory; validated and copied into the plan at create). */
typedef struct SwgRoiSelection {
  int32_t abi_version;
  int32_t capacity;           /* resident slots addressable by swg_roi_extract (0 .. capacity-1) */
  int32_t n_roi;              /* number of ROI nodes (>= 1) */
  const int32_t* roi_node;    /* [n_roi] node = ix + iy*MXC, 0 <= node < MXC*MYC (duplicates allowed) */
  int32_t nqty;               /* number of requested quantities (>= 1, unique) */
  const int32_t* qty;         /* [nqty] SwgRoiQty, output order */
  int32_t n_sparse;           /* number of ROI entries whose full spectrum is delivered (ABI req. b) */
  const int32_t* sparse_roi;  /* [n_sparse] indices into roi_node (unique) */
  int32_t spec_layout;        /* layout of every delivered spectrum (SWG_ROI_LAYOUT_*) */
  int32_t want_wet_mask;      /* deliver wet_mask[nactive][n_roi] */
  int32_t want_witness;       /* deliver witness[nactive][n_roi] (co-located peak witnesses) */
} SwgRoiSelection;

/* Views of the resident state (device pointers for a CUDA plan, host pointers for a CPU plan).
 * AC2 of (slot s, compressed index k, id, is) at ac2[s*ac2_slot_stride + (k-1)*ac2_point_stride + off(id,is)].
 * COMPDA column c of (s, k) at c[s*col_slot_stride + (k-1)].  A column pointer may be NULL when no requested
 * quantity needs it (QB: qb; DISSURF: dsxs -> NULL delivers OVEXCV like SWAN's JDSXS <= 1; UBOT/URMS: ubot). */
typedef struct SwgRoiState {
  int32_t abi_version;
  const float* ac2;
  int64_t ac2_slot_stride;    /* elements */
  int64_t ac2_point_stride;   /* elements (>= MDC*MSC) */
  int32_t ac2_layout;         /* SWG_ROI_LAYOUT_* */
  const float* dep2;          /* COMPDA(:,JDP2) (required) */
  const float* qb;            /* COMPDA(:,JQB) */
  const float* dsxs;          /* COMPDA(:,JDSXS) */
  const float* ubot;          /* COMPDA(:,JUBOT) */
  int64_t col_slot_stride;    /* elements (>= MCGRD) */
} SwgRoiState;

/* Co-located peak witness of one (case, ROI node) (swgcmp-2.0, INBOX m1b-tolerances 07:12: a prod tolerance on
 * RTP / TPS / PDIR needs the winning bin and its margin next to the value). */
typedef struct SwgRoiPeakWitness {
  int32_t isigm;              /* ISIGM of SWOEXA types 12/53 (1-based, -1 = no positive ETD) */
  int32_t idirm;              /* IDIRM of SWOEXA type 14 (1-based, -1 = none) */
  int32_t flags;              /* SWG_ROI_W_* branch bits */
  float etd_max;              /* EMAX of the ISIGM search */
  float etd_second;           /* largest ETD(IS) with IS != ISIGM (0 when none) */
  float tps_e1, tps_e2, tps_e3; /* EMAXD, EMAXU, EMAX: 3-bin operands of the parabolic fit */
  float tps_a;                /* parabola coefficient A (0 when the fit did not run) */
  float etf_max;              /* EMAX of the IDIRM search */
  float etf_second;           /* largest ETF(ID) with ID != IDIRM (0 when none) */
} SwgRoiPeakWitness;

enum {
  SWG_ROI_W_WET = 1 << 0,          /* SWOEXA computed the spectral quantities (else: OVEXCV, label 700) */
  SWG_ROI_W_TPS_FIT = 1 << 1,      /* 1 < ISIGM < MSC: parabolic fit */
  SWG_ROI_W_TPS_FIT_FLAT = 1 << 2, /* fit ran with A >= 0: SIGP = SIG3 */
  SWG_ROI_W_TPS_FIRST = 1 << 3,    /* ISIGM = 1: 2 pi / SPCSIG(1) */
  SWG_ROI_W_TPS_LAST = 1 << 4,     /* ISIGM = MSC: OVEXCV (last bin) */
  SWG_ROI_W_CALM = 1 << 5,         /* wet but no positive energy (ETOT <= 0) */
  SWG_ROI_W_ATAN2_SLOW = 1 << 6,   /* DIR needed the double-double atan2 path */
  SWG_ROI_W_ATAN2_UNDECIDED = 1 << 7, /* double-double could not decide the rounding (never seen; counted) */
  SWG_ROI_W_DIR_WRAP = 1 << 8      /* DIRDEG < 0 -> + 360 */
};

/* Output buffers (device pointers for a CUDA plan).  NULL members are not written. */
typedef struct SwgRoiOutputs {
  float* values;              /* [nactive][n_roi][nqty] */
  uint8_t* wet_mask;          /* [nactive][n_roi]   1 = SWOEXA wet (SWG_ROI_W_WET) */
  SwgRoiPeakWitness* witness; /* [nactive][n_roi] */
  float* ac2_sparse;          /* [nactive][n_sparse][MDC*MSC] in spec_layout; zeros where not wet */
} SwgRoiOutputs;

typedef struct SwgRoiSizes {
  int64_t values_bytes, wet_mask_bytes, witness_bytes, ac2_sparse_bytes, total_bytes;
  int64_t state_bytes_read;   /* minimal bytes the extraction reads from the state views (Q of the kernel) */
} SwgRoiSizes;

/* Event counters accumulated by a plan (device-side on CUDA, read with one D2H). */
typedef struct SwgRoiCounters {
  uint64_t extractions;       /* swg_roi_extract calls */
  uint64_t tasks;             /* (case, ROI) tasks computed */
  uint64_t wet;               /* tasks wet in SWOEXA */
  uint64_t atan2_slow;        /* DIR evaluations that needed the double-double atan2 path */
  uint64_t atan2_undecided;   /* ... that the double-double path could not decide (value = best estimate) */
} SwgRoiCounters;

typedef struct SwgRoiPlan SwgRoiPlan;

/* SWAN defaults (swanmain.ftn:1275-1400, 1923-2127): DNORTH 90, OVEXCV of every quantity, guard fields 0/1. */
SWG_ROI_API void swg_roi_default_params(SwgRoiSwanParams* p);
SWG_ROI_API int32_t swg_roi_abi_version(void);
SWG_ROI_API int32_t swg_roi_have_cuda(void);
SWG_ROI_API const char* swg_roi_status_str(int32_t status);
/* Last error message of the calling thread (create failures) or of the plan (extract failures). */
SWG_ROI_API const char* swg_roi_last_error(const SwgRoiPlan* plan);

SWG_ROI_API int32_t swg_roi_plan_create(int32_t backend, const SwgRoiGrid* grid, const SwgRoiSwanParams* params,
                                        const SwgRoiSelection* sel, SwgRoiPlan** out);
SWG_ROI_API void swg_roi_plan_destroy(SwgRoiPlan* plan);
SWG_ROI_API int32_t swg_roi_plan_sizes(const SwgRoiPlan* plan, int32_t nactive, SwgRoiSizes* out);
/* Plan-owned output buffers sized for `capacity` cases (device memory for CUDA plans): pass to swg_roi_extract,
 * export with DLPack, or copy the compact result to the host with swg_roi_download. */
SWG_ROI_API int32_t swg_roi_plan_outputs(SwgRoiPlan* plan, SwgRoiOutputs* out);

/* Extract for the active resident slots (host array; validated: unique, 0 <= slot < capacity; nactive = 0 is a
 * no-op).  Output row a belongs to active_slots[a].  stream: cudaStream_t (NULL = default stream) for CUDA plans,
 * ignored by CPU plans.  The call is asynchronous on CUDA (stream-ordered); swg_roi_download synchronises.
 * Stream ownership: the plan's device active list, outputs and counters are shared by all its extractions.  Every
 * extraction is ordered after the previous one of the same plan (device-side event wait, any stream), and
 * swg_roi_download waits for it too.  The caller keeps `state` memory (and caller-supplied outputs) alive and
 * unmodified until the extraction completed: swg_roi_plan_synchronize, or swg_roi_plan_stream_wait on the stream
 * that will reuse / free / overwrite it. */
SWG_ROI_API int32_t swg_roi_extract(SwgRoiPlan* plan, const SwgRoiState* state, const int32_t* active_slots,
                                    int32_t nactive, const SwgRoiOutputs* out, void* stream);
/* Copy the first nactive rows of device outputs `dev` (NULL = plan-owned) into host outputs `host`
 * (NULL members skipped).  Synchronises the stream. */
SWG_ROI_API int32_t swg_roi_download(SwgRoiPlan* plan, const SwgRoiOutputs* dev, int32_t nactive,
                                     const SwgRoiOutputs* host, void* stream);
/* Completion of every extraction issued on the plan so far (CPU plans: always complete).  blocking = 1 waits on
 * the host; blocking = 0 polls.  *complete = 1 once the last extraction finished on the device. */
SWG_ROI_API int32_t swg_roi_plan_synchronize(SwgRoiPlan* plan, int32_t blocking, int32_t* complete);
/* Make `stream` wait (device side, no host block) for the plan's last extraction: before reading the plan outputs
 * or reusing the state on a stream other than the extraction stream (the DLPack export does this). */
SWG_ROI_API int32_t swg_roi_plan_stream_wait(SwgRoiPlan* plan, void* stream);
SWG_ROI_API int32_t swg_roi_counters(SwgRoiPlan* plan, SwgRoiCounters* out);

/* ---- VRAM auto-tiling planner (Tenerife profiles, docs/CANAIRY_WAVES_HANDOFF.md §5) -------------------------- */

/* Explicit per-case and shared byte model of a resident batch.  Every term is named; the planner never guesses. */
typedef struct SwgRoiTileModel {
  int32_t abi_version;
  int64_t npoint;             /* active computational points per case (MCGRD) */
  int32_t mdc, msc;
  int32_t ac1_resident;       /* 1: nonstationary AC1 copy per case */
  int32_t ncols;              /* resident COMPDA columns per case */
  int32_t per_case_tables;    /* 1: G = B -> dispersion tables (KWAVE, CGO, SINH2) per case; 0: G = 1 shared */
  double triad_bins_factor;   /* triad table bytes per point in units of MDC*MSC*4 (0 = off; DCTA ~0.86 [I]) */
  int32_t n_roi, nqty, n_sparse; /* ROI outputs per case */
  int64_t per_case_extra_bytes; /* anything else per case (CaseState, histories, boundary spectra) */
  int64_t shared_bytes;       /* geometry, task tables, workspace slots, runtime (independent of B) */
  int64_t reserve_bytes;      /* context / allocator reserve kept free */
} SwgRoiTileModel;

typedef struct SwgRoiTilePlan {
  int64_t bytes_per_case;     /* model total per resident case */
  int64_t bytes_ac2_per_case; /* of which AC2 */
  int64_t bytes_tables;       /* dispersion + triad tables of one depth epoch (per case when G = B, else shared) */
  int64_t bytes_shared;       /* shared + reserve */
  int64_t budget_bytes;       /* the VRAM budget planned against */
  int32_t max_resident;       /* largest B that fits */
  int32_t ntiles;             /* tiles for the requested B (1 = fully resident) */
  int32_t tile_max;           /* largest tile size (tiles differ by at most 1) */
  int64_t peak_bytes;         /* shared + tile_max * per case (<= budget_bytes) */
} SwgRoiTilePlan;

SWG_ROI_API int32_t swg_roi_plan_tiling(const SwgRoiTileModel* m, int32_t batch, int64_t budget_bytes,
                                        int32_t max_tiles, int32_t* tile_sizes, SwgRoiTilePlan* out);
/* Free device memory minus reserve (CUDA builds; SWG_ROI_E_NOBACKEND otherwise). */
SWG_ROI_API int32_t swg_roi_device_budget(int64_t reserve_bytes, int64_t* budget_bytes, int64_t* total_bytes);

/* ---- device staging helpers (python/swg_batch without CuPy/torch, tests).  Never called by an extraction. ------ */
enum { SWG_ROI_COPY_H2D = 0, SWG_ROI_COPY_D2H = 1, SWG_ROI_COPY_D2D = 2 };
SWG_ROI_API int32_t swg_roi_dev_alloc(int64_t bytes, void** ptr);
SWG_ROI_API int32_t swg_roi_dev_free(void* ptr);
SWG_ROI_API int32_t swg_roi_dev_copy(void* dst, const void* src, int64_t bytes, int32_t kind); /* synchronous */
SWG_ROI_API int32_t swg_roi_dev_copy_async(void* dst, const void* src, int64_t bytes, int32_t kind, void* stream);
SWG_ROI_API int32_t swg_roi_dev_stream_create(void** stream); /* cudaStreamNonBlocking */
SWG_ROI_API int32_t swg_roi_dev_stream_destroy(void* stream);
SWG_ROI_API int32_t swg_roi_dev_stream_synchronize(void* stream);
/* `consumer` waits (device side) for the work enqueued on `producer` so far (DLPack stream handoff). */
SWG_ROI_API int32_t swg_roi_dev_stream_order(void* consumer, void* producer);

/* ---- inverse-pipeline ABI scaffold (requirements (b)-(f)) ---------------------------------------------------- */

/* (e) Configuration guard: refuses (SWG_ROI_E_UNSUPPORTED, reason in `reason`) grid rotation (alpc != 0),
 * obstacles, wave-induced setup, ambient currents, and anything outside the validated inverse scope. */
typedef struct SwgInverseConfig {
  int32_t abi_version;
  double alpc_deg;            /* CGRID rotation */
  int32_t numobs;             /* NUMOBS (OBSTACLE commands) */
  int32_t lsetup;             /* SETUP */
  int32_t icur;               /* ambient current (ICUR) */
  int32_t optg;               /* 1 = regular */
  int32_t oned;
  int32_t kreptx;
  int32_t kspher;             /* 0 cartesian, 1 spherical (both admitted) */
  int32_t nstatc;             /* 0 stationary (the inverse scope); nonstationary refused */
  int32_t iqcm;
  int32_t idiffr;             /* diffraction */
} SwgInverseConfig;
SWG_ROI_API void swg_inverse_default_config(SwgInverseConfig* c);
SWG_ROI_API int32_t swg_inverse_validate_config(const SwgInverseConfig* c, char* reason, int32_t reason_len);

/* (b, c) Per-case convergence receipt with NUM STOPC pinned verbatim (PNUMS mapping swanpre1.ftn:1946-1990). */
typedef struct SwgConvergenceReceipt {
  int32_t abi_version;
  int32_t slot, logical_id;
  int32_t status;             /* 0 converged, 1 max iterations, 2 failed */
  int32_t iterations;         /* iterations done */
  int32_t mxitst;             /* MXITST */
  int32_t stopc_kind;         /* PNUMS(21): 1 = STOPC, 0 = ACCUR */
  float accur_last;           /* % accurate wet points at the last iteration */
  float dabs, drel, curvat, npnts, dtabs, curvt, alfa, limiter; /* PNUMS(2,1,15,4,3,16,30,20) */
  int32_t fp_profile;         /* 0 strict, 1 prod */
  int32_t init_mode;          /* 0 cold, 1 warm (ICOND = 4), 2 reset-from */
  char build_id[48];
} SwgConvergenceReceipt;
SWG_ROI_API int32_t swg_receipt_from_pnums(const float* pnums, int32_t mnums, int32_t mxitst, int32_t iterations,
                                           float accur_last, int32_t converged, SwgConvergenceReceipt* out);

/* (d) Pre-transformed nest boundary spectra (no ASCII parsing in the solve): action densities of n_bpts
 * boundary points on the nest's own spectral axes.  Validation only (ingestion lands with m2-inverse). */
typedef struct SwgNestBndDesc {
  int32_t abi_version;
  int32_t n_bpts, mdc, msc;
  int32_t layout;             /* SWG_ROI_LAYOUT_* of every spectrum */
  int32_t quantity;           /* 0 = action density (SWAN AC2 units), 1 = variance density (refused for now) */
  const float* spectra;       /* [n_bpts][MDC*MSC] */
  const float* xp;            /* [n_bpts] problem coordinates */
  const float* yp;            /* [n_bpts] */
  const float* spcsig;        /* [MSC] must equal the nest's SPCSIG bitwise */
  const float* spcdir;        /* [MDC] theta (rad), must equal the nest's SPCDIR(:,1) bitwise */
  double time_s;              /* seconds since the run's reference time */
} SwgNestBndDesc;
SWG_ROI_API int32_t swg_nestbnd_validate(const SwgNestBndDesc* d, const float* nest_spcsig, const float* nest_spcdir1,
                                         char* reason, int32_t reason_len);

/* (f) Spatially variable bottom-friction coefficient map (M2b+): the descriptor is pinned now, every non-empty map
 * is refused (SWG_ROI_E_UNSUPPORTED) until a validated SBOT path consumes it. */
typedef struct SwgBottomCoefMap {
  int32_t abi_version;
  int32_t kind;               /* 0 = none, 1 = JONSWAP cfjon per point, 2 = Madsen kn per point */
  int64_t npoint;
  const float* coef;          /* [npoint] */
} SwgBottomCoefMap;
SWG_ROI_API int32_t swg_bottom_coef_validate(const SwgBottomCoefMap* m, char* reason, int32_t reason_len);

#ifdef __cplusplus
}
#endif
#endif /* SWG_ROI_CAPI_H */
