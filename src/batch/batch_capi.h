/* batch_capi.h -- C ABI of the inverse-batch engine (lane m2-inverse-engine, ADR-0005 §§2.1-2.5,
 * docs/CANAIRY_WAVES_HANDOFF.md §5): a persistent resident batch of stationary coastal SWAN 41.51 solves over one
 * base deck (a dispatch-entry capsule written by the hosted SWAN front end, SWG_CAPSULE), with bathymetry/parameter
 * groups rebuilt on the GPU, explicit init modes (cold / ICOND = 4 warm / reset-from) and zero-copy ROI views.
 *
 * Validated scope (everything else is refused at create or at the call, fail closed, nothing mutated):
 *   the coastal slice of lane m1b-coastal-core (regular grid, stationary, IBOT 0/1, ISURF 0/1, IQUAD 0/2, no wind,
 *   no whitecapping, no triads), plus swg_inverse_validate_config (alpc = 0, no OBSTACLE, no SETUP, ICUR = 0,
 *   no diffraction), VARWLV = 0, a cold base deck (ICOND = 0) whose depth is BOTLEV + WLEV bitwise.
 *
 * Memory: one arena allocation at create (device memory for CUDA), sized for `capacity` slots and `ngroups + 1`
 * table sets; nothing is allocated by update / init / solve. Every call runs on the legacy default stream; see
 * swg_batch_stream_wait / swg_batch_reader_fence for consumers on other streams.
 */
#ifndef SWG_BATCH_CAPI_H
#define SWG_BATCH_CAPI_H

#include <stddef.h>
#include <stdint.h>

#include "roi/roi_capi.h"

#ifdef __cplusplus
extern "C" {
#endif

#define SWG_BATCH_ABI_VERSION 1

#if defined(__GNUC__)
#define SWG_BATCH_API __attribute__((visibility("default")))
#else
#define SWG_BATCH_API
#endif

enum {
  SWG_BATCH_OK = 0,
  SWG_BATCH_E_ARG = -1,          /* null pointer, bad size, bad enum value, duplicate slot */
  SWG_BATCH_E_UNSUPPORTED = -2,  /* deck or option outside the validated scope (fail closed) */
  SWG_BATCH_E_RANGE = -3,        /* slot / group out of range */
  SWG_BATCH_E_STATE = -4,        /* call not valid in this state (slot without a state, ...) */
  SWG_BATCH_E_REFUSED = -5,      /* update refused: an arm without an oracle fixture (report says which); nothing published */
  SWG_BATCH_E_NOBACKEND = -6,    /* backend not compiled in / no device */
  SWG_BATCH_E_DEVICE = -7,       /* CUDA runtime or executor error (the affected slots must be re-initialised) */
  SWG_BATCH_E_VRAM = -8,         /* the arena does not fit the budget */
  SWG_BATCH_E_ABI = -9,          /* abi_version mismatch */
  SWG_BATCH_E_CLOSED = -10       /* handle destroyed / not created */
};

enum { SWG_BATCH_BACKEND_CPU = 0, SWG_BATCH_BACKEND_CUDA = 1 };
enum { SWG_BATCH_INIT_COLD = 0, SWG_BATCH_INIT_WARM = 1, SWG_BATCH_INIT_RESET_FROM = 2 };
enum { SWG_BATCH_RC_CONVERGED = 0, SWG_BATCH_RC_MAXITER = 1, SWG_BATCH_RC_FAILED = 2 };
enum { SWG_BATCH_BOT_NODES = 0, SWG_BATCH_BOT_COMPRESSED = 1 };

typedef struct SwgBatchConfig {
  int32_t abi_version;        /* SWG_BATCH_ABI_VERSION */
  int32_t backend;            /* SWG_BATCH_BACKEND_* */
  int32_t capacity;           /* resident case slots B (>= 1; no 64 cap: bounded by the budget) */
  int32_t ngroups;            /* bathymetry/parameter groups G (1 .. capacity) */
  int32_t device;             /* CUDA device ordinal */
  int32_t mutant;             /* 0; non-zero only in validation builds (swgbatch_val), refused otherwise */
  int64_t budget_bytes;       /* arena budget (0 = free device memory / host unbounded) */
  float wlev;                 /* WLEV of the base deck (SET LEVEL; verified bitwise against the deck) */
  char executor[16];          /* "" = levels; cuda: levels|graph|coop|queue; cpu: levels|serial|shuffled|topo */
} SwgBatchConfig;

typedef struct SwgBatchInfo {
  int32_t abi_version;
  int32_t backend, capacity, ngroups;
  int32_t mxc, myc, mcgrd, mdc, msc, mcmvar;
  int32_t nbnd;               /* boundary rows (BGRIDP points) */
  int32_t itermx;
  int64_t arena_bytes;
  float depmin, wlev, psurf1, psurf2, cfjon;  /* base deck parameters (fixed at create; not a group's current ones) */
  float pnums[40];            /* PNUMS of the deck (NUM STOPC values are PNUMS(1,2,3,4,15,16,21)) */
} SwgBatchInfo;

/* One group update (update_bathymetry): BOTLEV on the node grid ([MYC][MXC], ix fastest) or compressed ([MCGRD],
 * index k-1, slot 1 ignored), host or device memory; NULL botlev = the group's CURRENT BOTLEV (parameter-only
 * update: wlev / psurf / cfjon change, the group's seabed stays). */
typedef struct SwgBathyDesc {
  int32_t abi_version;
  int32_t layout;             /* SWG_BATCH_BOT_* */
  int32_t device_mem;         /* 1: botlev is device memory (CUDA backend) */
  const float* botlev;
  void* stream;               /* device_mem: the producer stream of botlev (NULL = legacy default stream) */
  float wlev;                 /* WLEV (DEPW = BOTLEV + WLEV) */
  float psurf1, psurf2;       /* BREAKING CONSTANT alpha gamma */
  float cfjon;                /* FRICTION JONSWAP cfjon */
} SwgBathyDesc;

typedef struct SwgBathyReport {
  int32_t accepted;           /* 1: the group now runs on the new tables */
  int32_t set;                /* physical table set published */
  int64_t wet, kscip_deep, kscip_mid, sbot_on, sectors, dry_tasks, sordup_tasks, cadzero_tasks;
  int64_t refused_counts[10]; /* slot1_wet, kscip_shallow, kscip_tie, sinh_domain, nonfinite, sector_single,
                                 swpsel_zero, swpsel_errors, coastal_range, boundary_dry */
  double seconds;
  char reason[160];
} SwgBathyReport;

/* Per-case convergence receipt (requirements b, c): NUM STOPC pinned verbatim. */
typedef struct SwgBatchReceipt {
  int32_t abi_version;
  int32_t slot, group;
  int32_t status;             /* SWG_BATCH_RC_*: FAILED = an arm without a fixture or a non-finite action (do not use) */
  int32_t init_mode;          /* SWG_BATCH_INIT_* of the slot's state at solve entry */
  int32_t icond;              /* 0 cold, 4 hot start */
  int32_t iterations;
  int32_t mxitst;             /* ITERMX */
  int32_t wet_points;         /* WETGRD of the last SWSTPC */
  float accur_last;           /* % accurate wet points at the last iteration (SWSTPC ACCUR) */
  float max_dhs, max_dtm;     /* max over wet points of DELHS / DELTM (COMPDA JDHS / JDTM) at the last iteration */
  float dabs, drel, curvat, npnts, dtabs, curvt; /* PNUMS(2,1,15,4,3,16) */
  int32_t stopc_kind;         /* PNUMS(21): 1 = STOPC */
  char reason[96];
} SwgBatchReceipt;

typedef struct SwgBatch SwgBatch;

SWG_BATCH_API int32_t swg_batch_abi_version(void);
SWG_BATCH_API int32_t swg_batch_have_cuda(void);
SWG_BATCH_API const char* swg_batch_status_str(int32_t status);
SWG_BATCH_API void swg_batch_default_config(SwgBatchConfig* c);
/* Last error of the calling thread (create) or of the handle. */
SWG_BATCH_API const char* swg_batch_last_error(const SwgBatch* b);

SWG_BATCH_API int32_t swg_batch_create(const SwgBatchConfig* cfg, const char* capsule_path, SwgBatch** out);
/* Exact arena bytes create() would allocate for this configuration (every region, executor workspace included);
 * nothing is allocated (auto-tiling: the largest capacity that fits a budget). Same admission as create. */
SWG_BATCH_API int32_t swg_batch_plan_bytes(const SwgBatchConfig* cfg, const char* capsule_path, int64_t* bytes);
/* Synchronises, frees the arena. Live ROI views of this handle become invalid (python: ref-counted). */
SWG_BATCH_API void swg_batch_destroy(SwgBatch* b);
SWG_BATCH_API int32_t swg_batch_info(SwgBatch* b, SwgBatchInfo* out);

SWG_BATCH_API int32_t swg_batch_update_bathymetry(SwgBatch* b, int32_t group, const SwgBathyDesc* d, SwgBathyReport* rep);
SWG_BATCH_API int32_t swg_batch_assign(SwgBatch* b, const int32_t* slots, const int32_t* groups, int32_t n);
/* mode COLD: SWAN cold start; WARM: continue from the slot's own state (ICOND = 4); RESET_FROM: from src_slots[i]
 * (ICOND = 4). Boundary spectra of the slot are (re-)applied, entry columns are the cold ones, history is reset. */
SWG_BATCH_API int32_t swg_batch_init(SwgBatch* b, const int32_t* slots, int32_t n, int32_t mode, const int32_t* src_slots);
/* (d) boundary spectra of one slot from pre-transformed nest boundary arrays (one per boundary row, exact point
 * coordinates); NULL = the base deck's. Applied at the slot's next init; the slot's solved AC2 stays a WARM /
 * RESET_FROM seed, but the slot must be re-initialised before its next solve. */
SWG_BATCH_API int32_t swg_batch_set_boundary(SwgBatch* b, int32_t slot, const SwgNestBndDesc* d);
/* The deck's boundary rows (BGRIDP order, nbnd of swg_batch_info): problem coordinates xp/yp of each row's grid point
 * (the exact coordinates swg_batch_set_boundary requires) and the deck's own spectra [nbnd][MDC*MSC] DirFast.
 * NULL members skipped. */
SWG_BATCH_API int32_t swg_batch_boundary(SwgBatch* b, float* xp, float* yp, float* spectra);
/* Boundary spectra of dst_slot := the spectra src_slot was last initialised with (bitwise), applied at dst_slot's
 * next init (cold finalist verification of a custom-boundary slot). E_STATE when src_slot's boundary was changed by
 * swg_batch_set_boundary after its last init (the applied spectra are no longer held). */
SWG_BATCH_API int32_t swg_batch_copy_boundary(SwgBatch* b, int32_t dst_slot, int32_t src_slot);
/* Solves the listed slots together; receipts[n]. Blocking on the host (the convergence record). Every slot must have
 * been initialised (swg_batch_init) since its last assign / update of its group / set_boundary / solve: E_STATE
 * otherwise (each init arms exactly one solve). */
SWG_BATCH_API int32_t swg_batch_solve(SwgBatch* b, const int32_t* slots, int32_t n, SwgBatchReceipt* receipts);
/* Zero-copy views for swg_roi_extract (device pointers for CUDA): AC2 in place, the per-slot gathered columns
 * [DEP2, QB, DISSURF, UBOT] of the last solve. Valid until the handle is destroyed. */
SWG_BATCH_API int32_t swg_batch_state(SwgBatch* b, SwgRoiState* out);
/* `stream` waits (device side) for every engine operation issued so far (before reading the views on it). */
SWG_BATCH_API int32_t swg_batch_stream_wait(SwgBatch* b, void* stream);
/* Every later engine operation waits (device side) for the work enqueued on `stream` so far (readers / producers). */
SWG_BATCH_API int32_t swg_batch_reader_fence(SwgBatch* b, void* stream);
SWG_BATCH_API int32_t swg_batch_synchronize(SwgBatch* b);
/* Host copies of one slot: AC2 [MCGRD][MDC*MSC] (DirFast) and COMPDA (MCGRD, MCMVAR) as the oracle holds them after
 * the solve (depth columns of the slot's group). NULL members skipped. */
SWG_BATCH_API int32_t swg_batch_download(SwgBatch* b, int32_t slot, float* ac2, float* compda);
SWG_BATCH_API int32_t swg_batch_group_of(SwgBatch* b, int32_t slot, int32_t* group);
/* Grid and SWAN output scalars of the base deck for swg_roi_plan_create: kgrpnt [MXC*MYC] (ix fastest), spcsig [MSC],
 * spcdir [MDC*6] (SWAN's SPCDIR(MDC,6) Fortran order), params (swg_roi_default_params + the deck's DDIR, FRINTF,
 * FRINTH, PWTAIL(1), PI, DEPMIN, GRAV). NULL members skipped. */
SWG_BATCH_API int32_t swg_batch_grid(SwgBatch* b, int32_t* kgrpnt, float* spcsig, float* spcdir, SwgRoiSwanParams* params);
/* SWG_BATCH_OK iff every listed slot holds a solved state (solve completed, no init / group update since): the
 * zero-copy views of those slots are SWAN's final state. E_STATE otherwise, E_RANGE for a slot out of range. */
SWG_BATCH_API int32_t swg_batch_check_solved(SwgBatch* b, const int32_t* slots, int32_t n);

#ifdef __cplusplus
}
#endif
#endif /* SWG_BATCH_CAPI_H */
