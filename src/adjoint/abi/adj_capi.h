/* adj_capi.h -- Zero-dependency C99 ABI of the SWAN_GPU differentiable adjoint library (libswg_adjoint.so).
 *
 * Authority: docs/adr/ADR-0009-differentiable-swan.md (§2.1, §2.6, §3, §5, §5.2) + Milestone #1 ABI Freeze.
 *
 * Frozen ABI v1. Any future layout change requires an ABI version bump.
 * Case telemetry lives in caller-owned host memory (CUDA callers use pinned
 * host arrays). Only [0,B) is written. Read after wait on CUDA. After request
 * validation, a failed case keeps its own status and completed K, successful
 * peers retain theirs. Unstarted cases receive the transaction error and K=0.
 * A request validation error leaves telemetry unspecified. Outputs and gradients
 * are always transactional across cases. Slot 0 is permanent dry padding.
 * Release v1 refuses IFT until per-point/per-column certification is available.
 *
 * Design invariants:
 *   - Pure C99-compatible header with zero C++, CUDA, PyTorch, or JAX header dependencies (<stddef.h>, <stdint.h> only).
 *   - Forward-safe ABI checking: SWG_ADJ_ABI_VERSION + explicit `struct_size` and `abi_version` on every public struct.
 *   - Explicit dual-mode contract: DISCRETE (Mode B), DIA_IMPLICIT (Mode P), IFT (Mode A); NO automatic mode fallback.
 *   - Fail-closed guarantees:
 *       * Argmax ROI observables (RTP, PDIR, TPS) fail closed with SWG_ADJ_E_NONDIFF.
 *       * Unstable DISCRETE combinations (e.g. IQUAD=2 with wind) fail closed with SWG_ADJ_E_UNSTABLE.
 *       * Mode-A / IFT and tail/stability certificate violations fail closed with SWG_ADJ_E_CERTIFICATE.
 *       * Once a request header (struct_size, abi_version) and descriptor count (<= 16) are validated, any non-OK
 *         return from swg_adj_forward or swg_adj_backward scrubs every validated writable destination buffer
 *         (outputs[] on forward, grads[] on backward) to exact zero bytes on the active stream before returning.
 *   - Exact VRAM/host memory plan (swg_adj_plan) BEFORE allocation (swg_adj_create).
 *   - Immutable lease handles (SwgAdjLease*) with strict ownership: double-release, use-after-release, cross-engine
 *     use, and destroying an engine with live leases all fail closed with SWG_ADJ_E_LEASE.
 *   - Bidirectional CUDA stream fences & completion lifetime via opaque uintptr_t stream_handle (0 = legacy default
 *     stream; ignored on CPU): forward/backward/zero order work after prior operations on stream_handle and record
 *     completion on stream_handle; caller-supplied buffers MUST remain alive until swg_adj_wait(engine, stream_handle)
 *     returns SWG_ADJ_OK (or the call completes synchronously on CPU).
 *
 * Normative Tensor Layouts (compact row-major, zero-copy F32 or F64; P1/P2/A1):
 *   Parameters (G = active n_groups, B = active batch_size, N = n_points = MCGRD, N_bc = n_bc_points):
 *     - depth       : [G, N]               (bathymetry BOTLEV per group)
 *     - wlev        : [G]                  (scalar water level per group; dep2 = BOTLEV + WLEV => dL/dwlev = sum dL/ddepth)
 *     - cf          : [G]                  when varfr == 0 (scalar IBOT=1 or constant IBOT=2/3)
 *                     [G, N]               when varfr != 0 (spatial VARFR friction field)
 *     - psurf       : [G, 2]               pinned order (alpha, gamma) = (psurf1, psurf2): [:, 0]=alpha, [:, 1]=gamma
 *     - wind        : [B, 2]               when varwi == 0 (uniform post-SVALQI computational-frame (wind_x, wind_y))
 *                     [B, 2, N]            when varwi != 0 (spatial VARWI computational-frame: [:, 0, :]=wind_x, [:, 1, :]=wind_y)
 *     - bc_spec     : [B, N_bc, msc, mdc]  distinct BGRIDP nodes in first-occurrence order (query via swg_adj_get_bc_nodes),
 *                                          frequency-major / direction-fast (bin = is * mdc + id)
 *     - initial_ac2 : [B, N, msc, mdc]     hotfile initial action density (ICOND=4), frequency-major / direction-fast.
 *                                          HOTFILE-OVERWRITE SEMANTICS (A1): pristine SWAN (SNEXTI) overwrites BGRIDP
 *                                          rows with bc_spec after loading the hotfile; therefore every node in
 *                                          swg_adj_get_bc_nodes() has ZERO forward effect and EXACT 0.0 gradient in
 *                                          dL/d(initial_ac2). Under SWG_ADJ_MODE_IFT (steady fixed-point), dL/d(initial_ac2)
 *                                          is identically 0.0 everywhere.
 *   Observables (N_roi = n_roi):
 *     - ROI scalars (HS, HS2, TM01, DIR, DSPR, QB, DISSURF, UBOT, URMS) : [B, N_roi]
 *     - AC2 spectral action density                                     : [B, N, msc, mdc] (frequency-major: is * mdc + id)
 */
#ifndef SWG_ADJ_CAPI_H
#define SWG_ADJ_CAPI_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define SWG_ADJ_ABI_VERSION 1u
#define SWG_ADJ_MAX_DIMS 4
#define SWG_ADJ_DETAIL_LEN 160

#if defined(__GNUC__) || defined(__clang__)
#define SWG_ADJ_API __attribute__((visibility("default")))
#else
#define SWG_ADJ_API
#endif

/* ---- Explicit enums (stored in fixed-width int32_t / uint32_t struct fields for ABI stability) ----------- */

/* Adjoint linearization mode (ADR-0009 §2.1 & §5). NO automatic / fallback mode exists. */
typedef enum SwgAdjMode {
  SWG_ADJ_MODE_DISCRETE = 0,      /* Mode B: exact finite-K reverse-mode AD (default; refuses IQUAD=2 + wind) */
  SWG_ADJ_MODE_DIA_IMPLICIT = 1,  /* Mode P: explicit caller opt-in DIA defect-correction transpose */
  SWG_ADJ_MODE_IFT = 2            /* Mode A: explicit opt-in implicit fixed-point adjoint behind certificates */
} SwgAdjMode;

/* Iteration termination semantics (P5; ADR-0009 §2.1 & §5). */
typedef enum SwgAdjKMode {
  SWG_ADJ_K_NATURAL = 0,          /* Stop on SWAN natural convergence, capped at max_iterations (required for IFT) */
  SWG_ADJ_K_FORCED = 1            /* Execute exactly max_iterations sweeps (requires max_iterations >= 1; refused for IFT) */
} SwgAdjKMode;

/* Status / error codes (fail-closed; every non-OK forward/backward call scrubs validated destination buffers). */
typedef enum SwgAdjStatus {
  SWG_ADJ_OK = 0,
  SWG_ADJ_E_INVALID = -1,         /* NULL pointer, bad enum/mask/shape/dtype, mode mismatch, out-of-range arg */
  SWG_ADJ_E_ABI_MISMATCH = -2,    /* abi_version or struct_size mismatch between caller and library */
  SWG_ADJ_E_UNSUPPORTED = -3,     /* feature, mode, option, or physics tuple outside validated scope */
  SWG_ADJ_E_UNSTABLE = -4,        /* stability gate refusal (e.g. DISCRETE with IQUAD=2 + wind; G4 exceeded) */
  SWG_ADJ_E_NONDIFF = -5,         /* non-differentiable argmax observable (RTP/PDIR/TPS) or live singular/pivot guard */
  SWG_ADJ_E_NONFINITE = -6,       /* non-finite input, state, DIA shift (n_delta_nonfinite > 0), cotangent, or gradient */
  SWG_ADJ_E_OOM = -7,             /* plan exceeds VRAM/host budget or allocation failure */
  SWG_ADJ_E_LEASE = -8,           /* invalid, released, foreign, or still-live lease violation */
  SWG_ADJ_E_CUDA = -9,            /* CUDA runtime, kernel, or stream synchronization error */
  SWG_ADJ_E_INTERNAL = -10,       /* internal invariant, replay mismatch, or silent-fallback violation */
  SWG_ADJ_E_CERTIFICATE = -11     /* Mode-A/IFT or tail-stability certificate failure (ADR-0009 §2.1 / P6 / P7) */
} SwgAdjStatus;

typedef enum SwgAdjBackend {
  SWG_ADJ_BACKEND_CPU = 0,
  SWG_ADJ_BACKEND_CUDA = 1
} SwgAdjBackend;

/* Observable bitmask (bits 0..9 differentiable; bits 16..18 explicit argmax refusal -> SWG_ADJ_E_NONDIFF). */
typedef enum SwgAdjObservableMask {
  SWG_ADJ_OBS_NONE = 0,
  SWG_ADJ_OBS_HS = (1 << 0),
  SWG_ADJ_OBS_HS2 = (1 << 1),
  SWG_ADJ_OBS_TM01 = (1 << 2),
  SWG_ADJ_OBS_DIR = (1 << 3),
  SWG_ADJ_OBS_DSPR = (1 << 4),
  SWG_ADJ_OBS_QB = (1 << 5),
  SWG_ADJ_OBS_DISSURF = (1 << 6),
  SWG_ADJ_OBS_UBOT = (1 << 7),
  SWG_ADJ_OBS_URMS = (1 << 8),
  SWG_ADJ_OBS_AC2 = (1 << 9),
  SWG_ADJ_OBS_ALL_DIFF = ((1 << 10) - 1),
  /* Explicit non-differentiable argmax observables: passing any bit below MUST fail closed with SWG_ADJ_E_NONDIFF. */
  SWG_ADJ_OBS_RTP = (1 << 16),
  SWG_ADJ_OBS_PDIR = (1 << 17),
  SWG_ADJ_OBS_TPS = (1 << 18),
  SWG_ADJ_OBS_ARGMAX_MASK = ((1 << 16) | (1 << 17) | (1 << 18))
} SwgAdjObservableMask;

/* Differentiable input parameter bitmask. */
typedef enum SwgAdjParamMask {
  SWG_ADJ_PARAM_NONE = 0,
  SWG_ADJ_PARAM_DEPTH = (1 << 0),
  SWG_ADJ_PARAM_WLEV = (1 << 1),
  SWG_ADJ_PARAM_CF = (1 << 2),
  SWG_ADJ_PARAM_WIND = (1 << 3),
  SWG_ADJ_PARAM_BC_SPEC = (1 << 4),
  SWG_ADJ_PARAM_INITIAL_AC2 = (1 << 5),
  SWG_ADJ_PARAM_PSURF = (1 << 6),
  SWG_ADJ_PARAM_ALL = ((1 << 7) - 1)
} SwgAdjParamMask;

typedef enum SwgAdjCheckpointPolicy {
  SWG_ADJ_CKPT_FULL_TAPE = 0,     /* Store all K sweep endpoints in resident memory */
  SWG_ADJ_CKPT_REVOLVE = 1,       /* Binomial / Revolve c-slot checkpoint schedule */
  SWG_ADJ_CKPT_HOST_SPILL = 2     /* Spill checkpoints to pinned host memory */
} SwgAdjCheckpointPolicy;

typedef enum SwgAdjDtype {
  SWG_ADJ_DTYPE_F32 = 0,
  SWG_ADJ_DTYPE_F64 = 1
} SwgAdjDtype;

typedef enum SwgAdjMemoryKind {
  SWG_ADJ_MEM_HOST = 0,           /* Host CPU memory (DLPack kDLCPU) */
  SWG_ADJ_MEM_CUDA = 1,           /* CUDA device memory (DLPack kDLCUDA) */
  SWG_ADJ_MEM_CUDA_HOST = 2       /* CUDA pinned host memory (DLPack kDLCUDAHost) */
} SwgAdjMemoryKind;

/* ---- Public ABI structs (every struct carries struct_size and abi_version; zero implicit padding) -------- */

/* Contiguous row-major host or device tensor view (zero-copy NumPy or DLPack backing memory). */
typedef struct SwgAdjTensorView {
  size_t struct_size;             /* MUST equal sizeof(SwgAdjTensorView) */
  uint32_t abi_version;           /* MUST equal SWG_ADJ_ABI_VERSION */
  int32_t dtype;                  /* SwgAdjDtype (F32 or F64) */
  int32_t mem_kind;               /* SwgAdjMemoryKind */
  int32_t device_id;              /* CUDA device ordinal (0 for host memory) */
  int32_t ndim;                   /* 1 .. SWG_ADJ_MAX_DIMS */
  int32_t reserved0;              /* MUST be 0 */
  uintptr_t data_ptr;             /* Raw host or device pointer (non-zero when numel > 0) */
  int64_t shape[SWG_ADJ_MAX_DIMS];/* Compact row-major dimensions */
  int64_t numel;                  /* Product of shape[0..ndim-1] */
} SwgAdjTensorView;

/* One tagged parameter, observable, cotangent, or gradient buffer entry. */
typedef struct SwgAdjTaggedTensor {
  size_t struct_size;             /* MUST equal sizeof(SwgAdjTaggedTensor) */
  uint32_t abi_version;           /* MUST equal SWG_ADJ_ABI_VERSION */
  uint32_t tag_bit;               /* Single bit from SwgAdjParamMask or SwgAdjObservableMask */
  SwgAdjTensorView view;          /* Contiguous tensor descriptor */
} SwgAdjTaggedTensor;

/* Engine creation and memory planning configuration. */
typedef struct SwgAdjConfig {
  size_t struct_size;             /* MUST equal sizeof(SwgAdjConfig) */
  uint32_t abi_version;           /* MUST equal SWG_ADJ_ABI_VERSION */
  int32_t backend;                /* SwgAdjBackend */
  int32_t mode;                   /* SwgAdjMode (explicit; NO auto mode) */
  int32_t k_mode;                 /* SwgAdjKMode (K_NATURAL=0 required for IFT; K_FORCED=1 exact K) */
  int32_t checkpoint_policy;      /* SwgAdjCheckpointPolicy */
  int32_t checkpoint_slots;       /* Revolve c (>= 1); 0 = policy default */
  int32_t batch_size;             /* Max concurrent cases B (>= 1; VRAM-limited, no 64 cap) */
  int32_t n_groups;               /* Bathymetry/parameter groups G (1 .. batch_size) */
  int32_t device_id;              /* CUDA device ordinal (0 for CPU) */
  int32_t max_iterations;         /* K_max (cap for K_NATURAL, 0 = deck default; exact K >= 1 for K_FORCED) */
  uint32_t obs_mask;              /* SwgAdjObservableMask (argmax bits fail closed with E_NONDIFF) */
  uint32_t param_mask;            /* SwgAdjParamMask */
  int32_t n_roi;                  /* Number of ROI nodes (0 = base-deck / grid default) */
  int32_t n_bc_points;            /* Optional explicit BGRIDP count when capsule_path is NULL (0 = deck/default) */
  int32_t icond;                  /* 0 = cold start, 4 = explicit warm start (all others refused) */
  int32_t iquad;                  /* SWAN IQUAD (0 or 2; -1 = read from capsule; others refused) */
  int32_t iwind;                  /* SWAN IWIND (0, 2, 3, 5; -1 = read from capsule; others refused) */
  uint32_t flags;                 /* Reserved feature flags (MUST be 0 in ABI v1) */
  uint8_t varfr;                  /* 0 = scalar cf[G], 1 = spatial VARFR cf[G, n_points] (values > 1 refused) */
  uint8_t varwi;                  /* 0 = uniform wind[B, 2], 1 = spatial VARWI wind[B, 2, n_points] (> 1 refused) */
  uint8_t reserved_u8[2];         /* MUST be 0 */
  int32_t reserved0;              /* MUST be 0 */
  int32_t mxc;                    /* Optional grid dimensions when capsule_path is NULL */
  int32_t myc;
  int32_t mdc;
  int32_t msc;
  uint64_t vram_budget_bytes;     /* Strict device memory cap (0 = unbounded / query device) */
  uint64_t host_budget_bytes;     /* Strict pinned host memory cap (0 = unbounded) */
  const char* capsule_path;       /* UTF-8 NUL-terminated base-deck capsule path (or NULL for synthetic/mock) */
  const int32_t* roi_nodes;       /* Optional [n_roi] aligned int32 ROI node indices (ix + iy*MXC) */
  const int32_t* bc_nodes;        /* Optional [n_bc_points] aligned distinct int32 BGRIDP indices */
} SwgAdjConfig;

/* Exact memory plan returned by swg_adj_plan BEFORE any engine allocation. */
typedef struct SwgAdjPlan {
  size_t struct_size;             /* Caller initializes to sizeof(SwgAdjPlan) */
  uint32_t abi_version;           /* Caller initializes to SWG_ADJ_ABI_VERSION */
  int32_t backend;                /* SwgAdjBackend */
  int32_t mode;                   /* SwgAdjMode (guaranteed equal to cfg->mode) */
  int32_t k_mode;                 /* Resolved SwgAdjKMode */
  int32_t checkpoint_policy;      /* SwgAdjCheckpointPolicy */
  int32_t checkpoint_slots;       /* Resolved checkpoint slot count c */
  int32_t fits_vram;              /* 1 if device_bytes fits vram_budget_bytes (and host fits host_budget), else 0 */
  int32_t n_points;               /* Active computational points per case (MCGRD) */
  int32_t n_roi;                  /* Resolved ROI node count */
  int32_t n_bc_points;            /* Resolved distinct BGRIDP node count (query indices via swg_adj_get_bc_nodes) */
  int32_t mdc;                    /* Resolved directional bins MDC */
  int32_t msc;                    /* Resolved frequency bins MSC */
  int32_t batch_size;             /* B */
  int32_t n_groups;               /* G */
  int32_t max_iterations;         /* Resolved K_max */
  uint8_t varfr;                  /* Resolved spatial friction flag (0 = cf[G], 1 = cf[G, n_points]) */
  uint8_t varwi;                  /* Resolved spatial wind flag (0 = wind[B, 2], 1 = wind[B, 2, n_points]) */
  uint8_t reserved_u8[2];         /* 0 */
  uint64_t device_bytes;          /* Exact total device bytes required */
  uint64_t host_pinned_bytes;     /* Exact pinned host bytes required */
  uint64_t workspace_bytes;       /* Exact reverse-sweep workspace bytes */
  uint64_t forward_arena_bytes;   /* Exact forward solver arena bytes */
  uint64_t checkpoint_bytes;      /* Exact checkpoint storage bytes */
  uint64_t bar_bytes;             /* Exact adjoint bar / cotangent plane bytes */
} SwgAdjPlan;

/* Forward solve request (optionally retaining an immutable lease for swg_adj_backward).
 * On ANY error after header & descriptor-count validation, validated writable outputs[] are zeroed. */
typedef struct SwgAdjForwardRequest {
  size_t struct_size;             /* MUST equal sizeof(SwgAdjForwardRequest) */
  uint32_t abi_version;           /* MUST equal SWG_ADJ_ABI_VERSION */
  int32_t mode;                   /* SwgAdjMode (MUST match engine mode; no silent fallback) */
  int32_t batch_size;             /* Active cases B_act (1 .. cfg.batch_size) */
  int32_t n_groups;               /* Active groups G_act (1 .. cfg.n_groups) */
  int32_t retain_lease;           /* 1 = return immutable lease for backward; 0 = forward-only */
  uint32_t param_mask;            /* SwgAdjParamMask provided */
  uint32_t obs_mask;              /* SwgAdjObservableMask requested */
  uint32_t n_params;              /* Number of entries in params[] */
  uint32_t n_outputs;             /* Number of entries in outputs[] */
  uint32_t flags;                 /* Reserved (MUST be 0 in ABI v1) */
  uint32_t case_capacity;         /* Length of case_status/case_k arrays (0 if both NULL; >= batch_size otherwise) */
  uint32_t reserved0;             /* MUST be 0 */
  uintptr_t stream_handle;        /* Caller CUDA stream handle (0 = legacy default stream; ignored on CPU) */
  const int32_t* case_groups;     /* Optional [batch_size] aligned int32 case->group map (NULL = G=1->0, G=B->id) */
  const SwgAdjTaggedTensor* params;  /* [n_params] input parameter buffers */
  SwgAdjTaggedTensor* outputs;       /* [n_outputs] output observable buffers */
  int32_t* case_status;           /* Optional [case_capacity] aligned int32 per-case SwgAdjStatus output (or NULL) */
  int32_t* case_k;                /* Optional [case_capacity] aligned int32 per-case executed K output (or NULL) */
} SwgAdjForwardRequest;

/* Backward VJP request consuming an active lease. On ANY error, every validated grads[i] buffer is zeroed. */
typedef struct SwgAdjBackwardRequest {
  size_t struct_size;             /* MUST equal sizeof(SwgAdjBackwardRequest) */
  uint32_t abi_version;           /* MUST equal SWG_ADJ_ABI_VERSION */
  int32_t mode;                   /* SwgAdjMode (MUST match engine & lease mode; no silent fallback) */
  int32_t release_lease;          /* 0 = keep lease; 1 = release lease ONLY on SWG_ADJ_OK (stays live on error) */
  uint32_t obs_mask;              /* SwgAdjObservableMask of provided cotangents */
  uint32_t param_mask;            /* SwgAdjParamMask of requested gradients */
  uint32_t n_cotangents;          /* Number of entries in cotangents[] */
  uint32_t n_grads;               /* Number of entries in grads[] */
  uint32_t flags;                 /* Reserved (MUST be 0 in ABI v1) */
  uint32_t case_capacity;         /* Length of case_status/case_k arrays (0 if both NULL; >= lease B otherwise) */
  uint32_t reserved0;             /* MUST be 0 */
  uintptr_t stream_handle;        /* Caller CUDA stream handle (0 = legacy default stream; ignored on CPU) */
  const SwgAdjTaggedTensor* cotangents; /* [n_cotangents] upstream cotangent buffers dL/d(obs) */
  SwgAdjTaggedTensor* grads;            /* [n_grads] output gradient buffers dL/d(param) */
  int32_t* case_status;           /* Optional [case_capacity] aligned int32 per-case SwgAdjStatus output (or NULL) */
  int32_t* case_k;                /* Optional [case_capacity] aligned int32 per-case executed K output (or NULL) */
} SwgAdjBackwardRequest;

/* Execution, stability, certificate, and guard-census receipt populated by forward and backward calls. */
typedef struct SwgAdjReceipt {
  size_t struct_size;             /* Caller initializes to sizeof(SwgAdjReceipt) */
  uint32_t abi_version;           /* Caller initializes to SWG_ADJ_ABI_VERSION */
  int32_t status;                 /* SwgAdjStatus of the call */
  int32_t mode_requested;         /* SwgAdjMode requested by caller */
  int32_t mode_executed;          /* SwgAdjMode actually executed (MUST equal mode_requested on OK) */
  int32_t k_executed;             /* Stationary iterations executed (max across active batch) */
  int32_t silent_fallback_occurred; /* INVARIANT: MUST always be 0 */
  int32_t ift_matvecs;            /* Mode A Krylov matvec count (0 for Mode B/P) */
  int32_t ift_passes;             /* Mode A stationary verification passes (required >= 3 on IFT) */
  int32_t ift_branches_unchanged; /* Mode A flag: 1 iff active branches unchanged over last 3 passes (1 on IFT) */
  int32_t ift_converged;          /* Mode A flag: 1 iff natural primal convergence reached before K_max (1 on IFT) */
  int32_t g4_terminal_zero;       /* 1 iff terminal action-weighted cotangent norm == 0 (g4 ratio defined 0.0) */
  int32_t reserved0;              /* 0 */
  double g4_action_weighted_ratio;/* max ||X o barX||_inf / ||X_K o barX_K||_inf (0.0 when g4_terminal_zero == 1) */
  double g4_raw_max_cotangent;    /* max |barX| before action weighting */
  double max_delta_diag_ratio;    /* Mode P max Delta / |M_ii| (0 for Mode B) */
  double ift_residual;            /* Mode A true Krylov residual (<= 1e-6 on IFT; 0 for Mode B/P) */
  double ift_defect_max;          /* Mode A max per-point/per-column scaled defect (<= 1e-6 on IFT; 0 for B/P) */
  double tail_increment_ratio;    /* Reverse-sweep tail increment ratio (B2/B3; 0 on forward) */
  uint64_t n_delta_nonfinite;     /* Mode P non-finite shift count (MUST be 0 on OK) */
  uint64_t n_delta_clamped;       /* Mode P clamped shift count */
  uint64_t n_pivot_guards;        /* Thomas pivot guard hits */
  uint64_t n_singularity_guards;  /* Live singular derivative guard hits */
  uint64_t n_floor_dcta;          /* DCTA 1e-18 floor hits */
  uint64_t n_floor_dia;           /* DIA 1e-18 floor hits */
  uint64_t n_floor_wcap;          /* WCAP7 bb->0+ floor hits */
  uint64_t n_philim_clamps;       /* PHILIM limiter clamp hits */
  uint64_t n_madsen_limits;       /* Madsen <=50-step non-convergence hits */
  uint64_t n_replay_mismatches;   /* G1 replay-identity mismatch counter (MUST be 0 on OK) */
  uint64_t ift_clamps_total;      /* Mode A total limiter clamps (PHILIM + WINDP3; MUST be 0 on IFT) */
  uint64_t ift_windp3_clamps;     /* Mode A WINDP3 limiter clamps (MUST be 0 on IFT) */
  uint64_t n_dir_dspr_illcond;    /* B5 DIR/DSPR near-zero resultant or R/M -> 1 conditioning hazard counter */
  uintptr_t stream_handle_observed; /* Stream handle observed by the C boundary */
  char detail[SWG_ADJ_DETAIL_LEN];/* NUL-terminated diagnostic message */
} SwgAdjReceipt;

/* Opaque handles. */
typedef struct SwgAdjEngine SwgAdjEngine;
typedef struct SwgAdjLease SwgAdjLease;

/* ---- Public C API (13 symbols, exported exclusively by src/adjoint/adjoint.map) -------------------------- */

/* Returns SWG_ADJ_ABI_VERSION compiled into the shared library. */
SWG_ADJ_API uint32_t swg_adj_abi_version(void);

/* Returns a static NUL-terminated human-readable string for any SwgAdjStatus code. */
SWG_ADJ_API const char* swg_adj_strerror(int32_t status);

/* Returns the last diagnostic string of `engine` (or calling thread when engine == NULL). Never returns NULL. */
SWG_ADJ_API const char* swg_adj_last_error(const SwgAdjEngine* engine);

/* Zeroes `cfg` and initializes struct_size, abi_version, and safe defaults. Fails with SWG_ADJ_E_INVALID if
 * cfg == NULL, or SWG_ADJ_E_ABI_MISMATCH if struct_size != sizeof(SwgAdjConfig). */
SWG_ADJ_API int32_t swg_adj_default_config(SwgAdjConfig* cfg, size_t struct_size);

/* Validates `cfg` and computes exact VRAM / pinned-host / workspace requirements BEFORE any allocation.
 * Caller must set out_plan->struct_size = sizeof(SwgAdjPlan) and out_plan->abi_version = SWG_ADJ_ABI_VERSION. */
SWG_ADJ_API int32_t swg_adj_plan(const SwgAdjConfig* cfg, SwgAdjPlan* out_plan);

/* Allocates and initializes an adjoint engine for `cfg`. Fails closed if plan does not fit budget (E_OOM)
 * or configuration violates admission/stability/differentiability gates. */
SWG_ADJ_API int32_t swg_adj_create(const SwgAdjConfig* cfg, SwgAdjEngine** out_engine);

/* Queries the engine's distinct boundary-grid (BGRIDP) node indices in canonical first-occurrence order (P2).
 * Writes exact n_bc_points into *out_count when out_count != NULL.
 * - Size query: pass out_nodes == NULL, capacity == 0, out_count != NULL -> returns SWG_ADJ_OK.
 * - Copy query: pass 4-byte-aligned non-NULL out_nodes with capacity >= n_bc_points -> copies indices and returns OK.
 *   If capacity < n_bc_points, fails closed with SWG_ADJ_E_INVALID without writing past capacity. */
SWG_ADJ_API int32_t swg_adj_get_bc_nodes(const SwgAdjEngine* engine, int32_t* out_nodes,
                                         uint32_t capacity, uint32_t* out_count);

/* Executes a forward pass (with checkpointing/tape when req->retain_lease == 1).
 * If req->retain_lease == 1, writes a new immutable lease handle to *out_lease on SWG_ADJ_OK (NULL on error).
 * Fail-closed guarantee: once req != NULL, req->struct_size/abi_version, and descriptor counts (<= 16) are
 * validated, on ANY non-OK return status (or failed CUDA stream wait) every validated writable destination buffer
 * in req->outputs is scrubbed to exact zero bytes on req->stream_handle (O2).
 * Completion & ownership: on CPU, completes synchronously before return; on CUDA, orders work after prior ops
 * on req->stream_handle and records completion on req->stream_handle — caller buffer lifetimes MUST stay alive
 * until swg_adj_wait(engine, req->stream_handle) completes.
 * out_receipt is optional (if non-NULL, caller must set struct_size and abi_version). */
SWG_ADJ_API int32_t swg_adj_forward(SwgAdjEngine* engine, const SwgAdjForwardRequest* req,
                                    SwgAdjLease** out_lease, SwgAdjReceipt* out_receipt);

/* Executes the reverse-mode VJP for an active `lease` owned by `engine`.
 * Fail-closed guarantee: once req != NULL, req->struct_size/abi_version, and descriptor counts (<= 16) are
 * validated, on ANY non-OK return status (or failed CUDA stream wait) every validated writable buffer in
 * req->grads (valid SwgAdjTaggedTensor & SwgAdjTensorView header, aligned pointer, non-overflowing bounds,
 * matching backend memory kind) is scrubbed to exact zero bytes on req->stream_handle.
 * Incompatible/truncated request headers are never dereferenced past their header.
 * Completion & ownership follow the same stream contract as swg_adj_forward.
 * out_receipt is optional (if non-NULL, caller must set struct_size and abi_version). */
SWG_ADJ_API int32_t swg_adj_backward(SwgAdjEngine* engine, SwgAdjLease* lease,
                                     const SwgAdjBackwardRequest* req, SwgAdjReceipt* out_receipt);

/* Ordered zeroing of one validated writable host or device tensor view on `stream_handle`.
 * Enables fail-closed Python/host wrappers to scrub pre-allocated host or CUDA output/gradient destinations on
 * pre-call validation errors, failed waits, or post-call receipt invariant failures without CUDA Python deps. */
SWG_ADJ_API int32_t swg_adj_zero_buffer(SwgAdjEngine* engine, const SwgAdjTensorView* view,
                                        uintptr_t stream_handle);

/* Bidirectional stream fence / completion synchronization for `engine` and caller `stream_handle`
 * (0 = legacy default stream). On return of SWG_ADJ_OK, all prior forward/backward/zero operations issued
 * on `stream_handle` have completed and caller-supplied temporary buffer owners may be released safely. */
SWG_ADJ_API int32_t swg_adj_wait(SwgAdjEngine* engine, uintptr_t stream_handle);

/* Releases an active `lease` owned by `engine`. Fails closed with SWG_ADJ_E_LEASE on double-release,
 * unknown lease, or lease belonging to another engine. */
SWG_ADJ_API int32_t swg_adj_release(SwgAdjEngine* engine, SwgAdjLease* lease);

/* Destroys `engine` and frees all resources. Fails closed with SWG_ADJ_E_LEASE (without freeing) if any
 * lease issued by `engine` has not yet been released. */
SWG_ADJ_API int32_t swg_adj_destroy(SwgAdjEngine* engine);

#ifdef __cplusplus
}
#endif
#endif /* SWG_ADJ_CAPI_H */
