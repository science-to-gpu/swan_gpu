/* swg.h — C ABI of libswg, the SWAN_GPU core (design §3, Decision B).
 *
 * Called from SWAN's Fortran front end through ISO_C_BINDING (host/src/swghost.f90) and from
 * tools/swg-replay. Every quantity crosses with an explicit width; array extents, lower bounds,
 * units and sentinels are stated per entry; counts and byte sizes are 64-bit and overflow-checked.
 *
 * Ownership of host memory: array pointers put into a spec are BORROWED and valid only while the
 * spec is live (until swg_spec_free). The core never touches a host pointer of a freed spec; calls
 * that need host memory without a live bound spec return SWG_ERR_STATE.
 */
#ifndef SWG_H
#define SWG_H
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

#define SWG_ABI_VERSION 3

/* the ABI functions are the only symbols libswg_host.so exports (src/abi/swg.map) */
#if defined(__GNUC__)
#define SWG_API __attribute__((visibility("default")))
#else
#define SWG_API
#endif

/* entry class: what the capsule section is and who may change it */
enum { SWG_CASE = 1,   /* immutable case data (grid, spectral grid, option table, visitation) */
       SWG_STEP = 2,   /* time-step fields (frozen during one solve) */
       SWG_STATE = 3,  /* mutable solve state (snapshot/restore/sync cover exactly this class) */
       SWG_META = 4 }; /* provenance written by the core */

enum { SWG_I32 = 1, SWG_F32 = 2, SWG_F64 = 3,
       SWG_LOGICAL = 4, /* int32, canonical 0 | 1 (anything else is rejected) */
       SWG_CHAR = 5,    /* bytes, rank 1 */
       SWG_I64 = 6 };

/* status: 0 ok, > 0 informational, < 0 error */
enum { SWG_OK = 0,
       SWG_CPU_PATH = 1,          /* gate: the host must run the whole solve with the Fortran solver */
       SWG_ERR_ARG = -1, SWG_ERR_STATE = -2, SWG_ERR_IO = -3,
       SWG_ERR_NO_FALLBACK = -4,  /* gate refused the GPU and fallback=none: fail closed */
       SWG_ERR_ADMISSION = -5, SWG_ERR_FORMAT = -6, SWG_ERR_INTERNAL = -7,
       SWG_ERR_BUSY = -8 };       /* another live handle owns the device solve: destroy that handle first */

enum { SWG_UNTIL_SWEEP = 1, SWG_UNTIL_ITERATION = 2, SWG_UNTIL_SOLVE = 3 };
enum { SWG_TO_HOST = 1, SWG_FROM_HOST = 2 };
enum { SWG_BACKEND_FORTRAN = 0, SWG_BACKEND_CPU = 1, SWG_BACKEND_CUDA = 2 };
#define SWG_MAX_RANK 4

typedef struct swg_spec swg_spec;
typedef struct swg_handle swg_handle;

/* --- spec: the normalized state the host hands over at dispatch --- */
SWG_API int32_t swg_spec_new(swg_spec **out);
SWG_API int32_t swg_spec_free(swg_spec *spec);
/* scalars are copied at put time */
SWG_API int32_t swg_spec_put_i32(swg_spec *s, const char *name, int32_t klass, int32_t value);
SWG_API int32_t swg_spec_put_logical(swg_spec *s, const char *name, int32_t klass, int32_t value);
SWG_API int32_t swg_spec_put_f32(swg_spec *s, const char *name, int32_t klass, const char *unit, float value);
SWG_API int32_t swg_spec_put_f64(swg_spec *s, const char *name, int32_t klass, const char *unit, double value);
SWG_API int32_t swg_spec_put_text(swg_spec *s, const char *name, int32_t klass, const char *text);
/* arrays are borrowed: `data` must stay valid while the spec is live. shape/lbound have `rank`
 * entries (Fortran order: first index fastest). `has_sentinel` != 0 declares an integer sentinel. */
SWG_API int32_t swg_spec_put_array(swg_spec *s, const char *name, int32_t klass, int32_t dtype, int32_t rank,
                           const int64_t *shape, const int64_t *lbound, const char *unit,
                           int32_t has_sentinel, int64_t sentinel, void *data);

/* --- explicit predecessor of a solve (ABI 3; time-step chains) ---
 * Every create is an independent case by default: its state is uploaded from the host buffers of its
 * spec. The core takes the device copy of an earlier end state instead ONLY when the host names that
 * state: `token` is the value swg_state_token returned for the handle that handed the state over, and
 * by putting it the host ATTESTS that the SWG_STATE entries of this spec are that state, changed by
 * nothing but SWAN's own SNEXTI of the following time step (swanmain.ftn:7160-7228: AC1 := AC2 and
 * the boundary spectra of the flagged BGRIDP points; COMPDA is read from the host in any case).
 * A token is valid for the ONE next swg_create of the process; a zero, unknown or stale token is not
 * an error — the state is uploaded. Buffer addresses never identify a case. The token is not a spec
 * entry: it names a state of this process and is not written to capsules or records. */
SWG_API int32_t swg_spec_put_predecessor(swg_spec *s, int64_t token);

/* --- solve lifecycle (design §3) --- */
/* gate on the normalized state, admission test, optional capsule; binds `spec` to the handle */
SWG_API int32_t swg_create(const swg_spec *spec, swg_handle **out);
/* 1 if the gate admitted the device path for this solve: the host then takes the pre-solve
 * snapshot before swg_advance (restored if an unvalidated path is met after progress) */
SWG_API int32_t swg_admitted(const swg_handle *h);
/* run to a safe boundary. *backend receives SWG_BACKEND_*; returns SWG_CPU_PATH when the host must
 * run the Fortran solver for the whole solve, SWG_ERR_NO_FALLBACK when that is forbidden */
SWG_API int32_t swg_advance(swg_handle *h, int32_t until, int32_t *backend);
/* complete copy of the SWG_STATE class / write it back to the owner's buffers */
SWG_API int32_t swg_snapshot(swg_handle *h);
SWG_API int32_t swg_restore(swg_handle *h);
/* named handoff of state columns between host and core. `host` carries the host buffers of this
 * handoff (may differ from the create spec); `columns` is a comma list of entry names or "*" for
 * the whole SWG_STATE class; *epoch receives the new epoch of the handed-over columns */
SWG_API int32_t swg_sync(swg_handle *h, const swg_spec *host, const char *columns, int32_t direction,
                 int64_t *epoch);
/* *token: the name of the end state this handle handed to the host by swg_sync(SWG_TO_HOST) —
 * non-zero, unique in the process, never reused; 0 when the handle handed nothing over */
SWG_API int32_t swg_state_token(const swg_handle *h, int64_t *token);
/* writes the dispatch line of the run record and releases everything */
SWG_API int32_t swg_destroy(swg_handle *h);

/* iteration log of a solve the core ran (swg_advance returned SWG_OK): the host writes SWAN's own
 * PRINT lines from it. swg_solve_iterations: number of iterations (0 when the core did not solve);
 * swg_solve_iteration: accuracy (percentage of wet points, as SWSTPC computes it) of iteration
 * `iter` = 1..n */
SWG_API int32_t swg_solve_iterations(const swg_handle *h);
SWG_API int32_t swg_solve_iteration(const swg_handle *h, int32_t iter, float *accur);
/* SETUP2D PRINT record of iteration `iter` = 1..n of a solve the core ran (swancom1.ftn:12104-12121): *ran = 1 when
 * the SOR loop of SETUP2D ran in that iteration (then *nit = IT, *iconv = ICONV, *iamout = INT(PNUMS(24)), *resm0 =
 * RESM0, *resm = RESM, *reps = REPS), 0 otherwise (all outputs zero). Added by lane stage2-s2-session-glue; no
 * ABI version change (new symbol only). */
SWG_API int32_t swg_solve_setup(const swg_handle *h, int32_t iter, int32_t *ran, int32_t *nit, int32_t *iconv,
                                int32_t *iamout, float *resm0, float *resm, float *reps);

/* human-readable reason of the last gate decision / error of this handle (NUL-terminated, truncated) */
SWG_API int32_t swg_reason(const swg_handle *h, char *buf, int32_t len);
/* last error text of the calling thread for calls that have no handle yet */
SWG_API const char *swg_last_error(void);
SWG_API int32_t swg_abi_version(void);

#ifdef __cplusplus
}
#endif
#endif
