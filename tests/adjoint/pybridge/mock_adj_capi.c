/* mock_adj_capi.c -- Strict C99 mock implementation of src/adjoint/abi/adj_capi.h for ABI-freeze & mutant tests.
 *
 * Compiled with:
 *   gcc -std=c99 -Wall -Wextra -Werror -pedantic -O2 -pthread -fPIC -shared \
 *       -Isrc/adjoint/abi -Wl,--version-script=src/adjoint/adjoint.map \
 *       tests/adjoint/pybridge/mock_adj_capi.c -lm -o <build>/libswg_adj_mock.so
 *
 * Also compiled and executed under -fsanitize=undefined -fno-sanitize-recover=all in run_pybridge_gate.py!
 *
 * Compile-time red mutants (NEVER enabled in the normal mock DSO; compiled as separate test DSOs):
 *   MOCK_MUTANT_BAD_ABI           - returns wrong SWG_ADJ_ABI_VERSION
 *   MOCK_MUTANT_WRONG_STRUCT_SIZE - rejects true sizeof(SwgAdjConfig) in default_config
 *   MOCK_MUTANT_SYMBOL_LEAK       - defines extra public symbol (linked without adjoint.map to verify nm -D)
 *   MOCK_MUTANT_PARTIAL_GRAD_LEAK - leaves non-zero bytes in grads[0] on backward failure
 *   MOCK_MUTANT_SILENT_FALLBACK   - silently substitutes DIA_IMPLICIT on DISCRETE IQUAD=2+wind
 *   MOCK_MUTANT_GRAD_SIGN         - negates dL/d(depth)
 *   MOCK_MUTANT_ARGMAX_ALLOW      - skips SWG_ADJ_OBS_ARGMAX_MASK refusal
 *   MOCK_MUTANT_G4_EXCEED         - reports g4_action_weighted_ratio = 1000001.0 with SWG_ADJ_OK
 *   MOCK_MUTANT_RECEIPT_STATUS    - returns SWG_ADJ_OK while setting receipt.status = SWG_ADJ_E_UNSTABLE
 *   MOCK_MUTANT_IFT_WINDP3_CLAMPS - returns SWG_ADJ_OK on IFT while setting ift_windp3_clamps = 1 (O3/P7)
 *   MOCK_MUTANT_BGRIDP_LEAK       - leaks non-zero dL/d(initial_ac2) on BGRIDP boundary rows (Fable A1)
 */
#include "adj_capi.h"

#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MOCK_MAX_ENGINES    256
#define MOCK_MAX_LEASES     128
#define MOCK_MAX_DESCS      16u
#define MOCK_MAX_HOST_ELEMS ((size_t)(4u * 1024u * 1024u))

/* A4: thread-local error buffer (zero cross-thread clobber) & synchronized global registry/IDs. */
__extension__ static __thread char g_thread_err[SWG_ADJ_DETAIL_LEN] = "";
static pthread_mutex_t g_reg_mu = PTHREAD_MUTEX_INITIALIZER;
static SwgAdjEngine* g_engines[MOCK_MAX_ENGINES];
static uint64_t g_next_engine_id = 1u;
static uint64_t g_next_lease_token = 1u;

static void copy_str(char* dst, size_t cap, const char* src) {
  size_t n;
  if (!dst || cap == 0) return;
  if (!src) {
    dst[0] = '\0';
    return;
  }
  n = strlen(src);
  if (n >= cap) n = cap - 1;
  memcpy(dst, src, n);
  dst[n] = '\0';
}

static int is_finite_f64(double x) {
  return (x == x) && ((x - x) == 0.0);
}

static int is_finite_for_dtype(double x, int32_t dtype) {
  if (!is_finite_f64(x)) return 0;
  if (dtype == SWG_ADJ_DTYPE_F32) {
    float f = (float)x;
    return is_finite_f64((double)f);
  }
  return 1;
}

static int mul_u64_checked(uint64_t a, uint64_t b, uint64_t* out) {
  if (a != 0u && b > UINT64_MAX / a) return 0;
  *out = a * b;
  return 1;
}

static int add_u64_checked(uint64_t a, uint64_t b, uint64_t* out) {
  if (b > UINT64_MAX - a) return 0;
  *out = a + b;
  return 1;
}

static int mul_i64_checked(int64_t a, int64_t b, int64_t* out) {
  if (a <= 0 || b <= 0) return 0;
  if (a > INT64_MAX / b) return 0;
  *out = a * b;
  return 1;
}

static int mul_size_checked(size_t a, size_t b, size_t* out) {
  if (a != 0u && b > SIZE_MAX / a) return 0;
  *out = a * b;
  return 1;
}

static size_t dtype_elem_size(int32_t dtype) {
  if (dtype == SWG_ADJ_DTYPE_F32) return sizeof(float);
  if (dtype == SWG_ADJ_DTYPE_F64) return sizeof(double);
  return 0;
}

static double read_elem(const SwgAdjTensorView* v, size_t idx) {
  if (v->dtype == SWG_ADJ_DTYPE_F32) {
    const float* p = (const float*)(uintptr_t)v->data_ptr;
    return (double)p[idx];
  } else {
    const double* p = (const double*)(uintptr_t)v->data_ptr;
    return p[idx];
  }
}

static void write_elem(const SwgAdjTensorView* v, size_t idx, double val) {
  if (v->dtype == SWG_ADJ_DTYPE_F32) {
    float* p = (float*)(uintptr_t)v->data_ptr;
    p[idx] = (float)val;
  } else {
    double* p = (double*)(uintptr_t)v->data_ptr;
    p[idx] = val;
  }
}

typedef struct MemSpan {
  int32_t mem_kind;
  int32_t device_id;
  uintptr_t start;
  uintptr_t end;
} MemSpan;

static int is_host_kind(int32_t mk) {
  return mk == SWG_ADJ_MEM_HOST || mk == SWG_ADJ_MEM_CUDA_HOST;
}

static int spans_overlap(const MemSpan* a, const MemSpan* b) {
  int same_space = (is_host_kind(a->mem_kind) && is_host_kind(b->mem_kind)) ||
                   (a->mem_kind == b->mem_kind && a->device_id == b->device_id);
  if (!same_space) return 0;
  return (a->start < b->end) && (b->start < a->end);
}

static int validate_view_and_span(const SwgAdjTensorView* v, int32_t backend, int32_t device_id,
                                  MemSpan* out_span, char* err, size_t err_cap) {
  int32_t i;
  int64_t prod = 1;
  size_t esz;
  uint64_t nbytes = 0u;
  if (!v) {
    copy_str(err, err_cap, "null tensor view");
    return SWG_ADJ_E_INVALID;
  }
  if (v->struct_size != sizeof(SwgAdjTensorView) || v->abi_version != SWG_ADJ_ABI_VERSION) {
    copy_str(err, err_cap, "SwgAdjTensorView ABI/struct_size mismatch");
    return SWG_ADJ_E_ABI_MISMATCH;
  }
  esz = dtype_elem_size(v->dtype);
  if (esz == 0) {
    copy_str(err, err_cap, "unsupported tensor dtype");
    return SWG_ADJ_E_INVALID;
  }
  if (v->reserved0 != 0) {
    copy_str(err, err_cap, "SwgAdjTensorView.reserved0 must be 0");
    return SWG_ADJ_E_INVALID;
  }
  if (v->ndim < 1 || v->ndim > SWG_ADJ_MAX_DIMS) {
    copy_str(err, err_cap, "tensor ndim out of range");
    return SWG_ADJ_E_INVALID;
  }
  for (i = 0; i < v->ndim; ++i) {
    if (v->shape[i] <= 0) {
      copy_str(err, err_cap, "tensor dimension must be > 0");
      return SWG_ADJ_E_INVALID;
    }
    if (!mul_i64_checked(prod, v->shape[i], &prod)) {
      copy_str(err, err_cap, "tensor shape product overflows int64");
      return SWG_ADJ_E_INVALID;
    }
  }
  if (prod != v->numel || v->numel <= 0) {
    copy_str(err, err_cap, "tensor numel != product(shape)");
    return SWG_ADJ_E_INVALID;
  }
  if (!mul_u64_checked((uint64_t)v->numel, (uint64_t)esz, &nbytes) || nbytes > (uint64_t)SIZE_MAX) {
    copy_str(err, err_cap, "tensor byte extent overflow");
    return SWG_ADJ_E_INVALID;
  }
  if (v->data_ptr == 0u) {
    copy_str(err, err_cap, "tensor data_ptr is NULL");
    return SWG_ADJ_E_INVALID;
  }
  if ((v->data_ptr % (uintptr_t)esz) != 0u) {
    copy_str(err, err_cap, "tensor data_ptr misaligned for element dtype");
    return SWG_ADJ_E_INVALID;
  }
  if ((uint64_t)(UINTPTR_MAX - v->data_ptr) < nbytes) {
    copy_str(err, err_cap, "tensor address span overflows uintptr_t");
    return SWG_ADJ_E_INVALID;
  }
  if (backend == SWG_ADJ_BACKEND_CPU) {
    if (!is_host_kind(v->mem_kind)) {
      copy_str(err, err_cap, "CPU backend requires host memory tensor");
      return SWG_ADJ_E_INVALID;
    }
  } else if (backend == SWG_ADJ_BACKEND_CUDA) {
    if (v->mem_kind != SWG_ADJ_MEM_CUDA) {
      copy_str(err, err_cap, "CUDA backend requires CUDA memory tensor");
      return SWG_ADJ_E_INVALID;
    }
    if (v->device_id != device_id) {
      copy_str(err, err_cap, "CUDA tensor device_id mismatch");
      return SWG_ADJ_E_INVALID;
    }
  } else {
    copy_str(err, err_cap, "unsupported backend");
    return SWG_ADJ_E_UNSUPPORTED;
  }
  if (out_span) {
    out_span->mem_kind = v->mem_kind;
    out_span->device_id = v->device_id;
    out_span->start = v->data_ptr;
    out_span->end = (uintptr_t)((uint64_t)v->data_ptr + nbytes);
  }
  return SWG_ADJ_OK;
}

static int validate_i32_host_span(const int32_t* ptr, size_t count, MemSpan* out_span,
                                  const char* label, char* err, size_t err_cap) {
  uint64_t nbytes = 0u;
  uintptr_t base;
  if (!ptr) return SWG_ADJ_OK;
  base = (uintptr_t)ptr;
  if ((base % sizeof(int32_t)) != 0u) {
    snprintf(err, err_cap, "%s pointer misaligned for int32", label);
    return SWG_ADJ_E_INVALID;
  }
  if (!mul_u64_checked((uint64_t)count, (uint64_t)sizeof(int32_t), &nbytes) ||
      nbytes > (uint64_t)SIZE_MAX || (uint64_t)(UINTPTR_MAX - base) < nbytes) {
    snprintf(err, err_cap, "%s byte span overflow", label);
    return SWG_ADJ_E_INVALID;
  }
  if (out_span) {
    out_span->mem_kind = SWG_ADJ_MEM_HOST;
    out_span->device_id = 0;
    out_span->start = base;
    out_span->end = (uintptr_t)((uint64_t)base + nbytes);
  }
  return SWG_ADJ_OK;
}

static int view_matches_shape1(const SwgAdjTensorView* v, int64_t d0) {
  return v->ndim == 1 && v->shape[0] == d0;
}

static int view_matches_shape2(const SwgAdjTensorView* v, int64_t d0, int64_t d1) {
  return v->ndim == 2 && v->shape[0] == d0 && v->shape[1] == d1;
}

static int view_matches_shape3(const SwgAdjTensorView* v, int64_t d0, int64_t d1, int64_t d2) {
  return v->ndim == 3 && v->shape[0] == d0 && v->shape[1] == d1 && v->shape[2] == d2;
}

static int view_matches_shape4(const SwgAdjTensorView* v, int64_t d0, int64_t d1, int64_t d2, int64_t d3) {
  return v->ndim == 4 && v->shape[0] == d0 && v->shape[1] == d1 && v->shape[2] == d2 && v->shape[3] == d3;
}

/* Scrub ONLY validated writable descriptors after header & count <= MOCK_MAX_DESCS are verified (A10/O2). */
static void scrub_validated_descriptors(const SwgAdjTaggedTensor* arr, uint32_t count,
                                        int32_t backend, int32_t device_id, int allow_host_cuda) {
  uint32_t i;
  char dummy_err[SWG_ADJ_DETAIL_LEN];
  if (!arr || count == 0u || count > MOCK_MAX_DESCS) return;
  for (i = 0; i < count; ++i) {
    const SwgAdjTaggedTensor* tt = &arr[i];
    MemSpan sp;
    if (tt->struct_size != sizeof(SwgAdjTaggedTensor) || tt->abi_version != SWG_ADJ_ABI_VERSION) continue;
    if (validate_view_and_span(&tt->view, backend, device_id, &sp, dummy_err, sizeof(dummy_err)) != SWG_ADJ_OK) {
      continue;
    }
    if (is_host_kind(tt->view.mem_kind) || (allow_host_cuda && tt->view.mem_kind == SWG_ADJ_MEM_CUDA)) {
      memset((void*)sp.start, 0, (size_t)(sp.end - sp.start));
    }
  }
}

static void scrub_validated_forward_outputs(const SwgAdjForwardRequest* req, int32_t backend,
                                            int32_t device_id, int allow_host_cuda) {
  if (!req || req->struct_size != sizeof(SwgAdjForwardRequest) || req->abi_version != SWG_ADJ_ABI_VERSION) return;
  scrub_validated_descriptors(req->outputs, req->n_outputs, backend, device_id, allow_host_cuda);
}

static void scrub_validated_backward_grads(const SwgAdjBackwardRequest* req, int32_t backend,
                                           int32_t device_id, int allow_host_cuda) {
  if (!req || req->struct_size != sizeof(SwgAdjBackwardRequest) || req->abi_version != SWG_ADJ_ABI_VERSION) return;
  scrub_validated_descriptors(req->grads, req->n_grads, backend, device_id, allow_host_cuda);
}

typedef enum MockTrigger {
  TRIG_NONE = 0,
  TRIG_DELTA_NONFINITE = 1,
  TRIG_PIVOT_GUARD = 2,
  TRIG_REPLAY_MISMATCH = 3,
  TRIG_CUDA_ERR = 4,
  TRIG_CUDA_HOST_BACKED = 5,
  TRIG_CERT_FAIL = 6
} MockTrigger;

typedef struct MockLeaseSlot {
  int active;
  uint64_t token;       /* A12: globally unique non-wrapping uint64_t token; NEVER truncated! */
  int32_t mode;
  int32_t batch_size;
  int32_t n_groups;
  uint32_t param_mask;
  uint32_t obs_mask;
  int32_t* case_groups; /* [B] */
  double* depth;        /* [G, N] */
  double* wlev;         /* [G] */
  double* cf;           /* [G] when !varfr, [G, N] when varfr */
  double* wind;         /* [B, 2] when !varwi, [B, 2, N] when varwi */
  double* bc_spec;      /* [B, N_bc, msc, mdc] */
  double* initial_ac2;  /* [B, N, msc, mdc] */
  double* psurf;        /* [G, 2] = (alpha, gamma) */
} MockLeaseSlot;

struct SwgAdjEngine {
  uint64_t engine_id;   /* A12: full monotonic uint64_t engine ID; refuses wrap */
  pthread_mutex_t mu;
  int32_t in_use;       /* Protected by g_reg_mu */
  SwgAdjPlan plan;
  int32_t device_id;
  int32_t icond;
  int32_t iquad;
  int32_t iwind;
  uint32_t obs_mask;
  uint32_t param_mask;
  int32_t* roi_nodes;
  int32_t* bc_nodes;
  uint8_t* is_bc;       /* [n_points] 1 if point is a BGRIDP node */
  MockTrigger trigger;
  uintptr_t last_stream_waited;
  int32_t live_leases;
  MockLeaseSlot slots[MOCK_MAX_LEASES];
  char last_error[SWG_ADJ_DETAIL_LEN];
};

/* Synchronized engine pin/unpin (A4): prevents destroy-under-use and arbitrary pointer dereference (A10). */
static int pin_engine(SwgAdjEngine* eng) {
  int i, ok = 0;
  if (!eng) return 0;
  pthread_mutex_lock(&g_reg_mu);
  for (i = 0; i < MOCK_MAX_ENGINES; ++i) {
    if (g_engines[i] == eng) {
      eng->in_use++;
      ok = 1;
      break;
    }
  }
  pthread_mutex_unlock(&g_reg_mu);
  return ok;
}

static void unpin_engine(SwgAdjEngine* eng) {
  pthread_mutex_lock(&g_reg_mu);
  eng->in_use--;
  pthread_mutex_unlock(&g_reg_mu);
}

static int alloc_lease_token(uint64_t* out_tok) {
  int ok = 0;
  pthread_mutex_lock(&g_reg_mu);
  if (g_next_lease_token > 0u && g_next_lease_token < (uint64_t)UINTPTR_MAX) {
    *out_tok = g_next_lease_token++;
    ok = 1;
  }
  pthread_mutex_unlock(&g_reg_mu);
  return ok;
}

static MockLeaseSlot* lookup_active_lease_locked(SwgAdjEngine* eng, SwgAdjLease* handle) {
  int32_t i;
  uint64_t tok;
  if (!eng || !handle) return NULL;
  tok = (uint64_t)(uintptr_t)handle;
  if (tok == 0u) return NULL;
  for (i = 0; i < MOCK_MAX_LEASES; ++i) {
    if (eng->slots[i].active && eng->slots[i].token == tok) {
      return &eng->slots[i];
    }
  }
  return NULL;
}

static void set_err_locked(SwgAdjEngine* eng, const char* msg) {
  copy_str(g_thread_err, sizeof(g_thread_err), msg);
  if (eng) copy_str(eng->last_error, sizeof(eng->last_error), msg);
}

static MockTrigger parse_trigger(const char* capsule_path) {
  if (!capsule_path) return TRIG_NONE;
  if (strcmp(capsule_path, "mock://trigger_delta_nonfinite") == 0) return TRIG_DELTA_NONFINITE;
  if (strcmp(capsule_path, "mock://trigger_pivot_guard") == 0) return TRIG_PIVOT_GUARD;
  if (strcmp(capsule_path, "mock://trigger_replay_mismatch") == 0) return TRIG_REPLAY_MISMATCH;
  if (strcmp(capsule_path, "mock://trigger_cuda_err") == 0) return TRIG_CUDA_ERR;
  if (strcmp(capsule_path, "mock://cuda_host_backed") == 0) return TRIG_CUDA_HOST_BACKED;
  if (strcmp(capsule_path, "mock://trigger_cert_fail") == 0) return TRIG_CERT_FAIL;
  return TRIG_NONE;
}

static void free_slot_arrays(MockLeaseSlot* l) {
  if (!l) return;
  free(l->case_groups);
  free(l->depth);
  free(l->wlev);
  free(l->cf);
  free(l->wind);
  free(l->bc_spec);
  free(l->initial_ac2);
  free(l->psurf);
  l->case_groups = NULL;
  l->depth = NULL;
  l->wlev = NULL;
  l->cf = NULL;
  l->wind = NULL;
  l->bc_spec = NULL;
  l->initial_ac2 = NULL;
  l->psurf = NULL;
}

static double bc_weight(size_t ib, size_t is, size_t id, size_t n_bc, size_t n_bins) {
  return (1.0 + 0.03 * (double)ib + 0.02 * (double)is + 0.01 * (double)id) / ((double)n_bc * (double)n_bins);
}

static double init_weight(size_t is, size_t id, size_t n_bins) {
  (void)n_bins;
  return 0.5 * (1.0 + 0.02 * (double)is + 0.01 * (double)id);
}

static int validate_and_compute_plan(const SwgAdjConfig* cfg, SwgAdjPlan* out_plan, char* err, size_t err_cap) {
  int32_t mxc, myc, mdc, msc, n_pts, n_roi, n_bc, kmax, cslots, iquad, iwind, i, j;
  int64_t n_pts_64 = 0, n_bins_64 = 0;
  uint64_t bins_plus_cols = 0u, b_npts = 0u, g_npts = 0u, state_bytes = 0u;
  uint64_t fwd_a = 0u, fwd_b = 0u, fwd_bytes = 0u;
  uint64_t ckpt_bytes = 0u, bar_extra = 0u, bar_bytes = 0u, ws_bytes = 0u;
  uint64_t dev_bytes = 0u, host_bytes = 0u, tmp_u = 0u;

  if (!cfg || !out_plan) {
    copy_str(err, err_cap, "NULL config or plan pointer");
    return SWG_ADJ_E_INVALID;
  }
  if (cfg->struct_size != sizeof(SwgAdjConfig) || cfg->abi_version != SWG_ADJ_ABI_VERSION) {
    copy_str(err, err_cap, "SwgAdjConfig ABI/struct_size mismatch");
    return SWG_ADJ_E_ABI_MISMATCH;
  }
  if (out_plan->struct_size != sizeof(SwgAdjPlan) || out_plan->abi_version != SWG_ADJ_ABI_VERSION) {
    copy_str(err, err_cap, "SwgAdjPlan ABI/struct_size mismatch");
    return SWG_ADJ_E_ABI_MISMATCH;
  }
  if (cfg->flags != 0 || cfg->reserved_u8[0] != 0u || cfg->reserved_u8[1] != 0u || cfg->reserved0 != 0) {
    copy_str(err, err_cap, "SwgAdjConfig reserved/flags fields must be 0 in ABI v1");
    return SWG_ADJ_E_INVALID;
  }
  if (cfg->varfr > 1u || cfg->varwi > 1u) {
    copy_str(err, err_cap, "varfr and varwi must be 0 or 1");
    return SWG_ADJ_E_INVALID;
  }
  if (cfg->backend != SWG_ADJ_BACKEND_CPU && cfg->backend != SWG_ADJ_BACKEND_CUDA) {
    copy_str(err, err_cap, "unsupported backend");
    return SWG_ADJ_E_UNSUPPORTED;
  }
  if (cfg->backend == SWG_ADJ_BACKEND_CUDA && parse_trigger(cfg->capsule_path) != TRIG_CUDA_HOST_BACKED) {
    copy_str(err, err_cap, "mock DSO has no CUDA device runtime (use mock://cuda_host_backed for CUDA contract tests)");
    return SWG_ADJ_E_UNSUPPORTED;
  }
  if (cfg->mode != SWG_ADJ_MODE_DISCRETE &&
      cfg->mode != SWG_ADJ_MODE_DIA_IMPLICIT &&
      cfg->mode != SWG_ADJ_MODE_IFT) {
    copy_str(err, err_cap, "unsupported adjoint mode");
    return SWG_ADJ_E_UNSUPPORTED;
  }
  if (cfg->k_mode != SWG_ADJ_K_NATURAL && cfg->k_mode != SWG_ADJ_K_FORCED) {
    copy_str(err, err_cap, "unsupported k_mode (expected SWG_ADJ_K_NATURAL or SWG_ADJ_K_FORCED)");
    return SWG_ADJ_E_INVALID;
  }
  if (cfg->mode == SWG_ADJ_MODE_IFT && cfg->k_mode == SWG_ADJ_K_FORCED) {
    copy_str(err, err_cap, "SWG_ADJ_MODE_IFT requires SWG_ADJ_K_NATURAL (forced K is refused)");
    return SWG_ADJ_E_INVALID;
  }
  if (cfg->k_mode == SWG_ADJ_K_FORCED && cfg->max_iterations < 1) {
    copy_str(err, err_cap, "SWG_ADJ_K_FORCED requires explicit max_iterations >= 1");
    return SWG_ADJ_E_INVALID;
  }
  if (cfg->checkpoint_policy != SWG_ADJ_CKPT_FULL_TAPE &&
      cfg->checkpoint_policy != SWG_ADJ_CKPT_REVOLVE &&
      cfg->checkpoint_policy != SWG_ADJ_CKPT_HOST_SPILL) {
    copy_str(err, err_cap, "unsupported checkpoint_policy");
    return SWG_ADJ_E_UNSUPPORTED;
  }
  if (cfg->batch_size < 1 || cfg->n_groups < 1 || cfg->n_groups > cfg->batch_size) {
    copy_str(err, err_cap, "invalid batch_size or n_groups");
    return SWG_ADJ_E_INVALID;
  }
  if (cfg->device_id < 0 || cfg->max_iterations < 0 || cfg->checkpoint_slots < 0) {
    copy_str(err, err_cap, "device_id, max_iterations, and checkpoint_slots must be >= 0");
    return SWG_ADJ_E_INVALID;
  }
  if (cfg->mxc < 0 || cfg->myc < 0 || cfg->mdc < 0 || cfg->msc < 0) {
    copy_str(err, err_cap, "grid/spectral dimensions must be >= 0");
    return SWG_ADJ_E_INVALID;
  }
  if (cfg->icond != 0 && cfg->icond != 4) {
    copy_str(err, err_cap, "unsupported icond (only 0 cold and 4 warm start admitted)");
    return SWG_ADJ_E_UNSUPPORTED;
  }
  if (cfg->iquad != -1 && cfg->iquad != 0 && cfg->iquad != 2) {
    copy_str(err, err_cap, "unsupported IQUAD (only -1, 0, and 2 admitted)");
    return SWG_ADJ_E_UNSUPPORTED;
  }
  if (cfg->iwind != -1 && cfg->iwind != 0 && cfg->iwind != 2 && cfg->iwind != 3 && cfg->iwind != 5) {
    copy_str(err, err_cap, "unsupported IWIND (only -1, 0, 2, 3, and 5 admitted)");
    return SWG_ADJ_E_UNSUPPORTED;
  }
  iquad = (cfg->iquad == -1) ? 0 : cfg->iquad;
  iwind = (cfg->iwind == -1) ? 0 : cfg->iwind;

  if (cfg->obs_mask == 0) {
    copy_str(err, err_cap, "obs_mask must be non-zero");
    return SWG_ADJ_E_INVALID;
  }
#ifndef MOCK_MUTANT_ARGMAX_ALLOW
  if ((cfg->obs_mask & (uint32_t)SWG_ADJ_OBS_ARGMAX_MASK) != 0u) {
    copy_str(err, err_cap, "argmax observables (RTP/PDIR/TPS) are non-differentiable");
    return SWG_ADJ_E_NONDIFF;
  }
#endif
  if ((cfg->obs_mask & ~((uint32_t)SWG_ADJ_OBS_ALL_DIFF | (uint32_t)SWG_ADJ_OBS_ARGMAX_MASK)) != 0u) {
    copy_str(err, err_cap, "unknown bits set in obs_mask");
    return SWG_ADJ_E_INVALID;
  }
  if (cfg->param_mask == 0 || (cfg->param_mask & ~(uint32_t)SWG_ADJ_PARAM_ALL) != 0u) {
    copy_str(err, err_cap, "invalid param_mask");
    return SWG_ADJ_E_INVALID;
  }

  kmax = (cfg->max_iterations > 0) ? cfg->max_iterations : 15;

#ifndef MOCK_MUTANT_SILENT_FALLBACK
  if (cfg->mode == SWG_ADJ_MODE_DISCRETE && iquad == 2 && iwind != 0) {
    copy_str(err, err_cap, "DISCRETE mode refuses IQUAD=2 with wind (use explicit mode='dia_implicit')");
    return SWG_ADJ_E_UNSTABLE;
  }
#else
  (void)iquad;
  (void)iwind;
#endif
  if (cfg->mode == SWG_ADJ_MODE_IFT && kmax < 3) {
    copy_str(err, err_cap, "IFT mode requires at least 3 stationary passes for contraction certificate");
    return SWG_ADJ_E_UNSTABLE;
  }

  mxc = (cfg->mxc > 0) ? cfg->mxc : 4;
  myc = (cfg->myc > 0) ? cfg->myc : 3;
  mdc = (cfg->mdc > 0) ? cfg->mdc : 6;
  msc = (cfg->msc > 0) ? cfg->msc : 4;

  if (!mul_i64_checked((int64_t)mxc, (int64_t)myc, &n_pts_64) || n_pts_64 > INT32_MAX) {
    copy_str(err, err_cap, "mxc * myc overflows int32 n_points");
    return SWG_ADJ_E_INVALID;
  }
  if (!mul_i64_checked((int64_t)mdc, (int64_t)msc, &n_bins_64) || n_bins_64 > INT32_MAX) {
    copy_str(err, err_cap, "mdc * msc overflows int32 spectral bins");
    return SWG_ADJ_E_INVALID;
  }
  n_pts = (int32_t)n_pts_64;

  if (cfg->n_roi < 0) {
    copy_str(err, err_cap, "n_roi must be >= 0");
    return SWG_ADJ_E_INVALID;
  }
  if (cfg->n_roi > 0) {
    if (!cfg->roi_nodes) {
      copy_str(err, err_cap, "roi_nodes is NULL while n_roi > 0");
      return SWG_ADJ_E_INVALID;
    }
    if ((((uintptr_t)cfg->roi_nodes) % sizeof(int32_t)) != 0u) {
      copy_str(err, err_cap, "roi_nodes pointer misaligned for int32");
      return SWG_ADJ_E_INVALID;
    }
    for (i = 0; i < cfg->n_roi; ++i) {
      if (cfg->roi_nodes[i] < 0 || cfg->roi_nodes[i] >= n_pts) {
        copy_str(err, err_cap, "roi_nodes index out of grid range");
        return SWG_ADJ_E_INVALID;
      }
    }
    n_roi = cfg->n_roi;
  } else {
    n_roi = n_pts;
  }

  /* P2: validate distinct BGRIDP boundary nodes (aligned int32, in-range, no duplicates). */
  if (cfg->n_bc_points < 0 || cfg->n_bc_points > n_pts) {
    copy_str(err, err_cap, "n_bc_points out of range 0..n_points");
    return SWG_ADJ_E_INVALID;
  }
  if (cfg->n_bc_points > 0) {
    if (!cfg->bc_nodes) {
      copy_str(err, err_cap, "bc_nodes is NULL while n_bc_points > 0");
      return SWG_ADJ_E_INVALID;
    }
    if ((((uintptr_t)cfg->bc_nodes) % sizeof(int32_t)) != 0u) {
      copy_str(err, err_cap, "bc_nodes pointer misaligned for int32");
      return SWG_ADJ_E_INVALID;
    }
    for (i = 0; i < cfg->n_bc_points; ++i) {
      if (cfg->bc_nodes[i] < 0 || cfg->bc_nodes[i] >= n_pts) {
        copy_str(err, err_cap, "bc_nodes index out of grid range");
        return SWG_ADJ_E_INVALID;
      }
      for (j = 0; j < i; ++j) {
        if (cfg->bc_nodes[j] == cfg->bc_nodes[i]) {
          copy_str(err, err_cap, "bc_nodes must contain distinct first-occurrence BGRIDP indices");
          return SWG_ADJ_E_INVALID;
        }
      }
    }
    n_bc = cfg->n_bc_points;
  } else {
    /* Deterministic default BGRIDP: first row (mxc nodes) when grid has >1 row, else [0]. */
    n_bc = (n_pts > mxc) ? mxc : 1;
  }

  if (cfg->checkpoint_policy == SWG_ADJ_CKPT_FULL_TAPE) {
    cslots = kmax;
  } else if (cfg->checkpoint_policy == SWG_ADJ_CKPT_REVOLVE) {
    cslots = (cfg->checkpoint_slots > 0) ? cfg->checkpoint_slots : (kmax < 8 ? kmax : 8);
    if (cslots > kmax) cslots = kmax;
  } else {
    cslots = (cfg->checkpoint_slots > 0) ? cfg->checkpoint_slots : kmax;
    if (cslots > kmax) cslots = kmax;
  }
  if (cslots > INT32_MAX - 2) {
    copy_str(err, err_cap, "checkpoint_slots overflow");
    return SWG_ADJ_E_INVALID;
  }

  if (!add_u64_checked((uint64_t)n_bins_64, 6u, &bins_plus_cols) ||
      !mul_u64_checked((uint64_t)cfg->batch_size, (uint64_t)n_pts, &b_npts) ||
      !mul_u64_checked((uint64_t)cfg->n_groups, (uint64_t)n_pts, &g_npts) ||
      !mul_u64_checked(b_npts, bins_plus_cols, &tmp_u) ||
      !mul_u64_checked(tmp_u, 4u, &state_bytes) ||
      !mul_u64_checked(state_bytes, 2u, &fwd_a) ||
      !mul_u64_checked(g_npts, (uint64_t)msc, &tmp_u) ||
      !mul_u64_checked(tmp_u, 32u, &fwd_b) ||
      !add_u64_checked(fwd_a, fwd_b, &fwd_bytes) ||
      !mul_u64_checked(state_bytes, (uint64_t)(cslots + 2), &ckpt_bytes) ||
      !mul_u64_checked(b_npts, (uint64_t)msc, &tmp_u) ||
      !mul_u64_checked(tmp_u, 48u, &bar_extra) ||
      !add_u64_checked(state_bytes, bar_extra, &bar_bytes) ||
      !mul_u64_checked(b_npts, 256u, &ws_bytes)) {
    copy_str(err, err_cap, "memory plan byte calculation overflow");
    return SWG_ADJ_E_OOM;
  }

  if (cfg->checkpoint_policy == SWG_ADJ_CKPT_HOST_SPILL) {
    if (!add_u64_checked(fwd_bytes, bar_bytes, &tmp_u) ||
        !add_u64_checked(tmp_u, ws_bytes, &tmp_u) ||
        !add_u64_checked(tmp_u, fwd_a, &dev_bytes)) {
      copy_str(err, err_cap, "device_bytes plan overflow");
      return SWG_ADJ_E_OOM;
    }
    host_bytes = ckpt_bytes;
  } else {
    if (!add_u64_checked(fwd_bytes, ckpt_bytes, &tmp_u) ||
        !add_u64_checked(tmp_u, bar_bytes, &tmp_u) ||
        !add_u64_checked(tmp_u, ws_bytes, &dev_bytes)) {
      copy_str(err, err_cap, "device_bytes plan overflow");
      return SWG_ADJ_E_OOM;
    }
    host_bytes = 0u;
  }

  memset(out_plan, 0, sizeof(*out_plan));
  out_plan->struct_size = sizeof(SwgAdjPlan);
  out_plan->abi_version = SWG_ADJ_ABI_VERSION;
  out_plan->backend = cfg->backend;
  out_plan->mode = cfg->mode;
  out_plan->k_mode = cfg->k_mode;
  out_plan->checkpoint_policy = cfg->checkpoint_policy;
  out_plan->checkpoint_slots = cslots;
  out_plan->n_points = n_pts;
  out_plan->n_roi = n_roi;
  out_plan->n_bc_points = n_bc;
  out_plan->mdc = mdc;
  out_plan->msc = msc;
  out_plan->batch_size = cfg->batch_size;
  out_plan->n_groups = cfg->n_groups;
  out_plan->max_iterations = kmax;
  out_plan->varfr = cfg->varfr;
  out_plan->varwi = cfg->varwi;
  out_plan->reserved_u8[0] = 0u;
  out_plan->reserved_u8[1] = 0u;
  out_plan->device_bytes = dev_bytes;
  out_plan->host_pinned_bytes = host_bytes;
  out_plan->workspace_bytes = ws_bytes;
  out_plan->forward_arena_bytes = fwd_bytes;
  out_plan->checkpoint_bytes = ckpt_bytes;
  out_plan->bar_bytes = bar_bytes;
  out_plan->fits_vram =
      ((cfg->vram_budget_bytes == 0u || dev_bytes <= cfg->vram_budget_bytes) &&
       (cfg->host_budget_bytes == 0u || host_bytes <= cfg->host_budget_bytes))
          ? 1
          : 0;
  return SWG_ADJ_OK;
}

static void init_receipt_out(SwgAdjReceipt* rcpt, int32_t mode_req) {
  if (!rcpt) return;
  memset(rcpt, 0, sizeof(*rcpt));
  rcpt->struct_size = sizeof(SwgAdjReceipt);
  rcpt->abi_version = SWG_ADJ_ABI_VERSION;
  rcpt->mode_requested = mode_req;
  rcpt->mode_executed = mode_req;
}

static int check_receipt_in(SwgAdjReceipt* rcpt, char* err, size_t err_cap) {
  if (!rcpt) return SWG_ADJ_OK;
  if (rcpt->struct_size != sizeof(SwgAdjReceipt) || rcpt->abi_version != SWG_ADJ_ABI_VERSION) {
    copy_str(err, err_cap, "SwgAdjReceipt ABI/struct_size mismatch");
    return SWG_ADJ_E_ABI_MISMATCH;
  }
  return SWG_ADJ_OK;
}

static double mode_factor(int32_t mode, int32_t iquad) {
  if (mode == SWG_ADJ_MODE_DIA_IMPLICIT) {
    return (iquad == 0) ? 1.0 : 0.95;
  }
  if (mode == SWG_ADJ_MODE_IFT) return 1.02;
  return 1.0;
}

/* ---- Public C ABI (13 symbols) -------------------------------------------------------------------------- */

SWG_ADJ_API uint32_t swg_adj_abi_version(void) {
#ifdef MOCK_MUTANT_BAD_ABI
  return SWG_ADJ_ABI_VERSION + 1u;
#else
  return SWG_ADJ_ABI_VERSION;
#endif
}

#ifdef MOCK_MUTANT_SYMBOL_LEAK
SWG_ADJ_API int32_t swg_adj_leaked_internal_helper(void) {
  return 12345;
}
#endif

SWG_ADJ_API const char* swg_adj_strerror(int32_t status) {
  switch (status) {
    case SWG_ADJ_OK:             return "SWG_ADJ_OK";
    case SWG_ADJ_E_INVALID:      return "SWG_ADJ_E_INVALID";
    case SWG_ADJ_E_ABI_MISMATCH: return "SWG_ADJ_E_ABI_MISMATCH";
    case SWG_ADJ_E_UNSUPPORTED:  return "SWG_ADJ_E_UNSUPPORTED";
    case SWG_ADJ_E_UNSTABLE:     return "SWG_ADJ_E_UNSTABLE";
    case SWG_ADJ_E_NONDIFF:      return "SWG_ADJ_E_NONDIFF";
    case SWG_ADJ_E_NONFINITE:    return "SWG_ADJ_E_NONFINITE";
    case SWG_ADJ_E_OOM:          return "SWG_ADJ_E_OOM";
    case SWG_ADJ_E_LEASE:        return "SWG_ADJ_E_LEASE";
    case SWG_ADJ_E_CUDA:         return "SWG_ADJ_E_CUDA";
    case SWG_ADJ_E_INTERNAL:     return "SWG_ADJ_E_INTERNAL";
    case SWG_ADJ_E_CERTIFICATE:  return "SWG_ADJ_E_CERTIFICATE";
    default:                     return "SWG_ADJ_E_UNKNOWN";
  }
}

SWG_ADJ_API const char* swg_adj_last_error(const SwgAdjEngine* engine) {
  SwgAdjEngine* mut_eng = (SwgAdjEngine*)engine;
  if (pin_engine(mut_eng)) {
    pthread_mutex_lock(&mut_eng->mu);
    copy_str(g_thread_err, sizeof(g_thread_err), mut_eng->last_error);
    pthread_mutex_unlock(&mut_eng->mu);
    unpin_engine(mut_eng);
  }
  return g_thread_err;
}

SWG_ADJ_API int32_t swg_adj_default_config(SwgAdjConfig* cfg, size_t struct_size) {
  if (!cfg) {
    set_err_locked(NULL, "swg_adj_default_config: cfg is NULL");
    return SWG_ADJ_E_INVALID;
  }
#ifdef MOCK_MUTANT_WRONG_STRUCT_SIZE
  if (struct_size != sizeof(SwgAdjConfig) + 8u) {
    set_err_locked(NULL, "mutant wrong struct_size check");
    return SWG_ADJ_E_ABI_MISMATCH;
  }
#else
  if (struct_size != sizeof(SwgAdjConfig)) {
    set_err_locked(NULL, "SwgAdjConfig struct_size mismatch");
    return SWG_ADJ_E_ABI_MISMATCH;
  }
#endif
  memset(cfg, 0, sizeof(*cfg));
  cfg->struct_size = sizeof(SwgAdjConfig);
  cfg->abi_version = SWG_ADJ_ABI_VERSION;
  cfg->backend = SWG_ADJ_BACKEND_CPU;
  cfg->mode = SWG_ADJ_MODE_DISCRETE;
  cfg->k_mode = SWG_ADJ_K_NATURAL;
  cfg->checkpoint_policy = SWG_ADJ_CKPT_FULL_TAPE;
  cfg->checkpoint_slots = 0;
  cfg->batch_size = 1;
  cfg->n_groups = 1;
  cfg->device_id = 0;
  cfg->max_iterations = 0;
  cfg->obs_mask = SWG_ADJ_OBS_HS;
  cfg->param_mask = SWG_ADJ_PARAM_DEPTH;
  cfg->n_roi = 0;
  cfg->n_bc_points = 0;
  cfg->icond = 0;
  cfg->iquad = -1;
  cfg->iwind = -1;
  cfg->flags = 0;
  cfg->varfr = 0u;
  cfg->varwi = 0u;
  cfg->reserved_u8[0] = 0u;
  cfg->reserved_u8[1] = 0u;
  cfg->reserved0 = 0;
  return SWG_ADJ_OK;
}

SWG_ADJ_API int32_t swg_adj_plan(const SwgAdjConfig* cfg, SwgAdjPlan* out_plan) {
  char err[SWG_ADJ_DETAIL_LEN];
  int st;
  err[0] = '\0';
  st = validate_and_compute_plan(cfg, out_plan, err, sizeof(err));
  if (st != SWG_ADJ_OK) {
    set_err_locked(NULL, err);
  }
  return st;
}

SWG_ADJ_API int32_t swg_adj_create(const SwgAdjConfig* cfg, SwgAdjEngine** out_engine) {
  SwgAdjPlan plan;
  SwgAdjEngine* eng;
  char err[SWG_ADJ_DETAIL_LEN];
  int st, slot_found = 0;
  int32_t i;
  uint64_t new_eid = 0u;

  if (!out_engine) {
    set_err_locked(NULL, "swg_adj_create: out_engine is NULL");
    return SWG_ADJ_E_INVALID;
  }
  *out_engine = NULL;
  memset(&plan, 0, sizeof(plan));
  plan.struct_size = sizeof(plan);
  plan.abi_version = SWG_ADJ_ABI_VERSION;
  err[0] = '\0';
  st = validate_and_compute_plan(cfg, &plan, err, sizeof(err));
  if (st != SWG_ADJ_OK) {
    set_err_locked(NULL, err);
    return st;
  }
  if (!plan.fits_vram) {
    set_err_locked(NULL, "plan does not fit vram_budget_bytes / host_budget_bytes");
    return SWG_ADJ_E_OOM;
  }
  eng = (SwgAdjEngine*)calloc(1, sizeof(SwgAdjEngine));
  if (!eng) {
    set_err_locked(NULL, "host allocation failed for SwgAdjEngine");
    return SWG_ADJ_E_OOM;
  }
  if (pthread_mutex_init(&eng->mu, NULL) != 0) {
    free(eng);
    set_err_locked(NULL, "pthread_mutex_init failed");
    return SWG_ADJ_E_INTERNAL;
  }
  eng->plan = plan;
  eng->device_id = cfg->device_id;
  eng->icond = cfg->icond;
  eng->iquad = (cfg->iquad == -1) ? 0 : cfg->iquad;
  eng->iwind = (cfg->iwind == -1) ? 0 : cfg->iwind;
  eng->obs_mask = cfg->obs_mask;
  eng->param_mask = cfg->param_mask;
  eng->trigger = parse_trigger(cfg->capsule_path);
  eng->roi_nodes = (int32_t*)malloc((size_t)plan.n_roi * sizeof(int32_t));
  eng->bc_nodes = (int32_t*)malloc((size_t)(plan.n_bc_points > 0 ? plan.n_bc_points : 1) * sizeof(int32_t));
  eng->is_bc = (uint8_t*)calloc((size_t)plan.n_points, sizeof(uint8_t));
  if (!eng->roi_nodes || !eng->bc_nodes || !eng->is_bc) {
    free(eng->roi_nodes);
    free(eng->bc_nodes);
    free(eng->is_bc);
    pthread_mutex_destroy(&eng->mu);
    free(eng);
    set_err_locked(NULL, "host allocation failed for roi_nodes/bc_nodes");
    return SWG_ADJ_E_OOM;
  }
  if (cfg->n_roi > 0 && cfg->roi_nodes) {
    memcpy(eng->roi_nodes, cfg->roi_nodes, (size_t)plan.n_roi * sizeof(int32_t));
  } else {
    for (i = 0; i < plan.n_roi; ++i) eng->roi_nodes[i] = i;
  }
  if (cfg->n_bc_points > 0 && cfg->bc_nodes) {
    memcpy(eng->bc_nodes, cfg->bc_nodes, (size_t)plan.n_bc_points * sizeof(int32_t));
  } else {
    for (i = 0; i < plan.n_bc_points; ++i) eng->bc_nodes[i] = i;
  }
  for (i = 0; i < plan.n_bc_points; ++i) {
    eng->is_bc[eng->bc_nodes[i]] = 1u;
  }

  pthread_mutex_lock(&g_reg_mu);
  if (g_next_engine_id < UINT64_MAX) {
    for (i = 0; i < MOCK_MAX_ENGINES; ++i) {
      if (g_engines[i] == NULL) {
        new_eid = g_next_engine_id++;
        eng->engine_id = new_eid;
        g_engines[i] = eng;
        slot_found = 1;
        break;
      }
    }
  }
  pthread_mutex_unlock(&g_reg_mu);

  if (!slot_found) {
    free(eng->roi_nodes);
    free(eng->bc_nodes);
    free(eng->is_bc);
    pthread_mutex_destroy(&eng->mu);
    free(eng);
    set_err_locked(NULL, "mock engine registry full or engine_id exhausted");
    return SWG_ADJ_E_OOM;
  }
  *out_engine = eng;
  return SWG_ADJ_OK;
}

SWG_ADJ_API int32_t swg_adj_get_bc_nodes(const SwgAdjEngine* engine, int32_t* out_nodes,
                                         uint32_t capacity, uint32_t* out_count) {
  SwgAdjEngine* mut_eng = (SwgAdjEngine*)engine;
  uint32_t n_bc;
  if (!pin_engine(mut_eng)) {
    set_err_locked(NULL, "swg_adj_get_bc_nodes: invalid engine handle");
    return SWG_ADJ_E_LEASE;
  }
  pthread_mutex_lock(&mut_eng->mu);
  n_bc = (uint32_t)mut_eng->plan.n_bc_points;
  if (out_count) *out_count = n_bc;
  if (!out_nodes) {
    if (capacity != 0u || !out_count) {
      set_err_locked(mut_eng, "swg_adj_get_bc_nodes: NULL out_nodes requires capacity==0 and non-NULL out_count");
      pthread_mutex_unlock(&mut_eng->mu);
      unpin_engine(mut_eng);
      return SWG_ADJ_E_INVALID;
    }
    pthread_mutex_unlock(&mut_eng->mu);
    unpin_engine(mut_eng);
    return SWG_ADJ_OK;
  }
  if ((((uintptr_t)out_nodes) % sizeof(int32_t)) != 0u) {
    set_err_locked(mut_eng, "swg_adj_get_bc_nodes: out_nodes pointer misaligned for int32");
    pthread_mutex_unlock(&mut_eng->mu);
    unpin_engine(mut_eng);
    return SWG_ADJ_E_INVALID;
  }
  if (capacity < n_bc) {
    set_err_locked(mut_eng, "swg_adj_get_bc_nodes: capacity < n_bc_points");
    pthread_mutex_unlock(&mut_eng->mu);
    unpin_engine(mut_eng);
    return SWG_ADJ_E_INVALID;
  }
  if (n_bc > 0u) {
    memcpy(out_nodes, mut_eng->bc_nodes, (size_t)n_bc * sizeof(int32_t));
  }
  pthread_mutex_unlock(&mut_eng->mu);
  unpin_engine(mut_eng);
  return SWG_ADJ_OK;
}

SWG_ADJ_API int32_t swg_adj_zero_buffer(SwgAdjEngine* engine, const SwgAdjTensorView* view,
                                        uintptr_t stream_handle) {
  char err[SWG_ADJ_DETAIL_LEN];
  MemSpan sp;
  int st;
  if (!pin_engine(engine)) {
    set_err_locked(NULL, "swg_adj_zero_buffer: invalid engine handle");
    return SWG_ADJ_E_LEASE;
  }
  pthread_mutex_lock(&engine->mu);
  if (engine->plan.backend == SWG_ADJ_BACKEND_CUDA && engine->trigger != TRIG_CUDA_HOST_BACKED) {
    set_err_locked(engine, "swg_adj_zero_buffer: non-host-backed CUDA unsupported in mock DSO");
    pthread_mutex_unlock(&engine->mu);
    unpin_engine(engine);
    return SWG_ADJ_E_UNSUPPORTED;
  }
  err[0] = '\0';
  st = validate_view_and_span(view, engine->plan.backend, engine->device_id, &sp, err, sizeof(err));
  if (st != SWG_ADJ_OK) {
    set_err_locked(engine, err);
    pthread_mutex_unlock(&engine->mu);
    unpin_engine(engine);
    return st;
  }
  memset((void*)sp.start, 0, (size_t)(sp.end - sp.start));
  engine->last_stream_waited = stream_handle;
  pthread_mutex_unlock(&engine->mu);
  unpin_engine(engine);
  return SWG_ADJ_OK;
}

static int32_t forward_impl(SwgAdjEngine* engine, const SwgAdjForwardRequest* req,
                            SwgAdjLease** out_lease, SwgAdjReceipt* out_receipt) {
  char err[SWG_ADJ_DETAIL_LEN];
  int st;
  int allow_host_cuda = (engine->trigger == TRIG_CUDA_HOST_BACKED);
  size_t Bs, Gs, Ns, n_rois, n_bcs, mscs, mdcs, n_binss;
  size_t bs, gs, ps, rs, ib, is_i, id_i, bins;
  size_t gn_cnt = 0u, bn_cnt = 0u, cf_cnt = 0u, wind_cnt = 0u, g2_cnt = 0u;
  size_t broi_cnt = 0u, b_bc_cnt = 0u, bc_spec_cnt = 0u, bnbins_cnt = 0u;
  uint32_t i, j;
  MockLeaseSlot tmp;
  MemSpan p_spans[MOCK_MAX_DESCS], o_spans[MOCK_MAX_DESCS];
  MemSpan cs_span, ck_span, cg_span;
  int has_cs = 0, has_ck = 0, has_cg = 0;
  double mfac;
  double* bc_scalar = NULL;
  double* init_scalar = NULL;

  err[0] = '\0';
  if (!req) {
    set_err_locked(engine, "swg_adj_forward: req is NULL");
    return SWG_ADJ_E_INVALID;
  }
  if (req->struct_size != sizeof(SwgAdjForwardRequest) || req->abi_version != SWG_ADJ_ABI_VERSION) {
    set_err_locked(engine, "SwgAdjForwardRequest ABI/struct_size mismatch");
    return SWG_ADJ_E_ABI_MISMATCH;
  }
  st = check_receipt_in(out_receipt, err, sizeof(err));
  if (st != SWG_ADJ_OK) {
    scrub_validated_forward_outputs(req, engine->plan.backend, engine->device_id, allow_host_cuda);
    set_err_locked(engine, err);
    return st;
  }
  init_receipt_out(out_receipt, req->mode);
  if (out_receipt) out_receipt->stream_handle_observed = req->stream_handle;

  if (engine->plan.backend == SWG_ADJ_BACKEND_CUDA && !allow_host_cuda) {
    set_err_locked(engine, "non-host-backed CUDA forward unsupported in mock DSO");
    if (out_receipt) { out_receipt->status = SWG_ADJ_E_UNSUPPORTED; copy_str(out_receipt->detail, SWG_ADJ_DETAIL_LEN, engine->last_error); }
    return SWG_ADJ_E_UNSUPPORTED;
  }
  if (req->n_params == 0u || req->n_params > MOCK_MAX_DESCS || !req->params ||
      req->n_outputs == 0u || req->n_outputs > MOCK_MAX_DESCS || !req->outputs) {
    if (req->n_outputs >= 1u && req->n_outputs <= MOCK_MAX_DESCS && req->outputs) {
      scrub_validated_forward_outputs(req, engine->plan.backend, engine->device_id, allow_host_cuda);
    }
    set_err_locked(engine, "forward requires 1..16 params and 1..16 outputs");
    if (out_receipt) { out_receipt->status = SWG_ADJ_E_INVALID; copy_str(out_receipt->detail, SWG_ADJ_DETAIL_LEN, engine->last_error); }
    return SWG_ADJ_E_INVALID;
  }
  if (req->flags != 0 || req->reserved0 != 0) {
    scrub_validated_forward_outputs(req, engine->plan.backend, engine->device_id, allow_host_cuda);
    set_err_locked(engine, "SwgAdjForwardRequest flags/reserved0 must be 0");
    if (out_receipt) { out_receipt->status = SWG_ADJ_E_INVALID; copy_str(out_receipt->detail, SWG_ADJ_DETAIL_LEN, engine->last_error); }
    return SWG_ADJ_E_INVALID;
  }
  if (req->mode != engine->plan.mode) {
    scrub_validated_forward_outputs(req, engine->plan.backend, engine->device_id, allow_host_cuda);
    set_err_locked(engine, "forward request mode does not match engine mode (no silent fallback)");
    if (out_receipt) { out_receipt->status = SWG_ADJ_E_INVALID; copy_str(out_receipt->detail, SWG_ADJ_DETAIL_LEN, engine->last_error); }
    return SWG_ADJ_E_INVALID;
  }
  if (req->retain_lease != 0 && req->retain_lease != 1) {
    scrub_validated_forward_outputs(req, engine->plan.backend, engine->device_id, allow_host_cuda);
    set_err_locked(engine, "retain_lease must be 0 or 1");
    if (out_receipt) { out_receipt->status = SWG_ADJ_E_INVALID; copy_str(out_receipt->detail, SWG_ADJ_DETAIL_LEN, engine->last_error); }
    return SWG_ADJ_E_INVALID;
  }
  if (req->retain_lease == 1 && !out_lease) {
    scrub_validated_forward_outputs(req, engine->plan.backend, engine->device_id, allow_host_cuda);
    set_err_locked(engine, "retain_lease=1 requires non-NULL out_lease");
    if (out_receipt) { out_receipt->status = SWG_ADJ_E_INVALID; copy_str(out_receipt->detail, SWG_ADJ_DETAIL_LEN, engine->last_error); }
    return SWG_ADJ_E_INVALID;
  }
  if (req->batch_size < 1 || req->batch_size > engine->plan.batch_size ||
      req->n_groups < 1 || req->n_groups > engine->plan.n_groups ||
      req->n_groups > req->batch_size) {
    scrub_validated_forward_outputs(req, engine->plan.backend, engine->device_id, allow_host_cuda);
    set_err_locked(engine, "invalid active batch_size or n_groups");
    if (out_receipt) { out_receipt->status = SWG_ADJ_E_INVALID; copy_str(out_receipt->detail, SWG_ADJ_DETAIL_LEN, engine->last_error); }
    return SWG_ADJ_E_INVALID;
  }

  Bs = (size_t)req->batch_size;
  Gs = (size_t)req->n_groups;
  Ns = (size_t)engine->plan.n_points;
  n_rois = (size_t)engine->plan.n_roi;
  n_bcs = (size_t)engine->plan.n_bc_points;
  mscs = (size_t)engine->plan.msc;
  mdcs = (size_t)engine->plan.mdc;

  if (req->case_groups != NULL) {
    st = validate_i32_host_span(req->case_groups, Bs, &cg_span, "case_groups", err, sizeof(err));
    if (st != SWG_ADJ_OK) {
      scrub_validated_forward_outputs(req, engine->plan.backend, engine->device_id, allow_host_cuda);
      set_err_locked(engine, err);
      if (out_receipt) { out_receipt->status = st; copy_str(out_receipt->detail, SWG_ADJ_DETAIL_LEN, err); }
      return st;
    }
    has_cg = 1;
  }
  if (req->case_status != NULL || req->case_k != NULL) {
    if (req->case_capacity < (uint32_t)req->batch_size) {
      scrub_validated_forward_outputs(req, engine->plan.backend, engine->device_id, allow_host_cuda);
      set_err_locked(engine, "case_capacity < batch_size while case_status/case_k non-NULL");
      if (out_receipt) { out_receipt->status = SWG_ADJ_E_INVALID; copy_str(out_receipt->detail, SWG_ADJ_DETAIL_LEN, engine->last_error); }
      return SWG_ADJ_E_INVALID;
    }
    if (req->case_status != NULL) {
      st = validate_i32_host_span(req->case_status, (size_t)req->case_capacity, &cs_span, "case_status", err, sizeof(err));
      if (st != SWG_ADJ_OK) {
        scrub_validated_forward_outputs(req, engine->plan.backend, engine->device_id, allow_host_cuda);
        set_err_locked(engine, err);
        if (out_receipt) { out_receipt->status = st; copy_str(out_receipt->detail, SWG_ADJ_DETAIL_LEN, err); }
        return st;
      }
      has_cs = 1;
    }
    if (req->case_k != NULL) {
      st = validate_i32_host_span(req->case_k, (size_t)req->case_capacity, &ck_span, "case_k", err, sizeof(err));
      if (st != SWG_ADJ_OK) {
        scrub_validated_forward_outputs(req, engine->plan.backend, engine->device_id, allow_host_cuda);
        set_err_locked(engine, err);
        if (out_receipt) { out_receipt->status = st; copy_str(out_receipt->detail, SWG_ADJ_DETAIL_LEN, err); }
        return st;
      }
      has_ck = 1;
    }
    if (has_cs && has_ck && spans_overlap(&cs_span, &ck_span)) {
      scrub_validated_forward_outputs(req, engine->plan.backend, engine->device_id, allow_host_cuda);
      set_err_locked(engine, "overlapping case_status and case_k buffers refused");
      if (out_receipt) { out_receipt->status = SWG_ADJ_E_INVALID; copy_str(out_receipt->detail, SWG_ADJ_DETAIL_LEN, engine->last_error); }
      return SWG_ADJ_E_INVALID;
    }
  }

#ifndef MOCK_MUTANT_ARGMAX_ALLOW
  if ((req->obs_mask & (uint32_t)SWG_ADJ_OBS_ARGMAX_MASK) != 0u) {
    scrub_validated_forward_outputs(req, engine->plan.backend, engine->device_id, allow_host_cuda);
    set_err_locked(engine, "forward requested non-differentiable argmax observable (RTP/PDIR/TPS)");
    if (out_receipt) { out_receipt->status = SWG_ADJ_E_NONDIFF; copy_str(out_receipt->detail, SWG_ADJ_DETAIL_LEN, engine->last_error); }
    return SWG_ADJ_E_NONDIFF;
  }
#endif
  if ((req->obs_mask & ~engine->obs_mask) != 0u) {
    scrub_validated_forward_outputs(req, engine->plan.backend, engine->device_id, allow_host_cuda);
    set_err_locked(engine, "forward obs_mask exceeds engine plan obs_mask");
    if (out_receipt) { out_receipt->status = SWG_ADJ_E_INVALID; copy_str(out_receipt->detail, SWG_ADJ_DETAIL_LEN, engine->last_error); }
    return SWG_ADJ_E_INVALID;
  }
  if ((req->param_mask & ~engine->param_mask) != 0u) {
    scrub_validated_forward_outputs(req, engine->plan.backend, engine->device_id, allow_host_cuda);
    set_err_locked(engine, "forward param_mask exceeds engine plan param_mask");
    if (out_receipt) { out_receipt->status = SWG_ADJ_E_INVALID; copy_str(out_receipt->detail, SWG_ADJ_DETAIL_LEN, engine->last_error); }
    return SWG_ADJ_E_INVALID;
  }

  /* A11: Checked size_t allocation/index products + mock host workspace cap. */
  if (!mul_size_checked(mscs, mdcs, &n_binss) ||
      !mul_size_checked(Gs, Ns, &gn_cnt) ||
      !mul_size_checked(Bs, Ns, &bn_cnt) ||
      !mul_size_checked(Gs, 2u, &g2_cnt) ||
      !mul_size_checked(Bs, n_rois, &broi_cnt) ||
      !mul_size_checked(Bs, n_bcs > 0u ? n_bcs : 1u, &b_bc_cnt) ||
      !mul_size_checked(b_bc_cnt, n_binss, &bc_spec_cnt) ||
      !mul_size_checked(bn_cnt, n_binss, &bnbins_cnt)) {
    scrub_validated_forward_outputs(req, engine->plan.backend, engine->device_id, allow_host_cuda);
    set_err_locked(engine, "forward allocation/index product overflow");
    if (out_receipt) { out_receipt->status = SWG_ADJ_E_OOM; copy_str(out_receipt->detail, SWG_ADJ_DETAIL_LEN, engine->last_error); }
    return SWG_ADJ_E_OOM;
  }
  cf_cnt = engine->plan.varfr ? gn_cnt : Gs;
  if (engine->plan.varwi) {
    if (!mul_size_checked(bn_cnt, 2u, &wind_cnt)) {
      scrub_validated_forward_outputs(req, engine->plan.backend, engine->device_id, allow_host_cuda);
      set_err_locked(engine, "forward wind allocation overflow");
      if (out_receipt) { out_receipt->status = SWG_ADJ_E_OOM; copy_str(out_receipt->detail, SWG_ADJ_DETAIL_LEN, engine->last_error); }
      return SWG_ADJ_E_OOM;
    }
  } else {
    if (!mul_size_checked(Bs, 2u, &wind_cnt)) {
      scrub_validated_forward_outputs(req, engine->plan.backend, engine->device_id, allow_host_cuda);
      set_err_locked(engine, "forward wind allocation overflow");
      if (out_receipt) { out_receipt->status = SWG_ADJ_E_OOM; copy_str(out_receipt->detail, SWG_ADJ_DETAIL_LEN, engine->last_error); }
      return SWG_ADJ_E_OOM;
    }
  }
  if (gn_cnt > MOCK_MAX_HOST_ELEMS || bn_cnt > MOCK_MAX_HOST_ELEMS ||
      wind_cnt > MOCK_MAX_HOST_ELEMS || bc_spec_cnt > MOCK_MAX_HOST_ELEMS ||
      bnbins_cnt > MOCK_MAX_HOST_ELEMS || g2_cnt > MOCK_MAX_HOST_ELEMS) {
    scrub_validated_forward_outputs(req, engine->plan.backend, engine->device_id, allow_host_cuda);
    set_err_locked(engine, "forward host workspace exceeds mock memory limit");
    if (out_receipt) { out_receipt->status = SWG_ADJ_E_OOM; copy_str(out_receipt->detail, SWG_ADJ_DETAIL_LEN, engine->last_error); }
    return SWG_ADJ_E_OOM;
  }

  /* Validate tag_bit masks, normative P1 shapes, alignment, and non-overlap before allocating or writing. */
  {
    uint32_t seen_p = 0u, seen_o = 0u;
    for (i = 0; i < req->n_params; ++i) {
      const SwgAdjTaggedTensor* tt = &req->params[i];
      uint32_t tb;
      int shape_ok = 0;
      if (tt->struct_size != sizeof(SwgAdjTaggedTensor) || tt->abi_version != SWG_ADJ_ABI_VERSION) {
        scrub_validated_forward_outputs(req, engine->plan.backend, engine->device_id, allow_host_cuda);
        set_err_locked(engine, "SwgAdjTaggedTensor(param) ABI/struct_size mismatch");
        if (out_receipt) { out_receipt->status = SWG_ADJ_E_ABI_MISMATCH; copy_str(out_receipt->detail, SWG_ADJ_DETAIL_LEN, engine->last_error); }
        return SWG_ADJ_E_ABI_MISMATCH;
      }
      tb = tt->tag_bit;
      if (tb == 0u || (tb & (tb - 1u)) != 0u || (seen_p & tb) != 0u) {
        scrub_validated_forward_outputs(req, engine->plan.backend, engine->device_id, allow_host_cuda);
        set_err_locked(engine, "params tag_bit must be a unique single bit");
        if (out_receipt) { out_receipt->status = SWG_ADJ_E_INVALID; copy_str(out_receipt->detail, SWG_ADJ_DETAIL_LEN, engine->last_error); }
        return SWG_ADJ_E_INVALID;
      }
      seen_p |= tb;
      st = validate_view_and_span(&tt->view, engine->plan.backend, engine->device_id, &p_spans[i], err, sizeof(err));
      if (st != SWG_ADJ_OK) {
        scrub_validated_forward_outputs(req, engine->plan.backend, engine->device_id, allow_host_cuda);
        set_err_locked(engine, err);
        if (out_receipt) { out_receipt->status = st; copy_str(out_receipt->detail, SWG_ADJ_DETAIL_LEN, err); }
        return st;
      }
      if (tb == SWG_ADJ_PARAM_DEPTH) {
        shape_ok = view_matches_shape2(&tt->view, (int64_t)Gs, (int64_t)Ns);
      } else if (tb == SWG_ADJ_PARAM_WLEV) {
        shape_ok = view_matches_shape1(&tt->view, (int64_t)Gs);
      } else if (tb == SWG_ADJ_PARAM_CF) {
        shape_ok = engine->plan.varfr ? view_matches_shape2(&tt->view, (int64_t)Gs, (int64_t)Ns)
                                      : view_matches_shape1(&tt->view, (int64_t)Gs);
      } else if (tb == SWG_ADJ_PARAM_PSURF) {
        shape_ok = view_matches_shape2(&tt->view, (int64_t)Gs, 2);
      } else if (tb == SWG_ADJ_PARAM_WIND) {
        shape_ok = engine->plan.varwi ? view_matches_shape3(&tt->view, (int64_t)Bs, 2, (int64_t)Ns)
                                      : view_matches_shape2(&tt->view, (int64_t)Bs, 2);
      } else if (tb == SWG_ADJ_PARAM_BC_SPEC) {
        shape_ok = (n_bcs > 0u) && view_matches_shape4(&tt->view, (int64_t)Bs, (int64_t)n_bcs, (int64_t)mscs, (int64_t)mdcs);
      } else if (tb == SWG_ADJ_PARAM_INITIAL_AC2) {
        shape_ok = view_matches_shape4(&tt->view, (int64_t)Bs, (int64_t)Ns, (int64_t)mscs, (int64_t)mdcs);
      }
      if (!shape_ok) {
        scrub_validated_forward_outputs(req, engine->plan.backend, engine->device_id, allow_host_cuda);
        set_err_locked(engine, "parameter tensor shape violates normative ABI layout");
        if (out_receipt) { out_receipt->status = SWG_ADJ_E_INVALID; copy_str(out_receipt->detail, SWG_ADJ_DETAIL_LEN, engine->last_error); }
        return SWG_ADJ_E_INVALID;
      }
    }
    if (seen_p != req->param_mask) {
      scrub_validated_forward_outputs(req, engine->plan.backend, engine->device_id, allow_host_cuda);
      set_err_locked(engine, "params tag_bit union does not match req->param_mask");
      if (out_receipt) { out_receipt->status = SWG_ADJ_E_INVALID; copy_str(out_receipt->detail, SWG_ADJ_DETAIL_LEN, engine->last_error); }
      return SWG_ADJ_E_INVALID;
    }

    for (i = 0; i < req->n_outputs; ++i) {
      const SwgAdjTaggedTensor* tt = &req->outputs[i];
      uint32_t tb;
      int shape_ok;
      if (tt->struct_size != sizeof(SwgAdjTaggedTensor) || tt->abi_version != SWG_ADJ_ABI_VERSION) {
        scrub_validated_forward_outputs(req, engine->plan.backend, engine->device_id, allow_host_cuda);
        set_err_locked(engine, "SwgAdjTaggedTensor(output) ABI/struct_size mismatch");
        if (out_receipt) { out_receipt->status = SWG_ADJ_E_ABI_MISMATCH; copy_str(out_receipt->detail, SWG_ADJ_DETAIL_LEN, engine->last_error); }
        return SWG_ADJ_E_ABI_MISMATCH;
      }
      tb = tt->tag_bit;
      if (tb == 0u || (tb & (tb - 1u)) != 0u || (seen_o & tb) != 0u) {
        scrub_validated_forward_outputs(req, engine->plan.backend, engine->device_id, allow_host_cuda);
        set_err_locked(engine, "outputs tag_bit must be a unique single bit");
        if (out_receipt) { out_receipt->status = SWG_ADJ_E_INVALID; copy_str(out_receipt->detail, SWG_ADJ_DETAIL_LEN, engine->last_error); }
        return SWG_ADJ_E_INVALID;
      }
      seen_o |= tb;
      st = validate_view_and_span(&tt->view, engine->plan.backend, engine->device_id, &o_spans[i], err, sizeof(err));
      if (st != SWG_ADJ_OK) {
        scrub_validated_forward_outputs(req, engine->plan.backend, engine->device_id, allow_host_cuda);
        set_err_locked(engine, err);
        if (out_receipt) { out_receipt->status = st; copy_str(out_receipt->detail, SWG_ADJ_DETAIL_LEN, err); }
        return st;
      }
      shape_ok = (tb == SWG_ADJ_OBS_AC2)
                     ? view_matches_shape4(&tt->view, (int64_t)Bs, (int64_t)Ns, (int64_t)mscs, (int64_t)mdcs)
                     : view_matches_shape2(&tt->view, (int64_t)Bs, (int64_t)n_rois);
      if (!shape_ok) {
        scrub_validated_forward_outputs(req, engine->plan.backend, engine->device_id, allow_host_cuda);
        set_err_locked(engine, "output tensor shape violates normative ABI layout");
        if (out_receipt) { out_receipt->status = SWG_ADJ_E_INVALID; copy_str(out_receipt->detail, SWG_ADJ_DETAIL_LEN, engine->last_error); }
        return SWG_ADJ_E_INVALID;
      }
    }
    if (seen_o != req->obs_mask) {
      scrub_validated_forward_outputs(req, engine->plan.backend, engine->device_id, allow_host_cuda);
      set_err_locked(engine, "outputs tag_bit union does not match req->obs_mask");
      if (out_receipt) { out_receipt->status = SWG_ADJ_E_INVALID; copy_str(out_receipt->detail, SWG_ADJ_DETAIL_LEN, engine->last_error); }
      return SWG_ADJ_E_INVALID;
    }
    for (i = 0; i < req->n_outputs; ++i) {
      for (j = i + 1u; j < req->n_outputs; ++j) {
        if (spans_overlap(&o_spans[i], &o_spans[j])) {
          scrub_validated_forward_outputs(req, engine->plan.backend, engine->device_id, allow_host_cuda);
          set_err_locked(engine, "overlapping output buffers refused");
          if (out_receipt) { out_receipt->status = SWG_ADJ_E_INVALID; copy_str(out_receipt->detail, SWG_ADJ_DETAIL_LEN, engine->last_error); }
          return SWG_ADJ_E_INVALID;
        }
      }
      for (j = 0; j < req->n_params; ++j) {
        if (spans_overlap(&o_spans[i], &p_spans[j])) {
          scrub_validated_forward_outputs(req, engine->plan.backend, engine->device_id, allow_host_cuda);
          set_err_locked(engine, "overlapping input/output buffers refused");
          if (out_receipt) { out_receipt->status = SWG_ADJ_E_INVALID; copy_str(out_receipt->detail, SWG_ADJ_DETAIL_LEN, engine->last_error); }
          return SWG_ADJ_E_INVALID;
        }
      }
      if ((has_cs && spans_overlap(&o_spans[i], &cs_span)) ||
          (has_ck && spans_overlap(&o_spans[i], &ck_span)) ||
          (has_cg && spans_overlap(&o_spans[i], &cg_span))) {
        scrub_validated_forward_outputs(req, engine->plan.backend, engine->device_id, allow_host_cuda);
        set_err_locked(engine, "overlapping telemetry/output buffers refused");
        if (out_receipt) { out_receipt->status = SWG_ADJ_E_INVALID; copy_str(out_receipt->detail, SWG_ADJ_DETAIL_LEN, engine->last_error); }
        return SWG_ADJ_E_INVALID;
      }
    }
    for (j = 0; j < req->n_params; ++j) {
      if ((has_cs && spans_overlap(&p_spans[j], &cs_span)) ||
          (has_ck && spans_overlap(&p_spans[j], &ck_span))) {
        scrub_validated_forward_outputs(req, engine->plan.backend, engine->device_id, allow_host_cuda);
        set_err_locked(engine, "overlapping telemetry/input buffers refused");
        if (out_receipt) { out_receipt->status = SWG_ADJ_E_INVALID; copy_str(out_receipt->detail, SWG_ADJ_DETAIL_LEN, engine->last_error); }
        return SWG_ADJ_E_INVALID;
      }
    }
  }

  if (engine->trigger == TRIG_CERT_FAIL) {
    scrub_validated_forward_outputs(req, engine->plan.backend, engine->device_id, allow_host_cuda);
    set_err_locked(engine, "injected Mode-A / stability certificate failure");
    if (out_receipt) { out_receipt->status = SWG_ADJ_E_CERTIFICATE; copy_str(out_receipt->detail, SWG_ADJ_DETAIL_LEN, engine->last_error); }
    return SWG_ADJ_E_CERTIFICATE;
  }

  memset(&tmp, 0, sizeof(tmp));
  tmp.case_groups = (int32_t*)calloc(Bs, sizeof(int32_t));
  tmp.depth = (double*)calloc(gn_cnt, sizeof(double));
  tmp.wlev = (double*)calloc(Gs, sizeof(double));
  tmp.cf = (double*)calloc(cf_cnt, sizeof(double));
  tmp.wind = (double*)calloc(wind_cnt, sizeof(double));
  tmp.bc_spec = (double*)calloc(bc_spec_cnt, sizeof(double));
  tmp.initial_ac2 = (double*)calloc(bnbins_cnt, sizeof(double));
  tmp.psurf = (double*)calloc(g2_cnt, sizeof(double));
  bc_scalar = (double*)calloc(Bs, sizeof(double));
  init_scalar = (double*)calloc(bn_cnt, sizeof(double));
  if (!tmp.case_groups || !tmp.depth || !tmp.wlev || !tmp.cf || !tmp.wind ||
      !tmp.bc_spec || !tmp.initial_ac2 || !tmp.psurf || !bc_scalar || !init_scalar) {
    free_slot_arrays(&tmp);
    free(bc_scalar);
    free(init_scalar);
    scrub_validated_forward_outputs(req, engine->plan.backend, engine->device_id, allow_host_cuda);
    set_err_locked(engine, "host OOM in mock forward");
    if (out_receipt) { out_receipt->status = SWG_ADJ_E_OOM; copy_str(out_receipt->detail, SWG_ADJ_DETAIL_LEN, engine->last_error); }
    return SWG_ADJ_E_OOM;
  }

  for (bs = 0; bs < Bs; ++bs) {
    int32_t cg = req->case_groups ? req->case_groups[bs] : (Gs == 1u ? 0 : (int32_t)bs);
    if (cg < 0 || (size_t)cg >= Gs) {
      free_slot_arrays(&tmp);
      free(bc_scalar);
      free(init_scalar);
      scrub_validated_forward_outputs(req, engine->plan.backend, engine->device_id, allow_host_cuda);
      set_err_locked(engine, "case_groups entry out of 0..n_groups-1");
      if (out_receipt) { out_receipt->status = SWG_ADJ_E_INVALID; copy_str(out_receipt->detail, SWG_ADJ_DETAIL_LEN, engine->last_error); }
      return SWG_ADJ_E_INVALID;
    }
    tmp.case_groups[bs] = cg;
  }
  for (gs = 0; gs < Gs; ++gs) {
    tmp.wlev[gs] = 0.0;
    tmp.psurf[gs * 2u + 0u] = 1.0;
    tmp.psurf[gs * 2u + 1u] = 0.73;
    if (!engine->plan.varfr) tmp.cf[gs] = 0.038;
    for (ps = 0; ps < Ns; ++ps) {
      tmp.depth[gs * Ns + ps] = 10.0;
      if (engine->plan.varfr) tmp.cf[gs * Ns + ps] = 0.038;
    }
  }
  for (bins = 0; bins < bc_spec_cnt; ++bins) tmp.bc_spec[bins] = 1.0;

  for (i = 0; i < req->n_params; ++i) {
    const SwgAdjTaggedTensor* tt = &req->params[i];
    size_t k, numel_s = (size_t)tt->view.numel;
    for (k = 0; k < numel_s; ++k) {
      double pv = read_elem(&tt->view, k);
      if (!is_finite_f64(pv)) {
        free_slot_arrays(&tmp);
        free(bc_scalar);
        free(init_scalar);
        scrub_validated_forward_outputs(req, engine->plan.backend, engine->device_id, allow_host_cuda);
        set_err_locked(engine, "non-finite value in input parameter");
        if (out_receipt) { out_receipt->status = SWG_ADJ_E_NONFINITE; copy_str(out_receipt->detail, SWG_ADJ_DETAIL_LEN, engine->last_error); }
        return SWG_ADJ_E_NONFINITE;
      }
    }
    if (tt->tag_bit == SWG_ADJ_PARAM_DEPTH) {
      for (k = 0; k < gn_cnt; ++k) tmp.depth[k] = read_elem(&tt->view, k);
    } else if (tt->tag_bit == SWG_ADJ_PARAM_WLEV) {
      for (gs = 0; gs < Gs; ++gs) tmp.wlev[gs] = read_elem(&tt->view, gs);
    } else if (tt->tag_bit == SWG_ADJ_PARAM_CF) {
      for (k = 0; k < cf_cnt; ++k) tmp.cf[k] = read_elem(&tt->view, k);
    } else if (tt->tag_bit == SWG_ADJ_PARAM_WIND) {
      for (k = 0; k < wind_cnt; ++k) tmp.wind[k] = read_elem(&tt->view, k);
    } else if (tt->tag_bit == SWG_ADJ_PARAM_BC_SPEC) {
      for (k = 0; k < bc_spec_cnt; ++k) tmp.bc_spec[k] = read_elem(&tt->view, k);
    } else if (tt->tag_bit == SWG_ADJ_PARAM_INITIAL_AC2) {
      for (k = 0; k < bnbins_cnt; ++k) tmp.initial_ac2[k] = read_elem(&tt->view, k);
    } else if (tt->tag_bit == SWG_ADJ_PARAM_PSURF) {
      for (k = 0; k < g2_cnt; ++k) tmp.psurf[k] = read_elem(&tt->view, k);
    }
  }

  /* Precompute per-case bc_scalar and per-point init_scalar (respecting A1 BGRIDP overwrite & P9 IFT!). */
  for (bs = 0; bs < Bs; ++bs) {
    double bsum = 0.0;
    for (ib = 0; ib < n_bcs; ++ib) {
      for (is_i = 0; is_i < mscs; ++is_i) {
        for (id_i = 0; id_i < mdcs; ++id_i) {
          size_t idx = ((bs * n_bcs + ib) * mscs + is_i) * mdcs + id_i;
          bsum += bc_weight(ib, is_i, id_i, n_bcs, n_binss) * tmp.bc_spec[idx];
        }
      }
    }
    bc_scalar[bs] = bsum;
    for (ps = 0; ps < Ns; ++ps) {
      if (engine->is_bc[ps] || req->mode == SWG_ADJ_MODE_IFT) {
        /* Fable A1 hotfile-overwrite + P9 IFT: BGRIDP rows and steady IFT ignore initial_ac2 identically! */
        init_scalar[bs * Ns + ps] = 0.0;
      } else {
        double isum = 0.0;
        for (is_i = 0; is_i < mscs; ++is_i) {
          for (id_i = 0; id_i < mdcs; ++id_i) {
            size_t idx = ((bs * Ns + ps) * mscs + is_i) * mdcs + id_i;
            isum += init_weight(is_i, id_i, n_binss) * tmp.initial_ac2[idx];
          }
        }
        init_scalar[bs * Ns + ps] = isum;
      }
    }
  }

  mfac = mode_factor(req->mode, engine->iquad);

  /* Domain check before writing any outputs. */
  for (bs = 0; bs < Bs; ++bs) {
    size_t cgs = (size_t)tmp.case_groups[bs];
    double alpha = tmp.psurf[cgs * 2u + 0u], gamma = tmp.psurf[cgs * 2u + 1u];
    double pf = 0.5 * alpha + gamma;
    double bcf = 1.0 + 0.2 * bc_scalar[bs];
    for (ps = 0; ps < Ns; ++ps) {
      size_t pns = (ps + 1u) % Ns;
      double dp = tmp.depth[cgs * Ns + ps] + tmp.wlev[cgs];
      double dn = tmp.depth[cgs * Ns + pns] + tmp.wlev[cgs];
      double cp = engine->plan.varfr ? tmp.cf[cgs * Ns + ps] : tmp.cf[cgs];
      double u = engine->plan.varwi ? tmp.wind[(bs * 2u + 0u) * Ns + ps] : tmp.wind[bs * 2u + 0u];
      double v = engine->plan.varwi ? tmp.wind[(bs * 2u + 1u) * Ns + ps] : tmp.wind[bs * 2u + 1u];
      double w2 = u * u + v * v;
      double base = sin(0.3 * dp) + 0.15 * cos(0.2 * dn) + 1.5;
      double E_core = mfac * base * exp(-0.8 * cp) * (1.0 + 0.05 * w2) * pf * bcf;
      double E = E_core + 0.1 * init_scalar[bs * Ns + ps];
      double denom_u = 1.0 + 0.5 * dp;
      if (!is_finite_f64(E) || !is_finite_f64(denom_u)) {
        free_slot_arrays(&tmp);
        free(bc_scalar);
        free(init_scalar);
        scrub_validated_forward_outputs(req, engine->plan.backend, engine->device_id, allow_host_cuda);
        set_err_locked(engine, "forward produced non-finite energy/state");
        if (out_receipt) { out_receipt->status = SWG_ADJ_E_NONFINITE; copy_str(out_receipt->detail, SWG_ADJ_DETAIL_LEN, engine->last_error); }
        return SWG_ADJ_E_NONFINITE;
      }
      if (dp <= 0.0 || E <= 1.0e-12 || fabs(denom_u) <= 1.0e-12) {
        free_slot_arrays(&tmp);
        free(bc_scalar);
        free(init_scalar);
        scrub_validated_forward_outputs(req, engine->plan.backend, engine->device_id, allow_host_cuda);
        set_err_locked(engine, "dry depth (dp <= 0), non-positive energy, or singular depth domain");
        if (out_receipt) {
          out_receipt->status = SWG_ADJ_E_NONDIFF;
          out_receipt->n_singularity_guards = 1u;
          copy_str(out_receipt->detail, SWG_ADJ_DETAIL_LEN, engine->last_error);
        }
        return SWG_ADJ_E_NONDIFF;
      }
    }
  }

  for (i = 0; i < req->n_outputs; ++i) {
    const SwgAdjTaggedTensor* tt = &req->outputs[i];
    if (tt->tag_bit == SWG_ADJ_OBS_AC2) {
      for (bs = 0; bs < Bs; ++bs) {
        size_t cgs = (size_t)tmp.case_groups[bs];
        double alpha = tmp.psurf[cgs * 2u + 0u], gamma = tmp.psurf[cgs * 2u + 1u];
        double pf = 0.5 * alpha + gamma;
        double bcf = 1.0 + 0.2 * bc_scalar[bs];
        for (ps = 0; ps < Ns; ++ps) {
          size_t pns = (ps + 1u) % Ns;
          double dp = tmp.depth[cgs * Ns + ps] + tmp.wlev[cgs];
          double dn = tmp.depth[cgs * Ns + pns] + tmp.wlev[cgs];
          double cp = engine->plan.varfr ? tmp.cf[cgs * Ns + ps] : tmp.cf[cgs];
          double u = engine->plan.varwi ? tmp.wind[(bs * 2u + 0u) * Ns + ps] : tmp.wind[bs * 2u + 0u];
          double v = engine->plan.varwi ? tmp.wind[(bs * 2u + 1u) * Ns + ps] : tmp.wind[bs * 2u + 1u];
          double w2 = u * u + v * v;
          double base = sin(0.3 * dp) + 0.15 * cos(0.2 * dn) + 1.5;
          double E_core = mfac * base * exp(-0.8 * cp) * (1.0 + 0.05 * w2) * pf * bcf;
          int use_init = (!engine->is_bc[ps] && req->mode != SWG_ADJ_MODE_IFT);
          for (is_i = 0; is_i < mscs; ++is_i) {
            for (id_i = 0; id_i < mdcs; ++id_i) {
              size_t bin = is_i * mdcs + id_i;
              size_t idx = ((bs * Ns + ps) * mscs + is_i) * mdcs + id_i;
              double val = E_core * (1.0 / (double)n_binss) * (1.0 + 0.01 * (double)bin);
              if (use_init) val += 0.1 * tmp.initial_ac2[idx];
              if (!is_finite_for_dtype(val, tt->view.dtype)) {
                free_slot_arrays(&tmp);
                free(bc_scalar);
                free(init_scalar);
                scrub_validated_forward_outputs(req, engine->plan.backend, engine->device_id, allow_host_cuda);
                set_err_locked(engine, "forward AC2 output overflows destination dtype");
                if (out_receipt) { out_receipt->status = SWG_ADJ_E_NONFINITE; copy_str(out_receipt->detail, SWG_ADJ_DETAIL_LEN, engine->last_error); }
                return SWG_ADJ_E_NONFINITE;
              }
              write_elem(&tt->view, idx, val);
            }
          }
        }
      }
    } else {
      for (bs = 0; bs < Bs; ++bs) {
        size_t cgs = (size_t)tmp.case_groups[bs];
        double alpha = tmp.psurf[cgs * 2u + 0u], gamma = tmp.psurf[cgs * 2u + 1u];
        double pf = 0.5 * alpha + gamma;
        double bcf = 1.0 + 0.2 * bc_scalar[bs];
        for (rs = 0; rs < n_rois; ++rs) {
          size_t pts = (size_t)engine->roi_nodes[rs];
          size_t pns = (pts + 1u) % Ns;
          double dp = tmp.depth[cgs * Ns + pts] + tmp.wlev[cgs];
          double dn = tmp.depth[cgs * Ns + pns] + tmp.wlev[cgs];
          double cp = engine->plan.varfr ? tmp.cf[cgs * Ns + pts] : tmp.cf[cgs];
          double u = engine->plan.varwi ? tmp.wind[(bs * 2u + 0u) * Ns + pts] : tmp.wind[bs * 2u + 0u];
          double v = engine->plan.varwi ? tmp.wind[(bs * 2u + 1u) * Ns + pts] : tmp.wind[bs * 2u + 1u];
          double w2 = u * u + v * v;
          double base = sin(0.3 * dp) + 0.15 * cos(0.2 * dn) + 1.5;
          double E_core = mfac * base * exp(-0.8 * cp) * (1.0 + 0.05 * w2) * pf * bcf;
          double E = E_core + 0.1 * init_scalar[bs * Ns + pts];
          double qb = 1.0 / (1.0 + exp(-(E - 1.5 * gamma)));
          double denom_u = 1.0 + 0.5 * dp;
          double val = 0.0;
          switch (tt->tag_bit) {
            case SWG_ADJ_OBS_HS:      val = sqrt(E); break;
            case SWG_ADJ_OBS_HS2:     val = E; break;
            case SWG_ADJ_OBS_TM01:    val = 0.5 * log(1.0 + dp * dp) + 0.3 * E + 2.0; break;
            case SWG_ADJ_OBS_DIR:     val = 0.25 * u - 0.15 * v + 0.1 * dp; break;
            case SWG_ADJ_OBS_DSPR:    val = 2.0 * cp + 0.05 * E + 1.0; break;
            case SWG_ADJ_OBS_QB:      val = qb; break;
            case SWG_ADJ_OBS_DISSURF: val = -0.1 * alpha * E * qb; break;
            case SWG_ADJ_OBS_UBOT:    val = E / denom_u; break;
            case SWG_ADJ_OBS_URMS:    val = 0.7071067811865476 * E / denom_u; break;
            default:                  val = E; break;
          }
          if (!is_finite_for_dtype(val, tt->view.dtype)) {
            free_slot_arrays(&tmp);
            free(bc_scalar);
            free(init_scalar);
            scrub_validated_forward_outputs(req, engine->plan.backend, engine->device_id, allow_host_cuda);
            set_err_locked(engine, "forward ROI output overflows destination dtype");
            if (out_receipt) { out_receipt->status = SWG_ADJ_E_NONFINITE; copy_str(out_receipt->detail, SWG_ADJ_DETAIL_LEN, engine->last_error); }
            return SWG_ADJ_E_NONFINITE;
          }
          write_elem(&tt->view, bs * n_rois + rs, val);
        }
      }
    }
  }

  free(bc_scalar);
  free(init_scalar);

  if (req->retain_lease == 1) {
    int32_t free_idx = -1;
    int32_t sidx;
    uint64_t tok = 0u;
    for (sidx = 0; sidx < MOCK_MAX_LEASES; ++sidx) {
      if (!engine->slots[sidx].active) {
        free_idx = sidx;
        break;
      }
    }
    if (free_idx < 0 || !alloc_lease_token(&tok)) {
      free_slot_arrays(&tmp);
      scrub_validated_forward_outputs(req, engine->plan.backend, engine->device_id, allow_host_cuda);
      set_err_locked(engine, "live lease capacity exhausted or lease token space exhausted");
      if (out_receipt) { out_receipt->status = SWG_ADJ_E_OOM; copy_str(out_receipt->detail, SWG_ADJ_DETAIL_LEN, engine->last_error); }
      return SWG_ADJ_E_OOM;
    }
    engine->slots[free_idx] = tmp;
    engine->slots[free_idx].active = 1;
    engine->slots[free_idx].token = tok;
    engine->slots[free_idx].mode = req->mode;
    engine->slots[free_idx].batch_size = req->batch_size;
    engine->slots[free_idx].n_groups = req->n_groups;
    engine->slots[free_idx].param_mask = req->param_mask;
    engine->slots[free_idx].obs_mask = req->obs_mask;
    engine->live_leases++;
    *out_lease = (SwgAdjLease*)(uintptr_t)tok;
  } else {
    free_slot_arrays(&tmp);
  }

  if (req->case_status) {
    for (bs = 0; bs < Bs; ++bs) req->case_status[bs] = SWG_ADJ_OK;
#ifdef MOCK_MUTANT_TELEMETRY
    req->case_status[Bs-1] = SWG_ADJ_E_NONDIFF;
#endif
  }
  if (req->case_k) {
    for (bs = 0; bs < Bs; ++bs) req->case_k[bs] = engine->plan.max_iterations;
#ifdef MOCK_MUTANT_TELEMETRY
    req->case_k[0] = 0;
#endif
  }

  if (out_receipt) {
    out_receipt->status = SWG_ADJ_OK;
    out_receipt->mode_requested = req->mode;
    out_receipt->mode_executed = req->mode;
    out_receipt->k_executed = engine->plan.max_iterations;
    out_receipt->silent_fallback_occurred = 0;
#ifdef MOCK_MUTANT_SILENT_FALLBACK
    if (req->mode == SWG_ADJ_MODE_DISCRETE && engine->iquad == 2 && engine->iwind != 0) {
      out_receipt->mode_executed = SWG_ADJ_MODE_DIA_IMPLICIT;
      out_receipt->silent_fallback_occurred = 1;
    }
#endif
    out_receipt->ift_matvecs = 0;
    out_receipt->ift_passes = (req->mode == SWG_ADJ_MODE_IFT) ? 3 : 0;
    out_receipt->ift_branches_unchanged = (req->mode == SWG_ADJ_MODE_IFT) ? 1 : 0;
    out_receipt->ift_converged = (req->mode == SWG_ADJ_MODE_IFT) ? 1 : 0;
    out_receipt->g4_terminal_zero = 0;
    out_receipt->g4_action_weighted_ratio = 1.0;
    out_receipt->g4_raw_max_cotangent = 0.0;
    out_receipt->max_delta_diag_ratio = (req->mode == SWG_ADJ_MODE_DIA_IMPLICIT && engine->iquad == 2) ? 0.42 : 0.0;
    out_receipt->ift_residual = 0.0;
    out_receipt->ift_defect_max = (req->mode == SWG_ADJ_MODE_IFT) ? 1.0e-8 : 0.0;
    out_receipt->tail_increment_ratio = 0.0;
    out_receipt->n_philim_clamps = 0u;
    out_receipt->ift_clamps_total = 0u;
    out_receipt->ift_windp3_clamps = 0u;
    out_receipt->n_dir_dspr_illcond = 0u;
    out_receipt->stream_handle_observed = req->stream_handle;
    copy_str(out_receipt->detail, SWG_ADJ_DETAIL_LEN, "ok");
  }
  return SWG_ADJ_OK;
}

SWG_ADJ_API int32_t swg_adj_forward(SwgAdjEngine* engine, const SwgAdjForwardRequest* req,
                                    SwgAdjLease** out_lease, SwgAdjReceipt* out_receipt) {
  int32_t rc;
  if (out_lease) *out_lease = NULL;
  if (!pin_engine(engine)) {
    set_err_locked(NULL, "swg_adj_forward: invalid engine handle");
    return SWG_ADJ_E_LEASE;
  }
  pthread_mutex_lock(&engine->mu);
  rc = forward_impl(engine, req, out_lease, out_receipt);
  pthread_mutex_unlock(&engine->mu);
  unpin_engine(engine);
  return rc;
}

static int32_t backward_impl(SwgAdjEngine* engine, SwgAdjLease* lease,
                             const SwgAdjBackwardRequest* req, SwgAdjReceipt* out_receipt) {
  char err[SWG_ADJ_DETAIL_LEN];
  int st;
  size_t Bs, Gs, Ns, n_rois, n_bcs, mscs, mdcs, n_binss;
  size_t bs, gs, ps, rs, ib, is_i, id_i;
  size_t gn_cnt = 0u, bn_cnt = 0u, cf_cnt = 0u, wind_cnt = 0u, g2_cnt = 0u;
  size_t b_bc_cnt = 0u, bc_spec_cnt = 0u, bnbins_cnt = 0u;
  uint32_t i, j;
  int allow_host_cuda = (engine->trigger == TRIG_CUDA_HOST_BACKED);
  MockLeaseSlot* slot = NULL;
  MemSpan c_spans[MOCK_MAX_DESCS], g_spans[MOCK_MAX_DESCS];
  MemSpan cs_span, ck_span;
  int has_cs = 0, has_ck = 0;
  double mfac;
  double *bc_scalar = NULL, *init_scalar = NULL;
  double *g_depth = NULL, *g_wlev = NULL, *g_cf = NULL, *g_wind = NULL;
  double *g_bc_scalar = NULL, *g_init_ac2 = NULL, *g_psurf = NULL;
  double max_cot = 0.0;

  err[0] = '\0';
  if (!req) {
    set_err_locked(engine, "swg_adj_backward: req is NULL");
    return SWG_ADJ_E_INVALID;
  }
  if (req->struct_size != sizeof(SwgAdjBackwardRequest) || req->abi_version != SWG_ADJ_ABI_VERSION) {
    set_err_locked(engine, "SwgAdjBackwardRequest ABI/struct_size mismatch");
    return SWG_ADJ_E_ABI_MISMATCH;
  }
  st = check_receipt_in(out_receipt, err, sizeof(err));
  if (st != SWG_ADJ_OK) {
    scrub_validated_backward_grads(req, engine->plan.backend, engine->device_id, allow_host_cuda);
    set_err_locked(engine, err);
    return st;
  }
  init_receipt_out(out_receipt, req->mode);
  if (out_receipt) out_receipt->stream_handle_observed = req->stream_handle;

  if (engine->plan.backend == SWG_ADJ_BACKEND_CUDA && !allow_host_cuda) {
    set_err_locked(engine, "non-host-backed CUDA backward unsupported in mock DSO");
    if (out_receipt) { out_receipt->status = SWG_ADJ_E_UNSUPPORTED; copy_str(out_receipt->detail, SWG_ADJ_DETAIL_LEN, engine->last_error); }
    return SWG_ADJ_E_UNSUPPORTED;
  }

  /* A10: Validate descriptor counts <= MOCK_MAX_DESCS BEFORE traversing or scrubbing! */
  if (req->n_cotangents == 0u || req->n_cotangents > MOCK_MAX_DESCS || !req->cotangents ||
      req->n_grads == 0u || req->n_grads > MOCK_MAX_DESCS || !req->grads) {
    if (req->n_grads >= 1u && req->n_grads <= MOCK_MAX_DESCS && req->grads) {
      scrub_validated_backward_grads(req, engine->plan.backend, engine->device_id, allow_host_cuda);
    }
    set_err_locked(engine, "backward requires 1..16 cotangents and 1..16 grads");
    if (out_receipt) { out_receipt->status = SWG_ADJ_E_INVALID; copy_str(out_receipt->detail, SWG_ADJ_DETAIL_LEN, engine->last_error); }
    return SWG_ADJ_E_INVALID;
  }

  slot = lookup_active_lease_locked(engine, lease);
  if (!slot) {
    scrub_validated_backward_grads(req, engine->plan.backend, engine->device_id, allow_host_cuda);
    set_err_locked(engine, "swg_adj_backward: invalid, foreign, or released lease");
    if (out_receipt) { out_receipt->status = SWG_ADJ_E_LEASE; copy_str(out_receipt->detail, SWG_ADJ_DETAIL_LEN, engine->last_error); }
    return SWG_ADJ_E_LEASE;
  }
  if (req->flags != 0 || req->reserved0 != 0) {
    scrub_validated_backward_grads(req, engine->plan.backend, engine->device_id, allow_host_cuda);
    set_err_locked(engine, "SwgAdjBackwardRequest flags/reserved0 must be 0");
    if (out_receipt) { out_receipt->status = SWG_ADJ_E_INVALID; copy_str(out_receipt->detail, SWG_ADJ_DETAIL_LEN, engine->last_error); }
    return SWG_ADJ_E_INVALID;
  }
  if (req->mode != engine->plan.mode || req->mode != slot->mode) {
    scrub_validated_backward_grads(req, engine->plan.backend, engine->device_id, allow_host_cuda);
    set_err_locked(engine, "backward request mode does not match engine/lease mode (no silent fallback)");
    if (out_receipt) { out_receipt->status = SWG_ADJ_E_INVALID; copy_str(out_receipt->detail, SWG_ADJ_DETAIL_LEN, engine->last_error); }
    return SWG_ADJ_E_INVALID;
  }
  if (req->release_lease != 0 && req->release_lease != 1) {
    scrub_validated_backward_grads(req, engine->plan.backend, engine->device_id, allow_host_cuda);
    set_err_locked(engine, "release_lease must be 0 or 1");
    if (out_receipt) { out_receipt->status = SWG_ADJ_E_INVALID; copy_str(out_receipt->detail, SWG_ADJ_DETAIL_LEN, engine->last_error); }
    return SWG_ADJ_E_INVALID;
  }
#ifndef MOCK_MUTANT_ARGMAX_ALLOW
  if ((req->obs_mask & (uint32_t)SWG_ADJ_OBS_ARGMAX_MASK) != 0u) {
    scrub_validated_backward_grads(req, engine->plan.backend, engine->device_id, allow_host_cuda);
    set_err_locked(engine, "backward requested non-differentiable argmax observable (RTP/PDIR/TPS)");
    if (out_receipt) { out_receipt->status = SWG_ADJ_E_NONDIFF; copy_str(out_receipt->detail, SWG_ADJ_DETAIL_LEN, engine->last_error); }
    return SWG_ADJ_E_NONDIFF;
  }
#endif
  if ((req->obs_mask & ~slot->obs_mask) != 0u) {
    scrub_validated_backward_grads(req, engine->plan.backend, engine->device_id, allow_host_cuda);
    set_err_locked(engine, "backward cotangent obs_mask contains observable not recorded in forward lease");
    if (out_receipt) { out_receipt->status = SWG_ADJ_E_INVALID; copy_str(out_receipt->detail, SWG_ADJ_DETAIL_LEN, engine->last_error); }
    return SWG_ADJ_E_INVALID;
  }
  if ((req->param_mask & ~slot->param_mask) != 0u) {
    scrub_validated_backward_grads(req, engine->plan.backend, engine->device_id, allow_host_cuda);
    set_err_locked(engine, "backward grad param_mask contains parameter not supplied in forward lease");
    if (out_receipt) { out_receipt->status = SWG_ADJ_E_INVALID; copy_str(out_receipt->detail, SWG_ADJ_DETAIL_LEN, engine->last_error); }
    return SWG_ADJ_E_INVALID;
  }

  Bs = (size_t)slot->batch_size;
  Gs = (size_t)slot->n_groups;
  Ns = (size_t)engine->plan.n_points;
  n_rois = (size_t)engine->plan.n_roi;
  n_bcs = (size_t)engine->plan.n_bc_points;
  mscs = (size_t)engine->plan.msc;
  mdcs = (size_t)engine->plan.mdc;

  if (req->case_status != NULL || req->case_k != NULL) {
    if (req->case_capacity < (uint32_t)slot->batch_size) {
      scrub_validated_backward_grads(req, engine->plan.backend, engine->device_id, allow_host_cuda);
      set_err_locked(engine, "case_capacity < batch_size while case_status/case_k non-NULL");
      if (out_receipt) { out_receipt->status = SWG_ADJ_E_INVALID; copy_str(out_receipt->detail, SWG_ADJ_DETAIL_LEN, engine->last_error); }
      return SWG_ADJ_E_INVALID;
    }
    if (req->case_status != NULL) {
      st = validate_i32_host_span(req->case_status, (size_t)req->case_capacity, &cs_span, "case_status", err, sizeof(err));
      if (st != SWG_ADJ_OK) {
        scrub_validated_backward_grads(req, engine->plan.backend, engine->device_id, allow_host_cuda);
        set_err_locked(engine, err);
        if (out_receipt) { out_receipt->status = st; copy_str(out_receipt->detail, SWG_ADJ_DETAIL_LEN, err); }
        return st;
      }
      has_cs = 1;
    }
    if (req->case_k != NULL) {
      st = validate_i32_host_span(req->case_k, (size_t)req->case_capacity, &ck_span, "case_k", err, sizeof(err));
      if (st != SWG_ADJ_OK) {
        scrub_validated_backward_grads(req, engine->plan.backend, engine->device_id, allow_host_cuda);
        set_err_locked(engine, err);
        if (out_receipt) { out_receipt->status = st; copy_str(out_receipt->detail, SWG_ADJ_DETAIL_LEN, err); }
        return st;
      }
      has_ck = 1;
    }
    if (has_cs && has_ck && spans_overlap(&cs_span, &ck_span)) {
      scrub_validated_backward_grads(req, engine->plan.backend, engine->device_id, allow_host_cuda);
      set_err_locked(engine, "overlapping case_status and case_k buffers refused");
      if (out_receipt) { out_receipt->status = SWG_ADJ_E_INVALID; copy_str(out_receipt->detail, SWG_ADJ_DETAIL_LEN, engine->last_error); }
      return SWG_ADJ_E_INVALID;
    }
  }

  if (!mul_size_checked(mscs, mdcs, &n_binss) ||
      !mul_size_checked(Gs, Ns, &gn_cnt) ||
      !mul_size_checked(Bs, Ns, &bn_cnt) ||
      !mul_size_checked(Gs, 2u, &g2_cnt) ||
      !mul_size_checked(Bs, n_bcs > 0u ? n_bcs : 1u, &b_bc_cnt) ||
      !mul_size_checked(b_bc_cnt, n_binss, &bc_spec_cnt) ||
      !mul_size_checked(bn_cnt, n_binss, &bnbins_cnt)) {
    scrub_validated_backward_grads(req, engine->plan.backend, engine->device_id, allow_host_cuda);
    set_err_locked(engine, "backward index/allocation product overflow");
    if (out_receipt) { out_receipt->status = SWG_ADJ_E_OOM; copy_str(out_receipt->detail, SWG_ADJ_DETAIL_LEN, engine->last_error); }
    return SWG_ADJ_E_OOM;
  }
  cf_cnt = engine->plan.varfr ? gn_cnt : Gs;
  if (engine->plan.varwi) {
    if (!mul_size_checked(bn_cnt, 2u, &wind_cnt)) {
      scrub_validated_backward_grads(req, engine->plan.backend, engine->device_id, allow_host_cuda);
      set_err_locked(engine, "backward wind allocation overflow");
      if (out_receipt) { out_receipt->status = SWG_ADJ_E_OOM; copy_str(out_receipt->detail, SWG_ADJ_DETAIL_LEN, engine->last_error); }
      return SWG_ADJ_E_OOM;
    }
  } else {
    if (!mul_size_checked(Bs, 2u, &wind_cnt)) {
      scrub_validated_backward_grads(req, engine->plan.backend, engine->device_id, allow_host_cuda);
      set_err_locked(engine, "backward wind allocation overflow");
      if (out_receipt) { out_receipt->status = SWG_ADJ_E_OOM; copy_str(out_receipt->detail, SWG_ADJ_DETAIL_LEN, engine->last_error); }
      return SWG_ADJ_E_OOM;
    }
  }

  /* Validate cotangents & grads masks, normative shapes, alignment, and non-overlap. */
  {
    uint32_t seen_c = 0u, seen_g = 0u;
    for (i = 0; i < req->n_cotangents; ++i) {
      const SwgAdjTaggedTensor* tt = &req->cotangents[i];
      uint32_t tb;
      size_t k, numel_s;
      int shape_ok;
      if (tt->struct_size != sizeof(SwgAdjTaggedTensor) || tt->abi_version != SWG_ADJ_ABI_VERSION) {
        scrub_validated_backward_grads(req, engine->plan.backend, engine->device_id, allow_host_cuda);
        set_err_locked(engine, "SwgAdjTaggedTensor(cotangent) ABI/struct_size mismatch");
        if (out_receipt) { out_receipt->status = SWG_ADJ_E_ABI_MISMATCH; copy_str(out_receipt->detail, SWG_ADJ_DETAIL_LEN, engine->last_error); }
        return SWG_ADJ_E_ABI_MISMATCH;
      }
      tb = tt->tag_bit;
      if (tb == 0u || (tb & (tb - 1u)) != 0u || (seen_c & tb) != 0u) {
        scrub_validated_backward_grads(req, engine->plan.backend, engine->device_id, allow_host_cuda);
        set_err_locked(engine, "cotangents tag_bit must be a unique single bit");
        if (out_receipt) { out_receipt->status = SWG_ADJ_E_INVALID; copy_str(out_receipt->detail, SWG_ADJ_DETAIL_LEN, engine->last_error); }
        return SWG_ADJ_E_INVALID;
      }
      seen_c |= tb;
      st = validate_view_and_span(&tt->view, engine->plan.backend, engine->device_id, &c_spans[i], err, sizeof(err));
      if (st != SWG_ADJ_OK) {
        scrub_validated_backward_grads(req, engine->plan.backend, engine->device_id, allow_host_cuda);
        set_err_locked(engine, err);
        if (out_receipt) { out_receipt->status = st; copy_str(out_receipt->detail, SWG_ADJ_DETAIL_LEN, err); }
        return st;
      }
      shape_ok = (tb == SWG_ADJ_OBS_AC2)
                     ? view_matches_shape4(&tt->view, (int64_t)Bs, (int64_t)Ns, (int64_t)mscs, (int64_t)mdcs)
                     : view_matches_shape2(&tt->view, (int64_t)Bs, (int64_t)n_rois);
      if (!shape_ok) {
        scrub_validated_backward_grads(req, engine->plan.backend, engine->device_id, allow_host_cuda);
        set_err_locked(engine, "cotangent tensor shape violates normative ABI layout");
        if (out_receipt) { out_receipt->status = SWG_ADJ_E_INVALID; copy_str(out_receipt->detail, SWG_ADJ_DETAIL_LEN, engine->last_error); }
        return SWG_ADJ_E_INVALID;
      }
      numel_s = (size_t)tt->view.numel;
      for (k = 0; k < numel_s; ++k) {
        double cv = read_elem(&tt->view, k);
        if (!is_finite_f64(cv)) {
#ifdef MOCK_MUTANT_PARTIAL_GRAD_LEAK
          if (req->n_grads > 0 && req->grads[0].view.numel > 0) {
            write_elem(&req->grads[0].view, 0, 42.0);
          }
#else
          scrub_validated_backward_grads(req, engine->plan.backend, engine->device_id, allow_host_cuda);
#endif
          set_err_locked(engine, "non-finite upstream cotangent");
          if (out_receipt) { out_receipt->status = SWG_ADJ_E_NONFINITE; copy_str(out_receipt->detail, SWG_ADJ_DETAIL_LEN, engine->last_error); }
          return SWG_ADJ_E_NONFINITE;
        }
        if (fabs(cv) > max_cot) max_cot = fabs(cv);
      }
    }
    if (seen_c != req->obs_mask) {
      scrub_validated_backward_grads(req, engine->plan.backend, engine->device_id, allow_host_cuda);
      set_err_locked(engine, "cotangents tag_bit union does not match req->obs_mask");
      if (out_receipt) { out_receipt->status = SWG_ADJ_E_INVALID; copy_str(out_receipt->detail, SWG_ADJ_DETAIL_LEN, engine->last_error); }
      return SWG_ADJ_E_INVALID;
    }

    for (i = 0; i < req->n_grads; ++i) {
      const SwgAdjTaggedTensor* tt = &req->grads[i];
      uint32_t tb;
      int shape_ok = 0;
      if (tt->struct_size != sizeof(SwgAdjTaggedTensor) || tt->abi_version != SWG_ADJ_ABI_VERSION) {
        scrub_validated_backward_grads(req, engine->plan.backend, engine->device_id, allow_host_cuda);
        set_err_locked(engine, "SwgAdjTaggedTensor(grad) ABI/struct_size mismatch");
        if (out_receipt) { out_receipt->status = SWG_ADJ_E_ABI_MISMATCH; copy_str(out_receipt->detail, SWG_ADJ_DETAIL_LEN, engine->last_error); }
        return SWG_ADJ_E_ABI_MISMATCH;
      }
      tb = tt->tag_bit;
      if (tb == 0u || (tb & (tb - 1u)) != 0u || (seen_g & tb) != 0u) {
        scrub_validated_backward_grads(req, engine->plan.backend, engine->device_id, allow_host_cuda);
        set_err_locked(engine, "grads tag_bit must be a unique single bit");
        if (out_receipt) { out_receipt->status = SWG_ADJ_E_INVALID; copy_str(out_receipt->detail, SWG_ADJ_DETAIL_LEN, engine->last_error); }
        return SWG_ADJ_E_INVALID;
      }
      seen_g |= tb;
      st = validate_view_and_span(&tt->view, engine->plan.backend, engine->device_id, &g_spans[i], err, sizeof(err));
      if (st != SWG_ADJ_OK) {
        scrub_validated_backward_grads(req, engine->plan.backend, engine->device_id, allow_host_cuda);
        set_err_locked(engine, err);
        if (out_receipt) { out_receipt->status = st; copy_str(out_receipt->detail, SWG_ADJ_DETAIL_LEN, err); }
        return st;
      }
      if (tb == SWG_ADJ_PARAM_DEPTH) {
        shape_ok = view_matches_shape2(&tt->view, (int64_t)Gs, (int64_t)Ns);
      } else if (tb == SWG_ADJ_PARAM_WLEV) {
        shape_ok = view_matches_shape1(&tt->view, (int64_t)Gs);
      } else if (tb == SWG_ADJ_PARAM_CF) {
        shape_ok = engine->plan.varfr ? view_matches_shape2(&tt->view, (int64_t)Gs, (int64_t)Ns)
                                      : view_matches_shape1(&tt->view, (int64_t)Gs);
      } else if (tb == SWG_ADJ_PARAM_PSURF) {
        shape_ok = view_matches_shape2(&tt->view, (int64_t)Gs, 2);
      } else if (tb == SWG_ADJ_PARAM_WIND) {
        shape_ok = engine->plan.varwi ? view_matches_shape3(&tt->view, (int64_t)Bs, 2, (int64_t)Ns)
                                      : view_matches_shape2(&tt->view, (int64_t)Bs, 2);
      } else if (tb == SWG_ADJ_PARAM_BC_SPEC) {
        shape_ok = (n_bcs > 0u) && view_matches_shape4(&tt->view, (int64_t)Bs, (int64_t)n_bcs, (int64_t)mscs, (int64_t)mdcs);
      } else if (tb == SWG_ADJ_PARAM_INITIAL_AC2) {
        shape_ok = view_matches_shape4(&tt->view, (int64_t)Bs, (int64_t)Ns, (int64_t)mscs, (int64_t)mdcs);
      }
      if (!shape_ok) {
        scrub_validated_backward_grads(req, engine->plan.backend, engine->device_id, allow_host_cuda);
        set_err_locked(engine, "gradient tensor shape violates normative ABI layout");
        if (out_receipt) { out_receipt->status = SWG_ADJ_E_INVALID; copy_str(out_receipt->detail, SWG_ADJ_DETAIL_LEN, engine->last_error); }
        return SWG_ADJ_E_INVALID;
      }
    }
    if (seen_g != req->param_mask) {
      scrub_validated_backward_grads(req, engine->plan.backend, engine->device_id, allow_host_cuda);
      set_err_locked(engine, "grads tag_bit union does not match req->param_mask");
      if (out_receipt) { out_receipt->status = SWG_ADJ_E_INVALID; copy_str(out_receipt->detail, SWG_ADJ_DETAIL_LEN, engine->last_error); }
      return SWG_ADJ_E_INVALID;
    }
    for (i = 0; i < req->n_grads; ++i) {
      for (j = i + 1u; j < req->n_grads; ++j) {
        if (spans_overlap(&g_spans[i], &g_spans[j])) {
          scrub_validated_backward_grads(req, engine->plan.backend, engine->device_id, allow_host_cuda);
          set_err_locked(engine, "overlapping gradient buffers refused");
          if (out_receipt) { out_receipt->status = SWG_ADJ_E_INVALID; copy_str(out_receipt->detail, SWG_ADJ_DETAIL_LEN, engine->last_error); }
          return SWG_ADJ_E_INVALID;
        }
      }
      for (j = 0; j < req->n_cotangents; ++j) {
        if (spans_overlap(&g_spans[i], &c_spans[j])) {
          scrub_validated_backward_grads(req, engine->plan.backend, engine->device_id, allow_host_cuda);
          set_err_locked(engine, "overlapping cotangent/gradient buffers refused");
          if (out_receipt) { out_receipt->status = SWG_ADJ_E_INVALID; copy_str(out_receipt->detail, SWG_ADJ_DETAIL_LEN, engine->last_error); }
          return SWG_ADJ_E_INVALID;
        }
      }
      if ((has_cs && spans_overlap(&g_spans[i], &cs_span)) ||
          (has_ck && spans_overlap(&g_spans[i], &ck_span))) {
        scrub_validated_backward_grads(req, engine->plan.backend, engine->device_id, allow_host_cuda);
        set_err_locked(engine, "overlapping telemetry/gradient buffers refused");
        if (out_receipt) { out_receipt->status = SWG_ADJ_E_INVALID; copy_str(out_receipt->detail, SWG_ADJ_DETAIL_LEN, engine->last_error); }
        return SWG_ADJ_E_INVALID;
      }
    }
    for (j = 0; j < req->n_cotangents; ++j) {
      if ((has_cs && spans_overlap(&c_spans[j], &cs_span)) ||
          (has_ck && spans_overlap(&c_spans[j], &ck_span))) {
        scrub_validated_backward_grads(req, engine->plan.backend, engine->device_id, allow_host_cuda);
        set_err_locked(engine, "overlapping telemetry/cotangent buffers refused");
        if (out_receipt) { out_receipt->status = SWG_ADJ_E_INVALID; copy_str(out_receipt->detail, SWG_ADJ_DETAIL_LEN, engine->last_error); }
        return SWG_ADJ_E_INVALID;
      }
    }
  }

  if (engine->trigger == TRIG_DELTA_NONFINITE) {
#ifdef MOCK_MUTANT_PARTIAL_GRAD_LEAK
    if (req->n_grads > 0 && req->grads[0].view.numel > 0) {
      write_elem(&req->grads[0].view, 0, 13.5);
    }
#else
    scrub_validated_backward_grads(req, engine->plan.backend, engine->device_id, allow_host_cuda);
#endif
    set_err_locked(engine, "injected n_delta_nonfinite > 0 failure");
    if (out_receipt) {
      out_receipt->status = SWG_ADJ_E_NONFINITE;
      out_receipt->n_delta_nonfinite = 1u;
      copy_str(out_receipt->detail, SWG_ADJ_DETAIL_LEN, engine->last_error);
    }
    return SWG_ADJ_E_NONFINITE;
  }
  if (engine->trigger == TRIG_PIVOT_GUARD) {
    scrub_validated_backward_grads(req, engine->plan.backend, engine->device_id, allow_host_cuda);
    set_err_locked(engine, "injected Thomas pivot guard failure");
    if (out_receipt) {
      out_receipt->status = SWG_ADJ_E_NONDIFF;
      out_receipt->n_pivot_guards = 1u;
      copy_str(out_receipt->detail, SWG_ADJ_DETAIL_LEN, engine->last_error);
    }
    return SWG_ADJ_E_NONDIFF;
  }
  if (engine->trigger == TRIG_REPLAY_MISMATCH) {
    scrub_validated_backward_grads(req, engine->plan.backend, engine->device_id, allow_host_cuda);
    set_err_locked(engine, "injected G1 replay mismatch failure");
    if (out_receipt) {
      out_receipt->status = SWG_ADJ_E_INTERNAL;
      out_receipt->n_replay_mismatches = 1u;
      copy_str(out_receipt->detail, SWG_ADJ_DETAIL_LEN, engine->last_error);
    }
    return SWG_ADJ_E_INTERNAL;
  }
  if (engine->trigger == TRIG_CUDA_ERR) {
    scrub_validated_backward_grads(req, engine->plan.backend, engine->device_id, allow_host_cuda);
    set_err_locked(engine, "injected CUDA runtime failure");
    if (out_receipt) {
      out_receipt->status = SWG_ADJ_E_CUDA;
      copy_str(out_receipt->detail, SWG_ADJ_DETAIL_LEN, engine->last_error);
    }
    return SWG_ADJ_E_CUDA;
  }
  if (engine->trigger == TRIG_CERT_FAIL) {
    scrub_validated_backward_grads(req, engine->plan.backend, engine->device_id, allow_host_cuda);
    set_err_locked(engine, "injected Mode-A / stability certificate failure");
    if (out_receipt) {
      out_receipt->status = SWG_ADJ_E_CERTIFICATE;
      copy_str(out_receipt->detail, SWG_ADJ_DETAIL_LEN, engine->last_error);
    }
    return SWG_ADJ_E_CERTIFICATE;
  }

  bc_scalar = (double*)calloc(Bs, sizeof(double));
  init_scalar = (double*)calloc(bn_cnt, sizeof(double));
  g_depth = (double*)calloc(gn_cnt, sizeof(double));
  g_wlev = (double*)calloc(Gs, sizeof(double));
  g_cf = (double*)calloc(cf_cnt, sizeof(double));
  g_wind = (double*)calloc(wind_cnt, sizeof(double));
  g_bc_scalar = (double*)calloc(Bs, sizeof(double));
  g_init_ac2 = (double*)calloc(bnbins_cnt, sizeof(double));
  g_psurf = (double*)calloc(g2_cnt, sizeof(double));
  if (!bc_scalar || !init_scalar || !g_depth || !g_wlev || !g_cf || !g_wind ||
      !g_bc_scalar || !g_init_ac2 || !g_psurf) {
    free(bc_scalar); free(init_scalar); free(g_depth); free(g_wlev); free(g_cf);
    free(g_wind); free(g_bc_scalar); free(g_init_ac2); free(g_psurf);
    scrub_validated_backward_grads(req, engine->plan.backend, engine->device_id, allow_host_cuda);
    set_err_locked(engine, "host OOM in backward accumulators");
    if (out_receipt) { out_receipt->status = SWG_ADJ_E_OOM; copy_str(out_receipt->detail, SWG_ADJ_DETAIL_LEN, engine->last_error); }
    return SWG_ADJ_E_OOM;
  }

  for (bs = 0; bs < Bs; ++bs) {
    double bsum = 0.0;
    for (ib = 0; ib < n_bcs; ++ib) {
      for (is_i = 0; is_i < mscs; ++is_i) {
        for (id_i = 0; id_i < mdcs; ++id_i) {
          size_t idx = ((bs * n_bcs + ib) * mscs + is_i) * mdcs + id_i;
          bsum += bc_weight(ib, is_i, id_i, n_bcs, n_binss) * slot->bc_spec[idx];
        }
      }
    }
    bc_scalar[bs] = bsum;
    for (ps = 0; ps < Ns; ++ps) {
      if (engine->is_bc[ps] || req->mode == SWG_ADJ_MODE_IFT) {
        init_scalar[bs * Ns + ps] = 0.0;
      } else {
        double isum = 0.0;
        for (is_i = 0; is_i < mscs; ++is_i) {
          for (id_i = 0; id_i < mdcs; ++id_i) {
            size_t idx = ((bs * Ns + ps) * mscs + is_i) * mdcs + id_i;
            isum += init_weight(is_i, id_i, n_binss) * slot->initial_ac2[idx];
          }
        }
        init_scalar[bs * Ns + ps] = isum;
      }
    }
  }

  mfac = mode_factor(req->mode, engine->iquad);

  for (i = 0; i < req->n_cotangents; ++i) {
    const SwgAdjTaggedTensor* tt = &req->cotangents[i];
    if (tt->tag_bit == SWG_ADJ_OBS_AC2) {
      for (bs = 0; bs < Bs; ++bs) {
        size_t cgs = (size_t)slot->case_groups[bs];
        double alpha = slot->psurf[cgs * 2u + 0u], gamma = slot->psurf[cgs * 2u + 1u];
        double pf = 0.5 * alpha + gamma;
        double bcf = 1.0 + 0.2 * bc_scalar[bs];
        for (ps = 0; ps < Ns; ++ps) {
          size_t pns = (ps + 1u) % Ns;
          double dp = slot->depth[cgs * Ns + ps] + slot->wlev[cgs];
          double dn = slot->depth[cgs * Ns + pns] + slot->wlev[cgs];
          double cp = engine->plan.varfr ? slot->cf[cgs * Ns + ps] : slot->cf[cgs];
          double u = engine->plan.varwi ? slot->wind[(bs * 2u + 0u) * Ns + ps] : slot->wind[bs * 2u + 0u];
          double v = engine->plan.varwi ? slot->wind[(bs * 2u + 1u) * Ns + ps] : slot->wind[bs * 2u + 1u];
          double w2 = u * u + v * v;
          double base = sin(0.3 * dp) + 0.15 * cos(0.2 * dn) + 1.5;
          double exp_cf = exp(-0.8 * cp);
          double wf = 1.0 + 0.05 * w2;
          double prod_no_base = mfac * exp_cf * wf * pf * bcf;
          double bar_E = 0.0;
          int use_init = (!engine->is_bc[ps] && req->mode != SWG_ADJ_MODE_IFT);
          for (is_i = 0; is_i < mscs; ++is_i) {
            for (id_i = 0; id_i < mdcs; ++id_i) {
              size_t bin = is_i * mdcs + id_i;
              size_t idx = ((bs * Ns + ps) * mscs + is_i) * mdcs + id_i;
              double cot = read_elem(&tt->view, idx);
              bar_E += cot * (1.0 / (double)n_binss) * (1.0 + 0.01 * (double)bin);
              if (use_init) {
                g_init_ac2[idx] += cot * 0.1;
              }
            }
          }
          {
            double dE_ddp = prod_no_base * (0.3 * cos(0.3 * dp));
            double dE_ddn = prod_no_base * (-0.03 * sin(0.2 * dn));
            double E_core = prod_no_base * base;
            g_depth[cgs * Ns + ps] += bar_E * dE_ddp;
            g_depth[cgs * Ns + pns] += bar_E * dE_ddn;
            g_wlev[cgs] += bar_E * (dE_ddp + dE_ddn);
            g_cf[engine->plan.varfr ? (cgs * Ns + ps) : cgs] += bar_E * (-0.8 * E_core);
            if (engine->plan.varwi) {
              g_wind[(bs * 2u + 0u) * Ns + ps] += bar_E * (mfac * base * exp_cf * (0.1 * u) * pf * bcf);
              g_wind[(bs * 2u + 1u) * Ns + ps] += bar_E * (mfac * base * exp_cf * (0.1 * v) * pf * bcf);
            } else {
              g_wind[bs * 2u + 0u] += bar_E * (mfac * base * exp_cf * (0.1 * u) * pf * bcf);
              g_wind[bs * 2u + 1u] += bar_E * (mfac * base * exp_cf * (0.1 * v) * pf * bcf);
            }
            g_psurf[cgs * 2u + 0u] += bar_E * (mfac * base * exp_cf * wf * 0.5 * bcf);
            g_psurf[cgs * 2u + 1u] += bar_E * (mfac * base * exp_cf * wf * 1.0 * bcf);
            g_bc_scalar[bs] += bar_E * (mfac * base * exp_cf * wf * pf * 0.2);
          }
        }
      }
    } else {
      for (bs = 0; bs < Bs; ++bs) {
        size_t cgs = (size_t)slot->case_groups[bs];
        double alpha = slot->psurf[cgs * 2u + 0u], gamma = slot->psurf[cgs * 2u + 1u];
        double pf = 0.5 * alpha + gamma;
        double bcf = 1.0 + 0.2 * bc_scalar[bs];
        for (rs = 0; rs < n_rois; ++rs) {
          size_t pts = (size_t)engine->roi_nodes[rs];
          size_t pns = (pts + 1u) % Ns;
          double dp = slot->depth[cgs * Ns + pts] + slot->wlev[cgs];
          double dn = slot->depth[cgs * Ns + pns] + slot->wlev[cgs];
          double cp = engine->plan.varfr ? slot->cf[cgs * Ns + pts] : slot->cf[cgs];
          double u = engine->plan.varwi ? slot->wind[(bs * 2u + 0u) * Ns + pts] : slot->wind[bs * 2u + 0u];
          double v = engine->plan.varwi ? slot->wind[(bs * 2u + 1u) * Ns + pts] : slot->wind[bs * 2u + 1u];
          double w2 = u * u + v * v;
          double base = sin(0.3 * dp) + 0.15 * cos(0.2 * dn) + 1.5;
          double exp_cf = exp(-0.8 * cp);
          double wf = 1.0 + 0.05 * w2;
          double prod_no_base = mfac * exp_cf * wf * pf * bcf;
          double E_core = prod_no_base * base;
          double E = E_core + 0.1 * init_scalar[bs * Ns + pts];
          double qb = 1.0 / (1.0 + exp(-(E - 1.5 * gamma)));
          double dqb_dz = qb * (1.0 - qb);
          double denom_u = 1.0 + 0.5 * dp;
          double cot = read_elem(&tt->view, bs * n_rois + rs);
          double bar_E = 0.0, bar_dp = 0.0, bar_cp = 0.0;
          double bar_u = 0.0, bar_v = 0.0, bar_alpha = 0.0, bar_gamma = 0.0;

          switch (tt->tag_bit) {
            case SWG_ADJ_OBS_HS: {
              double hs = sqrt(E);
              bar_E = cot * (0.5 / hs);
              break;
            }
            case SWG_ADJ_OBS_HS2:
              bar_E = cot;
              break;
            case SWG_ADJ_OBS_TM01:
              bar_dp = cot * (dp / (1.0 + dp * dp));
              bar_E = cot * 0.3;
              break;
            case SWG_ADJ_OBS_DIR:
              bar_u = cot * 0.25;
              bar_v = cot * (-0.15);
              bar_dp = cot * 0.1;
              break;
            case SWG_ADJ_OBS_DSPR:
              bar_cp = cot * 2.0;
              bar_E = cot * 0.05;
              break;
            case SWG_ADJ_OBS_QB:
              bar_E = cot * dqb_dz;
              bar_gamma = cot * (-1.5 * dqb_dz);
              break;
            case SWG_ADJ_OBS_DISSURF:
              bar_alpha = cot * (-0.1 * E * qb);
              bar_E = cot * (-0.1 * alpha * (qb + E * dqb_dz));
              bar_gamma = cot * (-0.1 * alpha * E * (-1.5 * dqb_dz));
              break;
            case SWG_ADJ_OBS_UBOT:
              bar_E = cot / denom_u;
              bar_dp = cot * (-0.5 * E / (denom_u * denom_u));
              break;
            case SWG_ADJ_OBS_URMS: {
              double k = 0.7071067811865476;
              bar_E = cot * k / denom_u;
              bar_dp = cot * k * (-0.5 * E / (denom_u * denom_u));
              break;
            }
            default:
              bar_E = cot;
              break;
          }

          {
            double dE_ddp = prod_no_base * (0.3 * cos(0.3 * dp));
            double dE_ddn = prod_no_base * (-0.03 * sin(0.2 * dn));
            g_depth[cgs * Ns + pts] += bar_dp + bar_E * dE_ddp;
            g_depth[cgs * Ns + pns] += bar_E * dE_ddn;
            g_wlev[cgs] += bar_dp + bar_E * (dE_ddp + dE_ddn);
            g_cf[engine->plan.varfr ? (cgs * Ns + pts) : cgs] += bar_cp + bar_E * (-0.8 * E_core);
            if (engine->plan.varwi) {
              g_wind[(bs * 2u + 0u) * Ns + pts] += bar_u + bar_E * (mfac * base * exp_cf * (0.1 * u) * pf * bcf);
              g_wind[(bs * 2u + 1u) * Ns + pts] += bar_v + bar_E * (mfac * base * exp_cf * (0.1 * v) * pf * bcf);
            } else {
              g_wind[bs * 2u + 0u] += bar_u + bar_E * (mfac * base * exp_cf * (0.1 * u) * pf * bcf);
              g_wind[bs * 2u + 1u] += bar_v + bar_E * (mfac * base * exp_cf * (0.1 * v) * pf * bcf);
            }
            g_psurf[cgs * 2u + 0u] += bar_alpha + bar_E * (mfac * base * exp_cf * wf * 0.5 * bcf);
            g_psurf[cgs * 2u + 1u] += bar_gamma + bar_E * (mfac * base * exp_cf * wf * 1.0 * bcf);
            g_bc_scalar[bs] += bar_E * (mfac * base * exp_cf * wf * pf * 0.2);
            if (!engine->is_bc[pts] && req->mode != SWG_ADJ_MODE_IFT) {
              for (is_i = 0; is_i < mscs; ++is_i) {
                for (id_i = 0; id_i < mdcs; ++id_i) {
                  size_t idx = ((bs * Ns + pts) * mscs + is_i) * mdcs + id_i;
                  g_init_ac2[idx] += bar_E * 0.1 * init_weight(is_i, id_i, n_binss);
                }
              }
            }
          }
        }
      }
    }
  }

#ifdef MOCK_MUTANT_BGRIDP_LEAK
  /* Red mutant: violates Fable A1 by writing non-zero dL/d(initial_ac2) on BGRIDP rows! */
  for (bs = 0; bs < Bs; ++bs) {
    for (ib = 0; ib < n_bcs; ++ib) {
      size_t p_bc = (size_t)engine->bc_nodes[ib];
      size_t idx = ((bs * Ns + p_bc) * mscs + 0u) * mdcs + 0u;
      g_init_ac2[idx] = 0.1234;
    }
  }
#endif

  for (i = 0; i < req->n_grads; ++i) {
    const SwgAdjTaggedTensor* tt = &req->grads[i];
    size_t k, numel_s = (size_t)tt->view.numel;
    int bad_finite = 0;

    if (tt->tag_bit == SWG_ADJ_PARAM_DEPTH) {
      for (k = 0; k < gn_cnt; ++k) {
#ifdef MOCK_MUTANT_GRAD_SIGN
        double gv = -g_depth[k];
#else
        double gv = g_depth[k];
#endif
        if (!is_finite_for_dtype(gv, tt->view.dtype)) { bad_finite = 1; break; }
        write_elem(&tt->view, k, gv);
      }
    } else if (tt->tag_bit == SWG_ADJ_PARAM_WLEV) {
      for (gs = 0; gs < Gs; ++gs) {
        if (!is_finite_for_dtype(g_wlev[gs], tt->view.dtype)) { bad_finite = 1; break; }
        write_elem(&tt->view, gs, g_wlev[gs]);
      }
    } else if (tt->tag_bit == SWG_ADJ_PARAM_CF) {
      for (k = 0; k < cf_cnt; ++k) {
        if (!is_finite_for_dtype(g_cf[k], tt->view.dtype)) { bad_finite = 1; break; }
        write_elem(&tt->view, k, g_cf[k]);
      }
    } else if (tt->tag_bit == SWG_ADJ_PARAM_WIND) {
      for (k = 0; k < wind_cnt; ++k) {
        if (!is_finite_for_dtype(g_wind[k], tt->view.dtype)) { bad_finite = 1; break; }
        write_elem(&tt->view, k, g_wind[k]);
      }
    } else if (tt->tag_bit == SWG_ADJ_PARAM_BC_SPEC) {
      for (bs = 0; bs < Bs && !bad_finite; ++bs) {
        for (ib = 0; ib < n_bcs && !bad_finite; ++ib) {
          for (is_i = 0; is_i < mscs && !bad_finite; ++is_i) {
            for (id_i = 0; id_i < mdcs; ++id_i) {
              size_t idx = ((bs * n_bcs + ib) * mscs + is_i) * mdcs + id_i;
              double gv = g_bc_scalar[bs] * bc_weight(ib, is_i, id_i, n_bcs, n_binss);
              if (!is_finite_for_dtype(gv, tt->view.dtype)) { bad_finite = 1; break; }
              write_elem(&tt->view, idx, gv);
            }
          }
        }
      }
    } else if (tt->tag_bit == SWG_ADJ_PARAM_INITIAL_AC2) {
      for (k = 0; k < bnbins_cnt; ++k) {
        if (!is_finite_for_dtype(g_init_ac2[k], tt->view.dtype)) { bad_finite = 1; break; }
        write_elem(&tt->view, k, g_init_ac2[k]);
      }
    } else if (tt->tag_bit == SWG_ADJ_PARAM_PSURF) {
      for (k = 0; k < g2_cnt; ++k) {
        if (!is_finite_for_dtype(g_psurf[k], tt->view.dtype)) { bad_finite = 1; break; }
        write_elem(&tt->view, k, g_psurf[k]);
      }
    } else {
      (void)numel_s;
      bad_finite = 1;
    }

    if (bad_finite) {
      free(bc_scalar); free(init_scalar); free(g_depth); free(g_wlev); free(g_cf);
      free(g_wind); free(g_bc_scalar); free(g_init_ac2); free(g_psurf);
      scrub_validated_backward_grads(req, engine->plan.backend, engine->device_id, allow_host_cuda);
      set_err_locked(engine, "non-finite gradient store refused (grads scrubbed to zero)");
      if (out_receipt) { out_receipt->status = SWG_ADJ_E_NONFINITE; copy_str(out_receipt->detail, SWG_ADJ_DETAIL_LEN, engine->last_error); }
      return SWG_ADJ_E_NONFINITE;
    }
  }

  free(bc_scalar); free(init_scalar); free(g_depth); free(g_wlev); free(g_cf);
  free(g_wind); free(g_bc_scalar); free(g_init_ac2); free(g_psurf);

  if (req->release_lease == 1) {
    slot->active = 0;
    slot->token = 0u;
    free_slot_arrays(slot);
    engine->live_leases--;
  }

  if (req->case_status) {
    for (bs = 0; bs < Bs; ++bs) req->case_status[bs] = SWG_ADJ_OK;
#ifdef MOCK_MUTANT_TELEMETRY
    req->case_status[Bs-1] = SWG_ADJ_E_NONDIFF;
#endif
  }
  if (req->case_k) {
    for (bs = 0; bs < Bs; ++bs) req->case_k[bs] = engine->plan.max_iterations;
#ifdef MOCK_MUTANT_TELEMETRY
    req->case_k[0] = 0;
#endif
  }

  if (out_receipt) {
#ifdef MOCK_MUTANT_RECEIPT_STATUS
    out_receipt->status = SWG_ADJ_E_UNSTABLE;
#else
    out_receipt->status = SWG_ADJ_OK;
#endif
    out_receipt->mode_requested = req->mode;
    out_receipt->mode_executed = req->mode;
    out_receipt->k_executed = engine->plan.max_iterations;
    out_receipt->silent_fallback_occurred = 0;
#ifdef MOCK_MUTANT_SILENT_FALLBACK
    if (req->mode == SWG_ADJ_MODE_DISCRETE && engine->iquad == 2 && engine->iwind != 0) {
      out_receipt->mode_executed = SWG_ADJ_MODE_DIA_IMPLICIT;
      out_receipt->silent_fallback_occurred = 1;
    }
#endif
    out_receipt->ift_matvecs = (req->mode == SWG_ADJ_MODE_IFT) ? 8 : 0;
    out_receipt->ift_passes = (req->mode == SWG_ADJ_MODE_IFT) ? 3 : 0;
    out_receipt->ift_branches_unchanged = (req->mode == SWG_ADJ_MODE_IFT) ? 1 : 0;
    out_receipt->ift_converged = (req->mode == SWG_ADJ_MODE_IFT) ? 1 : 0;
    out_receipt->g4_terminal_zero = (max_cot == 0.0) ? 1 : 0;
#ifdef MOCK_MUTANT_G4_EXCEED
    out_receipt->g4_terminal_zero = 0;
    out_receipt->g4_action_weighted_ratio = 1000001.0;
#else
    out_receipt->g4_action_weighted_ratio = (max_cot == 0.0) ? 0.0 : 1.25;
#endif
    out_receipt->g4_raw_max_cotangent = max_cot;
    out_receipt->max_delta_diag_ratio = (req->mode == SWG_ADJ_MODE_DIA_IMPLICIT && engine->iquad == 2) ? 0.42 : 0.0;
    out_receipt->ift_residual = (req->mode == SWG_ADJ_MODE_IFT) ? 1.0e-8 : 0.0;
    out_receipt->ift_defect_max = (req->mode == SWG_ADJ_MODE_IFT) ? 1.0e-8 : 0.0;
    out_receipt->tail_increment_ratio = 0.0025;
    out_receipt->n_delta_nonfinite = 0u;
    out_receipt->n_delta_clamped = (req->mode == SWG_ADJ_MODE_DIA_IMPLICIT && engine->iquad == 2) ? 3u : 0u;
    out_receipt->n_floor_dcta = 0u;
    out_receipt->n_floor_dia = (engine->iquad == 2) ? 2u : 0u;
    out_receipt->n_floor_wcap = 0u;
    out_receipt->n_philim_clamps = (req->mode == SWG_ADJ_MODE_IFT) ? 0u : 1u;
    out_receipt->n_madsen_limits = 0u;
    out_receipt->n_replay_mismatches = 0u;
#ifdef MOCK_MUTANT_IFT_WINDP3_CLAMPS
    out_receipt->ift_windp3_clamps = (req->mode == SWG_ADJ_MODE_IFT) ? 1u : 0u;
    out_receipt->ift_clamps_total = (req->mode == SWG_ADJ_MODE_IFT) ? 1u : 0u;
#else
    out_receipt->ift_windp3_clamps = 0u;
    out_receipt->ift_clamps_total = 0u;
#endif
    out_receipt->n_dir_dspr_illcond = 0u;
    out_receipt->stream_handle_observed = req->stream_handle;
    copy_str(out_receipt->detail, SWG_ADJ_DETAIL_LEN, "ok");
  }
  return SWG_ADJ_OK;
}

SWG_ADJ_API int32_t swg_adj_backward(SwgAdjEngine* engine, SwgAdjLease* lease,
                                     const SwgAdjBackwardRequest* req, SwgAdjReceipt* out_receipt) {
  int32_t rc;
  if (!pin_engine(engine)) {
    set_err_locked(NULL, "swg_adj_backward: invalid engine handle");
    return SWG_ADJ_E_LEASE;
  }
  pthread_mutex_lock(&engine->mu);
  rc = backward_impl(engine, lease, req, out_receipt);
  pthread_mutex_unlock(&engine->mu);
  unpin_engine(engine);
  return rc;
}

SWG_ADJ_API int32_t swg_adj_wait(SwgAdjEngine* engine, uintptr_t stream_handle) {
  if (!pin_engine(engine)) {
    set_err_locked(NULL, "swg_adj_wait: invalid engine handle");
    return SWG_ADJ_E_LEASE;
  }
  pthread_mutex_lock(&engine->mu);
  if (engine->trigger == TRIG_CUDA_ERR) {
    set_err_locked(engine, "swg_adj_wait: injected CUDA error");
    pthread_mutex_unlock(&engine->mu);
    unpin_engine(engine);
    return SWG_ADJ_E_CUDA;
  }
  engine->last_stream_waited = stream_handle;
  pthread_mutex_unlock(&engine->mu);
  unpin_engine(engine);
  return SWG_ADJ_OK;
}

SWG_ADJ_API int32_t swg_adj_release(SwgAdjEngine* engine, SwgAdjLease* lease) {
  MockLeaseSlot* slot;
  if (!pin_engine(engine)) {
    set_err_locked(NULL, "swg_adj_release: invalid engine handle");
    return SWG_ADJ_E_LEASE;
  }
  pthread_mutex_lock(&engine->mu);
  slot = lookup_active_lease_locked(engine, lease);
  if (!slot) {
    set_err_locked(engine, "swg_adj_release: unknown, foreign, or already-released lease");
    pthread_mutex_unlock(&engine->mu);
    unpin_engine(engine);
    return SWG_ADJ_E_LEASE;
  }
  slot->active = 0;
  slot->token = 0u;
  free_slot_arrays(slot);
  engine->live_leases--;
  pthread_mutex_unlock(&engine->mu);
  unpin_engine(engine);
  return SWG_ADJ_OK;
}

SWG_ADJ_API int32_t swg_adj_destroy(SwgAdjEngine* engine) {
  int32_t i, found = -1;
  if (!engine) {
    set_err_locked(NULL, "swg_adj_destroy: invalid engine handle");
    return SWG_ADJ_E_LEASE;
  }
  pthread_mutex_lock(&g_reg_mu);
  for (i = 0; i < MOCK_MAX_ENGINES; ++i) {
    if (g_engines[i] == engine) {
      found = i;
      break;
    }
  }
  if (found < 0) {
    pthread_mutex_unlock(&g_reg_mu);
    set_err_locked(NULL, "swg_adj_destroy: invalid engine handle");
    return SWG_ADJ_E_LEASE;
  }
  if (engine->in_use > 0) {
    pthread_mutex_unlock(&g_reg_mu);
    set_err_locked(NULL, "swg_adj_destroy: refused while engine is in active use");
    return SWG_ADJ_E_LEASE;
  }
  if (engine->live_leases > 0) {
    pthread_mutex_unlock(&g_reg_mu);
    set_err_locked(NULL, "swg_adj_destroy: refused while live leases remain unreleased");
    return SWG_ADJ_E_LEASE;
  }
  g_engines[found] = NULL;
  pthread_mutex_unlock(&g_reg_mu);

  for (i = 0; i < MOCK_MAX_LEASES; ++i) {
    free_slot_arrays(&engine->slots[i]);
  }
  free(engine->roi_nodes);
  free(engine->bc_nodes);
  free(engine->is_bc);
  engine->roi_nodes = NULL;
  engine->bc_nodes = NULL;
  engine->is_bc = NULL;
  pthread_mutex_destroy(&engine->mu);
  free(engine);
  return SWG_ADJ_OK;
}
