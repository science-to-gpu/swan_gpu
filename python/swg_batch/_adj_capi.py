"""Strict ctypes binding for src/adjoint/abi/adj_capi.h (libswg_adjoint.so, ADR-0009 §2.6 & §5).

Pure ctypes + standard library: zero C++, CUDA Python, PyTorch, or JAX dependency.
Every struct mirrors adj_capi.h byte-for-byte; `abi_version` and `struct_size` are enforced at library
load time and on every public ABI call.
"""
import ctypes as C
import os

SWG_ADJ_ABI_VERSION = 1
SWG_ADJ_MAX_DIMS = 4
SWG_ADJ_DETAIL_LEN = 160
G4_MAX_ACTION_WEIGHTED_RATIO = 1.0e6
IFT_MAX_RESIDUAL = 1.0e-6
IFT_MAX_DEFECT = 1.0e-6
IFT_MIN_PASSES = 3
IFT_MAX_MATVECS = 64

# ---- SwgAdjMode (explicit; NO auto/fallback mode) --------------------------------------------------------
MODE_DISCRETE = 0
MODE_DIA_IMPLICIT = 1
MODE_IFT = 2

MODES = {
    "discrete": MODE_DISCRETE,
    "dia_implicit": MODE_DIA_IMPLICIT,
    "ift": MODE_IFT,
}
MODE_NAMES = {v: k for k, v in MODES.items()}

# ---- SwgAdjKMode (P5: iteration termination semantics) ---------------------------------------------------
K_NATURAL = 0
K_FORCED = 1
K_MODES = {"natural": K_NATURAL, "forced": K_FORCED}
K_MODE_NAMES = {v: k for k, v in K_MODES.items()}

# ---- SwgAdjStatus ----------------------------------------------------------------------------------------
OK = 0
E_INVALID = -1
E_ABI_MISMATCH = -2
E_UNSUPPORTED = -3
E_UNSTABLE = -4
E_NONDIFF = -5
E_NONFINITE = -6
E_OOM = -7
E_LEASE = -8
E_CUDA = -9
E_INTERNAL = -10
E_CERTIFICATE = -11

STATUS_NAMES = {
    OK: "SWG_ADJ_OK",
    E_INVALID: "SWG_ADJ_E_INVALID",
    E_ABI_MISMATCH: "SWG_ADJ_E_ABI_MISMATCH",
    E_UNSUPPORTED: "SWG_ADJ_E_UNSUPPORTED",
    E_UNSTABLE: "SWG_ADJ_E_UNSTABLE",
    E_NONDIFF: "SWG_ADJ_E_NONDIFF",
    E_NONFINITE: "SWG_ADJ_E_NONFINITE",
    E_OOM: "SWG_ADJ_E_OOM",
    E_LEASE: "SWG_ADJ_E_LEASE",
    E_CUDA: "SWG_ADJ_E_CUDA",
    E_INTERNAL: "SWG_ADJ_E_INTERNAL",
    E_CERTIFICATE: "SWG_ADJ_E_CERTIFICATE",
}

# ---- SwgAdjBackend ---------------------------------------------------------------------------------------
BACKEND_CPU = 0
BACKEND_CUDA = 1
BACKENDS = {"cpu": BACKEND_CPU, "cuda": BACKEND_CUDA}
BACKEND_NAMES = {v: k for k, v in BACKENDS.items()}

# ---- SwgAdjObservableMask --------------------------------------------------------------------------------
OBS_NONE = 0
OBS_HS = 1 << 0
OBS_HS2 = 1 << 1
OBS_TM01 = 1 << 2
OBS_DIR = 1 << 3
OBS_DSPR = 1 << 4
OBS_QB = 1 << 5
OBS_DISSURF = 1 << 6
OBS_UBOT = 1 << 7
OBS_URMS = 1 << 8
OBS_AC2 = 1 << 9
OBS_ALL_DIFF = (1 << 10) - 1

OBS_RTP = 1 << 16
OBS_PDIR = 1 << 17
OBS_TPS = 1 << 18
OBS_ARGMAX_MASK = OBS_RTP | OBS_PDIR | OBS_TPS

OBS_BITS = {
    "HS": OBS_HS,
    "HS2": OBS_HS2,
    "TM01": OBS_TM01,
    "DIR": OBS_DIR,
    "DSPR": OBS_DSPR,
    "QB": OBS_QB,
    "DISSURF": OBS_DISSURF,
    "UBOT": OBS_UBOT,
    "URMS": OBS_URMS,
    "AC2": OBS_AC2,
    "RTP": OBS_RTP,
    "PDIR": OBS_PDIR,
    "TPS": OBS_TPS,
}
DIFF_OBS_NAMES = frozenset(k for k, v in OBS_BITS.items() if (v & OBS_ALL_DIFF) != 0)
ARGMAX_OBS_NAMES = frozenset({"RTP", "PDIR", "TPS"})

# ---- SwgAdjParamMask -------------------------------------------------------------------------------------
PARAM_NONE = 0
PARAM_DEPTH = 1 << 0
PARAM_WLEV = 1 << 1
PARAM_CF = 1 << 2
PARAM_WIND = 1 << 3
PARAM_BC_SPEC = 1 << 4
PARAM_INITIAL_AC2 = 1 << 5
PARAM_PSURF = 1 << 6
PARAM_ALL = (1 << 7) - 1

PARAM_BITS = {
    "depth": PARAM_DEPTH,
    "wlev": PARAM_WLEV,
    "cf": PARAM_CF,
    "wind": PARAM_WIND,
    "bc_spec": PARAM_BC_SPEC,
    "initial_ac2": PARAM_INITIAL_AC2,
    "psurf": PARAM_PSURF,
}

# ---- SwgAdjCheckpointPolicy / Dtype / MemoryKind ---------------------------------------------------------
CKPT_FULL_TAPE = 0
CKPT_REVOLVE = 1
CKPT_HOST_SPILL = 2
CKPT_POLICIES = {
    "full_tape": CKPT_FULL_TAPE,
    "revolve": CKPT_REVOLVE,
    "host_spill": CKPT_HOST_SPILL,
}
CKPT_POLICY_NAMES = {v: k for k, v in CKPT_POLICIES.items()}

DTYPE_F32 = 0
DTYPE_F64 = 1

MEM_HOST = 0
MEM_CUDA = 1
MEM_CUDA_HOST = 2


# ---- Fail-closed typed exceptions ------------------------------------------------------------------------
class SwgAdjError(RuntimeError):
    """Base exception for all libswg_adjoint failures; carries status code, detail, and optional receipt."""

    def __init__(self, status, msg, *, detail="", receipt=None):
        super().__init__(f"{msg} [{STATUS_NAMES.get(status, status)}={status}]")
        self.status = status
        self.detail = detail
        self.receipt = receipt


class SwgAdjInvalidError(SwgAdjError):
    """Invalid argument, struct_size, mask, shape, or dtype (SWG_ADJ_E_INVALID)."""


class SwgAdjAbiError(SwgAdjError):
    """ABI version or struct-layout mismatch (SWG_ADJ_E_ABI_MISMATCH)."""


class SwgAdjUnsupportedError(SwgAdjError):
    """Unsupported mode, physics option, feature, or framework transform (SWG_ADJ_E_UNSUPPORTED)."""


class SwgAdjUnstableError(SwgAdjError):
    """Stability gate refusal, e.g. DISCRETE with IQUAD=2 + wind (SWG_ADJ_E_UNSTABLE)."""


class SwgAdjNonDiffError(SwgAdjError):
    """Non-differentiable argmax observable (RTP/PDIR/TPS) or live singular/pivot guard (SWG_ADJ_E_NONDIFF)."""


class SwgAdjNonFiniteError(SwgAdjError):
    """Non-finite input, state, DIA shift, cotangent, or gradient (SWG_ADJ_E_NONFINITE)."""


class SwgAdjOomError(SwgAdjError):
    """VRAM/host memory budget exceeded or allocation failed (SWG_ADJ_E_OOM)."""


class SwgAdjLeaseError(SwgAdjError):
    """Lease lifecycle violation: double-release, use-after-release, cross-engine, or live lease on destroy."""


class SwgAdjCudaError(SwgAdjError):
    """CUDA runtime, kernel, or stream synchronization failure (SWG_ADJ_E_CUDA)."""


class SwgAdjInternalError(SwgAdjError):
    """Internal invariant, replay mismatch, silent-fallback, or partial-grad-leak failure (SWG_ADJ_E_INTERNAL)."""


class SwgAdjCertificateError(SwgAdjError):
    """Mode-A / IFT or tail-stability certificate violation (SWG_ADJ_E_CERTIFICATE)."""


_STATUS_TO_EXC = {
    E_INVALID: SwgAdjInvalidError,
    E_ABI_MISMATCH: SwgAdjAbiError,
    E_UNSUPPORTED: SwgAdjUnsupportedError,
    E_UNSTABLE: SwgAdjUnstableError,
    E_NONDIFF: SwgAdjNonDiffError,
    E_NONFINITE: SwgAdjNonFiniteError,
    E_OOM: SwgAdjOomError,
    E_LEASE: SwgAdjLeaseError,
    E_CUDA: SwgAdjCudaError,
    E_INTERNAL: SwgAdjInternalError,
    E_CERTIFICATE: SwgAdjCertificateError,
}


def exception_for_status(status, msg, *, detail="", receipt=None):
    cls = _STATUS_TO_EXC.get(status, SwgAdjError)
    return cls(status, msg, detail=detail, receipt=receipt)


# ---- Exact C ABI structures (verified byte-for-byte against adj_capi.h by layout_check) -----------------
class SwgAdjTensorView(C.Structure):
    _fields_ = [
        ("struct_size", C.c_size_t),
        ("abi_version", C.c_uint32),
        ("dtype", C.c_int32),
        ("mem_kind", C.c_int32),
        ("device_id", C.c_int32),
        ("ndim", C.c_int32),
        ("reserved0", C.c_int32),
        ("data_ptr", C.c_size_t),
        ("shape", C.c_int64 * SWG_ADJ_MAX_DIMS),
        ("numel", C.c_int64),
    ]


class SwgAdjTaggedTensor(C.Structure):
    _fields_ = [
        ("struct_size", C.c_size_t),
        ("abi_version", C.c_uint32),
        ("tag_bit", C.c_uint32),
        ("view", SwgAdjTensorView),
    ]


class SwgAdjConfig(C.Structure):
    _fields_ = [
        ("struct_size", C.c_size_t),
        ("abi_version", C.c_uint32),
        ("backend", C.c_int32),
        ("mode", C.c_int32),
        ("k_mode", C.c_int32),
        ("checkpoint_policy", C.c_int32),
        ("checkpoint_slots", C.c_int32),
        ("batch_size", C.c_int32),
        ("n_groups", C.c_int32),
        ("device_id", C.c_int32),
        ("max_iterations", C.c_int32),
        ("obs_mask", C.c_uint32),
        ("param_mask", C.c_uint32),
        ("n_roi", C.c_int32),
        ("n_bc_points", C.c_int32),
        ("icond", C.c_int32),
        ("iquad", C.c_int32),
        ("iwind", C.c_int32),
        ("flags", C.c_uint32),
        ("varfr", C.c_uint8),
        ("varwi", C.c_uint8),
        ("reserved_u8", C.c_uint8 * 2),
        ("reserved0", C.c_int32),
        ("mxc", C.c_int32),
        ("myc", C.c_int32),
        ("mdc", C.c_int32),
        ("msc", C.c_int32),
        ("vram_budget_bytes", C.c_uint64),
        ("host_budget_bytes", C.c_uint64),
        ("capsule_path", C.c_char_p),
        ("roi_nodes", C.POINTER(C.c_int32)),
        ("bc_nodes", C.POINTER(C.c_int32)),
    ]


class SwgAdjPlan(C.Structure):
    _fields_ = [
        ("struct_size", C.c_size_t),
        ("abi_version", C.c_uint32),
        ("backend", C.c_int32),
        ("mode", C.c_int32),
        ("k_mode", C.c_int32),
        ("checkpoint_policy", C.c_int32),
        ("checkpoint_slots", C.c_int32),
        ("fits_vram", C.c_int32),
        ("n_points", C.c_int32),
        ("n_roi", C.c_int32),
        ("n_bc_points", C.c_int32),
        ("mdc", C.c_int32),
        ("msc", C.c_int32),
        ("batch_size", C.c_int32),
        ("n_groups", C.c_int32),
        ("max_iterations", C.c_int32),
        ("varfr", C.c_uint8),
        ("varwi", C.c_uint8),
        ("reserved_u8", C.c_uint8 * 2),
        ("device_bytes", C.c_uint64),
        ("host_pinned_bytes", C.c_uint64),
        ("workspace_bytes", C.c_uint64),
        ("forward_arena_bytes", C.c_uint64),
        ("checkpoint_bytes", C.c_uint64),
        ("bar_bytes", C.c_uint64),
    ]


class SwgAdjForwardRequest(C.Structure):
    _fields_ = [
        ("struct_size", C.c_size_t),
        ("abi_version", C.c_uint32),
        ("mode", C.c_int32),
        ("batch_size", C.c_int32),
        ("n_groups", C.c_int32),
        ("retain_lease", C.c_int32),
        ("param_mask", C.c_uint32),
        ("obs_mask", C.c_uint32),
        ("n_params", C.c_uint32),
        ("n_outputs", C.c_uint32),
        ("flags", C.c_uint32),
        ("case_capacity", C.c_uint32),
        ("reserved0", C.c_uint32),
        ("stream_handle", C.c_size_t),
        ("case_groups", C.POINTER(C.c_int32)),
        ("params", C.POINTER(SwgAdjTaggedTensor)),
        ("outputs", C.POINTER(SwgAdjTaggedTensor)),
        ("case_status", C.POINTER(C.c_int32)),
        ("case_k", C.POINTER(C.c_int32)),
    ]


class SwgAdjBackwardRequest(C.Structure):
    _fields_ = [
        ("struct_size", C.c_size_t),
        ("abi_version", C.c_uint32),
        ("mode", C.c_int32),
        ("release_lease", C.c_int32),
        ("obs_mask", C.c_uint32),
        ("param_mask", C.c_uint32),
        ("n_cotangents", C.c_uint32),
        ("n_grads", C.c_uint32),
        ("flags", C.c_uint32),
        ("case_capacity", C.c_uint32),
        ("reserved0", C.c_uint32),
        ("stream_handle", C.c_size_t),
        ("cotangents", C.POINTER(SwgAdjTaggedTensor)),
        ("grads", C.POINTER(SwgAdjTaggedTensor)),
        ("case_status", C.POINTER(C.c_int32)),
        ("case_k", C.POINTER(C.c_int32)),
    ]


class SwgAdjReceipt(C.Structure):
    _fields_ = [
        ("struct_size", C.c_size_t),
        ("abi_version", C.c_uint32),
        ("status", C.c_int32),
        ("mode_requested", C.c_int32),
        ("mode_executed", C.c_int32),
        ("k_executed", C.c_int32),
        ("silent_fallback_occurred", C.c_int32),
        ("ift_matvecs", C.c_int32),
        ("ift_passes", C.c_int32),
        ("ift_branches_unchanged", C.c_int32),
        ("ift_converged", C.c_int32),
        ("g4_terminal_zero", C.c_int32),
        ("reserved0", C.c_int32),
        ("g4_action_weighted_ratio", C.c_double),
        ("g4_raw_max_cotangent", C.c_double),
        ("max_delta_diag_ratio", C.c_double),
        ("ift_residual", C.c_double),
        ("ift_defect_max", C.c_double),
        ("tail_increment_ratio", C.c_double),
        ("n_delta_nonfinite", C.c_uint64),
        ("n_delta_clamped", C.c_uint64),
        ("n_pivot_guards", C.c_uint64),
        ("n_singularity_guards", C.c_uint64),
        ("n_floor_dcta", C.c_uint64),
        ("n_floor_dia", C.c_uint64),
        ("n_floor_wcap", C.c_uint64),
        ("n_philim_clamps", C.c_uint64),
        ("n_madsen_limits", C.c_uint64),
        ("n_replay_mismatches", C.c_uint64),
        ("ift_clamps_total", C.c_uint64),
        ("ift_windp3_clamps", C.c_uint64),
        ("n_dir_dspr_illcond", C.c_uint64),
        ("stream_handle_observed", C.c_size_t),
        ("detail", C.c_char * SWG_ADJ_DETAIL_LEN),
    ]


ALL_STRUCTS = (
    SwgAdjTensorView,
    SwgAdjTaggedTensor,
    SwgAdjConfig,
    SwgAdjPlan,
    SwgAdjForwardRequest,
    SwgAdjBackwardRequest,
    SwgAdjReceipt,
)

P = C.POINTER
_SIGS = {
    "swg_adj_abi_version": (C.c_uint32, []),
    "swg_adj_strerror": (C.c_char_p, [C.c_int32]),
    "swg_adj_last_error": (C.c_char_p, [C.c_void_p]),
    "swg_adj_default_config": (C.c_int32, [P(SwgAdjConfig), C.c_size_t]),
    "swg_adj_plan": (C.c_int32, [P(SwgAdjConfig), P(SwgAdjPlan)]),
    "swg_adj_create": (C.c_int32, [P(SwgAdjConfig), P(C.c_void_p)]),
    "swg_adj_get_bc_nodes": (C.c_int32, [C.c_void_p, P(C.c_int32), C.c_uint32, P(C.c_uint32)]),
    "swg_adj_forward": (C.c_int32, [C.c_void_p, P(SwgAdjForwardRequest), P(C.c_void_p), P(SwgAdjReceipt)]),
    "swg_adj_backward": (C.c_int32, [C.c_void_p, C.c_void_p, P(SwgAdjBackwardRequest), P(SwgAdjReceipt)]),
    "swg_adj_zero_buffer": (C.c_int32, [C.c_void_p, P(SwgAdjTensorView), C.c_size_t]),
    "swg_adj_wait": (C.c_int32, [C.c_void_p, C.c_size_t]),
    "swg_adj_release": (C.c_int32, [C.c_void_p, C.c_void_p]),
    "swg_adj_destroy": (C.c_int32, [C.c_void_p]),
}

PUBLIC_SYMBOLS = tuple(_SIGS.keys())

_CACHE = {}


def _candidates(lib_path=None):
    if lib_path is not None:
        return [os.fspath(lib_path)]
    env = os.environ.get("SWG_ADJOINT_LIB")
    if env:
        return [env]
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    return [os.path.join(root, "build", p, "libswg_adjoint.so") for p in ("cuda", "cpu")]


def load_library(lib_path=None, *, use_cache=True):
    """Load libswg_adjoint.so (or explicit lib_path), bind all signatures, and verify ABI version + struct size."""
    cands = _candidates(lib_path)
    for path in cands:
        if os.path.exists(path):
            key = os.path.realpath(path)
            if use_cache and key in _CACHE:
                return _CACHE[key]
            L = C.CDLL(path)
            for name, (res, args) in _SIGS.items():
                fn = getattr(L, name)
                fn.restype = res
                fn.argtypes = args
            abi = int(L.swg_adj_abi_version())
            if abi != SWG_ADJ_ABI_VERSION:
                raise SwgAdjAbiError(
                    E_ABI_MISMATCH,
                    f"{path}: library ABI version {abi} != expected {SWG_ADJ_ABI_VERSION}",
                    detail=f"abi={abi}",
                )
            probe = SwgAdjConfig()
            st = int(L.swg_adj_default_config(C.byref(probe), C.sizeof(SwgAdjConfig)))
            if st != OK or probe.struct_size != C.sizeof(SwgAdjConfig) or probe.abi_version != SWG_ADJ_ABI_VERSION:
                raise SwgAdjAbiError(
                    E_ABI_MISMATCH,
                    f"{path}: SwgAdjConfig struct_size/abi probe failed (status={st}, "
                    f"got size={probe.struct_size}, expected={C.sizeof(SwgAdjConfig)})",
                    detail=f"probe_status={st}",
                )
            L.path = path
            if use_cache:
                _CACHE[key] = L
            return L
    raise FileNotFoundError(f"libswg_adjoint.so not found (tried {cands}; set SWG_ADJOINT_LIB or pass lib_path)")


def lib(lib_path=None):
    """Alias matching swg_batch._capi.lib()."""
    return load_library(lib_path=lib_path)


def clear_library_cache():
    """Clear the cached CDLL table (primarily for unit tests loading distinct mock/mutant DSOs)."""
    _CACHE.clear()


def init_plan_struct():
    p = SwgAdjPlan()
    p.struct_size = C.sizeof(SwgAdjPlan)
    p.abi_version = SWG_ADJ_ABI_VERSION
    return p


def init_receipt_struct():
    r = SwgAdjReceipt()
    r.struct_size = C.sizeof(SwgAdjReceipt)
    r.abi_version = SWG_ADJ_ABI_VERSION
    return r


def check_status(L, status, what, *, engine=None, receipt=None):
    if status == OK:
        return
    st_raw = L.swg_adj_strerror(status)
    st_str = st_raw.decode("utf-8", errors="replace") if st_raw else str(status)
    detail = ""
    if receipt is not None and getattr(receipt, "detail", ""):
        detail = receipt.detail
    else:
        err_raw = L.swg_adj_last_error(engine)
        if err_raw:
            detail = err_raw.decode("utf-8", errors="replace")
    msg = f"{what}: {st_str}" + (f" ({detail})" if detail else "")
    raise exception_for_status(status, msg, detail=detail, receipt=receipt)
