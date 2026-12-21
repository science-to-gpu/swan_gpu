"""AdjointEngine: Python + zero-copy DLPack / NumPy bridge to libswg_adjoint.so (ADR-0009 §2.6 & §5).

Usage:
    plan = AdjointEngine.plan_config(mode="discrete", backend="cpu", batch_size=2, n_groups=1, ...)
    with AdjointEngine(mode="discrete", backend="cpu", batch_size=2, n_groups=1, ...) as eng:
        outputs, lease, fwd_rcpt = eng.forward({"depth": depth, "wlev": wlev, "cf": cf})
        with lease:
            grads, bwd_rcpt = eng.backward(lease, {"HS": dL_dHS})

Invariants:
  - Explicit mode ("discrete", "dia_implicit", "ift"); NO automatic mode fallback.
  - Exact memory plan (AdjointEngine.plan_config / engine.plan) BEFORE allocation.
  - Zero-copy input/output/cotangent/grad buffers via C-contiguous NumPy arrays, provably writable swg_batch.dlpack.Buffer
    objects, or versioned DLPack v1.x producers verified uncopied and writable (copy=False, flags checked).
  - Strict byte-range non-overlap (write-write and read-write), alignment, and overflow checks before native access.
  - Serialized & pinned engine/lease lifetime (RLock + in-flight counters): reentrant close()/release() during
    callbacks and concurrent misuse fail closed with SwgAdjLeaseError.
  - Single canonical CUDA stream resolution (matching dlpack.py attribute order) with bidirectional completion fences
    so temporary DLPack owners outlive execution and output Buffers publish fresh write dependencies.
  - Fail-closed receipt validation & zero-partial-gradient cleanup across EVERY error path (host and device).
"""
import ctypes as C
from dataclasses import dataclass
import math
import os
import threading

import numpy as np

from . import _adj_capi as AC
from ._adj_capi import (
    ARGMAX_OBS_NAMES,
    DIFF_OBS_NAMES,
    SWG_ADJ_ABI_VERSION,
    SwgAdjAbiError,
    SwgAdjCertificateError,
    SwgAdjCudaError,
    SwgAdjError,
    SwgAdjInternalError,
    SwgAdjInvalidError,
    SwgAdjLeaseError,
    SwgAdjNonDiffError,
    SwgAdjNonFiniteError,
    SwgAdjOomError,
    SwgAdjUnsupportedError,
    SwgAdjUnstableError,
)
from .dlpack import (
    DLPACK_MAJOR,
    DLPACK_MINOR,
    FLAG_READ_ONLY as DLPACK_FLAG_READ_ONLY,
    LEGACY_STREAM,
    Buffer,
    DLManagedTensor,
    DLManagedTensorVersioned,
    _RDTYPES,
    _api as _dl_api,
    kDLCPU,
    kDLCUDA,
    kDLCUDAHost,
    stream_order,
)

__all__ = [
    "AdjointEngine",
    "AdjointLease",
    "AdjointPlan",
    "AdjointReceipt",
    "SwgAdjError",
    "SwgAdjInvalidError",
    "SwgAdjAbiError",
    "SwgAdjUnsupportedError",
    "SwgAdjUnstableError",
    "SwgAdjNonDiffError",
    "SwgAdjNonFiniteError",
    "SwgAdjOomError",
    "SwgAdjLeaseError",
    "SwgAdjCudaError",
    "SwgAdjInternalError",
    "SwgAdjCertificateError",
]

DLPACK_FLAG_IS_COPIED = 1 << 1

_DTYPE_TO_C = {
    np.dtype("float32"): AC.DTYPE_F32,
    np.dtype("float64"): AC.DTYPE_F64,
}
_DLDEV_TO_MEM = {
    kDLCPU: AC.MEM_HOST,
    kDLCUDA: AC.MEM_CUDA,
    kDLCUDAHost: AC.MEM_CUDA_HOST,
}
_HOST_MEM_KINDS = (AC.MEM_HOST, AC.MEM_CUDA_HOST)

_I32_MIN = -(1 << 31)
_I32_MAX = (1 << 31) - 1
_I64_MAX = (1 << 63) - 1
_U64_MAX = (1 << 64) - 1
_UINTPTR_MAX = (1 << (8 * C.sizeof(C.c_size_t))) - 1

_LEASE_ID_LOCK = threading.Lock()
_NEXT_LEASE_ID = 1


def _alloc_lease_id():
    global _NEXT_LEASE_ID
    with _LEASE_ID_LOCK:
        lid = _NEXT_LEASE_ID
        _NEXT_LEASE_ID += 1
        return lid


def _exact_int(val, name):
    if isinstance(val, bool):
        raise SwgAdjInvalidError(AC.E_INVALID, f"{name}: bool is not a valid integer")
    if not isinstance(val, (int, np.integer)):
        raise SwgAdjInvalidError(AC.E_INVALID, f"{name}: expected int, got {type(val).__name__}")
    return int(val)


def _checked_i32(val, name):
    iv = _exact_int(val, name)
    if iv < _I32_MIN or iv > _I32_MAX:
        raise SwgAdjInvalidError(AC.E_INVALID, f"{name}: {iv} out of int32 range")
    return iv


def _checked_u64(val, name):
    iv = _exact_int(val, name)
    if iv < 0 or iv > _U64_MAX:
        raise SwgAdjInvalidError(AC.E_INVALID, f"{name}: {iv} out of uint64 range")
    return iv


def _exact_i32_array(seq, name):
    if isinstance(seq, np.ndarray):
        if seq.dtype == np.bool_ or not np.issubdtype(seq.dtype, np.integer):
            raise SwgAdjInvalidError(AC.E_INVALID, f"{name}: integer array required, got dtype {seq.dtype}")
        if seq.ndim != 1 or seq.size < 1:
            raise SwgAdjInvalidError(AC.E_INVALID, f"{name}: must be a non-empty 1-D integer array")
        if seq.dtype == np.int32 and (int(seq.ctypes.data) % 4) != 0:
            raise SwgAdjInvalidError(
                AC.E_INVALID,
                f"{name}: misaligned int32 array pointer {int(seq.ctypes.data):#x} (4-byte alignment required)",
            )
        if int(seq.min()) < _I32_MIN or int(seq.max()) > _I32_MAX:
            raise SwgAdjInvalidError(AC.E_INVALID, f"{name}: value out of int32 range")
        arr = np.ascontiguousarray(seq, dtype=np.int32)
        if (int(arr.ctypes.data) % 4) != 0:
            raise SwgAdjInvalidError(
                AC.E_INVALID,
                f"{name}: misaligned int32 array pointer {int(arr.ctypes.data):#x} (4-byte alignment required)",
            )
        return arr
    if not isinstance(seq, (list, tuple)):
        raise SwgAdjInvalidError(AC.E_INVALID, f"{name}: expected 1-D sequence of ints, got {type(seq).__name__}")
    if not seq:
        raise SwgAdjInvalidError(AC.E_INVALID, f"{name}: must be non-empty")
    vals = [_checked_i32(x, f"{name}[{i}]") for i, x in enumerate(seq)]
    arr = np.ascontiguousarray(vals, dtype=np.int32)
    if (int(arr.ctypes.data) % 4) != 0:
        raise SwgAdjInvalidError(AC.E_INVALID, f"{name}: misaligned int32 array pointer")
    return arr


def _exact_bool(val, name):
    if type(val) is not bool:
        raise SwgAdjInvalidError(AC.E_INVALID, f"{name}: expected bool, got {type(val).__name__}")
    return val


def _exact_u8_flag(val, name):
    if isinstance(val, bool):
        return 1 if val else 0
    if isinstance(val, (int, np.integer)):
        iv = int(val)
        if iv in (0, 1):
            return iv
    raise SwgAdjInvalidError(AC.E_INVALID, f"{name}: expected bool or 0/1, got {val!r}")


def _parse_k_mode(k_mode):
    if isinstance(k_mode, str):
        key = k_mode.lower()
        if key not in AC.K_MODES:
            raise SwgAdjInvalidError(AC.E_INVALID, f"unknown k_mode {k_mode!r}; expected {list(AC.K_MODES.keys())}")
        return AC.K_MODES[key]
    iv = _checked_i32(k_mode, "k_mode")
    if iv not in AC.K_MODE_NAMES:
        raise SwgAdjInvalidError(AC.E_INVALID, f"unknown k_mode enum {iv}")
    return iv


def _validate_case_telemetry_array(arr, name, b_act, write_spans, keep):
    if arr is None:
        return None, 0
    if not isinstance(arr, np.ndarray):
        raise SwgAdjInvalidError(AC.E_INVALID, f"{name}: expected writable 1-D int32 numpy.ndarray, got {type(arr).__name__}")
    if arr.dtype != np.int32 or arr.ndim != 1:
        raise SwgAdjInvalidError(AC.E_INVALID, f"{name}: expected 1-D int32 array, got dtype={arr.dtype}, ndim={arr.ndim}")
    if not arr.flags.c_contiguous or not arr.flags.writeable:
        raise SwgAdjInvalidError(AC.E_INVALID, f"{name}: must be C-contiguous and writeable")
    if arr.size < b_act:
        raise SwgAdjInvalidError(AC.E_INVALID, f"{name}: capacity {arr.size} < active batch_size {b_act}")
    span = _checked_span(int(arr.ctypes.data), (int(arr.size),), 4, AC.MEM_HOST, 0, name)
    write_spans.append(span)
    keep.append(arr)
    return arr, int(arr.size)


def _parse_mode(mode):
    if type(mode) is str:
        if mode not in AC.MODES:
            raise SwgAdjUnsupportedError(
                AC.E_UNSUPPORTED,
                f"mode {mode!r} is unsupported (allowed: {sorted(AC.MODES)}; no auto mode)",
            )
        return AC.MODES[mode]
    m = _exact_int(mode, "mode")
    if m not in AC.MODE_NAMES:
        raise SwgAdjUnsupportedError(AC.E_UNSUPPORTED, f"mode code {m} is unsupported")
    return m


def _parse_backend(backend):
    if type(backend) is str:
        if backend not in AC.BACKENDS:
            raise SwgAdjUnsupportedError(AC.E_UNSUPPORTED, f"backend {backend!r} is unsupported")
        return AC.BACKENDS[backend]
    b = _exact_int(backend, "backend")
    if b not in AC.BACKEND_NAMES:
        raise SwgAdjUnsupportedError(AC.E_UNSUPPORTED, f"backend code {b} is unsupported")
    return b


def _parse_ckpt_policy(policy):
    if type(policy) is str:
        if policy not in AC.CKPT_POLICIES:
            raise SwgAdjUnsupportedError(AC.E_UNSUPPORTED, f"checkpoint_policy {policy!r} is unsupported")
        return AC.CKPT_POLICIES[policy]
    p = _exact_int(policy, "checkpoint_policy")
    if p not in AC.CKPT_POLICY_NAMES:
        raise SwgAdjUnsupportedError(AC.E_UNSUPPORTED, f"checkpoint_policy code {p} is unsupported")
    return p


def _parse_obs_mask(observables):
    if not isinstance(observables, (list, tuple, set, frozenset)):
        raise SwgAdjInvalidError(AC.E_INVALID, "observables must be a sequence of observable names")
    if not observables:
        raise SwgAdjInvalidError(AC.E_INVALID, "observables must be non-empty")
    mask = 0
    ordered = []
    seen = set()
    for name in observables:
        if type(name) is not str:
            raise SwgAdjInvalidError(AC.E_INVALID, f"observable name must be str, got {type(name).__name__}")
        key = name.upper()
        if key not in AC.OBS_BITS:
            raise SwgAdjUnsupportedError(AC.E_UNSUPPORTED, f"unknown observable {name!r}")
        if key in seen:
            raise SwgAdjInvalidError(AC.E_INVALID, f"duplicate observable {key!r}")
        seen.add(key)
        ordered.append(key)
        mask |= AC.OBS_BITS[key]
    return mask, tuple(ordered)


def _parse_param_mask(params):
    if not isinstance(params, (list, tuple, set, frozenset)):
        raise SwgAdjInvalidError(AC.E_INVALID, "params must be a sequence of parameter names")
    if not params:
        raise SwgAdjInvalidError(AC.E_INVALID, "params must be non-empty")
    mask = 0
    ordered = []
    seen = set()
    for name in params:
        if type(name) is not str:
            raise SwgAdjInvalidError(AC.E_INVALID, f"parameter name must be str, got {type(name).__name__}")
        key = name.lower()
        if key not in AC.PARAM_BITS:
            raise SwgAdjUnsupportedError(AC.E_UNSUPPORTED, f"unknown parameter {name!r}")
        if key in seen:
            raise SwgAdjInvalidError(AC.E_INVALID, f"duplicate parameter {key!r}")
        seen.add(key)
        ordered.append(key)
        mask |= AC.PARAM_BITS[key]
    return mask, tuple(ordered)


def _resolve_stream(stream, backend_int, what):
    """Canonical stream resolution (resolved ONCE; attribute order matches dlpack.dlpack_stream).

    Returns (c_stream_handle, dlpack_stream_int). Refuses explicit 0 on CUDA as ambiguous.
    """
    if stream is None:
        return 0, LEGACY_STREAM
    raw = stream
    if isinstance(raw, bool):
        raise SwgAdjInvalidError(AC.E_INVALID, f"{what}: bool is not a valid stream handle")
    if not isinstance(raw, (int, np.integer)):
        for attr in ("handle", "cuda_stream", "ptr"):
            if hasattr(raw, attr):
                raw = getattr(raw, attr)
                break
        if isinstance(raw, bool):
            raise SwgAdjInvalidError(AC.E_INVALID, f"{what}: bool is not a valid stream handle")
        if not isinstance(raw, (int, np.integer)):
            raise SwgAdjInvalidError(AC.E_INVALID, f"{what}: invalid stream object {type(stream).__name__}")
    val = int(raw)
    if val < 0 or val > _UINTPTR_MAX:
        raise SwgAdjInvalidError(AC.E_INVALID, f"{what}: stream handle {val} out of uintptr_t range")
    if val == 0 and backend_int == AC.BACKEND_CUDA:
        raise SwgAdjInvalidError(
            AC.E_INVALID,
            f"{what}: explicit stream=0 is ambiguous for CUDA; pass None (legacy default) or a non-zero stream handle",
        )
    dl_s = LEGACY_STREAM if val == 0 else val
    return val, dl_s


def _normalize_buffer_dict(buf_dict, *, what, valid_bits, upper, expected_names=None):
    if not isinstance(buf_dict, dict):
        raise SwgAdjInvalidError(AC.E_INVALID, f"{what} must be a dict")
    norm = {}
    ordered = []
    for raw_k, v in buf_dict.items():
        if type(raw_k) is not str:
            raise SwgAdjInvalidError(AC.E_INVALID, f"{what} key must be str, got {type(raw_k).__name__}")
        key = raw_k.upper() if upper else raw_k.lower()
        if key not in valid_bits:
            raise SwgAdjUnsupportedError(AC.E_UNSUPPORTED, f"{what}: unknown key {raw_k!r}")
        if key in norm:
            raise SwgAdjInvalidError(AC.E_INVALID, f"{what}: duplicate key {key!r}")
        if expected_names is not None and key not in expected_names:
            raise SwgAdjInvalidError(AC.E_INVALID, f"{what}: unexpected key {key!r} (expected {list(expected_names)})")
        norm[key] = v
        ordered.append(key)
    return norm, tuple(ordered)


def _checked_span(ptr, shape, itemsize, mem_kind, device_id, name):
    """Validate pointer alignment, positive dimensions, int64 numel, and non-overflowing byte span."""
    if ptr <= 0 or ptr > _UINTPTR_MAX:
        raise SwgAdjInvalidError(AC.E_INVALID, f"{name}: invalid data pointer {ptr:#x}")
    if (ptr % itemsize) != 0:
        raise SwgAdjInvalidError(
            AC.E_INVALID,
            f"{name}: misaligned data pointer {ptr:#x} for {itemsize}-byte element type",
        )
    if len(shape) < 1 or len(shape) > AC.SWG_ADJ_MAX_DIMS:
        raise SwgAdjInvalidError(AC.E_INVALID, f"{name}: ndim {len(shape)} outside 1..{AC.SWG_ADJ_MAX_DIMS}")
    numel = 1
    for i, s in enumerate(shape):
        sv = int(s)
        if sv <= 0:
            raise SwgAdjInvalidError(AC.E_INVALID, f"{name}: dimension {i} must be > 0, got {sv}")
        if sv > _I64_MAX // numel:
            raise SwgAdjInvalidError(AC.E_INVALID, f"{name}: shape {shape} overflows int64 numel")
        numel *= sv
    if numel > (_UINTPTR_MAX + 1) // itemsize:
        raise SwgAdjInvalidError(AC.E_INVALID, f"{name}: tensor byte size overflows address space")
    nbytes = numel * itemsize
    end = ptr + nbytes
    if end > _UINTPTR_MAX + 1:
        raise SwgAdjInvalidError(AC.E_INVALID, f"{name}: address span [{ptr:#x}, {end:#x}) overflows uintptr_t")
    return (mem_kind, device_id, ptr, end, numel, name)


def _spans_same_space(a, b):
    if a[0] in _HOST_MEM_KINDS and b[0] in _HOST_MEM_KINDS:
        return True
    return a[0] == b[0] and a[1] == b[1]


def _check_no_unsafe_overlap(write_spans, read_spans):
    for i in range(len(write_spans)):
        wa = write_spans[i]
        for j in range(i + 1, len(write_spans)):
            wb = write_spans[j]
            if _spans_same_space(wa, wb) and wa[2] < wb[3] and wb[2] < wa[3]:
                raise SwgAdjInvalidError(
                    AC.E_INVALID,
                    f"overlapping write buffers {wa[5]} [{wa[2]:#x},{wa[3]:#x}) and {wb[5]} [{wb[2]:#x},{wb[3]:#x})",
                )
    for ws in write_spans:
        for rs in read_spans:
            if _spans_same_space(ws, rs) and ws[2] < rs[3] and rs[2] < ws[3]:
                raise SwgAdjInvalidError(
                    AC.E_INVALID,
                    f"unsafe input/output buffer overlap between {rs[5]} [{rs[2]:#x},{rs[3]:#x}) "
                    f"and {ws[5]} [{ws[2]:#x},{ws[3]:#x})",
                )


def _is_provably_writable_buffer_owner(owner, ptr, end, _depth=0):
    """Return True iff Buffer.owner proves writable, uncopied backing storage CONTAINING [ptr, end) (A2 + O1).

    Strict positive allow-list only: rejects ctypes.c_void_p, ctypes.Array, PyCapsule, None,
    spoofed classes, and unrelated owners whose memory extent does not contain [ptr, end).
    """
    if _depth > 4 or ptr <= 0 or end <= ptr:
        return False
    if isinstance(owner, np.ndarray):
        if not bool(owner.flags.writeable) or int(owner.nbytes) <= 0:
            return False
        if not (owner.flags.c_contiguous or owner.flags.f_contiguous):
            return False
        low_i = int(owner.ctypes.data)
        return low_i <= ptr and end <= low_i + int(owner.nbytes)
    if isinstance(owner, memoryview):
        if bool(owner.readonly) or int(owner.nbytes) <= 0:
            return False
        if not (owner.c_contiguous or owner.f_contiguous):
            return False
        base = owner.obj
        hops = 0
        while isinstance(base, memoryview) and hops < 4:
            if bool(base.readonly):
                return False
            base = base.obj
            hops += 1
        if isinstance(base, memoryview):
            return False
        if isinstance(base, np.ndarray) and not bool(base.flags.writeable):
            return False
        try:
            low_i = C.addressof((C.c_char * int(owner.nbytes)).from_buffer(owner))
        except (TypeError, ValueError, BufferError):
            return False
        return low_i <= ptr and end <= low_i + int(owner.nbytes)
    if isinstance(owner, bytearray):
        n = len(owner)
        if n <= 0:
            return False
        low_i = C.addressof((C.c_char * n).from_buffer(owner))
        return low_i <= ptr and end <= low_i + n
    if isinstance(owner, Buffer):
        if getattr(owner, "_swg_read_only", False) or getattr(owner, "_swg_copied", False):
            return False
        o_ptr = int(owner.ptr)
        o_nbytes = int(owner.nbytes)
        if o_ptr <= 0 or o_nbytes <= 0 or ptr < o_ptr or end > o_ptr + o_nbytes:
            return False
        return _is_provably_writable_buffer_owner(owner.owner, ptr, end, _depth=_depth + 1)
    mod = getattr(type(owner), "__module__", "")
    name = type(owner).__name__
    if mod in ("swg_batch.engine", "swg_batch.roi") and name in ("_NativeBatch", "_Native"):
        return True
    return False


def _import_dlpack_strict(obj, name, *, backend_int, dl_stream, writable):
    """Zero-copy DLPack consumer honoring versioned READ_ONLY / IS_COPIED flags and copy=False."""
    if isinstance(obj, Buffer):
        if writable:
            if getattr(obj, "_swg_read_only", False) or getattr(obj, "_swg_copied", False):
                raise SwgAdjInvalidError(AC.E_INVALID, f"{name}: Buffer is read-only or copied")
            if obj.dtype not in _DTYPE_TO_C:
                raise SwgAdjInvalidError(AC.E_INVALID, f"{name}: DLPack dtype must be float32 or float64, got {obj.dtype}")
            mem_k = _DLDEV_TO_MEM.get(obj.device_type)
            if mem_k is None:
                raise SwgAdjUnsupportedError(AC.E_UNSUPPORTED, f"{name}: unsupported DLPack device_type {obj.device_type}")
            b_span = _checked_span(
                int(obj.ptr),
                tuple(int(s) for s in obj.shape),
                obj.dtype.itemsize,
                mem_k,
                int(obj.device_id),
                name,
            )
            if not _is_provably_writable_buffer_owner(obj.owner, b_span[2], b_span[3]):
                raise SwgAdjInvalidError(
                    AC.E_INVALID,
                    f"{name}: Buffer owner ({type(obj.owner).__name__}) is read-only, unverifiable, or does not "
                    f"contain tensor span [{b_span[2]:#x}, {b_span[3]:#x}); pass a writable numpy array, "
                    f"writable memoryview/Buffer covering the span, or versioned DLPack producer",
                )
        return obj

    if not hasattr(obj, "__dlpack__"):
        raise SwgAdjInvalidError(
            AC.E_INVALID,
            f"{name}: expected numpy.ndarray, swg_batch.dlpack.Buffer, or DLPack producer, got {type(obj).__name__}",
        )

    dev = obj.__dlpack_device__() if hasattr(obj, "__dlpack_device__") else None
    is_cuda_prod = dev is not None and int(dev[0]) == kDLCUDA
    kw = {"max_version": (DLPACK_MAJOR, DLPACK_MINOR)}
    if is_cuda_prod:
        kw["stream"] = dl_stream
    if writable:
        kw["copy"] = False
        try:
            cap = obj.__dlpack__(**kw)
        except (TypeError, BufferError) as exc:
            raise SwgAdjInvalidError(
                AC.E_INVALID,
                f"{name}: DLPack write destination must support versioned max_version=(1,0) and copy=False ({exc})",
            ) from None
    else:
        try:
            cap = obj.__dlpack__(**kw)
        except TypeError:
            kw.pop("max_version", None)
            cap = obj.__dlpack__(**kw)

    cap_name = _dl_api.PyCapsule_GetName(cap)
    if cap_name == b"dltensor_versioned":
        mt = C.cast(_dl_api.PyCapsule_GetPointer(cap, cap_name), C.POINTER(DLManagedTensorVersioned))
        if mt.contents.version.major != DLPACK_MAJOR:
            raise SwgAdjInvalidError(
                AC.E_INVALID,
                f"{name}: unsupported DLPack major version {mt.contents.version.major}",
            )
        flags = int(mt.contents.flags)
        if writable:
            if (flags & DLPACK_FLAG_READ_ONLY) != 0:
                raise SwgAdjInvalidError(
                    AC.E_INVALID,
                    f"{name}: read-only DLPack destination refused (DLPACK_FLAG_BITMASK_READ_ONLY)",
                )
            if (flags & DLPACK_FLAG_IS_COPIED) != 0:
                raise SwgAdjInvalidError(
                    AC.E_INVALID,
                    f"{name}: copied DLPack destination refused (DLPACK_FLAG_BITMASK_IS_COPIED)",
                )
        t = mt.contents.dl_tensor
        used = b"used_dltensor_versioned"
    elif cap_name == b"dltensor":
        if writable:
            raise SwgAdjInvalidError(
                AC.E_INVALID,
                f"{name}: legacy unversioned DLPack capsule cannot prove writable/uncopied destination",
            )
        mt = C.cast(_dl_api.PyCapsule_GetPointer(cap, cap_name), C.POINTER(DLManagedTensor))
        t = mt.contents.dl_tensor
        used = b"used_dltensor"
    else:
        raise SwgAdjInvalidError(AC.E_INVALID, f"{name}: object did not return a valid DLPack capsule ({cap_name!r})")

    dt = _RDTYPES.get((t.dtype.code, t.dtype.bits))
    if dt is None or t.dtype.lanes != 1 or dt not in _DTYPE_TO_C:
        raise SwgAdjInvalidError(
            AC.E_INVALID,
            f"{name}: unsupported DLPack dtype (code={t.dtype.code}, bits={t.dtype.bits}, lanes={t.dtype.lanes})",
        )
    if t.ndim < 1 or t.ndim > AC.SWG_ADJ_MAX_DIMS:
        raise SwgAdjInvalidError(AC.E_INVALID, f"{name}: DLPack ndim {t.ndim} outside 1..{AC.SWG_ADJ_MAX_DIMS}")
    shape = tuple(int(t.shape[i]) for i in range(t.ndim))
    if any(s <= 0 for s in shape):
        raise SwgAdjInvalidError(AC.E_INVALID, f"{name}: DLPack shape {shape} has non-positive dimension")
    if t.strides:
        expect = 1
        for i in reversed(range(t.ndim)):
            if shape[i] != 1 and int(t.strides[i]) != expect:
                raise SwgAdjInvalidError(AC.E_INVALID, f"{name}: non-compact DLPack tensor strides not supported")
            expect *= shape[i]
    if t.device.device_type == kDLCUDA and not is_cuda_prod:
        raise SwgAdjInvalidError(AC.E_INVALID, f"{name}: CUDA DLPack producer missing __dlpack_device__ stream contract")

    base_data = int(t.data or 0)
    byte_off = int(t.byte_offset)
    if base_data <= 0 or byte_off < 0 or base_data + byte_off > _UINTPTR_MAX:
        raise SwgAdjInvalidError(AC.E_INVALID, f"{name}: invalid DLPack data pointer/byte_offset")
    ptr = base_data + byte_off

    ready = None
    if is_cuda_prod:
        def ready(s, c=dl_stream):
            stream_order(s, c)

    if _dl_api.PyCapsule_SetName(cap, used) != 0:
        raise SwgAdjInternalError(AC.E_INTERNAL, f"{name}: failed to mark DLPack capsule consumed")
    deleter = mt.contents.deleter

    def release(mt=mt, deleter=deleter):
        if deleter:
            deleter(mt)

    return Buffer(ptr, shape, dt, t.device.device_type, int(t.device.device_id), owner=cap, release=release, ready=ready)


@dataclass(frozen=True)
class AdjointPlan:
    backend: str
    mode: str
    k_mode: str
    checkpoint_policy: str
    checkpoint_slots: int
    fits_vram: bool
    n_points: int
    n_roi: int
    n_bc_points: int
    mdc: int
    msc: int
    batch_size: int
    n_groups: int
    max_iterations: int
    varfr: bool
    varwi: bool
    device_bytes: int
    host_pinned_bytes: int
    workspace_bytes: int
    forward_arena_bytes: int
    checkpoint_bytes: int
    bar_bytes: int

    @classmethod
    def _from_c(cls, p):
        return cls(
            backend=AC.BACKEND_NAMES.get(p.backend, str(p.backend)),
            mode=AC.MODE_NAMES.get(p.mode, str(p.mode)),
            k_mode=AC.K_MODE_NAMES.get(p.k_mode, str(p.k_mode)),
            checkpoint_policy=AC.CKPT_POLICY_NAMES.get(p.checkpoint_policy, str(p.checkpoint_policy)),
            checkpoint_slots=int(p.checkpoint_slots),
            fits_vram=bool(p.fits_vram),
            n_points=int(p.n_points),
            n_roi=int(p.n_roi),
            n_bc_points=int(p.n_bc_points),
            mdc=int(p.mdc),
            msc=int(p.msc),
            batch_size=int(p.batch_size),
            n_groups=int(p.n_groups),
            max_iterations=int(p.max_iterations),
            varfr=bool(p.varfr),
            varwi=bool(p.varwi),
            device_bytes=int(p.device_bytes),
            host_pinned_bytes=int(p.host_pinned_bytes),
            workspace_bytes=int(p.workspace_bytes),
            forward_arena_bytes=int(p.forward_arena_bytes),
            checkpoint_bytes=int(p.checkpoint_bytes),
            bar_bytes=int(p.bar_bytes),
        )

    def to_dict(self):
        return {
            "backend": self.backend,
            "mode": self.mode,
            "k_mode": self.k_mode,
            "checkpoint_policy": self.checkpoint_policy,
            "checkpoint_slots": self.checkpoint_slots,
            "fits_vram": self.fits_vram,
            "n_points": self.n_points,
            "n_roi": self.n_roi,
            "n_bc_points": self.n_bc_points,
            "mdc": self.mdc,
            "msc": self.msc,
            "batch_size": self.batch_size,
            "n_groups": self.n_groups,
            "max_iterations": self.max_iterations,
            "varfr": self.varfr,
            "varwi": self.varwi,
            "device_bytes": self.device_bytes,
            "host_pinned_bytes": self.host_pinned_bytes,
            "workspace_bytes": self.workspace_bytes,
            "forward_arena_bytes": self.forward_arena_bytes,
            "checkpoint_bytes": self.checkpoint_bytes,
            "bar_bytes": self.bar_bytes,
        }


@dataclass(frozen=True)
class AdjointReceipt:
    status: int
    status_name: str
    mode_requested: str
    mode_executed: str
    k_executed: int
    silent_fallback_occurred: bool
    ift_matvecs: int
    ift_passes: int
    ift_branches_unchanged: bool
    ift_converged: bool
    g4_terminal_zero: bool
    g4_action_weighted_ratio: float
    g4_raw_max_cotangent: float
    max_delta_diag_ratio: float
    ift_residual: float
    ift_defect_max: float
    tail_increment_ratio: float
    n_delta_nonfinite: int
    n_delta_clamped: int
    n_pivot_guards: int
    n_singularity_guards: int
    n_floor_dcta: int
    n_floor_dia: int
    n_floor_wcap: int
    n_philim_clamps: int
    n_madsen_limits: int
    n_replay_mismatches: int
    ift_clamps_total: int
    ift_windp3_clamps: int
    n_dir_dspr_illcond: int
    stream_handle_observed: int
    detail: str

    @classmethod
    def _from_c(cls, r):
        return cls(
            status=int(r.status),
            status_name=AC.STATUS_NAMES.get(int(r.status), str(int(r.status))),
            mode_requested=AC.MODE_NAMES.get(int(r.mode_requested), str(int(r.mode_requested))),
            mode_executed=AC.MODE_NAMES.get(int(r.mode_executed), str(int(r.mode_executed))),
            k_executed=int(r.k_executed),
            silent_fallback_occurred=bool(r.silent_fallback_occurred),
            ift_matvecs=int(r.ift_matvecs),
            ift_passes=int(r.ift_passes),
            ift_branches_unchanged=bool(r.ift_branches_unchanged),
            ift_converged=bool(r.ift_converged),
            g4_terminal_zero=bool(r.g4_terminal_zero),
            g4_action_weighted_ratio=float(r.g4_action_weighted_ratio),
            g4_raw_max_cotangent=float(r.g4_raw_max_cotangent),
            max_delta_diag_ratio=float(r.max_delta_diag_ratio),
            ift_residual=float(r.ift_residual),
            ift_defect_max=float(r.ift_defect_max),
            tail_increment_ratio=float(r.tail_increment_ratio),
            n_delta_nonfinite=int(r.n_delta_nonfinite),
            n_delta_clamped=int(r.n_delta_clamped),
            n_pivot_guards=int(r.n_pivot_guards),
            n_singularity_guards=int(r.n_singularity_guards),
            n_floor_dcta=int(r.n_floor_dcta),
            n_floor_dia=int(r.n_floor_dia),
            n_floor_wcap=int(r.n_floor_wcap),
            n_philim_clamps=int(r.n_philim_clamps),
            n_madsen_limits=int(r.n_madsen_limits),
            n_replay_mismatches=int(r.n_replay_mismatches),
            ift_clamps_total=int(r.ift_clamps_total),
            ift_windp3_clamps=int(r.ift_windp3_clamps),
            n_dir_dspr_illcond=int(r.n_dir_dspr_illcond),
            stream_handle_observed=int(r.stream_handle_observed),
            detail=r.detail.decode("utf-8", errors="replace"),
        )

    def to_dict(self):
        return {
            "status": self.status,
            "status_name": self.status_name,
            "mode_requested": self.mode_requested,
            "mode_executed": self.mode_executed,
            "k_executed": self.k_executed,
            "silent_fallback_occurred": self.silent_fallback_occurred,
            "ift_matvecs": self.ift_matvecs,
            "ift_passes": self.ift_passes,
            "ift_branches_unchanged": self.ift_branches_unchanged,
            "ift_converged": self.ift_converged,
            "g4_terminal_zero": self.g4_terminal_zero,
            "g4_action_weighted_ratio": self.g4_action_weighted_ratio,
            "g4_raw_max_cotangent": self.g4_raw_max_cotangent,
            "max_delta_diag_ratio": self.max_delta_diag_ratio,
            "ift_residual": self.ift_residual,
            "ift_defect_max": self.ift_defect_max,
            "tail_increment_ratio": self.tail_increment_ratio,
            "n_delta_nonfinite": self.n_delta_nonfinite,
            "n_delta_clamped": self.n_delta_clamped,
            "n_pivot_guards": self.n_pivot_guards,
            "n_singularity_guards": self.n_singularity_guards,
            "n_floor_dcta": self.n_floor_dcta,
            "n_floor_dia": self.n_floor_dia,
            "n_floor_wcap": self.n_floor_wcap,
            "n_philim_clamps": self.n_philim_clamps,
            "n_madsen_limits": self.n_madsen_limits,
            "n_replay_mismatches": self.n_replay_mismatches,
            "ift_clamps_total": self.ift_clamps_total,
            "ift_windp3_clamps": self.ift_windp3_clamps,
            "n_dir_dspr_illcond": self.n_dir_dspr_illcond,
            "stream_handle_observed": self.stream_handle_observed,
            "detail": self.detail,
        }


class AdjointLease:
    """Immutable lease handle for a recorded forward pass. Must be released before destroying its AdjointEngine."""

    __slots__ = (
        "_engine",
        "_handle",
        "_released",
        "_lease_id",
        "_mode",
        "_batch_size",
        "_n_groups",
        "_param_mask",
        "_obs_mask",
        "_param_meta",
        "_obs_meta",
        "_forward_receipt",
    )

    def __init__(self, engine, handle, *, mode, batch_size, n_groups, param_mask, obs_mask,
                 param_meta, obs_meta, forward_receipt):
        object.__setattr__(self, "_engine", engine)
        object.__setattr__(self, "_handle", int(handle))
        object.__setattr__(self, "_released", False)
        object.__setattr__(self, "_lease_id", _alloc_lease_id())
        object.__setattr__(self, "_mode", mode)
        object.__setattr__(self, "_batch_size", int(batch_size))
        object.__setattr__(self, "_n_groups", int(n_groups))
        object.__setattr__(self, "_param_mask", int(param_mask))
        object.__setattr__(self, "_obs_mask", int(obs_mask))
        object.__setattr__(self, "_param_meta", dict(param_meta))
        object.__setattr__(self, "_obs_meta", dict(obs_meta))
        object.__setattr__(self, "_forward_receipt", forward_receipt)

    def __setattr__(self, name, value):
        raise AttributeError("AdjointLease is immutable")

    def __delattr__(self, name):
        raise AttributeError("AdjointLease is immutable")

    @property
    def lease_id(self):
        return self._lease_id

    @property
    def mode(self):
        return self._mode

    @property
    def batch_size(self):
        return self._batch_size

    @property
    def n_groups(self):
        return self._n_groups

    @property
    def param_mask(self):
        return self._param_mask

    @property
    def obs_mask(self):
        return self._obs_mask

    @property
    def released(self):
        return self._released

    @property
    def forward_receipt(self):
        return self._forward_receipt

    def _mark_released(self):
        object.__setattr__(self, "_released", True)
        object.__setattr__(self, "_handle", 0)

    def release(self):
        self._engine.release(self)

    def __enter__(self):
        if self._released:
            raise SwgAdjLeaseError(AC.E_LEASE, "cannot enter an already-released AdjointLease")
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if not self._released:
            self.release()
        return False


def _build_config(L, *, mode, backend, capsule_path, batch_size, n_groups, checkpoint_policy,
                  checkpoint_slots, device_id, max_iterations, observables, params, roi_nodes,
                  icond, iquad, iwind, vram_budget_bytes, host_budget_bytes, mxc, myc, mdc, msc,
                  k_mode="natural", varfr=False, varwi=False, bc_nodes=None):
    cfg = AC.SwgAdjConfig()
    st = int(L.swg_adj_default_config(C.byref(cfg), C.sizeof(AC.SwgAdjConfig)))
    AC.check_status(L, st, "swg_adj_default_config")

    m_int = _parse_mode(mode)
    km_int = _parse_k_mode(k_mode)
    b_int = _parse_backend(backend)
    cp_int = _parse_ckpt_policy(checkpoint_policy)
    bs = _checked_i32(batch_size, "batch_size")
    ng = bs if n_groups is None else _checked_i32(n_groups, "n_groups")
    cs = _checked_i32(checkpoint_slots, "checkpoint_slots")
    dev = _checked_i32(device_id, "device_id")
    kmax = _checked_i32(max_iterations, "max_iterations")
    ic = _checked_i32(icond, "icond")
    iq = _checked_i32(iquad, "iquad")
    iw = _checked_i32(iwind, "iwind")
    vf = _exact_u8_flag(varfr, "varfr")
    vw = _exact_u8_flag(varwi, "varwi")
    vbud = _checked_u64(vram_budget_bytes, "vram_budget_bytes")
    hbud = _checked_u64(host_budget_bytes, "host_budget_bytes")
    mxc_i = _checked_i32(mxc, "mxc")
    myc_i = _checked_i32(myc, "myc")
    mdc_i = _checked_i32(mdc, "mdc")
    msc_i = _checked_i32(msc, "msc")

    obs_mask, obs_names = _parse_obs_mask(observables)
    param_mask, param_names = _parse_param_mask(params)

    keep = []
    cap_bytes = None
    if capsule_path is not None:
        cap_bytes = os.fsencode(capsule_path)
        if b"\x00" in cap_bytes:
            raise SwgAdjInvalidError(AC.E_INVALID, "capsule_path must not contain embedded NUL bytes")
        keep.append(cap_bytes)

    roi_arr = None
    n_roi = 0
    if roi_nodes is not None:
        roi_arr = _exact_i32_array(roi_nodes, "roi_nodes")
        keep.append(roi_arr)
        n_roi = int(roi_arr.size)

    bc_arr = None
    n_bc = 0
    if bc_nodes is not None:
        bc_arr = _exact_i32_array(bc_nodes, "bc_nodes")
        keep.append(bc_arr)
        n_bc = int(bc_arr.size)

    cfg.backend = b_int
    cfg.mode = m_int
    cfg.k_mode = km_int
    cfg.checkpoint_policy = cp_int
    cfg.checkpoint_slots = cs
    cfg.batch_size = bs
    cfg.n_groups = ng
    cfg.device_id = dev
    cfg.max_iterations = kmax
    cfg.obs_mask = obs_mask
    cfg.param_mask = param_mask
    cfg.n_roi = n_roi
    cfg.n_bc_points = n_bc
    cfg.icond = ic
    cfg.iquad = iq
    cfg.iwind = iw
    cfg.flags = 0
    cfg.varfr = vf
    cfg.varwi = vw
    cfg.reserved_u8[0] = 0
    cfg.reserved_u8[1] = 0
    cfg.reserved0 = 0
    cfg.mxc = mxc_i
    cfg.myc = myc_i
    cfg.mdc = mdc_i
    cfg.msc = msc_i
    cfg.vram_budget_bytes = vbud
    cfg.host_budget_bytes = hbud
    cfg.capsule_path = cap_bytes
    cfg.roi_nodes = roi_arr.ctypes.data_as(C.POINTER(C.c_int32)) if roi_arr is not None else None
    cfg.bc_nodes = bc_arr.ctypes.data_as(C.POINTER(C.c_int32)) if bc_arr is not None else None
    return cfg, keep, obs_names, param_names


def _make_tensor_view(obj, name, *, backend_int, device_id, dl_stream, keep, host_views, readies, writable=False):
    """Wrap a NumPy ndarray, swg_batch.dlpack.Buffer, or DLPack producer into SwgAdjTensorView (zero-copy)."""
    if isinstance(obj, np.ndarray):
        if backend_int == AC.BACKEND_CUDA:
            raise SwgAdjInvalidError(AC.E_INVALID, f"{name}: CUDA backend requires device DLPack Buffer, got numpy.ndarray")
        if not obj.flags.c_contiguous:
            raise SwgAdjInvalidError(AC.E_INVALID, f"{name}: numpy array must be C-contiguous (zero-copy required)")
        if writable and not obj.flags.writeable:
            raise SwgAdjInvalidError(AC.E_INVALID, f"{name}: output numpy array must be writeable")
        if obj.dtype not in _DTYPE_TO_C:
            raise SwgAdjInvalidError(AC.E_INVALID, f"{name}: dtype must be float32 or float64, got {obj.dtype}")
        shape = tuple(int(s) for s in obj.shape)
        dt = obj.dtype
        ptr = int(obj.ctypes.data)
        mem_kind = AC.MEM_HOST
        dev_id = 0
        span = _checked_span(ptr, shape, dt.itemsize, mem_kind, dev_id, name)
        keep.append(obj)
        host_views.append((name, obj))
    else:
        buf = _import_dlpack_strict(
            obj,
            name,
            backend_int=backend_int,
            dl_stream=dl_stream,
            writable=writable,
        )
        keep.append(buf)
        if buf.dtype not in _DTYPE_TO_C:
            raise SwgAdjInvalidError(AC.E_INVALID, f"{name}: DLPack dtype must be float32 or float64, got {buf.dtype}")
        mem_kind = _DLDEV_TO_MEM.get(buf.device_type)
        if mem_kind is None:
            raise SwgAdjUnsupportedError(AC.E_UNSUPPORTED, f"{name}: unsupported DLPack device_type {buf.device_type}")
        if backend_int == AC.BACKEND_CPU and mem_kind == AC.MEM_CUDA:
            raise SwgAdjInvalidError(AC.E_INVALID, f"{name}: CPU backend refused CUDA device Buffer")
        if backend_int == AC.BACKEND_CUDA:
            if mem_kind != AC.MEM_CUDA:
                raise SwgAdjInvalidError(AC.E_INVALID, f"{name}: CUDA backend requires kDLCUDA Buffer")
            if buf.device_id != device_id:
                raise SwgAdjInvalidError(
                    AC.E_INVALID,
                    f"{name}: CUDA Buffer on device {buf.device_id} != engine device {device_id}",
                )
            if buf._ready is not None:
                readies.append(buf._ready)
        shape = tuple(int(s) for s in buf.shape)
        dt = buf.dtype
        ptr = int(buf.ptr)
        dev_id = int(buf.device_id)
        span = _checked_span(ptr, shape, dt.itemsize, mem_kind, dev_id, name)
        if backend_int == AC.BACKEND_CPU:
            # Zero-copy NumPy view of validated host Buffer for finiteness / zero-on-error verification
            arr_type = (C.c_float if dt == np.float32 else C.c_double) * int(span[4])
            view_arr = np.ctypeslib.as_array(arr_type.from_address(ptr)).reshape(shape)
            host_views.append((name, view_arr))

    v = AC.SwgAdjTensorView()
    v.struct_size = C.sizeof(AC.SwgAdjTensorView)
    v.abi_version = SWG_ADJ_ABI_VERSION
    v.dtype = _DTYPE_TO_C[dt]
    v.mem_kind = mem_kind
    v.device_id = dev_id
    v.ndim = len(shape)
    v.reserved0 = 0
    v.data_ptr = ptr
    for i in range(AC.SWG_ADJ_MAX_DIMS):
        v.shape[i] = shape[i] if i < len(shape) else 0
    v.numel = span[4]
    return v, (shape, dt, mem_kind, dev_id), span


def _zero_host_views(host_views):
    for _, arr in host_views:
        arr.fill(0)


def _any_nonzero_host_views(host_views):
    for name, arr in host_views:
        if arr.view(np.uint8).any():
            return name
    return None


def _publish_cuda_write_completed(buf_dict):
    """After synchronous swg_adj_wait completion, clear stale pre-write _ready hooks so re-export is
    independent of engine lifetime (A5)."""
    for obuf in buf_dict.values():
        if isinstance(obuf, Buffer) and obuf.device_type == kDLCUDA:
            obuf._ready = None


class AdjointEngine:
    """Persistent differentiable SWAN engine over libswg_adjoint.so."""

    @classmethod
    def plan_config(cls, *, mode="discrete", backend="cpu", capsule_path=None, batch_size=1, n_groups=None,
                    checkpoint_policy="full_tape", checkpoint_slots=0, device_id=0, max_iterations=0,
                    observables=("HS",), params=("depth",), roi_nodes=None, icond=0, iquad=-1, iwind=-1,
                    vram_budget_bytes=0, host_budget_bytes=0, mxc=0, myc=0, mdc=0, msc=0,
                    k_mode="natural", varfr=False, varwi=False, bc_nodes=None, lib_path=None):
        """Compute exact VRAM/host/workspace plan BEFORE allocating an engine."""
        L = AC.load_library(lib_path=lib_path)
        cfg, keep, _, _ = _build_config(
            L,
            mode=mode,
            backend=backend,
            capsule_path=capsule_path,
            batch_size=batch_size,
            n_groups=n_groups,
            checkpoint_policy=checkpoint_policy,
            checkpoint_slots=checkpoint_slots,
            device_id=device_id,
            max_iterations=max_iterations,
            observables=observables,
            params=params,
            roi_nodes=roi_nodes,
            icond=icond,
            iquad=iquad,
            iwind=iwind,
            vram_budget_bytes=vram_budget_bytes,
            host_budget_bytes=host_budget_bytes,
            mxc=mxc,
            myc=myc,
            mdc=mdc,
            msc=msc,
            k_mode=k_mode,
            varfr=varfr,
            varwi=varwi,
            bc_nodes=bc_nodes,
        )
        p = AC.init_plan_struct()
        st = int(L.swg_adj_plan(C.byref(cfg), C.byref(p)))
        del keep
        AC.check_status(L, st, "swg_adj_plan")
        return AdjointPlan._from_c(p)

    def __init__(self, *, mode="discrete", backend="cpu", capsule_path=None, batch_size=1, n_groups=None,
                 checkpoint_policy="full_tape", checkpoint_slots=0, device_id=0, max_iterations=0,
                 observables=("HS",), params=("depth",), roi_nodes=None, icond=0, iquad=-1, iwind=-1,
                 vram_budget_bytes=0, host_budget_bytes=0, mxc=0, myc=0, mdc=0, msc=0,
                 k_mode="natural", varfr=False, varwi=False, bc_nodes=None, lib_path=None):
        self._lib = AC.load_library(lib_path=lib_path)
        self._lock = threading.RLock()
        self._in_flight = 0
        self._pinned_leases = {}
        self._unwaited_owners = {}
        self._handle = 0
        self._live_leases = set()
        cfg, keep, obs_names, param_names = _build_config(
            self._lib,
            mode=mode,
            backend=backend,
            capsule_path=capsule_path,
            batch_size=batch_size,
            n_groups=n_groups,
            checkpoint_policy=checkpoint_policy,
            checkpoint_slots=checkpoint_slots,
            device_id=device_id,
            max_iterations=max_iterations,
            observables=observables,
            params=params,
            roi_nodes=roi_nodes,
            icond=icond,
            iquad=iquad,
            iwind=iwind,
            vram_budget_bytes=vram_budget_bytes,
            host_budget_bytes=host_budget_bytes,
            mxc=mxc,
            myc=myc,
            mdc=mdc,
            msc=msc,
            k_mode=k_mode,
            varfr=varfr,
            varwi=varwi,
            bc_nodes=bc_nodes,
        )
        plan_c = AC.init_plan_struct()
        st_plan = int(self._lib.swg_adj_plan(C.byref(cfg), C.byref(plan_c)))
        if st_plan != AC.OK:
            del keep
            AC.check_status(self._lib, st_plan, "swg_adj_plan")

        h = C.c_void_p()
        st = int(self._lib.swg_adj_create(C.byref(cfg), C.byref(h)))
        del keep
        AC.check_status(self._lib, st, "swg_adj_create")

        self._handle = int(h.value)
        self._plan = AdjointPlan._from_c(plan_c)
        self._mode_int = int(cfg.mode)
        self._k_mode_int = int(plan_c.k_mode)
        self._backend_int = int(cfg.backend)
        self._device_id = int(cfg.device_id)
        self._obs_names = obs_names
        self._param_names = param_names
        self._obs_mask = int(cfg.obs_mask)
        self._param_mask = int(cfg.param_mask)
        self._mdc = int(self._plan.mdc)
        self._msc = int(self._plan.msc)

    @property
    def closed(self):
        return self._handle == 0

    @property
    def mode(self):
        return self._plan.mode

    @property
    def k_mode(self):
        return self._plan.k_mode

    @property
    def backend(self):
        return self._plan.backend

    @property
    def batch_size(self):
        return self._plan.batch_size

    @property
    def n_groups(self):
        return self._plan.n_groups

    @property
    def n_points(self):
        return self._plan.n_points

    @property
    def n_roi(self):
        return self._plan.n_roi

    @property
    def n_bc_points(self):
        return self._plan.n_bc_points

    @property
    def varfr(self):
        return self._plan.varfr

    @property
    def varwi(self):
        return self._plan.varwi

    @property
    def mdc(self):
        return self._plan.mdc

    @property
    def msc(self):
        return self._plan.msc

    @property
    def max_iterations(self):
        return self._plan.max_iterations

    @property
    def live_lease_count(self):
        with self._lock:
            return len(self._live_leases)

    def plan(self):
        with self._lock:
            self._require_open()
            return self._plan

    def bc_nodes(self):
        """Return the engine's distinct boundary-grid (BGRIDP) node indices in canonical first-occurrence order (P2)."""
        with self._lock:
            h = self._require_open()
            if self._in_flight > 0:
                raise SwgAdjLeaseError(
                    AC.E_LEASE,
                    "reentrant bc_nodes() refused while another operation on this AdjointEngine is in flight",
                )
            self._in_flight += 1
            try:
                cnt = C.c_uint32(0)
                st = int(self._lib.swg_adj_get_bc_nodes(h, None, 0, C.byref(cnt)))
                AC.check_status(self._lib, st, "swg_adj_get_bc_nodes(size)", engine=h)
                n_bc = int(cnt.value)
                if n_bc != self._plan.n_bc_points:
                    raise SwgAdjInternalError(
                        AC.E_INTERNAL,
                        f"swg_adj_get_bc_nodes count {n_bc} != plan.n_bc_points {self._plan.n_bc_points}",
                    )
                if n_bc == 0:
                    return np.empty((0,), dtype=np.int32)
                arr = np.empty((n_bc,), dtype=np.int32)
                cnt2 = C.c_uint32(0)
                st2 = int(
                    self._lib.swg_adj_get_bc_nodes(
                        h, arr.ctypes.data_as(C.POINTER(C.c_int32)), n_bc, C.byref(cnt2),
                    )
                )
                AC.check_status(self._lib, st2, "swg_adj_get_bc_nodes(copy)", engine=h)
                if int(cnt2.value) != n_bc:
                    raise SwgAdjInternalError(
                        AC.E_INTERNAL,
                        f"swg_adj_get_bc_nodes copy count {int(cnt2.value)} != queried {n_bc}",
                    )
                return arr
            finally:
                self._in_flight -= 1

    def _require_open(self):
        if self._handle == 0:
            raise SwgAdjLeaseError(AC.E_LEASE, "AdjointEngine is closed")
        return self._handle

    def _pin_unwaited(self, c_stream, owners):
        if owners:
            self._unwaited_owners.setdefault(int(c_stream), []).extend(owners)

    def _enqueue_scrub_on_failed_wait(self, h, entries, c_stream, keep_to_pin):
        """Pin owners under `c_stream` AND enqueue stream-ordered swg_adj_zero_buffer on every
        validated destination so same-stream recovery cannot observe non-zero gradients (A3/A5)."""
        self._pin_unwaited(c_stream, keep_to_pin)
        if h != 0 and entries:
            for entry in entries:
                self._lib.swg_adj_zero_buffer(h, C.byref(entry.view), c_stream)

    def _scrub_views(self, h, entries, host_views, c_stream, *, keep_to_pin=None):
        """Zero every validated destination buffer (host or CUDA) via C swg_adj_zero_buffer and verify
        zero + wait statuses fail-closed (A3/A5)."""
        scrub_err = None
        wait_err = None
        if h != 0 and entries:
            for entry in entries:
                st_z = int(self._lib.swg_adj_zero_buffer(h, C.byref(entry.view), c_stream))
                if st_z != AC.OK and scrub_err is None:
                    scrub_err = st_z
            if self._backend_int == AC.BACKEND_CUDA:
                st_w = int(self._lib.swg_adj_wait(h, c_stream))
                if st_w != AC.OK:
                    wait_err = st_w
                    self._pin_unwaited(c_stream, keep_to_pin)
        if host_views:
            _zero_host_views(host_views)
        if scrub_err is not None:
            raise SwgAdjInternalError(
                AC.E_INTERNAL,
                f"failed to scrub destination buffer on error (swg_adj_zero_buffer status={scrub_err})",
            )
        if wait_err is not None:
            raise SwgAdjCudaError(
                wait_err,
                f"failed to synchronize destination scrub (swg_adj_wait status={wait_err})",
            )

    def _scrub_retained_and_remaining_grads(self, grads, stream, *, retained_entries, retained_host,
                                            retained_keys, retained_keep, retained_readies=()):
        """Scrub already-retained destination views (never re-exporting single-export producers!) PLUS any
        remaining provably writable entries in `grads` not yet validated (A2/A3)."""
        try:
            c_stream, dl_stream = _resolve_stream(stream, self._backend_int, "backward(scrub)")
        except SwgAdjError:
            c_stream, dl_stream = 0, LEGACY_STREAM

        entries_all = list(retained_entries)
        host_all = list(retained_host)
        keep_extra, readies_extra = [], []

        if isinstance(grads, dict):
            for raw_k, v in grads.items():
                if type(raw_k) is str and raw_k.lower() in retained_keys:
                    continue
                try:
                    view, _, _ = _make_tensor_view(
                        v,
                        f"grads[{raw_k!r}]",
                        backend_int=self._backend_int,
                        device_id=self._device_id,
                        dl_stream=dl_stream,
                        keep=keep_extra,
                        host_views=host_all,
                        readies=readies_extra,
                        writable=True,
                    )
                except Exception:  # noqa: BLE001 (never touch read-only/unverifiable/invalid objects during scrub)
                    continue
                ent = AC.SwgAdjTaggedTensor()
                ent.struct_size = C.sizeof(AC.SwgAdjTaggedTensor)
                ent.abi_version = SWG_ADJ_ABI_VERSION
                ent.tag_bit = 0
                ent.view = view
                entries_all.append(ent)

        all_keep = list(retained_keep) + keep_extra
        wait_ok = True
        try:
            if self._backend_int == AC.BACKEND_CUDA:
                for ready in retained_readies:
                    ready(dl_stream)
                for ready in readies_extra:
                    ready(dl_stream)
            h = self._handle
            if h != 0 and entries_all:
                scrub_err = None
                for ent in entries_all:
                    st_z = int(self._lib.swg_adj_zero_buffer(h, C.byref(ent.view), c_stream))
                    if st_z != AC.OK and scrub_err is None:
                        scrub_err = st_z
                if self._backend_int == AC.BACKEND_CUDA:
                    st_w = int(self._lib.swg_adj_wait(h, c_stream))
                    if st_w != AC.OK:
                        wait_ok = False
                        self._pin_unwaited(c_stream, all_keep)
                        raise SwgAdjCudaError(
                            st_w,
                            f"failed to synchronize early-error scrub (swg_adj_wait status={st_w})",
                        )
                if scrub_err is not None:
                    raise SwgAdjInternalError(
                        AC.E_INTERNAL,
                        f"failed to scrub destination buffer on early error (status={scrub_err})",
                    )
            elif host_all:
                _zero_host_views(host_all)
        finally:
            if wait_ok:
                del keep_extra
                del all_keep

    def _verify_receipt_invariants(self, rcpt_c, rcpt, req_mode_int, expected_stream, what, *,
                                   expected_k=None, is_backward=False):
        if rcpt_c.struct_size != C.sizeof(AC.SwgAdjReceipt) or rcpt_c.abi_version != SWG_ADJ_ABI_VERSION:
            raise SwgAdjAbiError(
                AC.E_ABI_MISMATCH,
                f"{what}: SwgAdjReceipt header mismatch (size={rcpt_c.struct_size}, abi={rcpt_c.abi_version})",
                detail=rcpt.detail,
                receipt=rcpt,
            )
        if rcpt.status != AC.OK:
            raise SwgAdjInternalError(
                AC.E_INTERNAL,
                f"{what}: C call returned OK but receipt.status={rcpt.status_name} ({rcpt.status}) != SWG_ADJ_OK",
                detail=rcpt.detail,
                receipt=rcpt,
            )
        if rcpt.silent_fallback_occurred:
            raise SwgAdjInternalError(
                AC.E_INTERNAL,
                f"{what}: silent fallback occurred (forbidden by ADR-0009 §5)",
                detail=rcpt.detail,
                receipt=rcpt,
            )
        expected_mode = AC.MODE_NAMES.get(req_mode_int, str(req_mode_int))
        if rcpt.mode_requested != expected_mode:
            raise SwgAdjInternalError(
                AC.E_INTERNAL,
                f"{what}: receipt.mode_requested={rcpt.mode_requested!r} != {expected_mode!r}",
                detail=rcpt.detail,
                receipt=rcpt,
            )
        if rcpt.mode_executed != expected_mode:
            raise SwgAdjInternalError(
                AC.E_INTERNAL,
                f"{what}: mode_executed={rcpt.mode_executed!r} != requested {expected_mode!r}",
                detail=rcpt.detail,
                receipt=rcpt,
            )
        if rcpt.k_executed <= 0 or rcpt.k_executed > self._plan.max_iterations:
            raise SwgAdjInternalError(
                AC.E_INTERNAL,
                f"{what}: receipt.k_executed={rcpt.k_executed} outside 1..{self._plan.max_iterations}",
                detail=rcpt.detail,
                receipt=rcpt,
            )
        if self._k_mode_int == AC.K_FORCED and rcpt.k_executed != self._plan.max_iterations:
            raise SwgAdjInternalError(
                AC.E_INTERNAL,
                f"{what}: k_mode='forced' requires k_executed={rcpt.k_executed} == max_iterations={self._plan.max_iterations}",
                detail=rcpt.detail,
                receipt=rcpt,
            )
        if expected_k is not None and rcpt.k_executed != expected_k:
            raise SwgAdjInternalError(
                AC.E_INTERNAL,
                f"{what}: receipt.k_executed={rcpt.k_executed} != recorded forward K={expected_k}",
                detail=rcpt.detail,
                receipt=rcpt,
            )
        if rcpt.stream_handle_observed != expected_stream:
            raise SwgAdjInternalError(
                AC.E_INTERNAL,
                f"{what}: receipt.stream_handle_observed={rcpt.stream_handle_observed:#x} "
                f"!= requested {expected_stream:#x}",
                detail=rcpt.detail,
                receipt=rcpt,
            )
        if rcpt.n_delta_nonfinite > 0:
            raise SwgAdjNonFiniteError(
                AC.E_NONFINITE,
                f"{what}: n_delta_nonfinite={rcpt.n_delta_nonfinite} > 0",
                detail=rcpt.detail,
                receipt=rcpt,
            )
        if rcpt.n_pivot_guards > 0 or rcpt.n_singularity_guards > 0:
            raise SwgAdjNonDiffError(
                AC.E_NONDIFF,
                f"{what}: guard hit (pivot={rcpt.n_pivot_guards}, singularity={rcpt.n_singularity_guards})",
                detail=rcpt.detail,
                receipt=rcpt,
            )
        if rcpt.n_replay_mismatches > 0:
            raise SwgAdjInternalError(
                AC.E_INTERNAL,
                f"{what}: G1 replay mismatch count {rcpt.n_replay_mismatches} > 0",
                detail=rcpt.detail,
                receipt=rcpt,
            )
        for fname in (
            "g4_action_weighted_ratio",
            "g4_raw_max_cotangent",
            "max_delta_diag_ratio",
            "ift_residual",
            "ift_defect_max",
            "tail_increment_ratio",
        ):
            val = getattr(rcpt, fname)
            if not math.isfinite(val):
                raise SwgAdjNonFiniteError(
                    AC.E_NONFINITE,
                    f"{what}: non-finite receipt metric {fname}={val!r}",
                    detail=rcpt.detail,
                    receipt=rcpt,
                )
            if val < 0.0:
                raise SwgAdjInternalError(
                    AC.E_INTERNAL,
                    f"{what}: negative receipt metric {fname}={val!r}",
                    detail=rcpt.detail,
                    receipt=rcpt,
                )
        if (rcpt_c.ift_branches_unchanged not in (0, 1) or rcpt_c.ift_converged not in (0, 1)
                or rcpt_c.reserved0 or rcpt.n_madsen_limits):
            raise SwgAdjInternalError(AC.E_INTERNAL, f"{what}: invalid flags or Madsen guard", receipt=rcpt)
        if req_mode_int != AC.MODE_IFT and any((
                rcpt.ift_matvecs, rcpt.ift_passes, rcpt.ift_branches_unchanged, rcpt.ift_converged,
                rcpt.ift_residual, rcpt.ift_defect_max, rcpt.ift_clamps_total, rcpt.ift_windp3_clamps)):
            raise SwgAdjInternalError(AC.E_INTERNAL, f"{what}: unexpected IFT fields", receipt=rcpt)
        if not is_backward and rcpt.tail_increment_ratio:
            raise SwgAdjInternalError(AC.E_INTERNAL, f"{what}: forward tail increment", receipt=rcpt)
        if int(rcpt_c.g4_terminal_zero) not in (0, 1):
            raise SwgAdjInternalError(
                AC.E_INTERNAL,
                f"{what}: invalid g4_terminal_zero flag {int(rcpt_c.g4_terminal_zero)}",
                detail=rcpt.detail,
                receipt=rcpt,
            )
        if rcpt.g4_terminal_zero and rcpt.g4_action_weighted_ratio != 0.0:
            raise SwgAdjInternalError(
                AC.E_INTERNAL,
                f"{what}: g4_terminal_zero=True requires g4_action_weighted_ratio==0.0, got {rcpt.g4_action_weighted_ratio}",
                detail=rcpt.detail,
                receipt=rcpt,
            )
        if rcpt.g4_action_weighted_ratio > AC.G4_MAX_ACTION_WEIGHTED_RATIO:
            raise SwgAdjUnstableError(
                AC.E_UNSTABLE,
                f"{what}: g4_action_weighted_ratio={rcpt.g4_action_weighted_ratio} "
                f"exceeds ADR-0009 G4 bound {AC.G4_MAX_ACTION_WEIGHTED_RATIO}",
                detail=rcpt.detail,
                receipt=rcpt,
            )
        if req_mode_int == AC.MODE_IFT:
            bad_matvecs = (
                (rcpt.ift_matvecs <= 0 or rcpt.ift_matvecs > AC.IFT_MAX_MATVECS)
                if is_backward
                else (rcpt.ift_matvecs < 0 or rcpt.ift_matvecs > AC.IFT_MAX_MATVECS)
            )
            if (rcpt.k_executed < AC.IFT_MIN_PASSES
                    or rcpt.ift_passes < AC.IFT_MIN_PASSES
                    or rcpt.ift_defect_max > AC.IFT_MAX_DEFECT
                    or rcpt.ift_clamps_total != 0
                    or rcpt.ift_windp3_clamps != 0
                    or rcpt.n_philim_clamps != 0
                    or not rcpt.ift_branches_unchanged
                    or not rcpt.ift_converged
                    or rcpt.ift_residual > AC.IFT_MAX_RESIDUAL
                    or bad_matvecs):
                raise SwgAdjCertificateError(
                    AC.E_CERTIFICATE,
                    f"{what}: ADR-0009 §2.1 IFT certificate failed (k={rcpt.k_executed}, "
                    f"passes={rcpt.ift_passes}, defect={rcpt.ift_defect_max}, clamps_total={rcpt.ift_clamps_total}, "
                    f"windp3_clamps={rcpt.ift_windp3_clamps}, philim_clamps={rcpt.n_philim_clamps}, "
                    f"branches_unchanged={rcpt.ift_branches_unchanged}, converged={rcpt.ift_converged}, "
                    f"residual={rcpt.ift_residual}, matvecs={rcpt.ift_matvecs})",
                    detail=rcpt.detail,
                    receipt=rcpt,
                )

    def _expected_param_shape(self, pname, b_act, g_act):
        """Normative engine-matched parameter tensor shape (P1)."""
        if pname == "depth":
            return (g_act, self._plan.n_points)
        if pname == "wlev":
            return (g_act,)
        if pname == "cf":
            return (g_act, self._plan.n_points) if self._plan.varfr else (g_act,)
        if pname == "psurf":
            return (g_act, 2)
        if pname == "wind":
            return (b_act, 2, self._plan.n_points) if self._plan.varwi else (b_act, 2)
        if pname == "bc_spec":
            if self._plan.n_bc_points <= 0:
                raise SwgAdjInvalidError(
                    AC.E_INVALID,
                    "bc_spec requires n_bc_points > 0 (engine has no BGRIDP boundary nodes)",
                )
            return (b_act, self._plan.n_bc_points, self._msc, self._mdc)
        if pname == "initial_ac2":
            return (b_act, self._plan.n_points, self._msc, self._mdc)
        raise SwgAdjUnsupportedError(AC.E_UNSUPPORTED, f"unknown parameter {pname!r}")

    def _default_output_shape(self, obs_name, b_act):
        """Normative engine-matched observable tensor shape (P1)."""
        if obs_name == "AC2":
            return (b_act, self._plan.n_points, self._msc, self._mdc)
        return (b_act, self._plan.n_roi)

    def _verify_cases(self, status, steps, count, receipt):
        if status is not None and np.any(status[:count] != AC.OK):
            raise SwgAdjInternalError(AC.E_INTERNAL, "case_status contradicts success", receipt=receipt)
        if steps is not None:
            k = steps[:count]
            if (np.any(k <= 0) or int(k.max()) != receipt.k_executed
                    or (self._k_mode_int == AC.K_FORCED and np.any(k != self._plan.max_iterations))):
                raise SwgAdjInternalError(AC.E_INTERNAL, "case_k contradicts executed K", receipt=receipt)

    def forward(self, params, *, outputs=None, observables=None, mode=None, batch_size=None, n_groups=None,
                case_groups=None, case_status=None, case_k=None, retain_lease=True, stream=None, output_dtype=None):
        """Execute forward solve; returns (outputs_dict, lease_or_None, AdjointReceipt)."""
        with self._lock:
            h = self._require_open()
            if self._in_flight > 0:
                raise SwgAdjLeaseError(
                    AC.E_LEASE,
                    "reentrant forward() refused while another operation on this AdjointEngine is in flight",
                )
            self._in_flight += 1
            keep, in_host, out_host, readies = [], [], [], []
            out_entries = []
            try:
                if not isinstance(params, dict) or not params:
                    raise SwgAdjInvalidError(AC.E_INVALID, "params must be a non-empty dict {param_name: array_or_Buffer}")
                retain = _exact_bool(retain_lease, "retain_lease")
                req_mode_int = self._mode_int if mode is None else _parse_mode(mode)
                b_act = self._plan.batch_size if batch_size is None else _checked_i32(batch_size, "batch_size")
                g_act = self._plan.n_groups if n_groups is None else _checked_i32(n_groups, "n_groups")
                if b_act < 1 or b_act > self._plan.batch_size or g_act < 1 or g_act > self._plan.n_groups or g_act > b_act:
                    raise SwgAdjInvalidError(
                        AC.E_INVALID,
                        f"invalid active batch_size={b_act} / n_groups={g_act} "
                        f"(plan B={self._plan.batch_size}, G={self._plan.n_groups})",
                    )
                s_handle, dl_stream = _resolve_stream(stream, self._backend_int, "forward")

                obs_list = self._obs_names if observables is None else observables
                obs_mask, obs_names = _parse_obs_mask(obs_list)
                if (obs_mask & ~self._obs_mask) != 0 and (obs_mask & AC.OBS_ARGMAX_MASK) == 0:
                    raise SwgAdjInvalidError(
                        AC.E_INVALID,
                        f"forward observables {obs_names} exceed engine plan obs_mask {self._obs_names}",
                    )

                read_spans, write_spans = [], []
                param_meta = {}
                param_entries = []
                param_mask = 0
                inferred_dt = None
                for raw_name, arr in params.items():
                    if type(raw_name) is not str:
                        raise SwgAdjInvalidError(AC.E_INVALID, f"parameter key must be str, got {type(raw_name).__name__}")
                    key = raw_name.lower()
                    if key not in AC.PARAM_BITS:
                        raise SwgAdjUnsupportedError(AC.E_UNSUPPORTED, f"unknown parameter {raw_name!r}")
                    bit = AC.PARAM_BITS[key]
                    if param_mask & bit:
                        raise SwgAdjInvalidError(AC.E_INVALID, f"duplicate parameter {key!r}")
                    if (bit & self._param_mask) == 0:
                        raise SwgAdjInvalidError(
                            AC.E_INVALID,
                            f"parameter {key!r} is not admitted in engine plan params {self._param_names}",
                        )
                    param_mask |= bit
                    view, meta, span = _make_tensor_view(
                        arr,
                        f"params[{key!r}]",
                        backend_int=self._backend_int,
                        device_id=self._device_id,
                        dl_stream=dl_stream,
                        keep=keep,
                        host_views=in_host,
                        readies=readies,
                        writable=False,
                    )
                    exp_shape = self._expected_param_shape(key, b_act, g_act)
                    if meta[0] != exp_shape:
                        raise SwgAdjInvalidError(
                            AC.E_INVALID,
                            f"params[{key!r}] shape {meta[0]} does not match normative shape {exp_shape}",
                        )
                    read_spans.append(span)
                    param_meta[key] = meta
                    if inferred_dt is None:
                        inferred_dt = meta[1]
                    entry = AC.SwgAdjTaggedTensor()
                    entry.struct_size = C.sizeof(AC.SwgAdjTaggedTensor)
                    entry.abi_version = SWG_ADJ_ABI_VERSION
                    entry.tag_bit = bit
                    entry.view = view
                    param_entries.append(entry)

                out_dt = np.dtype(output_dtype) if output_dtype is not None else (inferred_dt or np.dtype("float64"))
                if out_dt not in _DTYPE_TO_C:
                    raise SwgAdjInvalidError(AC.E_INVALID, f"output_dtype must be float32 or float64, got {out_dt}")

                out_dict = {}
                obs_meta = {}
                if outputs is not None:
                    norm_outputs, _ = _normalize_buffer_dict(
                        outputs,
                        what="outputs",
                        valid_bits=AC.OBS_BITS,
                        upper=True,
                        expected_names=set(obs_names),
                    )
                else:
                    norm_outputs = None

                for oname in obs_names:
                    bit = AC.OBS_BITS[oname]
                    exp_oshape = self._default_output_shape(oname, b_act)
                    if norm_outputs is not None:
                        if oname not in norm_outputs:
                            raise SwgAdjInvalidError(AC.E_INVALID, f"outputs dict missing observable {oname!r}")
                        obuf = norm_outputs[oname]
                    else:
                        if self._backend_int == AC.BACKEND_CUDA:
                            raise SwgAdjInvalidError(
                                AC.E_INVALID,
                                f"CUDA forward requires pre-allocated device Buffer in outputs[{oname!r}]",
                            )
                        obuf = np.zeros(exp_oshape, dtype=out_dt)
                    view, meta, span = _make_tensor_view(
                        obuf,
                        f"outputs[{oname!r}]",
                        backend_int=self._backend_int,
                        device_id=self._device_id,
                        dl_stream=dl_stream,
                        keep=keep,
                        host_views=out_host,
                        readies=readies,
                        writable=True,
                    )
                    if meta[0] != exp_oshape:
                        raise SwgAdjInvalidError(
                            AC.E_INVALID,
                            f"outputs[{oname!r}] shape {meta[0]} does not match normative shape {exp_oshape}",
                        )
                    entry = AC.SwgAdjTaggedTensor()
                    entry.struct_size = C.sizeof(AC.SwgAdjTaggedTensor)
                    entry.abi_version = SWG_ADJ_ABI_VERSION
                    entry.tag_bit = bit
                    entry.view = view
                    out_entries.append(entry)
                    write_spans.append(span)
                    out_dict[oname] = obuf
                    obs_meta[oname] = meta

                cg_arr = None
                if case_groups is not None:
                    cg_arr = _exact_i32_array(case_groups, "case_groups")
                    if cg_arr.size != b_act:
                        raise SwgAdjInvalidError(AC.E_INVALID, f"case_groups must have shape ({b_act},), got {cg_arr.shape}")
                    read_spans.append(_checked_span(int(cg_arr.ctypes.data), (int(cg_arr.size),), 4, AC.MEM_HOST, 0, "case_groups"))
                    keep.append(cg_arr)

                cs_arr, cs_cap = _validate_case_telemetry_array(case_status, "case_status", b_act, write_spans, keep)
                ck_arr, ck_cap = _validate_case_telemetry_array(case_k, "case_k", b_act, write_spans, keep)
                if cs_arr is not None and ck_arr is not None:
                    case_cap = min(cs_cap, ck_cap)
                else:
                    case_cap = max(cs_cap, ck_cap)

                _check_no_unsafe_overlap(write_spans, read_spans)

                if self._backend_int == AC.BACKEND_CUDA:
                    for ready in readies:
                        ready(dl_stream)

                # Re-confirm engine handle is still open after any user callbacks (__dlpack__ / ready).
                h = self._require_open()

                c_params = (AC.SwgAdjTaggedTensor * len(param_entries))(*param_entries)
                c_outputs = (AC.SwgAdjTaggedTensor * len(out_entries))(*out_entries)
                req = AC.SwgAdjForwardRequest()
                req.struct_size = C.sizeof(AC.SwgAdjForwardRequest)
                req.abi_version = SWG_ADJ_ABI_VERSION
                req.mode = req_mode_int
                req.batch_size = b_act
                req.n_groups = g_act
                req.retain_lease = 1 if retain else 0
                req.param_mask = param_mask
                req.obs_mask = obs_mask
                req.n_params = len(param_entries)
                req.n_outputs = len(out_entries)
                req.flags = 0
                req.case_capacity = case_cap
                req.reserved0 = 0
                req.stream_handle = s_handle
                req.case_groups = cg_arr.ctypes.data_as(C.POINTER(C.c_int32)) if cg_arr is not None else None
                req.params = c_params
                req.outputs = c_outputs
                req.case_status = cs_arr.ctypes.data_as(C.POINTER(C.c_int32)) if cs_arr is not None else None
                req.case_k = ck_arr.ctypes.data_as(C.POINTER(C.c_int32)) if ck_arr is not None else None

                lease_ptr = C.c_void_p()
                rcpt_c = AC.init_receipt_struct()
                st = int(
                    self._lib.swg_adj_forward(
                        h,
                        C.byref(req),
                        C.byref(lease_ptr) if retain else None,
                        C.byref(rcpt_c),
                    )
                )
                rcpt = AdjointReceipt._from_c(rcpt_c)
                if st != AC.OK:
                    if self._backend_int == AC.BACKEND_CUDA:
                        st_w = int(self._lib.swg_adj_wait(h, s_handle))
                        if st_w != AC.OK:
                            self._enqueue_scrub_on_failed_wait(h, out_entries, s_handle, keep)
                            AC.check_status(self._lib, st_w, "swg_adj_wait(forward error)", engine=h, receipt=rcpt)
                        self._scrub_views(h, out_entries, out_host, s_handle, keep_to_pin=keep)
                    else:
                        _zero_host_views(out_host)
                    del keep
                    AC.check_status(self._lib, st, "swg_adj_forward", engine=h, receipt=rcpt)

                if self._backend_int == AC.BACKEND_CUDA:
                    # Synchronize stream BEFORE releasing temporary DLPack owners in `keep` (A5 + O2).
                    st_w = int(self._lib.swg_adj_wait(h, s_handle))
                    if st_w != AC.OK:
                        self._enqueue_scrub_on_failed_wait(h, out_entries, s_handle, keep)
                        if retain and lease_ptr.value:
                            self._lib.swg_adj_release(h, lease_ptr.value)
                        AC.check_status(self._lib, st_w, "swg_adj_wait(forward)", engine=h, receipt=rcpt)

                try:
                    if (obs_mask & AC.OBS_ARGMAX_MASK) != 0:
                        raise SwgAdjNonDiffError(
                            AC.E_NONDIFF,
                            "swg_adj_forward returned OK for non-differentiable argmax observable (refused fail-closed)",
                            detail=rcpt.detail,
                            receipt=rcpt,
                        )
                    self._verify_receipt_invariants(rcpt_c, rcpt, req_mode_int, s_handle, "swg_adj_forward")
                    self._verify_cases(cs_arr, ck_arr, b_act, rcpt)
                    for oname, oarr in out_host:
                        if not np.all(np.isfinite(oarr)):
                            raise SwgAdjNonFiniteError(
                                AC.E_NONFINITE,
                                f"swg_adj_forward produced non-finite output in {oname}",
                                detail=rcpt.detail,
                                receipt=rcpt,
                            )
                    if retain and not lease_ptr.value:
                        raise SwgAdjInternalError(
                            AC.E_INTERNAL,
                            "swg_adj_forward returned OK with retain_lease=True but NULL lease handle",
                            receipt=rcpt,
                        )
                except Exception:
                    try:
                        self._scrub_views(h, out_entries, out_host, s_handle, keep_to_pin=keep)
                    finally:
                        if retain and lease_ptr.value:
                            self._lib.swg_adj_release(h, lease_ptr.value)
                    del keep
                    raise

                if self._backend_int == AC.BACKEND_CUDA:
                    _publish_cuda_write_completed(out_dict)
                del keep

                lease = None
                if retain:
                    lease = AdjointLease(
                        self,
                        int(lease_ptr.value),
                        mode=AC.MODE_NAMES[req_mode_int],
                        batch_size=b_act,
                        n_groups=g_act,
                        param_mask=param_mask,
                        obs_mask=obs_mask,
                        param_meta=param_meta,
                        obs_meta=obs_meta,
                        forward_receipt=rcpt,
                    )
                    self._live_leases.add(lease)
                return out_dict, lease, rcpt
            finally:
                self._in_flight -= 1

    def backward(self, lease, cotangents, *, params=None, grads=None, mode=None, release_lease=False,
                 case_status=None, case_k=None, stream=None):
        """Execute reverse-mode VJP for an active lease; returns (grads_dict, AdjointReceipt).

        Fail-closed guarantee: on ANY error, zero partial gradients are returned and every validated writable
        caller-supplied gradient buffer (host or device) is verified/scrubbed to exact zero bytes.
        """
        with self._lock:
            if self._in_flight > 0:
                raise SwgAdjLeaseError(
                    AC.E_LEASE,
                    "reentrant backward() refused while another operation on this AdjointEngine is in flight",
                )
            pinned = False
            self._in_flight += 1
            keep, cot_host, grad_host, readies, grad_readies = [], [], [], [], []
            grad_entries = []
            retained_grad_keys = set()
            readies_flushed = False
            try:
                try:
                    h = self._require_open()
                    if not isinstance(lease, AdjointLease):
                        raise SwgAdjLeaseError(AC.E_LEASE, f"expected AdjointLease, got {type(lease).__name__}")
                    if lease._engine is not self:
                        raise SwgAdjLeaseError(AC.E_LEASE, "AdjointLease belongs to a different AdjointEngine")
                    if self._pinned_leases.get(lease, 0) > 0:
                        raise SwgAdjLeaseError(AC.E_LEASE, "AdjointLease is already pinned by an in-flight call")
                    if lease._released or lease not in self._live_leases:
                        raise SwgAdjLeaseError(AC.E_LEASE, "AdjointLease has already been released")
                    self._pinned_leases[lease] = self._pinned_leases.get(lease, 0) + 1
                    pinned = True

                    if not isinstance(cotangents, dict) or not cotangents:
                        raise SwgAdjInvalidError(AC.E_INVALID, "cotangents must be a non-empty dict {obs_name: array_or_Buffer}")

                    rel_flag = _exact_bool(release_lease, "release_lease")
                    req_mode_int = self._mode_int if mode is None else _parse_mode(mode)
                    s_handle, dl_stream = _resolve_stream(stream, self._backend_int, "backward")

                    read_spans, write_spans = [], []
                    cot_entries = []
                    obs_mask = 0
                    for raw_name, arr in cotangents.items():
                        if type(raw_name) is not str:
                            raise SwgAdjInvalidError(AC.E_INVALID, f"cotangent key must be str, got {type(raw_name).__name__}")
                        key = raw_name.upper()
                        if key not in AC.OBS_BITS:
                            raise SwgAdjUnsupportedError(AC.E_UNSUPPORTED, f"unknown observable {raw_name!r}")
                        bit = AC.OBS_BITS[key]
                        if obs_mask & bit:
                            raise SwgAdjInvalidError(AC.E_INVALID, f"duplicate cotangent {key!r}")
                        if (bit & AC.OBS_ARGMAX_MASK) == 0 and (bit & lease._obs_mask) == 0:
                            raise SwgAdjInvalidError(
                                AC.E_INVALID,
                                f"cotangent observable {key!r} was not recorded in the forward lease "
                                f"(recorded: {sorted(lease._obs_meta.keys())})",
                            )
                        obs_mask |= bit
                        view, cmeta, span = _make_tensor_view(
                            arr,
                            f"cotangents[{key!r}]",
                            backend_int=self._backend_int,
                            device_id=self._device_id,
                            dl_stream=dl_stream,
                            keep=keep,
                            host_views=cot_host,
                            readies=readies,
                            writable=False,
                        )
                        if key in lease._obs_meta and cmeta[0] != lease._obs_meta[key][0]:
                            raise SwgAdjInvalidError(
                                AC.E_INVALID,
                                f"cotangents[{key!r}] shape {cmeta[0]} does not match forward output shape "
                                f"{lease._obs_meta[key][0]}",
                            )
                        read_spans.append(span)
                        entry = AC.SwgAdjTaggedTensor()
                        entry.struct_size = C.sizeof(AC.SwgAdjTaggedTensor)
                        entry.abi_version = SWG_ADJ_ABI_VERSION
                        entry.tag_bit = bit
                        entry.view = view
                        cot_entries.append(entry)

                    norm_grads = None
                    if params is None:
                        if grads is not None:
                            norm_grads, param_names = _normalize_buffer_dict(
                                grads,
                                what="grads",
                                valid_bits=AC.PARAM_BITS,
                                upper=False,
                            )
                            if not param_names:
                                raise SwgAdjInvalidError(AC.E_INVALID, "grads dict must be non-empty")
                            param_mask = 0
                            for pname in param_names:
                                param_mask |= AC.PARAM_BITS[pname]
                        else:
                            param_names = tuple(lease._param_meta.keys())
                            param_mask = 0
                            for pname in param_names:
                                param_mask |= AC.PARAM_BITS[pname]
                    else:
                        param_mask, param_names = _parse_param_mask(params)
                        if grads is not None:
                            norm_grads, _ = _normalize_buffer_dict(
                                grads,
                                what="grads",
                                valid_bits=AC.PARAM_BITS,
                                upper=False,
                                expected_names=set(param_names),
                            )

                    if (param_mask & ~lease._param_mask) != 0:
                        raise SwgAdjInvalidError(
                            AC.E_INVALID,
                            f"requested gradient params {param_names} exceed recorded forward lease params "
                            f"{sorted(lease._param_meta.keys())}",
                        )

                    grad_dict = {}
                    for pname in param_names:
                        bit = AC.PARAM_BITS[pname]
                        expected_shape = lease._param_meta[pname][0]
                        if norm_grads is not None:
                            if pname not in norm_grads:
                                raise SwgAdjInvalidError(AC.E_INVALID, f"grads dict missing parameter {pname!r}")
                            gbuf = norm_grads[pname]
                        else:
                            if self._backend_int == AC.BACKEND_CUDA:
                                raise SwgAdjInvalidError(
                                    AC.E_INVALID,
                                    f"CUDA backward requires pre-allocated device Buffer in grads[{pname!r}]",
                                )
                            shape, dt, _, _ = lease._param_meta[pname]
                            gbuf = np.zeros(shape, dtype=dt)
                        n_before = len(readies)
                        view, gmeta, span = _make_tensor_view(
                            gbuf,
                            f"grads[{pname!r}]",
                            backend_int=self._backend_int,
                            device_id=self._device_id,
                            dl_stream=dl_stream,
                            keep=keep,
                            host_views=grad_host,
                            readies=readies,
                            writable=True,
                        )
                        if len(readies) > n_before:
                            grad_readies.extend(readies[n_before:])
                        entry = AC.SwgAdjTaggedTensor()
                        entry.struct_size = C.sizeof(AC.SwgAdjTaggedTensor)
                        entry.abi_version = SWG_ADJ_ABI_VERSION
                        entry.tag_bit = bit
                        entry.view = view
                        # Retain BEFORE shape check so a later shape error scrubs without re-exporting (A3)!
                        grad_entries.append(entry)
                        retained_grad_keys.add(pname)
                        if gmeta[0] != expected_shape:
                            raise SwgAdjInvalidError(
                                AC.E_INVALID,
                                f"grads[{pname!r}] shape {gmeta[0]} does not match forward param shape {expected_shape}",
                            )
                        write_spans.append(span)
                        grad_dict[pname] = gbuf

                    cs_arr, cs_cap = _validate_case_telemetry_array(
                        case_status, "case_status", lease._batch_size, write_spans, keep,
                    )
                    ck_arr, ck_cap = _validate_case_telemetry_array(
                        case_k, "case_k", lease._batch_size, write_spans, keep,
                    )
                    if cs_arr is not None and ck_arr is not None:
                        case_cap = min(cs_cap, ck_cap)
                    else:
                        case_cap = max(cs_cap, ck_cap)

                    _check_no_unsafe_overlap(write_spans, read_spans)

                    if self._backend_int == AC.BACKEND_CUDA:
                        for ready in readies:
                            ready(dl_stream)
                        readies_flushed = True

                    h = self._require_open()
                except Exception:
                    self._scrub_retained_and_remaining_grads(
                        grads,
                        stream,
                        retained_entries=grad_entries,
                        retained_host=grad_host,
                        retained_keys=retained_grad_keys,
                        retained_keep=keep,
                        retained_readies=() if readies_flushed else grad_readies,
                    )
                    raise

                c_cots = (AC.SwgAdjTaggedTensor * len(cot_entries))(*cot_entries)
                c_grads = (AC.SwgAdjTaggedTensor * len(grad_entries))(*grad_entries)
                req = AC.SwgAdjBackwardRequest()
                req.struct_size = C.sizeof(AC.SwgAdjBackwardRequest)
                req.abi_version = SWG_ADJ_ABI_VERSION
                req.mode = req_mode_int
                req.release_lease = 1 if rel_flag else 0
                req.obs_mask = obs_mask
                req.param_mask = param_mask
                req.n_cotangents = len(cot_entries)
                req.n_grads = len(grad_entries)
                req.flags = 0
                req.case_capacity = case_cap
                req.reserved0 = 0
                req.stream_handle = s_handle
                req.cotangents = c_cots
                req.grads = c_grads
                req.case_status = cs_arr.ctypes.data_as(C.POINTER(C.c_int32)) if cs_arr is not None else None
                req.case_k = ck_arr.ctypes.data_as(C.POINTER(C.c_int32)) if ck_arr is not None else None

                rcpt_c = AC.init_receipt_struct()
                st = int(self._lib.swg_adj_backward(h, lease._handle, C.byref(req), C.byref(rcpt_c)))
                rcpt = AdjointReceipt._from_c(rcpt_c)
                if st != AC.OK:
                    if self._backend_int == AC.BACKEND_CUDA:
                        st_w = int(self._lib.swg_adj_wait(h, s_handle))
                        if st_w != AC.OK:
                            self._enqueue_scrub_on_failed_wait(h, grad_entries, s_handle, keep)
                            AC.check_status(self._lib, st_w, "swg_adj_wait(backward error)", engine=h, receipt=rcpt)
                        # Unconditionally scrub CUDA destination buffers via swg_adj_zero_buffer so even a
                        # leaky CUDA DSO cannot leave non-zero partial gradients (A3).
                        self._scrub_views(h, grad_entries, grad_host, s_handle, keep_to_pin=keep)
                        del keep
                        AC.check_status(self._lib, st, "swg_adj_backward", engine=h, receipt=rcpt)
                    leaked = _any_nonzero_host_views(grad_host)
                    if leaked is not None:
                        self._scrub_views(h, grad_entries, grad_host, s_handle, keep_to_pin=keep)
                        del keep
                        raise SwgAdjInternalError(
                            AC.E_INTERNAL,
                            f"swg_adj_backward failed with status={st} AND leaked non-zero partial gradient in "
                            f"{leaked} (scrubbed to zero)",
                            detail=rcpt.detail,
                            receipt=rcpt,
                        )
                    del keep
                    AC.check_status(self._lib, st, "swg_adj_backward", engine=h, receipt=rcpt)

                if self._backend_int == AC.BACKEND_CUDA:
                    st_w = int(self._lib.swg_adj_wait(h, s_handle))
                    if st_w != AC.OK:
                        self._enqueue_scrub_on_failed_wait(h, grad_entries, s_handle, keep)
                        if rel_flag:
                            lease._mark_released()
                            self._live_leases.discard(lease)
                        AC.check_status(self._lib, st_w, "swg_adj_wait(backward)", engine=h, receipt=rcpt)

                try:
                    if (obs_mask & AC.OBS_ARGMAX_MASK) != 0:
                        raise SwgAdjNonDiffError(
                            AC.E_NONDIFF,
                            "swg_adj_backward returned OK for non-differentiable argmax observable (refused fail-closed)",
                            detail=rcpt.detail,
                            receipt=rcpt,
                        )
                    self._verify_receipt_invariants(
                        rcpt_c,
                        rcpt,
                        req_mode_int,
                        s_handle,
                        "swg_adj_backward",
                        expected_k=lease._forward_receipt.k_executed,
                        is_backward=True,
                    )
                    self._verify_cases(cs_arr, ck_arr, lease._batch_size, rcpt)
                    for gname, garr in grad_host:
                        if not np.all(np.isfinite(garr)):
                            raise SwgAdjNonFiniteError(
                                AC.E_NONFINITE,
                                f"swg_adj_backward produced non-finite gradient in {gname}",
                                detail=rcpt.detail,
                                receipt=rcpt,
                            )
                except Exception:
                    try:
                        self._scrub_views(h, grad_entries, grad_host, s_handle, keep_to_pin=keep)
                    finally:
                        if rel_flag:
                            lease._mark_released()
                            self._live_leases.discard(lease)
                    del keep
                    raise

                if self._backend_int == AC.BACKEND_CUDA:
                    _publish_cuda_write_completed(grad_dict)
                del keep
                if rel_flag:
                    lease._mark_released()
                    self._live_leases.discard(lease)
                return grad_dict, rcpt
            finally:
                if pinned:
                    cnt = self._pinned_leases.get(lease, 1) - 1
                    if cnt <= 0:
                        self._pinned_leases.pop(lease, None)
                    else:
                        self._pinned_leases[lease] = cnt
                self._in_flight -= 1

    def wait(self, stream=None):
        """Bidirectional stream fence / synchronization."""
        with self._lock:
            h = self._require_open()
            if self._in_flight > 0:
                raise SwgAdjLeaseError(
                    AC.E_LEASE,
                    "reentrant wait() refused while another operation on this AdjointEngine is in flight",
                )
            self._in_flight += 1
            try:
                s_handle, _ = _resolve_stream(stream, self._backend_int, "wait")
                st = int(self._lib.swg_adj_wait(h, s_handle))
                AC.check_status(self._lib, st, "swg_adj_wait", engine=h)
                self._unwaited_owners.pop(int(s_handle), None)
            finally:
                self._in_flight -= 1

    def release(self, lease):
        """Explicitly release an active lease owned by this engine."""
        with self._lock:
            h = self._require_open()
            if not isinstance(lease, AdjointLease):
                raise SwgAdjLeaseError(AC.E_LEASE, f"expected AdjointLease, got {type(lease).__name__}")
            if lease._engine is not self:
                raise SwgAdjLeaseError(AC.E_LEASE, "cannot release lease owned by a different AdjointEngine")
            if self._pinned_leases.get(lease, 0) > 0:
                raise SwgAdjLeaseError(
                    AC.E_LEASE,
                    "cannot release AdjointLease reentrantly while an operation using it is in flight",
                )
            if lease._released or lease not in self._live_leases:
                raise SwgAdjLeaseError(AC.E_LEASE, "double-release: AdjointLease has already been released")
            st = int(self._lib.swg_adj_release(h, lease._handle))
            AC.check_status(self._lib, st, "swg_adj_release", engine=h)
            lease._mark_released()
            self._live_leases.discard(lease)

    def close(self):
        """Destroy the native engine. Fails closed with SwgAdjLeaseError if any op is in flight or lease is live."""
        with self._lock:
            if self._handle == 0:
                return
            if self._in_flight > 0:
                raise SwgAdjLeaseError(
                    AC.E_LEASE,
                    "cannot close AdjointEngine reentrantly while an operation is in flight",
                )
            h = self._handle
            if self._live_leases:
                raise SwgAdjLeaseError(
                    AC.E_LEASE,
                    "cannot close AdjointEngine while live AdjointLeases remain unreleased",
                )
            if self._unwaited_owners:
                for pending_stream in list(self._unwaited_owners.keys()):
                    st_w = int(self._lib.swg_adj_wait(h, pending_stream))
                    if st_w != AC.OK:
                        AC.check_status(self._lib, st_w, "swg_adj_wait(close)", engine=h)
                    self._unwaited_owners.pop(pending_stream, None)
            st = int(self._lib.swg_adj_destroy(h))
            if st != AC.OK:
                AC.check_status(self._lib, st, "swg_adj_destroy", engine=h)
            self._handle = 0
            self._live_leases.clear()
            self._unwaited_owners.clear()

    def __enter__(self):
        with self._lock:
            self._require_open()
            return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if exc_type is not None:
            for lease in list(self._live_leases):
                try:
                    self.release(lease)
                except Exception:  # noqa: BLE001
                    pass
            try:
                self.close()
            except Exception:  # noqa: BLE001
                pass
            return False
        self.close()
        return False

    def __del__(self):
        h = getattr(self, "_handle", 0)
        if h:
            for lease in list(getattr(self, "_live_leases", ())):
                try:
                    self.release(lease)
                except Exception:  # noqa: BLE001
                    pass
            try:
                self.close()
            except Exception:  # noqa: BLE001
                pass
