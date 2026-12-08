"""Minimal DLPack (v0.8 legacy `dltensor` and v1.x `dltensor_versioned` capsules) producer and consumer in pure ctypes.

Producer: `Buffer.__dlpack__` / `__dlpack_device__` export host (kDLCPU) or device (kDLCUDA) memory zero-copy; the
capsule keeps the owning Buffer alive until the consumer calls the deleter (or the unconsumed capsule dies).
Consumer: `from_dlpack(obj, stream=...)` accepts any producer (numpy, torch, cupy, jax, this module) and returns a
`Buffer` view that calls the producer's deleter when the view is released.  No copies, no CUDA Python dependency.

Stream contract (DLPack / array API): a CUDA consumer passes the stream it will use (`stream=`: 1 = legacy default,
2 = per-thread default, any other int = cudaStream_t, -1 = no synchronisation, 0 = refused as ambiguous); the producer
makes that stream wait (device side) for its pending work on the data before handing out the capsule.  Our `Buffer`
does this through its `ready(stream)` hook (plan outputs: wait for the plan's last extraction; device arrays: wait for
every extraction still reading them; foreign views: order after the stream they were imported on).
"""
import ctypes as C
import threading

import numpy as np

kDLCPU, kDLCUDA, kDLCUDAHost = 1, 2, 3
kDLInt, kDLUInt, kDLFloat = 0, 1, 2
DLPACK_MAJOR, DLPACK_MINOR = 1, 0
FLAG_READ_ONLY = 1


class DLDevice(C.Structure):
    _fields_ = [("device_type", C.c_int32), ("device_id", C.c_int32)]


class DLDataType(C.Structure):
    _fields_ = [("code", C.c_uint8), ("bits", C.c_uint8), ("lanes", C.c_uint16)]


class DLTensor(C.Structure):
    _fields_ = [("data", C.c_void_p), ("device", DLDevice), ("ndim", C.c_int32), ("dtype", DLDataType),
                ("shape", C.POINTER(C.c_int64)), ("strides", C.POINTER(C.c_int64)), ("byte_offset", C.c_uint64)]


class DLManagedTensor(C.Structure):
    pass


DELETER = C.CFUNCTYPE(None, C.POINTER(DLManagedTensor))
DLManagedTensor._fields_ = [("dl_tensor", DLTensor), ("manager_ctx", C.c_void_p), ("deleter", DELETER)]


class DLPackVersion(C.Structure):
    _fields_ = [("major", C.c_uint32), ("minor", C.c_uint32)]


class DLManagedTensorVersioned(C.Structure):
    pass


DELETER_V = C.CFUNCTYPE(None, C.POINTER(DLManagedTensorVersioned))
DLManagedTensorVersioned._fields_ = [("version", DLPackVersion), ("manager_ctx", C.c_void_p), ("deleter", DELETER_V),
                                     ("flags", C.c_uint64), ("dl_tensor", DLTensor)]

_api = C.pythonapi
_api.PyCapsule_New.restype = C.py_object
_api.PyCapsule_New.argtypes = [C.c_void_p, C.c_char_p, C.c_void_p]
_api.PyCapsule_GetPointer.restype = C.c_void_p
_api.PyCapsule_GetPointer.argtypes = [C.py_object, C.c_char_p]
_api.PyCapsule_SetName.restype = C.c_int
_api.PyCapsule_SetName.argtypes = [C.py_object, C.c_char_p]
_api.PyCapsule_IsValid.restype = C.c_int
_api.PyCapsule_IsValid.argtypes = [C.py_object, C.c_char_p]
_api.PyCapsule_GetName.restype = C.c_char_p
_api.PyCapsule_GetName.argtypes = [C.py_object]

_DTYPES = {np.dtype("float32"): (kDLFloat, 32), np.dtype("float64"): (kDLFloat, 64), np.dtype("int32"): (kDLInt, 32),
           np.dtype("int64"): (kDLInt, 64), np.dtype("uint8"): (kDLUInt, 8), np.dtype("uint32"): (kDLUInt, 32)}
_RDTYPES = {v: k for k, v in _DTYPES.items()}
LEGACY_STREAM = 1  # DLPack's value for CUDA's legacy default stream (also cudaStreamLegacy as a handle)


def dlpack_stream(stream):
    """DLPack `stream` value for a cudaStream_t handle given as None / int / object with .handle, .cuda_stream or .ptr
    (swg_batch.Stream, torch, cupy).  None and 0 (the NULL stream) are the legacy default stream."""
    if stream is None:
        return LEGACY_STREAM
    for attr in ("handle", "cuda_stream", "ptr"):
        if hasattr(stream, attr) and not isinstance(stream, int):
            stream = getattr(stream, attr)
            break
    s = int(stream)
    return LEGACY_STREAM if s == 0 else s


def stream_order(consumer, producer):
    """Device-side: `consumer` waits for the work enqueued on `producer` so far (no-op for the same stream)."""
    c, p = dlpack_stream(consumer), dlpack_stream(producer)
    if c == p:
        return
    from . import _capi  # lazy: this module stays usable without the library
    _capi.check(_capi.lib().swg_roi_dev_stream_order(c, p), "swg_roi_dev_stream_order")

# exported tensors alive until their deleter runs: id(managed) -> (managed struct, owner, shape array)
_live = {}
_lock = threading.Lock()


def _release(addr):
    with _lock:
        entry = _live.pop(addr, None)
    # drop the owner outside the lock: its finalizer may release another tensor of this module (an owner that is
    # itself a consumed view of one of our capsules) and re-enter _release; under the lock that deadlocked at exit
    del entry


@DELETER
def _deleter(mt):
    _release(C.addressof(mt.contents))


@DELETER_V
def _deleter_v(mt):
    _release(C.addressof(mt.contents))


# capsule destructor: an unconsumed capsule (name still "dltensor"/"dltensor_versioned") frees its tensor
_DESTRUCTOR = C.CFUNCTYPE(None, C.c_void_p)


# raw-pointer prototypes: the destructor runs while the capsule is being deallocated (refcount 0), so it must never
# materialise a Python reference to it
_IsValidRaw = C.PYFUNCTYPE(C.c_int, C.c_void_p, C.c_char_p)(("PyCapsule_IsValid", C.pythonapi))
_GetPointerRaw = C.PYFUNCTYPE(C.c_void_p, C.c_void_p, C.c_char_p)(("PyCapsule_GetPointer", C.pythonapi))


@_DESTRUCTOR
def _capsule_destructor(cap_ptr):
    for name in (b"dltensor", b"dltensor_versioned"):
        if _IsValidRaw(cap_ptr, name):
            _release(_GetPointerRaw(cap_ptr, name))
            return


def export(owner, ptr, shape, dtype, device_type, device_id=0, versioned=False, read_only=False):
    """Capsule for `shape` contiguous elements of `dtype` at `ptr`, keeping `owner` alive."""
    dtype = np.dtype(dtype)
    code, bits = _DTYPES[dtype]
    shp = (C.c_int64 * len(shape))(*shape)
    t = DLTensor(C.c_void_p(ptr), DLDevice(device_type, device_id), len(shape), DLDataType(code, bits, 1),
                 C.cast(shp, C.POINTER(C.c_int64)), None, 0)  # strides NULL = compact row-major
    if versioned:
        mt = DLManagedTensorVersioned(DLPackVersion(DLPACK_MAJOR, DLPACK_MINOR), None, _deleter_v,
                                      FLAG_READ_ONLY if read_only else 0, t)
        name = b"dltensor_versioned"
    else:
        mt = DLManagedTensor(t, None, _deleter)
        name = b"dltensor"
    addr = C.addressof(mt)
    with _lock:
        _live[addr] = (mt, owner, shp)
    return _api.PyCapsule_New(addr, name, C.cast(_capsule_destructor, C.c_void_p))


class Buffer:
    """Contiguous host or device memory with a shape and dtype; DLPack producer.

    owner: object keeping the memory alive (native plan / allocation handle, numpy array, consumed foreign tensor).
    ready: callable(dlpack_stream) making that consumer stream wait for pending producer work on the memory
    (CUDA only; None = nothing pending, e.g. memory written by synchronous copies)."""

    def __init__(self, ptr, shape, dtype, device_type, device_id=0, owner=None, release=None, ready=None):
        self.ptr, self.shape, self.dtype = int(ptr), tuple(int(s) for s in shape), np.dtype(dtype)
        self.device_type, self.device_id, self.owner, self._release = device_type, device_id, owner, release
        self._ready = ready

    @property
    def size(self):
        return int(np.prod(self.shape, dtype=np.int64))

    @property
    def nbytes(self):
        return int(np.prod(self.shape, dtype=np.int64)) * self.dtype.itemsize

    def __dlpack_device__(self):
        return (self.device_type, self.device_id)

    def __dlpack__(self, *, stream=None, max_version=None, dl_device=None, copy=None):
        if copy:
            raise BufferError("swg_batch: copy=True is not supported (zero-copy export only)")
        if dl_device is not None and tuple(dl_device) != self.__dlpack_device__():
            raise BufferError("swg_batch: cross-device export is not supported")
        if self.device_type == kDLCUDA:
            if stream is not None and not isinstance(stream, (int, np.integer)):
                raise BufferError(f"swg_batch: DLPack stream must be an int or None, got {type(stream).__name__}")
            if stream == 0:
                raise BufferError("swg_batch: stream=0 is ambiguous for CUDA (DLPack); use 1 (legacy default), "
                                  "2 (per-thread default), a stream handle, or -1 (no synchronisation)")
            if stream != -1 and self._ready is not None:
                self._ready(LEGACY_STREAM if stream is None else int(stream))
        elif stream not in (None, -1):
            raise BufferError(f"swg_batch: host buffer: DLPack stream must be None, got {stream!r}")
        versioned = max_version is not None and tuple(max_version)[0] >= 1
        return export(self, self.ptr, self.shape, self.dtype, self.device_type, self.device_id, versioned=versioned)

    def numpy(self):
        """Host buffers only: zero-copy numpy view (via DLPack)."""
        if self.device_type not in (kDLCPU, kDLCUDAHost):
            raise BufferError("device buffer: use RoiPlan.download")
        return np.from_dlpack(self)

    def __del__(self):
        if self._release is not None:
            try:
                self._release()
            except Exception:  # noqa: BLE001 (interpreter shutdown)
                pass
            self._release = None


def from_dlpack(obj, stream=None, synchronized=False):
    """Zero-copy Buffer view of any DLPack producer (compact row-major tensors only).

    stream: the CUDA stream the consumer will use the data on (None / 0 = legacy default stream; see dlpack_stream).
    It is handed to a CUDA producer, which orders that stream after its pending work (DLPack contract); the view
    remembers it, so a re-export to another stream is ordered after it.  A raw capsule carries no stream contract:
    a CUDA capsule is refused unless `synchronized=True` (the caller guarantees the producer finished)."""
    ready, consumer = None, None
    if hasattr(obj, "__dlpack__"):
        dev = obj.__dlpack_device__() if hasattr(obj, "__dlpack_device__") else None
        kw = {}
        if dev is not None and int(dev[0]) == kDLCUDA:
            consumer = dlpack_stream(stream)
            kw["stream"] = consumer
        try:
            cap = obj.__dlpack__(max_version=(DLPACK_MAJOR, DLPACK_MINOR), **kw)
        except TypeError:
            cap = obj.__dlpack__(**kw)
    else:
        cap = obj
    name = _api.PyCapsule_GetName(cap)
    if name == b"dltensor_versioned":
        mt = C.cast(_api.PyCapsule_GetPointer(cap, name), C.POINTER(DLManagedTensorVersioned))
        if mt.contents.version.major != DLPACK_MAJOR:
            raise BufferError(f"DLPack major version {mt.contents.version.major} not supported")
        t = mt.contents.dl_tensor
        used = b"used_dltensor_versioned"
    elif name == b"dltensor":
        mt = C.cast(_api.PyCapsule_GetPointer(cap, name), C.POINTER(DLManagedTensor))
        t = mt.contents.dl_tensor
        used = b"used_dltensor"
    else:
        raise BufferError(f"not a DLPack capsule: {name}")
    shape = tuple(t.shape[i] for i in range(t.ndim))
    dt = _RDTYPES.get((t.dtype.code, t.dtype.bits))
    if dt is None or t.dtype.lanes != 1:
        raise BufferError(f"unsupported DLPack dtype code {t.dtype.code} bits {t.dtype.bits} lanes {t.dtype.lanes}")
    if t.strides:
        expect, ok = dt.itemsize, True
        for i in reversed(range(t.ndim)):
            if shape[i] != 1 and t.strides[i] * dt.itemsize != expect:
                ok = False
            expect *= shape[i]
        if not ok:
            raise BufferError("non-compact DLPack tensor (strides) not supported")
    if t.device.device_type == kDLCUDA and consumer is None and not synchronized:
        raise BufferError("raw CUDA DLPack capsule: no stream contract (pass the producer object, or "
                          "synchronized=True once the producer has finished)")
    if consumer is not None:
        def ready(s, c=consumer):
            stream_order(s, c)
    ptr = (t.data or 0) + t.byte_offset
    if _api.PyCapsule_SetName(cap, used) != 0:
        raise BufferError("cannot mark the capsule consumed")
    deleter = mt.contents.deleter

    def release(mt=mt, deleter=deleter):
        if deleter:
            deleter(mt)

    return Buffer(ptr, shape, dt, t.device.device_type, t.device.device_id, owner=cap, release=release, ready=ready)
