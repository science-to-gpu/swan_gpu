"""RoiPlan: swanout1-exact ROI observables straight from resident AC2 / COMPDA state (C ABI src/roi/roi_capi.h).

Host (CPU backend) states are numpy arrays; device (CUDA backend) states are DLPack producers on kDLCUDA (torch,
cupy, jax, or swg_batch.DeviceArray) or raw device pointers.  Outputs live in the plan (allocated once at create);
`extract` writes them without allocating, `download` copies the compact result to the host, and `outputs()` exports
them zero-copy as DLPack Buffers.  Every refusal of the C library raises SwgRoiError with its status code.

Ownership (Block-2 review, Class A): the native plan and every DeviceArray allocation live in a `_Native` handle shared
by the Python owner and every exported Buffer / DLPack capsule / NumPy view.  `close()` / `free()` / `with` end the
owner (every further call on it raises ValueError); the native memory is released when the last export is dropped
too, never under a live view.  States read by a CUDA extraction (incl. temporary DLPack views) are retained until the
plan has observed the extraction complete (`synchronize`, `download`, `close`, or a later `extract` that polls).

Streams: every extraction of a plan is ordered after the previous one on the device (any stream), `download` waits
for it, and the plan outputs exported with `__dlpack__(stream=s)` make `s` wait for it.  Plan outputs are the
plan's: the next `extract` overwrites them (order your consumer work before it, or copy).
"""
import ctypes as C
import weakref

import numpy as np

from . import _capi as A
from .dlpack import Buffer, dlpack_stream, from_dlpack, kDLCPU, kDLCUDA, kDLCUDAHost

DEVICE_ID = 0  # single-device scope: plans and DeviceArrays run on CUDA device 0 (the runtime's current device)

OVEXCV = {"HS": -9.0, "TM01": -9.0, "RTP": -9.0, "TPS": -9.0, "DIR": -999.0, "DSPR": -9.0, "QB": -1.0,
          "DISSURF": -9.0, "UBOT": -10.0, "PDIR": -999.0, "DEP": -99.0, "URMS": -9.0}


_libm = C.CDLL("libm.so.6")
_libm.expf.restype, _libm.expf.argtypes = C.c_float, [C.c_float]


def frinth_from_frintf(frintf):
    """SWAN SSFILL (swanpre1.ftn:4828-4830): SFAC = EXP(FRINTF); FRINTH = SQRT(SFAC), REAL*4.  gfortran calls glibc
    expf (numpy's float32 exp is a different implementation); SQRT is the correctly rounded IEEE square root."""
    return float(np.sqrt(np.float32(_libm.expf(C.c_float(frintf)))))


def have_cuda():
    return bool(A.lib().swg_roi_have_cuda())


def default_params():
    p = A.SwanParams()
    A.lib().swg_roi_default_params(C.byref(p))
    return p


class _Native:
    """One native resource (plan handle or device allocation), released exactly once when the last reference to this
    object goes: the Python owner AND every exported view / capsule (they hold it as their owner)."""

    live = {"plan": 0, "device": 0}

    def __init__(self, kind, value, release):
        self.kind, self.value, self._free = kind, value, release
        self.readers = weakref.WeakSet()  # plan handles whose extractions may still read this allocation
        self.pending = []                 # states whose release must wait for this plan's destroy (sync failed)
        _Native.live[kind] += 1

    def __del__(self):
        v, self.value = self.value, None
        if v is not None:
            try:
                self._free(v)
            except Exception:  # noqa: BLE001 (interpreter shutdown)
                pass
            _Native.live[self.kind] -= 1
        self.pending = []


def native_live():
    """Live native plans / device allocations (tests: release exactly when the last owner or export is gone)."""
    return dict(_Native.live)


def _stream_arg(stream):
    """cudaStream_t for the C ABI (None -> NULL = legacy default stream)."""
    if stream is None:
        return None
    for attr in ("handle", "cuda_stream", "ptr"):
        if hasattr(stream, attr) and not isinstance(stream, int):
            stream = getattr(stream, attr)
            break
    return int(stream) or None


class Stream:
    """Non-blocking CUDA stream from swg_roi_dev_stream_create (callers without torch/cupy, tests)."""

    def __init__(self):
        h = C.c_void_p()
        A.check(A.lib().swg_roi_dev_stream_create(C.byref(h)), "swg_roi_dev_stream_create")
        self.handle = h.value

    def synchronize(self):
        A.check(A.lib().swg_roi_dev_stream_synchronize(self.handle), "swg_roi_dev_stream_synchronize")

    def close(self):
        if self.handle:
            A.lib().swg_roi_dev_stream_destroy(self.handle)
            self.handle = None

    def __del__(self):
        try:
            self.close()
        except Exception:  # noqa: BLE001
            pass


def _f32(a, n=None, name="array"):
    a = np.ascontiguousarray(a, dtype=np.float32)
    if n is not None and a.size != n:
        raise ValueError(f"{name}: {a.size} elements, expected {n}")
    return a


def _i32(a, name="array"):
    return np.ascontiguousarray(a, dtype=np.int32)


class DeviceArray:
    """Device memory from swg_roi_dev_alloc (for callers without torch/cupy); DLPack producer on kDLCUDA."""

    def __init__(self, shape, dtype=np.float32):
        self.shape, self.dtype = tuple(shape), np.dtype(dtype)
        nbytes = int(np.prod(self.shape, dtype=np.int64)) * self.dtype.itemsize
        ptr = C.c_void_p()
        A.check(A.lib().swg_roi_dev_alloc(max(nbytes, 1), C.byref(ptr)), "swg_roi_dev_alloc")
        self._mem = _Native("device", ptr.value, A.lib().swg_roi_dev_free)
        self.nbytes = nbytes

    @property
    def ptr(self):
        """Device address, None once freed."""
        return None if self._mem is None else self._mem.value

    @property
    def size(self):
        return self.nbytes // self.dtype.itemsize

    def _alive(self):
        if self._mem is None:
            raise ValueError("DeviceArray has been freed")
        return self._mem

    @classmethod
    def from_host(cls, a):
        a = np.ascontiguousarray(a)
        d = cls(a.shape, a.dtype)
        A.check(A.lib().swg_roi_dev_copy(d.ptr, a.ctypes.data, d.nbytes, A.COPY_H2D), "swg_roi_dev_copy H2D")
        return d

    def to_host(self):
        m = self._alive()
        a = np.empty(self.shape, self.dtype)
        A.check(A.lib().swg_roi_dev_copy(a.ctypes.data, m.value, self.nbytes, A.COPY_D2H), "swg_roi_dev_copy D2H")
        return a

    def __dlpack_device__(self):
        return (kDLCUDA, DEVICE_ID)

    def __dlpack__(self, *, stream=None, max_version=None, dl_device=None, copy=None):
        if self._mem is None:
            raise BufferError("DeviceArray has been freed")
        m = self._mem

        def ready(s, m=m):  # a consumer may write: wait for every extraction still reading this allocation
            for plan in list(m.readers):
                if plan.value is not None:
                    A.check(A.lib().swg_roi_plan_stream_wait(plan.value, s), "swg_roi_plan_stream_wait")

        return Buffer(m.value, self.shape, self.dtype, kDLCUDA, DEVICE_ID, owner=m, ready=ready).__dlpack__(
            stream=stream, max_version=max_version, dl_device=dl_device, copy=copy)

    def free(self):
        """End this owner: the allocation is released once no export / in-flight extraction holds it any more."""
        self._mem = None

    def __del__(self):
        try:
            self.free()
        except Exception:  # noqa: BLE001
            pass


def _ptr(x, name, want_device, keep, extent, stream, mems, readies):
    """Address of a state array: numpy (host), DeviceArray, DLPack producer / Buffer, or int (raw address, unchecked:
    the caller guarantees extent, dtype, device and lifetime).  Checks dtype float32, compact layout and device;
    records the element count in `extent[name]`; `keep` holds the memory (and temporary views) alive; `mems` collects
    our device allocations (readers registry); `readies` the producer-ordering hooks of DLPack views."""
    if x is None:
        return None
    if isinstance(x, (int, np.integer)):
        return int(x)
    if isinstance(x, np.ndarray):
        if want_device:
            raise ValueError(f"{name}: CUDA plan: state arrays must be device memory (DLPack kDLCUDA or raw pointer)")
        if x.dtype != np.float32 or not x.flags.c_contiguous:
            raise ValueError(f"{name}: state arrays must be C-contiguous float32 (got {x.dtype})")
        keep.append(x)
        extent[name] = x.size
        return x.ctypes.data
    if isinstance(x, DeviceArray):
        if not want_device:
            raise ValueError(f"{name}: CPU plan: device memory given")
        m = x._mem
        if m is None:
            raise ValueError(f"{name}: DeviceArray has been freed")
        if x.dtype != np.float32:
            raise ValueError(f"{name}: state arrays must be float32 (got {x.dtype})")
        keep.append(m)
        mems.append(m)
        extent[name] = x.size
        return m.value
    if isinstance(x, Buffer):
        b = x
    else:
        b = from_dlpack(x, stream=stream if want_device else None)
    keep.append(b)
    dev = b.device_type
    if want_device and (dev != kDLCUDA or b.device_id != DEVICE_ID):
        raise ValueError(f"{name}: CUDA plan: DLPack device ({dev}, {b.device_id}) is not (kDLCUDA, {DEVICE_ID})")
    if not want_device and dev not in (kDLCPU, kDLCUDAHost):
        raise ValueError(f"{name}: CPU plan: DLPack device type {dev} is not host memory")
    if b.dtype != np.float32:
        raise ValueError(f"{name}: state arrays must be float32 (got {b.dtype})")
    if isinstance(b.owner, _Native) and b.owner.kind == "device":
        mems.append(b.owner)
    if want_device and b._ready is not None:
        readies.append(b._ready)
    extent[name] = b.size
    return b.ptr


class RoiPlan:
    """One extraction plan: grid + SWAN scalars + ROI selection, outputs for `capacity` resident case slots.

    grid: dict(mxc, myc, mcgrd, mdc, msc, kgrpnt[MXC*MYC] (ix fastest), spcsig[MSC], spcdir[MDC*6] (Fortran order))
    params: dict of SwanParams fields (ddir, frintf, frinth, pwtail1, pi, dnorth, depmin, rho, grav, bnaut, inrhog, ...)
            applied over swg_roi_default_params; frinth defaults to sqrt(exp(frintf)) in float32 (SWAN SSFILL).
    roi_nodes: node indices ix + iy*MXC;  quantities: names from QTY (order = output order)
    """

    def __init__(self, grid, params, roi_nodes, quantities, capacity, backend="cpu", sparse=(), spec_layout="dir_fast",
                 wet_mask=True, witness=True):
        L = A.lib()
        self.backend = {"cpu": A.BACKEND_CPU, "cuda": A.BACKEND_CUDA}[backend]
        self._keep = []
        self.mxc, self.myc, self.mcgrd = int(grid["mxc"]), int(grid["myc"]), int(grid["mcgrd"])
        self.mdc, self.msc = int(grid["mdc"]), int(grid["msc"])
        kg = _i32(grid["kgrpnt"])
        sig = _f32(grid["spcsig"], self.msc, "spcsig")
        sdir = _f32(grid["spcdir"], self.mdc * 6, "spcdir")
        g = A.Grid(A.ABI_VERSION, self.mxc, self.myc, self.mcgrd, self.mdc, self.msc, kg.ctypes.data, sig.ctypes.data,
                   sdir.ctypes.data)
        p = default_params()
        for k, v in params.items():
            if k == "ovexcv":
                for name, val in v.items():
                    p.ovexcv[A.QTY[name]] = val
            elif not hasattr(p, k):
                raise KeyError(f"unknown SWAN parameter {k}")
            else:
                setattr(p, k, v)
        if "frinth" not in params:
            p.frinth = frinth_from_frintf(p.frintf)
        self.params = p
        self.roi = _i32(roi_nodes)
        self.quantities = list(quantities)
        self.qty = _i32([A.QTY[q] for q in self.quantities])
        self.sparse = _i32(sparse)
        self.layout = {"dir_fast": A.LAYOUT_DIR_FAST, "freq_fast": A.LAYOUT_FREQ_FAST}[spec_layout]
        self.capacity = int(capacity)
        sel = A.Selection(A.ABI_VERSION, self.capacity, self.roi.size, self.roi.ctypes.data, self.qty.size,
                          self.qty.ctypes.data, self.sparse.size, self.sparse.ctypes.data if self.sparse.size else None,
                          self.layout, int(wet_mask), int(witness))
        self.wet_mask, self.witness = bool(wet_mask), bool(witness)
        self._hnd, self._out, self._inflight = None, None, []
        h = C.c_void_p()
        st = L.swg_roi_plan_create(self.backend, C.byref(g), C.byref(p), C.byref(sel), C.byref(h))
        if st != A.OK:
            raise A.SwgRoiError(st, f"swg_roi_plan_create: {L.swg_roi_last_error(None).decode()}")
        self._hnd = _Native("plan", h.value, L.swg_roi_plan_destroy)
        self._out = A.Outputs()
        A.check(L.swg_roi_plan_outputs(self._hnd.value, C.byref(self._out)), "swg_roi_plan_outputs", self._hnd.value)

    @property
    def closed(self):
        return self._hnd is None

    def _h(self):
        """Native plan handle; ValueError once the plan is closed (never a stale address)."""
        if self._hnd is None:
            raise ValueError("RoiPlan is closed")
        return self._hnd.value

    def _count(self, nactive, default):
        n = default if nactive is None else nactive
        if isinstance(n, bool) or not isinstance(n, (int, np.integer)):
            raise TypeError(f"nactive must be an int, got {type(n).__name__}")
        n = int(n)
        if not 0 <= n <= self.capacity:
            raise ValueError(f"nactive {n} outside 0..capacity {self.capacity}")
        return n

    # ---- sizes / outputs -----------------------------------------------------------------------------------
    def sizes(self, nactive=None):
        h = self._h()
        s = A.Sizes()
        A.check(A.lib().swg_roi_plan_sizes(h, self._count(nactive, self.capacity), C.byref(s)), "swg_roi_plan_sizes", h)
        return {f: getattr(s, f) for f, _ in A.Sizes._fields_}

    def _shapes(self, nactive):
        nb = self.mdc * self.msc
        return {"values": ((nactive, self.roi.size, self.qty.size), np.float32),
                "wet_mask": ((nactive, self.roi.size), np.uint8),
                "witness": ((nactive, self.roi.size, len(A.PeakWitness._fields_)), np.int32),
                "ac2_sparse": ((nactive, self.sparse.size, nb), np.float32)}

    def outputs(self, nactive=None):
        """Plan-owned outputs (first `nactive` rows, 0 <= nactive <= capacity) as DLPack Buffers (device memory on a
        CUDA plan).  Each Buffer keeps the native plan alive (also past close()).  On CUDA, `__dlpack__(stream=s)`
        makes `s` wait for the plan's last extraction.  The witness buffer is exported as int32 words (struct
        PeakWitness = 11 x 4 bytes; floats reinterpret)."""
        self._h()
        n = self._count(nactive, self.capacity)
        hnd = self._hnd
        cuda = self.backend == A.BACKEND_CUDA
        dev = kDLCUDA if cuda else kDLCPU
        ready = None
        if cuda:
            def ready(s, hnd=hnd):
                A.check(A.lib().swg_roi_plan_stream_wait(hnd.value, s), "swg_roi_plan_stream_wait", hnd.value)
        out = {}
        for name, (shape, dt) in self._shapes(n).items():
            ptr = getattr(self._out, name)
            if ptr and int(np.prod(shape)) > 0:
                out[name] = Buffer(ptr, shape, dt, dev, DEVICE_ID if cuda else 0, owner=hnd, ready=ready)
        return out

    # ---- extraction ------------------------------------------------------------------------------------------
    def state(self, ac2, dep2, qb=None, dsxs=None, ubot=None, ac2_slot_stride=None, ac2_point_stride=None,
              ac2_layout="dir_fast", col_slot_stride=None, stream=None):
        """State view: AC2 [slot][k][bins] and COMPDA columns [slot][k] (k = SWAN compressed index - 1).

        Arrays: numpy (cpu plan), DeviceArray / DLPack producer on (kDLCUDA, DEVICE_ID) (cuda plan), or raw int
        addresses (unchecked).  dtype float32 and compact layout are checked here; the extents against the largest
        active slot at `extract`.  stream: the stream CUDA DLPack producers are imported on (DLPack contract); an
        extraction on another stream is ordered after it."""
        self._h()
        keep, extent, mems, readies = [], {}, [], []
        dev = self.backend == A.BACKEND_CUDA
        nb = self.mdc * self.msc
        ps = nb if ac2_point_stride is None else int(ac2_point_stride)
        ss = ps * self.mcgrd if ac2_slot_stride is None else int(ac2_slot_stride)
        css = self.mcgrd if col_slot_stride is None else int(col_slot_stride)
        if ps < nb or ss < 0 or css < self.mcgrd:
            raise ValueError(f"state strides: point {ps} < MDC*MSC {nb}, slot {ss} < 0 or column {css} < MCGRD")
        args = [(n, x) for n, x in (("ac2", ac2), ("dep2", dep2), ("qb", qb), ("dsxs", dsxs), ("ubot", ubot))]
        ptrs = {n: _ptr(x, n, dev, keep, extent, stream, mems, readies) for n, x in args}
        st = A.State(A.ABI_VERSION, ptrs["ac2"], ss, ps,
                     {"dir_fast": A.LAYOUT_DIR_FAST, "freq_fast": A.LAYOUT_FREQ_FAST}[ac2_layout],
                     ptrs["dep2"], ptrs["qb"], ptrs["dsxs"], ptrs["ubot"], css)
        st._keep, st._mems, st._readies, st._plan = keep, mems, readies, self._hnd
        # elements needed for the largest slot m: ac2 m*ss + (MCGRD-1)*ps + nb, columns m*css + MCGRD
        st._need = {"ac2": (ss, (self.mcgrd - 1) * ps + nb)}
        for n in ("dep2", "qb", "dsxs", "ubot"):
            st._need[n] = (css, self.mcgrd)
        st._extent = extent
        for n, (_, base) in st._need.items():
            if n in extent and extent[n] < base:
                raise ValueError(f"{n}: {extent[n]} elements, one slot needs {base}")
        return st

    def _poll(self):
        """Release retained states once the plan's last extraction is known complete (non-blocking)."""
        if self._inflight:
            done = C.c_int32(0)
            h = self._h()
            A.check(A.lib().swg_roi_plan_synchronize(h, 0, C.byref(done)), "swg_roi_plan_synchronize", h)
            if done.value:
                self._inflight = []

    def synchronize(self):
        """Wait on the host for every extraction of this plan; releases the retained states."""
        h = self._h()
        done = C.c_int32(0)
        A.check(A.lib().swg_roi_plan_synchronize(h, 1, C.byref(done)), "swg_roi_plan_synchronize", h)
        self._inflight = []

    def extract(self, state, active_slots, stream=None):
        """Extract for `active_slots` (host ints).  Asynchronous on CUDA (ordered after the plan's previous
        extraction on any stream); the state is retained until the extraction is known complete."""
        h = self._h()
        if getattr(state, "_plan", None) is not self._hnd:
            raise ValueError("state was not made by this plan's state()")
        act = _i32(active_slots)
        if act.ndim != 1:
            raise ValueError("active_slots must be one-dimensional")
        if act.size:
            m = int(act.max())
            if m < self.capacity:  # out-of-range slots are refused by the C library (E_RANGE)
                for n, (stride, base) in state._need.items():
                    if n in state._extent and state._extent[n] < m * stride + base:
                        raise ValueError(f"{n}: {state._extent[n]} elements, slot {m} needs {m * stride + base}")
        cuda = self.backend == A.BACKEND_CUDA
        sa = _stream_arg(stream)
        if cuda:
            self._poll()
            if act.size:
                for ready in state._readies:  # DLPack views: order this stream after their producer's work
                    ready(dlpack_stream(sa))
        A.check(A.lib().swg_roi_extract(h, C.byref(state), act.ctypes.data if act.size else None, act.size,
                                        C.byref(self._out), sa), "swg_roi_extract", h)
        if cuda and act.size:
            self._inflight.append(state)
            for m in state._mems:
                m.readers.add(self._hnd)
        self._nactive = act.size
        return act.size

    def download(self, nactive=None, stream=None):
        """Copy the first nactive rows of the plan outputs to numpy (one D2H per requested buffer on CUDA; waits for
        the plan's last extraction and synchronises `stream`)."""
        h = self._h()
        n = self._count(nactive, getattr(self, "_nactive", 0))
        sh = self._shapes(n)
        res = {"values": np.empty(sh["values"][0], np.float32)}
        if self.wet_mask:
            res["wet_mask"] = np.empty(sh["wet_mask"][0], np.uint8)
        if self.witness:
            res["witness"] = np.zeros(n * self.roi.size, dtype=np.dtype(_WITNESS_DTYPE)).reshape(n, self.roi.size)
        if self.sparse.size:
            res["ac2_sparse"] = np.empty(sh["ac2_sparse"][0], np.float32)
        ho = A.Outputs(res["values"].ctypes.data, res["wet_mask"].ctypes.data if "wet_mask" in res else None,
                      res["witness"].ctypes.data if "witness" in res else None,
                      res["ac2_sparse"].ctypes.data if "ac2_sparse" in res else None)
        A.check(A.lib().swg_roi_download(h, None, n, C.byref(ho), _stream_arg(stream)), "swg_roi_download", h)
        self._inflight = []  # the download stream waited for the last extraction and was synchronised
        return res

    def counters(self):
        h = self._h()
        c = A.Counters()
        A.check(A.lib().swg_roi_counters(h, C.byref(c)), "swg_roi_counters", h)
        return {f: getattr(c, f) for f, _ in A.Counters._fields_}

    def close(self):
        """End the plan: every further call raises ValueError.  Waits for its extractions (releasing the retained
        states); the native plan is destroyed now, or when the last exported Buffer / capsule / view is dropped."""
        hnd = getattr(self, "_hnd", None)
        if hnd is None:
            return
        inflight, self._inflight = getattr(self, "_inflight", []), []
        if inflight:
            done = C.c_int32(0)
            if A.lib().swg_roi_plan_synchronize(hnd.value, 1, C.byref(done)) != A.OK or not done.value:
                hnd.pending = inflight  # released only after the native destroy (which waits for the device)
        self._out = None
        self._hnd = None

    def __del__(self):
        try:
            self.close()
        except Exception:  # noqa: BLE001
            pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


_WITNESS_DTYPE = [("isigm", "<i4"), ("idirm", "<i4"), ("flags", "<i4"), ("etd_max", "<f4"), ("etd_second", "<f4"),
                  ("tps_e1", "<f4"), ("tps_e2", "<f4"), ("tps_e3", "<f4"), ("tps_a", "<f4"), ("etf_max", "<f4"),
                  ("etf_second", "<f4")]


def values_with_nan(values, quantities):
    """SWAN's MATLAB writer convention: OVEXCV -> NaN (exact comparison, like SWRMAT)."""
    v = np.array(values, dtype=np.float32, copy=True)
    for i, q in enumerate(quantities):
        sl = v[..., i]
        sl[sl == np.float32(OVEXCV[q])] = np.nan
    return v
