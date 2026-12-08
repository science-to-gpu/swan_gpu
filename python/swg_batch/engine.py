"""BatchEngine: persistent resident batch of stationary coastal SWAN 41.51 solves (C ABI src/batch/batch_capi.h,
libswg_batch.so; lane m2-inverse-engine, ADR-0005, docs/CANAIRY_WAVES_HANDOFF.md §5).

    with BatchEngine(capsule, capacity=64, groups=64, backend="cuda") as eng:
        eng.update_bathymetry(g, botlev, gamma=0.7)           # group tables rebuilt on the device (fail closed)
        eng.assign(slots, groups); eng.init(slots, "cold")     # or "warm" (ICOND = 4 from the slot's own state) /
        rec = eng.solve(slots)                                 #    "reset" (ICOND = 4 from src slots)
        plan = eng.roi_plan(roi_nodes, ["HS", "TM01", ...])    # swg_roi plan on this engine's grid and backend
        eng.extract(plan, slots, stream=s)                     # zero-copy: AC2 + gathered columns in place
        vals = plan.download()

Ownership: the native engine lives in a `_NativeBatch` shared by the Python owner, every exported view and every
in-flight extraction.  `close()` / `with` end the owner (every later call raises ValueError); the native engine (and
its arena) is destroyed when the last view / extraction is gone, never under a live view.

Streams (CUDA): engine operations run on the legacy default stream.  `extract(plan, slots, stream=s)` makes `s` wait
for every engine operation so far, runs the extraction on `s`, and makes every later engine operation wait for `s`
(the extraction must finish reading AC2 before the next solve / init overwrites it).  Exported views
(`views()`) follow the DLPack stream contract: `__dlpack__(stream=s)` makes `s` wait for the engine; stream=0 is
refused (ambiguous).  A consumer that keeps reading the views on its own stream must call `fence(s)` before the next
engine operation.
"""
import ctypes as C
import os
import weakref

import numpy as np

from . import _capi as RA
from .dlpack import Buffer, kDLCPU, kDLCUDA
from .roi import DEVICE_ID, OVEXCV as RA_OVEXCV, RoiPlan, _stream_arg

ABI_VERSION = 1
OK, E_ARG, E_UNSUPPORTED, E_RANGE, E_STATE, E_REFUSED, E_NOBACKEND, E_DEVICE, E_VRAM, E_ABI, E_CLOSED = (
    0, -1, -2, -3, -4, -5, -6, -7, -8, -9, -10)
BACKENDS = {"cpu": 0, "cuda": 1}
INIT = {"cold": 0, "warm": 1, "reset": 2}
STATUS = {0: "converged", 1: "maxiter", 2: "failed"}


class SwgBatchError(RuntimeError):
    def __init__(self, status, msg, report=None):
        super().__init__(f"{msg} [{status}]")
        self.status = status
        self.report = report


class Config(C.Structure):
    _fields_ = [("abi_version", C.c_int32), ("backend", C.c_int32), ("capacity", C.c_int32), ("ngroups", C.c_int32),
                ("device", C.c_int32), ("mutant", C.c_int32), ("budget_bytes", C.c_int64), ("wlev", C.c_float),
                ("executor", C.c_char * 16)]


class Info(C.Structure):
    _fields_ = [("abi_version", C.c_int32), ("backend", C.c_int32), ("capacity", C.c_int32), ("ngroups", C.c_int32),
                ("mxc", C.c_int32), ("myc", C.c_int32), ("mcgrd", C.c_int32), ("mdc", C.c_int32), ("msc", C.c_int32),
                ("mcmvar", C.c_int32), ("nbnd", C.c_int32), ("itermx", C.c_int32), ("arena_bytes", C.c_int64),
                ("depmin", C.c_float), ("wlev", C.c_float), ("psurf1", C.c_float), ("psurf2", C.c_float),
                ("cfjon", C.c_float), ("pnums", C.c_float * 40)]


class BathyDesc(C.Structure):
    _fields_ = [("abi_version", C.c_int32), ("layout", C.c_int32), ("device_mem", C.c_int32), ("botlev", C.c_void_p),
                ("stream", C.c_void_p), ("wlev", C.c_float), ("psurf1", C.c_float), ("psurf2", C.c_float),
                ("cfjon", C.c_float)]


class BathyReport(C.Structure):
    _fields_ = [("accepted", C.c_int32), ("set", C.c_int32), ("wet", C.c_int64), ("kscip_deep", C.c_int64),
                ("kscip_mid", C.c_int64), ("sbot_on", C.c_int64), ("sectors", C.c_int64), ("dry_tasks", C.c_int64),
                ("sordup_tasks", C.c_int64), ("cadzero_tasks", C.c_int64), ("refused_counts", C.c_int64 * 10),
                ("seconds", C.c_double), ("reason", C.c_char * 160)]


class Receipt(C.Structure):
    _fields_ = [("abi_version", C.c_int32), ("slot", C.c_int32), ("group", C.c_int32), ("status", C.c_int32),
                ("init_mode", C.c_int32), ("icond", C.c_int32), ("iterations", C.c_int32), ("mxitst", C.c_int32),
                ("wet_points", C.c_int32), ("accur_last", C.c_float), ("max_dhs", C.c_float), ("max_dtm", C.c_float),
                ("dabs", C.c_float), ("drel", C.c_float), ("curvat", C.c_float), ("npnts", C.c_float),
                ("dtabs", C.c_float), ("curvt", C.c_float), ("stopc_kind", C.c_int32), ("reason", C.c_char * 96)]


REFUSED_NAMES = ["slot1_wet", "kscip_shallow", "kscip_tie", "sinh_domain", "nonfinite", "sector_single", "swpsel_zero",
                 "swpsel_errors", "coastal_range", "boundary_dry"]

P = C.POINTER
_SIGS = {
    "swg_batch_abi_version": (C.c_int32, []),
    "swg_batch_have_cuda": (C.c_int32, []),
    "swg_batch_status_str": (C.c_char_p, [C.c_int32]),
    "swg_batch_default_config": (None, [P(Config)]),
    "swg_batch_last_error": (C.c_char_p, [C.c_void_p]),
    "swg_batch_create": (C.c_int32, [P(Config), C.c_char_p, P(C.c_void_p)]),
    "swg_batch_plan_bytes": (C.c_int32, [P(Config), C.c_char_p, P(C.c_int64)]),
    "swg_batch_destroy": (None, [C.c_void_p]),
    "swg_batch_info": (C.c_int32, [C.c_void_p, P(Info)]),
    "swg_batch_update_bathymetry": (C.c_int32, [C.c_void_p, C.c_int32, P(BathyDesc), P(BathyReport)]),
    "swg_batch_assign": (C.c_int32, [C.c_void_p, C.c_void_p, C.c_void_p, C.c_int32]),
    "swg_batch_init": (C.c_int32, [C.c_void_p, C.c_void_p, C.c_int32, C.c_int32, C.c_void_p]),
    "swg_batch_set_boundary": (C.c_int32, [C.c_void_p, C.c_int32, P(RA.NestBndDesc)]),
    "swg_batch_copy_boundary": (C.c_int32, [C.c_void_p, C.c_int32, C.c_int32]),
    "swg_batch_boundary": (C.c_int32, [C.c_void_p, C.c_void_p, C.c_void_p, C.c_void_p]),
    "swg_batch_solve": (C.c_int32, [C.c_void_p, C.c_void_p, C.c_int32, C.c_void_p]),
    "swg_batch_state": (C.c_int32, [C.c_void_p, P(RA.State)]),
    "swg_batch_stream_wait": (C.c_int32, [C.c_void_p, C.c_void_p]),
    "swg_batch_reader_fence": (C.c_int32, [C.c_void_p, C.c_void_p]),
    "swg_batch_synchronize": (C.c_int32, [C.c_void_p]),
    "swg_batch_download": (C.c_int32, [C.c_void_p, C.c_int32, C.c_void_p, C.c_void_p]),
    "swg_batch_group_of": (C.c_int32, [C.c_void_p, C.c_int32, P(C.c_int32)]),
    "swg_batch_grid": (C.c_int32, [C.c_void_p, C.c_void_p, C.c_void_p, C.c_void_p, P(RA.SwanParams)]),
    "swg_batch_check_solved": (C.c_int32, [C.c_void_p, C.c_void_p, C.c_int32]),
}

_lib = None


def _candidates():
    env = os.environ.get("SWG_BATCH_LIB")
    if env:
        return [env]
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    return [os.path.join(root, "build", p, "libswg_batch.so") for p in ("cuda", "cpu")]


def lib():
    """libswg_batch.so with every signature declared ($SWG_BATCH_LIB, else build/cuda, else build/cpu)."""
    global _lib
    if _lib is not None:
        return _lib
    for path in _candidates():
        if os.path.exists(path):
            L = C.CDLL(path)
            for name, (res, args) in _SIGS.items():
                f = getattr(L, name)
                f.restype, f.argtypes = res, args
            if L.swg_batch_abi_version() != ABI_VERSION:
                raise SwgBatchError(E_ABI, f"{path}: ABI {L.swg_batch_abi_version()} != {ABI_VERSION}")
            L.path = path
            _lib = L
            return L
    raise FileNotFoundError(f"libswg_batch.so not found (tried {_candidates()}; set SWG_BATCH_LIB)")


def _check(status, what, h=None):
    if status != OK:
        L = lib()
        raise SwgBatchError(status, f"{what}: {L.swg_batch_status_str(status).decode()} "
                                    f"({L.swg_batch_last_error(h).decode(errors='replace')})")


def _stream_strict(stream, what):
    """_stream_arg, but an explicit stream 0 (a handle resolving to 0) is ambiguous and refused (DLPack contract)."""
    sa = _stream_arg(stream)
    if stream is not None and sa is None:
        raise ValueError(f"{what}: stream 0 is ambiguous: pass None (legacy default stream) or a stream handle")
    return sa


def have_cuda():
    return bool(lib().swg_batch_have_cuda())


class _NativeBatch:
    """The native engine handle, destroyed exactly once when the last reference goes (owner, views, extractions)."""

    live = 0

    def __init__(self, value):
        self.value = value
        _NativeBatch.live += 1

    def __del__(self):
        v, self.value = self.value, None
        if v is not None:
            try:
                lib().swg_batch_destroy(v)
            except Exception:  # noqa: BLE001 (interpreter shutdown)
                pass
            _NativeBatch.live -= 1


def native_live():
    """Live native engines (tests: released exactly when the owner and every view / extraction are gone)."""
    return _NativeBatch.live


def _config(backend, capacity, groups, device, budget_bytes, executor, wlev, mutant):
    c = Config()
    lib().swg_batch_default_config(C.byref(c))
    if backend not in BACKENDS:
        raise ValueError(f"backend must be one of {sorted(BACKENDS)}")
    c.backend, c.capacity, c.ngroups, c.device = BACKENDS[backend], int(capacity), int(groups), int(device)
    c.budget_bytes, c.wlev, c.mutant = int(budget_bytes), float(wlev), int(mutant)
    e = executor.encode()
    if len(e) >= 16:
        raise ValueError("executor name too long")
    c.executor = e
    return c


def plan_bytes(capsule, capacity, groups=None, backend="cuda", executor="", device=0, wlev=0.0):
    """Exact arena bytes of an engine (nothing allocated)."""
    c = _config(backend, capacity, capacity if groups is None else groups, device, 0, executor, wlev, 0)
    b = C.c_int64()
    _check(lib().swg_batch_plan_bytes(C.byref(c), os.fsencode(capsule), C.byref(b)), "swg_batch_plan_bytes")
    return b.value


def auto_capacity(capsule, budget_bytes, nvariants, backend="cuda", groups_equal_capacity=True, executor="", wlev=0.0):
    """Largest capacity B <= nvariants whose exact arena (G = B groups, or G = 1) fits budget_bytes, and the tiles
    (consecutive variant ranges) that cover nvariants with that capacity.  Raises SwgBatchError(E_VRAM) when not even
    one case fits.  The byte count of every candidate is the engine's own plan (plan_bytes), never a model."""
    def bytes_of(b):
        return plan_bytes(capsule, b, b if groups_equal_capacity else 1, backend, executor, wlev=wlev)

    nvariants = int(nvariants)
    if nvariants < 1:
        raise ValueError("nvariants >= 1")
    b1 = bytes_of(1)
    if b1 > budget_bytes:
        raise SwgBatchError(E_VRAM, f"one case needs {b1} bytes > budget {budget_bytes}")
    c = 1
    if nvariants > 1:
        per = max(1, bytes_of(2) - b1)  # start at the linear estimate, then settle on the exact plan
        c = int(max(1, min(nvariants, (budget_bytes - b1) // per + 1)))
        while c > 1:
            bc = bytes_of(c)
            if bc <= budget_bytes:
                break
            c = max(1, c - max(1, (bc - budget_bytes) // per))
        while c < nvariants and bytes_of(c + 1) <= budget_bytes:
            c += 1
    cap = c
    tiles = [(s, min(nvariants, s + cap)) for s in range(0, nvariants, cap)]
    return dict(capacity=cap, bytes=bytes_of(cap), budget=int(budget_bytes), tiles=tiles, ntiles=len(tiles))


class BatchEngine:
    """One engine over a base-deck capsule (SWG_CAPSULE of the hosted SWAN front end)."""

    def __init__(self, capsule, capacity=1, groups=1, backend="cpu", device=0, budget_bytes=0, executor="",
                 wlev=0.0, mutant=0):
        L = lib()
        if backend == "cuda" and device != DEVICE_ID:
            raise ValueError(f"single-device scope: device {DEVICE_ID} only")
        c = _config(backend, capacity, groups, device, budget_bytes, executor, wlev, mutant)
        h = C.c_void_p()
        st = L.swg_batch_create(C.byref(c), os.fsencode(capsule), C.byref(h))
        if st != OK:
            raise SwgBatchError(st, f"swg_batch_create: {L.swg_batch_status_str(st).decode()} "
                                    f"({L.swg_batch_last_error(None).decode(errors='replace')})")
        self._nat = _NativeBatch(h.value)
        self.backend = backend
        i = Info()
        _check(L.swg_batch_info(self._nat.value, C.byref(i)), "swg_batch_info", self._nat.value)
        self.info = {f: getattr(i, f) for f, _ in Info._fields_ if f != "pnums"}
        self.info["pnums"] = list(i.pnums)
        self.capacity, self.ngroups = i.capacity, i.ngroups
        self.mxc, self.myc, self.mcgrd, self.mdc, self.msc = i.mxc, i.myc, i.mcgrd, i.mdc, i.msc
        self.nbnd = i.nbnd
        kg = np.empty(self.mxc * self.myc, np.int32)
        sig = np.empty(self.msc, np.float32)
        sdir = np.empty(self.mdc * 6, np.float32)
        prm = RA.SwanParams()
        _check(L.swg_batch_grid(self._nat.value, kg.ctypes.data, sig.ctypes.data, sdir.ctypes.data, C.byref(prm)),
               "swg_batch_grid", self._nat.value)
        self.grid = dict(mxc=self.mxc, myc=self.myc, mcgrd=self.mcgrd, mdc=self.mdc, msc=self.msc, kgrpnt=kg,
                         spcsig=sig, spcdir=sdir)
        self._params = {f: getattr(prm, f) for f, _ in RA.SwanParams._fields_ if f not in ("abi_version", "ovexcv")}
        self._plans = weakref.WeakSet()  # native handles of the RoiPlans made by roi_plan() (foreign plans are refused)

    # ---- lifetime --------------------------------------------------------------------------------------------
    @property
    def closed(self):
        return self._nat is None

    def _h(self):
        if getattr(self, "_nat", None) is None:
            raise ValueError("BatchEngine is closed")
        return self._nat.value

    def close(self):
        """End this owner: every later call raises ValueError.  The native engine is destroyed now, or when the last
        exported view / in-flight extraction holding it is gone."""
        self._nat = None
        self._plans = weakref.WeakSet()

    def __del__(self):
        try:
            self.close()
        except Exception:  # noqa: BLE001
            pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    # ---- argument checks -------------------------------------------------------------------------------------
    def _slots(self, slots, name="slots"):
        a = np.ascontiguousarray(slots, dtype=np.int64)
        if a.ndim != 1 or a.size < 1:
            raise ValueError(f"{name}: non-empty one-dimensional sequence required")
        if a.min() < 0 or a.max() >= self.capacity:
            raise IndexError(f"{name}: slot out of range 0..{self.capacity - 1}")
        if np.unique(a).size != a.size:
            raise ValueError(f"{name}: duplicate slot")
        return a.astype(np.int32)

    # ---- groups ----------------------------------------------------------------------------------------------
    def update_bathymetry(self, group, botlev=None, layout="nodes", wlev=None, alpha=None, gamma=None, cfjon=None,
                          stream=None):
        """Rebuild group `group` from BOTLEV (numpy [MYC][MXC] / [MXC*MYC] nodes or [MCGRD] compressed; on CUDA also a
        device array: DeviceArray / raw int address with `stream` = its producer stream) and the group parameters
        (None = keep the group's current value; botlev=None keeps the group's CURRENT BOTLEV, never the base deck's).  Refusals raise SwgBatchError(E_REFUSED) with .report; nothing is
        published then.  Returns the report dict."""
        h = self._h()
        if not 0 <= int(group) < self.ngroups:
            raise IndexError(f"group {group} out of range 0..{self.ngroups - 1}")
        lay = {"nodes": 0, "compressed": 1}[layout]
        need = self.mxc * self.myc if lay == 0 else self.mcgrd
        keep, dev, ptr = None, 0, None
        if stream is not None and botlev is not None and not isinstance(botlev, np.ndarray):
            _stream_strict(stream, "update_bathymetry")
        elif stream is not None:
            raise ValueError("update_bathymetry: stream applies to device botlev only")
        if botlev is not None:
            if isinstance(botlev, np.ndarray):
                keep = np.ascontiguousarray(botlev, dtype=np.float32)
                if keep.size != need:
                    raise ValueError(f"botlev: {keep.size} values, layout {layout} needs {need}")
                ptr = keep.ctypes.data
            elif isinstance(botlev, (int, np.integer)) or hasattr(botlev, "ptr"):
                if self.backend != "cuda":
                    raise ValueError("device botlev on a cpu engine")
                if hasattr(botlev, "ptr"):
                    if getattr(botlev, "size", need) < need or getattr(botlev, "dtype", np.float32) != np.float32:
                        raise ValueError("botlev device array: float32 with enough elements required")
                    keep, ptr = botlev, botlev.ptr
                    if ptr is None:
                        raise ValueError("botlev device array has been freed")
                else:
                    ptr = int(botlev)
                dev = 1
            else:
                raise TypeError("botlev: numpy array, DeviceArray or raw device address")
        cur = self._group_params(group)
        d = BathyDesc(ABI_VERSION, lay, dev, ptr, _stream_strict(stream, "update_bathymetry") if dev else None,
                      cur["wlev"] if wlev is None else float(wlev), cur["alpha"] if alpha is None else float(alpha),
                      cur["gamma"] if gamma is None else float(gamma), cur["cfjon"] if cfjon is None else float(cfjon))
        r = BathyReport()
        st = lib().swg_batch_update_bathymetry(h, int(group), C.byref(d), C.byref(r))
        rep = {f: getattr(r, f) for f, _ in BathyReport._fields_ if f not in ("refused_counts", "reason")}
        rep["refused_counts"] = dict(zip(REFUSED_NAMES, list(r.refused_counts)))
        rep["reason"] = r.reason.decode(errors="replace")
        del keep
        if st == E_REFUSED:
            raise SwgBatchError(st, "update refused: " + rep["reason"], rep)
        _check(st, "swg_batch_update_bathymetry", h)
        self._gp[int(group)] = dict(wlev=d.wlev, alpha=d.psurf1, gamma=d.psurf2, cfjon=d.cfjon)
        return rep

    def _group_params(self, g):
        if not hasattr(self, "_gp"):
            base = dict(wlev=self.info["wlev"], alpha=self.info["psurf1"], gamma=self.info["psurf2"], cfjon=self.info["cfjon"])
            self._gp = [dict(base) for _ in range(self.ngroups)]
        return self._gp[int(g)]

    def assign(self, slots, groups):
        h = self._h()
        s = self._slots(slots)
        g = np.ascontiguousarray(groups, dtype=np.int64)
        if g.shape != s.shape:
            raise ValueError("groups: one group per slot")
        if g.min() < 0 or g.max() >= self.ngroups:
            raise IndexError(f"group out of range 0..{self.ngroups - 1}")
        g = g.astype(np.int32)
        for i in g:
            self._group_params(i)
        _check(lib().swg_batch_assign(h, s.ctypes.data, g.ctypes.data, s.size), "swg_batch_assign", h)

    def group_of(self, slot):
        h = self._h()
        g = C.c_int32()
        _check(lib().swg_batch_group_of(h, int(slot), C.byref(g)), "swg_batch_group_of", h)
        return g.value

    def init(self, slots, mode="cold", src=None):
        """cold: SWAN cold start; warm: ICOND = 4 from the slot's own state; reset: ICOND = 4 from src[i]."""
        h = self._h()
        s = self._slots(slots)
        m = INIT[mode]
        sp = None
        if m == INIT["reset"]:
            if src is None:
                raise ValueError("reset: src slots required")
            sa = np.ascontiguousarray(src, dtype=np.int64)
            if sa.shape != s.shape:
                raise ValueError("src: one source slot per slot")
            if sa.min() < 0 or sa.max() >= self.capacity:
                raise IndexError("src slot out of range")
            sa = sa.astype(np.int32)
            sp = sa.ctypes.data
        elif src is not None:
            raise ValueError(f"src given for mode {mode}")
        _check(lib().swg_batch_init(h, s.ctypes.data, s.size, m, sp), "swg_batch_init", h)

    def set_boundary(self, slot, spectra, xp, yp, layout="dir_fast", time_s=0.0):
        """Boundary spectra of one slot from pre-transformed nest arrays [nbnd][MDC*MSC] at the exact boundary point
        coordinates (applied at the slot's next init)."""
        h = self._h()
        if not 0 <= int(slot) < self.capacity:
            raise IndexError("slot out of range")
        sp = np.ascontiguousarray(spectra, np.float32)
        x, y = np.ascontiguousarray(xp, np.float32), np.ascontiguousarray(yp, np.float32)
        if sp.size != self.nbnd * self.mdc * self.msc or x.size != self.nbnd or y.size != self.nbnd:
            raise ValueError(f"boundary arrays: {self.nbnd} rows of {self.mdc * self.msc} bins required")
        sig = self.grid["spcsig"]
        d1 = np.ascontiguousarray(self.grid["spcdir"][:self.mdc], np.float32)
        d = RA.NestBndDesc(RA.ABI_VERSION, self.nbnd, self.mdc, self.msc,
                           {"dir_fast": RA.LAYOUT_DIR_FAST, "freq_fast": RA.LAYOUT_FREQ_FAST}[layout], 0, sp.ctypes.data,
                           x.ctypes.data, y.ctypes.data, sig.ctypes.data, d1.ctypes.data, float(time_s))
        _check(lib().swg_batch_set_boundary(h, int(slot), C.byref(d)), "swg_batch_set_boundary", h)

    def boundary(self):
        """The deck's boundary rows: dict(xp, yp [nbnd] exact problem coordinates, spectra [nbnd][MDC*MSC] DirFast)."""
        h = self._h()
        xp, yp = np.empty(self.nbnd, np.float32), np.empty(self.nbnd, np.float32)
        sp = np.empty((self.nbnd, self.mdc * self.msc), np.float32)
        _check(lib().swg_batch_boundary(h, xp.ctypes.data, yp.ctypes.data, sp.ctypes.data), "swg_batch_boundary", h)
        return dict(xp=xp, yp=yp, spectra=sp)

    def copy_boundary(self, dst, src):
        """Boundary spectra of slot dst := those slot src was last initialised with (applied at dst's next init)."""
        h = self._h()
        if not (0 <= int(dst) < self.capacity and 0 <= int(src) < self.capacity):
            raise IndexError("slot out of range")
        _check(lib().swg_batch_copy_boundary(h, int(dst), int(src)), "swg_batch_copy_boundary", h)

    def solve(self, slots):
        """Solve the listed slots together; one receipt dict per slot (NUM STOPC pinned)."""
        h = self._h()
        s = self._slots(slots)
        r = (Receipt * s.size)()
        _check(lib().swg_batch_solve(h, s.ctypes.data, s.size, r), "swg_batch_solve", h)
        out = []
        for x in r:
            d = {f: getattr(x, f) for f, _ in Receipt._fields_ if f != "reason"}
            d["reason"] = x.reason.decode(errors="replace")
            d["status_name"] = STATUS.get(x.status, "unknown")
            out.append(d)
        return out

    def download(self, slot, compda=False):
        """Host copies of one slot: AC2 [MCGRD][MDC*MSC] (DirFast) and optionally COMPDA [MCMVAR][MCGRD]."""
        h = self._h()
        if not 0 <= int(slot) < self.capacity:
            raise IndexError("slot out of range")
        ac2 = np.empty((self.mcgrd, self.mdc * self.msc), np.float32)
        cp = np.empty((self.info["mcmvar"], self.mcgrd), np.float32) if compda else None
        _check(lib().swg_batch_download(h, int(slot), ac2.ctypes.data, cp.ctypes.data if compda else None),
               "swg_batch_download", h)
        return (ac2, cp) if compda else ac2

    def synchronize(self):
        h = self._h()
        _check(lib().swg_batch_synchronize(h), "swg_batch_synchronize", h)

    def fence(self, stream):
        """Every later engine operation waits (device side) for the work enqueued on `stream` so far."""
        h = self._h()
        if stream is None:
            raise ValueError("fence: a stream handle is required (None / 0 would be a no-op: ambiguous)")
        sa = _stream_strict(stream, "fence")
        _check(lib().swg_batch_reader_fence(h, sa), "swg_batch_reader_fence", h)

    def check_solved(self, slots):
        h = self._h()
        s = self._slots(slots)
        _check(lib().swg_batch_check_solved(h, s.ctypes.data, s.size), "swg_batch_check_solved", h)

    def cold_verify(self, plan, finalists, scratch, stream=None):
        """Cold finalist check (ADR-0005 §2.5): each finalist slot (typically an ICOND = 4 warm continuation) is
        re-solved from a SWAN cold start of the same group AND the same boundary spectra (its applied set_boundary
        spectra or the deck's, copied bitwise) in a scratch slot; both are extracted with `plan`.
        Returns dict(warm, cold: values [n][n_roi][nqty], wet_warm / wet_cold masks, max_abs_diff per quantity
        (OVEXCV-aware: exception cells must coincide), receipts_cold).  The warm result is SWAN's ICOND = 4 answer;
        the difference to the cold answer is the warm-start effect the caller judges against its own tolerance."""
        f = self._slots(finalists, "finalists")
        sc = self._slots(scratch, "scratch")
        if f.size != sc.size or np.intersect1d(f, sc).size:
            raise ValueError("one distinct scratch slot per finalist required")
        self.check_solved(f)
        groups = [self.group_of(int(x)) for x in f]
        self.assign(sc, groups)
        for a, b in zip(sc, f):
            self.copy_boundary(int(a), int(b))  # the finalist's exact applied boundary forcing
        self.init(sc, "cold")
        rc = self.solve(sc)
        both = np.concatenate([f, sc]).astype(np.int32)
        self.extract(plan, both, stream=stream)
        out = plan.download(stream=stream)
        v = out["values"]
        n = f.size
        warm, cold = v[:n], v[n:]
        res = dict(warm=warm, cold=cold, receipts_cold=rc, max_abs_diff={}, exception_mismatch={})
        if "wet_mask" in out:
            res["wet_warm"], res["wet_cold"] = out["wet_mask"][:n], out["wet_mask"][n:]
        for i, q in enumerate(plan.quantities):
            ov = np.float32(RA_OVEXCV[q])
            ew, ec = warm[..., i] == ov, cold[..., i] == ov
            both = ~ew & ~ec
            res["exception_mismatch"][q] = int(np.sum(ew != ec))
            d = np.abs(warm[..., i][both].astype(np.float64) - cold[..., i][both].astype(np.float64))
            res["max_abs_diff"][q] = float(d.max()) if d.size else 0.0
        return res

    # ---- zero-copy ROI ---------------------------------------------------------------------------------------
    def _state(self):
        h = self._h()
        st = RA.State()
        _check(lib().swg_batch_state(h, C.byref(st)), "swg_batch_state", h)
        return st

    def roi_plan(self, roi_nodes, quantities, sparse=(), spec_layout="dir_fast", wet_mask=True, witness=False,
                 params=None):
        """A RoiPlan on this engine's grid, SWAN scalars and backend, with capacity = the engine's."""
        self._h()
        if spec_layout != "dir_fast":
            raise ValueError("the engine's AC2 is DirFast")
        p = dict(self._params)
        if params:
            p.update(params)
        plan = RoiPlan(self.grid, p, roi_nodes, quantities, self.capacity, backend=self.backend, sparse=sparse,
                       spec_layout=spec_layout, wet_mask=wet_mask, witness=witness)
        plan._swg_engine_id = id(self._nat)
        self._plans.add(plan._hnd)
        return plan

    def extract(self, plan, slots, stream=None):
        """swg_roi_extract of the listed solved slots straight from the engine's resident state (zero copy)."""
        h = self._h()
        if not isinstance(plan, RoiPlan) or plan.closed or getattr(plan, "_swg_engine_id", None) != id(self._nat) or \
                plan._hnd not in self._plans:
            raise ValueError("plan was not made by this engine's roi_plan() (or is closed)")
        s = self._slots(slots)
        self.check_solved(s)
        sa = _stream_arg(stream)
        if self.backend == "cuda" and stream is not None and sa is None:
            raise ValueError("stream 0 is ambiguous: pass None (legacy default stream) or a stream handle")
        _check(lib().swg_batch_stream_wait(h, sa), "swg_batch_stream_wait", h)
        st = self._state()
        ps = plan.state(int(st.ac2), int(st.dep2), qb=int(st.qb) if st.qb else None, dsxs=int(st.dsxs) if st.dsxs else None,
                        ubot=int(st.ubot) if st.ubot else None, ac2_slot_stride=st.ac2_slot_stride,
                        ac2_point_stride=st.ac2_point_stride, col_slot_stride=st.col_slot_stride)
        ps._keep.append(self._nat)  # the arena outlives the extraction (retained by the plan until complete)
        n = plan.extract(ps, s, stream=stream)
        if self.backend == "cuda" and sa is not None:
            _check(lib().swg_batch_reader_fence(h, sa), "swg_batch_reader_fence", h)  # next solve after the read
        return n

    def views(self):
        """DLPack Buffers of the resident state: "ac2" [capacity][MCGRD][MDC*MSC] (DirFast) and "columns"
        [capacity][4][MCGRD] = DEP2, QB, DISSURF, UBOT of each slot's last solve.  Each keeps the native engine alive; on CUDA
        `__dlpack__(stream=s)` makes `s` wait for every engine operation so far (call fence(s) before the next
        engine operation if `s` still reads them)."""
        self._h()
        st = self._state()
        nat = self._nat
        cuda = self.backend == "cuda"
        dev = kDLCUDA if cuda else kDLCPU
        ready = None
        if cuda:
            def ready(s, nat=nat):
                _check(lib().swg_batch_stream_wait(nat.value, s), "swg_batch_stream_wait", nat.value)
        nb = self.mdc * self.msc
        if st.ac2_point_stride != nb or st.ac2_slot_stride != self.mcgrd * nb or st.col_slot_stride != 4 * self.mcgrd:
            raise RuntimeError("unexpected engine view strides")
        dv = DEVICE_ID if cuda else 0
        out = {"ac2": Buffer(int(st.ac2), (self.capacity, self.mcgrd, nb), np.float32, dev, dv, owner=nat, ready=ready),
               # [slot][DEP2, QB, DISSURF, UBOT][k]; the QB / DISSURF rows are meaningless when the deck has no such column
               "columns": Buffer(int(st.dep2), (self.capacity, 4, self.mcgrd), np.float32, dev, dv, owner=nat, ready=ready)}
        return out
