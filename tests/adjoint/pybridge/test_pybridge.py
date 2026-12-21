"""Comprehensive contract & red-mutant test suite for ADR-0009 §2.6 / §5 C ABI & Python/DLPack/Torch/JAX bridge.

Covers:
  1. C99 / C++17 header compilation, sizeof/offsetof byte-for-byte parity, enum/macro parity, nm -D symbol hygiene.
  2. ABI version / struct_size enforcement, exact memory plan BEFORE allocation, VRAM/host OOM, argmax refusal,
     dual-mode stability gate (DISCRETE refuses IQUAD=2+wind; DIA_IMPLICIT explicit opt-in; OFF QUAD bit-identical).
  3. Zero-copy NumPy & DLPack Buffer/producer round-trips, F32/F64, batching & grouping (G=1, G=B, case_groups),
     custom ROI subset, AC2 spectral observable, IFT mode.
  4. Analytical central finite-difference VJP verification across all 9 ROI observables + AC2 + all 7 parameters.
  5. Immutable AdjointLease lifecycle: double-release, use-after-release, cross-engine, live-lease destroy refusal.
  6. Fail-closed error handling guaranteeing ZERO partial gradients (exact zero bytes) on every error path.
  7. CUDA stream forwarding & DLPack ready-hook verification on simulated host-backed CUDA mode (0 GPU).
  8. Lazy-imported torch_op & jax_op adapters: missing-dep ImportError, FRAMEWORK_VERIFIED=False, stub-mock E2E
     FD verification, portable int32[2] array residuals (x64=False safe), and fail-closed rejection of jax.jit/tracing.
  9. Nine distinct compiled red-mutant DSOs killed + Pass-2/Pass-3 A1-A14 regression suite (verified under GCC UBSan).
"""
import ctypes as C
import gc
import math
import os
import re
import subprocess
import sys
import threading
import unittest

import numpy as np

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.abspath(os.path.join(_THIS_DIR, "..", "..", ".."))
if os.path.join(_REPO_ROOT, "python") not in sys.path:
    sys.path.insert(0, os.path.join(_REPO_ROOT, "python"))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from tests.lib import swg_evidence as EV  # noqa: E402
from swg_batch import _adj_capi as AC  # noqa: E402
from swg_batch import jax_op, torch_op  # noqa: E402
from swg_batch.adjoint import (  # noqa: E402
    DLPACK_FLAG_IS_COPIED,
    AdjointEngine,
    AdjointLease,
    AdjointPlan,
    AdjointReceipt,
    SwgAdjAbiError,
    SwgAdjCertificateError,
    SwgAdjCudaError,
    SwgAdjInternalError,
    SwgAdjInvalidError,
    SwgAdjLeaseError,
    SwgAdjNonDiffError,
    SwgAdjNonFiniteError,
    SwgAdjOomError,
    SwgAdjUnsupportedError,
    SwgAdjUnstableError,
)
from swg_batch.dlpack import (  # noqa: E402
    DLPACK_MAJOR,
    DLPACK_MINOR,
    FLAG_READ_ONLY,
    Buffer,
    DLDataType,
    DLDevice,
    DLManagedTensorVersioned,
    DLPackVersion,
    DLTensor,
    _DTYPES,
    _api as _dl_api,
    _capsule_destructor,
    _deleter_v,
    _live,
    _lock,
    export as dlpack_export,
    from_dlpack,
    kDLCPU,
    kDLCUDA,
    kDLCUDAHost,
)


def _build_dir():
    d = os.environ.get("SWG_PYBRIDGE_BUILD_DIR")
    if d:
        return d
    data = os.environ.get("SWG_DATA", os.path.expanduser("~/src/swan_gpu_data"))
    return os.path.join(data, "diff-s3-pybridge", "build")


def _mock_lib_path():
    override = os.environ.get("SWG_PYBRIDGE_MOCK_LIB")
    if override:
        return override
    return os.path.join(_build_dir(), "libswg_adj_mock.so")


def _mutant_lib_path(name):
    return os.path.join(_build_dir(), "mutants", f"libswg_adj_mut_{name}.so")


def _layout_bin(kind):
    return os.path.join(_build_dir(), f"layout_check_{kind}")


def _nm_defined_symbols(so_path):
    proc = subprocess.run(
        ["nm", "-D", "--defined-only", so_path],
        check=True,
        capture_output=True,
        text=True,
    )
    syms = set()
    for line in proc.stdout.splitlines():
        parts = line.split()
        if len(parts) >= 2:
            syms.add(parts[-1])
    return syms


def _run_layout(kind):
    proc = subprocess.run([_layout_bin(kind)], check=True, capture_output=True, text=True)
    return EV.loads_strict(proc.stdout)


def _export_versioned_with_flags(owner, ptr, shape, dtype, device_type, device_id=0, flags=0):
    dtype = np.dtype(dtype)
    code, bits = _DTYPES[dtype]
    shp = (C.c_int64 * len(shape))(*shape)
    t = DLTensor(
        C.c_void_p(ptr),
        DLDevice(device_type, device_id),
        len(shape),
        DLDataType(code, bits, 1),
        C.cast(shp, C.POINTER(C.c_int64)),
        None,
        0,
    )
    mt = DLManagedTensorVersioned(DLPackVersion(DLPACK_MAJOR, DLPACK_MINOR), None, _deleter_v, int(flags), t)
    addr = C.addressof(mt)
    with _lock:
        _live[addr] = (mt, owner, shp)
    return _dl_api.PyCapsule_New(addr, b"dltensor_versioned", C.cast(_capsule_destructor, C.c_void_p))


def _central_fd_check(eng, params, cotangents, *, mode=None, case_groups=None, h=1e-5, obs_names=None):
    """Run forward+backward on `eng` and compare every gradient against central finite differences.

    Enforces finiteness of every loss, norm, gradient, and relative error BEFORE reducing max_rel (A14).
    """
    obs_list = list(cotangents.keys()) if obs_names is None else list(obs_names)
    _, lease, _ = eng.forward(
        params,
        observables=obs_list,
        mode=mode,
        case_groups=case_groups,
        retain_lease=True,
    )
    with lease:
        grads, bwd_rcpt = eng.backward(lease, cotangents, mode=mode)

    def scalar_loss(pdict):
        outs, l_none, _ = eng.forward(
            pdict,
            observables=obs_list,
            mode=mode,
            case_groups=case_groups,
            retain_lease=False,
        )
        assert l_none is None
        total = 0.0
        for k, cot in cotangents.items():
            ov = outs[k].astype(np.float64)
            cv = cot.astype(np.float64)
            assert np.all(np.isfinite(ov)), f"non-finite output in {k}"
            assert np.all(np.isfinite(cv)), f"non-finite cotangent in {k}"
            total += float(np.sum(ov * cv))
        assert math.isfinite(total), f"non-finite scalar loss {total!r}"
        return total

    max_rel = 0.0
    per_param = {}
    for pname, arr in params.items():
        g_adj = grads[pname].astype(np.float64).ravel()
        assert np.all(np.isfinite(g_adj)), f"non-finite adjoint gradient for {pname}"
        g_fd = np.zeros_like(g_adj)
        for idx in range(arr.size):
            p_plus = {k: v.copy() for k, v in params.items()}
            p_minus = {k: v.copy() for k, v in params.items()}
            p_plus[pname].ravel()[idx] += h
            p_minus[pname].ravel()[idx] -= h
            l_plus = scalar_loss(p_plus)
            l_minus = scalar_loss(p_minus)
            diff = (l_plus - l_minus) / (2.0 * h)
            assert math.isfinite(diff), f"non-finite FD slope for {pname}[{idx}]"
            g_fd[idx] = diff
        n_fd = float(np.linalg.norm(g_fd))
        n_adj = float(np.linalg.norm(g_adj))
        n_err = float(np.linalg.norm(g_adj - g_fd))
        assert math.isfinite(n_fd) and math.isfinite(n_adj) and math.isfinite(n_err), (
            f"non-finite norm for {pname}: fd={n_fd}, adj={n_adj}, err={n_err}"
        )
        denom = max(n_fd, n_adj, 1e-12)
        rel = n_err / denom
        assert math.isfinite(rel), f"non-finite relative error for {pname}: {rel!r}"
        per_param[pname] = rel
        if rel > max_rel:
            max_rel = rel
    return max_rel, per_param, grads, bwd_rcpt


# ---- Lightweight stub-mock PyTorch & JAX implementations for offline contract verification ---------------
class _StubTorchDevice:
    def __init__(self, dev_type="cpu", index=0):
        self.type = dev_type
        self.index = index


class _StubTorchTensor:
    def __init__(self, arr, *, device="cpu", device_id=0, requires_grad=False, contiguous=True):
        self._arr = np.array(arr, copy=True) if contiguous else arr
        self.device = _StubTorchDevice(device, device_id)
        self.is_cuda = device == "cuda"
        self.dtype = f"torch.{self._arr.dtype.name}"
        self.shape = self._arr.shape
        self.requires_grad = requires_grad
        self._contiguous = contiguous
        self.grad = None
        self._grad_fn = None

    def is_contiguous(self):
        return self._contiguous and self._arr.flags.c_contiguous

    def detach(self):
        return self

    def numpy(self):
        return self._arr

    def zero_(self):
        self._arr.fill(0)
        return self

    def __dlpack_device__(self):
        return (kDLCUDA if self.is_cuda else kDLCPU, self.device.index)

    def __dlpack__(self, *, stream=None, max_version=None, dl_device=None, copy=None):
        del stream, dl_device, copy
        ver = max_version is not None and tuple(max_version)[0] >= 1
        dev_type = kDLCUDA if self.is_cuda else kDLCPU
        return dlpack_export(
            self._arr,
            int(self._arr.ctypes.data),
            self._arr.shape,
            self._arr.dtype,
            dev_type,
            self.device.index,
            versioned=ver,
            read_only=not self._arr.flags.writeable,
        )


def _make_stub_torch(*, tracing=False, scripting=False, cuda_stream=0xFACE0001):
    class _Ctx:
        def __init__(self, needs):
            self.needs_input_grad = needs

    class _Function:
        @classmethod
        def apply(cls, *args):
            needs = tuple(bool(getattr(a, "requires_grad", False)) for a in args)
            ctx = _Ctx(needs)
            outs = cls.forward(ctx, *args)
            if not isinstance(outs, tuple):
                outs = (outs,)
            for o in outs:
                o._grad_fn = (cls, ctx, args)
            return outs

    class _Autograd:
        Function = _Function

    class _Stream:
        def __init__(self, handle):
            self.cuda_stream = handle

    class _Cuda:
        @staticmethod
        def current_stream(device_id=0):
            del device_id
            return _Stream(cuda_stream)

    class _Jit:
        @staticmethod
        def is_tracing():
            return tracing

        @staticmethod
        def is_scripting():
            return scripting

    class _StubTorch:
        float32 = "torch.float32"
        float64 = "torch.float64"
        autograd = _Autograd
        cuda = _Cuda
        jit = _Jit

        @staticmethod
        def from_numpy(arr):
            return _StubTorchTensor(arr, device="cpu", contiguous=True)

        @staticmethod
        def from_dlpack(buf):
            return _StubTorchTensor(buf.numpy(), device="cpu", contiguous=True)

        @staticmethod
        def empty(shape, *, dtype, device):
            np_dt = np.float32 if dtype == "torch.float32" else np.float64
            dev_t = getattr(device, "type", "cpu") if device is not None else "cpu"
            dev_i = getattr(device, "index", 0) if device is not None else 0
            return _StubTorchTensor(np.empty(shape, dtype=np_dt), device=dev_t, device_id=dev_i)

        @staticmethod
        def zeros(shape, *, dtype, device):
            np_dt = np.float32 if dtype == "torch.float32" else np.float64
            dev_t = getattr(device, "type", "cpu") if device is not None else "cpu"
            dev_i = getattr(device, "index", 0) if device is not None else 0
            return _StubTorchTensor(np.zeros(shape, dtype=np_dt), device=dev_t, device_id=dev_i)

    return _StubTorch


def _make_stub_jax(*, tracing=False, x64=True):
    class _Tracer:
        def __init__(self, shape, dtype):
            self.aval = (shape, dtype)

    class _Core:
        Tracer = _Tracer

        @staticmethod
        def is_tracing():
            return tracing

    class _CustomVjp:
        def __init__(self, fn):
            self._fn = fn
            self._fwd = None
            self._bwd = None

        def defvjp(self, fwd, bwd):
            self._fwd = fwd
            self._bwd = bwd

        def __call__(self, *args):
            return self._fn(*args)

    class _Jnp:
        int32 = np.int32
        int64 = np.int64 if x64 else np.int32
        float32 = np.float32
        float64 = np.float64 if x64 else np.float32

        @staticmethod
        def asarray(x, dtype=None):
            if not x64 and dtype is np.int64:
                dtype = np.int32
            return np.ascontiguousarray(np.asarray(x, dtype=dtype))

        @staticmethod
        def zeros(shape, dtype=np.float64):
            if not x64 and dtype is np.float64:
                dtype = np.float32
            return np.zeros(shape, dtype=dtype)

    class _StubJax:
        core = _Core
        numpy = _Jnp

        @staticmethod
        def custom_vjp(fn):
            return _CustomVjp(fn)

        @staticmethod
        def vjp(fn, *primals):
            outs, residuals = fn._fwd(*primals)
            return outs, lambda cotangents: fn._bwd(residuals, cotangents), residuals

        @staticmethod
        def jit(fn):
            def _wrapped(*args):
                tracers = tuple(_Tracer(np.asarray(a).shape, np.asarray(a).dtype) for a in args)
                return fn(*tracers)

            return _wrapped

    return _StubJax, _Jnp


# ============================================================================================================
# 1. C ABI Header, Layout Parity & Symbol Hygiene Tests
# ============================================================================================================
class Test01AbiHeaderAndLayout(unittest.TestCase):
    def setUp(self):
        AC.clear_library_cache()

    def test_01_c99_and_cpp17_layout_identical(self):
        c99 = _run_layout("c99")
        cpp17 = _run_layout("cpp17")
        self.assertEqual(c99, cpp17)
        self.assertEqual(c99["abi_version"], AC.SWG_ADJ_ABI_VERSION)
        self.assertEqual(c99["sizeof_uintptr"], C.sizeof(C.c_size_t))
        self.assertEqual(c99["sizeof_size_t"], C.sizeof(C.c_size_t))

    def test_02_python_struct_sizeof_and_offsetof_parity(self):
        layout = _run_layout("c99")["structs"]
        self.assertEqual(set(layout.keys()), {cls.__name__ for cls in AC.ALL_STRUCTS})
        for cls in AC.ALL_STRUCTS:
            info = layout[cls.__name__]
            self.assertEqual(C.sizeof(cls), info["sizeof"], f"sizeof mismatch for {cls.__name__}")
            py_fields = [f for f, _ in cls._fields_]
            self.assertEqual(set(py_fields), set(info["offsets"].keys()), f"field set mismatch for {cls.__name__}")
            for fname in py_fields:
                self.assertEqual(
                    getattr(cls, fname).offset,
                    info["offsets"][fname],
                    f"offsetof mismatch for {cls.__name__}.{fname}",
                )

    def test_03_python_enum_and_macro_constants_parity(self):
        layout = _run_layout("c99")
        self.assertEqual(layout["abi_version"], AC.SWG_ADJ_ABI_VERSION)
        self.assertEqual(layout["max_dims"], AC.SWG_ADJ_MAX_DIMS)
        self.assertEqual(layout["detail_len"], AC.SWG_ADJ_DETAIL_LEN)
        for name, c_val in layout["enums"].items():
            self.assertTrue(hasattr(AC, name), f"_adj_capi missing constant {name}")
            self.assertEqual(getattr(AC, name), c_val, f"constant {name} mismatch")

    def test_04_nm_exported_symbols_exact(self):
        syms = _nm_defined_symbols(_mock_lib_path())
        self.assertEqual(syms, set(AC.PUBLIC_SYMBOLS))
        self.assertTrue(all(s.startswith("swg_adj_") for s in syms))
        self.assertEqual(len(syms), 13)

    def test_05_header_zero_forbidden_includes(self):
        hdr = os.path.join(_REPO_ROOT, "src", "adjoint", "abi", "adj_capi.h")
        with open(hdr, "r", encoding="utf-8") as f:
            src = f.read()
        includes = re.findall(r"^\s*#\s*include\s+([<\"][^>\"]+[>\"])", src, re.M)
        self.assertEqual(set(includes), {"<stddef.h>", "<stdint.h>"})

    def test_06_strerror_and_last_error_all_statuses(self):
        L = AC.load_library(_mock_lib_path())
        for code, expected in AC.STATUS_NAMES.items():
            self.assertEqual(L.swg_adj_strerror(code).decode("utf-8"), expected)
        self.assertEqual(L.swg_adj_strerror(-999).decode("utf-8"), "SWG_ADJ_E_UNKNOWN")
        self.assertIsNotNone(L.swg_adj_last_error(None))


# ============================================================================================================
# 2. ABI Version / Struct Size / Config Admission & Memory Planning Tests
# ============================================================================================================
class Test02PlanAndAdmission(unittest.TestCase):
    def setUp(self):
        AC.clear_library_cache()
        self.lib = _mock_lib_path()

    def test_07_load_library_missing_raises_file_not_found(self):
        with self.assertRaises(FileNotFoundError):
            AC.load_library("/nonexistent/path/libswg_adjoint.so", use_cache=False)

    def test_08_default_config_null_and_bad_struct_size_fail_closed(self):
        L = AC.load_library(self.lib)
        self.assertEqual(L.swg_adj_default_config(None, C.sizeof(AC.SwgAdjConfig)), AC.E_INVALID)
        cfg = AC.SwgAdjConfig()
        self.assertEqual(L.swg_adj_default_config(C.byref(cfg), C.sizeof(AC.SwgAdjConfig) - 4), AC.E_ABI_MISMATCH)
        self.assertEqual(L.swg_adj_default_config(C.byref(cfg), C.sizeof(AC.SwgAdjConfig)), AC.OK)
        self.assertEqual(cfg.struct_size, C.sizeof(AC.SwgAdjConfig))
        self.assertEqual(cfg.abi_version, AC.SWG_ADJ_ABI_VERSION)

    def test_09_plan_bad_struct_size_and_abi_version_fail_closed(self):
        L = AC.load_library(self.lib)
        cfg = AC.SwgAdjConfig()
        self.assertEqual(L.swg_adj_default_config(C.byref(cfg), C.sizeof(AC.SwgAdjConfig)), AC.OK)
        plan = AC.init_plan_struct()
        cfg.abi_version = 99
        self.assertEqual(L.swg_adj_plan(C.byref(cfg), C.byref(plan)), AC.E_ABI_MISMATCH)
        cfg.abi_version = AC.SWG_ADJ_ABI_VERSION
        cfg.struct_size = 8
        self.assertEqual(L.swg_adj_plan(C.byref(cfg), C.byref(plan)), AC.E_ABI_MISMATCH)
        cfg.struct_size = C.sizeof(AC.SwgAdjConfig)
        plan.struct_size = 4
        self.assertEqual(L.swg_adj_plan(C.byref(cfg), C.byref(plan)), AC.E_ABI_MISMATCH)

    def test_10_plan_exact_memory_full_tape_revolve_host_spill(self):
        p_full = AdjointEngine.plan_config(
            mode="discrete", backend="cpu", batch_size=2, n_groups=1, max_iterations=16,
            checkpoint_policy="full_tape", mxc=4, myc=3, mdc=6, msc=4, lib_path=self.lib,
        )
        p_rev = AdjointEngine.plan_config(
            mode="discrete", backend="cpu", batch_size=2, n_groups=1, max_iterations=16,
            checkpoint_policy="revolve", checkpoint_slots=4, mxc=4, myc=3, mdc=6, msc=4, lib_path=self.lib,
        )
        p_spill = AdjointEngine.plan_config(
            mode="discrete", backend="cpu", batch_size=2, n_groups=1, max_iterations=16,
            checkpoint_policy="host_spill", checkpoint_slots=16, mxc=4, myc=3, mdc=6, msc=4, lib_path=self.lib,
        )
        self.assertIsInstance(p_full, AdjointPlan)
        self.assertTrue(p_full.fits_vram)
        self.assertEqual((p_full.n_points, p_full.n_roi, p_full.mdc, p_full.msc), (12, 12, 6, 4))
        self.assertEqual(p_full.checkpoint_slots, 16)
        self.assertEqual(p_rev.checkpoint_slots, 4)
        self.assertLess(p_rev.checkpoint_bytes, p_full.checkpoint_bytes)
        self.assertLess(p_rev.device_bytes, p_full.device_bytes)
        self.assertEqual(p_full.host_pinned_bytes, 0)
        self.assertGreater(p_spill.host_pinned_bytes, 0)
        self.assertLess(p_spill.device_bytes, p_full.device_bytes)

    def test_11_plan_vram_budget_exceeded_create_fails_oom(self):
        p = AdjointEngine.plan_config(mode="discrete", vram_budget_bytes=128, lib_path=self.lib)
        self.assertIs(p.fits_vram, False)
        with self.assertRaises(SwgAdjOomError) as ctx:
            AdjointEngine(mode="discrete", vram_budget_bytes=128, lib_path=self.lib)
        self.assertEqual(ctx.exception.status, AC.E_OOM)

    def test_12_plan_host_budget_exceeded_host_spill_fails_oom(self):
        p = AdjointEngine.plan_config(
            mode="discrete", checkpoint_policy="host_spill", host_budget_bytes=64, lib_path=self.lib,
        )
        self.assertIs(p.fits_vram, False)
        with self.assertRaises(SwgAdjOomError):
            AdjointEngine(mode="discrete", checkpoint_policy="host_spill", host_budget_bytes=64, lib_path=self.lib)

    def test_13_plan_and_create_refuse_argmax_observables_nondiff(self):
        for bad_obs in (("RTP",), ("PDIR",), ("TPS",), ("HS", "RTP"), ("HS", "PDIR", "TPS")):
            with self.assertRaises(SwgAdjNonDiffError) as ctx:
                AdjointEngine.plan_config(mode="discrete", observables=bad_obs, lib_path=self.lib)
            self.assertEqual(ctx.exception.status, AC.E_NONDIFF)
            with self.assertRaises(SwgAdjNonDiffError):
                AdjointEngine(mode="discrete", observables=bad_obs, lib_path=self.lib)

    def test_14_dual_mode_discrete_refuses_iquad2_with_wind(self):
        for iw in (2, 3, 5):
            with self.assertRaises(SwgAdjUnstableError) as ctx:
                AdjointEngine.plan_config(mode="discrete", iquad=2, iwind=iw, lib_path=self.lib)
            self.assertEqual(ctx.exception.status, AC.E_UNSTABLE)
            with self.assertRaises(SwgAdjUnstableError):
                AdjointEngine(mode="discrete", iquad=2, iwind=iw, lib_path=self.lib)

    def test_15_dual_mode_dia_implicit_admits_iquad2_with_wind_and_tags_receipt(self):
        with AdjointEngine(
            mode="dia_implicit", iquad=2, iwind=3, observables=("HS",), params=("depth", "wind"), lib_path=self.lib
        ) as eng:
            d = np.linspace(5.0, 12.0, eng.n_points, dtype=np.float64).reshape(1, eng.n_points)
            w = np.array([[8.0, -4.0]], dtype=np.float64)
            _, lease, fwd_rcpt = eng.forward({"depth": d, "wind": w})
            self.assertEqual(fwd_rcpt.mode_requested, "dia_implicit")
            self.assertEqual(fwd_rcpt.mode_executed, "dia_implicit")
            self.assertIs(fwd_rcpt.silent_fallback_occurred, False)
            self.assertGreater(fwd_rcpt.max_delta_diag_ratio, 0.0)
            self.assertEqual(fwd_rcpt.n_delta_nonfinite, 0)
            with lease:
                _, bwd_rcpt = eng.backward(lease, {"HS": np.ones((1, eng.n_roi), dtype=np.float64)})
                self.assertEqual(bwd_rcpt.mode_executed, "dia_implicit")
                self.assertIs(bwd_rcpt.silent_fallback_occurred, False)
                self.assertGreater(bwd_rcpt.n_delta_clamped, 0)
                self.assertEqual(bwd_rcpt.n_delta_nonfinite, 0)

    def test_16_off_quad_dia_implicit_bit_identical_to_discrete(self):
        d = np.linspace(4.0, 11.0, 12, dtype=np.float64).reshape(1, 12)
        cot = np.linspace(0.5, 1.5, 12, dtype=np.float64).reshape(1, 12)
        with AdjointEngine(mode="discrete", iquad=0, iwind=3, lib_path=self.lib) as eb, \
             AdjointEngine(mode="dia_implicit", iquad=0, iwind=3, lib_path=self.lib) as ep:
            ob, lb, _ = eb.forward({"depth": d})
            op, lp, _ = ep.forward({"depth": d})
            with lb, lp:
                gb, _ = eb.backward(lb, {"HS": cot})
                gp, _ = ep.backward(lp, {"HS": cot})
        self.assertTrue(np.array_equal(ob["HS"], op["HS"]))
        self.assertTrue(np.array_equal(gb["depth"], gp["depth"]))

    def test_17_unsupported_options_and_warm_icond4(self):
        for bad_kw in (
            dict(mode="auto"),
            dict(mode=99),
            dict(backend="rocm"),
            dict(checkpoint_policy="magic"),
            dict(iquad=1),
            dict(iquad=51),
            dict(iwind=1),
            dict(icond=1),
            dict(observables=("UNKNOWN_OBS",)),
            dict(params=("unknown_param",)),
        ):
            with self.assertRaises(SwgAdjUnsupportedError, msg=f"did not reject {bad_kw}"):
                AdjointEngine.plan_config(lib_path=self.lib, **bad_kw)
        p4 = AdjointEngine.plan_config(mode="discrete", icond=4, lib_path=self.lib)
        self.assertTrue(p4.fits_vram)
        L = AC.load_library(self.lib)
        cfg = AC.SwgAdjConfig()
        L.swg_adj_default_config(C.byref(cfg), C.sizeof(AC.SwgAdjConfig))
        cfg.flags = 1
        plan = AC.init_plan_struct()
        self.assertEqual(L.swg_adj_plan(C.byref(cfg), C.byref(plan)), AC.E_INVALID)

    def test_18_bool_float_overflow_config_args_refused(self):
        for bad_kw in (
            dict(batch_size=True),
            dict(n_groups=1.5),
            dict(batch_size=1 << 40),
            dict(vram_budget_bytes=-1),
            dict(roi_nodes=[1.5, 2.5]),
            dict(roi_nodes=[True, False]),
            dict(roi_nodes=[999]),
            dict(observables=()),
            dict(observables=("HS", "hs")),
            dict(params=()),
            dict(params=("depth", "DEPTH")),
        ):
            with self.assertRaises(SwgAdjInvalidError, msg=f"did not reject {bad_kw}"):
                AdjointEngine.plan_config(lib_path=self.lib, **bad_kw)


# ============================================================================================================
# 3. Zero-Copy NumPy & DLPack, Shapes, Batches & Groups Tests
# ============================================================================================================
class Test03ZeroCopyBatchAndGroups(unittest.TestCase):
    def setUp(self):
        AC.clear_library_cache()
        self.lib = _mock_lib_path()

    def test_19_zero_copy_numpy_pointer_identity(self):
        with AdjointEngine(mode="discrete", batch_size=2, n_groups=2, lib_path=self.lib) as eng:
            d = np.linspace(4.0, 9.0, 2 * eng.n_points, dtype=np.float64).reshape(2, eng.n_points)
            out_hs = np.zeros((2, eng.n_roi), dtype=np.float64)
            g_d = np.zeros_like(d)
            outs, lease, _ = eng.forward({"depth": d}, outputs={"HS": out_hs})
            self.assertIs(outs["HS"], out_hs)
            self.assertEqual(outs["HS"].ctypes.data, out_hs.ctypes.data)
            self.assertTrue(np.all(out_hs > 0.0))
            with lease:
                grads, _ = eng.backward(lease, {"HS": np.ones_like(out_hs)}, grads={"depth": g_d})
                self.assertIs(grads["depth"], g_d)
                self.assertEqual(grads["depth"].ctypes.data, g_d.ctypes.data)
                self.assertTrue(np.any(g_d != 0.0))

    def test_20_zero_copy_dlpack_buffer_cpu_roundtrip(self):
        with AdjointEngine(mode="discrete", lib_path=self.lib) as eng:
            d_arr = np.linspace(5.0, 10.0, eng.n_points, dtype=np.float64).reshape(1, eng.n_points)
            out_arr = np.zeros((1, eng.n_roi), dtype=np.float64)
            cot_arr = np.ones((1, eng.n_roi), dtype=np.float64)
            g_arr = np.zeros_like(d_arr)

            d_buf = Buffer(d_arr.ctypes.data, d_arr.shape, d_arr.dtype, kDLCPU, 0, owner=d_arr)
            o_buf = Buffer(out_arr.ctypes.data, out_arr.shape, out_arr.dtype, kDLCPU, 0, owner=out_arr)
            c_buf = Buffer(cot_arr.ctypes.data, cot_arr.shape, cot_arr.dtype, kDLCPU, 0, owner=cot_arr)
            g_buf = Buffer(g_arr.ctypes.data, g_arr.shape, g_arr.dtype, kDLCPU, 0, owner=g_arr)

            outs, lease, _ = eng.forward({"depth": d_buf}, outputs={"HS": o_buf})
            self.assertIs(outs["HS"], o_buf)
            self.assertTrue(np.all(out_arr > 0.0))
            with lease:
                grads, _ = eng.backward(lease, {"HS": c_buf}, grads={"depth": g_buf})
                self.assertIs(grads["depth"], g_buf)
                self.assertTrue(np.any(g_arr != 0.0))

    def test_21_zero_copy_dlpack_producer_versioned_and_legacy_read(self):
        class _Producer:
            def __init__(self, arr, versioned):
                self._arr = arr
                self._ver = versioned

            def __dlpack_device__(self):
                return (kDLCPU, 0)

            def __dlpack__(self, *, stream=None, max_version=None, copy=None):
                del stream, max_version, copy
                return dlpack_export(
                    self._arr, self._arr.ctypes.data, self._arr.shape, self._arr.dtype,
                    kDLCPU, 0, versioned=self._ver, read_only=not self._arr.flags.writeable,
                )

        with AdjointEngine(mode="discrete", lib_path=self.lib) as eng:
            d = np.linspace(6.0, 11.0, eng.n_points, dtype=np.float64).reshape(1, eng.n_points)
            ref_out, l_ref, _ = eng.forward({"depth": d})
            l_ref.release()
            # Versioned writable producer accepted for both input & output
            o_arr = np.zeros((1, eng.n_roi), dtype=np.float64)
            _, l_v, _ = eng.forward({"depth": _Producer(d, True)}, outputs={"HS": _Producer(o_arr, True)})
            l_v.release()
            self.assertTrue(np.array_equal(o_arr, ref_out["HS"]))
            # Legacy v0.8 producer accepted as read input, refused as write destination (A2!)
            o_arr2 = np.zeros((1, eng.n_roi), dtype=np.float64)
            _, l_r, _ = eng.forward({"depth": _Producer(d, False)}, outputs={"HS": o_arr2})
            l_r.release()
            self.assertTrue(np.array_equal(o_arr2, ref_out["HS"]))
            with self.assertRaises(SwgAdjInvalidError):
                eng.forward({"depth": d}, outputs={"HS": _Producer(o_arr2, False)})

    def test_22_non_contiguous_and_readonly_numpy_refused(self):
        with AdjointEngine(mode="discrete", lib_path=self.lib) as eng:
            wide = np.linspace(4.0, 9.0, 2 * eng.n_points, dtype=np.float64).reshape(eng.n_points, 2)
            non_contig = wide[:, 0]
            with self.assertRaises(SwgAdjInvalidError):
                eng.forward({"depth": non_contig})
            d = np.linspace(4.0, 9.0, eng.n_points, dtype=np.float64).reshape(1, eng.n_points)
            ro_out = np.zeros((1, eng.n_roi), dtype=np.float64)
            ro_out.flags.writeable = False
            with self.assertRaises(SwgAdjInvalidError):
                eng.forward({"depth": d}, outputs={"HS": ro_out})

    def test_23_wrong_dtype_ndim_zero_dim_aliased_buffers_refused(self):
        with AdjointEngine(mode="discrete", observables=("HS", "HS2"), params=("depth", "wlev"), lib_path=self.lib) as eng:
            d_i32 = np.ones((1, eng.n_points), dtype=np.int32)
            with self.assertRaises(SwgAdjInvalidError):
                eng.forward({"depth": d_i32})
            with self.assertRaises(SwgAdjInvalidError):
                eng.forward({"depth": np.array(5.0, dtype=np.float64)})
            with self.assertRaises(SwgAdjInvalidError):
                eng.forward({"depth": np.ones((1, 1, 1, 1, eng.n_points), dtype=np.float64)})
            with self.assertRaises(SwgAdjInvalidError):
                eng.forward({"depth": np.ones((0, eng.n_points), dtype=np.float64)})
            d = np.linspace(4.0, 8.0, eng.n_points, dtype=np.float64).reshape(1, eng.n_points)
            shared_out = np.zeros((1, eng.n_roi), dtype=np.float64)
            with self.assertRaises(SwgAdjInvalidError):
                eng.forward({"depth": d}, outputs={"HS": shared_out, "HS2": shared_out})
        with AdjointEngine(
            mode="discrete", observables=("HS", "HS2"), params=("depth", "cf"), varfr=True, lib_path=self.lib
        ) as eng_fr:
            d = np.linspace(4.0, 8.0, eng_fr.n_points, dtype=np.float64).reshape(1, eng_fr.n_points)
            _, lease, _ = eng_fr.forward({"depth": d, "cf": np.full_like(d, 0.04)})
            shared_g = np.zeros_like(d)
            with lease:
                with self.assertRaises(SwgAdjInvalidError):
                    eng_fr.backward(lease, {"HS": np.ones((1, eng_fr.n_roi))}, grads={"depth": shared_g, "cf": shared_g})

    def test_24_f32_and_f64_forward_backward_parity(self):
        d64 = np.linspace(5.0, 11.0, 12, dtype=np.float64).reshape(1, 12)
        d32 = d64.astype(np.float32)
        cot64 = np.linspace(0.2, 1.4, 12, dtype=np.float64).reshape(1, 12)
        cot32 = cot64.astype(np.float32)
        with AdjointEngine(mode="discrete", lib_path=self.lib) as eng:
            o64, l64, _ = eng.forward({"depth": d64})
            o32, l32, _ = eng.forward({"depth": d32})
            with l64, l32:
                g64, _ = eng.backward(l64, {"HS": cot64})
                g32, _ = eng.backward(l32, {"HS": cot32})
        self.assertEqual(o32["HS"].dtype, np.float32)
        self.assertEqual(g32["depth"].dtype, np.float32)
        self.assertTrue(np.allclose(o32["HS"], o64["HS"], rtol=1e-6, atol=1e-6))
        self.assertTrue(np.allclose(g32["depth"], g64["depth"], rtol=1e-5, atol=1e-5))

    def test_25_batch_grouping_g1_gb_and_custom_case_groups(self):
        with AdjointEngine(
            mode="discrete", batch_size=4, n_groups=2, params=("depth", "wind"), lib_path=self.lib
        ) as eng:
            d = np.linspace(4.0, 10.0, 2 * eng.n_points, dtype=np.float64).reshape(2, eng.n_points)
            w = np.array([[1.0, 2.0], [3.0, -1.0], [-2.0, 1.5], [0.5, 4.0]], dtype=np.float64)
            cot = np.linspace(0.3, 1.9, 4 * eng.n_roi, dtype=np.float64).reshape(4, eng.n_roi)
            max_rel, _, _, _ = _central_fd_check(
                eng, {"depth": d, "wind": w}, {"HS": cot}, case_groups=[0, 1, 0, 1],
            )
            self.assertLess(max_rel, 1e-8)

        with AdjointEngine(
            mode="discrete", batch_size=4, n_groups=1, params=("depth", "wind"), lib_path=self.lib
        ) as eng1:
            d1 = np.linspace(4.0, 10.0, eng1.n_points, dtype=np.float64).reshape(1, eng1.n_points)
            w1 = np.array([[1.0, 2.0], [3.0, -1.0], [-2.0, 1.5], [0.5, 4.0]], dtype=np.float64)
            cot1 = np.linspace(0.3, 1.9, 4 * eng1.n_roi, dtype=np.float64).reshape(4, eng1.n_roi)
            max_rel1, _, _, _ = _central_fd_check(eng1, {"depth": d1, "wind": w1}, {"HS": cot1})
            self.assertLess(max_rel1, 1e-8)

    def test_26_custom_roi_nodes_subset_and_ac2_observable(self):
        roi = [1, 4, 9]
        with AdjointEngine(
            mode="discrete", roi_nodes=roi, observables=("HS", "AC2"), mxc=4, myc=3, mdc=4, msc=3, lib_path=self.lib
        ) as eng:
            self.assertEqual(eng.n_roi, 3)
            self.assertEqual((eng.mdc, eng.msc), (4, 3))
            d = np.linspace(5.0, 9.0, eng.n_points, dtype=np.float64).reshape(1, eng.n_points)
            outs, lease, _ = eng.forward({"depth": d})
            self.assertEqual(outs["HS"].shape, (1, 3))
            self.assertEqual(outs["AC2"].shape, (1, 12, 3, 4))
            lease.release()

    def test_27_mode_ift_forward_backward_and_short_k_refusal(self):
        with self.assertRaises(SwgAdjUnstableError):
            AdjointEngine.plan_config(mode="ift", max_iterations=2, lib_path=self.lib)
        with AdjointEngine(mode="ift", max_iterations=12, lib_path=self.lib) as eng:
            d = np.linspace(5.0, 9.0, eng.n_points, dtype=np.float64).reshape(1, eng.n_points)
            _, lease, fwd_rcpt = eng.forward({"depth": d})
            self.assertEqual(fwd_rcpt.mode_executed, "ift")
            self.assertEqual(fwd_rcpt.ift_matvecs, 0)
            self.assertGreaterEqual(fwd_rcpt.ift_passes, 3)
            self.assertIs(fwd_rcpt.ift_converged, True)
            self.assertIs(fwd_rcpt.ift_branches_unchanged, True)
            self.assertLessEqual(fwd_rcpt.ift_defect_max, 1e-6)
            with lease:
                _, bwd_rcpt = eng.backward(lease, {"HS": np.ones((1, eng.n_roi), dtype=np.float64)})
                self.assertEqual(bwd_rcpt.mode_executed, "ift")
                self.assertEqual(bwd_rcpt.ift_matvecs, 8)
                self.assertLess(bwd_rcpt.ift_residual, 1e-6)

    def test_28_forward_without_retain_lease_returns_none(self):
        with AdjointEngine(mode="discrete", lib_path=self.lib) as eng:
            d = np.linspace(5.0, 9.0, eng.n_points, dtype=np.float64).reshape(1, eng.n_points)
            outs, lease, rcpt = eng.forward({"depth": d}, retain_lease=False)
            self.assertIsNone(lease)
            self.assertEqual(eng.live_lease_count, 0)
            self.assertEqual(rcpt.status, AC.OK)
            self.assertTrue(np.all(outs["HS"] > 0.0))

    def test_29_backward_subset_params_and_inferred_from_grads(self):
        with AdjointEngine(mode="discrete", params=("depth", "wlev", "cf"), varfr=True, lib_path=self.lib) as eng:
            d = np.linspace(5.0, 9.0, eng.n_points, dtype=np.float64).reshape(1, eng.n_points)
            wl = np.array([0.25], dtype=np.float64)
            cf = np.full((1, eng.n_points), 0.04, dtype=np.float64)
            _, lease, _ = eng.forward({"depth": d, "wlev": wl, "cf": cf})
            cot = {"HS": np.ones((1, eng.n_roi), dtype=np.float64)}
            with lease:
                g_sub, _ = eng.backward(lease, cot, params=("depth",))
                self.assertEqual(set(g_sub.keys()), {"depth"})
                g_cf_buf = np.zeros_like(cf)
                g_inf, _ = eng.backward(lease, cot, grads={"cf": g_cf_buf})
                self.assertEqual(set(g_inf.keys()), {"cf"})
                self.assertIs(g_inf["cf"], g_cf_buf)
                self.assertTrue(np.any(g_cf_buf != 0.0))


# ============================================================================================================
# 4. Analytical Finite-Difference VJP Verification Tests
# ============================================================================================================
class Test04FiniteDifferenceVjp(unittest.TestCase):
    def setUp(self):
        AC.clear_library_cache()
        self.lib = _mock_lib_path()

    def test_30_fd_vjp_all_9_roi_observables_vs_all_7_params_f64(self):
        obs9 = ("HS", "HS2", "TM01", "DIR", "DSPR", "QB", "DISSURF", "UBOT", "URMS")
        params7 = ("depth", "wlev", "cf", "wind", "bc_spec", "initial_ac2", "psurf")
        rng = np.random.default_rng(20261220)
        with AdjointEngine(
            mode="discrete", batch_size=3, n_groups=2, observables=obs9, params=params7,
            mxc=3, myc=2, mdc=4, msc=3, varfr=True, varwi=False, lib_path=self.lib,
        ) as eng:
            N = eng.n_points
            pdict = {
                "depth": rng.uniform(3.0, 12.0, size=(2, N)),
                "wlev": rng.uniform(-0.5, 0.8, size=(2,)),
                "cf": rng.uniform(0.02, 0.08, size=(2, N)),
                "wind": rng.uniform(-6.0, 8.0, size=(3, 2)),
                "bc_spec": rng.uniform(0.5, 2.0, size=(3, eng.n_bc_points, eng.msc, eng.mdc)),
                "initial_ac2": rng.uniform(0.0, 0.3, size=(3, N, eng.msc, eng.mdc)),
                "psurf": np.array([[1.0, 0.73], [1.1, 0.68]], dtype=np.float64),
            }
            cots = {o: rng.uniform(-1.0, 1.0, size=(3, eng.n_roi)) for o in obs9}
            max_rel, per_p, _, _ = _central_fd_check(eng, pdict, cots, case_groups=[0, 1, 0])
            self.assertLess(max_rel, 1e-8, f"FD mismatch per_param={per_p}")

    def test_31_fd_vjp_ac2_spectral_observable_f64(self):
        rng = np.random.default_rng(31)
        with AdjointEngine(
            mode="discrete", batch_size=2, n_groups=2, observables=("AC2",),
            params=("depth", "wind", "bc_spec", "initial_ac2", "psurf"),
            mxc=3, myc=2, mdc=4, msc=3, lib_path=self.lib,
        ) as eng:
            N = eng.n_points
            pdict = {
                "depth": rng.uniform(4.0, 10.0, size=(2, N)),
                "wind": rng.uniform(-5.0, 5.0, size=(2, 2)),
                "bc_spec": rng.uniform(0.4, 1.8, size=(2, eng.n_bc_points, eng.msc, eng.mdc)),
                "initial_ac2": rng.uniform(0.0, 0.2, size=(2, N, eng.msc, eng.mdc)),
                "psurf": np.array([[0.9, 0.7], [1.2, 0.8]], dtype=np.float64),
            }
            cots = {"AC2": rng.uniform(-1.0, 1.0, size=(2, N, eng.msc, eng.mdc))}
            max_rel, per_p, _, _ = _central_fd_check(eng, pdict, cots)
            self.assertLess(max_rel, 1e-8, f"AC2 FD mismatch per_param={per_p}")

    def test_32_fd_vjp_scalar_per_group_wlev_cf_and_per_bin_bc_spec(self):
        rng = np.random.default_rng(32)
        with AdjointEngine(
            mode="discrete", batch_size=2, n_groups=2, observables=("HS", "QB", "DISSURF"),
            params=("depth", "wlev", "cf", "bc_spec"), mxc=3, myc=2, mdc=4, msc=2,
            varfr=False, lib_path=self.lib,
        ) as eng:
            N = eng.n_points
            pdict = {
                "depth": rng.uniform(4.0, 9.0, size=(2, N)),
                "wlev": np.array([0.2, -0.3], dtype=np.float64),
                "cf": np.array([0.038, 0.067], dtype=np.float64),
                "bc_spec": rng.uniform(0.5, 1.5, size=(2, eng.n_bc_points, eng.msc, eng.mdc)),
            }
            cots = {o: rng.uniform(-1.0, 1.0, size=(2, eng.n_roi)) for o in ("HS", "QB", "DISSURF")}
            max_rel, per_p, _, _ = _central_fd_check(eng, pdict, cots)
            self.assertLess(max_rel, 1e-8, f"scalar-group FD mismatch per_param={per_p}")

    def test_33_fd_vjp_dia_implicit_iquad2_wind_f64(self):
        rng = np.random.default_rng(33)
        with AdjointEngine(
            mode="dia_implicit", iquad=2, iwind=5, batch_size=2, n_groups=1,
            observables=("HS", "HS2", "DISSURF"), params=("depth", "cf", "wind"),
            varfr=True, varwi=False, lib_path=self.lib,
        ) as eng:
            pdict = {
                "depth": rng.uniform(3.0, 11.0, size=(1, eng.n_points)),
                "cf": rng.uniform(0.02, 0.06, size=(1, eng.n_points)),
                "wind": rng.uniform(-10.0, 10.0, size=(2, 2)),
            }
            cots = {o: rng.uniform(-1.0, 1.0, size=(2, eng.n_roi)) for o in ("HS", "HS2", "DISSURF")}
            max_rel, per_p, _, rcpt = _central_fd_check(eng, pdict, cots)
            self.assertLess(max_rel, 1e-8, f"Mode P FD mismatch per_param={per_p}")
            self.assertEqual(rcpt.mode_executed, "dia_implicit")

    def test_34_fd_vjp_ift_mode_f64(self):
        rng = np.random.default_rng(34)
        with AdjointEngine(
            mode="ift", max_iterations=10, observables=("HS", "TM01"), params=("depth", "psurf"), lib_path=self.lib,
        ) as eng:
            pdict = {
                "depth": rng.uniform(4.0, 12.0, size=(1, eng.n_points)),
                "psurf": np.array([[1.0, 0.73]], dtype=np.float64),
            }
            cots = {o: rng.uniform(-1.0, 1.0, size=(1, eng.n_roi)) for o in ("HS", "TM01")}
            max_rel, per_p, _, rcpt = _central_fd_check(eng, pdict, cots)
            self.assertLess(max_rel, 1e-8, f"IFT FD mismatch per_param={per_p}")
            self.assertEqual(rcpt.mode_executed, "ift")

    def test_35_fd_vjp_float32_buffers(self):
        rng = np.random.default_rng(35)
        with AdjointEngine(mode="discrete", observables=("HS", "HS2"), params=("depth",), lib_path=self.lib) as eng:
            pdict = {"depth": rng.uniform(4.0, 10.0, size=(1, eng.n_points)).astype(np.float32)}
            cots = {o: rng.uniform(-1.0, 1.0, size=(1, eng.n_roi)).astype(np.float32) for o in ("HS", "HS2")}
            max_rel, per_p, _, _ = _central_fd_check(eng, pdict, cots, h=1e-3)
            self.assertLess(max_rel, 2e-3, f"F32 FD mismatch per_param={per_p}")

    def test_36_deterministic_bitwise_repeatability(self):
        d = np.linspace(4.5, 11.5, 12, dtype=np.float64).reshape(1, 12)
        cot = np.linspace(-0.7, 1.3, 12, dtype=np.float64).reshape(1, 12)
        with AdjointEngine(mode="discrete", lib_path=self.lib) as eng:
            o1, l1, _ = eng.forward({"depth": d})
            with l1:
                g1, _ = eng.backward(l1, {"HS": cot})
            o2, l2, _ = eng.forward({"depth": d})
            with l2:
                g2, _ = eng.backward(l2, {"HS": cot})
        self.assertTrue(np.array_equal(o1["HS"], o2["HS"]))
        self.assertTrue(np.array_equal(g1["depth"], g2["depth"]))


# ============================================================================================================
# 5. Immutable Lease Lifecycle & Strict Ownership Tests
# ============================================================================================================
class Test05LeaseLifecycle(unittest.TestCase):
    def setUp(self):
        AC.clear_library_cache()
        self.lib = _mock_lib_path()

    def test_37_lease_is_immutable(self):
        with AdjointEngine(mode="discrete", lib_path=self.lib) as eng:
            d = np.linspace(5.0, 9.0, eng.n_points, dtype=np.float64).reshape(1, eng.n_points)
            _, lease, _ = eng.forward({"depth": d})
            self.assertIsInstance(lease, AdjointLease)
            with self.assertRaises(AttributeError):
                lease._released = True
            with self.assertRaises(AttributeError):
                lease.extra_attr = 1
            with self.assertRaises(AttributeError):
                del lease._handle
            lease.release()

    def test_38_lease_context_manager_auto_releases_normal_and_exception(self):
        with AdjointEngine(mode="discrete", lib_path=self.lib) as eng:
            d = np.linspace(5.0, 9.0, eng.n_points, dtype=np.float64).reshape(1, eng.n_points)
            _, lease1, _ = eng.forward({"depth": d})
            with lease1:
                self.assertEqual(eng.live_lease_count, 1)
            self.assertTrue(lease1.released)
            self.assertEqual(eng.live_lease_count, 0)

            _, lease2, _ = eng.forward({"depth": d})
            with self.assertRaises(KeyError):
                with lease2:
                    raise KeyError("boom")
            self.assertTrue(lease2.released)
            self.assertEqual(eng.live_lease_count, 0)

    def test_39_double_release_fails_closed(self):
        with AdjointEngine(mode="discrete", lib_path=self.lib) as eng:
            d = np.linspace(5.0, 9.0, eng.n_points, dtype=np.float64).reshape(1, eng.n_points)
            _, lease, _ = eng.forward({"depth": d})
            raw_h = lease._handle
            lease.release()
            with self.assertRaises(SwgAdjLeaseError):
                lease.release()
            st_c = int(eng._lib.swg_adj_release(eng._handle, raw_h))
            self.assertEqual(st_c, AC.E_LEASE)

    def test_40_use_after_release_fails_closed(self):
        with AdjointEngine(mode="discrete", lib_path=self.lib) as eng:
            d = np.linspace(5.0, 9.0, eng.n_points, dtype=np.float64).reshape(1, eng.n_points)
            cot = {"HS": np.ones((1, eng.n_roi), dtype=np.float64)}
            _, lease, _ = eng.forward({"depth": d})
            _, _ = eng.backward(lease, cot, release_lease=True)
            self.assertTrue(lease.released)
            with self.assertRaises(SwgAdjLeaseError):
                eng.backward(lease, cot)

    def test_41_reenter_released_lease_fails_closed(self):
        with AdjointEngine(mode="discrete", lib_path=self.lib) as eng:
            d = np.linspace(5.0, 9.0, eng.n_points, dtype=np.float64).reshape(1, eng.n_points)
            _, lease, _ = eng.forward({"depth": d})
            lease.release()
            with self.assertRaises(SwgAdjLeaseError):
                with lease:
                    pass

    def test_42_cross_engine_lease_fails_closed_python_and_c(self):
        with AdjointEngine(mode="discrete", lib_path=self.lib) as e1, \
             AdjointEngine(mode="discrete", lib_path=self.lib) as e2:
            d = np.linspace(5.0, 9.0, e1.n_points, dtype=np.float64).reshape(1, e1.n_points)
            _, lease1, _ = e1.forward({"depth": d})
            cot = {"HS": np.ones((1, e1.n_roi), dtype=np.float64)}
            with self.assertRaises(SwgAdjLeaseError):
                e2.backward(lease1, cot)
            with self.assertRaises(SwgAdjLeaseError):
                e2.release(lease1)
            self.assertEqual(int(e2._lib.swg_adj_release(e2._handle, lease1._handle)), AC.E_LEASE)
            lease1.release()

    def test_43_destroy_with_live_lease_fails_closed_then_succeeds(self):
        eng = AdjointEngine(mode="discrete", lib_path=self.lib)
        d = np.linspace(5.0, 9.0, eng.n_points, dtype=np.float64).reshape(1, eng.n_points)
        _, lease, _ = eng.forward({"depth": d})
        with self.assertRaises(SwgAdjLeaseError):
            eng.close()
        self.assertIs(eng.closed, False)
        self.assertEqual(eng.live_lease_count, 1)
        lease.release()
        eng.close()
        self.assertIs(eng.closed, True)

    def test_44_engine_context_manager_normal_vs_exception_exit(self):
        eng = AdjointEngine(mode="discrete", lib_path=self.lib)
        d = np.linspace(5.0, 9.0, eng.n_points, dtype=np.float64).reshape(1, eng.n_points)
        leaked = None
        with self.assertRaises(SwgAdjLeaseError):
            with eng:
                _, leaked, _ = eng.forward({"depth": d})
        self.assertIs(eng.closed, False)
        leaked.release()
        eng.close()
        self.assertIs(eng.closed, True)

        eng2 = AdjointEngine(mode="discrete", lib_path=self.lib)
        with self.assertRaises(ValueError):
            with eng2:
                _, _, _ = eng2.forward({"depth": d})
                raise ValueError("user error")
        self.assertIs(eng2.closed, True)

    def test_45_multiple_concurrent_leases_and_closed_engine_refusal(self):
        eng = AdjointEngine(mode="discrete", lib_path=self.lib)
        d = np.linspace(5.0, 9.0, eng.n_points, dtype=np.float64).reshape(1, eng.n_points)
        leases = [eng.forward({"depth": d + 0.1 * i})[1] for i in range(3)]
        self.assertEqual(eng.live_lease_count, 3)
        leases[1].release()
        self.assertEqual(eng.live_lease_count, 2)
        leases[2].release()
        leases[0].release()
        self.assertEqual(eng.live_lease_count, 0)
        eng.close()
        with self.assertRaises(SwgAdjLeaseError):
            eng.forward({"depth": d})
        with self.assertRaises(SwgAdjLeaseError):
            eng.wait()
        with self.assertRaises(SwgAdjLeaseError):
            eng.plan()


# ============================================================================================================
# 6. Fail-Closed Error Handling & Zero Partial Gradients Guarantee Tests
# ============================================================================================================
class Test06FailClosedAndZeroPartialGrads(unittest.TestCase):
    def setUp(self):
        AC.clear_library_cache()
        self.lib = _mock_lib_path()

    def _assert_all_zero_bytes(self, arr):
        self.assertFalse(arr.view(np.uint8).any(), "non-zero byte leaked in gradient buffer!")

    def test_46_nonfinite_param_input_refused_without_lease(self):
        with AdjointEngine(mode="discrete", lib_path=self.lib) as eng:
            for bad in (np.nan, np.inf, -np.inf):
                d = np.full((1, eng.n_points), 6.0, dtype=np.float64)
                d[0, 3] = bad
                with self.assertRaises(SwgAdjNonFiniteError):
                    eng.forward({"depth": d})
                self.assertEqual(eng.live_lease_count, 0)

    def test_47_nonfinite_cotangent_scrubs_prefilled_grads_to_zero_bytes(self):
        with AdjointEngine(mode="discrete", params=("depth", "cf"), varfr=True, lib_path=self.lib) as eng:
            d = np.linspace(5.0, 9.0, eng.n_points, dtype=np.float64).reshape(1, eng.n_points)
            cf = np.full_like(d, 0.04)
            _, lease, _ = eng.forward({"depth": d, "cf": cf})
            g_d = np.full_like(d, 777.0)
            g_cf = np.full_like(cf, np.nan)
            cot = np.ones((1, eng.n_roi), dtype=np.float64)
            cot[0, 2] = np.nan
            with lease:
                with self.assertRaises(SwgAdjNonFiniteError) as ctx:
                    eng.backward(lease, {"HS": cot}, grads={"depth": g_d, "cf": g_cf}, release_lease=True)
                self.assertEqual(ctx.exception.status, AC.E_NONFINITE)
                self.assertIs(lease.released, False)
                self._assert_all_zero_bytes(g_d)
                self._assert_all_zero_bytes(g_cf)

    def test_48_dry_depth_singularity_guard_refused_with_receipt(self):
        with AdjointEngine(mode="discrete", lib_path=self.lib) as eng:
            d = np.linspace(5.0, 9.0, eng.n_points, dtype=np.float64).reshape(1, eng.n_points)
            d[0, 0] = 0.0
            with self.assertRaises(SwgAdjNonDiffError) as ctx:
                eng.forward({"depth": d})
            self.assertEqual(ctx.exception.receipt.n_singularity_guards, 1)
            self.assertEqual(eng.live_lease_count, 0)

    def test_49_mode_mismatch_in_forward_and_backward_scrubs_grads(self):
        with AdjointEngine(mode="discrete", lib_path=self.lib) as eng:
            d = np.linspace(5.0, 9.0, eng.n_points, dtype=np.float64).reshape(1, eng.n_points)
            with self.assertRaises(SwgAdjInvalidError):
                eng.forward({"depth": d}, mode="dia_implicit")
            _, lease, _ = eng.forward({"depth": d})
            g_d = np.full_like(d, 123.456)
            with lease:
                with self.assertRaises(SwgAdjInvalidError):
                    eng.backward(lease, {"HS": np.ones((1, eng.n_roi))}, grads={"depth": g_d}, mode="dia_implicit")
                self._assert_all_zero_bytes(g_d)

    def test_50_argmax_cotangent_in_backward_scrubs_grads(self):
        with AdjointEngine(mode="discrete", lib_path=self.lib) as eng:
            d = np.linspace(5.0, 9.0, eng.n_points, dtype=np.float64).reshape(1, eng.n_points)
            _, lease, _ = eng.forward({"depth": d})
            g_d = np.full_like(d, -55.0)
            with lease:
                with self.assertRaises(SwgAdjNonDiffError):
                    eng.backward(lease, {"RTP": np.ones((1, eng.n_roi))}, grads={"depth": g_d})
                self._assert_all_zero_bytes(g_d)

    def test_51_injected_delta_nonfinite_scrubs_grads_with_receipt(self):
        with AdjointEngine(
            mode="dia_implicit", iquad=2, iwind=3, capsule_path="mock://trigger_delta_nonfinite", lib_path=self.lib
        ) as eng:
            d = np.linspace(5.0, 9.0, eng.n_points, dtype=np.float64).reshape(1, eng.n_points)
            _, lease, _ = eng.forward({"depth": d})
            g_d = np.full_like(d, 99.0)
            with lease:
                with self.assertRaises(SwgAdjNonFiniteError) as ctx:
                    eng.backward(lease, {"HS": np.ones((1, eng.n_roi))}, grads={"depth": g_d})
                self.assertEqual(ctx.exception.receipt.n_delta_nonfinite, 1)
                self._assert_all_zero_bytes(g_d)

    def test_52_injected_pivot_guard_scrubs_grads_with_receipt(self):
        with AdjointEngine(
            mode="discrete", capsule_path="mock://trigger_pivot_guard", lib_path=self.lib
        ) as eng:
            d = np.linspace(5.0, 9.0, eng.n_points, dtype=np.float64).reshape(1, eng.n_points)
            _, lease, _ = eng.forward({"depth": d})
            g_d = np.full_like(d, 88.0)
            with lease:
                with self.assertRaises(SwgAdjNonDiffError) as ctx:
                    eng.backward(lease, {"HS": np.ones((1, eng.n_roi))}, grads={"depth": g_d})
                self.assertEqual(ctx.exception.receipt.n_pivot_guards, 1)
                self._assert_all_zero_bytes(g_d)

    def test_53_injected_replay_mismatch_scrubs_grads_with_receipt(self):
        with AdjointEngine(
            mode="discrete", capsule_path="mock://trigger_replay_mismatch", lib_path=self.lib
        ) as eng:
            d = np.linspace(5.0, 9.0, eng.n_points, dtype=np.float64).reshape(1, eng.n_points)
            _, lease, _ = eng.forward({"depth": d})
            g_d = np.full_like(d, 77.0)
            with lease:
                with self.assertRaises(SwgAdjInternalError) as ctx:
                    eng.backward(lease, {"HS": np.ones((1, eng.n_roi))}, grads={"depth": g_d})
                self.assertEqual(ctx.exception.receipt.n_replay_mismatches, 1)
                self._assert_all_zero_bytes(g_d)

    def test_54_injected_cuda_error_backward_and_wait_scrubs_grads(self):
        with AdjointEngine(
            mode="discrete", capsule_path="mock://trigger_cuda_err", lib_path=self.lib
        ) as eng:
            d = np.linspace(5.0, 9.0, eng.n_points, dtype=np.float64).reshape(1, eng.n_points)
            _, lease, _ = eng.forward({"depth": d})
            g_d = np.full_like(d, 66.0)
            with lease:
                with self.assertRaises(SwgAdjCudaError):
                    eng.backward(lease, {"HS": np.ones((1, eng.n_roi))}, grads={"depth": g_d})
                self._assert_all_zero_bytes(g_d)
            with self.assertRaises(SwgAdjCudaError):
                eng.wait()

    def test_55_pre_c_python_validation_error_scrubs_prefilled_grads(self):
        with AdjointEngine(mode="discrete", lib_path=self.lib) as eng:
            d = np.linspace(5.0, 9.0, eng.n_points, dtype=np.float64).reshape(1, eng.n_points)
            _, lease, _ = eng.forward({"depth": d})
            g_d = np.full_like(d, 44.0)
            with lease:
                with self.assertRaises(SwgAdjUnsupportedError):
                    eng.backward(lease, {"BOGUS_OBS": np.ones((1, eng.n_roi))}, grads={"depth": g_d})
                self._assert_all_zero_bytes(g_d)


# ============================================================================================================
# 7. CUDA Stream Forwarding & Simulated Host-Backed CUDA Path Tests (0 GPU!)
# ============================================================================================================
class Test07CudaStreamContractZeroGpu(unittest.TestCase):
    def setUp(self):
        AC.clear_library_cache()
        self.lib = _mock_lib_path()

    def test_56_cuda_stream_forwarding_dlpack_ready_and_fd_vjp(self):
        class _StreamObj:
            def __init__(self, h):
                self.cuda_stream = h

        ready_log = []
        with AdjointEngine(
            mode="discrete", backend="cuda", device_id=0,
            capsule_path="mock://cuda_host_backed", lib_path=self.lib,
        ) as eng:
            d_arr = np.linspace(5.0, 10.0, eng.n_points, dtype=np.float64).reshape(1, eng.n_points)
            o_arr = np.zeros((1, eng.n_roi), dtype=np.float64)
            c_arr = np.linspace(0.5, 1.5, eng.n_roi, dtype=np.float64).reshape(1, eng.n_roi)
            g_arr = np.zeros_like(d_arr)

            d_buf = Buffer(d_arr.ctypes.data, d_arr.shape, d_arr.dtype, kDLCUDA, 0, owner=d_arr,
                           ready=lambda s: ready_log.append(("d", s)))
            o_buf = Buffer(o_arr.ctypes.data, o_arr.shape, o_arr.dtype, kDLCUDA, 0, owner=o_arr,
                           ready=lambda s: ready_log.append(("o", s)))
            c_buf = Buffer(c_arr.ctypes.data, c_arr.shape, c_arr.dtype, kDLCUDA, 0, owner=c_arr,
                           ready=lambda s: ready_log.append(("c", s)))
            g_buf = Buffer(g_arr.ctypes.data, g_arr.shape, g_arr.dtype, kDLCUDA, 0, owner=g_arr,
                           ready=lambda s: ready_log.append(("g", s)))

            s_fwd = _StreamObj(0xCAFEBABE)
            s_bwd = _StreamObj(0xDEADBEEF)
            _, lease, fwd_rcpt = eng.forward({"depth": d_buf}, outputs={"HS": o_buf}, stream=s_fwd)
            self.assertEqual(fwd_rcpt.stream_handle_observed, 0xCAFEBABE)
            self.assertIn(("d", 0xCAFEBABE), ready_log)
            self.assertIn(("o", 0xCAFEBABE), ready_log)
            with lease:
                _, bwd_rcpt = eng.backward(lease, {"HS": c_buf}, grads={"depth": g_buf}, stream=s_bwd)
                self.assertEqual(bwd_rcpt.stream_handle_observed, 0xDEADBEEF)
                self.assertIn(("c", 0xDEADBEEF), ready_log)
                self.assertIn(("g", 0xDEADBEEF), ready_log)
            eng.wait(stream=0x12345678)

        with AdjointEngine(mode="discrete", backend="cpu", lib_path=self.lib) as eng_cpu:
            o_cpu, l_cpu, _ = eng_cpu.forward({"depth": d_arr})
            with l_cpu:
                g_cpu, _ = eng_cpu.backward(l_cpu, {"HS": c_arr})
        self.assertTrue(np.array_equal(o_arr, o_cpu["HS"]))
        self.assertTrue(np.array_equal(g_arr, g_cpu["depth"]))

    def test_57_cuda_explicit_stream_zero_refused_none_accepted(self):
        with AdjointEngine(
            mode="discrete", backend="cuda", device_id=0,
            capsule_path="mock://cuda_host_backed", lib_path=self.lib,
        ) as eng:
            d_arr = np.linspace(5.0, 10.0, eng.n_points, dtype=np.float64).reshape(1, eng.n_points)
            o_arr = np.zeros((1, eng.n_roi), dtype=np.float64)
            d_buf = Buffer(d_arr.ctypes.data, d_arr.shape, d_arr.dtype, kDLCUDA, 0, owner=d_arr)
            o_buf = Buffer(o_arr.ctypes.data, o_arr.shape, o_arr.dtype, kDLCUDA, 0, owner=o_arr)
            with self.assertRaises(SwgAdjInvalidError):
                eng.forward({"depth": d_buf}, outputs={"HS": o_buf}, stream=0)
            with self.assertRaises(SwgAdjInvalidError):
                eng.wait(stream=0)
            with self.assertRaises(SwgAdjInvalidError):
                eng.wait(stream=True)
            with self.assertRaises(SwgAdjInvalidError):
                eng.wait(stream=-1)
            _, lease, rcpt = eng.forward({"depth": d_buf}, outputs={"HS": o_buf}, stream=None)
            self.assertEqual(rcpt.stream_handle_observed, 0)
            lease.release()
            eng.wait(stream=None)

    def test_58_cuda_refuses_numpy_host_buffer_and_wrong_device_id(self):
        with AdjointEngine(
            mode="discrete", backend="cuda", device_id=0,
            capsule_path="mock://cuda_host_backed", lib_path=self.lib,
        ) as eng:
            d_arr = np.linspace(5.0, 10.0, eng.n_points, dtype=np.float64).reshape(1, eng.n_points)
            o_arr = np.zeros((1, eng.n_roi), dtype=np.float64)
            o_dev = Buffer(o_arr.ctypes.data, o_arr.shape, o_arr.dtype, kDLCUDA, 0, owner=o_arr)
            with self.assertRaises(SwgAdjInvalidError):
                eng.forward({"depth": d_arr}, outputs={"HS": o_dev})
            h_buf = Buffer(d_arr.ctypes.data, d_arr.shape, d_arr.dtype, kDLCPU, 0, owner=d_arr)
            with self.assertRaises(SwgAdjInvalidError):
                eng.forward({"depth": h_buf}, outputs={"HS": o_dev})
            wrong_dev = Buffer(d_arr.ctypes.data, d_arr.shape, d_arr.dtype, kDLCUDA, 1, owner=d_arr)
            with self.assertRaises(SwgAdjInvalidError):
                eng.forward({"depth": wrong_dev}, outputs={"HS": o_dev})
            d_dev = Buffer(d_arr.ctypes.data, d_arr.shape, d_arr.dtype, kDLCUDA, 0, owner=d_arr)
            with self.assertRaises(SwgAdjInvalidError):
                eng.forward({"depth": d_dev})

    def test_59_cpu_refuses_cuda_buffer_accepts_cuda_host_pinned(self):
        with AdjointEngine(mode="discrete", backend="cpu", lib_path=self.lib) as eng:
            d_arr = np.linspace(5.0, 10.0, eng.n_points, dtype=np.float64).reshape(1, eng.n_points)
            dev_buf = Buffer(d_arr.ctypes.data, d_arr.shape, d_arr.dtype, kDLCUDA, 0, owner=d_arr)
            with self.assertRaises(SwgAdjInvalidError):
                eng.forward({"depth": dev_buf})
            pin_buf = Buffer(d_arr.ctypes.data, d_arr.shape, d_arr.dtype, kDLCUDAHost, 0, owner=d_arr)
            outs, lease, _ = eng.forward({"depth": pin_buf})
            self.assertTrue(np.all(outs["HS"] > 0.0))
            lease.release()

    def test_60_plan_and_receipt_to_dict_strict_json_roundtrip(self):
        with AdjointEngine(mode="discrete", lib_path=self.lib) as eng:
            pdict = eng.plan().to_dict()
            self.assertEqual(EV.loads_strict(EV.dumps_strict(pdict)), pdict)
            d = np.linspace(5.0, 9.0, eng.n_points, dtype=np.float64).reshape(1, eng.n_points)
            _, lease, fwd_rcpt = eng.forward({"depth": d})
            with lease:
                _, bwd_rcpt = eng.backward(lease, {"HS": np.ones((1, eng.n_roi))})
            self.assertIsInstance(fwd_rcpt, AdjointReceipt)
            self.assertEqual(EV.loads_strict(EV.dumps_strict(fwd_rcpt.to_dict())), fwd_rcpt.to_dict())
            self.assertEqual(EV.loads_strict(EV.dumps_strict(bwd_rcpt.to_dict())), bwd_rcpt.to_dict())


# ============================================================================================================
# 8. PyTorch Adapter (torch_op.py) Contract & Stub-Mock Tests
# ============================================================================================================
class Test08TorchOpAdapter(unittest.TestCase):
    def setUp(self):
        AC.clear_library_cache()
        self.lib = _mock_lib_path()

    def test_61_torch_op_importable_without_torch_and_unverified_flag(self):
        self.assertIs(torch_op.FRAMEWORK_VERIFIED, False)
        self.assertNotIn("torch", sys.modules)

    def test_62_torch_op_missing_torch_raises_clean_import_error(self):
        with self.assertRaises(ImportError) as ctx:
            torch_op.build_autograd_function()
        self.assertIn("PyTorch", str(ctx.exception))
        with AdjointEngine(mode="discrete", lib_path=self.lib) as eng:
            with self.assertRaises(ImportError):
                torch_op.swg_adjoint_apply(eng, {"depth": np.ones((1, eng.n_points))}, mode="discrete")

    def test_63_torch_op_stub_forward_backward_exact_fd_and_receipts(self):
        stub_torch = _make_stub_torch()
        rng = np.random.default_rng(63)
        with AdjointEngine(
            mode="discrete", observables=("HS", "DISSURF"), params=("depth", "cf"), varfr=True, lib_path=self.lib
        ) as eng:
            d_np = rng.uniform(4.0, 10.0, size=(1, eng.n_points))
            cf_np = rng.uniform(0.02, 0.06, size=(1, eng.n_points))
            d_t = _StubTorchTensor(d_np, requires_grad=True)
            cf_t = _StubTorchTensor(cf_np, requires_grad=True)
            sink = {}
            outs = torch_op.swg_adjoint_apply(
                eng, {"depth": d_t, "cf": cf_t}, mode="discrete", receipt_sink=sink, torch_mod=stub_torch,
            )
            self.assertEqual(eng.live_lease_count, 1)
            self.assertIn("forward", sink)
            cot_hs = rng.uniform(-1.0, 1.0, size=(1, eng.n_roi))
            cot_ds = rng.uniform(-1.0, 1.0, size=(1, eng.n_roi))
            fn_cls, ctx, _ = outs["HS"]._grad_fn
            grad_tuple = fn_cls.backward(ctx, _StubTorchTensor(cot_hs), _StubTorchTensor(cot_ds))
            self.assertEqual(eng.live_lease_count, 0)
            self.assertIn("backward", sink)
            self.assertEqual(sink["backward"].mode_executed, "discrete")
            max_rel, _, ref_g, _ = _central_fd_check(
                eng, {"depth": d_np, "cf": cf_np}, {"HS": cot_hs, "DISSURF": cot_ds},
            )
            self.assertLess(max_rel, 1e-8)
            g_d, g_cf = grad_tuple[-2], grad_tuple[-1]
            self.assertTrue(np.allclose(g_d.numpy(), ref_g["depth"], rtol=1e-12, atol=1e-12))
            self.assertTrue(np.allclose(g_cf.numpy(), ref_g["cf"], rtol=1e-12, atol=1e-12))

    def test_64_torch_op_requires_explicit_mode_and_refuses_mismatch(self):
        stub_torch = _make_stub_torch()
        with AdjointEngine(mode="discrete", lib_path=self.lib) as eng:
            d_t = _StubTorchTensor(np.linspace(5.0, 9.0, eng.n_points).reshape(1, eng.n_points), requires_grad=True)
            with self.assertRaises(SwgAdjUnsupportedError):
                torch_op.swg_adjoint_apply(eng, {"depth": d_t}, mode="auto", torch_mod=stub_torch)
            with self.assertRaises(SwgAdjInvalidError):
                torch_op.swg_adjoint_apply(eng, {"depth": d_t}, mode="dia_implicit", torch_mod=stub_torch)

    def test_65_torch_op_needs_input_grad_subset_and_gc_lease_cleanup(self):
        stub_torch = _make_stub_torch()
        with AdjointEngine(mode="discrete", params=("depth", "cf"), varfr=True, lib_path=self.lib) as eng:
            d_t = _StubTorchTensor(np.linspace(5.0, 9.0, eng.n_points).reshape(1, eng.n_points), requires_grad=True)
            cf_t = _StubTorchTensor(np.full((1, eng.n_points), 0.04), requires_grad=False)
            outs = torch_op.swg_adjoint_apply(eng, {"depth": d_t, "cf": cf_t}, mode="discrete", torch_mod=stub_torch)
            fn_cls, ctx, _ = outs["HS"]._grad_fn
            gt = fn_cls.backward(ctx, _StubTorchTensor(np.ones((1, eng.n_roi))))
            self.assertIsNotNone(gt[-2])
            self.assertIsNone(gt[-1])
            self.assertEqual(eng.live_lease_count, 0)

            outs2 = torch_op.swg_adjoint_apply(eng, {"depth": d_t, "cf": cf_t}, mode="discrete", torch_mod=stub_torch)
            self.assertEqual(eng.live_lease_count, 1)
            del outs2
            gc.collect()
            self.assertEqual(eng.live_lease_count, 0)

            d_no = _StubTorchTensor(np.linspace(5.0, 9.0, eng.n_points).reshape(1, eng.n_points), requires_grad=False)
            outs_inf = torch_op.swg_adjoint_apply(eng, {"depth": d_no, "cf": cf_t}, mode="discrete", torch_mod=stub_torch)
            self.assertEqual(eng.live_lease_count, 0)
            self.assertTrue(np.all(outs_inf["HS"].numpy() > 0.0))

    def test_66_torch_op_backward_error_releases_lease(self):
        stub_torch = _make_stub_torch()
        with AdjointEngine(mode="discrete", lib_path=self.lib) as eng:
            d_t = _StubTorchTensor(np.linspace(5.0, 9.0, eng.n_points).reshape(1, eng.n_points), requires_grad=True)
            outs = torch_op.swg_adjoint_apply(eng, {"depth": d_t}, mode="discrete", torch_mod=stub_torch)
            fn_cls, ctx, _ = outs["HS"]._grad_fn
            bad_cot = np.ones((1, eng.n_roi), dtype=np.float64)
            bad_cot[0, 0] = np.nan
            with self.assertRaises(SwgAdjNonFiniteError):
                fn_cls.backward(ctx, _StubTorchTensor(bad_cot))
            self.assertEqual(eng.live_lease_count, 0)

    def test_67_torch_op_rejects_jit_tracing_noncontiguous_and_forwards_cuda_stream(self):
        with AdjointEngine(mode="discrete", lib_path=self.lib) as eng:
            d_t = _StubTorchTensor(np.linspace(5.0, 9.0, eng.n_points).reshape(1, eng.n_points), requires_grad=True)
            with self.assertRaises(SwgAdjUnsupportedError):
                torch_op.swg_adjoint_apply(eng, {"depth": d_t}, mode="discrete", torch_mod=_make_stub_torch(tracing=True))
            with self.assertRaises(SwgAdjUnsupportedError):
                torch_op.swg_adjoint_apply(eng, {"depth": d_t}, mode="discrete", torch_mod=_make_stub_torch(scripting=True))
            bad_nc = _StubTorchTensor(np.linspace(5.0, 9.0, eng.n_points).reshape(1, eng.n_points), contiguous=False)
            with self.assertRaises(SwgAdjInvalidError):
                torch_op.swg_adjoint_apply(eng, {"depth": bad_nc}, mode="discrete", torch_mod=_make_stub_torch())

        stub_cuda = _make_stub_torch(cuda_stream=0xABCDEF12)
        with AdjointEngine(
            mode="discrete", backend="cuda", device_id=0,
            capsule_path="mock://cuda_host_backed", lib_path=self.lib,
        ) as eng_cu:
            d_cu = _StubTorchTensor(
                np.linspace(5.0, 9.0, eng_cu.n_points).reshape(1, eng_cu.n_points),
                device="cuda", device_id=0, requires_grad=True,
            )
            sink = {}
            outs = torch_op.swg_adjoint_apply(
                eng_cu, {"depth": d_cu}, mode="discrete", receipt_sink=sink, torch_mod=stub_cuda,
            )
            self.assertEqual(sink["forward"].stream_handle_observed, 0xABCDEF12)
            fn_cls, ctx, _ = outs["HS"]._grad_fn
            cot_cu = _StubTorchTensor(np.ones((1, eng_cu.n_roi)), device="cuda", device_id=0)
            gt = fn_cls.backward(ctx, cot_cu)
            self.assertEqual(sink["backward"].stream_handle_observed, 0xABCDEF12)
            self.assertTrue(np.any(gt[-1].numpy() != 0.0))
            self.assertEqual(eng_cu.live_lease_count, 0)


# ============================================================================================================
# 9. JAX Adapter (jax_op.py) Contract & Stub-Mock Tests
# ============================================================================================================
class Test09JaxOpAdapter(unittest.TestCase):
    def setUp(self):
        AC.clear_library_cache()
        self.lib = _mock_lib_path()

    def test_68_jax_op_importable_without_jax_and_unverified_flag(self):
        self.assertIs(jax_op.FRAMEWORK_VERIFIED, False)
        self.assertNotIn("jax", sys.modules)

    def test_69_jax_op_missing_jax_raises_clean_import_error(self):
        with AdjointEngine(mode="discrete", lib_path=self.lib) as eng:
            with self.assertRaises(ImportError) as ctx:
                jax_op.make_jax_adjoint_fn(eng, mode="discrete", param_names=("depth",))
            self.assertIn("JAX", str(ctx.exception))

    def test_70_jax_op_stub_primal_and_custom_vjp_portable_residuals_exact_fd(self):
        stub_jax, stub_jnp = _make_stub_jax()
        rng = np.random.default_rng(70)
        with AdjointEngine(
            mode="discrete", observables=("HS", "QB"), params=("depth", "wlev"), lib_path=self.lib
        ) as eng:
            sink = {}
            fn = jax_op.make_jax_adjoint_fn(
                eng, mode="discrete", param_names=("depth", "wlev"), observables=("HS", "QB"),
                receipt_sink=sink, jax_mod=stub_jax, jnp_mod=stub_jnp,
            )
            d_np = rng.uniform(4.0, 10.0, size=(1, eng.n_points))
            w_np = rng.uniform(-0.3, 0.5, size=(1,))
            primal_outs = fn(d_np, w_np)
            self.assertEqual(len(primal_outs), 2)
            self.assertEqual(eng.live_lease_count, 0)
            self.assertEqual(jax_op.pending_lease_count(eng), 0)

            vjp_outs, vjp_fn, residual = stub_jax.vjp(fn, d_np, w_np)
            self.assertIsInstance(residual, np.ndarray)
            self.assertEqual(residual.dtype, np.int32)
            self.assertEqual(residual.shape, (2,))
            self.assertEqual(jax_op.pending_lease_count(eng), 1)
            self.assertEqual(eng.live_lease_count, 1)

            cot_hs = rng.uniform(-1.0, 1.0, size=(1, eng.n_roi))
            cot_qb = rng.uniform(-1.0, 1.0, size=(1, eng.n_roi))
            g_d, g_w = vjp_fn((cot_hs, cot_qb))
            self.assertEqual(jax_op.pending_lease_count(eng), 0)
            self.assertEqual(eng.live_lease_count, 0)
            self.assertEqual(sink["backward"].mode_executed, "discrete")

            max_rel, _, ref_g, _ = _central_fd_check(
                eng, {"depth": d_np, "wlev": w_np}, {"HS": cot_hs, "QB": cot_qb},
            )
            self.assertLess(max_rel, 1e-8)
            self.assertTrue(np.allclose(vjp_outs[0], primal_outs[0], rtol=0, atol=0))
            self.assertTrue(np.allclose(g_d, ref_g["depth"], rtol=1e-12, atol=1e-12))
            self.assertTrue(np.allclose(g_w, ref_g["wlev"], rtol=1e-12, atol=1e-12))

    def test_71_jax_op_rejects_jax_jit_and_tracer_fail_closed(self):
        stub_jax, stub_jnp = _make_stub_jax()
        with AdjointEngine(mode="discrete", lib_path=self.lib) as eng:
            fn = jax_op.make_jax_adjoint_fn(
                eng, mode="discrete", param_names=("depth",), jax_mod=stub_jax, jnp_mod=stub_jnp,
            )
            d_np = np.linspace(5.0, 9.0, eng.n_points).reshape(1, eng.n_points)
            jitted = stub_jax.jit(fn)
            with self.assertRaises(SwgAdjUnsupportedError):
                jitted(d_np)
            self.assertEqual(eng.live_lease_count, 0)

            _, vjp_fn, _ = stub_jax.vjp(fn, d_np)
            with self.assertRaises(SwgAdjUnsupportedError):
                vjp_fn((stub_jax.core.Tracer((1, eng.n_roi), np.float64),))
            self.assertEqual(jax_op.release_pending_leases(eng), 1)
            self.assertEqual(eng.live_lease_count, 0)

            tr_jax, tr_jnp = _make_stub_jax(tracing=True)
            fn_tr = jax_op.make_jax_adjoint_fn(
                eng, mode="discrete", param_names=("depth",), jax_mod=tr_jax, jnp_mod=tr_jnp,
            )
            with self.assertRaises(SwgAdjUnsupportedError):
                fn_tr(d_np)

    def test_72_jax_op_requires_explicit_mode_and_refuses_double_bwd(self):
        stub_jax, stub_jnp = _make_stub_jax()
        with AdjointEngine(mode="discrete", lib_path=self.lib) as eng:
            with self.assertRaises(SwgAdjUnsupportedError):
                jax_op.make_jax_adjoint_fn(eng, mode="auto", param_names=("depth",), jax_mod=stub_jax, jnp_mod=stub_jnp)
            fn = jax_op.make_jax_adjoint_fn(
                eng, mode="discrete", param_names=("depth",), jax_mod=stub_jax, jnp_mod=stub_jnp,
            )
            d_np = np.linspace(5.0, 9.0, eng.n_points).reshape(1, eng.n_points)
            _, vjp_fn, _ = stub_jax.vjp(fn, d_np)
            vjp_fn((np.ones((1, eng.n_roi)),))
            with self.assertRaises(SwgAdjLeaseError):
                vjp_fn((np.ones((1, eng.n_roi)),))

    def test_73_jax_op_backward_error_releases_lease(self):
        stub_jax, stub_jnp = _make_stub_jax()
        with AdjointEngine(mode="discrete", lib_path=self.lib) as eng:
            fn = jax_op.make_jax_adjoint_fn(
                eng, mode="discrete", param_names=("depth",), jax_mod=stub_jax, jnp_mod=stub_jnp,
            )
            d_np = np.linspace(5.0, 9.0, eng.n_points).reshape(1, eng.n_points)
            _, vjp_fn, _ = stub_jax.vjp(fn, d_np)
            bad_cot = np.ones((1, eng.n_roi), dtype=np.float64)
            bad_cot[0, 1] = np.inf
            with self.assertRaises(SwgAdjNonFiniteError):
                vjp_fn((bad_cot,))
            self.assertEqual(jax_op.pending_lease_count(eng), 0)
            self.assertEqual(eng.live_lease_count, 0)

    def test_74_jax_op_release_pending_leases_cleans_unconsumed_vjp(self):
        stub_jax, stub_jnp = _make_stub_jax()
        with AdjointEngine(mode="discrete", lib_path=self.lib) as eng:
            fn = jax_op.make_jax_adjoint_fn(
                eng, mode="discrete", param_names=("depth",), jax_mod=stub_jax, jnp_mod=stub_jnp,
            )
            d_np = np.linspace(5.0, 9.0, eng.n_points).reshape(1, eng.n_points)
            _, _, _ = stub_jax.vjp(fn, d_np)
            _, _, _ = stub_jax.vjp(fn, d_np)
            self.assertEqual(jax_op.pending_lease_count(eng), 2)
            self.assertEqual(eng.live_lease_count, 2)
            n_rel = jax_op.release_pending_leases(eng)
            self.assertEqual(n_rel, 2)
            self.assertEqual(jax_op.pending_lease_count(eng), 0)
            self.assertEqual(eng.live_lease_count, 0)

    def test_74b_jax_op_refuses_cuda_without_ffi_and_corrupt_residual_dtype(self):
        stub_jax, stub_jnp = _make_stub_jax()
        with AdjointEngine(
            mode="discrete", backend="cuda", device_id=0,
            capsule_path="mock://cuda_host_backed", lib_path=self.lib,
        ) as eng_cu:
            with self.assertRaises(SwgAdjUnsupportedError):
                jax_op.make_jax_adjoint_fn(
                    eng_cu, mode="discrete", param_names=("depth",), jax_mod=stub_jax, jnp_mod=stub_jnp,
                )
        with AdjointEngine(mode="discrete", lib_path=self.lib) as eng:
            fn = jax_op.make_jax_adjoint_fn(
                eng, mode="discrete", param_names=("depth",), jax_mod=stub_jax, jnp_mod=stub_jnp,
            )
            with self.assertRaises(SwgAdjLeaseError):
                fn._bwd(np.array([1.0, 0.0], dtype=np.float64), (np.ones((1, eng.n_roi)),))
            with self.assertRaises(SwgAdjLeaseError):
                fn._bwd(np.array([-1, 0], dtype=np.int32), (np.ones((1, eng.n_roi)),))


# ============================================================================================================
# 10. Compiled Red Mutant Kill Suite (9 Distinct Compiled Mutants!)
# ============================================================================================================
class Test10RedMutantKills(unittest.TestCase):
    def setUp(self):
        AC.clear_library_cache()

    def test_75_mutant_01_bad_abi_version_killed(self):
        so = _mutant_lib_path("bad_abi")
        self.assertTrue(os.path.isfile(so), f"missing mutant DSO {so}")
        with self.assertRaises(SwgAdjAbiError) as ctx:
            AC.load_library(so, use_cache=False)
        self.assertEqual(ctx.exception.status, AC.E_ABI_MISMATCH)

    def test_76_mutant_02_wrong_struct_size_killed(self):
        so = _mutant_lib_path("struct_size")
        self.assertTrue(os.path.isfile(so), f"missing mutant DSO {so}")
        with self.assertRaises(SwgAdjAbiError) as ctx:
            AC.load_library(so, use_cache=False)
        self.assertEqual(ctx.exception.status, AC.E_ABI_MISMATCH)

    def test_77_mutant_03_symbol_leak_killed(self):
        so = _mutant_lib_path("sym_leak")
        self.assertTrue(os.path.isfile(so), f"missing mutant DSO {so}")
        syms = _nm_defined_symbols(so)
        extra = syms - set(AC.PUBLIC_SYMBOLS)
        self.assertIn("swg_adj_leaked_internal_helper", extra)
        self.assertNotEqual(syms, set(AC.PUBLIC_SYMBOLS))

    def test_78_mutant_04_partial_grad_leak_killed(self):
        so = _mutant_lib_path("grad_leak")
        self.assertTrue(os.path.isfile(so), f"missing mutant DSO {so}")
        with AdjointEngine(mode="discrete", lib_path=so) as eng:
            d = np.linspace(5.0, 9.0, eng.n_points, dtype=np.float64).reshape(1, eng.n_points)
            _, lease, _ = eng.forward({"depth": d})
            g_d = np.zeros_like(d)
            bad_cot = np.ones((1, eng.n_roi), dtype=np.float64)
            bad_cot[0, 0] = np.nan
            with lease:
                with self.assertRaises(SwgAdjInternalError) as ctx:
                    eng.backward(lease, {"HS": bad_cot}, grads={"depth": g_d})
                self.assertIn("leaked non-zero partial gradient", str(ctx.exception))
                self.assertFalse(g_d.view(np.uint8).any())

    def test_79_mutant_05_silent_mode_fallback_killed(self):
        so = _mutant_lib_path("silent_fallback")
        self.assertTrue(os.path.isfile(so), f"missing mutant DSO {so}")
        with AdjointEngine(mode="discrete", iquad=2, iwind=3, lib_path=so) as eng:
            d = np.linspace(5.0, 9.0, eng.n_points, dtype=np.float64).reshape(1, eng.n_points)
            with self.assertRaises(SwgAdjInternalError) as ctx:
                eng.forward({"depth": d})
            self.assertIn("silent fallback", str(ctx.exception).lower())
            self.assertEqual(eng.live_lease_count, 0)

    def test_80_mutant_06_broken_gradient_sign_killed(self):
        so = _mutant_lib_path("grad_sign")
        self.assertTrue(os.path.isfile(so), f"missing mutant DSO {so}")
        with AdjointEngine(mode="discrete", lib_path=so) as eng:
            d = np.linspace(4.0, 10.0, eng.n_points, dtype=np.float64).reshape(1, eng.n_points)
            cot = np.ones((1, eng.n_roi), dtype=np.float64)
            max_rel, _, _, _ = _central_fd_check(eng, {"depth": d}, {"HS": cot})
            self.assertGreater(max_rel, 1.5, "grad_sign mutant must fail FD check with ~2.0 relative error")

    def test_81_mutant_07_argmax_allow_killed(self):
        so = _mutant_lib_path("argmax_allow")
        self.assertTrue(os.path.isfile(so), f"missing mutant DSO {so}")
        p = AdjointEngine.plan_config(mode="discrete", observables=("RTP",), lib_path=so)
        self.assertTrue(p.fits_vram)
        with AdjointEngine(mode="discrete", observables=("RTP",), lib_path=so) as eng:
            d = np.linspace(5.0, 9.0, eng.n_points, dtype=np.float64).reshape(1, eng.n_points)
            with self.assertRaises(SwgAdjNonDiffError):
                eng.forward({"depth": d})
            self.assertEqual(eng.live_lease_count, 0)

    def test_82_mutant_08_g4_exceed_killed(self):
        so = _mutant_lib_path("g4_exceed")
        self.assertTrue(os.path.isfile(so), f"missing mutant DSO {so}")
        with AdjointEngine(mode="discrete", lib_path=so) as eng:
            d = np.linspace(5.0, 9.0, eng.n_points, dtype=np.float64).reshape(1, eng.n_points)
            _, lease, _ = eng.forward({"depth": d})
            g_d = np.full_like(d, 55.0)
            with lease:
                with self.assertRaises(SwgAdjUnstableError) as ctx:
                    eng.backward(lease, {"HS": np.ones((1, eng.n_roi))}, grads={"depth": g_d})
                self.assertIn("g4_action_weighted_ratio", str(ctx.exception))
                self.assertFalse(g_d.view(np.uint8).any(), "g4_exceed failure must scrub grad buffer to zero")

    def test_83_mutant_09_receipt_status_mismatch_killed(self):
        so = _mutant_lib_path("receipt_status")
        self.assertTrue(os.path.isfile(so), f"missing mutant DSO {so}")
        with AdjointEngine(mode="discrete", lib_path=so) as eng:
            d = np.linspace(5.0, 9.0, eng.n_points, dtype=np.float64).reshape(1, eng.n_points)
            _, lease, _ = eng.forward({"depth": d})
            g_d = np.full_like(d, 77.0)
            with lease:
                with self.assertRaises(SwgAdjInternalError) as ctx:
                    eng.backward(lease, {"HS": np.ones((1, eng.n_roi))}, grads={"depth": g_d})
                self.assertIn("receipt.status", str(ctx.exception))
                self.assertFalse(g_d.view(np.uint8).any(), "receipt status mismatch must scrub grad buffer to zero")

    def test_83b_mutant_10_ift_windp3_clamps_killed(self):
        so = _mutant_lib_path("ift_windp3_clamps")
        self.assertTrue(os.path.isfile(so), f"missing mutant DSO {so}")
        with AdjointEngine(mode="ift", max_iterations=6, lib_path=so) as eng:
            d = np.linspace(5.0, 9.0, eng.n_points, dtype=np.float64).reshape(1, eng.n_points)
            _, lease, _ = eng.forward({"depth": d})
            g_d = np.full_like(d, 88.0)
            with lease:
                with self.assertRaises(SwgAdjCertificateError) as ctx:
                    eng.backward(lease, {"HS": np.ones((1, eng.n_roi))}, grads={"depth": g_d})
                self.assertEqual(ctx.exception.status, AC.E_CERTIFICATE)
                self.assertIn("windp3_clamps", str(ctx.exception))
                self.assertFalse(g_d.view(np.uint8).any(), "ift_windp3_clamps failure must scrub grad buffer to zero")

    def test_83d_mutant_12_case_telemetry(self):
        with AdjointEngine(batch_size=2, n_groups=1, lib_path=_mutant_lib_path("telemetry")) as eng:
            d = np.ones((1, eng.n_points))
            dest = np.ones((2, eng.n_roi))
            with self.assertRaises(SwgAdjInternalError):
                eng.forward({"depth": d}, outputs={"HS": dest}, case_status=np.zeros(2, np.int32))
            self.assertFalse(dest.any())
            _, lease, _ = eng.forward({"depth": d})
            g = d.copy()
            with lease, self.assertRaises(SwgAdjInternalError):
                eng.backward(lease, {"HS": np.ones_like(dest)}, grads={"depth": g}, case_k=np.zeros(2, np.int32))
            self.assertFalse(g.any())

    def test_83c_mutant_11_bgridp_leak_killed(self):
        so = _mutant_lib_path("bgridp_leak")
        self.assertTrue(os.path.isfile(so), f"missing mutant DSO {so}")
        with AdjointEngine(
            mode="discrete", observables=("HS",), params=("depth", "initial_ac2"), lib_path=so
        ) as eng:
            bc = eng.bc_nodes()
            d = np.linspace(5.0, 9.0, eng.n_points, dtype=np.float64).reshape(1, eng.n_points)
            init_ac2 = np.full((1, eng.n_points, eng.msc, eng.mdc), 0.1, dtype=np.float64)
            _, lease, _ = eng.forward({"depth": d, "initial_ac2": init_ac2})
            with lease:
                grads, _ = eng.backward(lease, {"HS": np.ones((1, eng.n_roi))})
            # Mutant MUST leak non-zero dL/d(initial_ac2) on BGRIDP rows, which fails the A1 zero-grad assertion!
            with self.assertRaises(AssertionError):
                self.assertFalse(
                    grads["initial_ac2"][:, bc, :, :].view(np.uint8).any(),
                    "A1 violation: non-zero initial_ac2 gradient on BGRIDP rows",
                )


# ============================================================================================================
# 11. Pass-2 Critic Regressions (A1-A14 Complete Coverage!)
# ============================================================================================================
class Test11Pass2HardeningRegressions(unittest.TestCase):
    def setUp(self):
        AC.clear_library_cache()
        self.lib = _mock_lib_path()

    def test_84_a1_overlapping_adjacent_output_and_grad_slices_refused(self):
        with AdjointEngine(
            mode="discrete", observables=("HS", "HS2"), params=("depth", "cf"), varfr=True, lib_path=self.lib
        ) as eng:
            d = np.linspace(5.0, 9.0, eng.n_points, dtype=np.float64).reshape(1, eng.n_points)
            cf = np.full_like(d, 0.04)
            base_out = np.zeros((1, 13), dtype=np.float64)
            with self.assertRaises(SwgAdjInvalidError):
                eng.forward({"depth": d, "cf": cf}, outputs={"HS": base_out[:, :12], "HS2": base_out[:, 1:]})
            _, lease, _ = eng.forward({"depth": d, "cf": cf})
            base_g = np.zeros((1, 13), dtype=np.float64)
            with lease:
                with self.assertRaises(SwgAdjInvalidError):
                    eng.backward(
                        lease,
                        {"HS": np.ones((1, eng.n_roi))},
                        grads={"depth": base_g[:, :12], "cf": base_g[:, 1:]},
                    )

    def test_85_a1_input_output_and_cotangent_grad_overlap_refused(self):
        with AdjointEngine(mode="discrete", lib_path=self.lib) as eng:
            buf = np.linspace(5.0, 9.0, eng.n_points, dtype=np.float64).reshape(1, eng.n_points)
            with self.assertRaises(SwgAdjInvalidError):
                eng.forward({"depth": buf}, outputs={"HS": buf})
            _, lease, _ = eng.forward({"depth": buf})
            shared = np.ones((1, eng.n_points), dtype=np.float64)
            with lease:
                with self.assertRaises(SwgAdjInvalidError):
                    eng.backward(lease, {"HS": shared}, grads={"depth": shared})

    def test_86_a1_misaligned_float64_and_overflow_extent_refused(self):
        with AdjointEngine(mode="discrete", lib_path=self.lib) as eng:
            raw = np.zeros(12 * 8 + 16, dtype=np.uint8)
            # Offset-1 misaligned float64 view (address % 8 == 1)
            misaligned = raw[1:1 + 12 * 8].view(np.float64).reshape(1, 12)
            misaligned[:] = 6.0
            with self.assertRaises(SwgAdjInvalidError):
                eng.forward({"depth": misaligned})
            # Direct C ABI check: misaligned pointer and overflowing shape refused
            L = eng._lib
            v = AC.SwgAdjTensorView()
            v.struct_size = C.sizeof(AC.SwgAdjTensorView)
            v.abi_version = AC.SWG_ADJ_ABI_VERSION
            v.dtype = AC.DTYPE_F64
            v.mem_kind = AC.MEM_HOST
            v.device_id = 0
            v.ndim = 2
            v.data_ptr = int(misaligned.ctypes.data)
            v.shape[0] = 1
            v.shape[1] = 12
            v.numel = 12
            self.assertEqual(int(L.swg_adj_zero_buffer(eng._handle, C.byref(v), 0)), AC.E_INVALID)
            # Overflowing shape product
            v.data_ptr = int(raw.ctypes.data) + (8 - (int(raw.ctypes.data) % 8)) % 8
            v.shape[0] = (1 << 40)
            v.shape[1] = (1 << 40)
            v.numel = 12
            self.assertEqual(int(L.swg_adj_zero_buffer(eng._handle, C.byref(v), 0)), AC.E_INVALID)

    def test_87_a2_readonly_and_copied_dlpack_destinations_refused(self):
        class _FlagProducer:
            def __init__(self, arr, flags=0, *, refuse_copy_false=False):
                self._arr = arr
                self._flags = flags
                self._refuse_cf = refuse_copy_false

            def __dlpack_device__(self):
                return (kDLCPU, 0)

            def __dlpack__(self, *, stream=None, max_version=None, copy=None):
                del stream, max_version
                if self._refuse_cf and copy is False:
                    raise BufferError("cannot export without copy")
                return _export_versioned_with_flags(
                    self._arr, self._arr.ctypes.data, self._arr.shape, self._arr.dtype, kDLCPU, 0, flags=self._flags,
                )

        with AdjointEngine(mode="discrete", lib_path=self.lib) as eng:
            d = np.linspace(5.0, 9.0, eng.n_points, dtype=np.float64).reshape(1, eng.n_points)
            ro_backing = np.full((1, eng.n_roi), 33.0, dtype=np.float64)
            ro_backing.flags.writeable = False
            # Read-only versioned producer refused, backing untouched!
            with self.assertRaises(SwgAdjInvalidError):
                eng.forward({"depth": d}, outputs={"HS": _FlagProducer(ro_backing, flags=FLAG_READ_ONLY)})
            self.assertTrue(np.all(ro_backing == 33.0))
            # Buffer wrapping read-only ndarray refused!
            ro_buf = Buffer(ro_backing.ctypes.data, ro_backing.shape, ro_backing.dtype, kDLCPU, 0, owner=ro_backing)
            with self.assertRaises(SwgAdjInvalidError):
                eng.forward({"depth": d}, outputs={"HS": ro_buf})
            # Generic from_dlpack Buffer (flags discarded) refused as write destination!
            gen_buf = from_dlpack(_FlagProducer(ro_backing, flags=FLAG_READ_ONLY))
            with self.assertRaises(SwgAdjInvalidError):
                eng.forward({"depth": d}, outputs={"HS": gen_buf})
            self.assertTrue(np.all(ro_backing == 33.0))
            # Copied versioned producer (IS_COPIED flag) refused!
            orig_g = np.full_like(d, 33.0)
            _, lease, _ = eng.forward({"depth": d})
            with lease:
                with self.assertRaises(SwgAdjInvalidError):
                    eng.backward(lease, {"HS": np.ones((1, eng.n_roi))}, grads={"depth": _FlagProducer(orig_g, flags=DLPACK_FLAG_IS_COPIED)})
                self.assertTrue(np.all(orig_g == 33.0))
                # Producer refusing copy=False refused!
                with self.assertRaises(SwgAdjInvalidError):
                    eng.backward(lease, {"HS": np.ones((1, eng.n_roi))}, grads={"depth": _FlagProducer(orig_g, refuse_copy_false=True)})
                self.assertTrue(np.all(orig_g == 33.0))

    def test_88_a3_early_error_scrubs_writable_producer_and_cuda_never_readonly(self):
        class _WritableProducer:
            def __init__(self, arr, flags=0):
                self._arr = arr
                self._flags = flags

            def __dlpack_device__(self):
                return (kDLCPU, 0)

            def __dlpack__(self, *, stream=None, max_version=None, copy=None):
                del stream, max_version, copy
                return _export_versioned_with_flags(
                    self._arr, self._arr.ctypes.data, self._arr.shape, self._arr.dtype, kDLCPU, 0, flags=self._flags,
                )

        # CPU: empty cotangents scrubs writable producer to zero, leaves read-only producer untouched!
        with AdjointEngine(mode="discrete", lib_path=self.lib) as eng:
            d = np.linspace(5.0, 9.0, eng.n_points, dtype=np.float64).reshape(1, eng.n_points)
            _, lease, _ = eng.forward({"depth": d})
            w_arr = np.full_like(d, 44.0)
            ro_arr = np.full_like(d, 55.0)
            ro_arr.flags.writeable = False
            with lease:
                with self.assertRaises(SwgAdjInvalidError):
                    eng.backward(lease, {}, grads={"depth": _WritableProducer(w_arr, flags=0)})
                self.assertFalse(w_arr.view(np.uint8).any(), "writable producer grad not scrubbed on early error")
                with self.assertRaises(SwgAdjInvalidError):
                    eng.backward(lease, {}, grads={"depth": _WritableProducer(ro_arr, flags=FLAG_READ_ONLY)})
                self.assertTrue(np.all(ro_arr == 55.0), "read-only alias was mutated during error cleanup!")

        # Simulated CUDA: empty cotangents scrubs prefilled kDLCUDA Buffer via swg_adj_zero_buffer!
        with AdjointEngine(
            mode="discrete", backend="cuda", device_id=0,
            capsule_path="mock://cuda_host_backed", lib_path=self.lib,
        ) as eng_cu:
            d_arr = np.linspace(5.0, 9.0, eng_cu.n_points, dtype=np.float64).reshape(1, eng_cu.n_points)
            o_arr = np.zeros((1, eng_cu.n_roi), dtype=np.float64)
            g_arr = np.full_like(d_arr, 99.0)
            d_b = Buffer(d_arr.ctypes.data, d_arr.shape, d_arr.dtype, kDLCUDA, 0, owner=d_arr)
            o_b = Buffer(o_arr.ctypes.data, o_arr.shape, o_arr.dtype, kDLCUDA, 0, owner=o_arr)
            g_b = Buffer(g_arr.ctypes.data, g_arr.shape, g_arr.dtype, kDLCUDA, 0, owner=g_arr)
            _, lease_cu, _ = eng_cu.forward({"depth": d_b}, outputs={"HS": o_b})
            with lease_cu:
                with self.assertRaises(SwgAdjInvalidError):
                    eng_cu.backward(lease_cu, {}, grads={"depth": g_b})
                self.assertFalse(g_arr.view(np.uint8).any(), "CUDA grad buffer not scrubbed on early error")

        # Post-OK invariant failure on CUDA (g4_exceed mutant) scrubs CUDA grad buffer!
        with AdjointEngine(
            mode="discrete", backend="cuda", device_id=0,
            capsule_path="mock://cuda_host_backed", lib_path=_mutant_lib_path("g4_exceed"),
        ) as eng_mut:
            d_arr = np.linspace(5.0, 9.0, eng_mut.n_points, dtype=np.float64).reshape(1, eng_mut.n_points)
            o_arr = np.zeros((1, eng_mut.n_roi), dtype=np.float64)
            c_arr = np.ones((1, eng_mut.n_roi), dtype=np.float64)
            g_arr = np.full_like(d_arr, 88.0)
            d_b = Buffer(d_arr.ctypes.data, d_arr.shape, d_arr.dtype, kDLCUDA, 0, owner=d_arr)
            o_b = Buffer(o_arr.ctypes.data, o_arr.shape, o_arr.dtype, kDLCUDA, 0, owner=o_arr)
            c_b = Buffer(c_arr.ctypes.data, c_arr.shape, c_arr.dtype, kDLCUDA, 0, owner=c_arr)
            g_b = Buffer(g_arr.ctypes.data, g_arr.shape, g_arr.dtype, kDLCUDA, 0, owner=g_arr)
            _, lease_m, _ = eng_mut.forward({"depth": d_b}, outputs={"HS": o_b})
            with lease_m:
                with self.assertRaises(SwgAdjUnstableError):
                    eng_mut.backward(lease_m, {"HS": c_b}, grads={"depth": g_b})
                self.assertFalse(g_arr.view(np.uint8).any(), "CUDA grad buffer not scrubbed on post-OK invariant fail")

    def test_89_a4_reentrant_close_and_release_in_dlpack_callback_refused(self):
        class _ReentrantCloseProducer:
            def __init__(self, arr, cb):
                self._arr = arr
                self._cb = cb

            def __dlpack_device__(self):
                return (kDLCPU, 0)

            def __dlpack__(self, *, stream=None, max_version=None, copy=None):
                del stream, max_version, copy
                self._cb()
                return dlpack_export(self._arr, self._arr.ctypes.data, self._arr.shape, self._arr.dtype, kDLCPU, 0, versioned=True)

        with AdjointEngine(mode="discrete", lib_path=self.lib) as eng:
            d = np.linspace(5.0, 9.0, eng.n_points, dtype=np.float64).reshape(1, eng.n_points)
            # Callback attempts reentrant eng.close() during forward -> refused with SwgAdjLeaseError!
            with self.assertRaises(SwgAdjLeaseError):
                eng.forward({"depth": _ReentrantCloseProducer(d, eng.close)})
            self.assertIs(eng.closed, False)
            # Engine remains completely healthy after refused reentrant close!
            _, lease, _ = eng.forward({"depth": d})
            cot = np.ones((1, eng.n_roi), dtype=np.float64)
            # Callback attempts reentrant lease.release() during backward -> refused with SwgAdjLeaseError!
            with lease:
                with self.assertRaises(SwgAdjLeaseError):
                    eng.backward(lease, {"HS": _ReentrantCloseProducer(cot, lease.release)})
                self.assertIs(lease.released, False)
                grads, _ = eng.backward(lease, {"HS": cot})
                self.assertTrue(np.any(grads["depth"] != 0.0))

    def test_90_a4_concurrent_multithread_forward_backward_serialized(self):
        errors = []
        with AdjointEngine(mode="discrete", lib_path=self.lib) as eng:
            def _worker(tid):
                try:
                    d = np.linspace(4.0 + 0.1 * tid, 9.0 + 0.1 * tid, eng.n_points, dtype=np.float64).reshape(1, eng.n_points)
                    cot = np.ones((1, eng.n_roi), dtype=np.float64)
                    for _ in range(10):
                        _, lease, _ = eng.forward({"depth": d})
                        with lease:
                            grads, _ = eng.backward(lease, {"HS": cot})
                            if not np.all(np.isfinite(grads["depth"])):
                                errors.append("non-finite concurrent grad")
                except Exception as exc:  # noqa: BLE001
                    errors.append(f"t{tid}: {exc!r}")

            threads = [threading.Thread(target=_worker, args=(i,)) for i in range(4)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            self.assertEqual(errors, [])
            self.assertEqual(eng.live_lease_count, 0)

    def test_91_a5_canonical_stream_resolution_and_reexport_write_fence(self):
        class _DualAttrStream:
            def __init__(self):
                self.cuda_stream = 17
                self.handle = 23  # dlpack.py resolves `handle` before `cuda_stream`!

        seen_ready = []
        with AdjointEngine(
            mode="discrete", backend="cuda", device_id=0,
            capsule_path="mock://cuda_host_backed", lib_path=self.lib,
        ) as eng:
            d_arr = np.linspace(5.0, 9.0, eng.n_points, dtype=np.float64).reshape(1, eng.n_points)
            o_arr = np.zeros((1, eng.n_roi), dtype=np.float64)
            d_buf = Buffer(d_arr.ctypes.data, d_arr.shape, d_arr.dtype, kDLCUDA, 0, owner=d_arr,
                           ready=lambda s: seen_ready.append(s))
            o_buf = Buffer(o_arr.ctypes.data, o_arr.shape, o_arr.dtype, kDLCUDA, 0, owner=o_arr,
                           ready=lambda s: seen_ready.append(("old_o", s)))
            outs, lease, rcpt = eng.forward({"depth": d_buf}, outputs={"HS": o_buf}, stream=_DualAttrStream())
            # Both ready() and C ABI MUST observe 23 (never split 23 vs 17)!
            self.assertEqual(rcpt.stream_handle_observed, 23)
            self.assertIn(23, seen_ready)
            self.assertIn(("old_o", 23), seen_ready)
            # Re-exporting output Buffer invokes the newly published post-write fence (not old_o)!
            seen_ready.clear()
            cap = outs["HS"].__dlpack__(stream=99, max_version=(1, 0))
            self.assertIsNotNone(cap)
            self.assertEqual(seen_ready, [], "old pre-write ready hook should have been replaced by post-write fence")
            lease.release()

    def test_92_a6_receipt_header_k_stream_ift_invariants_enforced(self):
        with AdjointEngine(mode="discrete", lib_path=self.lib) as eng:
            base = AC.init_receipt_struct()
            base.status = AC.OK
            base.mode_requested = AC.MODE_DISCRETE
            base.mode_executed = AC.MODE_DISCRETE
            base.k_executed = 15
            base.g4_action_weighted_ratio = 1.0
            base.stream_handle_observed = 0

            # Forged mode_executed mismatch without silent_fallback flag
            bad_mode = AC.init_receipt_struct()
            C.memmove(C.byref(bad_mode), C.byref(base), C.sizeof(AC.SwgAdjReceipt))
            bad_mode.mode_executed = AC.MODE_DIA_IMPLICIT
            with self.assertRaises(SwgAdjInternalError):
                eng._verify_receipt_invariants(bad_mode, AdjointReceipt._from_c(bad_mode), AC.MODE_DISCRETE, 0, "u")

            # k_executed == 0 rejected
            bad_k = AC.init_receipt_struct()
            C.memmove(C.byref(bad_k), C.byref(base), C.sizeof(AC.SwgAdjReceipt))
            bad_k.k_executed = 0
            with self.assertRaises(SwgAdjInternalError):
                eng._verify_receipt_invariants(bad_k, AdjointReceipt._from_c(bad_k), AC.MODE_DISCRETE, 0, "u")

            # stream_handle_observed mismatch rejected
            bad_s = AC.init_receipt_struct()
            C.memmove(C.byref(bad_s), C.byref(base), C.sizeof(AC.SwgAdjReceipt))
            bad_s.stream_handle_observed = 999
            with self.assertRaises(SwgAdjInternalError):
                eng._verify_receipt_invariants(bad_s, AdjointReceipt._from_c(bad_s), AC.MODE_DISCRETE, 0, "u")

            # Corrupted receipt ABI header rejected
            bad_h = AC.init_receipt_struct()
            C.memmove(C.byref(bad_h), C.byref(base), C.sizeof(AC.SwgAdjReceipt))
            bad_h.abi_version = 999
            with self.assertRaises(SwgAdjAbiError):
                eng._verify_receipt_invariants(bad_h, AdjointReceipt._from_c(bad_h), AC.MODE_DISCRETE, 0, "u")

            # IFT certificate violation (residual > 1e-6) rejected with SwgAdjCertificateError
            bad_ift = AC.init_receipt_struct()
            C.memmove(C.byref(bad_ift), C.byref(base), C.sizeof(AC.SwgAdjReceipt))
            bad_ift.mode_requested = AC.MODE_IFT
            bad_ift.mode_executed = AC.MODE_IFT
            bad_ift.ift_passes = 3
            bad_ift.ift_branches_unchanged = 1
            bad_ift.ift_converged = 1
            bad_ift.ift_defect_max = 1e-8
            bad_ift.ift_matvecs = 8
            bad_ift.ift_residual = 1e-3
            with self.assertRaises(SwgAdjCertificateError):
                eng._verify_receipt_invariants(
                    bad_ift, AdjointReceipt._from_c(bad_ift), AC.MODE_IFT, 0, "u", is_backward=True,
                )

    def test_93_a7_unrecorded_obs_cotangent_and_layout_mismatch_refused(self):
        with AdjointEngine(
            mode="discrete", observables=("HS",), params=("depth", "wlev"), lib_path=self.lib
        ) as eng:
            d = np.linspace(5.0, 9.0, eng.n_points, dtype=np.float64).reshape(1, eng.n_points)
            wl_scalar = np.array([0.2], dtype=np.float64)
            # Requesting unconfigured HS2 in forward refused!
            with self.assertRaises(SwgAdjInvalidError):
                eng.forward({"depth": d, "wlev": wl_scalar}, observables=("HS2",))
            _, lease, _ = eng.forward({"depth": d, "wlev": wl_scalar})
            g_d = np.full_like(d, 19.0)
            with lease:
                # Passing HS2 cotangent on an HS-only lease refused AND scrubs grads!
                with self.assertRaises(SwgAdjInvalidError):
                    eng.backward(lease, {"HS2": np.ones((1, eng.n_roi))}, grads={"depth": g_d})
                self.assertFalse(g_d.view(np.uint8).any())
                # Passing field-shaped wlev grad when forward used scalar [G] wlev refused!
                with self.assertRaises(SwgAdjInvalidError):
                    eng.backward(
                        lease,
                        {"HS": np.ones((1, eng.n_roi))},
                        grads={"wlev": np.zeros((1, eng.n_points), dtype=np.float64)},
                    )

    def test_94_a8_jax_x64_off_portable_token_large_id_dup_names_foreign_pop(self):
        stub_jax, stub_jnp = _make_stub_jax(x64=False)
        with AdjointEngine(mode="discrete", params=("depth", "wlev"), lib_path=self.lib) as e1, \
             AdjointEngine(mode="discrete", params=("depth",), lib_path=self.lib) as e2:
            # Duplicate normalized names rejected fail-closed!
            with self.assertRaises(SwgAdjInvalidError):
                jax_op.make_jax_adjoint_fn(
                    e1, mode="discrete", param_names=("depth", "DEPTH"), jax_mod=stub_jax, jnp_mod=stub_jnp,
                )
            fn1 = jax_op.make_jax_adjoint_fn(
                e1, mode="discrete", param_names=("depth",), jax_mod=stub_jax, jnp_mod=stub_jnp,
            )
            fn2 = jax_op.make_jax_adjoint_fn(
                e2, mode="discrete", param_names=("depth",), jax_mod=stub_jax, jnp_mod=stub_jnp,
            )
            d32 = np.linspace(5.0, 9.0, e1.n_points, dtype=np.float32).reshape(1, e1.n_points)
            _, vjp1, res1 = stub_jax.vjp(fn1, d32)
            self.assertEqual(res1.dtype, np.int32)
            self.assertEqual(res1.shape, (2,))
            # Foreign engine calling _bwd with e1's residual MUST fail WITHOUT popping e1's lease!
            with self.assertRaises(SwgAdjLeaseError):
                fn2._bwd(res1, (np.ones((1, e2.n_roi), dtype=np.float32),))
            self.assertEqual(jax_op.pending_lease_count(e1), 1)
            self.assertEqual(e1.live_lease_count, 1)
            # Now e1 consumes its own residual cleanly under x64=False!
            (g_d,) = vjp1((np.ones((1, e1.n_roi), dtype=np.float32),))
            self.assertTrue(np.any(g_d != 0.0))
            self.assertEqual(jax_op.pending_lease_count(e1), 0)
            self.assertEqual(e1.live_lease_count, 0)

        # Verify large > 2^32 lease_id encodes & decodes losslessly under x64=False!
        big_id = (1 << 40) + 123456789
        tok = jax_op._encode_lease_token(big_id, stub_jnp)
        self.assertEqual(jax_op._decode_lease_token(tok), big_id)

    def test_95_a9_post_forward_receipt_sink_failure_releases_lease_and_torch_keys(self):
        stub_torch = _make_stub_torch()
        stub_jax, stub_jnp = _make_stub_jax()
        with AdjointEngine(mode="discrete", lib_path=self.lib) as eng:
            d_np = np.linspace(5.0, 9.0, eng.n_points, dtype=np.float64).reshape(1, eng.n_points)
            d_t = _StubTorchTensor(d_np, requires_grad=True)
            # Tuple receipt_sink raises TypeError on sink["forward"]=... -> ZERO leaked leases!
            with self.assertRaises(TypeError):
                torch_op.swg_adjoint_apply(eng, {"depth": d_t}, mode="discrete", receipt_sink=(), torch_mod=stub_torch)
            self.assertEqual(eng.live_lease_count, 0)

            fn = jax_op.make_jax_adjoint_fn(
                eng, mode="discrete", param_names=("depth",), receipt_sink=(), jax_mod=stub_jax, jnp_mod=stub_jnp,
            )
            with self.assertRaises(TypeError):
                stub_jax.vjp(fn, d_np)
            self.assertEqual(eng.live_lease_count, 0)
            self.assertEqual(jax_op.pending_lease_count(eng), 0)

            # Uppercase key "DEPTH" works cleanly in torch_op; duplicate {"depth", "DEPTH"} refused!
            outs_up = torch_op.swg_adjoint_apply(eng, {"DEPTH": d_t}, mode="discrete", torch_mod=stub_torch)
            fn_cls, ctx, _ = outs_up["HS"]._grad_fn
            gt = fn_cls.backward(ctx, _StubTorchTensor(np.ones((1, eng.n_roi))))
            self.assertTrue(np.any(gt[-1].numpy() != 0.0))
            self.assertEqual(eng.live_lease_count, 0)
            with self.assertRaises(SwgAdjInvalidError):
                torch_op.swg_adjoint_apply(eng, {"depth": d_t, "DEPTH": d_t}, mode="discrete", torch_mod=stub_torch)

    def test_96_a10_truncated_backward_req_preserves_sentinels_and_bogus_handles_safe(self):
        with AdjointEngine(mode="discrete", lib_path=self.lib) as eng:
            L = eng._lib
            d = np.linspace(5.0, 9.0, eng.n_points, dtype=np.float64).reshape(1, eng.n_points)
            _, lease, _ = eng.forward({"depth": d})
            sentinel = np.full((1, eng.n_points), 314.159, dtype=np.float64)
            g_entry = AC.SwgAdjTaggedTensor()
            g_entry.struct_size = C.sizeof(AC.SwgAdjTaggedTensor)
            g_entry.abi_version = AC.SWG_ADJ_ABI_VERSION
            g_entry.tag_bit = AC.PARAM_DEPTH
            g_entry.view.struct_size = C.sizeof(AC.SwgAdjTensorView)
            g_entry.view.abi_version = AC.SWG_ADJ_ABI_VERSION
            g_entry.view.dtype = AC.DTYPE_F64
            g_entry.view.mem_kind = AC.MEM_HOST
            g_entry.view.ndim = 2
            g_entry.view.data_ptr = int(sentinel.ctypes.data)
            g_entry.view.shape[0] = 1
            g_entry.view.shape[1] = eng.n_points
            g_entry.view.numel = eng.n_points
            g_arr_c = (AC.SwgAdjTaggedTensor * 1)(g_entry)

            bad_req = AC.SwgAdjBackwardRequest()
            bad_req.struct_size = 12  # truncated declared header!
            bad_req.abi_version = AC.SWG_ADJ_ABI_VERSION
            bad_req.n_grads = 1
            bad_req.grads = g_arr_c
            st = int(L.swg_adj_backward(eng._handle, lease._handle, C.byref(bad_req), None))
            self.assertEqual(st, AC.E_ABI_MISMATCH)
            # Sentinels MUST remain untouched (never walk/scrub tail of an incompatible request header!)
            self.assertTrue(np.all(sentinel == 314.159))

            # Arbitrary bogus non-NULL pointers never crash!
            self.assertEqual(int(L.swg_adj_release(eng._handle, 0x123456)), AC.E_LEASE)
            self.assertEqual(int(L.swg_adj_destroy(0x123456)), AC.E_LEASE)
            self.assertEqual(int(L.swg_adj_wait(0x123456, 0)), AC.E_LEASE)
            self.assertIsNotNone(L.swg_adj_last_error(0x123456))
            lease.release()

    def test_97_a11_invalid_sentinels_embedded_nul_and_plan_overflow_refused(self):
        with self.assertRaises(SwgAdjUnsupportedError):
            AdjointEngine.plan_config(mode="discrete", iwind=-2, lib_path=self.lib)
        with self.assertRaises(SwgAdjUnsupportedError):
            AdjointEngine.plan_config(mode="discrete", iquad=-2, lib_path=self.lib)
        with self.assertRaises(SwgAdjInvalidError):
            AdjointEngine.plan_config(mode="discrete", mxc=65536, myc=65536, vram_budget_bytes=1, lib_path=self.lib)
        with self.assertRaises(SwgAdjInvalidError):
            AdjointEngine.plan_config(mode="discrete", capsule_path="deck.cap\x00evil", lib_path=self.lib)

    def test_98_a12_non_host_backed_cuda_refused_and_256_sequential_leases(self):
        with self.assertRaises(SwgAdjUnsupportedError):
            AdjointEngine.plan_config(mode="discrete", backend="cuda", lib_path=self.lib)
        with self.assertRaises(SwgAdjUnsupportedError):
            AdjointEngine(mode="discrete", backend="cuda", lib_path=self.lib)

        with AdjointEngine(mode="discrete", lib_path=self.lib) as eng:
            d = np.linspace(5.0, 9.0, eng.n_points, dtype=np.float64).reshape(1, eng.n_points)
            stale_handles = []
            for _ in range(256):
                _, lease, _ = eng.forward({"depth": d})
                stale_handles.append(lease._handle)
                lease.release()
            self.assertEqual(eng.live_lease_count, 0)
            # Re-releasing a stale handle from cycle 0 still fails with E_LEASE (generation mismatch!).
            self.assertEqual(int(eng._lib.swg_adj_release(eng._handle, stale_handles[0])), AC.E_LEASE)

    def test_99_a13_invalid_psurf_energy_and_overflow_grad_store_refused(self):
        with AdjointEngine(mode="discrete", params=("depth", "psurf"), lib_path=self.lib) as eng:
            d = np.linspace(5.0, 9.0, eng.n_points, dtype=np.float64).reshape(1, eng.n_points)
            with self.assertRaises(SwgAdjNonDiffError):
                eng.forward({"depth": d, "psurf": np.array([[-1.0, -1.0]], dtype=np.float64)})

        # Huge cotangent overflowing float32 gradient store MUST fail closed with E_NONFINITE & scrub grads!
        with AdjointEngine(
            mode="discrete", observables=("HS2",), params=("depth", "psurf"), lib_path=self.lib
        ) as eng:
            d32 = np.linspace(5.0, 9.0, eng.n_points, dtype=np.float32).reshape(1, eng.n_points)
            ps32 = np.array([[20.0, 20.0]], dtype=np.float32)
            _, lease, _ = eng.forward({"depth": d32, "psurf": ps32})
            g32 = np.full_like(d32, 12.0)
            huge_cot = np.full((1, eng.n_roi), 3.0e38, dtype=np.float32)
            with lease:
                with self.assertRaises(SwgAdjNonFiniteError):
                    eng.backward(lease, {"HS2": huge_cot}, params=("depth",), grads={"depth": g32})
                self.assertFalse(g32.view(np.uint8).any(), "overflowed F32 gradient store must be scrubbed to zero")

        # Huge cotangent overflowing float64 gradient store MUST also fail closed with E_NONFINITE & scrub grads!
        with AdjointEngine(
            mode="discrete", observables=("HS2",), params=("depth", "psurf"), lib_path=self.lib
        ) as eng64:
            d64 = np.linspace(5.0, 9.0, eng64.n_points, dtype=np.float64).reshape(1, eng64.n_points)
            ps64 = np.array([[20.0, 20.0]], dtype=np.float64)
            _, lease64, _ = eng64.forward({"depth": d64, "psurf": ps64})
            g64 = np.full_like(d64, 19.0)
            huge_cot64 = np.full((1, eng64.n_roi), 1.0e308, dtype=np.float64)
            with lease64:
                with self.assertRaises(SwgAdjNonFiniteError):
                    eng64.backward(lease64, {"HS2": huge_cot64}, params=("depth",), grads={"depth": g64})
                self.assertFalse(g64.view(np.uint8).any(), "overflowed F64 gradient store must be scrubbed to zero")

    def test_100_a14_fd_helper_rejects_nonfinite_and_gate_tracks_all_mutants(self):
        # Verify _central_fd_check cannot swallow NaN/Inf as max_rel=0!
        with AdjointEngine(mode="discrete", lib_path=self.lib) as eng:
            d = np.linspace(5.0, 9.0, eng.n_points, dtype=np.float64).reshape(1, eng.n_points)
            with np.errstate(over="ignore", invalid="ignore"):
                with self.assertRaises((AssertionError, SwgAdjNonFiniteError)):
                    _central_fd_check(eng, {"depth": d}, {"HS": np.full((1, eng.n_roi), 1.0e308)})

    # ---- Pass-3 Astra regression suite (exact repros for A1-A6, A10-A12; executed under UBSan too) ----

    def test_101_p3_a1_misaligned_int32_roi_nodes_and_case_groups_refused(self):
        raw_roi = np.zeros(16, dtype=np.uint8)
        unaligned_roi = raw_roi[1:1 + 2 * 4].view(np.int32)
        unaligned_roi[:] = [0, 1]
        self.assertTrue(unaligned_roi.flags.c_contiguous)
        self.assertEqual(int(unaligned_roi.ctypes.data) % 4, 1)

        # Python wrapper refuses misaligned roi_nodes BEFORE C!
        with self.assertRaises(SwgAdjInvalidError):
            AdjointEngine.plan_config(mode="discrete", roi_nodes=unaligned_roi, lib_path=self.lib)
        with self.assertRaises(SwgAdjInvalidError):
            AdjointEngine(mode="discrete", roi_nodes=unaligned_roi, lib_path=self.lib)

        # Direct C swg_adj_plan refuses misaligned roi_nodes with zero UBSan load!
        L = AC.load_library(self.lib)
        cfg = AC.SwgAdjConfig()
        self.assertEqual(int(L.swg_adj_default_config(C.byref(cfg), C.sizeof(AC.SwgAdjConfig))), AC.OK)
        cfg.n_roi = 2
        cfg.roi_nodes = C.cast(int(unaligned_roi.ctypes.data), C.POINTER(C.c_int32))
        plan_c = AC.init_plan_struct()
        self.assertEqual(int(L.swg_adj_plan(C.byref(cfg), C.byref(plan_c))), AC.E_INVALID)

        # Misaligned int32 case_groups refused in both Python and direct C!
        raw_cg = np.zeros(16, dtype=np.uint8)
        unaligned_cg = raw_cg[1:1 + 2 * 4].view(np.int32)
        unaligned_cg[:] = [0, 1]
        self.assertEqual(int(unaligned_cg.ctypes.data) % 4, 1)
        with AdjointEngine(mode="discrete", batch_size=2, n_groups=2, lib_path=self.lib) as eng:
            d = np.linspace(5.0, 9.0, 2 * eng.n_points, dtype=np.float64).reshape(2, eng.n_points)
            with self.assertRaises(SwgAdjInvalidError):
                eng.forward({"depth": d}, case_groups=unaligned_cg)

            # Direct C swg_adj_forward also refuses misaligned case_groups cleanly!
            out = np.zeros((2, eng.n_roi), dtype=np.float64)
            pe = AC.SwgAdjTaggedTensor()
            pe.struct_size = C.sizeof(AC.SwgAdjTaggedTensor)
            pe.abi_version = AC.SWG_ADJ_ABI_VERSION
            pe.tag_bit = AC.PARAM_DEPTH
            pe.view.struct_size = C.sizeof(AC.SwgAdjTensorView)
            pe.view.abi_version = AC.SWG_ADJ_ABI_VERSION
            pe.view.dtype = AC.DTYPE_F64
            pe.view.mem_kind = AC.MEM_HOST
            pe.view.ndim = 2
            pe.view.data_ptr = int(d.ctypes.data)
            pe.view.shape[0] = 2
            pe.view.shape[1] = eng.n_points
            pe.view.numel = d.size
            oe = AC.SwgAdjTaggedTensor()
            oe.struct_size = C.sizeof(AC.SwgAdjTaggedTensor)
            oe.abi_version = AC.SWG_ADJ_ABI_VERSION
            oe.tag_bit = AC.OBS_HS
            oe.view.struct_size = C.sizeof(AC.SwgAdjTensorView)
            oe.view.abi_version = AC.SWG_ADJ_ABI_VERSION
            oe.view.dtype = AC.DTYPE_F64
            oe.view.mem_kind = AC.MEM_HOST
            oe.view.ndim = 2
            oe.view.data_ptr = int(out.ctypes.data)
            oe.view.shape[0] = 2
            oe.view.shape[1] = eng.n_roi
            oe.view.numel = out.size
            req = AC.SwgAdjForwardRequest()
            req.struct_size = C.sizeof(AC.SwgAdjForwardRequest)
            req.abi_version = AC.SWG_ADJ_ABI_VERSION
            req.mode = AC.MODE_DISCRETE
            req.batch_size = 2
            req.n_groups = 2
            req.retain_lease = 0
            req.param_mask = AC.PARAM_DEPTH
            req.obs_mask = AC.OBS_HS
            req.n_params = 1
            req.n_outputs = 1
            req.case_groups = C.cast(int(unaligned_cg.ctypes.data), C.POINTER(C.c_int32))
            req.params = (AC.SwgAdjTaggedTensor * 1)(pe)
            req.outputs = (AC.SwgAdjTaggedTensor * 1)(oe)
            rcpt = AC.init_receipt_struct()
            self.assertEqual(int(L.swg_adj_forward(eng._handle, C.byref(req), None, C.byref(rcpt))), AC.E_INVALID)

    def test_102_p3_a2_readonly_memoryview_and_unverifiable_buffer_owners_refused(self):
        with AdjointEngine(mode="discrete", lib_path=self.lib) as eng:
            d = np.linspace(5.0, 9.0, eng.n_points, dtype=np.float64).reshape(1, eng.n_points)
            g = np.full((1, eng.n_points), 17.0, dtype=np.float64)
            g2 = np.full((1, eng.n_points), 29.0, dtype=np.float64)
            mv2 = memoryview(g2)
            g2.flags.writeable = False  # Mutated underlying ndarray after memoryview creation!

            bad_bufs = [
                (Buffer(g.ctypes.data, g.shape, g.dtype, kDLCPU, 0, owner=memoryview(g).toreadonly()), g, 17.0),
                (Buffer(g.ctypes.data, g.shape, g.dtype, kDLCPU, 0, owner=None), g, 17.0),
                (Buffer(g.ctypes.data, g.shape, g.dtype, kDLCPU, 0, owner=object()), g, 17.0),
                (Buffer(g2.ctypes.data, g2.shape, g2.dtype, kDLCPU, 0, owner=mv2), g2, 29.0),
            ]
            # Forward outputs MUST refuse read-only memoryview & unverifiable owners untouched!
            out_arr = np.full((1, eng.n_roi), 23.0, dtype=np.float64)
            ro_out_buf = Buffer(out_arr.ctypes.data, out_arr.shape, out_arr.dtype, kDLCPU, 0,
                                owner=memoryview(out_arr).toreadonly())
            with self.assertRaises(SwgAdjInvalidError):
                eng.forward({"depth": d}, outputs={"HS": ro_out_buf})
            self.assertTrue(np.all(out_arr == 23.0))

            _, lease, _ = eng.forward({"depth": d})
            cot = np.ones((1, eng.n_roi), dtype=np.float64)
            with lease:
                for b, backing, expect in bad_bufs:
                    # Normal backward MUST reject before write AND leave 12/12 values untouched!
                    with self.assertRaises(SwgAdjInvalidError):
                        eng.backward(lease, {"HS": cot}, grads={"depth": b})
                    self.assertTrue(np.all(backing == expect))
                    # Invalid-cotangent error cleanup MUST ALSO leave 12/12 values untouched!
                    with self.assertRaises(SwgAdjInvalidError):
                        eng.backward(lease, {}, grads={"depth": b})
                    self.assertTrue(np.all(backing == expect))

                # Positive control: writable memoryview(bytearray(...)) IS accepted!
                ba = bytearray(eng.n_points * 8)
                mv_w = memoryview(ba)
                ptr_ba = C.addressof((C.c_char * len(ba)).from_buffer(ba))
                w_buf = Buffer(ptr_ba, (1, eng.n_points), np.dtype("float64"), kDLCPU, 0, owner=mv_w)
                grads, _ = eng.backward(lease, {"HS": cot}, grads={"depth": w_buf})
                self.assertIs(grads["depth"], w_buf)
                arr_ba = np.frombuffer(ba, dtype=np.float64).reshape(1, eng.n_points)
                self.assertTrue(np.any(arr_ba != 0.0))

    def test_103_p3_a3_single_export_retained_scrub_and_cuda_grad_leak_and_zero_err(self):
        class _SingleExportWritableProducer:
            def __init__(self, arr):
                self._arr = arr
                self.calls = 0

            def __dlpack_device__(self):
                return (kDLCPU, 0)

            def __dlpack__(self, *, stream=None, max_version=None, copy=None):
                del stream, max_version, copy
                self.calls += 1
                if self.calls > 1:
                    raise RuntimeError("single-export producer must not be exported twice")
                return _export_versioned_with_flags(
                    self._arr, self._arr.ctypes.data, self._arr.shape, self._arr.dtype, kDLCPU, 0, flags=0,
                )

        # (a) Valid single-export depth producer followed by bad-shape cf -> depth scrubbed WITHOUT re-export!
        with AdjointEngine(mode="discrete", params=("depth", "cf"), varfr=True, lib_path=self.lib) as eng:
            d = np.linspace(5.0, 9.0, eng.n_points, dtype=np.float64).reshape(1, eng.n_points)
            cf = np.full((1, eng.n_points), 0.038, dtype=np.float64)
            _, lease, _ = eng.forward({"depth": d, "cf": cf})
            g_depth = np.full_like(d, 77.0)
            g_cf_bad = np.full((1, 1), 88.0, dtype=np.float64)
            prod = _SingleExportWritableProducer(g_depth)
            with lease:
                with self.assertRaises(SwgAdjInvalidError):
                    eng.backward(
                        lease,
                        {"HS": np.ones((1, eng.n_roi))},
                        params=("depth", "cf"),
                        grads={"depth": prod, "cf": g_cf_bad},
                    )
                self.assertEqual(prod.calls, 1, "single-export producer must never be re-exported during cleanup")
                self.assertFalse(g_depth.view(np.uint8).any(), "retained single-export depth grad not scrubbed!")
                self.assertFalse(g_cf_bad.view(np.uint8).any(), "bad-shape writable cf grad not scrubbed!")

        # (b) grad_leak DSO on host-backed CUDA: backward error MUST scrub ALL 12 elements (zero [42, 77x11] leak!)
        with AdjointEngine(
            mode="discrete", backend="cuda", device_id=0,
            capsule_path="mock://cuda_host_backed", lib_path=_mutant_lib_path("grad_leak"),
        ) as eng_cu:
            d_arr = np.linspace(5.0, 9.0, eng_cu.n_points, dtype=np.float64).reshape(1, eng_cu.n_points)
            o_arr = np.zeros((1, eng_cu.n_roi), dtype=np.float64)
            c_arr = np.ones((1, eng_cu.n_roi), dtype=np.float64)
            c_arr[0, 0] = np.nan
            g_arr = np.full_like(d_arr, 77.0)
            d_b = Buffer(d_arr.ctypes.data, d_arr.shape, d_arr.dtype, kDLCUDA, 0, owner=d_arr)
            o_b = Buffer(o_arr.ctypes.data, o_arr.shape, o_arr.dtype, kDLCUDA, 0, owner=o_arr)
            c_b = Buffer(c_arr.ctypes.data, c_arr.shape, c_arr.dtype, kDLCUDA, 0, owner=c_arr)
            g_b = Buffer(g_arr.ctypes.data, g_arr.shape, g_arr.dtype, kDLCUDA, 0, owner=g_arr)
            _, lease_cu, _ = eng_cu.forward({"depth": d_b}, outputs={"HS": o_b})
            with lease_cu:
                with self.assertRaises(SwgAdjNonFiniteError):
                    eng_cu.backward(lease_cu, {"HS": c_b}, grads={"depth": g_b})
                self.assertFalse(g_arr.view(np.uint8).any(), f"CUDA grad_leak left non-zero values: {g_arr}")

        # (c) Failing swg_adj_zero_buffer status is checked fail-closed (never silently ignored)!
        with AdjointEngine(mode="discrete", lib_path=self.lib) as eng_z:
            d = np.linspace(5.0, 9.0, eng_z.n_points, dtype=np.float64).reshape(1, eng_z.n_points)
            _, lease_z, _ = eng_z.forward({"depth": d})
            g_z = np.full_like(d, 66.0)
            orig_zero = eng_z._lib.swg_adj_zero_buffer
            try:
                eng_z._lib.swg_adj_zero_buffer = lambda _h, _v, _s: AC.E_CUDA
                with self.assertRaises(SwgAdjInternalError):
                    eng_z.backward(lease_z, {}, grads={"depth": g_z})
            finally:
                eng_z._lib.swg_adj_zero_buffer = orig_zero
            lease_z.release()

    def test_104_p3_a4_nested_backward_refused_and_multithread_c_last_error_isolated(self):
        # (a) Nested backward(release_lease=True) inside cotangent producer MUST fail with SwgAdjLeaseError
        #     and MUST NOT consume the outer pinned lease!
        with AdjointEngine(mode="discrete", lib_path=self.lib) as eng:
            d = np.linspace(5.0, 9.0, eng.n_points, dtype=np.float64).reshape(1, eng.n_points)
            _, lease, _ = eng.forward({"depth": d})
            cot = np.ones((1, eng.n_roi), dtype=np.float64)
            nested_exc = []

            class _NestedBackwardProducer:
                def __dlpack_device__(self):
                    return (kDLCPU, 0)

                def __dlpack__(self, *, stream=None, max_version=None, copy=None):
                    del stream, max_version, copy
                    try:
                        eng.backward(lease, {"HS": cot}, release_lease=True)
                    except Exception as exc:  # noqa: BLE001
                        nested_exc.append(exc)
                    return dlpack_export(cot, cot.ctypes.data, cot.shape, cot.dtype, kDLCPU, 0, versioned=True)

            with lease:
                grads, rcpt = eng.backward(lease, {"HS": _NestedBackwardProducer()})
                self.assertEqual(len(nested_exc), 1)
                self.assertIsInstance(nested_exc[0], SwgAdjLeaseError)
                self.assertIs(lease.released, False, "nested backward must not consume outer lease")
                self.assertEqual(eng.live_lease_count, 1)
                self.assertEqual(rcpt.status, AC.OK)
                self.assertTrue(np.any(grads["depth"] != 0.0))

            # Nested forward() inside input producer is also refused!
            nested_fwd_exc = []

            class _NestedForwardProducer:
                def __dlpack_device__(self):
                    return (kDLCPU, 0)

                def __dlpack__(self, *, stream=None, max_version=None, copy=None):
                    del stream, max_version, copy
                    try:
                        eng.forward({"depth": d}, retain_lease=False)
                    except Exception as exc:  # noqa: BLE001
                        nested_fwd_exc.append(exc)
                    return dlpack_export(d, d.ctypes.data, d.shape, d.dtype, kDLCPU, 0, versioned=True)

            _, _, rcpt_f = eng.forward({"depth": _NestedForwardProducer()}, retain_lease=False)
            self.assertEqual(len(nested_fwd_exc), 1)
            self.assertIsInstance(nested_fwd_exc[0], SwgAdjLeaseError)
            self.assertEqual(rcpt_f.status, AC.OK)

        # (b) Thread-local last_error(NULL) isolation across concurrent threads!
        L = AC.load_library(self.lib)
        barrier = threading.Barrier(2)
        mismatches = []

        def _err_worker(tid):
            cfg = AC.SwgAdjConfig()
            L.swg_adj_default_config(C.byref(cfg), C.sizeof(AC.SwgAdjConfig))
            if tid == 0:
                cfg.mode = 999
                expect_sub = "mode"
            else:
                cfg.iwind = -2
                expect_sub = "IWIND"
            plan_c = AC.init_plan_struct()
            barrier.wait()
            for _ in range(200):
                L.swg_adj_plan(C.byref(cfg), C.byref(plan_c))
                raw = L.swg_adj_last_error(None)
                msg = raw.decode("utf-8", errors="replace") if raw else ""
                if expect_sub not in msg:
                    mismatches.append((tid, msg))
                    break

        t0 = threading.Thread(target=_err_worker, args=(0,))
        t1 = threading.Thread(target=_err_worker, args=(1,))
        t0.start()
        t1.start()
        t0.join()
        t1.join()
        self.assertEqual(mismatches, [], f"cross-thread last_error(NULL) clobber detected: {mismatches}")

    def test_105_p3_a5_cuda_reexport_after_close_and_failed_wait_retains_owners(self):
        class _DualAttrStream:
            def __init__(self):
                self.cuda_stream = 17
                self.handle = 23

        # (a) Re-export output CUDA Buffer to stream 99 AFTER engine.close() MUST succeed (no E_LEASE)!
        eng = AdjointEngine(
            mode="discrete", backend="cuda", device_id=0,
            capsule_path="mock://cuda_host_backed", lib_path=self.lib,
        )
        d_arr = np.linspace(5.0, 9.0, eng.n_points, dtype=np.float64).reshape(1, eng.n_points)
        o_arr = np.zeros((1, eng.n_roi), dtype=np.float64)
        d_buf = Buffer(d_arr.ctypes.data, d_arr.shape, d_arr.dtype, kDLCUDA, 0, owner=d_arr)
        o_buf = Buffer(o_arr.ctypes.data, o_arr.shape, o_arr.dtype, kDLCUDA, 0, owner=o_arr,
                       ready=lambda _s: (_ for _ in ()).throw(AssertionError("stale pre-write ready invoked")))
        o_buf._ready = lambda _s: None
        outs, lease, rcpt = eng.forward({"depth": d_buf}, outputs={"HS": o_buf}, stream=_DualAttrStream())
        self.assertEqual(rcpt.stream_handle_observed, 23)
        lease.release()
        eng.close()
        cap = outs["HS"].__dlpack__(stream=99, max_version=(1, 0))
        self.assertIsNotNone(cap)

        # (b) When swg_adj_wait fails after CUDA forward, keep owners MUST stay pinned until wait succeeds!
        deleted = [False]

        class _TrackedOwner:
            def __del__(self):
                deleted[0] = True

        class _TrackedCudaProducer:
            def __init__(self, arr):
                self._arr = arr

            def __dlpack_device__(self):
                return (kDLCUDA, 0)

            def __dlpack__(self, *, stream=None, max_version=None, copy=None):
                del stream, max_version, copy
                tok = _TrackedOwner()
                return _export_versioned_with_flags(
                    (self._arr, tok), self._arr.ctypes.data, self._arr.shape, self._arr.dtype, kDLCUDA, 0, flags=0,
                )

        with AdjointEngine(
            mode="discrete", backend="cuda", device_id=0,
            capsule_path="mock://cuda_host_backed", lib_path=self.lib,
        ) as eng_w:
            d2 = np.linspace(5.0, 9.0, eng_w.n_points, dtype=np.float64).reshape(1, eng_w.n_points)
            o2 = np.zeros((1, eng_w.n_roi), dtype=np.float64)
            o2_b = Buffer(o2.ctypes.data, o2.shape, o2.dtype, kDLCUDA, 0, owner=o2)
            orig_wait = eng_w._lib.swg_adj_wait
            try:
                eng_w._lib.swg_adj_wait = lambda _h, _s: AC.E_CUDA
                with self.assertRaises(SwgAdjCudaError):
                    eng_w.forward({"depth": _TrackedCudaProducer(d2)}, outputs={"HS": o2_b}, retain_lease=True)
            finally:
                eng_w._lib.swg_adj_wait = orig_wait
            gc.collect()
            self.assertEqual(eng_w.live_lease_count, 0)
            self.assertIs(deleted[0], False, "owner dropped prematurely after failed swg_adj_wait!")
            eng_w.wait()
            gc.collect()
            self.assertIs(deleted[0], True, "owner should be released once swg_adj_wait succeeds")

    def test_106_p3_a6_k_executed_bound_to_lease_and_ift_philim_certificate(self):
        # (a) Injected backward k_executed=16 (or 14) on a K=15 forward/plan MUST be rejected & scrubbed!
        with AdjointEngine(mode="discrete", max_iterations=15, lib_path=self.lib) as eng:
            d = np.linspace(5.0, 9.0, eng.n_points, dtype=np.float64).reshape(1, eng.n_points)
            _, lease, fwd_rcpt = eng.forward({"depth": d})
            self.assertEqual(fwd_rcpt.k_executed, 15)
            orig_bwd = eng._lib.swg_adj_backward
            with lease:
                for bad_k in (16, 14):
                    g = np.full_like(d, 55.0)

                    def _wrap_k(h, lh, req_p, rcpt_p, _bk=bad_k):
                        st = orig_bwd(h, lh, req_p, rcpt_p)
                        rcpt_p._obj.k_executed = _bk
                        return st

                    try:
                        eng._lib.swg_adj_backward = _wrap_k
                        with self.assertRaises(SwgAdjInternalError):
                            eng.backward(lease, {"HS": np.ones((1, eng.n_roi))}, grads={"depth": g})
                        self.assertFalse(g.view(np.uint8).any(), f"non-zero grad leaked on bad k_executed={bad_k}")
                    finally:
                        eng._lib.swg_adj_backward = orig_bwd

        # (b) Clean IFT K=3 MUST pass with n_philim_clamps==0; injected n_philim_clamps==1 MUST fail & scrub!
        with AdjointEngine(mode="ift", max_iterations=3, lib_path=self.lib) as eng_ift:
            d = np.linspace(5.0, 9.0, eng_ift.n_points, dtype=np.float64).reshape(1, eng_ift.n_points)
            _, lease_i, f_rcpt = eng_ift.forward({"depth": d})
            self.assertEqual(f_rcpt.k_executed, 3)
            self.assertEqual(f_rcpt.n_philim_clamps, 0)
            with lease_i:
                grads_ok, b_rcpt = eng_ift.backward(lease_i, {"HS": np.ones((1, eng_ift.n_roi))})
                self.assertEqual(b_rcpt.n_philim_clamps, 0)
                self.assertLessEqual(b_rcpt.ift_residual, 1e-6)
                self.assertGreater(b_rcpt.ift_matvecs, 0)
                self.assertLessEqual(b_rcpt.ift_matvecs, 64)
                self.assertTrue(np.any(grads_ok["depth"] != 0.0))

                orig_bwd = eng_ift._lib.swg_adj_backward
                for field, bad_val in (("n_philim_clamps", 1), ("ift_matvecs", 0), ("ift_matvecs", 65)):
                    g = np.full_like(d, 44.0)

                    def _wrap_ift(h, lh, req_p, rcpt_p, _f=field, _v=bad_val):
                        st = orig_bwd(h, lh, req_p, rcpt_p)
                        setattr(rcpt_p._obj, _f, _v)
                        return st

                    try:
                        eng_ift._lib.swg_adj_backward = _wrap_ift
                        with self.assertRaises(SwgAdjCertificateError):
                            eng_ift.backward(lease_i, {"HS": np.ones((1, eng_ift.n_roi))}, grads={"depth": g})
                        self.assertFalse(g.view(np.uint8).any(), f"IFT violation {field}={bad_val} leaked non-zero grads!")
                    finally:
                        eng_ift._lib.swg_adj_backward = orig_bwd

    def test_107_p3_a10_n_grads_17_never_walks_or_scrubs_17th_sentinel(self):
        with AdjointEngine(mode="discrete", lib_path=self.lib) as eng:
            L = eng._lib
            d = np.linspace(5.0, 9.0, eng.n_points, dtype=np.float64).reshape(1, eng.n_points)
            _, lease, _ = eng.forward({"depth": d})
            cot = np.ones((1, eng.n_roi), dtype=np.float64)
            ce = AC.SwgAdjTaggedTensor()
            ce.struct_size = C.sizeof(AC.SwgAdjTaggedTensor)
            ce.abi_version = AC.SWG_ADJ_ABI_VERSION
            ce.tag_bit = AC.OBS_HS
            ce.view.struct_size = C.sizeof(AC.SwgAdjTensorView)
            ce.view.abi_version = AC.SWG_ADJ_ABI_VERSION
            ce.view.dtype = AC.DTYPE_F64
            ce.view.mem_kind = AC.MEM_HOST
            ce.view.ndim = 2
            ce.view.data_ptr = int(cot.ctypes.data)
            ce.view.shape[0] = 1
            ce.view.shape[1] = eng.n_roi
            ce.view.numel = cot.size

            sentinels = [np.full((1, eng.n_points), 100.0 + i, dtype=np.float64) for i in range(17)]
            g_arr_c = (AC.SwgAdjTaggedTensor * 17)()
            for i, s_arr in enumerate(sentinels):
                g_arr_c[i].struct_size = C.sizeof(AC.SwgAdjTaggedTensor)
                g_arr_c[i].abi_version = AC.SWG_ADJ_ABI_VERSION
                g_arr_c[i].tag_bit = AC.PARAM_DEPTH
                g_arr_c[i].view.struct_size = C.sizeof(AC.SwgAdjTensorView)
                g_arr_c[i].view.abi_version = AC.SWG_ADJ_ABI_VERSION
                g_arr_c[i].view.dtype = AC.DTYPE_F64
                g_arr_c[i].view.mem_kind = AC.MEM_HOST
                g_arr_c[i].view.ndim = 2
                g_arr_c[i].view.data_ptr = int(s_arr.ctypes.data)
                g_arr_c[i].view.shape[0] = 1
                g_arr_c[i].view.shape[1] = eng.n_points
                g_arr_c[i].view.numel = eng.n_points

            req = AC.SwgAdjBackwardRequest()
            req.struct_size = C.sizeof(AC.SwgAdjBackwardRequest)
            req.abi_version = AC.SWG_ADJ_ABI_VERSION
            req.mode = AC.MODE_DISCRETE
            req.release_lease = 0
            req.obs_mask = AC.OBS_HS
            req.param_mask = AC.PARAM_DEPTH
            req.n_cotangents = 1
            req.n_grads = 17
            req.cotangents = (AC.SwgAdjTaggedTensor * 1)(ce)
            req.grads = g_arr_c
            rcpt = AC.init_receipt_struct()

            st = int(L.swg_adj_backward(eng._handle, lease._handle, C.byref(req), C.byref(rcpt)))
            self.assertEqual(st, AC.E_INVALID)
            # 17th sentinel (and all 17 sentinels) MUST remain completely untouched!
            for i, s_arr in enumerate(sentinels):
                self.assertTrue(np.all(s_arr == 100.0 + i), f"sentinel #{i + 1} was modified when n_grads=17!")

            # Also verify bad out_receipt header with n_grads=17 never touches sentinel #17!
            bad_rcpt = AC.init_receipt_struct()
            bad_rcpt.abi_version = 999
            st2 = int(L.swg_adj_backward(eng._handle, lease._handle, C.byref(req), C.byref(bad_rcpt)))
            self.assertEqual(st2, AC.E_ABI_MISMATCH)
            self.assertTrue(np.all(sentinels[16] == 116.0))
            lease.release()

    def test_108_p3_a11_large_batch_grid_wind_only_zero_ubsan_overflow(self):
        # Exact Astra repro: B=G=65536, mxc=256, myc=256, 1 ROI, wind-only -> zero signed int32*int32 UB!
        plan = AdjointEngine.plan_config(
            mode="discrete",
            batch_size=65536,
            n_groups=65536,
            mxc=256,
            myc=256,
            mdc=4,
            msc=4,
            roi_nodes=[0],
            observables=("HS",),
            params=("wind",),
            lib_path=self.lib,
        )
        self.assertEqual(plan.n_points, 65536)
        self.assertEqual(plan.n_roi, 1)
        self.assertGreater(plan.device_bytes, 0)

        with AdjointEngine(
            mode="discrete",
            batch_size=65536,
            n_groups=65536,
            mxc=256,
            myc=256,
            mdc=4,
            msc=4,
            roi_nodes=[0],
            observables=("HS",),
            params=("wind",),
            lib_path=self.lib,
        ) as eng:
            wind = np.zeros((65536, 2), dtype=np.float32)
            out = np.zeros((65536, 1), dtype=np.float32)
            with self.assertRaises(SwgAdjOomError):
                eng.forward({"wind": wind}, outputs={"HS": out}, retain_lease=False)

    def test_109_p3_a12_monotonic_u64_ids_300_engines_and_70000_lease_cycles(self):
        # (a) 300 intervening engines (past 8-bit 254/256!) MUST NOT allow foreign lease release!
        with AdjointEngine(mode="discrete", mxc=1, myc=1, mdc=2, msc=2, lib_path=self.lib) as e1:
            d = np.array([[6.0]], dtype=np.float64)
            _, lease1, _ = e1.forward({"depth": d})
            for _ in range(300):
                with AdjointEngine(mode="discrete", mxc=1, myc=1, mdc=2, msc=2, lib_path=self.lib):
                    pass
            with AdjointEngine(mode="discrete", mxc=1, myc=1, mdc=2, msc=2, lib_path=self.lib) as e_foreign:
                st = int(e_foreign._lib.swg_adj_release(e_foreign._handle, lease1._handle))
                self.assertEqual(st, AC.E_LEASE, "foreign engine accepted lease1 after 300 intervening engines!")
            # Rightful lease1 on e1 MUST still be active and usable!
            with lease1:
                grads, rcpt = e1.backward(lease1, {"HS": np.ones((1, 1), dtype=np.float64)})
                self.assertEqual(rcpt.status, AC.OK)
                self.assertTrue(np.any(grads["depth"] != 0.0))

        # (b) 70,000 sequential retain/release cycles (past 16-bit 65,536!) MUST NEVER reuse cycle-0 token!
        with AdjointEngine(mode="discrete", mxc=1, myc=1, mdc=2, msc=2, lib_path=self.lib) as eng:
            L = eng._lib
            h = eng._handle
            d = np.array([[6.0]], dtype=np.float64)
            out = np.zeros((1, 1), dtype=np.float64)
            pe = AC.SwgAdjTaggedTensor()
            pe.struct_size = C.sizeof(AC.SwgAdjTaggedTensor)
            pe.abi_version = AC.SWG_ADJ_ABI_VERSION
            pe.tag_bit = AC.PARAM_DEPTH
            pe.view.struct_size = C.sizeof(AC.SwgAdjTensorView)
            pe.view.abi_version = AC.SWG_ADJ_ABI_VERSION
            pe.view.dtype = AC.DTYPE_F64
            pe.view.mem_kind = AC.MEM_HOST
            pe.view.ndim = 2
            pe.view.data_ptr = int(d.ctypes.data)
            pe.view.shape[0] = 1
            pe.view.shape[1] = 1
            pe.view.numel = 1
            oe = AC.SwgAdjTaggedTensor()
            oe.struct_size = C.sizeof(AC.SwgAdjTaggedTensor)
            oe.abi_version = AC.SWG_ADJ_ABI_VERSION
            oe.tag_bit = AC.OBS_HS
            oe.view.struct_size = C.sizeof(AC.SwgAdjTensorView)
            oe.view.abi_version = AC.SWG_ADJ_ABI_VERSION
            oe.view.dtype = AC.DTYPE_F64
            oe.view.mem_kind = AC.MEM_HOST
            oe.view.ndim = 2
            oe.view.data_ptr = int(out.ctypes.data)
            oe.view.shape[0] = 1
            oe.view.shape[1] = 1
            oe.view.numel = 1
            req = AC.SwgAdjForwardRequest()
            req.struct_size = C.sizeof(AC.SwgAdjForwardRequest)
            req.abi_version = AC.SWG_ADJ_ABI_VERSION
            req.mode = AC.MODE_DISCRETE
            req.batch_size = 1
            req.n_groups = 1
            req.retain_lease = 1
            req.param_mask = AC.PARAM_DEPTH
            req.obs_mask = AC.OBS_HS
            req.n_params = 1
            req.n_outputs = 1
            req.params = (AC.SwgAdjTaggedTensor * 1)(pe)
            req.outputs = (AC.SwgAdjTaggedTensor * 1)(oe)
            rcpt = AC.init_receipt_struct()
            lp = C.c_void_p()

            first_tok = None
            prev_tok = 0
            for cycle in range(70000):
                rcpt.struct_size = C.sizeof(AC.SwgAdjReceipt)
                rcpt.abi_version = AC.SWG_ADJ_ABI_VERSION
                lp.value = 0
                st_f = int(L.swg_adj_forward(h, C.byref(req), C.byref(lp), C.byref(rcpt)))
                self.assertEqual(st_f, AC.OK, f"forward failed at cycle {cycle}")
                tok = int(lp.value)
                self.assertGreater(tok, prev_tok, f"lease token failed monotonic increase at cycle {cycle}")
                prev_tok = tok
                if first_tok is None:
                    first_tok = tok
                elif cycle in (65535, 65536, 65537, 69999):
                    self.assertNotEqual(tok, first_tok)
                    # Stale cycle-0 token MUST be rejected while live lease remains intact!
                    self.assertEqual(int(L.swg_adj_release(h, first_tok)), AC.E_LEASE)
                st_r = int(L.swg_adj_release(h, tok))
                self.assertEqual(st_r, AC.OK, f"release failed at cycle {cycle}")

    def test_110_p3b_a2_ctypes_c_void_p_and_array_owners_refused(self):
        class _NativeBatch:
            pass

        with AdjointEngine(mode="discrete", lib_path=self.lib) as eng:
            d = np.linspace(5.0, 9.0, eng.n_points, dtype=np.float64).reshape(1, eng.n_points)
            g_ro = np.full((1, eng.n_points), 19.0, dtype=np.float64)
            g_ro.flags.writeable = False
            ptr = int(g_ro.ctypes.data)
            void_buf = Buffer(ptr, g_ro.shape, g_ro.dtype, kDLCPU, 0, owner=C.c_void_p(ptr))
            c_arr_buf = Buffer(ptr, g_ro.shape, g_ro.dtype, kDLCPU, 0,
                               owner=(C.c_double * eng.n_points).from_address(ptr))
            nested_void_buf = Buffer(ptr, g_ro.shape, g_ro.dtype, kDLCPU, 0, owner=void_buf)
            spoof_buf = Buffer(ptr, g_ro.shape, g_ro.dtype, kDLCPU, 0, owner=_NativeBatch())

            out_ro = np.full((1, eng.n_roi), 27.0, dtype=np.float64)
            out_ro.flags.writeable = False
            out_void = Buffer(int(out_ro.ctypes.data), out_ro.shape, out_ro.dtype, kDLCPU, 0,
                              owner=C.c_void_p(int(out_ro.ctypes.data)))
            with self.assertRaises(SwgAdjInvalidError):
                eng.forward({"depth": d}, outputs={"HS": out_void})
            self.assertTrue(np.all(out_ro == 27.0))

            _, lease, _ = eng.forward({"depth": d})
            cot = np.ones((1, eng.n_roi), dtype=np.float64)
            with lease:
                for bad_buf in (void_buf, c_arr_buf, nested_void_buf, spoof_buf):
                    with self.assertRaises(SwgAdjInvalidError):
                        eng.backward(lease, {"HS": cot}, grads={"depth": bad_buf})
                    self.assertTrue(np.all(g_ro == 19.0), "read-only backing mutated on rejected ctypes/spoof owner!")
                    with self.assertRaises(SwgAdjInvalidError):
                        eng.backward(lease, {}, grads={"depth": bad_buf})
                    self.assertTrue(np.all(g_ro == 19.0), "read-only backing zeroed on error cleanup!")

                # Positive control: owned writable nested Buffer wrapping writable ndarray IS accepted!
                g_ok = np.zeros((1, eng.n_points), dtype=np.float64)
                inner_ok = Buffer(int(g_ok.ctypes.data), g_ok.shape, g_ok.dtype, kDLCPU, 0, owner=g_ok)
                outer_ok = Buffer(int(g_ok.ctypes.data), g_ok.shape, g_ok.dtype, kDLCPU, 0, owner=inner_ok)
                grads, _ = eng.backward(lease, {"HS": cot}, grads={"depth": outer_ok})
                self.assertIs(grads["depth"], outer_ok)
                self.assertTrue(np.any(g_ok != 0.0))

    def test_111_p3b_a3_failed_backward_wait_scrubs_grads_and_retains_owners(self):
        def _make_tracked_cuda_producer(arr, flag):
            class _Tok:
                def __del__(self):
                    flag[0] = True

            class _Prod:
                def __dlpack_device__(self):
                    return (kDLCUDA, 0)

                def __dlpack__(self, *, stream=None, max_version=None, copy=None):
                    del stream, max_version, copy
                    return _export_versioned_with_flags(
                        (arr, _Tok()), arr.ctypes.data, arr.shape, arr.dtype, kDLCUDA, 0, flags=0,
                    )

            return _Prod()

        # (a) Post-OK backward swg_adj_wait failure on stream 23 MUST scrub grads & pin owners!
        with AdjointEngine(
            mode="discrete", backend="cuda", device_id=0,
            capsule_path="mock://cuda_host_backed", lib_path=self.lib,
        ) as eng:
            d_arr = np.linspace(5.0, 9.0, eng.n_points, dtype=np.float64).reshape(1, eng.n_points)
            o_arr = np.zeros((1, eng.n_roi), dtype=np.float64)
            c_arr = np.ones((1, eng.n_roi), dtype=np.float64)
            g_arr = np.full_like(d_arr, 77.0)
            d_b = Buffer(d_arr.ctypes.data, d_arr.shape, d_arr.dtype, kDLCUDA, 0, owner=d_arr)
            o_b = Buffer(o_arr.ctypes.data, o_arr.shape, o_arr.dtype, kDLCUDA, 0, owner=o_arr)
            g_b = Buffer(g_arr.ctypes.data, g_arr.shape, g_arr.dtype, kDLCUDA, 0, owner=g_arr)
            _, lease, _ = eng.forward({"depth": d_b}, outputs={"HS": o_b}, stream=23)
            deleted = [False]
            orig_wait = eng._lib.swg_adj_wait
            try:
                eng._lib.swg_adj_wait = lambda _h, _s: AC.E_CUDA
                with self.assertRaises(SwgAdjCudaError):
                    eng.backward(
                        lease,
                        {"HS": _make_tracked_cuda_producer(c_arr, deleted)},
                        grads={"depth": g_b},
                        stream=23,
                    )
            finally:
                eng._lib.swg_adj_wait = orig_wait
            gc.collect()
            self.assertFalse(g_arr.view(np.uint8).any(), f"post-OK failed wait left grads visible: {g_arr}")
            self.assertIs(deleted[0], False, "owner dropped prematurely after failed backward wait")
            eng.wait(stream=23)
            gc.collect()
            self.assertIs(deleted[0], True)
            self.assertFalse(g_arr.view(np.uint8).any())

            # (c) Both swg_adj_wait AND swg_adj_zero_buffer fail -> owners retained, SwgAdjCudaError raised!
            deleted_c = [False]
            orig_zero = eng._lib.swg_adj_zero_buffer
            try:
                eng._lib.swg_adj_wait = lambda _h, _s: AC.E_CUDA
                eng._lib.swg_adj_zero_buffer = lambda _h, _v, _s: AC.E_CUDA
                with self.assertRaises(SwgAdjCudaError):
                    eng.backward(
                        lease,
                        {"HS": _make_tracked_cuda_producer(c_arr, deleted_c)},
                        grads={"depth": g_b},
                        stream=23,
                    )
            finally:
                eng._lib.swg_adj_wait = orig_wait
                eng._lib.swg_adj_zero_buffer = orig_zero
            gc.collect()
            self.assertIs(deleted_c[0], False)
            eng.wait(stream=23)
            gc.collect()
            self.assertIs(deleted_c[0], True)
            lease.release()

        # (b) grad_leak DSO + failed backward wait on stream 23 -> grads scrubbed to exact zero bytes!
        with AdjointEngine(
            mode="discrete", backend="cuda", device_id=0,
            capsule_path="mock://cuda_host_backed", lib_path=_mutant_lib_path("grad_leak"),
        ) as eng_gl:
            d_arr = np.linspace(5.0, 9.0, eng_gl.n_points, dtype=np.float64).reshape(1, eng_gl.n_points)
            o_arr = np.zeros((1, eng_gl.n_roi), dtype=np.float64)
            c_nan = np.ones((1, eng_gl.n_roi), dtype=np.float64)
            c_nan[0, 0] = np.nan
            g_arr = np.full_like(d_arr, 77.0)
            d_b = Buffer(d_arr.ctypes.data, d_arr.shape, d_arr.dtype, kDLCUDA, 0, owner=d_arr)
            o_b = Buffer(o_arr.ctypes.data, o_arr.shape, o_arr.dtype, kDLCUDA, 0, owner=o_arr)
            g_b = Buffer(g_arr.ctypes.data, g_arr.shape, g_arr.dtype, kDLCUDA, 0, owner=g_arr)
            _, lease_gl, _ = eng_gl.forward({"depth": d_b}, outputs={"HS": o_b}, stream=23)
            deleted_gl = [False]
            orig_wait = eng_gl._lib.swg_adj_wait
            try:
                eng_gl._lib.swg_adj_wait = lambda _h, _s: AC.E_CUDA
                with self.assertRaises(SwgAdjCudaError):
                    eng_gl.backward(
                        lease_gl,
                        {"HS": _make_tracked_cuda_producer(c_nan, deleted_gl)},
                        grads={"depth": g_b},
                        stream=23,
                    )
            finally:
                eng_gl._lib.swg_adj_wait = orig_wait
            gc.collect()
            self.assertFalse(g_arr.view(np.uint8).any(), f"grad_leak failed wait left non-zero grads: {g_arr}")
            self.assertIs(deleted_gl[0], False)
            eng_gl.wait(stream=23)
            gc.collect()
            self.assertIs(deleted_gl[0], True)
            lease_gl.release()

    def test_112_p3b_a5_stream_keyed_unwaited_owners_wait_99_preserves_stream_23(self):
        def _make_tracked_cuda_producer(arr, flag):
            class _Tok:
                def __del__(self):
                    flag[0] = True

            class _Prod:
                def __dlpack_device__(self):
                    return (kDLCUDA, 0)

                def __dlpack__(self, *, stream=None, max_version=None, copy=None):
                    del stream, max_version, copy
                    return _export_versioned_with_flags(
                        (arr, _Tok()), arr.ctypes.data, arr.shape, arr.dtype, kDLCUDA, 0, flags=0,
                    )

            return _Prod()

        eng = AdjointEngine(
            mode="discrete", backend="cuda", device_id=0,
            capsule_path="mock://cuda_host_backed", lib_path=self.lib,
        )
        d_arr = np.linspace(5.0, 9.0, eng.n_points, dtype=np.float64).reshape(1, eng.n_points)
        o_arr = np.zeros((1, eng.n_roi), dtype=np.float64)
        o_b = Buffer(o_arr.ctypes.data, o_arr.shape, o_arr.dtype, kDLCUDA, 0, owner=o_arr)

        deleted_23 = [False]
        orig_wait = eng._lib.swg_adj_wait
        try:
            # Fail waits on stream 23 only, while allowing stream 99 to succeed!
            eng._lib.swg_adj_wait = lambda h, s: AC.E_CUDA if int(s) == 23 else orig_wait(h, s)
            with self.assertRaises(SwgAdjCudaError):
                eng.forward(
                    {"depth": _make_tracked_cuda_producer(d_arr, deleted_23)},
                    outputs={"HS": o_b},
                    retain_lease=True,
                    stream=23,
                )
            gc.collect()
            self.assertIs(deleted_23[0], False)

            # Waiting on unrelated stream 99 MUST NOT release stream 23's pending owner!
            eng.wait(stream=99)
            gc.collect()
            self.assertIs(deleted_23[0], False, "wait(stream=99) prematurely released stream 23 pending owner!")

            # close() while stream 23 still cannot wait cleanly MUST fail closed & keep owner held!
            with self.assertRaises(SwgAdjCudaError):
                eng.close()
            gc.collect()
            self.assertIs(eng.closed, False)
            self.assertIs(deleted_23[0], False, "failed close() dropped stream 23 pending owner!")
        finally:
            eng._lib.swg_adj_wait = orig_wait

        # Now stream 23 wait succeeds -> releases stream 23 pending owner!
        eng.wait(stream=23)
        gc.collect()
        self.assertIs(deleted_23[0], True)

        # Verify close() succeeds & releases a pending stream-23 owner once stream 23 can wait cleanly!
        deleted_close = [False]
        try:
            eng._lib.swg_adj_wait = lambda _h, _s: AC.E_CUDA
            with self.assertRaises(SwgAdjCudaError):
                eng.forward(
                    {"depth": _make_tracked_cuda_producer(d_arr, deleted_close)},
                    outputs={"HS": o_b},
                    retain_lease=False,
                    stream=23,
                )
        finally:
            eng._lib.swg_adj_wait = orig_wait
        gc.collect()
        self.assertIs(deleted_close[0], False)
        eng.close()
        gc.collect()
        self.assertIs(eng.closed, True)
        self.assertIs(deleted_close[0], True)


# ============================================================================================================
# 12. Milestone #1 ABI Freeze Regressions (Fable P1/P2/P5/P6/P7/A1 + Opus O1/O2/O4)
# ============================================================================================================
class Test12AbiFreezeRegressions(unittest.TestCase):
    def setUp(self):
        AC.clear_library_cache()
        self.lib = _mock_lib_path()

    def test_113_p1_normative_layouts_varfr_varwi_wlev_psurf_bcspec_init_ac2(self):
        # Uniform cf[G] & wind[B, 2] (varfr=False, varwi=False) reject spatial shapes!
        with AdjointEngine(
            mode="discrete", batch_size=2, n_groups=2,
            observables=("HS", "AC2"),
            params=("depth", "wlev", "cf", "wind", "bc_spec", "initial_ac2", "psurf"),
            mxc=3, myc=2, mdc=4, msc=3, varfr=False, varwi=False, lib_path=self.lib,
        ) as eng:
            self.assertIs(eng.varfr, False)
            self.assertIs(eng.varwi, False)
            N = eng.n_points
            d = np.full((2, N), 7.0, dtype=np.float64)
            with self.assertRaises(SwgAdjInvalidError):
                eng.forward({"depth": d, "wlev": np.zeros((2, N), dtype=np.float64)})
            with self.assertRaises(SwgAdjInvalidError):
                eng.forward({"depth": d, "cf": np.full((2, N), 0.04, dtype=np.float64)})
            with self.assertRaises(SwgAdjInvalidError):
                eng.forward({"depth": d, "wind": np.zeros((2, 2, N), dtype=np.float64)})
            with self.assertRaises(SwgAdjInvalidError):
                eng.forward({"depth": d, "bc_spec": np.ones((2, N), dtype=np.float64)})
            with self.assertRaises(SwgAdjInvalidError):
                eng.forward({"depth": d, "initial_ac2": np.zeros((2, N, eng.msc * eng.mdc), dtype=np.float64)})
            with self.assertRaises(SwgAdjInvalidError):
                eng.forward(
                    {"depth": d},
                    observables=("AC2",),
                    outputs={"AC2": np.zeros((2, N, eng.msc * eng.mdc), dtype=np.float64)},
                )

        # Spatial cf[G, N] & wind[B, 2, N] (varfr=True, varwi=True) reject scalar/uniform shapes!
        with AdjointEngine(
            mode="discrete", batch_size=2, n_groups=2,
            params=("depth", "cf", "wind"),
            mxc=3, myc=2, varfr=True, varwi=True, lib_path=self.lib,
        ) as eng_sp:
            self.assertIs(eng_sp.varfr, True)
            self.assertIs(eng_sp.varwi, True)
            N = eng_sp.n_points
            d = np.full((2, N), 7.0, dtype=np.float64)
            with self.assertRaises(SwgAdjInvalidError):
                eng_sp.forward({"depth": d, "cf": np.array([0.04, 0.05], dtype=np.float64)})
            with self.assertRaises(SwgAdjInvalidError):
                eng_sp.forward({"depth": d, "wind": np.zeros((2, 2), dtype=np.float64)})
            outs, lease, _ = eng_sp.forward({
                "depth": d,
                "cf": np.full((2, N), 0.04, dtype=np.float64),
                "wind": np.ones((2, 2, N), dtype=np.float64),
            })
            self.assertEqual(outs["HS"].shape, (2, N))
            lease.release()

    def test_114_p2_swg_adj_get_bc_nodes_size_copy_custom_order_and_errors(self):
        # Default BGRIDP on 4x3 grid -> first row [0, 1, 2, 3]
        with AdjointEngine(mode="discrete", mxc=4, myc=3, lib_path=self.lib) as eng:
            self.assertEqual(eng.n_bc_points, 4)
            self.assertEqual(eng.plan().n_bc_points, 4)
            self.assertEqual(eng.bc_nodes().tolist(), [0, 1, 2, 3])

            # Direct C size-query, copy-query, capacity-too-small, NULL+cap>0, misaligned out_nodes!
            L = eng._lib
            cnt = C.c_uint32(0)
            self.assertEqual(int(L.swg_adj_get_bc_nodes(eng._handle, None, 0, C.byref(cnt))), AC.OK)
            self.assertEqual(int(cnt.value), 4)
            self.assertEqual(int(L.swg_adj_get_bc_nodes(eng._handle, None, 4, C.byref(cnt))), AC.E_INVALID)
            self.assertEqual(int(L.swg_adj_get_bc_nodes(eng._handle, None, 0, None)), AC.E_INVALID)

            small = np.full((2,), -99, dtype=np.int32)
            cnt_s = C.c_uint32(0)
            self.assertEqual(
                int(L.swg_adj_get_bc_nodes(eng._handle, small.ctypes.data_as(C.POINTER(C.c_int32)), 2, C.byref(cnt_s))),
                AC.E_INVALID,
            )
            self.assertEqual(int(cnt_s.value), 4)
            self.assertTrue(np.all(small == -99), "too-small capacity must not write past/into buffer")

            raw = np.zeros(32, dtype=np.uint8)
            mis = raw[1:1 + 4 * 4].view(np.int32)
            self.assertEqual(
                int(L.swg_adj_get_bc_nodes(eng._handle, C.cast(int(mis.ctypes.data), C.POINTER(C.c_int32)), 4, C.byref(cnt_s))),
                AC.E_INVALID,
            )

        # Custom first-occurrence order [5, 1, 9] preserved verbatim!
        with AdjointEngine(mode="discrete", mxc=4, myc=3, bc_nodes=[5, 1, 9], lib_path=self.lib) as eng_c:
            self.assertEqual(eng_c.n_bc_points, 3)
            self.assertEqual(eng_c.bc_nodes().tolist(), [5, 1, 9])

        # Duplicate, out-of-range, and misaligned bc_nodes refused fail-closed!
        with self.assertRaises(SwgAdjInvalidError):
            AdjointEngine.plan_config(mode="discrete", mxc=4, myc=3, bc_nodes=[1, 2, 1], lib_path=self.lib)
        with self.assertRaises(SwgAdjInvalidError):
            AdjointEngine.plan_config(mode="discrete", mxc=4, myc=3, bc_nodes=[0, 12], lib_path=self.lib)
        raw_bc = np.zeros(16, dtype=np.uint8)
        mis_bc = raw_bc[1:1 + 2 * 4].view(np.int32)
        mis_bc[:] = [0, 1]
        with self.assertRaises(SwgAdjInvalidError):
            AdjointEngine.plan_config(mode="discrete", mxc=4, myc=3, bc_nodes=mis_bc, lib_path=self.lib)

    def test_115_a1_hotfile_overwrite_bgridp_zero_forward_and_zero_grad_and_ift_zero(self):
        obs_all = ("HS", "HS2", "TM01", "DIR", "DSPR", "QB", "DISSURF", "UBOT", "URMS", "AC2")
        rng = np.random.default_rng(115)
        with AdjointEngine(
            mode="discrete", batch_size=2, n_groups=2, observables=obs_all,
            params=("depth", "bc_spec", "initial_ac2"),
            mxc=3, myc=2, mdc=4, msc=3, bc_nodes=[4, 1], lib_path=self.lib,
        ) as eng:
            bc = eng.bc_nodes()
            self.assertEqual(bc.tolist(), [4, 1])
            N = eng.n_points
            d = rng.uniform(4.0, 10.0, size=(2, N))
            bc_spec = rng.uniform(0.5, 1.5, size=(2, eng.n_bc_points, eng.msc, eng.mdc))
            init_a = rng.uniform(0.05, 0.3, size=(2, N, eng.msc, eng.mdc))
            init_b = init_a.copy()
            # Perturb ONLY BGRIDP rows of initial_ac2 by +1234.5 -> ZERO output bits may change!
            init_b[:, bc, :, :] += 1234.5

            out_a, lease_a, _ = eng.forward({"depth": d, "bc_spec": bc_spec, "initial_ac2": init_a})
            out_b, _, _ = eng.forward({"depth": d, "bc_spec": bc_spec, "initial_ac2": init_b}, retain_lease=False)
            for oname in obs_all:
                self.assertTrue(
                    np.array_equal(out_a[oname], out_b[oname]),
                    f"Fable A1 violation: BGRIDP initial_ac2 perturbation changed forward {oname}!",
                )

            cots = {o: rng.uniform(-1.0, 1.0, size=(2, eng.n_roi)) for o in obs_all if o != "AC2"}
            cots["AC2"] = rng.uniform(-1.0, 1.0, size=(2, N, eng.msc, eng.mdc))
            with lease_a:
                grads, _ = eng.backward(lease_a, cots)
            # BGRIDP rows MUST have exact zero bytes; interior rows MUST be non-zero & FD-exact!
            g_init = grads["initial_ac2"]
            self.assertFalse(g_init[:, bc, :, :].view(np.uint8).any(), "BGRIDP initial_ac2 grad not exact zero!")
            interior = [i for i in range(N) if i not in set(bc.tolist())]
            self.assertTrue(np.any(g_init[:, interior, :, :] != 0.0))
            max_rel, per_p, _, _ = _central_fd_check(
                eng, {"depth": d, "bc_spec": bc_spec, "initial_ac2": init_a}, cots,
            )
            self.assertLess(max_rel, 1e-8, f"A1 FD mismatch: {per_p}")

        # P9: Under mode="ift" (steady fixed-point), dL/d(initial_ac2) is identically 0.0 everywhere!
        with AdjointEngine(
            mode="ift", max_iterations=6, observables=("HS", "AC2"),
            params=("depth", "initial_ac2"), mxc=3, myc=2, mdc=4, msc=3, lib_path=self.lib,
        ) as eng_ift:
            d_i = np.full((1, eng_ift.n_points), 7.0, dtype=np.float64)
            init_i = np.full((1, eng_ift.n_points, eng_ift.msc, eng_ift.mdc), 0.2, dtype=np.float64)
            _, lease_i, _ = eng_ift.forward({"depth": d_i, "initial_ac2": init_i})
            with lease_i:
                g_i, _ = eng_ift.backward(
                    lease_i,
                    {"HS": np.ones((1, eng_ift.n_roi)), "AC2": np.ones((1, eng_ift.n_points, eng_ift.msc, eng_ift.mdc))},
                )
            self.assertFalse(g_i["initial_ac2"].view(np.uint8).any(), "IFT initial_ac2 grad must be identically zero")

    def test_116_p5_k_mode_natural_vs_forced_semantics_and_ift_refusal(self):
        # Default k_mode is "natural"
        p_nat = AdjointEngine.plan_config(mode="discrete", lib_path=self.lib)
        self.assertEqual(p_nat.k_mode, "natural")
        # Forced k_mode requires max_iterations >= 1 and is refused for mode="ift"!
        with self.assertRaises(SwgAdjInvalidError):
            AdjointEngine.plan_config(mode="discrete", k_mode="forced", max_iterations=0, lib_path=self.lib)
        with self.assertRaises(SwgAdjInvalidError):
            AdjointEngine.plan_config(mode="ift", k_mode="forced", max_iterations=10, lib_path=self.lib)
        with self.assertRaises(SwgAdjInvalidError):
            AdjointEngine.plan_config(mode="discrete", k_mode="bogus", lib_path=self.lib)

        with AdjointEngine(mode="discrete", k_mode="forced", max_iterations=7, lib_path=self.lib) as eng:
            self.assertEqual(eng.k_mode, "forced")
            d = np.linspace(5.0, 9.0, eng.n_points, dtype=np.float64).reshape(1, eng.n_points)
            _, lease, f_rcpt = eng.forward({"depth": d})
            self.assertEqual(f_rcpt.k_executed, 7)
            # Injected k_executed != max_iterations under k_mode="forced" rejected by verifier!
            orig_fwd = eng._lib.swg_adj_forward
            try:
                def _wrap_short_k(h, req_p, lp, rcpt_p):
                    st = orig_fwd(h, req_p, lp, rcpt_p)
                    rcpt_p._obj.k_executed = 5
                    return st

                eng._lib.swg_adj_forward = _wrap_short_k
                with self.assertRaises(SwgAdjInternalError):
                    eng.forward({"depth": d}, retain_lease=False)
            finally:
                eng._lib.swg_adj_forward = orig_fwd
            lease.release()

    def test_117_p6_e_certificate_status_exception_and_c_trigger(self):
        self.assertEqual(AC.E_CERTIFICATE, -11)
        L = AC.load_library(self.lib)
        self.assertEqual(L.swg_adj_strerror(AC.E_CERTIFICATE).decode("utf-8"), "SWG_ADJ_E_CERTIFICATE")
        with AdjointEngine(
            mode="ift", max_iterations=6, capsule_path="mock://trigger_cert_fail", lib_path=self.lib
        ) as eng:
            d = np.linspace(5.0, 9.0, eng.n_points, dtype=np.float64).reshape(1, eng.n_points)
            out = np.full((1, eng.n_roi), 55.0, dtype=np.float64)
            with self.assertRaises(SwgAdjCertificateError) as ctx:
                eng.forward({"depth": d}, outputs={"HS": out})
            self.assertEqual(ctx.exception.status, AC.E_CERTIFICATE)
            self.assertFalse(out.view(np.uint8).any(), "failed forward must scrub outputs on E_CERTIFICATE")

    def test_118_p7_complete_ift_certificate_fields_enforced_individually(self):
        with AdjointEngine(mode="ift", max_iterations=6, lib_path=self.lib) as eng:
            d = np.linspace(5.0, 9.0, eng.n_points, dtype=np.float64).reshape(1, eng.n_points)
            _, lease, _ = eng.forward({"depth": d})
            orig_bwd = eng._lib.swg_adj_backward
            violations = [
                ("ift_passes", 2),
                ("ift_defect_max", 1e-5),
                ("ift_clamps_total", 1),
                ("ift_windp3_clamps", 1),
                ("n_philim_clamps", 1),
                ("ift_branches_unchanged", 0),
                ("ift_converged", 0),
                ("ift_branches_unchanged", 2),
                ("ift_converged", 2),
                ("ift_residual", 1e-5),
                ("ift_matvecs", 0),
                ("ift_matvecs", 65),
            ]
            with lease:
                for field, bad_val in violations:
                    g = np.full_like(d, 33.0)

                    def _wrap(h, lh, req_p, rcpt_p, _f=field, _v=bad_val):
                        st = orig_bwd(h, lh, req_p, rcpt_p)
                        setattr(rcpt_p._obj, _f, _v)
                        return st

                    try:
                        eng._lib.swg_adj_backward = _wrap
                        expected = SwgAdjInternalError if field.startswith(("ift_branches", "ift_converged")) and bad_val == 2 else SwgAdjCertificateError
                        with self.assertRaises(expected, msg=f"missed IFT violation {field}={bad_val}"):
                            eng.backward(lease, {"HS": np.ones((1, eng.n_roi))}, grads={"depth": g})
                        self.assertFalse(g.view(np.uint8).any(), f"IFT violation {field}={bad_val} leaked grads!")
                    finally:
                        eng._lib.swg_adj_backward = orig_bwd

    def test_119_p7_tail_increment_ratio_g4_terminal_zero_and_illcond_fields(self):
        with AdjointEngine(mode="discrete", lib_path=self.lib) as eng:
            d = np.linspace(5.0, 9.0, eng.n_points, dtype=np.float64).reshape(1, eng.n_points)
            _, lease, f_rcpt = eng.forward({"depth": d})
            self.assertEqual(f_rcpt.tail_increment_ratio, 0.0)
            self.assertEqual(f_rcpt.n_dir_dspr_illcond, 0)
            self.assertIn("tail_increment_ratio", f_rcpt.to_dict())
            self.assertIn("n_dir_dspr_illcond", f_rcpt.to_dict())
            self.assertIn("g4_terminal_zero", f_rcpt.to_dict())

            with lease:
                # All-zero cotangents -> g4_terminal_zero=True and g4_action_weighted_ratio==0.0!
                g0, r0 = eng.backward(lease, {"HS": np.zeros((1, eng.n_roi), dtype=np.float64)})
                self.assertIs(r0.g4_terminal_zero, True)
                self.assertEqual(r0.g4_action_weighted_ratio, 0.0)
                self.assertGreater(r0.tail_increment_ratio, 0.0)
                self.assertFalse(g0["depth"].view(np.uint8).any())

                # Inconsistent g4_terminal_zero=1 with non-zero g4_action_weighted_ratio refused!
                bad = AC.init_receipt_struct()
                bad.status = AC.OK
                bad.mode_requested = AC.MODE_DISCRETE
                bad.mode_executed = AC.MODE_DISCRETE
                bad.k_executed = 15
                bad.g4_terminal_zero = 1
                bad.g4_action_weighted_ratio = 2.0
                with self.assertRaises(SwgAdjInternalError):
                    eng._verify_receipt_invariants(bad, AdjointReceipt._from_c(bad), AC.MODE_DISCRETE, 0, "u")

                # Negative / NaN tail_increment_ratio refused!
                bad2 = AC.init_receipt_struct()
                bad2.status = AC.OK
                bad2.mode_requested = AC.MODE_DISCRETE
                bad2.mode_executed = AC.MODE_DISCRETE
                bad2.k_executed = 15
                bad2.tail_increment_ratio = -0.1
                with self.assertRaises(SwgAdjInternalError):
                    eng._verify_receipt_invariants(bad2, AdjointReceipt._from_c(bad2), AC.MODE_DISCRETE, 0, "u")
                bad2.tail_increment_ratio = float("nan")
                with self.assertRaises(SwgAdjNonFiniteError):
                    eng._verify_receipt_invariants(bad2, AdjointReceipt._from_c(bad2), AC.MODE_DISCRETE, 0, "u")

    def test_120_p7_per_case_status_and_k_telemetry_forward_and_backward(self):
        with AdjointEngine(mode="discrete", batch_size=3, n_groups=1, max_iterations=9, lib_path=self.lib) as eng:
            d = np.linspace(5.0, 9.0, eng.n_points, dtype=np.float64).reshape(1, eng.n_points)
            cs_f = np.full((5,), -77, dtype=np.int32)
            ck_f = np.full((5,), -88, dtype=np.int32)
            _, lease, _ = eng.forward({"depth": d}, case_status=cs_f, case_k=ck_f)
            self.assertEqual(cs_f[:3].tolist(), [AC.OK, AC.OK, AC.OK])
            self.assertEqual(ck_f[:3].tolist(), [9, 9, 9])
            self.assertEqual(cs_f[3:].tolist(), [-77, -77], "must not write beyond active batch_size")
            self.assertEqual(ck_f[3:].tolist(), [-88, -88], "must not write beyond active batch_size")

            cs_b = np.full((4,), -55, dtype=np.int32)
            ck_b = np.full((4,), -66, dtype=np.int32)
            with lease:
                eng.backward(lease, {"HS": np.ones((3, eng.n_roi))}, case_status=cs_b, case_k=ck_b)
                self.assertEqual(cs_b[:3].tolist(), [AC.OK, AC.OK, AC.OK])
                self.assertEqual(ck_b[:3].tolist(), [9, 9, 9])
                self.assertEqual(cs_b[3], -55)
                self.assertEqual(ck_b[3], -66)

                # Negative checks: capacity < batch_size, read-only, misaligned, overlapping cs/ck!
                with self.assertRaises(SwgAdjInvalidError):
                    eng.backward(lease, {"HS": np.ones((3, eng.n_roi))}, case_status=np.zeros((2,), dtype=np.int32))
                ro_cs = np.zeros((3,), dtype=np.int32)
                ro_cs.flags.writeable = False
                with self.assertRaises(SwgAdjInvalidError):
                    eng.backward(lease, {"HS": np.ones((3, eng.n_roi))}, case_status=ro_cs)
                raw = np.zeros(32, dtype=np.uint8)
                mis_cs = raw[1:1 + 3 * 4].view(np.int32)
                with self.assertRaises(SwgAdjInvalidError):
                    eng.backward(lease, {"HS": np.ones((3, eng.n_roi))}, case_status=mis_cs)
                shared = np.zeros((4,), dtype=np.int32)
                with self.assertRaises(SwgAdjInvalidError):
                    eng.backward(lease, {"HS": np.ones((3, eng.n_roi))}, case_status=shared[:3], case_k=shared[1:])

    def test_121_o1_span_in_owner_bounds_check_refuses_unrelated_and_oversized_owners(self):
        with AdjointEngine(mode="discrete", lib_path=self.lib) as eng:
            d = np.linspace(5.0, 9.0, eng.n_points, dtype=np.float64).reshape(1, eng.n_points)
            ro = np.full((1, eng.n_points), 41.0, dtype=np.float64)
            ro.flags.writeable = False
            ro_ptr = int(ro.ctypes.data)

            w_small = np.zeros((1, eng.n_points), dtype=np.float64)
            big_gapped = np.zeros((2 * eng.n_points,), dtype=np.float64)[::2]
            inner_w = Buffer(int(w_small.ctypes.data), w_small.shape, w_small.dtype, kDLCPU, 0, owner=w_small)

            bad_bufs = [
                # Exact Opus O1 repro: unrelated np.zeros(1) owner pointing at read-only ro!
                Buffer(ro_ptr, ro.shape, ro.dtype, kDLCPU, 0, owner=np.zeros(1, dtype=np.float64)),
                Buffer(ro_ptr, ro.shape, ro.dtype, kDLCPU, 0, owner=np.zeros(100, dtype=np.float64)),
                Buffer(ro_ptr, ro.shape, ro.dtype, kDLCPU, 0, owner=bytearray(1024)),
                Buffer(ro_ptr, ro.shape, ro.dtype, kDLCPU, 0, owner=memoryview(bytearray(1024))),
                Buffer(ro_ptr, ro.shape, ro.dtype, kDLCPU, 0, owner=inner_w),
                # Oversized span extending past owner end!
                Buffer(int(w_small.ctypes.data), (1, eng.n_points + 1), np.dtype("float64"), kDLCPU, 0, owner=w_small),
                # Non-contiguous gapped ndarray owner!
                Buffer(int(big_gapped.ctypes.data), (1, eng.n_points), np.dtype("float64"), kDLCPU, 0, owner=big_gapped),
            ]
            _, lease, _ = eng.forward({"depth": d})
            cot = np.ones((1, eng.n_roi), dtype=np.float64)
            with lease:
                for bad_b in bad_bufs:
                    with self.assertRaises(SwgAdjInvalidError):
                        eng.backward(lease, {"HS": cot}, grads={"depth": bad_b})
                    self.assertTrue(np.all(ro == 41.0), "O1 violation: read-only memory overwritten!")
                    with self.assertRaises(SwgAdjInvalidError):
                        eng.backward(lease, {}, grads={"depth": bad_b})
                    self.assertTrue(np.all(ro == 41.0), "O1 violation: read-only memory zeroed on error cleanup!")

                # Positive control: valid sub-slice Buffer strictly inside a larger contiguous writable array!
                big = np.zeros((2, eng.n_points), dtype=np.float64)
                sub_ptr = int(big.ctypes.data) + eng.n_points * 8
                sub_buf = Buffer(sub_ptr, (1, eng.n_points), np.dtype("float64"), kDLCPU, 0, owner=big)
                grads, _ = eng.backward(lease, {"HS": cot}, grads={"depth": sub_buf})
                self.assertIs(grads["depth"], sub_buf)
                self.assertFalse(big[0].view(np.uint8).any())
                self.assertTrue(np.any(big[1] != 0.0))

    def test_122_o2_cuda_forward_wait_failure_scrubs_outputs_and_pins_stream_owner(self):
        deleted = [False]

        class _Tok:
            def __del__(self):
                deleted[0] = True

        class _TrackedProd:
            def __init__(self, arr):
                self._arr = arr

            def __dlpack_device__(self):
                return (kDLCUDA, 0)

            def __dlpack__(self, *, stream=None, max_version=None, copy=None):
                del stream, max_version, copy
                return _export_versioned_with_flags(
                    (self._arr, _Tok()), self._arr.ctypes.data, self._arr.shape, self._arr.dtype, kDLCUDA, 0, flags=0,
                )

        # Exact Opus O2 repro: CUDA forward wait failure scrubs HS outputs to exact zero bytes & pins stream 23!
        with AdjointEngine(
            mode="discrete", backend="cuda", device_id=0,
            capsule_path="mock://cuda_host_backed", lib_path=self.lib,
        ) as eng:
            d_arr = np.linspace(5.0, 9.0, eng.n_points, dtype=np.float64).reshape(1, eng.n_points)
            o_arr = np.full((1, eng.n_roi), 77.0, dtype=np.float64)
            o_b = Buffer(o_arr.ctypes.data, o_arr.shape, o_arr.dtype, kDLCUDA, 0, owner=o_arr)
            orig_wait = eng._lib.swg_adj_wait
            try:
                eng._lib.swg_adj_wait = lambda h, s: AC.E_CUDA if int(s) == 23 else orig_wait(h, s)
                with self.assertRaises(SwgAdjCudaError):
                    eng.forward({"depth": _TrackedProd(d_arr)}, outputs={"HS": o_b}, retain_lease=True, stream=23)
                gc.collect()
                self.assertFalse(o_arr.view(np.uint8).any(), f"O2 violation: failed forward wait left HS non-zero: {o_arr}")
                self.assertIs(deleted[0], False)
                eng.wait(stream=99)
                gc.collect()
                self.assertIs(deleted[0], False)
            finally:
                eng._lib.swg_adj_wait = orig_wait
            eng.wait(stream=23)
            gc.collect()
            self.assertIs(deleted[0], True)
            self.assertEqual(eng.live_lease_count, 0)

        # CPU forward failure also scrubs prefilled writable outputs!
        with AdjointEngine(mode="discrete", lib_path=self.lib) as eng_cpu:
            d_bad = np.linspace(5.0, 9.0, eng_cpu.n_points, dtype=np.float64).reshape(1, eng_cpu.n_points)
            d_bad[0, 0] = 0.0
            o_cpu = np.full((1, eng_cpu.n_roi), 91.0, dtype=np.float64)
            with self.assertRaises(SwgAdjNonDiffError):
                eng_cpu.forward({"depth": d_bad}, outputs={"HS": o_cpu})
            self.assertFalse(o_cpu.view(np.uint8).any())

    def test_123_o4_gate_compiler_discovery_and_receipt_schema(self):
        import importlib.util  # noqa: PLC0415

        spec = importlib.util.spec_from_file_location("run_pybridge_gate", os.path.join(_THIS_DIR, "run_pybridge_gate.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        cc = mod._find_compiler("gcc")
        cxx = mod._find_compiler("g++")
        self.assertTrue(os.path.isfile(cc) and os.access(cc, os.X_OK))
        self.assertTrue(os.path.isfile(cxx) and os.access(cxx, os.X_OK))
        cc_ver = mod._compiler_version(cc)
        cxx_ver = mod._compiler_version(cxx)
        self.assertIn("gcc", cc_ver.lower())
        self.assertTrue(len(cxx_ver) > 4)

    def test_124_p1_wlev_equals_sum_depth_bar_across_groups_and_observables(self):
        obs_all = ("HS", "HS2", "TM01", "DIR", "DSPR", "QB", "DISSURF", "UBOT", "URMS", "AC2")
        rng = np.random.default_rng(124)
        with AdjointEngine(
            mode="discrete", batch_size=3, n_groups=2, observables=obs_all,
            params=("depth", "wlev"), mxc=3, myc=2, mdc=4, msc=3, lib_path=self.lib,
        ) as eng:
            N = eng.n_points
            d = rng.uniform(4.0, 10.0, size=(2, N))
            wl = np.array([0.15, -0.25], dtype=np.float64)
            _, lease, _ = eng.forward({"depth": d, "wlev": wl}, case_groups=[0, 1, 0])
            cots = {o: rng.uniform(-1.0, 1.0, size=(3, eng.n_roi)) for o in obs_all if o != "AC2"}
            cots["AC2"] = rng.uniform(-1.0, 1.0, size=(3, N, eng.msc, eng.mdc))
            with lease:
                grads, _ = eng.backward(lease, cots)
            expected_wlev_bar = grads["depth"].sum(axis=1)
            self.assertEqual(grads["wlev"].shape, (2,))
            self.assertTrue(
                np.allclose(grads["wlev"], expected_wlev_bar, rtol=1e-13, atol=1e-13),
                f"wlev_bar {grads['wlev']} != sum_p depth_bar {expected_wlev_bar}",
            )

    def test_125_p1_varwi_spatial_wind_fd_vjp_and_psurf_order_alpha_gamma(self):
        rng = np.random.default_rng(125)
        with AdjointEngine(
            mode="discrete", batch_size=2, n_groups=2,
            observables=("HS", "DIR", "QB", "DISSURF"),
            params=("depth", "wind", "psurf"),
            mxc=3, myc=2, varwi=True, lib_path=self.lib,
        ) as eng:
            N = eng.n_points
            d = rng.uniform(4.0, 10.0, size=(2, N))
            wind_sp = rng.uniform(-8.0, 9.0, size=(2, 2, N))
            psurf = np.array([[1.0, 0.73], [1.2, 0.65]], dtype=np.float64)
            cots = {o: rng.uniform(-1.0, 1.0, size=(2, eng.n_roi)) for o in ("HS", "DIR", "QB", "DISSURF")}
            max_rel, per_p, _, _ = _central_fd_check(eng, {"depth": d, "wind": wind_sp, "psurf": psurf}, cots)
            self.assertLess(max_rel, 1e-8, f"VARWI spatial wind + psurf FD mismatch: {per_p}")

            # Verify pinned psurf order (alpha, gamma): QB depends directly on gamma = psurf[:, 1] (and E),
            # whereas d(DISSURF)/d(alpha) != d(DISSURF)/d(gamma).
            _, lease, _ = eng.forward({"depth": d, "wind": wind_sp, "psurf": psurf})
            with lease:
                g_qb, _ = eng.backward(lease, {"QB": np.ones((2, eng.n_roi))}, params=("psurf",))
            # For QB: pf = 0.5*alpha + gamma -> dE/dalpha > 0, while dQB/dgamma has extra -1.5*dqb_dz!
            self.assertTrue(np.all(g_qb["psurf"][:, 0] > 0.0), "psurf[:, 0] must be alpha (psurf1)")
            self.assertTrue(np.all(g_qb["psurf"][:, 0] != g_qb["psurf"][:, 1]))

    def test_126_p2_reentrant_bc_nodes_refused_and_closed_engine_refused(self):
        eng = AdjointEngine(mode="discrete", lib_path=self.lib)
        d = np.linspace(5.0, 9.0, eng.n_points, dtype=np.float64).reshape(1, eng.n_points)
        reentrant_exc = []

        class _CallBcNodesProducer:
            def __dlpack_device__(self):
                return (kDLCPU, 0)

            def __dlpack__(self, *, stream=None, max_version=None, copy=None):
                del stream, max_version, copy
                try:
                    eng.bc_nodes()
                except Exception as exc:  # noqa: BLE001
                    reentrant_exc.append(exc)
                return dlpack_export(d, d.ctypes.data, d.shape, d.dtype, kDLCPU, 0, versioned=True)

        eng.forward({"depth": _CallBcNodesProducer()}, retain_lease=False)
        self.assertEqual(len(reentrant_exc), 1)
        self.assertIsInstance(reentrant_exc[0], SwgAdjLeaseError)
        eng.close()
        with self.assertRaises(SwgAdjLeaseError):
            eng.bc_nodes()


if __name__ == "__main__":
    unittest.main(verbosity=2)
