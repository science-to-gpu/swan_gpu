"""Lazy-imported PyTorch autograd adapter for libswg_adjoint.so (ADR-0009 §2.6 & §5).

FRAMEWORK_VERIFIED = False: this module has been verified against strict contract and stub-mock tests on a host
without PyTorch installed. Real PyTorch execution and CUDA stream interop remain unverified until run in a
PyTorch-equipped environment (per ADR-0009 §2.6: advertise framework adapters only after real framework runs).

Invariants:
  - Zero top-level `import torch`: importing this module succeeds without PyTorch; invoking adapter entry points
    raises a clean ImportError when `torch` is absent.
  - Explicit `mode` is required on every call ("discrete", "dia_implicit", or "ift"); NO auto/fallback mode.
  - Normalized, duplicate-free parameter and observable names; zero-copy DLPack / contiguous host handoff with
    canonical stream resolution (matching dlpack.py & adjoint.py).
  - Fail-closed lease protection across ALL post-forward and backward operations (including receipt_sink writes)
    with zero partial gradients returned on error.
"""
import numpy as np

from . import _adj_capi as AC
from .adjoint import (
    AdjointEngine,
    SwgAdjInvalidError,
    SwgAdjLeaseError,
    SwgAdjNonDiffError,
    SwgAdjUnsupportedError,
)
from .dlpack import Buffer

FRAMEWORK_VERIFIED = False

__all__ = [
    "FRAMEWORK_VERIFIED",
    "build_autograd_function",
    "swg_adjoint_apply",
]

_FUNC_CACHE = {}


def _require_torch(torch_mod=None):
    if torch_mod is not None:
        return torch_mod
    try:
        import torch  # noqa: PLC0415
    except ImportError as exc:
        raise ImportError(
            "swg_batch.torch_op requires PyTorch (`torch` is not installed); "
            "use swg_batch.adjoint.AdjointEngine directly for zero-dependency NumPy/DLPack usage"
        ) from exc
    return torch


def _check_not_tracing_torch(torch_mod):
    jit = getattr(torch_mod, "jit", None)
    if jit is not None:
        is_tracing = getattr(jit, "is_tracing", None)
        if callable(is_tracing) and is_tracing():
            raise SwgAdjUnsupportedError(
                AC.E_UNSUPPORTED,
                "swg_batch.torch_op does not support torch.jit tracing; run in eager PyTorch mode",
            )
        is_scripting = getattr(jit, "is_scripting", None)
        if callable(is_scripting) and is_scripting():
            raise SwgAdjUnsupportedError(
                AC.E_UNSUPPORTED,
                "swg_batch.torch_op does not support torch.jit scripting; run in eager PyTorch mode",
            )


def _tensor_is_cuda(t):
    dev = getattr(t, "device", None)
    if dev is None:
        return bool(getattr(t, "is_cuda", False))
    dtype_str = getattr(dev, "type", str(dev))
    return str(dtype_str).startswith("cuda")


def _tensor_device_index(t):
    dev = getattr(t, "device", None)
    idx = getattr(dev, "index", None)
    return 0 if idx is None else int(idx)


def _tensor_numpy_dtype(t, torch_mod):
    dt = getattr(t, "dtype", None)
    if dt is getattr(torch_mod, "float32", None) or str(dt) in ("torch.float32", "float32"):
        return np.dtype("float32")
    if dt is getattr(torch_mod, "float64", None) or str(dt) in ("torch.float64", "float64"):
        return np.dtype("float64")
    raise SwgAdjInvalidError(AC.E_INVALID, f"torch_op requires float32 or float64 tensor, got dtype={dt!r}")


def _torch_dtype_from_numpy(np_dt, torch_mod):
    dt = np.dtype(np_dt)
    if dt == np.dtype("float32"):
        return torch_mod.float32
    if dt == np.dtype("float64"):
        return torch_mod.float64
    raise SwgAdjInvalidError(AC.E_INVALID, f"unsupported dtype {dt}")


def _current_cuda_stream(torch_mod, device_id, explicit_stream):
    if explicit_stream is not None:
        return explicit_stream
    cuda = getattr(torch_mod, "cuda", None)
    if cuda is None or not hasattr(cuda, "current_stream"):
        return None
    cur = cuda.current_stream(device_id)
    handle = None
    for attr in ("handle", "cuda_stream", "ptr"):
        if hasattr(cur, attr):
            handle = getattr(cur, attr)
            break
    if handle is None or int(handle) == 0:
        return None
    return int(handle)


def _tensor_to_bridge_input(t, name, *, engine):
    is_cuda = _tensor_is_cuda(t)
    if engine.backend == "cuda":
        if not is_cuda:
            raise SwgAdjInvalidError(AC.E_INVALID, f"{name}: CUDA AdjointEngine requires CUDA tensor")
        if _tensor_device_index(t) != engine._device_id:
            raise SwgAdjInvalidError(
                AC.E_INVALID,
                f"{name}: tensor on cuda:{_tensor_device_index(t)} != engine cuda:{engine._device_id}",
            )
    else:
        if is_cuda:
            raise SwgAdjInvalidError(AC.E_INVALID, f"{name}: CPU AdjointEngine refused CUDA tensor")

    is_contig = getattr(t, "is_contiguous", None)
    if callable(is_contig) and not is_contig():
        raise SwgAdjInvalidError(AC.E_INVALID, f"{name}: tensor must be contiguous (zero-copy required)")

    det = t.detach() if hasattr(t, "detach") else t
    if engine.backend == "cuda":
        if hasattr(det, "__dlpack__"):
            return det
        raise SwgAdjInvalidError(AC.E_INVALID, f"{name}: CUDA tensor does not implement __dlpack__")

    if hasattr(det, "__dlpack__"):
        return det
    if hasattr(det, "numpy"):
        arr = det.numpy()
        if not arr.flags.c_contiguous:
            raise SwgAdjInvalidError(AC.E_INVALID, f"{name}: host tensor numpy view is not C-contiguous")
        return arr
    raise SwgAdjInvalidError(AC.E_INVALID, f"{name}: tensor supports neither __dlpack__ nor .numpy()")


def _numpy_or_buf_to_torch(obj, torch_mod):
    if isinstance(obj, Buffer):
        if hasattr(torch_mod, "from_dlpack"):
            return torch_mod.from_dlpack(obj)
        dl = getattr(getattr(torch_mod, "utils", None), "dlpack", None)
        if dl is not None and hasattr(dl, "from_dlpack"):
            return dl.from_dlpack(obj.__dlpack__())
        arr = obj.numpy()
        return torch_mod.from_numpy(arr)
    if isinstance(obj, np.ndarray):
        if hasattr(torch_mod, "from_numpy"):
            return torch_mod.from_numpy(obj)
        if hasattr(torch_mod, "from_dlpack"):
            return torch_mod.from_dlpack(obj)
    raise SwgAdjInvalidError(AC.E_INVALID, f"cannot wrap {type(obj).__name__} as torch tensor")


def _normalize_param_names(param_names):
    if not isinstance(param_names, (list, tuple)) or not param_names:
        raise SwgAdjInvalidError(AC.E_INVALID, "param_names must be a non-empty sequence of strings")
    norm = []
    seen = set()
    for raw in param_names:
        if type(raw) is not str:
            raise SwgAdjInvalidError(AC.E_INVALID, f"param name must be str, got {type(raw).__name__}")
        key = raw.lower()
        if key not in AC.PARAM_BITS:
            raise SwgAdjUnsupportedError(AC.E_UNSUPPORTED, f"unknown parameter {raw!r}")
        if key in seen:
            raise SwgAdjInvalidError(AC.E_INVALID, f"duplicate normalized parameter {key!r}")
        seen.add(key)
        norm.append(key)
    return tuple(norm)


def _normalize_obs_names(obs_names):
    if not isinstance(obs_names, (list, tuple)) or not obs_names:
        raise SwgAdjInvalidError(AC.E_INVALID, "observables must be a non-empty sequence of strings")
    norm = []
    seen = set()
    mask = 0
    for raw in obs_names:
        if type(raw) is not str:
            raise SwgAdjInvalidError(AC.E_INVALID, f"observable name must be str, got {type(raw).__name__}")
        key = raw.upper()
        if key not in AC.OBS_BITS:
            raise SwgAdjUnsupportedError(AC.E_UNSUPPORTED, f"unknown observable {raw!r}")
        if key in seen:
            raise SwgAdjInvalidError(AC.E_INVALID, f"duplicate normalized observable {key!r}")
        seen.add(key)
        mask |= AC.OBS_BITS[key]
        norm.append(key)
    if (mask & AC.OBS_ARGMAX_MASK) != 0:
        raise SwgAdjNonDiffError(
            AC.E_NONDIFF,
            "torch_op refused non-differentiable argmax observable (RTP/PDIR/TPS)",
        )
    return tuple(norm)


class _LeaseBox:
    """Holds an AdjointLease on autograd ctx and releases it if never consumed by backward()."""

    def __init__(self, engine, lease):
        self.engine = engine
        self.lease = lease

    def release_if_live(self):
        lease = self.lease
        self.lease = None
        if lease is not None and not lease.released and not self.engine.closed:
            try:
                self.engine.release(lease)
            except Exception:  # noqa: BLE001
                pass

    def __del__(self):
        self.release_if_live()


def build_autograd_function(torch_mod=None):
    """Return the SwgAdjointFunction(torch.autograd.Function) class for `torch_mod` (lazy-imported)."""
    torch = _require_torch(torch_mod)
    key = id(torch)
    cached = _FUNC_CACHE.get(key)
    if cached is not None:
        return cached

    base = torch.autograd.Function

    class SwgAdjointFunction(base):
        @staticmethod
        def forward(ctx, engine, mode, param_names, obs_names, batch_size, n_groups,
                    case_groups, stream, receipt_sink, *param_tensors):
            _check_not_tracing_torch(torch)
            if not isinstance(engine, AdjointEngine):
                raise SwgAdjInvalidError(AC.E_INVALID, "engine must be an AdjointEngine instance")
            if type(mode) is not str or mode not in AC.MODES:
                raise SwgAdjUnsupportedError(
                    AC.E_UNSUPPORTED,
                    f"torch_op requires explicit mode in {sorted(AC.MODES)}, got {mode!r} (no auto mode)",
                )
            norm_pnames = _normalize_param_names(param_names)
            if len(norm_pnames) != len(param_tensors):
                raise SwgAdjInvalidError(AC.E_INVALID, "param_names and param_tensors must have equal length")
            norm_obs_names = _normalize_obs_names(obs_names)

            needs = getattr(ctx, "needs_input_grad", None)
            n_prefix = 9
            retain_lease = True
            if needs is not None and len(needs) == n_prefix + len(param_tensors):
                retain_lease = any(needs[n_prefix:])

            eff_stream = (
                _current_cuda_stream(torch, engine._device_id, stream)
                if engine.backend == "cuda"
                else stream
            )
            param_dict = {}
            param_meta = {}
            inferred_np_dt = None
            for pname, pt in zip(norm_pnames, param_tensors):
                np_dt = _tensor_numpy_dtype(pt, torch)
                if inferred_np_dt is None:
                    inferred_np_dt = np_dt
                param_dict[pname] = _tensor_to_bridge_input(pt, f"params[{pname!r}]", engine=engine)
                param_meta[pname] = (tuple(int(s) for s in pt.shape), np_dt, getattr(pt, "device", None))

            b_act = engine.batch_size if batch_size is None else batch_size
            out_buffers = None
            cuda_out_tensors = None
            if engine.backend == "cuda":
                cuda_out_tensors = {}
                out_buffers = {}
                t_dt = _torch_dtype_from_numpy(inferred_np_dt, torch)
                t_dev = getattr(param_tensors[0], "device", None)
                for oname in norm_obs_names:
                    shape = engine._default_output_shape(oname, b_act)
                    ot = torch.empty(shape, dtype=t_dt, device=t_dev)
                    cuda_out_tensors[oname] = ot
                    out_buffers[oname] = ot

            outputs, lease, fwd_rcpt = engine.forward(
                param_dict,
                outputs=out_buffers,
                observables=norm_obs_names,
                mode=mode,
                batch_size=batch_size,
                n_groups=n_groups,
                case_groups=case_groups,
                retain_lease=retain_lease,
                stream=eff_stream,
                output_dtype=inferred_np_dt,
            )

            # Protect ALL post-forward operations (including receipt_sink writes & output wrapping).
            try:
                if receipt_sink is not None:
                    receipt_sink["forward"] = fwd_rcpt
                if cuda_out_tensors is not None:
                    result = tuple(cuda_out_tensors[oname] for oname in norm_obs_names)
                else:
                    result = tuple(_numpy_or_buf_to_torch(outputs[oname], torch) for oname in norm_obs_names)
                ctx._swg_engine = engine
                ctx._swg_mode = mode
                ctx._swg_param_names = norm_pnames
                ctx._swg_param_meta = param_meta
                ctx._swg_obs_names = norm_obs_names
                ctx._swg_stream = stream
                ctx._swg_receipt_sink = receipt_sink
                ctx._swg_lease_box = _LeaseBox(engine, lease)
            except Exception:
                if lease is not None and not lease.released and not engine.closed:
                    try:
                        engine.release(lease)
                    except Exception:  # noqa: BLE001
                        pass
                raise
            return result

        @staticmethod
        def backward(ctx, *grad_outputs):
            _check_not_tracing_torch(torch)
            engine = ctx._swg_engine
            box = ctx._swg_lease_box
            lease = box.lease
            if lease is None or lease.released:
                raise SwgAdjLeaseError(AC.E_LEASE, "torch_op backward: AdjointLease already consumed or released")

            n_prefix = 9
            param_names = ctx._swg_param_names
            needs = getattr(ctx, "needs_input_grad", None)
            if needs is not None and len(needs) == n_prefix + len(param_names):
                want_params = [pname for pname, req in zip(param_names, needs[n_prefix:]) if req]
            else:
                want_params = list(param_names)

            cot_dict = {}
            cuda_grad_tensors = None
            grad_buffers = None
            try:
                eff_stream = (
                    _current_cuda_stream(torch, engine._device_id, ctx._swg_stream)
                    if engine.backend == "cuda"
                    else ctx._swg_stream
                )
                for oname, gout in zip(ctx._swg_obs_names, grad_outputs):
                    if gout is None:
                        continue
                    _tensor_numpy_dtype(gout, torch)
                    cot_dict[oname] = _tensor_to_bridge_input(gout, f"cotangents[{oname!r}]", engine=engine)

                if not want_params or not cot_dict:
                    box.release_if_live()
                    return (None,) * (n_prefix + len(param_names))

                if engine.backend == "cuda":
                    cuda_grad_tensors = {}
                    grad_buffers = {}
                    for pname in want_params:
                        shape, np_dt, dev = ctx._swg_param_meta[pname]
                        gt = torch.zeros(shape, dtype=_torch_dtype_from_numpy(np_dt, torch), device=dev)
                        cuda_grad_tensors[pname] = gt
                        grad_buffers[pname] = gt

                grads, bwd_rcpt = engine.backward(
                    lease,
                    cot_dict,
                    params=want_params,
                    grads=grad_buffers,
                    mode=ctx._swg_mode,
                    release_lease=True,
                    stream=eff_stream,
                )
                if ctx._swg_receipt_sink is not None:
                    ctx._swg_receipt_sink["backward"] = bwd_rcpt

                grad_by_name = {}
                for pname in want_params:
                    if cuda_grad_tensors is not None:
                        grad_by_name[pname] = cuda_grad_tensors[pname]
                    else:
                        grad_by_name[pname] = _numpy_or_buf_to_torch(grads[pname], torch)
            except Exception:
                if cuda_grad_tensors is not None:
                    for gt in cuda_grad_tensors.values():
                        if hasattr(gt, "zero_"):
                            gt.zero_()
                box.release_if_live()
                raise
            finally:
                box.lease = None

            return (None,) * n_prefix + tuple(grad_by_name.get(pname) for pname in param_names)

    SwgAdjointFunction.__name__ = "SwgAdjointFunction"
    _FUNC_CACHE[key] = SwgAdjointFunction
    return SwgAdjointFunction


def swg_adjoint_apply(engine, params, *, mode, observables=None, batch_size=None, n_groups=None,
                      case_groups=None, stream=None, receipt_sink=None, torch_mod=None):
    """Apply AdjointEngine through PyTorch autograd; returns dict {obs_name: torch.Tensor}.

    `mode` is mandatory ("discrete", "dia_implicit", or "ift") — never defaults silently.
    """
    torch = _require_torch(torch_mod)
    _check_not_tracing_torch(torch)
    if not isinstance(engine, AdjointEngine):
        raise SwgAdjInvalidError(AC.E_INVALID, "engine must be an AdjointEngine instance")
    if type(mode) is not str or mode not in AC.MODES:
        raise SwgAdjUnsupportedError(
            AC.E_UNSUPPORTED,
            f"swg_adjoint_apply requires explicit mode in {sorted(AC.MODES)}, got {mode!r} (no auto mode)",
        )
    if not isinstance(params, dict) or not params:
        raise SwgAdjInvalidError(AC.E_INVALID, "params must be a non-empty dict {param_name: torch.Tensor}")

    obs_names = tuple(engine._obs_names) if observables is None else _normalize_obs_names(observables)
    norm_params = {}
    param_names = []
    for raw_k, val in params.items():
        if type(raw_k) is not str:
            raise SwgAdjInvalidError(AC.E_INVALID, f"param key must be str, got {type(raw_k).__name__}")
        key = raw_k.lower()
        if key not in AC.PARAM_BITS:
            raise SwgAdjUnsupportedError(AC.E_UNSUPPORTED, f"unknown parameter {raw_k!r}")
        if key in norm_params:
            raise SwgAdjInvalidError(AC.E_INVALID, f"duplicate normalized parameter key {key!r}")
        norm_params[key] = val
        param_names.append(key)
    param_names = tuple(param_names)
    param_tensors = tuple(norm_params[k] for k in param_names)

    fn_cls = build_autograd_function(torch)
    out_tuple = fn_cls.apply(
        engine,
        mode,
        param_names,
        obs_names,
        batch_size,
        n_groups,
        case_groups,
        stream,
        receipt_sink,
        *param_tensors,
    )
    if len(obs_names) == 1 and not isinstance(out_tuple, tuple):
        out_tuple = (out_tuple,)
    return dict(zip(obs_names, out_tuple))
