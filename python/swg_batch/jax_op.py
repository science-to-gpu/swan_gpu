"""Lazy-imported JAX custom_vjp adapter for libswg_adjoint.so (ADR-0009 §2.6 & §5).

FRAMEWORK_VERIFIED = False: this module has been verified against strict contract and stub-mock tests on a host
without JAX in $SWG_ENV. Real JAX production verification remains pending until validated in a pinned JAX
environment (per ADR-0009 §2.6: advertise framework adapters only after real framework runs).

Invariants:
  - Zero top-level `import jax`: importing this module succeeds without JAX; invoking adapter entry points raises
    a clean ImportError when `jax` is absent.
  - Explicit `mode` is required ("discrete", "dia_implicit", or "ift"); NO auto/fallback mode.
  - Lossless portable array residuals: `custom_vjp` encodes the 62-bit positive lease_id into two 31-bit non-negative
    int32 limbs (`int32[2]`), which is 100% lossless regardless of JAX `jax_enable_x64` (`False` or `True`).
  - Rejects duplicate normalized parameter/observable names fail-closed; validates ownership BEFORE popping registry
    entries so foreign calls never evict another engine's lease.
  - Fail-closed rejection of `jax.jit` / abstract tracing and CUDA-without-FFI (`SwgAdjUnsupportedError`).
  - Protects ALL post-forward operations (including receipt_sink writes) so leases never leak on error.
"""
import threading

import numpy as np

from . import _adj_capi as AC
from .adjoint import (
    AdjointEngine,
    SwgAdjInternalError,
    SwgAdjInvalidError,
    SwgAdjLeaseError,
    SwgAdjNonDiffError,
    SwgAdjUnsupportedError,
)
from .dlpack import Buffer

FRAMEWORK_VERIFIED = False

__all__ = [
    "FRAMEWORK_VERIFIED",
    "make_jax_adjoint_fn",
    "pending_lease_count",
    "release_pending_leases",
]

_LIMB_BITS = 31
_LIMB_MASK = (1 << _LIMB_BITS) - 1
_MAX_LEASE_ID = (1 << (2 * _LIMB_BITS)) - 1

_REG_LOCK = threading.Lock()
_LEASE_REGISTRY = {}


def _encode_lease_token(lease_id, jnp_mod):
    """Encode positive lease_id into lossless int32[2] limbs safe under both JAX x64=False and x64=True."""
    if lease_id <= 0 or lease_id > _MAX_LEASE_ID:
        raise SwgAdjInternalError(AC.E_INTERNAL, f"lease_id {lease_id} exceeds portable token range")
    lo = int(lease_id & _LIMB_MASK)
    hi = int((lease_id >> _LIMB_BITS) & _LIMB_MASK)
    tok = jnp_mod.asarray([lo, hi], dtype=jnp_mod.int32)
    check = np.asarray(tok)
    if check.dtype != np.int32 or check.shape != (2,) or int(check[0]) != lo or int(check[1]) != hi:
        raise SwgAdjInternalError(
            AC.E_INTERNAL,
            f"JAX token encoding was not lossless (dtype={check.dtype}, shape={check.shape})",
        )
    return tok


def _decode_lease_token(residual_token):
    tok_raw = np.asarray(residual_token)
    if tok_raw.dtype != np.int32 or tok_raw.shape != (2,):
        raise SwgAdjLeaseError(
            AC.E_LEASE,
            f"corrupt JAX residual token (expected int32 shape (2,), got dtype={tok_raw.dtype} shape={tok_raw.shape})",
        )
    lo = int(tok_raw[0])
    hi = int(tok_raw[1])
    if lo < 0 or hi < 0:
        raise SwgAdjLeaseError(AC.E_LEASE, f"corrupt negative JAX residual token limbs ({lo}, {hi})")
    lid = lo | (hi << _LIMB_BITS)
    if lid <= 0:
        raise SwgAdjLeaseError(AC.E_LEASE, f"corrupt zero JAX residual lease_id={lid}")
    return lid


def _require_jax(jax_mod=None, jnp_mod=None):
    if jax_mod is not None:
        jnp = jnp_mod if jnp_mod is not None else getattr(jax_mod, "numpy", None)
        if jnp is None:
            raise ImportError("swg_batch.jax_op: provided jax module has no `.numpy` attribute")
        return jax_mod, jnp
    try:
        import jax  # noqa: PLC0415
        import jax.numpy as jnp  # noqa: PLC0415
    except ImportError as exc:
        raise ImportError(
            "swg_batch.jax_op requires JAX (`jax` is not installed); "
            "use swg_batch.adjoint.AdjointEngine directly for zero-dependency NumPy/DLPack usage"
        ) from exc
    return jax, jnp


def _is_jax_tracer(obj, jax_mod):
    core = getattr(jax_mod, "core", None)
    tracer_cls = getattr(core, "Tracer", None) if core is not None else None
    if tracer_cls is not None and isinstance(obj, tracer_cls):
        return True
    if getattr(obj, "_is_tracer", False):
        return True
    if hasattr(obj, "aval") and not isinstance(obj, (np.ndarray, Buffer)):
        if not hasattr(obj, "__dlpack__") and not hasattr(obj, "__array__"):
            return True
    return False


def _reject_tracing(objs, jax_mod, what):
    core = getattr(jax_mod, "core", None)
    is_tracing_fn = getattr(core, "is_tracing", None) if core is not None else None
    if callable(is_tracing_fn) and is_tracing_fn():
        raise SwgAdjUnsupportedError(
            AC.E_UNSUPPORTED,
            f"swg_batch.jax_op ({what}): jax.jit / abstract tracing is unsupported until XLA FFI lowering exists",
        )
    for idx, obj in enumerate(objs):
        if _is_jax_tracer(obj, jax_mod):
            raise SwgAdjUnsupportedError(
                AC.E_UNSUPPORTED,
                f"swg_batch.jax_op ({what}): received JAX Tracer at arg {idx}; "
                f"jax.jit / tracing is unsupported until XLA FFI lowering exists",
            )


def _jax_array_is_cuda(arr):
    dev = getattr(arr, "device", None)
    if callable(dev):
        try:
            dev = dev()
        except Exception:  # noqa: BLE001
            dev = None
    if dev is not None:
        plat = getattr(dev, "platform", None) or getattr(dev, "device_kind", None)
        if plat is not None and ("gpu" in str(plat).lower() or "cuda" in str(plat).lower()):
            return True
    if hasattr(arr, "__dlpack_device__"):
        dev_type, _ = arr.__dlpack_device__()
        return int(dev_type) == 2
    return False


def _jax_to_bridge_input(arr, name, *, engine):
    is_cuda = _jax_array_is_cuda(arr)
    if engine.backend == "cuda":
        if not is_cuda:
            raise SwgAdjInvalidError(AC.E_INVALID, f"{name}: CUDA AdjointEngine requires GPU JAX array")
        if hasattr(arr, "__dlpack__"):
            return arr
        raise SwgAdjInvalidError(AC.E_INVALID, f"{name}: GPU JAX array does not implement __dlpack__")

    if is_cuda:
        raise SwgAdjInvalidError(AC.E_INVALID, f"{name}: CPU AdjointEngine refused GPU JAX array")
    if hasattr(arr, "__dlpack__"):
        return arr
    np_arr = np.asarray(arr)
    if not np_arr.flags.c_contiguous:
        raise SwgAdjInvalidError(AC.E_INVALID, f"{name}: array is not C-contiguous (zero-copy required)")
    return np_arr


def _bridge_out_to_jax(obj, jax_mod, jnp_mod):
    if isinstance(obj, Buffer):
        dl = getattr(jax_mod, "dlpack", None)
        if dl is not None and hasattr(dl, "from_dlpack"):
            return dl.from_dlpack(obj)
        return jnp_mod.asarray(obj.numpy())
    if isinstance(obj, np.ndarray):
        return jnp_mod.asarray(obj)
    raise SwgAdjInvalidError(AC.E_INVALID, f"cannot wrap {type(obj).__name__} as JAX array")


def pending_lease_count(engine=None):
    """Return number of live JAX residual leases currently registered (optionally filtered to `engine`)."""
    with _REG_LOCK:
        if engine is None:
            return len(_LEASE_REGISTRY)
        return sum(1 for entry in _LEASE_REGISTRY.values() if entry[0] is engine)


def release_pending_leases(engine=None):
    """Release any unconsumed JAX residual leases (e.g. after a forward-only jax.vjp call that never invoked bwd)."""
    with _REG_LOCK:
        keys = [k for k, entry in _LEASE_REGISTRY.items() if engine is None or entry[0] is engine]
        entries = [_LEASE_REGISTRY.pop(k) for k in keys]
    released = 0
    for eng, lease in entries:
        if not lease.released and not eng.closed:
            eng.release(lease)
            released += 1
    return released


def _validate_jax_names(names, *, what, valid_bits, upper, plan_mask, check_argmax=False):
    if not isinstance(names, (list, tuple)) or not names:
        raise SwgAdjInvalidError(AC.E_INVALID, f"{what} must be a non-empty sequence of strings")
    out = []
    seen = set()
    mask = 0
    for raw in names:
        if type(raw) is not str:
            raise SwgAdjInvalidError(AC.E_INVALID, f"{what}: name must be str, got {type(raw).__name__}")
        key = raw.upper() if upper else raw.lower()
        if key not in valid_bits:
            raise SwgAdjUnsupportedError(AC.E_UNSUPPORTED, f"{what}: unknown name {raw!r}")
        if key in seen:
            raise SwgAdjInvalidError(AC.E_INVALID, f"{what}: duplicate normalized name {key!r}")
        seen.add(key)
        bit = valid_bits[key]
        mask |= bit
        out.append(key)
    if check_argmax and (mask & AC.OBS_ARGMAX_MASK) != 0:
        raise SwgAdjNonDiffError(
            AC.E_NONDIFF,
            "jax_op refused non-differentiable argmax observable (RTP/PDIR/TPS)",
        )
    if (mask & ~plan_mask) != 0:
        raise SwgAdjInvalidError(AC.E_INVALID, f"{what}: {tuple(out)} exceeds engine plan mask")
    return tuple(out)


def make_jax_adjoint_fn(engine, *, mode, param_names, observables=None, batch_size=None, n_groups=None,
                        case_groups=None, stream=None, receipt_sink=None, jax_mod=None, jnp_mod=None):
    """Build a `@jax.custom_vjp` callable `(p_0, ..., p_{n-1}) -> (obs_0, ..., obs_{m-1})` with array residuals.

    - `mode` is mandatory ("discrete", "dia_implicit", or "ift"); NO silent fallback.
    - Plain primal calls run with `retain_lease=False` (zero lease retained).
    - Differentiated calls (`jax.vjp`, `jax.value_and_grad`) pass a portable `int32[2]` array residual token to `bwd`
      (lossless under JAX x64=False and x64=True), which validates ownership BEFORE popping and releases the lease.
    - Any `jax.jit` / abstract tracer or CUDA-without-FFI raises `SwgAdjUnsupportedError` fail-closed.
    """
    jax, jnp = _require_jax(jax_mod=jax_mod, jnp_mod=jnp_mod)
    if not isinstance(engine, AdjointEngine):
        raise SwgAdjInvalidError(AC.E_INVALID, "engine must be an AdjointEngine instance")
    if engine.backend == "cuda":
        raise SwgAdjUnsupportedError(
            AC.E_UNSUPPORTED,
            "swg_batch.jax_op on CUDA requires XLA FFI lowering (unsupported in ABI v1 eager bridge); "
            "use swg_batch.adjoint.AdjointEngine with DLPack Buffers directly or CPU backend",
        )
    if type(mode) is not str or mode not in AC.MODES:
        raise SwgAdjUnsupportedError(
            AC.E_UNSUPPORTED,
            f"make_jax_adjoint_fn requires explicit mode in {sorted(AC.MODES)}, got {mode!r} (no auto mode)",
        )
    pnames = _validate_jax_names(
        param_names,
        what="param_names",
        valid_bits=AC.PARAM_BITS,
        upper=False,
        plan_mask=engine._param_mask,
    )
    onames = (
        tuple(engine._obs_names)
        if observables is None
        else _validate_jax_names(
            observables,
            what="observables",
            valid_bits=AC.OBS_BITS,
            upper=True,
            plan_mask=engine._obs_mask,
            check_argmax=True,
        )
    )

    def _run_forward(param_args, *, retain):
        _reject_tracing(param_args, jax, "forward")
        if len(param_args) != len(pnames):
            raise SwgAdjInvalidError(
                AC.E_INVALID,
                f"expected {len(pnames)} parameter arrays ({pnames}), got {len(param_args)}",
            )
        pdict = {}
        for pname, arr in zip(pnames, param_args):
            pdict[pname] = _jax_to_bridge_input(arr, f"params[{pname!r}]", engine=engine)

        outputs, lease, fwd_rcpt = engine.forward(
            pdict,
            observables=onames,
            mode=mode,
            batch_size=batch_size,
            n_groups=n_groups,
            case_groups=case_groups,
            retain_lease=retain,
            stream=stream,
        )
        # Protect ALL post-forward operations (including receipt_sink writes & JAX conversion).
        try:
            if receipt_sink is not None:
                receipt_sink["forward"] = fwd_rcpt
            out_tuple = tuple(_bridge_out_to_jax(outputs[oname], jax, jnp) for oname in onames)
        except Exception:
            if lease is not None and not lease.released and not engine.closed:
                try:
                    engine.release(lease)
                except Exception:  # noqa: BLE001
                    pass
            raise
        return out_tuple, lease

    @jax.custom_vjp
    def _adjoint_fn(*param_args):
        out_tuple, _ = _run_forward(param_args, retain=False)
        return out_tuple

    def _fwd(*param_args):
        out_tuple, lease = _run_forward(param_args, retain=True)
        lid = lease.lease_id
        try:
            residual_token = _encode_lease_token(lid, jnp)
        except Exception:
            if not lease.released and not engine.closed:
                try:
                    engine.release(lease)
                except Exception:  # noqa: BLE001
                    pass
            raise
        with _REG_LOCK:
            _LEASE_REGISTRY[lid] = (engine, lease)
        return out_tuple, residual_token

    def _bwd(residual_token, cotangents):
        _reject_tracing((residual_token,), jax, "backward(residual)")
        cot_seq = cotangents if isinstance(cotangents, tuple) else (cotangents,)
        _reject_tracing(cot_seq, jax, "backward(cotangents)")
        if len(cot_seq) != len(onames):
            raise SwgAdjInvalidError(
                AC.E_INVALID,
                f"expected {len(onames)} cotangent arrays ({onames}), got {len(cot_seq)}",
            )

        lid = _decode_lease_token(residual_token)

        # Validate existence and ownership BEFORE popping so foreign calls never evict another engine's lease.
        with _REG_LOCK:
            entry = _LEASE_REGISTRY.get(lid)
            if entry is None:
                raise SwgAdjLeaseError(AC.E_LEASE, f"JAX residual lease_id={lid} already consumed or unknown")
            eng, lease = entry
            if eng is not engine:
                raise SwgAdjLeaseError(
                    AC.E_LEASE,
                    f"JAX residual lease_id={lid} belongs to a different AdjointEngine",
                )
            if lease.released:
                _LEASE_REGISTRY.pop(lid, None)
                raise SwgAdjLeaseError(AC.E_LEASE, f"JAX residual lease_id={lid} is already released")
            _LEASE_REGISTRY.pop(lid)

        cot_dict = {}
        try:
            for oname, carr in zip(onames, cot_seq):
                if carr is None:
                    continue
                cot_dict[oname] = _jax_to_bridge_input(carr, f"cotangents[{oname!r}]", engine=engine)
            if not cot_dict:
                engine.release(lease)
                return tuple(
                    jnp.zeros(lease._param_meta[pname][0], dtype=lease._param_meta[pname][1])
                    for pname in pnames
                )
            grads, bwd_rcpt = engine.backward(
                lease,
                cot_dict,
                params=pnames,
                mode=mode,
                release_lease=True,
                stream=stream,
            )
            if receipt_sink is not None:
                receipt_sink["backward"] = bwd_rcpt
            return tuple(_bridge_out_to_jax(grads[pname], jax, jnp) for pname in pnames)
        except Exception:
            if not lease.released and not engine.closed:
                try:
                    engine.release(lease)
                except Exception:  # noqa: BLE001
                    pass
            raise

    _adjoint_fn.defvjp(_fwd, _bwd)
    return _adjoint_fn
