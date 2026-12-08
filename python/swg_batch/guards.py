"""Inverse-pipeline ABI scaffold (docs/CANAIRY_WAVES_HANDOFF.md §5 requirements (b)-(f)): configuration guard,
convergence receipt with NUM STOPC pinned verbatim, pre-transformed nest-boundary descriptor, PBOT/cf map guard."""
import ctypes as C

import numpy as np

from . import _capi as A


def validate_config(**fields):
    """Fail-closed admission (e): raises SwgRoiError(E_UNSUPPORTED, reason) for rotation / OBSTACLE / SETUP / ICUR / ..."""
    c = A.InverseConfig()
    A.lib().swg_inverse_default_config(C.byref(c))
    for k, v in fields.items():
        if not hasattr(c, k):
            raise KeyError(f"unknown config field {k}")
        setattr(c, k, v)
    why = C.create_string_buffer(256)
    st = A.lib().swg_inverse_validate_config(C.byref(c), why, len(why))
    if st != A.OK:
        raise A.SwgRoiError(st, why.value.decode())
    return why.value.decode()


def receipt(pnums, mxitst, iterations, accur_last, converged):
    """(b, c) Convergence receipt from SWAN's PNUMS array (NUM STOPC values verbatim) as a dict."""
    pn = np.ascontiguousarray(pnums, dtype=np.float32)
    r = A.Receipt()
    A.check(A.lib().swg_receipt_from_pnums(pn.ctypes.data, pn.size, int(mxitst), int(iterations), float(accur_last),
                                           int(bool(converged)), C.byref(r)), "swg_receipt_from_pnums")
    d = {f: getattr(r, f) for f, _ in A.Receipt._fields_}
    d["build_id"] = r.build_id.decode()
    return d


def validate_nestbnd(spectra, xp, yp, spcsig, spcdir1, nest_spcsig, nest_spcdir1, layout="dir_fast", time_s=0.0):
    """(d) Pre-transformed nest boundary spectra [n_bpts][MDC*MSC]: axes must equal the nest's bit for bit."""
    sp = np.ascontiguousarray(spectra, np.float32)
    xp, yp = np.ascontiguousarray(xp, np.float32), np.ascontiguousarray(yp, np.float32)
    sig, d1 = np.ascontiguousarray(spcsig, np.float32), np.ascontiguousarray(spcdir1, np.float32)
    nsig, nd1 = np.ascontiguousarray(nest_spcsig, np.float32), np.ascontiguousarray(nest_spcdir1, np.float32)
    if sig.size != nsig.size or d1.size != nd1.size:
        raise A.SwgRoiError(A.E_UNSUPPORTED, "spectral axis length differs from the nest's")
    desc = A.NestBndDesc(A.ABI_VERSION, xp.size, d1.size, sig.size,
                         {"dir_fast": A.LAYOUT_DIR_FAST, "freq_fast": A.LAYOUT_FREQ_FAST}[layout], 0, sp.ctypes.data,
                         xp.ctypes.data, yp.ctypes.data, sig.ctypes.data, d1.ctypes.data, float(time_s))
    why = C.create_string_buffer(256)
    st = A.lib().swg_nestbnd_validate(C.byref(desc), nsig.ctypes.data, nd1.ctypes.data, why, len(why))
    if st != A.OK:
        raise A.SwgRoiError(st, why.value.decode())
    return why.value.decode()


def validate_bottom_coef(kind=0, coef=None):
    """(f) Spatially variable PBOT/cf: only the empty map is admitted until a validated SBOT consumer exists."""
    c = None if coef is None else np.ascontiguousarray(coef, np.float32)
    m = A.BottomCoefMap(A.ABI_VERSION, int(kind), 0 if c is None else c.size, None if c is None else c.ctypes.data)
    why = C.create_string_buffer(256)
    st = A.lib().swg_bottom_coef_validate(C.byref(m), why, len(why))
    if st != A.OK:
        raise A.SwgRoiError(st, why.value.decode())
    return why.value.decode()
