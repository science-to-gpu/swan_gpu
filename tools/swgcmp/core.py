"""swgcmp core: fields, metrics, tolerance judgement (policy: dev-record).

A dataset is an ordered dict  name -> Field.  `measure` computes the metrics of a field pair, `judge` applies one
pre-registered tolerance entry, `compare` does a whole dataset pair and returns the comparison JSON.  Rules that are
not configurable:

  * a tolerance table must be a valid `swg-tolerance-2` document (schema.py): an unknown key, a missing required key
    or an unknown class makes the comparison FAIL; nothing is silently ignored and an unset key is never 0;
  * a non-finite value in the reference or in the candidate -> FAIL, before any ratio is formed
    (elements masked as undefined oracle values are excluded and counted, never compared);
  * the only non-finite that is not an error is SWAN's exception fill of MATLAB block output: exactly the bit
    pattern 0x7F800001 (SWAN 41.51 swanout2.ftn:2909 NANVAL, written at 3027-3032 where the value equals the
    exception value), and only where a PRE-REGISTERED exception mask of that observable says so
    (tests/oracle/exception_masks/<case>.json, taken from the pinned serial oracle).  The fill mask of the
    reference must equal the registered mask and the fill mask of the candidate must equal the reference's;
  * a typed output field carries the exception value of its quantity (SWAN OVEXCV, finite: -9, -999, ...): the
    positions that hold it must be IDENTICAL in reference and candidate (exact validity); they are excluded and
    counted, never part of a peak, an extremum or a ratio;
  * every extremum (peak, min, max, physical bounds) is taken over validated, defined, finite values only;
  * validity and finiteness are checked BEFORE an energy mask is applied; a masked comparison records the mask's
    provenance, checks the range of every valid angle and needs a positive compared count unless the fixture is
    registered as all-calm;
  * a judged metric that is not finite -> FAIL;
  * a field whose defined reference values are all zero is compared exactly (abs_zero_peak = 0); a spectrum point
    whose reference spectrum is all zero (dry / zero input) must be exactly zero in the candidate;
  * there is no way to skip a field (class `skip` is rejected by the schema);
  * a field missing in the candidate, an extra field, a shape or kind mismatch -> FAIL; an empty comparison -> FAIL;
  * without a tolerance entry a field is compared EXACTLY (bitwise for reals of the same kind);
  * mode `strict` ignores every tolerance row: zero differing defined words; a case registered as strict
    diagnostic is judged like that under every table, and its tolerance view stays in the report;
  * excluded counts (undefined, exception fill, exception values, energy mask) are kept also for identical fields.
Added after the critic review of 2026-12-06 (dev-record), not configurable either:
  * a stored convergence update must equal the path's own serial-order REAL*4 update BIT FOR BIT (captured operands,
    or the evaluation from the path's own iter.AC2): there is no summation slack, a zeroed positive update fails;
  * formatted output is judged as delivered: the printed numbers themselves against the limit.  The print quantum
    never widens a limit, the candidate must use the print formats of the reference writer, and a difference that
    only binary output could resolve (one last printed digit under a finer limit) fails as `needs-binary-evidence`;
  * physical bounds (min / max, the range of every valid angle) are checked on raw values under every mode: prod,
    strict and strict diagnostic;
  * a peak quantity (RTpeak, TPsmoo, PkDir) passes a tolerance only with a co-located binary spectrum of BOTH paths
    as witness (block output on the frame COMPGRID + the hotfile of the same run): winning index, top-two energies,
    branch and three-bin values are evaluated from each path's own spectrum; the delivered value must agree with
    its own witness and both paths must have the same winner and branch.  Without a witness the field is compared
    exactly.  The same holds for a mean direction: the tolerance needs the co-located Dspr of the reference as
    witness of a non-vanishing resultant, otherwise the value must be identical;
  * a row that needs another field (energy mask, resultant witness, axis, spectrum) gets it judged too, also under
    --only; the mask field must be delivered by the candidate, be integrated over the same window as the direction
    and the frozen threshold must belong to this very reference;
  * effective options must be complete and are cross-checked against the option record of both savepoint datasets
    and the registration of the fixture; the case label alone decides nothing (api.compare_paths binds it).
"""
import hashlib
import re
from collections import OrderedDict

import numpy as np

from .schema import COMPARATOR, ToleranceError, validate

CHUNK = 4_000_000          # elements per pass over large arrays
FILL_SENTINEL = 0x7F800001  # SWAN 41.51 swanout2.ftn:2909  NANVAL = 255 * 2**23 + 1 (a signalling NaN no arithmetic produces)
F32 = np.float32
PI2_F32 = F32(2.0) * F32(np.pi)            # SWAN PI2 = 2.*PI, PI = 4.*ATAN(1.) in REAL*4
TINY_F32 = float(np.finfo(np.float32).tiny)
EXACT = {"class": "exact"}
PHYSICAL = ("bounds", "angle-range")        # reasons that hold under every mode: they do not depend on the reference
REQUIRED_OPTIONS = ("grid", "dir_grid", "scat", "current", "breaking")
PEAK_CLASSES = ("peak_dir", "peak_bin", "peak_fit")
WITNESS_ULP = 4.0                           # delivered period vs 2 pi / sigma of the hotfile axis (sigma -> f -> sigma round trip)


def fill_digest(mask):
    """Identity of an exception mask: shape + positions (Fortran order)."""
    mask = np.asarray(mask, bool)
    h = hashlib.sha256(("x".join(str(d) for d in mask.shape) + ":").encode())
    h.update(np.packbits(np.ravel(mask, order="F")).tobytes())
    return h.hexdigest()


def ulp32(x):
    """Spacing of REAL*4 at |x| (float64 array)."""
    with np.errstate(over="ignore", invalid="ignore"):
        a = np.abs(np.asarray(x, np.float64)).astype(np.float32)
    return np.spacing(a).astype(np.float64)


class Field:
    """One comparable quantity.  kind: spectrum | real | int | text | bytes.

    spectrum: array (mdc, msc[, npoints]) of action density, meta: sigma (msc), theta (mdc, rad), optional
    point_ix/point_iy.  `undefined`: optional boolean mask (same shape) of undefined oracle values + quirk id.
    `fill`: optional boolean mask of the elements that hold exactly FILL_SENTINEL (set by the loader; it only
    DESCRIBES the file - whether a fill is acceptable is decided in `measure` against a registered mask).
    `invalid`: optional boolean mask of the elements that hold the exception value of the quantity (meta["excv"]).
    `quantum`: optional array, least printed digit of each value of a formatted (text) field.
    meta of a typed output field: quantity {id, name, unit}, format, excv.
    """
    __slots__ = ("name", "kind", "_get", "shape", "dtype", "meta", "undefined", "quirk", "fill", "invalid", "quantum")

    def __init__(self, name, kind, get, shape, dtype, meta=None, undefined=None, quirk=None, fill=None, invalid=None,
                 quantum=None):
        self.name, self.kind, self._get, self.shape, self.dtype = name, kind, get, tuple(shape), str(dtype)
        self.meta, self.undefined, self.quirk, self.fill = meta or {}, undefined, quirk, fill
        self.invalid, self.quantum = invalid, quantum

    def data(self):
        return self._get() if callable(self._get) else self._get


def array_field(name, a, kind=None, **kw):
    a = np.asarray(a)
    if kind is None:
        kind = "int" if a.dtype.kind in "iub" else "real"
    return Field(name, kind, a, a.shape, a.dtype, **kw)


def _loc(idx, shape, meta, kind):
    idx = [int(i) for i in np.unravel_index(int(idx), shape, order="F")] if np.ndim(idx) == 0 else [int(i) for i in idx]
    if kind == "spectrum":
        out = {"id": idx[0] + 1, "is": idx[1] + 1}
        if len(idx) > 2:
            p = idx[2]
            out["point"] = p + 1
            if "point_ix" in meta:
                out["ix"], out["iy"] = int(meta["point_ix"][p]), int(meta["point_iy"][p])
        return out
    out = {"index": [i + 1 for i in idx]}
    if len(idx) == 1 and "point_ix" in meta and len(meta["point_ix"]) == shape[0]:
        out["ix"], out["iy"] = int(meta["point_ix"][idx[0]]), int(meta["point_iy"][idx[0]])
    return out


def _bits(a):
    a = np.ascontiguousarray(a)
    return a.view({4: np.uint32, 8: np.uint64}[a.dtype.itemsize]) if a.dtype.kind == "f" else a


def _worst(val, sel, shape, meta, kind, r=None, c=None):
    """{"value", "loc", "ref", "cand"} of the largest val over sel (flat Fortran order); {"value": 0} if sel is empty."""
    if not sel.any():
        return {"value": 0.0}
    i = int(np.argmax(np.where(sel, val, -np.inf)))
    out = {"value": float(val[i]), "loc": _loc(i, shape, meta, kind)}
    if r is not None:
        out["ref"], out["cand"] = float(r[i]), float(c[i])
    return out


def _exclusions(ref, cand, fill_ok, m):
    """Mask of the elements that are not compared (undefined oracle values, registered exception fills, exception
    values), with every reason counted in m; mismatching masks are fatal."""
    und = None if ref.undefined is None else np.asarray(ref.undefined, bool)
    n_quirk = 0 if und is None else int(und.sum())
    n_fill = 0
    if ref.fill is not None or cand.fill is not None or fill_ok is not None:
        rf = np.zeros(ref.shape, bool) if ref.fill is None else np.asarray(ref.fill, bool)
        cf = np.zeros(cand.shape, bool) if cand.fill is None else np.asarray(cand.fill, bool)
        mism = int((rf != cf).sum())
        m["exception_fill"] = {"sentinel": "0x%08X" % FILL_SENTINEL, "n_ref": int(rf.sum()), "n_cand": int(cf.sum()),
                               "n_mask_mismatch": mism, "registered": fill_ok is not None}
        if fill_ok is None:
            m["fatal"].append("fill-not-registered")              # nothing is excluded: the fills also count as non-finite
        else:
            if int(rf.sum()) != int(fill_ok["n_fill"]) or fill_digest(rf) != fill_ok["sha256"]:
                m["fatal"].append("fill-differs-from-registered-mask")
            n_fill = int(rf.sum())
            und = rf if und is None else (und | rf)             # excluded and counted; the candidate must fill the same
        if mism:
            m["fatal"].append("fill-mask")
    if ref.invalid is not None or cand.invalid is not None:
        rv = np.zeros(ref.shape, bool) if ref.invalid is None else np.asarray(ref.invalid, bool)
        cv = np.zeros(cand.shape, bool) if cand.invalid is None else np.asarray(cand.invalid, bool)
        mism = int((rv != cv).sum())
        m["exception_values"] = {"value": ref.meta.get("excv", cand.meta.get("excv")), "n_ref": int(rv.sum()),
                                 "n_cand": int(cv.sum()), "n_mask_mismatch": mism}
        if mism:
            m["fatal"].append("validity-mask")                    # exact validity: OVEXCV positions must be identical
        und = (rv | cv) if und is None else (und | rv | cv)
    if n_fill:
        m["masked_exception_fill"] = n_fill
    if n_quirk:
        m["masked_undefined"], m["quirk"] = n_quirk, ref.quirk
    return und


def measure(ref, cand, tol=None, fill_ok=None, ctx=None, phys=None):
    """Metrics of one field pair under the parameters of the tolerance row `tol` (None = exact).  Returns a dict;
    'fatal' lists reasons that fail the pair regardless of any tolerance (shape, kind, nonfinite, masks).

    fill_ok: the registered exception mask of this observable, {"n_fill": int, "sha256": fill_digest}, or None.
    ctx:     Context of the dataset pair (energy masks, axes, convergence history); needed by some classes.
    phys:    the row whose physical bounds apply (the registered row also when `tol` is EXACT: strict mode)."""
    t = tol or EXACT
    phys = t if phys is None else phys
    m = {"field": ref.name, "kind": ref.kind, "shape": list(ref.shape), "fatal": []}
    for k in ("quantity", "format"):
        if k in ref.meta:
            m[k] = ref.meta[k]
    if ref.kind != cand.kind:
        m["fatal"].append("kind")
        return m
    if ref.shape != cand.shape:
        m["fatal"].append("shape")
        m["cand_shape"] = list(cand.shape)
        return m
    if ref.meta.get("quantity") != cand.meta.get("quantity") or ref.meta.get("format") != cand.meta.get("format"):
        m["fatal"].append("typing")                                   # the two files bind the field to different quantities
        return m
    pf_r, pf_c = ref.meta.get("print_formats"), cand.meta.get("print_formats")
    if pf_r is not None or pf_c is not None:                          # formatted output: precision is bound to the reference writer
        m["print_formats"] = {"reference": pf_r, "candidate": pf_c}
        if pf_r is None or pf_c is None or not set(pf_c) <= set(pf_r):
            m["fatal"].append("print-format")                         # e.g. `0.E+01` where the writer prints `3.19313`
            return m
    r, c = ref.data(), cand.data()
    if ref.kind in ("text", "bytes"):
        same = (r == c)
        m.update(n=1, n_diff=0 if same else 1, identical=bool(same))
        return m
    r, c = np.asarray(r), np.asarray(c)
    n = int(r.size)
    m["n"] = n
    if n == 0:
        m["fatal"].append("empty-field")
        return m
    if ref.kind == "int":
        d = np.flatnonzero(np.ravel(r, order="F") != np.ravel(c, order="F"))
        m.update(n_diff=int(d.size), identical=d.size == 0)
        if d.size:
            m["first_diff"] = {"loc": _loc(d[0], ref.shape, ref.meta, ref.kind), "ref": int(np.ravel(r, order="F")[d[0]]),
                               "cand": int(np.ravel(c, order="F")[d[0]])}
        return m
    m["dtype_ref"], m["dtype_cand"] = ref.dtype, cand.dtype
    und = _exclusions(ref, cand, fill_ok, m)
    if ref.kind == "spectrum" and r.ndim >= 2:
        _measure_spectrum(ref, cand, r, c, t, und, m)
    else:
        _measure_real(ref, cand, r, c, t, und, m, ctx, phys)
    if not m["fatal"] and t.get("class") == "convergence_delta":
        _measure_convergence(ref, cand, t, m, ctx)
    return m


def _measure_spectrum(ref, cand, r, c, t, und, m):
    calm_frac, mask_frac = t.get("calm_frac", 1e-6), t.get("m0_mask_frac", 1e-3)
    n = int(r.size)
    if r.ndim == 2:                                                    # one spectrum = one point
        r, c = r.reshape(r.shape + (1,)), c.reshape(c.shape + (1,))
        und = None if und is None else und.reshape(und.shape + (1,))
    last = r.shape[-1]
    inner = n // last
    step = max(1, CHUNK // max(inner, 1))
    nf_r = nf_c = n_diff = n_en = n_calm = n_neg_r = n_neg_c = 0
    gmax = 0.0                                                          # peak of the reference over defined, finite elements
    for s in range(0, last, step):
        with np.errstate(invalid="ignore"):
            rr = np.asarray(r[..., s:s + step], dtype=np.float64)
        fin = np.isfinite(rr)
        if und is not None:
            fin &= ~und[..., s:s + step]
        if fin.any():
            gmax = max(gmax, float(np.abs(rr[fin]).max()))
    best = {"abs": (-1.0, None), "rel": (-1.0, None), "calm": (-1.0, None)}
    sq_d = sq_r = 0.0
    lo_c, hi_c, lo_r, hi_r, n_ok = np.inf, -np.inf, np.inf, -np.inf, 0
    have = "sigma" in ref.meta and "theta" in ref.meta
    integ = {k: np.zeros(last) for k in ("m0r", "m0c", "nr", "nc", "cxr", "sxr", "cxc", "sxc", "l1", "rmax", "cmaxabs", "nok")}
    if have:
        sig = np.asarray(ref.meta["sigma"], np.float64)
        th = np.asarray(ref.meta["theta"], np.float64)
        w2, w1 = (sig * sig)[None, :, None], sig[None, :, None]
        ct, st = np.cos(th)[:, None, None], np.sin(th)[:, None, None]
    fl = lambda a: np.ravel(a, order="F")
    for s in range(0, last, step):
        sl = (Ellipsis, slice(s, s + step))
        ra, ca = np.asarray(r[sl]), np.asarray(c[sl])
        with np.errstate(invalid="ignore"):
            rr, cc = ra.astype(np.float64), ca.astype(np.float64)
        ok = np.ones(rr.shape, bool)
        if und is not None:
            ok &= ~und[sl]
        nf_r += int((~np.isfinite(rr) & ok).sum())
        nf_c += int((~np.isfinite(cc) & ok).sum())
        if ra.dtype == ca.dtype:
            n_diff += int(((_bits(ra) != _bits(ca)) & ok).sum())
        else:
            n_diff += int(((rr != cc) & ok).sum())
        ok &= np.isfinite(rr) & np.isfinite(cc)
        n_ok += int(ok.sum())
        if ok.any():
            lo_c, hi_c = min(lo_c, float(cc[ok].min())), max(hi_c, float(cc[ok].max()))
            lo_r, hi_r = min(lo_r, float(rr[ok].min())), max(hi_r, float(rr[ok].max()))
        n_neg_r += int(((rr < 0) & ok).sum()); n_neg_c += int(((cc < 0) & ok).sum())
        d = np.where(ok, np.abs(cc - rr), 0.0)
        ar = np.where(ok, np.abs(rr), 0.0)
        sq_d += float((d * d).sum()); sq_r += float((ar * ar).sum())
        scale = ar.max(axis=(0, 1), keepdims=True)                     # peak of the reference spectrum of each point
        en = ok & (ar >= calm_frac * scale) & (ar > 0)
        calm = ok & ~en
        n_en += int(en.sum()); n_calm += int(calm.sum())
        off = s * inner
        i = int(np.argmax(fl(d)))
        if fl(d)[i] > best["abs"][0]:
            best["abs"] = (float(fl(d)[i]), off + i)
        if en.any():
            rel = np.where(en, d / np.where(en, ar, 1.0), -1.0)
            i = int(np.argmax(fl(rel)))
            if fl(rel)[i] > best["rel"][0]:
                best["rel"] = (float(fl(rel)[i]), off + i)
        if calm.any() and gmax > 0:
            cv = np.where(calm, d / gmax, -1.0)
            i = int(np.argmax(fl(cv)))
            if fl(cv)[i] > best["calm"][0]:
                best["calm"] = (float(fl(cv)[i]), off + i)
        ps, ax = slice(s, s + step), (0, 1)
        integ["rmax"][ps] = scale.reshape(-1)
        integ["cmaxabs"][ps] = np.where(ok, np.abs(cc), 0.0).max(axis=ax)
        integ["nok"][ps] = ok.sum(axis=ax)
        if have:
            rz, cz = np.where(ok, rr, 0.0), np.where(ok, cc, 0.0)
            integ["m0r"][ps] = (rz * w2).sum(ax); integ["m0c"][ps] = (cz * w2).sum(ax)
            integ["nr"][ps] = (rz * w1).sum(ax); integ["nc"][ps] = (cz * w1).sum(ax)
            integ["cxr"][ps] = (rz * w2 * ct).sum(ax); integ["sxr"][ps] = (rz * w2 * st).sum(ax)
            integ["cxc"][ps] = (cz * w2 * ct).sum(ax); integ["sxc"][ps] = (cz * w2 * st).sum(ax)
            integ["l1"][ps] = (d * w2).sum(ax)
    flat = lambda a, i: float(a[np.unravel_index(i, a.shape, order="F")])
    m.update(n_diff=n_diff, identical=(n_diff == 0 and ref.dtype == cand.dtype), nonfinite_ref=nf_r, nonfinite_cand=nf_c,
             ref_peak=gmax, n_energetic=n_en, n_calm=n_calm, n_valid=n_ok,
             l2_rel=(float(np.sqrt(sq_d / sq_r)) if sq_r > 0 else (0.0 if sq_d == 0 else float("inf"))))
    if nf_r or nf_c:
        m["fatal"].append("nonfinite")
        return
    if n_ok:
        m["cand_min"], m["cand_max"], m["ref_min"], m["ref_max"] = lo_c, hi_c, lo_r, hi_r
    shape3 = r.shape
    for k, name in (("abs", "max_abs"), ("rel", "max_rel_energetic"), ("calm", "max_calm_abs_over_peak")):
        v, i = best[k]
        if i is not None and v >= 0:
            m[name] = {"value": v, "loc": _loc(i, shape3 if len(ref.shape) == 3 else ref.shape, ref.meta, ref.kind),
                       "ref": flat(r, i), "cand": flat(c, i)}
        else:
            m[name] = {"value": 0.0}
    # zero-input points (dry, no energy): the candidate must be exactly zero there; negative action
    zero_pt = (integ["rmax"] == 0) & (integ["nok"] > 0)
    zp = {"n_points": int(zero_pt.sum()), "n_points_nonzero_in_candidate": int((zero_pt & (integ["cmaxabs"] > 0)).sum()),
          "max_abs": float(integ["cmaxabs"][zero_pt].max()) if zero_pt.any() else 0.0}
    if zp["n_points_nonzero_in_candidate"]:
        i = int(np.argmax(np.where(zero_pt, integ["cmaxabs"], -1.0)))
        zp["point"] = i + 1
        if "point_ix" in ref.meta and len(ref.meta["point_ix"]) == last:
            zp["ix"], zp["iy"] = int(ref.meta["point_ix"][i]), int(ref.meta["point_iy"][i])
    m["zero_points"] = zp
    m["negative_action"] = {"n_ref": n_neg_r, "n_cand": n_neg_c}
    if have:
        m0r, m0c = integ["m0r"], integ["m0c"]
        top = float(m0r.max()) if m0r.size else 0.0
        en = m0r >= mask_frac * top if top > 0 else np.zeros(m0r.shape, bool)
        res = {"n_points_energetic": int(en.sum()), "mask_frac": mask_frac,
               "weights": "m0 ~ sum N sigma^2, action ~ sum N sigma (constant bin-width factors omitted; no output window, no tail)"}

        def worst(val, sel):
            if not sel.any():
                return {"value": 0.0}
            i = int(np.argmax(np.where(sel, val, -1.0)))
            o = {"value": float(val[i]), "point": i + 1}
            if "point_ix" in ref.meta and len(ref.meta["point_ix"]) == last:
                o["ix"], o["iy"] = int(ref.meta["point_ix"][i]), int(ref.meta["point_iy"][i])
            return o
        safe = np.where(m0r > 0, m0r, 1.0)
        res["m0_rel"] = worst(np.abs(m0c - m0r) / safe, en)
        res["m0_calm_abs_over_peak"] = worst(np.abs(m0c - m0r) / top if top > 0 else np.abs(m0c - m0r), ~en)
        nsafe = np.where(integ["nr"] > 0, integ["nr"], 1.0)
        res["action_rel"] = worst(np.abs(integ["nc"] - integ["nr"]) / nsafe, en)
        dr = np.arctan2(integ["sxr"], integ["cxr"]); dc = np.arctan2(integ["sxc"], integ["cxc"])
        dd = np.degrees(np.abs((dc - dr + np.pi) % (2 * np.pi) - np.pi))
        res["mean_dir_deg"] = worst(dd, en)
        # shape: redistributed energy of a point, sum sigma^2 |dN| / sum sigma^2 N_ref (a moment-preserving
        # redistribution leaves m0, action and mean direction unchanged and is caught only here)
        res["point_energy_l1_rel"] = worst(integ["l1"] / safe, en)
        m["integrated"] = res


def _measure_real(ref, cand, r, c, t, und, m, ctx, phys):
    cls = t.get("class", "exact")
    shape, meta, kind = ref.shape, ref.meta, ref.kind
    F = lambda a: np.ravel(np.asarray(a), order="F")
    with np.errstate(invalid="ignore"):
        rr, cc = F(r).astype(np.float64), F(c).astype(np.float64)
    ex = np.zeros(rr.shape, bool) if und is None else F(und).astype(bool)
    nf_r, nf_c = int((~np.isfinite(rr) & ~ex).sum()), int((~np.isfinite(cc) & ~ex).sum())
    if ref.dtype == cand.dtype:
        n_diff = int(((F(_bits(r)) != F(_bits(c))) & ~ex).sum())
    else:
        n_diff = int(((rr != cc) & ~ex).sum())
    ok = ~ex & np.isfinite(rr) & np.isfinite(cc)
    # least printed digit of the REFERENCE writer (never the candidate's: a coarser candidate format widens nothing)
    q = np.zeros(rr.shape) if ref.quantum is None else F(ref.quantum).astype(np.float64)
    d = np.where(ok, np.abs(cc - rr), 0.0)
    de = d                                         # formatted values are judged as delivered: no print-quantum allowance
    neq = ok & (rr != cc)
    ar = np.where(ok, np.abs(rr), 0.0)
    peak = float(ar.max()) if ok.any() else 0.0
    calm_frac = t.get("calm_frac", 1e-6)
    en = ok & (ar >= calm_frac * peak) & (ar > 0)
    calm = ok & ~en
    sq_d, sq_r = float((d * d).sum()), float((ar * ar).sum())
    m.update(n_diff=n_diff, identical=(n_diff == 0 and ref.dtype == cand.dtype), nonfinite_ref=nf_r, nonfinite_cand=nf_c,
             ref_peak=peak, n_energetic=int(en.sum()), n_calm=int(calm.sum()), n_valid=int(ok.sum()),
             l2_rel=(float(np.sqrt(sq_d / sq_r)) if sq_r > 0 else (0.0 if sq_d == 0 else float("inf"))))
    if nf_r or nf_c:
        m["fatal"].append("nonfinite")
        return
    if ok.any():                                   # extrema over validated, defined, finite values only
        m["cand_min"], m["cand_max"] = float(cc[ok].min()), float(cc[ok].max())
        m["ref_min"], m["ref_max"] = float(rr[ok].min()), float(rr[ok].max())
        if cand.quantum is not None:               # formatted: the raw value behind a printed v lies in [v - q/2, v + q/2]
            qc_ = F(cand.quantum).astype(np.float64)
            m["cand_raw_interval"] = {"min_of_upper": float((cc + 0.5 * qc_)[ok].min()), "max_of_lower": float((cc - 0.5 * qc_)[ok].max())}
    if q.any():
        last = neq & (d <= q * (1.0 + 1e-6))       # differs by no more than one least printed digit of the reference
        m["text_quantum"] = {"max": float(q.max()), "n_within_quantum": int(last.sum()), "n_differing": int(neq.sum()),
                             "only_last_digit": bool(neq.any() and (last == neq).all()),
                             "rule": "the printed numbers are judged as delivered; the reference print quantum widens no limit; "
                                     "a last-digit difference under a finer limit needs binary evidence"}
    if "range" in phys:                            # every VALID angle of both paths, raw values, also below the energy mask
        lo, hi = phys["range"]
        bad = ok & ((rr < lo) | (rr > hi) | (cc < lo) | (cc > hi))
        m["range"] = {"low": lo, "high": hi, "n_out_of_range": int(bad.sum())}
        if bad.any():
            i = int(np.flatnonzero(bad)[0])
            m["range"].update(loc=_loc(i, shape, meta, kind), ref=float(rr[i]), cand=float(cc[i]))
    W = lambda val, sel: _worst(val, sel, shape, meta, kind, rr, cc)
    m["max_abs"] = W(d, ok)
    m["max_abs_judged"] = W(de, ok)
    m["max_rel_energetic"] = W(de / np.where(en, ar, 1.0), en)
    m["max_calm_abs_over_peak"] = W(de / peak, calm) if peak > 0 else {"value": 0.0}
    if cls == "real" and "abs_calm_ulp32" in t:    # calm values: same-input FP32 conversion budget
        allow = np.maximum(t.get("abs_calm_frac", 0.0) * peak, t["abs_calm_ulp32"] * ulp32(rr))
        m["max_calm_over_allowed"] = W(de / allow, calm)
    elif cls == "real" and peak > 0 and t.get("calm_monotone") is True:   # monotone calm allowance (L0174 item 1)
        # SCOPED (L0181 DECISION) to the two reviewed rows that carry `calm_monotone: true` (JHS lockstep, JUBOT free run);
        # every other real row keeps the former floor abs_calm_frac * peak unchanged.
        # allow = max(abs_calm_frac * peak, rel * |ref|) on calm cells: continuous at the calm_frac cutoff (the energetic
        # side allows rel * |ref|), never below the calibrated floor abs_calm_frac * peak (also at ref = 0), and never above
        # the row's own rel at any cell.  No table number changes; energetic cells are judged exactly as before.
        allow = np.maximum(t["abs_calm_frac"] * peak, t["rel"] * ar)
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.where(allow > 0, de / np.where(allow > 0, allow, 1.0), np.where(de > 0, np.inf, 0.0))
        m["max_calm_over_monotone_allowed"] = W(ratio, calm)
    if cls == "bounded":
        allow = np.minimum(t["abs_error_max"], np.maximum(t["abs_floor"], t["rel"] * ar))
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.where(allow > 0, de / np.where(allow > 0, allow, 1.0), np.where(de > 0, np.inf, 0.0))
        sel = ok
        if "mask_sub" in t:
            # reference-only energy mask (lane m1b-swgcmp-followup; F1_FRESH_TWINS.md section 2 trap 3): a spread of a
            # vanishing-energy cell (Hsig_ref below the frozen Hmin_m of the fixture) carries no physical information --
            # SWAN 41.51 swanout1.ftn:3961-3963 Dspr = sqrt(2 - 2 FF) 180/pi with FF = |(EEX, EEY)| / ETOT of a spectrum
            # whose ETOT is round-off -- exactly as the direction of that cell (the Dir row's mask).  Outside the mask the
            # value is not compared (counted); physical bounds still hold on every valid value.
            sel = _masked(ref, t, ok, m, ctx, m.setdefault("energy_mask", {}))
        m["max_over_allowed"] = W(ratio, sel)
        m["_claim"], m["_tolsel"] = sel, sel
    if cls == "absolute":
        ax = {}
        if t.get("ordered") or t.get("half_spacing_cap"):
            if rr.size > 1 and ok.all():
                dr_, dc_ = np.diff(rr), np.diff(cc)
                ax["same_order"] = bool(np.array_equal(np.sign(dr_), np.sign(dc_)) and not (dr_ == 0).any())
                ax["min_spacing"] = float(np.abs(dr_).min())
            else:
                ax["same_order"], ax["min_spacing"] = bool(ok.all()), None
        m["axis"] = ax
    if cls in ("circular", "peak_dir"):
        _circular(ref, t, rr, cc, ok, neq, m, ctx, W)
    if cls in ("peak_bin", "peak_fit"):
        _peak_period(ref, t, rr, cc, ok, neq, m, ctx, W)
    claim, tolsel, callow = m.pop("_claim", ok), m.pop("_tolsel", ok), m.pop("_circ_allow", None)
    if ref.quantum is not None:                    # formatted output: what the printed digits prove about the raw values
        qc = np.zeros(rr.shape) if cand.quantum is None else F(cand.quantum).astype(np.float64)
        m.setdefault("text_quantum", {"max": float(q.max()) if q.size else 0.0})["raw_claim"] = _raw_claim(
            t, cls, rr, cc, claim, tolsel, ar, peak, en, q, qc, shape, meta, kind, callow)


def _raw_claim(t, cls, rr, cc, ok, tolsel, ar, peak, en, qr, qc, shape, meta, kind, circ_allow=None):
    """What a formatted (text) field proves about the raw values behind the printed digits (critic review 2026-12-06,
    pass 2, finding 2).  A printed value is the raw value rounded to its least printed digit q, so the raw values of
    the two paths differ by at most |printed difference| + (q_ref + q_cand) / 2 -- also when the printed text is
    IDENTICAL.  A non-exact row claims a limit on the raw values; the claim is proven at an element only if that
    bound is within the row's limit there.  Otherwise the limit is finer than the print precision: the field is still
    judged as printed (its verdict), but its raw-value claim needs co-located binary evidence (MAT / hotfile of the
    same points), which formatted output never carries, so the comparison is not admitted for prod (`compare`).
    An exact row claims identity of the delivered product (the text itself): no raw-value claim is made.
    ok: the elements the row makes a claim about (valid; for a direction those above the energy mask); tolsel: where the
    row's tolerance applies -- elsewhere among them the row demands IDENTICAL values (no witness of the resultant /
    of the peak), a raw limit of 0 that no printed text can prove."""
    out = {"rule": "raw |ref - cand| <= |printed difference| + (q_ref + q_cand) / 2 must be within the row's limit at every valid element; "
                   "else the limit is finer than the print precision and the raw-value claim needs binary evidence (never admitted for prod)"}
    if cls == "exact":
        out.update(claim="identity of the delivered text (exact row): no raw-value claim", n_unproven=0)
        return out
    with np.errstate(invalid="ignore", over="ignore"):
        if cls in ("circular", "peak_dir"):
            per = t["period"]
            d = np.abs((cc - rr + per / 2.0) % per - per / 2.0)
        else:
            d = np.abs(cc - rr)
        bound = np.where(ok, d + 0.5 * (qr + qc), 0.0)
        if cls == "real":
            if "abs_calm_ulp32" in t:
                calm_allow = np.maximum(t.get("abs_calm_frac", 0.0) * peak, t["abs_calm_ulp32"] * ulp32(rr))
            elif t.get("calm_monotone") is True:       # monotone calm allowance (L0174, scoped L0181), as in _measure_real
                calm_allow = np.maximum(t["abs_calm_frac"] * peak, t["rel"] * ar)
            else:
                calm_allow = t["abs_calm_frac"] * peak + 0.0 * rr
            allow = np.where(en, t["rel"] * ar, calm_allow) if peak > 0 else np.zeros(rr.shape)
            if "abs_error_max" in t:
                allow = np.minimum(allow, t["abs_error_max"])
        elif cls == "bounded":
            allow = np.minimum(t["abs_error_max"], np.maximum(t["abs_floor"], t["rel"] * ar))
        elif cls in ("absolute", "circular", "peak_dir"):
            allow = np.full(rr.shape, float(t["abs"])) if circ_allow is None else circ_allow   # vanishing resultant: scaled
        elif cls == "peak_bin":
            allow = t["value_ulp32"] * ulp32(rr)
        elif cls == "peak_fit":
            allow = np.minimum(t["rel"] * ar, t["value_ulp32"] * ulp32(rr))
        else:
            allow = np.zeros(rr.shape)                 # no raw-value limit of this class is provable from text
        allow = np.where(tolsel, allow, 0.0)           # identity demanded (unwitnessed resultant / peak): raw limit 0
        un = ok & ~(bound <= allow)
    out.update(claim="raw values within the row's limit", n_valid=int(ok.sum()), n_unproven=int(un.sum()))
    if un.any():
        i = int(np.flatnonzero(un)[0])
        out["first"] = {"loc": _loc(i, shape, meta, kind), "ref": float(rr[i]), "cand": float(cc[i]), "q_ref": float(qr[i]),
                        "q_cand": float(qc[i]), "raw_difference_bound": float(bound[i]), "limit": float(allow[i])}
    return out


def _masked(ref, t, ok, m, ctx, out):
    """ok & the reference-only energy mask of row t (Context.energy_mask); provenance and counts go to `out`.  A mask
    that cannot be established is fatal (the reason is appended) and selects nothing."""
    mask, prov, why = (None, None, "no-context") if ctx is None else ctx.energy_mask(ref, t)
    if prov:
        out["mask"] = prov
    if why:
        m["fatal"].append(why)
        out.update(n_compared=0, n_excluded_by_mask=int(ok.sum()))
        return ok & False
    if prov.get("n_mask_field_invalid_at_valid_value"):
        m["fatal"].append("mask-misaligned")
    sel = ok & mask
    out.update(n_defined=int(ok.sum()), n_compared=int(sel.sum()), n_excluded_by_mask=int(ok.sum()) - int(sel.sum()))
    return sel


def _circular(ref, t, rr, cc, ok, neq, m, ctx, W):
    period = t["period"]
    circ = {"period": period, "n_defined": int(ok.sum())}
    m["circular"] = circ
    sel = ok.copy()
    if "mask_sub" in t:
        mask, prov, why = (None, None, "no-context") if ctx is None else ctx.energy_mask(ref, t)
        if why:
            m["fatal"].append(why)
            if prov:
                circ["mask"] = prov
            m["_claim"], m["_tolsel"] = ok, ok & False
            return
        circ["mask"] = prov
        sel &= mask
        if prov.get("n_mask_field_invalid_at_valid_value"):
            m["fatal"].append("mask-misaligned")
    cyc = lambda a, b: np.abs((a - b + period / 2.0) % period - period / 2.0)
    with np.errstate(invalid="ignore"):
        dd = np.where(ok, cyc(cc, rr), 0.0)
    circ.update(n_compared=int(sel.sum()), n_excluded_by_mask=int(ok.sum()) - int(sel.sum()))
    tolsel = sel                                   # where the tolerance applies; elsewhere the value must be identical
    vmask = np.zeros(rr.shape, bool)               # vanishing resultant: judged by its own scaled limit, not by `abs`
    loc = lambda i: _loc(i, ref.shape, ref.meta, ref.kind)
    if t.get("class") == "circular" and "resultant_sub" in t:
        # mean direction = angle of the resultant: ill-conditioned where the resultant vanishes.  The tolerance applies
        # only where the co-located Dspr of the reference witnesses a resultant of at least resultant_min.
        wit, wprov, ff = (np.zeros(rr.shape, bool), {"available": False, "why": "no-context"}, None) if ctx is None else ctx.resultant(ref, t)
        van = np.zeros(rr.shape, bool)
        if t.get("resultant_scaled") and ff is not None:
            # rule dir-vanishing-resultant (lane m1b-swgcmp-followup): SWAN 41.51 swanout1.ftn:3903-3910 delivers
            # Dir = atan2(EEY, EEX) and swanout1.ftn:3961-3963 Dspr = sqrt(2 - 2 FF) 180/pi, FF = |(EEX, EEY)| / ETOT, of the
            # same first moments.  Where the witnessed resultant FF_ref is below resultant_min the angle is not compared
            # itself but the TANGENTIAL error of the normalised first moment, FF_ref |d|, against resultant_min * abs: the
            # limit on the angle becomes abs * resultant_min / FF_ref (continuous at FF = resultant_min; at FF_ref -> 0
            # the reference has no direction and any angle is the same first moment).  The radial part (FF itself) is the
            # Dspr row's.  Unwitnessed elements (no co-located Dspr, another window) must still be identical.
            van = sel & ~wit & (ff is not None) & wprov.get("available", False) & ~wprov.get("_invalid", np.zeros(rr.shape, bool))
        unw = sel & ~wit & ~van
        circ["resultant"] = dict({k: v for k, v in wprov.items() if not k.startswith("_")}, n_witnessed=int((sel & wit).sum()),
                                 n_unwitnessed=int(unw.sum()), n_unwitnessed_differing=int((unw & neq).sum()),
                                 rule="without the witness (or below resultant_min" + (" with resultant_scaled off" if not t.get("resultant_scaled") else
                                      ", where Dspr is not a valid witness") + ") the direction must be identical")
        if (unw & neq).any():
            i = int(np.flatnonzero(unw & neq)[0])
            circ["resultant"].update(loc=loc(i), ref=float(rr[i]), cand=float(cc[i]))
        tolsel = sel & wit
        if t.get("resultant_scaled") and ff is not None:      # no witness at all: nothing vanishes, the angle is unwitnessed
            with np.errstate(divide="ignore", invalid="ignore"):
                ffp = np.where(van & (ff > 0), ff, np.nan)
                lim = np.where(van, np.where(ff > 0, t["abs"] * t["resultant_min"] / ffp, np.inf), t["abs"])
                vr = np.where(van, np.where(np.isfinite(lim), dd / lim, 0.0), 0.0)
            vs = {"rule": "below resultant_min: FF_ref |d| <= resultant_min * abs, i.e. |d| <= abs * resultant_min / FF_ref (FF_ref <= 0: "
                          "no reference direction)", "n_vanishing": int(van.sum()), "n_vanishing_differing": int((van & neq).sum()),
                  "n_no_reference_direction": int((van & ~(ff > 0)).sum())}
            vs.update(W(vr, van))
            if "loc" in vs:
                i = int(np.argmax(np.where(van, vr, -np.inf)))
                vs.update(ff_ref=float(ff[i]), limit_deg=float(lim[i]), abs_deg=float(dd[i]))
            circ["vanishing"] = vs
            m["_circ_allow"] = lim
            tolsel = sel & (wit | van)
            vmask = van
    if t.get("class") == "peak_dir":               # winning directional bin (swanout1.ftn:3828-3857, IVTYPE 14, IDIRM)
        pi = {"index": t["index"]}
        circ["peak_index"] = pi
        axis = None if ctx is None else ctx.axis(t["axis"])
        if axis is not None and axis.size > 1:
            pi["bin_spacing"] = float(np.median(np.abs(np.diff(axis))))
            pi["abs_below_half_spacing"] = bool(t["abs"] < 0.5 * pi["bin_spacing"])
        wr, wc, pt, why = (None, None, None, "no-context") if ctx is None else ctx.witness(ref)
        if wr is None:
            pi.update(witness={"available": False, "why": why, "rule": UNWITNESSED}, n_witnessed=0, n_unwitnessed=int(sel.sum()),
                      n_unwitnessed_differing=int((sel & neq).sum()))
            if (sel & neq).any():
                i = int(np.flatnonzero(sel & neq)[0])
                pi.update(loc=loc(i), ref=float(rr[i]), cand=float(cc[i]))
            tolsel = sel & False
        else:
            tie = _tie(wr["msc"])
            has, stray, p = sel & (pt >= 0), sel & (pt < 0), np.where(pt >= 0, pt, 0)
            kr1, kc1 = wr["didx"][p], wc["didx"][p]
            kr2 = np.where(wr["dmargin"][p] <= tie, wr["dalt"][p], kr1)
            kc2 = np.where(wc["dmargin"][p] <= tie, wc["dalt"][p], kc1)
            # the delivered direction of every bin, from the reference: one value per IDIRM (no convention is assumed)
            val = np.full(wr["mdc"], np.nan)
            clean = has & (kr1 >= 0) & (kr2 == kr1)
            bins, first = np.unique(kr1[clean], return_index=True)
            val[bins] = rr[clean][first]
            sides, deliv = {}, {}
            for side, k1, k2, x in (("reference", kr1, kr2, rr), ("candidate", kc1, kc2, cc)):
                e1, e2 = val[np.clip(k1, 0, None)], val[np.clip(k2, 0, None)]
                with np.errstate(invalid="ignore"):
                    h1, h2 = cyc(x, e1) <= t["abs"], cyc(x, e2) <= t["abs"]
                bad = has & ((k1 < 0) | (~(h1 | h2) & ~(np.isnan(e1) & np.isnan(e2))))
                kb = np.flatnonzero(~np.isnan(val))                    # the delivered value is that of ANOTHER known bin
                if kb.size:
                    with np.errstate(invalid="ignore"):
                        dist = cyc(x[:, None], val[kb][None, :])
                    near = np.argmin(np.where(np.isnan(dist), np.inf, dist), axis=1)
                    claim = np.where(dist[np.arange(x.size), near] <= t["abs"], kb[near], -1)
                    bad |= has & (claim >= 0) & (claim != k1) & (claim != k2)
                deliv[side] = (np.where(h1 | ~h2, k1, k2), bad)        # the bin the path delivered (a round-off tie admits two)
                sides[side] = {"n_inconsistent_with_own_witness": int(bad.sum()), "n_no_peak_at_valid_value": int((has & (k1 < 0)).sum()),
                               "witness": _witness_summary(wr if side == "reference" else wc, "d", tie)}
                if bad.any():
                    i = int(np.flatnonzero(bad)[0])
                    sides[side]["first"] = {"loc": loc(i), "delivered": float(x[i]), "witness_bin": int(k1[i]) + 1,
                                            "delivered_of_that_bin": None if np.isnan(e1[i]) else float(e1[i])}
            good = has & ~deliv["reference"][1] & ~deliv["candidate"][1]
            other = (good & (deliv["reference"][0] != deliv["candidate"][0])) | (has & ~good & (kr1 != kc1))
            pi.update(witness={"available": True, "source": WITNESS_SOURCE}, n_witnessed=int(has.sum()), n_other_bin=int(other.sum()),
                      n_unwitnessed=int(stray.sum()), n_unwitnessed_differing=int((stray & neq).sum()), **sides)
            pi["ambiguous"] = _ambiguous(ctx, wr, wc, "d", tie, has, neq, p, loc, rr, cc)
            if other.any():
                i = int(np.flatnonzero(other)[0])
                pi.update(loc=loc(i), ref=float(rr[i]), cand=float(cc[i]), ref_bin=int(kr1[i]) + 1, cand_bin=int(kc1[i]) + 1)
            tolsel = has
    circ["n_tolerance"] = int(tolsel.sum())
    circ.update(W(dd, tolsel & ~vmask))
    m["_claim"], m["_tolsel"] = sel, tolsel


# ------------------------------------------------------------------------------------------------- peak witnesses
UNWITNESSED = "no co-located binary spectrum of both paths: the tolerance is not applied, the field must be identical"
WITNESS_SOURCE = "hot.AC2 of each path at the computational points (block output on the frame COMPGRID)"


def _tie(nterm):
    """Relative margin below which two bin energies are not ordered by a REAL*4 sum of nterm terms (the axis of the
    hotfile is sigma / 2 pi, so the witness sum is not bit for bit the one of the run): both bins are admitted."""
    return 4.0 * (nterm + 2) * 2.0 ** -24


def spectral_peaks(ac, freq, dirs):
    """Peak witnesses of every point of a co-located binary spectrum (hot.AC2 (mdc, msc, points), hot.freq [Hz],
    hot.dir [deg]) as SWAN's output routine finds them, REAL*4 and serial order (swanout1.ftn:3754-3860):
      types 12 / 53   ETD(is) = sum_id SPCSIG(is)*ACLOC(id,is)*DDIR; ISIGM = first IS with ETD > EMAX (EMAX from 0);
                      type 53 also uses EMAXD = ETD(ISIGM-1) and EMAXU = ETD(ISIGM+1);
      type 14         ETF(id) = sum_is=2..MSC DS*(E1+E2); IDIRM = first ID with ETF > EMAX.
    Returns per point: fidx / didx (0-based winner, -1 = no bin above 0), falt / dalt (the runner-up), ftop / fsecond /
    fmargin and dtop / dsecond / dmargin (top-two energies and their relative margin), etd (points, msc)."""
    mdc, msc, npnt = ac.shape
    sig = (PI2_F32 * np.asarray(freq, F32).ravel()).astype(F32)
    d = np.asarray(dirs, np.float64).ravel()
    ddir = F32(np.radians(abs(d[1] - d[0]))) if d.size > 1 else F32(1.0)
    w = {"sigma": sig, "n": npnt, "msc": msc, "mdc": mdc, "etd": np.zeros((npnt, msc)), "nonfinite": 0}
    for tag in "fd":
        w[tag + "idx"], w[tag + "alt"] = np.full(npnt, -1, np.int64), np.full(npnt, -1, np.int64)
        w[tag + "top"], w[tag + "second"], w[tag + "margin"] = np.zeros(npnt), np.zeros(npnt), np.full(npnt, np.inf)
    dsg = (sig[1:] - sig[:-1]).astype(F32)
    step = max(1, CHUNK // (mdc * msc))
    for p in range(0, npnt, step):
        with np.errstate(invalid="ignore", over="ignore"):
            a = np.asarray(ac[:, :, p:p + step], F32).transpose(2, 1, 0)                 # (point, is, id)
            e = (sig[None, :, None] * a).astype(F32)                                     # SPCSIG(IS)*ACLOC(ID,IS)
            etd = np.add.accumulate((e * ddir).astype(F32), axis=2, dtype=F32)[:, :, -1]
            if msc > 1:
                tf = (dsg[None, :, None] * (e[:, :-1, :] + e[:, 1:, :]).astype(F32)).astype(F32)
                etf = np.add.accumulate(tf, axis=1, dtype=F32)[:, -1, :]
            else:
                etf = np.zeros((a.shape[0], mdc), F32)
        sl, r = slice(p, p + a.shape[0]), np.arange(a.shape[0])
        w["etd"][sl] = etd
        for tag, en in (("f", etd), ("d", etf)):
            x = en.astype(np.float64)
            w["nonfinite"] += int((~np.isfinite(x)).any(axis=1).sum())
            x = np.where(np.isfinite(x), x, -np.inf)
            k = np.argmax(x, axis=1)                                                     # first maximum = SWAN's strict >
            top = x[r, k]
            rest = x.copy()
            rest[r, k] = -np.inf
            k2 = np.argmax(rest, axis=1)
            sec = rest[r, k2]
            has = top > 0
            w[tag + "idx"][sl], w[tag + "alt"][sl] = np.where(has, k, -1), np.where(has & np.isfinite(sec), k2, np.where(has, k, -1))
            w[tag + "top"][sl], w[tag + "second"][sl] = np.where(has, top, 0.0), np.where(has & np.isfinite(sec), sec, 0.0)
            with np.errstate(invalid="ignore"):
                w[tag + "margin"][sl] = np.where(has & np.isfinite(sec), (top - sec) / np.where(has, top, 1.0), np.inf)
    return w


def _witness_summary(w, tag, tie):
    """Top-two energies of the peak search at the most marginal point of one path."""
    mar = w[tag + "margin"]
    out = {"n_points": int(w["n"]), "n_no_peak": int((w[tag + "idx"] < 0).sum()), "tie_margin_roundoff": tie,
           "n_ties_within_roundoff": int((mar <= tie).sum()), "n_exact_ties": int((mar == 0).sum())}
    if w["n"] and np.isfinite(mar).any():
        i = int(np.argmin(mar))
        out.update(min_relative_margin=float(mar[i]), point=i + 1, winner=int(w[tag + "idx"][i]) + 1, runner_up=int(w[tag + "alt"][i]) + 1,
                   top=float(w[tag + "top"][i]), second=float(w[tag + "second"][i]))
    return out


def _ambiguous(ctx, wr, wc, tag, tie, has, neq, p, loc, rr, cc):
    """Points whose winner is not decided by the reconstruction (critic review 2026-12-06, pass 2, finding 3).
    Within the round-off band of the witness sums (relative top-two margin <= tie, exact ties included) the witness
    cannot tell which bin SWAN's strict `>` elected (the hotfile axis is sigma / 2 pi, the run's sums are not
    reproduced bit for bit), so neither path may choose: such a point is admitted only when the candidate's spectrum
    at that point is bit-identical to the reference's (same axes) AND the delivered value is identical, i.e. the
    candidate delivers exactly the oracle's answer for exactly the oracle's spectrum.  Otherwise `peak-ambiguous`
    (fail closed) until the paths record their winning index / top-two / three-bin operands (not delivered today)."""
    amb = has & ((wr[tag + "margin"][p] <= tie) | (wc[tag + "margin"][p] <= tie))
    same = ctx.same_spectrum()[p] if ctx is not None else np.zeros(p.shape, bool)
    bad = amb & ~(same & ~neq)
    out = {"tie_margin_roundoff": tie, "n_ambiguous": int(amb.sum()), "n_ambiguous_identical": int((amb & ~bad).sum()),
           "n_ambiguous_unresolved": int(bad.sum()),
           "rule": "a winner inside the round-off band of the witness (exact ties included) is admitted only for a bit-identical spectrum "
                   "and an identical delivered value; otherwise fail closed until the winning index / top-two / three-bin operands are recorded"}
    if bad.any():
        i = int(np.flatnonzero(bad)[0])
        j = int(p[i])
        out["first"] = {"loc": loc(i), "ref": float(rr[i]), "cand": float(cc[i]), "point": j + 1,
                        "reference": {"winner": int(wr[tag + "idx"][j]) + 1, "runner_up": int(wr[tag + "alt"][j]) + 1,
                                      "top": float(wr[tag + "top"][j]), "second": float(wr[tag + "second"][j]), "margin": float(wr[tag + "margin"][j])},
                        "candidate": {"winner": int(wc[tag + "idx"][j]) + 1, "runner_up": int(wc[tag + "alt"][j]) + 1,
                                      "top": float(wc[tag + "top"][j]), "second": float(wc[tag + "second"][j]), "margin": float(wc[tag + "margin"][j])},
                        "same_spectrum": bool(same[i])}
    return out


def period_expected(w, k, fit, p=None):
    """What types 12 / 53 deliver at a point whose winning bin is k (0-based array, -1 = none), from the witness:
    branch 0 = exception value (no peak; type 53 also at the last bin), 1 = the bin period 2 pi / sigma(k) (type 12;
    type 53 at ISIGM = 1 or for a non-concave fit, A >= 0), 2 = the vertex of the parabola through three bins
    (swanout1.ftn:3796-3814), 3 = fit or bin period (the sign of A is not decided within the round-off of the sums).
    p: the witness point of every element of k (default: element i = point i).
    Returns (branch, bin period, lowest and highest fitted period over the round-off box of the three energies)."""
    sig = w["sigma"].astype(np.float64)
    msc, n = sig.size, k.size
    pi2 = float(PI2_F32)
    kc = np.clip(k, 0, msc - 1)
    tbin = (PI2_F32 / w["sigma"][kc]).astype(np.float64)
    nan = np.full(n, np.nan)
    if not fit:
        return np.where(k >= 0, 1, 0), tbin, nan, nan
    branch = np.where(k < 0, 0, np.where(k == 0, 1, 0))
    lo, hi = nan.copy(), nan.copy()
    inter = (k > 0) & (k < msc - 1)
    if msc >= 3 and inter.any():
        ki = np.clip(k, 1, msc - 2)
        r = np.arange(n) if p is None else p
        E1, E3, E2 = w["etd"][r, ki - 1], w["etd"][r, ki], w["etd"][r, ki + 1]
        S1, S3, S2 = sig[ki - 1], sig[ki], sig[ki + 1]
        eps = _tie(w["mdc"])
        amin, amax = np.full(n, np.inf), np.full(n, -np.inf)
        tmin, tmax = np.full(n, np.inf), np.full(n, -np.inf)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            for s1 in (1 - eps, 1 + eps):
                for s2 in (1 - eps, 1 + eps):
                    for s3 in (1 - eps, 1 + eps):
                        e1, e2, e3 = E1 * s1, E2 * s2, E3 * s3
                        P, Q = S1 + S2, (e1 - e2) / (S1 - S2)
                        R, T = S1 + S3, (e1 - e3) / (S1 - S3)
                        A = (T - Q) / (R - P)
                        tp = pi2 / ((-Q + P * A) / (2.0 * A))
                        amin, amax = np.minimum(amin, A), np.maximum(amax, A)
                        neg = (A < 0) & np.isfinite(tp)
                        tmin, tmax = np.where(neg, np.minimum(tmin, tp), tmin), np.where(neg, np.maximum(tmax, tp), tmax)
        b = np.where(amax < 0, 2, np.where(amin >= 0, 1, 3))
        branch = np.where(inter, b, branch)
        lo, hi = np.where(inter & (b != 1), tmin, np.nan), np.where(inter & (b != 1), tmax, np.nan)
    return branch, tbin, lo, hi


def _period_match(val, ex):
    """1 = the delivered period is the bin period of the witness, 2 = it is the witness's fitted period, 0 = neither."""
    branch, tbin, lo, hi = ex
    s = WITNESS_ULP * ulp32(val)
    with np.errstate(invalid="ignore"):
        onbin = np.isin(branch, (1, 3)) & (np.abs(val - tbin) <= WITNESS_ULP * ulp32(tbin))
        onfit = np.isin(branch, (2, 3)) & (val >= lo - s) & (val <= hi + s)
    return np.where(onbin, 1, np.where(onfit, 2, 0))


def _peak_period(ref, t, rr, cc, ok, neq, m, ctx, W):
    """RTP (IVTYPE 12): 2 pi / sigma of the first strict maximum; TPS (IVTYPE 53): bin period for ISIGM = 1 or a
    non-concave fit, the vertex of the parabola through three bins, the exception value for no peak or the last bin
    (swanout1.ftn:3754-3824).  Winner, branch and three-bin values come from the co-located binary spectrum of EACH
    path (never from the delivered value): the delivered value must agree with its own witness, and both paths must
    have the same winner and branch.  Without the witness the field must be identical."""
    cls = t["class"]
    fit = cls == "peak_fit"
    pk = {"index": "ISIGM", "n_valid": int(ok.sum())}
    m["peak"] = pk
    pos = ok & (rr > 0) & (cc > 0)
    pk["n_nonpositive"] = int((ok & ~pos).sum())
    if (ok & ~pos).any():
        m["fatal"].append("period-not-positive")
        return
    loc = lambda i: _loc(i, ref.shape, ref.meta, ref.kind)
    wr, wc, pt, why = (None, None, None, "no-context") if ctx is None else ctx.witness(ref)
    if wr is None:
        pk.update(witness={"available": False, "why": why, "rule": UNWITNESSED}, n_witnessed=0, n_unwitnessed=int(ok.sum()),
                  n_unwitnessed_differing=int(neq.sum()))
        if neq.any():
            i = int(np.flatnonzero(neq)[0])
            pk.update(loc=loc(i), ref=float(rr[i]), cand=float(cc[i]))
        m["_tolsel"] = ok & False                  # no witness: identity demanded
        return
    tie = _tie(wr["mdc"])
    has, stray, p = ok & (pt >= 0), ok & (pt < 0), np.where(pt >= 0, pt, 0)
    m["_tolsel"] = has
    with np.errstate(invalid="ignore", divide="ignore"):
        de = np.where(ok, np.abs(cc - rr), 0.0)
        ulps = de / ulp32(rr)
    got = {}
    for side, w, x in (("reference", wr, rr), ("candidate", wc, cc)):
        k1 = w["fidx"][p]
        k2 = np.where(w["fmargin"][p] <= tie, w["falt"][p], k1)
        ex1 = period_expected(w, k1, fit, p)
        b1, b2 = _period_match(x, ex1), _period_match(x, period_expected(w, k2, fit, p))
        br, kk = np.where(b1 > 0, b1, b2), np.where(b1 > 0, k1, k2)
        bad = has & (br == 0)                       # also: a valid value where the witness has no peak / the last bin
        got[side] = (kk, br, bad, k1)
        pk[side] = {"n_inconsistent_with_own_witness": int(bad.sum()), "witness": _witness_summary(w, "f", tie)}
        if fit:
            pk[side]["branches"] = {"exception_value": int((has & (ex1[0] == 0)).sum()), "bin_period": int((has & (br == 1)).sum()),
                                    "three_bin_fit": int((has & (br == 2)).sum())}
        if bad.any():
            i = int(np.flatnonzero(bad)[0])
            j = int(np.clip(k1[i], 0, w["msc"] - 1))
            pk[side]["first"] = {"loc": loc(i), "delivered": float(x[i]), "witness_bin": int(k1[i]) + 1, "witness_branch": int(ex1[0][i]),
                                 "bin_period": float(ex1[1][i]), "fit_low": None if np.isnan(ex1[2][i]) else float(ex1[2][i]),
                                 "fit_high": None if np.isnan(ex1[3][i]) else float(ex1[3][i]),
                                 "three_bins": [float(v) for v in w["etd"][p[i], max(j - 1, 0):j + 2]]}
    (kr, br, badr, kr1), (kc, bc, badc, kc1) = got["reference"], got["candidate"]
    good = has & ~badr & ~badc
    other = (good & (kr != kc)) | (has & ~good & (kr1 != kc1))
    branch = good & (br != bc)
    pk.update(witness={"available": True, "source": WITNESS_SOURCE}, n_witnessed=int(has.sum()), n_unwitnessed=int(stray.sum()),
              n_unwitnessed_differing=int((stray & neq).sum()), n_other_bin=int(other.sum()), n_branch_differs=int(branch.sum()))
    pk["ambiguous"] = _ambiguous(ctx, wr, wc, "f", tie, has, neq, p, loc, rr, cc)
    for key, sel, ka, kb in (("index", other, kr1, kc1), ("branch", branch, kr, kc)):
        if sel.any():
            i = int(np.flatnonzero(sel)[0])
            pk["first_" + key] = {"loc": loc(i), "ref": float(rr[i]), "cand": float(cc[i]), "ref_bin": int(ka[i]) + 1, "cand_bin": int(kb[i]) + 1}
    if fit:
        fsel, bsel = good & (br == 2) & (bc == 2), good & (br == 1) & (bc == 1)
        pk.update(max_rel_fit=W(de / np.where(fsel, np.abs(rr), 1.0), fsel), max_value_ulp32_bin=W(ulps, bsel))
    else:
        pk["max_value_ulp32"] = W(ulps, has)


# ---------------------------------------------------------------------------------------------- convergence updates
def _eq_sentinel(x):
    """SWAN EQREAL(x, 1.E-20) (ocpmix.ftn): true iff |x - 1.E-20| <= TINY(REAL*4)."""
    return np.abs(x.astype(np.float64) - np.float64(F32(1e-20))) <= TINY_F32


def hs_tm_serial(ac2, sig, frintf, ddir, mean_sigma=False):
    """Hs and Tm (or mean sigma) of every point in SWAN's serial order and REAL*4 (swancom1.ftn SWSTPC 9797-9820,
    SwanConvStopc.ftn90 166-190): moments summed IS outer, ID inner, then * FRINTF * DDIR."""
    ac2 = np.asarray(ac2)
    s = np.asarray(sig, F32).ravel()
    s2 = (s * s).astype(F32)
    npnt = ac2.shape[2]
    hs, tm = np.empty(npnt, F32), np.empty(npnt, F32)
    step = max(1, CHUNK // (ac2.shape[0] * ac2.shape[1]))
    for p in range(0, npnt, step):
        a = np.asarray(ac2[:, :, p:p + step], F32).transpose(2, 1, 0)             # (point, is, id)
        fact = (s2[None, :, None] * a).astype(F32)
        f3 = (fact * s[None, :, None]).astype(F32)
        k = a.shape[0]
        m0 = np.add.accumulate(fact.reshape(k, -1), axis=1, dtype=F32)[:, -1]
        m1 = np.add.accumulate(f3.reshape(k, -1), axis=1, dtype=F32)[:, -1]
        m0 = ((m0 * F32(frintf)).astype(F32) * F32(ddir)).astype(F32)
        m1 = ((m1 * F32(frintf)).astype(F32) * F32(ddir)).astype(F32)
        with np.errstate(divide="ignore", invalid="ignore"):
            h = np.maximum(F32(1e-20), (F32(4.0) * np.sqrt(np.where(m0 > 0, m0, 0).astype(F32))).astype(F32))
            hs[p:p + step] = np.where(m0 > 0, h, F32(1e-20))
            if mean_sigma:
                tt = np.maximum(F32(1e-20), (m1 / m0).astype(F32))
                tm[p:p + step] = np.where(m0 > 0, tt, F32(1e-20))
            else:
                tt = np.maximum(F32(1e-20), (PI2_F32 * (m0 / m1).astype(F32)).astype(F32))
                tm[p:p + step] = np.where(m1 > 0, tt, F32(1e-20))
    return hs, tm


def _history(ds, name, col, kind):
    """Operands and independent evaluation of a stored convergence update of one path.

    Structured (swancom1.ftn SWSTPC 9774-9872 / SACCUR 4700-4829): the path's own history records
    iter.HSAC1/HSAC2 (m) and iter.SACC1/SACC2 (mean sigma) are the pinned FP32 operands,
        DELHS = |HSACC2 - HSACC1|,  DELTM = |PI2/SACC2 - PI2/SACC1|  (0 if either sigma is the 1.E-20 sentinel),
    on wet points (DEP2 > DEPMIN); a dry point is 0 under SWSTPC and unassigned under SACCUR.  The evaluation is
    bitwise.  Unstructured (SwanConvStopc.ftn90 143-198), DELHS = |hscurr - hsprev|, DELTM = |tmcurr - tmprev| in
    REAL*4: the operands are the captured records iter.HSCURR / HSPREV / TMCURR / TMPREV of the path when it has
    them, else they are evaluated from the path's own iter.AC2 of this and the previous iteration in SWAN's serial
    order and REAL*4 (hs_tm_serial; SwanConvStopc.ftn90:166-190).  Either way the stored update must equal the
    evaluation BIT FOR BIT: there is no summation slack (critic review 2026-12-06: a slack of 1156 terms x 2^-23
    x 3.2 m = 4e-4 m passed a zeroed update of 1.9e-6 m).  [M] the serial-order evaluation reproduces the stored
    words of the serial oracle and of the FMA twin on f32harin: 0 of 89,415 words differ, each.  A path whose
    arithmetic cannot be reproduced from its own AC2 must capture its operands."""
    tag = "COMPDA." + col

    def get(nm):
        """Record of this dataset; a history record carries the sweep after which it was written in its key
        (iter.HSAC2[iter=1,sweep=4]): exactly one record of the same iteration is accepted."""
        if nm in ds:
            return np.asarray(ds[nm].data())
        if nm.endswith("]"):
            hits = [k for k in ds if k.startswith(nm[:-1] + ",")]
            if len(hits) == 1:
                return np.asarray(ds[hits[0]].data())
        return None
    rel = lambda nm: name.replace(tag, nm)
    stored = np.ravel(np.asarray(ds[name].data())).astype(F32)
    n = stored.size
    sm = re.search(r"solve=(\d+)", name)
    sfx = f"[solve={sm.group(1)}]" if sm else ""
    scal, dp = get("solve.scalars" + sfx), get(rel("COMPDA.JDP2"))
    if scal is None or dp is None:
        return {"error": "depth-or-scalars-missing"}
    scal = np.ravel(scal)
    depmin, ddir, frintf = F32(scal[0]), F32(scal[1]), F32(scal[2])
    wet = np.ravel(dp).astype(F32) > depmin
    pn = get(rel("pnums"))
    stopc = None if pn is None or np.ravel(pn).size < 21 else float(np.ravel(pn)[20])
    dhabs = None if pn is None or np.ravel(pn).size < 2 else float(np.ravel(pn)[1])      # PNUMS(2) = DHABS (swancom1.ftn:9874-9875 HSABS.LE.PNUMS(2))
    h = {"stored": stored, "wet": wet, "stopc": stopc, "dhabs": dhabs}
    cur, prv = get(rel("HSAC2" if kind == "H" else "SACC2")), get(rel("HSAC1" if kind == "H" else "SACC1"))
    check = np.ones(n, bool)
    if cur is not None and prv is not None:
        cur, prv = np.ravel(cur).astype(F32), np.ravel(prv).astype(F32)
        check[0] = False                           # slot 1 of a structured grid is no grid point (never visited)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            if kind == "H":
                ev = np.abs(cur - prv).astype(F32)
                sent = np.zeros(n, bool)
                x_cur, x_prv = cur.astype(np.float64), prv.astype(np.float64)
            else:
                sent = _eq_sentinel(cur) | _eq_sentinel(prv)
                tc, tp = (PI2_F32 / cur).astype(F32), (PI2_F32 / prv).astype(F32)
                ev = np.where(sent, F32(0.0), np.abs(tc - tp).astype(F32)).astype(F32)
                x_cur, x_prv = tc.astype(np.float64), tp.astype(np.float64)
        if stopc == 1.0:
            expect = np.where(wet, ev, F32(0.0)).astype(F32)
        else:                                      # SACCUR assigns wet points only
            expect, check = ev, check & wet
        bad = check & (expect.view(np.uint32) != stored.view(np.uint32))
        h.update(evaluation="bitwise on the path's own history records (iter.HSAC*/SACC*)", sentinel=sent & wet)
    else:
        ucur, uprv = get(rel("HSCURR" if kind == "H" else "TMCURR")), get(rel("HSPREV" if kind == "H" else "TMPREV"))
        if ucur is not None and uprv is not None:
            c32, p32 = np.ravel(ucur).astype(F32), np.ravel(uprv).astype(F32)
            how = "bitwise on the path's captured operands (iter.HSCURR / HSPREV / TMCURR / TMPREV)"
        else:
            ac = get(rel("AC2"))
            sig = get("solve.SPCSIG" + sfx)
            im = re.search(r"iter=(\d+)", name)
            if ac is None or sig is None or im is None or ac.ndim != 3:
                return {"error": "history-missing"}
            it = int(im.group(1))
            hc, tc = hs_tm_serial(ac, sig, frintf, ddir)
            hc, tc = np.where(wet, hc, F32(1e-20)), np.where(wet, tc, F32(1e-20))      # inactive vertex: 1.E-20
            if it == 1:
                hp, tp = np.full(n, F32(1e-20)), np.full(n, F32(1e-20))                # hscurr = tmcurr = 0 before iteration 1
            else:
                prev_name = re.sub(r"iter=\d+", f"iter={it - 1}", name)
                acp, dpp = get(prev_name.replace(tag, "AC2")), get(prev_name.replace(tag, "COMPDA.JDP2"))
                if acp is None or dpp is None:
                    return {"error": "history-missing"}
                wp = np.ravel(dpp).astype(F32) > depmin
                hp, tp = hs_tm_serial(acp, sig, frintf, ddir)
                hp = np.maximum(F32(1e-20), np.where(wp, hp, F32(1e-20)))
                tp = np.maximum(F32(1e-20), np.where(wp, tp, F32(1e-20)))
            c32, p32 = ((hc, hp) if kind == "H" else (tc, tp))
            c32, p32 = c32.astype(F32), p32.astype(F32)
            how = ("bitwise: serial-order REAL*4 evaluation from the path's own iter.AC2 (no history record; "
                   "SwanConvStopc.ftn90:166-190), zero slack")
        x_cur, x_prv = c32.astype(np.float64), p32.astype(np.float64)
        expect = np.where(wet, np.abs(c32 - p32).astype(F32), F32(0.0)).astype(F32)    # hsabs = abs(hscurr - hsprev), REAL*4
        bad = check & (expect.view(np.uint32) != stored.view(np.uint32))
        sent = np.zeros(n, bool)
        h.update(evaluation=how, sentinel=sent)
    h.update(check=check, bad=bad, expect=expect, x_cur=x_cur, x_prv=x_prv)
    return h


def _measure_convergence(ref, cand, t, m, ctx):
    kind = t["kind"]
    col = "JDHS" if kind == "H" else "JDTM"
    out = {"kind": kind, "unit": "m" if kind == "H" else "s", "column": col}
    m["convergence_delta"] = out
    if ctx is None or ("COMPDA." + col) not in ref.name:
        m["fatal"].append("history-missing")
        return
    hr, hc = _history(ctx.ref, ref.name, col, kind), _history(ctx.cand, ref.name, col, kind)
    for side, h in (("reference", hr), ("candidate", hc)):
        if "error" in h:
            m["fatal"].append(f"{h['error']}-{side}")
    if m["fatal"]:
        return
    shape, meta = ref.shape, ref.meta
    out["evaluation"] = hr["evaluation"]
    out["stop_criterion_pnums21"] = hr["stopc"]
    for side, h in (("reference", hr), ("candidate", hc)):
        nb = int(h["bad"].sum())
        o = {"n_checked": int(h["check"].sum()), "n_inconsistent": nb, "n_positive": int((h["stored"] > 0).sum()),
             "n_wet": int(h["wet"].sum()), "n_sentinel_zero": int(h["sentinel"].sum())}
        if nb:
            i = int(np.flatnonzero(h["bad"])[0])
            o["first"] = {"loc": _loc(i, shape, meta, ref.kind), "stored": float(h["stored"][i]), "evaluated": float(h["expect"][i]),
                          "curr": float(h["x_cur"][i]), "prev": float(h["x_prv"][i])}
        out[side] = o
    out["n_dry_rule_differs"] = int((hr["wet"] != hc["wet"]).sum())
    out["n_sentinel_rule_differs"] = int((hr["sentinel"] != hc["sentinel"]).sum())
    # against the oracle: |d| <= b(prev) + b(curr) + roundoff, b(x) = min(abs_cap_hist, rel_hist |x_ref|)
    # [, max(that, abs_floor_pnums2_frac * PNUMS(2))]: the low-energy floor F_stopc pre-registered by lane m1b-roi-ratify
    # (tests/tolerances/fresh_twins/preregistration.json jdhs_trace.candidate_floor_forms) and adopted by lane
    # m1b-swgcmp-followup: one part in a thousand of the absolute stop criterion DHABS per history value.  SWSTPC tests
    # HSABS = |HS2 - HS1| <= PNUMS(2) (swancom1.ftn:9853, 9874-9878); an error of 1e-3 DHABS per history value cannot move that
    # predicate unless HSABS lies within 2e-3 DHABS of the threshold (iter.conv stays EXACT: a flip still fails).  The
    # stored update must still equal the path's own evaluation bit for bit (update-inconsistent), which is what kills a
    # zeroed or stale update below the floor.  Both paths must run with the same DHABS.
    floor = 0.0
    if "abs_floor_pnums2_frac" in t:
        if hr["dhabs"] is None or hc["dhabs"] is None:
            m["fatal"].append("pnums-missing")                        # the floor needs PNUMS(2) of both paths
            return
        if np.float32(hr["dhabs"]) != np.float32(hc["dhabs"]) or not np.isfinite(hr["dhabs"]) or hr["dhabs"] < 0:
            m["fatal"].append("pnums-differ")                         # another stop criterion is another run
            return
        floor = t["abs_floor_pnums2_frac"] * hr["dhabs"]
        out["floor"] = {"abs_floor_pnums2_frac": t["abs_floor_pnums2_frac"], "dhabs": hr["dhabs"], "floor": floor}
    sel = hr["check"] & hc["check"]
    d = np.abs(hc["stored"].astype(np.float64) - hr["stored"].astype(np.float64))
    with np.errstate(invalid="ignore", over="ignore"):
        fin = lambda x: np.where(np.isfinite(x), np.abs(x), np.inf)
        b = np.maximum(np.minimum(t["abs_cap_hist"], t["rel_hist"] * fin(hr["x_prv"])), floor) + \
            np.maximum(np.minimum(t["abs_cap_hist"], t["rel_hist"] * fin(hr["x_cur"])), floor)
        mag = np.maximum(np.where(np.isfinite(hr["x_cur"]), np.abs(hr["x_cur"]), 0.0), np.where(np.isfinite(hr["x_prv"]), np.abs(hr["x_prv"]), 0.0))
        ro = t["roundoff_ulp32"] * ulp32(np.minimum(mag, 1e30))
        de = np.maximum(d - ro, 0.0)
        ratio = np.where(b > 0, de / np.where(b > 0, b, 1.0), np.where(de > 0, np.inf, 0.0))
    w = _worst(ratio, sel, shape, meta, ref.kind, hr["stored"], hc["stored"])
    if "loc" in w:
        i = int(np.argmax(np.where(sel, ratio, -np.inf)))
        w.update(abs_error=float(d[i]), budget=float(b[i]), roundoff=float(ro[i]), curr_ref=float(hr["x_cur"][i]), prev_ref=float(hr["x_prv"][i]))
    out["max_error_over_budget"] = w
    out["budget"] = (f"min({t['abs_cap_hist']}, {t['rel_hist']}*|prev_ref|) + min({t['abs_cap_hist']}, {t['rel_hist']}*|curr_ref|) + {t['roundoff_ulp32']} ulp32"
                     if not floor else
                     f"max(min({t['abs_cap_hist']}, {t['rel_hist']}*|prev_ref|), {floor:.9g}) + max(min({t['abs_cap_hist']}, {t['rel_hist']}*|curr_ref|), "
                     f"{floor:.9g}) + {t['roundoff_ulp32']} ulp32 (floor = {t['abs_floor_pnums2_frac']} PNUMS(2))")


# -------------------------------------------------------------------------------------------------------- judgement
def _exceeds(v, bound):
    """True unless v <= bound holds: a NaN metric never passes."""
    return not (v <= bound)


def judge(m, tol=None, ctx=None, phys=None):
    """Apply one tolerance entry to the metrics of `measure`.  Returns (verdict, reasons).
    phys: the row whose physical bounds (min / max / range) apply; default = tol (see `measure`)."""
    tol = tol or EXACT
    phys = tol if phys is None else phys
    reasons = list(m["fatal"])
    cls = tol.get("class", "exact")
    if cls == "skip":
        return "FAIL", reasons + ["skip-not-allowed"]
    if reasons:
        return "FAIL", reasons
    if "quantity" in tol:                                              # the rule is bound to a quantity
        q = m.get("quantity")
        if q is None:
            reasons.append("untyped-field")
        elif q.get("id") != tol["quantity"]["id"]:
            reasons.append("quantity-mismatch")
    if "unit" in tol and m.get("quantity") is not None and m["quantity"].get("unit") != tol["unit"]:
        reasons.append("unit-mismatch")
    if "formats" in tol and m.get("format") not in tol["formats"]:
        reasons.append("format-not-registered")
    V = lambda key: m[key]["value"]
    if cls == "exact" or m["kind"] in ("int", "text", "bytes"):
        if not m.get("identical", False):
            reasons.append("differs")
    elif cls == "real":
        if _exceeds(V("max_rel_energetic"), tol["rel"]):
            reasons.append("rel")
        if "abs_calm_ulp32" in tol:
            if _exceeds(V("max_calm_over_allowed"), 1.0):
                reasons.append("calm")
        elif "max_calm_over_monotone_allowed" in m:                  # monotone calm allowance (L0174), real-kind fields
            if _exceeds(V("max_calm_over_monotone_allowed"), 1.0):
                reasons.append("calm")
        elif _exceeds(V("max_calm_abs_over_peak"), tol["abs_calm_frac"]):
            reasons.append("calm")                                    # spectrum-kind field under a real row / zero peak:
                                                                      # the former floor (never looser than the monotone one)
        if m["ref_peak"] == 0 and _exceeds(V("max_abs"), 0.0):
            reasons.append("zero-peak")                               # all defined reference values are 0: exact
        if "abs_error_max" in tol and _exceeds(V("max_abs_judged"), tol["abs_error_max"]):
            reasons.append("abs-error-max")
    elif cls == "bounded":
        if _exceeds(V("max_over_allowed"), 1.0):
            reasons.append("bounded")
        em = m.get("energy_mask")
        if em is not None and em.get("n_compared", 0) == 0:          # masked like a direction: an energetic fixture compares something
            fx = ctx.fixture() if ctx is not None else None
            if not (fx or {}).get("all_calm"):
                reasons.append("no-compared-points")
            elif em.get("mask", {}).get("n_selected_in_candidate", 0) != 0:
                reasons.append("all-calm-mask-differs")
    elif cls == "absolute":
        if _exceeds(V("max_abs_judged"), tol["abs"]):
            reasons.append("abs")
        ax = m.get("axis", {})
        if tol.get("ordered") and not ax.get("same_order"):
            reasons.append("axis-order")
        if tol.get("half_spacing_cap") and not (ax.get("min_spacing") is not None and tol["abs"] < 0.5 * ax["min_spacing"]):
            reasons.append("abs-not-below-half-spacing")
    elif cls in ("circular", "peak_dir"):
        circ = m.get("circular")
        if circ is None or "value" not in circ:
            reasons.append("no-circular-metric")
        else:
            if _exceeds(circ["value"], tol["abs"]):
                reasons.append("circular")
            if circ.get("resultant", {}).get("n_unwitnessed_differing"):
                reasons.append("unwitnessed-direction")              # unwitnessed resultant: identical or fail
            if _exceeds(circ.get("vanishing", {}).get("value", 0.0), 1.0):
                reasons.append("vanishing-resultant")                # FF_ref |d| > resultant_min * abs below resultant_min
            if circ["n_compared"] == 0:
                fx = ctx.fixture() if ctx is not None else None
                if not (fx or {}).get("all_calm"):
                    reasons.append("no-compared-points")              # an energetic fixture must compare something
                elif circ.get("mask", {}).get("n_selected_in_candidate", 0) != 0:
                    reasons.append("all-calm-mask-differs")
            if cls == "peak_dir":
                pi = circ.get("peak_index")
                if pi is None:
                    reasons.append("no-peak-index")
                else:
                    reasons += _witness_reasons(pi)
                    if pi.get("abs_below_half_spacing") is False:
                        reasons.append("abs-not-below-half-spacing")
    elif cls in ("peak_bin", "peak_fit"):
        pk = m.get("peak")
        if pk is None or "witness" not in pk:
            reasons.append("no-peak-metric")
        else:
            reasons += _witness_reasons(pk)
            if pk["witness"]["available"]:
                if pk["n_branch_differs"]:
                    reasons.append("peak-branch")
                if cls == "peak_bin":
                    if _exceeds(pk["max_value_ulp32"]["value"], tol["value_ulp32"]):
                        reasons.append("peak-value")
                else:
                    if _exceeds(pk["max_rel_fit"]["value"], tol["rel"]):
                        reasons.append("rel")
                    if _exceeds(pk["max_value_ulp32_bin"]["value"], tol["value_ulp32"]):
                        reasons.append("peak-value")
    elif cls == "spectrum":
        if m["kind"] != "spectrum" or "integrated" not in m:
            reasons.append("no-integrated-metrics")
        else:
            if "rank" in tol and len(m["shape"]) != tol["rank"]:
                reasons.append("record-shape-not-registered")
            if _exceeds(V("max_rel_energetic"), tol["rel"]):
                reasons.append("rel")
            if _exceeds(V("max_calm_abs_over_peak"), tol["abs_calm_frac"]):
                reasons.append("calm")
            if m["ref_peak"] == 0 and _exceeds(V("max_abs"), 0.0):
                reasons.append("zero-peak")
            g = m["integrated"]
            for key, name in (("m0_rel", "m0_rel"), ("m0_calm_abs_frac", "m0_calm_abs_over_peak"),
                              ("action_rel", "action_rel"), ("dir_deg", "mean_dir_deg"),
                              ("point_energy_l1_rel_max", "point_energy_l1_rel")):
                if _exceeds(g[name]["value"], tol[key]):
                    reasons.append(key)
            if m["zero_points"]["n_points_nonzero_in_candidate"]:
                reasons.append("zero-point")                          # dry / zero-input spectrum must stay exactly zero
            if m["negative_action"]["n_ref"] == 0 and m["negative_action"]["n_cand"] > 0:
                reasons.append("negative-action")
    elif cls == "convergence_delta":
        cd = m.get("convergence_delta", {})
        if "max_error_over_budget" not in cd:
            reasons.append("no-convergence-metric")
        else:
            if cd["reference"]["n_inconsistent"]:
                reasons.append("reference-history-inconsistent")     # the rule does not reproduce the oracle: fail closed
            if cd["candidate"]["n_inconsistent"]:
                reasons.append("update-inconsistent")
            if cd["n_dry_rule_differs"] or cd["n_sentinel_rule_differs"]:
                reasons.append("dry-sentinel-rule")
            if _exceeds(cd["max_error_over_budget"]["value"], 1.0):
                reasons.append("delta")
    else:
        reasons.append("unknown-tolerance-class")
    if reasons and cls != "exact" and m.get("text_quantum", {}).get("only_last_digit"):
        reasons.append("needs-binary-evidence")                       # every difference is one last printed digit: the limit is finer than the output
    reasons += physical(m, phys)
    return ("FAIL" if reasons else "PASS"), reasons


def physical(m, row):
    """Physical bounds of the registered row on raw, validated values: min / max on the candidate, the range of every
    valid angle of both paths.  They hold under every mode (prod, strict, strict diagnostic) and for identical fields."""
    reasons = []
    if m.get("kind") not in ("real", "spectrum"):
        return reasons
    if "min" in row or "max" in row:                                  # independent physical bound on the candidate
        lo, hi = m.get("cand_min"), m.get("cand_max")                 # over validated, defined, finite values only
        m["bounds"] = {"min": row.get("min"), "max": row.get("max"), "cand_min": lo, "cand_max": hi, "n_valid": m.get("n_valid", 0)}
        iv = m.get("cand_raw_interval")
        if iv is not None and lo is not None:
            # formatted output (lane m1b-swgcmp-followup, F1_FRESH_TWINS.md section 2 trap 2): a printed number v with least
            # printed digit q is the raw value rounded to q, so the raw value lies in [v - q/2, v + q/2].  The bound is
            # violated only if NO raw value behind the printed text can satisfy it: v - q/2 > max or v + q/2 < min.  The
            # pinned oracle prints Dspr = sqrt(2) 180/pi = 81.0284685 as 81.0285 (F4): that text is consistent with the bound.
            # Binary values have no print interval and keep the raw test.  A value one quantum beyond the bound still fails.
            lo, hi = iv["min_of_upper"], iv["max_of_lower"]
            m["bounds"].update(cand_raw_min_upper=lo, cand_raw_max_lower=hi,
                               rule="formatted: a bound fails only if no raw value behind the printed digits (v +- q/2) satisfies it")
        if lo is not None:                                            # FP32 endpoint rounding of the bound
            if "min" in row and _exceeds(float(F32(row["min"])), float(F32(lo))):
                reasons.append("bounds")
            elif "max" in row and _exceeds(float(F32(hi)), float(F32(row["max"]))):
                reasons.append("bounds")
    if m.get("range", {}).get("n_out_of_range"):
        reasons.append("angle-range")
    return reasons


def _witness_reasons(pk):
    reasons = []
    if pk.get("n_unwitnessed_differing"):
        reasons.append("peak-witness-missing")                        # no witness: the tolerance is not applied, the value differs
    if pk.get("witness", {}).get("available"):
        if pk["reference"]["n_inconsistent_with_own_witness"]:
            reasons.append("reference-witness-inconsistent")          # the rule does not reproduce the oracle: fail closed
        if pk["candidate"]["n_inconsistent_with_own_witness"]:
            reasons.append("peak-witness-inconsistent")               # stale / wrong value against the path's own spectrum
        if pk["n_other_bin"]:
            reasons.append("peak-index")
        if pk.get("ambiguous", {}).get("n_ambiguous_unresolved", 1):
            reasons.append("peak-ambiguous")                          # winner inside the round-off band, not identical: undecidable
    return reasons


class Tolerances:
    """A validated swg-tolerance-2 document: ordered rows {match: regex, class: ..., ...}; first match wins;
    default = exact.  Tolerances() without a document = everything exact."""

    def __init__(self, doc=None, source="exact (default: no tolerance file)"):
        if doc is None:
            doc = {"schema": "swg-tolerance-2", "status": "exact", "observables": []}
        validate(doc)
        self.doc, self.source = doc, source
        self.entries = [(re.compile(e["match"]), e) for e in doc["observables"]]
        self.fixtures = doc.get("fixtures", {})
        self.diagnostics = doc.get("strict_diagnostics", [])

    def lookup(self, name):
        for rx, e in self.entries:
            if rx.search(name):
                return e
        return EXACT

    def needs_case(self):
        return bool(self.diagnostics) or bool(self.fixtures)

    def diagnostic(self, case, options):
        """(entry, fatal reason): the strict-diagnostic class the comparison belongs to.  Admission is by the BOUND
        EFFECTIVE OPTIONS alone (never by the case label); they must be complete.  The case list only names the
        fixtures known to be in the class and must agree with the options."""
        for d in self.diagnostics:
            named = case in d["cases"]
            if options is None:
                return d, "effective-options-unknown"                  # cannot decide the admission: fail closed
            if any(options.get(k) is None for k in d["effective_options"]):
                return d, "effective-options-incomplete"
            if all(options.get(k) == v for k, v in d["effective_options"].items()):
                return d, None
            if named:
                return d, "diagnostic-options-mismatch"
        return None, None

    def dependencies(self, name):
        """Fields the row of `name` needs besides its own (they are judged too, also under --only)."""
        row = self.lookup(name)
        out = []
        for key in ("mask_sub", "resultant_sub"):
            if key in row:
                out.append(re.sub(row[key][0], row[key][1], name))
        if row.get("class") in PEAK_CLASSES:
            out += [row["axis"], "hot.AC2", "hot.freq", "hot.dir", "hot.index"]
        return [d for d in out if d != name]


COORD_QUANTITIES = (1, 2, 3, 40, 41)          # Xp, Yp, Dist, Time, Tsec: where / when a delivered value is (swanout1.ftn IVTYPE 1-3, 40, 41)


def _file_of(name):
    return name.rsplit(".", 1)[0] if "." in name else None


def colocated(name, ref, cand):
    """Fields of the SAME delivered output file that say where and when the values of `name` are (critic review
    2026-12-06, pass 2, finding 5): coordinates and time (quantities Xp, Yp, Dist, Time, Tsec), every untyped or
    structural field of the file (locations, axes, header with its time stamp, location status, VTK structure and
    coordinates, hotfile index / x / y / time).  A filtered (--only) verdict on a value is a verdict on the value AT
    its position and time, so they are judged with it.  Only output files are concerned (a field of a file carries a
    print / binary format); savepoint records are not files of this kind and keep their own selection."""
    pre = _file_of(name)
    if pre is None:
        return []
    same = [(k, g) for ds in (ref, cand) for k, g in ds.items() if _file_of(k) == pre]
    if not any("format" in g.meta for _, g in same):
        return []                                                   # no output file (e.g. savepoint records)
    out = []
    for k, g in same:
        if k == name or k in out:
            continue
        q = g.meta.get("quantity", {}).get("id")
        if q in COORD_QUANTITIES or (q is None and (g.kind in ("text", "int", "bytes") or "format" in g.meta)):
            out.append(k)
    return out


def _flat_invalid(f):
    """Flat (Fortran order) mask of the elements of a field that are no values: fill, exception value, undefined."""
    bad = np.zeros(int(np.prod(f.shape)) if f.shape else 1, bool)
    for msk in (f.fill, f.invalid, f.undefined):
        if msk is not None:
            bad |= np.ravel(np.asarray(msk), order="F").astype(bool)
    return bad


def hsig_ref_max(ds):
    """(max valid Hsig over every delivered Hsig field (quantity 10), number of fields, number of valid values): what
    the frozen energy-mask threshold Hmin_m = sqrt(0.001) * max(valid Hsig_ref) of a fixture is derived from."""
    top, n_fields, n_valid = None, 0, 0
    for f in ds.values():
        if f.meta.get("quantity", {}).get("id") != 10:
            continue
        n_fields += 1
        with np.errstate(invalid="ignore"):
            a = np.ravel(np.asarray(f.data(), np.float64), order="F")
        ok = np.isfinite(a) & ~_flat_invalid(f)
        n_valid += int(ok.sum())
        if ok.any():
            top = float(a[ok].max()) if top is None else max(top, float(a[ok].max()))
    return top, n_fields, n_valid


class Context:
    """The dataset pair of one comparison: what a row may look up besides its own field."""

    def __init__(self, ref, cand, tol, case=None, deck=None, options=None):
        self.ref, self.cand, self.tol, self.case, self.deck = ref, cand, tol, case, deck
        self._options = options
        self._peaks, self._hmax, self._same = {}, None, None

    def fixture(self):
        return self.tol.fixtures.get(self.case) if self.case else None

    def options(self):
        """Effective options: from the case deck, else from the option record of a savepoint dataset."""
        if self._options is None:
            if self.deck is not None:
                self._options = dict(self.deck.effective_options())
            else:
                self._options = options_from_savepoints(self.ref)
        return self._options

    def axis(self, name):
        f = self.ref.get(name)
        if f is None or f.kind != "real":
            return None
        a = np.ravel(np.asarray(f.data(), np.float64))
        return a if np.isfinite(a).all() else None

    def same_integration(self, a, b):
        """None when the deck proves that the quantities of the fields a and b are integrated alike (same frequency
        window, power, frame: Deck.integration), else the reason.  Without a deck nothing is proven."""
        qa, qb = a.meta.get("quantity", {}).get("id"), b.meta.get("quantity", {}).get("id")
        if self.deck is None or qa is None or qb is None:
            return "window-unverified"
        return None if self.deck.integration(qa) == self.deck.integration(qb) else "window-mismatch"

    def energy_mask(self, field, t):
        """(mask [flat, Fortran order], provenance, fatal reason) of the reference-only energy mask of a direction.
        Scope (critic review 2026-12-06): the mask field is the co-located field of the same file and shape, it is
        delivered by the candidate too (and judged by its own row: Tolerances.dependencies), it is integrated over
        the same window as the direction (deck), and a frozen threshold belongs to THIS reference: the fixture's
        registered Hsig_ref_max must be the maximum valid Hsig of the reference dataset."""
        mk = re.sub(t["mask_sub"][0], t["mask_sub"][1], field.name)
        prov = {"field": mk, "source": "reference only"}
        if mk == field.name or mk not in self.ref:
            return None, prov, "mask-field-missing"
        f = self.ref[mk]
        if f.shape != field.shape or f.kind != "real" or f.meta.get("format") != field.meta.get("format"):
            return None, prov, "mask-field-missing"
        g = self.cand.get(mk)
        if g is None or g.shape != f.shape or g.kind != "real":
            return None, prov, "mask-field-missing-in-candidate"
        why = self.same_integration(field, f)
        if why:
            prov["integration"] = None if self.deck is None else {"field": self.deck.integration(field.meta.get("quantity", {}).get("id", -1)) if "quantity" in field.meta else None,
                                                                   "mask": self.deck.integration(f.meta["quantity"]["id"]) if "quantity" in f.meta else None}
            return None, prov, "mask-" + why
        if "mask_min" in t:
            mmin, prov["mask_min_source"] = t["mask_min"], "row"
        else:
            fx = self.fixture()
            if fx is None or fx.get(t["mask_min_fixture"]) is None:
                return None, prov, "mask-min-not-frozen"               # no frozen number for this fixture: fail closed
            mmin, prov["mask_min_source"] = fx[t["mask_min_fixture"]], f"fixtures.{self.case}.{t['mask_min_fixture']}"
            if self._hmax is None:
                self._hmax = hsig_ref_max(self.ref)
            prov["Hsig_ref_max"] = {"registered": fx.get("Hsig_ref_max"), "reference": self._hmax[0]}
            if fx.get("Hsig_ref_max") is None or fx["Hsig_ref_max"] != self._hmax[0]:
                return None, prov, "mask-min-not-of-this-reference"    # the frozen threshold was derived from another reference
        F = lambda a: np.ravel(np.asarray(a), order="F")
        with np.errstate(invalid="ignore"):
            h = F(f.data()).astype(np.float64)
        bad, vbad = _flat_invalid(f), _flat_invalid(field)
        n_nonfinite = int((~np.isfinite(h) & ~bad).sum())
        if n_nonfinite:
            return None, prov, "mask-field-nonfinite"
        hv = np.where(bad, -np.inf, h)
        mask = (hv > 0) & (hv >= mmin)
        prov.update(mask_min=mmin, rule=t.get("mask_rule", "value >= mask_min and value > 0"), n_selected=int((mask & ~vbad).sum()),
                    n_mask_field_invalid_at_valid_value=int((bad & ~vbad).sum()),
                    sha256=hashlib.sha256(np.packbits(mask).tobytes()).hexdigest())
        with np.errstate(invalid="ignore"):                            # only reported / used for an all-calm fixture
            hc = F(g.data()).astype(np.float64)
        hc = np.where(_flat_invalid(g) | ~np.isfinite(hc), -np.inf, hc)
        prov["n_selected_in_candidate"] = int(((hc > 0) & (hc >= mmin) & ~vbad).sum())
        return mask, prov, None

    def resultant(self, field, t):
        """(witnessed [flat bool], provenance, FF_ref [flat; NaN where Dspr is no valid value] or None): the elements where the co-located Dspr of the REFERENCE witnesses a
        normalised resultant FF = 1 - (Dspr pi / 180)^2 / 2 >= resultant_min.  SWAN 41.51 swanout1.ftn IVTYPE 16:
        Dspr = sqrt(2 - 2 FF) 180 / pi with FF = sqrt(EEX^2 + EEY^2) / ETOT -- the resultant whose angle is the mean
        direction (IVTYPE 13).  The witness must be the same file, shape, format and integration window, typed as
        quantity 16, and delivered by the candidate too (it is judged by its own row)."""
        none = np.zeros(int(np.prod(field.shape)), bool)
        none3 = lambda p: (none, p, None)
        wn = re.sub(t["resultant_sub"][0], t["resultant_sub"][1], field.name)
        prov = {"field": wn, "source": "reference only", "resultant_min": t["resultant_min"]}
        f, g = self.ref.get(wn), self.cand.get(wn)
        if wn == field.name or f is None or f.shape != field.shape or f.kind != "real" or f.meta.get("quantity", {}).get("id") != 16 \
                or f.meta.get("format") != field.meta.get("format"):
            return none3(dict(prov, available=False, why="no co-located Dspr field in the reference"))
        if g is None or g.shape != f.shape:
            return none3(dict(prov, available=False, why="the candidate does not deliver the witness field"))
        why = self.same_integration(field, f)
        if why:
            return none3(dict(prov, available=False, why=why))
        with np.errstate(invalid="ignore"):
            x = np.ravel(np.asarray(f.data()), order="F").astype(np.float64)
        bad = _flat_invalid(f) | ~np.isfinite(x)
        ff = 1.0 - 0.5 * np.radians(np.where(bad, 0.0, x)) ** 2
        wit = ~bad & (ff >= t["resultant_min"])
        return wit, dict(prov, available=True, n_below_min=int((~bad & ~wit).sum()), n_witness_invalid=int(bad.sum()), _invalid=bad), \
            np.where(bad, np.nan, ff)

    def _points(self, ds, field):
        """(hot.AC2 point of every element of the field [flat, Fortran order; -1 = no computational point], None) or
        (None, reason).  Co-location is PROVEN, not assumed: the deck requests the file as block output on SWAN's
        frame 'COMPGRID' and the field has the grid dimensions of the hotfile of the same dataset.  Structured: block
        element (iy, ix) <-> hot.index(ix, iy), points in file order (IX outer, IY inner) over index /= 1
        ([M] canairy_parent: RTpeak == 2 pi / sigma(ISIGM of the witness) at all 47,928 valid points)."""
        if self.deck is None:
            return None, "no deck: the output frame of the field is unknown"
        req = self.deck.output(field.name.rsplit(".", 1)[0])
        if not req or req.get("style") != "block" or str(req.get("set", "")).upper() != "COMPGRID":
            return None, "the field is not block output on the frame COMPGRID"
        hot, idx = ds.get("hot.AC2"), ds.get("hot.index")
        if hot is None or hot.kind != "spectrum" or len(hot.shape) != 3 or any(k not in ds for k in ("hot.freq", "hot.dir")):
            return None, "no hotfile (hot.AC2, hot.freq, hot.dir) in the dataset"
        if ds["hot.freq"].shape != (hot.shape[1],) or ds["hot.dir"].shape != (hot.shape[0],):
            return None, "hotfile axes do not fit hot.AC2"
        npnt = hot.shape[2]
        if idx is not None:
            ind = np.asarray(idx.data())
            sel = ind.ravel() != 1
            if ind.ndim != 2 or field.shape != (ind.shape[1], ind.shape[0]) or int(sel.sum()) != npnt:
                return None, "the field has not the dimensions of the computational grid"
            pt = np.full(ind.size, -1, np.int64)
            pt[sel] = np.arange(npnt)
            return np.ravel(pt.reshape(ind.shape).T, order="F"), None
        if int(np.prod(field.shape)) != npnt:
            return None, "the field has not one value per vertex"
        return np.arange(npnt, dtype=np.int64), None

    def same_spectrum(self):
        """Per hotfile point: True where the candidate's spectrum is bit for bit the reference's (same axes, same words)."""
        if self._same is None:
            a, b = self.ref.get("hot.AC2"), self.cand.get("hot.AC2")
            if a is None or b is None or a.shape != b.shape or len(a.shape) != 3:
                self._same = np.zeros(0 if a is None else a.shape[-1], bool)
                return self._same
            same = np.zeros(a.shape[2], bool)
            axes = all(k in self.ref and k in self.cand and np.array_equal(_bits(np.asarray(self.ref[k].data())),
                                                                           _bits(np.asarray(self.cand[k].data())))
                       for k in ("hot.freq", "hot.dir"))
            if axes and a.dtype == b.dtype:
                x, y = a.data(), b.data()
                step = max(1, CHUNK // max(1, a.shape[0] * a.shape[1]))
                for q in range(0, a.shape[2], step):
                    same[q:q + step] = (_bits(np.asarray(x[:, :, q:q + step])) == _bits(np.asarray(y[:, :, q:q + step]))).all(axis=(0, 1))
            self._same = same
        return self._same

    def witness(self, field):
        """(reference witness, candidate witness, point of every element, None) or (None, None, None, reason): the
        peak witnesses (spectral_peaks) of BOTH paths, each from its own hotfile."""
        ptr, why = self._points(self.ref, field)
        if ptr is None:
            return None, None, None, "reference: " + why
        ptc, why = self._points(self.cand, field)
        if ptc is None:
            return None, None, None, "candidate: " + why
        if not np.array_equal(ptr, ptc):
            return None, None, None, "the computational points of the two paths differ"
        out = []
        for side, ds in (("reference", self.ref), ("candidate", self.cand)):
            if side not in self._peaks:
                self._peaks[side] = spectral_peaks(ds["hot.AC2"].data(), ds["hot.freq"].data(), ds["hot.dir"].data())
            if self._peaks[side]["nonfinite"]:
                return None, None, None, side + ": non-finite spectrum"
            out.append(self._peaks[side])
        return out[0], out[1], ptr, None


def options_from_savepoints(ds):
    """Effective options a savepoint dataset records itself (iter.opt of the first recorded iteration, grid
    dimensions), or None.  Only what the record holds: an option it does not carry is absent, never defaulted."""
    try:
        names = next(ds[k].data() for k in ds if k.startswith("iter.opt.names")).split(",")
        opt = next(np.ravel(np.asarray(ds[k].data())) for k in ds if k.startswith("iter.opt[") or k == "iter.opt")
        o = dict(zip(names, (int(x) for x in opt)))
        dn = ds["solve.dims.names"].data().split(",")
        dims = dict(zip(dn, (int(x) for x in np.ravel(np.asarray(ds["solve.dims"].data())))))
        ddir = float(np.ravel(np.asarray(ds["solve.scalars"].data()))[1])
        out = {"grid": {1: "regular", 3: "curvilinear", 5: "unstructured"}.get(dims.get("OPTG"), "unknown"),
               "dir_grid": "circle" if dims["MDC"] * ddir > 2 * np.pi * (1 - 1e-4) else "sector"}
    except (StopIteration, KeyError, ValueError, IndexError):
        return None
    for key, name, conv in (("scat", "IQCM", int), ("current", "ICUR", bool), ("breaking", "ISURF", bool)):
        if name in o:
            out[key] = conv(o[name])
    return out


def bind_options(ctx, ref, cand, tol, case):
    """Reasons why the effective options of the comparison are not bound to both runs (empty = bound):
    complete, equal to the option record of each savepoint dataset, equal to the registration of the fixture."""
    reasons = []
    opts = ctx.options()
    if tol.needs_case():
        if opts is None:
            reasons.append("effective options: unknown (no deck, no savepoint option record, none given)")
        else:
            miss = [k for k in REQUIRED_OPTIONS if opts.get(k) is None]
            if miss:
                reasons.append("effective options: incomplete (" + ", ".join(miss) + " not determined)")
    if opts is not None:
        for side, ds in (("reference", ref), ("candidate", cand)):
            rec = options_from_savepoints(ds)
            bad = {k: {"record": v, "bound": opts.get(k)} for k, v in (rec or {}).items() if k in opts and opts[k] != v}
            if bad:
                reasons.append(f"effective options: the option record of the {side} savepoints disagrees with the bound options: "
                               + ", ".join(f"{k} = {v['record']!r} (bound: {v['bound']!r})" for k, v in bad.items()))
        fx = tol.fixtures.get(case) if case else None
        reg = (fx or {}).get("effective_options")
        if reg:
            bad = [k for k in REQUIRED_OPTIONS if k in reg and reg[k] != opts.get(k)]
            if bad:
                reasons.append(f"effective options: differ from the registration of fixture '{case}' (" + ", ".join(bad) + ")")
    return reasons


ALIAS1_FIELD = re.compile(r"^iter\.COMPDA\.ALIAS1\[")
ALIAS1_EXCLUSION_ENABLED = False      # L0181 DECISION: off until a proved admitted-access-map feedback check exists
ALIAS1_NUMERIC_REASONS = frozenset(("rel", "calm", "abs-error-max"))   # the only reasons an exclusion could ever clear


def compare(ref, cand, tol=None, only=None, fills=None, case=None, mode="prod", deck=None, roi=False, options=None, binding=None):
    """ref, cand: dict name -> Field.  Returns the body of the comparison JSON (verdict included).
    fills: registered exception masks, field name -> {"n_fill", "sha256"} (see the module rules).
    mode:  "prod" = judge with the tolerance table; "strict" = every field exact, the table is ignored
           (physical bounds of the registered rows still hold).
    roi:   require every quantity of the table's roi_manifest among the typed reference fields.
    options: effective options of the fixture when neither a deck nor a savepoint option record gives them.
    binding: {"errors": [...], "blockers": [...]} of api.compare_paths: how case, deck and options are bound to the
           two runs.  Errors fail the comparison; blockers keep prod admission closed."""
    tol = tol or Tolerances()
    fills = fills or {}
    unbound = binding is None
    binding = binding or {}
    if mode not in ("prod", "strict"):
        raise ValueError("mode must be 'prod' or 'strict'")
    ctx = Context(ref, cand, tol, case, deck, options)
    rx = re.compile(only) if only else None
    rn = [k for k in ref if rx is None or rx.search(k)]
    cn = [k for k in cand if rx is None or rx.search(k)]
    deps = {}
    if rx is not None:                                                 # what a selected row needs is judged too
        for k in list(rn):
            for d in tol.dependencies(k) + colocated(k, ref, cand):
                if (d in ref or d in cand) and d not in deps and not rx.search(d):
                    deps[d] = k
        rn += [d for d in ref if d in deps]
        cn += [d for d in cand if d in deps]
    cset, rset = set(cn), set(rn)
    missing = [k for k in rn if k not in cset]
    extra = [k for k in cn if k not in rset]
    results, reasons = [], list(binding.get("errors", []))
    reasons += bind_options(ctx, ref, cand, tol, case)
    diag, dwhy = (None, None)
    if tol.diagnostics:
        diag, dwhy = tol.diagnostic(case, ctx.options())
        if dwhy:
            reasons.append(f"strict-diagnostic admission: {dwhy}")
    nf = {"reference": 0, "candidate": 0}
    masked, worst, pending, prod_failed, raw_unproven = {}, {}, [], [], []
    n_cmp = n_fill = n_excv = 0
    for k in rn:
        if k not in cset:
            continue
        row = tol.lookup(k)
        t = EXACT if mode == "strict" else row
        f, g = ref[k], cand[k]
        xf = f.meta.get("format") in row.get("exact_formats", ()) and g.meta.get("format") == f.meta.get("format")
        if xf:                                                         # e.g. a formatted ROI value: exact under its row (bounds hold)
            t = EXACT
        m = measure(f, g, t, fills.get(k), ctx, phys=row)
        if xf:
            m["exact_format"] = f.meta.get("format")
        v, why = judge(m, t, ctx, phys=row)
        if (ALIAS1_EXCLUSION_ENABLED and mode == "prod" and v == "FAIL" and row.get("prod_exclusion") == "alias1_guard"
                and ALIAS1_FIELD.match(k)):
            # L0174 item 2, Option (a): COMPDA column 1 is the run-dependent signed sum of every unrequested ADDDIS budget
            # term (swancom1.ftn:3762-3784, swancom5.ftn:5116-5147).  DISABLED (L0181 DECISION, Sol r1 Class A #3): the
            # wind-cap ADDDIS store performs read-modify-write on aliasable targets and a regex scan cannot prove zero
            # feedback; the exclusion stays off until an admitted-access-map feedback proof exists.  Even when enabled it
            # may only clear the numeric tolerance reasons: structural / fatal / non-finite / physical reasons always FAIL.
            from .alias1_guard import fixture_guard
            gd = fixture_guard(f.meta.get("aliases"), g.meta.get("aliases"))
            m["alias1_exclusion"] = {"guard": gd, "tolerance_view": {"verdict": v, "reasons": list(why)}}
            if gd["ok"]:
                why = [w for w in why if w not in ALIAS1_NUMERIC_REASONS or w in m["fatal"]]
                v = "FAIL" if why else "PASS"
                m["alias1_exclusion"]["excluded"] = not why
            else:
                why = list(why) + ["alias1-guard"]
                v = "FAIL"
        if diag is not None and mode == "prod":                        # strict diagnostic: 0 differing defined words
            m["tolerance_view"] = {"verdict": v, "reasons": why}
            if v == "FAIL":
                prod_failed.append({"field": k, "reasons": why})
            if not m["fatal"]:                                         # physical bounds stay: they hold under every mode
                why = ([] if m.get("identical") else ["differs(strict-diagnostic)"]) + [w for w in why if w in PHYSICAL]
                v = "FAIL" if why else "PASS"
        n_cmp += 1
        nf["reference"] += m.get("nonfinite_ref", 0); nf["candidate"] += m.get("nonfinite_cand", 0)
        n_fill += m.get("masked_exception_fill", 0)
        n_excv += m.get("exception_values", {}).get("n_ref", 0)
        if m.get("masked_undefined"):
            q = m.get("quirk") or "?"
            masked[q] = masked.get(q, 0) + m["masked_undefined"]
        m["class"], m["verdict"] = t.get("class", "exact"), v
        if k in deps:
            m["dependency_of"] = deps[k]
        if row.get("qualification") == "pending":
            m["qualification"] = "pending"
            pending.append(k)
        if m.get("text_quantum", {}).get("raw_claim", {}).get("n_unproven"):
            raw_unproven.append(k)
        if why:
            m["reasons"] = why
        if t.get("class", "exact") != "exact":
            m["tolerance"] = {kk: vv for kk, vv in t.items() if kk not in ("match", "note", "requires", "evidence")}
        del m["fatal"]
        if v == "PASS" and m.get("identical"):                         # compact, but every excluded count stays
            keep = ("field", "kind", "class", "n", "identical", "verdict", "quantity", "format", "n_valid", "masked_exception_fill",
                    "masked_undefined", "quirk", "exception_fill", "exception_values", "qualification", "bounds", "tolerance_view",
                    "range", "dependency_of", "text_quantum", "exact_format", "energy_mask")
            mm = {kk: m[kk] for kk in keep if kk in m}
            if "circular" in m:
                mm["circular"] = {kk: m["circular"][kk] for kk in ("n_defined", "n_compared", "n_excluded_by_mask", "n_tolerance", "mask",
                                                                  "resultant", "vanishing", "peak_index") if kk in m["circular"]}
            if "peak" in m:
                mm["peak"] = {kk: m["peak"][kk] for kk in ("witness", "n_witnessed", "n_unwitnessed", "reference", "candidate") if kk in m["peak"]}
            if "convergence_delta" in m:
                mm["convergence_delta"] = {kk: m["convergence_delta"][kk] for kk in ("reference", "candidate", "evaluation", "floor")
                                           if kk in m["convergence_delta"]}
            m = mm
        else:
            for name in ("max_rel_energetic", "max_abs"):
                if name in m and m[name]["value"] > worst.get(name, {"value": -1})["value"]:
                    worst[name] = dict(m[name], field=k)
        results.append(m)
        if v == "FAIL":
            reasons.append(f"{k}: {','.join(why)}")
    if missing:
        reasons.append(f"missing in candidate: {len(missing)} field(s)")
    if extra:
        reasons.append(f"extra in candidate: {len(extra)} field(s)")
    if n_cmp == 0:
        reasons.append("empty comparison")
    if nf["reference"] or nf["candidate"]:
        reasons.append("non-finite values")
    manifest = None
    if roi:
        req = (tol.doc.get("roi_manifest") or {}).get("required")
        if req is None:
            reasons.append("roi: the tolerance table has no roi_manifest")
        else:
            have = {ref[k].meta["quantity"]["id"] for k in rn if "quantity" in ref[k].meta}
            miss = [q for q in req if q["id"] not in have]
            manifest = {"required": req, "missing": miss}
            if miss:
                reasons.append("roi: required quantities missing: " + ", ".join(f"{q.get('name', '?')}({q['id']})" for q in miss))
    verdict = "FAIL" if reasons else "PASS"
    status = str(tol.doc.get("status", ""))
    blockers = []
    if mode != "prod":
        blockers.append("mode is strict (a prod claim needs the tolerance judgement of an approved table)")
    if not status.startswith("APPROVED"):
        blockers.append(f"tolerance table status is '{status}' (not APPROVED by a ledger DECISION)")
    if only:
        blockers.append("the comparison is filtered (--only): a fragment of the delivered fields is never admitted")
    if not case or case not in tol.fixtures:
        blockers.append(f"fixture {case!r} is not registered in the tolerance table (frozen effective options, field manifest, Hmin_m)")
    if unbound:
        blockers.append("the comparison is not bound to two runs (api.compare_paths binds case, deck and effective options)")
    blockers += list(binding.get("blockers", []))
    if pending:
        blockers.append(f"{len(pending)} compared field(s) have qualification 'pending'")
    if raw_unproven:
        blockers.append(f"{len(raw_unproven)} formatted field(s) are judged under a limit finer than their print precision without co-located "
                        f"binary evidence: the raw-value claim is not witnessed (first: {raw_unproven[0]})")
    if diag is not None:
        blockers.append(f"fixture class '{diag['name']}' is a strict diagnostic: not admitted for prod")
    if verdict != "PASS":
        blockers.append("verdict is FAIL")
    out = OrderedDict(
        comparator=COMPARATOR, mode=mode, tolerances=tol.source, fields_reference=len(rn), fields_candidate=len(cn), fields_compared=n_cmp,
        fields_identical=sum(1 for r in results if r.get("identical")),
        fields_failed=sum(1 for r in results if r["verdict"] == "FAIL"),
        missing_in_candidate=missing, extra_in_candidate=extra, nonfinite=nf, masked_undefined=masked, masked_exception_fill=n_fill,
        masked_exception_values=n_excv, skipped=[], pending_fields=pending, dependencies=deps,
        prod_admission={"admissible": not blockers, "blockers": blockers})
    if diag is not None:
        out["strict_diagnostic"] = {"class": diag["name"], "rule": "zero differing defined words; the tolerance view is reported, never applied; "
                                                                   "physical bounds hold as under every mode",
                                    "effective_options": {k: (ctx.options() or {}).get(k) for k in diag["effective_options"]},
                                    "tolerance_view": {"verdict": "FAIL" if prod_failed else "PASS", "fields_failed": len(prod_failed),
                                                       "failed": prod_failed[:200]}}
    if manifest is not None:
        out["roi_manifest"] = manifest
    out.update(worst=worst, verdict=verdict, fail_reasons=reasons[:400], results=results)
    return out


__all__ = ["Field", "Tolerances", "ToleranceError", "Context", "compare", "measure", "judge", "array_field", "fill_digest", "colocated",
           "ulp32", "hs_tm_serial", "FILL_SENTINEL", "spectral_peaks", "period_expected", "hsig_ref_max", "options_from_savepoints"]
