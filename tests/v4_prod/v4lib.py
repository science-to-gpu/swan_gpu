"""V4-PROD shared library (lane m1b-v4-prod; CPU only, no GPU command).

Reads SWAN 41.51 run directories (unformatted HOTFILE in the run's own real kind, MATLAB BLOCK files, PRINT accuracy log)
and derives the integrated per-point observables of the four-layer judge.  Every integral is evaluated in float64 from
the stored action density of the run (a REAL*4 run's AC2 is widened exactly), so a serial32-vs-ref64 difference measures
the precision of the SOLVED STATE, never of an output routine.

Observables per active grid point (SWAN 41.51 swanout1.ftn conventions: E = sigma N, logarithmic sigma bins, dsigma =
FRINTF sigma, FRINTF = ln(sigma(2)/sigma(1)), equal direction bins):
  action   A   = sum N sigma FRINTF dtheta                       (m^2 s, integral of action density)
  m0       E0  = sum N sigma^2 FRINTF dtheta                     (m^2, integral of energy density)
  hs       Hs  = 4 sqrt(m0)                                      (m)
  tail     upper-third frequency-bin share of m0                 (-, zero-band where m0 = 0)
  tm01     2 pi m0 / m1, m1 = sum N sigma^3 FRINTF dtheta         (s, defined where m0 > 0)
  dir      energy-weighted mean propagation direction (deg, circular, only on energetic points)
  dspr     sqrt(2 - 2 |R| / m0) * 180 / pi                       (deg, only on energetic points)
Per-bin observables (cached transect spectra): action N and energy sigma N separately.
"""
import hashlib
import json
import math
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "tools"))
from swgcmp.strictjson import StrictJSONError, load_strict, loads_strict  # noqa: E402,F401
from swgio.hotfile import read_hotfile                                    # noqa: E402

OBS = ("action", "m0", "hs", "tail", "tm01", "dir", "dspr")
CIRCULAR = ("dir",)
ENERGETIC_ONLY = ("dir", "dspr", "tm01")
ENERGETIC_FRAC = 1e-3          # pre-registered: energetic point = Hs_ref >= 1e-3 * max Hs_ref (else counted, excluded)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def parse_kv_strict(path):
    """r4 (Sol Pass-4, duplicate_flags): the ONE parser of `key: value` attestation files (oracle/build/*.fingerprint,
    cmake/oracle_pin.txt), shared by v4_receipt.py, build_ref64_cache.py and scripts/gate_v4_prod.sh.  Fail-closed
    (ValueError): NUL / C0 control bytes other than TAB, LF, CR / DEL, invalid UTF-8, C1 controls, a CR not ending a line,
    any non-blank non-comment line without ':' or with an empty key, and ANY duplicate key.  Blank lines and lines whose
    first non-blank character is '#' are skipped (both formats; the pin's comments contain ':').  Key and value are
    whitespace-stripped; the value may be empty."""
    with open(path, "rb") as f:
        raw = f.read()
    bad = sorted({b for b in raw if (b < 0x20 and b not in (0x09, 0x0A, 0x0D)) or b == 0x7F})
    if bad:
        raise ValueError(f"control byte(s) {[hex(b) for b in bad]} in {path}")
    try:
        text = raw.decode("utf-8", errors="strict")
    except UnicodeDecodeError as e:
        raise ValueError(f"invalid UTF-8 in {path}: {e}") from None
    if any(0x80 <= ord(c) <= 0x9F for c in text):
        raise ValueError(f"C1 control character in {path}")
    out = {}
    for n, line in enumerate(text.split("\n"), 1):
        if line.endswith("\r"):
            line = line[:-1]
        if "\r" in line:
            raise ValueError(f"stray CR on line {n} of {path}")
        t = line.strip()
        if not t or t.startswith("#"):
            continue
        if ":" not in t:
            raise ValueError(f"malformed line {n} (no ':') in {path}")
        k, v = t.split(":", 1)
        k = k.strip()
        if not k:
            raise ValueError(f"empty key on line {n} of {path}")
        if k in out:
            raise ValueError(f"duplicate key {k!r} in {path}")
        out[k] = v.strip()
    return out


def dump(doc, path):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(doc, f, indent=1, allow_nan=False, sort_keys=False)
        f.write("\n")
    os.replace(tmp, path)


def finite(x):
    """JSON-safe float: non-finite values are an error, never written."""
    x = float(x)
    if not math.isfinite(x):
        raise ValueError(f"non-finite value {x!r}")
    return x


def hot(path):
    """Hotfile -> dict(ac2 (mdc, msc, npts) native kind, kind, sigma, theta, ix, iy, mxc, myc, frintf, dtheta)."""
    h = read_hotfile(path)
    if "index" in h:
        idx = h["index"]
        ix, iy = np.meshgrid(np.arange(1, idx.shape[0] + 1), np.arange(1, idx.shape[1] + 1), indexing="ij")
        sel = idx.ravel() != 1
    else:                                                               # mesh (OPTG 5): point = vertex
        n = h["ac2"].shape[2]
        ix, iy, sel = np.arange(1, n + 1), np.ones(n, int), np.ones(n, bool)
        h = dict(h, mxc=n, myc=1)
    sig = 2.0 * np.pi * np.asarray(h["freq"], np.float64)
    th = np.radians(np.asarray(h["dir"], np.float64))
    dth = float(np.abs(np.diff(th)).mean()) if th.size > 1 else 2 * np.pi
    return {"ac2": h["ac2"], "kind": h["real"], "sigma": sig, "theta": th, "ix": ix.ravel()[sel], "iy": iy.ravel()[sel],
            "mxc": h["mxc"], "myc": h["myc"], "frintf": float(np.log(sig[1] / sig[0])), "dtheta": dth,
            "freq_raw": np.asarray(h["freq"]), "dir_raw": np.asarray(h["dir"])}


def precision_audit(h):
    """Evidence that a hotfile carries real 64-bit values: kind f8 AND a positive share of non-zero action densities
    that are not exactly representable in float32 (a REAL*4 run written as REAL*8 would give share 0)."""
    a = np.asarray(h["ac2"])
    nz = a[a != 0]
    if a.dtype.itemsize != 8:
        return {"kind": a.dtype.str, "is_f8": False, "n_nonzero": int(nz.size), "share_not_f32": 0.0}
    share = float((nz.astype(np.float32).astype(np.float64) != nz).mean()) if nz.size else 0.0
    return {"kind": a.dtype.str, "is_f8": True, "n_nonzero": int(nz.size), "share_not_f32": share}


def integrate(h, ac2=None):
    """Per-point observables (float64) of a hotfile dict; ac2 overrides the stored spectrum (mutants)."""
    a = np.asarray(h["ac2"] if ac2 is None else ac2, np.float64)            # (mdc, msc, npts)
    sig, th, fr, dth = h["sigma"], h["theta"], h["frintf"], h["dtheta"]
    w1 = (sig * fr * dth)[None, :, None]                                     # dsigma dtheta
    act = (a * w1).sum(axis=(0, 1))
    e = a * sig[None, :, None]                                               # energy density sigma N
    m0 = (e * w1).sum(axis=(0, 1))
    m1 = (e * sig[None, :, None] * w1).sum(axis=(0, 1))
    k = len(sig) - len(sig) // 3
    tail_e = (e[:, k:, :] * w1[:, k:, :]).sum(axis=(0, 1))
    ex = (e * w1 * np.cos(th)[:, None, None]).sum(axis=(0, 1))
    ey = (e * w1 * np.sin(th)[:, None, None]).sum(axis=(0, 1))
    pos = m0 > 0
    with np.errstate(divide="ignore", invalid="ignore"):
        tail = np.where(pos, tail_e / np.where(pos, m0, 1.0), 0.0)
        tm01 = np.where(pos & (m1 > 0), 2 * np.pi * m0 / np.where(m1 > 0, m1, 1.0), 0.0)
        r = np.hypot(ex, ey)
        ff = np.where(pos, np.minimum(r / np.where(pos, m0, 1.0), 1.0), 0.0)
    return {"action": act, "m0": m0, "hs": 4.0 * np.sqrt(np.maximum(m0, 0.0)), "tail": tail, "tm01": tm01,
            "dir": np.degrees(np.arctan2(ey, ex)) % 360.0, "dspr": np.degrees(np.sqrt(np.maximum(2.0 - 2.0 * ff, 0.0)))}


def circ_diff(a, b):
    return np.abs((np.asarray(a) - np.asarray(b) + 180.0) % 360.0 - 180.0)


def mat_fields(path):
    """MATLAB BLOCK file -> {short name: (myc, mxc) float64 array with NaN where SWAN wrote its exception value}."""
    from swgcmp.loaders import load_file
    d = load_file(path)
    out = {}
    for k, f in d.items():
        nm = k.split(".")[-1]
        if k.endswith(".valid") or f.kind != "real":
            continue
        a = np.asarray(f.data(), np.float64).copy()
        vk = k + ".valid"
        if vk in d:
            a[~np.asarray(d[vk].data(), bool)] = np.nan
        out[nm] = a
    return out


def depth_at(h, mat):
    """Depth of each hotfile point from the serial MAT file (Depth, else Botlev = depth without water level)."""
    for nm in ("Depth", "Botlev"):
        if nm in mat:
            return mat[nm][h["iy"] - 1, h["ix"] - 1]
    return None


ACC = re.compile(r"accuracy OK in\s+([0-9.]+) % of wet grid points \(\s*([0-9.]+) % required")


def accuracy_log(rundir):
    """[(percent_ok, percent_required)] per iteration >= 2 from PRINT, and the last iteration of the console log."""
    p = os.path.join(rundir, "PRINT")
    txt = open(p, errors="replace").read() if os.path.exists(p) else ""
    c = os.path.join(rundir, "console.log")
    con = open(c, errors="replace").read() if os.path.exists(c) else ""
    acc = [[float(a), float(b)] for a, b in ACC.findall(txt)] or [[float(a), float(b)] for a, b in ACC.findall(con)]  # unstructured: console
    its = [int(x) for x in re.findall(r"iteration\s+([0-9]+)", con)]
    return acc, (max(its) if its else 0)


def strata(h, ref_obs, depth):
    """Pre-registered spatial strata from the serial32 reference alone (never from a candidate):
       upstream: projection on the energy-weighted mean propagation direction in the lowest 15 %;
       lee:      Hs_ref < 0.5 median(Hs_ref of energetic points) and projection in the upper half (sheltered, downstream);
       breaker:  depth > 0 and Hs_ref / depth >= 0.4 (depth-limited regime);
       shelf:    the remaining energetic points with depth between the 25th and 90th depth percentile.
    Returns {name: int index array} (a point may belong to several strata) and the rule parameters."""
    hs = ref_obs["hs"]
    en = hs >= ENERGETIC_FRAC * hs.max() if hs.size and hs.max() > 0 else np.zeros(hs.shape, bool)
    w = ref_obs["m0"]
    dx, dy = np.cos(np.radians(ref_obs["dir"])), np.sin(np.radians(ref_obs["dir"]))
    mx, my = (w * dx).sum(), (w * dy).sum()
    nrm = math.hypot(mx, my) or 1.0
    proj = (h["ix"] * mx + h["iy"] * my) / nrm
    q = np.argsort(np.argsort(proj, kind="stable"), kind="stable") / max(len(proj) - 1, 1)
    out = {"upstream": np.flatnonzero(en & (q <= 0.15))}
    med = float(np.median(hs[en])) if en.any() else 0.0
    out["lee"] = np.flatnonzero(en & (hs < 0.5 * med) & (q >= 0.5))
    if depth is not None:
        d = np.asarray(depth, np.float64)
        okd = np.isfinite(d) & (d > 0)
        with np.errstate(divide="ignore", invalid="ignore"):
            brk = okd & en & (hs / np.where(okd, d, 1.0) >= 0.4)
        out["breaker"] = np.flatnonzero(brk)
        if okd.any():
            lo, hi = np.percentile(d[okd], 25), np.percentile(d[okd], 90)
            out["shelf"] = np.flatnonzero(en & okd & ~brk & (d >= lo) & (d <= hi))
        else:
            out["shelf"] = np.array([], int)
    else:
        out["breaker"] = np.array([], int)
        out["shelf"] = np.array([], int)
    out["all_energetic"] = np.flatnonzero(en)
    out["all_points"] = np.arange(len(hs))
    return out, {"energetic_frac": ENERGETIC_FRAC, "mean_dir_vector": [finite(mx / nrm), finite(my / nrm)], "median_hs_energetic": finite(med)}


def transect(idx, n=16):
    """Deterministic sample of a stratum: n points evenly spaced in index order (all if fewer)."""
    idx = np.asarray(idx)
    if idx.size <= n:
        return idx
    return idx[np.round(np.linspace(0, idx.size - 1, n)).astype(int)]
