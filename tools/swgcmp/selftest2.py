"""swgcmp self-test, part 2: the negative tests of the critic review L0070 (docs/consortium/tolerances_review_astra.md).

Every mutant below was a false PASS (or not expressible) under schema 1.  Most of them run against the PROPOSED tables
in tests/tolerances (plus one synthetic fixture registration), so a mutant is killed by the numbers that are proposed,
not by self-test numbers.  NAMED = the mutants the lane gate requires by name.

  schema       unknown metric key, missing required key, old schema, class skip, non-exact default, pending non-exact
  validity     exception fill + QB = 1.0001 (extrema over valid values only), OVEXCV position moved, NaN / angle out of
               range below the energy mask, mask field missing, mask threshold not frozen, zero compared points,
               all-calm fixture, mask from the reference only, excluded counts kept on identical results
  observables  HS / Tm01 absolute caps and bounds, Tm01 2-ulp calm budget, DIR mask, PkDir bin, hot.dir axis, Dspr
               floor / cap / range, RTpeak bin and value, TPS branch / window / fit / first bin, pending QB / DISSURF /
               UBOT (displaced breaking cell, omitted rho g, URMS for UBOT), ROI manifest, quantity / unit / format
               binding, headerless columns typed by the deck, parsed spectral file and VTK, formatted-text quantum
  spectrum     moment-preserving two-lobe redistribution, spurious lobe at a weak wet point and at a zero-input point,
               negative action, unregistered record shape
  convergence  zeroed positive JDHS / JDTM updates, stale update, history beyond the budget, dry and sentinel rule,
               missing history, unstructured evaluation
  modes        strict mode, strict diagnostic by effective options (ring): hot.AC2 exposure, never relaxed limits
"""
import copy
import hashlib
import json
import math
import os
import struct
from collections import OrderedDict

import numpy as np

from . import api as api_mod
from . import deck as deck_mod
from . import mkquantities
from . import twin as twin_mod
from .api import comparator_identity, compare_paths, field_manifest, load_tolerances
from .core import FILL_SENTINEL, PI2_F32, Field, Tolerances, array_field, _tie, compare, fill_digest, hs_tm_serial, period_expected, spectral_peaks
from .deck import Deck, case_deck
from .loaders import INRHOG1_UNITS, _pfmt, _typed, load, load_file
from .quantities_data import QUANTITIES
from .strictjson import StrictJSONError, load_strict, loads_strict

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
TDIR = os.path.join(ROOT, "tests", "tolerances")
NAMED = ("unknown-metric-key", "mat-fill-qb-1.0001", "two-lobe-redistribution", "zeroed-jdhs", "zeroed-jdtm",
         "rtpeak-one-bin-shift", "ring-hot-ac2-exposure",
         # critic review 2026-12-06 (dev-record), findings 1 .. 7 and the two unit fixes
         "zeroed-jdhs-1.9e-6", "zeroed-jdtm-1.4e-6",                                              # 1
         "candidate-format-0.E+01", "candidate-format-4E+02",                                     # 2
         "stale-peak-indices", "last-bin-finite-tps",                                             # 3
         "case-label-override", "qc2-spelling", "diagnostic-negative-hsig",                       # 4
         "windowed-dir", "only-dir-missing-hsig", "unregistered-fragment",                        # 5
         "second-hotfile-100x-ac2", "restart-time", "vts-closing-tag", "specout-duplicate-location", "numbers-2p53",   # 6
         "replay-parity-attestation",                                                             # 7
         "npart-unit", "inrhog-ssurf-unit",                                                       # unit fixes
         # critic review 2026-12-06, pass 2 (delta): findings 3, 2, 5 (admission, scope), 6, 7
         "tie-shift-idirm", "tie-shift-isigm-last-bin", "identical-ascii-rtpeak", "savepoint-one-record-admission",
         "quantity-clauses", "only-dir-colocated-dist", "specout-surplus-token", "replay-outer-serial-zero",
         # critic review 2026-12-06, pass 3 (delta): explicit default values of a QUANTITY clause are no-ops
         "quantity-sentinel",
         # lane m1b-v4-prod, L0174 F1 ratification items 1 (monotone calm allowance) and 2 (ALIAS1 Option (a) guard)
         "calm-monotone", "alias1-guard",
         # lane m1b-swgcmp-followup: comparator traps of the fresh-twin evidence (fail-first, one named mutant each)
         "table-head-empty-unit", "roi-exact-formats", "dspr-printed-bound", "dspr-calm-mask", "ssurf-signed", "ssurf-sign-flip",
         "ssurf-clamp-zero", "dir-vanishing-resultant", "jdhs-stopc-floor", "strict-json", "mask-registry-double",
         "spherical-xp-unit")
F32 = np.float32
OPT = {"grid": "regular", "dir_grid": "circle", "scat": 0, "current": False, "breaking": True}
RING = {"grid": "regular", "dir_grid": "sector", "scat": 2, "current": True, "breaking": False}
CASE, CASE_RING, CASE_WIN, CASE_RHOG = "selftest", "selftest_ring", "selftest_win", "selftest_rhog"
NQ, MS, MD = 8, 12, 12
KP = np.array([3, 4, 5, 6, 7, 0, 4, 4])            # peak frequency bin of every point
JD = np.array([2, 5, 7, 9, 0, 11, 4, 4])           # peak direction bin
HS = [2.0, 3.0, 1.5, 1.0, 2.5, 0.8, 0.01]          # point 7 (index 6) is below the energy mask; point 8 is an exception fill
HMIN = math.sqrt(0.001) * 3.0
_HEAD = "PROJECT 'selftest' '1'\nMODE STATIONARY TWODIMENSIONAL\n"
_GRID = "CGRID REGULAR 0. 0. 0. 700. 0. 7 0 %s 12 0.05 0.1427 11\n"
_REQ = ("BLOCK 'COMPGRID' NOHEAD 't.mat' LAYOUT 3 HS TM01 DIR PDIR DSPR RTP TPS QB DISSURF UBOT\n"
        "TABLE 'PNTS' HEAD 's.tab' HS DIR\nTABLE 'PNTS' HEAD 'h.tab' HS DSPR QB DISSURF UBOT\nBLOCK 'COMPGRID' NOHEAD 'x.vtk' HS\nSPECOUT 'PNTS' SPEC1D ABS 's.spc'\n"
        "HOTFILE 'a.hot' UNFORMATTED\nCOMPUTE\nSTOP\n")
DECKS = {                                          # the synthetic suite cases of the self-test (registered deck + case.json)
    CASE: _HEAD + _GRID % "CIRCLE" + _REQ,
    CASE_RING: _HEAD + _GRID % "SECTOR 0. 90." + "INPGRID CURRENT 0. 0. 0. 1 1 100. 100.\nQC 2\nOFF BREAKING\n" + _REQ,
    CASE_WIN: _HEAD + _GRID % "CIRCLE" + "QUANTITY DIR FMIN 0.08 FMAX 0.12\n" + _REQ,
    CASE_RHOG: _HEAD + "SET INRHOG 1\n" + _GRID % "CIRCLE" + _REQ}
DK = {c: Deck(t) for c, t in DECKS.items()}
SHA = {c: hashlib.sha256(t.encode()).hexdigest() for c, t in DECKS.items()}
EXE = "0" * 56 + "selftest"


def registry(d):
    """Register the synthetic cases (deck + case.json with its hash) under d/cases and add the directory to the case
    registries of the comparator.  Returns the directory (the caller removes it from deck.CASE_DIRS at the end)."""
    root = os.path.join(d, "cases")
    for c, text in DECKS.items():
        os.makedirs(os.path.join(root, c), exist_ok=True)
        with open(os.path.join(root, c, "INPUT.swn"), "w") as f:
            f.write(text)
        with open(os.path.join(root, c, "case.json"), "w") as f:
            json.dump({"case": c, "deck": "INPUT.swn", "deck_sha256": SHA[c]}, f)
    if root not in deck_mod.CASE_DIRS:
        deck_mod.CASE_DIRS.append(root)
    return root


def bind_dir(d, case=CASE, outputs=None, **over):
    """run.json of a run directory (or of the directory of a single file): what binds case and deck to a run."""
    os.makedirs(d, exist_ok=True)
    run = {"case": case, "variant": "serial", "exe_sha256": EXE, "deck_sha256": SHA[case], "status": "ok", "iterations": 1,
           "outputs": {f: {} for f in (outputs or [])}}
    run.update(over)
    with open(os.path.join(d, "run.json"), "w") as f:
        json.dump(run, f)
    return d


def proposed(name, hmin=HMIN, all_calm=False, hmax=3.0):
    """The PROPOSED table `name` with the synthetic fixture of the self-test registered."""
    doc = copy.deepcopy(load_tolerances(os.path.join(TDIR, name + ".proposed.json")).doc)
    for c in DECKS:
        doc.setdefault("fixtures", {})[c] = {"role": "selftest", "effective_options": RING if c == CASE_RING else OPT, "Hsig_ref_max": hmax,
                                             "Hmin_m": hmin, "all_calm": all_calm}
    return Tolerances(doc, source=f"tests/tolerances/{name}.proposed.json + the synthetic fixtures of the self-test")


def fmut(ds, name, fn=None, **over):
    """Copy of the dataset with one field changed (fn: array -> array) or re-described (meta=, fill=, ...)."""
    f = ds[name]
    data = f.data()
    new = np.asarray(fn(np.array(data, copy=True)), np.asarray(data).dtype) if fn else data
    kw = dict(meta=f.meta, undefined=f.undefined, quirk=f.quirk, fill=f.fill, invalid=f.invalid, quantum=f.quantum)
    kw.update(over)
    out = OrderedDict(ds)
    out[name] = Field(name, f.kind, new, np.shape(new), f.dtype, **kw)
    return out


def without(ds, *names):
    return OrderedDict((k, v) for k, v in ds.items() if k not in names)


def at(i, v):
    def fn(a):
        a[i] = v
        return a
    return fn


def scale(c):
    def fn(a):
        a[:7] = a[:7] * F32(c)                                                 # the valid cells (cell 8 is the exception fill)
        return a
    return fn


def ulps(i, n):
    def fn(a):
        for _ in range(abs(n)):
            a[i] = np.nextafter(a[i], F32(np.inf if n > 0 else -np.inf))
        return a
    return fn


def deliver(ac, fq, dirs):
    """(RTpeak, TPsmoo, PkDir, witness) as SWAN's output routine delivers them for the spectra `ac` (swanout1.ftn
    3754-3860): bin period of the first strict maximum; three-bin fit (bin period at ISIGM = 1); direction of IDIRM.
    A point without a peak (and TPS at the last bin) has no value here (0; the caller marks the exception)."""
    w = spectral_peaks(ac, fq, dirs)
    k = w["fidx"]
    br, tbin, lo, hi = period_expected(w, k, True)
    rtp = np.where(k >= 0, tbin, 0.0).astype(F32)
    tps = np.where(br == 2, 0.5 * (lo + hi), np.where(br == 1, tbin, 0.0)).astype(F32)
    pkd = np.where(w["didx"] >= 0, np.mod(np.asarray(dirs, np.float64)[np.clip(w["didx"], 0, None)], 360.0), 0.0).astype(F32)
    return rtp, tps, pkd, w


def spectrum_of(p, k=None, j=None, amp=1.0):
    """Mutation of hot.AC2: the spectrum of point p rebuilt with its peak at frequency bin k and direction bin j."""
    k = KP[p] if k is None else k
    j = JD[p] if j is None else j
    W = {0: 1.0, 1: 0.6, 2: 0.2}

    def fn(a):
        for jj in range(MD):
            a[jj, :, p] = amp * W.get(min((jj - j) % MD, (j - jj) % MD), 0.0) * np.exp(-((np.arange(MS) - k) / 1.5) ** 2)
        return a
    return fn


def redeliver(ds, names=("RTpeak", "TPsmoo", "PkDir")):
    """The dataset with the delivered peak quantities recomputed from ITS OWN hot.AC2 (fills stay where they are)."""
    rtp, tps, pkd, _ = deliver(np.asarray(ds["hot.AC2"].data()), np.asarray(ds["hot.freq"].data()), np.asarray(ds["hot.dir"].data()))
    out = ds
    for n, v in (("RTpeak", rtp), ("TPsmoo", tps), ("PkDir", pkd)):
        if n in names:
            out = fmut(out, "t.mat." + n, lambda a, v=v: np.where(np.asarray(ds["t.mat." + n].fill), a, v.astype(F32)))
    return out


def outputs():
    """Delivered outputs of a synthetic fixture: hotfile axes and spectra at 8 points and typed block output with one
    exception fill (point 8).  Returns (dataset, registered fills)."""
    fq = (0.05 * 1.1 ** np.arange(MS)).astype(F32)
    dirs = (-165.0 + 30.0 * np.arange(MD)).astype(F32)
    sig = 2.0 * np.pi * fq.astype(np.float64)
    amp = np.array([1, 1, 1, 1, 1, 1, 1e-6, 0.0])
    W = {0: 1.0, 1: 0.6, 2: 0.2}
    ac = np.zeros((MD, MS, NQ), F32)
    for p in range(NQ):
        for j in range(MD):
            w = W.get(min((j - JD[p]) % MD, (JD[p] - j) % MD), 0.0)
            ac[j, :, p] = amp[p] * w * np.exp(-((np.arange(MS) - KP[p]) / 1.5) ** 2)
    ds = OrderedDict()
    hot = {"format": "hot-unformatted"}
    ds["hot.freq"] = Field("hot.freq", "real", fq, fq.shape, "<f4", meta=hot)
    ds["hot.dir"] = Field("hot.dir", "real", dirs, dirs.shape, "<f4", meta=hot)
    ds["hot.AC2"] = Field("hot.AC2", "spectrum", ac, ac.shape, "<f4", meta={"sigma": sig, "theta": np.radians(dirs.astype(np.float64))})
    rtp, tps, pkd, _ = deliver(ac, fq, dirs)                                       # what types 12 / 53 / 14 deliver for these spectra
    cols = {"Hsig": HS, "Tm01": [8, 9, 10, 12, 7, 6, 0.05], "Dir": [10, 359.99, 180, 270, 45, 90, 123],
            "PkDir": list(pkd[:7]), "Dspr": [30, 40, 25, 0.0, 35, 20, 50], "RTpeak": list(rtp[:7]),
            "TPsmoo": list(tps[:7]), "Qb": [0, 0.2, 1.0, 0.5, 0.01, 0, 0], "Ssurf": [0, 1e-3, 5e-2, 1e-2, 1e-4, 0, 0],
            "Ubot": [0.3, 0.5, 0.2, 0.1, 0.4, 0.05, 0.001]}
    mask = np.zeros(NQ, bool)
    mask[7] = True
    fills = {}
    for n, v in cols.items():
        a = np.zeros(NQ, F32)
        a[:7] = np.asarray(v, F32)
        a.view("<u4")[7] = np.uint32(FILL_SENTINEL)
        meta = _typed(n, "block", "mat5-f4")
        meta.pop("excv", None)
        ds["t.mat." + n] = Field("t.mat." + n, "real", a, a.shape, "<f4", meta=meta, fill=mask)
        fills["t.mat." + n] = {"n_fill": 1, "sha256": fill_digest(mask)}
    return ds, fills


def state(structured=True):
    """Savepoint records of one iteration with a convergence history (SWSTPC, PNUMS(21) = 1), 10 slots."""
    n = 10
    i = np.arange(n)
    dep = np.full(n, 5.0, F32)
    dep[5] = 0.01                                                           # dry (DEPMIN = 0.05)
    ds = OrderedDict()
    R = lambda name, a: ds.__setitem__(name, Field(name, "real", np.asarray(a, F32), np.shape(a), "<f4"))
    R("solve.scalars", [0.05, 2 * np.pi / MD, 0.0953, 100.0, 100.0, 9.81, np.pi])
    pn = np.zeros(30, F32)
    pn[20] = 1.0
    R("iter.pnums[iter=2]", pn)
    R("iter.COMPDA.JDP2[iter=2]", dep)
    if structured:
        h1 = (1.0 + 0.1 * i).astype(F32)
        h2 = (h1 + F32(0.03)).astype(F32)
        s1 = (0.6 + 0.01 * i).astype(F32)
        s2 = (s1 * F32(1.01)).astype(F32)
        s2[7] = F32(1e-20)                                                  # sentinel: DELTM = 0 there
        for nm, a in (("HSAC1", h1), ("HSAC2", h2), ("SACC1", s1), ("SACC2", s2)):
            R(f"iter.{nm}[iter=2,sweep=4]", a)
        ds.update(updates(ds))
    else:
        fq = (0.05 * 1.1 ** np.arange(MS)).astype(F32)
        sig = (F32(2.0) * F32(np.pi) * fq).astype(F32)
        R("solve.SPCSIG", sig)
        rng = np.random.default_rng(7)
        a1 = (rng.random((MD, MS, n)) + 0.1).astype(F32)
        a2 = (a1 * (1.0 + 0.05 * rng.random((MD, MS, n)))).astype(F32)
        R("iter.COMPDA.JDP2[iter=1]", dep)
        for it, a in ((1, a1), (2, a2)):
            ds[f"iter.AC2[iter={it}]"] = Field(f"iter.AC2[iter={it}]", "spectrum", a, a.shape, "<f4",
                                               meta={"sigma": sig.astype(np.float64), "theta": np.radians(-165.0 + 30.0 * np.arange(MD))})
        wet = dep > F32(0.05)
        scal = np.asarray(ds["solve.scalars"].data())
        out = {}
        for it, a in ((1, a1), (2, a2)):
            h, t = hs_tm_serial(a, sig, scal[2], scal[1])
            out[it] = (np.where(wet, h, F32(1e-20)), np.where(wet, t, F32(1e-20)))
        R("iter.COMPDA.JDHS[iter=2]", np.where(wet, np.abs(out[2][0] - out[1][0]), 0).astype(F32))
        R("iter.COMPDA.JDTM[iter=2]", np.where(wet, np.abs(out[2][1] - out[1][1]), 0).astype(F32))
    return ds


def state_tiny():
    """Unstructured savepoint records whose convergence updates contain the two updates of the critic's witness:
    DELHS = 2^-19 m = 1.9073486e-06 (one ulp32 of Hs in [16, 32)) at vertex 3 and DELTM = 3 x 2^-21 s = 1.4305115e-06
    (three ulp32 of Tm in [4, 8)) at vertex 7.  Returns (dataset, vertex of the JDHS update, vertex of the JDTM update)."""
    n, ph, qt = 10, 2, 6
    dep = np.full(n, 5.0, F32)
    ds = OrderedDict()
    R = lambda name, a: ds.__setitem__(name, Field(name, "real", np.asarray(a, F32), np.shape(a), "<f4"))
    R("solve.scalars", [0.05, 2 * np.pi / MD, 0.0953, 100.0, 100.0, 9.81, np.pi])
    pn = np.zeros(30, F32)
    pn[20] = 1.0
    R("iter.pnums[iter=2]", pn)
    fq = (0.11 * 1.1 ** np.arange(MS)).astype(F32)
    sig = (F32(2.0) * F32(np.pi) * fq).astype(F32)
    R("solve.SPCSIG", sig)
    scal = np.asarray(ds["solve.scalars"].data())
    one = lambda a: tuple(float(x[0]) for x in hs_tm_serial(a[:, :, None], sig, scal[2], scal[1]))
    rng = np.random.default_rng(11)
    a1 = (rng.random((MD, MS, n)) + 0.1).astype(F32)
    for p in range(n):                                                      # Hs = about 20 m at every vertex
        a1[:, :, p] = (a1[:, :, p] * F32((20.0 / one(a1[:, :, p])[0]) ** 2)).astype(F32)
    a2 = (a1 * (1.0 + 0.05 * rng.random((MD, MS, n)))).astype(F32)

    def bump(p, which, target):
        """a2(:, :, p) = a1(:, :, p) with the low-frequency bins raised one ulp at a time (which raises Hs and Tm) until
        the update of quantity `which` (0 Hs, 1 Tm) is exactly `target`."""
        h0 = one(a1[:, :, p])[which]
        b = a1[:, :, p].copy()
        for _ in range(400):
            for i in range(MS // 3):
                for j in range(MD):
                    b[j, i] = np.nextafter(b[j, i], F32(np.inf))
                    if abs(F32(one(b)[which]) - F32(h0)) == F32(target):
                        return b
        raise RuntimeError("selftest: no bump gives the update %r" % target)
    a2[:, :, ph] = bump(ph, 0, 2.0 ** -19)
    a2[:, :, qt] = bump(qt, 1, 3 * 2.0 ** -21)
    R("iter.COMPDA.JDP2[iter=1]", dep)
    R("iter.COMPDA.JDP2[iter=2]", dep)
    for it, a in ((1, a1), (2, a2)):
        ds[f"iter.AC2[iter={it}]"] = Field(f"iter.AC2[iter={it}]", "spectrum", a, a.shape, "<f4",
                                           meta={"sigma": sig.astype(np.float64), "theta": np.radians(-165.0 + 30.0 * np.arange(MD))})
    h1, t1 = hs_tm_serial(a1, sig, scal[2], scal[1])
    h2, t2 = hs_tm_serial(a2, sig, scal[2], scal[1])
    R("iter.COMPDA.JDHS[iter=2]", np.abs(h2 - h1).astype(F32))
    R("iter.COMPDA.JDTM[iter=2]", np.abs(t2 - t1).astype(F32))
    return ds, ph, qt


def updates(ds):
    """DELHS / DELTM as SWSTPC stores them (swancom1.ftn 9850-9872), from the history records of the dataset."""
    g = lambda nm: np.asarray(ds[f"iter.{nm}[iter=2,sweep=4]"].data(), F32)
    wet = np.asarray(ds["iter.COMPDA.JDP2[iter=2]"].data(), F32) > F32(0.05)
    pi2 = F32(2.0) * F32(np.pi)
    dh = np.where(wet, np.abs(g("HSAC2") - g("HSAC1")), F32(0)).astype(F32)
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        tm = np.abs((pi2 / g("SACC2")).astype(F32) - (pi2 / g("SACC1")).astype(F32)).astype(F32)
    sent = (np.abs(g("SACC2").astype(np.float64) - np.float64(F32(1e-20))) <= np.finfo(F32).tiny) | \
           (np.abs(g("SACC1").astype(np.float64) - np.float64(F32(1e-20))) <= np.finfo(F32).tiny)
    dt = np.where(wet & ~sent, tm, F32(0)).astype(F32)
    out = OrderedDict()
    for nm, a in (("JDHS", dh), ("JDTM", dt)):
        out[f"iter.COMPDA.{nm}[iter=2]"] = Field(f"iter.COMPDA.{nm}[iter=2]", "real", a, a.shape, "<f4")
    return out


def rehist(ds, **changes):
    """The dataset with a changed history / depth and updates that are consistent with it."""
    out = OrderedDict(ds)
    for nm, fn in changes.items():
        key = "iter.COMPDA.JDP2[iter=2]" if nm == "JDP2" else f"iter.{nm}[iter=2,sweep=4]"
        out = fmut(out, key, fn)
    out.update(updates(out))
    return out


def write_table(path, cols, fmts, head=True):
    """A SWAN table: cols = [(name, unit, values)]."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        if head:
            f.write("%\n%" + "".join(f"{n:>14s}" for n, _, _ in cols) + "\n%" + "".join(f"{'[' + u + ']':>14s}" for _, u, _ in cols) + "\n%\n")
        for row in zip(*[v for _, _, v in cols]):                       # a string is written as it is (another print format)
            f.write("".join(f" {(x if isinstance(x, str) else fmt % x):>13s}" for fmt, x in zip(fmts, row)) + "\n")
    return path


def write_spc(path, dens, locnum=None):
    """A SWAN 1-D spectral file (SPECOUT SPEC1D): dens (nloc, nfreq); locnum = the numbers of the LOCATION lines."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    nloc, nf = dens.shape
    with open(path, "w") as f:
        f.write("SWAN   1                                Swan standard spectral file, version\n$   selftest\nLOCATIONS\n%6d\n" % nloc)
        for p in range(nloc):
            f.write("%12.4f%12.4f\n" % (100.0 * p, 0.0))
        f.write("AFREQ\n%6d\n" % nf + "".join("%10.4f\n" % (0.05 * 1.1 ** k) for k in range(nf)))
        f.write("QUANT\n     1\nVaDens\nm2/Hz\n   -0.9900E+02\n")
        for p in range(nloc):
            f.write("LOCATION%6d\n" % (locnum[p] if locnum else p + 1) + "".join("%14.4E\n" % v for v in dens[p]))
    return path


def write_vts(path, hsig, tail=b"\n  </AppendedData>\n</VTKFile>\n"):
    """SWAN block output as VTK XML structured grid: Hsig + coordinates, appended raw."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    n = hsig.size
    xyz = np.zeros((n, 3), "<f4")
    xyz[:, 0] = np.arange(n)
    a, b = hsig.astype("<f4").tobytes(), xyz.tobytes()
    xml = ('<?xml version="1.0"?>\n<!-- selftest -->\n<VTKFile type="StructuredGrid" version="0.1" byte_order="LittleEndian">\n'
           f'  <StructuredGrid WholeExtent="0 {n - 1} 0 0 0 0">\n    <Piece Extent="0 {n - 1} 0 0 0 0">\n      <PointData>\n'
           '        <DataArray type="Float32" Name="Hsig" format="appended" offset="0"/>\n      </PointData>\n      <Points>\n'
           f'        <DataArray type="Float32" Name="coordinates" NumberOfComponents="3" format="appended" offset="{4 + len(a)}"/>\n'
           '      </Points>\n    </Piece>\n  </StructuredGrid>\n  <AppendedData encoding="raw">\n_')
    with open(path, "wb") as f:
        f.write(xml.encode() + struct.pack("<I", len(a)) + a + struct.pack("<I", len(b)) + b + tail)
    return path


def write_hot(path, ac, fq, dirs, chtime=None):
    """A SWAN unformatted hotfile of a mesh (OPTG = 5), gfortran sequential records (swanpre1.ftn BACKUP): version,
    project, NSTATM [, ITMOPT], OPTG, vertices, coordinates, frequencies, directions [, time], one spectrum per vertex."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    rec = lambda b: struct.pack("<i", len(b)) + b + struct.pack("<i", len(b))
    i4 = lambda v: rec(struct.pack("<i", v))
    n = ac.shape[2]
    out = [rec(b"SWAN   1" + b" " * 32), rec(b"selftest".ljust(16)), i4(1 if chtime else 0)]
    if chtime:
        out.append(i4(1))
    out += [i4(5), i4(n)] + [rec(np.array([100.0 * p, 0.0], "<f4").tobytes()) for p in range(n)]
    out += [i4(len(fq))] + [rec(np.array([v], "<f4").tobytes()) for v in fq] + [i4(len(dirs))] + [rec(np.array([v], "<f4").tobytes()) for v in dirs]
    if chtime:
        out.append(rec(chtime.encode().ljust(18)))
    out += [rec(np.asfortranarray(ac[:, :, p].astype("<f4")).tobytes(order="F")) for p in range(n)]
    with open(path, "wb") as f:
        f.write(b"".join(out))
    return path


def savepoint(path, opt, ddir, jhs_ulp=0):
    """A savepoint file with an option record (IWIND, ISURF, IQCM, ICUR) and the directional step: what binds the
    effective options to a run that has no run.json.  jhs_ulp: JHS of one point one ulp up."""
    from .selftest import base as sp_base, mutate as sp_mutate, write_swgsp
    recs = [(n, ("IWIND,ISURF,IQCM,ICUR" if n == "iter.opt.names" else np.array(opt, "<i4") if n == "iter.opt" else a), k, c)
            for n, a, k, c in sp_base()]
    recs.insert(5, ("solve.scalars", np.array([0.05, ddir, 0.0953, 100.0, 100.0, 9.81, np.pi], "<f4"), {}, 0))
    if jhs_ulp:
        def bump(a):
            a = np.array(a, copy=True)
            a[3, 1] = np.nextafter(a[3, 1], np.float32(np.inf))
            return a
        recs = sp_mutate(recs, "iter.COMPDA", bump)
    write_swgsp(path, recs)
    return path


def pair_docs(tables):
    """The 28 pair documents of a complete replay as `twin replay` writes them (identities only): what `twin merge`
    checks before it merges anything."""
    from .twin import CALIBRATION, HELD_OUT, TABLES, TWINS, pin_exe
    ident = {"comparator": comparator_identity(),
             "tables": {name: hashlib.sha256(open(os.path.join(tables, fn), "rb").read()).hexdigest() for name, fn in TABLES}}
    exe = {"serial": pin_exe(), "inst": "e" * 64, "o0": "a" * 64, "o0i": "b" * 64, "fma": "c" * 64, "fmai": "d" * 64}
    files = []
    for c in CALIBRATION + HELD_OUT:
        dsha = deck_mod.case_deck_sha256(c)
        for tw, itw in TWINS:
            runs = {v: {"case": c, "variant": v, "deck_sha256": dsha, "exe_sha256": exe[v]} for v in ("serial", "inst", tw, itw)}
            t = {"twin_run_ok": True, "inst_outputs_equal_serial": True, "savepoint_twin_outputs_equal_pristine_twin": True,
                 "identity": dict(copy.deepcopy(ident), runs=runs), "outputs": {}, "iterations": [1, 1]}
            outer = {v: (dict(status="ok", exit_code=0, iterations=1, wall_s=1.0, **runs[v]) if v in runs else None)
                     for v in ("serial", "inst", "o0", "o0i", "fma", "fmai")}        # as twin.runinfo records them
            files.append((f"{c}.{tw}.json", {"case": c, "inst_outputs_equal_serial": True, "runs": outer, "twins": {tw: t}}))
    return files


def run_new(d, checks, sp_ref, sp_same):
    P = lambda n: os.path.join(d, n)

    def record(name, doc, expect, reason=None, exact=None, want=None, tag=None):
        why = "; ".join(doc["fail_reasons"])
        ok = doc["verdict"] == expect
        if ok and reason:
            ok = reason in why
        if ok and exact is not None:
            ok = doc["fail_reasons"] == ([exact] if isinstance(exact, str) else list(exact))
        if ok and want is not None:
            ok = bool(want(doc))
        checks.append({"check": name, "expected": expect, "got": doc["verdict"], "expected_reason": exact if exact is not None else reason,
                       "fail_reasons": doc["fail_reasons"][:4], "ok": bool(ok), "tag": tag})

    def fact(name, ok, detail, tag=None):
        checks.append({"check": name, "expected": "TRUE", "got": "TRUE" if ok else "FALSE", "expected_reason": None,
                       "fail_reasons": [detail], "ok": bool(ok), "tag": tag})

    def mem(name, ref, cand, expect, reason=None, exact=None, want=None, tag=None, tol=None, case=CASE, deck="case", **kw):
        """In-memory comparison: the deck of the (synthetic) case gives the effective options and the output frames."""
        deck = DK.get(case, DK[CASE]) if deck == "case" else deck
        record(name, compare(ref, cand, tol, case=case, deck=deck, **kw), expect, reason, exact, want, tag)

    B = lambda path, case=CASE: (bind_dir(os.path.dirname(path), case), path)[1]      # a file of a run of the registered case

    def table(rows, **top):
        return Tolerances(dict({"schema": "swg-tolerance-2", "status": "selftest", "observables": rows}, **top), source="selftest")

    # ------------------------------------------------------------------------------------------------- schema
    good = {"match": "COMPDA", "class": "real", "rel": 1e-5, "calm_frac": 1e-6, "abs_calm_frac": 1e-7}
    for name, doc, why, tag in (
            ("mutant: unknown metric key in a tolerance row (abs_error_maxx)", {"observables": [dict(good, abs_error_maxx=0.01)]}, "unknown key", "unknown-metric-key"),
            ("mutant: a metric key of another class (point_energy_l1_rel_max on class real)", {"observables": [dict(good, point_energy_l1_rel_max=0.01)]}, "unknown key", "unknown-metric-key"),
            ("mutant: missing required key (class real without abs_calm_frac)", {"observables": [{k: v for k, v in good.items() if k != "abs_calm_frac"}]}, "requires key", None),
            ("mutant: schema swg-tolerance-1 table", {"schema": "swg-tolerance-1", "observables": [good]}, "older tables are not accepted", None),
            ("mutant: unknown top-level key", {"observables": [good], "tolerance_scale": 2.0}, "unknown top-level key", None),
            ("mutant: default class other than exact", {"observables": [good], "default": {"class": "real"}}, "default must be", None),
            ("mutant: a pending row that is not exact", {"observables": [dict(good, qualification="pending")]}, "pending", None),
            ("mutant: negative tolerance", {"observables": [dict(good, rel=-1.0)]}, "non-negative", None),
            ("mutant: unknown tolerance class", {"observables": [{"match": "COMPDA", "class": "approx"}]}, "unknown tolerance class", None)):
        doc = dict({"schema": "swg-tolerance-2", "status": "selftest"}, **doc)
        fn = P("bad_%d.json" % len(checks))
        with open(fn, "w") as f:
            json.dump(doc, f)
        r = compare_paths(sp_ref, sp_same, fn, fills={})
        record(name, r, "FAIL", why, want=lambda x: x["fail_reasons"][0].startswith("invalid tolerance table") and x["fields_compared"] == 0, tag=tag)
    for name in ("outputs", "state.freerun", "state.lockstep"):
        t = load_tolerances(os.path.join(TDIR, name + ".proposed.json"))
        fact(f"control: tests/tolerances/{name}.proposed.json is a valid swg-tolerance-2 table with status PROPOSED",
             t.doc["status"].startswith("PROPOSED") and "APPROVED" not in t.doc["status"].split(" - ")[0], t.doc["status"])

    # ---------------------------------------------------------------------------- delivered outputs (PROPOSED table)
    ds, fills = outputs()
    TO = proposed("outputs")
    M = lambda name, cand, expect, reason=None, exact=None, want=None, tag=None, ref=None, **kw: mem(
        name, ref if ref is not None else ds, cand, expect, reason, exact, want, tag, tol=kw.pop("tol", TO), fills=kw.pop("fills", fills), **kw)
    res = lambda doc, f: next(r for r in doc["results"] if r["field"] == f)
    M("control: identical delivered outputs under the PROPOSED outputs table (no pending row: QB / DISSURF / UBOT are bounded rows)", ds, "PASS",
      want=lambda x: len(x["pending_fields"]) == 0 and x["masked_exception_fill"] == 10)
    M("control: excluded counts are kept on an identical direction field (fill, energy mask, mask provenance)", ds, "PASS",
      want=lambda x: res(x, "t.mat.Dir").get("masked_exception_fill") == 1 and res(x, "t.mat.Dir")["circular"]["n_excluded_by_mask"] == 1
      and res(x, "t.mat.Dir")["circular"]["n_compared"] == 6 and res(x, "t.mat.Dir")["circular"]["mask"]["mask_min_source"] == f"fixtures.{CASE}.Hmin_m")
    # -- extrema over validated values only (the exception fill used to make min / max NaN: every bound check was vacuous)
    qb = fmut(ds, "t.mat.Qb", at(2, 1.0001))
    TQB = table([{"match": r"\.Qb$", "class": "real", "rel": 1e-3, "calm_frac": 0.01, "abs_calm_frac": 1e-6, "min": 0, "max": 1}])
    raw = np.asarray(qb["t.mat.Qb"].data())
    fact("control (fail-first): the extremum over the raw block field with one exception fill is NaN, so `max > 1` was false",
         math.isnan(float(raw.max())) and not (float(raw.max()) > 1.0), f"max(raw) = {float(raw.max())}")
    M("mutant: QB = 1.0001 at a valid cell of a block field with 1 registered exception fill (class real, max = 1)", qb, "FAIL",
      exact="t.mat.Qb: bounds", tol=TQB, only=r"\.Qb$", tag="mat-fill-qb-1.0001",
      want=lambda x: res(x, "t.mat.Qb")["bounds"]["cand_max"] > 1.0 and res(x, "t.mat.Qb")["masked_exception_fill"] == 1)
    M("mutant: QB = 1.0001 with 1 registered exception fill, PROPOSED outputs table", qb, "FAIL", "t.mat.Qb: bounded,bounds", tag="mat-fill-qb-1.0001")
    M("mutant: QB = -1e-6 at a valid cell", fmut(ds, "t.mat.Qb", at(0, -1e-6)), "FAIL", "bounds")
    M("control: QB exactly 1 (the bound itself) at a valid cell, class real", fmut(ds, "t.mat.Qb", at(1, 1.0)), "FAIL", exact="t.mat.Qb: rel", tol=TQB, only=r"\.Qb$")
    # -- HS, Tm01
    M("control: Hsig 3.000 -> 3.009 m (rel 0.003, 9 mm)", fmut(ds, "t.mat.Hsig", at(1, 3.009)), "PASS")
    M("mutant: Hsig 3.000 -> 3.012 m (inside rel = 0.005, beyond abs_error_max = 0.01 m)", fmut(ds, "t.mat.Hsig", at(1, 3.012)), "FAIL",
      exact="t.mat.Hsig: abs-error-max")
    M("mutant: negative Hsig at a calm point", fmut(ds, "t.mat.Hsig", at(6, -0.001)), "FAIL", "bounds")
    M("control: Tm01 one ulp off at a calm value (2-ulp conversion budget)", fmut(ds, "t.mat.Tm01", ulps(6, 1)), "PASS")
    M("mutant: Tm01 four ulp off at a calm value", fmut(ds, "t.mat.Tm01", ulps(6, 4)), "FAIL", exact="t.mat.Tm01: calm")
    M("mutant: Tm01 12.00 -> 12.06 s (inside rel = 0.01, beyond abs_error_max = 0.05 s)", fmut(ds, "t.mat.Tm01", at(3, 12.06)), "FAIL",
      exact="t.mat.Tm01: abs-error-max")
    # -- directions: validity before masking, range, reference-only mask, compared count
    M("control: direction 359.99 -> 0.005 deg (wrap, 0.015 deg)", fmut(ds, "t.mat.Dir", at(1, 0.005)), "PASS")
    M("control: direction 5 deg off below the reference energy mask", fmut(ds, "t.mat.Dir", at(6, 128.0)), "PASS")
    M("mutant: direction 5 deg off above the energy mask", fmut(ds, "t.mat.Dir", at(2, 185.0)), "FAIL", exact="t.mat.Dir: circular")
    M("mutant: direction 400 deg below the energy mask (range of every valid angle)", fmut(ds, "t.mat.Dir", at(6, 400.0)), "FAIL",
      exact="t.mat.Dir: angle-range")
    M("mutant: NaN direction below the energy mask (validity before masking)", fmut(ds, "t.mat.Dir", at(6, np.nan)), "FAIL", "t.mat.Dir: nonfinite")
    M("mutant: the energy-mask field of the direction is not delivered", without(ds, "t.mat.Hsig"), "FAIL", "t.mat.Dir: mask-field-missing",
      ref=without(ds, "t.mat.Hsig"))
    M("mutant: no frozen mask threshold for this fixture", ds, "FAIL", "t.mat.Dir: mask-min-not-frozen", case="not-registered")
    M("mutant: the mask excludes every point of an energetic fixture (zero compared count)", ds, "FAIL", "t.mat.Dir: no-compared-points",
      tol=proposed("outputs", hmin=10.0))
    M("control: zero compared count on a fixture registered as all-calm", ds, "PASS", tol=proposed("outputs", hmin=10.0, all_calm=True))
    M("mutant: all-calm fixture, but the candidate has energy above the threshold", fmut(ds, "t.mat.Hsig", at(1, 20.0)), "FAIL",
      "t.mat.Dir: all-calm-mask-differs", tol=proposed("outputs", hmin=10.0, all_calm=True), only=r"\.Dir$|\.Hsig$")
    low = fmut(fmut(ds, "t.mat.Hsig", at(2, 0.01)), "t.mat.Dir", at(2, 185.0))
    M("mutant: wrong direction where the CANDIDATE energy is below the mask (the mask is the reference's)", low, "FAIL", "t.mat.Dir: circular")
    # -- scope of the direction rules (critic review 2026-12-06, finding 5)
    M("mutant: DIR with a frequency window (QUANTITY DIR FMIN FMAX) against the full-band Hsig mask", fmut(ds, "t.mat.Dir", at(2, 180.01)), "FAIL",
      "t.mat.Dir: mask-window-mismatch", case=CASE_WIN, tag="windowed-dir")
    M("mutant: the windowed DIR is not judged with a tolerance even when it is identical (unqualified: fail closed)", ds, "FAIL",
      "t.mat.Dir: mask-window-mismatch", case=CASE_WIN, tag="windowed-dir")
    multi = Deck(DECKS[CASE].replace("BLOCK ", "QUANTITY TM01 FMIN 0.02 DIR FMIN 0.08 FMAX 0.12\nBLOCK ", 1))
    fact("control: `QUANTITY TM01 FMIN 0.02 DIR FMIN 0.08 FMAX 0.12` gives TM01 AND DIR the settings of the last clause (swanpre1.ftn:2241-2312: "
         "QR is overwritten per clause and applied to every quantity of the command); `QUANTITY DIR FMIN 0.08 HS` leaves both full-band; "
         "`EXC` is no spelling of the item EXCV (ocpcre.ftn INDBLE: the user's keyword must begin with the item name)",
         multi.integration(13) == {"FMIN": 0.08, "FMAX": 0.12} == multi.integration(11) and multi.integration(10) == {}
         and Deck("QUANTITY DIR FMIN 0.08 HS").integration(13) == {} and "unresolved" in Deck("QUANTITY HS EXC -9").integration(10)
         and Deck("QUANTITY HS EXCV -7").exception_value(10) == -7.0 and Deck("QUANTITY HS 0.1 10 -5").exception_value(10) == -5.0,
         f"TM01 {multi.integration(11)} DIR {multi.integration(13)} HS {multi.integration(10)}")
    M("mutant: DIR windowed by the SECOND clause of `QUANTITY TM01 FMIN 0.02 DIR FMIN 0.08 FMAX 0.12`, 0.01 deg off, full-band Hsig mask",
      fmut(ds, "t.mat.Dir", at(2, 180.01)), "FAIL", exact="t.mat.Dir: mask-window-mismatch", deck=multi, tag="quantity-clauses")
    # -- explicit default values (critic review 2026-12-06, pass 3): SWAN tests every real item against its default
    #    (`IF (QR(8).NE.999.)`, `IF (QR(9).NE.-999.)`, swanpre1.ftn:2268-2310), so `FMIN 999 FMAX -999` keeps the earlier window
    win = "QUANTITY DIR FMIN 0.08 FMAX 0.12\n"
    sent = Deck(DECKS[CASE].replace("BLOCK ", win + "QUANTITY HS FMIN 0.02 DSPR DIR FMIN 999 FMAX -999\nBLOCK ", 1))
    omit = Deck(DECKS[CASE].replace("BLOCK ", win + "QUANTITY HS FMIN 0.02 DSPR DIR\nBLOCK ", 1))
    full = Deck(DECKS[CASE].replace("BLOCK ", "QUANTITY HS FMIN 0.02 DSPR DIR FMIN 999.0 FMAX -9.99E2\nBLOCK ", 1))
    ivts = sorted(QUANTITIES)
    fact("control: `QUANTITY DIR FMIN 0.08 FMAX 0.12` + `QUANTITY HS FMIN 0.02 DSPR DIR FMIN 999 FMAX -999`: DIR keeps [0.08, 0.12], HS and DSPR "
         "stay full-band, every definition equals the deck that omits the defaults; `FMIN 999.0 FMAX -9.99E2` alone is full-band (REAL "
         "compare, ocpcre.ftn INREAL); `EXCV 999` keeps an earlier exception value (swanpre1.ftn:2268-2272)",
         sent.integration(13) == {"FMIN": 0.08, "FMAX": 0.12} and sent.integration(10) == {} == sent.integration(16)
         and all(sent.integration(i) == omit.integration(i) and sent.exception_value(i) == omit.exception_value(i) for i in ivts)
         and all(full.integration(i) == {} for i in ivts)
         and Deck("QUANTITY HS EXCV -7\nQUANTITY HS EXCV 999").exception_value(10) == -7.0
         and Deck("QUANTITY HS LEXP 0 HEXP 50 EXCV 999.").exception_value(10) == QUANTITIES[10][4],
         f"DIR {sent.integration(13)} HS {sent.integration(10)} DSPR {sent.integration(16)} (omitted: DIR {omit.integration(13)} "
         f"HS {omit.integration(10)} DSPR {omit.integration(16)}; full {full.integration(13)})")
    M("mutant: Dir 180 -> 180.0099945 deg under `QUANTITY HS FMIN 0.02 DSPR DIR FMIN 999 FMAX -999` after an earlier DIR window (Dir stays "
      "windowed, its Hsig mask is full-band; --only Dir: Dir + its Hsig mask)", fmut(ds, "t.mat.Dir", at(2, 180.0099945)), "FAIL", exact="t.mat.Dir: mask-window-mismatch",
      deck=sent, tag="quantity-sentinel", only=r"\.Dir$")
    for nm, dk in (("explicit defaults", sent), ("omitted defaults", omit), ("earlier window only", DK[CASE_WIN])):
        M(f"control: identical outputs, --only Dir, `{nm}` deck: the windowed Dir fails closed exactly like every windowed Dir", ds,
          "FAIL", exact="t.mat.Dir: mask-window-mismatch", deck=dk, only=r"\.Dir$")
    M("control: identical outputs under `QUANTITY HS FMIN 0.02 DSPR DIR FMIN 999.0 FMAX -9.99E2` alone (all full-band)", ds, "PASS", deck=full)
    M("mutant: a direction rule without any deck (the window of field and mask cannot be verified)", ds, "FAIL", "t.mat.Dir: mask-window-unverified",
      deck=None, options=OPT)
    M("mutant: --only DIR while the candidate does not deliver the Hsig of the mask", without(ds, "t.mat.Hsig"), "FAIL",
      "t.mat.Dir: mask-field-missing-in-candidate", only=r"\.Dir$", tag="only-dir-missing-hsig",
      want=lambda x: "t.mat.Hsig" in x["missing_in_candidate"] and x["dependencies"].get("t.mat.Hsig") == "t.mat.Dir")
    M("mutant: --only DIR with a candidate Hsig that fails its own row (a dependency is judged too)", fmut(ds, "t.mat.Hsig", at(1, 3.5)), "FAIL",
      "t.mat.Hsig: rel", only=r"\.Dir$", tag="only-dir-missing-hsig", want=lambda x: res(x, "t.mat.Hsig").get("dependency_of") == "t.mat.Dir")
    M("mutant: the frozen Hmin_m was derived from another reference (registered Hsig_ref_max 3.0, this reference 4.0)", fmut(ds, "t.mat.Hsig", at(1, 4.0)),
      "FAIL", "t.mat.Dir: mask-min-not-of-this-reference", ref=fmut(ds, "t.mat.Hsig", at(1, 4.0)))
    van = fmut(ds, "t.mat.Dspr", at(2, 70.0))                                     # FF = 1 - (70 pi / 180)^2 / 2 = 0.25 < 0.5
    _fr = lambda x: x["fail_reasons"]
    tns = copy.deepcopy(TO.doc)
    for r in tns["observables"]:
        if r["match"] == r"\.Dir$":
            r["resultant_scaled"] = False
    TNS = Tolerances(tns, source="selftest: outputs with resultant_scaled off")
    ffv = 1.0 - (float(F32(70.0)) * math.pi / 180.0) ** 2 / 2.0
    limv = 0.02 * 0.5 / ffv                                                       # abs x resultant_min / FF_ref = 0.0394 deg
    M(f"control: direction 0.01 deg off where the reference Dspr witnesses a vanishing resultant (FF = {ffv:.4f} < resultant_min): "
      f"limit abs x resultant_min / FF_ref = {limv:.4f} deg (rule dir-vanishing-resultant)", fmut(van, "t.mat.Dir", at(2, 180.01)), "PASS", ref=van,
      want=lambda x: res(x, "t.mat.Dir")["circular"]["vanishing"]["n_vanishing"] == 1)
    fact("control (fail-first): without resultant_scaled the same 0.01 deg at FF = 0.25 failed as unwitnessed-direction",
         _fr(compare(van, fmut(van, "t.mat.Dir", at(2, 180.01)), TNS, case=CASE, deck=DK[CASE], fills=fills)) == ["t.mat.Dir: unwitnessed-direction"],
         str(_fr(compare(van, fmut(van, "t.mat.Dir", at(2, 180.01)), TNS, case=CASE, deck=DK[CASE], fills=fills))))
    M(f"mutant: direction 0.05 deg off at FF = {ffv:.4f} (beyond {limv:.4f} deg: the same first-moment error as 0.1 deg at FF = 0.5)",
      fmut(van, "t.mat.Dir", at(2, 180.05)), "FAIL", exact="t.mat.Dir: vanishing-resultant", ref=van, tag="dir-vanishing-resultant")
    M("mutant: direction 0.05 deg off at a witnessed resultant FF = 0.90 (the circular abs = 0.02 deg applies)",
      fmut(ds, "t.mat.Dir", at(2, 180.05)), "FAIL", exact="t.mat.Dir: circular", tag="dir-vanishing-resultant")
    vnan = fmut(ds, "t.mat.Dspr", at(2, np.nan))
    M("mutant: 0.01 deg off where the reference Dspr is no valid witness (NaN): the direction must be identical",
      fmut(vnan, "t.mat.Dir", at(2, 180.01)), "FAIL", "t.mat.Dir: unwitnessed-direction", ref=vnan, only=r"\.Dir$", tag="dir-vanishing-resultant")
    M("control: the same 0.01 deg where the resultant is witnessed (Dspr = 25 deg, FF = 0.90)", fmut(ds, "t.mat.Dir", at(2, 180.01)), "PASS")
    M("mutant: direction 0.01 deg off and no Dspr delivered with it (no witness of the resultant)", fmut(without(ds, "t.mat.Dspr"), "t.mat.Dir", at(2, 180.01)),
      "FAIL", exact="t.mat.Dir: unwitnessed-direction", ref=without(ds, "t.mat.Dspr"))
    # -- peak direction: IDIRM of each path from its own co-located spectrum (finding 3)
    M("control: peak direction 5e-5 deg off, same bin", fmut(ds, "t.mat.PkDir", lambda a: at(0, a[0] + F32(5e-5))(a)), "PASS")
    M("mutant: delivered peak direction in the neighbouring directional bin while the candidate's own spectrum elects the oracle's bin",
      fmut(ds, "t.mat.PkDir", lambda a: at(0, a[0] + F32(30.0))(a)), "FAIL", "peak-witness-inconsistent")
    dshift = redeliver(fmut(ds, "hot.AC2", spectrum_of(0, j=JD[0] + 1)))
    M("mutant: the candidate's spectrum elects the neighbouring directional bin and its PkDir follows (another winner)", dshift, "FAIL",
      "t.mat.PkDir: circular,peak-index", only=r"\.PkDir$")
    M("control: hot.dir one ulp off", fmut(ds, "hot.dir", ulps(3, 1)), "PASS")
    M("mutant: hot.dir 2e-4 deg off", fmut(ds, "hot.dir", lambda a: at(3, a[3] + F32(2e-4))(a)), "FAIL", exact="hot.dir: abs")
    M("mutant: hot.dir in reversed order", fmut(ds, "hot.dir", lambda a: a[::-1].copy()), "FAIL", "axis-order", only=r"^hot\.dir$")
    # -- Dspr
    M("control: zero spread -> 0.02 deg (below the small-angle floor 0.028 deg)", fmut(ds, "t.mat.Dspr", at(3, 0.02)), "PASS")
    M("mutant: zero spread -> 0.05 deg", fmut(ds, "t.mat.Dspr", at(3, 0.05)), "FAIL", exact="t.mat.Dspr: bounded")
    M("control: Dspr 40 -> 40.09 deg (below the 0.1 deg cap)", fmut(ds, "t.mat.Dspr", at(1, 40.09)), "PASS")
    M("mutant: Dspr 40 -> 40.15 deg (inside rel = 0.005, beyond the 0.1 deg cap)", fmut(ds, "t.mat.Dspr", at(1, 40.15)), "FAIL", exact="t.mat.Dspr: bounded")
    top = math.degrees(math.sqrt(2.0))
    M("control: Dspr at the range end sqrt(2) 180/pi in reference and candidate (FP32 endpoint rounding)", fmut(ds, "t.mat.Dspr", at(6, top)), "PASS",
      ref=fmut(ds, "t.mat.Dspr", at(6, top)))
    M("mutant: Dspr = 81.03 deg in reference AND candidate (physical range, independent of the reference)", fmut(ds, "t.mat.Dspr", at(6, 81.03)), "FAIL",
      exact="t.mat.Dspr: bounds", ref=fmut(ds, "t.mat.Dspr", at(6, 81.03)))
    # -- RTpeak (IVTYPE 12) and TPS (IVTYPE 53)
    fq = np.asarray(ds["hot.freq"].data())
    tk = (F32(2.0) * F32(np.pi)) / (F32(2.0) * F32(np.pi) * fq)
    wit = spectral_peaks(np.asarray(ds["hot.AC2"].data()), fq, np.asarray(ds["hot.dir"].data()))
    fact("control: the witness of the synthetic spectra elects the constructed bins (ISIGM, IDIRM) and no bin at the empty point",
         list(wit["fidx"][:7]) == list(KP[:7]) and list(wit["didx"][:7]) == list(JD[:7]) and wit["fidx"][7] == -1,
         f"ISIGM {list(wit['fidx'] + 1)} IDIRM {list(wit['didx'] + 1)}")
    pk = lambda x, f: res(x, f)["peak"]
    M("control: RTpeak one ulp off, same bin", fmut(ds, "t.mat.RTpeak", ulps(0, 1)), "PASS",
      want=lambda x: pk(x, "t.mat.RTpeak")["witness"]["available"] and pk(x, "t.mat.RTpeak")["n_witnessed"] == 7)
    M("mutant: RTpeak four ulp off, same bin", fmut(ds, "t.mat.RTpeak", ulps(0, 4)), "FAIL", exact="t.mat.RTpeak: peak-value")
    fshift = fmut(ds, "hot.AC2", spectrum_of(0, k=KP[0] + 1))
    M("mutant: the candidate's spectrum elects the neighbouring frequency bin and its RTpeak follows (one-bin shift: another winner)",
      redeliver(fshift), "FAIL", "t.mat.RTpeak: peak-index", only=r"\.RTpeak$", tag="rtpeak-one-bin-shift",
      want=lambda x: pk(x, "t.mat.RTpeak")["first_index"]["ref_bin"] == KP[0] + 1 and pk(x, "t.mat.RTpeak")["first_index"]["cand_bin"] == KP[0] + 2)
    M("mutant: the winner one bin towards lower frequency, delivered values follow", redeliver(fmut(ds, "hot.AC2", spectrum_of(4, k=KP[4] - 1))), "FAIL",
      "t.mat.RTpeak: peak-index", only=r"\.RTpeak$", tag="rtpeak-one-bin-shift")
    M("mutant: delivered RTpeak in the neighbouring bin while the candidate's own spectrum elects the oracle's bin",
      fmut(ds, "t.mat.RTpeak", at(0, tk[KP[0] + 1])), "FAIL", "t.mat.RTpeak: peak-witness-inconsistent")
    # stale indices (finding 3, [M] by the critic: a spectral perturbation moved both winning indices, the stale PkDir,
    # RTpeak and TPsmoo all passed because the indices were inferred from the delivered values)
    stale_pk = fmut(ds, "hot.AC2", spectrum_of(0, k=KP[0] + 1, j=JD[0] + 1))
    fact("control (fail-first): the stale delivered peak values of that mutant are identical to the oracle's (nothing to see in the answer)",
         all(np.array_equal(np.asarray(stale_pk["t.mat." + q].data()).view("<u4"), np.asarray(ds["t.mat." + q].data()).view("<u4"))
             for q in ("PkDir", "RTpeak", "TPsmoo")), "bitwise equal PkDir, RTpeak, TPsmoo")
    M("mutant: the candidate's spectrum moved both winning indices (ISIGM, IDIRM) but PkDir, RTpeak and TPsmoo are stale", stale_pk, "FAIL",
      "peak-witness-inconsistent", tag="stale-peak-indices",
      want=lambda x: all("peak-witness-inconsistent" in res(x, "t.mat." + q)["reasons"] for q in ("PkDir", "RTpeak", "TPsmoo"))
      and pk(x, "t.mat.RTpeak")["candidate"]["first"]["witness_bin"] == KP[0] + 2)
    M("mutant: stale peak indices under --only on the three peak fields (the spectrum is a dependency)", stale_pk, "FAIL",
      "t.mat.RTpeak: peak-witness-inconsistent", only=r"\.(PkDir|RTpeak|TPsmoo)$", tag="stale-peak-indices",
      want=lambda x: x["dependencies"].get("hot.AC2") is not None)
    offbin = fmut(ds, "t.mat.RTpeak", at(0, 1.03 * tk[KP[0]]))
    M("mutant: reference and candidate deliver an RTpeak that is no bin period of their spectrum", offbin, "FAIL", "reference-witness-inconsistent",
      ref=offbin)
    nofreq = without(ds, "hot.freq")
    M("control: no witness (frequency axis not delivered), identical peak fields: exact comparison, witness reported unavailable", nofreq, "PASS",
      ref=nofreq, want=lambda x: pk(x, "t.mat.RTpeak")["witness"]["available"] is False and pk(x, "t.mat.RTpeak")["n_unwitnessed"] == 7)
    M("mutant: RTpeak one ulp off without the witness (no tolerance is applied)", fmut(nofreq, "t.mat.RTpeak", ulps(0, 1)), "FAIL",
      exact="t.mat.RTpeak: peak-witness-missing", ref=nofreq)
    M("mutant: TPS 2e-6 relative off without the witness", fmut(nofreq, "t.mat.TPsmoo", lambda a: at(0, a[0] * F32(1 + 2e-6))(a)), "FAIL",
      exact="t.mat.TPsmoo: peak-witness-missing", ref=nofreq)
    # near tie of the two highest bins: either bin is consistent with a path's own witness, the paths must still agree
    def tied(a):
        spectrum_of(2)(a)
        for _ in range(4):
            e = spectral_peaks(a, fq, np.asarray(ds["hot.dir"].data()))["etd"][2]
            a[:, KP[2] + 1, 2] = (a[:, KP[2] + 1, 2] * F32(e[KP[2]] / e[KP[2] + 1])).astype(F32)
        return a
    tie_ds = redeliver(fmut(ds, "hot.AC2", tied))
    wt = spectral_peaks(np.asarray(tie_ds["hot.AC2"].data()), fq, np.asarray(ds["hot.dir"].data()))
    fact("control: the two highest frequency bins of point 3 tie within summation round-off",
         wt["fmargin"][2] <= _tie(MD) and {int(wt["fidx"][2]), int(wt["falt"][2])} == {int(KP[2]), int(KP[2]) + 1},
         f"relative margin {wt['fmargin'][2]:.3g} <= {_tie(MD):.3g}")
    other = fmut(tie_ds, "t.mat.RTpeak", at(2, tk[int(wt["falt"][2])]))
    M("control: RTpeak of the runner-up bin of a round-off tie in reference and candidate (consistent with the witness)", other, "PASS",
      ref=other, only=r"\.RTpeak$", want=lambda x: pk(x, "t.mat.RTpeak")["reference"]["witness"]["n_ties_within_roundoff"] >= 1)
    M("mutant: the paths deliver different bins of a round-off tie (the winner is an exact observable)", other, "FAIL",
      "t.mat.RTpeak: peak-index", ref=tie_ds, only=r"\.RTpeak$")
    # tie shifts (critic review 2026-12-06, pass 2, finding 3, [M] peak.json): one FP32 word moves the strict winner out of an
    # exact tie; the delivered answer must never pick the runner-up for the candidate
    ac0, hdirs = np.asarray(ds["hot.AC2"].data()), np.asarray(ds["hot.dir"].data())
    wpk = lambda a: spectral_peaks(a, fq, hdirs)
    v = ac0.copy()
    v[:, :, 0] = 0
    v[0, 3, 0] = v[5, 3, 0] = F32(1)                                             # exact directional tie of bins 1 and 6
    g = v.copy()
    g[5, 3, 0] = np.nextafter(F32(1), F32(2))                                    # one upward ulp: IDIRM 1 -> 6
    tie_r = redeliver(fmut(ds, "hot.AC2", lambda a: v))
    tie_c = fmut(tie_r, "hot.AC2", lambda a: g)                                  # spectrum moved, delivered values stale
    fact("control: the directional tie shift moves IDIRM 1 -> 6 with relative margins 0 (reference) and 2.2e-7 (candidate), both <= the "
         "round-off band, and the stale PkDir is the oracle's 195 deg where the candidate's winner is 345 deg",
         int(wpk(v)["didx"][0]) == 0 and int(wpk(g)["didx"][0]) == 5 and wpk(v)["dmargin"][0] == 0.0 and 0 < wpk(g)["dmargin"][0] <= _tie(MS)
         and float(np.asarray(tie_c["t.mat.PkDir"].data())[0]) == 195.0 and float(np.asarray(redeliver(tie_c)["t.mat.PkDir"].data())[0]) == 345.0,
         f"IDIRM {int(wpk(v)['didx'][0]) + 1} -> {int(wpk(g)['didx'][0]) + 1}, margins {wpk(v)['dmargin'][0]:.3g} / {wpk(g)['dmargin'][0]:.3g}")
    M("control: the exact directional tie, identical spectrum and identical PkDir in both paths (the oracle's answer is admitted)", tie_r, "PASS",
      ref=tie_r, want=lambda x: res(x, "t.mat.PkDir")["circular"]["peak_index"]["ambiguous"]["n_ambiguous_identical"] == 1)
    M("mutant: one FP32 word moves IDIRM 1 -> 6 out of an exact tie, PkDir stale at the runner-up 195 deg (unfiltered comparison)", tie_c, "FAIL",
      exact="t.mat.PkDir: peak-ambiguous", ref=tie_r, tag="tie-shift-idirm",
      want=lambda x: res(x, "t.mat.PkDir")["circular"]["peak_index"]["ambiguous"]["first"]["candidate"]["winner"] == 6)
    M("mutant: the same tie shift with the candidate's PkDir following its own winner (345 deg: another bin than the oracle's)", redeliver(tie_c), "FAIL",
      "t.mat.PkDir: ", ref=tie_r, tag="tie-shift-idirm", want=lambda x: "peak-ambiguous" in res(x, "t.mat.PkDir")["reasons"])
    sig32 = (PI2_F32 * fq.astype(F32)).astype(F32)
    v = ac0.copy()
    v[:, :, 2] = 0
    for k in (5, MS - 1):
        v[7, k, 2] = F32(1) / sig32[k]                                           # equal ETD at bins 6 and 12 (the last bin)
    while wpk(v)["fidx"][2] == MS - 1:
        v[7, MS - 1, 2] = np.nextafter(v[7, MS - 1, 2], F32(0))
    g = v.copy()
    for _ in range(32):
        g[7, MS - 1, 2] = np.nextafter(g[7, MS - 1, 2], F32(100))
        if wpk(g)["fidx"][2] == MS - 1:
            break
    lt_r = redeliver(fmut(ds, "hot.AC2", lambda a: v))
    lt_c = fmut(lt_r, "hot.AC2", lambda a: g)
    fact("control: the frequency tie shift moves ISIGM 6 -> 12 (the last bin: type 53 delivers the exception value) within the round-off band",
         int(wpk(v)["fidx"][2]) == 5 and int(wpk(g)["fidx"][2]) == MS - 1 and wpk(v)["fmargin"][2] <= _tie(MD) and wpk(g)["fmargin"][2] <= _tie(MD),
         f"ISIGM {int(wpk(v)['fidx'][2]) + 1} -> {int(wpk(g)['fidx'][2]) + 1}, margins {wpk(v)['fmargin'][2]:.3g} / {wpk(g)['fmargin'][2]:.3g}")
    M("mutant: one FP32 word moves ISIGM 6 -> 12 (last bin), RTpeak stale (12.4 s for 7.0 s) and TPsmoo finite where SWAN delivers OVEXCV", lt_c, "FAIL",
      "t.mat.RTpeak: peak-ambiguous", ref=lt_r, tag="tie-shift-isigm-last-bin",
      want=lambda x: "peak-ambiguous" in res(x, "t.mat.TPsmoo")["reasons"] and res(x, "t.mat.RTpeak")["peak"]["ambiguous"]["first"]["candidate"]["winner"] == MS
      and not any(r.startswith("t.mat.PkDir") for r in x["fail_reasons"]))
    M("mutant: the same ISIGM tie shift under --only on the two period fields (the spectrum is a dependency)", lt_c, "FAIL",
      "t.mat.TPsmoo: peak-ambiguous", ref=lt_r, only=r"\.(RTpeak|TPsmoo)$", tag="tie-shift-isigm-last-bin")
    def amb_loc(ref, cand, f):
        """What the replay report keeps of a peak-ambiguous failure (twin.evidence): the first unresolved point, both winners."""
        r = res(compare(ref, cand, TO, case=CASE, deck=DK[CASE], fills=fills), f)
        e = twin_mod.evidence(r, r["reasons"]).get("peak-ambiguous") or {}
        fi = e.get("first") or {}
        return ("peak-ambiguous" in r["reasons"] and e.get("n_ambiguous_unresolved", 0) >= 1 and fi.get("loc") is not None
                and fi.get("reference", {}).get("winner") is not None and fi.get("candidate", {}).get("winner") is not None), fi.get("loc")
    for f, ref, cand in (("t.mat.PkDir", tie_r, tie_c), ("t.mat.RTpeak", lt_r, lt_c), ("t.mat.TPsmoo", lt_r, lt_c)):
        ok, where = amb_loc(ref, cand, f)
        fact(f"control (fail-first, replay of d2b26e7: 8 peak-ambiguous fields listed with location null): the replay report lists the "
             f"location and both winners of a peak-ambiguous failure of {f}", ok, f"loc {where}")
    # TPS: branch and three-bin values of each path from its own witness
    def tps_shift(lo, hi):
        """A candidate whose spectrum at point 1 moves the fitted TPS by a relative amount in (lo, hi), delivered values following."""
        for e in 10.0 ** np.arange(-7.0, -1.0, 0.125):
            c = redeliver(fmut(ds, "hot.AC2", lambda a: at((slice(None), KP[0] + 1, 0), a[:, KP[0] + 1, 0] * F32(1 + e))(a)))
            r0, c0 = float(np.asarray(ds["t.mat.TPsmoo"].data())[0]), float(np.asarray(c["t.mat.TPsmoo"].data())[0])
            if lo < abs(c0 - r0) / r0 < hi:
                return c, abs(c0 - r0) / r0
        raise RuntimeError("selftest: no spectral perturbation moves TPS by the wanted amount")
    TPSONLY = table([r for r in TO.doc["observables"] if r["match"] == r"\.TPsmoo$"]
                    + [{"match": r"^hot\.AC2$|RTpeak$|PkDir$", "class": "real", "rel": 0.1, "calm_frac": 1e-6, "abs_calm_frac": 0.1}])
    c_in, r_in = tps_shift(5e-7, 4e-6)
    c_out, r_out = tps_shift(8e-6, 1e-4)
    M(f"control: the candidate's spectrum moves the fitted TPS by {r_in:.2g} relative (inside rel = 5e-6), delivered value follows", c_in, "PASS",
      tol=TPSONLY, only=r"\.TPsmoo$", want=lambda x: pk(x, "t.mat.TPsmoo")["candidate"]["branches"]["three_bin_fit"] == 6
      and 5e-7 < pk(x, "t.mat.TPsmoo")["max_rel_fit"]["value"] < 4e-6)
    M(f"mutant: the candidate's spectrum moves the fitted TPS by {r_out:.2g} relative (beyond rel = 5e-6)", c_out, "FAIL",
      exact="t.mat.TPsmoo: rel", tol=TPSONLY, only=r"\.TPsmoo$")
    M("mutant: delivered TPS 2e-5 relative off the fit of the candidate's own three bins", fmut(ds, "t.mat.TPsmoo", lambda a: at(0, a[0] * F32(1 + 2e-5))(a)),
      "FAIL", "t.mat.TPsmoo: peak-witness-inconsistent")
    M("mutant: TPS returns the bin period where its own spectrum demands the three-bin fit (branch)", fmut(ds, "t.mat.TPsmoo", at(0, tk[KP[0]])), "FAIL",
      "t.mat.TPsmoo: peak-witness-inconsistent")
    M("mutant: TPS fitted peak outside the three-bin window of its own spectrum", fmut(ds, "t.mat.TPsmoo", at(0, 0.85 * tk[KP[0]])), "FAIL",
      "t.mat.TPsmoo: peak-witness-inconsistent")
    M("mutant: TPS at ISIGM = 1 four ulp off the bin period", fmut(ds, "t.mat.TPsmoo", ulps(5, 4)), "FAIL", exact="t.mat.TPsmoo: peak-value")
    M("mutant: TPS at ISIGM = 1 returns a fitted value (branch)", fmut(ds, "t.mat.TPsmoo", at(5, 0.97 * tk[0])), "FAIL",
      "t.mat.TPsmoo: peak-witness-inconsistent")
    # last bin and empty spectrum (swanout1.ftn:3789 ISIGM == MSC, 3768 no bin above 0): the exception value
    lastbin = fmut(ds, "hot.AC2", spectrum_of(4, k=MS - 1))
    M("mutant: the candidate's spectrum elects the LAST bin (type 53 delivers the exception value) but a finite TPS is delivered", lastbin, "FAIL",
      "t.mat.TPsmoo: peak-witness-inconsistent", only=r"\.TPsmoo$", tag="last-bin-finite-tps",
      want=lambda x: pk(x, "t.mat.TPsmoo")["candidate"]["first"]["witness_bin"] == MS and pk(x, "t.mat.TPsmoo")["candidate"]["first"]["witness_branch"] == 0)
    lb = redeliver(lastbin, names=("RTpeak", "PkDir"))
    M("mutant: reference AND candidate deliver a finite TPS where their spectrum elects the last bin", lb, "FAIL",
      "t.mat.TPsmoo: reference-witness-inconsistent,peak-witness-inconsistent", ref=lb, only=r"\.TPsmoo$", tag="last-bin-finite-tps")
    m2 = np.zeros(NQ, bool)
    m2[[4, 7]] = True
    lbx = fmut(lb, "t.mat.TPsmoo", lambda a: (a.view("<u4").__setitem__(4, np.uint32(FILL_SENTINEL)), a)[1], fill=m2)
    M("control: the exception value (registered fill) at the last-bin point in reference and candidate", lbx, "PASS", ref=lbx,
      fills=dict(fills, **{"t.mat.TPsmoo": {"n_fill": 2, "sha256": fill_digest(m2)}}),
      want=lambda x: pk(x, "t.mat.TPsmoo")["n_witnessed"] == 6 and pk(x, "t.mat.RTpeak")["n_witnessed"] == 7)
    nofill = fmut(ds, "t.mat.RTpeak", at(7, tk[4]), fill=None)
    M("mutant: reference AND candidate deliver a finite RTpeak at the empty spectrum (no bin above 0: exception value)", nofill, "FAIL",
      "t.mat.RTpeak: reference-witness-inconsistent,peak-witness-inconsistent", ref=nofill, only=r"\.RTpeak$",
      fills={k: v for k, v in fills.items() if k != "t.mat.RTpeak"}, tag="last-bin-finite-tps")
    # -- no peak (empty spectrum): RTP / TPS deliver the exception value; its positions are an exact observable
    def with_rtp(vals, inv):
        meta = _typed("RTpeak", "table", "table-head")
        a = np.array([meta["excv"] if i else v for v, i in zip(vals, inv)], np.float64)
        out = OrderedDict(ds)
        out["s.tab.RTpeak"] = Field("s.tab.RTpeak", "real", a, a.shape, "<f8", meta=meta, invalid=np.asarray(inv, bool))
        return out
    empty = with_rtp([tk[3], 0.0, tk[5]], [False, True, False])
    M("control: RTpeak with the exception value at an empty spectrum (table output), identical", empty, "PASS", ref=empty, only=r"^s\.tab\.RTpeak$",
      want=lambda x: res(x, "s.tab.RTpeak")["exception_values"]["n_ref"] == 1)
    M("mutant: RTpeak delivers a bin period where the oracle has no peak (exception value)", with_rtp([tk[3], tk[4], tk[5]], [False, False, False]),
      "FAIL", "s.tab.RTpeak: validity-mask", ref=empty, only=r"^s\.tab\.RTpeak$")
    M("mutant: RTpeak delivers the exception value where the oracle has a peak", with_rtp([tk[3], 0.0, 0.0], [False, True, True]),
      "FAIL", "s.tab.RTpeak: validity-mask", ref=empty, only=r"^s\.tab\.RTpeak$")
    # -- ROI observables: bounded rows of the fresh-twin evidence (lane m1b-swgcmp-followup); binary judged, formatted exact
    roll = lambda a: np.concatenate([np.roll(a[:7], 1), a[7:]])
    M("mutant: displaced breaking cell (QB shifted by one cell)", fmut(ds, "t.mat.Qb", roll), "FAIL", exact="t.mat.Qb: bounded")
    M("mutant: DISSURF without rho g (W/m2 values divided by rho g)", fmut(ds, "t.mat.Ssurf", scale(1.0 / (1025.0 * 9.81))), "FAIL",
      exact="t.mat.Ssurf: bounded")
    wm2 = dict(ds["t.mat.Ssurf"].meta, quantity=dict(ds["t.mat.Ssurf"].meta["quantity"], unit="W/m2"))
    M("mutant: DISSURF delivered in W/m2 by reference and candidate (unit binding m2/s)", fmut(ds, "t.mat.Ssurf", meta=wm2), "FAIL",
      exact="t.mat.Ssurf: unit-mismatch", ref=fmut(ds, "t.mat.Ssurf", meta=wm2))
    M("mutant: URMS delivered as UBOT (UBOT / sqrt 2)", fmut(ds, "t.mat.Ubot", scale(1.0 / math.sqrt(2.0))), "FAIL", exact="t.mat.Ubot: bounded")
    M("control: UBOT one ulp off (inside abs_floor = 4 ulp32(4.43 m/s))", fmut(ds, "t.mat.Ubot", ulps(1, 1)), "PASS")
    M("mutant: UBOT 0.5 -> 0.50001 m/s (1e-5: beyond abs_error_max = 2e-6)", fmut(ds, "t.mat.Ubot", at(1, 0.50001)), "FAIL", exact="t.mat.Ubot: bounded")
    M("control: QB 0.2 -> 0.2 + 2e-6 (inside rel = 5e-5)", fmut(ds, "t.mat.Qb", at(1, 0.200002)), "PASS")
    M("mutant: QB 0.2 -> 0.20002 (2e-5: beyond abs_error_max = 1e-5)", fmut(ds, "t.mat.Qb", at(1, 0.20002)), "FAIL", exact="t.mat.Qb: bounded")
    # -- signed DISSURF (swancom5.ftn:5070-5072, 5118: ADISSIP(2) = sum SDSDD (DISC0 + DISC1 ACT1), no ABS; E23 (a))
    neg = fmut(ds, "t.mat.Ssurf", at(1, -1.42e-4))
    OLDSS = table([{"match": r"\.Ssurf$", "class": "bounded", "quantity": {"id": 55, "name": "Ssurf"}, "unit": "m2/s", "formats": ["mat5-f4"],
                    "rel": 2e-05, "abs_floor": 3.7252903e-09, "abs_error_max": 5e-08, "min": 0}])
    fact("control (fail-first): the m1b-roi-ratify pre-registered Ssurf row (min = 0) FAILS identical signed DISSURF of the pinned oracle",
         compare(neg, neg, OLDSS, case=CASE, deck=DK[CASE], fills=fills, only=r"\.Ssurf$")["fail_reasons"] == ["t.mat.Ssurf: bounds"], "min 0 -> bounds")
    M("control: identical signed DISSURF (-1.42e-4 m2/s, the pinned oracle's surfspot_a minimum)", neg, "PASS", ref=neg, only=r"\.Ssurf$",
      want=lambda x: res(x, "t.mat.Ssurf")["bounds"]["cand_min"] < 0)
    M("control: signed DISSURF one ulp off", fmut(neg, "t.mat.Ssurf", ulps(1, 1)), "PASS", ref=neg, only=r"\.Ssurf$")
    M("mutant: signed DISSURF with every sign flipped", fmut(neg, "t.mat.Ssurf", lambda a: np.concatenate([-a[:7], a[7:]])), "FAIL",
      exact="t.mat.Ssurf: bounded", ref=neg, only=r"\.Ssurf$", tag="ssurf-sign-flip")
    M("mutant: signed DISSURF clamped at zero (the negative cell delivered as 0)", fmut(neg, "t.mat.Ssurf", at(1, 0.0)), "FAIL",
      exact="t.mat.Ssurf: bounded", ref=neg, only=r"\.Ssurf$", tag="ssurf-clamp-zero")
    M("mutant: signed DISSURF as its absolute value", fmut(neg, "t.mat.Ssurf", at(1, 1.42e-4)), "FAIL", exact="t.mat.Ssurf: bounded",
      ref=neg, only=r"\.Ssurf$", tag="ssurf-signed")
    M("mutant: signed DISSURF times rho g (W/m2 values in an m2/s field)", fmut(neg, "t.mat.Ssurf", scale(1025.0 * 9.81)), "FAIL",
      exact="t.mat.Ssurf: bounded", ref=neg, only=r"\.Ssurf$", tag="ssurf-signed")
    big = fmut(ds, "t.mat.Ssurf", at(1, -2e4))
    M("mutant: DISSURF = -2e4 m2/s in reference AND candidate (outside the sanity ceiling +-1e4)", big, "FAIL", exact="t.mat.Ssurf: bounds",
      ref=big, only=r"\.Ssurf$", tag="ssurf-signed")
    M("control: ROI manifest complete (nine ADR-0005 observables)", ds, "PASS", roi=True, want=lambda x: x["roi_manifest"]["missing"] == [])
    M("mutant: ROI comparison without TPS", without(ds, "t.mat.TPsmoo"), "FAIL", "roi: required quantities missing: TPsmoo(53)",
      ref=without(ds, "t.mat.TPsmoo"), roi=True)
    # -- binding of a rule to quantity, unit, format
    tm_meta = dict(ds["t.mat.Tm01"].meta)
    M("mutant: reference and candidate bind the field to different quantities", fmut(ds, "t.mat.Hsig", meta=tm_meta), "FAIL", "t.mat.Hsig: typing")
    M("mutant: a field named .Hsig that is typed as Tm01 in both files", fmut(ds, "t.mat.Hsig", meta=tm_meta), "FAIL", "quantity-mismatch",
      ref=fmut(ds, "t.mat.Hsig", meta=tm_meta), only=r"\.Hsig$")
    M("mutant: an untyped field under a quantity-bound row", fmut(ds, "t.mat.Hsig", meta={"format": "mat5-f4"}), "FAIL", "untyped-field",
      ref=fmut(ds, "t.mat.Hsig", meta={"format": "mat5-f4"}), only=r"\.Hsig$")
    sp_meta = dict(ds["t.mat.Hsig"].meta, format="swan-spectral-1d")
    M("mutant: a quantity in a format the row is not registered for", fmut(ds, "t.mat.Hsig", meta=sp_meta), "FAIL", "format-not-registered",
      ref=fmut(ds, "t.mat.Hsig", meta=sp_meta), only=r"\.Hsig$")
    # -- spectrum
    def two_lobe(a):
        p = 0
        j = JD[p]
        k = slice(KP[p] - 1, KP[p] + 2)                                        # the three energetic frequency bins around the peak
        g = a[j, k, p].copy()
        a[j, k, p] = F32(0.8) * g
        a[(j + 1) % MD, k, p] = F32(0.7) * g
        a[(j - 1) % MD, k, p] = F32(0.7) * g
        return a
    lobe = fmut(ds, "hot.AC2", two_lobe)
    loose = copy.deepcopy(TO.doc)
    loose["observables"][0]["point_energy_l1_rel_max"] = 1.0
    M("control (fail-first): the two-lobe redistribution passes every other spectrum metric (shape budget opened to 1)", lobe, "PASS",
      tol=Tolerances(loose, source="PROPOSED outputs with point_energy_l1_rel_max = 1"), only=r"^hot\.AC2$",
      want=lambda x: res(x, "hot.AC2")["integrated"]["m0_rel"]["value"] < 1e-6 and res(x, "hot.AC2")["integrated"]["mean_dir_deg"]["value"] < 1e-3
      and res(x, "hot.AC2")["max_rel_energetic"]["value"] < 0.5)
    M("mutant: moment-preserving two-lobe redistribution (m0, action, mean direction unchanged; bins within 20 %)", lobe, "FAIL",
      exact="hot.AC2: point_energy_l1_rel_max", tag="two-lobe-redistribution",
      want=lambda x: 0.05 < res(x, "hot.AC2")["integrated"]["point_energy_l1_rel"]["value"] < 0.2)

    def weak_lobe(a):
        a[(JD[6] + 5) % MD, 9:12, 6] = F32(1e-5)                               # a lobe ten times the peak of the weak wet point
        return a
    M("mutant: spurious lobe at a weak wet point (below the m0 mask; retained absolute energy test)", fmut(ds, "hot.AC2", weak_lobe), "FAIL",
      "m0_calm_abs_frac", only=r"^hot\.AC2$")
    M("mutant: spurious lobe of 1e-12 at a zero-input point", fmut(ds, "hot.AC2", lambda a: at((3, 4, 7), 1e-12)(a)), "FAIL",
      exact="hot.AC2: zero-point", only=r"^hot\.AC2$")
    M("mutant: negative action in a bin where the reference has none", fmut(ds, "hot.AC2", lambda a: at(((JD[0] + 5) % MD, 3, 0), -1e-6)(a)),
      "FAIL", exact="hot.AC2: negative-action", only=r"^hot\.AC2$")
    one = fmut(ds, "hot.AC2", lambda a: a[:, :, 0].copy())
    M("mutant: a spectrum record of an unregistered shape (rank 2)", one, "FAIL", "record-shape-not-registered", ref=one, only=r"^hot\.AC2$")
    # -- strict mode and the strict diagnostic class
    small = fmut(ds, "t.mat.Hsig", at(1, 3.001))
    M("control: Hsig 1 mm off, prod judgement", small, "PASS")
    M("mutant: the same 1 mm in strict mode (zero differing defined words)", small, "FAIL", exact="t.mat.Hsig: differs", mode="strict")
    M("mutant: the same 1 mm on a strict-diagnostic fixture (sharp-front QC with current; admission by effective options)", small, "FAIL",
      exact="t.mat.Hsig: differs(strict-diagnostic)", case=CASE_RING,
      want=lambda x: x["strict_diagnostic"]["tolerance_view"]["verdict"] == "PASS" and x["prod_admission"]["admissible"] is False)

    def calm_bin(a):
        a[(JD[0] + 5) % MD, 0, 0] = F32(2.4e-4)       # 2.4e-4 of the field peak in a calm bin outside the three bins of the peak
        return a
    hotx = fmut(ds, "hot.AC2", calm_bin)
    M("mutant: delivered hot.AC2 calm-bin error 2.4e-4 of the peak on the strict-diagnostic fixture: fails and stays visible", hotx, "FAIL",
      exact="hot.AC2: differs(strict-diagnostic)", case=CASE_RING, tag="ring-hot-ac2-exposure",
      want=lambda x: [(f["field"], f["reasons"]) for f in x["strict_diagnostic"]["tolerance_view"]["failed"]] == [("hot.AC2", ["calm"])]
      and res(x, "hot.AC2")["tolerance_view"]["verdict"] == "FAIL")
    M("mutant: the same hot.AC2 error on an ordinary fixture (the general limit 1e-4 is not relaxed)", hotx, "FAIL", exact="hot.AC2: calm",
      tag="ring-hot-ac2-exposure")
    M("control: identical outputs on the strict-diagnostic fixture pass, prod admission stays closed", ds, "PASS", case=CASE_RING,
      want=lambda x: any("strict diagnostic" in b for b in x["prod_admission"]["blockers"]))
    M("mutant: a case named in the diagnostic class whose effective options are not the class's", ds, "FAIL", "diagnostic-options-mismatch", case="ring")
    M("mutant: effective options unknown (no deck, no option record): admission cannot be decided", ds, "FAIL", "effective-options-unknown", deck=None)
    # -- binding of the strict diagnostic and of the physical bounds (critic review 2026-12-06, finding 4)
    neg = fmut(ds, "t.mat.Hsig", at(6, -0.001))
    M("mutant: the SAME negative Hsig in reference and candidate on the strict-diagnostic fixture (bounds hold under the diagnostic)", neg, "FAIL",
      exact="t.mat.Hsig: bounds", ref=neg, case=CASE_RING, tag="diagnostic-negative-hsig",
      want=lambda x: res(x, "t.mat.Hsig")["identical"] and res(x, "t.mat.Hsig")["bounds"]["cand_min"] < 0)
    M("mutant: the same negative Hsig in both paths in strict mode (bounds of the registered row hold under every mode)", neg, "FAIL",
      exact="t.mat.Hsig: bounds", ref=neg, mode="strict", tag="diagnostic-negative-hsig")
    M("mutant: the same negative Hsig in both paths, prod judgement", neg, "FAIL", exact="t.mat.Hsig: bounds", ref=neg, tag="diagnostic-negative-hsig")
    M("mutant: direction 400 deg in both paths on the strict-diagnostic fixture (raw angle range)", fmut(ds, "t.mat.Dir", at(6, 400.0)), "FAIL",
      exact="t.mat.Dir: angle-range", ref=fmut(ds, "t.mat.Dir", at(6, 400.0)), case=CASE_RING)
    for text, want_scat in (("QC 2", 2), ("SCAT 2", 2), ("QC", 1), ("SCATTERING IQCM 2", 2), ("QCM IQCM=2", 2)):
        got = Deck(_HEAD + _GRID % "SECTOR 0. 90." + text + "\n").effective_options()["scat"]
        fact(f"control: the deck command `{text}` gives IQCM = {want_scat} (swanpre1.ftn:3593 KEYWIS('SCAT') .OR. KEYWIS('QC'))", got == want_scat,
             f"scat = {got}")
    M("mutant: incomplete effective options (a deck without CGRID ... CIRCLE / SECTOR): the admission is not decided on a default", small, "FAIL",
      "effective options: incomplete (dir_grid", deck=Deck(_HEAD + "BLOCK 'COMPGRID' NOHEAD 't.mat' HS\n"))
    M("mutant: the registered fixture's options differ from the bound deck (ring deck under the label of an ordinary fixture)", small, "FAIL",
      "effective options: differ from the registration of fixture 'selftest'", deck=DK[CASE_RING])

    # ------------------------------------------------------------------------------ files: tables, spectral, VTK, decks
    hs, dr = [1.0, 2.0, 0.5, 3.0], [10.0, -999.0, 180.0, 90.0]
    cols = lambda h, dd: [("Hsig", "m", h), ("Dir", "degr", dd)]
    fm = ("%.5f", "%.3f")
    t0 = B(write_table(P("v0/s.tab"), cols(hs, dr), fm))
    F = lambda name, cand, expect, reason=None, exact=None, want=None, ref=t0, tag=None, **kw: record(
        name, compare_paths(ref, cand, kw.pop("tol", TO), fills={}, **kw), expect, reason, exact, want, tag)
    F("control: table with an exception value (-999) at the same position: excluded and counted on an identical result",
      B(write_table(P("v1/s.tab"), cols(hs, dr), fm)), "PASS",
      want=lambda x: res(x, "s.tab.Dir")["exception_values"] == {"value": -999.0, "n_ref": 1, "n_cand": 1, "n_mask_mismatch": 0}
      and x["masked_exception_values"] == 1 and x["binding"] == {"case": CASE, "label": None, "reference": "run.json", "candidate": "run.json"})
    F("mutant: a number where the oracle has the exception value (OVEXCV position moved)",
      B(write_table(P("v2/s.tab"), cols(hs, [10.0, 45.0, 180.0, 90.0]), fm)), "FAIL", "s.tab.Dir: validity-mask")
    F("mutant: the exception value where the oracle has a number", B(write_table(P("v3/s.tab"), cols(hs, [10.0, -999.0, -999.0, 90.0]), fm)),
      "FAIL", "s.tab.Dir: validity-mask")
    # -- formatted output: judged as printed, precision bound to the reference writer (critic review 2026-12-06, finding 2)
    q0 = B(write_table(P("q0/s.tab"), cols([1.0, 2.0, 0.00012, 3.0], dr), fm))
    q1 = B(write_table(P("q1/s.tab"), cols([1.0, 2.0, 0.00013, 3.0], dr), fm))
    F("mutant: one least printed digit at a calm value of a formatted table: the limit is finer than the output (needs binary evidence)",
      q1, "FAIL", exact="s.tab.Hsig: calm,needs-binary-evidence", ref=q0,
      want=lambda x: res(x, "s.tab.Hsig")["text_quantum"]["n_within_quantum"] == 1 and res(x, "s.tab.Hsig")["text_quantum"]["only_last_digit"])
    F("mutant: three printed digits at a calm value of a formatted table", B(write_table(P("q2/s.tab"), cols([1.0, 2.0, 0.00015, 3.0], dr), fm)),
      "FAIL", exact="s.tab.Hsig: calm", ref=q0)
    F("mutant: one least printed digit under the exact policy", q1, "FAIL", exact="s.tab.Hsig: differs", ref=q0, mode="strict")
    b0 = B(write_table(P("b0/s.tab"), cols([3.19313, 2.0, 0.5, 1.0], [9.907, 45.0, 180.0, 90.0]), fm))
    TOB = proposed("outputs", hmin=math.sqrt(0.001) * 3.19313, hmax=3.19313)      # the fixture of this reference (max Hsig 3.19313)
    fact("control (fail-first): the print quantum of the candidate token `0.E+01` is 1 and of `4E+02` is 100: taking the larger quantum of "
         "either file hid |0 - 3.19313| at a calm value and widened the angle range to [-100, 460]",
         _pfmt("0.E+01") == "E0" and _pfmt("4E+02") == "E0i" and _pfmt("3.19313") == "F5", f"{_pfmt('0.E+01')} {_pfmt('4E+02')} {_pfmt('3.19313')}")
    F("mutant: the candidate prints Hsig = 3.19313 as `0.E+01` (another print format than the reference writer)",
      B(write_table(P("b1/s.tab"), cols(["0.E+01", 2.0, 0.5, 1.0], [9.907, 45.0, 180.0, 90.0]), fm)), "FAIL", exact="s.tab.Hsig: print-format",
      ref=b0, tol=TOB, tag="candidate-format-0.E+01", want=lambda x: res(x, "s.tab.Hsig")["print_formats"] == {"reference": ["F5"], "candidate": ["E0", "F5"]})
    F("mutant: the same value as `0.00000` in the reference format (rel and the absolute cap of the Hsig row)",
      B(write_table(P("b2/s.tab"), cols([0.0, 2.0, 0.5, 1.0], [9.907, 45.0, 180.0, 90.0]), fm)), "FAIL", exact="s.tab.Hsig: rel,abs-error-max", ref=b0, tol=TOB,
      tag="candidate-format-0.E+01")
    F("mutant: the candidate prints Dir = 9.907 as `4E+02`", B(write_table(P("b3/s.tab"), cols([3.19313, 2.0, 0.5, 1.0], ["4E+02", 45.0, 180.0, 90.0]), fm)),
      "FAIL", exact="s.tab.Dir: print-format", ref=b0, tol=TOB, tag="candidate-format-4E+02")
    F("mutant: Dir = 400.000 in the reference format (raw angle range, no witness of the resultant)",
      B(write_table(P("b4/s.tab"), cols([3.19313, 2.0, 0.5, 1.0], [400.0, 45.0, 180.0, 90.0]), fm)), "FAIL", "angle-range", ref=b0, tol=TOB,
      tag="candidate-format-4E+02", want=lambda x: res(x, "s.tab.Dir")["range"]["n_out_of_range"] == 1)
    e0 = B(write_table(P("b5/s.tab"), cols([3.19313, 2.0, 0.5, 1.0], ["4E+02", 45.0, 180.0, 90.0]), fm))
    F("mutant: reference AND candidate print Dir as `4E+02` (the raw value 400 is outside [0, 360] whatever the format)", e0, "FAIL",
      exact="s.tab.Dir: angle-range", ref=e0, tol=TOB, tag="candidate-format-4E+02")
    F("mutant: negative Hsig printed by the candidate (physical bound on the raw value)",
      B(write_table(P("b6/s.tab"), cols([3.19313, 2.0, -0.00100, 1.0], [9.907, 45.0, 180.0, 90.0]), fm)), "FAIL", "bounds", ref=b0, tol=TOB)
    # -- a filtered verdict is a verdict AT a position and time (pass 2, finding 5, [M] scoring.json: Haringvliet01 buoy distance
    #    3426 -> 8426 passed `--only Dir` with three fields)
    dcols = lambda dist: [("Dist", "m", dist), ("Hsig", "m", [3.19313, 2.0, 0.5, 1.0]), ("Dir", "degr", [9.907, 45.0, 180.0, 90.0]),
                          ("Dspr", "degr", [25.0, 30.0, 35.0, 20.0])]
    dfm = ("%.0f.", "%.5f", "%.3f", "%.4f")
    c0 = B(write_table(P("c0/d.tab"), dcols([0, 1713, 3426, 5139]), dfm))
    c1 = B(write_table(P("c1/d.tab"), dcols([0, 1713, 8426, 5139]), dfm))
    F("mutant: buoy distance 3426 -> 8426 under --only Dir (the co-located Dist is judged with the direction)", c1, "FAIL",
      exact="d.tab.Dist: differs", ref=c0, tol=TOB, only=r"d\.tab\.Dir$", tag="only-dir-colocated-dist",
      want=lambda x: x["dependencies"].get("d.tab.Dist") == "d.tab.Dir" and x["fields_compared"] == 4)
    F("control: the same distance change, full comparison", c1, "FAIL", exact="d.tab.Dist: differs", ref=c0, tol=TOB)
    F("control: identical files under --only Dir: Dist, Hsig and Dspr judged as dependencies", c0, "PASS", ref=c0, tol=TOB, only=r"d\.tab\.Dir$",
      want=lambda x: sorted(x["dependencies"]) == ["d.tab.Dist", "d.tab.Dspr", "d.tab.Hsig"])
    # -- binding of case, deck and effective options to both runs (finding 4)
    r0 = B(write_table(P("r0/s.tab"), cols(hs, dr), fm), CASE_RING)
    r1 = B(write_table(P("r1/s.tab"), cols([1.0, 2.001, 0.5, 3.0], dr), fm), CASE_RING)
    o1 = B(write_table(P("o1/s.tab"), cols([1.0, 2.001, 0.5, 3.0], dr), fm))
    F("control (fail-first): Hsig 1 mm off between two runs of the ordinary fixture passes the tolerance", o1, "PASS")
    F("mutant: the same 1 mm between two runs whose deck says `QC 2` + current + sector + OFF BREAKING (strict diagnostic by the bound deck)", r1,
      "FAIL", exact="s.tab.Hsig: differs(strict-diagnostic)", ref=r0, tag="qc2-spelling",
      want=lambda x: x["effective_options"]["scat"] == 2 and x["binding"]["reference"] == "run.json")
    F("mutant: the same two runs under the label of the ordinary fixture (--case selftest): the label contradicts run.json", r1, "FAIL",
      "binding: the case label 'selftest' contradicts run.json of the reference (case 'selftest_ring')", ref=r0, case=CASE, tag="case-label-override",
      want=lambda x: x["case"] == CASE_RING and "strict_diagnostic" in x and any("s.tab.Hsig: differs(strict-diagnostic)" == r for r in x["fail_reasons"]))
    F("mutant: reference and candidate are runs of different cases", o1, "FAIL", "binding: the runs are of different cases", ref=r0)
    u0 = write_table(P("u0/s.tab"), cols(hs, dr), fm)
    F("mutant: files without run.json under a case label (a label alone binds nothing)", write_table(P("u1/s.tab"), cols(hs, dr), fm), "FAIL",
      "binding: the reference is not bound to a case", ref=u0, case=CASE, tag="case-label-override")
    x0 = (bind_dir(P("x0"), CASE, deck_sha256="f" * 64), write_table(P("x0/s.tab"), cols(hs, dr), fm))[1]
    F("mutant: a run whose run.json records another deck than the registered deck of its case", t0, "FAIL",
      "binding: the deck of the reference run (ffffffffffff) is not the registered deck of case 'selftest'", ref=x0)
    # the critic's witness: a one-ulp JHS change in a savepoint of the diagnostic class, judged under another case label
    sector, circle = (np.pi / 2) / 6, 2 * np.pi / 6
    sr, sr1 = savepoint(P("sp_ring.swgsp"), [3, 0, 2, 1], sector), savepoint(P("sp_ring_1ulp.swgsp"), [3, 0, 2, 1], sector, 1)
    so, so1 = savepoint(P("sp_ord.swgsp"), [3, 1, 0, 0], circle), savepoint(P("sp_ord_1ulp.swgsp"), [3, 1, 0, 0], circle, 1)
    TFR = load_tolerances(os.path.join(TDIR, "state.freerun.proposed.json"))
    S = lambda name, ref, cand, expect, reason=None, exact=None, want=None, tag=None, **kw: record(
        name, compare_paths(ref, cand, TFR, fills={}, **kw), expect, reason, exact, want, tag)
    S("control (fail-first): a one-ulp JHS change between savepoints of an ordinary run passes the PROPOSED free-run table", so, so1, "PASS",
      want=lambda x: x["binding"]["reference"] == "option-record" and x["effective_options"]["scat"] == 0)
    S("mutant: the same one-ulp JHS change between savepoints whose option record is the diagnostic class (IQCM 2, current, sector, no breaking)",
      sr, sr1, "FAIL", exact="iter.COMPDA.JHS[iter=1]: differs(strict-diagnostic)", tag="case-label-override")
    S("mutant: the same savepoints under --case haringvliet01 (the label's deck contradicts the option record of both runs)", sr, sr1, "FAIL",
      "effective options: the option record of the reference savepoints disagrees with the bound options", case="haringvliet01",
      tag="case-label-override")
    S("mutant: reference and candidate savepoints record different effective options", sr, so, "FAIL",
      "effective options: the option record of the candidate savepoints disagrees with the bound options")
    # -- prod admission needs the approved manifest, the registered fixture and the complete delivery (finding 5)
    adir = P("approved")
    os.makedirs(adir)
    # w.tab (typed by its header): the delivered directions come with their Dspr, the witness of the resultant; without it a
    # direction must be identical, which no printed text proves (pass 2, finding 2: the run would not be admitted)
    wcols = lambda: cols(hs, dr) + [("Dspr", "degr", [25.0, 30.0, 35.0, 20.0])]
    wfm = fm + ("%.4f",)
    A0 = bind_dir(P("a0"), CASE, outputs=["w.tab"])
    A1 = bind_dir(P("a1"), CASE, outputs=["w.tab"])
    write_table(P("a0/w.tab"), wcols(), wfm); write_table(P("a1/w.tab"), wcols(), wfm)
    tdoc = copy.deepcopy(TO.doc)
    tdoc["status"] = "APPROVED - synthetic status of the self-test (no ledger decision; exists only in a temporary directory)"
    tpath = os.path.join(adir, "outputs.proposed.json")
    with open(tpath, "w") as f:
        json.dump(tdoc, f)
    frozen = {"fixtures": {CASE: {"deck_sha256": SHA[CASE], "effective_options": dict(DK[CASE].effective_options()),
                                  "oracle_exe_sha256": EXE, "field_manifest_sha256": field_manifest(load(A0)[0])[1]}}}
    sha = lambda fn: hashlib.sha256(open(os.path.join(adir, fn), "rb").read()).hexdigest()

    def manifest(name, status="APPROVED - synthetic (self-test)", fz=None, pin=("outputs.proposed.json",), **over):
        os.makedirs(os.path.join(adir, name), exist_ok=True)
        with open(os.path.join(adir, name, "fixtures.frozen.json"), "w") as f:
            json.dump(fz or frozen, f)
        man = {"status": status, "tables": {t: {"sha256": sha(t)} for t in pin},
               "comparator": comparator_identity(), "inputs": {"fixtures.frozen.json": sha(os.path.join(name, "fixtures.frozen.json"))}}
        man.update(over)
        with open(os.path.join(adir, name, "ratification_manifest.json"), "w") as f:
            json.dump(man, f)
        return os.path.join(adir, name, "ratification_manifest.json")
    MAN = manifest("ok")
    adm = lambda x: x["prod_admission"]
    A = lambda name, ref, cand, expect, want, reason=None, tag=None, **kw: record(
        name, compare_paths(ref, cand, tpath, fills={}, manifest=kw.pop("manifest", MAN), **kw), expect, reason, None, want, tag)
    A("control: two complete runs of the registered fixture under an approved manifest (synthetic) are admissible", A0, A1, "PASS",
      lambda x: adm(x)["admissible"] is True and adm(x)["blockers"] == [])
    A("mutant: a single output file of the same runs (a fragment of the registered field manifest) is not admitted", P("a0/w.tab"), P("a1/w.tab"),
      "PASS", lambda x: adm(x)["admissible"] is False and adm(x)["blockers"] == ["a single output file is a fragment of the registered field manifest"],
      tag="unregistered-fragment")
    A("mutant: a filtered comparison (--only) of the complete runs is not admitted", A0, A1, "PASS",
      lambda x: adm(x)["admissible"] is False and any("filtered" in b for b in adm(x)["blockers"]), only=r"\.Hsig$", tag="unregistered-fragment")
    A("mutant: an unregistered one-field fragment with no bound options: FAIL, and the table status is not the only blocker", u0, u0, "FAIL",
      lambda x: adm(x)["admissible"] is False and any("has no frozen registration" in b for b in adm(x)["blockers"])
      and any("not registered in the tolerance table" in b for b in adm(x)["blockers"]), reason="binding: the reference is not bound to a case",
      only=r"\.Hsig$", tag="unregistered-fragment")
    A("mutant: an APPROVED table without an approved manifest", A0, A1, "PASS",
      lambda x: adm(x)["blockers"] == ["the ratification manifest is not APPROVED"], manifest=manifest("proposed", status="PROPOSED"))
    A("mutant: an approved manifest that pins another judge", A0, A1, "PASS",
      lambda x: adm(x)["blockers"] == ["the judge (swgcmp + swgio readers) is not the one pinned by the ratification manifest"],
      manifest=manifest("judge", comparator={"version": "swgcmp-2.0", "sha256": "0" * 64}))
    A("mutant: an approved manifest that pins another table", A0, A1, "PASS",
      lambda x: adm(x)["blockers"] == ["the tolerance table is not a table pinned by the ratification manifest"],
      manifest=manifest("table", tables={"outputs.proposed.json": {"sha256": "0" * 64}}))
    A2 = bind_dir(P("a2"), CASE, outputs=["w.tab"], exe_sha256="e" * 64)
    write_table(P("a2/w.tab"), wcols(), wfm)
    A("mutant: the reference run is not of the registered oracle executable", A2, A1, "PASS",
      lambda x: adm(x)["blockers"] == ["the reference run is not of the pinned serial oracle"])
    A3 = bind_dir(P("a3"), CASE, outputs=["w.tab", "x.vts"])
    write_table(P("a3/w.tab"), wcols(), wfm); write_vts(P("a3/x.vts"), np.array([1.0, 2.0, 3.0], F32))
    A("mutant: the reference delivers other fields than the registered field manifest", A3, A3, "PASS",
      lambda x: any("not the registered field manifest" in b for b in adm(x)["blockers"]))
    # finding 2 (pass 2): identical printed text proves nothing finer than the print precision.  [M] precision.json: two FP32 values
    # 8 ulp apart both print `8.1401`; the RTpeak row claims 2 ulp; identical text passed and the run scored prod-admissible
    w8 = F32(8.1401)
    w8b = w8
    for _ in range(8):
        w8b = np.nextafter(w8b, F32(np.inf))
    fact("control: two FP32 words 8 ulp apart print the same `8.1401` (the 2-ulp claim of the RTpeak row cannot be read from the text)",
         f"{float(w8):.4f}" == f"{float(w8b):.4f}" == "8.1401" and int(np.asarray(w8b).view("<u4")) - int(np.asarray(w8).view("<u4")) == 8,
         f"{float(w8)!r} / {float(w8b)!r}")
    rtcols = lambda: wcols() + [("RTpeak", "sec", [8.1401, 2.3579, 5.0, 6.25])]
    rfm = wfm + ("%.4f",)
    A4, A5 = (bind_dir(P(n), CASE, outputs=["r.tab"]) for n in ("a4", "a5"))          # r.tab: not a TABLE request of the deck, typed by its header
    write_table(P("a4/r.tab"), rtcols(), rfm); write_table(P("a5/r.tab"), rtcols(), rfm)
    A6, A7 = (bind_dir(P(n), CASE, outputs=["v.tab"]) for n in ("a6", "a7"))
    write_table(P("a6/v.tab"), cols(hs, dr), fm); write_table(P("a7/v.tab"), cols(hs, dr), fm)
    A("mutant: identical printed directions without their Dspr (no witness of the resultant: identity demanded, which the text cannot prove)",
      A6, A7, "PASS", lambda x: adm(x)["admissible"] is False and adm(x)["blockers"][-1].endswith("(first: v.tab.Dir)")
      and res(x, "v.tab.Dir")["text_quantum"]["raw_claim"]["n_unproven"] == 3,
      manifest=manifest("v", fz={"fixtures": {CASE: dict(frozen["fixtures"][CASE], field_manifest_sha256=field_manifest(load(A6)[0])[1])}}),
      tag="identical-ascii-rtpeak")
    MRT = manifest("rtp", fz={"fixtures": {CASE: dict(frozen["fixtures"][CASE], field_manifest_sha256=field_manifest(load(A4)[0])[1])}})
    A("mutant: identical printed RTpeak `8.1401` (0 of 4 points witnessed) under an approved manifest: the 2-ulp claim is finer than the print "
      "precision, so the run is not admitted", A4, A5, "PASS",
      lambda x: adm(x)["admissible"] is False and len(adm(x)["blockers"]) == 1 and "finer than their print precision" in adm(x)["blockers"][0]
      and "r.tab.RTpeak" in adm(x)["blockers"][0] and res(x, "r.tab.RTpeak")["text_quantum"]["raw_claim"]["n_unproven"] == 4
      and res(x, "r.tab.Hsig")["text_quantum"]["raw_claim"]["n_unproven"] == 0, manifest=MRT, tag="identical-ascii-rtpeak")
    # finding 5 (pass 2): a one-record savepoint of a non-pinned variant was prod-admissible under all three tables
    from .selftest import write_swgsp
    for name in ("state.freerun", "state.lockstep"):
        with open(os.path.join(adir, name + ".proposed.json"), "w") as f:
            sd = copy.deepcopy(proposed(name).doc)
            sd["status"] = tdoc["status"]
            json.dump(sd, f)
    ALLT = ("outputs.proposed.json", "state.freerun.proposed.json", "state.lockstep.proposed.json")
    MSP = manifest("sp", pin=ALLT)
    one = {}
    for side, variant in (("ref", "o0i"), ("cand", "inst")):
        dd = P("one_" + side)
        os.makedirs(dd)
        write_swgsp(os.path.join(dd, "partial.swgsp"), [("solve.scalars", np.array([0.01, 0.1, 0.1], "<f4"), {}, 1)])
        bind_dir(dd, CASE, variant=variant, exe_sha256=("b" if side == "ref" else "e") * 64,
                 savepoint_files={"partial.swgsp": os.path.getsize(os.path.join(dd, "partial.swgsp"))})
        one[side] = os.path.join(dd, "partial.swgsp")
    for tname, want in (("outputs.proposed.json", "a savepoint file is not delivered output"),
                        ("state.freerun.proposed.json", "not of the savepoint twin of the serial oracle"),
                        ("state.lockstep.proposed.json", "the reference savepoints are incomplete for the lockstep table")):
        record(f"mutant: a one-record `solve.scalars` savepoint of a non-pinned variant (o0i) under an approved {tname}", compare_paths(
            one["ref"], one["cand"], os.path.join(adir, tname), fills={}, manifest=MSP), "PASS", None, None,
            lambda x, want=want: adm(x)["admissible"] is False and any(want in b for b in adm(x)["blockers"]), "savepoint-one-record-admission")
    fact("control: the manifest in git is not approved and pins this judge (tests/tolerances/ratification_manifest.json)",
         (lambda m: not str(m["status"]).startswith("APPROVED") and m["comparator"] == comparator_identity())(
             load_strict(os.path.join(TDIR, "ratification_manifest.json"))), "status PROPOSED, comparator identity equal")
    # headerless columns are typed by the TABLE request of the deck (c4 is DIR in refrac and HS in haringvliet04)
    for case, want_c4 in (("refrac", ("Dir", 13)), ("haringvliet04", ("Hsig", 10))):
        deck = case_deck(case)
        fn = next((k for k, v in deck.outputs.items() if v.get("writer") == "table" and v.get("head") == "nohead"), None) if deck else None
        ok, detail = False, f"no headerless table request in the deck of {case}"
        if fn:
            names = deck.outputs[fn]["names"]
            path = write_table(P(f"deck_{case}/{fn}"), [(n, "", [1.0 + k, 2.0 + k]) for k, n in enumerate(names)], ("%.4f",) * len(names), head=False)
            got = load_file(path, deck=deck)
            f4 = list(got.values())[3]
            ok = f4.name == f"{fn}.{want_c4[0]}" and f4.meta.get("quantity", {}).get("id") == want_c4[1] and f4.meta.get("format") == "table-nohead"
            detail = f"{case}: column 4 of {fn} -> {f4.name} quantity {f4.meta.get('quantity', {}).get('id')}"
            if case == "refrac":
                bare = load_file(path)                                           # without the deck: positional names, no binding
                ok = ok and list(bare)[3] == f"{fn}.c4" and "quantity" not in list(bare.values())[3].meta
        fact(f"control: headerless table column 4 of {case} is typed by the deck as {want_c4[0]}", ok, detail)
    dens = np.array([[0.0, 0.1552, 0.3545, 0.0123], [0.0, 0.2000, 0.1000, 0.0500]])
    s0 = B(write_spc(P("p0/s.spc"), dens))
    got = load_file(s0)
    fact("control: a SWAN spectral file is parsed into typed fields (no mixed-unit `.numbers`)",
         "s.spc.VaDens" in got and got["s.spc.VaDens"].shape == (2, 4) and not any(k.endswith(".numbers") for k in got)
         and got["s.spc.VaDens"].meta["spectral_quantity"] == {"name": "VaDens", "unit": "m2/Hz"}, ", ".join(got))
    dens2 = dens.copy()
    dens2[0, 2] = 0.3544
    F("mutant: one variance density of a spectral file one printed digit off (spectral-file quantities are exact)", B(write_spc(P("p1/s.spc"), dens2)),
      "FAIL", exact="s.spc.VaDens: differs", ref=s0)
    X = lambda name, ref, cand, expect, reason=None, exact=None, want=None, tag=None, **kw: record(
        name, compare_paths(ref, cand, None, fills={}, **kw), expect, reason, exact, want, tag)       # exact policy, no table
    X("mutant: a spectral file whose second LOCATION carries the number of the first (duplicated location number)", s0,
      write_spc(P("p2/s.spc"), dens, locnum=[1, 1]), "FAIL", "unreadable candidate", tag="specout-duplicate-location",
      want=lambda x: x["fields_compared"] == 0 and "location 2 is numbered 1" in x["fail_reasons"][0])
    X("mutant: the same duplicated location number in reference and candidate", write_spc(P("p3/s.spc"), dens, locnum=[1, 1]),
      write_spc(P("p4/s.spc"), dens, locnum=[1, 1]), "FAIL", "unreadable reference", tag="specout-duplicate-location")
    def surplus(path, src, edit):
        with open(src) as f:
            lines = f.read().split("\n")
        edit(lines)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            f.write("\n".join(lines))
        return path
    last_row = lambda lines: next(i for i in range(len(lines) - 1, -1, -1) if lines[i].strip())
    X("mutant: one extra numeric token appended to the final spectral data row (surplus payload, pass 2 finding 6)", s0,
      surplus(P("p5/s.spc"), s0, lambda L: L.__setitem__(last_row(L), L[last_row(L)] + " 123456789")), "FAIL", "unreadable candidate",
      tag="specout-surplus-token", want=lambda x: "surplus payload" in x["fail_reasons"][0])
    X("mutant: one extra number on a LOCATIONS coordinate line", s0,
      surplus(P("p6/s.spc"), s0, lambda L: L.__setitem__(4, L[4] + "   7.0000")), "FAIL", "unreadable candidate", tag="specout-surplus-token",
      want=lambda x: "LOCATIONS, record 1" in x["fail_reasons"][0])
    X("mutant: a second number on a frequency line of the AFREQ block", s0,
      surplus(P("p7/s.spc"), s0, lambda L: L.__setitem__(8, L[8] + " 0.0500")), "FAIL", "surplus payload", tag="specout-surplus-token")
    hv = np.array([1.0, 2.0, 0.5, 3.0, 1.5], F32)
    v0 = B(write_vts(P("k0/x.vts"), hv))
    gotv = load_file(v0)
    fact("control: VTK block output is parsed into typed arrays plus an exact structure field",
         gotv["x.vts.Hsig"].meta.get("quantity", {}).get("id") == 10 and gotv["x.vts.Hsig"].meta["format"] == "vtk-float32"
         and "x.vts.structure" in gotv and gotv["x.vts.coordinates"].shape == (5, 3), ", ".join(gotv))
    F("control: VTK Hsig 1e-4 relative off is judged numerically by the Hsig row (was a byte comparison)",
      B(write_vts(P("k1/x.vts"), (hv * F32(1 + 1e-4)).astype(F32))), "PASS", ref=v0)
    F("mutant: VTK Hsig 2 % off at one point", B(write_vts(P("k2/x.vts"), hv * np.array([1, 1.02, 1, 1, 1], F32))), "FAIL", exact="x.vts.Hsig: rel,abs-error-max",
      ref=v0)
    F("mutant: VTK coordinates changed (structure and untyped arrays are exact)", B(write_vts(P("k3/x.vts"), hv[::-1].copy())), "FAIL", "x.vts.Hsig", ref=v0)
    # -- delivered data and structure cannot disappear (critic review 2026-12-06, finding 6)
    X("mutant: a VTK file with a damaged closing tag (</VTKFil>)", v0, write_vts(P("k4/x.vts"), hv, tail=b"\n  </AppendedData>\n</VTKFil>\n"), "FAIL",
      "unreadable candidate", tag="vts-closing-tag", want=lambda x: x["fields_compared"] == 0)
    X("mutant: a VTK file truncated after the appended data (no closing tags)", v0, write_vts(P("k5/x.vts"), hv, tail=b"\n"), "FAIL",
      "unreadable candidate", tag="vts-closing-tag")
    X("mutant: a VTK file with bytes between the last array and </AppendedData>", v0,
      write_vts(P("k6/x.vts"), hv, tail=b"\0\0\0\0\n  </AppendedData>\n</VTKFile>\n"), "FAIL", "unreadable candidate", tag="vts-closing-tag")
    hfq, hdir = np.asarray(ds["hot.freq"].data()), np.asarray(ds["hot.dir"].data())
    hac = np.asarray(ds["hot.AC2"].data())
    H0, H1, H2 = (bind_dir(P(n), CASE, outputs=["a.hot", "b.hot"]) for n in ("h0", "h1", "h2"))
    for dd, fa in ((H0, 1.0), (H1, 1.0), (H2, 100.0)):
        write_hot(os.path.join(dd, "a.hot"), hac * F32(fa), hfq, hdir)
        write_hot(os.path.join(dd, "b.hot"), hac * F32(0.5), hfq, hdir)
    got = load(H0)[0]
    fact("control: two hotfiles of one run are two namespaces (no field of the first is overwritten by the second)",
         "hot@a.hot.AC2" in got and "hot@b.hot.AC2" in got and "hot.AC2" not in got
         and float(np.asarray(got["hot@a.hot.AC2"].data()).max()) == 2.0 * float(np.asarray(got["hot@b.hot.AC2"].data()).max()), ", ".join(got)[:160])
    X("control: two runs with the same two hotfiles", H0, H1, "PASS", want=lambda x: x["fields_compared"] == len(got))
    X("mutant: the earlier of two hotfiles has 100 x AC2 (the later one is identical)", H0, H2, "FAIL", exact="hot@a.hot.AC2: differs",
      tag="second-hotfile-100x-ac2")
    try:
        from .loaders import _add
        _add(OrderedDict(got), OrderedDict([("hot@a.hot.AC2", got["hot@a.hot.AC2"])]), "c.hot")
        dup = False
    except ValueError:
        dup = True
    fact("control: a second file that would deliver an existing field name is an error, never an overwrite", dup, "ValueError")
    n0 = write_hot(P("n0/a.hot"), hac, hfq, hdir, chtime="20260320.060000")
    n1 = write_hot(P("n1/a.hot"), hac, hfq, hdir, chtime="20260321.060000")
    X("control: identical restart files (nonstationary: with a time)", n0, write_hot(P("n2/a.hot"), hac, hfq, hdir, chtime="20260320.060000"), "PASS",
      want=lambda x: any(r["field"] == "hot.time" for r in x["results"]))
    X("mutant: the restart time of the hotfile one day later", n0, n1, "FAIL", exact="hot.time: differs", tag="restart-time")
    X("mutant: a stationary hotfile against a restart file with a time (header and time are fields)", P("h0/a.hot"), n0, "FAIL", "hot.header: differs",
      tag="restart-time")

    def text(path, body):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            f.write(body)
        return path
    fact("control (fail-first): float64 cannot tell 9007199254740992 from 9007199254740993",
         float("9007199254740992") == float("9007199254740993"), "float64(2^53) == float64(2^53 + 1)")
    w0 = text(P("w0/u.txt"), "count 9007199254740992 1.0\n")
    X("control: an unresolved text payload, identical", w0, text(P("w1/u.txt"), "count 9007199254740992 1.0\n"), "PASS")
    X("mutant: integer tokens 9007199254740992 and 9007199254740993 in an unresolved text payload", w0,
      text(P("w2/u.txt"), "count 9007199254740993 1.0\n"), "FAIL", exact="u.txt.numbers: differs", tag="numbers-2p53")
    X("mutant: the same number printed as 1.00 in an unresolved payload (preserved exactly, no typed rule)", w0,
      text(P("w3/u.txt"), "count 9007199254740992 1.00\n"), "FAIL", exact="u.txt.numbers: differs", tag="numbers-2p53")
    # -- replay: both parity attestations, identities and completeness before a report is merged (finding 7)
    from . import twin
    files = pair_docs(TDIR)
    ME = lambda name, fl, ok, tag="replay-parity-attestation": fact(name, ok(twin.merge_errors(fl, TDIR)), "; ".join(twin.merge_errors(fl, TDIR)[:2]), tag)
    ME("control: 28 pair documents with both attestations and matching identities may be merged", files, lambda e: e == [], tag=None)

    def pairs_with(case, tw, fn):
        out = copy.deepcopy(files)
        for name, e in out:
            if name == f"{case}.{tw}.json":
                fn(e)
        return out
    par = pairs_with("haringvliet01", "o0", lambda e: e.__setitem__("inst_outputs_equal_serial", False))
    ME("mutant: only haringvliet01.o0.json says inst_outputs_equal_serial = false (the critic's witness): the merge is refused", par,
       lambda e: len(e) == 1 and e[0].startswith("haringvliet01/o0: reference parity not attested"))
    ME("mutant: the per-pair attestation of the reference parity is missing", pairs_with("ring", "fma", lambda e: e["twins"]["fma"].pop("inst_outputs_equal_serial")),
       lambda e: len(e) == 1 and e[0].startswith("ring/fma: reference parity not attested"))
    ME("mutant: the savepoint twin does not deliver the outputs of the pristine twin",
       pairs_with("refrac", "fma", lambda e: e["twins"]["fma"].__setitem__("savepoint_twin_outputs_equal_pristine_twin", False)),
       lambda e: len(e) == 1 and "twin parity not attested" in e[0])
    ME("mutant: one of the 28 pairs is missing", [f for f in files if f[0] != "canairy_nest.fma.json"], lambda e: e == ["canairy_nest/fma: pair missing"])
    ME("mutant: a pair replayed by another judge", pairs_with("shoal01", "o0", lambda e: e["twins"]["o0"]["identity"]["comparator"].__setitem__("sha256", "0" * 64)),
       lambda e: len(e) == 1 and "another judge" in e[0])
    ME("mutant: a pair replayed under another table", pairs_with("shoal01", "o0", lambda e: e["twins"]["o0"]["identity"]["tables"].__setitem__("outputs", "0" * 64)),
       lambda e: len(e) == 1 and "other tables" in e[0])
    ME("mutant: a run of another deck than the registered deck of its case",
       pairs_with("slancur", "fma", lambda e: [d.__setitem__("deck_sha256", "0" * 64) for d in (e["twins"]["fma"]["identity"]["runs"]["fmai"], e["runs"]["fmai"])]),
       lambda e: len(e) == 1 and "not of the registered deck" in e[0])
    ME("mutant: a run of another case in a pair document", pairs_with("slancur", "fma", lambda e: [d.__setitem__("case", "ring") for d in (e["twins"]["fma"]["identity"]["runs"]["inst"], e["runs"]["inst"])]),
       lambda e: "is of case 'ring'" in e[0] and all(x.startswith("slancur") for x in e))
    ME("mutant: the serial reference of one pair is not the pinned oracle executable",
       pairs_with("shoal03", "o0", lambda e: e["twins"]["o0"]["identity"]["runs"]["serial"].__setitem__("exe_sha256", "9" * 64)),
       lambda e: any("not the pinned oracle executable" in x for x in e))
    import contextlib
    import io
    zero = pairs_with("haringvliet01", "o0", lambda e: e["runs"]["serial"].__setitem__("exe_sha256", "0" * 64))
    ME("mutant: only the OUTER runs.serial.exe_sha256 of haringvliet01.o0.json is 64 zeros (pass 2 finding 7): the merge is refused", zero,
       lambda e: any("outer and inner identity of run serial disagree in exe_sha256" in x for x in e)
       and any("published serial reference is not the pinned" in x for x in e), tag="replay-outer-serial-zero")
    ME("mutant: an outer run record of another deck than the replayed one",
       pairs_with("ring", "fma", lambda e: e["runs"]["fmai"].__setitem__("deck_sha256", "0" * 64)),
       lambda e: any("outer and inner identity of run fmai disagree in deck_sha256" in x for x in e), tag="replay-outer-serial-zero")
    ME("mutant: the two documents of one case record different serial runs (outer iterations)",
       pairs_with("shoal02", "fma", lambda e: e["runs"]["serial"].__setitem__("iterations", 7)),
       lambda e: any("recorded differently in two pair documents" in x for x in e), tag="replay-outer-serial-zero")
    os.makedirs(P("merge_zero"))
    for name, e in zero:
        with open(os.path.join(P("merge_zero"), name), "w") as f:
            json.dump(e, f)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = twin.main(["merge", "--from", P("merge_zero"), "--out", P("merged_zero.json"), "--tables", TDIR, "--check-expectations",
                        "--compare", os.path.join(TDIR, "replay_report.json")])
    fact("mutant: `twin merge --check-expectations --compare` on the documents with the zeroed outer serial hash exits 1 and writes no report",
         rc == 1 and not os.path.exists(P("merged_zero.json")) and "REFUSED" in buf.getvalue(), buf.getvalue().strip().split("\n")[0],
         "replay-outer-serial-zero")
    os.makedirs(P("merge"))
    for name, e in par:
        with open(os.path.join(P("merge"), name), "w") as f:
            json.dump(e, f)
    import contextlib
    import io
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = twin.main(["merge", "--from", P("merge"), "--out", P("merged_report.json"), "--tables", TDIR])
    fact("mutant: `twin merge` on the documents with the failed reference parity exits 1 and writes no report", rc == 1
         and not os.path.exists(P("merged_report.json")) and "REFUSED" in buf.getvalue(), buf.getvalue().strip().split("\n")[0], "replay-parity-attestation")
    # -- units of the registry (the two source / unit fixes)
    code = ["      SUBROUTINE SWINIT", "      OVUNIT(IVTYPE) = UH", "      END", "      SUBROUTINE SWPREP", "      OVUNIT(IVTYPE) = 'W/m2'", "      END"]
    a_, b_ = mkquantities.routine(code, "SWINIT")
    fact("mutant: a unit assignment after the END of SWINIT (the INRHOG loop of SWPREP) is outside the scanned routine; NPART (171) stays in m",
         (a_, b_) == (0, 2) and QUANTITIES[171][2] == "m" and "W/m2" not in "\n".join(code[a_:b_ + 1]), f"SWINIT = lines {a_ + 1}..{b_ + 1}, unit {QUANTITIES[171][2]!r}",
         "npart-unit")
    fact("control: the units SWPREP assigns under SET INRHOG 1 are a separate table (swanmain.ftn:4035-4044)",
         INRHOG1_UNITS.get(55) == "W/m2" and INRHOG1_UNITS.get(7) == "W/m2" and 171 not in INRHOG1_UNITS and QUANTITIES[55][2] == "m2/s",
         f"Ssurf: {QUANTITIES[55][2]} / {INRHOG1_UNITS.get(55)}")
    from .selftest import write_mat
    ssurf = np.array([[0.0, 1e-3, 5e-2, 1e-2]], "<f4")
    for sub, case in (("g0", CASE_RHOG), ("g1", CASE_RHOG), ("g2", CASE), ("g3", CASE)):
        write_mat(P(sub + "/t.mat"), [("Ssurf", ssurf)])
        bind_dir(P(sub), case)
    F("control: binary Ssurf of a run without SET INRHOG is typed m2/s (pending row: exact, identical)", P("g3/t.mat"), "PASS", ref=P("g2/t.mat"),
      want=lambda x: res(x, "t.mat.Ssurf")["quantity"]["unit"] == "m2/s")
    F("mutant: binary Ssurf of a run with SET INRHOG 1 is W/m2 and does not fit the m2/s row", P("g1/t.mat"), "FAIL",
      exact="t.mat.Ssurf: unit-mismatch", ref=P("g0/t.mat"), tag="inrhog-ssurf-unit",
      want=lambda x: res(x, "t.mat.Ssurf")["quantity"]["unit"] == "W/m2")

    # --------------------------------------------- lane m1b-swgcmp-followup: TABLE HEAD `[ ]`, exact formats, Dspr print / mask
    def head_table(path, rows, dspr_fmt="%9.4f"):
        """A SWAN TABLE HEAD file as swanout2 writes it: QB has the blank unit OVUNIT(8) = ' ' printed as `[ ]`."""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            f.write("%\n%       Hsig          Dspr          Qb            Ssurf         Ubot\n"
                    "%       [m]           [degr]        [ ]           [m2/s]        [m/s]\n%\n")
            for r in rows:
                f.write(("%12.5f  " + dspr_fmt + "  %12.5f  %12.4E  %12.5f\n") % tuple(r))
        return path
    HR = [(3.0, 25.0, 0.5, 1.0e-2, 0.5), (1.0, 40.0, 0.0, -1.4239E-04, 0.3), (0.0, 81.0285, 0.0, 0.0, 0.0), (2.0, 30.0, 1.0, 5.0e-2, 1.1)]
    TOH = proposed("outputs", hmin=math.sqrt(0.001) * 3.0, hmax=3.0)
    h0 = B(head_table(P("h0/h.tab"), HR))
    from .loaders import load_table as _lt
    hd = _lt(h0, "h.tab", DK[CASE])
    fact("control (fail-first): the pre-followup unit-line test `all(u.startswith('[') ...)` rejects `[ ]` (split into `[`, `]`): "
         "every column of a TABLE HEAD with QB lost its header",
         not all(u.startswith("[") for u in "[m]  [degr]  [ ]  [m2/s]".split()), "`]` does not start with `[`")
    H = lambda name, cand, expect, reason=None, exact=None, want=None, ref=h0, tag=None, **kw: record(
        name, compare_paths(ref, cand, kw.pop("tol", TOH), fills={}, **kw), expect, reason, exact, want, tag)
    H("control: TABLE HEAD with the `[ ]` unit of QB: every column parsed, typed and bound (Qb unit '', Ssurf m2/s)", h0, "PASS",
      want=lambda x: res(x, "h.tab.Qb")["quantity"] == {"id": 8, "name": "Qb", "unit": ""} and res(x, "h.tab.Ubot")["format"] == "table-head")
    fact("control: the parsed head table has the five named columns, format table-head, units m / degr / '' / m2/s / m/s",
         sorted(hd) == sorted("h.tab." + n for n in ("Hsig", "Dspr", "Qb", "Ssurf", "Ubot"))
         and [hd["h.tab." + n].meta["quantity"]["unit"] for n in ("Hsig", "Dspr", "Qb", "Ssurf", "Ubot")] == ["m", "degr", "", "m2/s", "m/s"]
         and all(f.meta["format"] == "table-head" for f in hd.values()), str({k: f.meta.get("quantity") for k, f in hd.items()}))
    with open(P("h0/broken.tab"), "w") as f:
        f.write("%\n%  Hsig  Qb\n%  [m] x [ ]\n%\n  1.0  0.5\n")
    hb = _lt(P("h0/broken.tab"), "b.tab", None)
    fact("control: `%  [m] x [ ]` is not a unit line: the head table is read headerless (c1, c2)", sorted(hb) == ["b.tab.c1", "b.tab.c2"], str(sorted(hb)))
    hx = B(head_table(P("hx/h.tab"), HR))
    with open(hx) as f:
        txt = f.read()
    with open(hx, "w") as f:
        f.write(txt.replace("[ ]   ", "[1]   ", 1))
    H("mutant: the candidate prints the QB unit as `[1]` where the reference prints SWAN's blank unit `[ ]` (the unit is parsed, not skipped)",
      hx, "FAIL", exact="h.tab.Qb: typing", tag="table-head-empty-unit")
    hr1 = [list(r) for r in HR]
    hr1[0][2] = 0.50001
    H("control: QB 0.50000 -> 0.50001 printed (one digit, inside rel 5e-5 x 0.5; the printed zeros cannot prove the 4.8e-7 floor, so "
      "the raw claim stays unproven: needs-binary-evidence for prod, as for every formatted row)",
      B(head_table(P("h1/h.tab"), hr1)), "PASS", want=lambda x: res(x, "h.tab.Qb")["text_quantum"]["raw_claim"]["n_unproven"] >= 1
      and x["prod_admission"]["admissible"] is False)
    hr2 = [list(r) for r in HR]
    hr2[1][2] = 0.00001
    H("mutant: QB 0 -> 0.00001 printed where the reference has no breaking (beyond abs_floor 4.8e-7)",
      B(head_table(P("h2/h.tab"), hr2)), "FAIL", "h.tab.Qb: bounded", tag="roi-exact-formats")
    TEXF = copy.deepcopy(TOH.doc)
    for r in TEXF["observables"]:
        if r["match"] == r"\.Qb$":
            r["formats"], r["exact_formats"] = ["mat5-f4"], ["table-head"]
    TEXF = Tolerances(TEXF, source="selftest: Qb with exact_formats [table-head]")
    H("mutant: QB one printed digit off under a row with exact_formats [table-head] (exact under the row, no printed-digit allowance)",
      B(head_table(P("h1/h.tab"), hr1)), "FAIL", exact="h.tab.Qb: differs", tol=TEXF, tag="roi-exact-formats",
      want=lambda x: res(x, "h.tab.Qb").get("exact_format") == "table-head")
    hr3 = [list(r) for r in HR]
    hr3[1][3] = 1.4239E-04
    H("mutant: the signed table DISSURF -1.4239E-04 printed as its absolute value", B(head_table(P("h3/h.tab"), hr3)), "FAIL",
      "h.tab.Ssurf: bounded", tag="ssurf-signed")
    fact("control (fail-first): the printed Dspr 81.0285 lies above sqrt(2) 180/pi = 81.0284685 as a number; only the raw interval "
         "[81.02845, 81.02855] of its printed digits contains a value in range", 81.0285 > math.degrees(math.sqrt(2.0)) > 81.02845,
         f"{math.degrees(math.sqrt(2.0))!r}")
    H("control: Dspr printed 81.0285 at a zero-energy cell in reference and candidate (SWAN 4-decimal print of sqrt(2) 180/pi, E23 (c))",
      h0, "PASS", want=lambda x: res(x, "h.tab.Dspr")["verdict"] == "PASS")
    hr4 = [list(r) for r in HR]
    hr4[2][1] = 81.0290
    h4 = B(head_table(P("h4/h.tab"), hr4))
    H("mutant: Dspr printed 81.0290 in reference AND candidate (no raw value behind the digits is <= sqrt(2) 180/pi)", h4, "FAIL",
      exact="h.tab.Dspr: bounds", ref=h4, tag="dspr-printed-bound")
    hr5 = [list(r) for r in HR]
    hr5[2][1] = 75.0
    H("control: Dspr 81.0285 -> 75.0 deg at the zero-energy cell (outside the reference Hsig mask: excluded and counted)",
      B(head_table(P("h5/h.tab"), hr5)), "PASS", want=lambda x: res(x, "h.tab.Dspr")["energy_mask"]["n_excluded_by_mask"] == 1)
    hr6 = [list(r) for r in HR]
    hr6[0][1] = 25.2
    H("mutant: Dspr 25.0 -> 25.2 deg at the energetic cell (Hsig 3 m: inside the mask)", B(head_table(P("h6/h.tab"), hr6)), "FAIL",
      exact="h.tab.Dspr: bounded", tag="dspr-calm-mask")
    hr7 = [list(r) for r in HR]
    hr7[2][1] = 90.0
    H("mutant: Dspr 90 deg at the masked cell (the mask excludes the tolerance, never the physical range)", B(head_table(P("h7/h.tab"), hr7)),
      "FAIL", exact="h.tab.Dspr: bounds", tag="dspr-calm-mask")
    # -- strict JSON (FINDINGS E21 (a)): every evidence / table / registry document
    bad_json = {"1e309": '{"a": 1e309}', "NaN": '{"a": NaN}', "-Infinity": '{"a": -Infinity}', "duplicate": '{"a": {"b": 1, "b": 2}}'}
    rej = {}
    for k, txt in bad_json.items():
        try:
            loads_strict(txt)
            rej[k] = False
        except StrictJSONError:
            rej[k] = True
    fact("control (fail-first): json.loads accepts 1e309 (-> inf), NaN, -Infinity and a duplicate member name (the last wins)",
         math.isinf(json.loads(bad_json["1e309"])["a"]) and json.loads(bad_json["duplicate"])["a"]["b"] == 2, "json.loads permissive")
    fact("control: loads_strict rejects 1e309, NaN, -Infinity and a duplicate member name at depth 2", all(rej.values()), str(rej))
    good_row = {"match": r"\.Hsig$", "class": "real", "calm_frac": 0.01, "rel": 0.005, "abs_calm_frac": 1e-3}
    for nm, txt in (("a duplicate `rel` (0.005, then 0.5)", json.dumps({"schema": "swg-tolerance-2", "status": "selftest", "observables": [good_row]})
                     .replace('"rel": 0.005', '"rel": 0.005, "rel": 0.5')),
                    ("rel = 1e309", json.dumps({"schema": "swg-tolerance-2", "status": "selftest", "observables": [good_row]}).replace("0.005", "1e309")),
                    ("rel = NaN", json.dumps({"schema": "swg-tolerance-2", "status": "selftest", "observables": [good_row]}).replace("0.005", "NaN"))):
        fn = P("strict_%d.json" % len(checks))
        with open(fn, "w") as f:
            f.write(txt)
        record(f"mutant: tolerance table with {nm}", compare_paths(sp_ref, sp_same, fn, fills={}), "FAIL", "not JSON", tag="strict-json",
               want=lambda x: x["fields_compared"] == 0)
    # -- exception-mask registries: a case registered in two registries is ambiguous (fail closed)
    d1, d2 = P("excA"), P("excB")
    for dd in (d1, d2):
        os.makedirs(dd, exist_ok=True)
        with open(os.path.join(dd, CASE + ".json"), "w") as f:
            json.dump({"case": CASE, "fields": {}}, f)
    old_dirs = api_mod.EXCEPTION_MASK_DIRS
    try:
        api_mod.EXCEPTION_MASK_DIRS = (d1, d2)
        record("mutant: the case's exception masks are registered in two registries", compare_paths(t0, t0, TO), "FAIL", "registered twice",
               tag="mask-registry-double")
        api_mod.EXCEPTION_MASK_DIRS = (d1, P("excNone"))
        record("control: the same registry once", compare_paths(t0, t0, TO), "PASS")
        with open(os.path.join(d2, CASE + ".json"), "w") as f:
            f.write('{"case": "%s", "fields": {}, "fields": {"s.tab.Dir": {"n_fill": 0}}}' % CASE)
        api_mod.EXCEPTION_MASK_DIRS = (P("excNone"), d2)
        record("mutant: an exception-mask registry with a duplicate member name", compare_paths(t0, t0, TO), "FAIL", "exception-mask registry",
               tag="strict-json")
    finally:
        api_mod.EXCEPTION_MASK_DIRS = old_dirs
    # -- spherical coordinates: Xp / Yp in degrees with OVEXCV = -999 (swanpre1.ftn:830-840)
    sph = Deck(_HEAD + "COORDINATES SPHERICAL\n" + _GRID % "CIRCLE" + _REQ)
    fact("control (fail-first): a cartesian deck types Xp in m", _typed("Xp", "table", "table-head", DK[CASE])["quantity"]["unit"] == "m",
         str(_typed("Xp", "table", "table-head", DK[CASE])["quantity"]))
    mx = _typed("Xp", "table", "table-head", sph)
    my = _typed("Yp", "table", "table-head", sph)
    fact("control: a COORDINATES SPHERICAL deck types Xp / Yp in degr with OVEXCV -999", sph.options.get("spherical")
         and mx["quantity"]["unit"] == my["quantity"]["unit"] == "degr" and mx["excv"] == my["excv"] == -999.0, f"{mx} {my}")
    xm = OrderedDict([("p.tab.Xp", Field("p.tab.Xp", "real", np.array([-16.5, -16.4]), (2,), "<f8", meta=dict(mx), quantum=np.array([1e-4, 1e-4])))])
    xc = OrderedDict([("p.tab.Xp", Field("p.tab.Xp", "real", np.array([-16.5, -16.4]), (2,), "<f8",
                                         meta=_typed("Xp", "table", "table-head", DK[CASE]), quantum=np.array([1e-4, 1e-4])))])
    record("mutant: a spherical Xp (degr) against a cartesian Xp (m) of the same numbers", compare(xm, xc, TO, case=CASE, deck=DK[CASE]),
           "FAIL", exact="p.tab.Xp: typing", tag="spherical-xp-unit")

    # --------------------------------------------------------------------- convergence updates (PROPOSED free-run table)
    TF = proposed("state.freerun")
    st = state()
    only = r"COMPDA\.JD(HS|TM)"
    C = lambda name, cand, expect, reason=None, exact=None, want=None, tag=None, ref=st, **kw: mem(
        name, ref, cand, expect, reason, exact, want, tag, tol=kw.pop("tol", TF), **kw)
    cd = lambda doc, col: next(r for r in doc["results"] if col in r["field"])["convergence_delta"]
    C("control: identical convergence updates and history", st, "PASS",
      want=lambda x: cd(x, "JDHS")["reference"]["n_inconsistent"] == 0 and cd(x, "JDHS")["candidate"]["n_checked"] == 9)
    C("control: the candidate's own history differs by 1e-6 and its updates are consistent with it",
      rehist(st, HSAC2=lambda a: a * F32(1 + 1e-6), SACC2=lambda a: np.where(a > 1e-10, a * F32(1 + 1e-6), a)), "PASS", only=only)
    OLD = table([{"match": r"COMPDA\.JDHS", "class": "real", "calm_frac": 0.01, "rel": 5.0, "abs_calm_frac": 5.0},
                 {"match": r"COMPDA\.JDTM", "class": "real", "calm_frac": 0.01, "rel": 10.0, "abs_calm_frac": 1.0}])
    zero = lambda a: np.zeros_like(a)
    C("control (fail-first): zeroed JDHS and JDTM pass the m0-oracle free-run limits (rel = 5 / 10)",
      fmut(fmut(st, "iter.COMPDA.JDHS[iter=2]", zero), "iter.COMPDA.JDTM[iter=2]", zero), "PASS", tol=OLD, only=only)
    C("mutant: every positive JDHS update zeroed", fmut(st, "iter.COMPDA.JDHS[iter=2]", zero), "FAIL",
      exact="iter.COMPDA.JDHS[iter=2]: update-inconsistent,delta", only=only, tag="zeroed-jdhs",
      want=lambda x: cd(x, "JDHS")["candidate"]["n_inconsistent"] == 8 and cd(x, "JDHS")["candidate"]["n_positive"] == 0)
    C("mutant: every positive JDTM update zeroed", fmut(st, "iter.COMPDA.JDTM[iter=2]", zero), "FAIL",
      exact="iter.COMPDA.JDTM[iter=2]: update-inconsistent,delta", only=only, tag="zeroed-jdtm",
      want=lambda x: cd(x, "JDTM")["candidate"]["n_inconsistent"] == 7 and cd(x, "JDTM")["reference"]["n_sentinel_zero"] == 1)
    C("mutant: zeroed JDHS under the lockstep table", fmut(st, "iter.COMPDA.JDHS[iter=2]", zero), "FAIL", "update-inconsistent",
      tol=proposed("state.lockstep"), only=only, tag="zeroed-jdhs")
    stale = rehist(st, HSAC2=lambda a: a * F32(1.001))
    stale["iter.COMPDA.JDHS[iter=2]"] = st["iter.COMPDA.JDHS[iter=2]"]
    C("mutant: stale update (the oracle's JDHS stored over the candidate's own, different history)", stale, "FAIL",
      exact="iter.COMPDA.JDHS[iter=2]: update-inconsistent", only=only)
    C("mutant: consistent update from a history 0.05 m off (beyond b(prev) + b(curr))", rehist(st, HSAC2=lambda a: a + F32(0.05)), "FAIL",
      exact="iter.COMPDA.JDHS[iter=2]: delta", only=only)
    C("mutant: a wet point treated as dry (update 0 by the dry rule)", rehist(st, JDP2=at(3, 0.01)), "FAIL", "dry-sentinel-rule", only=only)
    C("mutant: the 1.E-20 sentinel not honoured (finite period update where the oracle stores 0)", rehist(st, SACC2=at(7, 0.7)), "FAIL",
      "iter.COMPDA.JDTM[iter=2]: dry-sentinel-rule", only=only)
    nohist = without(st, *[k for k in st if "HSAC" in k or "SACC" in k])
    C("mutant: convergence updates without any history to evaluate them from", nohist, "FAIL", "history-missing", ref=nohist, only=only)
    su = state(structured=False)
    C("control: unstructured path (no history record): updates evaluated from the path's own iter.AC2", su, "PASS", ref=su, only=only,
      want=lambda x: "no history record" in cd(x, "JDHS")["evaluation"])
    C("mutant: every positive JDHS update zeroed, unstructured path", fmut(su, "iter.COMPDA.JDHS[iter=2]", zero), "FAIL", "update-inconsistent",
      ref=su, only=only, tag="zeroed-jdhs")
    C("mutant: every positive JDTM update zeroed, unstructured path", fmut(su, "iter.COMPDA.JDTM[iter=2]", zero), "FAIL", "update-inconsistent",
      ref=su, only=only, tag="zeroed-jdtm")
    # -- lost convergence updates (critic review 2026-12-06, finding 1): zero slack on the unstructured path
    tiny, ph, qt = state_tiny()
    dh, dt = float(np.asarray(tiny["iter.COMPDA.JDHS[iter=2]"].data())[ph]), float(np.asarray(tiny["iter.COMPDA.JDTM[iter=2]"].data())[qt])
    fact("control: the synthetic mesh savepoints hold the critic's two updates: DELHS = 1.9073486e-06 m and DELTM = 1.4305115e-06 s",
         dh == 2.0 ** -19 and dt == 3 * 2.0 ** -21, f"JDHS[{ph + 1}] = {dh!r}, JDTM[{qt + 1}] = {dt!r}")
    old_slack = (MD * MS + 4) * 2.0 ** -23 * 2 * 20.0
    fact("control (fail-first): the summation slack of the previous rule ((MDC MSC + 4) 2^-23 (|Hs_cur| + |Hs_prev|)) is far above that update",
         old_slack > 100 * dh, f"slack {old_slack:.3g} m vs update {dh:.3g} m")
    C("control: mesh savepoints with one-ulp updates, identical: every stored update equals the serial-order REAL*4 evaluation bit for bit", tiny,
      "PASS", ref=tiny, only=only, want=lambda x: cd(x, "JDHS")["reference"]["n_inconsistent"] == 0 and cd(x, "JDTM")["candidate"]["n_inconsistent"] == 0)
    C("mutant: the positive JDHS update of 1.9e-6 m at one vertex zeroed (mesh path, operands not captured)",
      fmut(tiny, "iter.COMPDA.JDHS[iter=2]", at(ph, 0.0)), "FAIL", exact="iter.COMPDA.JDHS[iter=2]: update-inconsistent", ref=tiny, only=only,
      tag="zeroed-jdhs-1.9e-6", want=lambda x: cd(x, "JDHS")["candidate"]["n_inconsistent"] == 1)
    C("mutant: the positive JDTM update of 1.4e-6 s at one vertex zeroed (mesh path, operands not captured)",
      fmut(tiny, "iter.COMPDA.JDTM[iter=2]", at(qt, 0.0)), "FAIL", exact="iter.COMPDA.JDTM[iter=2]: update-inconsistent", ref=tiny, only=only,
      tag="zeroed-jdtm-1.4e-6", want=lambda x: cd(x, "JDTM")["candidate"]["n_inconsistent"] == 1)
    C("mutant: both updates zeroed under the lockstep table", fmut(fmut(tiny, "iter.COMPDA.JDHS[iter=2]", at(ph, 0.0)), "iter.COMPDA.JDTM[iter=2]", at(qt, 0.0)),
      "FAIL", "update-inconsistent", ref=tiny, only=only, tol=proposed("state.lockstep"), tag="zeroed-jdhs-1.9e-6",
      want=lambda x: x["fields_failed"] == 2)
    C("mutant: a stored mesh update one ulp above its evaluation (no slack in either direction)", fmut(tiny, "iter.COMPDA.JDHS[iter=2]", ulps(4, 1)),
      "FAIL", exact="iter.COMPDA.JDHS[iter=2]: update-inconsistent", ref=tiny, only=only, tag="zeroed-jdhs-1.9e-6")
    cap = OrderedDict(tiny)
    scal = np.asarray(tiny["solve.scalars"].data())
    for it, sfx in ((2, "CURR"), (1, "PREV")):
        h, t = hs_tm_serial(np.asarray(tiny[f"iter.AC2[iter={it}]"].data()), np.asarray(tiny["solve.SPCSIG"].data()), scal[2], scal[1])
        for nm, a in (("HS", h), ("TM", t)):
            cap[f"iter.{nm}{sfx}[iter=2]"] = Field(f"iter.{nm}{sfx}[iter=2]", "real", a, a.shape, "<f4")
    C("control: captured operands (iter.HSCURR / HSPREV / TMCURR / TMPREV) are the pinned operands of the mesh update", cap, "PASS", ref=cap, only=only,
      want=lambda x: "captured operands" in cd(x, "JDHS")["evaluation"])
    C("mutant: the 1.9e-6 m update zeroed against captured operands", fmut(cap, "iter.COMPDA.JDHS[iter=2]", at(ph, 0.0)), "FAIL",
      exact="iter.COMPDA.JDHS[iter=2]: update-inconsistent", ref=cap, only=only, tag="zeroed-jdhs-1.9e-6")
    # -- low-energy floor F_stopc (lane m1b-swgcmp-followup): b(x) = max(min(cap, rel |x|), 1e-3 PNUMS(2)), PNUMS(2) = DHABS
    def with_pn(d, dhabs):
        pn = np.zeros(30, F32)
        pn[20], pn[1] = 1.0, dhabs
        return fmut(d, "iter.pnums[iter=2]", lambda a: pn.copy())
    lowe = with_pn(rehist(st, HSAC1=lambda a: (a * F32(1e-4)).astype(F32), HSAC2=lambda a: (a * F32(1e-4)).astype(F32)), 0.005)
    onlyh = r"COMPDA\.JDHS"
    near = rehist(lowe, HSAC2=lambda a: at(2, a[2] + F32(3e-6))(a))
    C("control: low-energy history (HS ~ 1e-4 m, PNUMS(2) = 0.005): a consistent 3e-6 m update difference is inside 2 x 1e-3 PNUMS(2)",
      near, "PASS", ref=lowe, only=onlyh, want=lambda x: cd(x, "JDHS")["floor"]["floor"] == 1e-3 * float(F32(0.005)))
    C("control (fail-first): the same difference without the floor (PNUMS(2) = 0 in both paths) fails the committed budget",
      with_pn(near, 0.0), "FAIL", exact="iter.COMPDA.JDHS[iter=2]: delta", ref=with_pn(lowe, 0.0), only=onlyh)
    C("mutant: a consistent 2e-5 m update difference at the low-energy point (beyond 2 x 5e-6 m)",
      rehist(lowe, HSAC2=lambda a: at(2, a[2] + F32(2e-5))(a)), "FAIL", exact="iter.COMPDA.JDHS[iter=2]: delta", ref=lowe, only=onlyh,
      tag="jdhs-stopc-floor")
    C("mutant: the low-energy JDHS updates zeroed (the floor never admits an update that is not the path's own)",
      fmut(lowe, "iter.COMPDA.JDHS[iter=2]", zero), "FAIL", "update-inconsistent", ref=lowe, only=onlyh, tag="jdhs-stopc-floor")
    C("mutant: the candidate records no PNUMS (the floor cannot be established)", without(near, "iter.pnums[iter=2]"), "FAIL", "pnums-missing",
      ref=lowe, only=onlyh, tag="jdhs-stopc-floor")
    C("mutant: the candidate ran with another stop criterion (PNUMS(2) 0.01 vs 0.005)", with_pn(near, 0.01), "FAIL", "pnums-differ",
      ref=lowe, only=onlyh, tag="jdhs-stopc-floor")
    C("control: the floor under the lockstep table (rel 5e-6): the same 3e-6 m difference is admitted", near, "PASS", ref=lowe, only=onlyh,
      tol=proposed("state.lockstep"))
    # -- L0174 F1 ratification item 1: monotone calm allowance max(abs_calm_frac * peak, rel * |ref|) of `real` rows, on the
    #    PROPOSED JHS lockstep and JUBOT free-run rows (numbers unchanged): cutoff cell, 3 x rel, ref = 0, zero peak
    from .core import judge as _judge, measure as _measure
    rows = {}
    for tname, fld in (("state.lockstep", "iter.COMPDA.JHS[iter=2]"), ("state.freerun", "iter.COMPDA.JUBOT[iter=7]")):
        rows[tname] = load_tolerances(os.path.join(TDIR, tname + ".proposed.json")).lookup(fld)

    def calm_case(row, refv, err_rel=None, err_abs=None, peak=1.0):
        r = np.array([peak, 0.5 * peak] + list(refv), np.float64)
        c = r.copy()
        if err_rel is not None:
            c[2] = r[2] * (1.0 + err_rel)
        if err_abs is not None:
            c[2] = r[2] + err_abs
        m = _measure(array_field("x", r), array_field("x", c), row)
        return _judge(m, row), m

    for tname, row in rows.items():
        rel, cf, acf = row["rel"], row["calm_frac"], row["abs_calm_frac"]
        below = 0.99575 * cf                                 # the registered exceedances sit just below |ref| = 0.01 peak
        (v, why), m = calm_case(row, [below], err_rel=0.68 * rel)
        old_rule_fails = (0.68 * rel * below) > acf          # the former floor abs_calm_frac * peak at the same cell
        fact(f"control (fail-first): {tname} {row['match']}: a calm cell just below the cutoff with its own error 0.68 rel PASSes "
             f"the monotone rule and FAILed the former floor abs_calm_frac * peak", v == "PASS" and old_rule_fails and
             m["max_calm_over_monotone_allowed"]["value"] <= 1.0, f"{v} {why} old_rule_fails={old_rule_fails}")
        (v1, _), m1 = calm_case(row, [cf], err_rel=0.99 * rel)
        (v2, _), m2 = calm_case(row, [np.nextafter(cf, 0.0)], err_rel=0.99 * rel)
        fact(f"control: {tname}: the cutoff cell (|ref| = calm_frac peak, energetic) and its calm neighbour one ulp below both PASS at "
             f"0.99 rel (the allowance is continuous at the cutoff)", v1 == "PASS" and v2 == "PASS", f"{v1} {v2}")
        for lab, refv in (("just below the cutoff", below), ("at 1e-4 of the cutoff", 1e-4 * cf)):
            (v, why), _ = calm_case(row, [refv], err_rel=3.0 * rel)
            refv_allow = max(acf, rel * refv)
            record(f"mutant: {tname}: a calm cell {lab} with 3 x rel error (above the floor too) still FAILs", {
                "verdict": v, "fail_reasons": why}, "FAIL", exact=["calm"] if 3.0 * rel * refv > acf else None, tag="calm-monotone") \
                if 3.0 * rel * refv > acf else fact(f"control: {tname}: 3 x rel at {lab} is below the calibrated floor (not a rel claim)",
                                                     v == "PASS", f"{v} {why} allow={refv_allow}")
        (v, why), _ = calm_case(row, [cf * 1.5], err_rel=3.0 * rel)
        record(f"mutant: {tname}: an energetic cell with 3 x rel FAILs (rel is never loosened)", {"verdict": v, "fail_reasons": why},
               "FAIL", exact="rel", tag="calm-monotone")
        (v, why), _ = calm_case(row, [0.0], err_abs=0.99 * acf)
        fact(f"control: {tname}: ref = 0 with |d| = 0.99 abs_calm_frac peak PASSes (floor preserved at ref = 0)", v == "PASS", f"{v} {why}",
             )
        (v, why), _ = calm_case(row, [0.0], err_abs=1.5 * acf)
        record(f"mutant: {tname}: ref = 0 with |d| = 1.5 abs_calm_frac peak FAILs (the floor is not loosened at ref = 0)",
               {"verdict": v, "fail_reasons": why}, "FAIL", exact="calm", tag="calm-monotone")
        z = np.zeros(4)
        zc = z.copy(); zc[1] = 1e-30
        v, why = _judge(_measure(array_field("x", z), array_field("x", zc), row), row)
        record(f"mutant: {tname}: an all-zero reference field with one 1e-30 candidate value FAILs (abs_zero_peak = 0)",
               {"verdict": v, "fail_reasons": why}, "FAIL", "zero-peak", tag="calm-monotone")
    # -- L0181 DECISION (Sol r1 Class A #6): the monotone calm allowance is scoped to the two reviewed rows ONLY; every other
    #    real row (Botlev, JBOTLV, JQB, JURSEL, JHS free run, JUBOT lockstep, ...) keeps the former floor abs_calm_frac * peak
    import json as _json
    flagged, n_disc = [], 0
    for tname in ("outputs", "state.freerun", "state.lockstep"):
        for row in _json.load(open(os.path.join(TDIR, tname + ".proposed.json")))["observables"]:
            if row.get("calm_monotone"):
                flagged.append((tname, row["match"]))
                continue
            if row.get("class") != "real" or "abs_calm_ulp32" in row:
                continue
            rel, cf, acf = row["rel"], row["calm_frac"], row["abs_calm_frac"]
            below = 0.99575 * cf
            err = 0.99 * rel                                                  # inside rel * |ref| (the monotone allowance)
            if err * below <= acf:                                           # not discriminating: below the floor anyway
                continue
            n_disc += 1
            row = {k: x for k, x in row.items() if k not in ("quantity", "formats", "unit", "min", "max")}   # the calm metric alone
            (v, why), _ = calm_case(row, [below], err_rel=err)
            record(f"mutant: {tname} {row['match']}: a calm cell just below the cutoff with error {err / rel:.2f} rel (inside rel * |ref|, "
                   f"above the floor) FAILs -- the monotone allowance is NOT applied to an unreviewed row", {"verdict": v, "fail_reasons": why},
                   "FAIL", exact="calm", tag="calm-monotone")
    fact("control: calm_monotone is carried by exactly the two reviewed rows (JHS lockstep, JUBOT free run)",
         sorted(flagged) == sorted([("state.lockstep", r"^iter\.COMPDA\.JHS\[[^\]]*iter=\d+\]$"),
                                    ("state.freerun", r"^iter\.COMPDA\.JUBOT\[[^\]]*iter=\d+\]$")]) and n_disc > 0, f"{flagged} {n_disc}")
    # -- L0174 F1 ratification item 2 (Option a): ALIAS1 excluded from prod scoring only under both guards (alias1_guard.py)
    from .alias1_guard import fixture_guard, static_guard
    st = static_guard()
    fact("control: the static ALIAS1 guard parses the COMPDA access declarations of src/** (no read, kFixedCols found)",
         st["ok"] and st["n_compda_decls"] > 0 and set(st["read_cols"]) >= {"JDP1", "JDP2", "JHS", "JDHS", "JDTM"}, str(st["errors"]),
         )
    from . import core as _core
    prow = load_tolerances(os.path.join(TDIR, "state.freerun.proposed.json")).lookup("iter.COMPDA.ALIAS1[iter=6]")
    fact("control (L0181 DECISION): the ALIAS1 prod exclusion is DISABLED (core flag off, no PROPOSED row carries prod_exclusion)",
         _core.ALIAS1_EXCLUSION_ENABLED is False and "prod_exclusion" not in prow and all(
             "prod_exclusion" not in load_tolerances(os.path.join(TDIR, t + ".proposed.json")).lookup("iter.COMPDA.ALIAS1[iter=6]")
             for t in ("state.freerun", "state.lockstep")), "flag/rows")
    TA = Tolerances({"schema": "swg-tolerance-2", "status": "selftest", "observables": [dict(prow, prod_exclusion="alias1_guard")]},
                    source="selftest")
    sink = np.array([3.628, -1.0, 2.0e-3, 0.5], F32)          # the measured 0.225 relative cancellation of m1b_wind_cap/fma
    sinkc = sink.copy(); sinkc[0] = F32(4.443)
    AL = lambda a, al: {"iter.COMPDA.ALIAS1[iter=6]": Field("iter.COMPDA.ALIAS1[iter=6]", "real", a, a.shape, "<f4",
                                                            meta={"aliases": list(al)})}
    good_al = ["JDSXB", "JDSXS", "JDSXW", "JGENR", "JPBOT", "JQB", "JRADS"]
    shp = np.array([3.628, -1.0, 2.0e-3, 0.5, 0.0], F32)       # Sol r1 probe: a shape mismatch with matching alias metadata
    for md in ("prod", "strict"):
        mem(f"mutant: ALIAS1 0.225 rel cancellation with both guards holding FAILs in {md} (exclusion disabled, L0181)", AL(sink, good_al),
            AL(sinkc, good_al), "FAIL", "rel" if md == "prod" else "differs", tol=TA, only=r"ALIAS1", mode=md, tag="alias1-guard")
        mem(f"mutant: ALIAS1 shape mismatch with matching alias metadata FAILs in {md} (exclusion disabled)", AL(sink, good_al),
            AL(shp, good_al), "FAIL", "shape", tol=TA, only=r"ALIAS1", mode=md, tag="alias1-guard")
    _core.ALIAS1_EXCLUSION_ENABLED = True                     # the guarded path itself, should it ever be enabled
    try:
        for md in ("prod", "strict"):
            mem(f"mutant: [exclusion enabled] ALIAS1 shape mismatch with matching alias metadata still FAILs in {md} (structural reasons "
                "are never cleared, Sol r1 Class A #3)", AL(sink, good_al), AL(shp, good_al), "FAIL", "shape", tol=TA, only=r"ALIAS1",
                mode=md, tag="alias1-guard")
        mem("control: [exclusion enabled] ALIAS1 cancellation 3.628 -> 4.443 (0.225 rel) is excluded in prod when both guards hold",
            AL(sink, good_al), AL(sinkc, good_al), "PASS", tol=TA, only=r"ALIAS1",
            want=lambda x: any(r.get("alias1_exclusion", {}).get("excluded") for r in x["results"]))
        mem("mutant: [exclusion enabled] the same ALIAS1 difference when a column the GPU slice reads (JDHS) aliases column 1",
            AL(sink, good_al + ["JDHS"]), AL(sinkc, good_al + ["JDHS"]), "FAIL", "alias1-guard", tol=TA, only=r"ALIAS1", tag="alias1-guard")
        mem("mutant: [exclusion enabled] the same ALIAS1 difference when the two runs map different subarrays to column 1", AL(sink, good_al),
            AL(sinkc, good_al[:-1]), "FAIL", "alias1-guard", tol=TA, only=r"ALIAS1", tag="alias1-guard")
        mem("mutant: [exclusion enabled] the same ALIAS1 difference without the alias list", AL(sink, ()),
            AL(sinkc, ()), "FAIL", "alias1-guard", tol=TA, only=r"ALIAS1", tag="alias1-guard")
        nanc = sinkc.copy(); nanc[1] = np.float32("nan")
        mem("mutant: [exclusion enabled] a non-finite ALIAS1 value fails even under the exclusion", AL(sink, good_al), AL(nanc, good_al),
            "FAIL", "nonfinite", tol=TA, only=r"ALIAS1", tag="alias1-guard")
        mem("mutant: [exclusion enabled] strict mode never excludes ALIAS1", AL(sink, good_al), AL(sinkc, good_al), "FAIL", "differs",
            tol=TA, only=r"ALIAS1", mode="strict", tag="alias1-guard")
    finally:
        _core.ALIAS1_EXCLUSION_ENABLED = False
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        os.makedirs(os.path.join(td, "src", "point"))
        with open(os.path.join(td, "src", "point", "tcase.cpp"), "w") as fh:
            fh.write('const char* const kFixedCols[] = {"JDP1", "JDP2", "JHS"};\n'
                     '{"COMPDA.JPBOT", true, false, "COMPDA[k,ALIAS1]", EpochKind::kSameVisit, 1, true},\n')
        bad = fixture_guard(good_al, good_al, root=td)
        fact("control (mutant source tree): a declaration READING the ALIAS1 group fails the static guard",
             not bad["ok"] and any("ALIAS1" in e for e in bad["errors"]), str(bad["errors"]))
