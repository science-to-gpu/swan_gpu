"""swgcmp self-test (hermetic: synthetic savepoint files and tables, no oracle run needed).

Identical inputs must PASS; every mutant must FAIL *for the stated reason*:
  one flipped bit in AC2 (exact policy: least significant bit; tolerance policy: an exponent bit),
  a missing field, an extra field, NaN (in the candidate, and at the same place in both), transposed
  sigma/theta (shape change, and same-shape permutation), an empty comparison, a direction off by more
  than the circular tolerance.  Controls: a perturbation inside the tolerance PASSES with the tolerance file
  and FAILS without; a 359.9 -> 0.1 degree wrap PASSES as circular and FAILS as a plain real.
Negative tests from the critic review of 2026-12-05 (each was a false PASS before the fix):
  MATLAB block output with exception fills: a wrong direction at a valid cell; the fill sentinel replaced by Inf;
  the same genuine NaN in both files; fills without a registered mask; a number where the oracle has a fill
  (also under --only, which used to drop the mask); fills that differ from the registered mask; an extra fill;
  an all-zero reference against a huge candidate; a `skip` entry over a NaN field; a missing energy-mask field.
"""
import json
import os
import shutil
import struct
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from swgio.swgsp import HDR                      # noqa: E402
from .api import compare_paths                   # noqa: E402
from .core import FILL_SENTINEL, Tolerances, fill_digest   # noqa: E402

MDC, MSC, NP, NCOL = 6, 5, 7, 4


def T2(rows, source="selftest tolerances", **top):
    """A swg-tolerance-2 table of the self-test."""
    return Tolerances(dict({"schema": "swg-tolerance-2", "status": "selftest", "observables": rows}, **top), source=source)


SPEC = {"match": r"AC2", "class": "spectrum", "rel": 1e-4, "calm_frac": 1e-6, "abs_calm_frac": 1e-7, "m0_mask_frac": 1e-3, "m0_rel": 1e-4,
        "m0_calm_abs_frac": 1e-7, "action_rel": 1e-4, "dir_deg": 0.01, "point_energy_l1_rel_max": 1e-4}
HSIG = {"match": r"\.Hsig$", "class": "real", "rel": 1e-3, "calm_frac": 1e-6, "abs_calm_frac": 1e-6}
TOL = T2([SPEC, {"match": r"COMPDA", "class": "real", "rel": 1e-5, "calm_frac": 1e-6, "abs_calm_frac": 1e-7},
          {"match": r"\.Dir$", "class": "circular", "period": 360.0, "abs": 1.0}, HSIG])


def write_swgsp(path, recs):
    """recs: list of (name, array-or-str, key dict, cls)."""
    with open(path, "wb") as f:
        seq = 0
        for name, a, key, cls in [("file.header", np.array([1, 4, 4, 4], "<i4"), {}, 0)] + recs:
            seq += 1
            h = np.zeros(1, HDR)[0]
            if isinstance(a, str):
                payload, dt, es, shape = a.encode("latin-1"), 4, 1, (len(a),)
            else:
                a = np.asarray(a)
                dt = 2 if a.dtype.kind == "f" else 1
                es, shape = a.dtype.itemsize, a.shape
                payload = np.asfortranarray(a).tobytes(order="F")
            sh = list(shape) + [1] * (3 - len(shape))
            h["magic"], h["version"], h["name"], h["dtype"], h["elsize"] = b"SWGR", 1, name.encode().ljust(32), dt, es
            h["rank"], h["shape"], h["seq"], h["nbytes"] = len(shape), sh, seq, len(payload)
            k = [key.get(x, 0) for x in ("isolve", "it", "iter", "sweep", "ix", "iy", "rank")] + [cls]
            k[0] = k[0] or 1
            h["key"] = k
            f.write(h.tobytes()); f.write(payload)


def base(mdc=MDC, msc=MSC):
    rng = np.random.default_rng(20261205)
    sig = (0.3 * 1.1 ** np.arange(msc)).astype("<f4")
    th = (np.arange(mdc) * 2 * np.pi / mdc).astype("<f4")
    spcdir = np.zeros((mdc, 6), "<f4"); spcdir[:, 0] = th
    ac2 = (rng.random((mdc, msc, NP)) + 0.05).astype("<f4") * np.exp(-np.arange(mdc))[:, None, None].astype("<f4")
    compda = (rng.random((NP, NCOL)) + 0.5).astype("<f4")
    visit = np.stack([np.arange(1, NP + 1), np.ones(NP, int)]).astype("<i4")
    names = "OPTG,MXC,MYC,MCGRD,MDC,MSC,MCMVAR"
    return [("solve.dims.names", names, {}, 0), ("solve.dims", np.array([1, NP, 1, NP + 1, mdc, msc, NCOL], "<i4"), {}, 0),
            ("solve.compda.names", "JDP2,JHS,JQB,JUSTAR", {}, 0), ("solve.compda.cols", np.array([1, 2, 3, 4], "<i4"), {}, 0),
            ("iter.opt.names", "IWIND,ISURF", {}, 0), ("solve.SPCSIG", sig, {}, 0), ("solve.SPCDIR", spcdir, {}, 0),
            ("iter.opt", np.array([3, 1], "<i4"), {"iter": 1}, 5), ("visit", visit, {"iter": 1, "sweep": 1}, 3),
            ("iter.AC2", ac2, {"iter": 1}, 1), ("iter.COMPDA", compda, {"iter": 1}, 1)]


def mutate(recs, name, fn):
    return [(n, fn(a) if n == name else a, k, c) for n, a, k, c in recs]


def flip(a, idx, bit):
    b = np.array(a, copy=True)
    v = b.view("<u4")
    v[idx] ^= np.uint32(1 << bit)
    return b


def table(path, hs, dr):
    with open(path, "w") as f:
        f.write("%\n%       Hsig          Dir\n%       [m]           [degr]\n%\n")
        for h, d in zip(hs, dr):
            f.write(f"  {h:12.5f}  {d:12.3f}\n")


def write_mat(path, arrays):
    """Minimal MATLAB level-5 file as SWAN writes block output: single-precision matrices (name, 2-D array)."""
    def el(t, payload):
        return struct.pack("<II", t, len(payload)) + payload + b"\0" * ((8 - len(payload) % 8) % 8)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(b"MATLAB 5.0 MAT-file, swgcmp selftest".ljust(124) + struct.pack("<H", 0x0100) + b"IM")
        for name, a in arrays:
            a = np.asarray(a, "<f4")
            body = (el(6, struct.pack("<II", 7, 0)) + el(5, np.array(a.shape, "<i4").tobytes()) + el(1, name.encode())
                    + el(7, np.asfortranarray(a).tobytes(order="F")))
            f.write(struct.pack("<II", 14, len(body)) + body)


def with_bits(a, where, bits):
    """Copy of the float32 array with exact bit patterns written at the index tuples (no float conversion)."""
    b = np.array(a, "<f4", copy=True)
    v = b.view("<u4")
    for idx in where:
        v[idx] = np.uint32(bits)
    return b


TOLM = T2([{"match": r"\.Dir$", "class": "circular", "period": 360.0, "abs": 1.0}, HSIG], "selftest tolerances (block output)")
TOLMASK = T2([{"match": r"\.Dir$", "class": "circular", "period": 360.0, "abs": 1.0, "mask_sub": [r"\.Dir$", ".Hsig"], "mask_min": 0.5},
              HSIG], "selftest tolerances (energy mask)")
TOLNOMASK = T2([{"match": r"\.Dir$", "class": "circular", "period": 360.0, "abs": 1.0, "mask_sub": [r"\.Dir$", ".NoSuchField"],
                 "mask_min": 0.5}], "selftest tolerances (missing mask field)")


def run(out=None):
    d = tempfile.mkdtemp(prefix="swgcmp_selftest_")
    checks = []
    from . import deck as deck_mod
    from .selftest2 import bind_dir, registry
    reg = registry(d)                               # synthetic suite cases: a deck binds a file to a case only through run.json

    def check(name, ref, cand, expect, reason=None, tol=None, only=None, loc=None, fills=None):
        doc = compare_paths(ref, cand, tol if tol is not None else Tolerances(), only, fills=fills if fills is not None else {})
        ok = doc["verdict"] == expect
        why = "; ".join(doc["fail_reasons"])
        if ok and reason:
            ok = reason in why
        if ok and loc:
            w = [r for r in doc["results"] if r["field"].startswith("iter.AC2")][0]
            ok = w["max_abs"]["loc"] == loc
        checks.append({"check": name, "expected": expect, "got": doc["verdict"], "expected_reason": reason,
                       "fail_reasons": doc["fail_reasons"][:4], "ok": bool(ok)})

    try:
        P = lambda n: os.path.join(d, n)
        b = base()
        write_swgsp(P("ref.swgsp"), b)
        write_swgsp(P("same.swgsp"), base())
        check("identical, exact", P("ref.swgsp"), P("same.swgsp"), "PASS")
        check("identical, tolerance file", P("ref.swgsp"), P("same.swgsp"), "PASS", tol=TOL)
        idx = (2, 3, 4)                                               # id=3, is=4, point=5
        write_swgsp(P("lsb.swgsp"), mutate(b, "iter.AC2", lambda a: flip(a, idx, 0)))
        check("mutant: one flipped bit in AC2 (LSB), exact", P("ref.swgsp"), P("lsb.swgsp"), "FAIL", "iter.AC2[iter=1]: differs",
              loc={"id": 3, "is": 4, "point": 5})
        check("control: LSB flip is inside the tolerance", P("ref.swgsp"), P("lsb.swgsp"), "PASS", tol=TOL)
        write_swgsp(P("exp.swgsp"), mutate(b, "iter.AC2", lambda a: flip(a, idx, 24)))
        check("mutant: one flipped bit in AC2 (exponent), tolerance file", P("ref.swgsp"), P("exp.swgsp"), "FAIL", "rel", tol=TOL)
        write_swgsp(P("missing.swgsp"), [r for r in b if r[0] != "iter.COMPDA"])
        check("mutant: missing field", P("ref.swgsp"), P("missing.swgsp"), "FAIL", "missing in candidate")
        check("mutant: missing field, tolerance file", P("ref.swgsp"), P("missing.swgsp"), "FAIL", "missing in candidate", tol=TOL)
        write_swgsp(P("extra.swgsp"), b + [("iter.EXTRA", np.ones(3, "<f4"), {"iter": 1}, 1)])
        check("mutant: extra field", P("ref.swgsp"), P("extra.swgsp"), "FAIL", "extra in candidate")

        def nan(a):
            x = np.array(a, copy=True); x[idx] = np.nan
            return x
        write_swgsp(P("nan.swgsp"), mutate(b, "iter.AC2", nan))
        check("mutant: NaN in candidate AC2", P("ref.swgsp"), P("nan.swgsp"), "FAIL", "nonfinite")
        check("mutant: NaN in candidate AC2, tolerance file", P("ref.swgsp"), P("nan.swgsp"), "FAIL", "nonfinite", tol=TOL)
        check("mutant: the same NaN in reference and candidate", P("nan.swgsp"), P("nan.swgsp"), "FAIL", "nonfinite")
        check("mutant: the same NaN in both, tolerance file", P("nan.swgsp"), P("nan.swgsp"), "FAIL", "nonfinite", tol=TOL)
        inf = mutate(b, "iter.COMPDA", lambda a: np.where(np.arange(a.size).reshape(a.shape) == 5, np.inf, a).astype("<f4"))
        write_swgsp(P("inf.swgsp"), inf)
        check("mutant: Inf in candidate COMPDA", P("ref.swgsp"), P("inf.swgsp"), "FAIL", "nonfinite", tol=TOL)
        write_swgsp(P("transp.swgsp"), mutate(b, "iter.AC2", lambda a: np.ascontiguousarray(np.transpose(a, (1, 0, 2)))))
        check("mutant: transposed sigma/theta (shape changes)", P("ref.swgsp"), P("transp.swgsp"), "FAIL", "shape")
        check("mutant: transposed sigma/theta (shape changes), tolerance file", P("ref.swgsp"), P("transp.swgsp"), "FAIL", "shape", tol=TOL)
        sq = base(5, 5)
        write_swgsp(P("sq.swgsp"), sq)
        write_swgsp(P("sqt.swgsp"), mutate(sq, "iter.AC2", lambda a: np.ascontiguousarray(np.transpose(a, (1, 0, 2)))))
        check("mutant: transposed sigma/theta (square, same shape), exact", P("sq.swgsp"), P("sqt.swgsp"), "FAIL", "differs")
        check("mutant: transposed sigma/theta (square, same shape), tolerance file", P("sq.swgsp"), P("sqt.swgsp"), "FAIL", "rel", tol=TOL)
        check("mutant: empty comparison", P("ref.swgsp"), P("same.swgsp"), "FAIL", "empty comparison", only="^no-such-field$")
        small = mutate(b, "iter.COMPDA", lambda a: (a * np.float32(1 + 2e-6)).astype("<f4"))
        write_swgsp(P("small.swgsp"), small)
        check("control: 2e-6 relative change, tolerance file", P("ref.swgsp"), P("small.swgsp"), "PASS", tol=TOL)
        check("control: 2e-6 relative change, exact", P("ref.swgsp"), P("small.swgsp"), "FAIL", "differs")
        big = mutate(b, "iter.COMPDA", lambda a: (a * np.float32(1 + 1e-3)).astype("<f4"))
        write_swgsp(P("big.swgsp"), big)
        check("mutant: 1e-3 relative change in COMPDA, tolerance file", P("ref.swgsp"), P("big.swgsp"), "FAIL", "rel", tol=TOL)
        zero = mutate(b, "iter.AC2", lambda a: np.where(np.arange(a.shape[2])[None, None, :] == 2, 0, a).astype("<f4"))
        write_swgsp(P("zero.swgsp"), zero)
        check("mutant: one spectrum zeroed, tolerance file", P("ref.swgsp"), P("zero.swgsp"), "FAIL", "m0_rel", tol=TOL)
        hs = np.array([1.0, 2.0, 0.5]); dr = np.array([359.9, 90.0, 180.0])
        table(P("ref.tab"), hs, dr)
        table(P("wrap.tab"), hs, np.array([0.1, 90.0, 180.0]))
        table(P("dir.tab"), hs, np.array([359.9, 95.0, 180.0]))
        os.rename(P("wrap.tab"), P("w/ref.tab")) if os.makedirs(P("w")) else os.rename(P("wrap.tab"), P("w/ref.tab"))
        os.makedirs(P("x")); os.rename(P("dir.tab"), P("x/ref.tab"))
        check("control: 359.9 -> 0.1 degree wrap, circular class", P("ref.tab"), P("w/ref.tab"), "PASS", tol=TOL)
        check("control: the same wrap as plain exact value", P("ref.tab"), P("w/ref.tab"), "FAIL", "differs")
        check("mutant: direction off by 5 degrees, circular class", P("ref.tab"), P("x/ref.tab"), "FAIL", "circular", tol=TOL)

        # ---- MATLAB block output with SWAN's exception fill (critic findings 1 and 2)
        hsig = np.array([[1.0, 2.0, 0.1, 1.5], [0.8, 1.2, 2.5, 0.2], [1.1, 0.9, 3.0, 1.0]], "<f4")
        dirs = np.array([[10.0, 261.16, 350.0, 90.0], [45.0, 180.0, 270.0, 5.0], [300.0, 120.0, 60.0, 200.0]], "<f4")
        FILL, ALT = [(0, 0), (2, 3)], [(0, 1), (2, 3)]
        fill = lambda a, where=FILL: with_bits(a, where, FILL_SENTINEL)
        mat = lambda sub, h, dr: (write_mat(P(sub + "/t.mat"), [("Hsig", h), ("Dir", dr)]), bind_dir(P(sub)), P(sub + "/t.mat"))[2]
        mk = np.zeros(hsig.shape, bool)
        for i in FILL:
            mk[i] = True
        REG = {"t.mat." + q: {"n_fill": int(mk.sum()), "sha256": fill_digest(mk)} for q in ("Hsig", "Dir")}
        ref = mat("m0", fill(hsig), fill(dirs))
        same = mat("m1", fill(hsig), fill(dirs))
        check("control: block output with registered exception fills, exact", ref, same, "PASS", fills=REG)
        check("control: block output with registered exception fills, tolerance file", ref, same, "PASS", tol=TOLM, fills=REG)
        wrong = np.array(dirs, copy=True); wrong[0, 1] += 90.0
        check("mutant: direction 90 degrees off at a valid cell of block output with fills", ref, mat("m2", fill(hsig), fill(wrong)),
              "FAIL", "t.mat.Dir: circular", tol=TOLM, fills=REG)
        check("mutant: fill sentinel replaced by Inf at the same position", ref,
              mat("m3", with_bits(fill(hsig), [FILL[0]], 0x7F800000), fill(dirs)), "FAIL", "t.mat.Hsig: fill-mask", tol=TOLM, only=r"\.Hsig$", fills=REG)
        qnan = lambda a: with_bits(fill(a), [(1, 1)], 0x7FC00000)
        check("mutant: the same genuine (quiet) NaN in reference and candidate block output", mat("m4", qnan(hsig), fill(dirs)),
              mat("m5", qnan(hsig), fill(dirs)), "FAIL", "t.mat.Hsig: nonfinite", tol=TOLM, fills=REG)
        check("mutant: exception fills without a registered mask", ref, same, "FAIL", "fill-not-registered", tol=TOLM)
        number = with_bits(fill(hsig), [], 0); number[FILL[0]] = 1.0
        check("mutant: a number where the oracle has a fill, --only on the value field", ref, mat("m6", number, fill(dirs)),
              "FAIL", "t.mat.Hsig: fill-mask", tol=TOLM, only=r"\.Hsig$", fills=REG)
        check("mutant: both files fill positions that are not the registered mask", mat("m7", fill(hsig, ALT), fill(dirs, ALT)),
              mat("m8", fill(hsig, ALT), fill(dirs, ALT)), "FAIL", "fill-differs-from-registered-mask", tol=TOLM, fills=REG)
        check("mutant: an additional fill in the candidate", ref, mat("m9", fill(hsig, FILL + [(1, 2)]), fill(dirs)),
              "FAIL", "t.mat.Hsig: fill-mask", tol=TOLM, only=r"\.Hsig$", fills=REG)
        calm = np.array(dirs, copy=True); calm[0, 2] += 5.0                 # Hsig = 0.1 there: below the energy mask
        check("control: direction off by 5 degrees below the energy mask", ref, mat("m10", fill(hsig), fill(calm)),
              "PASS", tol=TOLMASK, only=r"\.Dir$", fills=REG)
        loud = np.array(dirs, copy=True); loud[1, 2] += 5.0                 # Hsig = 2.5 there
        check("mutant: direction off by 5 degrees above the energy mask", ref, mat("m11", fill(hsig), fill(loud)),
              "FAIL", "t.mat.Dir: circular", tol=TOLMASK, only=r"\.Dir$", fills=REG)
        check("mutant: the energy-mask field of a circular quantity is missing", ref, same, "FAIL", "mask-field-missing",
              tol=TOLNOMASK, only=r"\.Dir$", fills=REG)

        # ---- critic finding 3: all-zero reference, and `skip`
        os.makedirs(P("z0")); os.makedirs(P("z1")); os.makedirs(P("z2"))
        table(P("z0/ref.tab"), np.zeros(2), np.array([10.0, 20.0]))
        table(P("z1/ref.tab"), np.array([1e9, -1e9]), np.array([10.0, 20.0]))
        table(P("z2/ref.tab"), np.zeros(2), np.array([10.0, 20.0]))
        check("mutant: all-zero reference against +-1e9, class real", P("z0/ref.tab"), P("z1/ref.tab"), "FAIL", "ref.tab.Hsig: zero-peak", tol=TOL)
        check("control: all-zero reference and candidate, class real", P("z0/ref.tab"), P("z2/ref.tab"), "PASS", tol=TOL)
        nanc = mutate(b, "iter.COMPDA", lambda a: np.where(np.arange(a.size).reshape(a.shape) == 5, np.nan, a).astype("<f4"))
        write_swgsp(P("nanc.swgsp"), nanc)
        with open(P("skip.json"), "w") as f:
            json.dump({"schema": "swg-tolerance-2", "status": "selftest", "observables": [{"match": "COMPDA", "class": "skip"}]}, f)
        check("mutant: a `skip` entry over a field that is NaN in the candidate", P("ref.swgsp"), P("nanc.swgsp"), "FAIL",
              "skip-not-allowed", tol=P("skip.json"))
        from .selftest2 import run_new
        run_new(d, checks, P("ref.swgsp"), P("same.swgsp"))
    finally:
        if reg in deck_mod.CASE_DIRS:
            deck_mod.CASE_DIRS.remove(reg)
        shutil.rmtree(d, ignore_errors=True)        # the temporary directory created above by mkdtemp
    verdict = "PASS" if checks and all(c["ok"] for c in checks) else "FAIL"
    named = {}
    for c in checks:
        if c.get("tag"):
            named[c["tag"]] = named.get(c["tag"], True) and bool(c["ok"]) and c["check"].startswith("mutant")
    from .selftest2 import NAMED
    missing = [t for t in NAMED if t not in named]
    if missing or not all(named.values()):
        verdict = "FAIL"
    doc = {"tool": "swgcmp selftest", "named_mutants": {t: named.get(t, False) for t in NAMED}, "named_mutants_missing": missing,
           "checks": checks, "n_checks": len(checks), "n_ok": sum(c["ok"] for c in checks),
           "mutants_killed": sum(1 for c in checks if c["check"].startswith("mutant") and c["ok"]),
           "mutants": sum(1 for c in checks if c["check"].startswith("mutant")), "verdict": verdict}
    if out:
        with open(out, "w") as f:
            json.dump(doc, f, indent=1, allow_nan=False)
            f.write("\n")
    for c in checks:
        if not c["ok"] or os.environ.get("SWGCMP_SELFTEST_VERBOSE"):
            print(f"  [{'ok' if c['ok'] else 'NOT OK'}] {c['check']}: expected {c['expected']} {c.get('expected_reason')}, got {c['got']} {c['fail_reasons'][:2]}")
    print(f"[swgcmp selftest] {verdict}: {doc['n_ok']}/{doc['n_checks']} checks, {doc['mutants_killed']}/{doc['mutants']} mutants killed; "
          f"named mutants {sum(doc['named_mutants'].values())}/{len(NAMED)}")
    return 0 if verdict == "PASS" else 1
