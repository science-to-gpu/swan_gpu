#!/usr/bin/env python3
"""Negative tests of the fresh-twin qualification reducer and the L0148 Q1 control predicates (CPU only, no oracle run).

  test_fresh_twins.py [--module PATH] [--evidence PATH]

--module    fresh_twins.py to test (default: the sibling file; pass an older revision to watch the tests fail first)
--evidence  roi_qualification_evidence.json to rebuild the per-case work documents from (default: the committed report)

Holdout tests (Block-2 review 2026-12-06, Lane A, Class A #2): the work directory of the ROI step is rebuilt from the
report; the complete 2 decks x 2 twins holdout set must qualify exactly as the report says, and EVERY incompletion
(a deleted holdout pair, empty fields, a missing stratum key, a missing mutant family entry, a missing mutant document)
must leave every quantity unqualified and make `merge` refuse to write a report.
Q1 tests (manager DECISION L0148): the strict one-ulp control and the option-scoping control accept only the exact
pre-registered verdicts and reasons; a FAIL for any other reason (e.g. `bounds`) is NOT a kill.
"""
import argparse
import copy
import importlib.util
import json
import math
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
FAILS = []


def _strict_float(tok):
    v = float(tok)
    if not math.isfinite(v):
        raise ValueError(f"non-finite number {tok!r}")
    return v


def _strict_const(tok):
    raise ValueError(f"non-finite constant {tok!r}")


def _strict_pairs(pairs):
    out = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f"duplicate member name {k!r}")
        out[k] = v
    return out


def load_strict(path):
    """Strict JSON (self-contained: this harness also runs against old checkouts): no NaN / Infinity token, no number that
    overflows float64, no duplicate member name at any depth (FINDINGS E21 (a))."""
    with open(path, "rb") as f:
        return json.loads(f.read().decode("utf-8"), parse_float=_strict_float, parse_constant=_strict_const,
                          object_pairs_hook=_strict_pairs)


def check(name, cond, detail=""):
    print(f"  {'ok  ' if cond else 'FAIL'} {name}" + (f"  ({detail})" if detail and not cond else ""))
    if not cond:
        FAILS.append(name)


def load_module(path):
    spec = importlib.util.spec_from_file_location("fresh_twins_under_test", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def rebuild_work(rep, work, ft):
    """Per-case documents of the ROI step (roi_rows.json, roi/, roitest/, mutants/) from a merged report."""
    for d in ("roi", "roitest", "mutants", "tables_registered"):
        os.makedirs(os.path.join(work, d), exist_ok=True)
    json.dump(rep["proposed_rows"], open(os.path.join(work, "roi_rows.json"), "w"), allow_nan=False)
    open(os.path.join(work, "tables_registered", "outputs.proposed.json"), "w").write("{}\n")
    roi = {}
    for q, pairs in rep["strata"].items():
        for pair, s in pairs.items():
            c, tw = pair.split("/")
            role = "roi_holdout" if c in ft.ROI_HOLD else ("roi_calibration" if c in ft.ROI_CAL else "other")
            d = roi.setdefault(f"{c}.{tw}", {"case": c, "twin": tw, "role": role, "binary": {}, "off_grid_table": {}})
            if "strata" in s:
                d["binary"][q] = {k: v for k, v in s.items() if k not in ("role", "off_grid_table")}
            if "off_grid_table" in s:
                d["off_grid_table"][q] = s["off_grid_table"]
    for k, d in roi.items():
        json.dump(d, open(os.path.join(work, "roi", k + ".json"), "w"), allow_nan=False)
    for k, d in rep["holdout_test"].items():
        json.dump(d, open(os.path.join(work, "roitest", k + ".json"), "w"), allow_nan=False)
    for k, d in rep["mutants"].items():
        json.dump(d, open(os.path.join(work, "mutants", k + ".json"), "w"), allow_nan=False)


def qualified(rep):
    return {q: bool(v.get("qualified_binary_scope")) for q, v in rep["verdict"].items()}


def any_qualified(rep):
    return any(v.get("qualified_binary_scope") for v in rep["verdict"].values())


def holdout_tests(ft, evidence):
    rep0 = load_strict(evidence)
    want = qualified(rep0)
    print(f"[holdout] committed report qualifies {want}")
    tmp = tempfile.mkdtemp(prefix="ft_test_")
    try:
        def run(label, mutate):
            work = os.path.join(tmp, label)
            rebuild_work(rep0, work, ft)
            mutate(work)
            return ft.roi_report(work), work

        def rm(*p):
            return lambda w: os.remove(os.path.join(w, *p))

        def edit(path, fn):
            def f(w):
                p = os.path.join(w, *path)
                d = load_strict(p)
                fn(d)
                json.dump(d, open(p, "w"), allow_nan=False)
            return f

        rep, _ = run("complete", lambda w: None)
        check("complete holdout set reproduces the committed qualification", qualified(rep) == want, f"{qualified(rep)} vs {want}")
        check("complete holdout set qualifies Qb, Ssurf and Ubot (sanity of the rebuild)", want.get("Qb") and want.get("Ssurf") and want.get("Ubot"),
              str(want))
        check("complete evidence has no completeness error", not (rep.get("completeness") or {}).get("errors"),
              str((rep.get("completeness") or {}).get("errors")))

        cases = [
            ("holdout pair m1b_roi_surfspot_b.fma deleted (reviewer witness, 3/4 qualified on 5074e57)",
             rm("roitest", "m1b_roi_surfspot_b.fma.json")),
            ("holdout pair m1b_roi_surfspot_a.o0 deleted", rm("roitest", "m1b_roi_surfspot_a.o0.json")),
            ("holdout pair surfspot_b.fma: empty committed-view fields",
             edit(("roitest", "m1b_roi_surfspot_b.fma.json"), lambda d: (d["committed"].update(fields={}), d.update(fields={})))),
            ("holdout pair surfspot_b.fma: Ubot field dropped",
             edit(("roitest", "m1b_roi_surfspot_b.fma.json"),
                  lambda d: [d[k]["fields"].pop(f) for k in ("committed",) for f in list(d[k]["fields"]) if f.endswith(".mat.Ubot")])),
            ("holdout pair surfspot_a.o0: Ssurf field dropped",
             edit(("roitest", "m1b_roi_surfspot_a.o0.json"),
                  lambda d: [d["committed"]["fields"].pop(f) for f in list(d["committed"]["fields"]) if f.endswith(".mat.Ssurf")])),
            ("committed Ssurf row is not the one the rule derives (lane m1b-swgcmp-followup)",
             edit(("roi_rows.json",), lambda d: d["Ssurf"].update(committed_rows_reproduced=False))),
            ("signed-DISSURF clamp witness dropped on a holdout deck (m1b_roi_surfspot_a)",
             edit(("mutants", "m1b_roi_surfspot_a.json"), lambda d: d["mutants"].pop("ssurf_clamped_at_zero"))),
            ("signed-DISSURF sign-flip witness dropped (m1b_surf)",
             edit(("mutants", "m1b_surf.json"), lambda d: d["mutants"].pop("ssurf_sign_flipped"))),
            ("finite-energy Dspr witness dropped (m1b_wind_cap)",
             edit(("mutants", "m1b_wind_cap.json"), lambda d: d["mutants"].pop("dspr_energetic_0.2deg"))),
            ("holdout pair relabelled (role other)",
             edit(("roitest", "m1b_roi_surfspot_b.fma.json"), lambda d: d.update(role="other"))),
            ("holdout ROI strata document deleted", rm("roi", "m1b_roi_surfspot_a.fma.json")),
            ("holdout stratum key qb_active dropped (Qb, surfspot_a.o0)",
             edit(("roi", "m1b_roi_surfspot_a.o0.json"), lambda d: d["binary"]["Qb"]["strata"].pop("qb_active"))),
            ("holdout stratum key shoreline dropped (Ubot, surfspot_b.fma)",
             edit(("roi", "m1b_roi_surfspot_b.fma.json"), lambda d: d["binary"]["Ubot"]["strata"].pop("shoreline"))),
            ("mutant entry ubot_urms dropped (m1b_surf)", edit(("mutants", "m1b_surf.json"), lambda d: d["mutants"].pop("ubot_urms"))),
            ("mutant entry qb_wrong_value dropped (m1b_roi_surfspot_a)",
             edit(("mutants", "m1b_roi_surfspot_a.json"), lambda d: d["mutants"].pop("qb_wrong_value"))),
            ("mutant document of m1b_wind_cap deleted", rm("mutants", "m1b_wind_cap.json")),
            ("Q1 L0148 strict control dropped (m1b_surf)",
             edit(("mutants", "m1b_surf.json"), lambda d: d["q1_exclusion"].pop("c_strict_one_ulp_killed_on_isurf1", None))),
            ("Q1 L0148 scoping control dropped (m1b_sbot)",
             edit(("mutants", "m1b_sbot.json"), lambda d: d["q1_exclusion"].pop("b_masked_on_isurf0", None))),
        ]
        for label, mut in cases:
            rep, work = run(label.split(" (")[0].replace(" ", "_").replace("/", "_")[:60], mut)
            errs = (rep.get("completeness") or {}).get("errors")
            check(f"{label}: no quantity qualified", not any_qualified(rep), str(qualified(rep)))
            check(f"{label}: completeness error listed", bool(errs), "no completeness block / no error")
            out = os.path.join(work, "out")
            rc = None
            try:
                rc = ft.main(["merge", "--work", work, "--out", out])
            except Exception as e:                                       # noqa: BLE001  a crash is not a refusal
                rc = f"exception {type(e).__name__}"
            check(f"{label}: merge refuses (rc 1, nothing written)", rc == 1 and not (os.path.isdir(out) and os.listdir(out)), f"rc={rc}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def q1_tests(ft):
    print("[q1] L0148 predicates")
    need = ("q1_strict_one_ulp_ok", "q1_scope_isurf1_ok", "q1_scope_isurf0_ok")
    missing = [n for n in need if not hasattr(ft, n)]
    check("L0148 Q1 predicates exist", not missing, f"missing {missing}")
    if missing:
        return
    P = lambda: {"verdict": "PASS", "reasons": [], "class": "real"}
    F = lambda *r, cls="real": {"verdict": "FAIL", "reasons": list(r), "class": cls}
    # (a) strict one-ulp on ISURF = 1: only FAIL, class exact, reasons == [differs]
    s = ft.q1_strict_one_ulp_ok
    check("(a) strict FAIL exact [differs] accepted", s(P(), F("differs", cls="exact"), {}))
    check("(a) prod one-ulp PASS (the reviewer's surviving mutant) rejected", not s(P(), P(), {}))
    check("(a) FAIL for `bounds` rejected", not s(P(), F("bounds", cls="exact"), {}))
    check("(a) FAIL [differs, bounds] rejected", not s(P(), F("differs", "bounds", cls="exact"), {}))
    check("(a) FAIL [rel] class real (prod row, not strict) rejected", not s(P(), F("rel"), {}))
    check("(a) control not PASS rejected", not s(F("bounds", cls="exact"), F("differs", cls="exact"), {}))
    check("(a) Q1-masked candidate rejected", not s(P(), F("differs", cls="exact"), {"Q1": 1}))
    check("(a) missing verdict rejected", not s(P(), None, {}))
    # (b) option scoping, ISURF = 1: above-budget bump FAILs with rel / bounded only, never bounds, nothing Q1-masked
    i1 = ft.q1_scope_isurf1_ok
    check("(b1) FAIL [rel] accepted", i1(P(), F("rel"), {}))
    check("(b1) FAIL [bounded] accepted", i1(P(), F("bounded", cls="bounded"), {}))
    check("(b1) FAIL [bounds] rejected (old code accepted any FAIL)", not i1(P(), F("bounds"), {}))
    check("(b1) FAIL [rel, bounds] rejected", not i1(P(), F("rel", "bounds"), {}))
    check("(b1) FAIL [differs] rejected", not i1(P(), F("differs", cls="exact"), {}))
    check("(b1) FAIL [] rejected", not i1(P(), F(), {}))
    check("(b1) PASS rejected", not i1(P(), P(), {}))
    check("(b1) Q1-masked points rejected", not i1(P(), F("rel"), {"Q1": 3}))
    check("(b1) control FAIL rejected", not i1(F("rel"), F("rel"), {}))
    # (b) option scoping, ISURF = 0: the same bump PASSes because every JQB point is Q1-masked (and only because of it)
    i0 = ft.q1_scope_isurf0_ok
    check("(b0) all points masked + PASS accepted", i0(1272, 1272, P(), P(), {"Q1": 1272}))
    check("(b0) partially masked rejected", not i0(1271, 1272, P(), P(), {"Q1": 1271}))
    check("(b0) masked count not reported as Q1 rejected", not i0(1272, 1272, P(), P(), {}))
    check("(b0) Q1 count != points rejected", not i0(1272, 1272, P(), P(), {"Q1": 5}))
    check("(b0) FAIL rejected", not i0(1272, 1272, P(), F("rel"), {"Q1": 1272}))
    check("(b0) zero points rejected", not i0(0, 0, P(), P(), {"Q1": 0}))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--module", default=os.path.join(HERE, "fresh_twins.py"))
    ap.add_argument("--evidence", default=os.path.join(HERE, "roi_qualification_evidence.json"))
    a = ap.parse_args()
    ft = load_module(os.path.abspath(a.module))
    print(f"[test] module {a.module}; evidence {a.evidence}")
    q1_tests(ft)
    holdout_tests(ft, a.evidence)
    print(f"[test] {'PASS' if not FAILS else 'FAIL'}: {len(FAILS)} failed check(s)")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
