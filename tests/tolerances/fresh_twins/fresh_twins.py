#!/usr/bin/env python3
"""Fresh untouched serial-twin evidence for F1 ratification (lanes m1b-roi-ratify, m1b-swgcmp-followup; CPU only, no
GPU command).

Pre-registration: tests/tolerances/fresh_twins/preregistration.json (f8bb439, amendment_L0148, amendment_swgcmp_followup).
Every judgement below is made by the judge swgcmp-2.0 (tools/swgcmp) under the COMMITTED tables, which since lane
m1b-swgcmp-followup register the fresh decks and carry the bounded QB / DISSURF / UBOT rows and the JDHS floor.  This tool
(a) re-derives the serial-only registrations (fixture entry by the `twin census` rule, exception masks by
oracle/tools/mkexcmask.py) into scratch copies and checks that they reproduce the committed ones, (b) re-derives the ROI
rows by the f8bb439 rule and checks the committed numbers, (c) measures envelopes, operands and negative witnesses, and
(d) merges per-case documents into the three committed reports.

  fresh_twins.py register  --runs R --case C --work W     serial-only registration of a fresh deck (+ parity checks)
  fresh_twins.py tables    --work W                       scratch tables: committed + fixtures of the fresh decks
  fresh_twins.py replay    --runs R --case C --twin T --work W     twin.replay_case in the committed and registered view
  fresh_twins.py roi       --runs R --case C --twin T --work W     ROI strata of QB / DISSURF / UBOT (binary + table)
  fresh_twins.py derive    --work W                       proposed ROI rows from the roi_calibration decks (prereg rule)
  fresh_twins.py roitest   --runs R --case C --twin T --work W     actual judge under the proposed ROI rows
  fresh_twins.py mutants   --runs R --case C --work W     ROI negative witnesses + Q1 exclusion on the serial outputs
  fresh_twins.py jdhs      --runs R --case C --twin T --work W [--lockstep-only]   JDHS operand / stopping trace
  fresh_twins.py merge     --work W --out DIR [--compare DIR]      the three reports (+ reproduction check)

W/<step>/<case>[.<twin>].json are the per-case documents; R/<case>-<variant> are run directories of scripts/run_case.sh.
"""
import argparse
import copy
import hashlib
import json
import math
import os
import re
import sys
import time
from collections import OrderedDict

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "tools"))
sys.path.insert(0, os.path.join(ROOT, "oracle", "tools"))
import numpy as np                                                   # noqa: E402
from swgcmp import api, core                                         # noqa: E402
from swgcmp.core import Field, F32                                   # noqa: E402
from swgcmp.deck import case_deck                                    # noqa: E402
from swgcmp.loaders import load                                      # noqa: E402
from swgcmp.twin import (TABLES, census_case, comparator_identity, merge_errors, outputs_equal, pin_exe,  # noqa: E402
                         replay_case, runinfo, VOLATILE)
from swgcmp.mktables import fixtures as mk_fixtures                 # noqa: E402
from swgcmp.twin import dump                                         # noqa: E402
from swgcmp.strictjson import load_strict, loads_strict, finite_json, num   # noqa: E402

PREREG = os.path.join(HERE, "preregistration.json")
TDIR = os.path.join(ROOT, "tests", "tolerances")
P = load_strict(PREREG)
FRESH = P["decks"]["fresh"]
ROI_CAL = P["decks"]["roi_calibration"]
ROI_HOLD = P["decks"]["roi_holdout"]
TWINS = ("o0", "fma")
TWIN_I = {"o0": "o0i", "fma": "fmai"}
ROI_Q = OrderedDict([("Qb", 8), ("Ssurf", 55), ("Ubot", 6)])
RHOG = 1025.0 * 9.81
CALM_FRAC = 0.01
# completeness of the ROI evidence (Block-2 review 2026-12-06, Lane A, Class A #2): nothing is qualified and no report
# is written unless every one of these is present
ROI_HOLD_PAIRS = tuple(f"{c}.{tw}" for c in ROI_HOLD for tw in TWINS)           # exactly 2 decks x 2 twins
ROI_STRATA_REQUIRED = ("all_valid", "shoreline", "qb_none", "qb_incipient", "qb_active", "qb_saturated")
MUTANTS_BY_Q = OrderedDict([("Qb", ("qb_displaced", "qb_wrong_value")),
                            ("Ssurf", ("ssurf_divided_by_rhog", "ssurf_times_rhog", "ssurf_sign_flipped", "ssurf_clamped_at_zero")),
                            ("Ubot", ("ubot_urms",)),
                            # comparator traps closed by lane m1b-swgcmp-followup: finite-energy mutants must still be killed
                            ("Dspr", ("dspr_energetic_0.2deg",)), ("Dir", ("dir_energetic_1deg",))])
MUTANT_FAMILIES = ("qb_displaced", "ssurf_omitted_rhog", "ssurf_sign", "ubot_urms", "q1_exclusion")
TRAP_FAMILIES = ("dspr_energetic", "dir_energetic", "jdhs_delta")
TRAP_Q = ("Dspr", "Dir")
MUT_WANT = {"dir_energetic_1deg": "circular"}                 # every other mutant: `bounded` (the committed row's own reason)
FAMILY_OF = {"qb_displaced": "qb_displaced", "qb_wrong_value": "qb_displaced", "ssurf_divided_by_rhog": "ssurf_omitted_rhog",
             "ssurf_times_rhog": "ssurf_omitted_rhog", "ssurf_sign_flipped": "ssurf_sign", "ssurf_clamped_at_zero": "ssurf_sign",
             "ubot_urms": "ubot_urms", "dspr_energetic_0.2deg": "dspr_energetic", "dir_energetic_1deg": "dir_energetic"}
# Q1 control as amended by manager DECISION L0148 (preregistration.json amendment_L0148; no tolerance changed)
Q1_CHECKS = {False: ("a_no_qb_output_on_isurf0", "b_masked_on_isurf0"),
             True: ("c_strict_one_ulp_killed_on_isurf1", "c_scope_bump_killed_on_isurf1")}
Q1_STRICT_DECK = "m1b_surf"                       # the ISURF = 1 deck named by L0148 (checks run on every ISURF = 1 deck)
Q1_SCOPE_REASONS = {"rel", "bounded"}             # the intended reasons of the above-budget bump; `bounds` is NOT a kill


# ------------------------------------------------------------------------------------------------------------ helpers
def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def wjson(path, doc, indent=1):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(finite_json(doc), f, indent=indent, allow_nan=False)      # strict readers: no bare NaN / Infinity
        f.write("\n")


def r9(o):
    if isinstance(o, (float, np.floating)):
        o = float(o)
        return float(f"{o:.9g}") if math.isfinite(o) else str(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, dict):
        return {k: r9(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [r9(v) for v in o]
    return o


def up125(x):
    """Round up to the next 1, 2, 5 x 10^k (0 stays 0)."""
    if not x > 0:
        return 0.0
    e = math.floor(math.log10(x))
    for m in (1.0, 2.0, 5.0, 10.0):
        v = m * 10.0 ** e
        if v >= x * (1 - 1e-12):
            return float(f"{v:.12g}")
    return float(f"{10.0 ** (e + 1):.12g}")


def ulp32(x):
    x = np.float32(abs(x))
    return float(np.nextafter(x, np.float32(np.inf)) - x)


def wdir(work, *p):
    d = os.path.join(work, *p)
    os.makedirs(d, exist_ok=True)
    return d


def run_dir(runs, case, v):
    return os.path.join(runs, f"{case}-{v}")


def deck_isurf(case):
    d = case_deck(case)
    return None if d is None else bool(d.effective_options()["breaking"])


# --------------------------------------------------------------------------------------------------------- register
def cmd_register(a):
    """Serial-only registration of a fresh deck: census fixture entry + exception masks + parity checks."""
    import mkexcmask
    s, i = run_dir(a.runs, a.case, "serial"), run_dir(a.runs, a.case, "inst")
    rs = load_strict(os.path.join(s, "run.json"))
    cj = load_strict(os.path.join(ROOT, "tests", "cases", a.case, "case.json"))
    want = cj["reference"]["outputs"]
    got = {f: v["sha256"] for f, v in rs["outputs"].items()}
    nonvol = lambda d: {f: h for f, h in d.items() if f not in VOLATILE}
    checks = {"serial_exe_is_pin": rs["exe_sha256"] == pin_exe(),
              "serial_status_ok": rs["status"] == "ok",
              "serial_outputs_equal_registered_reference": nonvol(got) == nonvol(want),
              "serial_iterations_equal_registered": rs["iterations"] == cj.get("iterations"),
              "inst_outputs_equal_serial": outputs_equal(s, i)}
    fx = census_case(s, a.case)
    fx["role"] = "fresh-roi-holdout" if a.case in ROI_HOLD else "fresh-untouched"
    entry = mk_fixtures({"fixtures": {a.case: fx}})[a.case]
    # an intentionally all-calm fixture (reference-only: every valid Hsig of the pinned serial run is 0) is registered
    # as such, so that the circular rows check its exact mask instead of demanding compared points
    entry["all_calm"] = bool(fx["Hsig_ref_max"] is not None and fx["Hsig_ref_max"] == 0.0)
    exc = mkexcmask.registry(a.case, s)
    # the committed registration (lane m1b-swgcmp-followup) must be what this serial run derives
    frozen = load_strict(os.path.join(TDIR, "fixtures.frozen.json"))["fixtures"].get(a.case)
    tabfx = {fn: load_strict(os.path.join(TDIR, fn)).get("fixtures", {}).get(a.case) for _, fn in TABLES}
    cm = os.path.join(TDIR, "exception_masks", a.case + ".json")
    checks["fixture_census_equals_committed"] = frozen == fx
    checks["table_fixtures_equal_committed"] = all(v == entry for v in tabfx.values())
    checks["exception_masks_equal_committed"] = (os.path.exists(cm) and load_strict(cm) == json.loads(json.dumps(exc))) if exc["fields"] \
        else not os.path.exists(cm)
    doc = {"case": a.case, "checks": checks, "ok": all(checks.values()), "fixture_census": fx, "fixture_entry": entry,
           "exception_masks": exc, "serial": {k: rs[k] for k in ("exe_sha256", "deck_sha256", "iterations", "status")},
           "inst_exe_sha256": load_strict(os.path.join(i, "run.json"))["exe_sha256"]}
    wjson(os.path.join(wdir(a.work, "register"), a.case + ".json"), doc)
    print(f"[register] {a.case}: ok={doc['ok']} {checks} Hsig_ref_max={fx['Hsig_ref_max']} all_calm={entry['all_calm']} "
          f"exception fields={len(exc['fields'])}")
    return 0 if doc["ok"] else 1


# ----------------------------------------------------------------------------------------------------------- tables
def strip_fixtures(doc):
    d = copy.deepcopy(doc)
    d.pop("fixtures", None)
    return d


def cmd_tables(a):
    """Scratch view `registered`: the committed tables with the `fixtures` entry of every fresh deck replaced by the one
    re-derived from this gate's serial run; exception masks of the fresh decks next to them.  Proves that the committed
    registration is reproduced: the scratch tables must be JSON-identical to the committed ones."""
    regs = {}
    for c in FRESH:
        p = os.path.join(a.work, "register", c + ".json")
        if os.path.exists(p):
            regs[c] = load_strict(p)
    out = wdir(a.work, "tables_registered")
    exc = wdir(a.work, "excmasks")
    ident = {}
    for name, fn in TABLES:
        com = load_strict(os.path.join(TDIR, fn))
        new = copy.deepcopy(com)
        missing = [c for c in regs if c not in com.get("fixtures", {})]
        for c, r in regs.items():
            new.setdefault("fixtures", {})[c] = r["fixture_entry"]
        wjson(os.path.join(out, fn), new)
        back = load_strict(os.path.join(out, fn))
        ident[name] = {"committed_sha256": sha(os.path.join(TDIR, fn)), "scratch_sha256": sha(os.path.join(out, fn)),
                       "rows_identical": strip_fixtures(back) == strip_fixtures(com),
                       "committed_fixtures_identical": back.get("fixtures") == com.get("fixtures"),
                       "rederived_fixtures": sorted(regs), "fresh_missing_in_committed": missing,
                       "registration_reproduced": back == com}
        api.load_tolerances(os.path.join(out, fn))                     # must validate as swg-tolerance-2
    for c, r in regs.items():
        if r["exception_masks"]["fields"]:
            wjson(os.path.join(exc, c + ".json"), r["exception_masks"])
    ok = len(regs) == len(FRESH) and all(v["registration_reproduced"] and not v["fresh_missing_in_committed"] for v in ident.values())
    wjson(os.path.join(a.work, "tables_registered.identity.json"), {"ok": ok, "tables": ident})
    print(f"[tables] registered view: {len(regs)} fresh fixtures re-derived; identical to the committed tables: {ok}")
    return 0 if ok else 1


# ----------------------------------------------------------------------------------------------------------- replay
class registered_view:
    """Context: the exception-mask registries of the registered view: the committed m0-oracle registry
    (tests/oracle/exception_masks) + the masks of the fresh decks RE-DERIVED in this gate (W/excmasks) instead of the
    committed tests/tolerances/exception_masks (a case registered twice fails closed in api.load_exception_masks)."""
    def __init__(self, work):
        self.dir = os.path.join(work, "excmasks")

    def __enter__(self):
        self.old = api.EXCEPTION_MASK_DIRS
        api.EXCEPTION_MASK_DIRS = (api.EXCEPTION_MASK_DIR, self.dir)
        return self

    def __exit__(self, *x):
        api.EXCEPTION_MASK_DIRS = self.old


def cmd_replay(a):
    out = {}
    e = replay_case(a.runs, a.case, TDIR, a.twin)
    wjson(os.path.join(wdir(a.work, "replay", "committed"), f"{a.case}.{a.twin}.json"), e)
    out["committed"] = e
    with registered_view(a.work):
        e2 = replay_case(a.runs, a.case, os.path.join(a.work, "tables_registered"), a.twin)
    wjson(os.path.join(wdir(a.work, "replay", "registered"), f"{a.case}.{a.twin}.json"), e2)
    return 0


# -------------------------------------------------------------------------------------------------------------- ROI
def mat_fields(ds, quantity):
    return [k for k, f in ds.items() if f.kind == "real" and f.meta.get("format") == "mat5-f4"
            and f.meta.get("quantity", {}).get("name") == quantity]


def tab_fields(ds, quantity):
    return [k for k, f in ds.items() if f.kind == "real" and str(f.meta.get("format", "")).startswith("table")
            and f.meta.get("quantity", {}).get("name") == quantity]


def arr(f):
    with np.errstate(invalid="ignore"):
        d = np.asarray(f.data()).astype(np.float64)
    fill = np.zeros(d.shape, bool) if f.fill is None else np.asarray(f.fill, bool)
    return d, fill


def shoreline_mask(fill):
    """Valid cells with a 4-neighbour that is an exception fill (rows = iy, columns = ix)."""
    nb = np.zeros(fill.shape, bool)
    nb[1:, :] |= fill[:-1, :]
    nb[:-1, :] |= fill[1:, :]
    nb[:, 1:] |= fill[:, :-1]
    nb[:, :-1] |= fill[:, 1:]
    return nb & ~fill


def strata_masks(ds_ref, valid, shape):
    """Pre-registered strata of the reference (rows iy-1, columns ix-1 of the COMPGRID block)."""
    dep = mat_fields(ds_ref, "Depth")
    m = OrderedDict()
    if dep:
        _, dfill = arr(ds_ref[dep[0]])
        if dfill.shape == shape:
            m["shoreline"] = shoreline_mask(dfill) & valid
    qb = mat_fields(ds_ref, "Qb")
    if qb:
        q, qfill = arr(ds_ref[qb[0]])
        if q.shape == shape:
            v = valid & ~qfill
            m["qb_none"] = v & (q == 0)
            m["qb_incipient"] = v & (q > 0) & (q <= 0.01)
            m["qb_active"] = v & (q > 0.01) & (q < 1)
            m["qb_saturated"] = v & (q == 1)
    m["all_valid"] = valid
    return m


def where(mask, d, ref, cand, rel=None):
    """Stats of one stratum: count, differing, max |d| with location (ix, iy), max relative error."""
    n = int(mask.sum())
    o = {"n": n, "n_differing": int((mask & (d > 0)).sum())}
    if n == 0:
        return o
    dd = np.where(mask, d, -1.0)
    i = np.unravel_index(int(np.argmax(dd)), d.shape)
    o["max_abs"] = {"value": float(d[i]), "ix": int(i[1]) + 1, "iy": int(i[0]) + 1, "ref": float(ref[i]), "cand": float(cand[i])}
    with np.errstate(divide="ignore", invalid="ignore"):
        rr = np.where(mask & (ref != 0), d / np.abs(ref), -1.0)
    if (rr >= 0).any():
        j = np.unravel_index(int(np.argmax(rr)), d.shape)
        o["max_rel"] = {"value": float(rr[j]), "ix": int(j[1]) + 1, "iy": int(j[0]) + 1, "ref": float(ref[j]), "cand": float(cand[j])}
    return o


def roi_field(ds_ref, ds_cand, name):
    fr, fc = ds_ref[name], ds_cand.get(name)
    if fc is None:
        return {"error": "missing in candidate"}
    ref, rfill = arr(fr)
    cand, cfill = arr(fc)
    valid = ~rfill & ~cfill
    with np.errstate(invalid="ignore"):
        d = np.where(valid, np.abs(cand - ref), 0.0)
    nonfinite = int((valid & ~(np.isfinite(ref) & np.isfinite(cand))).sum())
    d = np.where(np.isfinite(d), d, np.inf)
    peak = float(np.max(np.abs(np.where(valid, ref, 0.0)))) if valid.any() else 0.0
    energetic = valid & (np.abs(ref) >= CALM_FRAC * peak) & (peak > 0)
    calm = valid & ~energetic
    o = {"field": name, "unit": fr.meta.get("quantity", {}).get("unit"), "shape": list(ref.shape),
         "n_valid": int(valid.sum()), "n_fill_ref": int(rfill.sum()), "validity_mask_differs": int((rfill != cfill).sum()),
         "nonfinite_valid": nonfinite, "identical": bool(np.array_equal(np.where(valid, ref, 0), np.where(valid, cand, 0)) and (rfill == cfill).all()),
         "ref_peak": peak, "range_ref": [float(np.min(np.where(valid, ref, np.inf))) if valid.any() else None,
                                          float(np.max(np.where(valid, ref, -np.inf))) if valid.any() else None],
         "range_cand": [float(np.min(np.where(valid, cand, np.inf))) if valid.any() else None,
                        float(np.max(np.where(valid, cand, -np.inf))) if valid.any() else None],
         "energetic": where(energetic, d, ref, cand), "calm": where(calm, d, ref, cand), "strata": {}}
    for s, m in strata_masks(ds_ref, valid, ref.shape).items():
        o["strata"][s] = where(m & valid, d, ref, cand)
    return o


def cmd_roi(a):
    rd, _ = load(run_dir(a.runs, a.case, "serial"), a.case)
    cd, _ = load(run_dir(a.runs, a.case, a.twin), a.case)
    doc = {"case": a.case, "twin": a.twin, "role": "roi_holdout" if a.case in ROI_HOLD else ("roi_calibration" if a.case in ROI_CAL else "other"),
           "isurf": deck_isurf(a.case), "binary": {}, "off_grid_table": {}}
    for q in ROI_Q:
        for name in mat_fields(rd, q):
            doc["binary"][q] = roi_field(rd, cd, name)
        for name in tab_fields(rd, q):
            fr, fc = rd[name], cd.get(name)
            ref, _ = arr(fr)
            cand, _ = arr(fc) if fc is not None else (None, None)
            if cand is None:
                doc["off_grid_table"][q] = {"field": name, "error": "missing in candidate"}
                continue
            d = np.abs(cand - ref)
            i = int(np.argmax(d))
            doc["off_grid_table"][q] = {"field": name, "n_points": int(ref.size), "n_differing_as_printed": int((d > 0).sum()),
                                        "max_abs_as_printed": {"value": float(d[i]), "point": i + 1, "ref": float(ref[i]), "cand": float(cand[i])}}
    wjson(os.path.join(wdir(a.work, "roi"), f"{a.case}.{a.twin}.json"), r9(doc))
    print(f"[roi] {a.case} {a.twin}: " + ", ".join(f"{q} max|d|={v.get('strata', {}).get('all_valid', {}).get('max_abs', {}).get('value')}"
                                                for q, v in doc["binary"].items()))
    return 0


def cmd_derive(a):
    """Proposed ROI rows from the roi_calibration decks only (pre-registered rule)."""
    env = {q: {"rel": 0.0, "calm_abs": 0.0, "all_abs": 0.0, "peak": 0.0, "pairs": [], "at": {}} for q in ROI_Q}
    for c in ROI_CAL:
        for tw in TWINS:
            p = os.path.join(a.work, "roi", f"{c}.{tw}.json")
            if not os.path.exists(p):
                print(f"[derive] missing {p}")
                return 1
            d = load_strict(p)
            for q, f in d["binary"].items():
                e = env[q]
                e["pairs"].append(f"{c}/{tw}")
                e["peak"] = max(e["peak"], f["ref_peak"])
                for key, src, sub in (("rel", "energetic", "max_rel"), ("calm_abs", "calm", "max_abs"), ("all_abs", "strata", "max_abs")):
                    s = f[src] if src != "strata" else f["strata"]["all_valid"]
                    if sub in s and num(s[sub]["value"]) > num(e[key]):
                        e[key] = s[sub]["value"]
                        e["at"][key] = dict(s[sub], pair=f"{c}/{tw}")
    com = {r["match"]: r for r in load_strict(os.path.join(TDIR, "outputs.proposed.json"))["observables"]}
    rows = OrderedDict()
    for q, qid in ROI_Q.items():
        e = env[q]
        old = com[f"\\.{q}$"]
        if not e["pairs"]:
            rows[q] = {"status": "no calibration evidence", "row": old}
            continue
        if e["rel"] == 0 and e["calm_abs"] == 0 and e["all_abs"] == 0:
            rows[q] = {"status": "zero envelope: stays exact", "envelope": e, "row": old}
            continue
        rel = up125(4 * e["rel"])
        floor = max(up125(4 * e["calm_abs"]), 4 * ulp32(e["peak"]))
        cap = max(up125(4 * e["all_abs"]), floor)
        row = OrderedDict([("match", old["match"]), ("class", "bounded"), ("quantity", old["quantity"]), ("unit", old["unit"]),
                           ("formats", ["mat5-f4"]), ("rel", rel), ("abs_floor", floor), ("abs_error_max", cap)])
        # the committed row (lane m1b-swgcmp-followup) must carry exactly these numbers and this binary scope
        num_ok = all(k in old and float(old[k]) == float(f"{row[k]:.9g}") for k in ("rel", "abs_floor", "abs_error_max"))
        rows[q] = {"status": "proposed", "envelope": e, "row": row,
                   "committed": {k: old.get(k) for k in ("class", "rel", "abs_floor", "abs_error_max", "formats", "exact_formats", "min", "max",
                                                          "qualification")},
                   # the binary block output the rule qualified is bound to the row (formatted formats follow the general
                   # judged-as-printed policy of the tables, amendment_swgcmp_followup.changes.roi_rows)
                   "committed_rows_reproduced": bool(old.get("class") == "bounded" and num_ok and "mat5-f4" in (old.get("formats") or [])
                                                     and "mat5-f4" not in (old.get("exact_formats") or []))}
    wjson(os.path.join(a.work, "roi_rows.json"), r9(rows))
    rep = {q: v.get("committed_rows_reproduced") for q, v in rows.items()}
    print(f"[derive] rows: " + "; ".join(f"{q}: {v['status']} " + (json.dumps({k: v['row'][k] for k in ('rel', 'abs_floor', 'abs_error_max')})
                                                                    if v["status"] == "proposed" else "") for q, v in rows.items()))
    print(f"[derive] committed rows reproduced: {rep}")
    return 0 if all(rep.values()) else 1


def judge_ds(rd, ri, cd, ci, tol, case, only=None, fills=None, mode="prod"):
    """api.compare_paths after loading (the same bind / admission / compare calls) on in-memory datasets."""
    bound, binding, errors = api.bind(ri, ci, rd, cd, case, tol.needs_case())
    if fills is None:
        fills, _ = api.load_exception_masks(bound)
    deck = case_deck(bound)
    opts = dict(deck.effective_options()) if deck is not None else api.options_from_savepoints(rd)
    blockers = api.admission(tol, bound, ri, ci, rd, opts, None, cd)
    return core.compare(rd, cd, tol, only, fills, case=bound, mode=mode, deck=deck, binding={"errors": errors, "blockers": blockers})


def field_verdicts(doc, pattern):
    out = {}
    for r in doc["results"]:
        if re.search(pattern, r["field"]):
            out[r["field"]] = {"verdict": r["verdict"], "reasons": r.get("reasons", []),
                               "max_over_allowed": (r.get("max_over_allowed") or {}).get("value"),
                               "loc": (r.get("max_over_allowed") or {}).get("loc"), "class": r.get("class")}
    return out


def cmd_roitest(a):
    out = {"case": a.case, "twin": a.twin, "role": "roi_holdout" if a.case in ROI_HOLD else ("roi_calibration" if a.case in ROI_CAL else "other")}
    for key, tdir in (("committed", "tables_registered"),):
        tp = os.path.join(a.work, tdir, "outputs.proposed.json")
        tol = api.load_tolerances(tp)
        with registered_view(a.work):
            rd, ri = load(run_dir(a.runs, a.case, "serial"), a.case)
            cd, ci = load(run_dir(a.runs, a.case, a.twin), a.case)
            doc = judge_ds(rd, ri, cd, ci, tol, a.case, only=r"\.(Qb|Ssurf|Ubot)$")
        res = field_verdicts(doc, r"\.(Qb|Ssurf|Ubot)$")
        out[key] = {"table_sha256": sha(tp), "fields": res,
                    "binary_pass": all(v["verdict"] == "PASS" for k, v in res.items() if ".mat." in k),
                    "table_fields_pass": all(v["verdict"] == "PASS" for k, v in res.items() if ".tab." in k)}
    out["fields"], out["binary_pass"] = out["committed"]["fields"], out["committed"]["binary_pass"]
    wjson(os.path.join(wdir(a.work, "roitest"), f"{a.case}.{a.twin}.json"), r9(out))
    print(f"[roitest] {a.case} {a.twin}: binary {'PASS' if out['binary_pass'] else 'FAIL'}, tables "
          f"{'PASS' if out['committed']['table_fields_pass'] else 'FAIL'}; " +
          ", ".join(f"{k.split('.', 1)[1]}={v['verdict']}{v['reasons'] or ''}" for k, v in out["committed"]["fields"].items()))
    return 0


# ---------------------------------------------------------------------------------------------------------- mutants
def fmut(ds, name, fn):
    f = ds[name]
    data = np.array(f.data(), copy=True)
    new = np.asarray(fn(data), np.asarray(f.data()).dtype)
    out = OrderedDict(ds)
    out[name] = Field(name, f.kind, new, np.shape(new), f.dtype, meta=f.meta, undefined=f.undefined, quirk=f.quirk, fill=f.fill,
                      invalid=f.invalid, quantum=f.quantum)
    return out


def mutant_fns(ds, q, name, row=None, hmin=None):
    """The pre-registered mutants of quantity q on field `name` (functions of the raw array; fills kept).  A mutant that
    cannot apply to this deck is returned as `_na_<name>` with the reason (its applicability rule is pre-registered)."""
    f = ds[name]
    fill = np.zeros(np.shape(f.data()), bool) if f.fill is None else np.asarray(f.fill, bool)
    ref = np.asarray(f.data()).astype(np.float64)
    m = OrderedDict()
    if q == "Qb":
        def displaced(x):
            y = np.array(x, copy=True)
            sh = np.roll(np.where(fill, 0, x), 1, axis=1)                # one cell onshore (x = columns)
            y[~fill] = sh[~fill]
            return y
        m["qb_displaced"] = displaced
        v = np.where(fill, -1, ref)
        front = np.where(~fill & (ref > 0) & (ref < 1), ref, -1)        # largest partial-breaking cell on the front
        tgt = front if (front > 0).any() else v
        i = np.unravel_index(int(np.argmax(tgt)), ref.shape)
        j = (i[0], max(i[1] - 1, 0))
        if fill[j] or ref[j] == ref[i]:                                 # offshore neighbour; else the onshore one
            j = (i[0], min(i[1] + 1, ref.shape[1] - 1))

        def wrong(x, i=i, j=j):
            y = np.array(x, copy=True)
            y[i] = x[j]
            return y
        m["qb_wrong_value"] = wrong
        m["_qb_wrong_value_at"] = {"ix": int(i[1]) + 1, "iy": int(i[0]) + 1, "ref": float(ref[i]), "neighbour": float(ref[j])}
    if q == "Ssurf":
        m["ssurf_divided_by_rhog"] = lambda x: np.where(fill, x, x / np.float32(RHOG))
        m["ssurf_times_rhog"] = lambda x: np.where(fill, x, x * np.float32(RHOG))
        cap = float(row["abs_error_max"])
        v = np.where(fill, 0.0, ref)
        if float(np.max(np.abs(v))) > cap:
            m["ssurf_sign_flipped"] = lambda x: np.where(fill, x, -x)
        else:
            m["_na_ssurf_sign_flipped"] = f"max valid |Ssurf_ref| = {float(np.max(np.abs(v))):.3g} <= abs_error_max {cap:g}"
        if float(np.min(v)) < -cap:
            i = np.unravel_index(int(np.argmin(v)), ref.shape)
            m["ssurf_clamped_at_zero"] = lambda x: np.where(fill, x, np.maximum(x, np.float32(0)))
            m["_ssurf_clamped_at_zero_at"] = {"ix": int(i[1]) + 1, "iy": int(i[0]) + 1, "ref_min": float(ref[i]),
                                              "n_negative": int((~fill & (ref < 0)).sum())}
        else:
            m["_na_ssurf_clamped_at_zero"] = f"min valid Ssurf_ref = {float(np.min(v)):.3g} >= -abs_error_max {-cap:g}"
    if q in TRAP_Q:
        hs = ds.get(name.rsplit(".", 1)[0] + ".Hsig")
        if hs is None or hmin is None or np.shape(hs.data()) != ref.shape:
            m[f"_na_{MUTANTS_BY_Q[q][0]}"] = "no co-located Hsig (energy mask) or no frozen Hmin_m"
        else:
            hfill = np.zeros(ref.shape, bool) if hs.fill is None else np.asarray(hs.fill, bool)
            h = np.where(hfill, -1.0, np.asarray(hs.data()).astype(np.float64))
            inside = ~fill & ~hfill & (h > 0) & (h >= hmin)
            if q == "Dspr":
                cand = inside & (ref < 80.0)                             # +0.2 deg stays inside [0, sqrt(2) 180/pi]
                if cand.any():
                    i = np.unravel_index(int(np.argmax(np.where(cand, ref, -1.0))), ref.shape)
                    m["dspr_energetic_0.2deg"] = lambda x, i=i: _bump(x, i, 0.2)
                    m["_dspr_energetic_0.2deg_at"] = {"ix": int(i[1]) + 1, "iy": int(i[0]) + 1, "Dspr_ref": float(ref[i]), "Hsig_ref": float(h[i])}
                else:
                    m["_na_dspr_energetic_0.2deg"] = "no valid Dspr inside the reference Hsig mask"
            else:
                ds_ = ds.get(name.rsplit(".", 1)[0] + ".Dspr")
                wit = np.zeros(ref.shape, bool)
                if ds_ is not None and np.shape(ds_.data()) == ref.shape:
                    sp = np.asarray(ds_.data()).astype(np.float64)
                    sfill = np.zeros(ref.shape, bool) if ds_.fill is None else np.asarray(ds_.fill, bool)
                    wit = ~sfill & np.isfinite(sp) & (1.0 - (sp * math.pi / 180.0) ** 2 / 2.0 >= 0.5)
                cand = inside & wit
                if cand.any():
                    i = np.unravel_index(int(np.argmax(np.where(cand, h, -1.0))), ref.shape)
                    m["dir_energetic_1deg"] = lambda x, i=i: _bump(x, i, 1.0, period=360.0)
                    m["_dir_energetic_1deg_at"] = {"ix": int(i[1]) + 1, "iy": int(i[0]) + 1, "Dir_ref": float(ref[i]), "Hsig_ref": float(h[i])}
                else:
                    m["_na_dir_energetic_1deg"] = "no valid Dir inside the Hsig mask with a witnessed resultant (FF >= 0.5)"
    if q == "Ubot":
        m["ubot_urms"] = lambda x: np.where(fill, x, x / np.float32(math.sqrt(2.0)))
    return m


def _bump(x, i, dv, period=None):
    y = np.array(x, copy=True)
    v = float(y[i]) + dv
    y[i] = np.float32(v % period if period else v)
    return y


def _pass_clean(r):
    return bool(r and r.get("verdict") == "PASS" and not r.get("reasons"))


def q1_strict_one_ulp_ok(ctl, mut, masked):
    """L0148 (a): the one-ulp JQB change on an ISURF = 1 deck under mode=strict FAILs with exactly the exact-class reason
    (`differs`, class exact) and nothing of it is Q1-masked; the identical control PASSes clean."""
    return bool(_pass_clean(ctl) and mut and mut.get("verdict") == "FAIL" and mut.get("class") == "exact"
                and list(mut.get("reasons") or []) == ["differs"] and not (masked or {}).get("Q1"))


def q1_scope_isurf1_ok(ctl, mut, masked):
    """L0148 (b), ISURF = 1: the above-budget JQB bump FAILs (prod, committed row) for the intended tolerance reason only
    (`rel` / `bounded`), never for `bounds`, and nothing is Q1-masked; the identical control PASSes clean."""
    r = set((mut or {}).get("reasons") or [])
    return bool(_pass_clean(ctl) and mut and mut.get("verdict") == "FAIL" and r and r <= Q1_SCOPE_REASONS
                and not (masked or {}).get("Q1"))


def q1_scope_isurf0_ok(n_masked, n_points, ctl, mut, masked):
    """L0148 (b), ISURF = 0: the SAME bump PASSes only because every JQB point is masked as Q1-undefined."""
    return bool(n_points > 0 and n_masked == n_points and _pass_clean(ctl) and _pass_clean(mut)
                and (masked or {}).get("Q1", 0) == n_points)


def cmd_mutants(a):
    tpath = os.path.join(a.work, "tables_registered", "outputs.proposed.json")      # == the committed table (checked)
    tc = api.load_tolerances(tpath)
    VIEWS = (("committed", tc),)
    hmin = (tc.doc.get("fixtures", {}).get(a.case) or {}).get("Hmin_m")
    doc = {"case": a.case, "isurf": deck_isurf(a.case), "table_sha256": sha(tpath), "quantities": {}, "mutants": {}, "controls": {},
           "not_applicable": {}}
    with registered_view(a.work):
        rd, ri = load(run_dir(a.runs, a.case, "serial"), a.case)
        doc["quantities"] = {q: mat_fields(rd, q) for q in list(ROI_Q) + list(TRAP_Q) if mat_fields(rd, q)}
        for q in list(ROI_Q) + list(TRAP_Q):
            for name in mat_fields(rd, q):
                pat = "^" + re.escape(name) + "$"
                for view, tol in VIEWS:
                    if tol is None:
                        continue
                    ctl = judge_ds(rd, ri, rd, ri, tol, a.case, only=pat)
                    doc["controls"][f"{q}/{view}"] = field_verdicts(ctl, pat).get(name)
                fns = mutant_fns(rd, q, name, tc.lookup(name), hmin)
                for k, why in fns.items():
                    if k.startswith("_na_"):
                        doc["not_applicable"][k[4:]] = {"field": name, "why": why}
                for mname, fn in fns.items():
                    if mname.startswith("_"):
                        continue
                    cd = fmut(rd, name, fn)
                    ent = {"field": name}
                    if f"_{mname}_at" in fns:
                        ent["at"] = fns[f"_{mname}_at"]
                    for view, tol in VIEWS:
                        if tol is None:
                            continue
                        r = field_verdicts(judge_ds(rd, ri, cd, ri, tol, a.case, only=pat), pat).get(name)
                        ctl_r = set((doc["controls"].get(f"{q}/{view}") or {}).get("reasons", []))
                        # killed for the RIGHT reason: the mutation's own reason, which the identical control does not have
                        want = MUT_WANT.get(mname, "bounded")
                        r["killed_by_mutation"] = bool(r and r["verdict"] == "FAIL" and want in r["reasons"] and want not in ctl_r
                                                       and _pass_clean(doc["controls"].get(f"{q}/{view}")))
                        r["want"] = want
                        r["control_reasons"] = sorted(ctl_r)
                        ent[view] = r
                    ent["views"] = [v for v, _ in VIEWS if v in ent]
                    ent["killed"] = bool(ent["views"]) and all(ent[v]["killed_by_mutation"] for v in ent["views"])
                    doc["mutants"][mname] = ent
    # ---- Q1 exclusion: prereg (a), (b) and (c) as amended by manager DECISION L0148 (preregistration.json amendment_L0148)
    q1 = {"isurf": doc["isurf"]}
    man = census_case(run_dir(a.runs, a.case, "serial"), a.case)["field_manifest"]
    q1["qb_output_requested"] = any(l.split("|")[2] == "8" for l in man)
    q1["a_no_qb_output_on_isurf0"] = (not q1["qb_output_requested"]) if doc["isurf"] is False else None
    sp = os.path.join(run_dir(a.runs, a.case, "inst"), "sp.swgsp")
    if os.path.exists(sp):
        tl = api.load_tolerances(os.path.join(a.work, "tables_registered", "state.lockstep.proposed.json"))
        sd, si = load(sp, a.case)
        name = "iter.COMPDA.JQB[iter=1]"
        if name in sd:
            f = sd[name]
            und = None if f.undefined is None else np.asarray(f.undefined, bool)
            q1["jqb_undefined_masked"] = int(und.sum()) if und is not None else 0
            q1["jqb_points"] = int(np.size(f.data()))
            dp = np.ravel(np.asarray(sd["iter.COMPDA.JDP2[iter=1]"].data()))
            depmin = float(np.ravel(np.asarray(sd["solve.scalars"].data()))[0])
            qbv = np.ravel(np.asarray(f.data())).astype(np.float64)
            wet = np.flatnonzero(dp > depmin)
            # the cell is chosen among DEFINED values only: Q1-undefined JQB varies run to run (FINDINGS S10 / S15), so on an
            # ISURF = 0 deck (every point undefined) the choice is the first wet point and no undefined value is reported
            undf = np.zeros(qbv.shape, bool) if und is None else np.ravel(und)
            k = int(wet[np.argmax(np.where(np.isnan(qbv[wet]) | undf[wet], -1, qbv[wet]))]) if wet.size else 0
            k_undef = bool(undf[k])

            def bump(x, k=k):                     # the above-budget perturbation (same function on every deck)
                y = np.array(x, copy=True).ravel()
                y[k] = np.float32(min(1.0, float(y[k]) + 0.05) if float(y[k]) <= 0.95 else float(y[k]) - 0.05) if np.isfinite(y[k]) else np.float32(0.5)
                return y.reshape(np.shape(x))

            def one_ulp(x, k=k):                  # the pre-registered one-ulp change, towards 0 (QB stays in [0, 1])
                y = np.array(x, copy=True).ravel()
                v = np.float32(y[k]) if np.isfinite(y[k]) else np.float32(0.5)
                y[k] = np.nextafter(v, np.float32(0)) if v > 0 else np.nextafter(v, np.float32(np.inf))
                return y.reshape(np.shape(x))
            pat = "^" + re.escape(name) + "$"
            at = {"index0": k, "cell": k + 1, "q1_undefined": k_undef,
                  "ref": float(qbv[k]) if np.isfinite(qbv[k]) and not k_undef else None}
            val = lambda fn: None if k_undef else float(np.ravel(fn(f.data()))[k])
            ctl = field_verdicts(judge_ds(sd, si, sd, si, tl, a.case, only=pat), pat).get(name)
            mut_doc = judge_ds(sd, si, fmut(sd, name, bump), si, tl, a.case, only=pat)
            mut = field_verdicts(mut_doc, pat).get(name)
            q1["jqb_bump_0.05"] = dict(at, cand=val(bump), control=ctl, mutant=mut,
                                       masked_undefined=mut_doc.get("masked_undefined"))
            # informational: the original prereg (c) one-ulp change under mode=prod (the committed row tolerates it)
            pu_doc = judge_ds(sd, si, fmut(sd, name, one_ulp), si, tl, a.case, only=pat)
            q1["jqb_one_ulp_prod_informational"] = dict(at, cand=val(one_ulp),
                                                        mutant=field_verdicts(pu_doc, pat).get(name),
                                                        masked_undefined=pu_doc.get("masked_undefined"))
            if doc["isurf"]:
                sctl = field_verdicts(judge_ds(sd, si, sd, si, tl, a.case, only=pat, mode="strict"), pat).get(name)
                su_doc = judge_ds(sd, si, fmut(sd, name, one_ulp), si, tl, a.case, only=pat, mode="strict")
                su = field_verdicts(su_doc, pat).get(name)
                q1["jqb_strict_one_ulp"] = dict(at, cand=val(one_ulp), mode="strict", control=sctl, mutant=su,
                                                masked_undefined=su_doc.get("masked_undefined"))
                q1["c_strict_one_ulp_killed_on_isurf1"] = q1_strict_one_ulp_ok(sctl, su, su_doc.get("masked_undefined"))
                q1["c_scope_bump_killed_on_isurf1"] = q1_scope_isurf1_ok(ctl, mut, mut_doc.get("masked_undefined"))
            else:
                q1["b_masked_on_isurf0"] = q1_scope_isurf0_ok(q1["jqb_undefined_masked"], q1["jqb_points"], ctl, mut,
                                                              mut_doc.get("masked_undefined"))
    doc["q1_exclusion"] = q1
    wjson(os.path.join(wdir(a.work, "mutants"), f"{a.case}.json"), r9(doc))
    print(f"[mutants] {a.case}: " + ", ".join(f"{k}={'KILLED' if v['killed'] else 'SURVIVED'}{v['views']}" for k, v in doc["mutants"].items())
          + f"; controls {[(k, (v or {}).get('verdict')) for k, v in doc['controls'].items()]}; Q1 {({k: v for k, v in q1.items() if k[:2] in ('a_', 'b_', 'c_')})}")
    return 0


# ------------------------------------------------------------------------------------------------------------- JDHS
def lconv(h, pn, hsdifo, tmdifo):
    """SWSTPC LCONV (swancom1.ftn:9850-9880, IQCM = 0) in REAL*4 from one path's history after SWSTPC."""
    H0, H1, H2, S0, S1, S2 = (h[k] for k in ("HSAC0", "HSAC1", "HSAC2", "SACC0", "SACC1", "SACC2"))
    PI2 = F32(2.0 * math.pi)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        hsabs = np.abs(H2 - H1).astype(F32)
        hsrel = (hsabs / H2).astype(F32)
        tmabs = np.abs((PI2 / S2).astype(F32) - (PI2 / S1).astype(F32)).astype(F32)
        tmrel = (tmabs / S2).astype(F32)
        hsdifc = (F32(0.5) * (H2 - H0).astype(F32)).astype(F32)
        hscurv = (np.abs(hsdifc - hsdifo).astype(F32) / H2).astype(F32)
        tmdifc = (F32(0.5) * (S2 - S0).astype(F32)).astype(F32)
        tmcurv = (np.abs(tmdifc - tmdifo).astype(F32) / S2).astype(F32)
    p = lambda i: F32(pn[i - 1])
    lc = ((hsabs <= p(2)) | ((hsrel <= p(1)) & (hscurv <= p(15)))) & ((tmcurv <= p(16)) & ((tmrel <= p(1)) | (tmabs <= p(3))))
    return lc, hsabs, hsdifc, tmdifc


def history(ds, it):
    g = lambda nm: np.ravel(np.asarray(ds[f"iter.{nm}[iter={it},sweep=4]"].data())).astype(F32) if f"iter.{nm}[iter={it},sweep=4]" in ds else None
    h = {k: g(k) for k in ("HSAC0", "HSAC1", "HSAC2", "SACC0", "SACC1", "SACC2", "HSDIFC", "TMDIFC")}
    return None if any(v is None for v in h.values()) else h


def jdhs_judge_and_mutants(a, sr, si_r, sc, si_c, name, hr, sel, low, b, ro, d, loc):
    """The actual judge on the JDHS record of iteration 1 under the committed lockstep row (tables_registered == committed):
    the savepoint twin must PASS; three negative witnesses on the reference (candidate = reference + one change) must be
    KILLED: a consistent history shift of 3 x the budget at the energetic cell with the largest HS (`delta`), the same at
    the low-energy wet cell with the smallest positive HS (`delta`: the floor admits no more than its budget), and a zeroed
    positive update (`update-inconsistent`).  Pre-registered in amendment_swgcmp_followup.scoring.traps_real_data."""
    tl = api.load_tolerances(os.path.join(a.work, "tables_registered", "state.lockstep.proposed.json"))
    pat = "^" + re.escape(name) + "$"
    out = {"table_sha256": sha(os.path.join(a.work, "tables_registered", "state.lockstep.proposed.json")), "field": name}
    tw = field_verdicts(judge_ds(sr, si_r, sc, si_c, tl, a.case, only=pat), pat).get(name)
    ctl = field_verdicts(judge_ds(sr, si_r, sr, si_r, tl, a.case, only=pat), pat).get(name)
    out["twin"], out["control"] = tw, ctl
    out["twin_pass"], out["control_pass"] = _pass_clean(tw), _pass_clean(ctl)
    it = re.search(r"iter=(\d+)", name).group(1)
    k2 = [k for k in sr if k.startswith(f"iter.HSAC2[iter={it},")]
    k1 = [k for k in sr if k.startswith(f"iter.HSAC1[iter={it},")]
    if len(k1) != 1 or len(k2) != 1:
        out["error"] = "no unique HSAC1 / HSAC2 history record"
        return out
    h1 = np.ravel(np.asarray(sr[k1[0]].data())).astype(F32)
    h2 = np.ravel(np.asarray(sr[k2[0]].data())).astype(F32)
    hc = np.abs(hr["x_cur"])
    pos = sel & (hc > 0)
    picks = {}
    if (sel & ~low).any():
        picks["jdhs_energetic_3x_budget"] = int(np.argmax(np.where(sel & ~low, hc, -1.0)))
    if (low & pos).any():
        picks["jdhs_low_energy_3x_budget"] = int(np.argmin(np.where(low & pos, hc, np.inf)))
    shape = np.shape(sr[name].data())
    out["mutants"] = {}
    for mname, i in picks.items():
        delta = 3.0 * float(b[i]) + float(ro[i])
        sgn = 1.0 if float(h2[i]) >= float(h1[i]) else -1.0
        n2 = h2.copy()
        n2[i] = F32(float(h2[i]) + sgn * delta)
        st = np.ravel(np.asarray(sr[name].data())).astype(F32).copy()
        st[i] = np.abs(n2[i] - h1[i]).astype(F32)
        cd = fmut(fmut(sr, k2[0], lambda x, n2=n2: n2.reshape(np.shape(x))), name, lambda x, st=st: st.reshape(shape))
        r = field_verdicts(judge_ds(sr, si_r, cd, si_r, tl, a.case, only=pat), pat).get(name)
        out["mutants"][mname] = {"index": i + 1, "ixiy": loc.get(i), "HS_curr": float(hr["x_cur"][i]), "budget": float(b[i]),
                                 "shift": delta, "result": r, "want": "delta",
                                 "killed": bool(r and r["verdict"] == "FAIL" and "delta" in r["reasons"] and out["control_pass"])}
    stv = np.ravel(np.asarray(sr[name].data())).astype(F32)
    if (sel & (stv > 0)).any():
        i = int(np.argmax(np.where(sel & (stv > 0), stv, -1.0)))
        z = stv.copy()
        z[i] = F32(0)
        r = field_verdicts(judge_ds(sr, si_r, fmut(sr, name, lambda x, z=z: z.reshape(shape)), si_r, tl, a.case, only=pat), pat).get(name)
        out["mutants"]["jdhs_zeroed_update"] = {"index": i + 1, "ixiy": loc.get(i), "JDHS_ref": float(stv[i]), "result": r,
                                                "want": "update-inconsistent",
                                                "killed": bool(r and r["verdict"] == "FAIL" and "update-inconsistent" in r["reasons"]
                                                               and out["control_pass"])}
    out["all_killed"] = bool(out["mutants"]) and all(v["killed"] for v in out["mutants"].values())
    return out


def cmd_jdhs(a):
    sr, si_r = load(os.path.join(run_dir(a.runs, a.case, "inst"), "sp.swgsp"), a.case)
    sc, si_c = load(os.path.join(run_dir(a.runs, a.case, TWIN_I[a.twin]), "sp.swgsp"), a.case)
    tabs = {name: {r["match"]: r for r in load_strict(os.path.join(TDIR, fn))["observables"]} for name, fn in TABLES[1:]}
    rowj = lambda t: tabs[t]["^iter\\.COMPDA\\.JDHS\\[[^\\]]*iter=\\d+\\]$"]
    rowh = lambda t: tabs[t]["^iter\\.COMPDA\\.JHS\\[[^\\]]*iter=\\d+\\]$"]
    its = sorted({int(m.group(1)) for k in sr for m in [re.match(r"iter\.COMPDA\.JDHS\[iter=(\d+)\]$", k)] if m and k in sc})
    if a.lockstep_only:
        its = [i for i in its if i == 1]
    kg = np.asarray(sr["solve.KGRPNT"].data())
    loc = {}
    for ix in range(kg.shape[0]):
        for iy in range(kg.shape[1]):
            if kg[ix, iy] > 1:
                loc[int(kg[ix, iy]) - 1] = (ix + 1, iy + 1)
    doc = {"case": a.case, "twin": a.twin, "records": [], "stopc": None}
    prev = {"ref": None, "cand": None}
    for it in its:
        name = f"iter.COMPDA.JDHS[iter={it}]"
        hr, hc = core._history(sr, name, "JDHS", "H"), core._history(sc, name, "JDHS", "H")
        if "error" in hr or "error" in hc:
            doc["records"].append({"iter": it, "error": hr.get("error") or hc.get("error")})
            continue
        pn = np.ravel(np.asarray(sr[f"iter.pnums[iter={it}]"].data())).astype(np.float64)
        doc["stopc"] = {"PNUMS1_drel": float(pn[0]), "PNUMS2_dhabs": float(pn[1]), "PNUMS3_dtabs": float(pn[2]),
                        "PNUMS15_curvat": float(pn[14]), "PNUMS16": float(pn[15]), "PNUMS21": float(pn[20])}
        sel = hr["check"] & hc["check"] & hr["wet"]
        d = np.abs(hc["stored"].astype(np.float64) - hr["stored"].astype(np.float64))
        hcur, hprv = np.abs(hr["x_cur"]), np.abs(hr["x_prv"])
        hmax = float(np.max(np.where(sel, hcur, 0.0))) if sel.any() else 0.0
        low = sel & (hcur < CALM_FRAC * hmax)
        mag = np.maximum(hcur, hprv)
        ro = 4 * np.vectorize(ulp32)(np.minimum(mag, 1e30)) if mag.size else mag
        rec = {"iter": it, "same_entry": it == 1, "n_wet_checked": int(sel.sum()), "n_low_energy": int(low.sum()), "HS_curr_max_wet": hmax,
               "n_differing": int((sel & (d > 0)).sum()), "n_differing_low": int((low & (d > 0)).sum()), "tables": {}}
        for t in (("state.lockstep",) if it == 1 else ()) + ("state.freerun",):
            rj, rh = rowj(t), rowh(t)
            cap, rel = rj["abs_cap_hist"], rj["rel_hist"]
            fl = rj.get("abs_floor_pnums2_frac", 0.0) * float(pn[1])          # the committed row's floor (followup: F_stopc)
            b = np.maximum(np.minimum(cap, rel * hprv), fl) + np.maximum(np.minimum(cap, rel * hcur), fl)
            de = np.maximum(d - ro, 0.0)
            with np.errstate(divide="ignore", invalid="ignore"):
                ratio = np.where(b > 0, de / np.where(b > 0, b, 1), np.where(de > 0, np.inf, 0.0))
            forms = {"committed": ratio}
            fj = rh["abs_calm_frac"] * hmax
            bj = np.maximum(np.minimum(cap, rel * hprv), fj) + np.maximum(np.minimum(cap, rel * hcur), fj)
            fs = 1e-3 * float(pn[1])
            bs = np.maximum(np.minimum(cap, rel * hprv), fs) + np.maximum(np.minimum(cap, rel * hcur), fs)
            with np.errstate(divide="ignore", invalid="ignore"):
                forms["F_jhs_calm"] = np.where(bj > 0, de / bj, np.where(de > 0, np.inf, 0.0))
                forms["F_stopc"] = np.where(bs > 0, de / bs, np.where(de > 0, np.inf, 0.0))
            tr = {"rel_hist": rel, "abs_cap_hist": cap, "committed_floor_m": fl, "F_jhs_calm_floor_m": fj, "F_stopc_floor_m": fs}
            for fname, rt in forms.items():
                o = {}
                for sname, m in (("all", sel), ("low_energy", low), ("energetic", sel & ~low)):
                    rr = np.where(m, rt, -1.0)
                    o[sname] = {"n_exceed": int((m & (rt > 1)).sum())}
                    if m.any():
                        i = int(np.argmax(rr))
                        o[sname]["worst"] = {"ratio": float(rt[i]), "index": i + 1, "ixiy": loc.get(i), "HS_curr": float(hr["x_cur"][i]),
                                             "HS_prev": float(hr["x_prv"][i]), "JDHS_ref": float(hr["stored"][i]),
                                             "JDHS_cand": float(hc["stored"][i]), "abs_error": float(d[i]),
                                             "budget": float({"committed": b, "F_jhs_calm": bj, "F_stopc": bs}[fname][i]),
                                             "roundoff": float(ro[i])}
                tr[fname] = o
            # the trace: every low-energy cell above the committed budget (operands), at most 25 (worst first)
            idx = np.flatnonzero(low & (ratio > 1))
            idx = idx[np.argsort(-ratio[idx])][:25]
            tr["low_energy_exceeding_cells"] = [{"index": int(i) + 1, "ixiy": loc.get(int(i)), "HS_curr": float(hr["x_cur"][i]),
                                                "HS_prev": float(hr["x_prv"][i]), "JDHS_ref": float(hr["stored"][i]),
                                                "JDHS_cand": float(hc["stored"][i]), "abs_error": float(d[i]), "budget": float(b[i]),
                                                "ratio": float(ratio[i]), "ratio_F_jhs_calm": float(forms["F_jhs_calm"][i]),
                                                "ratio_F_stopc": float(forms["F_stopc"][i])} for i in idx]
            rec["tables"][t] = tr
            if t == "state.lockstep" and it == 1:
                rec["judge_lockstep"] = jdhs_judge_and_mutants(a, sr, si_r, sc, si_c, name, hr, sel, low, b, ro, d, loc)
        # ---- stopping consequence: LCONV of each path from its own history (iteration 1: HSDIFO = TMDIFO = 0)
        hh = {"ref": history(sr, it), "cand": history(sc, it)}
        if hh["ref"] is not None and hh["cand"] is not None:
            lc = {}
            for side, ds in (("ref", sr), ("cand", sc)):
                n = hh[side]["HSAC2"].size
                pv = prev[side] if prev[side] is not None else {"HSDIFC": np.zeros(n, F32), "TMDIFC": np.zeros(n, F32)}
                l, hsabs, hsdifc, tmdifc = lconv(hh[side], pn, pv["HSDIFC"], pv["TMDIFC"])
                wet = hr["wet"] if side == "ref" else hc["wet"]
                conv = ds.get(f"iter.conv[iter={it}]")
                cv = np.ravel(np.asarray(conv.data())) if conv is not None else None
                lc[side] = {"lconv": l & wet, "hsabs": hsabs, "n_conv": int((l & wet).sum()), "n_wet": int(wet.sum()),
                            "iter_conv_IACCUR": None if cv is None else int(cv[1]), "iter_conv_WETGRD": None if cv is None else int(cv[2]),
                            "iter_conv_ACCUR": None if cv is None else float(cv[4])}
                # history as recorded (iter.HSDIFC is SWSTPC's new value for wet points; dry points keep the old one)
                prev[side] = {"HSDIFC": hh[side]["HSDIFC"], "TMDIFC": hh[side]["TMDIFC"]}
            flip = lc["ref"]["lconv"] != lc["cand"]["lconv"]
            p1, p2 = F32(pn[0]), F32(pn[1])
            h2 = hh["ref"]["HSAC2"].astype(np.float64)
            m_abs = np.abs(lc["ref"]["hsabs"].astype(np.float64) - float(p2))
            m_rel = np.abs(lc["ref"]["hsabs"].astype(np.float64) - float(p1) * h2)
            margin = np.minimum(m_abs, m_rel)
            dz = sel & (d > 0)
            with np.errstate(divide="ignore", invalid="ignore"):
                safety = np.where(dz, margin / np.where(dz, d, 1.0), np.inf)

            def safe(m):
                if not (m & dz).any():
                    return None
                i = int(np.argmin(np.where(m & dz, safety, np.inf)))
                return {"margin_over_error": float(safety[i]), "index": i + 1, "ixiy": loc.get(i), "HS2_ref": float(h2[i]),
                        "HSABS_ref": float(lc["ref"]["hsabs"][i]), "abs_error": float(d[i]), "margin": float(margin[i]),
                        "binding_threshold": "PNUMS(2)" if m_abs[i] <= m_rel[i] else "PNUMS(1)*HS2"}
            rec["stopping"] = {
                "lconv_model_reproduces_iter_conv": {s: (lc[s]["iter_conv_IACCUR"] == lc[s]["n_conv"] and lc[s]["iter_conv_WETGRD"] == lc[s]["n_wet"])
                                                     for s in ("ref", "cand")},
                "n_conv": {s: lc[s]["n_conv"] for s in ("ref", "cand")}, "n_wet": {s: lc[s]["n_wet"] for s in ("ref", "cand")},
                "accuracy_pct": {s: lc[s]["iter_conv_ACCUR"] for s in ("ref", "cand")},
                "n_points_lconv_differs": int(flip.sum()),
                "points_lconv_differs": [{"index": int(i) + 1, "ixiy": loc.get(int(i)), "ref": bool(lc["ref"]["lconv"][i]),
                                          "HS2_ref": float(hh["ref"]["HSAC2"][i]), "HSABS_ref": float(lc["ref"]["hsabs"][i]),
                                          "HSABS_cand": float(lc["cand"]["hsabs"][i])} for i in np.flatnonzero(flip)[:10]],
                "n_potential_flips_by_jdhs_error": int((dz & (safety <= 1)).sum()),
                "min_safety_all": safe(sel), "min_safety_low_energy": safe(low),
                "max_JDHS_abs_error": float(np.max(np.where(sel, d, 0.0))) if sel.any() else 0.0,
                "low_energy_max_abs_error": float(np.max(np.where(low, d, 0.0))) if low.any() else None}
        doc["records"].append(rec)
    ref_out = {f: v["sha256"] for f, v in load_strict(os.path.join(run_dir(a.runs, a.case, "inst"), "run.json"))["outputs"].items()
               if f not in VOLATILE}
    reg = load_strict(os.path.join(ROOT, "tests", "cases", a.case, "case.json"))["reference"]["outputs"]
    doc["inst_outputs_equal_registered_reference"] = ref_out == {f: h for f, h in reg.items() if f not in VOLATILE}
    doc["savepoint_selection"] = {v: load_strict(os.path.join(run_dir(a.runs, a.case, v), "run.json"))["env"].get("SWG_SP_ITERSTATE")
                                  for v in ("inst", TWIN_I[a.twin])}
    doc["iterations"] = {"ref": load_strict(os.path.join(run_dir(a.runs, a.case, "inst"), "run.json"))["iterations"],
                         "cand": load_strict(os.path.join(run_dir(a.runs, a.case, TWIN_I[a.twin]), "run.json"))["iterations"]}
    wjson(os.path.join(wdir(a.work, "jdhs"), f"{a.case}.{a.twin}.json"), r9(doc))
    ls = [r for r in doc["records"] if r.get("same_entry")]
    if ls and "tables" in ls[0]:
        w = ls[0]["tables"]["state.lockstep"]
        print(f"[jdhs] {a.case} {a.twin}: lockstep it1 committed worst {w['committed']['all'].get('worst', {}).get('ratio')} "
              f"(low {w['committed']['low_energy'].get('worst', {}).get('ratio')}, n_exceed {w['committed']['all']['n_exceed']}); "
              f"F_jhs_calm worst {w['F_jhs_calm']['all'].get('worst', {}).get('ratio')}; F_stopc worst {w['F_stopc']['all'].get('worst', {}).get('ratio')}; "
              f"lconv flips {[r.get('stopping', {}).get('n_points_lconv_differs') for r in doc['records']]}")
    return 0


# ------------------------------------------------------------------------------------------------------------ merge
def load_dir(d):
    out = {}
    if os.path.isdir(d):
        for fn in sorted(os.listdir(d)):
            if fn.endswith(".json"):
                out[fn[:-5]] = load_strict(os.path.join(d, fn))
    return out


def classify(tol, field):
    row = tol.lookup(field)
    kind = ("exact-default" if "match" not in row else "pending-row" if row.get("qualification") == "pending"
            else "exact-row" if row["class"] == "exact" else "tolerance-row")
    key = row.get("match", "(default: exact) " + re.sub(r"\[[^\]]*\]", "[]", field).rsplit(".", 1)[-1])
    return kind, key, row


def view_report(work, view, tables_dir):
    """Per-view merge: merge_errors (parity / identity / completeness, expected = the nine fresh decks), verdicts,
    failed fields by rule, every tolerance-row failure with its location, and the envelope of each differing row."""
    docs = load_dir(os.path.join(work, "replay", view))
    files = [(fn + ".json", e) for fn, e in docs.items()]
    errs = merge_errors(files, tables_dir, expected=FRESH)
    tol = {name: api.load_tolerances(os.path.join(tables_dir, fn)) for name, fn in TABLES}
    summ = {name: {"PASS": [], "FAIL": []} for name, _ in TABLES}
    by_rule, tol_fail, env, cases = {}, [], {}, {}
    for fn, e in sorted(docs.items(), key=lambda x: (FRESH.index(x[1]["case"]), x[0])):
        c = e["case"]
        for tw, t in e["twins"].items():
            pair = f"{c}/{tw}"
            ce = cases.setdefault(c, {}).setdefault(tw, {"iterations": t.get("iterations"), "twin_run_ok": t.get("twin_run_ok"),
                                                         "inst_outputs_equal_serial": t.get("inst_outputs_equal_serial"),
                                                         "savepoint_twin_outputs_equal_pristine_twin": t.get("savepoint_twin_outputs_equal_pristine_twin")})
            for name, _ in TABLES:
                if name not in t:
                    continue
                x = t[name]
                summ[name][x["verdict"]].append(pair)
                fl = []
                for f in x["failed"]:
                    kind, key, row = classify(tol[name], f["field"])
                    d = by_rule.setdefault(name, {}).setdefault(key, {"rule": kind, "class": row.get("class", "exact"), "n_failed_fields": 0,
                                                                      "pairs": [], "reasons": {}})
                    d["n_failed_fields"] += 1
                    if pair not in d["pairs"]:
                        d["pairs"].append(pair)
                    for why in f["reasons"]:
                        d["reasons"][why] = d["reasons"].get(why, 0) + 1
                    item = {"field": f["field"], "rule": kind, "row": key, "reasons": f["reasons"]}
                    if view == "registered":
                        item["at"] = f["at"]
                    fl.append(item)
                    if kind == "tolerance-row":
                        tol_fail.append(dict({"pair": pair, "table": name}, **dict(item, at=f["at"])))
                for row, d in x["rows_differing"].items():
                    g = env.setdefault(name, {}).setdefault(row, {"n_differing": 0, "n_failed": 0, "max": {}})
                    g["n_differing"] += d["n_differing"]
                    g["n_failed"] += d["n_failed"]
                    for k, v in d["max"].items():
                        if num(v["value"]) >= num(g["max"].get(k, {"value": -1})["value"]):
                            g["max"][k] = dict(v, pair=pair)
                ce[name] = {"verdict": x["verdict"], "fields_compared": x["fields_compared"], "fields_identical": x["fields_identical"],
                            "fields_failed": x["fields_failed"], "missing_in_candidate": x["missing_in_candidate"],
                            "extra_in_candidate": x["extra_in_candidate"], "other_fail_reasons": x["other_fail_reasons"],
                            "masked_undefined": x["masked_undefined"], "masked_exception_fill": x["masked_exception_fill"],
                            "prod_admissible": x["prod_admissible"]}
                if view == "registered":                 # the committed view's failures are listed by rule (failed_by_rule)
                    ce[name]["failed"] = fl
    pairs = [(c, tw, t) for c, ct in cases.items() for tw, t in ct.items()]
    return {"merge_errors": errs, "merge_ok": not errs, "pairs_replayed": len(pairs),
            "summary": {k: {"n_pass": len(v["PASS"]), "n_fail": len(v["FAIL"]), **v} for k, v in summ.items()},
            "convergence_flips": sorted(f"{c}/{tw}" for c, tw, t in pairs if t["iterations"][0] != t["iterations"][1]),
            "tolerance_row_failures": tol_fail, "failed_by_rule": by_rule, "envelope_by_row": env, "cases": cases}


def parity_block(work):
    regs = load_dir(os.path.join(work, "register"))
    out = {}
    for c in FRESH:
        r = regs.get(c)
        if r is None:
            out[c] = None
            continue
        ent = dict(r["checks"])
        rp = load_dir(os.path.join(work, "replay", "committed"))
        for tw in TWINS:
            e = rp.get(f"{c}.{tw}", {}).get("twins", {}).get(tw)
            ent[f"{TWIN_I[tw]}_outputs_equal_{tw}"] = None if e is None else e.get("savepoint_twin_outputs_equal_pristine_twin")
            ent[f"{tw}_iterations"] = None if e is None else e.get("iterations")
        ent["registration"] = {"Hsig_ref_max": r["fixture_entry"]["Hsig_ref_max"], "Hmin_m": r["fixture_entry"]["Hmin_m"],
                               "all_calm": r["fixture_entry"]["all_calm"], "effective_options": r["fixture_entry"]["effective_options"],
                               "exception_mask_fields": len(r["exception_masks"]["fields"]),
                               "field_manifest_sha256": r["fixture_census"]["field_manifest_sha256"],
                               "deck_sha256": r["serial"]["deck_sha256"], "serial_iterations": r["serial"]["iterations"]}
        out[c] = ent
    return out


def replay_report(work):
    ident = load_strict(os.path.join(work, "tables_registered.identity.json"))
    rep = OrderedDict()
    rep["what"] = ("fresh untouched serial-twin replay of the nine m1b-fixtures decks (o0 = -O0 -g, fma = -O2 -mfma "
                   "-ffp-contract=fast, both REAL*4) against the pinned serial oracle through the judge swgcmp-2.0 under the committed "
                   "PROPOSED tables (lane m1b-swgcmp-followup: fresh decks registered, ROI rows bounded, JDHS floor F_stopc); the "
                   "registered view re-derives the fresh registrations from the serial runs and must equal the committed one; a FAIL "
                   "is evidence, never a reason to change a number")
    rep["preregistration"] = {"file": "tests/tolerances/fresh_twins/preregistration.json", "sha256": sha(PREREG)}
    rep["comparator"] = comparator_identity()
    rep["serial_pin"] = pin_exe()
    rep["tables"] = {name: {"file": "tests/tolerances/" + fn, "sha256": sha(os.path.join(TDIR, fn)),
                            "status": load_strict(os.path.join(TDIR, fn))["status"]} for name, fn in TABLES}
    sv = P["amendment_swgcmp_followup"]["scoring"]["views"]
    rep["views"] = {"committed": sv["committed"], "registered": sv["registered"], "registered_identity": ident}
    rep["decks"] = FRESH
    rep["parity"] = parity_block(work)
    rep["parity_all"] = all(v is not None and all(x is True for k, x in v.items() if k.endswith(("_pin", "_ok", "_reference", "_registered",
                                                                                                 "_serial", "_o0", "_fma", "_committed")))
                            for v in rep["parity"].values())
    rep["committed"] = view_report(work, "committed", TDIR)
    rep["registered"] = view_report(work, "registered", os.path.join(work, "tables_registered"))
    return rep


def roi_completeness(rows, roi, rt, mu):
    """Every error that makes the ROI evidence incomplete: the exact 2 decks x 2 twins holdout set (role, non-empty judged
    fields in both scratch tables for every proposed quantity, the strata document with every required stratum key), a
    mutant document per fresh deck with every pre-registered mutant of every quantity the deck delivers, and the L0148 Q1
    checks of the deck's effective ISURF.  Nothing is qualified and no report is written while this list is not empty."""
    errs = []
    prop = [q for q in ROI_Q if (rows.get(q) or {}).get("status") == "proposed"]
    for q in ROI_Q:
        if q not in prop:
            errs.append(f"derive {q}: no proposed row ({(rows.get(q) or {}).get('status', 'missing')})")
        elif not rows[q].get("committed_rows_reproduced"):
            errs.append(f"derive {q}: the committed row is not the one the f8bb439 rule derives")
    hold = sorted(k for k, v in rt.items() if v.get("role") == "roi_holdout")
    if hold != sorted(ROI_HOLD_PAIRS):
        errs.append(f"holdout set {hold} != required {sorted(ROI_HOLD_PAIRS)}")
    for k in ROI_HOLD_PAIRS:
        c, tw = k.rsplit(".", 1)
        v = rt.get(k)
        if v is None:
            errs.append(f"roitest {k}: missing")
        elif (v.get("case"), v.get("twin"), v.get("role")) != (c, tw, "roi_holdout"):
            errs.append(f"roitest {k}: identity {(v.get('case'), v.get('twin'), v.get('role'))}")
        else:
            for view in ("committed",):
                fl = (v.get(view) or {}).get("fields") or {}
                if not fl:
                    errs.append(f"roitest {k} {view}: no judged field")
                for q in prop:
                    if not any(fk.endswith("." + q) and ".mat." in fk for fk in fl):
                        errs.append(f"roitest {k} {view}: no binary {q} field")
        d = roi.get(k)
        if d is None:
            errs.append(f"roi {k}: missing")
            continue
        for q in prop:
            b = (d.get("binary") or {}).get(q)
            if b is None or "strata" not in b:
                errs.append(f"roi {k}: no binary {q} strata")
                continue
            miss = [sn for sn in ROI_STRATA_REQUIRED if sn not in b["strata"]]
            if miss:
                errs.append(f"roi {k} {q}: strata keys missing {miss}")
    for c in FRESH:
        d = mu.get(c)
        if d is None:
            errs.append(f"mutants {c}: missing")
            continue
        if "quantities" not in d:
            errs.append(f"mutants {c}: no quantities record")
        qs = set(d.get("quantities") or {}) | {q for tw in TWINS for q in (roi.get(f"{c}.{tw}") or {}).get("binary", {})}
        for q in qs:
            for m in MUTANTS_BY_Q.get(q, ()):
                if m not in (d.get("mutants") or {}) and m not in (d.get("not_applicable") or {}):
                    errs.append(f"mutants {c}: {m} missing ({q} delivered)")
        q1 = d.get("q1_exclusion") or {}
        if d.get("isurf") not in Q1_CHECKS:
            errs.append(f"mutants {c}: effective ISURF unknown")
            continue
        for ck in Q1_CHECKS[d["isurf"]]:
            if q1.get(ck) is None:
                errs.append(f"mutants {c}: Q1 check {ck} missing")
    for c in ROI_HOLD:                                  # the pinned oracle delivers negative DISSURF there: the clamp witness must run
        if "ssurf_clamped_at_zero" not in ((mu.get(c) or {}).get("mutants") or {}):
            errs.append(f"mutants {c}: ssurf_clamped_at_zero did not run on a holdout deck")
    if (mu.get(Q1_STRICT_DECK) or {}).get("isurf") is not True:
        errs.append(f"mutants {Q1_STRICT_DECK}: the L0148 strict / scoping controls need this ISURF = 1 deck")
    return errs


def roi_report(work):
    rows = load_strict(os.path.join(work, "roi_rows.json"))
    roi = load_dir(os.path.join(work, "roi"))
    rt = load_dir(os.path.join(work, "roitest"))
    mu = load_dir(os.path.join(work, "mutants"))
    cerr = roi_completeness(rows, roi, rt, mu)
    rep = OrderedDict()
    rep["what"] = ("QB (8) / DISSURF (55) / UBOT (6) fresh-twin qualification evidence: stratified binary errors, rows re-derived by "
                   "the pre-registered rule from the roi_calibration decks only and checked against the committed bounded rows, the actual "
                   "judge under the committed rows on the untouched roi_holdout decks, the ROI negative witnesses (incl. the signed-DISSURF "
                   "family), finite-energy Dspr / Dir witnesses and the Q1 exclusion check; the tables stay PROPOSED until a ledger DECISION")
    rep["preregistration"] = {"file": "tests/tolerances/fresh_twins/preregistration.json", "sha256": sha(PREREG),
                              "rule": P["roi_rows"]["derivation"], "strata": P["roi_rows"]["strata"], "holdout_test": P["roi_rows"]["holdout_test"]}
    rep["completeness"] = {"ok": not cerr, "errors": cerr, "required_holdout_pairs": list(ROI_HOLD_PAIRS),
                           "required_strata": list(ROI_STRATA_REQUIRED), "required_mutants": MUTANTS_BY_Q,
                           "required_q1_checks": {"isurf0": list(Q1_CHECKS[False]), "isurf1": list(Q1_CHECKS[True]),
                                                  "isurf1_deck": Q1_STRICT_DECK}}
    rep["proposed_rows"] = rows
    rep["committed_table_sha256"] = sha(os.path.join(TDIR, "outputs.proposed.json"))
    rep["judged_table_sha256"] = sha(os.path.join(work, "tables_registered", "outputs.proposed.json"))
    strata = {}
    for k, d in roi.items():
        for q, f in d["binary"].items():
            strata.setdefault(q, {})[f"{d['case']}/{d['twin']}"] = {
                "role": d["role"], "n_valid": f["n_valid"], "validity_mask_differs": f["validity_mask_differs"], "nonfinite_valid": f["nonfinite_valid"],
                "identical": f["identical"], "ref_peak": f["ref_peak"], "range_ref": f["range_ref"], "range_cand": f["range_cand"],
                "energetic": f["energetic"], "calm": f["calm"], "strata": f["strata"]}
        for q, t in d["off_grid_table"].items():
            strata.setdefault(q, {}).setdefault(f"{d['case']}/{d['twin']}", {})["off_grid_table"] = t
    rep["strata"] = strata
    rep["holdout_test"] = {k: v for k, v in rt.items()}
    verdict = {}
    for q in ROI_Q:
        r = rows.get(q, {})
        if r.get("status") != "proposed":
            verdict[q] = {"status": r.get("status", "missing")}
            continue
        cap = r["row"]["abs_error_max"]
        hold = {k: rt[k] for k in ROI_HOLD_PAIRS if k in rt}              # exactly the required pairs (completeness gates)
        fields = {f"{v['case']}/{v['twin']}": {fk: fv for fk, fv in v["committed"]["fields"].items() if fk.endswith("." + q) and ".mat." in fk}
                  for v in hold.values()}
        tfields = {f"{v['case']}/{v['twin']}": {fk: fv for fk, fv in v["committed"]["fields"].items() if fk.endswith("." + q) and ".mat." not in fk}
                   for v in hold.values()}
        bin_pass = all(fv["verdict"] == "PASS" for fs in fields.values() for fv in fs.values()) and all(fields.values())
        smax, nstrata = {}, {}
        for pair, sv_ in strata.get(q, {}).items():
            if pair.split("/")[0] in ROI_HOLD and "strata" in sv_:
                nstrata[pair] = sorted(sn for sn in ROI_STRATA_REQUIRED if sn in sv_["strata"])
                for sn, sv in sv_["strata"].items():
                    if "max_abs" in sv and num(sv["max_abs"]["value"]) > num(smax.get(sn, {"value": -1})["value"]):
                        smax[sn] = dict(sv["max_abs"], pair=pair)
        all6 = len(nstrata) == len(ROI_HOLD_PAIRS) and all(len(v) == len(ROI_STRATA_REQUIRED) for v in nstrata.values())
        within = bool(smax) and all(num(v["value"]) <= cap for v in smax.values())
        verdict[q] = {"status": "proposed", "row": {k: r["row"][k] for k in ("class", "rel", "abs_floor", "abs_error_max", "formats")},
                      "committed_rows_reproduced": bool(r.get("committed_rows_reproduced")),
                      "holdout_pairs": sorted(fields), "holdout_binary_judge_pass": bin_pass,
                      "holdout_binary_judge_reasons": {p: {fk: fv["reasons"] for fk, fv in fs.items()} for p, fs in fields.items()},
                      "holdout_formatted_fields": {p: {fk: fv["verdict"] for fk, fv in fs.items()} for p, fs in tfields.items()},
                      "holdout_strata_present": nstrata, "holdout_all_six_strata": all6,
                      "holdout_strata_max_abs": smax, "holdout_strata_within_cap": within,
                      "qualified_binary_scope": bool(not cerr and bin_pass and all6 and within and r.get("committed_rows_reproduced"))}
    rep["verdict"] = verdict
    rep["mutants"] = mu
    fam = {k: [] for k in MUTANT_FAMILIES + TRAP_FAMILIES[:2]}
    for c, d in mu.items():
        for m, e in d["mutants"].items():
            fam[FAMILY_OF[m]].append({"case": c, "mutant": m, "killed": e["killed"], "views": e["views"]})
        q1 = d["q1_exclusion"]
        for k in Q1_CHECKS[False] + Q1_CHECKS[True]:
            if q1.get(k) is not None:
                fam["q1_exclusion"].append({"case": c, "check": k, "ok": q1[k]})
    rep["mutant_families"] = {k: {"n": len(v), "all_killed": bool(v) and all(x.get("killed", x.get("ok")) for x in v),
                                  "committed_view": bool(v) and all("committed" in x.get("views", ["committed"]) for x in v),
                                  "items": v} for k, v in fam.items()}
    rep["not_applicable"] = {c: d.get("not_applicable", {}) for c, d in mu.items() if d.get("not_applicable")}
    ok_f = lambda k: rep["mutant_families"][k]["all_killed"] and rep["mutant_families"][k]["committed_view"]
    rep["mutant_families_killed"] = sum(1 for k in MUTANT_FAMILIES if ok_f(k)) if not cerr else 0
    rep["trap_families_killed"] = {k: ok_f(k) for k in TRAP_FAMILIES[:2]}
    return rep


def jdhs_report(work):
    jd = load_dir(os.path.join(work, "jdhs"))
    rep = OrderedDict()
    rep["what"] = ("same-entry (lockstep iteration 1) and free-run JDHS operands of the serial-savepoint reference and the twins: committed "
                   "convergence_delta budget (since lane m1b-swgcmp-followup = the pre-registered form F_stopc, floor 1e-3 PNUMS(2)), the "
                   "two pre-registered candidate floor forms, the stopping consequence (SWSTPC LCONV recomputed from each path's own "
                   "history, checked against iter.conv), and the actual judge with its negative witnesses on iteration 1")
    rep["preregistration"] = {"file": "tests/tolerances/fresh_twins/preregistration.json", "sha256": sha(PREREG), "rule": P["jdhs_trace"]}
    rep["pairs"] = jd
    summ = {}
    for k, d in jd.items():
        for r in d["records"]:
            if "tables" not in r:
                continue
            for t, tr in r["tables"].items():
                key = "lockstep_same_entry" if t == "state.lockstep" else "freerun"
                s = summ.setdefault(key, {f: {"records": 0, "n_exceed_all": 0, "n_exceed_low": 0, "worst": None} for f in ("committed", "F_jhs_calm", "F_stopc")})
                for f in ("committed", "F_jhs_calm", "F_stopc"):
                    s[f]["records"] += 1
                    s[f]["n_exceed_all"] += tr[f]["all"]["n_exceed"]
                    s[f]["n_exceed_low"] += tr[f]["low_energy"]["n_exceed"]
                    w = tr[f]["all"].get("worst")
                    if w and (s[f]["worst"] is None or num(w["ratio"]) > num(s[f]["worst"]["ratio"])):
                        s[f]["worst"] = dict(w, pair=f"{d['case']}/{d['twin']}", iter=r["iter"])
            st = r.get("stopping")
            if st:
                g = summ.setdefault("stopping", {"records": 0, "n_points_lconv_differs": 0, "n_potential_flips_by_jdhs_error": 0,
                                                  "model_reproduces_iter_conv": True, "max_low_energy_abs_error": 0.0,
                                                  "min_safety_all": None, "min_safety_low_energy": None})
                g["records"] += 1
                g["n_points_lconv_differs"] += st["n_points_lconv_differs"]
                g["n_potential_flips_by_jdhs_error"] += st["n_potential_flips_by_jdhs_error"]
                g["model_reproduces_iter_conv"] = g["model_reproduces_iter_conv"] and all(st["lconv_model_reproduces_iter_conv"].values())
                if st["low_energy_max_abs_error"] is not None:
                    g["max_low_energy_abs_error"] = max(g["max_low_energy_abs_error"], st["low_energy_max_abs_error"])
                for k in ("min_safety_all", "min_safety_low_energy"):
                    if st[k] is not None and (g[k] is None or num(st[k]["margin_over_error"]) < num(g[k]["margin_over_error"])):
                        g[k] = dict(st[k], pair=f"{d['case']}/{d['twin']}", iter=r["iter"])
    pp = {}
    for k, d in jd.items():
        for r in d["records"]:
            if r.get("same_entry") and "tables" in r and "state.lockstep" in r["tables"]:
                t = r["tables"]["state.lockstep"]
                pp[f"{d['case']}/{d['twin']}"] = {
                    "fresh": d["case"] in FRESH, "n_wet": r["n_wet_checked"], "n_low_energy": r["n_low_energy"],
                    "HS_curr_max_wet": r["HS_curr_max_wet"],
                    **{f: {"n_exceed": t[f]["all"]["n_exceed"], "n_exceed_low": t[f]["low_energy"]["n_exceed"],
                           "worst_ratio": (t[f]["all"].get("worst") or {}).get("ratio"),
                           "worst_ixiy": (t[f]["all"].get("worst") or {}).get("ixiy")} for f in ("committed", "F_jhs_calm", "F_stopc")},
                    "lconv_differs": (r.get("stopping") or {}).get("n_points_lconv_differs")}
    summ["per_pair_lockstep_same_entry"] = pp
    summ["fresh_only_lockstep"] = {f: {"n_exceed": sum(v[f]["n_exceed"] for v in pp.values() if v["fresh"]),
                                       "pairs_exceeding": sorted(k for k, v in pp.items() if v["fresh"] and v[f]["n_exceed"])}
                                   for f in ("committed", "F_jhs_calm", "F_stopc")}
    # actual judge + negative witnesses on iteration 1 (committed lockstep row incl. the F_stopc floor)
    jl = {}
    for k, d in jd.items():
        for r in d["records"]:
            if r.get("judge_lockstep"):
                j = r["judge_lockstep"]
                jl[f"{d['case']}/{d['twin']}"] = {"twin_pass": j.get("twin_pass"), "control_pass": j.get("control_pass"),
                                                   "twin_reasons": (j.get("twin") or {}).get("reasons"), "error": j.get("error"),
                                                   "mutants": {m: {"killed": v["killed"], "reasons": (v.get("result") or {}).get("reasons")}
                                                               for m, v in (j.get("mutants") or {}).items()},
                                                   "all_killed": j.get("all_killed")}
    summ["judge_lockstep_iteration1"] = jl
    summ["judge_all_twins_pass"] = bool(jl) and all(v["twin_pass"] and v["control_pass"] for v in jl.values())
    summ["judge_all_mutants_killed"] = bool(jl) and all(v["all_killed"] for v in jl.values())
    summ["judge_mutant_kinds_killed"] = sorted({m for v in jl.values() for m, x in v["mutants"].items() if x["killed"]})
    worst = max([num(s_["F_stopc"]["worst"]["ratio"]) for key in ("lockstep_same_entry", "freerun") for s_ in [summ.get(key)]
                 if s_ and s_["F_stopc"]["worst"]] or [0.0])
    summ["F_stopc_worst_ratio"] = worst
    summ["F_stopc_headroom"] = (1.0 / worst) if worst > 0 else "inf"
    summ["F_stopc_headroom_ge_6p9"] = worst <= 1.0 / 6.9
    rep["summary"] = summ
    return rep


STABLE_DROP = {"utc", "commit", "wall_s", "exe_sha256", "inst_exe_sha256"}


def stable(o):
    if isinstance(o, dict):
        return {k: stable(v) for k, v in o.items() if k not in STABLE_DROP}
    if isinstance(o, list):
        return [stable(v) for v in o]
    return o


def cmd_merge(a):
    roi = roi_report(a.work)
    if roi["completeness"]["errors"]:                  # an incomplete ROI evidence set is never written as a report
        for e in roi["completeness"]["errors"]:
            print(f"[merge] INCOMPLETE ROI evidence: {e}")
        print("[merge] refused: no report written")
        return 1
    reps = {"fresh_replay_report.json": replay_report(a.work), "roi_qualification_evidence.json": roi,
            "jdhs_low_energy_trace.json": jdhs_report(a.work)}
    os.makedirs(a.out, exist_ok=True)
    rc = 0
    for fn, rep in reps.items():
        rep = r9(rep)
        p = os.path.join(a.out, fn)
        with open(p, "w") as f:
            dump(rep, f, 5)                                 # one line per record below depth 5
        msg = f"[merge] {p}: {os.path.getsize(p)} bytes"
        if a.compare:
            q = os.path.join(a.compare, fn)
            same = os.path.exists(q) and stable(load_strict(q)) == stable(load_strict(p))
            msg += f"; reproduces {q}: {same}"
            rc |= 0 if same else 1
        print(msg)
    fr = reps["fresh_replay_report.json"]
    print(f"[merge] parity_all={fr['parity_all']}; merge_ok committed={fr['committed']['merge_ok']} registered={fr['registered']['merge_ok']}; "
          f"tolerance-row failures registered={len(fr['registered']['tolerance_row_failures'])}; "
          f"ROI mutant families killed {reps['roi_qualification_evidence.json']['mutant_families_killed']}/{len(MUTANT_FAMILIES)}")
    return rc


def main(argv=None):
    ap = argparse.ArgumentParser(prog="fresh_twins")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for n in ("register", "replay", "roi", "roitest", "mutants", "jdhs"):
        s = sub.add_parser(n)
        s.add_argument("--runs", required=True)
        s.add_argument("--case", required=True)
        s.add_argument("--work", required=True)
        if n in ("replay", "roi", "roitest", "jdhs"):
            s.add_argument("--twin", required=True, choices=TWINS)
        if n == "jdhs":
            s.add_argument("--lockstep-only", action="store_true")
    for n in ("tables", "derive"):
        sub.add_parser(n).add_argument("--work", required=True)
    m = sub.add_parser("merge")
    m.add_argument("--work", required=True)
    m.add_argument("--out", required=True)
    m.add_argument("--compare")
    a = ap.parse_args(argv)
    return globals()["cmd_" + a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
