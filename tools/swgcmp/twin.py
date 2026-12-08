"""swgcmp twin: replay of every calibration and held-out twin pair under the ACTUAL judge and the PROPOSED tables.

  python -m swgcmp twin census --runs R [--cases a,b] --out tests/tolerances/fixtures.frozen.json [--check]
  python -m swgcmp twin replay --runs R --case C --out C.json [--tables tests/tolerances]
  python -m swgcmp twin merge  --from DIR --out tests/tolerances/replay_report.json [--check-expectations]

  R/<case>-serial            pinned serial oracle (outputs)                     = the reference of every output comparison
  R/<case>-inst/sp.swgsp     serial + savepoints (parity with serial is checked) = the reference of every state comparison
  R/<case>-o0 | -fma         twins: -O0 -g  |  -O2 -mfma -ffp-contract=fast (same REAL*4 arithmetic, other rounding)
  R/<case>-o0i | -fmai       the twins with savepoints (state after every iteration)

What changed against the m0-oracle twin tool (critic review L0070, docs/consortium/tolerances_review_astra.md):
  * the tool no longer derives numbers; it REPLAYS the pairs through `compare` with the three tables
    (outputs / state.freerun on all common iterations / state.lockstep on iteration 1) and lists EVERY failed field
    with its reasons and the location of the worst value.  Nothing is skipped: the delivered hot.AC2, the typed VTK
    arrays, the spectral and nest-boundary files (parsed, typed by the deck) are fields like any other;
  * a strict-diagnostic fixture (ring) is judged by identical words and its tolerance view stays listed;
  * `census` freezes, from the serial oracle alone, what a rule may depend on per fixture: effective options, the
    field manifest (name | quantity | format) and the energy-mask threshold Hmin_m = sqrt(0.001) * max(valid Hsig_ref).
The twins perturb compiler ordering and FMA contraction only.  A pair that fails here is EVIDENCE for the review of a
PROPOSED row (or of an exact default), never a reason to change a number after the fact.

Parity and identity (critic review 2026-12-06, finding 7): every pair document carries BOTH parity attestations
(`inst_outputs_equal_serial`: the savepoint reference delivers the serial outputs; and
`savepoint_twin_outputs_equal_pristine_twin`), the identity of the judge (swgcmp + swgio readers), the table hashes
and the identity of its four runs (case and deck hash of run.json, executable).  `merge` refuses to write a report
unless all 28 pairs are present, both attestations hold for EVERY pair, the runs are of the registered deck of their
case, the serial executable is the pin (cmake/oracle_pin.txt), serial / inst are the same builds in both pairs of a
case, and judge and tables are the ones of the merging tree.  The outer run records of a pair document (what the
report publishes) must agree with the inner identities (what was replayed) in case, variant, deck and executable,
carry a real executable hash and status ok, and several documents of one case must record the same runs (critic
review 2026-12-06, pass 2, finding 7); `--compare` includes the published serial identity.
"""
import argparse
import hashlib
import json
import math
import os
import re
import sys
import time

import numpy as np

from .api import commit, comparator_identity, compare_paths, field_manifest, load_tolerances
from .core import hsig_ref_max
from .deck import case_deck, case_deck_sha256
from .loaders import load
from .strictjson import finite_json, load_strict, loads_strict, num

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
CALIBRATION = ["refrac", "shoal01", "shoal02", "slancur", "haringvliet01", "haringvliet03", "f32harin", "canairy_parent"]
HELD_OUT = ["shoal03", "shoal04", "ring", "haringvliet02", "haringvliet04", "canairy_nest"]
# the nine fresh untouched m1b-fixtures decks (lane m1b-roi-ratify, tests/tolerances/fresh_twins/preregistration.json), registered
# by the same serial-only census rule (lane m1b-swgcmp-followup); the two ROI holdouts never derive a number
FRESH_ROI_HOLDOUT = ["m1b_roi_surfspot_a", "m1b_roi_surfspot_b"]
FRESH_UNTOUCHED = ["m1b_sbot", "m1b_surf", "m1b_spherical", "m1b_wind_cap", "m1b_wcap_calm", "m1b_nl_triad", "m1b_nl_triad_lta"]
FRESH = FRESH_ROI_HOLDOUT + FRESH_UNTOUCHED
REGISTERED = CALIBRATION + HELD_OUT + FRESH                        # every fixture of fixtures.frozen.json, in file order
TWINS = (("o0", "o0i"), ("fma", "fmai"))                         # (pristine twin: outputs, savepoint twin: state)
TABLES = (("outputs", "outputs.proposed.json"), ("state.freerun", "state.freerun.proposed.json"),
          ("state.lockstep", "state.lockstep.proposed.json"))
LOCKSTEP_ONLY = r"^[^\[]*$|\[iter=1[,\]]"                        # static records + iteration 1 of the first solve
VOLATILE = ("PRINT", "swaninit", "norm_end", "Errfile")
HMIN_RULE = "sqrt(0.001) * max(valid Hsig_ref) over every delivered Hsig field (quantity 10) of the pinned serial reference"
_EV_KEYS = ("value", "loc", "point", "ix", "iy", "ref", "cand", "abs_error", "budget", "stored", "evaluated", "expected", "curr", "prev",
            "cand_min", "cand_max", "min", "max", "ref_bin", "cand_bin", "ref_branch", "cand_branch", "bins_apart", "n_other_bin",
            "n_out_of_range", "n_points_nonzero_in_candidate", "max_abs", "n_ref", "n_cand", "n_mask_mismatch", "n_compared", "first_diff",
            "n_unwitnessed_differing", "n_unwitnessed", "n_witnessed", "n_inconsistent_with_own_witness", "n_branch_differs", "first",
            "first_index", "first_branch", "n_differing", "n_one_last_digit", "why", "reference", "candidate", "field",
            "n_ambiguous", "n_ambiguous_identical", "n_ambiguous_unresolved", "tie_margin_roundoff",
            "ff_ref", "limit_deg", "abs_deg", "n_vanishing", "n_no_reference_direction", "cand_raw_max_lower", "cand_raw_min_upper",
            "floor", "dhabs", "n_excluded_by_mask")


def runinfo(d):
    p = os.path.join(d, "run.json")
    if not os.path.exists(p):
        return None
    r = load_strict(p)
    return {"status": r["status"], "exit_code": r["exit_code"], "iterations": r["iterations"], "exe_sha256": r["exe_sha256"],
            "deck_sha256": r.get("deck_sha256"), "wall_s": r["wall_s"], "case": r.get("case"), "variant": r.get("variant")}


def outputs_equal(a, b):
    """True iff two run directories delivered byte-identical output files (run.json hashes)."""
    ra, rb = (load_strict(os.path.join(x, "run.json"))["outputs"] for x in (a, b))
    strip = lambda o: {f: v["sha256"] for f, v in o.items() if f not in VOLATILE and not f.endswith(".swgsp")}
    return strip(ra) == strip(rb)


# ------------------------------------------------------------------------------------------------------------ census
def census_case(rundir, case):
    ds, info = load(rundir)
    deck = case_deck(case)
    top, n_fields, n_valid = hsig_ref_max(ds)
    manifest, msha = field_manifest(ds)
    role = ("calibration" if case in CALIBRATION else "fresh-roi-holdout" if case in FRESH_ROI_HOLDOUT else
            "fresh-untouched" if case in FRESH_UNTOUCHED else "held-out")
    return {"role": role,
            "effective_options": dict(deck.effective_options()) if deck is not None else None,
            "Hsig_fields": n_fields, "Hsig_valid_values": n_valid, "Hsig_ref_max": top,
            "Hmin_m": None if top is None else math.sqrt(0.001) * top,
            "oracle_exe_sha256": info.get("exe_sha256"), "deck_sha256": load_strict(os.path.join(rundir, "run.json")).get("deck_sha256"),
            "iterations": info.get("iterations"), "n_fields": len(manifest), "n_typed_fields": sum(1 for f in ds.values() if "quantity" in f.meta),
            "field_manifest_sha256": msha, "field_manifest": manifest}


def census(a):
    cases = a.cases.split(",") if a.cases else CALIBRATION + HELD_OUT
    have = load_strict(a.out) if os.path.exists(a.out) else None
    fx = {}
    for c in cases:
        fx[c] = census_case(os.path.join(a.runs, f"{c}-serial"), c)
        print(f"[census] {c:15s} Hsig_ref_max={fx[c]['Hsig_ref_max']} Hmin_m={fx[c]['Hmin_m']} fields={fx[c]['n_fields']} "
              f"typed={fx[c]['n_typed_fields']}", flush=True)
    if a.check:                                      # the regenerated oracle must reproduce the frozen registration exactly
        bad = [c for c in cases if have is None or have["fixtures"].get(c) != fx[c]]
        print(f"[census] check against {a.out}: {len(cases) - len(bad)}/{len(cases)} identical" + (f"; DIFFERS: {bad}" if bad else ""))
        return 1 if bad else 0
    doc = {"what": "frozen per-fixture registration from the pinned serial oracle (never from a candidate): effective options, "
                   "field manifest and the reference-only energy-mask threshold",
           "Hmin_m_rule": HMIN_RULE, "tool": "python -m swgcmp twin census", "fixtures": dict((have or {}).get("fixtures", {}), **fx)}
    doc["fixtures"] = {c: doc["fixtures"][c] for c in REGISTERED if c in doc["fixtures"]}
    with open(a.out, "w") as f:
        json.dump(doc, f, indent=1)
        f.write("\n")
    return 0


# ------------------------------------------------------------------------------------------------------------ replay
def evidence(r, reasons):
    """Where and how much, per reason of a failed field."""
    g, cd, pk, circ = r.get("integrated", {}), r.get("convergence_delta", {}), r.get("peak", {}), r.get("circular", {})
    pick = lambda d: {k: d[k] for k in _EV_KEYS if k in d} if isinstance(d, dict) else None
    pkx = pk if pk else circ.get("peak_index", {})
    src = {"rel": r.get("max_rel_energetic") if r.get("class") != "peak_fit" else pk.get("max_rel_fit"),
           "calm": r.get("max_calm_over_allowed") or r.get("max_calm_abs_over_peak"),
           "abs-error-max": r.get("max_abs_judged"), "abs": r.get("max_abs_judged"), "bounded": r.get("max_over_allowed"),
           "differs": r.get("max_abs") or r, "differs(strict-diagnostic)": r.get("max_abs") or r, "zero-peak": r.get("max_abs"),
           "circular": circ, "angle-range": r.get("range"), "no-compared-points": circ or r.get("energy_mask"),
           "unwitnessed-direction": circ.get("resultant"), "vanishing-resultant": circ.get("vanishing"),
           "peak-index": pkx, "peak-witness-missing": dict(pkx.get("witness", {}), **{k: pkx[k] for k in ("n_unwitnessed", "n_unwitnessed_differing") if k in pkx}),
           "peak-witness-inconsistent": pkx.get("candidate"), "reference-witness-inconsistent": pkx.get("reference"),
           "peak-ambiguous": pkx.get("ambiguous") or {"why": "no ambiguity evaluation (fail closed)"},
           "peak-value": pk.get("max_value_ulp32") or pk.get("max_value_ulp32_bin"),
           "peak-branch": pk.get("first_branch"), "needs-binary-evidence": r.get("text_quantum"), "print-format": r.get("print_formats"),
           "m0_rel": g.get("m0_rel"), "m0_calm_abs_frac": g.get("m0_calm_abs_over_peak"), "action_rel": g.get("action_rel"),
           "dir_deg": g.get("mean_dir_deg"), "point_energy_l1_rel_max": g.get("point_energy_l1_rel"),
           "zero-point": r.get("zero_points"), "negative-action": r.get("negative_action"),
           "delta": cd.get("max_error_over_budget"), "update-inconsistent": cd.get("candidate", {}).get("first"),
           "reference-history-inconsistent": cd.get("reference", {}).get("first"), "bounds": r.get("bounds"),
           "fill-mask": r.get("exception_fill"), "validity-mask": r.get("exception_values")}
    return {why: pick(src.get(why)) for why in reasons}


def utilisation(r):
    """The judged metrics of a non-identical field (how much of each limit a pair uses; for the envelope accounting)."""
    V = lambda d: d.get("value") if isinstance(d, dict) else None
    g, cd, pk = r.get("integrated", {}), r.get("convergence_delta", {}), r.get("peak", {})
    u = {"rel": V(r.get("max_rel_energetic")), "abs_calm_frac": V(r.get("max_calm_abs_over_peak")), "abs": V(r.get("max_abs_judged") or r.get("max_abs")),
         "calm_over_allowed": V(r.get("max_calm_over_allowed")), "over_allowed": V(r.get("max_over_allowed")),
         "m0_rel": V(g.get("m0_rel")), "m0_calm_abs_frac": V(g.get("m0_calm_abs_over_peak")), "action_rel": V(g.get("action_rel")),
         "dir_deg": V(g.get("mean_dir_deg")), "point_energy_l1_rel": V(g.get("point_energy_l1_rel")),
         "circular": r.get("circular", {}).get("value"), "delta_over_budget": V(cd.get("max_error_over_budget")),
         "value_ulp32": V(pk.get("max_value_ulp32") or pk.get("max_value_ulp32_bin")), "rel_fit": V(pk.get("max_rel_fit"))}
    return {k: v for k, v in u.items() if v is not None}


def slim(doc, tol):
    """What the report in git keeps of one comparison: every failed field with reasons and location, the judged
    metrics of every differing field (per table row), the excluded counts and the admission."""
    failed, rows, view = [], {}, []
    for r in doc["results"]:
        if r["verdict"] == "FAIL":
            failed.append({"field": r["field"], "class": r["class"], "reasons": r.get("reasons", []), "at": evidence(r, r.get("reasons", []))})
        tv = r.get("tolerance_view")
        if tv and tv["verdict"] == "FAIL":
            view.append({"field": r["field"], "class": r["class"], "reasons": tv["reasons"], "at": evidence(r, tv["reasons"])})
        if not r.get("identical"):
            row = tol.lookup(r["field"]).get("match", "(default: exact)")
            if row == "(default: exact)":
                row += " " + (r.get("format", "") + ":" if r.get("format") else "") + re.sub(r"\[[^\]]*\]", "[]", r["field"]).split(".", 1 if r["field"].startswith(("iter.", "sweep.", "solve.", "hot.", "visit")) else -1)[-1]
            d = rows.setdefault(row, {"n_differing": 0, "n_failed": 0, "max": {}})
            d["n_differing"] += 1
            d["n_failed"] += r["verdict"] == "FAIL" or bool(tv and tv["verdict"] == "FAIL")
            for k, v in utilisation(r).items():
                if v >= d["max"].get(k, {"value": -1})["value"]:
                    d["max"][k] = {"value": v, "field": r["field"]}
    other = [x for x in doc["fail_reasons"] if not any(x.startswith(f["field"] + ": ") for f in failed)]
    out = {"verdict": doc["verdict"], "fields_compared": doc["fields_compared"], "fields_identical": doc["fields_identical"],
           "fields_failed": doc["fields_failed"], "missing_in_candidate": len(doc["missing_in_candidate"]),
           "extra_in_candidate": len(doc["extra_in_candidate"]), "other_fail_reasons": other[:20],
           "pending_fields": len(doc.get("pending_fields", [])), "masked_undefined": doc.get("masked_undefined"),
           "masked_exception_fill": doc.get("masked_exception_fill"), "masked_exception_values": doc.get("masked_exception_values"),
           "prod_admissible": doc.get("prod_admission", {}).get("admissible"), "failed": failed, "rows_differing": rows}
    if "strict_diagnostic" in doc:
        sd = doc["strict_diagnostic"]
        out["strict_diagnostic"] = {"class": sd["class"], "effective_options": sd["effective_options"],
                                    "tolerance_view": {"verdict": sd["tolerance_view"]["verdict"], "fields_failed": len(view), "failed": view}}
    return out


def replay_case(runs, case, tables, only_twin=None):
    P = lambda v: os.path.join(runs, f"{case}-{v}")
    tol = {name: load_tolerances(os.path.join(tables, fn)) for name, fn in TABLES}
    entry = {"case": case, "group": "calibration" if case in CALIBRATION else "held-out",
             "runs": {v: runinfo(P(v)) for v in ("serial", "inst", "o0", "o0i", "fma", "fmai")}, "twins": {}}
    entry["inst_outputs_equal_serial"] = bool(entry["runs"]["serial"] and entry["runs"]["inst"]) and outputs_equal(P("serial"), P("inst"))
    ident = {"comparator": comparator_identity(), "tables": {name: tol[name].source["sha256"] for name, _ in TABLES}}
    sp = os.path.join(P("inst"), "sp.swgsp")
    for tw, itw in TWINS:
        if only_twin and tw != only_twin:
            continue
        t0 = time.time()
        if entry["runs"][tw] is None or entry["runs"][itw] is None or entry["runs"]["serial"] is None or entry["runs"]["inst"] is None:
            entry["twins"][tw] = {"twin_run_ok": False, "note": "run directory missing: pair NOT replayed"}
            print(f"[replay] {case:15s} {tw:4s} NOT REPLAYED (run directory missing)", flush=True)
            continue
        t = {"iterations": [entry["runs"]["serial"]["iterations"], entry["runs"][itw]["iterations"]],
             "twin_run_ok": entry["runs"][tw]["status"] == "ok" and entry["runs"][itw]["status"] == "ok",
             "inst_outputs_equal_serial": entry["inst_outputs_equal_serial"],       # both attestations, per pair
             "savepoint_twin_outputs_equal_pristine_twin": outputs_equal(P(tw), P(itw)),
             "identity": dict(ident, runs={v: {k: entry["runs"][v][k] for k in ("case", "variant", "deck_sha256", "exe_sha256")}
                                           for v in ("serial", "inst", tw, itw)})}
        spt = os.path.join(P(itw), "sp.swgsp")
        t["outputs"] = slim(compare_paths(P("serial"), P(tw), tol["outputs"], case=case), tol["outputs"])
        t["state.freerun"] = slim(compare_paths(sp, spt, tol["state.freerun"], case=case), tol["state.freerun"])
        t["state.lockstep"] = slim(compare_paths(sp, spt, tol["state.lockstep"], only=LOCKSTEP_ONLY, case=case), tol["state.lockstep"])
        t["wall_s"] = round(time.time() - t0, 1)
        entry["twins"][tw] = t
        print(f"[replay] {case:15s} {tw:4s} iters {t['iterations']} | " + " | ".join(
            f"{k}: {t[k]['verdict']} {t[k]['fields_failed']}/{t[k]['fields_compared']} failed, {t[k]['fields_identical']} identical"
            for k, _ in TABLES) + f" | {t['wall_s']} s", flush=True)
    return entry


def dump(obj, f, depth=7):
    """JSON with one line per record below `depth` (every failed field of the report is one line)."""
    def rec(o, d):
        ind = " " * d
        if d >= depth or not isinstance(o, (dict, list)) or not o:
            return json.dumps(o)
        if isinstance(o, dict):
            return "{\n" + ",\n".join(f"{ind} {json.dumps(k)}: {rec(v, d + 1)}" for k, v in o.items()) + f"\n{ind}}}"
        return "[\n" + ",\n".join(f"{ind} {rec(v, d + 1)}" for v in o) + f"\n{ind}]"
    f.write(rec(obj, 0) + "\n")


# ------------------------------------------------------------------------------------------------------------- merge
def pin_exe(root=ROOT):
    try:
        return next(l.split(":", 1)[1].strip() for l in open(os.path.join(root, "cmake", "oracle_pin.txt")) if l.startswith("exe_sha256:"))
    except (OSError, StopIteration):
        return None


def merge_errors(files, tables, expected=None):
    """Why the pair documents may NOT be merged into a report (empty = they may).  files: [(name, document)]."""
    expected = expected if expected is not None else CALIBRATION + HELD_OUT
    errs, seen, builds, runs_by_case = [], {}, {}, {}
    now = {"comparator": comparator_identity(),
           "tables": {name: hashlib.sha256(open(os.path.join(tables, fn), "rb").read()).hexdigest() for name, fn in TABLES}}
    pin = pin_exe()
    if pin is None:
        errs.append("cmake/oracle_pin.txt: no exe_sha256 (the serial reference cannot be identified)")
    for fn, e in files:
        c = e.get("case")
        if c not in expected:
            errs.append(f"{fn}: case {c!r} is not an expected case")
            continue
        reg = case_deck_sha256(c)
        for tw, t in e.get("twins", {}).items():
            pair = f"{c}/{tw}"
            if pair in seen:
                errs.append(f"{pair}: delivered twice ({seen[pair]}, {fn})")
                continue
            seen[pair] = fn
            if "outputs" not in t:
                errs.append(f"{pair}: not replayed ({t.get('note', 'no comparison')})")
                continue
            if t.get("inst_outputs_equal_serial") is not True or e.get("inst_outputs_equal_serial") is not True:
                errs.append(f"{pair}: reference parity not attested (inst_outputs_equal_serial is not true): the savepoint reference "
                            f"is not the serial oracle")
            if t.get("savepoint_twin_outputs_equal_pristine_twin") is not True:
                errs.append(f"{pair}: twin parity not attested (savepoint_twin_outputs_equal_pristine_twin is not true)")
            if t.get("twin_run_ok") is not True:
                errs.append(f"{pair}: a twin run did not end normally")
            idn = t.get("identity") or {}
            if idn.get("comparator") != now["comparator"]:
                errs.append(f"{pair}: replayed by another judge than the merging one (comparator identity)")
            if idn.get("tables") != now["tables"]:
                errs.append(f"{pair}: replayed under other tables than the merging ones")
            runs = idn.get("runs") or {}
            want = ("serial", "inst", tw, dict(TWINS).get(tw))
            if sorted(runs) != sorted(want):
                errs.append(f"{pair}: run identities missing ({sorted(runs)})")
                continue
            for v in want:
                r = runs[v]
                if r.get("case") != c or r.get("variant") != v:
                    errs.append(f"{pair}: run {v} is of case {r.get('case')!r} / variant {r.get('variant')!r}")
                if reg is None or r.get("deck_sha256") != reg:
                    errs.append(f"{pair}: run {v} is not of the registered deck of case '{c}'")
            if pin is not None and runs["serial"].get("exe_sha256") != pin:
                errs.append(f"{pair}: the serial reference is not the pinned oracle executable")
            for v in want:                                   # one build per variant over the whole replay
                x = builds.setdefault(v, runs[v].get("exe_sha256"))
                if x != runs[v].get("exe_sha256") or not x:
                    errs.append(f"{pair}: run {v} is of another build than the other pairs")
            if len({runs[v].get("exe_sha256") for v in want}) != 4:
                errs.append(f"{pair}: the four runs are not four different builds")
            # outer record (`runs` of the pair document: what the report publishes) == inner identity (what was
            # replayed); critic review 2026-12-06, pass 2, finding 7: a contradictory outer hash was merged and published
            outer = e.get("runs") or {}
            for v in want:
                o = outer.get(v)
                if not isinstance(o, dict):
                    errs.append(f"{pair}: run {v} has no outer record in the pair document")
                    continue
                for k in ("case", "variant", "deck_sha256", "exe_sha256"):
                    if o.get(k) != runs[v].get(k):
                        errs.append(f"{pair}: outer and inner identity of run {v} disagree in {k} "
                                    f"({str(o.get(k))[:16]!r} vs {str(runs[v].get(k))[:16]!r})")
                x = str(o.get("exe_sha256") or "")
                if not re.match(r"^[0-9a-f]{64}$", x) or set(x) == {"0"}:
                    errs.append(f"{pair}: run {v} records no executable identity (exe_sha256 {x[:16]!r})")
                if o.get("status") != "ok":
                    errs.append(f"{pair}: run {v} did not end normally (status {o.get('status')!r})")
            if pin is not None and (outer.get("serial") or {}).get("exe_sha256") != pin:
                errs.append(f"{pair}: the published serial reference is not the pinned oracle executable")
            if isinstance(outer.get("serial"), dict) and isinstance(outer.get(dict(TWINS).get(tw)), dict) and \
                    t.get("iterations") != [outer["serial"].get("iterations"), outer[dict(TWINS)[tw]].get("iterations")]:
                errs.append(f"{pair}: the iterations of the pair disagree with its outer run records")
        prev = runs_by_case.setdefault(c, {})                 # several documents of one case: the same run records
        for v, o in (e.get("runs") or {}).items():
            if o is None:
                continue
            if v in prev and prev[v] != o:
                errs.append(f"{c}: run {v} is recorded differently in two pair documents ({fn})")
            prev.setdefault(v, o)
    for c in expected:
        for tw, _ in TWINS:
            if f"{c}/{tw}" not in seen:
                errs.append(f"{c}/{tw}: pair missing")
    return errs


def merge(a):
    got, files = {}, []
    for fn in sorted(os.listdir(a.source)):
        if fn.endswith(".json"):
            e = load_strict(os.path.join(a.source, fn))
            if "case" in e and "twins" in e:                # one file per case, or one per (case, twin)
                files.append((fn, e))
    errs = merge_errors(files, a.tables)
    if errs:                                                # parity, identity or completeness: no report is written
        print(f"[twin] merge REFUSED: {len(errs)} error(s)")
        for x in errs[:60]:
            print("   ", x)
        return 1
    for fn, e in files:
        if e["case"] in got:
            got[e["case"]]["twins"].update(e["twins"])
            got[e["case"]]["runs"].update({k: v for k, v in e["runs"].items() if v is not None})
            got[e["case"]]["inst_outputs_equal_serial"] = got[e["case"]]["inst_outputs_equal_serial"] and e["inst_outputs_equal_serial"]
        else:
            got[e["case"]] = e
    for e in got.values():
        e["twins"] = {tw: e["twins"][tw] for tw, _ in TWINS if tw in e["twins"]}
    cases = {c: got[c] for c in CALIBRATION + HELD_OUT if c in got}
    tdir = a.tables
    rep = {"tool": "swgcmp twin (replay under the actual judge)", "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "commit": commit(),
           "comparator": comparator_identity(),
           "tables": {name: {"file": "tests/tolerances/" + fn, "sha256": hashlib.sha256(open(os.path.join(tdir, fn), "rb").read()).hexdigest(),
                             "status": load_strict(os.path.join(tdir, fn))["status"]} for name, fn in TABLES},
           "twins": {"o0": "-O0 -g (REAL*4)", "fma": "-O2 -mfma -ffp-contract=fast (REAL*4)"},
           "calibration_cases": CALIBRATION, "held_out_cases": HELD_OUT, "cases_replayed": len(cases), "pairs_replayed": 2 * len(cases)}
    summary, env, nfail = {}, {}, 0
    for name, _ in TABLES:
        s = {"PASS": [], "FAIL": [], "strict_diagnostic": []}
        for c, e in cases.items():
            for tw, t in e["twins"].items():
                if name not in t:
                    continue
                s[t[name]["verdict"]].append(f"{c}/{tw}")
                nfail += len(t[name]["failed"])
                if "strict_diagnostic" in t[name]:
                    s["strict_diagnostic"].append(f"{c}/{tw}")
                for row, d in t[name]["rows_differing"].items():
                    g = env.setdefault(name, {}).setdefault(row, {}).setdefault(e["group"], {"n_differing": 0, "n_failed": 0, "max": {}})
                    g["n_differing"] += d["n_differing"]; g["n_failed"] += d["n_failed"]
                    for k, v in d["max"].items():
                        if num(v["value"]) >= num(g["max"].get(k, {"value": -1})["value"]):
                            g["max"][k] = dict(v, pair=f"{c}/{tw}")
        summary[name] = {"n_pass": len(s["PASS"]), "n_fail": len(s["FAIL"]), **s}
    rep["summary"] = summary
    rep["failed_fields_listed"] = nfail
    # ---- which rule failed: a PROPOSED tolerance row, a pending row, an explicit exact row or the exact default
    tolm = {name: load_tolerances(os.path.join(tdir, fn)) for name, fn in TABLES}
    by_row, tol_fail = {}, {}
    for name, _ in TABLES:
        for c, e in cases.items():
            for tw, t in e["twins"].items():
                if name not in t:
                    continue
                diag = "strict_diagnostic" in t[name]
                for f in (t[name]["strict_diagnostic"]["tolerance_view"]["failed"] if diag else t[name]["failed"]):
                    row = tolm[name].lookup(f["field"])
                    kind = ("exact-default" if "match" not in row else "pending-row" if row.get("qualification") == "pending"
                            else "exact-row" if row["class"] == "exact" else "tolerance-row")
                    key = row.get("match", "(default: exact) " + re.sub(r"\[[^\]]*\]", "[]", f["field"]).rsplit(".", 1)[-1])
                    d = by_row.setdefault(name, {}).setdefault(key, {"rule": kind, "class": row.get("class", "exact"), "n_failed_fields": 0,
                                                                      "pairs": [], "reasons": {}})
                    d["n_failed_fields"] += 1
                    if f"{c}/{tw}" not in d["pairs"]:
                        d["pairs"].append(f"{c}/{tw}")
                    for why in f["reasons"]:
                        d["reasons"][why] = d["reasons"].get(why, 0) + 1
                    if kind == "tolerance-row":
                        x = tol_fail.setdefault(name, {}).setdefault(f"{c}/{tw}", {"group": e["group"], "strict_diagnostic": diag, "rows": {}})
                        x["rows"].setdefault(key, [])
                        x["rows"][key] = sorted(set(x["rows"][key]) | set(f["reasons"]))
    rep["failed_by_rule"] = by_row
    rep["pairs_failing_a_tolerance_row"] = tol_fail
    rep["reading"] = ("a pair FAILS a table when any field fails; `failed_by_rule` says under which rule: `tolerance-row` = a PROPOSED "
                      "non-exact row was exceeded (for a strict-diagnostic fixture: in its tolerance view), `exact-default` / `exact-row` / "
                      "`pending-row` = the twin differs in a field that has no calibrated rule and is therefore compared exactly")
    pairs = [(c, tw, t) for c, e in cases.items() for tw, t in e["twins"].items()]
    rep["pairs_not_replayed"] = sorted(f"{c}/{tw}" for c, tw, t in pairs if "outputs" not in t)
    pairs = [x for x in pairs if "outputs" in x[2]]
    rep["pairs_replayed"] = len(pairs)
    rep["convergence_flips"] = sorted(f"{c}/{tw}" for c, tw, t in pairs if t["iterations"][0] != t["iterations"][1])
    rep["twin_runs_failed"] = sorted(f"{c}/{tw}" for c, tw, t in pairs if not t["twin_run_ok"])
    rep["savepoints_neutral"] = all(e["inst_outputs_equal_serial"] is True for e in cases.values()) and \
        all(t["inst_outputs_equal_serial"] is True and t["savepoint_twin_outputs_equal_pristine_twin"] is True for _, _, t in pairs)
    rep["parity"] = {"pairs": len(pairs), "inst_outputs_equal_serial": sum(1 for _, _, t in pairs if t["inst_outputs_equal_serial"] is True),
                     "savepoint_twin_outputs_equal_pristine_twin": sum(1 for _, _, t in pairs if t["savepoint_twin_outputs_equal_pristine_twin"] is True),
                     "serial_exe_sha256": pin_exe(), "rule": "merge refuses unless both attestations hold for every pair"}
    # ---- regression expectations, registered before the replay was run (docs/consortium/tolerances_review_astra.md + the
    #      calibration evidence of lane m0-oracle); a missing case leaves its expectation unevaluated (None)
    ev = load_strict(os.path.join(tdir, "twin_report.json"))
    exp = {}
    ident = [p for p in ev["state_identical_to_serial"] if p.split("/")[1] in ("o0", "fma") and p.split("/")[0] in cases
             and "outputs" in cases[p.split("/")[0]]["twins"][p.split("/")[1]]]
    exp["pairs_identical_in_m0_oracle_pass_every_table"] = {
        "pairs": ident, "ok": all(cases[p.split("/")[0]]["twins"][p.split("/")[1]][n]["verdict"] == "PASS" for p in ident for n, _ in TABLES) if ident else None}
    if "ring" in cases and all("outputs" in t for t in cases["ring"]["twins"].values()):
        r = cases["ring"]["twins"]
        o = r["fma"]["outputs"]
        view = {f["field"]: f for f in o.get("strict_diagnostic", {}).get("tolerance_view", {}).get("failed", [])}
        hot = view.get("hot.AC2")
        calm = (hot or {}).get("at", {}).get("calm") or {}
        exp["ring_is_strict_diagnostic_under_every_table"] = {"ok": all("strict_diagnostic" in r[tw][n] and r[tw][n]["prod_admissible"] is False
                                                                       for tw in r for n, _ in TABLES)}
        exp["ring_fma_delivered_hot_AC2_exceedance_is_listed"] = {
            "review": "[M] ring's delivered hot.AC2 abs_calm_frac = 0.0002404 exceeds 0.0001 and was skipped by twin.py:428-432",
            "listed": hot is not None, "reasons": (hot or {}).get("reasons"), "abs_calm_frac": calm.get("value"), "at": calm.get("loc"),
            "ok": bool(hot is not None and "calm" in hot["reasons"] and calm.get("value") is not None and abs(calm["value"] - 0.0002404) < 5e-8)}
        exp["ring_fma_fails_strictly_on_hot_AC2"] = {"ok": any(f["field"] == "hot.AC2" for f in o["failed"])}
    typed = {}
    for c, e in cases.items():
        for tw, t in e["twins"].items():
            for row, d in t.get("outputs", {}).get("rows_differing", {}).items():
                for fmt in ("vtk-float32", "swan-spectral-1d", "swan-spectral-2d"):
                    if fmt in row or any(fmt in str(v.get("field")) for v in d["max"].values()):
                        typed.setdefault(fmt, []).append(f"{c}/{tw}: {row}")
    rep["parsed_vtk_and_spectral_fields_differing"] = typed
    rep["expectations"] = exp
    rep["expectations_ok"] = all(v["ok"] is not False for v in exp.values())
    rep["envelope_by_row"] = env
    rep["cases"] = cases
    # the report keeps every failed field (one line each); per-pair row maxima stay in the per-case files, their envelope
    # over the pairs is `envelope_by_row`; numbers are written with 9 significant digits
    for e in cases.values():
        for t in e["twins"].values():
            for name, _ in TABLES:
                if name in t:
                    t[name]["rows_differing"] = {row: {"n_differing": d["n_differing"], "n_failed": d["n_failed"]}
                                                 for row, d in t[name]["rows_differing"].items()}

    def r9(o):
        if isinstance(o, float):
            return float(f"{o:.9g}") if math.isfinite(o) else finite_json(o)      # strict readers reject bare Infinity / NaN
        if isinstance(o, dict):
            return {k: r9(v) for k, v in o.items()}
        if isinstance(o, list):
            return [r9(v) for v in o]
        return o
    rep = r9(rep)
    with open(a.out, "w") as f:
        dump(rep, f)
    for name, _ in TABLES:
        s = summary[name]
        print(f"[twin] {name:15s} pairs PASS {s['n_pass']} FAIL {s['n_fail']} (strict diagnostic: {len(s['strict_diagnostic'])})")
    print(f"[twin] report {a.out}: {len(cases)} cases, {2 * len(cases)} pairs, {nfail} failed fields listed; flips {rep['convergence_flips']}; "
          f"expectations_ok={rep['expectations_ok']}")
    if a.compare:                                    # the report in git must be this replay (volatile fields aside)
        def stable(r):
            r = loads_strict(json.dumps({k: r.get(k) for k in ("comparator", "tables", "summary", "failed_fields_listed", "convergence_flips",
                                                             "expectations", "envelope_by_row", "failed_by_rule", "parity", "savepoints_neutral",
                                                             "pairs_failing_a_tolerance_row", "cases")}))
            for e in (r["cases"] or {}).values():
                e["runs"] = {v: (i and dict({"status": i["status"], "iterations": i["iterations"]},
                                            **({k: i.get(k) for k in ("case", "variant", "deck_sha256", "exe_sha256")} if v == "serial" else
                                               {k: i.get(k) for k in ("case", "variant", "deck_sha256")})))
                             for v, i in e["runs"].items()}
                for t in e["twins"].values():
                    t.pop("wall_s", None)
                    for v, i in (t.get("identity") or {}).get("runs", {}).items():   # -g twins embed the build path: only the
                        if v != "serial":                                            # serial executable (the pin) is comparable
                            i.pop("exe_sha256", None)
            return r
        same = os.path.exists(a.compare) and stable(load_strict(a.compare)) == stable(rep)
        print(f"[twin] report in git ({a.compare}) reproduced: {same}")
        if not same:
            return 1
    if a.check_expectations and (not rep["expectations_ok"] or len(cases) != len(CALIBRATION + HELD_OUT) or rep["twin_runs_failed"]
                                 or rep["pairs_not_replayed"] or len(exp) != 4
                                 or not rep["savepoints_neutral"]):
        return 1
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(prog="swgcmp twin")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("census")
    c.add_argument("--runs", required=True); c.add_argument("--cases"); c.add_argument("--out", required=True)
    c.add_argument("--check", action="store_true")
    r = sub.add_parser("replay")
    r.add_argument("--runs", required=True); r.add_argument("--case", required=True); r.add_argument("--out", required=True)
    r.add_argument("--tables", default=os.path.join(ROOT, "tests", "tolerances")); r.add_argument("--twin", choices=[t for t, _ in TWINS])
    m = sub.add_parser("merge")
    m.add_argument("--from", dest="source", required=True); m.add_argument("--out", required=True)
    m.add_argument("--tables", default=os.path.join(ROOT, "tests", "tolerances"))
    m.add_argument("--check-expectations", action="store_true")
    m.add_argument("--compare", help="a replay report (the one in git): exit 1 unless this replay reproduces it")
    a = ap.parse_args(argv)
    if a.cmd == "census":
        return census(a)
    if a.cmd == "merge":
        return merge(a)
    e = replay_case(a.runs, a.case, a.tables, a.twin)
    with open(a.out, "w") as f:
        json.dump(finite_json(e), f, indent=1, allow_nan=False)
        f.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
