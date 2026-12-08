"""swgcmp twin (calibration form, used by scripts/gate_m0_oracle.sh): envelope report serial <-> o0 / fma / ref64 on
the suite (state and outputs).  Since lane m1b-tolerances this tool only MEASURES: the files it writes with --propose
are envelopes (schema `swg-envelope-1`), not tolerance tables.  The tolerance tables are tests/tolerances/*.proposed.json
(schema swg-tolerance-2, written by tools/swgcmp/mktables.py) and every pair is judged by `swgcmp twin replay`
(tools/swgcmp/twin.py).  Fixed against the m0-oracle version (critic review L0070): the delivered hot.AC2 is part of
the output envelope and of the held-out exceedances (it was skipped), and VTK / spectral / nest-boundary files enter
the accounting as parsed, typed fields (twin outputs are typed by the deck like the reference).  Nothing that cannot be compared enters an envelope silently: a field with a
fatal reason (exception-fill mask not registered or different, non-finite value or metric, shape) is listed under
`not_comparable`, an all-zero reference field that differs under `zero_peak_fields_differing`.

  python -m swgcmp twin --serial-root R --state-root P --twin-root T --out tests/tolerances/twin_report.json
                        [--propose tests/tolerances] [--cases a,b,...]

  R/<case>-serial          serial reference run (outputs)
  P/<case>-on/sp.swgsp     savepoints of `inst` (= serial, parity proven): state after every iteration
  T/<case>-o0|fma|ref64       pristine twins (outputs)
  T/<case>-o0i|fmai|inst64    twins with savepoints (state after every iteration)
  T/<case>-ref0            the attested `ref0` variant (status only: -fcheck=all aborts pristine SWAN at input)

Twins: o0 = -O0 -g (no optimisation, same REAL*4 arithmetic): compiler-ordering sensitivity -- it stands in for
`ref0`, whose flags abort SWAN before the computation; fma = -O2 with fused multiply-add (what a GPU contracts);
ref64 = REAL*8: precision sensitivity, reported but NOT used for proposals (it flips discrete decisions).  Policy (dev-record): a twin difference can be zero or dominated by a
branch flip, so the numbers here are EVIDENCE for a decision, not the decision: the proposal files carry the
status "PROPOSED" and the rule used to turn the envelope into numbers; half of the suite is held out and only
checked against the proposal.
"""
import argparse
import json
import math
import os
import re
import sys
import time

import numpy as np

from .core import measure
from .deck import case_deck
from .loaders import load, load_file
from .api import commit, load_exception_masks
from .strictjson import load_strict

CALIBRATION = ["refrac", "shoal01", "shoal02", "slancur", "haringvliet01", "haringvliet03", "f32harin", "canairy_parent"]
HELD_OUT = ["shoal03", "shoal04", "ring", "haringvliet02", "haringvliet04", "canairy_nest"]
SPEC_KEYS = (("rel", ("max_rel_energetic", "value")), ("abs_calm_frac", ("max_calm_abs_over_peak", "value")),
             ("m0_rel", ("integrated", "m0_rel", "value")), ("m0_calm_abs_frac", ("integrated", "m0_calm_abs_over_peak", "value")),
             ("action_rel", ("integrated", "action_rel", "value")), ("dir_deg", ("integrated", "mean_dir_deg", "value")))
REAL_KEYS = (("rel", ("max_rel_energetic", "value")), ("abs_calm_frac", ("max_calm_abs_over_peak", "value")))
# Bins (points) at or above CALM_FRAC x the peak of the reference field are judged by relative error, the others by
# absolute error over that peak.  The report also gives the relative envelope for lower floors: in a free run the
# per-bin relative difference of weak bins is dominated by branch flips (limiter, sector edges), not by rounding.
CALM_FRAC, MASK_FRAC = 1e-2, 1e-3
FLOORS = (1e-6, 1e-4)
SPEC_ROW = {"class": "spectrum", "calm_frac": CALM_FRAC, "m0_mask_frac": MASK_FRAC}      # measurement parameters only
REAL_ROW = {"class": "real", "calm_frac": CALM_FRAC}
TWINS = (("o0", "o0i"), ("fma", "fmai"), ("ref64", "inst64"))     # (pristine twin: outputs, savepoint twin: state)
R4 = ("o0", "fma")                                                # same precision as serial: these calibrate


def dig(m, path):
    for p in path:
        if not isinstance(m, dict) or p not in m:
            return None
        m = m[p]
    return m


def brief(m, keys):
    out = {"n": m.get("n"), "n_diff": m.get("n_diff"), "identical": m.get("identical"), "l2_rel": m.get("l2_rel"),
           "nonfinite": (m.get("nonfinite_ref", 0), m.get("nonfinite_cand", 0)), "masked_undefined": m.get("masked_undefined", 0)}
    if m["fatal"]:
        out["fatal"] = m["fatal"]
        return out
    for k, path in keys:
        out[k] = dig(m, path)
    if m.get("masked_exception_fill"):
        out["masked_exception_fill"] = m["masked_exception_fill"]
    if m.get("ref_peak") == 0 and dig(m, ("max_abs", "value")):
        out["zero_peak_abs"] = dig(m, ("max_abs", "value"))      # all-zero reference field: no relative metric exists
    bad = [k for k, _ in keys if out[k] is None or not math.isfinite(out[k])]
    if bad:
        out["fatal"] = ["nonfinite-metric:" + ",".join(bad)]
    for name in ("max_rel_energetic", "max_abs"):
        if name in m and "loc" in m[name]:
            out[name + "_at"] = dict(m[name]["loc"], ref=m[name]["ref"], cand=m[name]["cand"])
    return out


def runinfo(d):
    p = os.path.join(d, "run.json")
    if not os.path.exists(p):
        return None
    r = load_strict(p)
    info = {"status": r["status"], "exit_code": r["exit_code"], "iterations": r["iterations"], "exe_sha256": r["exe_sha256"],
            "accuracy_last": r["accuracy_log"][-1] if r.get("accuracy_log") else None, "wall_s": r["wall_s"]}
    if r["status"] != "ok":
        con = os.path.join(d, "console.log")
        if os.path.exists(con):
            err = [l.strip() for l in open(con, errors="replace") if "rror" in l or l.startswith("At line")]
            info["error"] = err[:3]
    return info


def compare_outputs(rdir, tdir, case):
    """Field-wise metrics of the output files both runs wrote.  Exception fills of block output count only against
    the registered masks of the case; a field that cannot be compared carries `fatal` and is never part of an envelope."""
    rd, _ = load(rdir)
    fills, _ = load_exception_masks(case)
    out = {}
    run = load_strict(os.path.join(tdir, "run.json"))
    td = {}
    deck = case_deck(case)
    for f in sorted(run["outputs"]):
        if f in ("PRINT", "swaninit", "norm_end", "Errfile"):
            continue
        try:
            td.update(load_file(os.path.join(tdir, f), deck=deck))
        except Exception as e:                                   # truncated file of an aborted run
            out[f] = {"unreadable": str(e)[:120]}
    for k, f in rd.items():
        if k not in td:
            out[k] = {"missing_in_twin": True}
            continue
        g = td[k]
        if f.kind in ("text", "bytes"):
            out[k] = {"identical": f.data() == g.data()}
            continue
        if f.kind == "int":
            m = measure(f, g)
            out[k] = {"identical": m.get("identical"), "n_diff": m.get("n_diff"), "fatal": m["fatal"] or None}
            continue
        if f.kind == "spectrum":
            row = SPEC_ROW
        elif re.search(r"\.(Dir|PkDir|TDir)$", k):
            row = {"class": "circular", "period": 360.0, "calm_frac": CALM_FRAC}
        else:
            row = REAL_ROW
        m = measure(f, g, row, fills.get(k))
        b = brief(m, SPEC_KEYS if f.kind == "spectrum" else REAL_KEYS)
        if "circular" in m and "fatal" not in b:
            b["circular_deg"] = m["circular"]["value"]
            b["circular_n_compared"] = m["circular"]["n_compared"]
            if not math.isfinite(b["circular_deg"]):
                b["fatal"] = ["nonfinite-metric:circular"]
        out[k] = b
    return out


def compare_state(sp_ref, sp_twin):
    """State after every iteration both runs made: AC2 and every COMPDA column; visitation order; convergence record."""
    rd, td = load_file(sp_ref), load_file(sp_twin)
    its = lambda d: sorted({int(re.search(r"iter=(\d+)", k).group(1)) for k in d if k.startswith("iter.AC2[")})
    ri, ti = its(rd), its(td)
    common = [i for i in ri if i in ti]
    out = {"iterations_ref": len(ri), "iterations_twin": len(ti), "iterations_compared": len(common), "per_iteration": {}}
    vis_r = [k for k in rd if k.startswith("visit[")]
    out["visit_records_ref"] = len(vis_r)
    out["visit_identical_on_common_sweeps"] = all(
        (k in td) and np.array_equal(np.asarray(rd[k].data()), np.asarray(td[k].data())) for k in vis_r
        if int(re.search(r"iter=(\d+)", k).group(1)) in common)
    for i in common:
        k = f"iter.AC2[iter={i}]"
        m = measure(rd[k], td[k], SPEC_ROW)
        row = {"AC2": brief(m, SPEC_KEYS)}
        row["AC2"]["floors"] = {}
        if not m["fatal"] and not m.get("identical"):
            for fl in FLOORS:
                m2 = measure(rd[k], td[k], dict(SPEC_ROW, calm_frac=fl))
                row["AC2"]["floors"][f"{fl:g}"] = {"rel": dig(m2, ("max_rel_energetic", "value")),
                                                   "abs_calm_frac": dig(m2, ("max_calm_abs_over_peak", "value"))}
        cols = {}
        for kk in rd:
            if kk.startswith("iter.COMPDA.") and kk.endswith(f"[iter={i}]") and kk in td:
                mm = measure(rd[kk], td[kk], REAL_ROW)
                if mm["fatal"]:
                    cols[kk.split(".")[2].split("[")[0]] = {"fatal": mm["fatal"]}
                    continue
                if mm.get("n_diff", 0) == 0 and not mm.get("masked_undefined"):
                    continue
                b = brief(mm, REAL_KEYS)
                name = kk.split(".")[2].split("[")[0]
                cols[name] = {x: b[x] for x in ("rel", "abs_calm_frac", "n_diff", "masked_undefined", "zero_peak_abs", "fatal") if x in b}
        row["COMPDA_columns_differing"] = cols
        ck = f"iter.conv[iter={i}]"
        if ck in rd and ck in td:
            a, b2 = np.ravel(np.asarray(rd[ck].data(), np.float64)), np.ravel(np.asarray(td[ck].data(), np.float64))
            row["convergence"] = {"ref": {"numer": a[1], "denom": a[2], "pre_rounded": a[3], "accur": a[4]},
                                  "twin": {"numer": b2[1], "denom": b2[2], "pre_rounded": b2[3], "accur": b2[4]}}
        out["per_iteration"][str(i)] = row
    return out


def round_up(x, margin):
    """Smallest of {1,2,5}x10^n that is >= margin * x (0 stays 0)."""
    if not x or x <= 0:
        return 0.0
    v = x * margin
    e = math.floor(math.log10(v))
    for mant in (1.0, 2.0, 5.0, 10.0):
        if mant * 10 ** e >= v * (1 - 1e-12):
            return float(f"{mant * 10 ** e:.3g}")
    return float(f"{10 ** (e + 1):.3g}")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="swgcmp twin (calibration form)")
    ap.add_argument("--serial-root", required=True)
    ap.add_argument("--state-root", required=True)
    ap.add_argument("--twin-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--propose", default=None)
    ap.add_argument("--summary", default=None, help="slim report for git (envelopes + per case/twin worst values)")
    ap.add_argument("--cases", default=None)
    ap.add_argument("--margin", type=float, default=4.0)
    ap.add_argument("--from-report", default=None, help="reuse the measurements of an earlier full report (no runs are read)")
    a = ap.parse_args(argv)
    cases = a.cases.split(",") if a.cases else CALIBRATION + HELD_OUT
    rep = {"tool": "swgcmp twin", "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "commit": commit(),
           "calm_frac": CALM_FRAC, "m0_mask_frac": MASK_FRAC, "calibration_cases": CALIBRATION, "held_out_cases": HELD_OUT,
           "twins": {"o0": "-O0 -g (REAL*4); stands in for ref0 = -O0 -g -fcheck=all -ffpe-trap=invalid,zero, which aborts pristine "
                           "SWAN in input reading on every case (see ref0_status)",
                     "fma": "-O2 -mfma -ffp-contract=fast (REAL*4, fused multiply-add as a GPU contracts)",
                     "ref64": "-O -fdefault-real-8 -fdefault-double-8 (precision sensitivity; not used for proposals)"},
           "cases": {}}
    if a.from_report:                               # one full report, or a directory of per-case reports (the gate)
        if os.path.isdir(a.from_report):
            got = {}
            for fn in sorted(os.listdir(a.from_report)):
                if fn.endswith(".json"):
                    got.update(load_strict(os.path.join(a.from_report, fn))["cases"])
            rep["cases"] = {c: got[c] for c in CALIBRATION + HELD_OUT if c in got}       # canonical order
            rep["cases"].update({c: e for c, e in got.items() if c not in rep["cases"]})
        else:
            rep["cases"] = load_strict(a.from_report)["cases"]
        cases = []
    for c in cases:
        rdir = os.path.join(a.serial_root, f"{c}-serial")
        sp = os.path.join(a.state_root, f"{c}-on", "sp.swgsp")
        entry = {"serial": runinfo(rdir), "group": "calibration" if c in CALIBRATION else "held-out", "twins": {}}
        entry["ref0_status"] = runinfo(os.path.join(a.twin_root, f"{c}-ref0"))
        for tw, itw in TWINS:
            tdir, idir = os.path.join(a.twin_root, f"{c}-{tw}"), os.path.join(a.twin_root, f"{c}-{itw}")
            t = {"run": runinfo(tdir), "state_run": runinfo(idir)}
            if t["run"] is None or t["state_run"] is None:
                t["note"] = "twin run missing"
                entry["twins"][tw] = t
                continue
            t["iteration_count_equal"] = (t["state_run"]["iterations"] == entry["serial"]["iterations"])
            # savepoint neutrality under the twin's flags: outputs of inst<x> == outputs of ref<x>
            ro, io = load_strict(os.path.join(tdir, "run.json"))["outputs"], load_strict(os.path.join(idir, "run.json"))["outputs"]
            vol = ("PRINT", "swaninit", "norm_end", "Errfile")
            t["inst_outputs_equal_pristine_twin"] = all(ro[f]["sha256"] == io.get(f, {}).get("sha256") for f in ro if f not in vol) \
                and set(ro) == set(io)
            t["outputs"] = compare_outputs(rdir, tdir, c)
            spt = os.path.join(idir, "sp.swgsp")
            if os.path.exists(sp) and os.path.exists(spt):
                t["state"] = compare_state(sp, spt)
            else:
                t["note"] = "savepoint file missing"
            entry["twins"][tw] = t
            st = t.get("state", {})
            last = st.get("per_iteration", {}).get(str(st.get("iterations_compared", 0)), {}).get("AC2", {})
            print(f"[twin] {c:15s} {tw:5s} run={t['run']['status']:6s} iters {entry['serial']['iterations']}/{t['state_run']['iterations']} "
                  f"AC2 last common: rel={last.get('rel')} calm={last.get('abs_calm_frac')} m0={last.get('m0_rel')} dir={last.get('dir_deg')} "
                  f"identical={last.get('identical')}", flush=True)
        rep["cases"][c] = entry
    # ---- envelopes
    def env_ac2(group, twins, which):
        env = {}
        for c, e in rep["cases"].items():
            for tw in twins:
                st = e["twins"].get(tw, {}).get("state")
                if e["group"] != group or not st:
                    continue
                n = st["iterations_compared"]
                for i in (["1"] if which == "first" else [str(j) for j in range(1, n + 1)]):
                    row = st["per_iteration"].get(i, {}).get("AC2", {})
                    for k, _ in SPEC_KEYS:
                        v = row.get(k)
                        if v is not None and v >= env.get(k, {"value": -1})["value"]:
                            env[k] = {"value": v, "case": c, "twin": tw, "iteration": int(i)}
        return env

    def env_compda(group, twins, which):
        env = {}
        for c, e in rep["cases"].items():
            for tw in twins:
                st = e["twins"].get(tw, {}).get("state")
                if e["group"] != group or not st:
                    continue
                n = st["iterations_compared"]
                for i in (["1"] if which == "first" else [str(j) for j in range(1, n + 1)]):
                    for name, v in st["per_iteration"].get(i, {}).get("COMPDA_columns_differing", {}).items():
                        d = env.setdefault(name, {"rel": 0.0, "abs_calm_frac": 0.0})
                        for x in ("rel", "abs_calm_frac"):
                            if v.get(x) is not None:
                                d[x] = max(d[x], v[x])
        return env

    groups, whiches = ("calibration", "held-out"), ("first", "all")
    rep["envelope_state_AC2"] = {g: {tw: {w: env_ac2(g, (tw,), w) for w in whiches} for tw, _ in TWINS} for g in groups}
    rep["envelope_state_COMPDA"] = {g: {tw: {w: env_compda(g, (tw,), w) for w in whiches} for tw, _ in TWINS} for g in groups}
    fenv = {}
    for c, e in rep["cases"].items():
        for tw, t in e["twins"].items():
            for i, row in t.get("state", {}).get("per_iteration", {}).items():
                for fl, v in row.get("AC2", {}).get("floors", {}).items():
                    d = fenv.setdefault(fl, {}).setdefault(e["group"], {}).setdefault(tw, {"rel": 0.0, "abs_calm_frac": 0.0})
                    for x in ("rel", "abs_calm_frac"):
                        if v.get(x) is not None and v[x] > d[x]:
                            d[x] = v[x]; d[x + "_at"] = f"{c} iteration {i}"
    rep["envelope_state_AC2_lower_floors"] = fenv
    pairs = [(c, tw, t) for c, e in rep["cases"].items() for tw, t in e["twins"].items()]
    rep["convergence_flips"] = sorted(f"{c}/{tw}" for c, tw, t in pairs if t.get("iteration_count_equal") is False)
    rep["visit_order_differs"] = sorted(f"{c}/{tw}" for c, tw, t in pairs
                                        if t.get("state", {}).get("visit_identical_on_common_sweeps") is False)
    rep["twin_runs_failed"] = sorted(f"{c}/{tw}" for c, tw, t in pairs if t.get("run") and t["run"]["status"] != "ok")
    rep["state_identical_to_serial"] = sorted(
        f"{c}/{tw}" for c, tw, t in pairs if t.get("state") and t["state"]["iterations_compared"] > 0
        and all(r["AC2"].get("identical") and not any(v.get("n_diff") or v.get("fatal") for v in r["COMPDA_columns_differing"].values())
                for r in t["state"]["per_iteration"].values()))
    rep["state_zero_peak_fields_differing"] = sorted(
        {f"{c}/{tw}/{name}" for c, tw, t in pairs for r in t.get("state", {}).get("per_iteration", {}).values()
         for name, v in list(r["COMPDA_columns_differing"].items()) + [("AC2", r["AC2"])] if v.get("zero_peak_abs")})
    rep["savepoints_neutral_under_twin_flags"] = all(t.get("inst_outputs_equal_pristine_twin") for c, tw, t in pairs if "state" in t)
    rep["proposal_basis"] = {
        "twins_used": list(R4),
        "why_not_ref64": "REAL*8 changes discrete decisions, not only rounding: the mesh sweep order differs "
                         "(visit_order_differs), near-DEPMIN points flip wet/dry, the stop iteration flips; its envelope is "
                         "dominated by single points that differ by 100 % and cannot bound rounding noise"}
    with open(a.out, "w") as f:
        json.dump(rep, f, indent=1)
        f.write("\n")
    def write_summary():
        slim = {k: v for k, v in rep.items() if k != "cases"}
        slim["full_report"] = os.path.abspath(a.out)
        slim["cases"] = {}
        for c, e in rep["cases"].items():
            row = {"group": e["group"], "serial_iterations": e["serial"]["iterations"],
                   "ref0_status": e["ref0_status"] and e["ref0_status"]["status"], "twins": {}}
            for tw, t in e["twins"].items():
                st = t.get("state", {})
                worst = {}
                for i, r in st.get("per_iteration", {}).items():
                    for k, _ in SPEC_KEYS:
                        v = r["AC2"].get(k)
                        if v is not None and v >= worst.get(k, [-1, 0])[0]:
                            worst[k] = [v, int(i)]
                outs = {k: v for k, v in t.get("outputs", {}).items() if isinstance(v, dict)}
                orel = max(((v.get("rel") or 0.0, k) for k, v in outs.items()), default=(0.0, None))
                row["twins"][tw] = {
                    "run": t.get("run") and t["run"]["status"], "run_error": t.get("run") and t["run"].get("error"),
                    "iterations": t.get("state_run") and t["state_run"]["iterations"],
                    "visit_identical": st.get("visit_identical_on_common_sweeps"),
                    "inst_outputs_equal_pristine_twin": t.get("inst_outputs_equal_pristine_twin"),
                    "AC2_first_iteration": {k: st.get("per_iteration", {}).get("1", {}).get("AC2", {}).get(k) for k, _ in SPEC_KEYS},
                    "AC2_worst_[value,iteration]": worst,
                    "outputs": {"fields": len(outs), "identical": sum(1 for v in outs.values() if v.get("identical")),
                                "missing_in_twin": sum(1 for v in outs.values() if v.get("missing_in_twin")),
                                "not_comparable": sorted(k for k, v in outs.items() if v.get("fatal") or v.get("unreadable")),
                                "exception_fills_masked": sum(v.get("masked_exception_fill", 0) for v in outs.values()),
                                "max_rel": orel[0], "max_rel_field": orel[1]}}
            slim["cases"][c] = row
        with open(a.summary, "w") as f:
            json.dump(slim, f, indent=1)
            f.write("\n")
    if a.propose:
        status = ("ENVELOPE - calibration evidence only, not a tolerance table; the PROPOSED tables are tests/tolerances/*.proposed.json "
                  "(swg-tolerance-2, tools/swgcmp/mktables.py)")
        caveats = ["the twins perturb only last-bit rounding of the same REAL*4 arithmetic (o0: no optimisation; fma: -O2 with "
                   "fused multiply-add). A GPU port also has another libm (exp, log, pow, sin, tanh) - expect it near, not "
                   "necessarily inside, this envelope; the envelope measures how SWAN amplifies last-bit noise",
                   "undefined and order-accidental oracle values (docs/ORACLE_QUIRKS.md) are masked, never part of an envelope",
                   "8 of 14 cases are bit-identical under o0: a zero envelope on a case is not a tolerance of zero"]

        def proposal(which, scope, fname, extra_caveats):
            cal, held = env_ac2("calibration", R4, which), env_ac2("held-out", R4, which)
            spec = {k: round_up(cal.get(k, {"value": 0})["value"], a.margin) for k, _ in SPEC_KEYS}
            exceed = {k: held[k] for k in held if held[k]["value"] > spec.get(k, 0)}
            obs = [{"match": r"(^|\.)(AC2|AC1)(\[|$)|^hot\.AC2$", "class": "spectrum", "calm_frac": CALM_FRAC,
                    "m0_mask_frac": MASK_FRAC, **spec}]
            ccal, cheld = env_compda("calibration", R4, which), env_compda("held-out", R4, which)
            cexceed = {}
            for name in sorted(set(ccal) | set(cheld)):
                v = ccal.get(name, {"rel": 0.0, "abs_calm_frac": 0.0})
                o = {"match": rf"COMPDA\.{name}(\[|$)", "class": "real", "calm_frac": CALM_FRAC,
                     "rel": round_up(v["rel"], a.margin), "abs_calm_frac": round_up(v["abs_calm_frac"], a.margin)}
                obs.append(o)
                h = cheld.get(name)
                if h and (h["rel"] > o["rel"] or h["abs_calm_frac"] > o["abs_calm_frac"]):
                    cexceed[name] = h
            doc = {"schema": "swg-envelope-1", "status": status, "scope": scope,
                   "derivation": {"rule": f"per metric: envelope over calibration cases x {{{', '.join(R4)}}} x "
                                          f"{'iteration 1' if which == 'first' else 'all common iterations'}, times {a.margin}, "
                                          "rounded up to 1/2/5 x 10^n; unlisted fields (indices, options, visitation, counts) "
                                          "are EXACT", "caveats": caveats + extra_caveats,
                                  "calibration_envelope": cal, "held_out_envelope": held, "held_out_exceeds_proposal": exceed,
                                  "held_out_exceeds_proposal_COMPDA": cexceed,
                                  "relative_envelope_at_lower_floors": rep["envelope_state_AC2_lower_floors"],
                                  "ref64_envelope_for_information": env_ac2("calibration", ("ref64",), which),
                                  "twin_report": os.path.basename(a.summary or a.out), "commit": rep["commit"]},
                   "default": {"class": "exact"}, "observables": obs}
            with open(os.path.join(a.propose, fname), "w") as f:
                json.dump(doc, f, indent=1)
                f.write("\n")
            return spec, exceed, cexceed

        lock = proposal("first", "state after ONE iteration (4 sweeps) from a bit-identical entry state: lockstep / "
                                 "re-synchronised comparison (AC2 and COMPDA columns)", "state.lockstep.proposed.json",
                        ["measured on iteration 1 of the free runs (identical start); with wind that iteration runs the "
                         "2nd-generation first guess (FINDINGS S3), later iterations are covered only by the free-run file"])
        free = proposal("all", "state after every iteration of a FREE run from the same start (differences accumulate "
                               "and feed back through limiter and convergence)", "state.freerun.proposed.json",
                        ["a free run can stop one iteration earlier or later (ref64 does on haringvliet03): compare equal "
                         "iteration numbers, and treat the stop iteration as its own exact-or-reviewed observable"])
        rep["proposals"] = {"state.lockstep": {"spectrum": lock[0], "held_out_exceeds": {**lock[1], **lock[2]}},
                            "state.freerun": {"spectrum": free[0], "held_out_exceeds": {**free[1], **free[2]}}}
        # delivered outputs: per table column / block variable envelope over the REAL*4 twins
        oenv, onot, ozero = {}, [], []
        for c, e in rep["cases"].items():
            for tw in R4:
                t = e["twins"].get(tw, {})
                if not t.get("run") or t["run"]["status"] != "ok" or not t.get("iteration_count_equal"):
                    continue
                for k, v in t.get("outputs", {}).items():
                    if not isinstance(v, dict):
                        continue
                    if v.get("fatal") or v.get("missing_in_twin") or v.get("unreadable"):
                        onot.append({"case": c, "group": e["group"], "twin": tw, "field": k,
                                     "why": v.get("fatal") or ("missing in twin" if v.get("missing_in_twin") else v.get("unreadable"))})
                        continue
                    if v.get("rel") is None:
                        continue
                    if v.get("zero_peak_abs"):
                        ozero.append({"case": c, "group": e["group"], "twin": tw, "field": k, "max_abs": v["zero_peak_abs"]})
                    q = k.split(".")[-1]
                    d = oenv.setdefault(q, {}).setdefault(e["group"], {"rel": 0.0, "abs_calm_frac": 0.0, "circular_deg": 0.0, "n": 0})
                    d["n"] += 1
                    for x in ("rel", "abs_calm_frac", "circular_deg") + tuple(kk for kk, _ in SPEC_KEYS):
                        if v.get(x) is not None:
                            d[x] = max(d.get(x, 0.0), v[x])
        oobs, oexceed = [], {}
        for q, d in sorted(oenv.items()):
            v, h = d.get("calibration"), d.get("held-out")
            if q == "AC2":                              # delivered hot.AC2: judged like the free-run state (never skipped)
                ex = {kk: h[kk] for kk, _ in SPEC_KEYS if h and h.get(kk, 0.0) > free[0].get(kk, 0.0)}
                if ex:
                    oexceed["hot.AC2"] = ex
                continue
            if v is None:
                continue
            if q in ("Dir", "PkDir", "TDir"):
                o = {"match": rf"\.{q}$", "class": "circular", "period": 360.0, "abs": round_up(v["circular_deg"], a.margin)}
                if h and h["circular_deg"] > o["abs"]:
                    oexceed[q] = h
            else:
                o = {"match": rf"\.{re.escape(q)}$", "class": "real", "calm_frac": CALM_FRAC, "rel": round_up(v["rel"], a.margin),
                     "abs_calm_frac": round_up(v["abs_calm_frac"], a.margin)}
                if h and (h["rel"] > o["rel"] or h["abs_calm_frac"] > o["abs_calm_frac"]):
                    oexceed[q] = h
            oobs.append(o)
        odoc = {"schema": "swg-envelope-1", "status": status,
                "scope": "delivered outputs of a converged free run (tables, block output, spectra files, hotfile)",
                "derivation": {"rule": f"per quantity: envelope over calibration cases x {{{', '.join(R4)}}} (runs that stopped at "
                                       f"the serial iteration) times {a.margin}, rounded up to 1/2/5 x 10^n; hot.AC2 as in the "
                                       "free-run state file",
                               "caveats": caveats + ["formatted output has 4-7 significant digits: differences below that are "
                                                     "invisible there, and one last-digit step can exceed a tight relative bound",
                                                     "directions need a minimum-energy mask before this is used as a gate (not applied)",
                                                     "quantities seen only in held-out cases have no proposal and stay EXACT",
                                                     "exception fills of block output are excluded only against the registered "
                                                     "masks (tests/oracle/exception_masks); a twin output that could not be compared "
                                                     "(not_comparable) is in no envelope and would FAIL a comparison",
                                                     "a field whose reference is all zero has no relative metric: it must be equal "
                                                     "(abs_zero_peak = 0, not proposed); twin differences on such fields are listed "
                                                     "under zero_peak_fields_differing"],
                               "envelope_by_quantity": oenv, "held_out_exceeds_proposal": oexceed,
                               "not_comparable": onot, "zero_peak_fields_differing": ozero,
                               "twin_report": os.path.basename(a.summary or a.out), "commit": rep["commit"]},
                "default": {"class": "exact"},
                "observables": [{"match": r"^hot\.AC2$", "class": "spectrum", "calm_frac": CALM_FRAC, "m0_mask_frac": MASK_FRAC,
                                 **free[0]}] + oobs}
        with open(os.path.join(a.propose, "outputs.proposed.json"), "w") as f:
            json.dump(odoc, f, indent=1)
            f.write("\n")
        rep["proposals"]["outputs"] = {"quantities": len(oobs), "held_out_exceeds": sorted(oexceed), "not_comparable": len(onot),
                                       "zero_peak_fields_differing": len(ozero)}
        print(f"[twin] proposals: lockstep {lock[0]} held-out exceeds {sorted({**lock[1], **lock[2]})}; "
              f"free run {free[0]} held-out exceeds {sorted({**free[1], **free[2]})}; outputs held-out exceeds {sorted(oexceed)}")
    if a.summary:
        write_summary()
    print(f"[twin] report {a.out}: {len(rep['cases'])} cases; identical to serial: {len(rep['state_identical_to_serial'])} case/twin pairs; "
          f"convergence flips: {rep['convergence_flips']}; visit order differs: {rep['visit_order_differs']}; "
          f"failed twin runs: {rep['twin_runs_failed']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
