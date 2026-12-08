#!/usr/bin/env python3
"""Fail-first negatives of the access-audit verdict (lane m1b-fixtures, Pass 1 finding 2).

  audit_negatives.py --case NAME --conflicts C.json --pcs PCS.json --work DIR --out JSON [--build oracle/build/audit]
                     [--audit-dir RAW --exe oracle/build/audit/swan.exe] [--cartesian-case NAME]

Takes the REAL conflict set and per-access site table of a passing deck (tests/m1b_fixtures/audit_check.py --write-pcs),
injects one defect at a time and runs audit_check.py --pcs on it; each must FAIL and report its intended reason:

  empty-conflict-set     conflict_set := [] with the tasks of the run                     -> "empty conflict set"
  swcap-actot-raw        the critic's row: RAW task<-task same-sweep on ACTOT, example SWCAP swancom2.f:2471
                                                                                           -> "example site not registered"
  swcap-actot-raw-site   an extra SWCAP access hidden inside the accepted Q2 RAW entry (per-site table only)
                                                                                           -> "unregistered consumer site"
  action-cad-raw         the critic's row: RAW on the CAD heap block, example ACTION swancom1.f:5507  (spherical decks)
                                                                                           -> "example site not registered"
  action-cad-raw-site    an extra ACTION read hidden inside the accepted Q3 RAW entry       -> "unregistered consumer site"
  q3-on-cartesian        the CAD hazard of a spherical deck replayed on a Cartesian deck    -> "without COORD SPHERICAL"
  site-count-mismatch    per-site accesses of the Q2 WAW entry reduced by one              -> "incomplete attribution"
Pass 2 finding 2 (the critic's fresh vectors; dc666ae passed every one):
  drop-ac2-raw           every AC2 entry removed from the conflict set (spherical: 460 -> 443), entries / by_schedule_class
                         left as they were, raw trace present (--audit-dir)    -> "differs from the raw audit trace" + "rows but
                                                                                  reports entries"
  drop-ac2-raw-consistent  the same with entries / by_schedule_class rewritten to match the remaining rows: only the
                         raw-trace reconciliation can see it                     -> "differs from the raw audit trace"
  q3-raw-site-no-bins    the per-site rows of the Q3 RAW entry without heap words (stored-site path)
                                                                                -> "no bin (heap word) evidence"
  q3-raw-entry-no-bins   the Q3 RAW entry itself without heap words              -> "entry without bin evidence"
  dspher-cas-waw         the critic's row: WAW on the CAS heap block, example DSPHER swancom5.f:1921 (DSPHER writes CAD
                         only), words inside slice IC = 1, with its per-site row -> "does not write the CAS allocation"
  dspher-cas-waw-site    the same row without an example site: only the per-site table names DSPHER
                                                                                -> "does not write the CAS allocation"
The unmodified inputs are checked first (control: must PASS).  Exit 0 = control PASS and every applicable negative FAILED
for its intended reason.
"""
import argparse, copy, json, os, re, shutil, subprocess, sys
from collections import defaultdict

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import audit_check as AC  # noqa: E402
PY = os.environ.get("SWG_PY", sys.executable)
ACTOT = "static __m_wcap_MOD_actot"
CAD = re.compile(r"heap allocated at SWCOMP swancom1\.f:\d+")


def row(loc, storage, site, n=1):
    """the critic's injected conflict row (adversarial.json audit_false_pass)"""
    return {"edge": "RAW", "consumer": "task", "other": "task", "other_time": "same-sweep", "schedule": "HAZARD-inversion",
            "class": "shared-flow", "storage": storage, "location": loc, "n_accesses": n, "example": {"code": site}}


def check(work, tag, case, conf, pcs, build, raw=None):
    """audit_check.py on the (mutated) inputs; raw = (audit_dir, exe): also reconcile against the raw trace"""
    cj, pj, oj = (os.path.join(work, f"{tag}.{k}.json") for k in ("conflicts", "pcs", "out"))
    json.dump(conf, open(cj, "w"))
    json.dump(pcs, open(pj, "w"))
    cmd = [PY, os.path.join(ROOT, "tests", "m1b_fixtures", "audit_check.py"), cj, "--case", case, "--out", oj, "--pcs", pj,
           "--build", build] + (["--audit-dir", raw[0], "--exe", raw[1]] if raw else [])
    rc = subprocess.run(cmd, cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT).returncode
    d = json.load(open(oj)) if os.path.exists(oj) else {}
    reasons = [n for n in d.get("notes", [])] + [u.get("reason", "") for u in d.get("unexplained", [])]
    for p in (cj, pj, oj):                       # generate -> check -> delete
        os.remove(p) if os.path.exists(p) else None
    return rc, d, reasons


def rebuild_counts(c):
    """entries / by_schedule_class rewritten to match the rows (a self-consistent mutation)"""
    by = defaultdict(lambda: [0, 0])
    for r in c["conflict_set"]:
        by[f"{r.get('schedule')} / {r.get('class')}"][0] += 1
        by[f"{r.get('schedule')} / {r.get('class')}"][1] += int(r.get("n_accesses") or 0)
    c["entries"] = len(c["conflict_set"])
    c["by_schedule_class"] = {k: {"entries": v[0], "accesses": v[1]} for k, v in sorted(by.items())}
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", required=True)
    ap.add_argument("--conflicts", required=True)
    ap.add_argument("--pcs", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--build", default="oracle/build/audit")
    ap.add_argument("--cartesian-case", default=None, help="a passing deck WITHOUT spherical coordinates (q3-on-cartesian)")
    ap.add_argument("--audit-dir", default=None, help="raw audit run directory: control + coverage negatives against it")
    ap.add_argument("--exe", default="oracle/build/audit/swan.exe")
    a = ap.parse_args()
    raw = (a.audit_dir, a.exe) if a.audit_dir else None
    os.makedirs(a.work, exist_ok=True)
    base = json.load(open(a.conflicts))
    pcs0 = json.load(open(a.pcs))
    res = {"case": a.case, "negatives": {}}
    rc, d, why = check(a.work, "control", a.case, base, pcs0, a.build)
    res["control"] = {"rc": rc, "ok": bool(rc == 0 and d.get("ok")), "reasons": why[:4]}
    if raw:                                      # the unmodified inputs also reconcile with the raw trace
        rc, d, why = check(a.work, "control-raw", a.case, base, pcs0, a.build, raw)
        res["control_raw"] = {"rc": rc, "ok": bool(rc == 0 and d.get("ok") and (d.get("coverage") or {}).get("raw_trace_reconciled")),
                              "reasons": why[:4], "coverage": d.get("coverage")}
        res["control"]["ok"] = res["control"]["ok"] and res["control_raw"]["ok"]
    cad_loc = next((e["location"] for e in base.get("conflict_set", []) if CAD.fullmatch(e.get("location") or "")
                    and str(e.get("schedule", "")).startswith("HAZARD") and e.get("edge") == "RAW"), None)
    cases = {}
    c = copy.deepcopy(base); c["conflict_set"] = []
    cases["empty-conflict-set"] = (c, pcs0, [r"empty conflict set with \d+ tasks"], a.case)
    c = copy.deepcopy(base); c["conflict_set"].append(row(ACTOT, "static", "SWCAP swancom2.f:2471"))
    cases["swcap-actot-raw"] = (c, pcs0, [r"example site not registered: Q2 consumer SWCAP swancom2\.f:2471 is not SINTGRL"], a.case)
    k = f"{ACTOT}|RAW"
    if k in pcs0:
        c = copy.deepcopy(base); p = copy.deepcopy(pcs0)
        e = next(e for e in c["conflict_set"] if e.get("location") == ACTOT and e.get("edge") == "RAW"
                 and str(e.get("schedule")).startswith("HAZARD"))
        e["n_accesses"] += 1
        p[k].append({"site": "SWCAP swancom2.f:2471", "rows": 1, "accesses": 1, "words": [0, 0]})
        cases["swcap-actot-raw-site"] = (c, p, [r"unregistered consumer site\(s\): \['Q2 consumer SWCAP swancom2\.f:2471 is not SINTGRL'\]"], a.case)
    if cad_loc:
        c = copy.deepcopy(base); c["conflict_set"].append(row(cad_loc, "heap", "ACTION swancom1.f:5507"))
        cases["action-cad-raw"] = (c, pcs0, [r"example site not registered: Q3 RAW of CAD at ACTION swancom1\.f:5507"], a.case)
        c = copy.deepcopy(base); p = copy.deepcopy(pcs0)
        e = next(e for e in c["conflict_set"] if e.get("location") == cad_loc and e.get("edge") == "RAW"
                 and str(e.get("schedule")).startswith("HAZARD"))
        e["n_accesses"] += 1
        p[f"{cad_loc}|RAW"].append({"site": "ACTION swancom1.f:5507", "rows": 1, "accesses": 1, "words": [0, 0]})
        cases["action-cad-raw-site"] = (c, p, [r"unregistered consumer site\(s\): \[.Q3 RAW of CAD at ACTION swancom1\.f:5507"], a.case)
        if a.cartesian_case:
            c = copy.deepcopy(base)
            cases["q3-on-cartesian"] = (c, pcs0, [r"Q3 \(CAD\) hazard on a deck without COORD SPHERICAL"], a.cartesian_case)
    k = f"{ACTOT}|WAW"
    if k in pcs0 and pcs0[k]:
        p = copy.deepcopy(pcs0); p[k][0]["accesses"] -= 1
        cases["site-count-mismatch"] = (copy.deepcopy(base), p, [r"incomplete attribution"], a.case)
    # ---- Pass 2 finding 2: coverage against the raw trace
    if raw and any(e.get("location") == "AC2" for e in base.get("conflict_set", [])):
        c = copy.deepcopy(base); c["conflict_set"] = [e for e in c["conflict_set"] if e.get("location") != "AC2"]
        cases["drop-ac2-raw"] = (c, pcs0, [r"conflict set differs from the raw audit trace: \d+ entries of the trace missing "
                                           r"\{'AC2 ", r"conflict set has \d+ rows but reports entries = \d+"], a.case)
        c = rebuild_counts(copy.deepcopy(c))
        cases["drop-ac2-raw-consistent"] = (c, pcs0, [r"conflict set differs from the raw audit trace: \d+ entries of the "
                                                      r"trace missing \{'AC2 "], a.case)
    # ---- Pass 2 finding 2: Q3 bin evidence and allocation / site match on the stored-site path
    mdcmsc = (base.get("grid") or {}).get("mdc", 0) * (base.get("grid") or {}).get("msc", 0)
    if cad_loc and f"{cad_loc}|RAW" in pcs0:
        p = copy.deepcopy(pcs0)
        for r in p[f"{cad_loc}|RAW"]:
            r.pop("words", None)
        cases["q3-raw-site-no-bins"] = (copy.deepcopy(base), p, [r"unregistered consumer site\(s\): \[.Q3 RAW at DSPHER "
                                                                 r"swancom5\.f:\d+: no bin \(heap word\) evidence None"], a.case)
        c = copy.deepcopy(base)
        for e in c["conflict_set"]:
            if e.get("location") == cad_loc and e.get("edge") == "RAW" and str(e.get("schedule")).startswith("HAZARD"):
                e.pop("words", None)
        cases["q3-raw-entry-no-bins"] = (c, pcs0, [r"example site not registered: Q3 RAW at DSPHER swancom5\.f:\d+: no bin "
                                                   r"\(heap word\) evidence None"], a.case)
    cas_loc = next((e["location"] for e in base.get("conflict_set", []) if CAD.fullmatch(e.get("location") or "")
                    and AC.quirk_location(e["location"], a.build, 1, True) == ("Q3", "CAS")), None)
    if cad_loc and cas_loc:
        inj = dict(row(cas_loc, "heap", "DSPHER swancom5.f:1921"), edge="WAW", **{"class": "shared-overwrite"},
                   words=[0, mdcmsc - 1])
        c = copy.deepcopy(base); c["conflict_set"].append(inj); p = copy.deepcopy(pcs0)
        p.setdefault(f"{cas_loc}|WAW", []).append({"site": "DSPHER swancom5.f:1921", "rows": 1, "accesses": 1, "words": [0, mdcmsc - 1]})
        cases["dspher-cas-waw"] = (c, p, [r"example site not registered: Q3 WAW of CAS at DSPHER swancom5\.f:1921 .* does "
                                          r"not write the CAS allocation"], a.case)
        c = copy.deepcopy(base); c["conflict_set"].append(dict(inj, example={}))
        cases["dspher-cas-waw-site"] = (c, p, [r"unregistered consumer site\(s\): \[.Q3 WAW of CAS at DSPHER swancom5\.f:1921 "
                                               r".* does not write the CAS allocation"], a.case)
    for tag, (conf, p, want, case) in cases.items():
        if tag != "drop-ac2-raw":                # self-consistent counts: only the rule under test can fire
            rebuild_counts(conf)
        rc, d, why = check(a.work, tag, case, conf, p, a.build, raw if tag.startswith("drop-ac2") else None)
        hit = {w: any(re.search(w, x) for x in why) for w in want}
        res["negatives"][tag] = {"case": case, "rc": rc, "audit_ok": d.get("ok"), "reasons": why[:4], "intended_found": hit,
                                 "failed_for_intended_reason": bool(rc != 0 and d.get("ok") is False and all(hit.values()))}
    need = {"empty-conflict-set", "swcap-actot-raw"} | ({"action-cad-raw", "action-cad-raw-site"} if cad_loc else set())
    res["applicable"] = sorted(cases)
    res["ok"] = bool(res["control"]["ok"] and need <= set(cases)
                     and all(v["failed_for_intended_reason"] for v in res["negatives"].values()))
    json.dump(res, open(a.out, "w"), indent=1)
    shutil.rmtree(a.work)
    print(f"[audit_negatives] {a.case}: {'PASS' if res['ok'] else 'FAIL'} control={res['control']['ok']} " +
          " ".join(f"{t}={'killed' if v['failed_for_intended_reason'] else 'SURVIVED'}" for t, v in res["negatives"].items()))
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
