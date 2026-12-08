#!/usr/bin/env python3
"""Negative tests of the parity proof (oracle/tools/parity.py): things it must NOT accept.

    check_parity_negatives.py <case> --root <run root with the parity runs of the case> --out <json>

Uses the existing runs of a structured case (nothing is executed, no file is modified):
  1. the candidate ON run reports status "failed"            -> the proof must be FAIL
  2. the reference run reports a non-zero exit code           -> FAIL
  3. the candidate stopped at another iteration count         -> FAIL
  4. one point-phase record of a computed task is missing     -> branch census not ok
  5. a computed task lacks a whole phase (solve)              -> branch census not ok
  control: the untouched runs give PASS and a consistent branch census.
"""
import argparse
import json
import os
import sys
import tempfile

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "oracle", "tools"))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import parity          # noqa: E402
import swgio           # noqa: E402


def proof(case, root, tamper=None):
    """Run parity.main on the existing runs with `tamper(variant, rundir, run_json)` applied to what a run reports."""
    orig = parity.run

    def run(c, variant, rundir, env):
        r = dict(orig(c, variant, rundir, env))
        return tamper(variant, rundir, r) if tamper else r
    fd, out = tempfile.mkstemp(suffix=".json", prefix="parity_negative_")
    os.close(fd)
    argv, parity.run = sys.argv, run
    try:
        sys.argv = ["parity.py", case, "--root", root, "--out", out]
        rc = parity.main()
        doc = json.load(open(out))
    finally:
        sys.argv, parity.run = argv, orig
        os.remove(out)                                   # the temporary proof file created above
    return rc, doc


def census_without(sp, drop):
    """Branch census of the file as if the records selected by drop(record) had not been written."""
    orig = swgio.SwgspFile

    class Cut(orig):
        def __init__(self, path):
            super().__init__(path)
            self.records = [r for r in self.records if not drop(r)]
    swgio.SwgspFile = Cut
    try:
        return parity.branch_census(sp)
    finally:
        swgio.SwgspFile = orig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("case")
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    checks = []

    def check(name, ok, detail):
        checks.append({"check": name, "ok": bool(ok), "detail": detail})
        print(f"  [{'ok' if ok else 'NOT OK'}] {name}: {detail}")

    rc, doc = proof(a.case, a.root)
    check("control: untouched runs", rc == 0 and doc["verdict"] == "PASS", doc["verdict"])
    on = lambda rundir: rundir.endswith("-on")
    rc, doc = proof(a.case, a.root, lambda v, d, r: dict(r, status="failed") if v != "serial" and on(d) else r)
    check("mutant: candidate ON run has status failed", rc != 0 and doc["verdict"] == "FAIL" and not doc["modes"]["on"]["run_ok"], doc["verdict"])
    rc, doc = proof(a.case, a.root, lambda v, d, r: dict(r, exit_code=1) if v == "serial" else r)
    check("mutant: reference run has exit code 1", rc != 0 and doc["verdict"] == "FAIL" and not doc["reference"]["run_ok"], doc["verdict"])
    rc, doc = proof(a.case, a.root, lambda v, d, r: dict(r, iterations=r["iterations"] + 1) if v != "serial" and not on(d) else r)
    check("mutant: candidate OFF run stopped at another iteration", rc != 0 and doc["verdict"] == "FAIL", doc["verdict"])

    sp = os.path.join(a.root, [x for x in sorted(os.listdir(a.root)) if x.startswith("parity-inst-")][0], f"{a.case}-on", "sp.swgsp")
    base = parity.branch_census(sp)
    check("control: branch census of the untouched file", base["ok"] and base["computed"] > 0,
          {k: base[k] for k in ("tasks", "computed", "no_bin_in_sweep", "early_return")})
    f = swgio.SwgspFile(sp)
    victim = [r for r in f.records if r.name == "pt.limiter.AC2"][0]
    key = lambda r: (r.isolve, r.it, r.iter, r.sweep, r.rank)
    b = census_without(sp, lambda r: r.name == "pt.limiter.AC2" and key(r) == key(victim))
    check("mutant: one point-phase record of a computed task missing", not b["ok"], b["notes"][:1])
    b = census_without(sp, lambda r: r.name.startswith("pt.solve.") and key(r) == key(victim))
    check("mutant: a computed task without its solve phase", not b["ok"], b["notes"][:1])
    ok = all(c["ok"] for c in checks)
    with open(a.out, "w") as fo:
        json.dump({"tool": "check_parity_negatives", "case": a.case, "checks": checks, "verdict": "PASS" if ok else "FAIL"}, fo, indent=1)
    print(f"[parity negatives] {'PASS' if ok else 'FAIL'}: {sum(c['ok'] for c in checks)}/{len(checks)}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
