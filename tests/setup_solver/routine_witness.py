#!/usr/bin/env python3
"""Routine-level branch witness of the verbatim reference driver (lane stage2-setup-surfbeat).

After swan_ref_driver ran on the --coverage twin of the pinned oracle, every executable line of every listed routine
range must have been executed, except the lines of an explicit allow list (each with the reason it is unreachable or
output-only).  An allowed line that IS executed is reported too (the allow list must stay minimal).

witness_routines.json: {"routines": [{"file": "swancom1.f", "routine": "SETUP2D", "first": 10503, "last": 12123,
                                     "allow": [[first, last, "reason"], ...]}, ...]}
Usage: routine_witness.py <cov_build_dir> <witness_routines.json> <out_json>
"""
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "tests", "lib"))
sys.path.insert(0, HERE)
import swg_evidence  # noqa: E402
from gcov_witness import gcov_lines  # noqa: E402


def main():
    cov, spec_path, out_json = sys.argv[1:4]
    spec = swg_evidence.load_strict(spec_path)
    routines = spec["routines"]
    files = sorted({r["file"] for r in routines})
    gdir = os.path.join(os.path.dirname(out_json), "routine_gcov")
    if os.path.isdir(gdir):
        shutil.rmtree(gdir)
    os.makedirs(gdir)
    subprocess.run(["gcov", "-b", "-c"] + files, cwd=cov, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                   check=True)
    for f in os.listdir(cov):
        if f.endswith(".gcov"):
            if f[:-5] in files:
                shutil.move(os.path.join(cov, f), os.path.join(gdir, f))
            else:
                os.unlink(os.path.join(cov, f))
    parsed = {f: gcov_lines(os.path.join(gdir, f + ".gcov")) for f in files}
    ok = True
    rows = []
    for r in routines:
        lines = [ln for ln in parsed[r["file"]] if r["first"] <= ln[1] <= r["last"] and ln[0] is not None]
        allow = r.get("allow", [])

        def allowed(n):
            return any(a[0] <= n <= a[1] for a in allow)

        missed = [ln[1] for ln in lines if ln[0] == 0 and not allowed(ln[1])]
        allowed_hit = [ln[1] for ln in lines if allowed(ln[1]) and type(ln[0]) is int and ln[0] > 0]
        n_exec = sum(1 for ln in lines if type(ln[0]) is int and ln[0] > 0)
        good = len(lines) > 0 and not missed and not allowed_hit
        ok = ok and good
        rows.append({"file": r["file"], "routine": r["routine"], "lines": len(lines), "executed": n_exec,
                     "missed": missed, "allowed_but_hit": allowed_hit, "allow": allow, "ok": good})
        print(f"[routine_witness] {'ok ' if good else 'BAD'} {r['routine']:<22} {r['file']}:{r['first']}-{r['last']} "
              f"executable {len(lines)} executed {n_exec} missed {missed[:12]} allowed_but_hit {allowed_hit[:6]}")
    res = {"routines": rows, "verdict": "PASS" if ok else "FAIL"}
    swg_evidence.atomic_dump_json(res, out_json, indent=1)
    print(f"[routine_witness] {res['verdict']}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
