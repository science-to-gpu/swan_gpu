#!/usr/bin/env python3
"""Branch witness for the m5_setup_* oracle decks (lane stage2-setup-surfbeat).

Runs ONE deck on a coverage twin of the pinned oracle (pristine SWAN 41.51 source, gfortran -O --coverage; the twin is
only a witness of WHICH lines execute, never a reference for values) and checks the deck manifest's
`m5_setup.gcov_witness` list:

  [source_file, pattern, occurrence, mode, label]
    source_file  compiled source name in the coverage build (swancom1.f, SwanIEM.f90, ...)
    pattern      substring of the source line (gcov text after the line number)
    occurrence   1-based index among the lines that contain the pattern
    mode         "line": execution count > 0
                 "both": every branch recorded on that line taken at least once (true AND false outcome seen)
    label        free text

Usage: gcov_witness.py <case> <cov_build_dir> <fresh_run_dir> <out_json>
Exit 0 only when every witness holds.  gcda files of the coverage build are deleted before the run (per-deck counts).
"""
import json
import os
import re
import shutil
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "tests", "lib"))
import swg_evidence  # noqa: E402


def gcov_lines(path):
    """[(count or None, lineno, text, [branch_counts])] from a `gcov -b -c` file."""
    out = []
    cur = None
    with open(path, errors="replace") as f:
        for raw in f:
            m = re.match(r"^\s*([^:]+):\s*(\d+):(.*)$", raw.rstrip("\n"))
            if m:
                c = m.group(1).strip()
                count = None if c in ("-",) else (0 if c.startswith("#") or c.startswith("=") else int(c.rstrip("*")))
                cur = [count, int(m.group(2)), m.group(3), []]
                out.append(cur)
                continue
            b = re.match(r"^branch\s+\d+\s+(taken|never executed)\s*(\d+)?", raw)
            if b and cur is not None:
                cur[3].append(int(b.group(2)) if b.group(1) == "taken" and b.group(2) else 0)
    return out


def main():
    case, cov, rundir, out_json = sys.argv[1:5]
    m = swg_evidence.load_strict(os.path.join(ROOT, "tests", "cases", case, "case.json"))
    wit = m["m5_setup"]["gcov_witness"]
    if not wit:
        sys.exit(f"[gcov_witness] {case}: empty witness list")
    for f in os.listdir(cov):
        if f.endswith(".gcda"):
            os.unlink(os.path.join(cov, f))
    if os.path.exists(rundir) and os.listdir(rundir):
        sys.exit(f"[gcov_witness] run dir not empty: {rundir}")
    subprocess.run([sys.executable, os.path.join(ROOT, "oracle", "tools", "caseman.py"), "stage", case, rundir], check=True)
    cpus = os.environ.get("SWG_CPUS", "")
    cmd = ["timeout", str(m.get("timeout_s", 600)), "nice", "-n", "19"] + (["taskset", "-c", cpus] if cpus else []) + \
          [os.path.join(cov, "swan.exe")]
    with open(os.path.join(rundir, "console.log"), "w") as con:
        rc = subprocess.run(cmd, cwd=rundir, stdout=con, stderr=subprocess.STDOUT).returncode
    norm_end = os.path.exists(os.path.join(rundir, "norm_end"))
    files = sorted({w[0] for w in wit})
    gdir = os.path.join(rundir, "gcov")
    os.makedirs(gdir)
    # gcov resolves sources relative to its cwd: run it in the build dir and move the reports
    subprocess.run(["gcov", "-b", "-c"] + files, cwd=cov, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
    for f in files:
        shutil.move(os.path.join(cov, f + ".gcov"), os.path.join(gdir, f + ".gcov"))
    for f in os.listdir(cov):
        if f.endswith(".gcov"):
            os.unlink(os.path.join(cov, f))
    parsed = {f: gcov_lines(os.path.join(gdir, f + ".gcov")) for f in files}
    rows, ok = [], (rc == 0 and norm_end)
    for (src, pat, occ, mode, label) in wit:
        hits = [ln for ln in parsed[src] if pat in ln[2]]
        row = {"file": src, "pattern": pat, "occurrence": occ, "mode": mode, "label": label}
        if type(occ) is not int or occ < 1 or occ > len(hits):
            row.update(ok=False, why=f"pattern found {len(hits)} times")
        else:
            count, lineno, _text, br = hits[occ - 1]
            row.update(line=lineno, count=count, branches=br)
            if mode == "line":
                row["ok"] = type(count) is int and count > 0
            elif mode == "both":
                row["ok"] = type(count) is int and count > 0 and len(br) >= 2 and all(b > 0 for b in br)
            else:
                row.update(ok=False, why=f"unknown mode {mode}")
        ok = ok and row["ok"]
        rows.append(row)
    res = {"case": case, "exit_code": rc, "norm_end": norm_end, "witness": rows, "verdict": "PASS" if ok else "FAIL"}
    swg_evidence.atomic_dump_json(res, out_json, indent=1)
    for r in rows:
        print(f"[gcov_witness] {case}: {'ok ' if r['ok'] else 'BAD'} {r['file']}:{r.get('line', '?')} "
              f"count={r.get('count')} br={r.get('branches')} {r['label']}")
    print(f"[gcov_witness] {case}: {res['verdict']}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
