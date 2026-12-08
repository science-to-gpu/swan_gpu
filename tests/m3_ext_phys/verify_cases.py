#!/usr/bin/env python3
"""Verify all 10 m3_ext_* fixtures against pinned serial SWAN 41.51 & frozen case.json digests.

Runs each deck case-by-case in a clean temporary run directory, checks:
  1. deck_sha256 and all input sha256 digests match case.json
  2. serial oracle exe_sha256 matches case.json["reference"]["exe_sha256"]
  3. exit_code == 0, norm_end present, zero Severe/Terminating errors in PRINT
  4. EVERY frozen output digest in case.json["reference"]["outputs"] (.hot, .mat, .tab, .spc)
     matches byte-for-byte (40/40 frozen digests across all 10 decks)
  5. non-trivial wave field in .tab (rows > 0, max_hs > 0.01)
Deletes each per-case run directory immediately after checking to stay disk-lean.
"""
from __future__ import annotations

import argparse
import math
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.lib import swg_evidence as ev  # noqa: E402

CASES = (
    "m3_ext_wind_komen",
    "m3_ext_wind_janssen",
    "m3_ext_wind_yan",
    "m3_ext_wcap_westhuysen",
    "m3_ext_surf_salmon",
    "m3_ext_surf_nelson",
    "m3_ext_surf_ruessink",
    "m3_ext_quad_semi",
    "m3_ext_quad3",
    "m3_ext_triad_spb",
)


def parse_tab_hs(tab_path: Path) -> tuple[int, float]:
    rows = 0
    max_hs = -1.0
    for line in tab_path.read_text(encoding="ascii", errors="replace").splitlines():
        s = line.strip()
        if not s or s.startswith("%"):
            continue
        toks = s.split()
        if len(toks) < 4:
            continue
        try:
            hs = float(toks[3])
        except ValueError:
            continue
        if math.isfinite(hs):
            if hs > max_hs:
                max_hs = hs
            rows += 1
    return rows, max_hs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--oracle", required=True, help="Path to pinned serial SWAN 41.51 executable")
    ap.add_argument("--work-dir", required=True, help="Temporary run directory root (case subdirs deleted after check)")
    ap.add_argument("--cpus", default=os.environ.get("SWG_CPUS", "0,1"), help="CPU set for taskset")
    ap.add_argument("--json", default="", help="Optional summary JSON output path")
    args = ap.parse_args()

    oracle_bin = Path(args.oracle).resolve()
    if not oracle_bin.is_file() or not os.access(oracle_bin, os.X_OK):
        sys.stderr.write(f"[FAIL] Pinned serial oracle executable not found: {oracle_bin}\n")
        return 2
    exe_sha = ev.sha256_file(oracle_bin)

    work_root = Path(args.work_dir).resolve()
    work_root.mkdir(parents=True, exist_ok=True)

    passed_cases = 0
    failed_cases = 0
    outputs_checked = 0
    outputs_matched = 0
    case_reports: list[dict[str, object]] = []

    for cname in CASES:
        cdir = ROOT / "tests" / "cases" / cname
        mpath = cdir / "case.json"
        if not mpath.is_file():
            sys.stderr.write(f"[FAIL] {cname}: missing case.json\n")
            failed_cases += 1
            continue
        m = ev.load_strict(mpath)
        ref = m.get("reference")
        if not isinstance(ref, dict) or not isinstance(ref.get("outputs"), dict) or not ref["outputs"]:
            sys.stderr.write(f"[FAIL] {cname}: case.json has no frozen reference.outputs\n")
            failed_cases += 1
            continue

        ref_exe = ref.get("exe_sha256")
        if ref_exe != exe_sha:
            sys.stderr.write(f"[FAIL] {cname}: oracle sha256 {exe_sha[:12]} != frozen {str(ref_exe)[:12]}\n")
            failed_cases += 1
            continue

        deck_path = cdir / str(m["deck"])
        if ev.sha256_file(deck_path) != m["deck_sha256"]:
            sys.stderr.write(f"[FAIL] {cname}: deck_sha256 mismatch\n")
            failed_cases += 1
            continue

        rd = work_root / cname
        if rd.exists():
            shutil.rmtree(rd)
        rd.mkdir(parents=True, exist_ok=True)

        ok = True
        err_msg = ""
        try:
            shutil.copyfile(deck_path, rd / "INPUT")
            for ent in m["inputs"]:
                src_p = ROOT / str(ent["src"])
                if ev.sha256_file(src_p) != ent["sha256"]:
                    ok = False
                    err_msg = f"input {ent['name']} sha256 mismatch"
                    break
                shutil.copyfile(src_p, rd / str(ent["name"]))

            wall_s = 0.0
            if ok:
                t0 = time.monotonic()
                cmd = ["timeout", "120", "nice", "-n", "19", "taskset", "-c", args.cpus, str(oracle_bin)]
                proc = subprocess.run(cmd, cwd=str(rd), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False)
                wall_s = round(time.monotonic() - t0, 3)
                if proc.returncode != 0:
                    ok = False
                    err_msg = f"oracle rc={proc.returncode}"

            if ok and not (rd / "norm_end").is_file():
                ok = False
                err_msg = "missing norm_end"

            if ok:
                ptxt = (rd / "PRINT").read_text(encoding="ascii", errors="replace") if (rd / "PRINT").is_file() else ""
                sev = len(re.findall(r"(?:Severe error|Terminating error)", ptxt))
                if sev != 0:
                    ok = False
                    err_msg = f"PRINT reported {sev} severe error(s)"

            matched_here = 0
            total_here = len(ref["outputs"])
            if ok:
                for fname, want_sha in sorted(ref["outputs"].items()):
                    outputs_checked += 1
                    fpath = rd / str(fname)
                    if not fpath.is_file():
                        ok = False
                        err_msg = f"missing output {fname}"
                        continue
                    got_sha = ev.sha256_file(fpath)
                    if got_sha != want_sha:
                        ok = False
                        err_msg = f"sha256 mismatch on {fname}: got {got_sha[:12]} != want {str(want_sha)[:12]}"
                    else:
                        outputs_matched += 1
                        matched_here += 1

            tab_rows = 0
            max_hs = -1.0
            tab_candidates = [f for f in ref["outputs"] if str(f).endswith(".tab")]
            if ok and tab_candidates:
                tab_rows, max_hs = parse_tab_hs(rd / str(tab_candidates[0]))
                if tab_rows <= 0 or max_hs <= 0.01:
                    ok = False
                    err_msg = f"trivial wave field in {tab_candidates[0]} (rows={tab_rows}, max_hs={max_hs})"
        finally:
            if rd.exists():
                shutil.rmtree(rd)

        if ok:
            passed_cases += 1
            print(
                f"[PASS] oracle_frozen:{cname} ({matched_here}/{total_here} sha256 exact, "
                f"rows={tab_rows}, max_hs={max_hs:.4f}, wall={wall_s:.2f}s)"
            )
        else:
            failed_cases += 1
            print(f"[FAIL] oracle_frozen:{cname}: {err_msg}")
        case_reports.append({
            "case": cname,
            "ok": ok,
            "matched_outputs": matched_here,
            "total_outputs": total_here,
            "tab_rows": tab_rows,
            "max_hs": round(max_hs, 6),
            "error": err_msg,
        })

    print(
        f"ORACLE_FROZEN SUMMARY: cases={passed_cases}/{len(CASES)} "
        f"outputs_sha256={outputs_matched}/{outputs_checked} exe_sha256={exe_sha[:12]}"
    )

    if args.json:
        ev.atomic_dump_json(
            {
                "lane": "m3-ext-phys-pack",
                "status": "PASS" if failed_cases == 0 else "FAIL",
                "exe_sha256": exe_sha,
                "cases_passed": passed_cases,
                "cases_total": len(CASES),
                "outputs_matched": outputs_matched,
                "outputs_checked": outputs_checked,
                "cases": case_reports,
            },
            Path(args.json),
            indent=1,
        )

    return 0 if failed_cases == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
