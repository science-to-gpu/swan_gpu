#!/usr/bin/env python3
"""Verify all 5 m5_xnl_* fixtures against pinned serial SWAN 41.51 & frozen case.json digests.

Runs each deck case-by-case in a clean temporary run directory, checks:
  1. Manifest declares the EXACT 4 canonical frozen outputs per case (20/20 total across 5 cases;
     never derived from the manifest itself) with valid 64-hex SHA-256 digests
  2. deck_sha256 and all input sha256 digests match case.json
  3. serial oracle exe_sha256 matches case.json["reference"]["exe_sha256"]
  4. exit_code == 0, norm_end present, zero Severe/Terminating errors in PRINT, expected IQUAD echoed
  5. EVERY one of the 20 required frozen outputs (.hot, .mat, .tab, .spc) matches byte-for-byte
  6. non-trivial wave field and non-zero REDQUAD in .tab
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

# Canonical fixed expectation: 5 cases x 4 required outputs = 20/20 (NEVER derived from manifest!).
CASES: tuple[tuple[str, int, tuple[str, ...]], ...] = (
    ("m5_xnl_mdia4", 4, ("m5_xnl_mdia4.mat", "m5_xnl_mdia4.spc", "m5_xnl_mdia4.tab", "swg_final.hot")),
    ("m5_xnl_exp8", 8, ("m5_xnl_exp8.mat", "m5_xnl_exp8.spc", "m5_xnl_exp8.tab", "swg_final.hot")),
    ("m5_xnl_wrt51", 51, ("m5_xnl_wrt51.mat", "m5_xnl_wrt51.spc", "m5_xnl_wrt51.tab", "swg_final.hot")),
    ("m5_xnl_wrt52", 52, ("m5_xnl_wrt52.mat", "m5_xnl_wrt52.spc", "m5_xnl_wrt52.tab", "swg_final.hot")),
    ("m5_xnl_wrt53", 53, ("m5_xnl_wrt53.mat", "m5_xnl_wrt53.spc", "m5_xnl_wrt53.tab", "swg_final.hot")),
)
TOTAL_EXPECTED_OUTPUTS = sum(len(outs) for _, _, outs in CASES)
assert TOTAL_EXPECTED_OUTPUTS == 20
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def parse_tab(tab_path: Path) -> tuple[int, float, float]:
    rows = 0
    max_hs = -1.0
    max_rq = 0.0
    for line in tab_path.read_text(encoding="ascii", errors="replace").splitlines():
        s = line.strip()
        if not s or s.startswith("%"):
            continue
        toks = s.split()
        if len(toks) < 10:
            continue
        try:
            hs = float(toks[3])
            rq = abs(float(toks[9]))
        except ValueError:
            continue
        if math.isfinite(hs) and math.isfinite(rq):
            if hs > max_hs:
                max_hs = hs
            if rq > max_rq:
                max_rq = rq
            rows += 1
    return rows, max_hs, max_rq


def validate_manifest_outputs(cname: str, m: dict[str, object], expected_outputs: tuple[str, ...]) -> tuple[bool, str, dict[str, str]]:
    ref = m.get("reference")
    if not isinstance(ref, dict) or not isinstance(ref.get("outputs"), dict):
        return False, "case.json has no frozen reference.outputs dict", {}
    raw_outs = ref["outputs"]
    got_keys = set(str(k) for k in raw_outs.keys())
    want_keys = set(expected_outputs)
    missing = sorted(want_keys - got_keys)
    extra = sorted(got_keys - want_keys)
    if missing or extra:
        parts = []
        if missing:
            parts.append(f"missing required reference.outputs: {missing}")
        if extra:
            parts.append(f"unexpected reference.outputs: {extra}")
        return False, "; ".join(parts), {}
    checked: dict[str, str] = {}
    for fname in expected_outputs:
        digest = raw_outs.get(fname)
        if not isinstance(digest, str) or not SHA256_RE.match(digest):
            return False, f"invalid sha256 digest for {fname}: {digest!r}", {}
        checked[fname] = digest
    return True, "", checked


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--oracle", required=True, help="Path to pinned serial SWAN 41.51 executable")
    ap.add_argument("--work-dir", required=True, help="Temporary run directory root (case subdirs deleted after check)")
    ap.add_argument("--cases-root", default=str(ROOT / "tests" / "cases"), help="Root containing m5_xnl_* case dirs")
    ap.add_argument("--cpus", default=os.environ.get("SWG_CPUS", "3,9"), help="CPU set for taskset")
    ap.add_argument("--json", default="", help="Optional summary JSON output path")
    args = ap.parse_args()

    oracle_bin = Path(args.oracle).resolve()
    if not oracle_bin.is_file() or not os.access(oracle_bin, os.X_OK):
        sys.stderr.write(f"[FAIL] Pinned serial oracle executable not found: {oracle_bin}\n")
        return 2
    exe_sha = ev.sha256_file(oracle_bin)

    cases_root = Path(args.cases_root).resolve()
    work_root = Path(args.work_dir).resolve()
    work_root.mkdir(parents=True, exist_ok=True)

    # Pre-validate ALL 5 manifests up front against canonical fixed output sets (20/20 required).
    manifests: list[tuple[str, int, tuple[str, ...], Path, dict[str, object] | None, dict[str, str], str]] = []
    manifest_fail = False
    for cname, want_iquad, expected_outputs in CASES:
        cdir = cases_root / cname
        mpath = cdir / "case.json"
        if not mpath.is_file():
            manifests.append((cname, want_iquad, expected_outputs, cdir, None, {}, "missing case.json"))
            manifest_fail = True
            continue
        m = ev.load_strict(mpath)
        ok_m, msg_m, want_outs = validate_manifest_outputs(cname, m, expected_outputs)
        if not ok_m:
            manifests.append((cname, want_iquad, expected_outputs, cdir, m, {}, msg_m))
            manifest_fail = True
            continue
        ref_exe = m["reference"].get("exe_sha256")
        if ref_exe != exe_sha:
            manifests.append((
                cname, want_iquad, expected_outputs, cdir, m, want_outs,
                f"oracle sha256 {exe_sha[:12]} != frozen {str(ref_exe)[:12]}",
            ))
            manifest_fail = True
            continue
        deck_path = cdir / str(m["deck"])
        if not deck_path.is_file() or ev.sha256_file(deck_path) != m["deck_sha256"]:
            manifests.append((cname, want_iquad, expected_outputs, cdir, m, want_outs, "deck_sha256 mismatch"))
            manifest_fail = True
            continue
        manifests.append((cname, want_iquad, expected_outputs, cdir, m, want_outs, ""))

    passed_cases = 0
    failed_cases = 0
    outputs_checked = 0
    outputs_matched = 0
    case_reports: list[dict[str, object]] = []

    for cname, want_iquad, expected_outputs, cdir, m, want_outs, pre_err in manifests:
        total_here = len(expected_outputs)
        if pre_err or manifest_fail or m is None:
            err_msg = pre_err if pre_err else "aborted due to manifest validation failure in suite"
            failed_cases += 1
            print(f"[FAIL] oracle_frozen:{cname}: {err_msg}")
            case_reports.append({
                "case": cname,
                "iquad": want_iquad,
                "ok": False,
                "matched_outputs": 0,
                "expected_outputs": total_here,
                "tab_rows": 0,
                "max_hs": -1.0,
                "max_redquad": 0.0,
                "error": err_msg,
            })
            continue

        deck_path = cdir / str(m["deck"])
        rd = work_root / cname
        if rd.exists():
            shutil.rmtree(rd)
        rd.mkdir(parents=True, exist_ok=True)

        ok = True
        err_msg = ""
        matched_here = 0
        tab_rows = 0
        max_hs = -1.0
        max_rq = 0.0
        wall_s = 0.0
        try:
            shutil.copyfile(deck_path, rd / "INPUT")
            for ent in m["inputs"]:
                src_p = ROOT / str(ent["src"])
                if not src_p.is_file() or ev.sha256_file(src_p) != ent["sha256"]:
                    ok = False
                    err_msg = f"input {ent['name']} sha256 mismatch"
                    break
                shutil.copyfile(src_p, rd / str(ent["name"]))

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
                sev = len(re.findall(r"(?:Severe error|Terminating error|\*\* Error)", ptxt))
                if sev != 0:
                    ok = False
                    err_msg = f"PRINT reported {sev} error(s)"
                iq_m = re.search(r"IQUAD\s*=\s*(\d+)", ptxt)
                if ok and (not iq_m or int(iq_m.group(1)) != want_iquad):
                    ok = False
                    err_msg = f"PRINT IQUAD={iq_m.group(1) if iq_m else None} != want {want_iquad}"

            if ok:
                for fname in expected_outputs:
                    outputs_checked += 1
                    want_sha = want_outs[fname]
                    fpath = rd / fname
                    if not fpath.is_file():
                        ok = False
                        err_msg = f"missing output {fname}"
                        continue
                    got_sha = ev.sha256_file(fpath)
                    if got_sha != want_sha:
                        ok = False
                        err_msg = f"sha256 mismatch on {fname}: got {got_sha[:12]} != want {want_sha[:12]}"
                    else:
                        outputs_matched += 1
                        matched_here += 1

            tab_name = f"{cname}.tab"
            if ok:
                tab_rows, max_hs, max_rq = parse_tab(rd / tab_name)
                if tab_rows <= 0 or max_hs <= 0.01 or max_rq <= 0.0:
                    ok = False
                    err_msg = f"trivial field in {tab_name} (rows={tab_rows}, hs={max_hs}, redquad={max_rq})"
            if ok and matched_here != total_here:
                ok = False
                err_msg = f"matched {matched_here}/{total_here} outputs"
        finally:
            if rd.exists():
                shutil.rmtree(rd)

        if ok:
            passed_cases += 1
            print(
                f"[PASS] oracle_frozen:{cname} (IQUAD={want_iquad}, {matched_here}/{total_here} sha256 exact, "
                f"rows={tab_rows}, max_hs={max_hs:.4f}, max_redquad={max_rq:.3e}, wall={wall_s:.2f}s)"
            )
        else:
            failed_cases += 1
            print(f"[FAIL] oracle_frozen:{cname}: {err_msg}")
        case_reports.append({
            "case": cname,
            "iquad": want_iquad,
            "ok": ok,
            "matched_outputs": matched_here,
            "expected_outputs": total_here,
            "tab_rows": tab_rows,
            "max_hs": round(max_hs, 6),
            "max_redquad": max_rq,
            "error": err_msg,
        })

    all_ok = (
        failed_cases == 0
        and passed_cases == len(CASES)
        and outputs_checked == TOTAL_EXPECTED_OUTPUTS
        and outputs_matched == TOTAL_EXPECTED_OUTPUTS
    )
    print(
        f"ORACLE_FROZEN SUMMARY: cases={passed_cases}/{len(CASES)} "
        f"outputs_sha256={outputs_matched}/{TOTAL_EXPECTED_OUTPUTS} (checked={outputs_checked}) "
        f"exe_sha256={exe_sha[:12]}"
    )

    if args.json:
        ev.atomic_dump_json(
            {
                "lane": "stage2-xnl-exact",
                "status": "PASS" if all_ok else "FAIL",
                "exe_sha256": exe_sha,
                "cases_passed": passed_cases,
                "cases_total": len(CASES),
                "outputs_matched": outputs_matched,
                "outputs_checked": outputs_checked,
                "outputs_expected": TOTAL_EXPECTED_OUTPUTS,
                "cases": case_reports,
            },
            Path(args.json),
            indent=1,
        )

    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
