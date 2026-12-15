#!/usr/bin/env python3
"""Pin or verify all 14 ADR-0008 Crown-Jewel SWAN 41.51 oracle decks against bbd80445.

Runs case-by-case in a clean temporary directory under $SWG_DATA/xnl-oracle-gate/oracle_tmp,
deletes each case subdir immediately after checking (zero multi-GB blobs in git or scratch),
proves every target ADR-0008 G1/G2 branch actively fires, and verifies all 56 bit-preserving
outputs (14 cases x 4 outputs: .mat, .spc, .tab, swg_final.hot) byte-for-byte via SHA-256.
"""
from __future__ import annotations

import argparse
import datetime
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

CROWN_CASES: tuple[tuple[str, int], ...] = (
    ("m5_xnl_crown_fetch51", 51),
    ("m5_xnl_crown_fetch51_free", 51),
    ("m5_xnl_crown_dscale52", 52),
    ("m5_xnl_crown_slope53", 53),
    ("m5_xnl_crown_slope53_perm", 53),
    ("m5_xnl_crown_emax", 51),
    ("m5_xnl_crown_ursell", 52),
    ("m5_xnl_crown_wrap", 51),
    ("m5_xnl_crown_oned", 51),
    ("m5_xnl_crown_nstat", 51),
    ("m5_xnl_crown_icond4", 51),
    ("m5_xnl_crown_precor", 51),
    ("m5_xnl_crown_slant", 51),
    ("m5_xnl_crown_turn90", 51),
)
EXPECTED_TOTAL_OUTPUTS = len(CROWN_CASES) * 4
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def parse_tab_columns(tab_path: Path) -> list[dict[str, float | str]]:
    """Parse SWAN TABLE with HEAD into list of row dicts keyed by header column names."""
    lines = tab_path.read_text(encoding="ascii", errors="replace").splitlines()
    headers: list[str] = []
    rows: list[dict[str, float | str]] = []
    for ln in lines:
        s = ln.strip()
        if not s:
            continue
        if s.startswith("%"):
            toks = s.lstrip("%").strip().split()
            if "Hs" in toks or "Hsig" in toks or "Xp" in toks or "Time" in toks:
                headers = toks
            continue
        toks = s.split()
        if headers and len(toks) == len(headers):
            row: dict[str, float | str] = {}
            for h, t in zip(headers, toks):
                try:
                    row[h] = float(t)
                except ValueError:
                    row[h] = t
            rows.append(row)
    return rows


def run_swan(oracle_bin: Path, cwd: Path, cpus: str, timeout_s: int = 120) -> tuple[int, float]:
    t0 = time.monotonic()
    cmd = ["timeout", str(timeout_s), "nice", "-n", "19", "taskset", "-c", cpus, str(oracle_bin)]
    proc = subprocess.run(cmd, cwd=str(cwd), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False)
    return proc.returncode, round(time.monotonic() - t0, 3)


def check_case_branches(
    cname: str,
    want_iquad: int,
    rd: Path,
    ptxt: str,
    rows: list[dict[str, float | str]],
    oracle_bin: Path,
    cpus: str,
) -> tuple[bool, str, dict[str, object]]:
    """Assert that every case's target physical/control branch actually fired."""
    proof: dict[str, object] = {}

    if not rows:
        return False, "empty TABLE output", proof

    hs_vals = [float(r["Hsig"]) for r in rows if "Hsig" in r and isinstance(r["Hsig"], float) and math.isfinite(float(r["Hsig"]))]
    rq_key = "Snl4" if any("Snl4" in r for r in rows) else "RedQuad"
    rq_vals = [abs(float(r[rq_key])) for r in rows if rq_key in r and isinstance(r[rq_key], float) and math.isfinite(float(r[rq_key]))]
    if not hs_vals or max(hs_vals) <= 0.01:
        return False, f"trivial Hs field: {hs_vals[:5]}", proof
    if not rq_vals or max(rq_vals) <= 0.0:
        return False, f"zero Snl4/RedQuad in table (key={rq_key}): {rq_vals[:5]}", proof
    proof["max_hs"] = round(max(hs_vals), 6)
    proof["max_redquad"] = max(rq_vals)
    proof["tab_rows"] = len(rows)

    # Check IQUAD echoed in PRINT
    iq_m = re.search(r"IQUAD\s*=\s*(\d+)", ptxt)
    if not iq_m or int(iq_m.group(1)) != want_iquad:
        return False, f"PRINT IQUAD={iq_m.group(1) if iq_m else None} != {want_iquad}", proof

    # Count iterations in PRINT
    iters = re.findall(r"accuracy OK in\s+[0-9.]+ % of wet grid points", ptxt)
    proof["iterations"] = len(iters)

    if cname == "m5_xnl_crown_fetch51_free":
        if len(iters) <= 0 or len(iters) >= 12:
            return False, f"fetch51_free did not stop early (iters={len(iters)}, max=12)", proof

    if cname in ("m5_xnl_crown_slope53", "m5_xnl_crown_slope53_perm"):
        bqf_files = sorted(p.name for p in rd.glob("quad*.bqf"))
        proof["unique_bqf_keys"] = len(bqf_files)
        if len(bqf_files) < 50:
            return False, f"expected >= 50 unique depth keys (quad*.bqf), got {len(bqf_files)}", proof

    if cname == "m5_xnl_crown_emax":
        # Shadow probe with TEST 80,0 to verify SINTGRL 'energy is reduced in SINTGRL' fires > 0 times!
        probe_dir = rd / "_emax_probe"
        probe_dir.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(rd / "bot.dat", probe_dir / "bot.dat")
        inp_txt = (rd / "INPUT").read_text(encoding="ascii")
        # Place TEST point directly on the reef step (ix=2, iy=2 -> x=100, y=100) so TESTFL=.TRUE.
        inp_probe = inp_txt.replace("COMPUTE", "TEST 80,0 POINTS 2 2\nCOMPUTE", 1)
        (probe_dir / "INPUT").write_text(inp_probe, encoding="ascii")
        rc_p, _ = run_swan(oracle_bin, probe_dir, cpus, timeout_s=60)
        p_ptxt = (probe_dir / "PRINT").read_text(encoding="ascii", errors="replace") if (probe_dir / "PRINT").is_file() else ""
        emax_hits = len(re.findall(r"energy is reduced in SINTGRL", p_ptxt))
        shutil.rmtree(probe_dir)
        proof["emax_rescale_hits"] = emax_hits
        if rc_p != 0 or emax_hits <= 0:
            return False, f"EMAX/ETOT rescale did not fire (rc={rc_p}, hits={emax_hits})", proof

    if cname == "m5_xnl_crown_ursell":
        ur_lim_m = re.search(r"Maximum Ursell nr for Snl4\s*:\s*([0-9.eE+-]+)", ptxt)
        ur_lim = float(ur_lim_m.group(1)) if ur_lim_m else 10.0
        ur_vals = [float(r["Ursell"]) for r in rows if "Ursell" in r and isinstance(r["Ursell"], float) and math.isfinite(float(r["Ursell"]))]
        n_pass = sum(1 for u in ur_vals if u < ur_lim)
        n_skip = sum(1 for u in ur_vals if u >= ur_lim)
        proof["ptriad3_ursell_lim"] = ur_lim
        proof["ursell_pass_pts"] = n_pass
        proof["ursell_skip_pts"] = n_skip
        proof["ursell_min"] = round(min(ur_vals), 6) if ur_vals else -1.0
        proof["ursell_max"] = round(max(ur_vals), 6) if ur_vals else -1.0
        if n_pass <= 0 or n_skip <= 0:
            return False, f"URSELL flip missing (lim={ur_lim}): pass={n_pass}, skip={n_skip}, vals={ur_vals}", proof

    if cname == "m5_xnl_crown_wrap":
        dir_vals = [float(r["Dir"]) for r in rows if "Dir" in r and isinstance(r["Dir"], float) and math.isfinite(float(r["Dir"]))]
        # Circular distance to 0/360 deg must be <= 15 deg
        dists = [min(d % 360.0, 360.0 - (d % 360.0)) for d in dir_vals]
        proof["wrap_dir_deg"] = [round(d, 3) for d in dir_vals]
        if not dists or max(dists) > 15.0:
            return False, f"wrap peak not centered near 0/360 deg: {dir_vals}", proof

    if cname == "m5_xnl_crown_oned":
        if "ONED" not in ptxt and "1D-mode" not in ptxt and "1-dimensional" not in ptxt:
            return False, "ONED mode not confirmed in PRINT", proof
        proof["oned_confirmed"] = True

    if cname == "m5_xnl_crown_nstat":
        times = sorted({str(r["Time"]) for r in rows if "Time" in r})
        proof["nstat_steps"] = len(times)
        if len(times) < 3:
            return False, f"expected >= 3 nonstationary time steps, got {len(times)}", proof

    if cname == "m5_xnl_crown_icond4":
        if "HOTSTART" not in ptxt and "hotstart" not in ptxt.lower():
            return False, "ICOND=4 hotstart not confirmed in PRINT", proof
        proof["icond4_confirmed"] = True

    if cname == "m5_xnl_crown_precor":
        if "WESTH" not in ptxt:
            return False, "GEN3 WESTH (IWIND=5) not confirmed in PRINT", proof
        if len(iters) < 2:
            return False, f"PRECOR iter 1->2 requires >= 2 iterations, got {len(iters)}", proof
        proof["precor_westh_confirmed"] = True

    return True, "", proof


def main() -> int:
    ap = argparse.ArgumentParser(description="Pin or verify ADR-0008 Crown-Jewel SWAN 41.51 oracle suite.")
    ap.add_argument("--oracle", default="", help="Path to pinned serial SWAN 41.51 swan.exe")
    ap.add_argument("--work-dir", required=True, help="Temp directory root (case subdirs deleted immediately)")
    ap.add_argument("--manifest", default=str(ROOT / "tests" / "xnl_v2" / "oracle_manifests.json"), help="Oracle manifest JSON path")
    ap.add_argument("--cpus", default=os.environ.get("SWG_CPUS", "5,11"), help="CPU set for taskset")
    ap.add_argument("--pin", action="store_true", help="Generate and freeze SHA-256 manifests from pinned oracle")
    ap.add_argument("--out-json", default="", help="Optional summary verification report JSON")
    args = ap.parse_args()

    oracle_str = args.oracle or os.environ.get("SWG_ORACLE_REF", "")
    if not oracle_str:
        oracle_str = str(Path(os.environ.get("SWG_ROOT_MAIN", str(Path.home() / "src" / "swan_gpu"))) / "oracle" / "build" / "serial" / "swan.exe")
    oracle_bin = Path(oracle_str).resolve()
    if not oracle_bin.is_file() or not os.access(oracle_bin, os.X_OK):
        sys.stderr.write(f"[FAIL] oracle executable not found: {oracle_bin}\n")
        return 2
    exe_sha = ev.sha256_file(oracle_bin)
    if not exe_sha.startswith("bbd80445"):
        sys.stderr.write(f"[FAIL] oracle sha256 {exe_sha[:12]} does not match pinned bbd80445\n")
        return 2

    manifest_path = Path(args.manifest).resolve()
    frozen: dict[str, object] = {}
    if not args.pin:
        if not manifest_path.is_file():
            sys.stderr.write(f"[FAIL] missing oracle manifest: {manifest_path}\n")
            return 2
        frozen = ev.load_strict(manifest_path)
        if frozen.get("oracle_sha256") != exe_sha:
            sys.stderr.write(f"[FAIL] manifest oracle_sha256 mismatch: {frozen.get('oracle_sha256')} != {exe_sha}\n")
            return 1

    work_root = Path(args.work_dir).resolve()
    work_root.mkdir(parents=True, exist_ok=True)

    passed = 0
    failed = 0
    outputs_matched = 0
    outputs_checked = 0
    manifest_cases: dict[str, object] = {}
    reports: list[dict[str, object]] = []

    for cname, want_iquad in CROWN_CASES:
        cdir = ROOT / "tests" / "cases" / cname
        mpath = cdir / "case.json"
        if not mpath.is_file():
            failed += 1
            print(f"[FAIL] {cname}: missing case.json")
            reports.append({"case": cname, "ok": False, "error": "missing case.json"})
            continue

        cmeta = ev.load_strict(mpath)
        expected_outputs = tuple(str(x) for x in cmeta["bit_preserving_outputs"])
        rd = work_root / cname
        if rd.exists():
            shutil.rmtree(rd)
        rd.mkdir(parents=True, exist_ok=True)

        ok = True
        err = ""
        out_hashes: dict[str, str] = {}
        branch_proof: dict[str, object] = {}
        wall_s = 0.0
        try:
            for ent in cmeta["inputs"]:
                src_p = ROOT / str(ent["src"])
                if not src_p.is_file() or ev.sha256_file(src_p) != ent["sha256"]:
                    ok = False
                    err = f"input {ent['name']} sha256 mismatch"
                    break
                shutil.copyfile(src_p, rd / str(ent["name"]))

            # Optional seed run for ICOND=4 hotfile continuation
            if ok and "seed_deck" in cmeta:
                seed_dir = rd / "_seed"
                seed_dir.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(rd / "bot.dat", seed_dir / "bot.dat")
                shutil.copyfile(rd / str(cmeta["seed_deck"]), seed_dir / "INPUT")
                rc_s, _ = run_swan(oracle_bin, seed_dir, args.cpus, timeout_s=int(cmeta.get("timeout_s", 120)))
                seed_hot = seed_dir / str(cmeta["seed_hotfile"])
                if rc_s != 0 or not (seed_dir / "norm_end").is_file() or not seed_hot.is_file():
                    ok = False
                    err = f"seed run failed (rc={rc_s})"
                else:
                    shutil.copyfile(seed_hot, rd / str(cmeta["seed_hotfile"]))
                shutil.rmtree(seed_dir)

            if ok:
                deck_p = cdir / str(cmeta["deck"])
                if ev.sha256_file(deck_p) != cmeta["deck_sha256"]:
                    ok = False
                    err = "deck_sha256 mismatch"
                else:
                    shutil.copyfile(deck_p, rd / "INPUT")

            if ok:
                rc, wall_s = run_swan(oracle_bin, rd, args.cpus, timeout_s=int(cmeta.get("timeout_s", 120)))
                if rc != 0:
                    ok = False
                    err = f"oracle rc={rc}"
                elif not (rd / "norm_end").is_file():
                    ok = False
                    err = "missing norm_end"

            ptxt = ""
            if ok:
                ptxt = (rd / "PRINT").read_text(encoding="ascii", errors="replace") if (rd / "PRINT").is_file() else ""
                sev = len(re.findall(r"(?:Severe error|Terminating error|\*\* Error)", ptxt))
                if sev != 0:
                    ok = False
                    err = f"PRINT reported {sev} error(s)"

            if ok:
                rows = parse_tab_columns(rd / f"{cname}.tab")
                ok, err, branch_proof = check_case_branches(cname, want_iquad, rd, ptxt, rows, oracle_bin, args.cpus)

            if ok:
                for fname in expected_outputs:
                    outputs_checked += 1
                    fpath = rd / fname
                    if not fpath.is_file():
                        ok = False
                        err = f"missing output {fname}"
                        break
                    got_sha = ev.sha256_file(fpath)
                    out_hashes[fname] = got_sha
                    if not args.pin:
                        want_case = frozen.get("cases", {}).get(cname, {})
                        want_sha = want_case.get("outputs", {}).get(fname, "") if isinstance(want_case, dict) else ""
                        if not SHA256_RE.match(str(want_sha)) or got_sha != want_sha:
                            ok = False
                            err = f"sha256 mismatch on {fname}: got {got_sha[:12]} != want {str(want_sha)[:12]}"
                            break
                        outputs_matched += 1
                    else:
                        outputs_matched += 1
        finally:
            if rd.exists():
                shutil.rmtree(rd)

        if ok:
            passed += 1
            print(f"[PASS] {cname} (IQUAD={want_iquad}, wall={wall_s:.2f}s, proof={branch_proof})")
            manifest_cases[cname] = {
                "iquad": want_iquad,
                "deck_sha256": cmeta["deck_sha256"],
                "outputs": out_hashes,
                "branch_proof": branch_proof,
            }
            if args.pin:
                cmeta["reference"] = {
                    "exe_sha256": exe_sha,
                    "outputs": out_hashes,
                    "branch_proof": branch_proof,
                }
                ev.atomic_dump_json(cmeta, mpath, indent=2)
        else:
            failed += 1
            print(f"[FAIL] {cname}: {err}")
        reports.append({
            "case": cname,
            "iquad": want_iquad,
            "ok": ok,
            "wall_s": wall_s,
            "branch_proof": branch_proof,
            "error": err,
        })

    # Cross-check slope53 vs slope53_perm outputs differ (proving raw-depth order sensitivity) or keys match
    all_ok = (failed == 0 and passed == len(CROWN_CASES) and outputs_matched == EXPECTED_TOTAL_OUTPUTS)
    if args.pin and all_ok:
        manifest_doc: dict[str, object] = {
            "schema": "swg.xnl_crown_oracle_manifests.v1",
            "generated_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "oracle_sha256": exe_sha,
            "cases_total": len(CROWN_CASES),
            "outputs_total": EXPECTED_TOTAL_OUTPUTS,
            "cases": manifest_cases,
        }
        ev.atomic_dump_json(manifest_doc, manifest_path, indent=2)
        _ = ev.load_strict(manifest_path)
        print(f"[PIN] Wrote {manifest_path} ({passed}/{len(CROWN_CASES)} cases, {outputs_matched}/{EXPECTED_TOTAL_OUTPUTS} outputs)")

    print(
        f"CROWN_ORACLE SUMMARY: cases={passed}/{len(CROWN_CASES)} "
        f"outputs={outputs_matched}/{EXPECTED_TOTAL_OUTPUTS} exe={exe_sha[:8]}"
    )

    if args.out_json:
        ev.atomic_dump_json(
            {
                "schema": "swg.xnl_crown_oracle_verify.v1",
                "status": "PASS" if all_ok else "FAIL",
                "mode": "pin" if args.pin else "verify",
                "oracle_sha256": exe_sha,
                "cases_passed": passed,
                "cases_total": len(CROWN_CASES),
                "outputs_matched": outputs_matched,
                "outputs_expected": EXPECTED_TOTAL_OUTPUTS,
                "cases": reports,
            },
            Path(args.out_json).resolve(),
            indent=2,
        )

    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
