#!/usr/bin/env python3
"""Paired ABBA Interleaved Immutable-Snapshot Timing Harness for ADR-0008 G3.

Runs >= 10 paired interleaved trials (A, B, B, A, ...) to eliminate thermal/clock drift,
computes median, mean, stdev, 95% Student-t CI on candidate us/pt and paired speedup ratio,
and optionally computes true speedup vs the pristine gfortran serial baseline JSON
($SWG_DATA/xnl-oracle-gate/serial_wrt_baseline.json).

Standard-library only (works under `python3 -I -B`, zero `.pyc`).
"""
from __future__ import annotations

import argparse
import datetime
import math
import re
import shlex
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.lib import swg_evidence as ev  # noqa: E402

_T95_TABLE = {
    1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571,
    6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
    11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131,
    16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093, 20: 2.086,
    25: 2.060, 30: 2.042,
}
_US_RE = re.compile(r"us_per_pt\s*=\s*([0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?)")


def t95_crit(df: int) -> float:
    if df <= 0:
        return 0.0
    if df in _T95_TABLE:
        return _T95_TABLE[df]
    if df > 30:
        return 1.960
    for k in sorted(_T95_TABLE.keys()):
        if k >= df:
            return _T95_TABLE[k]
    return 1.960


def summarize_ci95(vals: list[float]) -> dict[str, Any]:
    if len(vals) < 2:
        raise ValueError("need >= 2 values for 95% CI")
    mean_v = statistics.fmean(vals)
    med_v = statistics.median(vals)
    std_v = statistics.stdev(vals)
    ci_half = t95_crit(len(vals) - 1) * (std_v / math.sqrt(len(vals)))
    return {
        "n": len(vals),
        "median": round(med_v, 6),
        "mean": round(mean_v, 6),
        "stdev": round(std_v, 6),
        "ci95_low": round(mean_v - ci_half, 6),
        "ci95_high": round(mean_v + ci_half, 6),
        "min": round(min(vals), 6),
        "max": round(max(vals), 6),
        "samples": [round(x, 6) for x in vals],
    }


def git_provenance() -> dict[str, Any]:
    sha = subprocess.run(
        ["git", "-C", str(ROOT), "rev-parse", "HEAD"],
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, check=False,
    ).stdout.strip()
    dirty_out = subprocess.run(
        ["git", "-C", str(ROOT), "status", "--porcelain"],
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, check=False,
    ).stdout.strip()
    return {"git_sha": sha or "unknown", "dirty": bool(dirty_out)}


def gpu_provenance() -> str:
    proc = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, check=False,
    )
    if proc.returncode == 0 and proc.stdout.strip():
        return proc.stdout.strip().splitlines()[0]
    return "cpu-only-or-unavailable"


def run_one_sample(cmd_str: str, n_pts: int, timeout_s: int) -> float:
    """Execute one benchmark command and extract us_per_pt from stdout or wall-clock / n_pts."""
    argv = shlex.split(cmd_str)
    t0 = time.perf_counter()
    proc = subprocess.run(
        ["timeout", str(timeout_s), *argv],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=False,
    )
    dt_us = (time.perf_counter() - t0) * 1.0e6
    if proc.returncode != 0:
        raise RuntimeError(f"command failed rc={proc.returncode}: {cmd_str}\n{proc.stdout[-500:]}")
    m = _US_RE.search(proc.stdout)
    if m:
        val = float(m.group(1))
        if not math.isfinite(val) or val <= 0.0:
            raise ValueError(f"invalid parsed us_per_pt={val} from {cmd_str}")
        return val
    return dt_us / float(max(1, n_pts))


def run_paired_abba(
    baseline_cmd: str,
    candidate_cmd: str,
    trials: int,
    n_pts: int,
    timeout_s: int,
    serial_baseline_json: str = "",
    serial_mode: str = "iquad51_deep",
) -> dict[str, Any]:
    if trials < 10:
        raise ValueError(f"ADR-0008 G3 requires >= 10 paired trials (got {trials})")

    # 1 warmup pair (discarded)
    _ = run_one_sample(baseline_cmd, n_pts, timeout_s)
    _ = run_one_sample(candidate_cmd, n_pts, timeout_s)

    base_us: list[float] = []
    cand_us: list[float] = []
    order_log: list[str] = []

    for i in range(trials):
        # ABBA interleaving: even trials run A then B; odd trials run B then A
        if i % 2 == 0:
            a_val = run_one_sample(baseline_cmd, n_pts, timeout_s)
            b_val = run_one_sample(candidate_cmd, n_pts, timeout_s)
            order_log.append("AB")
        else:
            b_val = run_one_sample(candidate_cmd, n_pts, timeout_s)
            a_val = run_one_sample(baseline_cmd, n_pts, timeout_s)
            order_log.append("BA")
        base_us.append(a_val)
        cand_us.append(b_val)

    ratios = [a / b for a, b in zip(base_us, cand_us)]
    base_stat = summarize_ci95(base_us)
    cand_stat = summarize_ci95(cand_us)
    ratio_stat = summarize_ci95(ratios)

    report: dict[str, Any] = {
        "schema": "swg.xnl_paired_bench.v1",
        "status": "PASS",
        "label": "M",
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "provenance": git_provenance(),
        "gpu": gpu_provenance(),
        "interleaving": "ABBA",
        "order_log": order_log,
        "n_paired_trials": trials,
        "n_pts": n_pts,
        "baseline_us_per_pt": base_stat,
        "candidate_us_per_pt": cand_stat,
        "paired_speedup_ratio": ratio_stat,
    }

    if serial_baseline_json:
        sdoc = ev.load_strict(Path(serial_baseline_json).resolve())
        smode = sdoc.get("modes", {}).get(serial_mode)
        if not isinstance(smode, dict) or not ev.is_exact_num(smode.get("median_ms_per_pt")):
            raise ValueError(f"serial baseline missing mode {serial_mode!r}")
        serial_us = float(smode["median_ms_per_pt"]) * 1000.0
        cand_med_us = float(cand_stat["median"])
        report["serial_gfortran_ref"] = {
            "path": str(Path(serial_baseline_json).resolve()),
            "oracle_sha256": sdoc.get("oracle_sha256", ""),
            "mode": serial_mode,
            "median_us_per_pt": round(serial_us, 3),
            "candidate_speedup_vs_gfortran": round(serial_us / cand_med_us, 3) if cand_med_us > 0.0 else 0.0,
        }

    return report


def run_selftest(serial_baseline_json: str = "") -> int:
    # 1. Fail-closed check: trials < 10 MUST raise ValueError
    try:
        run_paired_abba("true", "true", trials=9, n_pts=1, timeout_s=10)
        sys.stderr.write("[FAIL] selftest accepted trials=9 (<10)\n")
        return 1
    except ValueError:
        pass

    # 2. Deterministic synthetic paired ABBA run (10 trials)
    cmd_a = f"{sys.executable} -I -B -c 'print(\"us_per_pt=500.0\")'"
    cmd_b = f"{sys.executable} -I -B -c 'print(\"us_per_pt=100.0\")'"
    rep = run_paired_abba(
        cmd_a, cmd_b, trials=10, n_pts=1000, timeout_s=15,
        serial_baseline_json=serial_baseline_json,
    )
    if rep["n_paired_trials"] != 10:
        sys.stderr.write(f"[FAIL] selftest expected 10 trials, got {rep['n_paired_trials']}\n")
        return 1
    if rep["order_log"][:4] != ["AB", "BA", "AB", "BA"]:
        sys.stderr.write(f"[FAIL] selftest bad ABBA order: {rep['order_log']}\n")
        return 1
    if abs(rep["paired_speedup_ratio"]["median"] - 5.0) > 1.0e-6:
        sys.stderr.write(f"[FAIL] selftest expected speedup 5.0, got {rep['paired_speedup_ratio']}\n")
        return 1
    print(
        f"[PASS] run_xnl_bench --selftest: ABBA 10-trial paired ratio={rep['paired_speedup_ratio']['median']:.2f}x, "
        f"trials<10 fail-closed verified"
    )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Paired ABBA benchmark harness for ADR-0008 G3.")
    ap.add_argument("--selftest", action="store_true", help="Run paired harness self-test")
    ap.add_argument("--baseline-cmd", default="", help="Baseline command printing us_per_pt=<val>")
    ap.add_argument("--candidate-cmd", default="", help="Candidate command printing us_per_pt=<val>")
    ap.add_argument("--trials", type=int, default=12, help="Paired trials (>= 10 required)")
    ap.add_argument("--n-pts", type=int, default=1000, help="Fallback point count if stdout has no us_per_pt=")
    ap.add_argument("--timeout", type=int, default=120, help="Per-invocation timeout (s)")
    ap.add_argument("--serial-baseline-json", default="", help="Optional serial_wrt_baseline.json for gfortran ratio")
    ap.add_argument("--serial-mode", default="iquad51_deep", help="Mode key inside serial_wrt_baseline.json")
    ap.add_argument("--out-json", default="", help="Output JSON report path")
    args = ap.parse_args()

    if args.selftest:
        return run_selftest(args.serial_baseline_json)

    if not args.baseline_cmd or not args.candidate_cmd:
        sys.stderr.write("[FAIL] --baseline-cmd and --candidate-cmd are required (or use --selftest)\n")
        return 2

    rep = run_paired_abba(
        args.baseline_cmd,
        args.candidate_cmd,
        trials=args.trials,
        n_pts=args.n_pts,
        timeout_s=args.timeout,
        serial_baseline_json=args.serial_baseline_json,
        serial_mode=args.serial_mode,
    )
    if args.out_json:
        out_p = Path(args.out_json).resolve()
        out_p.parent.mkdir(parents=True, exist_ok=True)
        ev.atomic_dump_json(rep, out_p, indent=2)
        _ = ev.load_strict(out_p)

    print(
        f"[PASS] paired_bench ({args.trials} ABBA trials): "
        f"base={rep['baseline_us_per_pt']['median']:.2f} us/pt, "
        f"cand={rep['candidate_us_per_pt']['median']:.2f} us/pt, "
        f"speedup={rep['paired_speedup_ratio']['median']:.2f}x "
        f"(CI95=[{rep['paired_speedup_ratio']['ci95_low']:.2f}, {rep['paired_speedup_ratio']['ci95_high']:.2f}])"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
