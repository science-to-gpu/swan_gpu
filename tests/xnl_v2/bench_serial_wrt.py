#!/usr/bin/env python3
"""True pristine gfortran serial SWAN 41.51 WRT/XNL timing baseline (ADR-0008 G3 denominator).

Compiles tests/xnl_v2/xnl_serial_bench_driver.f90 linked VERBATIM against the pinned
serial SWAN 41.51 object files (oracle/build/serial/*.o, zero edits to external/) and
benchmarks XNL_MAIN on MSC=31, MDC=36 (0.04-1.0 Hz, full circle) for:
  - IQUAD=51 (deep, d=50 m)
  - IQUAD=52 (deep + WAM/HH depth scaling Q_DSCALE, d=15 m)
  - IQUAD=53 (full finite-depth XC_HH, d=10 m)
over >= 10 paired trials on a pinned CPU core (default core 5).
"""
from __future__ import annotations

import argparse
import datetime
import math
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.lib import swg_evidence as ev  # noqa: E402

# Student-t critical values for two-sided 95% CI (df = n - 1).
_T95_TABLE = {
    1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571,
    6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
    11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131,
    16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093, 20: 2.086,
    25: 2.060, 30: 2.042,
}


def t95_crit(df: int) -> float:
    if df <= 0:
        return 0.0
    if df in _T95_TABLE:
        return _T95_TABLE[df]
    if df > 30:
        return 1.960
    keys = sorted(_T95_TABLE.keys())
    for k in keys:
        if k >= df:
            return _T95_TABLE[k]
    return 1.960


def sample_cpu_busy_pct(window_s: float = 0.4) -> float:
    """Measure instantaneous host CPU busy % via /proc/stat (immune to decaying build loadavg)."""
    def _read() -> tuple[int, int]:
        line = Path("/proc/stat").read_text(encoding="ascii").splitlines()[0]
        nums = [int(x) for x in line.split()[1:9]]
        idle = nums[3] + nums[4]
        return sum(nums), idle
    try:
        t0, i0 = _read()
        time.sleep(window_s)
        t1, i1 = _read()
        dt = max(1, t1 - t0)
        di = max(0, i1 - i0)
        return round(100.0 * (1.0 - float(di) / float(dt)), 2)
    except OSError:
        return -1.0


def summarize_samples(samples: list[float]) -> dict[str, object]:
    if len(samples) < 2:
        raise ValueError("need at least 2 samples")
    mean_v = statistics.fmean(samples)
    med_v = statistics.median(samples)
    std_v = statistics.stdev(samples)
    se = std_v / math.sqrt(len(samples))
    ci_half = t95_crit(len(samples) - 1) * se
    rel_hw = (ci_half / med_v) if med_v > 0.0 else 999.0
    return {
        "n_trials": len(samples),
        "median_ms_per_pt": round(med_v, 6),
        "mean_ms_per_pt": round(mean_v, 6),
        "stdev_ms_per_pt": round(std_v, 6),
        "ci95_low_ms_per_pt": round(mean_v - ci_half, 6),
        "ci95_high_ms_per_pt": round(mean_v + ci_half, 6),
        "ci95_rel_half_width": round(rel_hw, 6),
        "min_ms_per_pt": round(min(samples), 6),
        "max_ms_per_pt": round(max(samples), 6),
        "median_pts_per_s": round(1000.0 / med_v, 3) if med_v > 0.0 else 0.0,
        "g3_100x_us_per_pt": round((med_v * 1000.0) / 100.0, 3),
        "g3_300x_us_per_pt": round((med_v * 1000.0) / 300.0, 3),
        "samples_ms_per_pt": [round(x, 6) for x in samples],
    }


def resolve_oracle(explicit: str) -> Path:
    if explicit:
        p = Path(explicit).resolve()
        if p.is_file() and os.access(p, os.X_OK):
            return p
        raise FileNotFoundError(f"oracle not executable: {p}")
    env_p = os.environ.get("SWG_ORACLE_REF", "")
    if env_p:
        p = Path(env_p).resolve()
        if p.is_file() and os.access(p, os.X_OK):
            return p
    cand = ROOT / "oracle" / "build" / "serial" / "swan.exe"
    if cand.is_file() and os.access(cand, os.X_OK):
        return cand
    main_cand = Path(os.environ.get("SWG_ROOT_MAIN", str(Path.home() / "src" / "swan_gpu"))) / "oracle" / "build" / "serial" / "swan.exe"
    if main_cand.is_file() and os.access(main_cand, os.X_OK):
        return main_cand
    raise FileNotFoundError("pinned serial SWAN 41.51 oracle not found (set --oracle or SWG_ORACLE_REF)")


def build_driver(oracle_obj_dir: Path, src_f90: Path, build_dir: Path, out_exe: Path, cpu: str) -> None:
    swanmain_o = oracle_obj_dir / "swanmain.o"
    mod_xnl_o = oracle_obj_dir / "mod_xnl4v5.o"
    if not swanmain_o.is_file() or not mod_xnl_o.is_file():
        raise FileNotFoundError(f"missing compiled oracle objects in {oracle_obj_dir}")

    nomain_o = build_dir / "swanmain_nomain.o"
    subprocess.run(
        [
            "objcopy",
            "--redefine-sym", "main=swan_orig_main",
            "--redefine-sym", "MAIN__=swan_orig_MAIN",
            str(swanmain_o),
            str(nomain_o),
        ],
        check=True,
    )

    objs = []
    for obj in sorted(oracle_obj_dir.glob("*.o")):
        if obj.name == "swanmain.o":
            objs.append(str(nomain_o))
        else:
            objs.append(str(obj))

    cmd = [
        "nice", "-n", "19", "taskset", "-c", cpu,
        "gfortran",
        "-O", "-w", "-fno-second-underscore", "-fallow-argument-mismatch", "-ffree-line-length-none",
        f"-I{oracle_obj_dir}",
        str(src_f90),
        *objs,
        "-o", str(out_exe),
    ]
    subprocess.run(cmd, check=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="Benchmark pristine gfortran serial SWAN 41.51 XNL_MAIN (MSC=31, MDC=36).")
    ap.add_argument("--oracle", default="", help="Path to pinned serial SWAN 41.51 swan.exe")
    ap.add_argument("--cpu", default="5", help="Single pinned CPU core for serial timing (default: 5)")
    ap.add_argument("--trials", type=int, default=12, help="Number of paired trials (>= 10 required)")
    ap.add_argument("--pts-per-trial", type=int, default=3, help="XNL_MAIN calls per trial per mode")
    ap.add_argument("--out-json", required=True, help="Output JSON baseline path")
    ap.add_argument("--dump-cons", default="", help="Optional binary dump path for FP64 conservation scorer")
    ap.add_argument("--verify-ref-driver", action="store_true", help="Also verify tests/xnl/xnl_ref_driver.f90 links cleanly")
    args = ap.parse_args()

    if args.trials < 10:
        sys.stderr.write(f"[FAIL] --trials must be >= 10 per ADR-0008 G3 (got {args.trials})\n")
        return 2
    if args.pts_per_trial < 1:
        sys.stderr.write("[FAIL] --pts-per-trial must be >= 1\n")
        return 2

    # Validate single pinned CPU string
    cpus = ev.parse_cpu_list(args.cpu)
    if len(cpus) != 1:
        sys.stderr.write(f"[FAIL] serial timing must pin to a single CPU core, got {args.cpu!r}\n")
        return 2

    oracle_bin = resolve_oracle(args.oracle)
    oracle_obj_dir = oracle_bin.parent
    exe_sha = ev.sha256_file(oracle_bin)
    if not exe_sha.startswith("bbd80445"):
        sys.stderr.write(f"[FAIL] oracle sha256 {exe_sha[:12]} does not match pinned bbd80445\n")
        return 2

    driver_src = ROOT / "tests" / "xnl_v2" / "xnl_serial_bench_driver.f90"
    if not driver_src.is_file():
        sys.stderr.write(f"[FAIL] missing driver source: {driver_src}\n")
        return 2

    out_json = Path(args.out_json).resolve()
    out_json.parent.mkdir(parents=True, exist_ok=True)
    ev.unlink_stale(out_json)

    tmp_dir = Path(tempfile.mkdtemp(prefix="xnl_serial_bench_", dir=str(out_json.parent)))
    try:
        bench_exe = tmp_dir / "xnl_serial_bench_driver"
        build_driver(oracle_obj_dir, driver_src, tmp_dir, bench_exe, args.cpu)

        ref_driver_ok = False
        if args.verify_ref_driver:
            ref_src = ROOT / "tests" / "xnl" / "xnl_ref_driver.f90"
            ref_exe = tmp_dir / "xnl_ref_driver"
            build_driver(oracle_obj_dir, ref_src, tmp_dir, ref_exe, args.cpu)
            ref_driver_ok = True

        run_cwd = tmp_dir / "run_cwd"
        run_cwd.mkdir(parents=True, exist_ok=True)
        out_tsv = tmp_dir / "timings.tsv"
        cmd = [
            "timeout", "300",
            "nice", "-n", "19", "taskset", "-c", args.cpu,
            str(bench_exe),
            str(args.trials),
            str(args.pts_per_trial),
            str(out_tsv),
        ]
        if args.dump_cons:
            dump_p = Path(args.dump_cons).resolve()
            dump_p.parent.mkdir(parents=True, exist_ok=True)
            cmd.append(str(dump_p))

        load1_before = round(os.getloadavg()[0], 3)
        cpu_busy_before = sample_cpu_busy_pct(0.4)
        proc = subprocess.run(cmd, cwd=str(run_cwd), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=False)
        load1_after = round(os.getloadavg()[0], 3)
        if proc.returncode != 0:
            sys.stderr.write(f"[FAIL] bench driver failed rc={proc.returncode}:\n{proc.stdout}\n")
            return 1

        lines = out_tsv.read_text(encoding="ascii").splitlines()
        init_ms: dict[str, float] = {}
        s51: list[float] = []
        s52: list[float] = []
        s53: list[float] = []
        for ln in lines:
            s = ln.strip()
            if not s:
                continue
            if s.startswith("# init_ms:"):
                for k, v in re.findall(r"(iquad\d+)=\s*([0-9.eE+-]+)", s):
                    init_ms[k] = round(float(v), 4)
                continue
            if s.startswith("trial"):
                continue
            parts = s.split("\t")
            if len(parts) != 4:
                raise ValueError(f"malformed TSV line: {s!r}")
            s51.append(float(parts[1]))
            s52.append(float(parts[2]))
            s53.append(float(parts[3]))

        if len(s51) != args.trials or len(s52) != args.trials or len(s53) != args.trials:
            raise ValueError(f"expected {args.trials} trials, got {len(s51)}/{len(s52)}/{len(s53)}")

        gfortran_ver = subprocess.run(
            ["gfortran", "--version"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=False
        ).stdout.splitlines()[0].strip()

        modes_summary = {
            "iquad51_deep": summarize_samples(s51),
            "iquad52_d15m": summarize_samples(s52),
            "iquad53_d10m": summarize_samples(s53),
        }
        # Opus B6: enforce CI relative half-width <= 10% and sane host-stability bounds (fail-closed!)
        stab_errs: list[str] = []
        if cpu_busy_before > 60.0:
            stab_errs.append(f"host CPU busy {cpu_busy_before:.1f}% > 60% before serial benchmark")
        for mkey, ms in modes_summary.items():
            rhw = float(ms["ci95_rel_half_width"])
            if rhw > 0.10:
                stab_errs.append(f"{mkey} ci95_rel_half_width={rhw:.4f} > 0.10")
            mn = float(ms["min_ms_per_pt"])
            mx = float(ms["max_ms_per_pt"])
            if mn <= 0.0 or (mx / mn) > 1.45:
                stab_errs.append(f"{mkey} spread max/min={mx:.3f}/{mn:.3f} > 1.45 (noisy host)")

        report: dict[str, object] = {
            "schema": "swg.xnl_serial_baseline.v1",
            "status": "PASS" if not stab_errs else "FAIL",
            "label": "M",
            "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "oracle_exe": str(oracle_bin),
            "oracle_sha256": exe_sha,
            "driver_src": str(driver_src.relative_to(ROOT)),
            "driver_sha256": ev.sha256_file(driver_src),
            "ref_driver_link_verified": ref_driver_ok,
            "compiler": gfortran_ver,
            "pinned_cpu": int(cpus[0]),
            "host_loadavg_1m_before": load1_before,
            "host_loadavg_1m_after": load1_after,
            "host_cpu_busy_pct_before": cpu_busy_before,
            "ci95_rel_half_width_max_allowed": 0.10,
            "stability_errors": stab_errs,
            "spectral_grid": {
                "msc": 31,
                "mdc": 36,
                "f_low_hz": 0.04,
                "f_high_hz": 1.0,
                "circle": True,
                "pwtail1": 4.0,
            },
            "trials": args.trials,
            "pts_per_trial": args.pts_per_trial,
            "init_ms": init_ms,
            "modes": modes_summary,
        }
        ev.atomic_dump_json(report, out_json, indent=2)
        # Strict reload verification
        _ = ev.load_strict(out_json)
        if stab_errs:
            for se in stab_errs:
                sys.stderr.write(f"[FAIL] serial baseline stability check failed: {se}\n")
            return 1

        m51 = report["modes"]["iquad51_deep"]
        m52 = report["modes"]["iquad52_d15m"]
        m53 = report["modes"]["iquad53_d10m"]
        print(
            f"[PASS] Pristine gfortran serial SWAN 41.51 ({exe_sha[:8]}) MSC=31 MDC=36 on CPU {cpus[0]} "
            f"({args.trials}x{args.pts_per_trial} calls):"
        )
        print(
            f"  IQUAD=51 (deep):    median={m51['median_ms_per_pt']:.3f} ms/pt "
            f"(CI95=[{m51['ci95_low_ms_per_pt']:.3f}, {m51['ci95_high_ms_per_pt']:.3f}], "
            f"100x={m51['g3_100x_us_per_pt']:.1f} us/pt, 300x={m51['g3_300x_us_per_pt']:.1f} us/pt)"
        )
        print(
            f"  IQUAD=52 (d=15 m):  median={m52['median_ms_per_pt']:.3f} ms/pt "
            f"(CI95=[{m52['ci95_low_ms_per_pt']:.3f}, {m52['ci95_high_ms_per_pt']:.3f}])"
        )
        print(
            f"  IQUAD=53 (d=10 m):  median={m53['median_ms_per_pt']:.3f} ms/pt "
            f"(CI95=[{m53['ci95_low_ms_per_pt']:.3f}, {m53['ci95_high_ms_per_pt']:.3f}])"
        )
        return 0
    finally:
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir)


if __name__ == "__main__":
    raise SystemExit(main())
