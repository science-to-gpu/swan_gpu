#!/usr/bin/env python3
"""Official ADR-0006 §4.5 paired selection, opt-in A/B split ablation, multi-pair EmptyPointFn,
multi-pair static-core strict/prod matrix, and real-DSO (dlopen) paired timing suite.

Runs on an idle locked GPU (via scripts/gpu_run.sh) with balanced AB/BA ordering,
two-sided 95% Student-t CIs, external monotonic full-process wall clock through final readback
and exit (exact same boundary for baseline 897d767 and HEAD), and full all-slots CRC32
verification.
"""
import argparse
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time

T_CRIT_95 = {
    1: 12.706205, 2: 4.302653, 3: 3.182446, 4: 2.776445, 5: 2.570582,
    6: 2.446912, 7: 2.364624, 8: 2.306004, 9: 2.262157, 10: 2.228139,
    11: 2.200985, 12: 2.178813, 13: 2.160369, 14: 2.144787, 15: 2.131450,
    16: 2.119905, 17: 2.109816, 18: 2.100922, 19: 2.093024, 20: 2.085963,
    21: 2.079614, 22: 2.073873, 23: 2.068658, 24: 2.063899,
}

# Embedded runner executed inside ONE gpu_run.sh idle lock hold so EVERY invocation gets
# nanosecond CLOCK_MONOTONIC full-process wall time with zero shell/python-spawn distortion.
GPU_RUNNER_PY = r'''
import json, os, subprocess, sys, time

plan = json.load(open(sys.argv[1]))
tdir = plan["tdir"]
cpu_timing = plan["cpu_timing"]
env = dict(os.environ)
env["LC_ALL"] = "C"
env["CUDA_DISABLE_PTX_JIT"] = "1"

time.sleep(2.0)
idle = []
for _ in range(5):
    p = subprocess.run(
        ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,temperature.gpu,clocks.sm", "--format=csv,noheader"],
        env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=False)
    idle.append(p.stdout.strip())
    time.sleep(0.2)
apps = subprocess.run(
    ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"],
    env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=False).stdout.strip()

wall_ms = {}
for job in plan["jobs"]:
    tag = job["tag"]
    argv = ["taskset", "-c", cpu_timing] + job["argv"]
    out_file = job.get("stdout_file")
    t0 = time.monotonic_ns()
    if out_file:
        with open(out_file, "wb") as f:
            p = subprocess.run(argv, env=env, stdout=f, stderr=subprocess.PIPE)
    else:
        p = subprocess.run(argv, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    t1 = time.monotonic_ns()
    if p.returncode != 0:
        sys.stderr.write(f"job {tag} failed (rc={p.returncode}): {p.stderr.decode('utf-8', 'replace')[-800:]}\n")
        sys.exit(1)
    wall_ms[tag] = (t1 - t0) / 1e6

after = subprocess.run(
    ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,temperature.gpu,clocks.sm", "--format=csv,noheader"],
    env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=False).stdout.strip()

with open(os.path.join(tdir, "runner_meta.json"), "w") as f:
    json.dump({"idle_samples": idle, "compute_apps": apps, "gpu_after": after, "wall_ms": wall_ms}, f)
'''


def sh(cmd, cwd=None, timeout=1800, env=None):
    e = dict(os.environ)
    e["LC_ALL"] = "C"
    if env:
        e.update(env)
    p = subprocess.run(cmd, cwd=cwd, env=e, timeout=timeout, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    return p.returncode, p.stdout.decode("utf-8", "replace")


def med(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    return s[n // 2] if (n % 2 == 1) else 0.5 * (s[n // 2 - 1] + s[n // 2])


def paired_ci(num_vals, den_vals):
    """Paired log-ratio geometric mean & two-sided 95% Student-t CI for (num / den)."""
    assert len(num_vals) == len(den_vals) and len(num_vals) >= 2
    n = len(num_vals)
    lrs = [math.log(a / b) for a, b in zip(num_vals, den_vals)]
    mu = sum(lrs) / n
    var = sum((x - mu) ** 2 for x in lrs) / (n - 1)
    se = math.sqrt(var / n)
    tc = T_CRIT_95.get(n - 1, 1.96)
    lo = math.exp(mu - tc * se)
    hi = math.exp(mu + tc * se)
    gm = math.exp(mu)
    return {
        "n_pairs": n,
        "num_median_ms": round(med(num_vals), 4),
        "den_median_ms": round(med(den_vals), 4),
        "ratio_geom": round(gm, 5),
        "ratio_ci95": [round(lo, 5), round(hi, 5)],
        "speedup_geom": round(1.0 / gm, 3),
        "speedup_ci95": [round(1.0 / hi, 3), round(1.0 / lo, 3)],
        "gain_pct_ci95": [round((1.0 - hi) * 100.0, 2), round((1.0 - lo) * 100.0, 2)],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--build-cuda", default="build/cuda")
    ap.add_argument("--control-rev", default="897d767")
    ap.add_argument("--capsule", required=True)
    ap.add_argument("--bsbt-capsule", default="")
    ap.add_argument("--pairs", type=int, default=12)
    ap.add_argument("--force", type=int, default=20)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    root = os.path.abspath(args.root)
    build_cuda = os.path.abspath(args.build_cuda)
    swg_wt = os.environ["SWG_WT"]
    cpus = os.environ["SWG_CPUS"]
    cpu_timing = os.environ["SWG_CPUS_TIMING"]
    nproc = str(min(4, max(1, len([c for c in cpus.split(",") if c.strip()]))))
    pin = ["nice", "-n", "19", "taskset", "-c", cpus]

    _, head_sha = sh(["git", "-C", root, "rev-parse", "--short", "HEAD"])
    head_sha = head_sha.strip()
    _, ctrl_sha = sh(["git", "-C", root, "rev-parse", "--short", args.control_rev])
    ctrl_sha = ctrl_sha.strip()

    base_wt = os.path.join(swg_wt, f"m1a-speed-base-{ctrl_sha}")
    if os.path.exists(base_wt):
        sh(["git", "-C", root, "worktree", "remove", "--force", base_wt])
        shutil.rmtree(base_wt, ignore_errors=True)
    sh(["git", "-C", root, "worktree", "prune"])

    rc, o = sh(["git", "-C", root, "worktree", "add", "--detach", base_wt, args.control_rev], timeout=120)
    if rc != 0:
        sys.exit(f"worktree add failed: {o}")

    tdir = tempfile.mkdtemp(prefix="swg_paired_")
    try:
        print(f"[paired] building baseline {ctrl_sha} m1a_batch + swg_host_val in {base_wt}...", flush=True)
        rc1, o1 = sh(pin + ["cmake", "--preset", "cuda"], cwd=base_wt, timeout=600)
        if rc1 != 0:
            sys.exit(f"baseline configure failed:\n{o1[-1000:]}")
        rc2, o2 = sh(pin + ["cmake", "--build", "build/cuda", "--target", "m1a_batch", "swg_host_val", "-j", nproc], cwd=base_wt, timeout=1200)
        if rc2 != 0:
            sys.exit(f"baseline build failed:\n{o2[-1000:]}")

        base_bin = os.path.join(base_wt, "build", "cuda", "m1a_batch")
        base_dso_strict = os.path.join(base_wt, "build", "cuda", "val", "libswg_host.so")
        cand_bin = os.path.join(build_cuda, "m1a_batch")
        bs_strict = os.path.join(build_cuda, "tests", "perf", "bench_speed")
        bs_prod = os.path.join(build_cuda, "tests", "perf", "bench_speed_prod")
        bdso_bin = os.path.join(build_cuda, "tests", "perf", "bench_dso")
        dso_strict = os.path.join(build_cuda, "val", "libswg_host.so")
        dso_prod = os.path.join(build_cuda, "val", "libswg_host_prod.so")
        for b in (base_bin, base_dso_strict, cand_bin, bs_strict, bs_prod, bdso_bin, dso_strict, dso_prod):
            if not os.path.exists(b):
                sys.exit(f"missing binary/dso: {b}")

        # Candidates in balanced AB/BA order per pair block (selected default = levels_hybrid_freq)
        configs = [
            ("base_ctrl", base_bin, "levels", "cta", "dir"),
            ("head_ctrl", cand_bin, "levels", "cta", "dir"),
            ("levels_hybrid_freq", cand_bin, "levels", "hybrid", "freq"),
            ("graph_hybrid_freq", cand_bin, "graph", "hybrid", "freq"),
            ("coop_cta_freq", cand_bin, "coop", "cta", "freq"),
            ("queue_warp_freq", cand_bin, "queue", "warp", "freq"),
        ]

        jobs = []

        def add_m1a(tag, binary, ex, mp, lay, B):
            jp = os.path.join(tdir, f"{tag}.json")
            jobs.append({
                "tag": tag,
                "argv": [binary, args.capsule, "--backend", "cuda", "--executor", ex, "--mapping", mp,
                         "--layout", lay, "--batch", str(B), "--force", str(args.force), "--json", jp],
            })

        # 1. Paired AB/BA m1a_batch blocks for B=1 (N=max(20, pairs) to tighten full-process startup CI) and B=8 (N=pairs)
        pairs_for_b = {1: max(20, args.pairs), 8: args.pairs}
        for B in (1, 8):
            for name, binary, ex, mp, lay in configs:
                add_m1a(f"warm_b{B}_{name}", binary, ex, mp, lay, B)
            for p in range(pairs_for_b[B]):
                seq = configs if (p % 2 == 0) else list(reversed(configs))
                for name, binary, ex, mp, lay in seq:
                    add_m1a(f"b{B}_p{p}_{name}", binary, ex, mp, lay, B)

        # 2. Paired AB/BA opt-in A/B split ablation (--enable-ab-split vs default OFF, N=10 pairs)
        #    Covers harin_sordup, harin_bsbt, and canairy_geom across BOTH strict & prod!
        ab_specs = [
            ("harin_sordup", "transport", ["--capsule", args.capsule], 10, "strict", bs_strict, 1, "levels", "hybrid", "freq"),
            ("harin_sordup", "transport", ["--capsule", args.capsule], 10, "prod", bs_prod, 1, "levels", "hybrid", "freq"),
            ("harin_sordup", "transport", ["--capsule", args.capsule], 10, "strict", bs_strict, 8, "levels", "hybrid", "freq"),
            ("harin_sordup", "transport", ["--capsule", args.capsule], 10, "prod", bs_prod, 8, "levels", "hybrid", "freq"),
            ("harin_sordup", "transport", ["--capsule", args.capsule], 10, "strict", bs_strict, 8, "queue", "warp", "freq"),
            ("harin_sordup", "transport", ["--capsule", args.capsule], 10, "prod", bs_prod, 8, "queue", "warp", "freq"),
        ]
        if args.bsbt_capsule and os.path.exists(args.bsbt_capsule):
            ab_specs.extend([
                ("harin_bsbt", "transport", ["--capsule", args.bsbt_capsule], 10, "strict", bs_strict, 8, "levels", "hybrid", "freq"),
                ("harin_bsbt", "transport", ["--capsule", args.bsbt_capsule], 10, "prod", bs_prod, 8, "levels", "hybrid", "freq"),
                ("harin_bsbt", "transport", ["--capsule", args.bsbt_capsule], 10, "strict", bs_strict, 8, "queue", "warp", "freq"),
                ("harin_bsbt", "transport", ["--capsule", args.bsbt_capsule], 10, "prod", bs_prod, 8, "queue", "warp", "freq"),
            ])
        ab_specs.extend([
            ("canairy_geom", "canairy-geom", ["--propsc", "1"], 6, "strict", bs_strict, 1, "levels", "hybrid", "freq"),
            ("canairy_geom", "canairy-geom", ["--propsc", "1"], 6, "prod", bs_prod, 1, "levels", "hybrid", "freq"),
            ("canairy_geom", "canairy-geom", ["--propsc", "1"], 6, "strict", bs_strict, 8, "queue", "warp", "freq"),
            ("canairy_geom", "canairy-geom", ["--propsc", "1"], 6, "prod", bs_prod, 8, "queue", "warp", "freq"),
        ])
        ab_pairs = 10
        for dtag, mode_arg, cap_args, n_it, prof, bbin, B, ex, mp, lay in ab_specs:
            fprefix = f"ab_{dtag}_{prof}_b{B}_{ex}_{mp}_{lay}"
            for p in range(ab_pairs):
                order_m = (("on", ["--enable-ab-split"]), ("off", [])) if (p % 2 == 0) else (("off", []), ("on", ["--enable-ab-split"]))
                for mode_tag, extra in order_m:
                    tag = f"{fprefix}_p{p}_{mode_tag}"
                    op = os.path.join(tdir, f"{tag}.json")
                    jobs.append({
                        "tag": tag,
                        "argv": [bbin, "--mode", mode_arg, *cap_args, "--executor", ex, "--mapping", mp,
                                 "--layout", lay, "--batch", str(B), "--iters", str(n_it), *extra],
                        "stdout_file": op,
                    })

        # 3. Multi-pair (N=5) EmptyPointFn overhead on Haringvliet AND Canairy-geom (B=1 & B=8)
        empty_combos = [
            ("levels", "cta"), ("levels", "warp"), ("levels", "hybrid"),
            ("graph", "cta"), ("graph", "warp"), ("graph", "hybrid"),
            ("coop", "cta"), ("coop", "warp"),
            ("queue", "cta"), ("queue", "warp"),
        ]
        empty_runs = 5
        for geom_tag, mode_arg, cap_args in (
            ("harin", "empty", ["--capsule", args.capsule]),
            ("canairy", "canairy-empty", ["--propsc", "1"]),
        ):
            for B in (1, 8):
                for p in range(empty_runs):
                    seq = empty_combos if (p % 2 == 0) else list(reversed(empty_combos))
                    for ex, mp in seq:
                        tag = f"empty_{geom_tag}_b{B}_p{p}_{ex}_{mp}"
                        op = os.path.join(tdir, f"{tag}.json")
                        jobs.append({
                            "tag": tag,
                            "argv": [bs_strict, "--mode", mode_arg, *cap_args, "--executor", ex, "--mapping", mp,
                                     "--batch", str(B), "--iters", "10"],
                            "stdout_file": op,
                        })

        # 4. Multi-pair (N=5 AB/BA) static-core transport matrix (strict vs prod, default split OFF)
        mat_configs = [
            ("levels", "cta", "dir"),
            ("levels", "hybrid", "freq"),
            ("graph", "hybrid", "freq"),
            ("coop", "cta", "freq"),
            ("queue", "warp", "freq"),
        ]
        decks = [("harin_sordup", "transport", ["--capsule", args.capsule], 10)]
        if args.bsbt_capsule and os.path.exists(args.bsbt_capsule):
            decks.append(("harin_bsbt", "transport", ["--capsule", args.bsbt_capsule], 10))
        decks.append(("canairy_geom", "canairy-geom", ["--propsc", "1"], 6))
        mat_pairs = 5
        for dtag, mode_arg, cap_args, n_it in decks:
            for B in (1, 8):
                for p in range(mat_pairs):
                    profs = (("strict", bs_strict), ("prod", bs_prod)) if (p % 2 == 0) else (("prod", bs_prod), ("strict", bs_strict))
                    cseq = mat_configs if (p % 2 == 0) else list(reversed(mat_configs))
                    for ex, mp, lay in cseq:
                        for prof, bbin in profs:
                            tag = f"mat_{dtag}_{prof}_b{B}_p{p}_{ex}_{mp}_{lay}"
                            op = os.path.join(tdir, f"{tag}.json")
                            jobs.append({
                                "tag": tag,
                                "argv": [bbin, "--mode", mode_arg, *cap_args, "--executor", ex, "--mapping", mp,
                                         "--layout", lay, "--batch", str(B), "--iters", str(n_it), "--split-phase"],
                                "stdout_file": op,
                            })

        # 5. Paired AB/BA (N=8) real-DSO (dlopen) benchmark via bench_dso (ZERO static swgcore!)
        #    Compares REAL hosted DSO defaults across the C-ABI/PIC boundary:
        #      - base897_strict_dso (897d767 val/libswg_host.so, default levels:cta:dir)
        #      - head_strict_dso    (HEAD val/libswg_host.so, default levels:hybrid:freq)
        #      - head_prod_dso      (HEAD val/libswg_host_prod.so, default levels:hybrid:freq)
        dso_specs = [
            ("base897_strict_dso", base_dso_strict, "strict", "levels", "cta", "dir"),
            ("head_strict_dso", dso_strict, "strict", "levels", "hybrid", "freq"),
            ("head_prod_dso", dso_prod, "prod", "levels", "hybrid", "freq"),
        ]
        dso_pairs = 8
        for name, dso_p, prof, ex, mp, lay in dso_specs:
            tag = f"dso_warm_{name}"
            jobs.append({
                "tag": tag,
                "argv": [bdso_bin, "--dso", dso_p, "--capsule", args.capsule, "--profile", prof,
                         "--executor", ex, "--mapping", mp, "--layout", lay, "--warmup", "1", "--runs", "1"],
                "stdout_file": os.path.join(tdir, f"{tag}.json"),
            })
        for p in range(dso_pairs):
            seq = dso_specs if (p % 2 == 0) else list(reversed(dso_specs))
            for name, dso_p, prof, ex, mp, lay in seq:
                tag = f"dso_p{p}_{name}"
                jobs.append({
                    "tag": tag,
                    "argv": [bdso_bin, "--dso", dso_p, "--capsule", args.capsule, "--profile", prof,
                             "--executor", ex, "--mapping", mp, "--layout", lay, "--warmup", "1", "--runs", "3"],
                    "stdout_file": os.path.join(tdir, f"{tag}.json"),
                })

        plan_path = os.path.join(tdir, "plan.json")
        runner_path = os.path.join(tdir, "gpu_runner.py")
        with open(plan_path, "w") as f:
            json.dump({"tdir": tdir, "cpu_timing": cpu_timing, "jobs": jobs}, f)
        with open(runner_path, "w") as f:
            f.write(GPU_RUNNER_PY)

        print(f"[paired] running full idle GPU benchmark suite ({len(jobs)} jobs) under ONE gpu_run.sh lock hold...", flush=True)
        t0 = time.monotonic()
        rc_g, o_g = sh([os.path.join(root, "scripts", "gpu_run.sh"), "--label", "m1a-speed", "--timeout", "1200", "--",
                        "python3", runner_path, plan_path], cwd=root, timeout=1500)
        wall_s = round(time.monotonic() - t0, 2)
        if rc_g != 0:
            sys.exit(f"gpu_run failed (rc={rc_g}):\n{o_g[-1500:]}")
        print(f"[paired] GPU run completed in {wall_s}s", flush=True)

        rmeta = json.load(open(os.path.join(tdir, "runner_meta.json")))
        idle_samples = [l for l in rmeta["idle_samples"] if l]
        utils = [float(re.match(r"(\d+)\s*%", l).group(1)) for l in idle_samples if re.match(r"(\d+)\s*%", l)]
        comp_apps = rmeta["compute_apps"]
        gpu_after = rmeta["gpu_after"]
        wall_map = rmeta["wall_ms"]
        idle_ok = (len(utils) == 5 and all(u <= 10.0 for u in utils) and "gjs" not in comp_apps.lower())

        # Parse Section 1: paired m1a_batch results
        paired_res = {}
        crc_all_ok = True
        default_split_off_ok = True
        for B in (1, 8):
            raw = {
                c[0]: {
                    "iter_ms": [], "solve_ms": [], "total_ms": [], "full_process_ms": [],
                    "build_tables_ms": [], "exec_create_ms": [], "upload_ms": [], "crcs": [],
                    "arena_bytes": 0, "budget_bytes": 0, "d2h_bytes": 0, "conv_d2h_bytes": 0,
                    "slots": 0, "split_a_sweeps": None, "split_a_missing": False,
                    "transposes": 0, "transpose_ms": 0.0, "graph_build_ms": 0.0,
                }
                for c in configs
            }
            for p in range(pairs_for_b[B]):
                base_crc = None
                for name, _, _, _, _ in configs:
                    tag = f"b{B}_p{p}_{name}"
                    j = json.load(open(os.path.join(tdir, f"{tag}.json")))
                    its = [x * 1e3 for x in j["iteration_seconds"]]
                    it_med = med(its[1:]) if len(its) >= 3 else med(its)
                    tl = j["timeline_s"]
                    solve_ms = (tl["solve_done"] - tl["first_sweep_start"]) * 1e3
                    total_charged_ms = (tl["solve_done"] - tl["tables_proven"]) * 1e3
                    raw[name]["iter_ms"].append(it_med)
                    raw[name]["solve_ms"].append(solve_ms)
                    raw[name]["total_ms"].append(total_charged_ms)
                    raw[name]["full_process_ms"].append(wall_map[tag])
                    raw[name]["build_tables_ms"].append((tl["tables_proven"] - tl["case_loaded"]) * 1e3)
                    raw[name]["exec_create_ms"].append((tl["exec_created"] - tl["tables_proven"]) * 1e3)
                    raw[name]["upload_ms"].append((tl["uploaded"] - tl["exec_created"]) * 1e3)
                    crc = [c["crc"] for c in j["cases"]]
                    raw[name]["crcs"].append(crc)
                    if name == "base_ctrl":
                        base_crc = crc
                    elif crc != base_crc:
                        crc_all_ok = False
                    exr = j.get("exec", {})
                    if name != "base_ctrl":
                        sa_val = exr.get("split_a_sweeps")
                        if not isinstance(sa_val, int) or isinstance(sa_val, bool):
                            default_split_off_ok = False
                            raw[name]["split_a_missing"] = True
                            raw[name]["split_a_sweeps"] = None
                        else:
                            if sa_val != 0:
                                default_split_off_ok = False
                            if not raw[name]["split_a_missing"]:
                                prev_sa = raw[name]["split_a_sweeps"]
                                raw[name]["split_a_sweeps"] = sa_val if prev_sa is None else max(prev_sa, sa_val)
                    elif p == 0:
                        raw[name]["split_a_sweeps"] = exr.get("split_a_sweeps")
                    if p == 0:
                        raw[name]["arena_bytes"] = j.get("arena_bytes", 0)
                        raw[name]["budget_bytes"] = j.get("budget_bytes", 0)
                        raw[name]["d2h_bytes"] = exr.get("d2h_bytes", 0)
                        raw[name]["conv_d2h_bytes"] = exr.get("conv_d2h_bytes", 0)
                        raw[name]["slots"] = exr.get("slots", 0)
                        raw[name]["transposes"] = exr.get("transposes", 0)
                        raw[name]["transpose_ms"] = round(exr.get("seconds_transpose", 0.0) * 1e3, 4)
                        raw[name]["graph_build_ms"] = round(exr.get("seconds_graph_build", 0.0) * 1e3, 4)

            b_out = {"configs": {}, "vs_base897": {}, "vs_head_ctrl": {}}
            for name, _, ex, mp, lay in configs:
                r = raw[name]
                b_out["configs"][name] = {
                    "binary_kind": "static_core",
                    "spec": f"{ex}:{mp}:{lay}",
                    "median_iter_ms": round(med(r["iter_ms"]), 4),
                    "median_solve_ms": round(med(r["solve_ms"]), 4),
                    "median_total_charged_ms": round(med(r["total_ms"]), 4),
                    "median_full_process_ms": round(med(r["full_process_ms"]), 4),
                    "median_build_tables_ms": round(med(r["build_tables_ms"]), 4),
                    "median_exec_create_ms": round(med(r["exec_create_ms"]), 4),
                    "median_upload_ms": round(med(r["upload_ms"]), 4),
                    "arena_bytes": r["arena_bytes"],
                    "budget_bytes": r["budget_bytes"],
                    "d2h_bytes": r["d2h_bytes"],
                    "conv_d2h_bytes": r["conv_d2h_bytes"],
                    "slots": r["slots"],
                    "split_a_sweeps": r["split_a_sweeps"],
                    "transposes": r["transposes"],
                    "transpose_ms": r["transpose_ms"],
                    "graph_build_ms": r["graph_build_ms"],
                    "crc_match_base": all(c == raw["base_ctrl"]["crcs"][0] for c in r["crcs"]),
                }
                if name != "base_ctrl":
                    b_out["vs_base897"][name] = {
                        "iter": paired_ci(r["iter_ms"], raw["base_ctrl"]["iter_ms"]),
                        "solve": paired_ci(r["solve_ms"], raw["base_ctrl"]["solve_ms"]),
                        "total_charged": paired_ci(r["total_ms"], raw["base_ctrl"]["total_ms"]),
                        "full_process": paired_ci(r["full_process_ms"], raw["base_ctrl"]["full_process_ms"]),
                    }
                if name not in ("base_ctrl", "head_ctrl"):
                    b_out["vs_head_ctrl"][name] = {
                        "iter": paired_ci(r["iter_ms"], raw["head_ctrl"]["iter_ms"]),
                        "solve": paired_ci(r["solve_ms"], raw["head_ctrl"]["solve_ms"]),
                        "total_charged": paired_ci(r["total_ms"], raw["head_ctrl"]["total_ms"]),
                        "full_process": paired_ci(r["full_process_ms"], raw["head_ctrl"]["full_process_ms"]),
                    }
            paired_res[f"B{B}"] = b_out

        # Parse Section 2: Opt-in A/B split ablation across harin_sordup, harin_bsbt, canairy_geom (all-slots CRC!)
        ab_res = {}
        ab_all_slots_crc_ok = True
        for dtag, _, _, _, prof, _, B, ex, mp, lay in ab_specs:
            key = f"{dtag}_{prof}_B{B}_{ex}_{mp}_{lay}"
            fprefix = f"ab_{dtag}_{prof}_b{B}_{ex}_{mp}_{lay}"
            on_ms, off_ms, on_full, off_full = [], [], [], []
            crc_ok = True
            active_ok = True
            for p in range(ab_pairs):
                jon = json.load(open(os.path.join(tdir, f"{fprefix}_p{p}_on.json")))
                joff = json.load(open(os.path.join(tdir, f"{fprefix}_p{p}_off.json")))
                on_ms.append(jon["median_ms"])
                off_ms.append(joff["median_ms"])
                on_full.append(jon["full_run_ms"])
                off_full.append(joff["full_run_ms"])
                if jon["all_slots_crc"] != joff["all_slots_crc"] or jon["crc0"] != joff["crc0"]:
                    crc_ok = False
                    ab_all_slots_crc_ok = False
                if not (jon["split_a_sweeps"] > 0 and joff["split_a_sweeps"] == 0):
                    active_ok = False
            ab_res[key] = {
                "binary_kind": "static_core",
                "deck": dtag,
                "profile": prof,
                "batch": B,
                "spec": f"{ex}:{mp}:{lay}",
                "split_on_vs_off_iter": paired_ci(on_ms, off_ms),
                "split_on_vs_off_full_run": paired_ci(on_full, off_full),
                "bitwise_all_slots_crc_match": crc_ok,
                "split_active_verified": active_ok,
            }

        # Parse Section 3: Multi-pair (N=5) EmptyPointFn overhead
        empty_res = {}
        for geom_tag in ("harin", "canairy"):
            empty_res[geom_tag] = {}
            for B in (1, 8):
                empty_res[geom_tag][f"B{B}"] = {}
                for ex, mp in empty_combos:
                    meds, mins = [], []
                    j0 = None
                    for p in range(empty_runs):
                        j = json.load(open(os.path.join(tdir, f"empty_{geom_tag}_b{B}_p{p}_{ex}_{mp}.json")))
                        meds.append(j["median_ms"])
                        mins.append(j["min_ms"])
                        if p == 0:
                            j0 = j
                    empty_res[geom_tag][f"B{B}"][f"{ex}:{mp}"] = {
                        "binary_kind": "static_core",
                        "n_runs": empty_runs,
                        "median_iter_ms": round(med(meds), 4),
                        "min_iter_ms": round(min(mins), 4),
                        "max_iter_ms": round(max(meds), 4),
                        "blocks": j0["blocks"],
                        "workers": j0["workers"],
                        "tpb": j0["tpb"],
                    }

        # Parse Section 4: Multi-pair (N=5 AB/BA) static-core strict + prod matrix (default split OFF)
        mat_res = {}
        for dtag, _, _, _ in decks:
            mat_res[dtag] = {"strict": {}, "prod": {}, "prod_vs_strict_paired": {}}
            for B in (1, 8):
                mat_res[dtag]["strict"][f"B{B}"] = {}
                mat_res[dtag]["prod"][f"B{B}"] = {}
                mat_res[dtag]["prod_vs_strict_paired"][f"B{B}"] = {}
                for ex, mp, lay in mat_configs:
                    spec_k = f"{ex}:{mp}:{lay}"
                    per_prof = {}
                    for prof in ("strict", "prod"):
                        it_l, sw_l, cv_l, zr_l, fr_l, bt_l = [], [], [], [], [], []
                        j0 = None
                        for p in range(mat_pairs):
                            j = json.load(open(os.path.join(tdir, f"mat_{dtag}_{prof}_b{B}_p{p}_{ex}_{mp}_{lay}.json")))
                            it_l.append(j["median_ms"])
                            sw_l.append(j["sweeps_ms"])
                            cv_l.append(j["conv_ms"])
                            zr_l.append(j["zero_ms"])
                            fr_l.append(j["full_run_ms"])
                            bt_l.append(j["build_tables_ms"])
                            if not isinstance(j.get("split_a_sweeps"), int) or isinstance(j.get("split_a_sweeps"), bool) or j["split_a_sweeps"] != 0:
                                default_split_off_ok = False
                            if p == 0:
                                j0 = j
                        per_prof[prof] = (it_l, fr_l)
                        mat_res[dtag][prof][f"B{B}"][spec_k] = {
                            "binary_kind": "static_core",
                            "n_runs": mat_pairs,
                            "median_iter_ms": round(med(it_l), 4),
                            "full_run_ms": round(med(fr_l), 4),
                            "sweeps_ms": round(med(sw_l), 4),
                            "conv_ms": round(med(cv_l), 4),
                            "zero_ms": round(med(zr_l), 4),
                            "build_tables_ms": round(med(bt_l), 3),
                            "slots": j0["slots"],
                            "smem_bytes": j0["smem_bytes"],
                            "workers": j0["workers"],
                            "split_a_sweeps": j0["split_a_sweeps"],
                            "conv_d2h_bytes": j0["conv_d2h_bytes"],
                            "arena_bytes": j0["arena_bytes"],
                            "crc32": j0["crc0"],
                            "all_slots_crc": j0["all_slots_crc"],
                        }
                    mat_res[dtag]["prod_vs_strict_paired"][f"B{B}"][spec_k] = {
                        "iter": paired_ci(per_prof["prod"][0], per_prof["strict"][0]),
                        "full_run": paired_ci(per_prof["prod"][1], per_prof["strict"][1]),
                    }

        # Parse Section 5: Real-DSO (dlopen) paired benchmark (N=8 AB/BA)
        dso_raw = {s[0]: {"advance_ms": [], "sync_ms": [], "full_dso_ms": [], "full_process_ms": [], "crcs": [], "solve_iters": 0, "dso": s[1]} for s in dso_specs}
        for p in range(dso_pairs):
            for name, _, _, _, _, _ in dso_specs:
                tag = f"dso_p{p}_{name}"
                j = json.load(open(os.path.join(tdir, f"{tag}.json")))
                dso_raw[name]["advance_ms"].append(j["advance_ms"])
                dso_raw[name]["sync_ms"].append(j["sync_ms"])
                dso_raw[name]["full_dso_ms"].append(j["full_dso_ms"])
                dso_raw[name]["full_process_ms"].append(wall_map[tag])
                dso_raw[name]["crcs"].append(j["state_crc"])
                dso_raw[name]["solve_iters"] = j["solve_iters"]
        dso_strict_crc_match = (len(set(dso_raw["base897_strict_dso"]["crcs"])) == 1 and
                                dso_raw["head_strict_dso"]["crcs"] == dso_raw["base897_strict_dso"]["crcs"])
        dso_res = {
            "binary_kind": "real_dso",
            "n_pairs": dso_pairs,
            "head_strict_matches_base897_crc": dso_strict_crc_match,
            "configs": {
                name: {
                    "dso": dso_raw[name]["dso"],
                    "solve_iters": dso_raw[name]["solve_iters"],
                    "median_advance_ms": round(med(dso_raw[name]["advance_ms"]), 4),
                    "median_sync_ms": round(med(dso_raw[name]["sync_ms"]), 4),
                    "median_full_dso_ms": round(med(dso_raw[name]["full_dso_ms"]), 4),
                    "median_full_process_ms": round(med(dso_raw[name]["full_process_ms"]), 4),
                    "state_crc": dso_raw[name]["crcs"][0],
                }
                for name, _, _, _, _, _ in dso_specs
            },
            "head_strict_vs_base897": {
                "advance": paired_ci(dso_raw["head_strict_dso"]["advance_ms"], dso_raw["base897_strict_dso"]["advance_ms"]),
                "full_dso": paired_ci(dso_raw["head_strict_dso"]["full_dso_ms"], dso_raw["base897_strict_dso"]["full_dso_ms"]),
                "full_process": paired_ci(dso_raw["head_strict_dso"]["full_process_ms"], dso_raw["base897_strict_dso"]["full_process_ms"]),
            },
            "head_prod_vs_head_strict": {
                "advance": paired_ci(dso_raw["head_prod_dso"]["advance_ms"], dso_raw["head_strict_dso"]["advance_ms"]),
                "full_dso": paired_ci(dso_raw["head_prod_dso"]["full_dso_ms"], dso_raw["head_strict_dso"]["full_dso_ms"]),
                "full_process": paired_ci(dso_raw["head_prod_dso"]["full_process_ms"], dso_raw["head_strict_dso"]["full_process_ms"]),
            },
        }

        payload = {
            "control_rev": ctrl_sha,
            "head_rev": head_sha,
            "selected_default": "levels_hybrid_freq",
            "default_ab_split_enabled": False,
            "default_split_off_verified": default_split_off_ok,
            "pairs": args.pairs,
            "force_iters": args.force,
            "gpu_wall_s": wall_s,
            "idle_ok": idle_ok,
            "idle_samples": idle_samples,
            "compute_apps": comp_apps,
            "gpu_after": gpu_after,
            "strict_crc_all_match_base897": crc_all_ok,
            "ab_split_all_slots_crc_ok": ab_all_slots_crc_ok,
            "paired_m1a_batch": paired_res,
            "ab_split_ablation": ab_res,
            "empty_pointfn": empty_res,
            "transport_matrix": mat_res,
            "real_dso_paired": dso_res,
        }
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(payload, f, indent=2)
        print(f"[paired] wrote {args.out}", flush=True)

        print(f"\n=== PAIRED §4.5 SELECTION (Haringvliet SORDUP strict, static_core, default split OFF, B1 N={pairs_for_b[1]} / B8 N={pairs_for_b[8]} AB/BA) ===")
        for B in (1, 8):
            print(f"--- B={B} (idle_ok={idle_ok}, crc_ok={crc_all_ok}, split_off={default_split_off_ok}) ---")
            b = paired_res[f"B{B}"]
            for name in [c[0] for c in configs]:
                c = b["configs"][name]
                extra = ""
                if name in b["vs_base897"]:
                    vb = b["vs_base897"][name]["iter"]
                    vt = b["vs_base897"][name]["total_charged"]
                    vf = b["vs_base897"][name]["full_process"]
                    extra = f" | vs897 iter={vb['speedup_geom']:.2f}x charged={vt['speedup_geom']:.2f}x fullproc={vf['speedup_geom']:.2f}x [{vf['speedup_ci95'][0]:.2f},{vf['speedup_ci95'][1]:.2f}]"
                if name in b["vs_head_ctrl"]:
                    vh = b["vs_head_ctrl"][name]["full_process"]
                    extra += f" | vsCtrl fullproc={vh['ratio_geom']:.3f} [{vh['ratio_ci95'][0]:.3f},{vh['ratio_ci95'][1]:.3f}]"
                print(f"  {name:20s} ({c['spec']:18s}) iter={c['median_iter_ms']:7.3f}ms charged={c['median_total_charged_ms']:7.2f}ms fullproc={c['median_full_process_ms']:7.2f}ms splitA={c['split_a_sweeps']}{extra}")
        print("\n=== OPT-IN A/B SPLIT ABLATION (N=10 AB/BA, ON vs OFF, ALL-SLOTS CRC) ===")
        for k, v in ab_res.items():
            ci = v["split_on_vs_off_iter"]
            print(f"  {k:44s} ON={ci['num_median_ms']:6.3f}ms OFF={ci['den_median_ms']:6.3f}ms ratio={ci['ratio_geom']:.4f} [{ci['ratio_ci95'][0]:.4f},{ci['ratio_ci95'][1]:.4f}] crc={v['bitwise_all_slots_crc_match']}")
        print(f"\n=== REAL-DSO (dlopen) PAIRED BENCHMARK (N={dso_pairs} AB/BA, Haringvliet SORDUP) ===")
        for name, v in dso_res["configs"].items():
            print(f"  {name:20s} adv={v['median_advance_ms']:7.2f}ms sync={v['median_sync_ms']:6.2f}ms full_dso={v['median_full_dso_ms']:7.2f}ms fullproc={v['median_full_process_ms']:7.2f}ms iters={v['solve_iters']} crc={v['state_crc']}")
    finally:
        shutil.rmtree(tdir, ignore_errors=True)
        sh(["git", "-C", root, "worktree", "remove", "--force", base_wt])
        shutil.rmtree(base_wt, ignore_errors=True)
        sh(["git", "-C", root, "worktree", "prune"])


if __name__ == "__main__":
    main()
