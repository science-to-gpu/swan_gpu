#!/usr/bin/env python3
"""tools/roof/roof.py — driver around the microbenchmark `roofbench` (lane m0-roof, ADR-0003/ADR-0004).

  roof.py measure --bench EXE --out HOLD.json [--s1-reps N] [--quick]
      One GPU lock hold (must run under scripts/gpu_run.sh): waits for 0 % prior GPU utilization, records
      GPU and host state (including process names of resident compute apps), runs roofbench, and samples
      host-bound constants in fresh processes until their minima are supported.
  roof.py compare A.json B.json [--tol 0.03] [--out FILE]
      Reproducibility of every constant between two lock holds (best values); exit 1 if one differs by more.
  roof.py constants A.json B.json --out tests/perf/constants_<card>.json
      The card's constants: best value of the holds per benchmark, plus derived quantities (BW*, separated
      read/write/copy/update rates, operation-class costs, chain latencies, width-scaling curves, t_sync*,
      grid barrier, mix check) and the occupancy record. Prints the card slug.
  roof.py occupancy-synthetic --fixture FILE [--check]
      r3: fills (or with --check re-derives and compares) the vendor occupancy records of the device records listed in
      FILE (tests/perf/occupancy_synthetic.json: the dev card's record and synthetic records of other capabilities).
  roof.py occupancy --constants FILE
      Adds/refreshes device.occupancy of an existing constants file in place (nothing else changes): NVIDIA's
      host-only occupancy calculator (cuda_occupancy.h, tools/roof/occ.cpp, compiled with the host C++ compiler)
      evaluated for the card's compute capability and device record. CPU only; no GPU call.

No card is named here: the device record comes from the benchmark output.
"""
import argparse
import glob
import importlib.util
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time


def load_sibling(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(os.path.dirname(os.path.abspath(__file__)), name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


rj = load_sibling("roofjson")

HOLD_SCHEMA = "swg-roof-hold 2"
HOST_GROUP = "dep.host_launch,xfer."
PLATEAU, ESTIMATOR_RANK, CONFIRM_RANK = 0.015, 2, 3
CONST_SCHEMA = "swg-roof-card 2"
SMI = "name,driver_version,temperature.gpu,utilization.gpu,memory.used,memory.total,pstate,clocks.current.graphics,clocks.current.memory,power.draw"

# hand-off variants with a defined ordering (fence or atomic publication); "relaxed" is reported, never used
DEFINED_HANDOFF = re.compile(r"^dep\.(relay\.(fence|atomic_word|fence_atomic|task_fence|task_atomic_word)\.|grid_barrier\.|host_launch_)")
DRAM_KINDS = re.compile(r"^mem\.(read_coalesced|read_coalesced64|read_rows_mdc|read_stream|write_coalesced|copy_coalesced|copy_coalesced64|"
                        r"update_coalesced|update_rows_mdc)$")
# Only benign idle terminal client is whitelisted; compositors like gjs steal ~5% GDDR5X bandwidth (FINDINGS E20) and mark idle=False.
DESKTOP_BIN = re.compile(r"(^|/)ptyxis$")
WIDTH_NAME = re.compile(r"^width\.(mix_strict|mem_update)\.([a-z0-9]+)$")
WIDTH_CTAS = re.compile(r"width_ctas=(\d+)")


def gpu_state():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=" + SMI, "--format=csv,noheader"], capture_output=True, text=True, timeout=30).stdout.strip()
        apps_raw = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"], capture_output=True, text=True,
                                  timeout=30).stdout.strip()
    except (OSError, subprocess.SubprocessError) as e:
        return {"error": str(e), "idle": False}
    parts = [p.strip() for p in out.split(",")]
    util_pct = None
    if len(parts) >= 4:
        m = re.search(r"(\d+)", parts[3])
        if m:
            util_pct = int(m.group(1))
    apps = [ln.strip() for ln in apps_raw.splitlines() if ln.strip()]
    desktop_apps, other_apps = [], []
    for ln in apps:
        cols = [c.strip() for c in ln.split(",")]
        pname = cols[1] if len(cols) >= 2 else ""
        if DESKTOP_BIN.search(pname):
            desktop_apps.append(ln)
        else:
            other_apps.append(ln)
    idle = (util_pct == 0) and (len(other_apps) == 0)
    return {
        "query": SMI,
        "values": out,
        "utilization_pct": util_pct,
        "compute_apps": apps,
        "desktop_apps": desktop_apps,
        "other_compute_apps": other_apps,
        "idle": idle,
        "loadavg": open("/proc/loadavg").read().split()[:3],
    }


def cmd_measure(a):
    if os.environ.get("SWG_GPU_LOCK_HELD") != "1":
        sys.exit("roof.py measure: not under the GPU lock (run through scripts/gpu_run.sh)")
    cpus = os.environ.get("SWG_CPUS", "")
    pin = ["taskset", "-c", cpus.split(",")[0]] if cpus else []
    # utilization.gpu is a trailing average: let the previous lock holder decay to 0 % before timing
    time.sleep(3)
    before = gpu_state()
    for _ in range(15):
        if before.get("idle"):
            break
        time.sleep(1)
        before = gpu_state()
    raw, tmp = a.out + ".raw.json", a.out + ".pass.json"
    quick = ["--quick"] if a.quick else []
    t0 = time.time()
    samples = {}
    s1 = {"context_s": [], "first_launch_s": [], "first_alloc_s": [], "second_launch_s": [], "process_s": []}
    best_rec, state = {}, {"failed": 0, "passes": 0}

    def supp_min(v):
        sv = sorted(v)
        return sv[min(ESTIMATOR_RANK - 1, len(sv) - 1)]  # 2nd-best over fixed sample size: rejects 1-sample fluke without quantile bias

    def host_pass():
        t1 = time.time()
        r = subprocess.run(pin + [a.bench, "--only", HOST_GROUP, "--reps", "3", "--target-ms", "10", "--out", tmp], capture_output=True)
        if not os.path.exists(tmp):
            sys.exit("roof.py measure: host-side pass failed: " + r.stderr.decode()[-300:])
        hp = rj.load(tmp)
        os.remove(tmp)
        state["passes"] += 1
        for k in ("context_s", "first_launch_s", "first_alloc_s", "second_launch_s"):
            s1[k].append(hp["s1"][k])
        for rec in hp["results"]:
            if "RESULT MISMATCH" in rec.get("check", ""):
                state["failed"] += 1
            if rec["check_ok"]:
                samples.setdefault(rec["name"], []).append(rec["s_per_unit_best"])
                if rec["name"] not in best_rec or rec["s_per_unit_best"] < best_rec[rec["name"]]["s_per_unit_best"]:
                    best_rec[rec["name"]] = rec
        return time.time() - t1

    def unsupported_in(mapping):
        return sorted(k for k, v in mapping.items() if len(v) < CONFIRM_RANK or sorted(v)[CONFIRM_RANK - 1] > supp_min(v) * (1.0 + PLATEAU))

    def converged():
        return not unsupported_in(samples)

    for _ in range(a.host_passes_min // 2):
        host_pass()
    rc = subprocess.run(pin + [a.bench, "--out", raw] + quick).returncode
    if not os.path.exists(raw):
        sys.exit("roof.py measure: the benchmark wrote no output (rc %d)" % rc)
    d = rj.load(raw)
    os.remove(raw)
    for k in ("context_s", "first_launch_s", "first_alloc_s", "second_launch_s"):
        s1[k].append(d["s1"][k])
    while state["passes"] < a.host_passes_min or (not converged() and state["passes"] < a.host_passes_max):
        host_pass()
    for _ in range(a.s1_reps):
        t1 = time.time()
        r = subprocess.run(pin + [a.bench, "--only", "none", "--out", tmp], capture_output=True)
        if r.returncode != 0:
            sys.exit("roof.py measure: start-up repeat failed: " + r.stderr.decode()[-300:])
        s1["process_s"].append(time.time() - t1)
        x = rj.load(tmp)["s1"]
        os.remove(tmp)
        for k in ("context_s", "first_launch_s", "first_alloc_s", "second_launch_s"):
            s1[k].append(x[k])
    bench_seconds = time.time() - t0
    for r in d["results"]:
        if r["name"] in samples:
            if r["check_ok"]:
                samples[r["name"]].append(r["s_per_unit_best"])
            b = best_rec.get(r["name"])
            if b and b["s_per_unit_best"] < r["s_per_unit_best"]:
                r.update(b)
            r["process_bests"] = samples[r["name"]]
            r["s_per_unit_best"] = supp_min(samples[r["name"]])
    host_unsupported = unsupported_in(samples)
    s1_unsupported = unsupported_in({"s1.context_s": s1["context_s"], "s1.first_launch_s": s1["first_launch_s"]})
    supported = len(host_unsupported) == 0
    d["failed_checks"] += state["failed"]
    if state["failed"]:
        rc = rc or 1
    hold = {"schema": HOLD_SCHEMA, "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "bench_seconds": bench_seconds, "bench_rc": rc,
            "pinned_cpu": cpus.split(",")[0] if cpus else None, "host_passes": state["passes"],
            "host_minima_supported": supported, "host_minima_unsupported": host_unsupported,
            "s1_minima_supported": len(s1_unsupported) == 0, "s1_minima_unsupported": s1_unsupported,
            "host_rule": "2nd-best order statistic (#%d) over fresh processes; host_minima_supported checks whether 3rd-best (#%d) confirms 2nd-best within %.1f %% for all host-group benchmarks"
                         % (ESTIMATOR_RANK, CONFIRM_RANK, 100 * PLATEAU),
            "gpu_before": before, "gpu_after": gpu_state(), "s1_fresh_processes": s1}
    hold.update(d)
    rj.dump(hold, a.out)
    print("roof.py measure: %d results, %d failed checks, dead-work mutant %d/%d caught, idle_before=%s, %d host passes (supported: %s), %.0f s -> %s"
          % (len(d["results"]), d["failed_checks"], d["selftest_mutants_caught"], d["selftest_mutants"], before.get("idle"),
             state["passes"], supported, bench_seconds, a.out))
    return 0 if rc == 0 else 1


def constants_of(hold):
    """name -> best seconds per unit (minimum over repeats) for every real benchmark, plus S1 minima."""
    c = {}
    for r in hold["results"]:
        if not r["expect_fail"]:
            c[r["name"]] = r["s_per_unit_best"]
    for k in ("context_s", "first_launch_s"):
        c["s1." + k] = min(hold["s1_fresh_processes"][k])
    return c


def cmd_compare(a):
    A, B = rj.load(a.a), rj.load(a.b)
    ca, cb = constants_of(A), constants_of(B)
    rows, worst, bad = [], 0.0, []
    for name in sorted(set(ca) | set(cb)):
        if name not in ca or name not in cb:
            bad.append(name)
            rows.append({"name": name, "a": ca.get(name), "b": cb.get(name), "rel_diff": None, "ok": False})
            continue
        rel = abs(ca[name] - cb[name]) / min(ca[name], cb[name])
        ok = rel <= a.tol
        worst = max(worst, rel)
        if not ok:
            bad.append(name)
        rows.append({"name": name, "a": ca[name], "b": cb[name], "rel_diff": rel, "ok": ok})
    out = {"schema": "swg-roof-compare 1", "holds": [A["utc"], B["utc"]], "tolerance": a.tol, "constants": len(rows), "worst_rel_diff": worst,
           "outside": bad, "verdict": "PASS" if not bad else "FAIL", "rows": rows}
    if a.out:
        rj.dump(out, a.out)
    print("roof.py compare: %d constants, worst %.2f %%, outside %.0f %%: %s -> %s"
          % (len(rows), 100 * worst, 100 * a.tol, ", ".join("%s %.1f%%" % (r["name"], 100 * r["rel_diff"]) for r in rows if not r["ok"] and r["rel_diff"] is not None) or "none",
             out["verdict"]))
    return 0 if not bad else 1


def parse_ops(s):
    return {k: float(v) for k, v in (x.split(":") for x in s.split(",") if x)}


def cmd_constants(a):
    holds = [rj.load(p) for p in a.holds]
    dev = holds[0]["device"]
    for h in holds[1:]:
        if h["device"]["name"] != dev["name"] or h["device"]["sms"] != dev["sms"]:
            sys.exit("roof.py constants: the holds are from different devices")
    for h in holds:
        if h["failed_checks"] != 0 or h["selftest_mutants_caught"] != h["selftest_mutants"] or h["selftest_mutants"] < 1:
            sys.exit("roof.py constants: hold %s has failed checks or an uncaught dead-work mutant" % h["utc"])
    best, meta = {}, {}
    for h in holds:
        for name, v in constants_of(h).items():
            best[name] = min(v, best.get(name, float("inf")))
        for r in h["results"]:
            if not r["expect_fail"]:
                meta[r["name"]] = {"unit": r["unit"], "ops": r["ops"], "config": r["config"]}
    b = lambda n: best[n]  # noqa: E731
    # ---- memory: BW* = best sustained rate; also export separated read/write and read+write rates
    bw = {n: 1.0 / v for n, v in best.items() if DRAM_KINDS.match(n)}
    bw_star_kind = max(bw, key=bw.get)
    bw_read = max(bw["mem.read_coalesced"], bw["mem.read_coalesced64"])
    bw_write = bw["mem.write_coalesced"]
    bw_rw_coalesced = max(bw["mem.copy_coalesced64"], bw["mem.copy_coalesced"], bw["mem.update_coalesced"])
    # ---- operation classes with all SMs busy: seconds of the whole device per operation
    cls = {"add": b("arith.add.thr") / 2, "mul": b("arith.mul.thr") / 2, "fma": b("arith.fma.thr"),
           "dadd": b("arith.dadd.thr") / 2, "dmul": b("arith.dmul.thr") / 2, "ddiv": b("arith.ddiv.thr") / 2}
    cls["div"] = min(b("arith.div.thr") / 2, b("arith.back.thr") - cls["mul"] - cls["add"], b("arith.fwd_full.thr") - 2 * cls["mul"] - 2 * cls["add"])
    cls["sqrt"] = min(b("arith.sqrtadd.thr") - cls["add"], b("fn.sqrt.thr") - b("fn.base.thr"))
    for fn in ("exp", "log", "log10", "pow", "sinh", "cosh", "tanh", "sin", "cos", "atan2"):
        cls[fn] = b("fn.%s.thr" % fn) - b("fn.base.thr")
    for fn in ("exp", "log", "pow", "sinh", "tanh"):
        cls["d" + fn] = b("fn.d%s.thr" % fn) - b("fn.dbase.thr")
    cls["cmp"] = 0.0
    add_check = {}
    for n in ("arith.muladd.thr", "arith.fwd_rhs.thr", "arith.back.thr", "arith.fwd_full.thr", "mix.transport_bin.strict.thr"):
        pred = sum(cls[k] * v for k, v in parse_ops(meta[n]["ops"]).items())
        add_check[n] = {"measured_s": b(n), "sum_of_classes_s": pred, "ratio": b(n) / pred}
    eta = min(1.0, min(v["ratio"] for v in add_check.values()))
    # ---- dependent-chain latency of one lane
    lat = {"add": b("arith.add.lat1") / 2, "mul": b("arith.mul.lat1") / 2, "div": b("arith.div.lat1") / 2, "fma": b("arith.fma.lat1"),
           "muladd": b("arith.muladd.lat1"), "sqrt": b("arith.sqrtadd.lat1") - b("arith.add.lat1") / 2,
           "fwd_rhs": b("arith.fwd_rhs.lat1"), "back": b("arith.back.lat1"), "fwd_full": b("arith.fwd_full.lat1"),
           "fwd_rhs_fma": b("arith.fwd_rhs_fma.lat1"), "back_fma": b("arith.back_fma.lat1"), "back_fma_recip": b("arith.back_fma_recip.lat1"),
           "roundtrip_shared": b("dep.roundtrip_shared.lat1") - b("arith.add.lat1") / 2,
           "roundtrip_global": b("dep.roundtrip_global.lat1") - b("arith.add.lat1") / 2}
    lat["div_num"] = min(lat["div"], lat["back"] - lat["fwd_rhs"])
    # ---- width-scaling calibration curves (ADR-0004 §1)
    width_scaling = {"mix_strict": [], "mem_update": []}
    for name, v in sorted(best.items()):
        m = WIDTH_NAME.match(name)
        if not m:
            continue
        fam, tag = m.group(1), m.group(2)
        cm = WIDTH_CTAS.search(meta[name]["config"])
        if not cm:
            sys.exit("roof.py constants: missing width_ctas in config for %s" % name)
        ctas = int(cm.group(1))
        width_scaling[fam].append({"name": name, "tag": tag, "ctas": ctas, "s_per_unit": v, "rate_per_s": 1.0 / v})
    for fam in width_scaling:
        width_scaling[fam].sort(key=lambda r: (r["ctas"], r["tag"]))
    # ---- hand-off: cheapest mechanism with defined ordering, plus grid barrier & task fence
    hand = {n: v for n, v in best.items() if DEFINED_HANDOFF.match(n)}
    on_device = {n: v for n, v in hand.items() if not n.startswith("dep.host_launch_")}
    grid_bars = {n: v for n, v in hand.items() if n.startswith("dep.grid_barrier.")}
    t_sync_kind = min(hand, key=hand.get)
    relaxed = {n: v for n, v in best.items() if n.startswith("dep.relay.relaxed.")}
    slug = re.sub(r"[^a-z0-9]+", "_", dev["name"].lower()).strip("_")
    out = {
        "schema": CONST_SCHEMA, "card": slug, "device": dev, "build": holds[0]["build"],
        "holds": [{"utc": h["utc"], "gpu_before": h["gpu_before"], "gpu_after": h["gpu_after"], "bench_seconds": h["bench_seconds"]} for h in holds],
        "derived": {
            "bw_star_bytes_per_s": bw[bw_star_kind], "bw_star_kind": bw_star_kind,
            "bw_nominal_bytes_per_s": dev["nominal_bandwidth_bytes_per_s"], "bw_star_over_nominal": bw[bw_star_kind] / dev["nominal_bandwidth_bytes_per_s"],
            "bw_read_bytes_per_s": bw_read, "bw_write_bytes_per_s": bw_write,
            "bw_rw_coalesced_bytes_per_s": bw_rw_coalesced,
            "bw_update_coalesced_bytes_per_s": bw["mem.update_coalesced"],
            "bw_update_strided_bytes_per_s": bw["mem.update_rows_mdc"],
            "bw_by_kind_bytes_per_s": bw, "bw_cached_read_bytes_per_s": 1.0 / b("mem.read_cached"), "bw_shared_bytes_per_s": 1.0 / b("smem.move"),
            "class_seconds_per_op": cls, "class_additivity": add_check, "class_model_factor": eta,
            "mix": {"strict_s_per_bin": b("mix.transport_bin.strict.thr"), "fma_s_per_bin": b("mix.transport_bin.fma.thr"),
                    "fma_gain": b("mix.transport_bin.strict.thr") / b("mix.transport_bin.fma.thr"), "ops": meta["mix.transport_bin.strict.thr"]["ops"],
                    "strict_over_sum_of_classes": add_check["mix.transport_bin.strict.thr"]["ratio"]},
            "latency_seconds": lat,
            "width_scaling": width_scaling,
            "t_sync_star_s": hand[t_sync_kind], "t_sync_star_kind": t_sync_kind,
            "t_sync_on_device_s": min(on_device.values()),
            "t_grid_barrier_s": min(grid_bars.values()),
            "t_grid_barrier_lanes_s": hand["dep.grid_barrier.gsm.lanes"],
            "t_relay_task_fence_s": hand["dep.relay.task_fence.gsm"],
            "t_sync_host_launch_sync_s": min(v for n, v in hand.items() if "host_launch_sync" in n),
            "t_sync_host_launch_nosync_s": min(v for n, v in hand.items() if "host_launch_nosync" in n),
            "t_sync_relaxed_reported_only_s": min(relaxed.values()) if relaxed else None,
            "handoff_seconds": hand,
            "transfer_bytes_per_s": {n: 1.0 / v for n, v in best.items() if n.startswith("xfer.") and not n.endswith(".4k")},
            "transfer_small_call_s": {n: v * 4096 for n, v in best.items() if n.startswith("xfer.") and n.endswith(".4k")},
            "s1_floor_s": {k: {"min": min(sum((h["s1_fresh_processes"][k] for h in holds), [])),
                               "median": statistics.median(sum((h["s1_fresh_processes"][k] for h in holds), []))}
                           for k in ("context_s", "first_launch_s", "first_alloc_s", "process_s")},
        },
        "best_s_per_unit": best, "benchmarks": meta,
    }
    out["device"] = dict(dev, occupancy=occupancy_record(dev))
    rj.dump(out, a.out.replace("<card>", slug))
    print(slug)
    return 0


# CTA footprint probes (threads, registers/thread, static shared bytes) at which the vendor calculator is evaluated;
# topt.py's own occupancy model must reproduce every one of them (selftest). Generic footprints, no card values.
OCC_PROBE_THREADS = (32, 64, 96, 128, 256, 512, 1000, 1024)
OCC_PROBE_REGS = (16, 32, 40, 64, 65, 96, 128, 255)
OCC_PROBE_SMEM = (0, 1000, 5376, 9472, 20000, 40000)


def occ_smem_sweep(dev):
    """r3: static shared-memory probes around this record's own per-block limits (default and opt-in, minus/plus the
    per-block reservation and one allocation step), derived from the record, never a card literal."""
    d, o = int(dev["shared_mem_per_block"]), int(dev["shared_mem_per_block_optin"])
    r = int(dev.get("reserved_shared_mem_per_block", 0))
    vals = {0, d - 1024, d - r, d - r + 1, d, d + 1, d + 1024, 1 << 16, o - r, o - r + 1, o, o + 1, o + 4096}
    return sorted(v for v in vals if v >= 0)


def occupancy_record(dev, extra_probes=()):
    """NVIDIA's host-only occupancy calculator for this device record (no GPU call)."""
    inc = None
    nvcc = shutil.which("nvcc")
    cands = [os.path.join(os.environ["CUDA_HOME"], "include")] if os.environ.get("CUDA_HOME") else []
    if nvcc:
        base = os.path.dirname(os.path.dirname(os.path.realpath(nvcc)))
        cands += [os.path.join(base, "include")] + sorted(glob.glob(os.path.join(base, "targets", "*", "include")))
    for c in cands:
        if os.path.exists(os.path.join(c, "cuda_occupancy.h")):
            inc = c
            break
    if inc is None:
        sys.exit("roof.py: cuda_occupancy.h not found (CUDA_HOME / nvcc from scripts/host.sh)")
    cxx = os.environ.get("CXX") or shutil.which("g++") or shutil.which("c++")
    if not cxx:
        sys.exit("roof.py: no host C++ compiler for tools/roof/occ.cpp")
    if "reserved_shared_mem_per_block" in dev:
        reserved, reserved_src = int(dev["reserved_shared_mem_per_block"]), "device record"
    elif int(dev["arch_major"]) < 8:
        reserved, reserved_src = 0, ("[I] not in the device record; 0 below compute capability 8 (the per-block driver reservation that "
                                     "cuda_occupancy.h adds exists from compute capability 8 on)")
    else:
        sys.exit("roof.py: the device record lacks reserved_shared_mem_per_block (needed from compute capability 8 on): re-measure")
    probes = ["%d:%d:%d" % (t, r, s) for t in OCC_PROBE_THREADS for r in OCC_PROBE_REGS for s in OCC_PROBE_SMEM]
    probes += [k for k in extra_probes if k not in probes]
    with tempfile.TemporaryDirectory() as td:
        exe = os.path.join(td, "occ")
        src = os.path.join(os.path.dirname(os.path.abspath(__file__)), "occ.cpp")
        p = subprocess.run([cxx, "-O1", "-std=c++17", "-I", inc, src, "-o", exe], capture_output=True, text=True)
        if p.returncode != 0:
            sys.exit("roof.py: occ.cpp does not compile: " + p.stderr[-400:])
        args = [str(int(dev[k])) for k in ("arch_major", "arch_minor", "max_threads_per_block", "max_threads_per_sm", "regs_per_block",
                                           "regs_per_sm", "warp", "shared_mem_per_block", "shared_mem_per_sm", "sms",
                                           "shared_mem_per_block_optin")] + [str(reserved)]
        p = subprocess.run([exe] + args + probes, capture_output=True, text=True)
        if p.returncode != 0:
            sys.exit("roof.py: occ failed: " + p.stderr[-400:])
        rec = rj.loads(p.stdout)
    rec["reserved_smem_source"] = reserved_src
    return rec


def cmd_occupancy(a):
    const = rj.load(a.constants)
    const["device"] = dict(const["device"], occupancy=occupancy_record(const["device"]))
    rj.dump(const, a.constants)
    occ = const["device"]["occupancy"]
    print("roof.py occupancy: %s, compute %s, max %d CTAs/SM, warp registers in units of %d, %d probes -> %s"
          % (occ["source"], occ["compute"], occ["max_blocks_per_sm"], occ["reg_alloc_unit"], len(occ["probes_threads_regs_smem"]), a.constants))
    return 0


def synthetic_occupancy(records):
    """r3: vendor occupancy records for device records given as data (the dev card's record and synthetic records of
    other compute capabilities): standard probes + the shared-memory sweep around each record's own limits."""
    out = []
    for r in records:
        dev = {k: v for k, v in r["device"].items() if k != "occupancy"}
        sweep = ["%d:%d:%d" % (t, g, s) for t in (32, 128, 256, 1024) for g in (16, 64) for s in occ_smem_sweep(dev)]
        out.append(dict(r, device=dict(dev, occupancy=occupancy_record(dev, sweep))))
    return out


def cmd_occupancy_synthetic(a):
    fx = rj.load(a.fixture)
    new = dict(fx, records=synthetic_occupancy(fx["records"]))
    if a.check:
        same = new == fx
        print("roof.py occupancy-synthetic: %d records, %d vendor probes, fixture %s" % (
            len(new["records"]), sum(len(r["device"]["occupancy"]["probes_threads_regs_smem"]) for r in new["records"]),
            "reproduced" if same else "DIFFERS"))
        return 0 if same else 1
    rj.dump(new, a.fixture)
    print("roof.py occupancy-synthetic: wrote %d records -> %s" % (len(new["records"]), a.fixture))
    return 0


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("measure")
    m.add_argument("--bench", required=True)
    m.add_argument("--out", required=True)
    m.add_argument("--s1-reps", type=int, default=4)
    m.add_argument("--host-passes-min", type=int, default=20)
    m.add_argument("--host-passes-max", type=int, default=20)
    m.add_argument("--quick", action="store_true")
    c = sub.add_parser("compare")
    c.add_argument("a")
    c.add_argument("b")
    c.add_argument("--tol", type=float, default=0.03)
    c.add_argument("--out")
    k = sub.add_parser("constants")
    k.add_argument("holds", nargs="+")
    k.add_argument("--out", required=True)
    o = sub.add_parser("occupancy")
    o.add_argument("--constants", required=True)
    y = sub.add_parser("occupancy-synthetic")
    y.add_argument("--fixture", required=True)
    y.add_argument("--check", action="store_true", help="recompute and compare instead of writing")
    a = ap.parse_args()
    sys.exit({"measure": cmd_measure, "compare": cmd_compare, "constants": cmd_constants, "occupancy": cmd_occupancy,
              "occupancy-synthetic": cmd_occupancy_synthetic}[a.cmd](a))


if __name__ == "__main__":
    main()
