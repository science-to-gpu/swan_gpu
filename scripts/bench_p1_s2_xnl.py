#!/usr/bin/env python3
"""P1 measurement-only speed audit (SWAN_GPU v2.4.0 Wave-1, lane v24-contracts-docker; zero kernel changes).

Three numbers on the development host (sm_61), every one against the pinned pristine serial SWAN 41.51 (exe sha256
bbd80445...) and every GPU output byte-identical to that serial run:
  (a) S2 obstacle / diffraction speed: the two promoted v2.3.0 decks as pinned (free stop, outputs == manifest pins) and
      ~100x100 scaled twins (forced iterations, differential per-iteration time).
  (b) full-run hosted IQUAD=51 (exact 4-wave, GEN3 WESTH, M1-POS) wall vs serial on a 21x21 x 31x36-bin twin of the
      promoted m5_xnl_crown_precor deck, forced 2 and 6 iterations: end-to-end wall and per-iteration time reported
      separately (iteration 1 is the PRECOR GEN2 first guess without quadruplets).
  (c) P3 (>= 10^6 active points, 36x32 bins, gate >= 100x vs serial): GPU wall at forced 2 iterations; the serial run only
      if the measured serial RSS ramp extrapolates to <= --serial-rss-cap-gb and enough RAM is free, otherwise the
      ratio is [U] with the measured GPU time, peak VRAM and the serial RAM estimate.

Phases (the GPU phase runs inside ONE hold of the shared GPU lock, the serial phase needs no GPU):
  serial   --oracle EXE --out serial.json        pinned serial runs (one timing CPU, rusage CPU/wall recorded)
  gpu      --build-cuda DIR --out gpu.json       CUDA release host/swangpu runs (SWG_FALLBACK=none), VRAM sampler
  assemble --serial S --gpu G --out receipt.json  same commit + clean tree + 0 diffs + numbers; sealed receipt
  --selftest                                     judge / deck-edit / extrapolation mutation probes (no binaries)

Pre-registered before any number was seen (lane contract v24-contracts-docker): (a) and (b) are report-only numbers;
(c) is scored against the P3 gate (>= 100x end-to-end at forced N=2; sm_61 expected to miss). Any output byte difference,
refusal, Fortran fallback or provenance gap makes the receipt ok=false. Labels: [M] measured, [I] inferred, [U] unknown.
"""
import argparse
import datetime
import os
import platform
import re
import shutil
import statistics
import subprocess
import sys
import threading
import time

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from tests.lib import swg_evidence as E  # noqa: E402

LANE = "v24-contracts-docker"
SCHEMA = "swg-p1-speed-audit/1"
PINNED_ORACLE_SHA256 = "bbd80445984023a905c26d6f2c684ad087bd3afe2ff33cab4f0aeef397c7302f"
P3_GATE_X = 100.0
P3_POINTS_MIN = 10 ** 6
PRINT_VOLATILE_LINE = 2          # PRINT line 3 = "Execution started at ..."
VOLATILE = {"PRINT", "INPUT", "swaninit", "norm_end", "Errfile", "swg_run.jsonl", "stdout.log", "stderr.log"}
# side files of the serial XNL library (interaction-coefficient cache + its diagnostics), not SWAN model outputs: listed in
# the receipt per run, never part of the byte-identity comparison (the crown gate compares the deck-requested outputs)
SIDE_FILE_RE = re.compile(r"^(?:quad\d+\.bqf|xnl4v5\.log|xnl4v5\.prt)$")
ITER_RE = re.compile(r"^ iteration\s+(\d+); sweep \d+\s*$")
FORCED_NUM = "NUM STOPC 0.005 0.01 0.005 101. STAT {n}"


class BenchError(Exception):
    pass


def need(cond, msg):
    if not cond:
        raise BenchError(msg)


def utc_now():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# ================================================================================================== decks
def read_text(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


def replace_once(text, old, new):
    need(text.count(old) == 1, f"deck edit: expected exactly one {old!r}")
    out = text.replace(old, new)
    need(out != text, f"deck edit {old!r} is a no-op")
    return out


def replace_line(text, prefix, new):
    lines = text.split("\n")
    hits = [i for i, ln in enumerate(lines) if ln.startswith(prefix)]
    need(len(hits) == 1, f"deck edit: expected exactly one line starting {prefix!r}, got {len(hits)}")
    need(lines[hits[0]] != new, f"deck edit of {prefix!r} is a no-op")
    lines[hits[0]] = new
    return "\n".join(lines)


def deck_grid(text):
    """(points, mdc, msc) of a regular CGRID deck: points = (MXC+1)*(MYC+1), MSC = msc+1 frequencies."""
    m = re.search(r"^CGRID\s+(?:REG\s+)?(\S+\s+){5}(\d+)\s+(\d+)\s+CIRCLE\s+(\d+)\s+\S+\s+\S+\s+(\d+)\s*$", text, re.M)
    need(m is not None, "deck has no regular CGRID ... CIRCLE line")
    return (int(m.group(2)) + 1) * (int(m.group(3)) + 1), int(m.group(4)), int(m.group(5)) + 1


def s2_manifest():
    doc = E.load_strict(os.path.join(REPO_ROOT, "tests/s2/decks/v23_manifest.json"))
    return {d["name"]: d for d in doc["decks"]}


def s2_scaled(text, n):
    t = replace_line(text, "CGRID REG 0. 0. 0. 1200. 900. 48 36 ",
                     "CGRID REG 0. 0. 0. 1200. 900. 99 99 CIRCLE 36 0.05 1.0 24")
    return replace_line(t, "NUM STOPC ", FORCED_NUM.format(n=n))


def xnl_no_redquad(text):
    t = replace_once(text, "XP YP DEP HS TM01 RTP DIR DSPR REDQUAD\n", "XP YP DEP HS TM01 RTP DIR DSPR\n")
    return replace_once(t, "XP YP DEP HS TM01 RTP TPS DIR DSPR REDQUAD\n", "XP YP DEP HS TM01 RTP TPS DIR DSPR\n")


def xnl_scaled(text, n):
    t = replace_line(text, "CGRID 0. 0. 0. 4000. 2000. 4 2 ", "CGRID 0. 0. 0. 4000. 2000. 20 20 CIRCLE 36 0.04 1.0 30")
    t = replace_once(t, "NUM STOPC 0.005 0.01 0.005 101. STAT 4", FORCED_NUM.format(n=n))
    return t


def p3_deck(n, nx=999, ny=999):
    return "\n".join([
        "PROJ 'p3dia' 'P3'",
        "$ P1 speed audit P3: 10^6-point regular grid, 36 directions x 32 frequencies, GEN3 WESTH + BREAKING +",
        "$ FRICTION JONSWAP + DIA (QUADRUPL), stationary, forced iteration count (NPNTS 101 percent)",
        f"CGRID REG 0. 0. 0. 20000. 20000. {nx} {ny} CIRCLE 36 0.0521 1. 31",
        "INPGRID BOTTOM REG 0. 0. 0. 1 1 20000. 20000.",
        "READINP BOTTOM 1. 'p3.bot' 3 0 FREE",
        "WIND 12. 20.",
        "BOUND SHAPESPEC JONSWAP 3.3 PEAK DSPR DEGREES",
        "BOUNDSPEC SIDE W CCW CONSTANT PAR 1.8 8.0 10. 20.",
        "GEN3 WESTH",
        "BREAKING",
        "FRICTION JONSWAP",
        "QUADRUPL",
        FORCED_NUM.format(n=n),
        "POINTS 'P' 5000. 10000. 10000. 10000. 15000. 10000.",
        "BLOCK 'COMPGRID' NOHEAD 'p3.mat' LAYOUT 3 XP YP DEP HS TM01 RTP DIR DSPR QB",
        "TABLE 'P' HEAD 'p3.tab' XP YP DEP HS TM01 RTP DIR DSPR",
        "COMPUTE",
        "STOP",
        ""])


P3_BOT = "30. 30.\n12. 12.\n"   # 2x2 bottom grid: 30 m (west) .. 12 m (east), every point wet


def build_cases(p3_n=2):
    """The pre-registered case list: (id, group, files{name: text|("copy", src, sha)}, pins{output: sha} or None, forced N)."""
    man = s2_manifest()
    cases = []
    for name in ("v23_obs_trans_refl_bsbt", "v23_obs_diffr_harbor"):
        e = man[name]
        deck = read_text(os.path.join(REPO_ROOT, e["deck"]))
        need(E.sha256_bytes(deck.encode("utf-8")) == e["deck_sha256"], f"{name}: deck sha256 != manifest")
        files = {i["name"]: ("copy", i["src"], i["sha256"]) for i in e["inputs"]}
        cases.append({"id": f"s2_{name[4:]}", "group": "S2", "deck": deck, "files": files, "pins": e["outputs"],
                      "forced": None})
        for n in (3, 10):
            cases.append({"id": f"s2_{name[4:]}_100x100_n{n}", "group": "S2", "deck": s2_scaled(deck, n), "files": files,
                          "pins": None, "forced": n})
    cdir = "tests/cases/m5_xnl_crown_precor"
    cj = E.load_strict(os.path.join(REPO_ROOT, cdir, "case.json"))
    need(cj["reference"]["exe_sha256"] == PINNED_ORACLE_SHA256, "m5_xnl_crown_precor: reference exe != pinned oracle")
    deck = read_text(os.path.join(REPO_ROOT, cdir, cj["deck"]))
    need(E.sha256_bytes(deck.encode("utf-8")) == cj["deck_sha256"], "m5_xnl_crown_precor: deck sha256 != case.json")
    files = {i["name"]: ("copy", i["src"], i["sha256"]) for i in cj["inputs"]}
    # REDQUAD output sets LADDS, which the hoisted IQUAD=51 M1-POS path refuses (src/point/m1pos_case.cpp): the bench
    # decks drop that one output quantity so the release binary takes the promoted M1-POS XNL path
    deck = xnl_no_redquad(deck)
    cases.append({"id": "xnl51_precor_5x3_n4", "group": "XNL", "deck": deck, "files": files, "pins": None,
                  "forced": 4})
    for n in (2, 6):
        cases.append({"id": f"xnl51_precor_21x21_n{n}", "group": "XNL", "deck": xnl_scaled(deck, n), "files": files,
                      "pins": None, "forced": n})
    cases.append({"id": f"p3_dia_1000x1000_n{p3_n}", "group": "P3", "deck": p3_deck(p3_n), "files": {"p3.bot": P3_BOT},
                  "pins": None, "forced": p3_n})
    ids = [c["id"] for c in cases]
    need(len(ids) == len(set(ids)), "duplicate case id")
    return cases


def p3_ramp_cases():
    return [{"id": f"p3_ramp_{k}", "group": "P3RAMP", "deck": p3_deck(1, k - 1, k - 1), "files": {"p3.bot": P3_BOT},
             "pins": None, "forced": 1} for k in (100, 200, 300)]


def stage(case, d):
    os.makedirs(d)
    for name, spec in case["files"].items():
        if type(spec) is str:
            with open(os.path.join(d, name), "w", newline="\n") as f:
                f.write(spec)
        else:
            _, src, sha = spec
            p = os.path.join(REPO_ROOT, src)
            need(E.sha256_file(p) == sha, f"{case['id']}: input {src} sha256 mismatch")
            shutil.copy2(p, os.path.join(d, name))
    with open(os.path.join(d, "INPUT"), "w", newline="\n") as f:
        f.write(case["deck"])


def safe_remove_dir(d, root):
    """Delete one run directory by exact path, only below this bench's work root."""
    rd, rr = os.path.realpath(d), os.path.realpath(root)
    need(rd.startswith(rr + os.sep) and os.path.basename(rd) != "", f"refusing to delete {d} outside {root}")
    if os.path.isdir(rd):
        shutil.rmtree(rd)


# ================================================================================================== run + evidence
def run_timed(argv, cwd, env, timeout_s, on_start=None):
    """Run one child; return wall seconds, rc, rusage (user+sys CPU seconds, maxrss KiB) of exactly that child."""
    with open(os.path.join(cwd, "stdout.log"), "wb") as fo, open(os.path.join(cwd, "stderr.log"), "wb") as fe:
        t0 = time.perf_counter()
        p = subprocess.Popen(argv, cwd=cwd, env=env, stdin=subprocess.DEVNULL, stdout=fo, stderr=fe)
        if on_start is not None:
            on_start(p.pid)
        deadline = t0 + timeout_s
        while True:
            pid, status, ru = os.wait4(p.pid, os.WNOHANG)
            if pid == p.pid:
                break
            if time.perf_counter() > deadline:
                p.kill()
                pid, status, ru = os.wait4(p.pid, 0)
                raise BenchError(f"{argv[-1]} timed out after {timeout_s}s in {cwd}")
            time.sleep(0.02)
        wall = time.perf_counter() - t0
    p.returncode = os.waitstatus_to_exitcode(status)
    return {"wall_s": round(wall, 4), "rc": p.returncode, "cpu_s": round(ru.ru_utime + ru.ru_stime, 4),
            "maxrss_kib": ru.ru_maxrss}


def print_body_sha(path):
    with open(path, "r", errors="replace") as f:
        lines = f.read().split("\n")
    body = [ln for i, ln in enumerate(lines) if i != PRINT_VOLATILE_LINE and not ln.startswith(" SWG:")]
    return E.sha256_bytes("\n".join(body).encode("utf-8"))


def print_iterations(path):
    with open(path, "r", errors="replace") as f:
        its = [int(m.group(1)) for m in (ITER_RE.match(ln) for ln in f.read().split("\n")) if m]
    return max(its) if its else 0


def collect(d, case):
    """Hashes of every non-volatile output, the PRINT body hash, Errfile presence and serial-visible iteration count."""
    need(os.path.isfile(os.path.join(d, "PRINT")), f"{case['id']}: no PRINT")
    names = sorted(n for n in os.listdir(d) if n not in VOLATILE and n not in case["files"])
    outs = [n for n in names if not SIDE_FILE_RE.match(n)]
    need(len(outs) > 0, f"{case['id']}: no outputs")
    return {"outputs": {n: E.sha256_file(os.path.join(d, n)) for n in outs},
            "side_files": [n for n in names if SIDE_FILE_RE.match(n)],
            "print_body_sha256": print_body_sha(os.path.join(d, "PRINT")),
            "errfile": os.path.exists(os.path.join(d, "Errfile")),
            "norm_end": os.path.exists(os.path.join(d, "norm_end")),
            "print_iterations": print_iterations(os.path.join(d, "PRINT"))}


def gpu_dispatch(d):
    with open(os.path.join(d, "swg_run.jsonl"), "rb") as f:
        recs = E.loads_jsonl_strict(f.read())
    disp = [r for r in recs if type(r) is dict and r.get("type") == "dispatch"]
    hdr = [r for r in recs if type(r) is dict and r.get("type") == "run"]
    need(len(disp) == 1 and len(hdr) == 1, f"{d}: expected 1 run header + 1 dispatch, got {len(hdr)}/{len(disp)}")
    return hdr[0], disp[0]


def gpu_timing(disp):
    """Solver-side seconds from the dispatch record: M1-POS has per-iteration seconds, S2 has wall_ms."""
    s = disp.get("solve")
    need(type(s) is dict, "dispatch has no solve record")
    if s.get("slice") == "m1pos":
        its = s["seconds"]["iterations"]
        need(type(its) is list and all(type(x) in (int, float) for x in its), "m1pos seconds.iterations malformed")
        return {"slice": "m1pos", "iterations": s["iterations"], "solve_s": s["seconds"]["solve"],
                "iteration_s": its, "setup_s": round(s["seconds"]["tables"] + s["seconds"]["create"]
                                                     + s["seconds"]["state"], 6),
                "arena_bytes": s.get("exec", {}).get("arena_bytes"), "executor": s.get("exec", {}).get("executor"),
                "mapping": s.get("exec", {}).get("mapping")}
    need(s.get("slice") == "s2", f"unexpected solve slice {s.get('slice')!r}")
    return {"slice": "s2", "iterations": s["iterations"], "solve_s": round(s["wall_ms"] / 1000.0, 6),
            "iteration_s": None, "setup_s": None, "arena_bytes": None, "executor": None, "mapping": None}


class VramSampler(threading.Thread):
    """Polls nvidia-smi compute-apps for one pid; peak used MiB (sampling, [M] at the sampling resolution)."""

    def __init__(self, pid_fn, period=0.25):
        super().__init__(daemon=True)
        self.pid_fn, self.period, self.peak_mib, self.samples = pid_fn, period, 0, 0
        self.stop_ev = threading.Event()

    def run(self):
        while not self.stop_ev.is_set():
            pid = self.pid_fn()
            if pid:
                try:
                    out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory",
                                          "--format=csv,noheader,nounits"], capture_output=True, text=True,
                                         timeout=10).stdout
                    for ln in out.splitlines():
                        parts = [x.strip() for x in ln.split(",")]
                        if len(parts) == 2 and parts[0] == str(pid) and parts[1].isdigit():
                            self.peak_mib = max(self.peak_mib, int(parts[1]))
                            self.samples += 1
                except (OSError, subprocess.SubprocessError):
                    pass
            self.stop_ev.wait(self.period)


def gpu_info():
    q = "name,memory.total,memory.used,temperature.gpu,power.draw,power.limit,clocks.sm,clocks.mem,driver_version"
    try:
        out = subprocess.run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader"], capture_output=True,
                             text=True, timeout=20).stdout.strip().splitlines()
        apps = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader"],
                              capture_output=True, text=True, timeout=20).stdout.strip().splitlines()
    except (OSError, subprocess.SubprocessError) as e:
        return {"error": str(e)}
    vals = [x.strip() for x in out[0].split(",")] if out else []
    return {"query": dict(zip(q.split(","), vals)), "other_compute_apps": len(apps), "compute_apps_mib":
            [a.split(",")[-1].strip() for a in apps]}


def host_info():
    with open("/proc/loadavg") as f:
        la = f.read().split()[:3]
    mem = {}
    with open("/proc/meminfo") as f:
        for ln in f:
            k, v = ln.split(":", 1)
            if k in ("MemTotal", "MemAvailable"):
                mem[k] = int(v.split()[0]) * 1024
    return {"node": platform.node(), "loadavg": la, "mem_total_bytes": mem.get("MemTotal"),
            "mem_available_bytes": mem.get("MemAvailable"), "cpu_count": os.cpu_count()}


def provenance():
    head = subprocess.run(["git", "-C", REPO_ROOT, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "-C", REPO_ROOT, "status", "--porcelain", "--untracked-files=normal"],
                           capture_output=True, text=True).stdout.strip()
    return {"git_head": head, "git_dirty": bool(dirty), "dirty_paths": dirty.splitlines()[:20]}


# ================================================================================================== phases
def run_phase(args, phase):
    prov = provenance()
    need(not prov["git_dirty"] or args.allow_dirty, f"tree is dirty ({prov['dirty_paths'][:3]}); commit first")
    work = os.path.abspath(args.work)
    os.makedirs(work, exist_ok=True)
    cases = build_cases(args.p3_n)
    if args.only:
        cases = [c for c in cases if re.search(args.only, c["id"])]
    doc = {"schema": SCHEMA, "phase": phase, "lane": LANE, "started": utc_now(), "provenance": prov,
           "host": host_info(), "cases": {}}
    if phase == "serial":
        need(E.sha256_file(args.oracle) == PINNED_ORACLE_SHA256, "oracle sha256 != pinned bbd80445")
        doc["oracle"] = {"path_basename": os.path.basename(args.oracle), "exe_sha256": PINNED_ORACLE_SHA256,
                         "timing_cpu": args.cpu}
        argv = ["taskset", "-c", str(args.cpu), os.path.abspath(args.oracle)]
        env = dict(os.environ)
    else:
        exe = os.path.join(os.path.abspath(args.build_cuda), "host", "swangpu")
        lib = os.path.join(os.path.abspath(args.build_cuda), "libswg_host.so")
        need(os.access(exe, os.X_OK) and os.path.isfile(lib), f"no release host/swangpu + libswg_host.so in {args.build_cuda}")
        doc["binaries"] = {"swangpu_sha256": E.sha256_file(exe), "libswg_host_sha256": E.sha256_file(lib)}
        doc["gpu_before"] = gpu_info()
        argv = ["taskset", "-c", str(args.cpu), exe]
        env = dict(os.environ, SWG_FALLBACK="none")
        env.pop("SWG_ADMIT", None)

    def record(c, runs):
        doc["cases"][c["id"]] = {"group": c["group"], "forced": c["forced"], "pins": c["pins"],
                                 "deck_sha256": E.sha256_bytes(c["deck"].encode("utf-8")),
                                 "grid": dict(zip(("points", "mdc", "msc"), deck_grid(c["deck"]))), "runs": runs}

    # P3 RAM guard: BOTH the serial oracle and the hosted swangpu (SWAN's own host arrays) hold ~AC2 in host RAM; a
    # measured RSS ramp (forced 1 iteration) is extrapolated to 10^6 points before the P3 deck may run in this phase
    if any(c["group"] == "P3" for c in cases):
        for c in p3_ramp_cases():
            record(c, [one_run(c, work, phase, argv, env, args.timeout)])
        est = p3_rss_estimate({k: v["runs"][0] for k, v in doc["cases"].items() if v["group"] == "P3RAMP"})
        avail = host_info()["mem_available_bytes"]
        allow = (est is not None and est["predicted_bytes"] <= args.rss_cap_gb * 2 ** 30
                 and avail is not None and avail - est["predicted_bytes"] >= args.ram_margin_gb * 2 ** 30)
        doc["p3_rss_estimate"] = est
        doc["p3_decision"] = {"cap_gb": args.rss_cap_gb, "margin_gb": args.ram_margin_gb, "mem_available_bytes": avail,
                              "run": bool(allow and not args.skip_p3)}
        if not doc["p3_decision"]["run"]:
            cases = [c for c in cases if c["group"] != "P3"]
            doc["p3_decision"]["reason"] = ("--skip-p3" if args.skip_p3 else
                                            "RSS estimate above cap or not enough free RAM")
    for c in cases:
        trials = args.trials if (phase == "gpu" and c["group"] != "P3") else 1
        record(c, [one_run(c, work, phase, argv, env, args.timeout) for _ in range(trials)])
    if phase == "gpu":
        doc["gpu_after"] = gpu_info()
    doc["finished"] = utc_now()
    doc["host_after"] = host_info()
    E.unlink_stale(args.out)
    E.atomic_dump_json(doc, args.out)
    print(f"[p1-bench] {phase}: {len(doc['cases'])} cases -> {args.out}")
    return 0


def one_run(c, work, phase, argv, env, timeout_s):
    d = os.path.join(work, phase, c["id"])
    safe_remove_dir(d, work)
    stage(c, d)
    sampler = None
    holder = {"pid": 0}
    if phase == "gpu":
        sampler = VramSampler(lambda: holder["pid"])
        sampler.start()
    try:
        r = run_timed(argv, d, env, timeout_s, on_start=lambda pid: holder.update(pid=pid))
    finally:
        if sampler is not None:
            sampler.stop_ev.set()
            sampler.join()
    r.update(collect(d, c))
    if phase == "gpu":
        hdr, disp = gpu_dispatch(d)
        r["libswg"] = hdr.get("libswg")
        r["dispatch"] = {k: disp.get(k) for k in ("backend", "advance_status", "gpu_admitted", "admission", "binary",
                                                  "fp_profile", "reason", "error")}
        r["timing"] = gpu_timing(disp)
        r["vram_peak_mib"] = sampler.peak_mib
        r["vram_samples"] = sampler.samples
    safe_remove_dir(d, work)
    print(f"[p1-bench] {phase} {c['id']}: wall {r['wall_s']:.3f}s rc {r['rc']}", flush=True)
    return r


def p3_rss_estimate(ramp):
    """Least-squares line maxrss = a + b * points over the ramp, extrapolated to 10^6 points ([I])."""
    pts = []
    for cid, r in sorted(ramp.items()):
        k = int(cid.rsplit("_", 1)[1])
        if r.get("rc") == 0 and type(r.get("maxrss_kib")) is int:
            pts.append((k * k, r["maxrss_kib"] * 1024))
    if len(pts) < 2:
        return None
    n = len(pts)
    mx, my = sum(p for p, _ in pts) / n, sum(b for _, b in pts) / n
    sxx = sum((p - mx) ** 2 for p, _ in pts)
    need(sxx > 0, "degenerate ramp")
    b = sum((p - mx) * (y - my) for p, y in pts) / sxx
    a = my - b * mx
    pred = a + b * P3_POINTS_MIN
    return {"label": "[I]", "fit": "maxrss = a + b*points", "a_bytes": round(a), "b_bytes_per_point": round(b, 3),
            "ramp": [{"points": p, "maxrss_bytes": y} for p, y in pts], "predicted_points": P3_POINTS_MIN,
            "predicted_bytes": round(pred)}


# ================================================================================================== assemble
def judge(serial, gpu, git_head):
    """Pure judge: every GPU case vs its serial twin; returns (rows, errors)."""
    errs, rows = [], {}
    for doc, what in ((serial, "serial"), (gpu, "gpu")):
        p = doc.get("provenance", {})
        if p.get("git_head") != git_head or p.get("git_dirty") is not False:
            errs.append(f"{what} phase provenance: head {p.get('git_head')!r} dirty {p.get('git_dirty')!r}")
    if serial.get("oracle", {}).get("exe_sha256") != PINNED_ORACLE_SHA256:
        errs.append("serial phase oracle is not the pinned bbd80445")
    for cid, g in sorted(gpu.get("cases", {}).items()):
        s = serial.get("cases", {}).get(cid)
        row = {"group": g["group"], "grid": g["grid"], "forced": g["forced"]}
        rows[cid] = row
        gr = g["runs"]
        for i, r in enumerate(gr):
            d = r.get("dispatch", {})
            if not (r["rc"] == 0 and d.get("backend") == "cuda" and d.get("advance_status") == 0
                    and d.get("gpu_admitted") is True and d.get("binary") == "release"
                    and d.get("admission") == "gpu-validated" and d.get("fp_profile") == "strict"):
                errs.append(f"{cid} gpu run {i}: not an admitted release cuda solve: rc {r['rc']} {d}")
            if r.get("libswg") != git_head[:12]:
                errs.append(f"{cid} gpu run {i}: libswg {r.get('libswg')!r} != HEAD {git_head[:12]}")
            if r["outputs"] != gr[0]["outputs"] or r["print_body_sha256"] != gr[0]["print_body_sha256"]:
                errs.append(f"{cid} gpu run {i}: outputs differ between GPU trials")
            if r["timing"]["iterations"] != r["print_iterations"]:
                errs.append(f"{cid} gpu run {i}: jsonl iterations {r['timing']['iterations']} != PRINT "
                            f"{r['print_iterations']}")
        if g["pins"] is not None:
            for name, sha in g["pins"].items():
                if gr[0]["outputs"].get(name) != sha:
                    errs.append(f"{cid}: GPU {name} != pinned serial-oracle sha256")
            row["pinned_outputs_equal"] = all(gr[0]["outputs"].get(n) == v for n, v in g["pins"].items())
        if g["forced"] is not None and gr[0]["print_iterations"] != g["forced"]:
            errs.append(f"{cid}: forced {g['forced']} iterations but PRINT shows {gr[0]['print_iterations']}")
        gw = sorted(r["wall_s"] for r in gr)
        gs = sorted(r["timing"]["solve_s"] for r in gr)
        row["gpu"] = {"label": "[M]", "trials": len(gr), "wall_s_median": round(statistics.median(gw), 6),
                      "wall_s_all": gw, "solve_s_median": round(statistics.median(gs), 6), "iterations": gr[0]["timing"]["iterations"],
                      "slice": gr[0]["timing"]["slice"], "executor": gr[0]["timing"]["executor"],
                      "mapping": gr[0]["timing"]["mapping"], "vram_peak_mib": max(r["vram_peak_mib"] for r in gr),
                      "setup_s": gr[0]["timing"]["setup_s"]}
        its = gr[0]["timing"]["iteration_s"]
        if its:
            row["gpu"]["iteration_s"] = its
            row["gpu"]["iteration_s_after_precor_mean"] = (round(sum(its[1:]) / len(its[1:]), 6)
                                                           if len(its) > 1 else None)
        if s is None:
            row["serial"] = None
            row["speedup_wall"] = {"label": "[U]", "value": None}
            continue
        sr = s["runs"][0]
        if sr["rc"] != 0:
            errs.append(f"{cid}: serial rc {sr['rc']}")
        same = (sr["outputs"] == gr[0]["outputs"] and sr["print_body_sha256"] == gr[0]["print_body_sha256"]
                and sr["errfile"] == gr[0]["errfile"])
        if not same:
            diff = sorted(n for n in set(sr["outputs"]) | set(gr[0]["outputs"])
                          if sr["outputs"].get(n) != gr[0]["outputs"].get(n))
            errs.append(f"{cid}: GPU outputs differ from the serial oracle: {diff} print_equal "
                        f"{sr['print_body_sha256'] == gr[0]['print_body_sha256']}")
        row["serial_equal_files"] = len(sr["outputs"]) if same else 0
        row["side_files_not_compared"] = {"serial": sr.get("side_files", []), "gpu": gr[0].get("side_files", [])}
        row["diff_files"] = 0 if same else max(1, len(sr["outputs"]))
        row["serial"] = {"label": "[M]", "wall_s": sr["wall_s"], "cpu_s": sr["cpu_s"],
                         "cpu_over_wall": round(sr["cpu_s"] / sr["wall_s"], 4) if sr["wall_s"] > 0 else None,
                         "maxrss_bytes": sr["maxrss_kib"] * 1024, "iterations": sr["print_iterations"]}
        if sr["wall_s"] > 0 and row["gpu"]["wall_s_median"] > 0:
            row["speedup_wall"] = {"label": "[M]", "value": round(sr["wall_s"] / row["gpu"]["wall_s_median"], 3)}
        pts_it = g["grid"]["points"] * max(1, sr["print_iterations"])
        row["us_per_point_iter"] = {"label": "[M]", "serial": round(sr["wall_s"] * 1e6 / pts_it, 3),
                                    "gpu_wall": round(row["gpu"]["wall_s_median"] * 1e6 / pts_it, 4),
                                    "gpu_solve": round(row["gpu"]["solve_s_median"] * 1e6 / pts_it, 4)}
    return rows, errs


def differential(rows, a, b):
    """Per-iteration seconds from two forced runs of one deck (N_b > N_a): (t_b - t_a) / (N_b - N_a)."""
    ra, rb = rows.get(a), rows.get(b)
    if not ra or not rb or not ra.get("serial") or not rb.get("serial"):
        return None
    dn = rb["forced"] - ra["forced"]
    need(dn > 0, f"differential {a}->{b}: forced counts not increasing")
    s = (rb["serial"]["wall_s"] - ra["serial"]["wall_s"]) / dn
    gw = (rb["gpu"]["wall_s_median"] - ra["gpu"]["wall_s_median"]) / dn
    gs = (rb["gpu"]["solve_s_median"] - ra["gpu"]["solve_s_median"]) / dn
    pts = rb["grid"]["points"]
    out = {"label": "[M]", "iterations": f"{ra['forced'] + 1}..{rb['forced']}", "serial_s_per_iter": round(s, 6),
           "gpu_wall_s_per_iter": round(gw, 6), "gpu_solve_s_per_iter": round(gs, 6),
           "serial_us_per_point_iter": round(s * 1e6 / pts, 3), "gpu_us_per_point_iter": round(gs * 1e6 / pts, 4)}
    out["speedup_per_iter"] = round(s / gs, 3) if gs > 0 else None
    return out


def cmd_assemble(args):
    serial, gpu = E.load_strict(args.serial), E.load_strict(args.gpu)
    prov = provenance()
    need(not prov["git_dirty"] or args.allow_dirty, "tree is dirty; commit first")
    rows, errs = judge(serial, gpu, prov["git_head"])
    diffs = {}
    for g in ("v23_obs_trans_refl_bsbt", "v23_obs_diffr_harbor"):
        k = g[4:]
        diffs[f"s2_{k}_100x100"] = differential(rows, f"s2_{k}_100x100_n3", f"s2_{k}_100x100_n10")
    diffs["xnl51_precor_21x21"] = differential(rows, "xnl51_precor_21x21_n2", "xnl51_precor_21x21_n6")
    p3id = [c for c in rows if c.startswith("p3_dia_1000x1000")]
    p3 = rows[p3id[0]] if p3id else None
    p3_gate = {"gate": f">= {P3_GATE_X:g}x end-to-end wall vs pinned serial at >= 10^6 points, 36x32 bins",
               "points": p3["grid"]["points"] if p3 else None, "gpu": p3["gpu"] if p3 else None,
               "serial_rss_estimate": serial.get("p3_rss_estimate"), "serial_decision": serial.get("p3_decision"),
               "gpu_host_rss_estimate": gpu.get("p3_rss_estimate"), "gpu_decision": gpu.get("p3_decision")}
    if p3 and p3.get("serial"):
        x = p3["speedup_wall"]["value"]
        p3_gate.update(label="[M]", speedup_wall=x, passed=bool(x is not None and x >= P3_GATE_X))
    else:
        p3_gate.update(label="[U]", speedup_wall=None, passed=None)
    receipt = {"schema": SCHEMA, "kind": "p1_speed_audit", "lane": LANE, "created": utc_now(),
               "provenance": prov, "oracle_exe_sha256": PINNED_ORACLE_SHA256,
               "binaries": gpu.get("binaries"), "gpu_before": gpu.get("gpu_before"), "gpu_after": gpu.get("gpu_after"),
               "host_serial": serial.get("host"), "host_gpu": gpu.get("host"),
               "timing_cpu_serial": serial.get("oracle", {}).get("timing_cpu"),
               "kernel_changes": "none (measurement-only lane; src/** untouched)",
               "cases": rows, "differential_per_iteration": diffs, "p3": p3_gate,
               "phase_sha256": {"serial": E.sha256_file(args.serial), "gpu": E.sha256_file(args.gpu)},
               "errors": errs, "ok": not errs}
    E.unlink_stale(args.out)
    E.atomic_dump_json(receipt, args.out)
    print(f"[p1-bench] assemble: {'PASS' if not errs else 'FAIL'} ({len(rows)} cases, {len(errs)} errors) -> {args.out}")
    for e in errs[:20]:
        print(f"  - {e}")
    return 0 if not errs else 1


# ================================================================================================== selftest
def run_selftest():
    n = 0

    def probe(name, fn, want_raise):
        nonlocal n
        try:
            fn()
            raised = False
        except BenchError:
            raised = True
        if raised != want_raise:
            raise AssertionError(f"selftest {name}: want {'raise' if want_raise else 'ok'}")
        n += 1

    cases = build_cases()
    ids = [c["id"] for c in cases]
    assert ids == ["s2_obs_trans_refl_bsbt", "s2_obs_trans_refl_bsbt_100x100_n3", "s2_obs_trans_refl_bsbt_100x100_n10",
                   "s2_obs_diffr_harbor", "s2_obs_diffr_harbor_100x100_n3", "s2_obs_diffr_harbor_100x100_n10",
                   "xnl51_precor_5x3_n4", "xnl51_precor_21x21_n2", "xnl51_precor_21x21_n6", "p3_dia_1000x1000_n2"], ids
    by = {c["id"]: c for c in cases}
    assert deck_grid(by["s2_obs_trans_refl_bsbt"]["deck"]) == (49 * 37, 36, 25)
    assert deck_grid(by["s2_obs_diffr_harbor_100x100_n10"]["deck"]) == (10000, 36, 25)
    assert deck_grid(by["xnl51_precor_21x21_n6"]["deck"]) == (441, 36, 31)
    assert deck_grid(by["p3_dia_1000x1000_n2"]["deck"]) == (10 ** 6, 36, 32)
    for cid in ("s2_obs_trans_refl_bsbt_100x100_n10", "xnl51_precor_21x21_n6", "p3_dia_1000x1000_n2"):
        d = by[cid]["deck"]
        assert d.count("NUM STOPC") == 1 and f"101. STAT {by[cid]['forced']}" in d, cid
    assert all("REDQUAD" not in by[k]["deck"] for k in ids if k.startswith("xnl51"))
    assert "QUAD 51" in by["xnl51_precor_21x21_n2"]["deck"] and "GEN3 WESTH" in by["xnl51_precor_21x21_n2"]["deck"]
    assert "OBSTACLE" in by["s2_obs_diffr_harbor_100x100_n3"]["deck"] and "DIFFRAC" in by["s2_obs_diffr_harbor"]["deck"]
    assert "HOTFILE" not in by["p3_dia_1000x1000_n2"]["deck"]
    n += 12
    probe("edit.missing_line", lambda: replace_line("A\nB", "C", "D"), True)
    probe("edit.dup_line", lambda: replace_line("C 1\nC 2", "C", "D"), True)
    probe("edit.noop", lambda: replace_once("abc", "b", "b"), True)
    probe("grid.none", lambda: deck_grid("CGRID CURV 3 4"), True)
    for k in (100, 200, 300):
        assert deck_grid(p3_ramp_cases()[(k // 100) - 1]["deck"])[0] == k * k
    est = p3_rss_estimate({"p3_ramp_100": {"rc": 0, "maxrss_kib": 1000 + 10 * 10 ** 4 // 1024},
                           "p3_ramp_200": {"rc": 0, "maxrss_kib": 1000 + 10 * 4 * 10 ** 4 // 1024},
                           "p3_ramp_300": {"rc": 0, "maxrss_kib": 1000 + 10 * 9 * 10 ** 4 // 1024}})
    assert abs(est["predicted_bytes"] - (1024000 + 10 * 10 ** 6)) < 0.01 * 10 ** 7, est
    assert p3_rss_estimate({"p3_ramp_100": {"rc": 0, "maxrss_kib": 5}}) is None
    assert p3_rss_estimate({"p3_ramp_100": {"rc": 0, "maxrss_kib": True}, "p3_ramp_200": {"rc": 0, "maxrss_kib": 9}}) \
        is None
    n += 3

    head = "0123456789abcdef0123456789abcdef01234567"
    outs = {"a.mat": "11" * 32, "swg_final.hot": "22" * 32}

    def grun(**kw):
        r = {"rc": 0, "wall_s": 1.0, "cpu_s": 0.9, "maxrss_kib": 100, "outputs": dict(outs),
             "print_body_sha256": "33" * 32, "errfile": False, "norm_end": True, "print_iterations": 4,
             "libswg": head[:12], "vram_peak_mib": 500, "vram_samples": 3,
             "dispatch": {"backend": "cuda", "advance_status": 0, "gpu_admitted": True, "admission": "gpu-validated",
                          "binary": "release", "fp_profile": "strict", "reason": "ok", "error": None},
             "timing": {"slice": "m1pos", "iterations": 4, "solve_s": 0.5, "iteration_s": [0.05, 0.1, 0.1, 0.1],
                        "setup_s": 0.1, "arena_bytes": 1, "executor": "levels", "mapping": "cta"}}
        r.update(kw)
        return r

    def docs(gmut=None, smut=None, pins=None, top=None):
        g = {"provenance": {"git_head": head, "git_dirty": False},
             "cases": {"c": {"group": "XNL", "forced": 4, "pins": pins, "grid": {"points": 100, "mdc": 36, "msc": 31},
                             "runs": [grun(), grun()]}}}
        s = {"provenance": {"git_head": head, "git_dirty": False}, "oracle": {"exe_sha256": PINNED_ORACLE_SHA256},
             "cases": {"c": {"group": "XNL", "forced": 4, "pins": pins, "grid": {"points": 100, "mdc": 36, "msc": 31},
                             "runs": [dict(grun(wall_s=40.0, cpu_s=39.0))]}}}
        if gmut:
            gmut(g)
        if smut:
            smut(s)
        if top:
            top(g, s)
        return s, g

    def jprobe(name, want_err, **kw):
        nonlocal n
        s, g = docs(**kw)
        rows, errs = judge(s, g, head)
        if bool(errs) != want_err:
            raise AssertionError(f"selftest judge.{name}: want {'errors' if want_err else 'clean'}, got {errs}")
        n += 1
        return rows

    rows = jprobe("good", False)
    assert rows["c"]["speedup_wall"]["value"] == 40.0 and rows["c"]["diff_files"] == 0
    assert rows["c"]["gpu"]["iteration_s_after_precor_mean"] == 0.1
    jprobe("good_pins", False, pins=dict(outs))
    jprobe("pin_mismatch", True, pins=dict(outs, **{"a.mat": "44" * 32}))
    jprobe("pin_missing_output", True, pins=dict(outs, **{"b.tab": "55" * 32}))

    def gset(path, val, run=0):
        def f(g):
            r = g["cases"]["c"]["runs"][run]
            for k in path[:-1]:
                r = r[k]
            r[path[-1]] = val
        return f

    for name, path, val in (("backend_fortran", ("dispatch", "backend"), "fortran"),
                            ("refused", ("dispatch", "advance_status"), -4),
                            ("fallback_status", ("dispatch", "advance_status"), 1),
                            ("not_admitted", ("dispatch", "gpu_admitted"), False),
                            ("admitted_int", ("dispatch", "gpu_admitted"), 1),
                            ("val_binary", ("dispatch", "binary"), "validation"),
                            ("impl_admission", ("dispatch", "admission"), "gpu-implemented"),
                            ("prod", ("dispatch", "fp_profile"), "prod"),
                            ("rc", ("rc",), 1),
                            ("libswg_stale", ("libswg",), "fedcba987654"),
                            ("iter_mismatch", ("timing", "iterations"), 5),
                            ("gpu_output_diff", ("outputs",), dict(outs, **{"a.mat": "66" * 32})),
                            ("gpu_print_diff", ("print_body_sha256",), "77" * 32)):
        jprobe(name, True, gmut=gset(path, val))
        jprobe(name + "_trial2", True, gmut=gset(path, val, run=1))
    jprobe("errfile_diff", True, gmut=lambda g: [r.update(errfile=True) for r in g["cases"]["c"]["runs"]])
    jprobe("serial_rc", True, smut=lambda s: s["cases"]["c"]["runs"][0].update(rc=2))
    jprobe("serial_oracle", True, smut=lambda s: s["oracle"].update(exe_sha256="00" * 32))
    jprobe("serial_dirty", True, smut=lambda s: s["provenance"].update(git_dirty=True))
    jprobe("serial_dirty_none", True, smut=lambda s: s["provenance"].update(git_dirty=None))
    jprobe("gpu_head", True, gmut=lambda g: g["provenance"].update(git_head="f" * 40))
    jprobe("forced_mismatch", True, top=lambda g, s: [r.update(print_iterations=3, timing=dict(r["timing"], iterations=3))
                                                      for r in g["cases"]["c"]["runs"]])
    rows = jprobe("no_serial_twin_is_U", False, smut=lambda s: s["cases"].clear())
    assert rows["c"]["speedup_wall"]["label"] == "[U]"
    # differential per-iteration time
    r2 = {"forced": 2, "grid": {"points": 100}, "serial": {"wall_s": 10.0}, "gpu": {"wall_s_median": 1.0,
                                                                                     "solve_s_median": 0.5}}
    r6 = {"forced": 6, "grid": {"points": 100}, "serial": {"wall_s": 30.0}, "gpu": {"wall_s_median": 1.4,
                                                                                     "solve_s_median": 0.9}}
    d = differential({"a": r2, "b": r6}, "a", "b")
    assert d["serial_s_per_iter"] == 5.0 and d["gpu_solve_s_per_iter"] == 0.1 and d["speedup_per_iter"] == 50.0, d
    assert differential({"a": r2}, "a", "b") is None
    probe("differential.order", lambda: differential({"a": r6, "b": r2}, "a", "b"), True)
    # PRINT parsing
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "PRINT")
        with open(p, "w") as f:
            f.write("l1\nl2\nExecution started at X\n iteration    1; sweep 1\n iteration    2; sweep 4\n SWG: x\n")
        a = print_body_sha(p)
        assert print_iterations(p) == 2
        with open(p, "w") as f:
            f.write("l1\nl2\nExecution started at Y\n iteration    1; sweep 1\n iteration    2; sweep 4\n SWG: y\n")
        assert print_body_sha(p) == a
        with open(p, "w") as f:
            f.write("l1\nl2\nExecution started at Y\n iteration    1; sweep 1\n iteration    3; sweep 4\n")
        assert print_body_sha(p) != a and print_iterations(p) == 3
        probe("safe_remove.outside", lambda: safe_remove_dir(td, os.path.join(td, "sub")), True)
    n += 6
    print(f"[p1-bench] SELFTEST PASS ({n} probes)")
    return 0


# ================================================================================================== main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true")
    sub = ap.add_subparsers(dest="cmd")
    for name in ("serial", "gpu"):
        p = sub.add_parser(name)
        p.add_argument("--work", required=True)
        p.add_argument("--out", required=True)
        p.add_argument("--cpu", type=int, required=True, help="the one CPU the timed process is pinned to")
        p.add_argument("--timeout", type=int, default=5400)
        p.add_argument("--only", default=None, help="regex over case ids (development only)")
        p.add_argument("--p3-n", type=int, default=2)
        p.add_argument("--allow-dirty", action="store_true", help="development only; receipts refuse dirty phases")
        p.add_argument("--rss-cap-gb", type=float, default=12.0, help="P3 runs only if the RSS ramp predicts <= this")
        p.add_argument("--ram-margin-gb", type=float, default=4.0, help="... and MemAvailable - prediction >= this")
        p.add_argument("--skip-p3", action="store_true")
        if name == "serial":
            p.add_argument("--oracle", required=True)
        else:
            p.add_argument("--build-cuda", required=True)
            p.add_argument("--trials", type=int, default=3)
    p = sub.add_parser("assemble")
    p.add_argument("--serial", required=True)
    p.add_argument("--gpu", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--allow-dirty", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        return run_selftest()
    try:
        if args.cmd in ("serial", "gpu"):
            return run_phase(args, args.cmd)
        if args.cmd == "assemble":
            return cmd_assemble(args)
    except (BenchError, E.EvidenceError, OSError, subprocess.SubprocessError) as e:
        print(f"[p1-bench] ERROR: {e}", file=sys.stderr)
        return 2
    ap.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
