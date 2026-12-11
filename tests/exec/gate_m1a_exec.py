#!/usr/bin/env python3
"""Gate of lane m1a-exec — see dev-record "Pre-registered gate".

Every check is recorded with its evidence in gate.json; `pass` is the conjunction of all checks and
all mutants killed. Nothing here tunes or skips: a failed check stays failed in the JSON together with
the output that shows it. The timing series (design §4.5) are part of the run; a series taken on a
GPU that was not idle is labelled and not used for the decision.

Host settings (data directory, CPU set, GPU architecture, toolchain) come from scripts/host.sh, which
scripts/gate_m1a_exec.sh sources: nothing here names a host path, a core or an architecture.
Restartable (owner pause rule): `--resume` continues an interrupted run of the SAME commit after its
last finished section / timing series (state in <out>/gate_state.json); a fresh run starts from zero.

Round on dev-host (contract, manager order L0036/L0041/L0044): the §4.5 verdict of this gate is
PROVISIONAL — probe cost model, no promotion and no P credit; the series are indicative numbers of
the host's card. The gate additionally records, for every executor, the host launches per iteration
and the per-level ordering cost (ADR-0003: input for lane m0-roof's t_sync* and for lane m1a-perf).

Pre-registered here (before any series of this gate was seen):
  * idle GPU: lock held, five `utilization.gpu` samples 0.2 s apart all <= IDLE_UTIL_MAX before the
    series starts (the desktop compositor of this box cannot be removed; its processes are recorded).
  * cost profiles of the probe: light (the M0 probe: launch-latency regime), mixed, heavy (PROFILES).
  * selection rule (§4.5), applied per profile on Haringvliet's real schedule with setup charged over
    REUSE iterations: a candidate passes if the paired 95 % interval of its wall ratio lies at or below
    0.95 for B=1 or for B=8 and at or below 1.02 for both. A candidate replaces its reference only if
    it passes in EVERY profile; otherwise the reference stays (levels, one CTA per point, host-order bins).
    Order of decisions: EXEC (cta, dir; reference levels) -> MAPPING (on the chosen executor; reference
    cta) -> LAYOUT (on the chosen executor and mapping; reference dir).
"""
import argparse
import datetime
import hashlib
import json
import math
import os
import re
import shlex
import shutil
import subprocess
import sys

# host settings: scripts/host.sh (sourced by scripts/gate_m1a_exec.sh)
DATA = os.environ.get("SWG_DATA") or sys.exit("SWG_DATA not set: run through scripts/gate_m1a_exec.sh")
CPUS = os.environ.get("SWG_CPUS") or sys.exit("SWG_CPUS not set: run through scripts/gate_m1a_exec.sh")
ARCH_NUM = os.environ.get("SWG_CUDA_ARCH", "")
ARCH = "sm_" + ARCH_NUM
MODERN_ARCH = "120"  # ADR-0003 §3.2: every gate build compile-checks a modern architecture as well
PIN = ["nice", "-n", "19", "taskset", "-c", CPUS]
SANITIZER = shutil.which("compute-sanitizer") or "compute-sanitizer"
AUDIT_DIR = os.path.join(DATA, "m0-core", "fixtures", "m0-oracle-audit-haringvliet01")
# m0-oracle's audited conflict sets of the serial oracle, Haringvliet iteration 1 (frozen copy)
AUDIT_SHA256 = {}  # filled from tests/exec/audit_pins.json
IDLE_UTIL_MAX = 10.0
REUSE = 18  # Haringvliet's iterations: declared reuse count of setup (graph creation, transposes)
ROUNDS, STEADY = 10, 5
REPEATS = 20
PROFILES = {
    "light": "",
    "mixed": "rounds=1,heavy=6,heavy_permille=60,calm_permille=250,cluster=8,smem=2",
    "heavy": "rounds=2,heavy=12,heavy_permille=60,calm_permille=250,cluster=8,smem=2",
}
EXECUTORS = ["levels", "graph", "coop", "queue"]
CUDA_VARIANTS = (
    ["cuda:%s" % e for e in EXECUTORS]
    + ["cuda:%s:warp" % e for e in EXECUTORS]
    + ["cuda:%s:cta:freq" % e for e in EXECUTORS]
    + ["cuda:%s:warp:freq" % e for e in EXECUTORS]
    + ["cuda:levels:hybrid", "cuda:levels:hybrid:freq", "cuda:levels:hybrid:dir:hybrid_min=40", "cuda:queue:cta:dir:succ=explicit",
       "cuda:queue:warp:dir:succ=explicit"]
)
CPU_VARIANTS = ["cpu:shuffled", "cpu:topo", "cpu:serial::freq", "cpu:shuffled::freq", "cpu:topo::freq"]
BENCH_VARIANTS = (
    ["cuda:%s" % e for e in EXECUTORS]
    + ["cuda:%s:warp" % e for e in EXECUTORS]
    + ["cuda:%s:cta:freq" % e for e in EXECUTORS]
    + ["cuda:%s:warp:freq" % e for e in EXECUTORS]
    + ["cuda:levels:hybrid", "cuda:levels:hybrid:freq", "cuda:queue:cta:dir:succ=explicit"]
)
# 4-bin populated chain wall time (ADR-0003 / ADR-0004): a chain of one-task levels with the M0 probe at three task sizes
# (isolated ordering cost is reserved for ADR-0004's matched empty-PointFn benchmark in m1a-perf)
ORDER_BINS = {"4": ["--mdc", "4", "--msc", "1"], "96": ["--mdc", "12", "--msc", "8"], "1152": ["--mdc", "36", "--msc", "32"]}
ORDER_CHAIN = ["--general", "chain", "--ntasks", "3000"]
ORDER_VARIANTS = (["cuda:levels", "cuda:levels:warp", "cuda:graph", "cuda:coop"] + ["cuda:coop:cta:dir:workers=%d" % w for w in (8, 32, 128)]
                  + ["cuda:queue:cta:dir:workers=%d" % w for w in (1, 2, 8, 32, 128)] + ["cuda:queue:warp:dir:workers=1", "cuda:queue:warp:dir:workers=8"])
HARINGVLIET_SCHEDULE = {"tasks": [5033, 5110, 5125, 5048], "levels": [135, 158, 137, 157]}  # FINDINGS S9
MIXED_IDS = "5,0,9,3,3,12,7,1"   # mixed batch: different cases, one of them twice, not in id order
REORDERED_IDS = "7,2,5,0,3,6,1,4"


def sh(cmd, env=None, timeout=3600, cwd=None):
    e = dict(os.environ)
    e["LC_ALL"] = "C"
    if env:
        e.update(env)
    try:
        p = subprocess.run(cmd, env=e, cwd=cwd, timeout=timeout, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        return p.returncode, p.stdout.decode("utf-8", "replace")
    except subprocess.TimeoutExpired as x:
        return 124, (x.stdout or b"").decode("utf-8", "replace") + "\n[gate] TIMEOUT after %ss" % timeout


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load(path):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def _no_dup_pairs(pairs):
    d = {}
    for k, v in pairs:
        if k in d:
            raise ValueError("duplicate key %r" % k)
        d[k] = v
    return d


def _reject_const(s):
    raise ValueError("non-finite constant %s" % s)


def _finite_float(s):
    v = float(s)
    if v != v or v in (float("inf"), float("-inf")):
        raise ValueError("non-finite number %s" % s)
    return v


def cpu_lane_witness(run_dir, allowed=("cpu", "fortran")):
    """§6d / review #3 R3: a hosted CPU-lane run (val/host/swangpu + SWG_BACKEND=cpu) must prove from its own run record
    (swg_run.jsonl, strict JSON: no duplicate keys, no non-finite numbers) that it ran the VALIDATION binary and that
    every dispatch ran on an allowed non-CUDA backend without error. A release host ignores SWG_BACKEND (§6d) and would
    run on CUDA outside the GPU lock; that, a missing record or zero dispatches fails closed. Returns (ok, evidence)."""
    path = os.path.join(run_dir, "swg_run.jsonl")
    try:
        with open(path) as f:
            recs = [json.loads(ln, object_pairs_hook=_no_dup_pairs, parse_constant=_reject_const, parse_float=_finite_float)
                    for ln in f if ln.strip()]
    except (OSError, ValueError) as ex:
        return False, {"record": path, "error": "%s: %s" % (type(ex).__name__, ex)}
    if not all(isinstance(r, dict) for r in recs):
        return False, {"record": path, "error": "non-object record"}
    disp = [r for r in recs if r.get("type") == "dispatch"]
    ev = {"dispatches": len(disp), "backends": [r.get("backend") for r in disp], "binaries": [r.get("binary") for r in disp],
          "errors": [r.get("error") for r in disp if r.get("error") is not None], "allowed": list(allowed)}
    ok = (len(disp) >= 1 and all(r.get("binary") == "validation" and r.get("backend") in allowed and r.get("error") is None
                                 for r in disp))
    return ok, ev


def median(v):
    s = sorted(v)
    n = len(s)
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


def median_ci(v):
    """distribution-free 95 % interval of the median (order statistics; n = 10: 2nd and 9th value)"""
    s = sorted(v)
    n = len(s)
    k, cdf = 0, 0.0
    for i in range(n):
        cdf += math.comb(n, i) * 0.5 ** n
        if cdf > 0.025:
            break
        k = i + 1
    if k == 0:
        return s[0], s[-1]
    return s[k - 1], s[n - k]


class Gate:
    def __init__(self, root, out):
        self.root, self.out = root, out
        self.work = os.path.join(out, "gate_work")
        self.checks, self.mutants, self.numbers = {}, {}, {}
        self.state_path = os.path.join(out, "gate_state.json")
        self.state = {"sections": {}}
        self.cur, self.mark = None, None

    # --- restartable sections: a finished section is restored on --resume instead of run again
    def todo(self, name):
        done = self.state["sections"].get(name)
        if done is not None:
            self.checks.update(done["checks"])
            self.mutants.update(done["mutants"])
            self.numbers.update(done["numbers"])
            print("[gate] section %-50s restored from the interrupted run (%d checks, %d mutants)" % (name, len(done["checks"]), len(done["mutants"])), flush=True)
            return False
        self.cur, self.mark = name, (set(self.checks), set(self.mutants), set(self.numbers))
        return True

    def done(self):
        c0, m0, n0 = self.mark
        self.state["sections"][self.cur] = {"checks": {k: v for k, v in self.checks.items() if k not in c0}, "mutants": {k: v for k, v in self.mutants.items() if k not in m0},
                                            "numbers": {k: v for k, v in self.numbers.items() if k not in n0}}
        self.save_state()

    def save_state(self):
        tmp = self.state_path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(self.state, f, indent=1, sort_keys=True)
            f.write("\n")
        os.replace(tmp, self.state_path)

    def check(self, name, ok, evidence=None):
        self.checks[name] = {"pass": bool(ok), "evidence": evidence}
        print("[gate] %-58s %s" % (name, "PASS" if ok else "FAIL"), flush=True)
        return bool(ok)

    def mutant(self, name, killed, evidence=None):
        self.mutants[name] = {"killed": bool(killed), "evidence": evidence}
        print("[gate] mutant %-51s %s" % (name, "KILLED" if killed else "SURVIVED (gate is blind)"), flush=True)
        return bool(killed)

    def p(self, *parts):
        return os.path.join(self.root, *parts)

    def w(self, *parts):
        return os.path.join(self.work, *parts)


# Regenerable bulk of the work directory (owner rule 2026-12-05: nothing regenerable stays after its last
# use; kept: gate.json, the small proof/timing JSONs and logs). Names are fixed, inside the work directory.
BULK_FILES = ("caps_haringvliet01.0001.swgc", "trace_queue_haringvliet.tsv")
BULK_DIRS = ("hosted_haringvliet01",)


def prune(work, names):
    """delete the named regenerable items of the gate work directory; returns the bytes freed"""
    freed = 0
    if not os.path.realpath(work).startswith(os.path.realpath(DATA) + os.sep):
        return freed
    for n in names:
        path = os.path.join(work, n)
        if n in BULK_DIRS and os.path.isdir(path) and not os.path.islink(path):
            for base, _, files in os.walk(path):
                freed += sum(os.path.getsize(os.path.join(base, f)) for f in files if not os.path.islink(os.path.join(base, f)))
            shutil.rmtree(path)
        elif n in BULK_FILES and os.path.isfile(path):
            freed += os.path.getsize(path)
            os.remove(path)
    return freed


def paired(series, name, ref, charged=True):
    """paired per-round wall ratio name/ref of one bench JSON: (median, lo, hi)"""
    by = {v["variant"]: v for v in series["variants"]}
    a, b = by[name], by[ref]
    ta, tb = a["iteration_wall_s"]["samples"], b["iteration_wall_s"]["samples"]
    sa, sb = a["setup_s_samples"], b["setup_s_samples"]
    r = [((x + (u / REUSE if charged else 0.0)) / (y + (w / REUSE if charged else 0.0))) for x, y, u, w in zip(ta, tb, sa, sb)]
    lo, hi = median_ci(r)
    return median(r), lo, hi


def nvcc_variant(entry, arch, extra, out):
    """the build's own compile command of a .cu unit, retargeted: other architecture and/or other output kind"""
    args, new, skip = shlex.split(entry["command"]), [], False
    for x in args:
        if skip:
            skip = False
        elif x == "-o":
            skip = True
        elif x != "-c" and not x.startswith("--generate-code="):
            new.append(x)
    return new + ["--generate-code=arch=compute_%s,code=[sm_%s]" % (arch, arch)] + extra + ["-o", out]


def check_queue_ptx_text(text, arch_num):
    """Per-specialization PTX atomic/fence placement audit for queue_kernel (critic r2 MEDIUM).
    Parses each emitted queue_kernel .entry (BlockLane, WarpLane) individually and verifies:
      sm_70+  : ordered device-scope instructions (acq_rel/relaxed RMW, acquire/relaxed ld, release/relaxed st), 0 membar.gl / legacy volatile
      < sm_70 : disjoint basic-block sequences in EACH specialization:
                  fenced_rmw    = membar.gl -> atom.add.gpu -> membar.gl
                  release_store = membar.gl -> st.volatile
                  acquire_load  = ld.volatile -> membar.gl
                with no intervening memory/atomic/barrier instruction and 0 ordered instructions."""
    parts = re.split(r"(?=(?:\.visible\s+)?\.(?:entry|func)\s+)", text)
    specs = {}
    for p in parts:
        m = re.match(r"(?:\.visible\s+)?\.entry\s+(\S+)\s*\(", p)
        if not m or "queue_kernel" not in m.group(1):
            continue
        sym = m.group(1)
        lane = "BlockLane" if "BlockLane" in sym else ("WarpLane" if "WarpLane" in sym else sym)
        layout = "FreqFast" if "FreqFast" in sym else ("DirFast" if "DirFast" in sym else "")
        key = "%s:%s" % (lane, layout) if layout else lane
        counts = {
            "ordered_rmw_acq_rel": 0, "ordered_rmw_relaxed": 0,
            "ld_acquire": 0, "ld_relaxed": 0, "st_release": 0, "st_relaxed": 0,
            "legacy_rmw": 0, "membar_gl": 0, "ld_volatile": 0, "st_volatile": 0,
            "fenced_rmw": 0, "release_store": 0, "acquire_load": 0,
        }
        blocks, cur = [], []
        for raw in p.splitlines():
            s = re.sub(r"//.*", "", raw).strip()
            if not s:
                continue
            if s.endswith(":") or re.search(r"\b(?:bra|ret|exit|call|bar\.sync|bar\.warp\.sync)\b", s):
                if cur:
                    blocks.append(cur)
                    cur = []
                continue
            if re.search(r"\bmembar\.gl\b", s):
                counts["membar_gl"] += 1
                cur.append("MEMBAR_GL")
            elif re.search(r"\batom\.add\.acq_rel\.gpu\b", s):
                counts["ordered_rmw_acq_rel"] += 1
                cur.append("ORDERED")
            elif re.search(r"\batom\.add\.relaxed\.gpu\b", s):
                counts["ordered_rmw_relaxed"] += 1
                cur.append("ORDERED")
            elif re.search(r"\bld\.acquire\.gpu\b", s):
                counts["ld_acquire"] += 1
                cur.append("ORDERED")
            elif re.search(r"\bld\.relaxed\.gpu\b", s):
                counts["ld_relaxed"] += 1
                cur.append("ORDERED")
            elif re.search(r"\bst\.release\.gpu\b", s):
                counts["st_release"] += 1
                cur.append("ORDERED")
            elif re.search(r"\bst\.relaxed\.gpu\b", s):
                counts["st_relaxed"] += 1
                cur.append("ORDERED")
            elif re.search(r"\batom\.add\.gpu\b", s):
                counts["legacy_rmw"] += 1
                cur.append("LEGACY_RMW")
            elif re.search(r"\bld\.volatile\b", s):
                counts["ld_volatile"] += 1
                cur.append("LD_VOL")
            elif re.search(r"\bst\.volatile\b", s):
                counts["st_volatile"] += 1
                cur.append("ST_VOL")
            elif re.search(r"\b(?:ld\.|st\.|atom\.|red\.|membar\.|fence\.)", s):
                cur.append("OTHER_MEM")
        if cur:
            blocks.append(cur)
        for blk in blocks:
            used = [False] * len(blk)
            for i in range(len(blk) - 2):
                if not used[i] and not used[i + 1] and not used[i + 2] and blk[i] == "MEMBAR_GL" and blk[i + 1] == "LEGACY_RMW" and blk[i + 2] == "MEMBAR_GL":
                    counts["fenced_rmw"] += 1
                    used[i] = used[i + 1] = used[i + 2] = True
            for i in range(len(blk) - 1):
                if not used[i] and not used[i + 1] and blk[i] == "MEMBAR_GL" and blk[i + 1] == "ST_VOL":
                    counts["release_store"] += 1
                    used[i] = used[i + 1] = True
            for i in range(len(blk) - 1):
                if not used[i] and not used[i + 1] and blk[i] == "LD_VOL" and blk[i + 1] == "MEMBAR_GL":
                    counts["acquire_load"] += 1
                    used[i] = used[i + 1] = True
        ordered_sum = (counts["ordered_rmw_acq_rel"] + counts["ordered_rmw_relaxed"] + counts["ld_acquire"] +
                       counts["ld_relaxed"] + counts["st_release"] + counts["st_relaxed"])
        legacy_sum = counts["legacy_rmw"] + counts["membar_gl"] + counts["ld_volatile"] + counts["st_volatile"]
        if int(arch_num) >= 70:
            ok = (counts["ordered_rmw_acq_rel"] >= 1 and counts["ordered_rmw_relaxed"] >= 1 and counts["ld_acquire"] >= 1 and
                  counts["ld_relaxed"] >= 1 and counts["st_release"] >= 1 and counts["st_relaxed"] >= 1 and legacy_sum == 0)
        else:
            ok = counts["fenced_rmw"] >= 1 and counts["release_store"] >= 1 and counts["acquire_load"] >= 1 and ordered_sum == 0
        counts["pass"] = ok
        specs[key] = counts
    has_block = any(k.startswith("BlockLane") for k in specs)
    has_warp = any(k.startswith("WarpLane") for k in specs)
    overall = has_block and has_warp and all(v["pass"] for v in specs.values())
    return {"pass": overall, "specializations": specs}


def mutate_ptx_specialization(text, spec_key, pattern, repl, occ=0):
    """Mutate a single occurrence inside ONE queue_kernel specialization (BlockLane or WarpLane)."""
    parts = re.split(r"(?=(?:\.visible\s+)?\.(?:entry|func)\s+)", text)
    mutated = False
    for idx, p in enumerate(parts):
        m = re.match(r"(?:\.visible\s+)?\.entry\s+(\S+)\s*\(", p)
        if not m or "queue_kernel" not in m.group(1) or spec_key not in m.group(1):
            continue
        hits = list(re.finditer(pattern, p))
        if occ < len(hits):
            s0, s1 = hits[occ].span()
            parts[idx] = p[:s0] + repl + p[s1:]
            mutated = True
        break
    return "".join(parts) if mutated else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", default=os.path.join(DATA, "m1a-exec"))
    ap.add_argument("--resume", action="store_true", help="continue an interrupted run of the same commit after its last finished section (owner pause rule)")
    ap.add_argument("--no-clean", action="store_true", help="incremental builds (development only; recorded)")
    ap.add_argument("--skip-timing", action="store_true", help="development only: the gate then FAILS on the timing checks")
    ap.add_argument("--keep-work", action="store_true", help="debugging only: keep the capsule, the hosted run and the trace dump (default: deleted after use)")
    a = ap.parse_args()
    root = os.path.realpath(a.root)
    g = Gate(root, os.path.realpath(a.out))
    if not g.work.startswith(os.path.realpath(DATA) + os.sep):
        sys.exit("gate work directory must be under " + DATA)
    if not re.fullmatch(r"sm_\d+", ARCH):
        sys.exit("SWG_CUDA_ARCH not set: run through scripts/gate_m1a_exec.sh")
    _, commit = sh(["git", "-C", root, "rev-parse", "HEAD"])
    _, dirty = sh(["git", "-C", root, "status", "--porcelain", "--untracked-files=no"])
    commit, dirty = commit.strip(), bool(dirty.strip())
    prev = load(g.state_path) if a.resume else None
    resumed = bool(prev and prev.get("commit") == commit and prev.get("dirty_tree") == dirty and prev.get("arch") == ARCH and os.path.isdir(g.work))
    if resumed:
        g.state = prev
        g.state["resumes"] = g.state.get("resumes", 0) + 1
        print("[gate] resuming the run of %s started %s (%d sections done)" % (commit[:12], g.state["started_utc"], len(g.state["sections"])), flush=True)
    else:
        if a.resume:
            print("[gate] --resume: no interrupted run of this commit and architecture found; starting from zero", flush=True)
        shutil.rmtree(g.work, ignore_errors=True)
        os.makedirs(g.work)
        g.state = {"commit": commit, "dirty_tree": dirty, "arch": ARCH, "clean_builds": not a.no_clean, "resumes": 0, "sections": {}, "series": {},
                   "started_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
    os.makedirs(os.path.join(g.out, "timing"), exist_ok=True)
    g.save_state()
    started, clean_builds = g.state["started_utc"], g.state["clean_builds"]
    gpu_run = g.p("scripts", "gpu_run.sh")
    AUDIT_SHA256.update(load(g.p("tests", "exec", "audit_pins.json")) or {})

    freed = [0]

    def finish():
        if not a.keep_work:  # also on an early exit: nothing regenerable stays behind
            freed[0] += prune(g.work, BULK_FILES + BULK_DIRS)
        g.numbers["work_bulk_deleted_bytes"] = freed[0]
        ok = all(c["pass"] for c in g.checks.values()) and all(m["killed"] for m in g.mutants.values()) and len(g.checks) > 0
        doc = {"gate": "m1a-exec", "commit": commit, "dirty_tree": dirty, "started_utc": started, "clean_builds": clean_builds,
               "host": {"arch": ARCH, "cpus": CPUS, "data": DATA}, "resumed_runs": g.state.get("resumes", 0),
               "finished_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "pass": ok,
               "checks_passed": sum(c["pass"] for c in g.checks.values()), "checks_total": len(g.checks),
               "mutants_killed": sum(m["killed"] for m in g.mutants.values()), "mutants_total": len(g.mutants),
               "numbers": g.numbers, "checks": g.checks, "mutants": g.mutants}
        with open(os.path.join(g.out, "gate.json"), "w") as f:
            json.dump(doc, f, indent=1, sort_keys=True)
            f.write("\n")
        print("[gate] m1a-exec %s: %d/%d checks, %d/%d mutants -> %s" % ("PASS" if ok else "FAIL", doc["checks_passed"], doc["checks_total"],
                                                                         doc["mutants_killed"], doc["mutants_total"], os.path.join(g.out, "gate.json")), flush=True)
        return 0 if ok else 1

    # ------------------------------------------------------------------ 1. builds
    presets = ("cpu", "cpu-asan", "cuda", "debug")
    xcpu, xcuda, xdbg, xasan = (g.p("build", p, "tests", "exec", "swg-exec") for p in presets[:1] + presets[2:] + presets[1:2])
    if g.todo("builds"):
        builds = {}
        for preset in presets:
            rc, o = sh([g.p("scripts", "build.sh"), preset] + ([] if a.no_clean else ["--clean"]))
            if rc == 0:
                builds[preset] = load(g.p("build", preset, "build_time.json")) or {}
            g.check("build.preset_" + preset, rc == 0, builds.get(preset) if rc == 0 else o[-3000:])
        if len(builds) != 4:
            return finish()
        cc = load(g.p("build", "cuda", "compile_commands.json")) or []
        cu_entries = [e for e in cc if e["file"].endswith(".cu")]
        cu = [e["command"] for e in cu_entries]
        g.check("build.cuda_strict_native", len(cu) >= 1 and all("--fmad=false" in c and "all-warnings" in c and ARCH in c and "fast-math" not in c for c in cu),
                {"cuda_units": len(cu), "arch": ARCH})
        # ADR-0003 §3.2: the device code also compiles, strict and warning-free, to native code of a modern
        # architecture (compile check only; it runs on the host's card alone)
        res, ok = {}, len(cu_entries) >= 1
        for e in cu_entries:
            obj = g.w(os.path.basename(e["file"]) + ".sm_%s.o" % MODERN_ARCH)
            rc, o = sh(nvcc_variant(e, MODERN_ARCH, ["-c"], obj), cwd=e["directory"], timeout=1200)
            good = rc == 0 and os.path.exists(obj) and os.path.getsize(obj) > 0
            res[os.path.basename(e["file"])] = {"object_bytes": os.path.getsize(obj)} if good else o[-1500:]
            ok = ok and good
            if os.path.exists(obj):
                os.remove(obj)
        g.check("build.cuda_compiles_for_modern_arch_sm_" + MODERN_ARCH, ok, res)
        # the queue's ordered atomics: ONE source, lowered per architecture by the compiler (ADR-0001 §8),
        # pinned PER queue_kernel specialization (BlockLane + WarpLane) with sequence checks (critic r2 MEDIUM)
        census, ok, ptx_texts = {}, len(cu_entries) >= 1, {}
        for arch in (ARCH_NUM, MODERN_ARCH):
            merged_specs, arch_ok = {}, True
            ptx_joined = []
            for e in cu_entries:
                ptx = g.w(os.path.basename(e["file"]) + ".sm_%s.ptx" % arch)
                rc, o = sh(nvcc_variant(e, arch, ["-ptx"], ptx), cwd=e["directory"], timeout=1200)
                txt = open(ptx).read() if rc == 0 and os.path.exists(ptx) else None
                if os.path.exists(ptx):
                    os.remove(ptx)
                if txt is None:
                    arch_ok = False
                    census["sm_" + arch] = o[-1200:]
                    break
                ptx_joined.append(txt)
                res_ptx = check_queue_ptx_text(txt, arch)
                merged_specs.update(res_ptx["specializations"])
            else:
                ptx_texts[arch] = "\n".join(ptx_joined)
                arch_ok = "BlockLane" in merged_specs and "WarpLane" in merged_specs and all(v["pass"] for v in merged_specs.values())
                census["sm_" + arch] = {"pass": arch_ok, "specializations": merged_specs}
            ok = ok and arch_ok
        g.check("queue.atomics_lowering_per_architecture", ok, census)
        # Negative / mutant check: removing any ONE Pascal membar.gl or weakening any ONE sm_120 ordered
        # instruction in a SINGLE specialization must be caught by check_queue_ptx_text.
        mut_ok, mut_cases, mut_caught = ok, 0, 0
        if ok:
            if int(ARCH_NUM) < 70 and ARCH_NUM in ptx_texts:
                for sk in ("BlockLane", "WarpLane"):
                    n_mb = census["sm_" + ARCH_NUM]["specializations"][sk]["membar_gl"]
                    for occ in range(n_mb):
                        mut_cases += 1
                        mp = mutate_ptx_specialization(ptx_texts[ARCH_NUM], sk, r"\bmembar\.gl;", "// dropped fence", occ)
                        caught = mp is not None and not check_queue_ptx_text(mp, ARCH_NUM)["pass"]
                        mut_caught += int(caught)
                        mut_ok = mut_ok and caught
            if MODERN_ARCH in ptx_texts:
                for sk in ("BlockLane", "WarpLane"):
                    for pat, rep in ((r"\bld\.acquire\.gpu\b", "ld.relaxed.gpu"), (r"\bst\.release\.gpu\b", "st.relaxed.gpu"),
                                     (r"\batom\.add\.acq_rel\.gpu\b", "atom.add.relaxed.gpu")):
                        mut_cases += 1
                        mp = mutate_ptx_specialization(ptx_texts[MODERN_ARCH], sk, pat, rep, 0)
                        caught = mp is not None and not check_queue_ptx_text(mp, MODERN_ARCH)["pass"]
                        mut_caught += int(caught)
                        mut_ok = mut_ok and caught
        g.mutant("queue.ptx_per_specialization_fence_check", mut_ok and mut_cases >= 6, {"caught": mut_caught, "total": mut_cases})
        g.done()
    elif not all(os.path.exists(x) for x in (xcpu, xcuda, xdbg, xasan)):
        sys.exit("[gate] --resume: the builds of the interrupted run are gone; start the gate from zero")

    # ------------------------------------------------------------------ 2. queue proofs on the host
    if g.todo("proofs"):
        rc, o = sh(PIN + [g.p("build", "cpu", "tests", "exec", "test_queue_model"), "--json", g.w("queue_model.json")], timeout=3600)
        qm = load(g.w("queue_model.json")) or {}
        g.numbers["queue_model"] = {k: qm.get(k) for k in ("configurations", "states", "transitions", "final_states", "all_dags_le4", "all_dags_5", "shapes")}
        g.check("proof.model_checker_all_invariants", rc == 0 and qm.get("failures") == 0 and qm.get("configurations", 0) >= 1000 and qm.get("states", 0) > 10 ** 7,
                g.numbers["queue_model"] if qm else o[-2000:])
        for name in ("early_publish", "unpublished_read", "empty_exit", "drop_join"):
            got = (qm.get("mutants") or {}).get(name, "")
            g.mutant("model." + name, rc == 0 and got.startswith("I"), {"violated_invariant": got})
        env_ct = {"SWG_BACKEND": "cpu"}
        rc, o = sh(PIN + ["ctest", "--test-dir", g.p("build", "cpu"), "-R", "^exec_", "--output-on-failure"], env=env_ct, timeout=5400)
        g.check("proof.host_tests_dag_threads_tsan_negative_control", rc == 0 and "100% tests passed" in o and "exec_queue_threads_weak_orders_race" in o, o[-1500:])
        rc, o = sh(PIN + ["ctest", "--test-dir", g.p("build", "cpu-asan"), "-R", "^exec_dag$", "--output-on-failure"], env=env_ct, timeout=5400)
        g.check("proof.dag_tests_asan_ubsan", rc == 0 and "100% tests passed" in o, o[-800:])
        adr = g.p("docs", "adr", "ADR-0001-ready-queue.md")
        text = open(adr).read() if os.path.exists(adr) else ""
        need = ["P1", "P2", "P3", "P4", "P5", "reservation", "exactly once", "epoch reset", "termination", "acq_rel", "release", "acquire"]
        g.check("proof.adr_0001_present", all(n.lower() in text.lower() for n in need), {"path": "docs/adr/ADR-0001-ready-queue.md", "bytes": len(text)})
        g.done()

    # ------------------------------------------------------------------ 3. the real schedule: Haringvliet capsule from the hosted run
    hosted = g.w("hosted_haringvliet01")
    har = g.w("caps_haringvliet01.0001.swgc")

    def make_capsule():
        # §6d (review #3 R3): the release host/swangpu ignores SWG_BACKEND and would solve on CUDA outside the GPU lock;
        # the validation host honours SWG_BACKEND=cpu. The run record must witness a non-CUDA validation-binary run
        # (checked before the hosted directory is pruned); a failed witness fails the capsule step.
        rc, o = sh(PIN + [g.p("tests", "core", "run_case.sh"), g.p("build", "cuda", "val", "host", "swangpu"), "haringvliet01", hosted],
                   env={"SWG_CAPSULE": g.w("caps_haringvliet01"), "SWG_BACKEND": "cpu", "SWG_RUN_RECORD": "swg_run.jsonl"}, timeout=3600)
        lane_ok, lane_ev = cpu_lane_witness(hosted)
        g.numbers["haringvliet_capsule_cpu_lane"] = lane_ev
        if rc == 0 and not lane_ok:
            rc, o = 1, "cpu-lane witness failed: %s\n%s" % (json.dumps(lane_ev), o)
        if not a.keep_work:
            freed[0] += prune(g.work, BULK_DIRS)  # the hosted run directory: only its capsule is used from here on
        return rc, o

    general = {"random": ["--general", "random", "--ntasks", "6000", "--npoint", "3000", "--window", "60"],
               "mesh": ["--general", "mesh", "--nx", "72", "--ny", "72"]}
    small = {"random": ["--general", "random", "--ntasks", "500", "--npoint", "260", "--window", "30", "--mdc", "12", "--msc", "8"],
             "mesh": ["--general", "mesh", "--nx", "16", "--ny", "16", "--mdc", "12", "--msc", "8"],
             "fan": ["--general", "fan", "--ntasks", "420", "--window", "20", "--mdc", "12", "--msc", "8"],
             "chain": ["--general", "chain", "--ntasks", "200", "--mdc", "12", "--msc", "8"]}
    if g.todo("problems"):
        rc, o = make_capsule()
        if not g.check("problem.haringvliet_capsule", rc == 0 and os.path.exists(har), o[-1500:] if rc else {"capsule": har, "bytes": os.path.getsize(har)}):
            return finish()
        rc, o = sh(PIN + [xcpu, "info", "--capsule", har, "--json", g.w("info_haringvliet.json")])
        info = load(g.w("info_haringvliet.json")) or {"sweeps": []}
        sw = info["sweeps"]
        g.numbers["haringvliet_dag"] = [{k: s[k] for k in ("tasks", "levels", "max_width", "dag_edges", "dag_roots", "dag_critical_path", "dag_max_indeg", "dag_max_outdeg",
                                                             "dag_fixed_form", "raw", "war", "waw", "dry_tasks", "boundary_tasks")} for s in sw]
        g.check("problem.haringvliet_real_schedule_dry_points_four_sweeps",
                rc == 0 and [s["tasks"] for s in sw] == HARINGVLIET_SCHEDULE["tasks"] and [s["levels"] for s in sw] == HARINGVLIET_SCHEDULE["levels"] and
                all(s["schedule_proven"] and s["dag_proven"] and s["dry_tasks"] > 0 for s in sw), g.numbers["haringvliet_dag"])
        for name, spec in general.items():
            rc, o = sh(PIN + [xcpu, "info"] + spec + ["--json", g.w("info_%s.json" % name)])
            gi = load(g.w("info_%s.json" % name)) or {"sweeps": []}
            g.numbers["general_%s_dag" % name] = [{k: s[k] for k in ("tasks", "levels", "max_width", "dag_edges", "dag_roots", "dag_critical_path", "dag_max_indeg",
                                                                      "dag_max_outdeg", "dag_fixed_form", "raw", "war", "waw")} for s in gi["sweeps"]]
            g.check("problem.general_%s_irregular_dag_proven" % name,
                    rc == 0 and len(gi["sweeps"]) == 4 and all(s["schedule_proven"] and s["dag_proven"] and not s["dag_fixed_form"] and s["war"] > 0 for s in gi["sweeps"]),
                    g.numbers["general_%s_dag" % name])
        g.done()
    elif not os.path.exists(har):  # resumed after the capsule was pruned: the same hosted run writes it again
        rc, o = make_capsule()
        if rc != 0 or not os.path.exists(har):
            g.check("problem.haringvliet_capsule", False, "resume: the capsule could not be written again: " + o[-1500:])
            return finish()
    problems = {"haringvliet": ["--capsule", har], "random": general["random"], "mesh": general["mesh"]}

    # ------------------------------------------------------------------ 4. correctness matrix: every variant == cpu serial bytes
    def matrix(tag, exe, spec, variants, extra, gpu, repeats=REPEATS, timeout=3600, cmd="matrix"):
        js = g.w(tag + ".json")
        c = [exe, cmd] + spec + ["--variants", ",".join(variants), "--repeats", str(repeats), "--json", js] + extra
        if gpu:
            rc, o = sh([gpu_run, "--label", "m1a-exec", "--timeout", str(timeout), "--wait", "7200", "--"] + PIN + c, timeout=timeout + 7300)
        else:
            rc, o = sh(PIN + c, env={"SWG_BACKEND": "cpu"}, timeout=timeout)
        return rc, o, load(js)

    def matrix_ok(j, variants, repeats, trace):
        if not j or j.get("all_pass") is not True or j["reference"]["nonfinite"] != 0:
            return False
        by = {v["variant"]: v for v in j["variants"]}
        return all(n in by and by[n]["pass"] and by[n]["bytes_equal"] == repeats and by[n]["counters_equal"] == repeats and by[n]["failed"] == 0 and
                   by[n]["zero_alloc_after_create"] == repeats and by[n]["trace_mismatches"] == 0 and (not trace or by[n]["trace_reads"] > 0) for n in variants)

    def brief(j):
        if not j:
            return None
        return {"reference_crc": j["reference"]["state_crc"], "counters": j["reference"]["counters"],
                "variants": {v["variant"]: [v["bytes_equal"], v["repeats"], v["trace_reads"], v["trace_mismatches"]] for v in j["variants"]}}

    cost = ["--cost", PROFILES["heavy"]]
    for pname, spec in problems.items():
        for B in (1, 8):
            if not g.todo("bytes.%s.B%d" % (pname, B)):
                continue
            base = spec + ["--batch", str(B), "--iterations", "2"]
            tag = "matrix_%s_B%d" % (pname, B)
            rc, o, j = matrix(tag + "_cuda", xcuda, base, CUDA_VARIANTS, cost, True)
            g.check("bytes.%s.B%d.cuda_variants_x%d" % (pname, B, REPEATS), rc == 0 and matrix_ok(j, CUDA_VARIANTS, REPEATS, False), brief(j) or o[-2000:])
            rc, o, j2 = matrix(tag + "_cpu", xcpu, base, CPU_VARIANTS, cost, False, timeout=7200)
            g.check("bytes.%s.B%d.cpu_variants_x%d" % (pname, B, REPEATS), rc == 0 and matrix_ok(j2, CPU_VARIANTS, REPEATS, False), brief(j2) or o[-2000:])
            if j and j2:
                g.check("bytes.%s.B%d.same_reference_in_both_builds" % (pname, B), j["reference"]["state_crc"] == j2["reference"]["state_crc"],
                        [j["reference"]["state_crc"], j2["reference"]["state_crc"]])
            g.done()
    g.numbers["variants"] = {"cuda": len(CUDA_VARIANTS), "cpu": len(CPU_VARIANTS), "repeats": REPEATS}
    if g.todo("bytes.m0probe_and_traces"):
        # the M0 probe (no cost model) through every executor: the bytes of the M0 gate stay what they were
        rc, o, j = matrix("matrix_haringvliet_m0probe", xcuda, ["--capsule", har, "--batch", "8", "--iterations", "3"], CUDA_VARIANTS, [], True, repeats=3)
        g.check("bytes.haringvliet.m0_probe_B8_all_variants", rc == 0 and matrix_ok(j, CUDA_VARIANTS, 3, False), brief(j) or o[-2000:])
        # read-producer traces of every variant == serial audit (start and end of every task)
        for pname, spec in problems.items():
            rc, o, j = matrix("trace_%s" % pname, xcuda, spec + ["--batch", "2", "--iterations", "1", "--trace"], CUDA_VARIANTS + ["cpu:shuffled", "cpu:topo"], cost, True, repeats=3)
            reads = sum(v["trace_reads"] for v in j["variants"]) if j else 0
            g.check("trace.%s.read_producers_equal_serial_audit" % pname, rc == 0 and matrix_ok(j, CUDA_VARIANTS + ["cpu:shuffled", "cpu:topo"], 3, True),
                    {"reads_compared": reads, "mismatches": sum(v["trace_mismatches"] for v in j["variants"])} if j else o[-2000:])
        g.done()
    if g.todo("batches"):
        # mixed / reordered batches, batch == singles, retirement (active set shrinks at iteration boundaries)
        for tag, ids, retire in (("mixed", MIXED_IDS, None), ("reordered", REORDERED_IDS, None), ("retire", MIXED_IDS, "1,3,2,3,1,2,3,3")):
            extra = ["--batch", "8", "--iterations", "3", "--case-ids", ids, "--singles"] + (["--retire", retire] if retire else [])
            rc, o, j = matrix("batch_" + tag, xcuda, ["--capsule", har] + extra, CUDA_VARIANTS + ["cpu:shuffled", "cpu:topo"], cost, True, repeats=3)
            ok = rc == 0 and matrix_ok(j, CUDA_VARIANTS + ["cpu:shuffled", "cpu:topo"], 3, False) and j.get("batch_equals_singles") is True
            if ok and retire:
                # one upload of the active-case list per change of the active set, nothing else after create
                by = {v["variant"]: v["backend"] for v in j["variants"] if v["variant"].startswith("cuda")}
                ok = all(b["h2d_after_create"] == 2 and b["d2h_in_solve"] == 0 for b in by.values())
            g.check("batch.haringvliet.B8_%s_equals_singles_all_variants" % tag, ok, brief(j) or o[-2000:])
        rc, o, j = matrix("batch_retire_random", xcuda, general["random"] + ["--batch", "5", "--iterations", "3", "--retire", "3,1,2,3,1", "--singles"],
                          CUDA_VARIANTS + ["cpu:topo"], cost, True, repeats=3)
        g.check("batch.general_random.B5_retire_equals_singles_all_variants", rc == 0 and matrix_ok(j, CUDA_VARIANTS + ["cpu:topo"], 3, False) and j.get("batch_equals_singles") is True,
                brief(j) or o[-2000:])
        g.done()
    if g.todo("r1_warm_debug_asan"):
        # no transfers inside the solve, one arena allocation (non-trace runs of the Haringvliet B=8 matrix)
        j = load(g.w("matrix_haringvliet_B8_cuda.json"))
        if j:
            rep = {v["variant"]: v["backend"] for v in j["variants"]}
            g.check("r1.no_transfer_no_allocation_in_solve", all(b["h2d_after_create"] == 0 and b["d2h_in_solve"] == 0 and b["arena_allocations"] == 1 and
                                                                  b["arena_late_requests"] == 0 for b in rep.values()),
                    {k: [b["arena_bytes"], b["slots"], b["workers"]] for k, b in rep.items()})
            g.numbers["arena_bytes_B8_haringvliet"] = {k: b["arena_bytes"] for k, b in rep.items()}
            # device memory outside the arena: the CUDA graph runtime (reported; not part of the R1 arena account)
            g.numbers["graph_device_bytes_outside_arena_B8_haringvliet"] = {k: b["graph_device_bytes"] for k, b in rep.items() if b["executor"] == "graph"}
        # warm A -> B -> A in one process
        js = g.w("aba.json")
        rc, o = sh([gpu_run, "--label", "m1a-exec", "--timeout", "3600", "--wait", "7200", "--"] + PIN + [xcuda, "aba", "--capsule", har] + general["mesh"] +
                   ["--batch", "8", "--iterations", "3", "--variants", ",".join(CUDA_VARIANTS), "--json", js] + cost, timeout=10900)
        j = load(js)
        g.check("warm.a_b_a_all_variants_bytes", rc == 0 and bool(j) and j["all_pass"] is True and len(j["variants"]) == len(CUDA_VARIANTS),
                {v["variant"]: [round(1e3 * v["a1_last_iteration_s"], 3), round(1e3 * v["b_last_iteration_s"], 3), round(1e3 * v["a2_last_iteration_s"], 3)] for v in j["variants"]}
                if j else o[-2000:])
        # debug build: NaN-poisoned workspaces (before every task) and guard words on every executor
        dbg = ["cuda:levels", "cuda:levels:warp", "cuda:graph", "cuda:coop", "cuda:coop:warp", "cuda:queue", "cuda:queue:warp", "cuda:queue:cta:freq"]
        rc, o, j = matrix("debug_canaries", xdbg, ["--capsule", har, "--batch", "2", "--iterations", "1"], dbg, cost, True, repeats=2)
        ok = rc == 0 and bool(j) and j["all_pass"] is True and all(v["backend"]["canary_checks"] > 0 for v in j["variants"])
        g.check("debug.guards_and_nan_fill_all_executors", ok, {v["variant"]: v["backend"]["canary_checks"] for v in j["variants"]} if j else o[-2000:])
        rc, o, j = matrix("asan_cpu", xasan, small["random"] + ["--batch", "3", "--iterations", "2", "--trace"], CPU_VARIANTS, cost, False, repeats=3)
        g.check("asan.cpu_executors_and_problem_builders", rc == 0 and matrix_ok(j, CPU_VARIANTS, 3, True), brief(j) or o[-2000:])
        g.done()

    # ------------------------------------------------------------------ 4b. the backend boundary fails closed (critic review 2026-12-05)
    if g.todo("guard"):
        def guard(tag, preset, backend):
            js = g.w("guard_%s.json" % tag)
            c = [g.p("build", preset, "tests", "exec", "test_exec_guard"), "--backend", backend, "--json", js]
            if backend == "cuda":
                rc, o = sh([gpu_run, "--label", "m1a-exec", "--timeout", "1800", "--wait", "7200", "--"] + PIN + c, timeout=9100)
            else:
                rc, o = sh(PIN + c, env={"SWG_BACKEND": "cpu"}, timeout=1800)
            j = load(js) or {}
            res = j.get("results", [])
            fam = {k: [sum(1 for r in res if r["check"].startswith(k + ".") and r["pass"]), sum(1 for r in res if r["check"].startswith(k + "."))]
                   for k in ("active", "limits", "math", "poison", "freq_readback")}
            return rc == 0 and j.get("failed") == 0, j, fam, [r for r in res if not r["pass"]][:5] or o[-600:]

        # duplicate / out-of-range active lists (G=1 and concurrent G), failed retirement rollback/fatal latch,
        # CSR-vs-fixed duplicate targets, checked cardinality/overflow/launch math, freq download->sweep->download
        ok1, j1, fam1, bad1 = guard("cpu_asan", "cpu-asan", "cpu")
        g.check("guard.cpu_asan_illegal_active_lists_limits_tables",
                ok1 and fam1["active"][1] >= 10 and fam1["limits"][1] >= 53 and fam1["math"][1] >= 8 and fam1["freq_readback"][1] >= 6,
                {"checks": j1.get("checks"), "passed_of": fam1} if ok1 else bad1)
        ok2, j2, fam2, bad2 = guard("cuda", "cuda", "cuda")
        g.check("guard.cuda_illegal_active_lists_G1_and_concurrent_limits_tables",
                ok2 and fam2["active"][1] >= 51 and fam2["limits"][1] >= 237 and fam2["freq_readback"][1] >= 8 and j2.get("debug_checks") is False,
                {"checks": j2.get("checks"), "passed_of": fam2} if ok2 else bad2)
        # debug build: every task starts on a poisoned workspace, shared planes included (witness inside the task) …
        ok3, j3, fam3, bad3 = guard("cuda_debug", "debug", "cuda")
        n3 = sum(1 for r in j3.get("results", []) if r["check"].endswith(".debug_every_task_starts_poisoned") and r["pass"])
        g.check("debug.poison_before_every_task_incl_shared_planes_witnessed", ok3 and j3.get("debug_checks") is True and n3 >= 24, {"variant_x_plane_combinations": n3, "passed_of": fam3} if ok3 else bad3)
        ok4, j4, fam4, bad4 = guard("cpu_debug", "debug", "cpu")
        n4 = sum(1 for r in j4.get("results", []) if r["check"].endswith(".debug_every_task_starts_poisoned") and r["pass"])
        g.check("debug.poison_before_every_task_cpu_backends", ok4 and j4.get("debug_checks") is True and n4 >= 6, {"variant_x_plane_combinations": n4, "passed_of": fam4} if ok4 else bad4)
        # … and the witness is not blind: in the release build it sees the unpoisoned workspaces
        nc = sum(1 for r in j2.get("results", []) if r["check"].endswith(".release_control_witness_sees_unpoisoned") and r["pass"])
        g.mutant("debug.poison_witness_sees_unpoisoned_workspace_in_release_build", ok2 and nc >= 24, {"variant_x_plane_combinations": nc})
        g.done()

    # ------------------------------------------------------------------ 5. trace == m0-oracle's audit of the serial oracle
    if g.todo("audit"):
        tsv = g.w("trace_queue_haringvliet.tsv")
        rc, o = sh([gpu_run, "--label", "m1a-exec", "--timeout", "900", "--wait", "7200", "--"] + PIN + [xcuda, "trace", "--capsule", har, "--variants", "cuda:queue", "--out", tsv] + cost,
                   timeout=8200)
        ev = {"swg-exec": o.strip()[-300:]}
        ok = rc == 0 and os.path.exists(tsv)
        if ok:
            rows = [[int(x) for x in l.split("\t")] for l in open(tsv).read().splitlines()[2:]]
            ev.update({"reads": 0, "reads_with_producer": 0, "audit_raw_edges": 0, "audit_edges_on_probe_inputs": 0, "mismatches": 0, "first_mismatch": None, "files": {}})
            for s in (1, 2, 3, 4):
                path = os.path.join(AUDIT_DIR, "conflicts.iter1.sweep%d.txt" % s)
                if not os.path.exists(path):
                    ok = False
                    ev["first_mismatch"] = "missing " + path
                    break
                digest = sha256(path)
                ev["files"][os.path.basename(path)] = digest
                if AUDIT_SHA256.get(os.path.basename(path)) != digest:
                    ok = False
                    ev["first_mismatch"] = "audit file %s is not the pinned one" % path
                    break
                tasks, edges = {}, {}
                for l in open(path):
                    f = l.split()
                    if f[:1] == ["task"]:
                        tasks[int(f[1])] = int(f[4])
                    elif f[:1] == ["edge"] and f[3] == "RAW" and f[4] in ("0", "-1"):
                        edges[(int(f[2]), int(f[5]))] = int(f[1])  # (reader index, point) -> producer index
                ev["audit_raw_edges"] += len(edges)
                mine = [r for r in rows if r[0] == s]
                by_rank = {r[2]: r[1] for r in mine}
                if len(mine) != len(tasks) or any(tasks.get(r[1]) != r[3] for r in mine):
                    ok = False
                    ev["first_mismatch"] = "sweep %d: task list differs from the audit (%d vs %d tasks)" % (s, len(mine), len(tasks))
                    break
                for r in mine:
                    _, idx, _, k, kx, ky, _, sx, sy, ex, ey = r
                    for point, seen_start, seen_end in ((kx, sx, ex), (ky, sy, ey)):
                        if seen_start == -2 and seen_end == -2:
                            continue  # the probe did not read (dry point or missing upwind neighbour)
                        ev["reads"] += 1
                        want = edges.get((idx, point))  # None = no producer in this sweep (version at sweep start)
                        if want is not None:
                            ev["audit_edges_on_probe_inputs"] += 1
                        got = [None if v == -1 else by_rank.get(v, "unknown rank %d" % v) for v in (seen_start, seen_end)]
                        ev["reads_with_producer"] += got[0] is not None
                        if got[0] != want or got[1] != want:
                            ev["mismatches"] += 1
                            if ev["first_mismatch"] is None:
                                ev["first_mismatch"] = "sweep %d task %d point %d: device saw %s, audit says %s" % (s, idx, point, got, want)
            ok = ok and ev["mismatches"] == 0 and ev["reads"] > 30000 and ev["audit_edges_on_probe_inputs"] > 30000
        g.check("trace.haringvliet.queue_producers_equal_m0_oracle_audit", ok, ev)
        if not a.keep_work:
            freed[0] += prune(g.work, ("trace_queue_haringvliet.tsv",))
        g.done()

    # ------------------------------------------------------------------ 6. queue stress under timeout
    residency = None
    j = load(g.w("matrix_haringvliet_B1_cuda.json"))
    if j:
        residency = {v["variant"]: v["backend"]["residency_blocks"] for v in j["variants"] if ":queue" in v["variant"] or ":coop" in v["variant"]}
        g.numbers["residency_blocks"] = residency
    rq = (residency or {}).get("cuda:queue", 0)
    rw = (residency or {}).get("cuda:queue:warp", 0)

    def qv(mapping, **kw):
        return "cuda:queue:%s:dir:" % mapping + ":".join("%s=%s" % kv for kv in sorted(kw.items()))

    stress_variants = [qv("cta", workers=1, check=1), qv("warp", workers=1, check=1), qv("cta", workers=2, check=1, stress=3), qv("warp", workers=5, check=1, stress=3),
                       qv("cta", workers=rq, check=1, stress=1), qv("cta", workers=rq, check=1, stress=2), qv("cta", workers=rq, check=1, stress=3),
                       qv("warp", workers=4 * rw, check=1, stress=3), qv("cta", workers=3 * rq, check=1, stress=3), qv("warp", workers=12 * rw, check=1, stress=3),
                       qv("cta", workers=rq, check=1, stress=3, succ="explicit"), qv("cta", check=1, stress=3), qv("warp", check=1, stress=3)]
    stress_problems = {"haringvliet": ["--capsule", har, "--batch", "3", "--retire", "2,1,2"], "random": general["random"] + ["--batch", "3", "--retire", "1,2,2"],
                       "mesh": general["mesh"] + ["--batch", "2"],
                       "fan60": ["--general", "fan", "--ntasks", "3000", "--window", "60", "--batch", "3", "--retire", "2,2,1"],
                       "chain_one_task_and_empty_fronts": ["--general", "chain", "--ntasks", "1500", "--batch", "2"]}
    for pname, spec in stress_problems.items():
        if not g.todo("stress." + pname):
            continue
        rc, o, j = matrix("stress_" + pname, xcuda, spec + ["--iterations", "2", "--trace"], stress_variants, cost, True, repeats=3, timeout=3600)
        ok = rq > 0 and rw > 0 and rc == 0 and matrix_ok(j, stress_variants, 3, True) and all(v["backend"]["queue"]["failures"] == 0 and v["backend"]["queue"]["sweeps"] > 0
                                                                                              for v in j["variants"])
        g.numbers["queue_stress_task_instances." + pname] = sum(v["backend"]["queue"]["tasks"] * v["ran"] for v in j["variants"]) if j else 0
        g.check("stress.queue.%s_G1_residency_delays_retire" % pname, ok,
                {v["variant"]: [v["bytes_equal"], v["trace_mismatches"], v["backend"]["workers"], v["backend"]["queue"]["empty_polls"]] for v in j["variants"]} if j else o[-2500:])
        g.done()
    g.numbers["queue_stress_task_instances"] = sum(g.numbers.get("queue_stress_task_instances." + p, 0) for p in stress_problems)

    # ------------------------------------------------------------------ 7. Compute Sanitizer on the resident kernels
    san_variants = ["cuda:coop", "cuda:coop:warp", "cuda:queue", "cuda:queue:warp", "cuda:queue:cta:dir:succ=explicit", "cuda:queue:warp:freq", "cuda:coop:cta:freq"]
    init_variants = ["cuda:levels", "cuda:levels:warp", "cuda:graph"] + san_variants  # initcheck: every executor
    san_cost = ["--cost", "rounds=1,heavy=3,heavy_permille=100,calm_permille=200,cluster=4,smem=2"]
    for tool, opts, clean, variants in (("racecheck", ["--racecheck-report", "all"], "RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)", san_variants),
                                        ("synccheck", [], "ERROR SUMMARY: 0 errors", san_variants), ("memcheck", [], "ERROR SUMMARY: 0 errors", san_variants),
                                        ("initcheck", [], "ERROR SUMMARY: 0 errors", init_variants)):
        if not g.todo("sanitizer." + tool):
            continue
        res = {}
        ok = True
        for pname in ("random", "mesh", "fan"):
            c = [SANITIZER, "--tool", tool] + opts + [xcuda, "matrix"] + small[pname] + \
                ["--batch", "2", "--iterations", "1", "--variants", ",".join(variants), "--repeats", "1"] + san_cost
            rc, o = sh([gpu_run, "--label", "m1a-exec", "--timeout", "3000", "--wait", "7200", "--"] + PIN + c, timeout=10400)
            good = rc == 0 and clean in o and "matrix: ALL PASS" in o
            res[pname] = [l for l in o.splitlines() if "SUMMARY" in l or "matrix:" in l][-3:] if good else o[-1500:]
            ok = ok and good
        g.check("sanitizer.%s_clean_%s" % (tool, "all_executors" if tool == "initcheck" else "coop_and_queue_kernels"), ok, res)
        if tool == "initcheck":
            # negative control: a task that looks at its workspace before writing it (the witness, release
            # build, global slots) IS a read of uninitialised device memory — the tool must report it
            c = [SANITIZER, "--tool", "initcheck", xcuda, "matrix"] + small["random"] + \
                ["--batch", "2", "--iterations", "1", "--variants", "cuda:levels:cta:dir:witness=1,cuda:queue:cta:dir:witness=1", "--repeats", "1"]
            rc, o = sh([gpu_run, "--label", "m1a-exec", "--timeout", "3000", "--wait", "7200", "--"] + PIN + c, timeout=10400)
            m = re.search(r"ERROR SUMMARY: (\d+) errors", o)
            g.mutant("sanitizer.initcheck_reports_uninitialised_workspace_read", bool(m) and int(m.group(1)) > 0 and "Uninitialized __global__ memory read" in o,
                     {"summary": [l for l in o.splitlines() if "SUMMARY" in l][:2]})
        g.done()

    # ------------------------------------------------------------------ 8. mutants
    if g.todo("mutants"):
        # (a) executor DAG with one dropped WAR edge: the checker rejects it; run anyway on the cpu it changes bytes
        spec = general["random"] + ["--drop-war-edge", "--iterations", "1"]
        rc, o = sh(PIN + [xcpu, "info"] + spec + ["--json", g.w("info_dropped.json")])
        di = load(g.w("info_dropped.json")) or {"sweeps": [{}]}
        s0 = di["sweeps"][0]
        g.mutant("dag.dropped_war_edge_rejected_by_check_dag", rc == 0 and s0.get("dag_proven") is False and "missing in the executor DAG" in s0.get("dag_violation", "") and
                 s0.get("schedule_proven") is True, {"violation": s0.get("dag_violation")})
        rc, o, j = matrix("mutant_dropped_cuda", xcuda, spec, ["cuda:queue", "cuda:queue:warp"], [], True, repeats=2, cmd="mutant")
        refused = bool(j) and all(v["failed"] == v["repeats"] and "not proven" in v["first_error"] for v in j["variants"])
        g.mutant("dag.dropped_war_edge_never_runs_on_the_device", rc == 0 and refused, {v["variant"]: v["first_error"] for v in j["variants"]} if j else o[-1500:])
        rc, o, j = matrix("mutant_dropped_cpu", xcpu, spec, ["cpu:topo"], [], False, repeats=60, cmd="mutant")
        changed = j["variants"][0]["ran"] - j["variants"][0]["bytes_equal"] if j else 0
        g.mutant("dag.dropped_war_edge_changes_bytes_cpu_topo", rc == 0 and changed > 0 and j["variants"][0]["failed"] == 0, {"orders_with_different_bytes": changed, "of": 60})
        # (b) protocol mutants on the device, caught by the stress / trace test
        for name, bit in (("early_publish_before_last_predecessor", 1), ("reservation_treated_as_publication", 2), ("empty_treated_as_done", 4)):
            mv = [qv("cta", check=1, qmutant=bit, stress=3, poll_limit=2000000), qv("warp", check=1, qmutant=bit, stress=3, poll_limit=2000000)]
            ev, killed = {}, True
            for pname, sp in (("random", general["random"]), ("fan60", ["--general", "fan", "--ntasks", "3000", "--window", "60"])):
                rc, o, j = matrix("mutant_q%d_%s" % (bit, pname), xcuda, sp + ["--batch", "2", "--iterations", "1", "--trace"], mv, cost, True, repeats=3, cmd="mutant", timeout=1800)
                if j:
                    ev[pname] = {v["variant"]: {"failed_runs": v["failed"], "runs_with_other_bytes": v["ran"] - v["bytes_equal"], "trace_mismatches": v["trace_mismatches"],
                                                "first_error": v["first_error"][:160]} for v in j["variants"]}
                killed = killed and rc == 0 and bool(j) and all(v["caught"] for v in j["variants"])
            g.mutant("queue.device_" + name, killed, ev)
        g.done()

    # ------------------------------------------------------------------ 9. measurements (design §4.5; ADR-0003) — indicative, provisional
    if a.skip_timing:
        g.check("timing.series_measured", False, "skipped by --skip-timing (development run)")
        return finish()
    tdir = os.path.join(g.out, "timing")
    # utilization.gpu is a trailing average: wait under the lock until this gate's previous series has left it
    script = ('sleep 3; for i in 1 2 3 4 5; do nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits; sleep 0.2; done > "$1"; '
              'nvidia-smi --query-gpu=name,driver_version,memory.used,temperature.gpu,power.draw --format=csv,noheader >> "$1"; '
              'nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader >> "$1"; echo "loadavg $(cat /proc/loadavg)" >> "$1"; '
              'shift; exec taskset -c "$SWG_CPUS" "$@"')

    def bench(tag, cmd):
        """one timing series under the lock with the idle samples taken first; resumable per series"""
        js = os.path.join(tdir, tag + ".json")
        label = g.state["series"].get(tag)
        j = load(js) if label is not None else None
        if j is not None and j.get("commit") == commit:
            print("[gate] series %-52s restored from the interrupted run" % tag, flush=True)
            return j, label
        idle, util, pre, rc, o = False, [], "", 1, ""
        for attempt in range(4):
            if os.path.exists(js):
                os.remove(js)
            rc, o = sh([gpu_run, "--label", "m1a-exec", "--timeout", "3600", "--wait", "7200", "--", "bash", "-c", script, "bench", js + ".gpu.txt"] + cmd + ["--json", js],
                       env={"SWG_CPUS": CPUS}, timeout=11000)
            pre = open(js + ".gpu.txt").read() if os.path.exists(js + ".gpu.txt") else ""
            try:
                util = [float(x) for x in pre.splitlines()[:5]]
            except ValueError:
                util = []
            idle = len(util) == 5 and max(util) <= IDLE_UTIL_MAX
            if idle or rc != 0:
                break
            sh(["sleep", "20"])
        j = load(js)
        label = {"idle": idle, "utilization_samples_percent": util, "attempts": attempt + 1, "nvidia_smi_before": pre.splitlines()[5:]}
        if j and rc == 0:
            j["gpu_idle"] = idle
            j["gpu_utilization_samples_before_percent"] = util
            j["commit"] = commit
            j["dirty_tree"] = dirty
            label["host_loadavg"] = [j.get("host_loadavg_before", "").strip(), j.get("host_loadavg_after", "").strip()]
            with open(js, "w") as f:
                json.dump(j, f, indent=1, sort_keys=True)
                f.write("\n")
            g.state["series"][tag] = label
            g.save_state()
            return j, label
        label["error"] = o[-1500:]
        return None, label

    series, labels = {}, {}
    plan = [(p, B, None) for p in PROFILES for B in (1, 8)] + [("mixed", 8, MIXED_IDS), ("mixed", 8, REORDERED_IDS)]
    for prof, B, ids in plan:
        tag = "bench_haringvliet_%s_B%d%s" % (prof, B, "" if ids is None else "_ids" + ids.replace(",", ""))
        cmd = [xcuda, "bench", "--capsule", har, "--batch", str(B), "--variants", ",".join(BENCH_VARIANTS), "--rounds", str(ROUNDS), "--steady", str(STEADY),
               "--reuse", str(REUSE)] + (["--cost", PROFILES[prof]] if PROFILES[prof] else []) + (["--case-ids", ids] if ids else [])
        j, labels[tag] = bench(tag, cmd)
        if j:
            series[(prof, B, ids)] = j
    g.numbers["timing_series"] = labels
    main_keys = [(p, B, None) for p in PROFILES for B in (1, 8)]
    have = all(k in series for k in main_keys)
    g.check("timing.series_measured", have and all(series[k]["rounds"] >= 10 and series[k]["bytes_identical_across_variants"] for k in main_keys),
            {"series": sorted(labels), "rounds": ROUNDS, "steady_iterations": STEADY})
    g.check("timing.immutable_snapshot", not dirty and clean_builds, {"commit": commit, "dirty_tree": dirty, "clean_builds": clean_builds})
    g.check("timing.gpu_idle_for_every_decision_series", have and all(series[k]["gpu_idle"] for k in main_keys),
            {t: [v["idle"], v["utilization_samples_percent"]] for t, v in labels.items()})
    if not have:
        return finish()

    # --- ADR-0003 / ADR-0004: host launches per iteration and 4-bin populated chain wall time per executor.
    # A chain of one-task levels (2 x 3000 + 1 levels per iteration) with the M0 probe at three task sizes
    # (4, 96, 1152 bins); isolated ordering cost is reserved for ADR-0004's matched empty-PointFn benchmark
    # in m1a-perf. Plus the reference with a forced host sync per level.
    order, order_labels, order_ok = {}, {}, True
    for bins, dims in ORDER_BINS.items():
        tag = "ordering_chain_bins%s" % bins
        j, order_labels[tag] = bench(tag, [xcuda, "bench"] + ORDER_CHAIN + dims + ["--batch", "1", "--variants", ",".join(ORDER_VARIANTS), "--rounds", str(ROUNDS), "--steady", str(STEADY)])
        if not j or not j["bytes_identical_across_variants"]:
            order_ok = False
            continue
        levels = sum(s["levels"] for s in j["sweeps"])
        for v in j["variants"]:
            e = order.setdefault(v["variant"], {"launches_per_iteration_chain": v["launches_per_iteration"], "chain_levels_per_iteration": levels, "us_per_level": {}})
            e["us_per_level"][bins + "_bins"] = {"median": round(1e6 * v["iteration_wall_s"]["median"] / levels, 3), "min": round(1e6 * v["iteration_wall_s"]["min"] / levels, 3),
                                                "max": round(1e6 * v["iteration_wall_s"]["max"] / levels, 3)}
    forced = {}
    for bins, dims in ORDER_BINS.items():
        js = os.path.join(tdir, "ordering_forced_sync_bins%s.json" % bins)
        rc, o = sh([gpu_run, "--label", "m1a-exec", "--timeout", "900", "--wait", "7200", "--", "taskset", "-c", CPUS, xcuda, "profile"] + ORDER_CHAIN + dims +
                   ["--variants", "cuda:levels", "--json", js], timeout=8200)
        j = load(js)
        if rc == 0 and j:
            big = [s for s in j["sweeps"] if s["levels"] > 1]
            forced[bins + "_bins"] = {"median": round(1e6 * median([s["level_s"]["median"] for s in big]), 3), "min": round(1e6 * min(s["level_s"]["min"] for s in big), 3)}
        else:
            order_ok = False
    har_levels = sum(HARINGVLIET_SCHEDULE["levels"])
    hl = {v["variant"]: v for v in series[("light", 1, None)]["variants"]}
    g.numbers["ordering_cost"] = {
        "what": "4-bin populated chain wall time (chain of one-task levels, M0 probe, B=1, steady median of %d paired rounds); isolated ordering cost is reserved for ADR-0004's matched empty-PointFn benchmark in m1a-perf" % ROUNDS,
        "per_executor": order,
        "levels_with_forced_host_sync_us_per_level": forced,
        "haringvliet": {"levels_per_iteration": har_levels,
                        "launches_per_iteration": {k: v["launches_per_iteration"] for k, v in hl.items()},
                        "light_B1_us_per_level": {k: round(1e6 * v["iteration_wall_s"]["median"] / har_levels, 3) for k, v in hl.items()}},
        "series": order_labels}
    g.numbers["timing_series"].update(order_labels)
    g.check("timing.ordering_cost_and_launches_per_executor_recorded", order_ok and len(order) == len(ORDER_VARIANTS) and len(forced) == len(ORDER_BINS),
            {v: e["us_per_level"].get("4_bins", {}).get("median") for v, e in order.items()})

    def stats(variant, ref, key, charge="pre"):
        if charge == "full":  # every one-time cost of both sides (create + first-iteration excess), critic 2026-12-05
            by = {v["variant"]: v for v in series[key]["variants"]}
            r = [((x + u / REUSE) / (y + w / REUSE)) for x, y, u, w in zip(by[variant]["iteration_wall_s"]["samples"], by[ref]["iteration_wall_s"]["samples"],
                                                                         by[variant]["setup_full_s_samples"], by[ref]["setup_full_s_samples"])]
            m, (lo, hi) = median(r), median_ci(r)
        else:
            m, lo, hi = paired(series[key], variant, ref)
        return {"ratio": round(m, 4), "lo": round(lo, 4), "hi": round(hi, 4)}

    def rule(variant, ref):
        """§4.5 per profile; returns (passes in every profile, table)"""
        table, every = {}, True
        for prof in PROFILES:
            b1, b8 = stats(variant, ref, (prof, 1, None)), stats(variant, ref, (prof, 8, None))
            ok = (b1["hi"] <= 0.95 or b8["hi"] <= 0.95) and b1["hi"] <= 1.02 and b8["hi"] <= 1.02
            table[prof] = {"B1": b1, "B8": b8, "passes": ok, "fully_charged": {"B1": stats(variant, ref, (prof, 1, None), "full"), "B8": stats(variant, ref, (prof, 8, None), "full")}}
            every = every and ok
        return every, table

    def best(cands):
        # among passing candidates: smallest geometric mean of the six median ratios
        return min(cands, key=lambda c: sum(math.log(c[1][p][b]["ratio"]) for p in PROFILES for b in ("B1", "B8")))[0] if cands else None

    decision = {"status": "PROVISIONAL — indicative numbers of this host's card with the probe cost model (not physics). Nothing is promoted and no P credit is taken in "
                          "this lane (contract, round on dev-host): the reference executor stays the default; the controlled promotion series on real kernels is owed by "
                          "lane m1a-perf. 'rule_verdict_on_probe' is what the pre-registered rule says for these series, not a selection.",
                "promoted": False, "default_stays": "levels + cta + dir",
                "rule": "ratio = paired per-round wall(candidate)/wall(reference), setup charged over %d iterations; passes a profile if the 95 %% interval is <= 0.95 "
                        "for B=1 or B=8 and <= 1.02 for both; replaces the reference only if it passes in every profile. 'fully_charged' beside every ratio charges "
                        "every one-time cost of both sides (backend create + first-iteration excess) instead of the pre-registered setup items." % REUSE}
    ex = {e: rule("cuda:" + e, "cuda:levels") for e in EXECUTORS[1:]}
    ex["queue:cta:dir:succ=explicit"] = rule("cuda:queue:cta:dir:succ=explicit", "cuda:levels")
    decision["EXEC"] = {"reference": "levels", "candidates": {k: {"passes_every_profile": v[0], "profiles": v[1]} for k, v in ex.items()}}
    chosen_exec = best([(k, v[1]) for k, v in ex.items() if v[0] and k in EXECUTORS]) or "levels"
    decision["EXEC"]["rule_verdict_on_probe"] = chosen_exec
    base = "cuda:" + chosen_exec
    mp = {"warp": rule(base + ":warp", base)}
    if chosen_exec == "levels":
        mp["hybrid"] = rule("cuda:levels:hybrid", base)
    decision["MAPPING"] = {"reference": base + " (cta)", "candidates": {k: {"passes_every_profile": v[0], "profiles": v[1]} for k, v in mp.items()}}
    chosen_map = best([(k, v[1]) for k, v in mp.items() if v[0]]) or "cta"
    decision["MAPPING"]["rule_verdict_on_probe"] = chosen_map
    ref_l = base + ("" if chosen_map == "cta" else ":" + chosen_map)
    cand_l = base + ":" + chosen_map + ":freq"
    lay = rule(cand_l, ref_l)
    decision["LAYOUT"] = {"reference": ref_l + " (dir)", "candidates": {"freq": {"passes_every_profile": lay[0], "profiles": lay[1]}}, "rule_verdict_on_probe": "freq" if lay[0] else "dir"}
    # every other variant against the launch-per-level reference (information)
    decision["all_vs_levels"] = {v: {p: {"B1": stats(v, "cuda:levels", (p, 1, None)), "B8": stats(v, "cuda:levels", (p, 8, None))} for p in PROFILES} for v in BENCH_VARIANTS[1:]}
    decision["absolute_ms_per_iteration"] = {p: {"B%d" % B: {v["variant"]: round(1e3 * v["iteration_wall_s"]["median"], 4) for v in series[(p, B, None)]["variants"]}
                                                 for B in (1, 8)} for p in PROFILES}
    decision["launches_per_iteration"] = {v["variant"]: v["launches_per_iteration"] for v in series[("light", 1, None)]["variants"]}
    decision["one_time_cost_ms"] = {p: {"B%d" % B: {v["variant"]: round(1e3 * v["setup_full_s_median"], 3) for v in series[(p, B, None)]["variants"]} for B in (1, 8)} for p in PROFILES}
    gb = {}
    for p in PROFILES:
        for B in (1, 8):
            by = {v["variant"]: v for v in series[(p, B, None)]["variants"]}
            lv, gr = by["cuda:levels"], by["cuda:graph"]
            gain = lv["iteration_wall_s"]["median"] - gr["iteration_wall_s"]["median"]
            gb["%s_B%d" % (p, B)] = {"graph_build_ms": round(1e3 * gr["backend"]["seconds_graph_build"], 3), "nodes": gr["backend"]["graph_nodes"],
                                     "graph_device_bytes_outside_arena": gr["backend"]["graph_device_bytes"],
                                     "first_iteration_ms": round(1e3 * gr["first_use"]["first_iteration_s"], 3),
                                     "gain_ms_per_iteration": round(1e3 * gain, 4),
                                     "break_even_iterations": round(gr["backend"]["seconds_graph_build"] / gain, 1) if gain > 0 else None}
    decision["graph_break_even"] = gb
    decision["batch_order"] = {t: {v["variant"]: round(1e3 * v["iteration_wall_s"]["median"], 4) for v in series[k]["variants"]}
                               for t, k in (("mixed_ids", ("mixed", 8, MIXED_IDS)), ("reordered_ids", ("mixed", 8, REORDERED_IDS))) if k in series}
    decision["speed_gate"] = "ADR-0004: <= 1.5 x L (reachability-certified lower bound L of the card from lane m0-roof); provisional status retained (promoted: false); the absolute 45 / 48 ms budgets of the old host are withdrawn"
    decision["host_loadavg"] = {t: v.get("host_loadavg") for t, v in labels.items()}
    g.numbers["decision"] = decision
    with open(os.path.join(tdir, "decision.json"), "w") as f:
        json.dump({"commit": commit, "dirty_tree": dirty, "decision": decision, "series": labels, "ordering_cost": g.numbers["ordering_cost"]}, f, indent=1, sort_keys=True)
        f.write("\n")
    g.check("timing.decision_by_selection_rule_recorded", True, {"status": "provisional, nothing promoted", "rule_verdict_on_probe": {"EXEC": chosen_exec, "MAPPING": chosen_map,
                                                                                                                                    "LAYOUT": decision["LAYOUT"]["rule_verdict_on_probe"]}})
    return finish()


if __name__ == "__main__":
    sys.exit(main())
