"""Pre-registered gate of lane m1b-wind-cap-sph (dev-record, dispatch L0138).

Builds the slice from this checkout (cpu, cpu-asan, cuda presets), regenerates the instrumented-oracle fixtures and
the capsules case by case (generate -> check -> delete; a finished case is resumed from its record), and writes
<out>/gate.json. `pass` = every check passes, every mutant is killed, nothing skipped, the tree is clean.

Checks (all bitwise unless stated):
  fixture.reproduces_serial  instrumented oracle outputs (hotfile, .mat, .tab, .spc) byte-identical to the serial oracle
  V0.cpu / V0.cuda           wc_points: every recorded point phase of iterations 1-3 (PRECOR iteration 1 incl.), 0 diffs,
                             0 NaN, 0 uncovered arms; canary 3 (Q2 + Q3 sNaN poison) on both backends; --live-p (cpu)
  V0.underflow_arm           supplementary fixture m1b_wind_cap_uf: SINTGRL UB2/AB2<=0 arm per task == oracle witness; its outputs
                             are exactly the serial oracle's (non-empty) output set, byte for byte
  V2.cpu / V2.cuda           wc_lockstep: whole solve, every sweep's AC2 + COMPDA (Q1-masked JQB), iteration records,
                             iteration count; free + resync; cpu levels/serial/shuffled/topo; cuda levels/graph/coop/queue
                             x cta/warp (+ hybrid on levels); B=8 (cpu levels, cuda levels + queue); canary 3
  R1                         every V2 run: 1 arena allocation, 0 late requests
  prod                       0 FP64 SASS instructions in the prod executables, 0 PTX; swgcmp strict cand == oracle
                             (PASS); swgcmp prod: no nonfinite, iterations == oracle, iter.AC2 + every field the
                             proposed freerun table registers PASS (unregistered windcap columns / the comparator's JDTM
                             rule are reported, not judged by this gate: owner m1b-tolerances)
  ptxas                      0 spill stores/loads, 0 stack frame in every kernel of the strict and prod objects
  adddis                     wind_cap V2 with the forced serial reference fold (path 7) == oracle; default run never folds serially;
                             prepared chain == forced serial fold bit for bit in strict AND prod: --trace-hash of every sweep and
                             iteration end on cpu + cuda, and the emitted final subsets field by field (swgcmp, all fields, cuda)
  selftest                   fail-first checks of the gate itself: a GPU wrapper rc 124 (before or after the job) refuses stale
                             child rc/log/JSON; the underflow fixture parity requires the exact non-empty output set
  gpu.<job>                  every GPU job: wrapper rc 0 and every child rc recorded with this run's token (rc/log/JSON deleted
                             before the wrapper starts)
  admission                  wc_admit: the 3 decks admitted as recorded, 17 one-flip probes without a fixture refused
  asan                       cpu-asan (ASan + UBSan) V0 + V2 on the calm and spherical decks: clean
  mutants                    M1 coslat (sph), M2 dspher (sph), M3 precor (wind_cap), M4 SWCAP ETOT guard (calm, canary 2),
                             M5 DIRDIS (wind_cap), M6 frozen P (wind_cap): each killed in V0; M1, M3, M5 also in V2
Timing: paired strict/prod (ABAB), levels + queue, B=1 + B=8, on the locked GPU, -> <out>/timing_m1b_windcap.json.
"""
import argparse
import hashlib
import json
import os
import re
import shlex
import subprocess
import sys
import time

LANE = "m1b-wind-cap-sph"
CASES = {  # case -> extra tool arguments, oracle iterations are read from the fixture
    "m1b_wind_cap": [],
    "m1b_wcap_calm": [],
    "m1b_spherical": ["--yoffs", "28.0"],
}
UF_POINTS = "2,1;33,1;35,1;36,1;37,1;38,1;23,2;25,2;13,3;3,4;34,4;36,4;37,4;38,4;39,4;40,4;41,4;1,5;2,5;3,5;4,5;24,5;26,5;27,5;28,5;14,6"
FX_ENV = {"SWG_SP_FILE": "sp.swgsp", "SWG_SP_SRCPHASE": "1", "SWG_SP_SWEEPSTATE": "all", "SWG_SP_ITERSTATE": "all",
          "SWG_SP_VISIT": "all", "SWG_SP_EVERY": "37,1", "SWG_SP_PT_ITERS": "1:3", "SWG_SP_PT_SWEEPS": "all"}
UF_ENV = {"SWG_SP_FILE": "sp.swgsp", "SWG_SP_SRCPHASE": "1", "SWG_SP_SWEEPSTATE": "none", "SWG_SP_ITERSTATE": "none",
          "SWG_SP_VISIT": "none", "SWG_SP_POINTS": UF_POINTS, "SWG_SP_PT_ITERS": "7:15", "SWG_SP_PT_SWEEPS": "all"}
V0_MUTANTS = [("M1_coslat", 1, "m1b_spherical", []), ("M2_dspher", 2, "m1b_spherical", []),
              ("M3_precor", 3, "m1b_wind_cap", []), ("M4_wcap_guard", 4, "m1b_wcap_calm", ["--canary", "2"]),
              ("M5_dirdis", 5, "m1b_wind_cap", []), ("M6_frozen_p", 6, "m1b_wind_cap", [])]
V2_MUTANTS = [("M1_coslat", 1, "m1b_spherical"), ("M3_precor", 3, "m1b_wind_cap"), ("M5_dirdis", 5, "m1b_wind_cap")]
FP64_RE = re.compile(r"\b(DADD|DMUL|DFMA|DSETP|DSET|DMNMX)\b|\.F64\b|64H\b")
# fields of the swgcmp prod comparison that the proposed freerun table does not judge for this slice (reported only)
PROD_REPORTED = re.compile(r"^iter\.COMPDA\.(JDISS|JGSXW|JDSXW|JDTM)\[")


def sh(cmd, env=None, timeout=3600, cwd=None):
    e = dict(os.environ)
    if env:
        e.update(env)
    try:
        p = subprocess.run(cmd, env=e, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=timeout,
                           text=True, errors="replace")
        return p.returncode, p.stdout
    except subprocess.TimeoutExpired as x:
        return 124, (x.stdout or "") if isinstance(x.stdout, str) else "timeout"


def tail(s, n=800):
    return s[-n:] if s else ""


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


class Gate:
    def __init__(self, root, out):
        self.root, self.out = root, out
        self.checks, self.mutants = [], {}
        self.cpus = os.environ["SWG_CPUS"]
        self.tcpu = os.environ.get("SWG_CPUS_TIMING", self.cpus.split(",")[0])
        self.data = os.environ["SWG_DATA"]

    def w(self, *p):
        return os.path.join(self.out, *p)

    def p(self, *p):
        return os.path.join(self.root, *p)

    def pin(self, cpus=None):
        return ["nice", "-n", "19", "taskset", "-c", cpus or self.cpus]

    def check(self, name, ok, ev):
        self.checks.append({"name": name, "pass": bool(ok), "evidence": ev})
        print("[gate] %-58s %s" % (name, "ok" if ok else "FAIL"), flush=True)
        return ok

    def gpu(self, name, lines, timeout, outputs=(), wrapper=None, record=True):
        """One GPU lock acquisition for a list of shell lines; returns (wrapper rc, child rcs, logs, wrapper output).

        Run-scoped evidence: the job's rc file, its logs and every output in `outputs` (JSON, emitted subsets) are
        deleted HERE, before the wrapper is invoked (never inside the GPU job), and every rc record carries a fresh
        run token. A child rc counts only when the wrapper itself returned 0 (lock acquired, job finished in time) and
        the record carries this run's token; otherwise every child rc is -1 (a lock timeout, rc 124, can never reuse an
        earlier run's rc, log or JSON)."""
        path = self.w("gpu", name + ".sh")
        rcf = self.w("gpu", name + ".rc")
        logp = [self.w("gpu", "%s.%03d.log" % (name, i)) for i in range(len(lines))]
        pat = re.compile(re.escape(name) + r"\.\d{3}\.log")
        stale = [rcf, path] + logp + [self.w("gpu", n) for n in os.listdir(self.w("gpu")) if pat.fullmatch(n)] + list(outputs)
        for p in stale:
            if os.path.lexists(p):
                os.remove(p)
        token = "%s.%d.%s" % (name, os.getpid(), os.urandom(8).hex())
        with open(path, "w") as f:
            f.write("#!/bin/bash\nset -u\n")
            for i, ln in enumerate(lines):
                f.write("%s > %s 2>&1; echo \"%s %d $?\" >> %s\n" % (ln, shq(logp[i]), token, i, shq(rcf)))
        rc, o = sh([wrapper or self.p("scripts", "gpu_run.sh"), "--label", LANE, "--timeout", str(timeout), "--wait", "7200", "--", "bash", path],
                   timeout=timeout + 7300, cwd=self.root)
        rcs = {}
        if rc == 0 and os.path.exists(rcf):
            for ln in open(rcf):
                x = ln.split()
                if len(x) == 3 and x[0] == token and x[1].isdigit() and int(x[1]) not in rcs:
                    rcs[int(x[1])] = int(x[2])
        logs = [open(lp, errors="replace").read() if os.path.exists(lp) else "" for lp in logp]
        child = [rcs.get(i, -1) if rc == 0 else -1 for i in range(len(lines))]
        if record:
            self.check("gpu.%s.wrapper_rc0_all_children_recorded" % name, rc == 0 and len(rcs) == len(lines),
                       {"wrapper_rc": rc, "recorded": len(rcs), "lines": len(lines), "wrapper_tail": tail(o, 300) if rc else ""})
        return rc, child, logs, o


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


def shq(s):
    return shlex.quote(str(s))


def build(g):
    """cpu, cpu-asan, cuda presets: only the targets the gate runs (plus the hosted SWAN for the capsules)."""
    ok_all, ev = True, {}
    for preset, targets in (("cpu", ["wc_points", "wc_lockstep", "wc_lockstep_prod", "wc_admit"]), ("cpu-asan", ["wc_points", "wc_lockstep"]),
                            ("cuda", ["wc_points", "wc_lockstep", "wc_points_prod", "wc_lockstep_prod", "swangpu", "swangpu_val"])):
        t0 = time.time()
        rc, o = sh(g.pin() + ["cmake", "--preset", preset], timeout=1200, cwd=g.root)
        if rc == 0:
            rc, o = sh(g.pin() + ["cmake", "--build", "build/" + preset, "-j", str(len(g.cpus.split(","))), "--target"] + targets,
                       timeout=5400, cwd=g.root)
        warn = [ln for ln in o.splitlines() if re.search(r"\bwarning\b", ln) and "deprecated-gpu-targets" not in ln
                and "offline compilation for architectures prior" not in ln]
        ev[preset] = {"rc": rc, "seconds": round(time.time() - t0, 1), "warnings": warn[:10], "tail": tail(o, 400) if rc else ""}
        ok_all = ok_all and rc == 0 and not warn
    return g.check("build.cpu_asan_cuda_no_warnings", ok_all, ev)


def gen_fixture(g, case, rundir, env):
    e = dict(env)
    e["SWG_CPUS"] = g.cpus.split(",")[0]
    rc, o = sh(g.pin(e["SWG_CPUS"]) + [g.p("scripts", "run_case.sh"), case, "inst", rundir], env=e, timeout=1800, cwd=g.root)
    return rc == 0 and os.path.exists(os.path.join(rundir, "sp.swgsp")), tail(o, 400)


def run_tool(g, exe, args, json_path, cpus=None, timeout=3600, env=None):
    if os.path.lexists(json_path):  # run-scoped: never read an earlier run's JSON
        os.remove(json_path)
    rc, o = sh(g.pin(cpus) + ["timeout", str(timeout), exe] + args + ["--json", json_path], timeout=timeout + 60, cwd=g.root, env=env)
    return rc, o, load(json_path)


def case_block(g, case, serial_sha, resume):
    """Everything that needs the fixture of `case`; returns the case record (also written to json/<case>.done.json)."""
    done = g.w("json", case + ".done.json")
    rec = load(done)
    if resume and rec and rec.get("commit") == g.commit:
        print("[gate] %s: resumed from %s" % (case, done), flush=True)
        for c in rec["checks"]:
            g.checks.append(c)
        for k, v in rec["mutants"].items():
            g.mutants[k] = v
        return rec
    n0, m0 = len(g.checks), dict(g.mutants)
    fx = g.w("fixtures", case)
    ok, ev = gen_fixture(g, case, fx, FX_ENV)
    g.check("%s.fixture.generated" % case, ok, ev)
    cap_dir = g.w("capsules", "run_" + case)
    cap = g.w("capsules", case)
    # §6d (review #3 R3): the release host/swangpu ignores SWG_BACKEND and would solve on CUDA outside the GPU lock;
    # capture through the validation host, where SWG_BACKEND=cpu is honoured, and prove the CPU lane from the run record.
    capf = cap + ".0001.swgc"
    if os.path.lexists(capf):  # run-scoped: never accept a stale capsule from an earlier run
        os.remove(capf)
    rc, o = sh([g.p("tests", "m1a", "run_host.sh"), g.p("build", "cuda", "val", "host", "swangpu"), case, cap_dir],
               env={"SWG_BACKEND": "cpu", "SWG_RUN_RECORD": "swg_run.jsonl", "SWG_CAPSULE": cap, "SWG_CAPSULE_MAX": "1"},
               timeout=1800, cwd=g.root)
    lane_ok, lane_ev = cpu_lane_witness(cap_dir)
    g.check("%s.capsule.generated" % case, rc == 0 and os.path.exists(capf) and lane_ok,
            {"cpu_lane": lane_ev, "tail": tail(o, 300)})
    if not ok or rc != 0 or not lane_ok or not os.path.exists(capf):
        return finish_case(g, case, n0, m0, done)
    # the instrumented oracle reproduces the serial oracle's delivered outputs byte for byte
    same, fev = uf_parity(serial_sha.get(case, {}), fx)
    g.check("%s.fixture.reproduces_serial" % case, same, fev)
    sp = os.path.join(fx, "sp.swgsp")
    ex = CASES[case] + ["--cdcap", "99999"]
    cpu, cuda = g.p("build", "cpu"), g.p("build", "cuda")
    asan = g.p("build", "cpu-asan")
    j = lambda n: g.w("json", "%s.%s.json" % (case, n))
    # ---- V0 cpu (strict), canary 3, live P, mutants
    for tag, extra in (("v0.cpu", []), ("v0.cpu.canary3", ["--canary", "3"]), ("v0.cpu.live_p", ["--live-p"])):
        if tag.endswith("live_p") and case != "m1b_wind_cap":
            continue
        rc, o, d = run_tool(g, os.path.join(cpu, "wc_points"), [capf, sp] + ex + extra, j(tag))
        g.check("%s.%s" % (case, tag), rc == 0 and d and d["diffs"] == 0 and d["nan"] == 0 and d["uncovered"] == 0 and d["compared"] > 0,
                {k: d.get(k) for k in ("groups", "tasks", "iter", "precor", "wcap", "wcap_active", "q2", "dspher", "compared", "diffs", "nan",
                                       "uncovered")} if d else tail(o))
    for name, m, mcase, extra in V0_MUTANTS:
        if mcase != case:
            continue
        rc, o, d = run_tool(g, os.path.join(cpu, "wc_points"), [capf, sp] + ex + extra + ["--mutant", str(m)], j("v0.mutant%d" % m))
        killed = rc == 1 and d is not None and (d["diffs"] > 0 or d["nan"] > 0)
        g.mutants["V0." + name] = {"killed": killed, "rc": rc, "diffs": d and d["diffs"], "nan": d and d["nan"]}
    # ---- V2 cpu
    v2 = []
    for tag, extra in (("v2.cpu.levels", []), ("v2.cpu.resync", ["--resync"]), ("v2.cpu.serial", ["--order", "serial"]),
                       ("v2.cpu.shuffled", ["--order", "shuffled", "--seed", "7"]), ("v2.cpu.topo", ["--order", "topo"]),
                       ("v2.cpu.shuffled.canary3", ["--order", "shuffled", "--seed", "11", "--canary", "3"]),
                       ("v2.cpu.b8", ["--batch", "8"])):
        rc, o, d = run_tool(g, os.path.join(cpu, "wc_lockstep"), [capf, sp] + ex + extra, j(tag))
        v2.append((tag, rc, o, d))
    if case == "m1b_wind_cap":
        # ADDDIS: the parallel-prepared chain (default) and the serial reference fold (path 7) give the same bits
        rc, o, d = run_tool(g, os.path.join(cpu, "wc_lockstep"), [capf, sp] + ex + ["--mutant", "7"], j("v2.cpu.adddis_serial"))
        cn = (d or {}).get("counters", {})
        g.check("%s.v2.cpu.adddis_serial_path" % case, rc == 0 and d is not None and d["mismatches"] == 0 and cn.get("adddis_tasks", 0) > 0
                and cn.get("adddis_serial") == cn.get("adddis_tasks"), {"mismatches": d and d["mismatches"], "adddis_tasks": cn.get("adddis_tasks"),
                                                                       "adddis_serial": cn.get("adddis_serial")})
        dd = load(j("v2.cpu.levels"))
        g.check("%s.v2.adddis_fast_path_taken" % case, dd is not None and dd["counters"].get("adddis_serial", 1) == 0
                and dd["counters"].get("adddis_tasks", 0) > 0, {"counters": dd and {k: dd["counters"].get(k) for k in ("adddis_tasks", "adddis_serial")}})
    for name, m, mcase in V2_MUTANTS:
        if mcase != case:
            continue
        rc, o, d = run_tool(g, os.path.join(cpu, "wc_lockstep"), [capf, sp] + ex + ["--mutant", str(m)], j("v2.mutant%d" % m))
        g.mutants["V2." + name] = {"killed": rc == 1 and d is not None and d["mismatches"] > 0, "rc": rc,
                                   "first": (d or {}).get("first", [])[:1]}
    # ---- ASan/UBSan (cpu-asan): V0 + V2 free on the small decks
    if case in ("m1b_wcap_calm", "m1b_spherical"):
        aenv = {"ASAN_OPTIONS": "detect_leaks=1:abort_on_error=0:halt_on_error=1", "UBSAN_OPTIONS": "print_stacktrace=1:halt_on_error=1"}
        for tag, exe, extra in (("asan.v0", "wc_points", ["--canary", "3"]), ("asan.v2", "wc_lockstep", [])):
            rc, o, d = run_tool(g, os.path.join(asan, exe), [capf, sp] + ex + extra, j(tag), env=aenv, timeout=7200)
            bad = [ln for ln in o.splitlines() if "ERROR: AddressSanitizer" in ln or "runtime error:" in ln or "LeakSanitizer" in ln]
            g.check("%s.%s" % (case, tag), rc == 0 and not bad and d is not None, {"rc": rc, "sanitizer_reports": bad[:5]})
    # ---- GPU block: V0 cuda, V2 cuda matrix, prod emission, V0 cuda prod
    lines, tags = [], []

    def add(tag, exe, args):
        tags.append(tag)
        lines.append(" ".join(shq(x) for x in ["timeout", "1800", exe] + args + ["--json", j(tag)]))
    add("v0.cuda", os.path.join(cuda, "wc_points"), [capf, sp] + ex + ["--backend", "cuda"])
    add("v0.cuda.canary3", os.path.join(cuda, "wc_points"), [capf, sp] + ex + ["--backend", "cuda", "--canary", "3"])
    for e in ("levels", "graph", "coop", "queue"):
        for mp in ("cta", "warp") + (("hybrid",) if e == "levels" else ()):
            add("v2.cuda.%s.%s" % (e, mp), os.path.join(cuda, "wc_lockstep"), [capf, sp] + ex + ["--backend", "cuda", "--executor", e, "--mapping", mp])
    add("v2.cuda.resync", os.path.join(cuda, "wc_lockstep"), [capf, sp] + ex + ["--backend", "cuda", "--resync"])
    add("v2.cuda.levels.b8", os.path.join(cuda, "wc_lockstep"), [capf, sp] + ex + ["--backend", "cuda", "--batch", "8"])
    add("v2.cuda.queue.b8", os.path.join(cuda, "wc_lockstep"), [capf, sp] + ex + ["--backend", "cuda", "--batch", "8", "--executor", "queue"])
    add("v2.cuda.canary3", os.path.join(cuda, "wc_lockstep"), [capf, sp] + ex + ["--backend", "cuda", "--canary", "3"])
    if case == "m1b_wind_cap":
        add("v2.cuda.adddis_serial", os.path.join(cuda, "wc_lockstep"), [capf, sp] + ex + ["--backend", "cuda", "--mutant", "7"])
    pd = g.w("prod")
    add("prod.v2", os.path.join(cuda, "wc_lockstep_prod"), [capf, sp] + ex + ["--backend", "cuda"])
    add("prod.natural", os.path.join(cuda, "wc_lockstep_prod"), [capf, sp] + ex + ["--backend", "cuda", "--time"])
    add("prod.cand", os.path.join(cuda, "wc_lockstep_prod"), [capf, sp] + ex + ["--backend", "cuda", "--time", "--emit-cand",
                                                                               os.path.join(pd, case + ".prod.cand.swgsp")])
    add("strict.cand", os.path.join(cuda, "wc_lockstep"), [capf, sp] + ex + ["--backend", "cuda", "--time", "--emit-cand",
                                                                           os.path.join(pd, case + ".strict.cand.swgsp"), "--emit-ref",
                                                                           os.path.join(pd, case + ".ref.swgsp")])
    emitted = [os.path.join(pd, case + n) for n in (".prod.cand.swgsp", ".strict.cand.swgsp", ".ref.swgsp")]
    if case == "m1b_wind_cap":
        # ADDDIS A/B in BOTH profiles on the same binary: prepared chain (default) vs forced serial fold (path 7),
        # (a) per-sweep state hash of every sweep + iteration end, (b) the emitted final subsets field by field
        for prof, exe in (("strict", "wc_lockstep"), ("prod", "wc_lockstep_prod")):
            for path, extra in (("prepared", []), ("serial", ["--mutant", "7"])):
                add("adddis.cuda.%s.%s" % (prof, path), os.path.join(cuda, exe), [capf, sp] + ex + ["--backend", "cuda", "--time", "--reps", "1",
                                                                                                  "--trace-hash"] + extra)
            sc = os.path.join(pd, "%s.%s.cand.adddis_serial.swgsp" % (case, prof))
            emitted.append(sc)
            add("%s.cand.adddis_serial" % prof, os.path.join(cuda, exe), [capf, sp] + ex + ["--backend", "cuda", "--time", "--mutant", "7",
                                                                                           "--emit-cand", sc])
    rc, rcs, logs, o = g.gpu(case, lines, 3600, outputs=[j(t) for t in tags] + emitted)
    res = dict(zip(tags, zip(rcs, logs)))
    for tag in ("v0.cuda", "v0.cuda.canary3"):
        d = load(j(tag))
        g.check("%s.%s" % (case, tag), res[tag][0] == 0 and d and d["diffs"] == 0 and d["nan"] == 0 and d["uncovered"] == 0 and d["compared"] > 0,
                {k: d.get(k) for k in ("tasks", "compared", "diffs", "nan", "uncovered")} if d else tail(res[tag][1]))
    for tag in [t for t in tags if t.startswith("v2.cuda")]:
        v2.append((tag, res[tag][0], res[tag][1], load(j(tag))))
    r1 = []
    for tag, rc, o, d in v2:
        ok = rc == 0 and d is not None and d["mismatches"] == 0 and d["iterations"] == d["iterations_oracle"] and d["ac2_words"] > 0
        g.check("%s.%s" % (case, tag), ok, {k: d.get(k) for k in ("iterations", "iterations_oracle", "sweeps", "ac2_words", "ac2_mismatch",
                                                                   "compda_words", "compda_mismatch", "masked_q1", "conv_mismatch",
                                                                   "nonfinite", "uncovered", "launches")} if d else tail(o))
        if d:
            r1.append((tag, d["arena_allocations"], d["arena_late"]))
    g.check("%s.R1.one_arena_no_late" % case, bool(r1) and all(a == 1 and l == 0 for _, a, l in r1), r1)
    # ---- prod: lockstep info, swgcmp strict + prod
    d = load(j("prod.v2"))
    nat = load(j("prod.natural"))
    info = {k: d.get(k) for k in ("ac2_mismatch", "ac2_words", "compda_mismatch", "nonfinite", "uncovered", "iterations")} if d else None
    g.check("%s.prod.finite_covered_same_iterations" % case,
            d is not None and nat is not None and d["nonfinite"] == 0 and d["uncovered"] == 0 and nat["iterations"] == nat["iterations_oracle"],
            {"lockstep_vs_oracle(info)": info, "natural_iterations": nat and nat["iterations"], "oracle": nat and nat["iterations_oracle"]})
    n_or = nat["iterations_oracle"] if nat else 0
    env = {"PYTHONPATH": g.p("tools")}
    tol = g.p("tests", "tolerances", "state.freerun.proposed.json")
    for mode in ("strict", "prod"):
        cand = os.path.join(pd, "%s.%s.cand.swgsp" % (case, mode))
        outj = j("swgcmp." + mode)
        rc, o = sh(g.pin() + [sys.executable, "-m", "swgcmp", "compare", os.path.join(pd, case + ".ref.swgsp"), cand, "--mode", mode,
                              "--only", r"iter=%d\]" % n_or, "--tol", tol, "--out", outj], env=env, timeout=1800, cwd=g.root)
        doc = load(outj)
        if mode == "strict":
            g.check("%s.swgcmp.strict_cand_identical" % case, rc == 0 and doc and doc["verdict"] == "PASS" and doc["fields_compared"] > 0
                    and doc["fields_identical"] == doc["fields_compared"], {"verdict": doc and doc["verdict"], "fields": doc and doc["fields_compared"]})
        else:
            judged, reported = [], []
            for r in (doc or {}).get("results", []):
                f = r.get("field", "")
                row = {"field": f, "verdict": r.get("verdict"), "n_diff": r.get("n_diff"), "l2_rel": r.get("l2_rel"),
                       "max_rel_energetic": (r.get("max_rel_energetic") or {}).get("value"), "reasons": r.get("reasons")}
                (reported if PROD_REPORTED.search(f) else judged).append(row)
            nf = (doc or {}).get("nonfinite", {})
            ok = doc is not None and not any(r["verdict"] != "PASS" for r in judged) and any(r["field"].startswith("iter.AC2[") for r in judged) \
                and nf.get("reference", 1) == 0 and nf.get("candidate", 1) == 0
            g.check("%s.swgcmp.prod_registered_fields_pass" % case, ok,
                    {"verdict(all fields)": doc and doc["verdict"], "admission": doc and doc.get("prod_admission"),
                     "judged_not_pass": [r for r in judged if r["verdict"] != "PASS"], "ac2": [r for r in judged if r["field"].startswith("iter.AC2[")],
                     "reported_unregistered_or_comparator": reported})
    if case == "m1b_wind_cap":
        adddis_ab(g, case, cpu, capf, sp, ex, j, res, pd, env, tol)
    for p in emitted:
        if os.path.exists(p):
            os.remove(p)
    # ---- underflow-arm supplementary fixture (wind_cap only)
    if case == "m1b_wind_cap":
        uf = g.w("fixtures", "m1b_wind_cap_uf")
        ok, ev = gen_fixture(g, case, uf, UF_ENV)
        g.check("m1b_wind_cap_uf.fixture.generated", ok, ev)
        if ok:
            usp = os.path.join(uf, "sp.swgsp")
            same, uev = uf_parity(serial_sha.get(case, {}), uf)
            g.check("m1b_wind_cap_uf.fixture.reproduces_serial", same, uev)
            rc, o, d = run_tool(g, os.path.join(cpu, "wc_points"), [capf, usp] + ex, g.w("json", "m1b_wind_cap_uf.v0.cpu.json"))
            g.check("m1b_wind_cap_uf.v0.cpu.underflow_arm_witnessed",
                    rc == 0 and d and d["diffs"] == 0 and d["nan"] == 0 and d["uncovered"] == 0 and d["intgrl_underflow"] > 0,
                    {k: d.get(k) for k in ("tasks", "intgrl_underflow", "compared", "diffs", "nan")} if d else tail(o))
            rc2, rcs2, logs2, o2 = g.gpu("m1b_wind_cap_uf", [" ".join(shq(x) for x in ["timeout", "1800", os.path.join(cuda, "wc_points"), capf, usp] + ex +
                                                                         ["--backend", "cuda", "--json", g.w("json", "m1b_wind_cap_uf.v0.cuda.json")])], 2400,
                                         outputs=[g.w("json", "m1b_wind_cap_uf.v0.cuda.json")])
            d = load(g.w("json", "m1b_wind_cap_uf.v0.cuda.json"))
            g.check("m1b_wind_cap_uf.v0.cuda.underflow_arm_witnessed",
                    rcs2[0] == 0 and d and d["diffs"] == 0 and d["nan"] == 0 and d["uncovered"] == 0 and d["intgrl_underflow"] > 0,
                    {k: d.get(k) for k in ("tasks", "intgrl_underflow", "compared", "diffs", "nan")} if d else tail(logs2[0]))
            os.remove(usp)
        rm_tree_files(uf)
    # ---- timing keeps the capsule; the fixture goes now
    if os.path.exists(sp):
        os.remove(sp)
    return finish_case(g, case, n0, m0, done)


OUT_EXT = (".hot", ".mat", ".tab", ".spc")


def output_set(d):
    """sha256 of the delivered outputs (.hot/.mat/.tab/.spc) of one run directory."""
    if not os.path.isdir(d):
        return {}
    return {fn: sha256(os.path.join(d, fn)) for fn in sorted(os.listdir(d)) if fn.endswith(OUT_EXT) and os.path.isfile(os.path.join(d, fn))}


def uf_parity(expected, rundir):
    """Exact output set: the expected set is non-empty and the run delivered exactly it, byte for byte (a missing,
    extra or differing file fails; an empty intersection can never pass)."""
    actual = output_set(rundir)
    missing = sorted(set(expected) - set(actual))
    extra = sorted(set(actual) - set(expected))
    differ = sorted(fn for fn in set(expected) & set(actual) if expected[fn] != actual[fn])
    ok = bool(expected) and not missing and not extra and not differ
    return ok, {"expected": sorted(expected), "identical": sorted(set(expected) & set(actual) - set(differ)), "missing": missing,
                "extra": extra, "differ": differ}


def selftests(g):
    """Fail-first self-tests of the gate's own evidence handling (no GPU, no oracle): run before anything else."""
    d = g.w("selftest")
    os.makedirs(d, exist_ok=True)
    for n in os.listdir(d):
        os.remove(os.path.join(d, n))
    fake_fail = os.path.join(d, "wrapper_rc124.sh")  # lock timeout before the job starts
    fake_late = os.path.join(d, "wrapper_run_then_rc124.sh")  # job ran (partly), wrapper then reports a timeout
    fake_ok = os.path.join(d, "wrapper_ok.sh")  # positive control: runs the job
    for path, body in ((fake_fail, "exit 124\n"), (fake_late, 'while [ "$1" != "--" ]; do shift; done; shift; "$@"; exit 124\n'),
                       (fake_ok, 'while [ "$1" != "--" ]; do shift; done; shift; exec "$@"\n')):
        with open(path, "w") as f:
            f.write("#!/bin/bash\n" + body)
        os.chmod(path, 0o755)
    name, outj = "selftest_job", os.path.join(d, "selftest_job.json")
    gdir = g.w("gpu")

    def plant_stale():  # evidence of an earlier, successful run of the same job name
        with open(os.path.join(gdir, name + ".rc"), "w") as f:
            f.write("0 0\n1 0\n")
        for i in range(2):
            with open(os.path.join(gdir, "%s.%03d.log" % (name, i)), "w") as f:
                f.write("old success\n")
        with open(outj, "w") as f:
            json.dump({"diffs": 0, "nan": 0, "uncovered": 0, "compared": 1}, f)
    lines = ["echo fresh", "false"]
    res = {}
    for tag, wr in (("rc124_before_start", fake_fail), ("rc124_after_job", fake_late)):
        plant_stale()
        rc, rcs, logs, _ = g.gpu(name, lines, 60, outputs=[outj], wrapper=wr, record=False)
        stale = [x for x in logs if "old success" in x]
        # what a case check consumes: child rc 0 AND its JSON
        accepted = rcs[0] == 0 and load(outj) is not None
        res[tag] = {"wrapper_rc": rc, "child_rcs": rcs, "stale_logs": len(stale), "stale_json_present": os.path.exists(outj),
                    "refused": rc == 124 and all(r != 0 for r in rcs) and not stale and not accepted}
    plant_stale()
    rc, rcs, logs, _ = g.gpu(name, lines, 60, outputs=[outj], wrapper=fake_ok, record=False)
    res["positive_control"] = {"wrapper_rc": rc, "child_rcs": rcs, "logs": logs,
                               "accepted": rc == 0 and rcs == [0, 1] and logs[0] == "fresh\n" and not os.path.exists(outj)}
    g.check("selftest.gpu_wrapper_rc124_refused", res["rc124_before_start"]["refused"] and res["rc124_after_job"]["refused"]
            and res["positive_control"]["accepted"], res)
    for n in [name + ".rc", name + ".sh"] + ["%s.%03d.log" % (name, i) for i in range(2)]:
        if os.path.exists(os.path.join(gdir, n)):
            os.remove(os.path.join(gdir, n))
    # exact output set of the underflow fixture: missing / extra / differing / empty -> refused; exact -> accepted
    ref = os.path.join(d, "ref")
    os.makedirs(ref, exist_ok=True)
    for fn, body in (("a.tab", "A\n"), ("b.spc", "B\n"), ("c.hot", "C\n")):
        with open(os.path.join(ref, fn), "w") as f:
            f.write(body)
    expected = {fn: sha256(os.path.join(ref, fn)) for fn in sorted(os.listdir(ref))}
    pr = {}
    for tag, files, exp in (("exact", {"a.tab": "A\n", "b.spc": "B\n", "c.hot": "C\n"}, expected),
                            ("one_missing", {"a.tab": "A\n", "c.hot": "C\n"}, expected),
                            ("all_missing", {}, expected),
                            ("extra_output", {"a.tab": "A\n", "b.spc": "B\n", "c.hot": "C\n", "d.mat": "D\n"}, expected),
                            ("differs", {"a.tab": "A\n", "b.spc": "X\n", "c.hot": "C\n"}, expected),
                            ("empty_expected", {"a.tab": "A\n"}, {})):
        rd = os.path.join(d, "run_" + tag)
        os.makedirs(rd, exist_ok=True)
        for fn, body in files.items():
            with open(os.path.join(rd, fn), "w") as f:
                f.write(body)
        ok, ev = uf_parity(exp, rd)
        pr[tag] = {"accepted": ok, "evidence": ev}
        rm_tree_files(rd)
    rm_tree_files(ref)
    g.check("selftest.underflow_exact_output_set", pr["exact"]["accepted"] and not any(pr[t]["accepted"] for t in pr if t != "exact"), pr)
    for n in os.listdir(d):
        os.remove(os.path.join(d, n))
    os.rmdir(d)


def adddis_ab(g, case, cpu, capf, sp, ex, j, res, pd, env, tol):
    """ADDDIS prepared chain == forced serial fold, bit for bit, in strict AND prod, on cpu AND cuda.

    (a) wc_lockstep --trace-hash: one hash of the materialized AC2 + every COMPDA column after every sweep and every
        iteration end (natural stop); identical traces, iterations and convergence, prepared run never folds serially,
        forced run folds every ADDDIS task serially, both runs the same ADDDIS task count.
    (b) cuda: the emitted final subsets (iterations n-1, n) compared field by field (swgcmp, strict mode, all fields)."""
    for prof, exe in (("strict", "wc_lockstep"), ("prod", "wc_lockstep_prod")):
        for path, extra in (("prepared", []), ("serial", ["--mutant", "7"])):
            tag = "adddis.cpu.%s.%s" % (prof, path)
            rc, o, d = run_tool(g, os.path.join(cpu, exe), [capf, sp] + ex + ["--time", "--reps", "1", "--trace-hash"] + extra, j(tag), timeout=3600)
            res[tag] = (rc, o)
        for be in ("cpu", "cuda"):
            ta, ts = "adddis.%s.%s.prepared" % (be, prof), "adddis.%s.%s.serial" % (be, prof)
            da, ds = load(j(ta)), load(j(ts))
            ra, rs = res.get(ta, (-1, ""))[0], res.get(ts, (-1, ""))[0]
            ca, cs = (da or {}).get("counters", {}), (ds or {}).get("counters", {})
            ok = (ra == 0 and rs == 0 and da is not None and ds is not None and da["trace_points"] > 0 and da["trace"] == ds["trace"]
                  and da["trace_points"] == ds["trace_points"] and da["iterations"] == ds["iterations"] and da["accur"] == ds["accur"]
                  and da["nonfinite"] == 0 and ds["nonfinite"] == 0 and da["uncovered"] == 0 and ds["uncovered"] == 0
                  and ca.get("adddis_tasks", 0) > 0 and ca.get("adddis_serial", -1) == 0
                  and cs.get("adddis_serial") == cs.get("adddis_tasks") == ca.get("adddis_tasks"))
            first = None
            if da and ds:
                first = next((i for i, (x, y) in enumerate(zip(da["trace"], ds["trace"])) if x != y), None)
            g.check("%s.adddis.%s.%s.prepared_eq_serial_trace" % (case, be, prof), ok,
                    {"rc": [ra, rs], "trace_points": [da and da["trace_points"], ds and ds["trace_points"]], "first_differing_point": first,
                     "iterations": [da and da["iterations"], ds and ds["iterations"]],
                     "adddis_tasks": [ca.get("adddis_tasks"), cs.get("adddis_tasks")], "adddis_serial": [ca.get("adddis_serial"), cs.get("adddis_serial")],
                     "trace_tail": [da and da["trace"][-1:], ds and ds["trace"][-1:]]})
        # (b) field by field on the emitted final subsets (cuda): prepared (prof.cand) vs forced serial
        a = os.path.join(pd, "%s.%s.cand.swgsp" % (case, prof))
        b = os.path.join(pd, "%s.%s.cand.adddis_serial.swgsp" % (case, prof))
        outj = j("adddis.swgcmp.%s" % prof)
        if os.path.lexists(outj):
            os.remove(outj)
        rcc, o = (sh(g.pin() + [sys.executable, "-m", "swgcmp", "compare", a, b, "--mode", "strict", "--tol", tol, "--out", outj], env=env,
                     timeout=1800, cwd=g.root) if os.path.exists(a) and os.path.exists(b) else (-1, "subset missing"))
        doc = load(outj)
        sa = sha256(a) if os.path.exists(a) else None
        sb = sha256(b) if os.path.exists(b) else None
        rser = res.get("%s.cand.adddis_serial" % prof, (-1, ""))[0]
        dser = load(j("%s.cand.adddis_serial" % prof))
        nf = (doc or {}).get("nonfinite", {})
        g.check("%s.adddis.cuda.%s.prepared_eq_serial_fields" % (case, prof),
                rcc == 0 and rser == 0 and doc is not None and doc["verdict"] == "PASS" and doc["fields_compared"] > 0
                and doc["fields_identical"] == doc["fields_compared"] and nf.get("reference", 1) == 0 and nf.get("candidate", 1) == 0
                and dser is not None and dser["counters"].get("adddis_serial") == dser["counters"].get("adddis_tasks", 0) > 0,
                {"swgcmp_rc": rcc, "verdict": doc and doc["verdict"], "fields_compared": doc and doc["fields_compared"],
                 "fields_identical": doc and doc["fields_identical"], "bytes_equal": sa is not None and sa == sb,
                 "serial_counters": dser and {k: dser["counters"].get(k) for k in ("adddis_tasks", "adddis_serial")}, "tail": tail(o, 300) if rcc else ""})


def rm_tree_files(d):
    """Delete the files of one known run directory (exact path, depth 1) and the directory itself."""
    if not os.path.isdir(d):
        return
    for n in os.listdir(d):
        p = os.path.join(d, n)
        if os.path.isfile(p) or os.path.islink(p):
            os.remove(p)
    try:
        os.rmdir(d)
    except OSError:
        pass


def finish_case(g, case, n0, m0, done):
    rec = {"commit": g.commit, "checks": g.checks[n0:], "mutants": {k: v for k, v in g.mutants.items() if m0.get(k) != v}}
    with open(done, "w") as f:
        json.dump(rec, f, indent=1)
    return rec


def serial_outputs(g):
    """sha256 of the serial oracle's delivered outputs per case (the instrumented fixture must reproduce them)."""
    res = {}
    for case in CASES:
        rd = g.w("runs", case)
        e = {"SWG_CPUS": g.cpus.split(",")[0]}
        rc, o = sh(g.pin(e["SWG_CPUS"]) + [g.p("scripts", "run_case.sh"), case, "serial", rd], env=e, timeout=1800, cwd=g.root)
        if rc != 0:
            g.check("%s.serial_oracle.run" % case, False, tail(o))
            continue
        res[case] = output_set(rd)
        rm_tree_files(rd)
    return res


def sass_ptxas(g):
    cuda = g.p("build", "cuda")
    ev, ok = {}, True
    for exe in ("wc_lockstep", "wc_lockstep_prod", "wc_points_prod"):
        rc, o = sh(["cuobjdump", "--dump-sass", os.path.join(cuda, exe)], timeout=600)
        fp64 = [ln.strip() for ln in o.splitlines() if FP64_RE.search(ln)]
        rcp, op = sh(["cuobjdump", "--list-ptx", os.path.join(cuda, exe)], timeout=600)
        nptx = len([ln for ln in op.splitlines() if ".ptx" in ln])
        ev[exe] = {"sass_lines": len(o.splitlines()), "fp64_instructions": len(fp64), "ptx_entries": nptx}
        if exe.endswith("_prod"):
            ok = ok and rc == 0 and len(o.splitlines()) > 1000 and not fp64
        ok = ok and nptx == 0
    g.check("prod.sass_zero_fp64_zero_ptx", ok, ev)
    # ptxas -v of the slice's CUDA object, strict and prod flags (same compile line as the build + -Xptxas -v)
    tab, ok = {}, True
    for lib in ("swgwindcap", "swgwindcap_prod"):
        obj = "CMakeFiles/%s.dir/src/point/windcap_exec_cuda.cu.o" % lib
        rc, cmd = sh(["ninja", "-C", cuda, "-t", "commands", obj], timeout=120)
        line = cmd.strip().splitlines()[-1] if rc == 0 and cmd.strip() else ""
        line = re.sub(r"-o \S+windcap_exec_cuda\.cu\.o", "-o " + shq(g.w("timing", lib + ".ptxas.o")), line)
        line = re.sub(r"-MD -MT \S+ -MF \S+", "", line)
        rc, o = sh(g.pin() + ["bash", "-c", line + " -Xptxas -v"], timeout=3600, cwd=cuda)
        kern, cur = [], None
        for ln in o.splitlines():
            m = re.search(r"Compiling entry function '(\S+)'", ln)
            if m:
                cur = {"entry": m.group(1)}
                kern.append(cur)
            m = re.search(r"(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads", ln)
            if m and cur is not None:
                cur.update(stack=int(m.group(1)), spill_st=int(m.group(2)), spill_ld=int(m.group(3)))
            m = re.search(r"Used (\d+) registers", ln)
            if m and cur is not None:
                cur["regs"] = int(m.group(1))
        dm = sh(["c++filt"] + [k["entry"] for k in kern], timeout=60)[1].splitlines() if kern else []
        for k, n in zip(kern, dm):
            k["entry"] = re.sub(r"WindCapPointFn<[^()]*>", "WindCapPointFn<..>", n)[:160]
        tab[lib] = kern
        ok = ok and rc == 0 and len(kern) >= 10 and all(k.get("stack") == 0 and k.get("spill_st") == 0 and k.get("spill_ld") == 0 for k in kern)
        p = g.w("timing", lib + ".ptxas.o")
        if os.path.exists(p):
            os.remove(p)
    with open(g.w("ptxas_spills.json"), "w") as f:
        json.dump(tab, f, indent=1)
    g.check("ptxas.zero_spills_zero_stack", ok, {lib: "%d kernels, regs %s" % (len(k), sorted({x.get("regs") for x in k})) for lib, k in tab.items()})


def timing(g):
    """Paired strict/prod timings (ABAB, 2 rounds x reps 5), B=1/B=8, levels/queue, all decks, one lock acquisition."""
    cuda = g.p("build", "cuda")
    lines, keys = [], []
    for rnd in range(2):
        for case in CASES:
            capf = g.w("capsules", case + ".0001.swgc")
            for b in (1, 8):
                for e in ("levels", "queue"):
                    for v in ("strict", "prod"):
                        exe = os.path.join(cuda, "wc_lockstep" + ("_prod" if v == "prod" else ""))
                        jp = g.w("timing", "%s.%s.b%d.%s.r%d.json" % (case, e, b, v, rnd))
                        keys.append((case, e, b, v, rnd, jp))
                        # timing mode needs no fixture ("-"): natural stop of the solve
                        lines.append(" ".join(shq(x) for x in ["taskset", "-c", g.tcpu, "timeout", "900", exe, capf, "-"] +
                                              CASES[case] + ["--cdcap", "99999", "--backend", "cuda", "--executor", e, "--batch", str(b), "--time",
                                                             "--reps", "5", "--json", jp]))
    rc, rcs, logs, o = g.gpu("timing", lines, 3600, outputs=[k[-1] for k in keys])
    res = {}
    for (case, e, b, v, rnd, jp), r in zip(keys, rcs):
        d = load(jp)
        k = "%s|%s|B%d|%s" % (case, e, b, v)
        if d and r == 0:
            res.setdefault(k, []).append({"best_s": d["t_solve_best"], "mean_s": d["t_solve_mean"], "iterations": d["iterations"],
                                          "create_s": d["t_create"], "launches": d["launches"]})
    rows = []
    for case in CASES:
        for b in (1, 8):
            for e in ("levels", "queue"):
                s, p = res.get("%s|%s|B%d|strict" % (case, e, b)), res.get("%s|%s|B%d|prod" % (case, e, b))
                if not s or not p:
                    continue
                sb, pb = min(x["best_s"] for x in s), min(x["best_s"] for x in p)
                it = s[0]["iterations"]
                rows.append({"case": case, "executor": e, "batch": b, "iterations": it, "strict_ms_per_it": round(1e3 * sb / it, 4),
                             "prod_ms_per_it": round(1e3 * pb / it, 4), "strict_over_prod": round(sb / pb, 3),
                             "strict_ms_per_case_it": round(1e3 * sb / it / b, 4), "prod_ms_per_case_it": round(1e3 * pb / it / b, 4)})
    doc = {"label": "[M] measured", "commit": g.commit, "dirty": g.dirty, "gpu_lock": "scripts/gpu_run.sh (machine-wide lock)",
           "cpu": g.tcpu, "method": "wc_lockstep --time --reps 5 (best of 5 solves, natural stop), strict/prod alternated, 2 rounds; best over rounds",
           "rows": rows, "raw": res, "gpu_run_tail": tail(o, 600)}
    with open(g.w("timing_m1b_windcap.json"), "w") as f:
        json.dump(doc, f, indent=1)
    g.check("timing.paired_strict_prod_recorded", len(rows) == 2 * 2 * len(CASES) and all(r == 0 for r in rcs),
            {"rows": len(rows), "failed_runs": sum(1 for r in rcs if r != 0)})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--skip", default="", help="steps to skip (build,cases,sass,timing): the gate then cannot pass")
    ap.add_argument("--fresh", action="store_true", help="ignore finished-case records of an earlier run")
    ap.add_argument("--selftest-only", action="store_true", help="run only the gate's own self-tests (exit 0 iff they pass)")
    a = ap.parse_args()
    root = os.path.realpath(a.root)
    out = os.path.realpath(a.out or os.path.join(os.environ["SWG_DATA"], LANE))
    for sub in ("fixtures", "runs", "capsules", "gpu", "json", "prod", "timing"):
        os.makedirs(os.path.join(out, sub), exist_ok=True)
    g = Gate(root, out)
    skip = set(x for x in a.skip.split(",") if x)
    g.commit = sh(["git", "-C", root, "rev-parse", "HEAD"])[1].strip()
    st = sh(["git", "-C", root, "status", "--porcelain", "--untracked-files=normal"])[1]
    g.dirty = bool(st.strip())
    t0 = time.time()
    selftests(g)
    if a.selftest_only:
        print(json.dumps(g.checks, indent=1))
        return 0 if all(c["pass"] for c in g.checks) else 1
    # pristine SWAN 41.51 sources (not in git): link $SWG_EXTERNAL (precedent: gate_m0_oracle.sh) or fetch; pins verified
    ext = g.p("external")
    if not os.path.isdir(os.path.join(ext, "swan4151", "swan4151")):
        if os.environ.get("SWG_EXTERNAL") and not os.path.lexists(ext):
            os.symlink(os.environ["SWG_EXTERNAL"], ext)
        else:
            sh([g.p("scripts", "fetch_swan.sh")], timeout=1800, cwd=root)
    pins, bad = {}, []
    for line in open(g.p("oracle", "SHA256SUMS")):
        if line.strip():
            h, n = line.split()
            for cand in (os.path.join(ext, "dl", n), os.path.join(ext, "docs", n)):
                if os.path.exists(cand):
                    pins[n] = sha256(cand) == h
                    break
            else:
                pins[n] = False
    if not g.check("external.pristine_pins_verified", all(pins.values()) and os.path.isdir(os.path.join(ext, "swan4151", "swan4151")),
                   {"linked": os.path.islink(ext), "pins": pins}):
        return finish(g, t0, skip)
    if "build" not in skip and not build(g):
        return finish(g, t0, skip)
    if "build" not in skip:
        o_res = {}
        for v in ("serial", "inst"):
            rc, o = sh(g.pin() + [g.p("scripts", "build_oracle.sh"), v], timeout=1800, cwd=root)
            o_res[v] = {"rc": rc, "tail": tail(o, 200) if rc else ""}
        g.check("oracle.serial_inst_built", all(x["rc"] == 0 for x in o_res.values()), o_res)
    pin = ""
    for line in open(g.p("cmake", "oracle_pin.txt")):
        if line.startswith("exe_sha256:"):
            pin = line.split(":", 1)[1].strip()
    ser = g.p("oracle", "build", "serial", "swan.exe")
    have = os.path.exists(ser) and sha256(ser)
    if not g.check("oracle.serial_exe_is_the_pinned_reference", bool(pin) and have == pin, {"pin": pin, "built": have}):
        return finish(g, t0, skip)
    if "cases" not in skip:
        ser = serial_outputs(g)
        for case in CASES:
            case_block(g, case, ser, resume=not a.fresh)
        caps = [g.w("capsules", c + ".0001.swgc") for c in ("m1b_wind_cap", "m1b_wcap_calm", "m1b_spherical")]
        if all(os.path.exists(c) for c in caps):
            rc, o = sh(g.pin() + [g.p("build", "cpu", "wc_admit")] + caps + ["--json", g.w("json", "admit.json")], timeout=600, cwd=root)
            d = load(g.w("json", "admit.json"))
            g.check("admission.release_negative_probes", rc == 0 and d and d["wrong"] == 0 and d["probes"] >= 20,
                    {"probes": d and d["probes"], "wrong": d and d["wrong"], "refused": d and [r["probe"] for r in d["rows"] if not r["admitted"]]})
        else:
            g.check("admission.release_negative_probes", False, "capsules missing (resumed cases need their capsules: run with --fresh)")
    if "sass" not in skip:
        sass_ptxas(g)
    if "timing" not in skip:
        timing(g)
    return finish(g, t0, skip)


def finish(g, t0, skip):
    # scrub: fixtures, run directories, capsules and savepoint subsets go; gate.json, json/, gpu/ logs and timing stay
    for sub in ("fixtures", "runs", "capsules"):
        d = g.w(sub)
        for n in os.listdir(d):
            p = os.path.join(d, n)
            if os.path.isdir(p):
                rm_tree_files(p)
            else:
                os.remove(p)
    for n in os.listdir(g.w("prod")):
        if n.endswith(".swgsp"):
            os.remove(g.w("prod", n))
    checks_ok = all(c["pass"] for c in g.checks)
    killed = sum(1 for v in g.mutants.values() if v["killed"])
    required = len(V0_MUTANTS) + len(V2_MUTANTS)
    complete = not skip and len(g.mutants) == required
    res = {"lane": LANE, "gate": "scripts/gate_m1b_windcap.sh", "commit": g.commit, "dirty": g.dirty, "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "pass": checks_ok and killed == required and complete and not g.dirty, "complete": complete, "skipped": sorted(skip),
           "checks_total": len(g.checks), "checks_passed": sum(1 for c in g.checks if c["pass"]), "mutants_required": required,
           "mutants_killed": killed, "mutants": g.mutants, "seconds": round(time.time() - t0, 1), "checks": g.checks}
    with open(g.w("gate.json"), "w") as f:
        json.dump(res, f, indent=1)
    print("[gate] %s: %d/%d checks, %d/%d mutants killed, complete=%s, dirty=%s -> %s (%.0f s)" %
          ("PASS" if res["pass"] else "FAIL", res["checks_passed"], res["checks_total"], killed, required, complete, g.dirty, g.w("gate.json"),
           res["seconds"]), flush=True)
    return 0 if res["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
