#!/usr/bin/env python3
"""Gate of lane m1b-coastal-core — see dev-record "Full Validation Ladder".

Everything is rebuilt and regenerated from this checkout: libswg presets (cpu, cuda, cpu-asan), the serial and inst
oracle variants, the serial runs and SWG_SP_SRCPHASE=1 fixtures of tests/cases/m1b_sbot and m1b_surf, the capsules.
Every comparison against the oracle is bitwise / bytewise (strict); the prod DSO is measured with tools/swgcmp and
reported (the F1 table of lane m1b-tolerances is not ratified yet: its deltas are evidence, not a pass condition).
Per case: generate -> check -> delete (only JSONs and logs stay); a finished case is resumed from its record.

  gate_m1b_coastal.py --root <checkout> [--out DIR] [--skip a,b] [--keep] [--fresh]
Skippable steps (development only; a gate with a skipped step is not complete and does not pass):
  build, asan, transport, audit
"""
import argparse
import datetime
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time

LANE = "m1b-coastal-core"


def host(var):
    v = os.environ.get(var, "")
    if not v:
        sys.exit("gate_m1b_coastal.py: %s is not set — run scripts/gate_m1b_coastal.sh (it sources scripts/host.sh)" % var)
    return v


DATA = os.path.join(host("SWG_DATA"), "")
CPUS = host("SWG_CPUS")
PIN = ["nice", "-n", "19", "taskset", "-c", CPUS]
ORACLE_SHA = "bbd80445984023a905c26d6f2c684ad087bd3afe2ff33cab4f0aeef397c7302f"

# Savepoint selections of the fixtures (SWG_SP_* without the prefix) and the matching V0 selection
CASES = {
    "m1b_sbot": {"sp": {"EVERY": "37,1", "PT_ITERS": "all"}, "select": "37,1,1:99", "points": None},
    "m1b_surf": {"sp": {"EVERY": "37,1", "PT_ITERS": "1:3", "POINTS": "57,5;57,1;57,31"}, "select": "37,1,1:3",
                 "points": "57,5;57,1;57,31"},
}
SP_COMMON = {"SRCPHASE": "1", "PT_SWEEPS": "all", "ITERSTATE": "all", "SWEEPSTATE": "all", "VISIT": "all"}
# Pre-registered V0 mutants (CParams::mutant) and session mutants (SWG_M1A_MUTANT) with their applicability:
# an arm a deck never executes cannot kill its mutant there; each mutant must be killed on every deck it applies to.
V0_MUTANTS = {"1": "sbot", "2": "surf", "3": "surf", "4": "limiter"}  # value: the deck property it needs
SESSION_MUTANTS = {"sbot": "sbot", "qb": "surf", "surf": "surf", "nolim": "limiter", "stop": "any"}
# Pre-registered branch witnesses (cpu V0 WitnessLane, union over both decks; > 0 each)
ARMS = ["emax_rescale", "emax_no_rescale", "qb_zero", "qb_partial", "qb_one", "surf_none", "surf_bb_lt1", "surf_bb_ge1",
        "sbot_on", "sbot_off", "snl_positive", "snl_negative", "snl_floor", "snl_not_percir", "limit_up", "limit_down",
        "etot_zero", "etot_positive"]
TRANSPORT_DECKS = ["m1a_refrac", "m1a_harin_sordup"]  # transport slice through the same session: unchanged


def sh(cmd, env=None, timeout=3600, cwd=None):
    e = dict(os.environ)
    e["LC_ALL"] = "C"
    if env:
        e.update(env)
    try:
        p = subprocess.run(cmd, env=e, cwd=cwd, timeout=timeout, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        return p.returncode, p.stdout.decode("utf-8", "replace")
    except subprocess.TimeoutExpired as x:
        return 124, "TIMEOUT after %ss: %s" % (timeout, (x.stdout or b"").decode("utf-8", "replace")[-2000:])


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load(path):
    try:
        return json.load(open(path))
    except Exception:
        return None


def tail(s, n=600):
    return s.strip()[-n:]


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
    return "'" + str(s).replace("'", "'\\''") + "'"


def rmtree_exact(path, under):
    """Delete one scratch directory by exact path, only below the gate's work dir."""
    path = os.path.abspath(path)
    if not path.startswith(os.path.abspath(under) + os.sep):
        raise RuntimeError("refusing to delete outside the work dir: " + path)
    if os.path.isdir(path):
        shutil.rmtree(path)
    elif os.path.exists(path):
        os.remove(path)


class Gate:
    def __init__(self, root, out):
        self.root, self.out = root, out
        self.work = os.path.join(out, "gate_work")
        self.checks, self.mutants, self.numbers = {}, {}, {}
        self.skipped = []

    def check(self, name, ok, evidence=None):
        self.checks[name] = {"pass": bool(ok), "evidence": evidence}
        print("[gate] %-62s %s" % (name, "PASS" if ok else "FAIL"), flush=True)
        return bool(ok)

    def mutant(self, name, killed, evidence=None):
        self.mutants[name] = {"killed": bool(killed), "evidence": evidence}
        print("[gate] mutant %-55s %s" % (name, "KILLED" if killed else "SURVIVED (gate is blind)"), flush=True)
        return bool(killed)

    def p(self, *parts):
        return os.path.join(self.root, *parts)

    def w(self, *parts):
        return os.path.join(self.work, *parts)

    def gpu(self, name, jobs, timeout=3000):
        """One GPU lock hold for a list of jobs (tag, argv, env); each job under its own `timeout`."""
        d = self.w("gpu")
        os.makedirs(d, exist_ok=True)
        lines = ["set -u", "export LC_ALL=C", "cd %s" % shq(self.root)]
        for tag, argv, env, tmo in jobs:
            envs = " ".join("%s=%s" % (k, shq(v)) for k, v in (env or {}).items())
            lines.append("( env %s timeout %d %s > %s 2>&1; echo $? > %s )" % (
                envs, tmo, " ".join(shq(a) for a in argv), shq(os.path.join(d, tag + ".out")), shq(os.path.join(d, tag + ".rc"))))
        for tag, _, _, _ in jobs:  # never read a result of an earlier run (a job that never starts must read as failed)
            for ext in (".rc", ".out"):
                if os.path.exists(os.path.join(d, tag + ext)):
                    os.remove(os.path.join(d, tag + ext))
        script = os.path.join(d, name + ".sh")
        with open(script, "w") as f:
            f.write("\n".join(lines) + "\n")
        rc, o = sh(PIN + [self.p("scripts", "gpu_run.sh"), "--label", LANE, "--timeout", str(timeout), "--wait", "7200", "--", "bash", script],
                   timeout=timeout + 7400)
        res = {}
        for tag, _, _, _ in jobs:
            try:
                jrc = int(open(os.path.join(d, tag + ".rc")).read().strip())
            except Exception:
                jrc = None
            try:
                out = open(os.path.join(d, tag + ".out"), errors="replace").read()
            except Exception:
                out = ""
            res[tag] = (jrc, out)
        return rc, o, res


# ---- strict mutant scoring (Block-1 r1 Class A) ------------------------------------------------------------------
# A mutant counts as KILLED only when its run COMPLETED and the comparator IDENTIFIED a physics mismatch over a
# non-zero number of compared words with the mutant witnessed as active. Setup failure (rc 2, missing/foreign
# evidence), lock failure (rc None), timeout (rc 124), signal / crash (rc >= 128 or < 0), sanitizer output, an
# empty comparison or a structural comparator problem never count as a kill: they leave the mutant SURVIVED.
SESSION_CMUT = {"sbot": 1, "qb": 2, "surf": 3, "nolim": 4, "stop": 0}  # coastal_model.h kCMut* (stop: PNUMS(4) arm)
_PHYS_PROBLEM = (re.compile(r"^\S+ differs \(\d+ vs \d+ bytes\)$"), re.compile(r"^PRINT differs at line \d+: "),
                 re.compile(r"^PRINT differs in length: \d+ vs \d+ lines$"))
_CRASH_MARKERS = ("AddressSanitizer", "LeakSanitizer", "runtime error:", "Segmentation fault", "core dumped", "TIMEOUT after",
                  "terminate called", "Aborted")


def score_v0_mutant(rc, out, j, mutant, backend="cuda", wrapper_rc=0):
    """(killed, reason) for one V0 mutant run of coastal_points (exit 1 = completed with mismatches, JSON written)."""
    if wrapper_rc != 0:
        return False, "GPU lock wrapper exit %s: the hold did not complete cleanly" % wrapper_rc
    if rc is None:
        return False, "no exit status (job never ran: GPU lock / setup failure)"
    if rc != 1:
        return False, "exit %s is not the comparator's completed-mismatch status 1 (2 setup, 124 timeout, >=128 signal)" % rc
    bad = [m for m in _CRASH_MARKERS if m in (out or "")]
    if bad:
        return False, "crash/timeout markers in the output: %s" % bad
    if not isinstance(j, dict):
        return False, "no JSON report: the run did not complete its comparison"
    if j.get("backend") != backend or str(j.get("mutant")) != str(mutant):
        return False, "report is not this mutant's run (backend %r mutant %r)" % (j.get("backend"), j.get("mutant"))
    if j.get("group_census") != "exact" or not (j.get("tasks") or 0) > 0 or not (j.get("values") or 0) > 0:
        return False, "empty or partial comparison (tasks %r values %r census %r)" % (j.get("tasks"), j.get("values"), j.get("group_census"))
    if not (j.get("mismatches") or 0) > 0:
        return False, "comparator found no physics mismatch (mismatches %r)" % j.get("mismatches")
    return True, "completed: %d of %d compared words differ" % (j["mismatches"], j["values"])


def score_session_mutant(run_rc, run_out, cmp_rc, cj, rr, mutant, wrapper_rc=0):
    """(killed, reason) for one hosted session mutant: the run completed on cuda with the mutant hook active and
    cmp_run found only byte differences of compared output files (no missing/extra file, no witness problem)."""
    if wrapper_rc != 0:
        return False, "GPU lock wrapper exit %s: the hold did not complete cleanly" % wrapper_rc
    if run_rc is None:
        return False, "no exit status (job never ran: GPU lock / setup failure)"
    if run_rc != 0:
        return False, "hosted run exit %s (2 setup, 124 timeout, >=128 signal): not a completed run" % run_rc
    bad = [m for m in _CRASH_MARKERS if m in (run_out or "")]
    if bad:
        return False, "crash/timeout markers in the output: %s" % bad
    if cmp_rc != 1 or not isinstance(cj, dict):
        return False, "comparator exit %s / no comparator JSON: no identified mismatch" % cmp_rc
    s = (rr or {}).get("solve") or {}
    if (cj.get("dispatches") or 0) < 1 or any(b != "cuda" for b in cj.get("backends") or [None]):
        return False, "no cuda dispatch witnessed (%r)" % cj.get("backends")
    if any(h != ["mutant-" + mutant] for h in cj.get("test_hooks") or [None]):
        return False, "mutant hook not witnessed on every dispatch (%r)" % cj.get("test_hooks")
    if s.get("slice") != "coastal" or (s.get("coastal") or {}).get("mutant") != SESSION_CMUT[mutant]:
        return False, "run record: slice %r coastal.mutant %r, wanted coastal / %r" % (s.get("slice"), (s.get("coastal") or {}).get("mutant"), SESSION_CMUT[mutant])
    files = cj.get("files") or {}
    diff = [n for n, v in files.items() if v == "DIFFERENT"]
    other = [n for n, v in files.items() if v not in ("identical", "DIFFERENT")]
    probs = cj.get("problems") or []
    nonphys = [p for p in probs if not any(r.match(p) for r in _PHYS_PROBLEM)]
    if other or nonphys:
        return False, "structural comparator problems (missing %r, %r)" % (other, nonphys[:4])
    if not files or not diff:
        return False, "no compared output file differs (%d compared)" % len(files)
    return True, "completed on cuda: %d of %d compared output files differ (%s)" % (len(diff), len(files), ",".join(sorted(diff)))


def mutant_scorer_self_test():
    """Fail-first proof: synthetic setup / timeout / signal / empty / structural outcomes are REJECTED, the genuine
    completed-mismatch outcome is accepted; the pre-r1 predicate (rc not in (0, None)) is shown to accept them."""
    good = {"backend": "cuda", "mutant": 1, "group_census": "exact", "tasks": 528, "values": 12495428, "mismatches": 42}
    v0_cases = {
        "rc2_setup": (2, "backend cuda is not available", None),
        "rc2_setup_stale_json": (2, "", good),
        "rc124_timeout": (124, "TIMEOUT after 1800s: ", good),
        "rc139_segfault": (139, "", good),
        "rc_neg11_signal": (-11, "", good),
        "rc_none_lock": (None, "", good),
        "rc1_no_json": (1, "coastal replay: last group incomplete", None),
        "rc1_structural_zero_mismatch": (1, "", {**good, "mismatches": 0}),
        "rc1_zero_compared": (1, "", {**good, "values": 0, "tasks": 0}),
        "rc1_foreign_mutant": (1, "", {**good, "mutant": 0}),
        "rc1_asan": (1, "ERROR: AddressSanitizer: heap-buffer-overflow", good),
    }
    res, legacy = {}, {}
    for k, (rc, out, j) in v0_cases.items():
        res["v0:" + k] = score_v0_mutant(rc, out, j, 1)
        legacy["v0:" + k] = rc not in (0, None)
    res["v0:wrapper_rc124_lock_timeout"] = score_v0_mutant(1, "", good, 1, wrapper_rc=124)
    res["session:wrapper_rc2_lock_error"] = score_session_mutant(0, "", 1, {"dispatches": 1}, {}, "sbot", wrapper_rc=2)
    cj_good = {"dispatches": 1, "backends": ["cuda"], "test_hooks": [["mutant-sbot"]],
               "files": {"PRINT": "identical", "x.mat": "DIFFERENT", "swg_final.hot": "DIFFERENT"},
               "problems": ["x.mat differs (51648 vs 51648 bytes)", "swg_final.hot differs (5903464 vs 5903464 bytes)"]}
    rr_good = {"solve": {"slice": "coastal", "coastal": {"mutant": 1}}}
    s_cases = {
        "run_rc2_setup": (2, "", 1, cj_good, rr_good),
        "run_rc124_timeout": (124, "TIMEOUT after 1800s", 1, cj_good, rr_good),
        "run_rc139_segfault": (139, "", 1, cj_good, rr_good),
        "run_rc_none_lock": (None, "", 1, cj_good, rr_good),
        "cmp_missing_outputs": (0, "", 1, {**cj_good, "files": {"x.mat": "missing"}, "problems": ["x.mat missing in the hosted run"]}, rr_good),
        "cmp_no_dispatch": (0, "", 1, {**cj_good, "dispatches": 0, "backends": [], "problems": ["no dispatch record"]}, rr_good),
        "cmp_fortran_fallback": (0, "", 1, {**cj_good, "backends": ["fortran"]}, rr_good),
        "hook_not_active": (0, "", 1, {**cj_good, "test_hooks": [[]]}, rr_good),
        "kernel_mutant_not_witnessed": (0, "", 1, cj_good, {"solve": {"slice": "coastal", "coastal": {"mutant": 0}}}),
    }
    for k, (rc, out, crc, cj, rr) in s_cases.items():
        res["session:" + k] = score_session_mutant(rc, out, crc, cj, rr, "sbot")
        legacy["session:" + k] = rc == 0 and crc == 1
    pos_v0 = score_v0_mutant(1, "", good, 1)
    pos_s = score_session_mutant(0, "", 1, cj_good, rr_good, "sbot")
    rejected = all(not v[0] for v in res.values())
    ok = rejected and pos_v0[0] and pos_s[0] and all(legacy[k] for k in ("v0:rc2_setup", "v0:rc124_timeout", "v0:rc139_segfault"))
    ev = {"rejected": {k: v[1] for k, v in res.items()}, "accepted_wrongly": [k for k, v in res.items() if v[0]],
          "positive_controls": {"v0": pos_v0, "session": pos_s},
          "legacy_predicate_would_have_killed": sorted(k for k, v in legacy.items() if v)}
    return ok, ev


def run_record(d):
    """The last dispatch record of a hosted run (swg_run.jsonl)."""
    try:
        recs = [json.loads(l) for l in open(os.path.join(d, "swg_run.jsonl")) if l.strip()]
    except Exception:
        return None
    disp = [r for r in recs if r.get("type") == "dispatch"]
    return disp[-1] if disp else None


def deck_props(rec):
    """Applicability of the mutants from the hosted run record (cuda strict, mutant-free)."""
    s = (rec or {}).get("solve") or {}
    c = s.get("coastal") or {}
    cnt = c.get("counters") or {}
    return {"sbot": (c.get("sbot_on") or 0) > 0,
            "surf": (cnt.get("qb_partial") or 0) + (cnt.get("surf_bb_lt1") or 0) > 0,
            "limiter": (c.get("limiter") or 0) == 1 and (cnt.get("limit_up") or 0) + (cnt.get("limit_down") or 0) > 0,
            "any": True}


def do_case(g, case, conf, keep):
    """Generate -> check -> delete one case; returns its record (checks / mutants / numbers / arms)."""
    rec = {"checks": {}, "mutants": {}, "numbers": {}, "arms": {}}

    def chk(name, ok, ev=None):
        rec["checks"][name] = {"pass": bool(ok), "evidence": ev}
        g.check(name, ok, ev)

    def mut(name, killed, ev=None):
        rec["mutants"][name] = {"killed": bool(killed), "evidence": ev}
        g.mutant(name, killed, ev)

    cw = g.w("case", case)
    if os.path.isdir(cw):
        rmtree_exact(cw, g.work)
    os.makedirs(cw)
    logs = os.path.join(g.out, "cases", case)
    os.makedirs(logs, exist_ok=True)
    for f in os.listdir(logs):  # stale evidence of an earlier run is never read as this run's result
        if os.path.isfile(os.path.join(logs, f)):
            os.remove(os.path.join(logs, f))
    serial, fix, capd, hostd = os.path.join(cw, "serial"), os.path.join(cw, "fixture"), os.path.join(cw, "capsules"), os.path.join(cw, "host")
    os.makedirs(capd)
    os.makedirs(hostd)

    # 1. serial oracle run + fixture (inst, SWG_SP_SRCPHASE=1)
    rc, o = sh(PIN + [g.p("scripts", "run_case.sh"), case, "serial", serial], timeout=1800)
    rj = load(os.path.join(serial, "run.json")) or {}
    chk(case + ":serial_oracle_run", rc == 0 and rj.get("exe_sha256") == ORACLE_SHA, {"rc": rc, "exe_sha256": rj.get("exe_sha256"), "tail": tail(o, 300)})
    env = {"SWG_SP_" + k: v for k, v in {**SP_COMMON, **conf["sp"]}.items()}
    env["SWG_SP_FILE"] = "sp.swgsp"
    rc, o = sh(PIN + [g.p("scripts", "run_case.sh"), case, "inst", fix], env=env, timeout=3600)
    sp = os.path.join(fix, "sp.swgsp")
    same = all(sha256(os.path.join(serial, f)) == sha256(os.path.join(fix, f)) for f in (rj.get("outputs") or {}) if f not in ("PRINT", "run.json")
               and os.path.exists(os.path.join(fix, f)))
    chk(case + ":fixture_inst_outputs_equal_serial", rc == 0 and os.path.exists(sp) and same, {"rc": rc, "sp_bytes": os.path.getsize(sp) if os.path.exists(sp) else None})
    rec["numbers"]["fixture_bytes"] = os.path.getsize(sp) if os.path.exists(sp) else None

    # 2. capsule + hosted CPU lane. §6d (review #3 R3): the release host/swangpu ignores SWG_BACKEND (it would solve
    # on CUDA outside the GPU lock), and the coastal rows are gpu-validated since L0243 (release admits them, no
    # Fortran refusal any more). Capture through the validation host with SWG_BACKEND=cpu, SWG_ADMIT=implemented and
    # SWG_FALLBACK=none: every dispatch must run on the cpu backend (run-record witness) byte-identical to serial.
    cap = os.path.join(capd, case + ".0001.swgc")  # SWG_CAPSULE is a prefix: <prefix>.<solve>.swgc
    dflt = os.path.join(hostd, "default")
    rc, o = sh(PIN + [g.p("tests", "m1a", "run_host.sh"), g.p("build", "cuda", "val", "host", "swangpu"), case, dflt],
               env={"SWG_BACKEND": "cpu", "SWG_ADMIT": "implemented", "SWG_FALLBACK": "none", "SWG_RUN_RECORD": "swg_run.jsonl",
                    "SWG_CAPSULE": os.path.join(capd, case), "SWG_CAPSULE_MAX": "2"}, timeout=1800)
    rc2, o2 = sh(PIN + ["python3", g.p("tests", "m1a", "cmp_run.py"), serial, dflt, "--backend", "cpu", "--json", os.path.join(logs, "v3_default.json")], timeout=600)
    rr = run_record(dflt) or {}
    lane_ok, lane_ev = cpu_lane_witness(dflt, allowed=("cpu",))
    chk(case + ":v3_val_cpu_lane_byte_identical", rc == 0 and rc2 == 0 and rr.get("gpu_admitted") is True and lane_ok and os.path.exists(cap),
        {"rc": rc, "cmp_rc": rc2, "reason": rr.get("reason"), "cpu_lane": lane_ev, "cmp": tail(o2, 300)})

    # 3. V0 cpu (witness lane) + V0 mutants; V2 cpu orders
    pts = ["--points", conf["points"]] if conf["points"] else []
    v0 = [cap, sp, "--select", conf["select"]] + pts
    rc, o = sh(PIN + [g.p("build", "cpu", "coastal_points")] + v0 + ["--backend", "cpu", "--json", os.path.join(logs, "v0_cpu.json")], timeout=3600)
    j = load(os.path.join(logs, "v0_cpu.json")) or {}
    chk(case + ":v0_cpu_zero_bit_diffs", rc == 0 and j.get("mismatches") == 0 and j.get("nonfinite") == 0 and (j.get("tasks") or 0) > 0
        and j.get("cross_group_reads_without_barrier") == 0,
        {k: j.get(k) for k in ("tasks", "values", "mismatches", "nonfinite", "cross_group_reads_without_barrier", "phase_checks")})
    rec["arms"] = j.get("arms") or {}
    rec["numbers"]["v0_cpu"] = {k: j.get(k) for k in ("tasks", "values", "fields", "groups")}
    rc_v2 = {}
    for tag, extra in (("levels", []), ("serial", ["--order", "serial"]), ("shuffled1", ["--order", "shuffled", "--seed", "1"]),
                       ("shuffled7", ["--order", "shuffled", "--seed", "7"]), ("topo3", ["--order", "topo", "--seed", "3"]),
                       ("resync", ["--resync"])):
        jf = os.path.join(logs, "v2_cpu_%s.json" % tag)
        rc, o = sh(PIN + [g.p("build", "cpu", "coastal_lockstep"), cap, sp, "--backend", "cpu"] + extra + ["--json", jf], timeout=3600)
        jj = load(jf) or {}
        rc_v2[tag] = {"rc": rc, **{k: jj.get(k) for k in ("ac2_mismatch", "compda_mismatch", "stpc_mismatch", "conv_mismatch", "mismatches",
                                                          "host_allocations_in_loop", "uncovered", "final_crc", "iterations_run")}}
    crcs = {v["final_crc"] for v in rc_v2.values()}
    chk(case + ":v2_cpu_lockstep_all_orders_zero_diffs_equal_crc",
        all(v["rc"] == 0 and v["mismatches"] == 0 and v["host_allocations_in_loop"] == 0 and v["uncovered"] == 0 for v in rc_v2.values()) and len(crcs) == 1,
        rc_v2)
    rec["numbers"]["final_crc"] = next(iter(crcs)) if len(crcs) == 1 else sorted(crcs)

    # 4. one GPU hold: V0 cuda, V2 cuda executors/mapping/resync/batch, V3 hosted strict + prod, session mutants
    val = g.p("build", "cuda", "val", "host", "swangpu")
    prodx = g.w("prodhost", "swangpu_prod")
    adm = {"SWG_ADMIT": "implemented", "SWG_BACKEND": "cuda", "SWG_FALLBACK": "none"}
    jobs = [("v0_cuda", [g.p("build", "cuda", "coastal_points")] + v0 + ["--backend", "cuda", "--json", os.path.join(logs, "v0_cuda.json")], {}, 1800)]
    for m in V0_MUTANTS:
        jobs.append(("v0_mut%s" % m, [g.p("build", "cuda", "coastal_points")] + v0 + ["--backend", "cuda", "--mutant", m,
                                                                                    "--json", os.path.join(logs, "v0_mut%s.json" % m)], {}, 1800))
    for tag, extra in (("levels", ["--executor", "levels"]), ("queue", ["--executor", "queue"]), ("coop", ["--executor", "coop"]),
                       ("graph", ["--executor", "graph"]), ("warp", ["--mapping", "warp"]), ("resync", ["--executor", "queue", "--resync"])):
        jobs.append(("v2_cuda_" + tag, [g.p("build", "cuda", "coastal_lockstep"), cap, sp, "--backend", "cuda"] + extra +
                     ["--json", os.path.join(logs, "v2_cuda_%s.json" % tag)], {}, 1800))
    jobs.append(("batch8", [g.p("build", "cuda", "coastal_lockstep"), cap, "--backend", "cuda", "--batch", "8", "--singles",
                            "--json", os.path.join(logs, "batch8.json")], {}, 1800))
    jobs.append(("batch65", [g.p("build", "cuda", "coastal_lockstep"), cap, "--backend", "cuda", "--batch", "65", "--active-odd", "--singles",
                             "--json", os.path.join(logs, "batch65.json")], {}, 1800))
    jobs.append(("v3_cuda", [g.p("tests", "m1a", "run_host.sh"), val, case, os.path.join(hostd, "cuda")], adm, 1800))
    jobs.append(("v3_prod", [g.p("tests", "m1a", "run_host.sh"), prodx, case, os.path.join(hostd, "prod")], adm, 1800))
    for m in SESSION_MUTANTS:
        jobs.append(("smut_" + m, [g.p("tests", "m1a", "run_host.sh"), val, case, os.path.join(hostd, "mut-" + m)], {**adm, "SWG_M1A_MUTANT": m}, 1800))
    jobs = [(case + "_" + t, a, e, tm) for t, a, e, tm in jobs]
    rc, o, res = g.gpu(case, jobs, timeout=7000)
    gpu_rc = rc  # wrapper status of the hold: a mutant is never killed by a hold that failed (lock, timeout)
    R = {t[len(case) + 1:]: v for t, v in res.items()}

    j = load(os.path.join(logs, "v0_cuda.json")) or {}
    chk(case + ":v0_cuda_zero_bit_diffs", R["v0_cuda"][0] == 0 and j.get("mismatches") == 0 and j.get("nonfinite") == 0 and (j.get("tasks") or 0) > 0,
        {k: j.get(k) for k in ("tasks", "values", "mismatches", "nonfinite")})
    rec["numbers"]["v0_cuda"] = {k: j.get(k) for k in ("tasks", "values", "phase_latency_us")}
    v2c = {}
    for tag in ("levels", "queue", "coop", "graph", "warp", "resync"):
        jj = load(os.path.join(logs, "v2_cuda_%s.json" % tag)) or {}
        v2c[tag] = {"rc": R["v2_cuda_" + tag][0], **{k: jj.get(k) for k in ("mismatches", "ac2_mismatch", "compda_mismatch", "stpc_mismatch",
                                                                             "host_allocations_in_loop", "uncovered", "final_crc")}}
    chk(case + ":v2_cuda_executors_zero_diffs_crc_equals_cpu",
        all(v["rc"] == 0 and v["mismatches"] == 0 and v["host_allocations_in_loop"] == 0 and v["final_crc"] == rec["numbers"]["final_crc"]
            for v in v2c.values()), v2c)
    for b in ("batch8", "batch65"):
        jj = load(os.path.join(logs, b + ".json")) or {}
        ev = {"rc": R[b][0], **{k: jj.get(k) for k in ("batch", "singles_run", "single_mismatch", "inactive_untouched_violations",
                                                         "host_allocations_in_loop", "mismatches", "exec")}}
        chk(case + ":v2_cuda_%s_equals_singles" % b, R[b][0] == 0 and jj.get("single_mismatch") == 0 and (jj.get("singles_run") or 0) > 0
            and jj.get("inactive_untouched_violations", 0) == 0 and jj.get("host_allocations_in_loop") == 0, ev)

    # V3 strict: byte-identical, cuda witnessed, R1 (0 loop allocations, one arena allocation), S1 (tables + create)
    rc2, o2 = sh(PIN + ["python3", g.p("tests", "m1a", "cmp_run.py"), serial, os.path.join(hostd, "cuda"), "--backend", "cuda",
                        "--json", os.path.join(logs, "v3_cuda.json")], timeout=600)
    rr = run_record(os.path.join(hostd, "cuda")) or {}
    s = rr.get("solve") or {}
    arena = s.get("arena_table") or ""
    chk(case + ":v3_cuda_byte_identical_to_serial", R["v3_cuda"][0] == 0 and rc2 == 0 and s.get("slice") == "coastal" and s.get("fp_profile") == "strict",
        {"rc": R["v3_cuda"][0], "cmp_rc": rc2, "iterations": s.get("iterations"), "cmp": tail(o2, 300)})
    # R1: one arena allocation, no late request in the hosted run; the zero-allocation witness of the loop is the
    # operator-new counter of coastal_lockstep (v2_* host_allocations_in_loop == 0, checked above). The hosted
    # process has no swg_heap_news() witness (weak symbol, test executables only): null there, 0 if present.
    chk(case + ":r1_hosted_one_arena_allocation_no_late_request", s.get("heap_news_in_loop") in (None, 0) and "allocations 1, late requests 0" in arena,
        {"heap_news_in_loop": s.get("heap_news_in_loop"), "arena": arena[-120:]})
    sec = s.get("seconds") or {}
    s1 = (sec.get("tables") or 0) + (sec.get("create") or 0) + (sec.get("state") or 0)
    chk(case + ":s1_tables_create_state_le_0p5s", 0 < s1 <= 0.5, {"seconds": {k: sec.get(k) for k in ("tables", "create", "state")}, "sum": s1})
    its = sec.get("iterations") or []
    rec["numbers"]["strict_s_per_it_median"] = sorted(its)[len(its) // 2] if its else None
    rec["numbers"]["coastal_counters"] = (s.get("coastal") or {}).get("counters")
    props = deck_props(rr)
    rec["numbers"]["mutant_applicability"] = props

    # prod: swgcmp deltas against serial (evidence; F1 table not ratified) + timings
    pd = os.path.join(hostd, "prod")
    rp = run_record(pd) or {}
    sp_ = rp.get("solve") or {}
    ok_run = R["v3_prod"][0] == 0 and sp_.get("fp_profile") == "prod" and sp_.get("slice") == "coastal" and rp.get("backend") == "cuda"
    prod = {"run_ok": ok_run}
    if ok_run:
        sh(["python3", g.p("tests", "m1b_coastal", "mk_runjson.py"), serial, pd, prodx, "gpu-prod"], timeout=120)
        for mode in ("strict", "prod"):
            jf = os.path.join(logs, "prod_swgcmp_%s.json" % mode)
            tol = ["--tol", g.p("tests", "tolerances", "outputs.proposed.json")] if mode == "prod" else []
            sh(PIN + ["python3", "-m", "tools.swgcmp", "compare", "--case", case, "--mode", mode] + tol + ["--out", jf, serial, pd], cwd=g.root, timeout=1800)
            jj = load(jf) or {}
            prod[mode] = {"verdict": jj.get("verdict"), "fields_failed": jj.get("fields_failed"), "worst": jj.get("worst"),
                          "fail_fields": [r.get("field") or r.get("name") for r in (jj.get("results") or []) if r.get("verdict") == "FAIL"][:40]}
        pits = (sp_.get("seconds") or {}).get("iterations") or []
        prod["s_per_it_median"] = sorted(pits)[len(pits) // 2] if pits else None
        prod["iterations"] = sp_.get("iterations")
    rec["numbers"]["prod"] = prod
    chk(case + ":prod_dso_runs_cuda_and_is_compared", ok_run and "strict" in prod and prod["strict"]["verdict"] is not None,
        {"run_ok": ok_run, "iterations": prod.get("iterations"), "s_per_it": prod.get("s_per_it_median")})

    # mutants: V0 (CParams) and session (V3) — killed where applicable, never silently survived
    for m, need in V0_MUTANTS.items():
        if props[need]:
            jm = load(os.path.join(logs, "v0_mut%s.json" % m))
            killed, why = score_v0_mutant(R["v0_mut" + m][0], R["v0_mut" + m][1], jm, m, wrapper_rc=gpu_rc)
            mut("%s:v0_mutant_%s" % (case, m), killed, {"rc": R["v0_mut" + m][0], "score": why,
                                                        **{k: (jm or {}).get(k) for k in ("tasks", "values", "mismatches", "nonfinite", "mutant")},
                                                        "tail": tail(R["v0_mut" + m][1], 200)})
        else:
            rec["mutants"]["%s:v0_mutant_%s" % (case, m)] = {"killed": None, "evidence": "not applicable: deck has no %s arm" % need}
    for m, need in SESSION_MUTANTS.items():
        md = os.path.join(hostd, "mut-" + m)
        cjf = os.path.join(logs, "smut_%s.cmp.json" % m)
        rc2, o2 = sh(PIN + ["python3", g.p("tests", "m1a", "cmp_run.py"), serial, md, "--backend", "cuda", "--json", cjf], timeout=600)
        if props[need]:
            killed, why = score_session_mutant(R["smut_" + m][0], R["smut_" + m][1], rc2, load(cjf), run_record(md), m, wrapper_rc=gpu_rc)
            mut("%s:session_mutant_%s" % (case, m), killed, {"run_rc": R["smut_" + m][0], "cmp_rc": rc2, "score": why, "cmp": tail(o2, 200)})
        else:
            rec["mutants"]["%s:session_mutant_%s" % (case, m)] = {"killed": None, "evidence": "not applicable: deck has no %s arm" % need,
                                                                  "cmp_rc": rc2}

    # 5. ASan/UBSan (cpu-asan): V0 + shuffled lockstep on the fixture (case data still present)
    if "asan" not in g.skipped:
        aenv = {"ASAN_OPTIONS": "detect_leaks=1:halt_on_error=1", "UBSAN_OPTIONS": "print_stacktrace=1:halt_on_error=1"}
        rc_a, o_a = sh(PIN + [g.p("build", "cpu-asan", "coastal_points")] + v0 + ["--backend", "cpu"], env=aenv, timeout=7200)
        rc_b, o_b = sh(PIN + [g.p("build", "cpu-asan", "coastal_lockstep"), cap, sp, "--backend", "cpu", "--order", "shuffled", "--seed", "5"], env=aenv, timeout=7200)
        bad = [k for k in ("AddressSanitizer", "LeakSanitizer", "runtime error:") if k in o_a + o_b]
        chk(case + ":asan_ubsan_clean_v0_v2", rc_a == 0 and rc_b == 0 and not bad, {"rc_v0": rc_a, "rc_v2": rc_b, "findings": bad, "tail": tail(o_a + o_b, 300)})

    # keep the capsule (admission suite) and the logs; delete the regenerable scratch
    keepcap = g.w("capsules", case + ".0001.swgc")
    os.makedirs(g.w("capsules"), exist_ok=True)
    if os.path.exists(cap):
        shutil.copyfile(cap, keepcap)
    rec["capsule"] = keepcap
    if not keep:
        rmtree_exact(cw, g.work)
    json.dump(rec, open(os.path.join(logs, "case_record.json"), "w"), indent=1)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", default=os.path.join(DATA, LANE))
    ap.add_argument("--skip", default="")
    ap.add_argument("--keep", action="store_true", help="development: keep the regenerable per-case scratch")
    ap.add_argument("--fresh", action="store_true", help="ignore finished case records (no resume)")
    ap.add_argument("--self-test", action="store_true", help="only the mutant-scorer self-test (no build, no GPU)")
    a = ap.parse_args()
    if a.self_test:
        ok, ev = mutant_scorer_self_test()
        print(json.dumps(ev, indent=1))
        print("mutant scorer self-test:", "PASS" if ok else "FAIL")
        return 0 if ok else 1
    root = os.path.abspath(a.root)
    g = Gate(root, os.path.abspath(a.out))
    g.skipped = [s for s in a.skip.split(",") if s]
    os.makedirs(g.work, exist_ok=True)
    t0 = time.time()
    rc, head = sh(["git", "-C", root, "rev-parse", "HEAD"])
    rc, st = sh(["git", "-C", root, "status", "--porcelain"])
    commit, dirty = head.strip(), bool(st.strip())
    ok_st, ev_st = mutant_scorer_self_test()
    g.check("mutant_scorer_self_test_rejects_setup_timeout_signal", ok_st, ev_st)

    # 0. builds (cpu, cuda, cpu-asan) and oracle variants
    if "build" not in g.skipped:
        for preset in ("cpu", "cuda") + (() if "asan" in g.skipped else ("cpu-asan",)):
            rc, o = sh([g.p("scripts", "build.sh"), preset], timeout=3600)
            g.check("build:" + preset, rc == 0, tail(o, 300))
        for v in ("serial", "inst"):
            if not os.path.exists(g.p("oracle", "build", v, "swan.exe")):
                rc, o = sh([g.p("scripts", "build_oracle.sh"), v], timeout=3600)
                g.check("oracle_build:" + v, rc == 0, tail(o, 300))
    g.check("oracle:serial_exe_pinned", os.path.exists(g.p("oracle", "build", "serial", "swan.exe"))
            and sha256(g.p("oracle", "build", "serial", "swan.exe")) == ORACLE_SHA, ORACLE_SHA)
    rc, o = sh(["python3", g.p("tests", "m1a", "check_features.py"), root], timeout=300)
    g.check("features_yaml_consistent_with_gate_rows", rc == 0, tail(o, 300))

    # validation prod host: the hosted objects of build/cuda/val/host linked against val/libswg_host_prod.so (0 recompiles)
    os.makedirs(g.w("prodhost"), exist_ok=True)
    v = g.p("build", "cuda", "val")
    rc, o = sh(["make", "ser", "FLAGS_OPT=-O", "SWAN_EXE=" + g.w("prodhost", "swangpu_prod"),
                "LIBS_SER=-L%s -lswg_host_prod -Wl,-rpath,%s -Wl,--allow-shlib-undefined" % (v, v)],
               cwd=g.p("build", "cuda", "val", "host", "src"), timeout=900)
    _, needed = sh(["readelf", "-d", g.w("prodhost", "swangpu_prod")])
    g.check("prod_validation_host_linked_zero_recompiles", rc == 0 and " -c " not in o and "libswg_host_prod.so" in needed, tail(o, 200))

    # 1. cases
    recs = {}
    for case, conf in CASES.items():
        done = os.path.join(g.out, "cases", case, "case_record.json")
        r = None if a.fresh else load(done)
        if r and r.get("commit") == commit and os.path.exists(r.get("capsule", "")):
            print("[gate] resume: %s finished at this commit" % case, flush=True)
            for k, c in r["checks"].items():
                g.check(k, c["pass"], c["evidence"])
            for k, m in r["mutants"].items():
                if m["killed"] is not None:
                    g.mutant(k, m["killed"], m["evidence"])
        else:
            r = do_case(g, case, conf, a.keep)
            r["commit"] = commit
            json.dump(r, open(done, "w"), indent=1)
        recs[case] = r
        g.numbers[case] = r["numbers"]
        g.mutants.update({k: m for k, m in r["mutants"].items() if m["killed"] is None})

    # 2. witness union over both decks
    union = {k: sum((recs[c]["arms"].get(k) or 0) for c in recs) for k in ARMS}
    g.check("v0_branch_witnesses_union_all_positive", all(v > 0 for v in union.values()), union)
    pc = {k: sum((recs[c]["arms"].get(k) or 0) for c in recs) for k in ("snl_percir", "emax_clamp")}
    g.numbers["arms_union"], g.numbers["arms_unwitnessed_fail_closed"] = union, pc

    # 3. admission suite on both capsules
    caps = [recs[c]["capsule"] for c in recs]
    jf = os.path.join(g.out, "admit.json")
    rc, o = sh(PIN + [g.p("build", "cpu", "coastal_admit")] + caps + ["--json", jf], timeout=600)
    jj = load(jf) or {}
    g.check("admission_negative_suite", rc == 0 and jj.get("failed") == 0 and (jj.get("applicable") or 0) >= 40,
            {"applicable": jj.get("applicable"), "failed": jj.get("failed"), "tail": tail(o, 300)})
    if "asan" not in g.skipped:
        rc, o = sh(PIN + [g.p("build", "cpu-asan", "coastal_admit")] + caps, timeout=1200,
                   env={"ASAN_OPTIONS": "detect_leaks=1:halt_on_error=1", "UBSAN_OPTIONS": "halt_on_error=1"})
        g.check("admission_suite_asan_ubsan_clean", rc == 0 and "Sanitizer" not in o and "runtime error:" not in o, tail(o, 200))

    # 4. transport slice unchanged through the same session (V3 strict, slice = transport)
    if "transport" not in g.skipped:
        tjobs, tres = [], {}
        for d in TRANSPORT_DECKS:
            sd = g.w("transport", d + "-serial")
            if os.path.isdir(sd):
                rmtree_exact(sd, g.work)
            rc, o = sh(PIN + [g.p("scripts", "run_case.sh"), d, "serial", sd], timeout=1800)
            tres[d] = {"serial_rc": rc}
            tjobs.append((d, [g.p("tests", "m1a", "run_host.sh"), g.p("build", "cuda", "val", "host", "swangpu"), d, g.w("transport", d + "-cuda")],
                          {"SWG_ADMIT": "implemented", "SWG_BACKEND": "cuda", "SWG_FALLBACK": "none"}, 1800))
        rc, o, res = g.gpu("transport", tjobs, timeout=3600)
        for d in TRANSPORT_DECKS:
            rc2, o2 = sh(PIN + ["python3", g.p("tests", "m1a", "cmp_run.py"), g.w("transport", d + "-serial"), g.w("transport", d + "-cuda"), "--backend", "cuda"], timeout=600)
            s = (run_record(g.w("transport", d + "-cuda")) or {}).get("solve") or {}
            tres[d].update(run_rc=res[d][0], cmp_rc=rc2, slice=s.get("slice"))
        g.check("transport_decks_v3_unchanged_slice_transport",
                all(v["serial_rc"] == 0 and v["run_rc"] == 0 and v["cmp_rc"] == 0 and v["slice"] == "transport" for v in tres.values()), tres)
        rmtree_exact(g.w("transport"), g.work)

    # 5. release audit: 0 spills (strict + prod), 0 PTX and 0 hook strings in both release DSOs
    if "audit" not in g.skipped:
        rc, o = sh(PIN + ["python3", g.p("tests", "m1b_coastal", "audit_release.py"), g.p("build", "cuda"), "--out", os.path.join(g.out, "audit_release.json")],
                   timeout=1800)
        g.check("release_audit_spills_ptx_hooks", rc == 0, tail(o, 400))

    rmtree_exact(g.w("prodhost"), g.work)
    if not a.keep and os.path.isdir(g.w("gpu")):
        rmtree_exact(g.w("gpu"), g.work)
    applicable = {k: m for k, m in g.mutants.items() if m["killed"] is not None}
    killed = sum(1 for m in applicable.values() if m["killed"])
    complete = not g.skipped
    ok = all(c["pass"] for c in g.checks.values()) and killed == len(applicable) and len(applicable) >= 5 and complete
    doc = {"lane": LANE, "utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "commit": commit, "dirty": dirty,
           "skipped": g.skipped, "complete": complete, "wall_s": round(time.time() - t0, 1),
           "checks_total": len(g.checks), "checks_passed": sum(1 for c in g.checks.values() if c["pass"]),
           "mutants_applicable": len(applicable), "mutants_killed": killed,
           "pass": bool(ok and not dirty), "checks": g.checks, "mutants": g.mutants, "numbers": g.numbers}
    json.dump(doc, open(os.path.join(g.out, "gate.json"), "w"), indent=1)
    print("[gate] %s: checks %d/%d, mutants %d/%d killed, complete=%s dirty=%s wall %.0f s -> %s" % (
        LANE, doc["checks_passed"], doc["checks_total"], killed, len(applicable), complete, dirty, doc["wall_s"], "PASS" if doc["pass"] else "FAIL"))
    return 0 if doc["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
