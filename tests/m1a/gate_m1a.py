#!/usr/bin/env python3
"""Gate of lane m1a-transport — see dev-record "Pre-registered gate".

Everything is rebuilt and regenerated from this checkout (libswg presets, oracle variants, decks'
serial runs, instrumented-oracle fixtures, capsules). Every check is recorded with its evidence in
gate.json; `pass` is the conjunction of all checks, all mutants killed and `complete` (no step
skipped). There is no tolerance anywhere: every comparison is bitwise / bytewise. A failed check
stays failed in the JSON together with the output that shows it.

  gate_m1a.py --root <checkout> [--out DIR] [--skip a,b,...]
Skippable steps (development only; a gate with a skipped step is not complete and does not pass):
  build, oracle, fixtures, asan, debug, audit, timing, m0core
"""
import argparse
import datetime
import hashlib
import json
import os
import subprocess
import sys
import time

LANE = "m1a-transport"
def host(var):
    """A host setting of scripts/host.sh (the wrapper scripts/gate_m1a_transport.sh sources it); never a literal."""
    v = os.environ.get(var, "")
    if not v:
        sys.exit("gate_m1a.py: %s is not set — run scripts/gate_m1a_transport.sh (it sources scripts/host.sh)" % var)
    return v


DATA = os.path.join(host("SWG_DATA"), "")          # artifacts live below it
ARCH = "sm_" + host("SWG_CUDA_ARCH")               # native architecture of the device code
PIN = ["nice", "-n", "19", "taskset", "-c", host("SWG_CPUS")]
STAT = ["m1a_refrac", "m1a_harin_sordup", "m1a_harin_bsbt", "m1a_harin_rot"]   # stationary decks
DECKS = STAT + ["m1a_nonstat2"]                                               # admitted decks
GUARD = "m1a_wlev_guard"                                                      # not admitted (DYNDEP): SPROSD guard fixture
SOLVES = [(c, 1) for c in STAT] + [("m1a_nonstat2", 1), ("m1a_nonstat2", 2)]
GATE3 = ["m1a_refrac", "m1a_harin_sordup", "m1a_harin_bsbt"]                  # "the three stationary decks" of the contract
TIMING_DECK = "m1a_harin_sordup"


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


class Gate:
    def __init__(self, root, out):
        self.root, self.out = root, out
        self.work = os.path.join(out, "gate_work")
        self.checks, self.mutants, self.numbers, self.info = {}, {}, {}, {}
        self.skipped = []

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

    def cap(self, case, solve=1):
        return self.w("capsules", "%s.%04d.swgc" % (case, solve))

    def sp(self, case):
        return self.w("fixtures", case, "sp.swgsp")

    # One GPU lock hold for a list of jobs. job = (tag, argv, env). Each job writes <tag>.out/.rc.
    def gpu(self, name, jobs, timeout=3000):
        d = self.w("gpu")
        os.makedirs(d, exist_ok=True)
        lines = ["set -u", "export LC_ALL=C", "cd %s" % shq(self.root)]
        for tag, argv, env in jobs:
            envs = " ".join("%s=%s" % (k, shq(v)) for k, v in (env or {}).items())
            lines.append("( %s %s > %s 2>&1; echo $? > %s )" % (envs, " ".join(shq(a) for a in argv), shq(os.path.join(d, tag + ".out")),
                                                                    shq(os.path.join(d, tag + ".rc"))))
        script = os.path.join(d, name + ".sh")
        with open(script, "w") as f:
            f.write("\n".join(lines) + "\n")
        rc, o = sh([self.p("scripts", "gpu_run.sh"), "--label", LANE, "--timeout", str(timeout), "--wait", "7200", "--", "bash", script],
                   timeout=timeout + 7400)
        res = {}
        for tag, _, _ in jobs:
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


def shq(s):
    return "'" + str(s).replace("'", "'\\''") + "'"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", default=os.path.join(DATA, LANE))
    ap.add_argument("--skip", default="")
    ap.add_argument("--keep", action="store_true", help="development: keep the regenerable scratch (fixtures, runs, capsules, host runs)")
    a = ap.parse_args()
    root = os.path.abspath(a.root)
    g = Gate(root, os.path.abspath(a.out))
    g.keep = a.keep
    skip = set(s for s in a.skip.split(",") if s)
    g.skipped = sorted(skip)
    t_start = time.time()
    if not g.work.startswith(DATA):
        print("gate output must live under " + DATA, file=sys.stderr)
        return 2
    if os.path.isdir(g.work):
        # fixed layout: only the directories this script creates are removed, each by its own name
        for sub in ("fixtures", "runs", "capsules", "gpu", "json", "audit", "timing", "host", "m0_core"):
            d = g.w(sub)
            if os.path.isdir(d):
                rc, o = sh(["rm", "-r", d])
                if rc != 0:
                    print(o, file=sys.stderr)
                    return 2
    for sub in ("fixtures", "runs", "capsules", "gpu", "json", "timing", "host"):
        os.makedirs(g.w(sub), exist_ok=True)

    rc, commit = sh(["git", "-C", root, "rev-parse", "HEAD"])
    commit = commit.strip()
    rc, st = sh(["git", "-C", root, "status", "--porcelain"])
    dirty = bool(st.strip())
    env_m1a = {"SWG_M1A_ROOT": g.work}

    # ------------------------------------------------------------------ 1. builds
    builds = {}
    presets = ["cpu", "cuda"] + ([] if "asan" in skip else ["cpu-asan"]) + ([] if "debug" in skip else ["debug"])
    if "build" not in skip:
        for pr in presets:
            rc, o = sh([g.p("scripts", "build.sh"), pr], timeout=3600, cwd=root)
            builds[pr] = {"rc": rc, "tail": tail(o, 300)}
        g.check("build.presets", all(b["rc"] == 0 for b in builds.values()), builds)
    B = {pr: g.p("build", pr) for pr in ("cpu", "cuda", "cpu-asan", "debug")}
    tools_ok = all(os.path.exists(os.path.join(B[pr], t)) for pr in ("cpu", "cuda") for t in ("m1a_points", "m1a_lockstep", "m1a_batch", "m1a_admit", "m1a_abi", "m1a_abi_release", "swg-replay", "host/swangpu", "val/host/swangpu"))
    g.check("build.tools_present", tools_ok, {pr: B[pr] for pr in ("cpu", "cuda")})
    if not tools_ok:
        return finish(g, commit, dirty, t_start, skip)

    # ------------------------------------------------------------------ 2. oracle variants
    if "oracle" not in skip:
        o_res = {}
        for v, cmd in (("serial", [g.p("scripts", "build_oracle.sh"), "serial"]), ("inst", [g.p("scripts", "build_oracle.sh"), "inst"]),
                       ("audit", [g.p("oracle", "tools", "build_variant.sh"), "audit"])):
            if v == "audit" and "audit" in skip:
                continue
            rc, o = sh(cmd, timeout=1800, cwd=root)
            o_res[v] = {"rc": rc, "tail": tail(o, 200)}
        g.check("oracle.variants_built", all(x["rc"] == 0 for x in o_res.values()), o_res)
    pin = ""
    for line in open(g.p("cmake", "oracle_pin.txt")):
        if line.startswith("exe_sha256:"):
            pin = line.split(":", 1)[1].strip()
    ser_exe = g.p("oracle", "build", "serial", "swan.exe")
    have = os.path.exists(ser_exe) and sha256(ser_exe)
    g.check("oracle.serial_exe_is_the_pinned_reference", bool(pin) and have == pin, {"pin": pin, "built": have})

    # ------------------------------------------------------------------ 3. features table
    rc, o = sh(["python3", "-I", g.p("tests", "m1a", "check_features.py"), root])
    g.check("features.yaml_equals_gate_table", rc == 0, tail(o, 400))

    # ------------------------------------------------------------------ 4. unit tests (unowned core tests stay green)
    units = {}
    for t in ("capsule", "sched", "arena", "abi", "probe"):
        rc, o = sh(PIN + ["timeout", "600", os.path.join(B["cpu"], "test_" + t)], env={"SWG_BACKEND": "cpu"}, cwd=g.w("json"))
        units[t] = {"rc": rc, "last": tail(o, 120)}
    g.check("unit.core_tests_cpu", all(u["rc"] == 0 for u in units.values()), units)

    # ------------------------------------------------------------------ 5./6. per deck: fixture -> every run that reads it -> fixture deleted
    # (owner rule 2026-12-05: the gate's scratch stays small; one deck's savepoints exist at a time)
    cmp_py = g.p("tests", "m1a", "cmp_run.py")
    run_host = g.p("tests", "m1a", "run_host.sh")

    def cmp_run(case, tag, backend=None, serial=None):
        jf = g.w("json", "cmp-%s-%s.json" % (case, tag))
        cmd = ["python3", "-I", cmp_py, serial or g.w("runs", case + "-serial"), g.w("host", case + "-" + tag), "--json", jf]
        if backend:
            cmd += ["--backend", backend]
        rc, o = sh(cmd)
        return rc, load(jf) or {"ok": False, "problems": [tail(o)]}

    def points(preset, case, solve, tag, extra=(), sp=None):
        jf = g.w("json", "points-%s-%d-%s.json" % (case, solve, tag))
        return [os.path.join(B[preset], "m1a_points"), g.cap(case, solve), sp or g.sp(case), "--solve", str(solve), "--json", jf] + list(extra), jf

    def lock(preset, case, solve, tag, extra=(), sp=None):
        jf = g.w("json", "lock-%s-%d-%s.json" % (case, solve, tag))
        return [os.path.join(B[preset], "m1a_lockstep"), g.cap(case, solve), sp or g.sp(case), "--solve", str(solve), "--json", jf] + list(extra), jf

    orders = [("levels", []), ("serial", ["--order", "serial"]), ("shuffled1", ["--order", "shuffled", "--seed", "1"]),
              ("shuffled7", ["--order", "shuffled", "--seed", "7"]), ("topo1", ["--order", "topo", "--seed", "1"]), ("topo7", ["--order", "topo", "--seed", "7"]),
              ("freq", ["--layout", "freq"])]          # frequency-fast device bins: the kernel addresses bins only through the strided view
    SPMUT = ["drop-visit", "dup-visit", "extra-visit", "drop-iterstate", "nan-ac2", "swap-axes", "rank-ac2", "rank-ntask", "key-ac2"]
    # point replay (second-pass critic finding 4; third- & fourth-pass critic R): mode -> what the reader must say (tests/m1a/sp_mutate.py)
    PTMUT = {"pt-nan": None, "pt-nan-hs": None, "pt-inf-alimw": None, "pt-nan-dmw": None, "pt-nan-cas": None, "pt-nan-swmatr": None,
             "pt-drop-iter2": "iteration census", "pt-drop-field": "expected pt.limiter.AC2",
             "pt-cut-group": "is incomplete", "pt-dup-group": "point group census",
             "pt-drop-group": "point group census", "pt-stray": "outside a point group",
             "pt-swap-axes": "expected pt.exit.AC2 kind", "pt-rank": "declared rank 1"}
    PTMUT_HARIN = {"pt-nan-slot1": None, "pt-rank-slot1": "expected pt.entry.AC2 kind"}
    done = {}      # json file -> (rc, output) of a cpu tool run made while the deck's fixture existed
    resA = {}      # gpu job tag -> (rc, output)
    jf = {}
    gpu_ok, gpu_tail = True, {}
    par, adm_ev, adm_ok = [], {}, True

    def cpu(cmd_jf, tmo):
        cmd, j = cmd_jf
        done[j] = sh(PIN + ["timeout", str(tmo)] + cmd, timeout=tmo + 100)

    for c in DECKS + [GUARD]:
        solves = [s for (d, s) in SOLVES if d == c]
        if "fixtures" not in skip:
            rc, o = sh([g.p("tests", "m1a", "mkfixtures.sh"), c], env=env_m1a, timeout=3600, cwd=root)
            par += [l for l in o.splitlines() if l.startswith("[mkfixtures]")] if rc == 0 else [c + ": " + tail(o, 300)]
        if not os.path.exists(g.sp(c)):
            g.check("fixtures.present", False, "missing savepoint file of " + c)
            return finish(g, commit, dirty, t_start, skip)
        # capsules + production admission rule: hosted cpu build, NO lane switch -> rows are gpu-implemented, Fortran path
        rc, o = sh([run_host, os.path.join(B["cpu"], "host", "swangpu"), c, g.w("host", c + "-default")],
                   env={"SWG_BACKEND": "cpu", "SWG_CAPSULE": g.w("capsules", c), "SWG_CAPSULE_MAX": "2"}, timeout=1200, cwd=root)
        rc2, j = cmp_run(c, "default", "fortran")
        adm_ev[c] = {"run_rc": rc, "identical": j.get("identical"), "backends": j.get("backends"), "problems": j.get("problems")}
        adm_ok = adm_ok and rc == 0 and rc2 == 0
        if not all(os.path.exists(g.cap(c, s)) for s in (solves or [1])):
            g.check("capsules.present", False, "no capsule of " + c)
            return finish(g, commit, dirty, t_start, skip)
        # cpu runs
        if c == GUARD:
            cpu(points("cpu", GUARD, 1, "guard", ["--guard-only"]), 900)
            cpu(points("cpu", GUARD, 1, "guard-dep2", ["--guard-only", "--mutant-dep2"]), 900)
        for s in solves:
            cpu(points("cpu", c, s, "cpu"), 900)
            for tag, extra in orders:
                cpu(lock("cpu", c, s, "cpu-" + tag, ["--backend", "cpu"] + extra), 1800)
        if c == "m1a_harin_bsbt":
            cpu(points("cpu", c, 1, "cpu-mut-bsbt", ["--mutant", "1"]), 900)
            for how in PTMUT_HARIN:
                mf = g.w("fixtures", c, "mut-%s.swgsp" % how)
                rc, o = sh(["python3", "-I", g.p("tests", "m1a", "sp_mutate.py"), g.sp(c), mf, how])
                cpu(points("cpu", c, 1, "ptmut-" + how, sp=mf), 900)
                if os.path.exists(mf):
                    os.unlink(mf)
        if c in ("m1a_harin_bsbt", "m1a_harin_sordup"):
            cpu(lock("cpu", c, 1, "cpu-mut-dropedge", ["--backend", "cpu", "--order", "shuffled", "--seed", "1", "--mutant-drop-edge"]), 1800)
        if c == "m1a_refrac":
            # evidence mutants: the record set of a solve must be exact, no non-finite word may be compared
            for how in SPMUT:
                mf = g.w("fixtures", c, "mut-%s.swgsp" % how)
                rc, o = sh(["python3", "-I", g.p("tests", "m1a", "sp_mutate.py"), g.sp(c), mf, how])
                cpu(lock("cpu", c, 1, "spmut-" + how, ["--backend", "cpu"], sp=mf), 900)
                if os.path.exists(mf):
                    os.unlink(mf)
            for how in PTMUT:
                mf = g.w("fixtures", c, "mut-%s.swgsp" % how)
                rc, o = sh(["python3", "-I", g.p("tests", "m1a", "sp_mutate.py"), g.sp(c), mf, how])
                cpu(points("cpu", c, 1, "ptmut-" + how, sp=mf), 900)
                if os.path.exists(mf):
                    os.unlink(mf)
            cpu(([os.path.join(B["cpu"], "m1a_admit"), g.cap(c), "--backend", "cpu", "--json", g.w("json", "admit-cpu.json")], g.w("json", "admit-cpu.json")), 900)
        if "asan" not in skip and c in ("m1a_refrac", "m1a_nonstat2"):
            cpu(lock("cpu-asan", c, 1, "asan", ["--backend", "cpu"]), 3000)
            cpu(points("cpu-asan", c, 1, "asan"), 3000)
        # device runs of this deck: one lock hold
        jobs = []
        for s in solves:
            key = "%s.%d" % (c, s)
            cmd, jf[("pt", key)] = points("cuda", c, s, "cuda", ["--backend", "cuda"])
            jobs.append(("pt-" + key, cmd, None))
            for tag, extra in (("free", []), ("resync", ["--resync"]), ("repeat", [])):
                cmd, jf[(tag, key)] = lock("cuda", c, s, "cuda-" + tag, ["--backend", "cuda"] + extra)
                jobs.append(("lk-%s-%s" % (tag, key), cmd, None))
        if c == "m1a_harin_bsbt":
            cmd, jf["m1-lock"] = lock("cuda", c, 1, "cuda-mut-bsbt", ["--backend", "cuda", "--mutant", "1"])
            jobs.append(("m1-lock", cmd, None))
            cmd, jf["m1-pt"] = points("cuda", c, 1, "cuda-mut-bsbt", ["--backend", "cuda", "--mutant", "1"])
            jobs.append(("m1-pt", cmd, None))
            cmd, jf["m3-info"] = lock("cuda", c, 1, "cuda-mut-dep2", ["--backend", "cuda", "--mutant-dep2"])
            jobs.append(("m3-info", cmd, None))
        if c == "m1a_harin_sordup":
            cmd, jf["m1-lock-sordup"] = lock("cuda", c, 1, "cuda-mut-bsbt", ["--backend", "cuda", "--mutant", "1"])
            jobs.append(("m1-lock-sordup", cmd, None))
            cmd, jf["m2-lock"] = lock("cuda", c, 1, "cuda-mut-early", ["--backend", "cuda", "--mutant-early-task"])
            jobs.append(("m2-lock", cmd, None))
        if "debug" not in skip and c in ("m1a_refrac", "m1a_nonstat2"):
            cmd, jf[("dbg", c)] = lock("debug", c, 1, "debug-cuda", ["--backend", "cuda"])
            jobs.append(("dbg-" + c, cmd, None))
        if jobs:
            rcG, oG, res = g.gpu("deck-" + c, jobs, timeout=3000)
            resA.update(res)
            gpu_ok = gpu_ok and rcG == 0
            gpu_tail[c] = tail(oG, 200)
        # the deck's savepoints and instrumented run are not read again
        rc, o = sh(["rm", "-r", g.w("fixtures", c)])
    if "fixtures" not in skip:
        g.check("fixtures.inst_oracle_reproduces_serial_bytes", len(par) == len(DECKS) + 1 and all(l.startswith("[mkfixtures]") for l in par), par)
    g.check("gate.default_admission_keeps_gpu_implemented_rows_on_fortran_path", adm_ok, adm_ev)
    caps_ok = all(os.path.exists(g.cap(c, s)) for c, s in SOLVES) and os.path.exists(g.cap(GUARD))
    g.check("capsules.present", caps_ok, sorted(os.listdir(g.w("capsules"))))
    if not caps_ok:
        return finish(g, commit, dirty, t_start, skip)
    g.check("gpu.deck_blocks_ran", gpu_ok, gpu_tail)

    # ------------------------------------------------------------------ 7. V0/V1 point replay, cpu lane, branch witnesses
    ev, ok, wit = {}, True, {}
    arms, tabw, unc, nobar = {}, {}, 0, 0
    UNCOVERED = (5, 6, 9, 10, 11)   # kTUncovered (tmodel.h): arms without a fixture; an event fails a solve closed
    for c, s in SOLVES:
        cmd, jx = points("cpu", c, s, "cpu")
        rc, o = done.get(jx, (None, "not run"))
        j = load(jx)
        r = j and j["replay"]
        # the reader is exact (groups of the selection, ordered field census) and judges non-finite words before any comparison
        good = rc == 0 and r and r["mismatches"] == 0 and r["nonfinite"] == 0 and r["group_census"] == "exact" and r["tasks"] > 0 and j["admissible"]
        ok = ok and good
        ev["%s.%d" % (c, s)] = r and {"tasks": r["tasks"], "checks": r["checks"], "values": r["values"], "mismatches": r["mismatches"],
                                       "nonfinite": r["nonfinite"], "groups": r["groups"], "fields": r["fields"], "group_census": r["group_census"],
                                       "masked_q1": r["masked_q1"], "witness": r["witness"], "first": r["first"][:2]} or tail(o)
        if r:
            for k, v in r["witness"].items():
                wit[k] = wit.get(k, 0) + v
            wit.setdefault("per_deck", {})["%s.%d" % (c, s)] = r["witness"]
            for k, v in r["arms"].items():
                arms[k] = arms.get(k, 0) + v
            for k, v in j["tables"].items():
                tabw[k] = tabw.get(k, 0) + v
            for i in UNCOVERED:
                unc += r["counters"][i]
            nobar += r["cross_group_reads_without_barrier"]
    g.check("V0.point_replay_cpu_bitwise_all_routines", ok, ev)
    per = wit.get("per_deck", {})
    need = ["dry", "no_upwind", "no_bins", "active", "predictor", "sordup", "bsbt", "sordup_downgraded", "cad_zero", "refraction", "rotated_geometry"]
    w_ok = all(wit.get(k, 0) > 0 for k in need)
    w_ok = w_ok and per.get("m1a_harin_rot.1", {}).get("rotated_geometry", 0) > 0 and per.get("m1a_nonstat2.1", {}).get("predictor", 1) == 0 \
        and per.get("m1a_nonstat2.2", {}).get("bsbt", 0) > 0 and per.get("m1a_harin_sordup.1", {}).get("sordup_downgraded", 0) > 0
    g.check("V0.branch_witnesses", w_ok, {k: wit.get(k, 0) for k in need})
    # per-branch witnesses (critic 2026-12-05): every data-dependent arm of the point kernel and of the frozen tables is either
    # met by a fixture task that compares bitwise (count > 0 here) or is fail-closed (count must be 0 here; regressions: m1a_admit)
    tab_need = ["kscip_deep", "kscip_intermediate", "sectors"]
    tab_closed = ["kscip_shallow", "kscip_threshold", "sector_single", "swpsel_zero"]
    a_ok = len(arms) == 34 and all(v > 0 for v in arms.values()) and all(tabw.get(k, 0) > 0 for k in tab_need) and \
        all(tabw.get(k, 1) == 0 for k in tab_closed) and unc == 0 and nobar == 0
    g.check("V0.every_arm_witnessed_by_a_fixture_or_fail_closed", a_ok,
            {"kernel_arms_witnessed": arms, "table_arms_witnessed": {k: tabw.get(k) for k in tab_need},
             "fail_closed_table_arms_events": {k: tabw.get(k) for k in tab_closed},
             "fail_closed_device_arms_events": unc,
             "reads_across_thread_groups_without_a_barrier": nobar,
             "fail_closed_device_arms": ["SPREDT negative first guess (MAX(0.,x) changes a value)", "SOLMAT |pivot| <= 1e-20", "STRSD outflow through the lower sector edge",
                                         "STRSD outflow through the upper sector edge", "SINTGRL ETOT > 0 with UB2 or AB2 not positive"],
             "zero_witness": [k for k, v in arms.items() if v == 0]})

    # guard fixture (deck outside the admitted space): SPROSD guard on DEP1, with DEP1 /= DEP2
    cmd, jx = points("cpu", GUARD, 1, "guard", ["--guard-only"])
    rc, o = done.get(jx, (None, "not run"))
    j = load(jx)
    r = j and j["replay"]
    g.check("V0.sprosd_guard_fixture_dep1_ne_dep2", rc == 0 and r and r["mismatches"] == 0 and r["witness"]["guard_dep1_vs_dep2"] > 0 and not j["admissible"],
            r and {"tasks": r["tasks"], "checks": r["checks"], "mismatches": r["mismatches"], "witness": r["witness"], "admissible": j["admissible"], "why": j["why"]} or tail(o))
    cmd, jx = points("cpu", GUARD, 1, "guard-dep2", ["--guard-only", "--mutant-dep2"])
    rc, o = done.get(jx, (None, "not run"))
    j = load(jx)
    r = j and j["replay"]
    g.mutant("M3.sprosd_guard_on_DEP2_instead_of_DEP1", rc == 1 and r and r["mismatches"] > 0 and any("prosd" in f for f in r["first"]),
             r and {"mismatches": r["mismatches"], "first": r["first"][:2],
                    "note": "DEP1 == DEP2 in every admitted deck (depth constant in time), so the mutant is equivalent there; it is killed on the guard fixture"} or tail(o))

    # ------------------------------------------------------------------ 8. executors on the cpu backend (orders)
    crc = {}
    ev, ok = {}, True
    def strict(r):   # a lockstep that compared the whole exact record set, finite words only
        return bool(r) and r["mismatches"] == 0 and r["same_iterations"] and r["record_errors"] == 0 and r["nonfinite"] == 0 and r["uncovered"] == 0 and \
            r["ac2_words"] > 0 and r["compda_words"] > 0 and r["iter_state_words"] > 0 and r["visit_checks"] == r["sweeps"] == 4 * r["iterations_run"] and \
            r["conv_checks"] == 11 * r["iterations_run"]

    lay_ok = True
    attest = {}
    for c, s in SOLVES:
        key = "%s.%d" % (c, s)
        crc[key] = {}
        for tag, extra in orders:
            cmd, jx = lock("cpu", c, s, "cpu-" + tag, ["--backend", "cpu"] + extra)
            rc, o = done.get(jx, (None, "not run"))
            j = load(jx)
            r = j and j["lockstep"]
            good = rc == 0 and strict(r) and j["proof"]["violations"] == 0 and j["layout"] == ("freq" if tag == "freq" else "dir")
            # attestation of the task order that ran (ADR-0002 row 4): an explicit order in every sweep, tasks displaced from the level order
            if good and tag in ("levels", "freq"):
                good = r["order_sweeps"] == 0
            elif good:
                good = r["order_sweeps"] == 4 * r["iterations_run"] and r["order_displaced"] > 0
            attest[key + "." + tag] = r and [r["order_sweeps"], r["order_displaced"]]
            ok = ok and good
            if tag == "freq":
                lay_ok = lay_ok and good
            crc[key]["cpu-" + tag] = r and r["final_crc"]
            if not good:
                ev[key + "." + tag] = r and r["first"][:2] or tail(o)
    g.check("V2.lockstep_cpu_serial_shuffled_topological_orders_bitwise", ok,
            ev or {"crc": crc, "order_attested_[sweeps_with_explicit_order,tasks_displaced_from_level_order]": attest})
    g.check("LAYOUT.kernel_bins_only_through_the_strided_view_frequency_fast_layout_same_bytes", lay_ok and
            all(v.get("cpu-freq") is not None and v.get("cpu-freq") == v.get("cpu-levels") for v in crc.values()),
            {k: {"dir": v.get("cpu-levels"), "freq": v.get("cpu-freq")} for k, v in crc.items()})

    # evidence mutants (critic 2026-12-05): a record set that is not exact, or a non-finite word, is rejected
    ev, killed = {}, True
    for how in SPMUT:
        cmd, jx = lock("cpu", "m1a_refrac", 1, "spmut-" + how, ["--backend", "cpu"])
        rc, o = done.get(jx, (None, "not run"))
        j = load(jx)
        if how == "nan-ac2":
            good = rc == 1 and bool(j) and j["lockstep"]["nonfinite"] > 0
        elif how in ("rank-ac2", "rank-ntask", "key-ac2"):
            good = rc == 2 and "rank" in o
        else:
            good = rc == 2 and "record set" in o
        killed = killed and good
        ev[how] = {"rc": rc, "says": tail(o, 160) if rc == 2 else (j and j["lockstep"]["first"][:1])}
    g.mutant("M7.missing_duplicate_extra_oracle_record_or_nonfinite_word", killed, ev)
    # the same for the point replay (second-pass critic; third-pass critic R): a group that is missing, cut, doubled or outside the
    # selection, a deleted iteration's iter.opt+groups, a missing field, a header with exchanged extents or wrong rank, a record outside
    # a group -> refused before any task runs; non-finite words in defined payloads (incl. pt.intgrl.HS and slot 1) -> counted and failed
    ev, killed = {}, True
    for c_mut, table in (("m1a_refrac", PTMUT), ("m1a_harin_bsbt", PTMUT_HARIN)):
        for how, says in table.items():
            cmd, jx = points("cpu", c_mut, 1, "ptmut-" + how)
            rc, o = done.get(jx, (None, "not run"))
            j = load(jx)
            if says is None:
                good = rc == 1 and bool(j) and j["replay"]["nonfinite"] > 0 and j["replay"]["mismatches"] == 0
            else:
                good = rc == 2 and says in o
            killed = killed and good
            ev[how] = {"rc": rc, "says": tail(o, 220) if rc == 2 else (j and {"nonfinite": j["replay"]["nonfinite"], "mismatches": j["replay"]["mismatches"],
                                                                             "first": j["replay"]["first"][:1]})}
    g.mutant("M8.point_replay_inexact_group_or_field_census_exchanged_extents_or_nonfinite_word", killed, ev)

    # fail-closed regressions on the cpu backend (tests/m1a/m1a_admit.cpp)
    rc, o = done.get(g.w("json", "admit-cpu.json"), (None, "not run"))
    j = load(g.w("json", "admit-cpu.json"))
    g.check("F2.uncovered_arms_and_options_refused_hosted_loop_allocation_free_cpu", rc == 0 and bool(j and j["ok"] and len(j["checks"]) >= 60),
            j and {k: v["pass"] for k, v in j["checks"].items()} or tail(o))

    # C ABI with two handles, shapes at both ends (tests/m1a/m1a_abi.cpp): validation binary = production objects + hooks object;
    # m1a_abi_release = the same test source on the production objects alone
    abi_caps = [g.cap("m1a_nonstat2", 1), g.cap("m1a_nonstat2", 2)]
    rc, o = sh(PIN + ["timeout", "1800", os.path.join(B["cpu"], "m1a_abi")] + abi_caps + ["--backend", "cpu", "--json", g.w("json", "abi-cpu.json")], timeout=1900)
    j = load(g.w("json", "abi-cpu.json"))
    g.check("ABI.handle_isolation_busy_chain_and_shapes_cpu", rc == 0 and bool(j and j["ok"] and len(j["checks"]) >= 49),
            j and {"binary": j["binary"], "checks": {k: v["pass"] for k, v in j["checks"].items()}, "references": j["checks"]["reference.three_cases_solved_alone_in_fresh_processes"]["why"]} or tail(o))
    rc, o = sh(PIN + ["timeout", "600", os.path.join(B["cpu"], "m1a_abi_release"), abi_caps[0], "--expect-release", "--json", g.w("json", "abi-release.json")], timeout=700)
    j = load(g.w("json", "abi-release.json"))
    g.check("RELEASE.production_objects_ignore_the_hook_variables", rc == 0 and bool(j and j["ok"] and len(j["checks"]) == 5),
            j and {"binary": j["binary"], "checks": {k: v for k, v in j["checks"].items()}} or tail(o))

    # ------------------------------------------------------------------ 9. GPU block A: batch runs and the fail-closed regressions on the device
    jobs = []
    jobs.append(("abi-cuda", [os.path.join(B["cuda"], "m1a_abi")] + abi_caps + ["--backend", "cuda", "--json", g.w("json", "abi-cuda.json")], None))
    jobs.append(("admit-cuda", [os.path.join(B["cuda"], "m1a_admit"), g.cap("m1a_refrac"), "--backend", "cuda", "--json", g.w("json", "admit-cuda.json")], None))
    for c in GATE3 + ["m1a_nonstat2"]:
        jb = g.w("json", "batch-%s-cuda-b8.json" % c)
        jf[("b8", c)] = jb
        jobs.append(("b8-" + c, [os.path.join(B["cuda"], "m1a_batch"), g.cap(c), "--backend", "cuda", "--batch", "8", "--singles", "--json", jb], None))
        jb = g.w("json", "batch-%s-cuda-b1.json" % c)
        jf[("b1", c)] = jb
        jobs.append(("b1-" + c, [os.path.join(B["cuda"], "m1a_batch"), g.cap(c), "--backend", "cuda", "--batch", "1", "--json", jb], None))
    rcA, oA, res = g.gpu("blockA", jobs, timeout=3000)
    resA.update(res)
    g.check("gpu.blockA_ran", rcA == 0, tail(oA, 300))
    j = load(g.w("json", "abi-cuda.json"))
    g.check("ABI.handle_isolation_busy_chain_and_shapes_cuda", resA["abi-cuda"][0] == 0 and bool(j and j["ok"] and len(j["checks"]) >= 49),
            j and {"binary": j["binary"], "checks": {k: v["pass"] for k, v in j["checks"].items()}, "references": j["checks"]["reference.three_cases_solved_alone_in_fresh_processes"]["why"]}
            or tail(resA["abi-cuda"][1]))
    j = load(g.w("json", "admit-cuda.json"))
    g.check("R1.hosted_session_loop_allocation_free_on_cuda", resA["admit-cuda"][0] == 0 and bool(j and j["ok"]) and
            '"heap_news_in_loop":0' in json.dumps(j["session"], separators=(",", ":")) and j["session"]["backend"] == "cuda",
            j and {"checks": {k: v["pass"] for k, v in j["checks"].items()}, "heap_news_in_loop": j["session"].get("heap_news_in_loop"),
                   "iterations": j["session"].get("iterations"), "device": j["session"]["exec"]["device"]} or tail(resA["admit-cuda"][1]))

    ev, ok = {}, True
    for c, s in SOLVES:
        key = "%s.%d" % (c, s)
        j = load(jf[("pt", key)])
        r = j and j["replay"]
        good = resA["pt-" + key][0] == 0 and r and r["mismatches"] == 0 and r["nonfinite"] == 0 and r["group_census"] == "exact" and r["tasks"] > 0 and \
            j["backend"] == "cuda"
        ok = ok and good
        ev[key] = r and {"tasks": r["tasks"], "checks": r["checks"], "mismatches": r["mismatches"], "nonfinite": r["nonfinite"], "groups": r["groups"],
                         "first": r["first"][:2]} or tail(resA["pt-" + key][1])
    g.check("V0.point_replay_device_kernel_bitwise", ok, ev)

    ev, ok, ok3 = {}, True, True
    for c, s in SOLVES:
        key = "%s.%d" % (c, s)
        e = {}
        for tag in ("free", "resync", "repeat"):
            j = load(jf[(tag, key)])
            r = j and j["lockstep"]
            # device witness: the run names the GPU, used 128-thread blocks and launched exactly once per level of every sweep
            dev = bool(r) and j["backend"] == "cuda" and r["exec"]["device"] not in ("", "host") and r["exec"]["threads_per_block"] == 128 and \
                r["exec"]["launches"] == r["level_launches_expected"] > 0 and r["counters"][0] > 0
            good = resA["lk-%s-%s" % (tag, key)][0] == 0 and strict(r) and r["iterations_run"] >= 2 and j["proof"]["violations"] == 0 and dev
            ok = ok and good
            if c in GATE3:
                ok3 = ok3 and good
            e[tag] = r and {"iterations": r["iterations_run"], "sweeps": r["sweeps"], "ac2_words": r["ac2_words"], "ac2_mismatch": r["ac2_mismatch"],
                            "compda_words": r["compda_words"], "compda_mismatch": r["compda_mismatch"], "conv_checks": r["conv_checks"],
                            "conv_mismatch": r["conv_mismatch"], "visit_mismatch": r["visit_mismatch"], "masked_q1": r["masked_q1"], "accur": r["accur"],
                            "iter_state_words": r["iter_state_words"], "conv_checks": r["conv_checks"], "visit_checks": r["visit_checks"],
                            "device": r["exec"]["device"], "level_launches": r["exec"]["launches"], "level_launches_expected": r["level_launches_expected"],
                            "tasks_on_device": r["counters"][0],
                            "crc": r["final_crc"], "first": r["first"][:2]} or tail(resA["lk-%s-%s" % (tag, key)][1])
            if r and tag != "resync":
                crc[key]["cuda-" + tag] = r["final_crc"]
        ev[key] = e
    g.check("V2.lockstep_cuda_strict_three_stationary_decks_bitwise", ok3, {k: ev[k] for k in ev if k.split(".")[0] in GATE3})
    g.check("V2.lockstep_cuda_strict_rotated_and_nonstationary_bitwise", ok, {k: ev[k] for k in ev if k.split(".")[0] not in GATE3})
    same = all(len(set(v.values())) == 1 and None not in v.values() and len(v) == 9 for v in crc.values())
    g.check("exec.cpu_serial=shuffled=topological=freq_layout=cuda=cuda_repeated_bytes", same, crc)

    ev, ok, retire = {}, True, 0
    for c in GATE3 + ["m1a_nonstat2"]:
        j8, j1 = load(jf[("b8", c)]), load(jf[("b1", c)])
        good = resA["b8-" + c][0] == 0 and j8 and j8["singles"] and j8["single_mismatch"] == 0 and len(j8["cases"]) == 8 and \
            j1 and j8["cases"][0]["crc"] == j1["cases"][0]["crc"]
        ok = ok and good
        if j8 and j8["distinct_iteration_counts"] > 1:
            retire += 1
        ev[c] = j8 and {"iterations": [x["iterations"] for x in j8["cases"]], "single_mismatch": j8["single_mismatch"],
                        "crc_case0_b8": j8["cases"][0]["crc"], "crc_b1": j1 and j1["cases"][0]["crc"]} or tail(resA["b8-" + c][1])
    g.check("batch.B8_equals_8_singles_cuda", ok and retire >= 2, ev)

    ev, ok = {}, True
    for c in GATE3 + ["m1a_nonstat2"]:
        for b in ("b1", "b8"):
            j = load(jf[(b, c)])
            good = j and j["host_allocations_in_loop"] == 0 and j["arena_late_requests"] == 0 and j["arena_allocations"] == 1 and \
                j["arena_bytes"] <= j["budget_bytes"] and j["exec"]["arena_bytes"] == j["arena_bytes"]
            ok = ok and bool(good)
            ev["%s.%s" % (c, b)] = j and {"arena_bytes": j["arena_bytes"], "budget_bytes": j["budget_bytes"], "arena_allocations": j["arena_allocations"],
                                           "late_requests": j["arena_late_requests"], "host_allocations_in_loop": j["host_allocations_in_loop"]}
    g.check("R1.one_allocation_no_late_request_peak_within_budget", ok, ev)
    jt = load(jf[("b1", TIMING_DECK)])
    if jt:
        g.numbers["R1_arena_table_B1_" + TIMING_DECK] = jt["arena_table"].split("\n")
    jt = load(jf[("b8", TIMING_DECK)])
    if jt:
        g.numbers["R1_arena_table_B8_" + TIMING_DECK] = jt["arena_table"].split("\n")

    # mutants of block A
    j = load(jf["m1-lock"])
    j2 = load(jf["m1-lock-sordup"])
    jp = load(jf["m1-pt"])
    g.mutant("M1.bsbt_coefficient_times_1_plus_eps", resA["m1-lock"][0] == 1 and resA["m1-lock-sordup"][0] == 1 and resA["m1-pt"][0] == 1 and
             bool(j and j["lockstep"]["ac2_mismatch"] > 0 and j2 and j2["lockstep"]["ac2_mismatch"] > 0 and jp and jp["replay"]["mismatches"] > 0),
             {"lockstep_bsbt_first": j and j["lockstep"]["first"][:1], "lockstep_sordup_first": j2 and j2["lockstep"]["first"][:1],
              "point_replay_first": jp and jp["replay"]["first"][:1]})
    j = load(jf["m2-lock"])
    g.mutant("M2.one_upwind_read_from_the_wrong_time_level", resA["m2-lock"][0] == 1 and bool(j and j["lockstep"]["mismatches"] > 0 and j["proof"]["violations"] > 0),
             j and {"how": j["mutant_note"], "schedule_proof_violations": j["proof"]["violations"], "proof_first": j["proof"]["first"],
                    "first": j["lockstep"]["first"][:1], "iterations": [j["lockstep"]["iterations_run"], j["lockstep"]["iterations_oracle"]]})
    j = load(jf["m3-info"])
    g.info["M3_on_admitted_deck"] = {"rc": resA["m3-info"][0], "mismatches": j and j["lockstep"]["mismatches"],
                                     "note": "expected 0: DEP1 == DEP2 on every admitted deck (equivalent mutant there)"}

    # D1: the device and the cpu lane localise the same first divergence (step, iteration, sweep, rank, phase, bin)
    cmd, jfc = points("cpu", "m1a_harin_bsbt", 1, "cpu-mut-bsbt", ["--mutant", "1"])
    rc, o = done.get(jfc, (None, "not run"))
    jc = load(jfc)
    f_c = jc and jc["replay"]["first"][:1]
    f_d = jp and jp["replay"]["first"][:1]
    g.check("D1.first_divergence_named_identically_by_cpu_lane_and_device", bool(f_c) and f_c == f_d and all(w in f_c[0] for w in ("step", "iteration", "sweep", "rank", "phase", "bin")),
            {"cpu_lane": f_c, "device": f_d, "lockstep_names_task": ((load(jf["m1-lock"]) or {}).get("lockstep") or {}).get("first", [])[:1]})

    # M6: dropped dependency edge under the shuffled executor (the slice has no WAR edge: see audit / proof counts)
    ev, killed = {}, True
    for c in ("m1a_harin_bsbt", "m1a_harin_sordup"):
        cmd, jx = lock("cpu", c, 1, "cpu-mut-dropedge", ["--backend", "cpu", "--order", "shuffled", "--seed", "1", "--mutant-drop-edge"])
        rc, o = done.get(jx, (None, "not run"))
        j = load(jx)
        killed = killed and rc == 1 and bool(j and j["lockstep"]["mismatches"] > 0 and j["proof"]["violations"] > 0)
        ev[c] = j and {"how": j["mutant_note"], "schedule_proof_violations": j["proof"]["violations"], "edges": {k: j["proof"][k] for k in ("raw", "war", "waw")},
                       "first": j["lockstep"]["first"][:1]} or tail(o)
    ev["registered_mutant"] = ("the contract registers 'one dropped WAR edge under the shuffled executor'; the audited transport slice has no WAR edge "
                               "(0 in the oracle's conflict files and in the schedule proof), so a dropped RAW dependency edge is substituted — "
                               "accepted by manager decision, ledger L0027")
    g.mutant("M6.one_dropped_dependency_edge_under_shuffled_executor", killed, ev)

    # ------------------------------------------------------------------ 10. GPU block B: V3 through swangpu, BRIDGE, hosted mutants
    # every hosted lane-validation run uses the VALIDATION host (same Fortran build, libswg_host = production objects + hooks object);
    # the release host has no hooks object and is run with the same variables to show that they change nothing there
    swangpu = os.path.join(B["cuda"], "val", "host", "swangpu")
    swangpu_release = os.path.join(B["cuda"], "host", "swangpu")
    lane_env = {"SWG_ADMIT": "implemented", "SWG_BACKEND": "cuda", "SWG_STATE_CRC": "1"}
    rc, o = sh([g.p("scripts", "run_case.sh"), "haringvliet01", "serial"], env={"SWG_RUN_ROOT": g.w("runs")}, timeout=1200, cwd=root)
    full_ok = rc == 0

    def host_job(case, tag, extra_env=None):
        e = dict(lane_env)
        e.update(extra_env or {})
        return ("host-%s-%s" % (case, tag), [run_host, swangpu, case, g.w("host", case + "-" + tag)], e)

    jobs = []
    for c in DECKS:
        jobs.append(host_job(c, "cuda", {"SWG_BRIDGE_AUDIT": "1"}))
        jobs.append(host_job(c, "cuda2", {"SWG_BRIDGE_AUDIT": "1"}))
    jobs.append(host_job(GUARD, "cuda"))
    jobs.append(host_job("haringvliet01", "cuda"))
    ns = "m1a_nonstat2"
    jobs.append(host_job(ns, "upload", {"SWG_BRIDGE": "upload"}))
    jobs.append(host_job(ns, "fb2", {"SWG_M1A_FAIL_ITER": "2", "SWG_M1A_FAIL_DISPATCH": "2"}))
    jobs.append(host_job(ns, "fb1", {"SWG_M1A_FAIL_ITER": "3", "SWG_M1A_FAIL_DISPATCH": "1"}))
    jobs.append(host_job(ns, "skipac1", {"SWG_M1A_MUTANT": "skip-ac1"}))
    jobs.append(host_job(ns, "skipac1-audit", {"SWG_M1A_MUTANT": "skip-ac1", "SWG_BRIDGE_AUDIT": "1"}))
    jobs.append(host_job(ns, "skipscatter", {"SWG_M1A_MUTANT": "skip-scatter"}))
    jobs.append(host_job(ns, "skipscatter-audit", {"SWG_M1A_MUTANT": "skip-scatter", "SWG_BRIDGE_AUDIT": "1"}))
    jobs.append(host_job("m1a_harin_bsbt", "mut-bsbt", {"SWG_M1A_MUTANT": "bsbt"}))
    e_rel = dict(lane_env)
    e_rel["SWG_M1A_MUTANT"] = "bsbt"
    e_rel["SWG_TEST_SEAM"] = "scribble-norestore"   # second-pass critic B: the seam test does not exist in the release library
    jobs.append(("host-release-hooks", [run_host, swangpu_release, "m1a_harin_bsbt", g.w("host", "m1a_harin_bsbt-release")], e_rel))
    # adversarial deck variants (tests/m1a/adv.py): serial oracle here, swangpu in the block
    adv_py = g.p("tests", "m1a", "adv.py")
    rc, o = sh(["python3", "-I", adv_py, "list"])
    ADV = [l.split("\t") for l in o.splitlines() if l.strip()]
    adv_serial = {}
    for a in ADV:
        adv_serial[a[0]] = sh(["python3", "-I", adv_py, "run", a[0], ser_exe, g.w("runs", "adv-" + a[0] + "-serial")], timeout=1500)[0]
        jobs.append(("adv-" + a[0], ["python3", "-I", adv_py, "run", a[0], swangpu, g.w("host", "adv-" + a[0] + "-cuda")], lane_env))
    rcB, oB, resB = g.gpu("blockB", jobs, timeout=3000)
    g.check("gpu.blockB_ran", rcB == 0, tail(oB, 300))

    # RELEASE: SWG_ADMIT=implemented + SWG_M1A_MUTANT=bsbt + SWG_TEST_SEAM=scribble-norestore on the release host -> Fortran path, bytes of the serial run; the hook
    # variable names do not occur in the release library; every run record names its binary
    def binaries(tag_dir):
        rr = os.path.join(tag_dir, "swg_run.jsonl")
        return sorted(set(r.get("binary") for r in (json.loads(l) for l in open(rr) if l.strip()) if r.get("type") == "dispatch")) if os.path.exists(rr) else []

    def strings_in(path):
        blob = open(path, "rb").read() if os.path.exists(path) else b""
        return {k: blob.count(k.encode()) for k in ("SWG_ADMIT", "SWG_M1A_MUTANT", "SWG_M1A_ORDER", "SWG_M1A_FAIL_ITER", "SWG_BRIDGE_AUDIT", "SWG_TEST_SEAM")}
    rc, j = cmp_run("m1a_harin_bsbt", "release", "fortran")
    lib_rel, lib_val = strings_in(os.path.join(B["cuda"], "libswg_host.so")), strings_in(os.path.join(B["cuda"], "val", "libswg_host.so"))
    host_bins = {d: binaries(g.w("host", d)) for d in sorted(os.listdir(g.w("host")))}
    bins_ok = all(v == (["release"] if (d.endswith("-default") or d.endswith("-release")) else ["validation"]) for d, v in host_bins.items())
    g.check("RELEASE.host_without_hooks_object_ignores_SWG_ADMIT_and_mutants", rc == 0 and resB["host-release-hooks"][0] == 0 and
            binaries(g.w("host", "m1a_harin_bsbt-release")) == ["release"] and sum(lib_rel.values()) == 0 and all(v > 0 for v in lib_val.values()) and bins_ok,
            {"release_host_with_SWG_ADMIT_and_mutant": {"backends": j.get("backends"), "identical_files": j.get("identical"), "problems": j.get("problems")},
             "hook_variable_names_in_release_libswg_host": lib_rel, "in_validation_libswg_host": lib_val, "binary_of_every_hosted_run": host_bins})
    g.info["binary_of_each_check"] = {
        "hosted lane validation (V3.*, BRIDGE.*, ADV.*, M1 through swangpu, M4, M5, forced fallbacks)": "validation host build/cuda/val/host/swangpu = same Fortran build + "
        "libswg_host of the production objects plus src/abi/hooks_validation.o (run records: binary=validation)",
        "gate.default_admission_*, RELEASE.host_*": "release host build/<preset>/host/swangpu (no hooks object; run records: binary=release)",
        "V0/V1/V2/D1/batch/R1/S1/F2/LAYOUT/M1-M3/M6/M7 (m1a_points, m1a_lockstep, m1a_batch, m1a_admit)": "test executables statically linked with the production objects (swgcore); "
        "options by argv, no hooks object, no hook variable read",
        "ABI.*": "m1a_abi = production objects + hooks object (SWG_ADMIT=implemented admits the gpu-implemented rows)",
        "RELEASE.production_objects_*": "m1a_abi_release = the same test source on the production objects alone"}

    ev, ok, ok3 = {}, True, True
    for c in DECKS:
        e = {}
        for tag in ("cuda", "cuda2"):
            rc, j = cmp_run(c, tag, "cuda")
            good = rc == 0 and resB["host-%s-%s" % (c, tag)][0] == 0 and j.get("dispatches", 0) >= 1 and j.get("swg_lines") == j.get("dispatches")
            ok = ok and good
            if c in GATE3:
                ok3 = ok3 and good
            e[tag] = {"identical_files": j.get("identical"), "files": sorted((j.get("files") or {}).keys()), "dispatches": j.get("dispatches"),
                      "backends": j.get("backends"), "iterations": j.get("iterations"), "swg_lines": j.get("swg_lines"), "problems": j.get("problems")}
        ev[c] = e
    g.check("V3.free_run_through_swangpu_three_stationary_decks_bytes_cuda_witnessed", ok3, {k: ev[k] for k in GATE3})
    g.check("V3.free_run_through_swangpu_rotated_and_nonstationary_bytes_cuda_witnessed", ok, {k: ev[k] for k in ev if k not in GATE3})

    # F2 fail-closed: unsupported input takes the whole-solve Fortran path, outputs identical
    ev, ok = {}, full_ok
    for c in (GUARD, "haringvliet01"):
        rc, j = cmp_run(c, "cuda", "fortran")
        ok = ok and rc == 0
        rr = [json.loads(l) for l in open(g.w("host", c + "-cuda", "swg_run.jsonl")) if l.strip()] if os.path.exists(g.w("host", c + "-cuda", "swg_run.jsonl")) else []
        ev[c] = {"identical_files": j.get("identical"), "backends": j.get("backends"), "problems": j.get("problems"),
                 "reason": [r.get("reason") for r in rr if r.get("type") == "dispatch"][:1]}
    g.check("F2.unsupported_input_takes_whole_solve_fortran_path", ok, ev)

    # adversaries: all files identical to the serial run of the same edited deck, dispatch witness as registered in adv.py
    ev, ok = {}, len(ADV) >= 4
    for name, base, want, frag, what in ADV:
        rc, j = cmp_run("adv-" + name, "cuda", serial=g.w("runs", "adv-" + name + "-serial"))
        rr = g.w("host", "adv-" + name + "-cuda", "swg_run.jsonl")
        reasons = [r.get("reason") for r in (json.loads(l) for l in open(rr) if l.strip()) if r.get("type") == "dispatch"] if os.path.exists(rr) else []
        want = want.split(",")
        good = adv_serial.get(name) == 0 and resB["adv-" + name][0] == 0 and rc == 0 and j.get("backends") == want and \
            (frag == "-" or any(b == "fortran" and frag.lower() in (r or "").lower() for b, r in zip(j.get("backends") or [], reasons)))
        ok = ok and good
        ev[name] = {"pins": what, "base_deck": base, "identical_files": j.get("identical"), "backends": j.get("backends"), "backends_wanted": want,
                    "refusal": [r for b, r in zip(j.get("backends") or [], reasons) if b == "fortran"], "problems": j.get("problems")}
    g.check("ADV.saved_state_chain_and_admission_adversaries_bytes_identical", ok, ev)

    # BRIDGE
    rc, j = cmp_run(ns, "cuda", "cuda")
    b_ok = rc == 0 and j.get("handoff") == ["upload", "device"] and j.get("bridge_audit", [None, None])[1] == {"ac2_mismatch": 0, "ac1_mismatch": 0}
    ev = {"device_handoff": {"handoff": j.get("handoff"), "bridge_audit": j.get("bridge_audit"), "identical_files": j.get("identical"), "problems": j.get("problems")}}
    rc, j = cmp_run(ns, "upload", "cuda")
    b_ok = b_ok and rc == 0 and j.get("handoff") == ["upload", "upload"]
    ev["upload_every_step"] = {"handoff": j.get("handoff"), "identical_files": j.get("identical"), "problems": j.get("problems")}
    g.check("BRIDGE.snexti_device_handoff_bitwise_over_both_steps", b_ok, ev)
    ev, f_ok = {}, True
    for tag, want in (("fb2", ["cuda", "fortran"]), ("fb1", ["fortran", "cuda"])):
        rc, j = cmp_run(ns, tag)
        i = want.index("fortran")
        crcs = (j.get("crc") or [[None] * 3] * 2)[i]
        good = rc == 0 and j.get("backends") == want and (j.get("restored") or [None, None])[i] is True and crcs[0] is not None and crcs[0] == crcs[1]
        f_ok = f_ok and good
        ev[tag] = {"backends": j.get("backends"), "restored": j.get("restored"), "state_crc_pre_restore_post": j.get("crc"), "hooks": j.get("test_hooks"),
                   "identical_files": j.get("identical"), "problems": j.get("problems")}
    g.check("BRIDGE.forced_fallback_after_device_progress_host_state_untouched", f_ok, ev)

    for name, tag, key in (("M4.skipped_SNEXTI_AC1_copy", "skipac1", "ac1_mismatch"), ("M5.skipped_boundary_scatter", "skipscatter", "ac2_mismatch")):
        rc, j = cmp_run(ns, tag, "cuda")
        rc2, j2 = cmp_run(ns, tag + "-audit")
        aud = (j2.get("bridge_audit") or [None, None])[1] or {}
        g.mutant(name, rc == 1 and j.get("backends") == ["cuda", "cuda"] and len(j.get("problems") or []) > 0 and aud.get(key, 0) > 0 and j2.get("backends") == ["cuda", "fortran"],
                 {"free_run_problems": (j.get("problems") or [])[:2], "with_bridge_audit": {"audit": aud, "backends": j2.get("backends"), "outputs_identical": rc2 == 0}})
    rc, j = cmp_run("m1a_harin_bsbt", "mut-bsbt", "cuda")
    g.info["M1_through_swangpu"] = {"outputs_differ": rc == 1, "problems": (j.get("problems") or [])[:2]}

    # ------------------------------------------------------------------ 11. schedule vs the access audit of the oracle
    if "audit" not in skip:
        os.makedirs(g.w("audit"), exist_ok=True)
        ev, ok, war = {}, True, 0
        for c, extra in (("m1a_harin_sordup", []), ("m1a_nonstat2", ["--one-step"])):
            rc, o = sh([g.p("tests", "m1a", "audit_sched.sh"), c, g.cap(c), g.w("audit", c), os.path.join(B["cpu"], "swg-replay")] + extra, timeout=5400, cwd=root)
            line = [l for l in o.splitlines() if l.startswith("AUDIT ")]
            ok = ok and rc == 0 and bool(line)
            ev[c] = line and line[0] or tail(o)
            if line:
                war += int(line[0].split("war_edges=")[1])
        g.check("sched.level_schedule_satisfies_audited_conflicts_of_the_oracle", ok, ev)
        g.info["war_edges_in_audited_conflict_files"] = war

    # ------------------------------------------------------------------ 12. S1 / timing [M] (one lock hold)
    if "timing" not in skip:
        tdir = g.w("timing")
        script = r'''
set -e
export LC_ALL=C
X="$1"; C="$2"; T="$3"; H="$4"; RH="$5"; CPUS="$6"
nvidia-smi --query-gpu=name,driver_version,memory.used,utilization.gpu --format=csv,noheader > "$T/gpu_before.txt"
run() { name="$1"; shift; SWG_T0_NS=$(date +%s%N) CUDA_DISABLE_PTX_JIT=1 taskset -c "$CPUS" "$X" "$C" --backend cuda --json "$T/$name.json" "$@" > "$T/$name.out"; }
run warmup
for i in 1 2 3 4 5; do run b1_$i --force 20; done
for i in 1 2 3; do run b8_$i --force 20 --batch 8; done
# COLD: page cache of the executable and the capsule evicted before each trial, CUDA compute cache off
sync "$X" "$C"
for i in 1 2 3 4 5; do
  dd if="$X" iflag=nocache count=0 status=none; dd if="$C" iflag=nocache count=0 status=none
  fincore --bytes --noheadings -o RES,SIZE,FILE "$X" "$C" > "$T/cold_$i.fincore"
  CUDA_CACHE_DISABLE=1 run cold_$i
done
nvidia-smi --query-gpu=name,driver_version,memory.used,utilization.gpu --format=csv,noheader > "$T/gpu_after.txt"
'''
        x = os.path.join(B["cuda"], "m1a_batch")
        rc, o = sh([g.p("scripts", "gpu_run.sh"), "--label", LANE, "--timeout", "900", "--wait", "7200", "--", "bash", "-c", script, "timing", x, g.cap(TIMING_DECK), tdir,
                    swangpu, run_host, host("SWG_CPUS_TIMING")], timeout=8400)
        cold = [load(os.path.join(tdir, "cold_%d.json" % i)) for i in range(1, 6)]
        if rc == 0 and all(cold):
            def med(v):
                v = sorted(v)
                return v[len(v) // 2]

            def summ(names):
                js = [load(os.path.join(tdir, n + ".json")) for n in names]
                per = [med(j["iteration_seconds"][1:]) for j in js]
                return {"runs": len(js), "iterations_each": len(js[0]["iteration_seconds"]), "wall_ms_per_iteration_median_of_runs": 1e3 * med(per),
                        "wall_ms_per_iteration_min_max": [1e3 * min(per), 1e3 * max(per)], "first_iteration_ms": [1e3 * j["iteration_seconds"][0] for j in js],
                        # ADR-0003 (design v1.4): ms per iteration and host launches per iteration on this card, against D = levels
                        "ms_per_iteration": 1e3 * med(per), "host_launches_per_iteration": js[0]["iteration_launches"][1],
                        "launches_per_iteration": js[0]["iteration_launches"][1], "level_launches_per_iteration": js[0]["exec"]["launches"] // len(js[0]["iteration_seconds"]),
                        "d2h_convergence_record_bytes_per_iteration": js[0]["exec"]["conv_d2h_bytes"] // max(1, js[0]["exec"]["conv_d2h_transfers"]),
                        "arena_bytes": js[0]["arena_bytes"], "budget_bytes": js[0]["budget_bytes"]}
            s1s = [j["timeline_s"]["first_sweep_start"] for j in cold]
            s1d = [j["timeline_s"]["first_sweep_done"] for j in cold]
            timing = {"label": "[M] measured", "commit": commit, "dirty": dirty, "deck": TIMING_DECK,
                      "card": open(os.path.join(tdir, "gpu_before.txt")).read().split(",")[0].strip(), "executor": "reference: one launch per level, 128 threads per block",
                      "build": "cuda strict (%s, --fmad=false), CUDA_DISABLE_PTX_JIT=1" % ARCH, "cpus": host("SWG_CPUS_TIMING"),
                      "gpu_before": open(os.path.join(tdir, "gpu_before.txt")).read().strip(), "gpu_after": open(os.path.join(tdir, "gpu_after.txt")).read().strip(),
                      "gpu_state": "machine-wide lock held; idleness is whatever gpu_before shows (shared host)",
                      "B1": summ(["b1_%d" % i for i in range(1, 6)]), "B8": summ(["b8_%d" % i for i in range(1, 4)]),
                      "S1_cold": {"trials": 5, "caches": "executable + capsule evicted from the page cache before each trial (dd iflag=nocache; fincore RES recorded), CUDA_CACHE_DISABLE=1",
                                  "process_to_first_sweep_start_s": s1s, "process_to_first_sweep_done_s": s1d,
                                  "timeline_of_slowest": max(cold, key=lambda j: j["timeline_s"]["first_sweep_done"])["timeline_s"],
                                  "exec_seconds_of_slowest": {k: max(cold, key=lambda j: j["timeline_s"]["first_sweep_done"])["exec"].get(k)
                                                              for k in ("seconds_context", "seconds_arena", "seconds_upload", "seconds_first_launch")},
                                  "page_cache_resident_bytes": [open(os.path.join(tdir, "cold_%d.fincore" % i)).read().split() for i in range(1, 6)]}}
            json.dump(timing, open(os.path.join(g.out, "timing_m1a_transport.json"), "w"), indent=1)
            g.numbers["timing"] = timing
            g.check("S1.every_cold_trial_process_to_first_executing_sweep_le_0.5s", max(s1d) <= 0.5 and len(s1d) == 5, {"first_sweep_start_s": s1s, "first_sweep_done_s": s1d})
        else:
            g.check("S1.every_cold_trial_process_to_first_executing_sweep_le_0.5s", False, tail(o))
        # hosted S1 context (reported, not gated): seconds inside the first dispatch of the hosted run
        rr = g.w("host", TIMING_DECK + "-cuda", "swg_run.jsonl")
        if os.path.exists(rr):
            d = [json.loads(l) for l in open(rr) if l.strip()]
            d = [x for x in d if x.get("type") == "dispatch"]
            if d and d[0].get("solve"):
                g.numbers["hosted_first_dispatch_seconds"] = d[0]["solve"]["seconds"]

    # ------------------------------------------------------------------ 13. sanitizer and debug-check builds
    if "asan" not in skip:
        ev, ok = {}, True
        for t in ("capsule", "sched", "arena", "abi", "probe"):
            rc, o = sh(PIN + ["timeout", "1200", os.path.join(B["cpu-asan"], "test_" + t)], env={"SWG_BACKEND": "cpu"}, cwd=g.w("json"))
            ok = ok and rc == 0
            ev["test_" + t] = rc
        for c in ("m1a_refrac", "m1a_nonstat2"):
            cmd, jx = lock("cpu-asan", c, 1, "asan", ["--backend", "cpu"])
            rc, o = done.get(jx, (None, "not run"))
            ok = ok and rc == 0
            ev["lockstep_" + c] = rc if rc == 0 else tail(o)
            cmd, jx = points("cpu-asan", c, 1, "asan")
            rc, o = done.get(jx, (None, "not run"))
            ok = ok and rc == 0
            ev["points_" + c] = rc if rc == 0 else tail(o)
        g.check("asan.unit_tests_lockstep_point_replay_clean", ok, ev)
    if "debug" not in skip:
        resD = resA
        ev, ok = {}, True
        for c in ("m1a_refrac", "m1a_nonstat2"):
            j = load(jf[("dbg", c)])
            good = resD["dbg-" + c][0] == 0 and j and j["lockstep"]["mismatches"] == 0 and j["lockstep"]["exec"].get("canary_checks", 0) > 0
            ok = ok and bool(good)
            ev[c] = j and {"mismatches": j["lockstep"]["mismatches"], "canary_checks": j["lockstep"]["exec"].get("canary_checks"),
                           "crc": j["lockstep"]["final_crc"], "crc_release": crc.get(c + ".1", {}).get("cuda-free")} or tail(resD["dbg-" + c][1])
            ok = ok and bool(j) and j["lockstep"]["final_crc"] == crc.get(c + ".1", {}).get("cuda-free")
        g.check("debug.cuda_slot_canaries_intact_and_same_bytes", ok, ev)

    # ------------------------------------------------------------------ 14. the m0-core gate stays green (unmodified)
    if "m0core" not in skip:
        rc, o = sh([g.p("scripts", "gate_m0_core.sh"), "--out", g.w("m0_core")], timeout=4 * 3600, cwd=root)
        j = load(g.w("m0_core", "gate.json"))
        g.check("m0-core.gate_still_green_unmodified", rc == 0 and bool(j and j.get("pass")),
                j and {"pass": j.get("pass"), "checks": len(j.get("checks", {})), "failed": [k for k, v in j.get("checks", {}).items() if not v.get("pass")]} or tail(o))

    return finish(g, commit, dirty, t_start, skip)


def finish(g, commit, dirty, t_start, skip):
    # owner rule 2026-12-05: regenerable bulk does not outlive the gate; the JSONs and logs stay
    if not getattr(g, "keep", False):
        for sub in ("audit", "m0_core"):
            for dp, dn, fn in os.walk(g.w(sub)) if os.path.isdir(g.w(sub)) else []:
                for n in fn:
                    if n in ("report.txt", "check.log", "conflicts.log", "gate.json") and os.path.getsize(os.path.join(dp, n)) < (4 << 20):
                        os.makedirs(g.w("json", sub), exist_ok=True)
                        os.replace(os.path.join(dp, n), g.w("json", sub, os.path.relpath(os.path.join(dp, n), g.w(sub)).replace(os.sep, "__")))
        for sub in ("fixtures", "runs", "capsules", "host", "timing", "audit", "m0_core"):
            if os.path.isdir(g.w(sub)):
                sh(["rm", "-r", g.w(sub)])
    need_mutants = ["M1.bsbt_coefficient_times_1_plus_eps", "M2.one_upwind_read_from_the_wrong_time_level", "M3.sprosd_guard_on_DEP2_instead_of_DEP1",
                    "M4.skipped_SNEXTI_AC1_copy", "M5.skipped_boundary_scatter", "M6.one_dropped_dependency_edge_under_shuffled_executor",
                    "M7.missing_duplicate_extra_oracle_record_or_nonfinite_word",
                    "M8.point_replay_inexact_group_or_field_census_exchanged_extents_or_nonfinite_word"]
    complete = not skip
    checks_ok = bool(g.checks) and all(c["pass"] for c in g.checks.values())
    mutants_ok = all(m in g.mutants and g.mutants[m]["killed"] for m in need_mutants)
    res = {"lane": LANE, "gate": "scripts/gate_m1a_transport.sh", "commit": commit, "dirty": dirty,
           "utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "wall_s": round(time.time() - t_start, 1),
           "pass": checks_ok and mutants_ok and complete and not dirty, "complete": complete, "skipped": sorted(skip),
           "checks_passed": sum(c["pass"] for c in g.checks.values()), "checks_total": len(g.checks),
           "mutants_killed": sum(m["killed"] for m in g.mutants.values()), "mutants_required": len(need_mutants),
           "tolerances": "none (every comparison is bitwise / bytewise)",
           "checks": g.checks, "mutants": g.mutants, "numbers": g.numbers, "info": g.info}
    os.makedirs(g.out, exist_ok=True)
    path = os.path.join(g.out, "gate.json")
    json.dump(res, open(path, "w"), indent=1)
    print("[gate] %s: %d/%d checks, %d/%d mutants killed, complete=%s, dirty=%s -> %s (%s)" %
          ("PASS" if res["pass"] else "FAIL", res["checks_passed"], res["checks_total"], res["mutants_killed"], res["mutants_required"], complete, dirty,
           path, "%.0f s" % res["wall_s"]), flush=True)
    return 0 if res["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
