#!/usr/bin/env python3
"""Oracle cases, engine plans and scoring of the inverse-batch gate (lane m2-inverse-engine, scripts/gate_m2_inverse.sh).

  gate_m2.py oracle  <work> <wave> [--jobs N]   pristine serial SWAN 41.51 runs of one wave (resumable per case)
  gate_m2.py capsule <work> <name> <swangpu>    dispatch-entry capsule of an oracle deck (hosted front end, cpu)
  gate_m2.py plans   <work>                     batch_tool plan JSONs of every engine run
  gate_m2.py check   <work> <run>               one batch_tool result vs the oracle -> res/check_<run>.json
  gate_m2.py score   <work> <gate.json>         aggregate every evidence file (strict JSON) -> gate.json, exit 0 iff PASS
  gate_m2.py scorer-selftest <work> <out.json> <gate.sh>
                                                negative tests of the scorer and of the gate's .done discipline on a copy
                                                of the real evidence (pass 1 of the gate must PASS; every probe of the
                                                Block-3 Pass-1 critic must FAIL)

The base deck is tests/cases/m1b_surf (synthetic surf-breaking deck of lane m1b-fixtures: IBOT=1 JONSWAP, ISURF=1,
IQUAD=2, wet/dry beach). Every variant changes ONLY the bottom file and the group parameters the engine carries
(SET LEVEL, BREAKING CONSTANT alpha gamma, FRICTION JONSWAP cfjon), INIT HOTSTART (warm / reset cases) or the W
boundary (BOUNDSPEC ... VARIABLE, nest-ingestion case). Outputs requested: the unformatted hotfile (AC2 bit for
bit) and one BLOCK .mat of every quantity of the zero-copy ROI path. Variants are deterministic (fixed seed).
"""
import hashlib, json, math, os, re, shutil, struct, subprocess, sys, time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "oracle", "tools"))
import caseman  # noqa: E402

BASE = os.path.join(ROOT, "tests", "cases", "m1b_surf")
MXC, MYC = 61, 31
DEPMIN = np.float32(0.05)
# SwgRoiQty order of batch_tool's ROI dump -> the MAT-5 variable SWAN writes (OVSNAM)
QNAMES = ["Hsig", "Tm01", "RTpeak", "TPsmoo", "Dir", "Dspr", "Qb", "Ssurf", "Ubot", "PkDir", "Depth", "Urms"]
BLOCK_Q = "DEP HS TM01 RTP TPS DIR PDIR DSPR QB DISSURF UBOT URMS"
SENTINEL = 0x7F800001  # SWRMAT NANVAL (swanout2.ftn:2909, 3027-3032)
NVAR = 65
BND_VAR = "BOUNDSPEC SIDE W CCW VARIABLE PAR 0. 1.6 9. 5. 25. 1500. 2.6 12. 18. 15."


def die(msg):
    print("[gate_m2] FAIL " + msg, file=sys.stderr, flush=True)
    sys.exit(2)


# ---- strict evidence JSON (FINDINGS E21a) -----------------------------------------------------------------------
def _pf(s):
    v = float(s)
    if not math.isfinite(v):
        raise ValueError("non-finite number literal " + s)
    return v


def _pc(s):
    raise ValueError("forbidden JSON constant " + s)


def _nodup(pairs):
    o = {}
    for k, v in pairs:
        if k in o:
            raise ValueError("duplicate JSON key %r" % (k,))
        o[k] = v
    return o


def loads_strict(txt):
    return json.loads(txt, parse_float=_pf, parse_constant=_pc, object_pairs_hook=_nodup)


def load_strict(path):
    with open(path) as f:
        txt = f.read()
    if not txt.strip():
        raise ValueError(path + ": empty")
    o = loads_strict(txt)
    if not isinstance(o, dict) or not o:
        raise ValueError(path + ": not a non-empty object")
    return o


def dump(path, o):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(o, f, indent=1, sort_keys=True, allow_nan=False)
    os.replace(tmp, path)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# ---- variants ---------------------------------------------------------------------------------------------------
def base_bot():
    v = np.array(open(os.path.join(BASE, "m1b_surf.bot")).read().split(), dtype=np.float64)
    if v.size != MXC * MYC:
        die("base bottom size")
    return v.reshape(MYC, MXC)


def fmt_bot(d):
    return "\n".join(" ".join("%.3f" % x for x in row) for row in d) + "\n"


def variants():
    """name -> dict(bot=2-D depth [MYC][MXC] (rounded to 0.001), wlev, alpha, gamma, cfjon, what)"""
    b = base_bot()
    X, Y = np.meshgrid(np.arange(MXC), np.arange(MYC))
    P = dict(wlev=0.0, alpha=1.0, gamma=0.73, cfjon=0.038)
    out = {}

    def add(i, d, what, **kw):
        p = dict(P)
        p.update(kw)
        out["v%02d" % i] = dict(bot=np.round(d, 3), what=what, **p)

    def bump(cx, cy, w, a):
        return a * np.exp(-(((X - cx) / w) ** 2 + ((Y - cy) / w) ** 2))

    add(0, b, "base deck")
    add(1, b + 0.25, "shoreline +0.25 m: rewets 2 beach columns")
    add(2, b - 0.2, "shoreline -0.2 m: dries the last wet column")
    isl = b - bump(30, 15, 3.5, 4.5)
    add(3, isl, "bar island: bar crest raised above DEPMIN (interior dry cells, rewetting/drying vs v00)")
    lag = b.copy()
    lag[:, 58:] = 0.4
    lag[8:22, 57] = 0.03
    add(4, lag, "lagoon behind a dry dune: isolated wet pockets landward of dry cells")
    ex = b.copy()
    ex[:16, 56] = 0.05
    ex[16:, 56] = 0.051
    ex[5:25:3, 40] = 0.05
    add(5, ex, "cells at exactly DEPMIN (0.05, dry: DEP2 <= DEPMIN) next to 0.051 (wet)")
    add(6, b, "gamma 0.6", gamma=0.6)
    add(7, b, "alpha 1.2, cfjon 0.067", alpha=1.2, cfjon=0.067)
    add(8, b, "SET LEVEL 0.15 (rewets)", wlev=0.15)
    add(9, b, "SET LEVEL -0.1 (dries)", wlev=-0.1)
    rng = np.random.default_rng(20261206)
    for i in range(10, NVAR):
        d = b + round(float(rng.uniform(-0.25, 0.35)), 2) + rng.uniform(-0.004, 0.004) * (Y - 15)
        for _ in range(int(rng.integers(1, 4))):
            d = d + bump(float(rng.uniform(18, 56)), float(rng.uniform(0, 30)), float(rng.uniform(1.5, 5.0)),
                         float(rng.choice([-1, 1]) * rng.uniform(0.4, 2.6)))
        d[:, 0] = b[:, 0]  # the W boundary column stays deep (BOUNDSPEC rows wet)
        dr = np.round(d, 3)
        near = np.abs(dr - 0.05) < 0.012
        dr[near & (rng.random(dr.shape) < 0.5)] = 0.05
        add(i, dr, "random shoreline/bar/island/tilt + exact-DEPMIN cells", wlev=float(rng.choice([0.0, 0.0, 0.1, -0.05, 0.2])),
            alpha=float(rng.choice([0.8, 1.0, 1.2])), gamma=round(float(rng.uniform(0.55, 0.9)), 2),
            cfjon=float(rng.choice([0.019, 0.038, 0.067])))
    return out


# ---- oracle cases -------------------------------------------------------------------------------------------------
def cases():
    """name -> dict(var=<variant>, hot=<source oracle case of INIT HOTSTART or None>, bnd=<BOUNDSPEC line or None>, wave)"""
    c = {}
    for v in variants():
        c[v] = dict(var=v, hot=None, bnd=None, wave="A")
    c["w_isl2base"] = dict(var="v00", hot="v03", bnd=None, wave="W1")    # warm: island state -> base (rewetting)
    c["w_base2isl"] = dict(var="v03", hot="v00", bnd=None, wave="W1")    # warm: base state -> island (drying)
    c["w_shore"] = dict(var="v01", hot="v02", bnd=None, wave="W1")       # reset-from: dry shoreline state -> wet shoreline
    c["w_again"] = dict(var="v03", hot="w_base2isl", bnd=None, wave="W2")  # warm restart of a converged warm state
    c["bnd_var"] = dict(var="v00", hot=None, bnd=BND_VAR, wave="B")      # nest-boundary ingestion
    c["bnd_var_isl"] = dict(var="v03", hot=None, bnd=BND_VAR, wave="B")
    return c


def deck(name, cs, var):
    lines = open(os.path.join(BASE, "INPUT.swn")).read().splitlines()
    out = []
    for ln in lines:
        u = ln.strip().upper()
        if u.startswith(("POINTS", "TABLE", "SPEC ")):
            continue
        if u.startswith("BLOCK"):
            ln = "BLOCK 'COMPGRID' NOHEAD 'out.mat' LAYOUT 3 XP YP " + BLOCK_Q
        elif u.startswith("HOTFILE"):
            ln = "HOTFILE 'out.hot' UNFORMATTED"
        elif u.startswith("BREAKING"):
            ln = "BREAKING CONSTANT %s %s" % (repr(var["alpha"]), repr(var["gamma"]))
        elif u.startswith("FRICTION"):
            ln = "FRICTION JONSWAP CONSTANT %s" % repr(var["cfjon"])
        elif u.startswith("BOUNDSPEC") and cs["bnd"]:
            ln = cs["bnd"]
        out.append(ln)
        if u.startswith("PROJ") and var["wlev"] != 0.0:
            out.append("SET LEVEL=%s" % repr(var["wlev"]))
        if u.startswith("READINP") and cs["hot"]:
            out.append("INIT HOTSTART 'src.hot' UNFORMATTED")
    return "\n".join(out) + "\n"


def stage(rundir, name, cs, var, work):
    if os.path.isdir(rundir):
        shutil.rmtree(rundir)
    os.makedirs(rundir)
    with open(os.path.join(rundir, "INPUT"), "w") as f:
        f.write(deck(name, cs, var))
    with open(os.path.join(rundir, "m1b_surf.bot"), "w") as f:
        f.write(fmt_bot(var["bot"]))
    if cs["hot"]:
        src = os.path.join(work, "oracle", cs["hot"] + ".hot")
        if not os.path.exists(src):
            die("%s: source hotfile %s missing (wave order)" % (name, src))
        shutil.copyfile(src, os.path.join(rundir, "src.hot"))


def run_oracle(work, name, cpu):
    """one serial oracle case -> oracle/<name>.{hot,mat,json}; the run directory is deleted"""
    cs = cases()[name]
    var = variants()[cs["var"]]
    exe = os.path.join(ROOT, "oracle", "build", "serial", "swan.exe")
    rd = os.path.join(work, "run", name)
    stage(rd, name, cs, var, work)
    t0 = time.time()
    with open(os.path.join(rd, "console.log"), "w") as log:
        rc = subprocess.call(["timeout", "900", "nice", "-n", "19", "taskset", "-c", cpu, exe], cwd=rd, stdout=log,
                             stderr=subprocess.STDOUT)
    wall = time.time() - t0
    if rc != 0 or not os.path.exists(os.path.join(rd, "norm_end")):
        die("oracle %s rc=%d (no norm_end) in %s" % (name, rc, rd))
    pr = caseman.parse_print(os.path.join(rd, "PRINT"))
    if pr["severe_errors"]:
        die("oracle %s: severe errors" % name)
    od = os.path.join(work, "oracle")
    os.makedirs(od, exist_ok=True)
    for ext in ("hot", "mat"):
        shutil.copyfile(os.path.join(rd, "out." + ext), os.path.join(od, name + "." + ext))
    with open(os.path.join(rd, "m1b_surf.bot"), "rb") as f:
        botsha = hashlib.sha256(f.read()).hexdigest()
    shutil.copyfile(os.path.join(rd, "m1b_surf.bot"), os.path.join(od, name + ".bot"))
    rec = dict(case=name, var=cs["var"], hot=cs["hot"], bnd=cs["bnd"], what=var["what"], wlev=var["wlev"], alpha=var["alpha"],
               gamma=var["gamma"], cfjon=var["cfjon"], iterations=pr["iterations"], accuracy=[a for a, _ in pr["accuracy_log"]],
               wall_s=round(wall, 3), exe_sha256=sha(exe), bot_sha256=botsha,
               hot_sha256=sha(os.path.join(od, name + ".hot")), mat_sha256=sha(os.path.join(od, name + ".mat")),
               dry_cells=int(np.sum(var["bot"] + var["wlev"] <= 0.05)), exact_depmin_cells=int(np.sum(var["bot"] == 0.05)))
    shutil.rmtree(rd)
    dump(os.path.join(od, name + ".json"), rec)
    return rec


def cmd_oracle(work, wave, jobs):
    cpus = os.environ.get("SWG_CPUS", "0").split(",")
    todo = [n for n, c in cases().items() if c["wave"] == wave and not os.path.exists(os.path.join(work, "oracle", n + ".json"))]
    print("[gate_m2] oracle wave %s: %d cases to run on cpus %s" % (wave, len(todo), ",".join(cpus)), flush=True)
    jobs = max(1, min(jobs, len(cpus)))
    procs = []
    while todo or procs:
        while todo and len(procs) < jobs:
            n = todo.pop(0)
            used = {c for _, c in procs}
            cpu = next(c for c in cpus if c not in used)
            p = subprocess.Popen([sys.executable, os.path.abspath(__file__), "_one", work, n, cpu])
            procs.append((p, cpu))
        p, cpu = procs[0]
        rc = p.wait()
        procs.pop(0)
        if rc != 0:
            for q, _ in procs:
                q.wait()
            die("oracle job failed")
    print("[gate_m2] oracle wave %s done" % wave, flush=True)


def cmd_capsule(work, name, swangpu):
    """capsule <prefix>.0001.swgc of oracle deck <name> (hosted front end, SWG_BACKEND=cpu: the capsule is the
    dispatch-entry state the engine reproduces; the front end's own solve is not used)"""
    if name in cases():
        cs = cases()[name]
        var = variants()[cs["var"]]
    else:
        die("capsule: unknown case " + name)
    rd = os.path.join(work, "run", "cap_" + name)
    stage(rd, name, cs, var, work)
    capd = os.path.join(work, "cap")
    os.makedirs(capd, exist_ok=True)
    env = dict(os.environ, SWG_BACKEND="cpu", SWG_CAPSULE=os.path.join(capd, name), SWG_CAPSULE_MAX="1")
    with open(os.path.join(rd, "console.log"), "w") as log:
        rc = subprocess.call(["timeout", "900", "nice", "-n", "19", "taskset", "-c", os.environ.get("SWG_CPUS", "0"), os.path.abspath(swangpu)],
                             cwd=rd, stdout=log, stderr=subprocess.STDOUT, env=env)
    cap = os.path.join(capd, name + ".0001.swgc")
    if rc != 0 or not os.path.exists(cap):
        die("capsule %s rc=%d" % (name, rc))
    shutil.rmtree(rd)
    print("[gate_m2] capsule %s" % cap, flush=True)


# ---- engine plans -------------------------------------------------------------------------------------------------
def group(work, g, case, device=False):
    v = variants()[cases()[case]["var"]]
    return dict(g=g, bot=os.path.join(work, "oracle", case + ".bot"), wlev=v["wlev"], psurf1=v["alpha"], psurf2=v["gamma"],
                cfjon=v["cfjon"], device=device)


def plans(work):
    """run -> dict(plan, capacity, groups, backend, compares: [(slot, oracle case)])"""
    O = lambda c: os.path.join(work, "oracle", c + ".hot")  # noqa: E731
    R = lambda run, s: os.path.join(work, "roi", "%s_s%02d.f32" % (run, s))  # noqa: E731
    P = {}

    def simple(run, backend, cs_list, ngroups=None, slot_groups=None, device_half=False):
        cap = len(slot_groups) if slot_groups else len(cs_list)
        G = ngroups or len(cs_list)
        groups = [group(work, g, cs_list[g], device=device_half and g % 2 == 1) for g in range(G)]
        sg = slot_groups or list(range(cap))
        steps = [dict(op="assign", slots=list(range(cap)), groups=sg), dict(op="init", slots=list(range(cap)), mode="cold"),
                 dict(op="solve", slots=list(range(cap)))]
        comp = []
        for s in range(cap):
            steps.append(dict(op="compare", slot=s, hot=O(cs_list[sg[s]]), roi=R(run, s)))
            comp.append((s, cs_list[sg[s]]))
        P[run] = dict(plan=dict(groups=groups, steps=steps), capacity=cap, groups=G, backend=backend, compares=comp)

    simple("b1_cpu", "cpu", ["v01"])
    simple("b1_cuda", "cuda", ["v01"])
    simple("b1base_cuda", "cuda", ["v00"])
    v8 = ["v%02d" % i for i in range(8)]
    simple("b8_cpu", "cpu", v8)
    simple("b8_cuda", "cuda", v8)
    simple("b8g2_cuda", "cuda", ["v05", "v08"], ngroups=2, slot_groups=[0, 1, 0, 1, 1, 0, 0, 1])
    simple("b65_cuda", "cuda", ["v%02d" % i for i in range(NVAR)], device_half=True)
    # warm / reset-from / history reset (oracle: INIT HOTSTART of the source case's hotfile)
    for be in ("cpu", "cuda"):
        run = "warm_" + be
        groups = [group(work, 0, "v03"), group(work, 1, "v00"), group(work, 2, "v02"), group(work, 3, "v01")]
        # slot 3 first solves v01 cold: its reset-from below must not inherit that solve's convergence history
        steps = [dict(op="assign", slots=[0, 1, 2, 3], groups=[0, 1, 2, 3]), dict(op="init", slots=[0, 1, 2, 3], mode="cold"),
                 dict(op="solve", slots=[0, 1, 2, 3]),
                 dict(op="compare", slot=0, hot=O("v03")), dict(op="compare", slot=1, hot=O("v00")), dict(op="compare", slot=2, hot=O("v02")),
                 dict(op="compare", slot=3, hot=O("v01")),
                 dict(op="assign", slots=[0, 1], groups=[1, 0]),
                 dict(op="init", slots=[3], mode="reset", src=[2]),
                 dict(op="init", slots=[0, 1], mode="warm"),
                 dict(op="solve", slots=[0, 1, 3]),
                 dict(op="compare", slot=0, hot=O("w_isl2base"), roi=R(run, 0)), dict(op="compare", slot=1, hot=O("w_base2isl"), roi=R(run, 1)),
                 dict(op="compare", slot=3, hot=O("w_shore"), roi=R(run, 3)),
                 dict(op="init", slots=[1], mode="warm"), dict(op="solve", slots=[1]),
                 dict(op="compare", slot=1, hot=O("w_again"), roi=R(run, 11))]
        P[run] = dict(plan=dict(groups=groups, steps=steps), capacity=4, groups=4, backend=be,
                      compares=[(0, "v03"), (1, "v00"), (2, "v02"), (3, "v01"), (0, "w_isl2base"), (1, "w_base2isl"), (3, "w_shore"),
                                (1, "w_again")])
    # nest boundary ingestion (rows of the variable-boundary deck's capsule through SwgNestBndDesc)
    for be in ("cpu", "cuda"):
        run = "bnd_" + be
        cap = os.path.join(work, "cap", "bnd_var.0001.swgc")
        groups = [group(work, 0, "bnd_var"), group(work, 1, "bnd_var_isl")]
        steps = [dict(op="assign", slots=[0, 1, 2], groups=[0, 1, 0]), dict(op="boundary", slot=0, capsule=cap),
                 dict(op="boundary", slot=1, capsule=cap), dict(op="init", slots=[0, 1, 2], mode="cold"), dict(op="solve", slots=[0, 1, 2]),
                 dict(op="compare", slot=0, hot=O("bnd_var"), roi=R(run, 0)), dict(op="compare", slot=1, hot=O("bnd_var_isl"), roi=R(run, 1)),
                 dict(op="compare", slot=2, hot=O("v00"))]
        P[run] = dict(plan=dict(groups=groups, steps=steps), capacity=3, groups=2, backend=be,
                      compares=[(0, "bnd_var"), (1, "bnd_var_isl"), (2, "v00")])
    # update_bathymetry vs SWAN: every group's tables vs the dispatch-entry capsule of its own deck
    for be in ("cpu", "cuda"):
        run = "tables_" + be
        groups = [group(work, g, c, device=(be == "cuda" and g % 2 == 1)) for g, c in enumerate(TABLE_CASES)]
        steps = [dict(op="tables", g=g, capsule=os.path.join(work, "cap", c + ".0001.swgc")) for g, c in enumerate(TABLE_CASES)]
        P[run] = dict(plan=dict(groups=groups, steps=steps), capacity=len(TABLE_CASES), groups=len(TABLE_CASES), backend=be, compares=[],
                      tables=list(enumerate(TABLE_CASES)))
    return P


# cases whose cold capsule is the reference of the update_bathymetry table check (rewetting, drying, island, lagoon,
# exact DEPMIN, alpha/cfjon, SET LEVEL +/-, random variants)
TABLE_CASES = ["v01", "v02", "v03", "v04", "v05", "v07", "v08", "v09", "v10", "v11", "v12", "v13"]

MUTANTS = {  # id: (name, run whose plan kills it)
    1: ("kscip_coefficient", "b1_cuda"),
    2: ("dry_test_lt_instead_of_le", "b8_cuda"),
    3: ("stale_task_state", "b1_cuda"),
    4: ("stale_convergence_history", "warm_cuda"),
    5: ("base_gamma_in_group", "b8_cuda"),
    6: ("roi_qb_ubot_swap", "b1_cuda"),
    7: ("boundary_row_shift", "bnd_cuda"),
}


def cmd_plans(work):
    pd = os.path.join(work, "plans")
    os.makedirs(pd, exist_ok=True)
    os.makedirs(os.path.join(work, "roi"), exist_ok=True)
    meta = {}
    for run, p in plans(work).items():
        dump(os.path.join(pd, run + ".json"), p["plan"])
        meta[run] = dict(capacity=p["capacity"], groups=p["groups"], backend=p["backend"], compares=p["compares"], tables=p.get("tables", []))
    dump(os.path.join(pd, "index.json"), dict(runs=meta, mutants={str(k): list(v) for k, v in MUTANTS.items()}))
    print(" ".join("%s:%s:%d:%d" % (r, m["backend"], m["capacity"], m["groups"]) for r, m in meta.items()))


# ---- check one engine run ---------------------------------------------------------------------------------------------
def load_mat5(path):
    """SWAN MAT-5 block file -> {name: uint32 [MYK][MXK]} (raw bits; same reader as tests/roi/mkfixture.py)"""
    b = open(path, "rb").read()
    if len(b) < 128 or b[126:128] != b"IM":
        die(path + ": not a little-endian MAT-5 file")
    out, o = {}, 128
    while o < len(b):
        t, n = struct.unpack_from("<II", b, o)
        if t != 14:
            die("%s: element type %d" % (path, t))
        payload, o = b[o + 8:o + 8 + n], o + 8 + ((n + 7) // 8) * 8
        p, sub = 0, []
        while p < len(payload):
            tt, nn = struct.unpack_from("<II", payload, p)
            if tt >> 16:
                sub.append((tt & 0xFFFF, payload[p + 4:p + 4 + (tt >> 16)]))
                p += 8
            else:
                sub.append((tt, payload[p + 8:p + 8 + nn]))
                p += 8 + ((nn + 7) // 8) * 8
        dims = np.frombuffer(sub[1][1], "<i4")
        name = sub[2][1].decode("latin-1")
        if sub[3][0] != 7 or len(dims) != 2:
            die("%s: %s is not a 2-D single matrix" % (path, name))
        out[name] = np.ascontiguousarray(np.frombuffer(sub[3][1], "<u4").reshape(tuple(int(d) for d in dims), order="F"))
    return out


def roi_compare(binp, matp, ovexcv):
    v = np.fromfile(binp, "<u4")
    if v.size != MXC * MYC * 12:
        return dict(error="roi size %d" % v.size)
    v = v.reshape(MXC * MYC, 12)
    m = load_mat5(matp)
    ov = np.asarray(ovexcv, "<f4").view("<u4")
    res, total, mism, exc = {}, 0, 0, 0
    for q, nm in enumerate(QNAMES):
        e = m[nm].reshape(-1)
        got = v[:, q]
        is_exc = e == SENTINEL
        ok = np.where(is_exc, got == ov[q], (got == e) & (got != ov[q]))
        res[nm] = dict(values=int(e.size), mismatch=int(np.sum(~ok)), exception=int(np.sum(is_exc)))
        total += int(e.size)
        mism += int(np.sum(~ok))
        exc += int(np.sum(is_exc))
    return dict(values=total, mismatch=mism, exception=exc, per_qty=res)


def cmd_check(work, run, out=None):
    idx = load_strict(os.path.join(work, "plans", "index.json"))
    base = run.split("@")[0]
    meta = idx["runs"][base]
    r = load_strict(os.path.join(work, "res", "tool_%s.json" % run))
    cmps = [s for s in r["steps"] if s["op"] == "compare"]
    solves = [s for s in r["steps"] if s["op"] == "solve"]
    # walk the steps: every compare refers to the latest receipt of its slot before it
    last = {}
    pairs = []
    for s in r["steps"]:
        if s["op"] == "solve":
            for rc in s["receipts"]:
                last[rc["slot"]] = rc
        elif s["op"] == "compare":
            pairs.append((s, last.get(s["slot"])))
    tabs = [s for s in r["steps"] if s["op"] == "tables"]
    if len(tabs) != len(meta["tables"]):
        die("%s: %d table checks, plan has %d" % (run, len(tabs), len(meta["tables"])))
    tchecks = []
    for s, (g, case) in zip(tabs, meta["tables"]):
        o = load_strict(os.path.join(work, "oracle", case + ".json"))
        diff = sum(s[k] for k in ("dep2", "wet", "kwave", "cgo", "sinh2", "sbot", "task_state"))
        tchecks.append(dict(g=g, case=case, compared=s["compared"], mismatch=diff, sbot_on=s["sbot_on"], dry_tasks=s["dry_tasks"],
                            dry_cells=o["dry_cells"], exact_depmin_cells=o["exact_depmin_cells"],
                            detail={k: s[k] for k in ("dep2", "wet", "kwave", "cgo", "sinh2", "sbot", "task_state")},
                            **{"pass": s["compared"] > 0 and diff == 0}))
    if len(pairs) != len(meta["compares"]):
        die("%s: %d compares, plan has %d" % (run, len(pairs), len(meta["compares"])))
    checks = []
    for (s, rc), (slot, case) in zip(pairs, meta["compares"]):
        o = load_strict(os.path.join(work, "oracle", case + ".json"))
        c = dict(slot=slot, case=case, ac2_words=s.get("ac2_words", 0), ac2_mismatch=s.get("ac2_mismatch", -1),
                 rows_mismatch=s.get("rows_mismatch", -1), first_k=s.get("first_k", -1))
        c["oracle_iterations"] = o["iterations"]
        c["iterations"] = rc["iterations"] if rc else -1
        c["status"] = rc["status"] if rc else -1
        c["why"] = rc["why"] if rc else "no receipt"
        acc = ["%.2f" % a for a in rc["accur"][1:]] if rc else []
        oac = ["%.2f" % a for a in o["accuracy"]]
        c["accuracy_equal"] = acc == oac
        c["accuracy_engine"] = acc
        c["accuracy_oracle"] = oac
        c["icond"] = rc["icond"] if rc else -1
        c["intgrl_underflow"] = rc["intgrl_underflow"] if rc else 0
        if "roi" in s:
            c["roi"] = roi_compare(s["roi"], os.path.join(work, "oracle", case + ".mat"), s["ovexcv"])
            c["roi_wet"] = s.get("roi_wet", -1)
        ok = (c["ac2_words"] > 0 and c["ac2_mismatch"] == 0 and c["iterations"] == o["iterations"] and c["status"] in (0, 1)
              and c["accuracy_equal"] and ("roi" not in c or (c["roi"].get("values", 0) > 0 and c["roi"].get("mismatch", 1) == 0)))
        c["pass"] = bool(ok)
        checks.append(c)
    upd = [dict(g=u["g"], accepted=u["accepted"], why=u["why"], device=u["device"], seconds=u["seconds"]) for u in r["updates"]]
    res = dict(run=run, backend=r["backend"], capacity=r["capacity"], groups=r["groups"], mutant=r["mutant"],
               updates_accepted=sum(1 for u in upd if u["accepted"]), updates=len(upd), refused=[u for u in upd if not u["accepted"]],
               compares=len(checks), passed=sum(1 for c in checks if c["pass"]),
               ac2_words=sum(c["ac2_words"] for c in checks), ac2_mismatch=sum(max(0, c["ac2_mismatch"]) for c in checks),
               roi_values=sum(c.get("roi", {}).get("values", 0) for c in checks),
               roi_mismatch=sum(c.get("roi", {}).get("mismatch", 0) for c in checks),
               iteration_mismatch=sum(1 for c in checks if c["iterations"] != c["oracle_iterations"]),
               intgrl_underflow_cases_pass=sum(1 for c in checks if c["intgrl_underflow"] > 0 and c["pass"]),
               solve_seconds=[x for s in solves for x in s["seconds"]], stats=r["stats"], checks=checks,
               create_seconds=r["create_seconds"], self_check_seconds=r["self_check_seconds"])
    res["tables"] = tchecks
    res["table_words"] = sum(c["compared"] for c in tchecks)
    res["table_mismatch"] = sum(c["mismatch"] for c in tchecks)
    res["pass"] = (res["compares"] == len(meta["compares"]) and res["passed"] == res["compares"] and res["updates_accepted"] == res["updates"]
                   and (res["ac2_words"] > 0 or (tchecks and res["table_words"] > 0)) and all(c["pass"] for c in tchecks))
    dump(out or os.path.join(work, "res", "check_%s.json" % run), res)
    print("[gate_m2] check %s: %s (%d/%d compares, AC2 %d/%d words differ, ROI %d/%d values differ, iteration mismatches %d, "
          "tables %d/%d words differ)" % (run, "PASS" if res["pass"] else "FAIL", res["passed"], res["compares"], res["ac2_mismatch"],
                                          res["ac2_words"], res["roi_mismatch"], res["roi_values"], res["iteration_mismatch"],
                                          res["table_mismatch"], res["table_words"]), flush=True)
    return res


# ---- score ------------------------------------------------------------------------------------------------------------
RUNS_CPU = ["b1_cpu", "b8_cpu", "warm_cpu", "bnd_cpu", "tables_cpu"]
RUNS_CUDA = ["b1_cuda", "b1base_cuda", "b8_cuda", "b8g2_cuda", "b65_cuda", "warm_cuda", "bnd_cuda", "tables_cuda"]
MIN_KILLED = 6
B65_GROUPS = 65  # b65_cuda: B = 65 > 64 with G = B (one group per slot)
PROFILE_NAMES = ("FIX-WD-5", "TNF-MART-5", "TNF-LASA-5", "TNF-MEDA-10", "TNF-PORI-10")  # python/swg_batch/tiler.py PROFILES
PY_TESTS = {"py_asan.json": 5, "py_cuda.json": 11}  # test_engine.py: E1-E4 + E6 per backend (+ E5 cuda)


def check_profiles(pr, need):
    """Per-profile invariants of tests/batch/profiles.py (exact profile set, never a stale `complete` flag)."""
    if not need(pr is not None and isinstance(pr.get("profiles"), dict), "profiles.json missing / malformed"):
        return
    P = pr["profiles"]
    need(set(P) == set(PROFILE_NAMES), "profiles: set %s != %s" % (sorted(P), sorted(PROFILE_NAMES)))
    need(pr.get("pass") is True and pr.get("complete") is True, "profiles: pass/complete flags")
    for n in PROFILE_NAMES:
        r = P.get(n)
        if not need(isinstance(r, dict), "profile %s missing" % n):
            continue
        need(r.get("pass") is True, "profile %s FAIL" % n)
        need((r.get("created_at_device_capacity") or {}).get("arena_eq_plan") is True, "profile %s: arena != plan" % n)
        if n == "FIX-WD-5":
            need(r.get("oracle_slot0_mismatch") == 0 and r.get("oracle_slot1_mismatch") == 0 and (r.get("oracle_slot0_words") or 0) > 0,
                 "profile FIX-WD-5: oracle slots 0/1 differ or not compared")
            need((r.get("receipts_warm") or {}).get("icond") == [4], "profile FIX-WD-5: warm receipts not ICOND = 4")
        if n in ("TNF-MEDA-10", "TNF-PORI-10"):
            need(isinstance(r.get("sha_single"), list) and len(r["sha_single"]) == 4 and r.get("sha_single") == r.get("sha_two")
                 and r.get("variants_distinct") is True, "profile %s: multi-tile != single-tile" % n)


def cmd_score(work, outp, require_selftest=True):
    """Pre-registered criteria (lane contract m2-inverse-engine, scripts/gate_m2_inverse.sh header). Exit 0 iff PASS."""
    res = os.path.join(work, "res")
    fails = []
    g = dict(format="swg-gate-m2-inverse-1", lane="m2-inverse-engine", commit=open(os.path.join(work, "commit")).read().strip(),
             dirty_files=int(open(os.path.join(work, "dirty")).read().strip()))

    def need(cond, what):
        if not cond:
            fails.append(what)
        return cond

    def L(name):
        try:
            return load_strict(os.path.join(res, name))
        except Exception as e:  # noqa: BLE001
            fails.append("%s: %s" % (name, e))
            return None

    def rc_of(run):
        try:
            return int(open(os.path.join(res, "tool_%s.rc" % run)).read().strip())
        except Exception:  # noqa: BLE001
            return -1

    def raw_ok(run, c):
        """The raw batch_tool JSON of a run exists, is strict JSON and is the run its derived check describes."""
        try:
            t = load_strict(os.path.join(res, "tool_%s.json" % run))
        except Exception as e:  # noqa: BLE001
            fails.append("tool_%s.json: %s" % (run, e))
            return False
        same = all(t.get(k) == c.get(k) for k in ("backend", "capacity", "groups", "mutant")) and isinstance(t.get("steps"), list)
        return need(same, "%s: raw tool JSON does not match its check" % run)

    need(g["dirty_files"] == 0, "dirty checkout")
    st = L("static.json")
    if st:
        g["static"] = st
        need(st["nonzero_spills"] == 0 and st["ptx_files"] == 0 and st["abi_mismatch"] == 0 and st["libstdcxx_dependency"] == 0
             and st["stack_local_nonzero"] == 0 and st["batch_kernels"] >= 8 and st["cubins"] >= 1, "static criteria")
    u = {}
    for n in ("unit_asan.json", "unit_cuda.json"):
        d = L(n)
        u[n] = d and dict(passed=d["pass"], failed=d["fail"], u0=[c for c in d["checks"] if c["check"].startswith("U0")],
                          u7_admission_refusals=sum(1 for c in d["checks"] if c["check"].startswith("U7") and c["pass"]))
        need(d is not None and d["fail"] == 0 and d["pass"] > 40, n + " failed")
        # canAIry_waves (e): 8 patched capsules x (cpu [+ cuda]) creates + 8 patches
        need(d is not None and u[n]["u7_admission_refusals"] >= (24 if n == "unit_cuda.json" else 16), n + ": U7 (e) admission refusals missing")
    need(u.get("unit_cuda.json") and len(u["unit_cuda.json"]["u0"]) == 1 and u["unit_cuda.json"]["u0"][0]["pass"], "U0 device sinhf missing or failed")
    sh = L("sinhf.json")
    need(sh is not None and sh["mismatches"] == 0 and sh["mismatches_negative"] == 0 and sh["floats"] > 1000000000, "sinhf_exhaustive")
    g["unit"], g["sinhf_exhaustive"] = u, sh
    # engine vs oracle
    runs, tot = {}, dict(compares=0, ac2_words=0, ac2_mismatch=0, roi_values=0, roi_mismatch=0, iteration_mismatch=0)
    cases_passed = set()
    for r in RUNS_CPU + RUNS_CUDA:
        c = L("check_%s.json" % r) if rc_of(r) == 0 else None
        need(rc_of(r) == 0, "%s: batch_tool rc %d" % (r, rc_of(r)))
        if c is None:
            fails.append("%s: no check" % r)
            continue
        if not raw_ok(r, c):
            continue
        need(c["pass"], "%s: FAIL" % r)
        runs[r] = {k: c[k] for k in ("backend", "capacity", "groups", "compares", "passed", "ac2_words", "ac2_mismatch", "roi_values",
                                       "roi_mismatch", "iteration_mismatch", "intgrl_underflow_cases_pass", "solve_seconds", "table_words",
                                       "table_mismatch")}
        for k in tot:
            tot[k] += c[k]
        for x in c["checks"]:
            if x["pass"]:
                cases_passed.add(x["case"])
            runs[r].setdefault("icond4", 0)
            runs[r]["icond4"] += 1 if (x["icond"] == 4 and x["pass"]) else 0
    g["engine_runs"], g["engine_total"] = runs, tot
    need(runs.get("b65_cuda", {}).get("compares") == 65 and runs.get("b65_cuda", {}).get("capacity") == 65
         and runs.get("b65_cuda", {}).get("groups") == B65_GROUPS, "B = 65 (> 64, G = B = 65) not compared")
    need(runs.get("b8g2_cuda", {}).get("groups") == 2, "G < B run missing")
    for r in ("tables_cpu", "tables_cuda"):
        need(runs.get(r, {}).get("table_words", 0) > 0 and runs[r]["table_mismatch"] == 0, r + ": update_bathymetry tables != SWAN capsule tables")
    need(sum(r.get("icond4", 0) for r in runs.values()) >= 8, "warm / reset (ICOND = 4) cases")
    need(sum(r.get("intgrl_underflow_cases_pass", 0) for r in runs.values()) >= 1, "engine-covered SINTGRL arm not exercised (branch assert)")
    # rewetting / drying / exact DEPMIN / SET LEVEL / parameter coverage among passed cases
    meta = {}
    for n in cases_passed:
        try:
            meta[n] = load_strict(os.path.join(work, "oracle", n + ".json"))
        except Exception:  # noqa: BLE001
            pass
    base = meta.get("v00", {}).get("dry_cells", -1)
    cov = dict(rewetting=sum(1 for m in meta.values() if 0 <= m["dry_cells"] < base),
               drying=sum(1 for m in meta.values() if m["dry_cells"] > base >= 0),
               exact_depmin=sum(1 for m in meta.values() if m["exact_depmin_cells"] > 0),
               set_level=sum(1 for m in meta.values() if m["wlev"] != 0), gamma=sum(1 for m in meta.values() if m["gamma"] != 0.73),
               cfjon=sum(1 for m in meta.values() if m["cfjon"] != 0.038), hotstart=sum(1 for m in meta.values() if m["hot"]),
               variable_boundary=sum(1 for m in meta.values() if m["bnd"]), cases=len(meta))
    g["coverage"] = cov
    need(all(cov[k] >= 1 for k in cov) and cov["cases"] >= 70, "coverage %s" % cov)
    # mutants
    mut, killed = {}, 0
    c0 = L("check_b1_cuda@m0.json") if rc_of("b1_cuda@m0") == 0 else None
    need(c0 is not None and c0["pass"] and raw_ok("b1_cuda@m0", c0), "mutant control (m0) does not pass")
    for m, (name, run) in MUTANTS.items():
        rn = "%s@m%d" % (run, m)
        rc = rc_of(rn)
        c = None
        if rc == 0:
            try:
                c = load_strict(os.path.join(res, "check_%s.json" % rn))
                t = load_strict(os.path.join(res, "tool_%s.json" % rn))
                if not all(t.get(x) == c.get(x) for x in ("backend", "capacity", "groups", "mutant")) or c.get("mutant") != m:
                    c = None
            except Exception:  # noqa: BLE001
                c = None
        diff = c is not None and c["compares"] > 0 and c["ac2_words"] > 0 and (
            c["ac2_mismatch"] > 0 or c["roi_mismatch"] > 0 or c["iteration_mismatch"] > 0 or any(not x["accuracy_equal"] for x in c["checks"]))
        k = rc == 0 and diff
        killed += k
        mut[name] = dict(run=rn, rc=rc, killed=bool(k), ac2_mismatch=c and c["ac2_mismatch"], roi_mismatch=c and c["roi_mismatch"],
                         accuracy_log_differs=c is not None and any(not x["accuracy_equal"] for x in c["checks"]))
    g["mutants"] = dict(control_pass=bool(c0 and c0["pass"]), killed=killed, total=len(MUTANTS), detail=mut)
    need(killed >= MIN_KILLED, "mutants killed %d < %d" % (killed, MIN_KILLED))
    for n in ("py_asan.json", "py_cuda.json"):
        d = L(n)
        g[n[:-5]] = d and dict(tests=d["ntests"], checks=d["checks"], failed=d["failed"], cuda=d["cuda"])
        need(d is not None and d["pass"] and d["failed"] == 0 and d["ntests"] == PY_TESTS[n], n + " failed")
    pr = L("profiles.json")
    g["profiles"] = pr and pr.get("profiles")
    check_profiles(pr, need)
    if require_selftest:
        st = L("scorer_selftest.json")
        g["scorer_selftest"] = st and dict(probes=st.get("probes"), failed=st.get("failed"))
        need(st is not None and st.get("pass") is True and st.get("failed") == [] and (st.get("probes") or 0) >= 20, "scorer selftest")
    try:
        g["wall_s"] = int(open(os.path.join(res, "wall_s")).read())
    except Exception:  # noqa: BLE001
        pass
    g["fails"] = fails
    g["verdict"] = "PASS" if not fails else "FAIL"
    dump(outp, g)
    print("[gate_m2] %s (%d failures)%s" % (g["verdict"], len(fails), "".join("\n  - " + f for f in fails)), flush=True)
    return not fails


def cmd_scorer_selftest(work, outp, gate_sh):
    """Negative tests of cmd_score and of the gate's done_step on a copy of the real evidence (Block-3 Pass-1
    m2inv/scorer-probe.json): the unmodified copy must PASS, every probe must FAIL (or, for a mutant run's failure,
    count the mutant as not killed)."""
    import tempfile
    res0 = os.path.join(work, "res")
    out, failed = [], []

    def score(path, label, expect_pass, killed=None):
        o = os.path.join(path, "probe.json")
        import contextlib, io
        with contextlib.redirect_stdout(io.StringIO()):
            ok = cmd_score(path, o, require_selftest=False)
        g = load_strict(o)
        k = g.get("mutants", {}).get("killed")
        good = ok == expect_pass and (killed is None or k == killed)
        out.append(dict(probe=label, verdict=g["verdict"], expected="PASS" if expect_pass else "FAIL", mutants_killed=k,
                        fails=g["fails"][:4], ok=good))
        if not good:
            failed.append(label)
        return k

    with tempfile.TemporaryDirectory(dir=work) as tmp:
        os.symlink(os.path.join(work, "oracle"), os.path.join(tmp, "oracle"))
        res = os.path.join(tmp, "res")
        os.makedirs(res)
        for n in ("commit", "dirty"):
            shutil.copyfile(os.path.join(work, n), os.path.join(tmp, n))
        for f in os.listdir(res0):
            if f.endswith((".json", ".rc")) and f != "scorer_selftest.json":
                shutil.copyfile(os.path.join(res0, f), os.path.join(res, f))
        k0 = score(tmp, "clean evidence", True)

        def mutate(name, fn, label, expect_pass=False, killed=None):
            p = os.path.join(res, name)
            orig = open(p, "rb").read() if os.path.exists(p) else None
            fn(p, orig)
            score(tmp, label, expect_pass, killed)
            if orig is None:
                if os.path.exists(p):
                    os.remove(p)
            else:
                open(p, "wb").write(orig)

        def write(body):
            return lambda p, o: open(p, "w").write(body)

        def inject(body):
            return lambda p, o: open(p, "w").write(o.decode().replace("{", "{\"probe\":" + body + ",", 1))

        def rm(p, o):
            os.remove(p)

        for rc in (124, 2, 139):
            mutate("tool_b1_cuda.rc", write("%d\n" % rc), "b1_cuda rc=%d with stale passing check" % rc)
            mutate("tool_b1_cuda@m1.rc", write("%d\n" % rc), "b1_cuda@m1 rc=%d: mutant not killed" % rc, expect_pass=k0 - 1 >= MIN_KILLED,
                   killed=k0 - 1)
            mutate("tool_b1_cuda@m0.rc", write("%d\n" % rc), "mutant control rc=%d" % rc)
        for label, body in (("duplicate ok", '{"ok":false,"ok":true}'), ("duplicate seconds with overflow", '{"seconds":1e309,"seconds":1.0}'),
                            ("overflow", '{"seconds":1e309}'), ("nan", '{"seconds":NaN}'), ("infinity", '{"seconds":Infinity}')):
            mutate("check_b1_cuda.json", inject(body), "check JSON: " + label)
            mutate("tool_b1_cuda.json", inject(body), "raw tool JSON: " + label)
            mutate("profiles.json", inject(body), "profiles JSON: " + label)
        mutate("check_b1_cuda.json", rm, "missing check JSON")
        mutate("tool_b1_cuda.json", rm, "missing raw tool JSON with past derived check")
        mutate("tool_b1_cuda@m0.json", rm, "missing raw tool JSON of the mutant control")
        mutate("profiles.json", rm, "missing profiles.json")

        def edit_json(fn):
            def f(p, o):
                d = loads_strict(o.decode())
                fn(d)
                open(p, "w").write(json.dumps(d))
            return f

        mutate("profiles.json", edit_json(lambda d: d["profiles"].pop("TNF-PORI-10")), "missing Tenerife profile with stale complete flag")
        mutate("profiles.json", edit_json(lambda d: d["profiles"].__setitem__("TNF-XTRA-1", dict(d["profiles"]["TNF-MART-5"]))),
               "extra profile")
        mutate("profiles.json", edit_json(lambda d: d["profiles"]["TNF-PORI-10"].__setitem__("sha_two", ["0"] * 4)),
               "PORI two tiles != one tile with stale pass flags")
        mutate("profiles.json", edit_json(lambda d: d["profiles"]["FIX-WD-5"].__setitem__("oracle_slot1_mismatch", 3)),
               "FIX-WD-5 oracle mismatch with stale pass flags")
        mutate("check_b65_cuda.json", edit_json(lambda d: d.__setitem__("groups", 1)), "B65 groups=1 falsely labelled as B=G")
        mutate("tool_b65_cuda.json", edit_json(lambda d: d.__setitem__("groups", 1)), "B65 raw tool JSON groups=1")
        mutate("py_cuda.json", edit_json(lambda d: d.__setitem__("ntests", d["ntests"] - 1)), "python cuda test missing")
    # the gate's .done discipline: done_step accepts only a marker written by mark() after a passing step
    fn = [ln for ln in open(gate_sh).read().splitlines() if ln.startswith(("done_step()", "mark()"))]
    with tempfile.TemporaryDirectory(dir=work) as tmp:
        os.makedirs(os.path.join(tmp, "done"))
        marker = os.path.join(tmp, "done", "S5_probe")
        for label, body, want in (("missing .done", None, 1), ("stale timestamp-only .done", "1970-01-01T00:00:00Z\n", 1),
                                  ("failed .done", "rc=139\n", 1), ("mark() .done", "MARK", 0)):
            if os.path.exists(marker):
                os.remove(marker)
            if body == "MARK":
                subprocess.run(["bash", "-c", "\n".join(fn) + '\nmark "$1"', "probe", "S5_probe"], env=dict(os.environ, WORK=tmp), check=True)
            elif body is not None:
                open(marker, "w").write(body)
            rc = subprocess.run(["bash", "-c", "\n".join(fn) + '\ndone_step "$1"', "probe", "S5_probe"], env=dict(os.environ, WORK=tmp)).returncode
            good = (rc == 0) == (want == 0)
            out.append(dict(probe="done_step: " + label, rc=rc, expected_rc=want, ok=good))
            if not good:
                failed.append("done_step: " + label)
        # a failing tool run never leaves a marker (the S5 / S6 loops mark only on tool() success)
        txt = open(gate_sh).read()
        good = re.search(r"\|\| true\s*\n\s*\}", txt[txt.index("tool() {"):txt.index("RUNS_CPU=(")]) is None and \
            "if tool " in txt and "mark \"S5_$r\"" in txt
        out.append(dict(probe="tool(): no `|| true`, marks only on success", ok=bool(good)))
        if not good:
            failed.append("tool() marks on failure")
    r = dict(probes=len(out), failed=failed, results=out, **{"pass": not failed and len(out) >= 20})
    dump(outp, r)
    print("[gate_m2] scorer selftest %s: %d probes, %d failed%s" % ("PASS" if r["pass"] else "FAIL", len(out), len(failed),
                                                                  "".join("\n  - " + f for f in failed)), flush=True)
    return r["pass"]


def main():
    a = sys.argv[1:]
    if len(a) >= 2 and a[0] == "oracle":
        jobs = int(a[a.index("--jobs") + 1]) if "--jobs" in a else 2
        cmd_oracle(a[1], a[2], jobs)
    elif len(a) == 4 and a[0] == "_one":
        run_oracle(a[1], a[2], a[3])
    elif len(a) == 4 and a[0] == "capsule":
        cmd_capsule(a[1], a[2], a[3])
    elif len(a) == 2 and a[0] == "plans":
        cmd_plans(a[1])
    elif len(a) == 4 and a[0] == "scorer-selftest":
        sys.exit(0 if cmd_scorer_selftest(a[1], a[2], a[3]) else 1)
    elif len(a) == 3 and a[0] == "score":
        sys.exit(0 if cmd_score(a[1], a[2]) else 1)
    elif len(a) == 3 and a[0] == "check":
        r = cmd_check(a[1], a[2])
        sys.exit(0 if r["pass"] else 1)
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
