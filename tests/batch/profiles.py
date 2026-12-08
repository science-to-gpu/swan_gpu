#!/usr/bin/env python3
"""Tenerife inverse profiles through swg_batch.BatchEngine (lane m2-inverse-engine; run by scripts/gate_m2_inverse.sh).

  profiles.py prep <work> <swangpu> [--profiles P1,...]   CPU only: decks, capsules (hosted front end), FIX-WD-5 oracle
  profiles.py run  <work> <out.json> [--profiles P1,...]  GPU: tiling, latency, oracle and multi-tile checks; deletes
                                                          each profile's capsule / hotfiles when it is done

Synthetic decks at the five m2-inverse profiles of python/swg_batch/tiler.py (CIRCLE 36 0.04 0.5 30 -> MDC 36,
MSC 31; 50 m meshes; a W-E beach profile with bar, along-shore variation and a dry beach; JONSWAP W boundary;
BREAKING CONSTANT 1.0 0.73, FRICTION JONSWAP 0.038, IQUAD 2, NUM STOPC STAT n; SET NAUTICAL, boundary from 265 deg).
The capsule does not export BNAUT (host/src/swghost.f90): ROI plans of these decks pass bnaut = 1 explicitly. Each deck is generated, its
dispatch-entry capsule written by the hosted front end (swangpu, SWG_BACKEND=cpu), used, and deleted.

  every profile  exact arena bytes (swg_batch_plan_bytes) and auto_capacity at 11 GiB and 32 GiB budgets [I: planned]
                 and at this card's free memory [M: the engine is created at that capacity, arena == plan]
  FIX-WD-5       B = 64, G = 64 cold solve of 64 bathymetry/parameter variants: latency [M] (create, update, solve,
                 extract), slot 0 (base) and slot 1 (variant) == pristine serial SWAN 41.51 hotfile bitwise; then a
                 warm continuation (all 64 groups perturbed, INIT warm) latency [M]
  MEDA / PORI    multi-tile == single-tile: 4 variants solved as one tile (B = 4) and as two tiles (B = 2) give
                 bitwise identical AC2 (sha256 per variant); ITERMX 2 (tiling identity, not convergence)
"""
import gc, hashlib, json, os, shutil, subprocess, sys, time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "python"))
sys.path.insert(0, os.path.join(ROOT, "tools", "swgio"))
sys.path.insert(0, HERE)

from swg_batch import engine as E  # noqa: E402
from swg_batch import tiler  # noqa: E402
import swg_batch as sb  # noqa: E402
from hotfile import read_hotfile  # noqa: E402
import gate_m2 as G  # noqa: E402

GIB = 1 << 30
DX = 50.0


def bathy(nx, ny, seed=0, shift=0.0, bumps=0):
    x = np.arange(nx) * DX
    y = np.arange(ny) * DX
    X, Y = np.meshgrid(x, y)
    L = (nx - 1) * DX
    d = 16.0 * (1.0 - X / L) ** 1.3 - 0.7 + shift                      # beach: dry at the E edge
    d -= 2.2 * np.exp(-(((X - 0.62 * L) / (0.05 * L + DX)) ** 2))     # bar
    d += 0.35 * np.sin(2 * np.pi * Y / max(DX, (ny - 1) * DX)) * (X / L)
    rng = np.random.default_rng(seed)
    for _ in range(bumps):
        cx, cy = rng.uniform(0.3, 0.85) * L, rng.uniform(0, 1) * (ny - 1) * DX
        w, a = rng.uniform(2, 6) * DX, rng.choice([-1, 1]) * rng.uniform(0.3, 1.5)
        d += a * np.exp(-(((X - cx) / w) ** 2 + ((Y - cy) / w) ** 2))
    d[:, 0] = np.maximum(d[:, 0], 12.0)
    return np.round(d, 3)


def deck(nx, ny, itermx, hot=True):
    xl, yl = (nx - 1) * DX, (ny - 1) * DX
    return "\n".join([
        "PROJ 'tnf' 'M2'",
        "$ lane m2-inverse-engine synthetic Tenerife-profile deck (tests/batch/profiles.py)",
        "SET NAUTICAL",  # docs/CANAIRY_WAVES_HANDOFF.md §5 convention (directions: coming from, clockwise from north)
        "CGRID 0. 0. 0. %.1f %.1f %d %d CIRCLE 36 0.04 0.5 30" % (xl, yl, nx - 1, ny - 1),
        "INPGRID BOTTOM 0. 0. 0. %d %d %.1f %.1f" % (nx - 1, ny - 1, DX, DX),
        "READINP BOTTOM 1. 'tnf.bot' 3 0 FREE",
        "BOUND SHAPESPEC JONSWAP 3.3 PEAK DSPR DEGREES",
        "BOUNDSPEC SIDE W CCW CONSTANT PAR 1.8 10.0 265. 20.",  # nautical 265 = Cartesian 5 (270 - 5)
        "SET MAXERR 3",
        "OFF WCAP",
        "BREAKING CONSTANT 1.0 0.73",
        "FRICTION JONSWAP CONSTANT 0.038",
        "NUM STOPC 0.005 0.01 0.005 99.5 STAT %d" % itermx,
        "COMPUTE",
    ] + (["HOTFILE 'out.hot' UNFORMATTED"] if hot else []) + ["STOP", ""])


def stage(rd, nx, ny, itermx, d):
    if os.path.isdir(rd):
        shutil.rmtree(rd)
    os.makedirs(rd)
    open(os.path.join(rd, "INPUT"), "w").write(deck(nx, ny, itermx))
    open(os.path.join(rd, "tnf.bot"), "w").write(G.fmt_bot(d))


def run(exe, rd, env=None, timeout=3600):
    t0 = time.time()
    with open(os.path.join(rd, "console.log"), "w") as log:
        rc = subprocess.call(["timeout", str(timeout), "nice", "-n", "19", "taskset", "-c", os.environ.get("SWG_CPUS", "0"), exe],
                             cwd=rd, stdout=log, stderr=subprocess.STDOUT, env=dict(os.environ, **(env or {})))
    if rc != 0 or not os.path.exists(os.path.join(rd, "norm_end")):
        G.die("%s rc=%d in %s" % (exe, rc, rd))
    return time.time() - t0


def capsule(work, swangpu, name, nx, ny, itermx):
    rd = os.path.join(work, "run", "prof_" + name)
    stage(rd, nx, ny, itermx, bathy(nx, ny))
    pre = os.path.join(work, "cap", "prof_" + name)
    os.makedirs(os.path.dirname(pre), exist_ok=True)
    wall = run(swangpu, rd, dict(SWG_BACKEND="cpu", SWG_CAPSULE=pre, SWG_CAPSULE_MAX="1"))
    shutil.rmtree(rd)
    return pre + ".0001.swgc", wall


def hot_ac2(path, mcgrd):
    h = read_hotfile(path)
    mdc, msc = h["ac2"].shape[0], h["ac2"].shape[1]
    hv = np.asarray(h["ac2"], "<f4").view("<u4").reshape(mdc * msc, -1, order="F")
    kidx = np.array([int(k) for k in h["index"].ravel() if k != 1]) - 1
    return hv.T, kidx


def sha_slot(eng, s):
    a = eng.download(s)
    h = hashlib.sha256(a.tobytes()).hexdigest()
    del a
    return h


def tiling(rec, cap, name):
    """exact bytes and capacities"""
    b1, b2 = E.plan_bytes(cap, 1, 1), E.plan_bytes(cap, 2, 2)
    rec["bytes_b1"], rec["bytes_per_case_g_eq_b"] = b1, b2 - b1
    free, total = tiler.device_budget(0)
    rec["device_free"], rec["device_total"] = free, total
    for label, budget in (("11GiB", 11 * GIB), ("32GiB", 32 * GIB), ("device_free_minus_256MiB", free - (256 << 20))):
        r = E.auto_capacity(cap, budget, 1000)
        rec["auto_" + label] = dict(capacity=r["capacity"], bytes=r["bytes"], budget=budget, tiles_for_1000=r["ntiles"],
                                    next_bytes=E.plan_bytes(cap, r["capacity"] + 1, r["capacity"] + 1))
    a = rec["auto_device_free_minus_256MiB"]
    cap_dev = a["capacity"]
    t0 = time.time()
    with E.BatchEngine(cap, capacity=cap_dev, groups=cap_dev, backend="cuda", budget_bytes=a["budget"]) as eng:
        rec["created_at_device_capacity"] = dict(capacity=cap_dev, arena_bytes=eng.info["arena_bytes"],
                                                 arena_eq_plan=eng.info["arena_bytes"] == a["bytes"], create_s=round(time.time() - t0, 3))
    gc.collect()
    m = tiler.model(name)
    mb = tiler.plan(m, 1000, 11 * GIB)[0]
    rec["tiler_model_11GiB"] = {k: mb[k] for k in mb if isinstance(mb[k], (int, float))}


ITERMX = {"FIX-WD-5": 15, "TNF-MEDA-10": 2, "TNF-PORI-10": 2}


def fix_variants(nx, ny):
    vars_ = [bathy(nx, ny)] + [bathy(nx, ny, seed=s, shift=float(np.random.default_rng(s).uniform(-0.2, 0.3)), bumps=3) for s in range(1, 64)]
    gam = [0.73] + [round(float(np.random.default_rng(100 + s).uniform(0.6, 0.85)), 2) for s in range(1, 64)]
    return vars_, gam


def prep(work, swangpu, want):
    """CPU-only phase: every capsule, and the FIX-WD-5 oracle hotfiles of slots 0 and 1 (resumable per file)"""
    pp = os.path.join(work, "prof_prep.json")
    meta = G.load_strict(pp) if os.path.exists(pp) else {}
    exe = os.path.join(ROOT, "oracle", "build", "serial", "swan.exe")
    for name in want:
        nx, ny = tiler.PROFILES[name][:2]
        cap = os.path.join(work, "cap", "prof_%s.0001.swgc" % name)
        if not os.path.exists(cap):
            meta[name + ".capsule_s"] = round(capsule(work, swangpu, name, nx, ny, ITERMX.get(name, 1))[1], 3)
        if name == "FIX-WD-5":
            vars_, gam = fix_variants(nx, ny)
            for i in (0, 1):
                hot = os.path.join(work, "fix_o%d.hot" % i)
                if os.path.exists(hot):
                    continue
                rd = os.path.join(work, "run", "fix_o%d" % i)
                stage(rd, nx, ny, 15, vars_[i])
                if gam[i] != 0.73:
                    p = os.path.join(rd, "INPUT")
                    txt = open(p).read().replace("BREAKING CONSTANT 1.0 0.73", "BREAKING CONSTANT 1.0 %s" % repr(gam[i]))
                    with open(p, "w") as f:
                        f.write(txt)
                meta["FIX-WD-5.oracle_s_%d" % i] = round(run(exe, rd), 3)
                shutil.copyfile(os.path.join(rd, "out.hot"), hot + ".tmp")
                os.replace(hot + ".tmp", hot)
                shutil.rmtree(rd)
        G.dump(pp, meta)
        print("[profiles] prep %s done" % name, flush=True)


def fixwd5(work, rec, meta):
    nx, ny = tiler.PROFILES["FIX-WD-5"][:2]
    cap = os.path.join(work, "cap", "prof_FIX-WD-5.0001.swgc")
    rec["capsule_s"] = meta.get("FIX-WD-5.capsule_s")
    for i in (0, 1):
        rec["oracle_s_%d" % i] = meta.get("FIX-WD-5.oracle_s_%d" % i)
    tiling(rec, cap, "FIX-WD-5")
    vars_, gam = fix_variants(nx, ny)
    hots = {i: os.path.join(work, "fix_o%d.hot" % i) for i in (0, 1)}
    T = {}
    t0 = time.time()
    eng = E.BatchEngine(cap, capacity=64, groups=64, backend="cuda")
    T["create"] = time.time() - t0
    s = sb.Stream()
    try:
        bots = [np.asarray(v, np.float32).ravel() for v in vars_]
        t0 = time.time()
        for g in range(64):
            eng.update_bathymetry(g, bots[g], gamma=gam[g])
        T["update_64_groups"] = time.time() - t0
        slots = list(range(64))
        eng.assign(slots, slots)
        eng.init(slots, "cold")
        t0 = time.time()
        rc = eng.solve(slots)
        T["solve_cold_b64"] = time.time() - t0
        plan = eng.roi_plan(np.arange(nx * ny, dtype=np.int32)[:: max(1, (nx * ny) // 256)][:256], sb.CANONICAL9, params=dict(bnaut=1))
        t0 = time.time()
        eng.extract(plan, slots, stream=s)
        out = plan.download(stream=s)
        T["extract_download_b64_256roi"] = time.time() - t0
        rec["receipts_cold"] = dict(iterations=[r["iterations"] for r in rc], status=[r["status_name"] for r in rc],
                                    failed=sum(1 for r in rc if r["status"] == 2))
        rec["roi_values_finite"] = bool(np.isfinite(out["values"]).all())
        for i in (0, 1):
            hv, kidx = hot_ac2(hots[i], eng.mcgrd)
            a = eng.download(i).view(np.uint32)
            rec["oracle_slot%d_words" % i] = int(hv.size)
            rec["oracle_slot%d_mismatch" % i] = int(np.sum(a[kidx] != hv))
            os.remove(hots[i])
        iters = sum(r["iterations"] for r in rc)
        rec["cold_case_iterations"] = iters
        # warm continuation: every group perturbed (+2 cm), ICOND = 4 from each slot's own state
        t0 = time.time()
        for g in range(64):
            eng.update_bathymetry(g, bots[g] + np.float32(0.02))
        T["update_64_groups_warm"] = time.time() - t0
        eng.init(slots, "warm")
        t0 = time.time()
        rw = eng.solve(slots)
        T["solve_warm_b64"] = time.time() - t0
        rec["receipts_warm"] = dict(iterations=[r["iterations"] for r in rw], status=[r["status_name"] for r in rw],
                                    failed=sum(1 for r in rw if r["status"] == 2), icond=sorted({r["icond"] for r in rw}))
        # cold finalist check of 4 warm results (scratch slots: the last 4 slots are re-solved cold, so their own warm
        # result is read first)
        fin, scr = [0, 1, 2, 3], [60, 61, 62, 63]
        t0 = time.time()
        cv = eng.cold_verify(plan, fin, scr, stream=s)
        T["cold_verify_4"] = time.time() - t0
        rec["cold_verify"] = dict(max_abs_diff=cv["max_abs_diff"], exception_mismatch=cv["exception_mismatch"],
                                  iterations_cold=[r["iterations"] for r in cv["receipts_cold"]],
                                  iterations_warm=[rw[i]["iterations"] for i in fin])
        rec["ms_per_case_iteration_cold"] = round(1000 * T["solve_cold_b64"] / max(1, iters), 3)
        rec["serial_oracle_ms_per_iteration"] = round(1000 * rec["oracle_s_0"] / 15, 1) if rec["oracle_s_0"] else None
        plan.close()
    finally:
        eng.close()
        s.close()
        gc.collect()
    rec["latency_s"] = {k: round(v, 4) for k, v in T.items()}
    os.remove(cap)
    rec["pass"] = (rec["oracle_slot0_mismatch"] == 0 and rec["oracle_slot1_mismatch"] == 0 and rec["oracle_slot0_words"] > 0
                   and rec["receipts_cold"]["failed"] == 0 and rec["receipts_warm"]["failed"] == 0 and rec["roi_values_finite"]
                   and rec["receipts_warm"]["icond"] == [4] and rec["created_at_device_capacity"]["arena_eq_plan"])


def multitile(work, name, rec, meta):
    nx, ny = tiler.PROFILES[name][:2]
    cap = os.path.join(work, "cap", "prof_%s.0001.swgc" % name)
    rec["capsule_s"] = meta.get(name + ".capsule_s")
    tiling(rec, cap, name)
    bots = [np.asarray(bathy(nx, ny, seed=s, bumps=2 if s else 0), np.float32).ravel() for s in range(4)]
    gam = [0.73, 0.62, 0.8, 0.7]

    def solve_tiles(B):
        hs, its = [], []
        with E.BatchEngine(cap, capacity=B, groups=B, backend="cuda") as eng:
            for t0 in range(0, 4, B):
                for j in range(B):
                    eng.update_bathymetry(j, bots[t0 + j], gamma=gam[t0 + j])
                sl = list(range(B))
                eng.assign(sl, sl)
                eng.init(sl, "cold")
                rc = eng.solve(sl)
                its += [r["iterations"] for r in rc]
                if any(r["status"] == 2 for r in rc):
                    G.die("%s B=%d: failed receipt %s" % (name, B, [r["reason"] for r in rc]))
                hs += [sha_slot(eng, j) for j in sl]
        gc.collect()
        return hs, its

    t0 = time.time()
    one, it1 = solve_tiles(4)
    rec["single_tile_s"] = round(time.time() - t0, 3)
    t0 = time.time()
    two, it2 = solve_tiles(2)
    rec["two_tiles_s"] = round(time.time() - t0, 3)
    rec["sha_single"], rec["sha_two"] = one, two
    rec["iterations"] = it1
    rec["variants_distinct"] = len(set(one)) == 4
    os.remove(cap)
    rec["pass"] = one == two and it1 == it2 and rec["variants_distinct"] and rec["created_at_device_capacity"]["arena_eq_plan"]


def main():
    a = sys.argv[1:]
    if len(a) < 3 or a[0] not in ("prep", "run"):
        sys.exit(__doc__)
    want = a[a.index("--profiles") + 1].split(",") if "--profiles" in a else list(tiler.PROFILES)
    if a[0] == "prep":
        prep(a[1], os.path.abspath(a[2]), want)
        return
    work, outp = a[1], a[2]
    pp = os.path.join(work, "prof_prep.json")
    meta = G.load_strict(pp) if os.path.exists(pp) else {}
    res = {}
    for name in want:
        rec = dict(profile=name, nx=tiler.PROFILES[name][0], ny=tiler.PROFILES[name][1])
        print("[profiles] %s ..." % name, flush=True)
        if name == "FIX-WD-5":
            fixwd5(work, rec, meta)
        elif name in ("TNF-MEDA-10", "TNF-PORI-10"):
            multitile(work, name, rec, meta)
        else:
            cap = os.path.join(work, "cap", "prof_%s.0001.swgc" % name)
            rec["capsule_s"] = meta.get(name + ".capsule_s")
            tiling(rec, cap, name)
            os.remove(cap)
            rec["pass"] = rec["created_at_device_capacity"]["arena_eq_plan"]
        res[name] = rec
        G.dump(outp, dict(profiles=res, complete=False, **{"pass": False}))
        print("[profiles] %s %s" % (name, "PASS" if rec["pass"] else "FAIL"), flush=True)
    ok = all(r["pass"] for r in res.values())
    out = dict(profiles=res, complete=set(want) == set(tiler.PROFILES))
    out["pass"] = ok and out["complete"]
    G.dump(outp, out)
    sys.exit(0 if out["pass"] else 1)


if __name__ == "__main__":
    main()
