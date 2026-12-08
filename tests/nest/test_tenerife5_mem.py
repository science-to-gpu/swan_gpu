#!/usr/bin/env python3
"""Tenerife 5-profile memory & strict parity harness (lane m2-p4-operational, ADR-0005 canAIry_waves profiles).

For each profile (FIX-WD-5 5.1k, TNF-MART-5 45.5k, TNF-LASA-5 83.3k, TNF-MEDA-10 122.9k, TNF-PORI-10 126.4k grid points;
Cartesian ALPC = 0, 36 directions x 31 frequencies, DEPMIN 0.05, NAUTICAL, IBOT = 1 JONSWAP friction, the Canairy
physics: WESTHUYSEN, BREAKING CONSTANT, TRIADS, OFF QUADRUPL, BSBT, STOPC) a synthetic surf-spot deck is generated
(planar shelf + emergent bar + dry beach strip, uniform wind, JONSWAP boundary on the W side) and:
  1. pristine serial SWAN 41.51 (pinned exe) writes the unformatted hotfile (reference);
  2. the shipped release front end (`host/swangpu`, SWG_BACKEND=cuda, SWG_FALLBACK=none, no SWG_ADMIT) runs the same
     deck on the GPU: strict parity = its hotfile is byte-identical [M];
  3. a capsule of the deck (validation build `val/host/swangpu`, cpu backend: input capture only) is loaded into the
     release swg-serve (`load_m1pos` + `solve_m1pos`, B = 1, admission must be gpu-validated): the server's
     device_bytes (which already hold the executor arena: op_load_m1pos counts arena_bytes as an external
     allocation) = the solve's VRAM footprint [M], gated <= 7.2 GB (R1); the served solve must succeed (ok, >= 1
     iteration; its fidelity is the hosted parity of step 2, same libswg solver).
  --admit-implemented (unvalidated arch only, e.g. sm_120 before its promotion): steps 2 and 3 use the validation
     targets `val/host/swangpu` and `swg-serve_val` with SWG_ADMIT=implemented; admission must then be gpu-implemented.
usage:
  test_tenerife5_mem.py plan                                    print the 5 profiles and the AC2 byte model (no run)
  test_tenerife5_mem.py serial --work DIR --out SERIAL.json [--serial-exe X] [--profiles ...]
     step 1 only, CPU only (outside the GPU lock): one serial job per CPU of SWG_CPUS; records each reference hotfile
     sha256 (generate -> hash -> delete), so the GPU lock is not held during hours of serial CPU work
  test_tenerife5_mem.py run --work DIR --out RESULT.json --build B [--serial-exe X] [--profiles FIX,MART,...]
                             [--budget-gb 7.2] [--admit-implemented] [--serial-ref SERIAL.json]
     (scripts/host.sh sourced; the whole `run` goes inside scripts/gpu_run.sh: steps 2 and 3 use the GPU;
      --serial-ref takes step 1 from `serial` (same exe sha256 and deck sha256 required) instead of rerunning it)
Only the Python standard library and tests/lib/swg_evidence.py are used.  Exit code 0 = every profile PASS.
"""
import argparse
import os
import shutil
import subprocess
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "tests", "lib"))
import swg_evidence as ev  # noqa: E402

MDC, MSC = 36, 31
# name, profile id, (mx, my) meshes -> (mx + 1) * (my + 1) grid points, mesh size [m]
PROFILES = [
    ("FIX", "FIX-WD-5", 70, 71, 5.0),       # 5,112
    ("MART", "TNF-MART-5", 212, 213, 5.0),  # 45,582
    ("LASA", "TNF-LASA-5", 287, 288, 5.0),  # 83,232
    ("MEDA", "TNF-MEDA-10", 349, 350, 10.0),  # 122,850
    ("PORI", "TNF-PORI-10", 354, 355, 10.0),  # 126,380
]
TARGET_PTS = {"FIX": 5100, "MART": 45500, "LASA": 83300, "MEDA": 122900, "PORI": 126400}


def die(msg):
    sys.stderr.write(f"[test_tenerife5_mem] {msg}\n")
    sys.exit(2)


def npts(p):
    return (p[2] + 1) * (p[3] + 1)


def bathy(mx, my, dx):
    """Depth [m] (positive down) at (mx+1) x (my+1) nodes, ix fastest: 18 m offshore (x = 0) shoaling to a dry strip,
    a bar 1.2 m high at 70 % of the cross-shore length, a gentle alongshore undulation (refraction)."""
    lx = mx * dx
    out = []
    for iy in range(my + 1):
        for ix in range(mx + 1):
            x = ix * dx
            f = x / lx
            d = 18.0 - 19.5 * f
            d -= 1.2 * max(0.0, 1.0 - abs(f - 0.7) / 0.06)
            d += 0.8 * ((iy % 40) / 40.0 - 0.5) * f
            out.append(d)
    return out


def write_deck(d, p):
    _key, pid, mx, my, dx = p
    os.makedirs(d, exist_ok=True)
    dep = bathy(mx, my, dx)
    with open(os.path.join(d, "bot.dat"), "w", encoding="ascii") as f:
        for i in range(0, len(dep), 10):
            f.write(" ".join(f"{v:.3f}" for v in dep[i:i + 10]) + "\n")
    lx, ly = mx * dx, my * dx
    deck = f"""$ synthetic {pid} surf-spot profile (lane m2-p4-operational test_tenerife5_mem)
PROJ 'tnf5' '{_key[:4]}'
SET NAUTICAL
SET LEVEL 0.0
SET DEPMIN 0.05
MODE STATIONARY TWODIMENSIONAL
CGRID REGULAR 0. 0. 0. {lx:.1f} {ly:.1f} {mx} {my} CIRCLE {MDC} 0.04 0.5 {MSC - 1}
INPGRID BOTTOM REGULAR 0. 0. 0. {mx} {my} {dx:.1f} {dx:.1f} EXCEPTION -999.0
READINP BOTTOM 1.0 'bot.dat' 4 0 FREE
WIND 6.0 250.
BOUND SHAPESPEC JONSWAP 3.3 PEAK DSPR DEGREES
BOUNDSPEC SIDE W CONSTANT PAR 1.6 11.0 265.0 20.0
GEN3 WESTHUYSEN
BREAKING CONSTANT 1.0 0.73
FRICTION JONSWAP 0.067
OFF QUADRUPL
TRIADS
PROP BSBT
NUMERIC STOPC 0.02 0.02 0.02 98.0 STAT 50
COMPUTE
HOTFILE 'swg_final.hot' UNFORMATTED
STOP
"""
    with open(os.path.join(d, "INPUT"), "w", encoding="ascii") as f:
        f.write(deck)


def run_in(d, argv, envx, timeout_s, cpus):
    env = dict(os.environ, LC_ALL="C", **envx)
    t0 = time.perf_counter()
    with open(os.path.join(d, "console.log"), "wb") as lo:
        rc = subprocess.run(["nice", "-n", "19", "taskset", "-c", cpus, "timeout", str(timeout_s)] + argv, cwd=d, env=env,
                            stdout=lo, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, check=False).returncode
    return rc, round(time.perf_counter() - t0, 3), os.path.exists(os.path.join(d, "norm_end"))


def serve_vram(serve, root, cap, admit_implemented):
    env = dict(os.environ, LC_ALL="C")
    env.pop("SWG_ADMIT", None)
    if admit_implemented:
        env["SWG_ADMIT"] = "implemented"
    p = subprocess.Popen([serve, "--backend", "cuda", "--allow-root", root], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         text=True, env=env)
    out = {}

    def call(req):
        p.stdin.write(ev.dumps_strict(req, indent=None).rstrip("\n") + "\n")
        p.stdin.flush()
        line = p.stdout.readline()
        if not line:
            raise RuntimeError("swg-serve closed the pipe")
        return ev.loads_strict(line)

    try:
        out["hello"] = call({"op": "hello"})
        out["load"] = call({"op": "load_m1pos", "name": "c", "capsule": cap})
        out["solve"] = call({"op": "solve_m1pos", "name": "c"}) if out["load"].get("ok") is True else None
        out["stats"] = call({"op": "stats"})
        call({"op": "shutdown"})
    except (RuntimeError, OSError, ev.EvidenceError) as e:
        out["error"] = str(e)[:500]
    try:
        out["rc"] = p.wait(timeout=60)
    except subprocess.TimeoutExpired:
        p.kill()
        out["rc"] = p.wait(timeout=30)
    return out


def deck_sha(d):
    return {f: ev.sha256_file(os.path.join(d, f)) for f in ("INPUT", "bot.dat")}


def serial(a):
    cpus = os.environ.get("SWG_CPUS")
    if not cpus:
        die("SWG_CPUS unset (source scripts/host.sh)")
    cpu_list = ev.parse_cpu_list(cpus)
    exe = os.path.abspath(a.serial_exe)
    if ev.sha256_file(exe) != pinned():
        die("serial swan.exe is not the pinned reference")
    profs = select(a.profiles)
    work = os.path.abspath(a.work)
    os.makedirs(work, exist_ok=True)
    ev.unlink_stale(a.out)
    res = {"serial_exe_sha256": ev.sha256_file(exe), "profiles": {}}
    queue, running, free = list(profs), {}, list(cpu_list)
    while queue or running:
        while queue and free:
            p = queue.pop(0)
            d = os.path.join(work, f"{p[0]}_serial")
            if os.path.lexists(d):
                shutil.rmtree(d)
            write_deck(d, p)
            cpu = free.pop(0)
            lo = open(os.path.join(d, "console.log"), "wb")
            pr = subprocess.Popen(["nice", "-n", "19", "taskset", "-c", str(cpu), "timeout", "14400", exe], cwd=d,
                                  env=dict(os.environ, LC_ALL="C"), stdout=lo, stderr=subprocess.STDOUT,
                                  stdin=subprocess.DEVNULL)
            running[pr.pid] = (pr, p, d, cpu, time.perf_counter(), lo)
        pid, status = os.wait()
        if pid not in running:
            continue
        pr, p, d, cpu, t0, lo = running.pop(pid)
        lo.close()
        free.append(cpu)
        rc = os.waitstatus_to_exitcode(status)
        ok = ev.rc_ok(rc) and os.path.exists(os.path.join(d, "norm_end"))
        hs = ev.sha256_file(os.path.join(d, "swg_final.hot")) if ok else ""
        res["profiles"][p[0]] = {"rc": rc, "wall_s": round(time.perf_counter() - t0, 3), "ok": ok, "hot_sha256": hs,
                                 "deck_sha256": deck_sha(d)}
        shutil.rmtree(d)
        print(f"serial {p[1]:12s} rc {rc} ok {ok} wall {res['profiles'][p[0]]['wall_s']}", flush=True)
    ev.atomic_dump_json(res, a.out)
    return 0 if all(v["ok"] is True for v in res["profiles"].values()) else 1


def pinned():
    with open(os.path.join(ROOT, "cmake", "oracle_pin.txt"), encoding="utf-8") as f:
        for line in f:
            if line.startswith("exe_sha256:"):
                return line.split(":", 1)[1].strip()
    die("cmake/oracle_pin.txt has no exe_sha256")
    return ""


def select(spec):
    want = [s.strip() for s in spec.split(",") if s.strip()]
    profs = [p for p in PROFILES if p[0] in want]
    if len(profs) != len(want):
        die(f"unknown profile in {spec}")
    return profs


def run(a):
    cpus = os.environ.get("SWG_CPUS")
    if not cpus:
        die("SWG_CPUS unset (source scripts/host.sh)")
    ev.parse_cpu_list(cpus)
    exe = os.path.abspath(a.serial_exe)
    ai = a.admit_implemented is True
    # capsule capture: validation host (cpu backend); parity + VRAM: shipped release targets unless --admit-implemented
    caphost = os.path.join(os.path.abspath(a.build), "val", "host", "swangpu")
    host = caphost if ai else os.path.join(os.path.abspath(a.build), "host", "swangpu")
    serve = os.path.join(os.path.abspath(a.build), "swg-serve_val" if ai else "swg-serve")
    want_adm = "gpu-implemented" if ai else "gpu-validated"
    genv = {"SWG_BACKEND": "cuda", "SWG_FALLBACK": "none"}
    if ai:
        genv["SWG_ADMIT"] = "implemented"
    for x in (exe, caphost, host, serve):
        if not os.access(x, os.X_OK):
            die(f"missing {x}")
    pin = pinned()
    if ev.sha256_file(exe) != pin:
        die("serial swan.exe is not the pinned reference")
    profs = select(a.profiles)
    sref = None
    if a.serial_ref:
        sref = ev.load_strict(a.serial_ref)
        if sref.get("serial_exe_sha256") != pin or type(sref.get("profiles")) is not dict:
            die(f"{a.serial_ref}: not produced by the pinned serial exe")
    work = os.path.abspath(a.work)
    os.makedirs(work, exist_ok=True)
    ev.unlink_stale(a.out)
    budget = int(a.budget_gb * 1e9)
    res = {"budget_bytes": budget, "admit_implemented": ai, "host": host, "host_sha256": ev.sha256_file(host),
           "serve": serve, "serve_sha256": ev.sha256_file(serve), "profiles": []}
    for p in profs:
        key = p[0]
        r = {"profile": p[1], "key": key, "mx": p[2], "my": p[3], "points": npts(p), "ac2_bytes": npts(p) * MDC * MSC * 4}
        ds, dg, dc = (os.path.join(work, f"{key}_{s}") for s in ("serial", "gpu", "cap"))
        for d in (ds, dg, dc):
            if os.path.lexists(d):
                shutil.rmtree(d)
            write_deck(d, p)
        if sref is None:
            r["serial_rc"], r["serial_wall_s"], ok_s = run_in(ds, [exe], {}, 7200, cpus)
            hs = ev.sha256_file(os.path.join(ds, "swg_final.hot")) if ok_s else ""
        else:
            sp = sref["profiles"].get(key)
            if type(sp) is not dict or sp.get("deck_sha256") != deck_sha(ds):
                die(f"{a.serial_ref}: no serial reference for {key} with this deck")
            r["serial_rc"], r["serial_wall_s"], ok_s = sp.get("rc"), sp.get("wall_s"), sp.get("ok") is True
            hs = sp.get("hot_sha256") if ok_s else ""
            r["serial_from"] = os.path.abspath(a.serial_ref)
        r["gpu_rc"], r["gpu_wall_s"], ok_g = run_in(dg, [host], genv, 7200, cpus)
        hg = ev.sha256_file(os.path.join(dg, "swg_final.hot")) if ok_g else ""
        r["hot_sha256_serial"], r["hot_sha256_gpu"] = hs, hg
        r["parity_hotfile_bit_exact"] = ok_s and ok_g and ev.is_real_digest(hs) and hs == hg
        pref = os.path.join(dc, "cap")
        r["cap_rc"], _w, ok_c = run_in(dc, [caphost], {"SWG_BACKEND": "cpu", "SWG_ADMIT": "implemented", "SWG_CAPSULE": pref,
                                                     "SWG_CAPSULE_MAX": "1"}, 7200, cpus)
        capf = pref + ".0001.swgc"
        if ok_c and os.path.isfile(capf):
            sv = serve_vram(serve, dc, capf, ai)
            ld, so, st = sv.get("load") or {}, sv.get("solve") or {}, sv.get("stats") or {}
            arena, devb = ld.get("arena_bytes"), st.get("device_bytes")
            r["serve"] = {"load_ok": ld.get("ok"), "solve_ok": so.get("ok"), "arena_bytes": arena, "device_bytes": devb,
                          "admission": ld.get("admission"),
                          "iterations": so.get("iterations"), "solve_us": so.get("solve_us"), "rc": sv.get("rc"),
                          "error": sv.get("error") or ld.get("error") or so.get("error")}
            # op_load_m1pos (serve.cpp) counts the executor arena into stats.device_bytes (tx.count_external(1,
            # rep.arena_bytes)): device_bytes IS the footprint; arena + device_bytes would count the arena twice
            vram_ok = ev.is_exact_int(arena) and ev.is_exact_int(devb) and 0 < arena <= devb
            r["vram_bytes"] = devb if vram_ok else -1
            r["vram_le_budget"] = vram_ok and devb <= budget
            r["admission_ok"] = ld.get("admission") == want_adm
            r["serve_solve_ok"] = (so.get("ok") is True and ev.is_exact_int(so.get("iterations")) and so["iterations"] >= 1
                                   and ev.rc_ok(sv.get("rc")))
        else:
            r["serve"], r["vram_bytes"], r["vram_le_budget"], r["serve_solve_ok"], r["admission_ok"] = None, -1, False, False, False
        r["pass"] = (r["parity_hotfile_bit_exact"] is True and r["vram_le_budget"] is True and r["admission_ok"] is True
                     and r["serve_solve_ok"] is True and ev.rc_ok(r["serial_rc"]) and ev.rc_ok(r["gpu_rc"]))
        res["profiles"].append(r)
        for d in (ds, dg, dc):  # generate -> check -> delete, case by case (disk rule)
            shutil.rmtree(d)
        print(f"{p[1]:12s} pts {r['points']:7d}  parity {r['parity_hotfile_bit_exact']}  vram {r['vram_bytes']}  "
              f"pass {r['pass']}", flush=True)
    res["verdict"] = "PASS" if res["profiles"] and all(r["pass"] is True for r in res["profiles"]) else "FAIL"
    ev.atomic_dump_json(res, a.out)
    return 0 if res["verdict"] == "PASS" else 1


def plan():
    for p in PROFILES:
        n = npts(p)
        print(f"{p[1]:12s} {p[2] + 1:4d} x {p[3] + 1:4d} = {n:7d} points (target {TARGET_PTS[p[0]]:7d}, "
              f"{100.0 * (n - TARGET_PTS[p[0]]) / TARGET_PTS[p[0]]:+.2f} %)  AC2 {n * MDC * MSC * 4 / 1e9:.3f} GB/case")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("plan")
    q = sp.add_parser("serial")
    q.add_argument("--work", required=True)
    q.add_argument("--out", required=True)
    q.add_argument("--profiles", default="FIX,MART,LASA,MEDA,PORI")
    q.add_argument("--serial-exe", default=os.path.join(ROOT, "oracle", "build", "serial", "swan.exe"))
    p = sp.add_parser("run")
    p.add_argument("--serial-ref", default="", help="JSON of the `serial` step (skips the serial runs)")
    p.add_argument("--work", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--profiles", default="FIX,MART,LASA,MEDA,PORI")
    p.add_argument("--budget-gb", type=float, default=7.2)
    p.add_argument("--build", required=True, help="CUDA build dir (host/swangpu, swg-serve, val/host/swangpu)")
    p.add_argument("--admit-implemented", action="store_true",
                   help="unvalidated arch only (e.g. sm_120): validation targets + SWG_ADMIT=implemented")
    p.add_argument("--serial-exe", default=os.path.join(ROOT, "oracle", "build", "serial", "swan.exe"))
    a = ap.parse_args()
    if a.cmd == "plan":
        return plan()
    return serial(a) if a.cmd == "serial" else run(a)


if __name__ == "__main__":
    sys.exit(main())
