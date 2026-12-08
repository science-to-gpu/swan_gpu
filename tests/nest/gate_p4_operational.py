#!/usr/bin/env python3
"""Operational P4 gate (lane m2-p4-operational): B = 12 distinct-forcing Canairy parent -> nest forecasts through ONE
swg-serve request (`run_p4`: batched parent solves -> device NESTOUT extraction -> in-memory BOUNDNEST1 -> batched nest
solves -> swanout1-exact ROI -> 2B MAT-5 files), every one of the 24 MAT files verified bit for bit against pristine
serial SWAN 41.51 run on the same variant decks, and the warm wall time of the whole run (incl. the MAT flush) [M].

usage (scripts/host.sh sourced; CPU steps under the lane CPU set, the GPU step inside scripts/gpu_run.sh):
  gate_p4_operational.py stage --kit DIR --build B [--serial-exe X] [--batch 12]   serial refs + capsules (CPU only)
  gate_p4_operational.py drive --kit DIR --serve EXE --result R.json [--parent-tile 12] [--nest-tile 12]
                               [--executor graph] [--mapping hybrid] [--admit-implemented] [--prod-serve EXE]   (GPU)
  gate_p4_operational.py score --kit DIR --result R.json --out gate.json [--target-s 15.0]    (CPU only)
  gate_p4_operational.py prune --kit DIR                       delete capsules / MAT outputs, keep JSON evidence

Variants: variant 0 is the frozen Canairy time point bit for bit (wind file unchanged: its serial parent hotfile must equal
the case manifest's reference hash = anchor); variant k > 0 scales the wind field by 0.84 + 0.025 k and rotates it by
(k - 5.5) * 3 degrees (never the identity; stage asserts B distinct wind files).  Parent and nest of a variant read the same variant wind.  The nest capsules are all generated with
variant 0's serial NESTOUT file (their initial AC2 is then shared); run_p4 replaces every boundary spectrum with the
one extracted on the device from the variant's own parent solve, while the serial nest reference reads the variant's own
serial NESTOUT file: the comparison therefore also proves the device handoff.
Only the Python standard library and tests/lib/swg_evidence.py are used.  Exit code 0 = gate PASS.
"""
import argparse
import hashlib
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "tests", "lib"))
import swg_evidence as ev  # noqa: E402

WIND = "wind_20260320_0600.dat"
NESTBND = "nestbnd_20260320_06"
NGRID = {"xpn": -16.82, "ypn": 27.99, "alpn": 0.0, "xlenn": 0.16, "ylenn": 0.11, "mxn": 314, "myn": 245}
# SWAN BLOCK keyword -> swg-serve ROI keyword (roi_capi.h SwgRoiQty) -> MAT variable name (OVSNAM)
QTY = [("DEPTH", "DEP", "Depth"), ("HSIGN", "HS", "Hsig"), ("RTP", "RTP", "RTpeak"), ("TM01", "TM01", "Tm01"),
       ("DIR", "DIR", "Dir"), ("PDIR", "PDIR", "PkDir"), ("TPS", "TPS", "TPsmoo"), ("DSPR", "DSPR", "Dspr")]
BLOCK = "BLOCK 'COMPGRID' NOHEAD 'swg_roi.mat' LAYOUT 3 " + " ".join(q[0] for q in QTY)


def die(msg):
    sys.stderr.write(f"[gate_p4_operational] {msg}\n")
    sys.exit(2)


def env_cpus():
    cpus = os.environ.get("SWG_CPUS")
    if not cpus:
        die("SWG_CPUS unset (source scripts/host.sh and the lane contract)")
    return cpus, ev.parse_cpu_list(cpus)


def sha256(path):
    return ev.sha256_file(path)


def pinned_sha():
    with open(os.path.join(ROOT, "cmake", "oracle_pin.txt"), encoding="utf-8") as f:
        for line in f:
            if line.startswith("exe_sha256:"):
                return line.split(":", 1)[1].strip()
    die("cmake/oracle_pin.txt has no exe_sha256")
    return ""


def manifest(case):
    return ev.load_strict(os.path.join(ROOT, "tests", "cases", case, "case.json"))


# ---------------------------------------------------------------------------------------------------- variant decks
def read_numbers(path):
    with open(path, encoding="ascii") as f:
        toks = f.read().split()
    vals = []
    for t in toks:
        v = float(t)
        if not math.isfinite(v):
            die(f"{path}: non-finite token {t!r}")
        vals.append(v)
    return vals


def variant_wind(src, dst, k):
    """k = 0: byte copy.  Otherwise u/v fields (FREE, IDLA 4: all u then all v) scaled and rotated."""
    if k == 0:
        shutil.copyfile(src, dst)
        return
    vals = read_numbers(src)
    if len(vals) % 2:
        die(f"{src}: odd number of wind values {len(vals)}")
    n = len(vals) // 2
    # (s, th) != (1, 0) for every k >= 1: s = 1 needs k = 6.4, th = 0 needs k = 5.5 (critic Phase-1 A2: the old
    # 0.85 + 0.025 k / (k - 6) * 3 made variant 6 the identity, i.e. a bit-for-bit copy of variant 0)
    s = 0.84 + 0.025 * k
    th = math.radians((k - 5.5) * 3.0)
    c, sn = math.cos(th), math.sin(th)
    u = [s * (vals[i] * c - vals[n + i] * sn) for i in range(n)]
    v = [s * (vals[i] * sn + vals[n + i] * c) for i in range(n)]
    with open(dst, "w", encoding="ascii") as f:
        for arr in (u, v):
            for i in range(0, n, 10):
                f.write(" ".join(f"{x:.4f}" for x in arr[i:i + 10]) + "\n")


def patch_deck(text, wind_name):
    if text.count(f"'{WIND}'") != 1:
        die("deck does not read the expected wind file exactly once")
    out, skip = [], False
    for ln in text.replace(f"'{WIND}'", f"'{wind_name}'").splitlines():
        if skip:
            skip = ln.rstrip().endswith("&")
            continue
        if re.match(r"^\s*BLOCK\b", ln, re.I):
            skip = ln.rstrip().endswith("&")
            continue
        if re.match(r"^\s*COMP(UTE)?\b", ln, re.I):
            out.append(BLOCK)
        out.append(ln)
    if BLOCK not in out:
        die("deck has no COMPUTE line")
    return "\n".join(out) + "\n"


def stage_case(case, rundir):
    if os.path.lexists(rundir):
        shutil.rmtree(rundir)
    rc = subprocess.run([sys.executable, os.path.join(ROOT, "oracle", "tools", "caseman.py"), "stage", case, rundir],
                        cwd=ROOT, check=False).returncode
    if not ev.rc_ok(rc):
        die(f"caseman stage {case} rc={rc}")


def make_variant(case, k, rundir, nestbnd_src=None):
    stage_case(case, rundir)
    wname = WIND if k == 0 else f"wind_v{k:02d}.dat"
    if k:
        variant_wind(os.path.join(rundir, WIND), os.path.join(rundir, wname), k)
        os.remove(os.path.join(rundir, WIND))
    with open(os.path.join(rundir, "INPUT"), encoding="ascii") as f:
        deck = f.read()
    with open(os.path.join(rundir, "INPUT"), "w", encoding="ascii") as f:
        f.write(patch_deck(deck, wname))
    if nestbnd_src is not None:
        shutil.copyfile(nestbnd_src, os.path.join(rundir, NESTBND))


def run_jobs(jobs, cpus_list, timeout_s):
    """jobs: [(name, argv, cwd, env)]; at most len(cpus) at once, each pinned to one CPU of the set.  {name: (rc, wall)}"""
    res, running, queue = {}, {}, list(jobs)
    free = list(cpus_list)
    while queue or running:
        while queue and free:
            name, argv, cwd, envx = queue.pop(0)
            cpu = free.pop(0)
            env = dict(os.environ, LC_ALL="C", **envx)
            with open(os.path.join(cwd, "console.log"), "wb") as lo:
                p = subprocess.Popen(["nice", "-n", "19", "taskset", "-c", str(cpu), "timeout", str(timeout_s)] + argv,
                                     cwd=cwd, env=env, stdout=lo, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
            running[p.pid] = (p, name, cpu, time.perf_counter())
        pid, status = os.wait()
        if pid not in running:
            continue
        p, name, cpu, t0 = running.pop(pid)
        p.returncode = os.waitstatus_to_exitcode(status)
        res[name] = (p.returncode, round(time.perf_counter() - t0, 3))
        free.append(cpu)
    return res


def stage(kit, batch, build, exe):
    _spec, cpu_list = env_cpus()
    if not os.path.isfile(exe) or sha256(exe) != pinned_sha():
        die(f"{exe} missing or not the pinned serial SWAN 41.51")
    host = os.path.join(build, "val", "host", "swangpu")
    if not os.access(host, os.X_OK):
        die(f"{host} missing (CUDA validation build)")
    os.makedirs(kit, exist_ok=True)
    caps = os.path.join(kit, "caps")
    refs = os.path.join(kit, "ref")
    os.makedirs(caps, exist_ok=True)
    os.makedirs(refs, exist_ok=True)
    work = os.path.join(kit, "work")
    info = {"batch": batch, "serial_exe_sha256": sha256(exe), "host_sha256": sha256(host), "variants": []}
    # 1. serial parents (all variants), then serial nests (each reads its own parent's NESTOUT)
    jobs = []
    for k in range(batch):
        d = os.path.join(work, f"sp{k:02d}")
        make_variant("canairy_parent", k, d)
        jobs.append((f"sp{k:02d}", [exe], d, {}))
    wind_sha256 = []
    for k in range(batch):
        wname = WIND if k == 0 else f"wind_v{k:02d}.dat"
        wind_sha256.append(sha256(os.path.join(work, f"sp{k:02d}", wname)))
    if len(set(wind_sha256)) != batch:
        die(f"wind variants are not distinct: {len(set(wind_sha256))} distinct of {batch}")
    info["wind_sha256"] = wind_sha256
    r1 = run_jobs(jobs, cpu_list, 3600)
    jobs = []
    for k in range(batch):
        dp = os.path.join(work, f"sp{k:02d}")
        if not ev.rc_ok(r1[f"sp{k:02d}"][0]) or not os.path.exists(os.path.join(dp, "norm_end")):
            die(f"serial parent variant {k} failed (rc {r1[f'sp{k:02d}'][0]})")
        d = os.path.join(work, f"sn{k:02d}")
        make_variant("canairy_nest", k, d, os.path.join(dp, NESTBND))
        jobs.append((f"sn{k:02d}", [exe], d, {}))
    r2 = run_jobs(jobs, cpu_list, 3600)
    # 2. capsules from the hosted front end (validation build, cpu backend; the nest capsules read variant 0's NESTOUT)
    jobs = []
    nb0 = os.path.join(work, "sp00", NESTBND)
    for k in range(batch):
        for side, case in (("p", "canairy_parent"), ("n", "canairy_nest")):
            d = os.path.join(work, f"c{side}{k:02d}")
            make_variant(case, k, d, nb0 if side == "n" else None)
            pref = os.path.join(caps, f"{side}{k:02d}")
            jobs.append((f"c{side}{k:02d}", [host], d, {"SWG_ADMIT": "implemented", "SWG_BACKEND": "cpu",
                                                         "SWG_CAPSULE": pref, "SWG_CAPSULE_MAX": "1"}))
    r3 = run_jobs(jobs, cpu_list, 3600)
    anchor_ref = manifest("canairy_parent")["reference"]["outputs"]["swg_final.hot"]
    for k in range(batch):
        dn = os.path.join(work, f"sn{k:02d}")
        if not ev.rc_ok(r2[f"sn{k:02d}"][0]) or not os.path.exists(os.path.join(dn, "norm_end")):
            die(f"serial nest variant {k} failed (rc {r2[f'sn{k:02d}'][0]})")
        v = {"k": k, "wind_sha256": wind_sha256[k]}
        for side, d in (("parent", os.path.join(work, f"sp{k:02d}")), ("nest", dn)):
            dst = os.path.join(refs, f"{side}_{k:02d}.mat")
            shutil.copyfile(os.path.join(d, "swg_roi.mat"), dst)
            v[f"{side}_ref_mat_sha256"] = sha256(dst)
            v[f"{side}_hot_sha256"] = sha256(os.path.join(d, "swg_final.hot"))
            v[f"{side}_serial_wall_s"] = r1[f"sp{k:02d}"][1] if side == "parent" else r2[f"sn{k:02d}"][1]
        for side in ("p", "n"):
            name = f"c{side}{k:02d}"
            capf = os.path.join(caps, f"{side}{k:02d}.0001.swgc")
            if not ev.rc_ok(r3[name][0]) or not os.path.isfile(capf):
                die(f"capsule {name} failed (rc {r3[name][0]})")
            v[f"{'parent' if side == 'p' else 'nest'}_capsule"] = capf
            v[f"{'parent' if side == 'p' else 'nest'}_capsule_sha256"] = sha256(capf)
        v["anchor_parent_hot_eq_manifest"] = (k == 0 and v["parent_hot_sha256"] == anchor_ref)
        info["variants"].append(v)
    shutil.rmtree(work)
    ev.atomic_dump_json(info, os.path.join(kit, "kit.json"))
    print(f"staged {batch} variants into {kit}")


# ------------------------------------------------------------------------------------------------------- GPU drive
class Srv:
    def __init__(self, exe, root, admit_implemented):
        env = dict(os.environ, LC_ALL="C")
        env.pop("SWG_ADMIT", None)
        if admit_implemented:
            env["SWG_ADMIT"] = "implemented"
        self.p = subprocess.Popen([exe, "--backend", "cuda", "--allow-root", root], stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, text=True, env=env)

    def call(self, req):
        self.p.stdin.write(ev.dumps_strict(req, indent=None).rstrip("\n") + "\n")
        self.p.stdin.flush()
        line = self.p.stdout.readline()
        if not line:
            raise RuntimeError(f"swg-serve closed the pipe on {req.get('op')}")
        return ev.loads_strict(line)

    def close(self):
        try:
            self.call({"op": "shutdown"})
        except (RuntimeError, OSError, ev.EvidenceError):
            pass
        try:
            return self.p.wait(timeout=60)
        except subprocess.TimeoutExpired:
            self.p.kill()
            return self.p.wait(timeout=30)


def drive(a):
    kit = os.path.abspath(a.kit)
    info = ev.load_strict(os.path.join(kit, "kit.json"))
    vs = info["variants"]
    out = os.path.join(kit, "out")
    if os.path.lexists(out):
        shutil.rmtree(out)
    os.makedirs(out)
    ev.unlink_stale(a.result)
    res = {"ok": False, "serve": os.path.abspath(a.serve), "serve_sha256": sha256(a.serve), "batch": len(vs),
           "parent_tile": a.parent_tile, "nest_tile": a.nest_tile, "executor": a.executor, "mapping": a.mapping,
           "admit_implemented": a.admit_implemented is True}
    s = Srv(a.serve, kit, a.admit_implemented)
    try:
        res["hello"] = s.call({"op": "hello"})
        roi = {"qty": [q[1] for q in QTY]}
        res["load"] = s.call({"op": "load_p4", "name": "p4", "parents": [v["parent_capsule"] for v in vs],
                              "nests": [v["nest_capsule"] for v in vs], "ngrid": NGRID, "closed": True,
                              "parent_tile": a.parent_tile, "nest_tile": a.nest_tile, "executor": a.executor,
                              "mapping": a.mapping, "parent_roi": roi, "nest_roi": roi})
        if res["load"].get("ok") is not True:
            raise RuntimeError(f"load_p4: {res['load'].get('error')}")
        res["stats_loaded"] = s.call({"op": "stats"})
        runs = []
        for tag in ("warm", "timed"):
            outs = {"parent": [os.path.join(out, f"{tag}_parent_{v['k']:02d}.mat") for v in vs],
                    "nest": [os.path.join(out, f"{tag}_nest_{v['k']:02d}.mat") for v in vs]}
            t0 = time.perf_counter()
            # warm run: per-case AC2 CRC32 digest on (diagnostic evidence); timed run: off (a host pass over 24 AC2s)
            r = s.call({"op": "run_p4", "name": "p4", "outputs": outs, "job": tag, "digest": tag == "warm"})
            wall = time.perf_counter() - t0
            runs.append({"tag": tag, "wall_s": round(wall, 6), "reply": r, "outputs": outs})
            if r.get("ok") is not True:
                raise RuntimeError(f"run_p4 {tag}: {r.get('error')}")
            res[f"stats_after_{tag}"] = s.call({"op": "stats"})
        res["runs"] = runs
        res["ok"] = True
    except (RuntimeError, OSError, ev.EvidenceError) as e:
        res["error"] = str(e)[:2000]
    res["serve_rc"] = s.close()
    if a.prod_serve:
        # release-negative (critic Phase-1 B1): the release prod server has no validation-hooks provider and prod is
        # capped at gpu-implemented (gate.cpp kValidatedCap) -> load_p4 must be refused even with SWG_ADMIT=implemented
        neg = {"serve": os.path.abspath(a.prod_serve), "serve_sha256": sha256(a.prod_serve)}
        sp = Srv(a.prod_serve, kit, True)
        try:
            neg["load"] = sp.call({"op": "load_p4", "name": "neg", "parents": [v["parent_capsule"] for v in vs],
                                   "nests": [v["nest_capsule"] for v in vs], "ngrid": NGRID, "closed": True,
                                   "parent_tile": a.parent_tile, "nest_tile": a.nest_tile})
            neg["stats"] = sp.call({"op": "stats"})
        except (RuntimeError, OSError, ev.EvidenceError) as e:
            neg["error"] = str(e)[:2000]
        neg["serve_rc"] = sp.close()
        res["release_negative_prod"] = neg
    ev.atomic_dump_json(res, a.result)
    print(f"drive ok={res['ok']} wall={[r['wall_s'] for r in res.get('runs', [])]}")
    return 0 if res["ok"] is True and ev.rc_ok(res["serve_rc"]) else 1


# ------------------------------------------------------------------------------------------------------- scoring
def load_mat5(path):
    """MAT-5 file -> {name: (nrow, ncol, raw little-endian float32 bytes)}; uncompressed 2-D single matrices only."""
    with open(path, "rb") as f:
        b = f.read()
    if len(b) < 128 or b[126:128] != b"IM":
        raise ValueError(f"{path}: not a little-endian MAT-5 file")
    out, o = {}, 128
    while o < len(b):
        if len(b) - o < 8:
            raise ValueError(f"{path}: truncated tag")
        t, n = struct.unpack_from("<II", b, o)
        if t != 14 or len(b) - o - 8 < n:
            raise ValueError(f"{path}: element type {t} / size {n}")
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
        if len(sub) != 4 or sub[3][0] != 7 or len(sub[1][1]) != 8:
            raise ValueError(f"{path}: not a 2-D single-precision matrix")
        nrow, ncol = struct.unpack("<ii", sub[1][1])
        name = sub[2][1].decode("latin-1")
        if name in out or len(sub[3][1]) != 4 * nrow * ncol:
            raise ValueError(f"{path}: duplicate or malformed variable {name}")
        out[name] = (nrow, ncol, sub[3][1])
    return out


def mat_compare(ours_p, ref_p):
    """(compared floats, mismatching floats, notes)"""
    ours, ref = load_mat5(ours_p), load_mat5(ref_p)
    compared = mism = 0
    notes = []
    for _kw, _roi, nm in QTY:
        if nm not in ours or nm not in ref:
            notes.append(f"missing {nm}")
            mism += 1
            continue
        a, b = ours[nm], ref[nm]
        if a[0] != b[0] or a[1] != b[1]:
            notes.append(f"{nm}: shape {a[:2]} vs {b[:2]}")
            mism += 1
            continue
        n = a[0] * a[1]
        compared += n
        if a[2] != b[2]:
            ua, ub = struct.unpack(f"<{n}I", a[2]), struct.unpack(f"<{n}I", b[2])
            d = sum(1 for x, y in zip(ua, ub) if x != y)
            mism += d
            notes.append(f"{nm}: {d} differing values")
    if set(ours) != {q[2] for q in QTY}:
        notes.append(f"unexpected variables {sorted(set(ours) - {q[2] for q in QTY})}")
        mism += 1
    return compared, mism, notes


def score(a):
    kit = os.path.abspath(a.kit)
    checks = []

    def check(name, ok, **info):
        checks.append({"name": name, "pass": ok is True, **info})

    ev.unlink_stale(a.out)
    info, err_k = ev.try_load_strict(os.path.join(kit, "kit.json"))
    res, err_r = ev.try_load_strict(a.result)
    check("evidence.readable", info is not None and res is not None, errors=[err_k, err_r])
    if info is None or res is None:
        ev.atomic_dump_json({"verdict": "FAIL", "checks": checks}, a.out)
        return 1
    vs = info.get("variants")
    B = len(vs) if type(vs) is list else 0
    check("kit.batch_12", B == 12 and info.get("batch") == 12, batch=B)
    check("kit.anchor_variant0_parent_hot_eq_manifest", B > 0 and vs[0].get("anchor_parent_hot_eq_manifest") is True)
    ws = info.get("wind_sha256")
    check("kit.wind_variants_distinct", type(ws) is list and len(ws) == B
          and all(type(x) is str and len(x) == 64 for x in ws) and len(set(ws)) == B
          and all(type(v) is dict and v.get("wind_sha256") == ws[i] for i, v in enumerate(vs)))
    check("drive.ok", res.get("ok") is True and ev.rc_ok(res.get("serve_rc")), error=res.get("error"))
    # admission: the release server (no SWG_ADMIT) must admit both sides at gpu-validated; a validation server under
    # --admit-implemented (unvalidated arch, e.g. sm_120) reports gpu-implemented. Both sides must agree with the mode.
    ld = res.get("load") if type(res.get("load")) is dict else {}
    adm = [ld.get(side).get("admission") if type(ld.get(side)) is dict else None for side in ("parent", "nest")]
    ai = res.get("admit_implemented")
    want = "gpu-implemented" if ai is True else "gpu-validated"
    check("load.admission_parent_nest", type(ai) is bool and adm == [want, want], admission=adm, admit_implemented=ai)
    release = type(res.get("serve")) is str and os.path.basename(res["serve"]) == "swg-serve"
    check("load.release_serve_validated", (not release) or (ai is False and adm == ["gpu-validated"] * 2),
          release_serve=release)
    neg = res.get("release_negative_prod")
    nl = neg.get("load") if type(neg) is dict and type(neg.get("load")) is dict else {}
    check("release_negative.prod_refuses_load_p4", type(neg) is dict and nl.get("ok") is False
          and "feature gate refused" in str(nl.get("error", "")) and ev.rc_ok(neg.get("serve_rc"))
          and type(neg.get("serve")) is str and os.path.basename(neg["serve"]) == "swg-serve_prod",
          reply=nl, serve_rc=neg.get("serve_rc") if type(neg) is dict else None)
    runs = res.get("runs") if type(res.get("runs")) is list else []
    timed = next((r for r in runs if type(r) is dict and r.get("tag") == "timed"), None)
    warm = next((r for r in runs if type(r) is dict and r.get("tag") == "warm"), None)
    ok_runs = timed is not None and warm is not None
    check("drive.two_runs", ok_runs)
    if not ok_runs or B == 0:
        ev.atomic_dump_json({"verdict": "FAIL", "checks": checks}, a.out)
        return 1
    rp = timed["reply"]
    # 1. 24 outputs, all bit-exact vs serial SWAN 41.51 on the same variant decks
    tot_c = tot_m = 0
    per = []
    shas = {"parent": [], "nest": []}
    for side in ("parent", "nest"):
        for k in range(B):
            ours = timed["outputs"][side][k]
            ref = os.path.join(kit, "ref", f"{side}_{k:02d}.mat")
            try:
                c, m, notes = mat_compare(ours, ref)
                sh = sha256(ours)
                sw = sha256(warm["outputs"][side][k])
            except (OSError, ValueError, struct.error) as e:
                c, m, notes, sh, sw = 0, 1, [str(e)[:200]], "", "x"
            tot_c += c
            tot_m += m
            shas[side].append(sh)
            per.append({"side": side, "k": k, "compared": c, "mismatches": m, "notes": notes[:4], "sha256": sh,
                        "warm_eq_timed": sh == sw})
    check("p4.outputs_24_bit_exact_vs_serial", tot_c > 0 and tot_m == 0 and len(per) == 2 * B,
          compared=tot_c, mismatches=tot_m, per_output=per)
    check("p4.warm_eq_timed_all_24", all(p["warm_eq_timed"] is True for p in per))
    check("p4.distinct_12_parent_12_nest", len(set(shas["parent"])) == B and len(set(shas["nest"])) == B,
          distinct_parent=len(set(shas["parent"])), distinct_nest=len(set(shas["nest"])))
    # 2. reply invariants: per-case records, iterations, boundary points, ROI counters
    pr, nr = rp.get("parent"), rp.get("nest")
    rec_ok = type(pr) is list and type(nr) is list and len(pr) == B and len(nr) == B
    if rec_ok:
        rec_ok = all(type(x) is dict and x.get("case") == i and ev.is_exact_int(x.get("iterations")) and x["iterations"] >= 1
                     for lst in (pr, nr) for i, x in enumerate(lst))
    bw = [x.get("bnd_written") for x in nr] if rec_ok else []
    check("p4.reply_records", rec_ok and rp.get("outputs_written") == 2 * B)
    check("p4.nest_boundary_written_all", rec_ok and all(ev.is_exact_int(w) and w > 0 for w in bw) and len(set(bw)) == 1,
          bnd_written=bw)
    check("p4.roi_atan2_undecided_0", ev.is_exact_int(rp.get("roi_atan2_undecided")) and rp.get("roi_atan2_undecided") == 0)
    capids = [x.get("capsule_id") for x in pr] if rec_ok else []
    check("p4.distinct_parent_capsules", len(set(capids)) == B)
    # 3. no device allocation in the loop, no errors
    s0, s1, s2 = res.get("stats_loaded", {}), res.get("stats_after_warm", {}), res.get("stats_after_timed", {})
    da = [s.get("device_allocs") for s in (s0, s1, s2)]
    check("p4.no_device_alloc_in_runs", all(ev.is_exact_int(x) for x in da) and len(set(da)) == 1, device_allocs=da)
    check("p4.server_errors_0", s2.get("errors") == 0 and ev.is_exact_int(s2.get("errors")))
    # 4. wall time [M] of the timed run incl. MAT flush (client side) vs the target
    wall = timed.get("wall_s")
    check("p4.wall_measured", ev.is_exact_num(wall) and wall > 0, wall_s=wall, server_timing_us=rp.get("timing_us"))
    check("p4.wall_le_target", ev.is_exact_num(wall) and wall <= a.target_s, wall_s=wall, target_s=a.target_s)
    verdict = "PASS" if all(c["pass"] is True for c in checks) else "FAIL"
    ev.atomic_dump_json({"gate": "m2-p4-operational", "verdict": verdict, "batch": B, "wall_s": wall,
                         "target_s": a.target_s, "load": res.get("load"), "checks": checks}, a.out)
    print(f"verdict {verdict}: {sum(c['pass'] is True for c in checks)}/{len(checks)} checks, wall {wall} s")
    return 0 if verdict == "PASS" else 1


def prune(a):
    kit = os.path.abspath(a.kit)
    for sub in ("caps", "out", "work"):
        p = os.path.join(kit, sub)
        if os.path.isdir(p) and not os.path.islink(p):
            shutil.rmtree(p)
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("stage")
    p.add_argument("--kit", required=True)
    p.add_argument("--batch", type=int, default=12)
    p.add_argument("--build", required=True, help="CUDA build dir (holds val/host/swangpu)")
    p.add_argument("--serial-exe", default=os.path.join(ROOT, "oracle", "build", "serial", "swan.exe"))
    p = sp.add_parser("drive")
    p.add_argument("--kit", required=True)
    p.add_argument("--serve", required=True)
    p.add_argument("--result", required=True)
    p.add_argument("--parent-tile", type=int, default=12)
    p.add_argument("--nest-tile", type=int, default=12)
    p.add_argument("--executor", default="graph")
    p.add_argument("--mapping", default="hybrid")
    p.add_argument("--admit-implemented", action="store_true")
    p.add_argument("--prod-serve", default="", help="release swg-serve_prod: release-negative load_p4 (must be refused)")
    p = sp.add_parser("score")
    p.add_argument("--kit", required=True)
    p.add_argument("--result", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--target-s", type=float, default=15.0)
    p = sp.add_parser("prune")
    p.add_argument("--kit", required=True)
    a = ap.parse_args()
    if a.cmd == "stage":
        if a.batch < 1 or a.batch > 64:
            die("--batch must be in [1, 64]")
        stage(os.path.abspath(a.kit), a.batch, os.path.abspath(a.build), os.path.abspath(a.serial_exe))
        return 0
    if a.cmd == "drive":
        return drive(a)
    if a.cmd == "score":
        return score(a)
    return prune(a)


if __name__ == "__main__":
    sys.exit(main())
