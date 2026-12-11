#!/usr/bin/env python3
"""Batched Tenerife PARENT island solves through swg-serve run_stage21 (lane stage21-serve-speed, D-S21-SPEED item 3).

Real archived operational parent hours canairy_real_pkg/2_p4_nesting_12x/parents/h01..h12 (291 x 195 spherical CCM,
36 x 31, GEN3 WESTHUYSEN, BREAKING, FRICTION JONSWAP, TRIADS, per-hour SET LEVEL, per-hour 0.05 deg wind FIELD,
BOUNDSPEC SIDE W/N/E/S CONSTANT FILE). The decks differ only in SET LEVEL, wind.dat and the four edge spectra.

  stage : (CPU) serial bbd80445 reference per hour (parent.mat), base capsule of h01 (swangpu_val capture, full deck)
          and per-hour COMPDA(JWX2/JWY2) wind fields from transient STAT 1 captures.
  drive : (GPU lock) ONE swg-serve (release) load_stage21 + ONE run_stage21 of all 12 hours (each its own tide ->
          12 table rebuilds) with ROI qty DEP HS RTP DIR DSPR; then 12 standalone release CLI runs (host/swangpu).
  score : every hour's Depth/Hsig/RTpeak/Dir/Dspr bit-for-bit vs the serial parent.mat; wall-clock comparison.
The serve path does NOT write SPECOUT (takeoffs.spec): it proves the parent field solve, not the nesting output.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gate_stage21_batch as g  # noqa: E402

QTY = [("DEPTH", "DEP", "Depth"), ("HSIGN", "HS", "Hsig"), ("RTP", "RTP", "RTpeak"), ("DIR", "DIR", "Dir"),
       ("DSPR", "DSPR", "Dspr")]
EDGES = ["W", "N", "E", "S"]  # BOUNDSPEC order of the deck


def pkg_parents():
    d = os.path.join(os.environ["SWG_DATA"], "cases", "canairy_real", "canairy_real_pkg", "2_p4_nesting_12x", "parents")
    hours = sorted(x for x in os.listdir(d) if x.startswith("h") and os.path.isdir(os.path.join(d, x)))
    return d, hours


def set_level(deck):
    for ln in deck.splitlines():
        t = ln.split()
        if t[:2] == ["SET", "LEVEL"]:
            return t[2]
    raise RuntimeError("no SET LEVEL")


def prep(src, dst, deck_txt, shared):
    if os.path.lexists(dst):
        shutil.rmtree(dst)
    os.makedirs(dst)
    for f in os.listdir(src):
        if f != "INPUT" and os.path.isfile(os.path.join(src, f)):
            os.symlink(os.path.join(src, f), os.path.join(dst, f))
    with open(os.path.join(dst, "INPUT"), "w", encoding="ascii") as f:
        f.write(deck_txt)
    sp = os.path.join(os.path.dirname(dst), "shared_parent")
    if not os.path.lexists(sp):
        os.symlink(shared, sp)


def stage(a):
    _, cpus = g.env_cpus()
    kit = os.path.abspath(a.kit)
    val = os.path.join(os.path.abspath(a.build), "val", "host", "swangpu")
    serial = os.path.abspath(a.serial_exe)
    if g.ev.sha256_file(serial) != g.pinned_sha():
        g.die("serial oracle is not the pinned bbd80445")
    pdir, hours = pkg_parents()
    shared = os.path.join(pdir, "shared_parent")
    for d in ("ser", "cap", "work", "winds", "caps"):
        os.makedirs(os.path.join(kit, d), exist_ok=True)
    ser_jobs, cap_jobs, meta = [], [], []
    for i, h in enumerate(hours):
        src = os.path.join(pdir, h)
        deck = open(os.path.join(src, "INPUT")).read()
        rd = os.path.join(kit, "ser", h)
        if not os.path.isfile(os.path.join(rd, "parent.mat")):
            prep(src, rd, deck, shared)
            ser_jobs.append((f"ser_{h}", [serial], rd, {}))
        env = {"SWG_ADMIT": "implemented", "SWG_BACKEND": "cpu", "SWG_CAPSULE_MAX": "1"}
        if i == 0 and not os.path.isfile(os.path.join(kit, "caps", "parent_base.0001.swgc")):
            cd = os.path.join(kit, "cap", "base")
            prep(src, cd, deck, shared)
            cap_jobs.append(("cap_base", [val], cd, dict(env, SWG_CAPSULE=os.path.join(kit, "caps", "parent_base"))))
        wbin = os.path.join(kit, "winds", f"{h}_mcgrd.f32")
        if not os.path.isfile(wbin):
            cd = os.path.join(kit, "cap", f"w_{h}")
            if "STAT 50" not in deck:
                g.die(f"{h}: 'STAT 50' not in deck")
            prep(src, cd, deck.replace("STAT 50", "STAT 1"), shared)
            cap_jobs.append((f"cap_w_{h}", [val], cd, dict(env, SWG_CAPSULE=os.path.join(kit, "work", f"w_{h}"))))
        meta.append({"hour": h, "wlev_text": set_level(deck), "src": src})
    for nm, jobs in (("capture", cap_jobs), ("serial", ser_jobs)):
        if jobs:
            print(f"[parent stage] {len(jobs)} {nm} jobs on CPUs {cpus}", flush=True)
            for jn, (rc, wall, log_p) in g.run_parallel_cpu(jobs, cpus, timeout_s=1800).items():
                if rc != 0:
                    g.die(f"{jn} failed rc={rc}: {open(log_p, errors='replace').read()[-600:]}")
                print(f"[parent stage] {jn} rc=0 {wall:.1f}s", flush=True)
    for m in meta:
        h = m["hour"]
        wbin = os.path.join(kit, "winds", f"{h}_mcgrd.f32")
        if not os.path.isfile(wbin):
            cap = os.path.join(kit, "work", f"w_{h}.0001.swgc")
            g.extract_wind_binaries(cap, wbin, os.path.join(kit, "winds", f"{h}_grid.f32"))
            os.remove(cap)
        b_, c_ = g.crc32_file(wbin)
        m["wind"] = {"format": "mcgrd", "path": wbin, "bytes": b_, "crc32": c_}
        m["spcs"] = []
        for e in EDGES:
            p = os.path.join(m["src"], f"edge-{e}.spec")
            b_, c_ = g.crc32_file(p)
            m["spcs"].append({"path": p, "crc32": c_})
        m["ref"] = os.path.join(kit, "ser", h, "parent.mat")
        if not os.path.isfile(m["ref"]):
            g.die(f"missing serial ref {m['ref']}")
    shutil.rmtree(os.path.join(kit, "cap"), ignore_errors=True)
    with open(os.path.join(kit, "parent_kit.json"), "w") as f:
        json.dump({"hours": meta, "serial_sha256": g.pinned_sha()}, f, indent=1)
    print(f"[parent stage] ready: {len(meta)} hours", flush=True)


def drive(a):
    kit = os.path.abspath(a.kit)
    build = os.path.abspath(a.build)
    info = g.ev.load_strict(os.path.join(kit, "parent_kit.json"))
    out = os.path.join(kit, "out")
    if os.path.isdir(out):
        shutil.rmtree(out)
    os.makedirs(out)
    res = {"exe": os.path.join(build, "swg-serve"), "affinity": sorted(os.sched_getaffinity(0))}
    pdir, _ = pkg_parents()
    env_extra = {"SWG_SERVE_CUDA_SYNC": a.cuda_sync} if a.cuda_sync else None
    srv = g.ServeClient(res["exe"], [kit, pdir], backend="cuda", env_extra=env_extra)
    try:
        t0 = time.monotonic()
        res["load"] = srv.must({"op": "load_stage21", "name": "parent", "capsule": os.path.join(kit, "caps", "parent_base.0001.swgc"),
                                "streams": a.streams, "max_tile": a.max_tile, "roi": {"qty": [q[1] for q in QTY]}})
        res["load_wall_s"] = time.monotonic() - t0
        hrs = [{"label": m["hour"], "wlev": float(m["wlev_text"]), "wind": m["wind"],
                "bnd": {"spc_paths": [x["path"] for x in m["spcs"]], "crc32s": [x["crc32"] for x in m["spcs"]]},
                "output": os.path.join(out, f"serve_{m['hour']}.mat")} for m in info["hours"]]
        t0 = time.monotonic()
        res["run"] = srv.must({"op": "run_stage21", "name": "parent", "hours": hrs, "job": "parent12"})
        res["run_wall_s"] = time.monotonic() - t0
    finally:
        res["serve_close_rc"] = srv.close()
    # 12 standalone release CLI runs (the operational baseline the batch replaces)
    cli = os.path.join(build, "host", "swangpu")
    res["cli"] = []
    t_all = time.monotonic()
    for m in info["hours"]:
        rd = os.path.join(kit, "work", f"cli_{m['hour']}")
        prep(m["src"], rd, open(os.path.join(m["src"], "INPUT")).read(), os.path.join(pdir, "shared_parent"))
        t0 = time.monotonic()
        p = subprocess.run([cli], cwd=rd, capture_output=True, text=True, env=dict(os.environ, LC_ALL="C"), timeout=900)
        dt = time.monotonic() - t0
        mat = os.path.join(rd, "parent.mat")
        keep = os.path.join(out, f"cli_{m['hour']}.mat")
        if os.path.isfile(mat):
            shutil.copyfile(mat, keep)
        swg = [ln for ln in p.stdout.splitlines() + p.stderr.splitlines() if ln.startswith("SWG:")][:3]
        res["cli"].append({"hour": m["hour"], "rc": p.returncode, "wall_s": dt, "swg": swg,
                           "norm_end": os.path.isfile(os.path.join(rd, "norm_end"))})
        shutil.rmtree(rd, ignore_errors=True)
    res["cli_total_wall_s"] = time.monotonic() - t_all
    with open(a.result, "w") as f:
        json.dump(res, f, indent=1)


def score(a):
    kit = os.path.abspath(a.kit)
    info = g.ev.load_strict(os.path.join(kit, "parent_kit.json"))
    res = g.ev.load_strict(a.result)
    out = os.path.join(kit, "out")
    hours, tot_c, tot_m = [], 0, 0
    ok = res.get("run", {}).get("ok") is True
    for m in info["hours"]:
        h = m["hour"]
        c, mm, notes = g.mat_compare(os.path.join(out, f"serve_{h}.mat"), m["ref"], QTY)
        # the serial BLOCK also writes Xp/Yp (not ROI quantities): restrict to the requested five
        notes = [n for n in notes if not n.startswith("unexpected vars")]
        cc, cm, cn = (0, 0, ["missing"])
        if os.path.isfile(os.path.join(out, f"cli_{h}.mat")):
            cc, cm, cn = g.mat_compare(os.path.join(out, f"cli_{h}.mat"), m["ref"], QTY)
        hours.append({"hour": h, "wlev": m["wlev_text"], "serve_compared": c, "serve_bit_diffs": mm, "serve_notes": notes,
                      "cli_bit_diffs": cm, "cli_compared": cc})
        tot_c += c
        tot_m += mm
    serve_s = res.get("run_wall_s", 0.0)
    cli_s = res.get("cli_total_wall_s", 0.0)
    rep = {"pass": ok and tot_m == 0 and tot_c > 0 and all(x["serve_compared"] > 0 for x in hours),
           "hours": len(hours), "compared_floats": tot_c, "bit_diffs": tot_m,
           "cli_ok": all(x["rc"] == 0 and x["norm_end"] for x in res.get("cli", [])),
           "serve_load_s": res.get("load_wall_s"), "serve_run_12h_s": serve_s, "cli_12x_s": cli_s,
           "speedup_run_vs_cli": (cli_s / serve_s) if serve_s else None,
           "speedup_load_plus_run_vs_cli": (cli_s / (serve_s + res.get("load_wall_s", 0.0))) if serve_s else None,
           "serve_phase_us": {k: res.get("run", {}).get(k) for k in ("table_builds", "tables_us", "rebind_us", "forcing_us",
                                                                      "stage_us", "solve_us", "roi_mat_us", "write_us")},
           "per_hour": hours, "serial_sha256": info["serial_sha256"], "cli_swg": res.get("cli", [{}])[0].get("swg")}
    with open(a.out, "w") as f:
        json.dump(rep, f, indent=1)
    print(json.dumps({k: rep[k] for k in rep if k not in ("per_hour",)}, indent=1))
    return 0 if rep["pass"] else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sp = ap.add_subparsers(dest="cmd", required=True)
    for c in ("stage", "drive", "score"):
        p = sp.add_parser(c)
        p.add_argument("--kit", required=True)
        p.add_argument("--build", default=None)
        if c == "stage":
            p.add_argument("--serial-exe", default=g.default_serial_exe())
        if c == "drive":
            p.add_argument("--result", required=True)
            p.add_argument("--streams", type=int, default=2)
            p.add_argument("--max-tile", type=int, default=1)
            p.add_argument("--cuda-sync", default="")
        if c == "score":
            p.add_argument("--result", required=True)
            p.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.cmd == "stage":
        return stage(a)
    if a.cmd == "drive":
        return drive(a)
    return score(a)


if __name__ == "__main__":
    sys.exit(main() or 0)
