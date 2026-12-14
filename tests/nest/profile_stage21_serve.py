#!/usr/bin/env python3
"""D-S21-SPEED per-phase run_stage21 profile (lane stage21-serve-speed).

Drives one swg-serve binary over a staged gate kit (tests/nest/gate_stage21_batch.py stage) in the operational R4 shape:
every hour has its own tide (-> every tile is a WLEV/KGRPNT cache miss: build_m1pos_tables + device rebind per hour),
streams=2, max_tile=1. Two basins: bs_no (spherical, per-hour wind FIELD, BOUNDSPEC, 49,481 nodes) and dcart
(Cartesian 1:1, uniform wind, per-hour wet_mask = dynamic KGRPNT). Writes one JSON with the reply phase fields
(tables_us, rebind_us, forcing_us, stage_us, solve_us, roi_mat_us, write_us) and the per-hour MAT CRCs.
Run under the GPU lock and the CPU pinning of the caller (taskset -c 0 for the single-core profile).
"""
import argparse
import json
import os
import shutil
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gate_stage21_batch import ServeClient, ev  # noqa: E402

PHASES = ["validate_read_us", "tables_us", "rebind_us", "forcing_us", "stage_us", "solve_us", "roi_mat_us", "write_us"]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--exe", required=True)
    ap.add_argument("--kit", required=True)
    ap.add_argument("--out", required=True, help="output JSON")
    ap.add_argument("--label", required=True)
    ap.add_argument("--hours", type=int, default=16)
    ap.add_argument("--streams", type=int, default=2)
    ap.add_argument("--max-tile", type=int, default=1)
    ap.add_argument("--heterogeneous-wlev", action="store_true")
    ap.add_argument("--executor", default="")
    ap.add_argument("--prep-threads", type=int, default=0)
    a = ap.parse_args()
    kit = os.path.abspath(a.kit)
    info = ev.load_strict(os.path.join(kit, "kit.json"))
    odir = os.path.join(kit, "prof_out", a.label)
    if os.path.isdir(odir):
        shutil.rmtree(odir)
    os.makedirs(odir)
    res = {"label": a.label, "exe": os.path.abspath(a.exe), "affinity": sorted(os.sched_getaffinity(0)),
           "hours": a.hours, "streams": a.streams, "max_tile": a.max_tile, "basins": {}}
    srv = ServeClient(a.exe, [kit], backend="cuda")
    try:
        # ---- bs_no: spherical, varying wind field, 6 BOUNDSPEC .spc, distinct tide every hour
        h16 = info["hours_16"]

        def bs_hour(i, tag):
            hm = h16[i % 16]
            return {"label": f"{tag}{i:03d}", "wlev": round(-0.9 + 0.0731 * i, 4),
                    "wind": {"format": "mcgrd", "path": hm["mcgrd"]["path"], "bytes": hm["mcgrd"]["bytes"],
                             "crc32": hm["mcgrd"]["crc32"]},
                    "bnd": {"spc_paths": [x["path"] for x in hm["spcs"]], "crc32s": [x["crc32"] for x in hm["spcs"]]},
                    "output": os.path.join(odir, f"bs_{tag}{i:03d}.mat")}

        # ---- dcart: Cartesian 1:1, uniform wind, per-hour wet_mask cycling over the 4 staged tide masks
        dyn = info["dyn"]
        cart = dyn["cart"]
        mkeys = sorted(dyn["masks"].keys())

        def cart_hour(i, tag):
            ch = cart["hours"][i % len(cart["hours"])]
            m = dyn["masks"][mkeys[i % len(mkeys)]]
            return {"label": f"{tag}{i:03d}", "wlev": round(-0.6 + 0.0517 * i, 4),
                    "wind": {"u10": cart["u10"] + 0.25 * (i % 7), "wdic": cart["wdic"] + 0.05 * (i % 5)},
                    "bnd": {"spc_paths": [x["path"] for x in ch["spcs"]], "crc32s": [x["crc32"] for x in ch["spcs"]]},
                    "wet_mask": {"path": m["path"], "bytes": m["bytes"], "crc32": m["crc32"]},
                    "output": os.path.join(odir, f"dcart_{tag}{i:03d}.mat")}

        for name, cap, mk in (("bs_no", "bs_no_base.0001.swgc", bs_hour), ("dcart", "dcart_base.0001.swgc", cart_hour)):
            load_req = {"op": "load_stage21", "name": name, "capsule": os.path.join(kit, "caps", cap),
                        "streams": a.streams, "max_tile": a.max_tile}
            if a.heterogeneous_wlev:
                load_req["heterogeneous_wlev"] = True
            if a.executor:
                load_req["executor"] = a.executor
            if a.prep_threads > 0:
                load_req["prep_threads"] = a.prep_threads
            ld = srv.must(load_req)
            srv.must({"op": "run_stage21", "name": name, "hours": [mk(i, "w") for i in range(2)], "job": "warm"})
            st0 = srv.must({"op": "stats"})
            t0 = time.monotonic()
            r = srv.must({"op": "run_stage21", "name": name, "hours": [mk(i, "h") for i in range(a.hours)], "job": "timed"})
            wall = time.monotonic() - t0
            st1 = srv.must({"op": "stats"})
            b = {"load_us": ld.get("load_us"), "mcgrd": ld.get("mcgrd"), "client_wall_s": wall,
                 "per_hour_s": wall / a.hours, "table_builds": r.get("table_builds"),
                 "timing_us": r.get("timing_us"), "tiles_executed": r.get("tiles_executed"),
                 "device_allocs_before": st0.get("device_allocs"), "device_allocs_after": st1.get("device_allocs"),
                 "hours": [{k: hr.get(k) for k in ("label", "wlev", "iterations", "mat_crc32", "mat_bytes")}
                           for hr in r.get("hours", [])]}
            for p in PHASES:
                b[p] = r.get(p)
                b[p.replace("_us", "_ms_per_hour")] = (r.get(p) or 0) / 1000.0 / a.hours
            res["basins"][name] = b
            srv.must({"op": "unload_stage21", "name": name})
    finally:
        res["close_rc"] = srv.close()
    shutil.rmtree(odir, ignore_errors=True)
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)
    for name, b in res["basins"].items():
        print(f"[{a.label}] {name}: {b['per_hour_s']*1000:.1f} ms/h client; " +
              " ".join(f"{p[:-3]}={b[p.replace('_us', '_ms_per_hour')]:.1f}" for p in PHASES))


if __name__ == "__main__":
    main()
