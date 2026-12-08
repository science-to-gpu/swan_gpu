#!/usr/bin/env python3
"""Visitation gate: the exported serial rank of every task must equal an INDEPENDENT reconstruction.

  check_visit.py <sp.swgsp> [--out JSON]

structured  The order is rebuilt here from SWAN's sweep bounds (swancom1.ftn:1741-1827, serial host: no halo)
            and row loop (swancom1.ftn:1949-1990):  DO IY = IY1, IY2, -IYSTEP ; DO IX = IX1, IX2, -KSX,
            using only the grid dimensions of the savepoint file - not the exported order itself.
mesh        The order must equal SWAN's own front lists, exported once at solve entry:
            concatenation over ifront = 1..nfront(s) of flist(fptr(ifront,s) : fptr(ifront+1,s)-1, s)
            (SwanCompUnstruc.ftn90:841-850).
A swapped pair, a missing visit or a different sweep count fails (mutants are part of the check itself).
"""
import argparse, json, os, sys
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "tools")))
from swgio import SwgspFile  # noqa: E402


def structured_order(mxc, myc, kreptx, oned, sweep):
    lo_x = (2, mxc) if kreptx == 0 else (1, mxc)                 # sweeps that run in +x
    dn_x = (mxc - 1, 1) if kreptx == 0 else (mxc, 1)             # sweeps that run in -x
    if sweep == 1:
        ix1, ix2, iy1, iy2, ksx, ksy = lo_x[0], lo_x[1], 2, myc, -1, -1
    elif sweep == 2:
        ix1, ix2, iy1, iy2, ksx, ksy = dn_x[0], dn_x[1], 2, myc, +1, -1
    elif sweep == 3:
        ix1, ix2, iy1, iy2, ksx, ksy = dn_x[0], dn_x[1], myc - 1, 1, +1, +1
    else:
        ix1, ix2, iy1, iy2, ksx, ksy = lo_x[0], lo_x[1], myc - 1, 1, -1, +1
    iystep = ksy
    if oned:
        iy1, iy2, iystep = 1, 1, 1
    ys = range(iy1, iy2 + (1 if -iystep > 0 else -1), -iystep)
    xs = range(ix1, ix2 + (1 if -ksx > 0 else -1), -ksx)
    return np.array([(ix, iy) for iy in ys for ix in xs], dtype=np.int64).reshape(-1, 2)


def mesh_order(f, sweep):
    nfront = np.ravel(np.asarray(f.one("unstr.nfront").data()))
    fptr, flist = np.asarray(f.one("unstr.fptr").data()), np.asarray(f.one("unstr.flist").data())
    out = []
    for ifront in range(1, int(nfront[sweep - 1]) + 1):
        a, b = int(fptr[ifront - 1, sweep - 1]), int(fptr[ifront, sweep - 1]) - 1
        out.extend(int(v) for v in flist[a - 1:b, sweep - 1])
    return np.array([(v, 0) for v in out], dtype=np.int64).reshape(-1, 2)


def check(path):
    f = SwgspFile(path)
    d = f.dims()
    mesh = d["OPTG"] == 5
    res = {"file": path, "grid": "mesh" if mesh else "structured", "sweeps_checked": 0, "tasks_checked": 0, "mismatches": [],
           "sweeps_per_iteration": {}}
    cache = {}
    for it in f.iterations():
        sw = sorted(r.sweep for r in f.find("visit", iter=it))
        res["sweeps_per_iteration"][str(it)] = len(sw)
        expect_n = 2 if d["ONED"] else 4
        if mesh:                                                 # all sweep directions of the mesh, or one full-circle sweep
            nsw = int(np.asarray(f.one("unstr.nfront").data()).size)
            if len(sw) not in (1, nsw):
                res["mismatches"].append({"iter": it, "why": f"{len(sw)} sweeps, mesh has {nsw} sweep directions"})
        if not mesh and len(sw) != expect_n:
            res["mismatches"].append({"iter": it, "why": f"{len(sw)} sweeps, expected {expect_n}"})
        for s in sw:
            got = np.asarray(f.visits(it, s), dtype=np.int64)
            if s not in cache:
                cache[s] = mesh_order(f, s) if mesh else structured_order(d["MXC"], d["MYC"], d["KREPTX"], d["ONED"], s)
            exp = cache[s]
            res["sweeps_checked"] += 1
            res["tasks_checked"] += int(len(got))
            if got.shape != exp.shape or not np.array_equal(got, exp):
                n = min(len(got), len(exp))
                bad = np.flatnonzero((got[:n] != exp[:n]).any(axis=1))
                res["mismatches"].append({"iter": it, "sweep": s, "exported": int(len(got)), "expected": int(len(exp)),
                                          "first_diff_rank": int(bad[0]) + 1 if bad.size else n + 1})
    # the check must be able to fail: a swapped pair and a dropped visit in the last checked sweep
    kill = 0
    if res["sweeps_checked"]:
        sw = np.array(got, copy=True); sw[[0, 1]] = sw[[1, 0]]
        kill += int(not np.array_equal(sw, exp)) + int(got[:-1].shape != exp.shape)
    res["self_mutants_killed"] = f"{kill}/2"
    ok = res["sweeps_checked"] > 0 and res["tasks_checked"] > 0 and not res["mismatches"] and kill == 2
    res["verdict"] = "PASS" if ok else "FAIL"
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("sp")
    ap.add_argument("--out")
    a = ap.parse_args()
    r = check(a.sp)
    if a.out:
        with open(a.out, "w") as fh:
            json.dump(r, fh, indent=1); fh.write("\n")
    print(f"[check_visit] {r['verdict']} {r['grid']} sweeps={r['sweeps_checked']} tasks={r['tasks_checked']} "
          f"mismatches={len(r['mismatches'])} {r['mismatches'][:2]} file={a.sp}")
    sys.exit(0 if r["verdict"] == "PASS" else 1)
