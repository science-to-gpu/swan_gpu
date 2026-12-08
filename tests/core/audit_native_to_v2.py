#!/usr/bin/env python3
"""Build a `swg-conflicts 2` file (src/sched/sched.h) from the lossless native log of the access audit
of the serial oracle (lane m0-oracle: conflicts.iter<k>.sweep<s>.native.tsv + .visits.tsv).

Stand-in for the version-2 export of tools/audit/conflicts.py, used to test the parser and the checker
on real audit data. Rules (fail closed: anything that cannot be expressed stops the conversion):
  * task   = visit with KGRPNT > 1, index in serial rank order, with its visit rank;
    dry    = visit with KGRPNT = 1 (permanent-dry slot 1), not a task.
  * AC2 / COMPDA.<col> edge at a point > 1  -> `edge` with the bin range (array -1 = AC2, j = column).
  * AC2 / COMPDA.<col> edge at point 1      -> `dedge` by visit rank.
  * static: / heap: / solver-local: edge    -> `state` + `sedge`; RAW and WAR* are labelled flow,
    WAW scratch. `sedge` endpoints are task indices, so a WAW chain that runs through slot-1 visits is
    bridged to the next task writer (the order between the task writers is kept); a flow edge with a
    slot-1 visit as endpoint cannot be expressed and is an error.
Usage: audit_native_to_v2.py --native F --visits F --column JHS=<j> [--drop-state SUBSTR] > out.txt"""
import argparse
import hashlib
import sys


def rows(path):
    with open(path) as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            yield line.rstrip("\n").split("\t")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--native", required=True)
    ap.add_argument("--visits", required=True)
    ap.add_argument("--column", action="append", default=[], help="COMPDA column NAME=index (e.g. JHS=7)")
    ap.add_argument("--drop-state", action="append", default=[], help="omit states whose name contains SUBSTR (test variants)")
    a = ap.parse_args()
    columns = dict((kv.split("=")[0], int(kv.split("=")[1])) for kv in a.column)
    head = open(a.native).readline()
    it = int(head.split("| iter ")[1].split()[0])
    sweep = int(head.split(" sweep ")[1].split()[0])

    task_of, dry, tasks = {}, [], []
    nvisits = 0
    for rank, ix, iy, k, _kind in rows(a.visits):
        nvisits += 1
        if int(k) > 1:
            task_of[int(rank)] = len(tasks)
            tasks.append((int(ix), int(iy), int(k), int(rank)))
        else:
            dry.append((int(rank), int(ix), int(iy)))

    def array_id(loc):
        if loc == "AC2":
            return -1
        name = loc.split(".", 1)[1]
        if name not in columns:
            sys.exit("COMPDA column %s: pass --column %s=<index>" % (name, name))
        return columns[name]

    edges, dedges, state_rows = [], [], {}
    it_rows = rows(a.native)
    header = next(it_rows)
    assert header[:5] == ["from_rank", "to_rank", "kind", "location", "point"], header
    for r in it_rows:
        fr, to, kind, loc, point, is_lo, is_hi, mask = int(r[0]), int(r[1]), r[2], r[3], int(r[4]), r[5], r[6], r[7]
        if loc == "AC2" or loc.startswith("COMPDA."):
            if point == 1:
                dedges.append((fr, to, kind, array_id(loc)))
            else:
                if fr not in task_of or to not in task_of:
                    sys.exit("edge on point %d with a slot-1 visit as endpoint (ranks %d -> %d): not expressible" % (point, fr, to))
                edges.append((task_of[fr], task_of[to], kind, array_id(loc), point, is_lo, is_hi, mask))
        else:
            state_rows.setdefault(loc, []).append((fr, to, kind))

    states, sedges, bridged, dropped = [], [], 0, 0
    for loc in sorted(state_rows):
        if any(s in loc for s in a.drop_state):
            dropped += len(state_rows[loc])
            continue
        storage, name = loc.split(":", 1)
        storage = {"static": "static", "heap": "heap", "solver-local": "local"}[storage]
        sid = len(states) + 1
        states.append((sid, storage, name.replace(" ", "_")))
        carry = {}  # slot-1 visit rank -> task that wrote the location last before it
        for fr, to, kind in sorted(state_rows[loc]):
            if kind != "WAW":
                if fr not in task_of or to not in task_of:
                    sys.exit("flow edge %s on %s with a slot-1 visit as endpoint (ranks %d -> %d): not expressible" % (kind, loc, fr, to))
                sedges.append((task_of[fr], task_of[to], kind, sid, "flow"))
                continue
            src = task_of[fr] if fr in task_of else carry.get(fr)
            if to in task_of:
                if src is not None:
                    sedges.append((src, task_of[to], kind, sid, "scratch"))
                    bridged += fr not in task_of
            else:
                carry[to] = src

    out = sys.stdout
    out.write("swg-conflicts 2\n")
    out.write("# converted by tests/core/audit_native_to_v2.py from the native audit log (lane m0-oracle)\n")
    out.write("# native sha256 %s\n" % hashlib.sha256(open(a.native, "rb").read()).hexdigest())
    out.write("# visits sha256 %s\n" % hashlib.sha256(open(a.visits, "rb").read()).hexdigest())
    out.write("# WAW chains bridged over slot-1 visits: %d; state edges dropped by --drop-state: %d\n" % (bridged, dropped))
    out.write("iter %d\nsweep %d ntasks %d nvisits %d\n" % (it, sweep, len(tasks), nvisits))
    for i, (ix, iy, k, rank) in enumerate(tasks):
        out.write("task %d %d %d %d %d\n" % (i, ix, iy, k, rank))
    for d in dry:
        out.write("dry %d %d %d\n" % d)
    for s in states:
        out.write("state %d %s %s\n" % s)
    for e in edges:
        out.write("edge %d %d %s %d %d %s %s %s\n" % e)
    for e in sedges:
        out.write("sedge %d %d %s %d %s\n" % e)
    for e in dedges:
        out.write("dedge %d %d %s %d\n" % e)
    out.write("end\n")


if __name__ == "__main__":
    main()
