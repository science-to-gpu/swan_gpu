#!/usr/bin/env python3
"""V3 comparison of a hosted run with the serial oracle run of the same case.

  cmp_run.py <serial_dir> <host_dir> [--backend cuda|cpu|fortran] [--json FILE]

Every output file of the serial run must exist in the hosted run and be byte-identical. PRINT rule
(manager decision L0012): line 3 ("Execution started at ...") is dropped on both sides (asserted to be
that line), lines with the prefix ' SWG: ' are dropped from the hosted PRINT and their number must
equal the number of dispatches in swg_run.jsonl. With --backend every dispatch must have run on that
backend (witness from the run record). Exit 0 = identical, 1 = difference, 2 = usage.
"""
import argparse, json, os, sys

SKIP = {"run.json", "console.log", "swaninit", "norm_end", "Errfile", "INPUT", "swg_run.jsonl", "stderr.txt"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("serial"); ap.add_argument("host")
    ap.add_argument("--backend", default=None)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    res = {"serial": a.serial, "host": a.host, "files": {}, "problems": []}
    recs = []
    rr = os.path.join(a.host, "swg_run.jsonl")
    if os.path.exists(rr):
        recs = [json.loads(l) for l in open(rr) if l.strip()]
    disp = [r for r in recs if r.get("type") == "dispatch"]
    res["dispatches"] = len(disp)
    res["backends"] = [r["backend"] for r in disp]
    res["iterations"] = [(r.get("solve") or {}).get("iterations") for r in disp]
    res["handoff"] = [(r.get("solve") or {}).get("handoff") for r in disp]
    res["bridge_audit"] = [(r.get("solve") or {}).get("bridge_audit") for r in disp]
    res["test_hooks"] = [((r.get("solve") or {}).get("test_hooks") or []) + (r.get("test_hooks") or []) for r in disp]
    res["restored"] = [r.get("restored") for r in disp]
    res["crc"] = [(r.get("state_crc_pre"), r.get("state_crc_restore"), r.get("state_crc_post")) for r in disp]
    if not disp:
        res["problems"].append("no dispatch record")
    if a.backend and any(b != a.backend for b in res["backends"]):
        res["problems"].append("backend witness: %s, wanted %s for every dispatch" % (res["backends"], a.backend))
    names = sorted(n for n in os.listdir(a.serial) if n not in SKIP and os.path.isfile(os.path.join(a.serial, n)))
    for n in names:
        hp = os.path.join(a.host, n)
        if not os.path.isfile(hp):
            res["files"][n] = "missing"; res["problems"].append(n + " missing in the hosted run"); continue
        s = open(os.path.join(a.serial, n), "rb").read(); h = open(hp, "rb").read()
        if n == "PRINT":
            sl = s.split(b"\n"); hl = h.split(b"\n")
            if len(sl) < 3 or len(hl) < 3 or b"Execution started at" not in sl[2] or b"Execution started at" not in hl[2]:
                res["problems"].append("PRINT line 3 is not the 'Execution started at' line")
            del sl[2]; del hl[2]
            swg = [l for l in hl if l.startswith(b" SWG: ")]
            hl = [l for l in hl if not l.startswith(b" SWG: ")]
            res["swg_lines"] = len(swg)
            if len(swg) != len(disp):
                res["problems"].append("PRINT has %d ' SWG: ' lines for %d dispatches" % (len(swg), len(disp)))
            same = sl == hl
            if not same:
                for i, (x, y) in enumerate(zip(sl, hl)):
                    if x != y:
                        res["problems"].append("PRINT differs at line %d: serial %r host %r" % (i + 1, x[:90], y[:90])); break
                else:
                    res["problems"].append("PRINT differs in length: %d vs %d lines" % (len(sl), len(hl)))
        else:
            same = s == h
            if not same:
                res["problems"].append("%s differs (%d vs %d bytes)" % (n, len(s), len(h)))
        res["files"][n] = "identical" if same else "DIFFERENT"
    extra = sorted(n for n in os.listdir(a.host) if n not in SKIP and n not in names and os.path.isfile(os.path.join(a.host, n)))
    if extra:
        res["problems"].append("extra files in the hosted run: %s" % extra)
    res["identical"] = sum(v == "identical" for v in res["files"].values())
    res["ok"] = not res["problems"]
    if a.json:
        json.dump(res, open(a.json, "w"), indent=1)
    print(json.dumps({k: res[k] for k in ("ok", "identical", "dispatches", "backends", "iterations", "handoff", "bridge_audit", "problems")}))
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
