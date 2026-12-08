#!/usr/bin/env python3
"""Write run.json for a hosted GPU run directory so tools.swgcmp can read it as a run directory.

Usage: mk_runjson.py <serial-run-dir> <hosted-run-dir> <exe> <variant>

The record is derived from the serial reference run of the same deck (deck hash, effective options), but
everything that describes the candidate is recomputed from the candidate itself: output hashes and sizes,
executable hash, the iteration count of the hosted solve (swg_run.jsonl) and its status (norm_end + rc).
Lane m1b-coastal-core (prod DSO comparison against serial SWAN 41.51 bbd80445...).
"""
import hashlib
import json
import os
import sys


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ref, cand, exe, variant = sys.argv[1:5]
    run = json.load(open(os.path.join(ref, "run.json")))
    out = {}
    for f in run["outputs"]:
        p = os.path.join(cand, f)
        if not os.path.exists(p):
            sys.exit(f"mk_runjson: candidate output missing: {p}")
        out[f] = {"sha256": sha(p), "bytes": os.path.getsize(p)}
    recs = [json.loads(l) for l in open(os.path.join(cand, "swg_run.jsonl")) if l.strip()]
    solves = [r["solve"] for r in recs if r.get("solve")]
    if not solves:
        sys.exit("mk_runjson: no hosted solve record")
    iters = solves[-1].get("iterations")
    norm = os.path.exists(os.path.join(cand, "norm_end"))
    run.update(variant=variant, rundir=os.path.abspath(cand), exe_sha256=sha(exe), outputs=out,
               norm_end=norm, iterations=iters, status="ok" if norm else "failed",
               fp_profile=solves[-1].get("fp_profile"), backend=solves[-1].get("backend"))
    run.pop("fingerprint", None)
    run.pop("wall_s", None)
    json.dump(run, open(os.path.join(cand, "run.json"), "w"), indent=1)
    print(f"mk_runjson: {cand}/run.json variant={variant} iterations={iters} outputs={len(out)}")


if __name__ == "__main__":
    main()
