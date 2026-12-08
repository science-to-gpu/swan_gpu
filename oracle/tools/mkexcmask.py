#!/usr/bin/env python3
"""Register / check the exception masks of MATLAB block output (the only non-finite values swgcmp tolerates).

    mkexcmask.py --root <run root> [--check] [case ...]      run directories <root>/<case>-serial

SWAN writes its exception value into single-precision block output as the integer NANVAL = 255*2**23+1 =
0x7F800001 (SWAN 41.51 swanout2.ftn:2909; written at 3027-3032 where the value equals the exception value of the
quantity and that value is not 0).  For every such field of the pinned `serial` reference run this tool records
where the fills are (count + digest of the position mask) in tests/oracle/exception_masks/<case>.json.  swgcmp
accepts a fill only where the registered mask of that observable has one.

A run counts only if it is the reference of the case manifest: status ok, variant serial, the manifest's
executable, and the manifest's hash of the file.  Any non-finite value other than the sentinel aborts the
registration.  --check registers nothing: it verifies that the committed registry equals what the runs give.
What is NOT established here: WHY SWAN has its exception value at a position (dry, outside the grid, undefined
quantity) - the mask is the oracle's, taken as the reference like every other oracle output.
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "tools"))
import numpy as np                                    # noqa: E402
import caseman                                        # noqa: E402
from swgcmp.core import FILL_SENTINEL, fill_digest   # noqa: E402
from swgcmp.loaders import load_mat5                  # noqa: E402

OUT = os.path.join(ROOT, "tests", "oracle", "exception_masks")
SOURCE = "SWAN 41.51 swanout2.ftn:2909 (NANVAL = 255*2**23+1), 3027-3032 (written where the value equals the exception value)"


def registry(case, rdir):
    m = caseman.manifest(case)
    run = json.load(open(os.path.join(rdir, "run.json")))
    ref = m["reference"]
    # the executable that produced the manifest hashes, or the pinned reference build (cmake/oracle_pin.txt); either
    # way every block-output file must have the hash of the manifest (checked below), so the masks are the reference's
    if run["status"] != "ok" or run["variant"] != "serial" or run["exe_sha256"] not in (ref["exe_sha256"], caseman.pinned_exe()):
        sys.exit(f"[mkexcmask] {case}: {rdir} is not an ok run of the manifest's serial executable or of the pinned reference build")
    fields = {}
    for f in sorted(run["outputs"]):
        if not f.lower().endswith(".mat"):
            continue
        if ref["outputs"].get(f) != run["outputs"][f]["sha256"]:
            sys.exit(f"[mkexcmask] {case}: {f} does not have the hash of the case manifest")
        for name, fld in load_mat5(os.path.join(rdir, f), f).items():
            if fld.kind != "real":
                continue
            a = np.asarray(fld.data())
            fill = np.zeros(a.shape, bool) if fld.fill is None else np.asarray(fld.fill, bool)
            with np.errstate(invalid="ignore"):
                other = int((~np.isfinite(a.astype(np.float64)) & ~fill).sum())
            if other:
                sys.exit(f"[mkexcmask] {case}: {name} holds {other} non-finite value(s) that are not the sentinel")
            if fill.any():
                fields[name] = {"shape": list(a.shape), "n_fill": int(fill.sum()), "sha256": fill_digest(fill)}
    return {"schema": "swg-exception-masks-1", "case": case, "sentinel": "0x%08X" % FILL_SENTINEL, "source": SOURCE,
            "oracle": {"variant": "serial", "exe_sha256": ref["exe_sha256"]}, "fields": fields}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--out", default=None, help="write the result of --check as JSON")
    ap.add_argument("cases", nargs="*")
    a = ap.parse_args()
    res, bad = {}, 0
    for case in a.cases or caseman.cases():
        doc = registry(case, os.path.join(a.root, f"{case}-serial"))
        p = os.path.join(OUT, case + ".json")
        if a.check:
            old = json.load(open(p)) if os.path.exists(p) else None
            same = (old == doc) if doc["fields"] or old else True
            res[case] = {"fields": len(doc["fields"]), "fills": sum(v["n_fill"] for v in doc["fields"].values()), "equal_committed": bool(same)}
            bad += not same
        elif doc["fields"]:
            os.makedirs(OUT, exist_ok=True)
            with open(p, "w") as f:
                json.dump(doc, f, indent=1)
                f.write("\n")
            res[case] = {"fields": len(doc["fields"]), "fills": sum(v["n_fill"] for v in doc["fields"].values())}
        elif os.path.exists(p):
            sys.exit(f"[mkexcmask] {case}: no fill in the run but a registry file exists: {p}")
        print(f"[mkexcmask] {case}: {res.get(case, {'fields': 0})}")
    if a.out:
        with open(a.out, "w") as f:
            json.dump({"check": a.check, "cases": res, "pass": bad == 0}, f, indent=1)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
