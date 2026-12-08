#!/usr/bin/env python3
"""Savepoint fixtures: generated, content-addressed, located through a small manifest in git (swg-oracle skill).

  fixture.py make <name> <case> [K=V ...] [--require phase,phase,...]
                                            run `inst` with the savepoint selection K=V (SWG_SP_* without the prefix,
                                            e.g. EVERY=499,7 PT_ITERS=1:2; default = the parity selection), store the
                                            file under $SWG_FIXTURE_ROOT/<id>/ (default $SWG_DATA/fixtures, scripts/host.sh) and write tests/oracle/fixtures/<name>.json.
                                            --require: SWOMPU phases (entry psel prosd wind pred intgrl obst source action
                                            solpre solve rescale adddis limiter exit) at least one recorded task must take
  fixture.py census <name> [--require ...]  add the branch census to an existing manifest (file hash must match)
  fixture.py rebuild [name ...]             regenerate every (or the named) manifest's fixture if it is missing and
                                            verify it against the manifest
  fixture.py path <name>                    print the savepoint file of a fixture (rebuilds nothing)

<id> = sha256(case deck, inst executable, patches, selection)[:16].  A fixture counts only with its proof: every
bit-preserving output of the generating run equals the `serial` hashes of the case manifest (savepoints enabled).
Verification on rebuild: identical file hash, or - where the oracle itself is undefined (quirk Q1) - identical
record by record outside the masked values.  Every manifest carries a BRANCH census (oracle/tools/parity.py
branch_census: per recorded task the path through SWOMPU's phases, checked against the task's IDTOT) and the phases
the fixture is REQUIRED to exercise; both are asserted when the fixture is made and again on every rebuild.
Branches inside the called routines need the `cov` variant and are not produced here (open item).
"""
import collections
import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "tools"))
import caseman  # noqa: E402
import parity   # noqa: E402

import hostcfg  # noqa: E402

FROOT = os.environ.get("SWG_FIXTURE_ROOT") or hostcfg.data("fixtures")
MDIR = os.path.join(ROOT, "tests", "oracle", "fixtures")


def fpath(man):
    """Savepoint file of a manifest: stored relative to the fixture root (an absolute path = manifest of an older version)."""
    return man["file"] if os.path.isabs(man["file"]) else os.path.join(FROOT, man["file"])


def ident(case, sel):
    m, fp = caseman.manifest(case), caseman.fingerprint("inst")
    key = {"deck": m["deck_sha256"], "exe": fp.get("exe_sha256"), "patches": fp.get("patches_sha256"), "selection": sel}
    return hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()[:16], fp


def generate(name, case, sel):
    from swgio import SwgspFile
    fid, fp = ident(case, sel)
    d = os.path.join(FROOT, fid)
    env = {"SWG_SP_FILE": "sp.swgsp", **{"SWG_SP_" + k: v for k, v in sel.items()}}
    r = parity.run(case, "inst", os.path.join(d, "run"), env)
    m = caseman.manifest(case)
    proof = {f: r["outputs"].get(f, {}).get("sha256") == h for f, h in m["reference"]["outputs"].items()}
    sp = os.path.join(d, "run", "sp.swgsp")
    f = SwgspFile(sp)
    census = collections.Counter(rec.name for rec in f.records)
    return {"name": name, "id": fid, "case": case, "selection": sel, "file": os.path.relpath(sp, FROOT), "savepoint_sha256": parity.sha(sp),
            "bytes": os.path.getsize(sp), "records": len(f.records), "census": dict(sorted(census.items())),
            "branch_census": parity.branch_census(sp),
            "oracle": {"variant": "inst", "exe_sha256": fp.get("exe_sha256"), "patches_sha256": fp.get("patches_sha256"),
                       "tarball_sha256": fp.get("tarball_sha256"), "flags": fp.get("flags")},
            "deck_sha256": m["deck_sha256"], "iterations": r["iterations"],
            "proof": {"rule": "bit-preserving outputs of the generating run (savepoints on) == serial hashes of the case manifest",
                      "serial_exe_sha256": m["reference"]["exe_sha256"], "outputs_equal_serial": proof, "pass": all(proof.values()) and bool(proof)}}


def branches_ok(man):
    """The branch assertion of a fixture: census consistent, every required phase taken by at least one task."""
    bc = man.get("branch_census")
    if not bc:
        return "no branch census in the manifest"
    if not bc["ok"]:
        return f"branch census inconsistent: {bc['notes'][:2]}"
    missing = [ph for ph in man.get("required_phases", []) if not bc.get("phase_tasks", {}).get(ph)]
    return f"required phase(s) not exercised: {missing}" if missing else None


def main():
    a = sys.argv[1:]
    require = None
    if "--require" in a:
        i = a.index("--require")
        require = [x for x in a[i + 1].split(",") if x]
        a = a[:i] + a[i + 2:]
    if len(a) >= 3 and a[0] == "make":
        sel = dict(x.split("=", 1) for x in a[3:]) or {k[7:]: v for k, v in parity.SP_ENV.items() if k != "SWG_SP_FILE"}
        man = generate(a[1], a[2], sel)
        man["required_phases"] = require or []
        if not man["proof"]["pass"]:
            sys.exit(f"[fixture] {a[1]}: outputs differ from serial - not a fixture: {man['proof']['outputs_equal_serial']}")
        if branches_ok(man):
            sys.exit(f"[fixture] {a[1]}: {branches_ok(man)} - not a fixture")
        os.makedirs(MDIR, exist_ok=True)
        with open(os.path.join(MDIR, a[1] + ".json"), "w") as f:
            json.dump(man, f, indent=1)
            f.write("\n")
        print(f"[fixture] {a[1]}: {man['records']} records, {man['bytes']} bytes, id {man['id']} -> {fpath(man)}")
        return 0
    if len(a) >= 2 and a[0] == "census":
        mp = os.path.join(MDIR, a[1] + ".json")
        man = json.load(open(mp))
        if not os.path.exists(fpath(man)) or parity.sha(fpath(man)) != man["savepoint_sha256"]:
            sys.exit(f"[fixture] {a[1]}: the fixture file is missing or is not the one of the manifest (run `rebuild`)")
        man["branch_census"] = parity.branch_census(fpath(man))
        man["required_phases"] = require if require is not None else man.get("required_phases", [])
        if branches_ok(man):
            sys.exit(f"[fixture] {a[1]}: {branches_ok(man)}")
        with open(mp, "w") as f:
            json.dump(man, f, indent=1)
            f.write("\n")
        bc = man["branch_census"]
        print(f"[fixture] {a[1]}: branch census of {bc['tasks']} tasks: computed {bc['computed']}, no bin in sweep "
              f"{bc['no_bin_in_sweep']}, early return {bc['early_return']}; required {man['required_phases']}")
        return 0
    if a and a[0] == "path":
        print(fpath(json.load(open(os.path.join(MDIR, a[1] + ".json")))))
        return 0
    if a and a[0] == "rebuild":
        names = a[1:] or sorted(x[:-5] for x in os.listdir(MDIR) if x.endswith(".json")) if os.path.isdir(MDIR) else a[1:]
        bad = 0
        for n in names:
            old = json.load(open(os.path.join(MDIR, n + ".json")))
            new = generate(n, old["case"], old["selection"])
            same = new["id"] == old["id"] and new["savepoint_sha256"] == old["savepoint_sha256"]
            how = "identical"
            if new["id"] == old["id"] and not same and new["census"] == old["census"] and new["proof"]["pass"]:
                # the stored hash is of another run: allowed only where the oracle is undefined (Q1) - needs both files
                how = "hash differs (undefined oracle values, Q1?): compare with oracle/tools/parity.py recordwise"
            new["required_phases"] = old.get("required_phases", [])
            why = branches_ok(new) or (None if new["branch_census"] == old.get("branch_census") else "branch census differs from the manifest")
            ok = same and new["proof"]["pass"] and not why
            if why:
                how = why
            bad += not ok
            print(f"[fixture] {n}: {'OK' if ok else 'MISMATCH'} {how if not ok else ''} id {new['id']} (manifest {old['id']})")
        return 1 if bad else 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main())
