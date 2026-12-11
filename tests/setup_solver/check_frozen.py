#!/usr/bin/env python3
"""Verify a fresh pinned-serial oracle run reproduces a frozen m5_setup_* case.json byte for byte.

Usage: check_frozen.py <repo_root> <case_name> <run_dir>
Exit 0 only when:
  - case.json has a frozen reference produced by the pinned serial oracle (cmake/oracle_pin.txt)
  - deck_sha256 and every committed input file match their SHA-256 on disk
  - run_dir/run.json reports status == "ok" and norm_end is true
  - every bit_preserving_outputs file AND every output recorded in reference.outputs matches SHA-256 byte for byte
"""
from __future__ import annotations

import hashlib
import os
import sys


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def pinned_exe_sha(root: str) -> str:
    with open(os.path.join(root, "cmake", "oracle_pin.txt")) as f:
        for line in f:
            if line.startswith("exe_sha256:"):
                return line.split(":", 1)[1].strip()
    sys.exit("[check_frozen] missing exe_sha256 in cmake/oracle_pin.txt")


def main() -> int:
    if len(sys.argv) != 4:
        sys.exit("Usage: check_frozen.py <repo_root> <case_name> <run_dir>")
    root, cname, rundir = sys.argv[1:4]
    sys.path.insert(0, os.path.join(root, "tests", "lib"))
    import swg_evidence  # noqa: E402

    cdir = os.path.join(root, "tests", "cases", cname)
    m = swg_evidence.load_strict(os.path.join(cdir, "case.json"))
    ref = m.get("reference")
    if not isinstance(ref, dict) or not ref.get("outputs"):
        sys.exit(f"[check_frozen] {cname}: case.json has no frozen reference (run --adopt-fixtures first)")

    pin = pinned_exe_sha(root)
    if ref.get("exe_sha256") != pin:
        sys.exit(f"[check_frozen] {cname}: reference exe_sha256 {ref.get('exe_sha256')} != pin {pin}")

    deck_sha = sha256_file(os.path.join(cdir, m["deck"]))
    if deck_sha != m.get("deck_sha256"):
        sys.exit(f"[check_frozen] {cname}: INPUT.swn sha256 mismatch ({deck_sha} != {m.get('deck_sha256')})")
    for inp in m.get("inputs", []):
        actual_in = sha256_file(os.path.join(root, inp["src"]))
        if actual_in != inp["sha256"]:
            sys.exit(f"[check_frozen] {cname}: input {inp['name']} sha256 mismatch")

    run = swg_evidence.load_strict(os.path.join(rundir, "run.json"))
    if run.get("status") != "ok" or not run.get("norm_end") or run.get("exe_sha256") != pin:
        sys.exit(f"[check_frozen] {cname}: run not ok (status={run.get('status')}, norm_end={run.get('norm_end')})")

    ref_outs = ref["outputs"]
    req_outs = sorted(set(m.get("bit_preserving_outputs", [])) | set(ref_outs.keys()))
    if not req_outs:
        sys.exit(f"[check_frozen] {cname}: empty output list")
    for fname in req_outs:
        if fname not in ref_outs:
            sys.exit(f"[check_frozen] {cname}: bit-preserving output {fname} missing from frozen reference")
        p = os.path.join(rundir, fname)
        if not os.path.isfile(p):
            sys.exit(f"[check_frozen] {cname}: output {fname} missing in {rundir}")
        got = sha256_file(p)
        if got != ref_outs[fname]:
            sys.exit(f"[check_frozen] {cname}: output {fname} differs ({got} != {ref_outs[fname]})")
    print(f"[check_frozen] PASS {cname}: {len(req_outs)} frozen outputs byte-identical to pinned {pin[:12]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
