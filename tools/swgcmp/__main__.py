import argparse
import json
import sys

from .api import compare_paths
from .strictjson import finite_json


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "twin":
        if len(argv) > 1 and argv[1] in ("census", "replay", "merge"):          # replay under the actual judge
            from .twin import main as twin_main
        else:                                                                    # calibration form (scripts/gate_m0_oracle.sh)
            from .twin_calibrate import main as twin_main
        return twin_main(argv[1:])
    ap = argparse.ArgumentParser(prog="swgcmp")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("compare")
    c.add_argument("ref"); c.add_argument("cand")
    c.add_argument("--tol"); c.add_argument("--only"); c.add_argument("--case"); c.add_argument("--label")
    c.add_argument("--mode", choices=("prod", "strict"), default="prod",
                   help="prod: judge with the tolerance table; strict: every field exact (zero differing defined words)")
    c.add_argument("--roi", action="store_true", help="require every quantity of the table's roi_manifest")
    c.add_argument("--out", required=True)
    s = sub.add_parser("selftest")
    s.add_argument("--out")
    t = sub.add_parser("twin")
    t.add_argument("rest", nargs=argparse.REMAINDER)
    a = ap.parse_args(argv)
    if a.cmd == "selftest":
        from .selftest import run
        return run(a.out)
    if a.cmd == "twin":
        from .twin import main as twin_main
        return twin_main(a.rest)
    doc = compare_paths(a.ref, a.cand, a.tol, a.only, a.case, a.label, mode=a.mode, roi=a.roi)
    with open(a.out, "w") as f:
        json.dump(finite_json(doc), f, indent=1, allow_nan=False)
        f.write("\n")
    w = doc["worst"].get("max_rel_energetic", {})
    print(f"[swgcmp] {doc['verdict']} fields={doc['fields_compared']} identical={doc['fields_identical']} failed={doc['fields_failed']} "
          f"missing={len(doc['missing_in_candidate'])} extra={len(doc['extra_in_candidate'])} nonfinite={doc['nonfinite']} "
          f"worst_rel={w.get('value')} at {w.get('field')} {w.get('loc')}")
    for r in doc["fail_reasons"][:8]:
        print("   ", r)
    return 0 if doc["verdict"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
