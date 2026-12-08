#!/usr/bin/env python3
"""Fill deck/input/generator sha256 fields of the six m4 case.json manifests (run after mkdecks.py)."""
import hashlib, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "tests", "lib"))
from mkdecks import CASES  # noqa: E402
import swg_evidence  # noqa: E402


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


for c in CASES:
    d = os.path.join(ROOT, "tests", "cases", c)
    p = os.path.join(d, "case.json")
    m = swg_evidence.load_strict(p)
    m["deck_sha256"] = sha(os.path.join(d, "INPUT.swn"))
    m["deck_origin"]["sha256"] = sha(os.path.join(HERE, "mkdecks.py"))
    for e in m["inputs"]:
        e["sha256"] = sha(os.path.join(ROOT, e["src"]))
    with open(p, "w") as f:
        json.dump(m, f, indent=1)
        f.write("\n")
    print(c, m["deck_sha256"][:12])
