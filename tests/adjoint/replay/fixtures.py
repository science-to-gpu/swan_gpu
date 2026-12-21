"""Attest the three real S0 cold starts against the pinned serial solver."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tests/lib"))
from swg_evidence import load_strict

DECKS = ("m1b_surf", "m1b_roi_surfspot_a", "haringvliet01")
LANE = Path(os.environ["SWG_DATA"]) / "diff-s0-derisk"
REF = Path(os.environ["SWG_ROOT_MAIN"]) / "oracle/build/serial/swan.exe"
HOST = LANE / "build/strict/host/swangpu"


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def fixture(name):
    case = ROOT / "tests/cases" / name
    meta = load_strict(case / "case.json")
    inputs = [("INPUT", case / meta["deck"], meta["deck_sha256"])]
    inputs += [(i["name"], ROOT / i["src"], i["sha256"]) for i in meta["inputs"]]
    capsule = LANE / (name + ".0001.swgc")
    capsule.unlink(missing_ok=True)
    outputs = []
    for exe in (REF, HOST):
        with tempfile.TemporaryDirectory(dir=LANE) as work:
            for dest, path, pin in inputs:
                if sha(path) != pin:
                    raise ValueError(f"{path} drift")
                shutil.copyfile(path, Path(work) / dest)
            env = dict(os.environ, SWG_BACKEND="cpu", SWG_FALLBACK="none",
                       SWG_CAPSULE=str(LANE / name), SWG_CAPSULE_MAX="1")
            with (LANE / "logs" / (name + "." + exe.name)).open("wb") as out:
                subprocess.run([exe], cwd=work, timeout=300, env=env, check=True,
                               stdout=out, stderr=subprocess.STDOUT)
            hot = Path(work) / "swg_final.hot"
            if hot.stat().st_size < 4096:
                raise ValueError("empty hotfile")
            outputs.append(sha(hot))
    if outputs[0] != outputs[1]:
        raise ValueError(f"{name} unformatted state differs {outputs}")
    return dict(deck=name, inputs={k: h for k, _, h in inputs}, hot=outputs, capsule=sha(capsule))


if __name__ == "__main__":
    pin = dict(line.split(": ", 1) for line in (ROOT / "cmake/oracle_pin.txt").read_text().splitlines()
               if line and not line.startswith("#"))
    if sha(REF) != pin["exe_sha256"]:
        raise ValueError("serial oracle mismatch")
    for deck in sys.argv[1:] or DECKS:
        record = LANE / "receipts" / (deck + ".oracle.json")
        record.unlink(missing_ok=True)
        result = dict(oracle=sha(REF), host=sha(HOST), **fixture(deck))
        record.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        print(result, flush=True)
