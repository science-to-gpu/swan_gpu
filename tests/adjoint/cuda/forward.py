"""Run pristine decks in the two separately built native CUDA hosts."""
import os
from pathlib import Path
import subprocess as sp
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "stage_b"))
import fixtures as fx
from swg_evidence import loads_jsonl_strict, load_strict, dumps_strict

root = Path(os.environ["SWG_DATA"]) / "diff-s2-cuda"
fx.LANE = root
receipts = root / "receipts"
if os.getenv("SWG_GPU_LOCK_HELD") != "1":
    raise ValueError("use gpu_run")
for phase, build in (("before", root/"base"), ("after", root/"build/after")):
    proof = load_strict(receipts/(phase+".json"))
    host = build/"val/host/swangpu"
    if fx.sha(host) != proof["swangpu_val"]:
        raise ValueError("unbound host")
    result = {}
    for deck in fx.REAL[:3]:
        ref = load_strict(receipts/(deck+".oracle.json"))
        with tempfile.TemporaryDirectory(dir=root) as work:
            for name, data in fx.inputs(deck).items():
                (Path(work)/name).write_bytes(data)
            record = Path(work)/"dispatch.jsonl"
            env = dict(os.environ, SWG_BACKEND="cuda", SWG_FALLBACK="none", SWG_RUN_RECORD=str(record))
            with (root/"logs"/(deck+"."+phase+".native")).open("wb") as out:
                sp.run([host], cwd=work, env=env, stdout=out, stderr=sp.STDOUT, check=True, timeout=300)
            header, dispatch = loads_jsonl_strict(record.read_text())
            digest = fx.sha(Path(work)/"swg_final.hot")
            if header["libswg"] != proof["commit"][:12] or header["fp_profile"] != "strict" or (
                    dispatch["backend"] != "cuda" or dispatch["fallback"] != "none" or
                    dispatch["advance_status"] or ref["oracle"] != fx.PIN or ref["hot"][0] != digest):
                raise ValueError((deck, header, dispatch["backend"], digest))
            result[deck] = digest
            print(phase, deck, digest, flush=True)
    (receipts/(phase+".native.json")).write_text(dumps_strict(dict(commit=proof["commit"], hot=result)))
