"""Attest strict capsules and prove SWAN's hotstart boundary overwrite."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'tests/adjoint/stage_b'))
import fixtures as fx  # noqa: E402
from hotfile import _Recs  # noqa: E402

D = fx.LANE = Path(os.environ.get("SWG_ADJ_DATA", Path(os.environ["SWG_DATA"]) / "diff-v3-polish"))
fx.HOST = Path(sys.argv[1]).resolve()


def change_hot(path, cell):
    hot = fx.read_hotfile(path)
    blob = bytearray(path.read_bytes())
    recs = _Recs(path)
    offsets = []
    while not recs.done():
        start = recs.o + 4
        if recs.next().size == hot["mdc"] * hot["msc"] * 4:
            offsets.append(start)
    assert len(offsets) == hot["ac2"].shape[-1]
    row = np.frombuffer(blob, "<f4", hot["mdc"]*hot["msc"], offsets[cell])
    assert np.array_equal(row, hot["ac2"][:, :, cell].ravel(order="F")) and row.max() > 0
    row *= np.float32(1.25)
    return blob


def overwrite():
    # ix outer, iy inner. SIDE W is prescribed. The centre is a live control.
    results = {}
    for key, cell in (("base", None), ("prescribed", 3), ("interior", 31)):
        files = fx.compact("warm")
        if cell is not None:
            files["seed.hot"] = change_hot(D / "surf.hot", cell)
        with tempfile.TemporaryDirectory(dir=D) as tmp:
            for name, data in files.items():
                (Path(tmp)/name).write_bytes(data)
            subprocess.run([fx.REF], cwd=tmp, timeout=60, stdout=subprocess.DEVNULL, check=True)
            assert (Path(tmp)/"norm_end").exists()
            a = fx.read_hotfile(Path(tmp)/"swg_final.hot")["ac2"].view("u4")
            if cell is None:
                baseline = a
            results[key] = int((a != baseline).sum())
    assert results["prescribed"] == 0 < results["interior"], results
    return results


def fetch():
    # A finite wind fetch on a gently shoaling shelf. Keep the positive
    # incident spectrum. No triads or quadruplets on this generation test.
    files = fx.compact("westh")
    files["INPUT"] = (files["INPUT"]
                      .replace(b"640. 480.", b"6400. 4800.")
                      .replace(b"80. 80.", b"800. 800.")
                      .replace(b"1.4 9.", b"0.3 6.")
                      .replace(b"TRIAD DCTA\n", b"")
                      .replace(b"STAT 4", b"STAT 2"))
    files["dep"] = (" ".join(str(18.-.5*x) for x in range(9))+"\n").encode()*7
    original = fx.inputs
    fx.inputs = lambda name: files
    try:
        return fx.generate("fetch")
    finally:
        fx.inputs = original


def convention():
    # swanpre1.ftn:2173-2191. A 15 degree grid and a 101 degree north
    # retain 12 degrees relative incidence with nautical coming-from 254.
    files = fx.compact("surf")
    files["INPUT"] = (files["INPUT"]
                      .replace(b"SET MAXERR 3", b"SET NOR 101. MAXERR 3 RHO 1030. INRHOG 1 NAUT")
                      .replace(b"0. 0. 0. ", b"0. 0. 15. ")
                      .replace(b"9. 12. 22.", b"9. 254. 22."))
    original = fx.inputs
    fx.inputs = lambda name: files
    fx.LANE = D/"convention"
    (fx.LANE/"logs").mkdir(exist_ok=True, parents=True)
    try:
        # Keep the stage_b surf binary block reader, including Ssurf.
        return fx.generate("surf")
    finally:
        fx.LANE, fx.inputs = D, original


def varwi(base):
    # Spatially varying wind field (VARWI=1, INPGRID WIND) on compact plane beach.
    files = fx.compact(base)
    nx, ny = 9, 7
    ux = "".join(" ".join(f"{7.5 + 0.35*x + 0.15*y:.3f}" for x in range(nx)) + "\n" for y in range(ny))
    uy = "".join(" ".join(f"{2.5 + 0.20*x - 0.10*y:.3f}" for x in range(nx)) + "\n" for y in range(ny))
    files["wnd"] = (ux + uy).encode()
    files["INPUT"] = files["INPUT"].replace(
        b"WIND 9. 23.",
        b"INPGRID WIND 0. 0. 0. 8 6 80. 80.\nREADINP WIND 1. 'wnd' 3 0 FREE",
    )
    original = fx.inputs
    fx.inputs = lambda name: files
    try:
        return fx.generate("varwi_" + base)
    finally:
        fx.inputs = original


def lta_off():
    # Negative control for Target 3 LTA: identical to compact('lta') with TRIAD LTA removed.
    files = fx.compact("lta")
    assert b"TRIAD LTA\n" in files["INPUT"]
    files["INPUT"] = files["INPUT"].replace(b"TRIAD LTA\n", b"")
    original = fx.inputs
    fx.inputs = lambda name: files
    try:
        return fx.generate("lta_off")
    finally:
        fx.inputs = original


def compactK(base, k):
    # Compact matched-K DIA-active decks for Target 1A stability-thresholded shift verification.
    files = fx.compact(base)
    inp = files["INPUT"].replace(b"1.4 9.", b"1.3 9.").replace(b"STAT 4", f"STAT {k}".encode())
    if base == "westh":
        inp = inp.replace(b"OFF QUAD\n", b"")
    files["INPUT"] = inp
    original = fx.inputs
    fx.inputs = lambda name: files
    try:
        return fx.generate(f"{base}{k}")
    finally:
        fx.inputs = original


if __name__ == "__main__":
    (D/"logs").mkdir(exist_ok=True, parents=True)
    (D/"receipts").mkdir(exist_ok=True, parents=True)
    proof = {"convention/surf": convention(), "fetch": fetch(),
             "varwi_westh": varwi("westh"), "varwi_komen": varwi("komen"),
             "lta_off": lta_off(),
             "komen10": compactK("komen", 10), "komen25": compactK("komen", 25),
             "westh15": compactK("westh", 15), "westh25": compactK("westh", 25)}
    for deck in sys.argv[2:] or ("surf", "warm", "westh", "komen", "lta", "wind", "madsen", "collins", "haringvliet01", "m1b_surf", "m1b_roi_surfspot_a"):
        proof[deck] = fx.generate(deck)
        print(deck, proof[deck]["K"], proof[deck]["hot"][0], flush=True)
    # Active-branch assertions for Target 3 fixtures (A5).
    if "lta" in proof and "lta_off" in proof:
        assert proof["lta"]["counters"]["triad_active"] > 0, proof["lta"]["counters"]
        if isinstance(proof["lta_off"]["counters"], dict):
            assert proof["lta_off"]["counters"].get("triad_active", 0) == 0, proof["lta_off"]["counters"]
        assert proof["lta"]["reference"] != proof["lta_off"]["reference"], "TRIAD LTA had no effect on oracle"
    assert proof["varwi_westh"]["counters"]["wind_tasks"] > 0 and proof["varwi_westh"]["counters"]["wcap_active"] > 0
    assert proof["varwi_komen"]["counters"]["swind3"] > 0 and proof["varwi_komen"]["counters"]["snl2_tasks"] > 0
    # Change independent physical inputs in the actual serial text/hotfile
    # and keep the original capsule as the driver template.
    original = fx.inputs
    for deck in ("warm", "westh"):
        files = fx.compact(deck)
        if deck == "warm":
            files["dep"] = files["dep"].replace(b"1.92", b"2.07")
            files["seed.hot"] = change_hot(D/"surf.hot", 31)
            files["INPUT"] = (files["INPUT"].replace(b"SET MAXERR", b"SET LEVEL 0.125 MAXERR")
                              .replace(b"1.4 9.", b"1.55 9.").replace(b"1.0 0.73", b"1.1 0.76")
                              .replace(b"0.038", b"0.044"))
        else:
            files["INPUT"] = files["INPUT"].replace(b"WIND 9. 23.", b"WIND 8. 35.")
        fx.inputs = lambda name: files
        fx.LANE = D/"off"
        (fx.LANE/"logs").mkdir(exist_ok=True, parents=True)
        proof["off/"+deck] = fx.generate(deck)
        fx.LANE = D
    fx.inputs = original
    proof["overwrite"] = overwrite()
    print(proof["overwrite"])
    (D/"receipts/fixtures.json").write_text(json.dumps(proof, indent=2)+"\n")
