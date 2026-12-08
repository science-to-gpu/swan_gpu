#!/usr/bin/env python3
"""Writes the transport-only decks of lane m1a-transport (tests/cases/m1a_*) and their manifests.

Decks are derived from the official SWAN test decks (pinned tarballs) by the edits listed in
`deck_origin.changes`; nothing else differs. Measured manifest fields (grid, effective_options,
iterations, reference) are adopted afterwards from a serial oracle run:
    SWG_RUN_ROOT=$SWG_DATA/m1a-transport/runs scripts/run_case.sh <case> serial
    oracle/tools/caseman.py adopt <case> <rundir>
"""
import hashlib, json, os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
HOT = "swg_final.hot"
HAR = "external/testcases/haringvliet/haringvliet"
REF = "external/testcases/refrac/refrac"


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def edit(text, drops, repl, before_compute):
    """drops: exact lines removed; repl: {exact line: replacement lines}; before_compute: lines
    inserted before the COMPUTE line. Every edit must hit exactly once."""
    out, hit = [], {k: 0 for k in list(drops) + list(repl) + ["COMPUTE"]}
    for line in text.splitlines():
        key = line.rstrip()
        if key in drops:
            hit[key] += 1
            continue
        if key in repl:
            hit[key] += 1
            out.extend(repl[key])
            continue
        if key == "COMPUTE":
            hit[key] += 1
            out.extend(before_compute)
            out.append(line)
            out.append(f"HOTFILE '{HOT}' UNFORMATTED")
            continue
        out.append(line)
    bad = {k: v for k, v in hit.items() if v != 1}
    assert not bad, bad
    return "\n".join(out) + "\n"


HAR_DROPS = ["WIND 12. 8.8", "GEN3 DRAG WU", "BREAKING", "FRICTION", "TRIADS"]
OFF = ["OFF QUAD", "OFF BREA", "OFF WCAP"]
HAR_IN = ["f31hari.bot", "f31hari.loc", "f31har01.bnd"]

# water level fields of m1a_wlev_guard: 2 x 2 grid points, two times (start, +10 min): the level rises
WLEV = """0.0 0.0
0.0 0.0
0.6 0.6
0.6 0.6
"""

TPAR = """TPAR
20000101.000000 1.0  8.0 270.  30.
20000101.001000 1.6  9.0 285.  25.
20000101.002000 0.8  7.0 255.  35.
"""

CASES = {
    "m1a_refrac": dict(
        title="transport only: refraction on a plane beach, sector grid, SORDUP, no dry points",
        origin=f"{REF}/a11refr.swn", drops=[], repl={}, add=[],
        changes=[], inputs=[(f, f"{REF}/{f}") for f in ("a11refr.bot", "a11refr.loc")], timeout=300),
    "m1a_harin_sordup": dict(
        title="transport only: Haringvliet geometry (dry points, W boundary, full circle), SORDUP, refraction on, sources off",
        origin=f"{HAR}/f31har01.swn", drops=HAR_DROPS, repl={}, add=OFF,
        changes=["removed: WIND, GEN3 DRAG WU, BREAKING, FRICTION, TRIADS", "added before COMPUTE: OFF QUAD, OFF BREA, OFF WCAP"],
        inputs=[(f, f"{HAR}/{f}") for f in HAR_IN], timeout=600),
    "m1a_harin_bsbt": dict(
        title="transport only: Haringvliet geometry, BSBT, refraction on, sources off",
        origin=f"{HAR}/f31har01.swn", drops=HAR_DROPS, repl={}, add=OFF + ["PROP BSBT"],
        changes=["removed: WIND, GEN3 DRAG WU, BREAKING, FRICTION, TRIADS",
                 "added before COMPUTE: OFF QUAD, OFF BREA, OFF WCAP, PROP BSBT"],
        inputs=[(f, f"{HAR}/{f}") for f in HAR_IN], timeout=600),
    "m1a_harin_rot": dict(
        title="transport only: Haringvliet bottom, computational grid rotated by 25 degrees (all four geometric "
              "coefficients RDX/RDY nonzero), SORDUP, refraction on, sources off",
        origin=f"{HAR}/f31har01.swn", drops=HAR_DROPS,
        repl={"CGRID 6960.2 0. 0. 14789.8 22000. 98 88 CIRCLE 36 0.0521 1. 31":
              ["CGRID 9000. 2000. 25. 10000. 14000. 66 56 CIRCLE 36 0.0521 1. 31"]},
        add=OFF,
        changes=["removed: WIND, GEN3 DRAG WU, BREAKING, FRICTION, TRIADS",
                 "CGRID -> 9000. 2000. 25. 10000. 14000. 66 56 (rotated, inside the bottom grid)",
                 "added before COMPUTE: OFF QUAD, OFF BREA, OFF WCAP"],
        inputs=[(f, f"{HAR}/{f}") for f in HAR_IN], timeout=600),
    "m1a_nonstat2": dict(
        title="transport only, nonstationary: Haringvliet geometry, BSBT, two time steps of 10 min with a "
              "time-varying TPAR boundary, 4 iterations per step allowed (AC1 in use), zero initial state",
        origin=f"{HAR}/f31har01.swn", drops=HAR_DROPS,
        repl={"BOU SIDE W CCW CON FILE 'f31har01.bnd' 1":
              ["BOU SHAPE JONSWAP 3.3 PEAK DSPR DEGREES", "BOU SIDE W CCW CON FILE 'm1a_nonstat2.tpar' 1"],
              "COMPUTE": None},
        add=OFF + ["PROP BSBT", "NUM STOPC NONSTAT 4", "INITIAL ZERO",
                   "TABLE 'BUOYS' HEAD 'm1a_steps.tab' TIME HS TM01 DIR OUTPUT 20000101.001000 10 MIN"],
        changes=["removed: WIND, GEN3 DRAG WU, BREAKING, FRICTION, TRIADS",
                 "added after SET LEVEL: MODE NONSTATIONARY TWODIMENSIONAL",
                 "boundary: BOU SHAPE JONSWAP 3.3 PEAK DSPR DEGREES + TPAR file m1a_nonstat2.tpar (three times, values change)",
                 "added before COMPUTE: OFF QUAD, OFF BREA, OFF WCAP, PROP BSBT, NUM STOPC NONSTAT 4, INITIAL ZERO, "
                 "TABLE 'BUOYS' ... 'm1a_steps.tab' with OUTPUT every 10 MIN (output after each step)",
                 "COMPUTE -> COMPUTE NONSTAT 20000101.000000 10 MIN 20000101.002000"],
        inputs=[(f, f"{HAR}/{f}") for f in ("f31hari.bot", "f31hari.loc")] +
               [("m1a_nonstat2.tpar", "tests/cases/m1a_nonstat2/m1a_nonstat2.tpar")], timeout=600),
    # NOT an admitted configuration (time-dependent depth, DYNDEP): the gate must refuse it. It exists
    # for one purpose: DEP1 /= DEP2, so that the depth guard of SPROSD (swancom5.ftn:1216-1228, on DEP1)
    # is distinguishable from a guard on DEP2. V0 uses its selection and SPROSD phases only.
    "m1a_wlev_guard": dict(
        title="guard fixture, NOT admitted on the device: m1a_nonstat2 with one time step and a water level that "
              "rises by 0.6 m during the step (DYNDEP, DEP1 /= DEP2; points flood) - pins the DEP1 depth guard of SPROSD",
        origin=f"{HAR}/f31har01.swn", drops=HAR_DROPS,
        repl={"BOU SIDE W CCW CON FILE 'f31har01.bnd' 1":
              ["BOU SHAPE JONSWAP 3.3 PEAK DSPR DEGREES", "BOU SIDE W CCW CON FILE 'm1a_nonstat2.tpar' 1"],
              "READINP BOTTOM 1. 'f31hari.bot' 3 0 FREE":
              ["READINP BOTTOM 1. 'f31hari.bot' 3 0 FREE",
               "INPGRID WLEV 0. 0. 0. 1 1 22000. 30000. NONSTAT 20000101.000000 10 MIN 20000101.001000",
               "READINP WLEV 1. 'm1a_wlev.dat' 1 0 FREE"],
              "COMPUTE": "20000101.001000"},
        add=OFF + ["PROP BSBT", "NUM STOPC NONSTAT 4", "INITIAL ZERO"],
        changes=["removed: WIND, GEN3 DRAG WU, BREAKING, FRICTION, TRIADS",
                 "added after SET LEVEL: MODE NONSTATIONARY TWODIMENSIONAL",
                 "boundary: BOU SHAPE JONSWAP 3.3 PEAK DSPR DEGREES + TPAR file m1a_nonstat2.tpar",
                 "added after READINP BOTTOM: INPGRID WLEV 0. 0. 0. 1 1 22000. 30000. NONSTAT ... + READINP WLEV 1. 'm1a_wlev.dat' "
                 "(uniform level 0.0 m at the start, 0.6 m after 10 min)",
                 "added before COMPUTE: OFF QUAD, OFF BREA, OFF WCAP, PROP BSBT, NUM STOPC NONSTAT 4, INITIAL ZERO",
                 "COMPUTE -> COMPUTE NONSTAT 20000101.000000 10 MIN 20000101.001000 (one step)"],
        inputs=[(f, f"{HAR}/{f}") for f in ("f31hari.bot", "f31hari.loc")] +
               [("m1a_nonstat2.tpar", "tests/cases/m1a_nonstat2/m1a_nonstat2.tpar"),
                ("m1a_wlev.dat", "tests/cases/m1a_wlev_guard/m1a_wlev.dat")], timeout=600),
}


def main():
    for case, c in CASES.items():
        d = os.path.join(ROOT, "tests", "cases", case)
        os.makedirs(d, exist_ok=True)
        orig = open(os.path.join(ROOT, c["origin"]), errors="replace").read()
        repl = dict(c["repl"])
        nonstat = "COMPUTE" in repl
        tend = repl.pop("COMPUTE", None) or "20000101.002000"
        text = edit(orig, c["drops"], repl, c["add"])
        if nonstat:
            assert text.count("\nCOMPUTE\n") == 1 and text.count("\nSET LEVEL 0.30\n") == 1
            text = text.replace("\nCOMPUTE\n", f"\nCOMPUTE NONSTAT 20000101.000000 10 MIN {tend}\n")
            text = text.replace("\nSET LEVEL 0.30\n", "\nSET LEVEL 0.30\nMODE NONSTATIONARY TWODIMENSIONAL\n")
            if case == "m1a_nonstat2":
                with open(os.path.join(d, "m1a_nonstat2.tpar"), "w") as f:
                    f.write(TPAR)
            if case == "m1a_wlev_guard":
                with open(os.path.join(d, "m1a_wlev.dat"), "w") as f:
                    f.write(WLEV)
        with open(os.path.join(d, "INPUT.swn"), "w") as f:
            f.write(text)
        mpath = os.path.join(d, "case.json")
        old = json.load(open(mpath)) if os.path.exists(mpath) else {}
        m = {
            "case": case, "title": c["title"], "kind": "structured",
            "source": "lane m1a-transport deck derived from an official SWAN test case (tests/m1a/mkcases.py)",
            "deck": "INPUT.swn", "deck_sha256": sha(os.path.join(d, "INPUT.swn")),
            "deck_origin": {"path": c["origin"], "sha256": sha(os.path.join(ROOT, c["origin"])),
                            "changes": c["changes"] + [f"appended: HOTFILE '{HOT}' UNFORMATTED (bit-preserving output, no effect on the solve)"]},
            "inputs": [{"name": n, "src": s, "sha256": sha(os.path.join(ROOT, s))} for n, s in c["inputs"]],
            "bit_preserving_outputs": [HOT],
            "volatile_outputs": ["PRINT", "swaninit", "norm_end", "Errfile"],
            "timeout_s": c["timeout"],
        }
        for k in ("grid", "effective_options", "flags", "iteration_option_switch", "iterations",
                  "accuracy_log_last", "reference", "notes", "savepoints"):
            if k in old:
                m[k] = old[k]
        with open(mpath, "w") as f:
            json.dump(m, f, indent=1)
            f.write("\n")
    print("m1a manifests written:", ", ".join(CASES))


if __name__ == "__main__":
    main()
