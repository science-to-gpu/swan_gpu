#!/usr/bin/env python3
"""Writes the four oracle-first VARFR bottom-friction decks of lane m3-varcf-b1 (tests/cases/m3_ibot*_varfr).

canAIry_waves ABI (f) "sand vs volcanic reef": spatially variable bottom friction (VARFR = .TRUE.: INPGRID FRICTION +
READINP FRICTION, SWAN 41.51 swanpre1.ftn:4351-4357, swanmain.ftn:5214-5219 COMPDA(:,JFRC2)) with the Collins
(FRICTION COLLINS, IBOT=2) and Madsen (FRICTION MADSEN, IBOT=3) formulations of SBOT (swancom2.ftn:334-386), on a
Cartesian and a spherical (COORD SPHERICAL CCM, KSPHER=1) grid.  Every input is synthetic and analytic (fixed formulas,
'%.3f'/'%.4f' text), generated here deterministically and committed next to the deck; nothing is read from outside the
checkout.  Sources other than SBOT are off (OFF QUAD/WCAP/BREA, no wind) so that the friction is the only dissipation.

  propagation Cartesian decks: SORDUP (SWAN's stationary default); spherical decks: PROP BSBT (as the Canairy
              spherical fixtures; spherical x SORDUP stays a separately refused M1-POS arm)
  bathymetry  plane beach (offshore depth D0 at the west boundary -> shoreline at 93 % of the x extent, dry strip east
              of it) + a shallow volcanic reef platform (Gaussian bump, crest ~5 m below MSL) + an offshore lava tongue
  friction    sand everywhere (Collins cfw 0.015 / Madsen kn 0.005 m); volcanic reef platform and lava tongue rough
              (cfw 0.06 / kn 0.10 m); the lava tongue reaches the deep western part where ABRBOT/AKN <= 1.57 (Madsen
              FW = 0.3 arm) while the platform and sand have ABRBOT/AKN > 1.57 (50-step Newton-Raphson arm); the Madsen
              decks carry a 3 x 3 node patch of kn = 0 on wet sand (SBOT: IF (.NOT. AKN.NE.0.) AKN = 0.001)

The friction grid coincides with the computational grid (bilinear SVALQI at the nodes returns the node value).

Usage:  mkdecks.py                     write the four case directories (deck, .bot, .frc, case.json skeleton)
        mkdecks.py --control <dir>     write the constant-friction control decks <dir>/<case>_ctl/INPUT (+ .bot):
                                       identical decks without INPGRID/READINP FRICTION (VARFR = .FALSE., scalar PBOT)
Measured manifest fields (grid, effective_options, iterations, reference) are adopted from a serial oracle run:
    scripts/run_case.sh <case> serial <rundir> && oracle/tools/caseman.py adopt <case> <rundir>
"""
import hashlib, json, math, os, shutil, sys

HERE = os.path.dirname(os.path.abspath(__file__))
CASES = os.path.abspath(os.path.join(HERE, ".."))
ROOT = os.path.abspath(os.path.join(CASES, "..", ".."))
HOT = "swg_final.hot"
SPEC = "CIRCLE 36 0.05 1.0 31"          # 36 directions, 32 frequencies 0.05 .. 1.0 Hz
NX, NY = 30, 20                         # 31 x 21 nodes
SAND = {"COLL": 0.015, "MAD": 0.005}    # Collins cfw [-] / Madsen kn [m]
REEF = {"COLL": 0.060, "MAD": 0.100}


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def field(f, fmt):
    """(NX+1) x (NY+1) node values, IDLA=3 layout: rows from south (j=0) to north, one row per line."""
    return "".join(" ".join(fmt % f(i, j) for i in range(NX + 1)) + "\n" for j in range(NY + 1))


def reef_bump(i, j):     # volcanic reef platform: Gaussian, centre node (17, 10), e-folding 4 x 3 nodes
    return math.exp(-(((i - 17.0) / 4.0) ** 2 + ((j - 10.0) / 3.0) ** 2))


def lava_tongue(i, j):   # offshore lava tongue: nodes 0..12 west of the platform, rows 14..17
    return i <= 12 and 14 <= j <= 17


def depth(d0):
    def f(i, j):
        x = i / 28.0                     # shoreline at node 28 (93 % of the 30-cell extent)
        d = d0 * (1.0 - x) - (0.30 * d0) * reef_bump(i, j) * (1.0 if x < 0.9 else 0.0)
        if lava_tongue(i, j):
            d -= 0.10 * d0 * (1.0 - x)       # tongue: 10 % shallower than the surrounding sand
        return d
    return f


def friction(kind):
    def f(i, j):
        if kind == "MAD" and 8 <= i <= 10 and 4 <= j <= 6:
            return 0.0                   # kn = 0 patch -> SBOT AKN = 0.001
        if reef_bump(i, j) > 0.25 or lava_tongue(i, j):
            return REEF[kind]
        return SAND[kind]
    return f


DECKS = {
    "m3_ibot2_collins_varfr": dict(kind="COLL", sph=False, title=(
        "VARFR Collins (IBOT=2): plane beach + volcanic reef platform + offshore lava tongue, sand cfw 0.015 vs reef "
        "cfw 0.06 read with INPGRID/READINP FRICTION; Cartesian; SBOT the only source term; DISBOT/UBOT/FRC outputs")),
    "m3_ibot3_madsen_varfr": dict(kind="MAD", sph=False, title=(
        "VARFR Madsen (IBOT=3): plane beach + volcanic reef platform + offshore lava tongue, sand kn 0.005 m vs reef "
        "kn 0.10 m + a kn = 0 patch (AKN = 0.001 arm); Newton (ABRBOT/AKN > 1.57) and FW = 0.3 arms; Cartesian")),
    "m3_ibot2_sph_varfr": dict(kind="COLL", sph=True, title=(
        "VARFR Collins (IBOT=2) on a spherical grid (COORD SPHERICAL CCM, KSPHER=1, DSPHER): sand cfw 0.015 vs "
        "volcanic reef cfw 0.06; SBOT the only source term; DISBOT/UBOT/FRC outputs")),
    "m3_ibot3_sph_varfr": dict(kind="MAD", sph=True, title=(
        "VARFR Madsen (IBOT=3) on a spherical grid (COORD SPHERICAL CCM, KSPHER=1, DSPHER): sand kn 0.005 m vs "
        "volcanic reef kn 0.10 m + kn = 0 patch; Newton and FW = 0.3 arms")),
}


def deck_text(case, d, control=False):
    sph = d["sph"]
    if sph:      # 0.01 deg cells at 28 N (~0.98 x 1.11 km): 30 x 20 cells, offshore depth 40 m
        grid = "CGRID 0. 28. 0. 0.3 0.2 %d %d %s" % (NX, NY, SPEC)
        inp = "0. 28. 0. %d %d 0.01 0.01" % (NX, NY)
        bnd = "BOUNDSPEC SIDE W CCW CONSTANT PAR 1.5 10.0 10. 25."
        pts = "POINTS 'P' 0.05 28.10 0.12 28.155 0.17 28.10 0.09 28.05 0.25 28.10 0.27 28.12"
    else:        # 100 m cells: 30 x 20 cells, offshore depth 30 m
        grid = "CGRID 0. 0. 0. 3000. 2000. %d %d %s" % (NX, NY, SPEC)
        inp = "0. 0. 0. %d %d 100. 100." % (NX, NY)
        bnd = "BOUNDSPEC SIDE W CCW CONSTANT PAR 1.2 9.0 10. 25."
        pts = "POINTS 'P' 500 1000 1200 1550 1700 1000 900 500 2500 1000 2700 1200"
    fric = "FRICTION COLLINS 0.015" if d["kind"] == "COLL" else "FRICTION MADSEN 0.005"
    lines = ["PROJ '%s' 'M3'" % case[3:13],
             "$ lane m3-varcf-b1 synthetic deck %s%s (tests/cases/m3_ibot2_collins_varfr/mkdecks.py)" %
             (case, " CONSTANT-FRICTION CONTROL" if control else ""), "$"]
    if sph:
        lines.append("COORDINATES SPHERICAL CCM")
    lines += [grid,
              "INPGRID BOTTOM " + inp,
              "READINP BOTTOM 1. '%s.bot' 3 0 FREE" % case]
    if not control:
        lines += ["INPGRID FRICTION " + inp,
                  "READINP FRICTION 1. '%s.frc' 3 0 FREE" % case]
    lines += ["BOUND SHAPESPEC JONSWAP 3.3 PEAK DSPR DEGREES", bnd,
              "OFF QUAD", "OFF WCAP", "OFF BREA", fric]
    if sph:      # spherical fixtures run BSBT (Canairy parent/nest); spherical x SORDUP is a separately refused arm
        lines.append("PROP BSBT")
    lines += [
              "NUM STOPC 0.005 0.01 0.005 99.5 STAT 10",
              pts]
    q = "XP YP DEP HS TM01 RTP DIR DSPR UBOT DISBOT" + ("" if control else " FRC")
    lines += ["BLOCK 'COMPGRID' NOHEAD '%s.mat' LAYOUT 3 %s" % (case, q),
              "TABLE 'P' HEAD '%s.tab' XP YP DEP HS TM01 RTP DIR DSPR UBOT DISBOT" % case,
              "SPEC 'P' SPEC2D '%s.spc'" % case,
              "COMPUTE",
              "HOTFILE '%s' UNFORMATTED" % HOT,
              "STOP"]
    return "\n".join(lines) + "\n"


def write_case(case, d):
    cdir = os.path.join(CASES, case)
    os.makedirs(cdir, exist_ok=True)
    d0 = 40.0 if d["sph"] else 30.0
    with open(os.path.join(cdir, case + ".bot"), "w") as f:
        f.write(field(depth(d0), "%.3f"))
    with open(os.path.join(cdir, case + ".frc"), "w") as f:
        f.write(field(friction(d["kind"]), "%.4f"))
    with open(os.path.join(cdir, "INPUT.swn"), "w") as f:
        f.write(deck_text(case, d))
    rel = lambda n: os.path.relpath(os.path.join(cdir, n), ROOT)
    mpath = os.path.join(cdir, "case.json")
    old = json.load(open(mpath)) if os.path.exists(mpath) else {}
    m = {
        "case": case, "title": d["title"], "kind": "structured",
        "source": "lane m3-varcf-b1 synthetic deck (tests/cases/m3_ibot2_collins_varfr/mkdecks.py): analytic "
                  "bathymetry/friction, no external data",
        "deck": "INPUT.swn", "deck_sha256": sha(os.path.join(cdir, "INPUT.swn")),
        "deck_origin": {"path": os.path.relpath(os.path.abspath(__file__), ROOT), "sha256": sha(os.path.abspath(__file__)),
                        "changes": ["generated; HOTFILE '%s' UNFORMATTED after COMPUTE (bit-preserving output)" % HOT]},
        "inputs": [{"name": n, "src": rel(n), "sha256": sha(os.path.join(cdir, n))} for n in (case + ".bot", case + ".frc")],
        "bit_preserving_outputs": [HOT, case + ".mat"],
        "volatile_outputs": ["PRINT", "swaninit", "norm_end", "Errfile"],
        "timeout_s": 300,
        "m3": {"branches_targeted": (
            ["VARFR FRCOEF = COMPDA(:,JFRC2) (swancom2.ftn:342-346)", "SBOT IBOT=2 CFBOT = CFW*UBOT/GRAV (swancom2.ftn:347)",
             "SBOT kd<10 / kd>=10 rows", "ETOT = 0 / dry points"] if d["kind"] == "COLL" else
            ["VARFR FRCOEF = COMPDA(:,JFRC2) (swancom2.ftn:353-357)", "AKN = 0 -> 0.001 (swancom2.ftn:358)",
             "ABRBOT/AKN > 1.57 Newton-Raphson FW (swancom2.ftn:363-380)", "ABRBOT/AKN <= 1.57 FW = 0.3 (swancom2.ftn:382)",
             "SBOT kd<10 / kd>=10 rows", "ETOT = 0 / dry points"]) + (["KSPHER=1 spherical (DSPHER)"] if d["sph"] else []),
            "control_deck": "mkdecks.py --control (constant PBOT friction, VARFR = .FALSE.)"},
    }
    for k in ("grid", "effective_options", "flags", "iteration_option_switch", "iterations", "accuracy_log_last", "reference"):
        if k in old:
            m[k] = old[k]
    with open(mpath, "w") as f:
        json.dump(m, f, indent=1)
        f.write("\n")
    print("wrote", os.path.relpath(cdir, ROOT))


def write_control(outdir, case, d):
    cdir = os.path.join(outdir, case + "_ctl")
    os.makedirs(cdir, exist_ok=False)
    with open(os.path.join(cdir, "INPUT"), "w") as f:
        f.write(deck_text(case, d, control=True))
    shutil.copyfile(os.path.join(CASES, case, case + ".bot"), os.path.join(cdir, case + ".bot"))
    print("wrote", cdir)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--control":
        for c, d in DECKS.items():
            write_control(sys.argv[2], c, d)
    elif len(sys.argv) == 1:
        for c, d in DECKS.items():
            write_case(c, d)
    else:
        sys.exit(__doc__)
