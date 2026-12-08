#!/usr/bin/env python3
"""Writes the three unstructured-mesh (OPTG=5) oracle decks of lane m4-unstruct-dag (tests/cases/m4_unstruct_*).

Every input is synthetic and analytic, generated here deterministically and committed next to the deck:
  mesh        Triangle format (<case>.node / <case>.ele, READ UNSTRUCTURED TRIANGLE, SwanReadTriangleGrid.ftn90):
              (NX+1) x (NY+1) vertices on a 3000 m x 2000 m rectangle, interior vertices displaced by a fixed
              sinusoidal jitter (irregular cells), quads split along alternating diagonals, every cell
              counter-clockwise.  Boundary marker 2 on the west (offshore) side, 1 elsewhere: BOUNDSPEC SIDE 2.
  bathymetry  plane beach (offshore depth D0 at x = 0) with a submerged Gaussian shoal (refraction / shoaling);
              coastal + fullphys: the shoreline lies inside the mesh, the east strip is dry (inactive vertices,
              vert%active = .FALSE.).  Given on a regular INPGRID one cell wider than the mesh on every side.
  spherical   m4_unstruct_coastal uses COORD SPHERICAL CCM (KSPHER = 1): the same mesh mapped to degrees off
              Tenerife (lon -16.75, lat 28.0), the bottom grid in degrees.
  iterations  NUM STOPC ... NPNTS 101 STAT 6: exactly 6 iterations (unreachable criterion), so the run covers
              iterations 1-3 with nsweep sweeps (4 prop, 3 coastal/fullphys) and iterations >= ITSWP = 4 with one full-circle sweep
              (SwanCompUnstruc.ftn90:826-833).

Usage:  mkdecks.py        write the three case directories (deck, .node, .ele, .bot, case.json skeleton)
Measured manifest fields (grid, effective_options, iterations, reference) are adopted from a serial oracle run:
    scripts/run_case.sh <case> serial <rundir> && oracle/tools/caseman.py adopt <case> <rundir>
"""
import hashlib, math, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
CASES = os.path.abspath(os.path.join(HERE, ".."))
ROOT = os.path.abspath(os.path.join(CASES, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "tests", "lib"))
import swg_evidence as ev  # noqa: E402
HOT = "swg_final.hot"
SPEC = "CIRCLE 36 0.05 1.0 31"          # 36 directions, 32 frequencies 0.05 .. 1.0 Hz
NX, NY = 24, 16                         # 25 x 17 = 425 vertices, 768 cells
LX, LY = 3000.0, 2000.0
DX, DY = LX / NX, LY / NY
BX, BY = 32, 22                         # bottom grid: 100 m cells from (-100, -100) to (3100, 2100)
LON0, LAT0 = -16.75, 28.0
MDEG = 111000.0                         # metres per degree latitude used for the spherical mapping (analytic only)

CASESPEC = {
    "m4_unstruct_prop": dict(
        sph=False, d0=20.0, shore=1.25, title="OPTG=5 unstructured: pure propagation, shoaling and refraction over a "
        "plane slope + submerged shoal (Cartesian, no sources: OFF QUAD/WCAP/BREA, no wind, no friction)",
        physics=["OFF QUAD", "OFF WCAP", "OFF BREA"],
        branches=["SwanCompUnstruc sweep/front/flist loop, nsweep = 4 (IQUAD = IWCAP = ISURF = 0, swanmain.ftn:4028) "
                  "and the 1-sweep switch at ITSWP = 4 (FULCIR)",
                  "SwanSweepSel / SwanPropvelS refraction + frequency shift", "SOLMAT theta tridiagonal",
                  "OFFSRC-like: no source term active"]),
    "m4_unstruct_coastal": dict(
        sph=True, d0=15.0, shore=0.86, title="OPTG=5 unstructured: SBOT (JONSWAP) + SURF (Battjes-Janssen) + QUAD "
        "(DIA) without wind (SET MAXERR 3), spherical (COORD SPHERICAL CCM), plane beach with dry strip and shoal",
        pre=["SET MAXERR 3"],   # SWAN errors on QUAD with zero wind (level 2); accepted as in m1b_nl_triad
        physics=["GEN3 KOMEN", "OFF WCAP", "BREAKING", "FRICTION"],
        branches=["KSPHER > 0 COSLAT/LENDEG contravariant base vectors (SwanCompUnstruc.ftn90:925-934)",
                  "inactive (dry) vertices skipped", "nsweep = 3 (swanmain.ftn:4024)", "SBOT IBOT=1", "SURF ISURF=1", "SNL4 IQUAD=2 (DIA)"]),
    "m4_unstruct_fullphys": dict(
        sph=False, d0=15.0, shore=0.86, title="OPTG=5 unstructured: full physics WIND + GEN3 KOMEN (WCAP + QUAD) + "
        "TRIAD + BREAKING + FRICTION, Cartesian, plane beach with dry strip and shoal",
        physics=["WIND 10. 20.", "GEN3 KOMEN", "BREAKING", "FRICTION", "TRIAD"],
        branches=["IWIND=3 WINDP1/SWIND (compda JUSTAR)", "IWCAP=1 KOMEN", "IQUAD=2", "ITRIAD=1 (QTRI2)",
                  "ISURF=1", "IBOT=1", "nsweep = 3", "PRECOR iteration 1 (SPREDT, 2nd-generation settings)", "inactive (dry) vertices"]),
}


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def vertex_xy(i, j):
    """Cartesian position of mesh vertex (i, j); boundary vertices stay on the rectangle."""
    x, y = i * DX, j * DY
    if 0 < i < NX and 0 < j < NY:
        x += 0.22 * DX * math.sin(1.7 * i + 0.9 * j)
        y += 0.20 * DY * math.cos(0.8 * i - 1.3 * j)
    return x, y


def mesh():
    vid = lambda i, j: j * (NX + 1) + i + 1
    verts = []
    for j in range(NY + 1):
        for i in range(NX + 1):
            x, y = vertex_xy(i, j)
            mark = 2 if i == 0 else (1 if (i == NX or j == 0 or j == NY) else 0)
            verts.append((x, y, mark))
    cells = []
    for j in range(NY):
        for i in range(NX):
            a, b, c, d = vid(i, j), vid(i + 1, j), vid(i + 1, j + 1), vid(i, j + 1)
            cells += [(a, b, c), (a, c, d)] if (i + j) % 2 == 0 else [(a, b, d), (b, c, d)]
    for (p, q, r) in cells:   # every cell counter-clockwise with positive area
        (x1, y1, _), (x2, y2, _), (x3, y3, _) = verts[p - 1], verts[q - 1], verts[r - 1]
        area = 0.5 * ((x2 - x1) * (y3 - y1) - (x3 - x1) * (y2 - y1))
        assert area > 0.05 * DX * DY, (p, q, r, area)
    return verts, cells


def depth(x, y, d0, shore):
    """Plane beach (depth d0 at x = 0, zero at x = shore*LX) + submerged shoal centred at (1700, 1100)."""
    plane = d0 * (1.0 - x / (shore * LX))
    shoal = 0.45 * d0 * math.exp(-(((x - 1700.0) / 450.0) ** 2 + ((y - 1100.0) / 380.0) ** 2))
    return plane - shoal if plane > 0.0 else plane


def to_deg(x, y):
    return LON0 + x / (MDEG * math.cos(math.radians(LAT0))), LAT0 + y / MDEG


def deck_text(case, d):
    sph = d["sph"]
    if sph:
        ox, oy = to_deg(-100.0, -100.0)
        ddx, ddy = 100.0 / (MDEG * math.cos(math.radians(LAT0))), 100.0 / MDEG
        pts = " ".join("%.6f %.6f" % to_deg(x, y) for x, y in ((500, 1000), (1200, 1550), (1700, 1000), (2300, 600)))
        inp = "INPGRID BOTTOM REGULAR %.6f %.6f 0. %d %d %.8f %.8f" % (ox, oy, BX, BY, ddx, ddy)
    else:
        pts = "500 1000 1200 1550 1700 1000 2300 600"
        inp = "INPGRID BOTTOM REGULAR -100. -100. 0. %d %d 100. 100." % (BX, BY)
    lines = [
        "PROJ '%s' 'M4'" % case[3:13],
        "$ lane m4-unstruct-dag synthetic unstructured deck %s (tests/cases/m4_unstruct_prop/mkdecks.py)" % case,
        "$",
    ]
    if sph:
        lines.append("COORDINATES SPHERICAL CCM")
    lines += d.get("pre", [])
    lines += [
        "CGRID UNSTRUCTURED %s" % SPEC,
        "READ UNSTRUCTURED TRIANGLE '%s'" % case,
        inp + " EXC -99.",
        "READINP BOTTOM 1. '%s.bot' 3 0 FREE" % case,
        "BOUND SHAPESPEC JONSWAP 3.3 PEAK DSPR DEGREES",
        "BOUNDSPEC SIDE 2 CCW CONSTANT PAR 1.2 9.0 15. 25.",
    ]
    lines += d["physics"]
    lines += [
        "NUM STOPC 0.005 0.01 0.005 101. STAT 6",
        "POINTS 'P' " + pts,
        "BLOCK 'COMPGRID' NOHEAD '%s.mat' LAYOUT 3 XP YP DEP HS TM01 RTP DIR DSPR" % case,
        "TABLE 'P' HEAD '%s.tab' XP YP DEP HS TM01 RTP DIR DSPR" % case,
        "SPEC 'P' SPEC2D '%s.spc'" % case,
        "COMPUTE",
        "HOTFILE '%s' UNFORMATTED" % HOT,
        "STOP",
    ]
    return "\n".join(lines) + "\n"


def write_case(case, d):
    cdir = os.path.join(CASES, case)
    os.makedirs(cdir, exist_ok=True)
    verts, cells = mesh()
    with open(os.path.join(cdir, case + ".node"), "w") as f:
        f.write("%d 2 0 1\n" % len(verts))
        for k, (x, y, m) in enumerate(verts, 1):
            if d["sph"]:
                x, y = to_deg(x, y)
                f.write("%d %.7f %.7f %d\n" % (k, x, y, m))
            else:
                f.write("%d %.3f %.3f %d\n" % (k, x, y, m))
    with open(os.path.join(cdir, case + ".ele"), "w") as f:
        f.write("%d 3 0\n" % len(cells))
        for k, c in enumerate(cells, 1):
            f.write("%d %d %d %d\n" % ((k,) + c))
    with open(os.path.join(cdir, case + ".bot"), "w") as f:   # IDLA=3: rows from south to north
        for j in range(BY + 1):
            f.write(" ".join("%.3f" % depth(-100.0 + 100.0 * i, -100.0 + 100.0 * j, d["d0"], d["shore"])
                             for i in range(BX + 1)) + "\n")
    with open(os.path.join(cdir, "INPUT.swn"), "w") as f:
        f.write(deck_text(case, d))
    rel = lambda n: os.path.relpath(os.path.join(cdir, n), ROOT)
    mpath = os.path.join(cdir, "case.json")
    old = ev.load_strict(mpath) if os.path.exists(mpath) else {}
    names = (case + ".node", case + ".ele", case + ".bot")
    m = {
        "case": case, "title": d["title"], "kind": "unstructured",
        "source": "lane m4-unstruct-dag synthetic deck (tests/cases/m4_unstruct_prop/mkdecks.py): analytic Triangle "
                  "mesh and bathymetry, no external data",
        "deck": "INPUT.swn", "deck_sha256": sha(os.path.join(cdir, "INPUT.swn")),
        "deck_origin": {"path": os.path.relpath(os.path.abspath(__file__), ROOT), "sha256": sha(os.path.abspath(__file__)),
                        "changes": ["generated; HOTFILE '%s' UNFORMATTED after COMPUTE (bit-preserving output)" % HOT]},
        "inputs": [{"name": n, "src": rel(n), "sha256": sha(os.path.join(cdir, n))} for n in names],
        "bit_preserving_outputs": [HOT, case + ".mat"],
        "volatile_outputs": ["PRINT", "swaninit", "norm_end", "Errfile"],
        "timeout_s": 300,
        "m4": {"branches_targeted": d["branches"], "mesh": {"nverts": len(verts), "ncells": len(cells),
                                                           "generator": "mkdecks.py mesh() NX=%d NY=%d" % (NX, NY)}},
    }
    for k in ("grid", "effective_options", "flags", "iteration_option_switch", "iterations", "accuracy_log_last", "reference"):
        if k in old:
            m[k] = old[k]
    ev.atomic_dump_json(m, mpath, indent=1)
    print("wrote", os.path.relpath(cdir, ROOT))


if __name__ == "__main__":
    for c, d in CASESPEC.items():
        write_case(c, d)
