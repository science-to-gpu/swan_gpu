#!/usr/bin/env python3
"""Deterministic generator of the lane stage2-setup-surfbeat (M-S2E) SWAN 41.51 oracle decks.

Writes INPUT.swn, analytic inputs (.bot / Triangle .node/.ele) and case.json manifests under tests/cases/m5_setup_*/.
The reference output hashes are frozen afterwards from ONE pinned serial run (`caseman.py adopt`, run by
tests/setup_solver/run_setup_solver.sh --adopt-fixtures); a second serial run must reproduce them byte for byte and
the gcov twin (pristine source, `-O --coverage`) must execute every line listed in `m5_setup.gcov_witness`.

Decks (all synthetic, no external data):
  m5_setup_2d        LSETUP=1 2D (SETUPP -> SETUP2D Poisson/SOR) on a 30 deg ROTATED rectilinear grid (full JCTA cross
                     terms), land island (exception value -> KGRPNT=1), dry beach + inundation, SUPCOR shift
  m5_setup_1d        LSETUP=1 1D mode (ONED, SETUPP forward Euler) on an oblique 1D transect
  m5_setup_srfb_unif SURFBEAT ... UNIF (SwanIEMmeanwav/ncalc/srfbeat/initig, uniform ig grid) + second COMPUTE
  m5_setup_srfb_log  SURFBEAT ... LOG  (initig logarithmic branch, CHGBAS) + second COMPUTE
  m5_setup_obst_sl   NONSTAT S&L (PROPSL=3) with obstacles: SWOMPU first-order fallback (swancom1.ftn:3157-3235)
  m5_setup_unstr     OPTG=5 unstructured: OBSTACLE (SwanFindObstacles/SwanCrossObstacle), DIFFRAC (SwanDiffPar) and
                     FORCE output (SwanComputeForce)

LSETUP=2 (Dirichlet nesting boundary, swancom1.ftn:11783-11809) is unreachable from the SWAN 41.51 input parser (the
only assignments are LSETUP=1 at swanpre1.ftn:2098 and LSETUP=0): it is covered at routine level by the verbatim
.o harness (tests/setup_solver/swan_ref_driver.f90), not by a deck.
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests" / "lib"))
import swg_evidence  # noqa: E402
CASES = ROOT / "tests" / "cases"
SELF = Path(__file__).resolve()
SELF_REL = "tests/setup_solver/mk_cases.py"


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def fmt_rows(rows):
    return "\n".join(" ".join(f"{v:.3f}" for v in r) for r in rows) + "\n"


# --------------------------------------------------------------------------------------------------------------------
# geometry builders


def bot_2d():
    """41 x 27 nodes on the rotated computational grid (local x along the grid axis, dx = 30 m, dy = 32 m).
    A rip channel near the north edge keeps part of the east edge wet (SETUP2D right-edge/corner branches).

    Plane beach 8 m -> -1.5 m along local x (dry strip at the east), alongshore bar modulation, and a land island
    (exception value -99) around local (600 m, 420 m) which gives KGRPNT = 1 inside the domain."""
    mx, my, dx, dy = 40, 26, 30.0, 32.0
    rows = []
    for j in range(my + 1):
        y = j * dy
        row = []
        for i in range(mx + 1):
            x = i * dx
            d = 8.0 - 9.5 * (x / (mx * dx)) - 0.6 * math.exp(-((x - 900.0) / 90.0) ** 2) * (1.0 + 0.3 * math.sin(2 * math.pi * y / 832.0))
            d += 2.5 * math.exp(-((y - 780.0) / 90.0) ** 2)  # rip channel: east edge and corner (MXC,MYC) stay wet
            if (x - 600.0) ** 2 / 70.0 ** 2 + (y - 420.0) ** 2 / 90.0 ** 2 <= 1.0:
                d = -99.0
            row.append(d)
        rows.append(row)
    return rows


def bot_1d():
    """1D transect, 121 nodes, dx = 10 m: 9 m -> -1 m with a breaker bar at x = 820 m."""
    n, dx = 120, 10.0
    row = []
    for i in range(n + 1):
        x = i * dx
        row.append(9.0 - 10.0 * (x / (n * dx)) - 0.8 * math.exp(-((x - 820.0) / 60.0) ** 2))
    return [row]


def bot_srfb():
    """Surfbeat beach, 31 x 11 nodes, dx = 25 m, dy = 50 m: 10 m -> 0.3 m (every point wet: the IEM march reads the
    west boundary of every row, which must be wet), gentle alongshore variation."""
    mx, my, dx, dy = 30, 10, 25.0, 50.0
    rows = []
    for j in range(my + 1):
        y = j * dy
        row = []
        for i in range(mx + 1):
            x = i * dx
            row.append(10.0 - 9.7 * (x / (mx * dx)) + 0.2 * math.cos(2 * math.pi * y / (my * dy)) * (x / (mx * dx)))
        rows.append(row)
    return rows


def bot_obst():
    """31 x 21 nodes, dx = dy = 50 m: shelf 12 m -> 5 m (all wet)."""
    mx, my, dx = 30, 20, 50.0
    rows = []
    for j in range(my + 1):
        row = []
        for i in range(mx + 1):
            row.append(12.0 - 7.0 * i / mx + 0.4 * math.sin(math.pi * j / my))
        rows.append(row)
    return rows


UX, UY, UDX = 24, 16, 100.0  # unstructured mesh: (UX+1) x (UY+1) vertices on a 2400 m x 1600 m rectangle


def mesh_unstr():
    vid = lambda i, j: j * (UX + 1) + i + 1  # noqa: E731
    verts = []
    for j in range(UY + 1):
        for i in range(UX + 1):
            # mild deterministic distortion so cells are not all congruent (area/centroid arithmetic non-trivial)
            x = i * UDX + (0.0 if i in (0, UX) or j in (0, UY) else 17.0 * math.sin(1.3 * i + 0.7 * j))
            y = j * UDX + (0.0 if i in (0, UX) or j in (0, UY) else 13.0 * math.cos(0.9 * i - 1.1 * j))
            mark = 2 if i == 0 else (1 if (i == UX or j == 0 or j == UY) else 0)
            verts.append((x, y, mark))
    cells = []
    for j in range(UY):
        for i in range(UX):
            a, b, c, d = vid(i, j), vid(i + 1, j), vid(i + 1, j + 1), vid(i, j + 1)
            cells += [(a, b, c), (a, c, d)] if (i + j) % 2 == 0 else [(a, b, d), (b, c, d)]
    for (p, q, r) in cells:
        (x1, y1, _), (x2, y2, _), (x3, y3, _) = verts[p - 1], verts[q - 1], verts[r - 1]
        assert 0.5 * ((x2 - x1) * (y3 - y1) - (x3 - x1) * (y2 - y1)) > 0.05 * UDX * UDX
    return verts, cells


def bot_unstr():
    """Regular bottom grid (-100 .. 2500) x (-100 .. 1700), 100 m: plane slope 14 m -> 3 m (all wet) with a shoal."""
    rows = []
    for j in range(19):
        y = -100.0 + 100.0 * j
        row = []
        for i in range(27):
            x = -100.0 + 100.0 * i
            row.append(14.0 - 11.0 * x / 2400.0 - 3.0 * math.exp(-(((x - 1500.0) / 300.0) ** 2 + ((y - 800.0) / 250.0) ** 2)))
        rows.append(row)
    return rows


# --------------------------------------------------------------------------------------------------------------------
# decks

HOT = "HOTFILE 'swg_final.hot' UNFORMATTED"


def deck_2d(c):
    return [
        f"PROJ 'm5set2d' 'S2E'",
        f"$ lane stage2-setup-surfbeat synthetic deck {c} ({SELF_REL})",
        "$",
        "CGRID REG 0. 0. 30. 1200. 832. 40 26 CIRCLE 36 0.05 1.0 31",
        "INPGRID BOTTOM REG 0. 0. 30. 40 26 30. 32. EXC -99.",
        f"READINP BOTTOM 1. '{c}.bot' 3 0 FREE",
        "BOUND SHAPESPEC JONSWAP 3.3 PEAK DSPR DEGREES",
        "BOUNDSPEC SIDE W CCW CONSTANT PAR 1.4 8.0 45. 20.",
        "OFF QUAD",
        "OFF WCAP",
        "BREAKING",
        "FRICTION",
        "SETUP 0.05",
        "NUM STOPC 0.005 0.01 0.005 101. STAT 8 SETUP 1.E-6 3 1000",
        f"BLOCK 'COMPGRID' NOHEAD '{c}.mat' LAYOUT 3 XP YP DEP BOTLEV SETUP HS DIR QB",
        "COMPUTE",
        HOT,
        "STOP",
    ]


def deck_1d(c):
    return [
        f"PROJ 'm5set1d' 'S2E'",
        f"$ lane stage2-setup-surfbeat synthetic deck {c} ({SELF_REL})",
        "$",
        "MODE STAT ONED",
        "CGRID REG 0. 0. 20. 1200. 0. 120 0 CIRCLE 36 0.05 1.0 31",
        "INPGRID BOTTOM REG 0. 0. 20. 120 0 10. 1.",
        f"READINP BOTTOM 1. '{c}.bot' 3 0 FREE",
        "BOUND SHAPESPEC JONSWAP 3.3 PEAK DSPR DEGREES",
        "BOUNDSPEC SIDE W CCW CONSTANT PAR 1.5 9.0 30. 20.",
        "OFF QUAD",
        "OFF WCAP",
        "BREAKING",
        "FRICTION",
        "SETUP -0.02",
        "NUM STOPC 0.005 0.01 0.005 101. STAT 10",
        "CURVE 'TRAN' 0. 0. 120 1127.6311 410.4242",
        f"TABLE 'TRAN' HEAD '{c}.tab' XP DEP BOTLEV SETUP HS QB",
        "COMPUTE",
        HOT,
        "STOP",
    ]


def deck_srfb(c, mode):
    return [
        f"PROJ 'm5srfb' 'S2E'",
        f"$ lane stage2-setup-surfbeat synthetic deck {c} ({SELF_REL})",
        "$",
        "CGRID REG 0. 0. 0. 750. 500. 30 10 CIRCLE 24 0.05 0.5 24",
        "INPGRID BOTTOM REG 0. 0. 0. 30 10 25. 50.",
        f"READINP BOTTOM 1. '{c}.bot' 3 0 FREE",
        "BOUND SHAPESPEC JONSWAP 3.3 PEAK DSPR DEGREES",
        "BOUNDSPEC SIDE W CCW CONSTANT PAR 1.2 10.0 10. 15.",
        "OFF QUAD",
        "OFF WCAP",
        "BREAKING",
        f"SURFBEAT 0.01 3000 0.05 {mode}",
        "NUM STOPC 0.005 0.01 0.005 101. STAT 6",
        f"BLOCK 'COMPGRID' NOHEAD '{c}_ss.mat' LAYOUT 3 XP YP DEP HS TM01 DIR",
        "COMPUTE",
        f"BLOCK 'COMPGRID' NOHEAD '{c}_ig.mat' LAYOUT 3 XP YP HS TM01 DIR",
        "COMPUTE",
        HOT,
        "STOP",
    ]


def deck_obst_sl(c):
    return [
        f"PROJ 'm5obsl' 'S2E'",
        f"$ lane stage2-setup-surfbeat synthetic deck {c} ({SELF_REL})",
        "$",
        "MODE NONSTAT TWOD",
        "CGRID REG 0. 0. 0. 1500. 1000. 30 20 CIRCLE 36 0.05 1.0 31",
        "INPGRID BOTTOM REG 0. 0. 0. 30 20 50. 50.",
        f"READINP BOTTOM 1. '{c}.bot' 3 0 FREE",
        "BOUND SHAPESPEC JONSWAP 3.3 PEAK DSPR DEGREES",
        "BOUNDSPEC SIDE W CCW CONSTANT PAR 1.6 9.0 5. 20.",
        "OFF QUAD",
        "OFF WCAP",
        "OFF BREA",
        "OBSTACLE TRANS 0.5 REFL 0.4 RSPEC LINE 425. 50. 425. 475.",
        "OBSTACLE DAM GODA 0.8 2.6 0.15 LINE 725. 525. 725. 950.",
        "NUM STOPC 0.005 0.01 0.005 101. NONSTAT 2",
        f"BLOCK 'COMPGRID' NOHEAD '{c}.mat' LAYOUT 3 XP YP DEP HS TM01 DIR OUTPUT 20000101.000000 10 SEC",
        "COMPUTE NONSTAT 20000101.000000 10 SEC 20000101.000050",
        HOT,
        "STOP",
    ]


def deck_unstr(c):
    return [
        f"PROJ 'm5unstr' 'S2E'",
        f"$ lane stage2-setup-surfbeat synthetic deck {c} ({SELF_REL})",
        "$",
        "CGRID UNSTRUCTURED CIRCLE 36 0.05 1.0 31",
        f"READ UNSTRUCTURED TRIANGLE '{c}'",
        "INPGRID BOTTOM REGULAR -100. -100. 0. 26 18 100. 100.",
        f"READINP BOTTOM 1. '{c}.bot' 3 0 FREE",
        "BOUND SHAPESPEC JONSWAP 3.3 PEAK DSPR DEGREES",
        "BOUNDSPEC SIDE 2 CCW CONSTANT PAR 1.3 9.0 10. 20.",
        "OFF QUAD",
        "OFF WCAP",
        "BREAKING",
        "DIFFRAC 1 0.2 3 1.",
        "OBSTACLE TRANS 0.3 LINE 1050. 220. 1050. 760. 1160. 900.",
        "OBSTACLE TRANS 0.6 REFL 0.2 LINE 1650. 1050. 1650. 1420.",
        "NUM STOPC 0.005 0.01 0.005 101. STAT 6",
        f"BLOCK 'COMPGRID' NOHEAD '{c}.mat' LAYOUT 3 XP YP DEP HS DIR FORCE",
        "COMPUTE",
        HOT,
        "STOP",
    ]


def write_case(name, title, deck_lines, inputs, bit_outputs, branches, witness, grid_kind="structured", timeout=600):
    d = CASES / name
    d.mkdir(parents=True, exist_ok=True)
    deck = ("\n".join(deck_lines) + "\n").encode()
    (d / "INPUT.swn").write_bytes(deck)
    ins = []
    for fname, data in inputs:
        (d / fname).write_bytes(data)
        ins.append({"name": fname, "src": f"tests/cases/{name}/{fname}", "sha256": sha(data)})
    mpath = d / "case.json"
    old = swg_evidence.load_strict(str(mpath)) if mpath.exists() else {}
    m = {
        "case": name,
        "title": title,
        "kind": grid_kind,
        "source": f"lane stage2-setup-surfbeat synthetic deck ({SELF_REL}): analytic geometry, no external data",
        "deck": "INPUT.swn",
        "deck_sha256": sha(deck),
        "deck_origin": {"path": SELF_REL, "sha256": sha(SELF.read_bytes()),
                        "changes": ["generated; HOTFILE 'swg_final.hot' UNFORMATTED after the last COMPUTE (bit-preserving output)"]},
        "inputs": ins,
        "bit_preserving_outputs": bit_outputs,
        "volatile_outputs": ["PRINT", "swaninit", "norm_end", "Errfile"],
        "timeout_s": timeout,
        "m5_setup": {"branches_targeted": branches, "gcov_witness": witness},
    }
    # keep a frozen reference (and measured fields) if the deck itself did not change
    if old.get("deck_sha256") == m["deck_sha256"] and [e["sha256"] for e in old.get("inputs", [])] == [e["sha256"] for e in ins]:
        for k in ("reference", "grid", "effective_options", "flags", "iteration_option_switch", "iterations", "accuracy_log_last"):
            if k in old:
                m[k] = old[k]
    mpath.write_text(json.dumps(m, indent=1) + "\n")
    print(f"[mk_cases] {name}: deck {m['deck_sha256'][:12]} inputs {len(ins)}")


def main():
    # gcov witness entries: [compiled_source_file, pattern, occurrence, mode ("line"|"both"), label]
    W_SETUP2D = [
        ["swancom1.f", "RSXX = RSXX + (CK*SPCDIR(ID,4)+CK - SIG(1)/2.) * ELOC", 1, "line", "SETUPP RSXX/RSXY/RSYY accumulation"],
        ["swancom1.f", "SETPDA(1,16) )", 1, "line", "SETUPP 2D WFRCX/WFRCY + CALL SETUP2D"],
        ["swancom1.f", "SETUP2(INDX) = SETUP2(INDX) - S_UPCOR", 1, "line", "SETUPP LSETUP=1 SUPCOR shift"],
        ["swancom1.f", "DEP2(INDX) = DEPSAV(INDX) + SETUP2(INDXL)", 1, "line", "SETUPP inundation of a dry point"],
    ]
    write_case(
        "m5_setup_2d",
        "LSETUP=1 2D wave-induced set-up (SETUPP + SETUP2D Poisson/SOR) on a 30 deg rotated rectilinear grid with land island, dry beach, inundation and SUPCOR shift",
        deck_2d("m5_setup_2d"), [("m5_setup_2d.bot", fmt_rows(bot_2d()).encode())],
        ["swg_final.hot", "m5_setup_2d.mat"],
        ["SETUPP radiation stress + 2D forces (swancom1.ftn:10232-10400)",
         "SETUP2D JCTA/RHS/9-point matrix incl. edges, corners and dry/land neighbours (swancom1.ftn:10650-11781)",
         "SETUP2D adaptive SOR (swancom1.ftn:11814-12121)",
         "SETUPP SUPCOR shift + depth update + inundation (swancom1.ftn:10410-10496)"],
        W_SETUP2D)
    write_case(
        "m5_setup_1d",
        "LSETUP=1 1D mode (ONED) wave-induced set-up: SETUPP forward Euler along an oblique transect with breaker bar and dry beach",
        deck_1d("m5_setup_1d"), [("m5_setup_1d.bot", fmt_rows(bot_1d()).encode())],
        ["swg_final.hot", "m5_setup_1d.tab"],
        ["SETUPP ONED projected radiation stress (swancom1.ftn:10249-10252)",
         "SETUPP ONED forward Euler integration (swancom1.ftn:10278-10298)"],
        [["swancom1.f", "(COSPC*RSXY + SINPC*RSYY) * SINPC)", 1, "line", "SETUPP ONED projection"],
         ["swancom1.f", "SETUP2(INDXR) = ETA2", 1, "line", "SETUPP ONED Euler step"]])
    for mode in ("UNIF", "LOG"):
        name = f"m5_setup_srfb_{mode.lower()}"
        init_pat = (
            "AC2(id,is,indx) = Ebig(id,is,indx) / SPCSIG(is) / ( df * DDIR )"
            if mode == "UNIF"
            else "call CHGBAS ( freq, SPCSIG, 0., spec1, spec2, ntf, MSC, ITEST, PRTEST )"
        )
        wit = [
            ["SwanIEM.f90", "E0 = rho * GRAV * E0 * df * DDIR", 1, "line", "SwanIEMmeanwav E0"],
            ["SwanIEM.f90", "do while ( nic > nmax .or. e_trs < e_trsh )", 1, "line", "SwanIEMncalc threshold loop"],
            ["SwanIEM.f90", "biph  = biph + DX * cphi", 1, "line", "SwanIEMsrfbeat march"],
            ["SwanIEM.f90", init_pat, 1, "line", "SwanIEMinitig " + mode],
        ]
        write_case(
            name,
            f"SURFBEAT (IEM, Reniers) {mode}: bound infragravity energy (SwanIEMmeanwav/ncalc/srfbeat) then second COMPUTE of the ig spectrum (SwanIEMinitig {mode})",
            deck_srfb(name, mode), [(f"{name}.bot", fmt_rows(bot_srfb()).encode())],
            ["swg_final.hot", f"{name}_ss.mat", f"{name}_ig.mat"],
            ["SwanIEMmeanwav HS + offshore E0 via CHGBAS", "SwanIEMncalc pair selection",
             "SwanIEMsrfbeat bound-wave march and Ebig deposit", f"SwanIEMinitig {mode} spectral grid"],
            wit, timeout=900)
    write_case(
        "m5_setup_obst_sl",
        "NONSTAT S&L (PROPSL=3) with sub-grid obstacles: SWOMPU first-order fallback where an obstacle crosses the stencil",
        deck_obst_sl("m5_setup_obst_sl"), [("m5_setup_obst_sl.bot", fmt_rows(bot_obst()).encode())],
        ["swg_final.hot", "m5_setup_obst_sl.mat"],
        ["SWOMPU PROPSL=3 NLINK=10 link table + fallback PROPSL=1 (swancom1.ftn:3157-3235)"],
        [["swancom1.f", "IF (PROPSL.EQ.3) THEN", 1, "line", "SWOMPU PROPSL=3 NLINK=10"],
         ["swancom1.f", "IF (LINK(ILINK).GT.0) PROPSL = 1", 1, "both", "SWOMPU fallback PROPSL=1 (both hit and non-hit)"]])
    verts, cells = mesh_unstr()
    node = f"{len(verts)} 2 0 1\n" + "".join(f"{k + 1} {x:.4f} {y:.4f} {m}\n" for k, (x, y, m) in enumerate(verts))
    ele = f"{len(cells)} 3 0\n" + "".join(f"{k + 1} {p} {q} {r}\n" for k, (p, q, r) in enumerate(cells))
    write_case(
        "m5_setup_unstr",
        "OPTG=5 unstructured: sub-grid obstacles (SwanFindObstacles/SwanCrossObstacle), DIFFRAC (SwanDiffPar) and FORCE output (SwanComputeForce)",
        deck_unstr("m5_setup_unstr"),
        [("m5_setup_unstr.node", node.encode()), ("m5_setup_unstr.ele", ele.encode()),
         ("m5_setup_unstr.bot", fmt_rows(bot_unstr()).encode())],
        ["swg_final.hot", "m5_setup_unstr.mat"],
        ["SwanFindObstacles face crossing (SwanFindObstacles.ftn90)", "SwanDiffPar vertex diffraction parameter + gradients",
         "SwanComputeForce radiation-stress force on vertices"],
        [["SwanFindObstacles.f90", "if ( SwanCrossObstacle( xv, yv, xobs, yobs ) ) cross(iface) = j", 1, "both", "SwanFindObstacles face crossing"],
         ["SwanDiffPar.f90", "if ( delta > -1. ) DIFPARAM(ivert) = sqrt(1.+delta)", 1, "line", "SwanDiffPar DIFPARAM"],
         ["SwanComputeForce.f90", "fx(ivert) = -RHO * GRAV * ( dsxxdx  + dsxydy )", 1, "line", "SwanComputeForce fx/fy"]],
        grid_kind="unstructured")


if __name__ == "__main__":
    main()
