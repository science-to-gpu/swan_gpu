#!/usr/bin/env python3
"""Deterministic generator for the 3 pinned SWAN 41.51 QCM/GEN4 fixture decks (lane stage2-qcm-gen4, M-S2D).

Decks created under tests/cases/:
  1. m5_qcm_iqcm1  (IGEN=3, IQCM=1, ICUR=0, ISURF=1: depth-modulation QC scattering over a submerged shoal)
  2. m5_qcm_iqcm2  (IGEN=3, IQCM=2, ICUR=1, ISURF=1: current-modulation QC scattering through a shear jet)
  3. m5_qcm_gen4   (IGEN=4, IQCM=1, ICUR=0, ISURF=1: 4th-generation QC surf breaking + QC scattering)
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_grid(path: Path, rows: list[list[float]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="ascii", newline="\n") as f:
        for row in rows:
            f.write(" ".join(f"{v:.4f}" for v in row) + "\n")


def write_vec_grid(path: Path, ux: list[list[float]], uy: list[list[float]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="ascii", newline="\n") as f:
        for row in ux:
            f.write(" ".join(f"{v:.4f}" for v in row) + "\n")
        for row in uy:
            f.write(" ".join(f"{v:.4f}" for v in row) + "\n")


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="ascii", newline="\n")


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    cases = root / "tests" / "cases"

    # 1. m5_qcm_iqcm1: 40x24 regular grid (dx=dy=25 m), elliptic submerged shoal lens (depth 10.0 m -> 2.8 m)
    # Produces strong depth-induced QC scattering (SWQCDFT + SWQCWIG + SWQCSCAT + FILQCM) with ncoz > 4.
    mxc1, myc1 = 40, 24
    bot1: list[list[float]] = []
    for iy in range(myc1 + 1):
        y = iy * 25.0
        row: list[float] = []
        for ix in range(mxc1 + 1):
            x = ix * 25.0
            rx = (x - 450.0) / 140.0
            ry = (y - 300.0) / 110.0
            shoal = 6.2 * math.exp(-(rx * rx + ry * ry))
            slope = 0.0015 * x
            row.append(max(2.2, 10.0 - slope - shoal))
        bot1.append(row)

    c1 = cases / "m5_qcm_iqcm1"
    write_grid(c1 / "m5_qcm_iqcm1.bot", bot1)
    write_text(
        c1 / "INPUT.swn",
        """PROJ 'qcm_iq1' 'M5'
$ lane stage2-qcm-gen4: IQCM=1 (depth-induced QC scattering over a submerged shoal)
$
CGRID 0. 0. 0. 1000. 600. 40 24 SECTOR -45. 45. 36 0.06 0.30 24
INPGRID BOTTOM 0. 0. 0. 40 24 25. 25.
READINP BOTTOM 1. 'm5_qcm_iqcm1.bot' 3 0 FREE
BOUND SHAPESPEC JONSWAP 3.3 PEAK DSPR DEGREES
BOUNDSPEC SIDE W CCW CONSTANT PAR 1.0 10. 0. 5.
OFF QUAD
OFF WCAP
BREAKING CONSTANT 1.0 0.73
SCAT 1 GRID WIDTH 1.5
NUM STOPC 0.005 0.01 0.005 99.5 STAT 6
POINTS 'P' 250 300 450 300 650 300 850 300 750 175
BLOCK 'COMPGRID' NOHEAD 'm5_qcm_iqcm1.mat' LAYOUT 3 XP YP DEP HS DIR DSPR
TABLE 'P' HEAD 'm5_qcm_iqcm1.tab' XP YP DEP HS TM01 DIR DSPR
COMPUTE
HOTFILE 'swg_final.hot' UNFORMATTED
STOP
""",
    )

    # 2. m5_qcm_iqcm2: 40x24 regular grid (dx=dy=25 m), gentle slope (12.0 m -> 7.0 m) + transverse shear current jet
    # Exercises IQCM=2 (ICUR=1 current-only QC scattering: SWQCUFT + SWQCWIG + SWQCSCAT + FILQCM, SWQCDFT skipped).
    mxc2, myc2 = 40, 24
    bot2: list[list[float]] = []
    ux2: list[list[float]] = []
    uy2: list[list[float]] = []
    for iy in range(myc2 + 1):
        y = iy * 25.0
        brow: list[float] = []
        uxrow: list[float] = []
        uyrow: list[float] = []
        for ix in range(mxc2 + 1):
            x = ix * 25.0
            brow.append(12.0 - 0.005 * x)
            rx = (x - 500.0) / 180.0
            ry = (y - 300.0) / 110.0
            env = math.exp(-(rx * rx + ry * ry))
            uxrow.append(-0.65 * env)
            uyrow.append(0.45 * math.sin(math.pi * (y - 300.0) / 300.0) * math.exp(-rx * rx))
        bot2.append(brow)
        ux2.append(uxrow)
        uy2.append(uyrow)

    c2 = cases / "m5_qcm_iqcm2"
    write_grid(c2 / "m5_qcm_iqcm2.bot", bot2)
    write_vec_grid(c2 / "m5_qcm_iqcm2.cur", ux2, uy2)
    write_text(
        c2 / "INPUT.swn",
        """PROJ 'qcm_iq2' 'M5'
$ lane stage2-qcm-gen4: IQCM=2 (ambient-current QC scattering through a shear jet, ICUR=1)
$
CGRID 0. 0. 0. 1000. 600. 40 24 SECTOR -45. 45. 36 0.06 0.30 24
INPGRID BOTTOM 0. 0. 0. 40 24 25. 25.
READINP BOTTOM 1. 'm5_qcm_iqcm2.bot' 3 0 FREE
INPGRID CURRENT 0. 0. 0. 40 24 25. 25.
READINP CURRENT 1. 'm5_qcm_iqcm2.cur' 3 0 FREE
BOUND SHAPESPEC JONSWAP 3.3 PEAK DSPR DEGREES
BOUNDSPEC SIDE W CCW CONSTANT PAR 1.0 10. 0. 8.
OFF QUAD
OFF WCAP
BREAKING CONSTANT 1.0 0.73
SCAT 2 GRID WIDTH 1.5
NUM STOPC 0.005 0.01 0.005 99.5 STAT 6
POINTS 'P' 250 300 500 300 750 300 500 175 750 425
BLOCK 'COMPGRID' NOHEAD 'm5_qcm_iqcm2.mat' LAYOUT 3 XP YP DEP VEL HS DIR DSPR
TABLE 'P' HEAD 'm5_qcm_iqcm2.tab' XP YP DEP VEL HS TM01 DIR DSPR
COMPUTE
HOTFILE 'swg_final.hot' UNFORMATTED
STOP
""",
    )

    # 3. m5_qcm_gen4: 40x24 regular grid (dx=dy=25 m), gentle shoaling beach + mild submerged bar (depth 8.0 m -> 2.0 m)
    # Exercises IGEN=4 + IQCM=1 + ISURF=1: iter 1 SSURF -> DISBK1, iter >= 2 GEN4 reset + SWQCSURF (BDISS + VARCHK)
    # + SWQCDFT + SWQCWIG + SWQCSCAT + FILQCM, with active breaking (Qb > 0) and positive finite Hs everywhere.
    mxc3, myc3 = 40, 24
    bot3: list[list[float]] = []
    for iy in range(myc3 + 1):
        y = iy * 25.0
        row3: list[float] = []
        for ix in range(mxc3 + 1):
            x = ix * 25.0
            base = 8.0 - 0.0058 * x
            rx = (x - 550.0) / 160.0
            ry = (y - 300.0) / 180.0
            bar = 0.75 * math.exp(-(rx * rx + 0.5 * ry * ry))
            row3.append(max(2.0, base - bar))
        bot3.append(row3)

    c3 = cases / "m5_qcm_gen4"
    write_grid(c3 / "m5_qcm_gen4.bot", bot3)
    write_text(
        c3 / "INPUT.swn",
        """PROJ 'qcm_gn4' 'M5'
$ lane stage2-qcm-gen4: GEN4 (IGEN=4, IQCM=1, ISURF=1: QC surf breaking + QC scattering)
$
CGRID 0. 0. 0. 1000. 600. 40 24 SECTOR -45. 45. 36 0.06 0.30 24
INPGRID BOTTOM 0. 0. 0. 40 24 25. 25.
READINP BOTTOM 1. 'm5_qcm_gen4.bot' 3 0 FREE
BOUND SHAPESPEC JONSWAP 3.3 PEAK DSPR DEGREES
BOUNDSPEC SIDE W CCW CONSTANT PAR 1.15 8. 0. 8.
GEN4
BREAKING CONSTANT 1.0 0.73
SCAT 1 GRID WIDTH 1.5
NUM STOPC 0.005 0.01 0.005 99.5 STAT 6
POINTS 'P' 200 300 450 300 600 300 800 300 950 300
BLOCK 'COMPGRID' NOHEAD 'm5_qcm_gen4.mat' LAYOUT 3 XP YP DEP HS QB DIR DSPR
TABLE 'P' HEAD 'm5_qcm_gen4.tab' XP YP DEP HS QB TM01 DIR DSPR
COMPUTE
HOTFILE 'swg_final.hot' UNFORMATTED
STOP
""",
    )

    specs = [
        (
            "m5_qcm_iqcm1",
            "QCM depth-modulation scattering over a submerged shoal (IGEN=3, IQCM=1, ICUR=0, ISURF=1)",
            ["m5_qcm_iqcm1.bot"],
        ),
        (
            "m5_qcm_iqcm2",
            "QCM ambient-current scattering through a shear jet (IGEN=3, IQCM=2, ICUR=1, ISURF=1)",
            ["m5_qcm_iqcm2.bot", "m5_qcm_iqcm2.cur"],
        ),
        (
            "m5_qcm_gen4",
            "GEN4 fourth-generation QC surf breaking + QC scattering (IGEN=4, IQCM=1, ICUR=0, ISURF=1)",
            ["m5_qcm_gen4.bot"],
        ),
    ]
    for cname, title, in_names in specs:
        cdir = cases / cname
        cj = cdir / "case.json"
        if cj.exists():
            continue
        manifest = {
            "case": cname,
            "title": title,
            "kind": "structured",
            "source": "lane stage2-qcm-gen4 synthetic validation deck (tests/qcm/mkdecks.py)",
            "deck": "INPUT.swn",
            "deck_sha256": sha256_file(cdir / "INPUT.swn"),
            "inputs": [
                {
                    "name": nm,
                    "src": f"tests/cases/{cname}/{nm}",
                    "sha256": sha256_file(cdir / nm),
                }
                for nm in in_names
            ],
            "bit_preserving_outputs": ["swg_final.hot"],
            "volatile_outputs": ["PRINT", "swaninit", "norm_end", "Errfile"],
            "timeout_s": 120,
        }
        write_text(cj, json.dumps(manifest, indent=1) + "\n")

    print("Generated 3 decks under tests/cases/: m5_qcm_iqcm1, m5_qcm_iqcm2, m5_qcm_gen4")


if __name__ == "__main__":
    main()
