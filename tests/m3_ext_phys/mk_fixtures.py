#!/usr/bin/env python3
"""Deterministic generator for the 10 compact SWAN 41.51 fixture decks + case.json manifests of lane m3-ext-phys-pack.

Decks created under tests/cases/:
  1. m3_ext_wind_komen       (IWIND=3 Snyder/Komen + SWIND0 AGROW + IWCAP=1 Komen)
  2. m3_ext_wind_janssen     (IWIND=4 Janssen WAM4 iterative z0/tau_w + IWCAP=2 Janssen)
  3. m3_ext_wind_yan         (IWIND=5 standard Yan + IWCAP=1 Komen)
  4. m3_ext_wcap_westhuysen  (IWIND=5 Westhuysen-Yan + IWCAP=7 Alves-Banner/Westhuysen)
  5. m3_ext_surf_salmon      (ISURF=6 Salmon/BKD + IDISRF=1 KTETA)
  6. m3_ext_surf_nelson      (variant: ISURF=2 Nelson 1987 slope-dependent breaking)
  7. m3_ext_surf_ruessink    (variant: ISURF=3 Ruessink et al. 2003 kp*d breaking)
  8. m3_ext_quad_semi        (IQUAD=1 semi-implicit DIA SWSNL1)
  9. m3_ext_quad3            (variant: IQUAD=3 explicit full-circle DIA SWSNL3 + FILNL3)
 10. m3_ext_triad_spb        (ITRIAD=2 SPB Becq-Girard + ITRF=2 Madsen-Sorensen over shoaling bar)
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.lib import swg_evidence as ev  # noqa: E402


def write_grid(path: Path, rows: list[list[float]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="ascii", newline="\n") as f:
        for row in rows:
            f.write(" ".join(f"{v:.3f}" for v in row) + "\n")


def write_wind(path: Path, wx: list[list[float]], wy: list[list[float]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="ascii", newline="\n") as f:
        for row in wx:
            f.write(" ".join(f"{v:.3f}" for v in row) + "\n")
        for row in wy:
            f.write(" ".join(f"{v:.3f}" for v in row) + "\n")


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="ascii", newline="\n")


def write_case_manifest(
    case_name: str,
    title: str,
    inputs: list[tuple[str, str]],
    out_prefix: str,
    branches: list[str],
) -> None:
    cdir = ROOT / "tests" / "cases" / case_name
    deck_path = cdir / "INPUT.swn"
    mpath = cdir / "case.json"
    existing = ev.load_strict(mpath) if mpath.exists() else {}

    input_entries = []
    for name, rel_src in inputs:
        src_p = ROOT / rel_src
        input_entries.append({
            "name": name,
            "src": rel_src,
            "sha256": ev.sha256_file(src_p),
        })

    manifest: dict[str, object] = {
        "case": case_name,
        "title": title,
        "kind": "structured",
        "source": "lane m3-ext-phys-pack synthetic deck (tests/m3_ext_phys/mk_fixtures.py): analytic bathymetry/forcing",
        "deck": "INPUT.swn",
        "deck_sha256": ev.sha256_file(deck_path),
        "deck_origin": {
            "path": "tests/m3_ext_phys/mk_fixtures.py",
            "sha256": ev.sha256_file(Path(__file__).resolve()),
            "changes": [
                "generated; HOTFILE 'swg_final.hot' UNFORMATTED after COMPUTE (bit-preserving output)",
            ],
        },
        "inputs": input_entries,
        "bit_preserving_outputs": [
            "swg_final.hot",
            f"{out_prefix}.mat",
            f"{out_prefix}.tab",
            f"{out_prefix}.spc",
        ],
        "volatile_outputs": [
            "PRINT",
            "swaninit",
            "norm_end",
            "Errfile",
        ],
        "timeout_s": 120,
        "m3_ext_phys": {
            "branches_targeted": branches,
        },
    }
    for k in (
        "grid",
        "effective_options",
        "flags",
        "iteration_option_switch",
        "iterations",
        "accuracy_log_last",
        "reference",
    ):
        if k in existing:
            manifest[k] = existing[k]

    ev.atomic_dump_json(manifest, mpath, indent=1)


def main() -> None:
    cases = ROOT / "tests" / "cases"

    # 1. m3_ext_wind_komen: 20x15 grid (1000 m), calm strip + wind fetch, GEN3 KOMEN AGROW
    cdir = cases / "m3_ext_wind_komen"
    mxc, myc = 20, 15
    bot = [[30.0 - 0.5 * ix for ix in range(mxc + 1)] for _ in range(myc + 1)]
    wx = [[0.0 if ix < 3 else 13.523 for ix in range(mxc + 1)] for _ in range(myc + 1)]
    wy = [[0.0 if ix < 3 else 3.623 for ix in range(mxc + 1)] for _ in range(myc + 1)]
    write_grid(cdir / "m3_ext_wind_komen.bot", bot)
    write_wind(cdir / "m3_ext_wind_komen.wnd", wx, wy)
    write_text(
        cdir / "INPUT.swn",
        """PROJ 'ext_komen' 'M3'
$ lane m3-ext-phys-pack: IWIND=3 (Snyder/Komen) + SWIND0 (AGROW) + IWCAP=1 (Komen)
$
CGRID 0. 0. 0. 20000. 15000. 20 15 CIRCLE 36 0.05 1.0 31
INPGRID BOTTOM 0. 0. 0. 20 15 1000. 1000.
READINP BOTTOM 1. 'm3_ext_wind_komen.bot' 3 0 FREE
INPGRID WIND 0. 0. 0. 20 15 1000. 1000.
READINP WIND 1. 'm3_ext_wind_komen.wnd' 3 0 FREE
GEN3 KOMEN 2.36E-5 3.02E-3 DRAG WU AGROW 0.0015
BREAKING CONSTANT 1.0 0.73
NUM STOPC 0.005 0.01 0.005 99.5 STAT 15
POINTS 'P' 2000 7500 6000 7500 12000 7500 18000 7500 18000 3000
BLOCK 'COMPGRID' NOHEAD 'm3_ext_wind_komen.mat' LAYOUT 3 XP YP DEP HS TM01 RTP DIR DSPR WIND GENWIND DISWCAP
TABLE 'P' HEAD 'm3_ext_wind_komen.tab' XP YP DEP HS TM01 RTP TPS DIR DSPR WIND GENWIND DISWCAP
SPEC 'P' SPEC2D 'm3_ext_wind_komen.spc'
COMPUTE
HOTFILE 'swg_final.hot' UNFORMATTED
STOP
""",
    )
    write_case_manifest(
        "m3_ext_wind_komen",
        "IWIND=3 Snyder/Komen + SWIND0 AGROW linear growth + IWCAP=1 Komen on 20x15 fetch grid",
        [
            ("m3_ext_wind_komen.bot", "tests/cases/m3_ext_wind_komen/m3_ext_wind_komen.bot"),
            ("m3_ext_wind_komen.wnd", "tests/cases/m3_ext_wind_komen/m3_ext_wind_komen.wnd"),
        ],
        "m3_ext_wind_komen",
        ["SWIND0 AGROW", "SWIND3 Snyder/Komen", "SWCAP IWCAP=1 Komen"],
    )

    # 2. m3_ext_wind_janssen: 20x15 grid (1000 m), GEN3 JANSSEN (SWIND4 iterative z0/tau_w + IWCAP=2)
    cdir = cases / "m3_ext_wind_janssen"
    bot = [[40.0 - 0.5 * ix for ix in range(mxc + 1)] for _ in range(myc + 1)]
    wx = [[14.095 for _ in range(mxc + 1)] for _ in range(myc + 1)]
    wy = [[5.130 for _ in range(mxc + 1)] for _ in range(myc + 1)]
    write_grid(cdir / "m3_ext_wind_janssen.bot", bot)
    write_wind(cdir / "m3_ext_wind_janssen.wnd", wx, wy)
    write_text(
        cdir / "INPUT.swn",
        """PROJ 'ext_janss' 'M3'
$ lane m3-ext-phys-pack: IWIND=4 (Janssen WAM4 iterative z0/tau_w/u*) + IWCAP=2 (Janssen)
$
CGRID 0. 0. 0. 20000. 15000. 20 15 CIRCLE 36 0.05 1.0 31
INPGRID BOTTOM 0. 0. 0. 20 15 1000. 1000.
READINP BOTTOM 1. 'm3_ext_wind_janssen.bot' 3 0 FREE
INPGRID WIND 0. 0. 0. 20 15 1000. 1000.
READINP WIND 1. 'm3_ext_wind_janssen.wnd' 3 0 FREE
BOUND SHAPESPEC JONSWAP 3.3 PEAK DSPR DEGREES
BOUNDSPEC SIDE W CCW CONSTANT PAR 0.8 6.0 20. 25.
GEN3 JANSSEN 4.5 0.5 DRAG WU AGROW 0.0015
BREAKING CONSTANT 1.0 0.73
NUM STOPC 0.005 0.01 0.005 99.5 STAT 15
POINTS 'P' 2000 7500 6000 7500 12000 7500 18000 7500 18000 3000
BLOCK 'COMPGRID' NOHEAD 'm3_ext_wind_janssen.mat' LAYOUT 3 XP YP DEP HS TM01 RTP DIR DSPR WIND GENWIND DISWCAP
TABLE 'P' HEAD 'm3_ext_wind_janssen.tab' XP YP DEP HS TM01 RTP TPS DIR DSPR WIND GENWIND DISWCAP
SPEC 'P' SPEC2D 'm3_ext_wind_janssen.spc'
COMPUTE
HOTFILE 'swg_final.hot' UNFORMATTED
STOP
""",
    )
    write_case_manifest(
        "m3_ext_wind_janssen",
        "IWIND=4 Janssen WAM4 iterative z0/tau_w/u* + SWIND0 AGROW + IWCAP=2 Janssen",
        [
            ("m3_ext_wind_janssen.bot", "tests/cases/m3_ext_wind_janssen/m3_ext_wind_janssen.bot"),
            ("m3_ext_wind_janssen.wnd", "tests/cases/m3_ext_wind_janssen/m3_ext_wind_janssen.wnd"),
        ],
        "m3_ext_wind_janssen",
        ["SWIND4 Janssen init+iter", "SWIND0 AGROW", "SWCAP IWCAP=2 Janssen"],
    )

    # 3. m3_ext_wind_yan: 20x15 grid (1000 m), GEN3 YAN + WCAP KOMEN (non-WESTH Yan coeffs)
    cdir = cases / "m3_ext_wind_yan"
    bot = [[35.0 - 0.5 * ix for ix in range(mxc + 1)] for _ in range(myc + 1)]
    wx = [[13.787 for _ in range(mxc + 1)] for _ in range(myc + 1)]
    wy = [[2.431 for _ in range(mxc + 1)] for _ in range(myc + 1)]
    write_grid(cdir / "m3_ext_wind_yan.bot", bot)
    write_wind(cdir / "m3_ext_wind_yan.wnd", wx, wy)
    write_text(
        cdir / "INPUT.swn",
        """PROJ 'ext_yan' 'M3'
$ lane m3-ext-phys-pack: IWIND=5 (standard Yan 1987, IWCAP!=7) + IWCAP=1 (Komen)
$
CGRID 0. 0. 0. 20000. 15000. 20 15 CIRCLE 36 0.05 1.0 31
INPGRID BOTTOM 0. 0. 0. 20 15 1000. 1000.
READINP BOTTOM 1. 'm3_ext_wind_yan.bot' 3 0 FREE
INPGRID WIND 0. 0. 0. 20 15 1000. 1000.
READINP WIND 1. 'm3_ext_wind_yan.wnd' 3 0 FREE
BOUND SHAPESPEC JONSWAP 3.3 PEAK DSPR DEGREES
BOUNDSPEC SIDE W CCW CONSTANT PAR 0.6 5.5 10. 25.
GEN3 YAN DRAG WU
WCAP KOMEN 2.36E-5 3.02E-3 2.0 1.0 1.0
OFF QUAD
BREAKING CONSTANT 1.0 0.73
NUM STOPC 0.005 0.01 0.005 99.5 STAT 15
POINTS 'P' 2000 7500 6000 7500 12000 7500 18000 7500 18000 3000
BLOCK 'COMPGRID' NOHEAD 'm3_ext_wind_yan.mat' LAYOUT 3 XP YP DEP HS TM01 RTP DIR DSPR WIND GENWIND DISWCAP
TABLE 'P' HEAD 'm3_ext_wind_yan.tab' XP YP DEP HS TM01 RTP TPS DIR DSPR WIND GENWIND DISWCAP
SPEC 'P' SPEC2D 'm3_ext_wind_yan.spc'
COMPUTE
HOTFILE 'swg_final.hot' UNFORMATTED
STOP
""",
    )
    write_case_manifest(
        "m3_ext_wind_yan",
        "IWIND=5 standard Yan (1987, IWCAP!=7) + IWCAP=1 Komen",
        [
            ("m3_ext_wind_yan.bot", "tests/cases/m3_ext_wind_yan/m3_ext_wind_yan.bot"),
            ("m3_ext_wind_yan.wnd", "tests/cases/m3_ext_wind_yan/m3_ext_wind_yan.wnd"),
        ],
        "m3_ext_wind_yan",
        ["SWIND5 Yan std", "SWCAP IWCAP=1 Komen"],
    )

    # 4. m3_ext_wcap_westhuysen: 20x15 grid (1000 m), GEN3 WESTH (IWCAP=7 live Westhuysen + IWIND=5)
    cdir = cases / "m3_ext_wcap_westhuysen"
    bot = [[30.0 - 0.9 * ix for ix in range(mxc + 1)] for _ in range(myc + 1)]
    wx = [[15.455 for _ in range(mxc + 1)] for _ in range(myc + 1)]
    wy = [[4.141 for _ in range(mxc + 1)] for _ in range(myc + 1)]
    write_grid(cdir / "m3_ext_wcap_westhuysen.bot", bot)
    write_wind(cdir / "m3_ext_wcap_westhuysen.wnd", wx, wy)
    write_text(
        cdir / "INPUT.swn",
        """PROJ 'ext_westh' 'M3'
$ lane m3-ext-phys-pack: IWCAP=7 (Alves & Banner / van der Westhuysen) + IWIND=5 (adapted Yan)
$
CGRID 0. 0. 0. 20000. 15000. 20 15 CIRCLE 36 0.05 1.0 31
INPGRID BOTTOM 0. 0. 0. 20 15 1000. 1000.
READINP BOTTOM 1. 'm3_ext_wcap_westhuysen.bot' 3 0 FREE
INPGRID WIND 0. 0. 0. 20 15 1000. 1000.
READINP WIND 1. 'm3_ext_wcap_westhuysen.wnd' 3 0 FREE
BOUND SHAPESPEC JONSWAP 3.3 PEAK DSPR DEGREES
BOUNDSPEC SIDE W CCW CONSTANT PAR 1.2 7.0 15. 20.
GEN3 WESTH 5.0E-5 1.75E-3 DRAG WU
OFF QUAD
BREAKING CONSTANT 1.0 0.73
NUM STOPC 0.005 0.01 0.005 99.5 STAT 15
POINTS 'P' 2000 7500 6000 7500 12000 7500 18000 7500 18000 3000
BLOCK 'COMPGRID' NOHEAD 'm3_ext_wcap_westhuysen.mat' LAYOUT 3 XP YP DEP HS TM01 RTP DIR DSPR WIND GENWIND DISWCAP
TABLE 'P' HEAD 'm3_ext_wcap_westhuysen.tab' XP YP DEP HS TM01 RTP TPS DIR DSPR WIND GENWIND DISWCAP
SPEC 'P' SPEC2D 'm3_ext_wcap_westhuysen.spc'
COMPUTE
HOTFILE 'swg_final.hot' UNFORMATTED
STOP
""",
    )
    write_case_manifest(
        "m3_ext_wcap_westhuysen",
        "IWCAP=7 Alves-Banner/Westhuysen saturation breaking + IWIND=5 adapted Yan",
        [
            ("m3_ext_wcap_westhuysen.bot", "tests/cases/m3_ext_wcap_westhuysen/m3_ext_wcap_westhuysen.bot"),
            ("m3_ext_wcap_westhuysen.wnd", "tests/cases/m3_ext_wcap_westhuysen/m3_ext_wcap_westhuysen.wnd"),
        ],
        "m3_ext_wcap_westhuysen",
        ["SWCAP IWCAP=7 Westhuysen", "SWIND5 Yan westh"],
    )

    # 5. m3_ext_surf_salmon + 6. m3_ext_surf_nelson + 7. m3_ext_surf_ruessink (shared barred surf bathymetry)
    cdir = cases / "m3_ext_surf_salmon"
    smxc, smyc = 40, 20
    bot = []
    for iy in range(smyc + 1):
        y = iy * 50.0
        row = []
        for ix in range(smxc + 1):
            x = ix * 50.0
            d_base = 12.0 - 11.2 * (x / 2000.0)
            bar = 1.6 * math.exp(-((x - 1100.0) / 180.0) ** 2) * (1.0 + 0.15 * math.cos(2.0 * math.pi * y / 1000.0))
            row.append(max(0.6, d_base - bar))
        bot.append(row)
    write_grid(cdir / "m3_ext_surf_salmon.bot", bot)
    write_text(
        cdir / "INPUT.swn",
        """PROJ 'ext_bkd' 'M3'
$ lane m3-ext-phys-pack: ISURF=6 (Salmon & Holthuijsen 2015 BKD) + auto IDISRF=1 (KTETA)
$
CGRID 0. 0. 0. 2000. 1000. 40 20 CIRCLE 36 0.05 1.0 31
INPGRID BOTTOM 0. 0. 0. 40 20 50. 50.
READINP BOTTOM 1. 'm3_ext_surf_salmon.bot' 3 0 FREE
BOUND SHAPESPEC JONSWAP 3.3 PEAK DSPR DEGREES
BOUNDSPEC SIDE W CCW CONSTANT PAR 2.2 10.0 10. 25.
SET MAXERR 3
OFF WCAP
OFF QUAD
BREAKING BKD 1.0 0.54 7.59 -8.06 8.09
FRICTION JONSWAP CONSTANT 0.038
NUM STOPC 0.005 0.01 0.005 99.5 STAT 15
POINTS 'P' 250 500 750 500 1100 500 1400 500 1750 500 1750 250
BLOCK 'COMPGRID' NOHEAD 'm3_ext_surf_salmon.mat' LAYOUT 3 XP YP DEP HS TM01 RTP TPS DIR DSPR QB DISSURF UBOT DISBOT
TABLE 'P' HEAD 'm3_ext_surf_salmon.tab' XP YP DEP HS TM01 RTP TPS DIR DSPR QB DISSURF UBOT DISBOT
SPEC 'P' SPEC2D 'm3_ext_surf_salmon.spc'
COMPUTE
HOTFILE 'swg_final.hot' UNFORMATTED
STOP
""",
    )
    write_case_manifest(
        "m3_ext_surf_salmon",
        "ISURF=6 Salmon & Holthuijsen (2015) BKD breaking + auto IDISRF=1 KTETA on barred surf zone",
        [("m3_ext_surf_salmon.bot", "tests/cases/m3_ext_surf_salmon/m3_ext_surf_salmon.bot")],
        "m3_ext_surf_salmon",
        ["BRKPAR ISURF=6 BKD", "BRKPAR IDISRF=1 KTETA", "FRABRE/SSURF"],
    )

    # 6. m3_ext_surf_nelson (variant: ISURF=2 Nelson 1987 slope-dependent gamma)
    cdir_nel = cases / "m3_ext_surf_nelson"
    write_text(
        cdir_nel / "INPUT.swn",
        """PROJ 'ext_nel' 'M3'
$ lane m3-ext-phys-pack variant: ISURF=2 (Nelson 1987 slope-dependent gamma)
$
CGRID 0. 0. 0. 2000. 1000. 40 20 CIRCLE 36 0.05 1.0 31
INPGRID BOTTOM 0. 0. 0. 40 20 50. 50.
READINP BOTTOM 1. 'm3_ext_surf_salmon.bot' 3 0 FREE
BOUND SHAPESPEC JONSWAP 3.3 PEAK DSPR DEGREES
BOUNDSPEC SIDE W CCW CONSTANT PAR 2.2 10.0 10. 25.
SET MAXERR 3
OFF WCAP
OFF QUAD
BREAKING NEL 1.5 0.55 0.81 0.73 0.88 0.012
FRICTION JONSWAP CONSTANT 0.038
NUM STOPC 0.005 0.01 0.005 99.5 STAT 15
POINTS 'P' 250 500 750 500 1100 500 1400 500 1750 500 1750 250
BLOCK 'COMPGRID' NOHEAD 'm3_ext_surf_nelson.mat' LAYOUT 3 XP YP DEP HS TM01 RTP TPS DIR DSPR QB DISSURF UBOT DISBOT
TABLE 'P' HEAD 'm3_ext_surf_nelson.tab' XP YP DEP HS TM01 RTP TPS DIR DSPR QB DISSURF UBOT DISBOT
SPEC 'P' SPEC2D 'm3_ext_surf_nelson.spc'
COMPUTE
HOTFILE 'swg_final.hot' UNFORMATTED
STOP
""",
    )
    write_case_manifest(
        "m3_ext_surf_nelson",
        "ISURF=2 Nelson (1987) slope-dependent breaking (+/- slope over barred beach)",
        [("m3_ext_surf_salmon.bot", "tests/cases/m3_ext_surf_salmon/m3_ext_surf_salmon.bot")],
        "m3_ext_surf_nelson",
        ["BRKPAR ISURF=2 Nelson +/-slope", "FRABRE/SSURF"],
    )

    # 7. m3_ext_surf_ruessink (variant: ISURF=3 Ruessink et al. 2003 kp*d gamma)
    cdir_rue = cases / "m3_ext_surf_ruessink"
    write_text(
        cdir_rue / "INPUT.swn",
        """PROJ 'ext_rue' 'M3'
$ lane m3-ext-phys-pack variant: ISURF=3 (Ruessink et al. 2003 kp*d gamma)
$
CGRID 0. 0. 0. 2000. 1000. 40 20 CIRCLE 36 0.05 1.0 31
INPGRID BOTTOM 0. 0. 0. 40 20 50. 50.
READINP BOTTOM 1. 'm3_ext_surf_salmon.bot' 3 0 FREE
BOUND SHAPESPEC JONSWAP 3.3 PEAK DSPR DEGREES
BOUNDSPEC SIDE W CCW CONSTANT PAR 2.2 10.0 10. 25.
SET MAXERR 3
OFF WCAP
OFF QUAD
BREAKING RUE 1.0 0.76 0.29
FRICTION JONSWAP CONSTANT 0.038
NUM STOPC 0.005 0.01 0.005 99.5 STAT 15
POINTS 'P' 250 500 750 500 1100 500 1400 500 1750 500 1750 250
BLOCK 'COMPGRID' NOHEAD 'm3_ext_surf_ruessink.mat' LAYOUT 3 XP YP DEP HS TM01 RTP TPS DIR DSPR QB DISSURF UBOT DISBOT
TABLE 'P' HEAD 'm3_ext_surf_ruessink.tab' XP YP DEP HS TM01 RTP TPS DIR DSPR QB DISSURF UBOT DISBOT
SPEC 'P' SPEC2D 'm3_ext_surf_ruessink.spc'
COMPUTE
HOTFILE 'swg_final.hot' UNFORMATTED
STOP
""",
    )
    write_case_manifest(
        "m3_ext_surf_ruessink",
        "ISURF=3 Ruessink et al. (2003) kp*d variable breaker index on barred surf zone",
        [("m3_ext_surf_salmon.bot", "tests/cases/m3_ext_surf_salmon/m3_ext_surf_salmon.bot")],
        "m3_ext_surf_ruessink",
        ["BRKPAR ISURF=3 Ruessink", "FRABRE/SSURF"],
    )

    # 8. m3_ext_quad_semi + 9. m3_ext_quad3: 20x15 grid (1000 m), IQUAD=1 (SWSNL1) & IQUAD=3 (SWSNL3+FILNL3)
    cdir = cases / "m3_ext_quad_semi"
    bot = [[30.0 - 1.0 * ix for ix in range(mxc + 1)] for _ in range(myc + 1)]
    wx = [[13.787 for _ in range(mxc + 1)] for _ in range(myc + 1)]
    wy = [[2.431 for _ in range(mxc + 1)] for _ in range(myc + 1)]
    write_grid(cdir / "m3_ext_quad_semi.bot", bot)
    write_wind(cdir / "m3_ext_quad_semi.wnd", wx, wy)
    write_text(
        cdir / "INPUT.swn",
        """PROJ 'ext_quad1' 'M3'
$ lane m3-ext-phys-pack: IQUAD=1 (SWSNL1 semi-implicit DIA with Jacobian DSNL/PI3)
$
CGRID 0. 0. 0. 20000. 15000. 20 15 CIRCLE 36 0.05 1.0 31
INPGRID BOTTOM 0. 0. 0. 20 15 1000. 1000.
READINP BOTTOM 1. 'm3_ext_quad_semi.bot' 3 0 FREE
INPGRID WIND 0. 0. 0. 20 15 1000. 1000.
READINP WIND 1. 'm3_ext_quad_semi.wnd' 3 0 FREE
BOUND SHAPESPEC JONSWAP 3.3 PEAK DSPR DEGREES
BOUNDSPEC SIDE W CCW CONSTANT PAR 1.5 8.0 10. 25.
GEN3 KOMEN 2.36E-5 3.02E-3 DRAG WU
QUAD 1 0.25 3.0E7 5.5 0.833 -1.25
BREAKING CONSTANT 1.0 0.73
NUM STOPC 0.005 0.01 0.005 99.5 STAT 15
POINTS 'P' 2000 7500 6000 7500 12000 7500 18000 7500 18000 3000
BLOCK 'COMPGRID' NOHEAD 'm3_ext_quad_semi.mat' LAYOUT 3 XP YP DEP HS TM01 RTP DIR DSPR REDQUAD
TABLE 'P' HEAD 'm3_ext_quad_semi.tab' XP YP DEP HS TM01 RTP TPS DIR DSPR REDQUAD
SPEC 'P' SPEC2D 'm3_ext_quad_semi.spc'
COMPUTE
HOTFILE 'swg_final.hot' UNFORMATTED
STOP
""",
    )
    write_case_manifest(
        "m3_ext_quad_semi",
        "IQUAD=1 semi-implicit DIA (SWSNL1 with Jacobian DSNL/PI3)",
        [
            ("m3_ext_quad_semi.bot", "tests/cases/m3_ext_quad_semi/m3_ext_quad_semi.bot"),
            ("m3_ext_quad_semi.wnd", "tests/cases/m3_ext_quad_semi/m3_ext_quad_semi.wnd"),
        ],
        "m3_ext_quad_semi",
        ["SWSNL1 IQUAD=1 sector+Jacobian"],
    )

    cdir_q3 = cases / "m3_ext_quad3"
    write_text(
        cdir_q3 / "INPUT.swn",
        """PROJ 'ext_quad3' 'M3'
$ lane m3-ext-phys-pack variant: IQUAD=3 (SWSNL3 full-circle explicit DIA + FILNL3)
$
CGRID 0. 0. 0. 20000. 15000. 20 15 CIRCLE 36 0.05 1.0 31
INPGRID BOTTOM 0. 0. 0. 20 15 1000. 1000.
READINP BOTTOM 1. 'm3_ext_quad_semi.bot' 3 0 FREE
INPGRID WIND 0. 0. 0. 20 15 1000. 1000.
READINP WIND 1. 'm3_ext_quad_semi.wnd' 3 0 FREE
BOUND SHAPESPEC JONSWAP 3.3 PEAK DSPR DEGREES
BOUNDSPEC SIDE W CCW CONSTANT PAR 1.5 8.0 10. 25.
GEN3 KOMEN 2.36E-5 3.02E-3 DRAG WU
QUAD 3 0.25 3.0E7 5.5 0.833 -1.25
BREAKING CONSTANT 1.0 0.73
NUM STOPC 0.005 0.01 0.005 99.5 STAT 15
POINTS 'P' 2000 7500 6000 7500 12000 7500 18000 7500 18000 3000
BLOCK 'COMPGRID' NOHEAD 'm3_ext_quad3.mat' LAYOUT 3 XP YP DEP HS TM01 RTP DIR DSPR REDQUAD
TABLE 'P' HEAD 'm3_ext_quad3.tab' XP YP DEP HS TM01 RTP TPS DIR DSPR REDQUAD
SPEC 'P' SPEC2D 'm3_ext_quad3.spc'
COMPUTE
HOTFILE 'swg_final.hot' UNFORMATTED
STOP
""",
    )
    write_case_manifest(
        "m3_ext_quad3",
        "IQUAD=3 full-circle explicit DIA (SWSNL3 + FILNL3)",
        [
            ("m3_ext_quad_semi.bot", "tests/cases/m3_ext_quad_semi/m3_ext_quad_semi.bot"),
            ("m3_ext_quad_semi.wnd", "tests/cases/m3_ext_quad_semi/m3_ext_quad_semi.wnd"),
        ],
        "m3_ext_quad3",
        ["SWSNL3 IQUAD=3 MEMNL4", "FILNL3"],
    )

    # 10. m3_ext_triad_spb: 25x15 grid (40 m), MSC=25, submerged shoaling bar exercising ITRIAD=2 SPB
    cdir = cases / "m3_ext_triad_spb"
    tmxc, tmyc = 25, 15
    bot = []
    for _ in range(tmyc + 1):
        row = []
        for ix in range(tmxc + 1):
            x = ix * 40.0
            bar = 6.4 * math.exp(-((x - 520.0) / 160.0) ** 2)
            slope = 3.5 * (x / 1000.0)
            row.append(max(1.5, 8.0 - 0.5 * slope - bar))
        bot.append(row)
    write_grid(cdir / "m3_ext_triad_spb.bot", bot)
    write_text(
        cdir / "INPUT.swn",
        """PROJ 'ext_spb' 'M3'
$ lane m3-ext-phys-pack: ITRIAD=2 (SPB Becq-Girard 1999) + ITRF=2 (Madsen-Sorensen) over submerged bar
$
CGRID 0. 0. 0. 1000. 600. 25 15 CIRCLE 36 0.05 1.0 25
INPGRID BOTTOM 0. 0. 0. 25 15 40. 40.
READINP BOTTOM 1. 'm3_ext_triad_spb.bot' 3 0 FREE
BOUND SHAPESPEC JONSWAP 3.3 PEAK DSPR DEGREES
BOUNDSPEC SIDE W CCW CONSTANT PAR 1.2 11.0 0. 15.
SET MAXERR 3
OFF WCAP
OFF QUAD
BREAKING CONSTANT 1.0 0.73
TRIAD SPB 0.90 0.95 0.0 -1.0
NUM STOPC 0.005 0.01 0.005 99.5 STAT 10
POINTS 'P' 120 300 360 300 520 300 680 300 880 300
BLOCK 'COMPGRID' NOHEAD 'm3_ext_triad_spb.mat' LAYOUT 3 XP YP DEP HS TM01 RTP DIR DSPR QB REDTRIAD
TABLE 'P' HEAD 'm3_ext_triad_spb.tab' XP YP DEP HS TM01 RTP TPS DIR DSPR QB REDTRIAD
SPEC 'P' SPEC2D 'm3_ext_triad_spb.spc'
COMPUTE
HOTFILE 'swg_final.hot' UNFORMATTED
STOP
""",
    )
    write_case_manifest(
        "m3_ext_triad_spb",
        "ITRIAD=2 SPB (Becq-Girard 1999) + ITRF=2 Madsen-Sorensen over submerged shoaling bar",
        [("m3_ext_triad_spb.bot", "tests/cases/m3_ext_triad_spb/m3_ext_triad_spb.bot")],
        "m3_ext_triad_spb",
        ["TCOEF ITRF=2", "FAC3WW SPB", "SWFTIM ITRIAD=2"],
    )
    print("Generated 10 compact m3_ext_* fixture decks and case.json manifests cleanly.")


if __name__ == "__main__":
    main()
