#!/usr/bin/env python3
"""Deterministic generator for the 5 compact SWAN 41.51 fixture decks + case.json manifests of lane stage2-xnl-exact.

Decks created under tests/cases/:
  1. m5_xnl_mdia4  (IQUAD=4: MDIA Hashimoto 1999, 6-component SWSNL4 + FAC4WW + FILNL3)
  2. m5_xnl_exp8   (IQUAD=8: piecewise-constant explicit DIA SWSNL8 + FILNL3)
  3. m5_xnl_wrt51  (IQUAD=51: deep-water XNL/WRT, IQ_QUAD=1, Webb coupling, Q_ADDTAIL)
  4. m5_xnl_wrt52  (IQUAD=52: deep-water XNL/WRT + WAM/HH depth scaling Q_DSCALE, IQ_QUAD=2)
  5. m5_xnl_wrt53  (IQUAD=53: full finite-depth XNL/WRT, IQ_QUAD=3, XC_HH, multi-depth BQF)
"""
from __future__ import annotations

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
    extra_volatile: list[str] | None = None,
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

    volatile = ["PRINT", "swaninit", "norm_end", "Errfile"]
    if extra_volatile:
        volatile.extend(extra_volatile)

    manifest: dict[str, object] = {
        "case": case_name,
        "title": title,
        "kind": "structured",
        "source": "lane stage2-xnl-exact synthetic deck (tests/xnl/mk_fixtures.py): analytic bathymetry/forcing",
        "deck": "INPUT.swn",
        "deck_sha256": ev.sha256_file(deck_path),
        "deck_origin": {
            "path": "tests/xnl/mk_fixtures.py",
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
        "volatile_outputs": volatile,
        "timeout_s": 120,
        "stage2_xnl_exact": {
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

    # 1 & 2. Sloping bathymetry + wind grid (11 x 7 nodes: mxc=10, myc=6, dx=dy=1000m) for IQUAD=4 & IQUAD=8
    bot_dia = []
    wx_dia = []
    wy_dia = []
    for iy in range(7):
        row_b, row_wx, row_wy = [], [], []
        for ix in range(11):
            d = 24.0 - 1.5 * ix + 0.25 * iy
            row_b.append(round(d, 3))
            row_wx.append(round(11.5 + 0.15 * ix, 3))
            row_wy.append(round(2.5 - 0.1 * iy, 3))
        bot_dia.append(row_b)
        wx_dia.append(row_wx)
        wy_dia.append(row_wy)

    write_grid(cases / "m5_xnl_mdia4" / "m5_xnl_dia.bot", bot_dia)
    write_wind(cases / "m5_xnl_mdia4" / "m5_xnl_dia.wnd", wx_dia, wy_dia)

    write_text(
        cases / "m5_xnl_mdia4" / "INPUT.swn",
        "\n".join([
            "PROJ 'xnl_mdia4' 'M5'",
            "$ lane stage2-xnl-exact: IQUAD=4 MDIA (Hashimoto 1999, 6-component SWSNL4 + FAC4WW + FILNL3)",
            "$",
            "CGRID 0. 0. 0. 10000. 6000. 10 6 CIRCLE 24 0.05 1.0 20",
            "INPGRID BOTTOM 0. 0. 0. 10 6 1000. 1000.",
            "READINP BOTTOM 1. 'm5_xnl_dia.bot' 3 0 FREE",
            "INPGRID WIND 0. 0. 0. 10 6 1000. 1000.",
            "READINP WIND 1. 'm5_xnl_dia.wnd' 3 0 FREE",
            "BOUND SHAPESPEC JONSWAP 3.3 PEAK DSPR DEGREES",
            "BOUNDSPEC SIDE W CCW CONSTANT PAR 1.6 7.5 10. 25.",
            "GEN3 KOMEN 2.36E-5 3.02E-3 DRAG WU",
            "QUAD 4",
            "BREAKING CONSTANT 1.0 0.73",
            "NUM STOPC 0.005 0.01 0.005 99.5 STAT 10",
            "POINTS 'P' 2000 3000 5000 3000 8000 3000 8000 1000",
            "BLOCK 'COMPGRID' NOHEAD 'm5_xnl_mdia4.mat' LAYOUT 3 XP YP DEP HS TM01 RTP DIR DSPR REDQUAD",
            "TABLE 'P' HEAD 'm5_xnl_mdia4.tab' XP YP DEP HS TM01 RTP TPS DIR DSPR REDQUAD",
            "SPEC 'P' SPEC2D 'm5_xnl_mdia4.spc'",
            "COMPUTE",
            "HOTFILE 'swg_final.hot' UNFORMATTED",
            "STOP",
            "",
        ]),
    )
    write_case_manifest(
        "m5_xnl_mdia4",
        "IQUAD=4 Multiple DIA (Hashimoto 1999, 6-component SWSNL4 + FILNL3)",
        [
            ("m5_xnl_dia.bot", "tests/cases/m5_xnl_mdia4/m5_xnl_dia.bot"),
            ("m5_xnl_dia.wnd", "tests/cases/m5_xnl_mdia4/m5_xnl_dia.wnd"),
        ],
        "m5_xnl_mdia4",
        ["FAC4WW per-IDIA", "RANGE4 IQUAD=4", "SWSNL4 MDIA 6-component", "FILNL3"],
    )

    write_text(
        cases / "m5_xnl_exp8" / "INPUT.swn",
        "\n".join([
            "PROJ 'xnl_exp8' 'M5'",
            "$ lane stage2-xnl-exact: IQUAD=8 piecewise-constant explicit DIA (SWSNL8 + FILNL3)",
            "$",
            "CGRID 0. 0. 0. 10000. 6000. 10 6 CIRCLE 24 0.05 1.0 20",
            "INPGRID BOTTOM 0. 0. 0. 10 6 1000. 1000.",
            "READINP BOTTOM 1. 'm5_xnl_dia.bot' 3 0 FREE",
            "INPGRID WIND 0. 0. 0. 10 6 1000. 1000.",
            "READINP WIND 1. 'm5_xnl_dia.wnd' 3 0 FREE",
            "BOUND SHAPESPEC JONSWAP 3.3 PEAK DSPR DEGREES",
            "BOUNDSPEC SIDE W CCW CONSTANT PAR 1.6 7.5 10. 25.",
            "GEN3 KOMEN 2.36E-5 3.02E-3 DRAG WU",
            "QUAD 8 0.25 3.0E7 5.5 0.833 -1.25",
            "BREAKING CONSTANT 1.0 0.73",
            "NUM STOPC 0.005 0.01 0.005 99.5 STAT 10",
            "POINTS 'P' 2000 3000 5000 3000 8000 3000 8000 1000",
            "BLOCK 'COMPGRID' NOHEAD 'm5_xnl_exp8.mat' LAYOUT 3 XP YP DEP HS TM01 RTP DIR DSPR REDQUAD",
            "TABLE 'P' HEAD 'm5_xnl_exp8.tab' XP YP DEP HS TM01 RTP TPS DIR DSPR REDQUAD",
            "SPEC 'P' SPEC2D 'm5_xnl_exp8.spc'",
            "COMPUTE",
            "HOTFILE 'swg_final.hot' UNFORMATTED",
            "STOP",
            "",
        ]),
    )
    write_case_manifest(
        "m5_xnl_exp8",
        "IQUAD=8 piecewise-constant explicit DIA (SWSNL8 + FILNL3)",
        [
            ("m5_xnl_dia.bot", "tests/cases/m5_xnl_mdia4/m5_xnl_dia.bot"),
            ("m5_xnl_dia.wnd", "tests/cases/m5_xnl_mdia4/m5_xnl_dia.wnd"),
        ],
        "m5_xnl_exp8",
        ["FAC4WW ISPP/IDPP/ISMM/IDMM", "RANGE4 IQUAD=8", "SWSNL8", "FILNL3"],
    )

    # 3, 4, 5. Compact grids (7 x 5 nodes: mxc=6, myc=4, dx=dy=1000m, MDC=24, MSC=15) for XNL/WRT 51, 52, 53
    wx_xnl, wy_xnl = [], []
    for iy in range(5):
        row_wx, row_wy = [], []
        for ix in range(7):
            row_wx.append(round(12.0 + 0.2 * ix, 3))
            row_wy.append(round(2.0 - 0.15 * iy, 3))
        wx_xnl.append(row_wx)
        wy_xnl.append(row_wy)
    write_wind(cases / "m5_xnl_wrt51" / "m5_xnl_wrt.wnd", wx_xnl, wy_xnl)

    # 3. IQUAD=51 deep water (uniform 50 m)
    bot_51 = [[50.0 for _ in range(7)] for _ in range(5)]
    write_grid(cases / "m5_xnl_wrt51" / "m5_xnl_wrt51.bot", bot_51)
    write_text(
        cases / "m5_xnl_wrt51" / "INPUT.swn",
        "\n".join([
            "PROJ 'xnl_wrt51' 'M5'",
            "$ lane stage2-xnl-exact: IQUAD=51 deep-water XNL/WRT (IQ_QUAD=1, XC_WEBB, Q_ADDTAIL)",
            "$",
            "CGRID 0. 0. 0. 6000. 4000. 6 4 CIRCLE 24 0.06 0.60 14",
            "INPGRID BOTTOM 0. 0. 0. 6 4 1000. 1000.",
            "READINP BOTTOM 1. 'm5_xnl_wrt51.bot' 3 0 FREE",
            "INPGRID WIND 0. 0. 0. 6 4 1000. 1000.",
            "READINP WIND 1. 'm5_xnl_wrt.wnd' 3 0 FREE",
            "BOUND SHAPESPEC JONSWAP 3.3 PEAK DSPR DEGREES",
            "BOUNDSPEC SIDE W CCW CONSTANT PAR 1.8 7.0 10. 25.",
            "GEN3 KOMEN 2.36E-5 3.02E-3 DRAG WU",
            "QUAD 51",
            "BREAKING CONSTANT 1.0 0.73",
            "NUM STOPC 0.005 0.01 0.005 99.5 STAT 4",
            "POINTS 'P' 1000 2000 3000 2000 5000 2000 5000 1000",
            "BLOCK 'COMPGRID' NOHEAD 'm5_xnl_wrt51.mat' LAYOUT 3 XP YP DEP HS TM01 RTP DIR DSPR REDQUAD",
            "TABLE 'P' HEAD 'm5_xnl_wrt51.tab' XP YP DEP HS TM01 RTP TPS DIR DSPR REDQUAD",
            "SPEC 'P' SPEC2D 'm5_xnl_wrt51.spc'",
            "COMPUTE",
            "HOTFILE 'swg_final.hot' UNFORMATTED",
            "STOP",
            "",
        ]),
    )
    write_case_manifest(
        "m5_xnl_wrt51",
        "IQUAD=51 deep-water exact quadruplets XNL/WRT (IQ_QUAD=1, XC_WEBB)",
        [
            ("m5_xnl_wrt51.bot", "tests/cases/m5_xnl_wrt51/m5_xnl_wrt51.bot"),
            ("m5_xnl_wrt.wnd", "tests/cases/m5_xnl_wrt51/m5_xnl_wrt.wnd"),
        ],
        "m5_xnl_wrt51",
        ["XNL_INIT IQ_QUAD=1", "SWINTFXNL", "Q_XNL4V4", "Q_T13V4", "Q_ADDTAIL", "XC_WEBB"],
        extra_volatile=["xnl4v5.log", "xnl4v5.prt", "quad99999.bqf"],
    )

    # 4. IQUAD=52 deep water + WAM/HH depth scaling (sloping 14 m -> 5 m)
    bot_52 = [[round(14.0 - 1.5 * ix, 3) for ix in range(7)] for _ in range(5)]
    write_grid(cases / "m5_xnl_wrt52" / "m5_xnl_wrt52.bot", bot_52)
    write_text(
        cases / "m5_xnl_wrt52" / "INPUT.swn",
        "\n".join([
            "PROJ 'xnl_wrt52' 'M5'",
            "$ lane stage2-xnl-exact: IQUAD=52 deep-water XNL/WRT + WAM depth scaling (IQ_QUAD=2, Q_DSCALE)",
            "$",
            "CGRID 0. 0. 0. 6000. 4000. 6 4 CIRCLE 24 0.06 0.60 14",
            "INPGRID BOTTOM 0. 0. 0. 6 4 1000. 1000.",
            "READINP BOTTOM 1. 'm5_xnl_wrt52.bot' 3 0 FREE",
            "INPGRID WIND 0. 0. 0. 6 4 1000. 1000.",
            "READINP WIND 1. 'm5_xnl_wrt.wnd' 3 0 FREE",
            "BOUND SHAPESPEC JONSWAP 3.3 PEAK DSPR DEGREES",
            "BOUNDSPEC SIDE W CCW CONSTANT PAR 1.5 7.5 10. 25.",
            "GEN3 KOMEN 2.36E-5 3.02E-3 DRAG WU",
            "QUAD 52",
            "BREAKING CONSTANT 1.0 0.73",
            "NUM STOPC 0.005 0.01 0.005 99.5 STAT 4",
            "POINTS 'P' 1000 2000 3000 2000 5000 2000 5000 1000",
            "BLOCK 'COMPGRID' NOHEAD 'm5_xnl_wrt52.mat' LAYOUT 3 XP YP DEP HS TM01 RTP DIR DSPR REDQUAD",
            "TABLE 'P' HEAD 'm5_xnl_wrt52.tab' XP YP DEP HS TM01 RTP TPS DIR DSPR REDQUAD",
            "SPEC 'P' SPEC2D 'm5_xnl_wrt52.spc'",
            "COMPUTE",
            "HOTFILE 'swg_final.hot' UNFORMATTED",
            "STOP",
            "",
        ]),
    )
    write_case_manifest(
        "m5_xnl_wrt52",
        "IQUAD=52 deep-water XNL/WRT + WAM/HH depth scaling (IQ_QUAD=2, Q_DSCALE)",
        [
            ("m5_xnl_wrt52.bot", "tests/cases/m5_xnl_wrt52/m5_xnl_wrt52.bot"),
            ("m5_xnl_wrt.wnd", "tests/cases/m5_xnl_wrt51/m5_xnl_wrt.wnd"),
        ],
        "m5_xnl_wrt52",
        ["XNL_INIT IQ_QUAD=2", "SWINTFXNL", "Q_XNL4V4", "Q_DSCALE", "Q_ADDTAIL", "XC_WEBB"],
        extra_volatile=["xnl4v5.log", "xnl4v5.prt", "quad99999.bqf"],
    )

    # 5. IQUAD=53 full finite-depth XNL/WRT (3 distinct terrace depths: 12.0m, 7.0m, 4.0m -> 3 BQF tables)
    bot_53 = []
    for _ in range(5):
        row = []
        for ix in range(7):
            if ix <= 2:
                row.append(12.0)
            elif ix <= 4:
                row.append(7.0)
            else:
                row.append(4.0)
        bot_53.append(row)
    write_grid(cases / "m5_xnl_wrt53" / "m5_xnl_wrt53.bot", bot_53)
    write_text(
        cases / "m5_xnl_wrt53" / "INPUT.swn",
        "\n".join([
            "PROJ 'xnl_wrt53' 'M5'",
            "$ lane stage2-xnl-exact: IQUAD=53 full finite-depth XNL/WRT (IQ_QUAD=3, IQ_DISP=2, XC_HH)",
            "$",
            "CGRID 0. 0. 0. 6000. 4000. 6 4 CIRCLE 24 0.06 0.60 14",
            "INPGRID BOTTOM 0. 0. 0. 6 4 1000. 1000.",
            "READINP BOTTOM 1. 'm5_xnl_wrt53.bot' 3 0 FREE",
            "INPGRID WIND 0. 0. 0. 6 4 1000. 1000.",
            "READINP WIND 1. 'm5_xnl_wrt.wnd' 3 0 FREE",
            "BOUND SHAPESPEC JONSWAP 3.3 PEAK DSPR DEGREES",
            "BOUNDSPEC SIDE W CCW CONSTANT PAR 1.4 7.5 10. 25.",
            "GEN3 KOMEN 2.36E-5 3.02E-3 DRAG WU",
            "QUAD 53",
            "BREAKING CONSTANT 1.0 0.73",
            "NUM STOPC 0.005 0.01 0.005 99.5 STAT 3",
            "POINTS 'P' 1000 2000 3000 2000 5000 2000 5000 1000",
            "BLOCK 'COMPGRID' NOHEAD 'm5_xnl_wrt53.mat' LAYOUT 3 XP YP DEP HS TM01 RTP DIR DSPR REDQUAD",
            "TABLE 'P' HEAD 'm5_xnl_wrt53.tab' XP YP DEP HS TM01 RTP TPS DIR DSPR REDQUAD",
            "SPEC 'P' SPEC2D 'm5_xnl_wrt53.spc'",
            "COMPUTE",
            "HOTFILE 'swg_final.hot' UNFORMATTED",
            "STOP",
            "",
        ]),
    )
    write_case_manifest(
        "m5_xnl_wrt53",
        "IQUAD=53 full finite-depth exact quadruplets XNL/WRT (IQ_QUAD=3, XC_HH, multi-depth)",
        [
            ("m5_xnl_wrt53.bot", "tests/cases/m5_xnl_wrt53/m5_xnl_wrt53.bot"),
            ("m5_xnl_wrt.wnd", "tests/cases/m5_xnl_wrt51/m5_xnl_wrt.wnd"),
        ],
        "m5_xnl_wrt53",
        ["XNL_INIT IQ_QUAD=3", "Q_CTRGRID multi-depth", "X_DISPER finite-depth", "XC_HH", "SWINTFXNL", "Q_XNL4V4"],
        extra_volatile=["xnl4v5.log", "xnl4v5.prt", "quad00120.bqf", "quad00070.bqf", "quad00040.bqf"],
    )

    print("Generated 5 stage2-xnl-exact decks + manifests under tests/cases/m5_xnl_*")


if __name__ == "__main__":
    main()
