#!/usr/bin/env python3
"""Deterministic generator for the 6 compact SWAN 41.51 fixture decks of lane m5-src-ext-st6 (SP-F).

Decks created under tests/cases/:
  1. m5_st6_full          (IWIND=8 + IWCAP=8 + IDRAG=4 Hwang + SSWELL Ardhuin; companions: Zieger+NEGATINP, Rogers)
  2. m5_st6_drag_ext      (IDRAG=3 Swell drag; companions: IDRAG=2 FIT, IDRAG=5 Fan ST6)
  3. m5_st6_wcap_ext2     (IWCAP=5 Komen+BJ; companions: IWCAP=3 LHIG, IWCAP=4 BJ)
  4. m5_st6_surf_asym     (ISURF=7 Saprykina ASYM + IDISRF=1 DIR + IFRSRF=1 FREQD)
  5. m5_st6_sbot_ripples  (IBOT=5 ripples; companion: IBOT=4 JONSWAP variable directional spread)
  6. m5_st6_triad_lta11   (ITRIAD=11 original LTA group-velocity; companions: IBIPH=2 Saprykina, IBIPH=3 De Wit)
"""
from __future__ import annotations

import math
from pathlib import Path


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


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    cases = root / "tests" / "cases"

    mxc, myc = 20, 15
    bot_deep = [[35.0 - 0.5 * ix for ix in range(mxc + 1)] for _ in range(myc + 1)]
    wx_15 = [[14.489 for _ in range(mxc + 1)] for _ in range(myc + 1)]
    wy_15 = [[3.882 for _ in range(mxc + 1)] for _ in range(myc + 1)]

    # 1. m5_st6_full: ST6 IWIND=8 + IWCAP=8 + IDRAG=4 (Hwang) + SSWELL Ardhuin/Zieger/Rogers
    cdir = cases / "m5_st6_full"
    write_grid(cdir / "m5_st6_full.bot", bot_deep)
    write_wind(cdir / "m5_st6_full.wnd", wx_15, wy_15)
    write_text(
        cdir / "INPUT.swn",
        """PROJ 'st6_full' 'M5'
$ lane m5-src-ext-st6: ST6 IWIND=8 + IWCAP=8 + IDRAG=4 (Hwang) + SSWELL ARDHUIN + AGROW
$
CGRID 0. 0. 0. 20000. 15000. 20 15 CIRCLE 36 0.05 1.0 31
INPGRID BOTTOM 0. 0. 0. 20 15 1000. 1000.
READINP BOTTOM 1. 'm5_st6_full.bot' 3 0 FREE
INPGRID WIND 0. 0. 0. 20 15 1000. 1000.
READINP WIND 1. 'm5_st6_full.wnd' 3 0 FREE
BOUND SHAPESPEC JONSWAP 3.3 PEAK DSPR DEGREES
BOUNDSPEC SIDE W CCW CONSTANT PAR 1.2 7.5 15. 25.
GEN3 ST6 2.8E-6 3.5E-5 4.0 4.0 UP HWANG VECTAU U10P 32.0 AGROW 0.0015
SSWELL ARDHUIN 1.2
NUM STOPC 0.005 0.01 0.005 99.5 STAT 15
POINTS 'P' 2000 7500 6000 7500 12000 7500 18000 7500 18000 3000
BLOCK 'COMPGRID' NOHEAD 'm5_st6_full.mat' LAYOUT 3 XP YP DEP HS TM01 RTP DIR DSPR WIND GENWIND DISWCAP
TABLE 'P' HEAD 'm5_st6_full.tab' XP YP DEP HS TM01 RTP TPS DIR DSPR WIND GENWIND DISWCAP
SPEC 'P' SPEC2D 'm5_st6_full.spc'
COMPUTE
HOTFILE 'swg_final.hot' UNFORMATTED
STOP
""",
    )
    write_text(
        cdir / "INPUT_zieger.swn",
        """PROJ 'st6_zieg' 'M5'
$ lane m5-src-ext-st6 companion: ST6 + SSWELL ZIEGER + NEGATINP 0.04
$
CGRID 0. 0. 0. 20000. 15000. 20 15 CIRCLE 36 0.05 1.0 31
INPGRID BOTTOM 0. 0. 0. 20 15 1000. 1000.
READINP BOTTOM 1. 'm5_st6_full.bot' 3 0 FREE
INPGRID WIND 0. 0. 0. 20 15 1000. 1000.
READINP WIND 1. 'm5_st6_full.wnd' 3 0 FREE
BOUND SHAPESPEC JONSWAP 3.3 PEAK DSPR DEGREES
BOUNDSPEC SIDE W CCW CONSTANT PAR 1.2 7.5 15. 25.
GEN3 ST6 2.8E-6 3.5E-5 4.0 4.0 UP HWANG VECTAU U10P 32.0 AGROW 0.0015
SSWELL ZIEGER 0.00025
NEGATINP 0.04
NUM STOPC 0.005 0.01 0.005 99.5 STAT 15
POINTS 'P' 2000 7500 6000 7500 12000 7500 18000 7500 18000 3000
BLOCK 'COMPGRID' NOHEAD 'm5_st6_zieger.mat' LAYOUT 3 XP YP DEP HS TM01 RTP DIR DSPR WIND GENWIND DISWCAP
TABLE 'P' HEAD 'm5_st6_zieger.tab' XP YP DEP HS TM01 RTP TPS DIR DSPR WIND GENWIND DISWCAP
COMPUTE
HOTFILE 'swg_final.hot' UNFORMATTED
STOP
""",
    )
    write_text(
        cdir / "INPUT_rogers.swn",
        """PROJ 'st6_rog' 'M5'
$ lane m5-src-ext-st6 companion: ST6 + SSWELL ROGERS + DOWN + SCATAU
$
CGRID 0. 0. 0. 20000. 15000. 20 15 CIRCLE 36 0.05 1.0 31
INPGRID BOTTOM 0. 0. 0. 20 15 1000. 1000.
READINP BOTTOM 1. 'm5_st6_full.bot' 3 0 FREE
INPGRID WIND 0. 0. 0. 20 15 1000. 1000.
READINP WIND 1. 'm5_st6_full.wnd' 3 0 FREE
BOUND SHAPESPEC JONSWAP 3.3 PEAK DSPR DEGREES
BOUNDSPEC SIDE W CCW CONSTANT PAR 1.2 7.5 15. 25.
GEN3 ST6 2.8E-6 3.5E-5 4.0 4.0 DOWN HWANG SCATAU TRUE10 AGROW 0.0015
SSWELL ROGERS 1.2 0.004
NUM STOPC 0.005 0.01 0.005 99.5 STAT 15
POINTS 'P' 2000 7500 6000 7500 12000 7500 18000 7500 18000 3000
BLOCK 'COMPGRID' NOHEAD 'm5_st6_rogers.mat' LAYOUT 3 XP YP DEP HS TM01 RTP DIR DSPR WIND GENWIND DISWCAP
TABLE 'P' HEAD 'm5_st6_rogers.tab' XP YP DEP HS TM01 RTP TPS DIR DSPR WIND GENWIND DISWCAP
COMPUTE
HOTFILE 'swg_final.hot' UNFORMATTED
STOP
""",
    )

    # 2. m5_st6_drag_ext: IDRAG=3 (Swell), companions IDRAG=2 (FIT) & IDRAG=5 (Fan)
    cdir = cases / "m5_st6_drag_ext"
    write_grid(cdir / "m5_st6_drag_ext.bot", bot_deep)
    write_wind(cdir / "m5_st6_drag_ext.wnd", wx_15, wy_15)
    write_text(
        cdir / "INPUT.swn",
        """PROJ 'drag_swl' 'M5'
$ lane m5-src-ext-st6: IDRAG=3 (cross-swell directional-spreading drag)
$
CGRID 0. 0. 0. 20000. 15000. 20 15 CIRCLE 36 0.05 1.0 31
INPGRID BOTTOM 0. 0. 0. 20 15 1000. 1000.
READINP BOTTOM 1. 'm5_st6_drag_ext.bot' 3 0 FREE
INPGRID WIND 0. 0. 0. 20 15 1000. 1000.
READINP WIND 1. 'm5_st6_drag_ext.wnd' 3 0 FREE
BOUND SHAPESPEC JONSWAP 3.3 PEAK DSPR DEGREES
BOUNDSPEC SIDE W CCW CONSTANT PAR 1.4 8.0 10. 35.
GEN3 KOMEN 2.36E-5 3.02E-3 DRAG SWELL
NUM STOPC 0.005 0.01 0.005 99.5 STAT 15
POINTS 'P' 2000 7500 6000 7500 12000 7500 18000 7500 18000 3000
BLOCK 'COMPGRID' NOHEAD 'm5_st6_drag_ext.mat' LAYOUT 3 XP YP DEP HS TM01 RTP DIR DSPR WIND GENWIND DISWCAP
TABLE 'P' HEAD 'm5_st6_drag_ext.tab' XP YP DEP HS TM01 RTP TPS DIR DSPR WIND GENWIND DISWCAP
COMPUTE
HOTFILE 'swg_final.hot' UNFORMATTED
STOP
""",
    )
    write_text(
        cdir / "INPUT_fit.swn",
        """PROJ 'drag_fit' 'M5'
$ lane m5-src-ext-st6 companion: IDRAG=2 (Zijlema et al. 2012 FIT)
$
CGRID 0. 0. 0. 20000. 15000. 20 15 CIRCLE 36 0.05 1.0 31
INPGRID BOTTOM 0. 0. 0. 20 15 1000. 1000.
READINP BOTTOM 1. 'm5_st6_drag_ext.bot' 3 0 FREE
INPGRID WIND 0. 0. 0. 20 15 1000. 1000.
READINP WIND 1. 'm5_st6_drag_ext.wnd' 3 0 FREE
BOUND SHAPESPEC JONSWAP 3.3 PEAK DSPR DEGREES
BOUNDSPEC SIDE W CCW CONSTANT PAR 1.4 8.0 10. 35.
GEN3 KOMEN 2.36E-5 3.02E-3 DRAG FIT
NUM STOPC 0.005 0.01 0.005 99.5 STAT 15
POINTS 'P' 2000 7500 6000 7500 12000 7500 18000 7500 18000 3000
TABLE 'P' HEAD 'm5_st6_drag_fit.tab' XP YP DEP HS TM01 RTP TPS DIR DSPR WIND GENWIND DISWCAP
COMPUTE
HOTFILE 'swg_final.hot' UNFORMATTED
STOP
""",
    )
    write_text(
        cdir / "INPUT_fan.swn",
        """PROJ 'drag_fan' 'M5'
$ lane m5-src-ext-st6 companion: IDRAG=5 (Fan et al. 2012) with ST6
$
CGRID 0. 0. 0. 20000. 15000. 20 15 CIRCLE 36 0.05 1.0 31
INPGRID BOTTOM 0. 0. 0. 20 15 1000. 1000.
READINP BOTTOM 1. 'm5_st6_drag_ext.bot' 3 0 FREE
INPGRID WIND 0. 0. 0. 20 15 1000. 1000.
READINP WIND 1. 'm5_st6_drag_ext.wnd' 3 0 FREE
BOUND SHAPESPEC JONSWAP 3.3 PEAK DSPR DEGREES
BOUNDSPEC SIDE W CCW CONSTANT PAR 1.4 8.0 10. 25.
GEN3 ST6 2.8E-6 3.5E-5 4.0 4.0 UP FAN VECTAU U10P 32.0
SSWELL ARDHUIN 1.2
NUM STOPC 0.005 0.01 0.005 99.5 STAT 15
POINTS 'P' 2000 7500 6000 7500 12000 7500 18000 7500 18000 3000
TABLE 'P' HEAD 'm5_st6_drag_fan.tab' XP YP DEP HS TM01 RTP TPS DIR DSPR WIND GENWIND DISWCAP
COMPUTE
HOTFILE 'swg_final.hot' UNFORMATTED
STOP
""",
    )

    # 3. m5_st6_wcap_ext2: IWCAP=5 (KBJ), companions IWCAP=3 (LHIG) & IWCAP=4 (BJ)
    cdir = cases / "m5_st6_wcap_ext2"
    write_grid(cdir / "m5_st6_wcap_ext2.bot", bot_deep)
    write_wind(cdir / "m5_st6_wcap_ext2.wnd", wx_15, wy_15)
    write_text(
        cdir / "INPUT.swn",
        """PROJ 'wcap_kbj' 'M5'
$ lane m5-src-ext-st6: IWCAP=5 (Komen + Battjes-Janssen hybrid)
$
CGRID 0. 0. 0. 20000. 15000. 20 15 CIRCLE 36 0.05 1.0 31
INPGRID BOTTOM 0. 0. 0. 20 15 1000. 1000.
READINP BOTTOM 1. 'm5_st6_wcap_ext2.bot' 3 0 FREE
INPGRID WIND 0. 0. 0. 20 15 1000. 1000.
READINP WIND 1. 'm5_st6_wcap_ext2.wnd' 3 0 FREE
BOUND SHAPESPEC JONSWAP 3.3 PEAK DSPR DEGREES
BOUNDSPEC SIDE W CCW CONSTANT PAR 1.8 6.5 15. 25.
GEN3 KOMEN 2.36E-5 3.02E-3 DRAG WU
WCAP KBJ 0.88 1.0 0.75
NUM STOPC 0.005 0.01 0.005 99.5 STAT 15
POINTS 'P' 2000 7500 6000 7500 12000 7500 18000 7500 18000 3000
BLOCK 'COMPGRID' NOHEAD 'm5_st6_wcap_ext2.mat' LAYOUT 3 XP YP DEP HS TM01 RTP DIR DSPR DISWCAP
TABLE 'P' HEAD 'm5_st6_wcap_ext2.tab' XP YP DEP HS TM01 RTP TPS DIR DSPR DISWCAP
COMPUTE
HOTFILE 'swg_final.hot' UNFORMATTED
STOP
""",
    )
    write_text(
        cdir / "INPUT_lhig.swn",
        """PROJ 'wcap_lh' 'M5'
$ lane m5-src-ext-st6 companion: IWCAP=3 (Longuet-Higgins)
$
CGRID 0. 0. 0. 20000. 15000. 20 15 CIRCLE 36 0.05 1.0 31
INPGRID BOTTOM 0. 0. 0. 20 15 1000. 1000.
READINP BOTTOM 1. 'm5_st6_wcap_ext2.bot' 3 0 FREE
INPGRID WIND 0. 0. 0. 20 15 1000. 1000.
READINP WIND 1. 'm5_st6_wcap_ext2.wnd' 3 0 FREE
BOUND SHAPESPEC JONSWAP 3.3 PEAK DSPR DEGREES
BOUNDSPEC SIDE W CCW CONSTANT PAR 1.8 6.5 15. 25.
GEN3 KOMEN 2.36E-5 3.02E-3 DRAG WU
WCAP LHIG 1.0
NUM STOPC 0.005 0.01 0.005 99.5 STAT 15
POINTS 'P' 2000 7500 6000 7500 12000 7500 18000 7500 18000 3000
TABLE 'P' HEAD 'm5_st6_wcap_lhig.tab' XP YP DEP HS TM01 RTP TPS DIR DSPR DISWCAP
COMPUTE
HOTFILE 'swg_final.hot' UNFORMATTED
STOP
""",
    )
    write_text(
        cdir / "INPUT_bj.swn",
        """PROJ 'wcap_bj' 'M5'
$ lane m5-src-ext-st6 companion: IWCAP=4 (Battjes-Janssen deep-water whitecapping)
$
CGRID 0. 0. 0. 20000. 15000. 20 15 CIRCLE 36 0.05 1.0 31
INPGRID BOTTOM 0. 0. 0. 20 15 1000. 1000.
READINP BOTTOM 1. 'm5_st6_wcap_ext2.bot' 3 0 FREE
INPGRID WIND 0. 0. 0. 20 15 1000. 1000.
READINP WIND 1. 'm5_st6_wcap_ext2.wnd' 3 0 FREE
BOUND SHAPESPEC JONSWAP 3.3 PEAK DSPR DEGREES
BOUNDSPEC SIDE W CCW CONSTANT PAR 1.8 6.5 15. 25.
GEN3 KOMEN 2.36E-5 3.02E-3 DRAG WU
WCAP BJ 0.88 1.0
NUM STOPC 0.005 0.01 0.005 99.5 STAT 15
POINTS 'P' 2000 7500 6000 7500 12000 7500 18000 7500 18000 3000
TABLE 'P' HEAD 'm5_st6_wcap_bj.tab' XP YP DEP HS TM01 RTP TPS DIR DSPR DISWCAP
COMPUTE
HOTFILE 'swg_final.hot' UNFORMATTED
STOP
""",
    )

    # 4. m5_st6_surf_asym: ISURF=7 (Saprykina ASYM) + IDISRF=1 (DIR) + IFRSRF=1 (FREQD)
    cdir = cases / "m5_st6_surf_asym"
    smxc, smyc = 30, 15
    bot_surf = []
    for _ in range(smyc + 1):
        row = []
        for ix in range(smxc + 1):
            x = ix * 50.0
            d_base = 10.0 - 9.0 * (x / 1500.0)
            bar = 1.4 * math.exp(-((x - 850.0) / 160.0) ** 2)
            row.append(max(0.8, d_base - bar))
        bot_surf.append(row)
    write_grid(cdir / "m5_st6_surf_asym.bot", bot_surf)
    write_text(
        cdir / "INPUT.swn",
        """PROJ 'surf_asy' 'M5'
$ lane m5-src-ext-st6: ISURF=7 (Saprykina ASYM) + IDISRF=1 (DIR) + IFRSRF=1 (FREQD)
$
CGRID 0. 0. 0. 1500. 750. 30 15 CIRCLE 36 0.05 1.0 31
INPGRID BOTTOM 0. 0. 0. 30 15 50. 50.
READINP BOTTOM 1. 'm5_st6_surf_asym.bot' 3 0 FREE
BOUND SHAPESPEC JONSWAP 3.3 PEAK DSPR DEGREES
BOUNDSPEC SIDE W CCW CONSTANT PAR 2.0 10.0 10. 25.
OFF WCAP
OFF QUAD
TRIAD LTA 1.0 -1.0 60.0 BIPHASE ELD 0.63
INIT PAR 0.5 7.0 0. 25.
BREAKING ASYM 1.0 0.6 0.8 DIR 12.5 FREQD 2.0 0.0 1000.
FRICTION JONSWAP CONSTANT 0.038
NUM STOPC 0.005 0.01 0.005 99.5 STAT 15
POINTS 'P' 200 375 600 375 850 375 1100 375 1350 375
BLOCK 'COMPGRID' NOHEAD 'm5_st6_surf_asym.mat' LAYOUT 3 XP YP DEP HS TM01 RTP DIR DSPR QB DISSURF
TABLE 'P' HEAD 'm5_st6_surf_asym.tab' XP YP DEP HS TM01 RTP TPS DIR DSPR QB DISSURF
COMPUTE
HOTFILE 'swg_final.hot' UNFORMATTED
STOP
""",
    )

    # 5. m5_st6_sbot_ripples: IBOT=5 (SWAN 41.51 ripples) + companion IBOT=4 (JONSWAP variable)
    cdir = cases / "m5_st6_sbot_ripples"
    bot_rip = [[14.0 - 11.5 * (ix / 30.0) for ix in range(smxc + 1)] for _ in range(smyc + 1)]
    write_grid(cdir / "m5_st6_sbot_ripples.bot", bot_rip)
    write_text(
        cdir / "INPUT.swn",
        """PROJ 'sbot_rip' 'M5'
$ lane m5-src-ext-st6: IBOT=5 (SWAN 41.51 ripples bottom friction)
$
CGRID 0. 0. 0. 1500. 750. 30 15 CIRCLE 36 0.05 1.0 31
INPGRID BOTTOM 0. 0. 0. 30 15 50. 50.
READINP BOTTOM 1. 'm5_st6_sbot_ripples.bot' 3 0 FREE
BOUND SHAPESPEC JONSWAP 3.3 PEAK DSPR DEGREES
BOUNDSPEC SIDE W CCW CONSTANT PAR 1.8 9.0 10. 25.
OFF WCAP
OFF QUAD
FRICTION RIPPLES 2.65 0.0001
NUM STOPC 0.005 0.01 0.005 99.5 STAT 15
POINTS 'P' 200 375 600 375 900 375 1200 375 1400 375
BLOCK 'COMPGRID' NOHEAD 'm5_st6_sbot_ripples.mat' LAYOUT 3 XP YP DEP HS TM01 RTP DIR DSPR UBOT DISBOT
TABLE 'P' HEAD 'm5_st6_sbot_ripples.tab' XP YP DEP HS TM01 RTP TPS DIR DSPR UBOT DISBOT
COMPUTE
HOTFILE 'swg_final.hot' UNFORMATTED
STOP
""",
    )
    write_text(
        cdir / "INPUT_jonvar.swn",
        """PROJ 'sbot_jvr' 'M5'
$ lane m5-src-ext-st6 companion: IBOT=4 (JONSWAP variable directional-spread friction)
$
CGRID 0. 0. 0. 1500. 750. 30 15 CIRCLE 36 0.05 1.0 31
INPGRID BOTTOM 0. 0. 0. 30 15 50. 50.
READINP BOTTOM 1. 'm5_st6_sbot_ripples.bot' 3 0 FREE
BOUND SHAPESPEC JONSWAP 3.3 PEAK DSPR DEGREES
BOUNDSPEC SIDE W CCW CONSTANT PAR 1.8 9.0 10. 25.
OFF WCAP
OFF QUAD
FRICTION JONSWAP VARIABLE 0.038 0.067 10.0 30.0
NUM STOPC 0.005 0.01 0.005 99.5 STAT 15
POINTS 'P' 200 375 600 375 900 375 1200 375 1400 375
TABLE 'P' HEAD 'm5_st6_sbot_jonvar.tab' XP YP DEP HS TM01 RTP TPS DIR DSPR UBOT DISBOT
COMPUTE
HOTFILE 'swg_final.hot' UNFORMATTED
STOP
""",
    )

    # 6. m5_st6_triad_lta11: ITRIAD=11 (original LTA group-velocity) + companions IBIPH=2 (Sapr) & IBIPH=3 (De Wit)
    cdir = cases / "m5_st6_triad_lta11"
    tmxc, tmyc = 25, 15
    bot_bar = []
    for _ in range(tmyc + 1):
        row = []
        for ix in range(tmxc + 1):
            x = ix * 40.0
            bar = 6.2 * math.exp(-((x - 520.0) / 160.0) ** 2)
            row.append(max(1.5, 8.0 - 1.5 * (x / 1000.0) - bar))
        bot_bar.append(row)
    write_grid(cdir / "m5_st6_triad_lta11.bot", bot_bar)
    write_text(
        cdir / "INPUT.swn",
        """PROJ 'tri_l11' 'M5'
$ lane m5-src-ext-st6: ITRIAD=11 (original LTA group-velocity variant)
$
CGRID 0. 0. 0. 1000. 600. 25 15 CIRCLE 36 0.05 1.0 25
INPGRID BOTTOM 0. 0. 0. 25 15 40. 40.
READINP BOTTOM 1. 'm5_st6_triad_lta11.bot' 3 0 FREE
BOUND SHAPESPEC JONSWAP 3.3 PEAK DSPR DEGREES
BOUNDSPEC SIDE W CCW CONSTANT PAR 1.2 11.0 0. 15.
OFF WCAP
OFF QUAD
BREAKING CONSTANT 1.0 0.73
TRIAD ITRIAD=11 TRFAC=0.05 CUTFR=2.5
NUM STOPC 0.005 0.01 0.005 99.5 STAT 12
POINTS 'P' 120 300 360 300 520 300 680 300 880 300
BLOCK 'COMPGRID' NOHEAD 'm5_st6_triad_lta11.mat' LAYOUT 3 XP YP DEP HS TM01 RTP DIR DSPR QB REDTRIAD
TABLE 'P' HEAD 'm5_st6_triad_lta11.tab' XP YP DEP HS TM01 RTP TPS DIR DSPR QB REDTRIAD
COMPUTE
HOTFILE 'swg_final.hot' UNFORMATTED
STOP
""",
    )
    write_text(
        cdir / "INPUT_biph2.swn",
        """PROJ 'tri_bp2' 'M5'
$ lane m5-src-ext-st6 companion: IBIPH=2 (Saprykina et al. 2017 PEREXC)
$
CGRID 0. 0. 0. 1000. 600. 25 15 CIRCLE 36 0.05 1.0 25
INPGRID BOTTOM 0. 0. 0. 25 15 40. 40.
READINP BOTTOM 1. 'm5_st6_triad_lta11.bot' 3 0 FREE
BOUND SHAPESPEC JONSWAP 3.3 PEAK DSPR DEGREES
BOUNDSPEC SIDE W CCW CONSTANT PAR 1.2 11.0 0. 15.
OFF WCAP
OFF QUAD
BREAKING CONSTANT 1.0 0.73
TRIAD LTA 1.0 -1.0 60.0 BIPHASE SAPR 1.0
NUM STOPC 0.005 0.01 0.005 99.5 STAT 12
POINTS 'P' 120 300 360 300 520 300 680 300 880 300
TABLE 'P' HEAD 'm5_st6_biph2.tab' XP YP DEP HS TM01 RTP TPS DIR DSPR QB REDTRIAD
COMPUTE
HOTFILE 'swg_final.hot' UNFORMATTED
STOP
""",
    )
    write_text(
        cdir / "INPUT_biph3.swn",
        """PROJ 'tri_bp3' 'M5'
$ lane m5-src-ext-st6 companion: IBIPH=3 (De Wit 2022 SWBIDW)
$
CGRID 0. 0. 0. 1000. 600. 25 15 CIRCLE 36 0.05 1.0 25
INPGRID BOTTOM 0. 0. 0. 25 15 40. 40.
READINP BOTTOM 1. 'm5_st6_triad_lta11.bot' 3 0 FREE
BOUND SHAPESPEC JONSWAP 3.3 PEAK DSPR DEGREES
BOUNDSPEC SIDE W CCW CONSTANT PAR 1.2 11.0 0. 15.
OFF WCAP
OFF QUAD
BREAKING CONSTANT 1.0 0.73
TRIAD LTA 1.0 -1.0 60.0 BIPHASE WIT 0.0
NUM STOPC 0.005 0.01 0.005 99.5 STAT 12
POINTS 'P' 120 300 360 300 520 300 680 300 880 300
TABLE 'P' HEAD 'm5_st6_biph3.tab' XP YP DEP HS TM01 RTP TPS DIR DSPR QB REDTRIAD
COMPUTE
HOTFILE 'swg_final.hot' UNFORMATTED
STOP
""",
    )
    print("Generated 6 compact m5_st6_* fixture decks (+9 companions) cleanly.")


if __name__ == "__main__":
    main()
