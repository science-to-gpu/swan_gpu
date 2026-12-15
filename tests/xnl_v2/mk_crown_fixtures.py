#!/usr/bin/env python3
"""Deterministic generator for the 14 ADR-0008 Crown-Jewel SWAN 41.51 oracle decks.

Creates compact, fast-running, physically rich decks under tests/cases/m5_xnl_crown_*:
  1.  m5_xnl_crown_fetch51      (MSC=31, MDC=36, IQUAD=51 deep fetch-limited JONSWAP, forced-N)
  2.  m5_xnl_crown_fetch51_free (MSC=31, MDC=36, IQUAD=51 deep fetch-limited JONSWAP, free-stop)
  3.  m5_xnl_crown_dscale52     (MSC=31, MDC=36, IQUAD=52 at d=15 m, WAM Q_DSCALE active)
  4.  m5_xnl_crown_slope53      (IQUAD=53 sloping 0.6-29.5 m, 55 unique 0.1 m depth keys + repeated keys)
  5.  m5_xnl_crown_slope53_perm (companion depth-permuted grid testing first-raw-depth key provenance)
  6.  m5_xnl_crown_emax         (ISURF=1 + IQUAD=51 where SINTGRL EMAX/ETOT rescale fires >0 points)
  7.  m5_xnl_crown_ursell       (ITRIAD=1 + IQUAD=52 where URSELL < PTRIAD(3) flips >0 pass AND >0 skip)
  8.  m5_xnl_crown_wrap         (MSC=31, MDC=36, IQUAD=51, directional peak across theta=0/360 wrap)
  9.  m5_xnl_crown_oned         (MODE STAT ONED + IQUAD=51, tests !ONED Sweep 3/4 exclusion)
  10. m5_xnl_crown_nstat        (MODE NONSTAT TWOD NSTATC=1, 3 steps, IQUAD=51)
  11. m5_xnl_crown_icond4       (warm-start ICOND=4 hotfile continuation, IQUAD=51)
  12. m5_xnl_crown_precor       (GEN3 WESTH IWIND=5 + IQUAD=51, PRECOR iter 1->2 transition)
  13. m5_xnl_crown_slant        (MSC=31, MDC=36, slanting fetch 45 deg wind, IQUAD=51, Mode-2 G2)
  14. m5_xnl_crown_turn90       (MSC=31, MDC=36, 90-deg turning wind cross-sea, IQUAD=51, Mode-2 G2)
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


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="ascii", newline="\n")


def write_case_json(
    case_name: str,
    title: str,
    iquad: int,
    inputs: list[tuple[str, str]],
    outputs: list[str],
    branches: list[str],
    extra: dict[str, object] | None = None,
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
        "iquad": iquad,
        "source": "lane xnl-oracle-gate ADR-0008 crown suite (tests/xnl_v2/mk_crown_fixtures.py)",
        "deck": "INPUT.swn",
        "deck_sha256": ev.sha256_file(deck_path),
        "inputs": input_entries,
        "bit_preserving_outputs": outputs,
        "timeout_s": 120,
        "branches_targeted": branches,
    }
    if extra:
        manifest.update(extra)
    if "reference" in existing:
        manifest["reference"] = existing["reference"]
    ev.atomic_dump_json(manifest, mpath, indent=2)


def main() -> None:
    cases = ROOT / "tests" / "cases"

    # 1. m5_xnl_crown_fetch51 (MSC=31, MDC=36, forced-N STAT 3)
    c = "m5_xnl_crown_fetch51"
    write_grid(cases / c / "bot.dat", [[50.0] * 5 for _ in range(3)])
    write_text(
        cases / c / "INPUT.swn",
        "\n".join([
            "PROJ 'xnlcf51' 'C1'",
            "$ ADR-0008 Crown: MSC=31 MDC=36 deep fetch-limited JONSWAP IQUAD=51 (forced-N)",
            "CGRID 0. 0. 0. 4000. 2000. 4 2 CIRCLE 36 0.04 1.0 30",
            "INPGRID BOTTOM 0. 0. 0. 4 2 1000. 1000.",
            "READINP BOTTOM 1. 'bot.dat' 3 0 FREE",
            "WIND 14.0 15.0",
            "BOUND SHAPESPEC JONSWAP 3.3 PEAK DSPR DEGREES",
            "BOUNDSPEC SIDE W CCW CONSTANT PAR 1.8 7.5 15. 25.",
            "GEN3 KOMEN 2.36E-5 3.02E-3 DRAG WU",
            "QUAD 51",
            "BREAKING CONSTANT 1.0 0.73",
            "NUM STOPC 0.005 0.01 0.005 101. STAT 3",
            "POINTS 'P' 1000 1000 2000 1000 3000 1000",
            f"BLOCK 'COMPGRID' NOHEAD '{c}.mat' LAYOUT 3 XP YP DEP HS TM01 RTP DIR DSPR REDQUAD",
            f"TABLE 'P' HEAD '{c}.tab' XP YP DEP HS TM01 RTP TPS DIR DSPR REDQUAD",
            f"SPEC 'P' SPEC2D '{c}.spc'",
            "COMPUTE",
            "HOTFILE 'swg_final.hot' UNFORMATTED",
            "STOP",
            "",
        ]),
    )
    write_case_json(
        c, "MSC=31 MDC=36 deep fetch-limited JONSWAP IQUAD=51 (forced-N)", 51,
        [("bot.dat", f"tests/cases/{c}/bot.dat")],
        [f"{c}.mat", f"{c}.spc", f"{c}.tab", "swg_final.hot"],
        ["MSC=31", "MDC=36", "IQUAD=51", "forced-N"],
    )

    # 2. m5_xnl_crown_fetch51_free (MSC=31, MDC=36, free-stop convergence)
    c = "m5_xnl_crown_fetch51_free"
    write_grid(cases / c / "bot.dat", [[50.0] * 5 for _ in range(3)])
    write_text(
        cases / c / "INPUT.swn",
        "\n".join([
            "PROJ 'xnlcf51f' 'C1'",
            "$ ADR-0008 Crown: MSC=31 MDC=36 deep fetch-limited JONSWAP IQUAD=51 (free-stop)",
            "CGRID 0. 0. 0. 4000. 2000. 4 2 CIRCLE 36 0.04 1.0 30",
            "INPGRID BOTTOM 0. 0. 0. 4 2 1000. 1000.",
            "READINP BOTTOM 1. 'bot.dat' 3 0 FREE",
            "WIND 14.0 15.0",
            "BOUND SHAPESPEC JONSWAP 3.3 PEAK DSPR DEGREES",
            "BOUNDSPEC SIDE W CCW CONSTANT PAR 1.8 7.5 15. 25.",
            "GEN3 KOMEN 2.36E-5 3.02E-3 DRAG WU",
            "QUAD 51",
            "BREAKING CONSTANT 1.0 0.73",
            "NUM STOPC 0.02 0.02 0.02 98.0 STAT 12",
            "POINTS 'P' 1000 1000 2000 1000 3000 1000",
            f"BLOCK 'COMPGRID' NOHEAD '{c}.mat' LAYOUT 3 XP YP DEP HS TM01 RTP DIR DSPR REDQUAD",
            f"TABLE 'P' HEAD '{c}.tab' XP YP DEP HS TM01 RTP TPS DIR DSPR REDQUAD",
            f"SPEC 'P' SPEC2D '{c}.spc'",
            "COMPUTE",
            "HOTFILE 'swg_final.hot' UNFORMATTED",
            "STOP",
            "",
        ]),
    )
    write_case_json(
        c, "MSC=31 MDC=36 deep fetch-limited JONSWAP IQUAD=51 (free-stop)", 51,
        [("bot.dat", f"tests/cases/{c}/bot.dat")],
        [f"{c}.mat", f"{c}.spc", f"{c}.tab", "swg_final.hot"],
        ["MSC=31", "MDC=36", "IQUAD=51", "free-stop"],
    )

    # 3. m5_xnl_crown_dscale52 (MSC=31, MDC=36, IQUAD=52 at d=15 m, WAM depth scaling)
    c = "m5_xnl_crown_dscale52"
    write_grid(cases / c / "bot.dat", [[15.0] * 5 for _ in range(3)])
    write_text(
        cases / c / "INPUT.swn",
        "\n".join([
            "PROJ 'xnlcd52' 'C1'",
            "$ ADR-0008 Crown: MSC=31 MDC=36 IQUAD=52 at d=15 m (WAM Q_DSCALE active)",
            "CGRID 0. 0. 0. 4000. 2000. 4 2 CIRCLE 36 0.04 1.0 30",
            "INPGRID BOTTOM 0. 0. 0. 4 2 1000. 1000.",
            "READINP BOTTOM 1. 'bot.dat' 3 0 FREE",
            "WIND 12.0 10.0",
            "BOUND SHAPESPEC JONSWAP 3.3 PEAK DSPR DEGREES",
            "BOUNDSPEC SIDE W CCW CONSTANT PAR 1.6 8.0 10. 25.",
            "GEN3 KOMEN 2.36E-5 3.02E-3 DRAG WU",
            "QUAD 52",
            "BREAKING CONSTANT 1.0 0.73",
            "NUM STOPC 0.005 0.01 0.005 101. STAT 3",
            "POINTS 'P' 1000 1000 2000 1000 3000 1000",
            f"BLOCK 'COMPGRID' NOHEAD '{c}.mat' LAYOUT 3 XP YP DEP HS TM01 RTP DIR DSPR REDQUAD",
            f"TABLE 'P' HEAD '{c}.tab' XP YP DEP HS TM01 RTP TPS DIR DSPR REDQUAD",
            f"SPEC 'P' SPEC2D '{c}.spc'",
            "COMPUTE",
            "HOTFILE 'swg_final.hot' UNFORMATTED",
            "STOP",
            "",
        ]),
    )
    write_case_json(
        c, "MSC=31 MDC=36 IQUAD=52 at d=15 m (WAM Q_DSCALE active)", 52,
        [("bot.dat", f"tests/cases/{c}/bot.dat")],
        [f"{c}.mat", f"{c}.spc", f"{c}.tab", "swg_final.hot"],
        ["MSC=31", "MDC=36", "IQUAD=52", "Q_DSCALE d=15m"],
    )

    # 4 & 5. m5_xnl_crown_slope53 & m5_xnl_crown_slope53_perm
    # 15 x 5 = 75 nodes: 55 unique 0.1m depth keys from 0.6 m to 29.5 m + 20 repeated keys
    # with distinct raw sub-0.1m offsets (+/- 0.03m) to test first-raw-depth key provenance!
    # Row iy=0..3, ix=0..14 (60 nodes): ix=0..13 have 56 unique keys across iy=0..3,
    # while iy=4 repeats keys from iy=0 with +0.035m offset (same NINT(10*d) key!).
    bot_slope: list[list[float]] = []
    for iy in range(5):
        row = []
        for ix in range(15):
            if iy < 4:
                # 60 nodes -> 56 unique 0.1m keys spanning 29.5 m down to 0.7 m
                # Make ix=14 repeat ix=13's key with -0.030m offset
                if ix < 14:
                    idx = iy * 14 + ix  # 0..55
                    # Linearly map 0..55 from 29.5 down to 0.7 m in ~0.52m steps (all distinct 0.1m keys)
                    d = round(29.5 - 0.52 * idx, 3)
                else:
                    idx = iy * 14 + 13
                    d = round(29.5 - 0.52 * idx - 0.030, 3)
            else:
                # iy=4 repeats iy=0 keys with +0.035m offset (same 0.1m key, different raw depth!)
                idx = min(ix, 13)
                d = round(29.5 - 0.52 * idx + 0.035, 3)
            row.append(d)
        bot_slope.append(row)

    # Permuted companion: swap iy=0 with iy=4 and swap ix=13 with ix=14 on iy=1..3
    # Same multiset of depths and exact same 56 unique 0.1m keys, but different first-raw-depth order!
    bot_slope_perm = [list(r) for r in bot_slope]
    bot_slope_perm[0], bot_slope_perm[4] = bot_slope_perm[4], bot_slope_perm[0]
    for iy in (1, 2, 3):
        bot_slope_perm[iy][13], bot_slope_perm[iy][14] = bot_slope_perm[iy][14], bot_slope_perm[iy][13]

    for c, bot_mat, desc in (
        ("m5_xnl_crown_slope53", bot_slope, "IQUAD=53 sloping beach 0.7-29.5 m (56 unique depth keys + repeated keys)"),
        ("m5_xnl_crown_slope53_perm", bot_slope_perm, "IQUAD=53 companion depth-permuted grid (first-raw-depth key provenance)"),
    ):
        write_grid(cases / c / "bot.dat", bot_mat)
        write_text(
            cases / c / "INPUT.swn",
            "\n".join([
                f"PROJ '{c[-8:]}' 'C1'",
                f"$ ADR-0008 Crown: {desc}",
                "CGRID 0. 0. 0. 14000. 4000. 14 4 CIRCLE 24 0.06 0.60 14",
                "INPGRID BOTTOM 0. 0. 0. 14 4 1000. 1000.",
                "READINP BOTTOM 1. 'bot.dat' 3 0 FREE",
                "WIND 11.0 10.0",
                "BOUND SHAPESPEC JONSWAP 3.3 PEAK DSPR DEGREES",
                "BOUNDSPEC SIDE W CCW CONSTANT PAR 1.5 7.5 10. 25.",
                "GEN3 KOMEN 2.36E-5 3.02E-3 DRAG WU",
                "QUAD 53",
                "BREAKING CONSTANT 1.0 0.73",
                "NUM STOPC 0.005 0.01 0.005 101. STAT 2",
                "POINTS 'P' 2000 2000 7000 2000 12000 2000",
                f"BLOCK 'COMPGRID' NOHEAD '{c}.mat' LAYOUT 3 XP YP DEP HS TM01 RTP DIR DSPR REDQUAD",
                f"TABLE 'P' HEAD '{c}.tab' XP YP DEP HS TM01 RTP TPS DIR DSPR REDQUAD",
                f"SPEC 'P' SPEC2D '{c}.spc'",
                "COMPUTE",
                "HOTFILE 'swg_final.hot' UNFORMATTED",
                "STOP",
                "",
            ]),
        )
        write_case_json(
            c, desc, 53,
            [("bot.dat", f"tests/cases/{c}/bot.dat")],
            [f"{c}.mat", f"{c}.spc", f"{c}.tab", "swg_final.hot"],
            ["IQUAD=53", ">=50 unique depth keys", "repeated depth keys", "first-raw-depth provenance"],
            extra={"unique_depth_keys_min": 50},
        )

    # 6. m5_xnl_crown_emax (ISURF=1 + IQUAD=51 where SINTGRL EMAX/ETOT rescale fires >0 points)
    c = "m5_xnl_crown_emax"
    # Steep reef step (dx=50m): 10m -> 0.4m with incoming Hs=3.0m so ETOT > EMAX = 0.25*(0.73*d)^2 fires!
    depths_e = [10.0, 10.0, 0.45, 0.40, 0.40, 0.40, 0.40]
    bot_emax = [list(depths_e) for _ in range(5)]
    write_grid(cases / c / "bot.dat", bot_emax)
    write_text(
        cases / c / "INPUT.swn",
        "\n".join([
            "PROJ 'xnlcemax' 'C1'",
            "$ ADR-0008 Crown: ISURF=1 + IQUAD=51 with active SINTGRL EMAX/ETOT rescale",
            "CGRID 0. 0. 0. 300. 200. 6 4 CIRCLE 24 0.06 0.60 14",
            "INPGRID BOTTOM 0. 0. 0. 6 4 50. 50.",
            "READINP BOTTOM 1. 'bot.dat' 3 0 FREE",
            "WIND 12.0 0.0",
            "BOUND SHAPESPEC JONSWAP 3.3 PEAK DSPR DEGREES",
            "BOUNDSPEC SIDE W CCW CONSTANT PAR 3.0 8.0 0. 20.",
            "GEN3 KOMEN 2.36E-5 3.02E-3 DRAG WU",
            "QUAD 51",
            "BREAKING CONSTANT 1.0 0.73",
            "NUM STOPC 0.005 0.01 0.005 101. STAT 3",
            "POINTS 'P' 50 100 100 100 150 100",
            f"BLOCK 'COMPGRID' NOHEAD '{c}.mat' LAYOUT 3 XP YP DEP HS TM01 RTP DIR DSPR QB REDQUAD",
            f"TABLE 'P' HEAD '{c}.tab' XP YP DEP HS TM01 RTP TPS DIR DSPR REDQUAD",
            f"SPEC 'P' SPEC2D '{c}.spc'",
            "COMPUTE",
            "HOTFILE 'swg_final.hot' UNFORMATTED",
            "STOP",
            "",
        ]),
    )
    write_case_json(
        c, "ISURF=1 + IQUAD=51 with active SINTGRL EMAX/ETOT rescale", 51,
        [("bot.dat", f"tests/cases/{c}/bot.dat")],
        [f"{c}.mat", f"{c}.spc", f"{c}.tab", "swg_final.hot"],
        ["ISURF=1", "IQUAD=51", "SINTGRL EMAX/ETOT rescale >0 pts"],
    )

    # 7. m5_xnl_crown_ursell (ITRIAD=1 + IQUAD=52 where URSELL < PTRIAD(3)=10 flips across grid)
    c = "m5_xnl_crown_ursell"
    # Steep shoal (dx=100m) 15m -> 0.5m with long-period swell Tp=15s, Hs=1.8m:
    # deep side Ur << 1 (XNL runs), shallow side Ur > 10 (XNL skipped!).
    depths_u = [15.0, 10.0, 6.0, 3.0, 1.5, 0.9, 0.65, 0.55, 0.50]
    bot_ursell = [list(depths_u) for _ in range(5)]
    write_grid(cases / c / "bot.dat", bot_ursell)
    write_text(
        cases / c / "INPUT.swn",
        "\n".join([
            "PROJ 'xnlcurs' 'C1'",
            "$ ADR-0008 Crown: ITRIAD=1 + IQUAD=52 with active URSELL < PTRIAD(3) flip",
            "CGRID 0. 0. 0. 800. 400. 8 4 CIRCLE 24 0.035 0.50 14",
            "INPGRID BOTTOM 0. 0. 0. 8 4 100. 100.",
            "READINP BOTTOM 1. 'bot.dat' 3 0 FREE",
            "WIND 4.0 0.0",
            "BOUND SHAPESPEC JONSWAP 3.3 PEAK DSPR DEGREES",
            "BOUNDSPEC SIDE W CCW CONSTANT PAR 1.8 15.0 0. 20.",
            "GEN3 KOMEN 2.36E-5 3.02E-3 DRAG WU",
            "QUAD 52",
            "TRIADS",
            "LIMITER 1.5 1.0",
            "BREAKING CONSTANT 1.0 0.73",
            "NUM STOPC 0.005 0.01 0.005 101. STAT 3",
            "POINTS 'P' 100 200 300 200 500 200 600 200 700 200",
            f"BLOCK 'COMPGRID' NOHEAD '{c}.mat' LAYOUT 3 XP YP DEP HS TM01 RTP DIR DSPR URSELL REDQUAD",
            f"TABLE 'P' HEAD '{c}.tab' XP YP DEP HS TM01 RTP TPS DIR DSPR REDQUAD URSELL",
            f"SPEC 'P' SPEC2D '{c}.spc'",
            "COMPUTE",
            "HOTFILE 'swg_final.hot' UNFORMATTED",
            "STOP",
            "",
        ]),
    )
    write_case_json(
        c, "ITRIAD=1 + IQUAD=52 with active URSELL < PTRIAD(3) flip (>0 pass & >0 skip)", 52,
        [("bot.dat", f"tests/cases/{c}/bot.dat")],
        [f"{c}.mat", f"{c}.spc", f"{c}.tab", "swg_final.hot"],
        ["ITRIAD=1", "IQUAD=52", "URSELL < PTRIAD(3) pass>0 and skip>0"],
    )

    # 8. m5_xnl_crown_wrap (MSC=31, MDC=36, directional peak across theta=0/360 wrap boundary)
    c = "m5_xnl_crown_wrap"
    write_grid(cases / c / "bot.dat", [[50.0] * 5 for _ in range(3)])
    write_text(
        cases / c / "INPUT.swn",
        "\n".join([
            "PROJ 'xnlcwrp' 'C1'",
            "$ ADR-0008 Crown: MSC=31 MDC=36 IQUAD=51 directional peak across theta=0/360 wrap",
            "CGRID 0. 0. 0. 4000. 2000. 4 2 CIRCLE 36 0.04 1.0 30",
            "INPGRID BOTTOM 0. 0. 0. 4 2 1000. 1000.",
            "READINP BOTTOM 1. 'bot.dat' 3 0 FREE",
            "WIND 13.0 0.0",
            "BOUND SHAPESPEC JONSWAP 3.3 PEAK DSPR DEGREES",
            "BOUNDSPEC SIDE W CCW CONSTANT PAR 1.8 7.5 0. 20.",
            "GEN3 KOMEN 2.36E-5 3.02E-3 DRAG WU",
            "QUAD 51",
            "BREAKING CONSTANT 1.0 0.73",
            "NUM STOPC 0.005 0.01 0.005 101. STAT 3",
            "POINTS 'P' 1000 1000 2000 1000 3000 1000",
            f"BLOCK 'COMPGRID' NOHEAD '{c}.mat' LAYOUT 3 XP YP DEP HS TM01 RTP DIR DSPR REDQUAD",
            f"TABLE 'P' HEAD '{c}.tab' XP YP DEP HS TM01 RTP TPS DIR DSPR REDQUAD",
            f"SPEC 'P' SPEC2D '{c}.spc'",
            "COMPUTE",
            "HOTFILE 'swg_final.hot' UNFORMATTED",
            "STOP",
            "",
        ]),
    )
    write_case_json(
        c, "MSC=31 MDC=36 IQUAD=51 directional peak across theta=0/360 wrap boundary", 51,
        [("bot.dat", f"tests/cases/{c}/bot.dat")],
        [f"{c}.mat", f"{c}.spc", f"{c}.tab", "swg_final.hot"],
        ["MSC=31", "MDC=36", "IQUAD=51", "theta=0/360 wrap boundary"],
    )

    # 9. m5_xnl_crown_oned (MODE STAT ONED + IQUAD=51, tests !ONED Sweep 3/4 exclusion)
    c = "m5_xnl_crown_oned"
    write_grid(cases / c / "bot.dat", [[30.0] * 11])
    write_text(
        cases / c / "INPUT.swn",
        "\n".join([
            "PROJ 'xnlc1d' 'C1'",
            "$ ADR-0008 Crown: 1D (ONED) IQUAD=51 (tests !ONED Sweep 3/4 exclusion)",
            "MODE STAT ONED",
            "CGRID REG 0. 0. 0. 10000. 0. 10 0 CIRCLE 24 0.06 0.60 14",
            "INPGRID BOTTOM REG 0. 0. 0. 10 0 1000. 1.",
            "READINP BOTTOM 1. 'bot.dat' 3 0 FREE",
            "WIND 12.0 0.0",
            "BOUND SHAPESPEC JONSWAP 3.3 PEAK DSPR DEGREES",
            "BOUNDSPEC SIDE W CCW CONSTANT PAR 1.6 7.5 0. 25.",
            "GEN3 KOMEN 2.36E-5 3.02E-3 DRAG WU",
            "QUAD 51",
            "BREAKING CONSTANT 1.0 0.73",
            "NUM STOPC 0.005 0.01 0.005 101. STAT 4",
            "POINTS 'P' 2000 0 5000 0 8000 0",
            "CURVE 'TRAN' 0. 0. 10 10000. 0.",
            f"TABLE 'TRAN' HEAD '{c}_tran.tab' XP DEP HS TM01 RTP DIR DSPR REDQUAD",
            f"TABLE 'P' HEAD '{c}.tab' XP YP DEP HS TM01 RTP TPS DIR DSPR REDQUAD",
            f"SPEC 'P' SPEC2D '{c}.spc'",
            "COMPUTE",
            "HOTFILE 'swg_final.hot' UNFORMATTED",
            "STOP",
            "",
        ]),
    )
    write_case_json(
        c, "1D (ONED) IQUAD=51 testing !ONED Sweep 3/4 exclusion", 51,
        [("bot.dat", f"tests/cases/{c}/bot.dat")],
        [f"{c}_tran.tab", f"{c}.spc", f"{c}.tab", "swg_final.hot"],
        ["ONED", "IQUAD=51", "!ONED Sweep 3/4 exclusion"],
    )

    # 10. m5_xnl_crown_nstat (MODE NONSTAT TWOD, 3 steps, IQUAD=51)
    c = "m5_xnl_crown_nstat"
    write_grid(cases / c / "bot.dat", [[40.0] * 5 for _ in range(3)])
    write_text(
        cases / c / "INPUT.swn",
        "\n".join([
            "PROJ 'xnlcnst' 'C1'",
            "$ ADR-0008 Crown: NSTATC=1 nonstationary 3 steps IQUAD=51",
            "MODE NONSTAT TWOD",
            "CGRID 0. 0. 0. 4000. 2000. 4 2 CIRCLE 24 0.06 0.60 14",
            "INPGRID BOTTOM 0. 0. 0. 4 2 1000. 1000.",
            "READINP BOTTOM 1. 'bot.dat' 3 0 FREE",
            "WIND 13.0 15.0",
            "BOUND SHAPESPEC JONSWAP 3.3 PEAK DSPR DEGREES",
            "BOUNDSPEC SIDE W CCW CONSTANT PAR 1.7 7.5 15. 25.",
            "GEN3 KOMEN 2.36E-5 3.02E-3 DRAG WU",
            "QUAD 51",
            "BREAKING CONSTANT 1.0 0.73",
            "PROP BSBT",
            "NUM STOPC 0.005 0.01 0.005 99.5 STAT 3",
            "POINTS 'P' 1000 1000 2000 1000 3000 1000",
            "COMPUTE STAT 20000101.000000",
            "NUM STOPC NONSTAT 2",
            f"TABLE 'P' HEAD '{c}.tab' TIME XP YP DEP HS TM01 RTP TPS DIR DSPR REDQUAD OUTPUT 20000101.000100 1 MIN",
            f"BLOCK 'COMPGRID' NOHEAD '{c}.mat' LAYOUT 3 XP YP DEP HS TM01 RTP DIR DSPR REDQUAD",
            f"SPEC 'P' SPEC2D '{c}.spc'",
            "COMPUTE NONSTAT 20000101.000000 1 MIN 20000101.000300",
            "HOTFILE 'swg_final.hot' UNFORMATTED",
            "STOP",
            "",
        ]),
    )
    write_case_json(
        c, "NSTATC=1 nonstationary 3 steps IQUAD=51", 51,
        [("bot.dat", f"tests/cases/{c}/bot.dat")],
        [f"{c}.mat", f"{c}.spc", f"{c}.tab", "swg_final.hot"],
        ["NSTATC=1", "3 time steps", "IQUAD=51"],
    )

    # 11. m5_xnl_crown_icond4 (warm-start ICOND=4 hotfile continuation, IQUAD=51)
    # Two-phase self-contained continuation: phase 1 (seed) writes seed.hot, phase 2 reads INIT HOTSTART SINGLE 'seed.hot'
    c = "m5_xnl_crown_icond4"
    write_grid(cases / c / "bot.dat", [[40.0] * 5 for _ in range(3)])
    write_text(
        cases / c / "INPUT_seed.swn",
        "\n".join([
            "PROJ 'xnlci4s' 'C1'",
            "$ ADR-0008 Crown: seed run generating seed.hot for ICOND=4 continuation",
            "CGRID 0. 0. 0. 4000. 2000. 4 2 CIRCLE 24 0.06 0.60 14",
            "INPGRID BOTTOM 0. 0. 0. 4 2 1000. 1000.",
            "READINP BOTTOM 1. 'bot.dat' 3 0 FREE",
            "WIND 12.0 10.0",
            "BOUND SHAPESPEC JONSWAP 3.3 PEAK DSPR DEGREES",
            "BOUNDSPEC SIDE W CCW CONSTANT PAR 1.6 7.5 10. 25.",
            "GEN3 KOMEN 2.36E-5 3.02E-3 DRAG WU",
            "QUAD 51",
            "BREAKING CONSTANT 1.0 0.73",
            "NUM STOPC 0.005 0.01 0.005 101. STAT 2",
            "COMPUTE",
            "HOTFILE 'seed.hot' UNFORMATTED",
            "STOP",
            "",
        ]),
    )
    write_text(
        cases / c / "INPUT.swn",
        "\n".join([
            "PROJ 'xnlci4' 'C1'",
            "$ ADR-0008 Crown: warm-start ICOND=4 hotfile continuation IQUAD=51",
            "CGRID 0. 0. 0. 4000. 2000. 4 2 CIRCLE 24 0.06 0.60 14",
            "INPGRID BOTTOM 0. 0. 0. 4 2 1000. 1000.",
            "READINP BOTTOM 1. 'bot.dat' 3 0 FREE",
            "WIND 13.5 15.0",
            "BOUND SHAPESPEC JONSWAP 3.3 PEAK DSPR DEGREES",
            "BOUNDSPEC SIDE W CCW CONSTANT PAR 1.8 7.5 15. 25.",
            "INIT HOTSTART SINGLE 'seed.hot' UNFORMATTED",
            "GEN3 KOMEN 2.36E-5 3.02E-3 DRAG WU",
            "QUAD 51",
            "BREAKING CONSTANT 1.0 0.73",
            "NUM STOPC 0.005 0.01 0.005 101. STAT 3",
            "POINTS 'P' 1000 1000 2000 1000 3000 1000",
            f"BLOCK 'COMPGRID' NOHEAD '{c}.mat' LAYOUT 3 XP YP DEP HS TM01 RTP DIR DSPR REDQUAD",
            f"TABLE 'P' HEAD '{c}.tab' XP YP DEP HS TM01 RTP TPS DIR DSPR REDQUAD",
            f"SPEC 'P' SPEC2D '{c}.spc'",
            "COMPUTE",
            "HOTFILE 'swg_final.hot' UNFORMATTED",
            "STOP",
            "",
        ]),
    )
    write_case_json(
        c, "Warm-start ICOND=4 hotfile continuation IQUAD=51", 51,
        [
            ("bot.dat", f"tests/cases/{c}/bot.dat"),
            ("INPUT_seed.swn", f"tests/cases/{c}/INPUT_seed.swn"),
        ],
        [f"{c}.mat", f"{c}.spc", f"{c}.tab", "swg_final.hot"],
        ["ICOND=4", "HOTSTART", "PRECOR=.FALSE.", "IQUAD=51"],
        extra={"seed_deck": "INPUT_seed.swn", "seed_hotfile": "seed.hot"},
    )

    # 12. m5_xnl_crown_precor (GEN3 WESTH IWIND=5 + IQUAD=51, PRECOR iter 1->2 transition)
    c = "m5_xnl_crown_precor"
    write_grid(cases / c / "bot.dat", [[50.0] * 5 for _ in range(3)])
    write_text(
        cases / c / "INPUT.swn",
        "\n".join([
            "PROJ 'xnlcprc' 'C1'",
            "$ ADR-0008 Crown: IWIND=5 (GEN3 WESTH) + IQUAD=51 (PRECOR iter 1->2 transition)",
            "CGRID 0. 0. 0. 4000. 2000. 4 2 CIRCLE 24 0.06 0.60 14",
            "INPGRID BOTTOM 0. 0. 0. 4 2 1000. 1000.",
            "READINP BOTTOM 1. 'bot.dat' 3 0 FREE",
            "WIND 14.0 10.0",
            "BOUND SHAPESPEC JONSWAP 3.3 PEAK DSPR DEGREES",
            "BOUNDSPEC SIDE W CCW CONSTANT PAR 1.6 7.5 10. 25.",
            "GEN3 WESTH",
            "QUAD 51",
            "BREAKING CONSTANT 1.0 0.73",
            "NUM STOPC 0.005 0.01 0.005 101. STAT 4",
            "POINTS 'P' 1000 1000 2000 1000 3000 1000",
            f"BLOCK 'COMPGRID' NOHEAD '{c}.mat' LAYOUT 3 XP YP DEP HS TM01 RTP DIR DSPR REDQUAD",
            f"TABLE 'P' HEAD '{c}.tab' XP YP DEP HS TM01 RTP TPS DIR DSPR REDQUAD",
            f"SPEC 'P' SPEC2D '{c}.spc'",
            "COMPUTE",
            "HOTFILE 'swg_final.hot' UNFORMATTED",
            "STOP",
            "",
        ]),
    )
    write_case_json(
        c, "IWIND=5 (GEN3 WESTH) + IQUAD=51 (PRECOR iter 1->2 transition)", 51,
        [("bot.dat", f"tests/cases/{c}/bot.dat")],
        [f"{c}.mat", f"{c}.spc", f"{c}.tab", "swg_final.hot"],
        ["IWIND=5", "PRECOR=.TRUE. iter 1->2", "IQUAD=51"],
    )

    # 13. m5_xnl_crown_slant (MSC=31, MDC=36, slanting fetch 45 deg wind, Mode-2 G2 2D physics)
    c = "m5_xnl_crown_slant"
    write_grid(cases / c / "bot.dat", [[50.0] * 7 for _ in range(5)])
    write_text(
        cases / c / "INPUT.swn",
        "\n".join([
            "PROJ 'xnlcsln' 'C1'",
            "$ ADR-0008 Crown: MSC=31 MDC=36 slanting fetch 45 deg wind (IQUAD=51, Mode-2 G2)",
            "CGRID 0. 0. 0. 6000. 4000. 6 4 CIRCLE 36 0.04 1.0 30",
            "INPGRID BOTTOM 0. 0. 0. 6 4 1000. 1000.",
            "READINP BOTTOM 1. 'bot.dat' 3 0 FREE",
            "WIND 14.0 45.0",
            "GEN3 KOMEN 2.36E-5 3.02E-3 DRAG WU",
            "QUAD 51",
            "BREAKING CONSTANT 1.0 0.73",
            "NUM STOPC 0.005 0.01 0.005 101. STAT 4",
            "POINTS 'P' 2000 1000 3000 2000 5000 3000",
            f"BLOCK 'COMPGRID' NOHEAD '{c}.mat' LAYOUT 3 XP YP DEP HS TM01 RTP DIR DSPR REDQUAD",
            f"TABLE 'P' HEAD '{c}.tab' XP YP DEP HS TM01 RTP TPS DIR DSPR REDQUAD",
            f"SPEC 'P' SPEC2D '{c}.spc'",
            "COMPUTE",
            "HOTFILE 'swg_final.hot' UNFORMATTED",
            "STOP",
            "",
        ]),
    )
    write_case_json(
        c, "MSC=31 MDC=36 slanting fetch 45-deg wind IQUAD=51 (Mode-2 G2)", 51,
        [("bot.dat", f"tests/cases/{c}/bot.dat")],
        [f"{c}.mat", f"{c}.spc", f"{c}.tab", "swg_final.hot"],
        ["MSC=31", "MDC=36", "slanting fetch 45 deg", "IQUAD=51", "Mode-2 G2"],
    )

    # 14. m5_xnl_crown_turn90 (MSC=31, MDC=36, 90-deg turning wind cross-sea, Mode-2 G2)
    c = "m5_xnl_crown_turn90"
    write_grid(cases / c / "bot.dat", [[50.0] * 5 for _ in range(5)])
    write_text(
        cases / c / "INPUT.swn",
        "\n".join([
            "PROJ 'xnlct90' 'C1'",
            "$ ADR-0008 Crown: MSC=31 MDC=36 90-deg turning wind cross-sea (IQUAD=51, Mode-2 G2)",
            "CGRID 0. 0. 0. 4000. 4000. 4 4 CIRCLE 36 0.04 1.0 30",
            "INPGRID BOTTOM 0. 0. 0. 4 4 1000. 1000.",
            "READINP BOTTOM 1. 'bot.dat' 3 0 FREE",
            "WIND 14.0 90.0",
            "BOUND SHAPESPEC JONSWAP 3.3 PEAK DSPR DEGREES",
            "BOUNDSPEC SIDE W CCW CONSTANT PAR 2.0 9.0 0. 20.",
            "GEN3 KOMEN 2.36E-5 3.02E-3 DRAG WU",
            "QUAD 51",
            "BREAKING CONSTANT 1.0 0.73",
            "NUM STOPC 0.005 0.01 0.005 101. STAT 4",
            "POINTS 'P' 1000 2000 2000 2000 3000 2000",
            f"BLOCK 'COMPGRID' NOHEAD '{c}.mat' LAYOUT 3 XP YP DEP HS TM01 RTP DIR DSPR REDQUAD",
            f"TABLE 'P' HEAD '{c}.tab' XP YP DEP HS TM01 RTP TPS DIR DSPR REDQUAD",
            f"SPEC 'P' SPEC2D '{c}.spc'",
            "COMPUTE",
            "HOTFILE 'swg_final.hot' UNFORMATTED",
            "STOP",
            "",
        ]),
    )
    write_case_json(
        c, "MSC=31 MDC=36 90-deg turning wind cross-sea IQUAD=51 (Mode-2 G2)", 51,
        [("bot.dat", f"tests/cases/{c}/bot.dat")],
        [f"{c}.mat", f"{c}.spc", f"{c}.tab", "swg_final.hot"],
        ["MSC=31", "MDC=36", "90-deg turning wind cross-sea", "IQUAD=51", "Mode-2 G2"],
    )

    print("Generated 14 ADR-0008 crown oracle decks under tests/cases/m5_xnl_crown_*")


if __name__ == "__main__":
    main()
