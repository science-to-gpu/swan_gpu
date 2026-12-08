#!/usr/bin/env python3
"""Writes the oracle-first M1b physics decks of lane m1b-fixtures (tests/cases/m1b_*) and their manifests.

Every deck is synthetic and small (grid <= 61 x 41, 36 directions x 32 frequencies, serial run <= ~15 s): analytic
bathymetry / wind fields are generated here deterministically (fixed formulas, '%.3f' text) and committed next to the
deck; nothing is read from outside the checkout.  One deck per M1b physics family, each isolating its source terms:

  m1b_sbot           FRICTION JONSWAP (IBOT=1) only + transport (OFF QUAD/WCAP/BREA; limiter off: no quadruplets)
  m1b_surf           BREAKING CONSTANT (ISURF=1) + FRICTION JONSWAP over a bar/trough/beach (breaking, incipient,
                     no-breaking, wet-dry; EMAX rescale in SINTGRL) with quadruplets ON so that the action limiter runs
                     (IQUAD=0 would switch it off, swanmain.ftn:6916-6920; PHILIM swancom1.ftn:3790-3807) + RESCALE
  m1b_spherical      COORD SPHERICAL CCM (KSPHER=1), refraction on: DSPHER + quirk Q3 (out-of-sector CAD)
  m1b_wind_cap       GEN3 WESTH (IWIND=5 Yan/Westhuysen, IWCAP=7) with PRECOR (iteration 1 = GEN2), calm upwind
                     band + dry island: zero-energy wet tasks for quirk Q2 (stale M_WCAP moments)
  m1b_nl_triad       QUAD (IQUAD=2 DIA) + TRIAD DCTA (ITRIAD=5, the Haringvliet/Canairy formulation) + breaking on a
                     shoal (Ursell gate of the quadruplets both ways)
  m1b_nl_triad_lta   same with TRIAD LTA (ITRIAD=1)
  m1b_wcap_calm      CONTROL: m1b_wind_cap with a calm wind field and no boundary (cold all-calm, zero energy at every
                     wet task): IWCAP=7 from iteration 2 on zero-energy tasks -- the M_WCAP moments SINTGRL leaves
                     unassigned (ETOT <= 0) must never be serialised (savepoint applicability, Pass 1 finding 5)
  m1b_roi_surfspot_a / _b   fresh, untouched ADR-0005 ROI + F1 calibration decks: realistic surf spots (sandbar beach
                     break / reef point break with a dry rock), oblique swell + wind, full physics, all ROI fields

Decks without breaking (ISURF=0: m1b_sbot, m1b_spherical, m1b_wind_cap, m1b_wcap_calm) never request QB (quirk Q1, ORACLE_QUIRKS.md)
and run without quadruplets, so the action limiter, the only solver consumer of the undefined QB, is off (swanmain.ftn
6916-6920).  Measured manifest fields (grid, effective_options, iterations, reference) are adopted afterwards from a
serial oracle run (scripts/gate_m1b_fixtures.sh --adopt):
    SWG_RUN_ROOT=$SWG_DATA/m1b-fixtures/runs scripts/run_case.sh <case> serial
    oracle/tools/caseman.py adopt <case> <rundir>
"""
import hashlib, json, math, os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
HOT = "swg_final.hot"
SPEC = "CIRCLE 36 0.05 1.0 31"          # 36 directions, 32 frequencies 0.05 .. 1.0 Hz (Haringvliet: 0.0521 .. 1)
STOPC = "NUM STOPC 0.005 0.01 0.005 99.5 STAT {n}"
OFF = {"q": "OFF QUAD", "w": "OFF WCAP", "b": "OFF BREA"}
ROI = "HS TM01 RTP TPS DIR DSPR QB DISSURF UBOT"     # ADR-0005 ROI fields


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def field(nx, ny, f):
    """(nx+1) x (ny+1) grid values, IDLA=3 layout: rows from south (j=0) to north, one row per line."""
    return "".join(" ".join(f"{f(i, j):.3f}" for i in range(nx + 1)) + "\n" for j in range(ny + 1))


# ------------------------------------------------------------------ bathymetries (depth positive, land negative)
def bot_sbot(i, j):        # 100 m cells, 40 x 30: plane slope 18 m -> shore at x ~ 3.7 km, alongshore undulation
    x, y = 100.0 * i, 100.0 * j
    return 18.0 * (1.0 - x / 3700.0) + 1.5 * math.sin(2.0 * math.pi * y / 3000.0) * (x / 3700.0)


def bot_surf(i, j):        # 50 m cells, 60 x 30: 12 m -> beach at x ~ 2.86 km, bar crest 1.9-3.1 m at x = 1.5 km
    x, y = 50.0 * i, 50.0 * j
    return 12.0 - 12.6 * x / 3000.0 - (3.2 + 0.6 * math.cos(2.0 * math.pi * y / 1500.0)) * math.exp(-((x - 1500.0) / 160.0) ** 2)


def bot_sph(i, j):         # 0.01 deg cells, 40 x 30 (lon 0..0.4, lat 28..28.3): shelf + coast with a headland
    s, t = i / 40.0, j / 30.0
    return 120.0 * (1.0 - s) ** 2 + 25.0 * math.cos(math.pi * t) * (1.0 - s) - 4.0 * math.exp(-((t - 0.5) / 0.15) ** 2) - 3.0


def bot_wind(i, j):        # 500 m cells, 40 x 30: 25 m with a dry island (r = 1.2 km) at (11 km, 7.5 km)
    x, y = 500.0 * i, 500.0 * j
    r = math.hypot(x - 11000.0, y - 7500.0)
    return 25.0 if r > 1700.0 else (-2.0 if r < 1200.0 else 25.0 - 27.0 * (1700.0 - r) / 500.0)


def wind_uv(i, j):         # calm band x < 4 km, 15 m/s towards 15 deg (Cartesian) elsewhere
    x = 500.0 * i
    return (0.0, 0.0) if x < 4000.0 else (15.0 * math.cos(math.radians(15.0)), 15.0 * math.sin(math.radians(15.0)))


def bot_triad(i, j):       # 40 m cells, 50 x 30: 14 m -> shoal crest ~1.6 m at x = 1.2 km -> 5 m channel -> beach
    x, y = 40.0 * i, 40.0 * j
    return (14.0 - 10.0 * x / 2000.0 - (8.0 + 1.0 * math.sin(2.0 * math.pi * y / 1200.0)) * math.exp(-((x - 1200.0) / 220.0) ** 2))


def bot_roi_a(i, j):       # beach break, 25 m cells, 60 x 40 (1.5 x 1.0 km): 10 m -> beach, crescentic bar, rip channel
    x, y = 25.0 * i, 25.0 * j
    bar = (2.4 + 0.5 * math.cos(2.0 * math.pi * y / 500.0)) * math.exp(-((x - 900.0 - 40.0 * math.cos(2.0 * math.pi * y / 500.0)) / 70.0) ** 2)
    rip = 1.2 * math.exp(-((y - 625.0) / 45.0) ** 2) * math.exp(-((x - 950.0) / 160.0) ** 2)
    return 10.0 - 10.8 * x / 1400.0 - bar + rip


def bot_roi_b(i, j):       # reef point break, 25 m cells, 60 x 40: sloping reef shelf, channel, dry rock outcrop
    x, y = 25.0 * i, 25.0 * j
    shelf = 16.0 - 15.0 * x / 1500.0 - 4.0 * (y / 1000.0)
    reef = 3.5 * math.exp(-((x - 700.0 - 0.35 * y) / 120.0) ** 2)
    channel = 3.0 * math.exp(-((y - 250.0) / 60.0) ** 2) * (x / 1500.0)
    rock = 9.0 * math.exp(-(((x - 1050.0) / 60.0) ** 2 + ((y - 820.0) / 60.0) ** 2))
    return shelf - reef + channel - rock


def wind_file(nx, ny, uv):
    u = field(nx, ny, lambda i, j: uv(i, j)[0])
    v = field(nx, ny, lambda i, j: uv(i, j)[1])
    return u + v


def deck(case, proj, lines):
    return "\n".join([f"PROJ '{proj}' 'M1B'", f"$ lane m1b-fixtures synthetic deck {case} (tests/m1b_fixtures/mkcases.py)",
                      "$"] + lines + ["COMPUTE", f"HOTFILE '{HOT}' UNFORMATTED", "STOP"]) + "\n"


def outputs(case, points, blockq, tableq, spec2d=True):
    o = [f"POINTS 'P' " + " ".join(f"{x} {y}" for x, y in points),
         f"BLOCK 'COMPGRID' NOHEAD '{case}.mat' LAYOUT 3 XP YP DEP {blockq}",
         f"TABLE 'P' HEAD '{case}.tab' XP YP DEP {tableq}",
         f"SPEC 'P' {'SPEC2D' if spec2d else 'SPEC1D'} '{case}.spc'"]
    return o


CASES = {}

CASES["m1b_sbot"] = dict(
    title="bottom friction only: FRICTION JONSWAP (IBOT=1) + transport on a plane beach with alongshore undulation, "
          "wet/dry shoreline, shallow (kd<10) and deep (kd>=10) frequency rows; sources otherwise off",
    files={"m1b_sbot.bot": field(40, 30, bot_sbot)},
    deck=["CGRID 0. 0. 0. 4000. 3000. 40 30 " + SPEC,
          "INPGRID BOTTOM 0. 0. 0. 40 30 100. 100.", "READINP BOTTOM 1. 'm1b_sbot.bot' 3 0 FREE",
          "BOUND SHAPESPEC JONSWAP 3.3 PEAK DSPR DEGREES", "BOUNDSPEC SIDE W CCW CONSTANT PAR 1.2 9.0 15. 25.",
          OFF["q"], OFF["w"], OFF["b"], "FRICTION JONSWAP CONSTANT 0.038", STOPC.format(n=12)]
         + outputs("m1b_sbot", [(500, 1500), (1500, 1500), (2500, 1500), (3200, 750), (3600, 1500)],
                   "HS TM01 RTP DIR DSPR UBOT DISBOT", "HS TM01 RTP TPS DIR DSPR UBOT DISBOT"),
    branches=["SBOT IBOT=1 kd<10 rows (IMATDA>0)", "SBOT kd>=10 rows (no contribution)", "dry-target / slot-1 visits"])

CASES["m1b_surf"] = dict(
    title="surf breaking: BREAKING CONSTANT 1.0 0.73 (ISURF=1) + FRICTION JONSWAP over bar / trough / beach: active "
          "breaking on the bar and the shore, incipient breaking, non-breaking deep points (QB=0), wet/dry, EMAX rescale; "
          "quadruplets on (IQUAD=2) so that the action limiter and RESCALE run",
    files={"m1b_surf.bot": field(60, 30, bot_surf)},
    deck=["CGRID 0. 0. 0. 3000. 1500. 60 30 " + SPEC,
          "INPGRID BOTTOM 0. 0. 0. 60 30 50. 50.", "READINP BOTTOM 1. 'm1b_surf.bot' 3 0 FREE",
          "BOUND SHAPESPEC JONSWAP 3.3 PEAK DSPR DEGREES", "BOUNDSPEC SIDE W CCW CONSTANT PAR 2.2 11.0 10. 20.",
          # quadruplets ON (IQUAD=2): the action limiter is active only with quadruplets (swanmain.ftn:6916-6920); SWAN
          # refuses quadruplets without wind at error level 2, accepted explicitly (as in the nl_triad decks)
          "SET MAXERR 3", OFF["w"], "BREAKING CONSTANT 1.0 0.73", "FRICTION JONSWAP CONSTANT 0.038", STOPC.format(n=15)]
         + outputs("m1b_surf", [(300, 750), (1200, 750), (1500, 375), (1500, 750), (2000, 750), (2600, 750), (2800, 1125)],
                   ROI + " DISBOT", ROI + " DISBOT"),
    branches=["SSURF BB<1 partial breaking", "SSURF BB>=1", "SSURF no dissipation (QB=0)", "SINTGRL EMAX rescale",
              "action limiter PHILIM (IQUAD=2)", "RESCALE of negative action"])

CASES["m1b_spherical"] = dict(
    title="spherical coordinates (COORD SPHERICAL CCM, KSPHER=1) with refraction: DSPHER on every computed task, "
          "quirk Q3 (DSPHER accumulates CAD outside the sweep sector); transport only, sources off",
    files={"m1b_spherical.bot": field(40, 30, bot_sph)},
    deck=["COORDINATES SPHERICAL CCM",
          "CGRID 0. 28. 0. 0.4 0.3 40 30 " + SPEC,
          "INPGRID BOTTOM 0. 28. 0. 40 30 0.01 0.01", "READINP BOTTOM 1. 'm1b_spherical.bot' 3 0 FREE",
          "BOUND SHAPESPEC JONSWAP 3.3 PEAK DSPR DEGREES", "BOUNDSPEC SIDE W CCW CONSTANT PAR 2.0 12.0 30. 20.",
          OFF["q"], OFF["w"], OFF["b"], STOPC.format(n=12)]
         + outputs("m1b_spherical", [(0.05, 28.15), (0.2, 28.05), (0.2, 28.15), (0.3, 28.25), (0.35, 28.15)],
                   "HS TM01 RTP DIR DSPR", "HS TM01 RTP TPS DIR DSPR"),
    branches=["DSPHER (KSPHER>0, IREFR/=0)", "Q3 out-of-sector CAD read by DSPHER"])

CASES["m1b_wind_cap"] = dict(
    title="wind + whitecapping: GEN3 WESTH (Yan/Westhuysen wind IWIND=5, IWCAP=7), PRECOR (iteration 1 = GEN2 "
          "IWIND=2 IWCAP=0, restored in iteration 2), no swell, calm upwind band + dry island (zero-energy wet tasks: Q2)",
    files={"m1b_wind_cap.bot": field(40, 30, bot_wind), "m1b_wind_cap.wnd": wind_file(40, 30, wind_uv)},
    deck=["CGRID 0. 0. 0. 20000. 15000. 40 30 " + SPEC,
          "INPGRID BOTTOM 0. 0. 0. 40 30 500. 500.", "READINP BOTTOM 1. 'm1b_wind_cap.bot' 3 0 FREE",
          "INPGRID WIND 0. 0. 0. 40 30 500. 500.", "READINP WIND 1. 'm1b_wind_cap.wnd' 3 0 FREE",
          "GEN3 WESTH", OFF["q"], OFF["b"], STOPC.format(n=15)]
         + outputs("m1b_wind_cap", [(2000, 7500), (6000, 7500), (14000, 7500), (19000, 7500), (19000, 2000)],
                   "HS TM01 RTP DIR DSPR WIND GENWIND DISWCAP", "HS TM01 RTP TPS DIR DSPR WIND GENWIND DISWCAP"),
    branches=["PRECOR iteration 1 WNDPAR (IWIND=2)", "SWIND5 (IWIND=5) from iteration 2", "SWCAP IWCAP=7",
              "Q2 zero-energy wet tasks"])

CASES["m1b_wcap_calm"] = dict(
    title="CONTROL cold all-calm whitecapping: m1b_wind_cap geometry with a calm wind field and no boundary: GEN3 WESTH "
          "(IWIND=5, IWCAP=7 from iteration 2), every wet task has zero energy (SINTGRL leaves ACTOT EDRKTOT EKTOT ETOT1 "
          "ETOT2 ETOT4 SIGM_WAM unassigned, swancom1.ftn:5831-5886); the savepoint must not serialise them",
    files={"m1b_wcap_calm.bot": field(40, 30, bot_wind), "m1b_wcap_calm.wnd": wind_file(40, 30, lambda i, j: (0.0, 0.0))},
    deck=["CGRID 0. 0. 0. 20000. 15000. 40 30 " + SPEC,
          "INPGRID BOTTOM 0. 0. 0. 40 30 500. 500.", "READINP BOTTOM 1. 'm1b_wcap_calm.bot' 3 0 FREE",
          "INPGRID WIND 0. 0. 0. 40 30 500. 500.", "READINP WIND 1. 'm1b_wcap_calm.wnd' 3 0 FREE",
          "GEN3 WESTH", OFF["q"], OFF["b"], STOPC.format(n=4)]
         + outputs("m1b_wcap_calm", [(2000, 7500), (14000, 7500), (19000, 2000)], "HS TM01 DIR WIND", "HS TM01 DIR WIND"),
    branches=["SWCAP IWCAP=7 on zero-energy tasks (early return, swancom2.ftn:2468-2472)", "M_WCAP moments withheld"],
    control=True)

for _case, _tri, _t in (("m1b_nl_triad", "TRIAD DCTA", "DCTA (ITRIAD=5)"), ("m1b_nl_triad_lta", "TRIAD LTA", "LTA (ITRIAD=1)")):
    CASES[_case] = dict(
        title=f"nonlinear interactions: QUAD (IQUAD=2 DIA, SWSNL2) + {_t} + BREAKING over a shallow shoal (Ursell "
              "gate of the quadruplets taken both ways, QTRI2 non-zero); no wind (SET MAXERR 3: SWAN's 'quadruplets with zero "
              "wind not recommended' error accepted), no whitecapping",
        files={f"{_case}.bot": field(50, 30, bot_triad)},
        deck=["CGRID 0. 0. 0. 2000. 1200. 50 30 " + SPEC,
              "INPGRID BOTTOM 0. 0. 0. 50 30 40. 40.", f"READINP BOTTOM 1. '{_case}.bot' 3 0 FREE",
              "BOUND SHAPESPEC JONSWAP 3.3 PEAK DSPR DEGREES", "BOUNDSPEC SIDE W CCW CONSTANT PAR 1.6 12.0 5. 15.",
              # SWAN refuses quadruplets without wind at error level 2 (swanmain.ftn check): allow it explicitly
              "SET MAXERR 3", OFF["w"], _tri, STOPC.format(n=12)]
             + outputs(_case, [(200, 600), (900, 600), (1200, 600), (1500, 600), (1900, 600)],
                       "HS TM01 RTP DIR DSPR QB REDQUAD REDTRIAD", "HS TM01 RTP TPS DIR DSPR QB REDQUAD REDTRIAD"),
        branches=["SWSNL2 IQUAD=2 (URSELL < PTRIAD(3))", "quadruplets skipped (URSELL >= PTRIAD(3))", f"triads {_t}"])

for _case, _bot, _par, _wind, _pts, _t in (
        ("m1b_roi_surfspot_a", bot_roi_a, "1.8 12.0 12. 18.", "WIND 6. 200.",
         [(100, 500), (850, 300), (900, 500), (950, 625), (1150, 500), (1300, 400)],
         "beach break: 10 m -> beach over a crescentic bar with a rip channel; long swell, light offshore-oblique wind"),
        ("m1b_roi_surfspot_b", bot_roi_b, "2.5 14.0 25. 12.", "WIND 9. 330.",
         [(100, 500), (700, 300), (800, 600), (1000, 250), (1100, 700), (1350, 900)],
         "reef point break: sloping reef shelf with a channel and a dry rock outcrop; long oblique swell, cross-onshore wind")):
    CASES[_case] = dict(
        title=f"ADR-0005 ROI / F1 calibration fixture (fresh, untouched): {_t}; full physics GEN3 WESTH + BREAKING + "
              "FRICTION + TRIAD (DCTA) + QUAD, wet/dry shoreline; ROI fields HS TM01 RTP TPS DIR DSPR QB DISSURF UBOT",
        files={f"{_case}.bot": field(60, 40, _bot)},
        deck=["CGRID 0. 0. 0. 1500. 1000. 60 40 " + SPEC,
              "INPGRID BOTTOM 0. 0. 0. 60 40 25. 25.", f"READINP BOTTOM 1. '{_case}.bot' 3 0 FREE",
              _wind, "BOUND SHAPESPEC JONSWAP 3.3 PEAK DSPR DEGREES", f"BOUNDSPEC SIDE W CCW CONSTANT PAR {_par}",
              "GEN3 WESTH", "BREAKING CONSTANT 1.0 0.73", "FRICTION JONSWAP CONSTANT 0.038", "TRIAD DCTA",
              STOPC.format(n=15)]
             + outputs(_case, _pts, ROI + " DISBOT DISWCAP GENWIND REDQUAD REDTRIAD", ROI),
        branches=["full physics", "breaking / incipient / no breaking", "wet-dry"], roi=True)


def main():
    for case, c in CASES.items():
        d = os.path.join(ROOT, "tests", "cases", case)
        os.makedirs(d, exist_ok=True)
        for n, txt in c["files"].items():
            with open(os.path.join(d, n), "w") as f:
                f.write(txt)
        with open(os.path.join(d, "INPUT.swn"), "w") as f:
            f.write(deck(case, case.replace("m1b_", "")[:16], c["deck"]))
        mpath = os.path.join(d, "case.json")
        old = json.load(open(mpath)) if os.path.exists(mpath) else {}
        m = {
            "case": case, "title": c["title"], "kind": "structured",
            "source": "lane m1b-fixtures synthetic deck (tests/m1b_fixtures/mkcases.py): analytic bathymetry/forcing, "
                      "no external data",
            "deck": "INPUT.swn", "deck_sha256": sha(os.path.join(d, "INPUT.swn")),
            "deck_origin": {"path": "tests/m1b_fixtures/mkcases.py", "sha256": sha(os.path.abspath(__file__)),
                            "changes": [f"generated; HOTFILE '{HOT}' UNFORMATTED after COMPUTE (bit-preserving output)"]},
            "inputs": [{"name": n, "src": f"tests/cases/{case}/{n}", "sha256": sha(os.path.join(d, n))} for n in sorted(c["files"])],
            "bit_preserving_outputs": [HOT, f"{case}.mat"],
            "volatile_outputs": ["PRINT", "swaninit", "norm_end", "Errfile"],
            "timeout_s": 300,
            "m1b": {"branches_targeted": c["branches"], "roi_calibration_holdout": bool(c.get("roi")),
                    "control_deck": bool(c.get("control"))},
        }
        # measured fields survive only while the deck and its inputs are unchanged: a changed deck is a new fixture whose
        # reference is adopted afresh from a serial run (caseman.py adopt refuses to overwrite an existing reference)
        same = old.get("deck_sha256") == m["deck_sha256"] and old.get("inputs") == m["inputs"]
        for k in ("grid", "effective_options", "flags", "iteration_option_switch", "iterations",
                  "accuracy_log_last", "reference", "notes", "savepoints"):
            if k in old and same:
                m[k] = old[k]
        with open(mpath, "w") as f:
            json.dump(m, f, indent=1)
            f.write("\n")
    print("m1b manifests written:", ", ".join(CASES))


if __name__ == "__main__":
    main()
