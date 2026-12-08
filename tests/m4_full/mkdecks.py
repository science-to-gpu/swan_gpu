#!/usr/bin/env python3
"""Generate the six lane m4-curv-currents-prep decks (curvilinear OPTG=3 and ambient current ICUR=1) with analytic,
deterministic inputs (no external data) into tests/cases/<case>/.

  mkdecks.py                write INPUT.swn + input files of all six cases (and a case.json skeleton if none exists)
  mkdecks.py --control DIR  write the current-OFF / Cartesian-control twins into DIR/<case>_ctl/ (branch proof only)

Every number is printed with repr-stable formatting so the generated files are byte-reproducible.
"""
import json, math, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
CASES = ["m4_curv_cart_prop", "m4_curv_cart_fullphys", "m4_curv_sph_fullphys",
         "m4_curr_opposing", "m4_curr_oblique_fullphys", "m4_curr_curv"]


def fmt(v):
    return "%.6f" % v


def block(rows):
    """rows: list (iy) of lists (ix); idla 3 = rows from low y to high y, one row per line"""
    return "".join(" ".join(fmt(v) for v in r) + "\n" for r in rows)


# ---- grids ---------------------------------------------------------------------------------------------------------
def bay_grid(mx, my, r0=4200.0, r1=1200.0, a0=15.0, a1=75.0, x0=500.0, y0=300.0, wobble=0.0):
    """curved bay: ix runs from offshore (r0) to the shore (r1), iy along the arc a0..a1 degrees (rotating metric)."""
    X, Y = [], []
    for iy in range(my + 1):
        rx, ry = [], []
        for ix in range(mx + 1):
            r = r0 + (r1 - r0) * ix / mx
            a = math.radians(a0 + (a1 - a0) * iy / my + wobble * math.sin(math.pi * ix / mx))
            rx.append(x0 + r * math.cos(a))
            ry.append(y0 + r * math.sin(a))
        X.append(rx)
        Y.append(ry)
    return X, Y


def bay_depth(mx, my, dmax=22.0, dmin=0.6, bar=0.0):
    D = []
    for iy in range(my + 1):
        row = []
        for ix in range(mx + 1):
            s = ix / mx
            t = iy / my
            d = dmax * (1.0 - s) ** 1.3 + dmin + 1.5 * math.sin(2.5 * math.pi * t) * (1.0 - s)
            if bar:
                d -= bar * math.exp(-((s - 0.7) / 0.06) ** 2)
            row.append(max(d, -0.5) if bar else d)
        D.append(row)
    return D


def sph_grid(mx, my):
    """curvilinear lon/lat grid west of Tenerife: a bent, sheared fan (degrees)"""
    X, Y = [], []
    for iy in range(my + 1):
        rx, ry = [], []
        for ix in range(mx + 1):
            s, t = ix / mx, iy / my
            rx.append(-17.05 + 0.30 * s + 0.04 * math.sin(math.pi * t) + 0.02 * t)
            ry.append(28.05 + 0.22 * t + 0.05 * s * s - 0.03 * math.sin(math.pi * s) * t)
        X.append(rx)
        Y.append(ry)
    return X, Y


# ---- decks ---------------------------------------------------------------------------------------------------------
HEAD = "$ lane m4-curv-currents-prep synthetic deck {case} (tests/m4_full/mkdecks.py)\n$\n"
OUT = ("BLOCK 'COMPGRID' NOHEAD '{case}.mat' LAYOUT 3 XP YP DEP HS TM01 RTP DIR DSPR {extra}\n"
       "COMPUTE\nHOTFILE 'swg_final.hot' UNFORMATTED\nSTOP\n")


def deck(case, control=False):
    files = {}
    mx, my = 30, 20
    L = ["PROJ '%s' 'M4'\n" % case[:16], HEAD.format(case=case)]
    curv = case.startswith("m4_curv") or case == "m4_curr_curv"
    cur = case.startswith("m4_curr")
    if control and cur:
        cur = False
    extra = ""
    if case == "m4_curv_sph_fullphys":
        L.append("COORDINATES SPHERICAL CCM\n")
    L.append("SET DEPMIN 0.05 NAUTICAL\n" if case == "m4_curv_sph_fullphys" else "SET DEPMIN 0.05\n")
    if curv:
        if case == "m4_curv_sph_fullphys":
            X, Y = sph_grid(mx, my)
        else:
            X, Y = bay_grid(mx, my, wobble=(6.0 if case == "m4_curv_cart_fullphys" else 0.0))
        L.append("CGRID CURVILINEAR %d %d EXC -999. -999. CIRCLE 36 0.05 1.0 24\n" % (mx, my))
        files[case + ".grd"] = block(X) + block(Y)
        L.append("READGRID COORDINATES 1. '%s.grd' 3 0 0 FREE\n" % case)
        if case == "m4_curv_sph_fullphys":
            D = [[30.0 * (1.0 - ix / mx) ** 1.2 + 0.8 + 2.0 * math.sin(math.pi * iy / my) for ix in range(mx + 1)]
                 for iy in range(my + 1)]
        else:
            D = bay_depth(mx, my, bar=(1.2 if case == "m4_curv_cart_fullphys" else 0.0))
        L.append("INPGRID BOTTOM CURVILINEAR 0 0 %d %d EXC -999.\n" % (mx, my))
        files[case + ".bot"] = block(D)
        L.append("READINP BOTTOM 1. '%s.bot' 3 0 FREE\n" % case)
        if cur:  # m4_curr_curv: rip-like offshore jet + longshore drift on the curvilinear grid
            UX, UY = [], []
            for iy in range(my + 1):
                ux, uy = [], []
                for ix in range(mx + 1):
                    s, t = ix / mx, iy / my
                    a = math.atan2(Y[iy][ix] - 300.0, X[iy][ix] - 500.0)
                    rip = 0.7 * math.exp(-((t - 0.5) / 0.12) ** 2) * math.sin(math.pi * s)   # outward (offshore)
                    lng = 0.35 * s * s                                                       # along the arc
                    ux.append(rip * math.cos(a) - lng * math.sin(a))
                    uy.append(rip * math.sin(a) + lng * math.cos(a))
                UX.append(ux)
                UY.append(uy)
            L.append("INPGRID CURRENT CURVILINEAR 0 0 %d %d EXC -999.\n" % (mx, my))
            files[case + ".cur"] = block(UX) + block(UY)
            L.append("READINP CURRENT 1. '%s.cur' 3 0 FREE\n" % case)
            extra = "VEL"
        L.append("BOUND SHAPESPEC JONSWAP 3.3 PEAK DSPR DEGREES\n")
        if case == "m4_curv_sph_fullphys":
            L.append("BOUNDSPEC SEGMENT IJ 0 0 0 %d CONSTANT PAR 1.6 10.0 290. 20.\n" % my)   # nautical: from WNW
        else:
            L.append("BOUNDSPEC SEGMENT IJ 0 0 0 %d CONSTANT PAR 1.2 9.0 225. 25.\n" % my)
    else:
        if case == "m4_curr_opposing":
            mx, my, dx, dy = 40, 12, 50.0, 50.0
            D = [[12.0 - 9.0 * ix / mx for ix in range(mx + 1)] for iy in range(my + 1)]
        else:  # m4_curr_oblique_fullphys
            mx, my, dx, dy = 35, 30, 40.0, 40.0
            D = [[max(14.0 * (1.0 - ix / mx) + 0.4 - 1.0 * math.exp(-((ix / mx - 0.75) / 0.05) ** 2), -0.3)
                  for ix in range(mx + 1)] for iy in range(my + 1)]
        L.append("CGRID 0. 0. 0. %s %s %d %d CIRCLE 36 0.05 %s 24\n"
                 % (fmt(mx * dx), fmt(my * dy), mx, my, "0.5" if case == "m4_curr_opposing" else "1.0"))
        L.append("INPGRID BOTTOM 0. 0. 0. %d %d %s %s\n" % (mx, my, fmt(dx), fmt(dy)))
        files[case + ".bot"] = block(D)
        L.append("READINP BOTTOM 1. '%s.bot' 3 0 FREE\n" % case)
        if cur:
            UX, UY = [], []
            for iy in range(my + 1):
                ux, uy = [], []
                for ix in range(mx + 1):
                    s, t = ix / mx, iy / my
                    if case == "m4_curr_opposing":   # opposing jet (-x), strongest on the centre line, spun up shoreward
                        ux.append(-0.9 * math.exp(-((t - 0.5) / 0.25) ** 2) * (0.3 + 0.7 * s))
                        uy.append(0.05 * math.sin(2.0 * math.pi * s) * (t - 0.5))
                    else:                            # oblique longshore current peaking inside the bar + weak return flow
                        v = 0.9 * math.exp(-((s - 0.8) / 0.08) ** 2) * (0.6 + 0.4 * t)
                        ux.append(-0.15 * math.sin(math.pi * t) * s + 0.2 * v)
                        uy.append(v)
                UX.append(ux)
                UY.append(uy)
            L.append("INPGRID CURRENT 0. 0. 0. %d %d %s %s\n" % (mx, my, fmt(dx), fmt(dy)))
            files[case + ".cur"] = block(UX) + block(UY)
            L.append("READINP CURRENT 1. '%s.cur' 3 0 FREE\n" % case)
            extra = "VEL"
        L.append("BOUND SHAPESPEC JONSWAP 3.3 PEAK DSPR DEGREES\n")
        if case == "m4_curr_opposing":
            L.append("BOUNDSPEC SIDE W CCW CONSTANT PAR 1.0 6.0 0. 15.\n")
        else:
            L.append("BOUNDSPEC SIDE W CCW CONSTANT PAR 1.4 8.0 20. 25.\n")
    # physics
    if case == "m4_curv_cart_prop":
        L.append("OFF QUAD\nOFF WCAP\nOFF BREA\n")
    elif case == "m4_curr_opposing":
        # a following wind is required: GEN3 quadruplets with zero wind stop SWAN 41.51 with error level 2
        # ("It is not recommended to use quadruplets in combination with zero wind conditions", first oracle run 08:48Z)
        L.append("WIND 6. 0.\nGEN3 KOMEN\nBREAKING\n")
    elif case == "m4_curr_oblique_fullphys":
        L.append("WIND 10. 60.\nGEN3 KOMEN\nBREAKING\nFRICTION COLLINS 0.015 0.01\nTRIAD\n")
    elif case == "m4_curv_sph_fullphys":
        L.append("WIND 12. 30.\nGEN3 KOMEN\nBREAKING\nFRICTION JONSWAP\nTRIAD\n")
    else:  # m4_curv_cart_fullphys, m4_curr_curv
        L.append("WIND 11. 250.\nGEN3 KOMEN\nBREAKING\nFRICTION JONSWAP\nTRIAD\n")
    L.append("NUM STOPC 0.005 0.01 0.005 99.5 STAT 8\n")
    L.append(OUT.format(case=case, extra=extra).replace(" \n", "\n"))
    return "".join(L), files


def write_case(case, d, control=False):
    os.makedirs(d, exist_ok=True)
    text, files = deck(case, control)
    with open(os.path.join(d, "INPUT.swn"), "w") as f:
        f.write(text)
    for n, c in files.items():
        with open(os.path.join(d, n), "w") as f:
            f.write(c)
    return files


def main(argv):
    if argv[:1] == ["--control"]:
        for c in CASES:
            if c.startswith("m4_curr"):
                write_case(c, os.path.join(argv[1], c + "_ctl"), control=True)
        return 0
    for c in CASES:
        d = os.path.join(ROOT, "tests", "cases", c)
        files = write_case(c, d)
        cj = os.path.join(d, "case.json")
        if not os.path.exists(cj):
            m = {"case": c, "title": c, "kind": "structured",
                 "source": "lane m4-curv-currents-prep synthetic deck (tests/m4_full/mkdecks.py): analytic inputs, no external data",
                 "deck": "INPUT.swn", "deck_sha256": "",
                 "deck_origin": {"path": "tests/m4_full/mkdecks.py", "sha256": "",
                                 "changes": ["generated; HOTFILE 'swg_final.hot' UNFORMATTED after COMPUTE (bit-preserving output)"]},
                 "inputs": [{"name": n, "src": "tests/cases/%s/%s" % (c, n), "sha256": ""} for n in sorted(files)],
                 "bit_preserving_outputs": ["swg_final.hot", c + ".mat"],
                 "volatile_outputs": ["PRINT", "swaninit", "norm_end", "Errfile"], "timeout_s": 300}
            with open(cj, "w") as f:
                json.dump(m, f, indent=1)
                f.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
