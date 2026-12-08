#!/usr/bin/env python3
"""V4-PROD Layer-2 rotation decks + rotation-invariance judge (lane m1b-f1-v4-ratify; CPU only, no GPU command).

  v4_rot.py gen   [--check]                      write (or verify byte for byte) tests/cases/m1b_rot90, m1b_rot180 and the
                                                 0-degree companion deck tests/v4_prod/rot0/INPUT.swn from the base deck
  v4_rot.py judge --runs R --variant V [--serial-variant serial] --out doc.json
                                                 rotation-invariance document of variant V (runs R/m1b_rot{0,90,180}-V)

Base deck: tests/cases/m1b_roi_surfspot_a (full physics: GEN3 WESTH wind + whitecapping, DIA, BREAKING, FRICTION, TRIAD DCTA,
wet/dry shoreline; Cartesian CGRID ALPC = 0, 25 m x 25 m meshes, CIRCLE 36 bins of 10 deg).  The rotation R_k (k = 1: +90 deg
counter-clockwise, k = 2: +180 deg) is a rigid motion of the whole problem in the (unchanged, ALPC = 0) problem frame:

  k = 1: x' = Ly - y, y' = x      (Ly = 1000 m)  ->  CGRID 0 0 0 1000 1500 40 60, bottom new[j'][i'] = old[40 - i'][j']
  k = 2: x' = Lx - x, y' = Ly - y (Lx = 1500 m)  ->  CGRID 0 0 0 1500 1000 60 40, bottom new[j'][i'] = old[40 - j'][60 - i']

Directions (Cartesian convention, counter-clockwise from +x) rotate by +90 k deg: WIND 200 -> 290 / 20, BOUNDSPEC PAR
direction 12 -> 102 / 192, boundary side W -> S / E (the W side x = 0 maps to y' = 0 resp. x' = Lx).  SWAN's CIRCLE bins are
SPCDIR(ID) = ALPC + DDIR/2 + (ID-1) DDIR (swanpre1.ftn:1782, 4849), so +90 k deg is exactly +9 k bins of 10 deg: the hotfile
spectrum maps as AC2'(ID + 9k mod 36) = AC2(ID).  Bathymetry values are copied as TEXT (no re-rounding), the computational
grid points coincide with bottom grid points (identical 25 m spacing, origin 0), so SWAN's interpolated depth is the same
number at the same physical point.

Output requests of the three decks are LADDS-free (no IVTYPE 7, 9, 54-57, >= 60: swanpre2.ftn:1423-1426) so that
m1pos_admissible (src/point/m1pos_case.cpp review section 3.4, LADDS fixture list) admits them on the GPU: XP YP DEP HS TM01
RTP DIR DSPR QB UBOT.  TPS (TPsmoo, peak-fit row requires a co-located peak witness that no non-identical candidate supplies:
V4_PROD_GPU.md section 4) and the ADDDIS source terms are studied separately (F1_V4_RATIFY.md section 4), not here.  Output
requests never change the solve: the 0-degree companion's hotfile must equal the base case's pinned serial reference
hotfile byte for byte (row `companion_solve_identity`).

The invariance judge (per variant V, against the SAME variant's 0-degree run and against serial32) -- see `judge`.
"""
import argparse
import hashlib
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v4lib as L  # noqa: E402

BASE = "m1b_roi_surfspot_a"
ROT_CASES = {1: "m1b_rot90", 2: "m1b_rot180"}
ROT_DIR = os.path.join(L.HERE, "rot")
COMPANION = os.path.join(ROT_DIR, "m1b_rot0.swn")
OUT_Q = "XP YP DEP HS TM01 RTP DIR DSPR QB UBOT"
# linear family (`_lin`): propagation + refraction + JONSWAP bottom friction only -- the physics on which serial SWAN 41.51
# is rotation-invariant to FP32 rounding [M] (F1_V4_RATIFY.md section 2); like the admitted m1b_sbot: OFF QUAD / WCAP / BREA,
# no WIND / GEN3 / BREAKING / TRIAD line, no QB output (ISURF = 0: oracle quirk Q1 refusal)
LIN_DROP = ("WIND", "GEN3", "BREAKING", "TRIAD")
LIN_OFF = ("OFF QUAD", "OFF WCAP", "OFF BREA")
OUT_Q_LIN = "XP YP DEP HS TM01 RTP DIR DSPR UBOT"
LADDS_KEYS = ("DISS", "LEA", "DISB", "DISSU", "DISW", "DISV", "GENE", "GENW", "REDI", "REDQ", "REDT", "PROPA", "PROPX",
              "PROPT", "PROPS", "RADS", "NPL", "LWAVP", "DISTU", "TURB", "DISM", "DISSW", "DISI", "AICE", "HICE", "REDB",
              "REDC", "HBIG", "GAMMA", "BIPH", "PTHS", "PT02HS", "PT03HS", "PT04HS", "PT05HS", "PT06HS", "PT07HS", "TPS")
SIDE_ROT = {"W": "S", "S": "E", "E": "N", "N": "W"}
MDC_SHIFT_PER_K = 9          # 90 deg / DDIR (10 deg); asserted against the base deck's CIRCLE line


def _fmt(v):
    """Deck number in the base deck's style: integers with a trailing '.', else repr."""
    return f"{int(v)}." if float(v).is_integer() else repr(float(v))


class Base:
    def __init__(self, root=L.ROOT):
        d = os.path.join(root, "tests", "cases", BASE)
        self.deck = open(os.path.join(d, "INPUT.swn")).read()
        self.bot_name = f"{BASE}.bot"
        self.bot_text = open(os.path.join(d, self.bot_name)).read()
        self.rows = [ln.split() for ln in self.bot_text.splitlines() if ln.strip()]
        lines = self.deck.splitlines()
        get = lambda kw: [ln for ln in lines if ln.split() and ln.split()[0].upper() == kw]
        cg = get("CGRID")[0].split()
        # CGRID xpc ypc alpc xlenc ylenc mxc myc CIRCLE mdc flow fhigh msc
        self.xpc, self.ypc, self.alpc, self.xlen, self.ylen = (float(x) for x in cg[1:6])
        self.mx, self.my = int(cg[6]), int(cg[7])
        assert cg[8].upper() == "CIRCLE" and int(cg[9]) == 36, "base deck must be CIRCLE 36"
        assert self.xpc == 0 and self.ypc == 0 and self.alpc == 0, "base CGRID must start at the origin with ALPC = 0"
        self.cg_tail = cg[8:]
        ig = get("INPGRID")[0].split()
        assert ig[1].upper() == "BOTTOM" and [float(x) for x in ig[2:5]] == [0, 0, 0]
        assert int(ig[5]) == self.mx and int(ig[6]) == self.my and float(ig[7]) == float(ig[8]) == self.xlen / self.mx == self.ylen / self.my
        self.d = float(ig[7])
        assert len(self.rows) == self.my + 1 and all(len(r) == self.mx + 1 for r in self.rows), "bottom file shape"
        ri = get("READINP")[0].split()
        assert ri[1].upper() == "BOTTOM" and ri[4:7] == ["3", "0", "FREE"], "bottom read layout must be IDLA 3 FREE"
        wi = get("WIND")[0].split()
        self.wind = (float(wi[1]), float(wi[2]))
        bs = get("BOUNDSPEC")[0].split()
        # BOUNDSPEC SIDE <side> CCW CONSTANT PAR hs per dir dspr
        assert bs[1].upper() == "SIDE" and bs[4].upper() == "CONSTANT" and bs[5].upper() == "PAR"
        self.bside, self.bpar = bs[2].upper(), [float(x) for x in bs[6:10]]
        pts = get("POINTS")[0].split()
        self.pname = pts[1]
        xy = [float(x) for x in pts[2:]]
        self.points = list(zip(xy[0::2], xy[1::2]))
        assert not any("NAUTICAL" in ln.upper() for ln in lines), "Cartesian convention only"
        assert len(get("INPGRID")) == 1 and len(get("READINP")) == 1, "one input grid (bottom) only"
        self.lines = lines


def rot_point(b, k, x, y):
    for _ in range(k):
        Lx, Ly = (b.xlen, b.ylen) if _ % 2 == 0 else (b.ylen, b.xlen)
        x, y = Ly - y, x
    return x, y


def rot_rows(rows, k):
    """rows[j][i] (j = y index from the bottom, IDLA 3) -> rotated rows, values kept as text."""
    a = np.array(rows, dtype=object)
    for _ in range(k):
        a = a[::-1, :].T          # new[j'][i'] = old[ny-1-i'][j']   (x' = Ly - y, y' = x)
    return [list(r) for r in a]


def deck_for(b, k, name, lin=False, files=None):
    """The rotated deck text (k = 0: the 0-degree companion with the rotation decks' output requests).
    lin: the linear-physics variant (LIN_DROP removed, LIN_OFF before COMPUTE, OUT_Q_LIN); files: output file stem."""
    files = files or name
    outq = OUT_Q_LIN if lin else OUT_Q
    mx, my = (b.mx, b.my) if k % 2 == 0 else (b.my, b.mx)
    xl, yl = (b.xlen, b.ylen) if k % 2 == 0 else (b.ylen, b.xlen)
    side = b.bside
    for _ in range(k):
        side = SIDE_ROT[side]
    wdir = (b.wind[1] + 90.0 * k) % 360.0
    hs, per, bdir, dspr = b.bpar
    bdir = (bdir + 90.0 * k) % 360.0
    pts = [rot_point(b, k, x, y) for x, y in b.points]
    out = []
    for ln in b.lines:
        w = ln.split()
        kw = w[0].upper() if w else ""
        if lin and kw in LIN_DROP:
            continue
        if kw == "PROJ" and k == 0 and not lin:
            out.append(ln)                       # the project id is written into the hotfile header: companion keeps it
        elif kw == "PROJ":
            out.append(f"PROJ '{name[4:]}{'_lin' if lin else ''}' 'M1B'")
        elif ln.startswith("$ lane"):
            out.append(f"$ lane m1b-f1-v4-ratify rotation deck {files}: base {BASE} rotated by {90 * k} deg"
                       + (" (linear physics: propagation + refraction + friction)" if lin else "") + " (tests/v4_prod/v4_rot.py gen)")
        elif k == 0 and not lin and kw in ("CGRID", "INPGRID", "READINP", "WIND", "BOUNDSPEC", "POINTS"):
            out.append(ln)                       # the companion keeps every solve line of the base deck verbatim
        elif kw == "CGRID":
            out.append(f"CGRID 0. 0. 0. {_fmt(xl)} {_fmt(yl)} {mx} {my} " + " ".join(b.cg_tail))
        elif kw == "INPGRID":
            out.append(f"INPGRID BOTTOM 0. 0. 0. {mx} {my} {_fmt(b.d)} {_fmt(b.d)}")
        elif kw == "READINP":
            out.append(f"READINP BOTTOM 1. '{ROT_CASES[k]}.bot' 3 0 FREE" if k else ln)
        elif kw == "WIND":
            out.append(f"WIND {_fmt(b.wind[0])} {_fmt(wdir)}")
        elif kw == "BOUNDSPEC":
            out.append(f"BOUNDSPEC SIDE {side} CCW CONSTANT PAR {_fmt(hs)} {_fmt(per)} {_fmt(bdir)} {_fmt(dspr)}")
        elif kw == "POINTS":
            out.append(f"POINTS {b.pname} " + " ".join(f"{_fmt(x)} {_fmt(y)}" for x, y in pts))
        elif kw == "BLOCK":
            out.append(f"BLOCK 'COMPGRID' NOHEAD '{files}.mat' LAYOUT 3 {outq}")
        elif kw == "TABLE":
            out.append(f"TABLE {b.pname} HEAD '{files}.tab' {outq}")
        elif kw == "SPEC":
            continue
        elif lin and kw == "COMPUTE":
            out += list(LIN_OFF) + [ln]
        else:
            out.append(ln)
    return "\n".join(out) + "\n"


def solve_lines(deck):
    """Lines that define the solve (output requests and comments removed): companion vs base proof."""
    keep = []
    for ln in deck.splitlines():
        w = ln.split()
        if not w or w[0].startswith("$") or w[0].upper() in ("PROJ", "BLOCK", "TABLE", "SPEC", "POINTS"):
            continue
        keep.append(ln)
    return keep


def ladds_free(deck):
    """Output quantities of every BLOCK / TABLE request outside the registered LADDS-free set ([] = admitted outputs)."""
    bad = []
    allowed = set(OUT_Q.split())
    for ln in deck.splitlines():
        w = ln.split()
        if w and w[0].upper() in ("BLOCK", "TABLE"):
            up = [x.upper() for x in w]
            q = w[up.index("LAYOUT") + 2:] if "LAYOUT" in up else w[4:]
            bad += [x for x in q if x.upper() not in allowed or any(x.upper().startswith(k) for k in LADDS_KEYS)]
    return bad


def case_json(b, k, name, deck, bot_text, root=L.ROOT, old=None):
    sha = lambda s: hashlib.sha256(s.encode()).hexdigest()
    base_m = L.load_strict(os.path.join(root, "tests", "cases", BASE, "case.json"))
    m = {
        "case": name,
        "title": f"V4-PROD Layer-2 rotation deck: {BASE} (full physics GEN3 WESTH + BREAKING + FRICTION + TRIAD DCTA + QUAD, "
                 f"wet/dry shoreline) rotated by {90 * k} deg as a rigid motion of bathymetry, grid, wind, boundary and output "
                 f"points; LADDS-free outputs XP YP DEP HS TM01 RTP DIR DSPR QB UBOT",
        "kind": "structured",
        "source": "lane m1b-f1-v4-ratify generated deck (tests/v4_prod/v4_rot.py gen): exact rotation of a synthetic "
                  "m1b-fixtures deck, no external data",
        "deck": "INPUT.swn",
        "deck_sha256": sha(deck),
        "deck_origin": {
            "path": f"tests/cases/{BASE}/INPUT.swn",
            "sha256": base_m["deck_sha256"],
            "generator": "tests/v4_prod/v4_rot.py",
            "changes": [
                f"rigid rotation by {90 * k} deg (x' = Ly - y, y' = x applied {k} times): CGRID / INPGRID extents and mesh "
                "counts, bottom array (values copied as text), WIND and BOUNDSPEC directions + 90 k deg, boundary side, "
                "output POINTS",
                f"output requests replaced by the LADDS-free set {OUT_Q} (no SPEC), file names {name}.*",
                "HOTFILE 'swg_final.hot' UNFORMATTED after COMPUTE kept (bit-preserving output)",
            ],
        },
        "inputs": [{"name": f"{name}.bot", "src": f"tests/cases/{name}/{name}.bot", "sha256": sha(bot_text)}],
        "bit_preserving_outputs": ["swg_final.hot", f"{name}.mat"],
        "volatile_outputs": ["PRINT", "swaninit", "norm_end", "Errfile"],
        "timeout_s": 300,
        "m1b": {"branches_targeted": ["full physics", "breaking / incipient / no breaking", "wet-dry",
                                      f"sweep quadrants permuted by {90 * k} deg"],
                "rotation_of": BASE, "rotation_deg": 90 * k, "roi_calibration_holdout": False, "control_deck": False},
    }
    if old:                                     # keep the measured fields recorded by `caseman.py adopt`
        for key in ("grid", "effective_options", "flags", "iteration_option_switch", "iterations", "accuracy_log_last", "reference"):
            if key in old:
                m[key] = old[key]
    return m


def generate(check=False, root=L.ROOT):
    b = Base(root)
    assert 360 // int(b.cg_tail[1]) * MDC_SHIFT_PER_K == 90 and 360 % int(b.cg_tail[1]) == 0, "90 deg must be 9 bins"
    want = {}
    comp = deck_for(b, 0, "m1b_rot0")
    want[os.path.relpath(COMPANION, root)] = comp
    for k in (0, 1, 2):
        nm = f"m1b_rot{90 * k}_lin"
        want[os.path.relpath(os.path.join(ROT_DIR, nm + ".swn"), root)] = deck_for(b, k, ROT_CASES.get(k, "m1b_rot0"), lin=True, files=nm)
    for k, name in ROT_CASES.items():
        deck = deck_for(b, k, name)
        bot = "\n".join(" ".join(r) for r in rot_rows(b.rows, k)) + "\n"
        d = os.path.join("tests", "cases", name)
        want[os.path.join(d, "INPUT.swn")] = deck
        want[os.path.join(d, f"{name}.bot")] = bot
        cj = os.path.join(root, d, "case.json")
        old = L.load_strict(cj) if os.path.exists(cj) else None
        want[os.path.join(d, "case.json")] = json.dumps(case_json(b, k, name, deck, bot, root, old), indent=1) + "\n"
    # proofs that hold for every generated deck
    probs = []
    if solve_lines(comp) != solve_lines(b.deck):
        probs.append("companion solve lines differ from the base deck")
    for rel, txt in want.items():
        if rel.endswith(".swn") and ladds_free(txt):
            probs.append(f"{rel}: LADDS output requested {ladds_free(txt)}")
    if probs:
        raise SystemExit("[v4-rot] " + "; ".join(probs))
    bad = []
    for rel, txt in want.items():
        p = os.path.join(root, rel)
        if check:
            cur = open(p).read() if os.path.exists(p) else None
            if rel.endswith("case.json") and cur is not None:
                # the measured fields (grid, options, reference) are owned by caseman adopt: compare generated keys only
                c, w = L.loads_strict(cur), L.loads_strict(txt)      # r1 (Neon Pass-1 minor): strict JSON on committed files
                if not isinstance(c, dict):
                    bad.append(rel)
                    continue
                if {k_: v for k_, v in c.items() if k_ in w} != w or "reference" not in c:
                    bad.append(rel)
            elif cur != txt:
                bad.append(rel)
        else:
            os.makedirs(os.path.dirname(p), exist_ok=True)
            with open(p, "w") as f:
                f.write(txt)
    if check:
        print(f"[v4-rot] check: {len(want) - len(bad)}/{len(want)} generated files identical" + (f"; differ: {bad}" if bad else ""))
        return 0 if not bad else 1
    print(f"[v4-rot] wrote {len(want)} files")
    return 0


# ------------------------------------------------------------------------------------------------ rotation maps
def rot_grid(a, k):
    """(myc, mxc) MAT array of the 0-degree run -> the array the k-rotated run must deliver."""
    a = np.asarray(a)
    for _ in range(k):
        a = a[::-1, :].T
    return a


def rot_coords(xp, yp, k, lx, ly):
    """Expected (Xp, Yp) arrays of the rotated run from the 0-degree run's arrays (rigid motion, exact in FP32)."""
    x, y = np.asarray(xp, np.float64), np.asarray(yp, np.float64)
    a, b_ = lx, ly
    for _ in range(k):
        x, y = rot_grid(b_ - y, 1), rot_grid(x, 1)
        a, b_ = b_, a
    return x, y


def hot_grid(h):
    """Hotfile dict -> (mxc, myc) index grid of active points (-1 = inactive) and AC2 (mdc, msc, npts) float64."""
    g = -np.ones((h["myc"], h["mxc"]), int)
    g[h["iy"] - 1, h["ix"] - 1] = np.arange(len(h["ix"]))
    return g, np.asarray(h["ac2"], np.float64)


def ac2_rotated(h0, k):
    """AC2 of the 0-degree hotfile mapped onto the k-rotated grid (spatial rotation + direction roll by 9 k bins)."""
    g0, a0 = hot_grid(h0)
    g = rot_grid(g0, k)
    return g, np.roll(a0, MDC_SHIFT_PER_K * k, axis=0)



# ------------------------------------------------------------------------------------------------ invariance judge
DEGS = ("0", "90", "180")
FAMS = ("full", "lin")
REPORT_OBS = ("Hsig", "Tm01", "Dir", "Dspr", "Ubot", "Qb", "RTpeak")
ENERGETIC_OBS = ("Dir", "Dspr", "Tm01")


def run_dir(runs, fam, deg, v):
    return os.path.join(runs, f"rot-{fam}{deg}-{v}")


class Runs:
    """Lazy loader of one variant's rotation runs; `override[(fam, deg)] = {"mat": fields, "hot": hot dict}` and
    `drop = {(fam, deg)}` inject the self-test mutants (test_v4_judge.py rotation_negatives)."""

    def __init__(self, runs, v, rot, override=None, drop=()):
        self.runs, self.v, self.rot, self.ov, self.drop, self.c = runs, v, rot, override or {}, set(drop), {}

    def dir(self, fam, deg):
        return run_dir(self.runs, fam, deg, self.v)

    def have(self, fam, deg):
        d = self.dir(fam, deg)
        m = os.path.join(d, self.rot["families"][fam]["decks"][deg]["mat"])
        return (fam, deg) not in self.drop and ((fam, deg) in self.ov or (os.path.isfile(m) and os.path.isfile(os.path.join(d, "swg_final.hot"))))

    def mat(self, fam, deg):
        if "mat" in self.ov.get((fam, deg), {}):
            return self.ov[(fam, deg)]["mat"]
        k = ("mat", fam, deg)
        if k not in self.c:
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                self.c[k] = L.mat_fields(os.path.join(self.dir(fam, deg), self.rot["families"][fam]["decks"][deg]["mat"]))
        return self.c[k]

    def hot(self, fam, deg):
        if "hot" in self.ov.get((fam, deg), {}):
            return self.ov[(fam, deg)]["hot"]
        k = ("hot", fam, deg)
        if k not in self.c:
            self.c[k] = L.hot(os.path.join(self.dir(fam, deg), "swg_final.hot"))
        return self.c[k]


def _expected(m0, k, f, lx, ly):
    if f in ("Xp", "Yp"):
        x, y = rot_coords(m0["Xp"], m0["Yp"], k, lx, ly)
        return x if f == "Xp" else y
    e = rot_grid(m0[f], k)
    return (e + 90.0 * k) % 360.0 if f == "Dir" else e


def _diff(f, c, e):
    return L.circ_diff(c, e) if f == "Dir" else np.abs(np.asarray(c, np.float64) - np.asarray(e, np.float64))


def _stat(d, sel, extra=None):
    v = np.where(sel & np.isfinite(d), d, np.nan)
    if not np.isfinite(v).any():
        return {"n": 0, "max": None}
    j = int(np.nanargmax(v))
    iy, ix = np.unravel_index(j, v.shape)
    out = {"n": int(np.isfinite(v).sum()), "max": L.finite(np.nanmax(v)), "p99": L.finite(np.nanpercentile(v, 99)),
           "median": L.finite(np.nanmedian(v)), "at_iy_ix": [int(iy) + 1, int(ix) + 1]}
    if extra:
        out.update(extra(v))
    return out


def _dims(b, base):
    """(Lx, Ly) of the grid at orientation `base` (deg string)."""
    return (b.xlen, b.ylen) if int(base) % 180 == 0 else (b.ylen, b.xlen)


def geometry_row(R0, fam, deg, k, b, base="0"):
    """Xp / Yp / Depth exact under the rigid motion, identical validity masks, identical active hotfile points."""
    m0, mk = R0.mat(fam, base), R0.mat(fam, deg)
    lx, ly = _dims(b, base)
    bad, ev = [], {}
    for f in ("Xp", "Yp", "Depth"):
        if f not in m0 or f not in mk:
            bad.append(f"{f} missing")
            continue
        e, c = _expected(m0, k, f, lx, ly), mk[f]
        same = e.shape == c.shape and np.array_equal(np.asarray(e, np.float64), np.asarray(c, np.float64), equal_nan=True)
        ev[f] = {"exact": bool(same), "shape": list(c.shape)}
        if not same:
            bad.append(f"{f} not the rigid motion")
    if "Hsig" in m0 and "Hsig" in mk:
        e = rot_grid(m0["Hsig"], k)
        mm = e.shape == mk["Hsig"].shape and np.array_equal(np.isnan(e), np.isnan(mk["Hsig"]))
        ev["validity_mask_equal"] = bool(mm)
        if not mm:
            bad.append("validity mask")
    g0, _ = hot_grid(R0.hot(fam, base))
    gk, _ = hot_grid(R0.hot(fam, deg))
    g = rot_grid(g0, k)
    ha = g.shape == gk.shape and np.array_equal(g >= 0, gk >= 0)
    ev["hot_active_set_equal"] = bool(ha)
    ev["n_active"] = int((gk >= 0).sum())
    if not ha:
        bad.append("hotfile active set")
    return {"id": f"geometry.{fam}{deg}", "observable": "rotation_geometry", "verdict": "PASS" if not bad else "FAIL", "problems": bad, **ev}


def asymmetry(Rv, fam, deg, k, b, fields=REPORT_OBS, base="0"):
    """D_V = V(rot_deg) - R_k V(rot_base) per observable (signed arrays, NaN outside the judged set) + the energetic mask."""
    m0, mk = Rv.mat(fam, base), Rv.mat(fam, deg)
    lx, ly = _dims(b, base)
    h0 = rot_grid(m0["Hsig"], k)
    hmin = float(np.sqrt(1e-3) * np.nanmax(m0["Hsig"]))
    en = np.nan_to_num(h0, nan=-1.0) >= hmin
    out = {}
    for f in fields:
        if f not in m0 or f not in mk:
            continue
        e, c = _expected(m0, k, f, lx, ly), mk[f]
        if e.shape != c.shape:
            out[f] = None
            continue
        d = ((np.asarray(c, np.float64) - e + 180.0) % 360.0 - 180.0) if f == "Dir" else np.asarray(c, np.float64) - np.asarray(e, np.float64)
        ok = np.isfinite(d) & (en if f in ENERGETIC_OBS else True)
        out[f] = np.where(ok, d, np.nan)
    return out, hmin


def ac2_rel(Rv, fam, deg, k, base="0"):
    g, a = ac2_rotated(Rv.hot(fam, base), k)
    gk, ak = hot_grid(Rv.hot(fam, deg))
    if g.shape != gk.shape or not np.array_equal(g >= 0, gk >= 0):
        return None
    sel = g >= 0
    A, B = a[:, :, g[sel]], ak[:, :, gk[sel]]
    pk = float(np.abs(A).max())
    return float(np.abs(A - B).max() / pk) if pk > 0 else float(np.abs(A - B).max())


def lin_row(Rv, deg, k, b, bounds, base="0"):
    D, hmin = asymmetry(Rv, "lin", deg, k, b, fields=tuple(x for x in bounds if x != "hot.AC2_rel"), base=base)
    rows, bad = {}, []
    for f, bd in bounds.items():
        if f == "hot.AC2_rel":
            v = ac2_rel(Rv, "lin", deg, k, base)
        else:
            a = D.get(f)
            # r1 (Neon Pass-1 A3): an observable with no finite judged value is unjudged (None -> FAIL), never a vacuous 0.0
            v = None if a is None or not np.isfinite(a).any() else float(np.nanmax(np.abs(a)))
        ok = v is not None and v <= bd
        rows[f] = {"max_abs": None if v is None else L.finite(v), "bound": bd, "verdict": "PASS" if ok else "FAIL"}
        if not ok:
            bad.append(f)
    rid = f"lin_invariance.{deg}" if base == "0" else f"lin_invariance.{base}to{deg}"
    return {"id": rid, "observable": "rotation_invariance", "verdict": "PASS" if not bad else "FAIL",
            "failed": bad, "hmin_m": L.finite(hmin), "observables": rows}


def full_row(Rv, Rs, deg, k, b):
    """REPORT: asymmetry of V on the full-physics decks and (candidate) its excess over serial32's own asymmetry."""
    D, hmin = asymmetry(Rv, "full", deg, k, b)
    out = {"id": f"full_asymmetry.{deg}", "observable": "rotation_report", "verdict": "PASS", "report": True, "hmin_m": L.finite(hmin)}
    q0 = rot_grid(Rv.mat("full", "0").get("Qb"), k) if "Qb" in Rv.mat("full", "0") else None
    dep = rot_grid(Rv.mat("full", "0")["Depth"], k)
    st = {}
    for f, d in D.items():
        if d is None:
            continue
        sel = np.isfinite(d)
        st[f] = _stat(np.abs(d), sel)
        if f == "Hsig":
            big = sel & (np.abs(np.nan_to_num(d)) > 0.01)
            st[f]["n_gt_1cm"] = int(big.sum())
            if q0 is not None:
                st[f]["n_gt_1cm_saturated_breaking"] = int((big & (np.nan_to_num(q0) == 1.0)).sum())
                outside = sel & ~(np.nan_to_num(q0) == 1.0)
                st[f]["outside_saturated_breaking"] = _stat(np.abs(d), outside)
            st[f]["depth_range_gt_1cm"] = [L.finite(np.nanmin(dep[big])), L.finite(np.nanmax(dep[big]))] if big.any() else None
    out["asymmetry"] = st
    out["hot.AC2_rel"] = None if ac2_rel(Rv, "full", deg, k) is None else L.finite(ac2_rel(Rv, "full", deg, k))
    if Rs is not None and Rs.v != Rv.v:
        Ds, _ = asymmetry(Rs, "full", deg, k, b)
        ex = {}
        for f, d in D.items():
            if d is None or Ds.get(f) is None or Ds[f].shape != d.shape:
                continue
            e = np.abs(d - Ds[f]) if f != "Dir" else np.abs(((d - Ds[f]) + 180.0) % 360.0 - 180.0)
            ex[f] = _stat(e, np.isfinite(e))
        out["excess_over_serial32"] = ex
    return out


def companion_row(Rs, root=L.ROOT):
    man = L.load_strict(os.path.join(root, "tests", "cases", BASE, "case.json"))
    want = man["reference"]["outputs"].get("swg_final.hot")
    p = os.path.join(Rs.dir("full", "0"), "swg_final.hot")
    got = L.sha256(p) if os.path.isfile(p) and ("full", "0") not in Rs.drop else None
    if ("full", "0") in Rs.ov and "hot_sha256" in Rs.ov[("full", "0")]:
        got = Rs.ov[("full", "0")]["hot_sha256"]
    return {"id": "companion_solve_identity", "observable": "rotation_geometry", "verdict": "PASS" if got == want and want else "FAIL",
            "reference_sha256": want, "companion_sha256": got}


def registered_binding(rot, fam, deg):
    """(case, deck_edit lines) that run_anchor.sh records in run.json for the registered rotation run <fam><deg>."""
    f = rot["families"][fam]
    dk = f["decks"][deg]
    want = []
    if dk["deck"]:
        want.append(f"deck_override {dk['deck_sha256']}")
    if f["forced_iterations"]:
        want.append(f"forced_iterations {f['forced_iterations']} stopc {f['forced_stopc']} npnts {f['forced_npnts']} replace_num")
    return dk["case"], want


def run_binding(name, man=None):
    """r1 (Neon Pass-1 A4): run directory name rot-<fam><deg>-<variant> -> registered (case, deck_edit), or None if the name
    is not a registered rotation run of the manifest."""
    man = man or L.load_strict(os.path.join(L.HERE, "v4_manifest.json"))
    rot = man.get("rotation") or {}
    m = re.fullmatch(r"rot-(full|lin)(0|90|180)-([a-z0-9]+)", str(name))
    if not m or m.group(1) not in (rot.get("families") or {}) or m.group(2) not in rot["families"][m.group(1)].get("decks", {}):
        return None
    return registered_binding(rot, m.group(1), m.group(2))


GATE_VERDICTS = ("PASS", "FAIL", "INCOMPLETE")
CENSUS_IDS = ("census", "row_census")          # the judge's own census rows (always INCOMPLETE, never in a PASS document)


def doc_problems(d, v, fail_closed=()):
    """r1 (Neon Pass-1 A1/A2): structural + consistency validation of a rotation document rot/<v>.json against the judge's
    contract -> list of problems ([] = valid).  Exact expected_ids(v) once each (+ only the judge's INCOMPLETE census rows),
    variant == v, list[dict] rows with registered verdicts, report=True only on full_asymmetry rows, the document verdict
    equal to the judge's combination of its rows (a PASS document has every row PASS), and every verified FAIL-CLOSED run
    listed in a census row of a non-PASS document."""
    if not isinstance(d, dict):
        return ["document is not an object"]
    bad = []
    if d.get("variant") != v:
        bad.append(f"variant {d.get('variant')!r} != {v!r}")
    if d.get("verdict") not in GATE_VERDICTS:
        bad.append(f"verdict {d.get('verdict')!r} not registered")
    rows = d.get("rows")
    if not (isinstance(rows, list) and rows and all(isinstance(r, dict) for r in rows)):
        return bad + ["rows is not a non-empty list of objects"]
    ids = [r.get("id") for r in rows]
    if not all(isinstance(i, str) for i in ids):
        return bad + ["row without a string id"]
    if len(ids) != len(set(ids)):
        bad.append(f"duplicate row ids {sorted({i for i in ids if ids.count(i) > 1})[:4]}")
    exp = expected_ids(v)
    lack, extra = sorted(exp - set(ids)), sorted(set(ids) - exp - set(CENSUS_IDS))
    if lack:
        bad.append(f"rows missing {lack[:4]} ({len(lack)})")
    if extra:
        bad.append(f"unexpected rows {extra[:4]}")
    for r in rows:
        if r.get("verdict") not in GATE_VERDICTS:
            bad.append(f"{r['id']}: verdict {r.get('verdict')!r} not registered")
        if r["id"] in CENSUS_IDS and r.get("verdict") != "INCOMPLETE":
            bad.append(f"{r['id']}: census row {r.get('verdict')!r} != INCOMPLETE")
        if "report" in r and not (r["report"] is True and r["id"].startswith("full_asymmetry.")):
            bad.append(f"{r['id']}: report flag {r['report']!r} on a gated row")
    if bad:
        return bad
    import v4_judge as J
    gated = [r for r in rows if r.get("report") is not True]
    want = J.combine(gated) if gated else "INCOMPLETE"
    if want == "PASS" and any(r["verdict"] != "PASS" for r in rows):
        want = "INCOMPLETE"
    if d["verdict"] != want:
        bad.append(f"verdict {d['verdict']} != {want} combined from the rows")
    if d["verdict"] == "PASS" and any(r["verdict"] != "PASS" for r in rows):
        bad.append("PASS document with a non-PASS row")
    fc = sorted(set(fail_closed))
    if fc:
        listed = {x for r in rows if r["id"] == "census" for x in (r.get("missing_runs") or []) if isinstance(x, str)}
        if d["verdict"] == "PASS":
            bad.append(f"PASS document although FAIL-CLOSED runs {fc} produced no evidence")
        if not set(fc) <= listed:
            bad.append(f"FAIL-CLOSED runs {sorted(set(fc) - listed)} not in the census row")
    return bad


def binding_problems(R_, fam, deg, rot):
    """The manifest's deck registration replaces swgcmp's case binding: run.json deck_edit of the run must be exactly the
    registered edit (deck_override <sha> for an override deck, forced count + replace_num for a forced family)."""
    exp_case, want = registered_binding(rot, fam, deg)
    if (fam, deg) in R_.ov:
        return []
    try:
        rj = L.load_strict(os.path.join(R_.dir(fam, deg), "run.json"))
    except Exception as e:                                              # noqa: BLE001
        return [f"{R_.v}: run.json unreadable {e}"[:120]]
    de = rj.get("deck_edit") if isinstance(rj, dict) else None
    got = [x for x in de if x] if isinstance(de, list) else de
    bad = [] if got == want else [f"{R_.v}: deck_edit {got} != registered {want}"]
    if not isinstance(rj, dict) or rj.get("case") != exp_case:
        bad.append(f"{R_.v}: case {rj.get('case')} != {exp_case}")
    return bad


def f1_state_row(Rs, Rv, fam, deg, rot):
    """Registered state comparator (swgcmp core, state.freerun.proposed.json) on swg_final.hot, candidate vs serial32."""
    rid = f"f1_state.{fam}{deg}"
    try:
        from swgcmp import api, core
        from swgcmp.loaders import load_file
        tp = os.path.join(L.ROOT, "tests", "tolerances", "state.freerun.proposed.json")
        tab = L.load_strict(tp)
        opts = dict(tab["fixtures"][rot["fixture"]]["effective_options"])
        if fam == "lin":
            opts["breaking"] = False
        bad = binding_problems(Rs, fam, deg, rot) + binding_problems(Rv, fam, deg, rot)
        if "hot" in Rv.ov.get((fam, deg), {}) and "hot_path" not in Rv.ov[(fam, deg)]:
            # an in-memory state (self-test) without a hotfile cannot be compared: never PASS
            return {"id": rid, "observable": "rotation_f1_state", "verdict": "FAIL" if bad else "INCOMPLETE", "why": "override state without hotfile", "binding": bad}
        cp = Rv.ov.get((fam, deg), {}).get("hot_path") or os.path.join(Rv.dir(fam, deg), "swg_final.hot")
        doc = core.compare(load_file(os.path.join(Rs.dir(fam, deg), "swg_final.hot")), load_file(cp), api.load_tolerances(tp),
                           case=None, options=opts)
        ok = doc.get("verdict") == "PASS" and not bad
        return {"id": rid, "observable": "rotation_f1_state", "verdict": "PASS" if ok else "FAIL", "table": "state.freerun.proposed.json",
                "options": opts, "binding": bad, "fail_reasons": (doc.get("fail_reasons") or [])[:6], "fields_compared": doc.get("fields_compared"),
                "worst": json.loads(json.dumps(doc.get("worst"), default=str))}
    except Exception as e:                                              # noqa: BLE001 - any comparator failure fails closed
        return {"id": rid, "observable": "rotation_f1_state", "verdict": "FAIL", "why": f"comparator error {type(e).__name__}: {e}"[:300]}


def expected_ids(v):
    ids = {f"geometry.{f}{d}" for f in FAMS for d in ("90", "180")} | {f"lin_invariance.{d}" for d in ("90", "180", "90to180")}
    ids |= {f"full_asymmetry.{d}" for d in ("90", "180")} | {f"{p}.{f}{d}" for p in ("layer2", "f1_state") for f in FAMS for d in DEGS}
    return ids | ({"companion_solve_identity"} if v == "serial" else set())


def judge(runs, v, serial_runs, man=None, override=None, drop=(), serial_override=None, layer2=True):
    """Rotation document of variant v (runs/rot-<fam><deg>-<v>) against serial32 (serial_runs/rot-<fam><deg>-serial)."""
    import v4_judge as J
    man = man or L.load_strict(os.path.join(L.HERE, "v4_manifest.json"))
    rot = man["rotation"]
    b = Base()
    Rv = Runs(runs, v, rot, override, drop)
    Rs = Rv if v == "serial" and serial_runs == runs and not serial_override else Runs(serial_runs, "serial", rot, serial_override)
    rows = []
    have = {(fam, deg, tag): R_.have(fam, deg) for fam in FAMS for deg in DEGS for R_, tag in ((Rv, "v"), (Rs, "s"))}
    missing = sorted({f"rot-{f}{d}-{v if t == 'v' else 'serial'}" for (f, d, t), h in have.items() if not h})

    def need(rid, obs, keys):
        lack = [f"rot-{f}{d}-{v if t == 'v' else 'serial'}" for f, d, t in keys if not have[(f, d, t)]]
        if lack:
            rows.append({"id": rid, "observable": obs, "verdict": "INCOMPLETE", "missing_runs": lack})
        return not lack
    if missing:
        rows.append({"id": "census", "observable": "rotation_census", "verdict": "INCOMPLETE", "missing_runs": missing})
    if v == "serial" and need("companion_solve_identity", "rotation_geometry", [("full", "0", "s")]):
        rows.append(companion_row(Rs))
    for fam in FAMS:
        for deg, k in (("90", 1), ("180", 2)):
            if need(f"geometry.{fam}{deg}", "rotation_geometry", [(fam, "0", "v"), (fam, deg, "v")]):
                try:
                    rows.append(geometry_row(Rv, fam, deg, k, b))
                except Exception as e:                                  # noqa: BLE001 - an unjudgeable geometry fails closed
                    rows.append({"id": f"geometry.{fam}{deg}", "observable": "rotation_geometry", "verdict": "FAIL", "why": f"{type(e).__name__}: {e}"[:200]})
    for base, deg, k in (("0", "90", 1), ("0", "180", 2), ("90", "180", 1)):
        rid = f"lin_invariance.{deg}" if base == "0" else f"lin_invariance.{base}to{deg}"
        if need(rid, "rotation_invariance", [("lin", base, "v"), ("lin", deg, "v")]):
            try:
                rows.append(lin_row(Rv, deg, k, b, rot["lin_invariance"]["bounds"], base=base))
            except Exception as e:                                      # noqa: BLE001
                rows.append({"id": rid, "observable": "rotation_invariance", "verdict": "FAIL", "why": f"{type(e).__name__}: {e}"[:200]})
    for deg, k in (("90", 1), ("180", 2)):
        keys = [("full", "0", "v"), ("full", deg, "v")] + ([("full", "0", "s"), ("full", deg, "s")] if v != "serial" else [])
        if need(f"full_asymmetry.{deg}", "rotation_report", keys):
            try:
                rows.append(full_row(Rv, Rs, deg, k, b))
            except Exception as e:                                      # noqa: BLE001 - a report that cannot be made is INCOMPLETE
                rows.append({"id": f"full_asymmetry.{deg}", "observable": "rotation_report", "verdict": "INCOMPLETE", "why": f"{type(e).__name__}: {e}"[:200]})
    if layer2:
        for fam in FAMS:
            f = rot["families"][fam]
            for deg in DEGS:
                if not need(f"layer2.{fam}{deg}", "rotation_layer2", [(fam, deg, "v"), (fam, deg, "s")]):
                    rows.append({"id": f"f1_state.{fam}{deg}", "observable": "rotation_f1_state", "verdict": "INCOMPLETE", "why": "run missing"})
                    continue
                try:
                    mo = Rv.ov.get((fam, deg), {}).get("mat")
                    d = J.layer2(Rs.dir(fam, deg), Rv.dir(fam, deg), f"rot-{fam}{deg}", man=man, census=rot["census"][fam + deg],
                                 fixture=rot["fixture"], forced=f["forced_iterations"] or None, mat_override=mo, swgcmp=False)
                    rows.append({"id": f"layer2.{fam}{deg}", "observable": "rotation_layer2", "verdict": d["verdict"], "failed": d["failed"],
                                 "rows": [{k_: r.get(k_) for k_ in ("id", "verdict", "fail_reasons", "why", "max_abs_pp", "serial_stop",
                                                                     "candidate_stop", "registered") if k_ in r}
                                          for r in d["rows"] if not r.get("deferred")]})
                except Exception as e:                                  # noqa: BLE001
                    rows.append({"id": f"layer2.{fam}{deg}", "observable": "rotation_layer2", "verdict": "FAIL", "why": f"{type(e).__name__}: {e}"[:200]})
                rows.append(f1_state_row(Rs, Rv, fam, deg, rot))
    gated = [r for r in rows if not r.get("report")]
    verdict = J.combine(gated) if gated else "INCOMPLETE"
    rep = [r for r in rows if r.get("report") and r["verdict"] != "PASS"]
    if rep and verdict == "PASS":
        verdict = "INCOMPLETE"
    lack = sorted(expected_ids(v) - {r["id"] for r in rows})
    if lack:                                                            # the census of the document: nothing may vanish
        rows.append({"id": "row_census", "observable": "rotation_census", "verdict": "INCOMPLETE", "missing_rows": lack})
        verdict = "INCOMPLETE" if verdict == "PASS" else verdict
    return {"tool": "v4_rot judge", "variant": v, "verdict": verdict, "rows": rows,
            "failed": sorted({r["id"] for r in rows if r["verdict"] == "FAIL"}),
            "rule": "PROPOSED v4_manifest.json rotation (geometry exact, lin_invariance bounds, layer2 vs serial32 at every orientation; full_asymmetry REPORT)"}


def plan(man=None, variants=("serial",)):
    """Shell job lines: <run dir name> <case> <deck or -> <deck sha256 or -> <forced iterations> <npnts> <stopc with _>."""
    man = man or L.load_strict(os.path.join(L.HERE, "v4_manifest.json"))
    rot = man["rotation"]
    out = []
    for v in variants:
        for fam in FAMS:
            f = rot["families"][fam]
            for deg in DEGS:
                d = f["decks"][deg]
                out.append(" ".join([f"rot-{fam}{deg}-{v}", d["case"], d["deck"] or "-", d["deck_sha256"] or "-", str(f["forced_iterations"]),
                                     f.get("forced_npnts", "-"), (f.get("forced_stopc") or "-").replace(" ", "_")]))
    return out

def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gen")
    g.add_argument("--check", action="store_true")
    j = sub.add_parser("judge")
    j.add_argument("--runs", required=True)
    j.add_argument("--variant", required=True)
    j.add_argument("--serial-runs", required=True)
    j.add_argument("--out", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--variant", action="append", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "gen":
        return generate(check=a.check)
    if a.cmd == "plan":
        print("\n".join(plan(variants=a.variant)))
        return 0
    d = judge(a.runs, a.variant, a.serial_runs)
    L.dump(d, a.out)
    print(f"[v4-rot] {a.variant}: {d['verdict']} failed {d['failed'][:6]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
