#!/usr/bin/env python3
"""Oracle cases, engine plans and scoring of the full-physics inverse-batch gate (lane m2-inverse-fullphys,
scripts/gate_m2_inverse_fullphys.sh). Every evidence file is strict JSON (loads_strict: no NaN/Infinity/1e309, no
duplicate keys); every receipt is written atomically and bound to its inputs (sha256), never a bare .done.

  gate_m2fp.py prep    <work> <swangpu> [--jobs N]   decks -> pristine serial SWAN 41.51 hotfiles + PRINT (oracle) and
                                                     dispatch-entry capsules (hosted front end); resumable per case
  gate_m2fp.py plans   <work>                        batch_fp_tool plans of every engine run
  gate_m2fp.py check   <work> <run>                  one tool result vs the oracle -> res/check_<run>.json
  gate_m2fp.py score   <work> <gate.json>            aggregate -> gate.json, exit 0 iff PASS
  gate_m2fp.py selftest <work> <out.json>            the scorer must FAIL on tampered copies of the evidence (the 21 Sol r1
                                                     probes + consistent forgeries) and the oracle cache on changed inputs
  gate_m2fp.py asan    <work>                        verdict of the ASan + UBSan run from its raw receipts -> res/asan_fp.json
  gate_m2fp.py clean   <work>                        delete oracle / cap / dumps / run of <work> (validated paths only)

Decks (all full M1-POS physics: wind SWIND5 + PRECOR, WCAP IWCAP=7, SBOT, FRABRE/SSURF, triads, ...):
  har   tests/cases/haringvliet01 (official SWAN test: GEN3 Westhuysen, wind 12 m/s, DCTA triads, DIA, SET LEVEL 0.3)
  nest  tests/cases/canairy_nest (spherical CCM, wind field, BOUNDNEST1, DCTA, Westhuysen, OFF QUAD, BSBT)
  fix   FIX-WD-5 synthetic Tenerife profile, 80x64, dx = 5 m, CIRCLE 36 0.04 0.5 30, NAUTICAL, wind + WCAP + DIA +
        DCTA + JONSWAP friction + breaking, wet/dry beach
  mart  TNF-MART-5 geometry, 204x223 = 45,492 nodes, dx = 5 m, same physics (SYNTHETIC bathymetry: the real hashed
        canAIry_waves bathymetry is not on this host), ITERMX 6
Variants change ONLY the bottom file (shift / pit / bump / scale / drying / rewetting); warm cases add INIT HOTSTART.
Every oracle deck writes BLOCK 'COMPGRID' (MAT-5) of DEP HS TM01 RTP TPS DIR PDIR DSPR QB UBOT URMS: the ROI of every
compared slot is checked word for word against it (SWAN's NaN pattern 0x7F800001 <-> the extractor's OVEXCV).
  *_ds*  decks also request DISSURF (Ssurf, IVTYPE 55 -> LADDS = .TRUE., the ADDDIS executor mode): kept as a separate
         subset so the main decks keep the r0 solve mode (LADDS = .FALSE.)
  *_bc*  decks replace the deck's boundary command by another boundary on the same side (custom boundary: set_boundary)
"""
import hashlib, json, os, shutil, subprocess, sys, time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "oracle", "tools"))
sys.path.insert(0, os.path.join(ROOT, "tools", "swgio"))
sys.path.insert(0, HERE)
import caseman  # noqa: E402
from hotfile import read_hotfile  # noqa: E402
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from tests.lib import swg_evidence as E  # noqa: E402  (lane m2-evlib-migrate: the ONE shared strict validator)
from gate_m2 import load_mat5, QNAMES, SENTINEL  # noqa: E402  (SWAN MAT-5 reader, SwgRoiQty -> OVSNAM, NaN pattern)

DATA = os.environ.get("SWG_DATA", "")
PIN = "bbd80445984023a905c26d6f2c684ad087bd3afe2ff33cab4f0aeef397c7302f"


def die(msg):
    print("[gate_m2fp] FAIL: " + msg, file=sys.stderr, flush=True)
    sys.exit(1)


# ---- strict evidence I/O (tests/lib/swg_evidence.py) ---------------------------------------------------------------
loads_strict = E.loads_strict   # non-finite numbers, NaN / Infinity, duplicate keys, NUL, bad UTF-8 -> StrictJSONError
sha = E.sha256_file


def _json_form(x):
    """a value in its JSON form (tuples -> lists, int keys -> str), re-read strictly (non-finite numbers / colliding keys raise)"""
    return E.loads_strict(json.dumps(x, allow_nan=False))


def load_strict(path):
    """E.load_strict of an evidence file that must be a non-empty JSON object (an empty file, [1], null, {} are refused)."""
    o = E.load_strict(path)
    if type(o) is not dict or not o:
        raise E.StrictJSONError(path + ": not a non-empty object")
    return o


def dump(path, o):
    """atomic evidence write of the JSON form of o (int keys such as budget_bytes {1: ...} become "1" exactly as json.dump
    writes them; a key collision {1: a, "1": b} raises) through E.atomic_dump_json: serialised first with allow_nan=False
    and sorted keys, same-directory temp file, fsync, rename: a killed writer never leaves a half receipt"""
    E.atomic_dump_json(_json_form(o), path, indent=1)


# ---- decks --------------------------------------------------------------------------------------------------------
def synth_bot(nx, ny, dx, seed=0):
    x = np.arange(nx) * dx
    y = np.arange(ny) * dx
    X, Y = np.meshgrid(x, y)
    L = (nx - 1) * dx
    d = 9.0 * (1.0 - X / L) ** 1.2 - 0.6                                 # beach: dry at the E edge
    d -= 1.2 * np.exp(-(((X - 0.6 * L) / (0.06 * L + dx)) ** 2))         # bar
    d += 0.3 * np.sin(2 * np.pi * Y / max(dx, (ny - 1) * dx)) * (X / L)
    d[:, 0] = np.maximum(d[:, 0], 8.0)
    return np.round(d, 3)


BLOCK_Q = "DEP HS TM01 RTP TPS DIR PDIR DSPR QB UBOT URMS"
BLOCK_LINE = "BLOCK 'COMPGRID' NOHEAD 'out.mat' LAYOUT 3 XP YP "
# custom boundaries (same side and points as the deck's own boundary, different spectra)
BND_FIX = "BOUNDSPEC SIDE W CCW VARIABLE PAR 0. 1.6 11. 250. 25. 315. 0.9 7. 280. 15."
BND_HAR = "BOUNDSPEC SIDE W CCW CONSTANT PAR 1.4 6.5 300. 25."


def with_block(deck, ds):
    q = BLOCK_Q + (" DISSURF" if ds else "")
    return deck.replace("\nCOMPUTE", "\n" + BLOCK_LINE + q + "\nCOMPUTE", 1)


def synth_deck(nx, ny, dx, itermx):
    xl, yl = (nx - 1) * dx, (ny - 1) * dx
    return "\n".join([
        "PROJ 'tnf' 'FP'",
        "$ lane m2-inverse-fullphys synthetic Tenerife-profile deck (tests/batch/gate_m2fp.py): full M1-POS physics",
        "SET NAUTICAL",
        "CGRID 0. 0. 0. %.1f %.1f %d %d CIRCLE 36 0.04 0.5 30" % (xl, yl, nx - 1, ny - 1),
        "INPGRID BOTTOM 0. 0. 0. %d %d %.1f %.1f" % (nx - 1, ny - 1, dx, dx),
        "READINP BOTTOM 1. 'bot.dat' 3 0 FREE",
        "WIND 9. 250.",
        "BOUND SHAPESPEC JONSWAP 3.3 PEAK DSPR DEGREES",
        "BOUNDSPEC SIDE W CCW CONSTANT PAR 1.2 9.0 265. 20.",
        "GEN3 WESTHUYSEN",
        "BREAKING CONSTANT 1.0 0.73",
        "FRICTION JONSWAP CONSTANT 0.038",
        "TRIADS",
        "NUM STOPC 0.005 0.01 0.005 99.5 STAT %d" % itermx,
        "COMPUTE",
        "HOTFILE 'out.hot' UNFORMATTED",
        "STOP", ""])


def coastal_deck(nx, ny, dx):  # positive control of the release refusal: the coastal slice the shipped engine admits
    # SET MAXERR 3: SWAN warns about quadruplets without wind (as tests/batch/profiles.py)
    return (synth_deck(nx, ny, dx, 3).replace("WIND 9. 250.\n", "").replace("GEN3 WESTHUYSEN\n", "OFF WCAP\n")
            .replace("TRIADS\n", "").replace("SET NAUTICAL\n", "SET NAUTICAL\nSET MAXERR 3\n"))


def real_deck(case_dir):
    lines, out, cont = open(os.path.join(case_dir, "INPUT.swn")).read().splitlines(), [], False
    for ln in lines:
        u = ln.strip().upper()
        if cont:
            cont = ln.rstrip().endswith("&")
            continue
        if u.startswith(("POINTS", "TABLE", "SPEC ", "BLOCK", "TEST")):
            cont = ln.rstrip().endswith("&")
            continue
        if u.startswith("HOTFILE"):
            ln = "HOTFILE 'out.hot' UNFORMATTED"
        out.append(ln)
    return "\n".join(out) + "\n"


_input_ok = {}


def case_inputs(case_dir):
    """(name, path) of every registered input of a real case; each file must hash-match its case.json sha256 (input drift
    fails closed: the oracle record's input identity would otherwise silently follow a changed file)"""
    cj = load_strict(os.path.join(case_dir, "case.json"))
    res = []
    for i in cj["inputs"]:
        src = i["src"].replace("$SWG_DATA", DATA)
        if not os.path.isabs(src):
            src = os.path.join(ROOT, src)
        if src not in _input_ok:
            _input_ok[src] = os.path.exists(src) and sha(src) == i.get("sha256")
        if not _input_ok[src]:
            die("%s: input %s missing or not its registered sha256" % (case_dir, src))
        res.append((i["name"], src))
    return res


def deck_of(b, ds=False, bnd=False, block=True):
    """the full-physics deck of base b (BLOCK output unless block=False; ds: + DISSURF; bnd: custom boundary)"""
    B = BASES[b]
    if B["kind"] == "synth":
        d = synth_deck(B["nx"], B["ny"], B["dx"], B["itermx"])
        if bnd:
            d = d.replace("BOUNDSPEC SIDE W CCW CONSTANT PAR 1.2 9.0 265. 20.", BND_FIX)
            if BND_FIX not in d:
                die("custom boundary not applied to " + b)
    else:
        d = real_deck(os.path.join(ROOT, B["dir"]))
        if bnd:
            if b != "har":
                die("no custom boundary for " + b)
            lines = d.splitlines()
            idx = [j for j, ln in enumerate(lines) if ln.strip().upper().startswith("BOU SIDE W")]
            if len(idx) != 1:
                die("har: boundary command not found")
            lines[idx[0]] = BND_HAR
            d = "\n".join(lines) + "\n"
    return with_block(d, ds) if block else d


# case -> description. 'bot' = bottom file name of the deck, 'exc' = its exception value, 'shape' = (ny, nx) of the
# bottom input grid, 'wlev' = SET LEVEL of the deck.
BASES = {
    "har": dict(kind="real", dir="tests/cases/haringvliet01", bot="f31hari.bot", exc=-99.0, shape=(117, 88), wlev=0.30),
    "nest": dict(kind="real", dir="tests/cases/canairy_nest", bot="nest.bot", exc=-999.0, shape=(246, 315), wlev=0.0),
    "fix": dict(kind="synth", nx=80, ny=64, dx=5.0, itermx=15, bot="bot.dat", exc=None, shape=(64, 80), wlev=0.0),
    "mart": dict(kind="synth", nx=204, ny=223, dx=5.0, itermx=6, bot="bot.dat", exc=None, shape=(223, 204), wlev=0.0),
}
NVAR = {"har": 8, "nest": 4, "fix": 8, "mart": 2}


def base_bot_values(b):
    B = BASES[b]
    if B["kind"] == "synth":
        return synth_bot(B["nx"], B["ny"], B["dx"]).astype(np.float64)
    src = dict(case_inputs(os.path.join(ROOT, B["dir"])))[B["bot"]]
    v = np.array(open(src).read().split(), dtype=np.float64)
    ny, nx = B["shape"]
    if v.size != nx * ny:
        die("%s: bottom has %d values, expected %d" % (b, v.size, nx * ny))
    return v.reshape(ny, nx)


def variant_bot(b, i):
    """deterministic bathymetry variant i of base b (i = 0: the base itself). Depth positive downwards."""
    d = base_bot_values(b).copy()
    B = BASES[b]
    if i == 0:
        return d
    mask = np.ones_like(d, dtype=bool) if B["exc"] is None else (d != B["exc"])
    ny, nx = d.shape
    Y, X = np.mgrid[0:ny, 0:nx]
    rng = np.random.default_rng(1000 * i + len(b))

    def bump(a, cx, cy, w):
        return a * np.exp(-(((X - cx) / w) ** 2 + ((Y - cy) / w) ** 2))
    ops = {
        1: lambda: d + 0.4,                                                          # deeper: rewetting at the shore
        2: lambda: d - 0.35,                                                         # shallower: drying at the shore
        3: lambda: d + bump(-1.5, 0.55 * nx, 0.5 * ny, 0.08 * nx + 2),               # shoal (island-like)
        4: lambda: d * 0.92,
        5: lambda: d + bump(2.0, 0.45 * nx, 0.3 * ny, 0.06 * nx + 2),                # pit
        6: lambda: d * 1.06 - 0.2,
        7: lambda: d + 0.25 * np.sin(2 * np.pi * X / nx * 3) + rng.uniform(-0.05, 0.05, d.shape),
    }
    v = ops[i]()
    return np.where(mask, np.round(v, 3), d)


def fmt_bot(d):
    return "\n".join(" ".join("%.3f" % x for x in row) for row in d) + "\n"


# oracle / capsule cases: name -> dict(b = base, i = bathymetry variant, hot = hot source case or None, ds, bnd,
# oracle = run the serial oracle, cap = write a dispatch-entry capsule)
def cases():
    c = {}

    def add(name, b, i, hot=None, ds=False, bnd=False, oracle=True, cap=None):
        c[name] = dict(b=b, i=i, hot=hot, ds=ds, bnd=bnd, oracle=oracle, cap=(hot is None) if cap is None else cap)
    for b, n in NVAR.items():
        for i in range(n):
            add("%s_v%d" % (b, i), b, i)
    add("har_w1", "har", 1, hot="har_v0")   # WARM: group 0 updated v0 -> v1, its own v0 state (rewetting continuation)
    add("har_r2", "har", 2, hot="har_v0")   # RESET_FROM: slot of group v2 seeded from slot v0's state (drying)
    add("fix_w2", "fix", 2, hot="fix_v0")   # WARM on the FIX-WD-5 deck (drying continuation)
    # DISSURF subset (LADDS = .TRUE.): base decks of their own (the capsule differs: JDSXS column, ADDDIS mode)
    add("har_ds0", "har", 0, ds=True)
    add("nest_ds0", "nest", 0, ds=True)
    add("fix_ds0", "fix", 0, ds=True)
    add("fix_ds2", "fix", 2, ds=True)
    add("mart_ds0", "mart", 0, ds=True)   # MART DISSURF: two distinct synthetic seabeds, each compared (Sol r1 #7)
    add("mart_ds1", "mart", 1, ds=True)
    # custom boundary (set_boundary): cold, cold_verify after an update, WARM / RESET_FROM continuation
    add("har_bc0", "har", 0, bnd=True)
    add("fix_bc0", "fix", 0, bnd=True)
    add("fix_bc2", "fix", 2, bnd=True)
    add("fix_bcw2", "fix", 2, hot="fix_bc0", bnd=True)  # v2 + custom boundary, INIT HOTSTART from fix_bc0
    return c


CAPS = [n for n, c in cases().items() if c["cap"]]
PROFILES = {"TNF-LASA-5": (221, 377, 5.0), "TNF-MEDA-10": (351, 350, 10.0), "TNF-PORI-10": (350, 361, 10.0)}


def stage(rd, name, work):
    cs = cases().get(name, dict(b=name, i=0, hot=None, ds=False, bnd=False))
    b, i, hot = cs["b"], cs["i"], cs["hot"]
    if os.path.isdir(rd):
        safe_rmtree(rd)
    os.makedirs(rd)
    if name == "fix_coastal":
        B = BASES["fix"]
        deck = coastal_deck(B["nx"], B["ny"], B["dx"])
        bot = synth_bot(B["nx"], B["ny"], B["dx"])
    elif name in PROFILES:
        nx, ny, dx = PROFILES[name]
        deck = synth_deck(nx, ny, dx, 2)
        bot = synth_bot(nx, ny, dx)
    else:
        B = BASES[b]
        deck = deck_of(b, ds=cs["ds"], bnd=cs["bnd"])
        if B["kind"] == "real":
            for nm, src in case_inputs(os.path.join(ROOT, B["dir"])):
                if nm != B["bot"]:
                    os.symlink(src, os.path.join(rd, nm))
        bot = variant_bot(b, i)
        if hot:
            deck = deck.replace("\nCOMPUTE", "\nINIT HOTSTART 'src.hot' UNFORMATTED\nCOMPUTE", 1)
            src = os.path.join(work, "oracle", hot + ".hot")
            if not os.path.exists(src):
                die("%s: source hotfile %s missing" % (name, src))
            shutil.copyfile(src, os.path.join(rd, "src.hot"))
    if i == 0 and name not in PROFILES and name != "fix_coastal" and BASES[b]["kind"] == "real":
        os.symlink(dict(case_inputs(os.path.join(ROOT, BASES[b]["dir"])))[BASES[b]["bot"]], os.path.join(rd, BASES[b]["bot"]))
    else:
        with open(os.path.join(rd, "bot.dat" if name in PROFILES or name == "fix_coastal" else BASES[b]["bot"]), "w") as f:
            f.write(fmt_bot(bot))
    with open(os.path.join(rd, "INPUT"), "w") as f:
        f.write(deck)


def safe_rmtree(path):
    """generate -> check -> delete without a variable-path rm -rf (AGENTS.md section 3): the resolved path must lie inside
    $SWG_DATA/m2-inverse-fullphys (never that directory itself), must not be a symlink, and its leaf must be one of the
    gate's own scratch names (oracle / cap / dumps / run / roi, or a staging directory directly inside run/)."""
    if not DATA:
        die("safe_rmtree: SWG_DATA is not set")
    lane = os.path.realpath(os.path.join(DATA, "m2-inverse-fullphys"))
    if os.path.islink(path):
        die("safe_rmtree: refusing a symlink: " + path)
    real = os.path.realpath(path)
    leaf, parent = os.path.basename(real), os.path.basename(os.path.dirname(real))
    if os.path.commonpath([real, lane]) != lane or real == lane:
        die("safe_rmtree: %s is not inside %s" % (real, lane))
    if leaf not in ("oracle", "cap", "dumps", "run", "roi") and parent != "run":
        die("safe_rmtree: unexpected leaf %s" % real)
    if not os.path.exists(real):
        return False
    shutil.rmtree(real)
    return True


def run_exe(exe, rd, env, timeout):
    t0 = time.time()
    with open(os.path.join(rd, "console.log"), "w") as log:
        rc = subprocess.call(["timeout", str(timeout), exe], cwd=rd, stdout=log, stderr=subprocess.STDOUT,
                             env=dict(os.environ, **env))
    return rc, time.time() - t0


# ---- bound reuse of oracle / capsule records (Sol r1 #5) -----------------------------------------------------------
# A record may be reused (same-work resume or --oracle-cache) ONLY when (1) it parses as strict JSON with every required
# field, (2) it names this case, (3) its input identity equals the one of the freshly staged run directory: sha256 of
# EVERY effective input file (deck INPUT, bottom file, every case input - wind fields, nest boundary / spectral files -
# and the warm source hotfile src.hot) plus the oracle pin (exe sha256, cmake/oracle_pin.txt, oracle/SHA256SUMS) or, for
# a capsule, the hosted front end binary, and (4) every artifact it names hash-matches. Anything else is recomputed.
PIN_FILES = ("cmake/oracle_pin.txt", "oracle/SHA256SUMS")
ORACLE_FIELDS = ("case", "iterations", "accuracy", "exe_sha256", "inputs", "pin", "input_key", "hot_sha256", "mat_sha256")
CAPSULE_FIELDS = ("case", "capsule_sha256", "inputs", "pin", "input_key")


def staged_inputs(rd):
    """sha256 of every input file of a staged (not yet run) directory, symlinks followed"""
    out = {}
    for f in sorted(os.listdir(rd)):
        pth = os.path.join(rd, f)
        if os.path.isfile(pth):
            out[f] = sha(pth)
    return out


def oracle_pin_identity():
    d = {"exe_sha256": PIN}
    for f in PIN_FILES:
        pth = os.path.join(ROOT, f)
        d[f] = sha(pth) if os.path.exists(pth) else None
    return d


def input_key(inputs, pin):
    return hashlib.sha256(json.dumps(dict(inputs=inputs, pin=pin), sort_keys=True).encode()).hexdigest()


def reuse_ok(rec_path, name, inputs, pin, artifacts, fields):
    """(ok, why): may the record at rec_path (with its artifacts {field: path}) be reused for case `name` whose freshly
    staged inputs / pin are given?"""
    if not os.path.exists(rec_path):
        return False, "no record"
    try:
        r = load_strict(rec_path)
    except Exception as e:  # noqa: BLE001
        return False, "corrupt receipt: %s" % e
    miss = [k for k in fields if k not in r]
    if miss:
        return False, "receipt without " + ",".join(miss)
    if r["case"] != name:
        return False, "receipt of another case"
    if not isinstance(r.get("inputs"), dict) or not isinstance(r.get("pin"), dict):
        return False, "receipt inputs / pin not an object"
    if not same_json(r["pin"], pin):
        return False, "pin differs"
    if not same_json(r["inputs"], inputs) or r["input_key"] != input_key(inputs, pin):
        changed = sorted(set(k for k in set(r["inputs"]) | set(inputs) if not same_json(r["inputs"].get(k), inputs.get(k))))
        return False, "inputs differ: " + ",".join(changed)
    if "iterations" in fields and not (I(r["iterations"]) and r["iterations"] > 0):
        return False, "receipt iterations not an exact positive integer"
    if "accuracy" in fields and not (isinstance(r["accuracy"], list) and all(type(x) in (int, float) for x in r["accuracy"])):
        return False, "receipt accuracy not a list of JSON numbers"
    if any(not is_sha(r[k]) for k in fields if k.endswith("sha256")):
        return False, "receipt hash field not a sha256"
    for field, pth in artifacts.items():
        if not os.path.exists(pth) or sha(pth) != r.get(field):
            return False, "artifact %s missing or hash differs" % os.path.basename(pth)
    return True, "ok"


def drop_record(paths):
    for pth in paths:  # exact paths of one case's record + artifacts (never a directory)
        if os.path.isfile(pth) and not os.path.islink(pth):
            os.remove(pth)


def one_oracle(work, name):
    od = os.path.join(work, "oracle")
    rec_p = os.path.join(od, name + ".json")
    exe = os.path.join(ROOT, "oracle", "build", "serial", "swan.exe")
    if sha(exe) != PIN:
        die("serial oracle is not the pinned build")
    rd = os.path.join(work, "run", "o_" + name)
    stage(rd, name, work)
    inputs, pin = staged_inputs(rd), oracle_pin_identity()
    arts = lambda d: {"hot_sha256": os.path.join(d, name + ".hot"), "mat_sha256": os.path.join(d, name + ".mat")}  # noqa: E731
    # same-work resume: a record of an earlier (interrupted) run counts only if it is bound to exactly these inputs
    ok, why = reuse_ok(rec_p, name, inputs, pin, arts(od), ORACLE_FIELDS)
    if ok:
        safe_rmtree(rd)
        return
    if os.path.exists(rec_p):
        print("[gate_m2fp] oracle %s: record not reused (%s)" % (name, why), flush=True)
        drop_record([rec_p] + list(arts(od).values()))
    cache = os.environ.get("SWG_M2FP_ORACLE_CACHE", "")
    if cache:
        cd = os.path.join(cache, "oracle")
        ok, why = reuse_ok(os.path.join(cd, name + ".json"), name, inputs, pin, arts(cd), ORACLE_FIELDS)
        if ok:
            cr = load_strict(os.path.join(cd, name + ".json"))
            os.makedirs(od, exist_ok=True)
            for field, src in arts(cd).items():
                dst = arts(od)[field]
                shutil.copyfile(src, dst)
                if sha(dst) != cr[field]:
                    die("oracle cache copy of %s changed in flight" % name)
            cr["cached_from"] = os.path.abspath(cache)
            safe_rmtree(rd)
            dump(rec_p, cr)
            return
        print("[gate_m2fp] oracle %s: cache not reused (%s)" % (name, why), flush=True)
    rc, wall = run_exe(exe, rd, {}, 3000)
    if rc != 0 or not os.path.exists(os.path.join(rd, "norm_end")):
        die("oracle %s rc=%d in %s" % (name, rc, rd))
    pr = caseman.parse_print(os.path.join(rd, "PRINT"))
    if pr["severe_errors"]:
        die("oracle %s: severe errors" % name)
    if not os.path.exists(os.path.join(rd, "out.mat")):
        die("oracle %s wrote no BLOCK out.mat" % name)
    os.makedirs(od, exist_ok=True)
    shutil.copyfile(os.path.join(rd, "out.hot"), os.path.join(od, name + ".hot"))
    shutil.copyfile(os.path.join(rd, "out.mat"), os.path.join(od, name + ".mat"))
    rec = dict(case=name, iterations=pr["iterations"], accuracy=[a for a, _ in pr["accuracy_log"]], wall_s=round(wall, 3),
               exe_sha256=PIN, inputs=inputs, pin=pin, input_key=input_key(inputs, pin),
               bot_sha256=inputs.get(BASES[cases()[name]["b"]]["bot"]), deck_sha256=inputs["INPUT"],
               hot_sha256=sha(os.path.join(od, name + ".hot")), mat_sha256=sha(os.path.join(od, name + ".mat")),
               options=pr.get("effective_options", {}))
    safe_rmtree(rd)
    dump(rec_p, rec)


def one_capsule(work, name, swangpu):
    capd = os.path.join(work, "cap")
    os.makedirs(capd, exist_ok=True)
    cap = os.path.join(capd, name + ".0001.swgc")
    rec_p = os.path.join(capd, name + ".json")
    rd = os.path.join(work, "run", "c_" + name)
    stage(rd, name, work)
    inputs, pin = staged_inputs(rd), {"swangpu_sha256": sha(os.path.abspath(swangpu))}
    ok, why = reuse_ok(rec_p, name, inputs, pin, {"capsule_sha256": cap}, CAPSULE_FIELDS)
    if ok:
        safe_rmtree(rd)
        return
    if os.path.exists(rec_p):
        print("[gate_m2fp] capsule %s: record not reused (%s)" % (name, why), flush=True)
    drop_record([rec_p, cap])
    # SWG_FALLBACK=none: the release host refuses the (not gpu-validated) full-physics deck after writing the capsule
    # and stops; the capsule is the dispatch-entry state, the front end's own solve is not needed.
    rc, wall = run_exe(os.path.abspath(swangpu), rd, dict(SWG_BACKEND="cpu", SWG_CAPSULE=os.path.join(capd, name),
                                                          SWG_CAPSULE_MAX="1", SWG_FALLBACK="none"), 1800)
    if not os.path.exists(cap):
        die("capsule %s rc=%d (no capsule) in %s" % (name, rc, rd))
    dump(rec_p, dict(case=name, rc=rc, wall_s=round(wall, 3), capsule_sha256=sha(cap), inputs=inputs, pin=pin,
                     input_key=input_key(inputs, pin), deck_sha256=inputs["INPUT"]))
    safe_rmtree(rd)


def pool(jobs, items, fn):
    cpus = os.environ.get("SWG_CPUS", "0").split(",")
    jobs = max(1, min(jobs, len(cpus)))
    todo, procs = list(items), []
    while todo or procs:
        while todo and len(procs) < jobs:
            args = todo.pop(0)
            used = {c for _, c in procs}
            cpu = next(c for c in cpus if c not in used)
            p = subprocess.Popen(["nice", "-n", "19", "taskset", "-c", cpu, sys.executable, os.path.abspath(__file__)] + list(args))
            procs.append((p, cpu))
        p, cpu = procs[0]
        rc = p.wait()
        procs.pop(0)
        if rc != 0:
            for q, _ in procs:
                q.wait()
            die("job %s failed" % " ".join(p.args[-3:]))


def cmd_prep(work, swangpu, jobs):
    # wave 1: cold oracles + capsules; wave 2: warm oracles (need wave-1 hotfiles). Every case is dispatched: an existing
    # record is reused only after its input identity and artifacts are re-validated (one_oracle / one_capsule).
    C = cases()
    cold = [n for n, c in C.items() if c["oracle"] and c["hot"] is None]
    warm = [n for n, c in C.items() if c["oracle"] and c["hot"] is not None]
    capn = CAPS + ["fix_coastal"] + list(PROFILES)
    # longest first
    cold.sort(key=lambda n: {"mart": 0, "nest": 1, "har": 2, "fix": 3}[C[n]["b"]])
    items = [("_oracle", work, n) for n in cold] + [("_capsule", work, n, swangpu) for n in capn]
    print("[gate_m2fp] prep: %d cold oracles, %d capsules, %d warm oracles" % (len(cold), len(capn), len(warm)), flush=True)
    pool(jobs, items, None)
    pool(jobs, [("_oracle", work, n) for n in warm], None)
    print("[gate_m2fp] prep done", flush=True)


# ---- engine plans -------------------------------------------------------------------------------------------------
def capp(work, n):
    return os.path.join(work, "cap", n + ".0001.swgc")


BNAUT = {"har": 0, "nest": 1, "fix": 1, "mart": 1}   # SET NAUTICAL of the base deck (har: Cartesian default)


def plans(work):
    """run -> dict(lines, compares: {dump: oracle case}, rois: {roi file: oracle case}, tool: 'rel'|'val', expect)"""
    P = {}
    dd = os.path.join(work, "dumps")

    def dpath(run, s):
        return os.path.join(dd, "%s_s%d.f32" % (run, s))

    def rpath(run, s):
        return os.path.join(dd, "%s_s%d.roi" % (run, s))

    def out(L, cmp, rois, run, slot, key, oc, b):
        """dump AC2 + ROI of `slot` (file key `key`), both compared against oracle case `oc`"""
        L += ["dump %d %s" % (slot, dpath(run, key)), "roi %d %s %d 0" % (slot, rpath(run, key), BNAUT[b])]
        cmp[dpath(run, key)] = oc
        rois[rpath(run, key)] = oc

    def simple(run, b, backend, B, G, group_case, slot_group=None, mutant=0, tool="rel", base=None):
        """group g holds the bathymetry of case group_case[g] (update from its capsule unless it is the base); every slot
        cold-solved once and compared (AC2 + ROI) with its group's oracle. cuda: odd groups updated through a device
        pointer."""
        wl = BASES[b]["wlev"]
        base = base or "%s_v0" % b
        sg = "" if slot_group is None else " " + ",".join(str(x) for x in slot_group)
        L = ["create %s %s levels %d %d %r %d%s" % (capp(work, base), backend, B, G, wl, mutant, sg)]
        for g in range(G):
            if group_case[g] != base:
                L.append("update %d %s %r%s" % (g, capp(work, group_case[g]), wl, " dev" if backend == "cuda" and g % 2 == 1 else ""))
            L.append("fresh %d %s" % (g, capp(work, group_case[g])))
        for s_ in range(B):
            L.append("init %d cold" % s_)
        L.append("solve " + ",".join(str(x) for x in range(B)))
        cmp, rois = {}, {}
        sgm = slot_group if slot_group is not None else [x % G for x in range(B)]
        for s_ in range(B):
            out(L, cmp, rois, run, s_, s_, group_case[sgm[s_]], b)
        P[run] = dict(lines=L, compares=cmp, rois=rois, tool=tool, backend=backend, B=B, G=G, mutant=mutant)

    V = lambda b, i: "%s_v%d" % (b, i)  # noqa: E731
    simple("har_b1_cpu", "har", "cpu", 1, 1, [V("har", 0)])
    simple("har_b1_cuda", "har", "cuda", 1, 1, [V("har", 0)])
    simple("har_b8_cuda", "har", "cuda", 8, 8, [V("har", i) for i in range(8)])
    simple("har_g2_cuda", "har", "cuda", 8, 2, [V("har", 0), V("har", 3)], slot_group=[0, 1, 1, 0, 0, 1, 0, 1])
    simple("nest_b1_cuda", "nest", "cuda", 1, 1, [V("nest", 0)])
    simple("nest_b4_cuda", "nest", "cuda", 4, 4, [V("nest", i) for i in range(4)])
    simple("fix_b1_cpu", "fix", "cpu", 1, 1, [V("fix", 0)])
    simple("fix_b1_cuda", "fix", "cuda", 1, 1, [V("fix", 0)])
    simple("fix_b8_cuda", "fix", "cuda", 8, 8, [V("fix", i) for i in range(8)])
    simple("fix_b64_cuda", "fix", "cuda", 64, 64, [V("fix", g % 8) for g in range(64)])
    simple("mart_b2_cuda", "mart", "cuda", 2, 2, [V("mart", 0), V("mart", 1)])
    # DISSURF subset (LADDS = .TRUE., ADDDIS executor mode): Ssurf vs SWAN's .mat on every full-physics family
    simple("ds_har_cuda", "har", "cuda", 1, 1, ["har_ds0"], base="har_ds0")
    simple("ds_nest_cuda", "nest", "cuda", 1, 1, ["nest_ds0"], base="nest_ds0")
    simple("ds_fix_cuda", "fix", "cuda", 2, 2, ["fix_ds0", "fix_ds2"], base="fix_ds0")
    simple("ds_mart_cuda", "mart", "cuda", 2, 2, ["mart_ds0", "mart_ds1"], base="mart_ds0")  # two distinct seabeds

    def warm(run, b, backend, mutant=0, tool="rel"):
        """cold v0 + v2 -> RESET_FROM(v2 <- v0 state) [har only] -> update g0 v0->v_w, WARM -> rollbacks -> cold_verify"""
        wl = BASES[b]["wlev"]
        wv = 1 if b == "har" else 2
        dev = " dev" if backend == "cuda" else ""
        L = ["create %s %s levels 2 2 %r %d" % (capp(work, b + "_v0"), backend, wl, mutant),
             "update 1 %s %r%s" % (capp(work, b + "_v2"), wl, dev), "init 0 cold", "init 1 cold", "solve 0,1"]
        cmp, rois = {}, {}
        out(L, cmp, rois, run, 0, 100, b + "_v0", b)
        out(L, cmp, rois, run, 1, 101, b + "_v2", b)
        if b == "har":
            L += ["init 1 reset 0", "solve 1"]
            out(L, cmp, rois, run, 1, 102, "har_r2", b)
        L += ["update 0 %s %r" % (capp(work, "%s_v%d" % (b, wv)), wl), "fresh 0 %s" % capp(work, "%s_v%d" % (b, wv)),
              "init 0 warm", "solve 0"]
        out(L, cmp, rois, run, 0, 103, "%s_w%d" % (b, wv), b)
        # atomic rollback: failing updates leave every group and slot byte-identical (CRC before == after)
        L += ["rollback 0 nan", "rollback 1 inf", "rollback 0 shape", "rollback 0 range", "rollback 1 dry"]
        if backend == "cuda":  # the same through device pointers, and a host pointer flagged as device memory
            L += ["rollback 0 nan dev", "rollback 1 dry dev", "rollback 0 devhost"]
        # botlev = None keeps the group's CURRENT bathymetry (never the base deck's)
        L += ["update 1 none %r" % wl, "fresh 1 %s" % capp(work, b + "_v2")]
        # cold_verify of the warm finalist: same slot re-solved from COLD == the cold oracle of its bathymetry
        L += ["init 0 cold", "solve 0"]
        out(L, cmp, rois, run, 0, 104, "%s_v%d" % (b, wv), b)
        L += ["crc"]
        P[run] = dict(lines=L, compares=cmp, rois=rois, tool=tool, backend=backend, B=2, G=2, mutant=mutant,
                      rollbacks=8 if backend == "cuda" else 5)

    warm("har_warm_cpu", "har", "cpu")
    warm("har_warm_cuda", "har", "cuda")
    warm("fix_warm_cuda", "fix", "cuda")

    def bnd_fix(run, mutant=0, tool="rel"):
        """custom boundary (set_boundary from the fix_bc0 deck's capsule) on FIX-WD-5: per-slot boundary next to a
        base-boundary slot of the same group, RESET_FROM and WARM continuation keep it, cold_verify after a bathymetry
        update keeps it, set_boundary(none) returns to the base deck's rows; 4 failing set_boundary probes"""
        cb = capp(work, "fix_bc0")
        L = ["create %s cuda levels 3 2 0.0 %d 0,1,0" % (capp(work, "fix_v0"), mutant),
             "update 1 %s 0.0 dev" % capp(work, "fix_v2"), "fresh 1 %s" % capp(work, "fix_v2"),
             "boundary 0 %s" % cb, "boundary 1 %s" % cb, "init 0 cold", "init 1 cold", "init 2 cold", "solve 0,1,2"]
        cmp, rois = {}, {}
        out(L, cmp, rois, run, 0, 0, "fix_bc0", "fix")    # custom boundary, base bathymetry
        out(L, cmp, rois, run, 1, 1, "fix_bc2", "fix")    # custom boundary, v2 bathymetry (device-pointer update)
        out(L, cmp, rois, run, 2, 2, "fix_v0", "fix")     # same group as slot 0, base boundary
        L += ["init 1 reset 0", "solve 1"]                 # v2 deck with custom boundary hot-started from fix_bc0
        out(L, cmp, rois, run, 1, 11, "fix_bcw2", "fix")
        L += ["bndprobe 0 shape", "bndprobe 0 nan", "bndprobe 1 neg", "bndprobe 2 xy"]
        L += ["update 0 %s 0.0" % capp(work, "fix_v2"), "fresh 0 %s" % capp(work, "fix_v2"), "init 0 warm", "solve 0"]
        out(L, cmp, rois, run, 0, 10, "fix_bcw2", "fix")  # WARM after the update keeps the custom boundary
        L += ["init 0 cold", "solve 0"]
        out(L, cmp, rois, run, 0, 20, "fix_bc2", "fix")   # cold_verify honours the custom boundary
        L += ["boundary 0 none", "init 0 cold", "solve 0"]
        out(L, cmp, rois, run, 0, 30, "fix_v2", "fix")    # back to the base deck's boundary on request
        L += ["crc"]
        P[run] = dict(lines=L, compares=cmp, rois=rois, tool=tool, backend="cuda", B=3, G=2, mutant=mutant, bndprobes=4)

    bnd_fix("bnd_fix_cuda")
    # haringvliet: custom boundary (BOUNDSPEC PAR instead of the spectral file) next to a base-boundary slot, one group
    L = ["create %s cuda levels 2 1 %r 0" % (capp(work, "har_v0"), BASES["har"]["wlev"]), "fresh 0 %s" % capp(work, "har_v0"),
         "boundary 0 %s" % capp(work, "har_bc0"), "init 0 cold", "init 1 cold", "solve 0,1"]
    cmp, rois = {}, {}
    out(L, cmp, rois, "bnd_har_cuda", 0, 0, "har_bc0", "har")
    out(L, cmp, rois, "bnd_har_cuda", 1, 1, "har_v0", "har")
    P["bnd_har_cuda"] = dict(lines=L, compares=cmp, rois=rois, tool="rel", backend="cuda", B=2, G=1, mutant=0)

    # gate mutants (validation tool only): each must be KILLED by a completed comparison (rc 0, compared > 0, diff > 0)
    def tables(run, mutant):
        """update 7 groups + fresh compare each; solve + compare the untouched base group only (comparator = fresh)"""
        L = ["create %s cuda levels 8 8 0.0 %d" % (capp(work, "fix_v0"), mutant)]
        for g in range(1, 8):
            L += ["update %d %s 0.0" % (g, capp(work, "fix_v%d" % g)), "fresh %d %s" % (g, capp(work, "fix_v%d" % g))]
        L += ["init 0 cold", "solve 0", "dump 0 %s" % dpath(run, 0)]
        P[run] = dict(lines=L, compares={dpath(run, 0): "fix_v0"}, rois={}, tool="val", backend="cuda", B=8, G=8, mutant=mutant)

    def rollback(run, mutant):
        """one solved slot, then 5 failing updates (comparator = group/slot CRC before == after); nothing solved after"""
        L = ["create %s cuda levels 2 2 0.0 %d" % (capp(work, "fix_v0"), mutant), "update 1 %s 0.0" % capp(work, "fix_v2"),
             "fresh 1 %s" % capp(work, "fix_v2"), "init 0 cold", "solve 0", "dump 0 %s" % dpath(run, 0),
             "rollback 0 nan", "rollback 1 inf", "rollback 0 shape", "rollback 0 range", "rollback 1 dry", "crc"]
        P[run] = dict(lines=L, compares={dpath(run, 0): "fix_v0"}, rois={}, tool="val", backend="cuda", B=2, G=2, mutant=mutant,
                      rollbacks=5)

    tables("mut_stale_dcta", 1)
    tables("mut_control_tables", 0)
    rollback("mut_no_rollback", 2)
    rollback("mut_control_rollback", 0)
    warm("mut_stale_precor", "har", "cuda", mutant=3, tool="val")
    warm("mut_stale_icond", "har", "cuda", mutant=4, tool="val")
    simple("mut_group_map", "har", "cuda", 8, 2, [V("har", 0), V("har", 3)], slot_group=[0, 1, 1, 0, 0, 1, 0, 1], mutant=5, tool="val")
    bnd_fix("mut_cold_base_bnd", mutant=6, tool="val")
    bnd_fix("mut_control_bnd", mutant=0, tool="val")
    warm("mut_control", "fix", "cuda", mutant=0, tool="val")
    # stale SWGEOM geometry (Sol r1 #6): group 1 rewetted v0 -> v1 keeps v0's task geometry; fresh_compare must see the
    # geometry words (and only them) and the group CRC must differ from the control's group of the same bathymetry
    P["mut_stale_geom"] = dict(lines=["create %s cuda levels 2 2 0.0 7" % capp(work, "fix_v0"), "update 1 %s 0.0" % capp(work, "fix_v1"),
                                      "fresh 1 %s" % capp(work, "fix_v1"), "crc"],
                               compares={}, rois={}, tool="val", backend="cuda", B=2, G=2, mutant=7)
    # allocation failure inside update_bathymetry (Sol r1 #3): every k-th allocation (host BOTLEV staging, nullptr reuse,
    # device D2H staging, group build, table build) is a clean refusal with every CRC unchanged; afterwards the groups
    # are the fresh builds and the slots solve to the oracle
    L = ["create %s cuda levels 2 2 0.0 0" % capp(work, "fix_v0"),
         "oomsweep 1 %s 0.0 dev" % capp(work, "fix_v2"), "fresh 1 %s" % capp(work, "fix_v2"),
         "oomsweep 0 %s 0.0" % capp(work, "fix_v1"), "fresh 0 %s" % capp(work, "fix_v1"),
         "oomsweep 1 none 0.0", "fresh 1 %s" % capp(work, "fix_v2"),
         "bndprobe 0 mdcbig", "bndprobe 1 mscbig", "bndprobe 0 slotrange", "bndprobe 0 slotneg", "bndprobe 1 nullarr",
         "init 0 cold", "init 1 cold", "solve 0,1"]
    cmp, rois = {}, {}
    out(L, cmp, rois, "oom_fix_cuda", 0, 0, "fix_v1", "fix")
    out(L, cmp, rois, "oom_fix_cuda", 1, 1, "fix_v2", "fix")
    L += ["crc"]
    P["oom_fix_cuda"] = dict(lines=L, compares=cmp, rois=rois, tool="rel", backend="cuda", B=2, G=2, mutant=0, oomsweeps=3)
    # release isolation: the shipped coastal engine refuses every full-physics deck; positive control admits coastal
    P["release"] = dict(lines=["release %s" % capp(work, n) for n in ("har_v0", "nest_v0", "fix_v0", "mart_v0", "fix_coastal")],
                        compares={}, rois={}, tool="rel", backend="cpu", B=0, G=0, mutant=0)
    # VRAM planning of the 5 profiles: exact executor budget per case (m1pos_budget_bytes) and the EXACT capacity of the
    # budget function at 11 GiB (this card) and 32 GiB (RTX 5090) (FullPhysEngine::max_cases; no linear fit)
    for prof, cap in (("FIX-WD-5", "fix_v0"), ("TNF-MART-5", "mart_v0"), ("TNF-LASA-5", "TNF-LASA-5"),
                      ("TNF-MEDA-10", "TNF-MEDA-10"), ("TNF-PORI-10", "TNF-PORI-10")):
        L = (["create %s cpu levels 1 1 0.0 0" % capp(work, cap)] + ["budget %d" % n for n in (1, 2, 4, 8, 16, 64)] +
             ["budgetcap 11", "budgetcap 32"])
        P["plan_" + prof] = dict(lines=L, compares={}, rois={}, tool="rel", backend="cpu", B=1, G=1, mutant=0)

    # Budget-driven full-physics tiling (Sol r1 #7): the SAME distinct cases solved as one tile per (group) partition
    # (no VRAM cap) and as several tiles (explicit VRAM cap = the exact budget of `cap_n` cases, FullPhysEngine::solve_tiled),
    # SHA-256 of AC2 and of the ROI (all 12 fields + wet mask) of every slot equal in both; every slot distinct (its own
    # bathymetry group and / or boundary spectrum scale). Anchored to the oracle where a deck exists (`anchor`).
    def tile(run, base, B, G, sg, group_case, scales, cap_n, bnaut, anchor):
        c0 = capp(work, base)
        L = ["create %s cuda levels %d %d 0.0 0 %s" % (c0, B, G, ",".join(str(x) for x in sg))]
        for g in range(G):
            if group_case[g] != base:
                L += ["update %d %s 0.0 dev" % (g, capp(work, group_case[g])), "fresh %d %s" % (g, capp(work, group_case[g]))]
        for s_, f in enumerate(scales):
            if f != 1.0:
                L.append("bndscale %d %r" % (s_, f))
        cmp, rois = {}, {}
        allb = ",".join(str(x) for x in range(B))
        for rnd, capspec in ((0, "0"), (1, "budget:%d" % cap_n)):
            L += ["init %d cold" % x for x in range(B)] + ["solvet %s %s" % (allb, capspec)]
            L += ["sha %d %d" % (x, bnaut) for x in range(B)]
            for x, oc in anchor:
                out(L, cmp, rois, run, x, 100 * rnd + x, oc, "fix" if base.startswith("fix") else "mart")
        parts = sorted(set(sg))
        P[run] = dict(lines=L, compares=cmp, rois=rois, tool="rel", backend="cuda", B=B, G=G, mutant=0,
                      tile=dict(B=B, partitions=len(parts), part_sizes=[sg.count(g) for g in parts], cap_n=cap_n))
    tile("tile_FIX-WD-5", "fix_v0", 8, 2, [0, 0, 0, 0, 1, 1, 1, 1], ["fix_v0", "fix_v2"],
         [1.0, 0.9, 1.1, 1.25, 1.0, 0.8, 1.15, 1.3], 3, 1, [(0, "fix_v0"), (4, "fix_v2")])
    tile("tile_TNF-MART-5", "mart_v0", 4, 2, [0, 0, 1, 1], ["mart_v0", "mart_v1"], [1.0, 1.2, 1.0, 0.85], 1, 1,
         [(0, "mart_v0"), (2, "mart_v1")])
    for prof in ("TNF-MEDA-10", "TNF-PORI-10"):  # ITERMX 2 profile decks: a tiling identity, not convergence
        tile("tile_" + prof, prof, 2, 1, [0, 0], [prof], [1.0, 1.2], 1, 1, [])
    # ASan + UBSan (cpu-asan batch_fp_tool, scripts/gate_m2_inverse_fullphys.sh S4): create, update, fresh, rollback probes,
    # custom boundary + set_boundary probes incl. oversized MDC / MSC and slot range (Sol r1 #1), cold + RESET_FROM solves,
    # ROI, allocation-failure sweeps (Sol r1 #3), test SHA-256 vectors
    C_ = lambda n: capp(work, n)  # noqa: E731
    P["asan"] = dict(lines=[
        "shatest", "create %s cpu levels 2 2 0.0 0" % C_("fix_v0"), "update 1 %s 0.0" % C_("fix_v2"), "fresh 1 %s" % C_("fix_v2"),
        "rollback 0 nan", "rollback 1 inf", "rollback 0 shape", "rollback 0 range", "rollback 1 dry", "rollback 0 devhost",
        "update 1 none 0.0", "fresh 1 %s" % C_("fix_v2"), "boundary 1 %s" % C_("fix_bc0"),
        "bndprobe 1 nan", "bndprobe 0 xy", "bndprobe 0 mdcbig", "bndprobe 1 mscbig", "bndprobe 0 slotrange", "bndprobe 0 slotneg",
        "bndprobe 1 nullarr", "init 0 cold", "solve 0", "roi 0 %s 1 0" % os.path.join(dd, "asan_s0.roi"), "init 1 reset 0", "solve 1",
        "roi 1 %s 1 0" % os.path.join(dd, "asan_s1.roi"), "sha 1 1",
        "oomsweep 0 %s 0.0" % C_("fix_v1"), "fresh 0 %s" % C_("fix_v1"), "oomsweep 1 none 0.0", "fresh 1 %s" % C_("fix_v2"), "crc"],
        compares={}, rois={}, tool="rel", backend="cpu-asan", B=2, G=2, mutant=0, oomsweeps=2)
    return P


def cmd_plans(work):
    pd = os.path.join(work, "plans")
    os.makedirs(pd, exist_ok=True)
    os.makedirs(os.path.join(work, "dumps"), exist_ok=True)
    P = plans(work)
    for run, p in P.items():
        with open(os.path.join(pd, run + ".plan"), "w") as f:
            f.write("\n".join(p["lines"]) + "\n")
    dump(os.path.join(pd, "index.json"), {k: dict(tool=v["tool"], backend=v["backend"]) for k, v in P.items()})
    print(" ".join(P.keys()))


# ---- checks -------------------------------------------------------------------------------------------------------
_hot_cache = {}
_hot_sha = {}
# SwgRoiQty order (src/roi/roi_capi.h) -> OVEXCV of swg_roi_default_params (SWAN swanmain.ftn:1923-2127)
OVEXCV = np.array([-9.0, -9.0, -9.0, -9.0, -999.0, -9.0, -1.0, -9.0, -10.0, -999.0, -99.0, -9.0], "<f4").view("<u4")
CANON = ["Hsig", "Tm01", "RTpeak", "TPsmoo", "Dir", "Dspr", "Qb", "Ssurf", "Ubot"]   # the 9 canonical ROI fields


def hot_rows(path):
    h = read_hotfile(path)
    mdc, msc = h["ac2"].shape[0], h["ac2"].shape[1]
    hv = np.asarray(h["ac2"], "<f4").view("<u4").reshape(mdc * msc, -1, order="F")
    kidx = np.array([int(k) for k in h["index"].ravel() if k != 1]) - 1
    return hv.T, kidx


def roi_words(v, wet, m, requested):
    """ROI values [nodes][12] (raw bits) + wet mask vs SWAN's BLOCK .mat (raw bits): per quantity in the .mat a value
    matches iff SWAN's NaN pattern <-> the extractor's OVEXCV, else identical bits (and not OVEXCV). Every QNAMES variable
    of the .mat must have been extracted; wet must equal 'Hsig defined' node for node."""
    res, total, mism, missing = {}, 0, 0, []
    for q, nm in enumerate(QNAMES):
        if nm not in m:
            continue
        if not (type(requested[q]) is int and requested[q] == 1):  # exact JSON 1 (true / 2 / "x" are not "requested")
            missing.append(nm)
            continue
        e = m[nm].reshape(-1)
        if e.size != v.shape[0]:
            missing.append(nm + " (shape)")
            continue
        got = v[:, q]
        is_exc = e == SENTINEL
        ok = np.where(is_exc, got == OVEXCV[q], (got == e) & (got != OVEXCV[q]))
        bad = int(np.sum(~ok))
        # nonzero: defined values that are not +-0 (non-vacuity: e.g. Qb / Ssurf are 0 outside the surf zone)
        res[nm] = dict(values=int(e.size), mismatch=bad, defined=int(np.sum(~is_exc)),
                       nonzero=int(np.sum(~is_exc & ((e & np.uint32(0x7FFFFFFF)) != 0))))
        total += int(e.size)
        mism += bad
    wet_bad = -1
    if "Hsig" in m and m["Hsig"].size == wet.size:
        wet_bad = int(np.sum((wet != 0) != (m["Hsig"].reshape(-1) != SENTINEL)))
    return dict(values=total, mismatch=mism, wet_mismatch=wet_bad, nwet=int(np.sum(wet != 0)), missing=missing, per_qty=res)


OPS_ALIAS = {"solvet": "solve"}


I = E.is_exact_int     # an exact JSON integer: bool (JSON true / false) is never an integer here (Neon Pass-2 A1)


def Z(x):
    """an exact JSON integer 0 (false / 0.0 / None are not)"""
    return E.is_exact_int(x) and x == 0


def F2(x):
    """SWAN PRINT's 2-decimal accuracy of an exact JSON number; anything else (bool, str, None) becomes a marker that
    never equals a number's format"""
    return "%.2f" % x if type(x) in (int, float) else "BAD:%r" % (x,)


def IL(v):
    """a JSON list of exact integers"""
    return isinstance(v, list) and all(I(a) for a in v)


def same_json(a, b):
    """deep, type-sensitive equality of two JSON values (true != 1, 1.0 != 1, -0.0 != 0.0): E.exact_equal of their JSON forms"""
    return E.exact_equal(_json_form(a), _json_form(b))


is_sha = E.is_hex64     # a lowercase 64-hex sha256 digest (fullmatch)


def plan_ops(lines):
    return [OPS_ALIAS.get(ln.split()[0], ln.split()[0]) for ln in lines]


def read_jsonl(path):
    recs = []
    with open(path) as f:
        for ln in f:
            if ln.strip():
                recs.append(loads_strict(ln))
    return recs


def dump_receipts(recs):
    """every dump record with the latest solve receipt of its slot at that moment"""
    seen, order = {}, []
    for r in recs:
        if r["op"] == "solve":
            for x in r["receipts"]:
                seen[x["slot"]] = x
        if r["op"] == "dump":
            order.append((r, dict(seen.get(r["slot"], {}))))
    return order


def acc_fmt(accur):
    if not isinstance(accur, list):
        return ["BAD:%r" % (accur,)]
    return [F2(x) for x in accur[1:]]  # SWAN PRINT omits iteration 1 (as gate_m2.py)


FRESH_FAMS = ("compda", "dep2", "kwave", "cgo", "sinh2", "sbot", "task_state", "forcing", "other")


def cmd_check(work, run):
    """compares that need the dumps and the oracle (AC2 vs hotfile, ROI vs BLOCK .mat, tool SHA-256 vs hashlib); every
    other verdict is derived from the raw tool receipts by derive() - the same function the scorer re-runs"""
    P = plans(work)[run]
    res = os.path.join(work, "res")
    outp = os.path.join(res, "tool_%s.jsonl" % run)
    rcp = os.path.join(res, "tool_%s.rc" % run)
    rc = int(open(rcp).read().strip()) if os.path.exists(rcp) else -1
    recs = read_jsonl(outp) if os.path.exists(outp) else []
    checks, roi_checks = [], []
    for d, rcpt in dump_receipts(recs):
        if d["path"] not in P["compares"]:
            continue
        oc = P["compares"][d["path"]]
        o = load_strict(os.path.join(work, "oracle", oc + ".json"))
        hp = os.path.join(work, "oracle", oc + ".hot")
        if hp not in _hot_sha:
            _hot_sha[hp] = sha(hp) == o["hot_sha256"]
        if hp not in _hot_cache:
            _hot_cache.clear()
            _hot_cache[hp] = hot_rows(hp)
        hot_ok, (hv, kidx) = _hot_sha[hp], _hot_cache[hp]
        ok_file = d["ok"] and os.path.exists(d["path"])
        a = np.fromfile(d["path"], "<u4") if ok_file else np.zeros(0, "<u4")
        file_sha = sha(d["path"]) if ok_file else ""
        nb = hv.shape[1]
        if hot_ok and a.size % nb == 0 and a.size > 0:
            mism = int(np.count_nonzero(a.reshape(-1, nb)[kidx] != hv))
        else:
            mism = int(hv.size)
        checks.append(dict(dump=os.path.basename(d["path"]), oracle=oc, words=int(hv.size), mismatch=mism, oracle_hot_ok=hot_ok,
                           iterations_engine=rcpt.get("iterations"), iterations_oracle=o["iterations"], icond=rcpt.get("icond"),
                           status=rcpt.get("status"), accuracy_engine=acc_fmt(rcpt.get("accur", [])),
                           accuracy_oracle=[F2(x) for x in o["accuracy"]], arena_bytes=rcpt.get("arena_bytes"),
                           budget_bytes=rcpt.get("budget_bytes"), hot_sha256=o["hot_sha256"], sha256_file=file_sha,
                           sha256_tool_ok=file_sha == d.get("sha256")))
        if os.path.exists(d["path"]):
            os.remove(d["path"])  # generate -> check -> delete
    # ROI vs the oracle's BLOCK .mat (+ a tamper self-check of the comparator on every ROI: one flipped word of a defined
    # value must be found as exactly one mismatch)
    for r in [x for x in recs if x["op"] == "roi"]:
        if r["path"] not in P["rois"]:
            continue
        oc = P["rois"][r["path"]]
        o = load_strict(os.path.join(work, "oracle", oc + ".json"))
        mp = os.path.join(work, "oracle", oc + ".mat")
        mat_ok = sha(mp) == o["mat_sha256"]
        m = load_mat5(mp)
        nodes = r["nodes"] if I(r.get("nodes")) else 0
        ok_files = r["ok"] and os.path.exists(r["path"]) and os.path.exists(r["path"] + ".wet")
        v = np.fromfile(r["path"], "<u4") if ok_files else np.zeros(0, "<u4")
        wet = np.fromfile(r["path"] + ".wet", "<u1") if ok_files else np.zeros(0, "<u1")
        file_sha = sha(r["path"]) if ok_files else ""
        tamper = False
        if mat_ok and ok_files and v.size == nodes * 12 and wet.size == nodes and nodes > 0:
            v = v.reshape(nodes, 12)
            cmpr = roi_words(v, wet, m, r["requested"])
            qs = [q for q, nm in enumerate(QNAMES) if nm in cmpr["per_qty"] and cmpr["per_qty"][nm]["defined"] > 0]
            if qs:
                q = qs[len(roi_checks) % len(qs)]
                e = m[QNAMES[q]].reshape(-1)
                j = int(np.flatnonzero(e != SENTINEL)[0])
                vt = v.copy()
                vt[j, q] ^= np.uint32(1)
                tamper = roi_words(vt, wet, m, r["requested"])["mismatch"] == cmpr["mismatch"] + 1
        else:
            cmpr = dict(values=0, mismatch=1, wet_mismatch=-1, nwet=0, missing=["roi output"], per_qty={})
        roi_checks.append(dict(roi=os.path.basename(r["path"]), oracle=oc, mat_sha256=o["mat_sha256"], oracle_mat_ok=mat_ok,
                               bnaut=r.get("bnaut"), backend=r.get("backend"), nodes=nodes, values=cmpr["values"],
                               mismatch=cmpr["mismatch"], wet_mismatch=cmpr["wet_mismatch"], nwet=cmpr["nwet"],
                               missing=cmpr["missing"], per_qty=cmpr["per_qty"], tamper_detected=tamper,
                               atan2_undecided=r.get("atan2_undecided", -1), sha256_file=file_sha,
                               sha256_tool_ok=file_sha == r.get("sha256")))
        for f in (r["path"], r["path"] + ".wet"):
            if os.path.exists(f):
                os.remove(f)
    c = derive(run, P, recs, rc, checks, roi_checks)
    c["tool_sha256"] = sha(outp) if os.path.exists(outp) else None
    dump(os.path.join(res, "check_%s.json" % run), c)
    print("[gate_m2fp] check %s: pass=%s ac2 %d/%d roi %d/%d it %d acc %d fresh %d geom %d rollback %d oom %d rc %d%s" % (
        run, c["pass"], c["ac2_mismatch"], c["ac2_words"], c["roi_mismatch"], c["roi_values"], c["iteration_mismatch"],
        c["accuracy_mismatch"], c["fresh_bad"], c["geom_bad"], c["rollback_bad"], c["oom_bad"], rc,
        "" if c["pass"] else " violations=%s" % sorted({v[0] for v in c["violations"]})), flush=True)


def derive(run, P, recs, tool_rc, checks, roi_checks):
    """Every verdict of a run, recomputed from (a) the raw tool receipts `recs` (one record per plan line, in order),
    (b) the plan P (expected ops, compares, kinds, mutant id) and (c) the per-compare records of cmd_check (`checks`,
    `roi_checks`: the only facts that need the deleted dumps). Nothing is taken from a pre-aggregated total: the scorer
    re-runs this function and requires the check file to equal its result field for field."""
    V = []  # (category, message)

    def bad(cat, msg):
        V.append([cat, msg])
    lines = P["lines"]
    ops_plan = plan_ops(lines)
    ops_raw = [r.get("op") for r in recs]
    if ops_raw != ops_plan:
        bad("ops", "tool records %d ops, the plan %d (or another order): run incomplete" % (len(ops_raw), len(ops_plan)))
    if tool_rc != 0:
        bad("rc", "tool rc %d" % tool_rc)
    val = P["tool"] == "val"
    lists = {k: [] for k in ("fresh", "rollback", "bndprobe", "oomsweep", "boundary", "bndscale", "updates", "release", "budget",
                             "budgetcap", "sha", "crcs", "solves")}
    dev_updates = 0
    for i, (ln, r) in enumerate(zip(lines, recs)):
        w = ln.split()
        op = r.get("op")
        if op != OPS_ALIAS.get(w[0], w[0]):
            break
        if op == "create":
            if r["ok"] is not True or r["mutants_compiled"] is not val:
                bad("create", "create failed or mutants_compiled != (validation tool)")
        elif op == "update":
            lists["updates"].append(r)
            dev = len(w) > 4 and w[4] == "dev"
            if r["ok"] is not True or r["device"] is not dev or not (I(r.get("g")) and I(r.get("crc"))):
                bad("update", "update %s failed, wrong device flag or non-integer g / crc" % w[1])
            dev_updates += 1 if (r["ok"] is True and r["device"] is True) else 0
        elif op == "fresh":
            lists["fresh"].append(r)
            if r["ok"] is not True or not (I(r["compared"]) and r["compared"] > 0) or not all(Z(r[k]) for k in FRESH_FAMS):
                bad("fresh", "fresh g%d vs %s: %s" % (r["g"], os.path.basename(r["cap"]), r.get("first")))
            if not Z(r.get("geom")):
                bad("geom", "fresh g%d: %s task geometry / schedule words differ (%s)" % (r["g"], r.get("geom"), r.get("first")))
        elif op == "rollback":
            lists["rollback"].append(r)
            if r["kind"] != w[2] or r["refused"] is not True or r["crc_same"] is not True:
                bad("rollback", "rollback %s: refused=%s crc_same=%s" % (w[2], r["refused"], r["crc_same"]))
        elif op == "bndprobe":
            lists["bndprobe"].append(r)
            if r["kind"] != w[2] or r["refused"] is not True or r["crc_same"] is not True:
                bad("bndprobe", "set_boundary probe %s: refused=%s crc_same=%s" % (w[2], r["refused"], r["crc_same"]))
        elif op == "oomsweep":
            lists["oomsweep"].append(r)
            dev = len(w) > 4 and w[4] == "dev"
            if not (Z(r["threw"]) and Z(r["crc_bad"]) and r["final_ok"] is True and I(r["refused"]) and I(r["attempts"]) and
                    I(r["alloc_msg"]) and r["refused"] >= 2 and
                    r["refused"] == r["attempts"] - 1 and r["alloc_msg"] == r["refused"] and r["device"] is dev):
                bad("oom", "allocation-failure sweep g%d %s: threw %s crc_bad %s refused %s/%s final %s" % (
                    r["g"], os.path.basename(r["src"]), r["threw"], r["crc_bad"], r["refused"], r["attempts"], r["final_ok"]))
        elif op == "boundary":
            lists["boundary"].append(r)
            if r["ok"] is not True or not (r["src"] == "none" or (I(r["words"]) and I(r["differ_from_base"]) and r["words"] > 0 and r["differ_from_base"] > 0)):
                bad("boundary", "custom boundary %s not ingested or vacuous" % os.path.basename(r["src"]))
        elif op == "bndscale":
            lists["bndscale"].append(r)
            if r["ok"] is not True:
                bad("boundary", "bndscale slot %d failed" % r["slot"])
        elif op == "init":
            if r["ok"] is not True:
                bad("init", "init slot %d failed" % r["slot"])
        elif op == "solve":
            lists["solves"].append({k: r.get(k) for k in ("ok", "tiled", "vram_cap", "tiles", "tile_size", "max_tile_budget", "seconds")})
            rcp = r["receipts"]
            if (r["ok"] is not True or len(rcp) != len(w[1].split(",")) or
                    any(not (I(x["status"]) and x["status"] in (0, 1)) or not (I(x["arena_bytes"]) and I(x["budget_bytes"])) or
                        x["arena_bytes"] > x["budget_bytes"] or x["arena_bytes"] <= 0 for x in rcp)):
                bad("solve", "solve %s failed or arena > budget" % w[1])
            tl = r.get("tiled")
            if tl is not None and type(tl) is not bool:
                bad("tile", "solve %s: tiled is not a JSON bool" % w[1])
            if tl is True:
                if not (I(r.get("vram_cap")) and I(r.get("max_tile_budget")) and r["vram_cap"] >= 0 and r["max_tile_budget"] > 0):
                    bad("tile", "tiled solve %s without exact integer vram_cap / max_tile_budget" % w[1])
                elif r["vram_cap"] > 0 and r["max_tile_budget"] > r["vram_cap"]:
                    bad("tile", "a tile's budget exceeds the VRAM cap")
        elif op == "dump":
            if w[2] == "-":
                lists["crcs"].append(r)
            if r["ok"] is not True or not is_sha(r.get("sha256")):
                bad("dump", "dump slot %d failed" % r["slot"])
        elif op == "roi":
            if (r["ok"] is not True or not Z(r.get("atan2_undecided")) or not is_sha(r.get("sha256")) or
                    not (I(r.get("nwet")) and r["nwet"] > 0) or not (IL(r.get("requested")) and len(r["requested"]) == len(QNAMES))):
                bad("roi", "roi slot %d failed / undecided / dry" % r["slot"])
        elif op in ("sha", "shatest"):
            if op == "sha":
                lists["sha"].append(r)
            if r["ok"] is not True or (op == "sha" and not (I(r.get("slot")) and is_sha(r["ac2_sha256"]) and is_sha(r["roi_sha256"]) and
                                                            is_sha(r.get("wet_sha256")) and I(r["nwet"]) and r["nwet"] > 0)):
                bad("sha", "%s failed" % ln)
        elif op == "budget":
            lists["budget"].append(r)
            if not (I(r["n"]) and I(r["bytes"]) and r["bytes"] > 0):
                bad("budget", "budget %d = 0" % r["n"])
        elif op == "budgetcap":
            lists["budgetcap"].append(r)
            if not (all(I(r[k]) for k in ("gib", "max_cases", "budget_at", "cap_bytes", "budget_next")) and r["max_cases"] > 0 and r["budget_at"] <= r["cap_bytes"] < r["budget_next"]):
                bad("budget", "budget capacity at %s GiB not exact" % r["gib"])
        elif op == "release":
            lists["release"].append(r)
            want_refused = not os.path.basename(w[1]).startswith("fix_coastal")
            if r["refused"] is not want_refused or os.path.basename(r["cap"]) != os.path.basename(w[1]):
                bad("release", "release engine %s %s" % ("admitted" if want_refused else "refused", os.path.basename(w[1])))
    # exact expected counts from the plan
    for op, key in (("fresh", "fresh"), ("rollback", "rollback"), ("bndprobe", "bndprobe"), ("oomsweep", "oomsweep"),
                    ("boundary", "boundary"), ("release", "release"), ("budgetcap", "budgetcap"), ("sha", "sha")):
        if len(lists[key]) != ops_plan.count(op):
            bad("ops", "%d %s records, the plan has %d" % (len(lists[key]), op, ops_plan.count(op)))
    # AC2 compares: exactly the plan's (dump, oracle) pairs, each consistent with its raw dump / solve receipt
    want = sorted((os.path.basename(k), v) for k, v in P["compares"].items())
    got = sorted((ch["dump"], ch["oracle"]) for ch in checks)
    if got != want:
        bad("ac2", "AC2 compare set differs from the plan (%d vs %d)" % (len(got), len(want)))
    raw_dump = {os.path.basename(d["path"]): (d, rc_) for d, rc_ in dump_receipts(recs)}
    ac2_words = ac2_bad = it_bad = acc_bad = arena_over = 0
    for ch in checks:
        d, rc_ = raw_dump.get(ch["dump"], ({}, {}))
        if not (same_json(ch["iterations_engine"], rc_.get("iterations")) and same_json(ch["accuracy_engine"], acc_fmt(rc_.get("accur", []))) and
                same_json(ch["icond"], rc_.get("icond")) and same_json(ch["arena_bytes"], rc_.get("arena_bytes")) and
                same_json(ch["budget_bytes"], rc_.get("budget_bytes")) and same_json(ch["status"], rc_.get("status")) and
                same_json(ch["sha256_file"], d.get("sha256"))):
            bad("consistency", "AC2 compare %s does not match its raw receipt" % ch["dump"])
        if not (I(ch["icond"]) and 0 <= ch["icond"] <= 4):
            bad("icond", "%s: ICOND %r is not an exact integer 0..4" % (ch["dump"], ch["icond"]))
        if not Z(ch["mismatch"]) or not (I(ch["words"]) and ch["words"] > 0) or ch["oracle_hot_ok"] is not True:
            bad("ac2", "AC2 %s vs %s: %s / %s words differ" % (ch["dump"], ch["oracle"], ch["mismatch"], ch["words"]))
        if ch["sha256_tool_ok"] is not True:
            bad("sha", "tool SHA-256 of %s != hashlib" % ch["dump"])
        if not (I(ch["iterations_engine"]) and I(ch["iterations_oracle"])) or ch["iterations_engine"] != ch["iterations_oracle"]:
            bad("iter", "%s: %s iterations, oracle %s" % (ch["dump"], ch["iterations_engine"], ch["iterations_oracle"]))
            it_bad += 1
        if (not same_json(ch["accuracy_engine"], ch["accuracy_oracle"]) or not isinstance(ch["accuracy_engine"], list) or
                any(not isinstance(x, str) or x.startswith("BAD:") for x in ch["accuracy_engine"])):
            bad("acc", "%s: accuracy log differs" % ch["dump"])
            acc_bad += 1
        if not (I(ch["arena_bytes"]) and I(ch["budget_bytes"])) or ch["arena_bytes"] > ch["budget_bytes"]:
            bad("arena", "%s: arena > budget" % ch["dump"])
            arena_over += 1
        ac2_words += ch["words"] if I(ch["words"]) else 0
        ac2_bad += ch["mismatch"] if I(ch["mismatch"]) else 1
    # ROI compares: exactly the plan's (roi, oracle) pairs, each internally consistent and bound to its raw record
    want = sorted((os.path.basename(k), v) for k, v in P["rois"].items())
    got = sorted((x["roi"], x["oracle"]) for x in roi_checks)
    if got != want:
        bad("roi", "ROI compare set differs from the plan (%d vs %d)" % (len(got), len(want)))
    raw_roi = {os.path.basename(r["path"]): r for r in recs if r.get("op") == "roi"}
    roi_vals = roi_bad = wet_bad = 0
    per_q = {}
    for x in roi_checks:
        r = raw_roi.get(x["roi"], {})
        pq = x["per_qty"]
        if not (same_json(x["sha256_file"], r.get("sha256")) and same_json(x["nodes"], r.get("nodes")) and
                same_json(x["bnaut"], r.get("bnaut")) and same_json(x["atan2_undecided"], r.get("atan2_undecided")) and
                same_json(x["values"], sum(q["values"] for q in pq.values() if I(q["values"])))):
            bad("consistency", "ROI compare %s does not match its raw receipt" % x["roi"])
        if not (I(x["nodes"]) and x["nodes"] > 0 and I(x["bnaut"]) and x["bnaut"] in (0, 1)):
            bad("roi", "ROI %s: nodes / BNAUT not exact integers (%r / %r)" % (x["roi"], x["nodes"], x["bnaut"]))
        ints = I(x["mismatch"]) and I(x["values"]) and all(I(q["mismatch"]) and I(q["values"]) for q in pq.values())
        nb = ((x["mismatch"] if ints else 1) + (len(x["missing"]) if isinstance(x["missing"], list) else 1) + (0 if x["tamper_detected"] is True else 1) +
              (0 if Z(x["atan2_undecided"]) else 1) + (sum(q["mismatch"] for q in pq.values()) if ints else 1) +
              (0 if x["oracle_mat_ok"] is True else 1) + (0 if ints and x["values"] > 0 else 1))
        if nb or not Z(x["wet_mismatch"]):
            bad("roi", "ROI %s vs %s: %d bad, wet %s" % (x["roi"], x["oracle"], nb, x["wet_mismatch"]))
        if x["sha256_tool_ok"] is not True:
            bad("sha", "tool SHA-256 of %s != hashlib" % x["roi"])
        roi_vals += x["values"] if I(x["values"]) else 0
        roi_bad += nb
        wet_bad += 0 if Z(x["wet_mismatch"]) else 1
        for nm, q in pq.items():
            t = per_q.setdefault(nm, dict(values=0, mismatch=0, defined=0, nonzero=0))
            for k in t:
                if I(q.get(k)):
                    t[k] += q[k]
                else:  # never a bool / float in a per-field count (Neon Pass-3 audit)
                    bad("roi", "ROI %s field %s: %s = %r is not an exact integer" % (x["roi"], nm, k, q.get(k)))
                    t["mismatch"] += 1
    # tiling identity (budget-driven tiles == one tile per partition, SHA-256 per slot, distinct slots)
    tiling = None
    if "tile" in P:
        T = P["tile"]
        B = T["B"]
        sv = [x for x in lists["solves"] if x.get("tiled") is True]
        sh = lists["sha"]
        ok_t = len(sv) == 2 and len(sh) == 2 * B
        if ok_t:
            r0, r1 = sh[:B], sh[B:]
            slots = (same_json([x["slot"] for x in r0], list(range(B))) and same_json([x["slot"] for x in r1], list(range(B))))
            same = all(is_sha(a[k]) and same_json(a[k], b[k]) for a, b in zip(r0, r1) for k in ("ac2_sha256", "roi_sha256", "wet_sha256"))
            distinct = len({a["ac2_sha256"] for a in r0}) == B and len({a["roi_sha256"] for a in r0}) == B
            s0, s1 = sv
            # exact JSON integers only (Neon Pass-3 A1: vram_cap false / tiles true / tile_size [true] are not 0 / 1 / [1])
            untiled = (I(s0["vram_cap"]) and s0["vram_cap"] == 0 and I(s0["tiles"]) and same_json(s0["tiles"], T["partitions"]) and
                       IL(s0["tile_size"]) and same_json(s0["tile_size"], T["part_sizes"]))
            multi = (I(s1["vram_cap"]) and s1["vram_cap"] > 0 and I(s1["tiles"]) and s1["tiles"] > T["partitions"] and
                     IL(s1["tile_size"]) and len(s1["tile_size"]) == T["partitions"] and
                     all(1 <= a < b for a, b in zip(s1["tile_size"], T["part_sizes"])) and
                     s1["tiles"] == sum(-(-b // a) for a, b in zip(s1["tile_size"], T["part_sizes"])))
            tiling = dict(slots=B, sha_equal=same, distinct=distinct, untiled_tiles=sv[0]["tiles"], tiled_tiles=sv[1]["tiles"],
                          tile_size=sv[1]["tile_size"], vram_cap=sv[1]["vram_cap"], max_tile_budget=sv[1]["max_tile_budget"],
                          ac2_sha256=[a["ac2_sha256"] for a in r0], roi_sha256=[a["roi_sha256"] for a in r0])
            if not (slots and same and distinct and untiled and multi):
                bad("tile", "tiling identity: slot order %s sha_equal %s distinct %s untiled %s multi-tile %s" % (
                    slots, same, distinct, untiled, multi))
        else:
            bad("tile", "tiling run incomplete")
    fresh_bad = sum(sum(f[k] if I(f[k]) else 1 for k in FRESH_FAMS) + (0 if f["ok"] is True else 1) for f in lists["fresh"])
    geom_bad = sum(f["geom"] if I(f.get("geom")) else 1 for f in lists["fresh"])
    rb_bad = sum(0 if (r["refused"] is True and r["crc_same"] is True) else 1 for r in lists["rollback"] + lists["bndprobe"])
    oom_bad = sum(1 for v in V if v[0] == "oom")
    bnd_bad = sum(1 for v in V if v[0] == "boundary")
    out = dict(run=run, tool=P["tool"], backend=P["backend"], B=P["B"], G=P["G"], mutant=P["mutant"], tool_rc=tool_rc,
               checks=checks, roi_checks=roi_checks, fresh=lists["fresh"], rollback=lists["rollback"], bndprobe=lists["bndprobe"],
               oomsweep=lists["oomsweep"], boundary=lists["boundary"], bndscale=lists["bndscale"], updates=lists["updates"],
               release=lists["release"], budget=lists["budget"], budgetcap=lists["budgetcap"], sha=lists["sha"], crcs=lists["crcs"],
               solves=lists["solves"], tiling=tiling,
               ac2_words=ac2_words, ac2_mismatch=ac2_bad, iteration_mismatch=it_bad, accuracy_mismatch=acc_bad,
               roi_values=roi_vals, roi_mismatch=roi_bad, roi_wet_mismatch=wet_bad, roi_per_qty=per_q,
               compares_expected=len(P["compares"]), compares_done=len(checks), roi_expected=len(P["rois"]), roi_done=len(roi_checks),
               fresh_compared=sum(f["compared"] for f in lists["fresh"] if I(f["compared"])), fresh_bad=fresh_bad, geom_bad=geom_bad,
               rollback_bad=rb_bad, oom_bad=oom_bad, boundary_bad=bnd_bad, arena_over_budget=arena_over, device_updates=dev_updates,
               violations=V, pass_=not V)
    out["pass"] = out.pop("pass_")
    return out


# ---- score --------------------------------------------------------------------------------------------------------
MUTANTS = {  # name -> (mutant id compiled into swgbatch_fp_val, the comparison that must kill it, what)
    "mut_stale_dcta": (1, ("fresh",), "stale DCTA/KSCIP depth table after update_bathymetry"),
    "mut_no_rollback": (2, ("rollback",), "skipped atomic rollback on failed update_bathymetry"),
    "mut_stale_precor": (3, ("ac2", "iter", "acc"), "stale PRECOR/wind iteration-1 history on WARM"),
    "mut_stale_icond": (4, ("ac2", "iter", "acc"), "stale ICOND (SPREDT predictor) on WARM/RESET_FROM"),
    "mut_group_map": (5, ("ac2",), "wrong G>1 slot->group map"),
    "mut_cold_base_bnd": (6, ("ac2",), "cold_verify silently reverts a custom boundary to the base capsule's rows"),
    "mut_stale_geom": (7, ("geom",), "stale SWGEOM task geometry after a rewetting update_bathymetry"),
}
CONTROLS = ("mut_control", "mut_control_tables", "mut_control_rollback", "mut_control_bnd")
ORACLE_RUNS = ["har_b1_cpu", "har_b1_cuda", "har_b8_cuda", "har_g2_cuda", "nest_b1_cuda", "nest_b4_cuda", "fix_b1_cpu", "fix_b1_cuda",
               "fix_b8_cuda", "fix_b64_cuda", "mart_b2_cuda", "har_warm_cpu", "har_warm_cuda", "fix_warm_cuda",
               "ds_har_cuda", "ds_nest_cuda", "ds_fix_cuda", "ds_mart_cuda", "bnd_fix_cuda", "bnd_har_cuda", "oom_fix_cuda"]
PROFILE_NAMES = ("FIX-WD-5", "TNF-MART-5", "TNF-LASA-5", "TNF-MEDA-10", "TNF-PORI-10")
TILE_RUNS = ["tile_FIX-WD-5", "tile_TNF-MART-5", "tile_TNF-MEDA-10", "tile_TNF-PORI-10"]
UNIT_MIN = {"asan": 70, "cuda": 70}  # batch_unit checks with the coastal control capsule (U1-U7 + U6b), each build


def unit_verdict(res, k):
    """(ok, why, info) of the coastal batch_unit run k (asan | cuda): strict JSON of every check (all pass, none failed,
    the Sol r1 #1 shape / slot checks present), the raw log's summary line and the .summary file all agree"""
    try:
        u = load_strict(os.path.join(res, "unit_%s.json" % k))
    except Exception as e:  # noqa: BLE001
        return False, "unit %s JSON: %s" % (k, e), {}
    if not isinstance(u, dict) or not isinstance(u.get("checks"), list) or not all(isinstance(c, dict) for c in u["checks"]):
        return False, "unit %s JSON: not an object with a list of check objects" % k, {}
    chk = u["checks"]
    npass = sum(1 for c in chk if c.get("pass") is True)
    u6b = [c for c in chk if str(c.get("check", "")).startswith("U6b")]
    line = "[batch_unit] %d passed, 0 failed" % npass
    try:
        logl = [ln.strip() for ln in open(os.path.join(res, "batch_unit_%s.log" % k)) if ln.startswith("[batch_unit] ")]
        summ = open(os.path.join(res, "batch_unit_%s.summary" % k)).read().strip()
    except OSError as e:
        return False, "unit %s log/summary: %s" % (k, e), {}
    ok = (Z(u.get("fail")) and I(u.get("pass")) and u.get("pass") == npass == len(chk) and npass >= UNIT_MIN[k] and len(u6b) >= 8 and
          all(c["pass"] is True for c in u6b) and logl and logl[-1] == line and summ == line)
    return ok, "" if ok else "coastal batch_unit %s: %s / %s checks, U6b %d, summary %r" % (k, npass, len(chk), len(u6b), summ), \
        dict(passed=npass, checks=len(chk), u6b=len(u6b), summary=summ)


STATIC_KEYS = ("libswg_batch_fullphys_symbols", "tool_fullphys_symbols", "tool_ptx_files", "tool_device_functions",
               "tool_stack_or_local_nonzero", "libswg_batch_exports")


def static_verdict(res):
    try:
        st = load_strict(os.path.join(res, "static.json"))
    except Exception as e:  # noqa: BLE001
        return False, "static.json: %s" % e, {}
    if not isinstance(st, dict):
        return False, "static.json: not an object", {}
    api = [ln for ln in open(os.path.join(ROOT, "src", "batch", "batch_capi.h")) if ln.startswith("SWG_BATCH_API")]
    ok = (all(I(st.get(k)) for k in STATIC_KEYS) and st["libswg_batch_fullphys_symbols"] == 0 and st["tool_fullphys_symbols"] > 0 and
          st["tool_ptx_files"] == 0 and st["tool_device_functions"] > 0 and st["tool_stack_or_local_nonzero"] == 0 and
          st["libswg_batch_exports"] == len(api) and len(api) > 0)
    return ok, "" if ok else "static isolation: %s" % st, st


def asan_verdict(work):
    """the ASan + UBSan run of batch_fp_tool (cpu-asan): rc 0, no sanitizer report, every receipt of the asan plan as
    expected (derive), and the summary file (if written) equal to this verdict"""
    res = os.path.join(work, "res")
    P = plans(work)["asan"]
    try:
        rc = int(open(os.path.join(res, "asan_fp.rc")).read().strip())
        err = open(os.path.join(res, "asan_fp.err")).read()
        recs = read_jsonl(os.path.join(res, "asan_fp.jsonl"))
    except Exception as e:  # noqa: BLE001
        return False, dict(error=str(e))
    try:
        d = derive("asan", P, recs, rc, [], [])
    except Exception as e:  # noqa: BLE001
        return False, dict(error="asan receipts not derivable: %r" % e)
    san = ("ERROR: AddressSanitizer" in err) or ("runtime error:" in err) or ("ERROR: LeakSanitizer" in err)
    ok = d["pass"] is True and not san and len(d["oomsweep"]) == P["oomsweeps"]
    return ok, dict(pass_=ok, records=len(recs), rc=rc, sanitizer_report=san, violations=d["violations"],
                    rollback=len(d["rollback"]), bndprobe=len(d["bndprobe"]), oomsweep=len(d["oomsweep"]), fresh=len(d["fresh"]),
                    jsonl_sha256=sha(os.path.join(res, "asan_fp.jsonl")))


def checkout_verdict(res):
    try:
        co = load_strict(os.path.join(res, "checkout.json"))
    except Exception as e:  # noqa: BLE001
        return False, "checkout.json: %s" % e, {}
    if not isinstance(co, dict):
        return False, "checkout.json: not an object", {}
    head = subprocess.run(["git", "-C", ROOT, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    por = subprocess.run(["git", "-C", ROOT, "status", "--porcelain", "--untracked-files=normal"], capture_output=True, text=True).stdout
    live = [ln for ln in por.splitlines() if ln.strip() and ln != "?? external"]
    ok = Z(co.get("dirty_files")) and isinstance(co.get("commit"), str) and co.get("commit") == head and not live
    return ok, "" if ok else "checkout not clean (recorded %s dirty %s, live %d changes, HEAD %s)" % (
        co.get("commit"), co.get("dirty_files"), len(live), head), dict(co, live_head=head, live_dirty=len(live))


def cmd_score(work, outp):
    res = os.path.join(work, "res")
    fails = []
    P = plans(work)

    def need(cond, what):
        if not cond:
            fails.append(what)
    D = {}

    def L(run):
        """the check file of `run`, re-derived from its raw tool receipts: None (and a fail) unless both are strict JSON,
        the raw output hash-matches the check file's binding and every derived field equals the check file's"""
        if run in D:
            return D[run]
        D[run] = None
        p = os.path.join(res, "check_%s.json" % run)
        if not os.path.exists(p):
            fails.append("missing check " + run)
            return None
        try:
            c = load_strict(p)
        except Exception as e:  # noqa: BLE001
            fails.append("check %s not strict JSON: %s" % (run, e))
            return None
        tp = os.path.join(res, "tool_%s.jsonl" % run)
        try:
            recs = read_jsonl(tp)
            rc = int(open(os.path.join(res, "tool_%s.rc" % run)).read().strip())
        except Exception as e:  # noqa: BLE001
            fails.append("run %s raw tool output unreadable: %s" % (run, e))
            return None
        if sha(tp) != c.get("tool_sha256"):
            fails.append("run %s: raw tool output does not hash-match its check file" % run)
            return None
        try:
            d = derive(run, P[run], recs, rc, c.get("checks", []), c.get("roi_checks", []))
        except Exception as e:  # noqa: BLE001  (a malformed receipt is a failure, never a crash of the scorer)
            fails.append("run %s: receipts not derivable: %r" % (run, e))
            return None
        diff = sorted(k for k in set(d) | (set(c) - {"tool_sha256"}) if c.get(k) != d.get(k) or not same_json(c.get(k), d.get(k)))
        if diff:
            fails.append("run %s: check file disagrees with its receipts in %s" % (run, ",".join(diff)))
            return None
        D[run] = d
        return d
    out = dict(lane="m2-inverse-fullphys", oracle_pin=PIN, runs={}, mutants={}, totals={})
    tot = dict(ac2_words=0, ac2_mismatch=0, iteration_mismatch=0, accuracy_mismatch=0, compares=0, fresh_compared=0, fresh_bad=0,
               geom_bad=0, rollback_probes=0, rollback_bad=0, roi_values=0, roi_mismatch=0, roi_wet_mismatch=0, roi_compares=0,
               boundary_bad=0, boundary_custom=0, device_updates=0, oom_sweeps=0, oom_refusals=0, oom_bad=0)
    roi_q = {}
    roi_dir_naut = 0
    for run in ORACLE_RUNS + TILE_RUNS:
        c = L(run)
        if c is None:
            continue
        need(c["pass"] is True, "run %s: %s" % (run, "; ".join(v[1] for v in c["violations"][:3])))
        need(c["tool"] == "rel" and Z(c["mutant"]), "run %s not on the release objects" % run)
        for k in ("ac2_words", "ac2_mismatch", "iteration_mismatch", "accuracy_mismatch", "fresh_compared", "fresh_bad", "geom_bad",
                  "rollback_bad", "roi_values", "roi_mismatch", "roi_wet_mismatch", "boundary_bad", "device_updates", "oom_bad"):
            tot[k] += c[k]
        tot["compares"] += c["compares_done"]
        tot["roi_compares"] += c["roi_done"]
        tot["rollback_probes"] += len(c["rollback"]) + len(c["bndprobe"])
        tot["oom_sweeps"] += len(c["oomsweep"])
        tot["oom_refusals"] += sum(x["refused"] for x in c["oomsweep"] if I(x["refused"]))
        tot["boundary_custom"] += sum(1 for b in c["boundary"] if b["src"] != "none" and b["ok"] is True and
                                      I(b["differ_from_base"]) and b["differ_from_base"] > 0)
        for nm, x in c["roi_per_qty"].items():
            t = roi_q.setdefault(nm, dict(values=0, mismatch=0, defined=0, nonzero=0))
            for k in t:
                t[k] += x[k]
        for rc_ in c["roi_checks"]:
            dq = rc_["per_qty"].get("Dir", {})
            if I(rc_["bnaut"]) and rc_["bnaut"] == 1 and Z(dq.get("mismatch")) and I(dq.get("defined")):
                roi_dir_naut += dq["defined"]
        out["runs"][run] = dict(pass_=c["pass"], B=c["B"], G=c["G"], compares=c["compares_done"], ac2_words=c["ac2_words"],
                                ac2_mismatch=c["ac2_mismatch"], roi_values=c["roi_values"], roi_mismatch=c["roi_mismatch"],
                                solve_s=[x["seconds"] for x in c["solves"]], iterations=sorted({ch["iterations_engine"] for ch in c["checks"] if I(ch["iterations_engine"])}),
                                icond=sorted({ch["icond"] for ch in c["checks"] if I(ch["icond"])}), device_updates=c["device_updates"],
                                oom_sweeps=len(c["oomsweep"]), tiling=c["tiling"])
    R = out["runs"]
    need(same_json(R.get("har_b8_cuda", {}).get("G"), 8), "har_b8_cuda G != 8")
    need(same_json(R.get("fix_b64_cuda", {}).get("compares"), 64), "fix_b64_cuda must compare 64 slots")
    need(same_json(R.get("mart_b2_cuda", {}).get("compares"), 2), "mart_b2_cuda must compare 2 slots")
    for wr in ("har_warm_cpu", "har_warm_cuda", "fix_warm_cuda", "bnd_fix_cuda"):
        need(4 in R.get(wr, {}).get("icond", []), "%s without an ICOND=4 compare" % wr)
    dm = L("ds_mart_cuda")
    need(dm is not None and all(isinstance(ch["oracle"], str) for ch in dm["checks"]) and
         same_json(sorted(ch["oracle"] for ch in dm["checks"]), ["mart_ds0", "mart_ds1"]),
         "ds_mart_cuda must compare two distinct MART seabeds")
    need(tot["ac2_mismatch"] == 0 and tot["ac2_words"] > 0, "AC2 mismatches")
    need(tot["roi_mismatch"] == 0 and tot["roi_values"] > 0 and tot["roi_wet_mismatch"] == 0, "ROI mismatches")
    need(tot["roi_compares"] == tot["compares"], "ROI compares != AC2 compares")
    need(tot["iteration_mismatch"] == 0 and tot["accuracy_mismatch"] == 0, "iteration / accuracy-log mismatches")
    need(tot["fresh_bad"] == 0 and tot["geom_bad"] == 0 and tot["fresh_compared"] > 0, "fresh-build table / geometry mismatches")
    want_rb = sum(plan_ops(P[r]["lines"]).count("rollback") + plan_ops(P[r]["lines"]).count("bndprobe") for r in ORACLE_RUNS + TILE_RUNS)
    need(tot["rollback_bad"] == 0 and tot["rollback_probes"] == want_rb > 0, "rollback / set_boundary probes")
    need(tot["oom_sweeps"] == P["oom_fix_cuda"]["oomsweeps"] and tot["oom_bad"] == 0 and tot["oom_refusals"] > 0,
         "allocation-failure sweeps")
    for nm in CANON + ["PkDir", "Depth", "Urms"]:
        x = roi_q.get(nm, {})
        need(all(I(x.get(k)) for k in ("values", "defined", "nonzero", "mismatch")) and
             x["values"] > 0 and x["defined"] > 0 and x["nonzero"] > 0 and x["mismatch"] == 0,
             "ROI field %s not compared, all zero or mismatching" % nm)
    need(roi_dir_naut > 0, "no NAUTICAL (BNAUT = 1) Dir compared")
    need(tot["boundary_custom"] >= 3 and tot["boundary_bad"] == 0, "custom boundary ingestion")
    need(tot["device_updates"] > 0, "no device-pointer BOTLEV update")
    out["roi_per_qty"] = roi_q
    out["roi_dir_nautical_defined"] = roi_dir_naut
    # mutants: exact id, validation objects, the run completed (every plan op answered, rc 0) and the registered
    # comparison found the defect
    for m, (mid, cats, what) in MUTANTS.items():
        c = L(m)
        if c is None:
            continue
        vc = {v[0] for v in c["violations"]}
        completed = Z(c["tool_rc"]) and not (vc & {"ops", "rc", "create"})
        killed = completed and c["tool"] == "val" and I(c["mutant"]) and c["mutant"] == mid == P[m]["mutant"] and bool(vc & set(cats))
        out["mutants"][m] = dict(what=what, id=c["mutant"], killed=killed, by=sorted(vc), tool_rc=c["tool_rc"])
        need(killed, "mutant %s not killed" % m)
    # the stale-geometry mutant changes the group CRC (control: same bathymetry, fresh geometry)
    mg, ct = L("mut_stale_geom"), L("mut_control_tables")
    if mg and ct:
        cg = [u["crc"] for u in mg["updates"] if I(u["g"]) and u["g"] == 1 and os.path.basename(u["src"]) == "fix_v1.0001.swgc"]
        cc = [u["crc"] for u in ct["updates"] if I(u["g"]) and u["g"] == 1 and os.path.basename(u["src"]) == "fix_v1.0001.swgc"]
        crc_differs = bool(cg and cc and I(cg[0]) and I(cc[0]) and cg[0] != cc[0])
        geo_only = bool(mg["fresh"]) and all(all(Z(f[k]) for k in FRESH_FAMS) and I(f["geom"]) and f["geom"] > 0 for f in mg["fresh"])
        out["mutants"]["mut_stale_geom"].update(crc_differs=crc_differs, geometry_only=geo_only)
        need(crc_differs, "stale geometry does not change the group CRC")
        need(geo_only, "stale-geometry mutant not caught by the geometry words alone")
    for cn in CONTROLS:
        ctl = L(cn)
        need(ctl is not None and ctl["pass"] is True and ctl["tool"] == "val" and Z(ctl["mutant"]), "validation control %s does not pass" % cn)
    rel = L("release")
    need(rel is not None and rel["pass"] is True and len(rel["release"]) == 5, "release isolation")
    prof = {}
    for p in PROFILE_NAMES:
        c = L("plan_" + p)
        if c is None:
            continue
        need(c["pass"] is True and len(c["budgetcap"]) == 2, "plan " + p)
        prof[p] = dict(budget_bytes={b["n"]: b["bytes"] for b in c["budget"]},
                       capacity_exact={b["gib"]: b["max_cases"] for b in c["budgetcap"]})
    for p in ("FIX-WD-5", "TNF-MART-5", "TNF-MEDA-10", "TNF-PORI-10"):
        t = R.get("tile_" + p, {}).get("tiling")
        prof.setdefault(p, {})["tiling"] = t
        need(isinstance(t, dict) and t["sha_equal"] is True and t["distinct"] is True and I(t["tiled_tiles"]) and
             I(t["untiled_tiles"]) and t["tiled_tiles"] > t["untiled_tiles"] and
             R.get("tile_" + p, {}).get("pass_") is True, "tiling identity " + p)
    out["profiles"] = prof
    # static isolation, coastal units, ASan + UBSan, clean checkout: part of the score itself (Sol r1 #2)
    ok, why, st = static_verdict(res)
    need(ok, why)
    out["static"] = st
    out["coastal_batch_unit"] = {}
    for k in ("asan", "cuda"):
        ok, why, info = unit_verdict(res, k)
        need(ok, why)
        out["coastal_batch_unit"][k] = info
    ok, av = asan_verdict(work)
    need(ok, "asan full-physics run: rc %s, sanitizer report %s, %s oom sweeps, violations %s" % (
        av.get("rc"), av.get("sanitizer_report"), av.get("oomsweep"), av.get("violations", av)))
    sp = os.path.join(res, "asan_fp.json")
    try:
        need(os.path.exists(sp) and same_json(load_strict(sp), av), "asan summary file disagrees with the raw ASan run")
    except Exception as e:  # noqa: BLE001
        need(False, "asan summary not strict JSON: %s" % e)
    out["asan_fullphys"] = av
    ok, why, co = checkout_verdict(res)
    need(ok, why)
    out["checkout"] = co
    out["totals"] = tot
    out["fails"] = fails
    out["pass"] = not fails
    dump(outp, out)
    print("[gate_m2fp] score: %s (%d fails)" % ("PASS" if not fails else "FAIL", len(fails)), flush=True)
    for f in fails:
        print("  - " + f, flush=True)
    return 0 if not fails else 1


def s9_fails(sel, asan, dirty, score_rc, g_pass):
    """the gate's S9 verdict over the selftest / ASan summaries, checkout and scorer rc: exact JSON true only
    ({"pass_": 1} is not a pass, Neon Pass-2 A1)"""
    f = []
    if not isinstance(sel, dict) or sel.get("pass_") is not True:
        f.append("scorer selftest")
    if not isinstance(asan, dict) or asan.get("pass_") is not True:
        f.append("asan full-physics run")
    if dirty != "0":
        f.append("dirty checkout")
    if score_rc != "0" or g_pass is not True:
        f.append("scorer rc %s" % score_rc)
    return f


# ---- scorer selftest ----------------------------------------------------------------------------------------------
def cache_probes(work):
    """bound reuse (Sol r1 #5): a valid record is reused; a changed input (wind file, boundary, src.hot, deck), a changed
    pin file, a corrupt / incomplete receipt or a changed artifact is not"""
    import tempfile
    out = []
    with tempfile.TemporaryDirectory(dir=work) as td:
        od = os.path.join(td, "oracle")
        os.makedirs(od)
        for ext, data in ((".hot", b"hot"), (".mat", b"mat")):
            open(os.path.join(od, "x" + ext), "wb").write(data)
        inputs = {"INPUT": "a" * 64, "nest.bot": "b" * 64, "wind_20260320_0600.dat": "c" * 64, "nestbnd_20260320_06": "d" * 64,
                  "src.hot": "e" * 64}
        pin = oracle_pin_identity()
        arts = {"hot_sha256": os.path.join(od, "x.hot"), "mat_sha256": os.path.join(od, "x.mat")}
        rec = dict(case="x", iterations=3, accuracy=[1.0], exe_sha256=PIN, inputs=inputs, pin=pin, input_key=input_key(inputs, pin),
                   hot_sha256=sha(arts["hot_sha256"]), mat_sha256=sha(arts["mat_sha256"]))
        rp = os.path.join(od, "x.json")

        def probe(label, expect, rec_txt=None, inp=None, pn=None, art_patch=None):
            open(rp, "w").write(rec_txt if rec_txt is not None else json.dumps(rec))
            if art_patch:
                open(arts["hot_sha256"], "wb").write(art_patch)
            ok, why = reuse_ok(rp, "x", inp or inputs, pn or pin, arts, ORACLE_FIELDS)
            open(arts["hot_sha256"], "wb").write(b"hot")
            out.append(dict(probe="cache_" + label, reused=ok, why=why, failed=not ok, expect_reuse=expect))
        probe("baseline", True)
        for k in ("wind_20260320_0600.dat", "nestbnd_20260320_06", "src.hot", "INPUT"):
            probe("changed_" + k, False, inp=dict(inputs, **{k: "f" * 64}))
        probe("extra_input", False, inp=dict(inputs, **{"spec.dat": "f" * 64}))
        probe("pin_file_changed", False, pn=dict(pin, **{"oracle/SHA256SUMS": "0" * 64}))
        probe("dup_key_receipt", False, rec_txt=json.dumps(rec)[:-1] + ', "case": "x"}')
        probe("nan_receipt", False, rec_txt=json.dumps(rec).replace('"iterations": 3', '"iterations": NaN'))
        probe("truncated_receipt", False, rec_txt=json.dumps(rec)[:40])
        probe("receipt_without_inputs", False, rec_txt=json.dumps({k: v for k, v in rec.items() if k != "inputs"}))
        probe("hot_artifact_changed", False, art_patch=b"hot2")
        probe("receipt_of_other_case", False, rec_txt=json.dumps(dict(rec, case="y")))
        probe("inputs_not_dict_int", False, rec_txt=json.dumps(dict(rec, inputs=123)))
        probe("inputs_not_dict_list", False, rec_txt=json.dumps(dict(rec, inputs=["INPUT"])))
        probe("pin_not_dict_list", False, rec_txt=json.dumps(dict(rec, pin=["oracle/SHA256SUMS"])))
        probe("iterations_true", False, rec_txt=json.dumps(dict(rec, iterations=True)))
        probe("accuracy_bool", False, rec_txt=json.dumps(dict(rec, accuracy=[True])))
        probe("hot_sha256_not_string", False, rec_txt=json.dumps(dict(rec, hot_sha256=1)))
    return out


S2_STUBS = ("zero_info", "one", "two_and_info", "stdout_not_at_start", "stderr_ptx_line", "rc1", "rc255_with_ptx")


def s2_probes():
    """the gate's S2 PTX count (lptx_count of scripts/gate_m2_inverse_fullphys.sh, Neon Pass-3 Class A): stub cuobjdump
    replays (0-PTX info line on stderr -> 0, '^PTX file' stdout lines counted, a stderr / mid-line 'PTX file' -> 0,
    rc != 0 -> failure) plus the real cuobjdump on the release objects of this checkout's cuda build (0 PTX each)"""
    elfs = [q for q in (os.path.join(ROOT, "build", "cuda", x) for x in ("batch_fp_tool", "batch_fp_tool_val", "libswg_batch.so"))
            if os.path.exists(q)]
    pr = subprocess.run(["bash", os.path.join(ROOT, "scripts", "gate_m2_inverse_fullphys.sh"), "--lptx-selftest"] + elfs,
                        capture_output=True, text=True)
    out = []
    for ln in pr.stdout.splitlines():
        try:
            out.append(loads_strict(ln))
        except Exception:  # noqa: BLE001
            out.append(dict(probe="unparsable", line=ln[:200], ok=False))
    names = [x.get("probe") for x in out]
    ok = (pr.returncode == 0 and names[:len(S2_STUBS)] == ["s2_stub_" + n for n in S2_STUBS] and
          len(out) == len(S2_STUBS) + len(elfs) and all(x.get("ok") is True for x in out))
    return dict(pass_=ok, rc=pr.returncode, probes=out, n_live=len(elfs), stderr=pr.stderr[-400:])


def cmd_selftest(work, outp):
    """tampered copies of the evidence must FAIL the scorer: the 21 negative probes of the Sol r1 review (score_probes.json,
    reproduced here with the same mutations) plus consistent forgeries (raw receipts, check file and its hash binding all
    rewritten together, so only the verdict itself can catch them) and the bound-reuse probes of the oracle cache"""
    import tempfile
    res = os.path.join(work, "res")
    probes = []

    def probe(label, mutate):
        with tempfile.TemporaryDirectory(dir=work) as td:
            shutil.copytree(res, os.path.join(td, "res"), ignore=shutil.ignore_patterns("scorer_selftest.json"))
            if mutate:
                mutate(os.path.join(td, "res"))
            pr = subprocess.run([sys.executable, os.path.abspath(__file__), "score", td, os.path.join(td, "g.json")],
                                capture_output=True, text=True)
            probes.append(dict(probe=label, rc=pr.returncode, failed=pr.returncode != 0,
                               fails=[ln[4:] for ln in pr.stdout.splitlines() if ln.startswith("  - ")][:4] or
                               [ln for ln in pr.stdout.splitlines() if "scorer exception" in ln][:1], err=pr.stderr[-300:]))

    def edit_json(fname, fn):
        def m(rd):
            pth = os.path.join(rd, fname)
            o = load_strict(pth)
            fn(o)
            dump(pth, o)
        return m

    def edit_txt(fname, fn):
        def m(rd):
            pth = os.path.join(rd, fname)
            open(pth, "w").write(fn(open(pth).read()))
        return m

    def edit(run, fn):
        return edit_json("check_%s.json" % run, fn)

    def forge(run, raw_fn=None, chk_fn=None):
        """consistent forgery: rewrite the raw receipts, re-derive the check file from them and re-bind its hash"""
        def m(rd):
            tp = os.path.join(rd, "tool_%s.jsonl" % run)
            recs = read_jsonl(tp)
            c = load_strict(os.path.join(rd, "check_%s.json" % run))
            if raw_fn:
                raw_fn(recs)
            if chk_fn:
                chk_fn(c)
            with open(tp, "w") as f:
                for r in recs:
                    f.write(json.dumps(r, allow_nan=False) + "\n")
            rc = int(open(os.path.join(rd, "tool_%s.rc" % run)).read().strip())
            d = derive(run, plans(work)[run], recs, rc, c["checks"], c["roi_checks"])
            d["tool_sha256"] = sha(tp)
            dump(os.path.join(rd, "check_%s.json" % run), d)
        return m

    def first(recs, op, **kw):
        return next(r for r in recs if r["op"] == op and all(r.get(k) == v for k, v in kw.items()))
    probe("baseline", None)
    # --- the 21 probes of the Sol r1 review (cr-m2-fullphys/r1/score_probes.json), same mutations
    probe("missing_check", lambda rd: os.remove(os.path.join(rd, "check_har_b8_cuda.json")))
    probe("duplicate_key", edit_txt("check_fix_b1_cuda.json", lambda t: t.replace('"ac2_mismatch": 0', '"ac2_mismatch": 1, "ac2_mismatch": 0', 1)))
    probe("NaN", edit_txt("check_fix_b1_cuda.json", lambda t: t.replace('"ac2_mismatch": 0', '"ac2_mismatch": NaN', 1)))
    probe("1e309", edit_txt("check_fix_b1_cuda.json", lambda t: t.replace('"ac2_mismatch": 0', '"ac2_mismatch": 1e309', 1)))
    probe("roi_total_0_to_1", edit("fix_b1_cuda", lambda o: o.update(roi_mismatch=1)))
    probe("ac2_total_0_to_1", edit("fix_b1_cuda", lambda o: o.update(ac2_mismatch=1)))
    probe("ac2_receipt_0_to_1", edit("fix_b1_cuda", lambda o: o["checks"][0].update(mismatch=1)))
    probe("iteration_total_0_to_1", edit("fix_b1_cuda", lambda o: o.update(iteration_mismatch=1)))
    probe("fresh_receipt_deleted", edit("fix_b1_cuda", lambda o: o["fresh"].pop()))
    probe("rollback_count_deleted", edit("fix_warm_cuda", lambda o: o["rollback"].pop()))
    probe("rollback_failed_receipt", edit("fix_warm_cuda", lambda o: o["rollback"][0].update(crc_same=False)))
    probe("rollback_bad_0_to_1", edit("fix_warm_cuda", lambda o: o.update(rollback_bad=1)))
    probe("surviving_mutant", edit("mut_no_rollback", lambda o: o.update(rollback_bad=0)))
    probe("wrong_mutant_id", edit("mut_cold_base_bnd", lambda o: o.update(mutant=1)))
    probe("roi_receipt_deleted", edit("ds_fix_cuda", lambda o: o["roi_checks"].pop()))
    probe("release_failed_flag", edit("release", lambda o: o.update(**{"pass": False})))
    probe("release_fp_admitted_receipt", edit("release", lambda o: o["release"][0].update(refused=False)))
    probe("dirty", edit_json("checkout.json", lambda o: o.update(dirty_files=1)))
    probe("asan_failed", edit_json("asan_fp.json", lambda o: o.update(pass_=False)))
    probe("coastal_unit_failure", edit_txt("batch_unit_cuda.summary", lambda t: "[batch_unit] 20 passed, 1 failed\n"))
    probe("release_static_leak", edit_json("static.json", lambda o: o.update(libswg_batch_fullphys_symbols=1)))
    # --- consistent forgeries (raw receipts + check file + hash binding): only the verdict can catch them
    probe("forged_surviving_mutant", forge("mut_no_rollback", raw_fn=lambda rs: [r.update(crc_same=True) for r in rs if r["op"] == "rollback"]))
    probe("forged_release_admits_fp", forge("release", raw_fn=lambda rs: rs[0].update(refused=False)))
    probe("forged_rollback_crc", forge("fix_warm_cuda", raw_fn=lambda rs: first(rs, "rollback").update(crc_same=False)))
    probe("forged_fresh_geom", forge("fix_b8_cuda", raw_fn=lambda rs: first(rs, "fresh").update(geom=1)))
    probe("forged_oom_threw", forge("oom_fix_cuda", raw_fn=lambda rs: first(rs, "oomsweep").update(threw=1)))
    probe("forged_oom_crc", forge("oom_fix_cuda", raw_fn=lambda rs: first(rs, "oomsweep").update(crc_bad=1)))
    probe("forged_receipt_dropped", forge("har_g2_cuda", raw_fn=lambda rs: rs.remove(first(rs, "fresh"))))
    probe("forged_iterations", forge("fix_b8_cuda", raw_fn=lambda rs: first(rs, "solve")["receipts"][0].update(iterations=99)))
    probe("forged_ac2_receipt", forge("nest_b4_cuda", chk_fn=lambda c: c["checks"][1].update(mismatch=3)))
    probe("forged_roi_field", forge("ds_nest_cuda", chk_fn=lambda c: c["roi_checks"][0]["per_qty"]["Ssurf"].update(mismatch=1)))
    probe("forged_ds_mart_same_seabed", forge("ds_mart_cuda", chk_fn=lambda c: [x.update(oracle="mart_ds1") for x in c["checks"]]))
    probe("forged_tile_sha", forge("tile_TNF-MEDA-10", raw_fn=lambda rs: [r for r in rs if r["op"] == "sha"][-1].update(ac2_sha256="0" * 64)))
    probe("forged_tile_not_distinct", forge("tile_FIX-WD-5", raw_fn=lambda rs: [r.update(ac2_sha256="1" * 64, roi_sha256="2" * 64)
                                                                                 for r in rs if r["op"] == "sha"]))
    probe("forged_single_tile", forge("tile_TNF-MART-5", raw_fn=lambda rs: [r.update(tiles=2) for r in rs if r["op"] == "solve"]))
    probe("forged_budgetcap", forge("plan_FIX-WD-5", raw_fn=lambda rs: first(rs, "budgetcap").update(budget_next=1)))
    probe("forged_tool_sha_differs", forge("fix_b1_cuda", chk_fn=lambda c: c["checks"][0].update(sha256_tool_ok=False)))
    probe("forged_mutant_wrong_comparison", forge("mut_stale_geom", raw_fn=lambda rs: first(rs, "fresh").update(geom=0)))
    probe("forged_mutant_rc139", lambda rd: open(os.path.join(rd, "tool_mut_group_map.rc"), "w").write("139\n"))
    # --- raw / summary tampering
    probe("raw_tool_output_appended", edit_txt("tool_fix_b1_cuda.jsonl", lambda t: t + '{"op":"crc","groups":[],"slots":[]}\n'))
    probe("unit_json_check_failed", edit_json("unit_cuda.json", lambda o: o["checks"][0].update(**{"pass": False})))
    probe("unit_u6b_missing", edit_json("unit_asan.json", lambda o: o.update(checks=[c for c in o["checks"] if not c["check"].startswith("U6b")])))
    probe("asan_sanitizer_report", edit_txt("asan_fp.err", lambda t: t + "==1==ERROR: AddressSanitizer: heap-buffer-overflow\n"))
    probe("asan_raw_rc", lambda rd: open(os.path.join(rd, "asan_fp.rc"), "w").write("1\n"))
    probe("static_ptx", edit_json("static.json", lambda o: o.update(tool_ptx_files=1)))
    probe("static_exports", edit_json("static.json", lambda o: o.update(libswg_batch_exports=o["libswg_batch_exports"] + 1)))
    probe("checkout_commit", edit_json("checkout.json", lambda o: o.update(commit="0" * 40)))
    probe("missing_profile", lambda rd: os.remove(os.path.join(rd, "check_plan_TNF-LASA-5.json")))
    probe("missing_tile_run", lambda rd: os.remove(os.path.join(rd, "check_tile_TNF-PORI-10.json")))
    # --- bool-as-int (Neon Pass-2 A1): JSON false / true where an exact integer is required
    probe("bool_static_fp_syms_false", edit_json("static.json", lambda o: o.update(libswg_batch_fullphys_symbols=False)))
    probe("bool_static_ptx_false", edit_json("static.json", lambda o: o.update(tool_ptx_files=False)))
    probe("bool_static_stack_false", edit_json("static.json", lambda o: o.update(tool_stack_or_local_nonzero=False)))
    probe("bool_static_tool_syms_true", edit_json("static.json", lambda o: o.update(tool_fullphys_symbols=True)))
    probe("bool_checkout_dirty_false", edit_json("checkout.json", lambda o: o.update(dirty_files=False)))
    probe("bool_unit_cuda_fail_false", edit_json("unit_cuda.json", lambda o: o.update(fail=False)))
    probe("bool_raw_geom_false", forge("fix_b8_cuda", raw_fn=lambda rs: first(rs, "fresh").update(geom=False)))
    probe("bool_raw_compda_false", forge("fix_b8_cuda", raw_fn=lambda rs: first(rs, "fresh").update(compda=False)))
    probe("bool_raw_oom_threw_false", forge("oom_fix_cuda", raw_fn=lambda rs: first(rs, "oomsweep").update(threw=False)))
    probe("bool_raw_oom_crc_bad_false", forge("oom_fix_cuda", raw_fn=lambda rs: first(rs, "oomsweep").update(crc_bad=False)))
    probe("bool_raw_solve_status_false", forge("fix_b1_cuda", raw_fn=lambda rs: first(rs, "solve")["receipts"][0].update(status=False)))
    probe("bool_check_ac2_mismatch_false", forge("fix_b1_cuda", chk_fn=lambda c: c["checks"][0].update(mismatch=False)))
    probe("bool_check_roi_wet_false", forge("fix_b1_cuda", chk_fn=lambda c: c["roi_checks"][0].update(wet_mismatch=False)))
    probe("bool_raw_roi_atan2_false", forge("fix_b1_cuda", raw_fn=lambda rs: first(rs, "roi").update(atan2_undecided=False)))
    probe("bool_mut_stale_dcta_mutant_true", edit("mut_stale_dcta", lambda o: o.update(mutant=True)))
    # --- Neon Pass-3 residual A1 + r4 exhaustive comparison audit: bool / float where an exact integer is required, and
    # non-object evidence (each of these is a consistent forgery or a summary edit that the pre-r4 scorer PASSED or crashed on)
    probe("bool_asan_fp_rc_false", edit_json("asan_fp.json", lambda o: o.update(rc=False)))
    probe("bool_asan_fp_records_float", edit_json("asan_fp.json", lambda o: o.update(records=float(o["records"]))))
    probe("bool_tile_vram_cap_false", forge("tile_FIX-WD-5", raw_fn=lambda rs: first(rs, "solve").update(vram_cap=False)))
    probe("bool_tile_tiles_true", forge("tile_TNF-MEDA-10", raw_fn=lambda rs: first(rs, "solve").update(tiles=True)))
    probe("bool_tile_size_true", forge("tile_TNF-MART-5", raw_fn=lambda rs: [r for r in rs if r["op"] == "solve"][1].update(tile_size=[True, True])))
    probe("bool_tile_tiled_int1", forge("tile_FIX-WD-5", raw_fn=lambda rs: [r.update(tiled=1) for r in rs if r["op"] == "solve"]))
    probe("bool_tile_sha_slot_true", forge("tile_TNF-MEDA-10", raw_fn=lambda rs: [r.update(slot=True) for r in rs
                                                                                  if r["op"] == "sha" and r["slot"] == 1]))

    def icond_float(rs):
        for r in rs:
            for x in r.get("receipts", []):
                if x["icond"] == 4:
                    x["icond"] = 4.0
    probe("float_raw_icond_4", forge("fix_warm_cuda", raw_fn=icond_float,
                                     chk_fn=lambda c: [ch.update(icond=4.0) for ch in c["checks"] if ch["icond"] == 4]))
    probe("bool_raw_bnaut_true", forge("fix_b1_cuda", raw_fn=lambda rs: [r.update(bnaut=True) for r in rs if r["op"] == "roi"],
                                       chk_fn=lambda c: [x.update(bnaut=True) for x in c["roi_checks"]]))

    def accur_true(rs):
        for r in rs:
            for x in r.get("receipts", []):
                x["accur"][1] = True
    probe("bool_raw_accur_true", forge("fix_b1_cuda", raw_fn=accur_true,
                                       chk_fn=lambda c: [ch.update(accuracy_engine=["1.00"] + ch["accuracy_engine"][1:],
                                                                   accuracy_oracle=["1.00"] + ch["accuracy_oracle"][1:]) for ch in c["checks"]]))
    probe("bool_check_per_qty_defined_true", forge("fix_b1_cuda", chk_fn=lambda c: next(iter(c["roi_checks"][0]["per_qty"].values())).update(defined=True)))
    probe("bool_mut_stale_geom_geom_true", forge("mut_stale_geom", raw_fn=lambda rs: [r.update(geom=True) for r in rs
                                                                                      if r["op"] == "fresh" and r["geom"] != 0]))
    probe("float_budgetcap_gib", forge("plan_FIX-WD-5", raw_fn=lambda rs: first(rs, "budgetcap").update(gib=float(first(rs, "budgetcap")["gib"]))))
    probe("float_raw_update_crc", forge("fix_b8_cuda", raw_fn=lambda rs: first(rs, "update").update(crc=float(first(rs, "update")["crc"]))))
    probe("bool_raw_roi_requested_true", forge("fix_b1_cuda", raw_fn=lambda rs: first(rs, "roi").update(requested=[True] * len(QNAMES))))
    probe("static_not_object", edit_txt("static.json", lambda t: "[]\n"))
    probe("checkout_not_object", edit_txt("checkout.json", lambda t: "[]\n"))
    probe("unit_checks_not_list", edit_json("unit_cuda.json", lambda o: o.update(checks={})))
    probe("asan_raw_non_object_record", edit_txt("asan_fp.jsonl", lambda t: "[1]\n" + t))
    s9 = [dict(probe="s9_" + lb, failed=bool(s9_fails(*a)), fails=s9_fails(*a)) for lb, a in (
        ("baseline", ({"pass_": True}, {"pass_": True}, "0", "0", True)),
        ("selftest_pass_int1", ({"pass_": 1}, {"pass_": True}, "0", "0", True)),
        ("asan_pass_int1", ({"pass_": True}, {"pass_": 1}, "0", "0", True)),
        ("selftest_missing", (None, {"pass_": True}, "0", "0", True)),
        ("selftest_not_object", ([True], {"pass_": True}, "0", "0", True)),
        ("score_pass_int1", ({"pass_": True}, {"pass_": True}, "0", "0", 1)),
        ("score_rc1", ({"pass_": True}, {"pass_": True}, "0", "1", True)))]
    cp = cache_probes(work)
    s2 = s2_probes()
    sol21 = probes[1:22]
    ok = (probes[0]["rc"] == 0 and all(p["failed"] for p in probes[1:]) and len(sol21) == 21 and
          all(p["rc"] == 1 and "Traceback" not in p.get("err", "") for p in probes[1:]) and
          cp[0]["reused"] is True and all(p["failed"] for p in cp[1:]) and not s9[0]["failed"] and all(p["failed"] for p in s9[1:]) and
          s2["pass_"] is True)
    dump(outp, dict(probes=probes, cache_probes=cp, s9_probes=s9, s2_lptx=s2, n_s9=len(s9) - 1, n_s9_failed=sum(p["failed"] for p in s9[1:]), pass_=ok, n=len(probes) - 1, n_failed=sum(p["failed"] for p in probes[1:]),
                    sol_r1_probes=len(sol21), sol_r1_failed=sum(p["failed"] for p in sol21), n_cache=len(cp) - 1,
                    n_cache_refused=sum(p["failed"] for p in cp[1:])))
    print("[gate_m2fp] scorer selftest: %s (%d/%d tamper probes FAIL, Sol r1 %d/21, cache %d/%d refused, S9 %d/%d, S2 lptx %d/%d ok (%d live))" % (
        "PASS" if ok else "FAIL", sum(p["failed"] for p in probes[1:]), len(probes) - 1, sum(p["failed"] for p in sol21),
        sum(p["failed"] for p in cp[1:]), len(cp) - 1, sum(p["failed"] for p in s9[1:]), len(s9) - 1,
        sum(1 for x in s2["probes"] if x.get("ok") is True), len(s2["probes"]), s2["n_live"]), flush=True)
    for p in probes:
        if (p["probe"] == "baseline") == p["failed"] or (p["probe"] != "baseline" and (p["rc"] != 1 or "Traceback" in p["err"])):
            print("  ! %s rc=%d %s" % (p["probe"], p["rc"], p["fails"]), flush=True)
    return 0 if ok else 1


def cmd_asan(work):
    ok, av = asan_verdict(work)
    dump(os.path.join(work, "res", "asan_fp.json"), av)
    print("[gate_m2fp] asan: %s %s" % ("PASS" if ok else "FAIL", "" if ok else av.get("violations", av)), flush=True)
    return 0 if ok else 1


def main():
    a = sys.argv[1:]
    if not a:
        die(__doc__)
    if a[0] == "prep":
        jobs = int(a[a.index("--jobs") + 1]) if "--jobs" in a else 4
        cmd_prep(a[1], a[2], jobs)
    elif a[0] == "_oracle":
        one_oracle(a[1], a[2])
    elif a[0] == "_capsule":
        one_capsule(a[1], a[2], a[3])
    elif a[0] == "plans":
        cmd_plans(a[1])
    elif a[0] == "check":
        cmd_check(a[1], a[2])
    elif a[0] == "score":
        try:
            rc = cmd_score(a[1], a[2])
        except Exception as e:  # noqa: BLE001  (malformed evidence is a FAIL with a reason, never a bare traceback)
            print("[gate_m2fp] score: FAIL (scorer exception %r)" % (e,), flush=True)
            rc = 1
        sys.exit(rc)
    elif a[0] == "clean":  # the gate's final generate -> check -> delete step (validated, no shell rm -rf)
        removed = [leaf for leaf in ("oracle", "cap", "dumps", "run") if safe_rmtree(os.path.join(a[1], leaf))]
        print("[gate_m2fp] clean: removed %s" % (" ".join(removed) or "nothing"), flush=True)
    elif a[0] == "selftest":
        sys.exit(cmd_selftest(a[1], a[2]))
    elif a[0] == "asan":
        sys.exit(cmd_asan(a[1]))
    else:
        die("unknown command " + a[0])


if __name__ == "__main__":
    main()
