#!/usr/bin/env python3
"""Oracle fixture for the swanout1-exact ROI extractor (lane m2-roi-extract).

  mkfixture.py <tag> <outdir>            run one fixture (see FIXTURES) and write its bundle into <outdir>
  mkfixture.py --list                    fixture tags

For a fixture (case, variant) the script
  1. stages the suite case twice (oracle/tools/caseman.py stage: deck + inputs sha256-verified),
  2. edits both INPUT copies identically: optional SET lines after PROJ, and one extra block request
     BLOCK 'COMPGRID' NOHEAD 'swg_roi.mat' LAYOUT 3 XP YP <quantities>   before the first COMPUTE,
  3. runs the pristine serial oracle (oracle/build/serial, sha256 = cmake/oracle_pin.txt) in one copy and the
     instrumented oracle (oracle/build/inst) with iteration-end savepoints in the other,
  4. proves the evidence chain:  serial == inst byte for byte on every bit-preserving output and swg_roi.mat
     (savepoints do not change the computation); for variants without physics changes the serial outputs equal
     the case manifest's reference hashes (the extra BLOCK line changes nothing else);  the hotfile spectrum equals
     the last savepoint AC2 bit for bit (the savepoint state is the state SWAN's output routines read);
  5. writes the bundle: meta.json + raw little-endian arrays (state of the selected iterations, grid, and the
     expected SWAN output bits of every requested quantity), then deletes both run directories.
The bundle is consumed by build/<preset>/roi_oracle (tests/roi/roi_oracle.cpp) and tests/roi/check.py.
"""
import hashlib, json, os, re, shutil, struct, subprocess, sys, time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "oracle", "tools"))
sys.path.insert(0, os.path.join(ROOT, "tools", "swgio"))
import caseman  # noqa: E402
from swgsp import SwgspFile  # noqa: E402
from hotfile import read_hotfile  # noqa: E402

# SwgRoiQty (src/roi/roi_capi.h) -> SWAN keyword and the MAT-5 variable name SWAN writes (OVSNAM, swanmain.ftn)
QTY = {"HS": (0, "Hsig"), "TM01": (1, "Tm01"), "RTP": (2, "RTpeak"), "TPS": (3, "TPsmoo"), "DIR": (4, "Dir"),
       "DSPR": (5, "Dspr"), "QB": (6, "Qb"), "DISSURF": (7, "Ssurf"), "UBOT": (8, "Ubot"), "PDIR": (9, "PkDir"),
       "DEP": (10, "Depth"), "URMS": (11, "Urms")}
ALL = ["DEP", "HS", "TM01", "RTP", "TPS", "DIR", "PDIR", "DSPR", "QB", "DISSURF", "UBOT", "URMS"]
NOQB = [q for q in ALL if q != "QB"]   # ISURF = 0 decks: QB is undefined in the oracle (FINDINGS S10/S15, quirk Q1)

# tag: case, SET lines, quantities, physics_changed (deck reference hashes do not apply), iteration states kept,
#      ref_only: the manifest reference outputs that must still match (default: all of them)
FIXTURES = {
    "surfspot_a":        dict(case="m1b_roi_surfspot_a", set=[], qty=ALL, physics=False, states="all"),
    "surfspot_a_inrhog": dict(case="m1b_roi_surfspot_a", set=["SET INRHOG=1"], qty=ALL, physics=False, states="last",
                              ref_only=["swg_final.hot"]),   # INRHOG rescales the deck's own dissipation outputs
    "surfspot_b":        dict(case="m1b_roi_surfspot_b", set=[], qty=ALL, physics=False, states="all"),
    "surfspot_b_naut":   dict(case="m1b_roi_surfspot_b", set=["SET NAUTICAL", "SET NOR=80."], qty=ALL, physics=True,
                              states="last"),
    "wcap_calm":         dict(case="m1b_wcap_calm", set=[], qty=NOQB, physics=False, states="all"),
    "haringvliet01":     dict(case="haringvliet01", set=[], qty=ALL, physics=False, states="last"),
    "canairy_parent":    dict(case="canairy_parent", set=[], qty=ALL, physics=False, states="last"),
}
SENTINEL = 0x7F800001   # NANVAL written by SWRMAT for an exception value (swanout2.ftn:2909, 3027-3032)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def die(msg):
    sys.exit(f"[mkfixture] FAIL {msg}")


def patch_deck(path, set_lines, qty):
    lines = open(path).read().split("\n")
    out, done_set, done_blk = [], not set_lines, False
    for ln in lines:
        if not done_blk and re.match(r"^\s*COMP(UTE)?\b", ln, re.I):
            out.append("BLOCK 'COMPGRID' NOHEAD 'swg_roi.mat' LAYOUT 3 XP YP " + " ".join(qty))
            done_blk = True
        out.append(ln)
        if not done_set and re.match(r"^\s*PROJ", ln, re.I):
            out.extend(set_lines)
            done_set = True
    if not (done_set and done_blk):
        die(f"cannot patch deck {path}")
    open(path, "w").write("\n".join(out))


def run(exe, rundir, timeout, env_extra, cpus):
    env = dict(os.environ)
    env.update(env_extra)
    t0 = time.time()
    with open(os.path.join(rundir, "console.log"), "w") as log:
        rc = subprocess.call(["timeout", str(timeout), "nice", "-n", "19", "taskset", "-c", cpus, exe], cwd=rundir,
                             stdout=log, stderr=subprocess.STDOUT, env=env)
    wall = time.time() - t0
    if rc != 0 or not os.path.exists(os.path.join(rundir, "norm_end")):
        die(f"{exe} rc={rc} in {rundir} (no norm_end)")
    pr = caseman.parse_print(os.path.join(rundir, "PRINT"))
    if pr["severe_errors"]:
        die(f"severe errors in {rundir}/PRINT")
    return wall, pr


def load_mat5(path):
    """SWAN MAT-5 block file -> {name: uint32 array [MYK][MXK] (ix fastest)}; raw bits, no interpretation."""
    b = open(path, "rb").read()
    if len(b) < 128 or b[126:128] != b"IM":
        die(f"{path}: not a little-endian MAT-5 file")
    out, o = {}, 128
    while o < len(b):
        t, n = struct.unpack_from("<II", b, o)
        if t != 14:
            die(f"{path}: element type {t}")
        payload, o = b[o + 8:o + 8 + n], o + 8 + ((n + 7) // 8) * 8
        p, sub = 0, []
        while p < len(payload):
            tt, nn = struct.unpack_from("<II", payload, p)
            if tt >> 16:
                sub.append((tt & 0xFFFF, payload[p + 4:p + 4 + (tt >> 16)])); p += 8
            else:
                sub.append((tt, payload[p + 8:p + 8 + nn])); p += 8 + ((nn + 7) // 8) * 8
        dims = np.frombuffer(sub[1][1], "<i4")
        name = sub[2][1].decode("latin-1")
        if sub[3][0] != 7 or len(dims) != 2:
            die(f"{path}: {name} is not a 2-D single-precision matrix")
        a = np.frombuffer(sub[3][1], "<u4").reshape(tuple(int(d) for d in dims), order="F")   # [iy][ix]
        if name in out:
            die(f"{path}: duplicate variable {name}")
        out[name] = np.ascontiguousarray(a)
    return out


def main():
    if len(sys.argv) == 2 and sys.argv[1] == "--list":
        print("\n".join(FIXTURES)); return
    if len(sys.argv) != 3 or sys.argv[1] not in FIXTURES:
        sys.exit(__doc__)
    tag, outdir = sys.argv[1], os.path.abspath(sys.argv[2])
    fx = FIXTURES[tag]
    case = fx["case"]
    man = caseman.manifest(case)
    cpus = os.environ.get("SWG_CPUS") or die("SWG_CPUS unset (source scripts/host.sh)")
    pin = caseman.pinned_exe()
    exe_s = os.path.join(ROOT, "oracle", "build", "serial", "swan.exe")
    exe_i = os.path.join(ROOT, "oracle", "build", "inst", "swan.exe")
    if sha(exe_s) != pin:
        die(f"serial oracle {exe_s} is not the pinned reference {pin}")
    if os.path.exists(outdir) and os.listdir(outdir):
        die(f"{outdir} not empty")
    os.makedirs(outdir, exist_ok=True)
    rd_s, rd_i = os.path.join(outdir, "run_serial"), os.path.join(outdir, "run_inst")
    for rd in (rd_s, rd_i):
        caseman.stage(case, rd)
        patch_deck(os.path.join(rd, "INPUT"), fx["set"], fx["qty"])
    if sha(os.path.join(rd_s, "INPUT")) != sha(os.path.join(rd_i, "INPUT")):
        die("patched decks differ")
    tmo = int(man["timeout_s"])
    wall_s, pr_s = run(exe_s, rd_s, tmo, {}, cpus)
    niter = pr_s["iterations"]
    if not niter:
        die("no iteration count in the serial PRINT")
    sel = "all" if fx["states"] == "all" else f"{niter}:{niter}"
    spf = os.path.join(rd_i, "sp.swgsp")
    wall_i, pr_i = run(exe_i, rd_i, tmo, {"SWG_SP_FILE": spf, "SWG_SP_ITERSTATE": sel, "SWG_SP_VISIT": "none"}, cpus)

    # --- evidence chain -------------------------------------------------------------------------------------
    proof = {"serial_exe_sha256": pin, "inst_exe_sha256": sha(exe_i), "deck_sha256": sha(os.path.join(rd_s, "INPUT")),
             "iterations": niter, "wall_serial_s": round(wall_s, 3), "wall_inst_s": round(wall_i, 3)}
    outs = list(man["reference"]["outputs"]) + ["swg_roi.mat"]
    hs = {}
    for o in outs:
        a, b = os.path.join(rd_s, o), os.path.join(rd_i, o)
        if not (os.path.exists(a) and os.path.exists(b)):
            die(f"output {o} missing")
        hs[o] = sha(a)
        if hs[o] != sha(b):
            die(f"serial != inst on {o}")
    proof["serial_eq_inst"] = outs
    proof["swg_roi_mat_sha256"] = hs["swg_roi.mat"]
    if not fx["physics"]:
        refo = fx.get("ref_only") or list(man["reference"]["outputs"])
        bad = [o for o in refo if hs[o] != man["reference"]["outputs"][o]]
        if bad:
            die(f"serial outputs differ from the manifest reference: {bad}")
        if pr_s["iterations"] != man["iterations"]:
            die("iteration count differs from the manifest")
        proof["serial_eq_manifest_reference"] = refo

    f = SwgspFile(spf)
    dims = f.dims()
    cols = f.compda_cols()
    names = f.one("solve.scalars.names").data().split(",")
    vals = np.asarray(f.one("solve.scalars").data())
    if len(names) != vals.size:
        die(f"solve.scalars names {names} vs {vals.size} values")
    scal = {n.strip(): float(v) for n, v in zip(names, vals)}
    sv = f.one("solve.scalars")
    if sv.elsize != 4:
        die("solve.scalars is not REAL*4")
    scal_bits = {k: int(np.asarray(sv.data()).view("<u4")[i]) for i, k in enumerate(scal)}
    mxc, myc, mcgrd, mdc, msc = dims["MXC"], dims["MYC"], dims["MCGRD"], dims["MDC"], dims["MSC"]
    if dims["OPTG"] != 1 or dims["ONED"] != 0 or dims["KREPTX"] != 0:
        die(f"unsupported grid options {dict(dims)}")
    its = f.iterations()
    if its[-1] != niter:
        die(f"savepoint iterations {its} do not end at {niter}")
    keep = its if fx["states"] == "all" else [niter]
    opt = f.options(niter)
    if opt["ICUR"] != 0 or opt["IQCM"] != 0 or opt["LSETUP"] != 0:
        die(f"unsupported options {dict(opt)}")
    eff = pr_s["effective_options"]
    flags = " ".join(pr_s["flags"])
    bnaut = 1 if "nautical  convention" in flags or "nautical convention" in flags else 0
    if bnaut == 0 and "Cartesian convention" not in flags:
        die("direction convention not found in PRINT")
    inrhog = 1 if any("INRHOG" in s.upper() for s in fx["set"]) else 0
    dnorth = 90.0
    for s in fx["set"]:
        m = re.match(r"SET NOR=([-+0-9.]+)", s)
        if m:
            dnorth = float(m.group(1))

    # grid + state arrays (raw bits)
    np.asarray(f.one("solve.KGRPNT").data(), dtype="<i4").ravel(order="F").tofile(os.path.join(outdir, "kgrpnt.i4"))
    np.asarray(f.one("solve.SPCSIG").data(), dtype="<f4").ravel(order="F").tofile(os.path.join(outdir, "spcsig.f4"))
    np.asarray(f.one("solve.SPCDIR").data(), dtype="<f4").ravel(order="F").tofile(os.path.join(outdir, "spcdir.f4"))
    states = []
    for it in keep:
        st = f.state(it)
        ac2 = np.asarray(st["AC2"])
        cd = np.asarray(st["COMPDA"])
        if ac2.shape != (mdc, msc, mcgrd) or cd.shape[0] != mcgrd:
            die(f"state shapes {ac2.shape} {cd.shape}")
        fa = f"ac2_it{it:03d}.f4"
        ac2.ravel(order="F").astype("<f4", copy=False).tofile(os.path.join(outdir, fa))   # [k][is][id] = DIR_FAST
        fc = f"cols_it{it:03d}.f4"
        np.stack([cd[:, cols[c] - 1] for c in ("JDP2", "JQB", "JDSXS", "JUBOT")]).astype("<f4").tofile(
            os.path.join(outdir, fc))
        states.append({"iter": it, "ac2": fa, "cols": fc})
    # the savepoint state is the state of the output routines: last AC2 == hotfile AC2 bit for bit
    hot = read_hotfile(os.path.join(rd_s, "swg_final.hot"))
    if hot["real"] != "<f4" or hot["mdc"] != mdc or hot["msc"] != msc:
        die("hotfile kind/shape")
    last = np.fromfile(os.path.join(outdir, states[-1]["ac2"]), "<u4").reshape(mcgrd, msc * mdc)
    hv = np.asarray(hot["ac2"], "<f4").view("<u4").reshape(mdc * msc, -1, order="F")
    kidx = [int(k) for k in hot["index"].ravel() if k != 1]
    if len(kidx) != hv.shape[1] or sorted(kidx) != list(range(2, mcgrd + 1)):
        die("hotfile index does not cover KGRPNT 2..MCGRD")
    if not np.array_equal(hv.T, last[np.asarray(kidx) - 1]):
        die("hotfile AC2 != last savepoint AC2")
    proof["hotfile_ac2_eq_savepoint"] = int(hv.size)

    mat = load_mat5(os.path.join(rd_s, "swg_roi.mat"))
    exp_files = {}
    for q in fx["qty"]:
        nm = QTY[q][1]
        if nm not in mat:
            die(f"swg_roi.mat has no {nm} (has {list(mat)})")
        a = mat[nm]
        if a.shape != (myc, mxc):
            die(f"{nm} shape {a.shape}")
        fn = f"exp_{q}.u4"
        a.astype("<u4").tofile(os.path.join(outdir, fn))
        exp_files[q] = fn
    for nm in ("Xp", "Yp"):
        mat[nm].astype("<u4").tofile(os.path.join(outdir, f"exp_{nm}.u4"))
    np.asarray(f.one("solve.XCGRID").data(), dtype="<f4").ravel(order="F").tofile(os.path.join(outdir, "xcgrid.f4"))
    np.asarray(f.one("solve.YCGRID").data(), dtype="<f4").ravel(order="F").tofile(os.path.join(outdir, "ycgrid.f4"))

    meta = {"format": "swg-roi-fixture-1", "tag": tag, "case": case, "set": fx["set"], "physics_changed": fx["physics"],
            "mxc": mxc, "myc": myc, "mcgrd": mcgrd, "mdc": mdc, "msc": msc,
            "params": {"DDIR": scal["DDIR"], "FRINTF": scal["FRINTF"], "PI": scal["PI"], "GRAV": scal["GRAV"],
                       "DEPMIN": scal["DEPMIN"], "RHO": eff["RHO"], "PWTAIL1": eff["E(f)"], "DNORTH": dnorth,
                       "BNAUT": bnaut, "INRHOG": inrhog},
            "params_bits": scal_bits, "qty": fx["qty"], "qty_id": [QTY[q][0] for q in fx["qty"]],
            "expected": exp_files, "states": states, "proof": proof}
    json.dump(meta, open(os.path.join(outdir, "meta.json"), "w"), indent=1)
    # the same facts as plain lines for the C++ harness (floats as their IEEE single bits)
    f32b = lambda x: "0x%08x" % struct.unpack("<I", struct.pack("<f", x))[0]
    with open(os.path.join(outdir, "meta.txt"), "w") as t:
        t.write(f"tag {tag}\ndims {mxc} {myc} {mcgrd} {mdc} {msc}\n")
        for k in ("DDIR", "FRINTF", "PI", "GRAV", "DEPMIN"):
            t.write(f"fparam {k} 0x{scal_bits[k]:08x}\n")
        for k in ("RHO", "PWTAIL1", "DNORTH"):
            t.write(f"fparam {k} {f32b(meta['params'][k])}\n")
        for k in ("BNAUT", "INRHOG"):
            t.write(f"iparam {k} {meta['params'][k]}\n")
        for q in fx["qty"]:
            t.write(f"qty {q} {QTY[q][0]} {exp_files[q]}\n")
        for st in states:
            t.write(f"state {st['iter']} {st['ac2']} {st['cols']}\n")
    for rd in (rd_s, rd_i):
        shutil.rmtree(rd)
    print(f"[mkfixture] {tag}: OK iterations={niter} states={len(states)} serial={wall_s:.1f}s inst={wall_i:.1f}s")


if __name__ == "__main__":
    main()
