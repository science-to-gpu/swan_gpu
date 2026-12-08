#!/usr/bin/env python3
"""V4-PROD Layer-3 inverse-sensitivity scene (lane m1b-v4-prod; CPU only, no GPU command).

  v4_scene.py run     --variant serial|ref64|fma|... --work W [--keys k1,k2]   stage + run the perturbation set of one variant
  v4_scene.py measure --work W --out scene.json --cand V                      observables, maxiter flags, cold re-score

Surrogate scene (FIX-WD-5 / held-out TNF-MART-5 are [U] until canAIry_waves delivers hashed inputs): m1b_roi_surfspot_a
(beach, crescentic bar + rip channel).  Pinned deck transform for every variant: BLOCK commands removed (ref64 cannot write
MAT; output requests do not change the solve, proven byte-identical on the anchors), `STAT 15` -> `STAT 30`.
Perturbations of the bottom grid (depth, positive down) at two deterministic sites on the middle grid row -- `bar`: the
seaward bar face (first node, offshore to onshore, with 0.5 m < depth < 1.5 m); `edge`: the node of the largest depth gradient
at least 4 nodes from `bar` -- by +-h and +-h/2 (h = 0.25 m) with a cos^2 taper of radius 3 nodes.  Observation target for
the loss: the serial solve of the bathymetry with the bar crest raised by 0.4 m (held out from the candidate set).
Observables from the hotfile (ROI = active points whose base serial depth lies in [0.3, 5] m): loss = mean (Hs - Hs_obs)^2,
hs = mean Hs, dir = circular mean direction; qb, ubot = mean over the TABLE 'P' points (formatted output).
"""
import argparse
import math
import os
import re
import shutil
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v4lib as L  # noqa: E402

CASE = "m1b_roi_surfspot_a"
BOT = "m1b_roi_surfspot_a.bot"
H, H2, RAD, OBS_RAISE, K = 0.25, 0.125, 3, 0.4, 3
DEPMIN = 0.05                     # SWAN 41.51 default (the deck has no SET DEPMIN; checked in run())
OBSERVABLES = ("loss", "hs", "dir", "qb", "ubot")


def read_bot():
    txt = open(os.path.join(L.ROOT, "tests", "cases", CASE, BOT)).read().split("\n")
    rows = [list(map(float, ln.split())) for ln in txt if ln.strip()]
    return np.array(rows)


def read_bot_file(path):
    return np.array([list(map(float, ln.split())) for ln in open(path).read().split("\n") if ln.strip()])


def dry_ids(b):
    """Exact grid-keyed dry mask of a bathymetry (INPGRID BOTTOM == CGRID nodes, READINP idla 3: file row j = iy j+1,
    column i = ix i+1; no SET LEVEL: DEP2 = bottom depth; SWAN wet predicate DEP2 > DEPMIN): sorted [ix, iy] (1-based)."""
    jj, ii = np.nonzero(~(b > DEPMIN))
    return sorted([int(i) + 1, int(j) + 1] for j, i in zip(jj, ii))


def write_bot(a, path):
    with open(path, "w") as f:
        for r in a:
            f.write(" ".join(f"{v:.3f}" for v in r) + "\n")


def sites(a):
    j = a.shape[0] // 2
    row = a[j]
    n = row.size
    bar = next(i for i in range(n) if 0.5 < row[i] < 1.5)            # seaward bar face (first node shallower than 1.5 m)
    g = np.abs(np.gradient(row))
    e = [i for i in range(1, n - 1) if abs(i - bar) >= 4 and row[i] > 0.5]
    edge = max(e, key=lambda i: (g[i], -i))
    return {"bar": [j, bar], "edge": [j, edge]}


def perturbed(a, site, delta):
    j0, i0 = site
    b = a.copy()
    for j in range(a.shape[0]):
        for i in range(a.shape[1]):
            r = math.hypot(j - j0, i - i0)
            if r <= RAD:
                b[j, i] += delta * math.cos(0.5 * math.pi * r / RAD) ** 2
    return b


def keys():
    ks = ["base", "obs"]
    for s in ("bar", "edge"):
        for h in (H, H2):
            ks += [f"{s}+{h}", f"{s}-{h}"]
    return ks


def bathy(key, a, st):
    if key == "base":
        return a
    if key == "obs":
        return perturbed(a, st["bar"], -OBS_RAISE)                  # bar crest raised = depth reduced
    s, rest = key.split("+") if "+" in key else key.split("-")
    sign = 1.0 if "+" in key else -1.0
    return perturbed(a, st[s], sign * float(rest))


def run(variant, work, ks=None, cpus=None):
    a = read_bot()
    st = sites(a)
    exe = os.path.join(L.ROOT, "oracle", "build", variant, "swan.exe")
    env = None
    if variant == "gpu":                                                # lane m1b-v4-prod-gpu: hosted GPU prod candidate
        exe = os.path.realpath(os.environ.get("V4_EXE", ""))            # (the caller wraps this command in scripts/gpu_run.sh)
        env = dict(os.environ, SWG_BACKEND="cuda", SWG_FALLBACK="none", SWG_ADMIT="implemented")
    if not os.path.exists(exe):
        print(f"[v4-scene] no {exe}", file=sys.stderr)
        return 2
    rc_all = 0
    for k in (ks or keys()):
        d = os.path.join(work, variant, k)
        if os.path.exists(d):
            shutil.rmtree(d)
        subprocess.run([sys.executable, os.path.join(L.ROOT, "oracle", "tools", "caseman.py"), "stage", CASE, d], check=True,
                       stdout=subprocess.DEVNULL)
        bk = bathy(k, a, st)
        write_bot(bk, os.path.join(d, BOT))
        bw = read_bot_file(os.path.join(d, BOT))                       # the values SWAN reads (3 decimals)
        deck = open(os.path.join(d, "INPUT")).read()
        if re.search(r"^\s*SET\b.*DEPMIN", deck, re.M | re.I) or re.search(r"^\s*SET\s+LEV", deck, re.M | re.I):
            print("[v4-scene] deck sets DEPMIN / LEVEL: the grid-keyed dry mask rule is not registered for it", file=sys.stderr)
            return 2
        deck = "\n".join(ln for ln in deck.split("\n") if not ln.strip().upper().startswith("BLOCK"))
        deck, n = re.subn(r"(NUM\s+STOPC.*\sSTAT\s+)15\b", r"\g<1>30", deck)
        if n != 1:
            print("[v4-scene] STAT transform did not apply", file=sys.stderr)
            return 2
        open(os.path.join(d, "INPUT"), "w").write(deck)
        cmd = ["timeout", "600", "nice", "-n", "19", "taskset", "-c", cpus or os.environ.get("SWG_CPUS", "0"), exe]
        with open(os.path.join(d, "console.log"), "w") as f:
            rc = subprocess.run(cmd, cwd=d, stdout=f, stderr=subprocess.STDOUT, env=env).returncode
        ok = rc == 0 and os.path.exists(os.path.join(d, "norm_end"))
        if variant == "gpu":                                            # per-run prod / cuda / finite attestation (fail closed)
            import v4_gpu as G
            aok, aev = G.attest_run(d)
            ok = ok and aok
            if not aok:
                print(f"[v4-scene] gpu {k}: attestation FAILED {aev}", file=sys.stderr)
        rj = {"variant": variant, "key": k, "exit_code": rc, "norm_end": ok, "exe_sha256": L.sha256(exe),
              "bot_sha256": L.sha256(os.path.join(d, BOT)), "deck_sha256": L.sha256(os.path.join(d, "INPUT")),
              "dry_ids": dry_ids(bw), "depmin": DEPMIN}
        if variant == "gpu":                                            # r1 (Neon Pass-1 A2): the DSO the exe resolves (scorer binds it)
            rj["hosted"] = {"ldd_swg": G.ldd_swg(exe)}
        L.dump(rj, os.path.join(d, "run.json"))
        for f in os.listdir(d):                                         # keep only what measure needs
            if f not in ("swg_final.hot", "PRINT", "console.log", "run.json", "m1b_roi_surfspot_a.tab", "INPUT", "norm_end", BOT, "swg_run.jsonl"):
                os.remove(os.path.join(d, f))
        rc_all = rc_all or (0 if ok else 1)
        print(f"[v4-scene] {variant} {k} rc={rc}")
    return rc_all


def table_means(path):
    lines = [ln for ln in open(path) if ln.strip() and not ln.startswith("%")]
    hdr = [ln for ln in open(path) if ln.startswith("%") and "Hsig" in ln]
    names = hdr[0].lstrip("%").split() if hdr else []
    vals = np.array([[float(x) for x in ln.split()] for ln in lines])
    out = {}
    for nm, key in (("Qb", "qb"), ("Ubot", "ubot")):
        if nm in names:
            col = vals[:, names.index(nm)]
            col = col[col > -9]                                         # SWAN exception values (-9 / -999) excluded
            out[key] = float(col.mean()) if col.size else 0.0
    return out


def gid(ix, iy):
    return f"{int(ix)},{int(iy)}"


def observe(d, roi_ids, hs_obs):
    """Observables of one run on the grid-keyed ROI (roi_ids: [ix, iy] list; hs_obs: {gid: Hs} of the observation run)."""
    h = L.hot(os.path.join(d, "swg_final.hot"))
    o = L.integrate(h)
    acc, it = L.accuracy_log(d)
    rj = L.load_strict(os.path.join(d, "run.json"))
    pos = {gid(x, y): i for i, (x, y) in enumerate(zip(h["ix"], h["iy"]))}
    keys_ = [gid(x, y) for x, y in roi_ids]
    miss = [k for k in keys_ if k not in pos]
    if miss:
        raise ValueError(f"{d}: ROI grid points not in the hotfile point set: {miss[:5]}")
    roi = np.array([pos[k] for k in keys_], int)
    met = bool(acc) and acc[-1][0] >= acc[-1][1]
    maxiter = it >= 30 and not met
    converged = bool(rj.get("exit_code") == 0 and rj.get("norm_end") is True and it > 0 and (met or it < 30))
    hs = o["hs"][roi]
    w = o["m0"][roi]
    cx, cy = (w * np.cos(np.radians(o["dir"][roi]))).sum(), (w * np.sin(np.radians(o["dir"][roi]))).sum()
    ho = np.array([hs_obs[k] for k in keys_]) if hs_obs is not None else None
    obs = {"loss": float(((hs - ho) ** 2).mean()) if ho is not None else 0.0, "hs": float(hs.mean()),
           "dir": float(math.degrees(math.atan2(cy, cx)) % 360.0)}
    obs.update(table_means(os.path.join(d, "m1b_roi_surfspot_a.tab")))
    zero = sorted([int(h["ix"][i]), int(h["iy"][i])] for i in np.flatnonzero(o["m0"] == 0))
    dry = rj.get("dry_ids")
    return {"obs": {k: L.finite(v) for k, v in obs.items()}, "iterations": it, "maxiter": bool(maxiter), "converged": converged,
            "wet": int((o["m0"] > 0).sum()), "dry_ids": dry, "zero_energy_ids": zero,
            "dry_implies_zero_energy": dry is not None and set(map(tuple, dry)) <= set(map(tuple, zero)) | {
                (x, y) for x, y in map(tuple, dry) if gid(x, y) not in pos},
            "hot_sha256": L.sha256(os.path.join(d, "swg_final.hot"))}


def measure(work, out, cand, depth_dir):
    a = read_bot()
    st = sites(a)
    base = os.path.join(work, "serial", "base")
    h = L.hot(os.path.join(base, "swg_final.hot"))
    mats = [f for f in os.listdir(depth_dir) if f.endswith(".mat")]
    dep = L.depth_at(h, L.mat_fields(os.path.join(depth_dir, mats[0])))
    # the grid keying of the bathymetry is proven against SWAN's own Depth output of the pristine base run
    bw = read_bot_file(os.path.join(base, BOT))
    dk = bw[h["iy"] - 1, h["ix"] - 1]
    okd = np.isfinite(dep)
    if not okd.any() or float(np.abs(dk[okd] - dep[okd]).max()) > 5e-4:
        raise ValueError("bathymetry grid keying does not reproduce the serial MAT Depth")
    sel = np.flatnonzero(okd & (dep >= 0.3) & (dep <= 5.0))
    roi_ids = [[int(h["ix"][i]), int(h["iy"][i])] for i in sel]
    ho = L.hot(os.path.join(work, "serial", "obs", "swg_final.hot"))
    po = L.integrate(ho)["hs"]
    hs_obs = {gid(x, y): float(po[i]) for i, (x, y) in enumerate(zip(ho["ix"], ho["iy"]))}
    frozen = [k for k in keys() if k != "obs"]
    doc = {"scene": "surrogate:" + CASE, "status": "surrogate (FIX-WD-5 / TNF-MART-5 [U])", "sites": ["bar", "edge"], "site_nodes": st,
           "h": H, "h2": H2, "finalist_k": K, "observables": list(OBSERVABLES), "frozen_keys": frozen, "n_roi": len(roi_ids),
           "roi_ids": roi_ids, "depmin": DEPMIN, "mask_rule": "grid-keyed dry mask = bathymetry nodes with DEP2 <= DEPMIN (input-derived, "
           "never from energy); zero-energy ids reported separately", "variants": {}}
    for v in sorted(os.listdir(work)):
        vd = os.path.join(work, v)
        if not os.path.isdir(vd) or v == "cold":
            continue
        runs = {}
        for k in frozen:
            d = os.path.join(vd, k)
            if os.path.exists(os.path.join(d, "run.json")) and os.path.exists(os.path.join(d, "swg_final.hot")):
                runs[k] = observe(d, roi_ids, hs_obs)
        doc["variants"][v] = {"runs": runs, "n_runs": len(runs)}
    for v, vv in doc["variants"].items():
        b = vv["runs"].get("base")
        for k, r in vv["runs"].items():
            r["wet_changed_vs_base"] = bool(b is None or r["dry_ids"] is None or b["dry_ids"] is None
                                            or r["dry_ids"] != b["dry_ids"])
    cold, req = {}, {}
    cdir = os.path.join(work, "cold")
    for v in (sorted(os.listdir(cdir)) if os.path.isdir(cdir) else []):
        if v in doc["variants"]:
            req[v] = select(doc, v)
        cold[v] = {}
        for k in sorted(os.listdir(os.path.join(cdir, v))):
            d = os.path.join(cdir, v, k)
            if os.path.exists(os.path.join(d, "run.json")) and os.path.exists(os.path.join(d, "swg_final.hot")):
                r = observe(d, roi_ids, hs_obs)
                cold[v][k] = {"loss": r["obs"]["loss"], "converged": r["converged"], "maxiter": r["maxiter"], "hot_sha256": r["hot_sha256"]}
    doc["cold_rescore"] = cold
    doc["cold_required"] = req
    L.dump(doc, out)
    print(f"[v4-scene] measured {sum(v['n_runs'] for v in doc['variants'].values())} runs, ROI {len(roi_ids)}, cold "
          f"{ {v: len(c) for v, c in cold.items()} }")
    return 0


def select(scene, cand):
    """The candidate's finalists (top K by loss among admitted runs) plus the nearest excluded rival: the strict cold
    re-score set."""
    r = scene["variants"][cand]["runs"]
    ks = sorted((k for k in r if r[k].get("converged") is True and not r[k]["maxiter"]), key=lambda k: (r[k]["obs"]["loss"], k))
    return ks[:K + 1]


def main(argv=None):
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("run")
    r.add_argument("--variant", required=True)
    r.add_argument("--work", required=True)
    r.add_argument("--keys")
    r.add_argument("--cold", action="store_true", help="run into W/cold/<variant> (strict cold re-score)")
    m = sp.add_parser("measure")
    m.add_argument("--work", required=True)
    m.add_argument("--out", required=True)
    m.add_argument("--cand", required=True)
    m.add_argument("--depth-run", required=True, help="serial run dir of the base case (MAT with Depth)")
    se = sp.add_parser("select")
    se.add_argument("--scene", required=True)
    se.add_argument("--cand", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "select":
        print(",".join(select(L.load_strict(a.scene), a.cand)))
        return 0
    if a.cmd == "run":
        w = os.path.join(a.work, "cold") if a.cold else a.work
        return run(a.variant, w, a.keys.split(",") if a.keys else None)
    return measure(a.work, a.out, a.cand, a.depth_run)


if __name__ == "__main__":
    sys.exit(main())
