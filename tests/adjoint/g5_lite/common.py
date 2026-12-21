"""Shared primitives for ADR-0009 §5.2 prospective blind G5-lite recovery."""
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools/swgio"))
sys.path.insert(0, str(ROOT / "tests/batch"))

from gate_m2 import SENTINEL, load_mat5
from hotfile import read_hotfile
from tests.lib import swg_evidence as E

LANE = "diff-g5-lite"
DATA = Path(os.environ.get("SWG_DATA", str(Path.home() / "src/swan_gpu_data"))) / LANE
BUILD = DATA / "build/strict"
EVAL_BIN = BUILD / "g5_eval"
HOST_BIN = BUILD / "host/swangpu"
ORACLE_BIN = Path(os.environ.get("SWG_ROOT_MAIN", str(Path.home() / "src/swan_gpu"))) / "oracle/build/serial/swan.exe"
ORACLE_PIN = "bbd80445984023a905c26d6f2c684ad087bd3afe2ff33cab4f0aeef397c7302f"

DECKS = ("m1b_surf", "m1b_roi_surfspot_a")
FIT_STATE_NAMES = ("fit_0", "fit_1", "fit_2")
ALL_STATE_NAMES = ("fit_0", "fit_1", "fit_2", "held_out")
START_NAMES = ("start_0", "start_1", "start_2")
DECK_MODES = {
    "m1b_surf": "discrete",
    "m1b_roi_surfspot_a": "dia_implicit",
}
DECK_K = {
    "m1b_surf": 15,
    "m1b_roi_surfspot_a": 15,
}
MIN_WET_FLOOR_M = 0.40
Z_BOX_LIMIT = 1.50
TIKHONOV_LAMBDA = 1.0e-5

ALLOWED_BLIND_TOP_KEYS = frozenset({
    "schema",
    "oracle_sha256",
    "sealed_targets_sha256",
    "blind_projection_sha256",
    "tikhonov_lambda",
    "z_box_limit",
    "min_wet_floor_m",
    "decks",
})
ALLOWED_BLIND_DECK_KEYS = frozenset({
    "mode",
    "k_forced_opt",
    "fit_states",
    "fit_capsules",
    "meta_path",
    "basis_spec",
    "target_roi_pts",
    "obs_roi_pts",
    "starts",
    "fit_hs_obs",
})

# S0/R2 legacy and fresh centers (from tests/adjoint/tangent/lock_r2.py) — strictly disjoint from G5 targets.
S0_R2_CENTERS = {
    "m1b_surf": {
        (30, 5), (36, 15), (10, 15),
        (29, 8), (31, 22), (34, 15), (43, 9), (47, 21), (50, 14),
        (30, 7), (30, 23), (44, 13), (48, 8), (49, 22), (51, 16),
    },
    "m1b_roi_surfspot_a": {
        (36, 20), (43, 17), (10, 20),
        (35, 10), (36, 19), (35, 30), (40, 14), (43, 27), (45, 20),
        (36, 8), (36, 21), (35, 31), (44, 12), (45, 28), (46, 19),
    },
}

# 3 distinct training wave states + 1 unseen held-out test state per deck.
WAVE_STATES = {
    "m1b_surf": {
        "fit_0": {"hs": 2.0, "tp": 11.0, "dir": 20.0, "dspr": 18.0},
        "fit_1": {"hs": 2.4, "tp": 13.0, "dir": 0.0, "dspr": 16.0},
        "fit_2": {"hs": 1.8, "tp": 9.5, "dir": -20.0, "dspr": 20.0},
        "held_out": {"hs": 2.2, "tp": 12.0, "dir": -12.0, "dspr": 15.0},
    },
    "m1b_roi_surfspot_a": {
        "fit_0": {"hs": 1.9, "tp": 12.0, "dir": 22.0, "dspr": 16.0},
        "fit_1": {"hs": 2.3, "tp": 14.0, "dir": 0.0, "dspr": 15.0},
        "fit_2": {"hs": 1.6, "tp": 10.0, "dir": -18.0, "dspr": 18.0},
        "held_out": {"hs": 2.1, "tp": 13.0, "dir": 10.0, "dspr": 14.0},
    },
}

# Regular target-agnostic 4x4=16 2D Gaussian RBF grids over the wet surf-zone ROI.
BASIS_SPECS = {
    "m1b_surf": {
        "target_roi_x": [34, 48],
        "target_roi_y": [5, 25],
        "obs_roi_min_x": 20,
        "obs_roi_min_dep": 0.35,
        "taper_x": [34.5, 47.5, 2.5],
        "taper_y": [5.5, 24.5, 3.5],
        "min_base_dep": 1.5,
        "cxs": [35.75, 39.25, 42.75, 46.25],
        "cys": [7.5, 12.5, 17.5, 22.5],
        "sx": 2.8,
        "sy": 3.8,
    },
    "m1b_roi_surfspot_a": {
        "target_roi_x": [19, 33],
        "target_roi_y": [7, 33],
        "obs_roi_min_x": 14,
        "obs_roi_min_dep": 0.35,
        "taper_x": [19.5, 32.5, 2.5],
        "taper_y": [7.5, 32.5, 4.0],
        "min_base_dep": 1.5,
        "cxs": [20.75, 24.25, 27.75, 31.25],
        "cys": [10.25, 16.75, 23.25, 29.75],
        "sx": 2.8,
        "sy": 4.8,
    },
}


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def verify_oracle_pin():
    digest = E.sha256_file(ORACLE_BIN)
    require(digest == ORACLE_PIN, f"oracle binary mismatch: {digest} != {ORACLE_PIN}")
    return digest


def git_head_clean():
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    dirty = subprocess.check_output(
        ["git", "status", "--porcelain"], cwd=ROOT, text=True
    ).strip()
    return sha, bool(dirty)


def read_sha256_lock(path):
    """Read a single-line '<hex64>  <name>' lock file fail-closed."""
    p = Path(path)
    require(p.is_file(), f"missing sha256 lock file: {p}")
    lines = [ln.strip() for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    require(len(lines) == 1, f"expected 1 line in lock file {p}, got {len(lines)}")
    tok = lines[0].split()[0]
    require(E.is_hex64(tok), f"invalid hex64 digest in {p}: {tok!r}")
    return tok


def write_sha256_lock(path, digest, label):
    require(E.is_hex64(digest), f"invalid hex64 digest: {digest!r}")
    Path(path).write_text(f"{digest}  {label}\n", encoding="utf-8")


def blind_projection_from_sealed(sealed_obj):
    """Build canonical blind-input projection directly from sealed_targets.json (verifying disk digests)."""
    E.require_dict(sealed_obj, exact=False, what="sealed_targets")
    decks_in = E.require_dict(sealed_obj.get("decks"), exact=False, what="sealed_targets.decks")
    require(set(decks_in.keys()) == set(DECKS), f"unexpected sealed decks: {sorted(decks_in.keys())}")
    decks_out = {}
    for dname in DECKS:
        dk = E.require_dict(decks_in[dname], exact=False, what=f"sealed_targets.decks.{dname}")
        meta_path = Path(dk["meta_path"])
        require(meta_path.is_file(), f"missing meta_path on disk: {meta_path}")
        meta_sha = E.sha256_file(meta_path)
        require(meta_sha == dk["meta_sha256"], f"meta_sha256 drift on disk for {dname}")

        att = E.require_dict(dk.get("baseline_attestation"), exact=False, what=f"{dname}.baseline_attestation")
        waves = E.require_dict(dk.get("wave_states"), exact=False, what=f"{dname}.wave_states")
        obs = E.require_dict(dk.get("target_observations"), exact=False, what=f"{dname}.target_observations")
        starts_in = E.require_dict(dk.get("starts"), exact=False, what=f"{dname}.starts")
        require(set(starts_in.keys()) == set(START_NAMES), f"{dname} unexpected starts")

        fit_caps_sha = {}
        fit_states = {}
        fit_hs_obs = {}
        for sname in FIT_STATE_NAMES:
            cap_path = Path(att[sname]["capsule_path"])
            require(cap_path.is_file(), f"missing capsule on disk: {cap_path}")
            c_sha = E.sha256_file(cap_path)
            require(c_sha == att[sname]["capsule_sha256"], f"capsule_sha256 drift for {dname}/{sname}")
            fit_caps_sha[sname] = c_sha
            fit_states[sname] = waves[sname]
            fit_hs_obs[sname] = obs[sname]["hs_obs_roi"]

        starts_out = {
            st: {"label": starts_in[st]["label"], "z": starts_in[st]["z"]}
            for st in START_NAMES
        }
        decks_out[dname] = {
            "mode": dk["mode"],
            "k_forced_opt": dk["k_forced_opt"],
            "basis_spec": dk["basis_spec"],
            "target_roi_pts": dk["target_roi_pts"],
            "obs_roi_pts": dk["obs_roi_pts"],
            "meta_sha256": meta_sha,
            "fit_states": fit_states,
            "fit_capsules_sha256": fit_caps_sha,
            "starts": starts_out,
            "fit_hs_obs": fit_hs_obs,
        }
    return {
        "schema": "swg.g5_lite.blind_projection.v1",
        "oracle_sha256": sealed_obj["oracle_sha256"],
        "tikhonov_lambda": sealed_obj["tikhonov_lambda"],
        "z_box_limit": sealed_obj["z_box_limit"],
        "min_wet_floor_m": sealed_obj["min_wet_floor_m"],
        "decks": decks_out,
    }


def blind_projection_from_blind(blind_obj):
    """Build canonical blind-input projection from blind_inputs.json with strict anti-leakage checks."""
    E.require_dict(blind_obj, exact=False, what="blind_inputs")
    extra_top = set(blind_obj.keys()) - ALLOWED_BLIND_TOP_KEYS
    require(not extra_top, f"disallowed top-level keys in blind_inputs: {sorted(extra_top)}")
    decks_in = E.require_dict(blind_obj.get("decks"), exact=False, what="blind_inputs.decks")
    require(set(decks_in.keys()) == set(DECKS), f"unexpected blind decks: {sorted(decks_in.keys())}")
    decks_out = {}
    for dname in DECKS:
        dk = E.require_dict(decks_in[dname], exact=False, what=f"blind_inputs.decks.{dname}")
        extra_dk = set(dk.keys()) - ALLOWED_BLIND_DECK_KEYS
        require(not extra_dk, f"disallowed deck keys in blind_inputs.{dname}: {sorted(extra_dk)}")
        require(ALLOWED_BLIND_DECK_KEYS.issubset(dk.keys()), f"missing keys in blind_inputs.{dname}")

        meta_path = Path(dk["meta_path"])
        require(meta_path.is_file(), f"missing meta_path on disk: {meta_path}")
        meta_sha = E.sha256_file(meta_path)

        fit_states = E.require_dict(dk["fit_states"], exact=False, what=f"{dname}.fit_states")
        fit_caps = E.require_dict(dk["fit_capsules"], exact=False, what=f"{dname}.fit_capsules")
        fit_obs = E.require_dict(dk["fit_hs_obs"], exact=False, what=f"{dname}.fit_hs_obs")
        starts_in = E.require_dict(dk["starts"], exact=False, what=f"{dname}.starts")
        require(set(fit_states.keys()) == set(FIT_STATE_NAMES), f"{dname} invalid fit_states keys")
        require(set(fit_caps.keys()) == set(FIT_STATE_NAMES), f"{dname} invalid fit_capsules keys")
        require(set(fit_obs.keys()) == set(FIT_STATE_NAMES), f"{dname} invalid fit_hs_obs keys")
        require(set(starts_in.keys()) == set(START_NAMES), f"{dname} invalid starts keys")

        fit_caps_sha = {}
        for sname in FIT_STATE_NAMES:
            cap_path = Path(fit_caps[sname])
            require(cap_path.is_file(), f"missing capsule on disk: {cap_path}")
            fit_caps_sha[sname] = E.sha256_file(cap_path)

        starts_out = {}
        for st in START_NAMES:
            s_obj = E.require_dict(starts_in[st], exact=False, what=f"{dname}.starts.{st}")
            require(set(s_obj.keys()) == {"label", "z"}, f"unexpected start keys in {dname}.{st}")
            starts_out[st] = {"label": s_obj["label"], "z": s_obj["z"]}

        decks_out[dname] = {
            "mode": dk["mode"],
            "k_forced_opt": dk["k_forced_opt"],
            "basis_spec": dk["basis_spec"],
            "target_roi_pts": dk["target_roi_pts"],
            "obs_roi_pts": dk["obs_roi_pts"],
            "meta_sha256": meta_sha,
            "fit_states": {s: fit_states[s] for s in FIT_STATE_NAMES},
            "fit_capsules_sha256": fit_caps_sha,
            "starts": starts_out,
            "fit_hs_obs": {s: fit_obs[s] for s in FIT_STATE_NAMES},
        }
    return {
        "schema": "swg.g5_lite.blind_projection.v1",
        "oracle_sha256": blind_obj["oracle_sha256"],
        "tikhonov_lambda": blind_obj["tikhonov_lambda"],
        "z_box_limit": blind_obj["z_box_limit"],
        "min_wet_floor_m": blind_obj["min_wet_floor_m"],
        "decks": decks_out,
    }


def compute_blind_projection_sha256(projection_obj):
    return E.sha256_bytes(E.canonical_json_bytes(projection_obj))


def project_z_feasible(z_cand, z_ref, dep_base, phi, mod_mask, z_lim=Z_BOX_LIMIT, wet_floor=MIN_WET_FLOOR_M):
    """Box-project z and radially pull back to z_ref if wet floor would be violated."""
    zp = np.clip(np.asarray(z_cand, dtype=np.float64), -float(z_lim), float(z_lim))
    z_ref_arr = np.asarray(z_ref, dtype=np.float64)
    dep = dep_base + phi @ zp
    min_d = float(dep[mod_mask].min())
    if min_d >= float(wet_floor):
        return zp
    dep_ref = dep_base + phi @ z_ref_arr
    delta = dep[mod_mask] - dep_ref[mod_mask]
    viol = dep[mod_mask] < float(wet_floor)
    t_max = 1.0
    for d0, dd in zip(dep_ref[mod_mask][viol], delta[viol]):
        if dd < -1.0e-12:
            t = max(0.0, (float(wet_floor) - float(d0)) / float(dd))
            t_max = min(t_max, 0.99 * t)
    zp = z_ref_arr + t_max * (zp - z_ref_arr)
    zp = np.clip(zp, -float(z_lim), float(z_lim))
    require(float((dep_base + phi @ zp)[mod_mask].min()) >= float(wet_floor) - 1.0e-6, "infeasible projection")
    return zp


def compute_lbfgs_dir_geom(g, s_hist, y_hist, phi):
    """Pure-NumPy two-loop L-BFGS direction (Nocedal & Wright Alg. 7.4), single-source for opt & verifier."""
    def max_depth_step(dz):
        return float(np.max(np.abs(phi @ dz)))

    if not s_hist:
        max_dg = max_depth_step(g)
        scale = 0.40 / max(1.0e-12, max_dg)
        return -scale * g

    q = g.copy()
    m = len(s_hist)
    rhos = []
    alphas = []
    for k in range(m - 1, -1, -1):
        s_k, y_k = s_hist[k], y_hist[k]
        rho = 1.0 / float(np.dot(y_k, s_k))
        a = rho * float(np.dot(s_k, q))
        rhos.append(rho)
        alphas.append(a)
        q = q - a * y_k
    rhos.reverse()
    alphas.reverse()

    s_last, y_last = s_hist[-1], y_hist[-1]
    yy = float(np.dot(y_last, y_last))
    gamma = float(np.dot(s_last, y_last)) / yy if yy > 1.0e-30 else 1.0
    r = gamma * q
    for k in range(m):
        b = rhos[k] * float(np.dot(y_hist[k], r))
        r = r + s_hist[k] * (alphas[k] - b)
    p = -r

    gnorm = float(np.linalg.norm(g))
    pnorm = float(np.linalg.norm(p))
    if pnorm <= 1.0e-30 or float(np.dot(p, g)) >= -1.0e-10 * gnorm * pnorm:
        s_hist.clear()
        y_hist.clear()
        max_dg = max_depth_step(g)
        scale = 0.30 / max(1.0e-12, max_dg)
        p = -scale * g

    max_dp = max_depth_step(p)
    if max_dp > 1.0:
        p = p * (1.0 / max_dp)
    return p


def smooth_window_1d(u, lo, hi, margin):
    w = np.ones_like(u, dtype=np.float64)
    left = u < lo
    t_l = np.clip((u[left] - (lo - margin)) / margin, 0.0, 1.0)
    w[left] = 0.5 * (1.0 - np.cos(np.pi * t_l))
    right = u > hi
    t_r = np.clip(((hi + margin) - u[right]) / margin, 0.0, 1.0)
    w[right] = 0.5 * (1.0 - np.cos(np.pi * t_r))
    w[(u <= lo - margin) | (u >= hi + margin)] = 0.0
    return w


def build_grid_basis(meta, spec):
    """Build target-agnostic 4x4=16 smooth 2D RBF basis mapped to compressed MCGRD slots."""
    mxc = int(meta["mxc"])
    myc = int(meta["myc"])
    mcgrd = int(meta["mcgrd"])
    kgrpnt = np.array(meta["kgrpnt"], dtype=np.int32).reshape(myc, mxc)
    dep2 = np.array(meta["dep2"], dtype=np.float64)

    dep_2d = np.full((myc, mxc), -999.0, dtype=np.float64)
    for iy in range(myc):
        for ix in range(mxc):
            p = int(kgrpnt[iy, ix]) - 1
            if p > 0:
                dep_2d[iy, ix] = dep2[p]

    yy, xx = np.mgrid[0:myc, 0:mxc].astype(np.float64)
    wx = smooth_window_1d(xx, spec["taper_x"][0], spec["taper_x"][1], spec["taper_x"][2])
    wy = smooth_window_1d(yy, spec["taper_y"][0], spec["taper_y"][1], spec["taper_y"][2])
    win_2d = wx * wy * (dep_2d >= float(spec["min_base_dep"]))

    modes_2d = []
    centers = []
    for cx in spec["cxs"]:
        for cy in spec["cys"]:
            g = np.exp(-0.5 * (((xx - cx) / spec["sx"]) ** 2 + ((yy - cy) / spec["sy"]) ** 2)) * win_2d
            modes_2d.append(g)
            centers.append([float(cx), float(cy)])
    phi_2d = np.stack(modes_2d, axis=-1)  # (myc, mxc, d)
    d = phi_2d.shape[-1]

    # Map basis to compressed MCGRD vectors: phi_mcgrd[mcgrd, d]
    phi_mcgrd = np.zeros((mcgrd, d), dtype=np.float64)
    win_mcgrd = np.zeros(mcgrd, dtype=np.float64)
    for iy in range(myc):
        for ix in range(mxc):
            p = int(kgrpnt[iy, ix]) - 1
            if p > 0:
                phi_mcgrd[p, :] = phi_2d[iy, ix, :]
                win_mcgrd[p] = win_2d[iy, ix]

    # Target ROI (2D mask & compressed indices) for depth RMSE and crest metrics
    tx0, tx1 = spec["target_roi_x"]
    ty0, ty1 = spec["target_roi_y"]
    target_mask_2d = (
        (xx >= tx0) & (xx <= tx1) & (yy >= ty0) & (yy <= ty1) & (dep_2d >= float(spec["min_base_dep"]))
    )
    target_pts = []
    for iy in range(myc):
        for ix in range(mxc):
            if target_mask_2d[iy, ix]:
                p = int(kgrpnt[iy, ix]) - 1
                require(p > 0, "dry cell inside target ROI")
                target_pts.append(p)
    target_pts = np.array(target_pts, dtype=np.int32)

    # Observation ROI (wet surf-zone wave height observation points)
    obs_pts = []
    for iy in range(myc):
        for ix in range(mxc):
            if ix < int(spec["obs_roi_min_x"]):
                continue
            p = int(kgrpnt[iy, ix]) - 1
            if p > 0 and dep2[p] > float(spec["obs_roi_min_dep"]):
                obs_pts.append(p)
    obs_pts = np.array(obs_pts, dtype=np.int32)
    require(len(obs_pts) > 100 and len(target_pts) > 100, "ROI too small")

    return {
        "mxc": mxc,
        "myc": myc,
        "mcgrd": mcgrd,
        "kgrpnt": kgrpnt,
        "dep2": dep2,
        "dep_2d": dep_2d,
        "win_2d": win_2d,
        "win_mcgrd": win_mcgrd,
        "phi_2d": phi_2d,
        "phi_mcgrd": phi_mcgrd,
        "centers": centers,
        "target_mask_2d": target_mask_2d,
        "target_pts": target_pts,
        "obs_pts": obs_pts,
        "d": d,
    }


def make_deck_text(deck_name, wave_state, natural_stop=True):
    case = ROOT / "tests/cases" / deck_name
    swn = (case / "INPUT.swn").read_text()
    hs = float(wave_state["hs"])
    tp = float(wave_state["tp"])
    dr = float(wave_state["dir"])
    dspr = float(wave_state["dspr"])
    swn_new, nsub = re.subn(
        r"BOUNDSPEC SIDE W CCW CONSTANT PAR [^\n]+",
        f"BOUNDSPEC SIDE W CCW CONSTANT PAR {hs:.2f} {tp:.2f} {dr:.1f} {dspr:.1f}",
        swn,
    )
    require(nsub == 1, f"failed to substitute BOUNDSPEC in {deck_name}")
    if not natural_stop:
        swn_new, n2 = re.subn(r"99\.5 STAT 15", "101. STAT 15", swn_new)
        require(n2 == 1, f"failed to substitute STOPC in {deck_name}")
    return swn_new


def write_bot_file(path, dep_2d):
    """Write IDLA=3 bottom file with exact FP32 round-trip precision (%.9g)."""
    with open(path, "w", encoding="utf-8") as fh:
        for row in dep_2d:
            fh.write(" ".join(f"{float(np.float32(v)):.9g}" for v in row) + "\n")


def dep_mcgrd_to_bot2d(base_bot_2d, dep_mcgrd, kgrpnt):
    bot = base_bot_2d.copy()
    myc, mxc = bot.shape
    for iy in range(myc):
        for ix in range(mxc):
            p = int(kgrpnt[iy, ix]) - 1
            if p > 0:
                bot[iy, ix] = float(np.float32(dep_mcgrd[p]))
    return bot


def energy_weights(meta):
    spcsig = np.array(meta["spcsig"], dtype=np.float64)
    ddir = float(meta["ddir"])
    pwtail0 = float(meta["pwtail0"])
    w = np.zeros(len(spcsig), dtype=np.float64)
    for i in range(1, len(spcsig)):
        f = 0.5 * (spcsig[i] - spcsig[i - 1]) * ddir
        w[i - 1] += f * spcsig[i - 1]
        w[i] += f * spcsig[i]
    if len(spcsig) > 3:
        w[-1] += ddir * (spcsig[-1] ** 2) / (pwtail0 - 1.0)
    return w


def hs_from_hotfile(hot_path, meta, roi_pts=None):
    """Compute exact FP64 HS matching Energy::height from SWAN swg_final.hot.

    Fail-closed: rejects any nonfinite or negative spectral action value, and
    requires strictly positive finite HS at every requested ROI slot.
    """
    hot = read_hotfile(hot_path)
    mxc, myc, mcgrd = int(meta["mxc"]), int(meta["myc"]), int(meta["mcgrd"])
    w = energy_weights(meta)
    hs_mcgrd = np.full(mcgrd, np.nan, dtype=np.float64)
    seen = np.zeros(mcgrd, dtype=bool)
    idx_map = hot["index"]
    ac2 = hot["ac2"].astype(np.float64)  # (mdc, msc, nactive)
    require(ac2.size > 0, f"empty AC2 array in hotfile {hot_path}")
    require(bool(np.all(np.isfinite(ac2))), f"nonfinite spectral action in hotfile {hot_path}")
    min_ac2 = float(np.min(ac2))
    require(min_ac2 >= 0.0, f"negative spectral action in hotfile {hot_path}: min={min_ac2}")
    ai = 0
    for ix in range(mxc):
        for iy in range(myc):
            if idx_map[ix, iy] != 1:
                p = int(idx_map[ix, iy]) - 1
                require(0 < p < mcgrd, f"hotfile slot index out of range: {p}")
                spec = ac2[:, :, ai]
                e = float(np.sum(w * np.sum(spec, axis=0)))
                require(math.isfinite(e) and e >= 0.0, f"invalid hotfile energy {e} at slot {p}")
                hs_mcgrd[p] = 4.0 * math.sqrt(e)
                seen[p] = True
                ai += 1
    require(ai == ac2.shape[2], "hotfile active count mismatch")
    if roi_pts is not None:
        for p_raw in roi_pts:
            p = int(p_raw)
            require(0 < p < mcgrd and bool(seen[p]), f"missing hotfile active slot {p} in ROI")
            val = float(hs_mcgrd[p])
            require(math.isfinite(val) and val > 0.0, f"nonpositive/invalid hotfile HS at ROI slot {p}: {val}")
    return hs_mcgrd


def hs_from_mat(mat_path, meta, roi_pts=None):
    """Extract SWAN swanout1 FP32 Hsig field from .mat mapped to compressed MCGRD.

    Fail-closed: never coerces NaN, Inf, or negative Hsig to 0.0; rejects any
    Inf or negative value anywhere and any NaN/nonpositive Hsig in ROI (or wet surf cells).
    """
    mat = load_mat5(str(mat_path))
    require("Hsig" in mat, f"Hsig missing from {mat_path}")
    raw = mat["Hsig"]
    # mat5 Hsig is (myc, mxc) float32 or uint32 bit-pattern
    arr = raw.view("<f4") if raw.dtype != np.float32 else raw
    mxc, myc, mcgrd = int(meta["mxc"]), int(meta["myc"]), int(meta["mcgrd"])
    require(arr.shape == (myc, mxc), f"unexpected Hsig shape {arr.shape} vs {(myc, mxc)}")
    kgrpnt = np.array(meta["kgrpnt"], dtype=np.int32).reshape(myc, mxc)
    dep2 = np.array(meta["dep2"], dtype=np.float64)
    hs_mcgrd = np.full(mcgrd, np.nan, dtype=np.float64)
    for iy in range(myc):
        for ix in range(mxc):
            p = int(kgrpnt[iy, ix]) - 1
            if p > 0:
                val = float(arr[iy, ix])
                if math.isnan(val):
                    hs_mcgrd[p] = math.nan
                else:
                    require(math.isfinite(val) and val >= 0.0, f"invalid mat Hsig {val} at slot {p}")
                    hs_mcgrd[p] = val
    if roi_pts is not None:
        for p_raw in roi_pts:
            p = int(p_raw)
            require(0 < p < mcgrd, f"ROI slot out of range: {p}")
            val = float(hs_mcgrd[p])
            require(math.isfinite(val) and val > 0.0, f"invalid/missing mat Hsig at ROI slot {p}: {val}")
    else:
        for p in range(1, mcgrd):
            if dep2[p] > 0.35:
                val = float(hs_mcgrd[p])
                require(math.isfinite(val) and val >= 0.0, f"invalid/missing mat Hsig at wet slot {p}: {val}")
    return hs_mcgrd


def parse_print_summary(print_path):
    text = Path(print_path).read_text(errors="replace")
    acc_lines = [ln for ln in text.splitlines() if "accuracy OK" in ln]
    severe = sum(1 for ln in text.splitlines() if "Severe error" in ln or "** Terminating error" in ln)
    # SWAN prints accuracy starting at iter 2, so total iterations = len(acc_lines) + 1 (or 1 if 0 lines).
    m_it = re.findall(r"iteration\s+(\d+)", text)
    k_stop = int(m_it[-1]) if m_it else (len(acc_lines) + 1 if acc_lines else 0)
    return {"k_stop": k_stop, "acc_lines": len(acc_lines), "severe_errors": severe}


def run_swan_exe(exe_path, deck_name, wave_state, bot_2d, work_dir, natural_stop=True, capsule_prefix=None):
    """Run pristine serial swan.exe or CPU strict swangpu in work_dir and return outputs."""
    wd = Path(work_dir)
    wd.mkdir(parents=True, exist_ok=True)
    swn = make_deck_text(deck_name, wave_state, natural_stop=natural_stop)
    (wd / "INPUT").write_text(swn)
    write_bot_file(wd / f"{deck_name}.bot", bot_2d)

    env = dict(os.environ)
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    if Path(exe_path).name == "swangpu":
        env["SWG_BACKEND"] = "cpu"
        env["SWG_FALLBACK"] = "none"
        if capsule_prefix is not None:
            env["SWG_CAPSULE"] = str(capsule_prefix)
            env["SWG_CAPSULE_MAX"] = "1"
        else:
            env.pop("SWG_CAPSULE", None)
    else:
        env.pop("SWG_CAPSULE", None)

    proc = subprocess.run(
        [str(exe_path)],
        cwd=wd,
        env=env,
        timeout=300,
        stdin=subprocess.DEVNULL,
        capture_output=True,
    )
    require(proc.returncode == 0, f"{exe_path} rc={proc.returncode}: {proc.stderr[-800:]}")
    require((wd / "norm_end").is_file(), f"{exe_path} missing norm_end in {wd}")
    hot = wd / "swg_final.hot"
    mat = wd / f"{deck_name}.mat"
    require(hot.is_file() and hot.stat().st_size >= 4096, f"missing hotfile in {wd}")
    require(mat.is_file() and mat.stat().st_size >= 256, f"missing matfile in {wd}")
    pr = parse_print_summary(wd / "PRINT")
    require(pr["severe_errors"] == 0, f"SWAN severe errors in {wd}: {pr}")
    return {
        "hot_path": hot,
        "mat_path": mat,
        "hot_sha256": E.sha256_file(hot),
        "mat_sha256": E.sha256_file(mat),
        "k_stop": pr["k_stop"],
        "severe_errors": pr["severe_errors"],
    }


def reef_crest_metrics(delta_b_2d, target_mask_2d):
    """Return shoaling crest location (argmin delta_b) and half-peak centroid inside target ROI."""
    masked = np.where(target_mask_2d, delta_b_2d, np.inf)
    idx = int(np.argmin(masked))
    cy, cx = np.unravel_index(idx, masked.shape)
    peak_val = float(masked[cy, cx])
    # Also compute half-depth shoal centroid (cells with delta_b <= 0.5 * peak_val, when peak_val < 0)
    if peak_val < -1e-6:
        yy, xx = np.mgrid[0:delta_b_2d.shape[0], 0:delta_b_2d.shape[1]].astype(np.float64)
        sel = target_mask_2d & (delta_b_2d <= 0.5 * peak_val)
        w = np.maximum(0.0, -delta_b_2d[sel])
        cent_x = float(np.sum(w * xx[sel]) / np.sum(w))
        cent_y = float(np.sum(w * yy[sel]) / np.sum(w))
    else:
        cent_x, cent_y = float(cx), float(cy)
    return {
        "crest_xy": [int(cx), int(cy)],
        "peak_delta_b_m": peak_val,
        "centroid_xy": [cent_x, cent_y],
    }


class G5EvalClient:
    """Persistent subprocess wrapper around strict CPU g5_eval."""

    def __init__(self, mode, k_iters, n_threads, roi_pts, obs_flat, cap_paths, work_dir, cpu_pin=None):
        self.work_dir = Path(work_dir)
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.roi_path = self.work_dir / "roi.bin"
        self.obs_path = self.work_dir / "obs.bin"
        self.dep_path = self.work_dir / "dep.bin"
        self.grad_path = self.work_dir / "grad.bin"
        self.hs_path = self.work_dir / "hs.bin"
        np.asarray(roi_pts, dtype=np.int32).tofile(self.roi_path)
        np.asarray(obs_flat, dtype=np.float64).tofile(self.obs_path)

        cmd = [
            str(EVAL_BIN),
            str(mode),
            "cpu",
            str(int(k_iters)),
            str(int(n_threads)),
            str(self.roi_path),
            str(self.obs_path),
            *[str(p) for p in cap_paths],
        ]
        if cpu_pin is not None:
            cmd = ["nice", "-n", "19", "taskset", "-c", str(cpu_pin), *cmd]
        env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=env,
        )
        rdy_line = self.proc.stdout.readline()
        if not rdy_line:
            raise ValueError(f"g5_eval failed to start: {self.proc.stderr.read()}")
        self.ready = E.loads_strict(rdy_line)
        require(self.ready.get("ready") is True, f"g5_eval not ready: {self.ready}")

    def _call(self, line):
        self.proc.stdin.write(line + "\n")
        self.proc.stdin.flush()
        resp_line = self.proc.stdout.readline()
        if not resp_line:
            raise ValueError(f"g5_eval EOF: {self.proc.stderr.read()}")
        resp = E.loads_strict(resp_line)
        require(resp.get("ok") is True, f"g5_eval error: {resp}")
        return resp

    def fwd(self, dep_mcgrd):
        np.asarray(dep_mcgrd, dtype=np.float64).tofile(self.dep_path)
        return self._call(f"FWD {self.dep_path}")

    def fwd_hs(self, dep_mcgrd):
        np.asarray(dep_mcgrd, dtype=np.float64).tofile(self.dep_path)
        resp = self._call(f"FWD_HS {self.dep_path} {self.hs_path}")
        hs = np.fromfile(self.hs_path, dtype=np.float64)
        return resp, hs

    def val_grad(self, dep_mcgrd, check_ops_replay=False):
        np.asarray(dep_mcgrd, dtype=np.float64).tofile(self.dep_path)
        op = "VAL_GRAD_CHECK" if check_ops_replay else "VAL_GRAD"
        resp = self._call(f"{op} {self.dep_path} {self.grad_path}")
        grad = np.fromfile(self.grad_path, dtype=np.float64)
        return resp, grad

    def close(self):
        if self.proc is not None and self.proc.poll() is None:
            try:
                self.proc.stdin.write("QUIT\n")
                self.proc.stdin.flush()
            except OSError:
                pass
            self.proc.wait(timeout=30)
        self.proc = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
