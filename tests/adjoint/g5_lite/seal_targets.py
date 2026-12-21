"""Anti-cheat prospective sealing of unseen 2D reef targets & pristine SWAN observations.

Runs BEFORE any optimizer code. Produces:
  1. $SWG_DATA/diff-g5-lite/receipts/sealed_targets.json (+ .sha256):
     full hidden 2D reef ground truth, all 4 wave states (fit_0..2 + held_out),
     and pristine serial SWAN (bbd80445) bit-identity attestations.
  2. $SWG_DATA/diff-g5-lite/blind_inputs.json:
     strictly blind optimizer input containing ONLY baseline geometry, RBF basis,
     initial guesses, fit_0..2 capsules, and fit_0..2 pristine SWAN HS observations
     (ZERO target depth, ZERO held_out wave state).
"""
from concurrent.futures import ThreadPoolExecutor
import math
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C
from tests.lib import swg_evidence as E

# Hidden off-grid 2D reef targets (submerged shoal + adjacent trough).
# Strictly disjoint from ALL S0/R2 centers and off-grid from the 4x4 RBF nodes (no inverse crime).
HIDDEN_REEF_SPECS = {
    "m1b_surf": {
        "shoal": {"cx": 40.8, "cy": 18.2, "sx": 3.0, "sy": 4.2, "amp_m": -1.10},
        "trough": {"cx": 41.5, "cy": 9.8, "sx": 3.2, "sy": 4.0, "amp_m": 0.65},
    },
    "m1b_roi_surfspot_a": {
        "shoal": {"cx": 28.8, "cy": 15.6, "sx": 3.0, "sy": 5.2, "amp_m": -1.25},
        "trough": {"cx": 27.4, "cy": 26.8, "sx": 3.2, "sy": 5.2, "amp_m": 0.75},
    },
}


def make_initial_starts(deck_name):
    """3 distinct initial bathymetry guesses in 16-DOF RBF weight space (4x4: ix*4 + iy)."""
    z0 = np.zeros(16, dtype=np.float64)
    z1 = np.zeros(16, dtype=np.float64)
    z2 = np.zeros(16, dtype=np.float64)
    if deck_name == "m1b_surf":
        # start_1: wrong-location decoy shoal on low-iy/offshore side
        z1[0 * 4 + 0] = -0.50
        z1[1 * 4 + 0] = -0.70
        z1[0 * 4 + 1] = -0.40
        z1[1 * 4 + 1] = -0.50
        z1[2 * 4 + 3] = 0.40
        z1[3 * 4 + 3] = 0.35
        # start_2: inverted/over-deepened guess (trough in upper-y half, decoy shoal in lower-y)
        z2[1 * 4 + 2] = 0.55
        z2[2 * 4 + 2] = 0.55
        z2[1 * 4 + 3] = 0.50
        z2[2 * 4 + 3] = 0.50
        z2[2 * 4 + 0] = -0.45
        z2[3 * 4 + 0] = -0.45
        z2[3 * 4 + 1] = -0.35
    elif deck_name == "m1b_roi_surfspot_a":
        # start_1: wrong-location decoy shoal on high-iy/offshore side
        z1[0 * 4 + 3] = -0.50
        z1[1 * 4 + 3] = -0.75
        z1[0 * 4 + 2] = -0.40
        z1[1 * 4 + 2] = -0.45
        z1[2 * 4 + 0] = 0.40
        z1[3 * 4 + 0] = 0.35
        # start_2: inverted/over-deepened guess (trough in low-iy half, decoy shoal in high-iy)
        z2[1 * 4 + 1] = 0.55
        z2[2 * 4 + 1] = 0.60
        z2[3 * 4 + 1] = 0.55
        z2[2 * 4 + 0] = 0.45
        z2[2 * 4 + 3] = -0.50
        z2[3 * 4 + 3] = -0.45
        z2[2 * 4 + 2] = -0.40
    else:
        raise ValueError(f"unknown deck {deck_name}")
    return {
        "start_0": {"label": "baseline_flat", "z": z0.tolist()},
        "start_1": {"label": "shifted_decoy_reef", "z": z1.tolist()},
        "start_2": {"label": "inverted_overdeep", "z": z2.tolist()},
    }


def build_hidden_target(deck_name, geom):
    spec = HIDDEN_REEF_SPECS[deck_name]
    myc, mxc = geom["myc"], geom["mxc"]
    yy, xx = np.mgrid[0:myc, 0:mxc].astype(np.float64)
    sh = spec["shoal"]
    tr = spec["trough"]
    db_2d = (
        sh["amp_m"] * np.exp(-0.5 * (((xx - sh["cx"]) / sh["sx"]) ** 2 + ((yy - sh["cy"]) / sh["sy"]) ** 2))
        + tr["amp_m"] * np.exp(-0.5 * (((xx - tr["cx"]) / tr["sx"]) ** 2 + ((yy - tr["cy"]) / tr["sy"]) ** 2))
    ) * geom["win_2d"]

    # Map to compressed MCGRD
    dep_true_mcgrd = geom["dep2"].copy()
    db_mcgrd = np.zeros(geom["mcgrd"], dtype=np.float64)
    for iy in range(myc):
        for ix in range(mxc):
            p = int(geom["kgrpnt"][iy, ix]) - 1
            if p > 0 and abs(db_2d[iy, ix]) > 0.0:
                nv = float(np.float32(geom["dep2"][p] + db_2d[iy, ix]))
                dep_true_mcgrd[p] = nv
                db_mcgrd[p] = nv - geom["dep2"][p]
                db_2d[iy, ix] = db_mcgrd[p]

    # Anti-cheat & physical safety assertions
    t_pts = geom["target_pts"]
    t_mask = geom["target_mask_2d"]
    crest = C.reef_crest_metrics(db_2d, t_mask)
    crest_xy = tuple(crest["crest_xy"])
    C.require(crest_xy not in C.S0_R2_CENTERS[deck_name], f"{deck_name} crest {crest_xy} collides with S0/R2")

    mod_mask = np.abs(db_mcgrd) > 0.0
    min_mod_dep = float(dep_true_mcgrd[mod_mask].min())
    C.require(min_mod_dep >= 1.2, f"{deck_name} target modified depth too shallow: {min_mod_dep}")

    # Verify genuinely off-grid (no inverse crime: db_true not in span(Phi))
    a_roi = geom["phi_mcgrd"][t_pts, :]
    y_roi = db_mcgrd[t_pts]
    z_ls, *_ = np.linalg.lstsq(a_roi, y_roi, rcond=None)
    proj_rel_rmse = float(np.linalg.norm(a_roi @ z_ls - y_roi) / np.linalg.norm(y_roi))
    C.require(0.02 <= proj_rel_rmse <= 0.15, f"{deck_name} unexpected projection floor {proj_rel_rmse}")
    sv = np.linalg.svd(a_roi, compute_uv=False)

    return {
        "spec": spec,
        "delta_b_mcgrd": db_mcgrd,
        "delta_b_2d": db_2d,
        "dep_true_mcgrd": dep_true_mcgrd,
        "crest": crest,
        "min_modified_depth_m": min_mod_dep,
        "delta_b_range_m": [float(db_mcgrd.min()), float(db_mcgrd.max())],
        "basis_cond_roi": float(sv[0] / sv[-1]),
        "basis_projection_rel_rmse": proj_rel_rmse,
        "basis_ls_max_abs_z": float(np.max(np.abs(z_ls))),
    }


def run_state_pair(args):
    """Run pristine serial swan.exe and CPU strict swangpu on one (deck, state, bot) and assert 0 bit diffs."""
    deck_name, state_name, wave_state, bot_2d, work_root, cap_prefix = args
    d_ref = work_root / f"{deck_name}_{state_name}_ref"
    d_host = work_root / f"{deck_name}_{state_name}_host"
    r_ref = C.run_swan_exe(C.ORACLE_BIN, deck_name, wave_state, bot_2d, d_ref, natural_stop=True)
    r_host = C.run_swan_exe(
        C.HOST_BIN, deck_name, wave_state, bot_2d, d_host, natural_stop=True, capsule_prefix=cap_prefix
    )
    C.require(r_ref["hot_sha256"] == r_host["hot_sha256"], f"hotfile bit diff on {deck_name}/{state_name}")
    C.require(r_ref["mat_sha256"] == r_host["mat_sha256"], f"matfile bit diff on {deck_name}/{state_name}")
    return state_name, r_ref, r_host


def seal_all(force_reseal=False):
    oracle_sha = C.verify_oracle_pin()

    cap_dir = C.DATA / "capsules"
    receipts_dir = C.DATA / "receipts"

    sealed_path = receipts_dir / "sealed_targets.json"
    sealed_lock_path = receipts_dir / "sealed_targets.sha256"
    blind_proj_lock_path = receipts_dir / "blind_projection.sha256"
    if not force_reseal:
        existing = [p for p in (sealed_path, sealed_lock_path, blind_proj_lock_path) if p.exists()]
        C.require(
            not existing,
            f"refusing silent reseal; existing seal artifacts present ({[str(p) for p in existing]}). "
            "Pass --force-reseal explicitly to overwrite.",
        )

    C.require(C.EVAL_BIN.is_file() and C.HOST_BIN.is_file(), "missing strict CPU g5_eval or swangpu")
    cap_dir.mkdir(parents=True, exist_ok=True)
    receipts_dir.mkdir(parents=True, exist_ok=True)
    sealed = {
        "schema": "swg.g5_lite.sealed_targets.v1",
        "oracle_sha256": oracle_sha,
        "swangpu_sha256": E.sha256_file(C.HOST_BIN),
        "g5_eval_sha256": E.sha256_file(C.EVAL_BIN),
        "tikhonov_lambda": C.TIKHONOV_LAMBDA,
        "z_box_limit": C.Z_BOX_LIMIT,
        "min_wet_floor_m": C.MIN_WET_FLOOR_M,
        "decks": {},
    }
    blind = {
        "schema": "swg.g5_lite.blind_inputs.v1",
        "oracle_sha256": oracle_sha,
        "tikhonov_lambda": C.TIKHONOV_LAMBDA,
        "z_box_limit": C.Z_BOX_LIMIT,
        "min_wet_floor_m": C.MIN_WET_FLOOR_M,
        "decks": {},
    }

    with tempfile.TemporaryDirectory(dir=C.DATA) as td_str:
        td = Path(td_str)
        for deck_name in C.DECKS:
            mode = C.DECK_MODES[deck_name]
            k_iters = C.DECK_K[deck_name]
            case = C.ROOT / "tests/cases" / deck_name
            base_bot_2d = np.loadtxt(case / f"{deck_name}.bot", dtype=np.float64)
            wave_states = C.WAVE_STATES[deck_name]
            state_order = ("fit_0", "fit_1", "fit_2", "held_out")

            # 1. Generate baseline capsules & verify 0 bit diffs against pristine serial SWAN bbd80445
            base_jobs = []
            for sname in state_order:
                cp = cap_dir / f"{deck_name}_{sname}"
                (cap_dir / f"{deck_name}_{sname}.0001.swgc").unlink(missing_ok=True)
                base_jobs.append((deck_name, sname, wave_states[sname], base_bot_2d, td / "base", cp))

            base_att = {}
            with ThreadPoolExecutor(max_workers=4) as ex:
                for sname, r_ref, _ in ex.map(run_state_pair, base_jobs):
                    cap_path = cap_dir / f"{deck_name}_{sname}.0001.swgc"
                    C.require(cap_path.is_file(), f"missing capsule {cap_path}")
                    base_att[sname] = {
                        "hot_sha256": r_ref["hot_sha256"],
                        "mat_sha256": r_ref["mat_sha256"],
                        "bit_diffs_ref_vs_host": 0,
                        "k_stop_natural": r_ref["k_stop"],
                        "capsule_path": str(cap_path),
                        "capsule_sha256": E.sha256_file(cap_path),
                    }

            # 2. Dump capsule metadata and build target-agnostic 4x4=16 RBF basis
            meta_path = cap_dir / f"{deck_name}_meta.json"
            subprocess.run(
                [str(C.EVAL_BIN), "--dump-meta", base_att["fit_0"]["capsule_path"], str(meta_path)],
                check=True,
                timeout=60,
            )
            meta = E.load_strict(meta_path)
            geom = C.build_grid_basis(meta, C.BASIS_SPECS[deck_name])
            target = build_hidden_target(deck_name, geom)
            starts = make_initial_starts(deck_name)

            # Validate initial guesses for wet safety and initial errors (for sealed record only)
            starts_sealed = {}
            t_pts = geom["target_pts"]
            t_mask = geom["target_mask_2d"]
            for st_name, st_info in starts.items():
                z = np.array(st_info["z"], dtype=np.float64)
                C.require(np.max(np.abs(z)) <= C.Z_BOX_LIMIT, f"{deck_name}/{st_name} exceeds box")
                db_init = geom["phi_mcgrd"] @ z
                dep_init = geom["dep2"] + db_init
                mod = geom["win_mcgrd"] > 0.0
                min_dep = float(dep_init[mod].min())
                C.require(min_dep >= 0.80, f"{deck_name}/{st_name} too shallow: {min_dep}")
                depth_rmse = float(np.sqrt(np.mean((dep_init[t_pts] - target["dep_true_mcgrd"][t_pts]) ** 2)))
                db_init_2d = np.tensordot(geom["phi_2d"], z, axes=([-1], [0]))
                crest_i = C.reef_crest_metrics(db_init_2d, t_mask)
                c_err = math.hypot(
                    crest_i["crest_xy"][0] - target["crest"]["crest_xy"][0],
                    crest_i["crest_xy"][1] - target["crest"]["crest_xy"][1],
                )
                starts_sealed[st_name] = {
                    "label": st_info["label"],
                    "z": st_info["z"],
                    "min_modified_depth_m": min_dep,
                    "initial_depth_rmse_m": depth_rmse,
                    "initial_crest_xy": crest_i["crest_xy"],
                    "initial_crest_err_cells": c_err,
                }

            # 3. Run pristine serial SWAN (bbd80445, natural stopping!) + swangpu on target b_true for ALL 4 states
            true_bot_2d = C.dep_mcgrd_to_bot2d(base_bot_2d, target["dep_true_mcgrd"], geom["kgrpnt"])
            true_jobs = [
                (deck_name, sname, wave_states[sname], true_bot_2d, td / "true", None)
                for sname in state_order
            ]
            obs_roi = geom["obs_pts"]
            true_obs = {}
            with ThreadPoolExecutor(max_workers=4) as ex:
                for sname, r_ref, _ in ex.map(run_state_pair, true_jobs):
                    hs_hot = C.hs_from_hotfile(r_ref["hot_path"], meta, roi_pts=obs_roi)
                    hs_mat = C.hs_from_mat(r_ref["mat_path"], meta, roi_pts=obs_roi)
                    true_obs[sname] = {
                        "hot_sha256": r_ref["hot_sha256"],
                        "mat_sha256": r_ref["mat_sha256"],
                        "bit_diffs_ref_vs_host": 0,
                        "k_stop_natural": r_ref["k_stop"],
                        "hs_obs_roi": hs_hot[obs_roi].tolist(),
                        "hs_mat_obs_roi": hs_mat[obs_roi].tolist(),
                    }

            # 4. Verify g5_eval FWD_HS vs pristine serial SWAN on b_true + VAL_GRAD_CHECK G1 replay parity
            fit_names = ("fit_0", "fit_1", "fit_2")
            fit_caps = [base_att[s]["capsule_path"] for s in fit_names]
            fit_obs_flat = np.concatenate([np.array(true_obs[s]["hs_obs_roi"], dtype=np.float64) for s in fit_names])
            with C.G5EvalClient(mode, k_iters, 4, obs_roi, fit_obs_flat, fit_caps, td / f"chk_{deck_name}") as cli:
                fwd_resp, hs_eval = cli.fwd_hs(target["dep_true_mcgrd"])
                max_hs_diff_true = float(np.max(np.abs(hs_eval - fit_obs_flat)))
                rmse_hs_diff_true = float(np.sqrt(np.mean((hs_eval - fit_obs_flat) ** 2)))
                vg_resp, grad0 = cli.val_grad(geom["dep2"], check_ops_replay=True)
                C.require(vg_resp["replay_match"] is True, f"{deck_name} G1 replay mismatch")
                C.require(vg_resp["n_delta_nonfinite"] == 0 and vg_resp["guards"] == 0, f"{deck_name} guard error")
                C.require(vg_resp["g4_ratio"] <= 1.0e6, f"{deck_name} G4 exceeded")
                # Check baseline signal amplitude (initial HS RMSE at baseline vs target)
                init_hs_rmse = float(vg_resp["hs_rmse"])
                grad_z0_norm = float(np.linalg.norm(geom["phi_mcgrd"].T @ grad0))

            # 5. On m1b_roi_surfspot_a verify fail-closed refusal of discrete mode (SWG_ADJ_E_UNSTABLE)
            fail_closed = None
            if deck_name == "m1b_roi_surfspot_a":
                chk_dir = td / "fail_closed"
                chk_dir.mkdir(parents=True, exist_ok=True)
                obs_roi.tofile(chk_dir / "roi.bin")
                fit_obs_flat.tofile(chk_dir / "obs.bin")
                proc = subprocess.run(
                    [
                        str(C.EVAL_BIN),
                        "discrete",
                        "cpu",
                        str(k_iters),
                        "1",
                        str(chk_dir / "roi.bin"),
                        str(chk_dir / "obs.bin"),
                        *fit_caps,
                    ],
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                C.require(proc.returncode != 0 and "SWG_ADJ_E_UNSTABLE" in proc.stderr, proc.stderr)
                fail_closed = {
                    "requested_mode": "discrete",
                    "returncode": int(proc.returncode),
                    "error": proc.stderr.strip(),
                }

            sealed["decks"][deck_name] = {
                "mode": mode,
                "k_forced_opt": k_iters,
                "wave_states": wave_states,
                "basis_spec": C.BASIS_SPECS[deck_name],
                "basis_centers": geom["centers"],
                "basis_dim": geom["d"],
                "n_target_roi": int(len(t_pts)),
                "n_obs_roi": int(len(obs_roi)),
                "target_roi_pts": t_pts.tolist(),
                "obs_roi_pts": obs_roi.tolist(),
                "baseline_attestation": base_att,
                "meta_path": str(meta_path),
                "meta_sha256": E.sha256_file(meta_path),
                "hidden_reef": {
                    "spec": target["spec"],
                    "crest": target["crest"],
                    "min_modified_depth_m": target["min_modified_depth_m"],
                    "delta_b_range_m": target["delta_b_range_m"],
                    "basis_cond_roi": target["basis_cond_roi"],
                    "basis_projection_rel_rmse": target["basis_projection_rel_rmse"],
                    "basis_ls_max_abs_z": target["basis_ls_max_abs_z"],
                    "delta_b_mcgrd": target["delta_b_mcgrd"].tolist(),
                    "dep_true_mcgrd": target["dep_true_mcgrd"].tolist(),
                },
                "starts": starts_sealed,
                "target_observations": true_obs,
                "g5_eval_selfcheck": {
                    "target_max_abs_hs_diff_vs_natural_oracle_m": max_hs_diff_true,
                    "target_rmse_hs_diff_vs_natural_oracle_m": rmse_hs_diff_true,
                    "baseline_fit_hs_rmse_m": init_hs_rmse,
                    "baseline_grad_z_l2": grad_z0_norm,
                    "val_grad_check_ops_replay": vg_resp["replay_match"],
                    "val_grad_check_g4_ratio": vg_resp["g4_ratio"],
                    "val_grad_check_n_delta_nonfinite": vg_resp["n_delta_nonfinite"],
                    "fail_closed_discrete_on_wind": fail_closed,
                },
            }

            # STRICTLY BLIND input for optimizer: ZERO b_true, ZERO delta_b_true, ZERO held_out!
            blind["decks"][deck_name] = {
                "mode": mode,
                "k_forced_opt": k_iters,
                "fit_states": {s: wave_states[s] for s in fit_names},
                "fit_capsules": {s: base_att[s]["capsule_path"] for s in fit_names},
                "meta_path": str(meta_path),
                "basis_spec": C.BASIS_SPECS[deck_name],
                "target_roi_pts": t_pts.tolist(),
                "obs_roi_pts": obs_roi.tolist(),
                "starts": starts,
                "fit_hs_obs": {s: true_obs[s]["hs_obs_roi"] for s in fit_names},
            }

            print(
                f"SEALED {deck_name} ({mode}): crest_true={target['crest']['crest_xy']}, "
                f"proj_floor={target['basis_projection_rel_rmse']:.4f}, "
                f"init_hs_rmse={init_hs_rmse:.4f}m, ||g_z0||={grad_z0_norm:.4e}, "
                f"max|dHS_true(K=15 vs nat)|={max_hs_diff_true:.3e}m, "
                f"k_stop_true={[true_obs[s]['k_stop_natural'] for s in state_order]}",
                flush=True,
            )

    proj_sealed = C.blind_projection_from_sealed(sealed)
    proj_blind = C.blind_projection_from_blind(blind)
    proj_sha = C.compute_blind_projection_sha256(proj_sealed)
    C.require(
        proj_sha == C.compute_blind_projection_sha256(proj_blind),
        "internal mismatch between sealed and blind canonical projections",
    )
    sealed["blind_projection_sha256"] = proj_sha

    sealed_sha = E.atomic_dump_json(sealed, sealed_path, indent=2)
    C.write_sha256_lock(sealed_lock_path, sealed_sha, "sealed_targets.json")
    C.write_sha256_lock(blind_proj_lock_path, proj_sha, "blind_projection.v1")

    blind["sealed_targets_sha256"] = sealed_sha
    blind["blind_projection_sha256"] = proj_sha
    blind_path = C.DATA / "blind_inputs.json"
    E.atomic_dump_json(blind, blind_path, indent=2)

    print(f"SEALED_TARGETS_SHA256={sealed_sha}", flush=True)
    print(f"BLIND_PROJECTION_SHA256={proj_sha}", flush=True)
    print(f"BLIND_INPUTS_PATH={blind_path}", flush=True)


if __name__ == "__main__":
    force_flag = "--force-reseal" in sys.argv[1:]
    unknown = [a for a in sys.argv[1:] if a != "--force-reseal"]
    C.require(not unknown, f"unknown arguments: {unknown}")
    seal_all(force_reseal=force_flag)
