"""Cold finalist verification against pristine serial SWAN (bbd80445, natural stopping).

Reads:
  - $SWG_DATA/diff-g5-lite/receipts/sealed_targets.json (+ verifies sealed_targets.sha256)
  - $SWG_DATA/diff-g5-lite/blind_inputs.json (+ verifies receipts/blind_projection.sha256)
  - $SWG_DATA/diff-g5-lite/finalists.json (produced by strictly blind run_inversion.py)

For every deck (m1b_surf [discrete], m1b_roi_surfspot_a [dia_implicit]), every start
(start_0..2), and every candidate (initial, adjoint, fd_eval_matched, extended_2step_fd):
  1. Cryptographically binds sealed_targets, blind_inputs, capsules, metadata, and finalists.
  2. Writes real .bot + .swn decks (NATURAL stopping NUM STOPC ... 99.5 STAT 15, NOT forced K).
  3. Runs pristine serial SWAN (bbd80445) on ALL 3 fit states + UNSEEN held_out wave state.
  4. Verifies CPU strict swangpu == pristine serial SWAN (0 bit diffs) on every adjoint finalist.
  5. Enforces binding ADR-0009 §3 G5 & §5.2 thresholds, equal-eval FD budget & decisive advantage,
     trajectory/mode/control integrity, and clean committed HEAD; emits g5_lite_summary.json.
"""
from concurrent.futures import ThreadPoolExecutor
import math
import os
from pathlib import Path
import sys
import tempfile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C
from tests.lib import swg_evidence as E

THRESH_DEPTH_RMSE_DROP_PCT = 50.0
THRESH_CREST_ERR_CELLS = 2.0
THRESH_HELD_OUT_HS_DROP_PCT = 50.0
THRESH_MIN_STARTS_PASS = 2
THRESH_FD_RESIDUAL_RATIO = 0.50
THRESH_INIT_HS_CONSISTENCY_M = 0.0005
THRESH_CAND_HS_CONSISTENCY_M = 0.0005
THRESH_CAND_TOT_NATURAL_M2 = 2.0e-5
THRESH_REG_MATCH = 1.0e-10
THRESH_FD_STEP1_MAX_DB_M = 0.4005
VALID_STOP_REASONS = frozenset({
    "max_iters",
    "hs_rmse_converged",
    "line_search_exhausted",
    "no_descent_direction",
})

# Exact reviewed historical Pass-1 artifact tuple (sealed, blind, finalists) that predates
# optional top-level blind_inputs_sha256/blind_projection_sha256/inputs_binding and per-run z_init.
# Every other finalists.json MUST carry all mandatory binding fields.
LEGACY_REVIEWED_TUPLE = (
    "200ead96d3b07bacf9eef784f483abc29ea36ddc90f73b6d03cce8ae35200a18",
    "08222b8fb0a1db3fd625a899aa70a12e0f6222515cb22e80dd7e232d3e3b37c3",
    "bfb8300eabb0e25c431f3360ee3e8e7b0df0b32cf3eb7067d78b12b0ab824816",
)


def tikhonov_reg(z_vec, lam):
    arr = np.asarray(z_vec, dtype=np.float64)
    return 0.5 * float(lam) * float(np.dot(arr, arr))


def evaluate_candidate_cold(deck_name, cand_tag, z_vec, base_bot_2d, geom, meta, sealed_deck, work_root,
                            check_host_parity=False):
    """Run pristine serial SWAN (natural stopping) on all 4 states for one bathymetry candidate."""
    z = np.array(z_vec, dtype=np.float64)
    dep_mcgrd = geom["dep2"] + geom["phi_mcgrd"] @ z
    bot_2d = C.dep_mcgrd_to_bot2d(base_bot_2d, dep_mcgrd, geom["kgrpnt"])

    # Compute exact quantized depth actually seen by SWAN (.bot round-trip FP32)
    dep_quant = geom["dep2"].copy()
    db_2d = np.zeros((geom["myc"], geom["mxc"]), dtype=np.float64)
    for iy in range(geom["myc"]):
        for ix in range(geom["mxc"]):
            p = int(geom["kgrpnt"][iy, ix]) - 1
            if p > 0:
                dep_quant[p] = float(np.float32(bot_2d[iy, ix]))
                db_2d[iy, ix] = dep_quant[p] - geom["dep2"][p]

    dep_true = np.array(sealed_deck["hidden_reef"]["dep_true_mcgrd"], dtype=np.float64)
    t_pts = geom["target_pts"]
    obs_pts = geom["obs_pts"]
    depth_rmse = float(np.sqrt(np.mean((dep_quant[t_pts] - dep_true[t_pts]) ** 2)))
    crest_true = sealed_deck["hidden_reef"]["crest"]
    crest_rec = C.reef_crest_metrics(db_2d, geom["target_mask_2d"])
    crest_err = math.hypot(
        crest_rec["crest_xy"][0] - crest_true["crest_xy"][0],
        crest_rec["crest_xy"][1] - crest_true["crest_xy"][1],
    )
    centroid_err = math.hypot(
        crest_rec["centroid_xy"][0] - crest_true["centroid_xy"][0],
        crest_rec["centroid_xy"][1] - crest_true["centroid_xy"][1],
    )

    wave_states = sealed_deck["wave_states"]
    target_obs = sealed_deck["target_observations"]

    state_results = {}
    fit_sq_hot = []
    fit_sq_mat = []
    host_parity_bit_diffs = 0 if check_host_parity else None

    for sname in C.ALL_STATE_NAMES:
        d_ref = work_root / f"{deck_name}_{cand_tag}_{sname}_ref"
        r_ref = C.run_swan_exe(C.ORACLE_BIN, deck_name, wave_states[sname], bot_2d, d_ref, natural_stop=True)
        hs_hot = C.hs_from_hotfile(r_ref["hot_path"], meta, roi_pts=obs_pts)[obs_pts]
        hs_mat = C.hs_from_mat(r_ref["mat_path"], meta, roi_pts=obs_pts)[obs_pts]
        obs_hot = np.array(target_obs[sname]["hs_obs_roi"], dtype=np.float64)
        obs_mat = np.array(target_obs[sname]["hs_mat_obs_roi"], dtype=np.float64)

        sq_hot = (hs_hot - obs_hot) ** 2
        sq_mat = (hs_mat - obs_mat) ** 2
        rmse_hot = float(np.sqrt(np.mean(sq_hot)))
        rmse_mat = float(np.sqrt(np.mean(sq_mat)))

        if check_host_parity:
            d_host = work_root / f"{deck_name}_{cand_tag}_{sname}_host"
            r_host = C.run_swan_exe(C.HOST_BIN, deck_name, wave_states[sname], bot_2d, d_host, natural_stop=True)
            C.require(r_ref["hot_sha256"] == r_host["hot_sha256"], f"cold host hot diff {deck_name}/{cand_tag}/{sname}")
            C.require(r_ref["mat_sha256"] == r_host["mat_sha256"], f"cold host mat diff {deck_name}/{cand_tag}/{sname}")

        state_results[sname] = {
            "hs_rmse_hot_m": rmse_hot,
            "hs_rmse_mat_m": rmse_mat,
            "k_stop_natural": r_ref["k_stop"],
            "severe_errors": r_ref["severe_errors"],
            "hot_sha256": r_ref["hot_sha256"],
        }
        if sname != "held_out":
            fit_sq_hot.append(sq_hot)
            fit_sq_mat.append(sq_mat)

    fit_rmse_hot = float(np.sqrt(np.mean(np.concatenate(fit_sq_hot))))
    fit_rmse_mat = float(np.sqrt(np.mean(np.concatenate(fit_sq_mat))))
    held_rmse_hot = state_results["held_out"]["hs_rmse_hot_m"]
    held_rmse_mat = state_results["held_out"]["hs_rmse_mat_m"]

    return {
        "depth_rmse_m": depth_rmse,
        "crest_xy": crest_rec["crest_xy"],
        "peak_delta_b_m": crest_rec["peak_delta_b_m"],
        "crest_err_cells": crest_err,
        "shoal_centroid_err_cells": centroid_err,
        "fit_hs_rmse_m": fit_rmse_hot,
        "fit_hs_mat_rmse_m": fit_rmse_mat,
        "held_out_hs_rmse_m": held_rmse_hot,
        "held_out_hs_mat_rmse_m": held_rmse_mat,
        "host_parity_bit_diffs": host_parity_bit_diffs,
        "states": state_results,
    }


def pct_drop(initial_val, final_val):
    C.require(initial_val > 0.0, f"nonpositive initial metric {initial_val}")
    return 100.0 * (initial_val - final_val) / initial_val


def validate_z_vector(z_vec, dim, label):
    C.require(isinstance(z_vec, list) and len(z_vec) == dim, f"{label}: expected vector of length {dim}")
    for idx, val in enumerate(z_vec):
        C.require(E.is_exact_num(val) and math.isfinite(float(val)), f"{label}[{idx}] not finite number")
        C.require(abs(float(val)) <= C.Z_BOX_LIMIT + 1.0e-9, f"{label}[{idx}]={val} outside box")


def validate_evidence_bindings(
    sealed,
    sealed_sha,
    locked_sealed_sha,
    blind,
    blind_sha,
    locked_proj_sha,
    finalists,
    finalists_sha,
    oracle_sha,
):
    """Fail-closed A1 binding across sealed_targets, blind_inputs, lock files, and finalists."""
    C.require(sealed_sha == locked_sealed_sha, f"sealed_targets SHA drift: {sealed_sha} != {locked_sealed_sha}")
    C.require(sealed.get("oracle_sha256") == oracle_sha, "sealed oracle SHA mismatch")
    C.require(blind.get("oracle_sha256") == oracle_sha, "blind oracle SHA mismatch")
    C.require(finalists.get("oracle_sha256") == oracle_sha, "finalists oracle SHA mismatch")
    C.require(
        blind.get("sealed_targets_sha256") == sealed_sha,
        f"blind_inputs sealed SHA mismatch: {blind.get('sealed_targets_sha256')} != {sealed_sha}",
    )
    C.require(
        finalists.get("sealed_targets_sha256") == sealed_sha,
        f"finalists sealed SHA mismatch: {finalists.get('sealed_targets_sha256')} != {sealed_sha}",
    )

    proj_sealed = C.blind_projection_from_sealed(sealed)
    proj_blind = C.blind_projection_from_blind(blind)
    proj_sealed_sha = C.compute_blind_projection_sha256(proj_sealed)
    proj_blind_sha = C.compute_blind_projection_sha256(proj_blind)

    C.require(
        proj_sealed_sha == proj_blind_sha,
        f"blind_inputs projection differs from sealed_targets: {proj_blind_sha} != {proj_sealed_sha}",
    )
    C.require(
        proj_sealed_sha == locked_proj_sha,
        f"blind_projection lock mismatch: {proj_sealed_sha} != {locked_proj_sha}",
    )
    if "blind_projection_sha256" in sealed:
        C.require(sealed["blind_projection_sha256"] == proj_sealed_sha, "sealed blind_projection_sha256 mismatch")
    if "blind_projection_sha256" in blind:
        C.require(blind["blind_projection_sha256"] == proj_sealed_sha, "blind blind_projection_sha256 mismatch")

    f_decks = E.require_dict(finalists.get("decks"), exact=False, what="finalists.decks")
    C.require(set(f_decks.keys()) == set(C.DECKS), f"unexpected finalists decks: {sorted(f_decks.keys())}")

    is_legacy_tuple = (sealed_sha, blind_sha, finalists_sha) == LEGACY_REVIEWED_TUPLE
    if not is_legacy_tuple:
        for req_key in ("blind_inputs_sha256", "blind_projection_sha256", "inputs_binding"):
            C.require(
                req_key in finalists,
                f"mandatory binding field {req_key!r} missing from non-legacy finalists.json ({finalists_sha[:12]})",
            )

    if "blind_projection_sha256" in finalists:
        C.require(finalists["blind_projection_sha256"] == proj_sealed_sha, "finalists blind_projection_sha256 mismatch")
    if "blind_inputs_sha256" in finalists:
        C.require(finalists["blind_inputs_sha256"] == blind_sha, "finalists blind_inputs_sha256 mismatch")

    if "inputs_binding" in finalists:
        ib = E.require_dict(finalists["inputs_binding"], exact=False, what="finalists.inputs_binding")
        C.require(set(ib.keys()) == set(C.DECKS), "finalists.inputs_binding deck mismatch")
        for dname in C.DECKS:
            expected = {
                "mode": proj_sealed["decks"][dname]["mode"],
                "k_forced_opt": proj_sealed["decks"][dname]["k_forced_opt"],
                "meta_sha256": proj_sealed["decks"][dname]["meta_sha256"],
                "fit_capsules_sha256": proj_sealed["decks"][dname]["fit_capsules_sha256"],
                "starts": proj_sealed["decks"][dname]["starts"],
            }
            C.require(E.exact_equal(ib[dname], expected), f"finalists.inputs_binding mismatch on {dname}")

    return proj_sealed, proj_sealed_sha, is_legacy_tuple


def verify_fd_eval_log(deck_name, st, z_start, fd_meta, fe_meta, fd_traj, geom, lam, eval_loss_fn):
    """Fail-closed non-legacy FD verification: exact geometry replay + forced-K loss pinning."""
    C.require("eval_log" in fd_meta, f"{deck_name}/{st} missing mandatory non-legacy FD eval_log")
    C.require(eval_loss_fn is not None, f"{deck_name}/{st} missing mandatory eval_loss_fn for non-legacy FD replay")

    basis_dim = int(geom["d"])
    dep_base = geom["dep2"]
    phi = geom["phi_mcgrd"]
    mod_mask = geom["win_mcgrd"] > 0.0
    fd_fwd = int(fd_meta["fwd_evals"])
    fe_fwd = int(fe_meta["fwd_evals"])
    fd_h_val = float(fd_meta["fd_step_h"])
    expected_fd_steps = int(fd_meta.get("max_fd_steps", 2))
    fe_best_tot = float(fe_meta["best_total_loss"])
    fw_best_tot = float(fd_meta["best_total_loss"])

    elog = fd_meta["eval_log"]
    C.require(
        isinstance(elog, list) and len(elog) == fd_fwd,
        f"{deck_name}/{st} FD eval_log length {len(elog) if isinstance(elog, list) else None} != fwd_evals {fd_fwd}",
    )

    # 1. Validate every eval_log entry and pin its loss against eval_loss_fn (never trust self-reported losses!)
    eval_cache = {}
    for idx_e, rec in enumerate(elog, 1):
        E.require_dict(rec, exact=False, what=f"{deck_name}/{st} eval_log[{idx_e}]")
        C.require(rec.get("eval") == idx_e, f"{deck_name}/{st} eval_log index mismatch at {idx_e}")
        validate_z_vector(rec.get("z"), basis_dim, f"{deck_name}/{st}/eval_log[{idx_e}].z")
        C.require(
            E.is_exact_num(rec.get("data_loss"))
            and E.is_exact_num(rec.get("total_loss"))
            and E.is_exact_num(rec.get("hs_rmse_m")),
            f"{deck_name}/{st} eval_log[{idx_e}] non-numeric losses",
        )
        dl_e = float(rec["data_loss"])
        tl_e = float(rec["total_loss"])
        hs_e = float(rec["hs_rmse_m"])
        C.require(
            abs(dl_e - 0.5 * (hs_e ** 2)) <= 1.0e-12 * max(1.0, dl_e),
            f"{deck_name}/{st} eval_log[{idx_e}] data_loss != 0.5*hs^2",
        )
        reg_e = tikhonov_reg(rec["z"], lam)
        C.require(
            abs((tl_e - dl_e) - reg_e) <= THRESH_REG_MATCH,
            f"{deck_name}/{st} eval_log[{idx_e}] reg mismatch",
        )
        z_key = tuple(float(v) for v in rec["z"])
        if z_key not in eval_cache:
            true_dl, true_hs = eval_loss_fn(deck_name, np.asarray(rec["z"], dtype=np.float64))
            C.require(
                math.isfinite(float(true_dl))
                and float(true_dl) >= 0.0
                and math.isfinite(float(true_hs))
                and float(true_hs) >= 0.0,
                f"{deck_name}/{st} eval_loss_fn returned invalid values at eval {idx_e}",
            )
            eval_cache[z_key] = (float(true_dl), float(true_hs))
        true_dl, true_hs = eval_cache[z_key]
        true_tl = true_dl + reg_e
        C.require(
            abs(dl_e - true_dl) <= 1.0e-9 * max(1.0, abs(true_dl))
            and abs(hs_e - true_hs) <= 1.0e-9 * max(1.0, abs(true_hs))
            and abs(tl_e - true_tl) <= 1.0e-9 * max(1.0, abs(true_tl)),
            f"{deck_name}/{st} eval_log[{idx_e}] loss pin mismatch: recorded (dl={dl_e:.6e}, tl={tl_e:.6e}, hs={hs_e:.6f}) "
            f"!= evaluated (dl={true_dl:.6e}, tl={true_tl:.6e}, hs={true_hs:.6f})",
        )

    # 2. Deterministically replay run_inversion.run_fd_baseline geometry (probes, L-BFGS dir, Armijo halving)
    z0_proj = C.project_z_feasible(
        np.asarray(z_start, dtype=np.float64),
        np.zeros(basis_dim, dtype=np.float64),
        dep_base,
        phi,
        mod_mask,
    )
    C.require(
        elog[0].get("kind") == "init"
        and elog[0].get("step") == 0
        and elog[0].get("coord") is None
        and float(np.max(np.abs(np.asarray(elog[0]["z"], dtype=np.float64) - z0_proj))) <= 1.0e-12,
        f"{deck_name}/{st} eval_log[1] invalid init record",
    )
    row0 = E.require_dict(fd_traj[0], exact=False, what=f"{deck_name}/{st} fd_traj[0]")
    C.require(
        row0.get("iter") == 0
        and row0.get("fwd_evals") == 1
        and abs(float(row0["data_loss"]) - float(elog[0]["data_loss"])) <= 1.0e-12 * max(1.0, abs(float(elog[0]["data_loss"])))
        and abs(float(row0["total_loss"]) - float(elog[0]["total_loss"])) <= 1.0e-12 * max(1.0, abs(float(elog[0]["total_loss"])))
        and abs(float(row0["hs_rmse_m"]) - float(elog[0]["hs_rmse_m"])) <= 1.0e-12 * max(1.0, abs(float(elog[0]["hs_rmse_m"]))),
        f"{deck_name}/{st} fd_traj[0] disagrees with eval_log[1]",
    )

    z = z0_proj.copy()
    f = float(elog[0]["total_loss"])
    hs_r = float(elog[0]["hs_rmse_m"])
    data_l = float(elog[0]["data_loss"])
    s_hist = []
    y_hist = []
    g_prev = None
    z_prev = None
    pos = 1

    for s_idx in range(1, expected_fd_steps + 1):
        C.require(pos + basis_dim <= len(elog), f"{deck_name}/{st} eval_log truncated in step {s_idx} probes")
        g_fd = np.zeros(basis_dim, dtype=np.float64)
        for j in range(basis_dim):
            rec = elog[pos]
            C.require(
                rec.get("kind") == "probe" and rec.get("step") == s_idx and rec.get("coord") == j,
                f"{deck_name}/{st} eval_log probe order violation at eval {pos + 1} (expected step={s_idx}, coord={j})",
            )
            ej = np.zeros(basis_dim, dtype=np.float64)
            ej[j] = fd_h_val if (float(z[j]) + fd_h_val <= C.Z_BOX_LIMIT) else -fd_h_val
            z_p_exp = C.project_z_feasible(z + ej, z, dep_base, phi, mod_mask)
            dz_j = float(z_p_exp[j] - z[j])
            C.require(abs(dz_j) > 1.0e-6, f"{deck_name}/{st} FD probe collapsed at step {s_idx} coord {j}")
            zp_rec = np.asarray(rec["z"], dtype=np.float64)
            max_p_diff = float(np.max(np.abs(zp_rec - z_p_exp)))
            C.require(
                max_p_diff <= 1.0e-12,
                f"{deck_name}/{st} eval_log probe {pos + 1} z mismatch vs projected step (max_diff={max_p_diff:.3e})",
            )
            g_fd[j] = (float(rec["total_loss"]) - f) / dz_j
            pos += 1

        if g_prev is not None and z_prev is not None:
            sv = z - z_prev
            yv = g_fd - g_prev
            if float(np.dot(sv, yv)) > 1.0e-12 * float(np.linalg.norm(sv)) * float(np.linalg.norm(yv)):
                s_hist.append(sv)
                y_hist.append(yv)

        p = C.compute_lbfgs_dir_geom(g_fd, s_hist, y_hist, phi)
        alpha = 1.0
        best_ls_f = f
        best_ls_z = None
        best_ls_rec = None
        ls_trials = 0
        for t_idx in range(4):
            C.require(
                pos < len(elog) and elog[pos].get("step") == s_idx and elog[pos].get("kind") == "ls",
                f"{deck_name}/{st} eval_log missing step {s_idx} LS trial {t_idx + 1}",
            )
            rec_bt = elog[pos]
            C.require(rec_bt.get("coord") is None, f"{deck_name}/{st} ls record has non-null coord")
            z_bt_exp = C.project_z_feasible(z + alpha * p, z, dep_base, phi, mod_mask)
            z_bt_rec = np.asarray(rec_bt["z"], dtype=np.float64)
            max_ls_diff = float(np.max(np.abs(z_bt_rec - z_bt_exp)))
            C.require(
                max_ls_diff <= 1.0e-12,
                f"{deck_name}/{st} eval_log[{pos + 1}] LS z mismatch vs replayed FD geometry (max_diff={max_ls_diff:.3e})",
            )
            gd_bt = float(np.dot(g_fd, z_bt_exp - z))
            f_bt = float(rec_bt["total_loss"])
            pos += 1
            ls_trials += 1
            if f_bt < best_ls_f:
                best_ls_f = f_bt
                best_ls_z = z_bt_exp
                best_ls_rec = rec_bt
            if f_bt <= f + 1.0e-4 * gd_bt:
                break
            alpha *= 0.5

        C.require(
            not (pos < len(elog) and elog[pos].get("step") == s_idx and elog[pos].get("kind") == "ls"),
            f"{deck_name}/{st} unexpected extra LS trial in step {s_idx} after Armijo break/cap (count>{ls_trials})",
        )

        if best_ls_z is not None:
            z_prev = z.copy()
            g_prev = g_fd.copy()
            z = best_ls_z
            f = best_ls_f
            hs_r = float(best_ls_rec["hs_rmse_m"])
            data_l = float(best_ls_rec["data_loss"])
        else:
            data_l = float(fd_traj[s_idx - 1]["data_loss"])

        row_s = E.require_dict(fd_traj[s_idx], exact=False, what=f"{deck_name}/{st} fd_traj[{s_idx}]")
        C.require(row_s.get("iter") == s_idx, f"{deck_name}/{st} fd_traj[{s_idx}] iter mismatch")
        C.require(
            row_s.get("fwd_evals") == pos,
            f"{deck_name}/{st} fd_traj[{s_idx}] fwd_evals {row_s.get('fwd_evals')} != replayed {pos}",
        )
        C.require(
            abs(float(row_s["data_loss"]) - data_l) <= 1.0e-12 * max(1.0, abs(data_l))
            and abs(float(row_s["total_loss"]) - f) <= 1.0e-12 * max(1.0, abs(f))
            and abs(float(row_s["hs_rmse_m"]) - hs_r) <= 1.0e-12 * max(1.0, abs(hs_r)),
            f"{deck_name}/{st} fd_traj[{s_idx}] loss/hs disagrees with replayed LS-best record",
        )
        C.require("grad_fd_norm" in row_s, f"{deck_name}/{st} fd_traj[{s_idx}] missing grad_fd_norm")
        gn_exp = float(np.linalg.norm(g_fd))
        C.require(
            E.is_exact_num(row_s["grad_fd_norm"])
            and abs(float(row_s["grad_fd_norm"]) - gn_exp) <= 1.0e-10 * max(1.0, gn_exp),
            f"{deck_name}/{st} fd_traj[{s_idx}] grad_fd_norm {row_s['grad_fd_norm']} != replayed {gn_exp}",
        )

    C.require(pos == len(elog), f"{deck_name}/{st} trailing unparsed records in FD eval_log")

    # 3. Deterministically recompute best prefix (eval <= fe_fwd) and full best (all evals)
    def best_of(records):
        best_rec = records[0]
        for r in records[1:]:
            if float(r["total_loss"]) < float(best_rec["total_loss"]):
                best_rec = r
        return best_rec

    pref_best = best_of(elog[:fe_fwd])
    full_best = best_of(elog)
    C.require(
        E.exact_equal(fe_meta["z"], pref_best["z"])
        and abs(fe_best_tot - float(pref_best["total_loss"])) <= 1.0e-12
        and abs(float(fe_meta["best_hs_rmse_m"]) - float(pref_best["hs_rmse_m"])) <= 1.0e-12,
        f"{deck_name}/{st} fd_eval_matched does not match deterministic prefix best over eval_log[:{fe_fwd}]",
    )
    C.require(
        E.exact_equal(fd_meta["z_final"], full_best["z"])
        and abs(fw_best_tot - float(full_best["total_loss"])) <= 1.0e-12
        and abs(float(fd_meta["best_hs_rmse_m"]) - float(full_best["hs_rmse_m"])) <= 1.0e-12,
        f"{deck_name}/{st} extended_2step_fd does not match deterministic best over full eval_log",
    )


def validate_finalists_structure(
    deck_name,
    s_deck,
    f_deck,
    meta,
    lam=C.TIKHONOV_LAMBDA,
    is_legacy_tuple=False,
    geom=None,
    eval_loss_fn=None,
):
    """Fail-closed A1/A2 structural, start-regularizer, budget, trace, FD geometry, and control validation."""
    expected_mode = C.DECK_MODES[deck_name]
    C.require(s_deck.get("mode") == expected_mode, f"sealed mode mismatch on {deck_name}: {s_deck.get('mode')}")
    is_wind_quad = int(meta["iquad"]) == 2 and int(meta["iwind"]) != 0
    if is_wind_quad:
        C.require(expected_mode != "discrete", "invalid expected mode for wind+quad deck")
    if geom is None:
        geom = C.build_grid_basis(meta, s_deck["basis_spec"])

    basis_dim = int(s_deck["basis_dim"])
    adj_dict = E.require_dict(f_deck.get("adjoint"), exact=False, what=f"{deck_name}.adjoint")
    fd_dict = E.require_dict(f_deck.get("fd_baseline"), exact=False, what=f"{deck_name}.fd_baseline")
    C.require(set(adj_dict.keys()) == set(C.START_NAMES), f"{deck_name} missing adjoint starts")
    C.require(set(fd_dict.keys()) == set(C.START_NAMES), f"{deck_name} missing fd_baseline starts")

    for st in C.START_NAMES:
        adj_meta = E.require_dict(adj_dict[st], exact=False, what=f"{deck_name}.adjoint.{st}")
        fd_meta = E.require_dict(fd_dict[st], exact=False, what=f"{deck_name}.fd_baseline.{st}")
        fe_meta = E.require_dict(fd_meta.get("eval_matched"), exact=False, what=f"{deck_name}.fd_baseline.{st}.eval_matched")
        z_start = s_deck["starts"][st]["z"]
        expected_reg0 = tikhonov_reg(z_start, lam)

        adj_mode = adj_meta.get("mode")
        C.require(adj_meta.get("method") == "adjoint_lbfgs", f"{deck_name}/{st} bad adjoint method")
        C.require(adj_meta.get("deck") == deck_name and adj_meta.get("start") == st, f"{deck_name}/{st} adj id mismatch")
        if is_wind_quad:
            C.require(adj_mode != "discrete", f"SWG_ADJ_E_UNSTABLE: wind finalist {deck_name}/{st} labeled discrete")
        C.require(adj_mode == expected_mode, f"{deck_name}/{st} finalist mode {adj_mode!r} != {expected_mode!r}")

        C.require(fd_meta.get("method") == "forward_fd_lbfgs", f"{deck_name}/{st} bad fd method")
        C.require(fd_meta.get("deck") == deck_name and fd_meta.get("start") == st, f"{deck_name}/{st} fd id mismatch")
        validate_z_vector(adj_meta.get("z_final"), basis_dim, f"{deck_name}/{st}/adj.z_final")
        validate_z_vector(fe_meta.get("z"), basis_dim, f"{deck_name}/{st}/fd_eval.z")
        validate_z_vector(fd_meta.get("z_final"), basis_dim, f"{deck_name}/{st}/fd_ext.z_final")

        if "z_init" in adj_meta or not is_legacy_tuple:
            C.require("z_init" in adj_meta, f"{deck_name}/{st} missing mandatory adj z_init")
            C.require(E.exact_equal(adj_meta["z_init"], z_start), f"{deck_name}/{st} adj z_init != sealed start")
        if "z_init" in fd_meta or not is_legacy_tuple:
            C.require("z_init" in fd_meta, f"{deck_name}/{st} missing mandatory fd z_init")
            C.require(E.exact_equal(fd_meta["z_init"], z_start), f"{deck_name}/{st} fd z_init != sealed start")

        adj_fwd = adj_meta.get("fwd_evals")
        adj_bwd = adj_meta.get("bwd_evals")
        fe_fwd = fe_meta.get("fwd_evals")
        fd_fwd = fd_meta.get("fwd_evals")
        C.require(E.is_exact_int(adj_fwd) and adj_fwd >= 2, f"{deck_name}/{st} invalid adj fwd_evals: {adj_fwd}")
        C.require(
            E.is_exact_int(adj_bwd) and adj_bwd >= 2 and adj_bwd <= adj_fwd,
            f"{deck_name}/{st} invalid adj bwd_evals: {adj_bwd} (fwd={adj_fwd})",
        )
        C.require(
            E.is_exact_int(fe_fwd) and fe_fwd == adj_fwd,
            f"{deck_name}/{st} unequal fd_eval_matched budget: {fe_fwd} != {adj_fwd}",
        )
        C.require(
            E.is_exact_int(fd_meta.get("adj_fwd_budget")) and fd_meta["adj_fwd_budget"] == adj_fwd,
            f"{deck_name}/{st} fd adj_fwd_budget mismatch",
        )
        C.require(E.is_exact_int(fd_fwd) and fd_fwd >= fe_fwd, f"{deck_name}/{st} invalid fd fwd_evals: {fd_fwd}")

        adj_traj = adj_meta.get("trajectory")
        fd_traj = fd_meta.get("trajectory")
        C.require(isinstance(adj_traj, list) and len(adj_traj) >= 2, f"{deck_name}/{st} empty/short adjoint trajectory")
        C.require(isinstance(fd_traj, list) and len(fd_traj) >= 2, f"{deck_name}/{st} empty/short fd trajectory")

        # A1: Initial regularizer reg(z_start) must match traj[0] on BOTH Adjoint and FD!
        for t_label, t_arr in (("adj", adj_traj), ("fd", fd_traj)):
            r0 = E.require_dict(t_arr[0], exact=False, what=f"{deck_name}/{st} {t_label}_traj[0]")
            dl0 = r0.get("data_loss")
            tl0 = r0.get("total_loss")
            hs0 = r0.get("hs_rmse_m")
            C.require(
                E.is_exact_num(dl0) and E.is_exact_num(tl0) and E.is_exact_num(hs0),
                f"{deck_name}/{st} {t_label}_traj[0] non-numeric losses",
            )
            C.require(
                abs(float(dl0) - 0.5 * (float(hs0) ** 2)) <= 1.0e-12 * max(1.0, float(dl0)),
                f"{deck_name}/{st} {t_label}_traj[0] data_loss != 0.5*hs_rmse^2",
            )
            reg0_obs = float(tl0) - float(dl0)
            C.require(
                abs(reg0_obs - expected_reg0) <= THRESH_REG_MATCH,
                f"{deck_name}/{st} {t_label}_traj[0] initial regularizer {reg0_obs:.6e} != reg(z_start) {expected_reg0:.6e}",
            )

        # A2: Strict stop_reason & L-BFGS reset reconciliation with run_inversion.py:123-265
        stop_reason = adj_meta.get("stop_reason")
        C.require(stop_reason in VALID_STOP_REASONS, f"{deck_name}/{st} invalid stop_reason: {stop_reason!r}")
        expected_max_iters = adj_meta.get("max_iters", 14)
        C.require(E.is_exact_int(expected_max_iters) and expected_max_iters >= 1, f"{deck_name}/{st} bad max_iters")
        last_adj = E.require_dict(adj_traj[-1], exact=False, what=f"{deck_name}/{st} adj_traj[-1]")
        last_it = last_adj.get("iter")
        C.require(E.is_exact_int(last_it) and 0 <= last_it <= expected_max_iters, f"{deck_name}/{st} invalid last_iter")
        C.require(
            E.is_exact_int(last_adj.get("fwd_evals")) and E.is_exact_int(last_adj.get("bwd_evals")),
            f"{deck_name}/{st} non-int terminal trace counters",
        )
        d_fwd = adj_fwd - int(last_adj["fwd_evals"])
        d_bwd = adj_bwd - int(last_adj["bwd_evals"])

        # Reconcile L-BFGS reset_iters (run_inversion.py:210-216): each reset consumes (7,1) and skips traj append.
        reset_iters = adj_meta.get("reset_iters", [])
        C.require(isinstance(reset_iters, list), f"{deck_name}/{st} non-list reset_iters")
        if "lbfgs_resets" in adj_meta:
            C.require(
                E.is_exact_int(adj_meta["lbfgs_resets"]) and adj_meta["lbfgs_resets"] == len(reset_iters),
                f"{deck_name}/{st} lbfgs_resets != len(reset_iters)",
            )
        prev_r = 1
        for r_it in reset_iters:
            C.require(
                E.is_exact_int(r_it) and prev_r < r_it <= expected_max_iters,
                f"{deck_name}/{st} invalid reset_iters entry {r_it!r}",
            )
            prev_r = r_it

        C.require(adj_traj[0].get("iter") == 0, f"{deck_name}/{st} adj_traj[0] iter != 0")
        C.require(
            adj_traj[0].get("fwd_evals") == 1 and adj_traj[0].get("bwd_evals") == 1,
            f"{deck_name}/{st} adj_traj[0] counters must be (1, 1)",
        )
        traj_pos_iters = []
        prev_t_it = 0
        prev_t_fwd = 1
        prev_t_bwd = 1
        for row in adj_traj[1:]:
            E.require_dict(row, exact=False, what=f"{deck_name}/{st} adj_traj row")
            r_it = row.get("iter")
            rfwd_r = row.get("fwd_evals")
            rbwd_r = row.get("bwd_evals")
            C.require(
                E.is_exact_int(r_it) and prev_t_it < r_it <= expected_max_iters,
                f"{deck_name}/{st} invalid adj_traj iter {r_it!r}",
            )
            C.require(
                E.is_exact_int(rfwd_r) and E.is_exact_int(rbwd_r),
                f"{deck_name}/{st} non-int adj_traj counters at iter {r_it}",
            )
            k_res_between = sum(1 for rv in reset_iters if prev_t_it < rv < r_it)
            C.require(
                rfwd_r - prev_t_fwd >= 7 * k_res_between + 1 and rbwd_r - prev_t_bwd >= k_res_between + 1,
                f"{deck_name}/{st} adj_traj iter {r_it} counter jump ({rfwd_r - prev_t_fwd},{rbwd_r - prev_t_bwd}) "
                f"too small for {k_res_between} reset(s) + accepted iter",
            )
            if not is_legacy_tuple:
                # run_inversion.py:163-216. Remove skipped resets before charging
                # the accepted trial. A best-so-far can cost all six halvings.
                alpha = row.get("alpha")
                delta = (rfwd_r - prev_t_fwd - 7 * k_res_between,
                         rbwd_r - prev_t_bwd - k_res_between)
                C.require(E.is_exact_num(alpha) and (
                    (alpha == 1 and delta in ((1, 1), (7, 1))) or
                    any(alpha == 2.**-k and delta in ((k+2, 2), (8, 2)) for k in range(1, 7))),
                    f"{deck_name}/{st} X2 iter {r_it} alpha={alpha!r} incompatible with {delta}")
            traj_pos_iters.append(r_it)
            prev_t_it = r_it
            prev_t_fwd = rfwd_r
            prev_t_bwd = rbwd_r

        traj_set = set(traj_pos_iters)
        reset_set = set(reset_iters)
        C.require(traj_set.isdisjoint(reset_set), f"{deck_name}/{st} reset_iters overlaps accepted trajectory iters")
        max_executed = max(last_it, max(reset_iters, default=0))
        C.require(
            (traj_set | reset_set) == set(range(1, max_executed + 1)),
            f"{deck_name}/{st} unexplained gap in adjoint iterations: traj={traj_pos_iters}, resets={reset_iters}",
        )
        # s_hist can only be non-empty before reset r if >= 1 accepted iter occurred between prev_reset and r.
        prev_bound = 0
        for r_it in reset_iters:
            C.require(
                any(prev_bound < t_it < r_it for t_it in traj_pos_iters),
                f"{deck_name}/{st} illegal L-BFGS reset at iter {r_it} with empty s_hist",
            )
            prev_bound = r_it
        tail_resets = [r_it for r_it in reset_iters if r_it > last_it]
        n_tail = len(tail_resets)

        if stop_reason == "max_iters":
            C.require(
                max_executed == expected_max_iters,
                f"{deck_name}/{st} truncated adjoint trace for stop_reason='max_iters': "
                f"len={len(adj_traj)}, last_iter={last_it}, max_executed={max_executed}, expected={expected_max_iters}",
            )
            exp_df, exp_db = 7 * n_tail, n_tail
            C.require(
                (d_fwd, d_bwd) == (exp_df, exp_db),
                f"{deck_name}/{st} terminal trace counters ({last_adj['fwd_evals']},{last_adj['bwd_evals']}) "
                f"+ tail_resets={n_tail} != run counters ({adj_fwd},{adj_bwd})",
            )
        elif stop_reason == "hs_rmse_converged":
            C.require(
                E.is_exact_num(last_adj.get("hs_rmse_m")) and float(last_adj["hs_rmse_m"]) <= 0.0025 + 1.0e-12,
                f"{deck_name}/{st} hs_rmse_converged stop_reason inconsistent with terminal hs_rmse",
            )
            C.require(
                n_tail == 0 and d_fwd == 0 and d_bwd == 0,
                f"{deck_name}/{st} terminal trace counters ({last_adj['fwd_evals']},{last_adj['bwd_evals']}) "
                f"!= run counters ({adj_fwd},{adj_bwd})",
            )
        elif stop_reason == "no_descent_direction":
            # run_inversion.py:129-138 exits BEFORE any VAL_GRAD or FWD call in iteration max_executed + 1 <= max_iters.
            C.require(
                max_executed < expected_max_iters,
                f"{deck_name}/{st} early stop 'no_descent_direction' impossible at last_iter={last_it} "
                f"(max_executed={max_executed} == max_iters={expected_max_iters})",
            )
            exp_df, exp_db = 7 * n_tail, n_tail
            C.require(
                (d_fwd, d_bwd) == (exp_df, exp_db),
                f"{deck_name}/{st} 'no_descent_direction' precedes evaluation so extra evals ({d_fwd},{d_bwd}) "
                f"must equal tail_resets block ({exp_df},{exp_db})",
            )
        elif stop_reason == "line_search_exhausted":
            # run_inversion.py:147-218 spends exactly (7,1) in final exhausted iter max_executed + 1 <= max_iters.
            C.require(
                max_executed < expected_max_iters,
                f"{deck_name}/{st} early stop 'line_search_exhausted' impossible at last_iter={last_it} "
                f"(max_executed={max_executed} == max_iters={expected_max_iters})",
            )
            exp_df, exp_db = 7 * (n_tail + 1), n_tail + 1
            C.require(
                (d_fwd, d_bwd) == (exp_df, exp_db),
                f"{deck_name}/{st} 'line_search_exhausted' extra evals ({d_fwd},{d_bwd}) "
                f"!= expected ({exp_df},{exp_db}) for tail_resets={n_tail}",
            )

        C.require(
            E.is_exact_num(adj_meta.get("final_data_loss"))
            and abs(float(adj_meta["final_data_loss"]) - float(last_adj["data_loss"]))
            <= 1.0e-12 * max(1.0, float(last_adj["data_loss"])),
            f"{deck_name}/{st} final_data_loss != terminal trajectory data_loss",
        )
        min_adj_tot = min(float(r["total_loss"]) for r in adj_traj)
        C.require(
            E.is_exact_num(adj_meta.get("best_total_loss"))
            and abs(float(adj_meta["best_total_loss"]) - min_adj_tot) <= 1.0e-12 * max(1.0, min_adj_tot),
            f"{deck_name}/{st} best_total_loss {adj_meta.get('best_total_loss')} != min(traj) {min_adj_tot}",
        )

        # FD trace & matched vs extended consistency
        if not is_legacy_tuple:
            step = fd_meta.get("fd_step_h")
            C.require(E.is_exact_num(step) and abs(step - 0.05) <= 1.e-12
                      and E.is_exact_int(fd_meta.get("max_fd_steps")) and fd_meta["max_fd_steps"] == 2,
                      f"{deck_name}/{st} X1 requires fd_step_h=0.05 and max_fd_steps=2")
        expected_fd_steps = fd_meta.get("max_fd_steps", 2)
        C.require(E.is_exact_int(expected_fd_steps) and expected_fd_steps >= 1, f"{deck_name}/{st} bad max_fd_steps")
        last_fd = E.require_dict(fd_traj[-1], exact=False, what=f"{deck_name}/{st} fd_traj[-1]")
        C.require(
            last_fd.get("iter") == expected_fd_steps and len(fd_traj) == expected_fd_steps + 1,
            f"{deck_name}/{st} incomplete FD trace: len={len(fd_traj)}, last_iter={last_fd.get('iter')}",
        )
        C.require(last_fd.get("fwd_evals") == fd_fwd, f"{deck_name}/{st} FD terminal fwd_evals mismatch")
        s1_end = fd_traj[1].get("fwd_evals")
        C.require(
            E.is_exact_int(s1_end) and (1 + basis_dim + 1) <= s1_end <= (1 + basis_dim + 4),
            f"{deck_name}/{st} invalid FD step-1 terminal fwd_evals: {s1_end}",
        )

        fe_best_tot = fe_meta.get("best_total_loss")
        fw_best_tot = fd_meta.get("best_total_loss")
        C.require(
            E.is_exact_num(fe_best_tot) and E.is_exact_num(fw_best_tot),
            f"{deck_name}/{st} non-numeric FD best_total_loss",
        )
        C.require(
            float(fw_best_tot) <= float(fe_best_tot) + 1.0e-12
            and float(fe_best_tot) <= float(fd_traj[0]["total_loss"]) + 1.0e-12,
            f"{deck_name}/{st} FD best_total_loss monotonicity violated",
        )
        for row in fd_traj:
            if int(row["fwd_evals"]) <= fe_fwd:
                C.require(
                    float(fe_best_tot) <= float(row["total_loss"]) + 1.0e-12,
                    f"{deck_name}/{st} fd_eval_matched missed better trace iterate",
                )
        if fe_fwd == fd_fwd:
            C.require(
                E.exact_equal(fe_meta["z"], fd_meta["z_final"])
                and abs(float(fe_best_tot) - float(fw_best_tot)) <= 1.0e-12 * max(1.0, float(fw_best_tot)),
                f"{deck_name}/{st} fe_fwd == fd_fwd ({fe_fwd}) but matched and extended vectors/losses differ",
            )
        if float(fe_best_tot) < float(fd_traj[0]["total_loss"]) - 1.0e-12:
            C.require(
                not np.allclose(np.asarray(fe_meta["z"], dtype=np.float64), np.asarray(z_start, dtype=np.float64), atol=1.0e-12, rtol=0.0),
                f"{deck_name}/{st} fd_eval_matched claims lower loss than start but z == z_start",
            )

        # A2: Single-coordinate probe reachability bound for ALL runs (incl. legacy) when fe_fwd <= 1 + d
        fd_h_val = float(fd_meta["fd_step_h"])
        if fe_fwd <= 1 + basis_dim:
            z0_arr = np.asarray(z_start, dtype=np.float64)
            zfe_arr = np.asarray(fe_meta["z"], dtype=np.float64)
            dz_fe = zfe_arr - z0_arr
            nz = [j for j in range(basis_dim) if abs(float(dz_fe[j])) > 1.0e-12]
            C.require(
                len(nz) <= 1,
                f"{deck_name}/{st} impossible multi-coordinate matched FD vector ({len(nz)} coords changed) "
                f"at fe_fwd={fe_fwd} <= 1 + d ({1 + basis_dim})",
            )
            if len(nz) == 1:
                j_probe = nz[0]
                C.require(
                    0 <= j_probe < fe_fwd - 1,
                    f"{deck_name}/{st} matched FD changed unprobed coord {j_probe} at fe_fwd={fe_fwd} "
                    f"(only coords 0..{fe_fwd - 2} probed)",
                )
                exp_step = fd_h_val if (float(z0_arr[j_probe]) + fd_h_val <= C.Z_BOX_LIMIT) else -fd_h_val
                C.require(
                    abs(float(dz_fe[j_probe]) - exp_step) <= 1.0e-12,
                    f"{deck_name}/{st} matched FD probe step {float(dz_fe[j_probe]):.6g} != expected {exp_step:.6g} on coord {j_probe}",
                )

        # A2: Non-legacy FD runs MUST provide full ordered eval_log verified by exact FD geometry replay + loss pin!
        # Legacy bfb8300e (no eval_log) enforces the step-1 geometric reachability bound when 1 + d < fe_fwd <= s1_end + d.
        if "eval_log" in fd_meta or not is_legacy_tuple:
            verify_fd_eval_log(deck_name, st, z_start, fd_meta, fe_meta, fd_traj, geom, lam, eval_loss_fn)
        elif fe_fwd > 1 + basis_dim and fe_fwd <= s1_end + basis_dim:
            phi = geom["phi_mcgrd"]
            z0_arr = np.asarray(z_start, dtype=np.float64)
            zfe_arr = np.asarray(fe_meta["z"], dtype=np.float64)
            min_step1_db = float(np.max(np.abs(phi @ (zfe_arr - z0_arr))))
            n_step2_probed = min(basis_dim, max(0, fe_fwd - s1_end))
            for j in range(n_step2_probed):
                for sgn in (1.0, -1.0):
                    zb = zfe_arr.copy()
                    zb[j] -= sgn * fd_h_val
                    min_step1_db = min(min_step1_db, float(np.max(np.abs(phi @ (zb - z0_arr)))))
            C.require(
                min_step1_db <= THRESH_FD_STEP1_MAX_DB_M,
                f"{deck_name}/{st} matched FD vector exceeds step-1 geometric depth-step reachability "
                f"({min_step1_db:.4f}m > {THRESH_FD_STEP1_MAX_DB_M:.4f}m) at fe_fwd={fe_fwd} <= s1_end+d ({s1_end + basis_dim})",
            )

    neg = E.require_dict(f_deck.get("negative_control"), exact=False, what=f"{deck_name}.negative_control")
    l0 = neg.get("loss_initial")
    lp = neg.get("loss_wrong_sign_ascent")
    lm = neg.get("loss_right_sign_descent")
    C.require(E.is_exact_num(l0) and float(l0) > 0.0, f"{deck_name} invalid neg loss_initial: {l0}")
    C.require(E.is_exact_num(lp) and float(lp) > 0.0, f"{deck_name} invalid neg loss_wrong_sign_ascent: {lp}")
    C.require(E.is_exact_num(lm) and float(lm) >= 0.0, f"{deck_name} invalid neg loss_right_sign_descent: {lm}")
    C.require(E.is_exact_bool(neg.get("wrong_sign_increased_loss")), f"{deck_name} non-bool wrong_sign flag")
    C.require(E.is_exact_bool(neg.get("right_sign_decreased_loss")), f"{deck_name} non-bool right_sign flag")
    C.require(E.is_exact_bool(neg.get("passed")), f"{deck_name} non-bool neg passed flag")
    wrong_inc = float(lp) > float(l0)
    right_dec = float(lm) < float(l0)
    C.require(
        neg["wrong_sign_increased_loss"] is wrong_inc
        and neg["right_sign_decreased_loss"] is right_dec
        and neg["passed"] is (wrong_inc and right_dec),
        f"{deck_name} inconsistent negative_control boolean flags vs numeric losses",
    )


def validate_and_score_deck(
    deck_name,
    s_deck,
    f_deck,
    meta,
    cold,
    verbose=True,
    lam=C.TIKHONOV_LAMBDA,
    is_legacy_tuple=False,
    geom=None,
    eval_loss_fn=None,
):
    """Enforce all A1/A2 invariants (mode, budgets, trajectories, control, correspondence, FD advantage) and score deck."""
    validate_finalists_structure(
        deck_name,
        s_deck,
        f_deck,
        meta,
        lam=lam,
        is_legacy_tuple=is_legacy_tuple,
        geom=geom,
        eval_loss_fn=eval_loss_fn,
    )
    expected_mode = C.DECK_MODES[deck_name]
    C.require(s_deck.get("mode") == expected_mode, f"sealed mode mismatch on {deck_name}: {s_deck.get('mode')}")
    is_wind_quad = int(meta["iquad"]) == 2 and int(meta["iwind"]) != 0
    if is_wind_quad:
        C.require(expected_mode != "discrete", "invalid expected mode for wind+quad deck")

    basis_dim = int(s_deck["basis_dim"])
    adj_dict = E.require_dict(f_deck.get("adjoint"), exact=False, what=f"{deck_name}.adjoint")
    fd_dict = E.require_dict(f_deck.get("fd_baseline"), exact=False, what=f"{deck_name}.fd_baseline")
    C.require(set(adj_dict.keys()) == set(C.START_NAMES), f"{deck_name} missing adjoint starts")
    C.require(set(fd_dict.keys()) == set(C.START_NAMES), f"{deck_name} missing fd_baseline starts")

    deck_starts_out = {}
    finalist_modes_verified = {}
    finalist_vectors = {}
    n_adj_pass = 0
    n_fd_eval_pass = 0
    n_fd_ext_pass = 0
    n_adj_beats_fd_eval = 0
    n_adj_beats_fd_ext = 0
    max_g4_deck = 0.0
    total_nf_deck = 0
    total_guards_deck = 0

    for st in C.START_NAMES:
        c0 = cold[st]["initial"]
        ca = cold[st]["adjoint"]
        cfe = cold[st]["fd_eval_matched"]
        cfw = cold[st]["extended_2step_fd"]
        adj_meta = E.require_dict(adj_dict[st], exact=False, what=f"{deck_name}.adjoint.{st}")
        fd_meta = E.require_dict(fd_dict[st], exact=False, what=f"{deck_name}.fd_baseline.{st}")
        fe_meta = E.require_dict(fd_meta.get("eval_matched"), exact=False, what=f"{deck_name}.fd_baseline.{st}.eval_matched")

        # A2-(v): Validate mode & identity recorded in finalists.json itself
        adj_mode = adj_meta.get("mode")
        C.require(adj_meta.get("method") == "adjoint_lbfgs", f"{deck_name}/{st} bad adjoint method")
        C.require(adj_meta.get("deck") == deck_name and adj_meta.get("start") == st, f"{deck_name}/{st} adj id mismatch")
        if is_wind_quad:
            C.require(adj_mode != "discrete", f"SWG_ADJ_E_UNSTABLE: wind finalist {deck_name}/{st} labeled discrete")
        C.require(adj_mode == expected_mode, f"{deck_name}/{st} finalist mode {adj_mode!r} != {expected_mode!r}")
        finalist_modes_verified[st] = adj_mode

        C.require(fd_meta.get("method") == "forward_fd_lbfgs", f"{deck_name}/{st} bad fd method")
        C.require(fd_meta.get("deck") == deck_name and fd_meta.get("start") == st, f"{deck_name}/{st} fd id mismatch")

        validate_z_vector(adj_meta.get("z_final"), basis_dim, f"{deck_name}/{st}/adj.z_final")
        validate_z_vector(fe_meta.get("z"), basis_dim, f"{deck_name}/{st}/fd_eval.z")
        validate_z_vector(fd_meta.get("z_final"), basis_dim, f"{deck_name}/{st}/fd_ext.z_final")
        finalist_vectors[st] = {
            "adjoint": adj_meta["z_final"],
            "fd_eval_matched": fe_meta["z"],
            "extended_2step_fd": fd_meta["z_final"],
        }

        # A2-(ii): Strict equal forward-evaluation budget & positive wall/step invariants
        adj_fwd = adj_meta.get("fwd_evals")
        adj_bwd = adj_meta.get("bwd_evals")
        fe_fwd = fe_meta.get("fwd_evals")
        fd_fwd = fd_meta.get("fwd_evals")
        fd_budget = fd_meta.get("adj_fwd_budget")
        fd_h = fd_meta.get("fd_step_h")
        adj_wall = adj_meta.get("wall_s")
        fe_wall = fe_meta.get("wall_s")
        fd_wall = fd_meta.get("wall_s")

        C.require(E.is_exact_int(adj_fwd) and adj_fwd >= 2, f"{deck_name}/{st} invalid adj fwd_evals: {adj_fwd}")
        C.require(
            E.is_exact_int(adj_bwd) and adj_bwd >= 2 and adj_bwd <= adj_fwd,
            f"{deck_name}/{st} invalid adj bwd_evals: {adj_bwd} (fwd={adj_fwd})",
        )
        C.require(
            E.is_exact_int(fe_fwd) and fe_fwd == adj_fwd,
            f"{deck_name}/{st} unequal fd_eval_matched budget: {fe_fwd} != {adj_fwd}",
        )
        C.require(
            E.is_exact_int(fd_budget) and fd_budget == adj_fwd,
            f"{deck_name}/{st} fd adj_fwd_budget mismatch: {fd_budget} != {adj_fwd}",
        )
        C.require(E.is_exact_int(fd_fwd) and fd_fwd >= fe_fwd, f"{deck_name}/{st} invalid fd fwd_evals: {fd_fwd}")
        C.require(E.is_exact_num(fd_h) and float(fd_h) > 0.0, f"{deck_name}/{st} invalid fd_step_h: {fd_h}")
        C.require(E.is_exact_num(adj_wall) and float(adj_wall) > 0.0, f"{deck_name}/{st} invalid adj wall_s")
        C.require(E.is_exact_num(fe_wall) and float(fe_wall) > 0.0, f"{deck_name}/{st} invalid fe wall_s")
        C.require(E.is_exact_num(fd_wall) and float(fd_wall) > 0.0, f"{deck_name}/{st} invalid fd wall_s")

        # A2-(iii): Non-empty, monotone trajectories & consistent G4/guard telemetry
        adj_traj = adj_meta.get("trajectory")
        fd_traj = fd_meta.get("trajectory")
        C.require(isinstance(adj_traj, list) and len(adj_traj) >= 2, f"{deck_name}/{st} empty/short adjoint trajectory")
        C.require(isinstance(fd_traj, list) and len(fd_traj) >= 2, f"{deck_name}/{st} empty/short fd trajectory")

        prev_it = -1
        prev_fwd = 0
        prev_bwd = 0
        traj_max_g4 = 0.0
        traj_nf = 0
        traj_guards = 0
        for row in adj_traj:
            E.require_dict(row, exact=False, what=f"{deck_name}/{st} adj_traj row")
            it = row.get("iter")
            rfwd = row.get("fwd_evals")
            rbwd = row.get("bwd_evals")
            C.require(E.is_exact_int(it) and it > prev_it, f"{deck_name}/{st} non-increasing adj iter")
            C.require(E.is_exact_int(rfwd) and rfwd >= prev_fwd and rfwd <= adj_fwd, f"{deck_name}/{st} bad traj fwd")
            C.require(E.is_exact_int(rbwd) and rbwd >= prev_bwd and rbwd <= adj_bwd, f"{deck_name}/{st} bad traj bwd")
            for k_num in ("data_loss", "total_loss", "hs_rmse_m", "g4_ratio", "wall_s"):
                v = row.get(k_num)
                C.require(E.is_exact_num(v) and math.isfinite(float(v)) and float(v) >= 0.0, f"{deck_name}/{st} bad {k_num}")
            C.require(float(row["data_loss"]) > 0.0, f"{deck_name}/{st} nonpositive traj data_loss")
            C.require(float(row["g4_ratio"]) <= 1.0e6, f"{deck_name}/{st} traj g4_ratio > 1e6")
            C.require(E.is_exact_int(row.get("n_delta_nonfinite")) and row["n_delta_nonfinite"] == 0, f"{deck_name}/{st} traj nf")
            C.require(E.is_exact_int(row.get("guards")) and row["guards"] == 0, f"{deck_name}/{st} traj guards")
            traj_max_g4 = max(traj_max_g4, float(row["g4_ratio"]))
            traj_nf += int(row["n_delta_nonfinite"])
            traj_guards += int(row["guards"])
            prev_it, prev_fwd, prev_bwd = it, rfwd, rbwd
        C.require(adj_traj[0]["iter"] == 0 and adj_traj[-1]["bwd_evals"] >= 2, f"{deck_name}/{st} incomplete adj trace")

        fd_prev_it = -1
        fd_prev_fwd = 0
        for row in fd_traj:
            E.require_dict(row, exact=False, what=f"{deck_name}/{st} fd_traj row")
            it = row.get("iter")
            rfwd = row.get("fwd_evals")
            C.require(E.is_exact_int(it) and it > fd_prev_it, f"{deck_name}/{st} non-increasing fd iter")
            C.require(E.is_exact_int(rfwd) and rfwd >= fd_prev_fwd and rfwd <= fd_fwd, f"{deck_name}/{st} bad fd traj fwd")
            C.require(E.is_exact_num(row.get("data_loss")) and float(row["data_loss"]) > 0.0, f"{deck_name}/{st} bad fd loss")
            fd_prev_it, fd_prev_fwd = it, rfwd
        C.require(fd_traj[0]["iter"] == 0 and fd_traj[-1]["fwd_evals"] == fd_fwd, f"{deck_name}/{st} incomplete fd trace")

        # Defense-in-depth A1/A2 correspondence between recorded losses and cold-verified SWAN evaluations
        adj_l0 = float(adj_traj[0]["data_loss"])
        fd_l0 = float(fd_traj[0]["data_loss"])
        C.require(
            abs(adj_l0 - fd_l0) <= 1.0e-12 * max(1.0, adj_l0),
            f"{deck_name}/{st} adj vs fd initial data_loss mismatch: {adj_l0} vs {fd_l0}",
        )
        adj_hs0 = float(adj_traj[0]["hs_rmse_m"])
        C.require(
            abs(adj_hs0 - float(c0["fit_hs_rmse_m"])) <= THRESH_INIT_HS_CONSISTENCY_M,
            f"{deck_name}/{st} initial HS RMSE inconsistency ({adj_hs0} vs cold {c0['fit_hs_rmse_m']}); possible start/obs tampering",
        )
        z_start = s_deck["starts"][st]["z"]
        cold_init_tot = 0.5 * (float(c0["fit_hs_rmse_m"]) ** 2) + tikhonov_reg(z_start, lam)
        k_opt = int(s_deck["k_forced_opt"])
        for tag_c, z_c, cl_tot, cl_hs, cold_c, init_tot_c in (
            ("adjoint", adj_meta["z_final"], float(adj_meta["best_total_loss"]), float(adj_meta["best_hs_rmse_m"]), ca, float(adj_traj[0]["total_loss"])),
            ("fd_eval_matched", fe_meta["z"], float(fe_meta["best_total_loss"]), float(fe_meta["best_hs_rmse_m"]), cfe, float(fd_traj[0]["total_loss"])),
            ("extended_2step_fd", fd_meta["z_final"], float(fd_meta["best_total_loss"]), float(fd_meta["best_hs_rmse_m"]), cfw, float(fd_traj[0]["total_loss"])),
        ):
            cold_hs_c = float(cold_c["fit_hs_rmse_m"])
            cold_tot_c = 0.5 * (cold_hs_c ** 2) + tikhonov_reg(z_c, lam)
            C.require(
                abs(cold_hs_c - cl_hs) <= THRESH_CAND_HS_CONSISTENCY_M,
                f"{deck_name}/{st}/{tag_c} selected vector fit HS {cold_hs_c:.6f}m != claimed {cl_hs:.6f}m",
            )
            all_k_match = all(int(cold_c["states"][s]["k_stop_natural"]) == k_opt for s in C.FIT_STATE_NAMES)
            tot_tol = 1.0e-10 if all_k_match else THRESH_CAND_TOT_NATURAL_M2
            C.require(
                abs(cold_tot_c - cl_tot) <= tot_tol,
                f"{deck_name}/{st}/{tag_c} selected vector total loss {cold_tot_c:.6e} != claimed {cl_tot:.6e} (tol={tot_tol:.1e})",
            )
            if cl_tot < init_tot_c - 1.0e-12:
                C.require(
                    cold_tot_c < cold_init_tot,
                    f"{deck_name}/{st}/{tag_c} claimed improvement over start but cold_tot {cold_tot_c:.6e} >= cold_init_tot {cold_init_tot:.6e}",
                )

        # G4 / guard summary consistency
        meta_g4 = adj_meta.get("max_g4_ratio")
        meta_nf = adj_meta.get("total_n_delta_nonfinite")
        meta_guards = adj_meta.get("total_guards")
        C.require(E.is_exact_num(meta_g4) and float(meta_g4) >= traj_max_g4 - 1.0e-12, f"{deck_name}/{st} max_g4 mismatch")
        C.require(E.is_exact_int(meta_nf) and meta_nf == traj_nf == 0, f"{deck_name}/{st} nonzero n_delta_nonfinite")
        C.require(E.is_exact_int(meta_guards) and meta_guards == traj_guards == 0, f"{deck_name}/{st} nonzero guards")
        max_g4_deck = max(max_g4_deck, float(meta_g4))
        total_nf_deck += int(meta_nf)
        total_guards_deck += int(meta_guards)

        C.require(ca["host_parity_bit_diffs"] == 0, f"{deck_name}/{st} missing/nonzero host parity bit diffs")

        def score_against_init(cand):
            d_drop = pct_drop(c0["depth_rmse_m"], cand["depth_rmse_m"])
            f_drop = pct_drop(c0["fit_hs_rmse_m"], cand["fit_hs_rmse_m"])
            h_drop = pct_drop(c0["held_out_hs_rmse_m"], cand["held_out_hs_rmse_m"])
            h_mat_drop = pct_drop(c0["held_out_hs_mat_rmse_m"], cand["held_out_hs_mat_rmse_m"])
            passed = (
                d_drop >= THRESH_DEPTH_RMSE_DROP_PCT
                and cand["crest_err_cells"] <= THRESH_CREST_ERR_CELLS
                and h_drop >= THRESH_HELD_OUT_HS_DROP_PCT
            )
            return {
                "depth_rmse_m": cand["depth_rmse_m"],
                "depth_rmse_drop_pct": d_drop,
                "crest_xy": cand["crest_xy"],
                "crest_err_cells": cand["crest_err_cells"],
                "shoal_centroid_err_cells": cand["shoal_centroid_err_cells"],
                "fit_hs_rmse_m": cand["fit_hs_rmse_m"],
                "fit_hs_rmse_drop_pct": f_drop,
                "held_out_hs_rmse_m": cand["held_out_hs_rmse_m"],
                "held_out_hs_rmse_drop_pct": h_drop,
                "held_out_hs_mat_rmse_m": cand["held_out_hs_mat_rmse_m"],
                "held_out_hs_mat_rmse_drop_pct": h_mat_drop,
                "host_parity_bit_diffs": cand["host_parity_bit_diffs"],
                "k_stop_natural": {k: v["k_stop_natural"] for k, v in cand["states"].items()},
                "passed_g5_start": bool(passed),
            }

        sc_adj = score_against_init(ca)
        sc_fe = score_against_init(cfe)
        sc_fw = score_against_init(cfw)

        if sc_adj["passed_g5_start"] is True:
            n_adj_pass += 1
        if sc_fe["passed_g5_start"] is True:
            n_fd_eval_pass += 1
        if sc_fw["passed_g5_start"] is True:
            n_fd_ext_pass += 1

        # A2-(i): Decisive advantage on the exact same start
        beats_fe = (
            sc_adj["passed_g5_start"] is True
            and float(sc_adj["depth_rmse_m"]) < THRESH_FD_RESIDUAL_RATIO * float(sc_fe["depth_rmse_m"])
            and float(sc_adj["held_out_hs_rmse_m"]) < THRESH_FD_RESIDUAL_RATIO * float(sc_fe["held_out_hs_rmse_m"])
        )
        beats_fw = (
            float(sc_adj["depth_rmse_m"]) < float(sc_fw["depth_rmse_m"])
            and float(sc_adj["held_out_hs_rmse_m"]) < float(sc_fw["held_out_hs_rmse_m"])
        )
        if beats_fe:
            n_adj_beats_fd_eval += 1
        if beats_fw:
            n_adj_beats_fd_ext += 1

        deck_starts_out[st] = {
            "label": s_deck["starts"][st]["label"],
            "initial": {
                "depth_rmse_m": c0["depth_rmse_m"],
                "crest_xy": c0["crest_xy"],
                "crest_err_cells": c0["crest_err_cells"],
                "fit_hs_rmse_m": c0["fit_hs_rmse_m"],
                "held_out_hs_rmse_m": c0["held_out_hs_rmse_m"],
            },
            "adjoint": {
                **sc_adj,
                "mode": adj_mode,
                "z_final": adj_meta["z_final"],
                "fwd_evals": adj_fwd,
                "bwd_evals": adj_bwd,
                "wall_s": float(adj_wall),
                "line_search_max_trials": 7,
                "max_g4_ratio": float(meta_g4),
                "n_delta_nonfinite": int(meta_nf),
                "guards": int(meta_guards),
                "stop_reason": adj_meta["stop_reason"],
                "decisively_beats_fd_eval_matched": bool(beats_fe),
                "beats_extended_2step_fd": bool(beats_fw),
            },
            "fd_eval_matched": {
                **sc_fe,
                "fd_step_h": float(fd_h),
                "z_final": fe_meta["z"],
                "fwd_evals": fe_fwd,
                "wall_s": float(fe_wall),
                "fwd_ratio_vs_adjoint": float(fe_fwd) / float(adj_fwd),
                "wall_ratio_vs_adjoint": float(fe_wall) / float(adj_wall),
                "residual_depth_rmse_ratio_vs_adjoint": float(sc_fe["depth_rmse_m"]) / float(sc_adj["depth_rmse_m"]),
                "residual_held_out_hs_ratio_vs_adjoint": (
                    float(sc_fe["held_out_hs_rmse_m"]) / float(sc_adj["held_out_hs_rmse_m"])
                ),
            },
            "extended_2step_fd": {
                **sc_fw,
                "fd_step_h": float(fd_h),
                "z_final": fd_meta["z_final"],
                "fwd_evals": fd_fwd,
                "wall_s": float(fd_wall),
                "line_search_max_trials": 4,
                "fwd_ratio_vs_adjoint": float(fd_fwd) / float(adj_fwd),
                "wall_ratio_vs_adjoint": float(fd_wall) / float(adj_wall),
                "residual_depth_rmse_ratio_vs_adjoint": float(sc_fw["depth_rmse_m"]) / float(sc_adj["depth_rmse_m"]),
                "residual_held_out_hs_ratio_vs_adjoint": (
                    float(sc_fw["held_out_hs_rmse_m"]) / float(sc_adj["held_out_hs_rmse_m"])
                ),
                "note": (
                    "2 complete one-sided Forward-FD L-BFGS steps (h=0.05, 35-36 fwd evals, "
                    "up to 4 backtracking trials vs 7 for adjoint; step 3 requires >=52 fwd evals)"
                ),
            },
        }

        if verbose:
            print(
                f"COLD {deck_name}/{st} ({s_deck['starts'][st]['label']}):\n"
                f"  ADJ ({adj_mode}, fwd={adj_fwd}, bwd={adj_bwd}, {float(adj_wall):.0f}s): "
                f"dep_drop={sc_adj['depth_rmse_drop_pct']:.1f}%, crest_err={sc_adj['crest_err_cells']:.2f}c, "
                f"held_drop={sc_adj['held_out_hs_rmse_drop_pct']:.1f}% (mat={sc_adj['held_out_hs_mat_rmse_drop_pct']:.1f}%) "
                f"-> {'PASS' if sc_adj['passed_g5_start'] else 'FAIL'}\n"
                f"  FD-eval (h={float(fd_h):.2f}, fwd={fe_fwd}): "
                f"dep_drop={sc_fe['depth_rmse_drop_pct']:.1f}%, crest_err={sc_fe['crest_err_cells']:.2f}c, "
                f"held_drop={sc_fe['held_out_hs_rmse_drop_pct']:.1f}%\n"
                f"  FD-ext2 (h={float(fd_h):.2f}, fwd={fd_fwd}, {float(fd_wall):.0f}s, "
                f"wall={float(fd_wall)/float(adj_wall):.2f}x): "
                f"dep_drop={sc_fw['depth_rmse_drop_pct']:.1f}%, crest_err={sc_fw['crest_err_cells']:.2f}c, "
                f"held_drop={sc_fw['held_out_hs_rmse_drop_pct']:.1f}%",
                flush=True,
            )

    # A2-(iv): Recompute wrong-sign negative control directly from numeric losses (never trust boolean flags)
    neg = E.require_dict(f_deck.get("negative_control"), exact=False, what=f"{deck_name}.negative_control")
    l0 = neg.get("loss_initial")
    lp = neg.get("loss_wrong_sign_ascent")
    lm = neg.get("loss_right_sign_descent")
    C.require(E.is_exact_num(l0) and float(l0) > 0.0, f"{deck_name} invalid neg loss_initial: {l0}")
    C.require(E.is_exact_num(lp) and float(lp) > 0.0, f"{deck_name} invalid neg loss_wrong_sign_ascent: {lp}")
    C.require(E.is_exact_num(lm) and float(lm) >= 0.0, f"{deck_name} invalid neg loss_right_sign_descent: {lm}")
    start0_l0 = float(adj_dict["start_0"]["trajectory"][0]["data_loss"])
    C.require(
        abs(float(l0) - start0_l0) <= 1.0e-12 * max(1.0, start0_l0),
        f"{deck_name} neg loss_initial {l0} != start_0 initial loss {start0_l0}",
    )
    wrong_inc = float(lp) > float(l0)
    right_dec = float(lm) < float(l0)
    neg_recomputed_ok = wrong_inc and right_dec
    C.require(E.is_exact_bool(neg.get("wrong_sign_increased_loss")), f"{deck_name} non-bool wrong_sign flag")
    C.require(E.is_exact_bool(neg.get("right_sign_decreased_loss")), f"{deck_name} non-bool right_sign flag")
    C.require(E.is_exact_bool(neg.get("passed")), f"{deck_name} non-bool neg passed flag")
    C.require(
        neg["wrong_sign_increased_loss"] is wrong_inc
        and neg["right_sign_decreased_loss"] is right_dec
        and neg["passed"] is neg_recomputed_ok,
        f"{deck_name} inconsistent negative_control boolean flags vs numeric losses",
    )

    decisive_vs_fd_eval = (n_adj_pass > n_fd_eval_pass) and (n_adj_beats_fd_eval >= THRESH_MIN_STARTS_PASS)
    beats_extended_fd = n_adj_beats_fd_ext >= THRESH_MIN_STARTS_PASS

    deck_pass = (
        n_adj_pass >= THRESH_MIN_STARTS_PASS
        and decisive_vs_fd_eval
        and beats_extended_fd
        and neg_recomputed_ok
        and total_nf_deck == 0
        and total_guards_deck == 0
        and max_g4_deck <= 1.0e6
    )

    deck_out = {
        "mode": expected_mode,
        "finalist_modes_verified": finalist_modes_verified,
        "basis_dim": basis_dim,
        "basis_projection_rel_rmse": s_deck["hidden_reef"]["basis_projection_rel_rmse"],
        "crest_true_xy": s_deck["hidden_reef"]["crest"]["crest_xy"],
        "g5_eval_selfcheck": s_deck["g5_eval_selfcheck"],
        "negative_control": {
            "loss_initial": float(l0),
            "loss_wrong_sign_ascent": float(lp),
            "loss_right_sign_descent": float(lm),
            "wrong_sign_increased_loss": wrong_inc,
            "right_sign_decreased_loss": right_dec,
            "passed": neg_recomputed_ok,
        },
        "adjoint_starts_passed": f"{n_adj_pass}/3",
        "fd_eval_matched_starts_passed": f"{n_fd_eval_pass}/3",
        "extended_2step_fd_starts_passed": f"{n_fd_ext_pass}/3",
        "adjoint_decisively_beats_fd_eval_starts": f"{n_adj_beats_fd_eval}/3",
        "adjoint_beats_extended_2step_fd_starts": f"{n_adj_beats_fd_ext}/3",
        "decisive_fd_advantage_passed": bool(decisive_vs_fd_eval and beats_extended_fd),
        "max_g4_ratio": max_g4_deck,
        "total_n_delta_nonfinite": total_nf_deck,
        "total_guards": total_guards_deck,
        "deck_verdict": "PASS" if deck_pass else "FAIL",
        "starts": deck_starts_out,
    }
    return deck_out, deck_pass, finalist_vectors


def _make_cached_g5_eval_loss_fn(s_deck, geom, work_dir, n_threads, cpu_pin=None):
    """Return a context-managed cached forced-K forward evaluator backed by strict CPU g5_eval."""
    obs_pts = np.array(s_deck["obs_roi_pts"], dtype=np.int32)
    obs_list = [np.array(s_deck["target_observations"][s]["hs_obs_roi"], dtype=np.float64) for s in C.FIT_STATE_NAMES]
    obs_flat = np.concatenate(obs_list)
    fit_caps = [s_deck["baseline_attestation"][s]["capsule_path"] for s in C.FIT_STATE_NAMES]
    dep_base = geom["dep2"]
    phi = geom["phi_mcgrd"]
    cli = C.G5EvalClient(
        s_deck["mode"], int(s_deck["k_forced_opt"]), n_threads, obs_pts, obs_flat, fit_caps, work_dir, cpu_pin=cpu_pin
    )
    cache = {}

    def _eval(_deck_name, z_vec):
        z_arr = np.asarray(z_vec, dtype=np.float64)
        key = tuple(float(v) for v in z_arr)
        if key not in cache:
            r = cli.fwd(dep_base + phi @ z_arr)
            cache[key] = (float(r["loss"]), float(r["hs_rmse"]))
        return cache[key]

    return cli, _eval


def verify_all():
    head_sha, is_dirty = C.git_head_clean()
    C.require(not is_dirty, f"refusing dirty working tree at {head_sha}")
    oracle_sha = C.verify_oracle_pin()
    receipts_dir = C.DATA / "receipts"
    sealed_path = receipts_dir / "sealed_targets.json"
    sha_lock_path = receipts_dir / "sealed_targets.sha256"
    blind_proj_lock_path = receipts_dir / "blind_projection.sha256"
    blind_path = C.DATA / "blind_inputs.json"
    finalists_path = C.DATA / "finalists.json"

    sealed = E.load_strict(sealed_path)
    sealed_sha = E.sha256_file(sealed_path)
    locked_sealed_sha = C.read_sha256_lock(sha_lock_path)

    blind = E.load_strict(blind_path)
    blind_sha = E.sha256_file(blind_path)
    locked_proj_sha = C.read_sha256_lock(blind_proj_lock_path)

    finalists = E.load_strict(finalists_path)
    finalists_sha = E.sha256_file(finalists_path)

    _, blind_proj_sha, is_legacy_tuple = validate_evidence_bindings(
        sealed,
        sealed_sha,
        locked_sealed_sha,
        blind,
        blind_sha,
        locked_proj_sha,
        finalists,
        finalists_sha,
        oracle_sha,
    )

    C.require(
        E.sha256_file(C.HOST_BIN) == sealed["swangpu_sha256"]
        and E.sha256_file(C.EVAL_BIN) == sealed["g5_eval_sha256"],
        "binary SHA mismatch vs sealed_targets.json",
    )

    lam = float(sealed["tikhonov_lambda"])
    cpu_env = os.environ.get("SWG_CPUS", "")
    cpus = E.parse_cpu_list(cpu_env) if cpu_env else [0, 1]
    max_workers = max(1, min(4, len(cpus)))
    cpu_pin = cpu_env if cpu_env else None

    summary = {
        "schema": "swg.g5_lite.summary.v2",
        "git_head": head_sha,
        "git_clean": True,
        "legacy_reviewed_tuple_replay": bool(is_legacy_tuple),
        "oracle_sha256": oracle_sha,
        "sealed_targets_sha256": sealed_sha,
        "blind_inputs_sha256": blind_sha,
        "blind_projection_sha256": blind_proj_sha,
        "finalists_sha256": finalists_sha,
        "swangpu_sha256": E.sha256_file(C.HOST_BIN),
        "g5_eval_sha256": E.sha256_file(C.EVAL_BIN),
        "binding_thresholds": {
            "min_depth_rmse_drop_pct": THRESH_DEPTH_RMSE_DROP_PCT,
            "max_crest_err_cells": THRESH_CREST_ERR_CELLS,
            "min_held_out_hs_rmse_drop_pct": THRESH_HELD_OUT_HS_DROP_PCT,
            "min_starts_pass": f"{THRESH_MIN_STARTS_PASS}/3",
            "max_adjoint_to_fd_eval_residual_ratio": THRESH_FD_RESIDUAL_RATIO,
            "require_strict_equal_fd_eval_budget": True,
            "require_git_clean": True,
        },
        "total_inversion_wall_s": finalists["total_inversion_wall_s"],
        "decks": {},
    }
    trajectories = {
        "schema": "swg.g5_lite.trajectories.v1",
        "sealed_targets_sha256": sealed_sha,
        "blind_projection_sha256": blind_proj_sha,
        "finalists_sha256": finalists_sha,
        "decks": {},
    }

    all_decks_pass = True
    all_finalist_vectors = {}

    with tempfile.TemporaryDirectory(dir=C.DATA) as td_str:
        td = Path(td_str)
        metas = {}
        geoms = {}
        eval_fns = {}

        # Fail fast on structural/mode/budget/trajectory/FD-replay/control violations before running 96 SWAN solves
        for deck_name in C.DECKS:
            s_deck = sealed["decks"][deck_name]
            f_deck = finalists["decks"][deck_name]
            meta = E.load_strict(s_deck["meta_path"])
            geom = C.build_grid_basis(meta, s_deck["basis_spec"])
            metas[deck_name] = meta
            geoms[deck_name] = geom
            needs_eval_pin = (not is_legacy_tuple) or any(
                "eval_log" in f_deck["fd_baseline"][st] for st in C.START_NAMES
            )
            if needs_eval_pin:
                cli, ev_fn = _make_cached_g5_eval_loss_fn(
                    s_deck, geom, td / f"fd_pin_{deck_name}", max_workers, cpu_pin=cpu_pin
                )
                try:
                    validate_finalists_structure(
                        deck_name,
                        s_deck,
                        f_deck,
                        meta,
                        lam=lam,
                        is_legacy_tuple=is_legacy_tuple,
                        geom=geom,
                        eval_loss_fn=ev_fn,
                    )
                finally:
                    cli.close()
                eval_fns[deck_name] = ev_fn
            else:
                validate_finalists_structure(
                    deck_name,
                    s_deck,
                    f_deck,
                    meta,
                    lam=lam,
                    is_legacy_tuple=is_legacy_tuple,
                    geom=geom,
                    eval_loss_fn=None,
                )
                eval_fns[deck_name] = None

        for deck_name in C.DECKS:
            s_deck = sealed["decks"][deck_name]
            f_deck = finalists["decks"][deck_name]
            case = C.ROOT / "tests/cases" / deck_name
            base_bot_2d = np.loadtxt(case / f"{deck_name}.bot", dtype=np.float64)
            meta = metas[deck_name]
            geom = geoms[deck_name]

            jobs = []
            for st in C.START_NAMES:
                z_init = s_deck["starts"][st]["z"]
                z_adj = f_deck["adjoint"][st]["z_final"]
                z_fd_eval = f_deck["fd_baseline"][st]["eval_matched"]["z"]
                z_fd_ext = f_deck["fd_baseline"][st]["z_final"]
                jobs.append((st, "initial", z_init, False))
                jobs.append((st, "adjoint", z_adj, True))
                jobs.append((st, "fd_eval_matched", z_fd_eval, False))
                jobs.append((st, "extended_2step_fd", z_fd_ext, False))

            cold = {st: {} for st in C.START_NAMES}
            with ThreadPoolExecutor(max_workers=max_workers) as ex:
                fut_map = {}
                for st, tag, zv, chk_host in jobs:
                    fut_map[(st, tag)] = ex.submit(
                        evaluate_candidate_cold,
                        deck_name,
                        f"{st}_{tag}",
                        zv,
                        base_bot_2d,
                        geom,
                        meta,
                        s_deck,
                        td,
                        chk_host,
                    )
                for (st, tag), fut in fut_map.items():
                    cold[st][tag] = fut.result()

            deck_out, deck_pass, f_vecs = validate_and_score_deck(
                deck_name,
                s_deck,
                f_deck,
                meta,
                cold,
                verbose=True,
                lam=lam,
                is_legacy_tuple=is_legacy_tuple,
                geom=geom,
                eval_loss_fn=eval_fns[deck_name],
            )
            if not deck_pass:
                all_decks_pass = False
            summary["decks"][deck_name] = deck_out
            all_finalist_vectors[deck_name] = f_vecs
            trajectories["decks"][deck_name] = {
                "mode": deck_out["mode"],
                "adjoint": {st: f_deck["adjoint"][st]["trajectory"] for st in C.START_NAMES},
                "fd_baseline": {st: f_deck["fd_baseline"][st]["trajectory"] for st in C.START_NAMES},
            }

    summary["finalist_vectors_sha256"] = E.sha256_bytes(E.canonical_json_bytes(all_finalist_vectors))
    summary["G5_LITE_VERDICT"] = "PASS" if all_decks_pass else "FAIL"
    summary_path = receipts_dir / "g5_lite_summary.json"
    traj_path = receipts_dir / "g5_lite_trajectories.json"
    summary["trajectories_sha256"] = E.atomic_dump_json(trajectories, traj_path, indent=2)
    summary_sha = E.atomic_dump_json(summary, summary_path, indent=2)
    print(f"G5_LITE_VERDICT={summary['G5_LITE_VERDICT']} summary_sha256={summary_sha}", flush=True)
    if summary["G5_LITE_VERDICT"] != "PASS":
        sys.exit(1)


if __name__ == "__main__":
    verify_all()
