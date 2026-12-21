"""Strictly blind pure-NumPy projected L-BFGS inversion + equal-budget FD baseline.

ANTI-CHEAT BARRIER:
  Reads ONLY $SWG_DATA/diff-g5-lite/blind_inputs.json (NEVER opens sealed_targets.json
  and NEVER sees hidden target bathymetry or the held-out wave state).
"""
from concurrent.futures import ThreadPoolExecutor
import math
import os
from pathlib import Path
import queue
import sys
import tempfile
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C
from tests.lib import swg_evidence as E


class BlindProblem:
    """Encapsulates strictly blind multi-state ROI loss + smooth 16-DOF RBF map."""

    def __init__(self, deck_name, deck_cfg):
        self.deck = deck_name
        self.mode = deck_cfg["mode"]
        self.k_iters = int(deck_cfg["k_forced_opt"])
        self.meta = E.load_strict(deck_cfg["meta_path"])
        self.geom = C.build_grid_basis(self.meta, deck_cfg["basis_spec"])
        self.dep_base = self.geom["dep2"]
        self.phi = self.geom["phi_mcgrd"]  # (mcgrd, d)
        self.mod_mask = self.geom["win_mcgrd"] > 0.0
        self.d = self.geom["d"]
        self.obs_pts = np.array(deck_cfg["obs_roi_pts"], dtype=np.int32)
        self.fit_names = ("fit_0", "fit_1", "fit_2")
        self.fit_caps = [deck_cfg["fit_capsules"][s] for s in self.fit_names]
        self.obs_flat = np.concatenate(
            [np.array(deck_cfg["fit_hs_obs"][s], dtype=np.float64) for s in self.fit_names]
        )
        self.lam = float(C.TIKHONOV_LAMBDA)
        self.z_lim = float(C.Z_BOX_LIMIT)
        self.wet_floor = float(C.MIN_WET_FLOOR_M)

    def z_to_depth(self, z):
        return self.dep_base + self.phi @ z

    def project_feasible(self, z_cand, z_ref):
        """Box-project z and radially pull back to z_ref if wet floor would be violated."""
        return C.project_z_feasible(z_cand, z_ref, self.dep_base, self.phi, self.mod_mask, self.z_lim, self.wet_floor)

    def reg_val_grad(self, z):
        return 0.5 * self.lam * float(np.dot(z, z)), self.lam * z

    def max_depth_step(self, dz):
        return float(np.max(np.abs(self.phi @ dz)))


def compute_lbfgs_dir(g, s_hist, y_hist, prob):
    """Pure-NumPy two-loop L-BFGS direction (Nocedal & Wright Alg. 7.4)."""
    return C.compute_lbfgs_dir_geom(g, s_hist, y_hist, prob.phi)


def run_adjoint_lbfgs(prob, z_init, start_name, cpu_pin, n_threads, max_iters=14, work_root=None):
    """Pure-NumPy projected L-BFGS driven by real strict FP32 forward + S0 Dual-Mode adjoint."""
    t_start = time.perf_counter()
    wd = Path(work_root) / f"adj_{prob.deck}_{start_name}"
    z = prob.project_feasible(np.array(z_init, dtype=np.float64), np.zeros(prob.d, dtype=np.float64))
    fwd_evals = 0
    bwd_evals = 0
    max_g4 = 0.0
    max_shift_ratio = 0.0
    total_delta_nf = 0
    total_guards = 0
    traj = []

    with C.G5EvalClient(
        prob.mode, prob.k_iters, n_threads, prob.obs_pts, prob.obs_flat, prob.fit_caps, wd, cpu_pin=cpu_pin
    ) as cli:
        # Initial VAL_GRAD (iter 0)
        resp, g_dep = cli.val_grad(prob.z_to_depth(z), check_ops_replay=False)
        fwd_evals += 1
        bwd_evals += 1
        reg_v, reg_g = prob.reg_val_grad(z)
        f = float(resp["loss"]) + reg_v
        g = prob.phi.T @ g_dep + reg_g
        max_g4 = max(max_g4, float(resp["g4_ratio"]))
        max_shift_ratio = max(max_shift_ratio, float(resp["max_shift_ratio"]))
        total_delta_nf += int(resp["n_delta_nonfinite"])
        total_guards += int(resp["guards"])

        best_f = f
        best_z = z.copy()
        best_hs_rmse = float(resp["hs_rmse"])

        traj.append({
            "iter": 0,
            "data_loss": float(resp["loss"]),
            "total_loss": f,
            "hs_rmse_m": float(resp["hs_rmse"]),
            "grad_z_norm": float(np.linalg.norm(g)),
            "alpha": 0.0,
            "step_max_db_m": 0.0,
            "g4_ratio": float(resp["g4_ratio"]),
            "n_delta_nonfinite": int(resp["n_delta_nonfinite"]),
            "guards": int(resp["guards"]),
            "fwd_evals": fwd_evals,
            "bwd_evals": bwd_evals,
            "wall_s": time.perf_counter() - t_start,
        })
        print(
            f"[ADJ {prob.deck}/{start_name}] it=00 loss={resp['loss']:.6e} hs_rmse={resp['hs_rmse']:.5f}m "
            f"||g||={np.linalg.norm(g):.3e} g4={resp['g4_ratio']:.2f} wall={traj[-1]['wall_s']:.1f}s",
            flush=True,
        )

        s_hist = []
        y_hist = []
        reset_iters = []
        stop_reason = "max_iters"

        for it in range(1, max_iters + 1):
            p = compute_lbfgs_dir(g, s_hist, y_hist, prob)
            # Try alpha = 1.0 directly with VAL_GRAD (saves a separate FWD on accepted full steps)
            z_try = prob.project_feasible(z + p, z)
            dz = z_try - z
            gd = float(np.dot(g, dz))
            if gd >= 0.0:
                s_hist.clear()
                y_hist.clear()
                p = compute_lbfgs_dir(g, s_hist, y_hist, prob)
                z_try = prob.project_feasible(z + p, z)
                dz = z_try - z
                gd = float(np.dot(g, dz))
                if gd >= 0.0:
                    stop_reason = "no_descent_direction"
                    break

            accepted = False
            alpha_acc = 1.0
            resp_new = None
            g_new = None
            f_new = None
            z_new = None

            resp_try, g_dep_try = cli.val_grad(prob.z_to_depth(z_try), check_ops_replay=False)
            fwd_evals += 1
            bwd_evals += 1
            max_g4 = max(max_g4, float(resp_try["g4_ratio"]))
            max_shift_ratio = max(max_shift_ratio, float(resp_try["max_shift_ratio"]))
            total_delta_nf += int(resp_try["n_delta_nonfinite"])
            total_guards += int(resp_try["guards"])
            reg_try, reg_g_try = prob.reg_val_grad(z_try)
            f_try = float(resp_try["loss"]) + reg_try

            if f_try <= f + 1.0e-4 * gd:
                accepted = True
                alpha_acc = 1.0
                z_new = z_try
                f_new = f_try
                g_new = prob.phi.T @ g_dep_try + reg_g_try
                resp_new = resp_try
            else:
                # Backtrack using cheaper FWD evaluations
                best_bt_f = f_try if f_try < f else f
                best_bt_z = z_try if f_try < f else None
                best_bt_a = 1.0 if f_try < f else 0.0
                alpha = 0.5
                for _ in range(6):
                    z_bt = prob.project_feasible(z + alpha * p, z)
                    dz_bt = z_bt - z
                    gd_bt = float(np.dot(g, dz_bt))
                    rf = cli.fwd(prob.z_to_depth(z_bt))
                    fwd_evals += 1
                    reg_bt, _ = prob.reg_val_grad(z_bt)
                    f_bt = float(rf["loss"]) + reg_bt
                    if f_bt < best_bt_f:
                        best_bt_f = f_bt
                        best_bt_z = z_bt
                        best_bt_a = alpha
                    if f_bt <= f + 1.0e-4 * gd_bt:
                        best_bt_f = f_bt
                        best_bt_z = z_bt
                        best_bt_a = alpha
                        break
                    alpha *= 0.5

                if best_bt_z is not None:
                    # Evaluate exact gradient at accepted backtracked point
                    if np.array_equal(best_bt_z, z_try):
                        z_new, f_new, g_new, resp_new, alpha_acc = (
                            z_try, f_try, prob.phi.T @ g_dep_try + reg_g_try, resp_try, 1.0
                        )
                    else:
                        resp_new, g_dep_new = cli.val_grad(prob.z_to_depth(best_bt_z), check_ops_replay=False)
                        fwd_evals += 1
                        bwd_evals += 1
                        max_g4 = max(max_g4, float(resp_new["g4_ratio"]))
                        max_shift_ratio = max(max_shift_ratio, float(resp_new["max_shift_ratio"]))
                        total_delta_nf += int(resp_new["n_delta_nonfinite"])
                        total_guards += int(resp_new["guards"])
                        reg_n, reg_gn = prob.reg_val_grad(best_bt_z)
                        z_new = best_bt_z
                        f_new = float(resp_new["loss"]) + reg_n
                        g_new = prob.phi.T @ g_dep_new + reg_gn
                        alpha_acc = best_bt_a
                    accepted = True

            if not accepted:
                if s_hist:
                    # Reset L-BFGS history once and retry steepest descent next iter
                    s_hist.clear()
                    y_hist.clear()
                    reset_iters.append(int(it))
                    continue
                stop_reason = "line_search_exhausted"
                break

            s_vec = z_new - z
            y_vec = g_new - g
            sy = float(np.dot(s_vec, y_vec))
            sn = float(np.linalg.norm(s_vec))
            yn = float(np.linalg.norm(y_vec))
            if sy > 1.0e-12 * sn * yn:
                s_hist.append(s_vec)
                y_hist.append(y_vec)
                if len(s_hist) > 7:
                    s_hist.pop(0)
                    y_hist.pop(0)

            step_db = prob.max_depth_step(s_vec)
            z = z_new
            f = f_new
            g = g_new
            if f < best_f:
                best_f = f
                best_z = z.copy()
                best_hs_rmse = float(resp_new["hs_rmse"])

            traj.append({
                "iter": it,
                "data_loss": float(resp_new["loss"]),
                "total_loss": f,
                "hs_rmse_m": float(resp_new["hs_rmse"]),
                "grad_z_norm": float(np.linalg.norm(g)),
                "alpha": alpha_acc,
                "step_max_db_m": step_db,
                "g4_ratio": float(resp_new["g4_ratio"]),
                "n_delta_nonfinite": int(resp_new["n_delta_nonfinite"]),
                "guards": int(resp_new["guards"]),
                "fwd_evals": fwd_evals,
                "bwd_evals": bwd_evals,
                "wall_s": time.perf_counter() - t_start,
            })
            print(
                f"[ADJ {prob.deck}/{start_name}] it={it:02d} loss={resp_new['loss']:.6e} "
                f"hs_rmse={resp_new['hs_rmse']:.5f}m a={alpha_acc:.3g} db={step_db:.3f}m "
                f"g4={resp_new['g4_ratio']:.2f} wall={traj[-1]['wall_s']:.1f}s",
                flush=True,
            )
            if float(resp_new["hs_rmse"]) <= 0.0025:
                stop_reason = "hs_rmse_converged"
                break

    wall_s = time.perf_counter() - t_start
    return {
        "method": "adjoint_lbfgs",
        "deck": prob.deck,
        "mode": prob.mode,
        "start": start_name,
        "max_iters": int(max_iters),
        "lbfgs_resets": len(reset_iters),
        "reset_iters": reset_iters,
        "z_init": np.array(z_init, dtype=np.float64).tolist(),
        "stop_reason": stop_reason,
        "z_final": best_z.tolist(),
        "final_data_loss": float(traj[-1]["data_loss"]),
        "best_total_loss": best_f,
        "best_hs_rmse_m": best_hs_rmse,
        "fwd_evals": fwd_evals,
        "bwd_evals": bwd_evals,
        "wall_s": wall_s,
        "max_g4_ratio": max_g4,
        "max_shift_ratio": max_shift_ratio,
        "total_n_delta_nonfinite": total_delta_nf,
        "total_guards": total_guards,
        "trajectory": traj,
    }


def run_fd_baseline(prob, z_init, start_name, adj_fwd_budget, adj_wall_budget_s, cpu_pin, n_threads, work_root=None):
    """Equal-budget Forward-FD projected L-BFGS baseline (same optimizer, FD gradient).

    Records BOTH:
      - eval_matched: best iterate achieved within <= adj_fwd_budget forward evaluations;
      - extended_2step_fd (z_final): finalist after 2 complete Forward-FD L-BFGS steps
        (35-36 fwd evals, h_fd=0.05, up to 4 backtracking trials vs 7 for adjoint).
    """
    t_start = time.perf_counter()
    wd = Path(work_root) / f"fd_{prob.deck}_{start_name}"
    z = prob.project_feasible(np.array(z_init, dtype=np.float64), np.zeros(prob.d, dtype=np.float64))
    h_fd = 0.05
    fwd_evals = 0
    traj = []

    best_f = float("inf")
    best_z = z.copy()
    best_hs_rmse = float("inf")
    eval_matched_snap = None
    eval_log = []

    def record_eval(f_val, data_loss_val, hs_rmse, z_val, step_idx, kind, coord):
        nonlocal best_f, best_z, best_hs_rmse, eval_matched_snap
        eval_log.append({
            "eval": int(fwd_evals),
            "step": int(step_idx),
            "kind": kind,
            "coord": coord,
            "z": z_val.tolist(),
            "data_loss": float(data_loss_val),
            "total_loss": float(f_val),
            "hs_rmse_m": float(hs_rmse),
        })
        if f_val < best_f:
            best_f = f_val
            best_z = z_val.copy()
            best_hs_rmse = hs_rmse
        if fwd_evals <= adj_fwd_budget:
            eval_matched_snap = {
                "fwd_evals": fwd_evals,
                "wall_s": time.perf_counter() - t_start,
                "best_total_loss": best_f,
                "best_hs_rmse_m": best_hs_rmse,
                "z": best_z.tolist(),
            }

    # Budget: run 2 complete Forward-FD L-BFGS steps (35-36 fwd evals; step 3 needs >=52 fwd evals)
    max_fd_steps = 2
    with C.G5EvalClient(
        prob.mode, prob.k_iters, n_threads, prob.obs_pts, prob.obs_flat, prob.fit_caps, wd, cpu_pin=cpu_pin
    ) as cli:
        rf0 = cli.fwd(prob.z_to_depth(z))
        fwd_evals += 1
        reg0, _ = prob.reg_val_grad(z)
        f = float(rf0["loss"]) + reg0
        hs_r = float(rf0["hs_rmse"])
        record_eval(f, float(rf0["loss"]), hs_r, z, 0, "init", None)
        traj.append({
            "iter": 0,
            "data_loss": float(rf0["loss"]),
            "total_loss": f,
            "hs_rmse_m": hs_r,
            "fwd_evals": fwd_evals,
            "wall_s": time.perf_counter() - t_start,
        })
        print(
            f"[FD  {prob.deck}/{start_name}] it=00 loss={rf0['loss']:.6e} hs_rmse={hs_r:.5f}m "
            f"fwd={fwd_evals} wall={traj[-1]['wall_s']:.1f}s",
            flush=True,
        )

        s_hist = []
        y_hist = []
        g_prev = None
        z_prev = None

        for step in range(1, max_fd_steps + 1):
            # Forward-FD gradient: d=16 forward solves
            g_fd = np.zeros(prob.d, dtype=np.float64)
            for j in range(prob.d):
                ej = np.zeros(prob.d, dtype=np.float64)
                step_j = h_fd if (z[j] + h_fd <= prob.z_lim) else -h_fd
                ej[j] = step_j
                z_p = prob.project_feasible(z + ej, z)
                dz_j = z_p[j] - z[j]
                C.require(abs(dz_j) > 1.0e-6, f"FD step collapsed at coord {j}")
                rfp = cli.fwd(prob.z_to_depth(z_p))
                fwd_evals += 1
                reg_p, _ = prob.reg_val_grad(z_p)
                f_p = float(rfp["loss"]) + reg_p
                record_eval(f_p, float(rfp["loss"]), float(rfp["hs_rmse"]), z_p, step, "probe", int(j))
                g_fd[j] = (f_p - f) / dz_j

            if g_prev is not None and z_prev is not None:
                sv = z - z_prev
                yv = g_fd - g_prev
                if float(np.dot(sv, yv)) > 1.0e-12 * float(np.linalg.norm(sv)) * float(np.linalg.norm(yv)):
                    s_hist.append(sv)
                    y_hist.append(yv)

            p = compute_lbfgs_dir(g_fd, s_hist, y_hist, prob)
            # Armijo backtracking (up to 4 trials)
            alpha = 1.0
            best_ls_f = f
            best_ls_z = None
            best_ls_rf = None
            for _ in range(4):
                z_bt = prob.project_feasible(z + alpha * p, z)
                dz_bt = z_bt - z
                gd_bt = float(np.dot(g_fd, dz_bt))
                rf_bt = cli.fwd(prob.z_to_depth(z_bt))
                fwd_evals += 1
                reg_bt, _ = prob.reg_val_grad(z_bt)
                f_bt = float(rf_bt["loss"]) + reg_bt
                record_eval(f_bt, float(rf_bt["loss"]), float(rf_bt["hs_rmse"]), z_bt, step, "ls", None)
                if f_bt < best_ls_f:
                    best_ls_f = f_bt
                    best_ls_z = z_bt
                    best_ls_rf = rf_bt
                if f_bt <= f + 1.0e-4 * gd_bt:
                    break
                alpha *= 0.5

            if best_ls_z is not None:
                z_prev = z.copy()
                g_prev = g_fd.copy()
                z = best_ls_z
                f = best_ls_f
                hs_r = float(best_ls_rf["hs_rmse"])
                data_l = float(best_ls_rf["loss"])
            else:
                data_l = traj[-1]["data_loss"]

            traj.append({
                "iter": step,
                "data_loss": data_l,
                "total_loss": f,
                "hs_rmse_m": hs_r,
                "grad_fd_norm": float(np.linalg.norm(g_fd)),
                "fwd_evals": fwd_evals,
                "wall_s": time.perf_counter() - t_start,
            })
            print(
                f"[FD  {prob.deck}/{start_name}] it={step:02d} loss={data_l:.6e} hs_rmse={hs_r:.5f}m "
                f"fwd={fwd_evals} wall={traj[-1]['wall_s']:.1f}s",
                flush=True,
            )

    if eval_matched_snap is None:
        eval_matched_snap = {
            "fwd_evals": fwd_evals,
            "wall_s": time.perf_counter() - t_start,
            "best_total_loss": best_f,
            "best_hs_rmse_m": best_hs_rmse,
            "z": best_z.tolist(),
        }

    wall_s = time.perf_counter() - t_start
    return {
        "method": "forward_fd_lbfgs",
        "deck": prob.deck,
        "start": start_name,
        "max_fd_steps": int(max_fd_steps),
        "z_init": np.array(z_init, dtype=np.float64).tolist(),
        "fd_step_h": h_fd,
        "adj_fwd_budget": int(adj_fwd_budget),
        "adj_wall_budget_s": float(adj_wall_budget_s),
        "eval_matched": eval_matched_snap,
        "z_final": best_z.tolist(),
        "best_total_loss": best_f,
        "best_hs_rmse_m": best_hs_rmse,
        "fwd_evals": fwd_evals,
        "wall_s": wall_s,
        "trajectory": traj,
        "eval_log": eval_log,
    }


def run_wrong_sign_control(prob, z_init, cpu_pin, n_threads, work_root):
    """Negative sanity check: stepping in +g (wrong sign) MUST increase loss."""
    wd = Path(work_root) / f"neg_{prob.deck}"
    z0 = np.array(z_init, dtype=np.float64)
    with C.G5EvalClient(
        prob.mode, prob.k_iters, n_threads, prob.obs_pts, prob.obs_flat, prob.fit_caps, wd, cpu_pin=cpu_pin
    ) as cli:
        r0, g_dep = cli.val_grad(prob.z_to_depth(z0), check_ops_replay=False)
        l0 = float(r0["loss"])
        g_z = prob.phi.T @ g_dep
        scale = 0.35 / max(1.0e-12, prob.max_depth_step(g_z))
        # Wrong sign (+g ascent) vs right sign (-g descent) with identical step magnitude
        z_plus = prob.project_feasible(z0 + scale * g_z, z0)
        z_minus = prob.project_feasible(z0 - scale * g_z, z0)
        rp = cli.fwd(prob.z_to_depth(z_plus))
        rm = cli.fwd(prob.z_to_depth(z_minus))
        lp = float(rp["loss"])
        lm = float(rm["loss"])
    ok = (lp > l0) and (lm < l0)
    print(
        f"[NEG {prob.deck}] loss_0={l0:.6e} | wrong_sign(+g)={lp:.6e} (inc={(lp-l0)/l0*100:+.1f}%) | "
        f"right_sign(-g)={lm:.6e} (dec={(lm-l0)/l0*100:+.1f}%) -> PASS={ok}",
        flush=True,
    )
    return {
        "loss_initial": l0,
        "loss_wrong_sign_ascent": lp,
        "loss_right_sign_descent": lm,
        "wrong_sign_increased_loss": bool(lp > l0),
        "right_sign_decreased_loss": bool(lm < l0),
        "passed": bool(ok),
    }


def validate_and_load_blind_inputs(blind_path, sealed_lock_path, blind_proj_lock_path):
    """Load blind_inputs.json and verify it cryptographically against the seal lock files.

    NEVER opens sealed_targets.json (preserves strict structural blindness). Rejects any
    substitution of observations, starts, modes, K, metadata, or capsules on disk.
    """
    blind = E.load_strict(blind_path)
    blind_sha = E.sha256_file(blind_path)
    C.require(blind.get("oracle_sha256") == C.ORACLE_PIN, "blind_inputs oracle pin mismatch")

    locked_sealed_sha = C.read_sha256_lock(sealed_lock_path)
    locked_proj_sha = C.read_sha256_lock(blind_proj_lock_path)
    C.require(
        blind.get("sealed_targets_sha256") == locked_sealed_sha,
        f"blind_inputs sealed_targets_sha256 mismatch vs lock: {blind.get('sealed_targets_sha256')} != {locked_sealed_sha}",
    )

    proj = C.blind_projection_from_blind(blind)
    proj_sha = C.compute_blind_projection_sha256(proj)
    C.require(
        proj_sha == locked_proj_sha,
        f"blind_inputs projection mismatch vs seal lock: {proj_sha} != {locked_proj_sha}",
    )
    if "blind_projection_sha256" in blind:
        C.require(
            blind["blind_projection_sha256"] == locked_proj_sha,
            "blind_inputs internal blind_projection_sha256 mismatch vs lock",
        )

    for dname in C.DECKS:
        dcfg = blind["decks"][dname]
        meta = E.load_strict(dcfg["meta_path"])
        C.require(dcfg["mode"] == C.DECK_MODES[dname], f"unexpected mode for {dname}: {dcfg['mode']}")
        if int(meta["iquad"]) == 2 and int(meta["iwind"]) != 0:
            C.require(dcfg["mode"] != "discrete", f"SWG_ADJ_E_UNSTABLE: discrete mode refused on wind deck {dname}")

    return blind, proj, proj_sha, blind_sha


def run_all():
    blind_path = C.DATA / "blind_inputs.json"
    receipts_dir = C.DATA / "receipts"
    blind, proj, proj_sha, blind_sha = validate_and_load_blind_inputs(
        blind_path,
        receipts_dir / "sealed_targets.sha256",
        receipts_dir / "blind_projection.sha256",
    )

    problems = {dname: BlindProblem(dname, blind["decks"][dname]) for dname in C.DECKS}

    # Dynamically split SWG_CPUS into 2 disjoint CPU slots (zero hard-coded core numbers).
    cpus = E.parse_cpu_list(os.environ.get("SWG_CPUS", ""))
    C.require(len(cpus) >= 2, f"SWG_CPUS needs >= 2 CPUs, got {cpus}")
    slot_a = ",".join(str(c) for c in cpus[0::2])
    slot_b = ",".join(str(c) for c in cpus[1::2])
    slots = queue.Queue()
    slots.put((slot_a, max(1, len(cpus[0::2]))))
    slots.put((slot_b, max(1, len(cpus[1::2]))))

    def with_slot(fn, *args, **kwargs):
        cpu_pin, n_thr = slots.get()
        try:
            return fn(*args, cpu_pin=cpu_pin, n_threads=n_thr, **kwargs)
        finally:
            slots.put((cpu_pin, n_thr))

    t_all = time.perf_counter()
    inputs_binding = {
        d: {
            "mode": proj["decks"][d]["mode"],
            "k_forced_opt": proj["decks"][d]["k_forced_opt"],
            "meta_sha256": proj["decks"][d]["meta_sha256"],
            "fit_capsules_sha256": proj["decks"][d]["fit_capsules_sha256"],
            "starts": proj["decks"][d]["starts"],
        }
        for d in C.DECKS
    }
    out = {
        "schema": "swg.g5_lite.finalists.v1",
        "sealed_targets_sha256": blind["sealed_targets_sha256"],
        "blind_inputs_sha256": blind_sha,
        "blind_projection_sha256": proj_sha,
        "oracle_sha256": blind["oracle_sha256"],
        "inputs_binding": inputs_binding,
        "decks": {d: {"adjoint": {}, "fd_baseline": {}, "negative_control": None} for d in C.DECKS},
    }

    with tempfile.TemporaryDirectory(dir=C.DATA) as td_str:
        td = Path(td_str)

        # 1. Negative wrong-sign sanity check on both decks (in parallel on the 2 slots)
        with ThreadPoolExecutor(max_workers=2) as ex:
            neg_futs = {
                d: ex.submit(
                    with_slot,
                    run_wrong_sign_control,
                    problems[d],
                    blind["decks"][d]["starts"]["start_0"]["z"],
                    work_root=td,
                )
                for d in C.DECKS
            }
            for d, fut in neg_futs.items():
                res = fut.result()
                C.require(res["passed"] is True, f"negative control failed on {d}: {res}")
                out["decks"][d]["negative_control"] = res

        # 2. Run all 6 Adjoint L-BFGS runs (LPT order: surfspot_a first, then m1b_surf)
        adj_order = [
            ("m1b_roi_surfspot_a", "start_0"),
            ("m1b_roi_surfspot_a", "start_1"),
            ("m1b_roi_surfspot_a", "start_2"),
            ("m1b_surf", "start_0"),
            ("m1b_surf", "start_1"),
            ("m1b_surf", "start_2"),
        ]
        with ThreadPoolExecutor(max_workers=2) as ex:
            adj_futs = {}
            for d, st in adj_order:
                z0 = blind["decks"][d]["starts"][st]["z"]
                adj_futs[(d, st)] = ex.submit(
                    with_slot,
                    run_adjoint_lbfgs,
                    problems[d],
                    z0,
                    st,
                    max_iters=14,
                    work_root=td,
                )
            for (d, st), fut in adj_futs.items():
                out["decks"][d]["adjoint"][st] = fut.result()

        # Save intermediate checkpoint before FD runs (restartable per AGENTS.md §3!)
        E.atomic_dump_json(out, C.DATA / "finalists_adjoint_partial.json", indent=2)

        # 3. Run all 6 Equal-Budget Forward-FD L-BFGS baselines (same 2-slot LPT order)
        with ThreadPoolExecutor(max_workers=2) as ex:
            fd_futs = {}
            for d, st in adj_order:
                z0 = blind["decks"][d]["starts"][st]["z"]
                adj_res = out["decks"][d]["adjoint"][st]
                fd_futs[(d, st)] = ex.submit(
                    with_slot,
                    run_fd_baseline,
                    problems[d],
                    z0,
                    st,
                    adj_res["fwd_evals"],
                    adj_res["wall_s"],
                    work_root=td,
                )
            for (d, st), fut in fd_futs.items():
                out["decks"][d]["fd_baseline"][st] = fut.result()

    out["total_inversion_wall_s"] = time.perf_counter() - t_all
    finalists_path = C.DATA / "finalists.json"
    E.atomic_dump_json(out, finalists_path, indent=2)
    (C.DATA / "finalists_adjoint_partial.json").unlink(missing_ok=True)
    print(f"INVERSION_DONE total_wall_s={out['total_inversion_wall_s']:.1f}s -> {finalists_path}", flush=True)


if __name__ == "__main__":
    run_all()
