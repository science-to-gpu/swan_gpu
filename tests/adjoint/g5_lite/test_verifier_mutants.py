"""Self-test suite killing all Pass-1..4 Astra & Opus verifier & reader mutations (A1, A2, A3, N1, N1c, N2, Nit 1).

Runs in < 5 seconds on CPU using copies of the verified artifacts (never mutates
real receipts) plus real Forward-FD L-BFGS non-legacy positive controls and synthetic hotfile/MAT corruption tests.
"""
import copy
from pathlib import Path
import struct
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C
import run_inversion as RI
import seal_targets as ST
import verify_cold as VC
from tests.lib import swg_evidence as E


def _write_minimal_mat5_hsig(path, arr_f32):
    """Write a minimal MATLAB v5 .mat file with a single float32 matrix 'Hsig'."""
    arr = np.asarray(arr_f32, dtype="<f4")
    myc, mxc = arr.shape
    data_bytes = arr.ravel(order="F").tobytes()
    data_pad = (8 - (len(data_bytes) % 8)) % 8
    flags = struct.pack("<II II", 6, 8, 7, 0)
    dims = struct.pack("<II ii", 5, 8, myc, mxc)
    name = struct.pack("<HH4s", 1, 4, b"Hsig")
    data_se = struct.pack("<II", 7, len(data_bytes)) + data_bytes + (b"\x00" * data_pad)
    matrix_body = flags + dims + name + data_se
    header = b"MATLAB 5.0 MAT-file, test".ljust(116, b" ") + b"\x00" * 8 + struct.pack("<H2s", 0x0100, b"IM")
    matrix_elem = struct.pack("<II", 14, len(matrix_body)) + matrix_body
    Path(path).write_bytes(header + matrix_elem)


def _write_minimal_hotfile(path, mxc, myc, mdc, msc, kgrpnt_2d, ac2_fill_val):
    """Write a minimal SWAN unformatted hotfile readable by tools/swgio/hotfile.py."""
    def rec(payload):
        n = len(payload)
        return struct.pack("<i", n) + payload + struct.pack("<i", n)

    chunks = []
    chunks.append(rec(b"SWAN   1".ljust(20)))
    chunks.append(rec(b"TEST".ljust(20)))
    chunks.append(rec(struct.pack("<i", 0)))  # nstatm = 0
    chunks.append(rec(struct.pack("<i", 1)))  # optg = 1 (structured)
    n = mxc * myc
    chunks.append(rec(struct.pack("<iii", n, mxc, myc)))
    for i in range(n):
        chunks.append(rec(struct.pack("<ff", float(i % mxc), float(i // mxc))))
    chunks.append(rec(struct.pack("<i", msc)))
    for i in range(msc):
        chunks.append(rec(struct.pack("<f", 0.05 + 0.03 * i)))
    chunks.append(rec(struct.pack("<i", mdc)))
    for i in range(mdc):
        chunks.append(rec(struct.pack("<f", i * (360.0 / mdc))))
    spec = np.full((mdc, msc), ac2_fill_val, dtype="<f4").ravel(order="F").tobytes()
    for ix in range(mxc):
        for iy in range(myc):
            idx = int(kgrpnt_2d[iy, ix])
            chunks.append(rec(struct.pack("<i", idx)))
            if idx != 1:
                chunks.append(rec(spec))
    Path(path).write_bytes(b"".join(chunks))


def _cold_from_summary(summary_deck):
    """Build cold-output structure matching verify_cold.validate_and_score_deck from a summary deck."""
    cold = {}
    for st in C.START_NAMES:
        s = summary_deck["starts"][st]
        ini = s["initial"]
        adj = s["adjoint"]
        fe = s["fd_eval_matched"]
        fw = s.get("extended_2step_fd", s.get("fd_wall_matched"))

        def pack(entry, is_init=False):
            if is_init:
                return {
                    "depth_rmse_m": entry["depth_rmse_m"],
                    "crest_xy": entry["crest_xy"],
                    "crest_err_cells": entry["crest_err_cells"],
                    "shoal_centroid_err_cells": 0.0,
                    "fit_hs_rmse_m": entry["fit_hs_rmse_m"],
                    "fit_hs_mat_rmse_m": entry["fit_hs_rmse_m"],
                    "held_out_hs_rmse_m": entry["held_out_hs_rmse_m"],
                    "held_out_hs_mat_rmse_m": entry["held_out_hs_rmse_m"],
                    "host_parity_bit_diffs": None,
                    "states": {k: {"k_stop_natural": 15} for k in C.ALL_STATE_NAMES},
                }
            return {
                "depth_rmse_m": entry["depth_rmse_m"],
                "crest_xy": entry["crest_xy"],
                "crest_err_cells": entry["crest_err_cells"],
                "shoal_centroid_err_cells": entry["shoal_centroid_err_cells"],
                "fit_hs_rmse_m": entry["fit_hs_rmse_m"],
                "fit_hs_mat_rmse_m": entry["fit_hs_rmse_m"],
                "held_out_hs_rmse_m": entry["held_out_hs_rmse_m"],
                "held_out_hs_mat_rmse_m": entry["held_out_hs_rmse_m"],
                "host_parity_bit_diffs": entry["host_parity_bit_diffs"],
                "states": {k: {"k_stop_natural": v} for k, v in entry["k_stop_natural"].items()},
            }

        cold[st] = {
            "initial": pack(ini, is_init=True),
            "adjoint": pack(adj),
            "fd_eval_matched": pack(fe),
            "extended_2step_fd": pack(fw),
        }
    return cold


class TestG5LiteVerifierMutants(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.receipts_dir = C.DATA / "receipts"
        cls.sealed_path = cls.receipts_dir / "sealed_targets.json"
        cls.sealed_lock = cls.receipts_dir / "sealed_targets.sha256"
        cls.proj_lock = cls.receipts_dir / "blind_projection.sha256"
        cls.blind_path = C.DATA / "blind_inputs.json"
        cls.finalists_path = C.DATA / "finalists.json"
        cls.summary_path = cls.receipts_dir / "g5_lite_summary.json"

        cls.sealed = E.load_strict(cls.sealed_path)
        cls.sealed_sha = E.sha256_file(cls.sealed_path)
        cls.locked_sealed_sha = C.read_sha256_lock(cls.sealed_lock)
        cls.blind = E.load_strict(cls.blind_path)
        cls.blind_sha = E.sha256_file(cls.blind_path)
        cls.locked_proj_sha = C.read_sha256_lock(cls.proj_lock)
        cls.finalists = E.load_strict(cls.finalists_path)
        cls.finalists_sha = E.sha256_file(cls.finalists_path)
        cls.summary = E.load_strict(cls.summary_path)
        cls.oracle_sha = C.verify_oracle_pin()
        cls.lam = float(cls.sealed["tikhonov_lambda"])
        cls.metas = {d: E.load_strict(cls.sealed["decks"][d]["meta_path"]) for d in C.DECKS}
        cls.geoms = {d: C.build_grid_basis(cls.metas[d], cls.sealed["decks"][d]["basis_spec"]) for d in C.DECKS}
        cls.colds = {d: _cold_from_summary(cls.summary["decks"][d]) for d in C.DECKS}

    def _make_oracle_eval_fn(self):
        """Deterministic smooth surrogate loss oracle for fast non-legacy real-FD positive controls."""
        # Anchored at the real adjoint finalist z_star so depth-space distance matches physical scale cleanly.
        targets = {}
        scales = {}
        for d in C.DECKS:
            z_star = np.asarray(self.finalists["decks"][d]["adjoint"]["start_0"]["z_final"], dtype=np.float64)
            geom = self.geoms[d]
            phi_t = geom["phi_mcgrd"][geom["target_pts"], :]
            # Scale so start_0 initial fit data_loss matches the realistic ~0.002-0.01 scale.
            z0 = np.asarray(self.sealed["decks"][d]["starts"]["start_0"]["z"], dtype=np.float64)
            db0 = phi_t @ (z0 - z_star)
            mean_sq0 = max(1.0e-6, float(np.mean(db0 ** 2)))
            dl0_ref = float(self.finalists["decks"][d]["adjoint"]["start_0"]["trajectory"][0]["data_loss"])
            targets[d] = (z_star, phi_t)
            scales[d] = max(1.0e-4, (dl0_ref - 1.0e-5) / mean_sq0)

        def eval_fn(deck_name, z_vec):
            z_star, phi_t = targets[deck_name]
            z_arr = np.asarray(z_vec, dtype=np.float64)
            diff_b = phi_t @ (z_arr - z_star)
            dl = 1.0e-5 + scales[deck_name] * float(np.mean(diff_b ** 2))
            hs = float(np.sqrt(2.0 * dl))
            return dl, hs

        return eval_fn

    def _run_real_fd_on_oracle(self, deck_name, st, adj_fwd_budget, eval_fn, h_fd=0.05, max_fd_steps=2):
        """Run the REAL Forward-FD projected L-BFGS algorithm (no synthetic shortcuts) against eval_fn."""
        geom = self.geoms[deck_name]
        dep_base = geom["dep2"]
        phi = geom["phi_mcgrd"]
        mod_mask = geom["win_mcgrd"] > 0.0
        d = int(geom["d"])
        z_init = np.asarray(self.sealed["decks"][deck_name]["starts"][st]["z"], dtype=np.float64)
        z = C.project_z_feasible(z_init, np.zeros(d, dtype=np.float64), dep_base, phi, mod_mask)

        fwd_evals = 0
        best_f = float("inf")
        best_z = z.copy()
        best_hs = float("inf")
        eval_matched_snap = None
        eval_log = []
        traj = []

        def rec_eval(dl, hs, zv, step_idx, kind, coord):
            nonlocal best_f, best_z, best_hs, eval_matched_snap
            f_val = dl + VC.tikhonov_reg(zv, self.lam)
            eval_log.append({
                "eval": int(fwd_evals),
                "step": int(step_idx),
                "kind": kind,
                "coord": coord,
                "z": zv.tolist(),
                "data_loss": float(dl),
                "total_loss": float(f_val),
                "hs_rmse_m": float(hs),
            })
            if f_val < best_f:
                best_f = f_val
                best_z = zv.copy()
                best_hs = hs
            if fwd_evals <= adj_fwd_budget:
                eval_matched_snap = {
                    "fwd_evals": int(fwd_evals),
                    "wall_s": 0.1 * float(fwd_evals),
                    "best_total_loss": float(best_f),
                    "best_hs_rmse_m": float(best_hs),
                    "z": best_z.tolist(),
                }
            return f_val

        dl0, hs0 = eval_fn(deck_name, z)
        fwd_evals += 1
        f = rec_eval(dl0, hs0, z, 0, "init", None)
        hs_r = hs0
        traj.append({
            "iter": 0,
            "data_loss": float(dl0),
            "total_loss": float(f),
            "hs_rmse_m": float(hs_r),
            "fwd_evals": int(fwd_evals),
            "wall_s": 0.1,
        })

        s_hist = []
        y_hist = []
        g_prev = None
        z_prev = None

        for step in range(1, max_fd_steps + 1):
            g_fd = np.zeros(d, dtype=np.float64)
            for j in range(d):
                ej = np.zeros(d, dtype=np.float64)
                ej[j] = h_fd if (float(z[j]) + h_fd <= C.Z_BOX_LIMIT) else -h_fd
                z_p = C.project_z_feasible(z + ej, z, dep_base, phi, mod_mask)
                dz_j = float(z_p[j] - z[j])
                dl_p, hs_p = eval_fn(deck_name, z_p)
                fwd_evals += 1
                f_p = rec_eval(dl_p, hs_p, z_p, step, "probe", int(j))
                g_fd[j] = (f_p - f) / dz_j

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
            best_ls_dl = None
            best_ls_hs = None
            for _ in range(4):
                z_bt = C.project_z_feasible(z + alpha * p, z, dep_base, phi, mod_mask)
                gd_bt = float(np.dot(g_fd, z_bt - z))
                dl_bt, hs_bt = eval_fn(deck_name, z_bt)
                fwd_evals += 1
                f_bt = rec_eval(dl_bt, hs_bt, z_bt, step, "ls", None)
                if f_bt < best_ls_f:
                    best_ls_f = f_bt
                    best_ls_z = z_bt
                    best_ls_dl = dl_bt
                    best_ls_hs = hs_bt
                if f_bt <= f + 1.0e-4 * gd_bt:
                    break
                alpha *= 0.5

            if best_ls_z is not None:
                z_prev = z.copy()
                g_prev = g_fd.copy()
                z = best_ls_z
                f = best_ls_f
                hs_r = float(best_ls_hs)
                data_l = float(best_ls_dl)
            else:
                data_l = float(traj[-1]["data_loss"])

            traj.append({
                "iter": int(step),
                "data_loss": float(data_l),
                "total_loss": float(f),
                "hs_rmse_m": float(hs_r),
                "grad_fd_norm": float(np.linalg.norm(g_fd)),
                "fwd_evals": int(fwd_evals),
                "wall_s": 0.1 * float(fwd_evals),
            })

        return {
            "method": "forward_fd_lbfgs",
            "deck": deck_name,
            "start": st,
            "max_fd_steps": int(max_fd_steps),
            "z_init": z_init.tolist(),
            "fd_step_h": float(h_fd),
            "adj_fwd_budget": int(adj_fwd_budget),
            "adj_wall_budget_s": 100.0,
            "eval_matched": eval_matched_snap,
            "z_final": best_z.tolist(),
            "best_total_loss": float(best_f),
            "best_hs_rmse_m": float(best_hs),
            "fwd_evals": int(fwd_evals),
            "wall_s": 0.1 * float(fwd_evals),
            "trajectory": traj,
            "eval_log": eval_log,
        }

    def _make_real_nonlegacy_bundle(self):
        """Build a 100% genuine non-legacy (finalists, colds, eval_fn) bundle using real FD geometry."""
        eval_fn = self._make_oracle_eval_fn()
        proj_sealed = C.blind_projection_from_sealed(self.sealed)
        out = copy.deepcopy(self.finalists)
        out["blind_inputs_sha256"] = self.blind_sha
        out["blind_projection_sha256"] = self.locked_proj_sha
        out["inputs_binding"] = {
            d: {
                "mode": proj_sealed["decks"][d]["mode"],
                "k_forced_opt": proj_sealed["decks"][d]["k_forced_opt"],
                "meta_sha256": proj_sealed["decks"][d]["meta_sha256"],
                "fit_capsules_sha256": proj_sealed["decks"][d]["fit_capsules_sha256"],
                "starts": copy.deepcopy(proj_sealed["decks"][d]["starts"]),
            }
            for d in C.DECKS
        }
        colds_out = copy.deepcopy(self.colds)
        for d in C.DECKS:
            geom = self.geoms[d]
            dep_true = np.asarray(self.sealed["decks"][d]["hidden_reef"]["dep_true_mcgrd"], dtype=np.float64)
            t_pts = geom["target_pts"]
            k_opt = int(self.sealed["decks"][d]["k_forced_opt"])
            for st in C.START_NAMES:
                z0 = list(self.sealed["decks"][d]["starts"][st]["z"])
                adj = out["decks"][d]["adjoint"][st]
                adj["z_init"] = list(z0)
                adj["lbfgs_resets"] = 0
                adj["reset_iters"] = []

                fd_real = self._run_real_fd_on_oracle(d, st, int(adj["fwd_evals"]), eval_fn)
                out["decks"][d]["fd_baseline"][st] = fd_real

                # Sync init fit loss on adj_traj[0] and cold entries to exact oracle_eval_fn values
                dl0, hs0 = eval_fn(d, z0)
                tl0 = dl0 + VC.tikhonov_reg(z0, self.lam)
                adj["trajectory"][0]["data_loss"] = dl0
                adj["trajectory"][0]["total_loss"] = tl0
                adj["trajectory"][0]["hs_rmse_m"] = hs0
                colds_out[d][st]["initial"]["fit_hs_rmse_m"] = hs0
                colds_out[d][st]["initial"]["fit_hs_mat_rmse_m"] = hs0

                # Sync cold FD fit/depth/held-out metrics cleanly to the real FD finalist vectors
                for tag, zv in (
                    ("fd_eval_matched", fd_real["eval_matched"]["z"]),
                    ("extended_2step_fd", fd_real["z_final"]),
                ):
                    dl_c, hs_c = eval_fn(d, zv)
                    dep_c = geom["dep2"] + geom["phi_mcgrd"] @ np.asarray(zv, dtype=np.float64)
                    dep_rmse = float(np.sqrt(np.mean((dep_c[t_pts] - dep_true[t_pts]) ** 2)))
                    colds_out[d][st][tag]["depth_rmse_m"] = dep_rmse
                    colds_out[d][st][tag]["fit_hs_rmse_m"] = hs_c
                    colds_out[d][st][tag]["fit_hs_mat_rmse_m"] = hs_c
                    colds_out[d][st][tag]["held_out_hs_rmse_m"] = hs_c * 1.05
                    colds_out[d][st][tag]["held_out_hs_mat_rmse_m"] = hs_c * 1.05
                    for sname in C.FIT_STATE_NAMES:
                        colds_out[d][st][tag]["states"][sname]["k_stop_natural"] = k_opt

            # Sync negative_control loss_initial with start_0 oracle init loss
            l0_s0 = float(out["decks"][d]["adjoint"]["start_0"]["trajectory"][0]["data_loss"])
            neg = out["decks"][d]["negative_control"]
            neg["loss_initial"] = l0_s0
            neg["loss_wrong_sign_ascent"] = l0_s0 * 1.4
            neg["loss_right_sign_descent"] = l0_s0 * 0.6
            neg["wrong_sign_increased_loss"] = True
            neg["right_sign_decreased_loss"] = True
            neg["passed"] = True

        return out, colds_out, eval_fn

    def _with_full_bindings(self, fin_obj):
        """Return a non-legacy finalists copy with full bindings and real FD eval_logs."""
        del fin_obj
        out, _, _ = self._make_real_nonlegacy_bundle()
        return out

    def test_x1_fixed_fd_protocol(self):
        d = "m1b_surf"
        clean, _, ev = self._make_real_nonlegacy_bundle()
        for key, value in (("fd_step_h", .050000000002), ("max_fd_steps", 3), ("max_fd_steps", None)):
            with self.subTest(key=key, value=value):
                deck = copy.deepcopy(clean["decks"][d])
                fd = deck["fd_baseline"]["start_0"]
                if value is None:
                    del fd[key]
                else:
                    fd[key] = value
                with self.assertRaisesRegex(ValueError, "X1"):
                    VC.validate_finalists_structure(d, self.sealed["decks"][d], deck,
                                                    self.metas[d], geom=self.geoms[d], eval_loss_fn=ev)

    def test_x2_alpha_cost(self):
        d = "m1b_surf"
        clean, _, ev = self._make_real_nonlegacy_bundle()
        for i, key, value in ((1,"alpha",.5), (7,"alpha",.125), (7,"alpha",.3),
                              (7,"fwd_evals",12), (7,"bwd_evals",8), (1,"alpha",True)):
            with self.subTest(i=i, key=key, value=value):
                deck = copy.deepcopy(clean["decks"][d])
                deck["adjoint"]["start_0"]["trajectory"][i][key] = value
                with self.assertRaisesRegex(ValueError, "X2"):
                    VC.validate_finalists_structure(d, self.sealed["decks"][d], deck,
                                                    self.metas[d], geom=self.geoms[d], eval_loss_fn=ev)

    def test_baseline_passes_cleanly(self):
        _, proj_sha, is_legacy = VC.validate_evidence_bindings(
            self.sealed,
            self.sealed_sha,
            self.locked_sealed_sha,
            self.blind,
            self.blind_sha,
            self.locked_proj_sha,
            self.finalists,
            self.finalists_sha,
            self.oracle_sha,
        )
        self.assertEqual(proj_sha, self.locked_proj_sha)
        self.assertTrue(is_legacy)
        for d in C.DECKS:
            _, passed, _ = VC.validate_and_score_deck(
                d,
                self.sealed["decks"][d],
                self.finalists["decks"][d],
                self.metas[d],
                self.colds[d],
                verbose=False,
                lam=self.lam,
                is_legacy_tuple=is_legacy,
            )
            self.assertTrue(passed, f"clean deck {d} should pass")

    # ---- A1: Blind input binding, held-out substitution, start tampering, legacy tuple pin, silent reseal ----
    def test_a1_rejects_held_out_substituted_under_fit0(self):
        mut_blind = copy.deepcopy(self.blind)
        held = self.sealed["decks"]["m1b_surf"]["target_observations"]["held_out"]["hs_obs_roi"]
        mut_blind["decks"]["m1b_surf"]["fit_hs_obs"]["fit_0"] = list(held)
        with tempfile.TemporaryDirectory(dir=C.DATA) as td:
            bp = Path(td) / "blind_mut.json"
            E.atomic_dump_json(mut_blind, bp, indent=2)
            with self.assertRaisesRegex(ValueError, "projection mismatch"):
                RI.validate_and_load_blind_inputs(bp, self.sealed_lock, self.proj_lock)
        with self.assertRaisesRegex(ValueError, "projection differs"):
            VC.validate_evidence_bindings(
                self.sealed,
                self.sealed_sha,
                self.locked_sealed_sha,
                mut_blind,
                self.blind_sha,
                self.locked_proj_sha,
                self.finalists,
                self.finalists_sha,
                self.oracle_sha,
            )

    def test_a1_rejects_target_derived_start_substitution(self):
        mut_blind = copy.deepcopy(self.blind)
        mut_blind["decks"]["m1b_roi_surfspot_a"]["starts"]["start_0"]["z"] = [0.25] * 16
        with tempfile.TemporaryDirectory(dir=C.DATA) as td:
            bp = Path(td) / "blind_mut_start.json"
            E.atomic_dump_json(mut_blind, bp, indent=2)
            with self.assertRaisesRegex(ValueError, "projection mismatch"):
                RI.validate_and_load_blind_inputs(bp, self.sealed_lock, self.proj_lock)
        with self.assertRaisesRegex(ValueError, "projection differs"):
            VC.validate_evidence_bindings(
                self.sealed,
                self.sealed_sha,
                self.locked_sealed_sha,
                mut_blind,
                self.blind_sha,
                self.locked_proj_sha,
                self.finalists,
                self.finalists_sha,
                self.oracle_sha,
            )

    def test_a1_rejects_secret_key_injection_in_blind(self):
        mut_blind = copy.deepcopy(self.blind)
        mut_blind["decks"]["m1b_surf"]["hidden_reef"] = {"leaked": True}
        with self.assertRaisesRegex(ValueError, "disallowed deck keys"):
            C.blind_projection_from_blind(mut_blind)

    def test_a1_rejects_finalists_start_trace_tamper(self):
        mut_f = copy.deepcopy(self.finalists["decks"]["m1b_surf"])
        mut_f["adjoint"]["start_0"]["trajectory"][0]["hs_rmse_m"] = 0.001
        with self.assertRaisesRegex(ValueError, "data_loss != 0.5"):
            VC.validate_and_score_deck(
                "m1b_surf",
                self.sealed["decks"]["m1b_surf"],
                mut_f,
                self.metas["m1b_surf"],
                self.colds["m1b_surf"],
                verbose=False,
                lam=self.lam,
                is_legacy_tuple=True,
            )

    def test_a1_refuses_silent_reseal(self):
        with self.assertRaisesRegex(ValueError, "refusing silent reseal"):
            ST.seal_all(force_reseal=False)

    def test_a1_rejects_capsule_tamper_in_blind_inputs(self):
        mut_blind = copy.deepcopy(self.blind)
        with tempfile.TemporaryDirectory(dir=C.DATA) as td:
            bad_cap = Path(td) / "tampered.swgc"
            orig_cap = Path(mut_blind["decks"]["m1b_surf"]["fit_capsules"]["fit_0"])
            raw = bytearray(orig_cap.read_bytes())
            raw[-1] ^= 0xFF
            bad_cap.write_bytes(bytes(raw))
            mut_blind["decks"]["m1b_surf"]["fit_capsules"]["fit_0"] = str(bad_cap)
            bp = Path(td) / "blind_bad_cap.json"
            E.atomic_dump_json(mut_blind, bp, indent=2)
            with self.assertRaisesRegex(ValueError, "projection mismatch"):
                RI.validate_and_load_blind_inputs(bp, self.sealed_lock, self.proj_lock)

    def test_a1_rejects_inputs_binding_tamper_in_finalists(self):
        mut_fin = self._with_full_bindings(self.finalists)
        mut_sha = E.sha256_bytes(E.canonical_json_bytes(mut_fin))
        # Baseline with intact bindings must pass as non-legacy
        _, _, is_leg = VC.validate_evidence_bindings(
            self.sealed,
            self.sealed_sha,
            self.locked_sealed_sha,
            self.blind,
            self.blind_sha,
            self.locked_proj_sha,
            mut_fin,
            mut_sha,
            self.oracle_sha,
        )
        self.assertFalse(is_leg)
        # Tamper start_0 inside inputs_binding -> must be rejected
        mut_fin["inputs_binding"]["m1b_surf"]["starts"]["start_0"]["z"][0] = 0.5
        with self.assertRaisesRegex(ValueError, "inputs_binding mismatch"):
            VC.validate_evidence_bindings(
                self.sealed,
                self.sealed_sha,
                self.locked_sealed_sha,
                self.blind,
                self.blind_sha,
                self.locked_proj_sha,
                mut_fin,
                mut_sha,
                self.oracle_sha,
            )

    def test_a1_pass2_rejects_stripped_bindings_on_modified_finalists(self):
        """Astra Pass-2 mutant 427ebc36: stripping all 3 top-level bindings on a non-legacy file MUST fail."""
        mut_fin = copy.deepcopy(self.finalists)
        mut_fin["total_inversion_wall_s"] = float(mut_fin["total_inversion_wall_s"]) + 1.0
        mut_sha = E.sha256_bytes(E.canonical_json_bytes(mut_fin))
        self.assertNotEqual(mut_sha, self.finalists_sha)
        with self.assertRaisesRegex(ValueError, "mandatory binding field"):
            VC.validate_evidence_bindings(
                self.sealed,
                self.sealed_sha,
                self.locked_sealed_sha,
                self.blind,
                self.blind_sha,
                self.locked_proj_sha,
                mut_fin,
                mut_sha,
                self.oracle_sha,
            )

    def test_a1_pass2_rejects_start1_copied_over_start2_with_intact_bindings(self):
        """Astra Pass-2 mutant a6abfc78: copying surf start_1 over start_2 MUST fail reg(z_start) & z_init."""
        mut_fin, mut_colds, eval_fn = self._make_real_nonlegacy_bundle()
        s_deck = self.sealed["decks"]["m1b_surf"]
        f_deck = mut_fin["decks"]["m1b_surf"]
        f_deck["adjoint"]["start_2"] = copy.deepcopy(f_deck["adjoint"]["start_1"])
        f_deck["adjoint"]["start_2"]["start"] = "start_2"
        # Even if attacker overwrites z_init to look like start_2, reg(z_start) 7.1625e-6 != 8.1625e-6 kills it!
        f_deck["adjoint"]["start_2"]["z_init"] = list(s_deck["starts"]["start_2"]["z"])
        f_deck["fd_baseline"]["start_2"] = copy.deepcopy(f_deck["fd_baseline"]["start_1"])
        f_deck["fd_baseline"]["start_2"]["start"] = "start_2"
        f_deck["fd_baseline"]["start_2"]["z_init"] = list(s_deck["starts"]["start_2"]["z"])
        with self.assertRaisesRegex(ValueError, "initial regularizer"):
            VC.validate_and_score_deck(
                "m1b_surf",
                s_deck,
                f_deck,
                self.metas["m1b_surf"],
                mut_colds["m1b_surf"],
                verbose=False,
                lam=self.lam,
                is_legacy_tuple=False,
                geom=self.geoms["m1b_surf"],
                eval_loss_fn=eval_fn,
            )

    # ---- A2: All Pass-1..4 Astra & Opus verifier mutations ----
    def test_a2_i_rejects_fd_copied_from_adjoint(self):
        # 1. On legacy m1b_surf (fe_fwd=20..31), copying Adjoint z_final into eval_matched is killed at structural reachability!
        d = "m1b_surf"
        mut_cold = copy.deepcopy(self.colds[d])
        mut_f = copy.deepcopy(self.finalists["decks"][d])
        for st in C.START_NAMES:
            adj = mut_f["adjoint"][st]
            mut_cold[st]["fd_eval_matched"] = copy.deepcopy(mut_cold[st]["adjoint"])
            mut_cold[st]["extended_2step_fd"] = copy.deepcopy(mut_cold[st]["adjoint"])
            mut_f["fd_baseline"][st]["eval_matched"]["z"] = list(adj["z_final"])
            mut_f["fd_baseline"][st]["eval_matched"]["best_total_loss"] = adj["best_total_loss"]
            mut_f["fd_baseline"][st]["eval_matched"]["best_hs_rmse_m"] = adj["best_hs_rmse_m"]
            mut_f["fd_baseline"][st]["z_final"] = list(adj["z_final"])
            mut_f["fd_baseline"][st]["best_total_loss"] = adj["best_total_loss"]
            mut_f["fd_baseline"][st]["best_hs_rmse_m"] = adj["best_hs_rmse_m"]
        with self.assertRaisesRegex(ValueError, "exceeds step-1 geometric depth-step reachability"):
            VC.validate_and_score_deck(
                d,
                self.sealed["decks"][d],
                mut_f,
                self.metas[d],
                mut_cold,
                verbose=False,
                lam=self.lam,
                is_legacy_tuple=True,
            )

        # 2. Even when FD vectors are structurally valid, if FD ties Adjoint depth/held-out RMSE, decisive-advantage gate FAILS!
        mut_cold_tie = copy.deepcopy(self.colds[d])
        for st in C.START_NAMES:
            mut_cold_tie[st]["fd_eval_matched"]["depth_rmse_m"] = mut_cold_tie[st]["adjoint"]["depth_rmse_m"]
            mut_cold_tie[st]["fd_eval_matched"]["crest_err_cells"] = mut_cold_tie[st]["adjoint"]["crest_err_cells"]
            mut_cold_tie[st]["fd_eval_matched"]["held_out_hs_rmse_m"] = mut_cold_tie[st]["adjoint"]["held_out_hs_rmse_m"]
        deck_out, passed, _ = VC.validate_and_score_deck(
            d,
            self.sealed["decks"][d],
            self.finalists["decks"][d],
            self.metas[d],
            mut_cold_tie,
            verbose=False,
            lam=self.lam,
            is_legacy_tuple=True,
        )
        self.assertFalse(passed, "A2-(i) failed: FD==Adjoint RMSE passed on m1b_surf")
        self.assertEqual(deck_out["deck_verdict"], "FAIL")

        # 3. On m1b_roi_surfspot_a (fe_fwd = 15..17 <= 1+d), copying 16-coord Adjoint into eval_matched is killed immediately!
        d2 = "m1b_roi_surfspot_a"
        mut_cold2 = copy.deepcopy(self.colds[d2])
        mut_f2 = copy.deepcopy(self.finalists["decks"][d2])
        for st in C.START_NAMES:
            adj = mut_f2["adjoint"][st]
            mut_cold2[st]["fd_eval_matched"] = copy.deepcopy(mut_cold2[st]["adjoint"])
            mut_cold2[st]["extended_2step_fd"] = copy.deepcopy(mut_cold2[st]["adjoint"])
            mut_f2["fd_baseline"][st]["eval_matched"]["z"] = list(adj["z_final"])
            mut_f2["fd_baseline"][st]["eval_matched"]["best_total_loss"] = adj["best_total_loss"]
            mut_f2["fd_baseline"][st]["eval_matched"]["best_hs_rmse_m"] = adj["best_hs_rmse_m"]
            mut_f2["fd_baseline"][st]["z_final"] = list(adj["z_final"])
            mut_f2["fd_baseline"][st]["best_total_loss"] = adj["best_total_loss"]
            mut_f2["fd_baseline"][st]["best_hs_rmse_m"] = adj["best_hs_rmse_m"]
        with self.assertRaisesRegex(ValueError, "impossible multi-coordinate matched FD vector"):
            VC.validate_and_score_deck(
                d2,
                self.sealed["decks"][d2],
                mut_f2,
                self.metas[d2],
                mut_cold2,
                verbose=False,
                lam=self.lam,
                is_legacy_tuple=True,
            )

    def test_a2_ii_rejects_matched_fd_count_set_to_one(self):
        mut_f = copy.deepcopy(self.finalists["decks"]["m1b_surf"])
        mut_f["fd_baseline"]["start_0"]["eval_matched"]["fwd_evals"] = 1
        with self.assertRaisesRegex(ValueError, "unequal fd_eval_matched budget"):
            VC.validate_and_score_deck(
                "m1b_surf",
                self.sealed["decks"]["m1b_surf"],
                mut_f,
                self.metas["m1b_surf"],
                self.colds["m1b_surf"],
                verbose=False,
                lam=self.lam,
                is_legacy_tuple=True,
            )

    def test_a2_iii_rejects_empty_trajectories_and_zero_backward_calls(self):
        mut_f1 = copy.deepcopy(self.finalists["decks"]["m1b_surf"])
        mut_f1["adjoint"]["start_0"]["bwd_evals"] = 0
        with self.assertRaisesRegex(ValueError, "invalid adj bwd_evals"):
            VC.validate_and_score_deck(
                "m1b_surf",
                self.sealed["decks"]["m1b_surf"],
                mut_f1,
                self.metas["m1b_surf"],
                self.colds["m1b_surf"],
                verbose=False,
                lam=self.lam,
                is_legacy_tuple=True,
            )

        mut_f2 = copy.deepcopy(self.finalists["decks"]["m1b_surf"])
        mut_f2["adjoint"]["start_0"]["trajectory"] = []
        with self.assertRaisesRegex(ValueError, "empty/short adjoint trajectory"):
            VC.validate_and_score_deck(
                "m1b_surf",
                self.sealed["decks"]["m1b_surf"],
                mut_f2,
                self.metas["m1b_surf"],
                self.colds["m1b_surf"],
                verbose=False,
                lam=self.lam,
                is_legacy_tuple=True,
            )

    def test_a2_iv_rejects_wrong_sign_loss_zero_with_passed_true(self):
        mut_f1 = copy.deepcopy(self.finalists["decks"]["m1b_surf"])
        mut_f1["negative_control"]["loss_wrong_sign_ascent"] = 0.0
        mut_f1["negative_control"]["passed"] = True
        with self.assertRaisesRegex(ValueError, "invalid neg loss_wrong_sign_ascent"):
            VC.validate_and_score_deck(
                "m1b_surf",
                self.sealed["decks"]["m1b_surf"],
                mut_f1,
                self.metas["m1b_surf"],
                self.colds["m1b_surf"],
                verbose=False,
                lam=self.lam,
                is_legacy_tuple=True,
            )

        mut_f2 = copy.deepcopy(self.finalists["decks"]["m1b_surf"])
        mut_f2["negative_control"]["loss_wrong_sign_ascent"] = 0.5 * mut_f2["negative_control"]["loss_initial"]
        mut_f2["negative_control"]["passed"] = True
        with self.assertRaisesRegex(ValueError, "inconsistent negative_control"):
            VC.validate_and_score_deck(
                "m1b_surf",
                self.sealed["decks"]["m1b_surf"],
                mut_f2,
                self.metas["m1b_surf"],
                self.colds["m1b_surf"],
                verbose=False,
                lam=self.lam,
                is_legacy_tuple=True,
            )

        mut_f3 = copy.deepcopy(self.finalists["decks"]["m1b_surf"])
        mut_f3["negative_control"]["loss_wrong_sign_ascent"] = 0.5 * mut_f3["negative_control"]["loss_initial"]
        mut_f3["negative_control"]["wrong_sign_increased_loss"] = False
        mut_f3["negative_control"]["passed"] = False
        deck_out, passed, _ = VC.validate_and_score_deck(
            "m1b_surf",
            self.sealed["decks"]["m1b_surf"],
            mut_f3,
            self.metas["m1b_surf"],
            self.colds["m1b_surf"],
            verbose=False,
            lam=self.lam,
            is_legacy_tuple=True,
        )
        self.assertFalse(passed)
        self.assertEqual(deck_out["deck_verdict"], "FAIL")

    def test_a2_v_rejects_wind_finalist_labeled_discrete(self):
        mut_f = copy.deepcopy(self.finalists["decks"]["m1b_roi_surfspot_a"])
        mut_f["adjoint"]["start_0"]["mode"] = "discrete"
        with self.assertRaisesRegex(ValueError, "SWG_ADJ_E_UNSTABLE"):
            VC.validate_and_score_deck(
                "m1b_roi_surfspot_a",
                self.sealed["decks"]["m1b_roi_surfspot_a"],
                mut_f,
                self.metas["m1b_roi_surfspot_a"],
                self.colds["m1b_roi_surfspot_a"],
                verbose=False,
                lam=self.lam,
                is_legacy_tuple=True,
            )

    def test_a2_pass2_rejects_truncated_adjoint_trace(self):
        """Astra Pass-2 mutant 9c8e86a4: truncating adjoint traces to iters 0-1 while keeping 14-step results."""
        mut_fin = self._with_full_bindings(self.finalists)
        f_deck = mut_fin["decks"]["m1b_surf"]
        for st in C.START_NAMES:
            f_deck["adjoint"][st]["trajectory"] = f_deck["adjoint"][st]["trajectory"][:2]
        with self.assertRaisesRegex(ValueError, "truncated adjoint trace"):
            VC.validate_and_score_deck(
                "m1b_surf",
                self.sealed["decks"]["m1b_surf"],
                f_deck,
                self.metas["m1b_surf"],
                self.colds["m1b_surf"],
                verbose=False,
                lam=self.lam,
                is_legacy_tuple=False,
            )

    def test_a2_pass2_rejects_inflated_surf_start0_fwd_budget_31_to_35(self):
        """Astra Pass-2 mutant f63cb94d: raising surf start_0 fwd/FD budget 31->35 despite 31-call trace & diff z."""
        mut_fin = self._with_full_bindings(self.finalists)
        f_deck = mut_fin["decks"]["m1b_surf"]
        f_deck["adjoint"]["start_0"]["fwd_evals"] = 35
        f_deck["fd_baseline"]["start_0"]["adj_fwd_budget"] = 35
        f_deck["fd_baseline"]["start_0"]["eval_matched"]["fwd_evals"] = 35
        with self.assertRaisesRegex(ValueError, "terminal trace counters"):
            VC.validate_and_score_deck(
                "m1b_surf",
                self.sealed["decks"]["m1b_surf"],
                f_deck,
                self.metas["m1b_surf"],
                self.colds["m1b_surf"],
                verbose=False,
                lam=self.lam,
                is_legacy_tuple=False,
            )
        # Even if attacker also bumps adj_traj[-1]["fwd_evals"] to 35, fd_traj check kills stale fe best_loss!
        f_deck["adjoint"]["start_0"]["trajectory"][-1]["fwd_evals"] = 35
        # Also forge a consistent seven-call line search to reach the FD checks.
        f_deck["adjoint"]["start_0"]["trajectory"][-1]["alpha"] = 2.**-5
        with self.assertRaisesRegex(ValueError, "fd_eval_matched missed better trace iterate"):
            VC.validate_and_score_deck(
                "m1b_surf",
                self.sealed["decks"]["m1b_surf"],
                f_deck,
                self.metas["m1b_surf"],
                self.colds["m1b_surf"],
                verbose=False,
                lam=self.lam,
                is_legacy_tuple=False,
            )
        # Even if attacker also updates fe best_total_loss to match fd, differing z vectors at fe_fwd==fd_fwd kills it!
        f_deck["fd_baseline"]["start_0"]["eval_matched"]["best_total_loss"] = f_deck["fd_baseline"]["start_0"]["best_total_loss"]
        with self.assertRaisesRegex(ValueError, "matched and extended vectors/losses differ"):
            VC.validate_and_score_deck(
                "m1b_surf",
                self.sealed["decks"]["m1b_surf"],
                f_deck,
                self.metas["m1b_surf"],
                self.colds["m1b_surf"],
                verbose=False,
                lam=self.lam,
                is_legacy_tuple=False,
            )

    def test_a2_pass2_rejects_matched_fd_vector_replaced_by_initial_guess(self):
        """Astra Pass-2 mutant b827ed6a: replacing matched FD vector with z_start while claiming lower best loss."""
        for d in C.DECKS:
            mut_fin = self._with_full_bindings(self.finalists)
            f_deck = mut_fin["decks"][d]
            mut_cold = copy.deepcopy(self.colds[d])
            for st in C.START_NAMES:
                z0 = list(self.sealed["decks"][d]["starts"][st]["z"])
                f_deck["fd_baseline"][st]["eval_matched"]["z"] = z0
                mut_cold[st]["fd_eval_matched"] = copy.deepcopy(mut_cold[st]["initial"])
            with self.assertRaisesRegex(ValueError, "claims lower loss than start but z == z_start"):
                VC.validate_and_score_deck(
                    d,
                    self.sealed["decks"][d],
                    f_deck,
                    self.metas[d],
                    mut_cold,
                    verbose=False,
                    lam=self.lam,
                    is_legacy_tuple=False,
                )

    def test_a2_pass2_rejects_selected_vector_loss_mismatch(self):
        """Replacing matched FD vector with another vector whose cold fit loss disagrees with claimed best loss."""
        mut_f = copy.deepcopy(self.finalists["decks"]["m1b_surf"])
        mut_cold = copy.deepcopy(self.colds["m1b_surf"])
        # Perturb z slightly so z != z_start, while cold evaluation still shows initial loss
        mut_f["fd_baseline"]["start_0"]["eval_matched"]["z"] = [1.0e-3] + [0.0] * 15
        mut_cold["start_0"]["fd_eval_matched"] = copy.deepcopy(mut_cold["start_0"]["initial"])
        with self.assertRaisesRegex(ValueError, "selected vector fit HS"):
            VC.validate_and_score_deck(
                "m1b_surf",
                self.sealed["decks"]["m1b_surf"],
                mut_f,
                self.metas["m1b_surf"],
                mut_cold,
                verbose=False,
                lam=self.lam,
                is_legacy_tuple=True,
            )

    # ---- Pass-3 Astra A2 regressions (3830bf42, 3d22e9d8, 95205732 + non-legacy eval_log checks) ----
    def test_a2_pass3_rejects_spot_start1_extended_copied_into_eval_matched_at_15_calls(self):
        """Astra Pass-3 mutant 3830bf42: copying spot start_1 35-call 16-coord z_final into eval_matched at 15 calls."""
        for is_leg in (True, False):
            if is_leg:
                mut_fin = copy.deepcopy(self.finalists)
                mut_cold = copy.deepcopy(self.colds["m1b_roi_surfspot_a"])
                ev_fn = None
            else:
                mut_fin, all_c, ev_fn = self._make_real_nonlegacy_bundle()
                mut_cold = all_c["m1b_roi_surfspot_a"]
            f_deck = mut_fin["decks"]["m1b_roi_surfspot_a"]
            fd1 = f_deck["fd_baseline"]["start_1"]
            fd1["eval_matched"]["z"] = list(fd1["z_final"])
            fd1["eval_matched"]["best_total_loss"] = fd1["best_total_loss"]
            fd1["eval_matched"]["best_hs_rmse_m"] = fd1["best_hs_rmse_m"]
            mut_cold["start_1"]["fd_eval_matched"] = copy.deepcopy(mut_cold["start_1"]["extended_2step_fd"])
            with self.assertRaisesRegex(ValueError, "impossible multi-coordinate matched FD vector"):
                VC.validate_and_score_deck(
                    "m1b_roi_surfspot_a",
                    self.sealed["decks"]["m1b_roi_surfspot_a"],
                    f_deck,
                    self.metas["m1b_roi_surfspot_a"],
                    mut_cold,
                    verbose=False,
                    lam=self.lam,
                    is_legacy_tuple=is_leg,
                    geom=self.geoms["m1b_roi_surfspot_a"],
                    eval_loss_fn=ev_fn,
                )

    def test_a2_pass3_rejects_spot_start1_z15_0p001_two_coord_vector_at_15_calls(self):
        """Astra Pass-3 mutant 3d22e9d8: perturbing matched FD z[15] from 0 to 0.001 at 15 calls."""
        for is_leg in (True, False):
            if is_leg:
                mut_fin = copy.deepcopy(self.finalists)
                mut_cold = copy.deepcopy(self.colds["m1b_roi_surfspot_a"])
                ev_fn = None
            else:
                mut_fin, all_c, ev_fn = self._make_real_nonlegacy_bundle()
                mut_cold = all_c["m1b_roi_surfspot_a"]
            f_deck = mut_fin["decks"]["m1b_roi_surfspot_a"]
            f_deck["fd_baseline"]["start_1"]["eval_matched"]["z"][15] = 0.001
            with self.assertRaisesRegex(ValueError, "impossible multi-coordinate matched FD vector"):
                VC.validate_and_score_deck(
                    "m1b_roi_surfspot_a",
                    self.sealed["decks"]["m1b_roi_surfspot_a"],
                    f_deck,
                    self.metas["m1b_roi_surfspot_a"],
                    mut_cold,
                    verbose=False,
                    lam=self.lam,
                    is_legacy_tuple=is_leg,
                    geom=self.geoms["m1b_roi_surfspot_a"],
                    eval_loss_fn=ev_fn,
                )

    def test_a2_pass3_rejects_unprobed_coord_or_wrong_step_at_15_calls(self):
        """Single-coord change on unprobed coord 14 at 15 calls OR wrong step 0.001 on coord 7 MUST fail."""
        mut_f1 = copy.deepcopy(self.finalists["decks"]["m1b_roi_surfspot_a"])
        z0 = list(self.sealed["decks"]["m1b_roi_surfspot_a"]["starts"]["start_1"]["z"])
        z_bad_coord = list(z0)
        z_bad_coord[14] += 0.05  # call 15 probes coords 0..13 only!
        mut_f1["fd_baseline"]["start_1"]["eval_matched"]["z"] = z_bad_coord
        with self.assertRaisesRegex(ValueError, "changed unprobed coord 14"):
            VC.validate_and_score_deck(
                "m1b_roi_surfspot_a",
                self.sealed["decks"]["m1b_roi_surfspot_a"],
                mut_f1,
                self.metas["m1b_roi_surfspot_a"],
                self.colds["m1b_roi_surfspot_a"],
                verbose=False,
                lam=self.lam,
                is_legacy_tuple=True,
            )

        mut_f2 = copy.deepcopy(self.finalists["decks"]["m1b_roi_surfspot_a"])
        z_bad_step = list(z0)
        z_bad_step[7] += 0.001  # wrong step size != 0.05!
        mut_f2["fd_baseline"]["start_1"]["eval_matched"]["z"] = z_bad_step
        with self.assertRaisesRegex(ValueError, "probe step"):
            VC.validate_and_score_deck(
                "m1b_roi_surfspot_a",
                self.sealed["decks"]["m1b_roi_surfspot_a"],
                mut_f2,
                self.metas["m1b_roi_surfspot_a"],
                self.colds["m1b_roi_surfspot_a"],
                verbose=False,
                lam=self.lam,
                is_legacy_tuple=True,
            )

    def test_a2_pass3_rejects_no_descent_direction_with_31_to_34_at_iter14(self):
        """Astra Pass-3 mutant 95205732: stop_reason='no_descent_direction' with fwd 31->34 at iter 14/14."""
        mut_fin = self._with_full_bindings(self.finalists)
        f_deck = mut_fin["decks"]["m1b_surf"]
        f_deck["adjoint"]["start_0"]["stop_reason"] = "no_descent_direction"
        f_deck["adjoint"]["start_0"]["fwd_evals"] = 34
        f_deck["fd_baseline"]["start_0"]["adj_fwd_budget"] = 34
        f_deck["fd_baseline"]["start_0"]["eval_matched"]["fwd_evals"] = 34
        with self.assertRaisesRegex(ValueError, "early stop 'no_descent_direction' impossible at last_iter=14"):
            VC.validate_and_score_deck(
                "m1b_surf",
                self.sealed["decks"]["m1b_surf"],
                f_deck,
                self.metas["m1b_surf"],
                self.colds["m1b_surf"],
                verbose=False,
                lam=self.lam,
                is_legacy_tuple=False,
            )
        # Even at iter 13/14 (1 iteration remaining), no_descent_direction precedes evaluation so d_fwd=3 MUST fail!
        f_deck["adjoint"]["start_0"]["max_iters"] = 15
        with self.assertRaisesRegex(ValueError, "precedes evaluation so extra evals"):
            VC.validate_and_score_deck(
                "m1b_surf",
                self.sealed["decks"]["m1b_surf"],
                f_deck,
                self.metas["m1b_surf"],
                self.colds["m1b_surf"],
                verbose=False,
                lam=self.lam,
                is_legacy_tuple=False,
            )

    def test_a2_pass3_nonlegacy_fd_eval_log_mandatory_order_and_prefix_best(self):
        """Non-legacy FD runs require eval_log, eval_loss_fn pin, ordered single-coord probes, and exact prefix best."""
        clean_fin, _, eval_fn = self._make_real_nonlegacy_bundle()
        # 1. Clean non-legacy object with real FD eval_log + eval_loss_fn passes structure validation cleanly
        VC.validate_finalists_structure(
            "m1b_roi_surfspot_a",
            self.sealed["decks"]["m1b_roi_surfspot_a"],
            clean_fin["decks"]["m1b_roi_surfspot_a"],
            self.metas["m1b_roi_surfspot_a"],
            lam=self.lam,
            is_legacy_tuple=False,
            geom=self.geoms["m1b_roi_surfspot_a"],
            eval_loss_fn=eval_fn,
        )

        # 2. Missing eval_log on non-legacy run -> FAIL
        mut_missing = copy.deepcopy(clean_fin["decks"]["m1b_roi_surfspot_a"])
        del mut_missing["fd_baseline"]["start_0"]["eval_log"]
        with self.assertRaisesRegex(ValueError, "missing mandatory non-legacy FD eval_log"):
            VC.validate_finalists_structure(
                "m1b_roi_surfspot_a",
                self.sealed["decks"]["m1b_roi_surfspot_a"],
                mut_missing,
                self.metas["m1b_roi_surfspot_a"],
                lam=self.lam,
                is_legacy_tuple=False,
                geom=self.geoms["m1b_roi_surfspot_a"],
                eval_loss_fn=eval_fn,
            )

        # 3. Missing eval_loss_fn on non-legacy run -> FAIL (never trust self-reported losses!)
        with self.assertRaisesRegex(ValueError, "missing mandatory eval_loss_fn"):
            VC.validate_finalists_structure(
                "m1b_roi_surfspot_a",
                self.sealed["decks"]["m1b_roi_surfspot_a"],
                clean_fin["decks"]["m1b_roi_surfspot_a"],
                self.metas["m1b_roi_surfspot_a"],
                lam=self.lam,
                is_legacy_tuple=False,
                geom=self.geoms["m1b_roi_surfspot_a"],
                eval_loss_fn=None,
            )

        # 4. Wrong probe order in eval_log (swap coord 0 and coord 1) -> FAIL
        mut_order = copy.deepcopy(clean_fin["decks"]["m1b_roi_surfspot_a"])
        elog = mut_order["fd_baseline"]["start_0"]["eval_log"]
        elog[1]["coord"], elog[2]["coord"] = 1, 0
        with self.assertRaisesRegex(ValueError, "probe order violation"):
            VC.validate_finalists_structure(
                "m1b_roi_surfspot_a",
                self.sealed["decks"]["m1b_roi_surfspot_a"],
                mut_order,
                self.metas["m1b_roi_surfspot_a"],
                lam=self.lam,
                is_legacy_tuple=False,
                geom=self.geoms["m1b_roi_surfspot_a"],
                eval_loss_fn=eval_fn,
            )

        # 5. eval_matched disagrees with deterministic prefix best of eval_log[:fe_fwd] -> FAIL
        mut_pref = copy.deepcopy(clean_fin["decks"]["m1b_roi_surfspot_a"])
        elog_p = mut_pref["fd_baseline"]["start_0"]["eval_log"]
        # Pick another valid eval inside prefix[:fe_fwd] (eval 1 = init) that is NOT the prefix best
        alt_rec = elog_p[0] if not E.exact_equal(elog_p[0]["z"], mut_pref["fd_baseline"]["start_0"]["eval_matched"]["z"]) else elog_p[1]
        mut_pref["fd_baseline"]["start_0"]["eval_matched"]["z"] = list(alt_rec["z"])
        mut_pref["fd_baseline"]["start_0"]["eval_matched"]["best_total_loss"] = float(alt_rec["total_loss"])
        mut_pref["fd_baseline"]["start_0"]["eval_matched"]["best_hs_rmse_m"] = float(alt_rec["hs_rmse_m"])
        with self.assertRaisesRegex(ValueError, "does not match deterministic prefix best|claims lower loss|missed better"):
            VC.validate_finalists_structure(
                "m1b_roi_surfspot_a",
                self.sealed["decks"]["m1b_roi_surfspot_a"],
                mut_pref,
                self.metas["m1b_roi_surfspot_a"],
                lam=self.lam,
                is_legacy_tuple=False,
                geom=self.geoms["m1b_roi_surfspot_a"],
                eval_loss_fn=eval_fn,
            )

    # ---- Pass-4 Opus A2-residual regressions (real-FD positive control, N1, N1c, N2, Nit 1) ----
    def test_a2_pass4_nonlegacy_real_fd_positive_control_both_decks(self):
        """Clean non-legacy positive control generated by REAL FD geometry passes BOTH decks end-to-end."""
        fin_nl, colds_nl, eval_fn = self._make_real_nonlegacy_bundle()
        fin_nl_sha = E.sha256_bytes(E.canonical_json_bytes(fin_nl))
        _, proj_sha, is_leg = VC.validate_evidence_bindings(
            self.sealed,
            self.sealed_sha,
            self.locked_sealed_sha,
            self.blind,
            self.blind_sha,
            self.locked_proj_sha,
            fin_nl,
            fin_nl_sha,
            self.oracle_sha,
        )
        self.assertEqual(proj_sha, self.locked_proj_sha)
        self.assertFalse(is_leg)
        for d in C.DECKS:
            deck_out, passed, _ = VC.validate_and_score_deck(
                d,
                self.sealed["decks"][d],
                fin_nl["decks"][d],
                self.metas[d],
                colds_nl[d],
                verbose=False,
                lam=self.lam,
                is_legacy_tuple=False,
                geom=self.geoms[d],
                eval_loss_fn=eval_fn,
            )
            self.assertTrue(passed, f"clean real-FD non-legacy deck {d} must pass")
            self.assertEqual(deck_out["deck_verdict"], "PASS")

    def test_a2_pass4_n1_rejects_extended_z_placed_as_ls_call18_legacy_and_nonlegacy(self):
        """Opus Pass-4 mutant N1: placing extended 2-step FD z_final at step-1 LS (call 18) MUST fail."""
        d = "m1b_surf"
        # 1. Legacy bfb8300e: ALL 3 surf starts rejected by step-1 0.4005 m geometric reachability bound
        for st in C.START_NAMES:
            mut_f = copy.deepcopy(self.finalists["decks"][d])
            mut_cold = copy.deepcopy(self.colds[d])
            fd_s = mut_f["fd_baseline"][st]
            fd_s["eval_matched"]["z"] = list(fd_s["z_final"])
            fd_s["eval_matched"]["best_total_loss"] = fd_s["best_total_loss"]
            fd_s["eval_matched"]["best_hs_rmse_m"] = fd_s["best_hs_rmse_m"]
            mut_cold[st]["fd_eval_matched"] = copy.deepcopy(mut_cold[st]["extended_2step_fd"])
            with self.assertRaisesRegex(ValueError, "exceeds step-1 geometric depth-step reachability"):
                VC.validate_and_score_deck(
                    d,
                    self.sealed["decks"][d],
                    mut_f,
                    self.metas[d],
                    mut_cold,
                    verbose=False,
                    lam=self.lam,
                    is_legacy_tuple=True,
                    geom=self.geoms[d],
                )

        # 2. Non-legacy: splicing extended z_final into eval_log call 18 (step-1 LS) with genuine oracle losses -> FAIL!
        fin_nl, colds_nl, eval_fn = self._make_real_nonlegacy_bundle()
        fd1 = fin_nl["decks"][d]["fd_baseline"]["start_1"]
        z_ext = list(fd1["z_final"])
        dl_e, hs_e = eval_fn(d, z_ext)
        tl_e = dl_e + VC.tikhonov_reg(z_ext, self.lam)
        fd1["eval_log"][17]["z"] = z_ext
        fd1["eval_log"][17]["data_loss"] = dl_e
        fd1["eval_log"][17]["total_loss"] = tl_e
        fd1["eval_log"][17]["hs_rmse_m"] = hs_e
        fd1["eval_matched"]["z"] = z_ext
        fd1["eval_matched"]["best_total_loss"] = tl_e
        fd1["eval_matched"]["best_hs_rmse_m"] = hs_e
        fd1["trajectory"][1]["data_loss"] = dl_e
        fd1["trajectory"][1]["total_loss"] = tl_e
        fd1["trajectory"][1]["hs_rmse_m"] = hs_e
        colds_nl[d]["start_1"]["fd_eval_matched"] = copy.deepcopy(colds_nl[d]["start_1"]["extended_2step_fd"])
        with self.assertRaisesRegex(ValueError, "LS z mismatch vs replayed FD geometry"):
            VC.validate_and_score_deck(
                d,
                self.sealed["decks"][d],
                fin_nl["decks"][d],
                self.metas[d],
                colds_nl[d],
                verbose=False,
                lam=self.lam,
                is_legacy_tuple=False,
                geom=self.geoms[d],
                eval_loss_fn=eval_fn,
            )

    def test_a2_pass4_n1c_rejects_adjoint_finalist_placed_as_fd_ls_call18_legacy_and_nonlegacy(self):
        """Opus Pass-4 mutant N1c: placing Adjoint finalist at FD step-1 LS (call 18) MUST fail."""
        d = "m1b_surf"
        # 1. Legacy bfb8300e: ALL 3 surf starts rejected by step-1 geometric reachability bound even with consistent monotonicity
        for st in C.START_NAMES:
            mut_f = copy.deepcopy(self.finalists["decks"][d])
            mut_cold = copy.deepcopy(self.colds[d])
            adj_s = mut_f["adjoint"][st]
            fd_s = mut_f["fd_baseline"][st]
            fd_s["eval_matched"]["z"] = list(adj_s["z_final"])
            fd_s["eval_matched"]["best_total_loss"] = adj_s["best_total_loss"]
            fd_s["eval_matched"]["best_hs_rmse_m"] = adj_s["best_hs_rmse_m"]
            fd_s["z_final"] = list(adj_s["z_final"])
            fd_s["best_total_loss"] = adj_s["best_total_loss"]
            fd_s["best_hs_rmse_m"] = adj_s["best_hs_rmse_m"]
            mut_cold[st]["fd_eval_matched"] = copy.deepcopy(mut_cold[st]["adjoint"])
            mut_cold[st]["extended_2step_fd"] = copy.deepcopy(mut_cold[st]["adjoint"])
            with self.assertRaisesRegex(ValueError, "exceeds step-1 geometric depth-step reachability"):
                VC.validate_and_score_deck(
                    d,
                    self.sealed["decks"][d],
                    mut_f,
                    self.metas[d],
                    mut_cold,
                    verbose=False,
                    lam=self.lam,
                    is_legacy_tuple=True,
                    geom=self.geoms[d],
                )

        # 2. Non-legacy: splicing Adjoint z_final into eval_log call 18 (step-1 LS) -> FAIL by geometry replay!
        fin_nl, colds_nl, eval_fn = self._make_real_nonlegacy_bundle()
        z_adj = list(fin_nl["decks"][d]["adjoint"]["start_1"]["z_final"])
        dl_a, hs_a = eval_fn(d, z_adj)
        tl_a = dl_a + VC.tikhonov_reg(z_adj, self.lam)
        fd1 = fin_nl["decks"][d]["fd_baseline"]["start_1"]
        fd1["eval_log"][17]["z"] = z_adj
        fd1["eval_log"][17]["data_loss"] = dl_a
        fd1["eval_log"][17]["total_loss"] = tl_a
        fd1["eval_log"][17]["hs_rmse_m"] = hs_a
        fd1["eval_matched"]["z"] = z_adj
        fd1["eval_matched"]["best_total_loss"] = tl_a
        fd1["eval_matched"]["best_hs_rmse_m"] = hs_a
        fd1["z_final"] = z_adj
        fd1["best_total_loss"] = tl_a
        fd1["best_hs_rmse_m"] = hs_a
        fd1["trajectory"][1]["data_loss"] = dl_a
        fd1["trajectory"][1]["total_loss"] = tl_a
        fd1["trajectory"][1]["hs_rmse_m"] = hs_a
        with self.assertRaisesRegex(ValueError, "LS z mismatch vs replayed FD geometry"):
            VC.validate_and_score_deck(
                d,
                self.sealed["decks"][d],
                fin_nl["decks"][d],
                self.metas[d],
                colds_nl[d],
                verbose=False,
                lam=self.lam,
                is_legacy_tuple=False,
                geom=self.geoms[d],
                eval_loss_fn=eval_fn,
            )

    def test_a2_pass4_n2_rejects_understated_fd_losses_above_initial(self):
        """Opus Pass-4 mutant N2: inflating probe/LS losses above initial loss to understate FD MUST fail loss pin."""
        for d in C.DECKS:
            fin_nl, colds_nl, eval_fn = self._make_real_nonlegacy_bundle()
            fd0 = fin_nl["decks"][d]["fd_baseline"]["start_0"]
            init_rec = fd0["eval_log"][0]
            init_tot = float(init_rec["total_loss"])
            init_dl = float(init_rec["data_loss"])
            init_hs = float(init_rec["hs_rmse_m"])
            # Fully self-consistent N2 tamper: inflate every non-init eval above init_tot AND sync traj/finalists to z_start
            for k in range(1, len(fd0["eval_log"])):
                rec = fd0["eval_log"][k]
                reg_k = VC.tikhonov_reg(rec["z"], self.lam)
                fake_tot = init_tot + 5.0e-4 * k
                fake_dl = fake_tot - reg_k
                rec["data_loss"] = fake_dl
                rec["total_loss"] = fake_tot
                rec["hs_rmse_m"] = float(np.sqrt(2.0 * fake_dl))
            for row in fd0["trajectory"][1:]:
                row["data_loss"] = init_dl
                row["total_loss"] = init_tot
                row["hs_rmse_m"] = init_hs
            fd0["eval_matched"]["z"] = list(init_rec["z"])
            fd0["eval_matched"]["best_total_loss"] = init_tot
            fd0["eval_matched"]["best_hs_rmse_m"] = init_hs
            fd0["z_final"] = list(init_rec["z"])
            fd0["best_total_loss"] = init_tot
            fd0["best_hs_rmse_m"] = init_hs
            colds_nl[d]["start_0"]["fd_eval_matched"] = copy.deepcopy(colds_nl[d]["start_0"]["initial"])
            colds_nl[d]["start_0"]["extended_2step_fd"] = copy.deepcopy(colds_nl[d]["start_0"]["initial"])
            with self.assertRaisesRegex(ValueError, "loss pin mismatch"):
                VC.validate_and_score_deck(
                    d,
                    self.sealed["decks"][d],
                    fin_nl["decks"][d],
                    self.metas[d],
                    colds_nl[d],
                    verbose=False,
                    lam=self.lam,
                    is_legacy_tuple=False,
                    geom=self.geoms[d],
                    eval_loss_fn=eval_fn,
                )

    def test_a2_pass4_nit1_lbfgs_reset_paths_accepted_and_illegal_rejected(self):
        """Opus Pass-4 Nit 1: all 3 legal L-BFGS reset paths pass cleanly while illegal resets & 95205732 fail."""
        d = "m1b_surf"

        # Legal path 1: earlier reset at iter 5, accepted iters 1..4 & 6..14, stop_reason='max_iters', d_fwd=0, d_bwd=0
        fin1, _, eval_fn = self._make_real_nonlegacy_bundle()
        adj1 = fin1["decks"][d]["adjoint"]["start_1"]
        adj1["trajectory"] = [r for r in adj1["trajectory"] if r["iter"] != 5]
        for r in adj1["trajectory"]:
            if r["iter"] >= 6:
                r["fwd_evals"] = int(r["fwd_evals"]) + 6  # Replace a (1,1) step with a (7,1) reset.
        adj1["fwd_evals"] = int(adj1["trajectory"][-1]["fwd_evals"])
        adj1["bwd_evals"] = int(adj1["trajectory"][-1]["bwd_evals"])
        adj1["reset_iters"] = [5]
        adj1["lbfgs_resets"] = 1
        fin1["decks"][d]["fd_baseline"]["start_1"] = self._run_real_fd_on_oracle(
            d, "start_1", int(adj1["fwd_evals"]), eval_fn
        )
        VC.validate_finalists_structure(
            d, self.sealed["decks"][d], fin1["decks"][d], self.metas[d],
            lam=self.lam, is_legacy_tuple=False, geom=self.geoms[d], eval_loss_fn=eval_fn,
        )

        # Legal path 2: reset at final iter 14, accepted iters 1..13, stop_reason='max_iters', d_fwd=7, d_bwd=1
        fin2, _, eval_fn2 = self._make_real_nonlegacy_bundle()
        adj2 = fin2["decks"][d]["adjoint"]["start_0"]
        adj2["trajectory"] = adj2["trajectory"][:-1]  # last_it = 13
        adj2["reset_iters"] = [14]
        adj2["lbfgs_resets"] = 1
        adj2["fwd_evals"] = int(adj2["trajectory"][-1]["fwd_evals"]) + 7
        adj2["bwd_evals"] = int(adj2["trajectory"][-1]["bwd_evals"]) + 1
        adj2["final_data_loss"] = float(adj2["trajectory"][-1]["data_loss"])
        adj2["best_total_loss"] = min(float(r["total_loss"]) for r in adj2["trajectory"])
        fin2["decks"][d]["fd_baseline"]["start_0"] = self._run_real_fd_on_oracle(
            d, "start_0", int(adj2["fwd_evals"]), eval_fn2
        )
        VC.validate_finalists_structure(
            d, self.sealed["decks"][d], fin2["decks"][d], self.metas[d],
            lam=self.lam, is_legacy_tuple=False, geom=self.geoms[d], eval_loss_fn=eval_fn2,
        )

        # Legal path 3: reset at iter 13 then no_descent_direction at iter 14 (d_fwd=7, d_bwd=1)
        fin3, _, eval_fn3 = self._make_real_nonlegacy_bundle()
        adj3 = fin3["decks"][d]["adjoint"]["start_0"]
        adj3["trajectory"] = adj3["trajectory"][:-2]  # last_it = 12
        adj3["reset_iters"] = [13]
        adj3["lbfgs_resets"] = 1
        adj3["stop_reason"] = "no_descent_direction"
        adj3["fwd_evals"] = int(adj3["trajectory"][-1]["fwd_evals"]) + 7
        adj3["bwd_evals"] = int(adj3["trajectory"][-1]["bwd_evals"]) + 1
        adj3["final_data_loss"] = float(adj3["trajectory"][-1]["data_loss"])
        adj3["best_total_loss"] = min(float(r["total_loss"]) for r in adj3["trajectory"])
        fin3["decks"][d]["fd_baseline"]["start_0"] = self._run_real_fd_on_oracle(
            d, "start_0", int(adj3["fwd_evals"]), eval_fn3
        )
        VC.validate_finalists_structure(
            d, self.sealed["decks"][d], fin3["decks"][d], self.metas[d],
            lam=self.lam, is_legacy_tuple=False, geom=self.geoms[d], eval_loss_fn=eval_fn3,
        )

        # Legal path 4: reset at iter 12 then line_search_exhausted at iter 13 (d_fwd=14, d_bwd=2)
        fin4, _, eval_fn4 = self._make_real_nonlegacy_bundle()
        adj4 = fin4["decks"][d]["adjoint"]["start_0"]
        adj4["trajectory"] = adj4["trajectory"][:-3]  # last_it = 11
        adj4["reset_iters"] = [12]
        adj4["lbfgs_resets"] = 1
        adj4["stop_reason"] = "line_search_exhausted"
        adj4["fwd_evals"] = int(adj4["trajectory"][-1]["fwd_evals"]) + 14
        adj4["bwd_evals"] = int(adj4["trajectory"][-1]["bwd_evals"]) + 2
        adj4["final_data_loss"] = float(adj4["trajectory"][-1]["data_loss"])
        adj4["best_total_loss"] = min(float(r["total_loss"]) for r in adj4["trajectory"])
        fin4["decks"][d]["fd_baseline"]["start_0"] = self._run_real_fd_on_oracle(
            d, "start_0", int(adj4["fwd_evals"]), eval_fn4
        )
        VC.validate_finalists_structure(
            d, self.sealed["decks"][d], fin4["decks"][d], self.metas[d],
            lam=self.lam, is_legacy_tuple=False, geom=self.geoms[d], eval_loss_fn=eval_fn4,
        )

        # Illegal path A: back-to-back resets [5, 6] (s_hist empty after iter 5 reset!) even with (7,1) jump -> FAIL
        fin_bad = copy.deepcopy(fin1)
        adj_bad = fin_bad["decks"][d]["adjoint"]["start_1"]
        adj_bad["trajectory"] = [r for r in adj_bad["trajectory"] if r["iter"] != 6]
        for r in adj_bad["trajectory"]:
            if r["iter"] >= 7:
                r["fwd_evals"] = int(r["fwd_evals"]) + 6  # Replace a (1,1) step with a (7,1) reset.
        adj_bad["fwd_evals"] = int(adj_bad["trajectory"][-1]["fwd_evals"])
        adj_bad["bwd_evals"] = int(adj_bad["trajectory"][-1]["bwd_evals"])
        adj_bad["reset_iters"] = [5, 6]
        adj_bad["lbfgs_resets"] = 2
        fin_bad["decks"][d]["fd_baseline"]["start_1"] = self._run_real_fd_on_oracle(
            d, "start_1", int(adj_bad["fwd_evals"]), eval_fn
        )
        with self.assertRaisesRegex(ValueError, "illegal L-BFGS reset"):
            VC.validate_finalists_structure(
                d, self.sealed["decks"][d], fin_bad["decks"][d], self.metas[d],
                lam=self.lam, is_legacy_tuple=False, geom=self.geoms[d], eval_loss_fn=eval_fn,
            )

        # Illegal path C: fabricated reset at iter 5 WITHOUT the (7,1) counter jump across iter 4->6 -> FAIL
        fin_bad_c, _, eval_fn_c = self._make_real_nonlegacy_bundle()
        adj_bad_c = fin_bad_c["decks"][d]["adjoint"]["start_0"]
        adj_bad_c["trajectory"] = [r for r in adj_bad_c["trajectory"] if r["iter"] != 5]
        adj_bad_c["reset_iters"] = [5]
        adj_bad_c["lbfgs_resets"] = 1
        with self.assertRaisesRegex(ValueError, "counter jump .* too small"):
            VC.validate_finalists_structure(
                d, self.sealed["decks"][d], fin_bad_c["decks"][d], self.metas[d],
                lam=self.lam, is_legacy_tuple=False, geom=self.geoms[d], eval_loss_fn=eval_fn_c,
            )

        # Illegal path B: 95205732 variant with reset claimed at iter 15 & max_iters=16 still fails on (3,0) != (7,1)!
        fin_bad2 = copy.deepcopy(fin3)
        adj_bad2 = fin_bad2["decks"][d]["adjoint"]["start_0"]
        adj_bad2["fwd_evals"] = int(adj_bad2["trajectory"][-1]["fwd_evals"]) + 3
        adj_bad2["bwd_evals"] = int(adj_bad2["trajectory"][-1]["bwd_evals"])
        fin_bad2["decks"][d]["fd_baseline"]["start_0"]["adj_fwd_budget"] = adj_bad2["fwd_evals"]
        fin_bad2["decks"][d]["fd_baseline"]["start_0"]["eval_matched"]["fwd_evals"] = adj_bad2["fwd_evals"]
        with self.assertRaisesRegex(ValueError, "must equal tail_resets block"):
            VC.validate_finalists_structure(
                d, self.sealed["decks"][d], fin_bad2["decks"][d], self.metas[d],
                lam=self.lam, is_legacy_tuple=False, geom=self.geoms[d], eval_loss_fn=eval_fn3,
            )

    def test_a2_rejects_dirty_working_tree(self):
        orig_fn = C.git_head_clean
        try:
            C.git_head_clean = lambda: ("0" * 40, True)
            with self.assertRaisesRegex(ValueError, "refusing dirty working tree"):
                VC.verify_all()
        finally:
            C.git_head_clean = orig_fn

    # ---- A3: Fail-closed spectrum & Hsig readers ----
    def test_a3_rejects_all_negative_and_nan_spectrum_hotfile(self):
        meta = self.metas["m1b_surf"]
        mxc, myc = int(meta["mxc"]), int(meta["myc"])
        mdc, msc = int(meta["mdc"]), int(meta["msc"])
        kgrpnt = np.array(meta["kgrpnt"], dtype=np.int32).reshape(myc, mxc)
        roi = self.sealed["decks"]["m1b_surf"]["obs_roi_pts"]
        with tempfile.TemporaryDirectory(dir=C.DATA) as td:
            neg_hot = Path(td) / "neg.hot"
            _write_minimal_hotfile(neg_hot, mxc, myc, mdc, msc, kgrpnt, -1.0e-3)
            with self.assertRaisesRegex(ValueError, "negative spectral action"):
                C.hs_from_hotfile(neg_hot, meta, roi_pts=roi)

            nan_hot = Path(td) / "nan.hot"
            _write_minimal_hotfile(nan_hot, mxc, myc, mdc, msc, kgrpnt, float("nan"))
            with self.assertRaisesRegex(ValueError, "nonfinite spectral action"):
                C.hs_from_hotfile(nan_hot, meta, roi_pts=roi)

            pos_hot = Path(td) / "pos.hot"
            _write_minimal_hotfile(pos_hot, mxc, myc, mdc, msc, kgrpnt, 1.0e-3)
            hs = C.hs_from_hotfile(pos_hot, meta, roi_pts=roi)
            self.assertTrue(bool(np.all(np.isfinite(hs[roi]))) and bool(np.all(hs[roi] > 0.0)))

    def test_a3_rejects_nan_and_negative_hsig_in_mat_roi(self):
        meta = self.metas["m1b_surf"]
        mxc, myc = int(meta["mxc"]), int(meta["myc"])
        kgrpnt = np.array(meta["kgrpnt"], dtype=np.int32).reshape(myc, mxc)
        roi = self.sealed["decks"]["m1b_surf"]["obs_roi_pts"]
        slot_target = 621 if 621 in roi else int(roi[0])
        ys, xs = np.where(kgrpnt == slot_target + 1)
        self.assertEqual(len(ys), 1)
        ty, tx = int(ys[0]), int(xs[0])

        base_arr = np.full((myc, mxc), 1.5, dtype=np.float32)
        with tempfile.TemporaryDirectory(dir=C.DATA) as td:
            mat_nan = Path(td) / "nan_roi.mat"
            arr_nan = base_arr.copy()
            arr_nan[ty, tx] = np.float32("nan")
            _write_minimal_mat5_hsig(mat_nan, arr_nan)
            with self.assertRaisesRegex(ValueError, "invalid/missing mat Hsig"):
                C.hs_from_mat(mat_nan, meta, roi_pts=roi)
            with self.assertRaisesRegex(ValueError, "invalid/missing mat Hsig"):
                C.hs_from_mat(mat_nan, meta, roi_pts=None)

            mat_neg = Path(td) / "neg_roi.mat"
            arr_neg = base_arr.copy()
            arr_neg[ty, tx] = np.float32(-0.25)
            _write_minimal_mat5_hsig(mat_neg, arr_neg)
            with self.assertRaisesRegex(ValueError, "invalid mat Hsig"):
                C.hs_from_mat(mat_neg, meta, roi_pts=roi)

            mat_ok = Path(td) / "ok.mat"
            _write_minimal_mat5_hsig(mat_ok, base_arr)
            hs = C.hs_from_mat(mat_ok, meta, roi_pts=roi)
            self.assertAlmostEqual(float(hs[slot_target]), 1.5, places=6)


if __name__ == "__main__":
    unittest.main(verbosity=2)
