"""Mutant rejection suite for v3.1.0 summary/release receipt validators (0 GPU, standalone).

Proves every Astra Pass-2 compound & isolated mutant (and additional schema/numeric tampers)
is rejected by verify_v31.py and summary.py, while clean receipts pass.
"""
import ast
import copy
import os
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(HERE), str(ROOT)]
from tests.lib import swg_evidence as E
import verify_v31 as V

HEAD = "2c18bde5dbda13d78c47a39bba7358d4fa2a3e1e"


def _canonical_proof():
    return {
        "lta": {
            "K": 4, "slice": "m1pos",
            "inputs": {"INPUT": "a" * 64, "dep": "b" * 64},
            "hot": ["1" * 64, "1" * 64], "reference": "2" * 64,
            "counters": {"triad_active": 754, "wind_tasks": 0},
        },
        "lta_off": {
            "K": 4, "slice": "coastal",
            "inputs": {"INPUT": "c" * 64, "dep": "b" * 64},
            "hot": ["3" * 64, "3" * 64], "reference": "4" * 64,
            "counters": [768, 0, 0, 0, 768, 0, 0, 31056, 13647, 0, 0, 0],
        },
        "varwi_westh": {
            "K": 4, "slice": "m1pos",
            "inputs": {"INPUT": "d" * 64, "dep": "b" * 64, "wnd": "e" * 64},
            "hot": ["5" * 64, "5" * 64], "reference": "6" * 64,
            "counters": {"wind_tasks": 768, "wcap_active": 576, "swind3": 0},
        },
        "varwi_komen": {
            "K": 4, "slice": "m1pos",
            "inputs": {"INPUT": "f" * 64, "dep": "b" * 64, "wnd": "e" * 64},
            "hot": ["7" * 64, "7" * 64], "reference": "8" * 64,
            "counters": {"wind_tasks": 768, "swind3": 576, "wcap_komen": 576, "snl2_tasks": 576},
        },
        "komen10": {"K": 10, "reference": "a1" * 32},
        "komen25": {"K": 25, "reference": "a2" * 32},
        "westh15": {"K": 15, "reference": "b1" * 32},
        "westh25": {"K": 25, "reference": "b2" * 32},
    }


def _canonical_target3():
    rows = {}
    deck_idx = {"lta": 0, "varwi_westh": 1, "varwi_komen": 2}
    for deck, spec in V.TARGET3_SPECS.items():
        di = deck_idx[deck]
        for bi, (B, G) in enumerate(V.TARGET3_BG):
            vjp = {
                "depth": {
                    "l2": (0.8 + 0.25 * di + 0.07 * bi) * 1e-7,
                    "cos": 0.99999999999999,
                    "shape": [G, 64],
                },
            }
            if "wind" in spec["params"]:
                vjp["wind"] = {
                    "l2": (1.1 + 0.2 * di + 0.05 * bi) * 1e-7,
                    "cos": 0.99999999999999,
                    "shape": [B, 2, 64],
                }
            row = {
                "deck": deck, "B": B, "G": G,
                "varwi": spec["varwi"], "itriad": spec["itriad"],
                "iwind": spec["iwind"], "iwcap": spec["iwcap"], "iquad": spec["iquad"],
                "mode": spec["mode"],
                "case0_oracle_compared": 48384,
                "batch_cpu_gpu_compared": B * 48384,
                "plan": {
                    "backend": "cuda", "mode": spec["mode"],
                    "k_mode": "forced", "checkpoint_policy": "revolve", "checkpoint_slots": 3,
                    "batch_size": B, "n_groups": G, "varwi": spec["varwi"], "varfr": False,
                    "fits_vram": True, "max_iterations": 4,
                    "n_points": 64, "mdc": 24, "msc": 32, "n_roi": 63, "n_bc_points": 7,
                    "forward_arena_bytes": 400000, "checkpoint_bytes": 1200000,
                    "workspace_bytes": 1200000, "bar_bytes": 450000,
                    "host_pinned_bytes": 0, "device_bytes": 4096000,
                },
                "receipt": {
                    "status": 0, "status_name": "SWG_ADJ_OK", "detail": "",
                    "k_executed": 4, "mode_requested": spec["mode"], "mode_executed": spec["mode"],
                    "silent_fallback_occurred": False, "ift_converged": False,
                    "n_replay_mismatches": 0, "n_delta_nonfinite": 0,
                    "n_pivot_guards": 0, "n_singularity_guards": 0, "n_dir_dspr_illcond": 0,
                    "g4_terminal_zero": False, "g4_action_weighted_ratio": 2.6,
                    "g4_raw_max_cotangent": 2.5e9, "tail_increment_ratio": 0.15,
                    "stream_handle_observed": 94178134314848,
                    "max_delta_diag_ratio": 1.11 if spec["expect_dia_active"] else 0.0,
                    "n_delta_clamped": 26109 if spec["expect_dia_active"] else 0,
                    "n_floor_dia": 11467 if spec["expect_dia_active"] else 0,
                    "n_floor_dcta": 58671 if spec["expect_dcta_active"] else 0,
                },
                "vjp": vjp,
            }
            if B == 1:
                fd_key, fd_param, fd_h = spec["b1_fd"]
                if deck == "lta":
                    ad_val, fd_val = 31.651188221945194, 31.65155252328873
                elif deck == "varwi_westh":
                    ad_val, fd_val = -1.087559876251327, -1.0861004939547076
                else:
                    ad_val, fd_val = -0.6054293515086726, -0.6056960174532833
                row[fd_key] = {
                    "param": fd_param, "h": fd_h,
                    "ad_gpu": ad_val, "fd": fd_val,
                    "rel_err": abs(ad_val - fd_val) / abs(fd_val),
                }
            rows[f"{deck}_B{B}_G{G}"] = row
    rows["lta_negative_control"] = {
        "itriad_off": 0,
        "ac2_bit_diffs_vs_lta": 24007,
        "depth_grad_rel_diff_vs_lta": 0.9124538417765659,
        "passed": True,
    }
    return rows


def _canonical_thresh_r():
    return {
        "komen25_K10": {
            "deck": "komen25", "K": 10, "oracle_deck": "komen10",
            "oracle_compared": 48384, "cpu_gpu_compared": 48384,
            "depth_l2": 7.79e-8, "depth_cos": 0.999999999999997,
            "g4": 3.613, "max_delta_ratio": 2.419,
        },
        "komen25_K25": {
            "deck": "komen25", "K": 25, "oracle_deck": "komen25",
            "oracle_compared": 48384, "cpu_gpu_compared": 48384,
            "depth_l2": 1.22e-7, "depth_cos": 0.999999999999993,
            "g4": 3.604, "max_delta_ratio": 3.736,
        },
        "westh25_K15": {
            "deck": "westh25", "K": 15, "oracle_deck": "westh15",
            "oracle_compared": 48384, "cpu_gpu_compared": 48384,
            "depth_l2": 9.86e-8, "depth_cos": 0.999999999999996,
            "g4": 3.649, "max_delta_ratio": 4.609,
        },
        "westh25_K25": {
            "deck": "westh25", "K": 25, "oracle_deck": "westh25",
            "oracle_compared": 48384, "cpu_gpu_compared": 48384,
            "depth_l2": 9.05e-8, "depth_cos": 0.999999999999996,
            "g4": 3.652, "max_delta_ratio": 4.609,
        },
    }


def _canonical_thresh_shift():
    def mk(deck, direction, K, bypassed, shifted, srows, hs_imp, tm01_disc, tm01_imp):
        bypass = 100.0 * bypassed / (bypassed + shifted)
        bias = abs(tm01_imp - tm01_disc) / abs(tm01_disc) if tm01_disc != 0.0 else 0.0
        return {
            "deck": deck, "dir": direction, "K": K,
            "blocks_bypassed": bypassed, "blocks_shifted": shifted,
            "bypass_pct": bypass, "shifted_rows": srows,
            "hs_imp": hs_imp, "hs_vjp": hs_imp,
            "tm01_disc": tm01_disc, "tm01_imp": tm01_imp, "tm01_vjp": tm01_imp,
            "tm01_bias_rel": bias,
            "g2_hs": 5e-16, "g2_tm01": 1.5e-15,
            "g4_hs": 1.0, "g4_tm01": 1.003,
            "n_delta_nonfinite": 0,
        }

    return {
        "build": HEAD[:12], "r": 0.5,
        "a1_nf_max_tested": 40000, "n1_nonpositive_diag_rejected": True, "passed": True,
        "cases": [
            mk("komen25", "gaussian", 10, 54919, 377, 809, 0.7631, 2.04830977349749, 2.04839856707477),
            mk("westh25", "gaussian", 15, 82321, 3695, 10578, 0.7474, 2.26684540432598, 2.26361632275144),
            mk("westh25", "gaussian", 25, 140232, 7224, 20625, 0.7484, 0.0, 2.27900278633413),
            mk("komen25", "uniform", 10, 54919, 377, 809, 1.1696, 2.94981640765216, 2.95007323687207),
            mk("westh25", "uniform", 15, 82321, 3695, 10578, 1.1457, 3.25186048212854, 3.24316715591462),
            mk("westh25", "uniform", 25, 140232, 7224, 20625, 1.1469, 0.0, 3.25718609199437),
        ],
    }


def _canonical_reuse():
    return {k: True for k in V.REUSE_KEYS}


class TestSummaryMutants(unittest.TestCase):
    def setUp(self):
        self.proof = _canonical_proof()
        self.t3 = _canonical_target3()
        self.tr = _canonical_thresh_r()
        self.ts = _canonical_thresh_shift()
        self.ru = _canonical_reuse()

    def test_canonical_baseline_passes(self):
        V.validate_target3(self.t3, self.proof)
        V.validate_thresh_r(self.tr, self.proof)
        V.validate_thresh_shift(self.ts, HEAD)
        V.validate_reuse(self.ru)

    def test_astra_pass2_compound_four_way_substitution_killed(self):
        # Exact Pass-2 compound mutant from diff-v31-core-astra-2026-12-21.md:45.
        t3 = copy.deepcopy(self.t3)
        t3["varwi_komen_B4_G4"] = copy.deepcopy(t3["varwi_komen_B4_G1"])
        t3["lta_B1_G1"] = copy.deepcopy(t3["lta_B4_G1"])
        tr = copy.deepcopy(self.tr)
        tr["komen25_K10"] = copy.deepcopy(tr["komen25_K25"])
        ts = copy.deepcopy(self.ts)
        ts["cases"][0]["blocks_bypassed"] = 0
        with self.assertRaises(AssertionError):
            V.validate_target3(t3, self.proof)
        with self.assertRaises(AssertionError):
            V.validate_thresh_r(tr, self.proof)
        with self.assertRaises(AssertionError):
            V.validate_thresh_shift(ts, HEAD)

    def test_target3_isolated_mutants(self):
        mutants = [
            ("sub_komen_B4G4_with_B4G1", lambda t, p: t.__setitem__("varwi_komen_B4_G4", copy.deepcopy(t["varwi_komen_B4_G1"]))),
            ("sub_lta_B1G1_with_B4G1", lambda t, p: t.__setitem__("lta_B1_G1", copy.deepcopy(t["lta_B4_G1"]))),
            ("missing_key", lambda t, p: t.pop("varwi_komen_B4_G4")),
            ("extra_key", lambda t, p: t.__setitem__("bogus_B1_G1", copy.deepcopy(t["lta_B1_G1"]))),
            ("wrong_deck", lambda t, p: t["lta_B1_G1"].__setitem__("deck", "warm")),
            ("wrong_B", lambda t, p: t["lta_B4_G1"].__setitem__("B", 1)),
            ("bool_B", lambda t, p: t["lta_B1_G1"].__setitem__("B", True)),
            ("wrong_G", lambda t, p: t["varwi_komen_B4_G4"].__setitem__("G", 1)),
            ("lta_itriad_0", lambda t, p: t["lta_B1_G1"].__setitem__("itriad", 0)),
            ("westh_varwi_false", lambda t, p: t["varwi_westh_B1_G1"].__setitem__("varwi", False)),
            ("westh_iwind_3", lambda t, p: t["varwi_westh_B1_G1"].__setitem__("iwind", 3)),
            ("komen_iquad_0", lambda t, p: t["varwi_komen_B1_G1"].__setitem__("iquad", 0)),
            ("komen_mode_discrete", lambda t, p: t["varwi_komen_B1_G1"].__setitem__("mode", "discrete")),
            ("plan_backend_cpu", lambda t, p: t["lta_B1_G1"]["plan"].__setitem__("backend", "cpu")),
            ("plan_k_mode_natural", lambda t, p: t["lta_B1_G1"]["plan"].__setitem__("k_mode", "natural")),
            ("plan_policy_full_tape", lambda t, p: t["varwi_westh_B1_G1"]["plan"].__setitem__("checkpoint_policy", "full_tape")),
            ("plan_slots_zero", lambda t, p: t["varwi_komen_B1_G1"]["plan"].__setitem__("checkpoint_slots", 0)),
            ("plan_varfr_true", lambda t, p: t["lta_B1_G1"]["plan"].__setitem__("varfr", True)),
            ("plan_host_pinned_nonzero", lambda t, p: t["lta_B1_G1"]["plan"].__setitem__("host_pinned_bytes", 4096)),
            ("plan_n_bc_points_wrong", lambda t, p: t["lta_B1_G1"]["plan"].__setitem__("n_bc_points", 0)),
            ("plan_device_bytes_below_sum", lambda t, p: t["lta_B1_G1"]["plan"].__setitem__("device_bytes", 1000)),
            ("plan_n_groups_mismatch", lambda t, p: t["varwi_komen_B4_G4"]["plan"].__setitem__("n_groups", 1)),
            ("plan_batch_mismatch", lambda t, p: t["varwi_westh_B4_G1"]["plan"].__setitem__("batch_size", 1)),
            ("plan_fits_vram_false", lambda t, p: t["lta_B1_G1"]["plan"].__setitem__("fits_vram", False)),
            ("plan_max_iter_wrong", lambda t, p: t["lta_B1_G1"]["plan"].__setitem__("max_iterations", 2)),
            ("plan_shrunk_grid_1bin", lambda t, p: (
                t["lta_B1_G1"]["plan"].update(n_points=2, mdc=1, msc=1, n_roi=1),
                t["lta_B1_G1"].update(case0_oracle_compared=1, batch_cpu_gpu_compared=1),
                t["lta_B1_G1"]["vjp"]["depth"].__setitem__("shape", [1, 2]),
            )),
            ("case0_oracle_zero", lambda t, p: t["lta_B1_G1"].__setitem__("case0_oracle_compared", 0)),
            ("batch_compared_too_small", lambda t, p: t["lta_B4_G1"].__setitem__("batch_cpu_gpu_compared", 48384)),
            ("injected_oracle_diffs", lambda t, p: t["lta_B1_G1"].__setitem__("oracle_diffs", 1)),
            ("injected_ok_false", lambda t, p: t["lta_B1_G1"].__setitem__("ok", False)),
            ("receipt_status_neg1", lambda t, p: t["lta_B1_G1"]["receipt"].__setitem__("status", -1)),
            ("receipt_status_name", lambda t, p: t["lta_B1_G1"]["receipt"].__setitem__("status_name", "SWG_ADJ_E_INTERNAL")),
            ("receipt_detail_nonempty", lambda t, p: t["lta_B1_G1"]["receipt"].__setitem__("detail", "fallback")),
            ("receipt_pivot_guard_nonzero", lambda t, p: t["lta_B1_G1"]["receipt"].__setitem__("n_pivot_guards", 1)),
            ("receipt_stream_zero", lambda t, p: t["lta_B1_G1"]["receipt"].__setitem__("stream_handle_observed", 0)),
            ("receipt_komen_dia_inactive", lambda t, p: t["varwi_komen_B1_G1"]["receipt"].__setitem__("n_delta_clamped", 0)),
            ("receipt_westh_dcta_inactive", lambda t, p: t["varwi_westh_B1_G1"]["receipt"].__setitem__("n_floor_dcta", 0)),
            ("receipt_k_executed", lambda t, p: t["lta_B1_G1"]["receipt"].__setitem__("k_executed", 3)),
            ("receipt_replay_mismatch", lambda t, p: t["lta_B1_G1"]["receipt"].__setitem__("n_replay_mismatches", 1)),
            ("receipt_delta_nonfinite", lambda t, p: t["varwi_komen_B1_G1"]["receipt"].__setitem__("n_delta_nonfinite", 1)),
            ("receipt_silent_fallback", lambda t, p: t["lta_B1_G1"]["receipt"].__setitem__("silent_fallback_occurred", True)),
            ("receipt_g4_zero", lambda t, p: t["lta_B1_G1"]["receipt"].__setitem__("g4_action_weighted_ratio", 0.0)),
            ("receipt_g4_huge", lambda t, p: t["lta_B1_G1"]["receipt"].__setitem__("g4_action_weighted_ratio", 2e6)),
            ("empty_vjp", lambda t, p: t["lta_B1_G1"].__setitem__("vjp", {})),
            ("missing_wind_vjp", lambda t, p: t["varwi_westh_B1_G1"]["vjp"].pop("wind")),
            ("vjp_l2_1e5", lambda t, p: t["varwi_komen_B1_G1"]["vjp"]["depth"].__setitem__("l2", 1e-5)),
            ("vjp_l2_above_2e7", lambda t, p: t["lta_B1_G1"]["vjp"]["depth"].__setitem__("l2", 2.1e-7)),
            ("vjp_l2_nan", lambda t, p: t["lta_B1_G1"]["vjp"]["depth"].__setitem__("l2", float("nan"))),
            ("vjp_cos_low", lambda t, p: t["lta_B1_G1"]["vjp"]["depth"].__setitem__("cos", 0.99)),
            ("vjp_shape_wrong_G", lambda t, p: t["varwi_komen_B4_G4"]["vjp"]["depth"].__setitem__("shape", [1, 64])),
            ("vjp_shape_wrong_B", lambda t, p: t["varwi_komen_B4_G1"]["vjp"]["wind"].__setitem__("shape", [1, 2, 64])),
            ("vjp_copy_komen_to_westh", lambda t, p: t["varwi_westh_B1_G1"].__setitem__(
                "vjp", copy.deepcopy(t["varwi_komen_B1_G1"]["vjp"]))),
            ("missing_b1_depth_fd", lambda t, p: t["lta_B1_G1"].pop("depth_fd")),
            ("missing_b1_wind_fd", lambda t, p: t["varwi_westh_B1_G1"].pop("wind_fd")),
            ("b1_fd_rel_err_high", lambda t, p: t["lta_B1_G1"]["depth_fd"].update(ad_gpu=32.0, rel_err=abs(32.0 - 31.65155252328873) / 31.65155252328873)),
            ("b1_fd_forged_rel_err", lambda t, p: t["lta_B1_G1"]["depth_fd"].__setitem__("ad_gpu", 40.0)),
            ("b1_fd_wrong_param", lambda t, p: t["varwi_komen_B1_G1"]["wind_fd"].__setitem__("param", "depth")),
            ("b1_fd_zero_h", lambda t, p: t["lta_B1_G1"]["depth_fd"].__setitem__("h", 0.0)),
            ("b1_fd_lta_wrong_h", lambda t, p: t["lta_B1_G1"]["depth_fd"].__setitem__("h", 0.003)),
            ("b1_fd_copy_komen_to_westh", lambda t, p: t["varwi_westh_B1_G1"].__setitem__(
                "wind_fd", copy.deepcopy(t["varwi_komen_B1_G1"]["wind_fd"]))),
            ("b1_fd_copy_westh_to_komen", lambda t, p: t["varwi_komen_B1_G1"].__setitem__(
                "wind_fd", copy.deepcopy(t["varwi_westh_B1_G1"]["wind_fd"]))),
            ("b1_fd_swap_westh_and_komen", lambda t, p: (
                t["varwi_westh_B1_G1"].__setitem__("wind_fd", copy.deepcopy(self.t3["varwi_komen_B1_G1"]["wind_fd"])),
                t["varwi_komen_B1_G1"].__setitem__("wind_fd", copy.deepcopy(self.t3["varwi_westh_B1_G1"]["wind_fd"])),
            )),
            ("b1_fd_duplicate_values_forged_h", lambda t, p: (
                t["varwi_westh_B1_G1"].__setitem__("wind_fd", copy.deepcopy(t["varwi_komen_B1_G1"]["wind_fd"])),
                t["varwi_westh_B1_G1"]["wind_fd"].__setitem__("h", 0.003),
            )),
            ("neg_ctrl_itriad_1", lambda t, p: t["lta_negative_control"].__setitem__("itriad_off", 1)),
            ("neg_ctrl_zero_ac2_diffs", lambda t, p: t["lta_negative_control"].__setitem__("ac2_bit_diffs_vs_lta", 0)),
            ("neg_ctrl_zero_grad_diff", lambda t, p: t["lta_negative_control"].__setitem__("depth_grad_rel_diff_vs_lta", 0.0)),
            ("neg_ctrl_passed_false", lambda t, p: t["lta_negative_control"].__setitem__("passed", False)),
            ("proof_lta_triad_inactive", lambda t, p: p["lta"]["counters"].__setitem__("triad_active", 0)),
            ("proof_lta_same_hot_as_off", lambda t, p: p["lta_off"].__setitem__("hot", list(p["lta"]["hot"]))),
            ("proof_varwi_missing_wnd", lambda t, p: p["varwi_westh"]["inputs"].pop("wnd")),
            ("proof_komen_swind3_zero", lambda t, p: p["varwi_komen"]["counters"].__setitem__("swind3", 0)),
        ]
        for name, mutate in mutants:
            with self.subTest(mutant=name):
                t3 = copy.deepcopy(self.t3)
                proof = copy.deepcopy(self.proof)
                mutate(t3, proof)
                with self.assertRaises(AssertionError, msg=f"target3 mutant survived: {name}"):
                    V.validate_target3(t3, proof)

    def test_thresh_r_isolated_mutants(self):
        mutants = [
            ("sub_K10_with_K25", lambda tr, p: tr.__setitem__("komen25_K10", copy.deepcopy(tr["komen25_K25"]))),
            ("sub_K15_with_K25", lambda tr, p: tr.__setitem__("westh25_K15", copy.deepcopy(tr["westh25_K25"]))),
            ("missing_row", lambda tr, p: tr.pop("westh25_K15")),
            ("extra_row", lambda tr, p: tr.__setitem__("extra", copy.deepcopy(tr["komen25_K10"]))),
            ("wrong_deck", lambda tr, p: tr["komen25_K10"].__setitem__("deck", "westh25")),
            ("wrong_K", lambda tr, p: tr["komen25_K10"].__setitem__("K", 25)),
            ("wrong_oracle_deck", lambda tr, p: tr["komen25_K10"].__setitem__("oracle_deck", "komen25")),
            ("proof_oracle_K_mismatch", lambda tr, p: p["komen10"].__setitem__("K", 25)),
            ("proof_shortened_ref_same_as_full", lambda tr, p: p["komen10"].__setitem__("reference", p["komen25"]["reference"])),
            ("oracle_compared_zero", lambda tr, p: tr["komen25_K10"].__setitem__("oracle_compared", 0)),
            ("oracle_compared_wrong_bins", lambda tr, p: tr["komen25_K10"].__setitem__("oracle_compared", 1024)),
            ("cpu_gpu_compared_mismatch", lambda tr, p: tr["komen25_K10"].__setitem__("cpu_gpu_compared", 1000)),
            ("injected_oracle_diffs", lambda tr, p: tr["komen25_K10"].__setitem__("oracle_diffs", 1)),
            ("injected_ok_false", lambda tr, p: tr["komen25_K10"].__setitem__("ok", False)),
            ("depth_l2_1e5", lambda tr, p: tr["westh25_K15"].__setitem__("depth_l2", 1e-5)),
            ("depth_l2_above_1e6", lambda tr, p: tr["westh25_K15"].__setitem__("depth_l2", 1.1e-6)),
            ("depth_cos_low", lambda tr, p: tr["westh25_K15"].__setitem__("depth_cos", 0.99)),
            ("g4_zero", lambda tr, p: tr["westh25_K15"].__setitem__("g4", 0.0)),
            ("g4_above_100", lambda tr, p: tr["westh25_K15"].__setitem__("g4", 101.0)),
            ("max_delta_zero", lambda tr, p: tr["westh25_K15"].__setitem__("max_delta_ratio", 0.0)),
            ("max_delta_negative", lambda tr, p: tr["westh25_K15"].__setitem__("max_delta_ratio", -0.1)),
        ]
        for name, mutate in mutants:
            with self.subTest(mutant=name):
                tr = copy.deepcopy(self.tr)
                proof = copy.deepcopy(self.proof)
                mutate(tr, proof)
                with self.assertRaises(AssertionError, msg=f"thresh_r mutant survived: {name}"):
                    V.validate_thresh_r(tr, proof)

    def test_thresh_shift_isolated_mutants(self):
        mutants = [
            ("wrong_build", lambda ts: ts.__setitem__("build", "000000000000")),
            ("wrong_r", lambda ts: ts.__setitem__("r", 0.25)),
            ("a1_nf_32768", lambda ts: ts.__setitem__("a1_nf_max_tested", 32768)),
            ("n1_diag_false", lambda ts: ts.__setitem__("n1_nonpositive_diag_rejected", False)),
            ("passed_false", lambda ts: ts.__setitem__("passed", False)),
            ("missing_case", lambda ts: ts["cases"].pop()),
            ("duplicate_case", lambda ts: ts["cases"].__setitem__(1, copy.deepcopy(ts["cases"][0]))),
            ("doubled_tm01_disc", lambda ts: ts["cases"][0].__setitem__("tm01_disc", 2.0 * ts["cases"][0]["tm01_disc"])),
            ("komen10_bias_over_005pct", lambda ts: ts["cases"][0].update(
                tm01_imp=ts["cases"][0]["tm01_disc"] * 1.00051, tm01_vjp=ts["cases"][0]["tm01_disc"] * 1.00051,
                tm01_bias_rel=0.00051)),
            ("westh15_gauss_over_025pct", lambda ts: ts["cases"][1].update(
                tm01_imp=ts["cases"][1]["tm01_disc"] * 1.00251, tm01_vjp=ts["cases"][1]["tm01_disc"] * 1.00251,
                tm01_bias_rel=0.00251)),
            ("westh15_unif_over_030pct", lambda ts: ts["cases"][4].update(
                tm01_imp=ts["cases"][4]["tm01_disc"] * 1.00301, tm01_vjp=ts["cases"][4]["tm01_disc"] * 1.00301,
                tm01_bias_rel=0.00301)),
            ("forged_tm01_bias_rel", lambda ts: ts["cases"][0].__setitem__("tm01_bias_rel", 0.0002)),
            ("bypass_count_zero", lambda ts: ts["cases"][0].__setitem__("blocks_bypassed", 0)),
            ("shifted_count_zero", lambda ts: ts["cases"][0].__setitem__("blocks_shifted", 0)),
            ("shifted_rows_zero", lambda ts: ts["cases"][0].__setitem__("shifted_rows", 0)),
            ("bypass_below_80_forged_pct", lambda ts: ts["cases"][0].update(
                blocks_bypassed=79, blocks_shifted=21, bypass_pct=95.0)),
            ("forged_bypass_pct", lambda ts: ts["cases"][0].__setitem__("bypass_pct", 99.9)),
            ("internal_g2_over_1e14", lambda ts: ts["cases"][0].__setitem__("g2_hs", 2e-14)),
            ("recomputed_g2_over_1e14", lambda ts: ts["cases"][0].__setitem__(
                "tm01_vjp", ts["cases"][0]["tm01_imp"] + 1e-12)),
            ("g4_over_100", lambda ts: ts["cases"][0].__setitem__("g4_tm01", 101.0)),
            ("delta_nonfinite_1", lambda ts: ts["cases"][0].__setitem__("n_delta_nonfinite", 1)),
            ("k25_unstable_zero_hs", lambda ts: ts["cases"][2].update(hs_imp=0.0, hs_vjp=0.0)),
            ("bool_as_int_bypass", lambda ts: ts["cases"][0].__setitem__("blocks_bypassed", True)),
            ("copy_gauss_into_unif_relabel", lambda ts: (
                ts["cases"].__setitem__(3, copy.deepcopy(ts["cases"][0])),
                ts["cases"][3].__setitem__("dir", "uniform"),
            )),
            ("k25_blocks_not_greater_than_k15", lambda ts: (
                ts["cases"][2].update(blocks_bypassed=82321, blocks_shifted=3695,
                                      bypass_pct=100.0 * 82321 / (82321 + 3695)),
                ts["cases"][5].update(blocks_bypassed=82321, blocks_shifted=3695,
                                      bypass_pct=100.0 * 82321 / (82321 + 3695)),
            )),
        ]
        for name, mutate in mutants:
            with self.subTest(mutant=name):
                ts = copy.deepcopy(self.ts)
                mutate(ts)
                with self.assertRaises(AssertionError, msg=f"thresh_shift mutant survived: {name}"):
                    V.validate_thresh_shift(ts, HEAD)

    def test_reuse_isolated_mutants(self):
        mutants = [
            ("flag_false", lambda ru: ru.__setitem__("a2_grouped_ibot1_scalar_cf", False)),
            ("int_as_bool", lambda ru: ru.__setitem__("n2_untaped_tiled", 1)),
            ("missing_flag", lambda ru: ru.pop("n2_untaped_tiled")),
            ("extra_flag", lambda ru: ru.__setitem__("extra", True)),
        ]
        for name, mutate in mutants:
            with self.subTest(mutant=name):
                ru = copy.deepcopy(self.ru)
                mutate(ru)
                with self.assertRaises(AssertionError, msg=f"reuse mutant survived: {name}"):
                    V.validate_reuse(ru)

    def test_summary_and_release_wire_shared_validators(self):
        # Verify both summary.py and release.py call verify_v31 validators (no duplicate drift).
        summary_tree = ast.parse((HERE / "summary.py").read_text(encoding="utf-8"))
        summary_calls = {
            n.func.id for n in ast.walk(summary_tree)
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
        }
        self.assertIn("verify_v31_receipts", summary_calls)
        for fn in ("validate_target3", "validate_thresh_r", "validate_thresh_shift", "validate_reuse"):
            self.assertIn(fn, summary_calls)

        release_tree = ast.parse((HERE / "release.py").read_text(encoding="utf-8"))
        release_calls = {
            n.func.id for n in ast.walk(release_tree)
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
        }
        self.assertIn("validate_thresh_shift", release_calls)

        # Also invoke summary.verify_v31_receipts directly (stdlib-only import).
        import summary as S
        S.verify_v31_receipts(self.t3, self.tr, self.ts, self.ru, self.proof, HEAD)
        bad_ts = copy.deepcopy(self.ts)
        bad_ts["cases"][0]["blocks_bypassed"] = 0
        with self.assertRaises(AssertionError):
            S.verify_v31_receipts(self.t3, self.tr, bad_ts, self.ru, self.proof, HEAD)

    def test_real_lane_receipts_if_present(self):
        base = os.environ.get("SWG_ADJ_DATA")
        if not base and os.environ.get("SWG_DATA"):
            base = str(Path(os.environ["SWG_DATA"]) / "diff-v31-core")
        if not base:
            return
        receipts = Path(base) / "receipts"
        req_files = [receipts / f"{n}.json" for n in ("fixtures", "target3", "thresh_r", "thresh_shift", "reuse")]
        if not all(p.is_file() for p in req_files):
            return
        proof = E.load_strict(receipts / "fixtures.json")
        t3_rec = E.load_strict(receipts / "target3.json")
        tr_rec = E.load_strict(receipts / "thresh_r.json")
        ts_rec = E.load_strict(receipts / "thresh_shift.json")
        ru_rec = E.load_strict(receipts / "reuse.json")
        commit = t3_rec["commit"]
        self.assertEqual(tr_rec["commit"], commit)
        self.assertEqual(ts_rec["commit"], commit)
        self.assertEqual(ru_rec["commit"], commit)
        V.validate_target3(t3_rec["data"], proof)
        V.validate_thresh_r(tr_rec["data"], proof)
        V.validate_thresh_shift(ts_rec["data"], commit)
        V.validate_reuse(ru_rec["data"])

        # Re-run Astra Pass-2 compound & Pass-3 FD/plan mutants directly against the real receipts.
        t3_bad = copy.deepcopy(t3_rec["data"])
        t3_bad["varwi_komen_B4_G4"] = copy.deepcopy(t3_bad["varwi_komen_B4_G1"])
        t3_bad["lta_B1_G1"] = copy.deepcopy(t3_bad["lta_B4_G1"])
        with self.assertRaises(AssertionError):
            V.validate_target3(t3_bad, proof)
        # Pass-3 wind_fd cross-copies, two-way swap, and plan downgrades on real receipts.
        for mutate in (
            lambda d: d["varwi_westh_B1_G1"].__setitem__("wind_fd", copy.deepcopy(d["varwi_komen_B1_G1"]["wind_fd"])),
            lambda d: d["varwi_komen_B1_G1"].__setitem__("wind_fd", copy.deepcopy(d["varwi_westh_B1_G1"]["wind_fd"])),
            lambda d: (
                d["varwi_westh_B1_G1"].__setitem__("wind_fd", copy.deepcopy(t3_rec["data"]["varwi_komen_B1_G1"]["wind_fd"])),
                d["varwi_komen_B1_G1"].__setitem__("wind_fd", copy.deepcopy(t3_rec["data"]["varwi_westh_B1_G1"]["wind_fd"])),
            ),
            lambda d: d["lta_B1_G1"]["plan"].__setitem__("k_mode", "natural"),
            lambda d: d["lta_B1_G1"]["plan"].__setitem__("checkpoint_policy", "full_tape"),
            lambda d: d["lta_B1_G1"]["plan"].__setitem__("checkpoint_slots", 0),
        ):
            d_mut = copy.deepcopy(t3_rec["data"])
            mutate(d_mut)
            with self.assertRaises(AssertionError):
                V.validate_target3(d_mut, proof)
        tr_bad = copy.deepcopy(tr_rec["data"])
        tr_bad["komen25_K10"] = copy.deepcopy(tr_bad["komen25_K25"])
        with self.assertRaises(AssertionError):
            V.validate_thresh_r(tr_bad, proof)
        ts_bad = copy.deepcopy(ts_rec["data"])
        ts_bad["cases"][0]["blocks_bypassed"] = 0
        with self.assertRaises(AssertionError):
            V.validate_thresh_shift(ts_bad, commit)


if __name__ == "__main__":
    unittest.main(verbosity=2)
