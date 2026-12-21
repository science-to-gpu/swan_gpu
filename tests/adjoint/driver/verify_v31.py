"""Shared strict validators for SWAN_GPU v3.1.0 adjoint receipts (release.py & summary.py).

Pure, side-effect-free validation: never trusts stored 'passed' flags, recomputes all
derived bias/G2/bypass/FD metrics from raw values, and binds every key to its exact
(deck, B, G, K, flags, plan, receipt, VJP, FD, oracle) contract.
"""
import math
from pathlib import Path
import sys

_ROOT = Path(__file__).resolve().parents[3]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
from tests.lib import swg_evidence as E


def _req(ok, why):
    if not ok:
        raise AssertionError(why)


def _finite_num(x):
    return E.is_exact_num(x) and math.isfinite(float(x))


def _check_zero_if_present(mapping, keys, prefix):
    for k in keys:
        if k in mapping:
            _req(E.is_exact_int(mapping[k]) and mapping[k] == 0, f"{prefix} nonzero {k}={mapping[k]}")


def _check_bool_true_if_present(mapping, keys, prefix):
    for k in keys:
        if k in mapping:
            _req(E.is_exact_bool(mapping[k]) and mapping[k] is True, f"{prefix} {k}={mapping[k]} not True")


TARGET3_SPECS = {
    "lta": dict(
        varwi=False, itriad=1, iwind=0, iwcap=0, iquad=0,
        mode="discrete", params=("depth",), b1_fd=("depth_fd", "depth", 0.005),
        n_points=64, mdc=24, msc=32, n_roi=63, n_bc_points=7,
        expect_dia_active=False, expect_dcta_active=False,
    ),
    "varwi_westh": dict(
        varwi=True, itriad=5, iwind=5, iwcap=7, iquad=0,
        mode="discrete", params=("depth", "wind"), b1_fd=("wind_fd", "wind", 0.003),
        n_points=64, mdc=24, msc=32, n_roi=63, n_bc_points=7,
        expect_dia_active=False, expect_dcta_active=True,
    ),
    "varwi_komen": dict(
        varwi=True, itriad=5, iwind=3, iwcap=1, iquad=2,
        mode="dia_implicit", params=("depth", "wind"), b1_fd=("wind_fd", "wind", 0.005),
        n_points=64, mdc=24, msc=32, n_roi=63, n_bc_points=7,
        expect_dia_active=True, expect_dcta_active=True,
    ),
}
TARGET3_BG = ((1, 1), (4, 1), (4, 4))

THRESH_R_SPECS = {
    "komen25_K10": dict(deck="komen25", K=10, oracle_deck="komen10", expected_bins=48384),
    "komen25_K25": dict(deck="komen25", K=25, oracle_deck="komen25", expected_bins=48384),
    "westh25_K15": dict(deck="westh25", K=15, oracle_deck="westh15", expected_bins=48384),
    "westh25_K25": dict(deck="westh25", K=25, oracle_deck="westh25", expected_bins=48384),
}

# L0731 ratified compact bias limits (r=0.50); None = high-K stability check.
THRESH_SHIFT_LIMITS = {
    ("komen25", "gaussian", 10): 0.0005,
    ("komen25", "uniform", 10): 0.0005,
    ("westh25", "gaussian", 15): 0.0025,
    ("westh25", "uniform", 15): 0.0030,
    ("westh25", "gaussian", 25): None,
    ("westh25", "uniform", 25): None,
}

REUSE_KEYS = (
    "warm_all_6_mutations_multilease_errors",
    "subbatch_and_obsmask_switch",
    "varfr_madsen_reuse",
    "varwi_batched_reuse_and_signed_zero",
    "a2_grouped_ibot1_scalar_cf",
    "n2_untaped_tiled",
)


def validate_target3(t3, proof):
    """Strictly validate all 9/9 Target 3 rows plus lta_negative_control against fixtures proof."""
    _req(isinstance(t3, dict), "target3 must be dict")
    _req(isinstance(proof, dict), "proof must be dict")
    expected_rows = {f"{d}_B{b}_G{g}": (d, b, g) for d in TARGET3_SPECS for b, g in TARGET3_BG}
    _req(set(t3) == set(expected_rows) | {"lta_negative_control"}, "target3 key set mismatch")

    # Cross-check fixture-level active-branch evidence from serial/host oracle proof.
    for tag in ("lta", "lta_off", "varwi_westh", "varwi_komen"):
        _req(tag in proof and isinstance(proof[tag], dict), f"proof missing {tag}")
    lta_p, off_p = proof["lta"], proof["lta_off"]
    _req(lta_p.get("slice") == "m1pos", "lta proof slice must be m1pos")
    _req(isinstance(lta_p.get("counters"), dict)
         and E.is_exact_int(lta_p["counters"].get("triad_active"))
         and lta_p["counters"]["triad_active"] > 0, "lta proof triad_active must be > 0")
    _req(lta_p.get("hot") != off_p.get("hot") and lta_p.get("reference") != off_p.get("reference"),
         "lta and lta_off proof references must differ")

    vw_p = proof["varwi_westh"]
    _req(isinstance(vw_p.get("inputs"), dict) and "wnd" in vw_p["inputs"], "varwi_westh proof missing wnd input")
    _req(isinstance(vw_p.get("counters"), dict)
         and E.is_exact_int(vw_p["counters"].get("wind_tasks")) and vw_p["counters"]["wind_tasks"] > 0
         and E.is_exact_int(vw_p["counters"].get("wcap_active")) and vw_p["counters"]["wcap_active"] > 0
         and E.is_exact_int(vw_p["counters"].get("swind3")) and vw_p["counters"]["swind3"] == 0,
         "varwi_westh proof active wind/wcap counters")

    vk_p = proof["varwi_komen"]
    _req(isinstance(vk_p.get("inputs"), dict) and "wnd" in vk_p["inputs"], "varwi_komen proof missing wnd input")
    _req(isinstance(vk_p.get("counters"), dict)
         and E.is_exact_int(vk_p["counters"].get("wind_tasks")) and vk_p["counters"]["wind_tasks"] > 0
         and E.is_exact_int(vk_p["counters"].get("swind3")) and vk_p["counters"]["swind3"] > 0
         and E.is_exact_int(vk_p["counters"].get("wcap_komen")) and vk_p["counters"]["wcap_komen"] > 0
         and E.is_exact_int(vk_p["counters"].get("snl2_tasks")) and vk_p["counters"]["snl2_tasks"] > 0,
         "varwi_komen proof active Komen/DIA counters")

    # Validate each of the 9 (deck, B, G) rows by binding key -> exact tuple, plan, flags, receipt, VJP, FD.
    for key, (deck, B, G) in expected_rows.items():
        spec = TARGET3_SPECS[deck]
        row = t3[key]
        _req(isinstance(row, dict), f"target3 {key} not dict")
        _req(row.get("deck") == deck, f"target3 {key} deck mismatch")
        _req(E.is_exact_int(row.get("B")) and row["B"] == B, f"target3 {key} B mismatch")
        _req(E.is_exact_int(row.get("G")) and row["G"] == G, f"target3 {key} G mismatch")
        _req(E.is_exact_bool(row.get("varwi")) and row["varwi"] is spec["varwi"], f"target3 {key} varwi mismatch")
        for flag in ("itriad", "iwind", "iwcap", "iquad"):
            _req(E.is_exact_int(row.get(flag)) and row[flag] == spec[flag], f"target3 {key} {flag} mismatch")
        _req(row.get("mode") == spec["mode"], f"target3 {key} mode mismatch")

        expected_k = proof[deck].get("K")
        _req(E.is_exact_int(expected_k) and expected_k > 0, f"proof {deck} invalid K")

        plan = row.get("plan")
        _req(isinstance(plan, dict), f"target3 {key} missing plan")
        _req(plan.get("backend") == "cuda" and plan.get("mode") == spec["mode"], f"target3 {key} plan backend/mode")
        _req(plan.get("k_mode") == "forced", f"target3 {key} plan k_mode={plan.get('k_mode')} != forced")
        _req(plan.get("checkpoint_policy") == "revolve",
             f"target3 {key} plan checkpoint_policy={plan.get('checkpoint_policy')} != revolve")
        _req(E.is_exact_int(plan.get("checkpoint_slots")) and plan["checkpoint_slots"] == 3,
             f"target3 {key} plan checkpoint_slots={plan.get('checkpoint_slots')} != 3")
        _req(E.is_exact_int(plan.get("batch_size")) and plan["batch_size"] == B, f"target3 {key} plan batch_size")
        _req(E.is_exact_int(plan.get("n_groups")) and plan["n_groups"] == G, f"target3 {key} plan n_groups")
        _req(E.is_exact_bool(plan.get("varwi")) and plan["varwi"] is spec["varwi"], f"target3 {key} plan varwi")
        _req(E.is_exact_bool(plan.get("varfr")) and plan["varfr"] is False, f"target3 {key} plan varfr")
        _req(E.is_exact_bool(plan.get("fits_vram")) and plan["fits_vram"] is True, f"target3 {key} plan fits_vram")
        _req(E.is_exact_int(plan.get("max_iterations")) and plan["max_iterations"] == expected_k,
             f"target3 {key} plan max_iterations")
        for pfield in ("n_points", "mdc", "msc", "n_roi", "n_bc_points"):
            _req(E.is_exact_int(plan.get(pfield)) and plan[pfield] == spec[pfield],
                 f"target3 {key} plan {pfield}={plan.get(pfield)} != {spec[pfield]}")
        _req(E.is_exact_int(plan.get("host_pinned_bytes")) and plan["host_pinned_bytes"] == 0,
             f"target3 {key} plan host_pinned_bytes")
        for bfield in ("forward_arena_bytes", "checkpoint_bytes", "workspace_bytes", "bar_bytes", "device_bytes"):
            _req(E.is_exact_int(plan.get(bfield)) and plan[bfield] > 0, f"target3 {key} plan {bfield}")
        _req(plan["device_bytes"] >= (plan["forward_arena_bytes"] + plan["checkpoint_bytes"]
                                      + plan["workspace_bytes"] + plan["bar_bytes"]),
             f"target3 {key} plan device_bytes < component sum")

        expected_bins = (spec["n_points"] - 1) * spec["mdc"] * spec["msc"]
        _req(E.is_exact_int(row.get("case0_oracle_compared"))
             and row["case0_oracle_compared"] == expected_bins,
             f"target3 {key} case0_oracle_compared")
        _req(E.is_exact_int(row.get("batch_cpu_gpu_compared"))
             and row["batch_cpu_gpu_compared"] == B * expected_bins,
             f"target3 {key} batch_cpu_gpu_compared")
        _check_zero_if_present(row, ("oracle_diffs", "bit_diffs", "batch_diffs", "case0_oracle_diffs"),
                               f"target3 {key}")
        _check_bool_true_if_present(row, ("ok", "passed"), f"target3 {key}")

        rec = row.get("receipt")
        _req(isinstance(rec, dict), f"target3 {key} missing receipt")
        _req(E.is_exact_int(rec.get("status")) and rec["status"] == 0, f"target3 {key} receipt status")
        _req(rec.get("status_name") == "SWG_ADJ_OK", f"target3 {key} receipt status_name")
        _req(rec.get("detail") == "", f"target3 {key} receipt detail nonempty")
        _req(E.is_exact_int(rec.get("k_executed")) and rec["k_executed"] == expected_k,
             f"target3 {key} receipt k_executed")
        _req(rec.get("mode_requested") == spec["mode"] and rec.get("mode_executed") == spec["mode"],
             f"target3 {key} receipt mode")
        _req(E.is_exact_bool(rec.get("silent_fallback_occurred"))
             and rec["silent_fallback_occurred"] is False, f"target3 {key} silent fallback")
        _req(E.is_exact_bool(rec.get("ift_converged")) and rec["ift_converged"] is False,
             f"target3 {key} ift_converged")
        for zfield in ("n_replay_mismatches", "n_delta_nonfinite", "n_pivot_guards",
                       "n_singularity_guards", "n_dir_dspr_illcond"):
            _req(E.is_exact_int(rec.get(zfield)) and rec[zfield] == 0, f"target3 {key} receipt {zfield}")
        _req(E.is_exact_bool(rec.get("g4_terminal_zero")) and rec["g4_terminal_zero"] is False,
             f"target3 {key} g4_terminal_zero")
        _req(_finite_num(rec.get("g4_action_weighted_ratio"))
             and 0.0 < float(rec["g4_action_weighted_ratio"]) <= 1e6,
             f"target3 {key} g4_action_weighted_ratio")
        _req(_finite_num(rec.get("g4_raw_max_cotangent")) and float(rec["g4_raw_max_cotangent"]) > 0.0,
             f"target3 {key} g4_raw_max_cotangent")
        _req(_finite_num(rec.get("tail_increment_ratio")) and float(rec["tail_increment_ratio"]) >= 0.0,
             f"target3 {key} tail_increment_ratio")
        _req(E.is_exact_int(rec.get("stream_handle_observed")) and rec["stream_handle_observed"] > 0,
             f"target3 {key} stream_handle_observed")
        _req(_finite_num(rec.get("max_delta_diag_ratio")), f"target3 {key} max_delta_diag_ratio")
        _req(E.is_exact_int(rec.get("n_delta_clamped")) and E.is_exact_int(rec.get("n_floor_dia"))
             and E.is_exact_int(rec.get("n_floor_dcta")), f"target3 {key} receipt physics counters")
        if spec["expect_dia_active"]:
            _req(float(rec["max_delta_diag_ratio"]) > 0.0 and rec["n_delta_clamped"] > 0
                 and rec["n_floor_dia"] > 0, f"target3 {key} expected active DIA implicit counters")
        else:
            _req(float(rec["max_delta_diag_ratio"]) == 0.0 and rec["n_delta_clamped"] == 0
                 and rec["n_floor_dia"] == 0, f"target3 {key} unexpected DIA counters on discrete deck")
        if spec["expect_dcta_active"]:
            _req(rec["n_floor_dcta"] > 0, f"target3 {key} expected active DCTA floor counter")
        else:
            _req(rec["n_floor_dcta"] == 0, f"target3 {key} unexpected DCTA counter on LTA deck")

        vjp = row.get("vjp")
        _req(isinstance(vjp, dict) and set(vjp) == set(spec["params"]),
             f"target3 {key} vjp param set mismatch")
        for pname in spec["params"]:
            v = vjp[pname]
            _req(isinstance(v, dict) and set(v) == {"l2", "cos", "shape"},
                 f"target3 {key} vjp.{pname} key set mismatch")
            _req(_finite_num(v.get("l2")) and 0.0 <= float(v["l2"]) <= 2e-7,
                 f"target3 {key} vjp.{pname} l2={v.get('l2')}")
            _req(_finite_num(v.get("cos")) and 0.999999 <= float(v["cos"]) <= 1.0 + 1e-12,
                 f"target3 {key} vjp.{pname} cos={v.get('cos')}")
            shape = v.get("shape")
            expected_shape = [G, plan["n_points"]] if pname == "depth" else [B, 2, plan["n_points"]]
            _req(isinstance(shape, list) and len(shape) == len(expected_shape)
                 and all(E.is_exact_int(d) for d in shape) and shape == expected_shape,
                 f"target3 {key} vjp.{pname} shape={shape} != {expected_shape}")

        fd_key, fd_param, fd_h = spec["b1_fd"]
        other_fd = "wind_fd" if fd_key == "depth_fd" else "depth_fd"
        if B == 1:
            _req(fd_key in row and isinstance(row[fd_key], dict), f"target3 {key} missing {fd_key}")
            _req(other_fd not in row, f"target3 {key} unexpected {other_fd}")
            fd = row[fd_key]
            _req(set(fd) == {"param", "h", "ad_gpu", "fd", "rel_err"},
                 f"target3 {key} {fd_key} key set mismatch")
            _req(fd.get("param") == fd_param, f"target3 {key} {fd_key} param mismatch")
            _req(_finite_num(fd.get("h")) and float(fd["h"]) == fd_h,
                 f"target3 {key} {fd_key} h={fd.get('h')} != {fd_h}")
            _req(_finite_num(fd.get("ad_gpu")) and _finite_num(fd.get("fd"))
                 and abs(float(fd["fd"])) > 0.0, f"target3 {key} {fd_key} ad_gpu/fd")
            recomputed = abs(float(fd["ad_gpu"]) - float(fd["fd"])) / max(abs(float(fd["fd"])), 1e-30)
            _req(_finite_num(fd.get("rel_err"))
                 and abs(float(fd["rel_err"]) - recomputed) <= 1e-12 * max(1.0, recomputed)
                 and recomputed < 0.005,
                 f"target3 {key} {fd_key} rel_err={fd.get('rel_err')} recomputed={recomputed}")
        else:
            _req("depth_fd" not in row and "wind_fd" not in row, f"target3 {key} unexpected FD on B>1")

    # Cross-deck uniqueness guards: WESTH and KOMEN B1 wind FD and same-(B,G) VJP records must be distinct.
    w_fd = t3["varwi_westh_B1_G1"]["wind_fd"]
    k_fd = t3["varwi_komen_B1_G1"]["wind_fd"]
    _req(float(w_fd["ad_gpu"]) != float(k_fd["ad_gpu"]) and float(w_fd["fd"]) != float(k_fd["fd"]),
         "varwi_westh and varwi_komen wind_fd must be distinct")
    for B, G in TARGET3_BG:
        wv = t3[f"varwi_westh_B{B}_G{G}"]["vjp"]
        kv = t3[f"varwi_komen_B{B}_G{G}"]["vjp"]
        lv = t3[f"lta_B{B}_G{G}"]["vjp"]
        _req(wv != kv, f"varwi_westh and varwi_komen B={B} G={G} vjp must be distinct")
        _req(wv["depth"] != lv["depth"] and kv["depth"] != lv["depth"],
             f"lta and varwi B={B} G={G} depth vjp must be distinct")

    # Validate LTA active-branch negative control.
    neg = t3["lta_negative_control"]
    _req(isinstance(neg, dict)
         and set(neg) == {"itriad_off", "ac2_bit_diffs_vs_lta", "depth_grad_rel_diff_vs_lta", "passed"},
         "target3 lta_negative_control schema")
    _req(E.is_exact_int(neg.get("itriad_off")) and neg["itriad_off"] == 0, "lta_negative_control itriad_off")
    _req(E.is_exact_int(neg.get("ac2_bit_diffs_vs_lta")) and neg["ac2_bit_diffs_vs_lta"] > 0,
         "lta_negative_control ac2_bit_diffs_vs_lta")
    _req(_finite_num(neg.get("depth_grad_rel_diff_vs_lta"))
         and float(neg["depth_grad_rel_diff_vs_lta"]) > 1e-3,
         "lta_negative_control depth_grad_rel_diff_vs_lta")
    _req(E.is_exact_bool(neg.get("passed")) and neg["passed"] is True, "lta_negative_control passed")


def validate_thresh_r(tr, proof):
    """Strictly validate all 4/4 GPU thresh_r matched-K rows against fixtures proof."""
    _req(isinstance(tr, dict), "thresh_r must be dict")
    _req(isinstance(proof, dict), "proof must be dict")
    _req(set(tr) == set(THRESH_R_SPECS), "thresh_r key set mismatch")
    for key, spec in THRESH_R_SPECS.items():
        row = tr[key]
        _req(isinstance(row, dict), f"thresh_r {key} not dict")
        _req(row.get("deck") == spec["deck"], f"thresh_r {key} deck mismatch")
        _req(E.is_exact_int(row.get("K")) and row["K"] == spec["K"], f"thresh_r {key} K mismatch")
        _req(row.get("oracle_deck") == spec["oracle_deck"], f"thresh_r {key} oracle_deck mismatch")

        deck_p = proof.get(spec["deck"])
        ref_p = proof.get(spec["oracle_deck"])
        _req(isinstance(deck_p, dict) and isinstance(ref_p, dict), f"thresh_r {key} proof missing")
        _req(E.is_exact_int(ref_p.get("K")) and ref_p["K"] == spec["K"],
             f"thresh_r {key} proof oracle_deck K mismatch")
        _req(E.is_exact_int(deck_p.get("K")) and deck_p["K"] >= spec["K"],
             f"thresh_r {key} proof deck K mismatch")
        if spec["oracle_deck"] != spec["deck"]:
            _req(ref_p.get("reference") != deck_p.get("reference"),
                 f"thresh_r {key} shortened oracle reference must differ from full-K deck")

        _req(E.is_exact_int(row.get("oracle_compared"))
             and row["oracle_compared"] == spec["expected_bins"],
             f"thresh_r {key} oracle_compared")
        _req(E.is_exact_int(row.get("cpu_gpu_compared"))
             and row["cpu_gpu_compared"] == row["oracle_compared"],
             f"thresh_r {key} cpu_gpu_compared")
        _check_zero_if_present(row, ("oracle_diffs", "bit_diffs", "cpu_gpu_diffs"), f"thresh_r {key}")
        _check_bool_true_if_present(row, ("ok", "passed"), f"thresh_r {key}")
        _req(_finite_num(row.get("depth_l2")) and 0.0 <= float(row["depth_l2"]) <= 1e-6,
             f"thresh_r {key} depth_l2={row.get('depth_l2')}")
        _req(_finite_num(row.get("depth_cos")) and 0.999999 <= float(row["depth_cos"]) <= 1.0 + 1e-12,
             f"thresh_r {key} depth_cos={row.get('depth_cos')}")
        _req(_finite_num(row.get("g4")) and 0.0 < float(row["g4"]) <= 100.0,
             f"thresh_r {key} g4={row.get('g4')}")
        _req(_finite_num(row.get("max_delta_ratio")) and float(row["max_delta_ratio"]) > 0.0,
             f"thresh_r {key} max_delta_ratio={row.get('max_delta_ratio')}")


def validate_thresh_shift(ts, head):
    """Independently recompute and enforce every L0731 limit on s1_thresh_shift output."""
    _req(isinstance(ts, dict), "thresh_shift must be dict")
    _req(ts.get("build") == head[:12], "thresh_shift build mismatch")
    _req(_finite_num(ts.get("r")) and float(ts["r"]) == 0.5, "thresh_shift r != 0.5")
    _req(E.is_exact_int(ts.get("a1_nf_max_tested")) and ts["a1_nf_max_tested"] >= 32769,
         "thresh_shift A1 nf boundary")
    _req(E.is_exact_bool(ts.get("n1_nonpositive_diag_rejected"))
         and ts["n1_nonpositive_diag_rejected"] is True, "thresh_shift N1 nonpositive diag")
    if "passed" in ts:
        _req(E.is_exact_bool(ts["passed"]) and ts["passed"] is True, "thresh_shift passed flag false")

    cases = ts.get("cases")
    _req(isinstance(cases, list) and len(cases) == len(THRESH_SHIFT_LIMITS), "thresh_shift case count")
    seen = {}
    for row in cases:
        _req(isinstance(row, dict), "thresh_shift row not dict")
        _req(E.is_exact_int(row.get("K")), "thresh_shift row K not int")
        key = (row.get("deck"), row.get("dir"), row["K"])
        _req(key in THRESH_SHIFT_LIMITS and key not in seen, f"unexpected thresh_shift row {key}")
        seen[key] = row

        for field in ("hs_imp", "hs_vjp", "tm01_imp", "tm01_vjp", "tm01_disc",
                      "tm01_bias_rel", "g2_hs", "g2_tm01", "g4_hs", "g4_tm01", "bypass_pct"):
            _req(_finite_num(row.get(field)), f"{key} non-finite {field}")

        hs_imp = float(row["hs_imp"])
        hs_vjp = float(row["hs_vjp"])
        tm01_imp = float(row["tm01_imp"])
        tm01_vjp = float(row["tm01_vjp"])
        tm01_disc = float(row["tm01_disc"])
        _req(hs_imp > 0.0 and tm01_imp > 0.0, f"{key} non-positive implicit tangent")

        limit = THRESH_SHIFT_LIMITS[key]
        if limit is not None:
            _req(abs(tm01_disc) > 0.0, f"{key} zero tm01_disc")
            bias = abs(tm01_imp - tm01_disc) / abs(tm01_disc)
            _req(math.isfinite(bias) and bias <= limit, f"{key} bias {bias} > {limit}")
            _req(abs(float(row["tm01_bias_rel"]) - bias) <= 1e-11,
                 f"{key} tm01_bias_rel mismatch {row['tm01_bias_rel']} vs {bias}")
        else:
            _req(tm01_disc == 0.0 and float(row["tm01_bias_rel"]) == 0.0,
                 f"{key} high-K row must have zero tm01_disc/tm01_bias_rel")

        g2_hs = abs(hs_imp - hs_vjp) / max(1.0, abs(hs_imp))
        g2_tm01 = abs(tm01_imp - tm01_vjp) / max(1.0, abs(tm01_imp))
        _req(0.0 <= float(row["g2_hs"]) <= 1e-14 and 0.0 <= float(row["g2_tm01"]) <= 1e-14,
             f"{key} internal G2 {row['g2_hs']}/{row['g2_tm01']}")
        _req(g2_hs <= 1e-14 and g2_tm01 <= 1e-14, f"{key} recomputed G2 {g2_hs}/{g2_tm01}")
        _req(0.0 < float(row["g4_hs"]) <= 100.0 and 0.0 < float(row["g4_tm01"]) <= 100.0, f"{key} G4")
        _req(E.is_exact_int(row.get("n_delta_nonfinite")) and row["n_delta_nonfinite"] == 0,
             f"{key} delta nonfinite")

        _req(E.is_exact_int(row.get("blocks_shifted")) and row["blocks_shifted"] > 0,
             f"{key} blocks_shifted must be > 0")
        _req(E.is_exact_int(row.get("blocks_bypassed")) and row["blocks_bypassed"] > 0,
             f"{key} blocks_bypassed must be > 0")
        _req(E.is_exact_int(row.get("shifted_rows")) and row["shifted_rows"] > 0,
             f"{key} shifted_rows must be > 0")
        total = row["blocks_shifted"] + row["blocks_bypassed"]
        bypass = 100.0 * row["blocks_bypassed"] / total
        _req(bypass >= 80.0, f"{key} bypass {bypass} < 80.0")
        _req(abs(float(row["bypass_pct"]) - bypass) <= 1e-9,
             f"{key} bypass_pct mismatch {row['bypass_pct']} vs {bypass}")

    _req(set(seen) == set(THRESH_SHIFT_LIMITS), "thresh_shift coverage")
    # Cross-row checks: same (deck, K) shares primal shift/bypass counts across gaussian/uniform,
    # while distinct perturbation directions must produce distinct tangents, and K=25 > K=15 blocks.
    for deck, K in (("komen25", 10), ("westh25", 15), ("westh25", 25)):
        g_row, u_row = seen[(deck, "gaussian", K)], seen[(deck, "uniform", K)]
        for cfield in ("blocks_shifted", "blocks_bypassed", "shifted_rows"):
            _req(g_row[cfield] == u_row[cfield], f"thresh_shift {deck} K={K} primal {cfield} drift")
        _req(float(g_row["hs_imp"]) != float(u_row["hs_imp"])
             and float(g_row["tm01_imp"]) != float(u_row["tm01_imp"]),
             f"thresh_shift {deck} K={K} gaussian/uniform tangents identical")
    w15 = seen[("westh25", "gaussian", 15)]
    w25 = seen[("westh25", "gaussian", 25)]
    _req((w25["blocks_shifted"] + w25["blocks_bypassed"]) > (w15["blocks_shifted"] + w15["blocks_bypassed"]),
         "thresh_shift westh25 K=25 total blocks must exceed K=15")


def validate_reuse(ru):
    """Strictly validate all 6 Target 2A reuse/A2/N2 flags."""
    _req(isinstance(ru, dict) and set(ru) == set(REUSE_KEYS), "reuse key set mismatch")
    for k in REUSE_KEYS:
        _req(E.is_exact_bool(ru[k]) and ru[k] is True, f"reuse {k} not True")
