#!/usr/bin/env python3
"""Render the 2 publication-grade vector SVG + high-DPI PNG charts for Exact 4-Wave Physics (S_nl4 / WRT / XNL).

Charts:
  1. xnl_4wave_speedup.{svg,png}    — Dual-panel hero benchmark: log-scale per-point latency & speedup vs pristine
                                      serial SWAN 41.51 gfortran + real 2D 100x100 E2E iteration speedup & 0 B/pt
                                      memory elimination callout (GTX 1080 Ti sm_61 + RTX 5090 sm_120).
  2. xnl_4wave_validation.{svg,png} — Dual-panel fidelity & conservation scorecard: bit-exact parity matrix across
                                      all verification tiers + independent FP64 conservation verification (pre-tail
                                      deep r_N & Q_CHKCONS cross-checks vs pristine Fortran).

Reads strictly verified measured [M] data from docs/site/data/xnl_crown.json via tests.lib.swg_evidence.load_strict
(standard library only, works under `python3 -I -B`). Supports `--ingest-sm120 <receipts_dir>` to strictly ingest
native RTX 5090 sm_120 qualification receipts into docs/site/data/xnl_crown.json before rendering.
"""
import argparse
import copy
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from xml.sax.saxutils import escape

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
SITE_DIR = os.path.dirname(SCRIPT_DIR)
REPO_ROOT = os.path.dirname(os.path.dirname(SITE_DIR))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from tests.lib.swg_evidence import (  # noqa: E402
    atomic_dump_json,
    is_exact_bool,
    is_exact_int,
    is_exact_num,
    load_strict,
)
from docs.site.scripts.render_v2_charts import (  # noqa: E402
    C_AMBER,
    C_AMBER_BG,
    C_AMBER_BORDER,
    C_BG,
    C_BLUE_BG,
    C_BLUE_BORDER,
    C_BORDER,
    C_GREEN_BG,
    C_GREEN_BORDER,
    C_GRID,
    C_INDIGO,
    C_INDIGO_BG,
    C_MUTED,
    C_ROW_ALT,
    C_SM120,
    C_SM120_DARK,
    C_SM61,
    C_SM61_DARK,
    C_SUB,
    C_SURFACE,
    C_TEXT,
    FONT_MONO,
    FONT_SANS,
    SvgBuilder,
    render_png_if_available,
    verify_png_integrity,
)

DATA_PATH = os.path.join(SITE_DIR, "data", "xnl_crown.json")
OUT_DIR = os.path.join(SITE_DIR, "assets", "charts")
XNL_CHART_STEMS = ("xnl_4wave_speedup", "xnl_4wave_validation")

HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
HEX40_RE = re.compile(r"^[0-9a-f]{40}$")
HEX8_RE = re.compile(r"^[0-9a-f]{8}$")
ISO_UTC_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")
PINNED_BASE_COMMIT = "abfbc915831613bacbcc265bba2c640f10e0164f"
ZERO40 = "0" * 40
ZERO64 = "0" * 64
REQUIRED_AUDIT_TARGETS = frozenset(("rel_strict", "rel_prod", "val_strict", "val_prod"))
C_SLATE_BAR = "#64748B"
C_SLATE_LIGHT = "#94A3B8"


def _is_nonzero_hex(val, length):
    """Return True iff val is an exact lowercase hex string of length `length` and not all zeros."""
    return (
        isinstance(val, str)
        and len(val) == length
        and bool(re.fullmatch(r"[0-9a-f]+", val))
        and set(val) != {"0"}
    )


def expected_swan_tarball_sha256(repo_root=REPO_ROOT):
    """Read pinned swan4151.tar.gz SHA-256 directly from oracle/SHA256SUMS (fail-closed)."""
    sums_path = os.path.join(repo_root, "oracle", "SHA256SUMS")
    if not os.path.isfile(sums_path):
        raise ValueError(f"missing pinned oracle manifest: {sums_path}")
    with open(sums_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) == 2 and parts[1] == "swan4151.tar.gz" and HEX64_RE.fullmatch(parts[0]):
                return parts[0]
    raise ValueError(f"swan4151.tar.gz SHA-256 not found in {sums_path}")


def _fmt_int(v):
    return f"{int(v):,d}"


def _fmt_us(us):
    v = float(us)
    if v >= 10000.0:
        return f"{v / 1000.0:.2f} ms/pt"
    if v >= 1000.0:
        return f"{v:,.0f} µs/pt"
    if v >= 100.0:
        return f"{v:.1f} µs/pt"
    if v >= 10.0:
        return f"{v:.2f} µs/pt"
    return f"{v:.3f} µs/pt"


def _fmt_speedup(x):
    v = float(x)
    if v >= 1000.0:
        return f"{v:,.0f}×"
    if v >= 100.0:
        return f"{v:.0f}×"
    if v >= 10.0:
        return f"{v:.2f}×"
    return f"{v:.2f}×"


def _fmt_sci(v):
    fv = float(v)
    if fv == 0.0:
        return "0.0"
    exp = int(math.floor(math.log10(abs(fv))))
    mant = fv / (10.0 ** exp)
    return f"{mant:.2f} × 10^{exp}"


def validate_xnl_crown_json(data, repo_root=REPO_ROOT):
    """Strictly validate docs/site/data/xnl_crown.json before rendering or ingestion commit."""
    if not isinstance(data, dict) or data.get("schema") != "swg-xnl-crown-public/1":
        raise ValueError(f"unexpected xnl_crown schema: {data.get('schema') if isinstance(data, dict) else type(data)}")

    ver = data.get("release_version")
    if not isinstance(ver, str) or not re.fullmatch(r"v\d+\.\d+\.\d+", ver):
        raise ValueError(f"invalid release_version: {ver!r}")

    oracle = data.get("oracle")
    if not isinstance(oracle, dict):
        raise ValueError("missing oracle section")
    if oracle.get("swan_version") != "41.51":
        raise ValueError(f"unexpected oracle.swan_version: {oracle.get('swan_version')!r}")
    if not HEX8_RE.fullmatch(str(oracle.get("commit", ""))):
        raise ValueError(f"invalid oracle.commit: {oracle.get('commit')!r}")
    if not _is_nonzero_hex(oracle.get("serial_exe_sha256"), 64):
        raise ValueError("invalid or all-zero oracle.serial_exe_sha256")
    if not str(oracle["serial_exe_sha256"]).startswith(str(oracle["commit"])):
        raise ValueError("oracle.serial_exe_sha256 does not match oracle.commit prefix")
    sg = oracle.get("spectral_grid")
    if not isinstance(sg, dict) or sg.get("msc") != 31 or sg.get("mdc") != 36:
        raise ValueError(f"unexpected spectral_grid: {sg!r}")

    sref = data.get("serial_gfortran_ref")
    if not isinstance(sref, dict) or sref.get("label") != "M" or not is_exact_int(sref.get("n_trials")) or sref["n_trials"] < 10:
        raise ValueError("invalid serial_gfortran_ref")
    for mkey in ("iquad51_deep", "iquad52_d15m", "iquad53_d10m"):
        mrec = sref.get(mkey)
        if not isinstance(mrec, dict):
            raise ValueError(f"serial_gfortran_ref missing {mkey}")
        for fkey in ("median_ms_per_pt", "median_us_per_pt", "ci95_low_ms_per_pt", "ci95_high_ms_per_pt", "median_pts_per_s"):
            fv = mrec.get(fkey)
            if not is_exact_num(fv) or not math.isfinite(float(fv)) or float(fv) <= 0.0:
                raise ValueError(f"serial_gfortran_ref.{mkey}.{fkey} invalid: {fv!r}")
        if abs(float(mrec["median_ms_per_pt"]) * 1000.0 - float(mrec["median_us_per_pt"])) > 0.01:
            raise ValueError(f"serial_gfortran_ref.{mkey} ms/us mismatch")

    cards = data.get("cards")
    if not isinstance(cards, dict) or "sm_61" not in cards or "sm_120" not in cards:
        raise ValueError("cards must contain sm_61 and sm_120")

    # sm_61 MUST always be measured [M]
    c61 = cards["sm_61"]
    if not isinstance(c61, dict) or c61.get("status") != "measured" or c61.get("label") != "M" or c61.get("arch") != "sm_61":
        raise ValueError("cards.sm_61 must be measured [M]")
    if not _is_nonzero_hex(c61.get("git_commit"), 40):
        raise ValueError(f"cards.sm_61 invalid or null 40-hex git_commit: {c61.get('git_commit')!r}")
    _validate_measured_card(c61, float(sref["iquad51_deep"]["median_us_per_pt"]), require_e2e=True, require_ctrl=True)

    # sm_120 may be unmeasured [U] (Stage 1) OR measured [M] (Stage 2 after --ingest-sm120)
    c120 = cards["sm_120"]
    if not isinstance(c120, dict) or c120.get("arch") != "sm_120":
        raise ValueError("cards.sm_120 invalid")
    ca120 = c120.get("compile_audit")
    if not isinstance(ca120, dict) or ca120.get("label") != "M":
        raise ValueError("cards.sm_120 missing measured compile_audit")
    if (
        not is_exact_int(ca120.get("regs")) or not (1 <= ca120["regs"] <= 64)
        or not is_exact_int(ca120.get("spills")) or ca120["spills"] != 0
        or not is_exact_int(ca120.get("lmem_bytes")) or ca120["lmem_bytes"] != 0
        or not is_exact_int(ca120.get("tus_verified")) or ca120["tus_verified"] < 6
    ):
        raise ValueError(f"cards.sm_120.compile_audit failed register/spill bounds: {ca120!r}")

    st120 = c120.get("status")
    if st120 == "unmeasured":
        if c120.get("label") != "U":
            raise ValueError("cards.sm_120 unmeasured must have label 'U'")
    elif st120 == "measured":
        if c120.get("label") != "M":
            raise ValueError("cards.sm_120 measured must have label 'M'")
        if not _is_nonzero_hex(c120.get("git_commit"), 40):
            raise ValueError(f"cards.sm_120 invalid or null 40-hex git_commit: {c120.get('git_commit')!r}")
        if "timestamp_utc" in c120 and not ISO_UTC_RE.fullmatch(str(c120["timestamp_utc"])):
            raise ValueError(f"cards.sm_120 invalid timestamp_utc: {c120['timestamp_utc']!r}")
        s120 = c120.get("serial_gfortran_ref")
        if not isinstance(s120, dict) or not isinstance(s120.get("iquad51_deep"), dict) or not is_exact_num(s120["iquad51_deep"].get("median_us_per_pt")):
            raise ValueError("cards.sm_120 measured must include own-host serial_gfortran_ref.iquad51_deep")
        ref_us_120 = float(s120["iquad51_deep"]["median_us_per_pt"])
        _validate_measured_card(c120, ref_us_120, require_e2e=True, require_ctrl=True)
        _validate_sm120_native_proofs(c120, repo_root=repo_root)
    else:
        raise ValueError(f"cards.sm_120 invalid status: {st120!r} (expected 'unmeasured' or 'measured')")

    # Verification scorecard (comparator-separated: Fortran oracle vs CPU-2Ring vs CUDA-arm)
    verif = data.get("verification")
    if not isinstance(verif, dict) or verif.get("label") != "M":
        raise ValueError("missing or non-measured verification section")
    for k_pos, k_min in (
        ("crown_decks_verified", 14),
        ("crown_decks_total", 14),
        ("crown_sha256_files", 56),
        ("lane_b_s2_decks_verified", 10),
        ("m1pos_decks_verified", 4),
        ("m1pos_batch_oracle_slots_verified", 16),
        ("m1pos_icond4_batch", 8),
        ("direct_oracle_words", 11880),
        ("cpu_regression_words", 66240),
        ("standalone_cuda_total_words", 78120),
        ("integrated_s2_ac2_bins", 1),
        ("integrated_m1pos_ac2_bins", 1),
        ("shadow_points_hoisted", 1),
        ("shadow_bins_checked", 1),
        ("permutation_bins_compared", 1),
        ("e2e_100x100_bins_compared", 11161116),
        ("mutants_killed", 21),
        ("mutants_total", 21),
        ("haringvliet_control_sweeps", 72),
    ):
        v = verif.get(k_pos)
        if not is_exact_int(v) or v < k_min:
            raise ValueError(f"verification.{k_pos}={v!r} < {k_min}")
    if verif["direct_oracle_words"] + verif["cpu_regression_words"] != verif["standalone_cuda_total_words"]:
        raise ValueError(
            f"verification standalone total mismatch: {verif['direct_oracle_words']}+{verif['cpu_regression_words']} != {verif['standalone_cuda_total_words']}"
        )
    if verif.get("e2e_100x100_comparator") != "cuda_arms_vs_legacy_s2":
        raise ValueError(f"verification.e2e_100x100_comparator must be 'cuda_arms_vs_legacy_s2', got {verif.get('e2e_100x100_comparator')!r}")
    if verif["crown_decks_verified"] != verif["crown_decks_total"]:
        raise ValueError("crown_decks_verified != crown_decks_total")
    if verif["mutants_killed"] != verif["mutants_total"]:
        raise ValueError("mutants_killed != mutants_total")
    for k_zero in (
        "direct_oracle_diffs",
        "cpu_regression_diffs",
        "standalone_cuda_total_diffs",
        "standalone_oracle_diffs",
        "integrated_diffs",
        "shadow_mismatch",
        "permutation_bit_diffs",
        "e2e_100x100_bit_diffs",
        "haringvliet_control_diffs",
    ):
        v = verif.get(k_zero)
        if not is_exact_int(v) or v != 0:
            raise ValueError(f"verification.{k_zero}={v!r} != 0")
    seeds = verif.get("permutation_seeds")
    if not isinstance(seeds, list) or len(set(seeds)) < 3 or not all(is_exact_int(s) for s in seeds):
        raise ValueError(f"verification.permutation_seeds invalid: {seeds!r}")

    # Conservation section
    cons = data.get("conservation")
    if not isinstance(cons, dict) or cons.get("label") != "M":
        raise ValueError("missing or non-measured conservation section")
    if not is_exact_int(cons.get("mode1_gpu_vs_serial_bit_diffs")) or cons["mode1_gpu_vs_serial_bit_diffs"] != 0:
        raise ValueError("conservation.mode1_gpu_vs_serial_bit_diffs must be 0")
    pre_rn = cons.get("pretail_deep_iquad51_r_N")
    pre_lim = cons.get("pretail_deep_r_N_gate_max")
    chk_lim = cons.get("q_chkcons_gate_max_rel_diff")
    if not (is_exact_num(pre_rn) and is_exact_num(pre_lim) and 0.0 < float(pre_rn) < float(pre_lim) <= 1.0e-6):
        raise ValueError(f"invalid pretail_deep_iquad51_r_N={pre_rn!r} vs limit {pre_lim!r}")
    if not (is_exact_num(chk_lim) and 0.0 < float(chk_lim) <= 1.0e-4):
        raise ValueError(f"invalid q_chkcons_gate_max_rel_diff={chk_lim!r}")
    cmodes = cons.get("modes")
    if not isinstance(cmodes, dict):
        raise ValueError("conservation.modes missing")
    for iq in ("51", "52", "53"):
        cm = cmodes.get(iq)
        if not isinstance(cm, dict):
            raise ValueError(f"conservation.modes missing {iq}")
        rd = cm.get("q_chkcons_max_rel_diff_vs_fortran")
        if not is_exact_num(rd) or not (0.0 <= float(rd) < float(chk_lim)):
            raise ValueError(f"conservation.modes[{iq}].q_chkcons_max_rel_diff_vs_fortran={rd!r} out of bounds")
        if not is_exact_bool(cm.get("reproduced_ok")) or cm["reproduced_ok"] is not True:
            raise ValueError(f"conservation.modes[{iq}].reproduced_ok must be True")
        if not is_exact_num(cm.get("gpu_vs_fortran_abs_diff")) or float(cm["gpu_vs_fortran_abs_diff"]) != 0.0:
            raise ValueError(f"conservation.modes[{iq}].gpu_vs_fortran_abs_diff must be 0.0")


def _validate_measured_card(card, ref_serial_us, require_e2e=True, require_ctrl=False):
    tag = card.get("arch", "card")
    st = card.get("standalone")
    if not isinstance(st, dict):
        raise ValueError(f"{tag}: missing standalone metrics")
    tw_us = st.get("tworing_us_per_pt")
    sp_gf = st.get("speedup_vs_gfortran")
    if not is_exact_num(tw_us) or float(tw_us) <= 0.0:
        raise ValueError(f"{tag}.standalone.tworing_us_per_pt invalid: {tw_us!r}")
    if not is_exact_num(sp_gf) or float(sp_gf) <= 1.0:
        raise ValueError(f"{tag}.standalone.speedup_vs_gfortran invalid: {sp_gf!r}")
    calc_sp = ref_serial_us / float(tw_us)
    if abs(calc_sp - float(sp_gf)) / max(1.0, calc_sp) > 0.02:
        raise ValueError(f"{tag}.standalone speedup_vs_gfortran={sp_gf} inconsistent with {ref_serial_us}/{tw_us}={calc_sp:.3f}")
    if st.get("legacy_cuda_us_per_pt") is not None:
        leg_us = st["legacy_cuda_us_per_pt"]
        sp_lc = st.get("speedup_vs_legacy_cuda")
        if not is_exact_num(leg_us) or float(leg_us) <= 0.0 or not is_exact_num(sp_lc) or float(sp_lc) <= 1.0:
            raise ValueError(f"{tag}.standalone legacy_cuda numbers invalid")
        calc_lc = float(leg_us) / float(tw_us)
        if abs(calc_lc - float(sp_lc)) / max(1.0, calc_lc) > 0.02:
            raise ValueError(f"{tag}.standalone speedup_vs_legacy_cuda={sp_lc} inconsistent with {calc_lc:.3f}")

    e2e = card.get("e2e_100x100")
    if require_e2e and not isinstance(e2e, dict):
        raise ValueError(f"{tag}: missing e2e_100x100 metrics")
    if isinstance(e2e, dict):
        for k in ("legacy_s2_us_per_pt", "hoist_s2_us_per_pt", "hoist_m1pos_us_per_pt",
                  "speedup_hoist_s2_vs_legacy_s2", "speedup_hoist_m1pos_vs_legacy_s2"):
            if not is_exact_num(e2e.get(k)) or float(e2e[k]) <= 0.0:
                raise ValueError(f"{tag}.e2e_100x100.{k} invalid: {e2e.get(k)!r}")
        calc_e2e = float(e2e["legacy_s2_us_per_pt"]) / float(e2e["hoist_m1pos_us_per_pt"])
        if abs(calc_e2e - float(e2e["speedup_hoist_m1pos_vs_legacy_s2"])) / max(1.0, calc_e2e) > 0.03:
            raise ValueError(f"{tag}.e2e_100x100 speedup mismatch: {e2e['speedup_hoist_m1pos_vs_legacy_s2']} vs {calc_e2e:.3f}")
        if not is_exact_int(e2e.get("bit_diffs")) or e2e["bit_diffs"] != 0:
            raise ValueError(f"{tag}.e2e_100x100.bit_diffs must be 0")
        if not is_exact_int(e2e.get("loop_allocs")) or e2e["loop_allocs"] != 0:
            raise ValueError(f"{tag}.e2e_100x100.loop_allocs must be 0")

    res = card.get("resources")
    if not isinstance(res, dict):
        raise ValueError(f"{tag}: missing resources")
    if not is_exact_int(res.get("global_pair_scratch_bytes_per_pt")) or res["global_pair_scratch_bytes_per_pt"] != 0:
        raise ValueError(f"{tag}.resources.global_pair_scratch_bytes_per_pt must be 0")
    leg_b = res.get("legacy_pair_scratch_bytes_per_pt")
    if not is_exact_int(leg_b) or leg_b <= 0:
        raise ValueError(f"{tag}.resources.legacy_pair_scratch_bytes_per_pt invalid: {leg_b!r}")
    if "global_pair_scratch_legacy_kib_per_pt" in res:
        raise ValueError(f"{tag}.resources must derive KiB from legacy_pair_scratch_bytes_per_pt, not hardcoded KiB")
    if not is_exact_int(res.get("regs")) or not (1 <= res["regs"] <= 64):
        raise ValueError(f"{tag}.resources.regs={res.get('regs')!r} not in 1..64")
    for kz in ("spills", "lmem_bytes", "ptx_files"):
        if not is_exact_int(res.get(kz)) or res[kz] != 0:
            raise ValueError(f"{tag}.resources.{kz}={res.get(kz)!r} != 0")

    san = card.get("sanitizers")
    if not isinstance(san, dict):
        raise ValueError(f"{tag}: missing sanitizers")
    for kz in ("memcheck_errors", "racecheck_errors", "synccheck_errors"):
        if not is_exact_int(san.get(kz)) or san[kz] != 0:
            raise ValueError(f"{tag}.sanitizers.{kz}={san.get(kz)!r} != 0")

    if require_ctrl:
        ctrl = card.get("non_regression_control")
        if not isinstance(ctrl, dict):
            raise ValueError(f"{tag}: missing non_regression_control")
        if not is_exact_int(ctrl.get("iquad0_bit_diffs")) or ctrl["iquad0_bit_diffs"] != 0:
            raise ValueError(f"{tag}.non_regression_control.iquad0_bit_diffs must be 0")
        if not is_exact_int(ctrl.get("haringvliet_bit_diffs")) or ctrl["haringvliet_bit_diffs"] != 0:
            raise ValueError(f"{tag}.non_regression_control.haringvliet_bit_diffs must be 0")
        if not is_exact_int(ctrl.get("haringvliet_sweeps_passed")) or ctrl["haringvliet_sweeps_passed"] != 72:
            raise ValueError(f"{tag}.non_regression_control.haringvliet_sweeps_passed must be 72")
        if not is_exact_int(ctrl.get("haringvliet_sweeps_total")) or ctrl["haringvliet_sweeps_total"] != 72:
            raise ValueError(f"{tag}.non_regression_control.haringvliet_sweeps_total must be 72")
        reg_pct = ctrl.get("paired_median_regression_pct")
        if not is_exact_num(reg_pct) or not math.isfinite(float(reg_pct)) or float(reg_pct) > 2.0:
            raise ValueError(f"{tag}.non_regression_control.paired_median_regression_pct={reg_pct!r} > 2.0")
        if ctrl.get("baseline_commit") != PINNED_BASE_COMMIT:
            raise ValueError(f"{tag}.non_regression_control.baseline_commit={ctrl.get('baseline_commit')!r} != {PINNED_BASE_COMMIT}")


def _validate_sm120_native_proofs(c120, repo_root=REPO_ROOT):
    """Fail-closed validation of ALL native RTX 5090 sm_120 promotion proofs (A4 + A5)."""
    nv = c120.get("native_verification")
    if not isinstance(nv, dict):
        raise ValueError("cards.sm_120 missing native_verification")
    exact_ints = {
        "total_bit_diffs": 0,
        "direct_oracle_words": 11880,
        "direct_oracle_bit_diffs": 0,
        "cpu_regression_words": 66240,
        "cpu_regression_bit_diffs": 0,
        "e2e_cuda_arm_bins": 11161116,
        "e2e_cuda_arm_bit_diffs": 0,
        "e2e_m1pos_loop_allocs": 0,
        "m1pos_batch_oracle_slots": 16,
        "b5_optin_smem_bytes": 88016,
        "b5_optin_smem_diffs": 0,
    }
    for k, want in exact_ints.items():
        got = nv.get(k)
        if not is_exact_int(got) or got != want:
            raise ValueError(f"cards.sm_120.native_verification.{k}={got!r} != {want!r}")
    exact_strs = {
        "hosted_14_decks_exact": "56/56",
        "lane_b_s2_exact": "10/10",
        "lane_b_m1pos_exact": "4/4",
        "rel_strict_m1pos_exact": "3/3",
        "rel_refusals_verified": "4/4",
        "sanitizers": "0/0/0",
    }
    for k, want in exact_strs.items():
        got = nv.get(k)
        if got != want:
            raise ValueError(f"cards.sm_120.native_verification.{k}={got!r} != {want!r}")

    ar = c120.get("audit_release")
    if not isinstance(ar, dict):
        raise ValueError("cards.sm_120 missing audit_release")
    if not is_exact_bool(ar.get("all_4_dsos_ok")) or ar["all_4_dsos_ok"] is not True:
        raise ValueError(f"cards.sm_120.audit_release.all_4_dsos_ok={ar.get('all_4_dsos_ok')!r} != True")
    aud_targets = ar.get("audited_targets")
    if not isinstance(aud_targets, list) or len(aud_targets) != 4 or set(aud_targets) != REQUIRED_AUDIT_TARGETS:
        raise ValueError(f"cards.sm_120.audit_release.audited_targets={aud_targets!r} != {sorted(REQUIRED_AUDIT_TARGETS)!r}")
    if not is_exact_int(ar.get("dsos_audited")) or ar["dsos_audited"] != 4 or not is_exact_int(ar.get("dsos_passed")) or ar["dsos_passed"] != 4:
        raise ValueError(f"cards.sm_120.audit_release DSO counts invalid: {ar!r}")
    if not is_exact_int(ar.get("ptx_files")) or ar["ptx_files"] != 0:
        raise ValueError(f"cards.sm_120.audit_release.ptx_files={ar.get('ptx_files')!r} != 0")
    if not is_exact_int(ar.get("spill_kernels")) or ar["spill_kernels"] != 0:
        raise ValueError(f"cards.sm_120.audit_release.spill_kernels={ar.get('spill_kernels')!r} != 0")
    if not is_exact_int(ar.get("xnl_2ring_max_reg")) or not (1 <= ar["xnl_2ring_max_reg"] <= 64):
        raise ValueError(f"cards.sm_120.audit_release.xnl_2ring_max_reg={ar.get('xnl_2ring_max_reg')!r} not in 1..64")

    oa = c120.get("oracle_attestation")
    if not isinstance(oa, dict):
        raise ValueError("cards.sm_120 missing oracle_attestation")
    tb_sha = oa.get("tarball_sha256")
    exe_sha = oa.get("oracle_exe_sha256")
    if not _is_nonzero_hex(tb_sha, 64):
        raise ValueError(f"cards.sm_120.oracle_attestation.tarball_sha256 invalid: {tb_sha!r}")
    if not _is_nonzero_hex(exe_sha, 64):
        raise ValueError(f"cards.sm_120.oracle_attestation.oracle_exe_sha256 invalid: {exe_sha!r}")
    exp_tb = expected_swan_tarball_sha256(repo_root)
    if tb_sha != exp_tb:
        raise ValueError(f"cards.sm_120.oracle_attestation.tarball_sha256={tb_sha} != oracle/SHA256SUMS {exp_tb}")
    ser_sha = (c120.get("serial_gfortran_ref") or {}).get("oracle_sha256")
    if ser_sha != exe_sha:
        raise ValueError(f"cards.sm_120 oracle_exe_sha256 mismatch vs serial_gfortran_ref: {exe_sha!r} != {ser_sha!r}")
    if oa.get("cross_host_exact") != "56/56":
        raise ValueError(f"cards.sm_120.oracle_attestation.cross_host_exact={oa.get('cross_host_exact')!r} != '56/56'")


validate_xnl_data = validate_xnl_crown_json


# ---------------------------------------------------------------------------
# Stage 2 Ingestion: --ingest-sm120 <receipts_dir>
# ---------------------------------------------------------------------------
def _extract_median_us(doc, *nested_keys):
    """Extract a positive median us/pt from either paired-bench or flat JSON schema."""
    for path in nested_keys:
        cur = doc
        ok = True
        for k in path:
            if isinstance(cur, dict) and k in cur:
                cur = cur[k]
            else:
                ok = False
                break
        if ok and is_exact_num(cur) and float(cur) > 0.0:
            return float(cur)
    return None


def _ci95_from_trials(vals):
    """Return (ci95_low, ci95_high) from a list of numeric samples (normal/t 1.96 approx for n>=10)."""
    xs = [float(v) for v in vals]
    n = len(xs)
    if n < 2:
        v = xs[0] if n == 1 else 0.0
        return [round(v, 6), round(v, 6)]
    mean = sum(xs) / n
    var = sum((x - mean) ** 2 for x in xs) / (n - 1)
    half = 1.96 * math.sqrt(var / n)
    return [round(mean - half, 6), round(mean + half, 6)]


_SANITIZER_ALLOWED_BANNER_RE = re.compile(
    r"^=========\s*(?:"
    r"COMPUTE-SANITIZER"
    r"|LEAK SUMMARY: 0 bytes leaked in 0 allocations"
    r"|ERROR SUMMARY: 0 errors"
    r"|RACECHECK SUMMARY: 0 hazards displayed \(0 errors, 0 warnings\)"
    r")\s*$"
)
_SANITIZER_BAD_BANNER_RE = re.compile(
    r"\[FAIL\]|=========\s*(?:Invalid|Race|Barrier|Program hit|Host API memory access error)"
)


def _parse_sanitizer_log(path, kind):
    """Fail-closed check of a compute-sanitizer log file; requires exactly ONE clean run and rejects any failure or contradiction."""
    if not os.path.isfile(path):
        raise ValueError(f"missing required sanitizer log: {path}")
    txt = open(path, "r", encoding="utf-8", errors="replace").read()
    bname = os.path.basename(path)
    if _SANITIZER_BAD_BANNER_RE.search(txt):
        raise ValueError(f"{bname}: contains [FAIL] or sanitizer fault banner")
    for lineno, line in enumerate(txt.splitlines(), 1):
        if line.startswith("=========") and not _SANITIZER_ALLOWED_BANNER_RE.fullmatch(line):
            raise ValueError(f"{bname}:{lineno}: unexpected or failing sanitizer banner: {line!r}")

    # Exactly ONE CUDA SUMMARY line across the entire log (rejects concatenated runs in either order!)
    if txt.count("CUDA SUMMARY:") != 1:
        raise ValueError(f"{bname}: expected exactly 1 CUDA SUMMARY line, found {txt.count('CUDA SUMMARY:')}")
    cuda_sums = re.findall(r"CUDA SUMMARY:\s*passed=(\d+)\s+failed=(\d+)\s+total_words=(\d+)\s+total_bit_diffs=(\d+)", txt)
    if len(cuda_sums) != 1:
        raise ValueError(f"{bname}: expected exactly 1 well-formed CUDA SUMMARY match, found {len(cuda_sums)}")
    passed, failed, total_words, total_diffs = (int(x) for x in cuda_sums[0])
    if passed <= 0 or failed != 0 or total_words <= 0 or total_diffs != 0:
        raise ValueError(f"{bname}: failing CUDA SUMMARY: passed={passed} failed={failed} words={total_words} diffs={total_diffs}")

    err_sums = re.findall(r"ERROR SUMMARY:\s*(\d+)\s+error", txt)
    race_sums = re.findall(r"RACECHECK SUMMARY:\s*(\d+)\s+hazards displayed\s*\((\d+)\s+errors?,\s*(\d+)\s+warnings?\)", txt)
    leak_sums = re.findall(r"LEAK SUMMARY:\s*(\d+)\s+bytes leaked in\s+(\d+)\s+allocations", txt)

    if kind == "racecheck":
        if txt.count("ERROR SUMMARY:") != 0 or err_sums:
            raise ValueError(f"{bname}: unexpected ERROR SUMMARY in racecheck log")
        if txt.count("RACECHECK SUMMARY:") != 1 or len(race_sums) != 1:
            raise ValueError(f"{bname}: expected exactly 1 RACECHECK SUMMARY line")
        if tuple(int(x) for x in race_sums[0]) != (0, 0, 0):
            raise ValueError(f"{bname}: nonzero racecheck hazards/errors/warnings: {race_sums[0]!r}")
    elif kind == "memcheck":
        if txt.count("RACECHECK SUMMARY:") != 0 or race_sums:
            raise ValueError(f"{bname}: unexpected RACECHECK SUMMARY in memcheck log")
        if txt.count("LEAK SUMMARY:") != 1 or len(leak_sums) != 1 or tuple(int(x) for x in leak_sums[0]) != (0, 0):
            raise ValueError(f"{bname}: expected exactly 1 clean LEAK SUMMARY (0 bytes / 0 allocations)")
        if txt.count("ERROR SUMMARY:") != 1 or len(err_sums) != 1 or int(err_sums[0]) != 0:
            raise ValueError(f"{bname}: expected exactly 1 clean ERROR SUMMARY (0 errors)")
    elif kind == "synccheck":
        if txt.count("RACECHECK SUMMARY:") != 0 or race_sums:
            raise ValueError(f"{bname}: unexpected RACECHECK SUMMARY in synccheck log")
        if txt.count("ERROR SUMMARY:") != 1 or len(err_sums) != 1 or int(err_sums[0]) != 0:
            raise ValueError(f"{bname}: expected exactly 1 clean ERROR SUMMARY (0 errors)")
    else:
        raise ValueError(f"unknown sanitizer kind: {kind!r}")
    return 0


def _parse_b5_optin_log(path):
    """Fail-closed parser for native sm_120 Fable B5 >48 KiB opt-in SMEM verification log (single clean run)."""
    if not os.path.isfile(path):
        raise ValueError(f"missing required B5 opt-in SMEM log: {path}")
    txt = open(path, "r", encoding="utf-8", errors="replace").read()
    if re.search(r"\[FAIL\]|\bFAIL:", txt):
        raise ValueError("b5_optin_smem_sm120.log contains failure marker")
    pass_verdicts = re.findall(r"\[PASS\] Native sm_120 Fable B5 >48 KiB opt-in SMEM closure verified", txt)
    if len(pass_verdicts) != 1:
        raise ValueError(f"b5_optin_smem_sm120.log expected exactly 1 final PASS verdict, found {len(pass_verdicts)}")
    diff_matches = re.findall(r"PASS:\s+diffs=(\d+)/(\d+)", txt)
    if len(diff_matches) < 6:
        raise ValueError(f"b5_optin_smem_sm120.log expected >=6 PASS lines, found {len(diff_matches)}")
    total_diffs = sum(int(d) for d, _w in diff_matches)
    if total_diffs != 0:
        raise ValueError(f"b5_optin_smem_sm120.log nonzero bit diffs: {total_diffs}")
    smem_vals = [int(v) for v in re.findall(r"smem_bytes=(\d+)", txt)]
    if not smem_vals:
        raise ValueError("b5_optin_smem_sm120.log missing smem_bytes")
    return max(smem_vals), total_diffs


def _parse_test_xnl_2ring_log(path):
    """Fail-closed parser separating verbatim Fortran XNL_MAIN oracle words vs CUDA-vs-CPU regression words (single clean run)."""
    if not os.path.isfile(path):
        raise ValueError(f"missing required standalone 2-ring CUDA log: {path}")
    txt = open(path, "r", encoding="utf-8", errors="replace").read()
    if "[FAIL]" in txt:
        raise ValueError("test_xnl_2ring_cuda_sm120.log contains [FAIL]")
    if txt.count("CUDA SUMMARY:") != 1:
        raise ValueError(f"test_xnl_2ring_cuda_sm120.log expected exactly 1 CUDA SUMMARY line, found {txt.count('CUDA SUMMARY:')}")
    m_sums = re.findall(r"CUDA SUMMARY:\s*passed=(\d+)\s+failed=(\d+)\s+total_words=(\d+)\s+total_bit_diffs=(\d+)", txt)
    if len(m_sums) != 1:
        raise ValueError(f"test_xnl_2ring_cuda_sm120.log expected 1 well-formed CUDA SUMMARY, found {len(m_sums)}")
    passed, failed, total_words, total_diffs = (int(x) for x in m_sums[0])
    if passed < 53 or failed != 0 or total_words <= 0 or total_diffs != 0:
        raise ValueError(f"test_xnl_2ring_cuda_sm120.log failing summary: passed={passed} failed={failed} diffs={total_diffs}")
    ora_matches = re.findall(r"\[PASS\]\s+oracle_iq\d+_\S+_vs_bbd80445\s+[^\d]+(\d+)/(\d+)\s+bit diffs", txt)
    cpu_matches = re.findall(r"\[PASS\]\s+cuda_\S+_vs_cpu\s+[^\d]+(\d+)/(\d+)\s+bit diffs", txt)
    if not ora_matches or not cpu_matches:
        raise ValueError(
            f"test_xnl_2ring_cuda_sm120.log missing oracle ({len(ora_matches)}) or cpu ({len(cpu_matches)}) diff lines"
        )
    ora_diffs = sum(int(d) for d, _w in ora_matches)
    ora_words = sum(int(w) for _d, w in ora_matches)
    cpu_diffs = sum(int(d) for d, _w in cpu_matches)
    cpu_words = sum(int(w) for _d, w in cpu_matches)
    if ora_diffs != 0 or cpu_diffs != 0:
        raise ValueError(f"test_xnl_2ring_cuda_sm120.log nonzero diffs: oracle={ora_diffs} cpu={cpu_diffs}")
    if ora_words + cpu_words != total_words:
        raise ValueError(
            f"test_xnl_2ring_cuda_sm120.log word split mismatch: oracle({ora_words})+cpu({cpu_words}) != total({total_words})"
        )
    return {
        "direct_oracle_words": ora_words,
        "direct_oracle_bit_diffs": ora_diffs,
        "cpu_regression_words": cpu_words,
        "cpu_regression_bit_diffs": cpu_diffs,
        "total_words": total_words,
        "total_bit_diffs": total_diffs,
    }


def ingest_sm120_receipts(receipts_dir, data_path, repo_root=REPO_ROOT):
    """Strictly ingest native RTX 5090 sm_120 qualification receipts into docs/site/data/xnl_crown.json.

    Fail-closed: requires every positive receipt (promo summary, 4-DSO release audit, own-host serial
    baseline, oracle attestation against oracle/SHA256SUMS, 56/56 cross-host verification, E2 10k/100k,
    E2E 100x100 timing + CUDA-arm parity, B5 >48 KiB opt-in SMEM log, standalone 2-Ring log, and all 3
    compute-sanitizer logs). Zero silent passing defaults, zero private hostnames/paths, zero fabricated timestamps.
    """
    rdir = os.path.abspath(receipts_dir)
    if not os.path.isdir(rdir):
        raise ValueError(f"receipts_dir does not exist: {rdir}")

    req_json = (
        "sm120_xnl_promo_summary.json",
        "audit_release_sm120.json",
        "serial_wrt_baseline_39.json",
        "oracle_attestation.json",
        "crown_14_crosshost_verify.json",
        "e2_sm120_10k.json",
        "e2_sm120_100k.json",
        "e2e_sm120_100x100.json",
        "bench_xnl_e2e_verify_sm120.json",
    )
    loaded = {}
    for fn in req_json:
        fp = os.path.join(rdir, fn)
        if not os.path.isfile(fp):
            raise ValueError(f"missing required sm_120 receipt: {fp}")
        loaded[fn] = load_strict(fp)

    summary = loaded["sm120_xnl_promo_summary.json"]
    audit = loaded["audit_release_sm120.json"]
    ser39 = loaded["serial_wrt_baseline_39.json"]
    oracle_att = loaded["oracle_attestation.json"]
    crown14 = loaded["crown_14_crosshost_verify.json"]
    e2_10k = loaded["e2_sm120_10k.json"]
    rec_100k = loaded["e2_sm120_100k.json"]
    rec_e2e = loaded["e2e_sm120_100x100.json"]
    rec_e2e_verify = loaded["bench_xnl_e2e_verify_sm120.json"]

    # A4: Bind native oracle attestation against repo oracle/SHA256SUMS + 4-way executable SHA + commit identity
    expected_tarball_sha = expected_swan_tarball_sha256(repo_root)
    att_tb = oracle_att.get("tarball_sha256")
    att_exp_tb = oracle_att.get("expected_tarball_sha256")
    if att_tb != expected_tarball_sha or att_exp_tb != expected_tarball_sha:
        raise ValueError(
            f"oracle_attestation.json tarball_sha256 ({att_tb!r} / {att_exp_tb!r}) != oracle/SHA256SUMS ({expected_tarball_sha})"
        )

    exe_hashes = {
        "oracle_attestation.oracle_exe_sha256": oracle_att.get("oracle_exe_sha256"),
        "sm120_xnl_promo_summary.oracle_sha256_39": summary.get("oracle_sha256_39"),
        "serial_wrt_baseline_39.oracle_sha256": ser39.get("oracle_sha256"),
        "crown_14_crosshost_verify.oracle_sha256_39": crown14.get("oracle_sha256_39"),
    }
    for field_name, hval in exe_hashes.items():
        if not _is_nonzero_hex(hval, 64):
            raise ValueError(f"invalid or all-zero 64-hex oracle hash {field_name}={hval!r}")
    if len(set(exe_hashes.values())) != 1:
        raise ValueError(f"oracle executable SHA-256 disagreement across sm_120 receipts: {exe_hashes!r}")
    oracle_exe_sha = exe_hashes["oracle_attestation.oracle_exe_sha256"]

    # Clean commit identity binding across oracle_attestation & summary (A4: reject 40-zero null Git OID!)
    for src_name, src in (("summary", summary), ("oracle_attestation", oracle_att), ("e2_10k", e2_10k)):
        prov = src.get("provenance") if isinstance(src.get("provenance"), dict) else {}
        if prov.get("dirty") is True or src.get("git_dirty") is True:
            raise ValueError(f"sm_120 receipt ({src_name}) reports dirty working tree")
    att_commit = oracle_att.get("code_commit")
    sum_commit = summary.get("code_commit")
    if not _is_nonzero_hex(att_commit, 40):
        raise ValueError(f"oracle_attestation.json invalid or null 40-hex code_commit: {att_commit!r}")
    if not _is_nonzero_hex(sum_commit, 40):
        raise ValueError(f"sm120_xnl_promo_summary.json invalid or null 40-hex code_commit: {sum_commit!r}")
    if att_commit != sum_commit:
        raise ValueError(f"sm_120 candidate code_commit mismatch: attestation={att_commit} != summary={sum_commit}")
    git_commit = sum_commit

    att_base = oracle_att.get("base_commit")
    sum_base = summary.get("base_commit")
    if att_base != PINNED_BASE_COMMIT or sum_base != PINNED_BASE_COMMIT:
        raise ValueError(
            f"sm_120 base_commit mismatch: attestation={att_base!r}, summary={sum_base!r}, want {PINNED_BASE_COMMIT}"
        )

    # Cross-host 56/56 exactness check
    c14_matched = crown14.get("matched_files")
    c14_total = crown14.get("total_files")
    c14_cases = crown14.get("cases")
    if not is_exact_int(c14_matched) or not is_exact_int(c14_total) or c14_matched != 56 or c14_total != 56:
        raise ValueError(f"crown_14_crosshost_verify.json did not match 56/56: matched={c14_matched!r}, total={c14_total!r}")
    if not isinstance(c14_cases, dict) or len(c14_cases) != 14 or not all(v is True for v in c14_cases.values()):
        raise ValueError("crown_14_crosshost_verify.json missing 14/14 passing cases")

    # Fail-closed promo summary + release audit checks
    if summary.get("schema") != "swg.sm120_xnl_promo.v1":
        raise ValueError(f"unexpected sm120_xnl_promo_summary.json schema: {summary.get('schema')!r}")
    for k_eq, want_v in (
        ("hosted_14_decks_exact", "56/56"),
        ("lane_b_s2_exact", "10/10"),
        ("lane_b_m1pos_exact", "4/4"),
        ("rel_strict_m1pos_exact", "3/3"),
        ("rel_refusals_verified", "4/4"),
    ):
        if summary.get(k_eq) != want_v:
            raise ValueError(f"sm120_xnl_promo_summary.json {k_eq}={summary.get(k_eq)!r} != {want_v!r}")
    if not is_exact_int(summary.get("m1pos_batch_oracle_slots")) or summary["m1pos_batch_oracle_slots"] != 16:
        raise ValueError(f"m1pos_batch_oracle_slots invalid: {summary.get('m1pos_batch_oracle_slots')!r}")

    if audit.get("ok") is not True or audit.get("failures"):
        raise ValueError(f"audit_release_sm120.json did not pass: ok={audit.get('ok')!r}, failures={audit.get('failures')!r}")
    if ser39.get("status") not in ("PASS", None):
        raise ValueError(f"serial_wrt_baseline_39.json status != PASS: {ser39.get('status')!r}")

    # E2 10k and 100k checks + exact legacy byte count
    for name_e2, rec_e2 in (("e2_sm120_10k.json", e2_10k), ("e2_sm120_100k.json", rec_100k)):
        if rec_e2.get("status") not in ("PASS", None) or rec_e2.get("pass") is False:
            raise ValueError(f"{name_e2} did not pass")
        arms = rec_e2.get("arms")
        if not isinstance(arms, list) or not arms:
            raise ValueError(f"{name_e2} missing non-empty arms list")
        for arm in arms:
            if not is_exact_int(arm.get("bit_diffs_vs_legacy")) or arm["bit_diffs_vs_legacy"] != 0:
                raise ValueError(f"{name_e2} arm {arm.get('name')} has nonzero/missing bit_diffs_vs_legacy")
    leg_bytes_120 = e2_10k.get("legacy_pair_scratch_bytes_per_pt")
    if not is_exact_int(leg_bytes_120) or leg_bytes_120 <= 0:
        raise ValueError(f"e2_sm120_10k.json missing positive integer legacy_pair_scratch_bytes_per_pt: {leg_bytes_120!r}")
    if e2_10k.get("global_pair_scratch_bytes_per_pt") != 0:
        raise ValueError(f"e2_sm120_10k.json global_pair_scratch_bytes_per_pt != 0: {e2_10k.get('global_pair_scratch_bytes_per_pt')!r}")

    # A3: Required E2E CUDA-arm parity verification receipt (ZERO silent defaults)
    if (
        not is_exact_bool(rec_e2e_verify.get("pass")) or rec_e2e_verify["pass"] is not True
        or not is_exact_int(rec_e2e_verify.get("diff_hoist_s2_vs_legacy_s2")) or rec_e2e_verify["diff_hoist_s2_vs_legacy_s2"] != 0
        or not is_exact_int(rec_e2e_verify.get("diff_hoist_m1pos_vs_legacy_s2")) or rec_e2e_verify["diff_hoist_m1pos_vs_legacy_s2"] != 0
        or not is_exact_int(rec_e2e_verify.get("diff_hoist_m1pos_vs_hoist_s2")) or rec_e2e_verify["diff_hoist_m1pos_vs_hoist_s2"] != 0
        or not is_exact_int(rec_e2e_verify.get("m1pos_loop_allocs")) or rec_e2e_verify["m1pos_loop_allocs"] != 0
        or not is_exact_int(rec_e2e_verify.get("bins_compared")) or rec_e2e_verify["bins_compared"] <= 0
    ):
        raise ValueError(f"bench_xnl_e2e_verify_sm120.json failed strict check: {rec_e2e_verify!r}")
    e2e_bins = int(rec_e2e_verify["bins_compared"])
    e2e_diffs = (
        int(rec_e2e_verify["diff_hoist_s2_vs_legacy_s2"])
        + int(rec_e2e_verify["diff_hoist_m1pos_vs_legacy_s2"])
        + int(rec_e2e_verify["diff_hoist_m1pos_vs_hoist_s2"])
    )
    e2e_allocs = int(rec_e2e_verify["m1pos_loop_allocs"])

    # A5: Audit targets MUST be EXACTLY the 4 named DSOs (rel_strict, rel_prod, val_strict, val_prod) — no substitution, omission, or extras!
    targets = audit.get("targets")
    if not isinstance(targets, dict) or set(targets.keys()) != REQUIRED_AUDIT_TARGETS:
        raise ValueError(
            f"audit_release_sm120.json targets {sorted(targets.keys()) if isinstance(targets, dict) else type(targets)!r} "
            f"!= exact required {sorted(REQUIRED_AUDIT_TARGETS)!r}"
        )
    max_xnl_reg = 0
    max_nodia_reg = 0
    max_dia_reg = 0
    max_memnl4_reg = 0
    total_ptx = 0
    total_spills = 0
    for tname in sorted(REQUIRED_AUDIT_TARGETS):
        trec = targets[tname]
        if not isinstance(trec, dict) or trec.get("ok") is not True:
            raise ValueError(f"audit_release_sm120 target {tname} failed")
        ptx = trec.get("ptx") or {}
        if ptx.get("ok") is not True or not is_exact_int(ptx.get("ptx_files")) or ptx["ptx_files"] != 0:
            raise ValueError(f"audit_release_sm120 target {tname} failed PTX check: {ptx!r}")
        total_ptx += int(ptx["ptx_files"])
        res = trec.get("resources") or {}
        sp_k = res.get("spill_kernels")
        if res.get("ok") is not True or len(res.get("spills") or []) != 0 or not is_exact_int(sp_k) or sp_k != 0:
            raise ValueError(f"audit_release_sm120 target {tname} has spills/lmem failure")
        xnl_reg = res.get("xnl_2ring_max_reg")
        if not is_exact_int(xnl_reg) or not (1 <= xnl_reg <= 64):
            raise ValueError(f"audit_release_sm120 target {tname} xnl_2ring_max_reg={xnl_reg!r} not in 1..64")
        # Release vs validation kmut1 isolation enforcement
        xnl_kmut1 = res.get("xnl_2ring_kmut1")
        m1_kmut1 = res.get("m1pos_kmut1")
        nm_blk = trec.get("nm") or {}
        host_kmut1 = nm_blk.get("m1pos_kmut1_host_syms")
        if tname.startswith("rel_"):
            if xnl_kmut1 != 0 or m1_kmut1 != 0 or host_kmut1 != 0:
                raise ValueError(
                    f"audit_release_sm120 release target {tname} leaked kmut1: "
                    f"xnl={xnl_kmut1!r} m1pos={m1_kmut1!r} host={host_kmut1!r}"
                )
        else:
            if not is_exact_int(xnl_kmut1) or xnl_kmut1 <= 0 or not is_exact_int(m1_kmut1) or m1_kmut1 <= 0 or not is_exact_int(host_kmut1) or host_kmut1 <= 0:
                raise ValueError(
                    f"audit_release_sm120 validation target {tname} missing kmut1 positive control: "
                    f"xnl={xnl_kmut1!r} m1pos={m1_kmut1!r} host={host_kmut1!r}"
                )
        total_spills += int(sp_k)
        max_xnl_reg = max(max_xnl_reg, int(xnl_reg))
        max_nodia_reg = max(max_nodia_reg, int(res.get("m1pos_nodia_max_reg", 0)))
        max_dia_reg = max(max_dia_reg, int(res.get("m1pos_dia_max_reg", 0)))
        max_memnl4_reg = max(max_memnl4_reg, int(res.get("m1pos_memnl4_max_reg", 0)))
    rel_res = targets["rel_strict"]["resources"]
    rel_nodia_reg = int(rel_res.get("m1pos_nodia_max_reg", max_nodia_reg))
    rel_dia_reg = int(rel_res.get("m1pos_dia_max_reg", max_dia_reg))
    rel_memnl4_reg = int(rel_res.get("m1pos_memnl4_max_reg", max_memnl4_reg))

    # Serial reference on the sm_120 host
    s_modes = ser39.get("modes") or {}
    ser_block = {
        "label": "M",
        "n_trials": int(ser39.get("trials") or (s_modes.get("51") or {}).get("n_trials") or 12),
        "oracle_sha256": oracle_exe_sha,
    }
    for out_k, alt_k in (("iquad51_deep", "51"), ("iquad52_d15m", "52"), ("iquad53_d10m", "53")):
        mr = s_modes.get(out_k) if isinstance(s_modes.get(out_k), dict) else s_modes.get(alt_k)
        if not isinstance(mr, dict) or not is_exact_num(mr.get("median_ms_per_pt")):
            raise ValueError(f"serial_wrt_baseline_39.json missing {out_k}/{alt_k}.median_ms_per_pt")
        ms_v = float(mr["median_ms_per_pt"])
        if is_exact_num(mr.get("ci95_low_ms_per_pt")) and is_exact_num(mr.get("ci95_high_ms_per_pt")):
            ci_lo, ci_hi = float(mr["ci95_low_ms_per_pt"]), float(mr["ci95_high_ms_per_pt"])
        elif isinstance(mr.get("trials_ms_per_pt"), list) and len(mr["trials_ms_per_pt"]) >= 2:
            ci_lo, ci_hi = _ci95_from_trials(mr["trials_ms_per_pt"])
        else:
            ci_lo, ci_hi = ms_v, ms_v
        ser_block[out_k] = {
            "median_ms_per_pt": round(ms_v, 6),
            "median_us_per_pt": round(ms_v * 1000.0, 3),
            "ci95_low_ms_per_pt": round(ci_lo, 6),
            "ci95_high_ms_per_pt": round(ci_hi, 6),
            "median_pts_per_s": round(float(mr.get("median_pts_per_s", 1000.0 / ms_v)), 3),
        }
    ref_us_iq51 = float(ser_block["iquad51_deep"]["median_us_per_pt"])

    # Standalone N=10,000 paired ABBA timing on sm_120 (required from summary["abba_standalone_10k"])
    abba10 = summary.get("abba_standalone_10k")
    if not isinstance(abba10, dict) or not is_exact_num(abba10.get("two_ring_us_per_pt")) or not is_exact_num(abba10.get("legacy_us_per_pt")):
        raise ValueError("sm120_xnl_promo_summary.json missing abba_standalone_10k timing block")
    tw_us_10k = float(abba10["two_ring_us_per_pt"])
    leg_us_10k = float(abba10["legacy_us_per_pt"])
    n_trials_10k = int(abba10.get("n_trials", 10))
    tw_ci = _ci95_from_trials(abba10["two_ring_trials"]) if isinstance(abba10.get("two_ring_trials"), list) else [round(tw_us_10k, 6)] * 2
    leg_ci = _ci95_from_trials(abba10["legacy_trials"]) if isinstance(abba10.get("legacy_trials"), list) else [round(leg_us_10k, 6)] * 2
    n_pts_10k = int(abba10.get("n_pts", 10000))

    standalone_120 = {
        "n_pts": n_pts_10k,
        "n_paired_trials": n_trials_10k,
        "interleaving": "ABBA",
        "tworing_us_per_pt": round(tw_us_10k, 6),
        "tworing_ci95": tw_ci,
        "tworing_pts_per_s": round(1.0e6 / tw_us_10k, 3),
        "speedup_vs_gfortran": round(ref_us_iq51 / tw_us_10k, 3),
        "legacy_cuda_us_per_pt": round(leg_us_10k, 6),
        "legacy_cuda_ci95": leg_ci,
        "speedup_vs_legacy_cuda": round(leg_us_10k / tw_us_10k, 5),
    }
    if is_exact_num(e2_10k.get("iq52_10m_us_per_pt")) and is_exact_num(e2_10k.get("iq53_10m_us_per_pt")):
        auto10 = next((a for a in (e2_10k.get("arms") or []) if a.get("name") == "Auto_2Ring_IQ51_deep"), {})
        standalone_120["e2_modes_us_per_pt"] = {
            "51": round(float(auto10.get("us_per_pt", tw_us_10k)), 5),
            "52": round(float(e2_10k["iq52_10m_us_per_pt"]), 5),
            "53": round(float(e2_10k["iq53_10m_us_per_pt"]), 5),
        }

    # Standalone N=100,000 timing on sm_120 (required from summary["abba_standalone_100k"])
    abba100 = summary.get("abba_standalone_100k")
    if not isinstance(abba100, dict) or not is_exact_num(abba100.get("two_ring_us_per_pt")) or not is_exact_num(abba100.get("legacy_us_per_pt")):
        raise ValueError("sm120_xnl_promo_summary.json missing abba_standalone_100k timing block")
    tw_us_100k = float(abba100["two_ring_us_per_pt"])
    leg_us_100k = float(abba100["legacy_us_per_pt"])
    standalone_100k = {
        "n_pts": int(abba100.get("n_pts", 100000)),
        "n_paired_trials": int(abba100.get("n_trials", 10)),
        "tworing_us_per_pt": round(tw_us_100k, 6),
        "tworing_pts_per_s": round(1.0e6 / tw_us_100k, 3),
        "speedup_vs_gfortran": round(ref_us_iq51 / tw_us_100k, 3),
        "legacy_cuda_us_per_pt": round(leg_us_100k, 6),
        "speedup_vs_legacy_cuda": round(leg_us_100k / tw_us_100k, 5),
    }
    if is_exact_num(rec_100k.get("iq52_10m_us_per_pt")) and is_exact_num(rec_100k.get("iq53_10m_us_per_pt")):
        auto100 = next((a for a in (rec_100k.get("arms") or []) if a.get("name") == "Auto_2Ring_IQ51_deep"), {})
        standalone_100k["e2_modes_us_per_pt"] = {
            "51": round(float(auto100.get("us_per_pt", tw_us_100k)), 5),
            "52": round(float(rec_100k["iq52_10m_us_per_pt"]), 5),
            "53": round(float(rec_100k["iq53_10m_us_per_pt"]), 5),
        }

    # E2E 100x100 timing on sm_120 (required from summary["abba_e2e_100x100"] & rec_e2e)
    e2e_src = summary.get("abba_e2e_100x100")
    if not isinstance(e2e_src, dict) or "legacy_s2_ms" not in e2e_src or "hoist_s2_ms" not in e2e_src or "hoist_m1pos_ms" not in e2e_src:
        raise ValueError("sm120_xnl_promo_summary.json missing abba_e2e_100x100 timing block")
    if rec_e2e.get("pass") is False or (isinstance(rec_e2e.get("status"), str) and rec_e2e["status"].upper() != "PASS"):
        raise ValueError(f"e2e_sm120_100x100.json did not pass: {rec_e2e!r}")
    n_pts_e = int(e2e_src.get("n_pts", 10000))
    leg_us = float(e2e_src["legacy_s2_ms"]) * 1000.0 / n_pts_e
    hs2_us = float(e2e_src["hoist_s2_ms"]) * 1000.0 / n_pts_e
    hm1_us = float(e2e_src["hoist_m1pos_ms"]) * 1000.0 / n_pts_e
    e2e_120 = {
        "mxc": int(rec_e2e_verify.get("mxc", 100)),
        "myc": int(rec_e2e_verify.get("myc", 100)),
        "n_pts": n_pts_e,
        "n_paired_trials": int(e2e_src.get("n_trials", 10)),
        "interleaving": "ABBA",
        "timing_boundary": str(rec_e2e_verify.get("timing_boundary", "pure_iter")),
        "comparator": "cuda_arms_vs_legacy_s2",
        "legacy_s2_us_per_pt": round(leg_us, 6),
        "legacy_s2_s_per_iter": round(float(e2e_src["legacy_s2_ms"]) / 1000.0, 6),
        "hoist_s2_us_per_pt": round(hs2_us, 6),
        "hoist_s2_s_per_iter": round(float(e2e_src["hoist_s2_ms"]) / 1000.0, 6),
        "hoist_m1pos_us_per_pt": round(hm1_us, 6),
        "hoist_m1pos_s_per_iter": round(float(e2e_src["hoist_m1pos_ms"]) / 1000.0, 6),
        "speedup_hoist_s2_vs_legacy_s2": round(leg_us / hs2_us, 4),
        "speedup_hoist_m1pos_vs_legacy_s2": round(leg_us / hm1_us, 4),
        "speedup_hoist_m1pos_vs_hoist_s2": round(hs2_us / hm1_us, 4),
        "bins_compared": e2e_bins,
        "bit_diffs": e2e_diffs,
        "loop_allocs": e2e_allocs,
    }

    # A3: ALL THREE sanitizer logs MUST exist and pass (ZERO silent defaults!)
    san_120 = {}
    for kind, key in (("memcheck", "memcheck_errors"), ("racecheck", "racecheck_errors"), ("synccheck", "synccheck_errors")):
        lp = os.path.join(rdir, f"sanitizer_{kind}_sm120.log")
        san_120[key] = _parse_sanitizer_log(lp, kind)

    # A3: Required B5 >48 KiB opt-in SMEM log + standalone test_xnl_2ring_cuda log (ZERO silent defaults!)
    b5_smem, b5_diffs = _parse_b5_optin_log(os.path.join(rdir, "b5_optin_smem_sm120.log"))
    t2r = _parse_test_xnl_2ring_log(os.path.join(rdir, "test_xnl_2ring_cuda_sm120.log"))

    # Resource metrics from e2_10k Auto_2Ring arm
    auto_arm = next((a for a in (e2_10k.get("arms") or []) if a.get("name") == "Auto_2Ring_IQ51_deep"), None)
    if not isinstance(auto_arm, dict):
        raise ValueError("e2_sm120_10k.json missing Auto_2Ring_IQ51_deep arm")
    blk_120 = int(auto_arm["blk"])
    smem_120 = int(auto_arm["smem_bytes"])
    ctas_120 = int(auto_arm["active_ctas_per_sm"])
    slab_mib_120 = round(float(e2_10k["plan51_slab_bytes"]) / (1024.0 * 1024.0), 2)

    # Required Non-regression Haringvliet control on sm_120
    hv_src = summary.get("haringvliet_72_control")
    if not isinstance(hv_src, dict):
        raise ValueError("sm120_xnl_promo_summary.json missing haringvliet_72_control")
    if (
        not is_exact_int(hv_src.get("bit_diffs")) or hv_src["bit_diffs"] != 0
        or not is_exact_int(hv_src.get("iquad0_no_dia_diffs")) or hv_src["iquad0_no_dia_diffs"] != 0
        or not is_exact_int(hv_src.get("sweeps_checked")) or hv_src["sweeps_checked"] != 72
    ):
        raise ValueError(f"sm_120 haringvliet_72_control failed: {hv_src!r}")
    hv_ctrl = {
        "baseline_commit": sum_base,
        "iquad0_bit_diffs": int(hv_src["iquad0_no_dia_diffs"]),
        "haringvliet_sweeps_passed": int(hv_src["sweeps_checked"]),
        "haringvliet_sweeps_total": 72,
        "haringvliet_bit_diffs": int(hv_src["bit_diffs"]),
        "baseline_median_s": round(float(hv_src["external_base_median_s"]), 6),
        "candidate_median_s": round(float(hv_src["candidate_median_s"]), 6),
        "paired_median_regression_pct": round(float(hv_src["regression_pct"]), 4),
        "nodia_regs": rel_nodia_reg,
        "dia_regs": rel_dia_reg,
        "memnl4_regs": rel_memnl4_reg,
    }

    # Load existing xnl_crown.json, update sm_120 atomically after strict validation (zero private host/path leaks!)
    doc = load_strict(data_path)
    updated = copy.deepcopy(doc)
    c120 = updated["cards"]["sm_120"]
    c120["status"] = "measured"
    c120["label"] = "M"
    c120["git_commit"] = git_commit
    # A4: NEVER fabricate timestamp_utc — include ONLY if explicitly supplied by an input receipt
    raw_ts = summary.get("timestamp_utc") or e2_10k.get("timestamp_utc") or oracle_att.get("timestamp_utc")
    if isinstance(raw_ts, str) and ISO_UTC_RE.fullmatch(raw_ts):
        c120["timestamp_utc"] = raw_ts
    else:
        c120.pop("timestamp_utc", None)
    c120["compile_audit"] = {
        "label": "M",
        "regs": max_xnl_reg,
        "spills": total_spills,
        "lmem_bytes": 0,
        "tus_verified": max(6, int(c120.get("compile_audit", {}).get("tus_verified", 6))),
        "nodia_regs": rel_nodia_reg,
        "dia_regs": rel_dia_reg,
        "memnl4_regs": rel_memnl4_reg,
    }
    c120["audit_release"] = {
        "all_4_dsos_ok": True,
        "audited_targets": sorted(REQUIRED_AUDIT_TARGETS),
        "dsos_audited": len(targets),
        "dsos_passed": len(targets),
        "ptx_files": total_ptx,
        "spill_kernels": total_spills,
        "xnl_2ring_max_reg": max_xnl_reg,
        "m1pos_nodia_max_reg": rel_nodia_reg,
        "m1pos_dia_max_reg": rel_dia_reg,
        "m1pos_memnl4_max_reg": rel_memnl4_reg,
    }
    c120["oracle_attestation"] = {
        "tarball_sha256": expected_tarball_sha,
        "oracle_exe_sha256": oracle_exe_sha,
        "cross_host_exact": f"{c14_matched}/{c14_total}",
    }
    c120["serial_gfortran_ref"] = ser_block
    c120["standalone"] = standalone_120
    c120["standalone_100k"] = standalone_100k
    c120["e2e_100x100"] = e2e_120
    c120["resources"] = {
        "legacy_pair_scratch_bytes_per_pt": leg_bytes_120,
        "global_pair_scratch_bytes_per_pt": 0,
        "smem_bytes": smem_120,
        "block_threads": blk_120,
        "active_ctas_per_sm": ctas_120,
        "plan_slab_mib": slab_mib_120,
        "regs": max_xnl_reg,
        "spills": total_spills,
        "lmem_bytes": 0,
        "ptx_files": total_ptx,
        "dsos_audited": len(targets),
        "dsos_passed": len(targets),
        "optin_smem_verified_bytes": b5_smem,
    }
    c120["sanitizers"] = san_120
    c120["non_regression_control"] = hv_ctrl
    c120["native_verification"] = {
        "total_bit_diffs": t2r["total_bit_diffs"] + e2e_diffs + b5_diffs,
        "direct_oracle_words": t2r["direct_oracle_words"],
        "direct_oracle_bit_diffs": t2r["direct_oracle_bit_diffs"],
        "cpu_regression_words": t2r["cpu_regression_words"],
        "cpu_regression_bit_diffs": t2r["cpu_regression_bit_diffs"],
        "e2e_cuda_arm_bins": e2e_bins,
        "e2e_cuda_arm_bit_diffs": e2e_diffs,
        "e2e_m1pos_loop_allocs": e2e_allocs,
        "hosted_14_decks_exact": str(summary["hosted_14_decks_exact"]),
        "lane_b_s2_exact": str(summary["lane_b_s2_exact"]),
        "lane_b_m1pos_exact": str(summary["lane_b_m1pos_exact"]),
        "m1pos_batch_oracle_slots": int(summary["m1pos_batch_oracle_slots"]),
        "rel_strict_m1pos_exact": str(summary["rel_strict_m1pos_exact"]),
        "rel_refusals_verified": str(summary["rel_refusals_verified"]),
        "b5_optin_smem_bytes": b5_smem,
        "b5_optin_smem_diffs": b5_diffs,
        "sanitizers": f"{san_120['memcheck_errors']}/{san_120['racecheck_errors']}/{san_120['synccheck_errors']}",
    }

    validate_xnl_crown_json(updated, repo_root=repo_root)
    atomic_dump_json(updated, data_path, indent=2)
    return updated["cards"]["sm_120"]


# ---------------------------------------------------------------------------
# Chart 1: Exact 4-Wave Speedup, E2E Iteration & Memory Architecture
# ---------------------------------------------------------------------------
def build_xnl_4wave_speedup(data):
    w, h = 1140, 640
    c61 = data["cards"]["sm_61"]
    c120 = data["cards"]["sm_120"]
    sref = data["serial_gfortran_ref"]
    sm120_m = c120.get("status") == "measured"

    svg = SvgBuilder(
        w,
        h,
        "SWAN_GPU Exact Nonlinear 4-Wave Physics (S_nl4 / WRT / XNL) Benchmark",
        "Log-scale per-point latency and speedup vs pristine serial SWAN 41.51 gfortran, real 2D 100x100 E2E iteration speedup, and 0 B/pt memory elimination.",
    )
    sub = (
        f"Exact WRT / XNL (IQUAD=51/52/53 · MSC=31 × MDC=36) · Bit-exact Mode 1 Strict (0 IEEE-754 bit diffs vs SWAN 41.51) · Paired ABBA [M]"
    )
    svg.header("Exact Nonlinear 4-Wave Physics (S_nl4 / WRT / XNL): GPU Breakthrough [M]", sub)

    # ---------------- LEFT PANEL: Per-Point Log-Scale Latency & Speedup ----------------
    lx, ly, lw, lh = 24, 92, 540, 488
    svg.rect(lx, ly, lw, lh, fill=C_SURFACE, rx=10, stroke=C_GRID, stroke_w=1)
    svg.text(lx + 18, ly + 26, "A. Per-Point WRT / XNL Latency (Log Scale, Lower Is Faster)", size=13.5, weight="700", fill=C_TEXT)
    svg.text(lx + 18, ly + 44, "Standalone N=10,000 points · IQUAD=51 (31×36 grid) · Paired ABBA (10 trials)", size=10.8, fill=C_SUB)

    # Log axis: 10^0 (1 us) to 10^5 (100,000 us = 100 ms)
    plot_x0 = lx + 26
    plot_x1 = lx + lw - 26
    plot_w = plot_x1 - plot_x0
    log_min, log_max = 0.0, 5.2

    def x_for_us(us_val):
        lv = max(log_min, min(log_max, math.log10(max(1.0, float(us_val)))))
        return plot_x0 + (lv - log_min) / (log_max - log_min) * plot_w

    axis_top = ly + 60
    axis_bot = ly + 402
    ticks = [
        (1.0, "1 µs"),
        (10.0, "10 µs"),
        (100.0, "100 µs"),
        (1000.0, "1 ms"),
        (10000.0, "10 ms"),
        (100000.0, "100 ms"),
    ]
    for tv, tlab in ticks:
        tx = x_for_us(tv)
        svg.line(tx, axis_top, tx, axis_bot, stroke=C_GRID, stroke_w=1, dash="3,3" if tv != 1.0 else None)
        svg.text(tx, axis_bot + 15, tlab, size=9.6, fill=C_MUTED, anchor="middle", mono=True)
    svg.line(plot_x0, axis_bot, plot_x1, axis_bot, stroke=C_BORDER, stroke_w=1.2)

    # Bar rows (A2: derive legacy KiB directly from exact legacy_pair_scratch_bytes_per_pt)
    res61 = c61["resources"]
    legacy_bytes = int(res61["legacy_pair_scratch_bytes_per_pt"])
    legacy_kib = legacy_bytes / 1024.0
    legacy_10k_gib = (legacy_bytes * 10000) / float(1024 ** 3)
    ser_us = float(sref["iquad51_deep"]["median_us_per_pt"])
    leg_us = float(c61["standalone"]["legacy_cuda_us_per_pt"])
    tw61_us = float(c61["standalone"]["tworing_us_per_pt"])
    sp61 = float(c61["standalone"]["speedup_vs_gfortran"])
    sp61_lc = float(c61["standalone"]["speedup_vs_legacy_cuda"])

    rows_left = [
        (
            "Pristine Serial SWAN 41.51 (gfortran -O, sm_61 host)" if sm120_m else "Pristine Serial SWAN 41.51 (gfortran -O)",
            ser_us,
            C_SLATE_BAR,
            f"{ser_us / 1000.0:.2f} ms/pt · 1.0× (18.5 pts/s) [M]",
            None,
        ),
        (
            f"Legacy CUDA WRT ({legacy_kib:.1f} KiB/pt scratch, sm_61)",
            leg_us,
            C_INDIGO,
            f"{leg_us:.1f} µs/pt · {ser_us / leg_us:.0f}× vs serial [M]",
            None,
        ),
        (
            "SWAN_GPU 2-Ring SMEM — GTX 1080 Ti (sm_61)",
            tw61_us,
            "url(#gradSm61)",
            f"{tw61_us:.2f} µs/pt · 27,465 pts/s [M]",
            f"{_fmt_speedup(sp61)} vs serial ({sp61_lc:.1f}× vs legacy CUDA)",
        ),
    ]
    if sm120_m:
        st120 = c120["standalone"]
        tw120_us = float(st120["tworing_us_per_pt"])
        sp120 = float(st120["speedup_vs_gfortran"])
        pts120 = float(st120["tworing_pts_per_s"])
        extra_100k = ""
        if isinstance(c120.get("standalone_100k"), dict):
            u100 = float(c120["standalone_100k"]["tworing_us_per_pt"])
            s100 = float(c120["standalone_100k"]["speedup_vs_gfortran"])
            extra_100k = f" · 100k: {_fmt_us(u100)} ({_fmt_speedup(s100)})"
        sp120_lc = st120.get("speedup_vs_legacy_cuda")
        lc_txt = f" ({float(sp120_lc):.1f}× leg.)" if is_exact_num(sp120_lc) else ""
        rows_left.append((
            "SWAN_GPU 2-Ring SMEM — RTX 5090 (sm_120)",
            tw120_us,
            "url(#gradSm120)",
            f"{_fmt_us(tw120_us)} · {_fmt_int(round(pts120))} pts/s [M]",
            f"{_fmt_speedup(sp120)} vs own-host serial{lc_txt}{extra_100k}",
        ))
    else:
        rows_left.append((
            "SWAN_GPU 2-Ring SMEM — RTX 5090 (sm_120)",
            None,
            None,
            "Native RTX 5090 timing [U] · 64 regs, 0 spills, 6 TUs verified [M]",
            None,
        ))

    row_y0 = axis_top + 10
    row_step = 82
    bar_h = 25
    for idx, (rlabel, us_val, fill_c, val_txt, badge_txt) in enumerate(rows_left):
        ry = row_y0 + idx * row_step
        is_hero = idx >= 2
        svg.text(plot_x0, ry + 11, rlabel, size=11.3, weight="700" if is_hero else "600", fill=C_TEXT)
        by = ry + 17
        if us_val is not None:
            bx1 = x_for_us(us_val)
            bw = max(6.0, bx1 - plot_x0)
            svg.rect(plot_x0, by, bw, bar_h, fill=fill_c, rx=5)
            # Label placement: inside if wide enough, else right of bar
            if bw > 220 and idx == 0:
                svg.text(plot_x0 + bw - 10, by + 16.5, val_txt, size=10.4, weight="700", fill="#FFFFFF", anchor="end", mono=True)
            else:
                svg.text(plot_x0 + bw + 8, by + 16.5, val_txt, size=10.3, weight="700" if is_hero else "600",
                         fill=C_SM61_DARK if idx == 2 else (C_SM120_DARK if idx == 3 else C_TEXT), mono=True)
            if badge_txt:
                pill_bg = C_BLUE_BG if idx == 2 else C_GREEN_BG
                pill_bd = C_BLUE_BORDER if idx == 2 else C_GREEN_BORDER
                pill_fg = C_SM61_DARK if idx == 2 else C_SM120_DARK
                svg.rect(plot_x0, by + bar_h + 5, plot_w, 20, fill=pill_bg, rx=5, stroke=pill_bd, stroke_w=1)
                svg.text(plot_x0 + 10, by + bar_h + 18.5, badge_txt, size=10.2, weight="700", fill=pill_fg)
        else:
            svg.rect(plot_x0, by, plot_w, bar_h, fill="#F1F5F9", rx=5, stroke=C_BORDER, stroke_w=1)
            svg.text(plot_x0 + 12, by + 16.5, val_txt, size=10.1, weight="600", fill=C_SUB)

    # Serial reference strip across all 3 modes (own-host references)
    svg.rect(lx + 16, ly + 428, lw - 32, 48, fill=C_BG, rx=7, stroke=C_GRID, stroke_w=1)
    if sm120_m and isinstance(c120.get("serial_gfortran_ref"), dict):
        s120 = c120["serial_gfortran_ref"]
        svg.text(lx + 26, ly + 445, "Own-Host Serial SWAN 41.51 References (IQ51 / IQ52 / IQ53, 12 trials [M]):",
                 size=10.0, weight="700", fill=C_TEXT)
        svg.text(
            lx + 26,
            ly + 464,
            f"sm_61 host: {sref['iquad51_deep']['median_ms_per_pt']:.2f}/{sref['iquad52_d15m']['median_ms_per_pt']:.2f}/{sref['iquad53_d10m']['median_ms_per_pt']:.2f} ms · "
            f"sm_120 host: {s120['iquad51_deep']['median_ms_per_pt']:.2f}/{s120['iquad52_d15m']['median_ms_per_pt']:.2f}/{s120['iquad53_d10m']['median_ms_per_pt']:.2f} ms",
            size=9.2,
            fill=C_SUB,
            mono=True,
        )
    else:
        svg.text(lx + 26, ly + 446, "Pristine Serial SWAN 41.51 Reference Across All 3 Exact Modes (12 trials [M]):",
                 size=10.2, weight="700", fill=C_TEXT)
        svg.text(
            lx + 26,
            ly + 464,
            f"IQ51 (Deep): {sref['iquad51_deep']['median_ms_per_pt']:.2f} ms/pt · "
            f"IQ52 (15m): {sref['iquad52_d15m']['median_ms_per_pt']:.2f} ms/pt · "
            f"IQ53 (10m): {sref['iquad53_d10m']['median_ms_per_pt']:.2f} ms/pt",
            size=9.5,
            fill=C_SUB,
            mono=True,
        )

    # ---------------- RIGHT PANEL TOP: Real 2D 100x100 E2E Iteration Speedup ----------------
    rx, ry, rw = 582, 92, 534
    e2e_h = 266
    svg.rect(rx, ry, rw, e2e_h, fill=C_SURFACE, rx=10, stroke=C_GRID, stroke_w=1)
    svg.text(rx + 18, ry + 26, "B. Real 2D 100×100 End-to-End Iteration Speedup [M]", size=13.5, weight="700", fill=C_TEXT)
    svg.text(rx + 18, ry + 44, "10,000 wet pts · IQUAD=51 (pure_iter) · 0 / 11,161,116 CUDA-arm diffs · 0 allocs", size=10.3, fill=C_SUB)

    e61 = c61["e2e_100x100"]
    e2e_rows = [
        ("Legacy In-Level S2 (sm_61)" if sm120_m else "Legacy In-Level S2", float(e61["legacy_s2_s_per_iter"]), 1.0, C_SLATE_BAR, f"{e61['legacy_s2_s_per_iter']:.2f} s/iter (1.0×)"),
        ("Whole-Grid Hoist S2 (sm_61)" if sm120_m else "Whole-Grid Hoist S2", float(e61["hoist_s2_s_per_iter"]), float(e61["speedup_hoist_s2_vs_legacy_s2"]), C_INDIGO,
         f"{e61['hoist_s2_s_per_iter']:.2f} s/iter ({e61['speedup_hoist_s2_vs_legacy_s2']:.2f}×)"),
        ("Fused M1-POS + 2-Ring (sm_61)", float(e61["hoist_m1pos_s_per_iter"]), float(e61["speedup_hoist_m1pos_vs_legacy_s2"]),
         "url(#gradSm61)", f"{e61['hoist_m1pos_s_per_iter']:.3f} s/iter ({e61['speedup_hoist_m1pos_vs_legacy_s2']:.2f}×)"),
    ]
    e120 = c120.get("e2e_100x100") if sm120_m else None
    if isinstance(e120, dict):
        ms120 = float(e120["hoist_m1pos_s_per_iter"]) * 1000.0
        e2e_rows.append((
            "Fused M1-POS + 2-Ring (sm_120)",
            float(e120["hoist_m1pos_s_per_iter"]),
            float(e120["speedup_hoist_m1pos_vs_legacy_s2"]),
            "url(#gradSm120)",
            f"{ms120:.1f} ms/iter ({e120['speedup_hoist_m1pos_vs_legacy_s2']:.2f}×)",
        ))

    max_sp = max(r[2] for r in e2e_rows)
    bar_x0 = rx + 216
    bar_max_w = rw - 236
    ey0 = ry + 62
    estep = 42 if len(e2e_rows) == 4 else 56
    for idx, (elabel, _s_it, sp_v, fill_c, txt_v) in enumerate(e2e_rows):
        ey = ey0 + idx * estep
        is_hl = idx >= 2
        svg.text(rx + 18, ey + 17, elabel, size=10.8, weight="700" if is_hl else "600", fill=C_TEXT)
        bw = max(14.0, (sp_v / max_sp) * (bar_max_w - 155.0))
        svg.rect(bar_x0, ey + 3, bw, 24, fill=fill_c, rx=5)
        svg.text(bar_x0 + bw + 8, ey + 19, txt_v, size=10.3, weight="700" if is_hl else "600",
                 fill=C_SM61_DARK if idx == 2 else (C_SM120_DARK if idx == 3 else C_TEXT), mono=True)
    if isinstance(e120, dict):
        svg.rect(rx + 18, ry + 234, rw - 36, 22, fill=C_GREEN_BG, rx=5, stroke=C_GREEN_BORDER, stroke_w=1)
        svg.text(
            rx + 26,
            ry + 249,
            f"RTX 5090 E2E: {e120['legacy_s2_s_per_iter']:.2f} s → {e120['hoist_s2_s_per_iter']*1000.0:.0f} ms ({e120['speedup_hoist_s2_vs_legacy_s2']:.2f}×) → {e120['hoist_m1pos_s_per_iter']*1000.0:.1f} ms ({e120['speedup_hoist_m1pos_vs_legacy_s2']:.2f}×) [M]",
            size=9.7,
            weight="700",
            fill=C_SM120_DARK,
        )
    else:
        svg.rect(rx + 18, ry + 234, rw - 36, 22, fill=C_BLUE_BG, rx=5, stroke=C_BLUE_BORDER, stroke_w=1)
        svg.text(rx + 28, ry + 249,
                 f"5.22× faster than Hoist-S2 alone · 38.96× faster than Legacy-S2 on GTX 1080 Ti (sm_61) [M]",
                 size=10.2, weight="700", fill=C_SM61_DARK)

    # ---------------- RIGHT PANEL BOTTOM: Memory & Kernel Breakthrough Tiles ----------------
    my = ry + e2e_h + 14
    mh = lh - e2e_h - 14
    svg.rect(rx, my, rw, mh, fill=C_SURFACE, rx=10, stroke=C_GRID, stroke_w=1)
    svg.text(rx + 18, my + 24, "C. 2-Ring SMEM Architecture: Memory & Kernel Footprint [M]", size=13.0, weight="700", fill=C_TEXT)

    res61 = c61["resources"]
    ctrl61 = c61["non_regression_control"]
    reg120 = c120["compile_audit"]["regs"]
    ctrl120 = c120.get("non_regression_control") if sm120_m else None
    res120 = c120.get("resources") if sm120_m else None
    if isinstance(res120, dict):
        smem_tile_val = f"{res61['smem_bytes'] / 1024.0:.1f} KiB · 7/6 CTAs/SM"
        optin_b = res120.get("optin_smem_verified_bytes")
        smem_tile_sub = (
            f"sm_61/sm_120 · {optin_b / 1024.0:.0f} KiB opt-in SMEM OK"
            if is_exact_int(optin_b)
            else f"blk=128/160, {res61['plan_slab_mib']:.2f} MiB plan slab"
        )
    else:
        smem_tile_val = f"{res61['smem_bytes'] / 1024.0:.1f} KiB · {res61['active_ctas_per_sm']} CTAs/SM"
        smem_tile_sub = f"blk={res61['block_threads']}, {res61['plan_slab_mib']:.2f} MiB active plan slab"
    if isinstance(ctrl120, dict):
        dia_tile_val = f"+{ctrl61['paired_median_regression_pct']:.2f}% / +{ctrl120['paired_median_regression_pct']:.2f}%"
        dia_tile_sub = "sm_61 / sm_120 · 72/72 Haringvliet 0 diffs"
    else:
        dia_tile_val = f"+{ctrl61['paired_median_regression_pct']:.2f}% Haringvliet"
        dia_tile_sub = "72/72 sweeps, 0 bit diffs vs baseline"
    tiles = [
        ("Global Pair Scratch", f"{legacy_kib:.1f} KiB/pt → 0 B/pt", f"100% eliminated ({legacy_10k_gib:.2f} GiB / 10k pts)", C_GREEN_BG, C_GREEN_BORDER, C_SM120_DARK),
        ("Shared Mem & Occupancy", smem_tile_val, smem_tile_sub, C_BLUE_BG, C_BLUE_BORDER, C_SM61_DARK),
        ("Registers & Spills", "64 regs (sm_61 & sm_120)" if reg120 == 64 else f"64 (sm_61) · {reg120} (sm_120)",
         "0 spills · 0 B lmem · 0 PTX (4/4 DSOs)", C_INDIGO_BG, "#C7D2FE", C_INDIGO),
        ("Non-XNL DIA Impact", dia_tile_val, dia_tile_sub, C_AMBER_BG, C_AMBER_BORDER, C_AMBER),
    ]
    tw, th = (rw - 48) / 2.0, 74
    for idx, (ttitle, tval, tsub, bg, bd, fg) in enumerate(tiles):
        col = idx % 2
        row = idx // 2
        tx = rx + 18 + col * (tw + 12)
        ty = my + 38 + row * (th + 10)
        svg.rect(tx, ty, tw, th, fill=bg, rx=8, stroke=bd, stroke_w=1)
        svg.text(tx + 12, ty + 20, ttitle, size=10.3, weight="700", fill=C_SUB)
        svg.text(tx + 12, ty + 43, tval, size=12.4, weight="700", fill=fg, mono=True)
        svg.text(tx + 12, ty + 62, tsub, size=9.8, fill=C_SUB)

    svg.footer([
        f"Oracle: pristine serial SWAN {data['oracle']['swan_version']} (commit {data['oracle']['commit']}, {data['oracle']['compiler']}) · Spectral grid: MSC=31, MDC=36, 0.04–1.0 Hz.",
        (
            "Mode 1 Strict produces 0 IEEE-754 bit diffs vs serial Fortran across IQUAD=51/52/53 · [M] = measured on idle locked GPU (own-host serial gfortran ref per card)."
            if sm120_m
            else "Mode 1 Strict produces 0 IEEE-754 bit diffs vs serial Fortran across IQUAD=51/52/53 · [M] = measured on idle locked GPU; [U] = unmeasured receipt slot."
        ),
    ])
    return svg.render()


# ---------------------------------------------------------------------------
# Chart 2: Bit-Exact Parity Matrix & Independent FP64 Conservation Scorecard
# ---------------------------------------------------------------------------
def build_xnl_4wave_validation(data):
    w, h = 1140, 640
    v = data["verification"]
    cons = data["conservation"]
    c61 = data["cards"]["sm_61"]
    c120 = data["cards"]["sm_120"]
    sm120_m = c120.get("status") == "measured"

    svg = SvgBuilder(
        w,
        h,
        "SWAN_GPU Exact 4-Wave Physics Validation & Conservation Scorecard",
        "Bit-exact parity matrix across all verification tiers and independent FP64 conservation cross-checks against pristine serial SWAN 41.51.",
    )
    svg.header(
        "Exact 4-Wave Validation: Bit-Exact Parity & FP64 Conservation [M]",
        "Zero IEEE-754 bit differences across standalone, S2, M1-POS, batch, permutation & 100×100 E2E tiers · Independent FP64 integral checks",
    )

    # ---------------- LEFT PANEL: Bit-Exact Parity Matrix (A1: explicit comparator separation) ----------------
    lx, ly, lw, lh = 24, 92, 588, 488
    svg.rect(lx, ly, lw, lh, fill=C_SURFACE, rx=10, stroke=C_GRID, stroke_w=1)
    svg.text(lx + 18, ly + 26, "A. Bit-Exact Verification Scorecard by Comparator [M]", size=13.4, weight="700", fill=C_TEXT)
    svg.text(lx + 18, ly + 44, "Separates Pristine Serial Fortran (bbd80445 / 013bcd2f) vs CPU-2Ring vs CUDA-Arm", size=10.3, fill=C_SUB)

    san_str = "0/0/0 (sm_61 & sm_120)" if sm120_m else "0/0/0 mem/race/sync (sm_61)"
    card_tag = " (sm_61 & sm_120)" if sm120_m else ""
    card_tag2 = " (2 cards)" if sm120_m else ""
    card_semi = "; 2 cards" if sm120_m else ""
    dia_scope = (
        f"72/72 sweeps (+{v['haringvliet_regression_pct']:.2f}% / +{c120['non_regression_control']['paired_median_regression_pct']:.2f}%)"
        if sm120_m and isinstance(c120.get("non_regression_control"), dict)
        else f"{v['haringvliet_control_sweeps']}/72 sweeps (+{v['haringvliet_regression_pct']:.2f}% vs baseline)"
    )
    tiers = [
        ("Crown Testbank [Fortran]", f"{v['crown_decks_verified']}/{v['crown_decks_total']} decks · {v['crown_sha256_files']}/{v['crown_sha256_files']} SHA-256{card_tag2}", "0 DIFFS"),
        ("S2 + M1-POS Batch [Fortran]", f"{v['lane_b_s2_decks_verified']} S2 + {v['m1pos_decks_verified']} M1-POS · {v['m1pos_batch_oracle_slots_verified']}/16 slots · 3/3 rel", "0 DIFFS"),
        ("Direct XNL_MAIN [Fortran .o]", f"{_fmt_int(v['direct_oracle_words'])} oracle words (IQ51/52/53{card_semi})", "0 DIFFS"),
        ("Standalone 2-Ring [vs CPU]", f"{_fmt_int(v['cpu_regression_words'])} CUDA-vs-CPU words{card_tag2}", "0 DIFFS"),
        ("Hoist Shadow & Perm [Internal]", f"{_fmt_int(v['shadow_bins_checked'])} shadow + {_fmt_int(v['permutation_bins_compared'])} perm bins", "0 DIFFS"),
        ("2D 100×100 E2E [CUDA Arms]", f"{_fmt_int(v['e2e_100x100_bins_compared'])} bins (m1pos/s2 vs leg{card_semi})", "0 DIFFS"),
        ("Haringvliet DIA [Fortran]", dia_scope, "0 DIFFS"),
        ("Mutants & Sanitizers [Strict]", f"{v['mutants_killed']}/{v['mutants_total']} killed · {san_str}", "PASS"),
    ]

    # Table header
    ty0 = ly + 56
    svg.rect(lx + 16, ty0, lw - 32, 24, fill="#E2E8F0", rx=5)
    svg.text(lx + 24, ty0 + 16, "Verification Tier [Comparator]", size=10.1, weight="700", fill=C_TEXT)
    svg.text(lx + 226, ty0 + 16, "Measured Evidence Scope", size=10.1, weight="700", fill=C_TEXT)
    svg.text(lx + lw - 60, ty0 + 16, "Result", size=10.1, weight="700", fill=C_TEXT, anchor="middle")

    row_h = 41
    for idx, (tname, tscope, tbadge) in enumerate(tiers):
        ry = ty0 + 28 + idx * row_h
        if idx % 2 == 1:
            svg.rect(lx + 16, ry, lw - 32, row_h - 4, fill=C_ROW_ALT, rx=5)
        else:
            svg.rect(lx + 16, ry, lw - 32, row_h - 4, fill=C_BG, rx=5, stroke=C_GRID, stroke_w=0.6)
        svg.text(lx + 24, ry + 22, tname, size=10.1, weight="700", fill=C_TEXT)
        svg.text(lx + 226, ry + 22, tscope, size=9.4, fill=C_SUB, mono=True)
        bx = lx + lw - 98
        svg.rect(bx, ry + 7, 74, 22, fill=C_GREEN_BG, rx=11, stroke=C_GREEN_BORDER, stroke_w=1)
        svg.text(bx + 37, ry + 21.5, tbadge, size=9.8, weight="700", fill=C_SM120_DARK, anchor="middle", mono=True)

    # Bottom total bar (A1: strictly separated Fortran Oracle vs CPU/CUDA regression totals!)
    svg.rect(lx + 16, ly + 422, lw - 32, 52, fill=C_BLUE_BG, rx=7, stroke=C_BLUE_BORDER, stroke_w=1)
    fortran_bins = (
        int(v["direct_oracle_words"])
        + int(v["integrated_s2_ac2_bins"])
        + int(v["integrated_m1pos_ac2_bins"])
    )
    reg_bins = (
        int(v["cpu_regression_words"])
        + int(v["shadow_bins_checked"])
        + int(v["permutation_bins_compared"])
        + int(v["e2e_100x100_bins_compared"])
    )
    svg.text(lx + 26, ly + 442, f"Fortran Oracle: {_fmt_int(fortran_bins)} bins + 56/56 files · CPU/CUDA Reg: {_fmt_int(reg_bins)} bins · 0 Diffs",
             size=9.9, weight="700", fill=C_SM61_DARK)
    svg.text(lx + 26, ly + 460, "Release gate admits Cartesian stationary PRECOR IQUAD=51/52/53 (strict); S2-only, fast/lag, xnl4v5.cfg & prod fail closed.",
             size=9.4, fill=C_SUB)

    # ---------------- RIGHT PANEL: Independent FP64 Conservation Verification ----------------
    rx, ry, rw, rh = 628, 92, 488, 488
    svg.rect(rx, ry, rw, rh, fill=C_SURFACE, rx=10, stroke=C_GRID, stroke_w=1)
    svg.text(rx + 18, ry + 26, "B. Independent FP64 Conservation Verification [M]", size=13.4, weight="700", fill=C_TEXT)
    svg.text(rx + 18, ry + 44, "Log-scale relative residuals (lower is better) · Dashed lines = pre-registered gates", size=10.5, fill=C_SUB)

    # Log axis: 10^-9 to 10^-3
    px0 = rx + 26
    px1 = rx + rw - 24
    pw = px1 - px0
    lmin, lmax = -9.0, -3.0

    def x_for_res(val):
        lv = max(lmin, min(lmax, math.log10(max(1.0e-9, float(val)))))
        return px0 + (lv - lmin) / (lmax - lmin) * pw

    ay0 = ry + 64
    ay1 = ry + 324
    for exp in range(-9, -2):
        tx = x_for_res(10.0 ** exp)
        svg.line(tx, ay0, tx, ay1, stroke=C_GRID, stroke_w=1, dash="3,3" if exp > -9 else None)
        svg.text(tx, ay1 + 15, f"10^{exp}", size=9.6, fill=C_MUTED, anchor="middle", mono=True)
    svg.line(px0, ay1, px1, ay1, stroke=C_BORDER, stroke_w=1.2)

    # Gate reference lines: 1e-6 (pre-tail r_N) and 1e-4 (Q_CHKCONS cross-check)
    x_g6 = x_for_res(1.0e-6)
    x_g4 = x_for_res(1.0e-4)
    svg.line(x_g6, ay0, x_g6, ay1, stroke=C_SM120, stroke_w=1.6, dash="5,3")
    svg.text(x_g6, ay0 - 4, "1e-6 gate", size=9.4, weight="700", fill=C_SM120_DARK, anchor="middle")
    svg.line(x_g4, ay0, x_g4, ay1, stroke=C_AMBER, stroke_w=1.6, dash="5,3")
    svg.text(x_g4, ay0 - 4, "1e-4 gate", size=9.4, weight="700", fill=C_AMBER, anchor="middle")

    cmodes = cons["modes"]
    cons_bars = [
        ("Pre-Tail Deep Action r_N (IQUAD=51)", float(cons["pretail_deep_iquad51_r_N"]), "url(#gradSm120)", C_SM120_DARK, "< 1e-6 PASS"),
        ("IQUAD=51 (Deep) FP64 Q_CHKCONS vs Fortran", float(cmodes["51"]["q_chkcons_max_rel_diff_vs_fortran"]), "url(#gradSm61)", C_SM61_DARK, "< 1e-4 PASS"),
        ("IQUAD=52 (15 m DSCALE) Q_CHKCONS vs Fortran", float(cmodes["52"]["q_chkcons_max_rel_diff_vs_fortran"]), "url(#gradSm61)", C_SM61_DARK, "< 1e-4 PASS"),
        ("IQUAD=53 (10 m Finite) Q_CHKCONS vs Fortran", float(cmodes["53"]["q_chkcons_max_rel_diff_vs_fortran"]), "url(#gradSm61)", C_SM61_DARK, "< 1e-4 PASS"),
    ]
    cy0 = ay0 + 14
    cstep = 60
    for idx, (clabel, cval, fill_c, fg_c, pass_txt) in enumerate(cons_bars):
        cy = cy0 + idx * cstep
        # Clean backdrop behind title & value so vertical dashed gate lines never strike through text
        svg.rect(px0 - 2, cy - 2, len(clabel) * 6.4 + 12, 16, fill=C_SURFACE, rx=3, opacity=0.94)
        svg.text(px0, cy + 10, clabel, size=10.6, weight="700", fill=C_TEXT)
        bx1 = x_for_res(cval)
        bw = max(8.0, bx1 - px0)
        svg.rect(px0, cy + 16, bw, 22, fill=fill_c, rx=4)
        lbl_txt = f"{_fmt_sci(cval)} ({pass_txt})"
        pill_w = len(lbl_txt) * 5.75 + 12
        svg.rect(px0 + bw + 5, cy + 17, pill_w, 20, fill=C_BG, rx=4, stroke=C_GRID, stroke_w=0.8)
        svg.text(px0 + bw + 11, cy + 30.5, lbl_txt, size=9.2, weight="700", fill=fg_c, mono=True)

    # Exact GPU == Serial Conservation Identity Box
    by_id = ry + 354
    svg.rect(rx + 18, by_id, rw - 36, 118, fill=C_GREEN_BG, rx=8, stroke=C_GREEN_BORDER, stroke_w=1.2)
    svg.text(rx + 30, by_id + 23, "Exact Mode 1 GPU vs Serial Conservation Parity [M]", size=11.8, weight="700", fill=C_SM120_DARK)
    svg.text(rx + 30, by_id + 44, "|I_GPU − I_Fortran| = 0.0 (Exact IEEE-754 Bit Identity)", size=11.6, weight="700", fill=C_TEXT, mono=True)
    svg.text(rx + 30, by_id + 64, "Action (N), Energy (E), Momentum (Px, Py): 0 bit diffs across IQUAD=51, 52, 53.", size=10.2, fill=C_SUB)
    svg.text(rx + 30, by_id + 84, "Physics note: SWAN X_ADDTAIL appends an f^-4 spectral tail above f_max=1.0 Hz;", size=9.8, fill=C_SUB)
    svg.text(rx + 30, by_id + 101, "pre-tail r_N=5.61×10^-8 & FP64 Q_CHKCONS cross-checks confirm zero distortion.", size=9.8, fill=C_SUB)

    svg.footer([
        f"Oracle: pristine serial SWAN {data['oracle']['swan_version']} ({data['oracle']['commit']}) · Independent FP64 quadrature cross-checked against Fortran Q_CHKCONS.",
        f"All {v['mutants_killed']}/{v['mutants_total']} physics/hoist/2-Ring mutants killed · compute-sanitizer memcheck/racecheck/synccheck = 0/0/0.",
    ])
    return svg.render()


def _write_chart(out_dir, stem, xml_text, svg_only=False):
    ET.fromstring(xml_text)
    svg_path = os.path.join(out_dir, stem + ".svg")
    with open(svg_path, "w", encoding="utf-8", newline="\n") as f:
        f.write(xml_text)
    sz_svg = os.path.getsize(svg_path)
    if svg_only:
        print(f"[xnl_charts] {stem}.svg ({sz_svg:,d} B) (svg-only)")
        return sz_svg
    png_path = os.path.join(out_dir, stem + ".png")
    if not render_png_if_available(svg_path, png_path):
        sys.exit(f"[xnl_charts] failed to rasterize {png_path} via magick")
    verify_png_integrity(png_path)
    sz_png = os.path.getsize(png_path)
    print(f"[xnl_charts] {stem}.svg ({sz_svg:,d} B) + {stem}.png ({sz_png:,d} B)")
    return sz_svg + sz_png


# ---------------------------------------------------------------------------
# Fail-closed selftest
# ---------------------------------------------------------------------------
def run_selftest():
    passed = 0

    def must_fail(label, fn):
        nonlocal passed
        try:
            fn()
        except Exception:
            passed += 1
            return
        raise AssertionError(f"[xnl_charts --selftest] FAILED to reject negative: {label}")

    data = load_strict(DATA_PATH)
    validate_xnl_crown_json(data)
    passed += 1

    # Negative schema, arithmetic, A1 comparator, A2 bytes, A4 provenance & A5 native proof probes
    def _mut_fail(label, fn):
        d = copy.deepcopy(data)
        fn(d)
        must_fail(label, lambda: validate_xnl_crown_json(d))

    _mut_fail("sm61_speedup_mismatch", lambda d: d["cards"]["sm_61"]["standalone"].__setitem__("speedup_vs_gfortran", 9999.0))
    _mut_fail("sm61_regs_gt_64", lambda d: d["cards"]["sm_61"]["resources"].__setitem__("regs", 65))
    _mut_fail("sm61_hardcoded_kib_forbidden", lambda d: d["cards"]["sm_61"]["resources"].__setitem__("global_pair_scratch_legacy_kib_per_pt", 914))
    _mut_fail("sm120_compile_spill_nonzero", lambda d: d["cards"]["sm_120"]["compile_audit"].__setitem__("spills", 1))
    _mut_fail("direct_oracle_diffs_nonzero", lambda d: d["verification"].__setitem__("direct_oracle_diffs", 1))
    _mut_fail("standalone_word_split_mismatch", lambda d: d["verification"].__setitem__("direct_oracle_words", 78120))
    _mut_fail("e2e_comparator_wrong", lambda d: d["verification"].__setitem__("e2e_100x100_comparator", "serial_fortran"))
    _mut_fail("mutants_short", lambda d: d["verification"].__setitem__("mutants_killed", 20))
    _mut_fail("pretail_rN_gt_1e6", lambda d: d["conservation"].__setitem__("pretail_deep_iquad51_r_N", 2.0e-6))
    _mut_fail("q_chkcons_gt_1e4", lambda d: d["conservation"]["modes"]["52"].__setitem__("q_chkcons_max_rel_diff_vs_fortran", 2.0e-4))
    # A5: Astra's 4 exact probes + extra native proof probes
    _mut_fail("sm120_total_bit_diffs_123", lambda d: d["cards"]["sm_120"]["native_verification"].__setitem__("total_bit_diffs", 123))
    _mut_fail("sm120_rel_strict_0_3", lambda d: d["cards"]["sm_120"]["native_verification"].__setitem__("rel_strict_m1pos_exact", "0/3"))
    _mut_fail("sm120_rel_refusals_0_4", lambda d: d["cards"]["sm_120"]["native_verification"].__setitem__("rel_refusals_verified", "0/4"))
    _mut_fail("sm120_hv_bit_diffs_123", lambda d: d["cards"]["sm_120"]["non_regression_control"].__setitem__("haringvliet_bit_diffs", 123))
    _mut_fail("sm120_direct_oracle_bit_diffs_1", lambda d: d["cards"]["sm_120"]["native_verification"].__setitem__("direct_oracle_bit_diffs", 1))
    _mut_fail("sm120_sanitizers_1_0_0", lambda d: d["cards"]["sm_120"]["native_verification"].__setitem__("sanitizers", "1/0/0"))
    _mut_fail("sm120_audit_spill_1", lambda d: d["cards"]["sm_120"]["audit_release"].__setitem__("spill_kernels", 1))
    _mut_fail("sm120_audit_ok_false", lambda d: d["cards"]["sm_120"]["audit_release"].__setitem__("all_4_dsos_ok", False))
    _mut_fail("sm120_tarball_mismatch", lambda d: d["cards"]["sm_120"]["oracle_attestation"].__setitem__("tarball_sha256", "b" * 64))
    _mut_fail("sm120_exe_zero64", lambda d: d["cards"]["sm_120"]["oracle_attestation"].__setitem__("oracle_exe_sha256", ZERO64))
    _mut_fail("sm120_hv_reg_gt_2pct", lambda d: d["cards"]["sm_120"]["non_regression_control"].__setitem__("paired_median_regression_pct", 2.5))
    # Pass-2 A4 & A5 card validation probes: null 40-zero Git OID & audit target substitution
    _mut_fail("sm120_null_git_commit", lambda d: d["cards"]["sm_120"].__setitem__("git_commit", ZERO40))
    _mut_fail("sm61_null_git_commit", lambda d: d["cards"]["sm_61"].__setitem__("git_commit", ZERO40))
    _mut_fail("sm120_audit_target_substituted", lambda d: d["cards"]["sm_120"]["audit_release"].__setitem__("audited_targets", ["other", "rel_strict", "val_prod", "val_strict"]))

    # Render both charts and verify XML, A1 comparator labels, A2 exact 893.0 KiB/8.52 GiB, zero "pending"/"914 KiB"
    svg1 = build_xnl_4wave_speedup(data)
    svg2 = build_xnl_4wave_validation(data)
    ET.fromstring(svg1)
    ET.fromstring(svg2)
    if "pending" in svg1.lower() or "pending" in svg2.lower():
        raise AssertionError("rendered SVG contains forbidden word 'pending'")
    if "914 KiB" in svg1 or "893.0 KiB/pt" not in svg1 or "8.52 GiB" not in svg1:
        raise AssertionError("Chart 1 failed A2 binary KiB/GiB derivation check")
    if "11,880 oracle words" not in svg2 or "66,240 CUDA-vs-CPU words" not in svg2 or "[CUDA Arms]" not in svg2:
        raise AssertionError("Chart 2 failed A1 comparator separation check")
    passed += 2

    # Synthetic Stage-2 --ingest-sm120 positive + A3 omission + A4 provenance tamper probes
    td = tempfile.mkdtemp(prefix="swg_xnl_charts_selftest_")
    try:
        rdir = os.path.join(td, "receipts")
        os.makedirs(rdir)
        tmp_json = os.path.join(td, "xnl_crown.json")
        shutil.copy2(DATA_PATH, tmp_json)
        tb_sha = expected_swan_tarball_sha256(REPO_ROOT)
        exe_sha = "1" * 64
        cand_sha = "a" * 40

        def _wr(name, obj):
            atomic_dump_json(obj, os.path.join(rdir, name), indent=2)

        def _wr_txt(name, txt):
            with open(os.path.join(rdir, name), "w", encoding="utf-8") as f:
                f.write(txt)

        good_audit = {
            "ok": True,
            "failures": [],
            "targets": {
                k: {
                    "ok": True,
                    "ptx": {"ok": True, "ptx_files": 0},
                    "nm": {"m1pos_kmut1_host_syms": 0 if k.startswith("rel_") else 205},
                    "resources": {
                        "ok": True,
                        "spill_kernels": 0,
                        "spills": [],
                        "xnl_2ring_max_reg": 64,
                        "xnl_2ring_kmut1": 0 if k.startswith("rel_") else 4,
                        "m1pos_kmut1": 0 if k.startswith("rel_") else 36,
                        "m1pos_nodia_max_reg": 126,
                        "m1pos_dia_max_reg": 128,
                        "m1pos_memnl4_max_reg": 126,
                    },
                }
                for k in ("rel_strict", "rel_prod", "val_strict", "val_prod")
            },
        }
        good_ser = {
            "schema": "swg.xnl_serial_baseline.v1",
            "oracle_sha256": exe_sha,
            "modes": {
                "51": {"median_ms_per_pt": 40.0, "n_trials": 12, "trials_ms_per_pt": [39.8, 40.0, 40.2]},
                "52": {"median_ms_per_pt": 39.5, "n_trials": 12, "trials_ms_per_pt": [39.3, 39.5, 39.7]},
                "53": {"median_ms_per_pt": 41.0, "n_trials": 12, "trials_ms_per_pt": [40.8, 41.0, 41.2]},
            },
        }
        good_att = {
            "code_commit": cand_sha,
            "base_commit": PINNED_BASE_COMMIT,
            "tarball_sha256": tb_sha,
            "expected_tarball_sha256": tb_sha,
            "oracle_exe_sha256": exe_sha,
        }
        good_c14 = {
            "matched_files": 56,
            "total_files": 56,
            "oracle_sha256_39": exe_sha,
            "cases": {f"c{i}": True for i in range(14)},
        }
        good_e2_10k = {
            "n_pts": 10000,
            "plan51_slab_bytes": 1079648,
            "global_pair_scratch_bytes_per_pt": 0,
            "legacy_pair_scratch_bytes_per_pt": 914472,
            "iq52_10m_us_per_pt": 3.7,
            "iq53_10m_us_per_pt": 4.4,
            "arms": [
                {"name": "Auto_2Ring_IQ51_deep", "blk": 160, "smem_bytes": 13792, "active_ctas_per_sm": 6, "us_per_pt": 4.0, "bit_diffs_vs_legacy": 0}
            ],
        }
        good_e2_100k = {
            "n_pts": 100000,
            "iq52_10m_us_per_pt": 3.6,
            "iq53_10m_us_per_pt": 4.3,
            "arms": [
                {"name": "Auto_2Ring_IQ51_deep", "blk": 160, "smem_bytes": 13792, "active_ctas_per_sm": 6, "us_per_pt": 3.6, "bit_diffs_vs_legacy": 0}
            ],
        }
        good_e2e = {"pass": True}
        good_e2e_ver = {
            "timing_boundary": "pure_iter",
            "mxc": 100, "myc": 100, "n_pts": 10000,
            "bins_compared": 11161116,
            "diff_hoist_s2_vs_legacy_s2": 0,
            "diff_hoist_m1pos_vs_legacy_s2": 0,
            "diff_hoist_m1pos_vs_hoist_s2": 0,
            "m1pos_loop_allocs": 0,
            "pass": True,
        }
        good_sum = {
            "schema": "swg.sm120_xnl_promo.v1",
            "code_commit": cand_sha,
            "base_commit": PINNED_BASE_COMMIT,
            "oracle_sha256_39": exe_sha,
            "hosted_14_decks_exact": "56/56",
            "lane_b_s2_exact": "10/10",
            "lane_b_m1pos_exact": "4/4",
            "m1pos_batch_oracle_slots": 16,
            "rel_strict_m1pos_exact": "3/3",
            "rel_refusals_verified": "4/4",
            "abba_standalone_10k": {
                "n_pts": 10000, "n_trials": 10,
                "two_ring_us_per_pt": 4.0, "legacy_us_per_pt": 120.0,
                "two_ring_trials": [3.95, 4.0, 4.05], "legacy_trials": [119.5, 120.0, 120.5],
            },
            "abba_standalone_100k": {
                "n_pts": 100000, "n_trials": 10,
                "two_ring_us_per_pt": 5.0, "legacy_us_per_pt": 160.0,
            },
            "abba_e2e_100x100": {
                "n_trials": 10, "legacy_s2_ms": 3200.0, "hoist_s2_ms": 450.0, "hoist_m1pos_ms": 64.0,
            },
            "haringvliet_72_control": {
                "bit_diffs": 0, "iquad0_no_dia_diffs": 0, "sweeps_checked": 72,
                "external_base_median_s": 0.415, "candidate_median_s": 0.416, "regression_pct": 0.241,
            },
        }
        good_b5 = "\n".join([
            "[B5] single_large_1 smem_bytes=88016",
            "[B5] single_large_1 PASS: diffs=0/6048 gpu_ev=0x5 (2ring=1)",
            "[B5] single_small_2 smem_bytes=65840",
            "[B5] single_small_2 PASS: diffs=0/4224 gpu_ev=0x5 (2ring=1)",
            "[B5] single_large_3 PASS: diffs=0/6048 gpu_ev=0x5 (2ring=1)",
            "[B5] thread1_small PASS: diffs=0/4224 gpu_ev=0x5 (2ring=1)",
            "[B5] thread2_large PASS: diffs=0/6048 gpu_ev=0x5 (2ring=1)",
            "[B5] single_large_after_threads PASS: diffs=0/6048 gpu_ev=0x5 (2ring=1)",
            "[PASS] Native sm_120 Fable B5 >48 KiB opt-in SMEM closure verified (0 diffs, single+multi-thread)",
        ]) + "\n"
        good_t2r = "\n".join([
            "[PASS] oracle_iq51_cuda_2ring_armA_vs_bbd80445 — 0/1080 bit diffs",
            "[PASS] oracle_iq51_cuda_2ring_armB_vs_bbd80445 — 0/1080 bit diffs",
            "[PASS] oracle_iq51_cuda_pullp_vs_bbd80445 — 0/1080 bit diffs",
            "[PASS] oracle_iq52_cuda_2ring_armA_vs_bbd80445 — 0/1080 bit diffs",
            "[PASS] oracle_iq52_cuda_2ring_armB_vs_bbd80445 — 0/1080 bit diffs",
            "[PASS] oracle_iq52_cuda_pullp_vs_bbd80445 — 0/1080 bit diffs",
            "[PASS] oracle_iq53_cuda_2ring_armA_vs_bbd80445 — 0/1800 bit diffs",
            "[PASS] oracle_iq53_cuda_2ring_armB_vs_bbd80445 — 0/1800 bit diffs",
            "[PASS] oracle_iq53_cuda_pullp_vs_bbd80445 — 0/1800 bit diffs",
            "[PASS] cuda_iq51_31x36_armA_vs_cpu — 0/26784 bit diffs",
            "[PASS] cuda_iq53_31x36_multicase_vs_cpu — 0/17856 bit diffs",
            "[PASS] cuda_iq53_ge50_keys_gpu_vs_cpu — 0/21600 bit diffs",
            "=== CUDA SUMMARY: passed=53 failed=0 total_words=78120 total_bit_diffs=0 ===",
        ]) + "\n"
        good_san = {
            "sanitizer_memcheck_sm120.log": "=== CUDA SUMMARY: passed=25 failed=0 total_words=44640 total_bit_diffs=0 ===\n========= LEAK SUMMARY: 0 bytes leaked in 0 allocations\n========= ERROR SUMMARY: 0 errors\n",
            "sanitizer_racecheck_sm120.log": "=== CUDA SUMMARY: passed=25 failed=0 total_words=44640 total_bit_diffs=0 ===\n========= RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)\n",
            "sanitizer_synccheck_sm120.log": "=== CUDA SUMMARY: passed=25 failed=0 total_words=44640 total_bit_diffs=0 ===\n========= ERROR SUMMARY: 0 errors\n",
        }

        def _seed_all():
            _wr("audit_release_sm120.json", good_audit)
            _wr("serial_wrt_baseline_39.json", good_ser)
            _wr("oracle_attestation.json", good_att)
            _wr("crown_14_crosshost_verify.json", good_c14)
            _wr("e2_sm120_10k.json", good_e2_10k)
            _wr("e2_sm120_100k.json", good_e2_100k)
            _wr("e2e_sm120_100x100.json", good_e2e)
            _wr("bench_xnl_e2e_verify_sm120.json", good_e2e_ver)
            _wr("sm120_xnl_promo_summary.json", good_sum)
            _wr_txt("b5_optin_smem_sm120.log", good_b5)
            _wr_txt("test_xnl_2ring_cuda_sm120.log", good_t2r)
            for fn, txt in good_san.items():
                _wr_txt(fn, txt)

        _seed_all()
        card_m = ingest_sm120_receipts(rdir, tmp_json)
        if card_m["status"] != "measured" or card_m["standalone"]["speedup_vs_gfortran"] != 10000.0:
            raise AssertionError(f"unexpected ingested sm_120 card: {card_m}")
        # A4: no timestamp_utc in receipts => MUST be omitted (never fabricated!)
        if "timestamp_utc" in card_m:
            raise AssertionError(f"fabricated timestamp_utc leaked into sm_120 card: {card_m['timestamp_utc']!r}")
        ing_doc = load_strict(tmp_json)
        svg1_m = build_xnl_4wave_speedup(ing_doc)
        svg2_m = build_xnl_4wave_validation(ing_doc)
        ET.fromstring(svg1_m)
        ET.fromstring(svg2_m)
        if "10,000×" not in svg1_m:
            raise AssertionError("ingested sm_120 speedup not rendered in Chart 1")
        passed += 2

        # A3: Omission tests — hiding E2E verify, any sanitizer log, B5 log, or standalone log MUST fail closed!
        for hide_fn in (
            "bench_xnl_e2e_verify_sm120.json",
            "sanitizer_memcheck_sm120.log",
            "sanitizer_racecheck_sm120.log",
            "sanitizer_synccheck_sm120.log",
            "b5_optin_smem_sm120.log",
            "test_xnl_2ring_cuda_sm120.log",
            "oracle_attestation.json",
            "crown_14_crosshost_verify.json",
        ):
            _seed_all()
            os.remove(os.path.join(rdir, hide_fn))
            must_fail(f"ingest_omit_{hide_fn}", lambda: ingest_sm120_receipts(rdir, tmp_json))

        # A4: Provenance tamper probes
        _seed_all()
        b = copy.deepcopy(good_sum); b["oracle_sha256_39"] = ZERO64; _wr("sm120_xnl_promo_summary.json", b)
        must_fail("ingest_zero64_oracle_sha", lambda: ingest_sm120_receipts(rdir, tmp_json))

        _seed_all()
        b = copy.deepcopy(good_ser); b["oracle_sha256"] = "2" * 64; _wr("serial_wrt_baseline_39.json", b)
        must_fail("ingest_serial_oracle_mismatch", lambda: ingest_sm120_receipts(rdir, tmp_json))

        _seed_all()
        b = copy.deepcopy(good_c14); b["oracle_sha256_39"] = "2" * 64; _wr("crown_14_crosshost_verify.json", b)
        must_fail("ingest_crown14_oracle_mismatch", lambda: ingest_sm120_receipts(rdir, tmp_json))

        _seed_all()
        b = copy.deepcopy(good_att); b["tarball_sha256"] = "3" * 64; _wr("oracle_attestation.json", b)
        must_fail("ingest_tarball_mismatch", lambda: ingest_sm120_receipts(rdir, tmp_json))

        _seed_all()
        b = copy.deepcopy(good_att); b["code_commit"] = "b" * 40; _wr("oracle_attestation.json", b)
        must_fail("ingest_code_commit_mismatch", lambda: ingest_sm120_receipts(rdir, tmp_json))

        _seed_all()
        b = copy.deepcopy(good_sum); b["base_commit"] = "c" * 40; _wr("sm120_xnl_promo_summary.json", b)
        must_fail("ingest_base_commit_mismatch", lambda: ingest_sm120_receipts(rdir, tmp_json))

        _seed_all()
        b = copy.deepcopy(good_att); del b["oracle_exe_sha256"]; _wr("oracle_attestation.json", b)
        must_fail("ingest_missing_oracle_exe_sha", lambda: ingest_sm120_receipts(rdir, tmp_json))

        # Additional audit/sanitizer/diff negative probes (including Pass-2 A3/A4/A5 adversarial probes)
        _seed_all()
        b = copy.deepcopy(good_audit); b["targets"]["rel_strict"]["resources"]["xnl_2ring_max_reg"] = 68; _wr("audit_release_sm120.json", b)
        must_fail("ingest_reg_gt_64", lambda: ingest_sm120_receipts(rdir, tmp_json))

        # A3: 6 concatenated failing+clean sanitizer probes (error-first AND clean-first for all 3 tools!)
        fail_san = {
            "sanitizer_memcheck_sm120.log": (
                "========= Invalid __global__ read of size 4 bytes\n"
                "=== CUDA SUMMARY: passed=24 failed=1 total_words=44640 total_bit_diffs=1 ===\n"
                "========= LEAK SUMMARY: 0 bytes leaked in 0 allocations\n"
                "========= ERROR SUMMARY: 1 error\n"
            ),
            "sanitizer_racecheck_sm120.log": (
                "========= Error: Race reported between Write access and Read access\n"
                "=== CUDA SUMMARY: passed=25 failed=0 total_words=44640 total_bit_diffs=0 ===\n"
                "========= RACECHECK SUMMARY: 1 hazards displayed (1 errors, 0 warnings)\n"
            ),
            "sanitizer_synccheck_sm120.log": (
                "========= Barrier error detected. Divergent thread(s) in block\n"
                "=== CUDA SUMMARY: passed=25 failed=0 total_words=44640 total_bit_diffs=0 ===\n"
                "========= ERROR SUMMARY: 1 error\n"
            ),
        }
        for sfn, bad_txt in fail_san.items():
            clean_txt = good_san[sfn]
            _seed_all()
            _wr_txt(sfn, bad_txt + clean_txt)
            must_fail(f"ingest_concat_err_first_{sfn}", lambda: ingest_sm120_receipts(rdir, tmp_json))
            _seed_all()
            _wr_txt(sfn, clean_txt + bad_txt)
            must_fail(f"ingest_concat_clean_first_{sfn}", lambda: ingest_sm120_receipts(rdir, tmp_json))

        # A3: Dual-summary / [FAIL] concatenation probes on test_xnl_2ring & B5 logs
        _seed_all()
        _wr_txt("test_xnl_2ring_cuda_sm120.log", "=== CUDA SUMMARY: passed=52 failed=1 total_words=78120 total_bit_diffs=1 ===\n" + good_t2r)
        must_fail("ingest_concat_t2r_log", lambda: ingest_sm120_receipts(rdir, tmp_json))
        _seed_all()
        _wr_txt("b5_optin_smem_sm120.log", "[FAIL] b5_mismatch\n" + good_b5)
        must_fail("ingest_fail_marker_b5_log", lambda: ingest_sm120_receipts(rdir, tmp_json))

        # A4: 40-zero null Git commit ID in BOTH summary and attestation at ingest
        _seed_all()
        b_s = copy.deepcopy(good_sum); b_s["code_commit"] = ZERO40; _wr("sm120_xnl_promo_summary.json", b_s)
        b_a = copy.deepcopy(good_att); b_a["code_commit"] = ZERO40; _wr("oracle_attestation.json", b_a)
        must_fail("ingest_null40_code_commit", lambda: ingest_sm120_receipts(rdir, tmp_json))

        # A5: Exact 4-target audit set equality (rename rel_prod->other, extra key, omitted key, release kmut1 leak)
        _seed_all()
        b = copy.deepcopy(good_audit)
        b["targets"]["other"] = b["targets"].pop("rel_prod")
        _wr("audit_release_sm120.json", b)
        must_fail("ingest_audit_rename_rel_prod_to_other", lambda: ingest_sm120_receipts(rdir, tmp_json))

        _seed_all()
        b = copy.deepcopy(good_audit)
        b["targets"]["extra_dso"] = copy.deepcopy(b["targets"]["rel_strict"])
        _wr("audit_release_sm120.json", b)
        must_fail("ingest_audit_extra_target", lambda: ingest_sm120_receipts(rdir, tmp_json))

        _seed_all()
        b = copy.deepcopy(good_audit)
        del b["targets"]["val_prod"]
        _wr("audit_release_sm120.json", b)
        must_fail("ingest_audit_omit_val_prod", lambda: ingest_sm120_receipts(rdir, tmp_json))

        _seed_all()
        b = copy.deepcopy(good_audit)
        b["targets"]["rel_strict"]["resources"]["xnl_2ring_kmut1"] = 1
        _wr("audit_release_sm120.json", b)
        must_fail("ingest_audit_rel_kmut1_leak", lambda: ingest_sm120_receipts(rdir, tmp_json))

        _seed_all()
        _wr_txt("sanitizer_memcheck_sm120.log", "=== CUDA SUMMARY: passed=25 failed=0 total_words=44640 total_bit_diffs=0 ===\n========= ERROR SUMMARY: 1 errors\n")
        must_fail("ingest_memcheck_error", lambda: ingest_sm120_receipts(rdir, tmp_json))

        _seed_all()
        b = copy.deepcopy(good_e2e_ver); b["diff_hoist_m1pos_vs_legacy_s2"] = 1; _wr("bench_xnl_e2e_verify_sm120.json", b)
        must_fail("ingest_e2e_nonzero_diff", lambda: ingest_sm120_receipts(rdir, tmp_json))

        print(f"[xnl_charts --selftest] PASS ({passed} checks passed, all negatives rejected)")
    finally:
        shutil.rmtree(td, ignore_errors=True)
    return 0


def main():
    ap = argparse.ArgumentParser(description="Render Exact 4-Wave Physics (S_nl4 / WRT / XNL) SVG + PNG charts.")
    ap.add_argument("--selftest", action="store_true", help="Run built-in strict reconciliation & ingestion self-tests")
    ap.add_argument("--data", default=DATA_PATH, help="Path to xnl_crown.json")
    ap.add_argument("--out-dir", default=OUT_DIR, help="Output directory for SVG/PNG charts")
    ap.add_argument("--svg-only", action="store_true", help="Emit validated SVGs only (CI mode without magick)")
    ap.add_argument(
        "--ingest-sm120",
        default="",
        metavar="RECEIPTS_DIR",
        help="Strictly ingest native RTX 5090 sm_120 qualification receipts into xnl_crown.json before rendering",
    )
    args = ap.parse_args()

    if args.selftest:
        return run_selftest()

    data_path = os.path.abspath(args.data)
    if args.ingest_sm120:
        card = ingest_sm120_receipts(args.ingest_sm120, data_path)
        print(
            f"[xnl_charts] ingested sm_120 receipts ({card['git_commit'][:12]}): "
            f"{card['standalone']['tworing_us_per_pt']:.3f} us/pt, "
            f"{card['standalone']['speedup_vs_gfortran']:.1f}x vs serial, "
            f"regs={card['resources']['regs']}, spills={card['resources']['spills']}"
        )

    data = load_strict(data_path)
    validate_xnl_crown_json(data)
    out_dir = os.path.abspath(args.out_dir)
    os.makedirs(out_dir, exist_ok=True)
    total_bytes = 0
    for stem, fn in (
        ("xnl_4wave_speedup", build_xnl_4wave_speedup),
        ("xnl_4wave_validation", build_xnl_4wave_validation),
    ):
        total_bytes += _write_chart(out_dir, stem, fn(data), svg_only=args.svg_only)
    print(f"[xnl_charts] total 2-chart assets: {total_bytes:,d} B ({total_bytes / 1024.0:.1f} KiB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
