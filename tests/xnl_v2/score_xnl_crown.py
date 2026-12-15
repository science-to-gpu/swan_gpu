#!/usr/bin/env python3
"""Independent FP64 Conservation & Fidelity Scorer for ADR-0008 Crown-Jewel XNL/WRT Gate.

Standard-library only (works under `python3 -I -B`, zero `.pyc`, zero numpy).
Uses `tests.lib.swg_evidence.loads_strict` to reject NaN/Inf/duplicate JSON keys (E23).

Capabilities:
  1. FP64 native polar-wavenumber conservation residuals (r_N, r_E, r_Px, r_Py)
     with Jacobian w_i = k_i * dk_i * dtheta using math.fsum (FP64 exact summation).
  2. Independent reproduction of SWAN 41.51 Q_CHKCONS (mod_xnl4v5.f90:1761-1776,
     qq = dk_i * dtheta without k_i) for direct cross-check against pristine oracle dumps.
  3. Fail-closed G1 (Mode 1 Strict): requires ALL mandatory sections (standalone raw MEMNL4,
     integrated S2 & M1-POS AC2/COMPDA/accuracy_log across IQUAD=51/52/53 against bbd80445,
     positive shadow coverage with 0 mismatches, 3-seed permutation proof, 4 refusal checks,
     and all 21 enumerated strict mutants = 14 legacy 1..14 + 7 crown 101..104,106..108).
  4. Fail-closed G2 (Mode 2 Fast): requires explicit opt-in, unconditional Mode-1 E/P/N
     conservation references with ratified <=1.05x ratio (no undocumented 1e-6 floor),
     real-counter bathy_rebuilds==0, and mutant 105 (kXnlCrownMutSilentFast) killed.
  5. Fail-closed G3 (Speed & Hygiene): Mode-1 standalone G1+G3 verdict decoupled from optional
     Mode-2 G2+G3 verdict; enforces <=250 us/pt, >=100x gfortran, >=5x legacy xnl_cuda.cuh,
     >=20x legacy S2 100x100 IQUAD=51 iter, >=3x Mode 2 vs Mode 1 (when Mode 2 enabled),
     0 B/pt scratch, <=64 regs & 0 spills & 0 B lmem on sm_61 & sm_120, 0/0/0 sanitizers,
     0 loop allocs, and M1-POS IQUAD=0/2 95-reg + 72/72 Haringvliet 0 diffs + <=+1% median.
  6. --selftest with comprehensive fail-closed negative probes + positive controls.
"""
from __future__ import annotations

import argparse
import copy
import math
import struct
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.lib import swg_evidence as ev  # noqa: E402

K_CONS_MAGIC = 0x584E4331
PINNED_ORACLE_COMMIT = "bbd80445"
PINNED_BASE_COMMIT = "abfbc915831613bacbcc265bba2c640f10e0164f"


def _is_hex_sha(val: Any, length: int) -> bool:
    return (
        isinstance(val, str)
        and len(val) == length
        and all(c in "0123456789abcdef" for c in val)
    )


def _load_pinned_oracle_sha256() -> str:
    """Load the pinned 64-hex serial oracle SHA-256 directly from cmake/oracle_pin.txt (fail-closed, Astra A8)."""
    pin_path = ROOT / "cmake" / "oracle_pin.txt"
    if not pin_path.is_file():
        raise RuntimeError(f"missing pinned oracle file: {pin_path}")
    for raw_ln in pin_path.read_text(encoding="utf-8").splitlines():
        ln = raw_ln.split("#", 1)[0].strip()
        if ln.startswith("exe_sha256:"):
            sha = ln.split(":", 1)[1].strip()
            if not _is_hex_sha(sha, 64) or not sha.startswith(PINNED_ORACLE_COMMIT):
                raise RuntimeError(f"invalid exe_sha256 in {pin_path}: {sha!r}")
            return sha
    raise RuntimeError(f"exe_sha256 entry not found in {pin_path}")


PINNED_ORACLE_SHA256: str = _load_pinned_oracle_sha256()

# Exact enumerated mutant IDs from src/phys/xnl/xnl_types.h (14 legacy)
# and src/phys/xnl/xnl_plan_contract.h (7 strict + 1 fast = 8 crown -> 22 total).
LEGACY_XNL_MUTANTS: dict[int, str] = {
    1: "kXnlMutMdia4DropLast",
    2: "kXnlMutMdia4BiasCnl4",
    3: "kXnlMutSnl8DropFold",
    4: "kXnlMutSnl8ShiftOff",
    5: "kXnlMutWrtDropSym2",
    6: "kXnlMutWrtFlipConsSign",
    7: "kXnlMutWrtSkipAddTail",
    8: "kXnlMutWrtBiasDscale",
    9: "kXnlMutWrtBiasWebb",
    10: "kXnlMutWrtBiasHh",
    11: "kXnlMutWrtForceDeepDisp",
    12: "kXnlMutWrtDisableFilt",
    13: "kXnlMutWrtBiasTailExp",
    14: "kXnlMutFilnl3DropDiag",
}

STRICT_CROWN_MUTANTS: dict[int, str] = {
    101: "kXnlCrownMutWrapRelOrder",
    102: "kXnlCrownMutEarlyHeldDiag",
    103: "kXnlCrownMutDeadTailOneEnd",
    104: "kXnlCrownMutSwapFirstRawDepth",
    106: "kXnlCrownMutDropPreRescale",
    107: "kXnlCrownMutSkipBndStrip",
    108: "kXnlCrownMutStaleGen",
}

REQUIRED_G1_MUTANT_IDS: dict[int, str] = {**LEGACY_XNL_MUTANTS, **STRICT_CROWN_MUTANTS}
REQUIRED_G2_MUTANT_IDS: dict[int, str] = {105: "kXnlCrownMutSilentFast"}
ALL_ENUMERATED_MUTANT_IDS: dict[int, str] = {**REQUIRED_G1_MUTANT_IDS, **REQUIRED_G2_MUTANT_IDS}

REQUIRED_IQUADS: tuple[str, ...] = ("51", "52", "53")
REQUIRED_INTEGRATED_OBS: tuple[str, ...] = ("ac2", "compda", "accuracy_log")
REQUIRED_REFUSALS: tuple[str, ...] = (
    "kreptx_nonzero",
    "iq_search_nonzero",
    "external_xnl4v5_cfg",
    "invalid_swg_xnl_mode",
    "s2_only_release_refused",
)


def _load_required_hosted_14_decks() -> tuple[str, ...]:
    mpath = ROOT / "tests" / "xnl_v2" / "oracle_manifests.json"
    if mpath.is_file():
        mdoc = ev.load_strict(mpath)
        if isinstance(mdoc, dict) and isinstance(mdoc.get("cases"), dict):
            names = tuple(sorted(str(k) for k in mdoc["cases"].keys()))
            if len(names) == 14:
                return names
    return (
        "m5_xnl_crown_dscale52",
        "m5_xnl_crown_emax",
        "m5_xnl_crown_fetch51",
        "m5_xnl_crown_fetch51_free",
        "m5_xnl_crown_icond4",
        "m5_xnl_crown_nstat",
        "m5_xnl_crown_oned",
        "m5_xnl_crown_precor",
        "m5_xnl_crown_slant",
        "m5_xnl_crown_slope53",
        "m5_xnl_crown_slope53_perm",
        "m5_xnl_crown_turn90",
        "m5_xnl_crown_ursell",
        "m5_xnl_crown_wrap",
    )


REQUIRED_HOSTED_14_DECKS: tuple[str, ...] = _load_required_hosted_14_decks()

# Pre-registered ADR-0008 G2 Mode-2 default tolerances (overridden if tests/tolerances/xnl_fast.yaml exists).
DEFAULT_G2_TOLERANCES: dict[str, float] = {
    "deep_snl_l2_rel_max": 0.01,
    "finite_snl_l2_rel_max": 0.02,
    "deep_snl_linf_rel_max": 0.02,
    "finite_snl_linf_rel_max": 0.04,
    "hs_rel_max": 0.003,
    "tm01_rel_max": 0.003,
    "dir_deg_max": 0.5,
    "dspr_deg_max": 0.5,
    "lag_iter_ratio_max": 1.3,
    "bathy_rebuilds_max": 0.0,
    "deep_pretail_action_res_max": 1.0e-6,
    "finite_pretail_action_ratio_max": 1.05,
    "pretail_energy_ratio_max": 1.05,
    "pretail_momentum_ratio_max": 1.05,
}

# Pre-registered ADR-0008 G3 default thresholds on sm_61 (MSC=31, MDC=36, deep).
DEFAULT_G3_LIMITS: dict[str, float] = {
    "min_paired_trials": 10.0,
    "mode1_committed_us_per_pt": 250.0,
    "mode1_stretch_us_per_pt": 80.0,
    "mode1_committed_speedup_gfortran": 100.0,
    "mode1_stretch_speedup_gfortran": 300.0,
    "mode1_speedup_legacy_cuda_min": 5.0,
    "mode1_speedup_legacy_s2_min": 20.0,
    "mode2_speedup_mode1_committed": 3.0,
    "mode2_speedup_mode1_stretch": 8.0,
    "global_pair_scratch_bytes_per_pt_max": 0.0,
    "regs_max": 64.0,
    "spills_max": 0.0,
    "lmem_bytes_max": 0.0,
    "smem_bytes_max": 16384.0,
    "loop_allocs_max": 0.0,
    "m1pos_iquad02_regs_expected": 95.0,
    "m1pos_iquad02_haringvliet_expected": 72.0,
    "m1pos_iquad02_regression_pct_max": 1.0,
}


def compute_conservation_fp64(
    xnl: list[list[float]],
    q_k: list[float],
    q_dk: list[float],
    q_sig: list[float],
    dir_rad: list[float],
    dtheta: float,
) -> dict[str, dict[str, float]]:
    """Compute FP64 conservation residuals under BOTH:
      - native polar wavenumber Jacobian: w_i = k_i * dk_i * dtheta
      - SWAN 41.51 Q_CHKCONS (mod_xnl4v5.f90:1761-1776): qq = dk_i * dtheta
    xnl has shape [nk][na] (ik=0..nk-1, ia=0..na-1).
    """
    nk = len(q_k)
    na = len(dir_rad)
    if len(xnl) != nk or len(q_dk) != nk or len(q_sig) != nk:
        raise ValueError("spectral radial dimension mismatch")
    if not math.isfinite(dtheta) or dtheta <= 0.0:
        raise ValueError(f"invalid dtheta: {dtheta}")

    cos_a = [math.cos(float(a)) for a in dir_rad]
    sin_a = [math.sin(float(a)) for a in dir_rad]

    nat_a, nat_e, nat_mx, nat_my = [], [], [], []
    nat_da, nat_de, nat_dp = [], [], []
    chk_a, chk_e, chk_mx, chk_my = [], [], [], []
    chk_da, chk_de, chk_dp = [], [], []

    for ik in range(nk):
        row = xnl[ik]
        if len(row) != na:
            raise ValueError(f"row {ik} length {len(row)} != {na}")
        kk = float(q_k[ik])
        dk = float(q_dk[ik])
        sig = float(q_sig[ik])
        w_nat = kk * dk * float(dtheta)
        w_chk = dk * float(dtheta)
        for ia in range(na):
            val = float(row[ia])
            if not math.isfinite(val):
                raise ValueError(f"non-finite xnl[{ik}][{ia}]={val}")
            aval = abs(val)
            ca = cos_a[ia]
            sa = sin_a[ia]

            nat_a.append(val * w_nat)
            nat_e.append(val * sig * w_nat)
            nat_mx.append(val * kk * ca * w_nat)
            nat_my.append(val * kk * sa * w_nat)
            nat_da.append(aval * w_nat)
            nat_de.append(aval * sig * w_nat)
            nat_dp.append(aval * kk * w_nat)

            chk_a.append(val * w_chk)
            chk_e.append(val * sig * w_chk)
            chk_mx.append(val * kk * ca * w_chk)
            chk_my.append(val * kk * sa * w_chk)
            chk_da.append(aval * w_chk)
            chk_de.append(aval * sig * w_chk)
            chk_dp.append(aval * kk * w_chk)

    def _pack(
        sa: list[float],
        se: list[float],
        smx: list[float],
        smy: list[float],
        da: list[float],
        de: list[float],
        dp: list[float],
    ) -> dict[str, float]:
        sum_n = math.fsum(sa)
        sum_e = math.fsum(se)
        sum_px = math.fsum(smx)
        sum_py = math.fsum(smy)
        den_n = math.fsum(da)
        den_e = math.fsum(de)
        den_p = math.fsum(dp)
        return {
            "sum_N": sum_n,
            "sum_E": sum_e,
            "sum_Px": sum_px,
            "sum_Py": sum_py,
            "denom_N": den_n,
            "denom_E": den_e,
            "denom_P": den_p,
            "r_N": abs(sum_n) / den_n if den_n > 0.0 else 0.0,
            "r_E": abs(sum_e) / den_e if den_e > 0.0 else 0.0,
            "r_Px": abs(sum_px) / den_p if den_p > 0.0 else 0.0,
            "r_Py": abs(sum_py) / den_p if den_p > 0.0 else 0.0,
        }

    return {
        "native_k_dk_dtheta": _pack(nat_a, nat_e, nat_mx, nat_my, nat_da, nat_de, nat_dp),
        "swan_q_chkcons": _pack(chk_a, chk_e, chk_mx, chk_my, chk_da, chk_de, chk_dp),
    }


def _read_f32_array(buf: bytes, offset: int, count: int) -> tuple[list[float], int]:
    end = offset + 4 * count
    if end > len(buf):
        raise ValueError(f"truncated binary dump at offset {offset} (need {count} f32)")
    vals = list(struct.unpack_from(f"<{count}f", buf, offset))
    return vals, end


def _reshape_fortran_2d(flat: list[float], nk: int, na: int) -> list[list[float]]:
    """Fortran column-major array (nk, na): element (ik, ia) is at flat[ia * nk + ik]."""
    out = [[0.0] * na for _ in range(nk)]
    for ia in range(na):
        base = ia * nk
        for ik in range(nk):
            out[ik][ia] = flat[base + ik]
    return out


def analyze_serial_cons_dump(bin_path: Path) -> dict[str, Any]:
    """Read binary dump emitted by xnl_serial_bench_driver and verify Q_CHKCONS + FP64 native residuals."""
    raw = bin_path.read_bytes()
    magic, nk, na = struct.unpack_from("<iii", raw, 0)
    if magic != K_CONS_MAGIC:
        raise ValueError(f"bad conservation dump magic: {hex(magic)} != {hex(K_CONS_MAGIC)}")
    off = 12
    sigma, off = _read_f32_array(raw, off, nk)
    dir_rad, off = _read_f32_array(raw, off, na)
    dtheta = (2.0 * math.pi) / float(na)

    qk51, off = _read_f32_array(raw, off, nk)
    qdk51, off = _read_f32_array(raw, off, nk)
    qsig51, off = _read_f32_array(raw, off, nk)
    xnl51_f, off = _read_f32_array(raw, off, nk * na)
    chk51_f, off = _read_f32_array(raw, off, 4)

    xnl52_f, off = _read_f32_array(raw, off, nk * na)
    chk52_f, off = _read_f32_array(raw, off, 4)

    qk53, off = _read_f32_array(raw, off, nk)
    qdk53, off = _read_f32_array(raw, off, nk)
    qsig53, off = _read_f32_array(raw, off, nk)
    xnl53_f, off = _read_f32_array(raw, off, nk * na)
    chk53_f, off = _read_f32_array(raw, off, 4)

    def _check_mode(
        label: str,
        xnl_flat: list[float],
        qk: list[float],
        qdk: list[float],
        qsig: list[float],
        fort_chk: list[float],
    ) -> dict[str, Any]:
        mat = _reshape_fortran_2d(xnl_flat, nk, na)
        res = compute_conservation_fp64(mat, qk, qdk, qsig, dir_rad, dtheta)
        py_chk = res["swan_q_chkcons"]
        fort_vals = {"sum_N": fort_chk[0], "sum_E": fort_chk[1], "sum_Px": fort_chk[2], "sum_Py": fort_chk[3]}
        max_rel_diff = 0.0
        for k_name, f_v in fort_vals.items():
            p_v = py_chk[k_name]
            denom = max(abs(f_v), abs(p_v), 1.0e-30)
            rel = abs(p_v - f_v) / denom
            if rel > max_rel_diff:
                max_rel_diff = rel
        return {
            "mode": label,
            "native_k_dk_dtheta": res["native_k_dk_dtheta"],
            "swan_q_chkcons": py_chk,
            "fortran_q_chkcons": fort_vals,
            "q_chkcons_max_rel_diff_vs_fortran": max_rel_diff,
            "q_chkcons_reproduced_ok": max_rel_diff < 1.0e-4,
        }

    m51 = _check_mode("iquad51_deep_post_tail", xnl51_f, qk51, qdk51, qsig51, chk51_f)
    m52 = _check_mode("iquad52_d15m_post_tail_dscale", xnl52_f, qk51, qdk51, qsig51, chk52_f)
    m53 = _check_mode("iquad53_d10m_post_tail", xnl53_f, qk53, qdk53, qsig53, chk53_f)
    all_ok = m51["q_chkcons_reproduced_ok"] and m52["q_chkcons_reproduced_ok"] and m53["q_chkcons_reproduced_ok"]
    return {
        "schema": "swg.xnl_conservation_oracle.v1",
        "status": "PASS" if all_ok else "FAIL",
        "msc": nk,
        "mdc": na,
        "modes": {
            "iquad51_deep": m51,
            "iquad52_d15m": m52,
            "iquad53_d10m": m53,
        },
    }


def load_g2_tolerances(yaml_path: Path | None = None) -> dict[str, float]:
    """Load simple flat key: value tolerances from xnl_fast.yaml if present, else ADR-0008 defaults."""
    tols = dict(DEFAULT_G2_TOLERANCES)
    p = yaml_path if yaml_path is not None else (ROOT / "tests" / "tolerances" / "xnl_fast.yaml")
    if p.is_file():
        for raw_ln in p.read_text(encoding="utf-8").splitlines():
            ln = raw_ln.split("#", 1)[0].strip()
            if not ln or ":" not in ln:
                continue
            k, v = ln.split(":", 1)
            k = k.strip()
            v = v.strip()
            if k in tols:
                fv = float(v)
                if not math.isfinite(fv):
                    raise ValueError(f"non-finite tolerance for {k}: {v!r}")
                tols[k] = fv
    return tols


def _check_zero_diff_record(rec: Any, label: str, count_key: str) -> list[str]:
    """Verify a bit-exact comparison record: positive count, 0 bit_diffs, 0 max_ulp, 0 non_finite."""
    errs: list[str] = []
    if not isinstance(rec, dict):
        return [f"{label} must be a dict"]
    cnt = rec.get(count_key)
    if not ev.is_exact_int(cnt) or cnt <= 0:
        errs.append(f"{label}.{count_key} must be int > 0, got {cnt!r}")
    for zkey in ("bit_diffs", "max_ulp", "non_finite"):
        zv = rec.get(zkey)
        if not ev.is_exact_int(zv):
            errs.append(f"{label}.{zkey} missing or non-int: {zv!r}")
        elif zv != 0:
            errs.append(f"{label}.{zkey}={zv} != 0")
    return errs


def _check_mutants(mutants: Any, required_ids: dict[int, str], label: str) -> list[str]:
    """Verify exact enumerated mutant coverage: every required ID present once, killed, control_ok, compared>0, mismatches>0."""
    errs: list[str] = []
    if not isinstance(mutants, list):
        return [f"{label}.mutants must be a list of mutant records"]
    seen: set[int] = set()
    for idx, entry in enumerate(mutants):
        tag = f"{label}.mutants[{idx}]"
        if not isinstance(entry, dict):
            errs.append(f"{tag} must be a dict")
            continue
        mid = entry.get("id")
        if not ev.is_exact_int(mid):
            errs.append(f"{tag}.id must be an exact int, got {mid!r}")
            continue
        if mid in seen:
            errs.append(f"{label} duplicate mutant id={mid}")
            continue
        seen.add(mid)
        if mid not in required_ids:
            errs.append(f"{label} unexpected mutant id={mid} (not in required set)")
            continue
        expected_name = required_ids[mid]
        mname = entry.get("name")
        if not ev.is_nonempty_str(mname) or mname != expected_name:
            errs.append(f"{tag} id={mid} name={mname!r} != {expected_name!r}")
        if not ev.is_exact_bool(entry.get("killed")) or entry["killed"] is not True:
            errs.append(f"{label} mutant id={mid} ({expected_name}) not killed: {entry.get('killed')!r}")
        if not ev.is_exact_bool(entry.get("control_ok")) or entry["control_ok"] is not True:
            errs.append(f"{label} mutant id={mid} ({expected_name}) control_ok != True: {entry.get('control_ok')!r}")
        compared = entry.get("compared")
        if not ev.is_exact_int(compared) or compared <= 0:
            errs.append(f"{label} mutant id={mid} ({expected_name}) compared={compared!r} <= 0")
        mismatches = entry.get("mismatches")
        if not ev.is_exact_int(mismatches) or mismatches <= 0:
            errs.append(f"{label} mutant id={mid} ({expected_name}) mismatches={mismatches!r} <= 0")

    missing = sorted(set(required_ids.keys()) - seen)
    if missing:
        missing_desc = ", ".join(f"{m}:{required_ids[m]}" for m in missing)
        errs.append(f"{label} missing required mutant IDs ({len(missing)}/{len(required_ids)}): {missing_desc}")
    return errs


def score_g1(doc: dict[str, Any]) -> tuple[bool, list[str]]:
    """Score G1 (Mode 1 Strict): zero partial-section / caller-denominator false PASS.

    Requires:
      - oracle_commit == 'bbd80445', mode == 'strict', explicit_opt_in == False
      - top-level bit_diffs == max_ulp == non_finite == 0
      - standalone_memnl4 covering IQUAD 51, 52, 53 (bins_compared > 0, 0 diffs)
      - integrated_s2 & integrated_m1pos covering IQUAD 51, 52, 53 across ac2, compda, accuracy_log
      - shadow: shadow_bins_checked > 0, shadow_mismatch == 0, points_hoisted > 0
      - permutation_proof: >= 3 distinct seeds, bins_compared > 0, 0 diffs
      - refusals: kreptx_nonzero, iq_search_nonzero, external_xnl4v5_cfg, invalid_swg_xnl_mode
      - mutants: all 21 enumerated strict mutant IDs (1..14 + 101..104, 106..108) killed with control_ok, compared>0, mismatches>0
    """
    errs: list[str] = []
    if not isinstance(doc, dict):
        return False, ["g1 payload must be a dict"]

    if doc.get("oracle_commit") != PINNED_ORACLE_COMMIT:
        errs.append(f"g1 oracle_commit must be {PINNED_ORACLE_COMMIT!r}, got {doc.get('oracle_commit')!r}")

    if doc.get("mode") != "strict":
        errs.append(f"g1 requires mode=='strict', got {doc.get('mode')!r}")

    if not ev.is_exact_bool(doc.get("explicit_opt_in")) or doc.get("explicit_opt_in") is not False:
        errs.append(f"g1 requires explicit_opt_in==False, got {doc.get('explicit_opt_in')!r}")

    for req in ("bit_diffs", "max_ulp", "non_finite"):
        v = doc.get(req)
        if not ev.is_exact_int(v):
            errs.append(f"g1 missing or non-int field: {req}")
        elif v != 0:
            errs.append(f"g1 {req}={v} != 0")

    # Standalone raw MEMNL4 across IQUAD=51, 52, 53
    standalone = doc.get("standalone_memnl4")
    if not isinstance(standalone, dict):
        errs.append("g1 missing standalone_memnl4 dict")
    else:
        for iq in REQUIRED_IQUADS:
            if iq not in standalone:
                errs.append(f"g1 standalone_memnl4 missing IQUAD={iq}")
            else:
                errs.extend(_check_zero_diff_record(standalone[iq], f"g1.standalone_memnl4[{iq}]", "bins_compared"))

    # Integrated S2 and M1-POS across IQUAD=51, 52, 53 and observables (ac2, compda, accuracy_log)
    for path_key in ("integrated_s2", "integrated_m1pos"):
        section = doc.get(path_key)
        if not isinstance(section, dict):
            errs.append(f"g1 missing {path_key} dict")
            continue
        for iq in REQUIRED_IQUADS:
            iq_rec = section.get(iq)
            if not isinstance(iq_rec, dict):
                errs.append(f"g1 {path_key} missing IQUAD={iq} dict")
                continue
            for obs in REQUIRED_INTEGRATED_OBS:
                if obs not in iq_rec:
                    errs.append(f"g1 {path_key}[{iq}] missing {obs}")
                else:
                    errs.extend(_check_zero_diff_record(iq_rec[obs], f"g1.{path_key}[{iq}].{obs}", "compared"))

    # Shadow hoist proof: positive coverage + 0 mismatch
    shadow = doc.get("shadow")
    if not isinstance(shadow, dict):
        errs.append("g1 missing shadow dict")
    else:
        checked = shadow.get("shadow_bins_checked")
        mm = shadow.get("shadow_mismatch")
        pts = shadow.get("points_hoisted")
        if not ev.is_exact_int(checked) or checked <= 0:
            errs.append(f"g1 shadow.shadow_bins_checked must be int > 0, got {checked!r}")
        if not ev.is_exact_int(mm) or mm != 0:
            errs.append(f"g1 shadow.shadow_mismatch must be 0, got {mm!r}")
        if not ev.is_exact_int(pts) or pts <= 0:
            errs.append(f"g1 shadow.points_hoisted must be int > 0, got {pts!r}")

    # 3-seed point-order permutation proof
    perm = doc.get("permutation_proof")
    if not isinstance(perm, dict):
        errs.append("g1 missing permutation_proof dict")
    else:
        seeds = perm.get("seeds")
        if not isinstance(seeds, list) or not all(ev.is_exact_int(s) for s in seeds) or len(set(seeds)) < 3:
            errs.append(f"g1 permutation_proof.seeds must have >= 3 distinct ints, got {seeds!r}")
        errs.extend(_check_zero_diff_record(perm, "g1.permutation_proof", "bins_compared"))

    # Refusal matrix (KREPTX!=0, iq_search!=0, xnl4v5.cfg, invalid SWG_XNL_MODE)
    refusals = doc.get("refusals")
    if not isinstance(refusals, dict):
        errs.append("g1 missing refusals dict")
    else:
        for rkey in REQUIRED_REFUSALS:
            rrec = refusals.get(rkey)
            if not isinstance(rrec, dict):
                errs.append(f"g1 refusals missing {rkey} dict")
                continue
            if not ev.is_exact_bool(rrec.get("refused")) or rrec["refused"] is not True:
                errs.append(f"g1 refusals.{rkey}.refused must be True, got {rrec.get('refused')!r}")
            if not ev.is_exact_bool(rrec.get("writes_blocked")) or rrec["writes_blocked"] is not True:
                errs.append(f"g1 refusals.{rkey}.writes_blocked must be True, got {rrec.get('writes_blocked')!r}")

    # All 21 enumerated strict mutants (1..14 legacy + 101..104, 106..108 crown)
    errs.extend(_check_mutants(doc.get("mutants"), REQUIRED_G1_MUTANT_IDS, "g1"))

    # Complete Lane-B S2 coverage (>=10 decks), hosted M1-POS verification, full B=8 ICOND=4, R1 overlap oracle,
    # and strict 2-Ring-only telemetry (NEVER accepting Pull-P fallback as 2-Ring ran!).
    lb_s2 = doc.get("lane_b_s2_decks_verified")
    if not ev.is_exact_int(lb_s2) or lb_s2 < 10:
        errs.append(f"g1 lane_b_s2_decks_verified={lb_s2!r} < 10")
    hm1 = doc.get("hosted_m1pos_verified")
    if not ev.is_exact_bool(hm1) or hm1 is not True:
        errs.append(f"g1 hosted_m1pos_verified must be True, got {hm1!r}")
    h_iqs = doc.get("hosted_rel_strict_m1pos_iquads")
    if (
        not isinstance(h_iqs, list)
        or not all(ev.is_nonempty_str(x) for x in h_iqs)
        or tuple(sorted(h_iqs)) != REQUIRED_IQUADS
        or len(h_iqs) != len(REQUIRED_IQUADS)
    ):
        errs.append(
            f"g1 hosted_rel_strict_m1pos_iquads must be exact {list(REQUIRED_IQUADS)}, got {h_iqs!r}"
        )
    ic4_b = doc.get("m1pos_icond4_batch")
    if not ev.is_exact_int(ic4_b) or ic4_b != 8:
        errs.append(f"g1 m1pos_icond4_batch must be 8, got {ic4_b!r}")
    b_slots = doc.get("m1pos_batch_oracle_slots_verified")
    if not ev.is_exact_int(b_slots) or b_slots < 16:
        errs.append(f"g1 m1pos_batch_oracle_slots_verified={b_slots!r} < 16 (every active slot in B=4/4/4/8 must match pristine bbd80445)")
    reg_d = doc.get("cpu_vs_cuda_regression_diffs")
    if not ev.is_exact_int(reg_d) or reg_d != 0:
        errs.append(f"g1 cpu_vs_cuda_regression_diffs={reg_d!r} != 0")
    r1_ov = doc.get("r1_overlap_oracle_verified")
    if not ev.is_exact_bool(r1_ov) or r1_ov is not True:
        errs.append(f"g1 r1_overlap_oracle_verified must be True, got {r1_ov!r}")
    tel = doc.get("two_ring_telemetry")
    if not isinstance(tel, dict):
        errs.append("g1 missing two_ring_telemetry dict")
    else:
        for tkey in ("s2_2ring_ran", "m1pos_2ring_ran", "hosted_m1pos_2ring_ran"):
            if not ev.is_exact_bool(tel.get(tkey)) or tel[tkey] is not True:
                errs.append(f"g1 two_ring_telemetry.{tkey} must be True, got {tel.get(tkey)!r}")
        if not ev.is_exact_bool(tel.get("pullp_fallback_used")) or tel["pullp_fallback_used"] is not False:
            errs.append(
                f"g1 two_ring_telemetry.pullp_fallback_used must be False (Pull-P cannot masquerade as 2-Ring), got {tel.get('pullp_fallback_used')!r}"
            )

    return len(errs) == 0, errs


def score_g2(doc: dict[str, Any], tols: dict[str, float] | None = None) -> tuple[bool, list[str]]:
    """Score G2 (Mode 2 Fast vs Mode 1): explicit opt-in, fidelity tolerances, real-counter 0 bathy rebuilds,
    unconditional Mode-1 E/P/N conservation references (no undocumented 1e-6 floor), and mutant 105 killed.
    """
    errs: list[str] = []
    if not isinstance(doc, dict):
        return False, ["g2 payload must be a dict"]
    t = tols if tols is not None else load_g2_tolerances()

    # Silent Mode-2 activation is ALWAYS a Class-A FAIL!
    if doc.get("mode") != "fast" or not ev.is_exact_bool(doc.get("explicit_opt_in")) or doc.get("explicit_opt_in") is not True:
        errs.append(
            f"g2 silent/invalid Mode-2 activation: mode={doc.get('mode')!r}, explicit_opt_in={doc.get('explicit_opt_in')!r}"
        )

    regime = doc.get("regime")
    if regime not in ("deep", "finite"):
        errs.append(f"g2 missing or unknown regime {regime!r}")

    def _num(key: str) -> float | None:
        v = doc.get(key)
        if not ev.is_exact_num(v):
            errs.append(f"g2 missing or non-numeric field: {key}")
            return None
        fv = float(v)
        if not math.isfinite(fv) or fv < 0.0:
            errs.append(f"g2 non-finite or negative field: {key}={v!r}")
            return None
        return fv

    l2 = _num("snl_l2_rel")
    linf = _num("snl_linf_rel")
    hs = _num("hs_rel")
    tm01 = _num("tm01_rel")
    ddir = _num("dir_deg")
    dspr = _num("dspr_deg")
    lag_r = _num("lag_iter_ratio")

    # Bathymetry rebuild counter must be verified by a real counter across >0 updates
    rebuilds = doc.get("bathy_rebuilds")
    if not ev.is_exact_int(rebuilds) or rebuilds < 0:
        errs.append(f"g2 bathy_rebuilds must be non-negative int, got {rebuilds!r}")
    elif float(rebuilds) > t["bathy_rebuilds_max"]:
        errs.append(f"g2 bathy_rebuilds={rebuilds} > {t['bathy_rebuilds_max']}")

    if not ev.is_exact_bool(doc.get("bathy_rebuild_counter_verified")) or doc.get("bathy_rebuild_counter_verified") is not True:
        errs.append("g2 bathy_rebuild_counter_verified must be True (real counter required, not hardcoded zero)")
    updates_tested = doc.get("bathy_updates_tested")
    if not ev.is_exact_int(updates_tested) or updates_tested <= 0:
        errs.append(f"g2 bathy_updates_tested must be int > 0, got {updates_tested!r}")

    if regime in ("deep", "finite"):
        l2_lim = t["deep_snl_l2_rel_max"] if regime == "deep" else t["finite_snl_l2_rel_max"]
        linf_lim = t["deep_snl_linf_rel_max"] if regime == "deep" else t["finite_snl_linf_rel_max"]
        if l2 is not None and l2 > l2_lim:
            errs.append(f"g2 snl_l2_rel={l2:.6g} > {l2_lim}")
        if linf is not None and linf > linf_lim:
            errs.append(f"g2 snl_linf_rel={linf:.6g} > {linf_lim}")
    if hs is not None and hs > t["hs_rel_max"]:
        errs.append(f"g2 hs_rel={hs:.6g} > {t['hs_rel_max']}")
    if tm01 is not None and tm01 > t["tm01_rel_max"]:
        errs.append(f"g2 tm01_rel={tm01:.6g} > {t['tm01_rel_max']}")
    if ddir is not None and ddir > t["dir_deg_max"]:
        errs.append(f"g2 dir_deg={ddir:.6g} > {t['dir_deg_max']}")
    if dspr is not None and dspr > t["dspr_deg_max"]:
        errs.append(f"g2 dspr_deg={dspr:.6g} > {t['dspr_deg_max']}")
    if lag_r is not None and lag_r > t["lag_iter_ratio_max"]:
        errs.append(f"g2 lag_iter_ratio={lag_r:.6g} > {t['lag_iter_ratio_max']}")

    # Mandatory mutant 105 (kXnlCrownMutSilentFast) killed
    errs.extend(_check_mutants(doc.get("mutants"), REQUIRED_G2_MUTANT_IDS, "g2"))

    # Conservation checks (pre-tail native residuals): Mode-1 references UNCONDITIONALLY required,
    # and NO undocumented 1e-6 floor on E/P or finite-depth N ratios!
    cons = doc.get("conservation_pre_tail")
    ref_cons = doc.get("mode1_conservation_pre_tail")
    cons_ok = True
    if not isinstance(cons, dict):
        errs.append("g2 missing conservation_pre_tail dict")
        cons_ok = False
    if not isinstance(ref_cons, dict):
        errs.append("g2 missing mode1_conservation_pre_tail dict")
        cons_ok = False

    if cons_ok:
        for k in ("r_N", "r_E", "r_Px", "r_Py"):
            if not ev.is_exact_num(cons.get(k)) or not math.isfinite(float(cons[k])) or float(cons[k]) < 0.0:
                errs.append(f"g2 conservation_pre_tail missing/invalid {k}")
                cons_ok = False
            if not ev.is_exact_num(ref_cons.get(k)) or not math.isfinite(float(ref_cons[k])) or float(ref_cons[k]) < 0.0:
                errs.append(f"g2 mode1_conservation_pre_tail missing/invalid {k}")
                cons_ok = False

    if cons_ok and regime in ("deep", "finite"):
        rn = float(cons["r_N"])
        re_ = float(cons["r_E"])
        rpx = float(cons["r_Px"])
        rpy = float(cons["r_Py"])

        ref_rn = float(ref_cons["r_N"])
        ref_re = float(ref_cons["r_E"])
        ref_rpx = float(ref_cons["r_Px"])
        ref_rpy = float(ref_cons["r_Py"])

        if regime == "deep":
            if rn > t["deep_pretail_action_res_max"]:
                errs.append(f"g2 deep pre-tail r_N={rn:.3e} > {t['deep_pretail_action_res_max']:.3e}")
        else:
            lim_n = ref_rn * t["finite_pretail_action_ratio_max"]
            if rn > lim_n:
                errs.append(f"g2 finite pre-tail r_N={rn:.3e} > {lim_n:.3e} ({t['finite_pretail_action_ratio_max']}x Mode-1)")

        lim_e = ref_re * t["pretail_energy_ratio_max"]
        if re_ > lim_e:
            errs.append(f"g2 pre-tail r_E={re_:.3e} > {lim_e:.3e} ({t['pretail_energy_ratio_max']}x Mode-1)")

        lim_px = ref_rpx * t["pretail_momentum_ratio_max"]
        if rpx > lim_px:
            errs.append(f"g2 pre-tail r_Px={rpx:.3e} > {lim_px:.3e} ({t['pretail_momentum_ratio_max']}x Mode-1)")

        lim_py = ref_rpy * t["pretail_momentum_ratio_max"]
        if rpy > lim_py:
            errs.append(f"g2 pre-tail r_Py={rpy:.3e} > {lim_py:.3e} ({t['pretail_momentum_ratio_max']}x Mode-1)")

    return len(errs) == 0, errs


def score_g3(
    doc: dict[str, Any],
    limits: dict[str, float] | None = None,
    require_mode2: bool = False,
    enforce_stretch: bool = False,
    git_head: str | None = None,
) -> tuple[bool, list[str]]:
    """Score G3 (Speed, Memory, Registers/Spills, Sanitizers, M1-POS IQUAD=0/2 Non-Regression).

    When require_mode2=False, evaluates Mode-1 strict G3 independently of Mode 2.
    When require_mode2=True, additionally requires mode2_speedup_vs_mode1 >= 3.0x.
    When enforce_stretch=True, additionally enforces stretch targets (<= 80 us/pt & >= 300x gfortran).
    """
    errs: list[str] = []
    if not isinstance(doc, dict):
        return False, ["g3 payload must be a dict"]
    lim = limits if limits is not None else DEFAULT_G3_LIMITS

    n_trials = doc.get("n_paired_trials")
    if not ev.is_exact_int(n_trials) or n_trials < int(lim["min_paired_trials"]):
        errs.append(f"g3 n_paired_trials={n_trials} < {int(lim['min_paired_trials'])}")

    def _check_le(key: str, max_v: float, positive: bool = False) -> None:
        v = doc.get(key)
        if not ev.is_exact_num(v) or not math.isfinite(float(v)):
            errs.append(f"g3 missing/invalid {key}")
            return
        fv = float(v)
        if positive and fv <= 0.0:
            errs.append(f"g3 {key}={fv} must be > 0")
            return
        if not positive and fv < 0.0:
            errs.append(f"g3 {key}={fv} must be >= 0")
            return
        if fv > max_v:
            errs.append(f"g3 {key}={fv} > {max_v}")

    def _check_ge(key: str, min_v: float) -> None:
        v = doc.get(key)
        if not ev.is_exact_num(v) or not math.isfinite(float(v)):
            errs.append(f"g3 missing/invalid {key}")
            return
        fv = float(v)
        if fv < min_v:
            errs.append(f"g3 {key}={fv} < {min_v}")

    # Mode-1 speed thresholds (ADR committed always mandatory; optional lane stretch <=80 us/pt & >=300x)
    _check_le("mode1_us_per_pt", lim["mode1_committed_us_per_pt"], positive=True)
    _check_ge("mode1_speedup_vs_gfortran", lim["mode1_committed_speedup_gfortran"])
    if enforce_stretch:
        _check_le("mode1_us_per_pt", lim["mode1_stretch_us_per_pt"], positive=True)
        _check_ge("mode1_speedup_vs_gfortran", lim["mode1_stretch_speedup_gfortran"])
    _check_ge("mode1_speedup_vs_legacy_cuda", lim["mode1_speedup_legacy_cuda_min"])
    _check_ge("mode1_speedup_vs_legacy_s2", lim["mode1_speedup_legacy_s2_min"])

    # Optional Mode-2 speed threshold (enforced in full / Mode-2 mode)
    if require_mode2:
        _check_ge("mode2_speedup_vs_mode1", lim["mode2_speedup_mode1_committed"])

    # Memory, registers, spills, SMEM, allocs, sanitizers (both sm_61 & sm_120 across all 6 TUs incl. Fast)
    _check_le("global_pair_scratch_bytes_per_pt", lim["global_pair_scratch_bytes_per_pt_max"])
    _check_le("regs_sm61", lim["regs_max"], positive=True)
    _check_le("regs_sm120", lim["regs_max"], positive=True)
    _check_le("tworing_regs_sm61", lim["regs_max"], positive=True)
    _check_le("tworing_regs_sm120", lim["regs_max"], positive=True)
    _check_le("spills_sm61", lim["spills_max"])
    _check_le("spills_sm120", lim["spills_max"])
    _check_le("lmem_bytes_sm61", lim["lmem_bytes_max"])
    _check_le("lmem_bytes_sm120", lim["lmem_bytes_max"])
    _check_le("smem_bytes", lim["smem_bytes_max"], positive=True)
    _check_le("loop_allocs", lim["loop_allocs_max"])
    _check_le("sanitizer_memcheck_errors", 0.0)
    _check_le("sanitizer_racecheck_errors", 0.0)
    _check_le("sanitizer_synccheck_errors", 0.0)

    sm120_tus = doc.get("sm120_tus_verified")
    if not ev.is_exact_int(sm120_tus) or sm120_tus < 6:
        errs.append(f"g3 sm120_tus_verified={sm120_tus!r} < 6 (must include test_xnl_fast.cu)")
    sm120_fast = doc.get("sm120_fast_tu_verified")
    if not ev.is_exact_bool(sm120_fast) or sm120_fast is not True:
        errs.append(f"g3 sm120_fast_tu_verified must be True, got {sm120_fast!r}")

    # M1-POS IQUAD=0/2 non-regression control (Astra A9 & A11):
    #   - external_main baseline built from pinned detached commit (distinct 40-hex commit, file SHA & ELF .text SHA!)
    #   - idle preflight, IQUAD=0 verified with exact iquad0_bit_diffs == 0, 72/72 Haringvliet 0 diffs, <= +1% median
    #   - sm_61: nodia == 95 (<=96), dia <= 96, memnl4 <= 96
    #   - sm_120: nodia <= 123, dia <= 121, memnl4 <= 123 (matching main abfbc91 Blackwell ceilings, 0 spills)
    ctrl = doc.get("m1pos_iquad02_control")
    if not isinstance(ctrl, dict):
        errs.append("g3 missing m1pos_iquad02_control dict")
    else:
        exp_regs = int(lim["m1pos_iquad02_regs_expected"])
        exp_hv = int(lim["m1pos_iquad02_haringvliet_expected"])
        c_regs = ctrl.get("regs_sm61")
        if not ev.is_exact_int(c_regs) or c_regs != exp_regs:
            errs.append(f"g3 m1pos_iquad02_control.regs_sm61={c_regs!r} != {exp_regs}")
        for rkey, rmax in (
            ("nodia_regs_sm61", 96),
            ("dia_regs_sm61", 96),
            ("memnl4_regs_sm61", 96),
            ("nodia_regs_sm120", 123),
            ("dia_regs_sm120", 121),
            ("memnl4_regs_sm120", 123),
        ):
            rv = ctrl.get(rkey)
            if not ev.is_exact_int(rv) or rv <= 0 or rv > rmax:
                errs.append(f"g3 m1pos_iquad02_control.{rkey}={rv!r} not in 1..{rmax}")
        if ev.is_exact_int(ctrl.get("nodia_regs_sm61")) and ev.is_exact_int(c_regs) and ctrl["nodia_regs_sm61"] != c_regs:
            errs.append(f"g3 m1pos_iquad02_control.nodia_regs_sm61={ctrl['nodia_regs_sm61']} != regs_sm61={c_regs}")
        if ctrl.get("baseline_kind") != "external_main":
            errs.append(
                f"g3 m1pos_iquad02_control.baseline_kind={ctrl.get('baseline_kind')!r} != 'external_main' (self-timed control refused)"
            )
        b_commit = ctrl.get("baseline_commit")
        if not _is_hex_sha(b_commit, 40):
            errs.append(f"g3 m1pos_iquad02_control.baseline_commit invalid lowercase 40-hex SHA: {b_commit!r}")
        elif b_commit != PINNED_BASE_COMMIT:
            errs.append(
                f"g3 m1pos_iquad02_control.baseline_commit={b_commit!r} != pinned base {PINNED_BASE_COMMIT!r}"
            )
        elif git_head and b_commit == git_head:
            errs.append(f"g3 m1pos_iquad02_control.baseline_commit={b_commit!r} must differ from provenance.git_head")
        b_sha = ctrl.get("baseline_bench_sha256")
        c_sha = ctrl.get("candidate_bench_sha256")
        if not _is_hex_sha(b_sha, 64) or not _is_hex_sha(c_sha, 64):
            errs.append("g3 m1pos_iquad02_control missing/invalid 64-hex baseline_bench_sha256 or candidate_bench_sha256")
        elif b_sha == c_sha:
            errs.append(f"g3 m1pos_iquad02_control baseline_bench_sha256 == candidate_bench_sha256 ({b_sha})")
        b_txt = ctrl.get("baseline_text_sha256")
        c_txt = ctrl.get("candidate_text_sha256")
        if not _is_hex_sha(b_txt, 64) or not _is_hex_sha(c_txt, 64):
            errs.append("g3 m1pos_iquad02_control missing/invalid 64-hex baseline_text_sha256 or candidate_text_sha256")
        elif b_txt == c_txt:
            errs.append(f"g3 m1pos_iquad02_control baseline_text_sha256 == candidate_text_sha256 ({b_txt})")
        if not ev.is_exact_bool(ctrl.get("iquad0_verified")) or ctrl["iquad0_verified"] is not True:
            errs.append(f"g3 m1pos_iquad02_control.iquad0_verified must be True, got {ctrl.get('iquad0_verified')!r}")
        iq0_diffs = ctrl.get("iquad0_bit_diffs")
        if not ev.is_exact_int(iq0_diffs) or iq0_diffs != 0:
            errs.append(f"g3 m1pos_iquad02_control.iquad0_bit_diffs={iq0_diffs!r} != 0")
        if not ev.is_exact_bool(ctrl.get("gpu_idle_preflight")) or ctrl["gpu_idle_preflight"] is not True:
            errs.append(f"g3 m1pos_iquad02_control.gpu_idle_preflight must be True, got {ctrl.get('gpu_idle_preflight')!r}")
        hv_pass = ctrl.get("haringvliet_passed")
        hv_tot = ctrl.get("haringvliet_total")
        hv_diffs = ctrl.get("haringvliet_bit_diffs")
        if not ev.is_exact_int(hv_pass) or not ev.is_exact_int(hv_tot) or hv_tot != exp_hv or hv_pass != exp_hv:
            errs.append(f"g3 m1pos_iquad02_control Haringvliet={hv_pass!r}/{hv_tot!r} != {exp_hv}/{exp_hv}")
        if not ev.is_exact_int(hv_diffs) or hv_diffs != 0:
            errs.append(f"g3 m1pos_iquad02_control.haringvliet_bit_diffs={hv_diffs!r} != 0")
        reg_pct = ctrl.get("paired_median_regression_pct")
        if not ev.is_exact_num(reg_pct) or not math.isfinite(float(reg_pct)):
            errs.append(f"g3 m1pos_iquad02_control missing/invalid paired_median_regression_pct: {reg_pct!r}")
        elif float(reg_pct) > lim["m1pos_iquad02_regression_pct_max"]:
            errs.append(
                f"g3 m1pos_iquad02_control.paired_median_regression_pct={float(reg_pct):.4g}% > {lim['m1pos_iquad02_regression_pct_max']}%"
            )

    return len(errs) == 0, errs


def _check_provenance(doc: dict[str, Any], expect_git_head: str | None = None) -> tuple[bool, list[str]]:
    """Fail-closed provenance check (Astra A8 + Opus N1):
      - complete == True, dirty == False, gpu_idle == True, audit_release_ok == True
      - provenance.oracle_sha256 == PINNED_ORACLE_SHA256 (loaded from cmake/oracle_pin.txt)
      - exact 14 manifest hosted decks
      - valid 40-hex expect_git_head REQUIRED and equal to provenance.git_head
    """
    errs: list[str] = []
    if not ev.is_exact_bool(doc.get("complete")) or doc["complete"] is not True:
        errs.append(f"evidence complete must be True, got {doc.get('complete')!r}")
    prov = doc.get("provenance")
    if not isinstance(prov, dict):
        errs.append("missing required top-level section: provenance")
        return False, errs
    if not ev.is_exact_bool(prov.get("dirty")) or prov["dirty"] is not False:
        errs.append(f"provenance.dirty must be False, got {prov.get('dirty')!r}")
    if not ev.is_exact_bool(prov.get("gpu_idle")) or prov["gpu_idle"] is not True:
        errs.append(f"provenance.gpu_idle must be True, got {prov.get('gpu_idle')!r}")
    if not ev.is_exact_bool(prov.get("audit_release_ok")) or prov["audit_release_ok"] is not True:
        errs.append(f"provenance.audit_release_ok must be True, got {prov.get('audit_release_ok')!r}")
    osha = prov.get("oracle_sha256")
    if not _is_hex_sha(osha, 64) or osha != PINNED_ORACLE_SHA256:
        errs.append(f"provenance.oracle_sha256={osha!r} != pinned {PINNED_ORACLE_SHA256!r}")
    gh = prov.get("git_head")
    if not _is_hex_sha(gh, 40):
        errs.append(f"provenance.git_head invalid 40-hex SHA: {gh!r}")
    if not _is_hex_sha(expect_git_head, 40):
        errs.append(f"--expect-git-head is REQUIRED (valid 40-hex SHA), got {expect_git_head!r}")
    elif _is_hex_sha(gh, 40) and gh != expect_git_head:
        errs.append(f"provenance.git_head={gh!r} != expected {expect_git_head!r}")
    hosted = prov.get("hosted_14_decks_verified")
    if (
        not isinstance(hosted, list)
        or not all(ev.is_nonempty_str(x) for x in hosted)
        or len(hosted) != len(set(hosted))
        or tuple(sorted(hosted)) != REQUIRED_HOSTED_14_DECKS
    ):
        errs.append(
            f"provenance.hosted_14_decks_verified does not match exact 14 manifest decks (got {len(hosted) if isinstance(hosted, list) else type(hosted).__name__})"
        )
    return len(errs) == 0, errs


def score_crown_evidence(
    doc: Any,
    mode: str = "strict",
    expect_git_head: str | None = None,
    enforce_stretch: bool = False,
) -> dict[str, Any]:
    """Score combined ADR-0008 evidence JSON with strict provenance and Mode-1/Mode-2 separation.

    - mode == 'strict': REQUIRES provenance + 'g1' + 'g3' (require_mode2=False). Mode 2 may be omitted ('DEFERRED').
    - mode == 'full':   REQUIRES provenance + 'g1' + 'g2' + 'g3' (require_mode2=True).
    Never allows missing/partial/dirty/non-idle/forged sections to PASS.
    """
    if mode not in ("strict", "full"):
        raise ValueError(f"invalid scoring mode: {mode!r} (expected 'strict' or 'full')")

    results: dict[str, Any] = {
        "schema": "swg.xnl_crown_score.v2",
        "mode": mode,
        "enforce_stretch": enforce_stretch,
    }
    if not isinstance(doc, dict):
        results["status"] = "FAIL"
        results["strict_verdict"] = "FAIL"
        results["fast_verdict"] = "FAIL" if mode == "full" else "DEFERRED"
        results["stretch_achieved"] = False
        results["error"] = "top-level evidence JSON must be an object"
        return results

    prov_ok, prov_errs = _check_provenance(doc, expect_git_head=expect_git_head)
    results["provenance"] = {"status": "PASS" if prov_ok else "FAIL", "errors": prov_errs}
    doc_git_head = doc["provenance"].get("git_head") if isinstance(doc.get("provenance"), dict) else None

    # Mode-1 strict G1 + G3 (always required)
    if "g1" in doc:
        ok1, e1 = score_g1(doc["g1"])
    else:
        ok1, e1 = False, ["missing required top-level section: g1"]
    results["g1"] = {"status": "PASS" if ok1 else "FAIL", "errors": e1}

    if "g3" in doc:
        ok3_strict, e3_strict = score_g3(
            doc["g3"], require_mode2=False, enforce_stretch=enforce_stretch, git_head=doc_git_head
        )
        g3_d = doc["g3"]
        stretch_ok = (
            isinstance(g3_d, dict)
            and ev.is_exact_num(g3_d.get("mode1_us_per_pt"))
            and ev.is_exact_num(g3_d.get("mode1_speedup_vs_gfortran"))
            and 0.0 < float(g3_d["mode1_us_per_pt"]) <= DEFAULT_G3_LIMITS["mode1_stretch_us_per_pt"]
            and float(g3_d["mode1_speedup_vs_gfortran"]) >= DEFAULT_G3_LIMITS["mode1_stretch_speedup_gfortran"]
        )
    else:
        ok3_strict, e3_strict = False, ["missing required top-level section: g3"]
        stretch_ok = False
    results["g3_strict"] = {"status": "PASS" if ok3_strict else "FAIL", "errors": e3_strict}
    results["stretch_achieved"] = stretch_ok

    strict_ok = prov_ok and ok1 and ok3_strict
    results["strict_verdict"] = "PASS" if strict_ok else "FAIL"

    # Mode-2 fast G2 + G3 (required only in 'full' mode)
    if mode == "full":
        if "g2" in doc:
            ok2, e2 = score_g2(doc["g2"])
        else:
            ok2, e2 = False, ["missing required top-level section: g2"]
        results["g2"] = {"status": "PASS" if ok2 else "FAIL", "errors": e2}

        if "g3" in doc:
            ok3_full, e3_full = score_g3(
                doc["g3"], require_mode2=True, enforce_stretch=enforce_stretch, git_head=doc_git_head
            )
        else:
            ok3_full, e3_full = False, ["missing required top-level section: g3"]
        results["g3_full"] = {"status": "PASS" if ok3_full else "FAIL", "errors": e3_full}

        fast_ok = ok2 and ok3_full
        results["fast_verdict"] = "PASS" if fast_ok else "FAIL"
        results["status"] = "PASS" if (strict_ok and fast_ok) else "FAIL"
    else:
        results["fast_verdict"] = "DEFERRED"
        results["status"] = "PASS" if strict_ok else "FAIL"

    return results


def _make_valid_mutants(id_map: dict[int, str]) -> list[dict[str, Any]]:
    return [
        {
            "id": mid,
            "name": mname,
            "killed": True,
            "control_ok": True,
            "compared": 1116,
            "mismatches": 42,
        }
        for mid, mname in sorted(id_map.items())
    ]


def _make_valid_g1_doc() -> dict[str, Any]:
    def _obs() -> dict[str, int]:
        return {"compared": 1116, "bit_diffs": 0, "max_ulp": 0, "non_finite": 0}

    return {
        "oracle_commit": PINNED_ORACLE_COMMIT,
        "mode": "strict",
        "explicit_opt_in": False,
        "bit_diffs": 0,
        "max_ulp": 0,
        "non_finite": 0,
        "standalone_memnl4": {
            iq: {"bins_compared": 1116, "bit_diffs": 0, "max_ulp": 0, "non_finite": 0}
            for iq in REQUIRED_IQUADS
        },
        "integrated_s2": {
            iq: {obs: _obs() for obs in REQUIRED_INTEGRATED_OBS}
            for iq in REQUIRED_IQUADS
        },
        "integrated_m1pos": {
            iq: {obs: _obs() for obs in REQUIRED_INTEGRATED_OBS}
            for iq in REQUIRED_IQUADS
        },
        "shadow": {
            "points_hoisted": 400,
            "shadow_bins_checked": 446400,
            "shadow_mismatch": 0,
        },
        "permutation_proof": {
            "seeds": [101, 202, 303],
            "bins_compared": 11160,
            "bit_diffs": 0,
            "max_ulp": 0,
            "non_finite": 0,
        },
        "refusals": {
            rkey: {"refused": True, "writes_blocked": True}
            for rkey in REQUIRED_REFUSALS
        },
        "mutants": _make_valid_mutants(REQUIRED_G1_MUTANT_IDS),
        "lane_b_s2_decks_verified": 10,
        "hosted_m1pos_verified": True,
        "hosted_rel_strict_m1pos_iquads": list(REQUIRED_IQUADS),
        "m1pos_icond4_batch": 8,
        "m1pos_batch_oracle_slots_verified": 16,
        "cpu_vs_cuda_regression_diffs": 0,
        "r1_overlap_oracle_verified": True,
        "two_ring_telemetry": {
            "s2_2ring_ran": True,
            "m1pos_2ring_ran": True,
            "hosted_m1pos_2ring_ran": True,
            "pullp_fallback_used": False,
        },
    }


def _make_valid_g2_doc() -> dict[str, Any]:
    return {
        "mode": "fast",
        "explicit_opt_in": True,
        "regime": "deep",
        "snl_l2_rel": 0.004,
        "snl_linf_rel": 0.011,
        "hs_rel": 0.001,
        "tm01_rel": 0.001,
        "dir_deg": 0.15,
        "dspr_deg": 0.20,
        "lag_iter_ratio": 1.0,
        "bathy_rebuilds": 0,
        "bathy_rebuild_counter_verified": True,
        "bathy_updates_tested": 5,
        "conservation_pre_tail": {"r_N": 2.0e-7, "r_E": 0.020, "r_Px": 0.015, "r_Py": 0.014},
        "mode1_conservation_pre_tail": {"r_N": 1.0e-7, "r_E": 0.020, "r_Px": 0.015, "r_Py": 0.014},
        "mutants": _make_valid_mutants(REQUIRED_G2_MUTANT_IDS),
    }


def _make_valid_g3_doc(include_mode2: bool = True) -> dict[str, Any]:
    doc: dict[str, Any] = {
        "n_paired_trials": 12,
        "mode1_us_per_pt": 36.5,
        "mode1_speedup_vs_gfortran": 1475.0,
        "mode1_speedup_vs_legacy_cuda": 21.0,
        "mode1_speedup_vs_legacy_s2": 39.5,
        "global_pair_scratch_bytes_per_pt": 0,
        "regs_sm61": 64,
        "regs_sm120": 64,
        "tworing_regs_sm61": 64,
        "tworing_regs_sm120": 64,
        "spills_sm61": 0,
        "spills_sm120": 0,
        "lmem_bytes_sm61": 0,
        "lmem_bytes_sm120": 0,
        "smem_bytes": 13792,
        "loop_allocs": 0,
        "sanitizer_memcheck_errors": 0,
        "sanitizer_racecheck_errors": 0,
        "sanitizer_synccheck_errors": 0,
        "sm120_tus_verified": 6,
        "sm120_fast_tu_verified": True,
        "m1pos_iquad02_control": {
            "regs_sm61": 95,
            "nodia_regs_sm61": 95,
            "dia_regs_sm61": 96,
            "memnl4_regs_sm61": 95,
            "nodia_regs_sm120": 123,
            "dia_regs_sm120": 121,
            "memnl4_regs_sm120": 123,
            "baseline_kind": "external_main",
            "baseline_commit": PINNED_BASE_COMMIT,
            "baseline_bench_sha256": "1" * 64,
            "candidate_bench_sha256": "2" * 64,
            "baseline_text_sha256": "a" * 64,
            "candidate_text_sha256": "b" * 64,
            "iquad0_verified": True,
            "iquad0_bit_diffs": 0,
            "gpu_idle_preflight": True,
            "haringvliet_passed": 72,
            "haringvliet_total": 72,
            "haringvliet_bit_diffs": 0,
            "paired_median_regression_pct": 0.25,
        },
    }
    if include_mode2:
        doc["mode2_speedup_vs_mode1"] = 4.2
    return doc


def _make_valid_envelope(
    g1: dict[str, Any], g3: dict[str, Any], g2: dict[str, Any] | None = None
) -> dict[str, Any]:
    doc: dict[str, Any] = {
        "complete": True,
        "provenance": {
            "git_head": "0123456789abcdef0123456789abcdef01234567",
            "dirty": False,
            "gpu_idle": True,
            "oracle_sha256": PINNED_ORACLE_SHA256,
            "audit_release_ok": True,
            "hosted_14_decks_verified": list(REQUIRED_HOSTED_14_DECKS),
        },
        "g1": g1,
        "g3": g3,
    }
    if g2 is not None:
        doc["g2"] = g2
    return doc


def run_selftest() -> int:
    """Fail-closed negative probes + positive controls for the independent ADR-0008 scorer."""
    failures: list[str] = []
    probes_run = 0

    def _expect(cond: bool, msg: str) -> None:
        nonlocal probes_run
        probes_run += 1
        if not cond:
            failures.append(msg)

    # Verify mutant enumeration invariant: 14 legacy + 7 strict + 1 fast = 22 disjoint IDs
    _expect(len(LEGACY_XNL_MUTANTS) == 14, f"expected 14 legacy mutants, got {len(LEGACY_XNL_MUTANTS)}")
    _expect(len(STRICT_CROWN_MUTANTS) == 7, f"expected 7 strict crown mutants, got {len(STRICT_CROWN_MUTANTS)}")
    _expect(len(REQUIRED_G1_MUTANT_IDS) == 21, f"expected 21 G1 mutants, got {len(REQUIRED_G1_MUTANT_IDS)}")
    _expect(len(REQUIRED_G2_MUTANT_IDS) == 1 and 105 in REQUIRED_G2_MUTANT_IDS, "mutant 105 must be owned by G2")
    _expect(len(ALL_ENUMERATED_MUTANT_IDS) == 22, f"expected 22 total mutants, got {len(ALL_ENUMERATED_MUTANT_IDS)}")

    # Probe 1: NaN/Inf JSON rejected by loads_strict
    for bad in ('{"a": NaN}', '{"a": Infinity}', '{"a": -Infinity}', '{"a": 1e309}'):
        try:
            ev.loads_strict(bad)
            _expect(False, f"probe_nan_inf: accepted {bad}")
        except ev.StrictJSONError:
            _expect(True, "")

    # Probe 2: Duplicate JSON key rejected by loads_strict
    try:
        ev.loads_strict('{"bit_diffs": 1, "bit_diffs": 0}')
        _expect(False, "probe_dup_key: accepted duplicate JSON key")
    except ev.StrictJSONError:
        _expect(True, "")

    # Probe 3: Positive controls (Mode-1 strict standalone without G2, and full G1+G2+G3)
    g1_ok_doc = _make_valid_g1_doc()
    ok, errs = score_g1(g1_ok_doc)
    _expect(ok and not errs, f"g1 positive control failed: {errs}")

    g2_ok_doc = _make_valid_g2_doc()
    ok, errs = score_g2(g2_ok_doc)
    _expect(ok and not errs, f"g2 positive control failed: {errs}")

    g3_strict_doc = _make_valid_g3_doc(include_mode2=False)
    ok, errs = score_g3(g3_strict_doc, require_mode2=False)
    _expect(ok and not errs, f"g3 strict positive control failed: {errs}")

    g3_full_doc = _make_valid_g3_doc(include_mode2=True)
    ok, errs = score_g3(g3_full_doc, require_mode2=True)
    _expect(ok and not errs, f"g3 full positive control failed: {errs}")

    strict_env = _make_valid_envelope(g1_ok_doc, g3_strict_doc)
    strict_res = score_crown_evidence(
        strict_env, mode="strict", expect_git_head=strict_env["provenance"]["git_head"], enforce_stretch=True
    )
    _expect(
        strict_res["status"] == "PASS"
        and strict_res["strict_verdict"] == "PASS"
        and strict_res["fast_verdict"] == "DEFERRED"
        and strict_res["stretch_achieved"] is True,
        f"strict standalone verdict failed: {strict_res}",
    )

    full_env = _make_valid_envelope(g1_ok_doc, g3_full_doc, g2_ok_doc)
    full_res = score_crown_evidence(
        full_env, mode="full", expect_git_head=full_env["provenance"]["git_head"], enforce_stretch=True
    )
    _expect(
        full_res["status"] == "PASS" and full_res["strict_verdict"] == "PASS" and full_res["fast_verdict"] == "PASS",
        f"full verdict failed: {full_res}",
    )

    # Probe 4: Dropping ANY ONE required G1 section FAILS CLOSED
    for section_key in (
        "oracle_commit",
        "mode",
        "explicit_opt_in",
        "bit_diffs",
        "standalone_memnl4",
        "integrated_s2",
        "integrated_m1pos",
        "shadow",
        "permutation_proof",
        "refusals",
        "mutants",
    ):
        bad_g1 = copy.deepcopy(g1_ok_doc)
        del bad_g1[section_key]
        ok, errs = score_g1(bad_g1)
        _expect(not ok and len(errs) > 0, f"g1 missing section {section_key!r} did not fail closed")

    # Probe 5: Dropping ONE IQUAD (53) in standalone, S2, or M1-POS FAILS CLOSED
    for path_key in ("standalone_memnl4", "integrated_s2", "integrated_m1pos"):
        bad_g1 = copy.deepcopy(g1_ok_doc)
        del bad_g1[path_key]["53"]
        ok, errs = score_g1(bad_g1)
        _expect(not ok, f"g1 missing IQUAD=53 in {path_key} did not fail closed")

    # Probe 6: 1-ULP diff in G1 FAILS CLOSED
    g1_1ulp = copy.deepcopy(g1_ok_doc)
    g1_1ulp["bit_diffs"] = 1
    g1_1ulp["max_ulp"] = 1
    ok, errs = score_g1(g1_1ulp)
    _expect(not ok and any("bit_diffs" in e for e in errs), f"1-ULP probe did not fail closed: {ok}, {errs}")

    # Probe 7: Dropping ONE mutant ID (20/21) or invalid mutant record FAILS CLOSED
    g1_20of21 = copy.deepcopy(g1_ok_doc)
    g1_20of21["mutants"] = [m for m in g1_20of21["mutants"] if m["id"] != 108]
    ok, errs = score_g1(g1_20of21)
    _expect(not ok and any("missing required mutant" in e for e in errs), f"20/21 mutant probe did not fail closed: {errs}")

    g1_1of1 = copy.deepcopy(g1_ok_doc)
    g1_1of1["mutants"] = [g1_ok_doc["mutants"][0]]
    ok, errs = score_g1(g1_1of1)
    _expect(not ok, "1/1 caller-denominator mutant probe did not fail closed")

    for mut_field, bad_val in (("killed", False), ("control_ok", False), ("compared", 0), ("mismatches", 0)):
        bad_g1 = copy.deepcopy(g1_ok_doc)
        bad_g1["mutants"][0][mut_field] = bad_val
        ok, errs = score_g1(bad_g1)
        _expect(not ok, f"g1 mutant bad {mut_field}={bad_val!r} did not fail closed")

    # Probe 8: shadow_bins_checked == 0 FAILS CLOSED
    g1_shadow0 = copy.deepcopy(g1_ok_doc)
    g1_shadow0["shadow"]["shadow_bins_checked"] = 0
    ok, errs = score_g1(g1_shadow0)
    _expect(not ok and any("shadow_bins_checked" in e for e in errs), f"shadow_bins_checked==0 did not fail closed: {errs}")

    # Probe 9: Silent Mode-2 activation FAILS CLOSED in G1 and G2
    g1_silent = copy.deepcopy(g1_ok_doc)
    g1_silent["mode"] = "fast"
    ok, errs = score_g1(g1_silent)
    _expect(not ok, "silent Mode-2 activation passed G1")

    g2_silent = copy.deepcopy(g2_ok_doc)
    g2_silent["explicit_opt_in"] = False
    ok, errs = score_g2(g2_silent)
    _expect(not ok and any("silent" in e for e in errs), f"silent Mode-2 probe did not fail closed in G2: {errs}")

    # Probe 10: G2 omitting mode1_conservation_pre_tail or E/P ref FAILS CLOSED
    g2_no_ref = copy.deepcopy(g2_ok_doc)
    del g2_no_ref["mode1_conservation_pre_tail"]
    ok, errs = score_g2(g2_no_ref)
    _expect(not ok and any("mode1_conservation_pre_tail" in e for e in errs), f"g2 missing mode1 ref did not fail closed: {errs}")

    for rk in ("r_E", "r_Px", "r_Py"):
        g2_drop_rk = copy.deepcopy(g2_ok_doc)
        del g2_drop_rk["mode1_conservation_pre_tail"][rk]
        ok, errs = score_g2(g2_drop_rk)
        _expect(not ok, f"g2 missing mode1_conservation_pre_tail.{rk} did not fail closed")

    # Probe 11: G2 NO undocumented 1e-6 floor on E/P ratio (2e-7 > 1.05 * 1e-7 MUST fail!)
    g2_tiny_ratio = copy.deepcopy(g2_ok_doc)
    g2_tiny_ratio["mode1_conservation_pre_tail"]["r_E"] = 1.0e-7
    g2_tiny_ratio["conservation_pre_tail"]["r_E"] = 2.0e-7
    ok, errs = score_g2(g2_tiny_ratio)
    _expect(not ok and any("r_E" in e for e in errs), f"g2 undocumented 1e-6 floor allowed 2x Mode-1 r_E: {errs}")

    # Probe 12: G2 mutant 105 missing or bathy_rebuild_counter_verified=False FAILS CLOSED
    g2_no_m105 = copy.deepcopy(g2_ok_doc)
    g2_no_m105["mutants"] = []
    ok, errs = score_g2(g2_no_m105)
    _expect(not ok and any("105" in e for e in errs), f"g2 missing mutant 105 did not fail closed: {errs}")

    g2_fake_bathy = copy.deepcopy(g2_ok_doc)
    g2_fake_bathy["bathy_rebuild_counter_verified"] = False
    ok, errs = score_g2(g2_fake_bathy)
    _expect(not ok and any("bathy_rebuild_counter_verified" in e for e in errs), "g2 unverified bathy_rebuilds did not fail closed")

    # Probe 13: G2 violated deep action conservation FAILS CLOSED
    g2_bad_cons = copy.deepcopy(g2_ok_doc)
    g2_bad_cons["conservation_pre_tail"]["r_N"] = 5.0e-5
    ok, errs = score_g2(g2_bad_cons)
    _expect(not ok and any("r_N" in e for e in errs), f"bad-conservation probe did not fail closed: {errs}")

    # Probe 14: G3 missing/failing 5x legacy CUDA, 20x legacy S2, 3x Mode 2, 95-reg, 72/72 Haringvliet, +1% median, spills
    for drop_k in ("mode1_speedup_vs_legacy_cuda", "mode1_speedup_vs_legacy_s2", "m1pos_iquad02_control"):
        bad_g3 = copy.deepcopy(g3_strict_doc)
        del bad_g3[drop_k]
        ok, errs = score_g3(bad_g3, require_mode2=False)
        _expect(not ok, f"g3 missing {drop_k} did not fail closed")

    bad_g3_5x = copy.deepcopy(g3_strict_doc)
    bad_g3_5x["mode1_speedup_vs_legacy_cuda"] = 4.9
    ok, _ = score_g3(bad_g3_5x, require_mode2=False)
    _expect(not ok, "g3 <5x legacy CUDA did not fail closed")

    bad_g3_20x = copy.deepcopy(g3_strict_doc)
    bad_g3_20x["mode1_speedup_vs_legacy_s2"] = 19.9
    ok, _ = score_g3(bad_g3_20x, require_mode2=False)
    _expect(not ok, "g3 <20x legacy S2 did not fail closed")

    bad_g3_95 = copy.deepcopy(g3_strict_doc)
    bad_g3_95["m1pos_iquad02_control"]["regs_sm61"] = 96
    ok, _ = score_g3(bad_g3_95, require_mode2=False)
    _expect(not ok, "g3 M1-POS 96 regs (!=95) did not fail closed")

    bad_g3_hv = copy.deepcopy(g3_strict_doc)
    bad_g3_hv["m1pos_iquad02_control"]["haringvliet_passed"] = 71
    ok, _ = score_g3(bad_g3_hv, require_mode2=False)
    _expect(not ok, "g3 Haringvliet 71/72 did not fail closed")

    bad_g3_pct = copy.deepcopy(g3_strict_doc)
    bad_g3_pct["m1pos_iquad02_control"]["paired_median_regression_pct"] = 1.05
    ok, _ = score_g3(bad_g3_pct, require_mode2=False)
    _expect(not ok, "g3 M1-POS +1.05% (>+1%) did not fail closed")

    bad_g3_spill = copy.deepcopy(g3_strict_doc)
    bad_g3_spill["spills_sm120"] = 4
    ok, errs = score_g3(bad_g3_spill, require_mode2=False)
    _expect(not ok and any("spills_sm120" in e for e in errs), f"sm120 spill probe did not fail closed: {errs}")

    # Full mode requires >=3x Mode 2 speedup
    ok, _ = score_g3(g3_strict_doc, require_mode2=True)
    _expect(not ok, "g3 full mode missing mode2_speedup_vs_mode1 did not fail closed")

    bad_g3_m2 = copy.deepcopy(g3_full_doc)
    bad_g3_m2["mode2_speedup_vs_mode1"] = 2.9
    ok, _ = score_g3(bad_g3_m2, require_mode2=True)
    _expect(not ok, "g3 full mode <3x mode2_speedup_vs_mode1 did not fail closed")

    # Probe 15: Partial top-level sections & forged provenance FAIL CLOSED (Opus A1/N1 / Astra A8/A9/A11)
    valid_head = strict_env["provenance"]["git_head"]
    _expect(
        score_crown_evidence(_make_valid_envelope(g1_ok_doc, g3_strict_doc), mode="strict", expect_git_head=valid_head)["status"] == "PASS",
        "base strict env failed",
    )
    # Opus N1: missing --expect-git-head MUST FAIL CLOSED in strict and full modes!
    _expect(
        score_crown_evidence(_make_valid_envelope(g1_ok_doc, g3_strict_doc), mode="strict", expect_git_head=None)["status"] == "FAIL",
        "strict mode accepted missing expect_git_head",
    )
    _expect(
        score_crown_evidence(_make_valid_envelope(g1_ok_doc, g3_full_doc, g2_ok_doc), mode="full", expect_git_head="")["status"] == "FAIL",
        "full mode accepted empty expect_git_head",
    )
    _expect(
        score_crown_evidence({"complete": True, "provenance": strict_env["provenance"], "g1": g1_ok_doc}, mode="strict", expect_git_head=valid_head)["status"] == "FAIL",
        "strict mode accepted missing g3",
    )
    _expect(
        score_crown_evidence({"complete": True, "provenance": strict_env["provenance"], "g3": g3_strict_doc}, mode="strict", expect_git_head=valid_head)["status"] == "FAIL",
        "strict mode accepted missing g1",
    )
    _expect(
        score_crown_evidence(_make_valid_envelope(g1_ok_doc, g3_full_doc), mode="full", expect_git_head=valid_head)["status"] == "FAIL",
        "full mode accepted missing g2",
    )
    _expect(score_crown_evidence({}, mode="strict", expect_git_head=valid_head)["status"] == "FAIL", "strict mode accepted empty doc")

    # Probe 15b: Provenance forgery probes (dirty, gpu_idle, complete, oracle_sha256, git_head, audit_release_ok, missing hosted deck)
    for tag, mut_fn in (
        ("dirty=true", lambda d: d["provenance"].__setitem__("dirty", True)),
        ("gpu_idle=false", lambda d: d["provenance"].__setitem__("gpu_idle", False)),
        ("complete=false", lambda d: d.__setitem__("complete", False)),
        ("audit_release_ok=false", lambda d: d["provenance"].__setitem__("audit_release_ok", False)),
        ("oracle_sha256_zeros", lambda d: d["provenance"].__setitem__("oracle_sha256", "0" * 64)),
        ("oracle_sha256_missing", lambda d: d["provenance"].pop("oracle_sha256")),
        ("missing_provenance", lambda d: d.pop("provenance")),
        ("missing_hosted_deck", lambda d: d["provenance"]["hosted_14_decks_verified"].pop()),
        ("empty_hosted_decks", lambda d: d["provenance"].__setitem__("hosted_14_decks_verified", [])),
    ):
        forged = copy.deepcopy(strict_env)
        mut_fn(forged)
        r_f = score_crown_evidence(forged, mode="strict", expect_git_head=valid_head)
        _expect(r_f["status"] == "FAIL", f"provenance forgery {tag} was not rejected")

    forged_sha = copy.deepcopy(strict_env)
    forged_sha["provenance"]["git_head"] = "deadbeef"
    _expect(
        score_crown_evidence(forged_sha, mode="strict", expect_git_head=valid_head)["status"] == "FAIL",
        "git_head=deadbeef mismatch vs --expect-git-head was not rejected",
    )

    # Probe 15c: Astra A9 & A11 probes — baseline/candidate SHA & .text SHA equality, baseline_commit == git_head,
    #            iquad0_bit_diffs=1, sm_61 & sm_120 register ceilings (200 regs), stretch miss, sm120 fast TU
    bad_g3_self = copy.deepcopy(g3_strict_doc)
    bad_g3_self["m1pos_iquad02_control"]["baseline_kind"] = "paired_control"
    _expect(not score_g3(bad_g3_self, require_mode2=False, git_head=valid_head)[0], "baseline_kind='paired_control' was not rejected")

    bad_g3_eq_sha = copy.deepcopy(g3_strict_doc)
    bad_g3_eq_sha["m1pos_iquad02_control"]["baseline_bench_sha256"] = bad_g3_eq_sha["m1pos_iquad02_control"]["candidate_bench_sha256"]
    _expect(not score_g3(bad_g3_eq_sha, require_mode2=False, git_head=valid_head)[0], "equal baseline/candidate bench SHA was not rejected")

    bad_g3_eq_txt = copy.deepcopy(g3_strict_doc)
    bad_g3_eq_txt["m1pos_iquad02_control"]["baseline_text_sha256"] = bad_g3_eq_txt["m1pos_iquad02_control"]["candidate_text_sha256"]
    _expect(not score_g3(bad_g3_eq_txt, require_mode2=False, git_head=valid_head)[0], "equal baseline/candidate .text SHA was not rejected")

    bad_g3_eq_commit = copy.deepcopy(g3_strict_doc)
    bad_g3_eq_commit["m1pos_iquad02_control"]["baseline_commit"] = valid_head
    _expect(not score_g3(bad_g3_eq_commit, require_mode2=False, git_head=valid_head)[0], "baseline_commit == git_head was not rejected")

    bad_g3_short_commit = copy.deepcopy(g3_strict_doc)
    bad_g3_short_commit["m1pos_iquad02_control"]["baseline_commit"] = "abfbc91"
    _expect(not score_g3(bad_g3_short_commit, require_mode2=False, git_head=valid_head)[0], "non-40-hex baseline_commit was not rejected")

    # Astra Pass-3 A9 probes: reject uppercase/noncanonical hex and any non-pinned baseline_commit
    bad_g3_unpinned_commit = copy.deepcopy(g3_strict_doc)
    bad_g3_unpinned_commit["m1pos_iquad02_control"]["baseline_commit"] = "5c6b01fa00000000000000000000000000000000"
    _expect(not score_g3(bad_g3_unpinned_commit, require_mode2=False, git_head=valid_head)[0], "unpinned 40-hex baseline_commit was not rejected")

    bad_g3_upper_txt = copy.deepcopy(g3_strict_doc)
    bad_g3_upper_txt["m1pos_iquad02_control"]["baseline_text_sha256"] = bad_g3_upper_txt["m1pos_iquad02_control"]["candidate_text_sha256"].upper()
    _expect(not score_g3(bad_g3_upper_txt, require_mode2=False, git_head=valid_head)[0], "uppercase baseline_text_sha256 == candidate was not rejected")

    bad_g3_upper_sha = copy.deepcopy(g3_strict_doc)
    bad_g3_upper_sha["m1pos_iquad02_control"]["baseline_bench_sha256"] = "A" * 64
    _expect(not score_g3(bad_g3_upper_sha, require_mode2=False, git_head=valid_head)[0], "uppercase baseline_bench_sha256 was not rejected")

    bad_g3_upper_commit = copy.deepcopy(g3_strict_doc)
    bad_g3_upper_commit["m1pos_iquad02_control"]["baseline_commit"] = PINNED_BASE_COMMIT.upper()
    _expect(not score_g3(bad_g3_upper_commit, require_mode2=False, git_head=valid_head)[0], "uppercase baseline_commit was not rejected")

    forged_upper_head = copy.deepcopy(strict_env)
    forged_upper_head["provenance"]["git_head"] = valid_head.upper()
    _expect(
        score_crown_evidence(forged_upper_head, mode="strict", expect_git_head=valid_head.upper())["status"] == "FAIL",
        "uppercase git_head was not rejected",
    )

    bad_g3_iq0 = copy.deepcopy(g3_strict_doc)
    bad_g3_iq0["m1pos_iquad02_control"]["iquad0_verified"] = False
    _expect(not score_g3(bad_g3_iq0, require_mode2=False, git_head=valid_head)[0], "iquad0_verified=False was not rejected")

    bad_g3_iq0_diff = copy.deepcopy(g3_strict_doc)
    bad_g3_iq0_diff["m1pos_iquad02_control"]["iquad0_bit_diffs"] = 1
    _expect(not score_g3(bad_g3_iq0_diff, require_mode2=False, git_head=valid_head)[0], "iquad0_bit_diffs=1 was not rejected")

    bad_g3_idle = copy.deepcopy(g3_strict_doc)
    bad_g3_idle["m1pos_iquad02_control"]["gpu_idle_preflight"] = False
    _expect(not score_g3(bad_g3_idle, require_mode2=False, git_head=valid_head)[0], "gpu_idle_preflight=False was not rejected")

    for rk, bad_v in (
        ("nodia_regs_sm61", 97),
        ("dia_regs_sm61", 200),
        ("memnl4_regs_sm61", 200),
        ("nodia_regs_sm120", 200),
        ("dia_regs_sm120", 200),
        ("memnl4_regs_sm120", 200),
        ("nodia_regs_sm120", 124),
        ("dia_regs_sm120", 122),
        ("memnl4_regs_sm120", 124),
    ):
        bad_r = copy.deepcopy(g3_strict_doc)
        bad_r["m1pos_iquad02_control"][rk] = bad_v
        _expect(not score_g3(bad_r, require_mode2=False, git_head=valid_head)[0], f"{rk}={bad_v} was not rejected")

    for tk in ("tworing_regs_sm61", "tworing_regs_sm120"):
        bad_t = copy.deepcopy(g3_strict_doc)
        bad_t[tk] = 65
        _expect(not score_g3(bad_t, require_mode2=False, git_head=valid_head)[0], f"{tk}=65 was not rejected")

    bad_g3_stretch = copy.deepcopy(g3_strict_doc)
    bad_g3_stretch["mode1_us_per_pt"] = 200.0
    bad_g3_stretch["mode1_speedup_vs_gfortran"] = 150.0
    _expect(score_g3(bad_g3_stretch, require_mode2=False, enforce_stretch=False)[0], "committed 200 us/pt 150x should pass ADR committed-only")
    _expect(not score_g3(bad_g3_stretch, require_mode2=False, enforce_stretch=True)[0], "200 us/pt 150x did not fail enforce_stretch")

    bad_g3_fast_tu = copy.deepcopy(g3_strict_doc)
    bad_g3_fast_tu["sm120_fast_tu_verified"] = False
    _expect(not score_g3(bad_g3_fast_tu, require_mode2=False)[0], "sm120_fast_tu_verified=False was not rejected")

    # Probe 15d: Lane-B S2 count, hosted M1-POS, B=8 ICOND=4, R1 overlap, Pull-P masquerading as 2-Ring
    for tag, mut_fn in (
        ("lane_b_s2=9", lambda g: g.__setitem__("lane_b_s2_decks_verified", 9)),
        ("hosted_m1pos=false", lambda g: g.__setitem__("hosted_m1pos_verified", False)),
        ("hosted_rel_strict_missing_53", lambda g: g.__setitem__("hosted_rel_strict_m1pos_iquads", ["51", "52"])),
        ("s2_only_release_refused=false", lambda g: g["refusals"]["s2_only_release_refused"].__setitem__("refused", False)),
        ("s2_only_release_wb=false", lambda g: g["refusals"]["s2_only_release_refused"].__setitem__("writes_blocked", False)),
        ("icond4_batch=4", lambda g: g.__setitem__("m1pos_icond4_batch", 4)),
        ("batch_oracle_slots=15", lambda g: g.__setitem__("m1pos_batch_oracle_slots_verified", 15)),
        ("cpu_vs_cuda_reg=1", lambda g: g.__setitem__("cpu_vs_cuda_regression_diffs", 1)),
        ("r1_overlap=false", lambda g: g.__setitem__("r1_overlap_oracle_verified", False)),
        ("pullp_as_2ring", lambda g: g["two_ring_telemetry"].__setitem__("pullp_fallback_used", True)),
        ("s2_2ring_false", lambda g: g["two_ring_telemetry"].__setitem__("s2_2ring_ran", False)),
        ("hosted_m1_2ring_false", lambda g: g["two_ring_telemetry"].__setitem__("hosted_m1pos_2ring_ran", False)),
    ):
        bad_g1 = copy.deepcopy(g1_ok_doc)
        mut_fn(bad_g1)
        _expect(not score_g1(bad_g1)[0], f"g1 probe {tag} was not rejected")

    # Probe 16: FP64 conservation exact antisymmetric cancellation test
    q_k = [0.1, 0.2]
    q_dk = [0.05, 0.10]
    q_sig = [1.0, 1.4]
    dir_rad = [0.0, math.pi]
    dtheta = math.pi
    xnl_anti = [
        [1.0 / (q_k[0] * q_dk[0]), 0.0],
        [0.0, -1.0 / (q_k[1] * q_dk[1])],
    ]
    c_res = compute_conservation_fp64(xnl_anti, q_k, q_dk, q_sig, dir_rad, dtheta)
    _expect(c_res["native_k_dk_dtheta"]["r_N"] < 1.0e-15, f"antisymmetric native r_N not ~0: {c_res}")
    _expect(c_res["swan_q_chkcons"]["r_N"] > 0.1, f"Q_CHKCONS should differ from native when k1 != k2: {c_res}")

    if failures:
        for f in failures:
            sys.stderr.write(f"[FAIL] selftest: {f}\n")
        return 1
    print(f"[PASS] score_xnl_crown --selftest: all {probes_run} fail-closed probes & positive controls verified")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Independent FP64 Conservation & Fidelity Scorer for ADR-0008.")
    ap.add_argument("--selftest", action="store_true", help="Run fail-closed negative probes and positive controls")
    ap.add_argument("--check-cons-bin", default="", help="Analyze binary dump from xnl_serial_bench_driver")
    ap.add_argument("--score-json", default="", help="Score a combined G1/G2/G3 evidence JSON file")
    ap.add_argument(
        "--mode",
        choices=("strict", "full"),
        default="strict",
        help="Scoring mode for --score-json: 'strict' (Mode-1 G1+G3) or 'full' (Mode-1 G1+G3 + Mode-2 G2+G3)",
    )
    ap.add_argument("--out-json", default="", help="Optional output JSON report path")
    ap.add_argument("--expect-git-head", default="", help="Exact git HEAD SHA required in provenance.git_head")
    ap.add_argument("--enforce-stretch", action="store_true", help="Enforce lane stretch targets (<=80 us/pt & >=300x)")
    args = ap.parse_args()

    if args.selftest:
        return run_selftest()

    if args.check_cons_bin:
        rep = analyze_serial_cons_dump(Path(args.check_cons_bin).resolve())
        if args.out_json:
            ev.atomic_dump_json(rep, Path(args.out_json).resolve(), indent=2)
        for mname, mdata in rep["modes"].items():
            nat = mdata["native_k_dk_dtheta"]
            chk = mdata["swan_q_chkcons"]
            print(
                f"[{rep['status']}] {mname}: native(r_N={nat['r_N']:.3e}, r_E={nat['r_E']:.3e}, "
                f"r_Px={nat['r_Px']:.3e}, r_Py={nat['r_Py']:.3e}) | "
                f"Q_CHKCONS(r_N={chk['r_N']:.3e}, diff_vs_fort={mdata['q_chkcons_max_rel_diff_vs_fortran']:.2e})"
            )
        return 0 if rep["status"] == "PASS" else 1

    if args.score_json:
        if not args.expect_git_head:
            sys.stderr.write(
                f"[FAIL] score_xnl_crown --mode {args.mode}: --expect-git-head is REQUIRED (valid 40-hex SHA)\n"
            )
            return 2
        doc = ev.load_strict(Path(args.score_json).resolve())
        results = score_crown_evidence(
            doc,
            mode=args.mode,
            expect_git_head=args.expect_git_head,
            enforce_stretch=args.enforce_stretch,
        )
        if args.out_json:
            ev.atomic_dump_json(results, Path(args.out_json).resolve(), indent=2)
        print(f"[{results['status']}] score_xnl_crown ({args.mode}): {results}")
        return 0 if results["status"] == "PASS" else 1

    ap.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
