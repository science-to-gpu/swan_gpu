#!/usr/bin/env python3
"""Pre-registered end-to-end gate for lane stage2-s2-structured (M-S2W1).

Runs (case-by-case stage -> verify -> delete so disk stays lean):
  1. Offline sm_61 & sm_120 cubin compile check (0 compiler warnings, 0 spills, 0 stack/lmem)
     + M1PosExec and non-owned path untouched check.
  2. ctest -R s2 on CPU and CUDA builds (smoke + direct-entry admission + A1/A2/A3/A4/A5/A7 proofs).
  3. End-to-end 0-bit-diff parity (CPU & CUDA sm_61 vs pinned serial SWAN 41.51 bbd80445 hotfile)
     across ALL 67 pinned structured oracle decks (47 tests/cases/ + 20 tests/s2/decks/ covering
     all 69 structured release-2-full options), verifying:
       - mandatory input/deck/oracle/hotfile SHA-256 hashes (zero optional fields)
       - exact expected capsule counts and multi-step AC2 -> AC1/AC2 handoff across all 5
         nonstationary chains (m3_nstat_bsbt_fullphys:3, m3_nstat_sordup_fullphys:4,
         m3_nstat_sl_fullphys:3, m5_setup_obst_sl:5, s2_nstat_janssen_hjlim:2)
       - 3-seed permuted-within-level DAG invariance on BOTH AC2 and COMPDA across 5 decks
       - runtime design §4.1 serial read-version audit (0 version/WAW/RAW/WAR mismatches)
       - live HJLIM clamp witness (limit_clamps_cpu == limit_clamps_cuda > 0) on s2_nstat_janssen_hjlim
  4. Live fail-closed refusal & negative controls (4/4):
       - WAVAGE > 0 (PROP GSE 3600 SEC)
       - OPTG = 5 unstructured
       - live XNL xnl4v5.cfg SEARCH 1 / SCREEN 1 (verified active in serial oracle, refused fail-closed)
       - CUDA_VISIBLE_DEVICES="" with --cuda-only (must return rc=2, cuda_ran_ok=false, pass=false)
  5. Strict live production-header perturbation controls (ALL 8 S2Mutant families 1..8 on test_s2_exec_val):
     assert rc == 1 (never 2), strict JSON via swg_evidence.load_strict with cpu_ran_ok is True,
     cuda_ran_ok is True, iters_cpu > 0, iters_cuda > 0, nonfinite_count == 0,
     cpu_ac2_vs_hot_bit_diffs > 0, cuda_ac2_vs_hot_bit_diffs > 0, pass is False.
  6. compute-sanitizer memcheck ("ERROR SUMMARY: 0 errors") + racecheck
     ("RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)") across 6 full-physics
     CUDA suites (12 runs), ALSO validating inner test_s2_exec JSON (cuda_ran_ok=true,
     iters_cuda > 0, cuda_ac2_vs_hot_bit_diffs == 0, nonfinite_count == 0, pass=true).
  7. Independent census validation + atomic gate.json receipt via swg_evidence.atomic_dump_json.
"""
import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from tests.lib.swg_evidence import (  # noqa: E402
    atomic_dump_json,
    is_exact_bool,
    is_exact_int,
    load_strict,
    parse_ctest_summary,
    sha256_file,
    unlink_stale,
)

# Independently pinned oracle identity & exact pre-registered census counts (A5 — never inferred!)
PINNED_ORACLE_SHA256 = "bbd80445984023a905c26d6f2c684ad087bd3afe2ff33cab4f0aeef397c7302f"
EXPECTED_CASES_COUNT = 47
EXPECTED_S2_DECKS_COUNT = 20
EXPECTED_TOTAL_DECKS = EXPECTED_CASES_COUNT + EXPECTED_S2_DECKS_COUNT
EXPECTED_CHAIN_DECKS = 5
EXPECTED_PERMS_COUNT = 5
EXPECTED_LIVE_REFUSALS = 4
EXPECTED_MUTANT_COUNT = 8
EXPECTED_SANITIZER_RUNS = 12
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")

# (case_name, aux_profile, needs_aux_dir, srfb_pass2, perms, expected_caps)
PINNED_CASES = [
    # SP-C (13 decks)
    ("m3_ext_wind_komen", "", False, False, 0, 1),
    ("m3_ext_wind_janssen", "", False, False, 3, 1),
    ("m3_ext_wind_yan", "", False, False, 0, 1),
    ("m3_ext_wcap_westhuysen", "", False, False, 0, 1),
    ("m3_ext_quad_semi", "", False, False, 0, 1),
    ("m3_ext_quad3", "", False, False, 0, 1),
    ("m3_ext_triad_spb", "", False, False, 0, 1),
    ("m3_ext_surf_nelson", "", False, False, 0, 1),
    ("m3_ext_surf_ruessink", "", False, False, 0, 1),
    ("m3_ext_surf_salmon", "", False, False, 0, 1),
    ("m3_ibot2_collins_varfr", "", False, False, 0, 1),
    ("m3_ibot3_madsen_varfr", "", False, False, 0, 1),
    ("m3_ladds_dissurf", "", False, False, 0, 1),
    # Spherical VarFr + Nonstationary BSBT / SORDUP / S&L (5 decks; 3 multi-step chains)
    ("m3_ibot2_sph_varfr", "", False, False, 0, 1),
    ("m3_ibot3_sph_varfr", "", False, False, 0, 1),
    ("m3_nstat_bsbt_fullphys", "", False, False, 0, 3),
    ("m3_nstat_sordup_fullphys", "", False, False, 0, 4),
    ("m3_nstat_sl_fullphys", "", False, False, 0, 3),
    # SP-D (6 decks)
    ("m4_curv_cart_prop", "", False, False, 0, 1),
    ("m4_curv_cart_fullphys", "", False, False, 0, 1),
    ("m4_curv_sph_fullphys", "", False, False, 0, 1),
    ("m4_curr_opposing", "", False, False, 0, 1),
    ("m4_curr_oblique_fullphys", "", False, False, 0, 1),
    ("m4_curr_curv", "", False, False, 3, 1),
    # SP-F ST6 + XNL (11 decks; 100% native M-S2W2 capsules, zero --aux)
    ("m5_st6_drag_ext", "", False, False, 0, 1),
    ("m5_st6_wcap_ext2", "", False, False, 0, 1),
    ("m5_st6_sbot_ripples", "", False, False, 0, 1),
    ("m5_st6_surf_asym", "", False, False, 0, 1),
    ("m5_st6_triad_lta11", "", False, False, 0, 1),
    ("m5_st6_full", "", False, False, 0, 1),
    ("m5_xnl_mdia4", "", False, False, 0, 1),
    ("m5_xnl_exp8", "", False, False, 0, 1),
    ("m5_xnl_wrt51", "", False, False, 0, 1),
    ("m5_xnl_wrt52", "", False, False, 0, 1),
    ("m5_xnl_wrt53", "", False, False, 3, 1),
    # SP-G Special Physics + QCM/GEN4 (5 decks; veg/ice/mud native M-S2W2, QCM attaches raw InGrid files)
    ("m4_spec_veg", "", False, False, 0, 1),
    ("m4_spec_ice_mud", "", False, False, 0, 1),
    ("m5_qcm_gen4", "m5_qcm_gen4", True, False, 3, 1),
    ("m5_qcm_iqcm1", "m5_qcm_iqcm1", True, False, 0, 1),
    ("m5_qcm_iqcm2", "m5_qcm_iqcm2", True, False, 0, 1),
    # SP-H Diffrac + Obstacles + Setup 1D/2D + Surfbeat LOG/UNIF (3 M-S2W2 caps: Pass1+SWGSRFB+Pass2) + Obstacles S&L
    ("m4_spec_diffrac", "", False, False, 0, 1),
    ("m4_spec_obstacle", "", False, False, 0, 1),
    ("m5_setup_1d", "", False, False, 0, 1),
    ("m5_setup_2d", "", False, False, 3, 1),
    ("m5_setup_srfb_log", "", False, True, 0, 3),
    ("m5_setup_srfb_unif", "", False, True, 0, 3),
    ("m5_setup_obst_sl", "", False, False, 0, 5),
]

# (mutant_id, label, case_name, aux_profile, needs_aux_dir) — exact S2Mutant enum order (s2_model.h:45-55)
MUTANT_SPECS = [
    (1, "M1_WindExt", "m3_ext_wind_janssen", "", False),
    (2, "M2_WcapExt", "m3_ext_wcap_westhuysen", "", False),
    (3, "M3_NlQuad", "m5_xnl_wrt51", "", False),
    (4, "M4_TriadBiph", "m5_st6_triad_lta11", "", False),
    (5, "M5_SurfExt", "m3_ext_surf_ruessink", "", False),
    (6, "M6_SbotSpec", "m4_spec_veg", "", False),
    (7, "M7_CurvCurr", "m4_curr_curv", "", False),
    (8, "M8_DifObsQcm", "m5_qcm_gen4", "m5_qcm_gen4", True),
]

# (case_name, aux_profile, needs_aux_dir)
SANITIZER_CASES = [
    ("m4_curr_curv", "", False),
    ("m5_xnl_wrt53", "", False),
    ("m5_qcm_gen4", "m5_qcm_gen4", True),
    ("m5_setup_2d", "", False),
    ("m4_spec_obstacle", "", False),
    ("m4_spec_diffrac", "", False),
]


def run_cmd(cmd, cwd=None, env=None, timeout_s=300):
    p = subprocess.run(
        cmd,
        cwd=cwd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=timeout_s,
        check=False,
    )
    return p.returncode, p.stdout, p.stderr


def assert_sha256_hex(val, label):
    if not isinstance(val, str) or not SHA256_RE.match(val):
        raise RuntimeError(f"invalid or missing sha256 for {label}: {val!r}")


def stage_case(case_name, work_dir, require_hot_ref=True):
    cdir = os.path.join(REPO_ROOT, "tests", "cases", case_name)
    cj_path = os.path.join(cdir, "case.json")
    cj = load_strict(cj_path)
    cj_id = cj.get("case") or cj.get("id") or cj.get("name")
    if cj_id != case_name:
        raise RuntimeError(f"case.json identity mismatch for {case_name}: {cj_id!r}")

    deck_name = cj.get("deck")
    if not isinstance(deck_name, str) or not deck_name:
        raise RuntimeError(f"missing deck field in {cj_path}")
    deck_src = os.path.join(cdir, deck_name)
    exp_deck_sha = cj.get("deck_sha256")
    assert_sha256_hex(exp_deck_sha, f"{case_name}.deck_sha256")
    got_deck_sha = sha256_file(deck_src)
    if got_deck_sha != exp_deck_sha:
        raise RuntimeError(f"deck sha256 mismatch for {case_name}: {got_deck_sha} != {exp_deck_sha}")

    inputs = cj.get("inputs")
    if not isinstance(inputs, list):
        raise RuntimeError(f"missing inputs list in {cj_path}")

    dst = os.path.join(work_dir, case_name)
    if os.path.exists(dst):
        shutil.rmtree(dst)
    os.makedirs(os.path.join(dst, "cap"), exist_ok=True)
    for inp in inputs:
        if not isinstance(inp, dict) or not isinstance(inp.get("src"), str) or not isinstance(inp.get("name"), str):
            raise RuntimeError(f"malformed input entry in {cj_path}: {inp!r}")
        src = os.path.join(REPO_ROOT, inp["src"])
        exp_inp_sha = inp.get("sha256")
        assert_sha256_hex(exp_inp_sha, f"{case_name}.inputs[{inp['name']}]")
        got_inp_sha = sha256_file(src)
        if got_inp_sha != exp_inp_sha:
            raise RuntimeError(f"input sha256 mismatch for {case_name}/{inp['name']}: {got_inp_sha} != {exp_inp_sha}")
        shutil.copy2(src, os.path.join(dst, inp["name"]))
    shutil.copy2(deck_src, os.path.join(dst, "INPUT"))

    exp_hot_sha = None
    if require_hot_ref:
        ref = cj.get("reference")
        if not isinstance(ref, dict):
            raise RuntimeError(f"missing reference dict in {cj_path}")
        exp_exe = ref.get("exe_sha256")
        assert_sha256_hex(exp_exe, f"{case_name}.reference.exe_sha256")
        if exp_exe != PINNED_ORACLE_SHA256:
            raise RuntimeError(f"reference exe_sha256 mismatch for {case_name}: {exp_exe} != {PINNED_ORACLE_SHA256}")
        ref_outs = ref.get("outputs")
        if not isinstance(ref_outs, dict) or "swg_final.hot" not in ref_outs:
            raise RuntimeError(f"missing reference.outputs['swg_final.hot'] in {cj_path}")
        exp_hot_sha = ref_outs["swg_final.hot"]
        assert_sha256_hex(exp_hot_sha, f"{case_name}.reference.outputs['swg_final.hot']")
    return dst, exp_hot_sha


def stage_s2_deck(entry, work_dir):
    name = entry.get("name")
    if not isinstance(name, str) or not name:
        raise RuntimeError(f"invalid s2 deck manifest entry: {entry!r}")
    deck_rel = entry.get("deck")
    exp_deck_sha = entry.get("deck_sha256")
    exp_hot_sha = entry.get("reference_hot_sha256")
    assert_sha256_hex(exp_deck_sha, f"s2_deck:{name}.deck_sha256")
    assert_sha256_hex(exp_hot_sha, f"s2_deck:{name}.reference_hot_sha256")
    deck_src = os.path.join(REPO_ROOT, deck_rel)
    got_deck_sha = sha256_file(deck_src)
    if got_deck_sha != exp_deck_sha:
        raise RuntimeError(f"s2 deck sha256 mismatch for {name}: {got_deck_sha} != {exp_deck_sha}")

    inputs = entry.get("inputs")
    if not isinstance(inputs, list):
        raise RuntimeError(f"s2 deck {name} missing inputs list")

    dst = os.path.join(work_dir, f"s2deck_{name}")
    if os.path.exists(dst):
        shutil.rmtree(dst)
    os.makedirs(os.path.join(dst, "cap"), exist_ok=True)
    for inp in inputs:
        src = os.path.join(REPO_ROOT, inp["src"])
        exp_inp_sha = inp.get("sha256")
        assert_sha256_hex(exp_inp_sha, f"s2_deck:{name}.inputs[{inp['name']}]")
        got_inp_sha = sha256_file(src)
        if got_inp_sha != exp_inp_sha:
            raise RuntimeError(f"s2 deck input sha256 mismatch for {name}/{inp['name']}: {got_inp_sha} != {exp_inp_sha}")
        shutil.copy2(src, os.path.join(dst, inp["name"]))
    shutil.copy2(deck_src, os.path.join(dst, "INPUT"))
    return dst, exp_hot_sha


def dump_and_oracle(dst, swangpu, oracle, expected_caps, oracle_sha, exp_hot_sha, case_label):
    if oracle_sha != PINNED_ORACLE_SHA256:
        raise RuntimeError(f"oracle sha mismatch: {oracle_sha} != {PINNED_ORACLE_SHA256}")
    env_sw = dict(os.environ)
    env_sw["SWG_BACKEND"] = "cpu"
    env_sw["SWG_CAPSULE"] = os.path.join(dst, "cap", "pre")
    env_sw["SWG_CAPSULE_MAX"] = str(expected_caps + 5)
    rc, out, err = run_cmd([swangpu], cwd=dst, env=env_sw, timeout_s=180)
    if rc != 0:
        raise RuntimeError(f"swangpu failed (rc={rc}) for {case_label}: {err[-400:]}")
    caps = sorted(
        os.path.join(dst, "cap", f)
        for f in os.listdir(os.path.join(dst, "cap"))
        if f.startswith("pre.") and f.endswith(".swgc")
    )
    if len(caps) != expected_caps:
        raise RuntimeError(
            f"capsule count mismatch for {case_label}: got {len(caps)} ({[os.path.basename(c) for c in caps]}), "
            f"expected {expected_caps}"
        )

    hot_path = os.path.join(dst, "swg_final.hot")
    unlink_stale(hot_path)
    rc, out, err = run_cmd([oracle], cwd=dst, timeout_s=180)
    if rc != 0 or not os.path.exists(hot_path):
        raise RuntimeError(f"oracle failed (rc={rc}) for {case_label}: {err[-400:]}")

    hot_sha = sha256_file(hot_path)
    if exp_hot_sha is None:
        raise RuntimeError(f"mandatory expected hotfile sha256 missing for {case_label}")
    if hot_sha != exp_hot_sha:
        raise RuntimeError(f"hotfile sha mismatch for {case_label}: got {hot_sha}, expected {exp_hot_sha}")
    return caps, hot_path, hot_sha


def check_cubin_arch(nvcc, arch, tmp_dir):
    cubin = os.path.join(tmp_dir, f"s2_{arch}.cubin")
    unlink_stale(cubin)
    cmd = [
        nvcc,
        "-std=c++17",
        "-O3",
        "--fmad=false",
        "-Wno-deprecated-gpu-targets",
        f"-arch={arch}",
        "-cubin",
        "-DSWG_CUDA=1",
        "-DSWG_S2_MUTANTS=0",
        "-Xptxas=-warn-spills,-warn-lmem-usage,-Werror,-v",
        "-Xcompiler=-Wall,-Wextra,-Werror,-Wno-unknown-pragmas",
        f"-I{os.path.join(REPO_ROOT, 'src')}",
        os.path.join(REPO_ROOT, "src", "s2", "s2_exec_cuda.cu"),
        "-o",
        cubin,
    ]
    rc, out, err = run_cmd(cmd, timeout_s=300)
    unlink_stale(cubin)
    combined = out + "\n" + err
    if rc != 0:
        raise RuntimeError(f"nvcc {arch} failed (rc={rc}):\n{combined[-1200:]}")
    warn_lines = [
        ln.strip()
        for ln in combined.splitlines()
        if "warning" in ln.lower() and not ln.strip().startswith("ptxas info")
    ]
    if warn_lines:
        raise RuntimeError(f"nvcc {arch} emitted {len(warn_lines)} warning(s):\n" + "\n".join(warn_lines[:10]))
    stack_re = re.compile(r"(\d+)\s+bytes\s+stack\s+frame,\s+(\d+)\s+bytes\s+spill\s+stores,\s+(\d+)\s+bytes\s+spill\s+loads")
    reg_re = re.compile(r"Used\s+(\d+)\s+registers")
    stacks = stack_re.findall(combined)
    regs = [int(x) for x in reg_re.findall(combined)]
    if len(stacks) < 50 or not regs:
        raise RuntimeError(f"ptxas {arch} reported too few kernel stats ({len(stacks)}):\n{combined[-800:]}")
    max_stack = max(int(s[0]) for s in stacks)
    max_spill_st = max(int(s[1]) for s in stacks)
    max_spill_ld = max(int(s[2]) for s in stacks)
    max_regs = max(regs)
    if max_stack != 0 or max_spill_st != 0 or max_spill_ld != 0:
        raise RuntimeError(
            f"{arch} non-zero stack/spills: stack={max_stack} spill_st={max_spill_st} spill_ld={max_spill_ld}"
        )
    return {
        "arch": arch,
        "compiler_warnings": 0,
        "kernels_reported": len(stacks),
        "max_regs": max_regs,
        "max_stack_bytes": max_stack,
        "max_spill_stores": max_spill_st,
        "max_spill_loads": max_spill_ld,
        "pass": True,
    }


def check_ctest(build_dir, label):
    rc, out, err = run_cmd(["ctest", "--test-dir", build_dir, "-R", "s2", "--output-on-failure"], timeout_s=180)
    if rc != 0:
        raise RuntimeError(f"ctest {label} failed (rc={rc}):\n{out}\n{err}")
    summary = parse_ctest_summary(out)
    if (
        not is_exact_int(summary.get("failed"))
        or summary["failed"] != 0
        or not is_exact_int(summary.get("total"))
        or summary["total"] < 1
        or not is_exact_int(summary.get("pct"))
        or summary["pct"] != 100
    ):
        raise RuntimeError(f"ctest {label} summary invalid: {summary}")
    return {"label": label, "rc": rc, "summary": summary, "pass": True}


def check_m1pos_untouched():
    protected = [
        "src/point/",
        "src/phys/",
        "host/",
        "src/abi/",
        "features.yaml",
        "tests/cases/",
        "external/",
        "oracle/",
    ]
    rc, out, err = run_cmd(
        ["git", "-C", REPO_ROOT, "diff", "--name-only", "main...HEAD", "--"] + protected,
        timeout_s=30,
    )
    if rc != 0:
        raise RuntimeError(f"git diff check failed: {err}")
    changed = [ln.strip() for ln in out.splitlines() if ln.strip()]
    rc2, out2, err2 = run_cmd(
        ["git", "-C", REPO_ROOT, "status", "--porcelain", "--"] + protected,
        timeout_s=30,
    )
    if rc2 != 0:
        raise RuntimeError(f"git status check failed: {err2}")
    changed += [ln.strip() for ln in out2.splitlines() if ln.strip()]
    if changed:
        raise RuntimeError(f"non-owned files touched: {changed}")
    return {"touched_non_owned": [], "pass": True}


def verify_parity_json(d, case_name, expected_caps, perms, hot_path, exp_hot_sha, require_hjlim_clamps=False):
    ok = (
        is_exact_bool(d.get("pass"))
        and d["pass"] is True
        and d.get("hot") == hot_path
        and d.get("hot_sha256") == exp_hot_sha
        and is_exact_int(d.get("perms_requested"))
        and d["perms_requested"] == perms
        and is_exact_int(d.get("perms_run"))
        and d["perms_run"] == perms
        and is_exact_bool(d.get("cpu_ran_ok"))
        and d["cpu_ran_ok"] is True
        and is_exact_bool(d.get("cuda_ran_ok"))
        and d["cuda_ran_ok"] is True
        and is_exact_int(d.get("iters_cpu"))
        and d["iters_cpu"] > 0
        and is_exact_int(d.get("iters_cuda"))
        and d["iters_cuda"] > 0
        and d["iters_cpu"] == d["iters_cuda"]
        and is_exact_int(d.get("cpu_ac2_vs_hot_bit_diffs"))
        and d["cpu_ac2_vs_hot_bit_diffs"] == 0
        and is_exact_int(d.get("cuda_ac2_vs_hot_bit_diffs"))
        and d["cuda_ac2_vs_hot_bit_diffs"] == 0
        and is_exact_int(d.get("cuda_vs_cpu_ac2_bit_diffs"))
        and d["cuda_vs_cpu_ac2_bit_diffs"] == 0
        and is_exact_int(d.get("cuda_vs_cpu_compda_bit_diffs"))
        and d["cuda_vs_cpu_compda_bit_diffs"] == 0
        and is_exact_int(d.get("perm_ac2_bit_diffs"))
        and d["perm_ac2_bit_diffs"] == 0
        and is_exact_int(d.get("perm_compda_bit_diffs"))
        and d["perm_compda_bit_diffs"] == 0
        and is_exact_int(d.get("perm_bit_diffs"))
        and d["perm_bit_diffs"] == 0
        and is_exact_int(d.get("nonfinite_count"))
        and d["nonfinite_count"] == 0
        and is_exact_int(d.get("chain_steps"))
        and d["chain_steps"] == expected_caps
        and is_exact_int(d.get("chain_step_bit_diffs"))
        and d["chain_step_bit_diffs"] == 0
        and is_exact_int(d.get("read_version_checks"))
        and d["read_version_checks"] > 0
        and is_exact_int(d.get("read_version_mismatches"))
        and d["read_version_mismatches"] == 0
        and is_exact_int(d.get("limit_clamps_cpu"))
        and is_exact_int(d.get("limit_clamps_cuda"))
        and d["limit_clamps_cpu"] == d["limit_clamps_cuda"]
    )
    if not ok:
        raise RuntimeError(f"parity strict predicate failed on {case_name}: {d}")
    if require_hjlim_clamps and d["limit_clamps_cpu"] <= 0:
        raise RuntimeError(f"A7 branch-active HJLIM witness failed on {case_name}: limit_clamps_cpu={d['limit_clamps_cpu']}")


def run_live_refusal(work_dir, swangpu, oracle, test_bin):
    results = []
    # 1. Live WAVAGE > 0 (PROP GSE 3600 SEC on nonstationary S&L deck)
    dst, _ = stage_case("m3_nstat_sl_fullphys", work_dir, require_hot_ref=True)
    gse_dst = os.path.join(work_dir, "live_refuse_wavage")
    if os.path.exists(gse_dst):
        shutil.rmtree(gse_dst)
    shutil.move(dst, gse_dst)
    try:
        inp_path = os.path.join(gse_dst, "INPUT")
        with open(inp_path, "r", encoding="utf-8") as fh:
            txt = fh.read()
        txt = txt.replace("COMPUTE", "PROP GSE 3600 SEC\nCOMPUTE", 1)
        with open(inp_path, "w", encoding="utf-8") as fh:
            fh.write(txt)
        env_sw = dict(os.environ)
        env_sw["SWG_BACKEND"] = "cpu"
        env_sw["SWG_CAPSULE"] = os.path.join(gse_dst, "cap", "pre")
        env_sw["SWG_CAPSULE_MAX"] = "1"
        rc, out, err = run_cmd([swangpu], cwd=gse_dst, env=env_sw, timeout_s=120)
        cap = os.path.join(gse_dst, "cap", "pre.0001.swgc")
        if rc != 0 or not os.path.exists(cap):
            raise RuntimeError(f"live WAVAGE>0 swangpu failed (rc={rc}): {err[-400:]}")
        rc, out, err = run_cmd([test_bin, "--capsule", cap, "--expect-refuse"], timeout_s=60)
        if rc != 0 or "EXPECTED_REFUSAL:" not in out or "WAVAGE" not in out:
            raise RuntimeError(f"live WAVAGE>0 refusal failed (rc={rc}): out={out!r} err={err!r}")
        results.append({"name": "live_wavage_gse_3600", "rc": rc, "reason": out.strip(), "pass": True})
    finally:
        shutil.rmtree(gse_dst, ignore_errors=True)

    # 2. Live OPTG=5 unstructured capsule refused by structured executor
    u_dst, _ = stage_case("m4_unstruct_prop", work_dir, require_hot_ref=False)
    try:
        env_sw = dict(os.environ)
        env_sw["SWG_BACKEND"] = "cpu"
        env_sw["SWG_CAPSULE"] = os.path.join(u_dst, "cap", "pre")
        env_sw["SWG_CAPSULE_MAX"] = "1"
        rc, out, err = run_cmd([swangpu], cwd=u_dst, env=env_sw, timeout_s=120)
        cap = os.path.join(u_dst, "cap", "pre.0001.swgc")
        if rc != 0 or not os.path.exists(cap):
            raise RuntimeError(f"live OPTG=5 swangpu failed (rc={rc}): {err[-400:]}")
        rc, out, err = run_cmd([test_bin, "--capsule", cap, "--expect-refuse"], timeout_s=60)
        if rc != 0 or "EXPECTED_REFUSAL:" not in out or "OPTG" not in out:
            raise RuntimeError(f"live OPTG=5 refusal failed (rc={rc}): out={out!r} err={err!r}")
        results.append({"name": "live_optg5_unstruct", "rc": rc, "reason": out.strip(), "pass": True})
    finally:
        shutil.rmtree(u_dst, ignore_errors=True)

    # 3. Live A1 XNL xnl4v5.cfg (SEARCH 1 / SCREEN 1) — prove active in serial, refused fail-closed in S2!
    x_dst, orig_hot_sha = stage_case("m5_xnl_wrt53", work_dir, require_hot_ref=True)
    x_run = os.path.join(work_dir, "live_refuse_xnl_search1")
    if os.path.exists(x_run):
        shutil.rmtree(x_run)
    shutil.move(x_dst, x_run)
    try:
        with open(os.path.join(x_run, "xnl4v5.cfg"), "w", encoding="utf-8", newline="\n") as fh:
            fh.write("SEARCH 1\nSCREEN 1\n")
        hot_path = os.path.join(x_run, "swg_final.hot")
        unlink_stale(hot_path)
        rc, out, err = run_cmd([oracle], cwd=x_run, timeout_s=180)
        if rc != 0 or not os.path.exists(hot_path):
            raise RuntimeError(f"live XNL SEARCH=1 serial oracle failed (rc={rc}): {err[-400:]}")
        cfg_hot_sha = sha256_file(hot_path)
        if cfg_hot_sha == orig_hot_sha:
            raise RuntimeError("live XNL xnl4v5.cfg SEARCH 1 did not change serial oracle hotfile!")
        env_sw = dict(os.environ)
        env_sw["SWG_BACKEND"] = "cpu"
        env_sw["SWG_CAPSULE"] = os.path.join(x_run, "cap", "pre")
        env_sw["SWG_CAPSULE_MAX"] = "1"
        rc, out, err = run_cmd([swangpu], cwd=x_run, env=env_sw, timeout_s=180)
        cap = os.path.join(x_run, "cap", "pre.0001.swgc")
        if rc != 0 or not os.path.exists(cap):
            raise RuntimeError(f"live XNL SEARCH=1 swangpu failed (rc={rc}): {err[-400:]}")
        rc, out, err = run_cmd([test_bin, "--capsule", cap, "--expect-refuse"], timeout_s=60)
        if rc != 0 or "EXPECTED_REFUSAL:" not in out or ("IQ_SEARCH" not in out and "xnl4v5" not in out):
            raise RuntimeError(f"live XNL SEARCH=1 refusal failed (rc={rc}): out={out!r} err={err!r}")
        results.append({
            "name": "live_xnl_search_1",
            "rc": rc,
            "serial_cfg_hot_differs": True,
            "reason": out.strip(),
            "pass": True,
        })
    finally:
        shutil.rmtree(x_run, ignore_errors=True)

    # 4. Live A5 negative control: --cuda-only with CUDA_VISIBLE_DEVICES="" MUST fail (rc=2, pass=false)
    c_dst, _ = stage_case("m3_ext_wind_komen", work_dir, require_hot_ref=True)
    c_run = os.path.join(work_dir, "live_refuse_cuda_hidden")
    if os.path.exists(c_run):
        shutil.rmtree(c_run)
    shutil.move(c_dst, c_run)
    try:
        env_sw = dict(os.environ)
        env_sw["SWG_BACKEND"] = "cpu"
        env_sw["SWG_CAPSULE"] = os.path.join(c_run, "cap", "pre")
        env_sw["SWG_CAPSULE_MAX"] = "1"
        rc, out, err = run_cmd([swangpu], cwd=c_run, env=env_sw, timeout_s=120)
        cap = os.path.join(c_run, "cap", "pre.0001.swgc")
        if rc != 0 or not os.path.exists(cap):
            raise RuntimeError(f"live CUDA-hidden swangpu failed (rc={rc}): {err[-400:]}")
        jout = os.path.join(c_run, "cuda_hidden.json")
        unlink_stale(jout)
        env_nocuda = dict(os.environ)
        env_nocuda["CUDA_VISIBLE_DEVICES"] = ""
        rc, out, err = run_cmd([test_bin, "--cuda-only", "--capsule", cap, "--json", jout], env=env_nocuda, timeout_s=60)
        if rc != 2 or not os.path.exists(jout):
            raise RuntimeError(f"live CUDA-hidden --cuda-only expected rc=2 + JSON, got rc={rc}: out={out!r} err={err!r}")
        jd = load_strict(jout)
        if not (
            is_exact_bool(jd.get("cuda_ran_ok"))
            and jd["cuda_ran_ok"] is False
            and is_exact_int(jd.get("iters_cuda"))
            and jd["iters_cuda"] == 0
            and is_exact_bool(jd.get("pass"))
            and jd["pass"] is False
        ):
            raise RuntimeError(f"live CUDA-hidden JSON failed strict check: {jd}")
        results.append({
            "name": "live_cuda_hidden_refusal",
            "rc": rc,
            "reason": err.strip().splitlines()[-1] if err.strip() else "no CUDA device",
            "pass": True,
        })
    finally:
        shutil.rmtree(c_run, ignore_errors=True)

    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cpu-build", required=True)
    ap.add_argument("--cuda-build", required=True)
    ap.add_argument("--swangpu", required=True)
    ap.add_argument("--oracle", required=True)
    ap.add_argument("--nvcc", default="nvcc")
    ap.add_argument("--sanitizer", default="compute-sanitizer")
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--work-dir", default="")
    args = ap.parse_args()

    t0 = time.monotonic()
    unlink_stale(args.out_json)

    if len(PINNED_CASES) != EXPECTED_CASES_COUNT:
        raise RuntimeError(f"PINNED_CASES census mismatch: {len(PINNED_CASES)} != {EXPECTED_CASES_COUNT}")
    if len(MUTANT_SPECS) != EXPECTED_MUTANT_COUNT:
        raise RuntimeError(f"MUTANT_SPECS census mismatch: {len(MUTANT_SPECS)} != {EXPECTED_MUTANT_COUNT}")
    if len(SANITIZER_CASES) * 2 != EXPECTED_SANITIZER_RUNS:
        raise RuntimeError(f"SANITIZER_CASES census mismatch: {len(SANITIZER_CASES) * 2} != {EXPECTED_SANITIZER_RUNS}")

    oracle_sha = sha256_file(args.oracle)
    if oracle_sha != PINNED_ORACLE_SHA256:
        raise RuntimeError(f"oracle binary sha256 mismatch: {oracle_sha} != {PINNED_ORACLE_SHA256}")

    s2_manifest_path = os.path.join(REPO_ROOT, "tests", "s2", "decks", "manifest.json")
    s2_manifest = load_strict(s2_manifest_path)
    if s2_manifest.get("oracle_exe_sha256") != PINNED_ORACLE_SHA256:
        raise RuntimeError(f"s2 decks manifest oracle sha mismatch: {s2_manifest.get('oracle_exe_sha256')!r}")
    if not is_exact_int(s2_manifest.get("deck_count")) or s2_manifest["deck_count"] != EXPECTED_S2_DECKS_COUNT:
        raise RuntimeError(f"s2 decks manifest deck_count mismatch: {s2_manifest.get('deck_count')!r}")
    s2_decks = s2_manifest.get("decks")
    if not isinstance(s2_decks, list) or len(s2_decks) != EXPECTED_S2_DECKS_COUNT:
        raise RuntimeError(f"s2 decks manifest decks length mismatch: {len(s2_decks) if isinstance(s2_decks, list) else None}")

    work_dir = args.work_dir if args.work_dir else tempfile.mkdtemp(prefix="s2_gate_")
    os.makedirs(work_dir, exist_ok=True)
    owned_tmp = not bool(args.work_dir)

    test_cuda = os.path.join(args.cuda_build, "test_s2_exec")
    test_val = os.path.join(args.cuda_build, "test_s2_exec_val")

    rc_h, out_h, _ = run_cmd(["git", "-C", REPO_ROOT, "rev-parse", "HEAD"], timeout_s=15)
    git_head = out_h.strip() if rc_h == 0 else "unknown"
    rc_s, out_s, _ = run_cmd(["git", "-C", REPO_ROOT, "status", "--porcelain"], timeout_s=15)
    git_dirty = bool(out_s.strip()) if rc_s == 0 else True

    report = {
        "lane": "stage2-s2-structured",
        "git_head": git_head,
        "git_dirty": git_dirty,
        "oracle_exe": args.oracle,
        "oracle_sha256": oracle_sha,
        "expected_census": {
            "pinned_cases": EXPECTED_CASES_COUNT,
            "s2_decks": EXPECTED_S2_DECKS_COUNT,
            "total_decks": EXPECTED_TOTAL_DECKS,
            "chain_decks": EXPECTED_CHAIN_DECKS,
            "perm_decks": EXPECTED_PERMS_COUNT,
            "live_refusals": EXPECTED_LIVE_REFUSALS,
            "mutants": EXPECTED_MUTANT_COUNT,
            "sanitizer_runs": EXPECTED_SANITIZER_RUNS,
        },
        "m1pos_untouched": {},
        "cubin_checks": [],
        "ctest": [],
        "parity_cases": [],
        "live_refusals": [],
        "mutants": [],
        "sanitizer": [],
        "pass": False,
    }

    try:
        print("[1/6] Checking clean git tree, M1PosExec untouched + sm_61 & sm_120 cubin 0-warn/0-spill/0-stack...", flush=True)
        if git_dirty:
            raise RuntimeError("refusing to run gate on dirty git working tree (git_dirty=True)")
        report["m1pos_untouched"] = check_m1pos_untouched()
        for arch in ("sm_61", "sm_120"):
            res = check_cubin_arch(args.nvcc, arch, work_dir)
            report["cubin_checks"].append(res)
            print(
                f"  {arch}: {res['kernels_reported']} kernels, warnings=0, max_regs={res['max_regs']}, "
                f"stack={res['max_stack_bytes']}, spills={res['max_spill_stores']}/{res['max_spill_loads']} OK",
                flush=True,
            )

        print("[2/6] Running ctest -R s2 (CPU + CUDA)...", flush=True)
        report["ctest"].append(check_ctest(args.cpu_build, "cpu"))
        report["ctest"].append(check_ctest(args.cuda_build, "cuda"))
        print("  ctest CPU + CUDA PASS", flush=True)

        print(
            f"[3/6] Running 0-bit-diff parity + read-version audit on {EXPECTED_TOTAL_DECKS} pinned decks "
            f"({EXPECTED_CASES_COUNT} tests/cases + {EXPECTED_S2_DECKS_COUNT} tests/s2/decks)...",
            flush=True,
        )
        for case_name, aux, need_dir, srfb2, perms, exp_caps in PINNED_CASES:
            dst, exp_hot_sha = stage_case(case_name, work_dir, require_hot_ref=True)
            try:
                caps, hot, hot_sha = dump_and_oracle(
                    dst, args.swangpu, args.oracle, exp_caps, oracle_sha, exp_hot_sha, case_name
                )
                jout = os.path.join(dst, "res.json")
                unlink_stale(jout)
                chain_len = 1 if srfb2 else exp_caps
                if chain_len > 1:
                    cmd = [test_cuda, "--chain-caps", ",".join(caps), "--hot", hot, "--json", jout]
                else:
                    cmd = [test_cuda, "--capsule", caps[0], "--hot", hot, "--json", jout]
                if aux:
                    cmd += ["--aux", aux]
                if need_dir:
                    cmd += ["--aux-dir", dst]
                if srfb2:
                    cmd += ["--srfb-pass2"]
                if perms > 0:
                    cmd += ["--perms", str(perms)]
                rc, out, err = run_cmd(cmd, timeout_s=300)
                if rc != 0:
                    raise RuntimeError(f"parity FAIL {case_name} (rc={rc}):\n{out}\n{err}")
                d = load_strict(jout)
                verify_parity_json(d, case_name, chain_len, perms, hot, exp_hot_sha, require_hjlim_clamps=False)
                report["parity_cases"].append(
                    {
                        "case": case_name,
                        "source": "tests/cases",
                        "hot_sha256": hot_sha,
                        "iters": d["iters_cuda"],
                        "chain_steps": d["chain_steps"],
                        "chain_diffs": d["chain_step_bit_diffs"],
                        "perms": perms,
                        "perm_ac2_diffs": d["perm_ac2_bit_diffs"],
                        "perm_compda_diffs": d["perm_compda_bit_diffs"],
                        "read_version_checks": d["read_version_checks"],
                        "read_version_mismatches": d["read_version_mismatches"],
                        "limit_clamps": d["limit_clamps_cuda"],
                        "cpu_vs_hot": d["cpu_ac2_vs_hot_bit_diffs"],
                        "cuda_vs_hot": d["cuda_ac2_vs_hot_bit_diffs"],
                        "cuda_vs_cpu": d["cuda_vs_cpu_ac2_bit_diffs"],
                        "pass": True,
                    }
                )
                print(
                    f"  PASS {case_name:26s} iters={d['iters_cuda']:2d} steps={exp_caps} perms={perms} "
                    f"rv={d['read_version_checks']:6d} diffs=0/0/0",
                    flush=True,
                )
            finally:
                shutil.rmtree(dst, ignore_errors=True)

        for entry in s2_decks:
            name = entry["name"]
            aux = entry.get("aux", "")
            need_dir = bool(entry.get("needs_aux_dir", False))
            exp_caps = int(entry.get("chain_steps", 1))
            dst, exp_hot_sha = stage_s2_deck(entry, work_dir)
            try:
                caps, hot, hot_sha = dump_and_oracle(
                    dst, args.swangpu, args.oracle, exp_caps, oracle_sha, exp_hot_sha, name
                )
                jout = os.path.join(dst, "res.json")
                unlink_stale(jout)
                if exp_caps > 1:
                    cmd = [test_cuda, "--chain-caps", ",".join(caps), "--hot", hot, "--json", jout]
                else:
                    cmd = [test_cuda, "--capsule", caps[0], "--hot", hot, "--json", jout]
                if aux:
                    cmd += ["--aux", aux]
                if need_dir:
                    cmd += ["--aux-dir", dst]
                rc, out, err = run_cmd(cmd, timeout_s=300)
                if rc != 0:
                    raise RuntimeError(f"parity FAIL s2_deck {name} (rc={rc}):\n{out}\n{err}")
                d = load_strict(jout)
                req_hj = (name == "s2_nstat_janssen_hjlim")
                verify_parity_json(d, name, exp_caps, 0, hot, exp_hot_sha, require_hjlim_clamps=req_hj)
                report["parity_cases"].append(
                    {
                        "case": name,
                        "source": "tests/s2/decks",
                        "options": entry.get("options", []),
                        "hot_sha256": hot_sha,
                        "iters": d["iters_cuda"],
                        "chain_steps": d["chain_steps"],
                        "chain_diffs": d["chain_step_bit_diffs"],
                        "perms": 0,
                        "perm_ac2_diffs": 0,
                        "perm_compda_diffs": 0,
                        "read_version_checks": d["read_version_checks"],
                        "read_version_mismatches": d["read_version_mismatches"],
                        "limit_clamps": d["limit_clamps_cuda"],
                        "cpu_vs_hot": d["cpu_ac2_vs_hot_bit_diffs"],
                        "cuda_vs_hot": d["cuda_ac2_vs_hot_bit_diffs"],
                        "cuda_vs_cpu": d["cuda_vs_cpu_ac2_bit_diffs"],
                        "pass": True,
                    }
                )
                extra = f" hjlim_clamps={d['limit_clamps_cuda']}" if req_hj else ""
                print(
                    f"  PASS {name:26s} iters={d['iters_cuda']:2d} steps={exp_caps} perms=0 "
                    f"rv={d['read_version_checks']:6d} diffs=0/0/0{extra}",
                    flush=True,
                )
            finally:
                shutil.rmtree(dst, ignore_errors=True)

        print(f"[4/6] Running {EXPECTED_LIVE_REFUSALS} live fail-closed refusal & negative controls...", flush=True)
        report["live_refusals"] = run_live_refusal(work_dir, args.swangpu, args.oracle, test_cuda)
        for r in report["live_refusals"]:
            print(f"  PASS {r['name']}: {r['reason']}", flush=True)

        print(f"[5/6] Running strict live mutant kills ({EXPECTED_MUTANT_COUNT} families on test_s2_exec_val)...", flush=True)
        for mid, mlabel, case_name, aux, need_dir in MUTANT_SPECS:
            dst, exp_hot_sha = stage_case(case_name, work_dir, require_hot_ref=True)
            try:
                caps, hot, _ = dump_and_oracle(dst, args.swangpu, args.oracle, 1, oracle_sha, exp_hot_sha, case_name)
                jout = os.path.join(dst, f"mut_{mid}.json")
                unlink_stale(jout)
                cmd = [test_val, "--capsule", caps[0], "--hot", hot, "--mutant", str(mid), "--json", jout]
                if aux:
                    cmd += ["--aux", aux]
                if need_dir:
                    cmd += ["--aux-dir", dst]
                rc, out, err = run_cmd(cmd, timeout_s=300)
                if rc != 1:
                    raise RuntimeError(
                        f"mutant {mlabel} expected rc=1 (killed), got rc={rc}:\n{out}\n{err}"
                    )
                d = load_strict(jout)
                if not (
                    is_exact_int(d.get("mutant"))
                    and d["mutant"] == mid
                    and is_exact_bool(d.get("cpu_ran_ok"))
                    and d["cpu_ran_ok"] is True
                    and is_exact_bool(d.get("cuda_ran_ok"))
                    and d["cuda_ran_ok"] is True
                    and is_exact_int(d.get("iters_cpu"))
                    and d["iters_cpu"] > 0
                    and is_exact_int(d.get("iters_cuda"))
                    and d["iters_cuda"] > 0
                    and is_exact_int(d.get("nonfinite_count"))
                    and d["nonfinite_count"] == 0
                    and is_exact_bool(d.get("pass"))
                    and d["pass"] is False
                    and is_exact_int(d.get("cpu_ac2_vs_hot_bit_diffs"))
                    and d["cpu_ac2_vs_hot_bit_diffs"] > 0
                    and is_exact_int(d.get("cuda_ac2_vs_hot_bit_diffs"))
                    and d["cuda_ac2_vs_hot_bit_diffs"] > 0
                ):
                    raise RuntimeError(f"mutant {mlabel} failed strict kill predicate: {d}")
                report["mutants"].append(
                    {
                        "id": mid,
                        "label": mlabel,
                        "case": case_name,
                        "rc": rc,
                        "iters_cpu": d["iters_cpu"],
                        "iters_cuda": d["iters_cuda"],
                        "cpu_diffs": d["cpu_ac2_vs_hot_bit_diffs"],
                        "cuda_diffs": d["cuda_ac2_vs_hot_bit_diffs"],
                        "max_abs_cuda": d["max_abs_diff_cuda_hot"],
                        "killed": True,
                    }
                )
                print(
                    f"  KILLED {mlabel:14s} ({case_name}): rc=1 cpu_diffs={d['cpu_ac2_vs_hot_bit_diffs']} "
                    f"cuda_diffs={d['cuda_ac2_vs_hot_bit_diffs']} max_abs={d['max_abs_diff_cuda_hot']:.3e}",
                    flush=True,
                )
            finally:
                shutil.rmtree(dst, ignore_errors=True)

        print(f"[6/6] Running compute-sanitizer memcheck + racecheck on {len(SANITIZER_CASES)} suites...", flush=True)
        for case_name, aux, need_dir in SANITIZER_CASES:
            dst, exp_hot_sha = stage_case(case_name, work_dir, require_hot_ref=True)
            try:
                caps, hot, _ = dump_and_oracle(dst, args.swangpu, args.oracle, 1, oracle_sha, exp_hot_sha, case_name)
                for tool in ("memcheck", "racecheck"):
                    sjout = os.path.join(dst, f"san_{tool}.json")
                    unlink_stale(sjout)
                    base_cmd = [test_cuda, "--cuda-only", "--capsule", caps[0], "--hot", hot, "--json", sjout]
                    if aux:
                        base_cmd += ["--aux", aux]
                    if need_dir:
                        base_cmd += ["--aux-dir", dst]
                    extra_flags = ["--racecheck-report", "all"] if tool == "racecheck" else []
                    scmd = [args.sanitizer, "--tool", tool, "--error-exitcode=1"] + extra_flags + base_cmd
                    rc, out, err = run_cmd(scmd, timeout_s=420)
                    combined = out + "\n" + err
                    expected_marker = (
                        "ERROR SUMMARY: 0 errors"
                        if tool == "memcheck"
                        else "RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)"
                    )
                    if rc != 0 or expected_marker not in combined or not os.path.exists(sjout):
                        raise RuntimeError(
                            f"compute-sanitizer {tool} FAIL on {case_name} (rc={rc}, marker={expected_marker!r}):\n"
                            f"{combined[-1200:]}"
                        )
                    sd = load_strict(sjout)
                    if not (
                        is_exact_bool(sd.get("pass"))
                        and sd["pass"] is True
                        and sd.get("hot") == hot
                        and sd.get("hot_sha256") == exp_hot_sha
                        and is_exact_bool(sd.get("cuda_ran_ok"))
                        and sd["cuda_ran_ok"] is True
                        and is_exact_int(sd.get("iters_cuda"))
                        and sd["iters_cuda"] > 0
                        and is_exact_int(sd.get("cuda_ac2_vs_hot_bit_diffs"))
                        and sd["cuda_ac2_vs_hot_bit_diffs"] == 0
                        and is_exact_int(sd.get("nonfinite_count"))
                        and sd["nonfinite_count"] == 0
                        and is_exact_int(sd.get("read_version_checks"))
                        and sd["read_version_checks"] > 0
                        and is_exact_int(sd.get("read_version_mismatches"))
                        and sd["read_version_mismatches"] == 0
                    ):
                        raise RuntimeError(f"compute-sanitizer {tool} inner JSON check failed on {case_name}: {sd}")
                    report["sanitizer"].append(
                        {
                            "case": case_name,
                            "tool": tool,
                            "rc": rc,
                            "summary_marker": expected_marker,
                            "iters_cuda": sd["iters_cuda"],
                            "cuda_vs_hot": sd["cuda_ac2_vs_hot_bit_diffs"],
                            "pass": True,
                        }
                    )
                    print(
                        f"  PASS {tool:9s} {case_name:20s} iters_cuda={sd['iters_cuda']:2d} marker=OK",
                        flush=True,
                    )
            finally:
                shutil.rmtree(dst, ignore_errors=True)

        # Independent final census + clean-tree check (A5 + Nit 3 — never pass on dirty tree!)
        rc_s2, out_s2, _ = run_cmd(["git", "-C", REPO_ROOT, "status", "--porcelain"], timeout_s=15)
        git_dirty_end = bool(out_s2.strip()) if rc_s2 == 0 else True
        if git_dirty or git_dirty_end:
            report["git_dirty"] = True
            raise RuntimeError("gate failed: git working tree is dirty")
        chain_passed = sum(1 for c in report["parity_cases"] if c["chain_steps"] > 1)
        perm_passed = sum(1 for c in report["parity_cases"] if c["perms"] == 3)
        if (
            len(report["cubin_checks"]) != 2
            or len(report["ctest"]) != 2
            or len(report["parity_cases"]) != EXPECTED_TOTAL_DECKS
            or chain_passed != EXPECTED_CHAIN_DECKS
            or perm_passed != EXPECTED_PERMS_COUNT
            or len(report["live_refusals"]) != EXPECTED_LIVE_REFUSALS
            or len(report["mutants"]) != EXPECTED_MUTANT_COUNT
            or len(report["sanitizer"]) != EXPECTED_SANITIZER_RUNS
        ):
            raise RuntimeError(
                f"final census mismatch: cubin={len(report['cubin_checks'])}, ctest={len(report['ctest'])}, "
                f"parity={len(report['parity_cases'])}/{EXPECTED_TOTAL_DECKS}, "
                f"chains={chain_passed}/{EXPECTED_CHAIN_DECKS}, perms={perm_passed}/{EXPECTED_PERMS_COUNT}, "
                f"refusals={len(report['live_refusals'])}/{EXPECTED_LIVE_REFUSALS}, "
                f"mutants={len(report['mutants'])}/{EXPECTED_MUTANT_COUNT}, "
                f"sanitizer={len(report['sanitizer'])}/{EXPECTED_SANITIZER_RUNS}"
            )

        report["wall_s"] = round(time.monotonic() - t0, 3)
        report["summary"] = {
            "pinned_cases_passed": sum(1 for c in report["parity_cases"] if c["source"] == "tests/cases"),
            "pinned_cases_expected": EXPECTED_CASES_COUNT,
            "s2_decks_passed": sum(1 for c in report["parity_cases"] if c["source"] == "tests/s2/decks"),
            "s2_decks_expected": EXPECTED_S2_DECKS_COUNT,
            "total_decks_passed": len(report["parity_cases"]),
            "total_decks_expected": EXPECTED_TOTAL_DECKS,
            "chain_decks_passed": chain_passed,
            "chain_decks_expected": EXPECTED_CHAIN_DECKS,
            "perm_tested_cases": perm_passed,
            "perm_tested_expected": EXPECTED_PERMS_COUNT,
            "total_read_version_checks": sum(c["read_version_checks"] for c in report["parity_cases"]),
            "live_refusals_passed": len(report["live_refusals"]),
            "live_refusals_expected": EXPECTED_LIVE_REFUSALS,
            "mutants_killed": len(report["mutants"]),
            "mutants_expected": EXPECTED_MUTANT_COUNT,
            "sanitizer_runs_passed": len(report["sanitizer"]),
            "sanitizer_runs_expected": EXPECTED_SANITIZER_RUNS,
        }
        report["pass"] = True
        atomic_dump_json(report, args.out_json)
        print(
            f"\nS2 GATE PASS: {len(report['parity_cases'])}/{EXPECTED_TOTAL_DECKS} pinned decks 0-bit-diff "
            f"({chain_passed} chains, {perm_passed} perms AC2+COMPDA, "
            f"{report['summary']['total_read_version_checks']} read-version checks), "
            f"{len(report['live_refusals'])}/{EXPECTED_LIVE_REFUSALS} refusals, "
            f"{len(report['mutants'])}/{EXPECTED_MUTANT_COUNT} mutants killed, "
            f"{len(report['sanitizer'])}/{EXPECTED_SANITIZER_RUNS} sanitizer runs clean ({report['wall_s']}s)",
            flush=True,
        )
        return 0
    finally:
        if owned_tmp:
            shutil.rmtree(work_dir, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
