#!/usr/bin/env python3
"""Build mock C DSO + UBSan DSO + C99/C++17 layout checkers + 12 red mutants, run full contract suite, emit receipt.

Usage:
    python3 -I -B tests/adjoint/pybridge/run_pybridge_gate.py \
        --build-dir "$SWG_DATA/diff-s3-abi-freeze/build" \
        --receipt   "$SWG_DATA/diff-s3-abi-freeze/receipts/s3_abi_freeze_summary.json"
"""
import argparse
import datetime
import os
import shutil
import subprocess
import sys
import unittest

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.abspath(os.path.join(_THIS_DIR, "..", "..", ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from tests.lib import swg_evidence as EV  # noqa: E402

MUTANTS = (
    ("bad_abi", ["-DMOCK_MUTANT_BAD_ABI"], True),
    ("struct_size", ["-DMOCK_MUTANT_WRONG_STRUCT_SIZE"], True),
    ("sym_leak", ["-DMOCK_MUTANT_SYMBOL_LEAK"], False),
    ("grad_leak", ["-DMOCK_MUTANT_PARTIAL_GRAD_LEAK"], True),
    ("silent_fallback", ["-DMOCK_MUTANT_SILENT_FALLBACK"], True),
    ("grad_sign", ["-DMOCK_MUTANT_GRAD_SIGN"], True),
    ("argmax_allow", ["-DMOCK_MUTANT_ARGMAX_ALLOW"], True),
    ("g4_exceed", ["-DMOCK_MUTANT_G4_EXCEED"], True),
    ("receipt_status", ["-DMOCK_MUTANT_RECEIPT_STATUS"], True),
    ("ift_windp3_clamps", ["-DMOCK_MUTANT_IFT_WINDP3_CLAMPS"], True),
    ("telemetry", ["-DMOCK_MUTANT_TELEMETRY"], True),
    ("bgridp_leak", ["-DMOCK_MUTANT_BGRIDP_LEAK"], True),
)

# Exact test method required to execute & PASS for each compiled mutant to count as killed (A14).
REQUIRED_MUTANT_TESTS = {
    "bad_abi": "test_75_mutant_01_bad_abi_version_killed",
    "struct_size": "test_76_mutant_02_wrong_struct_size_killed",
    "sym_leak": "test_77_mutant_03_symbol_leak_killed",
    "grad_leak": "test_78_mutant_04_partial_grad_leak_killed",
    "silent_fallback": "test_79_mutant_05_silent_mode_fallback_killed",
    "grad_sign": "test_80_mutant_06_broken_gradient_sign_killed",
    "argmax_allow": "test_81_mutant_07_argmax_allow_killed",
    "g4_exceed": "test_82_mutant_08_g4_exceed_killed",
    "receipt_status": "test_83_mutant_09_receipt_status_mismatch_killed",
    "ift_windp3_clamps": "test_83b_mutant_10_ift_windp3_clamps_killed",
    "telemetry": "test_83d_mutant_12_case_telemetry",
    "bgridp_leak": "test_83c_mutant_11_bgridp_leak_killed",
}

REQUIRED_CORE_TESTS = (
    "test_01_c99_and_cpp17_layout_identical",
    "test_02_python_struct_sizeof_and_offsetof_parity",
    "test_04_nm_exported_symbols_exact",
    "test_30_fd_vjp_all_9_roi_observables_vs_all_7_params_f64",
    "test_84_a1_overlapping_adjacent_output_and_grad_slices_refused",
    "test_87_a2_readonly_and_copied_dlpack_destinations_refused",
    "test_88_a3_early_error_scrubs_writable_producer_and_cuda_never_readonly",
    "test_89_a4_reentrant_close_and_release_in_dlpack_callback_refused",
    "test_91_a5_canonical_stream_resolution_and_reexport_write_fence",
    "test_92_a6_receipt_header_k_stream_ift_invariants_enforced",
    "test_93_a7_unrecorded_obs_cotangent_and_layout_mismatch_refused",
    "test_94_a8_jax_x64_off_portable_token_large_id_dup_names_foreign_pop",
    "test_95_a9_post_forward_receipt_sink_failure_releases_lease_and_torch_keys",
    "test_96_a10_truncated_backward_req_preserves_sentinels_and_bogus_handles_safe",
    "test_97_a11_invalid_sentinels_embedded_nul_and_plan_overflow_refused",
    "test_98_a12_non_host_backed_cuda_refused_and_256_sequential_leases",
    "test_99_a13_invalid_psurf_energy_and_overflow_grad_store_refused",
    "test_100_a14_fd_helper_rejects_nonfinite_and_gate_tracks_all_mutants",
    "test_101_p3_a1_misaligned_int32_roi_nodes_and_case_groups_refused",
    "test_102_p3_a2_readonly_memoryview_and_unverifiable_buffer_owners_refused",
    "test_103_p3_a3_single_export_retained_scrub_and_cuda_grad_leak_and_zero_err",
    "test_104_p3_a4_nested_backward_refused_and_multithread_c_last_error_isolated",
    "test_105_p3_a5_cuda_reexport_after_close_and_failed_wait_retains_owners",
    "test_106_p3_a6_k_executed_bound_to_lease_and_ift_philim_certificate",
    "test_107_p3_a10_n_grads_17_never_walks_or_scrubs_17th_sentinel",
    "test_108_p3_a11_large_batch_grid_wind_only_zero_ubsan_overflow",
    "test_109_p3_a12_monotonic_u64_ids_300_engines_and_70000_lease_cycles",
    "test_110_p3b_a2_ctypes_c_void_p_and_array_owners_refused",
    "test_111_p3b_a3_failed_backward_wait_scrubs_grads_and_retains_owners",
    "test_112_p3b_a5_stream_keyed_unwaited_owners_wait_99_preserves_stream_23",
    "test_113_p1_normative_layouts_varfr_varwi_wlev_psurf_bcspec_init_ac2",
    "test_114_p2_swg_adj_get_bc_nodes_size_copy_custom_order_and_errors",
    "test_115_a1_hotfile_overwrite_bgridp_zero_forward_and_zero_grad_and_ift_zero",
    "test_116_p5_k_mode_natural_vs_forced_semantics_and_ift_refusal",
    "test_117_p6_e_certificate_status_exception_and_c_trigger",
    "test_118_p7_complete_ift_certificate_fields_enforced_individually",
    "test_119_p7_tail_increment_ratio_g4_terminal_zero_and_illcond_fields",
    "test_120_p7_per_case_status_and_k_telemetry_forward_and_backward",
    "test_121_o1_span_in_owner_bounds_check_refuses_unrelated_and_oversized_owners",
    "test_122_o2_cuda_forward_wait_failure_scrubs_outputs_and_pins_stream_owner",
    "test_123_o4_gate_compiler_discovery_and_receipt_schema",
    "test_124_p1_wlev_equals_sum_depth_bar_across_groups_and_observables",
    "test_125_p1_varwi_spatial_wind_fd_vjp_and_psurf_order_alpha_gamma",
    "test_126_p2_reentrant_bc_nodes_refused_and_closed_engine_refused",
)

OWNED_SOURCES = (
    "src/adjoint/abi/adj_capi.h",
    "src/adjoint/adjoint.map",
    "python/swg_batch/_adj_capi.py",
    "python/swg_batch/adjoint.py",
    "python/swg_batch/torch_op.py",
    "python/swg_batch/jax_op.py",
    "tests/adjoint/pybridge/mock_adj_capi.c",
    "tests/adjoint/pybridge/layout_check.c",
    "tests/adjoint/pybridge/test_pybridge.py",
    "tests/adjoint/pybridge/run_pybridge_gate.py",
)


class _TrackingResult(unittest.TextTestResult):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.passed_methods = set()

    def addSuccess(self, test):
        super().addSuccess(test)
        self.passed_methods.add(test._testMethodName)


class _TrackingRunner(unittest.TextTestRunner):
    resultclass = _TrackingResult


def _find_compiler(tool):
    """Auto-locate toolchain compiler: $SWG_ENV/bin -> conda env -> PATH (O4)."""
    candidates = []
    swg_env = os.environ.get("SWG_ENV")
    if swg_env:
        candidates.append(os.path.join(swg_env, "bin", tool))
    candidates.append(os.path.expanduser(os.path.join("~", "src", "swan_gpu_env", "conda", "bin", tool)))
    for cand in candidates:
        if os.path.isfile(cand) and os.access(cand, os.X_OK):
            return os.path.realpath(cand)
    found = shutil.which(tool)
    if found:
        return os.path.realpath(found)
    raise FileNotFoundError(f"compiler {tool!r} not found in $SWG_ENV/bin, conda env, or PATH")


def _compiler_version(path):
    proc = subprocess.run([path, "--version"], capture_output=True, text=True)
    if proc.returncode != 0:
        return f"unknown (rc={proc.returncode})"
    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    return lines[0] if lines else "unknown"


def _run(cmd, *, cwd=_REPO_ROOT):
    proc = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"command failed (rc={proc.returncode}): {' '.join(cmd)}\n"
            f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
        )
    return proc.stdout


def _git_info():
    sha = _run(["git", "rev-parse", "HEAD"]).strip()
    branch = _run(["git", "rev-parse", "--abbrev-ref", "HEAD"]).strip()
    dirty = bool(_run(["git", "status", "--porcelain"]).strip())
    return sha, branch, dirty


def _count_pyc(root):
    count = 0
    for dirpath, dirnames, filenames in os.walk(root):
        if ".git" in dirnames:
            dirnames.remove(".git")
        for fn in filenames:
            if fn.endswith(".pyc") or fn.endswith(".pyo"):
                count += 1
    return count


def _build_all(build_dir, cc, cxx):
    mut_dir = os.path.join(build_dir, "mutants")
    os.makedirs(mut_dir, exist_ok=True)
    inc = os.path.join(_REPO_ROOT, "src", "adjoint", "abi")
    vmap = os.path.join(_REPO_ROOT, "src", "adjoint", "adjoint.map")
    mock_c = os.path.join(_REPO_ROOT, "tests", "adjoint", "pybridge", "mock_adj_capi.c")
    layout_c = os.path.join(_REPO_ROOT, "tests", "adjoint", "pybridge", "layout_check.c")

    common_c99 = [cc, "-std=c99", "-Wall", "-Wextra", "-Werror", "-pedantic", "-O2"]
    mock_so = os.path.join(build_dir, "libswg_adj_mock.so")
    _run(common_c99 + ["-pthread", "-fPIC", "-shared", f"-I{inc}", f"-Wl,--version-script={vmap}", mock_c, "-lm", "-o", mock_so])

    ubsan_so = os.path.join(build_dir, "libswg_adj_mock_ubsan.so")
    _run([
        cc, "-std=c99", "-Wall", "-Wextra", "-Werror", "-pedantic", "-O1", "-g",
        "-pthread", "-fPIC", "-shared", "-fsanitize=undefined", "-fno-sanitize-recover=all",
        f"-I{inc}", f"-Wl,--version-script={vmap}", mock_c, "-lm", "-lubsan", "-o", ubsan_so,
    ])

    layout_c99 = os.path.join(build_dir, "layout_check_c99")
    layout_cpp17 = os.path.join(build_dir, "layout_check_cpp17")
    _run(common_c99 + [f"-I{inc}", layout_c, "-o", layout_c99])
    _run([cxx, "-std=c++17", "-Wall", "-Wextra", "-Werror", "-pedantic", "-O2", "-x", "c++",
          f"-I{inc}", layout_c, "-o", layout_cpp17])

    mutant_sos = {}
    for name, defs, use_map in MUTANTS:
        out_so = os.path.join(mut_dir, f"libswg_adj_mut_{name}.so")
        cmd = common_c99 + ["-pthread", "-fPIC", "-shared", f"-I{inc}"] + list(defs)
        if use_map:
            cmd.append(f"-Wl,--version-script={vmap}")
        cmd += [mock_c, "-lm", "-o", out_so]
        _run(cmd)
        mutant_sos[name] = out_so

    return mock_so, ubsan_so, layout_c99, layout_cpp17, mutant_sos


def _run_ubsan_suite(build_dir, ubsan_so, expected_n_tests):
    """Execute the full test_pybridge suite against libswg_adj_mock_ubsan.so with halt_on_error=1."""
    env = dict(os.environ)
    env["SWG_PYBRIDGE_BUILD_DIR"] = build_dir
    env["SWG_PYBRIDGE_MOCK_LIB"] = ubsan_so
    env["UBSAN_OPTIONS"] = "halt_on_error=1:print_stacktrace=1"
    snippet = (
        "import json, sys, unittest; "
        f"s = unittest.TestLoader().discover({_THIS_DIR!r}, pattern='test_pybridge.py', top_level_dir={_THIS_DIR!r}); "
        "r = unittest.TextTestRunner(verbosity=0).run(s); "
        "print('UBSAN_SUMMARY ' + json.dumps({'run': r.testsRun, 'fail': len(r.failures), 'err': len(r.errors), 'skip': len(r.skipped), 'ok': r.wasSuccessful()})); "
        "sys.exit(0 if r.wasSuccessful() else 1)"
    )
    proc = subprocess.run(
        [sys.executable, "-I", "-B", "-c", snippet],
        cwd=_REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
    )
    combined = proc.stdout + "\n" + proc.stderr
    ubsan_hit = "runtime error:" in combined
    summary = {"run": 0, "fail": 0, "err": 0, "skip": 0, "ok": False}
    for line in proc.stdout.splitlines():
        if line.startswith("UBSAN_SUMMARY "):
            summary = EV.loads_strict(line[len("UBSAN_SUMMARY "):])
    passed = (
        proc.returncode == 0
        and not ubsan_hit
        and summary.get("ok") is True
        and summary.get("run") == expected_n_tests
        and summary.get("fail") == 0
        and summary.get("err") == 0
        and summary.get("skip") == 0
    )
    if not passed:
        print(f"UBSAN SUITE FAILED (rc={proc.returncode}, ubsan_hit={ubsan_hit}):\n{combined}", file=sys.stderr)
    return passed, int(summary.get("run", 0)), ubsan_hit


def main(argv=None):
    ap = argparse.ArgumentParser()
    default_data = os.environ.get("SWG_DATA", os.path.expanduser("~/src/swan_gpu_data"))
    ap.add_argument("--lane", default="diff-s3-abi-freeze")
    ap.add_argument("--build-dir", default=os.path.join(default_data, "diff-s3-abi-freeze", "build"))
    ap.add_argument("--receipt", default=os.path.join(default_data, "diff-s3-abi-freeze", "receipts", "s3_abi_freeze_summary.json"))
    ap.add_argument("--allow-dirty-dryrun", action="store_true",
                    help="Run on a dirty worktree for development only (NEVER emits verdict=PASS)")
    args = ap.parse_args(argv)

    os.makedirs(os.path.dirname(args.receipt), exist_ok=True)
    EV.unlink_stale(args.receipt)

    sha, branch, dirty = _git_info()
    if dirty and not args.allow_dirty_dryrun:
        print(f"ERROR: worktree is dirty at {sha}; commit cleanly before running acceptance gate!", file=sys.stderr)
        return 1

    cc = _find_compiler("gcc")
    cxx = _find_compiler("g++")
    compiler_info = {
        "cc_path": cc,
        "cc_version": _compiler_version(cc),
        "cxx_path": cxx,
        "cxx_version": _compiler_version(cxx),
    }

    mock_so, ubsan_so, layout_c99, layout_cpp17, mutant_sos = _build_all(args.build_dir, cc, cxx)
    os.environ["SWG_PYBRIDGE_BUILD_DIR"] = args.build_dir
    os.environ.pop("SWG_PYBRIDGE_MOCK_LIB", None)

    nm_out = _run(["nm", "-D", "--defined-only", mock_so])
    exported_syms = sorted(line.split()[-1] for line in nm_out.splitlines() if line.strip())

    c99_layout = EV.loads_strict(_run([layout_c99]))
    cpp17_layout = EV.loads_strict(_run([layout_cpp17]))
    layout_c99_cpp17_equal = c99_layout == cpp17_layout

    loader = unittest.TestLoader()
    suite = loader.discover(start_dir=_THIS_DIR, pattern="test_pybridge.py", top_level_dir=_THIS_DIR)
    runner = _TrackingRunner(verbosity=2)
    result = runner.run(suite)

    # Dynamically derive killed mutants & missing required checks from ACTUAL execution results (A14)!
    killed_mutants = [
        m for m, _defs, _map in MUTANTS
        if REQUIRED_MUTANT_TESTS[m] in result.passed_methods
    ]
    missing_mutant_tests = [
        REQUIRED_MUTANT_TESTS[m] for m, _defs, _map in MUTANTS
        if REQUIRED_MUTANT_TESTS[m] not in result.passed_methods
    ]
    missing_core_tests = [t for t in REQUIRED_CORE_TESTS if t not in result.passed_methods]

    ubsan_pass, ubsan_tests_run, ubsan_runtime_error = _run_ubsan_suite(args.build_dir, ubsan_so, result.testsRun)

    pyc_count = _count_pyc(_REPO_ROOT)
    n_run = result.testsRun
    n_fail = len(result.failures)
    n_err = len(result.errors)
    n_skip = len(result.skipped)
    all_checks_ok = (
        result.wasSuccessful()
        and n_run >= 125
        and n_fail == 0
        and n_err == 0
        and n_skip == 0
        and not missing_mutant_tests
        and not missing_core_tests
        and len(killed_mutants) == len(MUTANTS)
        and len(exported_syms) == 13
        and layout_c99_cpp17_equal
        and ubsan_pass
        and not ubsan_runtime_error
        and pyc_count == 0
    )
    if dirty:
        verdict = "FAIL_DIRTY"
    elif all_checks_ok:
        verdict = "PASS"
    else:
        verdict = "FAIL"

    src_digests = {rel: EV.sha256_file(os.path.join(_REPO_ROOT, rel)) for rel in OWNED_SOURCES}
    bin_digests = {
        "libswg_adj_mock.so": EV.sha256_file(mock_so),
        "libswg_adj_mock_ubsan.so": EV.sha256_file(ubsan_so),
        "layout_check_c99": EV.sha256_file(layout_c99),
        "layout_check_cpp17": EV.sha256_file(layout_cpp17),
    }
    for name, path in sorted(mutant_sos.items()):
        bin_digests[f"mutant_{name}"] = EV.sha256_file(path)

    doc = {
        "lane": args.lane,
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_commit": sha,
        "git_branch": branch,
        "git_dirty": dirty,
        "compiler": compiler_info,
        "abi_version": c99_layout["abi_version"],
        "c99_cpp17_layout_identical": layout_c99_cpp17_equal,
        "struct_sizes": {k: v["sizeof"] for k, v in sorted(c99_layout["structs"].items())},
        "exported_symbols": exported_syms,
        "exported_symbol_count": len(exported_syms),
        "framework_verified": {"torch_op": False, "jax_op": False},
        "mutants_compiled": [m[0] for m in MUTANTS],
        "mutants_compiled_and_killed": killed_mutants,
        "mutants_count": len(killed_mutants),
        "missing_mutant_tests": missing_mutant_tests,
        "missing_core_tests": missing_core_tests,
        "tests_run": n_run,
        "tests_passed": len(result.passed_methods),
        "tests_failed": n_fail,
        "tests_errors": n_err,
        "tests_skipped": n_skip,
        "ubsan_pass": ubsan_pass,
        "ubsan_tests_run": ubsan_tests_run,
        "ubsan_runtime_error": ubsan_runtime_error,
        "pyc_count": pyc_count,
        "sources_sha256": src_digests,
        "binaries_sha256": bin_digests,
        "verdict": verdict,
    }
    EV.atomic_dump_json(doc, args.receipt)
    rcpt_sha = EV.sha256_file(args.receipt)
    print(
        f"RECEIPT {args.receipt} sha256={rcpt_sha} verdict={verdict} "
        f"tests={len(result.passed_methods)}/{n_run} ubsan={ubsan_pass}({ubsan_tests_run}) "
        f"mutants={len(killed_mutants)}/{len(MUTANTS)} syms={len(exported_syms)} pyc={pyc_count}"
    )
    return 0 if (verdict == "PASS" or (args.allow_dirty_dryrun and all_checks_ok)) else 1


if __name__ == "__main__":
    sys.exit(main())
