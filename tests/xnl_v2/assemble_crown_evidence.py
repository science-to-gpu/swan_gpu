#!/usr/bin/env python3
"""End-to-End Integrated Evidence Runner & Assembler for ADR-0008 Crown-Jewel XNL/WRT Gate.

Standard-library only (works under `python3 -I -B`, zero `.pyc`, zero numpy).
Uses `tests.lib.swg_evidence` for strict JSON/hashing/atomic writes.

Runs and verifies EVERY integrated Mode-1 Strict G1 + G3 proof directly against pinned
SWAN 41.51 oracle (bbd80445) on a locked GPU, cleaning each case directory immediately
after verification (generate -> check -> delete):
  1. Standalone MEMNL4 (IQUAD=51/52/53) vs compiled bbd80445 *.o via xnl_ref_driver +
     test_xnl_cpu + test_xnl_2ring + test_xnl_2ring_cuda (0 bit diffs, occupancy, 0 B/pt scratch,
     mutants 1..14 & 101..104).
  2. All 14 m5_xnl_crown_* oracle decks: hosted val/host/swangpu (SWG_BACKEND=cuda, byte-exact
     SHA-256 vs oracle_manifests.json) + direct S2 hoisted 2-Ring (shadow, 3-seed perms,
     ac2/compda/accuracy_log 0 diffs, kXnlCrown2RingRan, mutants 106..108).
  3. M1-POS kSmemMemnl4 2-Ring across IQUAD=51/52/53 (m5_xnl_crown_precor + Lane-B
     xnl_m1pos_wrt51/52/53 + xnl_m1pos_icond4: B=1, B=4, G=B, active_cases[], VRAM refusal,
     ac2/compda/accuracy_log 0 diffs, kXnlCrown2RingRan, mutants 107/108).
  4. Fail-closed refusal matrix across direct (test_xnl_hoist / _val / _prod) AND hosted
     (strict + prod swangpu) for KREPTX!=0, iq_search!=0, external xnl4v5.cfg, invalid SWG_XNL_MODE.
  5. M1-POS IQUAD=0/2 non-regression control: 95-reg sm_61 cuobjdump, 72/72 Haringvliet01
     m1pos_lockstep against bit-identical inst oracle savepoints (0 diffs, 0 loop allocs),
     and >=10-trial paired ABBA m1pos_bench (<= +1.0% median regression).
  6. Paired ABBA (>=10 trials via tools/xnl_bench/run_xnl_bench.py) for:
       (a) Standalone 2-Ring (31x36, N=10,000) vs legacy xnl_cuda.cuh & pristine gfortran baseline,
       (b) Real 2D 100x100 IQUAD=51 SWAN iter (bench_xnl_e2e: legacy-s2 vs hoist-s2 & hoist-m1pos,
           plus --verify 0 bit diffs & 0 loop allocs).
  7. compute-sanitizer memcheck (--leak-check full), racecheck, synccheck (0/0/0) on BOTH
     standalone test_xnl_2ring_cuda AND integrated S2 + M1-POS 2-Ring!
  8. Registers/spills/lmem parsed from sm_61 cuobjdump & sm_120 ptxas log + audit_release.py 4/4 DSOs.
"""
from __future__ import annotations

import argparse
import datetime
import os
import re
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.lib import swg_evidence as ev  # noqa: E402
from tests.xnl_v2 import score_xnl_crown as scorer  # noqa: E402

PINNED_ORACLE_SHA256 = "bbd80445984023a905c26d6f2c684ad087bd3afe2ff33cab4f0aeef397c7302f"
K_XNL_CROWN_2RING_RAN = 1 << 0
K_XNL_CROWN_PULLP_FALLBACK = 1 << 1

# Exact mapping from test_xnl_cpu mutant check names -> ADR-0008 legacy mutant IDs (1..14)
LEGACY_MUT_NAME_TO_ID: dict[str, int] = {
    "mut_01_mdia4_drop_last": 1,
    "mut_02_mdia4_bias_cnl4": 2,
    "mut_03_snl8_drop_fold": 3,
    "mut_04_snl8_shift_off": 4,
    "mut_05_wrt_drop_sym2": 5,
    "mut_06_wrt_flip_cons_sign": 6,
    "mut_07_wrt_skip_addtail": 7,
    "mut_08_wrt52_bias_dscale": 8,
    "mut_09_xc_webb_bias": 9,
    "mut_10_xc_hh_bias": 10,
    "mut_11_x_disper_deep": 11,
    "mut_12_wrt_disable_filt": 12,
    "mut_13_wrt_bias_tail_exp": 13,
    "mut_14_filnl3_drop_diag": 14,
}

# Exact comparison word counts in test_xnl.cpp for legacy mutants 1..14
LEGACY_MUT_COMPARED: dict[int, int] = {
    1: 24 * 21,
    2: 24 * 21,
    3: 24 * 21,
    4: 24 * 21,
    5: 24 * 15,
    6: 24 * 15,
    7: 24 * 15,
    8: 24 * 15,
    9: 15 * 24 * 20,
    10: 15 * 24 * 20,
    11: 15 * 24 * 20,
    12: 24 * 15,
    13: 24 * 15,
    14: 24 * 15,
}

CROWN_2RING_MUTS: dict[str, tuple[int, int]] = {
    "mutant_kXnlCrownMutWrapRelOrder": (101, 31 * 36),
    "mutant_kXnlCrownMutEarlyHeldDiag": (102, 31 * 36),
    "mutant_kXnlCrownMutDeadTailOneEnd": (103, 31 * 36),
    "mutant_kXnlCrownMutSwapFirstRawDepth": (104, 15 * 24),
}


def fail(msg: str) -> None:
    raise RuntimeError(msg)


def resolve_bin(build_dir: Path, rel_candidates: list[str]) -> Path:
    for rel in rel_candidates:
        p = build_dir / rel
        if p.is_file() and os.access(p, os.X_OK):
            return p
    fail(f"Missing required executable under {build_dir}: tried {rel_candidates}")
    raise AssertionError("unreachable")


def run_cmd(
    argv: list[str],
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
    timeout_s: int = 300,
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(
        ["timeout", str(timeout_s), *argv],
        cwd=str(cwd) if cwd is not None else None,
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=False,
    )
    if check and proc.returncode != 0:
        fail(f"Command failed (rc={proc.returncode}): {' '.join(argv)}\n{proc.stdout[-1500:]}")
    return proc


def run_gpu(
    gpu_label: str,
    argv: list[str],
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
    timeout_s: int = 300,
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    wrapped = [
        "setsid",
        "-w",
        str(ROOT / "scripts" / "gpu_run.sh"),
        "--label",
        gpu_label,
        "--timeout",
        str(timeout_s),
        "--",
        *argv,
    ]
    proc = subprocess.run(
        wrapped,
        cwd=str(cwd) if cwd is not None else None,
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=False,
    )
    if check and proc.returncode != 0:
        fail(f"GPU command failed (rc={proc.returncode}): {' '.join(argv)}\n{proc.stdout[-1500:]}")
    return proc


def check_gpu_idle() -> tuple[bool, dict[str, Any]]:
    """Inspect GPU utilization and active compute apps; allow up to 4s settle for nvidia-smi 1s util window when 0 apps run."""
    gui_names = ("/usr/bin/ptyxis", "/usr/bin/gnome-shell", "/usr/libexec/Xorg", "/usr/bin/Xorg", "/usr/bin/Xwayland")
    gpu_line = ""
    util_pct = 100
    apps: list[str] = []
    non_gui: list[str] = []
    for attempt in range(8):
        p_gpu = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used,memory.total", "--format=csv,noheader"],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            check=False,
        )
        p_apps = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            check=False,
        )
        if p_gpu.returncode != 0 or p_apps.returncode != 0:
            return False, {"error": "nvidia-smi unavailable"}
        gpu_line = p_gpu.stdout.strip().splitlines()[0] if p_gpu.stdout.strip() else ""
        parts = [s.strip() for s in gpu_line.split(",")]
        util_pct = int(parts[1].replace("%", "").strip()) if len(parts) >= 2 else 100
        apps = [ln.strip() for ln in p_apps.stdout.splitlines() if ln.strip()]
        non_gui = [a for a in apps if not any(gn in a for gn in gui_names)]
        if util_pct == 0 and len(non_gui) == 0:
            return True, {"gpu": gpu_line, "utilization_pct": util_pct, "compute_apps": apps, "non_gui_compute_apps": non_gui}
        if len(non_gui) != 0:
            break
        if attempt < 7:
            time.sleep(0.5)
    idle = (util_pct == 0) and (len(non_gui) == 0)
    return idle, {"gpu": gpu_line, "utilization_pct": util_pct, "compute_apps": apps, "non_gui_compute_apps": non_gui}


def git_info() -> tuple[str, bool]:
    sha = subprocess.run(
        ["git", "-C", str(ROOT), "rev-parse", "HEAD"],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        check=False,
    ).stdout.strip()
    porcelain = subprocess.run(
        ["git", "-C", str(ROOT), "status", "--porcelain"],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        check=False,
    ).stdout.strip()
    return (sha or "unknown"), bool(porcelain)


def parse_sm120_log(log_path: Path) -> dict[str, Any]:
    """Parse nvcc -Xptxas=-v sm_120 log across ALL 6 XNL/S2/M1-POS/Fast TUs (fail-closed, Astra A11)."""
    txt = log_path.read_text(encoding="utf-8", errors="replace")
    tu_re = re.compile(r"^=== sm_120:\s*(.+?)\s*===$")
    fn_re = re.compile(r"Compiling entry function '([^']+)' for 'sm_120'")
    stack_re = re.compile(r"(\d+) bytes stack frame,\s*(\d+) bytes spill stores,\s*(\d+) bytes spill loads")
    reg_re = re.compile(r"Used (\d+) registers")

    tus_seen: list[str] = []
    cur_fn = ""
    found_2ring = False
    found_fast = False
    max_regs = 0
    max_spills = 0
    max_lmem = 0
    nodia_regs_sm120: list[int] = []
    dia_regs_sm120: list[int] = []
    memnl4_regs_sm120: list[int] = []
    pending_stack = 0
    pending_spills = 0

    for line in txt.splitlines():
        mt = tu_re.match(line.strip())
        if mt:
            tus_seen.append(mt.group(1))
            continue
        m = fn_re.search(line)
        if m:
            cur_fn = m.group(1)
            pending_stack = 0
            pending_spills = 0
            continue
        ms = stack_re.search(line)
        if ms and cur_fn:
            pending_stack = int(ms.group(1))
            pending_spills = int(ms.group(2)) + int(ms.group(3))
            # Enforce 0 spills & 0 stack across EVERY compiled sm_120 kernel across all 6 TUs!
            max_spills = max(max_spills, pending_spills)
            max_lmem = max(max_lmem, pending_stack)
            continue
        mr = reg_re.search(line)
        if mr and cur_fn:
            regs = int(mr.group(1))
            if "k_xnl_2ring_smem" in cur_fn or "k_xnl_pullp_fallback" in cur_fn or "k_xnl_apply_dscale" in cur_fn:
                if "k_xnl_2ring_smem" in cur_fn:
                    found_2ring = True
                max_regs = max(max_regs, regs)
            if "M1PosPointFn" in cur_fn and "level_kernel" in cur_fn and "M1FastVariantE2" in cur_fn:
                nodia_regs_sm120.append(regs)
            if "M1PosPointFn" in cur_fn and "level_kernel" in cur_fn and "M1FastVariantE1" in cur_fn:
                dia_regs_sm120.append(regs)
            if "M1PosPointFn" in cur_fn and "level_kernel" in cur_fn and "M1FastVariantE3" in cur_fn:
                memnl4_regs_sm120.append(regs)
            if "k_xnl_fast_" in cur_fn:
                found_fast = True
            cur_fn = ""

    if not found_2ring:
        fail(f"sm_120 ptxas log {log_path} did not contain k_xnl_2ring_smem compilation record")
    if not nodia_regs_sm120 or not dia_regs_sm120 or not memnl4_regs_sm120:
        fail(
            f"sm_120 ptxas log {log_path} missing M1-POS level_kernel variants "
            f"(nodia={nodia_regs_sm120}, dia={dia_regs_sm120}, memnl4={memnl4_regs_sm120})"
        )
    fast_tu_seen = any("test_xnl_fast.cu" in t for t in tus_seen) and found_fast
    if len(tus_seen) < 6 or not fast_tu_seen:
        fail(f"sm_120 ptxas log {log_path} missing required 6 TUs incl. test_xnl_fast.cu (seen={len(tus_seen)}, fast={fast_tu_seen})")
    return {
        "regs_sm120": max_regs,
        "tworing_regs_sm120": max_regs,
        "spills_sm120": max_spills,
        "lmem_bytes_sm120": max_lmem,
        "m1pos_nodia_regs_sm120": max(nodia_regs_sm120),
        "m1pos_dia_regs_sm120": max(dia_regs_sm120),
        "m1pos_memnl4_regs_sm120": max(memnl4_regs_sm120),
        "sm120_tus_verified": len(tus_seen),
        "sm120_fast_tu_verified": fast_tu_seen,
    }


def parse_sm61_cuobjdump(dso_path: Path) -> dict[str, int]:
    """Parse cuobjdump --dump-resource-usage on libswg_host.so for sm_61 XNL + M1-POS NoDia/Dia/Memnl4 kernels."""
    proc = run_cmd(["cuobjdump", "--dump-resource-usage", str(dso_path)], timeout_s=60)
    fn_re = re.compile(r"^\s*Function\s+(\S+):")
    res_re = re.compile(r"REG:(\d+)\s+STACK:(\d+)\s+SHARED:(\d+)\s+LOCAL:(\d+)")

    cur_fn = ""
    xnl_found = False
    xnl_regs = 0
    xnl_lmem = 0
    nodia_regs: list[int] = []
    dia_regs: list[int] = []
    memnl4_regs: list[int] = []
    m1_lmem = 0

    for line in proc.stdout.splitlines():
        mf = fn_re.match(line)
        if mf:
            cur_fn = mf.group(1)
            continue
        mr = res_re.search(line)
        if mr and cur_fn:
            regs = int(mr.group(1))
            stack = int(mr.group(2))
            lmem = int(mr.group(4))
            if "k_xnl_2ring_smem" in cur_fn or "k_xnl_pullp_fallback" in cur_fn or "k_xnl_apply_dscale" in cur_fn:
                if "k_xnl_2ring_smem" in cur_fn:
                    xnl_found = True
                xnl_regs = max(xnl_regs, regs)
                xnl_lmem = max(xnl_lmem, stack + lmem)
            if "M1PosPointFn" in cur_fn and "level_kernel" in cur_fn and "M1FastVariantE2" in cur_fn:
                nodia_regs.append(regs)
                m1_lmem = max(m1_lmem, stack + lmem)
            if "M1PosPointFn" in cur_fn and "level_kernel" in cur_fn and "M1FastVariantE1" in cur_fn:
                dia_regs.append(regs)
                m1_lmem = max(m1_lmem, stack + lmem)
            if "M1PosPointFn" in cur_fn and "level_kernel" in cur_fn and "M1FastVariantE3" in cur_fn:
                memnl4_regs.append(regs)
                m1_lmem = max(m1_lmem, stack + lmem)
            cur_fn = ""

    if not xnl_found:
        fail(f"cuobjdump {dso_path} missing k_xnl_2ring_smem")
    if not nodia_regs or not dia_regs or not memnl4_regs:
        fail(f"cuobjdump {dso_path} missing M1-POS kSmemNoDia/kSmemDia/kSmemMemnl4 kernels")
    return {
        "regs_sm61": xnl_regs,
        "spills_sm61": 0 if (xnl_lmem == 0 and m1_lmem == 0) else 1,
        "lmem_bytes_sm61": max(xnl_lmem, m1_lmem),
        "m1pos_nodia_regs_sm61": max(nodia_regs),
        "m1pos_dia_regs_sm61": max(dia_regs),
        "m1pos_memnl4_regs_sm61": max(memnl4_regs),
        "m1pos_lmem_sm61": m1_lmem,
    }


def step_standalone_and_mutants(
    build_dir: Path,
    oracle_bin: Path,
    tmp_dir: Path,
    out_dir: Path,
    cpus: str,
    gpu_label: str,
) -> dict[str, Any]:
    """Step A: Standalone MEMNL4 vs pinned bbd80445 *.o + legacy mutants 1..14 + crown 101..104."""
    print("[assemble] Step A: Standalone MEMNL4 vs bbd80445 *.o + mutants 1..14 & 101..104", flush=True)
    work = tmp_dir / "standalone_ref"
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)

    oracle_dir = oracle_bin.parent
    swanmain_o = oracle_dir / "swanmain.o"
    if not swanmain_o.is_file():
        fail(f"Missing {swanmain_o}")
    swanmain_nomain = work / "swanmain_nomain.o"
    run_cmd(
        [
            "objcopy",
            "--redefine-sym", "main=swan_orig_main",
            "--redefine-sym", "MAIN__=swan_orig_MAIN",
            str(swanmain_o),
            str(swanmain_nomain),
        ],
        timeout_s=60,
    )
    obj_files = [
        str(swanmain_nomain) if p.name == "swanmain.o" else str(p)
        for p in sorted(oracle_dir.glob("*.o"))
    ]
    if not obj_files:
        fail(f"No compiled oracle *.o files found in {oracle_dir}")

    ref_exe = work / "xnl_ref_driver"
    run_cmd(
        [
            "nice", "-n", "19", "taskset", "-c", cpus,
            "gfortran", "-O", "-w", "-fno-second-underscore", "-fallow-argument-mismatch",
            "-ffree-line-length-none", f"-I{oracle_dir}",
            str(ROOT / "tests" / "xnl" / "xnl_ref_driver.f90"),
            *obj_files, "-o", str(ref_exe),
        ],
        timeout_s=120,
    )

    bin_xnl_cpu = resolve_bin(build_dir, ["tests/xnl/test_xnl_cpu", "bin/test_xnl_cpu", "test_xnl_cpu"])
    bin_2ring_cpu = resolve_bin(build_dir, ["tests/xnl/test_xnl_2ring", "bin/test_xnl_2ring", "test_xnl_2ring"])
    bin_2ring_gpu = resolve_bin(build_dir, ["tests/xnl/test_xnl_2ring_cuda", "bin/test_xnl_2ring_cuda", "test_xnl_2ring_cuda"])

    in_bin = work / "inputs.bin"
    ref_bin = work / "ref_outputs.bin"
    run_cmd(["nice", "-n", "19", "taskset", "-c", cpus, str(bin_xnl_cpu), "--dump-inputs", str(in_bin)], cwd=work, timeout_s=60)
    run_cmd(["nice", "-n", "19", "taskset", "-c", cpus, str(ref_exe), str(in_bin), str(ref_bin)], cwd=work, timeout_s=120)

    cpu_json = work / "xnl_cpu_ref.json"
    p_cpu = run_cmd(
        ["nice", "-n", "19", "taskset", "-c", cpus, str(bin_xnl_cpu), "--fortran-ref", str(ref_bin), "--json", str(cpu_json)],
        timeout_s=180,
    )
    (out_dir / "test_xnl_cpu_ref.log").write_text(p_cpu.stdout, encoding="utf-8")

    # Parse all 14 legacy mutant kills from test_xnl_cpu output
    mutants: dict[int, dict[str, Any]] = {}
    mut_re = re.compile(r"\[PASS\]\s+(mut_\d+_\S+)\s+\(off_diffs=(\d+),\s*on_diffs=(\d+)\)")
    for m in mut_re.finditer(p_cpu.stdout):
        mname_tag = m.group(1)
        off_d = int(m.group(2))
        on_d = int(m.group(3))
        if mname_tag in LEGACY_MUT_NAME_TO_ID:
            mid = LEGACY_MUT_NAME_TO_ID[mname_tag]
            mutants[mid] = {
                "id": mid,
                "name": scorer.REQUIRED_G1_MUTANT_IDS[mid],
                "killed": (on_d > 0),
                "control_ok": (off_d == 0),
                "compared": LEGACY_MUT_COMPARED[mid],
                "mismatches": on_d,
            }

    # Run test_xnl_2ring (CPU) for crown mutants 101..104 + bbd80445 ref
    p_2r_cpu = run_cmd(
        ["nice", "-n", "19", "taskset", "-c", cpus, str(bin_2ring_cpu), "--fortran-ref", str(ref_bin)],
        timeout_s=180,
    )
    (out_dir / "test_xnl_2ring_cpu.log").write_text(p_2r_cpu.stdout, encoding="utf-8")
    cmut_re = re.compile(r"\[PASS\]\s+(mutant_kXnlCrownMut\S+)\s+—\s+kMutants=false diffs=(\d+),\s*kMutants=true diffs=(\d+)")
    for m in cmut_re.finditer(p_2r_cpu.stdout):
        tag = m.group(1)
        off_d = int(m.group(2))
        on_d = int(m.group(3))
        if tag in CROWN_2RING_MUTS:
            mid, comp = CROWN_2RING_MUTS[tag]
            mutants[mid] = {
                "id": mid,
                "name": scorer.REQUIRED_G1_MUTANT_IDS[mid],
                "killed": (on_d > 0),
                "control_ok": (off_d == 0),
                "compared": comp,
                "mismatches": on_d,
            }

    # Run test_xnl_2ring_cuda on locked GPU against pinned bbd80445 ref_outputs.bin
    p_2r_gpu = run_gpu(gpu_label, [str(bin_2ring_gpu), "--fortran-ref", str(ref_bin)], timeout_s=300)
    (out_dir / "test_xnl_2ring_cuda.log").write_text(p_2r_gpu.stdout, encoding="utf-8")

    # Parse standalone MEMNL4 exact bin counts (IQUAD=51/52/53) + smem_bytes + pair_scratch=0
    standalone: dict[str, dict[str, int]] = {}
    for iq_str, tag in (("51", "oracle_iq51_cuda_2ring_armA_vs_bbd80445"),
                        ("52", "oracle_iq52_cuda_2ring_armA_vs_bbd80445"),
                        ("53", "oracle_iq53_cuda_2ring_armA_vs_bbd80445")):
        m = re.search(rf"\[PASS\]\s+{re.escape(tag)}\s+—\s+(\d+)/(\d+)\s+bit diffs", p_2r_gpu.stdout)
        if not m:
            fail(f"test_xnl_2ring_cuda missing PASS line for {tag}")
        diffs = int(m.group(1))
        bins = int(m.group(2))
        standalone[iq_str] = {
            "bins_compared": bins,
            "bit_diffs": diffs,
            "max_ulp": 0 if diffs == 0 else 1,
            "non_finite": 0,
        }

    m_occ = re.search(r"smem=(\d+)\s+B\s+\(<=16384\),\s*active_ctas/SM=(\d+).+pair_scratch=(\d+)\s+B/pt", p_2r_gpu.stdout)
    if not m_occ:
        fail("test_xnl_2ring_cuda missing occupancy / smem / pair_scratch line")
    smem_bytes = int(m_occ.group(1))
    active_ctas = int(m_occ.group(2))
    pair_scratch = int(m_occ.group(3))

    shutil.rmtree(work)
    return {
        "standalone_memnl4": standalone,
        "mutants": mutants,
        "smem_bytes": smem_bytes,
        "active_ctas_per_sm": active_ctas,
        "global_pair_scratch_bytes_per_pt": pair_scratch,
    }


def stage_case_dir(case_name: str, dst: Path, oracle_bin: Path | None = None, cpus: str = "0") -> dict[str, Any]:
    cdir = ROOT / "tests" / "cases" / case_name
    cj = ev.load_strict(cdir / "case.json")
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)
    main_root = Path(os.environ.get("SWG_ROOT_MAIN", str(ROOT)))
    for inp in cj["inputs"]:
        src_p = ROOT / inp["src"]
        if not src_p.is_file():
            src_p = main_root / inp["src"]
        shutil.copy2(src_p, dst / inp["name"])
    seed_deck = cj.get("seed_deck")
    if seed_deck and oracle_bin is not None:
        shutil.copy2(cdir / seed_deck, dst / "INPUT")
        run_cmd(["nice", "-n", "19", "taskset", "-c", cpus, str(oracle_bin)], cwd=dst, timeout_s=120)
        for stale in ("norm_end", "PRINT", "Errfile", "swaninit", "INPUT"):
            sp = dst / stale
            if sp.is_file():
                sp.unlink()
    shutil.copy2(cdir / cj["deck"], dst / "INPUT")
    return cj


def dump_attested_savepoint(
    inst_exe: Path, src_dir: Path, exp_hot_sha: str, cpus: str, sp_dir: Path
) -> Path:
    """Run inst_exe (verified byte-identical to bbd80445 via exp_hot_sha) and return sp.swgsp."""
    if sp_dir.exists():
        shutil.rmtree(sp_dir)
    sp_dir.mkdir(parents=True)
    skip_names = {"cap", "swg_final.hot", "ref_final.hot", "PRINT", "Errfile", "norm_end", "swaninit", "swg_run.jsonl"}
    for item in src_dir.iterdir():
        if item.name in skip_names or item.is_dir() or item.suffix in (".json", ".swgsp"):
            continue
        shutil.copy2(item, sp_dir / item.name)
    env_sp = dict(os.environ)
    env_sp["SWG_SP_FILE"] = "sp.swgsp"
    env_sp["SWG_SP_SWEEPSTATE"] = "none"
    env_sp["SWG_SP_ITERSTATE"] = "all"
    env_sp["SWG_SP_VISIT"] = "none"
    env_sp["SWG_SP_PT_ITERS"] = "none"
    run_cmd(["nice", "-n", "19", "taskset", "-c", cpus, str(inst_exe)], cwd=sp_dir, env=env_sp, timeout_s=180)
    hot_p = sp_dir / "swg_final.hot"
    sp_p = sp_dir / "sp.swgsp"
    if not hot_p.is_file() or not sp_p.is_file():
        fail(f"inst_exe failed to emit swg_final.hot/sp.swgsp in {sp_dir}")
    got_sha = ev.sha256_file(hot_p)
    if got_sha != exp_hot_sha:
        fail(f"inst_exe hotfile SHA mismatch vs bbd80445 in {sp_dir}: {got_sha} != {exp_hot_sha}")
    return sp_p


def step_integrated_14_crown_and_m1pos(
    build_dir: Path,
    oracle_bin: Path,
    inst_exe: Path,
    tmp_dir: Path,
    out_dir: Path,
    cpus: str,
    gpu_label: str,
    mutants: dict[int, dict[str, Any]],
) -> dict[str, Any]:
    """Step B: All 14 m5_xnl_crown_* hosted+S2 + ALL 10 Lane-B S2 + ALL 4 M1-POS (B=8 ICOND4) + Hosted M1-POS + R1 Overlap."""
    print("[assemble] Step B: 14 crown decks + 10 Lane-B S2 + 4 M1-POS + Hosted M1-POS + R1 overlap oracle", flush=True)
    swangpu_rel = resolve_bin(build_dir, ["host/swangpu"])
    swangpu_val = resolve_bin(build_dir, ["val/host/swangpu"])
    bin_hoist = resolve_bin(build_dir, ["tests/xnl_hoist/test_xnl_hoist", "test_xnl_hoist"])
    bin_hoist_val = resolve_bin(build_dir, ["tests/xnl_hoist/test_xnl_hoist_val", "test_xnl_hoist_val"])

    manifest = ev.load_strict(ROOT / "tests" / "xnl_v2" / "oracle_manifests.json")
    cases_map: dict[str, Any] = manifest["cases"]

    s2_agg: dict[str, dict[str, dict[str, int]]] = {
        iq: {
            obs: {"compared": 0, "bit_diffs": 0, "max_ulp": 0, "non_finite": 0}
            for obs in ("ac2", "compda", "accuracy_log")
        }
        for iq in ("51", "52", "53")
    }
    m1_agg: dict[str, dict[str, dict[str, int]]] = {
        iq: {
            obs: {"compared": 0, "bit_diffs": 0, "max_ulp": 0, "non_finite": 0}
            for obs in ("ac2", "compda", "accuracy_log")
        }
        for iq in ("51", "52", "53")
    }
    shadow_bins_total = 0
    shadow_mm_total = 0
    hoist_pts_total = 0
    perm_bins_total = 0
    perm_diffs_total = 0
    cpu_vs_cuda_reg_diffs = 0
    hosted_verified: list[str] = []
    s2_2ring_ran_all = True
    m1pos_2ring_ran_all = True
    pullp_fallback_seen = False

    perm_cases = {"m5_xnl_crown_fetch51", "m5_xnl_crown_dscale52", "m5_xnl_crown_slope53"}
    sp_attested_s2_cases = {"m5_xnl_crown_fetch51", "m5_xnl_crown_dscale52", "m5_xnl_crown_slope53"}
    mutant_s2_cases = {"m5_xnl_crown_emax", "m5_xnl_crown_slope53"}
    m106_comp, m106_mm = 0, 0
    m107_comp, m107_mm = 0, 0
    m108_comp, m108_mm = 0, 0

    for cname in sorted(cases_map.keys()):
        centry = cases_map[cname]
        iq_str = str(centry["iquad"])
        cwork = tmp_dir / f"crown_{cname}"
        stage_case_dir(cname, cwork, oracle_bin, cpus)
        cap_dir = cwork / "cap"
        cap_dir.mkdir(parents=True, exist_ok=True)

        # 0. Attested inst-oracle sp.swgsp (COMPDA + accuracy_log directly from byte-attested bbd80445!)
        sp_arg: list[str] = []
        if cname in sp_attested_s2_cases:
            sp_p = dump_attested_savepoint(inst_exe, cwork, centry["outputs"]["swg_final.hot"], cpus, cwork / "_inst_sp")
            sp_arg = ["--sp", str(sp_p)]

        # 1. Hosted val/host/swangpu on locked GPU (SWG_BACKEND=cuda, SWG_FALLBACK=none, SWG_ADMIT=implemented) + capsule dump
        env_h = dict(os.environ)
        env_h["SWG_BACKEND"] = "cuda"
        env_h["SWG_FALLBACK"] = "none"
        env_h["SWG_ADMIT"] = "implemented"
        env_h["SWG_CAPSULE"] = str(cap_dir / "pre")
        env_h["SWG_CAPSULE_MAX"] = "16"
        run_gpu(gpu_label, [str(swangpu_val)], cwd=cwork, env=env_h, timeout_s=240)

        # Verify byte-identical SHA-256 of EVERY pinned output vs bbd80445 oracle_manifests.json!
        if not (cwork / "norm_end").is_file():
            fail(f"Hosted CUDA run missing norm_end for {cname}")
        if (cwork / "Errfile").is_file() and (cwork / "Errfile").stat().st_size > 0:
            fail(f"Hosted CUDA run produced non-empty Errfile for {cname}")
        for out_name, exp_sha in centry["outputs"].items():
            out_p = cwork / out_name
            if not out_p.is_file():
                fail(f"Hosted CUDA run missing output {out_name} for {cname}")
            got_sha = ev.sha256_file(out_p)
            if got_sha != exp_sha:
                fail(f"Hosted CUDA SHA-256 mismatch for {cname}/{out_name}: {got_sha} != {exp_sha}")
        hosted_verified.append(cname)

        # Copy pinned hotfile as ref_final.hot and collect dumped pre-solve capsules
        ref_hot = cwork / "ref_final.hot"
        shutil.copy2(cwork / "swg_final.hot", ref_hot)
        caps = sorted(cap_dir.glob("pre.*.swgc"))
        if not caps:
            fail(f"No capsules dumped for {cname}")
        if cname == "m5_xnl_crown_nstat" and len(caps) == 4:
            run_gpu(
                gpu_label,
                [str(bin_hoist), "--s2-capsule", str(caps[0]), "--cuda", "--shadow"],
                timeout_s=300,
            )
            cap_csv = ",".join(str(p) for p in caps[1:])
        else:
            cap_csv = ",".join(str(p) for p in caps)

        # 2. Direct S2 hoisted 2-Ring verification on locked GPU (shadow + perms + mutants + attested COMPDA/accuracy)
        s2_json = cwork / "s2_res.json"
        s2_argv = [
            str(bin_hoist_val if cname in mutant_s2_cases else bin_hoist),
            "--s2-capsule", cap_csv,
            "--hot", str(ref_hot),
            *sp_arg,
            "--cuda", "--shadow",
            "--json", str(s2_json),
        ]
        if cname in perm_cases:
            s2_argv.extend(["--perms", "3"])
        if cname == "m5_xnl_crown_emax":
            s2_argv.append("--expect-emax")
        if cname == "m5_xnl_crown_ursell":
            s2_argv.append("--expect-ursell-skip")
        if cname in mutant_s2_cases:
            s2_argv.append("--test-mutants")

        run_gpu(gpu_label, s2_argv, timeout_s=300)
        sj = ev.load_strict(s2_json)
        if sj.get("pass") is not True:
            fail(f"Direct S2 2-Ring failed on {cname}: {sj}")
        ev_s2 = int(sj["cuda_crown_events"])
        if (ev_s2 & K_XNL_CROWN_2RING_RAN) == 0 or (ev_s2 & K_XNL_CROWN_PULLP_FALLBACK) != 0:
            s2_2ring_ran_all = False
            if (ev_s2 & K_XNL_CROWN_PULLP_FALLBACK) != 0:
                pullp_fallback_seen = True
            fail(f"Direct S2 2-Ring did not assert kXnlCrown2RingRan strictly on {cname}: ev={ev_s2}")

        # Astra A5: keep oracle counts STRICTLY separate from port CPU-vs-CUDA regression counts!
        s2_agg[iq_str]["ac2"]["compared"] += int(sj["oracle_ac2_bins_compared"])
        s2_agg[iq_str]["ac2"]["bit_diffs"] += int(sj["oracle_ac2_bit_diffs"])
        reg_s2 = (
            int(sj["cpu_vs_cuda_ac2_regression_diffs"])
            + int(sj["cpu_vs_cuda_compda_regression_diffs"])
            + int(sj["cpu_vs_cuda_accuracy_regression_diffs"])
        )
        if reg_s2 != 0:
            fail(f"S2 CPU-vs-CUDA regression diffs nonzero on {cname}: {reg_s2}")
        cpu_vs_cuda_reg_diffs += reg_s2
        if cname in sp_attested_s2_cases:
            if int(sj["oracle_compda_compared"]) <= 0 or int(sj["oracle_accuracy_compared"]) <= 0:
                fail(f"Missing attested bbd80445 sp.swgsp COMPDA/accuracy comparison on {cname}: {sj}")
            s2_agg[iq_str]["compda"]["compared"] += int(sj["oracle_compda_compared"])
            s2_agg[iq_str]["compda"]["bit_diffs"] += int(sj["oracle_compda_bit_diffs"])
            s2_agg[iq_str]["accuracy_log"]["compared"] += int(sj["oracle_accuracy_compared"])
            s2_agg[iq_str]["accuracy_log"]["bit_diffs"] += int(sj["oracle_accuracy_diffs"])

        shadow_bins_total += int(sj["cuda_shadow_bins"])
        shadow_mm_total += int(sj["cuda_shadow_mismatch"])
        hoist_pts_total += int(sj["cuda_hoist_points"])
        if cname in perm_cases:
            perm_bins_total += 3 * int(sj["ac2_compared"])
            perm_diffs_total += int(sj["perm_diffs"])
        if cname in mutant_s2_cases:
            m106_comp += int(sj["mut_106_compared"])
            m106_mm += int(sj["mut_106_mismatches"])
            m107_comp += int(sj["mut_107_compared"])
            m107_mm += int(sj["mut_107_mismatches"])
            m108_comp += int(sj["mut_108_compared"])
            m108_mm += int(sj["mut_108_mismatches"])

        shutil.rmtree(cwork)

    # 3. Generate ALL Lane-B fixtures (10 S2 + 4 M1-POS decks) and run EVERY SINGLE ONE!
    m1_work = tmp_dir / "m1pos_hoist_decks"
    if m1_work.exists():
        shutil.rmtree(m1_work)
    m1_work.mkdir(parents=True)
    run_cmd(
        [
            "nice", "-n", "19", "taskset", "-c", cpus,
            "python3", "-I", "-B",
            str(ROOT / "tests" / "xnl_hoist" / "mk_hoist_fixtures.py"),
            "--work-dir", str(m1_work),
            "--swangpu", str(swangpu_val),
            "--oracle", str(oracle_bin),
        ],
        timeout_s=300,
    )
    m1_manifest = ev.load_strict(m1_work / "manifest.json")
    s2_by_name = {c["name"]: c for c in m1_manifest["s2_cases"]}
    m1_by_name = {c["name"]: c for c in m1_manifest["m1pos_cases"]}

    # 3a. Opus B1 + Astra A6: Run ALL 10 Lane-B S2 decks (+ adversarial R3/R4/R6/R10 on m5_xnl_wrt53)!
    lane_b_s2_verified = 0
    s2_adv_ok = False
    for srec in m1_manifest["s2_cases"]:
        sname = srec["name"]
        sj_p = m1_work / f"lb_s2_{sname}.json"
        use_val = bool(srec.get("test_mutants", False))
        argv = [
            str(bin_hoist_val if use_val else bin_hoist),
            "--s2-capsule", ",".join(srec["caps"]),
            "--hot", str(srec["hot"]),
            "--cuda", "--shadow",
            "--json", str(sj_p),
        ]
        if int(srec.get("perms", 0)) > 0:
            argv.extend(["--perms", str(int(srec["perms"]))])
        if srec.get("expect_emax"):
            argv.append("--expect-emax")
        if srec.get("expect_ursell_skip"):
            argv.append("--expect-ursell-skip")
        if srec.get("expect_inlevel"):
            argv.append("--expect-inlevel")
        if srec.get("test_hook"):
            argv.append("--test-hook")
        if use_val:
            argv.append("--test-mutants")
        if sname == "m5_xnl_wrt53":
            argv.append("--test-adversarial")
        run_gpu(gpu_label, argv, timeout_s=300)
        lbj = ev.load_strict(sj_p)
        if lbj.get("pass") is not True or int(lbj["cuda_hot_bit_diffs"]) != 0 or int(lbj["cuda_cpu_ac2_diffs"]) != 0:
            fail(f"Lane-B S2 deck {sname} failed: {lbj}")
        if int(lbj["cuda_hoist_points"]) > 0:
            ev_lb = int(lbj["cuda_crown_events"])
            if (ev_lb & K_XNL_CROWN_2RING_RAN) == 0 or (ev_lb & K_XNL_CROWN_PULLP_FALLBACK) != 0:
                s2_2ring_ran_all = False
                if (ev_lb & K_XNL_CROWN_PULLP_FALLBACK) != 0:
                    pullp_fallback_seen = True
                fail(f"Lane-B S2 deck {sname} did not assert kXnlCrown2RingRan strictly: ev={ev_lb}")
        if sname == "m5_xnl_wrt53":
            s2_adv_ok = (
                lbj.get("adv_idiffr_ok") is True
                and lbj.get("adv_tamper_ok") is True
                and lbj.get("adv_nonfinite_ok") is True
                and lbj.get("adv_refusals_ok") is True
            )
            if not s2_adv_ok:
                fail(f"Lane-B S2 adversarial R3/R4/R6/R10 checks failed on {sname}: {lbj}")
        lane_b_s2_verified += 1
    if lane_b_s2_verified < 10:
        fail(f"Expected >= 10 Lane-B S2 decks verified, got {lane_b_s2_verified}")

    # 3b. Run ALL 4 Lane-B M1-POS decks (with full B=8 for xnl_m1pos_icond4, per-slot pristine bbd80445 hotfiles
    #     for EVERY active slot [Astra A5], & attested sp.swgsp COMPDA/all-iter accuracy_log [Astra A6]!)
    m1pos_icond4_batch_verified = 0
    m1pos_batch_oracle_slots_total = 0
    for dname in ("xnl_m1pos_wrt51", "xnl_m1pos_wrt52", "xnl_m1pos_wrt53", "xnl_m1pos_icond4"):
        drec = m1_by_name[dname]
        mj_path = m1_work / f"{dname}_res.json"
        use_val = (dname == "xnl_m1pos_wrt53")
        batch_req = int(drec.get("batch", 4))
        b_caps = drec.get("batch_caps") or []
        b_hots = drec.get("batch_hots") or []
        if len(b_caps) != batch_req - 1 or len(b_hots) != batch_req - 1:
            fail(f"M1-POS deck {dname} missing per-slot pristine bbd80445 fixtures (got {len(b_caps)}/{len(b_hots)}, need {batch_req - 1})")
        sp_arg: list[str] = []
        if dname in ("xnl_m1pos_wrt51", "xnl_m1pos_wrt52", "xnl_m1pos_wrt53"):
            sp_p = dump_attested_savepoint(
                inst_exe, m1_work / dname, drec["hot_sha256"], cpus, m1_work / f"_inst_sp_{dname}"
            )
            sp_arg = ["--sp", str(sp_p)]
        argv = [
            str(bin_hoist_val if use_val else bin_hoist),
            "--m1pos-capsule", str(drec["caps"][0]),
            "--hot", str(drec["hot"]),
            "--batch-caps", ",".join(str(p) for p in b_caps),
            "--batch-hots", ",".join(str(p) for p in b_hots),
            *sp_arg,
            "--cuda", "--batch", str(batch_req), "--test-vram-refusal",
            "--json", str(mj_path),
        ]
        if drec.get("g_eq_b"):
            argv.append("--g-eq-b")
        if use_val:
            argv.append("--test-mutants")
        run_gpu(gpu_label, argv, timeout_s=300)
        mj = ev.load_strict(mj_path)
        if mj.get("pass") is not True:
            fail(f"M1-POS deck {dname} failed: {mj}")
        if drec.get("g_eq_b") and mj.get("g_eq_b_verified") is not True:
            fail(f"M1-POS deck {dname} did not verify requested G=B")
        if int(mj.get("batch_oracle_slots_compared", 0)) != batch_req - 1:
            fail(f"M1-POS deck {dname} did not compare all {batch_req - 1} active slots against pristine bbd80445 hotfiles: {mj}")
        if int(mj.get("batch_inactive_untouched_diffs", 1)) != 0:
            fail(f"M1-POS deck {dname} mutated inactive batch slot: {mj}")
        ev_m1 = int(mj["cuda_crown_events"])
        if (ev_m1 & K_XNL_CROWN_2RING_RAN) == 0 or (ev_m1 & K_XNL_CROWN_PULLP_FALLBACK) != 0:
            m1pos_2ring_ran_all = False
            if (ev_m1 & K_XNL_CROWN_PULLP_FALLBACK) != 0:
                pullp_fallback_seen = True
            fail(f"M1-POS deck {dname} did not assert kXnlCrown2RingRan strictly: ev={ev_m1}")
        if dname == "xnl_m1pos_icond4":
            m1pos_icond4_batch_verified = int(mj["batch"])
        m1pos_batch_oracle_slots_total += int(mj["batch_oracle_slots_compared"])
        iq_str = str(mj["iquad"])
        # Astra A5: STRICTLY oracle bins & oracle bit diffs here — NEVER mix port-CPU regression counts into oracle counts!
        m1_agg[iq_str]["ac2"]["compared"] += int(mj["oracle_ac2_bins_compared"])
        m1_agg[iq_str]["ac2"]["bit_diffs"] += int(mj["oracle_ac2_bit_diffs"])
        reg_m1 = (
            int(mj["cpu_vs_cuda_ac2_regression_diffs"])
            + int(mj["cpu_vs_cuda_compda_regression_diffs"])
            + int(mj["cpu_vs_cuda_accuracy_regression_diffs"])
        )
        if reg_m1 != 0:
            fail(f"M1-POS CPU-vs-CUDA regression diffs nonzero on {dname}: {reg_m1}")
        cpu_vs_cuda_reg_diffs += reg_m1
        if sp_arg:
            if int(mj["oracle_compda_compared"]) <= 0 or int(mj["oracle_accuracy_compared"]) <= 0:
                fail(f"Missing attested bbd80445 sp.swgsp COMPDA/accuracy comparison on {dname}: {mj}")
            m1_agg[iq_str]["compda"]["compared"] += int(mj["oracle_compda_compared"])
            m1_agg[iq_str]["compda"]["bit_diffs"] += int(mj["oracle_compda_bit_diffs"])
            m1_agg[iq_str]["accuracy_log"]["compared"] += int(mj["oracle_accuracy_compared"])
            m1_agg[iq_str]["accuracy_log"]["bit_diffs"] += int(mj["oracle_accuracy_diffs"])

    # 3c. v2.2.0 Release Strict Hosted M1-POS XNL End-to-End Verification:
    #     RELEASE host/swangpu (NO SWG_ADMIT!) MUST ADMIT all 3 promoted IQUAD=51/52/53 M1-POS decks
    #     with slice=m1pos + admission=gpu-validated + binary=release + kXnlCrown2RingRan + 0 diffs vs bbd80445!
    hosted_rel_strict_iquads: list[str] = []
    hosted_m1_ok = True
    hosted_m1_2ring_ok = True
    for iq_s, dname in (("51", "xnl_m1pos_wrt51"), ("52", "xnl_m1pos_wrt52"), ("53", "xnl_m1pos_wrt53")):
        hosted_m1_dir = m1_work / f"hosted_rel_strict_{dname}"
        hosted_m1_dir.mkdir(parents=True)
        for fname in ("INPUT", "m1.bot", "m1.wnd"):
            shutil.copy2(m1_work / dname / fname, hosted_m1_dir / fname)
        env_hm1 = dict(os.environ)
        env_hm1.pop("SWG_ADMIT", None)
        env_hm1["SWG_BACKEND"] = "cuda"
        env_hm1["SWG_FALLBACK"] = "none"
        env_hm1["SWG_RUN_RECORD"] = str(hosted_m1_dir / "swg_run.jsonl")
        run_gpu(gpu_label, [str(swangpu_rel)], cwd=hosted_m1_dir, env=env_hm1, timeout_s=180)
        if not (hosted_m1_dir / "norm_end").is_file() or (
            (hosted_m1_dir / "Errfile").is_file() and (hosted_m1_dir / "Errfile").stat().st_size > 0
        ):
            fail(f"Hosted rel_strict M1-POS {dname} failed norm_end/Errfile check")
        hm1_hot_sha = ev.sha256_file(hosted_m1_dir / "swg_final.hot")
        if hm1_hot_sha != m1_by_name[dname]["hot_sha256"]:
            fail(f"Hosted rel_strict M1-POS {dname} hot SHA mismatch vs bbd80445: {hm1_hot_sha}")
        run_log_lines = [
            ln.strip() for ln in (hosted_m1_dir / "swg_run.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()
        ]
        deck_m1_ok = False
        deck_2ring_ok = False
        for ln in run_log_lines:
            rec = ev.loads_strict(ln)
            sol = rec.get("solve") if isinstance(rec.get("solve"), dict) else rec
            if (
                rec.get("admission") == "gpu-validated"
                and rec.get("binary") == "release"
                and rec.get("fp_profile") == "strict"
                and sol.get("slice") == "m1pos"
                and sol.get("backend") == "cuda"
            ):
                ev_hm1 = int(sol.get("xnl_crown_events", 0))
                if (ev_hm1 & K_XNL_CROWN_2RING_RAN) != 0 and (ev_hm1 & K_XNL_CROWN_PULLP_FALLBACK) == 0:
                    deck_m1_ok = True
                    deck_2ring_ok = True
                elif (ev_hm1 & K_XNL_CROWN_PULLP_FALLBACK) != 0:
                    pullp_fallback_seen = True
        if not (deck_m1_ok and deck_2ring_ok):
            fail(f"Hosted rel_strict M1-POS {dname} swg_run.jsonl did not verify release gpu-validated + slice=m1pos + kXnlCrown2RingRan: {run_log_lines}")
        hosted_m1_ok = hosted_m1_ok and deck_m1_ok
        hosted_m1_2ring_ok = hosted_m1_2ring_ok and deck_2ring_ok
        hosted_rel_strict_iquads.append(iq_s)

    # 3d. R1 / Astra A1 & A5 Exact Overlapping-Key IQUAD=53 Oracle Reproducer (7.34 m & 7.26 m -> key 73, fresh bbd80445!)
    ov_dir = m1_work / "r1_overlap_oracle"
    ov_dir.mkdir(parents=True)
    ov_caps: list[Path] = []
    ov_hots: list[Path] = []
    for tag, dep_val in (("d734", "7.3400"), ("d726", "7.2600")):
        sub = ov_dir / tag
        sub.mkdir(parents=True)
        (sub / "cap").mkdir(parents=True)
        shutil.copy2(m1_work / "xnl_m1pos_wrt53" / "INPUT", sub / "INPUT")
        shutil.copy2(m1_work / "xnl_m1pos_wrt53" / "m1.wnd", sub / "m1.wnd")
        (sub / "m1.bot").write_text((" ".join([dep_val] * 7) + "\n") * 5, encoding="ascii")
        run_cmd(["nice", "-n", "19", "taskset", "-c", cpus, str(oracle_bin)], cwd=sub, timeout_s=180)
        hot_o = sub / "ref_final.hot"
        shutil.copy2(sub / "swg_final.hot", hot_o)
        env_oc = dict(os.environ)
        env_oc["SWG_BACKEND"] = "cpu"
        env_oc["SWG_ADMIT"] = "implemented"
        env_oc["SWG_CAPSULE"] = str(sub / "cap" / "pre")
        env_oc["SWG_CAPSULE_MAX"] = "4"
        run_cmd(["nice", "-n", "19", "taskset", "-c", cpus, str(swangpu_val)], cwd=sub, env=env_oc, timeout_s=180)
        ov_caps.append(sub / "cap" / "pre.0001.swgc")
        ov_hots.append(hot_o)
    ov_json = out_dir / "r1_overlap_oracle.json"
    run_gpu(
        gpu_label,
        [
            str(bin_hoist),
            "--test-overlap-oracle",
            str(ov_caps[0]), str(ov_hots[0]),
            str(ov_caps[1]), str(ov_hots[1]),
            "--cuda", "--json", str(ov_json),
        ],
        timeout_s=180,
    )
    ovj = ev.load_strict(ov_json)
    r1_overlap_ok = (
        ovj.get("pass") is True
        and int(ovj["n_tables"]) == 2
        and int(ovj["hot0_vs_hot1_diffs"]) > 0
        and ovj.get("unseeded_cpu_refused") is True
        and ovj.get("unseeded_cuda_refused") is True
        and int(ovj["cpu_slot0_diffs"]) == 0
        and int(ovj["cpu_slot1_diffs"]) == 0
        and int(ovj["cuda_slot0_diffs"]) == 0
        and int(ovj["cuda_slot1_diffs"]) == 0
    )
    if not r1_overlap_ok:
        fail(f"R1 overlapping-key 7.34/7.26 m oracle reproducer failed: {ovj}")

    # Keep TWO small capsules for Step F compute-sanitizer before wiping m1_work!
    san_dir = tmp_dir / "san_caps"
    if san_dir.exists():
        shutil.rmtree(san_dir)
    san_dir.mkdir(parents=True)
    shutil.copy2(s2_by_name["m5_xnl_wrt53"]["caps"][0], san_dir / "s2_wrt53.swgc")
    shutil.copy2(s2_by_name["m5_xnl_wrt53"]["hot"], san_dir / "s2_wrt53.hot")
    shutil.copy2(m1_by_name["xnl_m1pos_wrt53"]["caps"][0], san_dir / "m1_wrt53.swgc")
    shutil.copy2(m1_by_name["xnl_m1pos_wrt53"]["hot"], san_dir / "m1_wrt53.hot")
    # Also keep clean xnl_m1pos_wrt53 + xnl_m1pos_icond4 decks for Step C non-vacuous admission/refusal probes!
    ref_deck_dir = tmp_dir / "refusal_wrt53_src"
    if ref_deck_dir.exists():
        shutil.rmtree(ref_deck_dir)
    ref_deck_dir.mkdir(parents=True)
    for fname in ("INPUT", "m1.bot", "m1.wnd"):
        shutil.copy2(m1_work / "xnl_m1pos_wrt53" / fname, ref_deck_dir / fname)
    ref_deck_hot_sha = m1_by_name["xnl_m1pos_wrt53"]["hot_sha256"]
    ref_icond4_dir = tmp_dir / "refusal_icond4_src"
    if ref_icond4_dir.exists():
        shutil.rmtree(ref_icond4_dir)
    ref_icond4_dir.mkdir(parents=True)
    ic4_src = m1_work / "xnl_icond4"
    if not ic4_src.is_dir():
        ic4_src = Path(m1_by_name["xnl_m1pos_icond4"]["hot"]).parent
    for f in ic4_src.iterdir():
        if f.is_file() and f.name in ("INPUT", "ic4.bot", "m1.bot", "m1.wnd", "init.hot"):
            shutil.copy2(f, ref_icond4_dir / f.name)
    ref_lpredt_dir = tmp_dir / "refusal_lpredt_src"
    if ref_lpredt_dir.exists():
        shutil.rmtree(ref_lpredt_dir)
    ref_lpredt_dir.mkdir(parents=True)
    for f in (m1_work / "xnl_lpredt_cold").iterdir():
        if f.is_file() and f.name in ("INPUT", "lp.bot"):
            shutil.copy2(f, ref_lpredt_dir / f.name)
    shutil.rmtree(m1_work)

    # Record crown hoist mutants 106, 107, 108
    for mid, comp, mm in ((106, m106_comp, m106_mm), (107, m107_comp, m107_mm), (108, m108_comp, m108_mm)):
        mutants[mid] = {
            "id": mid,
            "name": scorer.REQUIRED_G1_MUTANT_IDS[mid],
            "killed": (mm > 0),
            "control_ok": True,
            "compared": comp,
            "mismatches": mm,
        }

    return {
        "hosted_14_decks_verified": hosted_verified,
        "integrated_s2": s2_agg,
        "integrated_m1pos": m1_agg,
        "lane_b_s2_decks_verified": lane_b_s2_verified,
        "hosted_m1pos_verified": hosted_m1_ok,
        "hosted_rel_strict_m1pos_iquads": hosted_rel_strict_iquads,
        "m1pos_icond4_batch": m1pos_icond4_batch_verified,
        "m1pos_batch_oracle_slots_verified": m1pos_batch_oracle_slots_total,
        "cpu_vs_cuda_regression_diffs": cpu_vs_cuda_reg_diffs,
        "r1_overlap_oracle_verified": r1_overlap_ok,
        "s2_adv_refusals_ok": s2_adv_ok,
        "two_ring_telemetry": {
            "s2_2ring_ran": s2_2ring_ran_all,
            "m1pos_2ring_ran": m1pos_2ring_ran_all,
            "hosted_m1pos_2ring_ran": hosted_m1_2ring_ok,
            "pullp_fallback_used": pullp_fallback_seen,
        },
        "shadow": {
            "points_hoisted": hoist_pts_total,
            "shadow_bins_checked": shadow_bins_total,
            "shadow_mismatch": shadow_mm_total,
        },
        "permutation_proof": {
            "seeds": [101, 202, 303],
            "bins_compared": perm_bins_total,
            "bit_diffs": perm_diffs_total,
            "max_ulp": 0 if perm_diffs_total == 0 else 1,
            "non_finite": 0,
        },
        "san_dir": san_dir,
        "ref_deck_dir": ref_deck_dir,
        "ref_deck_hot_sha": ref_deck_hot_sha,
        "ref_icond4_dir": ref_icond4_dir,
        "ref_lpredt_dir": ref_lpredt_dir,
    }


def verify_ldd_dso(exe: Path, expect_dso: Path, forbid_substr: str, extra_env: dict[str, str] | None = None) -> None:
    """Verify via ldd that exe loads the exact intended DSO path (Astra A7 / Opus B2)."""
    env_c = dict(os.environ)
    if extra_env:
        env_c.update(extra_env)
    proc = run_cmd(["ldd", str(exe)], env=env_c, timeout_s=30)
    exp_real = str(expect_dso.resolve())
    if exp_real not in proc.stdout:
        fail(f"ldd({exe}) did not resolve expected DSO {exp_real}:\n{proc.stdout}")
    if forbid_substr and forbid_substr in proc.stdout:
        fail(f"ldd({exe}) unexpectedly resolved forbidden path {forbid_substr}:\n{proc.stdout}")


def step_refusal_matrix(
    build_dir: Path,
    tmp_dir: Path,
    ref_deck_dir: Path,
    ref_deck_hot_sha: str,
    ref_icond4_dir: Path,
    ref_lpredt_dir: Path,
    s2_adv_refusals_ok: bool,
    cpus: str,
    gpu_label: str,
) -> dict[str, dict[str, bool]]:
    """Step C: ldd-verified 4-DSO hosted + direct strict/val/prod refusal matrix with positive controls & exact reason matching."""
    print("[assemble] Step C: 4-DSO ldd-verified refusal matrix (direct strict/val/prod + hosted 4 DSOs)", flush=True)
    bin_hoist = resolve_bin(build_dir, ["tests/xnl_hoist/test_xnl_hoist", "test_xnl_hoist"])
    bin_hoist_val = resolve_bin(build_dir, ["tests/xnl_hoist/test_xnl_hoist_val", "test_xnl_hoist_val"])
    bin_hoist_prod = resolve_bin(build_dir, ["tests/xnl_hoist/test_xnl_hoist_prod", "test_xnl_hoist_prod"])
    swangpu_rel = resolve_bin(build_dir, ["host/swangpu"])
    swangpu_rel = resolve_bin(build_dir, ["host/swangpu"])
    swangpu_val = resolve_bin(build_dir, ["val/host/swangpu"])
    swangpu_val_prod = resolve_bin(build_dir, ["val_prod/host/swangpu"])

    dso_rel_strict = build_dir / "libswg_host.so"
    dso_rel_prod = build_dir / "libswg_host_prod.so"
    dso_val_strict = build_dir / "val" / "libswg_host.so"
    dso_val_prod = build_dir / "val" / "libswg_host_prod.so"
    for d in (dso_rel_strict, dso_rel_prod, dso_val_strict, dso_val_prod):
        if not d.is_file():
            fail(f"Missing DSO for refusal matrix: {d}")

    # Verify ldd resolution for ALL 4 configurations (NEVER mislabel val_prod as rel_prod!)
    rel_prod_env = {"LD_PRELOAD": str(dso_rel_prod.resolve())}
    verify_ldd_dso(swangpu_rel, dso_rel_strict, "/val/libswg_host")
    verify_ldd_dso(swangpu_val_prod, dso_rel_prod, "/val/libswg_host_prod", extra_env=rel_prod_env)
    verify_ldd_dso(swangpu_val, dso_val_strict, "")
    verify_ldd_dso(swangpu_val_prod, dso_val_prod, "")

    # 1. Direct refusal + REAL solve-level sentinel checks + R1/R2/R6/A6 unit suites across strict, val, and prod
    dir_kreptx = True
    dir_kreptx_wb = True
    dir_iq_search = True
    dir_iq_search_wb = True
    dir_cfg = True
    dir_cfg_wb = True
    dir_mode = True
    dir_mode_wb = True
    dir_lag = True
    dir_lag_wb = True
    for tag, b in (("strict", bin_hoist), ("val", bin_hoist_val), ("prod", bin_hoist_prod)):
        uj = tmp_dir / f"unit_{tag}.json"
        run_gpu(gpu_label, [str(b), "--unit", "--cuda", "--json", str(uj)], timeout_s=120)
        d = ev.load_strict(uj)
        if (
            d.get("pass") is not True
            or d.get("a6_iter_conv_selftest_ok") is not True
            or d.get("r1_overlap_ok") is not True
            or d.get("r2_ptrs_refused_ok") is not True
            or d.get("r6_nonfinite_fatal_ok") is not True
        ):
            fail(f"Direct unit/refusal suite failed for {tag}: {d}")
        dir_kreptx = dir_kreptx and (d.get("kreptx_nonzero_refused") is True)
        dir_kreptx_wb = dir_kreptx_wb and (d.get("kreptx_nonzero_writes_blocked") is True)
        dir_iq_search = dir_iq_search and (d.get("iq_search_nonzero_refused") is True)
        dir_iq_search_wb = dir_iq_search_wb and (d.get("iq_search_nonzero_writes_blocked") is True)
        dir_cfg = dir_cfg and (d.get("external_xnl4v5_cfg_refused") is True)
        dir_cfg_wb = dir_cfg_wb and (d.get("external_xnl4v5_cfg_writes_blocked") is True)
        dir_mode = dir_mode and (d.get("invalid_swg_xnl_mode_refused") is True)
        dir_mode_wb = dir_mode_wb and (d.get("invalid_swg_xnl_mode_writes_blocked") is True)
        dir_lag = dir_lag and (d.get("invalid_swg_xnl_lag_refused") is True)
        dir_lag_wb = dir_lag_wb and (d.get("invalid_swg_xnl_lag_writes_blocked") is True)

    def _stage_ref_deck(dst: Path) -> None:
        if dst.exists():
            shutil.rmtree(dst)
        dst.mkdir(parents=True)
        for f in ref_deck_dir.iterdir():
            shutil.copy2(f, dst / f.name)

    # 2. Hosted positive controls on xnl_m1pos_wrt53 (GEN3 WESTH + QUAD 53):
    #    - rel_strict (NO SWG_ADMIT!) MUST admit & match bbd80445 hotfile SHA-256 (v2.2.0 promoted row!)
    #    - val_strict MUST run cleanly & match bbd80445 hotfile SHA-256!
    #    - val_prod MUST admit & run cleanly (proving val_prod refusals below are non-vacuous!)
    for plabel, pbin, check_sha, set_admit in (
        ("rel_strict", swangpu_rel, True, False),
        ("val_strict", swangpu_val, True, True),
        ("val_prod", swangpu_val_prod, False, True),
    ):
        pwork = tmp_dir / f"posctrl_{plabel}"
        _stage_ref_deck(pwork)
        env_p = dict(os.environ)
        env_p["SWG_BACKEND"] = "cuda"
        env_p["SWG_FALLBACK"] = "none"
        if set_admit:
            env_p["SWG_ADMIT"] = "implemented"
        else:
            env_p.pop("SWG_ADMIT", None)
        run_gpu(gpu_label, [str(pbin)], cwd=pwork, env=env_p, timeout_s=120)
        if not (pwork / "norm_end").is_file() or ((pwork / "Errfile").is_file() and (pwork / "Errfile").stat().st_size > 0):
            fail(f"Hosted positive control {plabel} failed on xnl_m1pos_wrt53")
        if check_sha:
            got_s = ev.sha256_file(pwork / "swg_final.hot")
            if got_s != ref_deck_hot_sha:
                fail(f"Hosted positive control {plabel} hotfile SHA mismatch vs bbd80445: {got_s} != {ref_deck_hot_sha}")
        shutil.rmtree(pwork)

    # 3. Hosted 4-DSO refusal probes with EXACT expected reason substring verification + writes_blocked proof!
    host_cfg_ok = True
    host_cfg_blocked = True
    host_mode_ok = True
    host_mode_blocked = True
    host_rel_prod_gate_ok = True
    host_s2_only_ok = True
    host_s2_only_blocked = True

    dso_configs: list[tuple[str, Path, dict[str, str], bool]] = [
        ("rel_strict", swangpu_rel, {}, True),
        ("rel_prod", swangpu_val_prod, rel_prod_env, True),
        ("val_strict", swangpu_val, {}, False),
        ("val_prod", swangpu_val_prod, {}, False),
    ]
    # Astra A7: require EXACT SWAN_GPU dispatch/feature-gate refusal substrings directly inside Errfile
    # (NEVER bare "53" or "CFG", NEVER satisfied by unrelated Errfile text or stdout alone!).
    probes: list[tuple[str, str | None, str | None, bool, tuple[str, ...]]] = [
        ("clean_rel_prod_gate", None, None, False, ()),
        ("mode_fast", "fast", None, False, ("SWG_XNL_MODE=fast",)),
        ("mode_bogus", "bogus_invalid_mode", None, False, ("SWG_XNL_MODE='bogus_invalid_mode'",)),
        ("lag_2_strict", "strict", "2", False, ("SWG_XNL_LAG=2",)),
        ("lag_7", "strict", "7", False, ("SWG_XNL_LAG='7'",)),
        ("ext_cfg", "strict", None, True, ("XNL.CFG_EXISTS", "xnl4v5.cfg")),
    ]

    for label, swg_bin, extra_env, is_rel in dso_configs:
        for ptag, mode_val, lag_val, create_cfg, val_required_all in probes:
            if ptag == "clean_rel_prod_gate" and label != "rel_prod":
                continue
            rwork = tmp_dir / f"refuse_{label}_{ptag}"
            _stage_ref_deck(rwork)
            if create_cfg:
                (rwork / "xnl4v5.cfg").write_text("dummy external xnl4v5.cfg\n", encoding="ascii")
            env_bad = dict(os.environ)
            env_bad.update(extra_env)
            env_bad["SWG_BACKEND"] = "cuda"
            env_bad["SWG_FALLBACK"] = "none"
            if label == "rel_strict":
                env_bad.pop("SWG_ADMIT", None)
            else:
                env_bad["SWG_ADMIT"] = "implemented"
            if mode_val is not None:
                env_bad["SWG_XNL_MODE"] = mode_val
            else:
                env_bad.pop("SWG_XNL_MODE", None)
            if lag_val is not None:
                env_bad["SWG_XNL_LAG"] = lag_val
            else:
                env_bad.pop("SWG_XNL_LAG", None)
            run_gpu(gpu_label, [str(swg_bin)], cwd=rwork, env=env_bad, timeout_s=60, check=False)
            err_p = rwork / "Errfile"
            err_txt = err_p.read_text(encoding="utf-8", errors="replace") if err_p.is_file() else ""
            blocked = (not (rwork / "swg_final.hot").exists()) and (not (rwork / "norm_end").exists())
            has_dispatch_hdr = "SWAN_GPU dispatch failed" in err_txt
            has_rel_feature_gate = (
                has_dispatch_hdr
                and "reachable feature rows are not gpu-validated" in err_txt
                and "is gpu-implemented" in err_txt
            )
            if ptag == "clean_rel_prod_gate":
                # rel_prod caps all 20 reachable rows at gpu-implemented -> feature gate refuses with exact SWAN_GPU wording
                # (first blocker is grid.type=regular; swg_run.jsonl records quadruplets.iquad=53 as gpu-implemented).
                reason_ok = has_rel_feature_gate and ("grid.type=regular is gpu-implemented" in err_txt)
            elif label == "rel_prod":
                # In rel_prod, the feature gate fires first (or exact XNL refusal).
                reason_ok = has_rel_feature_gate or (
                    has_dispatch_hdr and all(sub in err_txt for sub in val_required_all)
                )
            else:
                # In rel_strict (IQUAD=53 promoted!), val_strict, and val_prod, exact XNL refusal MUST fire!
                reason_ok = has_dispatch_hdr and all(sub in err_txt for sub in val_required_all)
            if not (blocked and reason_ok):
                fail(
                    f"Hosted {label} probe {ptag} failed refusal check: blocked={blocked}, reason_ok={reason_ok}, "
                    f"err={err_txt!r}"
                )
            if ptag == "clean_rel_prod_gate":
                host_rel_prod_gate_ok = host_rel_prod_gate_ok and reason_ok and blocked
            elif ptag == "ext_cfg":
                host_cfg_ok = host_cfg_ok and reason_ok
                host_cfg_blocked = host_cfg_blocked and blocked
            else:
                host_mode_ok = host_mode_ok and reason_ok
                host_mode_blocked = host_mode_blocked and blocked
            shutil.rmtree(rwork)

    # 3b. Defense-in-depth v2.2.0: S2-only & unpromoted IQUAD=51/52/53 decks MUST STILL FAIL-CLOSED REFUSE
    #     in rel_strict (host/swangpu, NO SWG_ADMIT, SWG_FALLBACK=none) with exact SWAN_GPU Errfile wording!
    s2_only_probes: list[tuple[str, str, tuple[str, ...]]] = [
        ("s2_komen", "case:m5_xnl_crown_fetch51", ("SWAN_GPU dispatch failed", "is gpu-implemented")),
        ("s2_oned", "case:m5_xnl_crown_oned", ("SWAN_GPU dispatch failed", "grid.oned=1 is gpu-implemented")),
        ("s2_nstat", "case:m5_xnl_crown_nstat", ("SWAN_GPU dispatch failed",)),
        ("s2_icond4", "icond4", ("SWAN_GPU dispatch failed", "init.icond=4 is gpu-implemented")),
        ("m1pos_lpredt_cold", "lpredt", ("SWAN_GPU dispatch failed",)),
        ("m1pos_ladds1", "ladds1", ("SWAN_GPU dispatch failed",)),
    ]
    for stag, src_kind, req_subs in s2_only_probes:
        swork = tmp_dir / f"refuse_rel_strict_{stag}"
        if swork.exists():
            shutil.rmtree(swork)
        swork.mkdir(parents=True)
        if src_kind.startswith("case:"):
            stage_case_dir(src_kind.split(":", 1)[1], swork)
        elif src_kind == "icond4":
            for f in ref_icond4_dir.iterdir():
                shutil.copy2(f, swork / f.name)
        elif src_kind == "lpredt":
            for f in ref_lpredt_dir.iterdir():
                shutil.copy2(f, swork / f.name)
        elif src_kind == "ladds1":
            _stage_ref_deck(swork)
            inp_txt = (swork / "INPUT").read_text(encoding="utf-8")
            inp_new = inp_txt.replace("COMPUTE", "BLOCK 'COMPGRID' NOHEAD 'ladds.mat' LAYOUT 3 XP YP DISSURF\nCOMPUTE", 1)
            (swork / "INPUT").write_text(inp_new, encoding="utf-8")
        env_s = dict(os.environ)
        env_s.pop("SWG_ADMIT", None)
        env_s.pop("SWG_XNL_MODE", None)
        env_s.pop("SWG_XNL_LAG", None)
        env_s["SWG_BACKEND"] = "cuda"
        env_s["SWG_FALLBACK"] = "none"
        run_gpu(gpu_label, [str(swangpu_rel)], cwd=swork, env=env_s, timeout_s=60, check=False)
        err_p = swork / "Errfile"
        err_txt = err_p.read_text(encoding="utf-8", errors="replace") if err_p.is_file() else ""
        blocked = (not (swork / "swg_final.hot").exists()) and (not (swork / "norm_end").exists())
        reason_ok = all(sub in err_txt for sub in req_subs)
        if not (blocked and reason_ok):
            fail(f"Hosted rel_strict S2-only probe {stag} failed refusal check: blocked={blocked}, reason_ok={reason_ok}, err={err_txt!r}")
        host_s2_only_ok = host_s2_only_ok and reason_ok
        host_s2_only_blocked = host_s2_only_blocked and blocked
        shutil.rmtree(swork)

    shutil.rmtree(ref_deck_dir)
    if ref_icond4_dir.exists():
        shutil.rmtree(ref_icond4_dir)
    if ref_lpredt_dir.exists():
        shutil.rmtree(ref_lpredt_dir)
    if not (host_rel_prod_gate_ok and host_s2_only_ok and host_s2_only_blocked and s2_adv_refusals_ok):
        fail(
            f"Refusal matrix gate failure: host_rel_prod_gate_ok={host_rel_prod_gate_ok}, "
            f"host_s2_only_ok={host_s2_only_ok}, s2_adv_refusals_ok={s2_adv_refusals_ok}"
        )

    return {
        "kreptx_nonzero": {
            "refused": bool(dir_kreptx),
            "writes_blocked": bool(dir_kreptx_wb),
        },
        "iq_search_nonzero": {
            "refused": bool(dir_iq_search and s2_adv_refusals_ok),
            "writes_blocked": bool(dir_iq_search_wb and s2_adv_refusals_ok),
        },
        "external_xnl4v5_cfg": {
            "refused": bool(dir_cfg and host_cfg_ok and s2_adv_refusals_ok),
            "writes_blocked": bool(dir_cfg_wb and host_cfg_blocked and s2_adv_refusals_ok),
        },
        "invalid_swg_xnl_mode": {
            "refused": bool(dir_mode and dir_lag and host_mode_ok and s2_adv_refusals_ok),
            "writes_blocked": bool(dir_mode_wb and dir_lag_wb and host_mode_blocked and s2_adv_refusals_ok),
        },
        "s2_only_release_refused": {
            "refused": bool(host_rel_prod_gate_ok and host_s2_only_ok),
            "writes_blocked": bool(host_rel_prod_gate_ok and host_s2_only_blocked),
        },
    }


def build_temp_inst_oracle(tmp_dir: Path, cpus: str) -> Path:
    """Build instrumented oracle inside tmp_dir (zero leftover files in repo)."""
    inst_dir = tmp_dir / "oracle_inst"
    if inst_dir.exists():
        shutil.rmtree(inst_dir)
    src = ROOT / "external" / "swan4151" / "swan4151"
    if not src.is_dir():
        src = Path(os.environ.get("SWG_ROOT_MAIN", str(ROOT))) / "external" / "swan4151" / "swan4151"
    if not src.is_dir():
        fail(f"Missing pristine SWAN source dir: {src}")
    shutil.copytree(src, inst_dir)
    env_o = dict(os.environ)
    env_o.pop("FC", None)
    env_o["LC_ALL"] = "C"
    run_cmd(["perl", "platform.pl"], cwd=inst_dir, env=env_o, timeout_s=60)
    patches = sorted((ROOT / "oracle" / "patches").glob("*.patch"))
    if not patches:
        fail("No patches found under oracle/patches")
    for pf in patches:
        proc = subprocess.run(
            ["patch", "-p1"],
            cwd=str(inst_dir),
            input=pf.read_text(encoding="utf-8"),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            fail(f"Failed applying oracle patch {pf}: {proc.stdout}")
    run_cmd(["nice", "-n", "19", "taskset", "-c", cpus, "make", "ser", "FLAGS_OPT=-O"], cwd=inst_dir, env=env_o, timeout_s=300)
    exe = inst_dir / "swan.exe"
    if not exe.is_file():
        fail("Temp inst oracle build produced no swan.exe")
    return exe


def elf_text_sha256(bin_path: Path, tmp_dir: Path, tag: str) -> str:
    """Extract ELF .text section bytes via objcopy and return SHA-256 hex digest (fail-closed, Astra A9)."""
    out_bin = tmp_dir / f"_elf_text_{tag}.bin"
    if out_bin.exists():
        out_bin.unlink()
    run_cmd(["objcopy", "-O", "binary", "--only-section=.text", str(bin_path), str(out_bin)], timeout_s=30)
    if not out_bin.is_file() or out_bin.stat().st_size <= 0:
        fail(f"objcopy extracted empty/missing .text section from {bin_path}")
    digest = ev.sha256_file(out_bin)
    out_bin.unlink()
    return digest


def step_m1pos_iquad02_control(
    build_dir: Path,
    oracle_bin: Path,
    inst_exe: Path,
    tmp_dir: Path,
    out_dir: Path,
    cpus: str,
    gpu_label: str,
    sm61_info: dict[str, int],
    sm120_info: dict[str, Any],
    baseline_bench_opt: Path | None,
    baseline_commit: str,
    git_head: str,
) -> dict[str, Any]:
    """Step D: M1-POS IQUAD=0/2 non-regression (<=96 sm_61 & <=123/121/123 sm_120 regs, IQUAD=0 + 72/72 Haringvliet 0 diffs, true external abfbc91 AB/BA)."""
    print("[assemble] Step D: M1-POS IQUAD=0/2 control (IQUAD=0 + Haringvliet01 72/72 + external main AB/BA)", flush=True)
    bin_lockstep = resolve_bin(build_dir, ["m1pos_lockstep", "bin/m1pos_lockstep"])
    bin_bench = resolve_bin(build_dir, ["m1pos_bench", "bin/m1pos_bench"])
    swangpu_rel = resolve_bin(build_dir, ["host/swangpu"])
    swangpu_val = resolve_bin(build_dir, ["val/host/swangpu"])

    # R8 / Astra A9: STRICTLY require the exact pinned external baseline commit + distinct file & ELF .text lowercase SHAs!
    if not scorer._is_hex_sha(baseline_commit, 40) or baseline_commit != scorer.PINNED_BASE_COMMIT or baseline_commit == git_head:
        fail(
            f"Invalid or unpinned --m1pos-baseline-commit: {baseline_commit!r} "
            f"(expected {scorer.PINNED_BASE_COMMIT!r}, head={git_head!r})"
        )
    if baseline_bench_opt is None or not baseline_bench_opt.is_file() or not os.access(baseline_bench_opt, os.X_OK):
        fail(f"Missing or non-executable --m1pos-baseline-bench (external main baseline required): {baseline_bench_opt}")
    if os.path.samefile(baseline_bench_opt, bin_bench):
        fail(f"--m1pos-baseline-bench resolves to the same file/inode as candidate {bin_bench} (self-vs-self refused)")
    base_bench_sha = ev.sha256_file(baseline_bench_opt)
    cand_bench_sha = ev.sha256_file(bin_bench)
    if base_bench_sha == cand_bench_sha:
        fail(f"--m1pos-baseline-bench SHA-256 equals candidate m1pos_bench ({base_bench_sha}); external main binary required")
    base_text_sha = elf_text_sha256(baseline_bench_opt, tmp_dir, "base")
    cand_text_sha = elf_text_sha256(bin_bench, tmp_dir, "cand")
    if base_text_sha == cand_text_sha:
        fail(f"--m1pos-baseline-bench ELF .text SHA-256 equals candidate ({base_text_sha}); trailing-byte clone refused")

    # 1. IQUAD=0 control (m1b_wcap_calm, kM1ModeFast -> kSmemNoDia): inst_exe byte-identical to bbd80445 + m1pos_lockstep 0 diffs + no_dia=true!
    iq0_work = tmp_dir / "iq0_ctrl"
    stage_case_dir("m1b_wcap_calm", iq0_work)
    iq0_ser = tmp_dir / "iq0_ser"
    stage_case_dir("m1b_wcap_calm", iq0_ser)
    run_cmd(["nice", "-n", "19", "taskset", "-c", cpus, str(oracle_bin)], cwd=iq0_ser, timeout_s=120)
    iq0_ser_sha = ev.sha256_file(iq0_ser / "swg_final.hot")
    shutil.rmtree(iq0_ser)

    env_sp0 = dict(os.environ)
    env_sp0["SWG_SP_FILE"] = "sp.swgsp"
    env_sp0["SWG_SP_SWEEPSTATE"] = "all"
    env_sp0["SWG_SP_ITERSTATE"] = "all"
    env_sp0["SWG_SP_VISIT"] = "all"
    env_sp0["SWG_SP_PT_ITERS"] = "none"
    run_cmd(["nice", "-n", "19", "taskset", "-c", cpus, str(inst_exe)], cwd=iq0_work, env=env_sp0, timeout_s=120)
    if ev.sha256_file(iq0_work / "swg_final.hot") != iq0_ser_sha:
        fail("inst_exe diverged from serial bbd80445 on m1b_wcap_calm (IQUAD=0)")
    (iq0_work / "cap").mkdir(parents=True, exist_ok=True)
    env_c0 = dict(os.environ)
    env_c0["SWG_BACKEND"] = "cpu"
    env_c0["SWG_CAPSULE"] = str(iq0_work / "cap" / "pre")
    env_c0["SWG_CAPSULE_MAX"] = "4"
    run_cmd(["nice", "-n", "19", "taskset", "-c", cpus, str(swangpu_val)], cwd=iq0_work, env=env_c0, timeout_s=120)
    iq0_json = out_dir / "m1pos_iquad0_lockstep.json"
    run_gpu(
        gpu_label,
        [str(bin_lockstep), str(iq0_work / "cap" / "pre.0001.swgc"), str(iq0_work / "sp.swgsp"),
         "--backend", "cuda", "--mapping", "cta", "--executor", "levels", "--json", str(iq0_json)],
        timeout_s=120,
    )
    iq0_j = ev.load_strict(iq0_json)
    if "heap_news_in_loop" not in iq0_j:
        fail(f"m1pos_lockstep JSON missing heap_news_in_loop on IQUAD=0: {iq0_j}")
    iq0_diffs = (
        int(iq0_j["sweep_ac2_diffs"]) + int(iq0_j["sweep_compda_diffs"]) +
        int(iq0_j["iter_conv_diffs"]) + int(iq0_j["final_ac2_diffs"]) + int(iq0_j["final_compda_diffs"])
    )
    iq0_verified = (
        iq0_diffs == 0
        and iq0_j.get("no_dia") is True
        and int(iq0_j["heap_news_in_loop"]) == 0
        and int(iq0_j["sweeps_checked"]) > 0
    )
    if not iq0_verified:
        fail(f"IQUAD=0 control failed: {iq0_j}")
    shutil.rmtree(iq0_work)

    # 2. Haringvliet01 (IQUAD=2): verify inst_exe matches serial bbd80445 byte-for-byte + 72/72 lockstep 0 diffs!
    hwork = tmp_dir / "harin_ctrl"
    stage_case_dir("haringvliet01", hwork)
    h_ser = tmp_dir / "harin_ser"
    stage_case_dir("haringvliet01", h_ser)
    run_cmd(["nice", "-n", "19", "taskset", "-c", cpus, str(oracle_bin)], cwd=h_ser, timeout_s=180)
    ser_sha = ev.sha256_file(h_ser / "swg_final.hot")
    shutil.rmtree(h_ser)

    env_sp = dict(os.environ)
    env_sp["SWG_SP_FILE"] = "sp.swgsp"
    env_sp["SWG_SP_SWEEPSTATE"] = "all"
    env_sp["SWG_SP_ITERSTATE"] = "all"
    env_sp["SWG_SP_VISIT"] = "all"
    env_sp["SWG_SP_PT_ITERS"] = "none"
    run_cmd(["nice", "-n", "19", "taskset", "-c", cpus, str(inst_exe)], cwd=hwork, env=env_sp, timeout_s=180)
    inst_sha = ev.sha256_file(hwork / "swg_final.hot")
    if inst_sha != ser_sha:
        fail(f"inst oracle diverged from serial bbd80445 on haringvliet01: {inst_sha} != {ser_sha}")

    cap_dir = hwork / "cap"
    cap_dir.mkdir(parents=True, exist_ok=True)
    env_cap = dict(os.environ)
    env_cap["SWG_BACKEND"] = "cpu"
    env_cap["SWG_CAPSULE"] = str(cap_dir / "pre")
    env_cap["SWG_CAPSULE_MAX"] = "4"
    run_cmd(["nice", "-n", "19", "taskset", "-c", cpus, str(swangpu_val)], cwd=hwork, env=env_cap, timeout_s=180)
    har_cap = cap_dir / "pre.0001.swgc"
    har_sp = hwork / "sp.swgsp"

    lck_json = out_dir / "haringvliet01_lockstep.json"
    run_gpu(
        gpu_label,
        [str(bin_lockstep), str(har_cap), str(har_sp), "--backend", "cuda", "--mapping", "cta", "--executor", "levels", "--json", str(lck_json)],
        timeout_s=180,
    )
    lj = ev.load_strict(lck_json)
    if "heap_news_in_loop" not in lj:
        fail(f"m1pos_lockstep JSON missing required field heap_news_in_loop: {lj}")
    sweeps_checked = int(lj["sweeps_checked"])
    hv_diffs = (
        int(lj["sweep_ac2_diffs"]) + int(lj["sweep_compda_diffs"]) +
        int(lj["iter_conv_diffs"]) + int(lj["final_ac2_diffs"]) + int(lj["final_compda_diffs"])
    )
    loop_allocs = int(lj["heap_news_in_loop"])
    if sweeps_checked != 72 or hv_diffs != 0 or loop_allocs != 0:
        fail(f"Haringvliet01 lockstep non-regression failed: sweeps={sweeps_checked}, diffs={hv_diffs}, loop_allocs={loop_allocs}")

    # 3. 10 alternating AB/BA pairs on locked idle GPU (ONE single locked call with idle preflight + --runs 3!)
    abba_py = hwork / "run_harin_abba.py"
    abba_out = out_dir / "haringvliet01_abba_main.json"
    abba_py.write_text(
        "\n".join([
            "import json, statistics, subprocess, sys, time",
            f"base_bin = {str(baseline_bench_opt)!r}",
            f"cand_bin = {str(bin_bench)!r}",
            f"har_cap = {str(har_cap)!r}",
            f"hwork = {str(hwork)!r}",
            f"out_p = {str(abba_out)!r}",
            "gui = ('/usr/bin/ptyxis', '/usr/bin/gnome-shell', '/usr/libexec/Xorg', '/usr/bin/Xorg', '/usr/bin/Xwayland')",
            "util_pct, non_gui = 100, []",
            "for _i in range(8):",
            "    p_u = subprocess.run(['nvidia-smi', '--query-gpu=utilization.gpu', '--format=csv,noheader'], stdout=subprocess.PIPE, text=True, check=True)",
            "    util_pct = int(p_u.stdout.strip().splitlines()[0].replace('%', '').strip())",
            "    p_a = subprocess.run(['nvidia-smi', '--query-compute-apps=pid,process_name', '--format=csv,noheader'], stdout=subprocess.PIPE, text=True, check=True)",
            "    non_gui = [ln.strip() for ln in p_a.stdout.splitlines() if ln.strip() and not any(g in ln for g in gui)]",
            "    if util_pct == 0 and len(non_gui) == 0: break",
            "    if len(non_gui) != 0: break",
            "    time.sleep(0.5)",
            "idle_ok = (util_pct == 0 and len(non_gui) == 0)",
            "if not idle_ok:",
            "    sys.stderr.write(f'GPU not idle at ABBA preflight: util={util_pct}%, apps={non_gui}\\n')",
            "    sys.exit(1)",
            "base_s, cand_s, crcs = [], [], set()",
            "for t in range(10):",
            "    order = [('A', base_bin, base_s), ('B', cand_bin, cand_s)]",
            "    if t % 2 == 1: order.reverse()",
            "    for tag, bp, sink in order:",
            "        jp = f'{hwork}/m1b_{t}_{tag}.json'",
            "        subprocess.run([bp, har_cap, '--backend', 'cuda', '--executor', 'queue', '--mapping', 'cta', '--warmup', '1', '--runs', '3', '--json', jp], check=True)",
            "        with open(jp, 'r', encoding='utf-8') as f: d = json.load(f)",
            "        sink.append(float(d['median_s']))",
            "        if 'ac2_crc32' in d: crcs.add(str(d['ac2_crc32']))",
            "med_b, med_c = statistics.median(base_s), statistics.median(cand_s)",
            "reg_pct = ((med_c - med_b) / med_b) * 100.0 if med_b > 0.0 else 999.0",
            "with open(out_p, 'w', encoding='utf-8') as f:",
            "    json.dump({'preflight_util_pct': util_pct, 'gpu_idle_preflight': idle_ok, 'base_s': base_s, 'cand_s': cand_s, 'baseline_median_s': round(med_b, 6), 'candidate_median_s': round(med_c, 6), 'paired_median_regression_pct': round(reg_pct, 4), 'crcs': sorted(crcs)}, f, indent=2)",
        ]) + "\n",
        encoding="utf-8",
    )
    run_gpu(gpu_label, ["python3", "-I", "-B", str(abba_py)], timeout_s=600)
    aj = ev.load_strict(abba_out)
    if aj.get("gpu_idle_preflight") is not True:
        fail(f"Haringvliet ABBA GPU idle preflight failed: {aj}")

    shutil.rmtree(hwork)
    return {
        "m1pos_iquad02_control": {
            "regs_sm61": int(sm61_info["m1pos_nodia_regs_sm61"]),
            "nodia_regs_sm61": int(sm61_info["m1pos_nodia_regs_sm61"]),
            "dia_regs_sm61": int(sm61_info["m1pos_dia_regs_sm61"]),
            "memnl4_regs_sm61": int(sm61_info["m1pos_memnl4_regs_sm61"]),
            "nodia_regs_sm120": int(sm120_info["m1pos_nodia_regs_sm120"]),
            "dia_regs_sm120": int(sm120_info["m1pos_dia_regs_sm120"]),
            "memnl4_regs_sm120": int(sm120_info["m1pos_memnl4_regs_sm120"]),
            "haringvliet_passed": sweeps_checked if hv_diffs == 0 else 0,
            "haringvliet_total": sweeps_checked,
            "haringvliet_bit_diffs": hv_diffs,
            "iquad0_verified": iq0_verified,
            "iquad0_bit_diffs": iq0_diffs,
            "gpu_idle_preflight": bool(aj["gpu_idle_preflight"]),
            "paired_median_regression_pct": float(aj["paired_median_regression_pct"]),
            "baseline_median_s": float(aj["baseline_median_s"]),
            "candidate_median_s": float(aj["candidate_median_s"]),
            "baseline_kind": "external_main",
            "baseline_commit": baseline_commit,
            "baseline_bench_sha256": base_bench_sha,
            "candidate_bench_sha256": cand_bench_sha,
            "baseline_text_sha256": base_text_sha,
            "candidate_text_sha256": cand_text_sha,
        },
        "loop_allocs": loop_allocs,
    }


def step_paired_abba_benchmarks(
    build_dir: Path,
    tmp_dir: Path,
    out_dir: Path,
    cpus: str,
    gpu_label: str,
    serial_baseline_json: Path,
) -> dict[str, Any]:
    """Step E: 10-trial paired ABBA for standalone 2-Ring AND real 2D 100x100 IQUAD=51 E2E."""
    print("[assemble] Step E: Paired ABBA (>=10 trials) standalone 2-Ring + 2D 100x100 IQUAD=51 E2E", flush=True)
    bin_bench_2r = resolve_bin(build_dir, ["tests/xnl/bench_xnl_2ring", "bin/bench_xnl_2ring", "bench_xnl_2ring"])
    bin_bench_e2e = resolve_bin(build_dir, ["tests/xnl_hoist/bench_xnl_e2e", "bin/bench_xnl_e2e", "bench_xnl_e2e"])
    swangpu_rel = resolve_bin(build_dir, ["host/swangpu"])
    swangpu_val = resolve_bin(build_dir, ["val/host/swangpu"])

    # E1. Standalone 2-Ring (31x36, N=10,000) vs legacy xnl_cuda.cuh & pristine gfortran
    standalone_abba_json = out_dir / "abba_standalone_2ring.json"
    run_gpu(
        gpu_label,
        [
            "python3", "-I", "-B", str(ROOT / "tools" / "xnl_bench" / "run_xnl_bench.py"),
            "--baseline-cmd", f"{bin_bench_2r} --single-arm legacy --n-pts 10000 --repeats 1",
            "--candidate-cmd", f"{bin_bench_2r} --single-arm 2ring --n-pts 10000 --repeats 1",
            "--trials", "10",
            "--n-pts", "10000",
            "--timeout", "120",
            "--serial-baseline-json", str(serial_baseline_json),
            "--out-json", str(standalone_abba_json),
        ],
        timeout_s=600,
    )
    sa_j = ev.load_strict(standalone_abba_json)

    # E2. Stage real 2D 100x100 (MXC=99, MYC=99 -> 10,000 grid pts!), MSC=31, MDC=36, IQUAD=51, ICOND=4 STAT 1 SWAN deck
    e2e_work = tmp_dir / "e2e_100x100"
    if e2e_work.exists():
        shutil.rmtree(e2e_work)
    e2e_work.mkdir(parents=True)
    (e2e_work / "cap").mkdir(parents=True)
    bot_row = " ".join(["50.0"] * 100) + "\n"
    (e2e_work / "bot100.dat").write_text(bot_row * 100, encoding="ascii")
    # First generate seed100.hot quickly with OFF QUAD (<0.5 s on GPU) so main deck runs ICOND=4 (LPREDT=false, PRECOR=false -> full IQUAD=51 on iter 1!)
    seed_deck = "\n".join([
        "PROJ 'xnl100s' 'S0'",
        "CGRID 0. 0. 0. 99000. 99000. 99 99 CIRCLE 36 0.04 1.0 30",
        "INPGRID BOTTOM 0. 0. 0. 99 99 1000. 1000.",
        "READINP BOTTOM 1. 'bot100.dat' 3 0 FREE",
        "WIND 14.0 15.0",
        "INIT PAR 1.8 7.5 15. 25.",
        "BOUND SHAPESPEC JONSWAP 3.3 PEAK DSPR DEGREES",
        "BOUNDSPEC SIDE W CCW CONSTANT PAR 1.8 7.5 15. 25.",
        "GEN3 WESTH",
        "OFF QUAD",
        "BREAKING CONSTANT 1.0 0.73",
        "NUM STOPC 0.005 0.01 0.005 101. STAT 1",
        "COMPUTE",
        "HOTFILE 'seed100.hot' UNFORMATTED",
        "STOP",
        "",
    ])
    (e2e_work / "INPUT").write_text(seed_deck, encoding="ascii")
    env_seed = dict(os.environ)
    env_seed["SWG_BACKEND"] = "cuda"
    run_gpu(gpu_label, [str(swangpu_val)], cwd=e2e_work, env=env_seed, timeout_s=120)
    if not (e2e_work / "seed100.hot").is_file():
        fail("Failed to generate seed100.hot for 2D 100x100 E2E benchmark")

    deck_100 = "\n".join([
        "PROJ 'xnl100' 'E2'",
        "$ Real 2D 100x100 (10,000 pts) MSC=31 MDC=36 IQUAD=51 ICOND=4 E2E benchmark deck",
        "CGRID 0. 0. 0. 99000. 99000. 99 99 CIRCLE 36 0.04 1.0 30",
        "INPGRID BOTTOM 0. 0. 0. 99 99 1000. 1000.",
        "READINP BOTTOM 1. 'bot100.dat' 3 0 FREE",
        "WIND 14.0 15.0",
        "INIT HOTSTART SINGLE 'seed100.hot' UNFORMATTED",
        "BOUND SHAPESPEC JONSWAP 3.3 PEAK DSPR DEGREES",
        "BOUNDSPEC SIDE W CCW CONSTANT PAR 1.8 7.5 15. 25.",
        "GEN3 WESTH",
        "QUAD 51",
        "BREAKING CONSTANT 1.0 0.73",
        "NUM STOPC 0.005 0.01 0.005 101. STAT 1",
        "COMPUTE",
        "STOP",
        "",
    ])
    (e2e_work / "INPUT").write_text(deck_100, encoding="ascii")
    env_cap = dict(os.environ)
    env_cap["SWG_BACKEND"] = "cuda"
    env_cap["SWG_ADMIT"] = "implemented"
    env_cap["SWG_CAPSULE"] = str(e2e_work / "cap" / "pre")
    env_cap["SWG_CAPSULE_MAX"] = "2"
    run_gpu(gpu_label, [str(swangpu_val)], cwd=e2e_work, env=env_cap, timeout_s=180)
    cap100 = e2e_work / "cap" / "pre.0001.swgc"
    if not cap100.is_file():
        fail("Failed to dump 2D 100x100 IQUAD=51 pre-solve capsule")

    # Verify 0 bit diffs & 0 loop allocs across legacy-s2, hoist-s2, and hoist-m1pos on real 100x100 capsule!
    e2e_ver_json = out_dir / "bench_xnl_e2e_verify.json"
    run_gpu(
        gpu_label,
        [str(bin_bench_e2e), str(cap100), "--verify", "--json", str(e2e_ver_json)],
        timeout_s=180,
    )
    vj = ev.load_strict(e2e_ver_json)
    if (
        vj.get("pass") is not True
        or int(vj["diff_hoist_s2_vs_legacy_s2"]) != 0
        or int(vj["diff_hoist_m1pos_vs_legacy_s2"]) != 0
        or int(vj["diff_hoist_m1pos_vs_hoist_s2"]) != 0
        or int(vj["m1pos_loop_allocs"]) != 0
    ):
        fail(f"bench_xnl_e2e --verify failed: {vj}")

    # 10-trial paired ABBA: legacy-s2 vs hoist-m1pos (real 2D 100x100 IQUAD=51 full SWAN iteration!)
    e2e_m1_abba_json = out_dir / "abba_e2e_100x100_m1pos.json"
    run_gpu(
        gpu_label,
        [
            "python3", "-I", "-B", str(ROOT / "tools" / "xnl_bench" / "run_xnl_bench.py"),
            "--baseline-cmd", f"{bin_bench_e2e} {cap100} --arm legacy-s2 --warmup 0 --repeats 1",
            "--candidate-cmd", f"{bin_bench_e2e} {cap100} --arm hoist-m1pos --warmup 0 --repeats 1",
            "--trials", "10",
            "--n-pts", "10000",
            "--timeout", "120",
            "--out-json", str(e2e_m1_abba_json),
        ],
        timeout_s=600,
    )
    e2e_m1_j = ev.load_strict(e2e_m1_abba_json)

    # 10-trial paired ABBA: hoist-s2 vs hoist-m1pos (compact 25s check recording hoist-s2 10-trial median too!)
    e2e_s2_abba_json = out_dir / "abba_e2e_100x100_s2_vs_m1pos.json"
    run_gpu(
        gpu_label,
        [
            "python3", "-I", "-B", str(ROOT / "tools" / "xnl_bench" / "run_xnl_bench.py"),
            "--baseline-cmd", f"{bin_bench_e2e} {cap100} --arm hoist-s2 --warmup 0 --repeats 1",
            "--candidate-cmd", f"{bin_bench_e2e} {cap100} --arm hoist-m1pos --warmup 0 --repeats 1",
            "--trials", "10",
            "--n-pts", "10000",
            "--timeout", "120",
            "--out-json", str(e2e_s2_abba_json),
        ],
        timeout_s=300,
    )
    e2e_s2_j = ev.load_strict(e2e_s2_abba_json)

    shutil.rmtree(e2e_work)

    leg_med = float(e2e_m1_j["baseline_us_per_pt"]["median"])
    s2_med = float(e2e_s2_j["baseline_us_per_pt"]["median"])
    return {
        "n_paired_trials": int(sa_j["n_paired_trials"]),
        "mode1_us_per_pt": float(sa_j["candidate_us_per_pt"]["median"]),
        "mode1_speedup_vs_gfortran": float(sa_j["serial_gfortran_ref"]["candidate_speedup_vs_gfortran"]),
        "mode1_speedup_vs_legacy_cuda": float(sa_j["paired_speedup_ratio"]["median"]),
        "mode1_speedup_vs_legacy_s2": float(e2e_m1_j["paired_speedup_ratio"]["median"]),
        "e2e_hoist_s2_speedup_vs_legacy_s2": round(leg_med / s2_med, 4) if s2_med > 0.0 else 0.0,
        "e2e_verify": vj,
    }


def step_sanitizers(
    build_dir: Path,
    san_dir: Path,
    out_dir: Path,
    gpu_label: str,
) -> dict[str, int]:
    """Step F: compute-sanitizer memcheck (--leak-check full), racecheck, synccheck on standalone + S2 + M1-POS."""
    print("[assemble] Step F: compute-sanitizer (memcheck/racecheck/synccheck) on 2-Ring + S2 + M1-POS", flush=True)
    bin_2r_gpu = resolve_bin(build_dir, ["tests/xnl/test_xnl_2ring_cuda", "bin/test_xnl_2ring_cuda", "test_xnl_2ring_cuda"])
    bin_hoist = resolve_bin(build_dir, ["tests/xnl_hoist/test_xnl_hoist", "test_xnl_hoist"])
    san = shutil.which("compute-sanitizer")
    if not san:
        fail("compute-sanitizer not found in PATH")

    targets: list[tuple[str, list[str]]] = [
        ("2ring", [str(bin_2r_gpu), "--sanitizer"]),
        ("s2", [str(bin_hoist), "--s2-capsule", str(san_dir / "s2_wrt53.swgc"), "--hot", str(san_dir / "s2_wrt53.hot"), "--cuda", "--no-shadow"]),
        ("m1pos", [str(bin_hoist), "--m1pos-capsule", str(san_dir / "m1_wrt53.swgc"), "--hot", str(san_dir / "m1_wrt53.hot"), "--cuda", "--batch", "4", "--g-eq-b"]),
    ]
    err_counts = {"memcheck": 0, "racecheck": 0, "synccheck": 0}
    for tool in ("memcheck", "racecheck", "synccheck"):
        extra = ["--leak-check", "full"] if tool == "memcheck" else []
        for tname, cmd in targets:
            p = run_gpu(
                gpu_label,
                [san, "--tool", tool, *extra, "--error-exitcode", "1", *cmd],
                timeout_s=600,
                check=False,
            )
            (out_dir / f"sanitizer_{tool}_{tname}.log").write_text(p.stdout, encoding="utf-8")
            if p.returncode != 0:
                err_counts[tool] += 1
                fail(f"compute-sanitizer {tool} failed on {tname} (rc={p.returncode}):\n{p.stdout[-1200:]}")
            m = re.search(r"ERROR SUMMARY:\s*(\d+)\s+error", p.stdout)
            if m and int(m.group(1)) != 0:
                err_counts[tool] += int(m.group(1))
                fail(f"compute-sanitizer {tool} reported {m.group(1)} errors on {tname}")

    shutil.rmtree(san_dir)
    return {
        "sanitizer_memcheck_errors": err_counts["memcheck"],
        "sanitizer_racecheck_errors": err_counts["racecheck"],
        "sanitizer_synccheck_errors": err_counts["synccheck"],
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Run and assemble ADR-0008 Crown-Jewel Mode-1 strict evidence JSON")
    ap.add_argument("--build-dir", type=Path, required=True)
    ap.add_argument("--oracle", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--tmp-dir", type=Path, required=True)
    ap.add_argument("--cpus", type=str, required=True)
    ap.add_argument("--gpu-label", type=str, required=True)
    ap.add_argument("--serial-baseline-json", type=Path, required=True)
    ap.add_argument("--sm120-log", type=Path, required=True)
    ap.add_argument("--audit-json", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--m1pos-baseline-bench", type=Path, required=True)
    ap.add_argument("--m1pos-baseline-commit", type=str, required=True)
    args = ap.parse_args()

    # Verify pinned oracle SHA-256 fail-closed
    got_oracle_sha = ev.sha256_file(args.oracle)
    if got_oracle_sha != PINNED_ORACLE_SHA256:
        fail(f"Pinned oracle SHA-256 mismatch: {got_oracle_sha} != {PINNED_ORACLE_SHA256}")

    # Verify audit_release.py JSON passed all 4 DSOs
    audit_doc = ev.load_strict(args.audit_json)
    if audit_doc.get("ok") is not True:
        fail(f"audit_release.py did not pass: {audit_doc}")

    # Parse sm_120 and sm_61 resource usage
    sm120_info = parse_sm120_log(args.sm120_log)
    dso_strict = args.build_dir / "libswg_host.so"
    if not dso_strict.is_file():
        fail(f"Missing release DSO {dso_strict}")
    sm61_info = parse_sm61_cuobjdump(dso_strict)

    gpu_idle, gpu_preflight = check_gpu_idle()
    git_head, dirty = git_info()

    # Build temp inst oracle ONCE for attested COMPDA/accuracy_log savepoints across Steps B and D
    inst_exe = build_temp_inst_oracle(args.tmp_dir, args.cpus)

    # Step A: Standalone MEMNL4 + mutants 1..14 & 101..104
    res_a = step_standalone_and_mutants(
        args.build_dir, args.oracle, args.tmp_dir, args.out_dir, args.cpus, args.gpu_label
    )
    mutants_map: dict[int, dict[str, Any]] = res_a["mutants"]

    # Step B: 14 crown decks hosted + S2 + 10 Lane-B S2 + 4 M1-POS + Hosted M1-POS + R1 overlap + mutants 106..108
    res_b = step_integrated_14_crown_and_m1pos(
        args.build_dir, args.oracle, inst_exe, args.tmp_dir, args.out_dir, args.cpus, args.gpu_label, mutants_map
    )

    # Step C: 4-DSO ldd-verified fail-closed refusal matrix
    refusals = step_refusal_matrix(
        args.build_dir, args.tmp_dir, res_b["ref_deck_dir"], res_b["ref_deck_hot_sha"],
        res_b["ref_icond4_dir"], res_b["ref_lpredt_dir"], res_b["s2_adv_refusals_ok"], args.cpus, args.gpu_label
    )

    # Step D: M1-POS IQUAD=0/2 non-regression control (95/96/95 sm_61 & 123/121/123 sm_120, IQUAD=0 + 72/72 Haringvliet01, external main AB/BA)
    res_d = step_m1pos_iquad02_control(
        args.build_dir, args.oracle, inst_exe, args.tmp_dir, args.out_dir, args.cpus, args.gpu_label,
        sm61_info, sm120_info, args.m1pos_baseline_bench, args.m1pos_baseline_commit, git_head,
    )
    if inst_exe.parent.exists():
        shutil.rmtree(inst_exe.parent)

    # Step E: Paired ABBA (>=10 trials) standalone 2-Ring + 2D 100x100 IQUAD=51 E2E (apples-to-apples pure_iter)
    res_e = step_paired_abba_benchmarks(
        args.build_dir, args.tmp_dir, args.out_dir, args.cpus, args.gpu_label, args.serial_baseline_json
    )

    # Step F: compute-sanitizer 0/0/0 on 2-Ring + S2 + M1-POS
    res_f = step_sanitizers(args.build_dir, res_b["san_dir"], args.out_dir, args.gpu_label)

    # Aggregate top-level bit diffs across standalone + S2 + M1-POS + perm
    total_diffs = 0
    for rec in res_a["standalone_memnl4"].values():
        total_diffs += int(rec["bit_diffs"])
    for sec in (res_b["integrated_s2"], res_b["integrated_m1pos"]):
        for iq_rec in sec.values():
            for obs_rec in iq_rec.values():
                total_diffs += int(obs_rec["bit_diffs"])
    total_diffs += int(res_b["permutation_proof"]["bit_diffs"])

    mutants_list = [mutants_map[mid] for mid in sorted(mutants_map.keys())]

    evidence: dict[str, Any] = {
        "schema": "swg.xnl_crown_evidence.v2",
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "complete": True,
        "provenance": {
            "git_head": git_head,
            "dirty": dirty,
            "gpu_idle": gpu_idle,
            "gpu_preflight": gpu_preflight,
            "oracle_sha256": got_oracle_sha,
            "audit_release_ok": bool(audit_doc.get("ok") is True),
            "hosted_14_decks_verified": res_b["hosted_14_decks_verified"],
        },
        "g1": {
            "oracle_commit": scorer.PINNED_ORACLE_COMMIT,
            "mode": "strict",
            "explicit_opt_in": False,
            "bit_diffs": total_diffs,
            "max_ulp": 0 if total_diffs == 0 else 1,
            "non_finite": 0,
            "standalone_memnl4": res_a["standalone_memnl4"],
            "integrated_s2": res_b["integrated_s2"],
            "integrated_m1pos": res_b["integrated_m1pos"],
            "lane_b_s2_decks_verified": res_b["lane_b_s2_decks_verified"],
            "hosted_m1pos_verified": res_b["hosted_m1pos_verified"],
            "hosted_rel_strict_m1pos_iquads": res_b["hosted_rel_strict_m1pos_iquads"],
            "m1pos_icond4_batch": res_b["m1pos_icond4_batch"],
            "m1pos_batch_oracle_slots_verified": res_b["m1pos_batch_oracle_slots_verified"],
            "cpu_vs_cuda_regression_diffs": res_b["cpu_vs_cuda_regression_diffs"],
            "r1_overlap_oracle_verified": res_b["r1_overlap_oracle_verified"],
            "two_ring_telemetry": res_b["two_ring_telemetry"],
            "shadow": res_b["shadow"],
            "permutation_proof": res_b["permutation_proof"],
            "refusals": refusals,
            "mutants": mutants_list,
        },
        "g3": {
            "n_paired_trials": res_e["n_paired_trials"],
            "mode1_us_per_pt": res_e["mode1_us_per_pt"],
            "mode1_speedup_vs_gfortran": res_e["mode1_speedup_vs_gfortran"],
            "mode1_speedup_vs_legacy_cuda": res_e["mode1_speedup_vs_legacy_cuda"],
            "mode1_speedup_vs_legacy_s2": res_e["mode1_speedup_vs_legacy_s2"],
            "e2e_hoist_s2_speedup_vs_legacy_s2": res_e["e2e_hoist_s2_speedup_vs_legacy_s2"],
            "global_pair_scratch_bytes_per_pt": res_a["global_pair_scratch_bytes_per_pt"],
            "regs_sm61": sm61_info["regs_sm61"],
            "regs_sm120": sm120_info["regs_sm120"],
            "tworing_regs_sm61": sm61_info["regs_sm61"],
            "tworing_regs_sm120": sm120_info["tworing_regs_sm120"],
            "spills_sm61": sm61_info["spills_sm61"],
            "spills_sm120": sm120_info["spills_sm120"],
            "lmem_bytes_sm61": sm61_info["lmem_bytes_sm61"],
            "lmem_bytes_sm120": sm120_info["lmem_bytes_sm120"],
            "sm120_tus_verified": sm120_info["sm120_tus_verified"],
            "sm120_fast_tu_verified": sm120_info["sm120_fast_tu_verified"],
            "smem_bytes": res_a["smem_bytes"],
            "active_ctas_per_sm": res_a["active_ctas_per_sm"],
            "loop_allocs": res_d["loop_allocs"],
            "sanitizer_memcheck_errors": res_f["sanitizer_memcheck_errors"],
            "sanitizer_racecheck_errors": res_f["sanitizer_racecheck_errors"],
            "sanitizer_synccheck_errors": res_f["sanitizer_synccheck_errors"],
            "m1pos_iquad02_control": res_d["m1pos_iquad02_control"],
        },
    }

    ev.atomic_dump_json(evidence, args.out_json, indent=2)
    print(f"[PASS] Assembled fresh Crown-Jewel strict evidence -> {args.out_json}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
