#!/usr/bin/env python3
"""Portable promotion gate for v2.3.0 M1-POS unlocks (lane v23-m1pos-nstat-sph):
  1. SPHERICAL x IQUAD=2 (DIA) & SPHERICAL x SORDUP (PROPSC=2)
  2. SP-B (NSTATC=1 full physics + DYNDEP=1 + ITFRE=1 + ICOND=4 hotstart + PROPSC=3 S&L)

Supports BOTH --mode val (validation builds with SWG_ADMIT=implemented, proving release refusal stays intact)
AND --mode release (Wave-2 after flipping release rows on native RTX 5090 sm_120 + attested oracle).

Checks (exact pre-registered census, fail-closed, strict JSON via tests.lib.swg_evidence):
  1. audit_release (4/4 DSOs) + offline nvcc -cubin register/spill/PTX audit on sm_61 & sm_120
     (CUDA 13.x+ skips sm_61 cleanly as skipped_cuda13_no_pascal and checks sm_120).
  2. Hosted end-to-end 0-bit-diff parity (CUDA + CPU vs fresh --oracle AND pinned case.json hashes)
     across all 8 decks (4 spherical + 4 SP-B), with swg_run.jsonl witness + non-zero branch counters.
  3. 3-seed permuted-within-level DAG invariance (SWG_M1A_ORDER=shuffled, seeds 1..3) on 5 decks.
  4. compute-sanitizer (memcheck + racecheck + synccheck, 0/0/0 errors, non-vacuous CUDA witness) on 4 decks.
  5. Real mutant kill checks (coslat, dspher, snl2, dyndep-cas, sandl) via swg_evidence.mutant_killed
     (wrapper_rc == 0, compared > 0, mismatches > 0 — never crash or timeout).
  6. Negative controls:
     - --mode val: release host/swangpu (even with SWG_ADMIT=implemented) refuses all 8 unpromoted decks
       (advance_status == -4, gpu_admitted is False, norm_end absent, zero outputs written).
     - both modes: val_prod without SWG_ADMIT refuses; unpromoted KSPHER>0 x IQUAD=51, KSPHER>0 x PROPSC=3,
       and PNUMS(30)!=0 fail closed on release host/swangpu.
  7. Atomic strict gate.json + --verify-gate + --selftest.
"""
import argparse
import datetime
import hashlib
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import zlib

_CHECKOUT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _CHECKOUT not in sys.path:
    sys.path.insert(0, _CHECKOUT)
from tests.lib import swg_evidence as E  # noqa: E402

SCHEMA = "swg-v23-m1pos-promo-gate-1"
PRINT_STAMP = re.compile(rb"^\s+Execution started at \d{8}\.\d{6}\s*$")
SWG_PREFIX = b" SWG: "
NVCC_REL_RE = re.compile(r"release\s+(\d+)\.(\d+)")
RES_FUNC_RE = re.compile(r"^\s*Function\s+(\S+):")
RES_LINE_RE = re.compile(r"REG:(\d+)\s+STACK:(\d+)\s+SHARED:(\d+)\s+LOCAL:(\d+)")
PTXAS_SPILL_RE = re.compile(r"(\d+)\s+bytes\s+stack\s+frame,\s*(\d+)\s+bytes\s+spill\s+stores,\s*(\d+)\s+bytes\s+spill\s+loads")
SAN_SUMMARY_RE = re.compile(r"ERROR SUMMARY:\s+(\d+)\s+errors?")
SAN_RACECHECK_RE = re.compile(r"RACECHECK SUMMARY:\s+(\d+)\s+hazards?\s+displayed\s+\((\d+)\s+errors?,\s+(\d+)\s+warnings?\)")
ATTEST_KEYS = {
    "kind", "version", "exe_sha256", "pinned_exe_sha256", "tarball_sha256", "flags",
    "compiler", "patches_sha256", "host", "outputs_identical", "review", "decision",
}

ZERO_FAULT_COUNTERS = ("emax_clamp", "non_finite", "nl_uncovered", "sbot_dev_uncovered")

# Pre-registered 8 promotion decks (4 spherical + 4 SP-B).
PROMO_DECKS = (
    {
        "name": "m1b_spherical",
        "group": "spherical",
        "dispatches": 1,
        "required_counters": ("dspher",),
        "rel_refuse_dispatches": 1,
        "rel_refuse_substr": "SORDUP",
    },
    {
        "name": "m3_sph_iquad2_dia",
        "group": "spherical",
        "dispatches": 1,
        "required_counters": ("dspher", "snl2_tasks"),
        "rel_refuse_dispatches": 1,
        "rel_refuse_substr": "IQUAD=2",
    },
    {
        "name": "m3_sph_sordup_fullphys",
        "group": "spherical",
        "dispatches": 1,
        "required_counters": ("dspher", "triad_active"),
        "rel_refuse_dispatches": 1,
        "rel_refuse_substr": "SORDUP",
    },
    {
        "name": "m3_sph_sordup_dia",
        "group": "spherical",
        "dispatches": 1,
        "required_counters": ("dspher", "snl2_tasks", "sbot_cf"),
        "rel_refuse_dispatches": 1,
        "rel_refuse_substr": "IQUAD=2",
    },
    {
        "name": "m3_nstat_bsbt_fullphys",
        "group": "sp_b",
        "dispatches": 3,
        "required_counters": ("nstat_time", "snl2_tasks", "triad_active"),
        "rel_refuse_dispatches": 1,
        "rel_refuse_substr": "gpu-implemented only",
    },
    {
        "name": "m3_nstat_sordup_fullphys",
        "group": "sp_b",
        "dispatches": 4,
        "required_counters": ("nstat_time", "snl2_tasks", "triad_active", "sandl_tasks"),
        "rel_refuse_dispatches": 2,
        "rel_refuse_substr": "init.icond=4 is gpu-implemented",
    },
    {
        "name": "m3_nstat_sl_fullphys",
        "group": "sp_b",
        "dispatches": 3,
        "required_counters": ("nstat_time", "snl2_tasks", "sandl_tasks", "sandl_downgrade"),
        "rel_refuse_dispatches": 1,
        "rel_refuse_substr": "PROPSC=3",
    },
    {
        "name": "m3_nstat_dyndep_hotstart",
        "group": "sp_b",
        "dispatches": 4,
        "required_counters": ("nstat_time", "dyndep_cas", "swsip_iter", "snl2_tasks"),
        "rel_refuse_dispatches": 1,
        "rel_refuse_substr": "depth.dyndep=1",
    },
)
DECK_BY_NAME = {d["name"]: d for d in PROMO_DECKS}

PERM_DECKS = (
    "m3_sph_iquad2_dia",
    "m3_sph_sordup_fullphys",
    "m3_sph_sordup_dia",
    "m3_nstat_dyndep_hotstart",
    "m3_nstat_sl_fullphys",
)
PERM_SEEDS = (1, 2, 3)

SANITIZER_TOOLS = ("memcheck", "racecheck", "synccheck")
SANITIZER_DECKS = (
    "m3_sph_sordup_dia",
    "m3_nstat_dyndep_hotstart",
    "m3_nstat_sl_fullphys",
)

MUTANTS = (
    ("coslat", "m3_sph_sordup_dia"),
    ("dspher", "m3_sph_sordup_dia"),
    ("snl2", "m3_sph_iquad2_dia"),
    ("dyndep-cas", "m3_nstat_dyndep_hotstart"),
    ("sandl", "m3_nstat_sl_fullphys"),
)

UNPROMOTED_VARIANTS = (
    ("sph_iquad51", "m3_sph_iquad2_dia", 1, "IQUAD=51"),
    ("sph_propsc3_sl", "m3_sph_sordup_fullphys", 1, "PROPSC=3"),
    ("sph_nstatc1", "m3_sph_sordup_fullphys", 1, "nonstationary / DYNDEP"),
    ("sph_dyndep1", "m3_sph_sordup_fullphys", 1, "nonstationary / DYNDEP"),
    ("pnums30_alfa", "m3_sph_iquad2_dia", 1, "PNUMS(30)"),
    ("xnl_nstatc1", "m3_nstat_bsbt_fullphys", 1, "IQUAD=51/52/53"),
    ("xnl_icond4", "m3_nstat_sordup_fullphys", 2, "IQUAD=51/52/53"),
    ("unfixtured_ladds", "m3_sph_iquad2_dia", 1, "LADDS=1"),
)

DIRECT_SPHERICAL_DECKS = (
    "m3_sph_iquad2_dia",
    "m3_sph_sordup_dia",
    "m3_sph_sordup_fullphys",
)
DIRECT_SPB_REFUSE_DECKS = (
    "m3_nstat_bsbt_fullphys",
    "m3_nstat_dyndep_hotstart",
    "m3_nstat_sl_fullphys",
)

# Register ceilings pinned from main @ 64446cc (sm_61 / CUDA 12.x sm_120) and RTX 5090 CUDA 13.1 receipts.
REG_CEILINGS = {
    ("sm_61", 12): {"nodia": 95, "dia": 96, "memnl4": 96},
    ("sm_120", 12): {"nodia": 123, "dia": 121, "memnl4": 123},
    ("sm_120", 13): {"nodia": 128, "dia": 128, "memnl4": 128},
}


def expected_check_names(mode):
    """Exact pre-registered check census for the chosen mode ('val' or 'release')."""
    names = ["oracle.identity", "cubin.audit_release", "cubin.offline_sm61_sm120"]
    for d in PROMO_DECKS:
        n = d["name"]
        names.append(f"parity.{n}.serial_ref")
        names.append(f"parity.{n}.cuda")
        names.append(f"parity.{n}.cpu")
    for n in PERM_DECKS:
        names.append(f"perm.{n}.3seeds")
    for n in SANITIZER_DECKS:
        for tool in SANITIZER_TOOLS:
            names.append(f"sanitizer.{n}.{tool}")
    for mut, n in MUTANTS:
        names.append(f"mutant.{mut}.{n}")
    if mode == "val":
        for d in PROMO_DECKS:
            names.append(f"neg.release_refuses.{d['name']}")
    names.append("neg.prod_no_admit_refuses")
    for vname, _, _, _ in UNPROMOTED_VARIANTS:
        names.append(f"neg.unpromoted.{vname}")
    if mode == "release":
        names.extend([
            "direct.swg_serve.spherical_and_icond4.cuda",
            "direct.swg_serve.spherical_and_icond4.cpu",
            "direct.swg_serve.refusals",
            "direct.batch_fullphys.spherical_and_warm.cuda",
            "direct.batch_fullphys.spherical_and_warm.cpu",
            "direct.batch_fullphys.refusals",
        ])
    return names


def clean_env(extra=None):
    """Return a clean environment with all SWG_* variables scrubbed except explicit overrides."""
    e = {k: v for k, v in os.environ.items() if not k.startswith("SWG_")}
    e["LC_ALL"] = "C"
    e["PYTHONDONTWRITEBYTECODE"] = "1"
    if extra:
        e.update(extra)
    return e


def run_cmd(cmd, *, cwd=None, env=None, timeout=600, split=False):
    try:
        p = subprocess.run(
            cmd,
            cwd=cwd,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE if split else subprocess.STDOUT,
            text=True,
            errors="replace",
            timeout=timeout,
        )
        return (p.returncode, p.stdout, p.stderr) if split else (p.returncode, p.stdout)
    except subprocess.TimeoutExpired:
        return (124, "", "timeout") if split else (124, "timeout")
    except OSError as ex:
        msg = f"{type(ex).__name__}: {ex}"
        return (127, "", msg) if split else (127, msg)


def pin_prefix(cpus):
    return ["nice", "-n", "19", "taskset", "-c", cpus]


def gpu_prefix(root, label, timeout):
    return [
        "setsid", "-w",
        os.path.join(root, "scripts", "gpu_run.sh"),
        "--label", label,
        "--timeout", str(timeout),
        "--wait", "7200",
        "--",
    ]


# -------------------------------------------------------------------------------------- pure judges (unit-tested by --selftest)
def print_body(data):
    """Exact L0012 PRINT compare rule: strip only the line-3 wall-clock stamp and ' SWG: ' notes."""
    lines = data.split(b"\n")
    stamps = [i for i, ln in enumerate(lines) if PRINT_STAMP.match(ln)]
    notes = [ln for ln in lines if ln.startswith(SWG_PREFIX)]
    body = [ln for i, ln in enumerate(lines) if i not in stamps and not ln.startswith(SWG_PREFIX)]
    return body, stamps, notes


def list_rel_files(root):
    out = []
    for dp, dns, fns in os.walk(root):
        dns.sort()
        for fn in sorted(fns):
            out.append(os.path.relpath(os.path.join(dp, fn), root))
    return sorted(out)


def compare_run_dirs(ref_dir, test_dir, expected_dispatches):
    """Bytewise comparison of serial-oracle run dir vs hosted run dir (0 IEEE-754 bit diffs + PRINT rule)."""
    fa = [f for f in list_rel_files(ref_dir) if f not in ("stdout.txt", "stderr.txt")]
    fb = [f for f in list_rel_files(test_dir) if f not in ("swg_run.jsonl", "stdout.txt", "stderr.txt")]
    missing = sorted(set(fa) - set(fb))
    extra = sorted(set(fb) - set(fa))
    different = []
    print_rule_ok = False
    print_info = {}
    for fn in sorted(set(fa) & set(fb)):
        with open(os.path.join(ref_dir, fn), "rb") as f:
            ba = f.read()
        with open(os.path.join(test_dir, fn), "rb") as f:
            bb = f.read()
        if fn == "PRINT":
            body_a, stamps_a, notes_a = print_body(ba)
            body_b, stamps_b, notes_b = print_body(bb)
            print_rule_ok = (
                stamps_a == [2]
                and stamps_b == [2]
                and len(notes_a) == 0
                and len(notes_b) == expected_dispatches
                and body_a == body_b
            )
            print_info = {
                "stamps_ref": stamps_a,
                "stamps_test": stamps_b,
                "swg_notes_ref": len(notes_a),
                "swg_notes_test": len(notes_b),
                "body_equal": body_a == body_b,
            }
            if not print_rule_ok:
                different.append("PRINT")
        elif ba != bb:
            different.append(fn)
    identical = (not missing) and (not extra) and (not different) and len(fa) >= 3 and print_rule_ok
    return {
        "identical": identical,
        "files_compared": len(set(fa) & set(fb)),
        "missing": missing,
        "extra": extra,
        "different": different,
        "print": print_info,
    }


def judge_admitted_run_record(recs, *, backend, mode, expected_dispatches, required_counters, required_hook=None):
    """Fail-closed witness judge on swg_run.jsonl of an admitted M1-POS run."""
    errs = []
    hdrs = [r for r in recs if type(r) is dict and r.get("type") == "run"]
    disps = [r for r in recs if type(r) is dict and r.get("type") == "dispatch"]
    if len(hdrs) != 1:
        errs.append(f"expected 1 run header, got {len(hdrs)}")
    elif hdrs[0].get("fp_profile") != "strict":
        errs.append(f"run header fp_profile={hdrs[0].get('fp_profile')!r} != 'strict'")
    if len(disps) != expected_dispatches:
        errs.append(f"dispatches={len(disps)} != expected {expected_dispatches}")

    want_adm = "gpu-implemented" if mode == "val" else "gpu-validated"
    want_bin = "validation" if (mode == "val" or required_hook is not None) else "release"
    summed = {k: 0 for k in required_counters}
    faults = {k: 0 for k in ZERO_FAULT_COUNTERS}
    iters = []

    for i, d in enumerate(disps):
        tag = f"disp[{i}]"
        if d.get("gpu_admitted") is not True:
            errs.append(f"{tag}: gpu_admitted={d.get('gpu_admitted')!r}")
        if d.get("backend") != backend:
            errs.append(f"{tag}: backend={d.get('backend')!r} != {backend!r}")
        if not E.rc_ok(d.get("advance_status")):
            errs.append(f"{tag}: advance_status={d.get('advance_status')!r} != 0")
        if d.get("admission") != want_adm:
            errs.append(f"{tag}: admission={d.get('admission')!r} != {want_adm!r}")
        if d.get("binary") != want_bin:
            errs.append(f"{tag}: binary={d.get('binary')!r} != {want_bin!r}")
        if d.get("fp_profile") != "strict":
            errs.append(f"{tag}: fp_profile={d.get('fp_profile')!r} != 'strict'")
        if d.get("error") is not None:
            errs.append(f"{tag}: error={d.get('error')!r}")
        sol = d.get("solve")
        if type(sol) is not dict:
            errs.append(f"{tag}: missing solve object")
            continue
        if sol.get("slice") != "m1pos":
            errs.append(f"{tag}: solve.slice={sol.get('slice')!r} != 'm1pos'")
        if sol.get("backend") != backend:
            errs.append(f"{tag}: solve.backend={sol.get('backend')!r} != {backend!r}")
        if sol.get("fp_profile") != "strict":
            errs.append(f"{tag}: solve.fp_profile={sol.get('fp_profile')!r} != 'strict'")
        it = sol.get("iterations")
        if not (E.is_exact_int(it) and it > 0):
            errs.append(f"{tag}: solve.iterations={it!r} (need int > 0)")
        else:
            iters.append(it)
        hooks = sol.get("test_hooks")
        if type(hooks) is not list:
            errs.append(f"{tag}: solve.test_hooks not a list")
        else:
            if required_hook is not None and required_hook not in hooks:
                errs.append(f"{tag}: missing required hook {required_hook!r} in {hooks!r}")
            if mode == "release" and required_hook is None and hooks:
                errs.append(f"{tag}: release run must have empty test_hooks, got {hooks!r}")
        cnt = sol.get("counters")
        if type(cnt) is not dict:
            errs.append(f"{tag}: solve.counters missing")
            continue
        for k in required_counters:
            v = cnt.get(k)
            if not E.is_exact_int(v) or v < 0:
                errs.append(f"{tag}: counter {k}={v!r} invalid")
            else:
                summed[k] += v
        for k in ZERO_FAULT_COUNTERS:
            v = cnt.get(k)
            if not E.is_exact_int(v) or v != 0:
                errs.append(f"{tag}: fault counter {k}={v!r} != 0")
            else:
                faults[k] += v

    for k, v in summed.items():
        if v <= 0:
            errs.append(f"required branch counter {k} summed to {v} (must be > 0)")

    return {
        "ok": len(errs) == 0,
        "errors": errs,
        "dispatches": len(disps),
        "iterations": iters,
        "branch_counters": summed,
        "fault_counters": faults,
    }


def judge_refusal_run(recs, *, norm_end_exists, outputs_present, print_text, expected_dispatches,
                      expected_substr, expected_fp_profile="strict", expected_binary="release",
                      expected_admission="gpu-validated"):
    """Fail-closed judge for negative-control refusal runs (SWG_FALLBACK=none)."""
    errs = []
    if norm_end_exists is not False:
        errs.append("norm_end unexpectedly exists on refused run")
    if outputs_present:
        errs.append(f"unexpected output files created: {outputs_present}")
    if "SWAN_GPU dispatch failed" not in print_text and "fallback=none" not in print_text:
        errs.append("PRINT missing fail-closed refusal marker")
    disps = [r for r in recs if type(r) is dict and r.get("type") == "dispatch"]
    if len(disps) != expected_dispatches:
        errs.append(f"dispatches={len(disps)} != expected {expected_dispatches}")
    if not disps:
        return {"ok": False, "errors": errs, "dispatches": 0, "reason": ""}
    last = disps[-1]
    if last.get("gpu_admitted") is not False:
        errs.append(f"last dispatch gpu_admitted={last.get('gpu_admitted')!r} (need False)")
    st = last.get("advance_status")
    if not (E.is_exact_int(st) and st == -4):
        errs.append(f"last dispatch advance_status={st!r} != -4 (SWG_ERR_NO_FALLBACK)")
    if last.get("fp_profile") != expected_fp_profile:
        errs.append(f"fp_profile={last.get('fp_profile')!r} != {expected_fp_profile!r}")
    if last.get("binary") != expected_binary:
        errs.append(f"binary={last.get('binary')!r} != {expected_binary!r}")
    if last.get("admission") != expected_admission:
        errs.append(f"admission={last.get('admission')!r} != {expected_admission!r}")
    reason = last.get("reason") if type(last.get("reason")) is str else ""
    if expected_substr and expected_substr not in reason:
        errs.append(f"reason {reason[:120]!r} does not contain {expected_substr!r}")
    return {
        "ok": len(errs) == 0,
        "errors": errs,
        "dispatches": len(disps),
        "advance_status": st,
        "reason": reason[:200],
    }


def judge_stat_first_dyndep(recs):
    """Opus v23 Pass-2 P2.6 #1: the sph_dyndep1 refusal must happen at dispatch 1 with NSTATC=0, DYNDEP=1, KSPHER=1
    (effective options of the run record), so it reaches the spherical arm through DYNDEP alone."""
    disps = [r for r in recs if type(r) is dict and r.get("type") == "dispatch"]
    opts = disps[0].get("options") if disps and type(disps[0].get("options")) is dict else {}
    got = {k: opts.get(k) for k in ("NSTATC", "DYNDEP", "KSPHER")}
    # DYNDEP is a Fortran LOGICAL in the capsule: the run record writes it as JSON true/false
    ok = (len(disps) == 1 and disps[0].get("n") == 1 and E.is_exact_int(got["NSTATC"]) and got["NSTATC"] == 0
          and got["DYNDEP"] is True and E.is_exact_int(got["KSPHER"]) and got["KSPHER"] == 1)
    return {"options": got, "ok": ok}


def parse_cuobjdump_resources(text):
    """Parse `cuobjdump --dump-resource-usage` output into structured kernel resource stats."""
    kernels = []
    cur = None
    for ln in text.splitlines():
        m = RES_FUNC_RE.match(ln)
        if m:
            cur = m.group(1)
            continue
        m2 = RES_LINE_RE.search(ln)
        if m2 and cur is not None:
            kernels.append({
                "name": cur,
                "reg": int(m2.group(1)),
                "stack": int(m2.group(2)),
                "shared": int(m2.group(3)),
                "local": int(m2.group(4)),
            })
            cur = None
    m1_all = [k for k in kernels if "M1PosPointFn" in k["name"]]
    m1_nodia = [k for k in m1_all if "level_kernel" in k["name"] and "M1FastVariantE2" in k["name"]]
    m1_dia = [k for k in m1_all if "level_kernel" in k["name"] and "M1FastVariantE1" in k["name"]]
    m1_memnl4 = [k for k in m1_all if "level_kernel" in k["name"] and "M1FastVariantE3" in k["name"]]
    spills = [k for k in kernels if k["stack"] > 0 or k["local"] > 0]
    return {
        "total_kernels": len(kernels),
        "m1pos_kernels": len(m1_all),
        "nodia_count": len(m1_nodia),
        "dia_count": len(m1_dia),
        "memnl4_count": len(m1_memnl4),
        "nodia_max_reg": max((k["reg"] for k in m1_nodia), default=0),
        "dia_max_reg": max((k["reg"] for k in m1_dia), default=0),
        "memnl4_max_reg": max((k["reg"] for k in m1_memnl4), default=0),
        "spill_kernels": len(spills),
        "spills": spills[:5],
    }


def judge_cubin_arch(arch, cuda_major, nvcc_rc, ptxas_text, ptx_count, res):
    """Fail-closed judge of one offline cubin architecture compile + cuobjdump resource/PTX census."""
    errs = []
    if not E.rc_ok(nvcc_rc):
        errs.append(f"nvcc rc={nvcc_rc!r} != 0")
    if not (E.is_exact_int(ptx_count) and ptx_count == 0):
        errs.append(f"ptx_count={ptx_count!r} != 0")
    ptxas_spills = 0
    ptxas_stack = 0
    for m in PTXAS_SPILL_RE.finditer(ptxas_text):
        ptxas_stack = max(ptxas_stack, int(m.group(1)))
        ptxas_spills = max(ptxas_spills, int(m.group(2)) + int(m.group(3)))
    if ptxas_spills > 0 or ptxas_stack > 0:
        errs.append(f"ptxas nonzero stack={ptxas_stack} spills={ptxas_spills}")
    if res["total_kernels"] < 18 or res["m1pos_kernels"] < 18:
        errs.append(f"too few kernels: total={res['total_kernels']} m1pos={res['m1pos_kernels']}")
    if res["spill_kernels"] != 0:
        errs.append(f"cuobjdump spill_kernels={res['spill_kernels']} != 0")
    if res["nodia_count"] < 1 or res["dia_count"] < 1 or res["memnl4_count"] < 1:
        errs.append(f"missing level_kernel variants nodia={res['nodia_count']} dia={res['dia_count']} memnl4={res['memnl4_count']}")
    lim_key = (arch, 12 if cuda_major == 12 else 13)
    ceil = REG_CEILINGS.get(lim_key)
    if ceil is None:
        errs.append(f"no register ceiling table for {lim_key!r}")
    else:
        for variant, rkey in (("nodia", "nodia_max_reg"), ("dia", "dia_max_reg"), ("memnl4", "memnl4_max_reg")):
            rv = res[rkey]
            if not (E.is_exact_int(rv) and 1 <= rv <= ceil[variant]):
                errs.append(f"{arch} {rkey}={rv!r} outside 1..{ceil[variant]}")
    return {
        "ok": len(errs) == 0,
        "arch": arch,
        "cuda_major": cuda_major,
        "nvcc_rc": nvcc_rc,
        "ptx_count": ptx_count,
        "ptxas_max_stack": ptxas_stack,
        "ptxas_max_spills": ptxas_spills,
        "ceilings": ceil,
        "resources": res,
        "errors": errs,
    }


def parse_sanitizer_log(tool, rc, log_text):
    """Fail-closed compute-sanitizer log parser (E52a: parse --log-file, never stdout)."""
    errs = []
    if not E.rc_ok(rc):
        errs.append(f"compute-sanitizer rc={rc!r} != 0")
    if tool == "racecheck":
        ms = SAN_RACECHECK_RE.findall(log_text)
        if not ms:
            errs.append("missing 'RACECHECK SUMMARY:' line in sanitizer log")
            n_haz, n_err, n_warn = -1, -1, -1
        else:
            n_haz = sum(int(h) for h, _, _ in ms)
            n_err = sum(int(e) for _, e, _ in ms)
            n_warn = sum(int(w) for _, _, w in ms)
            if n_haz != 0 or n_err != 0 or n_warn != 0:
                errs.append(f"racecheck reported hazards={n_haz} errors={n_err} warnings={n_warn}")
        return {
            "ok": len(errs) == 0,
            "tool": tool,
            "rc": rc,
            "hazards": n_haz,
            "error_count": n_err,
            "warnings": n_warn,
            "summaries": len(ms),
            "errors": errs,
        }
    ms = SAN_SUMMARY_RE.findall(log_text)
    if not ms:
        errs.append("missing 'ERROR SUMMARY:' line in sanitizer log")
        n_err = -1
    else:
        counts = [int(x) for x in ms]
        n_err = sum(counts)
        if n_err != 0:
            errs.append(f"sanitizer reported {n_err} errors (summaries={counts})")
    return {"ok": len(errs) == 0, "tool": tool, "rc": rc, "error_count": n_err, "summaries": len(ms), "errors": errs}


def judge_oracle_identity(root, oracle_exe, attest_path):
    """Verify oracle executable against cmake/oracle_pin.txt and optional cross-host attestation."""
    ev = {"oracle_exe": oracle_exe, "oracle_sha256": None, "pin_sha256": None, "mode": None, "errors": []}
    try:
        pin = E.load_kv_strict(os.path.join(root, "cmake", "oracle_pin.txt"))
    except (OSError, ValueError) as ex:
        ev["errors"].append(f"oracle_pin.txt: {type(ex).__name__}: {ex}")
        return False, ev
    ev["pin_sha256"] = pin.get("exe_sha256")
    if not os.path.isfile(oracle_exe) or not os.access(oracle_exe, os.X_OK):
        ev["errors"].append(f"oracle executable missing or not executable: {oracle_exe}")
        return False, ev
    osha = E.sha256_file(oracle_exe)
    ev["oracle_sha256"] = osha
    if osha == pin.get("exe_sha256"):
        ev["mode"] = "pinned"
        if attest_path:
            ev["errors"].append("pinned oracle must not be paired with an attestation override")
            return False, ev
        return True, ev
    if attest_path:
        ev["mode"] = "attested"
        try:
            a, raw = E.load_strict_bytes(attest_path)
            ev["attestation_sha256"] = E.sha256_bytes(raw)
        except (OSError, ValueError) as ex:
            ev["errors"].append(f"attestation: {type(ex).__name__}: {ex}")
            return False, ev
        if type(a) is not dict or set(a) != ATTEST_KEYS:
            ev["errors"].append("attestation keys mismatch")
            return False, ev
        if a["kind"] != "swan_gpu_oracle_attestation" or not (E.is_exact_int(a["version"]) and a["version"] == 1):
            ev["errors"].append("attestation kind/version invalid")
        if a["exe_sha256"] != osha or not E.is_real_digest(a["exe_sha256"]):
            ev["errors"].append("attestation exe_sha256 != oracle executable")
        if a["pinned_exe_sha256"] != pin.get("exe_sha256"):
            ev["errors"].append("attestation pinned_exe_sha256 != pin")
        if a["tarball_sha256"] != pin.get("tarball_sha256"):
            ev["errors"].append("attestation tarball_sha256 != pin")
        if a["flags"] != pin.get("flags"):
            ev["errors"].append("attestation flags != pin")
        if a["outputs_identical"] is not True:
            ev["errors"].append("attestation outputs_identical must be true")
        if not E.is_real_digest(a["patches_sha256"]):
            ev["errors"].append("attestation patches_sha256 invalid")
        for k in ("compiler", "host", "review"):
            if not E.is_nonempty_str(a[k]):
                ev["errors"].append(f"attestation {k} empty")
        if not (type(a["decision"]) is str and re.fullmatch(r"L\d{4}", a["decision"])):
            ev["errors"].append("attestation decision invalid")
        return len(ev["errors"]) == 0, ev
    # Cross-host oracle without explicit attestation file: accepted ONLY because every deck enforces
    # serial_reproduces_reference against the pinned bbd80445 SHA-256 outputs in case.json!
    ev["mode"] = "cross_host_ref_verified"
    return True, ev


def verify_gate_doc(doc, expected_mode=None, expected_sha=None, allow_dirty=False):
    """Fail-closed strict structural verifier of gate.json (re-read from disk)."""
    errs = []
    try:
        E.require_dict(
            doc,
            required_keys=(
                "schema", "mode", "utc", "git_head", "git_dirty", "pass",
                "oracle", "toolchain", "checks", "summary",
            ),
            exact=True,
            what="gate.json",
        )
    except E.EvidenceError as ex:
        return [str(ex)]
    if doc["schema"] != SCHEMA:
        errs.append(f"schema={doc['schema']!r} != {SCHEMA!r}")
    mode = doc["mode"]
    if mode not in ("val", "release"):
        errs.append(f"mode={mode!r} invalid")
    if expected_mode is not None and mode != expected_mode:
        errs.append(f"mode={mode!r} != expected {expected_mode!r}")
    if doc["pass"] is not True:
        errs.append(f"pass={doc['pass']!r} (need True)")
    if type(doc["git_dirty"]) is not bool:
        errs.append(f"git_dirty={doc['git_dirty']!r} not bool")
    elif not allow_dirty and doc["git_dirty"] is not False:
        errs.append("git_dirty is True (clean commit required unless --allow-dirty)")
    if not (type(doc["git_head"]) is str and re.fullmatch(r"[0-9a-f]{40}", doc["git_head"])):
        errs.append(f"git_head={doc['git_head']!r} invalid")
    elif expected_sha is not None and doc["git_head"] != expected_sha:
        errs.append(f"git_head={doc['git_head']!r} != expected {expected_sha!r}")
    ora = doc["oracle"]
    if type(ora) is not dict or not E.is_real_digest(ora.get("oracle_sha256")):
        errs.append("oracle.oracle_sha256 missing or invalid")
    checks = doc["checks"]
    if type(checks) is not dict:
        errs.append("checks must be a dict")
    else:
        if mode in ("val", "release"):
            errs.extend(E.check_exact_names(list(checks.keys()), expected_check_names(mode)))
        for k, v in checks.items():
            if type(v) is not dict or "ok" not in v or "ev" not in v or set(v) != {"ok", "ev"}:
                errs.append(f"check {k}: malformed entry")
            elif v["ok"] is not True:
                errs.append(f"check {k}: ok={v['ok']!r}")
    summ = doc["summary"]
    if type(summ) is not dict:
        errs.append("summary must be a dict")
    else:
        for k in ("total", "passed", "failed"):
            if not E.is_exact_int(summ.get(k)):
                errs.append(f"summary.{k}={summ.get(k)!r} not exact int")
        if (
            E.is_exact_int(summ.get("total"))
            and E.is_exact_int(summ.get("passed"))
            and E.is_exact_int(summ.get("failed"))
            and type(checks) is dict
        ):
            if summ["total"] != len(checks) or summ["passed"] != len(checks) or summ["failed"] != 0:
                errs.append(f"summary counts mismatch: {summ!r} vs len(checks)={len(checks)}")
    return errs


# -------------------------------------------------------------------------------------- case staging & execution helpers
def stage_case(root, case_name, dst_dir):
    """Copy frozen deck & inputs into a fresh run dir (never symlink, E58) and verify input SHA-256s."""
    cdir = os.path.join(root, "tests", "cases", case_name)
    meta = E.load_strict(os.path.join(cdir, "case.json"))
    shutil.rmtree(dst_dir, ignore_errors=True)
    os.makedirs(dst_dir, exist_ok=True)
    deck_src = os.path.join(cdir, meta["deck"])
    got_deck_sha = E.sha256_file(deck_src)
    if got_deck_sha != meta["deck_sha256"]:
        raise E.EvidenceError(f"{case_name}: deck sha256 mismatch {got_deck_sha} != {meta['deck_sha256']}")
    shutil.copy2(deck_src, os.path.join(dst_dir, "INPUT"))
    for inp in meta["inputs"]:
        src = os.path.join(root, inp["src"])
        got_sha = E.sha256_file(src)
        if got_sha != inp["sha256"]:
            raise E.EvidenceError(f"{case_name}: input {inp['name']} sha256 mismatch {got_sha} != {inp['sha256']}")
        shutil.copy2(src, os.path.join(dst_dir, inp["name"]))
    return meta


def apply_unpromoted_edit(variant_name, deck_text):
    """Deterministic source edits for the 6 unpromoted negative controls."""
    if variant_name == "sph_iquad51":
        needle = "GEN3 WESTH DRAG WU"
        if needle not in deck_text:
            raise E.EvidenceError(f"{variant_name}: missing anchor {needle!r}")
        return deck_text.replace(needle, needle + "\nQUAD iquad=51", 1)
    if variant_name == "sph_propsc3_sl":
        out = "MODE NONSTATIONARY TWODIMENSIONAL\n" + deck_text
        if "NUM STOPC 0.005 0.01 0.005 99.5 STAT 10" not in out or "\nCOMPUTE\n" not in out:
            raise E.EvidenceError(f"{variant_name}: missing expected STAT/COMPUTE anchors")
        out = out.replace("NUM STOPC 0.005 0.01 0.005 99.5 STAT 10", "NUM STOPC NONSTAT 4\nINITIAL ZERO", 1)
        out = out.replace("\nCOMPUTE\n", "\nCOMPUTE NONSTAT 20000101.000000 1 MIN 20000101.000100\n", 1)
        return out
    if variant_name == "sph_nstatc1":
        out = "MODE NONSTATIONARY TWODIMENSIONAL\n" + deck_text
        if "NUM STOPC 0.005 0.01 0.005 99.5 STAT 10" not in out or "\nCOMPUTE\n" not in out:
            raise E.EvidenceError(f"{variant_name}: missing expected STAT/COMPUTE anchors")
        out = out.replace("NUM STOPC 0.005 0.01 0.005 99.5 STAT 10", "PROP BSBT\nNUM STOPC NONSTAT 4\nINITIAL ZERO", 1)
        out = out.replace("\nCOMPUTE\n", "\nCOMPUTE NONSTAT 20000101.000000 1 MIN 20000101.000100\n", 1)
        return out
    if variant_name == "sph_dyndep1":
        out = "MODE NONSTATIONARY TWODIMENSIONAL\n" + deck_text
        bot_anchor = "READINP BOTTOM 1. 'm3_sph_sordup_fullphys.bot' 3 0 FREE"
        if bot_anchor not in out or "NUM STOPC 0.005 0.01 0.005 99.5 STAT 10" not in out or "\nCOMPUTE\n" not in out:
            raise E.EvidenceError(f"{variant_name}: missing expected BOTTOM/STAT/COMPUTE anchors")
        out = out.replace(
            bot_anchor,
            bot_anchor
            + "\nINPGRID WLEV 0. 35. 0. 1 1 0.48 0.32 NONSTAT 20000101.000000 1 MIN 20000101.000400"
            + "\nREADINP WLEV 1. 'sph_wlev.dat' 1 0 FREE",
            1,
        )
        # STAT-first (Opus v23 Pass-2 P2.6 #1, lane v24-contracts-docker): COMPUTE STAT, then COMPUTE NONSTAT, with the
        # nonstationary WLEV grid making DYNDEP=1 already at dispatch 1 (NSTATC=0). Dispatch 1 therefore reaches the
        # spherical refusal through DYNDEP alone (a mutant deleting `|| t.dyndep != 0` would admit it). SWAN 41.51 rejects
        # STAT and NONSTAT on one NUM line (FINDINGS E52c): two NUM lines.
        out = out.replace("NUM STOPC 0.005 0.01 0.005 99.5 STAT 10",
                          "PROP BSBT\nNUM STOPC 0.005 0.01 0.005 99.5 STAT 10\nNUM STOPC NONSTAT 4", 1)
        out = out.replace("\nCOMPUTE\n", "\nCOMPUTE STAT 20000101.000000"
                          "\nCOMPUTE NONSTAT 20000101.000000 1 MIN 20000101.000100\n", 1)
        return out
    if variant_name == "pnums30_alfa":
        needle = "NUM STOPC 0.005 0.01 0.005 99.5 STAT 10"
        if needle not in deck_text:
            raise E.EvidenceError(f"{variant_name}: missing anchor {needle!r}")
        return deck_text.replace(needle, needle + " 0.01", 1)
    if variant_name == "xnl_nstatc1":
        needle = "GEN3 DRAG WU"
        if needle not in deck_text:
            raise E.EvidenceError(f"{variant_name}: missing anchor {needle!r}")
        return deck_text.replace(needle, "GEN3 WESTH DRAG WU\nQUAD iquad=51", 1)
    if variant_name == "xnl_icond4":
        # Two stationary solves: dispatch 1 (ICOND=0 cold PRECOR) admits as v2.2.0 XNL, then dispatch 2
        # (ICOND=4 hotstart) MUST fail closed on release host/swangpu with 0 outputs written.
        needle = "GEN3 DRAG WU"
        c2 = "COMPUTE STAT 20000101.000100"
        if needle not in deck_text or c2 not in deck_text:
            raise E.EvidenceError(f"{variant_name}: missing anchor {needle!r} or {c2!r}")
        head = deck_text.split(c2, 1)[0] + c2 + "\nHOTFILE 'swg_final.hot' UNFORMATTED\nSTOP\n"
        head = head.replace(needle, "GEN3 WESTH DRAG WU\nQUAD iquad=51", 1)
        lines = [ln for ln in head.splitlines() if not ln.strip().upper().startswith(("TABLE ", "BLOCK ", "SPEC ", "TRIADS"))]
        return "\n".join(lines) + "\n"
    if variant_name == "unfixtured_ladds":
        needle = "LAYOUT 3 XP YP DEP HS TM01 RTP DIR DSPR"
        if needle not in deck_text:
            raise E.EvidenceError(f"{variant_name}: missing anchor {needle!r}")
        return deck_text.replace(needle, needle + " DISSURF", 1)
    raise E.EvidenceError(f"unknown variant {variant_name!r}")


def read_hotfile_ac2_bytes(hot_path):
    """Pure-stdlib parser for SWAN 41.51 structured unformatted hotfile -> full [MCGRD][mdc*msc] AC2 bytes & digests."""
    with open(hot_path, "rb") as f:
        buf = f.read()
    pos = 0
    nbytes = len(buf)

    def next_rec():
        nonlocal pos
        if pos + 8 > nbytes:
            raise E.EvidenceError(f"{hot_path}: truncated Fortran record header at {pos}")
        ln = struct.unpack_from("<i", buf, pos)[0]
        pos += 4
        if ln < 0 or pos + ln + 4 > nbytes:
            raise E.EvidenceError(f"{hot_path}: invalid Fortran record length {ln} at {pos}")
        payload = buf[pos:pos + ln]
        pos += ln
        ln2 = struct.unpack_from("<i", buf, pos)[0]
        pos += 4
        if ln2 != ln:
            raise E.EvidenceError(f"{hot_path}: mismatched Fortran record trailer {ln2} != {ln}")
        return payload

    _ver = next_rec()
    _proj = next_rec()
    nstatm = struct.unpack("<i", next_rec())[0]
    if nstatm == 1:
        _itmopt = struct.unpack("<i", next_rec())[0]
    optg = struct.unpack("<i", next_rec())[0]
    if optg == 5:
        raise E.EvidenceError(f"{hot_path}: unstructured hotfile not supported here")
    n, _mxc, _myc = struct.unpack("<3i", next_rec())
    first_xy = next_rec()
    real_sz = 4 if len(first_xy) == 8 else 8
    if real_sz != 4:
        raise E.EvidenceError(f"{hot_path}: expected REAL*4 hotfile, got real_sz={real_sz}")
    for _ in range(n - 1):
        next_rec()
    msc = struct.unpack("<i", next_rec())[0]
    for _ in range(msc):
        next_rec()
    mdc = struct.unpack("<i", next_rec())[0]
    for _ in range(mdc):
        next_rec()
    if nstatm == 1:
        _chtime = next_rec()
    nbins = mdc * msc
    row_bytes = nbins * 4
    rows_by_k = {}
    max_k = 1
    for _ in range(n):
        idx = struct.unpack("<i", next_rec())[0]
        if idx != 1:
            spec = next_rec()
            if len(spec) != row_bytes:
                raise E.EvidenceError(f"{hot_path}: spectrum record len {len(spec)} != {row_bytes}")
            rows_by_k[idx] = spec
            if idx > max_k:
                max_k = idx
    if pos != nbytes:
        raise E.EvidenceError(f"{hot_path}: trailing bytes {nbytes - pos}")
    zero_row = b"\x00" * row_bytes
    # SWAN MCGRD: k=1 is dummy permanent-dry slot (all +0.0f); active slots are 2..max_k.
    rows = [zero_row]
    for k in range(2, max_k + 1):
        rows.append(rows_by_k.get(k, zero_row))
    full = b"".join(rows)
    rows1 = b"".join(rows[1:])
    return {
        "mcgrd": max_k,
        "mdc": mdc,
        "msc": msc,
        "nbins": nbins,
        "ac2_crc32": f"{zlib.crc32(full) & 0xffffffff:08x}",
        "ac2_crc32_u32": zlib.crc32(full) & 0xffffffff,
        "ac2_sha256": hashlib.sha256(full).hexdigest(),
        "rows1_sha256": hashlib.sha256(rows1).hexdigest(),
    }


PRINT_ACC_FIRST_RE = re.compile(r"not possible to compute,\s*first iteration")
PRINT_ACC_PCT_RE = re.compile(r"accuracy OK in\s+([0-9]+(?:\.[0-9]+)?)\s*%\s+of wet grid points")


def parse_print_accur_blocks(print_text):
    """Parse SWAN PRINT accuracy history grouped by COMPUTE dispatch (iter 1 -> 0.00, iter >=2 -> XX.XX)."""
    blocks = []
    cur = None
    for line in print_text.splitlines():
        if PRINT_ACC_FIRST_RE.search(line):
            if cur is not None:
                blocks.append(cur)
            cur = [0.0]
        else:
            m = PRINT_ACC_PCT_RE.search(line)
            if m:
                if cur is None:
                    cur = []
                cur.append(round(float(m.group(1)), 2))
    if cur is not None:
        blocks.append(cur)
    return blocks


def make_spb_icond4_stat_deck(deck_text):
    """Add a 2nd COMPUTE before HOTFILE on stationary m3_sph_sordup_fullphys so dispatch 1 is cold (ICOND=0)
    and dispatch 2 is hotstart continuation (ICOND=4)."""
    anchor = "\nCOMPUTE\nHOTFILE"
    if anchor not in deck_text:
        raise E.EvidenceError("m3_sph_sordup_fullphys missing COMPUTE/HOTFILE anchor")
    return deck_text.replace(anchor, "\nCOMPUTE\nCOMPUTE\nHOTFILE", 1)


def read_run_jsonl(run_dir):
    path = os.path.join(run_dir, "swg_run.jsonl")
    if not os.path.isfile(path):
        return []
    with open(path, "rb") as f:
        return E.loads_jsonl_strict(f.read())


def run_serial_case(oracle_exe, run_dir, cpus, timeout=300):
    cmd = pin_prefix(cpus) + [oracle_exe]
    rc, out = run_cmd(cmd, cwd=run_dir, env=clean_env(), timeout=timeout)
    return rc, out


def check_serial_outputs(run_dir, meta):
    """Verify serial oracle exited cleanly and reproduced every pinned reference output SHA-256."""
    norm_ok = os.path.isfile(os.path.join(run_dir, "norm_end"))
    err_path = os.path.join(run_dir, "Errfile")
    severe = 0
    if os.path.isfile(err_path):
        txt = open(err_path, "r", encoding="utf-8", errors="replace").read()
        severe = len(re.findall(r"(?i)severe error|terminating error", txt))
    ref_outs = meta["reference"]["outputs"]
    mismatches = {}
    hashes = {}
    for fn, want in ref_outs.items():
        fp = os.path.join(run_dir, fn)
        if not os.path.isfile(fp):
            mismatches[fn] = "missing"
        else:
            got = E.sha256_file(fp)
            hashes[fn] = got
            if got != want:
                mismatches[fn] = {"got": got, "want": want}
    ok = norm_ok and severe == 0 and len(mismatches) == 0 and len(hashes) == len(ref_outs) and len(ref_outs) > 0
    return ok, {
        "norm_end": norm_ok,
        "severe_errors": severe,
        "reproduces_reference": len(mismatches) == 0 and len(hashes) == len(ref_outs),
        "outputs_sha256": hashes,
        "mismatches": mismatches,
    }


def run_hosted_case(root, exe, run_dir, *, backend, mode, cpus, label, extra_env=None, use_gpu_lock=False, timeout=300):
    env_ov = {"SWG_FALLBACK": "none"}
    if mode == "val":
        env_ov["SWG_ADMIT"] = "implemented"
        env_ov["SWG_BACKEND"] = backend
    if extra_env:
        env_ov.update(extra_env)
    cmd = [exe]
    if use_gpu_lock:
        full_cmd = gpu_prefix(root, label, timeout) + pin_prefix(cpus) + cmd
    else:
        full_cmd = pin_prefix(cpus) + cmd
    rc, out = run_cmd(full_cmd, cwd=run_dir, env=clean_env(env_ov), timeout=timeout + 300 if use_gpu_lock else timeout)
    return rc, out


# -------------------------------------------------------------------------------------- gate runner
class GateRunner:
    def __init__(self, args):
        self.root = os.path.realpath(args.root)
        self.build_cpu = os.path.realpath(args.build_cpu)
        self.build_cuda = os.path.realpath(args.build_cuda)
        self.oracle = os.path.realpath(args.oracle)
        self.attest = os.path.realpath(args.oracle_attest) if args.oracle_attest else None
        self.mode = args.mode
        self.out_dir = os.path.realpath(args.out)
        self.label = args.label
        self.cpus = args.cpus
        self.allow_dirty = bool(args.allow_dirty)
        self.work_dir = os.path.join(self.out_dir, "work_tmp")
        self.checks = {}
        self.nvcc_major = None
        self.nvcc_version = None

    def record(self, name, ok, ev):
        if name in self.checks:
            raise E.EvidenceError(f"duplicate check name {name!r}")
        self.checks[name] = {"ok": ok is True, "ev": ev}
        status = "PASS" if ok is True else "FAIL"
        print(f"[v23-m1pos-promo] {status:4s} {name}", flush=True)
        return ok is True

    def swangpu_bin(self, build_dir, kind):
        if kind == "release":
            return os.path.join(build_dir, "host", "swangpu")
        if kind == "val":
            return os.path.join(build_dir, "val", "host", "swangpu")
        if kind == "val_prod":
            return os.path.join(build_dir, "val_prod", "host", "swangpu")
        raise ValueError(f"unknown swangpu kind {kind!r}")

    def step_0_oracle_identity(self):
        ok, ev = judge_oracle_identity(self.root, self.oracle, self.attest)
        self.record("oracle.identity", ok, ev)
        return ev

    def step_1_cubin_audit(self):
        # 1a. audit_release.py across all 4 DSOs
        audit_json = os.path.join(self.out_dir, "audit_release.json")
        E.unlink_stale(audit_json)
        cmd = pin_prefix(self.cpus) + [
            sys.executable, "-I", "-B",
            os.path.join(self.root, "tests", "m1pos", "audit_release.py"),
            "--build-cuda", self.build_cuda,
            "--json", audit_json,
        ]
        rc, out = run_cmd(cmd, cwd=self.root, env=clean_env(), timeout=300)
        doc, err = E.try_load_strict(audit_json)
        audit_ok = False
        ev = {"rc": rc, "error": err}
        if E.rc_ok(rc) and type(doc) is dict and doc.get("ok") is True:
            tgs = doc.get("targets")
            if type(tgs) is dict and not E.check_exact_names(list(tgs.keys()), ["rel_strict", "rel_prod", "val_strict", "val_prod"]):
                t_ok = True
                summary = {}
                for k, v in tgs.items():
                    ok_i = (
                        type(v) is dict
                        and v.get("ok") is True
                        and type(v.get("ptx")) is dict and v["ptx"].get("ptx_files") == 0
                        and type(v.get("resources")) is dict and v["resources"].get("spill_kernels") == 0
                    )
                    t_ok = t_ok and ok_i
                    res = v.get("resources", {}) if type(v) is dict else {}
                    summary[k] = {
                        "ok": ok_i,
                        "ptx_files": v.get("ptx", {}).get("ptx_files") if type(v) is dict else None,
                        "spill_kernels": res.get("spill_kernels"),
                        "nodia_max_reg": res.get("m1pos_nodia_max_reg"),
                        "dia_max_reg": res.get("m1pos_dia_max_reg"),
                        "memnl4_max_reg": res.get("m1pos_memnl4_max_reg"),
                    }
                audit_ok = t_ok
                ev = {"rc": rc, "targets": summary, "audit_json_sha256": E.sha256_file(audit_json)}
        else:
            ev["tail"] = out[-500:]
        self.record("cubin.audit_release", audit_ok, ev)

        # 1b. Offline nvcc -cubin + cuobjdump -lptx + --dump-resource-usage on sm_61 & sm_120
        nvrc, nvout = run_cmd(["nvcc", "--version"], env=clean_env(), timeout=60)
        m = NVCC_REL_RE.search(nvout) if E.rc_ok(nvrc) else None
        if not m:
            self.record("cubin.offline_sm61_sm120", False, {"nvcc_rc": nvrc, "nvcc_out": nvout[-300:]})
            return
        self.nvcc_major = int(m.group(1))
        self.nvcc_version = f"{m.group(1)}.{m.group(2)}"
        archs = ("sm_61", "sm_120") if self.nvcc_major == 12 else ("sm_120",)
        results = {}
        if self.nvcc_major >= 13:
            results["sm_61"] = {
                "ok": True,
                "status": "skipped_cuda13_no_pascal",
                "nvcc_version": self.nvcc_version,
            }
        all_ok = self.nvcc_major >= 12
        tu = os.path.join(self.root, "src", "point", "m1pos_exec_cuda.cu")
        host_cxx = os.environ.get("CUDAHOSTCXX", "")
        host_flag = ["-ccbin", host_cxx] if host_cxx else []
        for arch in archs:
            num = arch.split("_", 1)[1]
            cubin = os.path.join(self.work_dir, f"m1pos_exec_cuda.{arch}.cubin")
            try:
                nv_cmd = pin_prefix(self.cpus) + [
                    "nvcc", *host_flag,
                    "-x", "cu", "-std=c++17", "-O3", "-DNDEBUG",
                    "-DSWG_CUDA=1", "-DSWG_M1POS_MUTANTS=0",
                    f"-I{os.path.join(self.root, 'src')}",
                    "--generate-code", f"arch=compute_{num},code={arch}",
                    "-cubin", "--fmad=false", "-Wno-deprecated-gpu-targets",
                    "-Werror", "all-warnings",
                    "-Xcompiler=-Wall,-Wextra,-Wshadow,-Werror,-ffp-contract=off",
                    "-Xptxas=-v,-warn-spills,-warn-lmem-usage,-Werror",
                    tu, "-o", cubin,
                ]
                crc, cout = run_cmd(nv_cmd, cwd=self.root, env=clean_env(), timeout=600)
                if E.rc_ok(crc) and os.path.isfile(cubin):
                    prc, pout, perr = run_cmd(["cuobjdump", "-lptx", cubin], env=clean_env(), timeout=120, split=True)
                    try:
                        ptx_cnt = E.parse_cuobjdump_lptx(prc, pout, perr)
                    except E.EvidenceError as ex:
                        ptx_cnt = -1
                        cout += f"\nparse_cuobjdump_lptx error: {ex}"
                    rrc, rout = run_cmd(["cuobjdump", "--dump-resource-usage", cubin], env=clean_env(), timeout=120)
                    res = parse_cuobjdump_resources(rout) if E.rc_ok(rrc) else {
                        "total_kernels": 0, "m1pos_kernels": 0, "nodia_count": 0, "dia_count": 0,
                        "memnl4_count": 0, "nodia_max_reg": 0, "dia_max_reg": 0, "memnl4_max_reg": 0,
                        "spill_kernels": 1, "spills": [],
                    }
                    jv = judge_cubin_arch(arch, self.nvcc_major, crc, cout, ptx_cnt, res)
                else:
                    jv = {"ok": False, "arch": arch, "nvcc_rc": crc, "tail": cout[-600:]}
                results[arch] = jv
                all_ok = all_ok and (jv["ok"] is True)
            finally:
                try:
                    os.unlink(cubin)
                except OSError:
                    pass
        self.record("cubin.offline_sm61_sm120", all_ok, {"nvcc_version": self.nvcc_version, "archs": results})

    def step_2_hosted_parity(self):
        cuda_exe = self.swangpu_bin(self.build_cuda, "val" if self.mode == "val" else "release")
        cpu_exe = self.swangpu_bin(self.build_cpu, "val" if self.mode == "val" else "release")
        for spec in PROMO_DECKS:
            cname = spec["name"]
            case_work = os.path.join(self.work_dir, "parity", cname)
            try:
                sdir = os.path.join(case_work, "serial")
                gdir = os.path.join(case_work, "cuda")
                cdir = os.path.join(case_work, "cpu")
                meta = stage_case(self.root, cname, sdir)
                stage_case(self.root, cname, gdir)
                stage_case(self.root, cname, cdir)

                src, sout = run_serial_case(self.oracle, sdir, self.cpus)
                sok, sev = check_serial_outputs(sdir, meta)
                self.record(f"parity.{cname}.serial_ref", E.rc_ok(src) and sok, {"rc": src, **sev, "tail": sout[-200:] if not sok else ""})

                # CUDA hosted
                grc, gout = run_hosted_case(
                    self.root, cuda_exe, gdir, backend="cuda", mode=self.mode,
                    cpus=self.cpus, label=self.label, use_gpu_lock=True,
                )
                grecs = read_run_jsonl(gdir)
                gwit = judge_admitted_run_record(
                    grecs, backend="cuda", mode=self.mode,
                    expected_dispatches=spec["dispatches"],
                    required_counters=spec["required_counters"],
                )
                gcmp = compare_run_dirs(sdir, gdir, spec["dispatches"]) if (E.rc_ok(src) and E.rc_ok(grc) and os.path.isfile(os.path.join(gdir, "norm_end"))) else {"identical": False}
                gok = E.rc_ok(grc) and gwit["ok"] is True and gcmp["identical"] is True
                self.record(f"parity.{cname}.cuda", gok, {"rc": grc, "witness": gwit, "compare": gcmp, "tail": gout[-300:] if not gok else ""})

                # CPU hosted
                crc, cout = run_hosted_case(
                    self.root, cpu_exe, cdir, backend="cpu", mode=self.mode,
                    cpus=self.cpus, label=self.label, use_gpu_lock=False,
                )
                crecs = read_run_jsonl(cdir)
                cwit = judge_admitted_run_record(
                    crecs, backend="cpu", mode=self.mode,
                    expected_dispatches=spec["dispatches"],
                    required_counters=spec["required_counters"],
                )
                ccmp = compare_run_dirs(sdir, cdir, spec["dispatches"]) if (E.rc_ok(src) and E.rc_ok(crc) and os.path.isfile(os.path.join(cdir, "norm_end"))) else {"identical": False}
                cok = E.rc_ok(crc) and cwit["ok"] is True and ccmp["identical"] is True
                self.record(f"parity.{cname}.cpu", cok, {"rc": crc, "witness": cwit, "compare": ccmp, "tail": cout[-300:] if not cok else ""})
            finally:
                shutil.rmtree(case_work, ignore_errors=True)

    def step_3_perm_invariance(self):
        # Permuted-within-level DAG hook lives in validation build; in release mode SWG_ADMIT is NOT passed.
        cpu_val = self.swangpu_bin(self.build_cpu, "val")
        for cname in PERM_DECKS:
            spec = DECK_BY_NAME[cname]
            case_work = os.path.join(self.work_dir, "perm", cname)
            try:
                sdir = os.path.join(case_work, "serial")
                meta = stage_case(self.root, cname, sdir)
                src, _ = run_serial_case(self.oracle, sdir, self.cpus)
                sok, _ = check_serial_outputs(sdir, meta)
                all_ok = E.rc_ok(src) and sok
                seed_ev = {}
                for seed in PERM_SEEDS:
                    pdir = os.path.join(case_work, f"seed_{seed}")
                    try:
                        stage_case(self.root, cname, pdir)
                        extra = {"SWG_BACKEND": "cpu", "SWG_M1A_ORDER": "shuffled", "SWG_M1A_SEED": str(seed)}
                        prc, pout = run_hosted_case(
                            self.root, cpu_val, pdir, backend="cpu", mode=self.mode,
                            cpus=self.cpus, label=self.label, extra_env=extra, use_gpu_lock=False,
                        )
                        precs = read_run_jsonl(pdir)
                        pwit = judge_admitted_run_record(
                            precs, backend="cpu", mode=self.mode,
                            expected_dispatches=spec["dispatches"],
                            required_counters=spec["required_counters"],
                            required_hook="order-shuffled",
                        )
                        pcmp = compare_run_dirs(sdir, pdir, spec["dispatches"]) if (E.rc_ok(prc) and os.path.isfile(os.path.join(pdir, "norm_end"))) else {"identical": False}
                        ok_s = E.rc_ok(prc) and pwit["ok"] is True and pcmp["identical"] is True
                        all_ok = all_ok and ok_s
                        seed_ev[str(seed)] = {"ok": ok_s, "rc": prc, "identical": pcmp["identical"], "witness_ok": pwit["ok"], "errors": pwit["errors"]}
                    finally:
                        shutil.rmtree(pdir, ignore_errors=True)
                self.record(f"perm.{cname}.3seeds", all_ok, {"seeds": seed_ev})
            finally:
                shutil.rmtree(case_work, ignore_errors=True)

    def step_4_compute_sanitizer(self):
        cuda_exe = self.swangpu_bin(self.build_cuda, "val" if self.mode == "val" else "release")
        for cname in SANITIZER_DECKS:
            spec = DECK_BY_NAME[cname]
            for tool in SANITIZER_TOOLS:
                swork = os.path.join(self.work_dir, "san", f"{cname}_{tool}")
                try:
                    stage_case(self.root, cname, swork)
                    san_log = os.path.join(swork, f"sanitizer_{tool}.log")
                    env_ov = {"SWG_FALLBACK": "none"}
                    if self.mode == "val":
                        env_ov["SWG_ADMIT"] = "implemented"
                        env_ov["SWG_BACKEND"] = "cuda"
                    cmd = gpu_prefix(self.root, self.label, 1200) + pin_prefix(self.cpus) + [
                        "compute-sanitizer",
                        "--tool", tool,
                        "--error-exitcode", "77",
                        "--log-file", san_log,
                        "--", cuda_exe,
                    ]
                    rc, out = run_cmd(cmd, cwd=swork, env=clean_env(env_ov), timeout=1500)
                    log_txt = open(san_log, "r", encoding="utf-8", errors="replace").read() if os.path.isfile(san_log) else ""
                    sres = parse_sanitizer_log(tool, rc, log_txt)
                    recs = read_run_jsonl(swork)
                    wit = judge_admitted_run_record(
                        recs, backend="cuda", mode=self.mode,
                        expected_dispatches=spec["dispatches"],
                        required_counters=spec["required_counters"],
                    )
                    norm_ok = os.path.isfile(os.path.join(swork, "norm_end"))
                    ok = sres["ok"] is True and wit["ok"] is True and norm_ok
                    self.record(
                        f"sanitizer.{cname}.{tool}",
                        ok,
                        {
                            "sanitizer": sres,
                            "norm_end": norm_ok,
                            "witness_ok": wit["ok"],
                            "dispatches": wit["dispatches"],
                            "errors": sres["errors"] + wit["errors"],
                            "tail": out[-300:] if not ok else "",
                        },
                    )
                finally:
                    shutil.rmtree(swork, ignore_errors=True)

    def step_5_mutant_kills(self):
        cuda_val = self.swangpu_bin(self.build_cuda, "val")
        for mut, cname in MUTANTS:
            spec = DECK_BY_NAME[cname]
            mwork = os.path.join(self.work_dir, "mut", f"{mut}_{cname}")
            try:
                sdir = os.path.join(mwork, "serial")
                mdir = os.path.join(mwork, "mutant")
                meta = stage_case(self.root, cname, sdir)
                stage_case(self.root, cname, mdir)
                src, _ = run_serial_case(self.oracle, sdir, self.cpus)
                sok, _ = check_serial_outputs(sdir, meta)

                extra = {"SWG_BACKEND": "cuda", "SWG_M1A_MUTANT": mut}
                mrc, mout = run_hosted_case(
                    self.root, cuda_val, mdir, backend="cuda", mode=self.mode,
                    cpus=self.cpus, label=self.label, extra_env=extra, use_gpu_lock=True,
                )
                mrecs = read_run_jsonl(mdir)
                mut_req = tuple(k for k in spec["required_counters"] if not (mut == "dspher" and k == "dspher"))
                mwit = judge_admitted_run_record(
                    mrecs, backend="cuda", mode=self.mode,
                    expected_dispatches=spec["dispatches"],
                    required_counters=mut_req,
                    required_hook=f"mutant-{mut}",
                )
                norm_ok = os.path.isfile(os.path.join(mdir, "norm_end"))
                compared = 0
                mismatches = 0
                diff_files = []
                if E.rc_ok(src) and sok and E.rc_ok(mrc) and norm_ok:
                    for fn in meta["reference"]["outputs"]:
                        sp = os.path.join(sdir, fn)
                        mp = os.path.join(mdir, fn)
                        if os.path.isfile(sp) and os.path.isfile(mp):
                            compared += 1
                            if open(sp, "rb").read() != open(mp, "rb").read():
                                mismatches += 1
                                diff_files.append(fn)
                killed = (
                    E.rc_ok(src) and sok and norm_ok and mwit["ok"] is True
                    and E.mutant_killed(mrc, compared, mismatches)
                )
                self.record(
                    f"mutant.{mut}.{cname}",
                    killed,
                    {
                        "wrapper_rc": mrc,
                        "norm_end": norm_ok,
                        "witness_ok": mwit["ok"],
                        "witness_errors": mwit["errors"],
                        "compared": compared,
                        "mismatches": mismatches,
                        "diff_files": diff_files,
                        "tail": mout[-300:] if not killed else "",
                    },
                )
            finally:
                shutil.rmtree(mwork, ignore_errors=True)

    def step_6_negative_controls(self):
        rel_cuda = self.swangpu_bin(self.build_cuda, "release")
        vprod_cuda = self.swangpu_bin(self.build_cuda, "val_prod")

        # 6a. In --mode val, release host/swangpu MUST refuse all 8 unpromoted decks even with SWG_ADMIT=implemented.
        if self.mode == "val":
            for spec in PROMO_DECKS:
                cname = spec["name"]
                nwork = os.path.join(self.work_dir, "neg_rel", cname)
                try:
                    meta = stage_case(self.root, cname, nwork)
                    cmd = gpu_prefix(self.root, self.label, 300) + pin_prefix(self.cpus) + [rel_cuda]
                    rc, out = run_cmd(
                        cmd, cwd=nwork,
                        env=clean_env({"SWG_ADMIT": "implemented", "SWG_FALLBACK": "none"}),
                        timeout=600,
                    )
                    recs = read_run_jsonl(nwork)
                    outs_present = [f for f in meta["reference"]["outputs"] if os.path.exists(os.path.join(nwork, f))]
                    prt = open(os.path.join(nwork, "PRINT"), "r", encoding="latin-1", errors="replace").read() if os.path.isfile(os.path.join(nwork, "PRINT")) else ""
                    jv = judge_refusal_run(
                        recs,
                        norm_end_exists=os.path.exists(os.path.join(nwork, "norm_end")),
                        outputs_present=outs_present,
                        print_text=prt,
                        expected_dispatches=spec["rel_refuse_dispatches"],
                        expected_substr=spec["rel_refuse_substr"],
                        expected_fp_profile="strict",
                        expected_binary="release",
                        expected_admission="gpu-validated",
                    )
                    self.record(f"neg.release_refuses.{cname}", jv["ok"], {"rc": rc, **jv})
                finally:
                    shutil.rmtree(nwork, ignore_errors=True)

        # 6b. val_prod/host/swangpu WITHOUT SWG_ADMIT must refuse (prod kValidatedCap == gpu-implemented).
        prod_all_ok = True
        prod_ev = {}
        for cname in ("m3_sph_iquad2_dia", "m3_nstat_bsbt_fullphys"):
            pwork = os.path.join(self.work_dir, "neg_prod", cname)
            try:
                meta = stage_case(self.root, cname, pwork)
                cmd = gpu_prefix(self.root, self.label, 300) + pin_prefix(self.cpus) + [vprod_cuda]
                rc, _ = run_cmd(cmd, cwd=pwork, env=clean_env({"SWG_FALLBACK": "none"}), timeout=600)
                recs = read_run_jsonl(pwork)
                outs_present = [f for f in meta["reference"]["outputs"] if os.path.exists(os.path.join(pwork, f))]
                prt = open(os.path.join(pwork, "PRINT"), "r", encoding="latin-1", errors="replace").read() if os.path.isfile(os.path.join(pwork, "PRINT")) else ""
                jv = judge_refusal_run(
                    recs,
                    norm_end_exists=os.path.exists(os.path.join(pwork, "norm_end")),
                    outputs_present=outs_present,
                    print_text=prt,
                    expected_dispatches=1,
                    expected_substr="is gpu-implemented",
                    expected_fp_profile="prod",
                    expected_binary="validation",
                    expected_admission="gpu-validated",
                )
                prod_all_ok = prod_all_ok and (jv["ok"] is True)
                prod_ev[cname] = {"rc": rc, **jv}
            finally:
                shutil.rmtree(pwork, ignore_errors=True)
        self.record("neg.prod_no_admit_refuses", prod_all_ok, prod_ev)

        # 6c. Unpromoted options fail closed on release host/swangpu in BOTH --mode val and --mode release.
        for vname, base_case, exp_disps, want_substr in UNPROMOTED_VARIANTS:
            vwork = os.path.join(self.work_dir, "neg_unp", vname)
            try:
                meta = stage_case(self.root, base_case, vwork)
                inp_path = os.path.join(vwork, "INPUT")
                edited = apply_unpromoted_edit(vname, open(inp_path, "r", encoding="utf-8").read())
                with open(inp_path, "w", encoding="utf-8") as f:
                    f.write(edited)
                if vname == "sph_dyndep1":
                    with open(os.path.join(vwork, "sph_wlev.dat"), "w", encoding="utf-8") as f:
                        f.write("0.0 0.0\n0.0 0.0\n0.5 0.5\n0.5 0.5\n1.1 1.1\n1.1 1.1\n0.7 0.7\n0.7 0.7\n0.2 0.2\n0.2 0.2\n")
                cmd = gpu_prefix(self.root, self.label, 300) + pin_prefix(self.cpus) + [rel_cuda]
                rc, _ = run_cmd(cmd, cwd=vwork, env=clean_env({"SWG_FALLBACK": "none"}), timeout=600)
                recs = read_run_jsonl(vwork)
                outs_present = [f for f in meta["reference"]["outputs"] if os.path.exists(os.path.join(vwork, f))]
                prt = open(os.path.join(vwork, "PRINT"), "r", encoding="latin-1", errors="replace").read() if os.path.isfile(os.path.join(vwork, "PRINT")) else ""
                jv = judge_refusal_run(
                    recs,
                    norm_end_exists=os.path.exists(os.path.join(vwork, "norm_end")),
                    outputs_present=outs_present,
                    print_text=prt,
                    expected_dispatches=exp_disps,
                    expected_substr=want_substr,
                    expected_fp_profile="strict",
                    expected_binary="release",
                    expected_admission="gpu-validated",
                )
                if vname == "sph_dyndep1":
                    # P2.6 #1: the refused dispatch must be the STAT-first one (NSTATC=0, DYNDEP=1, KSPHER=1)
                    sf = judge_stat_first_dyndep(recs)
                    jv = dict(jv, ok=(jv["ok"] is True and sf["ok"] is True), stat_first=sf)
                self.record(f"neg.unpromoted.{vname}", jv["ok"], {"rc": rc, "base": base_case, **jv})
            finally:
                shutil.rmtree(vwork, ignore_errors=True)

    def _run_serve_session(self, serve_exe, backend, allow_root, requests, use_gpu_lock):
        """Run one swg-serve NDJSON session (clean env, no SWG_ADMIT) and return (rc, parsed_replies, stderr_tail)."""
        req_file = os.path.join(allow_root, f"_serve_reqs_{backend}_{os.getpid()}_{len(requests)}.ndjson")
        payload = "".join(json.dumps(r) + "\n" for r in requests)
        with open(req_file, "w", encoding="utf-8") as f:
            f.write(payload)
        cmd = [serve_exe, "--backend", backend, "--allow-root", allow_root]
        if use_gpu_lock:
            # Feed NDJSON inside the locked child so gpu_run.sh / setsid sees DEVNULL on stdin and never drops payload.
            inner = ["bash", "-c", 'exec "$@" < "$0"', req_file] + pin_prefix(self.cpus) + cmd
            full_cmd = gpu_prefix(self.root, self.label, 300) + inner
        else:
            full_cmd = pin_prefix(self.cpus) + cmd
        try:
            p = subprocess.run(
                full_cmd,
                stdin=subprocess.DEVNULL if use_gpu_lock else None,
                input=None if use_gpu_lock else payload,
                env=clean_env(),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                errors="replace",
                timeout=600 if use_gpu_lock else 300,
            )
            replies = [E.loads_strict(ln) for ln in p.stdout.splitlines() if ln.strip().startswith("{")]
            return p.returncode, replies, p.stderr[-300:]
        except Exception as ex:
            return 125, [], f"{type(ex).__name__}: {ex}"
        finally:
            try:
                os.unlink(req_file)
            except OSError:
                pass

    def _run_batch_fp_plan(self, fp_exe, plan_lines, plan_path, use_gpu_lock):
        """Run one release batch_fp_tool plan (clean env, no SWG_ADMIT) and return (rc, parsed_lines)."""
        with open(plan_path, "w", encoding="utf-8") as f:
            f.write("\n".join(plan_lines) + "\n")
        cmd = [fp_exe, plan_path]
        if use_gpu_lock:
            full_cmd = gpu_prefix(self.root, self.label, 300) + pin_prefix(self.cpus) + cmd
        else:
            full_cmd = pin_prefix(self.cpus) + cmd
        try:
            p = subprocess.run(
                full_cmd,
                stdin=subprocess.DEVNULL,
                env=clean_env(),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                errors="replace",
                timeout=600 if use_gpu_lock else 300,
            )
            recs = [E.loads_strict(ln) for ln in p.stdout.splitlines() if ln.strip().startswith("{")]
            return p.returncode, recs
        except Exception as ex:
            return 125, [{"_err": f"{type(ex).__name__}: {ex}"}]

    def step_7_direct_entries(self):
        """Opus §5.1 & Critique #12 #2: release direct-entry parity & fail-closed refusals on swg-serve & batch_fp_tool."""
        if self.mode != "release":
            return
        dwork = os.path.join(self.work_dir, "direct")
        os.makedirs(dwork, exist_ok=True)
        rel_cpu = self.swangpu_bin(self.build_cpu, "release")
        serve_cuda = os.path.join(self.build_cuda, "swg-serve")
        serve_cpu = os.path.join(self.build_cpu, "swg-serve")
        fp_cuda = os.path.join(self.build_cuda, "batch_fp_tool")
        fp_cpu = os.path.join(self.build_cpu, "batch_fp_tool")
        try:
            # Stage capsules and fresh serial references for spherical decks + spb_icond4_stat + unsupported SP-B decks.
            refs = {}
            for cname in DIRECT_SPHERICAL_DECKS:
                cdir = os.path.join(dwork, "caps", cname)
                sdir = os.path.join(cdir, "serial")
                hdir = os.path.join(cdir, "host")
                stage_case(self.root, cname, sdir)
                stage_case(self.root, cname, hdir)
                src, _ = run_serial_case(self.oracle, sdir, self.cpus)
                cap_pfx = os.path.join(cdir, "cap")
                hrc, _ = run_hosted_case(
                    self.root, rel_cpu, hdir, backend="cpu", mode="release",
                    cpus=self.cpus, label=self.label,
                    extra_env={"SWG_CAPSULE": cap_pfx, "SWG_CAPSULE_MAX": "1"},
                    use_gpu_lock=False,
                )
                prt = open(os.path.join(sdir, "PRINT"), "r", encoding="latin-1", errors="replace").read()
                acc_blocks = parse_print_accur_blocks(prt)
                hot = read_hotfile_ac2_bytes(os.path.join(sdir, "swg_final.hot"))
                refs[cname] = {
                    "ok": E.rc_ok(src) and E.rc_ok(hrc) and os.path.isfile(cap_pfx + ".0001.swgc") and len(acc_blocks) == 1,
                    "cap1": cap_pfx + ".0001.swgc",
                    "hot": hot,
                    "accur": acc_blocks[0] if acc_blocks else [],
                }

            # 2-dispatch stationary cold (ICOND=0) -> hotstart (ICOND=4) deck from m3_sph_sordup_fullphys
            ic_dir = os.path.join(dwork, "caps", "spb_icond4_stat")
            ic_sdir = os.path.join(ic_dir, "serial")
            ic_hdir = os.path.join(ic_dir, "host")
            stage_case(self.root, "m3_sph_sordup_fullphys", ic_sdir)
            stage_case(self.root, "m3_sph_sordup_fullphys", ic_hdir)
            ic_deck = make_spb_icond4_stat_deck(open(os.path.join(ic_sdir, "INPUT"), "r", encoding="utf-8").read())
            for dd in (ic_sdir, ic_hdir):
                with open(os.path.join(dd, "INPUT"), "w", encoding="utf-8") as f:
                    f.write(ic_deck)
            src_ic, _ = run_serial_case(self.oracle, ic_sdir, self.cpus)
            ic_pfx = os.path.join(ic_dir, "cap")
            hrc_ic, _ = run_hosted_case(
                self.root, rel_cpu, ic_hdir, backend="cpu", mode="release",
                cpus=self.cpus, label=self.label,
                extra_env={"SWG_CAPSULE": ic_pfx, "SWG_CAPSULE_MAX": "2"},
                use_gpu_lock=False,
            )
            ic_prt = open(os.path.join(ic_sdir, "PRINT"), "r", encoding="latin-1", errors="replace").read()
            ic_blocks = parse_print_accur_blocks(ic_prt)
            ic_hot = read_hotfile_ac2_bytes(os.path.join(ic_sdir, "swg_final.hot"))
            refs["spb_icond4_stat"] = {
                "ok": (
                    E.rc_ok(src_ic) and E.rc_ok(hrc_ic)
                    and os.path.isfile(ic_pfx + ".0001.swgc")
                    and os.path.isfile(ic_pfx + ".0002.swgc")
                    and len(ic_blocks) == 2
                ),
                "cap1": ic_pfx + ".0001.swgc",
                "cap2": ic_pfx + ".0002.swgc",
                "hot2": ic_hot,
                "accur1": ic_blocks[0] if len(ic_blocks) >= 1 else [],
                "accur2": ic_blocks[1] if len(ic_blocks) >= 2 else [],
            }

            # Structurally unsupported SP-B nonstationary capsules (dispatch 1 / dispatch 2)
            spb_caps = {}
            for cname, cap_idx in (("m3_nstat_bsbt_fullphys", 1), ("m3_nstat_dyndep_hotstart", 2), ("m3_nstat_sl_fullphys", 1)):
                cdir = os.path.join(dwork, "caps", cname)
                stage_case(self.root, cname, cdir)
                pfx = os.path.join(cdir, "cap")
                hrc_s, _ = run_hosted_case(
                    self.root, rel_cpu, cdir, backend="cpu", mode="release",
                    cpus=self.cpus, label=self.label,
                    extra_env={"SWG_CAPSULE": pfx, "SWG_CAPSULE_MAX": str(cap_idx)},
                    use_gpu_lock=False,
                )
                cpath = f"{pfx}.{cap_idx:04d}.swgc"
                spb_caps[cname] = {"ok": E.rc_ok(hrc_s) and os.path.isfile(cpath), "cap": cpath}

            # 7a. swg-serve positive parity (CUDA + CPU) on spherical decks + stationary ICOND=4
            for be, sexe, use_gpu in (("cuda", serve_cuda, True), ("cpu", serve_cpu, False)):
                reqs = [{"id": 1, "op": "hello"}]
                rid = 2
                cases_seq = [(c, refs[c]["cap1"], refs[c]["hot"], refs[c]["accur"]) for c in DIRECT_SPHERICAL_DECKS]
                cases_seq.append(("spb_icond4_stat", refs["spb_icond4_stat"]["cap2"], refs["spb_icond4_stat"]["hot2"], refs["spb_icond4_stat"]["accur2"]))
                for nm, cpath, _, _ in cases_seq:
                    reqs.append({"id": rid, "op": "load_m1pos", "name": nm, "capsule": cpath})
                    rid += 1
                    reqs.append({"id": rid, "op": "solve_m1pos", "name": nm})
                    rid += 1
                reqs.append({"id": rid, "op": "shutdown"})
                rc, reps, serr = self._run_serve_session(sexe, be, dwork, reqs, use_gpu)
                by_id = {r.get("id"): r for r in reps if type(r) is dict}
                all_ok = E.rc_ok(rc) and by_id.get(1, {}).get("ok") is True and by_id.get(1, {}).get("backend") == be
                ev_cases = {}
                rid = 2
                for nm, _, hot, acc in cases_seq:
                    rload = by_id.get(rid, {})
                    rsol = by_id.get(rid + 1, {})
                    rid += 2
                    last_acc = acc[-1] if acc else -1.0
                    c_ok = (
                        refs[nm]["ok"]
                        and rload.get("ok") is True
                        and rload.get("admission") == "gpu-validated"
                        and rsol.get("ok") is True
                        and rsol.get("admission") == "gpu-validated"
                        and E.is_exact_int(rsol.get("iterations")) and rsol["iterations"] == len(acc)
                        and type(rsol.get("accur")) in (int, float) and abs(round(float(rsol["accur"]), 2) - last_acc) <= 0.011
                        and rsol.get("ac2_crc32") == hot["ac2_crc32"]
                    )
                    all_ok = all_ok and c_ok
                    ev_cases[nm] = {
                        "ok": c_ok,
                        "admission": rsol.get("admission"),
                        "iterations": rsol.get("iterations"),
                        "want_iterations": len(acc),
                        "accur": rsol.get("accur"),
                        "want_accur": last_acc,
                        "ac2_crc32": rsol.get("ac2_crc32"),
                        "want_crc32": hot["ac2_crc32"],
                        "load_err": rload.get("error"),
                        "solve_err": rsol.get("error"),
                    }
                self.record(f"direct.swg_serve.spherical_and_icond4.{be}", all_ok, {"rc": rc, "cases": ev_cases, "stderr": serr if not all_ok else ""})

            # 7b. swg-serve fail-closed refusals (NSTATC=1/DYNDEP=1/PROPSC=3 on load_m1pos; NSTATC=1 & ICOND=4 on load_stage21; ICOND=4 on load_p4)
            rreqs = [
                {"id": 1, "op": "hello"},
                {"id": 2, "op": "load_m1pos", "name": "ref_bsbt", "capsule": spb_caps["m3_nstat_bsbt_fullphys"]["cap"]},
                {"id": 3, "op": "load_m1pos", "name": "ref_dyndep", "capsule": spb_caps["m3_nstat_dyndep_hotstart"]["cap"]},
                {"id": 4, "op": "load_m1pos", "name": "ref_sl", "capsule": spb_caps["m3_nstat_sl_fullphys"]["cap"]},
                {"id": 5, "op": "load_stage21", "name": "ref_s21_nstat", "capsule": spb_caps["m3_nstat_bsbt_fullphys"]["cap"]},
                {"id": 6, "op": "load_stage21", "name": "ref_s21_icond4", "capsule": refs["spb_icond4_stat"]["cap2"]},
                {
                    "id": 7, "op": "load_p4", "name": "ref_p4_icond4",
                    "parents": [refs["spb_icond4_stat"]["cap2"]],
                    "nests": [refs["spb_icond4_stat"]["cap2"]],
                    "ngrid": {"xpn": 0.1, "ypn": 35.1, "alpn": 0, "xlenn": 0.2, "ylenn": 0.1, "mxn": 2, "myn": 2},
                },
                {"id": 8, "op": "shutdown"},
            ]
            rrc, rreps, rserr = self._run_serve_session(serve_cuda, "cuda", dwork, rreqs, True)
            rby = {r.get("id"): r for r in rreps if type(r) is dict}
            ref_checks = {
                "load_m1pos_nstat_bsbt": (2, "stationary capsule"),
                "load_m1pos_dyndep": (3, "stationary capsule"),
                "load_m1pos_sl": (4, "stationary capsule"),
                "load_stage21_nstat": (5, "NSTATC == 0"),
                "load_stage21_icond4": (6, "ICOND == 0"),
                "load_p4_icond4": (7, "ICOND != 4"),
            }
            ref_ok = E.rc_ok(rrc) and rby.get(1, {}).get("ok") is True and all(v["ok"] for v in spb_caps.values()) and refs["spb_icond4_stat"]["ok"]
            ref_ev = {}
            for kname, (rid_k, want_s) in ref_checks.items():
                rep = rby.get(rid_k, {})
                e_msg = rep.get("error") if type(rep.get("error")) is str else ""
                ok_k = (rep.get("ok") is False) and (want_s in e_msg)
                ref_ok = ref_ok and ok_k
                ref_ev[kname] = {"ok": ok_k, "reply_ok": rep.get("ok"), "error": e_msg}
            self.record("direct.swg_serve.refusals", ref_ok, {"rc": rrc, "refusals": ref_ev, "stderr": rserr if not ref_ok else ""})

            # 7c. batch_fp_tool (FullPhysEngine) release parity (CUDA + CPU) on spherical (2 slots) + spb_icond4_stat cold->warm
            for be, fexe, use_gpu in (("cuda", fp_cuda, True), ("cpu", fp_cpu, False)):
                fp_all_ok = True
                fp_ev = {}
                for cname in DIRECT_SPHERICAL_DECKS:
                    ref = refs[cname]
                    plan_p = os.path.join(dwork, f"plan_{cname}_{be}.txt")
                    dump0 = os.path.join(dwork, f"dump_{cname}_{be}_0.bin")
                    dump1 = os.path.join(dwork, f"dump_{cname}_{be}_1.bin")
                    plan = [
                        f"create {ref['cap1']} {be} levels 2 1 0 0",
                        "init 0 cold -1",
                        "init 1 cold -1",
                        "solve 0,1",
                        f"dump 0 {dump0}",
                        f"dump 1 {dump1}",
                    ]
                    frc, frecs = self._run_batch_fp_plan(fexe, plan, plan_p, use_gpu)
                    cr = frecs[0] if len(frecs) >= 1 else {}
                    sr = frecs[3] if len(frecs) >= 4 else {}
                    d0 = frecs[4] if len(frecs) >= 5 else {}
                    d1 = frecs[5] if len(frecs) >= 6 else {}
                    recs_s = sr.get("receipts") if type(sr.get("receipts")) is list else []
                    # SWAN PRINT prints 0.00% on iteration 1 (no prior iterate); FullPhysEngine logs raw iter-1 accur,
                    # and iterations 2..N match serial SWAN PRINT identically alongside bit-exact final AC2 SHA-256.
                    slot_ok = len(recs_s) == 2 and all(
                        r.get("status") in (0, 1) and r.get("icond") == 0
                        and E.is_exact_int(r.get("iterations")) and r["iterations"] == len(ref["accur"])
                        and type(r.get("accur")) is list and len(r["accur"]) == len(ref["accur"])
                        and r["accur"][1:] == ref["accur"][1:]
                        for r in recs_s
                    )
                    c_ok = (
                        ref["ok"] and E.rc_ok(frc)
                        and cr.get("ok") is True and cr.get("admission") == "gpu-validated" and cr.get("mutants_compiled") is False
                        and sr.get("ok") is True and slot_ok
                        and d0.get("ok") is True and d0.get("sha256") == ref["hot"]["ac2_sha256"] and d0.get("crc") == ref["hot"]["ac2_crc32_u32"]
                        and d1.get("ok") is True and d1.get("sha256") == ref["hot"]["ac2_sha256"] and d1.get("crc") == ref["hot"]["ac2_crc32_u32"]
                    )
                    fp_all_ok = fp_all_ok and c_ok
                    fp_ev[cname] = {
                        "ok": c_ok, "rc": frc, "admission": cr.get("admission"),
                        "mutants_compiled": cr.get("mutants_compiled"),
                        "slot0_accur": recs_s[0].get("accur") if len(recs_s) >= 1 else None,
                        "want_accur": ref["accur"],
                        "dump0_sha256": d0.get("sha256"), "dump1_sha256": d1.get("sha256"),
                        "want_sha256": ref["hot"]["ac2_sha256"],
                    }

                # Cold (ICOND=0) -> Warm (ICOND=4) continuation on spb_icond4_stat
                ic_ref = refs["spb_icond4_stat"]
                plan_ic = os.path.join(dwork, f"plan_icond4_{be}.txt")
                dump_ic = os.path.join(dwork, f"dump_icond4_{be}.bin")
                plan = [
                    f"create {ic_ref['cap1']} {be} levels 2 1 0 0",
                    "init 0 cold -1",
                    "solve 0",
                    "init 0 warm -1",
                    "solve 0",
                    f"dump 0 {dump_ic}",
                ]
                frc, frecs = self._run_batch_fp_plan(fexe, plan, plan_ic, use_gpu)
                cr = frecs[0] if len(frecs) >= 1 else {}
                s1 = frecs[2] if len(frecs) >= 3 else {}
                s2 = frecs[4] if len(frecs) >= 5 else {}
                d2 = frecs[5] if len(frecs) >= 6 else {}
                r1 = s1.get("receipts", [{}])[0] if type(s1.get("receipts")) is list and s1.get("receipts") else {}
                r2 = s2.get("receipts", [{}])[0] if type(s2.get("receipts")) is list and s2.get("receipts") else {}
                ic_ok = (
                    ic_ref["ok"] and E.rc_ok(frc)
                    and cr.get("ok") is True and cr.get("admission") == "gpu-validated" and cr.get("mutants_compiled") is False
                    and s1.get("ok") is True and r1.get("status") in (0, 1) and r1.get("icond") == 0
                    and type(r1.get("accur")) is list and len(r1["accur"]) == len(ic_ref["accur1"]) and r1["accur"][1:] == ic_ref["accur1"][1:]
                    and s2.get("ok") is True and r2.get("status") in (0, 1) and r2.get("icond") == 4
                    and type(r2.get("accur")) is list and len(r2["accur"]) == len(ic_ref["accur2"]) and r2["accur"][1:] == ic_ref["accur2"][1:]
                    and d2.get("ok") is True and d2.get("sha256") == ic_ref["hot2"]["ac2_sha256"] and d2.get("crc") == ic_ref["hot2"]["ac2_crc32_u32"]
                )
                fp_all_ok = fp_all_ok and ic_ok
                fp_ev["spb_icond4_cold_then_warm"] = {
                    "ok": ic_ok, "rc": frc, "admission": cr.get("admission"), "err": cr.get("err"),
                    "cold_accur": r1.get("accur"), "want_cold_accur": ic_ref["accur1"],
                    "warm_icond": r2.get("icond"), "warm_accur": r2.get("accur"), "want_warm_accur": ic_ref["accur2"],
                    "warm_sha256": d2.get("sha256"), "want_sha256": ic_ref["hot2"]["ac2_sha256"],
                }
                self.record(f"direct.batch_fullphys.spherical_and_warm.{be}", fp_all_ok, fp_ev)

            # 7d. batch_fp_tool fail-closed refusals (ICOND=4 base, NSTATC=1, DYNDEP=1, PROPSC=3)
            fp_ref_cases = [
                ("icond4_base", refs["spb_icond4_stat"]["cap2"], "ICOND /= 0"),
                ("nstat_bsbt", spb_caps["m3_nstat_bsbt_fullphys"]["cap"], "stationary base decks only"),
                ("nstat_dyndep", spb_caps["m3_nstat_dyndep_hotstart"]["cap"], "stationary base decks only"),
                ("nstat_sl", spb_caps["m3_nstat_sl_fullphys"]["cap"], "stationary base decks only"),
            ]
            fp_ref_ok = refs["spb_icond4_stat"]["ok"] and all(v["ok"] for v in spb_caps.values())
            fp_ref_ev = {}
            for nm, cpath, want_s in fp_ref_cases:
                plan_p = os.path.join(dwork, f"plan_ref_{nm}.txt")
                frc, frecs = self._run_batch_fp_plan(fp_cuda, [f"create {cpath} cuda levels 1 1 0 0"], plan_p, True)
                cr = frecs[0] if frecs else {}
                emsg = cr.get("err") if type(cr.get("err")) is str else ""
                ok_k = (frc == 3) and (cr.get("ok") is False) and (want_s in emsg)
                fp_ref_ok = fp_ref_ok and ok_k
                fp_ref_ev[nm] = {"ok": ok_k, "rc": frc, "err": emsg}
            self.record("direct.batch_fullphys.refusals", fp_ref_ok, fp_ref_ev)
        finally:
            shutil.rmtree(dwork, ignore_errors=True)

    def run(self):
        os.makedirs(self.out_dir, exist_ok=True)
        gate_path = os.path.join(self.out_dir, "gate.json")
        E.unlink_stale(gate_path)
        shutil.rmtree(self.work_dir, ignore_errors=True)
        os.makedirs(self.work_dir, exist_ok=True)
        try:
            _, git_head = run_cmd(["git", "-C", self.root, "rev-parse", "HEAD"], env=clean_env(), timeout=30)
            _, git_por = run_cmd(["git", "-C", self.root, "status", "--porcelain"], env=clean_env(), timeout=30)
            _, gpu_txt = run_cmd(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"], env=clean_env(), timeout=30)
            oracle_ev = self.step_0_oracle_identity()
            self.step_1_cubin_audit()
            self.step_2_hosted_parity()
            self.step_3_perm_invariance()
            self.step_4_compute_sanitizer()
            self.step_5_mutant_kills()
            self.step_6_negative_controls()
            self.step_7_direct_entries()
        finally:
            shutil.rmtree(self.work_dir, ignore_errors=True)

        want_names = expected_check_names(self.mode)
        census_errs = E.check_exact_names(list(self.checks.keys()), want_names)
        passed = sum(1 for v in self.checks.values() if v["ok"] is True)
        failed = len(self.checks) - passed
        overall_ok = (len(census_errs) == 0) and (failed == 0) and (passed == len(want_names))

        doc = {
            "schema": SCHEMA,
            "mode": self.mode,
            "utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "git_head": git_head.strip(),
            "git_dirty": bool(git_por.strip()),
            "pass": overall_ok,
            "oracle": oracle_ev,
            "toolchain": {
                "nvcc_version": self.nvcc_version,
                "gpu": gpu_txt.strip(),
                "cpus": self.cpus,
                "build_cpu": self.build_cpu,
                "build_cuda": self.build_cuda,
            },
            "checks": self.checks,
            "summary": {
                "total": len(self.checks),
                "passed": passed,
                "failed": failed,
                "census_errors": census_errs,
            },
        }
        # Re-check exact schema before writing (summary holds only total/passed/failed when clean).
        if not census_errs:
            doc["summary"] = {"total": len(self.checks), "passed": passed, "failed": failed}
        E.atomic_dump_json(doc, gate_path, indent=1)
        reloaded = E.load_strict(gate_path)
        verrs = (
            verify_gate_doc(
                reloaded,
                expected_mode=self.mode,
                expected_sha=git_head.strip(),
                allow_dirty=self.allow_dirty,
            )
            if overall_ok
            else ["gate failed"]
        )
        if overall_ok and not verrs:
            print(f"[v23-m1pos-promo] GATE PASS ({self.mode}): {passed}/{len(want_names)} checks -> {gate_path}", flush=True)
            return 0
        print(f"[v23-m1pos-promo] GATE FAIL ({self.mode}): passed={passed} failed={failed} census={census_errs} verify={verrs}", file=sys.stderr, flush=True)
        return 1


# -------------------------------------------------------------------------------------- --selftest (CPU-only negative probes)
def run_selftest():
    """Fail-closed unit probes of every judge, parser, mutant rule, sanitizer rule and gate verifier."""
    def must(cond, msg):
        if not cond:
            raise AssertionError(f"selftest failed: {msg}")

    # 1. PRINT compare rule
    good_ref = b"L1\nL2\n Execution started at 20261216.120000\nL4\n"
    good_tst = b"L1\nL2\n Execution started at 20261216.120005\n SWG: solve backend=cuda reason=ok\nL4\n"
    with tempfile.TemporaryDirectory(prefix="swg_v23_st_") as td:
        rd, hd = os.path.join(td, "r"), os.path.join(td, "h")
        os.makedirs(rd)
        os.makedirs(hd)
        for d, prt in ((rd, good_ref), (hd, good_tst)):
            open(os.path.join(d, "PRINT"), "wb").write(prt)
            open(os.path.join(d, "swg_final.hot"), "wb").write(b"\x01\x02\x03\x04")
            open(os.path.join(d, "norm_end"), "wb").write(b"ok\n")
        must(compare_run_dirs(rd, hd, 1)["identical"] is True, "identical PRINT + binary must pass")
        open(os.path.join(hd, "PRINT"), "wb").write(good_tst + b" SWG: extra\n")
        must(compare_run_dirs(rd, hd, 1)["identical"] is False, "extra SWG note must fail")
        open(os.path.join(hd, "PRINT"), "wb").write(good_tst)
        open(os.path.join(hd, "swg_final.hot"), "wb").write(b"\x01\x02\x03\x05")
        must(compare_run_dirs(rd, hd, 1)["identical"] is False, "1-bit hotfile diff must fail")

    # 2. Admitted run record judge (bool-as-int, wrong slice, emax_clamp > 0, missing branch counter, release hook leak)
    good_recs = [
        {"type": "run", "fp_profile": "strict"},
        {
            "type": "dispatch", "gpu_admitted": True, "backend": "cuda", "advance_status": 0,
            "admission": "gpu-implemented", "binary": "validation", "fp_profile": "strict", "error": None,
            "solve": {
                "slice": "m1pos", "backend": "cuda", "fp_profile": "strict", "iterations": 5, "test_hooks": [],
                "counters": {"dspher": 10, "emax_clamp": 0, "non_finite": 0, "nl_uncovered": 0, "sbot_dev_uncovered": 0},
            },
        },
    ]
    must(judge_admitted_run_record(good_recs, backend="cuda", mode="val", expected_dispatches=1, required_counters=("dspher",))["ok"] is True, "good recs must pass")
    bad_bool = [good_recs[0], dict(good_recs[1], advance_status=False)]
    must(judge_admitted_run_record(bad_bool, backend="cuda", mode="val", expected_dispatches=1, required_counters=("dspher",))["ok"] is False, "bool False as advance_status must fail")
    bad_clamp = [good_recs[0], dict(good_recs[1], solve=dict(good_recs[1]["solve"], counters=dict(good_recs[1]["solve"]["counters"], emax_clamp=1)))]
    must(judge_admitted_run_record(bad_clamp, backend="cuda", mode="val", expected_dispatches=1, required_counters=("dspher",))["ok"] is False, "emax_clamp > 0 must fail")
    bad_zero = [good_recs[0], dict(good_recs[1], solve=dict(good_recs[1]["solve"], counters=dict(good_recs[1]["solve"]["counters"], dspher=0)))]
    must(judge_admitted_run_record(bad_zero, backend="cuda", mode="val", expected_dispatches=1, required_counters=("dspher",))["ok"] is False, "vacuous 0 branch counter must fail")
    bad_slice = [good_recs[0], dict(good_recs[1], solve=dict(good_recs[1]["solve"], slice="s2"))]
    must(judge_admitted_run_record(bad_slice, backend="cuda", mode="val", expected_dispatches=1, required_counters=("dspher",))["ok"] is False, "wrong slice s2 must fail")

    # 3. Mutant kill rule (crash/timeout never kills!)
    must(E.mutant_killed(0, 4, 2) is True, "clean rc=0 with mismatches must kill")
    must(E.mutant_killed(139, 4, 4) is False, "segfault rc=139 must not kill")
    must(E.mutant_killed(124, 4, 4) is False, "timeout rc=124 must not kill")
    must(E.mutant_killed(0, 4, 0) is False, "0 mismatches must not kill")
    must(E.mutant_killed(False, 4, 2) is False, "bool False rc must not kill")

    # 4. Sanitizer log parser (memcheck/synccheck ERROR SUMMARY + racecheck RACECHECK SUMMARY)
    must(parse_sanitizer_log("memcheck", 0, "========= COMPUTE-SANITIZER\n========= ERROR SUMMARY: 0 errors\n")["ok"] is True, "clean memcheck 0 errors must pass")
    must(parse_sanitizer_log("memcheck", 0, "========= COMPUTE-SANITIZER\n")["ok"] is False, "missing ERROR SUMMARY must fail")
    must(parse_sanitizer_log("memcheck", 0, "========= ERROR SUMMARY: 1 error\n")["ok"] is False, "1 error must fail")
    must(parse_sanitizer_log("synccheck", 77, "========= ERROR SUMMARY: 0 errors\n")["ok"] is False, "nonzero rc must fail")
    must(parse_sanitizer_log("racecheck", 0, "========= RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)\n")["ok"] is True, "clean racecheck 0/0/0 must pass")
    must(parse_sanitizer_log("racecheck", 0, "========= RACECHECK SUMMARY: 1 hazard displayed (1 error, 0 warnings)\n")["ok"] is False, "racecheck 1 error must fail")
    must(parse_sanitizer_log("racecheck", 0, "========= RACECHECK SUMMARY: 1 hazard displayed (0 errors, 1 warning)\n")["ok"] is False, "racecheck 1 warning must fail")
    must(parse_sanitizer_log("racecheck", 0, "========= ERROR SUMMARY: 0 errors\n")["ok"] is False, "racecheck missing RACECHECK SUMMARY must fail")

    # 5. Cubin resource judge (PTX > 0, spill > 0, reg regression)
    good_res = {
        "total_kernels": 24, "m1pos_kernels": 24, "nodia_count": 4, "dia_count": 4, "memnl4_count": 4,
        "nodia_max_reg": 95, "dia_max_reg": 96, "memnl4_max_reg": 95, "spill_kernels": 0, "spills": [],
    }
    must(judge_cubin_arch("sm_61", 12, 0, "0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads", 0, good_res)["ok"] is True, "good sm_61 cubin must pass")
    must(judge_cubin_arch("sm_61", 12, 0, "", 1, good_res)["ok"] is False, "ptx > 0 must fail")
    must(judge_cubin_arch("sm_61", 12, 0, "", 0, dict(good_res, nodia_max_reg=96))["ok"] is False, "sm_61 nodia reg regression must fail")
    must(judge_cubin_arch("sm_61", 12, 0, "8 bytes stack frame, 4 bytes spill stores, 4 bytes spill loads", 0, good_res)["ok"] is False, "ptxas spill must fail")
    must(judge_cubin_arch("sm_120", 13, 0, "", 0, dict(good_res, nodia_max_reg=127, dia_max_reg=128, memnl4_max_reg=127))["ok"] is True, "CUDA 13 sm_120 127/128/127 must pass")
    must(judge_cubin_arch("sm_120", 12, 0, "", 0, dict(good_res, nodia_max_reg=124))["ok"] is False, "CUDA 12 sm_120 nodia 124 > 123 must fail")

    # 6. Refusal judge
    ref_recs = [{
        "type": "dispatch", "gpu_admitted": False, "advance_status": -4, "fp_profile": "strict",
        "binary": "release", "admission": "gpu-validated",
        "reason": "m1pos: spherical grid (KSPHER>0) with IQUAD=2 DIA has no oracle fixture",
    }]
    must(judge_refusal_run(ref_recs, norm_end_exists=False, outputs_present=[], print_text="SWAN_GPU dispatch failed", expected_dispatches=1, expected_substr="IQUAD=2")["ok"] is True, "clean refusal must pass")
    must(judge_refusal_run(ref_recs, norm_end_exists=True, outputs_present=[], print_text="SWAN_GPU dispatch failed", expected_dispatches=1, expected_substr="IQUAD=2")["ok"] is False, "norm_end present must fail")
    must(judge_refusal_run(ref_recs, norm_end_exists=False, outputs_present=["swg_final.hot"], print_text="SWAN_GPU dispatch failed", expected_dispatches=1, expected_substr="IQUAD=2")["ok"] is False, "leaked output must fail")

    # 7. Strict gate.json verifier
    val_names = expected_check_names("val")
    good_gate = {
        "schema": SCHEMA, "mode": "val", "utc": "2026-12-16T00:00:00Z",
        "git_head": "a" * 40, "git_dirty": False, "pass": True,
        "oracle": {"oracle_sha256": "b" * 64}, "toolchain": {},
        "checks": {n: {"ok": True, "ev": {}} for n in val_names},
        "summary": {"total": len(val_names), "passed": len(val_names), "failed": 0},
    }
    must(verify_gate_doc(good_gate, expected_mode="val", expected_sha="a" * 40) == [], "valid gate doc must pass")
    must(len(verify_gate_doc(good_gate, expected_mode="val", expected_sha="c" * 40)) > 0, "mismatched sha must fail")
    must(len(verify_gate_doc(dict(good_gate, git_dirty=True), expected_mode="val")) > 0, "git_dirty True must fail by default")
    must(verify_gate_doc(dict(good_gate, git_dirty=True), expected_mode="val", allow_dirty=True) == [], "allow_dirty must accept dirty tree")
    bad_gate = dict(good_gate, checks={k: v for k, v in good_gate["checks"].items() if k != val_names[0]})
    must(len(verify_gate_doc(bad_gate, expected_mode="val")) > 0, "missing check in census must fail")
    bad_bool_gate = dict(good_gate, summary={"total": len(val_names), "passed": len(val_names), "failed": False})
    must(len(verify_gate_doc(bad_bool_gate, expected_mode="val")) > 0, "bool False in summary.failed must fail")

    # 8. PRINT accuracy parser & unpromoted edits & hotfile AC2 reader
    acc_txt = (
        " iteration    1; sweep 4\n"
        " not possible to compute, first iteration\n"
        " iteration    2; sweep 4\n"
        " accuracy OK in  61.25 % of wet grid points ( 99.50 % required)\n"
        " iteration    1; sweep 4\n"
        " not possible to compute, first iteration\n"
        " iteration    2; sweep 4\n"
        " accuracy OK in  99.75 % of wet grid points ( 99.50 % required)\n"
    )
    must(parse_print_accur_blocks(acc_txt) == [[0.0, 61.25], [0.0, 99.75]], "PRINT accuracy parser mismatch")
    with tempfile.TemporaryDirectory(prefix="swg_v23_hot_") as td:
        hp = os.path.join(td, "t.hot")
        rec = lambda b: struct.pack("<i", len(b)) + b + struct.pack("<i", len(b))
        i4 = lambda v: rec(struct.pack("<i", v))
        sp = struct.pack("<4f", 1.0, 2.0, 3.0, 4.0)
        blob = b"".join([
            rec(b"SWAN   1" + b" " * 32), rec(b"test".ljust(16)), i4(0), i4(1),
            rec(struct.pack("<3i", 2, 2, 1)), rec(struct.pack("<2f", 0.0, 0.0)), rec(struct.pack("<2f", 1.0, 0.0)),
            i4(2), rec(struct.pack("<f", 0.1)), rec(struct.pack("<f", 0.2)),
            i4(2), rec(struct.pack("<f", 0.0)), rec(struct.pack("<f", 180.0)),
            i4(1), i4(2), rec(sp),
        ])
        open(hp, "wb").write(blob)
        hr = read_hotfile_ac2_bytes(hp)
        want_full = (b"\x00" * 16) + sp
        must(hr["mcgrd"] == 2 and hr["nbins"] == 4 and hr["ac2_sha256"] == hashlib.sha256(want_full).hexdigest(), "hotfile AC2 reader mismatch")

    # 9. Opus v23 Pass-2 P2.6 #1: sph_dyndep1 is a STAT-first deck refused at dispatch 1 with NSTATC=0, DYNDEP=1
    with open(os.path.join(_CHECKOUT, "tests", "cases", "m3_sph_sordup_fullphys", "INPUT.swn"), encoding="utf-8") as f:
        sph_deck = f.read()
    ed = apply_unpromoted_edit("sph_dyndep1", sph_deck)
    i_stat, i_nst = ed.find("\nCOMPUTE STAT 20000101.000000\n"), ed.find("\nCOMPUTE NONSTAT 20000101.000000 1 MIN")
    must(0 < i_stat < i_nst and ed.count("\nCOMPUTE") == 2, "sph_dyndep1 must be COMPUTE STAT then COMPUTE NONSTAT")
    must("INPGRID WLEV 0. 35. 0. 1 1 0.48 0.32 NONSTAT" in ed and "INITIAL ZERO" not in ed, "sph_dyndep1 WLEV NONSTAT / no INITIAL")
    must(ed.count("NUM STOPC") == 2 and "STAT 10" in ed and "NUM STOPC NONSTAT 4" in ed, "sph_dyndep1 two NUM lines (E52c)")
    sf_ok = [{"type": "run"}, {"type": "dispatch", "n": 1, "options": {"NSTATC": 0, "DYNDEP": True, "KSPHER": 1}}]
    must(judge_stat_first_dyndep(sf_ok)["ok"] is True, "STAT-first judge must accept NSTATC=0 DYNDEP=true KSPHER=1")
    for bad in ({"NSTATC": 1, "DYNDEP": True, "KSPHER": 1}, {"NSTATC": 0, "DYNDEP": False, "KSPHER": 1},
                {"NSTATC": 0, "DYNDEP": True, "KSPHER": 0}, {"NSTATC": False, "DYNDEP": True, "KSPHER": 1},
                {"NSTATC": 0, "DYNDEP": 1, "KSPHER": 1}, {"NSTATC": 0, "DYNDEP": True, "KSPHER": True},
                {"NSTATC": 0, "DYNDEP": True}):
        must(judge_stat_first_dyndep([{"type": "dispatch", "n": 1, "options": bad}])["ok"] is False,
             f"STAT-first judge must reject {bad}")
    must(judge_stat_first_dyndep(sf_ok + [dict(sf_ok[1], n=2)])["ok"] is False, "STAT-first judge: 2 dispatches")
    must(judge_stat_first_dyndep([dict(sf_ok[1], n=2)])["ok"] is False, "STAT-first judge: first dispatch n != 1")
    must(judge_stat_first_dyndep([{"type": "run"}])["ok"] is False, "STAT-first judge: no dispatch")

    print(f"[v23-m1pos-promo] SELFTEST PASS (val_checks={len(val_names)}, release_checks={len(expected_check_names('release'))})", flush=True)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description="Portable v2.3.0 M1-POS promotion gate (SPHERICAL x DIA/SORDUP + SP-B)")
    ap.add_argument("--root", default=_CHECKOUT)
    ap.add_argument("--build-cpu")
    ap.add_argument("--build-cuda")
    ap.add_argument("--oracle")
    ap.add_argument("--oracle-attest", default=None)
    ap.add_argument("--mode", choices=("val", "release"))
    ap.add_argument("--out")
    ap.add_argument("--label", default="v23-m1pos-nstat-sph")
    ap.add_argument("--cpus", default=os.environ.get("SWG_CPUS", ""))
    ap.add_argument("--verify-gate", default=None)
    ap.add_argument("--sha", default=None)
    ap.add_argument("--allow-dirty", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args(argv)

    if args.selftest:
        return run_selftest()
    if args.verify_gate:
        doc = E.load_strict(args.verify_gate)
        errs = verify_gate_doc(doc, expected_mode=args.mode, expected_sha=args.sha, allow_dirty=args.allow_dirty)
        if errs:
            print(f"[v23-m1pos-promo] VERIFY FAIL {args.verify_gate}: {errs[:10]}", file=sys.stderr)
            return 1
        print(f"[v23-m1pos-promo] VERIFY OK {args.verify_gate} (mode={doc['mode']}, passed={doc['summary']['passed']}/{doc['summary']['total']})")
        return 0

    for req in ("build_cpu", "build_cuda", "oracle", "mode", "out"):
        if not getattr(args, req):
            ap.error(f"--{req.replace('_', '-')} is required")
    if not args.cpus:
        ap.error("--cpus is required when SWG_CPUS is unset (source scripts/host.sh or pass --cpus)")
    return GateRunner(args).run()


if __name__ == "__main__":
    sys.exit(main())
