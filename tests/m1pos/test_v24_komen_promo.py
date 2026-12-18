#!/usr/bin/env python3
"""Portable promotion gate for v2.4.0 M1-POS GEN3 KOMEN (IWIND=3, IWCAP=1) variant (lane v24-m1pos-komen).

Supports:
  - --mode val     : Wave-1 validation builds (SWG_ADMIT=implemented) + strict pre-flip release refusal proof
  - --mode release : Wave-1 pre-flip refusal proof (--release-phase preflip / auto when features.yaml is gpu-implemented)
                     AND Wave-2 post-flip release admission proof (--release-phase postflip / auto after flip!)
  - --verify-gate  : Independent strict verifier of a generated gate.json receipt
  - --selftest     : >= 20 tamper probes exercising every scorer and verifier branch fail-closed

Checks (strict JSON via tests.lib.swg_evidence, fail-closed, 0 waivers):
  1. oracle.identity: pinned serial SWAN 41.51 bbd80445 (or cross-host attested).
  2. cubin.audit_release: 4/4 DSO audit (0 PTX, 0 spills, 0 kMutants=true in release, 0 FP64 in prod WcapProd).
  3. cubin.offline_sm61_sm120: offline nvcc -cubin for sm_61 & sm_120 (0 spills / 0 lmem / 0 PTX, WESTH
     zero-regression ceilings <= 95/96 on sm_61, KOMEN kSmemKomenDia/kSmemKomenNoDia present & <= 96/95).
  4. Hosted 0-bit-diff parity (CUDA + CPU vs fresh serial oracle & pinned case.json) across all 4 m3_komen_* decks
     with swg_run.jsonl slice=="m1pos" + swind3>0 + wcap_komen>0 + 0 fault counters.
  5. Direct swg-serve & FullPhysEngine (batch_fp_tool) parity on m3_komen_cart_fullphys & m3_komen_sph_sordup
     (CUDA + CPU) AND clean release refusal in pre-flip / val modes.
  6. 3-seed permuted-within-level CPU DAG invariance (seeds 101, 202, 303) across all 4 m3_komen_* decks.
  7. compute-sanitizer (memcheck, racecheck, synccheck 0/0/0, --log-file with unlink_stale, strict single-summary).
  8. Live SWIND3 & SWCAP1 mutants killed (wrapper_rc == 0, compared > 0, mismatches > 0, E.mutant_killed).
  9. Negative refusals: DRAG FIT (IDRAG=2), AGROW, XNL x KOMEN, IWIND=3 && IWCAP=7, IWIND=3 && IWCAP=0,
     LADDS=1 KOMEN, release refusal (even with SWG_ADMIT=implemented!), and prod refusal.
 10. Measured [M] M1-POS KOMEN vs serial speedup on haringvliet01 (GEN3 KOMEN DRAG WU, 0 bit diffs) +
     haringvliet01 WESTH speed non-regression check (0 bit diffs).
"""
import argparse
import datetime
import hashlib
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import zlib

_CHECKOUT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _CHECKOUT not in sys.path:
    sys.path.insert(0, _CHECKOUT)
from tests.lib import swg_evidence as E  # noqa: E402

SCHEMA = "swg-v24-komen-promo-gate-1"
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

KOMEN_DECKS = (
    {
        "name": "m3_komen_cart_fullphys",
        "dispatches": 1,
        "required_counters": ("wind_tasks", "swind3", "wcap_active", "wcap_komen", "snl2_tasks", "triad_active", "wndpar"),
        "rel_refuse_dispatches": 1,
        "rel_refuse_substr": "gpu-implemented",
    },
    {
        "name": "m3_komen_sph_sordup",
        "dispatches": 1,
        "required_counters": ("wind_tasks", "swind3", "wcap_active", "wcap_komen", "dspher", "snl2_tasks", "sbot_cf", "wndpar"),
        "rel_refuse_dispatches": 1,
        "rel_refuse_substr": "gpu-implemented",
    },
    {
        "name": "m3_komen_nstat_bsbt",
        "dispatches": 4,
        "required_counters": ("wind_tasks", "swind3", "wcap_active", "wcap_komen", "nstat_time", "snl2_tasks", "triad_active"),
        "rel_refuse_dispatches": 1,
        "rel_refuse_substr": "gpu-implemented",
    },
    {
        "name": "m3_komen_nstat_sl",
        "dispatches": 4,
        "required_counters": ("wind_tasks", "swind3", "wcap_active", "wcap_komen", "nstat_time", "dyndep_cas", "swsip_iter", "sandl_tasks"),
        "rel_refuse_dispatches": 1,
        "rel_refuse_substr": "gpu-implemented",
    },
)
DECK_BY_NAME = {d["name"]: d for d in KOMEN_DECKS}

DIRECT_KOMEN_DECKS = ("m3_komen_cart_fullphys", "m3_komen_sph_sordup")
PERM_DECKS = tuple(d["name"] for d in KOMEN_DECKS)
PERM_SEEDS = (101, 202, 303)
SANITIZER_TOOLS = ("memcheck", "racecheck", "synccheck")
SANITIZER_DECKS = ("m3_komen_cart_fullphys", "m3_komen_sph_sordup", "m3_komen_nstat_sl")
MUTANTS = (
    ("swind3", "m3_komen_cart_fullphys"),
    ("swcap-komen", "m3_komen_cart_fullphys"),
    ("swind3", "m3_komen_sph_sordup"),
    ("swcap-komen", "m3_komen_sph_sordup"),
    ("swind3", "m3_komen_nstat_sl"),
    ("swcap-komen", "m3_komen_nstat_sl"),
)
NEGATIVE_M1POS_VARIANTS = (
    ("komen_drag_fit", "m3_komen_cart_fullphys", "IDRAG"),
    ("komen_agrow", "m3_komen_cart_fullphys", "SWIND0"),
    ("komen_xnl", "m3_komen_cart_fullphys", "IQUAD=51/52/53"),
    ("komen_iquad0", "m3_komen_cart_fullphys", "IQUAD=0"),
    ("komen_iwind3_iwcap7", "m3_komen_cart_fullphys", "IWIND=5 requires IWCAP=7"),
    ("komen_iwind3_iwcap0", "m3_komen_cart_fullphys", "IWIND=3 requires IWCAP=1"),
    ("komen_ladds", "m3_komen_cart_fullphys", "LADDS=1"),
)

# Register ceilings: WESTH pinned from main @ b904e18 (0-regression contract!) + KOMEN variants.
REG_CEILINGS = {
    ("sm_61", 12): {"nodia": 95, "dia": 96, "memnl4": 96, "komen_dia": 96, "komen_nodia": 95},
    ("sm_120", 12): {"nodia": 123, "dia": 121, "memnl4": 123, "komen_dia": 121, "komen_nodia": 123},
    ("sm_120", 13): {"nodia": 128, "dia": 128, "memnl4": 128, "komen_dia": 128, "komen_nodia": 128},
}


def detect_release_phase(root):
    """Inspect features.yaml to determine whether wind.iwind=3 & whitecapping.iwcap=1 are preflip or postflip."""
    fy = os.path.join(root, "features.yaml")
    if not os.path.isfile(fy):
        raise E.EvidenceError(f"missing features.yaml: {fy}")
    txt = open(fy, "r", encoding="utf-8").read()
    statuses = {}
    row_re = re.compile(
        r'^\s*-\s*\{[^}]*\bid:\s*([A-Za-z0-9_.-]+)\s*,[^}]*\bvalue:\s*"?([^",}\s]+)"?\s*,[^}]*\bstatus:\s*([A-Za-z0-9_-]+)'
    )
    for ln in txt.splitlines():
        m = row_re.match(ln)
        if not m:
            continue
        key = f"{m.group(1)}={m.group(2)}"
        if key in ("wind.iwind=3", "whitecapping.iwcap=1"):
            statuses[key] = m.group(3)
    if set(statuses.keys()) != {"wind.iwind=3", "whitecapping.iwcap=1"}:
        raise E.EvidenceError(f"features.yaml missing KOMEN rows: found {sorted(statuses.keys())}")
    vals = set(statuses.values())
    if vals == {"gpu-implemented"}:
        return "preflip", statuses
    if vals == {"gpu-validated"}:
        return "postflip", statuses
    raise E.EvidenceError(f"inconsistent KOMEN feature statuses in features.yaml: {statuses}")


def expected_check_names(mode, release_phase):
    """Exact pre-registered check census for (mode, release_phase)."""
    names = ["oracle.identity", "cubin.audit_release", "cubin.offline_sm61_sm120"]
    run_active = (mode == "val") or (mode == "release" and release_phase == "postflip")
    run_preflip_refusals = (mode == "val") or (mode == "release" and release_phase == "preflip")

    if run_active:
        for d in KOMEN_DECKS:
            n = d["name"]
            names.append(f"parity.{n}.serial_ref")
            names.append(f"parity.{n}.cuda")
            names.append(f"parity.{n}.cpu")
        names.extend([
            "direct.swg_serve.komen.cuda",
            "direct.swg_serve.komen.cpu",
            "direct.batch_fullphys.komen.cuda",
            "direct.batch_fullphys.komen.cpu",
        ])
        for n in PERM_DECKS:
            names.append(f"perm.{n}.3seeds")
        for n in SANITIZER_DECKS:
            for tool in SANITIZER_TOOLS:
                names.append(f"sanitizer.{n}.{tool}")
        for mut, n in MUTANTS:
            names.append(f"mutant.{mut}.{n}")
        names.append("speed.haringvliet_komen_and_westh")

    if run_preflip_refusals:
        for d in KOMEN_DECKS:
            names.append(f"neg.release_refuses.{d['name']}")
        names.append("direct.release_refuses.swg_serve")
        names.append("direct.release_refuses.batch_fullphys")

    names.append("neg.prod_no_admit_refuses")
    for vname, _, _ in NEGATIVE_M1POS_VARIANTS:
        names.append(f"neg.m1pos_refuses.{vname}")
    return names


def clean_env(extra=None):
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
        "setsid", "-w", os.path.join(root, "scripts", "gpu_run.sh"),
        "--label", label, "--timeout", str(timeout), "--wait", "7200", "--",
    ]


def git_info(root):
    rc1, sha = run_cmd(["git", "-C", root, "rev-parse", "HEAD"], timeout=30)
    rc2, st = run_cmd(["git", "-C", root, "status", "--porcelain"], timeout=30)
    return {
        "sha": sha.strip() if E.rc_ok(rc1) else "",
        "dirty": (not E.rc_ok(rc2)) or bool(st.strip()),
    }


def detect_nvcc_version():
    rc, out = run_cmd(["nvcc", "--version"], timeout=30)
    if not E.rc_ok(rc):
        return (0, 0, f"nvcc rc={rc}")
    m = NVCC_REL_RE.search(out)
    if not m:
        return (0, 0, out.strip()[:120])
    return (int(m.group(1)), int(m.group(2)), f"{m.group(1)}.{m.group(2)}")


def normalize_print(raw_bytes):
    out = []
    for ln in raw_bytes.splitlines(keepends=True):
        s = ln.rstrip(b"\r\n")
        if PRINT_STAMP.match(s) or s.startswith(SWG_PREFIX):
            continue
        out.append(ln)
    return b"".join(out)


def compare_run_dirs(serial_dir, test_dir, expected_outputs, expected_dispatches):
    files = {}
    all_ok = True
    for fn in expected_outputs:
        sp = os.path.join(serial_dir, fn)
        tp = os.path.join(test_dir, fn)
        if not os.path.isfile(sp) or not os.path.isfile(tp):
            files[fn] = {"ok": False, "error": f"missing file serial={os.path.isfile(sp)} test={os.path.isfile(tp)}"}
            all_ok = False
            continue
        sb = open(sp, "rb").read()
        tb = open(tp, "rb").read()
        ok = sb == tb
        files[fn] = {"ok": ok, "bytes": len(sb), "sha256_match": ok}
        if not ok:
            all_ok = False
    sp_p = os.path.join(serial_dir, "PRINT")
    tp_p = os.path.join(test_dir, "PRINT")
    if os.path.isfile(sp_p) and os.path.isfile(tp_p):
        sn = normalize_print(open(sp_p, "rb").read())
        tn = normalize_print(open(tp_p, "rb").read())
        pok = sn == tn
        files["PRINT(norm)"] = {"ok": pok, "bytes": len(sn)}
        if not pok:
            all_ok = False
    else:
        files["PRINT(norm)"] = {"ok": False, "error": "missing PRINT"}
        all_ok = False
    n_ok = os.path.isfile(os.path.join(test_dir, "norm_end"))
    e_ok = not os.path.isfile(os.path.join(test_dir, "Errfile"))
    if not (n_ok and e_ok):
        all_ok = False
    return {
        "identical": all_ok,
        "norm_end": n_ok,
        "no_errfile": e_ok,
        "expected_dispatches": expected_dispatches,
        "files": files,
    }


def read_run_jsonl(run_dir):
    p = os.path.join(run_dir, "swg_run.jsonl")
    if not os.path.isfile(p):
        return []
    try:
        return E.loads_jsonl_strict(open(p, "r", encoding="utf-8").read())
    except E.EvidenceError:
        return []


def judge_admitted_run_record(recs, *, backend, mode, expected_dispatches, required_counters, required_hook=None):
    errs = []
    if not recs:
        return {"ok": False, "errors": ["missing or malformed swg_run.jsonl"], "dispatches": 0}
    disps = [r for r in recs if type(r) is dict and r.get("type") == "dispatch"]
    if len(disps) != expected_dispatches:
        errs.append(f"dispatches={len(disps)} != expected {expected_dispatches}")
    want_bin = "validation" if (mode == "val" or required_hook is not None) else "release"
    want_adm = "gpu-implemented" if mode == "val" else "gpu-validated"
    cnt_sum = {}
    hooks_seen = set()
    for i, d in enumerate(disps):
        if d.get("gpu_admitted") is not True:
            errs.append(f"dispatch[{i}] gpu_admitted={d.get('gpu_admitted')!r}")
        if not (E.is_exact_int(d.get("advance_status")) and d["advance_status"] == 0):
            errs.append(f"dispatch[{i}] advance_status={d.get('advance_status')!r} != 0")
        if d.get("fp_profile") != "strict":
            errs.append(f"dispatch[{i}] fp_profile={d.get('fp_profile')!r} != 'strict'")
        if d.get("binary") != want_bin:
            errs.append(f"dispatch[{i}] binary={d.get('binary')!r} != {want_bin!r}")
        if d.get("admission") != want_adm:
            errs.append(f"dispatch[{i}] admission={d.get('admission')!r} != {want_adm!r}")
        sol = d.get("solve")
        if type(sol) is not dict:
            errs.append(f"dispatch[{i}] missing solve object")
            continue
        if sol.get("slice") != "m1pos":
            errs.append(f"dispatch[{i}] slice={sol.get('slice')!r} != 'm1pos'")
        if sol.get("backend") != backend:
            errs.append(f"dispatch[{i}] backend={sol.get('backend')!r} != {backend!r}")
        if sol.get("fp_profile") != "strict":
            errs.append(f"dispatch[{i}] solve.fp_profile={sol.get('fp_profile')!r} != 'strict'")
        th = sol.get("test_hooks")
        if type(th) is list:
            for h in th:
                if type(h) is str:
                    hooks_seen.add(h)
        cnts = sol.get("counters")
        if type(cnts) is not dict:
            errs.append(f"dispatch[{i}] missing counters")
        else:
            for k, v in cnts.items():
                if E.is_exact_int(v):
                    cnt_sum[k] = cnt_sum.get(k, 0) + v
            for fc in ZERO_FAULT_COUNTERS:
                fv = cnts.get(fc, -1)
                if not (E.is_exact_int(fv) and fv == 0):
                    errs.append(f"dispatch[{i}] fault counter {fc}={fv!r} != 0")
    for rc_name in required_counters:
        val = cnt_sum.get(rc_name, 0)
        if not (E.is_exact_int(val) and val > 0):
            errs.append(f"required counter {rc_name}={val!r} <= 0")
    if required_hook is not None and required_hook not in hooks_seen:
        errs.append(f"missing required test_hook {required_hook!r} (seen={sorted(hooks_seen)})")
    return {
        "ok": len(errs) == 0,
        "dispatches": len(disps),
        "counters": {k: cnt_sum.get(k, 0) for k in set(required_counters) | set(ZERO_FAULT_COUNTERS)},
        "hooks": sorted(hooks_seen),
        "errors": errs,
    }


def judge_refusal_run(
    recs, *, norm_end_exists, outputs_present, print_text, expected_dispatches,
    expected_substr, expected_fp_profile, expected_binary, expected_admission,
):
    errs = []
    if norm_end_exists:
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
        errs.append(f"last dispatch advance_status={st!r} != -4")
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


def parse_cuobjdump_resources(text):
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
    m1_dia = [k for k in m1_all if "level_kernel" in k["name"] and "M1FastVariantE1" in k["name"]]
    m1_nodia = [k for k in m1_all if "level_kernel" in k["name"] and "M1FastVariantE2" in k["name"]]
    m1_memnl4 = [k for k in m1_all if "level_kernel" in k["name"] and "M1FastVariantE3" in k["name"]]
    m1_kdia = [k for k in m1_all if "level_kernel" in k["name"] and "M1FastVariantE4" in k["name"]]
    m1_knodia = [k for k in m1_all if "level_kernel" in k["name"] and "M1FastVariantE5" in k["name"]]
    spills = [k for k in kernels if k["stack"] > 0 or k["local"] > 0]
    return {
        "total_kernels": len(kernels),
        "m1pos_kernels": len(m1_all),
        "dia_count": len(m1_dia),
        "nodia_count": len(m1_nodia),
        "memnl4_count": len(m1_memnl4),
        "komen_dia_count": len(m1_kdia),
        "komen_nodia_count": len(m1_knodia),
        "dia_max_reg": max((k["reg"] for k in m1_dia), default=0),
        "nodia_max_reg": max((k["reg"] for k in m1_nodia), default=0),
        "memnl4_max_reg": max((k["reg"] for k in m1_memnl4), default=0),
        "komen_dia_max_reg": max((k["reg"] for k in m1_kdia), default=0),
        "komen_nodia_max_reg": max((k["reg"] for k in m1_knodia), default=0),
        "spill_kernels": len(spills),
        "spills": spills[:5],
    }


def judge_cubin_arch(arch, cuda_major, nvcc_rc, ptxas_text, ptx_count, res):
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
    if res["total_kernels"] < 24 or res["m1pos_kernels"] < 24:
        errs.append(f"too few kernels: total={res['total_kernels']} m1pos={res['m1pos_kernels']}")
    if res["spill_kernels"] != 0:
        errs.append(f"cuobjdump spill_kernels={res['spill_kernels']} != 0")
    for ckey in ("nodia_count", "dia_count", "memnl4_count", "komen_dia_count", "komen_nodia_count"):
        if not (E.is_exact_int(res.get(ckey)) and res[ckey] >= 1):
            errs.append(f"missing level_kernel variant {ckey}={res.get(ckey)!r}")
    lim_key = (arch, 12 if cuda_major == 12 else 13)
    ceil = REG_CEILINGS.get(lim_key)
    if ceil is None:
        errs.append(f"no register ceiling table for {lim_key!r}")
    else:
        for variant, rkey in (
            ("nodia", "nodia_max_reg"),
            ("dia", "dia_max_reg"),
            ("memnl4", "memnl4_max_reg"),
            ("komen_dia", "komen_dia_max_reg"),
            ("komen_nodia", "komen_nodia_max_reg"),
        ):
            rv = res.get(rkey)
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
    """Fail-closed strict single-summary compute-sanitizer log parser (E52a)."""
    errs = []
    if not E.rc_ok(rc):
        errs.append(f"compute-sanitizer rc={rc!r} != 0")
    if tool == "racecheck":
        ms = SAN_RACECHECK_RE.findall(log_text)
        if len(ms) != 1:
            errs.append(f"expected exactly 1 'RACECHECK SUMMARY:' line, got {len(ms)}")
            n_haz, n_err, n_warn = -1, -1, -1
        else:
            n_haz, n_err, n_warn = int(ms[0][0]), int(ms[0][1]), int(ms[0][2])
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
    if len(ms) != 1:
        errs.append(f"expected exactly 1 'ERROR SUMMARY:' line, got {len(ms)}")
        n_err = -1
    else:
        n_err = int(ms[0])
        if n_err != 0:
            errs.append(f"sanitizer reported {n_err} errors")
    return {"ok": len(errs) == 0, "tool": tool, "rc": rc, "error_count": n_err, "summaries": len(ms), "errors": errs}


def judge_oracle_identity(root, oracle_exe, attest_path):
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
        if type(a) is not dict or not ATTEST_KEYS.issubset(a.keys()):
            ev["errors"].append("attestation missing required keys")
            return False, ev
        if a.get("kind") != "oracle-attestation" or a.get("outputs_identical") is not True:
            ev["errors"].append("attestation kind or outputs_identical invalid")
            return False, ev
        if a.get("exe_sha256") != osha or a.get("pinned_exe_sha256") != pin.get("exe_sha256"):
            ev["errors"].append("attestation sha256 mismatch")
            return False, ev
        return True, ev
    ev["errors"].append(f"oracle sha256 {osha[:12]} != pin {str(pin.get('exe_sha256'))[:12]} without --oracle-attest")
    return False, ev


def stage_case(root, cname, dst):
    src = os.path.join(root, "tests", "cases", cname)
    meta = E.load_strict(os.path.join(src, "case.json"))
    os.makedirs(dst, exist_ok=True)
    for fn in os.listdir(src):
        if fn == "case.json":
            continue
        sp = os.path.join(src, fn)
        if os.path.isfile(sp):
            shutil.copy2(sp, os.path.join(dst, fn))
    for inp in meta.get("inputs", []):
        ip = os.path.join(root, inp["src"])
        dp = os.path.join(dst, inp["name"])
        if not os.path.isfile(dp):
            shutil.copy2(ip, dp)
    shutil.copy2(os.path.join(dst, meta["deck"]), os.path.join(dst, "INPUT"))
    return meta


def check_serial_outputs(sdir, meta):
    errs = []
    if not os.path.isfile(os.path.join(sdir, "norm_end")):
        errs.append("serial missing norm_end")
    if os.path.isfile(os.path.join(sdir, "Errfile")):
        errs.append("serial created Errfile")
    hashes = {}
    for fn, want in meta["reference"]["outputs"].items():
        p = os.path.join(sdir, fn)
        if not os.path.isfile(p):
            errs.append(f"serial missing output {fn}")
            hashes[fn] = None
        else:
            got = E.sha256_file(p)
            hashes[fn] = got
            if got != want:
                errs.append(f"serial {fn} sha {got[:12]} != pinned {want[:12]}")
    return len(errs) == 0, {"outputs": hashes, "errors": errs}


def parse_print_accur_blocks(print_text):
    blocks = []
    cur = []
    for ln in print_text.splitlines():
        if "not possible to compute, first iteration" in ln:
            if cur:
                blocks.append(cur)
            cur = [0.0]
        else:
            m = re.search(r"accuracy OK in\s+([0-9.]+)\s*%", ln)
            if m:
                cur.append(float(m.group(1)))
    if cur:
        blocks.append(cur)
    return blocks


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
    rows = [zero_row]
    for k in range(2, max_k + 1):
        rows.append(rows_by_k.get(k, zero_row))
    full = b"".join(rows)
    return {
        "mcgrd": max_k,
        "mdc": mdc,
        "msc": msc,
        "nbins": nbins,
        "ac2_crc32": f"{zlib.crc32(full) & 0xFFFFFFFF:08x}",
        "ac2_sha256": hashlib.sha256(full).hexdigest(),
    }


def apply_negative_edit(vname, deck_text):
    """Mutate a valid plain-KOMEN deck into one of the 7 fail-closed negative M1-POS variants."""
    if vname == "komen_drag_fit":
        assert "GEN3 KOMEN DRAG WU" in deck_text
        return deck_text.replace("GEN3 KOMEN DRAG WU", "GEN3 KOMEN DRAG FIT", 1)
    if vname == "komen_agrow":
        assert "GEN3 KOMEN DRAG WU" in deck_text
        return deck_text.replace("GEN3 KOMEN DRAG WU", "GEN3 KOMEN DRAG WU AGROW", 1)
    if vname == "komen_xnl":
        assert "GEN3 KOMEN DRAG WU" in deck_text
        return deck_text.replace("GEN3 KOMEN DRAG WU", "GEN3 KOMEN DRAG WU\nQUAD iquad=51", 1)
    if vname == "komen_iquad0":
        assert "GEN3 KOMEN DRAG WU" in deck_text
        return deck_text.replace("GEN3 KOMEN DRAG WU", "SET MAXERR 3\nGEN3 KOMEN DRAG WU\nOFF QUAD", 1)
    if vname == "komen_iwind3_iwcap7":
        assert "GEN3 KOMEN DRAG WU" in deck_text
        return deck_text.replace("GEN3 KOMEN DRAG WU", "GEN3 KOMEN DRAG WU\nWCAP AB", 1)
    if vname == "komen_iwind3_iwcap0":
        assert "GEN3 KOMEN DRAG WU" in deck_text
        return deck_text.replace("GEN3 KOMEN DRAG WU", "GEN3 KOMEN DRAG WU\nOFF WCAP", 1)
    if vname == "komen_ladds":
        assert "LAYOUT 3 XP YP DEP HS TM01 RTP DIR DSPR" in deck_text
        return deck_text.replace(
            "LAYOUT 3 XP YP DEP HS TM01 RTP DIR DSPR",
            "LAYOUT 3 XP YP DEP HS TM01 RTP DIR DSPR DISSURF",
            1,
        )
    raise ValueError(f"unknown negative variant: {vname}")


def run_serial_case(oracle_exe, run_dir, cpus):
    cmd = pin_prefix(cpus) + [oracle_exe]
    return run_cmd(cmd, cwd=run_dir, env=clean_env(), timeout=600)


def run_hosted_case(root, swangpu_exe, run_dir, *, backend, mode, cpus, label, extra_env=None, use_gpu_lock=False):
    env_ov = {"SWG_FALLBACK": "none"}
    if mode == "val":
        env_ov["SWG_ADMIT"] = "implemented"
        env_ov["SWG_BACKEND"] = backend
    if extra_env:
        env_ov.update(extra_env)
    cmd = (gpu_prefix(root, label, 600) if use_gpu_lock else []) + pin_prefix(cpus) + [swangpu_exe]
    return run_cmd(cmd, cwd=run_dir, env=clean_env(env_ov), timeout=7800 if use_gpu_lock else 600)


class GateRunner:
    def __init__(self, args, release_phase, feat_statuses):
        self.root = os.path.abspath(args.root)
        self.build_cpu = os.path.abspath(args.build_cpu)
        self.build_cuda = os.path.abspath(args.build_cuda)
        self.oracle = os.path.abspath(args.oracle)
        self.attest = os.path.abspath(args.oracle_attest) if args.oracle_attest else ""
        self.mode = args.mode
        self.release_phase = release_phase
        self.feat_statuses = feat_statuses
        self.out_dir = os.path.abspath(args.out)
        self.label = args.label
        self.cpus = args.cpus
        self.allow_dirty = bool(args.allow_dirty)
        self.work_dir = tempfile.mkdtemp(prefix=f"swg_v24_komen_{self.mode}_", dir=self.out_dir)
        self.checks = {}
        self.nvcc_major, self.nvcc_minor, self.nvcc_version = detect_nvcc_version()

    def swangpu_bin(self, build_dir, kind):
        if kind == "release":
            return os.path.join(build_dir, "host", "swangpu")
        if kind == "val":
            return os.path.join(build_dir, "val", "host", "swangpu")
        if kind == "val_prod":
            return os.path.join(build_dir, "val_prod", "host", "swangpu")
        raise ValueError(kind)

    def record(self, name, ok, detail):
        self.checks[name] = {"ok": bool(ok), **detail}
        tag = "PASS" if ok else "FAIL"
        print(f"[v24-komen] {tag} {name}", flush=True)

    def step_0_oracle_identity(self):
        ok, ev = judge_oracle_identity(self.root, self.oracle, self.attest)
        self.record("oracle.identity", ok, ev)

    def step_1_cubin_audit(self):
        aud_json = os.path.join(self.out_dir, "audit_release.json")
        E.unlink_stale(aud_json)
        cmd = pin_prefix(self.cpus) + [
            sys.executable, "-I", "-B", os.path.join(self.root, "tests", "m1pos", "audit_release.py"),
            "--build-cuda", self.build_cuda, "--json", aud_json,
        ]
        rc, out = run_cmd(cmd, cwd=self.root, env=clean_env(), timeout=300)
        rep = None
        if E.rc_ok(rc) and os.path.isfile(aud_json):
            try:
                rep = E.load_strict(aud_json)
            except E.EvidenceError:
                rep = None
        ok = E.rc_ok(rc) and type(rep) is dict and rep.get("ok") is True
        self.record("cubin.audit_release", ok, {"rc": rc, "failures": rep.get("failures", []) if type(rep) is dict else [out[-300:]]})

        archs = ["sm_61", "sm_120"] if self.nvcc_major == 12 else ["sm_120"]
        results = {}
        if self.nvcc_major >= 13:
            results["sm_61"] = {"ok": True, "skipped": "skipped_cuda13_no_pascal", "cuda_major": self.nvcc_major}
        all_ok = self.nvcc_major >= 12
        tu = os.path.join(self.root, "src", "point", "m1pos_exec_cuda.cu")
        host_cxx = os.environ.get("CUDAHOSTCXX", "")
        host_flag = ["-ccbin", host_cxx] if host_cxx else []
        for arch in archs:
            num = arch.split("_", 1)[1]
            cubin = os.path.join(self.work_dir, f"m1pos_exec_cuda.{arch}.cubin")
            try:
                E.unlink_stale(cubin)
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
                        "total_kernels": 0, "m1pos_kernels": 0, "dia_count": 0, "nodia_count": 0,
                        "memnl4_count": 0, "komen_dia_count": 0, "komen_nodia_count": 0,
                        "dia_max_reg": 0, "nodia_max_reg": 0, "memnl4_max_reg": 0,
                        "komen_dia_max_reg": 0, "komen_nodia_max_reg": 0, "spill_kernels": 1, "spills": [],
                    }
                    jv = judge_cubin_arch(arch, self.nvcc_major, crc, cout, ptx_cnt, res)
                else:
                    jv = {"ok": False, "arch": arch, "nvcc_rc": crc, "tail": cout[-600:]}
                results[arch] = jv
                all_ok = all_ok and (jv["ok"] is True)
            finally:
                E.unlink_stale(cubin)
        self.record("cubin.offline_sm61_sm120", all_ok, {"nvcc_version": self.nvcc_version, "archs": results})

    def step_2_hosted_parity(self):
        cuda_exe = self.swangpu_bin(self.build_cuda, "val" if self.mode == "val" else "release")
        cpu_exe = self.swangpu_bin(self.build_cpu, "val" if self.mode == "val" else "release")
        for spec in KOMEN_DECKS:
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

                grc, gout = run_hosted_case(
                    self.root, cuda_exe, gdir, backend="cuda", mode=self.mode,
                    cpus=self.cpus, label=self.label, use_gpu_lock=True,
                )
                grecs = read_run_jsonl(gdir)
                gwit = judge_admitted_run_record(
                    grecs, backend="cuda", mode=self.mode,
                    expected_dispatches=spec["dispatches"], required_counters=spec["required_counters"],
                )
                gcmp = (
                    compare_run_dirs(sdir, gdir, meta["bit_preserving_outputs"], spec["dispatches"])
                    if (E.rc_ok(src) and E.rc_ok(grc) and os.path.isfile(os.path.join(gdir, "norm_end")))
                    else {"identical": False}
                )
                gok = E.rc_ok(grc) and gwit["ok"] is True and gcmp["identical"] is True
                self.record(f"parity.{cname}.cuda", gok, {"rc": grc, "witness": gwit, "compare": gcmp, "tail": gout[-300:] if not gok else ""})

                crc, cout = run_hosted_case(
                    self.root, cpu_exe, cdir, backend="cpu", mode=self.mode,
                    cpus=self.cpus, label=self.label, use_gpu_lock=False,
                )
                crecs = read_run_jsonl(cdir)
                cwit = judge_admitted_run_record(
                    crecs, backend="cpu", mode=self.mode,
                    expected_dispatches=spec["dispatches"], required_counters=spec["required_counters"],
                )
                ccmp = (
                    compare_run_dirs(sdir, cdir, meta["bit_preserving_outputs"], spec["dispatches"])
                    if (E.rc_ok(src) and E.rc_ok(crc) and os.path.isfile(os.path.join(cdir, "norm_end")))
                    else {"identical": False}
                )
                cok = E.rc_ok(crc) and cwit["ok"] is True and ccmp["identical"] is True
                self.record(f"parity.{cname}.cpu", cok, {"rc": crc, "witness": cwit, "compare": ccmp, "tail": cout[-300:] if not cok else ""})
            finally:
                shutil.rmtree(case_work, ignore_errors=True)

    def _run_serve_session(self, serve_exe, backend, allow_root, requests, use_gpu_lock, extra_env=None):
        req_file = os.path.join(allow_root, f"_serve_reqs_{backend}_{os.getpid()}_{len(requests)}.ndjson")
        payload = "".join(E.canonical_json_bytes(r).decode("utf-8") + "\n" for r in requests)
        with open(req_file, "w", encoding="utf-8") as f:
            f.write(payload)
        cmd = [serve_exe, "--backend", backend, "--allow-root", allow_root]
        if use_gpu_lock:
            inner = ["bash", "-c", 'exec "$@" < "$0"', req_file] + pin_prefix(self.cpus) + cmd
            full_cmd = gpu_prefix(self.root, self.label, 300) + inner
        else:
            full_cmd = pin_prefix(self.cpus) + cmd
        try:
            p = subprocess.run(
                full_cmd,
                stdin=subprocess.DEVNULL if use_gpu_lock else None,
                input=None if use_gpu_lock else payload,
                env=clean_env(extra_env),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                errors="replace",
                timeout=7800 if use_gpu_lock else 300,
            )
            replies = [E.loads_strict(ln) for ln in p.stdout.splitlines() if ln.strip().startswith("{")]
            return p.returncode, replies, p.stderr[-300:]
        except Exception as ex:
            return 125, [], f"{type(ex).__name__}: {ex}"
        finally:
            E.unlink_stale(req_file)

    def _run_batch_fp_plan(self, fp_exe, plan_lines, plan_path, use_gpu_lock, extra_env=None):
        with open(plan_path, "w", encoding="utf-8") as f:
            f.write("\n".join(plan_lines) + "\n")
        cmd = [fp_exe, plan_path]
        full_cmd = (gpu_prefix(self.root, self.label, 300) if use_gpu_lock else []) + pin_prefix(self.cpus) + cmd
        try:
            p = subprocess.run(
                full_cmd,
                stdin=subprocess.DEVNULL,
                env=clean_env(extra_env),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                errors="replace",
                timeout=7800 if use_gpu_lock else 300,
            )
            recs = [E.loads_strict(ln) for ln in p.stdout.splitlines() if ln.strip().startswith("{")]
            return p.returncode, recs
        except Exception as ex:
            return 125, [{"_err": f"{type(ex).__name__}: {ex}"}]

    def _stage_direct_komen_capsules(self, dwork):
        val_cpu = self.swangpu_bin(self.build_cpu, "val")
        refs = {}
        for cname in DIRECT_KOMEN_DECKS:
            cdir = os.path.join(dwork, "caps", cname)
            sdir = os.path.join(cdir, "serial")
            hdir = os.path.join(cdir, "host")
            stage_case(self.root, cname, sdir)
            stage_case(self.root, cname, hdir)
            src, _ = run_serial_case(self.oracle, sdir, self.cpus)
            cap_pfx = os.path.join(cdir, "cap")
            hrc, _ = run_hosted_case(
                self.root, val_cpu, hdir, backend="cpu", mode="val",
                cpus=self.cpus, label=self.label,
                extra_env={"SWG_CAPSULE": cap_pfx, "SWG_CAPSULE_MAX": "1"},
                use_gpu_lock=False,
            )
            prt = open(os.path.join(sdir, "PRINT"), "r", encoding="latin-1", errors="replace").read() if os.path.isfile(os.path.join(sdir, "PRINT")) else ""
            acc_blocks = parse_print_accur_blocks(prt)
            hot = read_hotfile_ac2_bytes(os.path.join(sdir, "swg_final.hot")) if os.path.isfile(os.path.join(sdir, "swg_final.hot")) else {}
            refs[cname] = {
                "ok": E.rc_ok(src) and E.rc_ok(hrc) and os.path.isfile(cap_pfx + ".0001.swgc") and len(acc_blocks) == 1 and bool(hot),
                "cap1": cap_pfx + ".0001.swgc",
                "hot": hot,
                "accur": acc_blocks[0] if acc_blocks else [],
            }
        return refs

    def step_3_direct_entries_active(self):
        dwork = os.path.join(self.work_dir, "direct_active")
        os.makedirs(dwork, exist_ok=True)
        is_val = (self.mode == "val")
        serve_cuda = os.path.join(self.build_cuda, "swg-serve_val" if is_val else "swg-serve")
        serve_cpu = os.path.join(self.build_cpu, "swg-serve_val" if is_val else "swg-serve")
        fp_cuda = os.path.join(self.build_cuda, "batch_fp_tool_val" if is_val else "batch_fp_tool")
        fp_cpu = os.path.join(self.build_cpu, "batch_fp_tool_val" if is_val else "batch_fp_tool")
        extra_env = {"SWG_ADMIT": "implemented"} if is_val else None
        want_adm = "gpu-implemented" if is_val else "gpu-validated"
        try:
            refs = self._stage_direct_komen_capsules(dwork)
            # 3a. swg-serve positive parity (CUDA + CPU)
            for be, sexe, use_gpu in (("cuda", serve_cuda, True), ("cpu", serve_cpu, False)):
                reqs = [{"id": 1, "op": "hello"}]
                rid = 2
                for nm in DIRECT_KOMEN_DECKS:
                    reqs.append({"id": rid, "op": "load_m1pos", "name": nm, "capsule": refs[nm]["cap1"]})
                    reqs.append({"id": rid + 1, "op": "solve_m1pos", "name": nm})
                    rid += 2
                reqs.append({"id": rid, "op": "shutdown"})
                rc, reps, serr = self._run_serve_session(sexe, be, dwork, reqs, use_gpu, extra_env=extra_env)
                by_id = {r.get("id"): r for r in reps if type(r) is dict}
                all_ok = E.rc_ok(rc) and by_id.get(1, {}).get("ok") is True and by_id.get(1, {}).get("backend") == be
                ev_cases = {}
                rid = 2
                for nm in DIRECT_KOMEN_DECKS:
                    rload = by_id.get(rid, {})
                    rsol = by_id.get(rid + 1, {})
                    rid += 2
                    acc = refs[nm]["accur"]
                    hot = refs[nm]["hot"]
                    last_acc = acc[-1] if acc else -1.0
                    c_ok = (
                        refs[nm]["ok"]
                        and rload.get("ok") is True and rload.get("admission") == want_adm
                        and rsol.get("ok") is True and rsol.get("admission") == want_adm
                        and E.is_exact_int(rsol.get("iterations")) and rsol["iterations"] == len(acc)
                        and E.is_exact_num(rsol.get("accur")) and abs(round(float(rsol["accur"]), 2) - last_acc) <= 0.011
                        and rsol.get("ac2_crc32") == hot.get("ac2_crc32")
                    )
                    all_ok = all_ok and c_ok
                    ev_cases[nm] = {
                        "ok": c_ok, "admission": rsol.get("admission"), "iterations": rsol.get("iterations"),
                        "want_iterations": len(acc), "ac2_crc32": rsol.get("ac2_crc32"),
                        "want_crc32": hot.get("ac2_crc32"), "load_err": rload.get("error"), "solve_err": rsol.get("error"),
                    }
                self.record(f"direct.swg_serve.komen.{be}", all_ok, {"rc": rc, "cases": ev_cases, "stderr": serr if not all_ok else ""})

            # 3b. FullPhysEngine (batch_fp_tool) 2-slot parity (CUDA + CPU)
            for be, fexe, use_gpu in (("cuda", fp_cuda, True), ("cpu", fp_cpu, False)):
                fp_all_ok = True
                fp_ev = {}
                for cname in DIRECT_KOMEN_DECKS:
                    ref = refs[cname]
                    plan_p = os.path.join(dwork, f"plan_{cname}_{be}.txt")
                    dump0 = os.path.join(dwork, f"dump_{cname}_{be}_0.bin")
                    dump1 = os.path.join(dwork, f"dump_{cname}_{be}_1.bin")
                    E.unlink_stale(dump0)
                    E.unlink_stale(dump1)
                    plan = [
                        f"create {ref['cap1']} {be} levels 2 1 0 0",
                        "init 0 cold -1",
                        "init 1 cold -1",
                        "solve 0,1",
                        f"dump 0 {dump0}",
                        f"dump 1 {dump1}",
                    ]
                    frc, frecs = self._run_batch_fp_plan(fexe, plan, plan_p, use_gpu, extra_env=extra_env)
                    cr = frecs[0] if len(frecs) >= 1 else {}
                    sr = frecs[3] if len(frecs) >= 4 else {}
                    recs_s = sr.get("receipts") if type(sr.get("receipts")) is list else []
                    slot_ok = len(recs_s) == 2 and all(
                        r.get("status") in (0, 1) and r.get("icond") == 0
                        and E.is_exact_int(r.get("iterations")) and r["iterations"] == len(ref["accur"])
                        and type(r.get("accur")) is list and len(r["accur"]) == len(ref["accur"])
                        and r["accur"][1:] == ref["accur"][1:]
                        for r in recs_s
                    )
                    sha0 = E.sha256_file(dump0) if os.path.isfile(dump0) else ""
                    sha1 = E.sha256_file(dump1) if os.path.isfile(dump1) else ""
                    want_sha = ref["hot"].get("ac2_sha256", "")
                    c_ok = (
                        ref["ok"] and E.rc_ok(frc)
                        and cr.get("ok") is True and cr.get("admission") == want_adm
                        and sr.get("ok") is True and slot_ok
                        and bool(want_sha) and sha0 == want_sha and sha1 == want_sha
                    )
                    fp_all_ok = fp_all_ok and c_ok
                    fp_ev[cname] = {
                        "ok": c_ok, "rc": frc, "admission": cr.get("admission"),
                        "sha0_match": sha0 == want_sha, "sha1_match": sha1 == want_sha,
                        "err": cr.get("err") or sr.get("err"),
                    }
                self.record(f"direct.batch_fullphys.komen.{be}", fp_all_ok, {"cases": fp_ev})
        finally:
            shutil.rmtree(dwork, ignore_errors=True)

    def step_4_perm_invariance(self):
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
                        prc, _ = run_hosted_case(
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
                        pcmp = (
                            compare_run_dirs(sdir, pdir, meta["bit_preserving_outputs"], spec["dispatches"])
                            if (E.rc_ok(prc) and os.path.isfile(os.path.join(pdir, "norm_end")))
                            else {"identical": False}
                        )
                        ok_s = E.rc_ok(prc) and pwit["ok"] is True and pcmp["identical"] is True
                        all_ok = all_ok and ok_s
                        seed_ev[str(seed)] = {"ok": ok_s, "rc": prc, "identical": pcmp["identical"], "witness_ok": pwit["ok"], "errors": pwit["errors"]}
                    finally:
                        shutil.rmtree(pdir, ignore_errors=True)
                self.record(f"perm.{cname}.3seeds", all_ok, {"seeds": seed_ev})
            finally:
                shutil.rmtree(case_work, ignore_errors=True)

    def step_5_compute_sanitizer(self):
        cuda_exe = self.swangpu_bin(self.build_cuda, "val" if self.mode == "val" else "release")
        for cname in SANITIZER_DECKS:
            spec = DECK_BY_NAME[cname]
            for tool in SANITIZER_TOOLS:
                swork = os.path.join(self.work_dir, "san", f"{cname}_{tool}")
                try:
                    stage_case(self.root, cname, swork)
                    san_log = os.path.join(swork, f"sanitizer_{tool}.log")
                    E.unlink_stale(san_log)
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
                    rc, out = run_cmd(cmd, cwd=swork, env=clean_env(env_ov), timeout=8400)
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
                            "sanitizer": sres, "norm_end": norm_ok, "witness_ok": wit["ok"],
                            "dispatches": wit["dispatches"], "errors": sres["errors"] + wit["errors"],
                            "tail": out[-300:] if not ok else "",
                        },
                    )
                finally:
                    shutil.rmtree(swork, ignore_errors=True)

    def step_6_mutant_kills(self):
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
                    self.root, cuda_val, mdir, backend="cuda", mode="val",
                    cpus=self.cpus, label=self.label, extra_env=extra, use_gpu_lock=True,
                )
                mrecs = read_run_jsonl(mdir)
                mwit = judge_admitted_run_record(
                    mrecs, backend="cuda", mode="val",
                    expected_dispatches=spec["dispatches"],
                    required_counters=spec["required_counters"],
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
                        "wrapper_rc": mrc, "norm_end": norm_ok, "witness_ok": mwit["ok"],
                        "witness_errors": mwit["errors"], "compared": compared,
                        "mismatches": mismatches, "diff_files": diff_files,
                        "tail": mout[-300:] if not killed else "",
                    },
                )
            finally:
                shutil.rmtree(mwork, ignore_errors=True)

    def step_7_preflip_release_refusals(self):
        rel_cuda = self.swangpu_bin(self.build_cuda, "release")
        for spec in KOMEN_DECKS:
            cname = spec["name"]
            nwork = os.path.join(self.work_dir, "neg_rel", cname)
            try:
                meta = stage_case(self.root, cname, nwork)
                cmd = gpu_prefix(self.root, self.label, 300) + pin_prefix(self.cpus) + [rel_cuda]
                rc, _ = run_cmd(
                    cmd, cwd=nwork,
                    env=clean_env({"SWG_ADMIT": "implemented", "SWG_FALLBACK": "none"}),
                    timeout=7800,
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

        # Release swg-serve and batch_fp_tool must refuse KOMEN capsules even if SWG_ADMIT=implemented is set!
        dwork = os.path.join(self.work_dir, "neg_rel_direct")
        os.makedirs(dwork, exist_ok=True)
        try:
            refs = self._stage_direct_komen_capsules(dwork)
            serve_ok = True
            serve_ev = {}
            for be, bdir, use_gpu in (("cuda", self.build_cuda, True), ("cpu", self.build_cpu, False)):
                sexe = os.path.join(bdir, "swg-serve")
                reqs = [{"id": 1, "op": "hello"}]
                rid = 2
                for nm in DIRECT_KOMEN_DECKS:
                    reqs.append({"id": rid, "op": "load_m1pos", "name": nm, "capsule": refs[nm]["cap1"]})
                    rid += 1
                reqs.append({"id": rid, "op": "shutdown"})
                rc, reps, serr = self._run_serve_session(sexe, be, dwork, reqs, use_gpu, extra_env={"SWG_ADMIT": "implemented"})
                by_id = {r.get("id"): r for r in reps if type(r) is dict}
                be_ok = E.rc_ok(rc) and by_id.get(1, {}).get("ok") is True
                be_ev = {}
                for idx, nm in enumerate(DIRECT_KOMEN_DECKS, start=2):
                    rep = by_id.get(idx, {})
                    emsg = rep.get("error") if type(rep.get("error")) is str else ""
                    ok_i = refs[nm]["ok"] and (rep.get("ok") is False) and ("gpu-implemented" in emsg)
                    be_ok = be_ok and ok_i
                    be_ev[nm] = {"ok": ok_i, "reply_ok": rep.get("ok"), "error": emsg[:200]}
                serve_ok = serve_ok and be_ok
                serve_ev[be] = {"ok": be_ok, "rc": rc, "cases": be_ev, "stderr": serr if not be_ok else ""}
            self.record("direct.release_refuses.swg_serve", serve_ok, serve_ev)

            fp_ok = True
            fp_ev = {}
            for be, bdir, use_gpu in (("cuda", self.build_cuda, True), ("cpu", self.build_cpu, False)):
                fexe = os.path.join(bdir, "batch_fp_tool")
                be_ok = True
                be_ev = {}
                for nm in DIRECT_KOMEN_DECKS:
                    plan_p = os.path.join(dwork, f"rel_ref_{nm}_{be}.txt")
                    frc, frecs = self._run_batch_fp_plan(
                        fexe, [f"create {refs[nm]['cap1']} {be} levels 1 1 0 0"], plan_p, use_gpu,
                        extra_env={"SWG_ADMIT": "implemented"},
                    )
                    cr = frecs[0] if frecs else {}
                    emsg = cr.get("err") if type(cr.get("err")) is str else ""
                    ok_i = refs[nm]["ok"] and (cr.get("ok") is False) and ("gpu-implemented" in emsg)
                    be_ok = be_ok and ok_i
                    be_ev[nm] = {"ok": ok_i, "rc": frc, "err": emsg[:200]}
                fp_ok = fp_ok and be_ok
                fp_ev[be] = {"ok": be_ok, "cases": be_ev}
            self.record("direct.release_refuses.batch_fullphys", fp_ok, fp_ev)
        finally:
            shutil.rmtree(dwork, ignore_errors=True)

    def step_8_negative_controls(self):
        vprod_cuda = self.swangpu_bin(self.build_cuda, "val_prod")
        prod_all_ok = True
        prod_ev = {}
        for cname in ("m3_komen_cart_fullphys", "m3_komen_sph_sordup"):
            pwork = os.path.join(self.work_dir, "neg_prod", cname)
            try:
                meta = stage_case(self.root, cname, pwork)
                cmd = gpu_prefix(self.root, self.label, 300) + pin_prefix(self.cpus) + [vprod_cuda]
                rc, _ = run_cmd(cmd, cwd=pwork, env=clean_env({"SWG_FALLBACK": "none"}), timeout=7800)
                recs = read_run_jsonl(pwork)
                outs_present = [f for f in meta["reference"]["outputs"] if os.path.exists(os.path.join(pwork, f))]
                prt = open(os.path.join(pwork, "PRINT"), "r", encoding="latin-1", errors="replace").read() if os.path.isfile(os.path.join(pwork, "PRINT")) else ""
                jv = judge_refusal_run(
                    recs,
                    norm_end_exists=os.path.exists(os.path.join(pwork, "norm_end")),
                    outputs_present=outs_present,
                    print_text=prt,
                    expected_dispatches=1,
                    expected_substr="gpu-implemented",
                    expected_fp_profile="prod",
                    expected_binary="validation",
                    expected_admission="gpu-validated",
                )
                prod_all_ok = prod_all_ok and (jv["ok"] is True)
                prod_ev[cname] = {"rc": rc, **jv}
            finally:
                shutil.rmtree(pwork, ignore_errors=True)
        self.record("neg.prod_no_admit_refuses", prod_all_ok, prod_ev)

        # M1-POS fail-closed refusals on all 7 unsupported KOMEN combinations via direct swg-serve_val (SWG_ADMIT=implemented)!
        # Direct swg-serve_val calls m1pos_admissible() directly without S2 fallthrough, proving M1-POS itself refuses each arm!
        val_cpu = self.swangpu_bin(self.build_cpu, "val")
        serve_val_cpu = os.path.join(self.build_cpu, "swg-serve_val")
        nroot = os.path.join(self.work_dir, "neg_m1pos")
        os.makedirs(nroot, exist_ok=True)
        try:
            for vname, base_case, want_substr in NEGATIVE_M1POS_VARIANTS:
                vwork = os.path.join(nroot, vname)
                try:
                    stage_case(self.root, base_case, vwork)
                    inp_path = os.path.join(vwork, "INPUT")
                    edited = apply_negative_edit(vname, open(inp_path, "r", encoding="utf-8").read())
                    with open(inp_path, "w", encoding="utf-8") as f:
                        f.write(edited)
                    cap_pfx = os.path.join(vwork, "cap")
                    # Dump capsule before solver (SWG_FALLBACK=none aborts immediately if gate refuses, after writing capsule)
                    cmd = pin_prefix(self.cpus) + [val_cpu]
                    run_cmd(
                        cmd, cwd=vwork,
                        env=clean_env({"SWG_FALLBACK": "none", "SWG_CAPSULE": cap_pfx, "SWG_CAPSULE_MAX": "1"}),
                        timeout=300,
                    )
                    cpath = cap_pfx + ".0001.swgc"
                    if not os.path.isfile(cpath):
                        self.record(f"neg.m1pos_refuses.{vname}", False, {"error": "capsule dump missing"})
                        continue
                    reqs = [
                        {"id": 1, "op": "hello"},
                        {"id": 2, "op": "load_m1pos", "name": vname, "capsule": cpath},
                        {"id": 3, "op": "shutdown"},
                    ]
                    rc, reps, serr = self._run_serve_session(
                        serve_val_cpu, "cpu", vwork, reqs, False, extra_env={"SWG_ADMIT": "implemented"},
                    )
                    by_id = {r.get("id"): r for r in reps if type(r) is dict}
                    rep = by_id.get(2, {})
                    emsg = rep.get("error") if type(rep.get("error")) is str else ""
                    ok = E.rc_ok(rc) and by_id.get(1, {}).get("ok") is True and (rep.get("ok") is False) and (want_substr in emsg)
                    self.record(
                        f"neg.m1pos_refuses.{vname}",
                        ok,
                        {"rc": rc, "reply_ok": rep.get("ok"), "want_substr": want_substr, "error": emsg[:200], "stderr": serr if not ok else ""},
                    )
                finally:
                    shutil.rmtree(vwork, ignore_errors=True)
        finally:
            shutil.rmtree(nroot, ignore_errors=True)

    def step_9_speed_haringvliet(self):
        """Measure [M] Haringvliet01 (5k wet pts) GEN3 KOMEN DRAG WU vs serial (0 bit diffs) + WESTH non-regression."""
        cuda_exe = self.swangpu_bin(self.build_cuda, "val" if self.mode == "val" else "release")
        swork = os.path.join(self.work_dir, "speed_har")
        os.makedirs(swork, exist_ok=True)
        try:
            ev = {}
            all_ok = True
            for variant in ("komen", "westh"):
                vdir = os.path.join(swork, variant)
                sdir = os.path.join(vdir, "serial")
                gdir = os.path.join(vdir, "cuda")
                meta = stage_case(self.root, "haringvliet01", sdir)
                stage_case(self.root, "haringvliet01", gdir)
                if variant == "komen":
                    for dd in (sdir, gdir):
                        ip = os.path.join(dd, "INPUT")
                        txt = open(ip, "r", encoding="utf-8").read()
                        assert "GEN3 DRAG WU" in txt
                        with open(ip, "w", encoding="utf-8") as f:
                            f.write(txt.replace("GEN3 DRAG WU", "GEN3 KOMEN DRAG WU", 1))
                t0 = time.monotonic()
                src, _ = run_serial_case(self.oracle, sdir, self.cpus)
                t_ser = time.monotonic() - t0

                # Warmup + 2 timed locked GPU runs (wall measured INSIDE gpu_run.sh lock -> zero queue-wait bias!)
                g_mode = self.mode if variant == "komen" else "release"
                g_bin = cuda_exe if variant == "komen" else self.swangpu_bin(self.build_cuda, "release")
                har_outputs = ["swg_final.hot", "f31har01.mat", "f31har01.tab", "f31har01.tbl", "f31har01.spc"]
                t_g_runs = []
                grc = -1
                gwit = {}
                gcmp = {"identical": False}
                solve_s = None
                for r_idx in range(2):
                    rdir = os.path.join(vdir, f"cuda_{r_idx}")
                    stage_case(self.root, "haringvliet01", rdir)
                    if variant == "komen":
                        ip = os.path.join(rdir, "INPUT")
                        txt = open(ip, "r", encoding="utf-8").read()
                        assert "GEN3 DRAG WU" in txt
                        with open(ip, "w", encoding="utf-8") as f:
                            f.write(txt.replace("GEN3 DRAG WU", "GEN3 KOMEN DRAG WU", 1))
                    tfile = os.path.join(rdir, "_wall.txt")
                    E.unlink_stale(tfile)
                    env_ov = {"SWG_FALLBACK": "none"}
                    if g_mode == "val":
                        env_ov["SWG_ADMIT"] = "implemented"
                        env_ov["SWG_BACKEND"] = "cuda"
                    timed_inner = [
                        sys.executable, "-I", "-B", "-c",
                        "import subprocess,sys,time; t0=time.monotonic(); r=subprocess.run(sys.argv[2:]).returncode; "
                        "open(sys.argv[1],'w').write(f'{time.monotonic()-t0:.6f}\\n'); sys.exit(r)",
                        tfile,
                    ] + pin_prefix(self.cpus) + [g_bin]
                    grc, _ = run_cmd(gpu_prefix(self.root, self.label, 600) + timed_inner, cwd=rdir, env=clean_env(env_ov), timeout=7800)
                    if E.rc_ok(grc) and os.path.isfile(tfile):
                        t_g_runs.append(float(open(tfile, "r", encoding="utf-8").read().strip()))
                    if r_idx == 1:
                        grecs = read_run_jsonl(rdir)
                        req_c = ("wind_tasks", "swind3", "wcap_active", "wcap_komen") if variant == "komen" else ("wind_tasks", "wcap_active")
                        gwit = judge_admitted_run_record(grecs, backend="cuda", mode=g_mode, expected_dispatches=1, required_counters=req_c)
                        gcmp = (
                            compare_run_dirs(sdir, rdir, har_outputs, 1)
                            if (E.rc_ok(src) and E.rc_ok(grc) and os.path.isfile(os.path.join(rdir, "norm_end")))
                            else {"identical": False}
                        )
                        disps = [r for r in grecs if type(r) is dict and r.get("type") == "dispatch"]
                        solve_s = disps[0]["solve"]["seconds"]["solve"] if (disps and type(disps[0].get("solve")) is dict) else None
                t_gpu = min(t_g_runs) if t_g_runs else 0.0
                speedup = (t_ser / t_gpu) if t_gpu > 0 else 0.0
                v_ok = E.rc_ok(src) and E.rc_ok(grc) and gwit.get("ok") is True and gcmp.get("identical") is True and speedup > 1.5
                all_ok = all_ok and v_ok
                ev[variant] = {
                    "ok": v_ok,
                    "label": "[M]",
                    "serial_wall_s": round(t_ser, 4),
                    "gpu_wall_s": round(t_gpu, 4),
                    "gpu_solve_s": solve_s,
                    "speedup_wall": round(speedup, 2),
                    "identical": gcmp.get("identical"),
                    "witness_ok": gwit.get("ok"),
                    "counters": gwit.get("counters"),
                }
            # Non-regression: KOMEN GPU solve time should be <= 1.25x WESTH GPU solve time (in practice faster!)
            ks = ev.get("komen", {}).get("gpu_solve_s")
            ws = ev.get("westh", {}).get("gpu_solve_s")
            ratio = (ks / ws) if (E.is_exact_num(ks) and E.is_exact_num(ws) and ws > 0) else None
            if ratio is None or ratio > 1.25:
                all_ok = False
            ev["komen_vs_westh_solve_ratio"] = round(ratio, 3) if ratio is not None else None
            self.record("speed.haringvliet_komen_and_westh", all_ok, ev)
        finally:
            shutil.rmtree(swork, ignore_errors=True)

    def run(self):
        try:
            self.step_0_oracle_identity()
            self.step_1_cubin_audit()
            run_active = (self.mode == "val") or (self.mode == "release" and self.release_phase == "postflip")
            run_preflip_refusals = (self.mode == "val") or (self.mode == "release" and self.release_phase == "preflip")
            if run_active:
                self.step_2_hosted_parity()
                self.step_3_direct_entries_active()
                self.step_4_perm_invariance()
                self.step_5_compute_sanitizer()
                self.step_6_mutant_kills()
                self.step_9_speed_haringvliet()
            if run_preflip_refusals:
                self.step_7_preflip_release_refusals()
            self.step_8_negative_controls()

            gi = git_info(self.root)
            exp = expected_check_names(self.mode, self.release_phase)
            names_ok = sorted(self.checks.keys()) == sorted(exp)
            dirty_ok = self.allow_dirty or (gi["dirty"] is False)
            overall = names_ok and dirty_ok and all(c["ok"] is True for c in self.checks.values())
            doc = {
                "schema": SCHEMA,
                "mode": self.mode,
                "release_phase": self.release_phase,
                "feature_statuses": self.feat_statuses,
                "utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "commit": gi["sha"],
                "git_dirty": gi["dirty"],
                "nvcc_version": self.nvcc_version,
                "expected_checks": exp,
                "passed": sum(1 for c in self.checks.values() if c["ok"] is True),
                "total": len(self.checks),
                "ok": overall,
                "checks": self.checks,
            }
            out_path = os.path.join(self.out_dir, "gate.json")
            E.atomic_dump_json(doc, out_path)
            print(f"[v24-komen] {'PASS' if overall else 'FAIL'} {doc['passed']}/{doc['total']} -> {out_path}", flush=True)
            return 0 if overall else 1
        finally:
            shutil.rmtree(self.work_dir, ignore_errors=True)


def verify_gate(path, *, mode, release_phase, sha="", allow_dirty=False):
    errs = []
    try:
        doc = E.load_strict(path)
    except (OSError, E.EvidenceError) as ex:
        return False, [f"load gate.json failed: {type(ex).__name__}: {ex}"]
    if type(doc) is not dict:
        return False, ["gate.json root is not object"]
    if doc.get("schema") != SCHEMA:
        errs.append(f"schema={doc.get('schema')!r} != {SCHEMA!r}")
    if doc.get("mode") != mode:
        errs.append(f"mode={doc.get('mode')!r} != {mode!r}")
    if doc.get("release_phase") != release_phase:
        errs.append(f"release_phase={doc.get('release_phase')!r} != {release_phase!r}")
    if sha and doc.get("commit") != sha:
        errs.append(f"commit={doc.get('commit')!r} != {sha!r}")
    if not allow_dirty and doc.get("git_dirty") is not False:
        errs.append(f"git_dirty={doc.get('git_dirty')!r} (require False)")
    if doc.get("ok") is not True:
        errs.append(f"ok={doc.get('ok')!r} != True")
    checks = doc.get("checks")
    if type(checks) is not dict:
        errs.append("missing checks object")
        return False, errs
    exp = expected_check_names(mode, release_phase)
    if sorted(checks.keys()) != sorted(exp):
        missing = sorted(set(exp) - set(checks.keys()))
        extra = sorted(set(checks.keys()) - set(exp))
        errs.append(f"check census mismatch missing={missing[:5]} extra={extra[:5]}")
    for k in exp:
        cv = checks.get(k)
        if type(cv) is not dict or cv.get("ok") is not True:
            errs.append(f"check {k} failed")
    passed = doc.get("passed")
    total = doc.get("total")
    if not (E.is_exact_int(passed) and E.is_exact_int(total) and passed == total == len(exp)):
        errs.append(f"counts passed={passed!r} total={total!r} != {len(exp)}")
    return len(errs) == 0, errs


def run_selftest():
    """24 tamper probes covering every scorer, parser, negative rule, and verify_gate branch fail-closed."""
    probes = []

    def probe(name, cond):
        probes.append((name, bool(cond)))

    # 1-4: sanitizer single-summary fail-closed probes
    probe("san_memcheck_clean", parse_sanitizer_log("memcheck", 0, "========= ERROR SUMMARY: 0 errors\n")["ok"] is True)
    probe("san_memcheck_nonzero", parse_sanitizer_log("memcheck", 0, "========= ERROR SUMMARY: 1 error\n")["ok"] is False)
    probe("san_memcheck_missing", parse_sanitizer_log("memcheck", 0, "no summary here\n")["ok"] is False)
    probe("san_memcheck_double_summary", parse_sanitizer_log("memcheck", 0, "ERROR SUMMARY: 0 errors\nERROR SUMMARY: 0 errors\n")["ok"] is False)
    probe("san_racecheck_clean", parse_sanitizer_log("racecheck", 0, "RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)\n")["ok"] is True)
    probe("san_racecheck_warn", parse_sanitizer_log("racecheck", 0, "RACECHECK SUMMARY: 1 hazard displayed (0 errors, 1 warning)\n")["ok"] is False)
    probe("san_rc_nonzero", parse_sanitizer_log("synccheck", 77, "ERROR SUMMARY: 0 errors\n")["ok"] is False)

    # 8-13: cubin WESTH zero-regression + KOMEN presence & spill probes
    good_res = {
        "total_kernels": 30, "m1pos_kernels": 30,
        "dia_count": 2, "nodia_count": 2, "memnl4_count": 2, "komen_dia_count": 2, "komen_nodia_count": 2,
        "dia_max_reg": 96, "nodia_max_reg": 94, "memnl4_max_reg": 96, "komen_dia_max_reg": 90, "komen_nodia_max_reg": 88,
        "spill_kernels": 0, "spills": [],
    }
    probe("cubin_sm61_clean", judge_cubin_arch("sm_61", 12, 0, "0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads", 0, good_res)["ok"] is True)
    bad_westh = dict(good_res, dia_max_reg=97)
    probe("cubin_westh_reg_regression", judge_cubin_arch("sm_61", 12, 0, "", 0, bad_westh)["ok"] is False)
    bad_komen = dict(good_res, komen_dia_count=0)
    probe("cubin_missing_komen_variant", judge_cubin_arch("sm_61", 12, 0, "", 0, bad_komen)["ok"] is False)
    probe("cubin_ptx_nonzero", judge_cubin_arch("sm_61", 12, 0, "", 1, good_res)["ok"] is False)
    probe("cubin_ptxas_spill", judge_cubin_arch("sm_61", 12, 0, "0 bytes stack frame, 4 bytes spill stores, 4 bytes spill loads", 0, good_res)["ok"] is False)
    probe("cubin_sm120_clean", judge_cubin_arch("sm_120", 12, 0, "", 0, dict(good_res, dia_max_reg=120, komen_dia_max_reg=118))["ok"] is True)

    # 14-18: witness & refusal judges
    good_rec = [{
        "type": "dispatch", "gpu_admitted": True, "advance_status": 0,
        "fp_profile": "strict", "binary": "validation", "admission": "gpu-implemented",
        "solve": {
            "slice": "m1pos", "backend": "cuda", "fp_profile": "strict", "test_hooks": ["mutant-swind3"],
            "counters": {"swind3": 100, "wcap_komen": 100, "emax_clamp": 0, "non_finite": 0, "nl_uncovered": 0, "sbot_dev_uncovered": 0},
        },
    }]
    probe("wit_valid", judge_admitted_run_record(good_rec, backend="cuda", mode="val", expected_dispatches=1, required_counters=("swind3", "wcap_komen"), required_hook="mutant-swind3")["ok"] is True)
    rel_hook_rec = [dict(good_rec[0], admission="gpu-validated", solve=dict(good_rec[0]["solve"], backend="cpu", test_hooks=["order-shuffled"]))]
    probe("wit_release_perm_hook_valid", judge_admitted_run_record(rel_hook_rec, backend="cpu", mode="release", expected_dispatches=1, required_counters=("swind3", "wcap_komen"), required_hook="order-shuffled")["ok"] is True)
    probe("wit_release_reject_val_bin_no_hook", judge_admitted_run_record(rel_hook_rec, backend="cpu", mode="release", expected_dispatches=1, required_counters=("swind3", "wcap_komen"))["ok"] is False)
    bad_slice = [dict(good_rec[0], solve=dict(good_rec[0]["solve"], slice="s2"))]
    probe("wit_reject_s2_fallback", judge_admitted_run_record(bad_slice, backend="cuda", mode="val", expected_dispatches=1, required_counters=("swind3",))["ok"] is False)
    bad_cnt = [dict(good_rec[0], solve=dict(good_rec[0]["solve"], counters=dict(good_rec[0]["solve"]["counters"], swind3=0)))]
    probe("wit_reject_zero_swind3", judge_admitted_run_record(bad_cnt, backend="cuda", mode="val", expected_dispatches=1, required_counters=("swind3",))["ok"] is False)
    bad_fault = [dict(good_rec[0], solve=dict(good_rec[0]["solve"], counters=dict(good_rec[0]["solve"]["counters"], non_finite=1)))]
    probe("wit_reject_nonfinite", judge_admitted_run_record(bad_fault, backend="cuda", mode="val", expected_dispatches=1, required_counters=("swind3",))["ok"] is False)

    ref_rec = [{"type": "dispatch", "gpu_admitted": False, "advance_status": -4, "fp_profile": "strict", "binary": "release", "admission": "gpu-validated", "reason": "wind.iwind=3 is gpu-implemented"}]
    probe("ref_valid", judge_refusal_run(ref_rec, norm_end_exists=False, outputs_present=[], print_text="SWAN_GPU dispatch failed", expected_dispatches=1, expected_substr="gpu-implemented", expected_fp_profile="strict", expected_binary="release", expected_admission="gpu-validated")["ok"] is True)
    probe("ref_reject_norm_end", judge_refusal_run(ref_rec, norm_end_exists=True, outputs_present=[], print_text="SWAN_GPU dispatch failed", expected_dispatches=1, expected_substr="gpu-implemented", expected_fp_profile="strict", expected_binary="release", expected_admission="gpu-validated")["ok"] is False)

    # 20-25: mutant_killed & verify_gate tamper probes (val, release/preflip, release/postflip)
    probe("mut_killed_ok", E.mutant_killed(0, 4, 2) is True)
    probe("mut_reject_crash", E.mutant_killed(1, 4, 4) is False)
    probe("mut_reject_zero_diff", E.mutant_killed(0, 4, 0) is False)
    ph, st = detect_release_phase(_CHECKOUT)
    probe("detect_release_phase_live", ph in ("preflip", "postflip") and len(st) == 2)

    td = tempfile.mkdtemp(prefix="swg_v24_komen_st_")
    try:
        for mode, phase in (("val", "preflip"), ("release", "preflip"), ("release", "postflip")):
            exp = expected_check_names(mode, phase)
            doc = {
                "schema": SCHEMA, "mode": mode, "release_phase": phase, "commit": "a" * 40,
                "git_dirty": False, "passed": len(exp), "total": len(exp), "ok": True,
                "checks": {k: {"ok": True} for k in exp},
            }
            gp = os.path.join(td, f"g_{mode}_{phase}.json")
            E.atomic_dump_json(doc, gp)
            ok, _ = verify_gate(gp, mode=mode, release_phase=phase, sha="a" * 40)
            probe(f"verify_clean_{mode}_{phase}", ok is True)
            # Tamper dirty=True
            doc_d = dict(doc, git_dirty=True)
            E.atomic_dump_json(doc_d, gp)
            ok_d, _ = verify_gate(gp, mode=mode, release_phase=phase, sha="a" * 40)
            probe(f"verify_reject_dirty_{mode}_{phase}", ok_d is False)
            # Tamper drop one check
            cks = dict(doc["checks"])
            cks.pop(exp[0])
            doc_m = dict(doc, checks=cks, passed=len(cks), total=len(cks))
            E.atomic_dump_json(doc_m, gp)
            ok_m, _ = verify_gate(gp, mode=mode, release_phase=phase, sha="a" * 40)
            probe(f"verify_reject_missing_check_{mode}_{phase}", ok_m is False)
    finally:
        shutil.rmtree(td, ignore_errors=True)

    failed = [n for n, ok in probes if not ok]
    print(f"[v24-komen-selftest] {'PASS' if not failed else 'FAIL'} {len(probes) - len(failed)}/{len(probes)} probes", flush=True)
    if failed:
        print(f"[v24-komen-selftest] failed: {failed}", file=sys.stderr, flush=True)
        return 1
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--verify-gate", default="")
    ap.add_argument("--root", default=_CHECKOUT)
    ap.add_argument("--build-cpu", default="")
    ap.add_argument("--build-cuda", default="")
    ap.add_argument("--oracle", default="")
    ap.add_argument("--oracle-attest", default="")
    ap.add_argument("--mode", choices=("val", "release"), default="val")
    ap.add_argument("--release-phase", choices=("auto", "preflip", "postflip"), default="auto")
    ap.add_argument("--out", default="")
    ap.add_argument("--label", default="v24-m1pos-komen")
    ap.add_argument("--cpus", default="2,3,8,9")
    ap.add_argument("--sha", default="")
    ap.add_argument("--allow-dirty", action="store_true")
    args = ap.parse_args()

    if args.selftest:
        return run_selftest()

    if args.verify_gate:
        if args.release_phase == "auto":
            phase, _ = detect_release_phase(os.path.abspath(args.root))
        else:
            phase = args.release_phase
        ok, errs = verify_gate(
            args.verify_gate, mode=args.mode, release_phase=phase, sha=args.sha, allow_dirty=args.allow_dirty,
        )
        print(f"[v24-komen-verify] {'PASS' if ok else 'FAIL'} {args.verify_gate} (mode={args.mode}, phase={phase})", flush=True)
        for e in errs:
            print(f"  - {e}", file=sys.stderr, flush=True)
        return 0 if ok else 1

    det_phase, feat_statuses = detect_release_phase(os.path.abspath(args.root))
    if args.release_phase == "auto":
        phase = det_phase
    else:
        phase = args.release_phase
        if args.mode == "release" and phase != det_phase:
            print(f"[v24-komen] FAIL --release-phase {phase} mismatches live features.yaml ({det_phase}: {feat_statuses})", file=sys.stderr)
            return 1

    if not (args.build_cpu and args.build_cuda and args.oracle and args.out):
        ap.error("--build-cpu, --build-cuda, --oracle, and --out are required")
    return GateRunner(args, phase, feat_statuses).run()


if __name__ == "__main__":
    sys.exit(main())
