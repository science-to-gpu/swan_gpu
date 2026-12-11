#!/usr/bin/env python3
"""Pre-registered gate for lane m1a-speed (r1 closure; ADR-0004 + ADR-0006 §§2, 3.4, 4.5, 5).

Modes:
  scripts/gate_m1a_speed.sh --fast [--out DIR] [--with-timing]
      Incremental author gate: all r1 Class-A #1..#8 + Item #9 checks, gate self-tests
      (fixture manifest, ptxas strict parser, selection scorer negative probes), B1-B4 debt
      closure, native ELF/nm/readelf/cuobjdump SASS mutant-free binary audit with positive
      controls, sm_61 + sm_120 zero-activemask PTX & cubin compile, strict ptxas zero-spill
      audit with full symbol inventory, test_speed_unit (CPU + CUDA), test_speed_faults
      (CPU + CUDA + debug MSC=31 16B SMEM canaries), V2 lockstep parity, gate_m1a_tmpl --fast,
      and disk hygiene.
  scripts/gate_m1a_speed.sh [--out DIR] [--control-rev 897d767]
      Full clean-checkout merge gate: everything above PLUS full scripts/gate_m1a_tmpl.sh
      (original gate_m1a across all 5 decks), official §4.5 paired selection with external
      monotonic full-process wall clock through final readback & exit (N=12 AB/BA, split OFF
      by default, selected default levels:hybrid:freq tested directly without graph rescue),
      opt-in A/B split ablation across harin_sordup/harin_bsbt/canairy_geom (strict+prod,
      all-slots CRC), multi-pair N=5 EmptyPointFn & static-core matrix, paired N=6 real-DSO
      (dlopen) timing, honest unscoreable DRAM Q accounting, dirty=False, and disk_check.sh.
"""
import argparse
import concurrent.futures
import copy
import datetime
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time


def env_req(name):
    v = os.environ.get(name, "")
    if not v:
        sys.exit(f"gate_m1a_speed.py: {name} is not set — run via scripts/gate_m1a_speed.sh")
    return v


DATA = env_req("SWG_DATA")
CPUS = env_req("SWG_CPUS")
ARCH_NUM = env_req("SWG_CUDA_ARCH")
ARCH = f"sm_{ARCH_NUM}"
MODERN_ARCH = "120"
NPROC = str(min(4, max(1, len([c for c in CPUS.split(",") if c.strip()]))))
PIN = ["nice", "-n", "19", "taskset", "-c", CPUS]
LANE = "m1a-speed"
FIXTURE_MANIFEST_SCHEMA = 3

EXPECTED_AB_SPLIT_KEYS = (
    "harin_sordup_strict_B1_levels_hybrid_freq",
    "harin_sordup_prod_B1_levels_hybrid_freq",
    "harin_sordup_strict_B8_levels_hybrid_freq",
    "harin_sordup_prod_B8_levels_hybrid_freq",
    "harin_sordup_strict_B8_queue_warp_freq",
    "harin_sordup_prod_B8_queue_warp_freq",
    "harin_bsbt_strict_B8_levels_hybrid_freq",
    "harin_bsbt_prod_B8_levels_hybrid_freq",
    "harin_bsbt_strict_B8_queue_warp_freq",
    "harin_bsbt_prod_B8_queue_warp_freq",
    "canairy_geom_strict_B1_levels_hybrid_freq",
    "canairy_geom_prod_B1_levels_hybrid_freq",
    "canairy_geom_strict_B8_queue_warp_freq",
    "canairy_geom_prod_B8_queue_warp_freq",
)

FORBIDDEN_REPLAY_SWITCHES = (
    "--mutant",
    "--corrupt-phase",
    "--corrupt-bin",
    "--corrupt-delta",
    "--corrupt-zero",
)

FORBIDDEN_RELEASE_SYMBOLS = (
    "SpillPhase",
    "PhaseSpillSink<",
    "corrupt_phase",
    "corrupt_bin",
    "corrupt_delta",
    "corrupt_zero",
)

FORBIDDEN_RELEASE_HOOK_STRINGS = (
    "SWG_ADMIT",
    "SWG_M1A_MUTANT",
    "SWG_TEST_SEAM",
)

# Roofline reference constants from m0-roof / ADR-0003 / ADR-0004 (uncertified rows stay unscoreable!)
ROOFLINE_REF = {
    "card": "GTX 1080 Ti (sm_61)",
    "deck": "m1a_harin_sordup (36x32, 19,447 wet active visits/it, 587 levels)",
    "L_ms": {"B1": 0.425, "B8": 3.399},
    "U_ms": {"B1": 1.526, "B8": 7.479},
    "m0_roof_pass2_L_ms": {"B1": 0.409, "B8": 3.265},
    "m0_roof_pass2_U_strict_ms": {"B1": 3.803, "B8": 13.810},
    "m0_roof_pass2_U_prod_ms": {"B1": 3.385, "B8": 12.526},
    "Q_comp_MB": {"B1": 143.57, "B8": 1148.57},
    "Q_witness_noL2_MB": {"B1": 230.36, "B8": 1842.87},
    "uncertified_rows_scoreable": False,
}


def shq(s):
    return shlex.quote(str(s))


def sh(cmd, env=None, timeout=3600, cwd=None):
    e = dict(os.environ)
    e["LC_ALL"] = "C"
    if env:
        for k, v in env.items():
            if v is None:
                e.pop(k, None)
            else:
                e[k] = v
    try:
        p = subprocess.run(cmd, env=e, cwd=cwd, timeout=timeout, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        return p.returncode, p.stdout.decode("utf-8", "replace")
    except subprocess.TimeoutExpired as x:
        return 124, f"TIMEOUT after {timeout}s: {(x.stdout or b'').decode('utf-8', 'replace')[-1500:]}"


def tail(s, n=600):
    return (s or "").strip()[-n:]


def load_json(path):
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:
        return None


def rm_tree(path):
    if path and os.path.exists(path):
        shutil.rmtree(path, ignore_errors=True)


def sha256_file(path):
    if not path or not os.path.isfile(path):
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(1 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def sha256_paths(paths):
    h = hashlib.sha256()
    for p in sorted(paths):
        if os.path.isfile(p):
            h.update(os.path.basename(p).encode("utf-8") + b"\0")
            h.update((sha256_file(p) or "").encode("ascii") + b"\n")
    return h.hexdigest()


class Gate:
    def __init__(self, root, out, fast):
        self.root = os.path.abspath(root)
        self.out = os.path.abspath(out)
        self.fast = bool(fast)
        self.work = os.path.join(self.out, "speed_fast_work" if fast else "speed_work")
        self.checks = {}
        self.mutants = {}
        self.numbers = {}
        self.info = {}
        self.t0 = time.monotonic()

    def p(self, *parts):
        return os.path.join(self.root, *parts)

    def w(self, *parts):
        return os.path.join(self.work, *parts)

    def check(self, name, ok, evidence=None):
        self.checks[name] = {"pass": bool(ok), "evidence": evidence}
        print(f"[gate-speed] {name:<68s} {'PASS' if ok else 'FAIL'}", flush=True)
        return bool(ok)

    def mutant(self, name, killed, evidence=None):
        self.mutants[name] = {"killed": bool(killed), "evidence": evidence}
        print(f"[gate-speed] mutant {name:<61s} {'KILLED' if killed else 'SURVIVED'}", flush=True)
        return bool(killed)

    def gpu_batch(self, tag, jobs, timeout=1800):
        d = self.w("gpu", tag)
        os.makedirs(d, exist_ok=True)
        lines = ["set -u", "export LC_ALL=C", f"cd {shq(self.root)}"]
        for name, argv, env in jobs:
            unset_parts = []
            set_parts = []
            for k, v in (env or {}).items():
                if v is None:
                    unset_parts.append(f"-u {shq(k)}")
                else:
                    set_parts.append(f"{k}={shq(v)}")
            env_prefix = ("env " + " ".join(unset_parts + set_parts) + " ") if (unset_parts or set_parts) else ""
            out_p = os.path.join(d, f"{name}.out")
            rc_p = os.path.join(d, f"{name}.rc")
            cmd_s = " ".join(shq(a) for a in argv)
            lines.append(f"( {env_prefix}{cmd_s} > {shq(out_p)} 2>&1; echo $? > {shq(rc_p)} )")
        script = os.path.join(d, "run.sh")
        with open(script, "w") as f:
            f.write("\n".join(lines) + "\n")
        rc, o = sh([self.p("scripts", "gpu_run.sh"), "--label", LANE, "--timeout", str(timeout), "--wait", "7200", "--", "bash", script],
                   timeout=timeout + 7400)
        res = {}
        for name, _, _ in jobs:
            rc_p = os.path.join(d, f"{name}.rc")
            out_p = os.path.join(d, f"{name}.out")
            try:
                jrc = int(open(rc_p).read().strip())
            except Exception:
                jrc = -1
            try:
                jout = open(out_p).read()
            except Exception:
                jout = ""
            res[name] = (jrc, jout)
        return rc, o, res


def ensure_external_symlink(g):
    ext_swan = g.p("external", "swan4151", "swan4151")
    if os.path.isdir(ext_swan):
        return True, "present"
    ext_path = g.p("external")
    if os.path.lexists(ext_path):
        return False, f"{ext_path} exists without swan4151/swan4151"
    rc, cdir = sh(["git", "-C", g.root, "rev-parse", "--git-common-dir"], timeout=30)
    if rc == 0 and cdir.strip():
        common = os.path.abspath(os.path.join(g.root, cdir.strip()))
        main_root = os.path.dirname(common)
        cand = os.path.join(main_root, "external")
        if os.path.isdir(os.path.join(cand, "swan4151", "swan4151")):
            os.symlink(cand, ext_path)
            return True, f"symlinked {ext_path} -> {cand}"
    return False, f"missing {ext_swan}"


def strip_c_comments(text):
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    text = re.sub(r"//[^\n]*", "", text)
    return text


def audit_zero_card_literals(g):
    files = [
        "src/core/lane.h",
        "src/core/executor_cuda.cuh",
        "src/core/device_caps.h",
        "src/phys/workspace.h",
        "src/phys/conv_reduce.h",
        "src/phys/transport_point.h",
        "src/phys/transport_prep.h",
        "src/phys/transport_intgrl.h",
        "src/phys/transport_action.h",
        "src/phys/transport_solpre.h",
        "src/phys/transport_solmat.h",
        "src/phys/transport_rescale.h",
    ]
    bad_pats = (r"\b49152\b", r"\b101376\b", r"\b99\s*\*\s*1024\b", r"\bsm_61\b", r"\bsm_120\b")
    hits = {}
    for rel in files:
        p = g.p(rel)
        if not os.path.exists(p):
            continue
        code = strip_c_comments(open(p).read())
        f_hits = [pat for pat in bad_pats if re.search(pat, code)]
        if f_hits:
            hits[rel] = f_hits
    g.check("portability.zero_hardcoded_card_literals_in_device_headers", len(hits) == 0,
            {"files_checked": len(files), "violations": hits})


# =============================================================================
# Strict ptxas -v parser & full symbol-inventory validator (Class A #8)
# =============================================================================
def parse_ptxas_verbose(stderr_text):
    """Strict parser: defaults all fields to None so unparsed lines NEVER silently pass as 0."""
    entries = {}
    cur = None
    for line in (stderr_text or "").splitlines():
        m = re.search(r"Compiling entry function '([^']+)' for '([^']+)'", line)
        if m:
            cur = m.group(1)
            entries[cur] = {
                "arch": m.group(2),
                "regs": None,
                "stack_bytes": None,
                "spill_stores": None,
                "spill_loads": None,
                "smem_bytes": 0,
            }
            continue
        if cur is None:
            continue
        m = re.search(r"Used (\d+) registers", line)
        if m:
            entries[cur]["regs"] = int(m.group(1))
        m = re.search(r"(\d+) bytes smem", line)
        if m:
            entries[cur]["smem_bytes"] = int(m.group(1))
        m = re.search(r"(\d+) bytes stack frame,\s*(\d+) bytes spill stores,\s*(\d+) bytes spill loads", line)
        if m:
            entries[cur]["stack_bytes"] = int(m.group(1))
            entries[cur]["spill_stores"] = int(m.group(2))
            entries[cur]["spill_loads"] = int(m.group(3))
    return entries


def expected_fast_kernel_specs(profile):
    """Exact 40-symbol fast-kernel inventory for texec_cuda.cu under strict or prod profile:
      - 2  t_split_a_sintgrl_kernel (DirFast, FreqFast)
      - 4  conv_cuda::insac_*
      - 6  conv_cuda::swstpc_*
      - 4  conv_cuda::moments_*
      - 24 cuda_exec::{coop,level,queue}_kernel<TransportPointFn<DirFast|FreqFast, Profile, NoSpill, SharedGroup, true, false|true>, TViews, WarpLane|BlockLane>
    """
    if profile == "strict":
        ptag = "13StrictProfile"
    elif profile == "prod":
        ptag = "11ProdProfile"
    else:
        raise ValueError(f"unknown profile: {profile}")

    specs = [
        ("split_a:DirFast", "split_a",
         rf"^_ZN3swg.*24t_split_a_sintgrl_kernelINS_7DirFastENS_{ptag}EEEvNS_6TViewsEPKii$"),
        ("split_a:FreqFast", "split_a",
         rf"^_ZN3swg.*24t_split_a_sintgrl_kernelINS_8FreqFastENS_{ptag}EEEvNS_6TViewsEPKii$"),
        ("conv_insac:direct:DirFast", "conv_insac",
         r"^_ZN3swg4phys9conv_cuda19insac_direct_kernelINS_7DirFastEEEvPKfS5_PKhPfiiiiNS0_10ConvParamsE$"),
        ("conv_insac:direct:FreqFast", "conv_insac",
         r"^_ZN3swg4phys9conv_cuda19insac_direct_kernelINS_8FreqFastEEEvPKfS5_PKhPfiiiiNS0_10ConvParamsE$"),
        ("conv_insac:dir_smem", "conv_insac",
         r"^_ZN3swg4phys9conv_cuda21insac_dir_smem_kernelEPKfS3_PKhPfiiiiNS0_10ConvParamsE$"),
        ("conv_insac:freq_smem", "conv_insac",
         r"^_ZN3swg4phys9conv_cuda22insac_freq_smem_kernelEPKfS3_PKhPfiiiiiiNS0_10ConvParamsE$"),
        ("conv_swstpc:direct:DirFast", "conv_swstpc",
         r"^_ZN3swg4phys9conv_cuda20swstpc_direct_kernelINS_7DirFastEEEvPKfS5_PKhPKiiPfPNS0_15ConvCaseSummaryEiiiNS0_10ConvParamsE$"),
        ("conv_swstpc:direct:FreqFast", "conv_swstpc",
         r"^_ZN3swg4phys9conv_cuda20swstpc_direct_kernelINS_8FreqFastEEEvPKfS5_PKhPKiiPfPNS0_15ConvCaseSummaryEiiiNS0_10ConvParamsE$"),
        ("conv_swstpc:dir_smem", "conv_swstpc",
         r"^_ZN3swg4phys9conv_cuda22swstpc_dir_smem_kernelEPKfS3_PKhPKiiPfPNS0_15ConvCaseSummaryEiiiNS0_10ConvParamsE$"),
        ("conv_swstpc:freq_smem", "conv_swstpc",
         r"^_ZN3swg4phys9conv_cuda23swstpc_freq_smem_kernelEPKfS3_PKhPKiiPfPNS0_15ConvCaseSummaryEiiiiiNS0_10ConvParamsE$"),
        ("conv_swstpc:finalize", "conv_swstpc",
         r"^_ZN3swg4phys9conv_cuda22swstpc_finalize_kernelEPNS0_15ConvCaseSummaryEPNS_9CaseStateEPKiiNS0_10ConvParamsEii$"),
        ("conv_swstpc:reset", "conv_swstpc",
         r"^_ZN3swg4phys9conv_cuda29swstpc_reset_summaries_kernelEPNS0_15ConvCaseSummaryEPKii$"),
        ("conv_moments:direct:DirFast", "conv_moments",
         r"^_ZN3swg4phys9conv_cuda21moments_direct_kernelINS_7DirFastEEEvPKfS5_Pflii$"),
        ("conv_moments:direct:FreqFast", "conv_moments",
         r"^_ZN3swg4phys9conv_cuda21moments_direct_kernelINS_8FreqFastEEEvPKfS5_Pflii$"),
        ("conv_moments:dir_smem", "conv_moments",
         r"^_ZN3swg4phys9conv_cuda23moments_dir_smem_kernelEPKfS3_Pflii$"),
        ("conv_moments:freq_smem", "conv_moments",
         r"^_ZN3swg4phys9conv_cuda24moments_freq_smem_kernelEPKfS3_Pfliiii$"),
    ]
    for ex_lbl, ex_tok, ex_tail in (
        ("coop", "11coop_kernel", "EEvT0_PKiSD_SD_iiiif"),
        ("level", "12level_kernel", "EEvT0_PKiSD_iiiiif"),
        ("queue", "12queue_kernel", "EEvT0_PKiSD_NS_8RqSharedEiPyiif"),
    ):
        for lay_lbl, lay_tok in (("DirFast", "7DirFast"), ("FreqFast", "8FreqFast")):
            for sp_lbl, sp_tok, grp in (("unsplit", "Lb0E", "smem_unsplit"), ("split_b", "Lb1E", "smem_split_b")):
                for ln_lbl, ln_tok in (("WarpLane", "8WarpLane"), ("BlockLane", "9BlockLane")):
                    pat = (
                        rf"^_ZN3swg9cuda_exec{ex_tok}INS_4phys16TransportPointFn"
                        rf"INS_{lay_tok}ENS_{ptag}ENS_7NoSpillENS_11SharedGroupELb1E{sp_tok}E"
                        rf"ENS_6TViewsENS_{ln_tok}E{ex_tail}$"
                    )
                    specs.append((f"{grp}:{ex_lbl}:{lay_lbl}:{ln_lbl}", grp, pat))
    return specs


def validate_ptxas_entries(entries, expected_arch=None, expected_profile="strict"):
    """Validate non-empty parsed entries, zero None fields, exact 40-symbol 1-to-1 fast kernel inventory
    keyed by FULL unique mangled symbols (NO sym[-85:] truncation!), and zero spills/stack."""
    errors = []
    if not entries:
        return False, {"errors": ["zero_parsed_entries"], "fast_kernels": 0, "expected_fast_kernels": 40,
                       "spills": {}, "regs_summary": {}}
    specs = expected_fast_kernel_specs(expected_profile)
    found_groups = {
        "split_a": 0,
        "conv_insac": 0,
        "conv_swstpc": 0,
        "conv_moments": 0,
        "smem_unsplit": 0,
        "smem_split_b": 0,
    }
    bad_spills = {}
    unparsed = {}
    regs_summary = {}
    all_syms = list(entries.keys())

    # First check arch and field completeness on EVERY parsed symbol (full symbol key!)
    for sym, v in entries.items():
        if expected_arch and v.get("arch") != expected_arch:
            errors.append(f"arch_mismatch:{sym}:{v.get('arch')}!={expected_arch}")
        missing = [k for k in ("regs", "stack_bytes", "spill_stores", "spill_loads") if v.get(k) is None]
        if missing:
            unparsed[sym] = missing

    # Match EVERY expected fast kernel symbol 1-to-1 against full mangled symbol keys
    matched_syms = set()
    missing_specs = []
    for label, grp, pat in specs:
        rx = re.compile(pat)
        hits = [s for s in all_syms if rx.search(s)]
        if len(hits) != 1:
            missing_specs.append(f"{label}(hits={len(hits)})")
            errors.append(f"expected_symbol_{'missing' if len(hits) == 0 else 'ambiguous'}:{label}:{len(hits)}")
            continue
        sym = hits[0]
        matched_syms.add(sym)
        found_groups[grp] += 1
        if sym in unparsed:
            continue
        v = entries[sym]
        regs_summary[sym] = {
            "label": label,
            "regs": v["regs"],
            "stack": v["stack_bytes"],
            "spill_st": v["spill_stores"],
            "spill_ld": v["spill_loads"],
        }
        if v["spill_stores"] != 0 or v["spill_loads"] != 0 or v["stack_bytes"] != 0:
            bad_spills[sym] = regs_summary[sym]

    # Also catch any extra fast-path symbol that appeared outside the registered 40-symbol inventory
    extra_fast = []
    for sym, v in entries.items():
        if sym in matched_syms or sym in unparsed:
            continue
        if ("t_split_a_sintgrl_kernel" in sym) or ("conv_cuda" in sym) or ("SharedGroupELb1E" in sym):
            extra_fast.append(sym)
            if v["spill_stores"] != 0 or v["spill_loads"] != 0 or v["stack_bytes"] != 0:
                bad_spills[sym] = {
                    "label": "unexpected_extra_fast",
                    "regs": v["regs"],
                    "stack": v["stack_bytes"],
                    "spill_st": v["spill_stores"],
                    "spill_ld": v["spill_loads"],
                }
    if extra_fast:
        errors.append(f"unexpected_extra_fast_symbols:{len(extra_fast)}")
    if unparsed:
        errors.append(f"unparsed_fields:{len(unparsed)}")
    if len(regs_summary) != len(specs):
        errors.append(f"fast_kernel_count_mismatch:{len(regs_summary)}!={len(specs)}")
    if bad_spills:
        errors.append(f"nonzero_spills:{len(bad_spills)}")

    ok = len(errors) == 0
    return ok, {
        "errors": errors,
        "groups": found_groups,
        "expected_fast_kernels": len(specs),
        "fast_kernels": len(regs_summary),
        "missing_specs": missing_specs,
        "extra_fast": extra_fast,
        "unparsed": unparsed,
        "spills": bad_spills,
        "regs_summary": regs_summary,
    }


def self_test_ptxas_parser(g):
    """Negative self-tests proving parse_ptxas_verbose + validate_ptxas_entries enforce exact 40-symbol
    full-symbol inventory (zero collisions) and reject empty, missing-props, nonzero-spill, and 1-deleted-symbol logs."""
    ok1, _ = validate_ptxas_entries(parse_ptxas_verbose(""), "sm_61", "strict")
    missing_props = (
        "ptxas info    : Compiling entry function '_ZN3swg4phys9conv_cuda22swstpc_finalize_kernelEPNS0_15ConvCaseSummaryEPNS_9CaseStateEPKiiNS0_10ConvParamsEii' for 'sm_61'\n"
        "ptxas info    : Used 48 registers, 320 bytes cmem[0]\n"
    )
    ok2, ev2 = validate_ptxas_entries(parse_ptxas_verbose(missing_props), "sm_61", "strict")

    # Build a complete 40-symbol synthetic strict log using exact real mangled symbols (no collisions!)
    synth_syms = []
    for label, _, pat in expected_fast_kernel_specs("strict"):
        s = pat.lstrip("^").rstrip("$").replace(".*", "46_GLOBAL__N__synthetic_texec_cuda_cu_00000000")
        synth_syms.append((label, s))
    synthetic_good_lines = [
        f"ptxas info    : Compiling entry function '{s}' for 'sm_61'\n"
        f"ptxas info    : Function properties for {s}\n"
        f"    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads\n"
        f"ptxas info    : Used 48 registers, 320 bytes cmem[0]\n"
        for _, s in synth_syms
    ]
    full_good = "".join(synthetic_good_lines)
    parsed_good = parse_ptxas_verbose(full_good)
    ok_pos, ev_pos = validate_ptxas_entries(parsed_good, "sm_61", "strict")
    spilled = full_good.replace("0 bytes spill stores", "4 bytes spill stores", 1)
    ok3, _ = validate_ptxas_entries(parse_ptxas_verbose(spilled), "sm_61", "strict")
    # Delete ONE single SMEM level_kernel symbol -> MUST FAIL even though 39/40 remain!
    drop_target = next(s for lbl, s in synth_syms if lbl == "smem_split_b:level:FreqFast:BlockLane")
    dropped_ents = {k: v for k, v in parsed_good.items() if k != drop_target}
    ok4, ev4 = validate_ptxas_entries(dropped_ents, "sm_61", "strict")

    all_ok = (not ok1) and (not ok2) and bool(ev2.get("unparsed")) and ok_pos and (ev_pos.get("fast_kernels") == 40) and (not ok3) and (not ok4)
    g.check("gate_self_test.ptxas_strict_parser_and_inventory_probes", all_ok, {
        "empty_rejected": not ok1,
        "missing_props_rejected": (not ok2) and bool(ev2.get("unparsed")),
        "positive_40_symbols_accepted": ok_pos and ev_pos.get("fast_kernels") == 40,
        "spill_rejected": not ok3,
        "single_kernel_deletion_rejected": not ok4,
        "deleted_probe_errors": ev4.get("errors"),
    })


def audit_b1_ptx_and_ptxas_spills(g):
    """B1: verify 0 activemask.b32 in sm_61 + sm_120 PTX, clean sm_120 cubin compile, and strict 0-spill audit."""
    am_ev = {}
    am_ok = True
    ptxas_ev = {}
    spill_ok = True
    cubin120_ok = True
    cubin120_ev = {}

    with tempfile.TemporaryDirectory() as td:
        jobs = []
        for src in ("src/point/texec_cuda.cu", "src/backend/backend_cuda.cu"):
            for arch in (ARCH_NUM, MODERN_ARCH):
                out_p = os.path.join(td, f"{os.path.basename(src)}_{arch}.ptx")
                cmd = PIN + ["nvcc", "--ptx", "-std=c++17", "-O3", f"-arch=compute_{arch}",
                             "-DSWG_ENABLE_CUDA=1", f"-I{g.p('src')}", "--fmad=false", g.p(src), "-o", out_p]
                jobs.append(("ptx", f"{os.path.basename(src)}:sm_{arch}", arch, out_p, cmd))
        for prof, flags in (
            ("strict", ["--fmad=false"]),
            ("prod", ["--fmad=true", "-DSWG_FP_PROFILE_PROD=1", "-DSWG_MATH_PROD=1"]),
        ):
            for arch in (ARCH_NUM, MODERN_ARCH):
                out_c = os.path.join(td, f"texec_{prof}_{arch}.cubin")
                cmd = PIN + ["nvcc", "--cubin", "-std=c++17", "-O3", f"-arch=sm_{arch}",
                             "-DSWG_ENABLE_CUDA=1", f"-I{g.p('src')}", "-Xptxas=-v", *flags,
                             g.p("src/point/texec_cuda.cu"), "-o", out_c]
                jobs.append(("cubin", f"{prof}:sm_{arch}", arch, out_c, cmd))

        with concurrent.futures.ThreadPoolExecutor(max_workers=int(NPROC)) as pool:
            futs = [(kind, tag, arch, outp, pool.submit(sh, cmd, None, 360, g.root)) for kind, tag, arch, outp, cmd in jobs]
            for kind, tag, arch, outp, fut in futs:
                rc, o = fut.result()
                if kind == "ptx":
                    if rc != 0:
                        am_ok = False
                        am_ev[tag] = {"rc": rc, "err": tail(o, 300)}
                        continue
                    txt = open(outp).read()
                    hits = len(re.findall(r"\bactivemask\b", txt))
                    am_ev[tag] = {"activemask_count": hits}
                    am_ok = am_ok and (hits == 0)
                else:
                    if rc != 0:
                        if arch == MODERN_ARCH:
                            cubin120_ok = False
                            cubin120_ev[tag] = tail(o, 300)
                        spill_ok = False
                        ptxas_ev[tag] = {"rc": rc, "err": tail(o, 300)}
                        continue
                    ents = parse_ptxas_verbose(o)
                    prof_tag = tag.split(":", 1)[0]
                    v_ok, v_ev = validate_ptxas_entries(ents, expected_arch=f"sm_{arch}", expected_profile=prof_tag)
                    # Live fail-first negative probe: delete 1 real fast SMEM kernel from this live ptxas log -> MUST FAIL!
                    del_probe_rejected = False
                    if v_ok and v_ev.get("regs_summary"):
                        drop_sym = next(
                            (s for s, meta in v_ev["regs_summary"].items() if meta.get("label") == "smem_split_b:level:FreqFast:BlockLane"),
                            next(iter(v_ev["regs_summary"].keys())),
                        )
                        sub_ents = {k: val for k, val in ents.items() if k != drop_sym}
                        sub_ok, _ = validate_ptxas_entries(sub_ents, expected_arch=f"sm_{arch}", expected_profile=prof_tag)
                        del_probe_rejected = (not sub_ok)
                    v_ev["live_1kernel_deletion_rejected"] = del_probe_rejected
                    if arch == MODERN_ARCH:
                        cubin120_ev[tag] = {"cubin_bytes": os.path.getsize(outp), "entries": len(ents), "valid": v_ok}
                        cubin120_ok = cubin120_ok and v_ok and os.path.getsize(outp) > 0
                    ptxas_ev[tag] = v_ev
                    if not (v_ok and del_probe_rejected):
                        spill_ok = False

    g.check(f"B1.ptx_zero_activemask_sm_{ARCH_NUM}_and_sm_{MODERN_ARCH}", am_ok, am_ev)
    g.check(f"B1.sm_{MODERN_ARCH}_cubin_clean_compile_strict_and_prod", cubin120_ok, cubin120_ev)
    g.check("ptxas.strict_inventory_zero_spills_and_zero_stack_sm61_and_sm120", spill_ok,
            {k: {"errors": v.get("errors"), "groups": v.get("groups"),
                 "fast_kernels": v.get("fast_kernels"), "expected_fast_kernels": v.get("expected_fast_kernels"),
                 "live_1kernel_deletion_rejected": v.get("live_1kernel_deletion_rejected"),
                 "spills": v.get("spills")} for k, v in ptxas_ev.items()})
    g.numbers["ptxas_speed"] = ptxas_ev


# =============================================================================
# Native ELF / nm / readelf / cuobjdump SASS mutant-free binary audit (Class A #6)
# =============================================================================
def inspect_binary_mutants(path):
    """Inspect one ELF binary with raw strings, nm -C, readelf -Ws, and cuobjdump --dump-sass."""
    if not os.path.exists(path):
        return {"exists": False}
    blob = open(path, "rb").read()
    cli_cnts = {sw: blob.count(sw.encode()) for sw in FORBIDDEN_REPLAY_SWITCHES}
    hook_cnts = {hs: blob.count(hs.encode()) for hs in FORBIDDEN_RELEASE_HOOK_STRINGS}

    rc_nm, out_nm = sh(["nm", "-C", path], timeout=60)
    rc_re, out_re = sh(["readelf", "-Ws", path], timeout=60)
    sym_text = (out_nm if rc_nm == 0 else "") + "\n" + (out_re if rc_re == 0 else "")
    sym_hits = {s: sym_text.count(s) for s in FORBIDDEN_RELEASE_SYMBOLS}

    rc_sass, out_sass = sh(["cuobjdump", "--dump-sass", path], timeout=120)
    sass_lines = len(out_sass.splitlines()) if rc_sass == 0 else 0
    # kMutBsbtCoef compiles float(1.0000002384185791) = 0x3f800002 into device SASS!
    # cuobjdump prints immediate/constant floats either as 0x3f800002 or 1.0000002384185791016 (FMUL ... 1.0000002384185791)
    sass_bsbt_mut_hits = len(re.findall(r"(?:0x3f800002|1\.000000238418579)", out_sass, flags=re.I)) if rc_sass == 0 else -1
    # Also verify no SpillPhase mangled kernel/symbol inside cubin SASS
    sass_spill_phase_hits = out_sass.count("SpillPhase") if rc_sass == 0 else -1

    return {
        "exists": True,
        "cli_counts": cli_cnts,
        "cli_total": sum(cli_cnts.values()),
        "hook_counts": hook_cnts,
        "hook_total": sum(hook_cnts.values()),
        "sym_hits": sym_hits,
        "sym_total": sum(sym_hits.values()),
        "sass_rc": rc_sass,
        "sass_lines": sass_lines,
        "sass_bsbt_mut_hits": sass_bsbt_mut_hits,
        "sass_spill_phase_hits": sass_spill_phase_hits,
    }


def audit_b4_and_classA6_release_binaries(g, build_cuda):
    """Class A #6 + B4: native ELF + nm + readelf + cuobjdump SASS mutant-free audit WITH positive controls."""
    release_bins = [
        ("swg-replay", os.path.join(build_cuda, "swg-replay")),
        ("swg-replay-prod", os.path.join(build_cuda, "swg-replay-prod")),
        ("libswg_host.so", os.path.join(build_cuda, "libswg_host.so")),
        ("libswg_host_prod.so", os.path.join(build_cuda, "libswg_host_prod.so")),
    ]
    rel_ev = {}
    rel_ok = True
    for label, path in release_bins:
        info = inspect_binary_mutants(path)
        rel_ev[label] = info
        clean = (
            info.get("exists")
            and info.get("cli_total") == 0
            and info.get("hook_total") == 0
            and info.get("sym_total") == 0
            and info.get("sass_rc") == 0
            and info.get("sass_lines", 0) > 100
            and info.get("sass_bsbt_mut_hits") == 0
            and info.get("sass_spill_phase_hits") == 0
        )
        rel_ok = rel_ok and clean

    # Positive controls proving our binary/ELF/SASS scanner ACTUALLY catches compiled-in mutants!
    val_dso = inspect_binary_mutants(os.path.join(build_cuda, "val", "libswg_host.so"))
    val_replay = inspect_binary_mutants(os.path.join(build_cuda, "swg-replay-val"))
    pos_ctrl_ok = (
        val_dso.get("exists")
        and val_dso.get("hook_total", 0) > 0
        and val_dso.get("sass_rc") == 0
        and val_dso.get("sass_bsbt_mut_hits", 0) > 0
        and val_replay.get("exists")
        and val_replay.get("cli_total", 0) >= len(FORBIDDEN_REPLAY_SWITCHES)
        and val_replay.get("sym_total", 0) > 0
    )

    # CLI exit-2 refusal on swg-replay & swg-replay-prod
    cli_ok = True
    cli_ev = {}
    for label in ("swg-replay", "swg-replay-prod"):
        bpath = os.path.join(build_cuda, label)
        cli_ev[label] = {}
        for sw in FORBIDDEN_REPLAY_SWITCHES:
            rc, o = sh([bpath, sw], timeout=15)
            cli_ev[label][sw] = {"rc": rc, "out": tail(o, 120)}
            if rc != 2:
                cli_ok = False

    # Installed runtime tree audit: inspect installed libswg_host.so, libswg_host_prod.so, swg-replay
    # and assert swg-replay-val / val/ are NOT installed!
    inst_dir = g.w("b4_install_check")
    rm_tree(inst_dir)
    rc_i, o_i = sh(PIN + [g.p("scripts", "install_runtime.sh"), build_cuda, inst_dir], timeout=120, cwd=g.root)
    inst_ev = {"rc": rc_i}
    inst_ok = (rc_i == 0
               and not os.path.exists(os.path.join(inst_dir, "bin", "swg-replay-val"))
               and not os.path.exists(os.path.join(inst_dir, "val"))
               and os.path.exists(os.path.join(inst_dir, "bin", "swg-replay"))
               and os.path.exists(os.path.join(inst_dir, "lib", "libswg_host.so"))
               and os.path.exists(os.path.join(inst_dir, "lib", "libswg_host_prod.so")))
    if inst_ok:
        for lbl, relp in (("inst:swg-replay", "bin/swg-replay"),
                          ("inst:libswg_host.so", "lib/libswg_host.so"),
                          ("inst:libswg_host_prod.so", "lib/libswg_host_prod.so")):
            ii = inspect_binary_mutants(os.path.join(inst_dir, relp))
            inst_ev[lbl] = {"cli": ii.get("cli_total"), "hook": ii.get("hook_total"), "sym": ii.get("sym_total"),
                            "sass_bsbt": ii.get("sass_bsbt_mut_hits"), "sass_spill": ii.get("sass_spill_phase_hits")}
            inst_ok = inst_ok and (ii.get("cli_total") == 0 and ii.get("hook_total") == 0 and ii.get("sym_total") == 0
                                   and ii.get("sass_bsbt_mut_hits") == 0 and ii.get("sass_spill_phase_hits") == 0)
    rm_tree(inst_dir)

    ok = rel_ok and pos_ctrl_ok and cli_ok and inst_ok
    g.check("B4_ClassA6.release_dsos_and_replay_mutant_free_elf_sass_and_pos_ctrl", ok, {
        "release_binaries": rel_ev,
        "positive_controls": {
            "ok": pos_ctrl_ok,
            "val_dso_hook_total": val_dso.get("hook_total"),
            "val_dso_sass_bsbt_mut_hits": val_dso.get("sass_bsbt_mut_hits"),
            "val_replay_cli_total": val_replay.get("cli_total"),
            "val_replay_sym_total": val_replay.get("sym_total"),
        },
        "cli_refusal": cli_ev,
        "install_tree": inst_ev,
    })
    g.mutant("B4_release_swg_replay_refuses_fault_switches", cli_ok and rel_ok and pos_ctrl_ok,
             {"strict_rcs": {k: v["rc"] for k, v in cli_ev.get("swg-replay", {}).items()},
              "prod_rcs": {k: v["rc"] for k, v in cli_ev.get("swg-replay-prod", {}).items()},
              "pos_ctrl_sass_bsbt_hits": val_dso.get("sass_bsbt_mut_hits")})


# =============================================================================
# Verified SHA-256 fixture identity manifests + self-test (Class A #8)
# =============================================================================
def compute_fixture_identity(root, deck, oracle_ser, oracle_inst, swangpu_val, commit):
    """Hash ALL real fixture inputs: cmake/oracle_pin.txt, oracle/SHA256SUMS, tests/m1a scripts,
    tests/cases/<deck>/case.json, tests/cases/<deck>/<deck_file>, and EVERY inputs[*].src file.
    Fails closed (deck_inputs_sha256=None) if ANY required file is missing or unreadable!"""
    req_rel = [
        "cmake/oracle_pin.txt",
        "oracle/SHA256SUMS",
        "tests/m1a/mkcases.py",
        "tests/m1a/mkfixtures.sh",
        "tests/m1a/run_host.sh",
        f"tests/cases/{deck}/case.json",
    ]
    case_json_p = os.path.join(root, "tests", "cases", deck, "case.json")
    cj = load_json(case_json_p)
    deck_inputs_sha = None
    files_hashed = 0
    if isinstance(cj, dict) and isinstance(cj.get("deck"), str) and cj["deck"].strip():
        req_rel.append(f"tests/cases/{deck}/{cj['deck'].strip()}")
        inps = cj.get("inputs")
        if isinstance(inps, list):
            for entry in inps:
                if isinstance(entry, dict) and isinstance(entry.get("src"), str) and entry["src"].strip():
                    req_rel.append(entry["src"].strip())
                else:
                    req_rel.append("__INVALID_INPUT_SPEC__")
            h = hashlib.sha256()
            all_present = True
            for rel in sorted(set(req_rel)):
                full_p = os.path.join(root, rel)
                if not os.path.isfile(full_p):
                    all_present = False
                    break
                fsha = sha256_file(full_p)
                if not fsha:
                    all_present = False
                    break
                h.update(rel.encode("utf-8") + b"\0" + fsha.encode("ascii") + b"\n")
                files_hashed += 1
            if all_present and files_hashed >= len(set(req_rel)):
                deck_inputs_sha = h.hexdigest()

    return {
        "schema_version": FIXTURE_MANIFEST_SCHEMA,
        "deck": deck,
        "commit": commit,
        "deck_input_files_hashed": files_hashed,
        "deck_inputs_sha256": deck_inputs_sha,
        "oracle_serial_sha256": sha256_file(oracle_ser),
        "oracle_inst_sha256": sha256_file(oracle_inst),
        "swangpu_val_sha256": sha256_file(swangpu_val),
    }


def verify_fixture_manifest(artifact_path, manifest_path, expected_identity, verify_cmd=None):
    """Return (ok, reason) — fails closed on empty file, missing/corrupt manifest, stale hash, or failed verify_cmd."""
    if not os.path.isfile(artifact_path):
        return False, "missing_artifact"
    sz = os.path.getsize(artifact_path)
    if sz <= 0:
        return False, "empty_artifact"
    m = load_json(manifest_path)
    if not isinstance(m, dict):
        return False, "missing_or_invalid_manifest"
    for k, exp_v in expected_identity.items():
        if exp_v is None or m.get(k) != exp_v:
            return False, f"manifest_mismatch:{k}"
    if m.get("artifact_size") != sz:
        return False, "artifact_size_mismatch"
    actual_sha = sha256_file(artifact_path)
    if not actual_sha or m.get("artifact_sha256") != actual_sha:
        return False, "artifact_sha256_mismatch"
    if verify_cmd:
        rc, o = sh(verify_cmd + [artifact_path], timeout=60)
        if rc != 0:
            return False, f"verify_cmd_rc={rc}:{tail(o, 120)}"
    return True, "verified"


def write_fixture_manifest(artifact_path, manifest_path, identity):
    m = dict(identity)
    m["artifact_size"] = os.path.getsize(artifact_path)
    m["artifact_sha256"] = sha256_file(artifact_path)
    with open(manifest_path, "w") as f:
        json.dump(m, f, indent=2)
    return m


def self_test_fixture_manifest(g):
    """Negative self-test proving verify_fixture_manifest + compute_fixture_identity reject empty,
    unmanifested, stale-commit, tampered-artifact, mutated INPUT.swn/case.json (SET LEVEL 0.30->0.80),
    and missing cmake/oracle_pin.txt."""
    with tempfile.TemporaryDirectory() as td:
        art = os.path.join(td, "dummy.swgc")
        man = os.path.join(td, "dummy.manifest.json")
        fake_bin = os.path.join(td, "fake_bin")
        with open(fake_bin, "wb") as f:
            f.write(b"FAKE_ORACLE_BIN_CONTENT")

        # Stage a realistic repo mirror for m1a_harin_sordup with real case.json, INPUT.swn, oracle_pin.txt, and inputs
        repo = os.path.join(td, "repo")
        deck = "m1a_harin_sordup"
        cj_src = load_json(g.p("tests", "cases", deck, "case.json")) or {}
        rel_files = [
            "cmake/oracle_pin.txt",
            "oracle/SHA256SUMS",
            "tests/m1a/mkcases.py",
            "tests/m1a/mkfixtures.sh",
            "tests/m1a/run_host.sh",
            f"tests/cases/{deck}/case.json",
            f"tests/cases/{deck}/{cj_src.get('deck', 'INPUT.swn')}",
        ] + [inp["src"] for inp in cj_src.get("inputs", []) if isinstance(inp, dict) and inp.get("src")]
        for rel in rel_files:
            src_p = g.p(rel)
            dst_p = os.path.join(repo, rel)
            os.makedirs(os.path.dirname(dst_p), exist_ok=True)
            shutil.copy2(src_p, dst_p)

        ident = compute_fixture_identity(repo, deck, fake_bin, fake_bin, fake_bin, "abc123")
        ident_has_real_hash = bool(ident.get("deck_inputs_sha256")) and int(ident.get("deck_input_files_hashed", 0)) >= 9

        # 1. Empty dummy file (touch) -> rejected!
        open(art, "wb").close()
        ok_empty, r_empty = verify_fixture_manifest(art, man, ident)
        # 2. Non-empty file without manifest -> rejected!
        with open(art, "wb") as f:
            f.write(b"SWGC_DUMMY_PAYLOAD")
        ok_noman, r_noman = verify_fixture_manifest(art, man, ident)
        # 3. Valid manifest -> accepted!
        write_fixture_manifest(art, man, ident)
        ok_good, r_good = verify_fixture_manifest(art, man, ident)
        # 4. Stale commit / oracle hash -> rejected!
        stale_ident = dict(ident)
        stale_ident["commit"] = "def456"
        ok_stale, r_stale = verify_fixture_manifest(art, man, stale_ident)
        # 5. Tampered artifact bytes -> rejected!
        with open(art, "wb") as f:
            f.write(b"SWGC_TAMPERED_BYTE")
        ok_tamp, r_tamp = verify_fixture_manifest(art, man, ident)
        # Restore valid artifact for Probe 6
        with open(art, "wb") as f:
            f.write(b"SWGC_DUMMY_PAYLOAD")
        # 6. Astra Pass-2 exact probe: mutate SET LEVEL 0.30 -> 0.80 in INPUT.swn & update case.json deck_sha256 -> MUST invalidate cache!
        swn_p = os.path.join(repo, "tests", "cases", deck, cj_src.get("deck", "INPUT.swn"))
        swn_txt = open(swn_p).read()
        swn_mut = swn_txt.replace("0.30", "0.80", 1) if "0.30" in swn_txt else (swn_txt + "\n$ mutated\n")
        with open(swn_p, "w") as f:
            f.write(swn_mut)
        cj_mut = load_json(os.path.join(repo, "tests", "cases", deck, "case.json"))
        cj_mut["deck_sha256"] = sha256_file(swn_p)
        with open(os.path.join(repo, "tests", "cases", deck, "case.json"), "w") as f:
            json.dump(cj_mut, f, indent=1)
        ident_mut = compute_fixture_identity(repo, deck, fake_bin, fake_bin, fake_bin, "abc123")
        hash_changed = (ident_mut.get("deck_inputs_sha256") is not None and
                        ident_mut.get("deck_inputs_sha256") != ident.get("deck_inputs_sha256"))
        ok_deck_mut, r_deck_mut = verify_fixture_manifest(art, man, ident_mut)
        # 7. Missing cmake/oracle_pin.txt -> compute_fixture_identity MUST fail closed (None) & reject!
        os.remove(os.path.join(repo, "cmake", "oracle_pin.txt"))
        ident_miss = compute_fixture_identity(repo, deck, fake_bin, fake_bin, fake_bin, "abc123")
        ok_miss, r_miss = verify_fixture_manifest(art, man, ident_miss)

    all_ok = (ident_has_real_hash and (not ok_empty) and (not ok_noman) and ok_good and (not ok_stale) and
              (not ok_tamp) and hash_changed and (not ok_deck_mut) and (ident_miss.get("deck_inputs_sha256") is None) and
              (not ok_miss))
    g.check("gate_self_test.fixture_manifest_rejects_empty_stale_tampered", all_ok, {
        "files_hashed": ident.get("deck_input_files_hashed"),
        "empty": r_empty, "no_manifest": r_noman, "good": r_good, "stale": r_stale, "tampered": r_tamp,
        "deck_mut_hash_changed": hash_changed, "deck_mut": r_deck_mut, "missing_pin": r_miss,
    })


def ensure_speed_fixtures(g, build_cuda, build_cpu):
    """Generate/reuse capsules & savepoints ONLY when SHA-256 identity manifests + swg-replay --verify match."""
    oracle_ser = g.p("oracle", "build", "serial", "swan.exe")
    oracle_inst = g.p("oracle", "build", "inst", "swan.exe")
    for v, p in (("serial", oracle_ser), ("inst", oracle_inst)):
        if not os.path.exists(p):
            rc, o = sh(PIN + [g.p("scripts", "build_oracle.sh"), v], timeout=1800, cwd=g.root)
            if rc != 0:
                return False, f"build_oracle.sh {v} failed: {tail(o)}"
    swangpu_val = os.path.join(build_cuda, "val", "host", "swangpu")
    if not os.path.exists(swangpu_val):
        swangpu_val = os.path.join(build_cpu, "val", "host", "swangpu")
    if not os.path.exists(swangpu_val):
        return False, "missing val/host/swangpu"
    replay_bin = os.path.join(build_cuda, "swg-replay")
    if not os.path.exists(replay_bin):
        return False, "missing swg-replay"

    caps_dir = g.w("caps")
    os.makedirs(caps_dir, exist_ok=True)
    manifests = {}
    for deck in ("m1a_harin_sordup", "m1a_harin_bsbt", "m1a_harin_rot"):
        cap_path = os.path.join(caps_dir, f"{deck}.0001.swgc")
        man_path = os.path.join(caps_dir, f"{deck}.0001.manifest.json")
        ident = compute_fixture_identity(g.root, deck, oracle_ser, oracle_inst, swangpu_val, g.info["commit"])
        ok_v, why_v = verify_fixture_manifest(cap_path, man_path, ident, verify_cmd=[replay_bin, "--verify"])
        if not ok_v:
            if os.path.exists(cap_path):
                os.remove(cap_path)
            if os.path.exists(man_path):
                os.remove(man_path)
            run_dir = g.w("cap_run", deck)
            rm_tree(run_dir)
            rc, o = sh(PIN + [g.p("tests", "m1a", "run_host.sh"), swangpu_val, deck, run_dir],
                       env={"SWG_BACKEND": "cpu", "SWG_CAPSULE": os.path.join(caps_dir, deck),
                            "SWG_CAPSULE_MAX": "2", "SWG_ADMIT": "none"},
                       timeout=300, cwd=g.root)
            rm_tree(run_dir)
            if rc != 0 or not os.path.exists(cap_path):
                return False, f"capsule capture failed for {deck}: {tail(o)}"
            rc_vr, o_vr = sh([replay_bin, "--verify", cap_path], timeout=60)
            if rc_vr != 0:
                return False, f"swg-replay --verify failed for {deck}: {tail(o_vr)}"
            manifests[f"cap:{deck}"] = write_fixture_manifest(cap_path, man_path, ident)
        else:
            manifests[f"cap:{deck}"] = load_json(man_path)

    for deck in ("m1a_harin_sordup", "m1a_harin_bsbt"):
        sp_path = g.w("fixtures", deck, "sp.swgsp")
        man_path = g.w("fixtures", deck, "sp.manifest.json")
        ident = compute_fixture_identity(g.root, deck, oracle_ser, oracle_inst, swangpu_val, g.info["commit"])
        ok_v, why_v = verify_fixture_manifest(sp_path, man_path, ident)
        if not ok_v:
            rm_tree(g.w("fixtures", deck))
            rc, o = sh(PIN + [g.p("tests", "m1a", "mkfixtures.sh"), deck],
                       env={"SWG_M1A_ROOT": g.work}, timeout=600, cwd=g.root)
            if rc != 0 or not os.path.exists(sp_path) or os.path.getsize(sp_path) <= 0:
                return False, f"mkfixtures.sh failed for {deck}: {tail(o)}"
            manifests[f"sp:{deck}"] = write_fixture_manifest(sp_path, man_path, ident)
        else:
            manifests[f"sp:{deck}"] = load_json(man_path)
    return True, {"caps": caps_dir, "fixtures": g.w("fixtures"), "manifest_count": len(manifests)}


# =============================================================================
# Airtight §4.5 paired selection scorer + Astra negative-probe self-test (Class A #7 & #8)
# =============================================================================
def score_paired_selection(pj, rc_p):
    """Score paired_selection.json strictly:
      - Selected default (levels_hybrid_freq) ITSELF must pass §4.5 (NEVER rescued by graph_hybrid_freq!)
      - Selected default (and every HEAD config) must explicitly emit integer split_a_sweeps == 0 at B=1 and B=8
      - Selected default must pass on BOTH total_charged AND full_process vs base897 AND head_ctrl with n_pairs >= 12
      - Opt-in A/B split ablation must contain ALL 14 registered configs, n_pairs >= 10, bitwise_all_slots_crc_match,
        split_active_verified, iter CI upper <= 0.95 (win), and full_run CI upper <= 1.02 (§4.5 non-regression)
      - Real-DSO check must match strict CRC and pass speedup/non-regression on full_dso.
    """
    ev = {
        "rc": rc_p,
        "idle_ok": pj.get("idle_ok"),
        "crc_ok": pj.get("strict_crc_all_match_base897"),
        "default_split_off_verified": pj.get("default_split_off_verified"),
        "default_ab_split_enabled": pj.get("default_ab_split_enabled"),
        "ab_split_all_slots_crc_ok": pj.get("ab_split_all_slots_crc_ok"),
        "reasons": [],
    }
    if rc_p != 0:
        ev["reasons"].append(f"rc={rc_p}")
    if not pj.get("idle_ok"):
        ev["reasons"].append("gpu_not_idle")
    if not pj.get("strict_crc_all_match_base897"):
        ev["reasons"].append("strict_crc_mismatch")
    if pj.get("default_ab_split_enabled") is not False or not pj.get("default_split_off_verified"):
        ev["reasons"].append("default_split_not_off")
    if not pj.get("ab_split_all_slots_crc_ok"):
        ev["reasons"].append("ab_split_all_slots_crc_fail")

    sel = "levels_hybrid_freq"
    pm = pj.get("paired_m1a_batch") or {}

    def ci_upper_and_n(bkey, cmp_key, cname, metric):
        m = pm.get(bkey, {}).get(cmp_key, {}).get(cname, {}).get(metric, {})
        if not isinstance(m, dict):
            return None, 0
        ci = m.get("ratio_ci95")
        npairs = int(m.get("n_pairs", 0) or 0)
        if not isinstance(ci, list) or len(ci) != 2:
            return None, npairs
        return float(ci[1]), npairs

    def sec45_ok(u1, n1, u8, n8):
        if u1 is None or u8 is None or n1 < 12 or n8 < 12:
            return False
        return (min(u1, u8) <= 0.95) and (max(u1, u8) <= 1.02)

    for bkey in ("B1", "B8"):
        cfgs = pm.get(bkey, {}).get("configs", {})
        if sel not in cfgs:
            ev["reasons"].append(f"missing_selected_config:{bkey}:{sel}")
        for cname, cdict in cfgs.items():
            if cname == "base_ctrl":
                continue
            sa = cdict.get("split_a_sweeps") if isinstance(cdict, dict) else None
            if not isinstance(sa, int) or isinstance(sa, bool) or sa != 0:
                ev["reasons"].append(f"split_a_sweeps_invalid:{bkey}:{cname}={sa}")

    sel_metrics = {}
    for cmp_key in ("vs_base897", "vs_head_ctrl"):
        for metric in ("total_charged", "full_process"):
            u1, n1 = ci_upper_and_n("B1", cmp_key, sel, metric)
            u8, n8 = ci_upper_and_n("B8", cmp_key, sel, metric)
            ok_m = sec45_ok(u1, n1, u8, n8)
            sel_metrics[f"{cmp_key}.{metric}"] = {"ci95_upper": [u1, u8], "n_pairs": [n1, n8], "pass": ok_m}
            if not ok_m:
                ev["reasons"].append(f"{sel}:{cmp_key}.{metric}_fail({u1}[n={n1}],{u8}[n={n8}])")
    ev["selected_default"] = sel
    ev["selected_default_metrics"] = sel_metrics

    # Opt-in split ablation check: EXACT 14 registered configs, n_pairs >= 10, all-slots CRC, active,
    # iter CI95 upper <= 0.95 (strict >=5% win), and full_run CI95 upper <= 1.02 (§4.5 non-regression)!
    ab = pj.get("ab_split_ablation") or {}
    expected_set = set(EXPECTED_AB_SPLIT_KEYS)
    actual_set = set(ab.keys()) if isinstance(ab, dict) else set()
    missing_ab = sorted(expected_set - actual_set)
    extra_ab = sorted(actual_set - expected_set)
    if missing_ab:
        ev["reasons"].append(f"ab_missing_configs:{len(missing_ab)}:{missing_ab[:3]}")
    if extra_ab:
        ev["reasons"].append(f"ab_unexpected_configs:{len(extra_ab)}:{extra_ab[:3]}")
    ab_pass_cnt = 0
    for k in EXPECTED_AB_SPLIT_KEYS:
        v = ab.get(k)
        if not isinstance(v, dict):
            continue
        k_ok = True
        if v.get("bitwise_all_slots_crc_match") is not True:
            ev["reasons"].append(f"ab_crc_fail:{k}")
            k_ok = False
        if v.get("split_active_verified") is not True:
            ev["reasons"].append(f"ab_inactive:{k}")
            k_ok = False
        it_m = v.get("split_on_vs_off_iter")
        fr_m = v.get("split_on_vs_off_full_run")
        it_ci = it_m.get("ratio_ci95") if isinstance(it_m, dict) else None
        fr_ci = fr_m.get("ratio_ci95") if isinstance(fr_m, dict) else None
        it_n = int(it_m.get("n_pairs", 0) or 0) if isinstance(it_m, dict) else 0
        fr_n = int(fr_m.get("n_pairs", 0) or 0) if isinstance(fr_m, dict) else 0
        if it_n < 10 or not isinstance(it_ci, list) or len(it_ci) != 2 or float(it_ci[1]) > 0.95:
            ev["reasons"].append(f"ab_iter_timing_fail:{k}:n={it_n},ci={it_ci}")
            k_ok = False
        if fr_n < 10 or not isinstance(fr_ci, list) or len(fr_ci) != 2 or float(fr_ci[1]) > 1.02:
            ev["reasons"].append(f"ab_fullrun_timing_fail:{k}:n={fr_n},ci={fr_ci}")
            k_ok = False
        if k_ok:
            ab_pass_cnt += 1
    ev["ab_split_ablation_passed"] = f"{ab_pass_cnt}/{len(EXPECTED_AB_SPLIT_KEYS)}"

    # Real-DSO paired check: HEAD val/libswg_host.so vs baseline 897d767 val/libswg_host.so (CRC + speedup)
    # AND HEAD val/libswg_host_prod.so vs HEAD val/libswg_host.so (non-regression)
    dso = pj.get("real_dso_paired") or {}
    dso_vs897 = dso.get("head_strict_vs_base897", {}).get("full_dso", {}).get("ratio_ci95")
    dso_prod = dso.get("head_prod_vs_head_strict", {}).get("full_dso", {}).get("ratio_ci95")
    dso_ok = (
        dso.get("binary_kind") == "real_dso"
        and int(dso.get("n_pairs", 0)) >= 6
        and bool(dso.get("head_strict_matches_base897_crc"))
        and isinstance(dso_vs897, list) and len(dso_vs897) == 2 and float(dso_vs897[1]) <= 0.95
        and isinstance(dso_prod, list) and len(dso_prod) == 2 and float(dso_prod[1]) <= 1.02
    )
    ev["real_dso_ok"] = dso_ok
    if not dso_ok:
        ev["reasons"].append("real_dso_check_fail")

    return len(ev["reasons"]) == 0, ev


def self_test_selection_scorer(g):
    """Negative self-test proving ALL 8 Astra Pass-1 & Pass-2 scoring probes FAIL while clean fixture PASSES."""
    def make_good():
        def entry(u, n=12):
            return {"n_pairs": n, "ratio_ci95": [round(u - 0.02, 4), u]}
        ab_good = {}
        for k in EXPECTED_AB_SPLIT_KEYS:
            deck = "canairy_geom" if k.startswith("canairy_geom") else ("harin_bsbt" if k.startswith("harin_bsbt") else "harin_sordup")
            ab_good[k] = {
                "deck": deck,
                "bitwise_all_slots_crc_match": True,
                "split_active_verified": True,
                "split_on_vs_off_iter": entry(0.84, 10),
                "split_on_vs_off_full_run": entry(0.95, 10),
            }
        return {
            "idle_ok": True,
            "strict_crc_all_match_base897": True,
            "default_split_off_verified": True,
            "default_ab_split_enabled": False,
            "ab_split_all_slots_crc_ok": True,
            "paired_m1a_batch": {
                "B1": {
                    "configs": {"levels_hybrid_freq": {"split_a_sweeps": 0}, "graph_hybrid_freq": {"split_a_sweeps": 0}},
                    "vs_base897": {
                        "levels_hybrid_freq": {"total_charged": entry(0.70, 20), "full_process": entry(0.85, 20)},
                        "graph_hybrid_freq": {"total_charged": entry(0.68, 20), "full_process": entry(0.83, 20)},
                    },
                    "vs_head_ctrl": {
                        "levels_hybrid_freq": {"total_charged": entry(0.80, 20), "full_process": entry(0.92, 20)},
                        "graph_hybrid_freq": {"total_charged": entry(0.75, 20), "full_process": entry(0.90, 20)},
                    },
                },
                "B8": {
                    "configs": {"levels_hybrid_freq": {"split_a_sweeps": 0}, "graph_hybrid_freq": {"split_a_sweeps": 0}},
                    "vs_base897": {
                        "levels_hybrid_freq": {"total_charged": entry(0.25, 12), "full_process": entry(0.35, 12)},
                        "graph_hybrid_freq": {"total_charged": entry(0.24, 12), "full_process": entry(0.34, 12)},
                    },
                    "vs_head_ctrl": {
                        "levels_hybrid_freq": {"total_charged": entry(0.40, 12), "full_process": entry(0.55, 12)},
                        "graph_hybrid_freq": {"total_charged": entry(0.38, 12), "full_process": entry(0.52, 12)},
                    },
                },
            },
            "ab_split_ablation": ab_good,
            "real_dso_paired": {
                "binary_kind": "real_dso",
                "n_pairs": 8,
                "head_strict_matches_base897_crc": True,
                "head_strict_vs_base897": {"full_dso": {"ratio_ci95": [0.42, 0.46]}},
                "head_prod_vs_head_strict": {"full_dso": {"ratio_ci95": [0.85, 0.90]}},
            },
        }

    ok_pos, _ = score_paired_selection(make_good(), 0)
    # Probe 1: levels_hybrid_freq regresses while graph_hybrid_freq wins -> MUST FAIL!
    p1 = make_good()
    p1["paired_m1a_batch"]["B1"]["vs_head_ctrl"]["levels_hybrid_freq"]["total_charged"]["ratio_ci95"] = [1.03, 1.06]
    ok_p1, _ = score_paired_selection(p1, 0)
    # Probe 2: total_charged passes, full_process regresses -> MUST FAIL!
    p2 = make_good()
    p2["paired_m1a_batch"]["B1"]["vs_head_ctrl"]["levels_hybrid_freq"]["full_process"]["ratio_ci95"] = [1.01, 1.04]
    ok_p2, _ = score_paired_selection(p2, 0)
    # Probe 3: split accidentally ON by default (split_a_sweeps > 0) -> MUST FAIL!
    p3 = make_good()
    p3["paired_m1a_batch"]["B8"]["configs"]["levels_hybrid_freq"]["split_a_sweeps"] = 76
    ok_p3, _ = score_paired_selection(p3, 0)
    # Probe 4: ab_split_ablation all-slots CRC mismatch -> MUST FAIL!
    p4 = make_good()
    p4["ab_split_ablation"]["harin_sordup_strict_B8_levels_hybrid_freq"]["bitwise_all_slots_crc_match"] = False
    ok_p4, _ = score_paired_selection(p4, 0)
    # Probe 5: real_dso CRC mismatch -> MUST FAIL!
    p5 = make_good()
    p5["real_dso_paired"]["head_strict_matches_base897_crc"] = False
    ok_p5, _ = score_paired_selection(p5, 0)
    # Probe 6 (Astra Pass-2): all 14 split ablations 50% slower (ratio_ci95=[1.49, 1.51]) -> MUST FAIL!
    p6 = make_good()
    for v in p6["ab_split_ablation"].values():
        v["split_on_vs_off_iter"]["ratio_ci95"] = [1.49, 1.51]
        v["split_on_vs_off_full_run"]["ratio_ci95"] = [1.49, 1.51]
    ok_p6, _ = score_paired_selection(p6, 0)
    # Probe 7 (Astra Pass-2): only 2/14 ablations present -> MUST FAIL!
    p7 = make_good()
    p7["ab_split_ablation"] = {k: p7["ab_split_ablation"][k] for k in EXPECTED_AB_SPLIT_KEYS[:2]}
    ok_p7, _ = score_paired_selection(p7, 0)
    # Probe 8 (Astra Pass-2): missing split_a_sweeps field on HEAD config -> MUST FAIL!
    p8 = make_good()
    del p8["paired_m1a_batch"]["B8"]["configs"]["levels_hybrid_freq"]["split_a_sweeps"]
    ok_p8, _ = score_paired_selection(p8, 0)

    all_ok = (ok_pos and (not ok_p1) and (not ok_p2) and (not ok_p3) and (not ok_p4) and
              (not ok_p5) and (not ok_p6) and (not ok_p7) and (not ok_p8))
    g.check("gate_self_test.selection_scorer_rejects_all_8_astra_probes", all_ok, {
        "positive_ok": ok_pos,
        "graph_cannot_rescue_default": not ok_p1,
        "full_process_regression_caught": not ok_p2,
        "default_split_on_caught": not ok_p3,
        "ab_all_slots_crc_caught": not ok_p4,
        "real_dso_crc_caught": not ok_p5,
        "ab_50pct_slower_caught": not ok_p6,
        "ab_2_of_14_subset_caught": not ok_p7,
        "missing_split_a_sweeps_caught": not ok_p8,
    })


def probe_hw_dram_counters():
    """Probe live host hardware counter availability (CPU-only read of /proc/driver/nvidia/params + PATH)."""
    rm_admin_only = None
    try:
        for line in open("/proc/driver/nvidia/params"):
            if line.startswith("RmProfilingAdminOnly:"):
                rm_admin_only = int(line.split(":", 1)[1].strip())
                break
    except Exception:
        pass
    ncu_path = shutil.which("ncu")
    nvprof_path = shutil.which("nvprof")
    available = bool((rm_admin_only == 0) and (ncu_path or nvprof_path))
    if available:
        status = f"AVAILABLE ({ncu_path or nvprof_path}, RmProfilingAdminOnly=0) [M]"
    else:
        reasons = []
        if rm_admin_only != 0:
            reasons.append(f"RmProfilingAdminOnly={rm_admin_only}")
        if not ncu_path and not nvprof_path:
            reasons.append("ncu/nvprof absent")
        status = f"UNAVAILABLE_NON_ROOT ({', '.join(reasons)}) [M/U]"
    return {
        "available": available,
        "rm_profiling_admin_only": rm_admin_only,
        "ncu": ncu_path,
        "nvprof": nvprof_path,
        "status": status,
    }


def compute_dram_accounting():
    """Honest analytical accounting [I] + live HW counter probe [M/U]. Physical DRAM Q gate is UNSCOREABLE on dev-host!"""
    hw = probe_hw_dram_counters()
    visits_per_it = 19447
    nbins = 36 * 32
    spec_B = nbins * 4
    baseline_scratch_MB_b1 = (visits_per_it * 19088 * 2) / 1e6
    split_extra_B_per_visit = 2 * 32 * 4 + 6 * 4
    split_extra_MB_b1 = (visits_per_it * split_extra_B_per_visit) / 1e6
    split_desc_MB_b1 = 650112 / 1e6
    q_b1 = ROOFLINE_REF["Q_comp_MB"]["B1"]
    q_b8 = ROOFLINE_REF["Q_comp_MB"]["B8"]
    q_nol2_b1 = ROOFLINE_REF["Q_witness_noL2_MB"]["B1"]
    q_nol2_b8 = ROOFLINE_REF["Q_witness_noL2_MB"]["B8"]
    unsplit_ideal_ratio = 1.0
    split_ideal_ratio = (q_b1 + split_extra_MB_b1) / q_b1
    nol2_unsplit_ratio = q_nol2_b1 / q_b1
    nol2_split_MB_b1 = q_nol2_b1 + (visits_per_it * 2 * 32 * 4) / 1e6 + split_desc_MB_b1
    nol2_split_ratio = nol2_split_MB_b1 / q_b1
    return {
        "scoreable": False,
        "default_ab_split_enabled": False,
        "tag": "[I] analytical + ptxas/SASS verified (0 global scratch slots, 0 spills); physical DRAM bytes [U] UNCERTIFIED on dev-host",
        "hw_counters": hw,
        "physical_dram_bytes_measured": None,
        "Q_comp_MB_B1": q_b1,
        "Q_comp_MB_B8": q_b8,
        "Q_witness_noL2_MB_B1": q_nol2_b1,
        "Q_witness_noL2_MB_B8": q_nol2_b8,
        "eliminated_baseline_global_scratch_MB_B1": round(baseline_scratch_MB_b1, 2),
        "eliminated_baseline_global_scratch_MB_B8": round(baseline_scratch_MB_b1 * 8.0, 2),
        "unsplit_global_scratch_MB": 0.0,
        "opt_in_split_global_scratch_tile_MB": 0.0,
        "unsplit_ideal_l2_over_Q": round(unsplit_ideal_ratio, 4),
        "unsplit_no_l2_worst_case_over_Q": round(nol2_unsplit_ratio, 4),
        "opt_in_split_extra_logical_MB_B1": round(split_extra_MB_b1, 3),
        "opt_in_split_ideal_l2_over_Q": round(split_ideal_ratio, 4),
        "opt_in_split_no_l2_worst_case_over_Q": round(nol2_split_ratio, 4),
        "within_1_25_Q_physical_proven": False,
        "conv_d2h_bytes_per_case_per_iter": 64,
        "spectrum_bytes": spec_B,
    }


def finish_gate(g, args):
    rm_tree(g.work)
    rc_dk, o_dk = sh([g.p("scripts", "agent", "disk_check.sh")], timeout=60, cwd=g.root)
    g.check("hygiene.disk_check_pass", rc_dk == 0, tail(o_dk, 400))

    elapsed = round(time.monotonic() - g.t0, 2)
    g.info["elapsed_seconds"] = elapsed
    all_checks = all(v["pass"] for v in g.checks.values())
    all_mutants = all(v["killed"] for v in g.mutants.values())
    clean_ok = True if g.fast else (not g.info["dirty"])
    if not g.fast:
        g.check("git.clean_checkout_for_merge_gate", clean_ok, {"dirty": g.info["dirty"]})
        all_checks = all(v["pass"] for v in g.checks.values())

    verdict = bool(all_checks and all_mutants and clean_ok)
    out_file = os.path.join(g.out, "gate_fast.json" if g.fast else "gate.json")
    os.makedirs(g.out, exist_ok=True)
    payload = {
        "pass": verdict,
        "commit": g.info["commit"],
        "dirty": g.info["dirty"],
        "info": g.info,
        "checks": g.checks,
        "mutants": g.mutants,
        "paired_selection": g.numbers.get("paired_selection_summary"),
        "roofline_dram_Q": {
            "scoreable": False,
            "dram_accounting": g.numbers.get("dram_accounting"),
            "roofline_ref": g.numbers.get("roofline_ref"),
            "witness_harin_sordup": g.numbers.get("roofline_witness_harin_sordup"),
        },
        "numbers": g.numbers,
    }
    with open(out_file, "w") as f:
        json.dump(payload, f, indent=2)
    n_chk = len(g.checks)
    n_ok = sum(1 for v in g.checks.values() if v["pass"])
    n_mut = len(g.mutants)
    n_mk = sum(1 for v in g.mutants.values() if v["killed"])
    print(f"[gate-speed] VERDICT: {'PASS' if verdict else 'FAIL'} ({n_ok}/{n_chk} checks, {n_mk}/{n_mut} mutants, {elapsed:.1f}s) -> {out_file}", flush=True)
    sys.exit(0 if verdict else 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", default=os.path.join(DATA, LANE))
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--with-timing", action="store_true")
    ap.add_argument("--control-rev", default="897d767")
    args = ap.parse_args()

    g = Gate(args.root, args.out, args.fast)
    os.makedirs(g.out, exist_ok=True)
    os.makedirs(g.work, exist_ok=True)

    _, rev = sh(["git", "-C", g.root, "rev-parse", "HEAD"], timeout=30)
    _, st = sh(["git", "-C", g.root, "status", "--porcelain"], timeout=30)
    dirty = bool(st.strip())
    g.info = {
        "lane": LANE,
        "mode": "fast" if g.fast else "full",
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "commit": rev.strip(),
        "dirty": dirty,
        "control_rev": args.control_rev,
        "arch": ARCH,
        "cpus": CPUS,
    }
    print(f"[gate-speed] lane={LANE} mode={g.info['mode']} commit={g.info['commit'][:12]} dirty={dirty} arch={ARCH} cpus={CPUS}", flush=True)

    ext_ok, ext_note = ensure_external_symlink(g)
    if not ext_ok:
        g.check("env.external_swan4151_present", False, ext_note)
        finish_gate(g, args)
        return

    # =========================================================================
    # SECTION 0: Gate Harness Self-Tests (Class A #8: manifest, ptxas, scorer)
    # =========================================================================
    self_test_fixture_manifest(g)
    self_test_ptxas_parser(g)
    self_test_selection_scorer(g)

    build_cuda = g.p("build", "cuda")
    build_cpu = g.p("build", "cpu")
    if g.fast:
        for preset in ("cpu", "cuda"):
            bdir = g.p("build", preset)
            if not os.path.exists(os.path.join(bdir, "build.ninja")):
                sh(PIN + ["cmake", "--preset", preset], timeout=600, cwd=g.root)
            sh(PIN + ["cmake", "--build", bdir, "-j", NPROC], timeout=1200, cwd=g.root)

    # =========================================================================
    # SECTION 1: Upstream Template & Transport Gate (gate_m1a_tmpl.sh)
    # =========================================================================
    tmpl_out = g.w("tmpl_gate_out")
    rm_tree(tmpl_out)
    os.makedirs(tmpl_out, exist_ok=True)
    tmpl_cmd = [g.p("scripts", "gate_m1a_tmpl.sh"), "--out", tmpl_out]
    if g.fast:
        tmpl_cmd.append("--fast")
    else:
        tmpl_cmd.extend(["--control-rev", args.control_rev])
    rc_t, o_t = sh(tmpl_cmd, timeout=7200, cwd=g.root)
    tj = load_json(os.path.join(tmpl_out, "gate_fast.json" if g.fast else "gate.json")) or {}
    t_ev = {
        "rc": rc_t,
        "pass": tj.get("pass"),
        "failed_checks": [k for k, v in (tj.get("checks") or {}).items() if not v.get("pass")],
        "survived_mutants": [k for k, v in (tj.get("mutants") or {}).items() if not v.get("killed")],
        "tail": tail(o_t, 500),
    }
    tr_chk = (tj.get("checks") or {}).get("m1a_transport.full_strict_gate_pass")
    if isinstance(tr_chk, dict):
        tr_ev = tr_chk.get("evidence") or {}
        if isinstance(tr_ev, dict):
            t_ev["m1a_transport_checks_failed"] = tr_ev.get("checks_failed", [])
            t_ev["m1a_transport_mutants_survived"] = tr_ev.get("mutants_survived", [])
    g.check("regression.gate_m1a_tmpl_and_transport_all_decks_pass",
            rc_t == 0 and bool(tj.get("pass")), t_ev)
    if tj.get("numbers"):
        g.numbers["tmpl_gate"] = {
            "relocated_s1_cold_s": tj["numbers"].get("relocated_s1_cold_s"),
            "prod_vs_strict_phase_diff": tj["numbers"].get("prod_vs_strict_phase_diff"),
            "paired_timing": tj["numbers"].get("paired_timing"),
        }
    if not g.fast:
        for fname in ("ptxas_m1a_tmpl.json", "timing_paired_m1a_tmpl.json", "gate.json"):
            src_f = os.path.join(tmpl_out, fname)
            if os.path.exists(src_f):
                dst_name = "tmpl_gate.json" if fname == "gate.json" else fname
                shutil.copy2(src_f, os.path.join(g.out, dst_name))
        tr_gj = os.path.join(tmpl_out, "m1a_transport", "gate.json")
        if os.path.exists(tr_gj):
            shutil.copy2(tr_gj, os.path.join(g.out, "m1a_transport_gate.json"))
    rm_tree(tmpl_out)

    # Build speed targets in cpu, cuda, AND ephemeral debug (SWG_DEBUG_CHECKS=ON for MSC=31 16B SMEM canaries!)
    b_ok = True
    b_ev = {}
    for label, bdir in (("cpu", build_cpu), ("cuda", build_cuda)):
        rc, o = sh(PIN + ["cmake", "--build", bdir, "--target", "test_speed_unit", "test_speed_faults", "-j", NPROC],
                   timeout=600, cwd=g.root)
        b_ok = b_ok and (rc == 0)
        b_ev[label] = "ok" if rc == 0 else tail(o, 400)
    rc_bp, o_bp = sh(PIN + ["cmake", "--build", build_cuda, "--target",
                            "m1a_batch", "m1a_lockstep", "bench_speed", "bench_speed_prod", "bench_dso",
                            "swg-replay", "swg-replay-prod", "swg-replay-val",
                            "swg_host", "swg_host_val", "swg_host_prod", "swg_host_prod_val", "-j", NPROC],
                     timeout=900, cwd=g.root)
    b_ok = b_ok and (rc_bp == 0)
    b_ev["perf_dso_and_replay"] = "ok" if rc_bp == 0 else tail(o_bp, 400)

    # Build ephemeral debug test_speed_faults (SWG_DEBUG_CHECKS=ON) inside g.work so it is auto-deleted on finish
    dbg_dir = g.w("build_debug_faults")
    rm_tree(dbg_dir)
    rc_dc, o_dc = sh(PIN + ["cmake", "-G", "Ninja", "-S", g.root, "-B", dbg_dir,
                            "-DCMAKE_BUILD_TYPE=Debug", "-DSWG_CUDA=ON", "-DSWG_DEBUG_CHECKS=ON",
                            "-DCMAKE_CXX_COMPILER=g++",
                            f"-DCMAKE_CUDA_COMPILER={os.environ['CUDA_HOME']}/bin/nvcc",
                            f"-DCMAKE_CUDA_HOST_COMPILER={os.environ['CUDAHOSTCXX']}"],
                     timeout=300, cwd=g.root)
    rc_db, o_db = (1, "configure_failed")
    if rc_dc == 0:
        rc_db, o_db = sh(PIN + ["cmake", "--build", dbg_dir, "--target", "test_speed_faults", "-j", NPROC],
                         timeout=900, cwd=g.root)
    b_ok = b_ok and (rc_dc == 0) and (rc_db == 0)
    b_ev["debug_faults"] = "ok" if (rc_dc == 0 and rc_db == 0) else tail(o_dc + "\n" + o_db, 400)
    g.check("build.speed_unit_faults_debug_bench_dso_and_replay_targets", b_ok, b_ev)
    if not b_ok:
        finish_gate(g, args)
        return

    # =========================================================================
    # SECTION 2: Static Portability, B1 PTX/sm_120/ptxas Spills, Class A #6 & B4 Audit
    # =========================================================================
    audit_zero_card_literals(g)
    audit_b1_ptx_and_ptxas_spills(g)
    audit_b4_and_classA6_release_binaries(g, build_cuda)

    # =========================================================================
    # SECTION 3: Verified Fixtures + CPU/CUDA test_speed_unit + CPU/CUDA/Debug test_speed_faults
    #            + V2 Lockstep on SORDUP & BSBT across Fast Executors
    # =========================================================================
    fx_ok, fx_ev = ensure_speed_fixtures(g, build_cuda, build_cpu)
    g.check("fixtures.sordup_bsbt_rot_sha256_manifest_verified", fx_ok, fx_ev)
    if not fx_ok:
        finish_gate(g, args)
        return

    cap_sordup = g.w("caps", "m1a_harin_sordup.0001.swgc")
    cap_bsbt = g.w("caps", "m1a_harin_bsbt.0001.swgc")
    cap_rot = g.w("caps", "m1a_harin_rot.0001.swgc")
    sp_sordup = g.w("fixtures", "m1a_harin_sordup", "sp.swgsp")
    sp_bsbt = g.w("fixtures", "m1a_harin_bsbt", "sp.swgsp")

    # CPU test_speed_unit + CPU test_speed_faults
    rc_su_cpu, o_su_cpu = sh(PIN + ["timeout", "240", os.path.join(build_cpu, "tests", "perf", "test_speed_unit"),
                                    "--capsule", cap_sordup, "--bsbt-capsule", cap_bsbt, "--rot-capsule", cap_rot],
                             timeout=270, cwd=g.root)
    g.check("cpu.test_speed_unit_real_trace_b3_dag_and_mutants", rc_su_cpu == 0, tail(o_su_cpu, 600))

    rc_sf_cpu, o_sf_cpu = sh(PIN + ["timeout", "240", os.path.join(build_cpu, "tests", "perf", "test_speed_faults"),
                                    "--capsule", cap_sordup], timeout=270, cwd=g.root)
    g.check("cpu.test_speed_faults_atomic_compda_stop_after_release_refusal", rc_sf_cpu == 0, tail(o_sf_cpu, 600))

    # GPU batch: CUDA test_speed_unit + CUDA test_speed_faults (release + debug!) + m1a_batch split_a_sweeps + V2 lockstep
    su_json = os.path.join(g.out, "speed_unit.json")
    sf_json = os.path.join(g.out, "speed_faults.json")
    sf_dbg_json = os.path.join(g.out, "speed_faults_debug.json")
    mb_off_json = g.w("m1a_batch_split_off.json")
    mb_on_json = g.w("m1a_batch_split_on.json")
    gpu_jobs = [
        ("test_speed_unit_cuda", [os.path.join(build_cuda, "tests", "perf", "test_speed_unit"),
                                  "--capsule", cap_sordup, "--bsbt-capsule", cap_bsbt, "--rot-capsule", cap_rot,
                                  "--cuda", "--json", su_json], None),
        ("test_speed_faults_cuda", [os.path.join(build_cuda, "tests", "perf", "test_speed_faults"),
                                    "--capsule", cap_sordup, "--cuda", "--json", sf_json], None),
        ("test_speed_faults_debug_cuda", [os.path.join(dbg_dir, "tests", "perf", "test_speed_faults"),
                                          "--capsule", cap_sordup, "--cuda", "--json", sf_dbg_json], None),
        ("m1a_batch_split_off", [os.path.join(build_cuda, "m1a_batch"), cap_sordup, "--backend", "cuda",
                                 "--executor", "levels", "--mapping", "hybrid", "--layout", "freq",
                                 "--batch", "1", "--force", "3", "--json", mb_off_json], None),
        ("m1a_batch_split_on", [os.path.join(build_cuda, "m1a_batch"), cap_sordup, "--backend", "cuda",
                                "--executor", "levels", "--mapping", "hybrid", "--layout", "freq",
                                "--batch", "1", "--force", "3", "--enable-ab-split", "--json", mb_on_json], None),
        ("lockstep_sordup_levels_hybrid_freq", [os.path.join(build_cuda, "m1a_lockstep"), cap_sordup, sp_sordup,
                                                "--backend", "cuda", "--executor", "levels", "--mapping", "hybrid", "--layout", "freq"], None),
        ("lockstep_sordup_graph_hybrid_freq", [os.path.join(build_cuda, "m1a_lockstep"), cap_sordup, sp_sordup,
                                               "--backend", "cuda", "--executor", "graph", "--mapping", "hybrid", "--layout", "freq"], None),
        ("lockstep_sordup_coop_cta_freq", [os.path.join(build_cuda, "m1a_lockstep"), cap_sordup, sp_sordup,
                                           "--backend", "cuda", "--executor", "coop", "--mapping", "cta", "--layout", "freq"], None),
        ("lockstep_sordup_queue_warp_freq", [os.path.join(build_cuda, "m1a_lockstep"), cap_sordup, sp_sordup,
                                             "--backend", "cuda", "--executor", "queue", "--mapping", "warp", "--layout", "freq"], None),
        ("lockstep_bsbt_levels_hybrid_freq", [os.path.join(build_cuda, "m1a_lockstep"), cap_bsbt, sp_bsbt,
                                              "--backend", "cuda", "--executor", "levels", "--mapping", "hybrid", "--layout", "freq"], None),
        ("lockstep_bsbt_graph_hybrid_freq", [os.path.join(build_cuda, "m1a_lockstep"), cap_bsbt, sp_bsbt,
                                             "--backend", "cuda", "--executor", "graph", "--mapping", "hybrid", "--layout", "freq"], None),
        ("lockstep_bsbt_queue_warp_freq", [os.path.join(build_cuda, "m1a_lockstep"), cap_bsbt, sp_bsbt,
                                           "--backend", "cuda", "--executor", "queue", "--mapping", "warp", "--layout", "freq"], None),
    ]
    rc_g, o_g, gres = g.gpu_batch("speed_cuda", gpu_jobs, timeout=1200)
    rm_tree(dbg_dir)  # Free debug build disk immediately!
    g.check("gpu.speed_cuda_lock_hold_ok", rc_g == 0, tail(o_g, 300))

    su_j = load_json(su_json) or {}
    su_map = {c["name"]: c for c in (su_j.get("checks") or [])}
    su_ok = (gres["test_speed_unit_cuda"][0] == 0 and bool(su_j.get("pass")) and len(su_map) >= 15)
    g.check("cuda.test_speed_unit_15_checks_B1_B2_B3_SMEM_Split_Conv", su_ok,
            {k: {"pass": bool(v.get("ok")), "detail": v.get("detail", "")} for k, v in su_map.items()})

    sf_j = load_json(sf_json) or {}
    sf_map = {c["name"]: c for c in (sf_j.get("checks") or [])}
    sf_ok = (gres["test_speed_faults_cuda"][0] == 0 and bool(sf_j.get("pass")) and len(sf_map) >= 10)
    g.check("cuda.test_speed_faults_classA1_2_3_6_and_item9", sf_ok,
            {k: {"pass": bool(v.get("ok")), "detail": v.get("detail", "")} for k, v in sf_map.items()})

    sfd_j = load_json(sf_dbg_json) or {}
    sfd_map = {c["name"]: c for c in (sfd_j.get("checks") or [])}
    sfd_ok = (gres["test_speed_faults_debug_cuda"][0] == 0 and bool(sfd_j.get("pass"))
              and bool(sfd_j.get("debug_checks")) and len(sfd_map) >= 10)
    g.check("cuda_debug.test_speed_faults_msc31_16b_smem_canaries", sfd_ok,
            {k: {"pass": bool(v.get("ok")), "detail": v.get("detail", "")} for k, v in sfd_map.items()})

    # Explicit live proof that m1a_batch JSON emits exec.split_a_sweeps (0 default, >0 opt-in, bitwise CRC match!)
    mbo = load_json(mb_off_json) or {}
    mbi = load_json(mb_on_json) or {}
    sa_off = (mbo.get("exec") or {}).get("split_a_sweeps")
    sa_on = (mbi.get("exec") or {}).get("split_a_sweeps")
    crc_off = [c.get("crc") for c in (mbo.get("cases") or [])]
    crc_on = [c.get("crc") for c in (mbi.get("cases") or [])]
    mb_ok = (gres["m1a_batch_split_off"][0] == 0 and gres["m1a_batch_split_on"][0] == 0 and
             isinstance(sa_off, int) and not isinstance(sa_off, bool) and sa_off == 0 and
             isinstance(sa_on, int) and not isinstance(sa_on, bool) and sa_on > 0 and
             bool(crc_off) and crc_off == crc_on)
    g.check("m1a_batch.explicit_split_a_sweeps_json_0_default_vs_optin", mb_ok, {
        "rc_off": gres["m1a_batch_split_off"][0], "rc_on": gres["m1a_batch_split_on"][0],
        "split_a_sweeps_default": sa_off, "split_a_sweeps_optin": sa_on,
        "crc_match": bool(crc_off) and crc_off == crc_on,
    })

    # Register every mandatory lane mutant explicitly from test_speed_unit + test_speed_faults results
    def su_pass(key):
        return bool(su_map.get(key, {}).get("ok")), su_map.get(key, {}).get("detail", "missing")

    for mut_name, su_key in (
        ("B1_partial_warp_mask_drops_lane31", "B1.cuda_full_warp_mask_preserves_lane31_and_partial_drops"),
        ("B3_real_trace_branch_meta_7_mutants_caught", "B3.branch_meta_trace_binding_and_negative_mutants"),
        ("split_dag_exact_reach_and_3task_counterexample_caught", "split_dag.2N_conflict_audit_and_broken_AB_edge_mutant"),
        ("split_early_pub_killed_by_compda_diff", "mutant.split_early_pub_killed_by_compda_diff"),
        ("split_pure_rhs_order_killed_by_ac2_diff", "mutant.split_rhs_order_killed_by_ac2_diff"),
        ("sintgrl_reorder_killed_by_compda_diff", "mutant.sintgrl_reorder_killed_by_compda_diff"),
        ("conv_insac_swstpc_drop_iaccur_killed", "conv.device_insac_swstpc_bitwise_margin_d2h_and_mutant"),
    ):
        ok_m, det_m = su_pass(su_key)
        g.mutant(mut_name, ok_m, det_m)

    # V2 oracle lockstep checks across all fast executors (SORDUP + BSBT)
    ls_keys = [k for k, _, _ in gpu_jobs if k.startswith("lockstep_")]
    ls_ev = {k: gres[k][0] for k in ls_keys}
    g.check("v2.lockstep_sordup_and_bsbt_fast_executors_bitwise_vs_oracle",
            all(v == 0 for v in ls_ev.values()), ls_ev)

    # =========================================================================
    # SECTION 4: Honest Unscoreable DRAM Accounting [I/U] & Official §4.5 Paired Selection
    # =========================================================================
    dram = compute_dram_accounting()
    g.check("roofline.analytical_unsplit_zero_scratch_and_zero_spill_unscoreable_Q",
            (dram["unsplit_global_scratch_MB"] == 0.0 and dram["default_ab_split_enabled"] is False
             and dram["scoreable"] is False), dram)
    g.numbers["dram_accounting"] = dram
    g.numbers["roofline_ref"] = ROOFLINE_REF

    if (not g.fast) or args.with_timing:
        paired_out = os.path.join(g.out, "paired_selection.json")
        rc_p, o_p = sh(["python3", g.p("tests", "perf", "run_paired_bench.py"),
                        "--root", g.root, "--build-cuda", build_cuda,
                        "--control-rev", args.control_rev,
                        "--capsule", cap_sordup, "--bsbt-capsule", cap_bsbt,
                        "--pairs", "12", "--force", "20", "--out", paired_out],
                       timeout=2400, cwd=g.root)
        pj = load_json(paired_out) or {}
        sec_ok, sel_ev = score_paired_selection(pj, rc_p)
        if not sec_ok:
            sel_ev["tail"] = tail(o_p, 500)
        g.check("timing.sec45_selected_default_fullproc_and_real_dso_vs_897d767", sec_ok, sel_ev)
        if pj:
            g.numbers["paired_selection_file"] = paired_out
            g.numbers["paired_selection_summary"] = {
                "file": paired_out,
                "selected_default": pj.get("selected_default"),
                "default_ab_split_enabled": pj.get("default_ab_split_enabled"),
                "default_split_off_verified": pj.get("default_split_off_verified"),
                "idle_ok": pj.get("idle_ok"),
                "strict_crc_all_match_base897": pj.get("strict_crc_all_match_base897"),
                "selected_default_metrics": sel_ev.get("selected_default_metrics"),
                "real_dso_paired": pj.get("real_dso_paired"),
                "ab_split_ablation": pj.get("ab_split_ablation"),
            }
            mat_s = (pj.get("transport_matrix") or {}).get("harin_sordup", {})
            g.numbers["roofline_witness_harin_sordup"] = {
                "scoreable": False,
                "note": "Uncertified rows stay unscoreable until m0-roof + Astra freeze (ADR-0004/ADR-0006 §4).",
                "strict_B1": mat_s.get("strict", {}).get("B1", {}),
                "strict_B8": mat_s.get("strict", {}).get("B8", {}),
                "prod_B1": mat_s.get("prod", {}).get("B1", {}),
                "prod_B8": mat_s.get("prod", {}).get("B8", {}),
                "prod_vs_strict_paired": mat_s.get("prod_vs_strict_paired", {}),
                "L_ms": ROOFLINE_REF["L_ms"],
                "U_ms": ROOFLINE_REF["U_ms"],
                "m0_roof_pass2_L_ms": ROOFLINE_REF["m0_roof_pass2_L_ms"],
                "m0_roof_pass2_U_strict_ms": ROOFLINE_REF["m0_roof_pass2_U_strict_ms"],
                "m0_roof_pass2_U_prod_ms": ROOFLINE_REF["m0_roof_pass2_U_prod_ms"],
            }

    finish_gate(g, args)


if __name__ == "__main__":
    main()
