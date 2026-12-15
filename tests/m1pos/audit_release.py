#!/usr/bin/env python3
"""Release DSO & SASS audit for M1-POS / M1-POS+ (lane m1b-m1pos-integrate).

Audits BOTH shipped release DSOs (libswg_host.so, libswg_host_prod.so) with validation DSOs
(val/libswg_host.so, val/libswg_host_prod.so) as positive controls:
  1. Zero embedded PTX (AOT SASS only, S1).
  2. Zero register spills / zero stack / zero local memory (STACK:0 LOCAL:0) across EVERY kernel.
  3. Compile-time mutant isolation (template<bool kMutants>):
       - Release DSOs: 0 M1PosPointFn<..., true, ...> kernels, 0 mutant factory symbols
         (make_m1pos_exec_{cpu,cuda}_mut), 0 mutant perturbation float constants in M1Pos SASS/const-bank.
       - Validation DSOs (positive control): >0 M1PosPointFn<..., true, ...> kernels, defined
         mutant factory symbols, and mutant perturbation constants present.
  4. Zero FP64 instructions in prod kM1ModeWcapProd (M1PosModeE2) SASS, with prod kM1ModeFast
     (M1PosModeE0, containing SWAN's DOUBLE SSURF) as a non-vacuous FP64 positive control.
"""
import argparse
import json
import os
import re
import subprocess
import sys

FP64_RE = re.compile(r"\b(DADD|DMUL|DFMA|DSETP|DSET|DMNMX)\b|\.F64\b|64H\b")
RES_FUNC_RE = re.compile(r"^\s*Function\s+(\S+):")
RES_LINE_RE = re.compile(
    r"REG:(\d+)\s+STACK:(\d+)\s+SHARED:(\d+)\s+LOCAL:(\d+)"
)
SASS_FUNC_RE = re.compile(r"^\s*Function\s*:\s*(\S+)")
# Mutant perturbation constants (hex encodings of float32/double constants used ONLY in kMutants=true arms):
#   sbot  : 1.0000009536743164f = 0x3f800008
#   bsbt  : 1.0000002384185791f = 0x3f800002
#   biphas: 1.0001f             = 0x3f800347
#   surf  : 1.0 + 2^-20 (f64)   = 0x3ff0000100000000 (hi32 0x3ff00001)
MUTANT_CONST_HEX = ("3f800008", "3f800002", "3f800347", "3ff00001")


def run(cmd):
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
    return p.returncode, p.stdout


def audit_ptx(path):
    rc, out = run(["cuobjdump", "--dump-ptx", path])
    # cuobjdump prints "PTX file ..." for every embedded PTX module
    ptx_files = len(re.findall(r"^\s*PTX file\b", out, re.M))
    return {"rc": rc, "ptx_files": ptx_files, "ok": rc == 0 and ptx_files == 0}


def audit_resources(path):
    rc, out = run(["cuobjdump", "--dump-resource-usage", path])
    kernels = []
    cur = None
    for ln in out.splitlines():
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
    m1_mut0 = [k for k in m1_all if "ELb0E" in k["name"]]
    m1_mut1 = [k for k in m1_all if "ELb1E" in k["name"]]
    m1_nodia = [k for k in m1_all if "level_kernel" in k["name"] and "M1FastVariantE2" in k["name"]]
    m1_dia = [k for k in m1_all if "level_kernel" in k["name"] and "M1FastVariantE1" in k["name"]]
    m1_memnl4 = [k for k in m1_all if "level_kernel" in k["name"] and "M1FastVariantE3" in k["name"]]
    xnl_2ring_tags = ("k_xnl_2ring_smem", "k_xnl_apply_dscale", "k_xnl_pullp_fallback", "k_xnl_or_work_events")
    xnl_2ring_all = [k for k in kernels if any(t in k["name"] for t in xnl_2ring_tags)]
    xnl_2ring_kmut0 = [k for k in xnl_2ring_all if "ILb0" in k["name"]]
    xnl_2ring_kmut1 = [k for k in xnl_2ring_all if "ILb1" in k["name"]]
    s2_xnl_tags = ("s2_k_xnl_filnl3", "k_xnl_hoist_prep_points")
    s2_xnl_all = [k for k in kernels if any(t in k["name"] for t in s2_xnl_tags)]
    s2_xnl_kmut0 = [k for k in s2_xnl_all if "ILb0" in k["name"]]
    s2_xnl_kmut1 = [k for k in s2_xnl_all if "ILb1" in k["name"]]
    spills = [k for k in kernels if k["stack"] > 0 or k["local"] > 0]
    max_reg_m1 = max((k["reg"] for k in m1_all), default=0)
    return {
        "rc": rc,
        "total_kernels": len(kernels),
        "m1pos_kernels": len(m1_all),
        "m1pos_kmut0": len(m1_mut0),
        "m1pos_kmut1": len(m1_mut1),
        "m1pos_nodia_max_reg": max((k["reg"] for k in m1_nodia), default=0),
        "m1pos_dia_max_reg": max((k["reg"] for k in m1_dia), default=0),
        "m1pos_memnl4_max_reg": max((k["reg"] for k in m1_memnl4), default=0),
        "xnl_2ring_kernels": len(xnl_2ring_all),
        "xnl_2ring_kmut0": len(xnl_2ring_kmut0),
        "xnl_2ring_kmut1": len(xnl_2ring_kmut1),
        "xnl_2ring_max_reg": max((k["reg"] for k in xnl_2ring_all), default=0),
        "s2_xnl_kernels": len(s2_xnl_all),
        "s2_xnl_kmut0": len(s2_xnl_kmut0),
        "s2_xnl_kmut1": len(s2_xnl_kmut1),
        "spill_kernels": len(spills),
        "spills": spills[:10],
        "max_reg_m1pos": max_reg_m1,
        "m1pos_regs": {k["name"]: k["reg"] for k in m1_all},
        "ok": rc == 0 and len(m1_all) > 0 and len(xnl_2ring_all) > 0 and len(spills) == 0,
    }


def audit_nm(path):
    rc, out = run(["nm", "-C", path])
    mut_cpu = 0
    mut_cuda = 0
    kmut1_syms = 0
    kmut0_syms = 0
    xnl_val_impl_defined = 0
    xnl_val_impl_weak_undef = 0
    for ln in out.splitlines():
        parts = ln.split(None, 2)
        if len(parts) >= 2 and len(parts[0]) == 1:
            sym_type = parts[0]
            sym_name = " ".join(parts[1:])
        elif len(parts) >= 3:
            sym_type, sym_name = parts[1], parts[2]
        else:
            continue
        if "xnl_2ring_cuda_launch_val_impl" in sym_name:
            if sym_type == "w":
                xnl_val_impl_weak_undef += 1
            elif sym_type in ("T", "t", "W"):
                xnl_val_impl_defined += 1
        if sym_type in ("U", "w"):
            continue
        if "make_m1pos_exec_cpu_mut" in sym_name:
            mut_cpu += 1
        if "make_m1pos_exec_cuda_mut" in sym_name:
            mut_cuda += 1
        if "M1PosPointFn" in sym_name:
            if ", true, (swg::M1PosMode)" in sym_name:
                kmut1_syms += 1
            elif ", false, (swg::M1PosMode)" in sym_name:
                kmut0_syms += 1
    return {
        "rc": rc,
        "mut_cpu_factories": mut_cpu,
        "mut_cuda_factories": mut_cuda,
        "m1pos_kmut1_host_syms": kmut1_syms,
        "m1pos_kmut0_host_syms": kmut0_syms,
        "xnl_val_impl_defined": xnl_val_impl_defined,
        "xnl_val_impl_weak_undef": xnl_val_impl_weak_undef,
    }


def audit_sass_and_const(path):
    rc_s, sass = run(["cuobjdump", "--dump-sass", path])
    rc_e, elf = run(["cuobjdump", "--dump-elf", path])
    cur = None
    per_fn_fp64 = {}
    per_fn_mut_imm = {}
    for ln in sass.splitlines():
        m = SASS_FUNC_RE.match(ln)
        if m:
            cur = m.group(1)
            if "M1PosPointFn" in cur:
                per_fn_fp64.setdefault(cur, 0)
                per_fn_mut_imm.setdefault(cur, 0)
            continue
        if cur is not None and "M1PosPointFn" in cur:
            if FP64_RE.search(ln):
                per_fn_fp64[cur] += 1
            lo = ln.lower()
            for hx in MUTANT_CONST_HEX:
                if ("0x" + hx) in lo:
                    per_fn_mut_imm[cur] += 1

    # Also scan ELF constant bank (.nv.constant*) sections belonging to M1PosPointFn kernels
    const_hits = {}
    cur_sec = None
    in_m1_const = False
    for ln in elf.splitlines():
        if ln.startswith(".nv.constant"):
            cur_sec = ln.strip()
            in_m1_const = "M1PosPointFn" in cur_sec
            continue
        if ln.startswith(".") and not ln.startswith(".nv.constant"):
            in_m1_const = False
            continue
        if in_m1_const:
            lo = ln.lower()
            for hx in MUTANT_CONST_HEX:
                if hx in lo:
                    const_hits[hx] = const_hits.get(hx, 0) + 1

    wcap_prod_fns = {k: v for k, v in per_fn_fp64.items() if "M1PosModeE2" in k}
    fast_fns = {k: v for k, v in per_fn_fp64.items() if "M1PosModeE0" in k}
    mut_imm_total = sum(per_fn_mut_imm.values())
    return {
        "rc": max(rc_s, rc_e),
        "wcap_prod_kernels": len(wcap_prod_fns),
        "wcap_prod_fp64_insns": sum(wcap_prod_fns.values()),
        "fast_kernels": len(fast_fns),
        "fast_fp64_insns": sum(fast_fns.values()),
        "m1pos_mut_imm_hits": mut_imm_total,
        "m1pos_const_bank_mut_hits": const_hits,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build-cuda", required=True)
    ap.add_argument("--json", default="")
    args = ap.parse_args()

    b = args.build_cuda
    targets = {
        "rel_strict": (os.path.join(b, "libswg_host.so"), False, False),
        "rel_prod": (os.path.join(b, "libswg_host_prod.so"), False, True),
        "val_strict": (os.path.join(b, "val", "libswg_host.so"), True, False),
        "val_prod": (os.path.join(b, "val", "libswg_host_prod.so"), True, True),
    }

    report = {"ok": True, "targets": {}, "failures": []}
    for label, (path, is_val, is_prod) in targets.items():
        if not os.path.exists(path):
            report["ok"] = False
            report["failures"].append(f"missing {label}: {path}")
            continue
        ptx = audit_ptx(path)
        res = audit_resources(path)
        nms = audit_nm(path)
        sas = audit_sass_and_const(path)
        checks = {}
        checks["zero_ptx"] = ptx["ok"]
        checks["zero_spills_stack_lmem"] = res["ok"]
        if not is_val:
            checks["zero_kmut1_kernels"] = res["m1pos_kmut1"] == 0 and res["m1pos_kmut0"] >= 18
            checks["zero_mut_factories"] = nms["mut_cpu_factories"] == 0 and nms["mut_cuda_factories"] == 0
            checks["zero_kmut1_host_syms"] = nms["m1pos_kmut1_host_syms"] == 0 and nms["m1pos_kmut0_host_syms"] > 0
            checks["zero_mut_consts_in_sass_and_cbank"] = (
                sas["m1pos_mut_imm_hits"] == 0 and len(sas["m1pos_const_bank_mut_hits"]) == 0
            )
            checks["xnl_zero_kmut1_kernels"] = (
                res["xnl_2ring_kmut1"] == 0 and res["s2_xnl_kmut1"] == 0 and res["xnl_2ring_kmut0"] >= 3
            )
            checks["xnl_val_impl_weak_undef_only"] = (
                nms["xnl_val_impl_defined"] == 0 and nms["xnl_val_impl_weak_undef"] >= 1
            )
        else:
            checks["val_posctrl_has_kmut1_kernels"] = res["m1pos_kmut1"] >= 18 and res["m1pos_kmut0"] >= 18
            checks["val_posctrl_has_mut_factories"] = nms["mut_cpu_factories"] > 0 and nms["mut_cuda_factories"] > 0
            checks["val_posctrl_has_kmut1_host_syms"] = nms["m1pos_kmut1_host_syms"] > 0
            checks["val_posctrl_has_mut_consts"] = (
                sas["m1pos_mut_imm_hits"] > 0 or len(sas["m1pos_const_bank_mut_hits"]) > 0
            )
            checks["val_posctrl_xnl_has_kmut1_kernels"] = res["xnl_2ring_kmut1"] >= 3 and res["xnl_2ring_kmut0"] >= 3
            checks["val_posctrl_xnl_val_impl_defined"] = nms["xnl_val_impl_defined"] >= 1
        if is_prod:
            checks["prod_wcap_zero_fp64"] = sas["wcap_prod_kernels"] >= 6 and sas["wcap_prod_fp64_insns"] == 0
            checks["prod_fast_posctrl_has_fp64"] = sas["fast_kernels"] >= 6 and sas["fast_fp64_insns"] > 0

        t_ok = all(checks.values())
        if not t_ok:
            report["ok"] = False
            for ck, cv in checks.items():
                if not cv:
                    report["failures"].append(f"{label}.{ck}")
        report["targets"][label] = {
            "path": path,
            "ok": t_ok,
            "checks": checks,
            "ptx": ptx,
            "resources": {k: v for k, v in res.items() if k != "m1pos_regs"},
            "nm": nms,
            "sass": sas,
        }

    txt = json.dumps(report, indent=2, sort_keys=True)
    if args.json:
        os.makedirs(os.path.dirname(os.path.abspath(args.json)), exist_ok=True)
        with open(args.json, "w") as f:
            f.write(txt + "\n")
    print(txt)
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
