#!/usr/bin/env python3
"""Release audit of the coastal slice (lane m1b-coastal-core).

  audit_release.py <build_cuda_dir> --out <json> [--expect-fail <dso> ...]

1. ptxas resources of src/point/coastal_exec_cuda.cu in the strict (swgcore) and prod (swgcore_prod) builds:
   the exact compile commands of compile_commands.json plus -Xptxas=-v; every entry 0 spill stores / loads.
2. release DSOs libswg_host.so (strict) and libswg_host_prod.so (prod): 0 PTX (cuobjdump --dump-ptx), 0 validation
   hook strings (the release list FORBIDDEN_RELEASE_STRINGS of tests/tmpl/gate_m1a_tmpl.py), and the coastal
   point kernels present in the SASS of both.
3. gate-mutant isolation (Block-1 r1 Class A; ADR-0006 §4), on the native code of both release DSOs:
   a. every CoastalPointFn kernel in the SASS (cuobjdump --dump-sass, names demangled) is the kMutants = false
      instantiation, none is the true one (the mutant arms exist only under `if constexpr (kMutants)`: a discarded
      statement is not instantiated, C++17 [stmt.if]/2);
   b. 0 SASS instructions with the SBOT mutant multiplier 1 + 2^-20 (FMUL32I ... 1.0000009536743164062) anywhere,
      0 with the coastal BSBT mutant multiplier 1 + 2^-22 (1.0000002384185791) in a coastal kernel, 0 SSURF mutant
      DOUBLE 1 + 2^-20 (0x3ff0000010000000) in the constant banks of a coastal kernel;
   c. host code (nm -C): 0 CoastalPointFn<..., true> instantiations, the mutant factories make_cexec_*_mut undefined;
   d. negative controls: the validation DSOs build/cuda/val/libswg_host[_prod].so (they link swg_coastal_val[_prod])
      and every --expect-fail binary (e.g. the pre-r1 release DSOs) must FAIL the same mutant-free predicate; per
      kernel family the validation true-kernel carries all three signatures (SBOT, BSBT, SSURF double), the paired
      release false-kernel none, and their SASS differs (the scan sees the arms where they exist).
Exit 0 = all checks pass, 1 = a check failed, 2 = usage / tool failure.
"""
import hashlib
import json
import os
import re
import shlex
import struct
import subprocess
import sys
import tempfile

FORBIDDEN = ("SWG_ADMIT", "SWG_M1A_MUTANT", "SWG_M1A_ORDER", "SWG_M1A_FAIL_ITER", "SWG_BRIDGE_AUDIT", "SWG_TEST_SEAM",
             "SWG_FAULT", "SWG_SPILL", "spill_phase", "run_spill_validation")
# Informational only: dead literals of the session mutant dispatch in tsession.cpp (main has "mutant-", "early-task",
# ...): the release validation_hooks() stub never returns a mutant, and the coastal mutant executor is not linked.
INFO_LITERALS = ("mutant-", "early-task", "drop-edge")
# SASS signatures of the mutant arms (coastal_point.h): SBOT f * real(1.00000095367431640625), coastal_action_bin
# fxy1 * real(1.0000002384185791). The transport slice keeps its own BSBT arm in transport_action.h (texec kernels,
# outside this lane): it is counted for information, not judged here.
RE_SBOT_IMM = re.compile(r"1\.000000953674316")
RE_BSBT_IMM = re.compile(r"1\.000000238418579")
# SSURF arm ss.temp2 * (1.0 + 0x1p-20): a DOUBLE literal, materialised in a constant bank (lo word, hi word)
SURF_DBL_WORDS = struct.unpack("<II", struct.pack("<d", 1.0 + 2.0 ** -20))


def sh(cmd, cwd=None, timeout=600, inp=None):
    p = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout, input=inp)
    return p.returncode, p.stdout + p.stderr


def tool(cmd, timeout=600, inp=None):
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, input=inp)
    if p.returncode != 0:
        print("tool failure: %s\n%s" % (" ".join(cmd), p.stderr[-2000:]), file=sys.stderr)
        sys.exit(2)
    return p.stdout


def ptxas(build, objdir):
    cc = json.load(open(os.path.join(build, "compile_commands.json")))
    res = {}
    for e in cc:
        if not e["file"].endswith("src/point/coastal_exec_cuda.cu"):
            continue
        out = e.get("output", e["command"])
        if "swg_coastal_val" in out:  # validation-only mutant executors: not a release object
            continue
        prof = "prod" if "swgcore_prod.dir" in out else "strict"
        args = shlex.split(e["command"])
        i = args.index("-o")
        with tempfile.TemporaryDirectory(prefix="swg_m1bcc_ptxas_") as td:
            args[i + 1] = os.path.join(td, "o.o")
            rc, out = sh(args + ["-Xptxas=-v"], cwd=e["directory"])
        if rc != 0:
            print(out[-3000:], file=sys.stderr)
            sys.exit(2)
        ents, cur = {}, None
        for line in out.splitlines():
            m = re.search(r"Compiling entry function '([^']+)' for '(sm_\d+)'", line)
            if m:
                cur = m.group(1)
                ents[cur] = {"arch": m.group(2), "regs": 0, "stack": 0, "spill_stores": 0, "spill_loads": 0}
                continue
            if cur is None:
                continue
            m = re.search(r"(\d+) bytes stack frame,\s*(\d+) bytes spill stores,\s*(\d+) bytes spill loads", line)
            if m:
                ents[cur].update(stack=int(m.group(1)), spill_stores=int(m.group(2)), spill_loads=int(m.group(3)))
            m = re.search(r"Used (\d+) registers", line)
            if m:
                ents[cur]["regs"] = int(m.group(1))
        res[prof] = ents
    return res


def demangle(names):
    if not names:
        return {}
    out = tool(["c++filt"], inp="\n".join(names) + "\n").splitlines()
    return dict(zip(names, out))


def sass_functions(path):
    sass = tool(["cuobjdump", "--dump-sass", path], timeout=600)
    parts = re.split(r"\n\s*Function : (\S+)\n", sass)
    return {parts[i]: parts[i + 1] for i in range(1, len(parts), 2)}


def const_banks(path):
    """Constant-bank words of each kernel from cuobjdump -elf (.nv.constant<N>.<kernel> sections)."""
    elf = tool(["cuobjdump", "-elf", path], timeout=600)
    banks, cur = {}, None
    word_row = re.compile(r"^(\s*0x[0-9a-fA-F]{8})+\s*$")
    for line in elf.splitlines():
        m = re.match(r"^\.nv\.constant\d+\.(\S+)$", line.strip())
        if m:
            cur = m.group(1)
            banks.setdefault(cur, [])
            continue
        if cur is not None and word_row.match(line):
            banks[cur].extend(int(w, 16) for w in re.findall(r"0x([0-9a-fA-F]{8})", line))
        elif line.strip():
            cur = None
    return banks


def has_pair(words, lo, hi):
    return any(words[i] == lo and words[i + 1] == hi for i in range(len(words) - 1))


def kernel_family(dem):
    """Kernel identity without the kMutants flag (to pair a release false-kernel with its validation true-kernel)."""
    return re.sub(r"CoastalPointFn<([^<>]*), (true|false)>", r"CoastalPointFn<\1>", dem)


def mutant_scan(path):
    """Mutant evidence in the native code and host symbols of one DSO."""
    funcs = sass_functions(path)
    dem = demangle(list(funcs))
    coastal = {m: d for m, d in dem.items() if "CoastalPointFn<" in d}
    true_k = sorted(d for d in coastal.values() if re.search(r"CoastalPointFn<[^<>]*, true>", d))
    false_k = sorted(d for d in coastal.values() if re.search(r"CoastalPointFn<[^<>]*, false>", d))
    sbot_any = [l.strip() for b in funcs.values() for l in b.splitlines() if RE_SBOT_IMM.search(l)]
    bsbt_coastal = [l.strip() for m in coastal for l in funcs[m].splitlines() if RE_BSBT_IMM.search(l)]
    bsbt_other = sum(1 for m, b in funcs.items() if m not in coastal for l in b.splitlines() if RE_BSBT_IMM.search(l))
    banks = const_banks(path)
    surf_dbl = sorted(dem.get(k, k)[:160] for k, w in banks.items() if k in coastal and has_pair(w, *SURF_DBL_WORDS))
    # per coastal kernel: mutant signatures and a hash of its SASS body (pairing release false- with validation true-kernels)
    per_kernel = {}
    for m, d in coastal.items():
        body = funcs[m]
        per_kernel[kernel_family(d) + ("|true" if d in true_k else "|false")] = {
            "sbot": sum(1 for l in body.splitlines() if RE_SBOT_IMM.search(l)),
            "bsbt": sum(1 for l in body.splitlines() if RE_BSBT_IMM.search(l)),
            "surf_dbl": int(has_pair(banks.get(m, []), *SURF_DBL_WORDS)),
            "sass_sha256": hashlib.sha256(re.sub(r"/\*[0-9a-f]{4,}\*/", "", body).encode()).hexdigest()[:16]}
    nm = tool(["nm", "-C", path], timeout=300).splitlines()
    host_true = sum(1 for l in nm if re.search(r"CoastalPointFn<[^<>]*, true>", l))
    fac = {}
    for f in ("make_cexec_cpu_mut", "make_cexec_cuda_mut"):
        types = sorted({l.split()[-2] for l in nm if l.endswith(" swg::" + f + "()")})
        fac[f] = types  # 'w' = weak undefined (release), 't'/'T'/'W' = defined
    fac_defined = any(t not in ("w", "U", "v") for ts in fac.values() for t in ts)
    r = {"path": path, "sass_functions": len(funcs), "coastal_point_kernels": len(coastal),
         "coastal_false_kernels": len(false_k), "coastal_true_kernels": len(true_k), "true_kernel_names": true_k[:12],
         "sbot_mutant_imm_instructions": len(sbot_any), "sbot_examples": sbot_any[:6],
         "bsbt_mutant_imm_in_coastal": len(bsbt_coastal), "bsbt_imm_outside_coastal_info": bsbt_other,
         "surf_mutant_double_in_const_bank": len(surf_dbl), "surf_kernels": surf_dbl[:6], "const_bank_sections": len(banks),
         "host_true_instantiations": host_true, "mutant_factories": fac, "mutant_factories_defined": fac_defined,
         "kernels": per_kernel}
    r["mutant_free"] = (len(true_k) == 0 and len(sbot_any) == 0 and len(bsbt_coastal) == 0 and len(surf_dbl) == 0 and host_true == 0
                        and not fac_defined and len(coastal) > 0 and len(false_k) == len(coastal))
    return r


def dso(path):
    info = {"path": path}
    rc, ptx = sh(["cuobjdump", "--dump-ptx", path], timeout=120)
    info["ptx_version_count"] = len(re.findall(r"\.version\b", ptx))
    blob = open(path, "rb").read()
    info["forbidden_strings"] = {s: blob.count(s.encode()) for s in FORBIDDEN}
    info["info_literals"] = {s: blob.count(s.encode()) for s in INFO_LITERALS}
    return info


def main():
    a = sys.argv[1:]
    if len(a) < 3 or a[1] != "--out" or (len(a) > 3 and a[3] != "--expect-fail"):
        print(__doc__, file=sys.stderr)
        return 2
    build, out, expect_fail = a[0], a[2], a[4:]
    doc = {"tool": "audit_release", "build": os.path.abspath(build), "checks": {}}
    pt = ptxas(build, build)
    doc["ptxas"] = pt
    spills = {p: sum(e["spill_stores"] + e["spill_loads"] for e in ents.values()) for p, ents in pt.items()}
    stacks = {p: max((e["stack"] for e in ents.values()), default=0) for p, ents in pt.items()}
    doc["checks"]["ptxas_both_profiles_compiled"] = sorted(pt) == ["prod", "strict"] and all(len(v) > 0 for v in pt.values())
    doc["checks"]["ptxas_zero_spills"] = all(v == 0 for v in spills.values())
    doc["spill_bytes"], doc["max_stack_bytes"] = spills, stacks
    rel = {}
    for name in ("libswg_host.so", "libswg_host_prod.so"):
        d = dso(os.path.join(build, name))
        d["mutants"] = rel[name] = mutant_scan(os.path.join(build, name))
        doc[name] = d
        mz = d["mutants"]
        doc["checks"][name + ":zero_ptx"] = d["ptx_version_count"] == 0
        doc["checks"][name + ":zero_hook_strings"] = all(v == 0 for v in d["forbidden_strings"].values())
        doc["checks"][name + ":coastal_point_kernels_present"] = mz["coastal_point_kernels"] >= 6
        doc["checks"][name + ":sass_only_kmutants_false_kernels"] = mz["coastal_true_kernels"] == 0 and mz["coastal_false_kernels"] == mz["coastal_point_kernels"]
        doc["checks"][name + ":sass_zero_mutant_multipliers"] = (mz["sbot_mutant_imm_instructions"] == 0 and mz["bsbt_mutant_imm_in_coastal"] == 0
                                                                 and mz["surf_mutant_double_in_const_bank"] == 0 and mz["const_bank_sections"] > 0)
        doc["checks"][name + ":host_zero_mutant_instantiations_factories_unresolved"] = mz["host_true_instantiations"] == 0 and not mz["mutant_factories_defined"]
    # negative controls: the validation DSOs carry the mutant arms and must fail the same predicate
    for vname, rname in (("val/libswg_host.so", "libswg_host.so"), ("val/libswg_host_prod.so", "libswg_host_prod.so")):
        v = mutant_scan(os.path.join(build, vname))
        doc["negative_control:" + vname] = v
        doc["checks"]["negative_control:%s_fails_mutant_free" % vname] = (not v["mutant_free"] and v["coastal_true_kernels"] >= 6
                                                                          and v["sbot_mutant_imm_instructions"] >= 6 and v["mutant_factories_defined"]
                                                                          and v["host_true_instantiations"] > 0)
        rk, pairs = rel[rname]["kernels"], {}
        for fam_t, kv in v["kernels"].items():
            if fam_t.endswith("|true"):
                fam = fam_t[:-5]
                pairs[fam[:120]] = {"validation_true": kv, "release_false": rk.get(fam + "|false")}
        doc["differential:" + vname] = pairs
        doc["checks"]["differential:%s_true_kernels_carry_arms_release_pairs_none" % vname] = (len(pairs) >= 6 and all(
            p["release_false"] is not None and min(p["validation_true"][k] for k in ("sbot", "bsbt", "surf_dbl")) > 0
            and max(p["release_false"][k] for k in ("sbot", "bsbt", "surf_dbl")) == 0
            and p["validation_true"]["sass_sha256"] != p["release_false"]["sass_sha256"] for p in pairs.values()))
    for i, path in enumerate(expect_fail):
        v = mutant_scan(path)
        doc["expect_fail:%d" % i] = v
        doc["checks"]["expect_fail:%s_fails_mutant_free" % os.path.basename(os.path.dirname(path)) + "/" + os.path.basename(path)] = not v["mutant_free"]
    doc["pass"] = all(doc["checks"].values())
    json.dump(doc, open(out, "w"), indent=1)
    for k, v in doc["checks"].items():
        print(f"{'ok  ' if v else 'FAIL'} {k}")
    print(f"audit_release: spills {spills} max stack {stacks} -> {'PASS' if doc['pass'] else 'FAIL'}")
    return 0 if doc["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
