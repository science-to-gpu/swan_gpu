#!/usr/bin/env python3
"""Pre-registered gate for lane m1a-tmpl (ADR-0006 §§1, 3, 4 + ADR-0002 §5 rows 9 & 13).

Modes:
  scripts/gate_m1a_tmpl.sh --fast [--out DIR] [--with-timing]
      <= 3 min author gate (incremental builds, full m1a-tmpl test suite, executor/layout parity,
      PTX/SASS/ptxas audits, strict+prod DSO audits, separate-process prod-vs-strict GPU diff,
      D1 field tools, relocated runtime + S1 cold start, disk hygiene).
  scripts/gate_m1a_tmpl.sh [--out DIR] [--control-rev REV]
      Full clean-checkout merge gate: runs full original strict transport gate (tests/m1a/gate_m1a.py),
      nested m1a-exec/M0 checks, all m1a-tmpl checks, paired non-regression timing on immutable detached
      checkouts (control REV vs HEAD, N=12 balanced AB/BA pairs on idle locked GPU at B=1 & B=8,
      two-sided 95% Student-t CI upper ratio <= 1.05), disk hygiene, and clean-tree verification.

All host settings (SWG_DATA, SWG_CPUS, SWG_CPUS_TIMING, SWG_CUDA_ARCH) come from scripts/host.sh.
"""
import argparse
import concurrent.futures
import datetime
import json
import math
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
        sys.exit(f"gate_m1a_tmpl.py: {name} is not set — run via scripts/gate_m1a_tmpl.sh")
    return v


DATA = env_req("SWG_DATA")
CPUS = env_req("SWG_CPUS")
CPUS_TIMING = env_req("SWG_CPUS_TIMING")
ARCH_NUM = env_req("SWG_CUDA_ARCH")
ARCH = f"sm_{ARCH_NUM}"
MODERN_ARCH = "120"
NPROC = str(min(4, max(1, len([c for c in CPUS.split(",") if c.strip()]))))
PIN = ["nice", "-n", "19", "taskset", "-c", CPUS]
LANE = "m1a-tmpl"

# Pre-registered non-regression timing parameters (ADR-0006 §4)
TIMING_DECK = "m1a_harin_sordup"
TIMING_PAIRS = 12
TIMING_FORCE = 20
TIMING_CI95_UPPER_MAX = 1.05
# Two-sided 95% Student-t critical value for df = 1..30 (exact)
T_CRIT_95 = {
    1: 12.706205, 2: 4.302653, 3: 3.182446, 4: 2.776445, 5: 2.570582,
    6: 2.446912, 7: 2.364624, 8: 2.306004, 9: 2.262157, 10: 2.228139,
    11: 2.200985, 12: 2.178813, 13: 2.160369, 14: 2.144787, 15: 2.131450,
    16: 2.119905, 17: 2.109816, 18: 2.100922, 19: 2.093024, 20: 2.085963,
    24: 2.063899, 29: 2.045230, 30: 2.042272,
}
IDLE_UTIL_MAX = 10.0

FORBIDDEN_RELEASE_STRINGS = (
    "SWG_ADMIT",
    "SWG_M1A_MUTANT",
    "SWG_M1A_ORDER",
    "SWG_M1A_FAIL_ITER",
    "SWG_BRIDGE_AUDIT",
    "SWG_TEST_SEAM",
    "SWG_FAULT",
    "SWG_SPILL",
    "SpillPhase",
    "spill_phase",
    "run_spill_validation",
)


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


class Gate:
    def __init__(self, root, out, fast):
        self.root = os.path.abspath(root)
        self.out = os.path.abspath(out)
        self.fast = bool(fast)
        self.work = os.path.join(self.out, "fast_work" if fast else "tmpl_work")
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
        print(f"[gate-tmpl] {name:<64s} {'PASS' if ok else 'FAIL'}", flush=True)
        return bool(ok)

    def mutant(self, name, killed, evidence=None):
        self.mutants[name] = {"killed": bool(killed), "evidence": evidence}
        print(f"[gate-tmpl] mutant {name:<57s} {'KILLED' if killed else 'SURVIVED'}", flush=True)
        return bool(killed)

    def gpu_batch(self, tag, jobs, timeout=1800):
        """Run a list of (job_name, argv, env_dict) under ONE scripts/gpu_run.sh lock hold."""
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
    """Ensure external/swan4151/swan4151 exists in g.root (auto-symlink from main repo common dir if in a detached worktree)."""
    ext_swan = g.p("external", "swan4151", "swan4151")
    if os.path.isdir(ext_swan):
        return True, "present"
    ext_path = g.p("external")
    if os.path.lexists(ext_path):
        return False, f"{ext_path} exists but lacks swan4151/swan4151"
    rc, cdir = sh(["git", "-C", g.root, "rev-parse", "--git-common-dir"], timeout=30)
    if rc == 0 and cdir.strip():
        common = os.path.abspath(os.path.join(g.root, cdir.strip()))
        main_root = os.path.dirname(common)
        cand = os.path.join(main_root, "external")
        if os.path.isdir(os.path.join(cand, "swan4151", "swan4151")):
            os.symlink(cand, ext_path)
            return True, f"symlinked {ext_path} -> {cand}"
    return False, f"missing {ext_swan} (run scripts/fetch_swan.sh or symlink external/)"


def ensure_fixtures(g, decks, build_cuda, build_cpu):
    """Generate fresh oracle savepoints (for bsbt) and capsules (for requested decks) into g.work."""
    oracle_ser = g.p("oracle", "build", "serial", "swan.exe")
    oracle_inst = g.p("oracle", "build", "inst", "swan.exe")
    if not os.path.exists(oracle_ser) or not os.path.exists(oracle_inst):
        for v in ("serial", "inst"):
            rc, o = sh(PIN + [g.p("scripts", "build_oracle.sh"), v], timeout=1800, cwd=g.root)
            if rc != 0:
                return False, f"scripts/build_oracle.sh {v} failed (rc={rc}): {tail(o)}"
    swangpu_val = os.path.join(build_cuda, "val", "host", "swangpu")
    if not os.path.exists(swangpu_val):
        swangpu_val = os.path.join(build_cpu, "val", "host", "swangpu")
    if not os.path.exists(swangpu_val):
        return False, f"missing val/host/swangpu in {build_cuda} and {build_cpu}"

    caps_dir = g.w("caps")
    fx_dir = g.w("fx")
    os.makedirs(caps_dir, exist_ok=True)
    os.makedirs(fx_dir, exist_ok=True)

    for deck in decks:
        cap_path = os.path.join(caps_dir, f"{deck}.0001.swgc")
        if not os.path.exists(cap_path):
            run_dir = g.w("cap_run", deck)
            rm_tree(run_dir)
            rc, o = sh(PIN + [g.p("tests", "m1a", "run_host.sh"), swangpu_val, deck, run_dir],
                       env={"SWG_BACKEND": "cpu", "SWG_CAPSULE": os.path.join(caps_dir, deck), "SWG_CAPSULE_MAX": "2", "SWG_ADMIT": "none"},
                       timeout=300, cwd=g.root)
            rm_tree(run_dir)
            if rc != 0 or not os.path.exists(cap_path):
                return False, f"capsule capture failed for {deck} (rc={rc}): {tail(o)}"

        if deck == "m1a_harin_bsbt":
            sp_path = g.w("fixtures", deck, "sp.swgsp")
            if not os.path.exists(sp_path):
                rc, o = sh(PIN + [g.p("tests", "m1a", "mkfixtures.sh"), deck],
                           env={"SWG_M1A_ROOT": g.work}, timeout=600, cwd=g.root)
                if rc != 0 or not os.path.exists(sp_path):
                    return False, f"mkfixtures.sh failed for {deck} (rc={rc}): {tail(o)}"
    return True, {"caps": caps_dir, "fixtures": g.w("fixtures")}


def sm61_theoretical_occupancy(regs, static_smem, threads_per_block):
    """Exact theoretical occupancy on Pascal sm_61 (65536 regs/SM, 256-reg warp alloc, 2048 th/SM, 32 blk/SM, 48 KiB SMEM)."""
    warps_per_blk = max(1, (threads_per_block + 31) // 32)
    regs_per_warp = ((regs * 32 + 255) // 256) * 256
    max_warps_reg = (65536 // max(256, regs_per_warp)) if regs > 0 else 64
    blks_reg = max_warps_reg // warps_per_blk
    blks_th = 2048 // max(1, threads_per_block)
    blks_smem = (49152 // static_smem) if static_smem > 0 else 32
    active_blks = max(0, min(32, blks_reg, blks_th, blks_smem))
    active_warps = min(64, active_blks * warps_per_blk)
    return {"active_blocks_per_sm": active_blks, "active_warps_per_sm": active_warps, "occupancy_pct": round(100.0 * active_warps / 64.0, 2)}


def parse_ptxas_verbose(stderr_text):
    """Parse nvcc -Xptxas=-v output into per-entry resource dict."""
    entries = {}
    cur = None
    for line in stderr_text.splitlines():
        m = re.search(r"Compiling entry function '([^']+)' for '([^']+)'", line)
        if m:
            cur = m.group(1)
            entries[cur] = {"arch": m.group(2), "regs": 0, "stack_bytes": 0, "spill_stores": 0, "spill_loads": 0, "smem_bytes": 0, "cmem0_bytes": 0}
            continue
        if cur is None:
            continue
        m = re.search(r"Used (\d+) registers", line)
        if m:
            entries[cur]["regs"] = int(m.group(1))
        m = re.search(r"(\d+) bytes smem", line)
        if m:
            entries[cur]["smem_bytes"] = int(m.group(1))
        m = re.search(r"(\d+) bytes cmem\[0\]", line)
        if m:
            entries[cur]["cmem0_bytes"] = int(m.group(1))
        m = re.search(r"(\d+) bytes stack frame,\s*(\d+) bytes spill stores,\s*(\d+) bytes spill loads", line)
        if m:
            entries[cur]["stack_bytes"] = int(m.group(1))
            entries[cur]["spill_stores"] = int(m.group(2))
            entries[cur]["spill_loads"] = int(m.group(3))
    for name, info in entries.items():
        if "WarpLane" in name or "BlockLane" in name or "transpose_bins_kernel" in name or "t_level_kernel" in name:
            th = 128
        else:
            th = 256
        info["threads_per_block_ref"] = th
        if ARCH_NUM == "61":
            info["sm61"] = sm61_theoretical_occupancy(info["regs"], info["smem_bytes"], th)
    return entries


def collect_ptxas_accounting(g, build_cuda, control_rev="c40fe77"):
    """Compile texec_cuda.cu and backend_cuda.cu with -Xptxas=-v for strict, prod, and matched control; record cubin sizes."""
    res = {"arch": ARCH, "control_commit": control_rev, "entries": {"strict": {}, "prod": {}, "control_strict": {}}, "cubin_bytes": {}}
    with tempfile.TemporaryDirectory() as td:
        tasks = []
        for prof, flags in (
            ("strict", ["--fmad=false"]),
            ("prod", ["--fmad=true", "-DSWG_FP_PROFILE_PROD=1", "-DSWG_MATH_PROD=1"]),
        ):
            for src in ("src/point/texec_cuda.cu", "src/backend/backend_cuda.cu"):
                obj = os.path.join(td, f"{prof}_{os.path.basename(src)}.o")
                cmd = PIN + ["nvcc", "-c", "-std=c++17", "-O3", f"-arch={ARCH}", "-DSWG_ENABLE_CUDA=1",
                             f"-I{g.p('src')}", "-Xptxas=-v", *flags, g.p(src), "-o", obj]
                tasks.append((prof, os.path.basename(src), cmd))
        # Also compile matched control_rev texec_cuda.cu for apples-to-apples ptxas comparison
        ctrl_src_dir = os.path.join(td, "ctrl")
        os.makedirs(ctrl_src_dir, exist_ok=True)
        rc_arc, _ = sh(["bash", "-c", f"git -C {shq(g.root)} archive {shq(control_rev)} src/ | tar -x -C {shq(ctrl_src_dir)}"], timeout=60)
        if rc_arc == 0 and os.path.exists(os.path.join(ctrl_src_dir, "src", "point", "texec_cuda.cu")):
            obj_c = os.path.join(td, "ctrl_texec_cuda.cu.o")
            cmd_c = PIN + ["nvcc", "-c", "-std=c++17", "-O3", f"-arch={ARCH}", "-DSWG_ENABLE_CUDA=1",
                           f"-I{os.path.join(ctrl_src_dir, 'src')}", "-Xptxas=-v", "--fmad=false",
                           os.path.join(ctrl_src_dir, "src", "point", "texec_cuda.cu"), "-o", obj_c]
            tasks.append(("control_strict", "texec_cuda.cu", cmd_c))
        with concurrent.futures.ThreadPoolExecutor(max_workers=int(NPROC)) as pool:
            futs = [(prof, bsrc, pool.submit(sh, cmd, None, 300, g.root)) for prof, bsrc, cmd in tasks]
            for prof, bsrc, fut in futs:
                rc, o = fut.result()
                if rc != 0:
                    return False, f"ptxas compile failed ({prof} {bsrc}): {tail(o)}"
                res["entries"][prof][bsrc] = parse_ptxas_verbose(o)
    # Record .nv_fatbin section sizes in both release DSOs
    for prof, lib in (("strict", os.path.join(build_cuda, "libswg_host.so")),
                      ("prod", os.path.join(build_cuda, "libswg_host_prod.so"))):
        rc, o = sh(["readelf", "-SW", lib], timeout=30)
        fatbin = 0
        for line in o.splitlines():
            if ".nv_fatbin" in line:
                parts = line.split()
                for i, tok in enumerate(parts):
                    if tok == ".nv_fatbin" and i + 4 < len(parts):
                        try:
                            fatbin = int(parts[i + 4], 16)
                        except ValueError:
                            pass
        res["cubin_bytes"][prof] = {"dso_file_bytes": os.path.getsize(lib), "nv_fatbin_bytes": fatbin}
    return True, res


def audit_ptx_and_dso(g, build_cuda):
    """Audit sm_<ARCH>/sm_120 queue PTX, G=1 zero case_group/spill SASS loads, PTX fma, and strict+prod DSO ELFs."""
    sys.path.insert(0, g.p("tests", "exec"))
    import gate_m1a_exec as ge

    # 1. Queue PTX audit on ARCH_NUM and MODERN_ARCH (120) for BOTH backend_cuda.cu and texec_cuda.cu (in parallel)
    queue_ev = {}
    queue_ok = True
    ptx_strict_texec = ""
    ptx_prod_texec = ""
    with tempfile.TemporaryDirectory() as td:
        jobs = []
        for src in ("src/backend/backend_cuda.cu", "src/point/texec_cuda.cu"):
            for arch in (int(ARCH_NUM), int(MODERN_ARCH)):
                out_ptx = os.path.join(td, f"{os.path.basename(src)}_{arch}.ptx")
                cmd = PIN + ["nvcc", "--ptx", "-std=c++17", "-O3", f"-arch=compute_{arch}",
                             "-DSWG_ENABLE_CUDA=1", f"-I{g.p('src')}", "--fmad=false",
                             g.p(src), "-o", out_ptx]
                jobs.append(("queue", src, arch, out_ptx, cmd))
        out_p = os.path.join(td, "texec_prod.ptx")
        cmd_p = PIN + ["nvcc", "--ptx", "-std=c++17", "-O3", f"-arch=compute_{ARCH_NUM}",
                       "-DSWG_ENABLE_CUDA=1", f"-I{g.p('src')}", "--fmad=true",
                       "-DSWG_FP_PROFILE_PROD=1", "-DSWG_MATH_PROD=1",
                       g.p("src/point/texec_cuda.cu"), "-o", out_p]
        jobs.append(("prod", "src/point/texec_cuda.cu", int(ARCH_NUM), out_p, cmd_p))
        with concurrent.futures.ThreadPoolExecutor(max_workers=int(NPROC)) as pool:
            futs = [(kind, src, arch, out_ptx, pool.submit(sh, cmd, None, 300, g.root)) for kind, src, arch, out_ptx, cmd in jobs]
            for kind, src, arch, out_ptx, fut in futs:
                rc, o = fut.result()
                if kind == "prod":
                    if rc == 0:
                        ptx_prod_texec = open(out_ptx).read()
                    continue
                if rc != 0:
                    queue_ok = False
                    queue_ev[f"{os.path.basename(src)}:sm_{arch}"] = {"pass": False, "err": tail(o)}
                    continue
                ptx = open(out_ptx).read()
                if src == "src/point/texec_cuda.cu" and arch == int(ARCH_NUM):
                    ptx_strict_texec = ptx
                rep = ge.check_queue_ptx_text(ptx, arch)
                queue_ev[f"{os.path.basename(src)}:sm_{arch}"] = rep
                queue_ok = queue_ok and bool(rep.get("pass"))
    g.check(f"ptx.queue_atomics_sm_{ARCH_NUM}_and_sm_{MODERN_ARCH}_both_stacks", queue_ok, queue_ev)

    # 2. PTX fma.rn.f32 comparison on TransportPointFn (strict == 0, prod > 0)
    def split_ptx_entries(ptx):
        out = {}
        cur, buf = None, []
        for line in ptx.splitlines():
            m = re.match(r"\.visible\s+\.entry\s+(\S+)\s*\(", line)
            if m:
                if cur:
                    out[cur] = "\n".join(buf)
                cur, buf = m.group(1), [line]
            elif cur:
                buf.append(line)
                if line.strip() == "}":
                    out[cur] = "\n".join(buf)
                    cur, buf = None, []
        return out

    es = split_ptx_entries(ptx_strict_texec)
    ep = split_ptx_entries(ptx_prod_texec)
    fma_ev = {}
    fma_ok = True
    tp_count = 0
    for name, body in sorted(es.items()):
        if "TransportPointFn" not in name:
            continue
        tp_count += 1
        sf = len(re.findall(r"\bfma\.rn\.f32\b", body))
        pname = name.replace("13StrictProfile", "11ProdProfile")
        pf = len(re.findall(r"\bfma\.rn\.f32\b", ep.get(pname, "")))
        fma_ev[name[:80]] = {"strict_fma_rn_f32": sf, "prod_fma_rn_f32": pf}
        fma_ok = fma_ok and (sf == 0 and pf > 0)
    g.check("ptx.transport_strict_zero_fma_and_prod_has_fma", fma_ok and tp_count >= 12,
            {"transport_kernels": tp_count, "kernels": fma_ev})

    # 3. Release DSO ELF / SONAME / BuildID / Exports / PTX / SASS FFMA / G=1 zero case_group+spill / 0 hooks
    lib_s = os.path.join(build_cuda, "libswg_host.so")
    lib_p = os.path.join(build_cuda, "libswg_host_prod.so")

    def inspect_dso(path):
        info = {"path": path}
        _, d_out = sh(["readelf", "-d", path], timeout=30)
        m_so = re.search(r"Library soname:\s*\[([^\]]+)\]", d_out)
        info["soname"] = m_so.group(1) if m_so else ""
        info["needed"] = re.findall(r"Shared library:\s*\[([^\]]+)\]", d_out)
        _, n_out = sh(["readelf", "-n", path], timeout=30)
        m_id = re.search(r"Build ID:\s*([0-9a-fA-F]+)", n_out)
        info["build_id"] = m_id.group(1) if m_id else ""
        _, nm_out = sh(["nm", "-D", "--defined-only", path], timeout=30)
        t_syms = [l.split()[2] for l in nm_out.splitlines() if len(l.split()) >= 3 and l.split()[1] == "T"]
        info["export_T_count"] = len(t_syms)
        info["non_swg_exports"] = [s for s in t_syms if not s.startswith("swg_") and not s.startswith("_")]
        _, ptx_out = sh(["cuobjdump", "--dump-ptx", path], timeout=60)
        info["ptx_version_count"] = len(re.findall(r"\.version\b", ptx_out))
        blob = open(path, "rb").read()
        info["forbidden_strings"] = {s: blob.count(s.encode()) for s in FORBIDDEN_RELEASE_STRINGS}
        _, sass_out = sh(["cuobjdump", "--dump-sass", path], timeout=120)
        cur = None
        funcs = {}
        for line in sass_out.splitlines():
            m = re.match(r"\s*Function\s*:\s*(\S+)", line)
            if m:
                cur = m.group(1)
                funcs[cur] = {"ffma": 0, "tviews_offs": set()}
            elif cur is not None:
                if re.search(r"\bFFMA\b", line):
                    funcs[cur]["ffma"] += 1
                for hx in re.findall(r"c\[0x0\]\[(0x[0-9a-fA-F]+)\]", line):
                    o_val = int(hx, 16)
                    if 0x140 <= o_val < 0x220:
                        funcs[cur]["tviews_offs"].add(o_val - 0x140)
        info["sass_func_count"] = len(funcs)
        info["sass_total_ffma"] = sum(v["ffma"] for v in funcs.values())
        info["funcs"] = {k: {"ffma": v["ffma"], "tviews_offs": sorted(v["tviews_offs"])} for k, v in funcs.items()}
        return info

    ds = inspect_dso(lib_s)
    dp = inspect_dso(lib_p)
    dso_ident_ok = (
        ds["soname"] == "libswg_host.so"
        and dp["soname"] == "libswg_host_prod.so"
        and bool(ds["build_id"]) and bool(dp["build_id"]) and ds["build_id"] != dp["build_id"]
        and ds["export_T_count"] >= 21 and ds["export_T_count"] == dp["export_T_count"]
        and len(ds["non_swg_exports"]) == 0 and len(dp["non_swg_exports"]) == 0
        and ds["ptx_version_count"] == 0 and dp["ptx_version_count"] == 0
        and sum(ds["forbidden_strings"].values()) == 0
        and sum(dp["forbidden_strings"].values()) == 0
    )
    g.check("dso.strict_and_prod_soname_buildid_exports_cubin_zero_hooks", dso_ident_ok, {
        "strict": {k: ds[k] for k in ("soname", "build_id", "needed", "export_T_count", "non_swg_exports", "ptx_version_count", "forbidden_strings")},
        "prod": {k: dp[k] for k in ("soname", "build_id", "needed", "export_T_count", "non_swg_exports", "ptx_version_count", "forbidden_strings")},
    })

    # SASS FFMA delta & G=1 SharedGroup zero case_group (+32) / NoSpill zero spill (+176) proof
    g1_ok = True
    ffma_sass_ok = True
    g1_ev = {}
    tp_s_count = 0
    mom_count = 0
    mom_ok = True
    for k, v in sorted(ds["funcs"].items()):
        if "moments_" in k and "kernel" in k:
            mom_count += 1
            pv = dp["funcs"].get(k)
            pf = pv["ffma"] if pv else -1
            mom_ok = mom_ok and (v["ffma"] == 0 and pf > 0)
            g1_ev[k[-48:]] = {"strict_ffma": v["ffma"], "prod_ffma": pf}
        if "TransportPointFn" in k:
            tp_s_count += 1
            pk = k.replace("13StrictProfile", "11ProdProfile")
            pv = dp["funcs"].get(pk, {"ffma": -1, "tviews_offs": []})
            offs_s = set(v["tviews_offs"])
            offs_p = set(pv["tviews_offs"])
            # Non-vacuous check: base TViews fields (ac2=+0, cases=+24, geom=+112, tstate=+120) MUST be loaded!
            base_loaded_s = {0, 24, 112, 120}.issubset(offs_s)
            base_loaded_p = {0, 24, 112, 120}.issubset(offs_p)
            no_cg_s = (32 not in offs_s and 36 not in offs_s)
            no_cg_p = (32 not in offs_p and 36 not in offs_p)
            no_sp_s = (176 not in offs_s and 180 not in offs_s)
            no_sp_p = (176 not in offs_p and 180 not in offs_p)
            ok_k = base_loaded_s and base_loaded_p and no_cg_s and no_cg_p and no_sp_s and no_sp_p
            g1_ok = g1_ok and ok_k
            # Fallback (SmemOnly=false) TransportPointFn kernels must emit strictly more SASS FFMA in prod;
            # SmemOnly=true prod replaces an extra IEEE division (~12 Newton-Raphson FFMAs) with a prepared
            # reciprocal in Thomas SOLMAT (PTX proves 0 fma.rn.f32 in strict and >0 in prod for all 36 kernels).
            is_smem_only = ("SharedGroupELb1E" in k)
            ffma_sass_ok = ffma_sass_ok and (pv["ffma"] > 0 if is_smem_only else pv["ffma"] > v["ffma"])
            g1_ev[k[24:92]] = {
                "strict_ffma": v["ffma"], "prod_ffma": pv["ffma"],
                "base_loaded": [base_loaded_s, base_loaded_p],
                "case_group_32_absent": [no_cg_s, no_cg_p],
                "spill_176_absent": [no_sp_s, no_sp_p],
            }
    g.check("sass.G1_SharedGroup_zero_case_group_and_NoSpill_zero_spill_load", g1_ok and tp_s_count >= 12,
            {"transport_kernels_checked": tp_s_count, "details": g1_ev})
    g.check("sass.prod_ffma_gt_strict_ffma_in_all_transport_and_moments",
            ffma_sass_ok and mom_ok and mom_count >= 2 and tp_s_count >= 12 and dp["sass_total_ffma"] > ds["sass_total_ffma"],
            {"strict_total_ffma": ds["sass_total_ffma"], "prod_total_ffma": dp["sass_total_ffma"], "moments_checked": mom_count})


def run_paired_timing(g, build_cuda, control_rev, cap_path):
    """Paired non-regression timing: detached control REV vs candidate HEAD on idle locked GPU (B=1 & B=8)."""
    ctrl_wt = g.w("ctrl_wt")
    rm_tree(ctrl_wt)
    # Remove any stale git worktree registration if path existed
    sh(["git", "worktree", "prune"], cwd=g.root)
    rc, o = sh(["git", "worktree", "add", "--detach", ctrl_wt, control_rev], timeout=120, cwd=g.root)
    if rc != 0:
        g.check("timing.paired_non_regression_B1_and_B8", False, f"git worktree add {control_rev} failed: {tail(o)}")
        return
    try:
        rc_cfg, o_cfg = sh(PIN + ["cmake", "--preset", "cuda"], timeout=600, cwd=ctrl_wt)
        rc_bld, o_bld = (sh(PIN + ["cmake", "--build", "build/cuda", "--target", "m1a_batch", "-j", NPROC],
                            timeout=1200, cwd=ctrl_wt) if rc_cfg == 0 else (rc_cfg, o_cfg))
        ctrl_bin = os.path.join(ctrl_wt, "build", "cuda", "m1a_batch")
        cand_bin = os.path.join(build_cuda, "m1a_batch")
        if rc_bld != 0 or not os.path.exists(ctrl_bin) or not os.path.exists(cand_bin):
            g.check("timing.paired_non_regression_B1_and_B8", False,
                    f"control build failed rc={rc_bld}: {tail(o_bld)}")
            return

        tdir = g.w("paired_timing")
        rm_tree(tdir)
        os.makedirs(tdir, exist_ok=True)
        script = r'''
set -euo pipefail
export LC_ALL=C
CTRL="$1"; CAND="$2"; CAP="$3"; TDIR="$4"; CPU="$5"; PAIRS="$6"; FORCE="$7"
# Wait for trailing-average GPU utilization to settle after prior GPU lock holds (INBOX #52)
sleep 3
for w in 1 2 3 4 5 6; do
  u_now=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits | head -1 | tr -d ' ')
  if [[ -n "$u_now" && "$u_now" -le 5 ]]; then break; fi
  sleep 2
done
# Pre-check idle GPU: 5 samples 0.2s apart + compute apps list (must not show gjs or >10% util)
: > "$TDIR/idle_samples.txt"
for s in 1 2 3 4 5; do
  nvidia-smi --query-gpu=utilization.gpu,memory.used,temperature.gpu,clocks.sm --format=csv,noheader >> "$TDIR/idle_samples.txt"
  sleep 0.2
done
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader > "$TDIR/compute_apps.txt" || true

run_one() {
  local bin="$1" b="$2" tag="$3"
  CUDA_DISABLE_PTX_JIT=1 taskset -c "$CPU" "$bin" "$CAP" --backend cuda --batch "$b" --force "$FORCE" --json "$TDIR/$tag.json" > "$TDIR/$tag.out"
}

for B in 1 8; do
  # Warmup pair (discarded)
  run_one "$CTRL" "$B" "warm_b${B}_ctrl"
  run_one "$CAND" "$B" "warm_b${B}_cand"
  # N balanced AB / BA interleaved pairs
  for ((i=0; i<PAIRS; i++)); do
    if (( i % 2 == 0 )); then
      run_one "$CTRL" "$B" "b${B}_p${i}_ctrl"
      run_one "$CAND" "$B" "b${B}_p${i}_cand"
    else
      run_one "$CAND" "$B" "b${B}_p${i}_cand"
      run_one "$CTRL" "$B" "b${B}_p${i}_ctrl"
    fi
  done
done
nvidia-smi --query-gpu=utilization.gpu,memory.used,temperature.gpu,clocks.sm --format=csv,noheader > "$TDIR/gpu_after.txt"
'''
        rc, o = sh([g.p("scripts", "gpu_run.sh"), "--label", LANE, "--timeout", "1200", "--wait", "7200", "--",
                    "bash", "-c", script, "paired", ctrl_bin, cand_bin, cap_path, tdir, CPUS_TIMING,
                    str(TIMING_PAIRS), str(TIMING_FORCE)], timeout=8600)
        if rc != 0:
            g.check("timing.paired_non_regression_B1_and_B8", False, f"gpu timing failed rc={rc}: {tail(o)}")
            return

        # Verify idle pre-check
        samples = [l.strip() for l in open(os.path.join(tdir, "idle_samples.txt")) if l.strip()]
        utils = []
        for s in samples:
            m = re.match(r"(\d+)\s*%", s)
            if m:
                utils.append(float(m.group(1)))
        comp_apps = open(os.path.join(tdir, "compute_apps.txt")).read().strip()
        idle_ok = len(utils) == 5 and all(u <= IDLE_UTIL_MAX for u in utils) and ("gjs" not in comp_apps.lower())

        def med(xs):
            xs = sorted(xs)
            return xs[len(xs) // 2]

        def analyze(B):
            ratios_iter = []
            ratios_solve = []
            ctrl_ms_list = []
            cand_ms_list = []
            crc_ok = True
            for i in range(TIMING_PAIRS):
                jc = load_json(os.path.join(tdir, f"b{B}_p{i}_ctrl.json"))
                jn = load_json(os.path.join(tdir, f"b{B}_p{i}_cand.json"))
                if not jc or not jn:
                    return None
                c_crcs = [c["crc"] for c in jc["cases"]]
                n_crcs = [c["crc"] for c in jn["cases"]]
                crc_ok = crc_ok and (c_crcs == n_crcs)
                c_it = med(jc["iteration_seconds"][1:])
                n_it = med(jn["iteration_seconds"][1:])
                c_sv = jc["timeline_s"]["solve_done"] - jc["timeline_s"]["first_sweep_start"]
                n_sv = jn["timeline_s"]["solve_done"] - jn["timeline_s"]["first_sweep_start"]
                ctrl_ms_list.append(1e3 * c_it)
                cand_ms_list.append(1e3 * n_it)
                ratios_iter.append(n_it / c_it)
                ratios_solve.append(n_sv / c_sv)

            def ci_stats(rs):
                logs = [math.log(r) for r in rs]
                n = len(logs)
                mu = sum(logs) / n
                var = sum((x - mu) ** 2 for x in logs) / (n - 1) if n > 1 else 0.0
                se = math.sqrt(var / n)
                tcrit = T_CRIT_95.get(n - 1, 2.200985)
                return {
                    "n_pairs": n,
                    "geomean_ratio": round(math.exp(mu), 5),
                    "ci95_lo": round(math.exp(mu - tcrit * se), 5),
                    "ci95_hi": round(math.exp(mu + tcrit * se), 5),
                    "min_ratio": round(min(rs), 5),
                    "max_ratio": round(max(rs), 5),
                }

            st_it = ci_stats(ratios_iter)
            st_sv = ci_stats(ratios_solve)
            return {
                "batch": B,
                "crc_bitwise_identical_vs_control": crc_ok,
                "ctrl_ms_per_iter_median": round(med(ctrl_ms_list), 4),
                "cand_ms_per_iter_median": round(med(cand_ms_list), 4),
                "iter_ratio": st_it,
                "solve_ratio": st_sv,
                "pass": crc_ok and st_it["ci95_hi"] <= TIMING_CI95_UPPER_MAX,
            }

        a1 = analyze(1)
        a8 = analyze(8)
        ctrl_sha = sh(["git", "rev-parse", "--short=12", control_rev], cwd=g.root)[1].strip()
        cand_sha = sh(["git", "rev-parse", "--short=12", "HEAD"], cwd=g.root)[1].strip()
        rep = {
            "label": "[M] measured",
            "control_commit": ctrl_sha,
            "candidate_commit": cand_sha,
            "deck": TIMING_DECK,
            "force_iterations": TIMING_FORCE,
            "pairs": TIMING_PAIRS,
            "cpu_pin": CPUS_TIMING,
            "bound_ci95_hi_max": TIMING_CI95_UPPER_MAX,
            "idle_gpu_ok": idle_ok,
            "idle_samples": samples,
            "compute_apps": comp_apps,
            "gpu_after": open(os.path.join(tdir, "gpu_after.txt")).read().strip(),
            "B1": a1,
            "B8": a8,
        }
        with open(os.path.join(g.out, "timing_paired_m1a_tmpl.json"), "w") as f:
            json.dump(rep, f, indent=2)
        g.numbers["paired_timing"] = rep
        ok = bool(idle_ok and a1 and a8 and a1["pass"] and a8["pass"])
        g.check("timing.paired_non_regression_B1_and_B8_ci95_le_1.05", ok, {
            "idle_gpu_ok": idle_ok,
            "B1": a1,
            "B8": a8,
        })
    finally:
        sh(["git", "worktree", "remove", "--force", ctrl_wt], timeout=60, cwd=g.root)
        rm_tree(ctrl_wt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", default=os.path.join(DATA, LANE))
    ap.add_argument("--fast", action="store_true", help="<= 3 min author gate (no full gate_m1a, no paired timing unless --with-timing)")
    ap.add_argument("--with-timing", action="store_true", help="also run paired non-regression timing in --fast mode")
    ap.add_argument("--control-rev", default="c40fe77", help="immutable control commit for paired non-regression timing")
    args = ap.parse_args()

    g = Gate(args.root, args.out, args.fast)
    os.makedirs(g.out, exist_ok=True)
    rm_tree(g.work)
    os.makedirs(g.work, exist_ok=True)

    ext_ok, ext_ev = ensure_external_symlink(g)
    commit = sh(["git", "rev-parse", "HEAD"], cwd=g.root)[1].strip()
    dirty = bool(sh(["git", "status", "--porcelain"], cwd=g.root)[1].strip())
    g.info = {
        "lane": LANE,
        "mode": "fast" if g.fast else "merge",
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "commit": commit,
        "dirty": dirty,
        "arch": ARCH,
        "modern_arch_check": f"sm_{MODERN_ARCH}",
        "cpus": CPUS,
        "cpus_timing": CPUS_TIMING,
    }
    print(f"[gate-tmpl] lane={LANE} mode={'fast' if g.fast else 'merge'} commit={commit[:12]} dirty={dirty} arch={ARCH} cpus={CPUS}", flush=True)
    if not ext_ok:
        g.check("env.external_swan4151_ready", False, ext_ev)
        finish_gate(g, args)
        return

    build_cuda = g.p("build", "cuda")
    build_cpu = g.p("build", "cpu")

    # =========================================================================
    # SECTION 1: Builds & (in merge mode) full original strict transport gate
    # =========================================================================
    if not g.fast:
        m1a_out = os.path.join(g.out, "m1a_transport")
        rm_tree(os.path.join(m1a_out, "gate_work"))
        os.makedirs(m1a_out, exist_ok=True)
        print("[gate-tmpl] --- Section 1: Running full original strict transport gate (tests/m1a/gate_m1a.py) ---", flush=True)
        rc_m1a, o_m1a = sh(["python3", "-I", g.p("tests", "m1a", "gate_m1a.py"), "--root", g.root, "--out", m1a_out],
                           timeout=7200, cwd=g.root)
        # Immediately remove m1a_transport/gate_work for disk hygiene (keep gate.json & timing json)
        rm_tree(os.path.join(m1a_out, "gate_work"))
        m1a_json = load_json(os.path.join(m1a_out, "gate.json")) or {}
        m1a_pass = (rc_m1a == 0 and bool(m1a_json.get("pass")))
        g.check("m1a_transport.full_strict_gate_pass", m1a_pass, {
            "rc": rc_m1a,
            "pass": m1a_json.get("pass"),
            "complete": m1a_json.get("complete"),
            "checks_failed": [k for k, v in (m1a_json.get("checks") or {}).items() if not v.get("pass")],
            "mutants_survived": [k for k, v in (m1a_json.get("mutants") or {}).items() if not v.get("killed")],
            "gate_json": os.path.join(m1a_out, "gate.json"),
        })
        if m1a_json.get("numbers"):
            g.numbers["m1a_transport"] = m1a_json["numbers"]
        # Ensure all tests/tmpl + exec targets are built in cpu/cuda/cpu-asan (gate_m1a builds presets cleanly)
        for preset in ("cpu", "cuda", "cpu-asan"):
            rc_b, o_b = sh(PIN + ["cmake", "--build", g.p("build", preset), "-j", NPROC], timeout=1200, cwd=g.root)
            if rc_b != 0:
                g.check(f"build.{preset}_all_targets", False, tail(o_b))
        # Also run test_xytst_unalloc.sh (completing scripts/gates.fast alongside gate_m1a's gate_m0_core.sh)
        xytst_out = g.w("xytst")
        rm_tree(xytst_out)
        os.makedirs(xytst_out, exist_ok=True)
        rc_xy, o_xy = sh([g.p("tests", "core", "test_xytst_unalloc.sh"), "--out", xytst_out], timeout=1200, cwd=g.root)
        xy_json = load_json(os.path.join(xytst_out, "gate.json")) or {}
        rm_tree(xytst_out)
        xy_ok = (rc_xy == 0 and bool(xy_json.get("pass"))
                 and xy_json.get("checks_passed", 0) >= 38 and xy_json.get("mutants_killed", 0) >= 2)
        g.check("hotfix_xytst.unalloc_gate_38_checks_and_2_mutants", xy_ok, {
            "rc": rc_xy,
            "pass": xy_json.get("pass"),
            "checks_passed": xy_json.get("checks_passed"),
            "checks_total": xy_json.get("checks_total"),
            "mutants_killed": xy_json.get("mutants_killed"),
            "failed": xy_json.get("failed"),
        })
    else:
        # --fast: incremental configure (if needed) + build cpu & cuda
        build_ok = True
        build_ev = {}
        for preset in ("cpu", "cuda"):
            bdir = g.p("build", preset)
            if not os.path.exists(os.path.join(bdir, "build.ninja")):
                rc, o = sh(PIN + ["cmake", "--preset", preset], timeout=600, cwd=g.root)
                if rc != 0:
                    build_ok = False
                    build_ev[preset] = f"configure failed: {tail(o)}"
                    continue
            rc, o = sh(PIN + ["cmake", "--build", bdir, "-j", NPROC], timeout=1200, cwd=g.root)
            build_ok = build_ok and (rc == 0)
            build_ev[preset] = "ok" if rc == 0 else tail(o)
        g.check("build.cpu_and_cuda_incremental", build_ok, build_ev)

    # =========================================================================
    # SECTION 2: Fixtures, CPU unit/metadata/DSO/DAG/exec tests
    # =========================================================================
    decks_needed = ["m1a_refrac", "m1a_harin_bsbt"] + ([TIMING_DECK] if (not g.fast or args.with_timing) else [])
    fx_ok, fx_ev = ensure_fixtures(g, decks_needed, build_cuda, build_cpu)
    g.check("fixtures.oracle_savepoints_and_capsules_ready", fx_ok, fx_ev)
    if not fx_ok:
        finish_gate(g, args)
        return

    cap_refrac = g.w("caps", "m1a_refrac.0001.swgc")
    cap_bsbt = g.w("caps", "m1a_harin_bsbt.0001.swgc")
    sp_bsbt = g.w("fixtures", "m1a_harin_bsbt", "sp.swgsp")
    cap_timing = g.w("caps", f"{TIMING_DECK}.0001.swgc")

    # CPU-only tests (no GPU lock needed)
    cpu_tests = [
        ("unit.test_tmpl_meta", [os.path.join(build_cpu, "tests", "tmpl", "test_tmpl_meta")], None),
        ("unit.test_dag", [os.path.join(build_cpu, "tests", "exec", "test_dag")], None),
        ("unit.test_exec_guard_cpu", [os.path.join(build_cpu, "tests", "exec", "test_exec_guard"), "--backend", "cpu"], {"SWG_BACKEND": "cpu"}),
        ("unit.test_probe_cpu", [os.path.join(build_cpu, "test_probe")], {"SWG_BACKEND": "cpu"}),
        ("unit.test_tmpl_batch_cpu", [os.path.join(build_cpu, "tests", "tmpl", "test_tmpl_batch"), cap_refrac, "--backend", "cpu"], {"SWG_BACKEND": "cpu"}),
        ("unit.test_tmpl_spill_cpu", [os.path.join(build_cpu, "tests", "tmpl", "test_tmpl_spill"), cap_bsbt, sp_bsbt, "--backend", "cpu"], {"SWG_BACKEND": "cpu"}),
    ]
    if not g.fast and os.path.exists(g.p("build", "cpu-asan", "tests", "exec", "test_exec_guard")):
        cpu_tests.append(("asan.test_exec_guard_cpu", [g.p("build", "cpu-asan", "tests", "exec", "test_exec_guard"), "--backend", "cpu"], {"SWG_BACKEND": "cpu"}))
        cpu_tests.append(("asan.test_tmpl_meta", [g.p("build", "cpu-asan", "tests", "tmpl", "test_tmpl_meta")], None))
        cpu_tests.append(("asan.test_tmpl_batch_cpu", [g.p("build", "cpu-asan", "tests", "tmpl", "test_tmpl_batch"), cap_refrac, "--backend", "cpu"], {"SWG_BACKEND": "cpu"}))
    for name, argv, env in cpu_tests:
        rc, o = sh(PIN + ["timeout", "300", *argv], env=env, timeout=330, cwd=g.root)
        g.check(name, rc == 0, tail(o, 400))

    # One-DSO-per-process enforcement (all 5 modes on build/cuda DSOs — CPU/dlopen test)
    dso_bin = os.path.join(build_cuda, "tests", "tmpl", "test_tmpl_dso")
    dso_ev = {}
    dso_ok = True
    for mode in ("strict", "prod", "both-direct", "both-after-spec", "both-transitive"):
        rc, o = sh(PIN + ["timeout", "60", dso_bin, build_cuda, mode], timeout=90, cwd=g.root)
        dso_ok = dso_ok and (rc == 0)
        dso_ev[mode] = {"rc": rc, "out": tail(o, 200)}
    g.check("dso.one_dso_per_process_all_5_modes", dso_ok, dso_ev)

    # =========================================================================
    # SECTION 3: PTX / SASS / ptxas accounting & Release DSO audits (CPU-only)
    # =========================================================================
    audit_ptx_and_dso(g, build_cuda)
    ptxas_ok, ptxas_res = collect_ptxas_accounting(g, build_cuda, args.control_rev)
    g.check("ptxas.per_entry_regs_spills_smem_occupancy_cubin_logged", ptxas_ok,
            ptxas_res.get("cubin_bytes") if isinstance(ptxas_res, dict) else ptxas_res)
    if ptxas_ok:
        g.numbers["ptxas"] = ptxas_res
        with open(os.path.join(g.out, "ptxas_m1a_tmpl.json"), "w") as f:
            json.dump(ptxas_res, f, indent=2)

    # =========================================================================
    # SECTION 4: Relocatable runtime install + move + RUNPATH audit
    # =========================================================================
    reloc_src = g.w("reloc_stage")
    reloc_dst = g.w("reloc_moved")
    rm_tree(reloc_src)
    rm_tree(reloc_dst)
    rc_ins, o_ins = sh(PIN + [g.p("scripts", "install_runtime.sh"), build_cuda, reloc_src], timeout=300, cwd=g.root)
    reloc_ok = (rc_ins == 0)
    if reloc_ok:
        os.rename(reloc_src, reloc_dst)
        # Re-verify zero build paths after move
        elf_check = {}
        for rel in ("bin/swangpu", "bin/swangpu_prod", "bin/swg-replay", "lib/libswg_host.so", "lib/libswg_host_prod.so"):
            ep = os.path.join(reloc_dst, rel)
            _, dout = sh(["readelf", "-d", ep], timeout=30)
            rpaths = [l.strip() for l in dout.splitlines() if "RPATH" in l or "RUNPATH" in l]
            bad = any(re.search(r"/home/|/usr/|swan_gpu|conda|cuda", l) for l in rpaths)
            has_orig = any("$ORIGIN" in l for l in rpaths)
            elf_check[rel] = {"rpath": rpaths, "ok": (not bad and has_orig)}
            reloc_ok = reloc_ok and (not bad and has_orig)
        g.check("reloc.install_move_zero_build_paths_pure_origin_runpath", reloc_ok, elf_check)
    else:
        g.check("reloc.install_move_zero_build_paths_pure_origin_runpath", False, tail(o_ins))

    # =========================================================================
    # SECTION 5: GPU Lock Hold #1 — CUDA executors, batch/CaseState, SpillPhase,
    #            prod-vs-strict GPU diff, D1 field tools, moved runtime + S1 cold
    # =========================================================================
    d1_dir = g.w("d1")
    os.makedirs(d1_dir, exist_ok=True)
    gpu_jobs = [
        ("test_probe_cuda", [os.path.join(build_cuda, "test_probe")], None),
        ("test_exec_guard_cuda", [os.path.join(build_cuda, "tests", "exec", "test_exec_guard"), "--backend", "cuda"], None),
        ("test_tmpl_batch_cuda", [os.path.join(build_cuda, "tests", "tmpl", "test_tmpl_batch"), cap_refrac, "--backend", "cuda"], None),
        ("test_tmpl_spill_cuda", [os.path.join(build_cuda, "tests", "tmpl", "test_tmpl_spill"), cap_bsbt, sp_bsbt, "--backend", "cuda"], None),
        ("m1a_points_dir", [os.path.join(build_cuda, "m1a_points"), cap_bsbt, sp_bsbt, "--backend", "cuda", "--layout", "dir"], None),
        ("m1a_points_freq", [os.path.join(build_cuda, "m1a_points"), cap_bsbt, sp_bsbt, "--backend", "cuda", "--layout", "freq"], None),
    ]
    # All 9 enabled CUDA executor x layout paths vs oracle sweep savepoints
    for ex in ("levels", "graph", "coop", "queue"):
        for lay in ("dir", "freq"):
            gpu_jobs.append((f"lockstep_{ex}_{lay}", [os.path.join(build_cuda, "m1a_lockstep"), cap_bsbt, sp_bsbt,
                                                      "--backend", "cuda", "--executor", ex, "--layout", lay], None))
    gpu_jobs.append(("lockstep_queue_warp_dir", [os.path.join(build_cuda, "m1a_lockstep"), cap_bsbt, sp_bsbt,
                                                 "--backend", "cuda", "--executor", "queue", "--mapping", "warp", "--layout", "dir"], None))
    # Separate-process prod-vs-strict GPU phase differential
    prof_json = os.path.join(d1_dir, "diff_profiles.json")
    gpu_jobs.append(("diff_profiles_gpu", [os.path.join(build_cuda, "swg-replay"), "--diff-profiles", cap_bsbt,
                                           "--prod-bin", os.path.join(build_cuda, "swg-replay-prod"),
                                           "--backend", "cuda", "--json", prof_json], None))
    # D1 field tools: --batch (cuda & cpu), --mutant + --fail-capsule
    c_cuda, e_cuda = os.path.join(d1_dir, "c_cuda.tsv"), os.path.join(d1_dir, "e_cuda.tsv")
    c_cpu, e_cpu = os.path.join(d1_dir, "c_cpu.tsv"), os.path.join(d1_dir, "e_cpu.tsv")
    c_mut, e_mut = os.path.join(d1_dir, "c_mut.tsv"), os.path.join(d1_dir, "e_mut.tsv")
    fail_cap = os.path.join(d1_dir, "fail_batch.swgc")
    host_fail_cap = os.path.join(d1_dir, "fail_host.swgc")
    gpu_jobs.append(("d1_batch_cuda", [os.path.join(build_cuda, "swg-replay"), "--batch", cap_bsbt, "--backend", "cuda",
                                       "--batch", "2", "--force", "2", "--singles", "--chunk-out", c_cuda, "--event-out", e_cuda], None))
    gpu_jobs.append(("d1_batch_cpu", [os.path.join(build_cuda, "swg-replay"), "--batch", cap_bsbt, "--backend", "cpu",
                                      "--batch", "2", "--force", "2", "--chunk-out", c_cpu, "--event-out", e_cpu], None))
    gpu_jobs.append(("d1_batch_mut", [os.path.join(build_cuda, "swg-replay-val"), "--batch", cap_bsbt, "--backend", "cuda",
                                      "--batch", "2", "--force", "2", "--mutant", "--singles",
                                      "--chunk-out", c_mut, "--event-out", e_mut, "--fail-capsule", fail_cap], None))
    # Hosted automatic failure capsule emission (validation host with forced failure)
    gpu_jobs.append(("d1_host_fail_capsule", [g.p("tests", "m1a", "run_host.sh"), os.path.join(build_cuda, "val", "host", "swangpu"),
                                              "m1a_refrac", os.path.join(d1_dir, "host_fail_run")],
                     {"SWG_ADMIT": "implemented", "SWG_M1A_FAIL_ITER": "1", "SWG_FAIL_CAPSULE": host_fail_cap}))
    # Relocated runtime execution with empty LD_LIBRARY_PATH
    if reloc_ok:
        gpu_jobs.append(("reloc_replay_verify", [os.path.join(reloc_dst, "bin", "swg-replay"), "--verify", cap_bsbt],
                         {"LD_LIBRARY_PATH": None}))
        # Release-negative runtime proof on BOTH moved release binaries (ADR-0006 §4):
        # even with SWG_ADMIT=implemented & SWG_TEST_SEAM=scribble in env, BOTH strict and prod
        # release DSOs MUST ignore validation hooks and fail closed to Fortran for gpu-implemented rows!
        gpu_jobs.append(("reloc_swangpu_strict", [g.p("tests", "m1a", "run_host.sh"), os.path.join(reloc_dst, "bin", "swangpu"),
                                                  "m1a_harin_bsbt", os.path.join(d1_dir, "reloc_run_strict")],
                         {"LD_LIBRARY_PATH": None, "SWG_ADMIT": "implemented", "SWG_TEST_SEAM": "scribble"}))
        gpu_jobs.append(("reloc_swangpu_prod", [g.p("tests", "m1a", "run_host.sh"), os.path.join(reloc_dst, "bin", "swangpu_prod"),
                                                "m1a_harin_bsbt", os.path.join(d1_dir, "reloc_run_prod")],
                         {"LD_LIBRARY_PATH": None, "SWG_ADMIT": "implemented", "SWG_TEST_SEAM": "scribble"}))
        # Relocated S1 cold-start 5 trials (evict page cache of moved binary + libs + capsule, CUDA_CACHE_DISABLE=1)
        s1_script = os.path.join(d1_dir, "reloc_s1.sh")
        with open(s1_script, "w") as f:
            f.write(f"""#!/usr/bin/env bash
set -euo pipefail
export LC_ALL=C
unset LD_LIBRARY_PATH
M={shq(reloc_dst)}
CAP={shq(cap_refrac)}
OUT={shq(d1_dir)}
sync "$M/bin/swg-replay" "$M/lib/"* "$CAP"
for i in 1 2 3 4 5; do
  dd if="$M/bin/swg-replay" iflag=nocache count=0 status=none
  for lb in "$M/lib/"*; do dd if="$lb" iflag=nocache count=0 status=none; done
  dd if="$CAP" iflag=nocache count=0 status=none
  fincore --bytes --noheadings -o RES,SIZE,FILE "$M/bin/swg-replay" "$CAP" > "$OUT/reloc_s1_$i.fincore"
  SWG_T0_NS=$(date +%s%N) CUDA_CACHE_DISABLE=1 CUDA_DISABLE_PTX_JIT=1 taskset -c {shq(CPUS_TIMING)} "$M/bin/swg-replay" --probe "$CAP" --backend cuda --batch 1 --iterations 1 --json "$OUT/reloc_s1_$i.json" > "$OUT/reloc_s1_$i.out"
done
""")
        os.chmod(s1_script, 0o755)
        gpu_jobs.append(("reloc_s1_cold", ["bash", s1_script], None))

    rc_g1, o_g1, res = g.gpu_batch("cuda_suite", gpu_jobs, timeout=1800)
    g.check("gpu.cuda_suite_lock_hold_ok", rc_g1 == 0, tail(o_g1, 300))

    # Evaluate GPU suite results
    g.check("cuda.test_probe_112_checks", res["test_probe_cuda"][0] == 0, tail(res["test_probe_cuda"][1], 300))
    g.check("cuda.test_exec_guard_329_checks", res["test_exec_guard_cuda"][0] == 0, tail(res["test_exec_guard_cuda"][1], 300))
    g.check("cuda.test_tmpl_batch_47_checks_incl_65_slots_rollback_mutant", res["test_tmpl_batch_cuda"][0] == 0,
            tail(res["test_tmpl_batch_cuda"][1], 400))
    g.mutant("CaseHandle_slot_flip_distinct_batch_RED",
             res["test_tmpl_batch_cuda"][0] == 0 and "mutant.CaseHandle_slot_flip_turns_distinct_batch_RED                 ok" in res["test_tmpl_batch_cuda"][1],
             [l for l in res["test_tmpl_batch_cuda"][1].splitlines() if "CaseHandle_slot_flip" in l])

    spill_out = res["test_tmpl_spill_cuda"][1]
    g.check("cuda.test_tmpl_spill_14_checks_oracle_and_bitwise_parity", res["test_tmpl_spill_cuda"][0] == 0, tail(spill_out, 400))
    spill_mut_lines = [l for l in spill_out.splitlines() if l.startswith("mutant.")]
    g.mutant("phys_phase_corruption_and_missing_handoff_caught_at_first_phase",
             res["test_tmpl_spill_cuda"][0] == 0 and len(spill_mut_lines) == 10
             and all("  ok  " in l for l in spill_mut_lines) and "0 failures" in spill_out,
             spill_mut_lines)

    # All 9 executor x layout paths + dir/freq points
    ls_ev = {}
    ls_ok = (res["m1a_points_dir"][0] == 0 and res["m1a_points_freq"][0] == 0)
    ls_ev["points_dir"] = res["m1a_points_dir"][0]
    ls_ev["points_freq"] = res["m1a_points_freq"][0]
    for ex in ("levels", "graph", "coop", "queue"):
        for lay in ("dir", "freq"):
            k = f"lockstep_{ex}_{lay}"
            ls_ok = ls_ok and (res[k][0] == 0)
            ls_ev[k] = res[k][0]
    ls_ok = ls_ok and (res["lockstep_queue_warp_dir"][0] == 0)
    ls_ev["lockstep_queue_warp_dir"] = res["lockstep_queue_warp_dir"][0]
    g.check("cuda.all_9_executor_layout_paths_and_points_bitwise_vs_oracle", ls_ok, ls_ev)

    # Separate-process prod-vs-strict GPU phase differential
    pj = load_json(prof_json) or {}
    # Note: diff_profiles exits 1 when bit_diffs > 0 (expected because prod uses FMA!), or 0 if identical; check JSON validity + event_flips==0!
    prof_ok = (pj.get("profile_a") == "strict" and pj.get("profile_b") == "prod"
               and pj.get("event_flips") == 0 and pj.get("total_bit_diffs", -1) > 0
               and any(ph.get("phase") == "exit" and ph.get("field") == "AC2" and ph.get("max_ulp", 999) <= 4 for ph in pj.get("phases") or []))
    g.check("dso.separate_process_prod_vs_strict_gpu_phase_diff", prof_ok, pj)
    g.numbers["prod_vs_strict_phase_diff"] = pj

    # D1 field tools verification (CPU diff commands)
    rc_ch0, o_ch0 = sh([os.path.join(build_cuda, "swg-replay"), "--chunk-hashes", c_cuda, c_cpu], timeout=30)
    rc_ev0, o_ev0 = sh([os.path.join(build_cuda, "swg-replay"), "--event-diff", e_cuda, e_cpu], timeout=30)
    rc_ch1, o_ch1 = sh([os.path.join(build_cuda, "swg-replay"), "--chunk-hashes", c_cuda, c_mut], timeout=30)
    # Perturb 1 event counter row to verify --event-diff catches exact flip
    e_bad = os.path.join(d1_dir, "e_bad.tsv")
    if os.path.exists(e_cpu):
        lines = open(e_cpu).read().splitlines()
        if len(lines) > 1:
            parts = lines[1].split("\t")
            parts[-1] = str(int(parts[-1]) + 1)
            lines[1] = "\t".join(parts)
        open(e_bad, "w").write("\n".join(lines) + "\n")
    rc_ev1, o_ev1 = sh([os.path.join(build_cuda, "swg-replay"), "--event-diff", e_cuda, e_bad], timeout=30)
    rc_vf1, o_vf1 = sh([os.path.join(build_cuda, "swg-replay"), "--verify", fail_cap], timeout=30)
    rc_vf2, o_vf2 = sh([os.path.join(build_cuda, "swg-replay"), "--verify", host_fail_cap], timeout=30)
    d1_ok = (res["d1_batch_cuda"][0] == 0 and res["d1_batch_cpu"][0] == 0 and res["d1_batch_mut"][0] != 0
             and rc_ch0 == 0 and rc_ev0 == 0 and rc_ch1 != 0 and rc_ev1 != 0 and rc_vf1 == 0 and rc_vf2 == 0)
    g.check("d1.field_tools_batch_chunks_events_and_fail_capsules", d1_ok, {
        "chunk_match": tail(o_ch0, 120), "chunk_diff_caught": tail(o_ch1, 160),
        "event_match": tail(o_ev0, 120), "event_flip_caught": tail(o_ev1, 160),
        "batch_fail_capsule": tail(o_vf1, 160), "host_fail_capsule": tail(o_vf2, 160),
    })

    # Relocated runtime execution & S1 cold start <= 0.5 s
    if reloc_ok:
        def run_records(d):
            p = os.path.join(d, "swg_run.jsonl")
            if not os.path.exists(p):
                return {}, {}
            recs = [json.loads(line) for line in open(p) if line.strip()]
            run_hdr = next((r for r in recs if r.get("type") == "run"), {})
            disp = next((r for r in recs if r.get("type") == "dispatch"), {})
            return run_hdr, disp
        rs, ds_rec = run_records(os.path.join(d1_dir, "reloc_run_strict"))
        rp, dp_rec = run_records(os.path.join(d1_dir, "reloc_run_prod"))
        rel_neg_s = (ds_rec.get("backend") == "fortran" and ds_rec.get("binary") == "release"
                     and ds_rec.get("admission") == "gpu-validated" and ds_rec.get("test_hooks") == []
                     and ds_rec.get("fp_profile") == "strict")
        rel_neg_p = (dp_rec.get("backend") == "fortran" and dp_rec.get("binary") == "release"
                     and dp_rec.get("admission") == "gpu-validated" and dp_rec.get("test_hooks") == []
                     and dp_rec.get("fp_profile") == "prod")
        rel_exec_ok = (res["reloc_replay_verify"][0] == 0
                       and res["reloc_swangpu_strict"][0] == 0 and rs.get("fp_profile") == "strict" and rel_neg_s
                       and res["reloc_swangpu_prod"][0] == 0 and rp.get("fp_profile") == "prod" and rel_neg_p)
        g.check("reloc.moved_swangpu_strict_and_prod_and_replay_empty_ld_path", rel_exec_ok,
                {"strict_run": rs, "strict_dispatch": ds_rec, "prod_run": rp, "prod_dispatch": dp_rec,
                 "replay_verify": tail(res["reloc_replay_verify"][1], 160)})

        s1_js = [load_json(os.path.join(d1_dir, f"reloc_s1_{i}.json")) for i in range(1, 6)]
        s1_start = [j["timeline_s"]["first_sweep_start"] for j in s1_js if j and "timeline_s" in j]
        s1_done = [j["timeline_s"]["first_sweep_done"] for j in s1_js if j and "timeline_s" in j]
        s1_ok = (res["reloc_s1_cold"][0] == 0 and len(s1_done) == 5 and max(s1_done) <= 0.5)
        g.check("S1.relocated_runtime_cold_5_trials_le_0.5s", s1_ok,
                {"first_sweep_start_s": s1_start, "first_sweep_done_s": s1_done,
                 "max_done_s": max(s1_done) if s1_done else None})
        g.numbers["relocated_s1_cold_s"] = {"first_sweep_start_s": s1_start, "first_sweep_done_s": s1_done}

    # =========================================================================
    # SECTION 6: Paired Non-Regression Timing (merge mode or --with-timing)
    # =========================================================================
    if (not g.fast) or args.with_timing:
        run_paired_timing(g, build_cuda, args.control_rev, cap_timing)

    # =========================================================================
    # SECTION 7: Cleanup work dirs, Disk Hygiene, Final Verdict
    # =========================================================================
    finish_gate(g, args)


def finish_gate(g, args):
    rm_tree(g.work)
    rc_dk, o_dk = sh([g.p("scripts", "agent", "disk_check.sh")], timeout=60, cwd=g.root)
    g.check("hygiene.disk_check_pass", rc_dk == 0, tail(o_dk, 400))

    elapsed = round(time.monotonic() - g.t0, 2)
    g.info["elapsed_seconds"] = elapsed
    if g.fast:
        g.check("author_gate.fast_wall_le_180s", elapsed <= 180.0, {"elapsed_seconds": elapsed})

    all_checks = all(v["pass"] for v in g.checks.values())
    all_mutants = all(v["killed"] for v in g.mutants.values())
    clean_ok = True if g.fast else (not g.info["dirty"])
    if not g.fast:
        g.check("git.clean_checkout_for_merge_gate", clean_ok, {"dirty": g.info["dirty"]})
        all_checks = all(v["pass"] for v in g.checks.values())

    verdict = bool(all_checks and all_mutants and clean_ok)
    out_file = os.path.join(g.out, "gate_fast.json" if g.fast else "gate.json")
    payload = {
        "pass": verdict,
        "info": g.info,
        "checks": g.checks,
        "mutants": g.mutants,
        "numbers": g.numbers,
    }
    with open(out_file, "w") as f:
        json.dump(payload, f, indent=2)
    n_chk = len(g.checks)
    n_ok = sum(1 for v in g.checks.values() if v["pass"])
    n_mut = len(g.mutants)
    n_mk = sum(1 for v in g.mutants.values() if v["killed"])
    print(f"[gate-tmpl] VERDICT: {'PASS' if verdict else 'FAIL'} ({n_ok}/{n_chk} checks, {n_mk}/{n_mut} mutants, {elapsed:.1f}s) -> {out_file}", flush=True)
    sys.exit(0 if verdict else 1)


if __name__ == "__main__":
    main()
