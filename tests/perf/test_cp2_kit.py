#!/usr/bin/env python3
"""CPU-only self-test of the RTX 5090 Checkpoint-2 kit (lane m2-cp2-kit gate): zero GPU commands, zero compiles.

  python3 -I tests/perf/test_cp2_kit.py

Covers: bash -n / shellcheck of scripts/cp2_sm120.sh; --dry-run plan == manifest (every stage, budget, command timeout,
CUDA_DISABLE_PTX_JIT=1, SWG_CUDA_ARCH=120) with GPU tools replaced by tripwires that must never fire; usage refusals
before any device access; manifest invariants; the ncu raw-CSV parser (thousands separators, byte/Kbyte/Mbyte/Gbyte,
binary units, ==PROF== preamble, malformed input); and fail-closed scoring of a synthetic bundle: the genuine bundle
PASSes, and every tamper (DRAM 1.26 x Q, PTX 1, missing stage, sm_61 certification, duplicate key, NaN, 1e309,
stale commit, ...) is rejected with the pre-registered verdict.
"""
import hashlib
import importlib.util
import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
RUNNER = os.path.join(ROOT, "scripts", "cp2_sm120.sh")
SCORER = os.path.join(HERE, "cp2_score.py")
MANIFEST = os.path.join(HERE, "cp2_manifest.json")

_spec = importlib.util.spec_from_file_location("cp2_score", SCORER)
S = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(S)

COMMIT = "0123456789abcdef0123456789abcdef01234567"
OTHER = "fedcba9876543210fedcba9876543210fedcba98"
ARCH = "sm_120"


def hdr(units=("byte", "byte")):
    h = '"ID","Process ID","Process Name","Host Name","Range Name","Device","CC","dram__bytes_read.sum","dram__bytes_write.sum"\n'
    u = '"","","","","","","","%s","%s"\n' % units
    return h + u


def row(rd, wr, rid=0):
    return '"%d","4242","bench_speed_range_strict","sm120-host","cp2","0","12.0","%s","%s"\n' % (rid, rd, wr)


def fmt_thousands(n):
    return "{:,}".format(n)


# ------------------------------------------------------------------------------------------------ synthetic bundle
class Bundle:
    """Raw evidence exactly as scripts/cp2_sm120.sh leaves it, receipted by cp2_score.build_receipt."""

    def __init__(self, base):
        self.m, self.msha = S.load_manifest(MANIFEST)
        self.out = os.path.join(base, "out")
        self.kit = os.path.join(base, "kit")
        os.makedirs(self.kit)
        S.write_atomic(os.path.join(self.kit, "optin.expected.json"), {"all_slots_crc": 3735928559, "source": "cpu strict"})
        for s in S.STAGES:
            os.makedirs(os.path.join(self.out, s))
            self.times(s, 30.0)

    def p(self, stage, name):
        return os.path.join(self.out, stage, name)

    def times(self, s, wall):
        S.write_atomic(self.p(s, "times.json"), {"started_utc": "2026-12-08T10:00:00Z", "finished_utc": "2026-12-08T10:00:30Z", "wall_s": wall})

    def cmds(self, s, rows):
        with open(self.p(s, "cmds.tsv"), "w") as f:
            for n, rc in rows:
                f.write("%s\t%d\t1.000\n" % (n, rc))

    def put(self, s, name, obj):
        S.write_atomic(self.p(s, name), obj)

    def text(self, s, name, t):
        d = os.path.dirname(self.p(s, name))
        os.makedirs(d, exist_ok=True)
        with open(self.p(s, name), "w") as f:
            f.write(t)

    def genuine(self):
        # P0
        self.cmds("P0", [("build", 0), ("cuobjdump_audit", 0), ("serial_attest", 0)])
        self.put("P0", "build.json", {"rc": 0, "cuda_arch": "120", "reused": False, "cmake_cuda_architectures": "120-real"})
        p0 = self.m["stages"][0]
        self.set_cuda_artifacts(p0["required_cuda_artifacts"])
        self.set_host_executables(p0["required_host_executables"])
        self.put("P0", "serial_attest.json", {"pin_exe_sha256": self.m["host"]["serial_pin_exe_sha256"], "local_exe_sha256": "e" * 64,
                                              "pin_match": False, "all_match": True,
                                              "cases": {c: {"match": True, "exe_sha256": "e" * 64, "run_status": "ok",
                                                            "files": {"a.tab": True, "swg_final.hot": True}}
                                                        for c in ("haringvliet01", "canairy_parent", "canairy_nest")}})
        # P1
        self.cmds("P1", [("haringvliet01", 0), ("cmp_haringvliet01", 0), ("canairy_parent", 0), ("cmp_canairy_parent", 0),
                         ("stage_nest", 0), ("canairy_nest", 0), ("cmp_canairy_nest", 0), ("r1_vram", 0)])
        for c, n, it in (("haringvliet01", 11, 18), ("canairy_parent", 7, 4), ("canairy_nest", 7, 4)):
            self.put("P1", c + ".cmp.json", {"ok": True, "identical": n, "dispatches": 1, "backends": ["cuda"], "iterations": [it],
                                             "problems": [], "files": {}})
        self.put("P1", "nest_feed.json", {"parent_sha256": "ab" * 32, "nest_input_sha256": "ab" * 32})
        sh = {"ok": True, "npoint": 1000000, "mdc": 36, "msc": 32, "arena_bytes": 6234100000, "arena_gb": 6.2341,
              "cuda_used_delta": 6300000000, "qtl2_checked": 9920, "qtl2_diffs": 0, "error": ""}
        self.put("P1", "r1_vram.json", {"ok": True, "backend": "cuda", "budget_bytes": 7200000000, "dcta_36x32": sh,
                                        "dcta_36x31": dict(sh, msc=31, arena_bytes=6057900000, qtl2_checked=9300)})
        # P2: ratio 1.0 on every row
        cmds = []
        for r in self.m["stages"][2]["rows"]:
            self.p2row(r, r["q_arch_bytes"])
            cmds += [("capture_" + r["tag"], 0), ("import_" + r["tag"], 0)]
        self.cmds("P2", cmds)
        # P3
        self.cmds("P3", [("optin", 0), ("cap48", 0)])
        self.p3run("optin.json", 65536, 0, 0)
        self.p3run("cap48.json", 0, 4, 49152)
        self.driver_rec("P3", "driver.json")
        # P4
        self.cmds("P4", [("FIX-WD-5", 0), ("TNF-MART-5", 0)])
        for pr, b in (("FIX-WD-5", 64), ("TNF-MART-5", 100)):
            self.put("P4", pr + ".json", self.inv(pr, b))
        # P5
        self.cmds("P5", [("v4_prod", 0)])
        self.put("P5", "v4.json", {"pass": True, "layers_complete": 4, "mutants_killed": 4, "subset": None, "wall_s": 170.0})
        return self

    def driver_rec(self, s, name, drv="bench_speed", source="build"):
        self.put(s, name, {"name": drv, "source": source, "path": "/x/build/cuda/tests/perf/" + drv, "sha256": "5e" * 32})

    def p3run(self, name, smem, slots, cap, crc=3735928559, **kw):
        d = {"binary_kind": "static_core", "mode": "transport", "profile": "strict", "backend": "cuda", "iters": 3,
             "smem_bytes": smem, "all_slots_crc": crc, "slots": slots, "global_slots": slots, "smem_cap": cap, "profile_iter": 0,
             "device": "NVIDIA GeForce RTX 5090 sm_120 driver-cuda 13010 runtime 13010"}
        d.update(kw)
        self.text("P3", name, json.dumps(d) + "\n")

    def cuda_artifact(self, a, lelf=None, lptx="", res=None, rcs=(0, 0, 0), exists=True):
        b = "audit/" + a.replace("/", "__")
        self.text("P0", b + ".lelf", "ELF file    1: %s.1.sm_120.cubin\nELF file    2: %s.2.sm_120.cubin\n" % (a, a) if lelf is None else lelf)
        self.text("P0", b + ".lptx", lptx)
        self.text("P0", b + ".res", "Resource usage:\n Common:\n  GLOBAL:0\n Function _Z6kernelv:\n  REG:176 STACK:0 SHARED:4096 LOCAL:0 CONSTANT[0]:400 TEXTURE:0 SURFACE:0 SAMPLER:0\n"
                  if res is None else res)
        self.put("P0", b + ".rc.json", {"exists": exists, "lelf_rc": rcs[0], "lptx_rc": rcs[1], "res_rc": rcs[2]})

    def host_exe(self, a, lptx=None, rc=0, exists=True, executable=True):
        b = "audit/" + a.replace("/", "__")
        self.text("P0", b + ".lptx", ("cuobjdump info    : File '%s' does not contain device code\n" % a) if lptx is None else lptx)
        self.put("P0", b + ".rc.json", {"exists": exists, "executable": executable, "lptx_rc": rc})

    def set_cuda_artifacts(self, names):
        self.text("P0", "artifacts_cuda.txt", "".join(n + "\n" for n in names))
        for a in names:
            self.cuda_artifact(a)

    def set_host_executables(self, names):
        self.text("P0", "artifacts_host.txt", "".join(n + "\n" for n in names))
        for a in names:
            self.host_exe(a)

    def inv(self, pr, b):
        return {"pass": True, "profile": pr, "batch": b, "parity": {"compared": 5713920, "mismatches": 0},
                "input_sha256": "cd" * 32, "physics": "M1-POS strict", "fp_profile": "strict", "case_it_ms": 30.3,
                "peak_vram_bytes": 2100000000, "variants_ok": b, "cold_finalist_identical": True}

    def p2row(self, r, total, split_sweeps=None, crc=1234567):
        rd = total * 3 // 4
        wr = total - rd
        tag = r["tag"]
        self.text("P2", tag + ".status", "ok\n")
        self.text("P2", tag + ".csv", "==PROF== Connected to process 4242\n" + hdr() + row(fmt_thousands(rd), fmt_thousands(wr)))
        ss = (4 if r["split"] else 0) if split_sweeps is None else split_sweeps
        drv = {"binary_kind": "static_core", "mode": "transport", "executor": r["executor"], "mapping": r["mapping"], "layout": "freq",
               "batch": r["batch"], "split_enabled": r["split"], "split_a_sweeps": ss, "all_slots_crc": crc, "median_ms": 1.0,
               "iters": 3, "profile_iter": 2}
        self.driver_rec("P2", tag + ".driver.json", r["driver"])
        self.text("P2", tag + ".log", "==PROF== Profiling range\n" + json.dumps(drv) + "\n==PROF== Disconnected\n")

    def receipts(self, commit=COMMIT, arch=ARCH, stages=S.STAGES):
        for s in stages:
            S.build_receipt(s, self.out, commit, arch, self.kit, self.m, self.msha)
        return self

    def score(self, commit=COMMIT):
        return S.score(self.out, commit, self.m, self.msha)

    def receipt_path(self, s):
        return os.path.join(self.out, "receipts", s + ".json")

    def edit_receipt(self, s, fn):
        p = self.receipt_path(s)
        r = S.load_strict(p)
        fn(r)
        S.write_atomic(p, r)


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="swg_cp2_test_")
        self.addCleanup(shutil.rmtree, self.tmp, True)   # also when the fixture itself raises (tearDown would not run)
        self.b = Bundle(self.tmp).genuine()

    def fresh(self):
        shutil.rmtree(self.tmp)
        self.setUp()

    def verdict(self, want, stage=None, contains=None):
        s = self.b.score()
        v = s["stages"][stage]["verdict"] if stage else s["verdict"]
        self.assertEqual(v, want, json.dumps(s["stages"], indent=1)[:3000])
        if stage:
            self.assertEqual(s["verdict"], want if want != "PASS" else s["verdict"])
        if contains:
            self.assertIn(contains, json.dumps(s))
        return s


# ------------------------------------------------------------------------------------------------ runner script
class TestRunner(unittest.TestCase):
    def env_tripwire(self, tmp):
        """PATH with nvidia-smi / ncu / cuobjdump / nvcc tripwires: any call writes a marker (must stay absent)."""
        d = os.path.join(tmp, "bin")
        os.makedirs(d)
        mark = os.path.join(tmp, "GPU_TOUCHED")
        for t in ("nvidia-smi", "ncu", "cuobjdump", "nvcc", "swg-gpu-lock"):
            p = os.path.join(d, t)
            with open(p, "w") as f:
                f.write("#!/bin/sh\necho \"$0 $*\" >> %s\nexit 99\n" % mark)
            os.chmod(p, 0o755)
        env = dict(os.environ)
        env["PATH"] = d + os.pathsep + env.get("PATH", "")
        env["SWG_GPU_LOCK_CMD"] = os.path.join(d, "swg-gpu-lock")
        env.pop("KIT", None)
        return env, mark

    def run_runner(self, args, env):
        return subprocess.run(["bash", RUNNER] + args, env=env, capture_output=True, text=True, timeout=120)

    def test_bash_syntax(self):
        r = subprocess.run(["bash", "-n", RUNNER], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)

    def test_shellcheck_if_installed(self):
        sc = shutil.which("shellcheck")
        if not sc:
            self.skipTest("shellcheck not installed")
        r = subprocess.run([sc, "-S", "error", RUNNER], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stdout)

    def test_dry_run_matches_manifest_and_touches_no_gpu(self):
        tmp = tempfile.mkdtemp(prefix="swg_cp2_dry_")
        try:
            env, mark = self.env_tripwire(tmp)
            out = "/tmp/swg_cp2_dryrun_%d" % os.getpid()
            r = self.run_runner(["--dry-run", "--out", out], env)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertFalse(os.path.exists(mark), "dry run touched a GPU tool: %s" % (open(mark).read() if os.path.exists(mark) else ""))
            self.assertFalse(os.path.exists(out), "dry run created the result directory")
            lines = r.stdout.splitlines()
            self.assertIn("ENV CUDA_DISABLE_PTX_JIT=1", lines)
            self.assertIn("ENV SWG_CUDA_ARCH=120", lines)
            self.assertIn("ENV CMAKE_CUDA_ARCHITECTURES=120-real", lines)
            m = S.load_strict(MANIFEST)
            got_stages = [ln.split()[1] for ln in lines if ln.startswith("STAGE ")]
            self.assertEqual(got_stages, [s["id"] for s in m["stages"]])
            for s in m["stages"]:
                self.assertIn("STAGE %s budget_s=%d" % (s["id"], s["budget_s"]), lines)
                for c in s["commands"]:
                    self.assertTrue(any(ln.startswith("CMD %s %s timeout_s=%d " % (s["id"], c["name"], c["timeout_s"])) for ln in lines), c)
                self.assertTrue(any(ln.startswith("RECEIPT %s %s/receipts/%s.json (atomic" % (s["id"], out, s["id"])) for ln in lines))
                self.assertTrue(any(ln.startswith("PRUNE %s " % s["id"]) for ln in lines))
            p2 = [ln for ln in lines if ln.startswith("CMD P2 capture ")][0]
            for tok in ("--replay-mode app-range", "--cache-control none",
                        "--metrics dram__bytes_read.sum,dram__bytes_write.sum"):
                self.assertIn(tok, p2)
            self.assertNotIn("--profile-from-start", p2)   # E40a: CUDA 13.x ncu refuses it under app-range replay
            self.assertEqual(len([ln for ln in lines if ln.startswith("ROW P2 ")]), 4)
            self.assertTrue(any(ln.startswith("SCORE ") for ln in lines))
            self.assertTrue(any(ln.startswith("SEAL ") for ln in lines))
            # stage subset
            r2 = self.run_runner(["--dry-run", "--out", out, "--stages", "P2,P4"], env)
            self.assertEqual([ln.split()[1] for ln in r2.stdout.splitlines() if ln.startswith("STAGE ")], ["P2", "P4"])
            self.assertFalse(os.path.exists(mark))
        finally:
            shutil.rmtree(tmp)

    def test_refusals_before_any_device_access(self):
        tmp = tempfile.mkdtemp(prefix="swg_cp2_ref_")
        try:
            env, mark = self.env_tripwire(tmp)
            cases = [["--dry-run", "--stages", "P9"],                         # unknown stage
                     ["--dry-run", "--out", "/home/elsewhere/cp2"],           # out outside allowed roots
                     ["--out", "/tmp/swg_cp2_nokit_%d" % os.getpid()],        # no --kit
                     ["--bogus"]]
            for a in cases:
                r = self.run_runner(a, env)
                self.assertEqual(r.returncode, 2, (a, r.stdout, r.stderr))
            self.assertFalse(os.path.exists(mark))
        finally:
            shutil.rmtree(tmp)


FAKE = {
    # machine lock replaced by a pass-through: the host's real GPU lock is never taken by this test
    "lock": '#!/bin/bash\nwhile [[ $# -gt 0 && "$1" != -- ]]; do shift; done; shift; exec "$@"\n',
    "nvidia-smi": '#!/bin/bash\ncase "$*" in\n *--query-gpu*) echo "NVIDIA GeForce RTX 5090, 12.0, 0, 300, 32607, 580.95";;\n'
                  ' *--query-compute-apps*) ;;\n *) echo "fake nvidia-smi -q";;\nesac\n',
    "ncu": '#!/bin/bash\nif [[ "$1" == --version ]]; then echo "fake ncu 2026.1"; exit 0; fi\n'
           # E40a: like CUDA 13.x ncu on the RTX 5090 (run-82e536b704e2 phase2/P2/ncu_probe.log): app-range + profile-from-start
           'for a in "$@"; do [[ "$a" == --profile-from-start ]] && { echo "==ERROR== Option profile-from-start is not supported during range replay."; exit 9; }; done\n'
           'if [[ "$1" == --import ]]; then\n  q=143571280; [[ "$2" == *b8* ]] && q=1148570240\n'
           '  echo \'"ID","Range Name","dram__bytes_read.sum","dram__bytes_write.sum"\'\n  echo \'"","","byte","byte"\'\n'
           '  printf \'"0","cp2","%s","%s"\\n\' "$(printf "%\'d" $((q/2)))" "$(printf "%\'d" $((q-q/2)))"; exit 0\nfi\n'
           'while [[ $# -gt 0 ]]; do\n  case "$1" in --export) x=$2; shift 2;; -f) shift; break;; *) shift;; esac\ndone\n'
           'echo "==PROF== fake range"; : > "$x.ncu-rep"; exec "$@"\n',
    # one fake driver for P2 (sordup.swgc, --profile-iter echoed) and P3 (optin.swgc, --smem-cap echoed), like the real binary
    "bench_speed": '#!/bin/bash\nb=1 ex= map= sp=false ss=0 it=6 pi=0 cap=0 capf=\nwhile [[ $# -gt 0 ]]; do case "$1" in\n'
                   ' --batch) b=$2; shift 2;; --executor) ex=$2; shift 2;; --mapping) map=$2; shift 2;; --iters) it=$2; shift 2;;\n'
                   ' --profile-iter) pi=$2; shift 2;; --smem-cap) cap=$2; shift 2;; --capsule) capf=$2; shift 2;;\n'
                   ' --enable-ab-split) sp=true; ss=4; shift;; *) shift;; esac; done\n'
                   'if [[ "$capf" == *optin.swgc ]]; then s=65536 sl=0; [[ "$cap" == 49152 ]] && s=0 sl=4\n'
                   '  echo "{\\"mode\\":\\"transport\\",\\"profile\\":\\"strict\\",\\"iters\\":$it,\\"smem_bytes\\":$s,'
                   '\\"all_slots_crc\\":3735928559,\\"slots\\":$sl,\\"global_slots\\":$sl,\\"smem_cap\\":$cap,\\"profile_iter\\":$pi}"; exit 0; fi\n'
                   'echo "{\\"mode\\":\\"transport\\",\\"executor\\":\\"$ex\\",\\"mapping\\":\\"$map\\",\\"layout\\":\\"freq\\",'
                   '\\"batch\\":$b,\\"split_enabled\\":$sp,\\"split_a_sweeps\\":$ss,\\"all_slots_crc\\":77,\\"median_ms\\":1.5,'
                   '\\"iters\\":$it,\\"profile_iter\\":$pi}"\n',
    "inverse": '#!/bin/bash\ncat > "$3" <<EOF\n{"pass": true, "profile": "$1", "batch": $2, "parity": {"compared": 1000, "mismatches": 0},'
               ' "input_sha256": "%s", "physics": "M1-POS",' % ("ab" * 32) + ' "fp_profile": "strict", "case_it_ms": 12.5,'
               ' "peak_vram_bytes": 1000000, "variants_ok": $2, "cold_finalist_identical": true}\nEOF\n',
    "v4-prod": '#!/bin/bash\necho \'{"pass": true, "layers_complete": 4, "mutants_killed": 4}\' > "$2"\n',
}


class TestRunnerEndToEndFakeTools(unittest.TestCase):
    """scripts/cp2_sm120.sh P2-P5 for real (bash plumbing, receipts, pruning, resume, blocking) with every GPU tool,
    driver and launcher replaced by a CPU-only fake. P0/P1 would compile / run swangpu and are covered by scoring tests."""

    def setUp(self):
        if subprocess.run(["git", "-C", ROOT, "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True).stdout.strip():
            self.skipTest("tracked files modified: the runner (correctly) refuses a dirty tree; run the gate on a commit")
        self.tmp = tempfile.mkdtemp(prefix="swg_cp2_e2e_")
        self.bin = os.path.join(self.tmp, "bin")
        self.kit = os.path.join(self.tmp, "kit")
        os.makedirs(self.bin)
        os.makedirs(os.path.join(self.kit, "bin"))
        if os.path.exists(os.path.join(ROOT, "build", "cuda", "tests", "perf", "bench_speed")):
            self.skipTest("a local build/cuda/tests/perf/bench_speed exists: P2/P3 would drive the real binary, not the fake")
        where = {"lock": self.bin, "nvidia-smi": self.bin, "ncu": self.bin, "bench_speed": os.path.join(self.kit, "bin"),
                 "inverse": self.kit, "v4-prod": self.kit}
        for name, body in FAKE.items():
            p = os.path.join(where[name], name)
            with open(p, "w") as f:
                f.write(body)
            os.chmod(p, 0o755)
        for n in ("sordup.swgc", "optin.swgc", "v4-manifest.json"):
            with open(os.path.join(self.kit, n), "w") as f:
                f.write("{}\n")
        S.write_atomic(os.path.join(self.kit, "optin.expected.json"), {"all_slots_crc": 3735928559})
        self.env = dict(os.environ, PATH=self.bin + os.pathsep + os.environ.get("PATH", ""),
                        SWG_GPU_LOCK_CMD=os.path.join(self.bin, "lock"), SWG_CPUS_TIMING=os.environ.get("SWG_CPUS_TIMING_TEST", "5,11"))
        self.env.pop("KIT", None)
        self.out = "/tmp/swg_cp2_e2e_%d" % os.getpid()

    def tearDown(self):
        if hasattr(self, "tmp"):
            for d in (self.out, self.tmp):
                if os.path.isdir(d):
                    for dp, dn, fn in os.walk(d):
                        os.chmod(dp, 0o755)
                    shutil.rmtree(d)

    def run_runner(self, *extra):
        return subprocess.run(["bash", RUNNER, "--kit", self.kit, "--out", self.out, "--stages", "P2,P3,P4,P5"] + list(extra),
                              env=self.env, capture_output=True, text=True, timeout=300)

    def test_p2_to_p5_resume_and_blocked(self):
        r = self.run_runner()
        self.assertEqual(r.returncode, 3, r.stdout + r.stderr)        # P0/P1 not run -> INCOMPLETE, never PASS
        summ = S.load_strict(os.path.join(self.out, "summary.json"))
        for s in ("P2", "P3", "P4", "P5"):
            self.assertEqual(summ["stages"][s]["verdict"], "PASS", (s, summ["stages"][s]))
        for s in ("P0", "P1"):
            self.assertEqual(summ["stages"][s]["verdict"], "INCOMPLETE")
        self.assertEqual(set(summ["q_ratios"].values()), {1.0})
        self.assertEqual(list(summ["certified"]), ["sm_120"])
        self.assertEqual([f for f in os.listdir(os.path.join(self.out, "P2")) if f.endswith(".ncu-rep")], [], "ncu reports not pruned")
        self.assertTrue(os.access(os.path.join(self.out, "summary.json"), os.W_OK), "a partial run must stay resumable (not sealed)")
        dev = S.load_strict(os.path.join(self.out, "device.json"))
        self.assertEqual(dev["arch"], "sm_120")
        # resume: every done receipt for this commit is kept, nothing re-runs
        mt = os.path.getmtime(os.path.join(self.out, "receipts", "P3.json"))
        r2 = self.run_runner("--resume")
        self.assertEqual(r2.returncode, 3, r2.stderr)
        self.assertEqual(r2.stdout.count("kept (--resume)"), 4, r2.stdout)
        self.assertEqual(mt, os.path.getmtime(os.path.join(self.out, "receipts", "P3.json")))
        # a stale-commit receipt is re-run on resume
        p4 = os.path.join(self.out, "receipts", "P4.json")
        rc = S.load_strict(p4)
        rc["commit"] = OTHER
        S.write_atomic(p4, rc)
        os.remove(os.path.join(self.kit, "v4-prod"))                    # and P5 now lacks its runner -> blocked on re-run
        os.remove(os.path.join(self.out, "receipts", "P5.json"))
        r3 = self.run_runner("--resume")
        self.assertEqual(r3.returncode, 3, r3.stderr)
        self.assertIn("P4: start", r3.stdout)
        summ = S.load_strict(os.path.join(self.out, "summary.json"))
        self.assertEqual(summ["stages"]["P4"]["verdict"], "PASS")
        self.assertEqual(summ["stages"]["P5"]["verdict"], "INCOMPLETE")
        self.assertIn("v4-prod", json.dumps(summ["stages"]["P5"]))
        self.assertTrue(any(n.startswith(".stale-P4-") for n in os.listdir(self.out)))

    def test_busy_or_wrong_card_refused(self):
        with open(os.path.join(self.bin, "nvidia-smi"), "w") as f:
            f.write('#!/bin/bash\ncase "$*" in *--query-gpu*) echo "NVIDIA GeForce GTX 1080 Ti, 6.1, 0, 300, 11264, 580.95";; esac\n')
        r = self.run_runner()
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn("is not the manifest card", r.stderr)
        self.assertFalse(os.path.exists(os.path.join(self.out, "receipts", "P2.json")))
        shutil.rmtree(self.out)
        with open(os.path.join(self.bin, "nvidia-smi"), "w") as f:
            f.write('#!/bin/bash\ncase "$*" in *--query-gpu*) echo "NVIDIA GeForce RTX 5090, 12.0, 97, 9000, 32607, 580.95";;'
                    ' *--query-compute-apps*) echo "4711, python3, 8000";; esac\n')
        r = self.run_runner()
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("GPU busy", r.stderr)
        self.assertIn("foreign compute apps", r.stderr)


# ------------------------------------------------------------------------------------------------ manifest
class TestManifest(unittest.TestCase):
    def test_invariants(self):
        m, _ = S.load_manifest(MANIFEST)
        self.assertEqual([s["id"] for s in m["stages"]], list(S.STAGES))
        self.assertLessEqual(sum(s["budget_s"] for s in m["stages"]), 40 * 60)
        self.assertEqual(m["card"]["arch"], "sm_120")
        self.assertEqual(m["env"], {"CUDA_DISABLE_PTX_JIT": "1", "SWG_CUDA_ARCH": "120"})
        self.assertEqual(m["bundle_max_bytes"], 20 * 2 ** 20)
        p2 = m["stages"][2]
        self.assertEqual(p2["ncu_metrics"], ["dram__bytes_read.sum", "dram__bytes_write.sum"])
        self.assertEqual(p2["ncu_flags"], ["--replay-mode", "app-range", "--cache-control", "none"])
        self.assertEqual(p2["predicates"]["max_ratio"], 1.25)
        self.assertEqual(p2["predicates"]["measured_arch"], "sm_120")
        self.assertIn("sm_61", p2["predicates"]["never_certifies"])
        self.assertTrue(all(S.is_int(r["q_arch_bytes"]) and r["q_arch_bytes"] > 0 for r in p2["rows"]))
        p1 = m["stages"][1]["predicates"]["cases"]
        self.assertEqual({c: v["identical"] for c, v in p1.items()}, {"haringvliet01": 11, "canairy_parent": 7, "canairy_nest": 7})
        self.assertEqual(m["stages"][4]["runs"], [{"profile": "FIX-WD-5", "batch": 64}, {"profile": "TNF-MART-5", "batch": 100}])

    def test_manifest_strict(self):
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
            f.write(open(MANIFEST).read().replace('"total_budget_s": 2280', '"total_budget_s": 2280, "total_budget_s": 1'))
        try:
            with self.assertRaises(S.StrictJSONError):
                S.load_manifest(f.name)
        finally:
            os.remove(f.name)

    def test_manifest_case_iterations_match_case_json(self):
        m, _ = S.load_manifest(MANIFEST)
        for c, v in m["stages"][1]["predicates"]["cases"].items():
            cj = os.path.join(ROOT, "tests", "cases", c, "case.json")
            self.assertEqual(S.load_strict(cj)["iterations"], v["iterations"], c)


# ------------------------------------------------------------------------------------------------ ncu CSV parser
class TestNcuCsv(unittest.TestCase):
    def test_thousands_and_base_bytes(self):
        r = S.parse_ncu_csv("==PROF== Connected\n" + hdr() + row("107,678,460", "35,892,820"))
        self.assertEqual((r["read_bytes"], r["write_bytes"], r["total_bytes"], r["ranges"]), (107678460, 35892820, 143571280, 1))

    def test_units_decimal_and_binary(self):
        self.assertEqual(S.parse_ncu_csv(hdr(("Kbyte", "Mbyte")) + row("1,500.5", "2.25"))["total_bytes"], 1500500 + 2250000)
        self.assertEqual(S.parse_ncu_csv(hdr(("Gbyte", "byte")) + row("1.148570240", "0"))["total_bytes"], 1148570240)
        self.assertEqual(S.parse_ncu_csv(hdr(("KiByte", "MiByte")) + row("1", "1"))["total_bytes"], 1024 + 1048576)

    def test_sums_multiple_ranges(self):
        r = S.parse_ncu_csv(hdr(("Mbyte", "Mbyte")) + row("100", "40", 0) + row("3.5", "0.07128", 1))
        self.assertEqual((r["total_bytes"], r["ranges"]), (143571280, 2))

    def test_rejects(self):
        bad = [
            "no header at all\n1,2\n",
            hdr().replace("dram__bytes_write.sum", "dram__sectors_write.sum") + row("1", "2"),     # metric missing
            hdr(("furlong", "byte")) + row("1", "2"),                                              # unknown unit
            hdr(),                                                                                 # no data row
            hdr() + row("n/a", "2"),                                                               # n/a
            hdr() + row("nan", "2"),                                                               # nan
            hdr() + row("-5", "2"),                                                                # negative
            hdr() + row("1e309", "2"),                                                             # overflow
            hdr() + '"0","1"\n',                                                                   # ragged row
        ]
        for t in bad:
            with self.assertRaises(S.NcuError, msg=t[:80]):
                S.parse_ncu_csv(t)

    def test_cli(self):
        with tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False) as f:
            f.write(hdr() + row("1,000", "24"))
        try:
            r = subprocess.run([sys.executable, "-I", SCORER, "ncu-csv", f.name], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertEqual(S.loads_strict(r.stdout)["total_bytes"], 1024)
        finally:
            os.remove(f.name)


# ------------------------------------------------------------------------------------------------ strict JSON
class TestStrictJson(unittest.TestCase):
    def test_rejects(self):
        for t in ('{"a":1,"a":2}', '{"x":{"y":1,"y":1}}', '{"a":NaN}', '{"a":Infinity}', '{"a":-Infinity}', '{"a":1e309}'):
            with self.assertRaises(S.StrictJSONError, msg=t):
                S.loads_strict(t)

    def test_dumps_refuses_nan(self):
        with self.assertRaises(ValueError):
            S.dumps({"a": float("nan")})


# ------------------------------------------------------------------------------------------------ scoring
class TestScoreGenuine(Base):
    def test_genuine_full_bundle_passes(self):
        self.b.receipts()
        s = self.verdict("PASS")
        self.assertEqual(s["certified"], {"sm_120": sorted(r["tag"] for r in self.b.m["stages"][2]["rows"])})
        self.assertEqual(s["does_not_certify"], ["sm_61"])
        self.assertTrue(all(v == 1.0 for v in s["q_ratios"].values()))

    def test_deterministic_summary_and_cli_exit_codes(self):
        self.b.receipts()
        a = subprocess.run([sys.executable, "-I", SCORER, "score", self.b.out, "--commit", COMMIT, "--write"], capture_output=True, text=True)
        self.assertEqual(a.returncode, 0, a.stdout + a.stderr)
        first = open(os.path.join(self.b.out, "summary.json"), "rb").read()
        b = subprocess.run([sys.executable, "-I", SCORER, "score", self.b.out, "--commit", COMMIT, "--write"], capture_output=True, text=True)
        self.assertEqual(b.returncode, 0)
        self.assertEqual(first, open(os.path.join(self.b.out, "summary.json"), "rb").read())
        S.loads_strict(first)
        # sealed (read-only) summary is never overwritten
        os.chmod(os.path.join(self.b.out, "summary.json"), stat.S_IRUSR)
        c = subprocess.run([sys.executable, "-I", SCORER, "score", self.b.out, "--commit", COMMIT, "--write"], capture_output=True, text=True)
        self.assertNotEqual(c.returncode, 0)
        self.assertIn("sealed", c.stderr)
        os.chmod(os.path.join(self.b.out, "summary.json"), stat.S_IRUSR | stat.S_IWUSR)
        d = subprocess.run([sys.executable, "-I", SCORER, "score", self.b.out, "--commit", OTHER], capture_output=True, text=True)
        self.assertEqual(d.returncode, 1)
        os.remove(self.b.receipt_path("P2"))
        e = subprocess.run([sys.executable, "-I", SCORER, "score", self.b.out, "--commit", COMMIT], capture_output=True, text=True)
        self.assertEqual(e.returncode, 3)

    def test_ratio_exactly_at_gate_passes(self):
        r0 = self.b.m["stages"][2]["rows"][0]
        self.b.p2row(r0, r0["q_arch_bytes"] * 5 // 4)
        self.b.receipts()
        s = self.verdict("PASS")
        self.assertEqual(s["q_ratios"][r0["tag"]], 1.25)


class TestScoreNegative(Base):
    # --- the pre-registered fail-first probes
    def test_dram_1_26_fails(self):
        r0 = self.b.m["stages"][2]["rows"][0]
        self.b.p2row(r0, r0["q_arch_bytes"] * 126 // 100)
        self.b.receipts()
        self.verdict("FAIL", "P2", "1.2600 > 1.25")

    def test_ptx_one_fails(self):
        self.b.text("P0", "audit/libswg_host.so.lptx", "PTX file    1: libswg_host.1.sm_120.ptx\n")
        self.b.receipts()
        self.verdict("FAIL", "P0", "ptx_count 1")

    def test_missing_stage_p2_incomplete(self):
        self.b.receipts(stages=("P0", "P1", "P3", "P4", "P5"))
        s = self.verdict("INCOMPLETE", "P2", "receipt missing")
        self.assertEqual(s["certified"], {})
        self.assertEqual(s["does_not_certify"], ["sm_61"])

    def test_sm61_card_cannot_be_certified_by_sm120(self):
        self.b.receipts()
        self.b.edit_receipt("P2", lambda r: r["results"]["rows"][0].__setitem__("certifies", ["sm_61"]))
        self.verdict("FAIL", "P2", "a capture certifies only its own card")
        self.b.edit_receipt("P2", lambda r: r["results"]["rows"][0].__setitem__("certifies", ["sm_120", "sm_61"]))
        self.verdict("FAIL", "P2")

    def test_capture_on_sm61_rejected(self):
        self.b.receipts(arch="sm_61")
        s = self.verdict("FAIL")
        for st in S.STAGES:
            self.assertEqual(s["stages"][st]["verdict"], "FAIL", st)
        self.assertEqual(s["certified"], {})

    def test_row_measured_on_other_card(self):
        self.b.receipts()
        self.b.edit_receipt("P2", lambda r: r["results"]["rows"][1].__setitem__("measured_arch", "sm_61"))
        self.verdict("FAIL", "P2")

    def test_duplicate_key_nan_overflow_rejected(self):
        self.b.receipts()
        p = self.b.receipt_path("P1")
        good = open(p).read()
        for bad in (good.replace('"stage": "P1"', '"stage": "P1", "stage": "P1"', 1),
                    good.replace('"wall_s": 30.0', '"wall_s": NaN', 1),
                    good.replace('"wall_s": 30.0', '"wall_s": 1e309', 1),
                    good.replace('"wall_s": 30.0', '"wall_s": Infinity', 1),
                    good[: len(good) // 2]):
            self.assertNotEqual(bad, good)
            with open(p, "w") as f:
                f.write(bad)
            self.verdict("FAIL", "P1", "malformed receipt")

    def test_duplicate_key_in_raw_evidence_refused_at_receipt(self):
        self.b.text("P1", "r1_vram.json", '{"ok": true, "ok": false}')
        with self.assertRaises(S.StrictJSONError):
            self.b.receipts()
        self.b.text("P3", "optin.json", '{"smem_bytes": 65536, "all_slots_crc": NaN}\n')
        with self.assertRaises(S.StrictJSONError):
            S.build_receipt("P3", self.b.out, COMMIT, ARCH, self.b.kit, self.b.m, self.b.msha)

    def test_stale_commit_receipt_fails(self):
        self.b.receipts()
        S.build_receipt("P3", self.b.out, OTHER, ARCH, self.b.kit, self.b.m, self.b.msha)
        self.verdict("FAIL", "P3", "stale receipt")

    def test_non_hex_commit_fails(self):
        self.b.receipts()
        s = S.score(self.b.out, "HEAD", self.b.m, self.b.msha)
        self.assertEqual(s["verdict"], "FAIL")

    def test_other_manifest_fails(self):
        self.b.receipts()
        self.b.edit_receipt("P4", lambda r: r.__setitem__("manifest_sha256", "0" * 64))
        self.verdict("FAIL", "P4", "another manifest")

    # --- further fail-closed probes per stage
    def test_failed_or_timed_out_command(self):
        self.b.cmds("P5", [("v4_prod", 124)])
        self.b.receipts()
        self.verdict("FAIL", "P5")

    def test_no_command_ran(self):
        os.remove(self.b.p("P3", "cmds.tsv"))
        self.b.receipts()
        self.verdict("FAIL", "P3")

    def test_blocked_stage_incomplete(self):
        self.b.text("P5", "BLOCKED", "no kit v4-prod runner\n")
        self.b.receipts()
        self.verdict("INCOMPLETE", "P5", "no kit v4-prod runner")

    def test_p0_wrong_arch_spill_missing_artifact_serial(self):
        self.b.text("P0", "audit/m1pos_vram.lelf", "ELF file    1: m1pos_vram.1.sm_61.cubin\n")
        self.b.receipts()
        self.verdict("FAIL", "P0", "cubin archs")
        self.fresh()
        self.b.text("P0", "audit/swg-replay.res", " Function f:\n  REG:255 STACK:16 SHARED:0 LOCAL:8\n")
        self.b.receipts()
        self.verdict("FAIL", "P0", "stack/local")
        self.fresh()
        os.remove(self.b.p("P0", "audit/host__swangpu.lptx"))
        self.b.receipts()
        self.verdict("FAIL", "P0", "missing audit text")
        self.fresh()
        sa = S.load_strict(self.b.p("P0", "serial_attest.json"))
        sa["cases"]["canairy_nest"]["match"] = False
        self.b.put("P0", "serial_attest.json", sa)
        self.b.receipts()
        self.verdict("FAIL", "P0", "reproduce the reference")
        self.fresh()
        self.b.put("P0", "build.json", {"rc": 0, "cuda_arch": "61"})
        self.b.receipts()
        self.verdict("FAIL", "P0", "build arch")

    def test_p1_probes(self):
        cj = S.load_strict(self.b.p("P1", "haringvliet01.cmp.json"))
        self.b.put("P1", "haringvliet01.cmp.json", dict(cj, identical=10))
        self.b.receipts()
        self.verdict("FAIL", "P1", "identical 10")
        self.fresh()
        self.b.put("P1", "canairy_parent.cmp.json", {"ok": True, "identical": 7, "backends": ["cuda", "cpu"], "iterations": [4, 4], "problems": []})
        self.b.receipts()
        self.verdict("FAIL", "P1", "backends")
        self.fresh()
        self.b.put("P1", "canairy_nest.cmp.json", {"ok": True, "identical": 7, "backends": ["cuda"], "iterations": [5], "problems": []})
        self.b.receipts()
        self.verdict("FAIL", "P1", "iterations")
        self.fresh()
        self.b.put("P1", "nest_feed.json", {"parent_sha256": "ab" * 32, "nest_input_sha256": "cd" * 32})
        self.b.receipts()
        self.verdict("FAIL", "P1", "nest not fed")
        self.fresh()
        r1 = S.load_strict(self.b.p("P1", "r1_vram.json"))
        r1["dcta_36x31"]["arena_bytes"] = 7200000001
        self.b.put("P1", "r1_vram.json", r1)
        self.b.receipts()
        self.verdict("FAIL", "P1", "R1 dcta_36x31 arena_bytes")

    def test_p2_counters_unavailable_incomplete_only_with_evidence(self):
        r0 = self.b.m["stages"][2]["rows"][0]
        self.b.text("P2", r0["tag"] + ".status", "counters_unavailable\n")
        self.b.text("P2", r0["tag"] + ".log", "==ERROR== ERR_NVGPUCTRPERM - The user does not have permission\n")
        os.remove(self.b.p("P2", r0["tag"] + ".csv"))
        rows = [("capture_" + r["tag"], 1 if r is r0 else 0) for r in self.b.m["stages"][2]["rows"]]
        self.b.cmds("P2", rows)
        self.b.receipts()
        self.verdict("INCOMPLETE", "P2", "counters unavailable")
        # the same claim without the profiler's permission error is not believed
        self.b.text("P2", r0["tag"] + ".log", "segfault\n")
        self.b.receipts()
        self.verdict("FAIL", "P2")

    def test_p2_zero_activity_split_coverage_crc_dispatch(self):
        rows = self.b.m["stages"][2]["rows"]
        self.b.p2row(rows[0], 0)
        self.b.receipts()
        self.verdict("FAIL", "P2", "inconsistent activity")
        self.fresh()
        self.b.p2row(rows[1], rows[1]["q_arch_bytes"], split_sweeps=0)
        self.b.receipts()
        self.verdict("FAIL", "P2", "split-A coverage")
        self.fresh()
        self.b.p2row(rows[3], rows[3]["q_arch_bytes"], crc=999)
        self.b.receipts()
        self.verdict("FAIL", "P2", "CRC differ")
        self.fresh()
        self.b.text("P2", rows[2]["tag"] + ".log", json.dumps({"executor": "levels", "mapping": "warp", "batch": 8, "split_a_sweeps": 0, "all_slots_crc": 1234567}) + "\n")
        self.b.receipts()
        self.verdict("FAIL", "P2", "driver dispatch")
        self.fresh()
        os.remove(self.b.p("P2", rows[2]["tag"] + ".status"))
        self.b.receipts()
        self.verdict("FAIL", "P2", "status 'missing'")
        self.fresh()
        self.b.text("P2", rows[0]["tag"] + ".csv", hdr() + row("n/a", "1"))
        self.b.receipts()
        self.verdict("FAIL", "P2", "parse_error")

    def test_p2_receipt_cannot_choose_its_own_q(self):
        r0 = self.b.m["stages"][2]["rows"][0]
        self.b.p2row(r0, r0["q_arch_bytes"] * 2)
        self.b.receipts()
        self.b.edit_receipt("P2", lambda r: r["results"]["rows"][0].__setitem__("q_arch_bytes", r0["q_arch_bytes"] * 2))
        self.verdict("FAIL", "P2", "> 1.25")

    def test_p3_probes(self):
        self.b.text("P3", "optin.json", json.dumps({"smem_bytes": 49152, "all_slots_crc": 3735928559}) + "\n")
        self.b.receipts()
        self.verdict("FAIL", "P3", "opt-in smem_bytes")
        self.fresh()
        self.b.text("P3", "optin.json", json.dumps({"smem_bytes": 101377, "all_slots_crc": 3735928559}) + "\n")
        self.b.receipts()
        self.verdict("FAIL", "P3", "opt-in smem_bytes")
        self.fresh()
        self.b.text("P3", "cap48.json", json.dumps({"smem_bytes": 49152, "all_slots_crc": 1}) + "\n")
        self.b.receipts()
        self.verdict("FAIL", "P3", "cap48 CRC")
        self.fresh()
        S.write_atomic(os.path.join(self.b.kit, "optin.expected.json"), {"all_slots_crc": 7})
        self.b.receipts()
        self.verdict("FAIL", "P3", "staged serial CRC")
        self.fresh()
        os.remove(os.path.join(self.b.kit, "optin.expected.json"))
        self.b.receipts()
        self.verdict("INCOMPLETE", "P3", "no staged strict serial CRC")

    def test_p4_probes(self):
        self.b.put("P4", "TNF-MART-5.json", self.b.inv("TNF-MART-5", 64))
        self.b.receipts()
        self.verdict("FAIL", "P4", "echoed profile/batch")
        self.fresh()
        self.b.put("P4", "FIX-WD-5.json", dict(self.b.inv("FIX-WD-5", 64), parity={"compared": 10, "mismatches": 1}))
        self.b.receipts()
        self.verdict("FAIL", "P4", "parity")
        self.fresh()
        self.b.put("P4", "FIX-WD-5.json", dict(self.b.inv("FIX-WD-5", 64), parity={"compared": 0, "mismatches": 0}))
        self.b.receipts()
        self.verdict("FAIL", "P4", "parity")
        self.fresh()
        d = self.b.inv("FIX-WD-5", 64)
        del d["input_sha256"]
        self.b.put("P4", "FIX-WD-5.json", d)
        self.b.receipts()
        self.verdict("FAIL", "P4", "missing fields")
        self.fresh()
        os.remove(self.b.p("P4", "FIX-WD-5.json"))
        os.remove(self.b.p("P4", "TNF-MART-5.json"))
        self.b.cmds("P4", [("coastal", 0)])
        self.b.put("P4", "coastal.json", {"pass": True, "complete": True, "profiles": {}})
        self.b.receipts()
        self.verdict("INCOMPLETE", "P4", "coastal synthetic fallback")

    def test_p5_probes(self):
        self.b.put("P5", "v4.json", {"pass": True, "layers_complete": 3, "mutants_killed": 4})
        self.b.receipts()
        self.verdict("FAIL", "P5", "layers_complete")
        self.fresh()
        self.b.put("P5", "v4.json", {"pass": True, "layers_complete": 4, "mutants_killed": 3})
        self.b.receipts()
        self.verdict("FAIL", "P5", "mutants_killed")
        self.fresh()
        self.b.put("P5", "v4.json", {"pass": True, "layers_complete": 2, "mutants_killed": 0, "subset": ["har-fixed", "har-free"]})
        self.b.receipts()
        self.verdict("INCOMPLETE", "P5", "explicit subset")
        self.fresh()
        self.b.put("P5", "v4.json", {"pass": False, "layers_complete": 4, "mutants_killed": 4})
        self.b.receipts()
        self.verdict("FAIL", "P5")

    def test_bundle_over_20mb_fails(self):
        self.b.receipts()
        with open(self.b.p("P5", "huge.bin"), "wb") as f:
            f.truncate(21 * 2 ** 20)   # sparse: no real disk use
        self.verdict("FAIL", None, "bundle")

    def test_half_written_receipt_is_not_a_receipt(self):
        self.b.receipts()
        p = self.b.receipt_path("P4")
        os.replace(p, p + ".tmp.12345")   # killed between write and rename
        s = self.verdict("INCOMPLETE", "P4", "receipt missing")
        self.assertEqual(s["verdict"], "INCOMPLETE")

    def test_write_atomic_leaves_no_tmp(self):
        self.b.receipts()
        self.assertEqual([f for f in os.listdir(os.path.join(self.b.out, "receipts")) if ".tmp." in f], [])


# ------------------------------------------------------------------------------------------------ serial attestation
class TestSerialAttest(unittest.TestCase):
    def test_cross_host_binary_with_identical_outputs(self):
        tmp = tempfile.mkdtemp(prefix="swg_cp2_sa_")
        old = S.ROOT
        try:
            S.ROOT = os.path.join(tmp, "root")
            os.makedirs(os.path.join(S.ROOT, "cmake"))
            with open(os.path.join(S.ROOT, "cmake", "oracle_pin.txt"), "w") as f:
                f.write("# pin\nexe_sha256: " + "b" * 64 + "\n")
            ser = os.path.join(tmp, "serial")
            for c, files in (("haringvliet01", {"a.tab": b"tab", "swg_final.hot": b"\x00\x01"}), ("canairy_nest", {"n.mat": b"mat"})):
                d = os.path.join(S.ROOT, "tests", "cases", c)
                os.makedirs(d)
                rd = os.path.join(ser, c)
                os.makedirs(rd)
                outs = {}
                for n, data in files.items():
                    with open(os.path.join(rd, n), "wb") as f:
                        f.write(data)
                    outs[n] = S.sha256_file(os.path.join(rd, n))
                S.write_atomic(os.path.join(d, "case.json"), {"reference": {"outputs": outs, "exe_sha256": "b" * 64}})
                S.write_atomic(os.path.join(rd, "run.json"), {"exe_sha256": "e" * 64, "status": "ok"})
            r = S.serial_attest(ser, ["haringvliet01", "canairy_nest"])
            self.assertTrue(r["all_match"])
            self.assertFalse(r["pin_match"])            # sm120-host binary differs from the dev-host pin: recorded
            self.assertEqual(r["local_exe_sha256"], "e" * 64)
            with open(os.path.join(ser, "canairy_nest", "n.mat"), "wb") as f:
                f.write(b"MAT")                         # one flipped output byte
            self.assertFalse(S.serial_attest(ser, ["haringvliet01", "canairy_nest"])["all_match"])
            os.remove(os.path.join(ser, "haringvliet01", "a.tab"))
            r = S.serial_attest(ser, ["haringvliet01"])
            self.assertFalse(r["all_match"])
            self.assertFalse(S.serial_attest(ser, [])["all_match"])
        finally:
            S.ROOT = old
            shutil.rmtree(tmp)


# ------------------------------------------------------------------------------------------------ r1 closure probes
# One test per probe of the Pass-1 critique (review m2-cp2-kit-2026-12-07, $SWG_DATA/cr-v4-cp2-block/lane-b-probes.json);
# every one was a false PASS / false FAIL on c397199 and must be rejected (or accepted) as pre-registered now.
class TestR1P0Census(Base):
    def test_p0_cuobjdump_lptx_res_failed_false_pass(self):
        # probe: every .lptx = cuobjdump fatal, every .res = "" (rc recorded 0) -> 0 functions -> FAIL
        for a in self.b.m["stages"][0]["required_cuda_artifacts"]:
            self.b.cuda_artifact(a, lptx="cuobjdump fatal : Timeout or error\n", res="")
        self.b.receipts()
        self.verdict("FAIL", "P0", "functions 0")
        # the same with the real exit codes recorded (timeout 124 / fatal 1): FAIL on the rc itself
        self.fresh()
        self.b.cuda_artifact("libswg_host.so", rcs=(0, 124, 0))
        self.b.cuda_artifact("swg-replay", rcs=(1, 0, 0))
        self.b.receipts()
        s = self.verdict("FAIL", "P0", "cuobjdump lptx_rc 124")
        self.assertIn("swg-replay: cuobjdump lelf_rc 1", json.dumps(s))
        # bool is not an exit code; a missing rc file is not "0"
        self.fresh()
        self.b.put("P0", "audit/m1pos_vram.rc.json", {"exists": True, "lelf_rc": False, "lptx_rc": 0, "res_rc": 0})
        os.remove(self.b.p("P0", "audit/libswg_roi.so.rc.json"))
        self.b.receipts()
        s = self.verdict("FAIL", "P0", "m1pos_vram: cuobjdump lelf_rc False")
        self.assertIn("libswg_roi.so: missing audit exit codes", json.dumps(s))

    def test_p0_no_cubin_and_empty_lelf(self):
        self.b.cuda_artifact("libswg_batch.so", lelf="")
        self.b.receipts()
        s = self.verdict("FAIL", "P0", "libswg_batch.so: elf_count 0")
        self.assertIn("libswg_batch.so: cubin archs []", json.dumps(s))

    def test_p0_duplicate_dummy_artifact_omits_dsos_false_pass(self):
        # probe: four identical `dummy` lines in place of the census
        self.b.set_cuda_artifacts(["dummy"] * 4)
        self.b.receipts()
        s = self.verdict("FAIL", "P0", "duplicate audit entries ['dummy']")
        self.assertIn("missing", json.dumps(s))
        # one required DSO omitted / one duplicated
        self.fresh()
        req = self.b.m["stages"][0]["required_cuda_artifacts"]
        self.b.set_cuda_artifacts(req[:-1])
        self.b.receipts()
        self.verdict("FAIL", "P0", "m1pos_vram")
        self.fresh()
        self.b.set_cuda_artifacts(req + [req[0]])
        self.b.receipts()
        self.verdict("FAIL", "P0", "duplicate audit entries")
        # a missing host executable list
        self.fresh()
        os.remove(self.b.p("P0", "artifacts_host.txt"))
        self.b.receipts()
        self.verdict("FAIL", "P0", "host_executables: audited")

    def test_p0_real_fortran_swangpu_no_device_code_passes(self):
        # probe: real Fortran swangpu has no device code -> must NOT fail the cubin audit
        for a in ("host/swangpu", "val/host/swangpu"):
            self.b.host_exe(a, rc=0)
        self.b.receipts()
        self.verdict("PASS", "P0")
        for a in ("host/swangpu", "val/host/swangpu"):   # cuobjdump may exit nonzero for "no device code"
            self.b.host_exe(a, rc=1)
        self.b.receipts()
        self.verdict("PASS", "P0")

    def test_p0_host_executable_failures(self):
        self.b.host_exe("host/swangpu", lptx="PTX file    1: swangpu.1.sm_120.ptx\n")
        self.b.receipts()
        self.verdict("FAIL", "P0", "host/swangpu: ptx_count 1")
        self.fresh()
        self.b.host_exe("val/host/swangpu", lptx="", rc=124)                 # timeout, no "no device code" text
        self.b.receipts()
        self.verdict("FAIL", "P0", "val/host/swangpu: cuobjdump lptx_rc 124")
        self.fresh()
        self.b.host_exe("host/swangpu", executable=False)
        self.b.receipts()
        self.verdict("FAIL", "P0", "not executable")
        self.fresh()
        self.b.host_exe("host/swangpu", exists=False, executable=False, rc=127)
        self.b.receipts()
        self.verdict("FAIL", "P0", "host executable missing")

    def test_p0_pure_cpp_test_dsos_excluded(self):
        p0 = self.b.m["stages"][0]
        self.assertEqual(p0["excluded_from_cubin_audit"], ["tests/tmpl/libtest_dep_strict.so", "tests/tmpl/libtest_dep_prod.so"])
        for x in p0["excluded_from_cubin_audit"]:
            self.assertNotIn(x, p0["required_cuda_artifacts"] + p0["required_host_executables"])
        # sneaking a pure-C++ DSO into the cubin list is an unexpected entry, not a silent extra
        self.b.set_cuda_artifacts(p0["required_cuda_artifacts"] + ["tests/tmpl/libtest_dep_strict.so"])
        self.b.receipts()
        self.verdict("FAIL", "P0", "unexpected")

    def test_manifest_census_exact(self):
        p0 = self.b.m["stages"][0]
        self.assertEqual(p0["required_cuda_artifacts"], ["libswg_host.so", "val/libswg_host.so", "libswg_host_prod.so", "val/libswg_host_prod.so",
                                                         "libswg_batch.so", "libswg_roi.so", "swg-replay", "m1pos_vram",
                                                         "tests/perf/bench_speed", "tests/perf/bench_speed_prod", "batch_fp_tool",
                                                         "batch_fp_tool_val"])
        self.assertEqual(p0["required_host_executables"], ["host/swangpu", "val/host/swangpu"])
        self.assertNotIn("audited_artifacts", p0)
        self.assertNotIn("artifacts_min", p0["predicates"])
        txt = open(MANIFEST).read()
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
            dup = txt.replace('"batch_fp_tool_val"],', '"batch_fp_tool_val", "swg-replay"],', 1)
            self.assertNotEqual(dup, txt)
            f.write(dup)
        try:
            with self.assertRaises(S.StrictJSONError):
                S.load_manifest(f.name)
        finally:
            os.remove(f.name)

    def test_p0_serial_attest_mixed_exe_null_false_pass(self):
        # probe: local_exe_sha256 null (mixed / missing serial executables) and empty per-case files
        sa = S.load_strict(self.b.p("P0", "serial_attest.json"))
        sa["local_exe_sha256"] = None
        self.b.put("P0", "serial_attest.json", sa)
        self.b.receipts()
        self.verdict("FAIL", "P0", "local_exe_sha256 None")
        self.fresh()
        sa = S.load_strict(self.b.p("P0", "serial_attest.json"))
        for c in sa["cases"].values():
            c["files"] = {}
        self.b.put("P0", "serial_attest.json", sa)
        self.b.receipts()
        self.verdict("FAIL", "P0", "per-file reference matches {}")
        self.fresh()
        sa = S.load_strict(self.b.p("P0", "serial_attest.json"))
        sa["cases"]["canairy_nest"]["files"]["a.tab"] = 1                     # truthy but not True
        self.b.put("P0", "serial_attest.json", sa)
        self.b.receipts()
        self.verdict("FAIL", "P0", "serial canairy_nest")
        self.fresh()
        sa = S.load_strict(self.b.p("P0", "serial_attest.json"))
        sa["pin_exe_sha256"] = "f" * 64
        self.b.put("P0", "serial_attest.json", sa)
        self.b.receipts()
        self.verdict("FAIL", "P0", "pin_exe_sha256")

    def test_serial_attest_duplicate_pin_lines_rejected(self):
        tmp = tempfile.mkdtemp(prefix="swg_cp2_pin_")
        old = S.ROOT
        try:
            S.ROOT = os.path.join(tmp, "root")
            os.makedirs(os.path.join(S.ROOT, "cmake"))
            with open(os.path.join(S.ROOT, "cmake", "oracle_pin.txt"), "w") as f:
                f.write("exe_sha256: %s\nexe_sha256: %s\n" % (self.b.m["host"]["serial_pin_exe_sha256"], "a" * 64))
            r = S.serial_attest(os.path.join(tmp, "serial"), [])
            self.assertIsNone(r["pin_exe_sha256"])
            self.assertEqual(r["pin_lines"], 2)
        finally:
            S.ROOT = old
            shutil.rmtree(tmp)
        sa = S.load_strict(self.b.p("P0", "serial_attest.json"))
        sa["pin_exe_sha256"] = None
        self.b.put("P0", "serial_attest.json", sa)
        self.b.receipts()
        self.verdict("FAIL", "P0", "duplicate exe_sha256")

    def test_repo_oracle_pin_matches_manifest(self):
        pins = [ln.split(":", 1)[1].strip() for ln in open(os.path.join(ROOT, "cmake", "oracle_pin.txt")) if ln.startswith("exe_sha256:")]
        self.assertEqual(pins, [self.b.m["host"]["serial_pin_exe_sha256"]])


class TestR1Commands(Base):
    def test_eval_stage_ignores_rc124_and_empty_commands_false_pass(self):
        # probe: P5 receipt status done with rc 124; P1 receipt status done with commands []
        self.b.receipts()
        self.b.edit_receipt("P5", lambda r: r.__setitem__("commands", [{"name": "v4_prod", "rc": 124, "wall_s": 179.0}]))
        self.b.edit_receipt("P1", lambda r: r.__setitem__("commands", []))
        s = self.verdict("FAIL", "P5", "command v4_prod rc 124")
        self.assertEqual(s["stages"]["P1"]["verdict"], "FAIL")
        self.assertIn("no command ran", json.dumps(s["stages"]["P1"]))
        for bad in (None, {"name": "x", "rc": 0}, [{"name": "v4_prod", "rc": True}], [{"name": "v4_prod", "rc": 0.0}],
                    [{"name": "", "rc": 0}], ["v4_prod"]):
            self.b.edit_receipt("P5", lambda r: r.__setitem__("commands", bad))
            self.verdict("FAIL", "P5")

    def test_p2_counters_unavailable_never_pass_and_only_with_row_status(self):
        r0 = self.b.m["stages"][2]["rows"][0]
        self.b.receipts()
        # a nonzero capture rc is tolerated only for a row the receipt marks counters_unavailable (-> INCOMPLETE)
        self.b.edit_receipt("P2", lambda r: r["commands"][0].__setitem__("rc", 1))
        self.verdict("FAIL", "P2", "command capture_%s rc 1" % r0["tag"])

        def mark(r):
            r["commands"][0]["rc"] = 1
            r["results"]["rows"][0]["status"] = "counters_unavailable"
        self.b.edit_receipt("P2", mark)
        self.verdict("INCOMPLETE", "P2", "counters unavailable")
        self.b.edit_receipt("P2", lambda r: r["commands"][1].__setitem__("rc", 124))   # import of the same row: not tolerated
        self.verdict("FAIL", "P2", "rc 124")


class TestR1P2(Base):
    def test_p2_negative_read_bytes_ranges0_wrong_driver_fields_false_pass(self):
        rows = self.b.m["stages"][2]["rows"]
        q = rows[0]["q_arch_bytes"]
        probes = [
            (lambda x: x.update(read_bytes=-100000000, write_bytes=x["total_bytes"] + 100000000), "inconsistent activity"),
            (lambda x: x.update(read_bytes=True), "inconsistent activity"),
            (lambda x: x.update(read_bytes=float(x["read_bytes"])), "inconsistent activity"),
            (lambda x: x.update(total_bytes=x["total_bytes"] + 1), "inconsistent activity"),
            (lambda x: x.update(ranges=0), "profiled ranges 0"),
            (lambda x: x.pop("ranges"), "profiled ranges None"),
            (lambda x: x["driver"].update(mode="wrong_mode"), "mode/layout/split_enabled"),
            (lambda x: x["driver"].update(layout="dir"), "mode/layout/split_enabled"),
            (lambda x: x["driver"].update(split_enabled=True), "mode/layout/split_enabled"),
            (lambda x: x["driver"].update(split_enabled=0), "mode/layout/split_enabled"),
        ]
        self.b.receipts()
        good = S.load_strict(self.b.receipt_path("P2"))
        for fn, want in probes:
            r = S.loads_strict(json.dumps(good))
            fn(r["results"]["rows"][0])
            S.write_atomic(self.b.receipt_path("P2"), r)
            self.verdict("FAIL", "P2", want)
        # all at once (the critic's combined probe)
        r = S.loads_strict(json.dumps(good))
        x = r["results"]["rows"][0]
        x.update(read_bytes=-100000000, write_bytes=q + 100000000, ranges=0)
        x["driver"].update(mode="wrong_mode", layout="dir", split_enabled=True)
        S.write_atomic(self.b.receipt_path("P2"), r)
        self.verdict("FAIL", "P2")

    def test_p2_fractional_mbyte_rounding_mismatch(self):
        r = S.parse_ncu_csv(hdr(("Mbyte", "Mbyte")) + row("100.0000004", "43.5712794"))
        self.assertEqual((r["read_bytes"], r["write_bytes"]), (100000000, 43571279))
        self.assertEqual(r["total_bytes"], r["read_bytes"] + r["write_bytes"])
        r = S.parse_ncu_csv(hdr(("Mbyte", "Kbyte")) + row("0.0000005", "0.0005"))   # 0.5 + 0.5 bytes: each rounds once
        self.assertEqual(r["total_bytes"], r["read_bytes"] + r["write_bytes"])
        # end to end: the fractional CSV of a genuine capture scores PASS (was a false FAIL)
        r0 = self.b.m["stages"][2]["rows"][0]
        self.b.text("P2", r0["tag"] + ".csv", hdr(("Mbyte", "Mbyte")) + row("100.0000004", "43.5712794"))
        self.b.receipts()
        s = self.verdict("PASS", "P2")
        self.assertEqual(s["q_ratios"][r0["tag"]], round(143571279 / 143571280, 6))

    def test_ncu_header_matched_by_exact_csv_cell(self):
        h = '"ID","dram__bytes_read.sum.per_second","dram__bytes_write.sum.per_second"\n"","byte/second","byte/second"\n"0","1","2"\n'
        with self.assertRaises(S.NcuError):
            S.parse_ncu_csv(h)
        t = '"ID","dram__bytes_read.sum.per_second","dram__bytes_write.sum.per_second"\n' + hdr() + row("10", "20")
        self.assertEqual(S.parse_ncu_csv(t)["total_bytes"], 30)


class TestR1P3P4(Base):
    def test_p3_bool_and_unbounded_smem_optin_max_rejected(self):
        for bad in (True, 10 ** 9, 101377, 49152, "65536", 65536.0):
            self.fresh()
            S.write_atomic(os.path.join(self.b.kit, "optin.expected.json"), {"all_slots_crc": 3735928559, "smem_optin_max_bytes": bad})
            self.b.receipts()
            self.verdict("FAIL", "P3", "staged smem_optin_max_bytes")
        self.fresh()
        S.write_atomic(os.path.join(self.b.kit, "optin.expected.json"), {"all_slots_crc": 3735928559, "smem_optin_max_bytes": 65536})
        self.b.receipts()
        self.verdict("PASS", "P3")
        S.write_atomic(os.path.join(self.b.kit, "optin.expected.json"), {"all_slots_crc": 3735928559, "smem_optin_max_bytes": 60000})
        self.b.receipts()
        self.verdict("FAIL", "P3", "opt-in smem_bytes 65536")   # may only tighten

    def test_p4_zero_variants_and_null_required_fields_false_pass(self):
        for pr, b in (("FIX-WD-5", 64), ("TNF-MART-5", 100)):
            self.b.put("P4", pr + ".json", dict(self.b.inv(pr, b), variants_ok=0, input_sha256=None, physics="", fp_profile=None))
        self.b.receipts()
        s = self.verdict("FAIL", "P4", "variants_ok 0 != batch 64")
        for want in ("TNF-MART-5: variants_ok 0 != batch 100", "input_sha256 None", "physics ''", "fp_profile None"):
            self.assertIn(want, json.dumps(s))
        for k, v, want in (("variants_ok", True, "variants_ok True"), ("variants_ok", 64.0, "variants_ok 64.0"),
                           ("variants_ok", 63, "variants_ok 63"), ("input_sha256", {"bathy": "cd" * 32}, "input_sha256"),
                           ("input_sha256", "CD" * 32, "input_sha256"), ("input_sha256", "cd" * 31, "input_sha256"),
                           ("physics", "   ", "physics"), ("fp_profile", 1, "fp_profile")):
            self.fresh()
            self.b.put("P4", "FIX-WD-5.json", dict(self.b.inv("FIX-WD-5", 64), **{k: v}))
            self.b.receipts()
            self.verdict("FAIL", "P4", want)

    def _coastal(self, text):
        os.remove(self.b.p("P4", "FIX-WD-5.json"))
        os.remove(self.b.p("P4", "TNF-MART-5.json"))
        self.b.cmds("P4", [("coastal", 0)])
        self.b.text("P4", "coastal.json", text)

    def test_p4_corrupt_coastal_json_scores_fail_not_incomplete(self):
        # probe: coastal.json with duplicate key + NaN + "pass": false
        self._coastal('{"pass": true, "pass": false, "x": NaN}\n')
        self.b.receipts()
        self.verdict("FAIL", "P4", "coastal fallback failed / corrupt")
        for t in ('{"pass": false, "complete": true}\n', '{"complete": true}\n', '{"pass": 1}\n', '[true]\n', '{"pass": true, "x": 1e309}\n'):
            self.fresh()
            self._coastal(t)
            self.b.receipts()
            self.verdict("FAIL", "P4", "coastal fallback failed / corrupt")
        self.fresh()
        self._coastal('{"pass": true, "complete": true, "profiles": {}}\n')
        self.b.receipts()
        self.verdict("INCOMPLETE", "P4", "coastal synthetic fallback")


class TestR1ReceiptOk(Base):
    """--resume gate: cp2_score.py receipt-ok (strict, schema/stage/commit/manifest/measured_arch/done + scores PASS)."""

    def ok(self, stage, commit=COMMIT, arch=ARCH):
        return S.receipt_ok(stage, self.b.out, commit, arch, self.b.m, self.b.msha)[0]

    def test_resume_receipt_ok_rejects_corrupt_and_sm61_receipts(self):
        self.b.receipts()
        for st in S.STAGES:
            self.assertTrue(self.ok(st), st)
        good = {st: open(self.b.receipt_path(st)).read() for st in S.STAGES}

        def put(st, text):
            with open(self.b.receipt_path(st), "w") as f:
                f.write(text)
        put("P3", good["P3"].replace('"status": "done"', '"status": "error", "status": "done"', 1))   # duplicate key
        put("P4", good["P4"].replace('"measured_arch": "sm_120"', '"measured_arch": "sm_61"', 1))   # other card
        put("P5", good["P5"].replace('"wall_s": 30.0', '"wall_s": NaN', 1))                      # NaN
        for st in ("P3", "P4", "P5"):
            self.assertNotEqual(open(self.b.receipt_path(st)).read(), good[st], st)
            self.assertFalse(self.ok(st), st)
        self.assertTrue(self.ok("P2"))
        self.assertFalse(self.ok("P2", arch="sm_61"))
        self.assertFalse(self.ok("P2", commit=OTHER))
        # schema / stage swapped, status blocked, a done receipt that scores FAIL or INCOMPLETE
        put("P2", good["P2"].replace('"schema": "swg-cp2-receipt/1"', '"schema": "swg-cp2-receipt/0"', 1))
        self.assertFalse(self.ok("P2"))
        put("P2", good["P1"])
        self.assertFalse(self.ok("P2"))
        put("P2", good["P2"])
        self.b.edit_receipt("P1", lambda r: r["results"]["haringvliet01"].__setitem__("identical", 10))
        self.assertFalse(self.ok("P1"))
        os.remove(os.path.join(self.b.kit, "optin.expected.json"))
        S.build_receipt("P3", self.b.out, COMMIT, ARCH, self.b.kit, self.b.m, self.b.msha)
        self.assertEqual(S.load_strict(self.b.receipt_path("P3"))["status"], "done")
        self.assertFalse(self.ok("P3"))                                                         # INCOMPLETE is re-run
        self.b.text("P5", "BLOCKED", "x\n")
        S.build_receipt("P5", self.b.out, COMMIT, ARCH, self.b.kit, self.b.m, self.b.msha)
        self.assertFalse(self.ok("P5"))
        self.assertTrue(self.ok("P2"))

    def test_receipt_ok_cli(self):
        self.b.receipts()
        run = lambda *a: subprocess.run([sys.executable, "-I", SCORER, "receipt-ok"] + list(a), capture_output=True, text=True)
        self.assertEqual(run("P2", self.b.out, "--commit", COMMIT, "--arch", ARCH).returncode, 0)
        self.assertEqual(run("P2", self.b.out, "--commit", COMMIT, "--arch", "sm_61").returncode, 1)
        self.assertEqual(run("P2", self.b.out, "--commit", OTHER, "--arch", ARCH).returncode, 1)
        self.assertNotEqual(run("P2", self.b.out, "--commit", "HEAD", "--arch", ARCH).returncode, 0)
        os.remove(self.b.receipt_path("P4"))
        self.assertEqual(run("P4", self.b.out, "--commit", COMMIT, "--arch", ARCH).returncode, 1)


class TestR1StrictRunnerJson(unittest.TestCase):
    def test_runner_never_parses_or_emits_json_itself(self):
        txt = open(RUNNER).read()
        code = "\n".join(ln for ln in txt.splitlines() if not ln.lstrip().startswith("#"))
        for bad in ("json.load", "json.dump", "import json", "<<'EOF'", "<<EOF", "-c 'import", "printf '{", 'printf "{',
                    "|| true\n    timeout", "-lptx \"$BIN/$a\" > \"$f.lptx\" 2>&1 || true"):
            self.assertNotIn(bad, code, bad)
        self.assertNotRegex(code, r"\"\$cuobj\"[^\n]*\|\| true")                      # no swallowed cuobjdump exit code
        self.assertIn("sc receipt-ok", code)
        self.assertIn("sc preflight", code)

    def test_json_write_and_get_cli(self):
        tmp = tempfile.mkdtemp(prefix="swg_cp2_jw_")
        try:
            p = os.path.join(tmp, "x.json")
            run = lambda *a: subprocess.run([sys.executable, "-I", SCORER] + list(a), capture_output=True, text=True)
            r = run("json-write", p, "rc=int:0", "arch=str:120", "reused=bool:false", "wall_s=float:1.250", "h=hex64opt:", "g=hex64:" + "a" * 64)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertEqual(S.load_strict(p), {"rc": 0, "arch": "120", "reused": False, "wall_s": 1.25, "h": None, "g": "a" * 64})
            for bad in (["wall_s=float:nan"], ["wall_s=float:inf"], ["rc=int:1.5"], ["rc=int:"], ["b=bool:yes"], ["g=hex64:xyz"],
                        ["a=int:1", "a=int:2"], ["noeq"], ["k=weird:1"]):
                q = os.path.join(tmp, "bad.json")
                r = run("json-write", q, *bad)
                self.assertNotEqual(r.returncode, 0, bad)
                self.assertFalse(os.path.exists(q), bad)
            self.assertEqual(run("json-get", p, "arch").stdout.strip(), "120")
            with open(p, "w") as f:
                f.write('{"arch": "sm_120", "arch": "sm_61"}')
            self.assertNotEqual(run("json-get", p, "arch").returncode, 0)
            with open(p, "w") as f:
                f.write('{"verdict": "PASS", "x": NaN}')
            self.assertNotEqual(run("json-get", p, "verdict").returncode, 0)
        finally:
            shutil.rmtree(tmp)


class TestR1RunnerEndToEnd(TestRunnerEndToEndFakeTools):
    """All six stages through the real runner with fake tools: P0 blocked (no cuobjdump), P1 blocked (no build) ->
    INCOMPLETE -> NOT sealed (writable, no tar.gz), and --resume refuses tampered receipts."""

    def run_all(self, *extra):
        env = dict(self.env, CP2_CUOBJDUMP="/nonexistent/cuobjdump")
        return subprocess.run(["bash", RUNNER, "--kit", self.kit, "--out", self.out] + list(extra),
                              env=env, capture_output=True, text=True, timeout=300)

    def test_p2_to_p5_resume_and_blocked(self):
        pass   # covered by the parent class

    def test_busy_or_wrong_card_refused(self):
        pass   # covered by the parent class

    def test_incomplete_full_run_stays_writable_and_resumable(self):
        if os.path.exists(os.path.join(ROOT, "build", "cuda", "val", "host", "swangpu")):
            self.skipTest("a local build/cuda exists: P1 would run swangpu")
        r = self.run_all()
        self.assertEqual(r.returncode, 3, r.stdout + r.stderr)
        summ = S.load_strict(os.path.join(self.out, "summary.json"))
        self.assertEqual(summ["verdict"], "INCOMPLETE")
        self.assertIn("cuobjdump not on PATH", json.dumps(summ["stages"]["P0"]))
        self.assertFalse(os.path.exists(self.out + ".tar.gz"), "INCOMPLETE bundle must not be packed")
        for dp, dn, fn in os.walk(self.out):
            self.assertTrue(os.access(dp, os.W_OK), dp)
            for f in fn:
                self.assertTrue(os.access(os.path.join(dp, f), os.W_OK), f)
        self.assertIn("not sealed, stays writable", r.stdout)
        r2 = self.run_all("--resume")                                  # same --out: works
        self.assertEqual(r2.returncode, 3, r2.stdout + r2.stderr)
        self.assertEqual(r2.stdout.count("kept (--resume)"), 4, r2.stdout)
        self.assertIn("P0: start", r2.stdout)                         # blocked stages are re-run
        self.assertIn("P1: start", r2.stdout)

    def test_resume_refuses_dupkey_sm61_nan_receipts(self):
        r = self.run_runner()
        self.assertEqual(r.returncode, 3, r.stdout + r.stderr)
        rd = os.path.join(self.out, "receipts")

        def sub(st, a, b):
            p = os.path.join(rd, st + ".json")
            t = open(p).read()
            self.assertIn(a, t)
            with open(p, "w") as f:
                f.write(t.replace(a, b, 1))
        sub("P3", '"status": "done"', '"status": "error", "status": "done"')
        sub("P4", '"measured_arch": "sm_120"', '"measured_arch": "sm_61"')
        sub("P5", '"wall_s": ', '"wall_s": NaN, "x": ')
        r2 = self.run_runner("--resume")
        self.assertEqual(r2.returncode, 3, r2.stdout + r2.stderr)
        self.assertIn("P2: receipt for", r2.stdout)
        self.assertEqual(r2.stdout.count("kept (--resume)"), 1, r2.stdout)
        for st in ("P3", "P4", "P5"):
            self.assertIn("%s: start" % st, r2.stdout)
        summ = S.load_strict(os.path.join(self.out, "summary.json"))
        for st in ("P2", "P3", "P4", "P5"):
            self.assertEqual(summ["stages"][st]["verdict"], "PASS", st)
            self.assertEqual(S.load_strict(os.path.join(rd, st + ".json"))["measured_arch"], "sm_120")



# ================================================================================================ lane m2-cp2-hooks
STAGER = os.path.join(ROOT, "scripts", "cp2_stage_kit.sh")
GATE_EXE = "/tmp/swg_cp2_gate_fixture/build/cuda/val_prod/host/swangpu"
MACH = ("g0_gpu_receipts", "g1_cpu_chain_pass", "g2_attestation", "g3_every_gpu_run_attested", "g4_evidence_complete", "g5_hygiene")
CPUC = ("c0_receipts", "c1_cache", "c2_layer1_controls", "c3_layer2_controls", "c4_layer3_control", "c5_mutants", "c6_judge_selftest",
        "c7_hygiene")


def scorer(*a, env=None):
    return subprocess.run([sys.executable, "-I", SCORER] + list(a), capture_output=True, text=True, env=env)


def gate_gpu_doc(verdict="INCOMPLETE", g6=True, commit=COMMIT):
    """scripts/gate_v4_prod.sh --mode gpu W/gpu/gate.json (v4_gpu.py score) with every machinery criterion true."""
    crit = {k: True for k in MACH}
    crit["g6_physics_all_layers"] = g6
    lay = "PASS" if g6 else "FAIL"
    return {"gate": "v4-prod-gpu", "mode": "gpu", "commit": commit, "dirty": False, "verdict": verdict, "evidence_verdict": "COMPLETE",
            "host_attestation": "exact_elf_pin",
            "criteria": crit, "json_errors": {}, "receipts_invalid": {}, "incomplete": ["[U] shoal02: refused by the GPU feature gate"],
            "gpu_commands": 20, "gpu_commands_detail": [{"label": "run:haringvliet01-gpu", "t0": 1.0, "t1": 3.6, "rc": 0}],
            "gpu_commands_unexpected_rc": [], "gpu_exec_wall_s": 191.2, "budget_s_sm61": 850, "within_budget": True, "gate_wall_s": 426,
            "exe": GATE_EXE, "exe_sha256": "11" * 32, "strict_exe": GATE_EXE.replace("val_prod", "val"),
            "attestation_binding": {"prod": True, "strict_static": True, "strict_live": True},
            "run_attestation": {"haringvliet01-gpu": True, "canairy_parent-gpu": True, "shoal02-gpu": True},
            "not_admitted_runs_verified": ["shoal02-gpu"], "layer_docs_invalid": {},
            "layers": {"layer1_literal_ref64_band": {"A1_long_fetch_wind": lay, "A4_spherical_nest": lay},
                       "layer1_nest_chain_from_gpu_parent": lay, "layer2_vs_serial32": {"haringvliet01": lay, "shoal02": "NOT-ADMITTED"},
                       "layer2_forced18": "PASS", "layer3_surrogate": "PASS", "layer4": "PASS", "layer4_rows": {"stress": "PASS", "batch": "PASS"}},
            "acceptance": {"layer2": g6}, "deferred_U": [] if verdict == "PASS" else ["URSELL / PTRIAD output capture", "BIPHAS"]}


def _pin():
    return S.load_strict(MANIFEST)["host"]["serial_pin_exe_sha256"]


def host_detail(mode="exact_elf_pin", **kw):
    """tests/v4_prod/v4_receipt.host_attestation document as v4_score.py records it in gate.json (lane m2-cp2-v4-xhost)."""
    pin = _pin()
    d = {"host_attestation": mode, "mode_by_fingerprints": mode, "pinned_serial_exe_sha256": pin,
         "serial_exe_sha256": pin if mode == "exact_elf_pin" else "013bcd2f" + "a" * 56, "ref64_exe_sha256": "91" * 32,
         "fma_exe_sha256": "f0" * 32, "fingerprints_ok": True, "bands_content_identical": True, "reference_outputs_ok": True,
         "reference_outputs_checked": 15, "reference_cases": ["canairy_nest", "canairy_parent", "haringvliet01", "m1b_roi_surfspot_a",
                                                              "m1b_wind_cap"], "errors": [],
         # E40c (lane m2-cp2-sm120-fixes): band float-difference statistics (exact pin: all zero)
         "band_float_diffs": 0, "max_band_abs_diff": 0.0, "max_band_rel_diff": 0.0, "max_band_tol_ratio": 0.0}
    d.update(kw)
    return d


def gate_cpu_doc(commit=COMMIT, mode="exact_elf_pin", **kw):
    return {"gate": "v4-prod", "mode": "cpu-selfcheck", "commit": commit, "dirty": False, "gpu_commands": 0, "verdict": "PASS",
            "criteria": {k: True for k in CPUC}, "host_attestation": mode, "host_attestation_detail": host_detail(mode, **kw),
            "mutants": {"families_killed": {"stale_history": True, "wrong_qb_branch": True, "phase_bin_swap": True, "gradient_sign_flip": True}}}


class Hooks(Base):
    def gate_p5(self, gpu=None, cpu=None, gate_rc=1, raw_gpu=None, cli=False, exe=GATE_EXE):
        """P5 evidence exactly as stage_P5 (built-in gate path) leaves it: gate docs copied, adapter run, cmds.tsv."""
        os.remove(self.b.p("P5", "v4.json"))
        if raw_gpu is not None:
            self.b.text("P5", "gate_gpu.json", raw_gpu)
        else:
            self.b.put("P5", "gate_gpu.json", gate_gpu_doc() if gpu is None else gpu)
        self.b.put("P5", "gate_cpu_chain.json", gate_cpu_doc() if cpu is None else cpu)
        args = ["v4-gate", self.b.p("P5", "gate_gpu.json"), self.b.p("P5", "gate_cpu_chain.json"), "--commit", COMMIT, "--exe", exe,
                "--json", self.b.p("P5", "v4.json")]
        r = scorer(*args)
        self.b.cmds("P5", [("v4_gate", gate_rc), ("v4_adapt", r.returncode)])
        self.b.receipts()
        return r


class TestHooksP2Driver(Hooks):
    def test_p2_range_must_bracket_steady_iteration_2_of_3(self):
        for kw in ({"profile_iter": 0}, {"profile_iter": 1}, {"profile_iter": 3}, {"iters": 6}, {"profile_iter": None}):
            self.fresh()
            r = self.b.m["stages"][2]["rows"][0]
            self.b.p2row(r, r["q_arch_bytes"])
            log = self.b.p("P2", r["tag"] + ".log")
            d = S.loads_strict([ln for ln in open(log) if ln.startswith("{")][0])
            for k, v in kw.items():
                if v is None:
                    d.pop(k)
                else:
                    d[k] = v
            self.b.text("P2", r["tag"] + ".log", json.dumps(d) + "\n")
            self.b.receipts()
            self.verdict("FAIL", "P2", "profile_iter")

    def test_p2_driver_binary_record_required(self):
        r = self.b.m["stages"][2]["rows"][2]
        for rec in (None, {"name": "bench_speed", "source": "elsewhere", "sha256": "5e" * 32},
                    {"name": "bench_speed_range_strict", "source": "kit", "sha256": "5e" * 32},
                    {"name": "bench_speed", "source": "build", "sha256": "xyz"}):
            self.fresh()
            if rec is None:
                os.remove(self.b.p("P2", r["tag"] + ".driver.json"))
            else:
                self.b.put("P2", r["tag"] + ".driver.json", rec)
            self.b.receipts()
            self.verdict("FAIL", "P2", "driver binary record")

    def test_p2_kit_fallback_driver_passes_and_is_recorded(self):
        for r in self.b.m["stages"][2]["rows"]:
            self.b.driver_rec("P2", r["tag"] + ".driver.json", source="kit")
        self.b.receipts()
        self.verdict("PASS")
        rc = S.load_strict(self.b.receipt_path("P2"))
        self.assertEqual({x["driver_bin"]["source"] for x in rc["results"]["rows"]}, {"kit"})

    def test_manifest_p2_rows_use_built_in_driver_and_steady_range(self):
        m = S.load_strict(MANIFEST)
        p2 = m["stages"][2]
        self.assertEqual({r["driver"] for r in p2["rows"]}, {"bench_speed"})
        self.assertEqual((p2["iters"], p2["profile_iter"]), (3, 2))
        self.assertIn("--profile-iter 2", p2["commands"][0]["cmd"])
        bad = S.loads_strict(json.dumps(m))
        bad["stages"][2]["profile_iter"] = 1                      # the predictor iteration is not steady
        tmp = tempfile.mkdtemp(prefix="swg_cp2_man_")
        try:
            pth = os.path.join(tmp, "m.json")
            S.write_atomic(pth, bad)
            with self.assertRaises(S.StrictJSONError):
                S.load_manifest(pth)
        finally:
            shutil.rmtree(tmp)


class TestHooksP3SmemCap(Hooks):
    def test_p3_cap_run_must_echo_the_cap(self):
        self.b.p3run("cap48.json", 0, 4, 0)                       # the 48 KiB control run was not capped
        self.b.receipts()
        self.verdict("FAIL", "P3", "smem_cap echo")
        self.fresh()
        self.b.p3run("optin.json", 65536, 0, 49152)               # the opt-in run was capped
        self.b.receipts()
        self.verdict("FAIL", "P3", "smem_cap echo")

    def test_p3_global_slots_contract(self):
        for name, args, kw in (("cap48.json", (0, 0, 49152), {}),                      # neither resident nor a workspace
                               ("cap48.json", (0, 4, 49152), {"global_slots": 3}),     # != slots
                               ("optin.json", (65536, 0, 0), {"global_slots": None}),  # missing
                               ("optin.json", (65536, 0, 0), {"global_slots": -1})):
            self.fresh()
            self.b.p3run(name, *args, **kw)
            if kw.get("global_slots", 0) is None:
                d = S.loads_strict(open(self.b.p("P3", name)).read())
                d.pop("global_slots")
                self.b.text("P3", name, json.dumps(d) + "\n")
            self.b.receipts()
            self.verdict("FAIL", "P3", "global_slots")

    def test_p3_profile_iters_and_driver(self):
        self.b.p3run("optin.json", 65536, 0, 0, profile="prod")
        self.b.receipts()
        self.verdict("FAIL", "P3", "driver profile/iters")
        self.fresh()
        self.b.p3run("cap48.json", 0, 4, 49152, iters=6)
        self.b.receipts()
        self.verdict("FAIL", "P3", "driver profile/iters")
        self.fresh()
        os.remove(self.b.p("P3", "driver.json"))
        self.b.receipts()
        self.verdict("FAIL", "P3", "P3 driver binary record")


class TestHooksP5Gate(Hooks):
    def test_gate_incomplete_with_machinery_complete_is_incomplete(self):
        r = self.gate_p5()
        self.assertEqual(r.returncode, 0, r.stderr)
        s = self.verdict("INCOMPLETE", "P5", "deferred [U] rows")
        self.assertEqual(s["stages"]["P5"]["status"], "done")
        v = S.load_strict(self.b.p("P5", "v4.json"))
        self.assertEqual((v["cp2_verdict"], v["layers_complete"], v["mutants_killed"], v["pass"]), ("INCOMPLETE", 4, 4, False))

    def test_gate_pass_passes_whole_bundle(self):
        self.gate_p5(gpu=gate_gpu_doc("PASS"), gate_rc=0)
        self.verdict("PASS")

    def test_gate_physics_g6_false_is_fail_never_softened(self):
        self.gate_p5(gpu=gate_gpu_doc("FAIL", g6=False))
        s = self.verdict("FAIL", "P5", "g6_physics_all_layers false")
        self.assertNotIn("INCOMPLETE", [s["stages"]["P5"]["verdict"]])

    def test_gate_rc_tolerance_is_exactly_exit_1_with_a_non_pass_gate_verdict(self):
        self.gate_p5(gpu=gate_gpu_doc("PASS"), gate_rc=1)          # PASS document but the gate exited 1
        self.verdict("FAIL", "P5", "stage status")
        self.fresh()
        self.gate_p5(gate_rc=124)                                  # gate killed by its timeout
        self.verdict("FAIL", "P5", "stage status")
        self.fresh()
        self.gate_p5(gate_rc=2)
        self.verdict("FAIL", "P5", "stage status")

    def test_adapter_refuses_dupkey_nan_overflow_and_writes_nothing(self):
        good = json.dumps(gate_gpu_doc())
        for raw in (good.replace('"dirty": false', '"dirty": true, "dirty": false'), good.replace('"gpu_exec_wall_s": 191.2', '"gpu_exec_wall_s": NaN'),
                    good.replace('"gpu_exec_wall_s": 191.2', '"gpu_exec_wall_s": 1e309'), "{\"gate\": \"v4-prod-gpu\"", ""):
            self.fresh()
            r = self.gate_p5(raw_gpu=raw)
            self.assertNotEqual(r.returncode, 0, raw[:60])
            self.assertFalse(os.path.exists(self.b.p("P5", "v4.json")), raw[:60])
            self.verdict("FAIL", "P5", "stage status")

    def test_gate_probes_each_fail(self):
        def g(**kw):
            d = gate_gpu_doc()
            d.update(kw)
            return d

        def crit(k, v):
            d = gate_gpu_doc()
            d["criteria"][k] = v
            return d

        def ccrit(k, v):
            d = gate_cpu_doc()
            d["criteria"][k] = v
            return d
        probes = [
            ("dirty", dict(gpu=g(dirty=True))), ("dirty", dict(gpu=g(dirty=None))), ("dirty", dict(gpu=g(dirty=0))),
            ("g3_every_gpu_run_attested", dict(gpu=crit("g3_every_gpu_run_attested", False))),
            ("g0_gpu_receipts", dict(gpu=crit("g0_gpu_receipts", "true"))),
            ("criteria", dict(gpu=g(criteria={k: True for k in MACH}))),                       # g6 missing
            ("gpu_commands", dict(gpu=g(gpu_commands=0))), ("gpu_commands", dict(gpu=g(gpu_commands=True))),
            ("gpu_exec_wall_s", dict(gpu=g(gpu_exec_wall_s=0))), ("within_budget", dict(gpu=g(within_budget=False))),
            ("evidence_verdict", dict(gpu=g(evidence_verdict="NOT-COMPLETE"))),
            ("stale or foreign", dict(gpu=g(commit=OTHER))), ("stale or foreign", dict(gpu=g(commit=COMMIT[:12]))),
            ("json_errors", dict(gpu=g(json_errors={"gpu_log": "malformed"}))),
            ("receipts_invalid", dict(gpu=g(receipts_invalid={"gpu_runs": ["no receipt"]}))),
            ("gpu_commands_unexpected_rc", dict(gpu=g(gpu_commands_unexpected_rc=["run:x"]))),
            ("run_attestation", dict(gpu=g(run_attestation={"haringvliet01-gpu": True, "canairy_parent-gpu": False}))),
            ("run_attestation", dict(gpu=g(run_attestation={}))),
            ("layers_complete", dict(gpu=g(layer_docs_invalid={"l2/haringvliet01": "MISSING"}))),
            ("gate exe", dict(gpu=g(exe="/elsewhere/swangpu"))), ("gate exe", dict(gpu=g(exe_sha256=None))),
            ("gate/mode", dict(gpu=g(mode="cpu-selfcheck"))), ("gate verdict", dict(gpu=g(verdict="MAYBE"), gate_rc=0)), ("stage status", dict(gpu=g(verdict="MAYBE"))),
            ("CPU chain", dict(cpu=dict(gate_cpu_doc(), gpu_commands=1))), ("CPU chain", dict(cpu=dict(gate_cpu_doc(), verdict="FAIL"))),
            ("CPU chain", dict(cpu=dict(gate_cpu_doc(), commit=OTHER))), ("CPU chain", dict(cpu=ccrit("c5_mutants", False))),
            ("mutants_killed", dict(cpu=dict(gate_cpu_doc(), mutants={"families_killed": {"stale_history": True, "wrong_qb_branch": True,
                                                                                          "phase_bin_swap": True}}))),
            ("mutants_killed", dict(cpu=dict(gate_cpu_doc(), mutants={}))),
            ("deferred [U] rows", dict(gpu=g(verdict="PASS"), gate_rc=0)),                   # PASS with deferred rows: inconsistent
        ]
        for want, kw in probes:
            self.fresh()
            self.gate_p5(**kw)
            self.verdict("FAIL", "P5", want)

    def test_edited_adapter_output_fails(self):
        self.gate_p5()
        p = self.b.p("P5", "v4.json")
        v = S.load_strict(p)
        v["cp2_verdict"], v["pass"] = "PASS", True
        S.write_atomic(p, v)
        self.b.receipts()
        self.verdict("FAIL", "P5", "edited adapter output")
        self.fresh()
        self.gate_p5()
        v = S.load_strict(self.b.p("P5", "v4.json"))
        v["criteria"]["g3_every_gpu_run_attested"] = False            # re-derived, never trusted
        S.write_atomic(self.b.p("P5", "v4.json"), v)
        self.b.receipts()
        self.verdict("FAIL", "P5", "g3_every_gpu_run_attested")

    def test_legacy_kit_runner_contract_unchanged(self):
        self.b.receipts()                                              # genuine bundle carries the legacy v4.json
        self.verdict("PASS")
        self.assertNotIn("source", S.load_strict(self.b.receipt_path("P5"))["results"]["v4"])

    def test_real_sm61_gate_gpu_json_scores_fail_on_physics_only(self):
        data = os.environ.get("SWG_DATA", os.path.expanduser("~/src/swan_gpu_data"))
        # lane m2-cp2-v4-xhost evidence (with host_attestation) first; the pre-xhost m1b-v4-prod-gpu documents carry no host
        # attestation and must now FAIL on exactly that machinery reason
        cand = [(os.path.join(data, "m2-cp2-v4-xhost", "gate_v4"), True), (os.path.join(data, "m1b-v4-prod-gpu"), False)]
        found = [(d, x) for d, x in cand if os.path.isfile(os.path.join(d, "gate_gpu.json")) and os.path.isfile(os.path.join(d, "gate_cpu_chain.json"))]
        if not found:
            self.skipTest("no V4-PROD --mode gpu gate evidence on this host")
        d, xhost = found[0]
        gp, cp = os.path.join(d, "gate_gpu.json"), os.path.join(d, "gate_cpu_chain.json")
        g = S.load_strict(gp)
        if not xhost:
            out = os.path.join(self.tmp, "v4.json")
            self.assertEqual(scorer("v4-gate", gp, cp, "--commit", g["commit"], "--exe", g["exe"], "--json", out).returncode, 0)
            v = S.load_strict(out)
            self.assertEqual(v["cp2_verdict"], "FAIL")
            self.assertIn("CPU chain host attestation", json.dumps(v["cp2_reasons"]))
            return
        out = os.path.join(self.tmp, "v4.json")
        r = scorer("v4-gate", gp, cp, "--commit", g["commit"], "--exe", g["exe"], "--json", out)
        self.assertEqual(r.returncode, 0, r.stderr)
        v = S.load_strict(out)
        m, _ = S.load_manifest(MANIFEST)
        verdict, why = S.v4_gate_verdict(v, g["commit"], m["stages"][5]["predicates"])
        self.assertEqual(v["cp2_verdict"], verdict)
        if g["criteria"].get("g6_physics_all_layers") is False:
            self.assertEqual(verdict, "FAIL")
            self.assertEqual(len(why), 1, why)                         # machinery + binding all true: only physics fails
            self.assertIn("g6_physics_all_layers false", why[0])
        self.assertEqual((v["layers_complete"], v["mutants_killed"]), (4, 4))
        r2 = scorer("v4-gate", gp, cp, "--commit", OTHER, "--exe", g["exe"], "--json", out)     # stale commit -> machinery FAIL
        self.assertEqual(r2.returncode, 0)
        self.assertIn("stale or foreign", json.dumps(S.load_strict(out)["cp2_reasons"]))


class TestHooksV4Prewarm(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="swg_cp2_pw_")
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.w = os.path.join(self.tmp, COMMIT[:12])
        os.makedirs(os.path.join(self.w, "runs"))

    def ok(self):
        return scorer("v4-prewarm-ok", self.w, "--commit", COMMIT).returncode == 0

    def test_prewarm_probes(self):
        g = os.path.join(self.w, "gate.json")
        self.assertFalse(self.ok())                                    # no gate.json
        S.write_atomic(g, gate_cpu_doc())
        self.assertTrue(self.ok())
        for k, v in (("dirty", True), ("dirty", 0), ("verdict", "FAIL"), ("commit", OTHER), ("mode", "gpu"), ("gpu_commands", 1),
                     ("gpu_commands", False)):
            S.write_atomic(g, dict(gate_cpu_doc(), **{k: v}))
            self.assertFalse(self.ok(), (k, v))
        with open(g, "w") as f:
            f.write(json.dumps(gate_cpu_doc()).replace('"verdict": "PASS"', '"verdict": "FAIL", "verdict": "PASS"'))
        self.assertFalse(self.ok())
        S.write_atomic(g, gate_cpu_doc())
        os.rmdir(os.path.join(self.w, "runs"))
        self.assertFalse(self.ok())                                    # runs not kept (SWG_V4_KEEP_RUNS=1 missing)


class TestXhostV4(Hooks):
    """lane m2-cp2-v4-xhost: P5 accepts the V4-PROD CPU chain of another host (cross_host_bitexact_hotfiles: same tarball,
    patches, flags, compile lines; bands bit-exact except host ELF hashes; every case.json reference output reproduced) exactly
    like the dev-host exact_elf_pin chain, and rejects every inconsistent / tampered host attestation (prewarm AND adapter)."""
    TAMPER = (("mode unknown", dict(mode="relaxed"), None), ("mode null", dict(mode=None), None),
              ("exact_elf_pin with a non-pinned serial ELF", dict(mode="exact_elf_pin"), dict(serial_exe_sha256="013bcd2f" + "a" * 56)),
              ("cross host with the pinned serial ELF", dict(mode="cross_host_bitexact_hotfiles"), dict(serial_exe_sha256="PIN")),
              ("detail mode differs", dict(mode="cross_host_bitexact_hotfiles"), dict(host_attestation="exact_elf_pin")),
              ("mode_by_fingerprints differs", dict(mode="cross_host_bitexact_hotfiles"), dict(mode_by_fingerprints="exact_elf_pin")),
              ("pinned ELF not the manifest pin", dict(mode="cross_host_bitexact_hotfiles"), dict(pinned_serial_exe_sha256="1" * 64)),
              ("ref64 ELF not 64-hex", dict(mode="cross_host_bitexact_hotfiles"), dict(ref64_exe_sha256="XYZ")),
              ("fma ELF missing", dict(mode="cross_host_bitexact_hotfiles"), dict(fma_exe_sha256=None)),
              ("fingerprints_ok false (tarball / patches / flags)", dict(mode="cross_host_bitexact_hotfiles"), dict(fingerprints_ok=False)),
              ("bands_content_identical false (1-byte hot_sha256)", dict(mode="cross_host_bitexact_hotfiles"), dict(bands_content_identical=False)),
              ("reference_outputs_ok false (case.json hash)", dict(mode="cross_host_bitexact_hotfiles"), dict(reference_outputs_ok=False)),
              ("reference_outputs_ok 1 (not exactly true)", dict(mode="cross_host_bitexact_hotfiles"), dict(reference_outputs_ok=1)),
              ("errors non-empty", dict(mode="cross_host_bitexact_hotfiles"), dict(errors=["haringvliet01/f31har01.tab differs"])),
              ("errors missing", dict(mode="cross_host_bitexact_hotfiles"), dict(errors=None)),
              ("canairy_nest reference case not checked", dict(mode="cross_host_bitexact_hotfiles"),
               dict(reference_cases=["canairy_parent", "haringvliet01"])),
              ("reference_outputs_checked 0", dict(mode="cross_host_bitexact_hotfiles"), dict(reference_outputs_checked=0)),
              ("reference_outputs_checked bool", dict(mode="cross_host_bitexact_hotfiles"), dict(reference_outputs_checked=True)),
              # r1 (Neon Pass-1 A1 / minor #2): the ONE shared strict validator (tests/v4_prod/v4_receipt.host_attestation_detail_ok)
              ("reference_cases with an int", dict(mode="cross_host_bitexact_hotfiles"),
               dict(reference_cases=["canairy_nest", "canairy_parent", "haringvliet01", 123])),
              ("reference_cases with a bool", dict(mode="cross_host_bitexact_hotfiles"),
               dict(reference_cases=["canairy_nest", "canairy_parent", "haringvliet01", True])),
              ("reference_cases with a duplicate", dict(mode="cross_host_bitexact_hotfiles"),
               dict(reference_cases=["canairy_nest", "canairy_parent", "haringvliet01", "haringvliet01"])),
              ("reference_cases with an empty string", dict(mode="cross_host_bitexact_hotfiles"),
               dict(reference_cases=["canairy_nest", "canairy_parent", "haringvliet01", ""])),
              ("reference_cases a string", dict(mode="cross_host_bitexact_hotfiles"), dict(reference_cases="canairy_nest")),
              ("reference_outputs_checked float", dict(mode="cross_host_bitexact_hotfiles"), dict(reference_outputs_checked=15.0)),
              ("fingerprints_ok 1 (not exactly true)", dict(mode="cross_host_bitexact_hotfiles"), dict(fingerprints_ok=1)),
              ("bands_content_identical 1.0", dict(mode="cross_host_bitexact_hotfiles"), dict(bands_content_identical=1.0)),
              ("errors an empty object", dict(mode="cross_host_bitexact_hotfiles"), dict(errors={})),
              ("extra detail key", dict(mode="cross_host_bitexact_hotfiles"), dict(note="relaxed")),
              ("ref64 ELF upper-case hex", dict(mode="cross_host_bitexact_hotfiles"), dict(ref64_exe_sha256="9A" * 32)),
              # E40c: band float-difference statistics through the same shared validator
              ("exact_elf_pin with a tolerated band float", dict(mode="exact_elf_pin"), dict(band_float_diffs=1, max_band_abs_diff=1.1e-16,
                                                                          max_band_rel_diff=1.1e-10, max_band_tol_ratio=0.1)),
              ("cross-host band tol ratio > 1", dict(mode="cross_host_bitexact_hotfiles"),
               dict(band_float_diffs=7, max_band_abs_diff=5.9e-14, max_band_rel_diff=1.7e-9, max_band_tol_ratio=1.01)),
              ("cross-host band_float_diffs bool", dict(mode="cross_host_bitexact_hotfiles"), dict(band_float_diffs=True)),
              ("cross-host forged max_band_rel_diff with no diffs", dict(mode="cross_host_bitexact_hotfiles"), dict(max_band_rel_diff=1e-12)),
              ("band statistics missing", dict(mode="cross_host_bitexact_hotfiles"), dict(band_float_diffs=None)))

    def test_shared_validator_is_v4_receipt_source(self):
        """r1 (Neon Pass-1 A1): cp2_score runs v4_receipt.host_attestation_detail_ok itself (ast-loaded, stdlib only); an
        unloadable source fails closed; the mode / case constants agree."""
        sh = S._v4_shared()
        self.assertEqual(sh["host_attestation_detail_ok"].__code__.co_filename, S.V4_RECEIPT)
        self.assertEqual(tuple(sh["HOST_MODES"]), S.V4_HOST_MODES)
        self.assertEqual(tuple(sh["REQUIRED_REFERENCE_CASES"]), S.V4_REF_CASES)
        saved_path, saved = S.V4_RECEIPT, dict(S._V4_SHARED)
        try:
            S._V4_SHARED.clear()
            S.V4_RECEIPT = os.path.join(self.tmp, "missing_v4_receipt.py")
            ok, why = S.v4_host_attestation_ok("exact_elf_pin", host_detail(), _pin())
            self.assertFalse(ok)
            self.assertIn("unavailable", why)
            S._V4_SHARED.clear()
            p = os.path.join(self.tmp, "v4_receipt.py")
            with open(p, "w") as f:
                f.write("import re\nHOST_DETAIL_SHARED = ('host_attestation_detail_ok',)\n")
            S.V4_RECEIPT = p
            self.assertFalse(S.v4_host_attestation_ok("exact_elf_pin", host_detail(), _pin())[0])   # names missing -> refuse
        finally:
            S.V4_RECEIPT = saved_path
            S._V4_SHARED.clear()
            S._V4_SHARED.update(saved)
        for mode in S.V4_HOST_MODES:
            self.assertEqual(S.v4_host_attestation_ok(mode, host_detail(mode), _pin()), (True, "ok (%s)" % mode))
        r = subprocess.run([sys.executable, "-I", "-c", "import sys; sys.path.insert(0, %r); import cp2_score as S; "
                            "S._v4_shared(); print('numpy' in sys.modules)" % os.path.dirname(S.__file__)],
                           capture_output=True, text=True, timeout=60)
        self.assertEqual((r.returncode, r.stdout.strip()), (0, "False"), r.stderr)          # still standard library only

    def _tampered(self, mode_kw, det_kw):
        c = gate_cpu_doc(**{"mode": mode_kw["mode"] if mode_kw["mode"] in S.V4_HOST_MODES else "cross_host_bitexact_hotfiles"})
        c["host_attestation"] = mode_kw["mode"]
        for k, v in (det_kw or {}).items():
            c["host_attestation_detail"][k] = _pin() if v == "PIN" else v
        return c

    def _prewarm(self, doc):
        w = os.path.join(self.tmp, "pw", COMMIT[:12])
        shutil.rmtree(os.path.join(self.tmp, "pw"), ignore_errors=True)
        os.makedirs(os.path.join(w, "runs"))
        S.write_atomic(os.path.join(w, "gate.json"), doc)
        return scorer("v4-prewarm-ok", w, "--commit", COMMIT)

    def test_prewarm_accepts_both_modes_and_rejects_tampered_attestation(self):
        for mode in S.V4_HOST_MODES:
            r = self._prewarm(gate_cpu_doc(mode=mode))
            self.assertEqual(r.returncode, 0, (mode, r.stdout, r.stderr))
            self.assertIn(mode, r.stdout)
        for name, mk, dk in self.TAMPER:
            r = self._prewarm(self._tampered(mk, dk))
            self.assertNotEqual(r.returncode, 0, name)
        c = gate_cpu_doc(mode="cross_host_bitexact_hotfiles")
        c.pop("host_attestation_detail")
        self.assertNotEqual(self._prewarm(c).returncode, 0)
        c = gate_cpu_doc()
        c.pop("host_attestation")
        self.assertNotEqual(self._prewarm(c).returncode, 0)                # pre-xhost gate.json (no attestation) is refused

    def test_v4_gate_cross_host_scores_like_exact_and_rejects_tampering(self):
        m, _ = S.load_manifest(MANIFEST)
        pred = m["stages"][5]["predicates"]
        for mode in S.V4_HOST_MODES:
            for gv, want in (("INCOMPLETE", "INCOMPLETE"), ("PASS", "PASS")):
                self.fresh()
                g = gate_gpu_doc(verdict=gv)
                g["host_attestation"] = mode
                r = self.gate_p5(gpu=g, cpu=gate_cpu_doc(mode=mode))
                v = S.load_strict(self.b.p("P5", "v4.json"))
                self.assertEqual((r.returncode, v["cp2_verdict"]), (0, want), (mode, gv, v["cp2_reasons"]))
                self.assertEqual(S.v4_gate_verdict(v, COMMIT, pred)[0], want)
                self.assertEqual(v["cpu_chain"]["host_attestation"], mode)
        for name, mk, dk in self.TAMPER:
            self.fresh()
            c = self._tampered(mk, dk)
            g = gate_gpu_doc(verdict="PASS")
            g["host_attestation"] = c["host_attestation"]
            self.gate_p5(gpu=g, cpu=c)
            v = S.load_strict(self.b.p("P5", "v4.json"))
            self.assertEqual(v["cp2_verdict"], "FAIL", name)
            self.assertIn("host attestation", json.dumps(v["cp2_reasons"]), name)
            self.verdict("FAIL", "P5")
        self.fresh()                                                     # GPU gate's copy of the mode differs from the CPU chain
        g = gate_gpu_doc(verdict="PASS")
        g["host_attestation"] = "exact_elf_pin"
        self.gate_p5(gpu=g, cpu=gate_cpu_doc(mode="cross_host_bitexact_hotfiles"))
        v = S.load_strict(self.b.p("P5", "v4.json"))
        self.assertEqual(v["cp2_verdict"], "FAIL")
        self.assertIn("GPU gate host_attestation", json.dumps(v["cp2_reasons"]))
        self.fresh()                                                     # an edited adapter output is re-derived by the scorer
        self.gate_p5(gpu=gate_gpu_doc(verdict="PASS"), cpu=gate_cpu_doc())
        v = S.load_strict(self.b.p("P5", "v4.json"))
        v["cpu_chain"]["host_attestation_detail"]["reference_outputs_ok"] = False
        S.write_atomic(self.b.p("P5", "v4.json"), v)
        self.b.receipts()
        self.verdict("FAIL", "P5")


class TestGateV4CpuSplit(unittest.TestCase):
    """lane m2-cp2-v4-xhost: scripts/gate_v4_prod.sh splits a range-carrying SWG_CPUS into two disjoint worker sets."""
    GATE = os.path.join(ROOT, "scripts", "gate_v4_prod.sh")

    def split(self, lst):
        r = subprocess.run(["bash", self.GATE, "--split-cpus", lst], capture_output=True, text=True, timeout=30,
                           env=dict(os.environ, LC_ALL="C"))
        return r.returncode, r.stdout.split()

    @staticmethod
    def expand(c):
        out = []
        for t in c.split(","):
            a, _, b = t.partition("-")
            out += list(range(int(a), int(b or a) + 1))
        return out

    def test_ranges_split_disjoint_and_complete(self):
        for lst, n in (("4-9,14-19", 12), ("4-19", 16), ("0,1,6,7", 4), ("4,10", 2), ("0-1", 2)):
            rc, parts = self.split(lst)
            self.assertEqual((rc, len(parts)), (0, 2), (lst, parts))
            c0, c1 = (self.expand(x) for x in parts)
            self.assertEqual(sorted(c0 + c1), self.expand(lst), lst)
            self.assertFalse(set(c0) & set(c1), lst)
            self.assertEqual((len(c0), len(c1)), (n // 2, n // 2), lst)
            for x in parts:
                self.assertRegex(x, r"^[0-9]+(,[0-9]+)*$")
        self.assertEqual(self.split("4-9,14-19")[1], ["4,6,8,14,16,18", "5,7,9,15,17,19"])
        self.assertEqual(self.split("0,1,6,7")[1], ["0,6", "1,7"])       # dev-host SMT pairs N/N+6 stay together
        self.assertEqual(self.split("5"), (0, ["5", "5"]))               # one CPU: both queues share it

    def test_malformed_lists_refused(self):
        for lst in ("", "a", "9-4", "4-9,8", "4-9,,14", "4-", "-4", "4 5", "1-99999",
                    "4,5,", ",4", "4,,5", ",4,5", "4-9,14-19,", "4-5-6", ","):      # r1 (Neon minor #1): empty comma segments
            rc, _ = self.split(lst)
            self.assertEqual(rc, 2, lst)


class TestStager(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="swg_cp2_stage_")
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def stage(self, *a, env=None):
        e = dict(os.environ if env is None else env)
        return subprocess.run(["bash", STAGER] + list(a), env=e, capture_output=True, text=True, timeout=120)

    def fake_build(self):
        b = os.path.join(self.tmp, "build")
        mark = os.path.join(self.tmp, "RAN")
        for rel in ("val/host/swangpu", "tests/perf/bench_speed", "host/swangpu", "swg-replay"):
            p = os.path.join(b, rel)
            os.makedirs(os.path.dirname(p), exist_ok=True)
            with open(p, "w") as f:
                f.write("#!/bin/sh\necho \"$0 $*\" >> %s\nexit 99\n" % mark)
            os.chmod(p, 0o755)
        return b, mark

    def test_scripts_syntax_no_json_no_variable_rm_rf(self):
        for sc_ in (STAGER, RUNNER):
            r = subprocess.run(["bash", "-n", sc_], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, (sc_, r.stderr))
            code = "\n".join(ln for ln in open(sc_).read().splitlines() if not ln.lstrip().startswith("#"))
            for bad in ("json.load", "json.dump", "import json", "<<'EOF'", "<<EOF", "-c 'import", "printf '{", 'printf "{', "jq "):
                self.assertNotIn(bad, code, (sc_, bad))
            self.assertNotRegex(code, r"rm\s+-[a-zA-Z]*r[a-zA-Z]*f?\s+(--\s+)?\"?\$", sc_)    # never rm -r(f) of a variable path
            self.assertNotRegex(code, r"rm\s+-[a-zA-Z]*f[a-zA-Z]*r", sc_)
        sk = open(STAGER).read()
        # live-found bug (kit1): a redirect into the kit while `find` lists it made SHA256SUMS list its own temp file
        self.assertNotRegex(sk, r"find[^\n]*\|[^\n]*sha256sum[^\n]*\)\s*>\s*\"\$P/")
        self.assertIn('sha256sum --quiet -c SHA256SUMS', sk)
        for need in ("serial-pin-check", "optin-expected", "kit-manifest", "SHA256SUMS", "swg-replay", "m1a_refrac", "m1a_harin_sordup"):
            self.assertIn(need, sk)

    def test_dry_run_plans_everything_and_creates_nothing(self):
        out = "/tmp/swg_cp2_kit_dry_%d" % os.getpid()
        b, mark = self.fake_build()
        r = self.stage("--out", out, "--build", b, "--coastal", "--dry-run")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertFalse(os.path.exists(out) or os.path.exists(out + ".partial"))
        self.assertFalse(os.path.exists(mark), "dry run executed a build binary")
        lines = r.stdout.splitlines()
        for c in ("haringvliet01", "canairy_parent", "canairy_nest"):
            self.assertTrue(any(ln.startswith("STEP serial scripts/run_case.sh %s serial " % c) for ln in lines), c)
        for tok in ("STEP pin ", "STEP capsule ", "STEP verify ", "STEP expected ", "STEP copy ", "STEP p4 ", "STEP coastal ", "STEP manifest ",
                    "STEP sums "):
            self.assertTrue(any(ln.startswith(tok) for ln in lines), tok)
        p4 = [ln for ln in lines if ln.startswith("STEP p4 ")][0]
        self.assertIn("cp2_p4_runner.py stage", p4)
        self.assertIn("FIX-WD-5, TNF-MART-5", p4)
        r = self.stage("--out", out, "--build", b, "--no-p4", "--dry-run")
        self.assertFalse(any(ln.startswith("STEP p4 ") for ln in r.stdout.splitlines()))
        self.assertIn("p4=0", r.stdout)
        exp = [ln for ln in lines if ln.startswith("STEP expected ")][0]
        self.assertIn("--backend cpu", exp)
        self.assertIn("--executor levels --mapping cta --iters 3", exp)

    def test_refusals(self):
        b, mark = self.fake_build()
        base = "/tmp/swg_cp2_kit_ref_%d" % os.getpid()
        self.addCleanup(lambda: [os.path.isdir(d) and shutil.rmtree(d) for d in (base + "_x", base + "_y.partial")])
        os.makedirs(base + "_x")
        os.makedirs(base + "_y.partial")
        for args, msg in ((["--build", b], "--out <kit_dir> is required"), (["--out", "/home/elsewhere/kit", "--build", b], "must be under"),
                          (["--out", "/tmp/swg_cp2_../etc", "--build", b], "must not contain"),
                          (["--out", base + "_x", "--build", b], "exists"), (["--out", base + "_y", "--build", b], "interrupted staging"),
                          (["--out", base + "_z", "--build", os.path.join(self.tmp, "nobuild")], "missing"), (["--bogus"], "unknown option")):
            r = self.stage(*args)
            self.assertEqual(r.returncode, 2, (args, r.stdout, r.stderr))
            self.assertIn(msg, r.stderr, args)
        # a serial oracle that is not the pinned reference: refused before anything is staged or run
        fp = os.path.join(self.tmp, "serial.fingerprint")
        with open(fp, "w") as f:
            f.write("variant: serial\nexe_sha256: %s\n" % ("af" * 32))
        r = self.stage("--out", base + "_z", "--build", b, env=dict(os.environ, CP2_SERIAL_FINGERPRINT=fp))
        self.assertEqual(r.returncode, 2, r.stdout + r.stderr)
        self.assertIn("not the pinned reference", r.stderr)
        self.assertFalse(os.path.exists(base + "_z") or os.path.exists(base + "_z.partial"))
        self.assertFalse(os.path.exists(mark))

    def test_serial_pin_check(self):
        m, _ = S.load_manifest(MANIFEST)
        fp = os.path.join(self.tmp, "fp")
        for text, ok in (("variant: serial\nexe_sha256: %s\n" % m["host"]["serial_pin_exe_sha256"], True),
                         ("variant: serial\nexe_sha256: %s\n" % ("af" * 32), False),
                         ("variant: ref64\nexe_sha256: %s\n" % m["host"]["serial_pin_exe_sha256"], False),
                         ("exe_sha256: %s\nexe_sha256: %s\n" % ((m["host"]["serial_pin_exe_sha256"],) * 2), False),
                         ("variant serial\n", False), ("", False)):
            with open(fp, "w") as f:
                f.write(text)
            self.assertEqual(S.serial_pin_check(fp, m)[0], ok, text)
            self.assertEqual(scorer("serial-pin-check", fp).returncode, 0 if ok else 1, text)
        self.assertFalse(S.serial_pin_check(os.path.join(self.tmp, "absent"), m)[0])
        real = os.path.join(ROOT, "oracle", "build", "serial.fingerprint")
        if os.path.isfile(real):
            self.assertTrue(S.serial_pin_check(real, m)[0], "this checkout's serial oracle must be the pinned reference")

    def test_optin_expected_legal_deck_window(self):
        m, _ = S.load_manifest(MANIFEST)
        cap = os.path.join(self.tmp, "optin.swgc")
        with open(cap, "wb") as f:
            f.write(b"SWGC")
        bj = os.path.join(self.tmp, "b.json")
        good = {"mode": "transport", "backend": "cpu", "profile": "strict", "batch": 1, "iters": 3, "all_slots_crc": 12345, "crc0": 99,
                "max_sector_dirs": 100, "msc": 41, "mdc": 100, "mcgrd": 2627}
        with open(bj, "w") as f:
            f.write("chatter\n" + json.dumps(good) + "\n")
        e = S.optin_expected(bj, cap, m)
        self.assertEqual(e["all_slots_crc"], 12345)
        self.assertTrue(49152 < e["smem_request_bytes_predicted_cta"] <= 101376, e)
        self.assertEqual(S.predicted_optin_smem_bytes(100, 41), 66096)            # (4*100+3)*41 = 16523 -> 16524 reals * 4 B
        for kw in ({"max_sector_dirs": 10, "msc": 36}, {"max_sector_dirs": 300}, {"profile": "prod"}, {"backend": "cuda"}, {"iters": 6},
                   {"all_slots_crc": -1}, {"all_slots_crc": 1.5}, {"batch": 8}):
            with open(bj, "w") as f:
                f.write(json.dumps(dict(good, **kw)) + "\n")
            with self.assertRaises(ValueError, msg=kw):
                S.optin_expected(bj, cap, m)
        for raw in (json.dumps(good).replace('"crc0": 99', '"crc0": 99, "crc0": 98'), json.dumps(good).replace('"crc0": 99', '"crc0": NaN'), "no json\n"):
            with open(bj, "w") as f:
                f.write(raw + "\n")
            r = scorer("optin-expected", bj, cap, "--json", os.path.join(self.tmp, "e.json"))
            self.assertNotEqual(r.returncode, 0, raw[:50])
            self.assertFalse(os.path.exists(os.path.join(self.tmp, "e.json")))

    def test_kit_manifest_readiness_and_runner_sha256sums(self):
        kit = os.path.join(self.tmp, "kit")
        for c in ("haringvliet01", "canairy_parent", "canairy_nest"):
            os.makedirs(os.path.join(kit, "serial", c))
            with open(os.path.join(kit, "serial", c, "swg_final.hot"), "wb") as f:
                f.write(c.encode())
        for n in ("sordup.swgc", "optin.swgc", "optin.expected.json"):
            with open(os.path.join(kit, n), "w") as f:
                f.write("{}\n")
        shutil.copy(os.path.join(ROOT, "tests", "v4_prod", "v4_manifest.json"), os.path.join(kit, "v4-manifest.json"))
        r = scorer("kit-manifest", kit, "--commit", COMMIT, "--json", os.path.join(kit, "kit_manifest.json"))
        self.assertEqual(r.returncode, 0, r.stderr)
        km = S.load_strict(os.path.join(kit, "kit_manifest.json"))
        self.assertEqual(km["readiness"]["P0"], "ready")
        self.assertTrue(km["readiness"]["P5"].startswith("ready (built-in scripts/gate_v4_prod.sh"))
        self.assertTrue(km["readiness"]["P4"].startswith("blocked"))
        self.assertTrue(km["items"]["v4-manifest.json"]["matches_checkout"])
        self.assertIn("READY P4 blocked", r.stdout)
        self.assertEqual(scorer("kit-manifest", kit, "--commit", "abc", "--json", os.path.join(kit, "x.json")).returncode, 1)


class TestHooksRunnerEndToEnd(TestRunnerEndToEndFakeTools):
    """Built-in hooks through the real runner with fake tools: P2 passes --iters 3 --profile-iter 2 to the driver it resolved
    (recorded), P3 the 48 KiB cap; without a kit v4-prod P5 takes the built-in gate path (blocked here: no build); a tampered
    kit file is refused by SHA256SUMS before any stage."""

    def test_p2_to_p5_resume_and_blocked(self):
        pass   # covered by the parent class

    def test_busy_or_wrong_card_refused(self):
        pass   # covered by the parent class

    def test_driver_recorded_profile_iter_passed_and_p5_built_in_path(self):
        os.remove(os.path.join(self.kit, "v4-prod"))
        env = dict(self.env, CP2_V4_ROOT=os.path.join(self.tmp, "v4root"))
        r = subprocess.run(["bash", RUNNER, "--kit", self.kit, "--out", self.out, "--stages", "P2,P3,P5"], env=env, capture_output=True,
                           text=True, timeout=300)
        self.assertEqual(r.returncode, 3, r.stdout + r.stderr)
        summ = S.load_strict(os.path.join(self.out, "summary.json"))
        self.assertEqual(summ["stages"]["P2"]["verdict"], "PASS", summ["stages"]["P2"])
        self.assertEqual(summ["stages"]["P3"]["verdict"], "PASS", summ["stages"]["P3"])
        p2 = S.load_strict(os.path.join(self.out, "receipts", "P2.json"))
        for row in p2["results"]["rows"]:
            self.assertEqual((row["driver"]["iters"], row["driver"]["profile_iter"]), (3, 2))
            self.assertEqual(row["driver_bin"]["source"], "kit")
            self.assertEqual(row["driver_bin"]["sha256"], S.sha256_file(os.path.join(self.kit, "bin", "bench_speed")))
        p3 = S.load_strict(os.path.join(self.out, "receipts", "P3.json"))
        self.assertEqual((p3["results"]["optin"]["smem_cap"], p3["results"]["cap48"]["smem_cap"]), (0, 49152))
        self.assertEqual(summ["stages"]["P5"]["verdict"], "INCOMPLETE")
        self.assertIn("gate_v4_prod.sh --mode gpu needs", json.dumps(summ["stages"]["P5"]))
        dry = subprocess.run(["bash", RUNNER, "--dry-run", "--kit", self.kit, "--out", self.out + "_dry"], env=env, capture_output=True,
                             text=True, timeout=120)
        self.assertEqual(dry.returncode, 0, dry.stderr)
        self.assertIn("V4 P5 CPU chain NOT prewarmed", dry.stdout)
        self.assertTrue(any(ln.startswith("DRIVER bench_speed ") for ln in dry.stdout.splitlines()))
        self.assertIn("KIT present bin/bench_speed (optional)", dry.stdout)

    def test_tampered_kit_refused_by_sha256sums(self):
        with open(os.path.join(self.kit, "SHA256SUMS"), "w") as f:
            for dp, dn, fn in os.walk(self.kit):
                for n in sorted(fn):
                    if n != "SHA256SUMS":
                        p = os.path.join(dp, n)
                        f.write("%s  ./%s\n" % (S.sha256_file(p), os.path.relpath(p, self.kit)))
        with open(os.path.join(self.kit, "optin.expected.json"), "w") as f:
            f.write('{"all_slots_crc": 1}\n')
        r = self.run_runner()
        self.assertEqual(r.returncode, 2, r.stdout + r.stderr)
        self.assertIn("kit SHA256SUMS check failed", r.stderr)
        self.assertFalse(os.path.exists(os.path.join(self.out, "receipts", "P2.json")))


FAKE_GATE = r"""#!/usr/bin/env bash
# fake scripts/gate_v4_prod.sh --mode gpu (test clone only): writes $(dirname $SWG_GATE_ROOT)/gate_{gpu,cpu_chain}.json, exit 1
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; BIN=""; ARGS="$*"
while [[ $# -gt 0 ]]; do case "$1" in --bin) BIN="$2"; shift 2;; *) shift;; esac; done
OUTD="$(dirname "$SWG_GATE_ROOT")"
echo "$ARGS" > "$OUTD/fake_gate_called"
[[ "${FAKE_GATE_MODE:-}" == silent ]] && exit 1
python3 - "$OUTD" "$(git -C "$ROOT" rev-parse HEAD)" "$(readlink -f "$BIN/val_prod/host/swangpu")" "${FAKE_GATE_MODE:-incomplete}" "$0" <<'PYEOF'
import importlib.util, json, os, sys
outd, commit, exe, mode, me = sys.argv[1:6]
spec = importlib.util.spec_from_file_location("t", os.path.join(os.path.dirname(me), "..", "tests", "perf", "test_cp2_kit.py"))
t = importlib.util.module_from_spec(spec); spec.loader.exec_module(t)
g = t.gate_gpu_doc("FAIL", g6=False, commit=commit) if mode == "physics_fail" else t.gate_gpu_doc(commit=commit)
g["exe"] = exe
json.dump(g, open(os.path.join(outd, "gate_gpu.json"), "w"))
json.dump(t.gate_cpu_doc(commit), open(os.path.join(outd, "gate_cpu_chain.json"), "w"))
PYEOF
exit 1
"""


class TestHooksP5GateRunnerClone(TestRunnerEndToEndFakeTools):
    """The real runner's built-in P5 path (prewarm check, stale-verdict removal, gate call outside gpu_run.sh, copy, strict
    adapter, exit-1 tolerance) in a throw-away local clone whose scripts/gate_v4_prod.sh is a committed fake."""

    def test_p2_to_p5_resume_and_blocked(self):
        pass   # covered by the parent class

    def test_busy_or_wrong_card_refused(self):
        pass   # covered by the parent class

    def setUp(self):
        super().setUp()
        self.clone = os.path.join(self.tmp, "clone")
        g = lambda *a: subprocess.run(["git"] + list(a), capture_output=True, text=True, check=True)  # noqa: E731
        g("clone", "-q", "--shared", ROOT, self.clone)          # alternates: no copy, no cross-device hard links
        g("-C", self.clone, "checkout", "-q", subprocess.run(["git", "-C", ROOT, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip())
        with open(os.path.join(self.clone, "scripts", "gate_v4_prod.sh"), "w") as f:
            f.write(FAKE_GATE)
        g("-C", self.clone, "-c", "user.name=cp2-test", "-c", "user.email=cp2-test@invalid", "commit", "-qam", "test: fake V4-PROD gate")
        self.sha = g("-C", self.clone, "rev-parse", "HEAD").stdout.strip()
        for rel in ("val_prod/host/swangpu", "val/host/swangpu", "batch_tool"):
            p = os.path.join(self.clone, "build", "cuda", rel)
            os.makedirs(os.path.dirname(p), exist_ok=True)
            with open(p, "w") as f:
                f.write("#!/bin/sh\nexit 99\n")
            os.chmod(p, 0o755)
        os.remove(os.path.join(self.kit, "v4-prod"))
        self.v4root = os.path.join(self.tmp, "v4root")
        self.w = os.path.join(self.v4root, "gate", self.sha[:12])
        os.makedirs(os.path.join(self.w, "runs"))

    def run_p5(self, mode=None, prewarm=True):
        if prewarm:
            S.write_atomic(os.path.join(self.w, "gate.json"), gate_cpu_doc(self.sha))
        env = dict(self.env, CP2_V4_ROOT=self.v4root)
        if mode:
            env["FAKE_GATE_MODE"] = mode
        r = subprocess.run(["bash", os.path.join(self.clone, "scripts", "cp2_sm120.sh"), "--kit", self.kit, "--out", self.out, "--stages", "P5"],
                           env=env, capture_output=True, text=True, timeout=300)
        summ = S.load_strict(os.path.join(self.out, "summary.json"))
        return r, summ["stages"]["P5"], S.load_strict(os.path.join(self.out, "receipts", "P5.json"))

    def test_built_in_gate_incomplete_fail_blocked_and_stale(self):
        r, st, rc = self.run_p5()
        self.assertEqual(r.returncode, 3, r.stdout + r.stderr)
        self.assertEqual((st["verdict"], rc["status"]), ("INCOMPLETE", "done"), st)
        self.assertEqual([(c["name"], c["rc"]) for c in rc["commands"]], [("v4_gate", 1), ("v4_adapt", 0)])
        self.assertEqual(rc["results"]["v4"]["source"], S.V4_GATE_SOURCE)
        self.assertIn("--mode gpu --bin %s" % os.path.join(self.clone, "build", "cuda"), open(os.path.join(self.v4root, "fake_gate_called")).read())
        for f in ("gate_gpu.json", "gate_cpu_chain.json", "v4.json"):
            self.assertTrue(os.path.isfile(os.path.join(self.out, "P5", f)), f)
        # physics FAIL is scored FAIL (and --resume re-runs a non-PASS receipt)
        r, st, rc = self.run_p5("physics_fail") if not shutil.rmtree(self.out) else None
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertEqual(st["verdict"], "FAIL")
        self.assertIn("g6_physics_all_layers false", json.dumps(st))
        # a previous attempt's verdict left in the work root is removed before the gate runs: a silent gate never PASSes
        shutil.rmtree(self.out)
        S.write_atomic(os.path.join(self.v4root, "gate_gpu.json"), dict(gate_gpu_doc("PASS", commit=self.sha),
                                                                            exe=os.path.join(self.clone, "build", "cuda", "val_prod", "host", "swangpu")))
        r, st, rc = self.run_p5("silent")
        self.assertEqual(st["verdict"], "FAIL", st)
        self.assertFalse(os.path.exists(os.path.join(self.v4root, "gate_gpu.json")))
        # no prewarmed CPU chain: blocked, the gate is never called
        shutil.rmtree(self.out)
        os.remove(os.path.join(self.v4root, "fake_gate_called"))
        os.remove(os.path.join(self.w, "gate.json"))
        r, st, rc = self.run_p5(prewarm=False)
        self.assertEqual(st["verdict"], "INCOMPLETE")
        self.assertIn("CPU chain not prewarmed", json.dumps(st))
        self.assertFalse(os.path.exists(os.path.join(self.v4root, "fake_gate_called")))

class TestR1CriticPass1(Hooks):
    """Regression tests for the Pass-1 critic Class-A findings A1-A3 (reviews/m2-cp2-hooks-2026-12-07.md)."""

    def test_a1_pass_requires_deferred_u_list(self):
        m, _ = S.load_manifest(MANIFEST)
        for mut in ("omit", "unexpected string", None, {}, 0, False, ["BIPHAS"]):
            self.fresh()
            g = gate_gpu_doc(verdict="PASS")
            if mut == "omit":
                g.pop("deferred_U")
            else:
                g["deferred_U"] = mut
            self.gate_p5(gpu=g)
            v = S.load_strict(self.b.p("P5", "v4.json"))
            verdict, why = S.v4_gate_verdict(v, COMMIT, m["stages"][5]["predicates"])
            self.assertEqual(verdict, "FAIL", (mut, why))
            self.assertNotEqual(v["cp2_verdict"], "PASS", mut)
        self.fresh()                                                     # control: a clean PASS still PASSes
        self.gate_p5(gpu=gate_gpu_doc(verdict="PASS"))
        v = S.load_strict(self.b.p("P5", "v4.json"))
        self.assertEqual(S.v4_gate_verdict(v, COMMIT, m["stages"][5]["predicates"])[0], "PASS")

    def _p2_edit(self, **kw):
        r = self.b.m["stages"][2]["rows"][0]                             # strict-b1-levels-cta, batch 1
        self.b.p2row(r, r["q_arch_bytes"])
        log = self.b.p("P2", r["tag"] + ".log")
        d = S.loads_strict([ln for ln in open(log) if ln.startswith("{")][0])
        d.update(kw)
        self.b.text("P2", r["tag"] + ".log", json.dumps(d) + "\n")
        self.b.receipts()

    def test_a2_p2_bool_batch_iters_profile_iter_fail(self):
        self._p2_edit(batch=True)
        self.verdict("FAIL", "P2", "driver dispatch")
        for kw in ({"iters": 3.0}, {"profile_iter": 2.0}):
            self.fresh()
            self._p2_edit(**kw)
            self.verdict("FAIL", "P2", "profile_iter")

    def test_a2_p3_bool_smem_cap_slots_iters_fail(self):
        self.b.p3run("optin.json", 65536, 0, False)                      # False == 0 must not echo the uncapped run
        self.b.receipts()
        self.verdict("FAIL", "P3", "smem_cap echo")
        self.fresh()
        self.b.p3run("optin.json", 65536, True, 0, global_slots=1)       # True == 1 must not satisfy global_slots == slots
        self.b.receipts()
        self.verdict("FAIL", "P3", "global_slots")
        self.fresh()
        self.b.p3run("optin.json", 65536, 0, 0, iters=3.0)
        self.b.receipts()
        self.verdict("FAIL", "P3", "driver profile/iters")

    def test_a3_kv_rejects_control_bytes_and_bad_keys(self):
        for txt in ("exe_sha256: ab\x00cd\n", ": val\n", "exe sha: x\n", "k\x7f: v\n", "k-1: v\n", "a: b\x01\n"):
            p = os.path.join(self.tmp, "kv.txt")
            with open(p, "w") as f:
                f.write(txt)
            with self.assertRaises(S.StrictJSONError, msg=repr(txt)):
                S._kv(p)
        with open(p, "w") as f:
            f.write("# c\nexe_sha256: %s\nA_b9: x y\n" % ("ab" * 32))
        self.assertEqual(S._kv(p), {"exe_sha256": "ab" * 32, "A_b9": "x y"})


# ------------------------------------------------------------------------------------------------ P4 built-in (m2-cp2-p4-wire)
_rspec = importlib.util.spec_from_file_location("cp2_p4_runner", os.path.join(HERE, "cp2_p4_runner.py"))
R = importlib.util.module_from_spec(_rspec)
_rspec.loader.exec_module(R)
P4RUNNER = os.path.join(HERE, "cp2_p4_runner.py")

# A plan-interpreting stand-in for tests/batch/batch_fp_tool (one strict JSON record per plan line, as the real tool):
# a slot's result is a function of (its group's bathymetry, its boundary factor, cold / warm), so distinctness, the serial
# anchors (dump + roi files), the warm round and both cold finalists are exercised for real by the runner's evaluation.
# The capsule file names the grid ("FAKECAP <mxc> <myc>"); nbins = 1. FAKE_BREAK: finalist | parity | dup | rc | roi | warm0,
# and the r1 A1 malformed-receipt probes: icond_false | icond_null | cold_its0 | cold_itsfalse | warm_itsfalse | cold_secfalse |
# vw_samples0 | vw_minfree_false | fin_roi_empty | fin_wet_empty | mem_total_lt_free.
FAKE_FP_TOOL = r"""#!/usr/bin/env python3
import hashlib, json, os, struct, sys
OVX = [-9.0, -9.0, -9.0, -9.0, -999.0, -9.0, -1.0, -9.0, -10.0, -999.0, -99.0, -9.0]
BREAK = os.environ.get("FAKE_BREAK", "")

def grid_of(cap):
    t = open(cap).read().split()
    return int(t[1]), int(t[2])

def seed(key):
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:4], "little") % 1000 / 1000.0

def ac2_rows(key, nodes):
    s = seed(key)
    return struct.pack("<%df" % nodes, *[(i % 97) * 0.01 + s for i in range(nodes)])

def roi_files(key, nodes):
    s = seed(key)
    v, wet = [], bytearray(nodes)
    for i in range(nodes):
        w = i % 7 != 0
        wet[i] = 1 if w else 0
        for q in range(12):
            v.append((i % 13) * 0.25 + q + s if (w and q != 7) else OVX[q])
    return struct.pack("<%df" % len(v), *v), bytes(wet)

def accur(n):
    return [round(80.0 + 2.5 * k, 2) for k in range(n)]

def main():
    out, rc, t, nsolvet = [], 0, 0.0, 0
    g_of, bathy, fac, mode, res, nodes = [], {0: "base", 1: "base"}, {}, {}, {}, 0
    def emit(d):
        sys.stdout.write(json.dumps(d) + "\n")
    for ln in open(sys.argv[1]).read().splitlines():
        if not ln or ln.startswith("#"):
            continue
        w = ln.split()
        op = w[0]
        if op == "meminfo":
            emit({"op": "meminfo", "ok": True, "free_bytes": 10 * 2 ** 30, "total_bytes": (9 if BREAK == "mem_total_lt_free" else 11) * 2 ** 30, "err": ""})
        elif op == "vramwatch":
            if w[1] == "start":
                emit({"op": "vramwatch", "state": "start", "period_us": int(w[2]), "free_bytes": 10 * 2 ** 30, "total_bytes": 11 * 2 ** 30, "ok": True})
            else:
                emit({"op": "vramwatch", "state": "stop", "min_free_bytes": False if BREAK == "vw_minfree_false" else 9 * 2 ** 30,
                      "total_bytes": 11 * 2 ** 30, "peak_used_bytes": 2 * 2 ** 30, "samples": 0 if BREAK == "vw_samples0" else 1234, "ok": True})
        elif op == "clock":
            t += 0.25
            emit({"op": "clock", "t": t})
        elif op == "create":
            # E40 / R2: the release tool (basename without _val) refuses every row on an unvalidated arch (FAKE_RELEASE_REFUSE=1)
            val = os.path.basename(sys.argv[0]).endswith("_val")
            if not val and os.environ.get("FAKE_RELEASE_REFUSE") == "1" and BREAK != "release_admits":
                if BREAK == "release_garbled":
                    return 3
                emit({"op": "create", "ok": False, "mode": "", "host_bytes_per_slot": 0, "host_bytes_fixed": 0, "mutants_compiled": False,
                      "err": "refused: feature gate refused the deck: row m1pos.fast not validated on sm_120 (SWG_VALIDATED_CUDA_ARCHS 61)"})
                return 3
            mxc, myc = grid_of(w[1])
            nodes = mxc * myc
            g_of = [int(x) for x in w[8].split(",")] if len(w) > 8 else [0] * int(w[4])
            # FullPhysEngine::host_bytes_per_slot / _fixed (src/batch/batch_fullphys.cpp:294-299): nb = 1, one boundary row
            hb = {"host_bytes_per_slot": int(os.environ.get("FAKE_HBPS", 4 * ((nodes + 1) + 4 * (nodes + 1) + 1))),
                  "host_bytes_fixed": int(os.environ.get("FAKE_HBF", 4 * (nodes + 1)))}
            if BREAK == "hb_drift" and int(w[4]) != 2:
                hb["host_bytes_per_slot"] += 4
            if BREAK == "no_hostbytes":
                hb = {}
            emit(dict({"op": "create", "ok": True, "mode": "fast", "mcgrd": nodes + 1, "nbins": 1, "itermx": 15,
                       "mutants_compiled": val if BREAK != "val_nomut" else False, "err": ""}, **hb))
        elif op == "update":
            bathy[int(w[1])] = "b" if w[2].endswith("capsule_b.swgc") else "base"
            emit({"op": "update", "g": int(w[1]), "src": w[2], "device": w[-1] == "dev", "ok": True, "crc": 1, "err": ""})
        elif op == "bndscale":
            fac[int(w[1])] = "%.6f" % float(w[2])
            emit({"op": "bndscale", "slot": int(w[1]), "factor": float(w[2]), "ok": True, "crc": 2, "err": ""})
        elif op == "boundary":
            fac[int(w[1])] = "%.6f" % 1.0
            emit({"op": "boundary", "slot": int(w[1]), "src": w[2], "ok": True, "nbnd": 1, "words": 0, "differ_from_base": 0, "crc": 3, "err": ""})
        elif op == "init":
            mode[int(w[1])] = w[2]
            emit({"op": "init", "slot": int(w[1]), "mode": w[2], "src": -1, "ok": True, "err": ""})
        elif op in ("solve", "solvet"):
            slots = [int(x) for x in w[1].split(",")]
            rcp = []
            for x in slots:
                g = g_of[x]
                f = fac.get(x, "%.6f" % 1.0)
                if BREAK == "dup" and x == 5:
                    f = "%.6f" % 1.0   # slot 5 (group 0) collides with variant 0
                warm = mode[x] == "warm"
                key = "%s|%s" % (bathy[g], f) + ("|warm" if warm else "")
                if BREAK == "finalist" and op == "solve":
                    key += "|solo"
                res[x] = key
                n = 3 if warm else 6
                rc_ = {"slot": x, "group": g, "icond": 4 if (warm and BREAK != "warm0") else 0, "status": 0, "iterations": n,
                       "arena_bytes": 100, "budget_bytes": 200, "why": "", "accur": accur(n)}
                if op == "solvet" and not warm and x == 3:   # slot 3 of the first cold wave is never a serial anchor
                    rc_.update({"icond_false": {"icond": False}, "icond_null": {"icond": None}, "cold_its0": {"iterations": 0},
                                "cold_itsfalse": {"iterations": False}}.get(BREAK, {}))
                if warm and BREAK == "warm_itsfalse":
                    rc_["iterations"] = False
                rcp.append(rc_)
            if op == "solvet":
                nsolvet += 1
            d = {"op": "solve", "ok": True, "seconds": False if (BREAK == "cold_secfalse" and nsolvet == 1) else 0.5 * len(slots), "err": ""}
            if op == "solvet":
                d.update(tiled=True, vram_cap=int(w[2]), tiles=len(set(g_of[x] for x in slots)), max_tile_budget=200,
                         tile_size=[sum(1 for x in slots if g_of[x] == g) for g in sorted(set(g_of[x] for x in slots))])
            d["receipts"] = rcp
            emit(d)
        elif op == "sha":
            k = res[int(w[1])]
            emit({"op": "sha", "slot": int(w[1]), "ok": True, "ac2_sha256": hashlib.sha256(("A" + k).encode()).hexdigest(),
                  "roi_sha256": "" if BREAK == "fin_roi_empty" else hashlib.sha256(("R" + k).encode()).hexdigest(),
                  "wet_sha256": "" if BREAK == "fin_wet_empty" else hashlib.sha256(("W" + k).encode()).hexdigest(),
                  "ac2_words": nodes + 1, "nodes": nodes, "nwet": 1, "requested": [1] * 12, "err": ""})
        elif op == "dump":
            k = res[int(w[1])]
            rows = ac2_rows(k, nodes)
            if BREAK == "parity":
                rows = bytes([rows[0] ^ 1]) + rows[1:]
            open(w[2], "wb").write(b"\x7f\x7f\x7f\x7f" + rows)
            emit({"op": "dump", "slot": int(w[1]), "path": w[2], "ok": True, "crc": 0, "sha256": "", "err": ""})
        elif op == "roi":
            v, wet = roi_files(res[int(w[1])], nodes)
            if BREAK == "roi":
                v = v[:48] + struct.pack("<f", -9.0) + v[52:]   # wet node 1, Hsig := OVEXCV
            open(w[2], "wb").write(v)
            open(w[2] + ".wet", "wb").write(wet)
            emit({"op": "roi", "slot": int(w[1]), "path": w[2], "ok": True, "backend": "cuda", "bnaut": int(w[3]), "inrhog": 0,
                  "nodes": nodes, "nwet": sum(wet), "requested": [1] * 12, "atan2_slow": 0, "atan2_undecided": 0, "sha256": "", "err": ""})
        else:
            sys.stderr.write("unknown op " + op)
            return 2
    return 4 if (BREAK == "rc" and nodes) else rc   # the plan run, not the meminfo probe

sys.exit(main())
"""
FAKE_NS = {}
exec(compile(FAKE_FP_TOOL.split("def main():")[0], "fake_fp_tool", "exec"), FAKE_NS)


def serial_style_ref(key, nodes, fields):
    """the staged serial reference of a fake anchor, computed the way `cp2_p4_runner.py stage` does from SWAN's outputs:
    BLOCK .mat values with SWAN's NaN pattern (0x7F800001) at undefined nodes, defined mask, Hsig-defined wet mask"""
    import array
    rows = FAKE_NS["ac2_rows"](key, nodes)
    v, wet = FAKE_NS["roi_files"](key, nodes)
    a = array.array("I")
    a.frombytes(v)
    fd = []
    for nm in fields:
        q = R.QNAMES.index(nm)
        col = a[q::12]
        e = array.array("I", [R.SENTINEL if wet[i] == 0 else col[i] for i in range(nodes)])   # SWAN .mat view
        undef = [x == R.SENTINEL for x in e]
        vals = array.array("I", [R.OVEXCV[q] if u else x for x, u in zip(e, undef)])
        fd.append((nm, R.field_digest(vals.tobytes(), bytes(0 if u else 1 for u in undef))))
    return {"ac2_sha256": hashlib.sha256(rows).hexdigest(), "ac2_words": nodes, "roi_field_sha256": dict(fd), "roi_sha256": R.roi_digest(fd),
            "wet_sha256": hashlib.sha256(bytes(1 if b else 0 for b in wet)).hexdigest(), "nwet": sum(1 for b in wet if b),
            "iterations": 6, "accuracy": ["%.2f" % x for x in FAKE_NS["accur"](6)[1:]]}


def stage_fake_profile(kit, pr, m):
    cfg = m["stages"][4]["builtin"]["profiles"][pr]
    mxc, myc = cfg["grid"]
    nodes = mxc * myc
    d = os.path.join(kit, "inverse_profiles", pr)
    os.makedirs(d, exist_ok=True)
    for n, tag in (("capsule.swgc", "base"), ("capsule_b.swgc", "b")):
        with open(os.path.join(d, n), "w") as f:
            f.write("FAKECAP %d %d %s %s\n" % (mxc, myc, pr, tag))
    geo = {"mxc": mxc, "myc": myc, "mcgrd": nodes + 1, "mdc": 1, "msc": 1, "nodes": nodes}
    anchors = {}
    for key, case, capn, bathy in (("base", cfg["base_case"], "capsule.swgc", "base"), ("variant_b", cfg["variant_b_case"], "capsule_b.swgc", "b")):
        a = serial_style_ref("%s|%.6f" % (bathy, 1.0), nodes, cfg["roi_fields"])
        a.update(geo, case=case, deck_sha256=hashlib.sha256(case.encode()).hexdigest(), bot_sha256=hashlib.sha256(("bot" + case).encode()).hexdigest(),
                 hot_sha256="ab" * 32, mat_sha256="cd" * 32, capsule_sha256=S.sha256_file(os.path.join(d, capn)))
        anchors[key] = a
    ref = dict(geo, schema=S.P4_REF_SCHEMA, profile=pr, physics="M1-POS", bnaut=cfg["bnaut"], serial_exe_sha256=m["host"]["serial_pin_exe_sha256"],
               input_sha256=S.sha256_file(os.path.join(d, "capsule.swgc")), capsule_b_sha256=S.sha256_file(os.path.join(d, "capsule_b.swgc")),
               roi_fields=cfg["roi_fields"], roi_fields_unverified=cfg["roi_fields_unverified"], nbins=1, base=anchors["base"],
               variant_b=anchors["variant_b"])
    S.write_atomic(os.path.join(d, "serial_ref.json"), ref)
    return ref


def write_fake_tool(path):
    with open(path, "w") as f:
        f.write(FAKE_FP_TOOL.replace("#!/usr/bin/env python3", "#!" + sys.executable, 1))
        if path.endswith("_val"):
            f.write("# validation build (distinct binary from the release tool, as the real batch_fp_tool_val)\n")
    os.chmod(path, 0o755)


class TestP4Digests(unittest.TestCase):
    def test_serial_and_gpu_roi_digests_agree_and_detect_one_bit(self):
        tmp = tempfile.mkdtemp(prefix="swg_cp2_p4d_")
        self.addCleanup(shutil.rmtree, tmp, True)
        nodes, fields = 91, ["Hsig", "Tm01", "Dir", "Qb", "Ubot", "Urms"]
        ref = serial_style_ref("base|1.000000", nodes, fields)
        v, wet = FAKE_NS["roi_files"]("base|1.000000", nodes)
        p = os.path.join(tmp, "a.roi")
        for data, want_equal in ((v, True), (v[:48] + bytes([v[48] ^ 1]) + v[49:], False)):   # node 1 (wet), Hsig: one bit
            with open(p, "wb") as f:
                f.write(data)
            with open(p + ".wet", "wb") as f:
                f.write(wet)
            fd, rd, wd, nwet = R.gpu_roi_digests(p, nodes, fields)
            self.assertEqual(rd == ref["roi_sha256"], want_equal)
            self.assertEqual(wd, ref["wet_sha256"])
            self.assertEqual(nwet, ref["nwet"])
        # a defined value replaced by the extractor's OVEXCV (Tm01 = -9.0) at a wet node: defined mask differs -> mismatch
        import struct
        q = R.QNAMES.index("Tm01")
        node = 1                                                   # i % 7 != 0: wet
        off = (node * 12 + q) * 4
        bad = v[:off] + struct.pack("<f", -9.0) + v[off + 4:]
        with open(p, "wb") as f:
            f.write(bad)
        fd, rd, wd, nwet = R.gpu_roi_digests(p, nodes, fields)
        self.assertNotEqual(fd["Tm01"], ref["roi_field_sha256"]["Tm01"])
        self.assertEqual(fd["Hsig"], ref["roi_field_sha256"]["Hsig"])
        with open(p, "wb") as f:
            f.write(v[:-4])
        with self.assertRaises(ValueError):
            R.gpu_roi_digests(p, nodes, fields)

    def test_ac2_dump_digest_skips_row_zero_and_factors_distinct(self):
        tmp = tempfile.mkdtemp(prefix="swg_cp2_p4a_")
        self.addCleanup(shutil.rmtree, tmp, True)
        p = os.path.join(tmp, "d.ac2")
        rows = bytes(range(48))
        for row0 in (b"\0" * 12, b"\xff" * 12):
            with open(p, "wb") as f:
                f.write(row0 + rows)
            self.assertEqual(R.gpu_ac2_digest(p, 3), (hashlib.sha256(rows).hexdigest(), 12))
        with open(p, "wb") as f:
            f.write(b"\0" * 13)
        with self.assertRaises(ValueError):
            R.gpu_ac2_digest(p, 3)
        for n in (2, 32, 50, 64):
            f = R.factors(n, 0.85, 1.15)
            self.assertEqual(f[0], 1.0)
            self.assertEqual(len({R.f32bits(x) for x in f}), n)
            self.assertTrue(all(0.85 <= x <= 1.16 for x in f))

    def test_balanced_waves_cover_every_variant_once(self):
        cfg = dict(vramwatch_period_us=2000, bndscale_lo=0.85, bndscale_hi=1.15, bnaut=1)
        for B, W, nw in ((100, 14, 8), (64, 64, 1), (100, 100, 1), (64, 10, 7), (10, 6, 2)):
            L, var, waves, meta = R.build_plan("/x", "c.swgc", "capsule_b.swgc", B, W, 123, cfg, "levels")
            self.assertEqual(len(waves), nw)
            self.assertEqual(sorted(v for wv in waves for _, v in wv), list(range(B)))
            self.assertTrue(all(len({s for s, _ in wv}) == len(wv) and max(s for s, _ in wv) < W for wv in waves))
            self.assertGreaterEqual(len(meta["g1_last"]), 2)
            self.assertEqual(sum(1 for ln in L if ln.startswith("dump ")), 2)
        with self.assertRaises(ValueError):
            R.build_plan("/x", "c", "cb", 5, 4, 1, cfg, "levels")


class TestP4RunnerFakeTool(unittest.TestCase):
    """tests/perf/cp2_p4_runner.py run against the plan-interpreting fake batch_fp_tool (no GPU)."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="swg_cp2_p4r_")
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.m, _ = S.load_manifest(MANIFEST)
        self.kit = os.path.join(self.tmp, "kit")
        for pr in ("FIX-WD-5", "TNF-MART-5"):
            stage_fake_profile(self.kit, pr, self.m)
        self.rel = os.path.join(self.tmp, "batch_fp_tool")
        write_fake_tool(self.rel)
        self.tool = os.path.join(self.tmp, "batch_fp_tool_val")
        write_fake_tool(self.tool)

    def run_p4(self, pr="FIX-WD-5", b=64, brk="", extra=(), env=None, kind="val"):
        # the sm_120 CP2 shape (lane m2-cp2-sm120-fixes): batch_fp_tool_val under SWG_ADMIT=implemented + release negative
        jp = os.path.join(self.tmp, pr + ".json")
        tk = ["--tool", self.tool, "--tool-kind", "val", "--release-tool", self.rel] if kind == "val" else ["--tool", self.rel]
        e = dict(os.environ, FAKE_BREAK=brk, SWG_ADMIT="implemented", FAKE_RELEASE_REFUSE="1" if kind == "val" else "0")
        e.update(env or {})
        r = subprocess.run([sys.executable, "-I", P4RUNNER, "run", "--profile", pr, "--batch", str(b), "--kit", self.kit] + tk +
                           ["--json", jp, "--work", os.path.join(self.tmp, pr + ".work")] + list(extra),
                           env=e, capture_output=True, text=True, timeout=300)
        self.assertFalse(os.path.exists(os.path.join(self.tmp, pr + ".work")), "runner scratch not removed")
        return r, S.load_strict(jp)

    def test_genuine_pass_one_wave_and_host_ram_waves(self):
        r, d = self.run_p4()
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr + json.dumps(d.get("fails")))
        self.assertIs(d["pass"], True)
        self.assertEqual((d["parity"]["compared"], d["parity"]["mismatches"]), (30, 0))
        self.assertEqual((d["variants_ok"], d["distinct_ac2"], d["waves"], d["groups"]), (64, 64, 1, 2))
        self.assertIs(d["cold_finalist_identical"], True)
        self.assertEqual(d["source"], "cp2_p4_runner")
        self.assertEqual(d["input_sha256"], S.sha256_file(os.path.join(self.kit, "inverse_profiles", "FIX-WD-5", "capsule.swgc")))
        self.assertEqual(d["tool_sha256"], S.sha256_file(self.tool))
        self.assertEqual(d["peak_vram_bytes"], 2 * 2 ** 30)
        self.assertEqual(d["vram_cap_bytes"], int(10 * 2 ** 30 * 0.85))
        self.assertEqual((d["tool_kind"], d["swg_admit"], d["create"]["mutants_compiled"]), ("val", "implemented", True))
        self.assertIs(d["release_negative"]["refused"], True)
        self.assertEqual((d["release_negative"]["rc"], d["release_negative"]["tool_sha256"]), (3, S.sha256_file(self.rel)))
        # host RAM per slot from the tool's own create (FullPhysEngine exact: 4 (np nb + 4 np + nbnd nb), fixed 4 np nb)
        per, fixed = 4 * (5121 + 4 * 5121 + 1), 4 * 5121
        self.assertEqual((d["host_bytes_source"], d["host_bytes_per_slot_est"], d["host_bytes_fixed"]), ("tool", per, fixed))
        r, d = self.run_p4(extra=("--host-ram-cap", str(fixed + per * 10)))
        self.assertIs(d["pass"], True, d["fails"])
        self.assertEqual((d["wave_capacity"], d["waves"], d["variants_ok"]), (10, 7, 64))
        r, d = self.run_p4(extra=("--host-ram-cap", str(fixed + per * 10 - 1)))   # the fixed AC2 is charged: one slot less
        self.assertEqual(d["wave_capacity"], 8)

    def test_mart_b100_three_waves_from_tool_host_bytes(self):
        # E39 / Merge #37: TNF-MART-5 B=100 with the engine's ~203.8 MB per slot (1 host AC2) packs into 3 waves under the
        # default 8 GiB cap with no override; the pre-#37 3 x AC2 estimate (609 MB) needed 8 waves.
        hb = {"FAKE_HBPS": "203800000", "FAKE_HBF": "203000000"}
        r, d = self.run_p4("TNF-MART-5", 100, env=hb, extra=("--host-ram-cap", "8589934592"))
        self.assertIs(d["pass"], True, d["fails"])
        self.assertEqual((d["host_bytes_source"], d["wave_capacity"], d["waves"], d["variants_ok"]), ("tool", 40, 3, 100))
        # a tool without the fields: the 3 x AC2 estimate of the staged grid (fake nbins = 1) still runs, labelled
        r, d = self.run_p4("TNF-MART-5", 100, brk="no_hostbytes", extra=("--host-ram-cap", str(3 * 45493 * 4 * 14)))
        self.assertIs(d["pass"], True, d["fails"])
        self.assertEqual((d["host_bytes_source"], d["wave_capacity"], d["waves"]), ("estimate_3ac2", 14, 8))

    def test_release_tool_kind_and_negatives(self):
        # promoted-arch shape (sm_61): the release tool solves itself, mutants compiled out
        r, d = self.run_p4(kind="release")
        self.assertIs(d["pass"], True, d["fails"])
        self.assertEqual((d["tool_kind"], d["create"]["mutants_compiled"]), ("release", False))
        self.assertNotIn("release_negative", d)
        for brk, env, want in (("release_admits", {}, "ADMITTED the deck on an unvalidated arch"),
                               ("release_garbled", {}, "release-negative probe inconclusive"),
                               ("", {"SWG_ADMIT": ""}, "needs SWG_ADMIT=implemented"),
                               ("val_nomut", {}, "tool kind 'val' needs True"),
                               ("hb_drift", {}, "create host_bytes_per_slot/fixed")):
            r, d = self.run_p4(brk=brk, env=env)
            self.assertEqual(r.returncode, 1, brk)
            self.assertIs(d["pass"], False, brk)
            self.assertIn(want, json.dumps(d["fails"]), brk)
        # the release tool handed in as --tool-kind val (mutants_compiled false) fails closed
        jp = os.path.join(self.tmp, "x.json")
        subprocess.run([sys.executable, "-I", P4RUNNER, "run", "--profile", "FIX-WD-5", "--batch", "64", "--kit", self.kit, "--tool", self.rel,
                        "--tool-kind", "val", "--json", jp, "--work", os.path.join(self.tmp, "x.work")],
                       env=dict(os.environ, SWG_ADMIT="implemented", FAKE_RELEASE_REFUSE="0"), capture_output=True, text=True, timeout=300)
        self.assertIn("tool kind 'val' needs True", json.dumps(S.load_strict(jp)["fails"]))

    def test_breaks_fail_with_their_reason(self):
        for brk, want in (("finalist", "cold finalist not bitwise identical"), ("parity", "serial parity base"),
                          ("roi", "serial parity"), ("dup", "variants_ok 62 != batch 64 (distinct AC2 63)"), ("rc", "batch_fp_tool rc 4"),
                          ("warm0", "warm receipts are not ICOND 4")):
            r, d = self.run_p4(brk=brk)
            self.assertEqual(r.returncode, 1, brk)
            self.assertIs(d["pass"], False, brk)
            self.assertIn(want, json.dumps(d["fails"]), brk)
        r, d = self.run_p4(brk="parity")   # one flipped AC2 bit in every anchor dump: exactly the two ac2 digests differ
        self.assertEqual((d["parity"]["compared"], d["parity"]["mismatches"]), (30, 2))
        self.assertEqual(d["parity"]["anchors"]["base"]["failed"], ["ac2"])
        self.assertEqual(d["parity"]["anchors"]["variant_b"]["failed"], ["ac2"])
        r, d = self.run_p4(brk="roi")      # Hsig of one wet node replaced by the extractor's OVEXCV: only that field differs
        self.assertEqual(d["parity"]["anchors"]["base"]["failed"], ["roi:Hsig"])
        r, d = self.run_p4(brk="finalist")
        self.assertIs(d["cold_finalist_identical"], False)

    def test_r1_a1_malformed_tool_receipts_fail(self):
        """Neon Pass-1 A1: 9 malformed / bool / zero tool receipts that returned fails == [] (+ meminfo total < free)."""
        for brk, want in (("icond_false", "cold receipt slot 3 with ICOND False"), ("icond_null", "cold receipt slot 3 with ICOND None"),
                          ("cold_its0", "cold receipt slot 3 iterations 0"), ("cold_itsfalse", "cold receipt slot 3 iterations False"),
                          ("warm_itsfalse", "warm receipt slot"), ("cold_secfalse", "cold solve seconds False"),
                          ("vw_samples0", "vramwatch"), ("vw_minfree_false", "vramwatch"),
                          ("fin_roi_empty", "cold finalist not bitwise identical"), ("fin_wet_empty", "cold finalist not bitwise identical"),
                          ("mem_total_lt_free", "meminfo probe total_bytes")):
            r, d = self.run_p4(brk=brk)
            self.assertEqual(r.returncode, 1, brk)
            self.assertIs(d["pass"], False, brk)
            self.assertIn(want, json.dumps(d["fails"]), brk)

    def test_tampered_kit_and_stale_result_replaced(self):
        jp = os.path.join(self.tmp, "FIX-WD-5.json")
        S.write_atomic(jp, {"pass": True, "stale": True})
        with open(os.path.join(self.kit, "inverse_profiles", "FIX-WD-5", "capsule_b.swgc"), "a") as f:
            f.write("x")
        r, d = self.run_p4()
        self.assertEqual(r.returncode, 1)
        self.assertNotIn("stale", d)
        self.assertIn("capsule_b_sha256", json.dumps(d["fails"]))


class TestP4KitAndScore(Base):
    """built-in P4 receipts: kit binding, exact integers (never bool), driver binding, malformed evidence."""

    def builtin(self):
        for pr, b in (("FIX-WD-5", 64), ("TNF-MART-5", 100)):
            stage_fake_profile(self.b.kit, pr, self.b.m)
        self.b.put("P4", "driver.json", {"name": "batch_fp_tool_val", "source": "build", "path": "/x/build/cuda/batch_fp_tool_val", "sha256": "7a" * 32})
        self.b.put("P4", "release_driver.json", {"name": "batch_fp_tool", "source": "build", "path": "/x/build/cuda/batch_fp_tool", "sha256": "5b" * 32})
        for pr, b in (("FIX-WD-5", 64), ("TNF-MART-5", 100)):
            self.b.put("P4", pr + ".json", self.res(pr, b))
        return self

    def res(self, pr, b):
        d = os.path.join(self.b.kit, "inverse_profiles", pr)
        return {"schema": R.RESULT_SCHEMA, "source": "cp2_p4_runner", "pass": True, "fails": [], "profile": pr, "batch": b,
                "parity": {"compared": 30, "mismatches": 0, "unit": "sha256 digest / exact count",
                           "anchors": {k: {"compared": 15, "mismatches": 0, "failed": [], "roi_digest_equal": True} for k in ("base", "variant_b")}},
                "physics": "M1-POS", "fp_profile": "strict", "tool_rc": 0,
                "input_sha256": S.sha256_file(os.path.join(d, "capsule.swgc")), "capsule_b_sha256": S.sha256_file(os.path.join(d, "capsule_b.swgc")),
                "serial_ref_sha256": S.sha256_file(os.path.join(d, "serial_ref.json")), "tool_sha256": "7a" * 32, "case_it_ms": 56.4,
                "peak_vram_bytes": 1551499264, "free_vram_bytes": 11024531456, "total_vram_bytes": 11705712640, "vram_cap_bytes": 9370851737,
                "variants_ok": b, "distinct_ac2": b, "groups": 2, "tiles": 3, "waves": 1, "wave_capacity": b, "case_its": 747,
                "cold_s": 42.1, "warm_s": 16.2, "update_s": 0.04, "roi_s": 0.004, "cold_finalist_identical": True,
                "finalists": [{"identical": True}, {"identical": True}]} | self.e40_fields()

    @staticmethod
    def e40_fields():
        """lane m2-cp2-sm120-fixes: validation tool under SWG_ADMIT=implemented + release-negative probe + engine host bytes"""
        return {"tool_kind": "val", "swg_admit": "implemented", "host_bytes_source": "tool", "host_bytes_fixed": 203000000,
                "host_bytes_per_slot_est": 203800000,
                "release_negative": {"refused": True, "rc": 3, "ok": False, "err": "refused: feature gate refused the deck: x",
                                     "tool_sha256": "5b" * 32, "tool_path": "/x/build/cuda/batch_fp_tool"}}

    def test_builtin_genuine_pass_and_kit_manifest_ready(self):
        self.builtin().b.receipts()
        s = self.verdict("PASS", "P4")
        rc = S.load_strict(self.b.receipt_path("P4"))
        self.assertEqual(rc["results"]["mode"], "builtin")
        self.assertTrue(all(v["ok"] for v in rc["results"]["kit_refs"].values()))
        km = S.kit_manifest(self.b.kit, COMMIT, self.b.m)
        self.assertTrue(km["readiness"]["P4"].startswith("ready (built-in"), km["readiness"]["P4"])
        del s

    def test_builtin_bool_and_type_probes_fail(self):
        probes = [
            (lambda d: d["parity"].update(mismatches=False), "parity"),
            (lambda d: d["parity"].update(compared=True), "parity"),
            (lambda d: d["parity"].update(mismatches=0.0), "parity"),
            (lambda d: d.update(parity=[30, 0]), "parity"),
            (lambda d: d.update(tiles=True), "tiles True"),
            (lambda d: d.update(groups=True), "groups True"),
            (lambda d: d.update(peak_vram_bytes=True), "peak_vram_bytes True"),
            (lambda d: d.update(free_vram_bytes=1.5e9), "free_vram_bytes"),
            (lambda d: d.update(batch=True), "echoed profile/batch"),
            (lambda d: d.update(variants_ok=63), "variants_ok 63"),
            (lambda d: d.update(variants_ok=64.0), "variants_ok"),
            (lambda d: d.update(cold_finalist_identical=False), "cold finalist not identical"),
            (lambda d: d.update(cold_finalist_identical=1), "cold finalist not identical"),
            (lambda d: d["finalists"][1].update(identical=1), "cold finalists"),
            (lambda d: d.update(input_sha256="ee" * 32), "input_sha256"),
            (lambda d: d.update(serial_ref_sha256="ee" * 32), "serial_ref_sha256"),
            (lambda d: d.update(tool_sha256="ee" * 32), "tool_sha256"),
            (lambda d: d.update(physics="M1-POS strict"), "physics/fp_profile"),
            (lambda d: d.update(fp_profile="prod"), "physics/fp_profile"),
            (lambda d: d.pop("source"), "source None"),
            (lambda d: d.update(peak_vram_bytes=2 ** 40), "peak VRAM"),
            (lambda d: d.update(case_it_ms=True), "case_it_ms"),
            (lambda d: d.update({"pass": 1}), "pass 1"),
            # r1 A2 (Neon Pass-1): vacuous / contradictory built-in receipts
            (lambda d: d.update(distinct_ac2=0), "distinct_ac2 0"),
            (lambda d: d.update(distinct_ac2=1), "distinct_ac2 1"),
            (lambda d: d.update(case_its=0), "case_its 0"),
            (lambda d: d.update(case_its=63), "case_its 63"),
            (lambda d: d.update(waves=0), "waves 0"),
            (lambda d: d.update(wave_capacity=0), "wave_capacity 0"),
            (lambda d: d.update(vram_cap_bytes=0), "vram_cap_bytes 0"),
            (lambda d: d.update(groups=1), "groups 1"),
            (lambda d: d.update(tool_rc=4), "tool_rc 4"),
            (lambda d: d.update(tool_rc=False), "tool_rc False"),
            (lambda d: d.pop("tool_rc"), "tool_rc None"),
            (lambda d: d.update(fails=["forged failure"]), "forged failure"),
            (lambda d: d.update(fails=None), "fails None"),
            (lambda d: d.update(parity={"compared": 1, "mismatches": 0}), "parity compared 1"),
            (lambda d: d.update(parity={"compared": 30, "mismatches": 0}), "parity anchor base"),
            (lambda d: d["parity"]["anchors"].pop("variant_b"), "parity anchor variant_b"),
            (lambda d: d["parity"]["anchors"]["base"].update(mismatches=1), "parity anchor base"),
            (lambda d: d["parity"]["anchors"]["base"].update(mismatches=False), "parity anchor base"),
            (lambda d: d["parity"]["anchors"]["variant_b"].update(roi_digest_equal=1), "parity anchor variant_b"),
            (lambda d: d["parity"]["anchors"]["base"].update(compared=14), "parity anchor base"),
            (lambda d: d["parity"].update(compared=31), "parity compared 31"),
            # E40 / R2 (lane m2-cp2-sm120-fixes): release-negative probe, validation tool kind, SWG_ADMIT, host-bytes source
            (lambda d: d.update(tool_kind="release"), "tool_kind/swg_admit"),
            (lambda d: d.pop("tool_kind"), "tool_kind/swg_admit"),
            (lambda d: d.update(swg_admit=None), "tool_kind/swg_admit"),
            (lambda d: d.pop("release_negative"), "release_negative"),
            (lambda d: d["release_negative"].update(refused=False), "release_negative"),
            (lambda d: d["release_negative"].update(refused=1), "release_negative"),
            (lambda d: d["release_negative"].update(ok=True), "release_negative"),
            (lambda d: d["release_negative"].update(rc=0), "release_negative"),
            (lambda d: d["release_negative"].update(rc=3.0), "release_negative"),
            (lambda d: d["release_negative"].update(tool_sha256="7a" * 32), "release_negative"),
            (lambda d: d.update(host_bytes_source="guess"), "host_bytes_source"),
        ]
        for fn, want in probes:
            self.fresh()
            self.builtin()
            d = self.res("FIX-WD-5", 64)
            fn(d)
            self.b.put("P4", "FIX-WD-5.json", d)
            self.b.receipts()
            self.verdict("FAIL", "P4", want)

    def test_r1_real_sm61_receipts_score_pass(self):
        """the retained real sm_61 runner receipts (r0 clean detached run) pass every hardened built-in invariant; only the
        kit / tool hash bindings are rebound to this fake kit (the real kit is not retained), everything else is verbatim."""
        d = os.path.join(os.environ.get("SWG_DATA", os.path.expanduser("~/src/swan_gpu_data")), "m2-cp2-p4-wire", "r0_opus")
        ps = {pr: os.path.join(d, "clean_%s.json" % pr) for pr in ("FIX-WD-5", "TNF-MART-5")}
        if not all(os.path.isfile(p) for p in ps.values()):
            self.skipTest("no retained m2-cp2-p4-wire clean receipts on this host")
        self.builtin()
        for pr, p in ps.items():
            real = S.load_strict(p)
            self.assertEqual((real["batch"], real["pass"], real["fails"], real["parity"]["compared"], real["parity"]["mismatches"]),
                             ({"FIX-WD-5": 64, "TNF-MART-5": 100}[pr], True, [], 30, 0))
            fake = self.res(pr, real["batch"])
            for k in ("input_sha256", "capsule_b_sha256", "serial_ref_sha256", "tool_sha256"):
                real[k] = fake[k]
            real.update(self.e40_fields())   # the r0 receipts predate the E40 validation-tool / release-negative fields
            self.b.put("P4", pr + ".json", real)
        self.b.receipts()
        self.verdict("PASS", "P4")
        real = S.load_strict(self.b.p("P4", "TNF-MART-5.json"))
        real["parity"]["anchors"]["variant_b"]["mismatches"] = 1   # one real anchor flipped -> FAIL
        self.b.put("P4", "TNF-MART-5.json", real)
        self.b.receipts()
        self.verdict("FAIL", "P4", "parity anchor variant_b")

    @staticmethod
    def append(path):
        with open(path, "a") as f:
            f.write("x")

    def test_builtin_missing_malformed_and_unbound_evidence_fail(self):
        cases = [
            (lambda: os.remove(self.b.p("P4", "driver.json")), "driver binary record"),
            (lambda: self.b.put("P4", "driver.json", {"name": "bench_speed", "source": "build", "sha256": "7a" * 32}), "driver binary record"),
            (lambda: os.remove(self.b.p("P4", "TNF-MART-5.json")), "TNF-MART-5: no result"),
            (lambda: self.b.text("P4", "FIX-WD-5.json", '{"pass": true, "x": NaN}\n'), "FIX-WD-5.json"),
            (lambda: self.b.text("P4", "FIX-WD-5.json", '{"pass": true, "pass": false}\n'), "FIX-WD-5.json"),
            (lambda: self.b.text("P4", "FIX-WD-5.json", '[{"pass": true}]\n'), "FIX-WD-5.json: not an object (list)"),
            (lambda: self.b.text("P4", "FIX-WD-5.json", '[]\n'), "FIX-WD-5.json: not an object (list)"),
            (lambda: self.b.text("P4", "FIX-WD-5.json", '"pass"\n'), "FIX-WD-5.json: not an object (str)"),
            (lambda: self.b.text("P4", "driver.json", '{"name": "batch_fp_tool", "sha256": 1e309}\n'), "driver binary record"),
            (lambda: self.b.put("P4", "driver.json", {"name": "batch_fp_tool", "source": "build", "sha256": "7a" * 32}), "driver binary record"),
            (lambda: os.remove(self.b.p("P4", "release_driver.json")), "release-negative driver record"),
            (lambda: self.b.put("P4", "release_driver.json", {"name": "batch_fp_tool", "source": "build", "sha256": "7a" * 32}),
             "release-negative driver record"),
            (lambda: self.b.put("P4", "release_driver.json", {"name": "batch_fp_tool_val", "source": "build", "sha256": "5b" * 32}),
             "release-negative driver record"),
            (lambda: self.append(os.path.join(self.b.kit, "inverse_profiles", "FIX-WD-5", "capsule.swgc")), "kit inverse profile invalid"),
            (lambda: os.remove(os.path.join(self.b.kit, "inverse_profiles", "TNF-MART-5", "serial_ref.json")), "kit inverse profile invalid"),
        ]
        for fn, want in cases:
            self.fresh()
            self.builtin()
            fn()
            self.b.receipts()   # never raises on malformed evidence
            self.verdict("FAIL", "P4", want)

    def test_legacy_result_under_builtin_kit_and_mode_order(self):
        self.builtin()
        self.b.put("P4", "FIX-WD-5.json", self.b.inv("FIX-WD-5", 64))    # a legacy-launcher shaped result
        self.b.receipts()
        self.verdict("FAIL", "P4", "built-in runner expected")
        self.assertEqual(S.p4_mode(self.b.kit), "builtin")
        legacy = os.path.join(self.b.kit, "inverse")
        with open(legacy, "w") as f:
            f.write("#!/bin/sh\n")
        os.chmod(legacy, 0o755)
        self.assertEqual(S.p4_mode(self.b.kit), "legacy")
        self.assertTrue(S.kit_manifest(self.b.kit, COMMIT, self.b.m)["readiness"]["P4"].startswith("ready (legacy"))
        self.b.receipts()
        self.verdict("FAIL", "P4", "cp2_p4_runner result but the kit's P4 mode is 'legacy'")
        os.remove(legacy)
        shutil.rmtree(os.path.join(self.b.kit, "inverse_profiles"))
        self.assertEqual(S.p4_mode(self.b.kit), "none")
        self.assertTrue(S.kit_manifest(self.b.kit, COMMIT, self.b.m)["readiness"]["P4"].startswith("blocked"))

    def test_profile_check_probes(self):
        self.builtin()
        pd = os.path.join(self.b.kit, "inverse_profiles", "FIX-WD-5")
        rp = os.path.join(pd, "serial_ref.json")
        good = S.load_strict(rp)
        self.assertEqual(S.p4_profile_check(self.b.kit, "FIX-WD-5", self.b.m)[0], True)
        self.assertEqual(S.p4_profile_check(self.b.kit, "TNF-LASA-5", self.b.m)[0], False)
        muts = [
            (lambda r: r["base"].update(iterations=True), "anchor counts"),
            (lambda r: r["base"].update(iterations=6.0), "anchor counts"),
            (lambda r: r.update(mxc=True), "mxc"),
            (lambda r: r.update(serial_exe_sha256="00" * 32), "serial_exe_sha256"),
            (lambda r: r.update(input_sha256=r["capsule_b_sha256"]), "input_sha256"),
            (lambda r: r.update(roi_fields=r["roi_fields"] + ["Ssurf"]), "roi_fields"),
            (lambda r: r.update(bnaut=True), "bnaut"),
            (lambda r: r["variant_b"].update(accuracy=r["variant_b"]["accuracy"][:-1]), "accuracy"),
            (lambda r: r["variant_b"].update(ac2_sha256=r["base"]["ac2_sha256"]), "not distinct"),
            (lambda r: r["base"]["roi_field_sha256"].pop("Qb"), "ROI field digests"),
            (lambda r: r["base"].update(case="fix_v1"), "case"),
            (lambda r: r.update(schema="swg-cp2-p4-ref/0"), "schema"),
        ]
        for fn, want in muts:
            r = S.loads_strict(json.dumps(good))
            fn(r)
            S.write_atomic(rp, r)
            ok, why = S.p4_profile_check(self.b.kit, "FIX-WD-5", self.b.m)
            self.assertFalse(ok, want)
            self.assertIn(want, why)
        for raw in ('{"schema": "swg-cp2-p4-ref/1", "x": NaN}', '{"a": 1, "a": 2}', "[1]"):
            with open(rp, "w") as f:
                f.write(raw)
            self.assertFalse(S.p4_profile_check(self.b.kit, "FIX-WD-5", self.b.m)[0], raw)
        S.write_atomic(rp, good)
        r = scorer("p4-check", self.b.kit, "FIX-WD-5")
        self.assertEqual(r.returncode, 0, r.stderr)
        os.remove(os.path.join(pd, "capsule_b.swgc"))
        self.assertEqual(scorer("p4-check", self.b.kit, "FIX-WD-5").returncode, 1)

    def test_dry_run_reports_builtin_p4(self):
        self.builtin()
        out = "/tmp/swg_cp2_p4dry_%d" % os.getpid()
        r = subprocess.run(["bash", RUNNER, "--dry-run", "--kit", self.b.kit, "--out", out, "--stages", "P4"],
                           capture_output=True, text=True, timeout=120, env=dict(os.environ, CP2_P4_HOST_RAM_BYTES="4000000000"))
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("P4 mode builtin", r.stdout)
        for pr, b in (("FIX-WD-5", 64), ("TNF-MART-5", 100)):
            self.assertIn("KIT present inverse_profiles/%s (valid: B=%d)" % (pr, b), r.stdout)
            self.assertIn("P4 RUN %s B=%d" % (pr, b), r.stdout)
        self.assertIn("--host-ram-cap 4000000000", r.stdout)
        # E40 / R2: sm_120 P4 solves on the validation tool under SWG_ADMIT=implemented, release tool = negative probe
        run = [ln for ln in r.stdout.splitlines() if ln.startswith("P4 RUN FIX-WD-5")][0]
        for tok in ("SWG_ADMIT=implemented SWG_FALLBACK=none SWG_BACKEND=cuda", "--tool <batch_fp_tool_val> --tool-kind val",
                    "--release-tool <batch_fp_tool>"):
            self.assertIn(tok, run)
        self.assertFalse(os.path.exists(out))
        os.remove(os.path.join(self.b.kit, "inverse_profiles", "TNF-MART-5", "capsule.swgc"))
        r = subprocess.run(["bash", RUNNER, "--dry-run", "--kit", self.b.kit, "--out", out, "--stages", "P4"], capture_output=True, text=True, timeout=120)
        self.assertIn("KIT MISSING inverse_profiles/TNF-MART-5", r.stdout)


class TestP4BuiltinRunnerEndToEnd(TestRunnerEndToEndFakeTools):
    """scripts/cp2_sm120.sh P4 for real through the built-in branch: kit inverse_profiles + kit/bin/batch_fp_tool (the
    plan-interpreting fake), no legacy launcher; a profile that fails its staged check is receipted blocked."""

    def test_p2_to_p5_resume_and_blocked(self):
        pass   # covered by the parent class

    def test_busy_or_wrong_card_refused(self):
        pass   # covered by the parent class

    def test_builtin_p4_pass_and_blocked(self):
        if any(os.path.exists(os.path.join(ROOT, "build", "cuda", x)) for x in ("batch_fp_tool", "batch_fp_tool_val")):
            self.skipTest("a local build/cuda/batch_fp_tool[_val] exists: P4 would drive the real binary, not the fake")
        os.remove(os.path.join(self.kit, "inverse"))
        m, _ = S.load_manifest(MANIFEST)
        for pr in ("FIX-WD-5", "TNF-MART-5"):
            stage_fake_profile(self.kit, pr, m)
        write_fake_tool(os.path.join(self.kit, "bin", "batch_fp_tool"))
        write_fake_tool(os.path.join(self.kit, "bin", "batch_fp_tool_val"))
        # the fake release tool refuses like the real one on sm_120 (R2); SWG_ADMIT must reach only through the stage's env
        self.env = dict(self.env, FAKE_RELEASE_REFUSE="1")
        self.env.pop("SWG_ADMIT", None)
        r = subprocess.run(["bash", RUNNER, "--kit", self.kit, "--out", self.out, "--stages", "P4"], env=self.env, capture_output=True,
                           text=True, timeout=600)
        self.assertEqual(r.returncode, 3, r.stdout + r.stderr + open(os.path.join(self.out, "summary.json")).read()[:3000])   # P0-P3/P5 not run -> INCOMPLETE overall
        summ = S.load_strict(os.path.join(self.out, "summary.json"))
        self.assertEqual(summ["stages"]["P4"]["verdict"], "PASS", summ["stages"]["P4"])
        rc = S.load_strict(os.path.join(self.out, "receipts", "P4.json"))
        self.assertEqual(rc["results"]["mode"], "builtin")
        self.assertEqual(rc["results"]["driver_bin"]["source"], "kit")
        self.assertEqual((rc["results"]["driver_bin"]["name"], rc["results"]["release_driver_bin"]["name"]), ("batch_fp_tool_val", "batch_fp_tool"))
        for pr in ("FIX-WD-5", "TNF-MART-5"):
            x = rc["results"][pr]
            self.assertEqual((x["tool_kind"], x["swg_admit"], x["release_negative"]["refused"], x["host_bytes_source"]),
                             ("val", "implemented", True, "tool"))
        self.assertEqual([c["name"] for c in rc["commands"]], ["FIX-WD-5", "TNF-MART-5"])
        self.assertFalse([n for n in os.listdir(os.path.join(self.out, "P4")) if n.endswith(".work")])
        shutil.rmtree(self.out)
        os.remove(os.path.join(self.kit, "inverse_profiles", "TNF-MART-5", "capsule_b.swgc"))
        r = subprocess.run(["bash", RUNNER, "--kit", self.kit, "--out", self.out, "--stages", "P4"], env=self.env, capture_output=True,
                           text=True, timeout=600)
        summ = S.load_strict(os.path.join(self.out, "summary.json"))
        self.assertEqual(summ["stages"]["P4"]["verdict"], "INCOMPLETE")
        self.assertIn("inverse_profiles/TNF-MART-5 invalid", json.dumps(summ["stages"]["P4"]))


if __name__ == "__main__":
    unittest.main(verbosity=1)
