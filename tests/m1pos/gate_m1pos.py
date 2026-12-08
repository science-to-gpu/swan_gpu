#!/usr/bin/env python3
"""Pre-registered gate of lane m1b-m1pos-integrate (M1-POS + M1-POS+ Integration Sprint).

Hardened against ALL Pass-1..4 critic findings:
  - loads_strict: rejects NaN/Infinity/-Infinity, float overflow (1e309), and duplicate JSON keys at any depth.
  - Run-scoped GPU evidence: clears rc/log/script/outputs BEFORE gpu_run.sh, verifies cryptographic run token
    and wrapper_rc == 0 on EVERY GPU job; self-tested with simulated rc=124 stale-file injection.
  - Strict mutant scoring: counts KILLED ONLY on wrapper_rc == 0, child_rc == 1, finish_ok == True, and
    verified physics mismatch (diffs > 0 or nonfinite > 0); self-tested rejecting rc=0/2/124/139/signal/empty/non-finite/dup-keys.
  - Resume safety: .done.json written with explicit pass flag and honored ONLY when loads_strict succeeds,
    commit matches, and pass is True; self-tested.
  - Disk discipline: case-by-case generate -> verify -> delete of large .swgsp and run dirs; deletes temporary
    capsules after timings so <out> retains <= 50 MB (gate.json, timing_m1pos.json, small JSONs, logs).
"""
import argparse
import hashlib
import json
import math
import mmap
import os
import re
import shlex
import shutil
import struct
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tools"))
from swgcmp import loaders as swg_loaders  # noqa: E402  (repository readers: MAT5, VTK, hotfile, table, spectral)
from swgcmp.deck import case_deck  # noqa: E402
import numpy as np  # noqa: E402  (toolchain numpy, required by the repository readers anyway)

LANE = "m1b-m1pos-integrate"
SERIAL_SHA_PIN = "bbd80445984023a905c26d6f2c684ad087bd3afe2ff33cab4f0aeef397c7302f"
SWAN_TAR_PIN = "325c229f3dde0b812db4ec9ae6fa1cd4086d2109562c389576590ce8f94b26bb"
R1_LIMIT_BYTES = int(7.2 * 1024 * 1024 * 1024)  # 7.2 GiB / 7.2 GB (check against 7.2e9 B strict!)
R1_LIMIT_GB_BYTES = 7_200_000_000

SP_ENV = {
    "SWG_SP_FILE": "sp.swgsp",
    "SWG_SP_SWEEPSTATE": "all",
    "SWG_SP_ITERSTATE": "all",
    "SWG_SP_VISIT": "all",
    "SWG_SP_PT_ITERS": "none",
}

# ---- Expected-check census (critic m1b-m1pos §3.6): the gate passes only when EXACTLY these checks ran and passed.
_V2_HAR = ["levels", "graph", "coop", "queue", "queue_warp", "resync", "canary3", "b8", "b65_sparse"]
_V2_CAN = ["levels", "graph", "coop", "queue", "resync", "canary3"]
EXPECTED_CASE_CHECKS = {
    "haringvliet01": (
        ["haringvliet01.fixture.inst_reproduces_serial", "haringvliet01.capsule.generated"]
        + ["haringvliet01.v2.cpu." + t for t in ("levels", "resync", "serial", "shuffled_canary3", "topo")]
        + ["haringvliet01.v2.asan.levels", "haringvliet01.v2.asan.shuffled_canary3"]
        + ["haringvliet01.mutant.cpu.%s.killed" % m for m in ("sbot", "surf", "qb", "precor", "snl2", "dcta", "nolim", "bsbt")]
        + ["gpu.haringvliet01_v2_v3.wrapper_rc0_all_children_recorded"]
        + ["haringvliet01.v2.cuda." + t for t in _V2_HAR] + ["haringvliet01.v2.cuda.prod_diagnostic"]
        + ["haringvliet01.mutant.gpu.%s.killed" % m for m in ("dcta", "snl2", "precor")]
        + ["haringvliet01.v3.cuda.strict_byte_identical", "haringvliet01.v3.release_default_refuses_gpu_fortran_fallback",
           "haringvliet01.v3.cuda.prod_hosted_clean", "haringvliet01.v3.cuda.prod_hosted_clean.rejects_truncated_hotfile",
           "haringvliet01.v3.cuda.prod_hosted_clean.rejects_staged_input_only_diff",
           "haringvliet01.v3.cuda.prod_hosted_clean.rejects_malformed_mat5",
           "haringvliet01.v3.cuda.prod_hosted_clean.rejects_malformed_vts",
           "haringvliet01.v3.cuda.prod_hosted_clean.rejects_vts_grid_transposed",
           "haringvliet01.v3.cuda.prod_hosted_clean.rejects_mat_complex_flag",
           "haringvliet01.v3.cuda.prod_hosted_clean.rejects_mat_names_swapped",
           "haringvliet01.v3.cuda.prod_hosted_clean.rejects_spectral_afreq_to_rfreq",
           "haringvliet01.v3.cuda.prod_hosted_clean.rejects_hot_version_mutated",
           "haringvliet01.v3.cuda.prod_hosted_clean.rejects_table_unit_mutated",
           "haringvliet01.v3.cuda.prod_hosted_clean.rejects_table_malformed_token",
           "haringvliet01.v3.prod_attest_rejects_strict_run"]),
    "canairy_pair": (
        ["canairy_parent.fixture.inst_reproduces_serial", "canairy_parent.capsule.generated",
         "canairy_parent.v2.cpu.levels", "canairy_parent.v2.cpu.shuffled_canary3",
         "gpu.canairy_parent_v2_v3.wrapper_rc0_all_children_recorded"]
        + ["canairy_parent.v2.cuda." + t for t in _V2_CAN] + ["canairy_parent.v2.cuda.prod_diagnostic"]
        + ["canairy_parent.mutant.gpu.coslat.killed", "canairy_parent.mutant.gpu.dspher.killed",
           "canairy_parent.v3.cuda.strict_byte_identical", "canairy_parent.v3.release_default_refuses_gpu_fortran_fallback",
           "canairy_parent.v3.cuda.prod_hosted_clean", "canairy_parent.v3.cuda.prod_hosted_clean.rejects_truncated_hotfile",
           "canairy_nest.fixture.inst_reproduces_serial", "canairy_nest.capsule.generated",
           "unit.m1pos_strict_real_canairy_nest_in", "unit.m1pos_prod_real_canairy_nest_in", "unit.m1pos_asan_real_canairy_nest_in",
           "canairy_nest.v2.cpu.levels", "canairy_nest.v2.cpu.shuffled_canary3",
           "gpu.canairy_nest_v2_v3.wrapper_rc0_all_children_recorded"]
        + ["canairy_nest.v2.cuda." + t for t in _V2_CAN] + ["canairy_nest.v2.cuda.prod_diagnostic"]
        + ["canairy_nest.v3.cuda.e2e_from_gpu_parent_byte_identical", "canairy_nest.v3.prod_e2e_fed_by_prod_parent",
           "canairy_nest.v3.cuda.prod_e2e_hosted_clean", "canairy_nest.v3.cuda.prod_e2e_hosted_clean.rejects_truncated_hotfile"]),
    "supplementary": [
        "m1b_wind_cap.fixture.inst_reproduces_serial", "m1b_wind_cap.capsule.generated",
        "gpu.m1b_wind_cap_adddis.wrapper_rc0_all_children_recorded",
        "m1b_wind_cap.adddis_strict_prepared_eq_serial_bitwise", "m1b_wind_cap.adddis_prod_prepared_eq_serial_bitwise",
        "m1b_wcap_calm.fixture.inst_reproduces_serial", "m1b_wcap_calm.capsule.generated",
        "m1b_wcap_calm.v2.cpu.q2_canary_clean", "m1b_wcap_calm.q2_wcap_guard_active_control",
        "m1b_nl_triad_lta.fixture.inst_reproduces_serial", "m1b_nl_triad_lta.capsule.generated",
        "m1b_nl_triad_lta.v2.cpu.shuffled", "gpu.m1b_nl_triad_lta.wrapper_rc0_all_children_recorded",
        "m1b_nl_triad_lta.v2.cuda.queue", "m1b_nl_triad_lta.adddis_prod_all8_prepared_eq_serial_bitwise",
        "m1b_nl_triad_lta.mutant.gpu.lta.killed"],
}
EXPECTED_OTHER_CHECKS = [
    "selftest.loads_strict_rejects_nonfinite_and_dupkeys", "selftest.mutant_scoring_rejects_errors_signals_empty_zero",
    "selftest.gpu_wrapper_rc124_refuses_stale_evidence", "selftest.done_resume_requires_pass_commit_nonempty_census",
    "oracle.tarball_pin", "oracle.serial_pinned_sha256", "oracle.inst_built", "build.cpu_asan_and_cuda_zero_warnings",
    "audit.release_dso_sass_mutants_fp64", "audit.val_prod_host_links_prod_dso", "selftest.prod_host_attest_rejects_strict_linked_host",
    "features.yaml_matches_gate_all_implemented", "admit.strict", "admit.prod", "admit.asan",
    "regressions.cpu_units_abi_tmpl_xytst", "gpu.r1_vram_and_nest_unit.wrapper_rc0_all_children_recorded",
    "r1.vram_1M_dcta_36x32_le_7.2GB", "r1.vram_1M_dcta_36x31_le_7.2GB", "regressions.test_nest_unit_cuda",
    "serve.release_strict_admits_all_3_m1pos_decks", "serve.release_prod_refuses_all_3_m1pos_decks",
    "serve.validation_without_opt_in_admits_strict", "serve.override_keys_refused", "serve.load_echoes_effective_capsule_values",
    "serve.name_collision_refused_zero_counter_movement", "serve.extract_before_solve_refused_zero_counter_movement",
    "serve.foreign_plan_solve_refused_zero_counter_movement",
    "serve.cpu.m1pos_parent_load_state_refused_slot_untouched", "serve.cpu.refused_solve_keeps_published_slot",
    "gpu.serve_slot_cuda.wrapper_rc0_all_children_recorded",
    "serve.cuda.m1pos_parent_load_state_refused_slot_untouched", "serve.cuda.refused_solve_keeps_published_slot",
    "selftest.resume_rejects_tampered_real_canairy_checkpoint",
    "gpu.timings_p1_p2_p4.wrapper_rc0_all_children_recorded", "timings.p1_p2_distinct8_p4_warm12x",
    "timings.release_bench_b1_crc_eq_lockstep_strict_and_prod", "timings.p4_serve_crc_eq_lockstep_and_release_cuda_refuses",
    "mutants.all_14_killed", "git.tree_clean_no_skips",
]
EXPECTED_CASE_MUTANTS = {
    "haringvliet01": (["haringvliet01.cpu." + m for m in ("sbot", "surf", "qb", "precor", "snl2", "dcta", "nolim", "bsbt")]
                      + ["haringvliet01.gpu." + m for m in ("dcta", "snl2", "precor")]),
    "canairy_pair": ["canairy_parent.gpu.coslat", "canairy_parent.gpu.dspher"],
    "supplementary": ["m1b_nl_triad_lta.gpu.lta"],
}
EXPECTED_MUTANTS = 14


def expected_all_checks():
    out = list(EXPECTED_OTHER_CHECKS)
    for v in EXPECTED_CASE_CHECKS.values():
        out.extend(v)
    return out


def _strict_float(s):
    v = float(s)
    if not math.isfinite(v):
        raise ValueError(f"non-finite float literal in JSON: {s!r}")
    return v


def _strict_constant(s):
    raise ValueError(f"disallowed JSON constant: {s!r}")


def _no_dup_keys(pairs):
    d = {}
    for k, v in pairs:
        if k in d:
            raise ValueError(f"duplicate JSON key: {k!r}")
        d[k] = v
    return d


def loads_strict(text):
    return json.loads(text, parse_float=_strict_float, parse_constant=_strict_constant, object_pairs_hook=_no_dup_keys)


def load_strict_file(path):
    try:
        with open(path, "r", encoding="utf-8") as f:
            txt = f.read()
        if not txt.strip():
            return None, "empty JSON file"
        return loads_strict(txt), ""
    except (OSError, ValueError) as ex:
        return None, str(ex)


def score_mutant_result(wrapper_rc, child_rc, data):
    """Strict mutant kill criterion: wrapper_rc==0 AND child_rc==1 AND finish_ok AND verified physics mismatch."""
    if wrapper_rc != 0 or child_rc != 1 or not isinstance(data, dict):
        return False
    if data.get("finish_ok") is not True:
        return False
    diffs = (
        int(data.get("sweep_ac2_diffs", 0) or 0)
        + int(data.get("sweep_compda_diffs", 0) or 0)
        + int(data.get("final_ac2_diffs", 0) or 0)
        + int(data.get("final_compda_diffs", 0) or 0)
        + int(data.get("iter_conv_diffs", 0) or 0)
    )
    nf = int(data.get("nonfinite", 0) or 0)
    return diffs > 0 or nf > 0


def sh(cmd, env=None, timeout=3600, cwd=None):
    e = dict(os.environ)
    if env:
        e.update(env)
    try:
        p = subprocess.run(cmd, env=e, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           timeout=timeout, text=True, errors="replace")
        return p.returncode, p.stdout
    except subprocess.TimeoutExpired as x:
        out = x.stdout.decode("utf-8", "replace") if isinstance(x.stdout, bytes) else (x.stdout or "")
        return 124, out + "\n[timeout]"


def shq(s):
    return shlex.quote(str(s))


def tail(s, n=600):
    return s[-n:] if s else ""


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def rm_tree_exact(path):
    if os.path.lexists(path):
        if os.path.isdir(path) and not os.path.islink(path):
            shutil.rmtree(path)
        else:
            os.remove(path)


class Gate:
    def __init__(self, root, out):
        self.root = os.path.abspath(root)
        self.out = os.path.abspath(out)
        self.cpus = os.environ["SWG_CPUS"]
        self.tcpu = os.environ.get("SWG_CPUS_TIMING", self.cpus.split(",")[0])
        self.nthreads = str(len(self.cpus.split(",")))
        self.label = LANE
        self.checks = []
        self.mutants = {}
        self.serial_wall = {}
        self.commit = ""
        self.dirty = True
        for sub in ("json", "gpu", "logs"):
            os.makedirs(self.w(sub), exist_ok=True)

    def w(self, *p):
        return os.path.join(self.out, *p)

    def p(self, *p):
        return os.path.join(self.root, *p)

    def pin(self, cpus=None):
        return ["nice", "-n", "19", "taskset", "-c", cpus or self.cpus]

    def check(self, name, ok, ev):
        self.checks.append({"name": name, "pass": bool(ok), "evidence": ev})
        print("[gate] %-60s %s" % (name, "ok" if ok else "FAIL"), flush=True)
        return bool(ok)

    def gpu(self, name, lines, timeout, outputs=(), wrapper=None, record=True):
        """One GPU lock acquisition with run-scoped evidence clearing and cryptographic token verification."""
        path = self.w("gpu", name + ".sh")
        rcf = self.w("gpu", name + ".rc")
        logp = [self.w("gpu", "%s.%03d.log" % (name, i)) for i in range(len(lines))]
        pat = re.compile(re.escape(name) + r"\.\d{3}\.log")
        stale = [rcf, path] + logp + [self.w("gpu", n) for n in os.listdir(self.w("gpu")) if pat.fullmatch(n)] + list(outputs)
        for sp in stale:
            if os.path.lexists(sp):
                os.remove(sp)
        token = "%s.%d.%s" % (name, os.getpid(), os.urandom(8).hex())
        with open(path, "w", encoding="utf-8") as f:
            f.write("#!/usr/bin/env bash\nset -u\n")
            for i, ln in enumerate(lines):
                f.write("%s > %s 2>&1; echo \"%s %d $?\" >> %s\n" % (ln, shq(logp[i]), token, i, shq(rcf)))
        wrap = wrapper or self.p("scripts", "gpu_run.sh")
        rc, o = sh([wrap, "--label", self.label, "--timeout", str(timeout), "--wait", "7200", "--", "bash", path],
                   timeout=timeout + 7300, cwd=self.root)
        rcs = {}
        if rc == 0 and os.path.exists(rcf):
            with open(rcf, "r", encoding="utf-8") as f:
                for ln in f:
                    x = ln.split()
                    if len(x) == 3 and x[0] == token and x[1].isdigit() and int(x[1]) not in rcs:
                        rcs[int(x[1])] = int(x[2])
        logs = [open(lp, errors="replace").read() if os.path.exists(lp) else "" for lp in logp]
        child = [rcs.get(i, -1) if rc == 0 else -1 for i in range(len(lines))]
        if record:
            self.check("gpu.%s.wrapper_rc0_all_children_recorded" % name,
                       rc == 0 and len(rcs) == len(lines),
                       {"wrapper_rc": rc, "recorded": len(rcs), "lines": len(lines),
                        "wrapper_tail": tail(o, 300) if rc else ""})
        return rc, child, logs, o


def run_selftest(g):
    """Fail-first checks of loads_strict, strict mutant scoring, run-scoped GPU wrapper, and .done resume."""
    bad_json = ['{"a": NaN}', '{"a": Infinity}', '{"a": -Infinity}', '{"a": 1e309}',
                '{"a": 1, "a": 2}', '{"x": {"k": 1, "k": 2}}', '']
    strict_ok = True
    for s in bad_json:
        try:
            loads_strict(s)
            strict_ok = False
        except ValueError:
            pass
    try:
        v = loads_strict('{"ok": true, "n": 42, "x": 1.25}')
        strict_ok = strict_ok and v == {"ok": True, "n": 42, "x": 1.25}
    except ValueError:
        strict_ok = False
    g.check("selftest.loads_strict_rejects_nonfinite_and_dupkeys", strict_ok, {"cases": len(bad_json)})

    good_mut = {"finish_ok": True, "sweep_ac2_diffs": 10, "nonfinite": 0}
    good_nf = {"finish_ok": True, "sweep_ac2_diffs": 0, "nonfinite": 3}
    zero_mut = {"finish_ok": True, "sweep_ac2_diffs": 0, "sweep_compda_diffs": 0, "final_ac2_diffs": 0,
                "final_compda_diffs": 0, "iter_conv_diffs": 0, "nonfinite": 0}
    abort_mut = {"finish_ok": False, "sweep_ac2_diffs": 10, "nonfinite": 0}
    mut_ok = (
        score_mutant_result(0, 1, good_mut) is True
        and score_mutant_result(0, 1, good_nf) is True
        and score_mutant_result(124, 1, good_mut) is False
        and score_mutant_result(1, 1, good_mut) is False
        and score_mutant_result(0, 0, good_mut) is False
        and score_mutant_result(0, 2, good_mut) is False
        and score_mutant_result(0, 124, good_mut) is False
        and score_mutant_result(0, 139, good_mut) is False
        and score_mutant_result(0, -11, good_mut) is False
        and score_mutant_result(0, 1, None) is False
        and score_mutant_result(0, 1, zero_mut) is False
        and score_mutant_result(0, 1, abort_mut) is False
    )
    g.check("selftest.mutant_scoring_rejects_errors_signals_empty_zero", mut_ok, {})

    # Stale GPU wrapper timeout test (rc=124)
    stale_out = g.w("gpu", "_selftest_stale.json")
    stale_rc = g.w("gpu", "_selftest_gpu.rc")
    with open(stale_out, "w") as f:
        f.write('{"ok": true}\n')
    with open(stale_rc, "w") as f:
        f.write("oldtoken 0 0\n")
    fake_wrap = g.w("gpu", "_fake_wrap_124.sh")
    with open(fake_wrap, "w") as f:
        f.write("#!/usr/bin/env bash\nexit 124\n")
    os.chmod(fake_wrap, 0o755)
    wrc, crc, _, _ = g.gpu("_selftest_gpu", ["echo hi"], 5, outputs=[stale_out], wrapper=fake_wrap, record=False)
    gpu_st_ok = (wrc == 124 and crc == [-1] and not os.path.exists(stale_out) and not os.path.exists(stale_rc))
    if os.path.exists(fake_wrap):
        os.remove(fake_wrap)
    g.check("selftest.gpu_wrapper_rc124_refuses_stale_evidence", gpu_st_ok, {"wrc": wrc, "crc": crc})

    # .done.json resume guard test
    c1 = [{"name": "a", "pass": True, "evidence": {}}]
    done_ok = (
        can_resume({"commit": "abc", "pass": True, "checks": c1, "mutants": {}}, "abc", ("a",)) is True
        and can_resume({"commit": "abc", "pass": True, "checks": [], "mutants": {}}, "abc") is False
        and can_resume({"commit": "abc", "pass": True, "checks": c1, "mutants": {}}, "abc", ("a", "b")) is False
        and can_resume({"commit": "abc", "pass": True, "checks": c1 + c1, "mutants": {}}, "abc") is False
        and can_resume({"commit": "abc", "pass": True, "checks": [{"name": "a", "pass": False}], "mutants": {}}, "abc") is False
        and can_resume({"commit": "abc", "pass": True, "checks": c1, "mutants": {"m": {"killed": False}}}, "abc") is False
        and can_resume({"commit": "abc", "pass": False, "checks": c1, "mutants": {}}, "abc") is False
        and can_resume({"commit": "xyz", "pass": True, "checks": c1, "mutants": {}}, "abc") is False
        and can_resume(None, "abc") is False
    )
    mk = {"killed": True, "rc": 1, "wrc": 0, "sweep_ac2_diffs": 7}
    cm = [{"name": "a", "pass": True, "evidence": {}}, {"name": "c.mutant.gpu.m.killed", "pass": True, "evidence": mk}]
    rm = lambda m, ev=None: {"commit": "abc", "pass": True, "mutants": {"c.gpu.m": m},
                             "checks": [cm[0], {"name": cm[1]["name"], "pass": True, "evidence": m if ev is None else ev}]}
    done_ok = (done_ok
               and can_resume(rm(mk), "abc", ("a",), ("c.gpu.m",)) is True
               and can_resume(rm(dict(mk, rc=124)), "abc", ("a",), ("c.gpu.m",)) is False
               and can_resume(rm(dict(mk, wrc=1)), "abc", ("a",), ("c.gpu.m",)) is False
               and can_resume(rm(dict(mk, sweep_ac2_diffs=0)), "abc", ("a",), ("c.gpu.m",)) is False
               and can_resume(rm(mk, ev=dict(mk, rc=2)), "abc", ("a",), ("c.gpu.m",)) is False
               and can_resume(rm(mk), "abc", ("a",), ("c.gpu.m", "c.gpu.x")) is False
               and can_resume(rm(mk), "abc", ("a",)) is False)
    g.check("selftest.done_resume_requires_pass_commit_nonempty_census", done_ok, {})
    return strict_ok and mut_ok and gpu_st_ok and done_ok


def mutant_record_ok(key, m, checks_by_name):
    """Critic m1b-m1pos Pass 2 §3.6: never trust a saved killed flag. Re-verify the strict kill predicate on the saved
    evidence (wrapper rc 0, child rc exactly 1 — never 124/timeout/signal —, a non-zero mismatch or non-finite count)
    and that the step's own passing check '<case>.mutant.<be>.<m>.killed' carries exactly this record."""
    parts = key.split(".")
    if len(parts) != 3 or parts[1] not in ("cpu", "gpu") or not isinstance(m, dict):
        return False
    c = checks_by_name.get("%s.mutant.%s.%s.killed" % tuple(parts))
    if not (isinstance(c, dict) and c.get("pass") is True and c.get("evidence") == m):
        return False
    isint = lambda v: isinstance(v, int) and not isinstance(v, bool)
    wrc = m.get("wrc", 0 if parts[1] == "cpu" else None)  # cpu mutants run without the GPU wrapper
    diffs, nf = m.get("sweep_ac2_diffs"), m.get("nonfinite", 0)
    return (m.get("killed") is True and isint(m.get("rc")) and m["rc"] == 1 and isint(wrc) and wrc == 0
            and isint(diffs) and isint(nf) and diffs >= 0 and nf >= 0 and (diffs > 0 or nf > 0))


def can_resume(rec, commit, expected=(), expected_mutants=()):
    """Honour a .done record only when it is for this commit, passed, holds a NON-EMPTY list of passing checks
    with unique names, every expected check name of the step (census) is present, and its mutants are EXACTLY the
    expected ones, each re-verified against its saved evidence and check (mutant_record_ok)."""
    if not (isinstance(rec, dict) and rec.get("commit") == commit and rec.get("pass") is True
            and isinstance(rec.get("checks"), list) and isinstance(rec.get("mutants"), dict)):
        return False
    checks = rec["checks"]
    if not checks or not all(isinstance(c, dict) and c.get("pass") is True and isinstance(c.get("name"), str) for c in checks):
        return False
    names = [c["name"] for c in checks]
    if len(set(names)) != len(names):
        return False
    if set(rec["mutants"]) != set(expected_mutants):
        return False
    by_name = {c["name"]: c for c in checks}
    if not all(mutant_record_ok(k, v, by_name) for k, v in rec["mutants"].items()):
        return False
    return set(expected) <= set(names)



# ---- A1 (critic m1b-m1pos): the prod hosted legs must really load the prod DSO and run fp_profile=prod ----
def read_fingerprint(path):
    fp = {}
    if os.path.exists(path):
        for ln in open(path, encoding="utf-8", errors="replace"):
            if ":" in ln:
                k, v = ln.split(":", 1)
                fp[k.strip()] = v.strip()
    return fp


def prod_host_attest(root, exe):
    """DT_NEEDED + ldd + sha256 attestation that `exe` loads build/cuda/val/libswg_host_prod.so (never the strict DSO)."""
    prod_lib = os.path.join(root, "build", "cuda", "val", "libswg_host_prod.so")
    strict_lib = os.path.join(root, "build", "cuda", "val", "libswg_host.so")
    strict_exe = os.path.join(root, "build", "cuda", "val", "host", "swangpu")
    ev = {"exe": exe}
    if not (os.path.exists(exe) and os.path.exists(prod_lib) and os.path.exists(strict_lib)):
        ev["error"] = "missing exe or validation DSO"
        return False, ev
    _, o = sh(["readelf", "-d", exe], timeout=60)
    ev["needed_swg"] = re.findall(r"Shared library: \[(libswg_host[^\]]*)\]", o)
    _, o2 = sh(["ldd", exe], timeout=60)
    m = re.search(r"^\s*libswg_host_prod\.so => (\S+)", o2, re.M)
    ev["ldd_prod"] = os.path.realpath(m.group(1)) if m else None
    ev["ldd_strict_loaded"] = re.search(r"^\s*libswg_host\.so => ", o2, re.M) is not None
    fp = read_fingerprint(exe + ".fingerprint")
    ev["sha_prod_lib"] = sha256(prod_lib)
    ev["sha_strict_lib"] = sha256(strict_lib)
    ev["sha_exe"] = sha256(exe)
    ev["sha_strict_exe"] = sha256(strict_exe) if os.path.exists(strict_exe) else None
    ev["fingerprint_lib_sha"] = fp.get("libswg_host_sha256")
    ev["fingerprint_exe_sha"] = fp.get("exe_sha256")
    ev["fingerprint_linked_lib"] = fp.get("linked_lib")
    ok = (ev["needed_swg"] == ["libswg_host_prod.so"] and ev["ldd_prod"] == os.path.realpath(prod_lib)
          and not ev["ldd_strict_loaded"] and ev["sha_prod_lib"] != ev["sha_strict_lib"]
          and ev["fingerprint_lib_sha"] == ev["sha_prod_lib"] and ev["fingerprint_exe_sha"] == ev["sha_exe"]
          and ev["fingerprint_linked_lib"] == "libswg_host_prod.so" and ev["sha_exe"] != ev["sha_strict_exe"])
    return ok, ev


def prod_run_attest(run_dir):
    """swg_run.jsonl must witness fp_profile=prod in the run record AND in every dispatch, all on cuda, validation binary."""
    rr = os.path.join(run_dir, "swg_run.jsonl")
    ev = {"run_record": os.path.exists(rr)}
    try:
        recs = [loads_strict(ln) for ln in open(rr) if ln.strip()] if os.path.exists(rr) else []
    except ValueError as ex:
        ev["error"] = str(ex)
        return False, ev
    runs = [r for r in recs if r.get("type") == "run"]
    disp = [r for r in recs if r.get("type") == "dispatch"]
    ev["run_fp_profile"] = [r.get("fp_profile") for r in runs]
    ev["dispatch_fp_profile"] = [r.get("fp_profile") for r in disp]
    ev["backends"] = [r.get("backend") for r in disp]
    ev["binary"] = [r.get("binary") for r in disp]
    ev["solve_fp_profile"] = [(r.get("solve") or {}).get("fp_profile") for r in disp]
    ev["iterations"] = [(r.get("solve") or {}).get("iterations") for r in disp]
    cnts = [(r.get("solve") or {}).get("counters") or {} for r in disp]
    ev["emax_negzero"] = [c.get("emax_negzero") for c in cnts]
    ev["non_finite"] = [c.get("non_finite") for c in cnts]
    ev["norm_end"] = os.path.exists(os.path.join(run_dir, "norm_end"))
    ok = (ev["norm_end"] and ev["run_fp_profile"] == ["prod"] and len(disp) == 1
          and ev["dispatch_fp_profile"] == ["prod"] and ev["solve_fp_profile"] == ["prod"]
          and ev["backends"] == ["cuda"] and ev["binary"] == ["validation"] and ev["non_finite"] == [0])
    return ok, ev


def _fortran_records(path):
    """Record-length sequence of a Fortran unformatted sequential file (4-byte markers, head == tail, exact end)."""
    lens = []
    if os.path.getsize(path) == 0:
        return lens
    with open(path, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as d:
        off, n = 0, len(d)
        while off < n:
            if off + 4 > n:
                return None
            ln = struct.unpack_from("<i", d, off)[0]
            end = off + 4 + ln
            if ln < 0 or end + 4 > n or struct.unpack_from("<i", d, end)[0] != ln:
                return None
            lens.append(ln)
            off = end + 4
    return lens


_MAT5_SIZE = {1: 1, 2: 1, 3: 2, 4: 2, 5: 4, 6: 4, 7: 4, 9: 8, 12: 8, 13: 8}


def _mat5_matrix(d, off, nb):
    """Fingerprint of one miMATRIX payload d[off:off+nb] (critic m1b-m1pos Pass 4 A1): tagged subelements
    Array Flags (miUINT32/miINT32, 8 bytes; SWAN writes miINT32), Dimensions (miINT32), Array Name (miINT8), then
    exactly ONE numeric data subelement (real) or TWO (real + imaginary) when the complex flag (0x08 of the flags
    byte) is set; every data subelement holds prod(dims) values of its type; the subelements end exactly at nb.
    Returns (14, nb, flags_word, dims, name, n_sub, ((type, nbytes), ...)) or None when inconsistent."""
    end, p, subs = off + nb, off, []
    while p < end:
        if p + 8 > end:
            return None
        t, n = struct.unpack_from("<II", d, p)
        if t >> 16:  # small data element: <= 4 bytes packed in the tag
            n, t = t >> 16, t & 0xFFFF
            if n > 4:
                return None
            subs.append((t, n, bytes(d[p + 4:p + 4 + n]) if len(subs) < 3 else None))
            p += 8
            continue
        q = p + 8 + (n + 7) // 8 * 8
        if q > end:
            return None
        subs.append((t, n, bytes(d[p + 8:p + 8 + n]) if len(subs) < 3 else None))
        p = q
    if p != end or len(subs) < 4:
        return None
    (ft, fn, fb), (dt, dn, db), (nt, _, name) = subs[0], subs[1], subs[2]
    if ft not in (5, 6) or fn != 8 or dt != 5 or dn < 8 or dn % 4 or nt != 1:
        return None
    w0 = struct.unpack_from("<I", fb, 0)[0]
    dims = struct.unpack("<%di" % (dn // 4), db)
    nel = 1
    for x in dims:
        if x < 0:
            return None
        nel *= x
    data = subs[3:]
    if len(data) != (2 if (w0 >> 8) & 0x08 else 1):
        return None  # complex flag without an imaginary subelement, or surplus subelements
    if any(t not in _MAT5_SIZE or n != nel * _MAT5_SIZE[t] for t, n, _ in data):
        return None
    return (14, nb, w0, dims, name, len(subs), tuple((t, n) for t, n, _ in subs))


def _mat5_elements(path):
    """Element sequence of a MAT-file level 5 (128-byte header, 8-byte aligned tagged elements, exact end); every
    miMATRIX element is fingerprinted by _mat5_matrix (flags/class, dims, name, subelement types and sizes).
    None when the file or any matrix is inconsistent."""
    els = []
    if os.path.getsize(path) < 128:
        return None
    with open(path, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as d:
        n = len(d)
        if n < 128 or d[126:128] != b"IM":
            return None
        off = 128
        while off < n:
            if off + 8 > n:
                return None
            ty, nb = struct.unpack_from("<II", d, off)
            if ty >> 16:  # small data element: 4-byte data packed in the tag
                els.append((ty & 0xFFFF, ty >> 16))
                off += 8
                continue
            nxt = off + 8 + (nb + 7) // 8 * 8
            if nxt > n:
                return None
            if ty == 14:
                m = _mat5_matrix(d, off + 8, nb)
                if m is None:
                    return None
                els.append(m)
            else:
                els.append((ty, nb))
            off = nxt
    return els


_TEXT_BYTES = bytes(range(0x20, 0x7F)) + b"\t\n\r"


# Reader fields that are grid / spectral axes (inputs of the run, never computed by the prod kernels): exact bits.
# [M] r4 survey: identical serial vs genuine CUDA prod on Haringvliet, Canairy parent and Canairy nest.
_AXIS_SUFFIXES = (".x", ".y", ".freq", ".dir", ".locations", ".Xp", ".Yp", ".coordinates")


def _meta_key(v):
    """Hashable exact image of a reader meta value (numpy arrays by dtype, shape and bytes; NaN-safe floats)."""
    if isinstance(v, np.ndarray):
        return ("ndarray", v.dtype.str, v.shape, np.ascontiguousarray(v).tobytes())
    if isinstance(v, np.generic):
        v = v.item()
    if isinstance(v, dict):
        return ("dict", tuple(sorted((str(k), _meta_key(x)) for k, x in v.items())))
    if isinstance(v, (list, tuple, set, frozenset)):
        items = sorted(v, key=repr) if isinstance(v, (set, frozenset)) else v
        return (type(v).__name__, tuple(_meta_key(x) for x in items))
    if isinstance(v, float):
        return ("float", struct.pack("<d", v))
    return (type(v).__name__, v)


def _mask_key(m):
    return None if m is None else _meta_key(np.asarray(m, bool))


def _field_problem(k, sf, rf):
    """None when the run field `rf` has the serial field's identity: kind/shape/dtype, FULL meta (units, quantity,
    format, print formats, unit conflicts, spectral frame, hotfile sigma/theta/point maps), fill mask; exact contents
    for every non-floating field (text: VTK structure, spectral/hotfile header; int: index, status, .valid) and for
    grid/spectral axes; floating data only as values, with identical NaN and Inf masks (critic m1b-m1pos Pass 4 A1)."""
    if (sf.kind, tuple(sf.shape), str(sf.dtype)) != (rf.kind, tuple(rf.shape), str(rf.dtype)):
        return "%s: %s vs serial %s" % (k, (rf.kind, tuple(rf.shape), str(rf.dtype)), (sf.kind, tuple(sf.shape), str(sf.dtype)))
    if _meta_key(sf.meta) != _meta_key(rf.meta):
        dif = sorted(x for x in set(sf.meta) | set(rf.meta) if _meta_key(sf.meta.get(x)) != _meta_key(rf.meta.get(x)))
        return "%s: meta %s differs (run %s vs serial %s)" % (k, dif, str({x: rf.meta.get(x) for x in dif})[:160],
                                                           str({x: sf.meta.get(x) for x in dif})[:160])
    if _mask_key(sf.fill) != _mask_key(rf.fill):
        return "%s: fill (exception sentinel) mask differs" % k
    a, b = sf.data(), rf.data()
    if not isinstance(a, np.ndarray) or not isinstance(b, np.ndarray):
        return None if (type(a) is type(b) and a == b) else "%s: exact content differs (%r vs serial %r)" % (k, str(b)[:80], str(a)[:80])
    if a.dtype.kind != "f" or sf.kind not in ("real", "spectrum") or k.endswith(_AXIS_SUFFIXES):
        if a.dtype != b.dtype or a.shape != b.shape or np.ascontiguousarray(a).tobytes() != np.ascontiguousarray(b).tobytes():
            return "%s: exact (structural/axis) content differs" % k
        return None
    for what, fn in (("NaN", np.isnan), ("Inf", np.isinf)):
        if not np.array_equal(fn(a), fn(b)):
            return "%s: %s mask differs (%d vs serial %d)" % (k, what, int(fn(b).sum()), int(fn(a).sum()))
    return None


def _reader_fields(path, case_name):
    deck = case_deck(case_name) if case_name else None
    return swg_loaders.load_file(path, prefix=os.path.basename(path), deck=deck)


def _reader_problem(ser_path, run_path, case_name):
    """Ordered full-field comparison of a delivered output with its serial reference through the repository reader
    (tools/swgcmp/loaders.py: load_mat5 / load_vtk / load_hotfile / load_table / load_swan_spectral). Field ORDER is
    part of the identity (MAT matrix names, table columns, VTK arrays). Returns a problem string or None; raises on
    a file the reader rejects (critic m1b-m1pos Pass 3/4 A1)."""
    try:
        a = _reader_fields(ser_path, case_name)
    except Exception as ex:  # noqa: BLE001  the serial reference itself must parse
        return "serial reference unreadable by repository reader: %s" % str(ex)[:200]
    try:
        b = _reader_fields(run_path, case_name)
    except Exception as ex:  # noqa: BLE001
        return "repository reader rejects run file: %s" % str(ex)[:200]
    if list(a) != list(b):
        return "reader field sequence differs from serial (run %s vs serial %s)" % (list(b)[:6], list(a)[:6])
    probs = [p for p in (_field_problem(k, a[k], b[k]) for k in a) if p]
    if probs:
        return "reader field identity differs from serial (%d fields, e.g. %s)" % (len(probs), "; ".join(probs[:3]))
    return None


_SPC_DATA_KEYS = ("LOCATION", "FACTOR", "NODATA", "ZERO")


def _num_token(t):
    """Finite float of a strictly numeric token (Fortran D exponent allowed), else None."""
    if not swg_loaders.NUM.match(t):
        return None
    try:
        v = float(t.replace("D", "E").replace("d", "e"))
    except ValueError:
        return None
    return v if math.isfinite(v) else None


def _text_token_problem(ser_path, run_path, spectral):
    """Token-level check of a text product (tables .tab/.tbl, SWAN spectral files): same line count; header and
    comment lines (`%`, `$`, and for spectral files every line before the first LOCATION/FACTOR/NODATA/ZERO line:
    version, project, LOCATIONS, AFREQ/RFREQ, NDIR/CDIR, QUANT, units, exception values, time stamp) byte-identical;
    every other line has the same token count, every non-numeric token (keywords) is identical and every numeric
    token of the run is a well-formed finite number where serial has one (rejects `15X3763`, NaN, Inf, `****`)."""
    with open(ser_path, "rb") as f1, open(run_path, "rb") as f2:
        sl, rl = f1.read().decode("latin-1").split("\n"), f2.read().decode("latin-1").split("\n")
    if len(sl) != len(rl):
        return "line count %d != serial %d" % (len(rl), len(sl))
    header = spectral
    for i, (s, r) in enumerate(zip(sl, rl)):
        st, rt = s.split(), r.split()
        if header and st and st[0].upper() in _SPC_DATA_KEYS:
            header = False
        if header or s.startswith("%") or s.lstrip().startswith("$") or r.startswith("%") or r.lstrip().startswith("$"):
            if s != r:
                return "header line %d differs (%r vs serial %r)" % (i + 1, r.strip()[:60], s.strip()[:60])
            continue
        if len(st) != len(rt):
            return "line %d: %d tokens vs serial %d" % (i + 1, len(rt), len(st))
        for j, (x, y) in enumerate(zip(st, rt)):
            nx, ny = _num_token(x), _num_token(y)
            if nx is None and x != y:
                return "line %d token %d: %r vs serial %r" % (i + 1, j + 1, y, x)
            if nx is not None and ny is None:
                return "line %d token %d: malformed or non-finite number %r (serial %r)" % (i + 1, j + 1, y, x)
    return None


def output_structure(ser_dir, run_dir, names, case_name=None, loader_names=()):
    """Critic m1b-m1pos Pass 2 A1: a prod run may change VALUES, never the output STRUCTURE. Every serial output must be
    delivered non-empty; every non-PRINT file has the serial byte size (fixed-width formats); hotfiles (*.hot) have the
    serial Fortran record sequence, MAT files the serial level-5 element sequence, text files the serial line count.
    PRINT (hosted SWG: lines) must be non-empty; cmp_run parses it. Pass 3 A1: every file in `loader_names` (the declared
    data products) must also be read by the repository reader (MAT5 / VTK XML / hotfile / table / spectral) for BOTH the
    serial and the run file. Pass 4 A1: with the same ORDERED field sequence and, per field, kind/shape/dtype, full meta,
    fill mask, exact contents of structural (text/int) fields and axes, identical NaN/Inf masks of floating data
    (_reader_problem); MAT5 matrices with consistent flags/dims/name/data subelements (_mat5_elements); tables and
    spectral files token-checked (_text_token_problem). Returns {name: problem} for invalid files."""
    bad = {}
    for n in names:
        sp, hp = os.path.join(ser_dir, n), os.path.join(run_dir, n)
        if not os.path.isfile(hp):
            bad[n] = "missing"
            continue
        ss, hs = os.path.getsize(sp), os.path.getsize(hp)
        if ss > 0 and hs == 0:
            bad[n] = "empty (serial %d bytes)" % ss
        elif n == "PRINT":
            continue
        elif hs != ss:
            bad[n] = "size %d != serial %d" % (hs, ss)
        elif n.endswith(".mat"):
            a, b = _mat5_elements(sp), _mat5_elements(hp)
            if a is None or b != a:
                bad[n] = "MAT5 element structure differs"
        elif ss > 0:
            a = _fortran_records(sp)
            if a or n.endswith(".hot"):  # Fortran unformatted (always required for hotfiles)
                b = _fortran_records(hp)
                if not a or b != a:
                    bad[n] = "Fortran record structure differs (%s vs serial %s records)" % (
                        None if b is None else len(b), None if a is None else len(a))
                continue
            with open(sp, "rb") as f1, open(hp, "rb") as f2:
                sb, hb = f1.read(), f2.read()
            if not sb.translate(None, _TEXT_BYTES):  # genuine text: same number of lines; binary: size only
                if hb.translate(None, _TEXT_BYTES) or sb.count(b"\n") != hb.count(b"\n"):
                    bad[n] = "text structure differs (non-text bytes or line count)"
    for n in names:  # byte-level structure passed: the repository reader must read both files with one identity
        if n not in loader_names or n in bad:
            continue
        sp, hp = os.path.join(ser_dir, n), os.path.join(run_dir, n)
        why = _reader_problem(sp, hp, case_name)
        if why is None and (n.endswith((".tab", ".tbl")) or swg_loaders.is_swan_spectral(sp)):
            tp = _text_token_problem(sp, hp, swg_loaders.is_swan_spectral(sp))
            why = None if tp is None else "text token structure differs: " + tp
        if why:
            bad[n] = why
    return bad


def case_products(g, case_name):
    """Declared data products and staged inputs of a suite case (tests/cases/<case>/case.json, strict JSON):
    declared = reference.outputs; staged = INPUT (deck copy) + .swg_staged manifest + inputs[] (caseman.py stage)."""
    doc, err = load_strict_file(g.p("tests", "cases", case_name, "case.json"))
    if doc is None:
        return None, None, err or "case.json unreadable"
    try:
        declared = sorted((doc["reference"]["outputs"] or {}).keys())
        staged = sorted({"INPUT", ".swg_staged"} | {e["name"] for e in doc.get("inputs", [])})
    except (KeyError, TypeError, AttributeError) as ex:
        return None, None, "case.json lacks reference.outputs / inputs: %s" % ex
    if not declared or set(declared) & set(staged):
        return None, None, "declared outputs empty or overlapping staged inputs"
    return declared, staged, ""


def prod_cmp_vs_serial(g, ser_dir, run_dir, cj, require_diff, case_name, fed_inputs=None):
    """Per-file comparison of the prod hosted run against serial: every file present, backend witness cuda;
    differences are EXPECTED for prod (recorded); require_diff=True asserts genuine prod differences exist.
    Critic m1b-m1pos Pass 3 A1: the difference witness counts ONLY the case's declared data products
    (case.json reference.outputs), each of which must be delivered and read identically-structured by the repository
    readers; every staged input must be byte-identical to serial (or, for `fed_inputs` {name: source}, to the gated run
    that fed it, e.g. the prod parent's nest boundary) -- a differing staged input is an input-integrity failure."""
    fed_inputs = dict(fed_inputs or {})
    if os.path.lexists(cj):
        os.remove(cj)
    declared, staged, cerr = case_products(g, case_name)
    if declared is None:
        return False, {"case": case_name, "case_json_error": cerr}
    rc, o = sh(g.pin() + ["python3", g.p("tests", "m1a", "cmp_run.py"), ser_dir, run_dir, "--backend", "cuda", "--json", cj],
               timeout=120, cwd=g.root)
    cd, err = load_strict_file(cj)
    if cd is None:
        return False, {"rc": rc, "err": err, "tail": tail(o)}
    files = cd.get("files") or {}
    # value differences are expected for prod; structural problems (missing/extra files, backend witness, dispatch
    # count, PRINT SWG-line count) are not
    diff_pat = re.compile(r"(\S+ differs \(\d+ vs \d+ bytes\)|PRINT differs at line \d+: .*|PRINT differs in length: .*)", re.S)
    other = [p for p in (cd.get("problems") or []) if not diff_pat.fullmatch(p)]
    bad = output_structure(ser_dir, run_dir, sorted(set(files) | set(declared)), case_name, set(declared))
    staged_bad = {}
    for n in staged:
        rp, src = os.path.join(run_dir, n), fed_inputs.get(n) or os.path.join(ser_dir, n)
        if not os.path.isfile(rp):
            staged_bad[n] = "staged input missing"
        elif not os.path.isfile(src):
            staged_bad[n] = "reference for staged input missing (%s)" % ("fed source" if n in fed_inputs else "serial")
        elif sha256(rp) != sha256(src):
            staged_bad[n] = "staged input differs from %s" % ("its fed source" if n in fed_inputs else "serial")
        elif n not in fed_inputs and n in files and files[n] != "identical":
            staged_bad[n] = "cmp_run reports %s" % files[n]
    missing_declared = [k for k in declared if k not in files]
    # only structurally valid delivered DECLARED outputs count toward the prod difference requirement
    declared_different = [k for k in declared if files.get(k) == "DIFFERENT" and k not in bad]
    ndiff = len(declared_different)
    ev = {"files": files, "identical": cd.get("identical"), "different": ndiff, "declared_outputs": declared,
          "declared_different": declared_different, "missing_declared": missing_declared, "staged_inputs": staged,
          "fed_inputs": sorted(fed_inputs), "staged_problems": staged_bad, "non_size_problems": other,
          "structure_problems": bad, "iterations": cd.get("iterations"), "backends": cd.get("backends")}
    ok = (rc in (0, 1) and not other and not bad and not staged_bad and not missing_declared and files
          and all(v in ("identical", "DIFFERENT") for v in files.values()))
    if require_diff:
        ok = ok and ndiff > 0
    return bool(ok), ev


def prod_hosted_eval(g, name, run_ok, ser_dir, run_dir, require_diff, case_name, fed_inputs=None):
    h_ok, h_ev = prod_host_attest(g.root, g.p("build", "cuda", "val_prod", "host", "swangpu"))
    r_ok, r_ev = prod_run_attest(run_dir)
    c_ok, c_ev = prod_cmp_vs_serial(g, ser_dir, run_dir, g.w("json", name + ".cmp.json"), require_diff, case_name, fed_inputs)
    return bool(run_ok and h_ok and r_ok and c_ok), {"host": h_ev, "run": r_ev, "cmp_vs_serial": c_ev}


def _replace_file(path, data):
    """Replace a (possibly hard-linked) file by new bytes without touching the link target."""
    if os.path.lexists(path):
        os.remove(path)
    with open(path, "wb") as f:
        f.write(data)


def _mut_flip_digit(b):
    for i, c in enumerate(b):
        if 0x30 <= c <= 0x39:
            return b[:i] + bytes([0x30 + (c - 0x30 + 1) % 10]) + b[i + 1:], "byte %d: %s -> %s" % (i, chr(c), chr(0x30 + (c - 0x30 + 1) % 10))
    return None, "no digit"


def _mut_mat5_first_dims(b):
    """First matrix of a level-5 MAT file: rows += 1 in its dimensions subelement (same size, same value count)."""
    if len(b) < 176 or b[126:128] != b"IM":
        return None, "not a little-endian MAT5 file"
    t, _ = struct.unpack_from("<II", b, 128)
    ft, fn = struct.unpack_from("<II", b, 136)
    dt, dn = struct.unpack_from("<II", b, 152)
    if t != 14 or ft not in (5, 6) or fn != 8 or dt != 5 or dn != 8:
        return None, "unexpected first matrix layout"
    r, c = struct.unpack_from("<ii", b, 160)
    return b[:160] + struct.pack("<i", r + 1) + b[164:], "first matrix dims %dx%d -> %dx%d" % (r, c, r + 1, c)


def _mut_vtk_close_tag(b):
    k = b.rfind(b"</VTKFile>")
    if k < 0:
        return None, "no </VTKFile>"
    return b[:k] + b"</ZTKFile>" + b[k + 10:], "closing tag </VTKFile> -> </ZTKFile> at byte %d" % k


def _mut_vts_transpose(b):
    """Swap the i and j ranges of WholeExtent and Piece Extent (99 x 89 -> 89 x 99); coordinates and arrays untouched."""
    pat = re.compile(rb'((?:Whole)?Extent=")(\d+) (\d+) (\d+) (\d+) (\d+ \d+)"')
    out, n = pat.subn(lambda m: m.group(1) + m.group(4) + b" " + m.group(5) + b" " + m.group(2) + b" " + m.group(3)
                      + b" " + m.group(6) + b'"', b)
    if n < 2:
        return None, "no WholeExtent + Extent"
    return out, "WholeExtent and Piece Extent i/j ranges exchanged (%d attributes)" % n


def _mat5_name_spans(b):
    """[(name, start, end)] of the Array Name bytes of every top-level matrix of a little-endian MAT5 file."""
    spans, off = [], 128
    while off + 8 <= len(b):
        ty, nb = struct.unpack_from("<II", b, off)
        if ty >> 16 or ty != 14:
            return spans
        p, k = off + 8, 0
        while p < off + 8 + nb and k < 3:
            t, n = struct.unpack_from("<II", b, p)
            if t >> 16:
                if k == 2:
                    spans.append((b[p + 4:p + 4 + (t >> 16)], p + 4, p + 4 + (t >> 16)))
                p += 8
            else:
                if k == 2:
                    spans.append((b[p + 8:p + 8 + n], p + 8, p + 8 + n))
                p += 8 + (n + 7) // 8 * 8
            k += 1
        off += 8 + (nb + 7) // 8 * 8
    return spans


def _mut_mat5_complex(b):
    """Set the complex flag (0x800 of the Array Flags word) of the first matrix without adding an imaginary part."""
    if len(b) < 152 or b[126:128] != b"IM" or struct.unpack_from("<I", b, 128)[0] != 14:
        return None, "not a little-endian MAT5 file"
    ft, fn = struct.unpack_from("<II", b, 136)
    if ft not in (5, 6) or fn != 8:
        return None, "unexpected first matrix layout"
    w0 = struct.unpack_from("<I", b, 144)[0]
    return b[:144] + struct.pack("<I", w0 | 0x800) + b[148:], "first matrix flags 0x%x -> 0x%x" % (w0, w0 | 0x800)


def _mut_mat5_swap_xy(b):
    """Exchange the Xp and Yp matrix names, payloads unchanged."""
    sp = {nm: (s0, e0) for nm, s0, e0 in _mat5_name_spans(b)}
    if b"Xp" not in sp or b"Yp" not in sp:
        return None, "no Xp/Yp matrices"
    out = bytearray(b)
    out[sp[b"Xp"][0]:sp[b"Xp"][1]] = b"Yp"
    out[sp[b"Yp"][0]:sp[b"Yp"][1]] = b"Xp"
    return bytes(out), "Xp and Yp names exchanged"


def _mut_spc_afreq(b):
    k = b.find(b"\nAFREQ")
    if k < 0:
        return None, "no AFREQ"
    return b[:k + 1] + b"RFREQ" + b[k + 6:], "AFREQ -> RFREQ at byte %d" % (k + 1)


def _mut_hot_version(b):
    """Last two characters of the restart version string (first Fortran record) -> XX; record lengths unchanged."""
    if len(b) < 8:
        return None, "short hotfile"
    ln = struct.unpack_from("<i", b, 0)[0]
    rec = b[4:4 + ln]
    v = rec.rstrip()
    if len(v) < 2:
        return None, "no version string"
    nv = v[:-2] + b"XX"
    return b[:4] + nv + rec[len(v):] + b[4 + ln:], "restart version %r -> %r" % (v.decode("latin-1"), nv.decode("latin-1"))


def _table_col(b, col):
    """(lines, column index of `col`, index of the names line) of a SWAN TABLE HEAD file."""
    lines = b.split(b"\n")
    for i, ln in enumerate(lines):
        if ln.startswith(b"%") and col.encode() in ln[1:].split():
            return lines, ln[1:].split().index(col.encode()), i
    return lines, None, None


def _mut_table_unit(b):
    """Unit of the Dist column [m] -> [s]."""
    lines, c, i = _table_col(b, "Dist")
    if c is None or i + 1 >= len(lines):
        return None, "no Dist column"
    us = list(re.finditer(rb"\[[^\]]*\]", lines[i + 1]))
    if c >= len(us) or us[c].group(0) != b"[m]":
        return None, "Dist unit is not [m]"
    u = us[c]
    lines[i + 1] = lines[i + 1][:u.start()] + b"[s]" + lines[i + 1][u.end():]
    return b"\n".join(lines), "Dist unit [m] -> [s]"


def _mut_table_token(b):
    """Decimal point of the first Depth value -> X (15.3763 -> 15X3763)."""
    lines, c, _ = _table_col(b, "Depth")
    if c is None:
        return None, "no Depth column"
    for i, ln in enumerate(lines):
        if ln.startswith(b"%") or not ln.split():
            continue
        toks = list(re.finditer(rb"\S+", ln))
        if c >= len(toks) or b"." not in toks[c].group(0):
            return None, "first Depth value has no decimal point"
        t = toks[c]
        nt = t.group(0).replace(b".", b"X", 1)
        lines[i] = ln[:t.start()] + nt + ln[t.end():]
        return b"\n".join(lines), "first Depth value %s -> %s" % (t.group(0).decode(), nt.decode())
    return None, "no data line"


def _neg_control(g, name, tag, ser_dir, run_dir, require_diff, case_name, fed_inputs, restore, target, mutate):
    """Hard-linked copy of the run; `restore` files replaced by the serial bytes; `target` replaced by mutate(bytes)."""
    neg = run_dir.rstrip("/") + "_neg_" + tag
    rm_tree_exact(neg)
    nok, nev, what = True, {}, "no run dir"
    if os.path.isdir(run_dir) and os.path.isfile(os.path.join(run_dir, target)):
        shutil.copytree(run_dir, neg, copy_function=os.link)
        for n in restore:
            if os.path.isfile(os.path.join(ser_dir, n)):
                with open(os.path.join(ser_dir, n), "rb") as f:
                    _replace_file(os.path.join(neg, n), f.read())
        with open(os.path.join(neg, target), "rb") as f:
            src = f.read()
        mb, what = mutate(src)
        if mb is not None and len(mb) == len(src) and mb != src:
            _replace_file(os.path.join(neg, target), mb)
            nok, nev = prod_hosted_eval(g, name + "_neg_" + tag, True, ser_dir, neg, require_diff, case_name, fed_inputs)
        else:
            nok = True  # mutation not applicable: the control cannot pass
        rm_tree_exact(neg)
        cjn = g.w("json", name + "_neg_" + tag + ".cmp.json")
        if os.path.lexists(cjn):
            os.remove(cjn)
    return nok, (nev.get("cmp_vs_serial") or {}), what


def check_prod_hosted(g, name, run_ok, ser_dir, run_dir, require_diff, case_name, fed_inputs=None):
    """The real check, then the fail-first controls (critic Pass 2/3 A1) on hard-linked copies of the SAME run:
    swg_final.hot truncated to 0 bytes must fail because of that file's structure; with require_diff (Haringvliet)
    also: all declared outputs restored from serial + one digit of a staged input changed, + a MAT5 first-matrix
    dims change (same size and value count), + a VTK closing tag VTKFile -> ZTKFile (same size) must each fail for
    exactly that reason; Pass 4: + VTK i/j extents transposed, + MAT5 complex flag without imaginary part, + MAT5 Xp/Yp
    names exchanged, + spectral AFREQ -> RFREQ, + hotfile version -> ..XX, + table Dist unit [m] -> [s], + table Depth
    15.3763 -> 15X3763 must each fail on exactly that file with zero valid declared output differences."""
    ok, ev = prod_hosted_eval(g, name, run_ok, ser_dir, run_dir, require_diff, case_name, fed_inputs)
    g.check(name, ok, ev)
    neg = run_dir.rstrip("/") + "_neg_emptyhot"
    rm_tree_exact(neg)
    nok, nev, why = True, {}, "no run dir"
    if os.path.isdir(run_dir) and os.path.isfile(os.path.join(run_dir, "swg_final.hot")):
        shutil.copytree(run_dir, neg, copy_function=os.link)
        os.remove(os.path.join(neg, "swg_final.hot"))
        open(os.path.join(neg, "swg_final.hot"), "wb").close()
        nok, nev = prod_hosted_eval(g, name + "_neg_emptyhot", True, ser_dir, neg, require_diff, case_name, fed_inputs)
        why = ((nev.get("cmp_vs_serial") or {}).get("structure_problems") or {}).get("swg_final.hot")
        rm_tree_exact(neg)
        cjn = g.w("json", name + "_neg_emptyhot.cmp.json")
        if os.path.lexists(cjn):
            os.remove(cjn)
    g.check(name + ".rejects_truncated_hotfile", ok and not nok and bool(why) and "empty" in str(why),
            {"neg_pass": nok, "swg_final.hot": why})
    if not require_diff:
        return ok
    declared, staged, _ = case_products(g, case_name)
    declared, staged = declared or [], staged or []
    loc = next((n for n in staged if n.endswith(".loc")), None) or next((n for n in staged if n not in ("INPUT", ".swg_staged")), "")
    mat = next((n for n in declared if n.endswith(".mat")), "")
    vts = next((n for n in declared if n.endswith((".vts", ".vtu"))), "")
    nok, c, what = _neg_control(g, name, "staged_input", ser_dir, run_dir, require_diff, case_name, fed_inputs,
                                declared, loc, _mut_flip_digit)
    g.check(name + ".rejects_staged_input_only_diff",
            ok and bool(loc) and not nok and loc in (c.get("staged_problems") or {}) and c.get("declared_different") == [],
            {"neg_pass": nok, "input": loc, "mutation": what, "staged_problems": c.get("staged_problems"),
             "declared_different": c.get("declared_different")})
    spc = next((n for n in declared if n.endswith(".spc")), "")
    hot = next((n for n in declared if n.endswith(".hot")), "")
    tab = next((n for n in declared if n.endswith(".tab")), "")
    # Pass 3 (malformed_mat5/vts) + Pass 4 A1 single-edit structural controls: each must FAIL on exactly that file
    for tag, tgt, fn in (("malformed_mat5", mat, _mut_mat5_first_dims), ("malformed_vts", vts, _mut_vtk_close_tag),
                         ("vts_grid_transposed", vts, _mut_vts_transpose), ("mat_complex_flag", mat, _mut_mat5_complex),
                         ("mat_names_swapped", mat, _mut_mat5_swap_xy), ("spectral_afreq_to_rfreq", spc, _mut_spc_afreq),
                         ("hot_version_mutated", hot, _mut_hot_version), ("table_unit_mutated", tab, _mut_table_unit),
                         ("table_malformed_token", tab, _mut_table_token)):
        nok, c, what = _neg_control(g, name, tag, ser_dir, run_dir, require_diff, case_name, fed_inputs,
                                    declared, tgt, fn)
        why = (c.get("structure_problems") or {}).get(tgt)
        g.check(name + ".rejects_" + tag, ok and bool(tgt) and not nok and bool(why)
                and c.get("declared_different") == [],
                {"neg_pass": nok, "output": tgt, "mutation": what, tgt or "target": why,
                 "declared_different": c.get("declared_different")})
    return ok


def step_oracle_and_build(g):
    # Verify pristine tarball pin
    tar_path = g.p("external", "dl", "swan4151.tar.gz")
    tar_sha = sha256(tar_path) if os.path.exists(tar_path) else "missing"
    g.check("oracle.tarball_pin", tar_sha == SWAN_TAR_PIN, {"sha256": tar_sha, "expected": SWAN_TAR_PIN})

    # Build serial + inst oracle variants
    for v in ("serial", "inst"):
        exe = g.p("oracle", "build", v, "swan.exe")
        if not os.path.exists(exe):
            rc, o = sh(g.pin() + [g.p("scripts", "build_oracle.sh"), v], timeout=600, cwd=g.root)
            if rc != 0:
                g.check(f"oracle.build.{v}", False, {"rc": rc, "tail": tail(o)})
                return False
        s = sha256(exe)
        if v == "serial":
            g.check("oracle.serial_pinned_sha256", s == SERIAL_SHA_PIN, {"sha256": s, "expected": SERIAL_SHA_PIN})
        else:
            g.check("oracle.inst_built", os.path.exists(exe), {"sha256": s})

    # Build cpu-asan and cuda presets
    ok_all = True
    ev = {}
    for preset, targets in (
        ("cpu-asan", ["m1pos_admit", "m1pos_unit", "m1pos_lockstep", "test_nest_unit", "test_abi"]),
        ("cuda", None),
    ):
        t0 = time.time()
        rc, o = sh(g.pin() + ["cmake", "--preset", preset], timeout=600, cwd=g.root)
        if rc == 0:
            cmd = g.pin() + ["cmake", "--build", "build/" + preset, "-j", g.nthreads]
            if targets:
                cmd += ["--target"] + targets
            rc, o = sh(cmd, timeout=3600, cwd=g.root)
        warn = [
            ln for ln in o.splitlines()
            if re.search(r"\bwarning\b", ln, re.I)
            and "deprecated-gpu-targets" not in ln
            and "offline compilation for architectures prior" not in ln
        ]
        ev[preset] = {"rc": rc, "seconds": round(time.time() - t0, 1), "warnings": warn[:10], "tail": tail(o, 500) if rc else ""}
        ok_all = ok_all and rc == 0 and not warn
    return g.check("build.cpu_asan_and_cuda_zero_warnings", ok_all, ev)


def step_audit_and_static(g):
    # 1. Release DSO SASS / const-bank / nm / FP64 audit
    aj = g.w("json", "audit_release.json")
    if os.path.lexists(aj):
        os.remove(aj)
    rc, o = sh(g.pin() + ["python3", g.p("tests", "m1pos", "audit_release.py"),
                          "--build-cuda", g.p("build", "cuda"), "--json", aj], timeout=600, cwd=g.root)
    ad, aerr = load_strict_file(aj)
    g.check("audit.release_dso_sass_mutants_fp64", rc == 0 and ad is not None and ad.get("ok") is True,
            {"rc": rc, "err": aerr, "failures": (ad or {}).get("failures"),
             "rel_strict": ((ad or {}).get("targets", {}).get("rel_strict", {})).get("checks"),
             "rel_prod": ((ad or {}).get("targets", {}).get("rel_prod", {})).get("checks"),
             "val_strict": ((ad or {}).get("targets", {}).get("val_strict", {})).get("checks"),
             "val_prod": ((ad or {}).get("targets", {}).get("val_prod", {})).get("checks")})

    # 1b. A1: val_prod/host/swangpu must load val/libswg_host_prod.so; fail-first: the strict-linked val host must FAIL
    h_ok, h_ev = prod_host_attest(g.root, g.p("build", "cuda", "val_prod", "host", "swangpu"))
    g.check("audit.val_prod_host_links_prod_dso", h_ok, h_ev)
    n_ok, n_ev = prod_host_attest(g.root, g.p("build", "cuda", "val", "host", "swangpu"))
    g.check("selftest.prod_host_attest_rejects_strict_linked_host", not n_ok, n_ev)

    # 2. Feature matrix consistency (all 22 rows gpu-implemented, 0 duplicates)
    rc, o = sh(g.pin() + ["python3", g.p("tests", "m1a", "check_features.py"), g.root], timeout=60, cwd=g.root)
    fd = None
    try:
        fd = loads_strict(o.strip())
    except ValueError:
        pass
    g.check("features.yaml_matches_gate_all_implemented",
            rc == 0 and fd is not None and fd.get("ok") is True and fd.get("duplicates") is False
            and list((fd.get("status_counts") or {}).keys()) == ["gpu-implemented"],
            fd or tail(o))

    # 3. Admission & release-negative checks (strict, prod, cpu-asan)
    for label, exe in (
        ("admit.strict", g.p("build", "cuda", "m1pos_admit")),
        ("admit.prod", g.p("build", "cuda", "m1pos_admit_prod")),
        ("admit.asan", g.p("build", "cpu-asan", "m1pos_admit")),
    ):
        rc, o = sh(g.pin() + [exe], timeout=120, cwd=g.root)
        d = None
        try:
            d = loads_strict(o.strip().splitlines()[-1])
        except (ValueError, IndexError):
            pass
        g.check(label, rc == 0 and d is not None and d.get("ok") is True and d.get("failures") == 0, d or tail(o))

    # 4. Existing CPU unit regressions + template DSO guard + xytst_unalloc
    reg_ev = {}
    reg_ok = True
    for label, cmd in (
        ("capsule", [g.p("build", "cuda", "test_capsule")]),
        ("sched", [g.p("build", "cuda", "test_sched")]),
        ("arena", [g.p("build", "cuda", "test_arena")]),
        ("abi", [g.p("build", "cuda", "test_abi")]),
        ("abi_asan", [g.p("build", "cpu-asan", "test_abi")]),
        ("nest_unit_asan", [g.p("build", "cpu-asan", "test_nest_unit")]),
        ("xytst_unalloc", ["bash", g.p("tests", "core", "test_xytst_unalloc.sh"), "--out", g.w("tmp", "xytst")]),
    ):
        rc, o = sh(g.pin() + cmd, timeout=600, cwd=g.root)
        reg_ev[label] = {"rc": rc, "tail": tail(o, 200)}
        reg_ok = reg_ok and rc == 0
    rm_tree_exact(g.w("tmp", "xytst"))
    for mode in ("strict", "prod", "both-direct", "both-after-spec", "both-transitive"):
        rc, o = sh(g.pin() + [g.p("build", "cuda", "tests", "tmpl", "test_tmpl_dso"),
                              g.p("build", "cuda"), mode, g.p("build", "cuda", "tests", "tmpl")], timeout=60, cwd=g.root)
        reg_ev["tmpl_" + mode] = {"rc": rc, "tail": tail(o, 120)}
        reg_ok = reg_ok and rc == 0
    g.check("regressions.cpu_units_abi_tmpl_xytst", reg_ok, reg_ev)

    # 5. GPU R1 10^6-pt DCTA VRAM (36x32 & 36x31) + GPU test_nest_unit
    jvram = g.w("json", "r1_vram_1M.json")
    vram_bin = g.p("build", "cuda", "m1pos_vram")
    nest_bin = g.p("build", "cuda", "test_nest_unit")
    wrc, crc, logs, _ = g.gpu(
        "r1_vram_and_nest_unit",
        [
            f"{shq(vram_bin)} --backend cuda --json {shq(jvram)}",
            f"{shq(nest_bin)}",
        ],
        timeout=240,
        outputs=[jvram],
    )
    dv, dverr = load_strict_file(jvram)
    if dv is None and wrc == 0 and crc[0] == 0:
        try:
            dv = loads_strict(logs[0].strip().splitlines()[-1])
        except (ValueError, IndexError) as ex:
            dverr = str(ex)
    for tag, subkey in (("36x32", "dcta_36x32"), ("36x31", "dcta_36x31")):
        sub = (dv or {}).get(subkey) if isinstance(dv, dict) else None
        ok_r1 = (
            wrc == 0 and crc[0] == 0 and isinstance(sub, dict) and sub.get("ok") is True
            and int(sub.get("arena_bytes", 1 << 60)) <= R1_LIMIT_GB_BYTES
            and int(sub.get("qtl2_diffs", 1)) == 0 and int(sub.get("qtl2_checked", 0)) > 0
        )
        g.check(f"r1.vram_1M_dcta_{tag}_le_7.2GB", ok_r1, sub or {"err": dverr, "tail": tail(logs[0])})
    g.check("regressions.test_nest_unit_cuda", wrc == 0 and crc[1] == 0, {"rc": crc[1], "tail": tail(logs[1], 200)})


def run_serial_and_inst(g, case, ser_dir, inst_dir):
    rm_tree_exact(ser_dir)
    rm_tree_exact(inst_dir)
    t0 = time.time()
    rc_s, o_s = sh(g.pin(g.tcpu) + [g.p("scripts", "run_case.sh"), case, "serial", ser_dir],
                   env={"SWG_CPUS": g.tcpu}, timeout=1800, cwd=g.root)
    ser_wall = time.time() - t0
    rj_s, _ = load_strict_file(os.path.join(ser_dir, "run.json"))
    if rj_s and isinstance(rj_s.get("wall_s"), (int, float)):
        ser_wall = float(rj_s["wall_s"])
    rc_i, o_i = sh(g.pin(g.tcpu) + [g.p("scripts", "run_case.sh"), case, "inst", inst_dir],
                   env=dict(SP_ENV, SWG_CPUS=g.tcpu), timeout=1800, cwd=g.root)
    sp = os.path.join(inst_dir, "sp.swgsp")
    ok_gen = rc_s == 0 and rc_i == 0 and os.path.exists(sp)
    # Check byte-identity of every non-volatile delivered file between serial and inst
    skip = {"run.json", "console.log", "swaninit", "norm_end", "Errfile", "INPUT", "PRINT", "sp.swgsp", "stderr.txt"}
    parity_ok = ok_gen
    diffs = []
    checked = 0
    if ok_gen:
        sfiles = sorted(n for n in os.listdir(ser_dir) if n not in skip and os.path.isfile(os.path.join(ser_dir, n)))
        for n in sfiles:
            fp_s, fp_i = os.path.join(ser_dir, n), os.path.join(inst_dir, n)
            if not os.path.exists(fp_i) or sha256(fp_s) != sha256(fp_i):
                parity_ok = False
                diffs.append(n)
            checked += 1
        parity_ok = parity_ok and checked > 0
    g.check(f"{case}.fixture.inst_reproduces_serial", parity_ok,
            {"rc_serial": rc_s, "rc_inst": rc_i, "serial_wall_s": round(ser_wall, 3),
             "files_checked": checked, "diffs": diffs, "tail": tail(o_i, 300) if not ok_gen else ""})
    return parity_ok, ser_wall


def gen_capsule(g, case, cap_prefix, run_dir):
    rm_tree_exact(run_dir)
    capf = cap_prefix + ".0001.swgc"
    if os.path.lexists(capf):
        os.remove(capf)
    rc, o = sh(g.pin() + [g.p("tests", "m1a", "run_host.sh"), g.p("build", "cuda", "val", "host", "swangpu"), case, run_dir],
               env={"SWG_ADMIT": "implemented", "SWG_BACKEND": "cpu", "SWG_CAPSULE": cap_prefix, "SWG_CAPSULE_MAX": "1"},
               timeout=1800, cwd=g.root)
    ok = rc == 0 and os.path.exists(capf)
    g.check(f"{case}.capsule.generated", ok, {"rc": rc, "bytes": os.path.getsize(capf) if ok else 0, "tail": tail(o, 300) if not ok else ""})
    rm_tree_exact(run_dir)
    return ok, capf


def run_v2_cpu(g, exe, capf, sp, extra, jp):
    if os.path.lexists(jp):
        os.remove(jp)
    cmd = g.pin() + ["timeout", "1800", exe, capf] + ([sp] if sp else []) + ["--backend", "cpu"] + extra + ["--json", jp]
    rc, o = sh(cmd, timeout=1860, cwd=g.root)
    d, err = load_strict_file(jp)
    return rc, o, d, err


def run_case_haringvliet(g, resume):
    case = "haringvliet01"
    done = g.w("json", f"{case}.done.json")
    rec, _ = load_strict_file(done)
    cap_keep = g.w("caps", f"{case}.0001.swgc")
    if resume and can_resume(rec, g.commit, EXPECTED_CASE_CHECKS["haringvliet01"], EXPECTED_CASE_MUTANTS["haringvliet01"]) and os.path.exists(cap_keep):
        print(f"[gate] {case}: resumed from {done}", flush=True)
        g.checks.extend(rec["checks"])
        g.mutants.update(rec["mutants"])
        g.serial_wall[case] = rec["serial_wall_s"]
        return
    n0, m0 = len(g.checks), dict(g.mutants)
    os.makedirs(g.w("caps"), exist_ok=True)
    ser_dir = g.w("tmp", f"{case}_ser")
    inst_dir = g.w("tmp", f"{case}_inst")
    ok_fx, ser_wall = run_serial_and_inst(g, case, ser_dir, inst_dir)
    g.serial_wall[case] = ser_wall
    ok_cap, capf = gen_capsule(g, case, g.w("caps", case), g.w("tmp", f"{case}_caprun"))
    if not ok_fx or not ok_cap:
        finish_case(g, case, n0, m0, done, ser_wall)
        rm_tree_exact(ser_dir); rm_tree_exact(inst_dir)
        return
    sp = os.path.join(inst_dir, "sp.swgsp")
    lck = g.p("build", "cuda", "m1pos_lockstep")
    lck_prod = g.p("build", "cuda", "m1pos_lockstep_prod")
    lck_asan = g.p("build", "cpu-asan", "m1pos_lockstep")

    # CPU V2 (levels, resync, serial, shuffled+canary both, topo) + ASan (levels, shuffled+canary both)
    for tag, exe, extra in (
        ("v2.cpu.levels", lck, ["--order", "levels"]),
        ("v2.cpu.resync", lck, ["--order", "levels", "--resync"]),
        ("v2.cpu.serial", lck, ["--order", "serial"]),
        ("v2.cpu.shuffled_canary3", lck, ["--order", "shuffled", "--seed", "7", "--canary", "both"]),
        ("v2.cpu.topo", lck, ["--order", "topo"]),
        ("v2.asan.levels", lck_asan, ["--order", "levels"]),
        ("v2.asan.shuffled_canary3", lck_asan, ["--order", "shuffled", "--seed", "11", "--canary", "both"]),
    ):
        jp = g.w("json", f"{case}.{tag}.json")
        rc, o, d, err = run_v2_cpu(g, exe, capf, sp, extra, jp)
        ok = rc == 0 and d is not None and d.get("ok") is True and d.get("sweeps_checked") == 72 and d.get("iters_checked") == 18
        g.check(f"{case}.{tag}", ok, {k: (d or {}).get(k) for k in ("ok", "iterations", "sweeps_checked", "sweep_ac2_diffs",
                "sweep_compda_diffs", "iter_conv_diffs", "order_displaced", "heap_news_in_loop", "error")} if d else {"rc": rc, "err": err, "tail": tail(o)})

    # 8 CPU mutants on haringvliet01 (2 iters each -> ~2.5s each, 100% deterministic!)
    for m in ("sbot", "surf", "qb", "precor", "snl2", "dcta", "nolim", "bsbt"):
        jp = g.w("json", f"{case}.mut_cpu_{m}.json")
        rc, o, d, err = run_v2_cpu(g, lck, capf, sp, ["--order", "levels", "--mutant", m, "--iters", "2"], jp)
        killed = score_mutant_result(0, rc, d)
        g.mutants[f"{case}.cpu.{m}"] = {"killed": killed, "rc": rc, "sweep_ac2_diffs": (d or {}).get("sweep_ac2_diffs"),
                                        "nonfinite": (d or {}).get("nonfinite")}
        g.check(f"{case}.mutant.cpu.{m}.killed", killed, g.mutants[f"{case}.cpu.{m}"])

    # Single GPU batch: V2 CUDA (levels, graph, coop, queue/cta, queue/warp, resync, canary both, B=8, B=65 sparse,
    # prod diagnostic, 3 GPU mutants) + Hosted V3 strict + Hosted V3 prod + Release default refusal!
    g_strict = g.w("tmp", f"{case}_v3_strict")
    g_prod = g.w("tmp", f"{case}_v3_prod")
    g_rel = g.w("tmp", f"{case}_v3_rel_refuse")
    rm_tree_exact(g_strict); rm_tree_exact(g_prod); rm_tree_exact(g_rel)
    j = lambda t: g.w("json", f"{case}.{t}.json")
    gpu_specs = [
        ("v2.cuda.levels", f"{shq(lck)} {shq(capf)} {shq(sp)} --backend cuda --executor levels --mapping cta --json {shq(j('v2.cuda.levels'))}", j("v2.cuda.levels")),
        ("v2.cuda.graph", f"{shq(lck)} {shq(capf)} {shq(sp)} --backend cuda --executor graph --mapping cta --json {shq(j('v2.cuda.graph'))}", j("v2.cuda.graph")),
        ("v2.cuda.coop", f"{shq(lck)} {shq(capf)} {shq(sp)} --backend cuda --executor coop --mapping cta --json {shq(j('v2.cuda.coop'))}", j("v2.cuda.coop")),
        ("v2.cuda.queue", f"{shq(lck)} {shq(capf)} {shq(sp)} --backend cuda --executor queue --mapping cta --json {shq(j('v2.cuda.queue'))}", j("v2.cuda.queue")),
        ("v2.cuda.queue_warp", f"{shq(lck)} {shq(capf)} {shq(sp)} --backend cuda --executor queue --mapping warp --json {shq(j('v2.cuda.queue_warp'))}", j("v2.cuda.queue_warp")),
        ("v2.cuda.resync", f"{shq(lck)} {shq(capf)} {shq(sp)} --backend cuda --executor queue --mapping cta --resync --json {shq(j('v2.cuda.resync'))}", j("v2.cuda.resync")),
        ("v2.cuda.canary3", f"{shq(lck)} {shq(capf)} {shq(sp)} --backend cuda --executor queue --mapping cta --canary both --json {shq(j('v2.cuda.canary3'))}", j("v2.cuda.canary3")),
        ("v2.cuda.b8", f"{shq(lck)} {shq(capf)} --backend cuda --executor queue --mapping cta --batch 8 --singles --json {shq(j('v2.cuda.b8'))}", j("v2.cuda.b8")),
        ("v2.cuda.b65_sparse", f"{shq(lck)} {shq(capf)} --backend cuda --executor queue --mapping cta --batch 65 --active-odd --singles --iters 3 --json {shq(j('v2.cuda.b65_sparse'))}", j("v2.cuda.b65_sparse")),
        ("v2.cuda.prod_diag", f"{shq(lck_prod)} {shq(capf)} {shq(sp)} --backend cuda --executor queue --mapping cta --json {shq(j('v2.cuda.prod_diag'))}", j("v2.cuda.prod_diag")),
        ("mut_gpu_dcta", f"{shq(lck)} {shq(capf)} {shq(sp)} --backend cuda --executor queue --mapping cta --mutant dcta --iters 2 --json {shq(j('mut_gpu_dcta'))}", j("mut_gpu_dcta")),
        ("mut_gpu_snl2", f"{shq(lck)} {shq(capf)} {shq(sp)} --backend cuda --executor queue --mapping cta --mutant snl2 --iters 2 --json {shq(j('mut_gpu_snl2'))}", j("mut_gpu_snl2")),
        ("mut_gpu_precor", f"{shq(lck)} {shq(capf)} {shq(sp)} --backend cuda --executor queue --mapping cta --mutant precor --iters 2 --json {shq(j('mut_gpu_precor'))}", j("mut_gpu_precor")),
        ("v3_strict", f"SWG_ADMIT=implemented SWG_FALLBACK=none SWG_BACKEND=cuda {shq(g.p('tests', 'm1a', 'run_host.sh'))} {shq(g.p('build', 'cuda', 'val', 'host', 'swangpu'))} {case} {shq(g_strict)}", None),
        ("v3_prod", f"SWG_ADMIT=implemented SWG_FALLBACK=none SWG_BACKEND=cuda {shq(g.p('tests', 'm1a', 'run_host.sh'))} {shq(g.p('build', 'cuda', 'val_prod', 'host', 'swangpu'))} {case} {shq(g_prod)}", None),
        ("v3_rel_refuse", f"SWG_BACKEND=cuda {shq(g.p('tests', 'm1a', 'run_host.sh'))} {shq(g.p('build', 'cuda', 'host', 'swangpu'))} {case} {shq(g_rel)}", None),
    ]
    wrc, crc, logs, _ = g.gpu(f"{case}_v2_v3", [x[1] for x in gpu_specs], timeout=360,
                              outputs=[x[2] for x in gpu_specs if x[2]])
    for i, (tag, _, jp) in enumerate(gpu_specs):
        if tag.startswith("v2.cuda.") and tag != "v2.cuda.prod_diag":
            d, err = load_strict_file(jp)
            ok = wrc == 0 and crc[i] == 0 and d is not None and d.get("ok") is True and d.get("heap_news_in_loop") == 0
            g.check(f"{case}.{tag}", ok, {k: (d or {}).get(k) for k in ("ok", "iterations", "sweeps_checked", "sweep_ac2_diffs",
                    "batch", "batch_mismatch", "inactive_touched", "heap_news_in_loop", "arena_bytes", "error")} if d else {"wrc": wrc, "crc": crc[i], "err": err, "tail": tail(logs[i])})
        elif tag == "v2.cuda.prod_diag":
            d, err = load_strict_file(jp)
            ok = wrc == 0 and crc[i] in (0, 1) and d is not None and d.get("finish_ok") is True and d.get("nonfinite") == 0
            g.check(f"{case}.v2.cuda.prod_diagnostic", ok, {k: (d or {}).get(k) for k in ("finish_ok", "iterations", "nonfinite",
                    "max_ac2_abs", "max_hs_abs", "final_ac2_diffs", "final_compda_diffs", "error")} if d else {"wrc": wrc, "crc": crc[i], "err": err})
        elif tag.startswith("mut_gpu_"):
            m = tag.replace("mut_gpu_", "")
            d, _ = load_strict_file(jp)
            killed = score_mutant_result(wrc, crc[i], d)
            g.mutants[f"{case}.gpu.{m}"] = {"killed": killed, "wrc": wrc, "rc": crc[i], "sweep_ac2_diffs": (d or {}).get("sweep_ac2_diffs")}
            g.check(f"{case}.mutant.gpu.{m}.killed", killed, g.mutants[f"{case}.gpu.{m}"])

    # Score Hosted V3 strict, prod, and release refusal
    for tag, ddir, want_be, exact in (
        ("v3.cuda.strict_byte_identical", g_strict, "cuda", True),
        ("v3.release_default_refuses_gpu_fortran_fallback", g_rel, "fortran", True),
    ):
        cj = g.w("json", f"{case}.{tag}.json")
        if os.path.lexists(cj):
            os.remove(cj)
        rc, o = sh(g.pin() + ["python3", g.p("tests", "m1a", "cmp_run.py"), ser_dir, ddir, "--backend", want_be, "--json", cj],
                   timeout=120, cwd=g.root)
        cd, _ = load_strict_file(cj)
        g.check(f"{case}.{tag}", wrc == 0 and rc == 0 and cd is not None and cd.get("ok") is True,
                {k: (cd or {}).get(k) for k in ("ok", "identical", "dispatches", "backends", "iterations", "problems")} if cd else tail(o))
    # Hosted V3 prod (A1): prod DSO attested (DT_NEEDED/ldd/sha256), fp_profile=prod witnessed, per-file vs serial
    # with genuine prod differences required on haringvliet01; fail-first: the strict V3 run dir must FAIL the attest.
    check_prod_hosted(g, f"{case}.v3.cuda.prod_hosted_clean", wrc == 0 and crc[14] == 0, ser_dir, g_prod, True, case)
    neg_ok, neg_ev = prod_run_attest(g_strict)
    g.check(f"{case}.v3.prod_attest_rejects_strict_run", not neg_ok, neg_ev)

    # Cleanup bulk temp dirs immediately (keep only small capsule in caps/ for P1/P2 timing!)
    for ddir in (ser_dir, inst_dir, g_strict, g_prod, g_rel):
        rm_tree_exact(ddir)
    finish_case(g, case, n0, m0, done, ser_wall)


def run_case_canairy_pair(g, resume):
    """Run canairy_parent -> GPU nestbnd -> canairy_nest end-to-end, generating->checking->deleting each .swgsp!"""
    done = g.w("json", "canairy_pair.done.json")
    rec, _ = load_strict_file(done)
    cap_p_keep = g.w("caps", "canairy_parent.0001.swgc")
    cap_n_keep = g.w("caps", "canairy_nest.0001.swgc")
    if resume and can_resume(rec, g.commit, EXPECTED_CASE_CHECKS["canairy_pair"], EXPECTED_CASE_MUTANTS["canairy_pair"]) and os.path.exists(cap_p_keep) and os.path.exists(cap_n_keep):
        print(f"[gate] canairy_pair: resumed from {done}", flush=True)
        g.checks.extend(rec["checks"])
        g.mutants.update(rec["mutants"])
        g.serial_wall["canairy_parent"] = rec["parent_wall_s"]
        g.serial_wall["canairy_nest"] = rec["nest_wall_s"]
        return
    n0, m0 = len(g.checks), dict(g.mutants)
    os.makedirs(g.w("caps"), exist_ok=True)
    lck = g.p("build", "cuda", "m1pos_lockstep")
    lck_prod = g.p("build", "cuda", "m1pos_lockstep_prod")

    # ---- Part A: canairy_parent ----
    p_ser = g.w("tmp", "cp_ser")
    p_inst = g.w("tmp", "cp_inst")
    ok_pfx, p_wall = run_serial_and_inst(g, "canairy_parent", p_ser, p_inst)
    g.serial_wall["canairy_parent"] = p_wall
    ok_pcap, cap_p = gen_capsule(g, "canairy_parent", g.w("caps", "canairy_parent"), g.w("tmp", "cp_caprun"))
    gpu_nestbnd_strict = g.w("tmp", "gpu_parent_nestbnd_strict")
    gpu_nestbnd_prod = g.w("tmp", "gpu_parent_nestbnd_prod")
    if ok_pfx and ok_pcap:
        psp = os.path.join(p_inst, "sp.swgsp")
        for tag, extra in (("v2.cpu.levels", ["--order", "levels"]),
                           ("v2.cpu.shuffled_canary3", ["--order", "shuffled", "--seed", "7", "--canary", "both"])):
            jp = g.w("json", f"canairy_parent.{tag}.json")
            rc, o, d, err = run_v2_cpu(g, lck, cap_p, psp, extra, jp)
            ok = rc == 0 and d is not None and d.get("ok") is True and d.get("sweeps_checked") == 16
            g.check(f"canairy_parent.{tag}", ok, {k: (d or {}).get(k) for k in ("ok", "iterations", "sweeps_checked",
                    "sweep_ac2_diffs", "sweep_compda_diffs", "order_displaced")} if d else {"rc": rc, "err": err})
        # Spherical mutants on GPU (fast! ~1.6s each vs ~30s on CPU!)
        p_v3s = g.w("tmp", "cp_v3_strict")
        p_v3p = g.w("tmp", "cp_v3_prod")
        p_v3r = g.w("tmp", "cp_v3_rel")
        rm_tree_exact(p_v3s); rm_tree_exact(p_v3p); rm_tree_exact(p_v3r)
        j = lambda t: g.w("json", f"canairy_parent.{t}.json")
        pspecs = [
            ("v2.cuda.levels", f"{shq(lck)} {shq(cap_p)} {shq(psp)} --backend cuda --executor levels --mapping cta --json {shq(j('v2.cuda.levels'))}", j("v2.cuda.levels")),
            ("v2.cuda.graph", f"{shq(lck)} {shq(cap_p)} {shq(psp)} --backend cuda --executor graph --mapping cta --json {shq(j('v2.cuda.graph'))}", j("v2.cuda.graph")),
            ("v2.cuda.coop", f"{shq(lck)} {shq(cap_p)} {shq(psp)} --backend cuda --executor coop --mapping cta --json {shq(j('v2.cuda.coop'))}", j("v2.cuda.coop")),
            ("v2.cuda.queue", f"{shq(lck)} {shq(cap_p)} {shq(psp)} --backend cuda --executor queue --mapping cta --json {shq(j('v2.cuda.queue'))}", j("v2.cuda.queue")),
            ("v2.cuda.resync", f"{shq(lck)} {shq(cap_p)} {shq(psp)} --backend cuda --executor queue --mapping cta --resync --json {shq(j('v2.cuda.resync'))}", j("v2.cuda.resync")),
            ("v2.cuda.canary3", f"{shq(lck)} {shq(cap_p)} {shq(psp)} --backend cuda --executor queue --mapping cta --canary both --json {shq(j('v2.cuda.canary3'))}", j("v2.cuda.canary3")),
            ("v2.cuda.prod_diag", f"{shq(lck_prod)} {shq(cap_p)} {shq(psp)} --backend cuda --executor queue --mapping cta --json {shq(j('v2.cuda.prod_diag'))}", j("v2.cuda.prod_diag")),
            ("mut_gpu_coslat", f"{shq(lck)} {shq(cap_p)} {shq(psp)} --backend cuda --executor queue --mapping cta --mutant coslat --iters 2 --json {shq(j('mut_gpu_coslat'))}", j("mut_gpu_coslat")),
            ("mut_gpu_dspher", f"{shq(lck)} {shq(cap_p)} {shq(psp)} --backend cuda --executor queue --mapping cta --mutant dspher --iters 2 --json {shq(j('mut_gpu_dspher'))}", j("mut_gpu_dspher")),
            ("v3_strict", f"SWG_ADMIT=implemented SWG_FALLBACK=none SWG_BACKEND=cuda {shq(g.p('tests', 'm1a', 'run_host.sh'))} {shq(g.p('build', 'cuda', 'val', 'host', 'swangpu'))} canairy_parent {shq(p_v3s)}", None),
            ("v3_prod", f"SWG_ADMIT=implemented SWG_FALLBACK=none SWG_BACKEND=cuda {shq(g.p('tests', 'm1a', 'run_host.sh'))} {shq(g.p('build', 'cuda', 'val_prod', 'host', 'swangpu'))} canairy_parent {shq(p_v3p)}", None),
            ("v3_rel", f"SWG_BACKEND=cuda {shq(g.p('tests', 'm1a', 'run_host.sh'))} {shq(g.p('build', 'cuda', 'host', 'swangpu'))} canairy_parent {shq(p_v3r)}", None),
        ]
        wrc, crc, logs, _ = g.gpu("canairy_parent_v2_v3", [x[1] for x in pspecs], timeout=360,
                                  outputs=[x[2] for x in pspecs if x[2]])
        for i, (tag, _, jp) in enumerate(pspecs):
            if tag.startswith("v2.cuda.") and tag != "v2.cuda.prod_diag":
                d, err = load_strict_file(jp)
                ok = wrc == 0 and crc[i] == 0 and d is not None and d.get("ok") is True and d.get("sweeps_checked") == 16
                g.check(f"canairy_parent.{tag}", ok, {k: (d or {}).get(k) for k in ("ok", "iterations", "sweeps_checked",
                        "sweep_ac2_diffs", "heap_news_in_loop", "arena_bytes", "error")} if d else {"wrc": wrc, "crc": crc[i], "err": err})
            elif tag == "v2.cuda.prod_diag":
                d, err = load_strict_file(jp)
                ok = wrc == 0 and crc[i] in (0, 1) and d is not None and d.get("finish_ok") is True and d.get("nonfinite") == 0
                g.check("canairy_parent.v2.cuda.prod_diagnostic", ok, {k: (d or {}).get(k) for k in ("finish_ok", "iterations",
                        "nonfinite", "max_ac2_abs", "max_hs_abs", "final_ac2_diffs")} if d else {"wrc": wrc, "crc": crc[i]})
            elif tag.startswith("mut_gpu_"):
                m = tag.replace("mut_gpu_", "")
                d, _ = load_strict_file(jp)
                killed = score_mutant_result(wrc, crc[i], d)
                g.mutants[f"canairy_parent.gpu.{m}"] = {"killed": killed, "wrc": wrc, "rc": crc[i], "sweep_ac2_diffs": (d or {}).get("sweep_ac2_diffs")}
                g.check(f"canairy_parent.mutant.gpu.{m}.killed", killed, g.mutants[f"canairy_parent.gpu.{m}"])
        for tag, ddir, want_be in (("v3.cuda.strict_byte_identical", p_v3s, "cuda"),
                                   ("v3.release_default_refuses_gpu_fortran_fallback", p_v3r, "fortran")):
            cj = g.w("json", f"canairy_parent.{tag}.json")
            rc, o = sh(g.pin() + ["python3", g.p("tests", "m1a", "cmp_run.py"), p_ser, ddir, "--backend", want_be, "--json", cj], timeout=120, cwd=g.root)
            cd, _ = load_strict_file(cj)
            g.check(f"canairy_parent.{tag}", wrc == 0 and rc == 0 and cd is not None and cd.get("ok") is True,
                    {k: (cd or {}).get(k) for k in ("ok", "identical", "dispatches", "backends", "iterations", "problems")} if cd else tail(o))
        # Save GPU parent nestbnd files for end-to-end canairy_nest, then DELETE huge p_inst/sp.swgsp immediately!
        if os.path.exists(os.path.join(p_v3s, "nestbnd_20260320_06")):
            shutil.copy2(os.path.join(p_v3s, "nestbnd_20260320_06"), gpu_nestbnd_strict)
        if os.path.exists(os.path.join(p_v3p, "nestbnd_20260320_06")):
            shutil.copy2(os.path.join(p_v3p, "nestbnd_20260320_06"), gpu_nestbnd_prod)
        check_prod_hosted(g, "canairy_parent.v3.cuda.prod_hosted_clean",
                          wrc == 0 and crc[10] == 0 and os.path.exists(gpu_nestbnd_prod), p_ser, p_v3p, False,
                          "canairy_parent")
        for ddir in (p_ser, p_inst, p_v3s, p_v3p, p_v3r):
            rm_tree_exact(ddir)

    # ---- Part B: canairy_nest (fed from GPU parent nestbnd!) ----
    n_ser = g.w("tmp", "cn_ser")
    n_inst = g.w("tmp", "cn_inst")
    ok_nfx, n_wall = run_serial_and_inst(g, "canairy_nest", n_ser, n_inst)
    g.serial_wall["canairy_nest"] = n_wall
    ok_ncap, cap_n = gen_capsule(g, "canairy_nest", g.w("caps", "canairy_nest"), g.w("tmp", "cn_caprun"))
    if ok_nfx and ok_ncap and os.path.exists(gpu_nestbnd_strict):
        # Unit test with real Canairy nest capsule + GPU parent's nestbnd (strict, prod, ASan)
        for label, exe in (
            ("unit.m1pos_strict_real_canairy_nest_in", g.p("build", "cuda", "m1pos_unit")),
            ("unit.m1pos_prod_real_canairy_nest_in", g.p("build", "cuda", "m1pos_unit_prod")),
            ("unit.m1pos_asan_real_canairy_nest_in", g.p("build", "cpu-asan", "m1pos_unit")),
        ):
            rc, o = sh(g.pin() + [exe, "--nest-capsule", cap_n, "--nest-bnd", gpu_nestbnd_strict], timeout=180, cwd=g.root)
            d = None
            try:
                d = loads_strict(o.strip().splitlines()[-1])
            except (ValueError, IndexError):
                pass
            ok = (rc == 0 and d is not None and d.get("ok") is True and d.get("qtl2_diffs") == 0
                  and d.get("adddis_diffs") == 0 and d.get("nest_bgridp_diffs") == 0
                  and d.get("nest_ac2_diffs") == 0 and d.get("nest_hsibc_diffs") == 0 and d.get("nest_bnd_written") == 724)
            g.check(label, ok, d or tail(o))

        nsp = os.path.join(n_inst, "sp.swgsp")
        for tag, extra in (("v2.cpu.levels", ["--order", "levels"]),
                           ("v2.cpu.shuffled_canary3", ["--order", "shuffled", "--seed", "9", "--canary", "both"])):
            jp = g.w("json", f"canairy_nest.{tag}.json")
            rc, o, d, err = run_v2_cpu(g, lck, cap_n, nsp, extra, jp)
            ok = rc == 0 and d is not None and d.get("ok") is True and d.get("sweeps_checked") == 16
            g.check(f"canairy_nest.{tag}", ok, {k: (d or {}).get(k) for k in ("ok", "iterations", "sweeps_checked",
                    "sweep_ac2_diffs", "order_displaced")} if d else {"rc": rc, "err": err})

        # Stage canairy_nest run dirs with GPU parent's nestbnd_20260320_06 injected!
        n_v3s = g.w("tmp", "cn_v3_strict")
        n_v3p = g.w("tmp", "cn_v3_prod")
        rm_tree_exact(n_v3s); rm_tree_exact(n_v3p)
        sh(g.pin() + ["python3", g.p("oracle", "tools", "caseman.py"), "stage", "canairy_nest", n_v3s], timeout=60, cwd=g.root)
        shutil.copy2(gpu_nestbnd_strict, os.path.join(n_v3s, "nestbnd_20260320_06"))
        sh(g.pin() + ["python3", g.p("oracle", "tools", "caseman.py"), "stage", "canairy_nest", n_v3p], timeout=60, cwd=g.root)
        if os.path.exists(gpu_nestbnd_prod):
            shutil.copy2(gpu_nestbnd_prod, os.path.join(n_v3p, "nestbnd_20260320_06"))

        j = lambda t: g.w("json", f"canairy_nest.{t}.json")
        nspecs = [
            ("v2.cuda.levels", f"{shq(lck)} {shq(cap_n)} {shq(nsp)} --backend cuda --executor levels --mapping cta --json {shq(j('v2.cuda.levels'))}", j("v2.cuda.levels")),
            ("v2.cuda.graph", f"{shq(lck)} {shq(cap_n)} {shq(nsp)} --backend cuda --executor graph --mapping cta --json {shq(j('v2.cuda.graph'))}", j("v2.cuda.graph")),
            ("v2.cuda.coop", f"{shq(lck)} {shq(cap_n)} {shq(nsp)} --backend cuda --executor coop --mapping cta --json {shq(j('v2.cuda.coop'))}", j("v2.cuda.coop")),
            ("v2.cuda.queue", f"{shq(lck)} {shq(cap_n)} {shq(nsp)} --backend cuda --executor queue --mapping cta --json {shq(j('v2.cuda.queue'))}", j("v2.cuda.queue")),
            ("v2.cuda.resync", f"{shq(lck)} {shq(cap_n)} {shq(nsp)} --backend cuda --executor queue --mapping cta --resync --json {shq(j('v2.cuda.resync'))}", j("v2.cuda.resync")),
            ("v2.cuda.canary3", f"{shq(lck)} {shq(cap_n)} {shq(nsp)} --backend cuda --executor queue --mapping cta --canary both --json {shq(j('v2.cuda.canary3'))}", j("v2.cuda.canary3")),
            ("v2.cuda.prod_diag", f"{shq(lck_prod)} {shq(cap_n)} {shq(nsp)} --backend cuda --executor queue --mapping cta --json {shq(j('v2.cuda.prod_diag'))}", j("v2.cuda.prod_diag")),
            ("v3_strict_e2e", f"(cd {shq(n_v3s)} && nice -n 19 taskset -c {shq(g.cpus)} env SWG_ADMIT=implemented SWG_FALLBACK=none SWG_BACKEND=cuda {shq(g.p('build', 'cuda', 'val', 'host', 'swangpu'))})", None),
            ("v3_prod_e2e", f"(cd {shq(n_v3p)} && nice -n 19 taskset -c {shq(g.cpus)} env SWG_ADMIT=implemented SWG_FALLBACK=none SWG_BACKEND=cuda {shq(g.p('build', 'cuda', 'val_prod', 'host', 'swangpu'))})", None),
        ]
        wrc, crc, logs, _ = g.gpu("canairy_nest_v2_v3", [x[1] for x in nspecs], timeout=360,
                                  outputs=[x[2] for x in nspecs if x[2]])
        for i, (tag, _, jp) in enumerate(nspecs):
            if tag.startswith("v2.cuda.") and tag != "v2.cuda.prod_diag":
                d, err = load_strict_file(jp)
                ok = wrc == 0 and crc[i] == 0 and d is not None and d.get("ok") is True and d.get("sweeps_checked") == 16
                g.check(f"canairy_nest.{tag}", ok, {k: (d or {}).get(k) for k in ("ok", "iterations", "sweeps_checked",
                        "sweep_ac2_diffs", "heap_news_in_loop", "arena_bytes", "error")} if d else {"wrc": wrc, "crc": crc[i], "err": err})
            elif tag == "v2.cuda.prod_diag":
                d, err = load_strict_file(jp)
                ok = wrc == 0 and crc[i] in (0, 1) and d is not None and d.get("finish_ok") is True and d.get("nonfinite") == 0
                g.check("canairy_nest.v2.cuda.prod_diagnostic", ok, {k: (d or {}).get(k) for k in ("finish_ok", "iterations",
                        "nonfinite", "max_ac2_abs", "max_hs_abs", "final_ac2_diffs", "error")} if d else {"wrc": wrc, "crc": crc[i], "tail": tail(logs[i])})
        cj = g.w("json", "canairy_nest.v3_e2e_strict.json")
        rc, o = sh(g.pin() + ["python3", g.p("tests", "m1a", "cmp_run.py"), n_ser, n_v3s, "--backend", "cuda", "--json", cj], timeout=120, cwd=g.root)
        cd, _ = load_strict_file(cj)
        g.check("canairy_nest.v3.cuda.e2e_from_gpu_parent_byte_identical",
                wrc == 0 and crc[7] == 0 and rc == 0 and cd is not None and cd.get("ok") is True,
                {k: (cd or {}).get(k) for k in ("ok", "identical", "dispatches", "backends", "iterations", "problems")} if cd else tail(o))
        # prod parent -> prod nest chain: the nest boundary must come from the PROD parent run (never strict)
        g.check("canairy_nest.v3.prod_e2e_fed_by_prod_parent", os.path.exists(gpu_nestbnd_prod), {"nestbnd_prod": os.path.exists(gpu_nestbnd_prod)})
        check_prod_hosted(g, "canairy_nest.v3.cuda.prod_e2e_hosted_clean", wrc == 0 and crc[8] == 0, n_ser, n_v3p, False,
                          "canairy_nest", {"nestbnd_20260320_06": gpu_nestbnd_prod})
        for ddir in (n_ser, n_inst, n_v3s, n_v3p):
            rm_tree_exact(ddir)
    for fp in (gpu_nestbnd_strict, gpu_nestbnd_prod):
        rm_tree_exact(fp)

    rec_out = {
        "commit": g.commit,
        "parent_wall_s": p_wall,
        "nest_wall_s": n_wall,
        "checks": g.checks[n0:],
        "mutants": {k: v for k, v in g.mutants.items() if k not in m0},
    }
    rec_out["pass"] = all(c["pass"] for c in rec_out["checks"]) and all(m["killed"] for m in rec_out["mutants"].values())
    with open(done, "w", encoding="utf-8") as f:
        json.dump(rec_out, f, indent=2, sort_keys=True)


def run_case_supplementary(g, resume):
    """Cover LADDS=1 ADDDIS (m1b_wind_cap), wcap-guard under Q2 canary (m1b_wcap_calm), and SWLTA ITRIAD=1 (m1b_nl_triad_lta)."""
    done = g.w("json", "supplementary.done.json")
    rec, _ = load_strict_file(done)
    if resume and can_resume(rec, g.commit, EXPECTED_CASE_CHECKS["supplementary"], EXPECTED_CASE_MUTANTS["supplementary"]):
        print(f"[gate] supplementary: resumed from {done}", flush=True)
        g.checks.extend(rec["checks"])
        g.mutants.update(rec["mutants"])
        return
    n0, m0 = len(g.checks), dict(g.mutants)
    lck = g.p("build", "cuda", "m1pos_lockstep")
    lck_prod = g.p("build", "cuda", "m1pos_lockstep_prod")

    # 1. m1b_wind_cap: LADDS=1 prepared ADDDIS == forced serial fold bitwise in BOTH strict AND prod!
    for case in ("m1b_wind_cap", "m1b_wcap_calm", "m1b_nl_triad_lta"):
        sdir = g.w("tmp", f"{case}_ser")
        idir = g.w("tmp", f"{case}_inst")
        ok_fx, _ = run_serial_and_inst(g, case, sdir, idir)
        ok_cap, capf = gen_capsule(g, case, g.w("tmp", f"{case}_cap"), g.w("tmp", f"{case}_caprun"))
        if ok_fx and ok_cap:
            sp = os.path.join(idir, "sp.swgsp")
            if case == "m1b_wind_cap":
                j_s_def = g.w("json", f"{case}.cuda.strict_adddis_def.json")
                j_s_ser = g.w("json", f"{case}.cuda.strict_adddis_ser.json")
                j_p_def = g.w("json", f"{case}.cuda.prod_adddis_def.json")
                j_p_ser = g.w("json", f"{case}.cuda.prod_adddis_ser.json")
                wrc, crc, logs, _ = g.gpu(
                    "m1b_wind_cap_adddis",
                    [
                        f"{shq(lck)} {shq(capf)} {shq(sp)} --backend cuda --executor queue --mapping cta --json {shq(j_s_def)}",
                        f"{shq(lck)} {shq(capf)} {shq(sp)} --backend cuda --executor queue --mapping cta --force-serial-adddis --json {shq(j_s_ser)}",
                        f"{shq(lck_prod)} {shq(capf)} --backend cuda --executor queue --mapping cta --json {shq(j_p_def)}",
                        f"{shq(lck_prod)} {shq(capf)} --backend cuda --executor queue --mapping cta --force-serial-adddis --json {shq(j_p_ser)}",
                    ],
                    timeout=180,
                    outputs=[j_s_def, j_s_ser, j_p_def, j_p_ser],
                )
                dsd, _ = load_strict_file(j_s_def)
                dss, _ = load_strict_file(j_s_ser)
                dpd, _ = load_strict_file(j_p_def)
                dps, _ = load_strict_file(j_p_ser)
                ok_s = (
                    wrc == 0 and crc[0] == 0 and crc[1] == 0 and dsd and dss
                    and dsd.get("ok") is True and dss.get("ok") is True
                    and (dsd.get("counters") or {}).get("adddis", 0) > 0
                    and (dsd.get("counters") or {}).get("adddis_serial", 1) == 0
                    and (dss.get("counters") or {}).get("adddis_serial") == (dss.get("counters") or {}).get("adddis")
                    and dsd.get("final_ac2_crc32") == dss.get("final_ac2_crc32")
                    and dsd.get("final_compda_crc32") == dss.get("final_compda_crc32")
                )
                ok_p = (
                    wrc == 0 and crc[2] in (0, 1) and crc[3] in (0, 1) and dpd and dps
                    and dpd.get("finish_ok") is True and dps.get("finish_ok") is True
                    and dpd.get("nonfinite") == 0 and dps.get("nonfinite") == 0
                    and (dpd.get("counters") or {}).get("adddis", 0) > 0
                    and (dpd.get("counters") or {}).get("adddis_serial", 1) == 0
                    and (dps.get("counters") or {}).get("adddis_serial") == (dps.get("counters") or {}).get("adddis")
                    and dpd.get("final_ac2_crc32") == dps.get("final_ac2_crc32")
                    and dpd.get("final_compda_crc32") == dps.get("final_compda_crc32")
                )
                g.check("m1b_wind_cap.adddis_strict_prepared_eq_serial_bitwise", ok_s,
                        {"def_crc": (dsd or {}).get("final_compda_crc32"), "ser_crc": (dss or {}).get("final_compda_crc32"),
                         "adddis": ((dsd or {}).get("counters") or {}).get("adddis")})
                g.check("m1b_wind_cap.adddis_prod_prepared_eq_serial_bitwise", ok_p,
                        {"def_crc": (dpd or {}).get("final_compda_crc32"), "ser_crc": (dps or {}).get("final_compda_crc32"),
                         "adddis": ((dpd or {}).get("counters") or {}).get("adddis")})
            elif case == "m1b_wcap_calm":
                jp = g.w("json", f"{case}.cpu.canary_q2.json")
                rc, o, d, _ = run_v2_cpu(g, lck, capf, sp, ["--order", "levels", "--canary", "q2"], jp)
                cn = (d or {}).get("counters") or {}
                g.check("m1b_wcap_calm.v2.cpu.q2_canary_clean",
                        rc == 0 and d is not None and d.get("ok") is True and cn.get("q2_zero", 0) > 0
                        and cn.get("wcap_skipped", 0) > 0 and cn.get("wcap_active", 1) == 0,
                        {"ok": (d or {}).get("ok"), "q2_zero": cn.get("q2_zero"),
                         "wcap_skipped": cn.get("wcap_skipped"), "wcap_active": cn.get("wcap_active")})
                # Active control for SWCAP ETOT<=0 guard under Q2 sNaN poison: removing the guard must flip
                # wcap_active from 0 to wcap_skipped (proving sNaN<=0 is false and the guard is live!).
                jpm = g.w("json", f"{case}.mut_cpu_wcap_guard.json")
                rc, o, dm, _ = run_v2_cpu(g, lck, capf, sp, ["--order", "levels", "--canary", "q2", "--mutant", "wcap-guard"], jpm)
                cnm = (dm or {}).get("counters") or {}
                guard_live = (rc in (0, 1) and dm is not None and dm.get("finish_ok") is True
                              and cnm.get("wcap_active", 0) == cn.get("wcap_skipped", -1)
                              and cnm.get("wcap_skipped", 1) == 0)
                g.check("m1b_wcap_calm.q2_wcap_guard_active_control", guard_live,
                        {"rc": rc, "wcap_active_dropped": cnm.get("wcap_active"),
                         "wcap_skipped_dropped": cnm.get("wcap_skipped"), "clean_skipped": cn.get("wcap_skipped")})
            elif case == "m1b_nl_triad_lta":
                jp_c = g.w("json", f"{case}.cpu.shuffled.json")
                rc, o, dc, _ = run_v2_cpu(g, lck, capf, sp, ["--order", "shuffled", "--seed", "5"], jp_c)
                g.check("m1b_nl_triad_lta.v2.cpu.shuffled", rc == 0 and dc is not None and dc.get("ok") is True,
                        {"ok": (dc or {}).get("ok"), "triad_active": ((dc or {}).get("counters") or {}).get("triad_active")})
                j_g = g.w("json", f"{case}.cuda.queue.json")
                j_m = g.w("json", f"{case}.mut_gpu_lta.json")
                j_pd = g.w("json", f"{case}.cuda.prod_adddis_def.json")
                j_ps = g.w("json", f"{case}.cuda.prod_adddis_ser.json")
                wrc, crc, logs, _ = g.gpu(
                    "m1b_nl_triad_lta",
                    [
                        f"{shq(lck)} {shq(capf)} {shq(sp)} --backend cuda --executor queue --mapping cta --json {shq(j_g)}",
                        f"{shq(lck)} {shq(capf)} {shq(sp)} --backend cuda --executor queue --mapping cta --mutant lta --json {shq(j_m)}",
                        f"{shq(lck_prod)} {shq(capf)} {shq(sp)} --backend cuda --executor queue --mapping cta --json {shq(j_pd)}",
                        f"{shq(lck_prod)} {shq(capf)} {shq(sp)} --backend cuda --executor queue --mapping cta --force-serial-adddis --json {shq(j_ps)}",
                    ],
                    timeout=180,
                    outputs=[j_g, j_m, j_pd, j_ps],
                )
                dg, _ = load_strict_file(j_g)
                dm, _ = load_strict_file(j_m)
                dpd, _ = load_strict_file(j_pd)
                dps, _ = load_strict_file(j_ps)
                g.check("m1b_nl_triad_lta.v2.cuda.queue", wrc == 0 and crc[0] == 0 and dg is not None and dg.get("ok") is True,
                        {"ok": (dg or {}).get("ok"), "sweep_ac2_diffs": (dg or {}).get("sweep_ac2_diffs"),
                         "adddis": ((dg or {}).get("counters") or {}).get("adddis")})
                ok_lp = (
                    wrc == 0 and crc[2] in (0, 1) and crc[3] in (0, 1) and dpd and dps
                    and dpd.get("finish_ok") is True and dps.get("finish_ok") is True
                    and dpd.get("nonfinite") == 0 and dps.get("nonfinite") == 0
                    and (dpd.get("counters") or {}).get("adddis", 0) > 0
                    and (dpd.get("counters") or {}).get("adddis_serial", 1) == 0
                    and (dps.get("counters") or {}).get("adddis_serial") == (dps.get("counters") or {}).get("adddis")
                    and dpd.get("final_ac2_crc32") == dps.get("final_ac2_crc32")
                    and dpd.get("final_compda_crc32") == dps.get("final_compda_crc32")
                )
                g.check("m1b_nl_triad_lta.adddis_prod_all8_prepared_eq_serial_bitwise", ok_lp,
                        {"def_crc": (dpd or {}).get("final_compda_crc32"), "ser_crc": (dps or {}).get("final_compda_crc32")})
                killed = score_mutant_result(wrc, crc[1], dm)
                g.mutants["m1b_nl_triad_lta.gpu.lta"] = {"killed": killed, "wrc": wrc, "rc": crc[1],
                                                         "sweep_ac2_diffs": (dm or {}).get("sweep_ac2_diffs")}
                g.check("m1b_nl_triad_lta.mutant.gpu.lta.killed", killed, g.mutants["m1b_nl_triad_lta.gpu.lta"])
        rm_tree_exact(sdir); rm_tree_exact(idir); rm_tree_exact(capf)

    finish_case(g, "supplementary", n0, m0, done, 0.0)



def serve_session(g, exe, reqs, env=None, backend="cpu", timeout=1200):
    """One swg-serve process (CPU set, nice), requests on stdin, one strict-JSON response per request."""
    inp = "".join(json.dumps(r) + "\n" for r in reqs)
    e = dict(os.environ)
    e.pop("SWG_ADMIT", None)
    if env:
        e.update(env)
    try:
        p = subprocess.run(g.pin() + [exe, "--backend", backend, "--allow-root", g.w("caps")], input=inp, env=e,
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout, text=True, errors="replace")
    except subprocess.TimeoutExpired:
        return 124, [], "timeout"
    out = []
    for ln in p.stdout.splitlines():
        if ln.strip():
            try:
                out.append(loads_strict(ln))
            except ValueError as ex:
                out.append({"ok": None, "parse_error": str(ex)})
    return p.returncode, out, tail(p.stderr, 400)


_CTR = ("device_allocs", "device_bytes", "tokens_issued", "tokens_consumed", "stale_tokens", "parents", "plans", "ingests")


def _ctr(st):
    return {k: (st or {}).get(k) for k in _CTR}


def step_serve_admission(g):
    """A2 closure tests: swg-serve load_m1pos goes through the hosted feature gate (release refuses all M1-POS decks,
    SWG_ADMIT ignored), no override keys, identity/size binding, slot empty until a successful solve."""
    caps = {c: g.w("caps", c + ".0001.swgc") for c in ("haringvliet01", "canairy_parent", "canairy_nest")}
    ngrid = {"xpn": -16.82, "ypn": 27.99, "alpn": 0.0, "xlenn": 0.16, "ylenn": 0.11, "mxn": 314, "myn": 245}
    have = all(os.path.exists(v) for v in caps.values())
    # 1. release prod: all three decks refused even WITH SWG_ADMIT=implemented (kValidatedCap, L0243);
    #    release strict: all three decks admitted cleanly now that the 22 strict rows are gpu-validated (L0243).
    for tag, exe in (("strict", g.p("build", "cuda", "swg-serve")), ("prod", g.p("build", "cuda", "swg-serve_prod"))):
        reqs = [{"op": "stats"}] + [{"op": "load_m1pos", "name": "c%d" % i, "capsule": caps[c], "as_parent": c == "canairy_parent"}
                                    for i, c in enumerate(caps)] + [{"op": "stats"}, {"op": "shutdown"}]
        rc, rs, err = serve_session(g, exe, reqs, env={"SWG_ADMIT": "implemented"})
        loads = rs[1:4] if len(rs) >= 6 else []
        if tag == "prod":
            ok = (have and rc == 0 and len(rs) == 6 and len(loads) == 3
                  and all(r.get("ok") is False and "feature gate refused" in str(r.get("error")) for r in loads)
                  and _ctr(rs[0]) == _ctr(rs[4]) and rs[4].get("parents") == 0)
            g.check("serve.release_prod_refuses_all_3_m1pos_decks", ok,
                    {"rc": rc, "errors": [r.get("error") for r in loads], "stats_before": _ctr(rs[0] if rs else None),
                     "stats_after": _ctr(rs[4] if len(rs) > 4 else None), "stderr": err})
        else:
            ok = (have and rc == 0 and len(rs) == 6 and len(loads) == 3
                  and all(r.get("ok") is True for r in loads) and rs[4].get("parents") == 1)
            g.check("serve.release_strict_admits_all_3_m1pos_decks", ok,
                    {"rc": rc, "loads": loads, "stats_before": _ctr(rs[0] if rs else None),
                     "stats_after": _ctr(rs[4] if len(rs) > 4 else None), "stderr": err})
    val = g.p("build", "cuda", "swg-serve_val")
    # 2. validation strict build WITHOUT SWG_ADMIT: admits haringvliet01 now that strict rows are gpu-validated (L0243)
    rc, rs, err = serve_session(g, val, [{"op": "load_m1pos", "name": "h", "capsule": caps["haringvliet01"]}, {"op": "shutdown"}])
    g.check("serve.validation_without_opt_in_admits_strict", have and rc == 0 and len(rs) == 2 and rs[0].get("ok") is True,
            {"rc": rc, "resp": rs[:1], "stderr": err})
    # 3. validation build WITH SWG_ADMIT=implemented: overrides, collisions, extract-before-solve, foreign plan
    reqs = [
        {"op": "stats"},                                                                                           # 0
        {"op": "load_m1pos", "name": "cp", "capsule": caps["canairy_parent"], "as_parent": True, "cdcap": 0.0005},  # 1
        {"op": "load_m1pos", "name": "cp", "capsule": caps["canairy_parent"], "as_parent": True, "yoffs": 28.0},    # 2
        {"op": "load_m1pos", "name": "cp", "capsule": caps["canairy_parent"], "as_parent": True, "xoffs": 0.0,
         "tcoll": False},                                                                                           # 3
        {"op": "stats"},                                                                                           # 4
        {"op": "load_m1pos", "name": "cp", "capsule": caps["canairy_parent"], "as_parent": True},                  # 5
        {"op": "load_m1pos", "name": "cn", "capsule": caps["canairy_nest"], "as_parent": False},                   # 6
        {"op": "plan", "name": "p2n", "parent": "cp", "ngrid": ngrid},                                             # 7
        {"op": "stats"},                                                                                           # 8
        {"op": "load_parent", "name": "cn", "capsule": caps["canairy_nest"], "hotfile": caps["canairy_nest"],
         "xoffs": 0.0, "yoffs": 0.0, "nautical": True},                                                             # 9
        {"op": "load_m1pos", "name": "cn", "capsule": caps["canairy_nest"], "as_parent": True},                    # 10
        {"op": "plan", "name": "pn", "parent": "cn", "ngrid": ngrid},                                              # 11
        {"op": "stats"},                                                                                           # 12
        {"op": "extract", "plan": "p2n", "slot": 0},                                                               # 13
        {"op": "stats"},                                                                                           # 14
        {"op": "solve_m1pos", "name": "cn", "extract_plan": "p2n"},                                                # 15
        {"op": "stats"},                                                                                           # 16
        {"op": "shutdown"},                                                                                        # 17
    ]
    rc, rs, err = serve_session(g, val, reqs, env={"SWG_ADMIT": "implemented"})
    full = have and rc == 0 and len(rs) == len(reqs)
    R = lambda i: rs[i] if full else {}
    g.check("serve.override_keys_refused",
            full and all(R(i).get("ok") is False and "unknown key" in str(R(i).get("error")) for i in (1, 2, 3))
            and _ctr(R(0)) == _ctr(R(4)),
            {"rc": rc, "errors": [R(i).get("error") for i in (1, 2, 3)], "stats": [_ctr(R(0)), _ctr(R(4))], "stderr": err})
    eff = R(5).get("effective") or {}
    g.check("serve.load_echoes_effective_capsule_values",
            full and R(5).get("ok") is True and R(6).get("ok") is True and R(7).get("ok") is True
            and R(5).get("admission") == "gpu-implemented" and set(eff) == {"xoffs", "yoffs", "cdcap", "tcoll"}
            and eff.get("cdcap") is not None and eff.get("yoffs") is not None,
            {"load_cp": R(5), "load_cn": R(6), "plan": R(7).get("ok")})
    g.check("serve.name_collision_refused_zero_counter_movement",
            full and R(9).get("ok") is False and "collides" in str(R(9).get("error"))
            and R(10).get("ok") is False and "exists" in str(R(10).get("error"))
            and R(11).get("ok") is False and "unknown parent" in str(R(11).get("error")) and _ctr(R(8)) == _ctr(R(12)),
            {"errors": [R(i).get("error") for i in (9, 10, 11)], "stats": [_ctr(R(8)), _ctr(R(12))]})
    g.check("serve.extract_before_solve_refused_zero_counter_movement",
            full and R(13).get("ok") is False and "state slot empty" in str(R(13).get("error")) and _ctr(R(12)) == _ctr(R(14))
            and R(14).get("tokens_issued") == 0,
            {"error": R(13).get("error"), "stats": [_ctr(R(12)), _ctr(R(14))]})
    g.check("serve.foreign_plan_solve_refused_zero_counter_movement",
            full and R(15).get("ok") is False and "belongs to parent" in str(R(15).get("error")) and _ctr(R(14)) == _ctr(R(16)),
            {"error": R(15).get("error"), "stats": [_ctr(R(14)), _ctr(R(16))]})
    # 4. critic Pass 2 A2 (fail-first, both backends): load_state into a solver-owned parent slot is refused and a
    #    refused solve_m1pos keeps the published slot (tests/m1pos/serve_slot_probe.py)
    probe = g.p("tests", "m1pos", "serve_slot_probe.py")
    for be in ("cpu", "cuda"):
        jp = g.w("json", "serve_slot_%s.json" % be)
        if os.path.lexists(jp):
            os.remove(jp)
        cmd = g.pin() + ["python3", probe, val, be, g.w("caps"), caps["canairy_nest"], jp]
        if be == "cpu":
            rc, o = sh(cmd, timeout=1200, cwd=g.root)
        else:
            wrc, crc, logs, o = g.gpu("serve_slot_cuda", [" ".join(shq(x) for x in cmd)], 900, outputs=[jp])
            rc = crc[0] if wrc == 0 else -1
        d, err = load_strict_file(jp)
        ev = {"rc": rc, "err": err, "evidence": (d or {}).get("evidence"), "error": (d or {}).get("error"), "tail": tail(o, 300) if rc else ""}
        g.check("serve.%s.m1pos_parent_load_state_refused_slot_untouched" % be,
                have and d is not None and d.get("a_load_state_refused_slot_untouched") is True, ev)
        g.check("serve.%s.refused_solve_keeps_published_slot" % be,
                have and rc == 0 and d is not None and d.get("rc") == 0 and d.get("b_refused_solve_keeps_published_slot") is True, ev)


def step_resume_tamper(g):
    """Critic Pass 2 §3.6 fail-first on the REAL Canairy checkpoint of this run: it resumes as recorded, and a copy
    with only the dspher child status changed 1 -> 124 (or wrc 0 -> 1, or zero mismatches) must not resume."""
    rec, err = load_strict_file(g.w("json", "canairy_pair.done.json"))
    exp, mut = EXPECTED_CASE_CHECKS["canairy_pair"], EXPECTED_CASE_MUTANTS["canairy_pair"]
    key = "canairy_parent.gpu.dspher"
    res = {"control": can_resume(rec, g.commit, exp, mut)}
    for tag, field, val in (("rc124", "rc", 124), ("wrc1", "wrc", 1), ("nodiff", "sweep_ac2_diffs", 0)):
        t = json.loads(json.dumps(rec)) if isinstance(rec, dict) else None
        if t and key in (t.get("mutants") or {}):  # tamper consistently: the mutant record AND its check evidence
            t["mutants"][key][field] = val
            for c in t.get("checks") or []:
                if c.get("name") == "canairy_parent.mutant.gpu.dspher.killed" and isinstance(c.get("evidence"), dict):
                    c["evidence"][field] = val
        res[tag] = can_resume(t, g.commit, exp, mut)
    g.check("selftest.resume_rejects_tampered_real_canairy_checkpoint",
            res["control"] is True and not res["rc124"] and not res["wrc1"] and not res["nodiff"], {"err": err, "resume": res})


def step_timings_p1_p2_p4(g):
    """Locked paired timings [M]: P1 (B=1 vs serial), P2 (B=8 distinct forcing), P4 (12x Canairy warm swg-serve)."""
    cap_h = g.w("caps", "haringvliet01.0001.swgc")
    cap_p = g.w("caps", "canairy_parent.0001.swgc")
    cap_n = g.w("caps", "canairy_nest.0001.swgc")
    bench = g.p("build", "cuda", "m1pos_bench")
    bench_prod = g.p("build", "cuda", "m1pos_bench_prod")
    serve = g.p("build", "cuda", "swg-serve_val")      # validation build: SWG_ADMIT=implemented opt-in (A2)
    serve_rel = g.p("build", "cuda", "swg-serve")      # release strict: must refuse on cuda too
    j = lambda n: g.w("json", f"timing_{n}.json")

    # P4 helper script (1 warmup + 12 timed Canairy parent -> extract -> nest_in -> nest via persistent swg-serve)
    p4_py = g.w("gpu", "run_p4_serve.py")
    p4_json = j("p4_serve_12x")
    with open(p4_py, "w", encoding="utf-8") as f:
        f.write(f"""import json, math, os, subprocess, sys, time
def _sf(s):
    v = float(s)
    if not math.isfinite(v): raise ValueError(s)
    return v
def _sc(s): raise ValueError(s)
def _nd(pairs):
    d = {{}}
    for k, v in pairs:
        if k in d: raise ValueError(k)
        d[k] = v
    return d
def loads_strict(s): return json.loads(s, parse_float=_sf, parse_constant=_sc, object_pairs_hook=_nd)
root = {g.w('caps')!r}
# A2 release-negative on cuda: the release server refuses the M1-POS decks even with SWG_ADMIT=implemented set
rel_env = dict(os.environ, SWG_ADMIT='implemented')
rel = subprocess.Popen([{serve_rel!r}, '--backend', 'cuda', '--allow-root', root], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=rel_env)
rel_resp = []
for nm, cp in (('p', {cap_p!r}), ('n', {cap_n!r})):
    rel.stdin.write(json.dumps({{'op': 'load_m1pos', 'name': nm, 'capsule': cp, 'as_parent': nm == 'p'}}) + '\\n'); rel.stdin.flush()
    rel_resp.append(loads_strict(rel.stdout.readline()))
rel.stdin.write(json.dumps({{'op': 'shutdown'}}) + '\\n'); rel.stdin.flush()
rel.wait(timeout=60)
rel_refused = all(r.get('ok') is False and 'feature gate refused' in str(r.get('error')) for r in rel_resp)
val_env = dict(os.environ, SWG_ADMIT='implemented')
srv = subprocess.Popen([{serve!r}, '--backend', 'cuda', '--allow-root', root], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=val_env)
def call(req):
    srv.stdin.write(json.dumps(req) + '\\n'); srv.stdin.flush()
    r = loads_strict(srv.stdout.readline())
    if not r.get('ok'):
        raise RuntimeError(f'swg-serve error: {{r}}')
    return r
hello = call({{'op': 'hello'}})
lp = call({{'op': 'load_m1pos', 'name': 'parent', 'capsule': {cap_p!r}, 'as_parent': True, 'executor': 'queue', 'mapping': 'cta'}})
ln = call({{'op': 'load_m1pos', 'name': 'nest', 'capsule': {cap_n!r}, 'as_parent': False, 'executor': 'queue', 'mapping': 'cta'}})
pl = call({{'op': 'plan', 'name': 'p2n', 'parent': 'parent', 'ngrid': {{'xpn': -16.82, 'ypn': 27.99, 'alpn': 0.0, 'xlenn': 0.16, 'ylenn': 0.11, 'mxn': 314, 'myn': 245}}}})
# 1 warmup pair
sp0 = call({{'op': 'solve_m1pos', 'name': 'parent', 'extract_plan': 'p2n'}})
sn0 = call({{'op': 'solve_m1pos', 'name': 'nest', 'apply_token': sp0['token'], 'closed': True}})
st0 = call({{'op': 'stats'}})
pairs = []
t0 = time.perf_counter()
for i in range(12):
    tp0 = time.perf_counter()
    sp = call({{'op': 'solve_m1pos', 'name': 'parent', 'extract_plan': 'p2n'}})
    sn = call({{'op': 'solve_m1pos', 'name': 'nest', 'apply_token': sp['token'], 'closed': True}})
    pairs.append({{'pair_s': round(time.perf_counter() - tp0, 6),
                  'parent_solve_ms': round(sp['solve_us'] / 1e3, 3),
                  'extract_ms': round(sp['extract_us'] / 1e3, 3),
                  'nest_in_ms': round(sn['nest_in_us'] / 1e3, 3),
                  'nest_solve_ms': round(sn['solve_us'] / 1e3, 3),
                  'parent_ac2_crc32': sp['ac2_crc32'], 'nest_ac2_crc32': sn['ac2_crc32'],
                  'bnd_written': sn['bnd_written']}})
wall_12 = time.perf_counter() - t0
st1 = call({{'op': 'stats'}})
call({{'op': 'shutdown'}})
srv.wait(timeout=30)
p_crcs = sorted(set(p['parent_ac2_crc32'] for p in pairs))
n_crcs = sorted(set(p['nest_ac2_crc32'] for p in pairs))
res = {{
    'ok': (st0['device_allocs'] == st1['device_allocs'] and len(p_crcs) == 1 and len(n_crcs) == 1
           and all(p['bnd_written'] == 724 for p in pairs) and rel_refused
           and lp.get('admission') == 'gpu-implemented' and ln.get('admission') == 'gpu-implemented'),
    'release_cuda_refused': rel_refused, 'release_errors': [r.get('error') for r in rel_resp],
    'effective_parent': lp.get('effective'), 'effective_nest': ln.get('effective'),
    'device': hello.get('device'),
    'pairs_count': len(pairs),
    'total_wall_s': round(wall_12, 6),
    'per_pair_mean_s': round(wall_12 / 12.0, 6),
    'per_pair_median_s': round(sorted(p['pair_s'] for p in pairs)[6], 6),
    'allocs_before': st0['device_allocs'], 'allocs_after': st1['device_allocs'],
    'parent_ac2_crc32': p_crcs[0], 'nest_ac2_crc32': n_crcs[0],
    'parent_solve_ms_med': sorted(p['parent_solve_ms'] for p in pairs)[6],
    'extract_ms_med': sorted(p['extract_ms'] for p in pairs)[6],
    'nest_in_ms_med': sorted(p['nest_in_ms'] for p in pairs)[6],
    'nest_solve_ms_med': sorted(p['nest_solve_ms'] for p in pairs)[6],
    'pairs': pairs,
}}
with open({p4_json!r}, 'w') as outf:
    json.dump(res, outf, indent=2, sort_keys=True)
print(json.dumps({{k: res[k] for k in ('ok', 'release_cuda_refused', 'total_wall_s', 'per_pair_mean_s', 'allocs_before', 'allocs_after', 'parent_ac2_crc32', 'nest_ac2_crc32')}}))
sys.exit(0 if res['ok'] else 1)
""")

    tspecs = [
        ("p1_har_strict", f"{shq(bench)} {shq(cap_h)} --backend cuda --executor queue --mapping cta --warmup 1 --runs 3 --json {shq(j('p1_har_strict'))}", j("p1_har_strict")),
        ("p1_har_prod", f"{shq(bench_prod)} {shq(cap_h)} --backend cuda --executor queue --mapping cta --warmup 1 --runs 3 --json {shq(j('p1_har_prod'))}", j("p1_har_prod")),
        ("p1_cp_strict", f"{shq(bench)} {shq(cap_p)} --backend cuda --executor queue --mapping cta --warmup 1 --runs 3 --json {shq(j('p1_cp_strict'))}", j("p1_cp_strict")),
        ("p1_cp_prod", f"{shq(bench_prod)} {shq(cap_p)} --backend cuda --executor queue --mapping cta --warmup 1 --runs 3 --json {shq(j('p1_cp_prod'))}", j("p1_cp_prod")),
        ("p1_cn_strict", f"{shq(bench)} {shq(cap_n)} --backend cuda --executor queue --mapping cta --warmup 1 --runs 3 --json {shq(j('p1_cn_strict'))}", j("p1_cn_strict")),
        ("p1_cn_prod", f"{shq(bench_prod)} {shq(cap_n)} --backend cuda --executor queue --mapping cta --warmup 1 --runs 3 --json {shq(j('p1_cn_prod'))}", j("p1_cn_prod")),
        ("p2_har_b8_strict", f"{shq(bench)} {shq(cap_h)} --backend cuda --executor queue --mapping cta --batch 8 --distinct-forcing --warmup 1 --runs 3 --json {shq(j('p2_har_b8_strict'))}", j("p2_har_b8_strict")),
        ("p2_har_b8_prod", f"{shq(bench_prod)} {shq(cap_h)} --backend cuda --executor queue --mapping cta --batch 8 --distinct-forcing --warmup 1 --runs 3 --json {shq(j('p2_har_b8_prod'))}", j("p2_har_b8_prod")),
        ("p2_cp_b8_strict", f"{shq(bench)} {shq(cap_p)} --backend cuda --executor queue --mapping cta --batch 8 --distinct-forcing --warmup 1 --runs 2 --json {shq(j('p2_cp_b8_strict'))}", j("p2_cp_b8_strict")),
        ("p2_cp_b8_prod", f"{shq(bench_prod)} {shq(cap_p)} --backend cuda --executor queue --mapping cta --batch 8 --distinct-forcing --warmup 1 --runs 2 --json {shq(j('p2_cp_b8_prod'))}", j("p2_cp_b8_prod")),
        ("p4_serve_12x", f"python3 {shq(p4_py)}", p4_json),
    ]
    wrc, crc, logs, _ = g.gpu("timings_p1_p2_p4", [x[1] for x in tspecs], timeout=360, outputs=[x[2] for x in tspecs])
    summary = {"commit": g.commit, "serial_wall_s": g.serial_wall, "runs": {}}
    all_ok = wrc == 0
    for i, (tag, _, jp) in enumerate(tspecs):
        d, err = load_strict_file(jp)
        ok = wrc == 0 and crc[i] == 0 and d is not None and d.get("ok") is True
        if tag.startswith("p2_"):
            ok = ok and d.get("distinct_forcing") is True and d.get("unique_case_crcs") == 8
        all_ok = all_ok and ok
        summary["runs"][tag] = d or {"rc": crc[i], "err": err, "tail": tail(logs[i])}
    # Compute paired speedups vs serial
    sp = {}
    for dk, p1k in (("haringvliet01", "p1_har_strict"), ("canairy_parent", "p1_cp_strict"), ("canairy_nest", "p1_cn_strict")):
        sw = g.serial_wall.get(dk, 0.0)
        gm = (summary["runs"].get(p1k) or {}).get("median_s", 0.0)
        if sw > 0 and gm > 0:
            sp[p1k] = round(sw / gm, 2)
    p4_t = (summary["runs"].get("p4_serve_12x") or {}).get("total_wall_s", 0.0)
    pair_ser = g.serial_wall.get("canairy_parent", 0.0) + g.serial_wall.get("canairy_nest", 0.0)
    if pair_ser > 0 and p4_t > 0:
        sp["p4_12x_vs_12x_serial"] = round((12.0 * pair_ser) / p4_t, 2)
    summary["speedups"] = sp
    tpath = g.w("timing_m1pos.json")
    with open(tpath, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, sort_keys=True)
    g.check("timings.p1_p2_distinct8_p4_warm12x", all_ok, {"speedups": sp, "p4_total_wall_s": p4_t, "file": tpath})

    # Critic §3.3: shipped kMutants=false release kernels (m1pos_bench links release swgcore / swgcore_prod) must give
    # EXACTLY the per-case final AC2 CRC of the validated lockstep run of the same profile.
    ties, tie_ok = {}, True
    for case, short in (("haringvliet01", "har"), ("canairy_parent", "cp"), ("canairy_nest", "cn")):
        for prof, lj in (("strict", "v2.cuda.queue"), ("prod", "v2.cuda.prod_diag")):
            ld, _ = load_strict_file(g.w("json", f"{case}.{lj}.json"))
            bd = summary["runs"].get(f"p1_{short}_{prof}") or {}
            want = (ld or {}).get("final_ac2_crc32")
            got = (bd.get("case_ac2_crc32") or [None])[0]
            ties[f"{case}.{prof}"] = {"lockstep": want, "release_bench": got}
            tie_ok = tie_ok and want is not None and got == want
    g.check("timings.release_bench_b1_crc_eq_lockstep_strict_and_prod", wrc == 0 and tie_ok, ties)
    p4 = summary["runs"].get("p4_serve_12x") or {}
    lp_crc = (load_strict_file(g.w("json", "canairy_parent.v2.cuda.queue.json"))[0] or {}).get("final_ac2_crc32")
    ln_crc = (load_strict_file(g.w("json", "canairy_nest.v2.cuda.queue.json"))[0] or {}).get("final_ac2_crc32")
    g.check("timings.p4_serve_crc_eq_lockstep_and_release_cuda_refuses",
            wrc == 0 and p4.get("ok") is True and p4.get("release_cuda_refused") is True and lp_crc is not None
            and p4.get("parent_ac2_crc32") == lp_crc and p4.get("nest_ac2_crc32") == ln_crc,
            {"p4_parent": p4.get("parent_ac2_crc32"), "lockstep_parent": lp_crc, "p4_nest": p4.get("nest_ac2_crc32"),
             "lockstep_nest": ln_crc, "release_cuda_refused": p4.get("release_cuda_refused"),
             "release_errors": p4.get("release_errors")})


def finish_case(g, case, n0, m0, done, ser_wall):
    rec = {
        "commit": g.commit,
        "serial_wall_s": ser_wall,
        "checks": g.checks[n0:],
        "mutants": {k: v for k, v in g.mutants.items() if k not in m0},
    }
    rec["pass"] = all(c["pass"] for c in rec["checks"]) and all(m["killed"] for m in rec["mutants"].values())
    with open(done, "w", encoding="utf-8") as f:
        json.dump(rec, f, indent=2, sort_keys=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--keep", action="store_true")
    ap.add_argument("--skip", default="")
    ap.add_argument("--label", default=LANE, help="GPU-lock label (default: lane name)")
    ap.add_argument("--attest-prod-host", default="", help="only run the A1 prod-host attestation on this exe and exit")
    args = ap.parse_args()
    if args.attest_prod_host:
        ok, ev = prod_host_attest(os.path.abspath(args.root), os.path.abspath(args.attest_prod_host))
        print(json.dumps({"ok": ok, "evidence": ev}, indent=1, sort_keys=True))
        return 0 if ok else 1

    skip = {s.strip() for s in args.skip.split(",") if s.strip()}
    g = Gate(args.root, args.out)
    g.label = args.label
    rc_c, commit = sh(["git", "rev-parse", "HEAD"], cwd=g.root)
    rc_d, st = sh(["git", "status", "--porcelain"], cwd=g.root)
    g.commit = commit.strip() if rc_c == 0 else "unknown"
    g.dirty = bool(st.strip()) if rc_d == 0 else True
    if args.fresh:
        for fn in os.listdir(g.w("json")):
            if fn.endswith(".done.json"):
                os.remove(g.w("json", fn))

    t0 = time.time()
    resume = not args.fresh
    if "selftest" not in skip:
        run_selftest(g)
    if "build" not in skip:
        if not step_oracle_and_build(g):
            sys.exit(1)
    if "audit" not in skip:
        step_audit_and_static(g)
    if "haringvliet" not in skip:
        run_case_haringvliet(g, resume)
    if "canairy" not in skip:
        run_case_canairy_pair(g, resume)
    if "supplementary" not in skip:
        run_case_supplementary(g, resume)
    if "canairy" not in skip:
        step_resume_tamper(g)
    if "serve" not in skip:
        step_serve_admission(g)
    if "timings" not in skip:
        step_timings_p1_p2_p4(g)

    # Clean up temporary capsules & tmp dirs after timings finish (keep <= 50 MB in <out>!)
    if not args.keep:
        rm_tree_exact(g.w("caps"))
        rm_tree_exact(g.w("tmp"))

    n_killed = sum(1 for m in g.mutants.values() if m.get("killed"))
    n_mut = len(g.mutants)
    g.check("mutants.all_14_killed", n_mut == EXPECTED_MUTANTS and n_killed == n_mut, {"killed": n_killed, "total": n_mut})
    g.check("git.tree_clean_no_skips", not g.dirty and not skip, {"commit": g.commit, "dirty": g.dirty, "skipped": sorted(skip)})
    names = [c["name"] for c in g.checks]
    exp = expected_all_checks()
    g.check("census.expected_checks_exact",
            sorted(names) == sorted(exp) and len(set(names)) == len(names),
            {"expected": len(exp), "ran": len(names), "missing": sorted(set(exp) - set(names)),
             "unexpected": sorted(set(names) - set(exp)), "duplicates": sorted({n for n in names if names.count(n) > 1})})

    gate_ok = all(c["pass"] for c in g.checks)
    out = {
        "lane": LANE,
        "label": g.label,
        "pass": gate_ok,
        "commit": g.commit,
        "dirty": g.dirty,
        "skipped": sorted(skip),
        "wall_s": round(time.time() - t0, 1),
        "checks_passed": sum(1 for c in g.checks if c["pass"]),
        "checks_total": len(g.checks),
        "mutants_killed": n_killed,
        "mutants_total": n_mut,
        "mutants": g.mutants,
        "checks": g.checks,
    }
    gpath = g.w("gate.json")
    with open(gpath, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, sort_keys=True)
    # Round-trip parse gate.json with loads_strict!
    rt, rterr = load_strict_file(gpath)
    if rt is None:
        print(f"[gate] FATAL: gate.json failed loads_strict round-trip: {rterr}", file=sys.stderr)
        return 1
    print(f"[gate] DONE pass={gate_ok} checks={out['checks_passed']}/{out['checks_total']} mutants={n_killed}/{n_mut} wall={out['wall_s']}s -> {gpath}", flush=True)
    return 0 if gate_ok else 1


if __name__ == "__main__":
    sys.exit(main())
