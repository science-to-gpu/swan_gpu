#!/usr/bin/env python3
"""Lane m1b-promote-debt checks (review m1b-m1pos-2026-12-07 §3.4 / §3.7, INBOX L23 / L27).

Run by scripts/gate_m1b_promote_debt.sh from a clean detached checkout after the cuda build; each step writes
its checks atomically to <work>/checks.<step>.jsonl (one strict-JSON object per check: name, ok, ev; a retry
REPLACES the file, so check names never duplicate) and is resumable (a step is skipped only when <step>.done is
strict JSON binding step, --sha and ok=true and agrees with checks.<step>.jsonl). Steps:
  release_env   §3.7: release libswg_host{,_prod}.so and release m1pos_session.o read no SWG_BACKEND /
                SWG_M1POS_EXECUTOR / SWG_M1POS_MAPPING (no getenv import in the object, no variable name
                strings); the validation DSOs carry the names (positive control); validation host honours an
                override (bogus executor refused, SWG_M1POS_COUNTERS_FAULT=1 abandons with "m1pos counters"),
                release host ignores both (Fortran path, byte-identical).
  admit_unit    m1pos_admit / m1pos_admit_prod (cuda) + cpu-asan m1pos_admit: rc 0, every §3.4 arm refused.
  build_host    --lib: unknown name rc 2, name/file mismatch rc 2, missing file rc 1, --lib swg_host links
                libswg_host.so, --lib swg_host_prod links libswg_host_prod.so (DT_NEEDED, ldd, fingerprint,
                fp_profile of swg_run.jsonl on refrac), tests/m1pos/build_host_prod.sh still passes, and the
                fail-first witness: the pre-fix base's (PREFIX_BASE) build_host.sh given the prod DSO links the
                STRICT DSO.
  decks         per deck: serial oracle + release hosted run (capsule), byte-identical outputs (compare rule of
                tests/core/gate_m0_core.py), capsule BNAUT / NBSPEC readback and M1-POS admission as expected.
Other modes (used by the gate; every one fails closed with a non-zero exit):
  --score        the gate verdict: strict steps.jsonl + <step>.step_ok binding, per-step check files, exact census;
                 writes <out>/gate.json atomically (allow_nan=False). The caller removes a stale gate.json first.
  --verify-gate  strict re-read of gate.json: sha == --sha, dirty is False, pass is True, all checks passed.
  --step-ok-valid NAME  rc 0 iff <work>/NAME.step_ok binds (step, sha, rc 0) AND the last steps.jsonl record of
                 NAME has rc == 0 (int) and the same sha (the gate's resume predicate == the scorer's).
  --selftest     CPU-only negative probes of the above (review m1b-promote-debt-2026-12-07 A1-A3).
Usage: test_promote_debt.py --root R --work W --serial S --sha SHA --step <name>
"""
import argparse
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile

# Immutable pre-fix base of this lane (branch point, L0199): the fail-first witnesses compile/link ITS sources,
# never the mutable ref `main` (which receives the fixed files at merge; review A3).
PREFIX_BASE = "cdb4a4983b55bb83ba45fb74f2757706fec3b035"

DECKS = {  # name: (expected BNAUT, M1-POS admission expected)
    "refrac": (0, "refuse"),            # transport-only deck: no M1b physics (m1pos refuses, transport path owns it)
    "haringvliet01": (0, "admit"),
    "canairy_parent": (1, "admit"),
    "canairy_nest": (1, "admit"),
    "m1b_sbot": (0, "admit"),
    "m1b_surf": (0, "admit"),
    "m1b_wind_cap": (0, "admit"),
    "m1b_wcap_calm": (0, "admit"),
    "m1b_nl_triad_lta": (0, "admit"),
}
BYTE_IDENTICAL_REQUIRED = ("refrac", "haringvliet01", "canairy_parent", "canairy_nest")
# build preset of the hosted executables / DSOs (the gate uses cuda; SWG_PD_PRESET=cpu is a local dry run only)
PRESET = os.environ.get("SWG_PD_PRESET", "cuda")
ENV_NAMES = ("SWG_BACKEND", "SWG_M1POS_EXECUTOR", "SWG_M1POS_MAPPING", "SWG_M1POS_COUNTERS_FAULT")


def _strict_float(s):
    v = float(s)
    if not math.isfinite(v):
        raise ValueError(f"non-finite number {s}")
    return v


def _strict_constant(s):
    raise ValueError(f"non-finite constant {s}")


def _no_dup_keys(pairs):
    d = {}
    for k, v in pairs:
        if k in d:
            raise ValueError(f"duplicate key {k}")
        d[k] = v
    return d


def loads_strict(text):
    return json.loads(text, parse_float=_strict_float, parse_constant=_strict_constant, object_pairs_hook=_no_dup_keys)


def dumps(o):
    return json.dumps(o, allow_nan=False, sort_keys=True)


def write_atomic(path, text):
    """temp file in the same directory + fsync + os.replace: a reader sees the old file or the new one, never a part."""
    d = os.path.dirname(os.path.abspath(path))
    fd, tmp = tempfile.mkstemp(prefix="." + os.path.basename(path) + ".", suffix=".tmp", dir=d)
    try:
        with os.fdopen(fd, "w") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


_KV_KEY = re.compile(r"[A-Za-z0-9_]+\Z")


def parse_kv_strict(data, allow_comments=False):
    """`key: value` lines (oracle_pin.txt, *.fingerprint). Rejects NUL / control bytes, invalid UTF-8, malformed
    lines and duplicate keys (never last-wins). allow_comments: '#' lines and blank lines are skipped."""
    if isinstance(data, str):
        data = data.encode("utf-8")
    if b"\x00" in data:
        raise ValueError("NUL byte")
    text = data.decode("utf-8")  # strict: invalid UTF-8 raises UnicodeDecodeError (a ValueError)
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    d = {}
    for i, ln in enumerate(lines, 1):
        if any(ord(ch) < 0x20 or ord(ch) == 0x7f for ch in ln):
            raise ValueError(f"line {i}: control byte")
        if allow_comments and (ln == "" or ln.startswith("#")):
            continue
        if ": " not in ln:
            raise ValueError(f"line {i}: malformed (no ': ')")
        k, v = ln.split(": ", 1)
        if not _KV_KEY.match(k):
            raise ValueError(f"line {i}: malformed key {k!r}")
        if k in d:
            raise ValueError(f"line {i}: duplicate key {k}")
        d[k] = v
    if not d:
        raise ValueError("no keys")
    return d


def read_kv_strict(path, allow_comments=False):
    with open(path, "rb") as f:
        return parse_kv_strict(f.read(), allow_comments)


def checks_path(work, step):
    return os.path.join(work, f"checks.{step}.jsonl")


def read_checks(work, step):
    """strict per-step check file -> list of records (raises on any malformed line / record)."""
    out = []
    with open(checks_path(work, step)) as f:
        for ln in f:
            if not ln.strip():
                continue
            d = loads_strict(ln)
            if not (isinstance(d, dict) and isinstance(d.get("name"), str) and type(d.get("ok")) is bool and "ev" in d):
                raise ValueError(f"malformed check record in {checks_path(work, step)}")
            out.append(d)
    return out


def done_valid(work, step, sha):
    """<step>.done must be strict JSON binding (step, sha, ok=True) and list exactly the names of
    checks.<step>.jsonl, all of which passed. A bare / stale / foreign .done is not a resume token."""
    try:
        with open(os.path.join(work, f"{step}.done")) as f:
            d = loads_strict(f.read())
        if not (isinstance(d, dict) and d.get("step") == step and d.get("sha") == sha and d.get("ok") is True
                and isinstance(d.get("checks"), list) and d["checks"]):
            return False
        cs = read_checks(work, step)
        return [c["name"] for c in cs] == d["checks"] and all(c["ok"] is True for c in cs)
    except (OSError, ValueError):
        return False


def read_steps(work, sha):
    """strict steps.jsonl -> {step: last record}. Every record: dict, str step, sha == sha, int (not bool) rc.
    Raises on anything else (the scorer then crashes = fails closed; the gate never keeps a stale verdict)."""
    steps = {}
    with open(os.path.join(work, "steps.jsonl")) as f:
        for ln in f:
            if not ln.strip():
                continue
            d = loads_strict(ln)
            if not (isinstance(d, dict) and isinstance(d.get("step"), str) and d.get("sha") == sha and type(d.get("rc")) is int):
                raise ValueError(f"malformed steps.jsonl record {ln.strip()[:200]}")
            steps[d["step"]] = d  # retries append: the LAST record of a step is its current state
    return steps


def step_ok_valid(work, step, sha, steps):
    """resume + scoring predicate: steps.jsonl rc == 0 (exact int) AND <step>.step_ok binds (step, sha, rc 0)."""
    rec = steps.get(step)
    if not (isinstance(rec, dict) and type(rec.get("rc")) is int and rec["rc"] == 0 and rec.get("sha") == sha):
        return False
    try:
        with open(os.path.join(work, f"{step}.step_ok")) as f:
            d = loads_strict(f.read())
    except (OSError, ValueError):
        return False
    return isinstance(d, dict) and d.get("step") == step and d.get("sha") == sha and type(d.get("rc")) is int and d["rc"] == 0


def sh(cmd, env=None, timeout=3600, cwd=None):
    e = dict(os.environ)
    for k in ENV_NAMES + ("SWG_ADMIT", "SWG_FALLBACK", "SWG_CAPSULE", "SWG_CAPSULE_MAX"):
        e.pop(k, None)
    e["LC_ALL"] = "C"
    if env:
        e.update(env)
    try:
        p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=e, timeout=timeout, cwd=cwd)
        return p.returncode, p.stdout
    except subprocess.TimeoutExpired as ex:
        return 124, (ex.stdout or "") if isinstance(ex.stdout, str) else ""


def tail(s, n=400):
    return s[-n:] if s else ""


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


class T:
    def __init__(self, a):
        self.root, self.work, self.serial = os.path.realpath(a.root), os.path.realpath(a.work), a.serial
        self.cpus = os.environ.get("SWG_CPUS", "")
        self.step = a.step
        self.sha = a.sha
        self.checks = []
        os.makedirs(self.work, exist_ok=True)

    def p(self, *x):
        return os.path.join(self.root, *x)

    def w(self, *x):
        return os.path.join(self.work, *x)

    def pin(self):
        return (["taskset", "-c", self.cpus] if self.cpus else []) + ["nice", "-n", "19"]

    def check(self, name, ok, ev):
        self.checks.append({"name": f"{self.step}.{name}", "ok": bool(ok), "ev": ev})
        print(("PASS " if ok else "FAIL ") + f"{self.step}.{name}", flush=True)

    def rm(self, path):
        path = os.path.realpath(path)
        if not path.startswith(self.work + os.sep):
            raise RuntimeError(f"refusing to delete {path} outside {self.work}")
        if os.path.isdir(path) and not os.path.islink(path):
            shutil.rmtree(path)
        elif os.path.lexists(path):
            os.remove(path)

    def finish(self):
        """replace checks.<step>.jsonl atomically (a retry never appends a second copy of a check name), then write
        the sha-bound .done only when every check passed; a stale .done of an earlier attempt is removed first."""
        names = [c["name"] for c in self.checks]
        dup = sorted({n for n in names if names.count(n) > 1})
        if dup:
            self.checks.append({"name": f"{self.step}.unique_check_names", "ok": False, "ev": {"duplicates": dup}})
            names.append(f"{self.step}.unique_check_names")
        done = self.w(f"{self.step}.done")
        if os.path.lexists(done):
            os.remove(done)
        write_atomic(checks_path(self.work, self.step), "".join(dumps(c) + "\n" for c in self.checks))
        ok = bool(self.checks) and all(c["ok"] for c in self.checks)
        if ok:
            write_atomic(done, dumps({"step": self.step, "sha": self.sha, "ok": True, "checks": names}) + "\n")
        return ok


def run_host(t, exe, case, out, env):
    """tests/m1a/run_host.sh (stages the deck, pinned + timeout); returns rc."""
    rc, o = sh([t.p("tests", "m1a", "run_host.sh"), exe, case, out], env=env, timeout=4000)
    return rc, o


def run_serial(t, case, out):
    """the pinned serial oracle through the same runner (same staging, console.log / stderr.txt capture)."""
    return run_host(t, os.path.realpath(t.serial), case, out, {})


def compare(t, ref, test):
    sys.path.insert(0, t.p("tests", "core"))
    import gate_m0_core as G  # noqa: E402  (compare rule of the m0-core gate; PRINT by the ' SWG: ' rule)
    return G.compare_run_dirs(ref, test)


def run_records(run_dir):
    rr = os.path.join(run_dir, "swg_run.jsonl")
    if not os.path.exists(rr):
        return []
    return [loads_strict(ln) for ln in open(rr) if ln.strip()]


def P_load_compile_command(build_dir, obj_suffix):
    cmds = loads_strict(open(os.path.join(build_dir, "compile_commands.json")).read())
    for c in cmds:
        if c.get("output", "").endswith(obj_suffix) or (" " + obj_suffix) in c.get("command", "") or \
                ("/" + obj_suffix) in c.get("command", ""):
            return c
    raise KeyError(f"no compile command for {obj_suffix}")


# --------------------------------------------------------------------------------------------- steps
def step_release_env(t):
    bc = t.p("build", PRESET)
    libs = {"rel_strict": os.path.join(bc, "libswg_host.so"), "rel_prod": os.path.join(bc, "libswg_host_prod.so"),
            "val_strict": os.path.join(bc, "val", "libswg_host.so"), "val_prod": os.path.join(bc, "val", "libswg_host_prod.so")}
    for k, lib in libs.items():
        if not os.path.exists(lib):
            t.check(f"{k}.exists", False, {"lib": lib})
            continue
        rc, o = sh(["strings", "-a", lib], timeout=300)
        found = {n: (n in o.split("\n")) or bool(re.search(r"(^|[^A-Z_])" + n + r"($|[^A-Z_])", o)) for n in ENV_NAMES[1:]}
        if k.startswith("rel"):
            t.check(f"{k}.no_m1pos_env_names", rc == 0 and not any(found.values()), {"lib": lib, "found": found})
        else:
            t.check(f"{k}.m1pos_env_names_present_positive_control", rc == 0 and all(found.values()), {"lib": lib, "found": found})
    # release m1pos_session objects: no getenv import, no variable names at all
    objs = []
    for d, _, fs in os.walk(os.path.join(bc, "CMakeFiles")):
        for f in fs:
            if f == "m1pos_session.cpp.o":
                objs.append(os.path.join(d, f))
    t.check("m1pos_session_objects_found", len(objs) >= 2, {"objs": objs})
    for ob in objs:
        rc1, nm = sh(["nm", "-uC", ob], timeout=120)
        rc2, st = sh(["strings", "-a", ob], timeout=120)
        getenv = [ln.strip() for ln in nm.splitlines() if re.search(r"\b(secure_)?getenv\b", ln)]
        names = [n for n in ENV_NAMES if n in st]
        tgt = next((c for c in ob.split(os.sep) if c.endswith(".dir")), ob)  # CMake target dir: swgcore.dir, swgcore_prod.dir
        t.check(f"object.{tgt}.no_getenv_no_names",
                rc1 == 0 and rc2 == 0 and not getenv and not names, {"obj": ob, "getenv": getenv, "names": names})

    # fail-first witness: the pre-fix base's m1pos_session.cpp compiled with the release flags of this build reads the env
    ev = {}
    try:
        cc = P_load_compile_command(bc, "swgcore.dir/src/abi/m1pos_session.cpp.o")
        rc0, src = sh(["git", "-C", t.root, "show", f"{PREFIX_BASE}:src/abi/m1pos_session.cpp"], timeout=60)
        ff = t.w("failfirst_main_session")
        os.makedirs(ff, exist_ok=True)
        with open(os.path.join(ff, "m1pos_session_main.cpp"), "w") as f:
            f.write(src)
        obj, srcf = os.path.join(ff, "main.o"), os.path.join(ff, "m1pos_session_main.cpp")
        cmd = re.sub(r" -MD\b| -MT \S+| -MF \S+", "", cc["command"])
        cmd = re.sub(r" -o \S+", " -o " + obj, cmd)
        cmd = re.sub(r" -c \S+", " -c " + srcf, cmd)
        assert rc0 == 0 and "getenv" in src, "pre-fix base source"
        rc1, o1 = sh(t.pin() + ["bash", "-c", cmd], timeout=900, cwd=cc["directory"])
        _, nm = sh(["nm", "-uC", os.path.join(ff, "main.o")], timeout=60)
        _, st = sh(["strings", "-a", os.path.join(ff, "main.o")], timeout=60)
        ev = {"git_rc": rc0, "cc_rc": rc1, "getenv": [ln.strip() for ln in nm.splitlines() if "getenv" in ln],
              "names": [n for n in ENV_NAMES if n in st], "tail": tail(o1) if rc1 else ""}
        t.rm(ff)
    except (OSError, ValueError, KeyError, IndexError, AssertionError) as ex:
        ev = {"error": str(ex)}
    t.check("failfirst.base_object_reads_env", ev.get("cc_rc") == 0 and ev.get("getenv") and
            {"SWG_BACKEND", "SWG_M1POS_EXECUTOR", "SWG_M1POS_MAPPING"} <= set(ev.get("names") or []), ev)

    # behaviour: validation host honours the hooks, release host ignores them
    val_host, rel_host = os.path.join(bc, "val", "host", "swangpu"), os.path.join(bc, "host", "swangpu")
    case = "m1b_wind_cap"
    base = {"SWG_ADMIT": "implemented", "SWG_FALLBACK": "none", "SWG_BACKEND": "cpu"}
    runs = {
        "val_bogus_executor": (val_host, dict(base, SWG_M1POS_EXECUTOR="bogus")),
        "val_counters_fault": (val_host, dict(base, SWG_M1POS_COUNTERS_FAULT="1")),
        "val_cpu_levels_control": (val_host, dict(base)),
        # release: SWG_ADMIT and the hooks are ignored (no provider) -> Fortran path; SWG_FALLBACK stays default
        "rel_counters_fault_ignored": (rel_host, {"SWG_ADMIT": "implemented", "SWG_BACKEND": "cpu",
                                                  "SWG_M1POS_COUNTERS_FAULT": "1", "SWG_M1POS_EXECUTOR": "bogus"}),
    }
    res = {}
    for k, (exe, env) in runs.items():
        out = t.w(f"env_{k}")
        rc, o = run_host(t, exe, case, out, env)
        recs = []
        try:
            recs = run_records(out)
        except ValueError as ex:
            recs = [{"parse_error": str(ex)}]
        disp = [r for r in recs if r.get("type") == "dispatch"]
        txt = json.dumps(disp)
        res[k] = {"rc": rc, "norm_end": os.path.exists(os.path.join(out, "norm_end")), "ndisp": len(disp),
                  "backends": [r.get("backend") for r in disp], "hooks": [r.get("hooks") for r in disp],
                  "counters_reason": "m1pos counters" in txt or "m1pos counters" in o or "case index out of range" in txt,
                  "executor_reason": "bogus" in txt or "bogus" in o, "tail": tail(o, 300) if rc != 0 else ""}
        if k == "rel_counters_fault_ignored":
            ser = t.w("env_serial")
            src, so = run_serial(t, case, ser)
            cmp_ = compare(t, ser, out) if src == 0 else {"identical": False, "serial_rc": src}
            res[k]["identical_to_serial"] = bool(cmp_.get("identical"))
            res[k]["cmp"] = {kk: cmp_.get(kk) for kk in ("missing", "extra", "different", "identical")}
            t.rm(ser)
        t.rm(out)
    t.check("val.bogus_executor_refused", res["val_bogus_executor"]["rc"] != 0 and res["val_bogus_executor"]["executor_reason"],
            res["val_bogus_executor"])
    t.check("val.counters_fault_fails_closed", res["val_counters_fault"]["rc"] != 0 and res["val_counters_fault"]["counters_reason"],
            res["val_counters_fault"])
    t.check("val.cpu_control_solves_on_device_path", res["val_cpu_levels_control"]["rc"] == 0
            and res["val_cpu_levels_control"]["backends"] and all(b == "cpu" for b in res["val_cpu_levels_control"]["backends"]),
            res["val_cpu_levels_control"])
    # L0243: strict release now admits haringvliet01 on device (cuda/cpu) while still ignoring SWG_M1POS_COUNTERS_FAULT
    r = res["rel_counters_fault_ignored"]
    t.check("rel.hooks_ignored_fortran_path_byte_identical", r["rc"] == 0 and r["norm_end"] and r.get("identical_to_serial") is True
            and bool(r["backends"]) and all(b in ("cuda", "cpu") for b in r["backends"]) and not r["counters_reason"], r)


def step_admit_unit(t):
    for k, exe in (("strict", t.p("build", PRESET, "m1pos_admit")), ("prod", t.p("build", PRESET, "m1pos_admit_prod")),
                   ("asan", t.p("build", "cpu-asan", "m1pos_admit"))):
        rc, o = sh([exe], timeout=600)
        arms = []
        final = None
        for ln in o.splitlines():
            if ln.startswith("{"):
                try:
                    d = loads_strict(ln)
                except ValueError:
                    continue
                if "arm" in d:
                    arms.append(d)
                elif "failures" in d:
                    final = d
        t.check(f"{k}.pass_all_arms_refused", rc == 0 and final is not None and final.get("ok") is True and len(arms) == 9
                and all(a.get("refused") is True for a in arms),
                {"rc": rc, "arms": arms, "final": final, "tail": tail(o, 800) if rc != 0 else ""})


def readelf_needed(exe):
    _, o = sh(["readelf", "-d", exe], timeout=60)
    return re.findall(r"Shared library: \[(libswg_host[^\]]*)\]", o)


def ldd_resolved(exe, soname):
    _, o = sh(["ldd", exe], timeout=60)
    m = re.search(r"^\s*" + re.escape(soname) + r" => (\S+)", o, re.M)
    return os.path.realpath(m.group(1)) if m else None


def fingerprint(path):
    """strict KV fingerprint: (dict, error). Duplicate / malformed / missing -> ({}, reason)."""
    try:
        return read_kv_strict(path), None
    except (OSError, ValueError) as ex:
        return {}, f"{type(ex).__name__}: {ex}"


def step_build_host(t):
    bh = t.p("host", "build_host.sh")
    val = t.p("build", PRESET, "val")
    strict_lib, prod_lib = os.path.join(val, "libswg_host.so"), os.path.join(val, "libswg_host_prod.so")
    bw = t.w("bh", "build")
    os.makedirs(bw, exist_ok=True)
    # fail-closed argument handling (no build happens)
    rc, o = sh([bh, "--lib", "swg_host_debug", t.root, os.path.join(bw, "x", "host"), strict_lib], timeout=120)
    t.check("unknown_lib_rc2", rc == 2 and "unknown --lib" in o, {"rc": rc, "out": tail(o)})
    rc, o = sh([bh, "--lib", "swg_host_prod", t.root, os.path.join(bw, "x", "host"), strict_lib], timeout=120)
    t.check("lib_file_mismatch_rc2", rc == 2 and "library file is libswg_host.so" in o, {"rc": rc, "out": tail(o)})
    rc, o = sh([bh, "--lib", "swg_host", t.root, os.path.join(bw, "x", "host"), os.path.join(bw, "nonexistent", "libswg_host.so")], timeout=120)
    t.check("missing_lib_rc1", rc == 1 and "missing library" in o, {"rc": rc, "out": tail(o)})
    t.check("no_build_dir_created_by_refusals", not os.path.exists(os.path.join(bw, "x")), {})

    cases = {"strict": (["--lib", "swg_host"], strict_lib, "libswg_host.so", "strict"),
             "prod": (["--lib", "swg_host_prod"], prod_lib, "libswg_host_prod.so", "prod")}
    for k, (flag, lib, soname, prof) in cases.items():
        out = os.path.join(bw, k, "host")
        rc, o = sh(t.pin() + [bh] + flag + [t.root, out, lib], timeout=1800)
        exe = os.path.join(out, "swangpu")
        ev = {"rc": rc, "tail": tail(o) if rc != 0 else ""}
        if rc == 0:
            ev["needed"] = readelf_needed(exe)
            ev["ldd"] = ldd_resolved(exe, soname)
            fp, ev["fp_error"] = fingerprint(exe + ".fingerprint")
            ev["fp_linked_lib"] = fp.get("linked_lib")
            ev["fp_lib_sha_ok"] = fp.get("libswg_host_sha256") == sha256(lib)
            rd = t.w(f"bh_run_{k}")
            rrc, ro = run_host(t, exe, "refrac", rd, {})
            try:
                recs = run_records(rd)
            except ValueError as ex:
                recs = [{"parse_error": str(ex)}]
            ev["run_rc"] = rrc
            ev["run_fp_profile"] = [r.get("fp_profile") for r in recs if r.get("type") == "run"]
            ev["binary"] = sorted({str(r.get("binary")) for r in recs if r.get("type") == "dispatch"})
            t.rm(rd)
        t.check(f"{k}.links_{soname}", rc == 0 and ev.get("needed") == [soname] and ev.get("ldd") == os.path.realpath(lib)
                and ev.get("fp_linked_lib") == soname and ev.get("fp_lib_sha_ok") is True and ev.get("fp_error") is None, ev)
        t.check(f"{k}.run_record_fp_profile_{prof}", rc == 0 and ev.get("run_rc") == 0 and ev.get("run_fp_profile") == [prof], ev)
        t.rm(os.path.join(bw, k))

    # backward compatibility: tests/m1pos/build_host_prod.sh (prod DSO path, no --lib) still builds + attests
    out = os.path.join(bw, "compat", "host")
    rc, o = sh(t.pin() + [t.p("tests", "m1pos", "build_host_prod.sh"), t.root, out, prod_lib], timeout=1800)
    exe = os.path.join(out, "swangpu")
    ev = {"rc": rc, "tail": tail(o) if rc != 0 else ""}
    if rc == 0:
        ev["needed"] = readelf_needed(exe)
        fp, ev["fp_error"] = fingerprint(exe + ".fingerprint")
        ev["fp_linked_lib"] = fp.get("linked_lib")
    t.check("compat.build_host_prod_sh", rc == 0 and ev.get("needed") == ["libswg_host_prod.so"]
            and ev.get("fp_linked_lib") == "libswg_host_prod.so" and ev.get("fp_error") is None, ev)
    t.rm(os.path.join(bw, "compat"))

    # fail-first witness: the pre-fix base's build_host.sh given the prod DSO links -lswg_host = the STRICT DSO (INBOX A1)
    mdir = t.w("bh", "mainroot")
    os.makedirs(os.path.join(mdir, "host"), exist_ok=True)
    rc0, txt = sh(["git", "-C", t.root, "show", f"{PREFIX_BASE}:host/build_host.sh"], timeout=60)
    ev = {"git_show_rc": rc0}
    if rc0 == 0:
        mbh = os.path.join(mdir, "host", "build_host.sh")
        with open(mbh, "w") as f:
            f.write(txt)
        os.chmod(mbh, 0o755)
        for n in ("scripts", "external", "oracle"):
            os.symlink(t.p(n), os.path.join(mdir, n))
        shutil.copytree(t.p("host", "src"), os.path.join(mdir, "host", "src"))
        shutil.copytree(t.p("host", "patches"), os.path.join(mdir, "host", "patches"))
        out = os.path.join(bw, "main", "host")
        rc, o = sh(t.pin() + [mbh, mdir, out, prod_lib], timeout=1800)
        ev.update({"rc": rc, "tail": tail(o) if rc != 0 else ""})
        if rc == 0:
            ev["needed"] = readelf_needed(os.path.join(out, "swangpu"))
    t.check("failfirst.base_links_strict_for_prod_path", ev.get("rc") == 0 and ev.get("needed") == ["libswg_host.so"], ev)
    t.rm(t.w("bh"))


def step_deck(t, case):
    bnaut_want, adm_want = DECKS[case]
    rel_host = t.p("build", PRESET, "host", "swangpu")
    capp = t.w(f"cap_{case}")
    hosted, ser = t.w(f"hosted_{case}"), t.w(f"serial_{case}")
    rc, o = run_host(t, rel_host, case, hosted, {"SWG_CAPSULE": capp, "SWG_CAPSULE_MAX": "1"})
    capf = capp + ".0001.swgc"
    t.check("hosted_normal_end", rc == 0 and os.path.exists(capf), {"rc": rc, "tail": tail(o) if rc != 0 else ""})
    ev = {}
    for k, exe in (("strict", t.p("build", PRESET, "m1pos_admit")), ("prod", t.p("build", PRESET, "m1pos_admit_prod"))):
        arc, ao = sh([exe, "--capsule", capf, "--expect", adm_want], timeout=300)
        d = None
        for ln in ao.splitlines():
            if ln.startswith("{"):
                try:
                    d = loads_strict(ln)
                except ValueError as ex:
                    d = {"parse_error": str(ex)}
        ev[k] = {"rc": arc, "rec": d, "tail": tail(ao) if d is None else ""}
    s = (ev["strict"]["rec"] or {})
    t.check(f"capsule.bnaut_{bnaut_want}", s.get("have_bnaut") is True and s.get("bnaut") == bnaut_want, s)
    t.check("capsule.nbspec_exported", s.get("have_nbspec") is True and isinstance(s.get("nbspec"), int) and s["nbspec"] >= 0, s)
    t.check(f"m1pos.{adm_want}_strict_and_prod", all(ev[k]["rc"] == 0 and (ev[k]["rec"] or {}).get("ok") is True for k in ev)
            and (ev["prod"]["rec"] or {}).get("fp_profile") == "prod", ev)
    src, so = run_serial(t, case, ser)
    cmp_ = compare(t, ser, hosted) if (src == 0 and rc == 0) else {"identical": False}
    recs = []
    try:
        recs = run_records(hosted)
    except ValueError as ex:
        recs = [{"parse_error": str(ex)}]
    disp = [r for r in recs if r.get("type") == "dispatch"]
    cev = {"serial_rc": src, "cmp": {k: cmp_.get(k) for k in ("files", "missing", "extra", "different", "identical")},
           "backends": [r.get("backend") for r in disp], "serial_tail": tail(so) if src != 0 else ""}
    t.check("hosted_fortran_fallback_byte_identical_to_serial", src == 0 and rc == 0 and cmp_.get("identical") is True, cev)
    for pth in (hosted, ser, capf):
        if os.path.lexists(pth):
            t.rm(pth)


# --------------------------------------------------------------------------------------------- verdict
BUILD_STEPS = ["build_cuda", "build_cpu", "build_asan"]
PD_STEPS = ["admit_unit", "release_env", "build_host"] + ["deck_" + d for d in DECKS]
EXPECTED_STEPS = (["selftest"] + BUILD_STEPS + ["ctest_cuda", "unit_cpu", "unit_asan", "audit_release", "oracle_serial"]
                  + ["pd_" + s for s in PD_STEPS] + ["xytst"])


def expected_pd():
    e = ["admit_unit.strict.pass_all_arms_refused", "admit_unit.prod.pass_all_arms_refused", "admit_unit.asan.pass_all_arms_refused",
         "release_env.rel_strict.no_m1pos_env_names", "release_env.rel_prod.no_m1pos_env_names",
         "release_env.val_strict.m1pos_env_names_present_positive_control", "release_env.val_prod.m1pos_env_names_present_positive_control",
         "release_env.m1pos_session_objects_found", "release_env.failfirst.base_object_reads_env",
         "release_env.val.bogus_executor_refused", "release_env.val.counters_fault_fails_closed",
         "release_env.val.cpu_control_solves_on_device_path", "release_env.rel.hooks_ignored_fortran_path_byte_identical",
         "build_host.unknown_lib_rc2", "build_host.lib_file_mismatch_rc2", "build_host.missing_lib_rc1",
         "build_host.no_build_dir_created_by_refusals", "build_host.strict.links_libswg_host.so",
         "build_host.strict.run_record_fp_profile_strict", "build_host.prod.links_libswg_host_prod.so",
         "build_host.prod.run_record_fp_profile_prod", "build_host.compat.build_host_prod_sh",
         "build_host.failfirst.base_links_strict_for_prod_path"]
    for d, (bn, adm) in DECKS.items():
        e += [f"deck_{d}.hosted_normal_end", f"deck_{d}.capsule.bnaut_{bn}", f"deck_{d}.capsule.nbspec_exported",
              f"deck_{d}.m1pos.{adm}_strict_and_prod", f"deck_{d}.hosted_fortran_fallback_byte_identical_to_serial"]
    return e


def score(root, work, out, sha, dirty, serial):
    """the gate verdict. Raises (no gate.json written) on a malformed steps.jsonl; otherwise writes gate.json
    atomically and returns the dict. Never reads a pre-existing gate.json."""
    steps = read_steps(work, sha)
    checks = {}

    def add(name, ok, ev):
        checks[name] = {"ok": bool(ok), "ev": ev}

    def lf(p):
        with open(p) as f:
            return loads_strict(f.read())

    for s in EXPECTED_STEPS:
        ok = step_ok_valid(work, s, sha, steps)
        ev = {"record": steps.get(s), "step_ok_bound": ok}
        if s.startswith("pd_"):
            ev["done_valid"] = done_valid(work, s[3:], sha)
            ok = ok and ev["done_valid"]
        add("step." + s, ok, ev)
    # build logs: zero compiler warnings (presets are -Werror; nvcc's sm_61 deprecation note is the only exemption)
    for s in BUILD_STEPS:
        p = os.path.join(work, s + ".log")
        txt = open(p, errors="replace").read() if os.path.exists(p) else ""
        warn = [ln for ln in txt.splitlines() if re.search(r"\bwarning\b", ln, re.I) and "deprecated-gpu-targets" not in ln
                and "offline compilation for architectures prior" not in ln]
        add(s + ".zero_warnings", os.path.exists(p) and not warn, {"warnings": warn[:10]})
    p = os.path.join(work, "ctest_cuda.log")
    ct = open(p, errors="replace").read() if os.path.exists(p) else ""
    # ctest prints "100% tests passed out of N" when nothing failed and "P% tests passed, F tests failed out of N" otherwise
    m = re.search(r"(\d+)% tests passed(?:, (\d+) tests failed)? out of (\d+)", ct)
    add("ctest_cuda.all_pass_ge_20", bool(m) and m.group(1) == "100" and m.group(2) in (None, "0") and int(m.group(3)) >= 20,
        {"summary": m.group(0) if m else None})
    try:
        ad = lf(os.path.join(work, "audit_release.json"))
        if not isinstance(ad, dict):
            raise ValueError("not an object")
    except (OSError, ValueError) as ex:
        ad = {"error": str(ex)}
    add("audit_release.ok_zero_ptx_spills_mutants", ad.get("ok") is True, {"failures": ad.get("failures"), "error": ad.get("error")})
    try:
        pin, perr = read_kv_strict(os.path.join(root, "cmake", "oracle_pin.txt"), allow_comments=True), None
    except (OSError, ValueError) as ex:
        pin, perr = {}, f"{type(ex).__name__}: {ex}"
    ssha = sha256(serial) if os.path.isfile(serial) else None
    add("oracle.serial_is_pinned", perr is None and ssha is not None and ssha == pin.get("exe_sha256"),
        {"sha256": ssha, "pin": pin.get("exe_sha256"), "pin_error": perr})
    # per-step check files (pd_* steps only; a retried step replaced its file, so names are unique by construction,
    # and a duplicate or a foreign-prefixed name is still detected here)
    pdc, dups, foreign, errs = {}, [], [], {}
    for st in PD_STEPS:
        if not os.path.exists(checks_path(work, st)):
            continue
        try:
            recs = read_checks(work, st)
        except (OSError, ValueError) as ex:
            errs[st] = str(ex)
            continue
        for d in recs:
            if not d["name"].startswith(st + "."):
                foreign.append(d["name"])
            if d["name"] in pdc:
                dups.append(d["name"])
            pdc[d["name"]] = d
    for n, d in pdc.items():
        add("pd." + n, d["ok"], d["ev"])
    missing = [n for n in expected_pd() if n not in pdc]
    objchecks = [n for n in pdc if n.startswith("release_env.object.")]
    legacy = os.path.lexists(os.path.join(work, "checks.jsonl"))  # the old append-only file must not exist
    add("census.pd_expected_present", not missing and not dups and not foreign and not errs and not legacy and len(objchecks) >= 2,
        {"missing": missing, "duplicates": dups, "foreign": foreign, "errors": errs, "legacy_checks_jsonl": legacy,
         "object_checks": objchecks})
    try:
        xj = lf(os.path.join(work, "xytst", "gate.json"))
        if not isinstance(xj, dict):
            raise ValueError("not an object")
    except (OSError, ValueError) as ex:
        xj = {"error": str(ex)}
    add("xytst.gate_pass", xj.get("pass") is True and xj.get("checks_passed") == xj.get("checks_total") and xj.get("dirty") is False,
        {k: xj.get(k) for k in ("pass", "checks_passed", "checks_total", "mutants_killed", "mutants_total", "dirty", "error") if k in xj})
    add("checkout.clean_detached", int(dirty) == 0, {"dirty_lines": int(dirty)})
    ok = all(c["ok"] for c in checks.values())
    g = {"lane": "m1b-promote-debt", "sha": sha, "dirty": int(dirty) != 0, "pass": ok,
         "checks_total": len(checks), "checks_passed": sum(c["ok"] for c in checks.values()),
         "failed": sorted(n for n, c in checks.items() if not c["ok"]), "checks": checks}
    txt = json.dumps(g, allow_nan=False, sort_keys=True, indent=1)
    loads_strict(txt)
    write_atomic(os.path.join(out, "gate.json"), txt + "\n")
    print(f"[promote-debt] gate pass={ok} {g['checks_passed']}/{g['checks_total']} failed={g['failed']}")
    return g


def verify_gate(path, sha):
    """(ok, reason): strict JSON object with sha == sha, dirty is False, pass is True, every check passed."""
    try:
        with open(path) as f:
            d = loads_strict(f.read())
    except (OSError, ValueError) as ex:
        return False, f"{type(ex).__name__}: {ex}"
    if not isinstance(d, dict):
        return False, "not an object"
    if d.get("sha") != sha:
        return False, f"sha {d.get('sha')!r} != {sha}"
    if d.get("dirty") is not False:
        return False, f"dirty {d.get('dirty')!r}"
    if d.get("pass") is not True:
        return False, f"pass {d.get('pass')!r}"
    cs = d.get("checks")
    if not (isinstance(cs, dict) and cs and all(isinstance(c, dict) and c.get("ok") is True for c in cs.values())
            and d.get("checks_passed") == d.get("checks_total") == len(cs) and d.get("failed") == []):
        return False, "check census"
    return True, "ok"


# --------------------------------------------------------------------------------------------- selftest
def selftest():
    """CPU-only negative probes (review m1b-promote-debt-2026-12-07 A1-A3); each probe has a positive control so
    that it cannot pass vacuously. Returns the number of failed probes."""
    here = os.path.dirname(os.path.realpath(__file__))
    root = os.path.dirname(os.path.dirname(here))
    gate_sh = os.path.join(root, "scripts", "gate_m1b_promote_debt.sh")
    sha = "a" * 40
    res = []

    def probe(name, ok, ev=None):
        res.append((name, bool(ok)))
        print(("PASS " if ok else "FAIL ") + "selftest." + name + ("" if ok else f" {ev}"), flush=True)

    def wr(p, txt):
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "w") as f:
            f.write(txt)

    with tempfile.TemporaryDirectory(prefix="pd_selftest_") as tmp:
        # A1: stale PASS gate.json + corrupt steps.jsonl through the gate's own verdict function (bash)
        out, work = os.path.join(tmp, "a1", "out"), os.path.join(tmp, "a1", "work")
        stale = dumps({"pass": True, "stale": True, "sha": sha, "dirty": False}) + "\n"
        wr(os.path.join(out, "gate.json"), stale)
        wr(os.path.join(work, "steps.jsonl"), '{"step":"build_cuda","sha":"' + sha + '","rc":0}\n{corrupt\n')
        rc, o = sh(["bash", gate_sh, "--verdict-only", root, work, out, sha, "0", os.path.join(tmp, "noserial")], timeout=300)
        probe("a1.stale_gate_json_corrupt_steps_fails_closed", rc != 0 and not os.path.exists(os.path.join(out, "gate.json")),
              {"rc": rc, "gate_json_exists": os.path.exists(os.path.join(out, "gate.json")), "out": tail(o)})
        # A1: verify_gate rejects stale / foreign / dirty / failing / non-strict verdicts; accepts a bound one
        good = {"sha": sha, "dirty": False, "pass": True, "checks": {"x": {"ok": True}}, "checks_total": 1,
                "checks_passed": 1, "failed": []}
        vg = os.path.join(tmp, "vg.json")
        cases = {"stale_no_sha": dumps({"pass": True, "stale": True}), "foreign_sha": dumps(dict(good, sha="b" * 40)),
                 "dirty": dumps(dict(good, dirty=True)), "dirty_int0": dumps(dict(good, dirty=0)),
                 "pass_false": dumps(dict(good, **{"pass": False})), "pass_str": dumps(dict(good, **{"pass": "true"})),
                 "dup_key": dumps(good)[:-1] + ', "pass": true}', "nan": dumps(good)[:-1] + ', "x": NaN}',
                 "inf_float": dumps(good)[:-1] + ', "x": 1e309}', "failed_check": dumps(dict(good, checks={"x": {"ok": False}}))}
        bad_acc = []
        for k, txt in cases.items():
            wr(vg, txt)
            if verify_gate(vg, sha)[0]:
                bad_acc.append(k)
        wr(vg, dumps(good))
        probe("a1.verify_gate_rejects_stale_foreign_dirty_nonstrict", not bad_acc and verify_gate(vg, sha)[0],
              {"accepted": bad_acc, "control": verify_gate(vg, sha)})

        # A2: .step_ok beside rc=124 -> step not ok (resume and score); positive control rc=0
        work = os.path.join(tmp, "a2", "work")
        out = os.path.join(tmp, "a2", "out")
        os.makedirs(out)
        wr(os.path.join(work, "build_cuda.step_ok"), dumps({"step": "build_cuda", "sha": sha, "rc": 0}) + "\n")
        wr(os.path.join(work, "build_cpu.step_ok"), dumps({"step": "build_cpu", "sha": sha, "rc": 0}) + "\n")
        wr(os.path.join(work, "build_asan.step_ok"), dumps({"step": "build_asan", "sha": "b" * 40, "rc": 0}) + "\n")
        wr(os.path.join(work, "unit_cpu.step_ok"), "")  # bare touch file of the old gate
        wr(os.path.join(work, "steps.jsonl"), "".join(dumps(r) + "\n" for r in (
            {"step": "build_cuda", "sha": sha, "rc": 0}, {"step": "build_cuda", "sha": sha, "rc": 124},  # retry timed out
            {"step": "build_cpu", "sha": sha, "rc": 0}, {"step": "build_asan", "sha": sha, "rc": 0},
            {"step": "unit_cpu", "sha": sha, "rc": 0})))
        st = read_steps(work, sha)
        g = score(root, work, out, sha, "0", os.path.join(tmp, "noserial"))
        ck = g["checks"]
        probe("a2.step_ok_beside_rc124_not_ok", not step_ok_valid(work, "build_cuda", sha, st)
              and ck["step.build_cuda"]["ok"] is False and g["pass"] is False, ck["step.build_cuda"])
        probe("a2.step_ok_foreign_sha_or_bare_not_ok", ck["step.build_asan"]["ok"] is False and ck["step.unit_cpu"]["ok"] is False,
              {k: ck[k] for k in ("step.build_asan", "step.unit_cpu")})
        probe("a2.step_ok_control_rc0_bound_ok", ck["step.build_cpu"]["ok"] is True and step_ok_valid(work, "build_cpu", sha, st),
              ck["step.build_cpu"])
        bad_steps = []
        for k, ln in {"rc_bool": '{"step":"x","sha":"%s","rc":true}' % sha, "rc_str": '{"step":"x","sha":"%s","rc":"0"}' % sha,
                      "rc_float": '{"step":"x","sha":"%s","rc":0.0}' % sha, "foreign_sha": '{"step":"x","sha":"%s","rc":0}' % ("b" * 40),
                      "dup_key": '{"step":"x","sha":"%s","rc":1,"rc":0}' % sha, "list": "[1]"}.items():
            wr(os.path.join(tmp, "a2s", "steps.jsonl"), ln + "\n")
            try:
                read_steps(os.path.join(tmp, "a2s"), sha)
                bad_steps.append(k)
            except ValueError:
                pass
        probe("a2.steps_jsonl_strict_records", not bad_steps, {"accepted": bad_steps})

        # A2: a retried pd_* step replaces its check file (no duplicate names, census intact); .done is sha-bound JSON
        work = os.path.join(tmp, "a2r", "work")
        os.makedirs(work)
        ns = argparse.Namespace(root=root, work=work, serial="", step="admit_unit", sha=sha)
        t1 = T(ns)
        for k in ("strict", "prod", "asan"):
            t1.check(f"{k}.pass_all_arms_refused", k != "prod", {"attempt": 1})
        first_ok = t1.finish()
        done_after_fail = os.path.lexists(os.path.join(work, "admit_unit.done"))
        t2 = T(ns)
        for k in ("strict", "prod", "asan"):
            t2.check(f"{k}.pass_all_arms_refused", True, {"attempt": 2})
        second_ok = t2.finish()
        names = [c["name"] for c in read_checks(work, "admit_unit")]
        wr(os.path.join(work, "steps.jsonl"), dumps({"step": "pd_admit_unit", "sha": sha, "rc": 1}) + "\n"
           + dumps({"step": "pd_admit_unit", "sha": sha, "rc": 0}) + "\n")
        wr(os.path.join(work, "pd_admit_unit.step_ok"), dumps({"step": "pd_admit_unit", "sha": sha, "rc": 0}) + "\n")
        out = os.path.join(tmp, "a2r", "out")
        os.makedirs(out)
        g = score(root, work, out, sha, "0", os.path.join(tmp, "noserial"))
        cen = g["checks"]["census.pd_expected_present"]["ev"]
        probe("a2.retry_replaces_checks_no_duplicates", not first_ok and not done_after_fail and second_ok
              and len(names) == len(set(names)) == 3 and cen["duplicates"] == [] and cen["foreign"] == []
              and not any(n.startswith("admit_unit.") for n in cen["missing"]) and g["checks"]["step.pd_admit_unit"]["ok"] is True,
              {"names": names, "census": {k: cen[k] for k in ("duplicates", "foreign", "errors")}, "step": g["checks"]["step.pd_admit_unit"]})
        donep = os.path.join(work, "admit_unit.done")
        good_done = open(donep).read()
        bad_done = []
        for k, txt in {"bare": "", "foreign_sha": good_done.replace(sha, "b" * 40), "ok_false": good_done.replace('"ok": true', '"ok": false'),
                       "other_step": good_done.replace('"step": "admit_unit"', '"step": "build_host"'),
                       "dup_key": good_done.rstrip()[:-1] + ', "ok": true}'}.items():
            wr(donep, txt)
            if done_valid(work, "admit_unit", sha):
                bad_done.append(k)
        wr(donep, good_done)
        ctrl = done_valid(work, "admit_unit", sha)
        with open(checks_path(work, "admit_unit"), "a") as f:  # a check file that disagrees with .done
            f.write(dumps({"name": "admit_unit.extra", "ok": False, "ev": {}}) + "\n")
        probe("a2.done_strict_sha_bound", not bad_done and ctrl and not done_valid(work, "admit_unit", sha),
              {"accepted": bad_done, "control": ctrl})
        # legacy global checks.jsonl must fail the census
        wr(os.path.join(work, "checks.jsonl"), "")
        g = score(root, work, out, sha, "0", os.path.join(tmp, "noserial"))
        probe("a2.legacy_checks_jsonl_rejected", g["checks"]["census.pd_expected_present"]["ev"]["legacy_checks_jsonl"] is True
              and g["checks"]["census.pd_expected_present"]["ok"] is False, None)

        # A2: strict KV parser (oracle_pin.txt / *.fingerprint)
        pin_real = open(os.path.join(root, "cmake", "oracle_pin.txt"), "rb").read()
        bad_kv = []
        for k, data in {"dup_pin": pin_real + b"exe_sha256: " + b"0" * 64 + b"\n",
                        "dup_fp": b"linked_lib: libswg_host.so\nlinked_lib: libswg_host_prod.so\n",
                        "nul": b"linked_lib: libswg_host\x00.so\n", "ctrl": b"linked_lib: libswg_host.so\r\n",
                        "bad_utf8": b"compiler: \xff\xfe\n", "malformed": b"linked_lib libswg_host.so\n",
                        "bad_key": b"linked lib: x\n", "empty": b""}.items():
            try:
                parse_kv_strict(data, allow_comments=k == "dup_pin")
                bad_kv.append(k)
            except ValueError:
                pass
        try:
            ctrl_pin = parse_kv_strict(pin_real, allow_comments=True).get("exe_sha256")
        except ValueError as ex:
            ctrl_pin = str(ex)
        # scorer end to end: a duplicate exe_sha256 in the pin fails the oracle check (never last-wins)
        froot = os.path.join(tmp, "a2kv", "root")
        fser = os.path.join(tmp, "a2kv", "fake_serial")
        wr(fser, "x")
        fsha = sha256(fser)
        wr(os.path.join(froot, "cmake", "oracle_pin.txt"), (pin_real + b"exe_sha256: " + fsha.encode() + b"\n").decode())
        work = os.path.join(tmp, "a2kv", "work")
        wr(os.path.join(work, "steps.jsonl"), "")
        g = score(froot, work, os.path.join(tmp, "a2kv"), sha, "0", fser)
        oc = g["checks"]["oracle.serial_is_pinned"]
        fp_d, fp_err = fingerprint(os.path.join(tmp, "a2kv", "noexist.fingerprint"))
        probe("a2.kv_strict_rejects_dup_malformed", not bad_kv and isinstance(ctrl_pin, str) and len(ctrl_pin) == 64
              and oc["ok"] is False and "duplicate" in (oc["ev"]["pin_error"] or "") and fp_d == {} and fp_err,
              {"accepted": bad_kv, "control": ctrl_pin, "oracle_check": oc})

        # A3: fail-first witnesses read the immutable pre-fix base, which is an ancestor of HEAD and still buggy
        rc1, _ = sh(["git", "-C", root, "merge-base", "--is-ancestor", PREFIX_BASE, "HEAD"], timeout=60)
        rc2, src = sh(["git", "-C", root, "show", f"{PREFIX_BASE}:src/abi/m1pos_session.cpp"], timeout=60)
        rc3, bh = sh(["git", "-C", root, "show", f"{PREFIX_BASE}:host/build_host.sh"], timeout=60)
        me = open(os.path.realpath(__file__)).read()
        probe("a3.prefix_base_pinned_ancestor_prefix_bugs", rc1 == 0 and rc2 == 0 and "getenv" in src and rc3 == 0
              and "--lib" not in bh and ('"show", "' + 'main:' not in me),
              {"is_ancestor_rc": rc1, "show_rc": [rc2, rc3]})
    nf = sum(1 for _, ok in res if not ok)
    print(f"[promote-debt] selftest {len(res) - nf}/{len(res)} pass")
    return nf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root")
    ap.add_argument("--work")
    ap.add_argument("--serial")
    ap.add_argument("--sha")
    ap.add_argument("--out")
    ap.add_argument("--dirty")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--step")
    mode.add_argument("--score", action="store_true")
    mode.add_argument("--verify-gate", metavar="GATE_JSON")
    mode.add_argument("--step-ok-valid", metavar="STEP")
    mode.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return 0 if selftest() == 0 else 1
    if not (a.sha and re.fullmatch(r"[0-9a-f]{40}", a.sha)):
        print("--sha <40-hex> required", file=sys.stderr)
        return 2
    if a.verify_gate:
        ok, why = verify_gate(a.verify_gate, a.sha)
        print(f"[promote-debt] verify {a.verify_gate}: {why}")
        return 0 if ok else 1
    if not a.work:
        print("--work required", file=sys.stderr)
        return 2
    if a.step_ok_valid:
        try:
            steps = read_steps(a.work, a.sha)
        except (OSError, ValueError):
            return 1
        return 0 if step_ok_valid(a.work, a.step_ok_valid, a.sha, steps) else 1
    if not (a.root and a.serial is not None):
        print("--root and --serial required", file=sys.stderr)
        return 2
    if a.score:
        if not (a.out and a.dirty is not None and re.fullmatch(r"\d+", a.dirty)):
            print("--out and --dirty <int> required", file=sys.stderr)
            return 2
        g = score(os.path.realpath(a.root), a.work, a.out, a.sha, a.dirty, a.serial)
        return 0 if g["pass"] is True else 1
    t = T(a)
    if done_valid(t.work, a.step, a.sha):
        print(f"[promote-debt] {a.step} already done (resume, sha-bound .done)")
        return 0
    if a.step == "release_env":
        step_release_env(t)
    elif a.step == "admit_unit":
        step_admit_unit(t)
    elif a.step == "build_host":
        step_build_host(t)
    elif a.step.startswith("deck_") and a.step[5:] in DECKS:
        step_deck(t, a.step[5:])
    else:
        print(f"unknown step {a.step}", file=sys.stderr)
        return 2
    return 0 if t.finish() else 1


if __name__ == "__main__":
    sys.exit(main())
