#!/usr/bin/env python3
"""Gate of lane m0-core — see dev-record "Pre-registered gate".

Every check is recorded with its evidence in gate.json; `pass` is the conjunction. Mutants are run
and must FAIL in the expected way (recorded under "mutants"). Nothing here tunes or skips: a failed
check stays failed in the JSON together with the output that shows it.
"""
import argparse
import datetime
import filecmp
import hashlib
import json
import os
import re
import shutil
import statistics
import subprocess
import sys

CASES = ["refrac", "haringvliet01", "f32harin"]
# host settings come from scripts/host.sh (sourced by scripts/gate_m0_core.sh)
DATA = os.environ.get("SWG_DATA") or sys.exit("SWG_DATA not set: run through scripts/gate_m0_core.sh")
CPUS = os.environ.get("SWG_CPUS", "0")
ARCH = "sm_" + os.environ.get("SWG_CUDA_ARCH", "")
CUOBJDUMP = shutil.which("cuobjdump") or "cuobjdump"
PIN = ["nice", "-n", "19", "taskset", "-c", CPUS]
PRINT_STAMP = re.compile(rb"^\s+Execution started at \d{8}\.\d{6}\s*$")


def sh(cmd, env=None, timeout=1800, cwd=None):
    e = dict(os.environ)
    if env:
        e.update(env)
    p = subprocess.run(cmd, env=e, cwd=cwd, timeout=timeout, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    return p.returncode, p.stdout.decode("utf-8", "replace")


class Gate:
    def __init__(self, root, out):
        self.root, self.out = root, out
        self.work = os.path.join(out, "gate_work")
        self.checks, self.mutants, self.numbers, self.log = {}, {}, {}, []

    def check(self, name, ok, evidence=None):
        self.checks[name] = {"pass": bool(ok), "evidence": evidence}
        print("[gate] %-52s %s" % (name, "PASS" if ok else "FAIL"), flush=True)
        return bool(ok)

    def mutant(self, name, killed, evidence=None):
        self.mutants[name] = {"killed": bool(killed), "evidence": evidence}
        print("[gate] mutant %-45s %s" % (name, "KILLED" if killed else "SURVIVED (gate is blind)"), flush=True)
        return bool(killed)

    def p(self, *parts):
        return os.path.join(self.root, *parts)

    def w(self, *parts):
        return os.path.join(self.work, *parts)


def list_files(d):
    out = []
    for base, _, names in os.walk(d):
        for n in names:
            out.append(os.path.relpath(os.path.join(base, n), d))
    return sorted(out)


SWG_PREFIX = b" SWG: "


def print_body(data):
    """PRINT compare rule (manager decision 2026-12-05T03:25Z, to be shared with tools/swgcmp):
    drop exactly (a) the wall-clock line 'Execution started at <date.time>' and (b) the lines with the
    exact prefix ' SWG: '. Returns (remaining lines, number of (a) lines, (a) is line 3, the (b) lines)."""
    lines = data.split(b"\n")
    stamps = [i for i, l in enumerate(lines) if PRINT_STAMP.match(l)]
    notes = [l for l in lines if l.startswith(SWG_PREFIX)]
    body = [l for i, l in enumerate(lines) if i not in stamps and not l.startswith(SWG_PREFIX)]
    return body, len(stamps), stamps == [2], notes


def compare_run_dirs(ref, test):
    """Byte comparison of a serial-oracle run directory (ref) with a hosted one (test). Every file must
    be byte-identical except PRINT, which follows print_body(): (a) must exist exactly once (as line 3)
    in both, (b) must be absent in the serial PRINT and occur once per solve in the hosted PRINT (number
    of solves = dispatch records of the run record)."""
    fa, fb = list_files(ref), [f for f in list_files(test) if f != "swg_run.jsonl"]
    res = {"files": len(fa), "missing": sorted(set(fa) - set(fb)), "extra": sorted(set(fb) - set(fa)), "different": []}
    rec = os.path.join(test, "swg_run.jsonl")
    solves = len(read_record(test)) if os.path.exists(rec) else None
    res["solves"] = solves
    for f in sorted(set(fa) & set(fb)):
        a, b = open(os.path.join(ref, f), "rb").read(), open(os.path.join(test, f), "rb").read()
        if f == "PRINT":
            body_a, stamps_a, third_a, notes_a = print_body(a)
            body_b, stamps_b, third_b, notes_b = print_body(b)
            res["print_stamp_lines"] = [stamps_a, stamps_b]
            res["print_swg_lines"] = [len(notes_a), len(notes_b)]
            res["print_rule_ok"] = bool(stamps_a == 1 and stamps_b == 1 and third_a and third_b and not notes_a and solves is not None and len(notes_b) == solves)
            if body_a != body_b:
                res["different"].append(f)
        elif a != b:
            res["different"].append(f)
    res["identical"] = not (res["missing"] or res["extra"] or res["different"]) and res["files"] > 3 and res.get("print_rule_ok", False)
    return res


def swg_notes(run_dir):
    return [l.decode("latin-1") for l in open(os.path.join(run_dir, "PRINT"), "rb").read().split(b"\n") if l.startswith(SWG_PREFIX)]


def read_record(run_dir):
    recs = [json.loads(l) for l in open(os.path.join(run_dir, "swg_run.jsonl"))]
    return [r for r in recs if r["type"] == "dispatch"]


def serial_bounds(mxc, myc, repeating, oned):
    """SWAN 41.51 swancom1.ftn:1741-1827 for the serial build (third, independent derivation)."""
    b = {k: [] for k in ("SWEEP.IX1", "SWEEP.IX2", "SWEEP.IY1", "SWEEP.IY2", "SWEEP.KSX", "SWEEP.KSY", "SWEEP.IYSTEP")}
    for s in (1, 2, 3, 4):
        ksx = -1 if s in (1, 4) else 1
        ksy = -1 if s in (1, 2) else 1
        ix1, ix2 = ((1 if repeating else 2), mxc) if ksx < 0 else ((mxc if repeating else mxc - 1), 1)
        iy1, iy2 = (2, myc) if ksy < 0 else (myc - 1, 1)
        iystep = ksy
        if oned:
            iy1, iy2, ksy, iystep = 1, 1, 0, 1
        for k, v in zip(b, (ix1, ix2, iy1, iy2, ksx, ksy, iystep)):
            b[k].append(v)
    return b


def read_pin(path):
    return dict(l.split(": ", 1) for l in open(path).read().splitlines() if l and not l.startswith("#"))


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def same_bytes(paths):
    """True if every file exists, is non-empty and is byte-identical to the first (full read, no hash)."""
    return all(p and os.path.exists(p) for p in paths) and os.path.getsize(paths[0]) > 0 and all(filecmp.cmp(paths[0], p, shallow=False) for p in paths[1:])


def batch_equals_singles(batch, singles):
    """The state file of a batch is the concatenation of the single-case state files, byte for byte."""
    if not (batch and os.path.exists(batch) and all(p and os.path.exists(p) for p in singles)):
        return False
    with open(batch, "rb") as fb:
        for p in singles:
            one = open(p, "rb").read()
            if not one or fb.read(len(one)) != one:
                return False
        return fb.read(1) == b""


def med(xs):
    return statistics.median(xs) if xs else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", default=os.path.join(DATA, "m0-core"))
    a = ap.parse_args()
    root = os.path.realpath(a.root)
    g = Gate(root, os.path.realpath(a.out))
    if not g.work.startswith(os.path.realpath(DATA) + "/"):
        sys.exit("gate work directory must be under " + DATA)
    shutil.rmtree(g.work, ignore_errors=True)
    os.makedirs(g.work)
    _, commit = sh(["git", "-C", root, "rev-parse", "HEAD"])
    _, dirty = sh(["git", "-C", root, "status", "--porcelain", "--untracked-files=no"])
    commit, dirty = commit.strip(), bool(dirty.strip())
    started = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    gpu_run = g.p("scripts", "gpu_run.sh")

    # ------------------------------------------------------------------ 1. builds
    rc, o = sh([g.p("scripts", "build_oracle.sh"), "serial"])
    fp = dict(l.split(": ", 1) for l in o.strip().splitlines() if ": " in l) if rc == 0 else {}
    pin = read_pin(g.p("cmake", "oracle_pin.txt"))
    sums = open(g.p("oracle", "SHA256SUMS")).read()
    g.check("build.oracle_serial_is_pinned_reference", rc == 0 and fp.get("exe_sha256") == pin["exe_sha256"] and fp.get("tarball_sha256") == pin["tarball_sha256"] and
            fp.get("flags") == pin["flags"] and pin["tarball_sha256"] in sums and len(pin["exe_sha256"]) == 64,
            {"built": fp, "pin": pin} if fp else o[-2000:])
    builds = {}
    for preset, flags in (("cpu", ["--clean"]), ("cpu-asan", ["--clean"]), ("cuda", ["--clean"]), ("debug", ["--clean"])):
        rc, o = sh([g.p("scripts", "build.sh"), preset] + flags)
        ok = rc == 0
        if ok:
            builds[preset] = json.load(open(g.p("build", preset, "build_time.json")))
        g.check("build.preset_" + preset, ok, builds.get(preset) or o[-3000:])
    g.numbers["full_rebuild_seconds"] = {k: v["build_seconds"] for k, v in builds.items()}
    if len(builds) != 4:
        return finish(g, commit, dirty, started)
    host_fp = dict(l.split(": ", 1) for l in open(g.p("build", "cuda", "host", "swangpu.fingerprint")).read().strip().splitlines())
    g.check("build.host_attested", host_fp.get("flags") == "-O" and host_fp.get("tarball_sha256") == fp.get("tarball_sha256") and int(host_fp.get("compile_lines", 0)) > 70, host_fp)
    # warnings are errors: the flags are in the compile database (split strict vs ADR-0006 §4 prod TUs)
    cc = json.load(open(g.p("build", "cuda", "compile_commands.json")))
    is_prod = lambda c: "-DSWG_FP_PROFILE_PROD=1" in c
    cxx_s = [e["command"] for e in cc if e["file"].endswith(".cpp") and not is_prod(e["command"])]
    cxx_p = [e["command"] for e in cc if e["file"].endswith(".cpp") and is_prod(e["command"])]
    cu_s = [e["command"] for e in cc if e["file"].endswith(".cu") and not is_prod(e["command"])]
    cu_p = [e["command"] for e in cc if e["file"].endswith(".cu") and is_prod(e["command"])]
    flags = {"cxx_strict_units": len(cxx_s), "cxx_prod_units": len(cxx_p), "cuda_strict_units": len(cu_s), "cuda_prod_units": len(cu_p), "arch": ARCH,
             "cxx_strict_Werror_no_contraction": all("-Werror" in c and "-ffp-contract=off" in c and "-ffast-math" not in c for c in cxx_s),
             "cxx_prod_Werror_no_fastmath": all("-Werror" in c and "-ffast-math" not in c and "-use_fast_math" not in c for c in cxx_p),
             "cuda_strict_Werror_no_fmad_native_arch": all("--fmad=false" in c and "-Werror" in c and "all-warnings" in c and ARCH in c and "fast-math" not in c and "fast_math" not in c for c in cu_s),
             "cuda_prod_Werror_no_fastmath_native_arch": all("-Werror" in c and "all-warnings" in c and ARCH in c and "fast-math" not in c and "fast_math" not in c for c in cu_p)}
    g.check("build.warnings_as_errors_strict_fp", len(cxx_s) > 8 and len(cu_s) >= 1 and flags["cxx_strict_Werror_no_contraction"] and
            flags["cxx_prod_Werror_no_fastmath"] and flags["cuda_strict_Werror_no_fmad_native_arch"] and flags["cuda_prod_Werror_no_fastmath_native_arch"], flags)

    replay = g.p("build", "cuda", "swg-replay")
    swangpu = g.p("build", "cuda", "host", "swangpu")
    # The seam test (SWG_TEST_SEAM) is a validation hook: the release library does not read the variable
    # (src/abi/hooks.h; m1a-transport second-pass review, finding B). The seam checks below drive the
    # validation host — the same Fortran sources and the same production objects plus the hooks provider.
    swangpu_val = g.p("build", "cuda", "val", "host", "swangpu")
    serial = g.p("oracle", "build", "serial", "swan.exe")
    run_case = g.p("tests", "core", "run_case.sh")

    # ------------------------------------------------------------------ 2. unit tests
    for preset in ("cpu-asan", "cuda"):
        rc, o = sh(PIN + ["ctest", "--test-dir", g.p("build", preset), "--output-on-failure"], env={"SWG_BACKEND": "cpu"})
        m = re.search(r"(\d+)% tests passed(?:, (\d+) tests failed)? out of (\d+)", o)
        sanitizer = [l for l in o.splitlines() if "ERROR: AddressSanitizer" in l or "runtime error:" in l or "LeakSanitizer" in l]
        g.check("tests.unit_" + preset + (".asan_ubsan" if preset == "cpu-asan" else ""),
                rc == 0 and bool(m) and m.group(1) == "100" and m.group(2) in (None, "0") and int(m.group(3)) >= 5 and not sanitizer,
                {"summary": m.group(0), "sanitizer_reports": sanitizer} if m else o[-2000:])

    # ------------------------------------------------------------------ 3. round trip 1
    rt1 = {}
    for case in CASES:
        ref, hosted = g.w("serial", case), g.w("hosted", case)
        rc1, o1 = sh([run_case, serial, case, ref])
        rc2, o2 = sh([run_case, swangpu, case, hosted], env={"SWG_CAPSULE": g.w("caps_" + case), "SWG_STATE_CRC": "1"})
        if rc1 or rc2:
            g.check("roundtrip1." + case, False, (o1 + o2)[-2000:])
            continue
        cmp_ = compare_run_dirs(ref, hosted)
        recs = read_record(hosted)
        witness = {"dispatches": len(recs), "backend": sorted({r["backend"] for r in recs}), "gpu_admitted": any(r["gpu_admitted"] for r in recs),
                   "fallback": sorted({r["fallback"] for r in recs}), "reason": recs[0]["reason"] if recs else None,
                   "options_echoed": len(recs[0]["options"]) if recs else 0, "synced_from_host": all(r["synced_from_host"] for r in recs)}
        rt1[case] = {"compare": cmp_, "witness": witness}
        g.check("roundtrip1." + case + ".byte_identical", cmp_["identical"], cmp_)
        notes = swg_notes(hosted)
        witness["print_notes"] = notes[:2]
        # L0243: strict 22/691 gpu-validated promotion admits structured refrac/haringvliet01 on CUDA
        # (with snapshot_elided=true so synced_from_host=false), while unstructured f32harin (OPTG=3)
        # stays strictly on the Fortran fallback path (synced_from_host=true).
        want_admit = case != "f32harin"
        witness["snapshot_elided"] = all(r.get("snapshot_elided") for r in recs)
        backend_ok = (witness["backend"] == ["cuda"] and witness["gpu_admitted"] and witness["snapshot_elided"]) if want_admit else (
            witness["backend"] == ["fortran"] and not witness["gpu_admitted"] and witness["synced_from_host"])
        g.check("roundtrip1." + case + ".run_record", len(recs) >= 1 and backend_ok and
                witness["fallback"] == ["cpu"] and witness["options_echoed"] > 50 and
                notes == [" SWG: solve backend=%s reason=%s" % (r["backend"], r["reason"]) for r in recs], witness)
    # Full-precision witness + exercised seam. Formatted outputs can hide small errors, so each case
    # runs once more with an UNFORMATTED hotfile (run_case.sh SWG_HOTFILE=1), serial vs hosted, and the
    # hosted run goes through snapshot → simulated device progress (scribble) → restore → Fortran solve.
    for case in CASES:
        ref, d = g.w("serial_hot", case), g.w("seam_hot", case)
        rc1, o1 = sh([run_case, serial, case, ref], env={"SWG_HOTFILE": "1"})
        rc, o = sh([run_case, swangpu_val, case, d], env={"SWG_HOTFILE": "1", "SWG_TEST_SEAM": "scribble"})
        ok, ev = False, (o1 + o)[-1500:]
        if rc1 == 0 and rc == 0:
            cmp_, recs = compare_run_dirs(ref, d), read_record(d)
            hot = os.path.join(ref, "swg_hot")
            ev = {"compare": cmp_, "hotfile_bytes": os.path.getsize(hot) if os.path.exists(hot) else 0,
                  "restore_changed_bytes": sorted({r["restore_changed_bytes"] for r in recs}), "scribbled_bytes": sorted({r["scribbled_bytes"] for r in recs}),
                  "snapshot_bytes": sorted({r["snapshot_bytes"] for r in recs}), "test_hooks": recs[0]["test_hooks"]}
            ok = cmp_["identical"] and ev["hotfile_bytes"] > 100000 and all(r["restored"] and r["restore_changed_bytes"] > 0 and r["restore_changed_bytes"] == r["scribbled_bytes"] for r in recs)
        g.check("roundtrip1." + case + ".hotfile_identical_through_snapshot_restore_seam", ok, ev)
    # MUTANT: a restore that restores nothing must break byte identity (or the run)
    d = g.w("seam_mutant", "refrac")
    rc, o = sh([run_case, swangpu_val, "refrac", d], env={"SWG_HOTFILE": "1", "SWG_TEST_SEAM": "scribble-norestore"})
    cmp_ = compare_run_dirs(g.w("serial_hot", "refrac"), d) if rc == 0 else {"identical": False, "abnormal_end": o[-300:]}
    g.mutant("roundtrip1.restore_dropped", not cmp_["identical"], {"different": cmp_.get("different"), "abnormal_end": cmp_.get("abnormal_end")})
    # MUTANTS of the PRINT compare rule: one ' SWG: ' line too many, and one changed ordinary line
    if "refrac" in rt1:
        for name, edit in (("print_rule.extra_swg_line", lambda t: t + b" SWG: solve backend=fortran reason=injected\n"),
                           ("print_rule.changed_line", lambda t: t.replace(b"COMPUTE", b"COMPUTE ", 1))):
            d = g.w("print_mutant")
            shutil.rmtree(d, ignore_errors=True)
            shutil.copytree(g.w("hosted", "refrac"), d)
            data = open(os.path.join(d, "PRINT"), "rb").read()
            open(os.path.join(d, "PRINT"), "wb").write(edit(data))
            cmp_ = compare_run_dirs(g.w("serial", "refrac"), d)
            g.mutant(name, edit(data) != data and not cmp_["identical"], {k: cmp_.get(k) for k in ("different", "print_swg_lines", "solves", "print_rule_ok")})
    # fail closed: fallback=none on an unvalidated deck (f32harin, unstructured OPTG=3) must stop the run, with the reason in PRINT
    d = g.w("nofallback", "f32harin")
    rc, o = sh([run_case, swangpu, "f32harin", d], env={"SWG_FALLBACK": "none"})
    prt = open(os.path.join(d, "PRINT"), "rb").read().decode("latin-1") if os.path.exists(os.path.join(d, "PRINT")) else ""
    g.check("gate.fallback_none_fails_closed", rc != 0 and not os.path.exists(os.path.join(d, "norm_end")) and "SWAN_GPU dispatch failed" in prt and "fallback=none" in prt,
            {"exit": rc, "print_tail": prt[-400:]})

    # ------------------------------------------------------------------ 4. round trip 2 (capsule)
    capsules = {}
    for case in CASES:
        cap = g.w("caps_" + case + ".0001.swgc")
        capsules[case] = cap
        if case not in rt1 or not os.path.exists(cap):
            g.check("roundtrip2." + case, False, "no capsule")
            continue
        rc, o = sh([replay, "--verify", cap])
        m = re.search(r"VERIFY OK .* id (\w+) records (\d+) .*canonical yes state_crc (\w+)", o)
        rcp, op = sh([sys.executable, "-I", g.p("tests", "core", "capsule_check.py"), cap])
        py = json.loads(op) if rcp == 0 else {"valid": False, "error": op[-300:]}
        rec = read_record(g.w("hosted", case))[0]
        ev = {"verify": o.strip(), "python_reader": {k: py.get(k) for k in ("valid", "id", "records", "bytes", "by_class", "state_crc", "scalars", "sweeps", "kgrpnt", "error")},
              "host_state_crc_at_dispatch": rec["state_crc_pre"], "host_readback_entries": rec["capsule_readback_entries"],
              "host_readback_mismatches": rec["capsule_readback_mismatches"], "capsule_id_host": rec["capsule_id"]}
        ev["meta_reference"] = py.get("meta", {}).get("meta.reference")
        ok = (rc == 0 and m and py.get("valid") and m.group(1) == py["id"] == rec["capsule_id"] and int(m.group(2)) == py["records"] == rec["capsule_readback_entries"] + 5
              and pin["exe_sha256"] in (ev["meta_reference"] or "") and pin["tarball_sha256"] in (ev["meta_reference"] or "")
              and m.group(3) == py["state_crc"] == rec["state_crc_pre"] and rec["capsule_readback_mismatches"] == 0)
        g.check("roundtrip2." + case + ".bit_exact", ok, ev)
        sc = py.get("scalars", {})
        if sc.get("OPTG") != 5:
            want = serial_bounds(sc["MXC"], sc["MYC"], sc["KREPTX"] > 0, sc["ONED"] == 1)
            g.check("roundtrip2." + case + ".visitation_metadata", sc.get("SWEEP.COUNT") == 4 and py["sweeps"] == want and py["kgrpnt"]["sentinel"] == 1 and
                    py["kgrpnt"]["min"] == (1 if py["kgrpnt"]["slot1_points"] > 0 else 2) and py["kgrpnt"]["max"] == sc["MCGRD"] and
                    sc["MXC"] * sc["MYC"] - py["kgrpnt"]["slot1_points"] == sc["MCGRD"] - 1,
                    {"capsule": py["sweeps"], "expected_from_source_rule": want, "kgrpnt": py["kgrpnt"]})
        else:
            g.check("roundtrip2." + case + ".unstructured_has_no_structured_visitation", sc.get("SWEEP.COUNT") == 0 and py["sweeps"] == {}, sc)
    # MUTANTS: one flipped bit / a truncated capsule must not verify
    cap = capsules["refrac"]
    if os.path.exists(cap):
        good = open(cap, "rb").read()
        data = bytearray(good)
        bad = g.w("mutant_bitflip.swgc")
        data[len(data) // 2] ^= 0x10
        open(bad, "wb").write(data)
        rc, o = sh([replay, "--verify", bad])
        rcp, op = sh([sys.executable, "-I", g.p("tests", "core", "capsule_check.py"), bad])
        g.mutant("roundtrip2.bit_flip", rc == 1 and "VERIFY FAIL" in o and rcp == 1, {"swg-replay": o.strip()[:200], "python": op.strip()[:120]})
        trunc = g.w("mutant_truncated.swgc")
        open(trunc, "wb").write(good[: len(good) - 16])  # every record intact, trailer missing
        rc, o = sh([replay, "--verify", trunc])
        rcp, op = sh([sys.executable, "-I", g.p("tests", "core", "capsule_check.py"), trunc])
        g.mutant("roundtrip2.trailer_missing", rc == 1 and "VERIFY FAIL" in o and "CHECKSUM" not in o and rcp == 1, {"swg-replay": o.strip()[:200], "python": op.strip()[:120]})

    # ------------------------------------------------------------------ 5. schedule + conflict checker
    har = capsules["haringvliet01"]
    sched_ev, sched_ok = {}, os.path.exists(har)
    for sweep in (1, 2, 3, 4):
        if not sched_ok:
            break
        cf = g.w("conflicts_s%d.txt" % sweep)
        rc, o = sh([replay, "--dump-conflicts", har, "--sweep", str(sweep), "--depth", "2"])
        open(cf, "w").write(o)
        rc2, o2 = sh([replay, "--check-conflicts", har, "--conflicts", cf])
        sched_ev["sweep%d" % sweep] = o2.strip()
        sched_ok = sched_ok and rc == 0 and rc2 == 0 and "CONFLICT CHECK OK" in o2
    g.check("schedule.haringvliet_proven_against_conflict_set", sched_ok, sched_ev)
    if os.path.exists(g.w("conflicts_s1.txt")):
        # MUTANT: one extra dependency between two tasks of the same anti-diagonal (what a kernel that
        # reads a same-level neighbour would create) — the structured schedule must be rejected
        lines = open(g.w("conflicts_s1.txt")).read().splitlines()
        tasks = [l.split() for l in lines if l.startswith("task ")]
        by_diag = {}
        for t in tasks:
            by_diag.setdefault((int(t[2]) - 2) + (int(t[3]) - 2), []).append(int(t[1]))
        pair = next(v for v in by_diag.values() if len(v) >= 2)
        bad = g.w("conflicts_mutant.txt")
        open(bad, "w").write("\n".join(lines[:-1] + ["edge %d %d WAR 0 %s" % (pair[0], pair[1], tasks[pair[1]][4]), "end"]) + "\n")
        rc, o = sh([replay, "--check-conflicts", har, "--conflicts", bad])
        g.mutant("schedule.same_level_edge_rejected", rc == 1 and "CONFLICT CHECK FAIL" in o and "do not increase" in o, o.strip()[:300])

    # ------------------------------------------------------------------ 5b. conflict sets of the oracle's access audit
    # Frozen copy of lane m0-oracle's Haringvliet audit export (version-1 files + lossless native log);
    # its checksums are in git. The native log is converted to `swg-conflicts 2` (stand-in for their
    # version-2 exporter) and checked against the capsule written by the hosted run of this gate.
    fx = os.path.join(DATA, "m0-core", "fixtures", "m0-oracle-audit-haringvliet01")
    want = dict(reversed(l.split()) for l in open(g.p("tests", "core", "fixtures_m0-oracle-audit-haringvliet01.sha256")).read().splitlines() if l.strip())
    have = {}
    for name in want:
        path = os.path.join(fx, name)
        if os.path.exists(path):
            rc, o = sh(["sha256sum", path])
            have[name] = o.split()[0] if rc == 0 else None
    fixture_ok = g.check("audit.fixture_frozen_sha256", len(want) == 8 and have == want, {"dir": fx, "files": len(want), "mismatch": sorted(k for k in want if have.get(k) != want[k])})
    if fixture_ok and os.path.exists(har):
        ev, ok = {}, True
        for sweep in (1, 2, 3, 4):
            rc, o = sh([replay, "--check-conflicts", har, "--conflicts", os.path.join(fx, "conflicts.iter1.sweep%d.txt" % sweep)])
            ev["sweep%d" % sweep] = o.strip()
            ok = ok and rc == 0 and "CONFLICT CHECK OK" in o and "format 1" in o
        g.check("audit.oracle_v1_exports_prove_structured_schedule", ok, ev)
        rcp, op = sh([sys.executable, "-I", g.p("tests", "core", "capsule_check.py"), har])
        jhs = json.loads(op)["scalars"]["JHS"] if rcp == 0 else -1

        def convert(tag, out, extra=()):
            cmd = [sys.executable, "-I", g.p("tests", "core", "audit_native_to_v2.py"), "--native", os.path.join(fx, "conflicts.%s.native.tsv" % tag),
                   "--visits", os.path.join(fx, "conflicts.%s.visits.tsv" % tag), "--column", "JHS=%d" % jhs] + list(extra)
            p = subprocess.run(cmd, stdout=open(out, "wb"), stderr=subprocess.PIPE)
            return p.returncode == 0

        v2 = g.w("audit_v2.iter2.sweep3.txt")
        okc = convert("iter2.sweep3", v2)
        rc, o = sh([replay, "--check-conflicts", har, "--conflicts", v2])
        m = re.search(r"format 2: task edges (\d+), flow (\d+), shared-state (\d+) on (\d+) states, scratch (\d+) task-local, slot-1 (\d+) discharged", o)
        g.check("audit.v2_iter2_sweep3_proven", okc and rc == 0 and bool(m) and int(m.group(1)) > 10000 and int(m.group(2)) == 0 and int(m.group(5)) > 100000 and int(m.group(6)) > 1000, o.strip())
        # MUTANT (real data): in iteration 1 a task reads M_WCAP ACTOT left by an earlier task — a real task -> task
        # flow on a location every task writes. The structured schedule must be REJECTED for that file, and
        # must pass once exactly that state is removed (the rejection is caused by nothing else).
        v2a, v2b = g.w("audit_v2.iter1.sweep1.txt"), g.w("audit_v2.iter1.sweep1.no_actot.txt")
        oka, okb = convert("iter1.sweep1", v2a), convert("iter1.sweep1", v2b, ["--drop-state", "__m_wcap_MOD_actot"])
        rca, oa = sh([replay, "--check-conflicts", har, "--conflicts", v2a])
        rcb, ob = sh([replay, "--check-conflicts", har, "--conflicts", v2b])
        g.mutant("audit.v2_shared_flow_state_rejects_structured_schedule",
                 oka and okb and rca == 1 and "CONFLICT CHECK FAIL" in oa and "shared state" in oa and "__m_wcap_MOD_actot" in oa and "do not increase" in oa and
                 rcb == 0 and "CONFLICT CHECK OK" in ob and "flow 0" in ob, {"with_actot": oa.strip()[:400], "without_actot": ob.strip()[:300]})

        # REGRESSIONS (critic review m0-core-2026-12-05): on the real sweep-3 file, task 0 = (28,88) has serial
        # visit rank 71 and the slot-1 visit (29,88) rank 70. (a) correct ranks + an edge in which that task
        # writes slot 1 -> rejected as a task write; (b) the same file with only the two rank labels exchanged
        # must be rejected by the rank binding (it used to pass as "discharged by SLOT1.ZERO"); (c) a slot-1
        # edge on an array the +0 proof does not cover is rejected.
        lines = [l for l in open(v2).read().splitlines() if l.split()[:1] and l.split()[0] in ("swg-conflicts", "iter", "sweep", "task", "dry")]
        has = "task 0 28 88 2395 71" in lines and "dry 70 29 88" in lines
        dry_ranks = [l.split()[1] for l in lines if l.startswith("dry ")]
        cases = {"a_task_writes_slot1": (lines + ["dedge 71 72 RAW -1", "end"], "a task writes the permanent-dry slot 1"),
                 "b_rank_labels_swapped": ([{"task 0 28 88 2395 71": "task 0 28 88 2395 70", "dry 70 29 88": "dry 71 29 88"}.get(l, l) for l in lines] + ["dedge 71 72 RAW -1", "end"],
                                           "carries visit rank 70, its serial visit rank is 71"),
                 "c_unsupported_array": (lines + ["dedge %s %s WAW 0" % (dry_ranks[0], dry_ranks[1]), "end"], "covers AC2 (-1) and COMPDA column JHS only"),
                 "control_supported_arrays": (lines + ["dedge %s %s WAW -1" % (dry_ranks[0], dry_ranks[1]), "dedge %s %s WAW %d" % (dry_ranks[0], dry_ranks[1], jhs), "end"], None)}
        ev, killed = {}, has
        for name, (text, expect) in cases.items():
            path = g.w("audit_regression_%s.txt" % name)
            open(path, "w").write("\n".join(text) + "\n")
            rc, o = sh([replay, "--check-conflicts", har, "--conflicts", path])
            ev[name] = o.strip()[:260]
            killed = killed and ((rc == 1 and "CONFLICT CHECK FAIL" in o and expect in o) if expect else (rc == 0 and "slot-1 2 discharged" in o))
        g.mutant("audit.v2_rank_binding_and_slot1_proof_scope", killed, ev)

    # ------------------------------------------------------------------ 6. probe kernel, three backends
    def probe(binary, cap, backend, extra=(), env=None, tag=None, gpu=False):
        js, st = g.w("probe_%s.json" % (tag or backend)), g.w("state_%s.bin" % (tag or backend))
        cmd = [binary, "--probe", cap, "--backend", backend, "--iterations", "3", "--json", js, "--out", st] + list(extra)
        if gpu:
            e = dict(env or {})
            e["CUDA_DISABLE_PTX_JIT"] = "1"
            rc, o = sh([gpu_run, "--label", "m0-core", "--timeout", "300", "--wait", "7200", "--"] + cmd, env=e, timeout=7800)
        else:
            e = dict(env or {})
            e["SWG_BACKEND"] = "cpu"
            rc, o = sh(PIN + cmd, env=e)
        j = json.load(open(js)) if rc == 0 and os.path.exists(js) else None
        if j is not None:
            j["_state"] = st  # raw final state (float32, case-major) written by --out
        return rc, o, j

    def state(j):
        return j["_state"] if j else None

    probes = {}
    if os.path.exists(har):
        runs = [("cpu-serial", replay, "cpu-serial", [], False), ("cpu-shuffled-s1", replay, "cpu-shuffled", ["--seed", "1"], False),
                ("cpu-shuffled-s2", replay, "cpu-shuffled", ["--seed", "20261205"], False),
                ("asan-cpu-serial", g.p("build", "cpu-asan", "swg-replay"), "cpu-serial", [], False),
                ("asan-cpu-shuffled", g.p("build", "cpu-asan", "swg-replay"), "cpu-shuffled", ["--seed", "3"], False),
                ("cuda-run1", replay, "cuda", [], True), ("cuda-run2", replay, "cuda", [], True),
                ("debug-cuda", g.p("build", "debug", "swg-replay"), "cuda", [], True)]
        for tag, binary, backend, extra, gpu in runs:
            rc, o, j = probe(binary, har, backend, extra, tag=tag, gpu=gpu)
            probes[tag] = {"exit": rc, "out": o.strip()[-300:], "json": j}
        ok_all = all(v["json"] is not None for v in probes.values())
        # full byte comparison of the state files (CRC32 and SHA-256 are recorded as evidence only)
        files = {k: state(v["json"]) for k, v in probes.items()}
        ev = {k: {"bytes": os.path.getsize(f), "sha256": sha256(f), "crc32": probes[k]["json"]["state_crc"]} if f and os.path.exists(f) else None for k, f in files.items()}
        g.check("probe.bytes_identical_cpu_serial_cpu_shuffled_cuda", ok_all and same_bytes(list(files.values())), {"compare": "bytewise, all vs cpu-serial", "runs": ev})
        g.check("probe.cuda_repeat_identical", ok_all and same_bytes([files["cuda-run1"], files["cuda-run2"]]), {"compare": "bytewise", "runs": {k: ev[k] for k in ("cuda-run1", "cuda-run2")}})
        if ok_all:
            ref = probes["cpu-serial"]["json"]
            g.check("probe.counters_identical", all(v["json"]["counters"] == ref["counters"] for v in probes.values()) and ref["counters"]["rescaled"] > 0 and ref["counters"]["dry_zeroed"] > 0, ref["counters"])
            g.check("probe.schedule_proven_and_real", all(v["json"]["schedule_proven"] for v in probes.values()) and ref["grid"]["mxc"] == 99 and ref["grid"]["myc"] == 89,
                    {"grid": ref["grid"], "sweeps": [{k: s[k] for k in ("sweep", "tasks", "levels", "max_width", "conflict_edges", "dry_tasks", "boundary_tasks", "slot1_visits")} for s in ref["sweeps"]]})
            # exact claim: the device arena is allocated once and nothing later (late requests counted); the host
            # counts zero operator-new calls from the moment backend create() returned to the last sweep
            g.check("arena.zero_allocations_after_create", all(v["json"]["host_allocation_window"] == "backend create returned .. last sweep done" for v in probes.values()) and all(v["json"]["zero_allocations_after_create"] and v["json"]["arena"]["allocations"] == 1 and v["json"]["arena"]["late_requests"] == 0 and
                                                           v["json"]["host_allocations_in_solve"] == 0 and v["json"]["arena"]["bytes"] <= v["json"]["arena"]["budget_bytes"] for v in probes.values()),
                    {k: {"arena_bytes": v["json"]["arena"]["bytes"], "allocations": v["json"]["arena"]["allocations"], "late": v["json"]["arena"]["late_requests"], "host_news_in_solve": v["json"]["host_allocations_in_solve"]} for k, v in probes.items()})
            g.check("probe.no_runtime_compilation_ptx_jit_disabled", all(probes[k]["json"]["cuda_disable_ptx_jit"] == "1" for k in ("cuda-run1", "cuda-run2", "debug-cuda")),
                    {"CUDA_DISABLE_PTX_JIT": probes["cuda-run1"]["json"]["cuda_disable_ptx_jit"], "device": probes["cuda-run1"]["json"]["device"]})
            # debug-only work is reported separately and is absent from the release build: slot fill + guard
            # check launches and one 8-byte guard read-back per level (cuda debug)
            dbg, rel = probes["debug-cuda"]["json"], probes["cuda-run1"]["json"]
            level_launches = sum(r["launches"] for r in dbg["runs"])
            g.check("probe.debug_checks_ran", all(probes[k]["json"]["debug_checks"] and probes[k]["json"]["arena"]["canary_checks"] > 0 for k in ("asan-cpu-serial", "asan-cpu-shuffled", "debug-cuda")) and
                    dbg["arena"]["debug_launches"] == 2 * level_launches and dbg["arena"]["debug_d2h_transfers"] == level_launches and
                    rel["arena"]["debug_launches"] == 0 and rel["arena"]["debug_d2h_transfers"] == 0 and not rel["debug_checks"] and
                    sum(r["launches"] for r in rel["runs"]) == level_launches,
                    {"canary_checks": {k: probes[k]["json"]["arena"]["canary_checks"] for k in ("asan-cpu-serial", "asan-cpu-shuffled", "debug-cuda")},
                     "level_launches": level_launches, "debug_cuda_extra_launches": dbg["arena"]["debug_launches"], "debug_cuda_extra_d2h_transfers": dbg["arena"]["debug_d2h_transfers"],
                     "release_cuda_extra_launches": rel["arena"]["debug_launches"], "release_cuda_extra_d2h_transfers": rel["arena"]["debug_d2h_transfers"]})
        # static evidence: the shipped object holds native code for the host architecture (ARCH) and no PTX
        rc1, o1 = sh([CUOBJDUMP, "-lelf", replay])
        rc2, o2 = sh([CUOBJDUMP, "-lptx", replay])
        nelf, nptx = len(re.findall(r"ELF file\s+\d+", o1)), len(re.findall(r"PTX file\s+\d+", o2))
        g.check("probe.object_native_arch_no_ptx", rc1 == 0 and nelf >= 1 and nptx == 0 and re.fullmatch(r"sm_\d+", ARCH) is not None and ARCH in o1 and "No PTX file found" in o2,
                {"arch": ARCH, "elf_entries": o1.strip()[:300], "ptx_entries": nptx, "ptx_listing": o2.strip()[:160]})
        # batch dimension: case b of a batch == the single case b, across backends
        rc, o, jb = probe(replay, har, "cuda", ["--batch", "8"], tag="cuda-b8", gpu=True)
        rc2, o2, jc = probe(replay, har, "cpu-shuffled", ["--batch", "8", "--seed", "5"], tag="cpu-shuffled-b8")
        singles, single_files = [], []
        for b in range(8):
            _, _, js1 = probe(replay, har, "cpu-serial", ["--case-offset", str(b)], tag="cpu-serial-case%d" % b)
            singles.append(js1["state_crc"] if js1 else None)
            single_files.append(state(js1))
        okb = (bool(jb and jc) and same_bytes([state(jb), state(jc)]) and batch_equals_singles(state(jb), single_files) and
               batch_equals_singles(state(jc), single_files) and len(set(singles)) == 8)
        g.check("probe.batch8_equals_single_cases", okb, {"compare": "bytewise: cuda B=8 == cpu-shuffled B=8 == concatenation of 8 cpu-serial single cases",
                                                         "bytes": jb and os.path.getsize(state(jb)), "sha256_b8": jb and sha256(state(jb)),
                                                         "crc32_cuda_b8": jb and jb["case_crc"], "crc32_cpu_serial_single": singles})
        for j in (jb, jc):  # 190 MB each: disposable after the comparison
            if j and os.path.exists(state(j)):
                os.remove(state(j))
        # MUTANT: a probe that reads a same-level neighbour must change bytes under the shuffled-level
        # backend, and the device backend must refuse the unproven schedule (uses validation swg-replay-val, B4)
        replay_val = g.p("build", "cuda", "swg-replay-val")
        if not os.path.exists(replay_val):
            replay_val = replay
        rcm, om, jm = probe(replay_val, har, "cpu-serial", ["--mutant"], tag="mutant-cpu-serial")
        diffs, differs = {}, []
        for seed in ("1", "2", "3"):
            _, _, jx = probe(replay_val, har, "cpu-shuffled", ["--mutant", "--seed", seed], tag="mutant-cpu-shuffled-" + seed)
            diffs[seed] = jx["state_crc"] if jx else None
            differs.append(bool(jx and jm) and os.path.getsize(state(jx)) == os.path.getsize(state(jm)) and not filecmp.cmp(state(jm), state(jx), shallow=False))
        rcg, og, _ = probe(replay_val, har, "cuda", ["--mutant"], tag="mutant-cuda", gpu=True)
        g.mutant("probe.same_level_read_changes_bytes_under_shuffle", bool(jm) and not jm["schedule_proven"] and all(differs),
                 {"compare": "bytewise", "crc32_cpu_serial": jm and jm["state_crc"], "crc32_cpu_shuffled": diffs, "checker": jm and jm["sweeps"][0]["violation"]})
        g.mutant("probe.unproven_schedule_refused_on_device", rcg == 1 and "not proven" in og, og.strip()[-200:])
        # 1-D / other structured capsules run through the same path
        rc, o, jr = probe(replay, capsules["refrac"], "cpu-serial", tag="refrac-cpu-serial")
        rc2, o2, jr2 = probe(replay, capsules["refrac"], "cpu-shuffled", ["--seed", "4"], tag="refrac-cpu-shuffled")
        rc3, o3, jr3 = probe(replay, capsules["refrac"], "cuda", tag="refrac-cuda", gpu=True)
        g.check("probe.refrac_capsule_three_backends_identical", bool(jr and jr2 and jr3) and same_bytes([state(jr), state(jr2), state(jr3)]),
                {"compare": "bytewise", "grid": jr and jr["grid"], "bytes": jr and os.path.getsize(state(jr)), "crc32": [x and x["state_crc"] for x in (jr, jr2, jr3)],
                 "levels": jr and [s["levels"] for s in jr["sweeps"]]})
        rc, o, _ = probe(replay, capsules["f32harin"], "cpu-serial", tag="f32harin-refused")
        g.check("probe.unstructured_capsule_refused", rc == 1 and "unstructured" in o, o.strip()[-200:])

    # ------------------------------------------------------------------ 7. first measurements [M]
    timing = None
    if os.path.exists(har) and probes.get("cuda-run1", {}).get("json"):
        tdir = g.w("timing")
        os.makedirs(tdir)
        # one lock hold: warm-up (discarded), 5 fresh processes B=1, 3 fresh processes B=8, one
        # per-level profile each. SWG_T0_NS is taken by the launcher right before exec.
        script = r'''
set -e
R="$1"; C="$2"; T="$3"
run() { name="$1"; shift; SWG_T0_NS=$(date +%s%N) CUDA_DISABLE_PTX_JIT=1 taskset -c "$SWG_CPUS" "$R" --probe "$C" --backend cuda --json "$T/$name.json" "$@" > "$T/$name.out"; }
run warmup --iterations 2
for i in 1 2 3 4 5; do run b1_$i --iterations 20; done
for i in 1 2 3; do run b8_$i --iterations 20 --batch 8; done
# COLD: page cache of the executable and the capsule evicted before each trial, CUDA compute cache off
sync "$R" "$C"
for i in 1 2 3 4 5; do
  dd if="$R" iflag=nocache count=0 status=none; dd if="$C" iflag=nocache count=0 status=none
  fincore --bytes --noheadings -o RES,SIZE,FILE "$R" "$C" > "$T/cold_$i.fincore"
  CUDA_CACHE_DISABLE=1 run cold_$i --iterations 2
done
run b1_profile --iterations 2 --profile
run b8_profile --iterations 2 --profile --batch 8
nvidia-smi --query-gpu=name,driver_version,memory.used,utilization.gpu --format=csv,noheader > "$T/gpu.txt"
'''
        rc, o = sh([gpu_run, "--label", "m0-core", "--timeout", "600", "--wait", "7200", "--", "bash", "-c", script, "timing", replay, har, tdir], timeout=8000)
        if rc == 0:
            def load(n):
                return json.load(open(os.path.join(tdir, n + ".json")))

            def summarize(names):
                js = [load(n) for n in names]
                s1_start = [j["timeline_s"]["first_sweep_start"] for j in js]
                s1_done = [j["timeline_s"]["first_sweep_done"] for j in js]
                steady = {s: [] for s in (1, 2, 3, 4)}
                first = {s: [] for s in (1, 2, 3, 4)}
                for j in js:
                    for r in j["runs"]:
                        (first if r["iteration"] == 1 else steady)[r["sweep"]].append(r["wall_s"])
                launches = {str(r["sweep"]): r["launches"] for r in js[0]["runs"] if r["iteration"] == 1}
                iter_wall = []
                for j in js:
                    per_it = {}
                    for r in j["runs"]:
                        per_it[r["iteration"]] = per_it.get(r["iteration"], 0.0) + r["wall_s"]
                    iter_wall += [v for k, v in per_it.items() if k > 1]
                tl = js[0]["timeline_s"]
                return {"repeats": len(js), "batch": js[0]["batch"], "launches_per_sweep": launches, "launches_per_iteration": sum(launches.values()),
                        "S1_process_to_first_sweep_start_s": {"median": med(s1_start), "min": min(s1_start), "max": max(s1_start)},
                        "S1_process_to_first_sweep_done_s": {"median": med(s1_done), "min": min(s1_done), "max": max(s1_done)},
                        "timeline_first_repeat_s": tl,
                        "wall_per_sweep_steady_ms": {str(s): {"median": 1e3 * med(v), "min": 1e3 * min(v), "max": 1e3 * max(v), "n": len(v)} for s, v in steady.items()},
                        "wall_first_sweep_of_process_ms": {str(s): 1e3 * med(v) for s, v in first.items()},
                        "wall_per_iteration_steady_ms": {"median": 1e3 * med(iter_wall), "min": 1e3 * min(iter_wall), "max": 1e3 * max(iter_wall), "n": len(iter_wall)},
                        "arena": {k: js[0]["arena"][k] for k in ("bytes", "budget_bytes", "allocations", "late_requests", "slots", "slot_high_water", "threads_per_block")},
                        "state_crc": sorted({j["state_crc"] for j in js})}

            def levels(name):
                j = load(name)
                lv = [l for l in j["levels"]]
                maxw = max(l[2] for l in lv)
                narrow = [l[3] for l in lv[4:] if l[2] <= 4]
                wide = [l[3] for l in lv[4:] if l[2] >= 0.75 * maxw]
                return {"batch": j["batch"], "levels_timed": len(lv), "max_width": maxw, "note": "wall per level incl. launch + sync (profile mode), first 4 levels of the process excluded",
                        "narrow_width_le_4_us": {"median": 1e6 * med(narrow), "n": len(narrow)}, "wide_width_ge_75pct_us": {"median": 1e6 * med(wide), "n": len(wide)}}

            def stages(name):
                tl = load(name)["timeline_s"]
                st = {"exec_to_main": tl["main"], "capsule_load": tl["capsule_loaded"] - tl["main"],
                      "case_and_schedule_proof": tl["schedule_proven"] - tl["capsule_loaded"],
                      "probe_only_state_build": tl["probe_state_built"] - tl["schedule_proven"],
                      "context": tl["backend_context"], "arena": tl["backend_arena"], "upload": tl["backend_upload"],
                      "host_prepare": tl["first_sweep_start"] - tl["backend_created"],
                      "first_launch_incl_module_load": tl["backend_first_launch"],
                      "first_executing_sweep": tl["first_sweep_done"] - tl["first_sweep_start"],
                      "end_to_end": tl["first_sweep_done"]}
                st["unattributed"] = st["end_to_end"] - sum(v for k, v in st.items() if k not in ("end_to_end", "first_launch_incl_module_load"))
                return st

            def cold(names, cache):
                trials = [stages(n) for n in names]
                return {"cache": cache, "trials": trials, "limit_s": 0.5, "end_to_end_max_s": max(t["end_to_end"] for t in trials),
                        "every_trial_within_limit": all(t["end_to_end"] <= 0.5 for t in trials),
                        "median_s": {k: med([t[k] for t in trials]) for k in trials[0]}}

            cold_names = ["cold_%d" % i for i in range(1, 6)]
            evicted = [open(os.path.join(tdir, n + ".fincore")).read().split() for n in cold_names]
            COLD = {"definition": "design v1.2 §5 COLD: fresh process -> first executing sweep, per stage and end to end, every trial <= 0.5 s, PTX JIT disabled",
                    "caches": "executable + capsule evicted from the page cache before each cold trial (dd iflag=nocache; fincore RES below), CUDA_CACHE_DISABLE=1; "
                              "system libraries (libcudart, driver) stay cached: dropping them needs root [U cold-boot cost]",
                    "fincore_res_bytes_before_trial": [[int(e[0]), int(e[3])] for e in evicted],
                    "B1_cold_files": cold(cold_names, "executable+capsule evicted"),
                    "B1_warm_files": cold(["b1_%d" % i for i in range(1, 6)], "warm page cache"),
                    "B8_warm_files": cold(["b8_%d" % i for i in range(1, 4)], "warm page cache")}
            COLD["every_trial_within_limit"] = all(COLD[k]["every_trial_within_limit"] for k in ("B1_cold_files", "B1_warm_files", "B8_warm_files"))
            timing = {"COLD": COLD, "commit": commit, "dirty": dirty, "preset": "cuda", "case": "haringvliet01 grid 99x89, 36x32 bins, probe kernel (not physics)",
                      "device": load("b1_1")["device"], "gpu_state_after": open(os.path.join(tdir, "gpu.txt")).read().strip(),
                      "protocol": "one gpu_run.sh lock hold; warm-up process discarded; fresh process per repeat; CUDA_DISABLE_PTX_JIT=1; page cache warm; taskset " + CPUS,
                      "B1": summarize(["b1_%d" % i for i in range(1, 6)]), "B8": summarize(["b8_%d" % i for i in range(1, 4)]),
                      "per_level_B1": levels("b1_profile"), "per_level_B8": levels("b8_profile")}
            json.dump(timing, open(os.path.join(g.out, "timing.json"), "w"), indent=1)
            g.numbers["timing"] = timing
        g.check("measurements.COLD_every_trial_le_0.5s", timing is not None and timing["COLD"]["every_trial_within_limit"] and
                all(r == 0 and c == 0 for r, c in timing["COLD"]["fincore_res_bytes_before_trial"]),
                {k: {"end_to_end_max_s": timing["COLD"][k]["end_to_end_max_s"], "median_s": timing["COLD"][k]["median_s"]} for k in ("B1_cold_files", "B1_warm_files", "B8_warm_files")} if timing else o[-1500:])
        g.check("measurements.reported", timing is not None and len(timing["B1"]["state_crc"]) == 1 and len(timing["B8"]["state_crc"]) == 1 and
                timing["B1"]["launches_per_iteration"] > 0 and timing["B1"]["arena"]["late_requests"] == 0,
                {"B1_S1_first_sweep_done_s": timing["B1"]["S1_process_to_first_sweep_done_s"], "B1_iteration_ms": timing["B1"]["wall_per_iteration_steady_ms"],
                 "B8_iteration_ms": timing["B8"]["wall_per_iteration_steady_ms"], "launches_per_iteration": timing["B1"]["launches_per_iteration"]} if timing else o[-1500:])
    else:
        g.check("measurements.reported", False, "probe on cuda did not run")
    g.numbers["roundtrip1"] = {k: {"files": v["compare"]["files"], "identical": v["compare"]["identical"]} for k, v in rt1.items()}
    return finish(g, commit, dirty, started)


def finish(g, commit, dirty, started):
    ok = all(c["pass"] for c in g.checks.values()) and all(m["killed"] for m in g.mutants.values()) and len(g.checks) >= 42 and len(g.mutants) >= 10
    out = {"lane": "m0-core", "gate": "scripts/gate_m0_core.sh", "commit": commit, "dirty_worktree": dirty, "started_utc": started,
           "finished_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
           "pass": ok, "checks_passed": sum(c["pass"] for c in g.checks.values()), "checks_total": len(g.checks),
           "mutants_killed": sum(m["killed"] for m in g.mutants.values()), "mutants_total": len(g.mutants),
           "failed": [k for k, c in g.checks.items() if not c["pass"]] + ["mutant " + k for k, m in g.mutants.items() if not m["killed"]],
           "numbers": g.numbers, "checks": g.checks, "mutants": g.mutants}
    path = os.path.join(g.out, "gate.json")
    json.dump(out, open(path, "w"), indent=1)
    print("[gate] %s  checks %d/%d  mutants %d/%d  commit %s%s → %s" % ("PASS" if ok else "FAIL", out["checks_passed"], out["checks_total"],
                                                                         out["mutants_killed"], out["mutants_total"], commit[:12], " (DIRTY)" if dirty else "", path), flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
