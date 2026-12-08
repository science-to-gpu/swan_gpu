"""gate.json of lane m1b-nl-triad (scripts/gate_m1b_nl.sh) — FAIL-CLOSED evidence summarizer (r3, L0149).

  gate_summary.py <outdir> <commit> <dirty> <seconds> [--root R] [--old OLD_SUMMARY.py]   summary + tamper self-test
  gate_summary.py --binding <root> <outdir> <case> <commit>                               print the .done binding JSON
  gate_summary.py --check-case <outdir> <case> <commit> [--root R] [--with-done]          per-case evidence check (rc 0/1)
  gate_summary.py --mark-done <root> <outdir> <case> <commit>        write <case>.done ONLY if --check-case passes (rc 0/1)
  gate_summary.py --resume-decision <root> <outdir> <case> <commit>  print "skip" only if <case>.done holds the current
                                                                     binding AND the saved evidence passes; else "redo"
  gate_summary.py --selftest <outdir> <commit> [--root R] [--old OLD_SUMMARY.py]          self-test only

Every stage must prove itself; absence, emptiness or a producer error is a failure, never a pass:
  * every step: rc file present and as expected (V0 0, mutant exactly 1, prod 0|1), producer "ok": true, the exact
    expected (profile, backend, order, cases, rot, mutant, max_tasks), the case's own fixture paths and savepoint size,
    tasks > 0 (= the case's task count), every compared record count > 0, one arena commit and 0 late requests,
    0 NaN QTRI2 in task rows, strictly finite JSON: NaN/Infinity tokens rejected AND every number of every loaded
    document checked recursively (r2: json parses an overflowing literal such as 1e309 to inf without parse_constant);
    r3: non-finite numbers are rejected at parse time (parse_float) and ANY duplicate object member at any depth fails
    (json keeps the last member, so "seconds":1e309,"seconds":1.2 used to hide the first one from the finite walk);
  * mutants: rc 1 AND an identified physics mismatch (mismatches > 0, nonzero diff words, first-difference text);
    crash / signal / timeout / setup error (rc 2, 124, 139, ...) never counts as a kill;
  * prod differential: proddiff rc 0, no "error", word count = the exact dump layout, the five blocks, 0 non-finite words
    on both sides;
  * oracle parity: 6 files identical, serial exe = cmake/oracle_pin.txt, inst exe = the inst fingerprint;
  * static: 6 NL kernels per profile with the right FP profile, 0 stack/local bytes, >= 1 ELF and 0 PTX;
  * VRAM: all 6 configurations rc 0 with one committed allocation, consistent shapes and measured delta >= plan;
    R1 (<= 7.2 GB) is reported per configuration as a DIAGNOSTIC (manager scope decision L0149: compliant DCTA design is
    owned by m1b-m1pos-integrate), never silently;
  * release isolation (ADR-0006 §4): release_audit.py ok (exact C-ABI exports, zero NL symbols/kernels in both build and
    installed libswg_host{,_prod}.so, positive control) and, per deck and profile, the installed release swangpu{,_prod}
    with SWG_BACKEND=cuda SWG_ADMIT=implemented ran every solve on backend=fortran, refused on the NL rows, used no hook,
    and wrote output byte-identical to the serial pin (tests/m1a/cmp_run.py) over EXACTLY the deck's 7 output files
    (r2: a comparator record missing one file fails);
  * resume binding: <case>.done holds the JSON binding (commit, deck file hashes, tool binary hashes, oracle exe hashes);
    it must equal the binding recomputed now — a stale-commit or stale-input .done fails. r2: the gate writes <case>.done
    only after --check-case passed on the case's fresh evidence (--mark-done) and skips a case on a rerun only if the
    binding matches AND the saved evidence still passes (--resume-decision): a failed / timed-out case is always redone.
The tamper self-test copies the step evidence, checks the untouched copy PASSes, then applies each tamper and requires
FAIL; with --old it also records what the previous summarizer said on the same tampered copy (fail-first evidence).
"""
import glob
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys

CASES = ("m1b_nl_triad", "m1b_nl_triad_lta")
NL_ROWS = {"m1b_nl_triad": {"quadruplets.iquad": "2", "triads.itriad": "5"},
           "m1b_nl_triad_lta": {"quadruplets.iquad": "2", "triads.itriad": "1"}}
MUTANTS = {"m1b_nl_triad": {1: "DIA lambda sign", 2: "DCTA QTRI2 weight", 4: "BIPHAS tanhf arg"},
           "m1b_nl_triad_lta": {1: "DIA lambda sign", 3: "LTA Ursell branch", 4: "BIPHAS tanhf arg"}}
# step -> (backend, profile, order, cases, rot, max_tasks)
PASS_STEPS = {
    "cpu.serial": ("cpu", "strict", "serial", 1, 0, 0),
    "cpu.levels": ("cpu", "strict", "levels", 1, 0, 0),
    "cpu.shuffled": ("cpu", "strict", "shuffled", 1, 0, 0),
    "cpu.topo": ("cpu", "strict", "topo", 1, 0, 0),
    "cpu.b8": ("cpu", "strict", "shuffled", 8, 239, 0),
    "cuda.levels": ("cuda", "strict", "levels", 1, 0, 0),
    "cuda.levels.b8": ("cuda", "strict", "levels", 8, 239, 0),
    "cuda.graph.b8": ("cuda", "strict", "graph", 8, 239, 0),
    "cuda.coop.b8": ("cuda", "strict", "coop", 8, 239, 0),
    "cuda.queue.b8": ("cuda", "strict", "queue", 8, 239, 0),
    "asan": ("cpu", "strict", "shuffled", 2, 17, 400),
}
PROD_STEPS = {"cpu.prod": ("cpu", "prod", "levels", 1, 0, 0), "cuda.prod": ("cuda", "prod", "levels", 1, 0, 0)}
DIFF_KEYS = ("kmespc", "smebrk", "ursell", "biphas", "qtl2", "triad", "snl2", "source_swmatr", "batch", "uncovered")
COMPARED_KEYS = ("triad_records", "snl2_records", "qtl2_records")
PROD_BLOCKS = ("triad.IMATRA", "triad.IMATDA", "snl2.IMATRA", "snl2.IMATDA", "scalars")
VRAM_CFGS = ((36, 32, 5), (36, 31, 5), (36, 32, 1), (36, 31, 1), (36, 32, 0), (36, 31, 0))
R1_BYTES = 7200000000
BIND_TOOLS = ("build/cpu/nl_v0", "build/cpu/nl_v0_prod", "build/cuda/nl_v0", "build/cuda/nl_v0_prod", "build/cuda/nl_vram",
              "build/cpu-asan/nl_v0", "build/cpu/host/swangpu", "build/cuda/libswg_host.so", "build/cuda/libswg_host_prod.so")
# per deck: the 7 files the installed release binary writes and cmp_run.py compares with the serial pin (r2: exact set)
def release_files(case):
    return {".swg_staged", "PRINT", "swg_final.hot"} | {"%s.%s" % (case, x) for x in ("bot", "mat", "spc", "tab")}


SANITIZER = re.compile(r"AddressSanitizer|LeakSanitizer|UndefinedBehaviorSanitizer|runtime error:")


def default_root():
    return os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def binding(root, out, case, commit):
    files = {}
    for p in sorted(glob.glob(os.path.join(root, "tests", "cases", case, "*"))):
        files["deck/" + os.path.basename(p)] = sha256(p)
    for rel in BIND_TOOLS:
        p = os.path.join(root, rel)
        files[rel] = sha256(p) if os.path.isfile(p) else "missing"
    for v in ("serial", "inst"):
        p = os.path.join(out, "oracle", v, "swan.exe")
        files["oracle/" + v] = sha256(p) if os.path.isfile(p) else "missing"
    return {"commit": commit, "case": case, "files": files}


def _reject_constant(tok):
    raise ValueError("non-finite JSON token " + tok)


def _strict_parse_float(txt):
    """r3: reject a non-finite number at parse time (1e309 -> inf), before any duplicate member can hide it"""
    v = float(txt)
    if not math.isfinite(v):
        raise ValueError("non-finite JSON number " + txt)
    return v


def _no_duplicate_keys(pairs):
    """r3: json.loads keeps the LAST duplicate member; any duplicate key in any object at any depth is invalid evidence"""
    o = {}
    for k, v in pairs:
        if k in o:
            raise ValueError("duplicate JSON key: %r" % (k,))
        o[k] = v
    return o


def check_case(out, case, commit, root, with_done=False):
    """per-case verdict on the saved evidence of one case: list of failures (empty = pass)"""
    ev = Ev(out, commit, 0, 0, root)
    ev.eval_case(case, check_done=with_done)
    return ev.fails


def check_finite(o, where="$"):
    """raise on any non-finite float anywhere in a parsed JSON document (json maps an overflowing literal such as 1e309
    to inf WITHOUT calling parse_constant, so the token filter alone is not enough)"""
    if isinstance(o, float):
        if not math.isfinite(o):
            raise ValueError("non-finite number %r at %s" % (o, where))
    elif isinstance(o, dict):
        for k, v in o.items():
            check_finite(v, "%s.%s" % (where, k))
    elif isinstance(o, list):
        for i, v in enumerate(o):
            check_finite(v, "%s[%d]" % (where, i))
    return o


def loads_strict(txt):
    """one JSON document: no NaN/Infinity tokens, no non-finite number (rejected at parse time), no duplicate member at
    any depth; the post-parse finite walk stays as defense in depth"""
    return check_finite(json.loads(txt, parse_float=_strict_parse_float, parse_constant=_reject_constant,
                                   object_pairs_hook=_no_duplicate_keys))


def load_strict(path):
    """JSON object, non-empty, strictly finite (tokens and values); raises on anything else"""
    with open(path) as f:
        txt = f.read()
    if not txt.strip():
        raise ValueError("empty file")
    o = loads_strict(txt)
    if not isinstance(o, dict) or not o:
        raise ValueError("not a non-empty JSON object")
    return o


def isint(x):
    return isinstance(x, int) and not isinstance(x, bool)


class Ev:
    def __init__(self, out, commit, dirty, secs, root, ora_out=None):
        self.out, self.commit, self.dirty, self.secs, self.root = out, commit, dirty, secs, root
        self.ora_out = ora_out or out  # where oracle/ lives (the self-test evaluates a copy of steps/ only)
        self.S = os.path.join(out, "steps")
        self.fails = []

    def fail(self, msg):
        self.fails.append(msg)

    def load(self, name, suffix=".json"):
        p = os.path.join(self.S, name + suffix)
        try:
            return load_strict(p)
        except Exception as e:
            self.fail("%s%s: invalid evidence (%s)" % (name, suffix, e))
            return None

    def rc(self, name, suffix=".rc"):
        try:
            return int(open(os.path.join(self.S, name + suffix)).read().strip())
        except Exception:
            return None

    # ---- one nl_v0 step ----
    def v0_step(self, case, step, spec, kind, base_tasks, sp_bytes):
        """kind: pass | prod | mutant:<k>. Returns a compact record (or None)."""
        n = case + "." + step
        r = self.rc(n)
        j = self.load(n)
        ent = {"rc": r}
        if kind == "pass" and r != 0:
            self.fail("%s: rc=%s (want 0)" % (n, r))
        if kind == "prod" and r not in (0, 1):
            self.fail("%s: rc=%s (want 0 or 1)" % (n, r))
        if kind.startswith("mutant") and r != 1:
            self.fail("%s: rc=%s is no kill (only rc 1 with a physics mismatch counts)" % (n, r))
        if j is None:
            return ent
        backend, profile, order, ncase, rot, maxt = spec
        mut = int(kind.split(":")[1]) if kind.startswith("mutant") else 0
        if j.get("ok") is not True:
            self.fail(n + ": producer ok != true")
        want = {"backend": backend, "profile": profile, "order": order, "rot": rot, "mutant": mut, "max_tasks": maxt}
        for k, v in want.items():
            if j.get(k) != v:
                self.fail("%s: %s=%r, expected %r" % (n, k, j.get(k), v))
        inp = j.get("inputs") or {}
        wd = "/work_%s/" % case
        if not (str(inp.get("capsule", "")).endswith(wd + "cap.0001.swgc") and str(inp.get("sp", "")).endswith(wd + "fx/inst/sp.swgsp")):
            self.fail("%s: inputs not bound to the %s fixture (%s)" % (n, case, inp))
        if not isint(inp.get("capsule_bytes")) or inp["capsule_bytes"] <= 0 or inp.get("sp_bytes") != sp_bytes:
            self.fail("%s: input sizes capsule=%s sp=%s (parity sp_bytes %s)" % (n, inp.get("capsule_bytes"), inp.get("sp_bytes"), sp_bytes))
        sec = j.get("seconds")
        if not isinstance(sec, (int, float)) or isinstance(sec, bool) or sec < 0 or (backend == "cuda" and sec <= 0):
            self.fail("%s: seconds=%r" % (n, sec))
        v = j.get("v0")
        if not isinstance(v, dict):
            self.fail(n + ": no v0 object")
            return ent
        tasks, cases_, mism = v.get("tasks"), v.get("cases"), v.get("mismatches")
        diffs, comp, ar, f3 = v.get("diffs") or {}, v.get("compared") or {}, v.get("arena") or {}, v.get("fac3ww") or {}
        ent.update(tasks=tasks, cases=cases_, mismatches=mism, uncovered=diffs.get("uncovered"), arena=ar, seconds=sec,
                   first=str(v.get("first", ""))[:160])
        if not isint(tasks) or tasks <= 0:
            self.fail("%s: tasks=%r (empty result)" % (n, tasks))
        elif maxt:
            if tasks > maxt or (base_tasks and tasks > base_tasks):
                self.fail("%s: tasks=%d exceeds --max-tasks %d / case %s" % (n, tasks, maxt, base_tasks))
        elif base_tasks is not None and tasks != base_tasks:
            self.fail("%s: tasks=%d != %d of the case" % (n, tasks, base_tasks))
        if cases_ != ncase:
            self.fail("%s: cases=%r, expected %d" % (n, cases_, ncase))
        if v.get("itriad") != {"m1b_nl_triad": 5, "m1b_nl_triad_lta": 1}[case] or v.get("iquad") != 2:
            self.fail("%s: itriad/iquad %r/%r do not match the deck" % (n, v.get("itriad"), v.get("iquad")))
        if sorted(diffs) != sorted(DIFF_KEYS) or not all(isint(diffs[k]) and diffs[k] >= 0 for k in diffs):
            self.fail("%s: diffs schema %s" % (n, sorted(diffs)))
        for k in COMPARED_KEYS:
            if not isint(comp.get(k)) or comp[k] <= 0:
                self.fail("%s: compared.%s=%r (nothing compared)" % (n, k, comp.get(k)))
        if ar.get("allocations") != 1 or ar.get("late_requests") != 0 or not isint(ar.get("bytes")) or ar["bytes"] <= 0:
            self.fail("%s: R1 arena %s" % (n, ar))
        if f3.get("task_nan_entries") != 0:
            self.fail("%s: NaN QTRI2 in a task row (%r)" % (n, f3.get("task_nan_entries")))
        if not isint(mism) or mism < 0:
            self.fail("%s: mismatches=%r" % (n, mism))
            return ent
        dsum = sum(diffs[k] for k in diffs if k != "uncovered" and isint(diffs[k]))
        if diffs.get("uncovered") != 0:
            self.fail("%s: %r uncovered records" % (n, diffs.get("uncovered")))
        if kind == "pass" and (mism != 0 or dsum != 0 or v.get("first")):
            self.fail("%s: mismatches=%s diff words=%s %s" % (n, mism, dsum, str(v.get("first"))[:160]))
        if kind.startswith("mutant") and not (mism > 0 and dsum > 0 and v.get("first")):
            self.fail("%s: no identified physics mismatch (mismatches=%s diff words=%s)" % (n, mism, dsum))
        return ent

    def parity(self, case):
        try:
            txt = open(os.path.join(self.S, case + ".parity.txt")).read().strip()
            kv = dict(t.split("=", 1) for t in txt.split() if "=" in t)
        except Exception as e:
            self.fail("%s: no parity record (%s)" % (case, e))
            return None, None
        pin = None
        try:
            pin = re.search(r"^exe_sha256: (\S+)", open(os.path.join(self.root, "cmake", "oracle_pin.txt")).read(), re.M).group(1)
        except Exception:
            self.fail("cmake/oracle_pin.txt unreadable")
        inst = None
        try:
            inst = re.search(r"^exe_sha256: (\S+)", open(os.path.join(self.S, "inst.fingerprint")).read(), re.M).group(1)
        except Exception:
            self.fail("inst.fingerprint missing")
        ok = (kv.get("case") == case and kv.get("parity_files") == "6" and kv.get("identical") == "1" and pin
              and kv.get("serial_exe") == pin and inst and kv.get("inst_exe") == inst and kv.get("sp_bytes", "").isdigit()
              and int(kv["sp_bytes"]) > 0)
        if not ok:
            self.fail("%s: oracle parity record %s" % (case, txt[:200]))
        return txt, (int(kv["sp_bytes"]) if kv.get("sp_bytes", "").isdigit() else None)

    def proddiff(self, case, b, base_tasks):
        n = "%s.proddiff.%s" % (case, b)
        r = self.rc(n)
        p = self.load(n)
        if r != 0:
            self.fail("%s: rc=%s" % (n, r))
        if p is None:
            return None
        if "error" in p:
            self.fail("%s: producer error %s" % (n, str(p["error"])[:120]))
        words, nb, blocks = p.get("words"), p.get("nb"), p.get("blocks")
        wd = "/work_%s/" % case
        if not (str(p.get("ref", "")).endswith(wd + "strict.%s.bin" % b) and str(p.get("cand", "")).endswith(wd + "prod.%s.bin" % b)):
            self.fail("%s: dumps not bound to %s/%s (%s, %s)" % (n, case, b, p.get("ref"), p.get("cand")))
        if nb not in (1152, 1116) or not isint(words) or not base_tasks or words != base_tasks * (4 * nb + 4):
            self.fail("%s: layout words=%r nb=%r (want %s x (4 nb + 4))" % (n, words, nb, base_tasks))
        if not isinstance(blocks, dict) or sorted(blocks) != sorted(PROD_BLOCKS):
            self.fail("%s: blocks %s" % (n, sorted(blocks) if isinstance(blocks, dict) else blocks))
            return {"differ_total": p.get("differ_total"), "error": p.get("error")}
        tot = 0
        for nme, blk in blocks.items():
            if blk.get("nonfinite_ref") != 0 or blk.get("nonfinite_cand") != 0:
                self.fail("%s: %s non-finite words ref=%s cand=%s" % (n, nme, blk.get("nonfinite_ref"), blk.get("nonfinite_cand")))
            tot += blk.get("differ", 0) if isint(blk.get("differ")) else 0
        if sum(blk.get("words", 0) for blk in blocks.values()) != words or p.get("differ_total") != tot:
            self.fail("%s: block words/differ totals inconsistent" % n)
        return {"differ_total": p.get("differ_total"), "blocks": blocks}

    def release_case(self, case):
        res = {}
        for prof in ("strict", "prod"):
            n = "%s.release.%s" % (case, prof)
            ent = {"run_rc": self.rc(n), "cmp_rc": self.rc(n, ".cmprc")}
            if ent["run_rc"] != 0 or ent["cmp_rc"] != 0:
                self.fail("%s: hosted run rc=%s, cmp rc=%s" % (n, ent["run_rc"], ent["cmp_rc"]))
            c = self.load(n, ".cmp.json")
            recs = []
            try:
                recs = [loads_strict(ln) for ln in open(os.path.join(self.S, n + ".run.jsonl")) if ln.strip()]
                if not recs or not all(isinstance(x, dict) for x in recs):
                    raise ValueError("no record objects")
            except Exception as e:
                self.fail("%s: run record unreadable (%s)" % (n, e))
            disp = [x for x in recs if x.get("type") == "dispatch"]
            run = [x for x in recs if x.get("type") == "run"]
            ent["dispatches"] = len(disp)
            if c is not None:
                ent.update(ok=c.get("ok"), identical=c.get("identical"), backends=c.get("backends"))
                files = c.get("files") or {}
                if not isinstance(files, dict) or set(files) != release_files(case):
                    self.fail("%s: compared output set %s != the deck's %d files %s" % (
                        n, sorted(files) if isinstance(files, dict) else files, len(release_files(case)), sorted(release_files(case))))
                    files = {}
                if (c.get("ok") is not True or c.get("problems") or not files or any(v != "identical" for v in files.values())
                        or c.get("identical") != len(files) or not c.get("backends") or any(x != "fortran" for x in c["backends"])
                        or any(c.get("test_hooks") or [])):
                    self.fail("%s: release refusal not clean vs serial (%s)" % (n, str(c.get("problems"))[:200]))
                if c.get("dispatches") != len(disp):
                    self.fail("%s: cmp saw %s dispatches, record has %d" % (n, c.get("dispatches"), len(disp)))
            if len(run) != 1 or run[0].get("fp_profile") != prof or not run[0].get("libswg") or not self.commit.startswith(str(run[0]["libswg"])):
                self.fail("%s: run record profile/commit %s (want %s @ %s)" % (n, run[:1], prof, self.commit[:12]))
            if not disp:
                self.fail(n + ": no dispatch")
            for d in disp:
                rows = {r.get("id"): r for r in d.get("gate_rows") or []}
                bad = [k for k, val in NL_ROWS[case].items()
                       if k not in rows or rows[k].get("value") != val or rows[k].get("status") == "gpu-validated"]
                if d.get("backend") != "fortran" or d.get("gpu_admitted") is not False or bad or (d.get("test_hooks") or []):
                    self.fail("%s: dispatch %s backend=%s admitted=%s NL rows %s" % (n, d.get("n"), d.get("backend"), d.get("gpu_admitted"), bad or "ok"))
            ent["reason"] = disp[0].get("reason", "")[:160] if disp else None
            res[prof] = ent
        return res

    def release_dso(self):
        r = self.rc("release_dso")
        a = self.load("release_dso")
        if r != 0:
            self.fail("release_dso: rc=%s" % r)
        if a is None:
            return None
        dsos = a.get("dsos") or {}
        want = {"build/libswg_host.so", "build/libswg_host_prod.so", "installed/libswg_host.so", "installed/libswg_host_prod.so"}
        if a.get("ok") is not True or a.get("problems") or set(dsos) != want:
            self.fail("release_dso: not isolated (%s; dsos %s)" % (str(a.get("problems"))[:200], sorted(dsos)))
        try:
            m = open(os.path.join(self.root, "src", "abi", "swg.map")).read()
            glob_ = sorted(s.strip() for s in re.search(r"global:(.*?)local:", re.sub(r"/\*.*?\*/", "", m, flags=re.S), re.S).group(1).replace("\n", " ").split(";") if s.strip())
        except Exception:
            glob_ = None
            self.fail("src/abi/swg.map unreadable")
        for k, d in dsos.items():
            hits = sum(len(d.get(h) or []) for h in ("nl_hits_symtab", "nl_hits_dynsym", "nl_hits_strings", "nl_hits_device"))
            if (glob_ is None or d.get("exports") != sorted(set(glob_) | {"SWG_1"}) or hits or d.get("problems")
                    or not isint(d.get("device_elf_files")) or d["device_elf_files"] < 1 or d.get("device_ptx_files") != 0):
                self.fail("release_dso: %s exports/NL hits/device code wrong" % k)
        for k in ("nl_v0", "nl_v0_prod"):
            if not any("nlv0" in h.lower() for h in ((a.get("controls") or {}).get(k) or {}).get("hits", [])):
                self.fail("release_dso: positive control %s found no NL kernel" % k)
        return {k: {"exports": len(d.get("exports") or []), "device_functions": d.get("device_functions"),
                    "device_elf_files": d.get("device_elf_files"), "device_ptx_files": d.get("device_ptx_files")} for k, d in dsos.items()}

    def vram(self):
        out = {}
        for mdc, msc, it in VRAM_CFGS:
            n = "vram_%dx%d_t%d" % (mdc, msc, it)
            r = self.rc(n)
            j = self.load(n)
            if r != 0:
                self.fail("%s: rc=%s (3 = cudaMalloc refused)" % (n, r))
            if j is None:
                continue
            b, m = j.get("bytes") or {}, j.get("measured") or {}
            comp = sum(b.get(k, 0) for k in ("ac2", "qtri2", "qtri1", "slots") if isint(b.get(k)))
            ok = (j.get("npoints") == 1000000 and j.get("mdc") == mdc and j.get("msc") == msc and j.get("itriad") == it
                  and j.get("slots") == 1000 and b.get("ac2") == 1000000 * mdc * msc * 4 and isint(b.get("planned_total"))
                  and comp <= b["planned_total"] < comp + 4096 and ((b.get("qtri2") == 0) == (it == 0))
                  and m.get("alloc") is True and m.get("committed") == 1 and isint(m.get("device_delta"))
                  and m["device_delta"] >= b["planned_total"] and isint(m.get("free_before")) and isint(m.get("free_after"))
                  and m["free_before"] - m["free_after"] == m["device_delta"] and j.get("budget_r1") == R1_BYTES)
            if not ok:
                self.fail("%s: allocation evidence incomplete/inconsistent (%s)" % (n, json.dumps(j)[:200]))
                continue
            out["%dx%d_t%d" % (mdc, msc, it)] = {"planned_bytes": b["planned_total"], "device_delta": m["device_delta"],
                                                 "r1_budget": R1_BYTES, "r1_compliant": m["device_delta"] <= R1_BYTES,
                                                 "excess_vs_r1": max(0, m["device_delta"] - R1_BYTES), "raw": j}
        return out

    def static(self):
        st = {}
        for b, prof in (("nl_v0", "StrictProfile"), ("nl_v0_prod", "ProdProfile")):
            txt = open(os.path.join(self.S, "resusage_%s.txt" % b)).read() if os.path.exists(os.path.join(self.S, "resusage_%s.txt" % b)) else ""
            nl, lines = [], txt.splitlines()
            for i, ln in enumerate(lines):
                if "NlV0PointFn" in ln and i + 1 < len(lines):
                    mm = re.search(r"REG:(\d+) STACK:(\d+) SHARED:(\d+) LOCAL:(\d+)", lines[i + 1])
                    if mm:
                        nl.append({"name": ln, "reg": int(mm.group(1)), "stack": int(mm.group(2)), "local": int(mm.group(4))})
            def count(fn, pat):
                p = os.path.join(self.S, fn)
                return sum(1 for ln in open(p) if re.match(pat, ln)) if os.path.exists(p) else None
            nptx = count("ptx_%s.txt" % b, r"^PTX file\s+\d+:")
            nelf = count("elf_%s.txt" % b, r"^ELF file\s+\d+:")
            st[b] = {"nl_kernels": len(nl), "max_reg": max((k["reg"] for k in nl), default=None),
                     "spill_stack_or_local": sum(k["stack"] + k["local"] for k in nl), "ptx_files": nptx, "elf_files": nelf}
            if len(nl) != 6 or not all(prof in k["name"] for k in nl):
                self.fail("%s: %d NL kernels with %s in cuobjdump -res-usage (want 6)" % (b, len(nl), prof))
            if st[b]["spill_stack_or_local"] != 0:
                self.fail(b + ": stack/local (spill) bytes in NL kernels")
            if nptx != 0 or nelf is None or nelf < 1:
                self.fail("%s: PTX files %s, ELF files %s (want 0 / >= 1)" % (b, nptx, nelf))
        return st

    def done(self, case):
        p = os.path.join(self.S, case + ".done")
        try:
            got = load_strict(p)
        except Exception as e:
            self.fail("%s.done: invalid resume marker (%s)" % (case, e))
            return None
        want = binding(self.root, self.ora_out, case, self.commit)
        if got != want:
            diff = sorted(k for k in set(got.get("files", {})) | set(want["files"]) if got.get("files", {}).get(k) != want["files"].get(k))
            self.fail("%s.done: binding stale (commit %s vs %s; differing %s)" % (case, str(got.get("commit"))[:12], self.commit[:12], diff[:6]))
        return want

    def eval_case(self, case, check_done=True):
        """every per-case check (parity, V0 steps, witnesses, mutants, prod, ASan, release refusal) + the .done binding"""
        if case not in CASES:
            self.fail("unknown case %r" % case)
            return {}
        c = {"steps": {}, "prod": {}, "mutants": {}}
        c["binding"] = self.done(case) if check_done else None
        c["parity"], sp_bytes = self.parity(case)
        base = None
        lv = self.load(case + ".cpu.serial")
        if lv and isint((lv.get("v0") or {}).get("tasks")) and lv["v0"]["tasks"] > 0:
            base = lv["v0"]["tasks"]
        else:
            self.fail(case + ": no baseline task count (cpu.serial)")
        for s, spec in PASS_STEPS.items():
            c["steps"][s] = self.v0_step(case, s, spec, "pass", base, sp_bytes)
        lv = self.load(case + ".cpu.levels")
        if lv and isinstance(lv.get("v0"), dict):
            v = lv["v0"]
            ev = v.get("events") or {}
            c["witnesses"], c["compared"], c["fac3ww"], c["fac4ww"] = ev, v.get("compared"), v.get("fac3ww"), v.get("fac4ww")
            need = ["ursell_ge_10", "triad_urs_on", "triad_urs_off", "snl2_ran", "snl2_skip_ursell", "ursell_set", "ursell_kept"]
            need.append("dcta_pairs" if case == "m1b_nl_triad" else "lta_idw")
            for w in need:
                if not isint(ev.get(w)) or ev[w] <= 0:
                    self.fail("%s: witness %s missing" % (case, w))
        for m, what in MUTANTS[case].items():
            e = self.v0_step(case, "mutant%d" % m, ("cpu", "strict", "levels", 1, 0, 0), "mutant:%d" % m, base, sp_bytes)
            c["mutants"][what] = {"rc": e.get("rc"), "mismatches": e.get("mismatches"),
                                  "killed": e.get("rc") == 1 and isint(e.get("mismatches")) and e["mismatches"] > 0}
        for b in ("cpu", "cuda"):
            e = self.v0_step(case, b + ".prod", PROD_STEPS[b + ".prod"], "prod", base, sp_bytes)
            d = self.proddiff(case, b, base)
            c["prod"][b] = {"vs_oracle_mismatches": e.get("mismatches"), "seconds": e.get("seconds"), "diff": d,
                            "strict_seconds": c["steps"].get("cuda.levels", {}).get("seconds") if b == "cuda" else None}
        try:
            errtxt = open(os.path.join(self.S, case + ".asan.err"), errors="replace").read()
            if SANITIZER.search(errtxt):
                self.fail(case + ".asan: sanitizer report in stderr")
        except Exception:
            self.fail(case + ".asan: no stderr record")
        c["release"] = self.release_case(case)
        return c

    def run(self):
        cases = {}
        for case in CASES:
            cases[case] = self.eval_case(case)
        doc = {"lane": "m1b-nl-triad", "commit": self.commit, "dirty": bool(self.dirty), "seconds": self.secs,
               "scope": "L0149: V0 bitwise physics (SWSNL2 + SWLTA + SWDCTA + SINTGRL NL moments) + 10^6-pt R1 diagnostic "
                        "measurement + release-DSO isolation; composed V2 and the R1-compliant DCTA design are owned by "
                        "m1b-m1pos-integrate",
               "cases": cases, "static": self.static(), "vram": self.vram(), "release_dso": self.release_dso()}
        if self.dirty:
            self.fail("dirty worktree (%d files)" % self.dirty)
        doc["fails"] = self.fails
        doc["verdict"] = "PASS" if not self.fails else "FAIL"
        return doc


# ---------------- tamper self-test ----------------
def _rw(path, fn):
    o = json.load(open(path))
    fn(o)
    json.dump(o, open(path, "w"))


def _put(path, text):
    with open(path, "w") as f:
        f.write(text)


def tampers():
    C, L = "m1b_nl_triad", "m1b_nl_triad_lta"
    T = {}
    T["empty_cuda_v0_file"] = lambda S: _put(os.path.join(S, C + ".cuda.levels.json"), "")
    T["empty_cuda_v0_result"] = lambda S: _rw(os.path.join(S, C + ".cuda.levels.json"), lambda o: (
        o["v0"].update(tasks=0, compared={"triad_records": 0, "snl2_records": 0, "qtl2_records": 0}, mismatches=0)))
    T["cuda_v0_object_empty"] = lambda S: _put(os.path.join(S, L + ".cuda.queue.b8.json"), "{}\n")
    T["cuda_v0_relabelled_cpu"] = lambda S: _rw(os.path.join(S, C + ".cuda.graph.b8.json"), lambda o: o.update(backend="cpu"))
    T["v0_other_case_fixture"] = lambda S: shutil.copy(os.path.join(S, L + ".cpu.topo.json"), os.path.join(S, C + ".cpu.topo.json"))
    T["v0_nan_payload"] = lambda S: _put(os.path.join(S, C + ".cpu.shuffled.json"),
                                          open(os.path.join(S, C + ".cpu.shuffled.json")).read().replace('"seconds":', '"seconds":NaN,"x":', 1))
    T["v0_producer_not_ok"] = lambda S: _rw(os.path.join(S, L + ".cpu.b8.json"), lambda o: o.update(ok=False))
    T["prod_size_mismatch_error"] = lambda S: _put(os.path.join(S, C + ".proddiff.cuda.json"), json.dumps(
        {"ref": "x/work_%s/strict.cuda.bin" % C, "cand": "x/work_%s/prod.cuda.bin" % C, "words": 8799696,
         "error": "size mismatch 8799696 vs 0"}))
    T["prod_nonfinite_cand"] = lambda S: _rw(os.path.join(S, L + ".proddiff.cuda.json"),
                                             lambda o: o["blocks"]["snl2.IMATDA"].update(nonfinite_cand=3))
    T["prod_rc_error"] = lambda S: _put(os.path.join(S, C + ".cuda.prod.rc"), "2\n")
    T["vram_oom"] = lambda S: (_rw(os.path.join(S, "vram_36x32_t5.json"), lambda o: o["measured"].update(
        committed=0, free_after=o["measured"]["free_before"], device_delta=0)), _put(os.path.join(S, "vram_36x32_t5.rc"), "3\n"))
    T["vram_oom_rc0"] = lambda S: _rw(os.path.join(S, "vram_36x31_t1.json"), lambda o: o["measured"].update(
        committed=0, free_after=o["measured"]["free_before"], device_delta=0))
    T["vram_missing_config"] = lambda S: os.remove(os.path.join(S, "vram_36x31_t0.json"))
    T["stale_commit_done"] = lambda S: _rw(os.path.join(S, C + ".done"), lambda o: o.update(commit="f195441d374c66a891c0fab508d23768d8d28663"))
    T["stale_deck_done"] = lambda S: _rw(os.path.join(S, L + ".done"), lambda o: o["files"].update({"deck/INPUT.swn": "0" * 64}))
    T["filename_only_done"] = lambda S: _put(os.path.join(S, C + ".done"), "")
    T["mutant_crash_rc139"] = lambda S: _put(os.path.join(S, C + ".mutant2.rc"), "139\n")
    T["mutant_timeout_rc124"] = lambda S: _put(os.path.join(S, L + ".mutant3.rc"), "124\n")
    T["mutant_setup_error"] = lambda S: (_put(os.path.join(S, L + ".mutant1.rc"), "2\n"), os.remove(os.path.join(S, L + ".mutant1.json")))
    T["asan_report"] = lambda S: _put(os.path.join(S, C + ".asan.err"), "x.cpp:1:2: runtime error: signed integer overflow\n")
    T["parity_not_pin"] = lambda S: _put(os.path.join(S, L + ".parity.txt"),
                                         open(os.path.join(S, L + ".parity.txt")).read().replace("serial_exe=bbd8", "serial_exe=0000"))
    T["ptx_present"] = lambda S: _put(os.path.join(S, "ptx_nl_v0_prod.txt"), "PTX file    1: x.sm_61.ptx\n")
    T["release_dso_nl_symbol"] = lambda S: _rw(os.path.join(S, "release_dso.json"), lambda o: (
        o["dsos"]["installed/libswg_host_prod.so"].update(nl_hits_device=["NlV0"]), o.update(ok=True, problems=[])))
    T["release_dso_extra_export"] = lambda S: _rw(os.path.join(S, "release_dso.json"), lambda o: (
        o["dsos"]["build/libswg_host.so"]["exports"].append("swg_nl_triad_run")))
    T["release_admitted_cuda"] = lambda S: _put(os.path.join(S, L + ".release.prod.run.jsonl"), "".join(
        (json.dumps(dict(json.loads(ln), backend="cuda", gpu_admitted=True)) if '"dispatch"' in ln else ln.rstrip("\n")) + "\n"
        for ln in open(os.path.join(S, L + ".release.prod.run.jsonl")) if ln.strip()))
    T["release_output_differs"] = lambda S: _rw(os.path.join(S, C + ".release.strict.cmp.json"), lambda o: (
        o.update(ok=False), o["problems"].append("PRINT differs"), o["files"].update(PRINT="DIFFERENT")))
    T["release_run_failed"] = lambda S: _put(os.path.join(S, C + ".release.prod.rc"), "124\n")
    # r2 (Pass-2 delta probes): an overflowing literal parses to inf without parse_constant; one output dropped from the
    # release comparator record (identical count kept consistent)
    T["v0_numeric_overflow"] = lambda S: _put(os.path.join(S, C + ".cuda.levels.json"),
                                              open(os.path.join(S, C + ".cuda.levels.json")).read().replace('"seconds":', '"seconds":1e309,"x":', 1))
    T["release_missing_output"] = lambda S: _rw(os.path.join(S, L + ".release.strict.cmp.json"), lambda o: (
        o["files"].pop(L + ".tab"), o.update(identical=len(o["files"]))))
    # r3 (Pass-3 delta probes): duplicate members -- json keeps the last one, hiding a non-finite / contradicting first
    T["dup_top_overflow"] = lambda S: _put(os.path.join(S, C + ".cuda.levels.json"), open(os.path.join(
        S, C + ".cuda.levels.json")).read().replace('"seconds":', '"seconds":1e309,"seconds":', 1))
    T["dup_nested_overflow"] = lambda S: _put(os.path.join(S, L + ".cpu.levels.json"), open(os.path.join(
        S, L + ".cpu.levels.json")).read().replace('"tasks":', '"tasks":1e309,"tasks":', 1))
    T["dup_finite_ok"] = lambda S: _put(os.path.join(S, C + ".cpu.b8.json"), open(os.path.join(
        S, C + ".cpu.b8.json")).read().replace('{"ok":', '{"ok":false,"ok":', 1))
    return T


def selftest(out, commit, root, old=None):
    """returns (ok, record). Evaluates copies of out/steps only; out itself is never modified."""
    tmp = os.path.join(out, "selftest_tmp")
    if os.path.isdir(tmp):
        shutil.rmtree(tmp)
    rec = {"control": None, "tampers": {}, "old_summary": old}
    ok = True

    def evaluate(tag, fn):
        d = os.path.join(tmp, tag)
        shutil.copytree(os.path.join(out, "steps"), os.path.join(d, "steps"))
        if fn:
            try:
                fn(os.path.join(d, "steps"))
            except Exception as e:  # the evidence the tamper needs is absent: the self-test cannot prove anything
                shutil.rmtree(d)
                return {"verdict": "NOT-APPLICABLE", "error": "%s: %s" % (type(e).__name__, e)}
        doc = Ev(d, commit, 0, 0, root, ora_out=out).run()
        r = {"verdict": doc["verdict"], "fails": len(doc["fails"]), "first": doc["fails"][:2]}
        if old:
            p = subprocess.run([sys.executable, old, d, commit, "0", "0"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            r["old_verdict"] = (p.stdout.strip().splitlines() or ["?"])[0]
        shutil.rmtree(d)
        return r

    try:
        rec["control"] = evaluate("control", None)
        if rec["control"]["verdict"] != "PASS":
            ok = False
        for name, fn in tampers().items():
            r = evaluate(name, fn)
            rec["tampers"][name] = r
            if r["verdict"] != "FAIL":
                ok = False
    finally:
        if os.path.isdir(tmp):
            shutil.rmtree(tmp)
    rec["ok"] = ok
    rec["n_tampers"] = len(rec["tampers"])
    rec["n_failed_closed"] = sum(1 for r in rec["tampers"].values() if r["verdict"] == "FAIL")
    return ok, rec


def _opt(args, name, default=None):
    if name in args:
        i = args.index(name)
        v = args[i + 1]
        del args[i:i + 2]
        return v
    return default


def main(argv):
    args = list(argv[1:])
    root = _opt(args, "--root", default_root())
    old = _opt(args, "--old")
    if args and args[0] == "--binding":
        _, r, out, case, commit = args
        print(json.dumps(binding(r, out, case, commit), sort_keys=True))
        return 0
    if args and args[0] == "--check-case":
        with_done = "--with-done" in args
        args = [a for a in args if a != "--with-done"]
        _, out, case, commit = args
        fails = check_case(out, case, commit, root, with_done)
        print(json.dumps({"case": case, "ok": not fails, "fails": fails}, indent=1))
        return 0 if not fails else 1
    if args and args[0] == "--mark-done":
        # the ONLY writer of <case>.done: remove any old marker, check the fresh evidence, write the binding on PASS only
        _, r, out, case, commit = args
        p = os.path.join(out, "steps", case + ".done")
        if os.path.lexists(p):
            os.remove(p)
        fails = check_case(out, case, commit, r, with_done=False)
        print(json.dumps({"case": case, "ok": not fails, "fails": fails}, indent=1))
        if fails:
            return 1
        with open(p, "w") as f:
            f.write(json.dumps(binding(r, out, case, commit), sort_keys=True) + "\n")
        return 0
    if args and args[0] == "--resume-decision":
        # skip ONLY with a valid marker of the current binding AND saved evidence that still passes every case check
        _, r, out, case, commit = args
        try:
            ok = os.path.isfile(os.path.join(out, "steps", case + ".done")) and not check_case(out, case, commit, r, with_done=True)
        except Exception:
            ok = False
        print("skip" if ok else "redo")
        return 0
    if args and args[0] == "--selftest":
        _, out, commit = args
        ok, rec = selftest(out, commit, root, old)
        print(json.dumps(rec, indent=1))
        return 0 if ok else 1
    out, commit, dirty, secs = args[0], args[1], int(args[2]), int(args[3])
    doc = Ev(out, commit, dirty, secs, root).run()
    st_ok, rec = selftest(out, commit, root, old)
    doc["selftest"] = rec
    if not st_ok:
        doc["fails"].append("tamper self-test: control %s, %d/%d tampers failed closed" %
                            (rec["control"] and rec["control"]["verdict"], rec["n_failed_closed"], rec["n_tampers"]))
        doc["verdict"] = "FAIL"
    with open(os.path.join(out, "gate.json"), "w") as f:
        json.dump(doc, f, indent=1)
        f.write("\n")
    print("verdict", doc["verdict"], "fails", len(doc["fails"]), "selftest", "%d/%d tampers FAIL, control %s" %
          (rec["n_failed_closed"], rec["n_tampers"], rec["control"] and rec["control"]["verdict"]))
    for x in doc["fails"][:20]:
        print("  ", x)
    return 0 if doc["verdict"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
