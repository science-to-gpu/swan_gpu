#!/usr/bin/env python3
"""Portable promotion gate of lane v24-unstruct-promo: the OPTG=5 unstructured-mesh slice (UnstructSession) under its
own airtight release scope (unstruct_release_admissible, src/unstruct/unstruct_case.h) for SWAN_GPU v2.4.0, with the
official TU Delft Haringvliet mesh f32harin bit-exact and timed. Runnable unchanged on sm_61 (dev-host) and natively on
sm_120 (Wave-2).

Sub-commands
  selftest                    scorer negative probes (no build, no GPU).
  mkdecks --oracle EXE --work DIR
                              regenerate tests/unstruct/decks/v24_*/INPUT.swn (deterministic text) and pin the serial-oracle
                              outputs of every in-scope deck in tests/unstruct/decks/v24_manifest.json (oracle sha256 must
                              be the pinned bbd80445).
  gate --build-cpu DIR --build-cuda DIR --oracle EXE --mode val|release [--pre-flip] --out DIR [--allow-dirty]
                              the pre-registered gate (writes DIR/gate.json atomically; exit 0 only on pass).

Modes
  val                  full validation gate on the validation binaries (SWG_ADMIT=implemented) + the release behaviour
                       expected from the CURRENT features.yaml row grid.type=unstructured (informational for val).
  release --pre-flip   Wave-1 (v2.4.0 before the row flip): grid.type=unstructured MUST still be gpu-implemented; every
                       release binary refuses every in-scope deck at the feature gate (-4, no outputs, Fortran fallback
                       byte-identical), the release-scope C++ matrix passes and the release create is refused_by_gate.
  release              Wave-2 (after the flip): grid.type=unstructured MUST be gpu-validated (never derived passively); every
                       in-scope deck whose rows are all gpu-validated MUST be admitted by the release unstruct slice and be
                       byte-identical to the oracle (non-vacuous summary), every out-of-scope deck refused with its
                       pre-registered reason.

Gate steps (case by case: stage -> run -> compare -> delete; every step fails closed):
  provenance   git HEAD + clean tree (and unchanged at the end), sha256 of every binary used, pinned oracle identity,
               deck / input sha256 vs manifest, manifest census == pre-registered deck table.
  cubin        offline nvcc of src/unstruct/unstruct_exec_cuda.cu for sm_61 AND sm_120 (strict --fmad=false, mutants
               compiled out): 0 warnings, 0 spill bytes, 0 stack / lmem; cuobjdump --list-ptx rc 0 and 0 PTX on every
               CUDA DSO (release + validation), --list-elf names the build arch.
  parity       [val] every in-scope deck through val/host/swangpu (SWG_ADMIT=implemented SWG_FALLBACK=none) on the CPU AND
               the CUDA backend vs a live run of the pinned serial oracle: every output byte-identical (PRINT modulo line
               3), live oracle outputs == manifest pins, every dispatch slice=unstruct / backend / advance_status 0 /
               uncovered 0 / pre-registered effective options + ICOND sequence / branch witnesses > 0, CPU == CUDA
               counters.
  capsules     [val] SWG_CAPSULE dump of every in-scope deck -> CUDA test_unstruct_exec --capsule --hot --cuda --perm-seeds 3:
               CPU + CUDA AC2 == oracle hotfile, CUDA == CPU on AC2 + COMPDA, 3 permuted-within-level seeds 0 diffs (CPU and
               CUDA); live OPTG=5 mutants 1..8 killed on test_unstruct_exec_val (rc 1 = completed comparator mismatch, the
               mutated side differs from the oracle hotfile); release-scope replay of every in-scope capsule
               (test_unstruct_session_release --release-caps, CPU + CUDA builds), refusal of every out-of-scope capsule
               (--release-refuse-caps) with its pre-registered reason, and the critic v24 A1 / A2 poison vectors (NaN AC1
               at a wet vertex of a nonstationary continuation, NaN / out-of-domain SWAN parameters, spectral grid and
               physical scalars, missing YOFFS / CDCAP) on every real in-scope capsule refused (--release-poison-caps).
  sanitizers   [val] compute-sanitizer memcheck (+leak) / racecheck / synccheck on test_unstruct_exec --cuda of the full-physics
               capsule m4_unstruct_fullphys: exactly one zero summary each, no individual report, inner parity pass.
  timing       [val] f32harin on the locked GPU: 3 trials of the pinned serial oracle (one core) vs the hosted CUDA
               val/host/swangpu wall and the CUDA solve wall of test_unstruct_exec (pure solve), with active vertices, DAG
               levels, mean / max level width.
  release      release host/swangpu of both builds (SWG_ADMIT=implemented must be ignored): see Modes.
  negatives    C++ release-scope matrix (test_unstruct_session + _release, CPU + CUDA builds: >= 126 negatives, >= 20
               positives, 6 repeated-create refusals, V24d create consistent with the mode); hosted out-of-scope decks
               through the release binaries (-4, no outputs, pre-registered reason; Fortran fallback byte-identical on a
               subset); prod: val_prod/host/swangpu of both builds refuses an in-scope deck without SWG_ADMIT (-4).
  ctest        [val] ctest -R "unstruct|m0" of the CPU and the CUDA build (unstruct_session + _release passed).
"""
import argparse
import os
import re
import shutil
import statistics
import subprocess
import sys
import time

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from tests.lib.swg_evidence import (  # noqa: E402
    atomic_dump_json,
    is_exact_int,
    load_strict,
    loads_jsonl_strict,
    parse_ctest_summary,
    sha256_file,
    unlink_stale,
)

PINNED_ORACLE_SHA256 = "bbd80445984023a905c26d6f2c684ad087bd3afe2ff33cab4f0aeef397c7302f"
LANE = "v24-unstruct-promo"
DECKS_DIR = os.path.join(REPO_ROOT, "tests", "unstruct", "decks")
MANIFEST = os.path.join(DECKS_DIR, "v24_manifest.json")
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
VOLATILE = {"PRINT", "swaninit", "norm_end", "Errfile", "INPUT", "run.jsonl", "stdout.log", "stderr.log"}
PERMS = 3
MIN_CPP_NEGATIVES = 126
MIN_CPP_POSITIVES = 20
CPP_WARM_REFUSALS = 6
# critic v24 Pass-1 A1 / A2 vectors replayed on every real in-scope capsule (test_unstruct_session --release-poison-caps):
# tag -> pre-registered refusal substring. ac1_* needs a nonstationary continuation capsule (NSTATC = 1, ITERMX > 1),
# pquad1_half a DIA capsule; every other probe applies to every capsule.
POISON_PROBES = {"ac1_nan_wet_vertex": "non-finite AC1", "pwind31_nan": "PWIND(31)", "pnums20_nan": "PNUMS(20)",
                 "pnums21_nan": "PNUMS(21)", "pbot3_nan": "PBOT(3)", "psurf1_nan": "PSURF(1)",
                 "pwcap1_nan": "PWCAP(1)", "ptriad10_nan": "PTRIAD(10)", "pquad1_nan": "PQUAD(1)",
                 "pquad1_half": "PQUAD(1)", "spcsig1_nan": "SPCSIG", "depmin_negative": "DEPMIN", "grav_zero": "GRAV",
                 "ddir_zero": "DDIR", "yoffs_missing": "YOFFS", "cdcap_missing": "CDCAP"}
POISON_CONDITIONAL = {"ac1_nan_wet_vertex", "pquad1_half"}
GATE_REFUSAL = "reachable feature rows are not gpu-validated"
F32 = "external/testcases/f32harin/f32harin"


class GateError(RuntimeError):
    pass


def need(cond, msg):
    if not cond:
        raise GateError(msg)


# ====================================================================================================== strict scorers
# compute-sanitizer logs (critic v23 Pass-1 A4): exactly one summary of the tool's own kind, all zero; every other summary
# zero as well; no individual error / hazard / warning / leak report anywhere in the log.
SAN_BANNER = "COMPUTE-SANITIZER"
SAN_ERROR_RE = re.compile(r"ERROR SUMMARY:\s+(\d+)\s+errors?")
SAN_RACE_RE = re.compile(r"RACECHECK SUMMARY:\s+(\d+)\s+hazards?\s+displayed\s+\((\d+)\s+errors?,\s+(\d+)\s+warnings?\)")
SAN_LEAK_RE = re.compile(r"LEAK SUMMARY:\s+(\d+)\s+bytes leaked in\s+(\d+)\s+allocations?")
SAN_REPORT_RE = re.compile(r"^=+\s+(Error|Warning|Invalid|Program hit|Race reported|Barrier error|Uninitialized|Leaked|"
                           r"Malloc|Free|Address|Misaligned|Out-of-range|Hazard)\b", re.M)


def score_sanitizer_log(tool, txt):
    need(type(txt) is str and SAN_BANNER in txt, f"compute-sanitizer {tool}: banner missing (log not written?)")
    summaries = [ln for ln in txt.splitlines() if "SUMMARY" in ln]
    errs = SAN_ERROR_RE.findall(txt)
    races = SAN_RACE_RE.findall(txt)
    leaks = SAN_LEAK_RE.findall(txt)
    need(len(summaries) == len(errs) + len(races) + len(leaks),
         f"compute-sanitizer {tool}: unparsed summary line {summaries}")
    if tool == "racecheck":
        need(len(races) == 1 and len(errs) <= 1, f"racecheck: {len(races)} RACECHECK / {len(errs)} ERROR summaries")
        need(races[0] == ("0", "0", "0"), f"racecheck hazards {races[0]}")
        primary = "RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)"
    else:
        need(len(errs) == 1 and not races, f"{tool}: {len(errs)} ERROR / {len(races)} RACECHECK summaries")
        primary = "ERROR SUMMARY: 0 errors"
    need(all(e == "0" for e in errs), f"{tool}: non-zero ERROR SUMMARY {errs}")
    need(len(leaks) <= 1 and all(lk == ("0", "0") for lk in leaks), f"{tool}: LEAK SUMMARY {leaks}")
    rep = SAN_REPORT_RE.findall(txt)
    need(not rep, f"{tool}: {len(rep)} individual sanitizer reports ({sorted(set(rep))})")
    return primary


def score_list_ptx(tag, dso, rc, so, se):
    """cuobjdump --list-ptx must run (rc 0) on an existing DSO and list no PTX entry (no run-time JIT)."""
    need(os.path.isfile(dso), f"{tag}: DSO missing {dso}")
    need(rc == 0, f"{tag}: cuobjdump --list-ptx rc={rc} {se[-200:]}")
    n_ptx = len([ln for ln in (so + se).splitlines() if ".ptx" in ln.lower()])
    need(n_ptx == 0, f"{tag}: {n_ptx} PTX entries embedded (run-time JIT possible)")
    return 0


PTXAS_STACK_RE = re.compile(r"(\d+)\s+bytes\s+stack\s+frame,\s+(\d+)\s+bytes\s+spill\s+stores,\s+(\d+)\s+bytes\s+spill\s+loads")
PTXAS_REG_RE = re.compile(r"Used\s+(\d+)\s+registers")
PTXAS_LMEM_RE = re.compile(r"(\d+)\s+bytes\s+lmem")
PTXAS_ENTRY_RE = re.compile(r"Compiling entry function '([^']+)' for '(sm_\d+)'")


def score_ptxas(arch, rc, text, min_kernels):
    """Offline cubin compile: rc 0, no warning, every kernel 0 stack / 0 spill / 0 lmem, at least min_kernels stats."""
    need(rc == 0, f"nvcc {arch} rc={rc}: {text[-800:]}")
    warns = [ln.strip() for ln in text.splitlines() if "warning" in ln.lower() and not ln.strip().startswith("ptxas info")]
    need(not warns, f"nvcc {arch}: {len(warns)} warning(s): {warns[:5]}")
    entries = PTXAS_ENTRY_RE.findall(text)
    stacks = PTXAS_STACK_RE.findall(text)
    regs = [int(x) for x in PTXAS_REG_RE.findall(text)]
    need(len(entries) >= min_kernels and all(a == arch for _, a in entries),
         f"ptxas {arch}: {len(entries)} entry functions for {sorted(set(a for _, a in entries))} (want >= {min_kernels})")
    need(len(regs) == len(entries) and len(stacks) >= len(entries),
         f"ptxas {arch}: {len(entries)} entries / {len(regs)} register lines / {len(stacks)} stack lines")
    need(all(s == ("0", "0", "0") for s in stacks), f"ptxas {arch}: stack/spill bytes {sorted(set(stacks))[-3:]}")
    lmem = [int(x) for x in PTXAS_LMEM_RE.findall(text)]
    need(all(x == 0 for x in lmem), f"ptxas {arch}: lmem bytes {sorted(set(lmem))}")
    return {"arch": arch, "kernels": len(entries), "functions_with_stack_line": len(stacks), "max_regs": max(regs), "spill_bytes": 0, "stack_bytes": 0,
            "lmem_bytes": 0}


def score_mutant(m, rc, mutant, cpu_affected):
    """A live mutant is killed only by a COMPLETED comparison (rc 1, JSON written, both solves ran) with a real mismatch of
    the mutated side against the oracle hotfile; rc 2 / timeout / signal / missing JSON never count (FINDINGS E23c)."""
    need(rc == 1, f"mutant {mutant}: rc={rc} (want 1 = completed comparator mismatch)")
    need(type(m) is dict and m.get("pass") is False and m.get("mutant") == mutant, f"mutant {mutant}: json {m}")
    need(m.get("cpu_ran_ok") is True and m.get("cuda_ran_ok") is True and m.get("cuda_tested") is True,
         f"mutant {mutant}: a solve did not complete {m}")
    need(is_exact_int(m.get("cuda_ac2_vs_hot_bit_diffs")) and m["cuda_ac2_vs_hot_bit_diffs"] > 0,
         f"mutant {mutant}: CUDA side not killed {m.get('cuda_ac2_vs_hot_bit_diffs')!r}")
    if cpu_affected:
        need(is_exact_int(m.get("cpu_ac2_bit_diffs")) and m["cpu_ac2_bit_diffs"] > 0,
             f"mutant {mutant}: CPU side not killed {m.get('cpu_ac2_bit_diffs')!r}")
    return {"mutant": mutant, "rc": 1, "cpu_ac2_bit_diffs": m.get("cpu_ac2_bit_diffs"),
            "cuda_ac2_vs_hot_bit_diffs": m["cuda_ac2_vs_hot_bit_diffs"]}


def score_parity_json(j, label, perms, cuda):
    """test_unstruct_exec --capsule --hot [--cuda] --perm-seeds N: every comparison complete and bit-exact."""
    need(type(j) is dict and j.get("pass") is True and j.get("cpu_ran_ok") is True and j.get("mutant") == 0,
         f"{label}: parity json {j}")
    need(j.get("perm_seeds") == perms and j.get("swpmask_mismatches") == 0, f"{label}: perms/swpmask {j}")
    for k in ("cpu_ac2_bit_diffs", "perm_cpu_diffs", "perm_gpu_diffs"):
        need(is_exact_int(j.get(k)) and j[k] == 0, f"{label}: {k}={j.get(k)!r}")
    need(is_exact_int(j.get("cpu_iters")) and j["cpu_iters"] > 0, f"{label}: cpu_iters")
    if cuda:
        need(j.get("cuda_tested") is True and j.get("cuda_ran_ok") is True, f"{label}: CUDA did not run {j}")
        for k in ("cuda_ac2_vs_hot_bit_diffs", "cuda_ac2_vs_cpu_bit_diffs", "cuda_compda_vs_cpu_bit_diffs"):
            need(is_exact_int(j.get(k)) and j[k] == 0, f"{label}: {k}={j.get(k)!r}")
        need(j.get("cuda_iters") == j["cpu_iters"], f"{label}: CUDA iterations {j.get('cuda_iters')} != CPU {j['cpu_iters']}")
    return True


def score_poison_recs(recs, caps, so, label):
    """--release-poison-caps: every real in-scope capsule probed, every applicable A1 / A2 poison refused by the release
    scope AND the release session with its pre-registered reason, the AC1 vector exercised at least once (non-vacuous)."""
    need(type(recs) is list and len(caps) > 0, f"{label}: no capsules")
    m = re.findall(r"^v24_release_poison_caps: caps=(\d+) probes=(\d+) ac1_probes=(\d+) bad=(\d+)$", so, re.M)
    need(len(m) == 1, f"{label}: summary line {m}")
    ncap, nprobe, nac1, nbad = (int(x) for x in m[0])
    need(ncap == len(caps) and nprobe == len(recs) and nbad == 0 and nac1 >= 1,
         f"{label}: summary caps={ncap}/{len(caps)} probes={nprobe}/{len(recs)} ac1={nac1} bad={nbad}")
    seen = {}
    for r in recs:
        need(type(r) is dict and r.get("poison_cap") in caps, f"{label}: record of an unknown capsule {r}")
        tag = r.get("probe")
        need(tag in POISON_PROBES, f"{label}: unknown or clean-capsule probe {r}")
        need(r.get("release_admissible") is False and r.get("admitted") is False and r.get("why_ok") is True,
             f"{label}: poison not refused {r}")
        for k in ("scope_why", "session_why"):
            need(type(r.get(k)) is str and POISON_PROBES[tag] in r[k],
                 f"{label}: {k} lacks {POISON_PROBES[tag]!r}: {r}")
        need(tag not in seen.setdefault(r["poison_cap"], set()), f"{label}: duplicate probe {r}")
        seen[r["poison_cap"]].add(tag)
    base = set(POISON_PROBES) - POISON_CONDITIONAL
    for cp in caps:
        need(base <= seen.get(cp, set()), f"{label}: {os.path.basename(cp)} misses {sorted(base - seen.get(cp, set()))}")
    every = set().union(*seen.values()) if seen else set()
    need(every == set(POISON_PROBES), f"{label}: probes never exercised {sorted(set(POISON_PROBES) - every)}")
    return {"capsules": len(caps), "probes": len(recs), "ac1_probes": nac1}


def require_release_row(status, pre_flip):
    """--mode release never derives its expectation passively from features.yaml (Critique #12 #3): --pre-flip asserts
    the row is still gpu-implemented, plain release asserts it is gpu-validated."""
    if pre_flip:
        need(status == "gpu-implemented", f"--mode release --pre-flip requires grid.type=unstructured gpu-implemented "
                                          f"(got {status!r}): the flip happened, run plain --mode release")
    else:
        need(status == "gpu-validated", f"--mode release requires grid.type=unstructured gpu-validated (got {status!r}): "
                                        f"refusing a vacuous release gate (use --pre-flip before the Wave-2 flip)")


def require_nonvacuous_release_summary(rows, decks, komen_ok):
    """Post-flip release: every in-scope deck admitted by the unstruct slice on both binaries (KOMEN decks only when the
    KOMEN rows are gpu-validated too), covering Cartesian WESTH (f32harin), spherical, nonstationary and no-wind decks."""
    by = {d["name"]: d for d in decks}
    want = {d["name"] for d in decks if komen_ok or not d["komen"]}
    need(len(want) >= 6, f"release: only {len(want)} decks expected admitted")
    got = {}
    for r in rows:
        if r.get("admitted") is True and r.get("slice") == "unstruct":
            got.setdefault(r["deck"], set()).add(r["binary"])
    missing = sorted(n for n in want if got.get(n) != {"cpu_release", "cuda_release"})
    need(not missing, f"release: in-scope decks not admitted on both release binaries: {missing}")
    classes = {"f32harin": "f32harin" in got,
               "spherical": any(by[n]["options"]["KSPHER"] == 1 for n in got),
               "nonstationary": any(by[n]["options"]["NSTATC"] == 1 for n in got),
               "no_wind": any(by[n]["options"]["IWIND"] == 0 for n in got)}
    need(all(classes.values()), f"release: missing deck classes {classes}")
    return {"admitted_decks": sorted(got), "classes": classes, "komen_rows_validated": komen_ok}


def check_scope_refusal(reason, why, layer, label):
    """A refusal with its pre-registered reason: 'gate' = feature-gate refusal (a reachable row is gpu-implemented),
    'scope' / 'loader' / 'session' = the unstruct slice refused with `why` (and never silently by the gate)."""
    need(type(reason) is str and reason, f"{label}: empty refusal reason")
    if layer == "gate":
        need(GATE_REFUSAL in reason, f"{label}: expected a feature-gate refusal, got {reason!r}")
    else:
        need(why in reason, f"{label}: reason lacks the pre-registered {why!r}: {reason!r}")
        if layer == "scope":
            need("unstruct release scope" in reason and "gpu-implemented" in reason,
                 f"{label}: not a release-scope refusal: {reason!r}")
    return True


def scorer_selftest():
    """Negative probes of the strict scorers: every bad probe rejected, every clean probe kept."""
    def rejects(fn, *a):
        try:
            fn(*a)
        except GateError:
            return True
        return False
    hdr = "========= COMPUTE-SANITIZER\n"
    mem_ok = hdr + "========= LEAK SUMMARY: 0 bytes leaked in 0 allocations\n========= ERROR SUMMARY: 0 errors\n"
    mem_bad = hdr + "========= Invalid __global__ read of size 4 bytes\n========= ERROR SUMMARY: 2 errors\n"
    race_ok = hdr + "========= RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)\n"
    race_bad_quiet = hdr + "========= RACECHECK SUMMARY: 3 hazards displayed (3 errors, 0 warnings)\n"
    race_bad = hdr + ("========= Error: Race reported between Write access at 0x10 and Read access at 0x20\n"
                      "========= RACECHECK SUMMARY: 3 hazards displayed (3 errors, 0 warnings)\n")
    mem_bad_quiet = hdr + "========= ERROR SUMMARY: 2 errors\n"
    ptx_ok = "\n".join(f"ptxas info    : Compiling entry function 'k{i}' for 'sm_61'\nptxas info    : Function properties "
                       f"for k{i}\n    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads\nptxas info    : "
                       f"Used 40 registers, 380 bytes cmem[0]\nptxas info    : Function properties for d{i}\n    0 bytes "
                       f"stack frame, 0 bytes spill stores, 0 bytes spill loads" for i in range(30))
    mut_ok = {"pass": False, "mutant": 3, "cpu_ran_ok": True, "cuda_ran_ok": True, "cuda_tested": True,
              "cpu_ac2_bit_diffs": 12, "cuda_ac2_vs_hot_bit_diffs": 12}
    par_ok = {"pass": True, "cpu_ran_ok": True, "mutant": 0, "perm_seeds": 3, "swpmask_mismatches": 0,
              "cpu_ac2_bit_diffs": 0, "perm_cpu_diffs": 0, "perm_gpu_diffs": 0, "cpu_iters": 6, "cuda_tested": True,
              "cuda_ran_ok": True, "cuda_ac2_vs_hot_bit_diffs": 0, "cuda_ac2_vs_cpu_bit_diffs": 0,
              "cuda_compda_vs_cpu_bit_diffs": 0, "cuda_iters": 6}
    decks = [dict(d) for d in deck_table()]
    good_rows = [{"deck": d["name"], "binary": b, "admitted": True, "slice": "unstruct"}
                 for d in decks for b in ("cpu_release", "cuda_release")]
    vacuous_rows = [{"deck": d["name"], "binary": b, "admitted": False, "advance_status": -4}
                    for d in decks for b in ("cpu_release", "cuda_release")]
    half_rows = [r for r in good_rows if r["binary"] == "cpu_release"]
    scope_reason = ("unstruct release scope (outside the promoted OPTG=5 scope, gpu-implemented): ISURF = 0 with the "
                    "action limiter on (PNUMS(20) < 100): PHILIM reads the undefined QB (oracle quirk Q1)")
    pcaps = ["/w/a.swgc", "/w/b.swgc"]

    def prec(cp, tag, **kw):
        r = {"poison_cap": cp, "probe": tag, "release_admissible": False, "admitted": False,
             "scope_why": "unstruct: x " + POISON_PROBES.get(tag, "?"), "session_why": "y " + POISON_PROBES.get(tag, "?"),
             "why_ok": True}
        r.update(kw)
        return r
    precs = [prec(cp, t) for cp in pcaps for t in POISON_PROBES if cp == pcaps[0] or t not in POISON_CONDITIONAL]

    def psum(recs, ac1=1, bad=0, ncap=2):
        return f"x\nv24_release_poison_caps: caps={ncap} probes={len(recs)} ac1_probes={ac1} bad={bad}\n"
    probes = {
        "poison_clean_kept": not rejects(score_poison_recs, precs, pcaps, psum(precs), "p"),
        "poison_admitted": rejects(score_poison_recs, precs[:-1] + [dict(precs[-1], admitted=True)], pcaps,
                                   psum(precs), "p"),
        "poison_scope_admits": rejects(score_poison_recs, [dict(precs[0], release_admissible=True)] + precs[1:], pcaps,
                                       psum(precs), "p"),
        "poison_wrong_why": rejects(score_poison_recs, [dict(precs[1], session_why="other")] + precs[:1] + precs[2:],
                                    pcaps, psum(precs), "p"),
        "poison_no_ac1": rejects(score_poison_recs, [r for r in precs if r["probe"] != "ac1_nan_wet_vertex"], pcaps,
                                 psum([r for r in precs if r["probe"] != "ac1_nan_wet_vertex"], ac1=0), "p"),
        "poison_cap_uncovered": rejects(score_poison_recs, [r for r in precs if r["poison_cap"] == pcaps[0]], pcaps,
                                        psum([r for r in precs if r["poison_cap"] == pcaps[0]]), "p"),
        "poison_bad_summary": rejects(score_poison_recs, precs, pcaps, psum(precs, bad=1), "p"),
        "poison_no_summary": rejects(score_poison_recs, precs, pcaps, "", "p"),
        "poison_clean_record": rejects(score_poison_recs, precs + [prec(pcaps[0], "clean")], pcaps,
                                       psum(precs + [prec(pcaps[0], "clean")]), "p"),
        "poison_duplicate": rejects(score_poison_recs, precs + precs[:1], pcaps, psum(precs + precs[:1]), "p"),
        "memcheck_clean_kept": not rejects(score_sanitizer_log, "memcheck", mem_ok),
        "synccheck_clean_kept": not rejects(score_sanitizer_log, "synccheck", mem_ok),
        "racecheck_clean_kept": not rejects(score_sanitizer_log, "racecheck", race_ok),
        "memcheck_fail_then_clean": rejects(score_sanitizer_log, "memcheck", mem_bad_quiet + mem_ok),
        "memcheck_clean_then_fail": rejects(score_sanitizer_log, "memcheck", mem_ok + mem_bad_quiet),
        "memcheck_report_line": rejects(score_sanitizer_log, "memcheck", mem_bad + mem_ok),
        "memcheck_duplicate_clean": rejects(score_sanitizer_log, "memcheck", mem_ok + mem_ok),
        "memcheck_leak": rejects(score_sanitizer_log, "memcheck", hdr + "========= LEAK SUMMARY: 26504 bytes leaked in "
                                 "1 allocations\n========= ERROR SUMMARY: 0 errors\n"),
        "racecheck_fail_then_clean": rejects(score_sanitizer_log, "racecheck", race_bad_quiet + race_ok),
        "racecheck_clean_then_fail": rejects(score_sanitizer_log, "racecheck", race_ok + race_bad_quiet),
        "racecheck_report_line": rejects(score_sanitizer_log, "racecheck", race_bad + race_ok),
        "racecheck_duplicate_clean": rejects(score_sanitizer_log, "racecheck", race_ok + race_ok),
        "sanitizer_no_banner": rejects(score_sanitizer_log, "memcheck", "========= ERROR SUMMARY: 0 errors\n"),
        "sanitizer_empty_log": rejects(score_sanitizer_log, "synccheck", ""),
        "list_ptx_clean_kept": not rejects(score_list_ptx, "probe", sys.executable, 0, "", ""),
        "list_ptx_rc_nonzero": rejects(score_list_ptx, "probe", sys.executable, 1, "", "cuobjdump fatal"),
        "list_ptx_missing_dso": rejects(score_list_ptx, "probe", os.path.join(REPO_ROOT, "no_such.so"), 0, "", ""),
        "list_ptx_entry": rejects(score_list_ptx, "probe", sys.executable, 0, "PTX file 1: x.sm_61.ptx\n", ""),
        "ptxas_clean_kept": not rejects(score_ptxas, "sm_61", 0, ptx_ok, 30),
        "ptxas_spill": rejects(score_ptxas, "sm_61", 0, ptx_ok.replace("0 bytes spill stores", "8 bytes spill stores", 1), 30),
        "ptxas_stack": rejects(score_ptxas, "sm_61", 0, ptx_ok.replace("0 bytes stack frame", "16 bytes stack frame", 1), 30),
        "ptxas_lmem": rejects(score_ptxas, "sm_61", 0, ptx_ok + "\nptxas info    : 8 bytes lmem", 30),
        "ptxas_warning": rejects(score_ptxas, "sm_61", 0, ptx_ok + "\nptxas warning : Registers are spilled", 30),
        "ptxas_rc": rejects(score_ptxas, "sm_61", 2, ptx_ok, 30),
        "ptxas_too_few_kernels": rejects(score_ptxas, "sm_61", 0, ptx_ok, 31),
        "ptxas_wrong_arch": rejects(score_ptxas, "sm_120", 0, ptx_ok, 30),
        "ptxas_device_fn_spill": rejects(score_ptxas, "sm_61", 0, ptx_ok.replace(
            "d3\n    0 bytes stack frame, 0 bytes spill stores", "d3\n    0 bytes stack frame, 4 bytes spill stores"), 30),
        "mutant_kill_kept": not rejects(score_mutant, mut_ok, 1, 3, True),
        "mutant_rc2_crash": rejects(score_mutant, mut_ok, 2, 3, True),
        "mutant_rc0_survived": rejects(score_mutant, dict(mut_ok, **{"pass": True}), 0, 3, True),
        "mutant_rc124_timeout": rejects(score_mutant, mut_ok, 124, 3, True),
        "mutant_cuda_zero": rejects(score_mutant, dict(mut_ok, cuda_ac2_vs_hot_bit_diffs=0), 1, 3, True),
        "mutant_cpu_zero": rejects(score_mutant, dict(mut_ok, cpu_ac2_bit_diffs=0), 1, 3, True),
        "mutant_cpu_bool": rejects(score_mutant, dict(mut_ok, cpu_ac2_bit_diffs=True), 1, 3, True),
        "mutant_cuda_not_run": rejects(score_mutant, dict(mut_ok, cuda_ran_ok=False), 1, 3, True),
        "mutant_wrong_id": rejects(score_mutant, mut_ok, 1, 4, True),
        "parity_clean_kept": not rejects(score_parity_json, par_ok, "probe", 3, True),
        "parity_cuda_diff": rejects(score_parity_json, dict(par_ok, cuda_ac2_vs_hot_bit_diffs=1), "probe", 3, True),
        "parity_perm_diff": rejects(score_parity_json, dict(par_ok, perm_gpu_diffs=2), "probe", 3, True),
        "parity_perm_seeds": rejects(score_parity_json, dict(par_ok, perm_seeds=0), "probe", 3, True),
        "parity_cuda_skipped": rejects(score_parity_json, dict(par_ok, cuda_tested=False), "probe", 3, True),
        "parity_compda_diff": rejects(score_parity_json, dict(par_ok, cuda_compda_vs_cpu_bit_diffs=5), "probe", 3, True),
        "parity_iters_mismatch": rejects(score_parity_json, dict(par_ok, cuda_iters=5), "probe", 3, True),
        "rel_row_validated_kept": not rejects(require_release_row, "gpu-validated", False),
        "rel_row_vacuous": rejects(require_release_row, "gpu-implemented", False),
        "rel_row_preflip_kept": not rejects(require_release_row, "gpu-implemented", True),
        "rel_row_preflip_after_flip": rejects(require_release_row, "gpu-validated", True),
        "rel_summary_ok": not rejects(require_nonvacuous_release_summary, good_rows, decks, True),
        "rel_summary_vacuous": rejects(require_nonvacuous_release_summary, vacuous_rows, decks, True),
        "rel_summary_cpu_only": rejects(require_nonvacuous_release_summary, half_rows, decks, True),
        "scope_reason_kept": not rejects(check_scope_refusal, scope_reason, "oracle quirk Q1", "scope", "probe"),
        "scope_reason_wrong_why": rejects(check_scope_refusal, scope_reason, "IBIPH not in {0, 1}", "scope", "probe"),
        "scope_reason_gate_instead": rejects(check_scope_refusal, "1 of 20 reachable feature rows are not gpu-validated "
                                             "(first: grid.type=unstructured is gpu-implemented)",
                                             "oracle quirk Q1", "scope", "probe"),
        "gate_reason_scope_instead": rejects(check_scope_refusal, scope_reason, "x", "gate", "probe"),
        "scope_reason_empty": rejects(check_scope_refusal, "", "oracle quirk Q1", "scope", "probe"),
    }
    saved = set(LIBSWG_SEEN)
    head = git("rev-parse", "HEAD").strip()

    def prov(commits):
        LIBSWG_SEEN.clear()
        LIBSWG_SEEN.update(commits)
        return check_build_provenance(head)
    try:
        probes["prov_head_kept"] = not rejects(prov, {head[:12]})
        probes["prov_dirty"] = rejects(prov, {head[:12] + "+dirty"})
        probes["prov_two_commits"] = rejects(prov, {head[:12], "b904e182f9c5"})
        probes["prov_src_differs"] = rejects(prov, {"b904e182f9c5"})
        probes["prov_not_ancestor"] = rejects(prov, {"0123456789ab"})
    finally:
        LIBSWG_SEEN.clear()
        LIBSWG_SEEN.update(saved)
    bad = sorted(k for k, v in probes.items() if v is not True)
    need(not bad, f"scorer self-test failed: {bad}")
    return {"probes": len(probes), "failed": 0}


def cmd_selftest(_args):
    r = scorer_selftest()
    print(f"[v24 selftest] {r['probes']} scorer probes, 0 failed", flush=True)
    return 0


# ====================================================================================================== decks
def case_inputs(case):
    cj = load_strict(os.path.join(REPO_ROOT, "tests", "cases", case, "case.json"))
    return [{"name": i["name"], "src": i["src"], "sha256": i["sha256"]} for i in cj["inputs"]]


def mesh_inputs(case):
    return [{"name": f"{case}.{ext}", "src": f"tests/cases/{case}/{case}.{ext}"} for ext in ("node", "ele", "bot")]


F32_INPUTS = [{"name": n, "src": f"{F32}/{n}"} for n in ("f31hari.bot", "f31hari.loc", "f31har01.bnd", "f32hari.node",
                                                         "f32hari.ele")]
HEAD = "PROJ '{proj}' 'V24'\n$ lane v24-unstruct-promo (SWAN_GPU v2.4.0 OPTG=5 release scope): {what}\n$\n"
BND = "BOUND SHAPESPEC JONSWAP 3.3 PEAK DSPR DEGREES\nBOUNDSPEC SIDE 2 CCW CONSTANT PAR 1.2 9.0 15. 25.\n"


def mesh_cart(case):
    return ("CGRID UNSTRUCTURED CIRCLE 36 0.05 1.0 31\n"
            f"READ UNSTRUCTURED TRIANGLE '{case}'\n"
            "INPGRID BOTTOM REGULAR -100. -100. 0. 32 22 100. 100. EXC -99.\n"
            f"READINP BOTTOM 1. '{case}.bot' 3 0 FREE\n")


MESH_SPH = ("COORDINATES SPHERICAL CCM\nSET MAXERR 3\n"
            "CGRID UNSTRUCTURED CIRCLE 36 0.05 1.0 31\n"
            "READ UNSTRUCTURED TRIANGLE 'm4_unstruct_coastal'\n"
            "INPGRID BOTTOM REGULAR -16.751020 27.999099 0. 32 22 0.00102033 0.00090090 EXC -99.\n"
            "READINP BOTTOM 1. 'm4_unstruct_coastal.bot' 3 0 FREE\n")
PTS_CART = "POINTS 'P' 500 1000 1200 1550 1700 1000 2300 600\n"
PTS_SPH = "POINTS 'P' -16.744898 28.009009 -16.737756 28.013964 -16.732654 28.009009 -16.726532 28.005405\n"


def out_stat(qb=True):
    return ("BLOCK 'COMPGRID' NOHEAD 'v24.mat' LAYOUT 3 XP YP DEP HS TM01 RTP DIR DSPR" + (" QB" if qb else "") + "\n"
            "TABLE 'P' HEAD 'v24.tab' XP YP DEP HS TM01 RTP DIR DSPR\n"
            "SPEC 'P' SPEC2D 'v24.spc'\n"
            "COMPUTE\nHOTFILE 'swg_final.hot' UNFORMATTED\nSTOP\n")


def new_deck_texts():
    """Deterministic INPUT text of the new in-scope decks (tests/unstruct/decks/<name>/INPUT.swn)."""
    with open(os.path.join(REPO_ROOT, "tests", "cases", "f32harin", "INPUT.swn"), encoding="latin-1") as f:
        f32 = f.read()
    need(f32.count("GEN3 DRAG WU\n") == 1 and f32.count("PROJ 'F32har01' 'F32'\n") == 1, "f32harin deck changed")
    komen = (f32.replace("PROJ 'F32har01' 'F32'\n", "PROJ 'v24_f32komen' 'V24'\n$ lane v24-unstruct-promo: official "
                         "TU Delft Haringvliet mesh f32harin switched to GEN3 KOMEN (IWIND=3, IWCAP=1, Wu drag)\n")
             .replace("GEN3 DRAG WU\n", "GEN3 KOMEN DRAG WU\n"))
    return {
        "v24_f32harin_komen": komen,
        "v24_uns_sph_westh": (HEAD.format(proj="v24_sph", what="spherical KSPHER=1 mesh, GEN3 WESTH wind, breaking, "
                                          "MADSEN friction, LTA triads, DIA") + MESH_SPH + "WIND 12. 30.\n" + BND +
                              "GEN3 WESTH\nBREAKING\nFRICTION MADSEN 0.05\nTRIAD LTA\n"
                              "NUM STOPC 0.005 0.01 0.005 99.5 STAT 15\n" + PTS_SPH + out_stat()),
        "v24_uns_nstat_fullphys": (HEAD.format(proj="v24_nstat", what="nonstationary 3 x 10 min, GEN3 WESTH wind, "
                                               "breaking, COLLINS friction, DCTA triads, DIA") +
                                   "MODE NONSTATIONARY TWODIMENSIONAL\n" + mesh_cart("m4_unstruct_fullphys") +
                                   "WIND 14. 20.\n" + BND +
                                   "GEN3 WESTH\nBREAKING\nFRICTION COLLINS 0.015\nTRIAD DCTA\n"
                                   "NUM STOPC 0.005 0.01 0.005 99.5 NONSTAT 4\n" + PTS_CART +
                                   "BLOCK 'COMPGRID' NOHEAD 'v24.mat' LAYOUT 3 XP YP DEP HS TM01 RTP DIR DSPR QB "
                                   "OUTPUT 20000101.001000 10 MIN\n"
                                   "TABLE 'P' HEAD 'v24.tab' TIME XP YP DEP HS TM01 RTP DIR DSPR "
                                   "OUTPUT 20000101.001000 10 MIN\n"
                                   "SPEC 'P' SPEC2D 'v24.spc' OUTPUT 20000101.001000 10 MIN\n"
                                   "COMPUTE NONSTAT 20000101.000000 10 MIN 20000101.003000\n"
                                   "HOTFILE 'swg_final.hot' UNFORMATTED\nSTOP\n"),
        "v24_uns_swell_westh": (HEAD.format(proj="v24_swell", what="swell without wind (IWIND=0, default GEN3 WESTH "
                                            "whitecapping IWCAP=7), breaking, JONSWAP friction, no quadruplets") +
                                mesh_cart("m4_unstruct_prop") +
                                "BOUND SHAPESPEC JONSWAP 3.3 PEAK DSPR DEGREES\n"
                                "BOUNDSPEC SIDE 2 CCW CONSTANT PAR 1.5 11.0 15. 20.\n"
                                "BREAKING\nOFF QUAD\nFRICTION JONSWAP CONSTANT 0.038\n"
                                "NUM STOPC 0.005 0.01 0.005 99.5 STAT 15\n" + PTS_CART + out_stat()),
    }


def deck_table():
    """Pre-registered in-scope decks: effective options of the first dispatch (run record), ICOND per dispatch, branch
    witnesses (unstruct counters > 0 summed over dispatches), and whether the KOMEN rows (wind.iwind=3,
    whitecapping.iwcap=1, owned by lane v24-m1pos-komen) are reachable."""
    def d(name, source, inputs, opts, icond, wit, komen=False, timed=False):
        return {"name": name, "source": source, "inputs": inputs, "options": dict(OPTG=5, **opts), "icond": icond,
                "witness": wit, "komen": komen, "timed": timed}
    base = dict(KSPHER=0, NSTATC=0, IGEN=3, IDRAG=1)
    return [
        d("f32harin", "case", case_inputs("f32harin"),
          dict(base, IWIND=5, IWCAP=7, ISURF=1, IBOT=1, IQUAD=2, ITRIAD=5, IBIPH=1), [0],
          ["triad_active", "snl2_active", "qb_partial", "windp3_clamp", "philim_up"], timed=True),
        d("m4_unstruct_prop", "case", case_inputs("m4_unstruct_prop"),
          dict(base, IWIND=0, IWCAP=0, ISURF=0, IBOT=0, IQUAD=0, ITRIAD=0, IBIPH=0), [0], ["cells_cycled"]),
        d("m4_unstruct_coastal", "case", case_inputs("m4_unstruct_coastal"),
          dict(base, KSPHER=1, IWIND=0, IWCAP=0, ISURF=1, IBOT=1, IQUAD=2, ITRIAD=0, IBIPH=0), [0],
          ["snl2_active", "qb_partial", "philim_up"]),
        d("m4_unstruct_fullphys", "case", case_inputs("m4_unstruct_fullphys"),
          dict(base, IWIND=3, IWCAP=1, ISURF=1, IBOT=1, IQUAD=2, ITRIAD=5, IBIPH=1), [0],
          ["triad_active", "windp3_clamp", "snl2_active", "qb_partial"], komen=True),
        d("v24_f32harin_komen", "new", F32_INPUTS,
          dict(base, IWIND=3, IWCAP=1, ISURF=1, IBOT=1, IQUAD=2, ITRIAD=5, IBIPH=1), [0],
          ["triad_active", "windp3_clamp", "snl2_active", "qb_partial"], komen=True),
        d("v24_uns_sph_westh", "new", mesh_inputs("m4_unstruct_coastal"),
          dict(base, KSPHER=1, IWIND=5, IWCAP=7, ISURF=1, IBOT=3, IQUAD=2, ITRIAD=1, IBIPH=1), [0],
          ["triad_active", "windp3_clamp", "qb_partial", "snl2_active"]),
        d("v24_uns_nstat_fullphys", "new", mesh_inputs("m4_unstruct_fullphys"),
          dict(base, NSTATC=1, IWIND=5, IWCAP=7, ISURF=1, IBOT=2, IQUAD=2, ITRIAD=5, IBIPH=1), [0, 4, 4],
          ["triad_active", "qb_partial", "snl2_active"]),
        d("v24_uns_swell_westh", "new", mesh_inputs("m4_unstruct_prop"),
          dict(base, IWIND=0, IWCAP=7, ISURF=1, IBOT=1, IQUAD=0, ITRIAD=0, IBIPH=0), [0], ["qb_partial"]),
    ]


# Mutants of src/unstruct/unstruct_model.h (UnstructMutant) and the deck that exercises each branch. Mutant 1 merges DAG
# levels: the serial CPU walk keeps its order (CPU unaffected), only the parallel CUDA level schedule races.
MUTANTS = [(1, "f32harin", True), (2, "v24_uns_sph_westh", True), (3, "m4_unstruct_fullphys", True),
           (4, "m4_unstruct_fullphys", True), (5, "m4_unstruct_fullphys", True), (6, "m4_unstruct_fullphys", True),
           (7, "v24_uns_sph_westh", True), (8, "m4_unstruct_fullphys", True)]
SAN_DECK = "m4_unstruct_fullphys"


def scope_negative_specs():
    """Real hosted decks OUTSIDE the release scope (pre-registered; no oracle pin needed). layer = what refuses them
    AFTER the Wave-2 flip of grid.type=unstructured: 'scope' (unstruct_release_scope), 'loader' (load_unstruct_case
    fail-closed option), 'session' (UnstructSession host checks) or 'gate' (another reachable row is gpu-implemented).
    Before the flip every one is refused at the gate by grid.type=unstructured. fallback = Fortran fallback parity is
    checked (SWG_FALLBACK=cpu output == oracle)."""
    fp = mesh_cart("m4_unstruct_fullphys")
    pr = mesh_cart("m4_unstruct_prop")
    num = "NUM STOPC 0.005 0.01 0.005 99.5 STAT 6\n"
    wind = "WIND 10. 20.\n"

    def out(extra=""):
        return ("BLOCK 'COMPGRID' NOHEAD 'v24n.mat' LAYOUT 3 XP YP DEP HS TM01 DIR" + extra + "\n"
                "COMPUTE\nHOTFILE 'swg_final.hot' UNFORMATTED\nSTOP\n")
    inp_fp = mesh_inputs("m4_unstruct_fullphys")
    inp_pr = mesh_inputs("m4_unstruct_prop")
    const_grid = "".join(" ".join("0.30" for _ in range(33)) + "\n" for _ in range(23))
    uv_grid = "".join(" ".join("6.0" for _ in range(33)) + "\n" for _ in range(23)) * 2
    specs = []

    def add(name, what, body, why, layer, inputs=inp_fp, extra=None, fallback=False):
        specs.append({"name": name, "input": f"PROJ '{name[:16]}' 'V24N'\n$ lane v24-unstruct-promo scope negative: "
                      f"{what}\n$\n" + body, "why": why, "layer": layer, "inputs": inputs,
                      "extra_files": extra or {}, "fallback": fallback})
    full = wind + BND + "GEN3 WESTH\nBREAKING\nFRICTION\n"
    add("v24n_q1_limiter", "GEN3 WESTH + DIA + OFF BREA (limiter on, oracle quirk Q1)",
        fp + wind + BND + "GEN3 WESTH\nOFF BREA\nFRICTION\n" + num + out(), "oracle quirk Q1", "scope")
    add("v24n_q1_qbout", "pure propagation with a QB output request (ISURF = 0, oracle quirk Q1)",
        pr + BND + "OFF QUAD\nOFF WCAP\nOFF BREA\n" + num + out(" QB"), "oracle quirk Q1", "scope", inputs=inp_pr)
    add("v24n_gen1", "GEN1 wind input (IGEN = 1)", fp + wind + BND + "GEN1\nBREAKING\n" + num + out(), "IGEN != 3", "gate")
    add("v24n_gen2", "GEN2 wind input (IGEN = 2)", fp + wind + BND + "GEN2\nBREAKING\n" + num + out(), "IGEN != 3", "gate")
    add("v24n_janssen", "GEN3 JANSSEN (IWIND = 4, IWCAP = 2)", fp + wind + BND + "GEN3 JANSSEN\nBREAKING\n" + num + out(),
        "IWIND", "gate")
    add("v24n_drag_fit", "GEN3 WESTH DRAG FIT (IDRAG = 2)", fp + wind + BND + "GEN3 WESTH DRAG FIT\nBREAKING\n" + num +
        out(), "IDRAG", "gate")
    add("v24n_wcap_janssen", "GEN3 KOMEN + WCAP JANSSEN (IWIND = 3, IWCAP = 2)",
        fp + wind + BND + "GEN3 KOMEN\nWCAP JANSSEN\nBREAKING\n" + num + out(), "IWCAP", "gate")
    add("v24n_agrow", "GEN3 WESTH AGROW (SWIND0 linear growth)", fp + wind + BND + "GEN3 WESTH AGROW\nBREAKING\n" + num +
        out(), "PWIND(31)", "scope", fallback=True)
    add("v24n_gse", "anti-GSE PROP GSE 3600 SEC (WAVAGE > 0)", fp + full + "PROP GSE 3600 SEC\n" + num + out(),
        "WAVAGE", "session")
    add("v24n_current", "ambient current field (ICUR = 1)",
        fp + full + "INPGRID CURRENT REGULAR -100. -100. 0. 32 22 100. 100.\nREADINP CURRENT 1. 'v24n_uv.dat' 3 0 FREE\n"
        + num + out(), "ICUR", "gate", extra={"v24n_uv.dat": uv_grid})
    add("v24n_obstacle", "OBSTACLE on the unstructured mesh (NUMOBS > 0)",
        fp + full + "OBSTACLE TRANS 0.5 LINE 1000. 300. 1000. 1500.\n" + num + out(), "NUMOBS", "loader")
    add("v24n_diffr", "DIFFRACTION on the unstructured mesh (IDIFFR = 1)", fp + full + "DIFFRACTION\n" + num + out(),
        "IDIFFR", "loader")
    add("v24n_ladds", "DISSURF output (LADDS = 1)", fp + full + num + out(" DISSURF"), "LADDS", "loader")
    add("v24n_all_dry", "water level -100 m: every vertex dry", "SET LEVEL -100.\n" + fp + full + num + out(),
        "no wet vertex", "scope")
    add("v24n_accur", "NUM ACCUR (PNUMS(21) = 0, SwanConvAccur)", fp + full + "NUM ACCUR 0.02 0.02 0.02 98. STAT 6\n" +
        out(), "PNUMS(21)", "scope", fallback=True)
    add("v24n_initzero", "stationary INIT ZERO (ICOND = 3)", fp + full + "INIT ZERO\n" + num + out(), "ICOND", "scope")
    add("v24n_varfr", "variable friction field (VARFR = 1)",
        fp + full.replace("FRICTION\n", "FRICTION MADSEN\n") +
        "INPGRID FRIC REGULAR -100. -100. 0. 32 22 100. 100.\nREADINP FRIC 1. 'v24n_fric.dat' 3 0 FREE\n" + num + out(),
        "VARFR", "scope", extra={"v24n_fric.dat": const_grid.replace("0.30", "0.05")})
    add("v24n_varwind", "variable wind field (VARWI = 1)",
        fp + BND + "INPGRID WIND REGULAR -100. -100. 0. 32 22 100. 100.\nREADINP WIND 1. 'v24n_uv.dat' 3 0 FREE\n"
        "GEN3 WESTH\nBREAKING\nFRICTION\n" + num + out(), "VARWI", "scope", extra={"v24n_uv.dat": uv_grid})
    add("v24n_varwlv", "variable water level field (VARWLV = 1)",
        fp + full + "INPGRID WLEV REGULAR -100. -100. 0. 32 22 100. 100.\nREADINP WLEV 1. 'v24n_wlv.dat' 3 0 FREE\n" +
        num + out(), "VARWLV", "scope", extra={"v24n_wlv.dat": const_grid})
    add("v24n_sector", "directional sector grid (FULCIR = 0)",
        fp.replace("CIRCLE 36 0.05 1.0 31", "SECTOR 135. 225. 18 0.05 1.0 31") + full + num + out(), "FULCIR", "scope")
    add("v24n_spb", "TRIAD SPB (ITRIAD = 2)", fp + full + "TRIAD SPB\n" + num + out(), "ITRIAD", "gate")
    add("v24n_nonc", "TRIAD DCTA NONC (TCOLL = F)", fp + full + "TRIAD DCTA NONC\n" + num + out(), "TCOLL", "loader")
    add("v24n_itest2", "TEST 2,0 (ITEST = 2 prints extra PRINT lines)", fp + full + "TEST 2,0\n" + num + out(), "ITEST",
        "session")
    return specs


# ====================================================================================================== helpers
def run_cmd(cmd, cwd=None, env=None, timeout_s=600):
    t0 = time.monotonic()
    p = subprocess.run(cmd, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                       errors="replace", timeout=timeout_s, check=False)
    return p.returncode, p.stdout, p.stderr, time.monotonic() - t0


def outputs_of(d, inputs):
    skip = VOLATILE | set(inputs)
    return sorted(f for f in os.listdir(d) if os.path.isfile(os.path.join(d, f)) and f not in skip
                  and not f.endswith(".swgc") and not f.endswith(".json") and not f.endswith(".log"))


def safe_rmtree(path, root):
    real, rroot = os.path.realpath(path), os.path.realpath(root)
    need(real.startswith(rroot + os.sep) and real != rroot, f"refusing to delete {path} outside {root}")
    if os.path.lexists(real):
        shutil.rmtree(real)


def one_core():
    cpus = os.environ.get("SWG_CPUS", "")
    need(re.match(r"^\d+(,\d+)*$", cpus) is not None, f"SWG_CPUS must be a comma list (got {cpus!r})")
    return cpus.split(",")[0]


def cmd_mkdecks(args):
    need(sha256_file(args.oracle) == PINNED_ORACLE_SHA256, "oracle sha256 != pinned bbd80445")
    work = os.path.realpath(args.work)
    os.makedirs(work, exist_ok=True)
    texts = new_deck_texts()
    man = {"lane": LANE, "oracle_exe_sha256": PINNED_ORACLE_SHA256, "decks": []}
    for spec in deck_table():
        if spec["source"] == "new":
            ddir = os.path.join(DECKS_DIR, spec["name"])
            os.makedirs(ddir, exist_ok=True)
            with open(os.path.join(ddir, "INPUT.swn"), "w", newline="\n", encoding="latin-1") as f:
                f.write(texts[spec["name"]])
            deck = os.path.relpath(os.path.join(ddir, "INPUT.swn"), REPO_ROOT)
        else:
            deck = f"tests/cases/{spec['name']}/INPUT.swn"
        inputs = [dict(i, sha256=sha256_file(os.path.join(REPO_ROOT, i["src"]))) for i in spec["inputs"]]
        for i, j in zip(inputs, spec["inputs"]):
            need("sha256" not in j or j["sha256"] == i["sha256"], f"{spec['name']}: input {i['name']} sha256 changed")
        run = os.path.join(work, spec["name"])
        safe_rmtree(run, work)
        os.makedirs(run)
        for i in inputs:
            shutil.copy2(os.path.join(REPO_ROOT, i["src"]), os.path.join(run, i["name"]))
        shutil.copy2(os.path.join(REPO_ROOT, deck), os.path.join(run, "INPUT"))
        rc, _, err, wall = run_cmd(["nice", "-n", "19", "taskset", "-c", one_core(), args.oracle], cwd=run, timeout_s=3600)
        with open(os.path.join(run, "PRINT"), errors="replace") as f:
            ptxt = f.read()
        need(rc == 0 and os.path.isfile(os.path.join(run, "swg_final.hot")), f"{spec['name']}: oracle rc={rc} {err[-300:]}")
        need(not os.path.exists(os.path.join(run, "Errfile")), f"{spec['name']}: oracle wrote an Errfile")
        # new decks must be clean; the existing cases are pinned by their case.json reference (m4_unstruct_coastal
        # carries SWAN's own "quadruplets with zero wind" warning under SET MAXERR 3) and PRINT is compared in full
        need(spec["source"] == "case" or ("** Error" not in ptxt and "Severe error" not in ptxt),
             f"{spec['name']}: oracle PRINT reports an error")
        outs = {o: sha256_file(os.path.join(run, o)) for o in outputs_of(run, [i["name"] for i in inputs])}
        if spec["source"] == "case":
            ref = load_strict(os.path.join(REPO_ROOT, "tests", "cases", spec["name"], "case.json"))["reference"]["outputs"]
            for k, v in ref.items():
                need(outs.get(k) == v, f"{spec['name']}: live oracle {k} != case.json reference pin")
        man["decks"].append({"name": spec["name"], "deck": deck,
                             "deck_sha256": sha256_file(os.path.join(REPO_ROOT, deck)), "inputs": inputs,
                             "options": spec["options"], "icond": spec["icond"], "witness": spec["witness"],
                             "komen": spec["komen"], "timed": spec["timed"], "outputs": outs,
                             "oracle_s": round(wall, 2)})
        print(f"[v24 mkdecks] {spec['name']}: oracle {wall:.1f} s, {len(outs)} outputs", flush=True)
        safe_rmtree(run, work)
    man["deck_count"] = len(man["decks"])
    atomic_dump_json(man, MANIFEST)
    return 0


def load_manifest():
    man = load_strict(MANIFEST)
    need(man.get("oracle_exe_sha256") == PINNED_ORACLE_SHA256, "v24 manifest oracle != pinned")
    decks = man.get("decks")
    specs = {s["name"]: s for s in deck_table()}
    need(type(decks) is list and len(decks) == len(specs) and man.get("deck_count") == len(specs),
         "v24 manifest deck census != pre-registered deck_table()")
    texts = new_deck_texts()
    for e in decks:
        sp = specs.get(e.get("name"))
        need(sp is not None, f"unregistered deck {e.get('name')}")
        for k in ("options", "icond", "witness", "komen", "timed"):
            need(e.get(k) == sp[k], f"{e['name']}: manifest {k} differs from the pre-registered table")
        need(type(e.get("deck_sha256")) is str and SHA256_RE.match(e["deck_sha256"]), f"{e['name']}: deck_sha256")
        if sp["source"] == "new":
            with open(os.path.join(REPO_ROOT, e["deck"]), encoding="latin-1") as f:
                need(f.read() == texts[e["name"]], f"{e['name']}: committed deck != generator text")
        need([i["name"] for i in e["inputs"]] == [i["name"] for i in sp["inputs"]], f"{e['name']}: inputs")
        need(type(e.get("outputs")) is dict and "swg_final.hot" in e["outputs"] and len(e["outputs"]) >= 2,
             f"{e['name']}: outputs")
        for v in e["outputs"].values():
            need(type(v) is str and SHA256_RE.match(v), f"{e['name']}: output sha")
    return decks


def stage(e, dst, root):
    need(sha256_file(os.path.join(REPO_ROOT, e["deck"])) == e["deck_sha256"], f"{e['name']}: deck sha256 mismatch")
    safe_rmtree(dst, root)
    os.makedirs(dst)
    names = []
    for inp in e["inputs"]:
        p = os.path.join(REPO_ROOT, inp["src"])
        need(sha256_file(p) == inp["sha256"], f"{e['name']}/{inp['name']}: input sha256 mismatch")
        shutil.copy2(p, os.path.join(dst, inp["name"]))
        names.append(inp["name"])
    shutil.copy2(os.path.join(REPO_ROOT, e["deck"]), os.path.join(dst, "INPUT"))
    return names


def stage_neg(sp, dst, root):
    safe_rmtree(dst, root)
    os.makedirs(dst)
    names = []
    for inp in sp["inputs"]:
        shutil.copy2(os.path.join(REPO_ROOT, inp["src"]), os.path.join(dst, inp["name"]))
        names.append(inp["name"])
    for fname, txt in sp["extra_files"].items():
        with open(os.path.join(dst, fname), "w", newline="\n") as f:
            f.write(txt)
        names.append(fname)
    with open(os.path.join(dst, "INPUT"), "w", newline="\n", encoding="latin-1") as f:
        f.write(sp["input"])
    return names


def clone(src, dst, inputs, root):
    safe_rmtree(dst, root)
    os.makedirs(dst)
    for n in ["INPUT"] + inputs:
        shutil.copy2(os.path.join(src, n), os.path.join(dst, n))


def print_body(path):
    with open(path, "r", errors="replace") as f:
        lines = f.read().split("\n")
    return [ln for i, ln in enumerate(lines) if i != 2 and not ln.startswith(" SWG:")]


def compare_dirs(ora, run, inputs, label, need_hot=True):
    a, b = outputs_of(ora, inputs), outputs_of(run, inputs)
    need(a == b, f"{label}: output file set differs: oracle {a} vs run {b}")
    need(len(a) > 0 and ("swg_final.hot" in a or not need_hot), f"{label}: no outputs")
    pa, pb = os.path.join(ora, "Errfile"), os.path.join(run, "Errfile")
    need(os.path.exists(pa) == os.path.exists(pb), f"{label}: Errfile presence differs from the serial oracle")
    if os.path.exists(pa):
        need(sha256_file(pa) == sha256_file(pb), f"{label}: Errfile differs from the serial oracle")
    for f in a:
        need(sha256_file(os.path.join(ora, f)) == sha256_file(os.path.join(run, f)),
             f"{label}: {f} differs from the serial oracle")
    need(print_body(os.path.join(ora, "PRINT")) == print_body(os.path.join(run, "PRINT")),
         f"{label}: PRINT differs from the serial oracle (modulo line 3 and SWG notes)")
    return {"files": a, "diff_files": 0, "print_equal": True}


def run_oracle(oracle, d, e=None, pin=True):
    unlink_stale(os.path.join(d, "swg_final.hot"))
    rc, _, err, wall = run_cmd(["nice", "-n", "19", "taskset", "-c", one_core(), oracle], cwd=d, timeout_s=3600)
    need(rc == 0 and os.path.isfile(os.path.join(d, "swg_final.hot")), f"{d}: oracle rc={rc} {err[-300:]}")
    if pin:
        got = {o: sha256_file(os.path.join(d, o)) for o in outputs_of(d, [i["name"] for i in e["inputs"]])}
        need(got == e["outputs"], f"{e['name']}: live oracle outputs != manifest pins")
    return round(wall, 2)


def swangpu(args, binary, d, env_extra, gpu, label, timeout_s=3600):
    env = dict(os.environ)
    for k in ("SWG_ADMIT", "SWG_FALLBACK", "SWG_BACKEND", "SWG_CAPSULE", "SWG_CAPSULE_MAX", "SWG_RUN_RECORD",
              "SWG_M1A_MUTANT", "SWG_TEST_SEAM", "SWG_STATE_CRC"):
        env.pop(k, None)
    env.update(env_extra)
    env["SWG_RUN_RECORD"] = os.path.join(d, "run.jsonl")
    unlink_stale(env["SWG_RUN_RECORD"])
    cmd = ["nice", "-n", "19", "taskset", "-c", one_core(), binary]
    if gpu:
        cmd = [args.gpu_run, "--label", LANE, "--timeout", str(timeout_s), "--"] + cmd
    rc, _, err, wall = run_cmd(cmd, cwd=d, env=env, timeout_s=timeout_s + 3600)
    need(rc == 0, f"{label}: swangpu rc={rc} {err[-400:]}")
    with open(env["SWG_RUN_RECORD"]) as f:
        recs = loads_jsonl_strict(f.read())
    need(len(recs) >= 2 and recs[0].get("type") == "run", f"{label}: malformed run record")
    LIBSWG_SEEN.add(str(recs[0].get("libswg")))
    return [r for r in recs if r.get("type") == "dispatch"], round(wall, 2)


def check_unstruct_solved(disp, e, backend, binary_kind, admission, label):
    need(len(disp) == len(e["icond"]), f"{label}: {len(disp)} dispatches, pre-registered {len(e['icond'])}")
    wit = {w: 0 for w in e["witness"]}
    iters, cnt_all, walls = [], [], []
    for k, r in enumerate(disp):
        s = r.get("solve")
        need(r.get("gpu_admitted") is True and r.get("advance_status") == 0 and r.get("backend") == backend,
             f"{label}[{k}]: not solved on {backend}: {r.get('backend')} {r.get('reason')}")
        need(r.get("binary") == binary_kind and r.get("admission") == admission, f"{label}[{k}]: binary/admission {r}")
        need(type(s) is dict and s.get("slice") == "unstruct" and s.get("backend") == backend, f"{label}[{k}]: slice {s}")
        c = s.get("counters")
        need(type(c) is dict and c.get("uncovered") == 0, f"{label}[{k}]: uncovered counter {c}")
        need(type(s.get("iterations")) is int and s["iterations"] > 0, f"{label}[{k}]: iterations")
        opts = r.get("options")
        need(type(opts) is dict, f"{label}: no options in the run record")
        for key, v in e["options"].items():
            got = opts.get(key)
            need(type(got) is int and got == v, f"{label}[{k}]: effective option {key}={got!r}, pre-registered {v!r}")
        need(opts.get("ICOND") == e["icond"][k], f"{label}[{k}]: ICOND={opts.get('ICOND')!r}, pre-registered {e['icond'][k]}")
        for w in wit:
            need(type(c.get(w)) is int, f"{label}[{k}]: counter {w} missing")
            wit[w] += c[w]
        iters.append(s["iterations"])
        cnt_all.append(c)
        walls.append(s.get("wall_ms"))
    for w, v in wit.items():
        need(v > 0, f"{label}: branch witness {w}=0 (not taken)")
    return {"iterations": iters, "witness": wit, "counters": cnt_all, "solve_wall_ms": walls}


LIBSWG_SEEN = set()
# paths whose change after the build commit does not change any built binary (gate driver, decks, wrapper, notes)
NON_BUILD_PATHS = ["tests/unstruct/test_v24_unstruct_promo.py", "tests/unstruct/decks", "scripts/gate_v24_unstruct_promo.sh",
                   ".agent"]


def check_build_provenance(head):
    """Every hosted binary reports the configure-time libswg commit: it must be ONE clean commit (no +dirty), an ancestor
    of HEAD, and source-identical to HEAD outside NON_BUILD_PATHS."""
    need(len(LIBSWG_SEEN) == 1, f"hosted binaries report {sorted(LIBSWG_SEEN)} libswg commits (want exactly one)")
    c = next(iter(LIBSWG_SEEN))
    need(re.match(r"^[0-9a-f]{12}$", c) is not None, f"libswg commit {c!r} is not a clean 12-hex commit")
    p = subprocess.run(["git", "-C", REPO_ROOT, "merge-base", "--is-ancestor", c, head], stderr=subprocess.DEVNULL,
                       check=False)
    need(p.returncode == 0, f"libswg commit {c} is not an ancestor of HEAD {head}")
    p = subprocess.run(["git", "-C", REPO_ROOT, "diff", "--name-only", c, head, "--", "."] +
                       [f":(exclude){x}" for x in NON_BUILD_PATHS], stdout=subprocess.PIPE, text=True, check=False)
    need(p.returncode == 0 and p.stdout.strip() == "",
         f"build commit {c} differs from HEAD in build inputs: {p.stdout.split()[:10]}")
    return c


def feature_status(row_id, value):
    st = None
    with open(os.path.join(REPO_ROOT, "features.yaml")) as f:
        for ln in f:
            m = re.match(r'\s*-\s*\{id:\s*([a-z_.]+),\s*value:\s*"?([^",]*)"?,\s*status:\s*([a-z-]+)', ln)
            if m and m.group(1) == row_id and m.group(2) == value:
                need(st is None, f"features.yaml: duplicate row {row_id}={value}")
                st = m.group(3)
    need(st is not None, f"features.yaml row {row_id}={value} not found")
    return st


# ====================================================================================================== steps
def step_cubin(args, work, res):
    out = {"cubins": []}
    for arch in ("sm_61", "sm_120"):
        cubin = os.path.join(work, f"unstruct_{arch}.cubin")
        unlink_stale(cubin)
        cmd = [args.nvcc, "-std=c++17", "-O3", "--fmad=false", "-Wno-deprecated-gpu-targets", f"-arch={arch}", "-cubin",
               "-DSWG_CUDA=1", "-DSWG_UNSTRUCT_MUTANTS=0", "-Xptxas=-warn-spills,-warn-lmem-usage,-Werror,-v",
               "-Xcompiler=-Wall,-Wextra,-Werror,-Wno-unknown-pragmas,-ffp-contract=off",
               f"-I{os.path.join(REPO_ROOT, 'src')}", os.path.join(REPO_ROOT, "src", "unstruct", "unstruct_exec_cuda.cu"),
               "-o", cubin]
        rc, so, se, wall = run_cmd(cmd, timeout_s=1800)
        need(os.path.isfile(cubin) or rc != 0, f"nvcc {arch}: no cubin written")
        unlink_stale(cubin)
        r = score_ptxas(arch, rc, so + "\n" + se, 9)
        r["wall_s"] = round(wall, 1)
        out["cubins"].append(r)
    ptx = {}
    for tag, dso in (("cuda_release", os.path.join(args.build_cuda, "libswg_host.so")),
                     ("cuda_val", os.path.join(args.build_cuda, "val", "libswg_host.so"))):
        need(os.path.isfile(dso), f"{tag}: DSO missing {dso}")
        rc, so, se, _ = run_cmd([args.cuobjdump, "--list-ptx", dso], timeout_s=300)
        score_list_ptx(tag, dso, rc, so, se)
        rc2, so2, se2, _ = run_cmd([args.cuobjdump, "--list-elf", dso], timeout_s=300)
        archs = sorted(set(re.findall(r"sm_(\d+)", so2)))
        need(rc2 == 0 and len(archs) >= 1, f"{tag}: cuobjdump --list-elf rc={rc2} {se2[-200:]}")
        ptx[tag] = {"list_ptx_rc": rc, "ptx_entries": 0, "elf_archs": archs}
    out["dso_ptx"] = ptx
    res["cubin"] = out
    print(f"[v24-gate] cubins {[(c['arch'], c['kernels'], c['max_regs']) for c in out['cubins']]}: 0 spill/stack/lmem; "
          f"0 PTX in the CUDA DSOs", flush=True)


def step_parity_val(args, bins, decks, work, res):
    rows = []
    for e in decks:
        base = os.path.join(work, "par_" + e["name"])
        ora = os.path.join(base, "ora")
        inputs = stage(e, ora, work)
        row = {"deck": e["name"], "oracle_s": run_oracle(args.oracle, ora, e), "backends": {}}
        for be, binary, gpu in (("cpu", bins["cpu_val"], False), ("cuda", bins["cuda_val"], True)):
            d = os.path.join(base, be)
            clone(ora, d, inputs, work)
            disp, wall = swangpu(args, binary, d, {"SWG_ADMIT": "implemented", "SWG_FALLBACK": "none",
                                                   "SWG_BACKEND": be}, gpu, f"{e['name']}[{be}]")
            info = check_unstruct_solved(disp, e, be, "validation", "gpu-implemented", f"{e['name']}[{be}]")
            info.update(compare_dirs(ora, d, inputs, f"{e['name']}[{be}]"))
            info["wall_s"] = wall
            row["backends"][be] = info
        c0, c1 = row["backends"]["cpu"], row["backends"]["cuda"]
        need(c0["counters"] == c1["counters"] and c0["iterations"] == c1["iterations"],
             f"{e['name']}: CPU and CUDA counters / iterations differ")
        for be in ("cpu", "cuda"):
            row["backends"][be].pop("counters")
        safe_rmtree(base, work)
        print(f"[v24-gate] parity {e['name']}: cpu+cuda 0 diffs vs serial ({len(c0['files'])} files, it={c0['iterations']}, "
              f"{c0['witness']})", flush=True)
        rows.append(row)
    res["parity"] = rows


def dump_capsules(args, bins, name, d, maxcaps=4):
    env = {"SWG_ADMIT": "implemented", "SWG_FALLBACK": "cpu", "SWG_BACKEND": "cpu",
           "SWG_CAPSULE": os.path.join(d, "cap"), "SWG_CAPSULE_MAX": str(maxcaps)}
    swangpu(args, bins["cpu_val"], d, env, False, f"{name}[capsule]")
    caps = sorted(os.path.join(d, f) for f in os.listdir(d) if f.startswith("cap.") and f.endswith(".swgc"))
    need(len(caps) >= 1, f"{name}: no capsule written")
    return caps


def step_capsules(args, bins, decks, work, res):
    rows, mut = [], []
    relcaps_dir = os.path.join(work, "release_caps")
    safe_rmtree(relcaps_dir, work)
    os.makedirs(relcaps_dir)
    relcaps = []
    by = {e["name"]: e for e in decks}
    for e in decks:
        base = os.path.join(work, "cap_" + e["name"])
        ora = os.path.join(base, "ora")
        inputs = stage(e, ora, work)
        run_oracle(args.oracle, ora, e)
        hot = os.path.join(ora, "swg_final.hot")
        d = os.path.join(base, "dump")
        clone(ora, d, inputs, work)
        caps = dump_capsules(args, bins, e["name"], d)
        need(len(caps) == len(e["icond"]), f"{e['name']}: {len(caps)} capsules for {len(e['icond'])} dispatches")
        for k, cp in enumerate(caps):
            dst = os.path.join(relcaps_dir, f"{e['name']}.{k + 1}.swgc")
            shutil.copy2(cp, dst)
            relcaps.append(dst)
        cap = caps[-1]  # the last dispatch ends in the final hotfile (nonstationary: step 3 of 3)
        jout = os.path.join(base, "parity.json")
        unlink_stale(jout)
        cmd = [args.gpu_run, "--label", LANE, "--timeout", "7200", "--", "nice", "-n", "19", "taskset", "-c",
               one_core(), bins["cuda_test_unstruct_exec"], "--capsule", cap, "--hot", hot, "--cuda", "--perm-seeds",
               str(PERMS), "--json", jout]
        rc, so, se, wall = run_cmd(cmd, timeout_s=14400)
        need(rc == 0 and os.path.isfile(jout), f"{e['name']}: test_unstruct_exec parity rc={rc} {so[-600:]} {se[-400:]}")
        j = load_strict(jout)
        score_parity_json(j, e["name"], PERMS, True)
        rows.append({"deck": e["name"], "capsule_dispatch": len(caps), "iters": j["cpu_iters"], "perms": PERMS,
                     "cpu_ac2_vs_hot_bit_diffs": 0, "cuda_ac2_vs_hot_bit_diffs": 0, "cuda_vs_cpu_ac2_bit_diffs": 0,
                     "cuda_vs_cpu_compda_bit_diffs": 0, "perm_cpu_diffs": 0, "perm_gpu_diffs": 0,
                     "active_verts": j.get("active_verts"), "sweep_levels": j.get("sweep_levels"),
                     "mean_level_width": j.get("mean_level_width"), "max_level_width": j.get("max_level_width"),
                     "cpu_solve_ms": j.get("cpu_wall_ms"), "cuda_solve_ms": j.get("cuda_wall_ms"),
                     "wall_s": round(wall, 1)})
        for mid, mdeck, cpu_aff in MUTANTS:
            if mdeck != e["name"]:
                continue
            mj = os.path.join(base, f"mutant{mid}.json")
            unlink_stale(mj)
            cmd = [args.gpu_run, "--label", LANE, "--timeout", "7200", "--", "nice", "-n", "19", "taskset", "-c",
                   one_core(), bins["cuda_test_unstruct_exec_val"], "--capsule", cap, "--hot", hot, "--cuda",
                   "--mutant", str(mid), "--json", mj]
            rc, so, se, _ = run_cmd(cmd, timeout_s=14400)
            need(os.path.isfile(mj), f"mutant {mid} on {mdeck}: no JSON (rc={rc}) {so[-300:]} {se[-300:]}")
            mut.append(dict(score_mutant(load_strict(mj), rc, mid, cpu_aff), deck=mdeck))
        if e["name"] == SAN_DECK:
            res["_san"] = (cap, hot, base)
        else:
            safe_rmtree(base, work)
        print(f"[v24-gate] capsule {e['name']}: CPU+CUDA == hot, CUDA == CPU (AC2+COMPDA), perms {PERMS}/0 diffs "
              f"(levels {j.get('sweep_levels')}, mean width {j.get('mean_level_width')})", flush=True)
    need(sorted(m["mutant"] for m in mut) == list(range(1, 9)), f"mutant kills {[m['mutant'] for m in mut]}")
    res["capsules"] = rows
    res["mutants"] = mut
    # release-scope replay of every in-scope capsule (release twins, no hooks: UnstructSession::admit(release_only))
    rel = []
    for tag, b, gpu in (("cpu_release", bins["cpu_test_unstruct_session_release"], False),
                        ("cuda_release", bins["cuda_test_unstruct_session_release"], True)):
        cmd = ["nice", "-n", "19", "taskset", "-c", one_core(), b, "--release-caps"] + relcaps
        if gpu:
            cmd = [args.gpu_run, "--label", LANE, "--timeout", "7200", "--"] + cmd
        rc, so, se, _ = run_cmd(cmd, timeout_s=14400)
        recs = [loads_jsonl_strict(ln + "\n")[0] for ln in so.splitlines() if ln.startswith('{"release_cap"')]
        need(rc == 0 and len(recs) == len(relcaps) and f"v24_release_caps: caps={len(relcaps)} bad=0" in so,
             f"release-caps [{tag}] rc={rc} {so[-1500:]} {se[-400:]}")
        want_be = "cuda" if gpu else "cpu"
        for cp, r in zip(relcaps, recs):
            need(r.get("release_cap") == cp and r.get("release_admissible") is True and r.get("admitted") is True and
                 r.get("solved") is True and r.get("bits_equal_public_cpu") is True and r.get("backend") == want_be,
                 f"release-caps [{tag}] {os.path.basename(cp)}: {r}")
        rel.append({"binary": tag, "capsules": len(relcaps), "admitted_solved_bit_equal": len(relcaps)})
        print(f"[v24-gate] release-scope replay [{tag}]: {len(relcaps)} in-scope capsules admitted by "
              f"unstruct_release_admissible + release session, solves == public unstruct_solve_cpu", flush=True)
    res["release_scope_capsules"] = rel
    # critic v24 Pass-1 A1 / A2: every poison vector on every real in-scope capsule refused (scope + release session)
    pois = []
    for tag, b, gpu in (("cpu_release", bins["cpu_test_unstruct_session_release"], False),
                        ("cuda_release", bins["cuda_test_unstruct_session_release"], True)):
        cmd = ["nice", "-n", "19", "taskset", "-c", one_core(), b, "--release-poison-caps"] + relcaps
        if gpu:
            cmd = [args.gpu_run, "--label", LANE, "--timeout", "3600", "--"] + cmd
        rc, so, se, _ = run_cmd(cmd, timeout_s=7200)
        need(rc == 0, f"release-poison-caps [{tag}] rc={rc} {so[-1500:]} {se[-400:]}")
        recs = [loads_jsonl_strict(ln + "\n")[0] for ln in so.splitlines() if ln.startswith('{"poison_cap"')]
        pois.append(dict(score_poison_recs(recs, relcaps, so, f"release-poison-caps [{tag}]"), binary=tag))
        print(f"[v24-gate] release-scope poisons [{tag}]: {len(recs)} A1/A2 probes on {len(relcaps)} real capsules "
              f"refused (scope + session)", flush=True)
    res["release_scope_poisons"] = pois
    # out-of-scope capsules (val dump through the Fortran fallback) refused by scope AND release session
    negs = scope_negative_specs()
    negcaps = {}
    for sp in negs:
        base = os.path.join(work, "neg_" + sp["name"])
        stage_neg(sp, base, work)
        caps = dump_capsules(args, bins, sp["name"], base, maxcaps=1)
        negcaps[sp["name"]] = os.path.join(relcaps_dir, sp["name"] + ".swgc")
        shutil.copy2(caps[0], negcaps[sp["name"]])
        safe_rmtree(base, work)
    nrows = []
    for tag, b, gpu in (("cpu_release", bins["cpu_test_unstruct_session_release"], False),
                        ("cuda_release", bins["cuda_test_unstruct_session_release"], True)):
        names = [sp["name"] for sp in negs]
        cmd = ["nice", "-n", "19", "taskset", "-c", one_core(), b, "--release-refuse-caps"] + [negcaps[n] for n in names]
        if gpu:
            cmd = [args.gpu_run, "--label", LANE, "--timeout", "3600", "--"] + cmd
        rc, so, se, _ = run_cmd(cmd, timeout_s=7200)
        recs = [loads_jsonl_strict(ln + "\n")[0] for ln in so.splitlines() if ln.startswith('{"release_refuse_cap"')]
        need(rc == 0 and len(recs) == len(names) and f"v24_release_refuse_caps: caps={len(names)} bad=0" in so,
             f"release-refuse-caps [{tag}] rc={rc} {so[-1500:]} {se[-400:]}")
        for sp, r in zip(negs, recs):
            n = sp["name"]
            need(r.get("release_refuse_cap") == negcaps[n] and r.get("capsule_loaded") is True and
                 r.get("release_admissible") is False and r.get("admitted") is False, f"[{tag}] {n}: {r}")
            # gate-layer decks are refused by the slice too (their option is outside the scope or the loader)
            for k in ("scope_why", "session_why"):
                need(type(r.get(k)) is str and sp["why"] in r[k], f"[{tag}] {n}: {k} lacks {sp['why']!r}: {r.get(k)!r}")
            nrows.append({"binary": tag, "deck": n, "why": sp["why"], "strict_loaded": r.get("strict_loaded")})
        print(f"[v24-gate] release-scope negatives [{tag}]: {len(names)} real out-of-scope capsules refused "
              f"(scope + session, pre-registered reasons)", flush=True)
    res["release_scope_negatives"] = nrows


def step_sanitizers(args, bins, work, res):
    cap, hot, base = res.pop("_san")
    out = {}
    for tool in ("memcheck", "racecheck", "synccheck"):
        jout = os.path.join(base, f"san_{tool}.json")
        log = os.path.join(base, f"san_{tool}.log")
        unlink_stale(jout)
        unlink_stale(log)
        cmd = [args.gpu_run, "--label", LANE, "--timeout", "14400", "--", "nice", "-n", "19", "taskset", "-c", one_core(),
               args.compute_sanitizer, "--tool", tool, "--error-exitcode", "3", "--log-file", log]
        if tool == "memcheck":
            cmd += ["--leak-check", "full"]
        cmd += [bins["cuda_test_unstruct_exec"], "--capsule", cap, "--hot", hot, "--cuda", "--json", jout]
        rc, so, se, wall = run_cmd(cmd, timeout_s=21600)
        need(os.path.isfile(log), f"compute-sanitizer {tool}: no log written (rc={rc}) {se[-400:]}")
        with open(log, errors="replace") as f:
            txt = f.read()
        need(rc == 0, f"compute-sanitizer {tool} rc={rc} {txt[-800:]}")
        summary = score_sanitizer_log(tool, txt)
        j = load_strict(jout)
        score_parity_json(j, f"sanitizer {tool}", 0, True)
        out[tool] = {"rc": rc, "summary": summary, "iters_cuda": j["cuda_iters"], "wall_s": round(wall, 1)}
        print(f"[v24-gate] compute-sanitizer {tool}: 0 ({wall:.0f} s)", flush=True)
    safe_rmtree(base, work)
    res["sanitizers"] = {"capsule_deck": SAN_DECK, **out}


def step_timing(args, bins, decks, work, res):
    """f32harin wall clock [M]: serial oracle on one core vs the hosted CUDA validation binary and the pure CUDA solve
    (test_unstruct_exec), 3 trials each, medians; schedule statistics from the loaded case."""
    e = [x for x in decks if x["timed"]]
    need(len(e) == 1, "exactly one timed deck")
    e = e[0]
    base = os.path.join(work, "time_" + e["name"])
    ora = os.path.join(base, "ora")
    inputs = stage(e, ora, work)
    serial = [run_oracle(args.oracle, ora, e) for _ in range(3)]
    hosted, solve_ms, iters = [], [], None
    for k in range(3):
        d = os.path.join(base, f"cuda{k}")
        clone(ora, d, inputs, work)
        disp, wall = swangpu(args, bins["cuda_val"], d, {"SWG_ADMIT": "implemented", "SWG_FALLBACK": "none",
                                                         "SWG_BACKEND": "cuda"}, True, f"timing[{k}]")
        info = check_unstruct_solved(disp, e, "cuda", "validation", "gpu-implemented", f"timing[{k}]")
        compare_dirs(ora, d, inputs, f"timing[{k}]")
        hosted.append(wall)
        solve_ms.append(info["solve_wall_ms"][0])
        iters = info["iterations"][0]
        safe_rmtree(d, work)
    d = os.path.join(base, "dump")
    clone(ora, d, inputs, work)
    cap = dump_capsules(args, bins, e["name"], d)[-1]
    pure = []
    sched = None
    for k in range(3):
        jout = os.path.join(base, f"pure{k}.json")
        unlink_stale(jout)
        cmd = [args.gpu_run, "--label", LANE, "--timeout", "7200", "--", "nice", "-n", "19", "taskset", "-c", one_core(),
               bins["cuda_test_unstruct_exec"], "--capsule", cap, "--hot", os.path.join(ora, "swg_final.hot"), "--cuda",
               "--json", jout]
        rc, so, se, _ = run_cmd(cmd, timeout_s=14400)
        need(rc == 0 and os.path.isfile(jout), f"timing pure solve rc={rc} {so[-400:]} {se[-300:]}")
        j = load_strict(jout)
        score_parity_json(j, "timing pure solve", 0, True)
        pure.append({"cpu_ms": j["cpu_wall_ms"], "cuda_ms": j["cuda_wall_ms"]})
        sched = {k2: j[k2] for k2 in ("active_verts", "sweep_levels", "sweep_tasks", "sweep1_levels", "sweep1_tasks",
                                      "mean_level_width", "max_level_width", "nverts", "ncells")}
    safe_rmtree(base, work)
    med = statistics.median
    s_wall, h_wall = med(serial), med(hosted)
    c_ms, g_ms = med(p["cpu_ms"] for p in pure), med(p["cuda_ms"] for p in pure)
    res["timing"] = {
        "deck": e["name"], "label": "[M] dev-host, oracle on one core (nice 19), GPU under scripts/gpu_run.sh lock",
        "iterations": iters, "schedule": sched,
        "serial_oracle_wall_s": serial, "hosted_cuda_wall_s": hosted, "hosted_cuda_solve_ms": solve_ms,
        "pure_solve_cpu_ms": [p["cpu_ms"] for p in pure], "pure_solve_cuda_ms": [p["cuda_ms"] for p in pure],
        "median": {"serial_wall_s": s_wall, "hosted_cuda_wall_s": h_wall, "pure_cpu_solve_ms": c_ms,
                   "pure_cuda_solve_ms": g_ms},
        "speedup_hosted_wall_vs_serial": round(s_wall / h_wall, 2),
        "speedup_cuda_solve_vs_serial_wall": round(1000.0 * s_wall / g_ms, 2),
        "speedup_cuda_solve_vs_cpu_backend_solve": round(c_ms / g_ms, 2),
        "cuda_ms_per_iteration": round(g_ms / iters, 2),
        "serial_s_per_iteration_upper_bound": round(s_wall / iters, 3),
    }
    print(f"[v24-gate] timing {e['name']}: serial {s_wall:.1f} s, hosted CUDA {h_wall:.1f} s "
          f"({s_wall / h_wall:.2f}x), CUDA solve {g_ms:.0f} ms ({1000 * s_wall / g_ms:.1f}x vs serial wall)", flush=True)


def step_release(args, bins, decks, work, res):
    status = feature_status("grid.type", "unstructured")
    komen_ok = (feature_status("wind.iwind", "3") == "gpu-validated" and
                feature_status("whitecapping.iwcap", "1") == "gpu-validated")
    if args.mode == "release":
        require_release_row(status, args.pre_flip)
    flipped = status == "gpu-validated"
    rows = []
    for e in decks:
        expect_admit = flipped and (komen_ok or not e["komen"])
        base = os.path.join(work, "rel_" + e["name"])
        ora = os.path.join(base, "ora")
        inputs = stage(e, ora, work)
        run_oracle(args.oracle, ora, e)
        for tag, binary, gpu, be in (("cpu_release", bins["cpu_rel"], False, "cpu"),
                                     ("cuda_release", bins["cuda_rel"], True, "cuda")):
            for fb in (("none",) if expect_admit else ("none", "cpu")):
                d = os.path.join(base, f"{tag}_{fb}")
                clone(ora, d, inputs, work)
                disp, _ = swangpu(args, binary, d, {"SWG_ADMIT": "implemented", "SWG_FALLBACK": fb}, gpu,
                                  f"{e['name']}[{tag},{fb}]")
                need(len(disp) >= 1, f"{e['name']}[{tag}]: no dispatch")
                r = disp[0]
                if expect_admit:
                    info = check_unstruct_solved(disp, e, be, "release", "gpu-validated", f"{e['name']}[{tag}]")
                    info.update(compare_dirs(ora, d, inputs, f"{e['name']}[{tag}]"))
                    info.pop("counters")
                    rows.append({"deck": e["name"], "binary": tag, "admitted": True, "slice": "unstruct", **info})
                    continue
                need(r.get("gpu_admitted") is False and r.get("backend") == "fortran" and r.get("binary") == "release",
                     f"{e['name']}[{tag},{fb}]: not refused: {r.get('reason')}")
                check_scope_refusal(r.get("reason"), "", "gate", f"{e['name']}[{tag},{fb}]")
                if not flipped:
                    need("grid.type" in str(r.get("reason")), f"{e['name']}[{tag}]: pre-flip reason {r.get('reason')!r}")
                if fb == "none":
                    need(len(disp) == 1 and r.get("advance_status") == -4, f"{e['name']}[{tag}]: advance {r}")
                    need(not outputs_of(d, inputs), f"{e['name']}[{tag}]: wrote outputs after a -4 refusal")
                    rows.append({"deck": e["name"], "binary": tag, "fallback": "none", "admitted": False,
                                 "advance_status": -4, "reason": r.get("reason")})
                else:
                    need(all(x.get("advance_status") == 1 and x.get("backend") == "fortran" for x in disp),
                         f"{e['name']}[{tag},cpu]: not on the Fortran path")
                    info = compare_dirs(ora, d, inputs, f"{e['name']}[{tag},cpu]")
                    rows.append({"deck": e["name"], "binary": tag, "fallback": "cpu", "admitted": False,
                                 "fortran_fallback_identical": True, "files": info["files"]})
        safe_rmtree(base, work)
        print(f"[v24-gate] release {e['name']}: {'admitted unstruct 0 diffs' if expect_admit else 'refused at the gate, '
              'Fortran fallback 0 diffs'}", flush=True)
    summary = None
    if args.mode == "release" and not args.pre_flip:
        summary = require_nonvacuous_release_summary(rows, decks, komen_ok)
    elif args.mode == "release":
        need(all(r.get("admitted") is False for r in rows) and len(rows) == 4 * len(decks),
             "pre-flip release: every in-scope deck must be refused on both release binaries (none + cpu fallback)")
        summary = {"pre_flip": True, "refused_runs": len(rows), "fortran_fallback_identical": 2 * len(decks)}
    res["release"] = {"grid.type=unstructured": status, "komen_rows_validated": komen_ok, "summary": summary,
                      "runs": rows}


def step_negatives(args, bins, decks, work, res):
    out = {}
    status = feature_status("grid.type", "unstructured")
    flipped = status == "gpu-validated"
    # (1) C++ release-scope matrix (validation + release twins of both builds)
    cpp = []
    for tag, b, gpu in (("cpu_val", bins["cpu_test_unstruct_session"], False),
                        ("cpu_release", bins["cpu_test_unstruct_session_release"], False),
                        ("cuda_val", bins["cuda_test_unstruct_session"], True),
                        ("cuda_release", bins["cuda_test_unstruct_session_release"], True)):
        env = dict(os.environ)
        env.pop("SWG_ADMIT", None)
        env["TMPDIR"] = work
        env["SWG_RUN_RECORD"] = os.path.join(work, "swg_run.jsonl")  # never into the worktree root (critic v24 nit)
        env["SWG_BACKEND"] = "cuda" if gpu else "cpu"
        cmd = ["nice", "-n", "19", "taskset", "-c", one_core(), b]
        if gpu:
            cmd = [args.gpu_run, "--label", LANE, "--timeout", "3600", "--"] + cmd
        rc, so, se, _ = run_cmd(cmd, env=env, timeout_s=7200)
        need(rc == 0 and re.search(r"checks=\d+ fails=0 ", so) is not None,
             f"test_unstruct_session [{tag}] rc={rc} {so[-800:]} {se[-800:]}")
        neg = re.findall(r'\{"v24_release_negatives":(\d+)\}', so)
        pos = re.findall(r'\{"v24_release_positives":(\d+)\}', so)
        warm = re.findall(r'\{"v24_release_warm_refusals":(\d+)\}', so)
        need(len(neg) == 1 and int(neg[0]) >= MIN_CPP_NEGATIVES, f"[{tag}] negatives {neg}")
        need(len(pos) == 1 and int(pos[0]) >= MIN_CPP_POSITIVES, f"[{tag}] positives {pos}")
        need(warm == [str(CPP_WARM_REFUSALS)], f"[{tag}] repeated-create refusals {warm}")
        row = {"binary": tag, "rc": 0, "negatives": int(neg[0]), "positives": int(pos[0]), "warm_refusals": int(warm[0])}
        if "release" in tag:
            cr = re.findall(r'\{"v24_release_create":"(admitted|refused_by_gate)"\}', so)
            need(len(cr) == 1, f"[{tag}] V24d record {cr}")
            need(cr[0] == ("admitted" if flipped else "refused_by_gate"),
                 f"[{tag}] V24d {cr[0]!r} inconsistent with grid.type=unstructured {status}")
            row["release_create"] = cr[0]
        cpp.append(row)
    out["cpp_release_matrix"] = cpp
    # (2) hosted out-of-scope decks through the release binaries
    hneg = []
    for sp in scope_negative_specs():
        base = os.path.join(work, "hneg_" + sp["name"])
        names = stage_neg(sp, base, work)
        ora_dir = None
        if sp["fallback"]:
            ora_dir = os.path.join(base, "ora")
            clone(base, ora_dir, names, work)
            run_oracle(args.oracle, ora_dir, pin=False)
        for tag, binary, gpu in (("cpu_release", bins["cpu_rel"], False), ("cuda_release", bins["cuda_rel"], True)):
            d = os.path.join(base, tag + "_none")
            clone(base, d, names, work)
            disp, _ = swangpu(args, binary, d, {"SWG_ADMIT": "implemented", "SWG_FALLBACK": "none"}, gpu,
                              f"{sp['name']}[{tag},none]")
            need(len(disp) == 1, f"{sp['name']}[{tag},none]: dispatches={len(disp)}")
            r = disp[0]
            need(r.get("gpu_admitted") is False and r.get("advance_status") == -4 and r.get("binary") == "release",
                 f"{sp['name']}[{tag},none]: not refused fail-closed: {r}")
            layer = sp["layer"] if flipped else "gate"
            check_scope_refusal(r.get("reason"), sp["why"], layer, f"{sp['name']}[{tag},none]")
            need(not outputs_of(d, names), f"{sp['name']}[{tag},none]: partial outputs written")
            entry = {"deck": sp["name"], "binary": tag, "advance_status": -4, "layer": layer, "why": sp["why"]}
            if ora_dir is not None:
                d_fb = os.path.join(base, tag + "_cpu")
                clone(base, d_fb, names, work)
                disp_fb, _ = swangpu(args, binary, d_fb, {"SWG_ADMIT": "implemented", "SWG_FALLBACK": "cpu"}, gpu,
                                     f"{sp['name']}[{tag},cpu]")
                need(all(x.get("advance_status") == 1 and x.get("backend") == "fortran" for x in disp_fb),
                     f"{sp['name']}[{tag},cpu]: not on the Fortran fallback {disp_fb}")
                compare_dirs(ora_dir, d_fb, names, f"{sp['name']}[{tag},cpu]")
                entry["fallback_cpu_identical"] = True
            hneg.append(entry)
        safe_rmtree(base, work)
    out["hosted_scope_negatives"] = hneg
    print(f"[v24-gate] hosted out-of-scope decks: {len(hneg)} release runs refused (-4, no outputs, "
          f"{'scope' if flipped else 'gate'} reasons)", flush=True)
    # (3) prod FP profile: the release path of val_prod (no SWG_ADMIT) refuses an in-scope deck on CPU and CUDA
    prod = []
    for e in [x for x in decks if x["name"] in ("m4_unstruct_prop", "v24_uns_sph_westh")]:
        base = os.path.join(work, "prod_" + e["name"])
        inputs = stage(e, os.path.join(base, "in"), work)
        for ptag, pbin, pgpu in (("cpu_prod", bins["cpu_prod"], False), ("cuda_prod", bins["cuda_prod"], True)):
            d = os.path.join(base, ptag)
            clone(os.path.join(base, "in"), d, inputs, work)
            disp, _ = swangpu(args, pbin, d, {"SWG_FALLBACK": "none"}, pgpu, f"{e['name']}[{ptag}]")
            r = disp[0]
            need(len(disp) == 1 and r.get("gpu_admitted") is False and r.get("advance_status") == -4 and
                 r.get("fp_profile") == "prod" and GATE_REFUSAL in str(r.get("reason")), f"{e['name']}[{ptag}]: {r}")
            need(not outputs_of(d, inputs), f"{e['name']}[{ptag}]: wrote outputs")
            prod.append({"deck": e["name"], "binary": ptag, "advance_status": -4, "reason": r.get("reason")})
        safe_rmtree(base, work)
    out["prod_refusal"] = prod
    res["negatives"] = out


def step_ctest(args, work, res):
    out = {}
    for name, bdir, gpu in (("cpu", args.build_cpu, False), ("cuda", args.build_cuda, True)):
        env = dict(os.environ)
        env["TMPDIR"] = work
        env["SWG_RUN_RECORD"] = os.path.join(work, "swg_run.jsonl")  # never into the worktree root (critic v24 nit)
        cmd = ["nice", "-n", "19", "taskset", "-c", os.environ["SWG_CPUS"], "ctest", "--test-dir", bdir, "-R",
               "unstruct|m0", "-j", "2", "--timeout", "3600"]
        if gpu:
            cmd = [args.gpu_run, "--label", LANE, "--timeout", "7200", "--"] + cmd
        rc, so, se, wall = run_cmd(cmd, env=env, timeout_s=10800)
        need(rc == 0, f"ctest {name} rc={rc} {so[-1500:]}")
        summ = parse_ctest_summary(so)
        need(summ.get("failed") == 0 and summ.get("total", 0) >= 5, f"ctest {name}: {summ}")
        for t in ("unstruct_session", "unstruct_session_release", "unstruct_busy", "unstruct_exec_smoke"):
            need(re.search(r"Test +#\d+: " + t + r" \.+ +Passed", so) is not None, f"ctest {name}: {t} not passed")
        out[name] = {"total": summ["total"], "failed": 0, "line": summ["line"], "wall_s": round(wall, 1)}
    res["ctest"] = out


def git(*a):
    p = subprocess.run(["git", "-C", REPO_ROOT] + list(a), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                       check=False)
    need(p.returncode == 0, f"git {a}: {p.stderr}")
    return p.stdout


def cmd_gate(args):
    out_dir = os.path.realpath(args.out)
    os.makedirs(out_dir, exist_ok=True)
    gate_json = os.path.join(out_dir, "gate.json")
    unlink_stale(gate_json)
    work = os.path.join(out_dir, "work")
    os.makedirs(work, exist_ok=True)
    t0 = time.monotonic()
    head = git("rev-parse", "HEAD").strip()
    dirty = git("status", "--porcelain", "--untracked-files=no").strip() != ""
    res = {"lane": LANE, "gate": "v24 OPTG=5 unstructured release scope + f32harin", "mode": args.mode,
           "pre_flip": bool(args.pre_flip), "pass": False, "steps_passed": [], "error": None, "git_head": head,
           "git_dirty": dirty}
    bins = {
        "cpu_val": os.path.join(args.build_cpu, "val", "host", "swangpu"),
        "cpu_rel": os.path.join(args.build_cpu, "host", "swangpu"),
        "cpu_prod": os.path.join(args.build_cpu, "val_prod", "host", "swangpu"),
        "cuda_val": os.path.join(args.build_cuda, "val", "host", "swangpu"),
        "cuda_rel": os.path.join(args.build_cuda, "host", "swangpu"),
        "cuda_prod": os.path.join(args.build_cuda, "val_prod", "host", "swangpu"),
        "cuda_test_unstruct_exec": os.path.join(args.build_cuda, "test_unstruct_exec"),
        "cuda_test_unstruct_exec_val": os.path.join(args.build_cuda, "test_unstruct_exec_val"),
        "cpu_test_unstruct_session": os.path.join(args.build_cpu, "test_unstruct_session"),
        "cpu_test_unstruct_session_release": os.path.join(args.build_cpu, "test_unstruct_session_release"),
        "cuda_test_unstruct_session": os.path.join(args.build_cuda, "test_unstruct_session"),
        "cuda_test_unstruct_session_release": os.path.join(args.build_cuda, "test_unstruct_session_release"),
        "oracle": args.oracle,
    }
    try:
        res["scorer_selftest"] = scorer_selftest()
        need(not dirty or args.allow_dirty, "git tree is dirty (gate evidence needs a clean commit)")
        need(args.mode == "release" or not args.pre_flip, "--pre-flip applies to --mode release only")
        shas = {}
        for k, p in bins.items():
            need(os.path.isfile(p), f"missing {k}: {p}")
            shas[k] = sha256_file(p)
        need(shas["oracle"] == PINNED_ORACLE_SHA256, f"oracle sha256 {shas['oracle']} != pinned")
        res["binaries_sha256"] = shas
        res["nvidia_smi"] = run_cmd(["nvidia-smi", "--query-gpu=name,compute_cap,driver_version",
                                     "--format=csv,noheader"], timeout_s=60)[1].strip()
        decks = load_manifest()
        res["decks"] = [e["name"] for e in decks]
        res["features"] = {"grid.type=unstructured": feature_status("grid.type", "unstructured"),
                           "wind.iwind=3": feature_status("wind.iwind", "3"),
                           "whitecapping.iwcap=1": feature_status("whitecapping.iwcap", "1")}
        steps = [("cubin", lambda: step_cubin(args, work, res))]
        if args.mode == "val":
            steps += [("parity", lambda: step_parity_val(args, bins, decks, work, res)),
                      ("capsules_perms_mutants_scope_replay", lambda: step_capsules(args, bins, decks, work, res)),
                      ("sanitizers", lambda: step_sanitizers(args, bins, work, res)),
                      ("timing", lambda: step_timing(args, bins, decks, work, res))]
        steps += [("release", lambda: step_release(args, bins, decks, work, res)),
                  ("negatives", lambda: step_negatives(args, bins, decks, work, res))]
        if args.mode == "val":
            steps += [("ctest", lambda: step_ctest(args, work, res))]
        for name, fn in steps:
            if name in args.skip:
                res.setdefault("steps_skipped", []).append(name)
                continue
            print(f"[v24-gate] step {name} ...", flush=True)
            fn()
            res["steps_passed"].append(name)
        for k, p in bins.items():
            need(sha256_file(p) == shas[k], f"{k} changed during the gate")
        if LIBSWG_SEEN:
            res["libswg_build_commit"] = check_build_provenance(head)
        else:
            need(args.skip, "no hosted binary ran (provenance of the build commit unknown)")
        res["pass"] = (not dirty) and not args.skip
    except (GateError, OSError, subprocess.SubprocessError, ValueError, KeyError, TypeError) as ex:
        res["error"] = f"{type(ex).__name__}: {ex}"
        res["pass"] = False
    res.pop("_san", None)
    res["git_head_end"] = git("rev-parse", "HEAD").strip()
    dirty_end = git("status", "--porcelain", "--untracked-files=no").strip() != ""
    if res["git_head_end"] != head or dirty_end != dirty:
        res["pass"] = False
        res["error"] = (res["error"] or "") + " | HEAD or tree changed during the gate"
    res["wall_s"] = round(time.monotonic() - t0, 1)
    shutil.rmtree(work, ignore_errors=True)
    atomic_dump_json(res, gate_json)
    print(f"[v24-gate] pass={res['pass']} steps={res['steps_passed']} error={res['error']}", flush=True)
    return 0 if res["pass"] is True else 1


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("selftest")
    mk = sub.add_parser("mkdecks")
    mk.add_argument("--oracle", required=True)
    mk.add_argument("--work", required=True)
    g = sub.add_parser("gate")
    g.add_argument("--build-cpu", required=True)
    g.add_argument("--build-cuda", required=True)
    g.add_argument("--oracle", required=True)
    g.add_argument("--mode", choices=("val", "release"), required=True)
    g.add_argument("--pre-flip", action="store_true", help="--mode release before the Wave-2 grid.type flip")
    g.add_argument("--out", required=True)
    g.add_argument("--gpu-run", required=True)
    g.add_argument("--compute-sanitizer", required=True)
    g.add_argument("--nvcc", required=True)
    g.add_argument("--cuobjdump", required=True)
    g.add_argument("--allow-dirty", action="store_true", help="development runs only: the verdict stays FAIL")
    g.add_argument("--skip", action="append", default=[], help="development runs only: the verdict stays FAIL")
    a = ap.parse_args()
    for k in ("oracle", "build_cpu", "build_cuda", "gpu_run", "compute_sanitizer", "nvcc", "cuobjdump"):
        if getattr(a, k, None):
            setattr(a, k, os.path.realpath(getattr(a, k)))
    if a.cmd == "selftest":
        return cmd_selftest(a)
    return cmd_mkdecks(a) if a.cmd == "mkdecks" else cmd_gate(a)


if __name__ == "__main__":
    sys.exit(main())
