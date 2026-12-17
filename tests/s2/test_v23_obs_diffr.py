#!/usr/bin/env python3
"""Portable promotion gate of lane v23-s2-obs-diffr: OBSTACLE (NUMOBS > 0) + DIFFRACTION (IDIFFR = 1) on the hosted
Stage-2 slice (S2Session) for SWAN_GPU v2.3.0, runnable unchanged on sm_61 (dev-host) and natively on sm_120 (Wave-2).

Sub-commands
  selftest                    scorer negative probes (no build, no GPU).
  mkdecks --oracle EXE        regenerate tests/s2/decks/v23_*/ (deterministic text) and pin the serial-oracle outputs of
                              every deck in tests/s2/decks/v23_manifest.json (oracle sha256 must be the pinned bbd80445).
  gate --build-cpu DIR --build-cuda DIR --oracle EXE --mode val|release --out DIR [--allow-dirty]
                              the pre-registered gate (writes DIR/gate.json atomically; exit 0 only on pass).

Gate steps (case by case: stage -> run -> compare -> delete; every step fails closed):
  provenance   git HEAD + clean tree, sha256 of every binary used, pinned oracle identity, deck/input sha256 vs manifest.
  cubin        offline nvcc of src/s2/s2_exec_cuda.cu for sm_61 AND sm_120: 0 warnings, 0 spill bytes, 0 stack/lmem
               (tests/s2/run_s2_gate.py check_cubin_arch); cuobjdump: 0 PTX in every CUDA DSO (no run-time JIT).
  parity       [val] every v23 deck through val/host/swangpu with SWG_ADMIT=implemented SWG_FALLBACK=none on the CPU and the
               CUDA backend vs a live run of the pinned serial oracle: every output byte-identical (PRINT modulo line 3),
               oracle outputs == manifest pins, every dispatch slice=s2 / backend / advance_status=0 / uncovered=0, the
               pre-registered effective options (run record) and branch witnesses (obst_cross > 0 on obstacle decks,
               diffrac_passes > 0 on diffraction decks).
               [release] the release host/swangpu (no hooks) of both builds: while features.yaml keeps
               obstacles.numobs / diffraction.idiffr gpu-implemented every deck is refused at the gate (-4, no outputs,
               Fortran fallback byte-identical); once both rows are gpu-validated every deck must be admitted by the s2
               slice (binary=release, admission=gpu-validated) and be byte-identical to the oracle.
  capsule      [val] SWG_CAPSULE dump of every deck -> CUDA test_s2_exec --capsule --hot --perms 3: CPU + CUDA AC2 == oracle
               hotfile, CUDA == CPU on AC2 and COMPDA, 3 permuted-within-level seeds 0 diffs on AC2 + COMPDA, design §4.1
               read-version audit 0 mismatches.
  mutants      [val] live S2Mutant 8 (kS2MutDifObsQcm: obstacle OBREDF + diffraction perturbation) on test_s2_exec_val
               killed on an OBSTACLE deck and a DIFFRACTION deck (rc 1, CPU and CUDA AC2 differ from the oracle hotfile).
  sanitizers   [val] compute-sanitizer memcheck + racecheck + synccheck on test_s2_exec --capsule of the small combined
               deck v23_san_obs_diffr: 0 errors / 0 hazards / 0 errors, inner parity JSON pass.
  negatives    s2_release_admissible matrix (test_s2_session + test_s2_session_release V23a-d output);
               leak probes: release host/swangpu on non-obstacle/non-diffraction Stage-2 decks never runs the s2 slice;
               rel_prod: val_prod/host/swangpu refuses the v23 decks (-4) even with SWG_ADMIT=implemented.
  ctest        [val] ctest -R "s2|m0" of the CPU and the CUDA build.

Scorer self-test (critic Pass-1 A3/A4; `selftest` sub-command, also run at the start of every gate): concatenated
fail+clean sanitizer logs in both orders, a missing banner or a duplicated clean summary, an abandonment reason with
obst_msgerr=0 / absent / another counter set, and a non-zero `cuobjdump --list-ptx` exit are all rejected.
"""
import argparse
import os
import re
import shutil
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
LANE = "v23-s2-obs-diffr"
DECKS_DIR = os.path.join(REPO_ROOT, "tests", "s2", "decks")
MANIFEST = os.path.join(DECKS_DIR, "v23_manifest.json")
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
VOLATILE = {"PRINT", "swaninit", "norm_end", "Errfile", "INPUT", "run.jsonl", "stdout.log", "stderr.log"}
PERMS = 3
V23B_MIN_NEGATIVES = 78  # 51 Pass-1 rows + 24 critic Pass-1 A1/A2 rows + 3 Q1 shape probes (test_s2_session.cpp V23b)
MUTANT_DIFOBS = 8  # kS2MutDifObsQcm (src/s2/s2_model.h)


class GateError(RuntimeError):
    pass


def need(cond, msg):
    if not cond:
        raise GateError(msg)


# ====================================================================================================== strict scorers
# critic Pass-1 A3: a genuine REFLTST abandonment of the s2 slice. The prefix is written only by S2Session::solve
# (src/abi/s2_session.cpp; the run record keeps "solve": null on an abandoned dispatch, the ABI convention), every
# fail-closed counter appears exactly once, obst_msgerr > 0 and all the others are 0.
S2_ABANDON_PREFIX = "s2 executor hit a fail-closed counter ("
S2_OTHER_COUNTERS = ("uncovered", "qcm", "st6", "xnl", "setup", "drag")


def parse_obst_abandon(reason, label="abandonment"):
    need(type(reason) is str and reason.startswith(S2_ABANDON_PREFIX), f"{label}: not an s2 abandonment: {reason!r}")
    vals = {}
    for k in S2_OTHER_COUNTERS + ("obst_msgerr",):
        m = re.findall(r"(?<![A-Za-z0-9_])" + k + r"=(\d+)(?![0-9])", reason)
        need(len(m) == 1, f"{label}: counter {k} appears {len(m)} times: {reason!r}")
        vals[k] = int(m[0])
    need(all(vals[k] == 0 for k in S2_OTHER_COUNTERS), f"{label}: another fail-closed counter is set: {vals}")
    need(vals["obst_msgerr"] > 0, f"{label}: obst_msgerr={vals['obst_msgerr']} (not a REFLTST abandonment)")
    need("Kt^2 + Kr^2 > 1" in reason, f"{label}: REFLTST explanation missing: {reason!r}")
    return vals["obst_msgerr"]


# critic Pass-1 A4: compute-sanitizer logs. Exactly one summary line of the tool's own kind, all zero; every other
# summary line in the log zero as well; no individual error / hazard / warning / leak report anywhere.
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


def require_release_rows_validated(numobs_ok, idiffr_ok):
    """Critique #12 #3: in --mode release, NEVER derive expectation passively from YAML; BOTH rows MUST be validated."""
    need(numobs_ok is True and idiffr_ok is True,
         f"--mode release requires BOTH obstacles.numobs=>0 (got {numobs_ok!r}) and diffraction.idiffr=1 "
         f"(got {idiffr_ok!r}) to be gpu-validated in features.yaml (refusing vacuous release gate)")


def require_nonvacuous_release_summary(rows, decks):
    """Verify post-flip release executed obstacle-only, diffraction-only, combined, and fail-closed decks (0 gate refusals)."""
    need(len(rows) == 2 * len(decks) and len(decks) >= 9, f"release row count {len(rows)} != 2*{len(decks)}")
    gate_refusals = [r for r in rows if r.get("admitted") is not True]
    need(not gate_refusals, f"release mode had {len(gate_refusals)} unexpected gate refusals: {gate_refusals[:3]}")
    solved_decks = {r["deck"] for r in rows if r.get("slice") == "s2" and r.get("admitted") is True}
    aband_decks = {r["deck"] for r in rows if r.get("abandoned") == "obst_msgerr" and r.get("admitted") is True}
    by_name = {d["name"]: d for d in decks}
    has_obs_only = any(by_name[n]["options"]["NUMOBS"] > 0 and by_name[n]["options"]["IDIFFR"] == 0 for n in solved_decks)
    has_dif_only = any(by_name[n]["options"]["NUMOBS"] == 0 and by_name[n]["options"]["IDIFFR"] == 1 for n in solved_decks)
    has_combined = any(by_name[n]["options"]["NUMOBS"] > 0 and by_name[n]["options"]["IDIFFR"] == 1 for n in solved_decks)
    need(has_obs_only and has_dif_only and has_combined,
         f"release mode missing required deck classes: obs_only={has_obs_only} dif_only={has_dif_only} combined={has_combined}")
    need("v23_obs_refl_ktkr_gt1" in aband_decks, f"release mode missing obst_msgerr abandonment deck: {aband_decks}")
    return {"admitted_solves": sum(1 for r in rows if r.get("slice") == "s2"),
            "admitted_abandons": sum(1 for r in rows if r.get("abandoned") == "obst_msgerr"),
            "gate_refusals": 0}


def scorer_selftest():
    """Negative probes of the strict scorers (critic Pass-1 A3/A4 + Critique #12 #3): every bad probe rejected, clean kept."""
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
    race_bad = hdr + ("========= Error: Race reported between Write access at 0x10 and Read access at 0x20\n"
                      "========= RACECHECK SUMMARY: 3 hazards displayed (3 errors, 0 warnings)\n")
    race_bad_quiet = hdr + "========= RACECHECK SUMMARY: 3 hazards displayed (3 errors, 0 warnings)\n"
    mem_bad_quiet = hdr + "========= ERROR SUMMARY: 2 errors\n"
    ok_reason = (S2_ABANDON_PREFIX + "uncovered=0, qcm=0, st6=0, xnl=0, setup=0, drag=0, obst_msgerr=22: SWAN writes "
                 "MSGERR/PRINT inside the sweep (Kt^2 + Kr^2 > 1, swanser.ftn:3427))")
    dummy_decks = deck_specs()
    good_rel_rows = []
    for d in dummy_decks:
        for tag in ("cpu_release", "cuda_release"):
            if d.get("refuse"):
                good_rel_rows.append({"deck": d["name"], "binary": tag, "admitted": True, "abandoned": d["refuse"]})
            else:
                good_rel_rows.append({"deck": d["name"], "binary": tag, "admitted": True, "slice": "s2"})
    vacuous_rel_rows = [{"deck": d["name"], "binary": tag, "admitted": False, "advance_status": -4}
                        for d in dummy_decks for tag in ("cpu_release", "cuda_release")]
    probes = {
        "memcheck_clean_kept": not rejects(score_sanitizer_log, "memcheck", mem_ok),
        "synccheck_clean_kept": not rejects(score_sanitizer_log, "synccheck", mem_ok),
        "racecheck_clean_kept": not rejects(score_sanitizer_log, "racecheck", race_ok),
        "memcheck_fail_then_clean": rejects(score_sanitizer_log, "memcheck", mem_bad_quiet + mem_ok),
        "memcheck_clean_then_fail": rejects(score_sanitizer_log, "memcheck", mem_ok + mem_bad_quiet),
        "memcheck_report_line": rejects(score_sanitizer_log, "memcheck", mem_bad + mem_ok),
        "memcheck_duplicate_clean": rejects(score_sanitizer_log, "memcheck", mem_ok + mem_ok),
        "memcheck_leak": rejects(score_sanitizer_log, "memcheck",
                                 hdr + "========= LEAK SUMMARY: 26504 bytes leaked in 1 allocations\n"
                                 "========= ERROR SUMMARY: 0 errors\n"),
        "racecheck_fail_then_clean": rejects(score_sanitizer_log, "racecheck", race_bad_quiet + race_ok),
        "racecheck_clean_then_fail": rejects(score_sanitizer_log, "racecheck", race_ok + race_bad_quiet),
        "racecheck_report_line": rejects(score_sanitizer_log, "racecheck", race_bad + race_ok),
        "racecheck_duplicate_clean": rejects(score_sanitizer_log, "racecheck", race_ok + race_ok),
        "no_banner": rejects(score_sanitizer_log, "memcheck", "========= ERROR SUMMARY: 0 errors\n"),
        "empty_log": rejects(score_sanitizer_log, "synccheck", ""),
        "abandon_ok_kept": not rejects(parse_obst_abandon, ok_reason),
        "abandon_obst_msgerr_0": rejects(parse_obst_abandon, ok_reason.replace("obst_msgerr=22", "obst_msgerr=0")
                                         .replace("uncovered=0", "uncovered=1")),
        "abandon_obst_msgerr_absent": rejects(parse_obst_abandon, S2_ABANDON_PREFIX + "uncovered=1, qcm=0, st6=0, "
                                              "xnl=0, setup=0, drag=0)"),
        "abandon_other_counter": rejects(parse_obst_abandon, ok_reason.replace("uncovered=0", "uncovered=1")),
        "abandon_duplicate_key": rejects(parse_obst_abandon, ok_reason.replace("drag=0,", "drag=0, obst_msgerr=0,")),
        "abandon_not_s2": rejects(parse_obst_abandon, "obst_msgerr=22 Kt^2 + Kr^2 > 1"),
        "list_ptx_clean_kept": not rejects(score_list_ptx, "probe", sys.executable, 0, "", ""),
        "list_ptx_rc_nonzero": rejects(score_list_ptx, "probe", sys.executable, 1, "", "cuobjdump fatal"),
        "list_ptx_missing_dso": rejects(score_list_ptx, "probe", os.path.join(REPO_ROOT, "no_such.so"), 0, "", ""),
        "list_ptx_entry": rejects(score_list_ptx, "probe", sys.executable, 0, "PTX file 1: x.sm_61.ptx\n", ""),
        "rel_rows_both_ok": not rejects(require_release_rows_validated, True, True),
        "rel_rows_neither": rejects(require_release_rows_validated, False, False),
        "rel_rows_numobs_only": rejects(require_release_rows_validated, True, False),
        "rel_rows_idiffr_only": rejects(require_release_rows_validated, False, True),
        "rel_summary_ok": not rejects(require_nonvacuous_release_summary, good_rel_rows, dummy_decks),
        "rel_summary_vacuous_rejected": rejects(require_nonvacuous_release_summary, vacuous_rel_rows, dummy_decks),
    }
    bad = sorted(k for k, v in probes.items() if v is not True)
    need(not bad, f"scorer self-test failed: {bad}")
    return {"probes": len(probes), "failed": 0}


def cmd_selftest(_args):
    r = scorer_selftest()
    print(f"[v23 selftest] {r['probes']} scorer probes, 0 failed", flush=True)
    return 0


# ====================================================================================================== decks
def grid_text(nx, ny, fn):
    return "".join(" ".join(f"{fn(ix, iy):.3f}" for ix in range(nx)) + "\n" for iy in range(ny))


NXP, NYP, DXY = 49, 37, 25.0   # 48 x 36 meshes of 25 m: 1200 m x 900 m


def shelf(ix, iy):
    # plane shelf 14 m (west, wave boundary) -> 3 m (east), gentle alongshore undulation
    x = ix * DXY
    return 14.0 - 11.0 * x / 1200.0 + 0.6 * ((iy % 6) - 2.5) / 2.5


def jetty(ix, iy):
    # shelf with a land jetty (dry, -2 m) at x = 600..625 m, open gap y = 450..500 m
    y = iy * DXY
    if ix in (24, 25) and not (450.0 <= y <= 500.0):
        return -2.0
    return shelf(ix, iy)


def small(ix, iy):
    return 10.0 - 6.0 * ix / 15.0


HEAD = "$ lane v23-s2-obs-diffr (SWAN_GPU v2.3.0 OBSTACLE + DIFFRACTION promotion): {what}\n$\n"
GRID = ("CGRID REG 0. 0. 0. 1200. 900. 48 36 CIRCLE 36 0.05 1.0 24\n"
        "INPGRID BOTTOM REG 0. 0. 0. 48 36 25. 25.\n"
        "READINP BOTTOM 1. '{bot}' 3 0 FREE\n")
BOUND = ("BOUND SHAPESPEC JONSWAP 3.3 PEAK DSPR DEGREES\n"
         "BOUNDSPEC SIDE W CCW CONSTANT PAR 1.8 8.0 10. 20.\n")
OUT = ("POINTS 'P' 650. 450. 760. 450. 780. 700. 1100. 300.\n"
       "BLOCK 'COMPGRID' NOHEAD 'v23.mat' LAYOUT 3 XP YP DEP HS TM01 RTP DIR DSPR{qb}\n"
       "TABLE 'P' HEAD 'v23.tab' XP YP DEP HS TM01 RTP DIR DSPR\n"
       "SPEC 'P' SPEC2D 'v23.spc'\n"
       "COMPUTE\n"
       "HOTFILE 'swg_final.hot' UNFORMATTED\n"
       "STOP\n")
NUM = "NUM STOPC 0.005 0.01 0.005 99.5 STAT 15\n"
HARBOR = ("OBSTACLE TRANS 0.1 REFL 0.5 RSPEC LINE 762. 910. 762. 520. 862. 520.\n"
          "OBSTACLE DAM 0.5 2.6 0.15 REFL 0.4 RDIFF 1 LINE 762. -10. 762. 380. 862. 380.\n")


def deck_specs():
    """(name, title, bot file, bot fn, INPUT text, pre-registered effective options, witnesses)."""
    out = []

    def add(name, what, bot, fn, body, opts, wit):
        out.append({"name": name, "bot": bot, "botfn": fn, "input": f"PROJ '{name[:16]}' 'V23'\n" +
                    HEAD.format(what=what) + body, "options": opts, "witness": wit})

    for prop, psc in (("BSBT", 1), ("SORDUP", 2)):
        add(f"v23_obs_trans_refl_{prop.lower()}",
            f"breakwater TRANS 0.35 + REFL RSPEC and groyne TRANS 0.6 + REFL RDIFF, GEN3 WESTH + BREAKING + "
            f"FRICTION JONSWAP + DIA, PROP {prop}", "v23_shelf.bot", shelf,
            GRID.format(bot="v23_shelf.bot") + "WIND 12. 20.\n" + BOUND +
            "GEN3 WESTH\nBREAKING\nFRICTION JONSWAP\nQUADRUPL\n"
            "OBSTACLE TRANS 0.35 REFL 0.4 RSPEC LINE 712. 180. 712. 620.\n"
            "OBSTACLE TRANS 0.6 REFL 0.2 RDIFF 2 LINE 880. 430. 1010. 790.\n" +
            ("PROP BSBT\n" if prop == "BSBT" else "") + NUM + OUT.format(qb=" QB"),  # SORDUP: stationary default
            {"NUMOBS": 2, "IDIFFR": 0, "PROPSC": psc, "IWIND": 5, "IWCAP": 7, "IQUAD": 2, "ITRIAD": 0, "ISURF": 1,
             "IBOT": 1, "ICOND": 0}, ["obst_cross"])
    for fric, ibot, extra, opts_x in (
            ("COLLINS 0.015", 2, "GEN3 WESTH\nWIND 10. 0.\nBREAKING\nQUADRUPL\n",
             {"IWIND": 5, "IWCAP": 7, "IQUAD": 2, "ISURF": 1, "ICOND": 0}),
            ("MADSEN 0.05", 3, "INIT ZERO\nOFF BREA\nOFF QUAD\n",
             {"IWIND": 0, "IWCAP": 7, "IQUAD": 0, "ISURF": 0, "ICOND": 3})):
        name = "v23_obs_dam_multi_" + fric.split()[0].lower()
        opts = {"NUMOBS": 4, "IDIFFR": 0, "PROPSC": 2, "ITRIAD": 0, "IBOT": ibot}
        opts.update(opts_x)
        add(name, f"4 obstacles: submerged DAM GODA, TRANS + REFL RDIFF + RFD (frequency-dependent), TRANS + "
            f"FREEBOARD, TRANS + FREEBOARD QUAY; FRICTION {fric}", "v23_shelf.bot", shelf,
            GRID.format(bot="v23_shelf.bot") + BOUND + extra + f"FRICTION {fric}\n"
            "OBSTACLE DAM -1.0 2.6 0.15 LINE 512. 80. 512. 420.\n"
            "OBSTACLE TRANS 0.2 REFL 0.5 RDIFF 2 RFD 0.565 0.75 -21. 0.066 LINE 812. 160. 812. 560.\n"
            "OBSTACLE TRANS 0.4 REFL 0.3 FREE 0.8 1. 1. LINE 310. 612. 660. 712.\n"
            "OBSTACLE TRANS 0.2 REFL 0.6 FREE 1.2 1. 1. QUAY LINE 960. 662. 1110. 662.\n"
            + NUM + OUT.format(qb=" QB" if opts["ISURF"] == 1 else ""), opts, ["obst_cross"])
    add("v23_diffr_breakwater", "DIFFRACTION (Holthuijsen 2003) through the gap of a land jetty (dry cells), "
        "GEN3 WESTH + BREAKING + FRICTION JONSWAP, INIT DEFAULT", "v23_jetty.bot", jetty,
        GRID.format(bot="v23_jetty.bot") + "WIND 10. 0.\n" + BOUND + "INIT DEFAULT\n"
        "GEN3 WESTH\nBREAKING\nFRICTION JONSWAP\nDIFFRAC 1 0.2 5 1\n" + NUM + OUT.format(qb=" QB"),
        {"NUMOBS": 0, "IDIFFR": 1, "PROPSC": 1, "IWIND": 5, "IWCAP": 7, "IQUAD": 2, "ITRIAD": 0, "ISURF": 1,
         "IBOT": 1, "ICOND": 1}, ["diffrac_passes"])
    add("v23_obs_diffr_harbor", "harbor: L-shaped rubble breakwater (TRANS 0.1 + REFL RSPEC) and emerged DAM GODA "
        "+ REFL RDIFF around the entrance + DIFFRACTION + GEN3 WESTH + BREAKING + FRICTION JONSWAP + DIA + TRIAD "
        "(DCTA)", "v23_shelf.bot", shelf,
        GRID.format(bot="v23_shelf.bot") + "WIND 12. 20.\n" + BOUND +
        "GEN3 WESTH\nBREAKING\nFRICTION JONSWAP\nQUADRUPL\nTRIAD\n" + HARBOR + "DIFFRAC 1 0.2 5 1\n" + NUM +
        OUT.format(qb=" QB"),
        {"NUMOBS": 2, "IDIFFR": 1, "PROPSC": 1, "IWIND": 5, "IWCAP": 7, "IQUAD": 2, "ITRIAD": 5, "ISURF": 1,
         "IBOT": 1, "ICOND": 0}, ["obst_cross", "diffrac_passes"])
    add("v23_obs_diffr_harbor_lta", "harbor of v23_obs_diffr_harbor with TRIAD LTA, PROP BSBT, INIT PAR, no "
        "bottom friction", "v23_shelf.bot", shelf,
        GRID.format(bot="v23_shelf.bot") + "WIND 12. 20.\n" + BOUND + "INIT PAR 1.0 8. 10. 20.\n"
        "GEN3 WESTH\nBREAKING\nQUADRUPL\nTRIAD LTA\n" + HARBOR + "DIFFRAC 1 0.2 5 1\nPROP BSBT\n" + NUM +
        OUT.format(qb=" QB"),
        {"NUMOBS": 2, "IDIFFR": 1, "PROPSC": 1, "IWIND": 5, "IWCAP": 7, "IQUAD": 2, "ITRIAD": 1, "ISURF": 1,
         "IBOT": 0, "ICOND": 2}, ["obst_cross", "diffrac_passes"])
    # fail-closed fixture: a deeply submerged DAM GODA (Kt -> 1 in low waves) with reflection makes SWAN's REFLECT
    # REFLTST fail at run time (swanser.ftn:3719-3725): MSGERR(3, 'Kt^2 + Kr^2 > 1') + one PRINT line per point inside
    # the sweep, Errfile, and error level 3 suppresses the HOTFILE. The hosted s2 solve must abandon (obst_msgerr) and
    # the Fortran fallback must reproduce the oracle byte for byte.
    add("v23_obs_refl_ktkr_gt1", "fail-closed fixture: submerged DAM GODA + REFL RDIFF, Kt^2 + Kr^2 > 1 at run time "
        "(SWTRCF REFLTST MSGERR inside the sweep)", "v23_shelf.bot", shelf,
        GRID.format(bot="v23_shelf.bot") + BOUND + "GEN3 WESTH\nWIND 10. 0.\nBREAKING\nQUADRUPL\n"
        "FRICTION COLLINS 0.015\n"
        "OBSTACLE DAM -2.0 2.6 0.15 REFL 0.3 RDIFF 2 LINE 512. 80. 512. 420.\n" + NUM + OUT.format(qb=" QB"),
        {"NUMOBS": 1, "IDIFFR": 0, "PROPSC": 2, "IWIND": 5, "IWCAP": 7, "IQUAD": 2, "ITRIAD": 0, "ISURF": 1,
         "IBOT": 2, "ICOND": 0}, [])
    out[-1]["refuse"] = "obst_msgerr"
    # small combined deck for compute-sanitizer (memcheck / racecheck / synccheck are 10-100x slower)
    out.append({"name": "v23_san_obs_diffr", "bot": "v23_small.bot", "botfn": small, "small": True,
                "input": "PROJ 'v23san' 'V23'\n" + HEAD.format(
                    what="small OBSTACLE + DIFFRACTION + GEN3 WESTH + BREAKING + FRICTION + DIA + TRIAD deck for "
                         "compute-sanitizer") +
                "CGRID REG 0. 0. 0. 375. 275. 15 11 CIRCLE 12 0.05 0.8 10\n"
                "INPGRID BOTTOM REG 0. 0. 0. 15 11 25. 25.\n"
                "READINP BOTTOM 1. 'v23_small.bot' 3 0 FREE\n"
                "WIND 10. 10.\nBOUND SHAPESPEC JONSWAP 3.3 PEAK DSPR DEGREES\n"
                "BOUNDSPEC SIDE W CCW CONSTANT PAR 1.2 7.0 10. 20.\n"
                "GEN3 WESTH\nBREAKING\nFRICTION JONSWAP\nQUADRUPL\nTRIAD\n"
                "OBSTACLE TRANS 0.3 REFL 0.4 RSPEC LINE 212. -10. 212. 120.\n"
                "OBSTACLE TRANS 0.5 REFL 0.2 RDIFF 2 LINE 212. 180. 212. 290.\n"
                "DIFFRAC 1 0.2 5 1\nNUM STOPC 0.005 0.01 0.005 99.5 STAT 4\n"
                "BLOCK 'COMPGRID' NOHEAD 'v23.mat' LAYOUT 3 XP YP DEP HS TM01 RTP DIR DSPR QB\n"
                "COMPUTE\nHOTFILE 'swg_final.hot' UNFORMATTED\nSTOP\n",
                "options": {"NUMOBS": 2, "IDIFFR": 1, "PROPSC": 1, "IWIND": 5, "IWCAP": 7, "IQUAD": 2, "ITRIAD": 5,
                            "ISURF": 1, "IBOT": 1, "ICOND": 0},
                "witness": ["obst_cross", "diffrac_passes"]})
    return out


def scope_negative_specs():
    """critic Pass-1 A1/A2: real decks OUTSIDE the release scope (pre-registered here; no oracle pin needed: the release
    scope must refuse them before any solve). Their val capsules are replayed through the release-scope session
    (test_s2_session_release --release-refuse-caps): strict load ok, s2_release_admissible refuses with `why`, the
    release-scope session refuses with `why`."""
    out = []
    q1 = "WIND 12. 20.\n" + BOUND + "GEN3 WESTH\nOFF BREA\nFRICTION JONSWAP\nQUADRUPL\n"
    obst = "OBSTACLE TRANS 0.35 REFL 0.4 RSPEC LINE 712. 180. 712. 620.\n"
    diffr = "DIFFRAC 1 0.2 5 1\n"
    full = "WIND 12. 20.\n" + BOUND + "GEN3 WESTH\nBREAKING\nFRICTION JONSWAP\nQUADRUPL\n"

    def add(name, what, bot, fn, body, why):
        out.append({"name": name, "bot": bot, "botfn": fn, "why": why,
                    "input": f"PROJ '{name[:16]}' 'V23N'\n" + HEAD.format(what="scope negative: " + what) + body})

    shelf_grid = GRID.format(bot="v23_shelf.bot")
    add("v23n_q1_obs", "GEN3 WESTH + OFF BREA + OBSTACLE (limiter on, oracle quirk Q1)", "v23_shelf.bot", shelf,
        shelf_grid + q1 + obst + "PROP BSBT\n" + NUM + OUT.format(qb=""), "oracle quirk Q1")
    add("v23n_q1_diffr", "GEN3 WESTH + OFF BREA + DIFFRAC (limiter on, oracle quirk Q1)", "v23_shelf.bot", shelf,
        shelf_grid + q1 + diffr + NUM + OUT.format(qb=""), "oracle quirk Q1")
    add("v23n_q1_obs_diffr", "GEN3 WESTH + OFF BREA + OBSTACLE + DIFFRAC (limiter on, oracle quirk Q1)",
        "v23_shelf.bot", shelf, shelf_grid + q1 + obst + diffr + NUM + OUT.format(qb=""), "oracle quirk Q1")
    add("v23n_biph3_off_sources", "TRIAD BIPH DEWIT + OFF SOURCES + OBSTACLE (ITRIAD = 0, IBIPH = 3: SWBIPM)",
        "v23_shelf.bot", shelf, shelf_grid + BOUND + "TRIAD BIPH DEWIT 0.5\nOFF SOURCES\n" + obst + NUM +
        OUT.format(qb=""), "IBIPH not in {0, 1}")
    add("v23n_all_dry", "all-dry grid + OBSTACLE (SWSTPC wet count 0)", "v23n_dry.bot", lambda ix, iy: -2.0,
        GRID.format(bot="v23n_dry.bot") + full + obst + NUM + OUT.format(qb=" QB"), "no wet grid point")
    add("v23n_agrow", "GEN3 WESTH AGROW + OBSTACLE (SWIND0 linear growth)", "v23_shelf.bot", shelf,
        shelf_grid + "WIND 12. 20.\n" + BOUND + "GEN3 WESTH AGROW\nBREAKING\nFRICTION JONSWAP\nQUADRUPL\n" + obst +
        NUM + OUT.format(qb=" QB"), "PWIND(31) > 1e-20")
    add("v23n_alpc", "30 degree rotated grid + DIFFRAC (ALPC != 0)", "v23_shelf.bot", shelf,
        GRID.replace("CGRID REG 0. 0. 0.", "CGRID REG 0. 0. 30.").replace("INPGRID BOTTOM REG 0. 0. 0.",
                                                                          "INPGRID BOTTOM REG 0. 0. 30.")
        .format(bot="v23_shelf.bot") + full + diffr + NUM + OUT.format(qb=" QB"), "ALPC != 0")
    return out


def run_cmd(cmd, cwd=None, env=None, timeout_s=600):
    t0 = time.monotonic()
    p = subprocess.run(cmd, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                       errors="replace", timeout=timeout_s, check=False)
    return p.returncode, p.stdout, p.stderr, time.monotonic() - t0


def outputs_of(d, inputs):
    skip = VOLATILE | set(inputs)
    return sorted(f for f in os.listdir(d) if os.path.isfile(os.path.join(d, f)) and f not in skip
                  and not f.endswith(".swgc"))


def cmd_mkdecks(args):
    need(sha256_file(args.oracle) == PINNED_ORACLE_SHA256, "oracle sha256 != pinned bbd80445")
    work = os.path.realpath(args.work)
    os.makedirs(work, exist_ok=True)
    man = {"lane": LANE, "oracle_exe_sha256": PINNED_ORACLE_SHA256, "decks": []}
    for spec in deck_specs():
        ddir = os.path.join(DECKS_DIR, spec["name"])
        os.makedirs(ddir, exist_ok=True)
        nx, ny = (16, 12) if spec.get("small") else (NXP, NYP)
        with open(os.path.join(ddir, spec["bot"]), "w", newline="\n") as f:
            f.write(grid_text(nx, ny, spec["botfn"]))
        with open(os.path.join(ddir, "INPUT.swn"), "w", newline="\n") as f:
            f.write(spec["input"])
        run = os.path.join(work, spec["name"])
        if os.path.isdir(run):
            shutil.rmtree(run)
        os.makedirs(run)
        shutil.copy2(os.path.join(ddir, "INPUT.swn"), os.path.join(run, "INPUT"))
        shutil.copy2(os.path.join(ddir, spec["bot"]), os.path.join(run, spec["bot"]))
        rc, _, err, wall = run_cmd([args.oracle], cwd=run, timeout_s=1800)
        with open(os.path.join(run, "PRINT"), errors="replace") as f:
            ptxt = f.read()
        if spec.get("refuse"):
            # the fixture must really take the SWAN branch it pins: REFLTST severe error, no HOTFILE
            need(rc == 0 and "Kt^2 + Kr^2 > 1 in grid point" in ptxt and
                 os.path.exists(os.path.join(run, "Errfile")) and
                 not os.path.exists(os.path.join(run, "swg_final.hot")), f"{spec['name']}: REFLTST branch not taken")
        else:
            need(rc == 0 and os.path.isfile(os.path.join(run, "swg_final.hot")),
                 f"{spec['name']}: oracle rc={rc} {err}")
            need(not os.path.exists(os.path.join(run, "Errfile")), f"{spec['name']}: oracle wrote an Errfile")
            need("** Error" not in ptxt and "Severe error" not in ptxt,
                 f"{spec['name']}: oracle PRINT reports an error")
        outs = {o: sha256_file(os.path.join(run, o)) for o in outputs_of(run, [spec["bot"]])}
        need(bool(spec.get("refuse")) or "swg_final.hot" in outs, f"{spec['name']}: no hotfile")
        rel = os.path.relpath(ddir, REPO_ROOT)
        man["decks"].append({
            "name": spec["name"], "deck": rel + "/INPUT.swn",
            "deck_sha256": sha256_file(os.path.join(ddir, "INPUT.swn")),
            "inputs": [{"name": spec["bot"], "src": rel + "/" + spec["bot"],
                        "sha256": sha256_file(os.path.join(ddir, spec["bot"]))}],
            "options": spec["options"], "witness": spec["witness"], "small": bool(spec.get("small")),
            "refuse": spec.get("refuse"),
            "outputs": outs, "oracle_s": round(wall, 2)})
        print(f"[v23 mkdecks] {spec['name']}: oracle {wall:.1f} s, {len(outs)} outputs", flush=True)
        shutil.rmtree(run)
    man["deck_count"] = len(man["decks"])
    atomic_dump_json(man, MANIFEST)
    return 0


# ====================================================================================================== gate helpers
def safe_rmtree(path, root):
    real, rroot = os.path.realpath(path), os.path.realpath(root)
    need(real.startswith(rroot + os.sep) and real != rroot, f"refusing to delete {path} outside {root}")
    if os.path.lexists(real):
        shutil.rmtree(real)


def load_manifest():
    man = load_strict(MANIFEST)
    need(man.get("oracle_exe_sha256") == PINNED_ORACLE_SHA256, "v23 manifest oracle != pinned")
    decks = man.get("decks")
    specs = {s["name"]: s for s in deck_specs()}
    need(type(decks) is list and len(decks) == len(specs) and man.get("deck_count") == len(specs),
         "v23 manifest deck census != pre-registered deck_specs()")
    for e in decks:
        sp = specs.get(e.get("name"))
        need(sp is not None, f"unregistered deck {e.get('name')}")
        need(e.get("options") == sp["options"] and e.get("witness") == sp["witness"],
             f"{e['name']}: manifest options/witness differ from the pre-registered table")
        for k in ("deck_sha256",):
            need(type(e.get(k)) is str and SHA256_RE.match(e[k]), f"{e['name']}: {k}")
        need(e.get("refuse") == sp.get("refuse"), f"{e['name']}: manifest refuse differs from the pre-registered table")
        need(type(e.get("outputs")) is dict and len(e["outputs"]) > 0 and
             (("swg_final.hot" in e["outputs"]) != bool(e.get("refuse"))), f"{e['name']}: outputs")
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
    for f in ("Errfile",):
        pa, pb = os.path.join(ora, f), os.path.join(run, f)
        need(os.path.exists(pa) == os.path.exists(pb), f"{label}: {f} presence differs from the serial oracle")
        if os.path.exists(pa):
            need(sha256_file(pa) == sha256_file(pb), f"{label}: {f} differs from the serial oracle")
    for f in a:
        need(sha256_file(os.path.join(ora, f)) == sha256_file(os.path.join(run, f)),
             f"{label}: {f} differs from the serial oracle")
    need(print_body(os.path.join(ora, "PRINT")) == print_body(os.path.join(run, "PRINT")),
         f"{label}: PRINT differs from the serial oracle (modulo line 3 and SWG notes)")
    return {"files": a, "diff_files": 0, "print_equal": True}


def run_oracle(oracle, d, e):
    unlink_stale(os.path.join(d, "swg_final.hot"))
    rc, _, err, wall = run_cmd([oracle], cwd=d, timeout_s=1800)
    need(rc == 0 and (os.path.isfile(os.path.join(d, "swg_final.hot")) or e.get("refuse")),
         f"{e['name']}: oracle rc={rc} {err[-300:]}")
    got = {o: sha256_file(os.path.join(d, o)) for o in outputs_of(d, [i["name"] for i in e["inputs"]])}
    need(got == e["outputs"], f"{e['name']}: live oracle outputs != manifest pins")
    return round(wall, 2)


def swangpu(args, binary, d, env_extra, gpu, label, timeout_s=1800):
    env = dict(os.environ)
    for k in ("SWG_ADMIT", "SWG_FALLBACK", "SWG_BACKEND", "SWG_CAPSULE", "SWG_CAPSULE_MAX", "SWG_RUN_RECORD"):
        env.pop(k, None)
    env.update(env_extra)
    env["SWG_RUN_RECORD"] = os.path.join(d, "run.jsonl")
    unlink_stale(env["SWG_RUN_RECORD"])
    cmd = [binary]
    if gpu:
        cmd = [args.gpu_run, "--label", LANE, "--timeout", str(timeout_s), "--"] + cmd
    rc, out, err, wall = run_cmd(cmd, cwd=d, env=env, timeout_s=timeout_s + 3600)
    need(rc == 0, f"{label}: swangpu rc={rc} {err[-400:]}")
    with open(env["SWG_RUN_RECORD"]) as f:
        recs = loads_jsonl_strict(f.read())
    need(len(recs) >= 2 and recs[0].get("type") == "run", f"{label}: malformed run record")
    return [r for r in recs if r.get("type") == "dispatch"], round(wall, 2)


def check_s2_solved(disp, e, backend, binary_kind, admission, label):
    need(len(disp) == 1, f"{label}: {len(disp)} dispatches (stationary deck: 1)")
    r = disp[0]
    s = r.get("solve")
    need(r.get("gpu_admitted") is True and r.get("advance_status") == 0 and r.get("backend") == backend,
         f"{label}: not solved on {backend}: {r.get('backend')} {r.get('reason')}")
    need(r.get("binary") == binary_kind and r.get("admission") == admission, f"{label}: binary/admission {r}")
    need(type(s) is dict and s.get("slice") == "s2" and s.get("stage") == "SOLVE", f"{label}: slice {s}")
    c = s.get("counters")
    need(type(c) is dict and c.get("uncovered") == 0, f"{label}: uncovered counter {c}")
    need(type(s.get("iterations")) is int and s["iterations"] > 0, f"{label}: iterations")
    opts = r.get("options")
    need(type(opts) is dict, f"{label}: no options in the run record")
    for k, v in e["options"].items():
        got = opts.get(k)
        need(type(got) is int and got == v, f"{label}: effective option {k}={got!r}, pre-registered {v!r}")
    for w in e["witness"]:
        need(type(c.get(w)) is int and c[w] > 0, f"{label}: branch witness {w}={c.get(w)!r} (not taken)")
    return {"iterations": s["iterations"], "witness": {w: c[w] for w in e["witness"]},
            "effective_options": {k: opts[k] for k in e["options"]}}


def feature_rows_validated():
    """(numobs_validated, idiffr_validated) from features.yaml (the rows Wave-2 flips together with gate.cpp)."""
    st = {}
    with open(os.path.join(REPO_ROOT, "features.yaml")) as f:
        for ln in f:
            m = re.match(r'\s*-\s*\{id:\s*(obstacles\.numobs|diffraction\.idiffr),\s*value:\s*"([^"]*)",\s*'
                         r'status:\s*([a-z-]+)', ln)
            if m:
                st[(m.group(1), m.group(2))] = m.group(3)
    need(("obstacles.numobs", ">0") in st and ("diffraction.idiffr", "1") in st, "features.yaml rows not found")
    return (st[("obstacles.numobs", ">0")] == "gpu-validated", st[("diffraction.idiffr", "1")] == "gpu-validated")


# ====================================================================================================== steps
def step_cubin(args, work, res):
    from tests.s2.run_s2_gate import check_cubin_arch  # noqa: E402 (same offline cubin check as the M-S2W1 gate)
    out = {"cubins": []}
    for arch in ("sm_61", "sm_120"):
        try:
            r = check_cubin_arch(args.nvcc, arch, work)
        except RuntimeError as ex:
            raise GateError(str(ex))
        out["cubins"].append(r)
    ptx = {}
    for tag, dso in (("cuda_release", os.path.join(args.build_cuda, "libswg_host.so")),
                     ("cuda_val", os.path.join(args.build_cuda, "val", "libswg_host.so"))):
        need(os.path.isfile(dso), f"{tag}: DSO missing {dso}")
        rc, so, se, _ = run_cmd([args.cuobjdump, "--list-ptx", dso], timeout_s=300)
        score_list_ptx(tag, dso, rc, so, se)  # critic Pass-1 A4: rc 0 required (fail closed on a cuobjdump error)
        rc2, so2, se2, _ = run_cmd([args.cuobjdump, "--list-elf", dso], timeout_s=300)
        archs = sorted(set(re.findall(r"sm_(\d+)", so2)))
        need(rc2 == 0 and len(archs) >= 1, f"{tag}: cuobjdump --list-elf rc={rc2} {se2[-200:]}")
        ptx[tag] = {"list_ptx_rc": rc, "ptx_entries": 0, "elf_archs": archs}
    out["dso_ptx"] = ptx
    res["cubin"] = out


def check_fail_closed(args, e, binary, gpu, be, ora, inputs, base, work, env, kind, label):
    """A deck whose SWAN run writes MSGERR/PRINT inside the sweep: admitted by the s2 slice, the solve is abandoned on
    the fail-closed counter (-4 with SWG_FALLBACK=none, no outputs) and the Fortran fallback equals the oracle."""
    info = {}
    for fb in ("none", "cpu"):
        d = os.path.join(base, f"{be}_{kind}_{fb}")
        clone(ora, d, inputs, work)
        disp, _ = swangpu(args, binary, d, dict(env, SWG_FALLBACK=fb), gpu, f"{label}[{fb}]")
        need(len(disp) == 1, f"{label}[{fb}]: dispatches {len(disp)}")
        r = disp[0]
        need(e["refuse"] == "obst_msgerr", f"{label}: unknown fail-closed kind {e['refuse']!r}")
        # critic Pass-1 A3: admitted by the gate (exact admission of this binary kind), abandoned by the s2 slice on a
        # parsed obst_msgerr > 0 with every other fail-closed counter 0 (never a substring match)
        want_adm = "gpu-validated" if kind == "release" else "gpu-implemented"
        need(r.get("gpu_admitted") is True and r.get("binary") == kind and r.get("admission") == want_adm,
             f"{label}[{fb}]: gpu_admitted/binary/admission {r.get('gpu_admitted')} {r.get('binary')} "
             f"{r.get('admission')} (want {kind}/{want_adm})")
        n_msgerr = parse_obst_abandon(r.get("reason"), f"{label}[{fb}]")
        need(r.get("solve") is None, f"{label}[{fb}]: an abandoned solve kept a solve record {r.get('solve')}")
        if fb == "none":
            need(r.get("advance_status") == -4 and not os.path.exists(os.path.join(d, "swg_final.hot"))
                 and not os.path.exists(os.path.join(d, "v23.mat")), f"{label}: advance {r.get('advance_status')}")
            need(type(r.get("error")) is str and r["error"].startswith("device solve abandoned and fallback=none: " +
                                                                        S2_ABANDON_PREFIX), f"{label}: error {r.get('error')}")
            info["fallback_none"] = {"advance_status": -4, "admission": want_adm, "obst_msgerr": n_msgerr,
                                     "reason": r.get("reason")}
        else:
            need(r.get("advance_status") == 1 and r.get("backend") == "fortran", f"{label}[cpu]: {r}")
            info["fallback_cpu"] = compare_dirs(ora, d, inputs, f"{label}[cpu]", need_hot=False)
    return info


def step_parity_val(args, bins, decks, work, res):
    rows = []
    for e in decks:
        base = os.path.join(work, "par_" + e["name"])
        ora = os.path.join(base, "ora")
        inputs = stage(e, ora, work)
        row = {"deck": e["name"], "oracle_s": run_oracle(args.oracle, ora, e), "backends": {}}
        if e.get("refuse"):
            for be, binary, gpu in (("cpu", bins["cpu_val"], False), ("cuda", bins["cuda_val"], True)):
                row["backends"][be] = check_fail_closed(args, e, binary, gpu, be, ora, inputs, base, work,
                                                        {"SWG_ADMIT": "implemented", "SWG_BACKEND": be},
                                                        "validation", f"{e['name']}[{be}]")
            safe_rmtree(base, work)
            print(f"[v23-gate] fail-closed {e['name']}: cpu+cuda abandoned ({e['refuse']}), Fortran fallback 0 diffs",
                  flush=True)
            rows.append(row)
            continue
        for be, binary, gpu in (("cpu", bins["cpu_val"], False), ("cuda", bins["cuda_val"], True)):
            d = os.path.join(base, be)
            clone(ora, d, inputs, work)
            disp, wall = swangpu(args, binary, d, {"SWG_ADMIT": "implemented", "SWG_FALLBACK": "none",
                                                   "SWG_BACKEND": be}, gpu, f"{e['name']}[{be}]")
            info = check_s2_solved(disp, e, be, "validation", "gpu-implemented", f"{e['name']}[{be}]")
            info.update(compare_dirs(ora, d, inputs, f"{e['name']}[{be}]"))
            info["wall_s"] = wall
            row["backends"][be] = info
        need(row["backends"]["cpu"]["witness"] == row["backends"]["cuda"]["witness"],
             f"{e['name']}: CPU and CUDA witness counters differ")
        safe_rmtree(base, work)
        print(f"[v23-gate] parity {e['name']}: cpu+cuda 0 diffs vs serial ({len(row['backends']['cpu']['files'])} "
              f"files, it={row['backends']['cpu']['iterations']}, {row['backends']['cpu']['witness']})", flush=True)
        rows.append(row)
    res["parity"] = rows


def hosted_scope_negative_specs():
    """All A1/A2 scope_negative_specs() PLUS spherical S2, diffraction LADDS, and diffraction nonstationary negatives
    tested directly through strict release host/swangpu (SWG_ADMIT=implemented ignored).
    Deterministic Fortran fallback parity (SWG_FALLBACK=cpu == serial) is checked on v23n_agrow (obstacle) and
    v23n_alpc (diffraction); v23n_q1_* intentionally trigger SWAN Fortran's uninitialized-QB quirk Q1 and are
    verified via strict SWG_FALLBACK=none fail-closed refusal."""
    out = [dict(sp, check_fallback=(sp["name"] in ("v23n_agrow", "v23n_alpc"))) for sp in scope_negative_specs()]
    full = "WIND 12. 20.\n" + BOUND + "GEN3 WESTH\nBREAKING\nFRICTION JONSWAP\nQUADRUPL\n"
    obst = "OBSTACLE TRANS 0.35 REFL 0.4 RSPEC LINE 0.24 38.05 0.24 38.25\n"
    diffr = "DIFFRAC 1 0.2 5 1\n"
    sph_grid = ("COORDINATES SPHERICAL CCM\n"
                "CGRID REG 0. 38. 0. 0.48 0.32 48 36 CIRCLE 36 0.05 1.0 24\n"
                "INPGRID BOTTOM REG 0. 38. 0. 48 36 0.01 0.01\n"
                "READINP BOTTOM 1. 'v23_shelf.bot' 3 0 FREE\n")
    shelf_grid = GRID.format(bot="v23_shelf.bot")
    out.append({
        "name": "v23n_sph_obs", "bot": "v23_shelf.bot", "botfn": shelf, "why": "KSPHER",
        "check_fallback": False,
        "input": "PROJ 'v23n_sph_obs' 'V23N'\n" + HEAD.format(what="spherical + OBSTACLE refused") +
                 sph_grid + full + obst + "PROP BSBT\n" + NUM + OUT.format(qb=" QB"),
    })
    out.append({
        "name": "v23n_sph_diffr", "bot": "v23_shelf.bot", "botfn": shelf, "why": "KSPHER",
        "check_fallback": False,
        "input": "PROJ 'v23n_sph_dif' 'V23N'\n" + HEAD.format(what="spherical + DIFFRAC refused") +
                 sph_grid + full + diffr + "PROP BSBT\n" + NUM + OUT.format(qb=" QB"),
    })
    out.append({
        "name": "v23n_diffr_ladds", "bot": "v23_shelf.bot", "botfn": shelf, "why": "LADDS != 0",
        "check_fallback": True,
        "input": "PROJ 'v23n_dif_lad' 'V23N'\n" + HEAD.format(what="DIFFRAC + DISSURF (LADDS=1) refused") +
                 shelf_grid + full + diffr + NUM + OUT.format(qb=" QB DISSURF"),
    })
    out.append({
        "name": "v23n_diffr_nstat", "bot": "v23_shelf.bot", "botfn": shelf, "why": "NSTATC",
        "check_fallback": False,
        "input": "PROJ 'v23n_dif_nst' 'V23N'\n" + HEAD.format(what="nonstationary DIFFRAC refused") +
                 "MODE NONSTAT TWOD\n" + shelf_grid + full + diffr + "PROP BSBT\n" +
                 "NUM STOPC NONSTAT 4\nINITIAL ZERO\n"
                 "BLOCK 'COMPGRID' NOHEAD 'v23.mat' LAYOUT 3 XP YP DEP HS\n"
                 "COMPUTE NONSTAT 20000101.000000 1 MIN 20000101.000100\n"
                 "HOTFILE 'swg_final.hot' UNFORMATTED\nSTOP\n",
    })
    return out


def step_release(args, bins, decks, work, res):
    numobs_ok, idiffr_ok = feature_rows_validated()
    if args.mode == "release":
        require_release_rows_validated(numobs_ok, idiffr_ok)
    rows = []
    for e in decks:
        o = e["options"]
        expect_admit = True if args.mode == "release" else ((o["NUMOBS"] == 0 or numobs_ok) and (o["IDIFFR"] == 0 or idiffr_ok))
        base = os.path.join(work, "rel_" + e["name"])
        ora = os.path.join(base, "ora")
        inputs = stage(e, ora, work)
        run_oracle(args.oracle, ora, e)
        wits = {}
        for tag, binary, gpu, be in (("cpu_release", bins["cpu_rel"], False, "cpu"),
                                     ("cuda_release", bins["cuda_rel"], True, "cuda")):
            if expect_admit and e.get("refuse"):
                info = check_fail_closed(args, e, binary, gpu, be, ora, inputs, base, work, {"SWG_ADMIT": "implemented"},
                                         "release", f"{e['name']}[{tag}]")
                rows.append({"deck": e["name"], "binary": tag, "admitted": True, "abandoned": e["refuse"], **info})
                continue
            for fb in (("none",) if expect_admit else ("none", "cpu")):
                d = os.path.join(base, f"{tag}_{fb}")
                clone(ora, d, inputs, work)
                # SWG_ADMIT=implemented must be ignored by a release binary
                disp, _ = swangpu(args, binary, d, {"SWG_ADMIT": "implemented", "SWG_FALLBACK": fb}, gpu,
                                  f"{e['name']}[{tag},{fb}]")
                need(len(disp) >= 1, f"{e['name']}[{tag}]: no dispatch")
                r = disp[0]
                if expect_admit:
                    info = check_s2_solved(disp, e, be, "release", "gpu-validated", f"{e['name']}[{tag}]")
                    info.update(compare_dirs(ora, d, inputs, f"{e['name']}[{tag}]"))
                    wits[be] = info["witness"]
                    rows.append({"deck": e["name"], "binary": tag, "admitted": True, "slice": "s2", **info})
                    continue
                need(r.get("gpu_admitted") is False and r.get("backend") == "fortran" and r.get("binary") == "release",
                     f"{e['name']}[{tag},{fb}]: not refused: {r.get('reason')}")
                need("is gpu-implemented" in str(r.get("reason")), f"{e['name']}[{tag}]: reason {r.get('reason')}")
                if fb == "none":
                    need(len(disp) == 1 and r.get("advance_status") == -4, f"{e['name']}[{tag}]: advance {r}")
                    need(not os.path.exists(os.path.join(d, "swg_final.hot")), f"{e['name']}[{tag}]: wrote outputs")
                    rows.append({"deck": e["name"], "binary": tag, "fallback": "none", "admitted": False,
                                 "advance_status": -4, "reason": r.get("reason")})
                else:
                    need(all(x.get("advance_status") == 1 and x.get("backend") == "fortran" for x in disp),
                         f"{e['name']}[{tag},cpu]: not on the Fortran path")
                    info = compare_dirs(ora, d, inputs, f"{e['name']}[{tag},cpu]", need_hot=not e.get("refuse"))
                    rows.append({"deck": e["name"], "binary": tag, "fallback": "cpu", "admitted": False,
                                 "fortran_fallback_identical": True, "files": info["files"]})
        if expect_admit and not e.get("refuse"):
            need(wits.get("cpu") == wits.get("cuda"), f"{e['name']}: release CPU/CUDA witness counters differ {wits}")
        safe_rmtree(base, work)
        print(f"[v23-gate] release {e['name']}: {'admitted s2 0 diffs' if expect_admit else 'refused at the gate, '
              'Fortran fallback 0 diffs'}", flush=True)
    summary = require_nonvacuous_release_summary(rows, decks) if args.mode == "release" else None
    res["release"] = {"rows_validated": {"obstacles.numobs": numobs_ok, "diffraction.idiffr": idiffr_ok},
                      "summary": summary, "runs": rows}


def dump_capsule(args, bins, e, d, inputs, work):
    env = {"SWG_ADMIT": "implemented", "SWG_FALLBACK": "none", "SWG_BACKEND": "cpu",
           "SWG_CAPSULE": os.path.join(d, "cap"), "SWG_CAPSULE_MAX": "2"}
    swangpu(args, bins["cpu_val"], d, env, False, f"{e['name']}[capsule]")
    caps = sorted(os.path.join(d, f) for f in os.listdir(d) if f.startswith("cap.") and f.endswith(".swgc"))
    need(len(caps) == 1, f"{e['name']}: capsules {caps}")
    return caps[0]


def step_capsules(args, bins, decks, work, res):
    rows, mut = [], []
    mut_targets = {}
    relcaps_dir = os.path.join(work, "release_caps")
    safe_rmtree(relcaps_dir, work)
    os.makedirs(relcaps_dir)
    relcaps = {}
    for e in [x for x in decks if x.get("refuse")]:  # no hotfile: only its capsule (release-scope replay below)
        base = os.path.join(work, "cap_" + e["name"])
        inputs = stage(e, os.path.join(base, "in"), work)
        d = os.path.join(base, "dump")
        clone(os.path.join(base, "in"), d, inputs, work)
        relcaps[e["name"]] = os.path.join(relcaps_dir, e["name"] + ".swgc")
        shutil.copy2(dump_capsule(args, bins, e, d, inputs, work), relcaps[e["name"]])
        safe_rmtree(base, work)
    decks = [x for x in decks if not x.get("refuse")]
    for e in decks:
        if e["options"]["NUMOBS"] > 0 and e["options"]["IDIFFR"] == 0 and "obstacle" not in mut_targets:
            mut_targets["obstacle"] = e["name"]
        if e["options"]["IDIFFR"] == 1 and e["options"]["NUMOBS"] == 0 and "diffraction" not in mut_targets:
            mut_targets["diffraction"] = e["name"]
    need(len(mut_targets) == 2, f"mutant targets {mut_targets}")
    for e in decks:
        base = os.path.join(work, "cap_" + e["name"])
        ora = os.path.join(base, "ora")
        inputs = stage(e, ora, work)
        run_oracle(args.oracle, ora, e)
        hot = os.path.join(ora, "swg_final.hot")
        d = os.path.join(base, "dump")
        clone(ora, d, inputs, work)
        cap = dump_capsule(args, bins, e, d, inputs, work)
        relcaps[e["name"]] = os.path.join(relcaps_dir, e["name"] + ".swgc")
        shutil.copy2(cap, relcaps[e["name"]])
        jout = os.path.join(base, "parity.json")
        cmd = [args.gpu_run, "--label", LANE, "--timeout", "3600", "--", bins["cuda_test_s2_exec"], "--capsule", cap,
               "--hot", hot, "--perms", str(PERMS), "--json", jout]
        rc, so, se, wall = run_cmd(cmd, timeout_s=7200)
        need(rc == 0 and os.path.isfile(jout), f"{e['name']}: test_s2_exec parity rc={rc} {so[-600:]} {se[-400:]}")
        j = load_strict(jout)
        from tests.s2.run_s2_gate import verify_parity_json  # noqa: E402
        try:
            verify_parity_json(j, e["name"], 1, PERMS, hot, e["outputs"]["swg_final.hot"])
        except RuntimeError as ex:
            raise GateError(str(ex))
        rows.append({"deck": e["name"], "iters": j["iters_cuda"], "perms": PERMS,
                     "cpu_ac2_vs_hot_bit_diffs": 0, "cuda_ac2_vs_hot_bit_diffs": 0, "cuda_vs_cpu_compda_bit_diffs": 0,
                     "perm_ac2_bit_diffs": 0, "perm_compda_bit_diffs": 0,
                     "read_version_checks": j["read_version_checks"], "read_version_mismatches": 0,
                     "wall_s": round(wall, 1)})
        for kind, name in mut_targets.items():
            if name != e["name"]:
                continue
            mj = os.path.join(base, "mutant.json")
            cmd = [args.gpu_run, "--label", LANE, "--timeout", "3600", "--", bins["cuda_test_s2_exec_val"],
                   "--capsule", cap, "--hot", hot, "--mutant", str(MUTANT_DIFOBS), "--json", mj]
            rc, so, se, _ = run_cmd(cmd, timeout_s=7200)
            need(rc == 1 and os.path.isfile(mj), f"{name}: mutant {MUTANT_DIFOBS} expected rc=1 (killed), got {rc} "
                 f"{so[-400:]} {se[-300:]}")
            m = load_strict(mj)
            need(m.get("pass") is False and m.get("cpu_ran_ok") is True and m.get("cuda_ran_ok") is True and
                 is_exact_int(m.get("cpu_ac2_vs_hot_bit_diffs")) and m["cpu_ac2_vs_hot_bit_diffs"] > 0 and
                 is_exact_int(m.get("cuda_ac2_vs_hot_bit_diffs")) and m["cuda_ac2_vs_hot_bit_diffs"] > 0 and
                 is_exact_int(m.get("nonfinite_count")) and m["nonfinite_count"] == 0,
                 f"{name}: mutant not a real numerical kill: {m}")
            mut.append({"kind": kind, "deck": name, "mutant": MUTANT_DIFOBS, "rc": 1,
                        "cpu_ac2_vs_hot_bit_diffs": m["cpu_ac2_vs_hot_bit_diffs"],
                        "cuda_ac2_vs_hot_bit_diffs": m["cuda_ac2_vs_hot_bit_diffs"]})
        if e.get("small"):
            res["_san_capsule"] = (relcaps[e["name"]], hot, base)
        else:
            safe_rmtree(base, work)
        print(f"[v23-gate] capsule {e['name']}: CPU+CUDA == hot, perms {PERMS}/0 diffs, audit "
              f"{j['read_version_checks']} checks 0 mismatches", flush=True)
    need(len(mut) == 2, f"mutant kills {mut}")
    res["capsules"] = rows
    res["mutants"] = mut
    # release-scope replay of every real deck capsule (release twins, no hooks: S2Session::admit(release_only)):
    # s2_release_admissible must accept every v23 deck and the release solve must equal the public s2_solve_cpu
    refuse = {x["name"] for x in load_manifest() if x.get("refuse")}
    rel = []
    for tag, b, gpu in (("cpu_release", bins["cpu_test_s2_session_release"], False),
                        ("cuda_release", bins["cuda_test_s2_session_release"], True)):
        env = dict(os.environ)
        env["TMPDIR"] = work
        names = sorted(relcaps)
        cmd = [b, "--release-caps"] + [relcaps[n] for n in names]
        if gpu:
            cmd = [args.gpu_run, "--label", LANE, "--timeout", "3600", "--"] + cmd
        rc, so, se, wall = run_cmd(cmd, env=env, timeout_s=7200)
        recs = [loads_jsonl_strict(ln + "\n")[0] for ln in so.splitlines() if ln.startswith('{"release_cap"')]
        need(rc == 0 and len(recs) == len(names) and f"caps={len(names)} bad=0" in so,
             f"release-caps [{tag}] rc={rc} {so[-1200:]} {se[-400:]}")
        for n, r in zip(names, recs):
            need(r.get("release_cap") == relcaps[n] and r.get("release_admissible") is True and r.get("admitted") is True,
                 f"release-caps [{tag}] {n}: {r}")
            if n in refuse:
                need(r.get("abandoned_obst_msgerr") is True and r.get("solved") is False, f"[{tag}] {n}: {r}")
                parse_obst_abandon(r.get("why"), f"release-caps [{tag}] {n}")
            else:
                want_be = "cuda" if gpu else "cpu"
                need(r.get("solved") is True and r.get("bits_equal_public_cpu") is True and r.get("backend") == want_be,
                     f"release-caps [{tag}] {n}: {r}")
            rel.append({"binary": tag, "deck": n, "release_admissible": True, "admitted": True,
                        "solved": r["solved"], "backend": r.get("backend"),
                        "bits_equal_public_cpu": r.get("bits_equal_public_cpu"),
                        "abandoned_obst_msgerr": r.get("abandoned_obst_msgerr")})
        print(f"[v23-gate] release-scope replay [{tag}]: {len(names)} capsules admitted by s2_release_admissible, "
              f"solves == public s2_solve_cpu", flush=True)
    # critic Pass-1 A1/A2: real decks outside the release scope (val capsules) are refused by s2_release_admissible
    # AND by the release-scope session, each with its own pre-registered reason, on both release twins
    negs = scope_negative_specs()
    negcaps = {}
    for sp in negs:
        base = os.path.join(work, "neg_" + sp["name"])
        safe_rmtree(base, work)
        os.makedirs(base)
        with open(os.path.join(base, sp["bot"]), "w", newline="\n") as f:
            f.write(grid_text(NXP, NYP, sp["botfn"]))
        with open(os.path.join(base, "INPUT"), "w", newline="\n") as f:
            f.write(sp["input"])
        negcaps[sp["name"]] = os.path.join(relcaps_dir, sp["name"] + ".swgc")
        shutil.copy2(dump_capsule(args, bins, sp, base, [sp["bot"]], work), negcaps[sp["name"]])
        safe_rmtree(base, work)
    nrows = []
    for tag, b, gpu in (("cpu_release", bins["cpu_test_s2_session_release"], False),
                        ("cuda_release", bins["cuda_test_s2_session_release"], True)):
        env = dict(os.environ)
        env["TMPDIR"] = work
        names = [sp["name"] for sp in negs]
        cmd = [b, "--release-refuse-caps"] + [negcaps[n] for n in names]
        if gpu:
            cmd = [args.gpu_run, "--label", LANE, "--timeout", "3600", "--"] + cmd
        rc, so, se, _ = run_cmd(cmd, env=env, timeout_s=7200)
        recs = [loads_jsonl_strict(ln + "\n")[0] for ln in so.splitlines() if ln.startswith('{"release_refuse_cap"')]
        need(rc == 0 and len(recs) == len(names) and f"v23_release_refuse_caps: caps={len(names)} bad=0" in so,
             f"release-refuse-caps [{tag}] rc={rc} {so[-1500:]} {se[-400:]}")
        for sp, r in zip(negs, recs):
            n = sp["name"]
            need(r.get("release_refuse_cap") == negcaps[n] and r.get("strict_loaded") is True and
                 r.get("release_admissible") is False and r.get("admitted") is False, f"[{tag}] {n}: {r}")
            for k in ("scope_why", "session_why"):
                need(type(r.get(k)) is str and sp["why"] in r[k] and "gpu-implemented" in r[k],
                     f"[{tag}] {n}: {k} lacks the pre-registered reason {sp['why']!r}: {r.get(k)!r}")
            nrows.append({"binary": tag, "deck": n, "release_admissible": False, "admitted": False, "why": sp["why"]})
        print(f"[v23-gate] release-scope negatives [{tag}]: {len(names)} real out-of-scope capsules refused "
              f"(scope + session, pre-registered reasons)", flush=True)
    res["release_scope_negatives"] = nrows
    res["release_scope_capsules"] = rel


def step_sanitizers(args, bins, work, res):
    cap, hot, base = res.pop("_san_capsule")
    out = {}
    want = {"memcheck": "ERROR SUMMARY: 0 errors", "racecheck": "RACECHECK SUMMARY: 0 hazards displayed",
            "synccheck": "ERROR SUMMARY: 0 errors"}
    for tool, okline in want.items():
        jout = os.path.join(base, f"san_{tool}.json")
        log = os.path.join(base, f"san_{tool}.log")
        unlink_stale(jout)
        unlink_stale(log)  # critic Pass-1 A4: never score a log of an earlier run
        cmd = [args.gpu_run, "--label", LANE, "--timeout", "7200", "--", args.compute_sanitizer, "--tool", tool,
               "--error-exitcode", "3", "--log-file", log]
        if tool == "memcheck":
            cmd += ["--leak-check", "full"]
        cmd += [bins["cuda_test_s2_exec"], "--capsule", cap, "--hot", hot, "--json", jout]
        rc, so, se, wall = run_cmd(cmd, timeout_s=14400)
        need(os.path.isfile(log), f"compute-sanitizer {tool}: no log written (rc={rc}) {se[-400:]}")
        with open(log, errors="replace") as f:
            txt = f.read()
        need(rc == 0, f"compute-sanitizer {tool} rc={rc} {txt[-800:]}")
        summary = score_sanitizer_log(tool, txt)  # exactly one clean summary, nothing else (critic Pass-1 A4)
        need(summary.startswith(okline), f"compute-sanitizer {tool}: summary {summary!r}")
        j = load_strict(jout)
        need(j.get("pass") is True and j.get("cuda_ran_ok") is True and is_exact_int(j.get("iters_cuda")) and
             j["iters_cuda"] > 0 and j.get("cuda_ac2_vs_hot_bit_diffs") == 0, f"{tool}: inner parity {j}")
        out[tool] = {"rc": rc, "summary": summary, "iters_cuda": j["iters_cuda"], "wall_s": round(wall, 1)}
        print(f"[v23-gate] compute-sanitizer {tool}: 0 ({wall:.0f} s)", flush=True)
    safe_rmtree(base, work)
    res["sanitizers"] = {"capsule_deck": "v23_san_obs_diffr", **out}


# Stage-2 decks that are NOT obstacle / diffraction cases: a release binary must never run them on the s2 slice
LEAK_PROBES = [("s2_kreptx", "s2deck"), ("s2_flags_off", "s2deck"), ("m4_curr_opposing", "case")]


def step_negatives(args, bins, decks, work, res):
    out = {}
    # (1) C++ s2_release_admissible matrix (validation + release twins)
    cpp = []
    for tag, b, gpu in (("cpu_val", bins["cpu_test_s2_session"], False),
                        ("cpu_release", bins["cpu_test_s2_session_release"], False),
                        ("cuda_val", bins["cuda_test_s2_session"], True),
                        ("cuda_release", bins["cuda_test_s2_session_release"], True)):
        env = dict(os.environ)
        env["TMPDIR"] = work
        env["SWG_BACKEND"] = "cuda" if gpu else "cpu"
        cmd = [b] if not gpu else [args.gpu_run, "--label", LANE, "--timeout", "3600", "--", b]
        rc, so, se, _ = run_cmd(cmd, env=env, timeout_s=7200)
        need(rc == 0 and "fails=0" in so, f"test_s2_session [{tag}] rc={rc} {so[-800:]} {se[-400:]}")
        neg = re.findall(r'\{"v23_release_negatives":(\d+)\}', so)
        need(len(neg) == 1 and int(neg[0]) >= V23B_MIN_NEGATIVES, f"[{tag}] V23b negative matrix count {neg}")
        row = {"binary": tag, "rc": 0, "negatives": int(neg[0])}
        if "release" in tag:
            cr = re.findall(r'\{"v23_release_create":"(admitted|refused_by_gate)"\}', so)
            need(len(cr) == 1, f"[{tag}] V23d record {cr}")
            if args.mode == "release":
                need(cr[0] == "admitted", f"[{tag}] --mode release requires V23d admitted, got {cr[0]!r}")
            row["release_create"] = cr[0]
        cpp.append(row)
    out["cpp_release_matrix"] = cpp
    # (1b) hosted release negatives: all A1/A2 out-of-scope decks + spherical S2 + diffraction SORDUP/nonstat
    hneg = []
    for sp in hosted_scope_negative_specs():
        base = os.path.join(work, "hneg_" + sp["name"])
        safe_rmtree(base, work)
        os.makedirs(base)
        with open(os.path.join(base, sp["bot"]), "w", newline="\n") as f:
            f.write(grid_text(NXP, NYP, sp["botfn"]))
        with open(os.path.join(base, "INPUT"), "w", newline="\n") as f:
            f.write(sp["input"])
        ora_dir = None
        if sp.get("check_fallback"):
            ora_dir = os.path.join(base, "ora")
            clone(base, ora_dir, [sp["bot"]], work)
            rc_o, _, err_o, _ = run_cmd([args.oracle], cwd=ora_dir, timeout_s=1800)
            need(rc_o == 0 and os.path.isfile(os.path.join(ora_dir, "swg_final.hot")),
                 f"{sp['name']}[ora]: rc={rc_o} {err_o[-300:]}")
        for tag, binary, gpu in (("cpu_release", bins["cpu_rel"], False), ("cuda_release", bins["cuda_rel"], True)):
            d = os.path.join(base, tag + "_none")
            clone(base, d, [sp["bot"]], work)
            disp, _ = swangpu(args, binary, d, {"SWG_ADMIT": "implemented", "SWG_FALLBACK": "none"}, gpu,
                              f"{sp['name']}[{tag},none]")
            need(len(disp) == 1, f"{sp['name']}[{tag},none]: dispatches={len(disp)}")
            r = disp[0]
            need(r.get("gpu_admitted") is False and r.get("advance_status") == -4 and r.get("binary") == "release",
                 f"{sp['name']}[{tag},none]: not refused fail-closed: {r}")
            need(sp["why"] in str(r.get("reason")),
                 f"{sp['name']}[{tag},none]: reason {r.get('reason')!r} lacks {sp['why']!r}")
            outs = outputs_of(d, [sp["bot"]])
            need(not outs, f"{sp['name']}[{tag},none]: partial outputs written: {outs}")
            entry = {"deck": sp["name"], "binary": tag, "advance_status": -4, "why": sp["why"]}
            if sp.get("check_fallback") and ora_dir is not None:
                d_fb = os.path.join(base, tag + "_cpu")
                clone(base, d_fb, [sp["bot"]], work)
                disp_fb, _ = swangpu(args, binary, d_fb, {"SWG_ADMIT": "implemented", "SWG_FALLBACK": "cpu"}, gpu,
                                     f"{sp['name']}[{tag},cpu]")
                need(all(x.get("advance_status") == 1 and x.get("backend") == "fortran" for x in disp_fb),
                     f"{sp['name']}[{tag},cpu]: not on Fortran fallback {disp_fb}")
                compare_dirs(ora_dir, d_fb, [sp["bot"]], f"{sp['name']}[{tag},cpu]")
                entry["fallback_cpu_identical"] = True
            hneg.append(entry)
        safe_rmtree(base, work)
    out["hosted_scope_negatives"] = hneg
    # (2) leak probes through the release host/swangpu (both SWG_FALLBACK=none and SWG_FALLBACK=cpu)
    from tests.s2.run_s2_session_gate import deck_entry  # noqa: E402
    leaks = []
    for deck, source in LEAK_PROBES:
        src, dsha, inputs, refs, _ = deck_entry(source, deck)
        base = os.path.join(work, "leak_" + deck)
        safe_rmtree(base, work)
        os.makedirs(base)
        need(sha256_file(src) == dsha, f"{deck}: deck sha256")
        names = []
        for inp in inputs:
            p = os.path.join(REPO_ROOT, inp["src"])
            need(sha256_file(p) == inp["sha256"], f"{deck}: input sha256")
            shutil.copy2(p, os.path.join(base, inp["name"]))
            names.append(inp["name"])
        shutil.copy2(src, os.path.join(base, "INPUT"))
        for tag, binary, gpu in (("cpu_release", bins["cpu_rel"], False), ("cuda_release", bins["cuda_rel"], True)):
            dn = os.path.join(base, tag + "_none")
            clone(base, dn, names, work)
            dispn, _ = swangpu(args, binary, dn, {"SWG_ADMIT": "implemented", "SWG_FALLBACK": "none"}, gpu,
                               f"{deck}[{tag},none]")
            need(len(dispn) == 1 and dispn[0].get("gpu_admitted") is False and dispn[0].get("advance_status") == -4,
                 f"{deck}[{tag},none]: expected -4 refusal, got {dispn}")
            need(not outputs_of(dn, names), f"{deck}[{tag},none]: partial outputs written")
            d = os.path.join(base, tag)
            clone(base, d, names, work)
            disp, _ = swangpu(args, binary, d, {"SWG_ADMIT": "implemented", "SWG_FALLBACK": "cpu"}, gpu,
                              f"{deck}[{tag}]")
            slices = [(r.get("solve") or {}).get("slice") for r in disp]
            need(len(disp) >= 1 and "s2" not in slices, f"{deck}[{tag}]: LEAK into the s2 slice {slices}")
            got = sha256_file(os.path.join(d, "swg_final.hot"))
            need(got == refs["swg_final.hot"], f"{deck}[{tag}]: hotfile != pinned serial reference")
            leaks.append({"deck": deck, "binary": tag, "slices": slices, "fallback_none_status": -4, "hot_equal_pinned": True})
        safe_rmtree(base, work)
    out["leak_probes"] = leaks
    # (3) rel_prod: the prod FP profile has no Stage-2 executor (refusing session stub) — require BOTH CPU & CUDA prod!
    prod = []
    plain = [x for x in decks if not x.get("small") and not x.get("refuse")]
    need(os.path.isfile(bins["cpu_prod"]), f"missing cpu_prod binary: {bins['cpu_prod']}")
    need(os.path.isfile(bins["cuda_prod"]), f"missing cuda_prod binary: {bins['cuda_prod']}")
    prod_bins = [("cpu_prod", bins["cpu_prod"], False), ("cuda_prod", bins["cuda_prod"], True)]
    for e in plain[:2] + [x for x in plain if x["options"]["IDIFFR"] == 1][:1]:
        base = os.path.join(work, "prod_" + e["name"])
        inputs = stage(e, os.path.join(base, "in"), work)
        for ptag, pbin, pgpu in prod_bins:
            d = os.path.join(base, ptag)
            clone(os.path.join(base, "in"), d, inputs, work)
            disp, _ = swangpu(args, pbin, d, {"SWG_ADMIT": "implemented", "SWG_FALLBACK": "none"}, pgpu,
                              f"{e['name']}[{ptag}]")
            r = disp[0]
            need(len(disp) == 1 and r.get("gpu_admitted") is False and r.get("advance_status") == -4 and
                 r.get("fp_profile") == "prod", f"{e['name']}[{ptag}]: not refused {r}")
            need(not outputs_of(d, inputs), f"{e['name']}[{ptag}]: wrote outputs")
            prod.append({"deck": e["name"], "binary": ptag, "advance_status": -4, "reason": r.get("reason")})
        safe_rmtree(base, work)
    out["rel_prod_refusal"] = prod
    res["negatives"] = out


def step_ctest(args, work, res):
    out = {}
    for name, bdir, gpu in (("cpu", args.build_cpu, False), ("cuda", args.build_cuda, True)):
        env = dict(os.environ)
        env["TMPDIR"] = work
        cmd = ["ctest", "--test-dir", bdir, "-R", "s2|m0", "-j", "2", "--timeout", "3600"]
        if gpu:
            cmd = [args.gpu_run, "--label", LANE, "--timeout", "7200", "--"] + cmd
        rc, so, se, wall = run_cmd(cmd, env=env, timeout_s=10800)
        need(rc == 0, f"ctest {name} rc={rc} {so[-1500:]}")
        summ = parse_ctest_summary(so)
        need(summ.get("failed") == 0 and summ.get("total", 0) > 0, f"ctest {name}: {summ}")
        for t in ("s2_session", "s2_session_release"):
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
    res = {"lane": LANE, "gate": "v23 OBSTACLE + DIFFRACTION S2Session release admission", "mode": args.mode,
           "pass": False, "steps_passed": [], "error": None, "git_head": head, "git_dirty": dirty}
    bins = {
        "cpu_val": os.path.join(args.build_cpu, "val", "host", "swangpu"),
        "cpu_rel": os.path.join(args.build_cpu, "host", "swangpu"),
        "cpu_prod": os.path.join(args.build_cpu, "val_prod", "host", "swangpu"),
        "cuda_prod": os.path.join(args.build_cuda, "val_prod", "host", "swangpu"),
        "cuda_val": os.path.join(args.build_cuda, "val", "host", "swangpu"),
        "cuda_rel": os.path.join(args.build_cuda, "host", "swangpu"),
        "cuda_test_s2_exec": os.path.join(args.build_cuda, "test_s2_exec"),
        "cuda_test_s2_exec_val": os.path.join(args.build_cuda, "test_s2_exec_val"),
        "cpu_test_s2_session": os.path.join(args.build_cpu, "test_s2_session"),
        "cpu_test_s2_session_release": os.path.join(args.build_cpu, "test_s2_session_release"),
        "cuda_test_s2_session": os.path.join(args.build_cuda, "test_s2_session"),
        "cuda_test_s2_session_release": os.path.join(args.build_cuda, "test_s2_session_release"),
        "oracle": args.oracle,
    }
    try:
        res["scorer_selftest"] = scorer_selftest()
        need(not dirty or args.allow_dirty, "git tree is dirty (gate evidence needs a clean commit)")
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
        steps = [("cubin", lambda: step_cubin(args, work, res))]
        if args.mode == "val":
            steps += [("parity", lambda: step_parity_val(args, bins, decks, work, res)),
                      ("capsules_perms_audit_mutants", lambda: step_capsules(args, bins, decks, work, res)),
                      ("sanitizers", lambda: step_sanitizers(args, bins, work, res))]
        steps += [("release", lambda: step_release(args, bins, decks, work, res)),
                  ("negatives", lambda: step_negatives(args, bins, decks, work, res)),
                  ("ctest", lambda: step_ctest(args, work, res))]
        for name, fn in steps:
            if name in args.skip:
                res.setdefault("steps_skipped", []).append(name)
                continue
            print(f"[v23-gate] step {name} ...", flush=True)
            fn()
            res["steps_passed"].append(name)
        for k, p in bins.items():
            need(sha256_file(p) == shas[k], f"{k} changed during the gate")
        res["pass"] = (not dirty) and not args.skip
    except (GateError, OSError, subprocess.SubprocessError, ValueError, KeyError) as ex:
        res["error"] = f"{type(ex).__name__}: {ex}"
        res["pass"] = False
    res.pop("_san_capsule", None)
    res["git_head_end"] = git("rev-parse", "HEAD").strip()
    if res["git_head_end"] != head:
        res["pass"] = False
        res["error"] = (res["error"] or "") + " | HEAD moved during the gate"
    res["wall_s"] = round(time.monotonic() - t0, 1)
    shutil.rmtree(work, ignore_errors=True)
    atomic_dump_json(res, gate_json)
    print(f"[v23-gate] pass={res['pass']} steps={res['steps_passed']} error={res['error']}", flush=True)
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
    g.add_argument("--out", required=True)
    g.add_argument("--gpu-run", required=True)
    g.add_argument("--compute-sanitizer", required=True)
    g.add_argument("--nvcc", required=True)
    g.add_argument("--cuobjdump", required=True)
    g.add_argument("--allow-dirty", action="store_true", help="development runs only: the verdict stays FAIL")
    g.add_argument("--skip", action="append", default=[], help="development runs only: the verdict stays FAIL")
    a = ap.parse_args()
    if a.cmd == "selftest":
        return cmd_selftest(a)
    return cmd_mkdecks(a) if a.cmd == "mkdecks" else cmd_gate(a)


if __name__ == "__main__":
    sys.exit(main())
