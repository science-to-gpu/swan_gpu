#!/usr/bin/env python3
"""Pre-registered gate of lane stage2-s2-session-glue (M-S2G): the hosted Stage-2 session (S2Session, FINDINGS E46).

Steps (case by case: stage -> run -> compare -> delete, so the lane directory stays lean; every step fails closed):
  0. provenance: git HEAD, clean tree (git_dirty must be false), sha256 of every binary / DSO used, pinned serial
     oracle identity (bbd80445...), deck + input sha256 (from tests/cases/*/case.json and tests/s2/decks/manifest.json).
  1. live hosted families: validation val/host/swangpu with SWG_ADMIT=implemented SWG_FALLBACK=none on the CPU
     backend and on the CUDA backend (gpu_run.sh) versus a live run of the pinned serial oracle in the same staged
     directory: every output file byte-identical (PRINT modulo its line 3 "Execution started" and the host's " SWG:"
     notes), the oracle hotfile equal to the pinned reference sha256, and every dispatch of the run record admitted
     and solved by the s2 slice on the requested backend (SRFBEAT stage present on the 2-pass Surfbeat decks;
     uncovered == 0).
  2. release refusal: release host/swangpu (CPU and CUDA builds) ignores SWG_ADMIT: Stage-2 decks are refused at the
     gate (advance -4 with SWG_FALLBACK=none, no outputs) and run the Fortran path byte-identically to the oracle with
     SWG_FALLBACK=cpu.
  1b. critic Pass-1 regression variants (R2): pinned base decks with pre-registered exact text edits, run live against
     the pinned serial oracle (exe sha256 bbd80445..., the variant INPUT sha256 recorded) on CPU and CUDA exactly like
     step 1, plus per-variant discriminating witnesses (warm reuse at IT = 2, MODGAM entering the 2nd COMPUTE,
     oracle PRINT line).
  2b. PRINT-parity / output refusals: the validation build refuses OBSTACLE DAM DANGREMOND (PRINT lines inside the
     sweep) and DIFFRACTION with a DIFPAR output request (M_DIFFR::DIFPARAM is not returned to the host) with -4 and
     the Fortran fallback is byte-identical to the oracle.
  3. prod refusal: val_prod/host/swangpu (prod FP profile) refuses the Stage-2 decks (-4) even with SWG_ADMIT.
  4. slice-selection regression: release CUDA host/swangpu with SWG_FALLBACK=none keeps main's slice choice, which the
     4th (S2) slice must not change: haringvliet01 -> m1pos (M1PosExec), refrac -> transport (M1Pos itself redirects
     pure-propagation decks: abi.cpp "use transport slice"), CUDA backend, byte-identical to the oracle.
  5. real hosted capsules: SWG_CAPSULE dumps of three live decks replayed through tests/s2/test_s2_session --caps on
     CPU and CUDA (cold == warm, 0 rebuilds on the warm create, wall times reported).
  6. sanitizers: test_s2_session under ASan+UBSan (cpu-asan build, detect_leaks=1) and test_s2_session (CUDA backend)
     under compute-sanitizer memcheck --leak-check full.
  7. ctest of the CPU and the CUDA build (CUDA through gpu_run.sh) and tests/m1pos/audit_release.py (ok: true).
  8. gate.json (atomic, stale file removed first).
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
    load_strict,
    loads_jsonl_strict,
    parse_ctest_summary,
    sha256_file,
    unlink_stale,
)

PINNED_ORACLE_SHA256 = "bbd80445984023a905c26d6f2c684ad087bd3afe2ff33cab4f0aeef397c7302f"
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
LANE = "stage2-s2-session-glue"

# Pre-registered family table: (family, source, deck, expected effective options, expected dispatches, srfbeat stages)
#   source "case" = tests/cases/<deck>/case.json (effective_options checked), "s2deck" = tests/s2/decks/manifest.json
#   (options strings checked). Expected dispatch counts are the capsule counts pinned by the M-S2W1 gate.
FAMILIES = [
    ("xnl_wrt53", "case", "m5_xnl_wrt53", {"IQUAD": 53}, 1, 0),
    ("gen4_qcm_native_ingrid", "case", "m5_qcm_gen4", {"IQCM": 1}, 1, 0),
    ("qcm_iqcm1_native_ingrid", "case", "m5_qcm_iqcm1", {"IQCM": 1}, 1, 0),
    ("qcm_iqcm2_native_ingrid", "case", "m5_qcm_iqcm2", {"IQCM": 2}, 1, 0),
    ("setup2d", "case", "m5_setup_2d", {}, 1, 0),
    ("surfbeat_2pass_log", "case", "m5_setup_srfb_log", {}, 3, 1),
    ("surfbeat_2pass_unif", "case", "m5_setup_srfb_unif", {}, 3, 1),
    ("triad2", "case", "m3_ext_triad_spb", {"ITRIAD": 2}, 1, 0),
    ("triad5_icur1", "case", "m4_curr_oblique_fullphys", {"ITRIAD": 5}, 1, 0),
    ("triad11", "case", "m5_st6_triad_lta11", {"ITRIAD": 11}, 1, 0),
    ("obstacles_sl_nonstat", "case", "m5_setup_obst_sl", {}, 5, 0),
    ("bragg2", "s2deck", "s2_brag2", ["IBRAG=2"], 1, 0),
    ("bragg4", "s2deck", "s2_brag4", ["IBRAG=4"], 1, 0),
    ("optg3_curvilinear", "case", "m4_curv_cart_fullphys", {}, 1, 0),
    ("icur1_currents", "case", "m4_curr_opposing", {}, 1, 0),
    ("nonstat_hjlim", "s2deck", "s2_nstat_janssen_hjlim", ["NSTATC=1", "HJLIM_REAL8_DT"], 2, 0),
    ("ice_mud", "case", "m4_spec_ice_mud", {}, 1, 0),
    ("vegetation", "case", "m4_spec_veg", {"IVEG": 1}, 1, 0),
    ("ice_varaice", "s2deck", "s2_cice_varaice", ["IICE=2", "VARAICE=1"], 1, 0),
]
RELEASE_DECKS = ["m5_qcm_gen4", "s2_brag2"]
# Validation-build fail-closed PRINT-parity refusals: (deck, reason fragment). OBSTACLE DAM DANGREMOND writes one PRINT
# line per crossing inside the sweep (swanser.ftn:3206): the S2 session refuses it (-4 with SWG_FALLBACK=none) and the
# Fortran fallback (SWG_FALLBACK=cpu) must be byte-identical to the oracle, PRINT included.
PRINT_REFUSALS = [("m4_spec_obstacle", "OBSTACLE DAM DANGREMOND"),
                  # critic Pass-1 A2: SWOUTP reads M_DIFFR::DIFPARAM (swanout1.ftn:2730-2741), filled only by SWCOMP
                  ("m4_spec_diffrac", "reads DIFPARAM with DIFFRACTION on")]
# Critic Pass-1 (cr-s2g-neon, 2026-12-09) regression variants, pre-registered before the R2 runs:
#   (family, base deck, [(exact old text, new text)] each occurring exactly once, dispatches, srfbeat stages, witness)
# witnesses (all must hold on every backend): "warm_last" = the last dispatch reuses the generation of the one before
# it; "it_last:<n>" / "modgam_last:<0|1>" = the last dispatch's S2 solve record carries step counter IT = n / entered
# with MODGAM = v (S2StepInput); "print:<text>" = the oracle's PRINT contains <text>. Together they prove the variant
# exercises the path the finding names (a frozen IT / MODGAM would be solved with the wrong value there).
VARIANTS = [
    # A1: warm reuse at IT = 2 of an NSTATC = 1 IBOT = 5 ripple case (sbot_ext.h NSTATC=1 .AND. IT=1 initialisation)
    ("a1_ripples_nonstat_warm_it2", "m5_st6_sbot_ripples",
     [("PROJ 'sbot_rip' 'M5'\n", "PROJ 'sbot_rip' 'M5'\nMODE NONSTAT TWOD\n"),
      ("NUM STOPC 0.005 0.01 0.005 99.5 STAT 15\n",
       "PROP BSBT\nNUM STOPC 0.005 0.01 0.005 99.5 STAT 15\nNUM STOPC 0.005 0.01 0.005 99.5 NONSTAT 4\n"),
      ("COMPUTE\n", "COMPUTE STAT 20200101.000000\nCOMPUTE NONSTAT 20200101.000000 10 MIN 20200101.002000\n")],
     3, 0, ["warm_last", "it_last:2"]),
    # A3: ISURF = 7 Salmon BKD, second stationary COMPUTE starts with the MODGAM the first one cleared
    # (the 2nd COMPUTE has ICOND = 4 / NCOMPT = 2: a new generation, so the witness is the MODGAM it enters with)
    ("a3_salmon_bkd_2compute_modgam", "m3_ext_surf_salmon", [("COMPUTE\n", "COMPUTE\nCOMPUTE\n")], 2, 0,
     ["modgam_last:0"]),
    # A5: SETUP2D non-convergence (IAMOUT = 0, MAXIT = 2): CSETUP = .FALSE. and SWCOMP FORMAT 124
    ("a5_setup2d_noconv_csetup", "m5_setup_2d", [("SETUP 1.E-6 3 1000", "SETUP 1.E-6 0 2")], 1, 0,
     ["print: no convergence in set-up calculation"]),
    # A2 positive twin: the diffraction deck without the DIFPAR output quantity stays on the device path
    ("a2_diffrac_no_difpar", "m4_spec_diffrac",
     [("LAYOUT 3 XP YP DEP HS TM01 DIR DIFPAR\n", "LAYOUT 3 XP YP DEP HS TM01 DIR\n"),
      ("HEAD 'm4_spec_diffrac.tab' XP YP DEP HS TM01 DIR DIFPAR\n", "HEAD 'm4_spec_diffrac.tab' XP YP DEP HS TM01 DIR\n")],
     1, 0, []),
]
M1POS_DECKS = {"haringvliet01": "m1pos", "refrac": "transport"}   # deck -> slice main selects
CAPS_DECKS = ["m5_qcm_gen4", "m5_xnl_wrt53", "m5_setup_2d"]
VOLATILE = {"PRINT", "swaninit", "norm_end", "Errfile", "INPUT", "run.jsonl", "stdout.log", "stderr.log"}
# Side files of SWAN's Fortran XNL initialisation (mod_xnl4v5.ftn90 xnl_init, run inside the serial solve only): the WRT
# interaction-grid database cache quadNNNNN.bqf and the diagnostics xnl4v5.log / xnl4v5.prt. The device path never
# enters xnl_init, so a GPU-solved run does not write them. They carry no model state; every one that is missing is
# listed in gate.json (side_files_not_written). Any other missing, extra or differing file fails the gate.
SIDE_FILE_RE = re.compile(r"^(quad\d{5}\.bqf|xnl4v5\.log|xnl4v5\.prt)$")


class GateError(RuntimeError):
    pass


def run_cmd(cmd, cwd=None, env=None, timeout_s=600):
    t0 = time.monotonic()
    p = subprocess.run(cmd, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                       errors="replace", timeout=timeout_s, check=False)
    return p.returncode, p.stdout, p.stderr, time.monotonic() - t0


def need(cond, msg):
    if not cond:
        raise GateError(msg)


def sha_ok(v, label):
    need(type(v) is str and SHA256_RE.match(v) is not None, f"invalid sha256 for {label}: {v!r}")


def safe_rmtree(path, root):
    real, rroot = os.path.realpath(path), os.path.realpath(root)
    need(real.startswith(rroot + os.sep) and real != rroot, f"refusing to delete {path} outside {root}")
    if os.path.lexists(real):
        shutil.rmtree(real)


# ------------------------------------------------------------------------------------------------------ staging
def deck_entry(source, deck):
    """Returns (deck_src, deck_sha, inputs, ref_outputs{name: sha}, options) from the pinned manifests."""
    if source == "case":
        cdir = os.path.join(REPO_ROOT, "tests", "cases", deck)
        cj = load_strict(os.path.join(cdir, "case.json"))
        need(cj.get("case") == deck, f"case.json identity {deck}")
        ref = cj.get("reference")
        need(type(ref) is dict and ref.get("exe_sha256") == PINNED_ORACLE_SHA256, f"{deck}: reference exe != pinned oracle")
        outs = ref.get("outputs")
        need(type(outs) is dict and "swg_final.hot" in outs, f"{deck}: reference outputs lack swg_final.hot")
        for k, v in outs.items():
            sha_ok(v, f"{deck}.reference.outputs[{k}]")
        return (os.path.join(cdir, cj["deck"]), cj.get("deck_sha256"), cj.get("inputs"), dict(outs),
                cj.get("effective_options"))
    man = load_strict(os.path.join(REPO_ROOT, "tests", "s2", "decks", "manifest.json"))
    need(man.get("oracle_exe_sha256") == PINNED_ORACLE_SHA256, "s2 deck manifest oracle != pinned")
    for e in man.get("decks", []):
        if e.get("name") == deck:
            sha_ok(e.get("reference_hot_sha256"), f"{deck}.reference_hot_sha256")
            return (os.path.join(REPO_ROOT, e["deck"]), e.get("deck_sha256"), e.get("inputs"),
                    {"swg_final.hot": e["reference_hot_sha256"]}, e.get("options"))
    raise GateError(f"deck {deck} not in tests/s2/decks/manifest.json")


def deck_source(deck):
    return "s2deck" if deck.startswith("s2_") else "case"


def stage(deck, dst, root):
    src, dsha, inputs, refs, opts = deck_entry(deck_source(deck), deck)
    sha_ok(dsha, f"{deck}.deck_sha256")
    need(sha256_file(src) == dsha, f"{deck}: deck sha256 mismatch")
    need(type(inputs) is list, f"{deck}: inputs list")
    safe_rmtree(dst, root)
    os.makedirs(dst)
    in_names = []
    for inp in inputs:
        need(type(inp) is dict and type(inp.get("src")) is str and type(inp.get("name")) is str, f"{deck}: input {inp!r}")
        sha_ok(inp.get("sha256"), f"{deck}.inputs[{inp['name']}]")
        p = os.path.join(REPO_ROOT, inp["src"])
        need(sha256_file(p) == inp["sha256"], f"{deck}/{inp['name']}: input sha256 mismatch")
        shutil.copy2(p, os.path.join(dst, inp["name"]))
        in_names.append(inp["name"])
    shutil.copy2(src, os.path.join(dst, "INPUT"))
    return {"deck_sha256": dsha, "inputs": in_names, "refs": refs, "options": opts}


def clone_stage(src_dir, dst, inputs, root):
    safe_rmtree(dst, root)
    os.makedirs(dst)
    for n in ["INPUT"] + inputs:
        shutil.copy2(os.path.join(src_dir, n), os.path.join(dst, n))


def outputs_of(d, inputs):
    skip = VOLATILE | set(inputs)
    return sorted(f for f in os.listdir(d) if os.path.isfile(os.path.join(d, f)) and f not in skip
                  and not f.endswith(".swgc"))


def print_body(path):
    with open(path, "r", errors="replace") as f:
        lines = f.read().split("\n")
    # line 3 = "Execution started at ..." (FINDINGS S11); " SWG:" lines = host notes of swghost.f90 NOTE_H
    return [ln for i, ln in enumerate(lines) if i != 2 and not ln.startswith(" SWG:")]


def compare_dirs(ora, run, inputs, label):
    a_all, b = outputs_of(ora, inputs), outputs_of(run, inputs)
    side = [f for f in a_all if f not in b and SIDE_FILE_RE.match(f)]
    a = [f for f in a_all if f not in side]
    need(a == b, f"{label}: output file set differs: oracle {a_all} vs run {b}")
    need(len(a) > 0 and "swg_final.hot" in a, f"{label}: no outputs")
    nbytes = 0
    for f in a:
        pa, pb = os.path.join(ora, f), os.path.join(run, f)
        need(sha256_file(pa) == sha256_file(pb), f"{label}: {f} differs from the serial oracle")
        nbytes += os.path.getsize(pa)
    need(os.path.isfile(os.path.join(run, "PRINT")), f"{label}: no PRINT")
    pe = print_body(os.path.join(ora, "PRINT")) == print_body(os.path.join(run, "PRINT"))
    need(pe, f"{label}: PRINT differs from the serial oracle (modulo line 3 and SWG notes)")
    return {"files": a, "bytes": nbytes, "diff_files": 0, "print_equal": True, "side_files_not_written": side}


def run_oracle(oracle, d, refs, label):
    hot = os.path.join(d, "swg_final.hot")
    unlink_stale(hot)
    rc, _, err, wall = run_cmd([oracle], cwd=d, timeout_s=900)
    need(rc == 0 and os.path.isfile(hot), f"{label}: oracle rc={rc} {err[-300:]}")
    for name, want in refs.items():
        need(sha256_file(os.path.join(d, name)) == want, f"{label}: oracle {name} != pinned reference sha256")
    return round(wall, 3)


def records(path):
    need(os.path.isfile(path), f"no run record {path}")
    with open(path, "r") as f:
        recs = loads_jsonl_strict(f.read())
    need(len(recs) >= 2 and recs[0].get("type") == "run", f"{path}: malformed run record")
    return [r for r in recs if r.get("type") == "dispatch"]


def swangpu(binary, d, env_extra, gpu, args, label, timeout_s=900):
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
    with open(os.path.join(d, "stdout.log"), "w") as f:
        f.write(out)
    need(rc == 0, f"{label}: swangpu rc={rc} {err[-400:]}")
    return records(env["SWG_RUN_RECORD"]), round(wall, 3)


def check_s2_dispatches(disp, backend, n_expected, n_srfb, label):
    need(len(disp) == n_expected, f"{label}: {len(disp)} dispatches, expected {n_expected}")
    stages, gens, warm, iters = [], [], 0, 0
    for r in disp:
        s = r.get("solve")
        # the SRFBEAT stage (SwanIEMsrfbeat Ebig tables) is host work in SWAN too: the session runs it on cpu always
        want = "cpu" if type(s) is dict and s.get("stage") == "SRFBEAT" else backend
        need(r.get("gpu_admitted") is True and r.get("advance_status") == 0 and r.get("backend") == want,
             f"{label}: dispatch {r.get('n')} not solved on {want}: {r.get('backend')} {r.get('reason')}")
        need(r.get("binary") == "validation" and r.get("admission") == "gpu-implemented", f"{label}: admission {r}")
        need(type(s) is dict and s.get("slice") == "s2", f"{label}: dispatch {r.get('n')} slice {s}")
        stages.append(s.get("stage"))
        gens.append(s.get("generation"))
        if s.get("stage") == "SOLVE":
            c = s.get("counters")
            need(type(c) is dict and c.get("uncovered") == 0, f"{label}: uncovered counter {c}")
            need(type(s.get("iterations")) is int and s["iterations"] > 0, f"{label}: iterations")
            iters += s["iterations"]
            warm = max(warm, s.get("warm_reuses", 0))
    need(stages.count("SRFBEAT") == n_srfb, f"{label}: stages {stages}, expected {n_srfb} SRFBEAT")
    return {"dispatches": len(disp), "stages": stages, "generations": gens, "iterations": iters,
            "session_warm_reuses": warm}


# ------------------------------------------------------------------------------------------------------ steps
def step_families(args, bins, work, res):
    out = []
    for fam, source, deck, opts_want, n_disp, n_srfb in FAMILIES:
        t0 = time.monotonic()
        base = os.path.join(work, "fam_" + deck)
        st = stage(deck, os.path.join(base, "ora"), work)
        if source == "case":
            eo = st["options"]
            need(type(eo) is dict, f"{deck}: effective_options")
            for k, v in opts_want.items():
                need(eo.get(k) == v, f"{deck}: effective option {k}={eo.get(k)!r}, pre-registered {v!r}")
        else:
            for o in opts_want:
                need(o in st["options"], f"{deck}: manifest options {st['options']} lack {o}")
        ora_s = run_oracle(args.oracle, os.path.join(base, "ora"), st["refs"], deck)
        row = {"family": fam, "deck": deck, "deck_sha256": st["deck_sha256"], "oracle_s": ora_s, "backends": {}}
        for be, binary, gpu in (("cpu", bins["cpu_val_swangpu"], False), ("cuda", bins["cuda_val_swangpu"], True)):
            d = os.path.join(base, be)
            clone_stage(os.path.join(base, "ora"), d, st["inputs"], work)
            disp, wall = swangpu(binary, d, {"SWG_ADMIT": "implemented", "SWG_FALLBACK": "none", "SWG_BACKEND": be},
                                 gpu, args, f"{deck}[{be}]")
            info = check_s2_dispatches(disp, be, n_disp, n_srfb, f"{deck}[{be}]")
            info.update(compare_dirs(os.path.join(base, "ora"), d, st["inputs"], f"{deck}[{be}]"))
            info["wall_s"] = wall
            row["backends"][be] = info
        safe_rmtree(base, work)
        row["total_s"] = round(time.monotonic() - t0, 1)
        print(f"[s2-session-gate] family {fam} ({deck}): cpu+cuda 0 diffs vs serial "
              f"({len(row['backends']['cpu']['files'])} files)", flush=True)
        out.append(row)
    need(len(out) == len(FAMILIES), "family count")
    res["families"] = out


def apply_edits(path, edits, label):
    with open(path, "r") as f:
        s = f.read()
    for old, new in edits:
        need(s.count(old) == 1, f"{label}: pre-registered edit {old!r} matches {s.count(old)} times (want 1)")
        s = s.replace(old, new)
    with open(path, "w") as f:
        f.write(s)
    return sha256_file(path)


def step_variants(args, bins, work, res, only=None, backends=("cpu", "cuda")):
    out = []
    for fam, deck, edits, n_disp, n_srfb, witness in VARIANTS:
        if only is not None and fam not in only:
            continue
        t0 = time.monotonic()
        base = os.path.join(work, "var_" + fam)
        ora = os.path.join(base, "ora")
        st = stage(deck, ora, work)
        vsha = apply_edits(os.path.join(ora, "INPUT"), edits, fam)
        # live oracle only (the pinned outputs belong to the unedited deck); the exe identity was checked at start
        hot = os.path.join(ora, "swg_final.hot")
        unlink_stale(hot)
        rc, _, err, ora_s = run_cmd([args.oracle], cwd=ora, timeout_s=900)
        need(rc == 0 and os.path.isfile(hot), f"{fam}: oracle rc={rc} {err[-300:]}")
        need(not os.path.exists(os.path.join(ora, "Errfile")), f"{fam}: oracle wrote an Errfile (variant deck invalid)")
        row = {"family": fam, "base_deck": deck, "base_deck_sha256": st["deck_sha256"], "variant_input_sha256": vsha,
               "edits": [list(e) for e in edits], "oracle_s": round(ora_s, 3),
               "oracle_hot_sha256": sha256_file(hot), "witness": witness, "backends": {}}
        need(type(witness) is list, f"{fam}: witness list")
        for wi in witness:
            if wi.startswith("print:"):
                txt = wi[len("print:"):].strip()
                with open(os.path.join(ora, "PRINT"), "r", errors="replace") as f:
                    need(txt in f.read(), f"{fam}: oracle PRINT lacks {txt!r} (variant not discriminating)")
        for be in backends:
            binary, gpu = (bins["cpu_val_swangpu"], False) if be == "cpu" else (bins["cuda_val_swangpu"], True)
            d = os.path.join(base, be)
            clone_stage(ora, d, st["inputs"], work)
            disp, wall = swangpu(binary, d, {"SWG_ADMIT": "implemented", "SWG_FALLBACK": "none", "SWG_BACKEND": be},
                                 gpu, args, f"{fam}[{be}]")
            info = check_s2_dispatches(disp, be, n_disp, n_srfb, f"{fam}[{be}]")
            last = disp[-1].get("solve", {})
            for wi in witness:
                if wi == "warm_last":
                    g = info["generations"]
                    w = [r.get("solve", {}).get("warm_reuses") for r in disp]
                    need(len(g) >= 2 and g[-1] == g[-2] and type(w[-1]) is int and type(w[-2]) is int
                         and w[-1] == w[-2] + 1, f"{fam}[{be}]: last dispatch not a warm reuse (generations {g}, "
                         f"warm_reuses {w})")
                elif wi.startswith("it_last:"):
                    need(type(last.get("it")) is int and last["it"] == int(wi.split(":")[1]),
                         f"{fam}[{be}]: last dispatch IT {last.get('it')!r}, witness {wi}")
                elif wi.startswith("modgam_last:"):
                    need(type(last.get("modgam_in")) is int and last["modgam_in"] == int(wi.split(":")[1]),
                         f"{fam}[{be}]: last dispatch MODGAM {last.get('modgam_in')!r}, witness {wi}")
                else:
                    need(wi.startswith("print:"), f"{fam}: unknown witness {wi}")
            info["witness_record"] = {"generations": info["generations"],
                                      "warm_reuses": [r.get("solve", {}).get("warm_reuses") for r in disp],
                                      "it": [r.get("solve", {}).get("it") for r in disp],
                                      "modgam_in": [r.get("solve", {}).get("modgam_in") for r in disp]}
            info.update(compare_dirs(ora, d, st["inputs"], f"{fam}[{be}]"))
            info["wall_s"] = wall
            row["backends"][be] = info
        safe_rmtree(base, work)
        row["total_s"] = round(time.monotonic() - t0, 1)
        print(f"[s2-session-gate] variant {fam} ({deck}): {'+'.join(backends)} 0 diffs vs serial", flush=True)
        out.append(row)
    if only is None:
        need(len(out) == len(VARIANTS), "variant count")
    res["critic_r2_variants"] = out


def step_release_prod(args, bins, work, res):
    rel = []
    for deck in RELEASE_DECKS:
        base = os.path.join(work, "rel_" + deck)
        st = stage(deck, os.path.join(base, "ora"), work)
        run_oracle(args.oracle, os.path.join(base, "ora"), st["refs"], deck)
        variants = [("cpu_release", bins["cpu_rel_swangpu"], False, "release", "strict"),
                    ("cuda_release", bins["cuda_rel_swangpu"], True, "release", "strict"),
                    ("cpu_prod", bins["cpu_prod_swangpu"], False, "validation", "prod")]
        for name, binary, gpu, bkind, prof in variants:
            for fb in ("none", "cpu"):
                if name == "cpu_prod" and fb == "cpu":
                    continue
                d = os.path.join(base, f"{name}_{fb}")
                clone_stage(os.path.join(base, "ora"), d, st["inputs"], work)
                disp, _ = swangpu(binary, d, {"SWG_ADMIT": "implemented", "SWG_FALLBACK": fb}, gpu, args,
                                  f"{deck}[{name},{fb}]")
                need(len(disp) >= 1, f"{deck}[{name},{fb}]: no dispatch")
                r = disp[0]
                need(r.get("gpu_admitted") is False and r.get("backend") == "fortran" and r.get("binary") == bkind
                     and r.get("fp_profile") == prof, f"{deck}[{name},{fb}]: not refused: {r}")
                if fb == "none":
                    need(len(disp) == 1 and r.get("advance_status") == -4, f"{deck}[{name}]: advance {r}")
                    need(not os.path.exists(os.path.join(d, "swg_final.hot")), f"{deck}[{name}]: wrote outputs")
                    cmp_info = None
                else:
                    need(all(x.get("advance_status") == 1 and x.get("backend") == "fortran" for x in disp),
                         f"{deck}[{name},cpu]: not every dispatch on the Fortran path")
                    cmp_info = compare_dirs(os.path.join(base, "ora"), d, st["inputs"], f"{deck}[{name},cpu]")
                if name != "cpu_prod":
                    need("is gpu-implemented" in str(r.get("reason")), f"{deck}[{name}]: reason {r.get('reason')}")
                rel.append({"deck": deck, "variant": name, "fallback": fb, "advance_status": r.get("advance_status"),
                            "reason": r.get("reason"), "fortran_fallback_identical": cmp_info is not None})
        safe_rmtree(base, work)
    res["release_prod_refusal"] = rel


def step_print_refusals(args, bins, work, res):
    out = []
    for deck, frag in PRINT_REFUSALS:
        base = os.path.join(work, "prf_" + deck)
        st = stage(deck, os.path.join(base, "ora"), work)
        run_oracle(args.oracle, os.path.join(base, "ora"), st["refs"], deck)
        for fb in ("none", "cpu"):
            d = os.path.join(base, fb)
            clone_stage(os.path.join(base, "ora"), d, st["inputs"], work)
            disp, _ = swangpu(bins["cpu_val_swangpu"], d, {"SWG_ADMIT": "implemented", "SWG_FALLBACK": fb,
                                                           "SWG_BACKEND": "cpu"}, False, args, f"{deck}[refuse,{fb}]")
            need(len(disp) >= 1 and all(r.get("gpu_admitted") is False and r.get("backend") == "fortran" for r in disp),
                 f"{deck}[{fb}]: not refused: {[r.get('reason') for r in disp]}")
            need(frag in str(disp[0].get("reason")), f"{deck}[{fb}]: reason {disp[0].get('reason')}")
            if fb == "none":
                need(len(disp) == 1 and disp[0].get("advance_status") == -4, f"{deck}: advance {disp[0]}")
                need(not os.path.exists(os.path.join(d, "swg_final.hot")), f"{deck}: wrote outputs")
                out.append({"deck": deck, "fallback": fb, "advance_status": -4})
            else:
                need(all(r.get("advance_status") == 1 for r in disp), f"{deck}[cpu]: not on the Fortran path")
                info = compare_dirs(os.path.join(base, "ora"), d, st["inputs"], f"{deck}[cpu]")
                out.append({"deck": deck, "fallback": fb, "files": info["files"], "diff_files": 0, "print_equal": True})
        safe_rmtree(base, work)
    res["print_parity_refusals"] = out


def step_m1pos(args, bins, work, res):
    out = []
    for deck, want in M1POS_DECKS.items():
        base = os.path.join(work, "m1p_" + deck)
        st = stage(deck, os.path.join(base, "ora"), work)
        run_oracle(args.oracle, os.path.join(base, "ora"), st["refs"], deck)
        d = os.path.join(base, "cuda")
        clone_stage(os.path.join(base, "ora"), d, st["inputs"], work)
        disp, wall = swangpu(bins["cuda_rel_swangpu"], d, {"SWG_FALLBACK": "none"}, True, args, f"{deck}[m1pos]")
        need(len(disp) >= 1, f"{deck}: no dispatch")
        for r in disp:
            s = r.get("solve")
            need(r.get("gpu_admitted") is True and r.get("advance_status") == 0 and r.get("backend") == "cuda"
                 and r.get("binary") == "release" and type(s) is dict and s.get("slice") == want,
                 f"{deck}: not solved by the {want} slice on release CUDA: {r.get('reason')} {s}")
        info = compare_dirs(os.path.join(base, "ora"), d, st["inputs"], f"{deck}[m1pos]")
        out.append({"deck": deck, "dispatches": len(disp), "slice": want, "backend": "cuda", "wall_s": wall,
                    "files": info["files"], "diff_files": 0})
        safe_rmtree(base, work)
    res["m1pos_regression"] = out


def step_caps(args, bins, work, res):
    caps, out = [], []
    base = os.path.join(work, "caps")
    safe_rmtree(base, work)
    os.makedirs(base)
    for deck in CAPS_DECKS:
        d = os.path.join(base, deck)
        stage(deck, d, work)
        cap_pre = os.path.join(d, "cap")
        swangpu(bins["cpu_val_swangpu"], d, {"SWG_ADMIT": "implemented", "SWG_FALLBACK": "none", "SWG_BACKEND": "cpu",
                                             "SWG_CAPSULE": cap_pre, "SWG_CAPSULE_MAX": "4"}, False, args,
                f"{deck}[capsule]")
        got = sorted(os.path.join(d, f) for f in os.listdir(d) if f.startswith("cap.") and f.endswith(".swgc"))
        need(len(got) == 1, f"{deck}: capsules {got}")
        caps.append(got[0])
    for be, test_bin, gpu in (("cpu", bins["cpu_test_s2_session"], False), ("cuda", bins["cuda_test_s2_session"], True)):
        env = dict(os.environ)
        env["SWG_BACKEND"] = be
        env["TMPDIR"] = base
        cmd = [test_bin, "--caps"] + caps
        if gpu:
            cmd = [args.gpu_run, "--label", LANE, "--timeout", "1800", "--"] + cmd
        rc, so, se, _ = run_cmd(cmd, env=env, timeout_s=5400)
        need(rc == 0 and "fails=0" in so, f"test_s2_session --caps [{be}] rc={rc} {se[-600:]} {so[-300:]}")
        reals = [ln for ln in so.splitlines() if ln.startswith('{"real"')]
        n_want = 2 * len(caps) if be == "cuda" else len(caps)  # the CUDA build replays each capsule on cpu and cuda
        need(len(reals) == n_want, f"caps [{be}]: {reals}")
        for ln in reals:
            j = load_strict_line(ln)
            need(type(j.get("first_built_generation")) is bool and type(j.get("first_ms")) is float
                 and type(j.get("warm_ms")) is float, f"caps [{be}]: record {j}")
            # the CPU pass of each capsule is a real cold create; the CUDA pass reuses that generation (backend-agnostic)
            need(j["first_built_generation"] is (j["backend"] == "cpu"), f"caps [{be}]: generation reuse {j}")
            j["binary"] = be
            out.append(j)
    safe_rmtree(base, work)
    res["real_capsules"] = {"decks": CAPS_DECKS, "runs": out}


def load_strict_line(ln):
    recs = loads_jsonl_strict(ln + "\n")
    need(len(recs) == 1, "jsonl line")
    return recs[0]


def step_sanitizers(args, bins, work, res):
    out = {}
    env = dict(os.environ)
    env["ASAN_OPTIONS"] = "detect_leaks=1:abort_on_error=1"
    env["UBSAN_OPTIONS"] = "halt_on_error=1:print_stacktrace=1"
    env["TMPDIR"] = work
    env["SWG_BACKEND"] = "cpu"
    rc, so, se, wall = run_cmd([bins["asan_test_s2_session"]], env=env, timeout_s=3600)
    need(rc == 0 and "fails=0" in so and "ERROR: AddressSanitizer" not in se and "runtime error" not in se
         and "LeakSanitizer" not in se, f"ASan/UBSan test_s2_session rc={rc} {se[-800:]}")
    out["asan_ubsan"] = {"rc": rc, "summary": so.strip().splitlines()[-1], "wall_s": round(wall, 1)}
    env = dict(os.environ)
    env["TMPDIR"] = work
    env["SWG_BACKEND"] = "cuda"
    cmd = [args.gpu_run, "--label", LANE, "--timeout", "3600", "--", args.compute_sanitizer, "--tool", "memcheck",
           "--leak-check", "full", "--error-exitcode", "3", bins["cuda_test_s2_session"]]
    rc, so, se, wall = run_cmd(cmd, env=env, timeout_s=9000)
    allout = so + se
    need(rc == 0 and "ERROR SUMMARY: 0 errors" in allout and "fails=0" in so,
         f"compute-sanitizer memcheck rc={rc} {allout[-800:]}")
    leak = re.search(r"LEAK SUMMARY: (\d+) bytes leaked in (\d+) allocations", allout)
    need(leak is None or leak.group(1) == "0", f"compute-sanitizer leaks: {leak.group(0) if leak else ''}")
    out["cuda_memcheck"] = {"rc": rc, "summary": [ln for ln in so.splitlines() if ln.startswith("test_s2_session")][-1],
                            "error_summary": "0 errors", "wall_s": round(wall, 1)}
    res["sanitizers"] = out


def step_ctest_audit(args, work, res):
    out = {}
    for name, bdir, gpu in (("cpu", args.cpu_build, False), ("cuda", args.cuda_build, True)):
        env = dict(os.environ)
        env["TMPDIR"] = work
        cmd = ["ctest", "--test-dir", bdir, "-j", "4" if not gpu else "2", "--timeout", "1800"]
        if gpu:
            cmd = [args.gpu_run, "--label", LANE, "--timeout", "5400", "--"] + cmd
        rc, so, se, wall = run_cmd(cmd, env=env, timeout_s=9000)
        need(rc == 0, f"ctest {name} rc={rc} {so[-1500:]}")
        summ = parse_ctest_summary(so)
        need(re.search(r"Test +#\d+: s2_session \.+ +Passed", so) is not None, f"ctest {name}: s2_session not run")
        out[name] = {"total": summ["total"], "failed": summ["failed"], "line": summ["line"], "wall_s": round(wall, 1)}
    aud = os.path.join(work, "audit_release.json")
    unlink_stale(aud)
    rc, so, se, _ = run_cmd([sys.executable, "-I", os.path.join(REPO_ROOT, "tests", "m1pos", "audit_release.py"),
                             "--build-cuda", args.cuda_build, "--json", aud], timeout_s=3600)
    need(rc == 0 and os.path.isfile(aud), f"audit_release rc={rc} {so[-800:]} {se[-400:]}")
    a = load_strict(aud)
    need(a.get("ok") is True and a.get("failures") == [], f"audit_release not ok: {a.get('failures')}")
    out["audit_release"] = {"ok": True, "checks": {k: v for k, v in a.items() if k not in ("failures",)
                                                   and type(v) in (bool, int, str)}}
    res["ctest_audit"] = out


# ------------------------------------------------------------------------------------------------------ main
def git(*a):
    p = subprocess.run(["git", "-C", REPO_ROOT] + list(a), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                       check=False)
    need(p.returncode == 0, f"git {a}: {p.stderr}")
    return p.stdout


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cpu-build", required=True)
    ap.add_argument("--cuda-build", required=True)
    ap.add_argument("--asan-build", required=True)
    ap.add_argument("--oracle", required=True)
    ap.add_argument("--gpu-run", required=True)
    ap.add_argument("--compute-sanitizer", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--allow-dirty", action="store_true", help="development runs only: the verdict stays FAIL")
    args = ap.parse_args()
    unlink_stale(args.out_json)
    t0 = time.monotonic()
    res = {"lane": LANE, "gate": "M-S2G hosted S2Session", "pass": False, "steps_passed": [], "error": None}
    head = git("rev-parse", "HEAD").strip()
    dirty = git("status", "--porcelain", "--untracked-files=no").strip() != ""
    res["git_head"] = head
    res["git_dirty"] = dirty
    bins = {
        "cpu_val_swangpu": os.path.join(args.cpu_build, "val", "host", "swangpu"),
        "cpu_rel_swangpu": os.path.join(args.cpu_build, "host", "swangpu"),
        "cpu_prod_swangpu": os.path.join(args.cpu_build, "val_prod", "host", "swangpu"),
        "cuda_val_swangpu": os.path.join(args.cuda_build, "val", "host", "swangpu"),
        "cuda_rel_swangpu": os.path.join(args.cuda_build, "host", "swangpu"),
        "cpu_val_dso": os.path.join(args.cpu_build, "val", "libswg_host.so"),
        "cpu_rel_dso": os.path.join(args.cpu_build, "libswg_host.so"),
        "cpu_prod_dso": os.path.join(args.cpu_build, "val", "libswg_host_prod.so"),
        "cuda_val_dso": os.path.join(args.cuda_build, "val", "libswg_host.so"),
        "cuda_rel_dso": os.path.join(args.cuda_build, "libswg_host.so"),
        "cpu_test_s2_session": os.path.join(args.cpu_build, "test_s2_session"),
        "cuda_test_s2_session": os.path.join(args.cuda_build, "test_s2_session"),
        "asan_test_s2_session": os.path.join(args.asan_build, "test_s2_session"),
        "oracle": args.oracle,
    }
    work = os.path.realpath(args.work)
    os.makedirs(work, exist_ok=True)
    try:
        need(not dirty or args.allow_dirty, "git tree is dirty (gate evidence needs a clean commit)")
        shas = {}
        for k, p in bins.items():
            need(os.path.isfile(p), f"missing {k}: {p}")
            shas[k] = sha256_file(p)
        need(shas["oracle"] == PINNED_ORACLE_SHA256, f"oracle sha256 {shas['oracle']} != pinned")
        res["binaries_sha256"] = shas
        res["oracle_sha256"] = shas["oracle"]
        for name, fn in (("families", lambda: step_families(args, bins, work, res)),
                         ("critic_r2_variants", lambda: step_variants(args, bins, work, res)),
                         ("print_parity_refusals", lambda: step_print_refusals(args, bins, work, res)),
                         ("release_prod_refusal", lambda: step_release_prod(args, bins, work, res)),
                         ("m1pos_regression", lambda: step_m1pos(args, bins, work, res)),
                         ("real_capsules", lambda: step_caps(args, bins, work, res)),
                         ("sanitizers", lambda: step_sanitizers(args, bins, work, res)),
                         ("ctest_audit", lambda: step_ctest_audit(args, work, res))):
            print(f"[s2-session-gate] step {name} ...", flush=True)
            fn()
            res["steps_passed"].append(name)
        # the binaries must not have changed while the gate ran
        for k, p in bins.items():
            need(sha256_file(p) == shas[k], f"{k} changed during the gate")
        res["pass"] = not dirty
    except (GateError, OSError, subprocess.SubprocessError, ValueError, KeyError) as e:
        res["error"] = f"{type(e).__name__}: {e}"
        res["pass"] = False
    res["git_head_end"] = git("rev-parse", "HEAD").strip()
    if res["git_head_end"] != head:
        res["pass"] = False
        res["error"] = (res["error"] or "") + " | HEAD moved during the gate"
    res["wall_s"] = round(time.monotonic() - t0, 1)
    atomic_dump_json(res, args.out_json)
    print(f"[s2-session-gate] pass={res['pass']} steps={res['steps_passed']} error={res['error']}", flush=True)
    return 0 if res["pass"] is True else 1


if __name__ == "__main__":
    sys.exit(main())
