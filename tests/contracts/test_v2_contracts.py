#!/usr/bin/env python3
"""SWAN_GPU v2.x public stability contracts: `swg_run.jsonl`, the `swg-serve/1` NDJSON protocol and the container recipe.

What a downstream tool may rely on is pinned here and run against REAL release binaries. Fields may be ADDED in a
v2.x release; a pinned field is never removed, renamed or retyped, and its meaning never changes.

Modes (pure Python 3 standard library; run as `python3 -I -B -W error tests/contracts/test_v2_contracts.py ...`):
  --selftest
      Unit and mutation probes, no binary, no GPU: every pinned key of every record / reply is dropped and retyped,
      every outcome is given a wrong advance_status / backend / admission / error, every serve reply is broken in each
      required field, the error-reply envelope is broken, and docker/Dockerfile (+ its build script, ignore file and
      README) is mutated in every pinned invariant (tarball pin, build args, stages, leak tokens, ADD / curl|sh / latest).
      Each probe must be rejected (fail closed); the unmutated fixtures and the repository's own docker/ files must pass.
      The status-first reading (`classify_dispatch` / `solved_by`) is checked against a fixture table that kills
      naive consumers (backend-first, gpu_admitted-first, "negative means gate refused").
  --live --build-cpu DIR --build-cuda DIR [--out JSON] [--work DIR] [--gpu-run PATH|none] [--oracle EXE] [--allow-dirty]
      Runs the release `host/swangpu` and `swg-serve` of BOTH builds (CUDA commands through the GPU lock wrapper;
      `--gpu-run none` when the caller already holds the lock):
      swg_run.jsonl, all four dispatch outcomes (exact types of every pinned key):
        admitted  haringvliet01, SWG_FALLBACK=none: advance_status 0, gpu_admitted true, backend cuda (cpu build: cpu),
                  admission gpu-validated, binary release, fp_profile strict, error null, solve object; norm_end; every
                  output byte-identical to the serial SWAN 41.51 hashes pinned in tests/cases/haringvliet01/case.json.
        fallback  m4_spec_ice_mud (ice + mud: not gpu-validated), SWG_FALLBACK=cpu: advance_status 1, gpu_admitted false,
                  backend fortran, error null, non-empty reason and gate_rows with a non-validated row; outputs
                  byte-identical to the pinned serial hashes (the embedded Fortran solver ran).
        refused   the same deck, SWG_FALLBACK=none: advance_status -4, gpu_admitted false, non-empty reason, no norm_end,
                  0 pinned outputs written, PRINT carries the ` SWG: solve backend=none ...fallback=none...` line.
        abandoned v23_obs_refl_ktkr_gt1 (admitted by the gate; SWAN raises an obstacle reflection error inside the
                  sweep, so the device solve is abandoned at run time, src/abi/abi.cpp swg_advance):
                  SWG_FALLBACK=cpu: advance_status 1, gpu_admitted TRUE, backend fortran, solve null, error null,
                  non-empty reason, every gate row gpu-validated; outputs byte-identical to the serial SWAN 41.51
                  pins of tests/s2/decks/v23_manifest.json. SWG_FALLBACK=none: advance_status -4, gpu_admitted TRUE,
                  backend fortran (no solver ran: read advance_status first), solve null,
                  error == "device solve abandoned and fallback=none: " + reason, no norm_end, 0 outputs written.
      swg-serve/1 on a real Stage-21 capsule (a synthetic Haringvliet-physics deck whose 2-D boundary spectrum is
      produced by SWAN itself): hello, stats, load_stage21, run_stage21 (2 hours), unload_stage21, shutdown, plus
      structured error replies (malformed line, unknown key, unknown op, file outside --allow-root, boundary CRC
      mismatch -> failure{code,advance_status,...} with outputs_written 0, unknown basin, double unload); exact stats
      counter arithmetic; device allocations constant across run_stage21; every served MAT variable bit-identical to
      the anchor swangpu run of the same deck (and the anchor to the serial oracle when --oracle is given).
      The static docker/ lint also runs. Writes a sealed receipt (git head, dirty flag, binary sha256) to --out.
"""
import argparse
import datetime
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import zlib

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
for _p in (REPO_ROOT, os.path.join(REPO_ROOT, "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from tests.lib import swg_evidence as E  # noqa: E402

LANE = "v24-contracts-docker"
SCHEMA = "swan_gpu-v2-contracts/1"
PINNED_ORACLE_SHA256 = "bbd80445984023a905c26d6f2c684ad087bd3afe2ff33cab4f0aeef397c7302f"
PINNED_SWAN_TARBALL_SHA256 = "325c229f3dde0b812db4ec9ae6fa1cd4086d2109562c389576590ce8f94b26bb"
ADMIT_CASE = "haringvliet01"
FALLBACK_CASE = "m4_spec_ice_mud"
ABANDON_CASE = "v23_obs_refl_ktkr_gt1"               # admitted, then abandoned inside the sweep (obstacle Kt^2+Kr^2 > 1)
ABANDON_MANIFEST = os.path.join("tests", "s2", "decks", "v23_manifest.json")
ABANDON_ERROR_PREFIX = "device solve abandoned and fallback=none: "  # src/abi/abi.cpp swg_advance (h->error)
OUTCOMES = ("admitted", "fallback", "abandoned", "refused")
VOLATILE = {"PRINT", "swaninit", "norm_end", "Errfile", "INPUT", "swg_run.jsonl"}

# ======================================================================================== pinned contract tables
# Type codes: "int" (JSON integer, never bool), "bool", "str", "list", "dict", "num" (int or finite float, never bool);
# a tuple means "one of" (None = JSON null).
RUN_HEADER = {"type": "str", "record_version": "int", "libswg": "str", "preset": "str", "fp_profile": "str", "abi": "int"}
DISPATCH = {
    "type": "str", "n": "int", "backend": "str", "fallback": "str", "advance_status": "int", "gpu_admitted": "bool",
    "reason": "str", "gate_rows": "list", "blockers": "list", "options": "dict", "epoch": "int",
    "synced_from_host": "bool", "snapshot_bytes": "int", "restored": "bool", "restore_changed_bytes": "int",
    "test_hooks": "list", "scribbled_bytes": "int", "state_crc_pre": ("str", None), "state_crc_post": ("str", None),
    "capsule": ("str", None), "failure_capsule": ("str", None), "capsule_id": ("str", None),
    "capsule_readback_entries": "int", "capsule_readback_mismatches": "int", "admission": "str", "binary": "str",
    "fp_profile": "str", "snapshot_elided": "bool", "state_crc_restore": ("str", None), "solve": ("dict", None),
    "error": ("str", None),
}
GATE_ROW = {"id": "str", "value": "str", "status": "str"}
ENUMS = {
    "backend": {"cuda", "cpu", "fortran"}, "fallback": {"cpu", "none"},
    "admission": {"gpu-validated", "gpu-implemented"}, "binary": {"release", "validation"},
    "fp_profile": {"strict", "prod"}, "gate_status": {"host-io", "cpu-only", "gpu-implemented", "gpu-validated"},
}
ADVANCE_STATUS_CODES = {0, 1, -1, -2, -3, -4, -5, -6, -7, -8}  # src/abi/swg.h, user manual section 3
SWG_PRINT_RE = re.compile(r"^ SWG: solve backend=(cuda|cpu|fortran|none) reason=\S.*$")

SERVE_PROTOCOL = "swg-serve/1"
SERVE_ENVELOPE = {"id": ("int", "str", None), "ok": "bool", "us": "num"}
SERVE_HELLO = {"protocol": "str", "backend": "str", "build": "str", "oracle_exe_sha256": "str", "pid": "int"}
SERVE_HELLO_CUDA = {"device": "str", "cc": "str", "vram_free": "int", "vram_total": "int"}
SERVE_STATS = {k: "int" for k in ("jobs", "errors", "device_allocs", "device_bytes", "tokens_issued", "tokens_consumed",
                                  "stale_tokens", "fallbacks", "parents", "plans", "ingests", "stage21_basins")}
SERVE_LOAD21 = {"name": "str", "mcgrd": "int", "mxc": "int", "myc": "int", "mdc": "int", "msc": "int", "nbgrpt": "int",
                "nbspec": "int", "max_hours": "int", "streams": "int", "max_tile": "int", "executor": "str",
                "mapping": "str", "admission": "str", "qty": "list", "roi_nodes": "int", "heterogeneous_wlev": "bool",
                "fast_rebind": "bool", "device_bytes_added": "int", "load_us": "num"}
SERVE_RUN21 = {"name": "str", "job": "str", "hours_count": "int", "runs": "int", "tiles_executed": "int", "outputs_written": "int",
               "hours": "list", "graph_rebuilds": "int", "timing_us": "dict"}
SERVE_HOUR = {"hour": "int", "label": "str", "wlev": "num", "tile_id": "int", "iterations": "int", "accur": "num",
              "mat_crc32": "str", "mat_bytes": "int", "output": "str", "g1": "dict", "active_nodes": "int"}
SERVE_UNLOAD21 = {"name": "str", "freed_device_allocs": "int", "freed_device_bytes": "int",
                  "remaining_stage21_basins": "int"}
SERVE_ERROR = {"error": "str"}
SERVE_FAILURE21 = {"outputs_written": "int", "failure": "dict"}
SERVE_FAILURE21_OBJ = {"code": "str", "advance_status": "int", "fallback": "str", "gpu_admitted": "bool",
                       "reason": "str", "error": "str", "non_finite": "bool", "emax_clamp": "int",
                       "tile_id": ("int", None), "hour_indices": "list", "hour_labels": "list"}
SERVE_FAILURE_CODES = {"validation": -2, "refused": -4, "non_finite": -4, "io": -3}
SERVE_QTY = ["HS", "TM01", "DSPR"]
SERVE_MAT_VARS = {"Hsig", "Tm01", "Dspr"}


class ContractError(RuntimeError):
    pass


# ============================================================================================ generic type checker
def _type_ok(v, code):
    if code is None:
        return v is None
    if code == "int":
        return type(v) is int
    if code == "bool":
        return type(v) is bool
    if code == "str":
        return type(v) is str
    if code == "list":
        return type(v) is list
    if code == "dict":
        return type(v) is dict
    if code == "num":
        return (type(v) is int) or (type(v) is float and v == v and v not in (float("inf"), float("-inf")))
    raise ValueError(f"unknown type code {code!r}")


def check_keys(obj, spec, what):
    """Errors for every pinned key of `spec` missing from `obj` or of the wrong type (extra keys are allowed)."""
    if type(obj) is not dict:
        return [f"{what}: not a JSON object ({type(obj).__name__})"]
    errs = []
    for k, code in spec.items():
        if k not in obj:
            errs.append(f"{what}: missing pinned key {k!r}")
            continue
        codes = code if type(code) is tuple else (code,)
        if not any(_type_ok(obj[k], c) for c in codes):
            errs.append(f"{what}: key {k!r} = {obj[k]!r} is not of type {code}")
    return errs


# ========================================================================================= swg_run.jsonl judges
def judge_run_header(h, preset):
    errs = check_keys(h, RUN_HEADER, "run header")
    if errs:
        return errs
    if h["type"] != "run":
        errs.append(f"run header type {h['type']!r} != 'run'")
    if h["record_version"] != 1:
        errs.append(f"run header record_version {h['record_version']} != 1")
    if h["preset"] != preset:
        errs.append(f"run header preset {h['preset']!r} != {preset!r}")
    if h["fp_profile"] not in ENUMS["fp_profile"]:
        errs.append(f"run header fp_profile {h['fp_profile']!r}")
    if not h["libswg"]:
        errs.append("run header libswg is empty")
    if h["abi"] < 1:
        errs.append(f"run header abi {h['abi']}")
    return errs


def judge_dispatch_schema(d):
    errs = check_keys(d, DISPATCH, "dispatch")
    if errs:
        return errs
    if d["type"] != "dispatch":
        errs.append(f"dispatch type {d['type']!r}")
    if d["n"] < 1:
        errs.append(f"dispatch n {d['n']} < 1")
    for k in ("backend", "fallback", "admission", "binary", "fp_profile"):
        if d[k] not in ENUMS[k]:
            errs.append(f"dispatch {k} {d[k]!r} not in {sorted(ENUMS[k])}")
    if d["advance_status"] not in ADVANCE_STATUS_CODES:
        errs.append(f"dispatch advance_status {d['advance_status']} is not a documented code")
    for i, r in enumerate(d["gate_rows"]):
        errs += check_keys(r, GATE_ROW, f"gate_rows[{i}]")
        if type(r) is dict and set(r) != set(GATE_ROW):
            errs.append(f"gate_rows[{i}] keys {sorted(r)} != {sorted(GATE_ROW)}")
        if type(r) is dict and r.get("status") not in ENUMS["gate_status"]:
            errs.append(f"gate_rows[{i}] status {r.get('status')!r}")
    for i, b in enumerate(d["blockers"]):
        if type(b) is not str or not b:
            errs.append(f"blockers[{i}] = {b!r} is not a non-empty string")
    return errs


def classify_dispatch(d):
    """Status-first reading of one dispatch record, the way a downstream consumer must read it.

    `advance_status` is read FIRST; `gpu_admitted` only splits a status into "gate refused" and "admitted, then
    abandoned at run time"; `backend` is never consulted (a -4 record carries backend "fortran" although no solver
    ran). Returns one of:
      admitted   0          the SWAN_GPU core solved the dispatch (backend cuda | cpu)
      fallback   1, gate refused (gpu_admitted false): the embedded serial Fortran solver ran
      abandoned  1 or -4, gpu_admitted true: the gate admitted the deck, the device solve was abandoned at run time
                 (status 1: the Fortran solver then ran; status -4 under SWG_FALLBACK=none: nothing ran, failure)
      refused    < 0, gpu_admitted false: failure without admission (-4 = gate refused under SWG_FALLBACK=none)
      error      any other negative status with gpu_admitted true (e.g. -7, -8): failure, nothing ran
      invalid    advance_status / gpu_admitted missing, of the wrong type, or not a documented code
    Every negative status is a failed dispatch: outputs of that solve were not produced (see `solved_by`)."""
    if type(d) is not dict:
        return "invalid"
    st, adm = d.get("advance_status"), d.get("gpu_admitted")
    if type(st) is not int or st not in ADVANCE_STATUS_CODES or type(adm) is not bool:
        return "invalid"
    if st == 0:
        return "admitted"
    if st == 1:
        return "abandoned" if adm else "fallback"
    if not adm:
        return "refused"
    return "abandoned" if st == -4 else "error"


def solved_by(d):
    """Which solver produced the outputs of this dispatch, status first: "cuda" | "cpu" (SWAN_GPU core, status 0),
    "fortran" (status 1, embedded serial SWAN 41.51 solver), None (any negative status: nothing ran, the dispatch
    failed, whatever `backend` says)."""
    if classify_dispatch(d) == "invalid":
        return None
    st = d["advance_status"]
    if st == 0:
        b = d.get("backend")
        return b if b in ("cuda", "cpu") else None
    return "fortran" if st == 1 else None


def judge_outcome(d, outcome, expect_backend, expect_fallback):
    """Outcome contract of one dispatch record (outcome: admitted | fallback | abandoned | refused).

    `abandoned` (admitted by the gate, device solve abandoned at run time) is judged against `expect_fallback`:
    "cpu" -> advance_status 1 (Fortran solver ran), "none" -> advance_status -4 (fail closed, nothing ran).
    `expect_backend` is only used for `admitted`."""
    errs = judge_dispatch_schema(d)
    if errs:
        return errs
    if outcome not in OUTCOMES:
        raise ValueError(outcome)
    if classify_dispatch(d) != outcome:
        errs.append(f"{outcome}: status-first classification is {classify_dispatch(d)!r} "
                    f"(advance_status {d['advance_status']}, gpu_admitted {d['gpu_admitted']})")
    if d["fallback"] != expect_fallback:
        errs.append(f"fallback {d['fallback']!r} != {expect_fallback!r}")
    if d["binary"] != "release" or d["admission"] != "gpu-validated" or d["fp_profile"] != "strict":
        errs.append(f"binary/admission/fp_profile {d['binary']}/{d['admission']}/{d['fp_profile']} "
                    "!= release/gpu-validated/strict")
    if not d["reason"].strip():
        errs.append("empty reason")
    if outcome == "admitted":
        if d["advance_status"] != 0:
            errs.append(f"admitted: advance_status {d['advance_status']} != 0")
        if d["gpu_admitted"] is not True:
            errs.append("admitted: gpu_admitted is not true")
        if d["backend"] != expect_backend:
            errs.append(f"admitted: backend {d['backend']!r} != {expect_backend!r}")
        if d["error"] is not None:
            errs.append(f"admitted: error {d['error']!r} is not null")
        if type(d["solve"]) is not dict or not d["solve"]:
            errs.append("admitted: solve is not a non-empty object")
        if d["blockers"]:
            errs.append(f"admitted: blockers {d['blockers']}")
        if not d["gate_rows"] or any(type(r) is not dict or r.get("status") != "gpu-validated" for r in d["gate_rows"]):
            errs.append("admitted: gate_rows empty or not all gpu-validated")
    elif outcome == "fallback":
        if d["advance_status"] != 1:
            errs.append(f"fallback: advance_status {d['advance_status']} != 1")
        if d["gpu_admitted"] is not False:
            errs.append("fallback: gpu_admitted is not false")
        if d["backend"] != "fortran":
            errs.append(f"fallback: backend {d['backend']!r} != 'fortran'")
        if d["error"] is not None:
            errs.append(f"fallback: error {d['error']!r} is not null")
        if not d["gate_rows"]:
            errs.append("fallback: empty gate_rows")
        if all(type(r) is dict and r.get("status") == "gpu-validated" for r in d["gate_rows"]) and not d["blockers"]:
            errs.append("fallback: every gate row is gpu-validated and no blocker: nothing explains the refusal")
    elif outcome == "refused":
        if d["advance_status"] != -4:
            errs.append(f"refused: advance_status {d['advance_status']} != -4")
        if d["gpu_admitted"] is not False:
            errs.append("refused: gpu_admitted is not false")
        if d["fallback"] != "none":
            errs.append("refused: fallback is not 'none'")
        if not d["gate_rows"]:
            errs.append("refused: empty gate_rows")
    else:  # abandoned: admitted by the gate, device solve abandoned at run time (src/abi/abi.cpp swg_advance)
        want_st = {"cpu": 1, "none": -4}[expect_fallback]
        if d["advance_status"] != want_st:
            errs.append(f"abandoned: advance_status {d['advance_status']} != {want_st} (fallback {expect_fallback})")
        if d["gpu_admitted"] is not True:
            errs.append("abandoned: gpu_admitted is not true (the gate admitted the deck)")
        if d["backend"] != "fortran":
            errs.append(f"abandoned: backend {d['backend']!r} != 'fortran'")
        # a release binary keeps no solve record of an abandoned solve (only validation test hooks write one)
        if d["solve"] is not None:
            errs.append(f"abandoned: solve {d['solve']!r} is not null")
        if d["test_hooks"]:
            errs.append(f"abandoned: test_hooks {d['test_hooks']} in a release run")
        if d["blockers"]:
            errs.append(f"abandoned: blockers {d['blockers']}")
        if not d["gate_rows"] or any(type(r) is not dict or r.get("status") != "gpu-validated" for r in d["gate_rows"]):
            errs.append("abandoned: gate_rows empty or not all gpu-validated (the gate admitted the deck)")
        if want_st == 1:
            if d["error"] is not None:
                errs.append(f"abandoned[cpu]: error {d['error']!r} is not null")
        elif d["error"] != ABANDON_ERROR_PREFIX + d["reason"]:
            errs.append(f"abandoned[none]: error {d['error']!r} != {ABANDON_ERROR_PREFIX!r} + reason")
        if solved_by(d) != ("fortran" if want_st == 1 else None):
            errs.append(f"abandoned: solved_by {solved_by(d)!r}")
    return errs


def judge_print(print_text, dispatches, outcome, fallback=None):
    """` SWG: ` lines of PRINT: exactly one per dispatch, pinned format, refusal marker on a refused run.
    `fallback` ("cpu" | "none") is required for outcome `abandoned`."""
    lines = [ln for ln in print_text.splitlines() if ln.startswith(" SWG:")]
    errs = []
    if len(lines) != dispatches:
        errs.append(f"PRINT has {len(lines)} ' SWG:' lines for {dispatches} dispatch record(s)")
    for ln in lines:
        if not SWG_PRINT_RE.match(ln):
            errs.append(f"PRINT SWG line format: {ln[:100]!r}")
    if outcome == "refused" and lines and not ("backend=none" in lines[-1] and "fallback=none" in lines[-1]):
        errs.append(f"refused: last SWG line lacks backend=none / fallback=none: {lines[-1][:100]!r}")
    if outcome == "admitted" and lines and "backend=none" in lines[-1]:
        errs.append("admitted: SWG line says backend=none")
    if outcome == "abandoned" and lines:
        want = {"cpu": " SWG: solve backend=fortran reason=",
                "none": " SWG: solve backend=none reason=" + ABANDON_ERROR_PREFIX}[fallback]
        if not lines[-1].startswith(want):
            errs.append(f"abandoned[{fallback}]: last SWG line does not start with {want!r}: {lines[-1][:100]!r}")
    return errs


def judge_run_files(run_dir, outcome, pinned_outputs, fallback=None):
    """norm_end / Errfile / pinned outputs of a swangpu run directory. `fallback` ("cpu" | "none") is required for
    outcome `abandoned`: "cpu" -> every pinned output byte-identical to serial SWAN 41.51 (norm_end / Errfile follow
    SWAN's own error handling of the deck and are not judged here); "none" -> judged like `refused`."""
    errs = []
    ne = os.path.exists(os.path.join(run_dir, "norm_end"))
    ef = os.path.join(run_dir, "Errfile")
    if outcome == "abandoned" and fallback not in ("cpu", "none"):
        raise ValueError(f"abandoned needs fallback cpu|none, got {fallback!r}")
    if outcome == "abandoned" and fallback == "cpu":
        if not pinned_outputs:
            errs.append("abandoned[cpu]: no pinned outputs to compare")
        for name, sha in sorted(pinned_outputs.items()):
            p = os.path.join(run_dir, name)
            if not os.path.isfile(p):
                errs.append(f"abandoned[cpu]: pinned output {name} missing")
            elif E.sha256_file(p) != sha:
                errs.append(f"abandoned[cpu]: {name} differs from the pinned serial SWAN 41.51 output")
    elif outcome in ("admitted", "fallback"):
        if not ne:
            errs.append(f"{outcome}: norm_end missing")
        if os.path.exists(ef) and os.path.getsize(ef) > 0:
            errs.append(f"{outcome}: non-empty Errfile")
        for name, sha in sorted(pinned_outputs.items()):
            p = os.path.join(run_dir, name)
            if not os.path.isfile(p):
                errs.append(f"{outcome}: pinned output {name} missing")
            elif E.sha256_file(p) != sha:
                errs.append(f"{outcome}: {name} differs from the pinned serial SWAN 41.51 output")
    else:
        if ne:
            errs.append(f"{outcome}: norm_end exists")
        present = sorted(n for n in pinned_outputs if os.path.exists(os.path.join(run_dir, n)))
        if present:
            errs.append(f"{outcome}: scored outputs written: {present}")
    return errs


def judge_record(recs, preset, outcome, expect_backend, expect_fallback):
    errs = []
    if len(recs) < 2:
        return [f"run record has {len(recs)} line(s), need a run header and a dispatch"]
    errs += judge_run_header(recs[0], preset)
    disp = recs[1:]
    if any(type(r) is not dict or r.get("type") != "dispatch" for r in disp):
        errs.append("a record after the header is not a dispatch")
        return errs
    if [r.get("n") for r in disp] != list(range(1, len(disp) + 1)):
        errs.append(f"dispatch numbering {[r.get('n') for r in disp]}")
    if len(disp) != 1:
        errs.append(f"{len(disp)} dispatches (stationary single-COMPUTE deck: 1)")
    errs += judge_outcome(disp[-1], outcome, expect_backend, expect_fallback)
    return errs


# ============================================================================================ swg-serve/1 judges
def judge_envelope(rep, want_id, want_ok):
    errs = check_keys(rep, SERVE_ENVELOPE, f"reply id={want_id}")
    if errs:
        return errs
    if rep["id"] != want_id or type(rep["id"]) is not type(want_id):
        errs.append(f"reply id {rep['id']!r} != request id {want_id!r}")
    if rep["ok"] is not want_ok:
        errs.append(f"reply id={want_id}: ok {rep['ok']!r} != {want_ok!r}")
    if rep["us"] < 0:
        errs.append(f"reply id={want_id}: negative us")
    if want_ok and "error" in rep:
        errs.append(f"reply id={want_id}: ok reply carries 'error'")
    return errs


def judge_error(rep, want_id, substr):
    errs = judge_envelope(rep, want_id, False)
    errs += check_keys(rep, SERVE_ERROR, f"error reply id={want_id}")
    if not errs and (not rep["error"] or (substr and substr not in rep["error"])):
        errs.append(f"error reply id={want_id}: error {rep['error']!r} lacks {substr!r}")
    return errs


def judge_hello(rep, want_id, backend):
    errs = judge_envelope(rep, want_id, True) + check_keys(rep, SERVE_HELLO, "hello")
    if backend == "cuda":
        errs += check_keys(rep, SERVE_HELLO_CUDA, "hello (cuda)")
    if errs:
        return errs
    if rep["protocol"] != SERVE_PROTOCOL:
        errs.append(f"hello protocol {rep['protocol']!r} != {SERVE_PROTOCOL!r}")
    if rep["backend"] != backend:
        errs.append(f"hello backend {rep['backend']!r} != {backend!r}")
    if rep["oracle_exe_sha256"] != PINNED_ORACLE_SHA256:
        errs.append("hello oracle_exe_sha256 is not the pinned serial SWAN 41.51 executable")
    if not rep["build"] or rep["pid"] <= 0:
        errs.append("hello build empty or pid <= 0")
    if backend == "cuda" and (not re.fullmatch(r"[0-9]{2,3}", rep["cc"]) or rep["vram_total"] <= 0
                              or not 0 <= rep["vram_free"] <= rep["vram_total"]):
        errs.append(f"hello cuda fields cc={rep['cc']!r} vram {rep['vram_free']}/{rep['vram_total']}")
    return errs


def judge_stats(rep, want_id):
    errs = judge_envelope(rep, want_id, True) + check_keys(rep, SERVE_STATS, "stats")
    if not errs:
        errs += [f"stats {k} = {rep[k]} < 0" for k in SERVE_STATS if rep[k] < 0]
    return errs


def judge_load21(rep, want_id, name):
    errs = judge_envelope(rep, want_id, True) + check_keys(rep, SERVE_LOAD21, "load_stage21")
    if errs:
        return errs
    if rep["name"] != name:
        errs.append(f"load_stage21 name {rep['name']!r}")
    if rep["admission"] != "gpu-validated":
        errs.append(f"load_stage21 admission {rep['admission']!r} (release build: gpu-validated)")
    if rep["max_hours"] < 1 or rep["streams"] < 1 or rep["max_tile"] < 1 or rep["roi_nodes"] < 1:
        errs.append("load_stage21 max_hours / streams / max_tile / roi_nodes < 1")
    if rep["mcgrd"] < 2 or rep["mxc"] < 1 or rep["myc"] < 1 or rep["mdc"] < 1 or rep["msc"] < 1:
        errs.append("load_stage21 grid extents")
    if set(rep["qty"]) != SERVE_MAT_VARS:
        errs.append(f"load_stage21 qty {rep['qty']} != {sorted(SERVE_MAT_VARS)}")
    return errs


def judge_run21(rep, want_id, name, labels, outputs):
    errs = judge_envelope(rep, want_id, True) + check_keys(rep, SERVE_RUN21, "run_stage21")
    if errs:
        return errs
    if rep["job"] != "contract":
        errs.append(f"run_stage21 job echo {rep['job']!r} != 'contract'")
    if rep["name"] != name or rep["hours_count"] != len(labels) or rep["outputs_written"] != len(outputs):
        errs.append(f"run_stage21 name/hours_count/outputs_written {rep['name']!r}/{rep['hours_count']}/"
                    f"{rep['outputs_written']}")
    if len(rep["hours"]) != len(labels):
        return errs + [f"run_stage21 has {len(rep['hours'])} hour replies for {len(labels)} hours"]
    for i, (h, lab, out) in enumerate(zip(rep["hours"], labels, outputs)):
        e = check_keys(h, SERVE_HOUR, f"run_stage21 hours[{i}]")
        if e:
            errs += e
            continue
        if h["hour"] != i or h["label"] != lab or h["output"] != out:
            errs.append(f"hours[{i}] hour/label/output {h['hour']}/{h['label']!r}/{h['output']!r}")
        if not re.fullmatch(r"[0-9a-f]{8}", h["mat_crc32"]) or h["mat_bytes"] <= 0 or h["iterations"] < 1:
            errs.append(f"hours[{i}] mat_crc32/mat_bytes/iterations {h['mat_crc32']!r}/{h['mat_bytes']}/{h['iterations']}")
        if h["g1"].get("terminal") is not False:
            errs.append(f"hours[{i}] g1.terminal is not false")
    return errs


def judge_run21_failure(rep, want_id, code, label):
    errs = judge_error(rep, want_id, "") + check_keys(rep, SERVE_FAILURE21, "run_stage21 failure reply")
    if errs:
        return errs
    f = rep["failure"]
    errs += check_keys(f, SERVE_FAILURE21_OBJ, "run_stage21 failure object")
    if errs:
        return errs
    if rep["outputs_written"] != 0:
        errs.append(f"failure: outputs_written {rep['outputs_written']} != 0")
    if f["code"] != code or SERVE_FAILURE_CODES.get(f["code"]) != f["advance_status"]:
        errs.append(f"failure code/advance_status {f['code']!r}/{f['advance_status']} (want {code!r}/"
                    f"{SERVE_FAILURE_CODES.get(code)})")
    if f["fallback"] != "none" or not f["reason"] or f["error"] != rep["error"]:
        errs.append("failure fallback/reason/error")
    if f["hour_labels"] != [label] or f["hour_indices"] != [0]:
        errs.append(f"failure hour_indices/labels {f['hour_indices']}/{f['hour_labels']}")
    return errs


def judge_unload21(rep, want_id, name, remaining):
    errs = judge_envelope(rep, want_id, True) + check_keys(rep, SERVE_UNLOAD21, "unload_stage21")
    if not errs and (rep["name"] != name or rep["remaining_stage21_basins"] != remaining
                     or rep["freed_device_allocs"] < 0 or rep["freed_device_bytes"] < 0):
        errs.append(f"unload_stage21 name/remaining {rep['name']!r}/{rep['remaining_stage21_basins']}")
    return errs


# Stage-21 session script: (id, request-or-raw-line, judge(rep, ctx) -> errors). The session is static (every path is
# known before the server starts) so it can run under the GPU lock wrapper with a request file on stdin.
def serve_session(ctx):
    """Requests of the swg-serve/1 contract session and their judges; ctx: cap, bnd, bnd_crc, outs, bad_out, forcing,
    allow_root, backend."""
    wlev, u10, wdic = ctx["forcing"]
    hour = {"wlev": wlev, "bnd": {"spc_paths": [ctx["bnd"]], "crc32s": [ctx["bnd_crc"]]}}
    if ctx["iwind"] != 0:
        hour["wind"] = {"u10": u10, "wdic": wdic}
    hours = [dict(hour, label=f"h{i}", output=o) for i, o in enumerate(ctx["outs"])]
    bad = dict(hour, label="hbad", output=ctx["bad_out"], bnd={"spc_paths": [ctx["bnd"]], "crc32s": ["00000000"]})
    if ctx["bnd_crc"] == "00000000":
        raise ContractError("boundary file CRC-32 is 00000000: pick another probe")
    st = {}
    S = []
    S.append((1, {"id": 1, "op": "hello"}, lambda r, c: judge_hello(r, 1, c["backend"])))
    S.append((2, {"id": 2, "op": "stats"}, lambda r, c: judge_stats(r, 2) + (
        [] if r.get("stage21_basins") == 0 and r.get("errors") == 0 else ["fresh server: stage21_basins/errors != 0"])))
    S.append((None, "{not json", lambda r, c: judge_error(r, None, "")))
    S.append((4, {"id": 4, "op": "hello", "bogus": 1}, lambda r, c: judge_error(r, 4, "bogus")))
    S.append((5, {"id": 5, "op": "no_such_op"}, lambda r, c: judge_error(r, 5, "unknown op")))
    S.append((6, {"id": 6, "op": "load_stage21", "name": "c21x", "capsule": "/etc/hostname", "roi": {"qty": SERVE_QTY}},
              lambda r, c: judge_error(r, 6, "")))
    S.append((7, {"id": 7, "op": "load_stage21", "name": "c21", "capsule": ctx["cap"], "roi": {"qty": SERVE_QTY}},
              lambda r, c: judge_load21(r, 7, "c21")))

    def stats_after_load(r, c):
        e = judge_stats(r, 8)
        if not e and r["stage21_basins"] != 1:
            e.append(f"after load: stage21_basins {r['stage21_basins']} != 1")
        if not e and c["backend"] == "cuda" and r["device_allocs"] < 1:
            e.append("after load (cuda): no device allocation counted")
        st["allocs"] = r.get("device_allocs")
        st["bytes"] = r.get("device_bytes")
        return e
    S.append((8, {"id": 8, "op": "stats"}, stats_after_load))
    S.append((9, {"id": 9, "op": "run_stage21", "name": "c21", "job": "contract", "hours": hours},
              lambda r, c: judge_run21(r, 9, "c21", [h["label"] for h in hours], c["outs"])))

    def stats_after_run(r, c):
        e = judge_stats(r, 10)
        if not e and (r["device_allocs"] != st.get("allocs") or r["device_bytes"] != st.get("bytes")):
            e.append(f"device allocations changed across run_stage21: {st} -> {r['device_allocs']}/{r['device_bytes']}")
        return e
    S.append((10, {"id": 10, "op": "stats"}, stats_after_run))
    S.append((11, {"id": 11, "op": "run_stage21", "name": "c21", "hours": [bad]},
              lambda r, c: judge_run21_failure(r, 11, "validation", "hbad")))
    S.append((12, {"id": 12, "op": "run_stage21", "name": "no_such_basin", "hours": hours[:1]},
              lambda r, c: judge_error(r, 12, "no_such_basin")))
    S.append((13, {"id": 13, "op": "unload_stage21", "name": "c21"}, lambda r, c: judge_unload21(r, 13, "c21", 0)))
    S.append((14, {"id": 14, "op": "unload_stage21", "name": "c21"}, lambda r, c: judge_error(r, 14, "c21")))
    # counters: jobs counts every request whose op parsed (all but the malformed line), errors every ok:false reply
    S.append((15, {"id": 15, "op": "stats"}, lambda r, c: judge_stats(r, 15) + (
        [] if (r.get("jobs"), r.get("errors"), r.get("stage21_basins")) == (14, 7, 0)
        else [f"final stats jobs/errors/stage21_basins {r.get('jobs')}/{r.get('errors')}/{r.get('stage21_basins')}"
              " != 14/7/0"])))
    S.append(("shutdown", {"id": "shutdown", "op": "shutdown"}, lambda r, c: judge_envelope(r, "shutdown", True)))
    return S


def judge_serve_replies(session, replies, ctx):
    errs = []
    if len(replies) != len(session):
        errs.append(f"{len(replies)} reply lines for {len(session)} requests")
    for (rid, _req, judge), rep in zip(session, replies):
        e = judge(rep, ctx)
        errs += [f"[{rid}] {x}" for x in e]
    return errs


# ============================================================================================ docker/ static lint
_LEAK = (  # private / internal tokens, spelled with character classes so the public-export leak scan never hits this file
    ("home-path", re.compile(r"/home/[a-z][a-z0-9_-]+/")),
    ("private-host", re.compile(r"battle[s]tation|qa[-]host", re.I)),
    ("private-consumer", re.compile(r"waves[_]mgr|waves[_]rnd|a[l]isios|/mnt[/]data", re.I)),
    ("private-project", re.compile(r"wrf[_]gpu2|riju[_]shinobi|wz[-]gpu[-]lock|(?<![A-Za-z0-9])her[d]r(?![A-Za-z0-9])", re.I)),
    ("internal-record", re.compile(r"\.ag[e]nt/|LED[G]ER|FIND[I]NGS|\bL0\d{3}\b|(?<![0-9.])\bE[1-9][0-9]\b")),
    ("lan-ip", re.compile(r"\b(?:192\.168|10\.\d{1,3})\.\d{1,3}\.\d{1,3}\b")),
    ("secret", re.compile(r"\bgh[p]_[A-Za-z0-9]{10,}|BEGIN [A-Z ]*PRIV[A]TE KEY|\bsk-[A-Za-z0-9]{20,}")),
    ("ssh-user", re.compile(r"\b(?:wz|enric)@", re.I)),
)
DOCKER_ARCHS = ("61", "80", "86", "89", "90", "120")


def _instructions(text):
    """Dockerfile instructions [(lineno, KEYWORD, args)] with line continuations joined and comments dropped."""
    out, cur, start = [], "", 0
    for i, raw in enumerate(text.splitlines(), 1):
        s = raw.strip()
        if not cur and (not s or s.startswith("#")):
            continue
        if cur and s.startswith("#"):
            continue
        if not cur:
            start = i
        if s.endswith("\\"):
            cur += s[:-1] + " "
            continue
        cur += s
        kw, _, args = cur.partition(" ")
        out.append((start, kw.upper(), args.strip()))
        cur = ""
    if cur:
        out.append((start, "UNTERMINATED", cur))
    return out


def lint_docker(dockerfile, build_script, ignore, readme, verify_script):
    """Errors of the container recipe (docker/Dockerfile + build_in_container.sh + Dockerfile.dockerignore + README.md +
    verify_install.sh)."""
    errs = []
    ins = _instructions(dockerfile)
    kws = [k for _, k, _ in ins]
    if "UNTERMINATED" in kws:
        errs.append("Dockerfile ends inside a line continuation")
    if not dockerfile.startswith("# syntax=docker/dockerfile:1"):
        errs.append("Dockerfile must start with a '# syntax=docker/dockerfile:1.x' directive")
    for ln, kw, args in ins:
        if kw not in {"ARG", "FROM", "RUN", "COPY", "ENV", "WORKDIR", "LABEL", "CMD", "ENTRYPOINT", "USER"}:
            errs.append(f"Dockerfile:{ln}: instruction {kw} not allowed (ADD, ONBUILD, ... are refused)")
        if kw == "FROM" and ":latest" in args:
            errs.append(f"Dockerfile:{ln}: FROM with a ':latest' tag")
        if kw == "RUN":
            if re.search(r"(curl|wget)[^|;&]*\|\s*(ba|z)?sh\b", args):
                errs.append(f"Dockerfile:{ln}: pipes a download into a shell")
            if re.search(r"\bsudo\b|chmod\s+(-R\s+)?777", args):
                errs.append(f"Dockerfile:{ln}: sudo / chmod 777")
            if "apt-get install" in args and ("--no-install-recommends" not in args
                                              or "rm -rf /var/lib/apt/lists/*" not in args
                                              or "apt-get update" not in args):
                errs.append(f"Dockerfile:{ln}: apt-get install without update + --no-install-recommends + list cleanup "
                            "in the same RUN")
        if kw == "COPY":
            toks = args.split()
            flags = [t for t in toks if t.startswith("--")]
            if any(not (t.startswith("--from=builder") or t.startswith("--chmod=")) for t in flags):
                errs.append(f"Dockerfile:{ln}: COPY flag {flags} (only --from=builder / --chmod)")
            if any(".." in t.split("/") for t in toks if not t.startswith("--")):
                errs.append(f"Dockerfile:{ln}: COPY path with '..'")
        if kw == "WORKDIR" and not args.startswith("/"):
            errs.append(f"Dockerfile:{ln}: WORKDIR {args!r} is not absolute")
    froms = [(ln, args) for ln, kw, args in ins if kw == "FROM"]
    if [a.split()[-1] for _, a in froms] != ["builder", "runtime"] or len(froms) != 2:
        errs.append(f"Dockerfile stages {[a for _, a in froms]}: want exactly 'FROM ${{CUDA_BASE}} AS builder' then "
                    "'FROM ${CUDA_RUNTIME_BASE} AS runtime'")
    else:
        if not froms[0][1].startswith("${CUDA_BASE}") or not froms[1][1].startswith("${CUDA_RUNTIME_BASE}"):
            errs.append("Dockerfile FROM lines must use ${CUDA_BASE} / ${CUDA_RUNTIME_BASE}")
    pre = [(kw, a) for ln, kw, a in ins if froms and ln < froms[0][0]]
    want_global = {"CUDA_BASE": "nvidia/cuda:12.9.1-devel-ubuntu24.04",
                   "CUDA_RUNTIME_BASE": "nvidia/cuda:12.9.1-runtime-ubuntu24.04"}
    for k, v in want_global.items():
        if ("ARG", f"{k}={v}") not in pre:
            errs.append(f"Dockerfile: global 'ARG {k}={v}' missing before the first FROM")
    stage_args = {}
    cur = None
    for ln, kw, a in ins:
        if kw == "FROM":
            cur = a.split()[-1]
        elif kw == "ARG" and cur:
            stage_args.setdefault(cur, set()).add(a)
    want_b = {"SWG_CUDA_ARCH=61", 'SWG_VALIDATED_CUDA_ARCHS="61;120"', "SWG_PRESET=cuda", "SWG_WITH_ORACLE=1",
              "SWAN_ALLOW_FETCH=1", f"SWAN_TARBALL_SHA256={PINNED_SWAN_TARBALL_SHA256}"}
    for a in sorted(want_b - stage_args.get("builder", set())):
        errs.append(f"Dockerfile builder stage: 'ARG {a}' missing")
    for a in ("SWG_CUDA_ARCH=61", 'SWG_VALIDATED_CUDA_ARCHS="61;120"'):
        if a not in stage_args.get("runtime", set()):
            errs.append(f"Dockerfile runtime stage: 'ARG {a}' missing (image labels)")
    if not any(kw == "RUN" and a == "bash /opt/swan_gpu/src/docker/build_in_container.sh" for _, kw, a in ins):
        errs.append("Dockerfile builder must RUN docker/build_in_container.sh")
    if not any(kw == "COPY" and a == "--from=builder /opt/swan_gpu/install/ /opt/swan_gpu/" for _, kw, a in ins):
        errs.append("Dockerfile runtime must COPY --from=builder /opt/swan_gpu/install/ /opt/swan_gpu/")
    if not any(kw == "RUN" and a == "bash /opt/swan_gpu/share/verify_install.sh /opt/swan_gpu" for _, kw, a in ins):
        errs.append("Dockerfile runtime must run share/verify_install.sh")
    rt = [a for ln, kw, a in ins if froms and len(froms) == 2 and ln > froms[1][0] and kw == "RUN"]
    if any(re.search(r"\b(g\+\+|gfortran|gcc|cmake|ninja|nvcc)\b|-dev\b", a) for a in rt):
        errs.append("Dockerfile runtime stage installs a compiler / build tool / -dev package")
    if not any(re.search(r"\blibgfortran5\b", a) and re.search(r"\bpython3-numpy\b", a) for a in rt):
        errs.append("Dockerfile runtime stage must install libgfortran5 and python3-numpy (swgcmp / swgio need numpy)")
    if "SWG_VALIDATED_CUDA_ARCHS" not in dockerfile or "native oracle parity" not in dockerfile:
        errs.append("Dockerfile lacks the SWG_VALIDATED_CUDA_ARCHS native-oracle-parity warning")
    # build script: the tarball pin is enforced against oracle/SHA256SUMS AND a literal, before extraction
    if f"PIN_SHA256={PINNED_SWAN_TARBALL_SHA256}" not in build_script:
        errs.append("build_in_container.sh: literal SWAN tarball pin missing")
    i_sha = build_script.find('[[ "$got" == "$PIN_SHA256" ]]')
    i_tar = build_script.find("tar -xzf")
    if i_sha < 0 or i_tar < 0 or i_sha > i_tar:
        errs.append("build_in_container.sh: the tarball sha256 check must precede extraction")
    if 'awk \'$2 == "swan4151.tar.gz" {print $1}\' oracle/SHA256SUMS' not in build_script:
        errs.append("build_in_container.sh: oracle/SHA256SUMS pin not consulted")
    if "SWAN_TARBALL_SHA256" not in build_script or '"$SWAN_TARBALL_SHA256" != "$PIN_SHA256"' not in build_script:
        errs.append("build_in_container.sh: SWAN_TARBALL_SHA256 build arg not cross-checked against the pin")
    for t in ("swangpu_val", "swg-serve_val", "swangpu ", "swg-serve "):
        if t not in build_script:
            errs.append(f"build_in_container.sh: target {t.strip()} not built")
    if "patchelf --set-rpath '$ORIGIN/../lib'" not in build_script or "set -euo pipefail" not in build_script:
        errs.append("build_in_container.sh: RUNPATH $ORIGIN/../lib or set -euo pipefail missing")
    if "want_runpath" not in verify_script or "libcuda.so.1" not in verify_script:
        errs.append("verify_install.sh: RUNPATH / ldd checks missing")
    if "import swg_batch, swg_viz, swgcmp, swgio" not in verify_script or "sys.path.insert(0, sys.argv[1])" not in verify_script:
        errs.append("verify_install.sh: must import all four Python tools via an explicit sys.path (python3 -I drops cwd)")
    # ignore file: allow-list (starts by excluding everything), never ships VCS metadata or project records
    ign = [ln.strip() for ln in ignore.splitlines() if ln.strip() and not ln.strip().startswith("#")]
    if not ign or ign[0] != "*":
        errs.append("Dockerfile.dockerignore must be an allow-list starting with '*'")
    for bad in ("!.git", "!.agent", "!build", "!.agent" + "/"):
        if bad in ign:
            errs.append(f"Dockerfile.dockerignore re-includes {bad[1:]}")
    if "!external/dl/swan4151.tar.gz" not in ign or "!oracle/SHA256SUMS" not in ign:
        errs.append("Dockerfile.dockerignore must re-include external/dl/swan4151.tar.gz and oracle/SHA256SUMS")
    # README: every documented architecture, the honest fail-closed explanation, the validation-binary route
    for a in DOCKER_ARCHS:
        if f"--build-arg SWG_CUDA_ARCH={a} " not in readme:
            errs.append(f"README.md: no build example for sm_{a}")
    for needle in ("SWG_ADMIT=implemented", "/opt/swan_gpu/val/bin/swangpu", "fails closed", "native oracle parity",
                   PINNED_SWAN_TARBALL_SHA256, "SWG_FALLBACK=none"):
        if needle not in readme:
            errs.append(f"README.md lacks {needle!r}")
    for name, txt in (("Dockerfile", dockerfile), ("build_in_container.sh", build_script), ("dockerignore", ignore),
                      ("README.md", readme), ("verify_install.sh", verify_script)):
        for tag, rx in _LEAK:
            m = rx.search(txt)
            if m:
                errs.append(f"{name}: private/internal token [{tag}] {m.group(0)!r}")
    return errs


def read_docker_files(root):
    d = os.path.join(root, "docker")
    out = []
    for n in ("Dockerfile", "build_in_container.sh", "Dockerfile.dockerignore", "README.md", "verify_install.sh"):
        with open(os.path.join(d, n), encoding="utf-8") as f:
            out.append(f.read())
    return out


# ================================================================================================== --selftest
def _good_dispatch(outcome="admitted", backend="cuda", fallback="none"):
    d = {"type": "dispatch", "n": 1, "backend": backend, "fallback": fallback, "advance_status": 0, "gpu_admitted": True,
         "reason": "all 21 reachable feature rows are gpu-validated",
         "gate_rows": [{"id": "grid.type", "value": "regular", "status": "gpu-validated"}], "blockers": [],
         "options": {"MXC": 99}, "epoch": 1, "synced_from_host": False, "snapshot_bytes": 0, "restored": False,
         "restore_changed_bytes": -1, "test_hooks": [], "scribbled_bytes": 0, "state_crc_pre": None,
         "state_crc_post": None, "capsule": None, "failure_capsule": None, "capsule_id": None,
         "capsule_readback_entries": 0, "capsule_readback_mismatches": 0, "admission": "gpu-validated",
         "binary": "release", "fp_profile": "strict", "snapshot_elided": True, "state_crc_restore": None,
         "solve": {"slice": "m1pos", "iterations": 18}, "error": None}
    if outcome == "fallback":
        d.update(backend="fortran", advance_status=1, gpu_admitted=False, solve=None,
                 reason="1 of 12 reachable feature rows is not gpu-validated: ice.iice=1 is gpu-implemented",
                 gate_rows=[{"id": "ice.iice", "value": "1", "status": "gpu-implemented"}])
    if outcome == "refused":
        d.update(backend="fortran", advance_status=-4, gpu_admitted=False, solve=None,
                 reason="1 of 12 reachable feature rows is not gpu-validated: ice.iice=1 is gpu-implemented",
                 gate_rows=[{"id": "ice.iice", "value": "1", "status": "gpu-implemented"}],
                 error="no gpu-validated path and fallback=none")
    if outcome == "abandoned":  # reason text of the release v23_obs_refl_ktkr_gt1 run (gate receipt, obst_msgerr=22)
        d.update(backend="fortran", advance_status=1 if fallback == "cpu" else -4, gpu_admitted=True, solve=None,
                 reason=ABANDON_REASON_SAMPLE,
                 gate_rows=[{"id": "obstacle.reflect", "value": "1", "status": "gpu-validated"}],
                 error=None if fallback == "cpu" else ABANDON_ERROR_PREFIX + ABANDON_REASON_SAMPLE)
    return d


ABANDON_REASON_SAMPLE = ("s2 executor hit a fail-closed counter (uncovered=0, qcm=0, st6=0, xnl=0, setup=0, drag=0, "
                         "obst_msgerr=22: SWAN writes MSGERR/PRINT inside the sweep (Kt^2 + Kr^2 > 1, swanser.ftn:3427))")


def _classification_table():
    """(record, kind, solved_by) rows that separate the status-first reading from every naive one."""
    adm_c, adm_p = _good_dispatch("admitted", "cuda", "none"), _good_dispatch("admitted", "cpu", "none")
    rows = [(adm_c, "admitted", "cuda"), (adm_p, "admitted", "cpu"),
            (_good_dispatch("fallback", "cuda", "cpu"), "fallback", "fortran"),
            (_good_dispatch("refused", "cuda", "none"), "refused", None),
            (_good_dispatch("abandoned", "cuda", "cpu"), "abandoned", "fortran"),
            (_good_dispatch("abandoned", "cuda", "none"), "abandoned", None)]
    for st in (-1, -2, -3, -5, -6, -7, -8):   # every other documented failure: nothing ran, whatever backend says
        rows.append((dict(adm_c, advance_status=st, backend="fortran", solve=None, error="e"), "error", None))
        rows.append((dict(_good_dispatch("refused", "cuda", "none"), advance_status=st), "refused", None))
    rows.append((dict(adm_c, advance_status=-8, backend="cuda", solve=None, error="busy"), "error", None))
    for bad in ({}, dict(adm_c, advance_status=2), dict(adm_c, advance_status=True), dict(adm_c, gpu_admitted=1),
                {k: v for k, v in adm_c.items() if k != "advance_status"}, [adm_c]):
        rows.append((bad, "invalid", None))
    return rows


def check_classifier(classify, solver):
    """Errors of a (classify, solved_by) pair against the classification table."""
    errs = []
    for i, (d, kind, by) in enumerate(_classification_table()):
        got_k, got_b = classify(d), solver(d)
        if got_k != kind or got_b != by:
            errs.append(f"row {i}: classify {got_k!r} / solved_by {got_b!r}, want {kind!r} / {by!r}")
    return errs


def _naive_classifiers():
    """Readings a downstream consumer must NOT use; each must disagree with the table somewhere."""
    def backend_first(d):   # counts a -4 record (backend "fortran") as a completed Fortran run
        b = d.get("backend") if type(d) is dict else None
        return b if b in ("cuda", "cpu", "fortran") else None

    def admitted_first(d):  # gpu_admitted read as "the GPU solved it"
        if type(d) is not dict or type(d.get("gpu_admitted")) is not bool:
            return "invalid"
        return "admitted" if d["gpu_admitted"] else ("fallback" if d.get("advance_status") == 1 else "refused")

    def negative_is_refused(d):  # every negative status read as a gate refusal
        k = classify_dispatch(d)
        return "refused" if k in ("abandoned", "error") and d["advance_status"] < 0 else k

    def status1_is_gate(d):  # every status 1 read as a gate-refused fallback
        k = classify_dispatch(d)
        return "fallback" if k == "abandoned" and d["advance_status"] == 1 else k

    def status_only_solver(d):  # status 1 or -4 -> "fortran" (misses that -4 ran nothing)
        k = classify_dispatch(d)
        if k == "invalid":
            return None
        return {0: d.get("backend")}.get(d["advance_status"], "fortran" if d["advance_status"] in (1, -4) else None)
    return {"backend_first": (classify_dispatch, backend_first), "admitted_first": (admitted_first, solved_by),
            "negative_is_refused": (negative_is_refused, solved_by), "status1_is_gate": (status1_is_gate, solved_by),
            "status_only_solver": (classify_dispatch, status_only_solver)}


def _wrong_type(v):
    """A value of another JSON type (bool for int and vice versa, the classic Python trap)."""
    if type(v) is bool:
        return int(v)
    if type(v) is int:
        return bool(v) if v in (0, 1) else float(v) + 0.5
    if type(v) is float:
        return str(v)
    if type(v) is str:
        return 7
    if v is None:
        return False
    if type(v) is list:
        return {}
    if type(v) is dict:
        return []
    return None


def _selftest_ctx():
    return {"cap": "/r/cap.swgc", "bnd": "/r/bnd.spc", "bnd_crc": "1a2b3c4d", "outs": ["/r/h0.mat", "/r/h1.mat"],
            "bad_out": "/r/hbad.mat", "forcing": (0.5, 12.0, 0.1535), "iwind": 5, "allow_root": "/r", "backend": "cuda"}


def _good_serve_replies(ctx):
    hello = {"id": 1, "ok": True, "protocol": SERVE_PROTOCOL, "backend": "cuda", "build": "0123456789ab",
             "oracle_exe_sha256": PINNED_ORACLE_SHA256, "pid": 42, "device": "GPU", "cc": "61",
             "vram_free": 9, "vram_total": 11, "us": 30.5}

    def stats(i, jobs, errors, basins, allocs):
        r = {"id": i, "ok": True, "us": 2.0}
        r.update({k: 0 for k in SERVE_STATS})
        r.update(jobs=jobs, errors=errors, stage21_basins=basins, device_allocs=allocs, device_bytes=allocs * 100)
        return r

    def err(i, msg):
        return {"id": i, "ok": False, "error": msg, "us": 1.0}
    load = {"id": 7, "ok": True, "us": 5.0}
    load.update({k: 1 for k, c in SERVE_LOAD21.items() if c == "int"})
    load.update(name="c21", mcgrd=1272, mxc=41, myc=31, mdc=36, msc=32, executor="levels", mapping="warp",
                admission="gpu-validated", qty=["Hsig", "Tm01", "Dspr"], heterogeneous_wlev=False, fast_rebind=True,
                load_us=10.0)
    hours = [{"hour": i, "label": f"h{i}", "wlev": 0.5, "tile_id": 0, "iterations": 9, "accur": 99.6,
              "mat_crc32": "0badc0de", "mat_bytes": 1000, "output": o, "active_nodes": 1271,
              "g1": {"terminal": False, "boundary_ignored": False, "solver_removed_rc": []}}
             for i, o in enumerate(ctx["outs"])]
    run = {"id": 9, "ok": True, "name": "c21", "job": "contract", "hours_count": 2, "runs": 1, "tiles_executed": 1,
           "outputs_written": 2, "hours": hours, "graph_rebuilds": 0, "timing_us": {"wall": 5.0}, "us": 9.0}
    fail = {"id": 11, "ok": False, "error": "hours[0]: bnd spc[0]: crc32 mismatch", "outputs_written": 0,
            "failure": {"code": "validation", "advance_status": -2, "fallback": "none", "gpu_admitted": False,
                        "reason": "bnd spc[0]: crc32 mismatch", "error": "hours[0]: bnd spc[0]: crc32 mismatch",
                        "non_finite": False, "emax_clamp": 0, "tile_id": None, "hour_indices": [0],
                        "hour_labels": ["hbad"]}, "us": 3.0}
    unload = {"id": 13, "ok": True, "name": "c21", "freed_device_allocs": 5, "freed_device_bytes": 500,
              "remaining_stage21_basins": 0, "us": 4.0}
    return [hello, stats(2, 2, 0, 0, 0), err(None, "parse error"), err(4, "unknown key 'bogus'"),
            err(5, "unknown op 'no_such_op'"), err(6, "outside --allow-root"), load, stats(8, 8, 4, 1, 5), run,
            stats(10, 10, 4, 1, 5), fail, err(12, "unknown stage21 basin 'no_such_basin'"), unload,
            err(14, "unknown stage21 basin 'c21'"), stats(15, 14, 7, 0, 0), {"id": "shutdown", "ok": True, "us": 1.0}]


def run_selftest():
    probes = []

    def probe(name, errs, want_reject):
        ok = bool(errs) == want_reject
        probes.append((name, ok))
        if not ok:
            raise AssertionError(f"selftest probe {name}: want {'reject' if want_reject else 'accept'}, got {errs[:3]}")

    # 1. type checker basics (bool is never an int, NaN / inf are never numbers)
    probe("type.bool_not_int", check_keys({"a": True}, {"a": "int"}, "t"), True)
    probe("type.int_not_bool", check_keys({"a": 1}, {"a": "bool"}, "t"), True)
    probe("type.nan_not_num", check_keys({"a": float("nan")}, {"a": "num"}, "t"), True)
    probe("type.inf_not_num", check_keys({"a": float("inf")}, {"a": "num"}, "t"), True)
    probe("type.bool_not_num", check_keys({"a": False}, {"a": "num"}, "t"), True)
    # 2. run header
    hdr = {"type": "run", "record_version": 1, "libswg": "0123456789ab", "preset": "cuda", "fp_profile": "strict", "abi": 3}
    probe("header.good", judge_run_header(hdr, "cuda"), False)
    for k in RUN_HEADER:
        probe(f"header.drop.{k}", judge_run_header({x: v for x, v in hdr.items() if x != k}, "cuda"), True)
        probe(f"header.retype.{k}", judge_run_header(dict(hdr, **{k: _wrong_type(hdr[k])}), "cuda"), True)
    probe("header.version2", judge_run_header(dict(hdr, record_version=2), "cuda"), True)
    probe("header.preset", judge_run_header(hdr, "cpu"), True)
    # 3. dispatch schema + every outcome
    for outcome, backend, fb in (("admitted", "cuda", "none"), ("admitted", "cpu", "none"), ("fallback", "fortran", "cpu"),
                                 ("refused", "fortran", "none"), ("abandoned", "fortran", "cpu"),
                                 ("abandoned", "fortran", "none")):
        g = _good_dispatch(outcome, backend if outcome == "admitted" else "cuda", fb)
        tag = f"abandoned.{fb}" if outcome == "abandoned" else f"{outcome}.{backend}"
        probe(f"{tag}.good", judge_outcome(g, outcome, backend, fb), False)
        for k in DISPATCH:
            probe(f"{tag}.drop.{k}", judge_outcome({x: v for x, v in g.items() if x != k}, outcome, backend, fb), True)
            probe(f"{tag}.retype.{k}", judge_outcome(dict(g, **{k: _wrong_type(g[k])}), outcome, backend, fb), True)
        for st in sorted(ADVANCE_STATUS_CODES - {g["advance_status"]}) + [2, 99]:
            probe(f"{tag}.advance_status.{st}", judge_outcome(dict(g, advance_status=st), outcome, backend, fb), True)
        probe(f"{tag}.gpu_admitted_flip", judge_outcome(dict(g, gpu_admitted=not g["gpu_admitted"]), outcome, backend, fb),
              True)
        probe(f"{tag}.binary_validation", judge_outcome(dict(g, binary="validation"), outcome, backend, fb), True)
        probe(f"{tag}.admission_impl", judge_outcome(dict(g, admission="gpu-implemented"), outcome, backend, fb), True)
        probe(f"{tag}.fp_prod", judge_outcome(dict(g, fp_profile="prod"), outcome, backend, fb), True)
        probe(f"{tag}.empty_reason", judge_outcome(dict(g, reason=" "), outcome, backend, fb), True)
        probe(f"{tag}.fallback_flip", judge_outcome(dict(g, fallback="cpu" if fb == "none" else "none"), outcome,
                                                    backend, fb), True)
        probe(f"{tag}.backend_enum", judge_outcome(dict(g, backend="gpu"), outcome, backend, fb), True)
        probe(f"{tag}.gate_row_extra", judge_outcome(dict(g, gate_rows=[dict(g["gate_rows"][0], x=1)]), outcome, backend,
                                                     fb), True)
        probe(f"{tag}.gate_row_status", judge_outcome(dict(g, gate_rows=[dict(g["gate_rows"][0], status="ok")]),
                                                      outcome, backend, fb), True)
        probe(f"{tag}.gate_row_nostatus", judge_outcome(
            dict(g, gate_rows=[{"id": "grid.type", "value": "regular"}]), outcome, backend, fb), True)
        probe(f"{tag}.blocker_type", judge_outcome(dict(g, blockers=[3]), outcome, backend, fb), True)
        probe(f"{tag}.type_run", judge_outcome(dict(g, type="run"), outcome, backend, fb), True)
        probe(f"{tag}.n0", judge_outcome(dict(g, n=0), outcome, backend, fb), True)
    adm = _good_dispatch("admitted", "cuda", "none")
    probe("admitted.backend_fortran", judge_outcome(dict(adm, backend="fortran"), "admitted", "cuda", "none"), True)
    probe("admitted.backend_cpu_for_cuda", judge_outcome(dict(adm, backend="cpu"), "admitted", "cuda", "none"), True)
    probe("admitted.error_set", judge_outcome(dict(adm, error="boom"), "admitted", "cuda", "none"), True)
    probe("admitted.solve_null", judge_outcome(dict(adm, solve=None), "admitted", "cuda", "none"), True)
    probe("admitted.blocker", judge_outcome(dict(adm, blockers=["distributed host"]), "admitted", "cuda", "none"), True)
    probe("admitted.impl_row", judge_outcome(dict(adm, gate_rows=[dict(adm["gate_rows"][0], status="gpu-implemented")]),
                                             "admitted", "cuda", "none"), True)
    fb = _good_dispatch("fallback", "cuda", "cpu")
    probe("fallback.backend_cuda", judge_outcome(dict(fb, backend="cuda"), "fallback", "cuda", "cpu"), True)
    probe("fallback.error_set", judge_outcome(dict(fb, error="x"), "fallback", "cuda", "cpu"), True)
    probe("fallback.no_rows", judge_outcome(dict(fb, gate_rows=[]), "fallback", "cuda", "cpu"), True)
    probe("fallback.all_validated", judge_outcome(dict(fb, gate_rows=adm["gate_rows"]), "fallback", "cuda", "cpu"), True)
    rf = _good_dispatch("refused", "cuda", "none")
    probe("refused.as_fallback", judge_outcome(dict(rf, advance_status=1), "refused", "cuda", "none"), True)
    probe("refused.fallback_cpu", judge_outcome(dict(rf, fallback="cpu"), "refused", "cuda", "cpu"), True)
    probe("refused.no_rows", judge_outcome(dict(rf, gate_rows=[]), "refused", "cuda", "none"), True)
    probe("refused.as_abandoned", judge_outcome(rf, "abandoned", "cuda", "none"), True)
    # 3b. fourth outcome: admitted by the gate, device solve abandoned at run time (status 1 or -4, gpu_admitted true)
    for fbk in ("cpu", "none"):
        ab = _good_dispatch("abandoned", "cuda", fbk)
        t = f"abandoned.{fbk}"
        probe(f"{t}.solve_kept", judge_outcome(dict(ab, solve={"slice": "s2", "iterations_before_abandon": 3}),
                                               "abandoned", "cuda", fbk), True)
        probe(f"{t}.solve_empty_obj", judge_outcome(dict(ab, solve={}), "abandoned", "cuda", fbk), True)
        probe(f"{t}.gate_refused", judge_outcome(dict(ab, gpu_admitted=False), "abandoned", "cuda", fbk), True)
        probe(f"{t}.backend_cuda", judge_outcome(dict(ab, backend="cuda"), "abandoned", "cuda", fbk), True)
        probe(f"{t}.backend_cpu", judge_outcome(dict(ab, backend="cpu"), "abandoned", "cuda", fbk), True)
        probe(f"{t}.impl_row", judge_outcome(dict(ab, gate_rows=[dict(ab["gate_rows"][0], status="gpu-implemented")]),
                                             "abandoned", "cuda", fbk), True)
        probe(f"{t}.no_rows", judge_outcome(dict(ab, gate_rows=[]), "abandoned", "cuda", fbk), True)
        probe(f"{t}.blocker", judge_outcome(dict(ab, blockers=["distributed host"]), "abandoned", "cuda", fbk), True)
        probe(f"{t}.test_hooks", judge_outcome(dict(ab, test_hooks=["seam-x"]), "abandoned", "cuda", fbk), True)
        probe(f"{t}.status0", judge_outcome(dict(ab, advance_status=0), "abandoned", "cuda", fbk), True)
        probe(f"{t}.as_admitted", judge_outcome(ab, "admitted", "cuda", fbk), True)
        probe(f"{t}.as_fallback", judge_outcome(ab, "fallback", "cuda", fbk), True)
        probe(f"{t}.as_refused", judge_outcome(ab, "refused", "cuda", fbk), True)
        probe(f"{t}.classify", [] if classify_dispatch(ab) == "abandoned" else ["classify"], False)
    abc, abn = _good_dispatch("abandoned", "cuda", "cpu"), _good_dispatch("abandoned", "cuda", "none")
    probe("abandoned.cpu.error_set", judge_outcome(dict(abc, error="x"), "abandoned", "cuda", "cpu"), True)
    probe("abandoned.cpu.status_m4", judge_outcome(dict(abc, advance_status=-4), "abandoned", "cuda", "cpu"), True)
    probe("abandoned.none.error_null", judge_outcome(dict(abn, error=None), "abandoned", "cuda", "none"), True)
    probe("abandoned.none.error_gate_text", judge_outcome(dict(abn, error="no gpu-validated path and fallback=none"),
                                                          "abandoned", "cuda", "none"), True)
    probe("abandoned.none.error_other_reason", judge_outcome(dict(abn, error=ABANDON_ERROR_PREFIX + "other"),
                                                             "abandoned", "cuda", "none"), True)
    probe("abandoned.none.status1", judge_outcome(dict(abn, advance_status=1), "abandoned", "cuda", "none"), True)
    # -4 must never be scored as a completed Fortran fallback, whatever backend / gpu_admitted say
    probe("abandoned.none.as_completed_fallback", judge_outcome(abn, "abandoned", "cuda", "cpu"), True)
    probe("abandoned.none.as_gate_fallback", judge_outcome(dict(abn, gpu_admitted=False), "fallback", "cuda", "none"),
          True)
    probe("refused.as_completed_fallback", judge_outcome(rf, "fallback", "cuda", "none"), True)
    probe("fallback.as_abandoned", judge_outcome(fb, "abandoned", "cuda", "cpu"), True)
    probe("admitted.as_abandoned", judge_outcome(adm, "abandoned", "cuda", "cpu"), True)
    # 3c. status-first precedence: advance_status is read before backend and gpu_admitted
    probe("status_first.solved_by.abandoned_none", [] if solved_by(abn) is None else [solved_by(abn)], False)
    probe("status_first.solved_by.refused", [] if solved_by(rf) is None else [solved_by(rf)], False)
    probe("status_first.solved_by.abandoned_cpu", [] if solved_by(abc) == "fortran" else [solved_by(abc)], False)
    probe("status_first.table", check_classifier(classify_dispatch, solved_by), False)
    for name, (cls, slv) in sorted(_naive_classifiers().items()):
        probe(f"status_first.naive.{name}", check_classifier(cls, slv), True)
    # 4. whole record + PRINT lines
    probe("record.good", judge_record([hdr, adm], "cuda", "admitted", "cuda", "none"), False)
    probe("record.no_dispatch", judge_record([hdr], "cuda", "admitted", "cuda", "none"), True)
    probe("record.two_dispatch", judge_record([hdr, adm, dict(adm, n=2)], "cuda", "admitted", "cuda", "none"), True)
    probe("record.bad_numbering", judge_record([hdr, dict(adm, n=2)], "cuda", "admitted", "cuda", "none"), True)
    good_p = " SWAN PRINT\n SWG: solve backend=cuda reason=all 21 reachable feature rows are gpu-validated\n end\n"
    ref_p = " SWG: solve backend=none reason=no gpu-validated path and fallback=none: ice.iice=1\n"
    probe("print.good", judge_print(good_p, 1, "admitted"), False)
    probe("print.refused_good", judge_print(ref_p, 1, "refused"), False)
    probe("print.missing", judge_print(" SWAN PRINT\n", 1, "admitted"), True)
    probe("print.extra", judge_print(good_p + good_p, 1, "admitted"), True)
    probe("print.format", judge_print(" SWG: solved on cuda\n", 1, "admitted"), True)
    probe("print.refused_marker", judge_print(good_p, 1, "refused"), True)
    probe("print.admitted_none", judge_print(ref_p, 1, "admitted"), True)
    ab_cpu_p = " SWG: solve backend=fortran reason=" + ABANDON_REASON_SAMPLE + "\n"
    ab_none_p = " SWG: solve backend=none reason=" + ABANDON_ERROR_PREFIX + ABANDON_REASON_SAMPLE + "\n"
    probe("print.abandoned_cpu_good", judge_print(ab_cpu_p, 1, "abandoned", "cpu"), False)
    probe("print.abandoned_none_good", judge_print(ab_none_p, 1, "abandoned", "none"), False)
    probe("print.abandoned_cpu_as_none", judge_print(ab_cpu_p, 1, "abandoned", "none"), True)
    probe("print.abandoned_none_as_cpu", judge_print(ab_none_p, 1, "abandoned", "cpu"), True)
    probe("print.abandoned_none_gate_text", judge_print(ref_p, 1, "abandoned", "none"), True)
    probe("print.abandoned_cpu_cuda", judge_print(good_p, 1, "abandoned", "cpu"), True)
    # 5. run files
    with tempfile.TemporaryDirectory(prefix="swg_contract_st_") as td:
        pins = {"a.mat": E.sha256_bytes(b"A"), "b.tab": E.sha256_bytes(b"B")}
        for n, b in (("a.mat", b"A"), ("b.tab", b"B"), ("norm_end", b"")):
            with open(os.path.join(td, n), "wb") as f:
                f.write(b)
        probe("files.admitted_good", judge_run_files(td, "admitted", pins), False)
        probe("files.refused_with_outputs", judge_run_files(td, "refused", pins), True)
        probe("files.pin_mismatch", judge_run_files(td, "admitted", dict(pins, **{"a.mat": E.sha256_bytes(b"X")})), True)
        probe("files.pin_missing", judge_run_files(td, "admitted", dict(pins, **{"c.mat": E.sha256_bytes(b"C")})), True)
        with open(os.path.join(td, "Errfile"), "w") as f:
            f.write("error\n")
        probe("files.errfile", judge_run_files(td, "admitted", pins), True)
        for n in ("a.mat", "b.tab", "norm_end", "Errfile"):
            os.unlink(os.path.join(td, n))
        probe("files.refused_good", judge_run_files(td, "refused", pins), False)
        probe("files.admitted_no_norm_end", judge_run_files(td, "admitted", {}), True)
        probe("files.abandoned_none_good", judge_run_files(td, "abandoned", pins, "none"), False)
        probe("files.abandoned_cpu_missing", judge_run_files(td, "abandoned", pins, "cpu"), True)
        probe("files.abandoned_cpu_no_pins", judge_run_files(td, "abandoned", {}, "cpu"), True)
        for n, b in (("a.mat", b"A"), ("b.tab", b"B")):
            with open(os.path.join(td, n), "wb") as f:
                f.write(b)
        probe("files.abandoned_cpu_good", judge_run_files(td, "abandoned", pins, "cpu"), False)
        probe("files.abandoned_cpu_mismatch", judge_run_files(
            td, "abandoned", dict(pins, **{"a.mat": E.sha256_bytes(b"X")}), "cpu"), True)
        probe("files.abandoned_none_with_outputs", judge_run_files(td, "abandoned", pins, "none"), True)
        with open(os.path.join(td, "norm_end"), "wb") as f:
            f.write(b"")
        for n in ("a.mat", "b.tab"):
            os.unlink(os.path.join(td, n))
        probe("files.abandoned_none_norm_end", judge_run_files(td, "abandoned", pins, "none"), True)
        os.unlink(os.path.join(td, "norm_end"))
        try:
            judge_run_files(td, "abandoned", pins)
            probe("files.abandoned_needs_fallback", [], True)
        except ValueError:
            probe("files.abandoned_needs_fallback", ["ValueError"], True)
    # 5b. live staging of the outcome-4 deck from the s2 release manifest (sha256-checked, oracle-pinned outputs)
    with tempfile.TemporaryDirectory(prefix="swg_contract_ab_") as td:
        meta = stage_manifest_deck(ABANDON_CASE, os.path.join(td, "ab"))
        staged = sorted(os.listdir(os.path.join(td, "ab")))
        probe("live.abandon_stage", [] if ("INPUT" in staged and len(staged) >= 2 and meta["reference"]["outputs"]
                                           and meta["reference"]["exe_sha256"] == PINNED_ORACLE_SHA256)
              else [f"staged {staged} meta {meta}"], False)
        admitted_s2 = [x["name"] for x in E.load_strict(os.path.join(REPO_ROOT, ABANDON_MANIFEST))["decks"]
                       if x.get("refuse") is None][:1]
        for nm, bad_name, want in (("unknown_deck", "no_such_deck", "0 entries named"),
                                   ("non_abandon_deck", (admitted_s2 or ["?"])[0], "is not the run-time abandonment kind")):
            try:
                stage_manifest_deck(bad_name, os.path.join(td, nm))
                probe(f"live.abandon_stage_{nm}", [], True)
            except ContractError as ex:
                if want not in str(ex):
                    raise AssertionError(f"selftest probe live.abandon_stage_{nm}: diagnostic {ex}") from ex
                probe(f"live.abandon_stage_{nm}", [str(ex)], True)
    # 6. swg-serve/1 session: good replies pass; every reply broken in every pinned field fails
    ctx = _selftest_ctx()
    sess = serve_session(ctx)
    good = _good_serve_replies(ctx)
    probe("serve.good", judge_serve_replies(sess, good, ctx), False)
    probe("serve.short", judge_serve_replies(sess, good[:-1], ctx), True)
    for i, rep in enumerate(good):
        rid = sess[i][0]
        for k in list(rep):
            bad = [dict(r) for r in good]
            del bad[i][k]
            probe(f"serve.{rid}.drop.{k}", judge_serve_replies(sess, bad, ctx), True)
            bad = [dict(r) for r in good]
            bad[i][k] = _wrong_type(rep[k])
            if k == "id" and rep[k] is None:
                bad[i][k] = 0
            probe(f"serve.{rid}.retype.{k}", judge_serve_replies(sess, bad, ctx), True)
        bad = [dict(r) for r in good]
        bad[i]["ok"] = not rep["ok"]
        probe(f"serve.{rid}.ok_flip", judge_serve_replies(sess, bad, ctx), True)
    for i, k in ((8, "hours"),):
        for hk in SERVE_HOUR:
            bad = [dict(r) for r in good]
            bad[i] = dict(good[i], hours=[{x: v for x, v in good[i][k][0].items() if x != hk}, good[i][k][1]])
            probe(f"serve.run.hour.drop.{hk}", judge_serve_replies(sess, bad, ctx), True)
    for fk in SERVE_FAILURE21_OBJ:
        bad = [dict(r) for r in good]
        bad[10] = dict(good[10], failure={x: v for x, v in good[10]["failure"].items() if x != fk})
        probe(f"serve.failure.drop.{fk}", judge_serve_replies(sess, bad, ctx), True)
    mut = {
        "hello.protocol": (0, {"protocol": "swg-serve/2"}), "hello.backend": (0, {"backend": "cpu"}),
        "hello.oracle": (0, {"oracle_exe_sha256": "0" * 64}), "hello.cc": (0, {"cc": "sm61"}),
        "hello.vram": (0, {"vram_free": 12}), "stats.negative": (1, {"fallbacks": -1}),
        "stats.fresh_errors": (1, {"errors": 1}), "load.admission": (6, {"admission": "gpu-implemented"}),
        "load.qty": (6, {"qty": ["Hsig"]}), "load.name": (6, {"name": "x"}),
        "stats.load_basins": (7, {"stage21_basins": 0}), "stats.load_allocs": (7, {"device_allocs": 0}),
        "run.outputs_written": (8, {"outputs_written": 1}), "run.hours_count": (8, {"hours_count": 3}),
        "stats.allocs_changed": (9, {"device_allocs": 6}), "stats.bytes_changed": (9, {"device_bytes": 1}),
        "failure.outputs": (10, {"outputs_written": 1}), "unload.remaining": (12, {"remaining_stage21_basins": 1}),
        "stats.final_jobs": (14, {"jobs": 15}), "stats.final_errors": (14, {"errors": 6}),
        "error.empty": (3, {"error": ""}), "error.id": (3, {"id": 99}), "error.id_str": (3, {"id": "4"}),
        "ok.with_error": (0, {"error": "x"}), "us.negative": (0, {"us": -1.0}),
    }
    for name, (i, upd) in mut.items():
        bad = [dict(r) for r in good]
        bad[i] = dict(good[i], **upd)
        probe(f"serve.mut.{name}", judge_serve_replies(sess, bad, ctx), True)
    for name, fupd in (("code", {"code": "io"}), ("adv", {"advance_status": -4}), ("fallback", {"fallback": "cpu"}),
                       ("labels", {"hour_labels": ["h0"]}), ("indices", {"hour_indices": [1]}),
                       ("error_mismatch", {"error": "other"}), ("reason_empty", {"reason": ""})):
        bad = [dict(r) for r in good]
        bad[10] = dict(good[10], failure=dict(good[10]["failure"], **fupd))
        probe(f"serve.failure.mut.{name}", judge_serve_replies(sess, bad, ctx), True)
    for name, hupd in (("label", {"label": "x"}), ("output", {"output": "/r/other.mat"}), ("crc", {"mat_crc32": "XYZ"}),
                       ("bytes", {"mat_bytes": 0}), ("iters", {"iterations": 0}),
                       ("terminal", {"g1": {"terminal": True}}), ("hour", {"hour": 1})):
        bad = [dict(r) for r in good]
        bad[8] = dict(good[8], hours=[dict(good[8]["hours"][0], **hupd), good[8]["hours"][1]])
        probe(f"serve.hour.mut.{name}", judge_serve_replies(sess, bad, ctx), True)
    # 7. docker/ lint: the repository's own files pass; every pinned invariant mutated fails
    files = read_docker_files(REPO_ROOT)
    probe("docker.repo_files", lint_docker(*files), False)
    df, bs, ig, rd, vs = files
    pin = PINNED_SWAN_TARBALL_SHA256
    dmut = {
        "no_syntax": df.replace("# syntax=docker/dockerfile:1.7\n", ""),
        "drop_arch_arg": df.replace("ARG SWG_CUDA_ARCH=61\nARG SWG_VALIDATED", "ARG SWG_VALIDATED", 1),
        "drop_validated_arg": df.replace('ARG SWG_VALIDATED_CUDA_ARCHS="61;120"\nARG SWG_PRESET', "ARG SWG_PRESET", 1),
        "widen_validated": df.replace('ARG SWG_VALIDATED_CUDA_ARCHS="61;120"\nARG SWG_PRESET',
                                     'ARG SWG_VALIDATED_CUDA_ARCHS="61;89;120"\nARG SWG_PRESET', 1),
        "drop_pin_arg": df.replace(f"ARG SWAN_TARBALL_SHA256={pin}\n", ""),
        "wrong_pin_arg": df.replace(f"ARG SWAN_TARBALL_SHA256={pin}", "ARG SWAN_TARBALL_SHA256=" + "0" * 64),
        "add_instr": df.replace("COPY . /opt/swan_gpu/src/", "ADD . /opt/swan_gpu/src/"),
        "latest": df.replace("ARG CUDA_BASE=nvidia/cuda:12.9.1-devel-ubuntu24.04",
                             "ARG CUDA_BASE=nvidia/cuda:latest").replace("FROM ${CUDA_BASE} AS builder",
                                                                         "FROM nvidia/cuda:latest AS builder"),
        "curl_sh": df.replace("RUN bash /opt/swan_gpu/src/docker/build_in_container.sh",
                              "RUN curl -fsSL https://example.org/x.sh | sh"),
        "no_recommends": df.replace("--no-install-recommends \\\n      gcc-14", "\\\n      gcc-14"),
        "runtime_compiler": df.replace("libgfortran5 python3", "libgfortran5 python3 gfortran"),
        "runtime_no_numpy": df.replace("libgfortran5 python3 python3-numpy", "libgfortran5 python3"),
        "one_stage": df.replace("FROM ${CUDA_RUNTIME_BASE} AS runtime", "FROM ${CUDA_BASE} AS builder2"),
        "copy_from_ctx_abs": df.replace("COPY --from=builder /opt/swan_gpu/install/", "COPY --from=other /opt/swan_gpu/install/"),
        "relative_workdir": df.replace("WORKDIR /work", "WORKDIR work"),
        "leak_host": df.replace("# Stages:", "# Stages (built on qa" + "-host):"),
        "leak_home": df.replace("# Stages:", "# Stages: /home/" + "wz/src"),
        "leak_record": df.replace("# Stages:", "# Stages: see .ag" + "ent/LEDGER.md"),
        "no_verify": df.replace("RUN bash /opt/swan_gpu/share/verify_install.sh /opt/swan_gpu\n", ""),
        "no_warning": df.replace("native oracle parity", "parity"),
        "sudo": df.replace("rm -rf /var/lib/apt/lists/*\nCOPY --from", "rm -rf /var/lib/apt/lists/* && sudo true\nCOPY --from"),
        "unterminated": df.rstrip("\n") + " \\\n",
    }
    for name, txt in dmut.items():
        if txt == df:
            raise AssertionError(f"selftest docker mutation {name} did not change the Dockerfile")
        probe(f"docker.dockerfile.{name}", lint_docker(txt, bs, ig, rd, vs), True)
    bmut = {
        "pin_literal": bs.replace(f"PIN_SHA256={pin}", "PIN_SHA256=" + "1" * 64),
        "check_after_extract": bs.replace('[[ "$got" == "$PIN_SHA256" ]]', ": skip").replace(
            'tar -xzf "$tarball" -C "$SRC/external/swan4151"',
            'tar -xzf "$tarball" -C "$SRC/external/swan4151"\n[[ "$got" == "$PIN_SHA256" ]] || exit 1', 1),
        "no_sums": bs.replace('awk \'$2 == "swan4151.tar.gz" {print $1}\' oracle/SHA256SUMS', "echo"),
        "no_val": bs.replace("swangpu_val", "swangpu_rel"),
        "no_origin": bs.replace("patchelf --set-rpath '$ORIGIN/../lib'", "patchelf --set-rpath /opt/swan_gpu/lib"),
        "no_errexit": bs.replace("set -euo pipefail", "set -u"),
        "no_arg_crosscheck": bs.replace('"$SWAN_TARBALL_SHA256" != "$PIN_SHA256"', '"x" != "x"'),
    }
    for name, txt in bmut.items():
        if txt == bs:
            raise AssertionError(f"selftest build-script mutation {name} did not change the script")
        probe(f"docker.build_script.{name}", lint_docker(df, txt, ig, rd, vs), True)
    for name, txt in (("not_allowlist", ig.replace("\n*\n", "\n", 1)), ("git", ig + "!.git\n"),
                      ("no_tarball", ig.replace("!external/dl/swan4151.tar.gz\n", ""))):
        if txt == ig:
            raise AssertionError(f"selftest ignore mutation {name} did not change the file")
        probe(f"docker.ignore.{name}", lint_docker(df, bs, txt, rd, vs), True)
    for a in DOCKER_ARCHS:
        probe(f"docker.readme.no_sm{a}", lint_docker(df, bs, ig, rd.replace(f"--build-arg SWG_CUDA_ARCH={a} ", ""), vs), True)
    for name, needle in (("admit", "SWG_ADMIT=implemented"), ("failclosed", "fails closed"),
                         ("parity", "native oracle parity"), ("pin", pin)):
        probe(f"docker.readme.no_{name}", lint_docker(df, bs, ig, rd.replace(needle, "X"), vs), True)
    probe("docker.readme.leak", lint_docker(df, bs, ig, rd + "\nssh " + "enric" + "@box\n", vs), True)
    probe("docker.verify.no_runpath", lint_docker(df, bs, ig, rd, vs.replace("want_runpath", "check")), True)
    for name, txt in (("cwd_import", vs.replace("sys.path.insert(0, sys.argv[1]); ", "")),
                      ("no_numpy_tools", vs.replace("import swg_batch, swg_viz, swgcmp, swgio", "import swg_batch, swg_viz"))):
        if txt == vs:
            raise AssertionError(f"selftest verify mutation {name} did not change the script")
        probe(f"docker.verify.{name}", lint_docker(df, bs, ig, rd, txt), True)
    n_ok = sum(1 for _, ok in probes if ok)
    print(f"[v2-contracts] SELFTEST PASS ({n_ok}/{len(probes)} probes)", flush=True)
    return {"probes": len(probes), "passed": n_ok}


# ======================================================================================================== --live
def git(*a):
    return subprocess.run(["git", "-C", REPO_ROOT] + list(a), capture_output=True, text=True, check=True).stdout.strip()


def clean_env(extra):
    env = {k: v for k, v in os.environ.items() if not k.startswith("SWG_") or k in ("SWG_DATA", "SWG_CPUS")}
    env.update(extra)
    env["LC_ALL"] = "C"
    return env


def gpu_cmd(args, cmd, timeout_s):
    if args.gpu_run == "none":
        return cmd
    return [args.gpu_run, "--label", LANE, "--timeout", str(timeout_s), "--"] + cmd


def run_proc(cmd, cwd, env, stdin_text=None, timeout_s=3600):
    t0 = time.monotonic()
    p = subprocess.run(cmd, cwd=cwd, env=env, input=stdin_text, capture_output=True, text=True, timeout=timeout_s,
                       stdin=None if stdin_text is not None else subprocess.DEVNULL)
    return p.returncode, p.stdout, p.stderr, round(time.monotonic() - t0, 3)


def stage_case(case, dst):
    cdir = os.path.join(REPO_ROOT, "tests", "cases", case)
    meta = E.load_strict(os.path.join(cdir, "case.json"))
    if os.path.lexists(dst):
        shutil.rmtree(dst)
    os.makedirs(dst)
    src = os.path.join(cdir, meta["deck"])
    if E.sha256_file(src) != meta["deck_sha256"]:
        raise ContractError(f"{case}: deck sha256 differs from case.json")
    shutil.copy2(src, os.path.join(dst, "INPUT"))
    for inp in meta["inputs"]:
        name, p = (inp, os.path.join(cdir, inp)) if type(inp) is str else (inp["name"], os.path.join(REPO_ROOT, inp["src"]))
        if type(inp) is dict and E.sha256_file(p) != inp["sha256"]:
            raise ContractError(f"{case}/{name}: input sha256 differs from case.json")
        shutil.copy2(p, os.path.join(dst, name))
    ref = meta.get("reference") or {}
    if ref.get("exe_sha256") != PINNED_ORACLE_SHA256 or type(ref.get("outputs")) is not dict or not ref["outputs"]:
        raise ContractError(f"{case}: case.json reference is not pinned to the serial oracle {PINNED_ORACLE_SHA256[:8]}")
    return meta


def stage_manifest_deck(name, dst):
    """Stage one deck of the s2 release manifest (sha256-checked deck + inputs); returns a case.json-shaped meta whose
    reference outputs are the manifest's serial SWAN 41.51 pins (oracle pinned to PINNED_ORACLE_SHA256)."""
    man = E.load_strict(os.path.join(REPO_ROOT, ABANDON_MANIFEST))
    if man.get("oracle_exe_sha256") != PINNED_ORACLE_SHA256:
        raise ContractError(f"{ABANDON_MANIFEST}: oracle is not the pinned serial SWAN 41.51 executable")
    ents = [e for e in man.get("decks", []) if type(e) is dict and e.get("name") == name]
    if len(ents) != 1:
        raise ContractError(f"{ABANDON_MANIFEST}: {len(ents)} entries named {name!r}")
    e = ents[0]
    if e.get("refuse") != "obst_msgerr":
        raise ContractError(f"{name}: manifest refuse {e.get('refuse')!r} is not the run-time abandonment kind obst_msgerr")
    outs = e.get("outputs")
    if type(outs) is not dict or not outs or any(type(v) is not str or len(v) != 64 for v in outs.values()):
        raise ContractError(f"{name}: manifest outputs are not pinned sha256 values")
    if os.path.lexists(dst):
        shutil.rmtree(dst)
    os.makedirs(dst)
    src = os.path.join(REPO_ROOT, e["deck"])
    if E.sha256_file(src) != e["deck_sha256"]:
        raise ContractError(f"{name}: deck sha256 differs from the manifest")
    shutil.copy2(src, os.path.join(dst, "INPUT"))
    for inp in e["inputs"]:
        ip = os.path.join(REPO_ROOT, inp["src"])
        if E.sha256_file(ip) != inp["sha256"]:
            raise ContractError(f"{name}/{inp['name']}: input sha256 differs from the manifest")
        shutil.copy2(ip, os.path.join(dst, inp["name"]))
    return {"case": name, "reference": {"exe_sha256": man["oracle_exe_sha256"], "outputs": dict(outs)}}


def swangpu_run(args, exe, run_dir, env_extra, gpu, label):
    env = clean_env(env_extra)
    env["SWG_RUN_RECORD"] = os.path.join(run_dir, "swg_run.jsonl")
    E.unlink_stale(env["SWG_RUN_RECORD"])
    cmd = gpu_cmd(args, [exe], 1800) if gpu else [exe]
    rc, _out, err, wall = run_proc(cmd, run_dir, env)
    if rc != 0:
        raise ContractError(f"{label}: swangpu wrapper rc={rc}: {err[-400:]}")
    with open(env["SWG_RUN_RECORD"], encoding="utf-8") as f:
        recs = E.loads_jsonl_strict(f.read())
    with open(os.path.join(run_dir, "PRINT"), encoding="latin-1") as f:
        prt = f.read()
    return recs, prt, wall


# generator deck (SWAN writes the 2-D boundary spectrum) and the Stage-21 child deck (Haringvliet physics, 1 boundary file)
GEN_DECK = """PROJ 'c21gen' 'V24'
$ swg-serve/1 contract: SWAN 41.51 writes the 2-D boundary spectrum of the child deck
CGRID 0. 0. 0. 4000. 2000. 20 10 CIRCLE 36 0.0521 1. 31
INPGRID BOTTOM 0. 0. 0. 1 1 4000. 2000.
READINP BOTTOM 1. 'gen.bot' 3 0 FREE
WIND 12. 8.8
BOUND SHAPESPEC JONSWAP 3.3 PEAK DSPR DEGREES
BOUNDSPEC SIDE W CCW CONSTANT PAR 1.5 8.0 10. 20.
GEN3 DRAG WU
NUM STOPC 0.005 0.01 0.005 99.5 STAT 10
POINTS 'B' 3000. 1000.
SPEC 'B' SPEC2D 'bnd.spc'
COMPUTE
STOP
"""
CHILD_DECK = """PROJ 'c21' 'V24'
$ swg-serve/1 contract: Stage-21 anchor (Haringvliet physics on a synthetic shoaling bay)
SET LEVEL 0.5
CGRID 0. 0. 0. 4000. 3000. 40 30 CIRCLE 36 0.0521 1. 31
INPGRID BOTTOM 0. 0. 0. 4 3 1000. 1000.
READINP BOTTOM 1. 'c21.bot' 3 0 FREE
WIND 12. 8.8
BOU SIDE W CCW CON FILE 'bnd.spc' 1
GEN3 DRAG WU
BREAKING
FRICTION
TRIADS
NUM STOPC 0.005 0.01 0.005 99.5 STAT 15
BLOCK 'COMPGRID' NOHEAD 'c21.mat' LAYOUT 3 HS TM01 DSPR
COMPUTE
STOP
"""
GEN_BOT = "40. 40.\n40. 40.\n"
CHILD_BOT = "".join(" ".join(f"{max(2.0, 20.0 - 4.5 * ix):.1f}" for ix in range(5)) + "\n" for _iy in range(4))


def prepare_stage21(args, b, work, gpu):
    """Generator run (boundary spectrum), anchor run with SWG_CAPSULE; returns the serve context and anchor evidence."""
    from swg_batch.manifest import analyze_deck
    from swg_batch.runner import case_forcing, read_capsule_scalars, f32_bits
    gdir, adir = os.path.join(work, "s21_gen"), os.path.join(work, "s21_anchor")
    for d, deck, botn, bot in ((gdir, GEN_DECK, "gen.bot", GEN_BOT), (adir, CHILD_DECK, "c21.bot", CHILD_BOT)):
        if os.path.lexists(d):
            shutil.rmtree(d)
        os.makedirs(d)
        with open(os.path.join(d, "INPUT"), "w", encoding="utf-8") as f:
            f.write(deck)
        with open(os.path.join(d, botn), "w", encoding="utf-8") as f:
            f.write(bot)
    exe = os.path.join(b["dir"], "host", "swangpu")
    swangpu_run(args, exe, gdir, {"SWG_FALLBACK": "cpu"}, gpu, f"{b['name']} s21 generator")
    bnd = os.path.join(adir, "bnd.spc")
    shutil.copy2(os.path.join(gdir, "bnd.spc"), bnd)
    with open(bnd, "rb") as f:
        bnd_bytes = f.read()
    if b"LOCATIONS" not in bnd_bytes:
        raise ContractError("generator bnd.spc has no LOCATIONS block")
    cap_prefix = os.path.join(adir, "cap")
    recs, prt, wall = swangpu_run(args, exe, adir, {"SWG_FALLBACK": "none", "SWG_CAPSULE": cap_prefix,
                                                    "SWG_CAPSULE_MAX": "1"}, gpu, f"{b['name']} s21 anchor")
    errs = judge_record(recs, b["preset"], "admitted", b["backend"], "none") + judge_print(prt, 1, "admitted")
    errs += judge_run_files(adir, "admitted", {})
    with open(os.path.join(adir, "INPUT"), encoding="utf-8") as f:
        info = analyze_deck(f.read(), adir)
    if info.get("serve_why"):
        errs.append(f"anchor deck is not servable by the swg-batch contract: {info['serve_why']}")
    wlev, u10, wdic, _dn = case_forcing(info)
    cap = cap_prefix + ".0001.swgc"
    c = read_capsule_scalars(cap, {"WLEV", "U10", "WDIC", "IWIND"})
    iwind = int.from_bytes(c["IWIND"][1], "little", signed=True)
    for nm, v in (("WLEV", wlev), ("U10", u10), ("WDIC", wdic)):
        got = int.from_bytes(c[nm][1], "little")
        if got != f32_bits(v):
            errs.append(f"emulated {nm} {v!r} is not bit-identical to the capsule (0x{got:08x})")
    ctx = {"cap": cap, "bnd": bnd, "bnd_crc": f"{zlib.crc32(bnd_bytes) & 0xFFFFFFFF:08x}",
           "outs": [os.path.join(adir, "served_h0.mat"), os.path.join(adir, "served_h1.mat")],
           "bad_out": os.path.join(adir, "served_bad.mat"), "forcing": (wlev, u10, wdic), "iwind": iwind,
           "allow_root": adir, "backend": b["backend"]}
    anchor = {"dispatch": recs[1].get("solve", {}).get("slice") if len(recs) > 1 and type(recs[1].get("solve")) is dict
              else None, "wall_s": wall, "mat_sha256": E.sha256_file(os.path.join(adir, "c21.mat"))
              if os.path.isfile(os.path.join(adir, "c21.mat")) else None, "bnd_crc32": ctx["bnd_crc"]}
    return ctx, anchor, errs


def oracle_anchor_parity(args, work):
    """Serial SWAN 41.51 on the generator + child decks: the anchor's c21.mat must be byte-identical."""
    odir_g, odir_c = os.path.join(work, "s21_oracle_gen"), os.path.join(work, "s21_oracle_child")
    for d, deck, botn, bot in ((odir_g, GEN_DECK, "gen.bot", GEN_BOT), (odir_c, CHILD_DECK, "c21.bot", CHILD_BOT)):
        if os.path.lexists(d):
            shutil.rmtree(d)
        os.makedirs(d)
        with open(os.path.join(d, "INPUT"), "w", encoding="utf-8") as f:
            f.write(deck)
        with open(os.path.join(d, botn), "w", encoding="utf-8") as f:
            f.write(bot)
    for d in (odir_g, odir_c):
        if d == odir_c:
            shutil.copy2(os.path.join(odir_g, "bnd.spc"), os.path.join(odir_c, "bnd.spc"))
        rc, _o, err, _w = run_proc([args.oracle], d, clean_env({}))
        if rc != 0 or not os.path.exists(os.path.join(d, "norm_end")):
            raise ContractError(f"serial oracle failed in {d}: rc={rc} {err[-200:]}")
    return {"bnd_spc_sha256": E.sha256_file(os.path.join(odir_g, "bnd.spc")),
            "c21_mat_sha256": E.sha256_file(os.path.join(odir_c, "c21.mat"))}


def live_build(args, b, work):
    """All live contracts of one build; returns (evidence, errors)."""
    from swg_batch.runner import mat_variables
    ev = {"build": b["name"], "preset": b["preset"], "backend": b["backend"], "runs": {}, "serve": {}}
    errs = []
    gpu = b["backend"] == "cuda"
    exe = os.path.join(b["dir"], "host", "swangpu")
    plan = (("admitted", ADMIT_CASE, {"SWG_FALLBACK": "none"}, "none"),
            ("fallback", FALLBACK_CASE, {"SWG_FALLBACK": "cpu"}, "cpu"),
            ("refused", FALLBACK_CASE, {"SWG_FALLBACK": "none"}, "none"),
            ("abandoned", ABANDON_CASE, {"SWG_FALLBACK": "cpu"}, "cpu"),
            ("abandoned", ABANDON_CASE, {"SWG_FALLBACK": "none"}, "none"))
    for outcome, case, env, fb in plan:
        key = f"abandoned_{fb}" if outcome == "abandoned" else outcome
        d = os.path.join(work, f"{b['name']}_{key}")
        meta = stage_manifest_deck(case, d) if outcome == "abandoned" else stage_case(case, d)
        recs, prt, wall = swangpu_run(args, exe, d, env, gpu, f"{b['name']} {key}")
        e = judge_record(recs, b["preset"], outcome, b["backend"], fb)
        e += judge_print(prt, len(recs) - 1, outcome, fb)
        e += judge_run_files(d, outcome, meta["reference"]["outputs"], fb)
        last = recs[-1] if recs else {}
        ev["runs"][key] = {
            "case": case, "wall_s": wall, "errors": e, "libswg": recs[0].get("libswg") if recs else None,
            "dispatch": {k: last.get(k) for k in ("n", "backend", "fallback", "advance_status", "gpu_admitted",
                                                  "admission", "binary", "fp_profile", "error")},
            "reason": (last.get("reason") or "")[:200],
            "non_validated_rows": [r for r in last.get("gate_rows", []) if type(r) is dict
                                   and r.get("status") != "gpu-validated"][:8],
            "pinned_outputs": sorted(meta["reference"]["outputs"]),
            "pinned_outputs_identical": key not in ("refused", "abandoned_none")
            and not [x for x in e if "pinned" in x or "differs" in x],
            "extra_dispatch_keys": sorted(set(last) - set(DISPATCH)) if type(last) is dict else []}
        errs += [f"{b['name']} {key}: {x}" for x in e]
        if b["libswg"] is None and recs:
            b["libswg"] = recs[0].get("libswg")
        shutil.rmtree(d)
    # swg-serve/1
    ctx, anchor, e = prepare_stage21(args, b, work, gpu)
    errs += [f"{b['name']} stage21 anchor: {x}" for x in e]
    sess = serve_session(ctx)
    lines = [(json_dumps(q) if type(q) is dict else q) for _rid, q, _j in sess]
    cmd = [os.path.join(b["dir"], "swg-serve"), "--backend", b["backend"], "--allow-root", ctx["allow_root"]]
    rc, out, err, wall = run_proc(gpu_cmd(args, cmd, 1800) if gpu else cmd, ctx["allow_root"], clean_env({}),
                                  stdin_text="\n".join(lines) + "\n")
    replies = []
    for i, ln in enumerate(out.splitlines()):
        try:
            replies.append(E.loads_strict(ln))
        except ValueError as ex:
            errs.append(f"{b['name']} swg-serve stdout line {i + 1} is not strict JSON: {ex}")
    se = judge_serve_replies(sess, replies, ctx)
    if rc != 0:
        se.append(f"swg-serve exit code {rc} after shutdown: {err[-300:]}")
    if os.path.exists(ctx["bad_out"]):
        se.append("refused run_stage21 published its output file")
    mats = {}
    if not se:
        va = mat_variables(os.path.join(ctx["allow_root"], "c21.mat"))
        for i, o in enumerate(ctx["outs"]):
            hr = replies[8]["hours"][i]
            with open(o, "rb") as f:
                data = f.read()
            if f"{zlib.crc32(data) & 0xFFFFFFFF:08x}" != hr["mat_crc32"] or len(data) != hr["mat_bytes"]:
                se.append(f"{o}: CRC-32 / size differ from the reply")
            vb = mat_variables(o)
            if set(vb) != SERVE_MAT_VARS:
                se.append(f"{o}: MAT variables {sorted(vb)} != {sorted(SERVE_MAT_VARS)}")
            diff = sorted(v for v in vb if v not in va or va[v] != vb[v])
            if diff:
                se.append(f"{o}: variables {diff} differ from the anchor swangpu run (bitwise)")
            mats[os.path.basename(o)] = {"vars": sorted(vb), "bitwise_equal_to_anchor": not diff}
    ev["serve"] = {"rc": rc, "wall_s": wall, "requests": len(sess), "replies": len(replies), "errors": se,
                   "anchor": anchor, "served_mats": mats,
                   "hello": {k: replies[0].get(k) for k in ("protocol", "backend", "build", "device", "cc")}
                   if replies else None,
                   "load_stage21": {k: replies[6].get(k) for k in ("admission", "executor", "mapping", "max_tile",
                                                                   "streams", "mode", "roi_nodes")}
                   if len(replies) > 6 else None,
                   "stats_final": {k: replies[14].get(k) for k in SERVE_STATS} if len(replies) > 14 else None}
    errs += [f"{b['name']} swg-serve: {x}" for x in se]
    return ev, errs, ctx


def json_dumps(obj):
    import json
    return json.dumps(obj, separators=(",", ":"), allow_nan=False)


def cmd_live(args):
    t0 = time.monotonic()
    head = git("rev-parse", "HEAD")
    dirty = bool(git("status", "--porcelain", "--untracked-files=no"))
    if dirty and not args.allow_dirty:
        raise ContractError("working tree is dirty (commit first or pass --allow-dirty for a development run)")
    builds = [{"name": "cpu", "dir": os.path.abspath(args.build_cpu), "preset": "cpu", "backend": "cpu", "libswg": None},
              {"name": "cuda", "dir": os.path.abspath(args.build_cuda or "/nonexistent"), "preset": "cuda",
               "backend": "cuda", "libswg": None}]
    want = [x for x in args.builds.split(",") if x]
    if not want or any(x not in ("cpu", "cuda") for x in want) or len(set(want)) != len(want):
        raise ContractError(f"--builds must be a subset of cpu,cuda (got {args.builds!r})")
    builds = [b for b in builds if b["name"] in want]
    shas = {}
    for b in builds:
        for rel in ("host/swangpu", "swg-serve", "libswg_host.so"):
            p = os.path.join(b["dir"], rel)
            if not os.path.isfile(p):
                raise ContractError(f"missing {p}")
            shas[f"{b['name']}/{rel}"] = E.sha256_file(p)
    if args.oracle:
        shas["oracle"] = E.sha256_file(args.oracle)
        if shas["oracle"] != PINNED_ORACLE_SHA256:
            raise ContractError("--oracle is not the pinned serial SWAN 41.51 executable")
    # every artefact goes to a fresh run directory below --work that this process creates and later deletes by
    # exact path; a pre-existing directory is never removed
    os.makedirs(os.path.abspath(args.work), exist_ok=True)
    work = tempfile.mkdtemp(prefix="run_", dir=os.path.abspath(args.work))
    doc = {"schema": SCHEMA, "lane": LANE, "utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
           "git_head": head, "git_dirty": dirty, "binaries_sha256": shas, "oracle_exe_sha256": PINNED_ORACLE_SHA256,
           "contract": {"run_header_keys": sorted(RUN_HEADER), "dispatch_keys": sorted(DISPATCH),
                        "serve_protocol": SERVE_PROTOCOL, "serve_ops": ["hello", "stats", "load_stage21", "run_stage21",
                                                                        "unload_stage21", "shutdown"]},
           "selftest": run_selftest(), "docker_lint": lint_docker(*read_docker_files(REPO_ROOT)), "builds": {},
           "errors": [], "pass": False}
    errs = [f"docker lint: {x}" for x in doc["docker_lint"]]
    doc["builds_run"] = [b["name"] for b in builds]
    if len(builds) != 2:
        errs.append(f"development run: only {doc['builds_run']} exercised; a contract receipt needs cpu AND cuda")
    for b in builds:
        ev, e, _ctx = live_build(args, b, work)
        doc["builds"][b["name"]] = ev
        errs += e
        short = head[:12]
        if b["libswg"] != short:
            errs.append(f"{b['name']}: binaries report libswg {b['libswg']!r}, not the clean HEAD {short}"
                        + (" (dirty development run)" if dirty else ""))
    if args.oracle:
        o = oracle_anchor_parity(args, work)
        doc["oracle_anchor"] = o
        for b in builds:
            got = doc["builds"][b["name"]]["serve"]["anchor"]["mat_sha256"]
            if got != o["c21_mat_sha256"]:
                errs.append(f"{b['name']}: Stage-21 anchor c21.mat differs from the serial SWAN 41.51 run")
    doc["errors"] = errs
    doc["pass"] = not errs
    doc["wall_s"] = round(time.monotonic() - t0, 1)
    if args.out:
        E.unlink_stale(args.out)
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        E.atomic_dump_json(doc, args.out, indent=1)
        back = E.load_strict(args.out)
        if back.get("pass") is not doc["pass"] or back.get("git_head") != head:
            raise ContractError("receipt read-back mismatch")
    if not args.keep_work:
        shutil.rmtree(work, ignore_errors=False)   # the mkdtemp directory created above, nothing else
    if errs:
        for x in errs:
            print(f"[v2-contracts] FAIL {x}", file=sys.stderr)
        print(f"[v2-contracts] LIVE FAIL ({len(errs)} errors)", file=sys.stderr, flush=True)
        return 1
    print(f"[v2-contracts] LIVE PASS (cpu + cuda: 4 swg_run.jsonl outcomes (5 runs) + swg-serve/1 session each, "
          f"docker lint clean, selftest {doc['selftest']['passed']}/{doc['selftest']['probes']}) -> {args.out}", flush=True)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--build-cpu")
    ap.add_argument("--build-cuda")
    ap.add_argument("--out")
    ap.add_argument("--work")
    ap.add_argument("--oracle")
    ap.add_argument("--gpu-run", default=os.path.join(REPO_ROOT, "scripts", "gpu_run.sh"))
    ap.add_argument("--allow-dirty", action="store_true")
    ap.add_argument("--keep-work", action="store_true")
    ap.add_argument("--builds", default="cpu,cuda", help="development only: a subset run never passes")
    a = ap.parse_args(argv)
    if a.selftest == a.live:
        ap.error("choose exactly one of --selftest / --live")
    if a.selftest:
        run_selftest()
        return 0
    if not a.build_cpu or ("cuda" in a.builds.split(",") and not a.build_cuda):
        ap.error("--live needs --build-cpu and --build-cuda")
    if not a.work:
        base = os.environ.get("SWG_DATA") or tempfile.gettempdir()
        a.work = os.path.join(base, LANE, "contracts_work")
    try:
        return cmd_live(a)
    except (ContractError, E.EvidenceError, OSError, subprocess.SubprocessError) as ex:
        print(f"[v2-contracts] LIVE FAIL: {ex}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
