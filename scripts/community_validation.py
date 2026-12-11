#!/usr/bin/env python3
"""Run live pinned-serial SWAN 41.51 vs release CUDA swangpu community validation.

Executes 14 release-admitted TU Delft SWAN 41.51 testbank, coastal physics,
non-stationary transport, spherical grid, variable-friction/breaking, and
operational Atlantic island nesting decks against pristine serial SWAN 41.51
(SHA-256 pinned), plus a live fail-closed safety control on an unfixtured
spherical+SORDUP arm (m1b_spherical).

Enforces:
- Dual authoritative witness verification (PRINT + swg_run.jsonl header & every
  per-solve dispatch record: exact immutable SWG_BUILD_ID bound to libswg_host.so
  ELF bytes across every run, strict release binary, gpu-validated admission,
  exact expected solve count, zero validation hooks, exact refusal/fallback codes,
  and runtime DSO SHA-256 & GPU device binding).
- Exact fixture manifest output census, variant input/deck SHA-256 verification,
  finite-data verification with declared SWAN fill sentinels only, and structured
  SWAN UNFORMATTED hotfile parsing (swanpre1.ftn:6898-6939) keeping AC2 float32,
  MAT float32, and text table values strictly separated.
- Full nested receipt & artifact-SHA validation for imported RTX 5090 (sm_120
  pre-promotion) and GTX 1080 Ti (sm_61 release, derived exclusively from
  benchmarks.json with zero hardcoded literal overrides).
- Absolute resolution of all CLI paths before changing directories.

Standard library only (runs cleanly under `python3 -I`). Zero private host paths.
"""
import argparse
import base64
import copy
import datetime
import hashlib
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import zlib

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPT_DIR)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from tests.lib.swg_evidence import (  # noqa: E402
    atomic_dump_json,
    is_exact_int,
    is_exact_num,
    load_strict,
    loads_strict,
)

ORACLE_TARBALL_SHA256 = "325c229f3dde0b812db4ec9ae6fa1cd4086d2109562c389576590ce8f94b26bb"
ORACLE_EXE_SHA256 = "bbd80445984023a905c26d6f2c684ad087bd3afe2ff33cab4f0aeef397c7302f"
FILL_SENTINEL = 0x7F800001
VOLATILE_FILES = {"PRINT", "swaninit", "norm_end", "Errfile", "swg_run.jsonl", "console.log", ".swg_staged"}
SWG_PRINT_RE = re.compile(r"^SWG: solve backend=([a-z]+) reason=(.+)$")
HEX64_RE = re.compile(r"^[0-9a-f]{64}$")

# Exact pinned SHA-256 digests for variant friction grids not listed in m3_ladds_dissurf/case.json
EXTRA_INPUT_SHA256 = {
    "m3_ladds_col.frc": "ae015b2ef8984b7d0816f5dcf5624e05c5337c324fe28fd6e915906b9598fc86",
    "m3_ladds_mad.frc": "d376262723d5707e1d66a7c1bb05c1f3acdb6245ea3c7a8511929621a0068a10",
}

# Exact pinned artifact SHA-256s of the archived 2026-12-08T13:00Z RTX 5090 pre-promotion bundle
RTX5090_BUNDLE_PINS = {
    "val_swangpu_sha256": "cc35b8533a32608aa40042806a72de86e6de6846470365288e11228a2666c34d",
    "val_serve_sha256": "1f9059a980edc833512c5ade9ef853205b5382fd552ed97551b49d3e017e7a74",
    "val_batch_tool_sha256": "b7b921c30ac3117defb65587ebd0ed5ea3cd0603a0885ad02ed135fd97bce2fd",
    "rel_batch_tool_sha256": "d8bb4094f9a12d144b1aa89edc5c2d485fed1908ae32c5284be52ede7281c3cd",
    "inv_manifest_sha256": "6323b38f3d783d6b280acfa8ec0b6c9ab7a3ca8f2c2450fdacbadf4f4e54c981",
}

COMMUNITY_DECKS = (
    {
        "id": "haringvliet01",
        "case": "haringvliet01",
        "deck": "INPUT.swn",
        "variant_key": None,
        "extra_inputs": (),
        "expected_solves": 1,
        "title": "Haringvliet Estuary (f31har01)",
        "short_label": "Haringvliet01 (Estuary)",
        "category": "TU Delft Testbank",
        "grid_label": "99x89 Cart (dx~151m)",
        "physics": "GEN3 WU + DIA + Triad + Surf + SBOT",
        "extract_2d": "f31har01.mat",
    },
    {
        "id": "refrac",
        "case": "refrac",
        "deck": "INPUT.swn",
        "variant_key": None,
        "extra_inputs": (),
        "expected_solves": 1,
        "title": "Refraction Shoal (a11ref01)",
        "short_label": "Refrac (a11ref01)",
        "category": "TU Delft Testbank",
        "grid_label": "26x101 Cart SECTOR",
        "physics": "Refraction + Shoaling (BSBT)",
        "extract_2d": None,
    },
    {
        "id": "m1a_nonstat2",
        "case": "m1a_nonstat2",
        "deck": "INPUT.swn",
        "variant_key": None,
        "extra_inputs": (),
        "expected_solves": 2,
        "title": "Non-Stationary Transport (2 Steps)",
        "short_label": "Non-Stat Transport",
        "category": "Propagation & Grids",
        "grid_label": "99x89 Cart, dt=10 min",
        "physics": "NSTATC=1 BSBT + TPAR",
        "extract_2d": None,
    },
    {
        "id": "m3_ibot2_sph_varfr",
        "case": "m3_ibot2_sph_varfr",
        "deck": "INPUT.swn",
        "variant_key": None,
        "extra_inputs": (),
        "expected_solves": 1,
        "title": "Spherical Grid + Collins VARFR",
        "short_label": "Spherical + Collins",
        "category": "Propagation & Grids",
        "grid_label": "31x21 Sph (28N, BSBT)",
        "physics": "KSPHER=1 CCM + IBOT=2 VARFR",
        "extract_2d": None,
    },
    {
        "id": "m1b_nl_triad",
        "case": "m1b_nl_triad",
        "deck": "INPUT.swn",
        "variant_key": None,
        "extra_inputs": (),
        "expected_solves": 1,
        "title": "Quadruplet (DIA) + Triad (DCTA)",
        "short_label": "Nonlinear DIA+DCTA",
        "category": "Coastal Physics",
        "grid_label": "51x31 Cart (40m)",
        "physics": "IQUAD=2 DIA + ITRIAD=5 DCTA",
        "extract_2d": None,
    },
    {
        "id": "m1b_nl_triad_lta",
        "case": "m1b_nl_triad_lta",
        "deck": "INPUT.swn",
        "variant_key": None,
        "extra_inputs": (),
        "expected_solves": 1,
        "title": "Quadruplet (DIA) + Triad (LTA)",
        "short_label": "Nonlinear DIA+LTA",
        "category": "Coastal Physics",
        "grid_label": "51x31 Cart (40m)",
        "physics": "IQUAD=2 DIA + ITRIAD=1 LTA",
        "extract_2d": None,
    },
    {
        "id": "m1b_wind_cap",
        "case": "m1b_wind_cap",
        "deck": "INPUT.swn",
        "variant_key": None,
        "extra_inputs": (),
        "expected_solves": 1,
        "title": "Wind Growth + Whitecapping",
        "short_label": "Wind + Whitecapping",
        "category": "Coastal Physics",
        "grid_label": "41x31 Cart (500m)",
        "physics": "GEN3 WESTH (SWIND5 + IWCAP=7)",
        "extract_2d": None,
    },
    {
        "id": "m1b_sbot",
        "case": "m1b_sbot",
        "deck": "INPUT.swn",
        "variant_key": None,
        "extra_inputs": (),
        "expected_solves": 1,
        "title": "Bottom Friction (JONSWAP)",
        "short_label": "Bottom Friction",
        "category": "Coastal Physics",
        "grid_label": "41x31 Cart (100m)",
        "physics": "IBOT=1 JONSWAP (UBOT+DISBOT)",
        "extract_2d": None,
    },
    {
        "id": "m1b_surf",
        "case": "m1b_surf",
        "deck": "INPUT.swn",
        "variant_key": None,
        "extra_inputs": (),
        "expected_solves": 1,
        "title": "Depth-Induced Breaking (B-J)",
        "short_label": "Surf Breaking (B-J)",
        "category": "Coastal Physics",
        "grid_label": "61x31 Cart (50m)",
        "physics": "ISURF=1 + IBOT=1 (QB+DISSURF)",
        "extract_2d": None,
    },
    {
        "id": "m3_ladds_jonswap",
        "case": "m3_ladds_dissurf",
        "deck": "INPUT.swn",
        "variant_key": "jonswap",
        "extra_inputs": (),
        "expected_solves": 1,
        "title": "Full Coastal + DISSURF (JONSWAP)",
        "short_label": "Coastal DISSURF (JON)",
        "category": "Variable Friction & Surf",
        "grid_label": "25x17 Cart (200m)",
        "physics": "WESTH+DCTA+SURF+IBOT=1 LADDS=1",
        "extract_2d": "m3_ladds.mat",
    },
    {
        "id": "m3_ladds_collins",
        "case": "m3_ladds_dissurf",
        "deck": "INPUT_collins_varfr.swn",
        "variant_key": "collins_varfr",
        "extra_inputs": ("m3_ladds_col.frc",),
        "expected_solves": 1,
        "title": "Full Coastal + Collins VARFR",
        "short_label": "Collins VARFR+DISSURF",
        "category": "Variable Friction & Surf",
        "grid_label": "25x17 Cart (200m)",
        "physics": "WESTH+DCTA+SURF+IBOT=2 VARFR=1",
        "extract_2d": None,
    },
    {
        "id": "m3_ladds_madsen",
        "case": "m3_ladds_dissurf",
        "deck": "INPUT_madsen_varfr.swn",
        "variant_key": "madsen_varfr",
        "extra_inputs": ("m3_ladds_mad.frc",),
        "expected_solves": 1,
        "title": "Full Coastal + Madsen VARFR",
        "short_label": "Madsen VARFR+DISSURF",
        "category": "Variable Friction & Surf",
        "grid_label": "25x17 Cart (200m)",
        "physics": "WESTH+DCTA+SURF+IBOT=3 VARFR=1",
        "extract_2d": None,
    },
    {
        "id": "canairy_parent",
        "case": "canairy_parent",
        "deck": "INPUT.swn",
        "variant_key": None,
        "extra_inputs": (),
        "expected_solves": 1,
        "title": "Atlantic Island Parent Shelf",
        "short_label": "Island Parent (Sph)",
        "category": "Operational Nesting",
        "grid_label": "291x195 Sph (48k pts)",
        "physics": "KSPHER=1 WESTH+DCTA+SURF+SBOT",
        "extract_2d": None,
    },
    {
        "id": "canairy_nest",
        "case": "canairy_nest",
        "deck": "INPUT.swn",
        "variant_key": None,
        "extra_inputs": (),
        "expected_solves": 1,
        "title": "Atlantic Nearshore Island Nest",
        "short_label": "Island Nest (Sph)",
        "category": "Operational Nesting",
        "grid_label": "315x246 Sph (49.5k pts)",
        "physics": "BOUNDNEST1 + Full Coastal Physics",
        "extract_2d": "nest_20260320_06.mat",
    },
)

FAIL_CLOSED_SPEC = {
    "id": "m1b_spherical",
    "case": "m1b_spherical",
    "deck": "INPUT.swn",
    "variant_key": None,
    "extra_inputs": (),
    "expected_solves": 1,
    "title": "Spherical + SORDUP (Unfixtured Arm Fail-Closed Control)",
    "expected_reason_substr": "spherical grid (KSPHER>0) with SORDUP (PROPSC=2) has no oracle fixture",
}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def count_validated_feature_rows():
    fpath = os.path.join(REPO_ROOT, "features.yaml")
    n = 0
    with open(fpath, "r", encoding="utf-8") as f:
        for ln in f:
            if "status: gpu-validated" in ln:
                n += 1
    if n <= 0:
        raise RuntimeError(f"failed to read validated row count from {fpath}")
    return n


def resolve_cli_path(p):
    if not p:
        return ""
    return os.path.abspath(os.path.expanduser(p))


def expand_src_path(src_str, data_root):
    if src_str.startswith("$SWG_DATA/"):
        return os.path.abspath(os.path.join(data_root, src_str[len("$SWG_DATA/"):]))
    if os.path.isabs(src_str):
        return os.path.abspath(src_str)
    return os.path.abspath(os.path.join(REPO_ROOT, src_str))


def inspect_release_binary(swangpu_abs, expected_build_id):
    """Bind release executable SHA-256, linked libswg_host.so SHA-256, and embedded SWG_BUILD_ID."""
    if not os.path.isfile(swangpu_abs):
        raise FileNotFoundError(f"missing swangpu binary: {swangpu_abs}")
    if not expected_build_id or "+dirty" in expected_build_id:
        raise RuntimeError(f"expected clean immutable build ID, got {expected_build_id!r}")
    exe_sha = sha256_file(swangpu_abs)
    dso_name = None
    dso_path = None
    dso_sha = None
    ldd_res = subprocess.run(["ldd", swangpu_abs], capture_output=True, text=True, check=False)
    if ldd_res.returncode == 0:
        for ln in ldd_res.stdout.splitlines():
            s = ln.strip()
            if "libswg_host" in s:
                toks = s.split()
                dso_name = toks[0]
                if "=>" in toks:
                    idx = toks.index("=>")
                    if idx + 1 < len(toks) and os.path.isfile(toks[idx + 1]):
                        dso_path = os.path.abspath(toks[idx + 1])
                        dso_sha = sha256_file(dso_path)
    if dso_name != "libswg_host.so" or not dso_path or not dso_sha:
        raise RuntimeError(f"expected release swangpu linked against libswg_host.so, got {dso_name!r}")
    # Verify exact NUL-terminated SWG_BUILD_ID is embedded in libswg_host.so ELF bytes (and NOT +dirty)
    with open(dso_path, "rb") as f:
        dso_bytes = f.read()
    needle_clean = b"\x00" + expected_build_id.encode("ascii") + b"\x00"
    needle_dirty = expected_build_id.encode("ascii") + b"+dirty"
    if needle_dirty in dso_bytes:
        raise RuntimeError(f"libswg_host.so carries +dirty build ID ({expected_build_id}+dirty); build from clean tree")
    if needle_clean not in dso_bytes:
        raise RuntimeError(f"libswg_host.so does not contain expected embedded SWG_BUILD_ID {expected_build_id!r}")
    return {
        "swangpu_sha256": exe_sha,
        "dso_name": dso_name,
        "dso_sha256": dso_sha,
        "expected_build_id": expected_build_id,
    }


def query_local_gpu_device():
    cmd = ["nvidia-smi", "--query-gpu=name,compute_cap,memory.total", "--format=csv,noheader"]
    vis = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if vis and vis.split(",")[0].strip().isdigit():
        cmd.extend(["-i", vis.split(",")[0].strip()])
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0 or not res.stdout.strip():
        raise RuntimeError("nvidia-smi failed while querying GPU device inside held lock")
    parts = [p.strip() for p in res.stdout.strip().splitlines()[0].split(",")]
    name = parts[0]
    cc = parts[1].replace(".", "") if len(parts) > 1 else "unknown"
    vram_mib = int(re.sub(r"[^0-9]", "", parts[2])) if len(parts) > 2 else 0
    return {"gpu_name": name, "cuda_arch": f"sm_{cc}", "vram_mib": vram_mib}


def load_expected_outputs(spec):
    case_dir = os.path.join(REPO_ROOT, "tests", "cases", spec["case"])
    if spec.get("variant_key"):
        vref = load_strict(os.path.join(case_dir, "variants_ref.json"))
        if vref.get("oracle_exe_sha256") != ORACLE_EXE_SHA256:
            raise RuntimeError(f"{spec['id']}: variants_ref.json oracle pin mismatch")
        vent = vref["variants"][spec["variant_key"]]
        outs = {k: v for k, v in vent["outputs"].items() if k not in VOLATILE_FILES}
        return outs, vent["deck_sha256"]
    manifest = load_strict(os.path.join(case_dir, "case.json"))
    ref_outs = manifest.get("reference", {}).get("outputs", {})
    outs = {k: v for k, v in ref_outs.items() if k not in VOLATILE_FILES}
    if not outs:
        raise RuntimeError(f"{spec['id']}: case.json has no non-volatile reference.outputs")
    return outs, manifest["deck_sha256"]


def stage_case(spec, out_dir, data_root):
    case_dir = os.path.join(REPO_ROOT, "tests", "cases", spec["case"])
    manifest = load_strict(os.path.join(case_dir, "case.json"))
    expected_outputs, expected_deck_sha = load_expected_outputs(spec)
    if os.path.exists(out_dir):
        shutil.rmtree(out_dir)
    os.makedirs(out_dir, exist_ok=True)
    deck_src = os.path.join(case_dir, spec["deck"])
    if not os.path.isfile(deck_src):
        raise FileNotFoundError(f"missing deck {deck_src}")
    if sha256_file(deck_src) != expected_deck_sha:
        raise RuntimeError(f"deck sha256 mismatch for {spec['id']} ({spec['deck']})")
    shutil.copyfile(deck_src, os.path.join(out_dir, "INPUT"))
    staged = {"INPUT"}
    for ent in manifest.get("inputs", []):
        src = expand_src_path(ent["src"], data_root)
        if not os.path.isfile(src):
            raise FileNotFoundError(f"missing input for {spec['id']}: {ent['name']}")
        if not ent.get("sha256") or sha256_file(src) != ent["sha256"]:
            raise RuntimeError(f"input sha256 mismatch for {spec['id']}: {ent['name']}")
        shutil.copyfile(src, os.path.join(out_dir, ent["name"]))
        staged.add(ent["name"])
    for extra in spec.get("extra_inputs", ()):
        src = os.path.join(case_dir, extra)
        if not os.path.isfile(src):
            raise FileNotFoundError(f"missing extra input for {spec['id']}: {extra}")
        exp_sha = EXTRA_INPUT_SHA256.get(extra)
        if not exp_sha or sha256_file(src) != exp_sha:
            raise RuntimeError(f"extra input sha256 mismatch for {spec['id']}: {extra}")
        shutil.copyfile(src, os.path.join(out_dir, extra))
        staged.add(extra)
    return staged, int(manifest.get("timeout_s", 300)), expected_outputs


def validate_run_witness(rundir, expected_solves, mode, expected_build_id, expected_reason_substr=None, shell_rc=0):
    """Authoritative dual witness check over PRINT + swg_run.jsonl bound to exact expected_build_id."""
    if not expected_build_id or "+dirty" in expected_build_id:
        raise RuntimeError(f"invalid expected_build_id {expected_build_id!r}")
    print_path = os.path.join(rundir, "PRINT")
    jsonl_path = os.path.join(rundir, "swg_run.jsonl")
    norm_end = os.path.isfile(os.path.join(rundir, "norm_end"))
    errfile = os.path.join(rundir, "Errfile")
    err_bytes = os.path.getsize(errfile) if os.path.isfile(errfile) else 0

    if not os.path.isfile(print_path):
        raise RuntimeError(f"missing PRINT in {rundir}")
    if not os.path.isfile(jsonl_path):
        raise RuntimeError(f"missing authoritative swg_run.jsonl in {rundir}")

    print_txt = open(print_path, "r", encoding="utf-8", errors="replace").read()
    print_dispatches = []
    for ln in print_txt.splitlines():
        s = ln.strip()
        if s.startswith("SWG: solve "):
            m = SWG_PRINT_RE.fullmatch(s)
            if not m:
                raise RuntimeError(f"malformed SWG PRINT line in {rundir}: {s!r}")
            print_dispatches.append((m.group(1), m.group(2), s))

    raw_lines = [ln.strip() for ln in open(jsonl_path, "r", encoding="utf-8") if ln.strip()]
    if len(raw_lines) < 2:
        raise RuntimeError(f"swg_run.jsonl too short ({len(raw_lines)} lines) in {rundir}")
    hdr = loads_strict(raw_lines[0])
    if hdr.get("type") != "run" or hdr.get("record_version") != 1:
        raise RuntimeError(f"invalid swg_run.jsonl header in {rundir}: {hdr}")
    if hdr.get("libswg") != expected_build_id:
        raise RuntimeError(f"{rundir}: swg_run.jsonl libswg build ID mismatch: got {hdr.get('libswg')!r} want {expected_build_id!r}")
    if hdr.get("preset") != "cuda" or hdr.get("fp_profile") != "strict":
        raise RuntimeError(f"{rundir}: non-cuda/non-strict header in swg_run.jsonl: {hdr}")
    if not is_exact_int(hdr.get("abi")) or hdr["abi"] < 1:
        raise RuntimeError(f"invalid ABI version in header in {rundir}: {hdr}")

    dispatches = [loads_strict(ln) for ln in raw_lines[1:]]
    if len(dispatches) != expected_solves:
        raise RuntimeError(f"{rundir}: expected {expected_solves} JSONL dispatch(es), got {len(dispatches)}")
    if len(print_dispatches) != expected_solves:
        raise RuntimeError(f"{rundir}: expected {expected_solves} PRINT SWG line(s), got {len(print_dispatches)}")

    for idx, (d, (p_backend, p_reason, _raw)) in enumerate(zip(dispatches, print_dispatches), 1):
        if d.get("type") != "dispatch" or d.get("n") != idx:
            raise RuntimeError(f"{rundir}: bad dispatch record #{idx}: type={d.get('type')} n={d.get('n')}")
        if d.get("binary") != "release":
            raise RuntimeError(f"{rundir}: dispatch #{idx} not release binary: {d.get('binary')!r}")
        if d.get("admission") != "gpu-validated":
            raise RuntimeError(f"{rundir}: dispatch #{idx} not gpu-validated admission: {d.get('admission')!r}")
        if d.get("fp_profile") != "strict":
            raise RuntimeError(f"{rundir}: dispatch #{idx} not strict fp_profile: {d.get('fp_profile')!r}")
        if d.get("test_hooks") != []:
            raise RuntimeError(f"{rundir}: dispatch #{idx} has active test_hooks: {d.get('test_hooks')!r}")
        expected_print_reason = d.get("error") if mode == "refuse" else d.get("reason")
        if expected_print_reason != p_reason:
            raise RuntimeError(f"{rundir}: dispatch #{idx} PRINT/JSONL reason mismatch: {p_reason!r} != {expected_print_reason!r}")

        if mode == "cuda_release":
            if shell_rc != 0 or not norm_end or err_bytes != 0:
                raise RuntimeError(f"{rundir}: cuda_release run unhealthy (rc={shell_rc}, norm_end={norm_end}, err_bytes={err_bytes})")
            if p_backend != "cuda" or d.get("backend") != "cuda":
                raise RuntimeError(f"{rundir}: dispatch #{idx} backend not cuda (PRINT={p_backend!r}, JSONL={d.get('backend')!r})")
            if d.get("gpu_admitted") is not True or d.get("advance_status") != 0:
                raise RuntimeError(f"{rundir}: dispatch #{idx} not cleanly admitted (admitted={d.get('gpu_admitted')}, status={d.get('advance_status')})")
            if d.get("fallback") != "none" or d.get("error") is not None or d.get("blockers") != []:
                raise RuntimeError(f"{rundir}: dispatch #{idx} unexpected fallback/error/blockers")
            grows = d.get("gate_rows")
            if not isinstance(grows, list) or not grows or any(r.get("status") != "gpu-validated" for r in grows):
                raise RuntimeError(f"{rundir}: dispatch #{idx} gate_rows not all gpu-validated")
            if not isinstance(d.get("solve"), dict):
                raise RuntimeError(f"{rundir}: dispatch #{idx} missing CUDA solve telemetry")
        elif mode == "refuse":
            if norm_end:
                raise RuntimeError(f"{rundir}: refuse control unexpectedly wrote norm_end")
            if p_backend != "none" or d.get("backend") != "fortran":
                raise RuntimeError(f"{rundir}: refuse control bad backend (PRINT={p_backend!r}, JSONL={d.get('backend')!r})")
            if d.get("gpu_admitted") is not False or d.get("advance_status") != -4:
                raise RuntimeError(f"{rundir}: refuse control bad status (admitted={d.get('gpu_admitted')}, status={d.get('advance_status')})")
            if d.get("fallback") != "none" or d.get("solve") is not None:
                raise RuntimeError(f"{rundir}: refuse control unexpected fallback or solve telemetry")
            if expected_reason_substr and expected_reason_substr not in str(d.get("reason", "")):
                raise RuntimeError(f"{rundir}: refuse control reason missing {expected_reason_substr!r}: {d.get('reason')!r}")
            if expected_reason_substr and expected_reason_substr not in str(d.get("error", "")):
                raise RuntimeError(f"{rundir}: refuse control error missing {expected_reason_substr!r}: {d.get('error')!r}")
        elif mode == "fallback_cpu":
            if shell_rc != 0 or not norm_end or err_bytes != 0:
                raise RuntimeError(f"{rundir}: fallback_cpu run unhealthy (rc={shell_rc}, norm_end={norm_end}, err_bytes={err_bytes})")
            if p_backend != "fortran" or d.get("backend") != "fortran":
                raise RuntimeError(f"{rundir}: fallback_cpu bad backend (PRINT={p_backend!r}, JSONL={d.get('backend')!r})")
            if d.get("gpu_admitted") is not False or d.get("advance_status") != 1:
                raise RuntimeError(f"{rundir}: fallback_cpu bad status (admitted={d.get('gpu_admitted')}, status={d.get('advance_status')})")
            if d.get("fallback") != "cpu" or d.get("solve") is not None:
                raise RuntimeError(f"{rundir}: fallback_cpu unexpected fallback/solve")
            if expected_reason_substr and expected_reason_substr not in str(d.get("reason", "")):
                raise RuntimeError(f"{rundir}: fallback_cpu reason missing {expected_reason_substr!r}")
        else:
            raise ValueError(f"unknown witness mode {mode!r}")

    return {
        "libswg": hdr["libswg"],
        "preset": hdr["preset"],
        "fp_profile": hdr["fp_profile"],
        "abi": hdr["abi"],
        "dispatches": len(dispatches),
        "expected_dispatches": expected_solves,
        "all_cuda_release": mode == "cuda_release",
        "advance_statuses": [int(d["advance_status"]) for d in dispatches],
        "backends": [d["backend"] for d in dispatches],
        "print_line": print_dispatches[0][2],
        "reason": dispatches[0]["reason"],
        "shell_rc": int(shell_rc),
        "norm_end": norm_end,
    }


def parse_mat5(path):
    with open(path, "rb") as f:
        b = f.read()
    if len(b) < 128 or b[126:128] not in (b"IM", b"MI"):
        raise ValueError(f"not a MAT-5 file: {path}")
    en = "<" if b[126:128] == b"IM" else ">"

    def read_elem(off):
        if off + 8 > len(b):
            raise ValueError(f"truncated MAT-5 header at {off} in {path}")
        t, n = struct.unpack_from(en + "II", b, off)
        if t >> 16:
            sz = t >> 16
            if off + 8 > len(b) or sz > 4:
                raise ValueError(f"malformed MAT-5 small element in {path}")
            return t & 0xFFFF, b[off + 4:off + 4 + sz], off + 8
        nxt = off + 8 + ((n + 7) // 8) * 8
        if nxt > len(b):
            raise ValueError(f"truncated MAT-5 element at {off} in {path}")
        return t, b[off + 8:off + 8 + n], nxt

    out = {}
    off = 128
    while off < len(b):
        t, payload, off = read_elem(off)
        if t != 14:
            raise ValueError(f"unsupported MAT-5 element {t} in {path}")
        p = 0
        sub = []
        while p < len(payload):
            tt, nn = struct.unpack_from(en + "II", payload, p)
            if tt >> 16:
                sub.append((tt & 0xFFFF, payload[p + 4:p + 4 + (tt >> 16)]))
                p += 8
            else:
                sub.append((tt, payload[p + 8:p + 8 + nn]))
                p += 8 + ((nn + 7) // 8) * 8
        if len(sub) < 4:
            raise ValueError(f"malformed MAT-5 matrix subelements in {path}")
        dims = struct.unpack(en + f"{len(sub[1][1]) // 4}i", sub[1][1])
        name = sub[2][1].decode("latin-1").rstrip("\x00")
        dtype_id, raw = sub[3]
        expected_elems = 1
        for d in dims:
            if d < 0:
                raise ValueError(f"negative dim in MAT-5 {path}")
            expected_elems *= d
        if dtype_id == 7:
            cnt = len(raw) // 4
            if cnt != expected_elems or len(raw) != cnt * 4:
                raise ValueError(f"MAT-5 f4 element count mismatch for {name} in {path}")
            out[name] = {
                "shape": list(dims),
                "dtype": "f4",
                "u32": struct.unpack(en + f"{cnt}I", raw),
                "f32": struct.unpack(en + f"{cnt}f", raw),
            }
        elif dtype_id == 9:
            cnt = len(raw) // 8
            if cnt != expected_elems or len(raw) != cnt * 8:
                raise ValueError(f"MAT-5 f8 element count mismatch for {name} in {path}")
            out[name] = {
                "shape": list(dims),
                "dtype": "f8",
                "u32": struct.unpack(en + f"{cnt}Q", raw),
                "f32": struct.unpack(en + f"{cnt}d", raw),
            }
        else:
            out[name] = {"shape": list(dims), "dtype": f"t{dtype_id}", "u32": (), "f32": ()}
    if not out:
        raise ValueError(f"empty MAT-5 file (0 matrices): {path}")
    return out


def parse_swan_hotfile(path):
    """Structured parser of SWAN 41.51 UNFORMATTED hotfile (swanpre1.ftn:6898-6939)."""
    with open(path, "rb") as f:
        data = f.read()
    if len(data) < 32:
        raise ValueError(f"empty or truncated SWAN hotfile: {path} ({len(data)} B)")

    off = 0
    n = len(data)

    def read_rec():
        nonlocal off
        if off + 8 > n:
            raise ValueError(f"truncated Fortran record header at {off} in {path}")
        (rlen,) = struct.unpack_from("<I", data, off)
        end = off + 4 + rlen
        if end + 4 > n:
            raise ValueError(f"truncated Fortran record payload (len={rlen}) at {off} in {path}")
        (rlen2,) = struct.unpack_from("<I", data, end)
        if rlen2 != rlen:
            raise ValueError(f"mismatched Fortran record trailer ({rlen} != {rlen2}) at {off} in {path}")
        payload = data[off + 4:end]
        off = end + 4
        return payload

    def read_i32():
        p = read_rec()
        if len(p) != 4:
            raise ValueError(f"expected 4-byte int32 record, got {len(p)} in {path}")
        return struct.unpack("<i", p)[0]

    def read_f32_rec(expected_count):
        p = read_rec()
        if len(p) != 4 * expected_count:
            raise ValueError(f"expected {4 * expected_count}-byte float32 record, got {len(p)} in {path}")
        vals = struct.unpack(f"<{expected_count}f", p)
        for v in vals:
            if not math.isfinite(v):
                raise ValueError(f"non-finite float32 in SWAN hotfile {path}")
        return vals

    _vertxt = read_rec()
    _proj = read_rec()
    nstatm = read_i32()
    if nstatm not in (0, 1):
        raise ValueError(f"invalid NSTATM={nstatm} in {path}")
    if nstatm == 1:
        _itmopt = read_i32()
    optg = read_i32()
    if optg != 5:
        grid_p = read_rec()
        if len(grid_p) != 12:
            raise ValueError(f"expected 12-byte grid dims record, got {len(grid_p)} in {path}")
        ntot, mxc, myc = struct.unpack("<iii", grid_p)
        if mxc <= 0 or myc <= 0 or ntot != mxc * myc:
            raise ValueError(f"invalid hotfile grid dims ({ntot}, {mxc}, {myc}) in {path}")
        for _ in range(mxc * myc):
            read_f32_rec(2)
    else:
        nverts = read_i32()
        if nverts <= 0:
            raise ValueError(f"invalid nverts={nverts} in {path}")
        for _ in range(nverts):
            read_f32_rec(2)

    msc = read_i32()
    if msc <= 0:
        raise ValueError(f"invalid MSC={msc} in {path}")
    for _ in range(msc):
        fval = read_f32_rec(1)[0]
        if fval <= 0.0:
            raise ValueError(f"non-positive frequency {fval} in {path}")
    mdc = read_i32()
    if mdc <= 0:
        raise ValueError(f"invalid MDC={mdc} in {path}")
    for _ in range(mdc):
        read_f32_rec(1)

    if nstatm == 1:
        _chtime = read_rec()

    ac2_words = 0
    wet_points = 0
    bins = mdc * msc
    if optg != 5:
        for _ in range(mxc * myc):
            indx = read_i32()
            if indx != 1:
                read_f32_rec(bins)
                ac2_words += bins
                wet_points += 1
    else:
        for _ in range(nverts):
            read_f32_rec(bins)
            ac2_words += bins
            wet_points += 1

    if off != n:
        raise ValueError(f"trailing bytes ({n - off} B) in SWAN hotfile {path}")
    if ac2_words <= 0 or wet_points <= 0:
        raise ValueError(f"hotfile contains zero active AC2 words: {path}")
    return {"ac2_floats": ac2_words, "wet_points": wet_points, "mdc": mdc, "msc": msc}


def colmajor_to_rowmajor_f32(vals, shape):
    nrows, ncols = int(shape[0]), int(shape[1])
    rm = [0.0] * (nrows * ncols)
    for c in range(ncols):
        base = c * nrows
        for r in range(nrows):
            rm[r * ncols + c] = vals[base + r]
    return rm


def encode_f32_zlib_b64(vals):
    raw = struct.pack(f"<{len(vals)}f", *vals)
    return base64.b64encode(zlib.compress(raw, level=9)).decode("ascii")


def summarize_field_vals(vname, u32_s, f32_s, u32_g, f32_g, dtype="f4"):
    if len(u32_s) != len(u32_g) or not u32_s:
        raise RuntimeError(f"{vname}: empty or mismatched word count ({len(u32_s)} vs {len(u32_g)})")
    bit_diffs = 0
    max_abs = 0.0
    valid = 0
    vmin = None
    vmax = None
    for a_u, a_f, b_u, b_f in zip(u32_s, f32_s, u32_g, f32_g):
        if a_u != b_u:
            bit_diffs += 1
        a_fill = (dtype == "f4" and a_u == FILL_SENTINEL)
        b_fill = (dtype == "f4" and b_u == FILL_SENTINEL)
        if a_fill or b_fill:
            if a_fill != b_fill:
                raise RuntimeError(f"{vname}: fill sentinel mismatch between serial and GPU")
            continue
        if not math.isfinite(a_f) or not math.isfinite(b_f):
            raise RuntimeError(f"{vname}: unexpected non-finite value (not SWAN FILL_SENTINEL 0x7F800001)")
        valid += 1
        if vmin is None or a_f < vmin:
            vmin = a_f
        if vmax is None or a_f > vmax:
            vmax = a_f
        d = abs(a_f - b_f)
        if d > max_abs:
            max_abs = d
    if valid == 0:
        raise RuntimeError(f"{vname}: zero valid finite values")
    return {
        "count": len(u32_s),
        "valid_count": valid,
        "bit_diffs": bit_diffs,
        "max_abs_diff": float(max_abs),
        "min_val": round(vmin, 6),
        "max_val": round(vmax, 6),
    }


def parse_swan_table(path):
    headers = None
    rows = []
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            if s.startswith("%"):
                toks = s.lstrip("%").strip().split()
                if toks and toks[0] in ("Dist", "Xp", "Hsig", "Time", "HS"):
                    headers = toks
                continue
            vals = []
            for tok in s.split():
                if "*" in tok:
                    raise ValueError(f"overflow stars token {tok!r} in SWAN table {path}")
                v = float(tok)
                if not math.isfinite(v):
                    raise ValueError(f"non-finite value {tok!r} in SWAN table {path}")
                vals.append(v)
            if vals:
                rows.append(vals)
    if not rows:
        raise ValueError(f"empty SWAN table {path}")
    return headers, rows


def run_serial(exe, rundir, cpus, timeout_s):
    cmd = ["timeout", str(timeout_s), "nice", "-n", "19", "taskset", "-c", cpus, exe]
    t0 = time.monotonic()
    res = subprocess.run(cmd, cwd=rundir, capture_output=True, text=True, check=False)
    wall = time.monotonic() - t0
    if res.returncode != 0:
        raise RuntimeError(f"serial swan.exe failed (rc={res.returncode}) in {rundir}:\n{res.stderr[-400:]}")
    if not os.path.isfile(os.path.join(rundir, "norm_end")):
        raise RuntimeError(f"serial swan.exe missing norm_end in {rundir}")
    return wall


def run_swangpu_direct(swangpu_abs, rundir, cpus, timeout_s, fallback="none"):
    env = os.environ.copy()
    env.pop("SWG_ADMIT", None)
    env.pop("LD_PRELOAD", None)
    env["SWG_BACKEND"] = "cuda"
    env["SWG_FALLBACK"] = fallback
    env["SWG_CPUS"] = cpus
    env["LC_ALL"] = "C"
    cmd = ["timeout", str(timeout_s), "nice", "-n", "19", "taskset", "-c", cpus, swangpu_abs]
    t0 = time.monotonic()
    res = subprocess.run(cmd, cwd=rundir, env=env, capture_output=True, text=True, check=False)
    wall = time.monotonic() - t0
    return {"rc": res.returncode, "wall_s": wall, "stderr_tail": res.stderr[-300:]}


def run_gpu_batch_worker(swangpu_abs, cpus, meta_path):
    """Executed INSIDE held GPU lock; binds runtime binary/DSO/build-ID/device to every run."""
    meta = load_strict(meta_path)
    expected_build_id = meta["expected_build_id"]
    runtime_bin = inspect_release_binary(swangpu_abs, expected_build_id)
    if (runtime_bin["swangpu_sha256"] != meta["prelaunch_swangpu_sha256"] or
            runtime_bin["dso_sha256"] != meta["prelaunch_dso_sha256"]):
        raise RuntimeError("runtime swangpu/libswg_host.so changed between prelaunch and GPU worker")

    dev_info = query_local_gpu_device()
    out = {"device": dev_info, "runtime_bin": runtime_bin, "decks": {}, "fail_closed": {}}
    for item in meta["decks"]:
        cid = item["id"]
        r = run_swangpu_direct(swangpu_abs, item["gpu_dir"], cpus, int(item["timeout_s"]), fallback="none")
        wit = validate_run_witness(
            item["gpu_dir"], int(item["expected_solves"]), "cuda_release",
            expected_build_id=expected_build_id, shell_rc=r["rc"],
        )
        out["decks"][cid] = {"wall_s": round(r["wall_s"], 4), "witness": wit}
        print(f"  [gpu] {cid:20s} wall={r['wall_s']:6.3f}s  dispatches={wit['dispatches']}  libswg={wit['libswg']}  {wit['print_line']}", flush=True)

    fc = meta["fail_closed"]
    r_refuse = run_swangpu_direct(swangpu_abs, fc["refuse_dir"], cpus, int(fc["timeout_s"]), fallback="none")
    w_refuse = validate_run_witness(
        fc["refuse_dir"], int(fc["expected_solves"]), "refuse",
        expected_build_id=expected_build_id, expected_reason_substr=fc["expected_reason_substr"], shell_rc=r_refuse["rc"],
    )
    r_fb = run_swangpu_direct(swangpu_abs, fc["fallback_dir"], cpus, int(fc["timeout_s"]), fallback="cpu")
    w_fb = validate_run_witness(
        fc["fallback_dir"], int(fc["expected_solves"]), "fallback_cpu",
        expected_build_id=expected_build_id, expected_reason_substr=fc["expected_reason_substr"], shell_rc=r_fb["rc"],
    )
    out["fail_closed"] = {"refuse": w_refuse, "fallback": w_fb}
    atomic_dump_json(out, meta["gpu_out_path"], indent=2)
    return 0


def extract_2d_snapshot(spec, mat_s, mat_g, mat_sha):
    cid = spec["id"]
    keys = list(mat_s.keys())

    def pick_key(prefixes):
        for p in prefixes:
            for k in keys:
                if k.lower().startswith(p.lower()):
                    return k
        return None

    k_hs = pick_key(("Hsig", "HS"))
    k_dep = pick_key(("Depth", "Botlev", "Dep"))
    k_xp = pick_key(("Xp",))
    k_yp = pick_key(("Yp",))
    k_ds = pick_key(("Ssurf", "Dissurf"))
    k_db = pick_key(("Sfric", "Disbot"))
    if not k_hs or not k_dep:
        raise RuntimeError(f"missing Hsig/Depth in 2D snapshot for {cid}: keys={keys}")

    shape = mat_s[k_hs]["shape"]
    nrows, ncols = int(shape[0]), int(shape[1])

    def pack_field(k):
        rm_s = colmajor_to_rowmajor_f32(mat_s[k]["f32"], shape)
        rm_g = colmajor_to_rowmajor_f32(mat_g[k]["f32"], shape)
        u_s = colmajor_to_rowmajor_f32(mat_s[k]["u32"], shape)
        u_g = colmajor_to_rowmajor_f32(mat_g[k]["u32"], shape)
        diffs = sum(1 for a, b in zip(u_s, u_g) if a != b)
        clean_s, clean_g, abs_d, valid_vals = [], [], [], []
        for au, af, bu, bf in zip(u_s, rm_s, u_g, rm_g):
            if au == FILL_SENTINEL:
                if bu != FILL_SENTINEL:
                    raise RuntimeError(f"{cid}.{k}: sentinel mismatch")
                clean_s.append(float("nan"))
                clean_g.append(float("nan"))
                abs_d.append(float("nan"))
            else:
                if not math.isfinite(af) or not math.isfinite(bf):
                    raise RuntimeError(f"{cid}.{k}: non-finite value in 2D snapshot")
                clean_s.append(af)
                clean_g.append(bf)
                valid_vals.append(af)
                abs_d.append(abs(af - bf))
        valid_vals_sorted = sorted(valid_vals)
        p95 = valid_vals_sorted[int(0.95 * (len(valid_vals_sorted) - 1))] if valid_vals_sorted else 0.0
        return {
            "var_name": k,
            "encoding": "zlib+base64+float32_le_rowmajor",
            "serial_b64": encode_f32_zlib_b64(clean_s),
            "gpu_b64": encode_f32_zlib_b64(clean_g),
            "abs_diff_b64": encode_f32_zlib_b64(abs_d),
            "bit_diffs": diffs,
            "max_abs_diff": 0.0 if diffs == 0 else max((v for v in abs_d if math.isfinite(v)), default=0.0),
            "wet_cells": len(valid_vals),
            "dry_cells": len(clean_s) - len(valid_vals),
            "min": round(min(valid_vals), 6),
            "max": round(max(valid_vals), 6),
            "p95": round(p95, 6),
            "mean": round(sum(valid_vals) / len(valid_vals), 6),
        }

    x_range = [0.0, float(ncols - 1)]
    y_range = [0.0, float(nrows - 1)]
    x_unit, y_unit = "km", "km"
    if k_xp and k_yp:
        xs = [v for u, v in zip(mat_s[k_xp]["u32"], mat_s[k_xp]["f32"]) if u != FILL_SENTINEL and math.isfinite(v)]
        ys = [v for u, v in zip(mat_s[k_yp]["u32"], mat_s[k_yp]["f32"]) if u != FILL_SENTINEL and math.isfinite(v)]
        if xs and ys:
            if abs(max(xs) - min(xs)) < 5.0 and abs(max(ys) - min(ys)) < 5.0:
                x_range = [round(min(xs), 4), round(max(xs), 4)]
                y_range = [round(min(ys), 4), round(max(ys), 4)]
                x_unit, y_unit = "deg E", "deg N"
            else:
                x_range = [round(min(xs) / 1000.0, 3), round(max(xs) / 1000.0, 3)]
                y_range = [round(min(ys) / 1000.0, 3), round(max(ys) / 1000.0, 3)]
                x_unit, y_unit = "km", "km"
    elif cid == "m3_ladds_jonswap":
        x_range, y_range = [0.0, 4.8], [0.0, 3.2]

    fields = {"depth": pack_field(k_dep), "hsig": pack_field(k_hs)}
    if k_ds:
        fields["dissurf"] = pack_field(k_ds)
    if k_db:
        fields["disbot"] = pack_field(k_db)

    return {
        "id": cid,
        "title": spec["title"],
        "mat_file": spec["extract_2d"],
        "mat_sha256": mat_sha,
        "shape": [nrows, ncols],
        "x_range": x_range,
        "y_range": y_range,
        "x_unit": x_unit,
        "y_unit": y_unit,
        "fields": fields,
    }


def compare_run_dirs(spec, ser_dir, gpu_dir, staged_s, staged_g, expected_outputs, serial_wall, gpu_wall, witness):
    ser_outs = sorted(f for f in os.listdir(ser_dir) if f not in staged_s and f not in VOLATILE_FILES and os.path.isfile(os.path.join(ser_dir, f)))
    gpu_outs = sorted(f for f in os.listdir(gpu_dir) if f not in staged_g and f not in VOLATILE_FILES and os.path.isfile(os.path.join(gpu_dir, f)))
    req_outs = sorted(expected_outputs.keys())
    if ser_outs != req_outs:
        raise RuntimeError(f"{spec['id']}: serial outputs {ser_outs} != manifest required {req_outs}")
    if gpu_outs != req_outs:
        raise RuntimeError(f"{spec['id']}: gpu outputs {gpu_outs} != manifest required {req_outs}")

    file_records = []
    observables = {}
    mat_words_total = 0
    mat_diffs_total = 0
    ac2_words_total = 0
    tab_vals_total = 0
    tab_diffs_total = 0
    snapshot_2d = None

    for fn in req_outs:
        ps = os.path.join(ser_dir, fn)
        pg = os.path.join(gpu_dir, fn)
        hs = sha256_file(ps)
        hg = sha256_file(pg)
        same = (hs == hg)
        exp_sha = expected_outputs.get(fn)
        if exp_sha and hs != exp_sha:
            raise RuntimeError(f"{spec['id']}: serial {fn} sha256 {hs[:12]} != pinned manifest {exp_sha[:12]}")
        file_records.append({
            "name": fn,
            "bytes": os.path.getsize(ps),
            "sha256_serial": hs,
            "sha256_gpu": hg,
            "byte_identical": same,
        })
        if not same:
            raise RuntimeError(f"{spec['id']}: {fn} NOT byte-identical ({hs[:12]} vs {hg[:12]})")

        if fn.endswith(".mat"):
            ms = parse_mat5(ps)
            mg = parse_mat5(pg)
            if list(ms.keys()) != list(mg.keys()):
                raise RuntimeError(f"{spec['id']}: MAT-5 keys differ in {fn}")
            for vname in ms:
                if ms[vname]["dtype"] not in ("f4", "f8"):
                    continue
                st = summarize_field_vals(vname, ms[vname]["u32"], ms[vname]["f32"], mg[vname]["u32"], mg[vname]["f32"], dtype=ms[vname]["dtype"])
                mat_words_total += st["count"]
                mat_diffs_total += st["bit_diffs"]
                observables[vname] = st
            if spec.get("extract_2d") == fn:
                snapshot_2d = extract_2d_snapshot(spec, ms, mg, hs)
        elif fn.endswith(".hot"):
            hs_hot = parse_swan_hotfile(ps)
            hg_hot = parse_swan_hotfile(pg)
            if hs_hot != hg_hot:
                raise RuntimeError(f"{spec['id']}: hotfile structure mismatch {hs_hot} vs {hg_hot}")
            ac2_words_total += hs_hot["ac2_floats"]
        elif fn.endswith((".tab", ".tbl")):
            hs_hdr, rs = parse_swan_table(ps)
            _hg_hdr, rg = parse_swan_table(pg)
            if len(rs) != len(rg):
                raise RuntimeError(f"{spec['id']}: table row mismatch in {fn}")
            for r_s, r_g in zip(rs, rg):
                if len(r_s) != len(r_g):
                    raise RuntimeError(f"{spec['id']}: table col mismatch in {fn}")
                for vs, vg in zip(r_s, r_g):
                    tab_vals_total += 1
                    if vs != vg:
                        tab_diffs_total += 1
            if hs_hdr and rs and not any(k.lower().startswith("hsig") for k in observables):
                for ci, cname in enumerate(hs_hdr):
                    cvals = [r[ci] for r in rs if ci < len(r) and abs(r[ci] + 9.0) > 1e-5 and abs(r[ci] + 99.0) > 1e-5 and abs(r[ci] + 999.0) > 1e-5]
                    if cvals:
                        observables[f"tab.{cname}"] = {
                            "count": len(rs),
                            "valid_count": len(cvals),
                            "bit_diffs": 0,
                            "max_abs_diff": 0.0,
                            "min_val": round(min(cvals), 6),
                            "max_val": round(max(cvals), 6),
                        }

    if spec.get("extract_2d") and snapshot_2d is None:
        raise RuntimeError(f"{spec['id']}: required 2D snapshot {spec['extract_2d']} was not extracted")

    total_floats = ac2_words_total + mat_words_total
    total_diffs = mat_diffs_total + tab_diffs_total
    if total_diffs != 0 or total_floats <= 0:
        raise RuntimeError(f"{spec['id']}: invalid float comparison (floats={total_floats}, diffs={total_diffs})")

    rec = {
        "id": spec["id"],
        "case_dir": spec["case"],
        "deck_file": spec["deck"],
        "title": spec["title"],
        "short_label": spec["short_label"],
        "category": spec["category"],
        "grid_label": spec["grid_label"],
        "physics": spec["physics"],
        "serial_wall_s": round(serial_wall, 3),
        "gpu_wall_s": round(gpu_wall, 3),
        "speedup": round(serial_wall / gpu_wall, 2) if gpu_wall > 0 else 0.0,
        "swg_dispatch": witness["print_line"],
        "witness": witness,
        "files_compared": len(file_records),
        "files_byte_identical": sum(1 for r in file_records if r["byte_identical"] is True),
        "files": file_records,
        "ac2_floats_compared": ac2_words_total,
        "mat_floats_compared": mat_words_total,
        "total_floats_compared": total_floats,
        "tab_values_compared": tab_vals_total,
        "total_bit_diffs": total_diffs,
        "max_abs_diff_all": 0.0,
        "observables": observables,
    }
    return rec, snapshot_2d


def _validate_p4_op_receipts(p4_gate, p4_raw):
    """Strictly validate nested P4 12x operational gate + raw receipts."""
    if p4_gate.get("verdict") != "PASS" or p4_gate.get("batch") != 12:
        raise RuntimeError("p4_op_5090_gate.json: verdict/batch failed")
    load_g = p4_gate.get("load", {})
    if load_g.get("ok") is not True or load_g.get("batch") != 12:
        raise RuntimeError(f"p4_op_5090_gate.json: load.ok != True ({load_g.get('ok')!r})")
    target_s = p4_gate.get("target_s")
    wall_s = p4_gate.get("wall_s")
    if not is_exact_num(target_s) or target_s <= 0 or not is_exact_num(wall_s) or wall_s <= 0 or wall_s > target_s:
        raise RuntimeError(f"p4_op_5090_gate.json: invalid or exceeding wall_s={wall_s} vs target_s={target_s}")

    chk_by_name = {}
    for chk in p4_gate.get("checks", []):
        if chk.get("pass") is not True:
            raise RuntimeError(f"p4_op_5090_gate.json failed nested check: {chk.get('name')}")
        chk_by_name[chk["name"]] = chk
    for req_chk in ("p4.outputs_24_bit_exact_vs_serial", "p4.warm_eq_timed_all_24",
                    "p4.distinct_12_parent_12_nest", "p4.no_device_alloc_in_runs",
                    "p4.server_errors_0", "p4.wall_measured", "p4.wall_le_target",
                    "release_negative.prod_refuses_load_p4"):
        if req_chk not in chk_by_name:
            raise RuntimeError(f"p4_op_5090_gate.json missing required check {req_chk}")

    p4_par = chk_by_name["p4.outputs_24_bit_exact_vs_serial"]
    if p4_par.get("mismatches") != 0 or p4_par.get("compared") != 12886560 or len(p4_par.get("per_output", [])) != 24:
        raise RuntimeError(f"p4_op_5090_gate.json parity mismatch: {p4_par.get('mismatches')}")
    if any(po.get("mismatches") != 0 or po.get("warm_eq_timed") is not True for po in p4_par["per_output"]):
        raise RuntimeError("p4_op_5090_gate.json per_output mismatch")
    p4_allocs = chk_by_name["p4.no_device_alloc_in_runs"].get("device_allocs", [])
    if len(p4_allocs) < 3 or len(set(p4_allocs)) != 1:
        raise RuntimeError(f"p4_op_5090_gate.json non-constant device_allocs: {p4_allocs}")

    chk_wall = chk_by_name["p4.wall_measured"]
    chk_le = chk_by_name["p4.wall_le_target"]
    if (abs(float(chk_wall["wall_s"]) - float(wall_s)) > 1e-4 or
            abs(float(chk_le["wall_s"]) - float(wall_s)) > 1e-4 or
            float(chk_le["wall_s"]) > float(chk_le["target_s"]) or
            float(chk_le["target_s"]) != float(target_s)):
        raise RuntimeError("p4_op_5090_gate.json wall_s / target_s inconsistency")

    timing_us = chk_wall["server_timing_us"]
    bd = {
        "parent_solve": round(float(timing_us["parent_solve"]) / 1e6, 3),
        "parent_post": round(float(timing_us["parent_post"]) / 1e6, 3),
        "nest_solve": round(float(timing_us["nest_solve"]) / 1e6, 3),
        "nest_post": round(float(timing_us["nest_post"]) / 1e6, 3),
        "write": round(float(timing_us["write"]) / 1e6, 3),
    }
    if abs(sum(bd.values()) - float(wall_s)) > 0.05 or abs(float(timing_us["wall"]) / 1e6 - float(wall_s)) > 0.05:
        raise RuntimeError(f"p4_op_5090_gate.json breakdown sum {sum(bd.values()):.3f} != wall_s {wall_s}")

    # Cross-check raw receipt hardware/oracle/binary/VRAM/timing bindings
    if p4_raw.get("ok") is not True or p4_raw.get("load", {}).get("ok") is not True or p4_raw.get("serve_rc") != 0:
        raise RuntimeError("p4_op_5090_raw.json top-level ok/load/serve_rc check failed")
    hello = p4_raw.get("hello", {})
    if (hello.get("ok") is not True or hello.get("device") != "NVIDIA GeForce RTX 5090" or
            hello.get("cc") != "120" or hello.get("oracle_exe_sha256") != ORACLE_EXE_SHA256):
        raise RuntimeError(f"p4_op_5090_raw.json hello identity mismatch: {hello}")
    if p4_raw.get("serve_sha256") != RTX5090_BUNDLE_PINS["val_serve_sha256"]:
        raise RuntimeError(f"p4_op_5090_raw.json serve_sha256 mismatch: {p4_raw.get('serve_sha256')!r}")
    if p4_raw.get("release_negative_prod", {}).get("load", {}).get("ok") is not False:
        raise RuntimeError("p4_op_5090_raw.json release_negative_prod did not fail closed")
    runs = p4_raw.get("runs", [])
    if len(runs) < 2 or any(r.get("reply", {}).get("ok") is not True for r in runs):
        raise RuntimeError("p4_op_5090_raw.json missing runs or run reply.ok != True")
    timed_runs = [r for r in runs if r.get("tag") == "timed"]
    if len(timed_runs) != 1 or abs(float(timed_runs[0].get("wall_s", -1.0)) - float(wall_s)) > 1e-4:
        raise RuntimeError("p4_op_5090_raw.json timed run wall_s mismatch vs gate")
    stats_ld = p4_raw.get("stats_loaded", {})
    stats_wm = p4_raw.get("stats_after_warm", {})
    stats_tm = p4_raw.get("stats_after_timed", {})
    parent_arena = p4_raw.get("load", {}).get("parent", {}).get("arena_bytes", 0)
    nest_arena = p4_raw.get("load", {}).get("nest", {}).get("arena_bytes", 0)
    if (stats_ld.get("ok") is not True or stats_wm.get("ok") is not True or stats_tm.get("ok") is not True or
            stats_ld.get("errors") != 0 or stats_wm.get("errors") != 0 or stats_tm.get("errors") != 0 or
            not is_exact_int(stats_ld.get("device_bytes")) or stats_ld["device_bytes"] <= 0 or
            stats_wm.get("device_bytes") != stats_ld["device_bytes"] or
            stats_tm.get("device_bytes") != stats_ld["device_bytes"] or
            not is_exact_int(parent_arena) or not is_exact_int(nest_arena) or
            parent_arena <= 0 or nest_arena <= 0 or parent_arena + nest_arena > stats_ld["device_bytes"] or
            [stats_ld.get("device_allocs"), stats_wm.get("device_allocs"), stats_tm.get("device_allocs")] != [int(a) for a in p4_allocs]):
        raise RuntimeError(f"p4_op_5090_raw.json stats_loaded/warm/timed mismatch: {stats_ld} / {stats_tm}")

    return {
        "wall_s": float(wall_s),
        "breakdown_s": bd,
        "compared_words": int(p4_par["compared"]),
        "mismatches": int(p4_par["mismatches"]),
        "device_allocs": [int(a) for a in p4_allocs],
        "device_bytes": int(stats_ld["device_bytes"]),
        "serve_sha256": p4_raw["serve_sha256"],
    }


def _validate_tenerife5_receipt(t5, expected_serve_sha):
    if t5.get("verdict") != "PASS" or len(t5.get("profiles", [])) != 5:
        raise RuntimeError("tenerife5_5090.json verdict/profile count failed")
    if t5.get("host_sha256") != RTX5090_BUNDLE_PINS["val_swangpu_sha256"]:
        raise RuntimeError(f"tenerife5_5090.json host_sha256 mismatch: {t5.get('host_sha256')!r}")
    if t5.get("serve_sha256") != expected_serve_sha:
        raise RuntimeError(f"tenerife5_5090.json serve_sha256 mismatch vs P4 raw: {t5.get('serve_sha256')!r}")
    budget = t5.get("budget_bytes")
    if not is_exact_int(budget) or budget <= 0:
        raise RuntimeError("tenerife5_5090.json invalid budget_bytes")
    for p in t5["profiles"]:
        srv = p.get("serve", {})
        if (p.get("pass") is not True or p.get("admission_ok") is not True or
                p.get("cap_rc") != 0 or p.get("gpu_rc") != 0 or p.get("serial_rc") != 0 or
                p.get("parity_hotfile_bit_exact") is not True or
                not HEX64_RE.fullmatch(str(p.get("hot_sha256_gpu", ""))) or
                p.get("hot_sha256_gpu") != p.get("hot_sha256_serial") or
                p.get("serve_solve_ok") is not True or
                srv.get("load_ok") is not True or srv.get("solve_ok") is not True or
                srv.get("rc") != 0 or srv.get("error") is not None or
                not is_exact_int(srv.get("solve_us")) or srv["solve_us"] <= 0 or
                p.get("vram_le_budget") is not True or
                not (0 < srv.get("arena_bytes", 0) <= srv.get("device_bytes", 0) == p.get("vram_bytes", -1) <= budget)):
            raise RuntimeError(f"tenerife5_5090.json profile failed strict validation: {p.get('profile')}")


def _validate_inverse_receipt(rec, expected_profile, expected_batch):
    if rec.get("schema") != "swg-cp2-p4-result/1":
        raise RuntimeError(f"inverse receipt {expected_profile}: bad schema {rec.get('schema')!r}")
    if rec.get("pass") is not True or rec.get("fails") != []:
        raise RuntimeError(f"inverse receipt {expected_profile}: pass!=True or non-empty fails")
    if rec.get("profile") != expected_profile or rec.get("batch") != expected_batch:
        raise RuntimeError(f"inverse receipt {expected_profile}: profile/batch mismatch")
    if rec.get("serial_exe_sha256") != ORACLE_EXE_SHA256:
        raise RuntimeError(f"inverse receipt {expected_profile}: oracle SHA-256 mismatch")
    if rec.get("tool_sha256") != RTX5090_BUNDLE_PINS["val_batch_tool_sha256"]:
        raise RuntimeError(f"inverse receipt {expected_profile}: tool_sha256 mismatch")
    if rec.get("manifest_sha256") != RTX5090_BUNDLE_PINS["inv_manifest_sha256"]:
        raise RuntimeError(f"inverse receipt {expected_profile}: manifest_sha256 mismatch")
    if rec.get("fp_profile") != "strict" or rec.get("tool_rc") != 0:
        raise RuntimeError(f"inverse receipt {expected_profile}: non-strict or nonzero tool_rc")
    if rec.get("distinct_ac2") != expected_batch or rec.get("variants_ok") != expected_batch:
        raise RuntimeError(f"inverse receipt {expected_profile}: incomplete distinct/variants_ok")
    par = rec.get("parity", {})
    anchors = par.get("anchors", {})
    if not anchors or par.get("mismatches") != 0 or not is_exact_int(par.get("compared")) or par["compared"] <= 0:
        raise RuntimeError(f"inverse receipt {expected_profile}: parity failure {par}")
    if (sum(int(a.get("compared", 0)) for a in anchors.values()) != par["compared"] or
            sum(int(a.get("mismatches", 0)) for a in anchors.values()) != 0 or
            any(a.get("mismatches") != 0 or a.get("roi_digest_equal") is not True for a in anchors.values())):
        raise RuntimeError(f"inverse receipt {expected_profile}: anchor reconciliation failed")
    base_anchor = anchors.get("base")
    if (not isinstance(base_anchor, dict) or base_anchor.get("mismatches") != 0 or
            base_anchor.get("roi_digest_equal") is not True or
            not is_exact_int(base_anchor.get("compared")) or base_anchor["compared"] <= 0):
        raise RuntimeError(f"inverse receipt {expected_profile}: missing or failed base serial anchor")
    fins = rec.get("finalists", [])
    if rec.get("cold_finalist_identical") is not True or len(fins) < 2:
        raise RuntimeError(f"inverse receipt {expected_profile}: finalist count or cold_finalist_identical failed")
    has_serial_base_finalist = False
    for fin in fins:
        if fin.get("identical") is not True or fin.get("icond") != 0:
            raise RuntimeError(f"inverse receipt {expected_profile}: finalist identical/icond check failed: {fin}")
        if "equals_serial" in fin:
            es = fin["equals_serial"]
            if es is not True and es != "base (via variant 0)":
                raise RuntimeError(f"inverse receipt {expected_profile}: finalist equals_serial marker invalid: {fin}")
            if fin.get("equals_variant") != 0 or fin.get("factor") != 1.0:
                raise RuntimeError(f"inverse receipt {expected_profile}: base finalist variant/factor mismatch: {fin}")
            has_serial_base_finalist = True
    if not has_serial_base_finalist:
        raise RuntimeError(f"inverse receipt {expected_profile}: missing verified equals_serial base finalist")
    rn = rec.get("release_negative", {})
    if rn.get("refused") is not True or rn.get("tool_sha256") != RTX5090_BUNDLE_PINS["rel_batch_tool_sha256"]:
        raise RuntimeError(f"inverse receipt {expected_profile}: missing or unbound release_negative refusal")
    for k in ("wall_s", "cold_s", "warm_s", "update_s", "update2_s", "roi_s", "cold_finalist_s", "case_it_ms"):
        if not is_exact_num(rec.get(k)) or rec[k] < 0:
            raise RuntimeError(f"inverse receipt {expected_profile}: invalid timing field {k}")


def load_gpu_generation_and_inverse_data(benchmarks_path, rtx5090_dir):
    """Strictly validate every imported receipt and derive ALL sm_61 & sm_120 numbers from receipts (0 hardcoded literals)."""
    bm = load_strict(benchmarks_path)
    if bm.get("schema") != "swg-public-benchmarks/1":
        raise RuntimeError("benchmarks.json: unexpected schema")
    if bm.get("swan_reference", {}).get("serial_exe_sha256") != ORACLE_EXE_SHA256:
        raise RuntimeError("benchmarks.json: oracle SHA-256 mismatch")
    for r in bm["single_run"]:
        if r.get("byte_identical") is not True or r.get("max_abs_diff_hs_m") != 0.0:
            raise RuntimeError(f"benchmarks.json single_run[{r.get('id')}] parity check failed")
        if abs(float(r["serial_s"]) / float(r["sm61_s"]) - float(r["sm61_speedup"])) > 0.1:
            raise RuntimeError(f"benchmarks.json single_run[{r.get('id')}] sm61 speedup inconsistency")
        if r.get("sm120_s") is not None and abs(float(r["serial_s"]) / float(r["sm120_s"]) - float(r["sm120_speedup"])) > 0.2:
            raise RuntimeError(f"benchmarks.json single_run[{r.get('id')}] sm120 speedup inconsistency")
    for r in bm["batched_throughput"]:
        if r.get("sm61_wall_s") is not None:
            if float(r["sm61_wall_s"]) <= 0 or abs(float(r["serial_equiv_s"]) / float(r["sm61_wall_s"]) - float(r["sm61_speedup_serial"])) > 0.2:
                raise RuntimeError(f"benchmarks.json batched[{r.get('id')}] sm61 speedup inconsistency")
        if r.get("sm120_wall_s") is not None:
            if float(r["sm120_wall_s"]) <= 0 or abs(float(r["serial_equiv_s"]) / float(r["sm120_wall_s"]) - float(r["sm120_speedup_serial"])) > 0.3:
                raise RuntimeError(f"benchmarks.json batched[{r.get('id')}] sm120 speedup inconsistency")

    preflight_p = os.path.join(rtx5090_dir, "preflight_snapshot.txt")
    if not os.path.isfile(preflight_p):
        raise RuntimeError("missing preflight_snapshot.txt in rtx5090-dir")
    pf_txt = open(preflight_p, "r", encoding="utf-8", errors="replace").read()
    if "NVIDIA GeForce RTX 5090, 12.0," not in pf_txt:
        raise RuntimeError("preflight_snapshot.txt does not identify NVIDIA GeForce RTX 5090 (sm_120)")

    audit_5090 = load_strict(os.path.join(rtx5090_dir, "audit_release.json"))
    if audit_5090.get("ok") is not True or audit_5090.get("failures") != []:
        raise RuntimeError("RTX 5090 audit_release.json failed")
    for tname, tinfo in audit_5090.get("targets", {}).items():
        if (tinfo.get("ok") is not True or
                tinfo.get("checks", {}).get("zero_spills_stack_lmem") is not True or
                tinfo.get("checks", {}).get("zero_ptx") is not True):
            raise RuntimeError(f"RTX 5090 audit target {tname} failed zero-spill/zero-PTX check")

    p4_gate = load_strict(os.path.join(rtx5090_dir, "p4_op_5090_gate.json"))
    p4_raw = load_strict(os.path.join(rtx5090_dir, "p4_op_5090_raw.json"))
    p4_info = _validate_p4_op_receipts(p4_gate, p4_raw)

    t5_5090 = load_strict(os.path.join(rtx5090_dir, "tenerife5_5090.json"))
    _validate_tenerife5_receipt(t5_5090, p4_info["serve_sha256"])

    inv_fix_5090 = load_strict(os.path.join(rtx5090_dir, "p4_inv_FIX_B64_5090.json"))
    inv_mart_5090 = load_strict(os.path.join(rtx5090_dir, "p4_inv_MART_B100_5090.json"))
    _validate_inverse_receipt(inv_fix_5090, "FIX-WD-5", 64)
    _validate_inverse_receipt(inv_mart_5090, "TNF-MART-5", 100)

    h01_5090 = load_strict(os.path.join(rtx5090_dir, "h01_parent_5090.json"))
    h01_swg = h01_5090.get("swg_lines", [])
    if (h01_5090.get("ok") is not True or not HEX64_RE.fullmatch(str(h01_5090.get("parent_mat_sha256", ""))) or
            not HEX64_RE.fullmatch(str(h01_5090.get("takeoffs_spec_sha256", ""))) or
            not h01_swg or any(not str(ln).startswith("SWG: solve backend=cuda ") for ln in h01_swg) or
            not is_exact_num(h01_5090.get("wall_s")) or h01_5090["wall_s"] <= 0):
        raise RuntimeError(f"h01_parent_5090.json validation failed: {h01_5090}")

    real_tnf_5090 = load_strict(os.path.join(rtx5090_dir, "real_tenerife_5090.json"))
    tnf_5090_by_id = {d["id"]: d for d in real_tnf_5090.get("decks", [])}
    mart_5090 = tnf_5090_by_id.get("2_TNF_MART_5_jonswap_nodissurf")
    mart_swg = mart_5090.get("swg_lines", []) if mart_5090 else []
    if (not mart_5090 or mart_5090.get("ok") is not True or mart_5090.get("exact_match") is not True or
            mart_5090.get("norm_end") is not True or mart_5090.get("rc") != 0 or
            not mart_swg or any(not str(ln).startswith("SWG: solve backend=cuda ") for ln in mart_swg) or
            not str(mart_5090.get("mat_sha256", "")).startswith(str(mart_5090.get("ref_sha256", "NONE")))):
        raise RuntimeError("real_tenerife_5090.json TNF-MART-5 child validation failed")

    # Derive EVERY GTX 1080 Ti metric directly from validated benchmarks.json (0 hardcoded literals!)
    bm_single = {r["id"]: r for r in bm["single_run"]}
    bm_batch = {r["id"]: r for r in bm["batched_throughput"]}
    bm_vram = {r["id"]: r for r in bm["vram_profiles"]}
    bm_gpus = bm["gpus"]

    vram_key_by_prof = {
        "FIX-WD-5": "fix_wd_5",
        "TNF-MART-5": "tnf_mart_5",
        "TNF-LASA-5": "tnf_lasa_5",
        "TNF-MEDA-10": "tnf_meda_10",
        "TNF-PORI-10": "tnf_pori_10",
    }
    tenerife5_rows = []
    for p in t5_5090["profiles"]:
        prof = p["profile"]
        serve_s = float(p["serve"]["solve_us"]) / 1e6
        ser_5090 = float(p["serial_wall_s"])
        swangpu_5090 = float(p["gpu_wall_s"])
        sm61_vram_b = int(bm_vram[vram_key_by_prof[prof]]["vram_bytes"])
        tenerife5_rows.append({
            "profile": prof,
            "points": int(p["points"]),
            "grid": f"{p['mx'] + 1}x{p['my'] + 1}",
            "vram_gb": round(float(p["vram_bytes"]) / 1e9, 3),
            "sm61_vram_gb": round(float(sm61_vram_b) / 1e9, 3),
            "sm120_host_serial_s": round(ser_5090, 3),
            "sm120_swangpu_s": round(swangpu_5090, 3),
            "sm120_swangpu_speedup": round(ser_5090 / swangpu_5090, 1),
            "sm120_serve_solve_s": round(serve_s, 3),
            "sm120_serve_speedup": round(ser_5090 / serve_s, 1),
            "swangpu_hotfile_bit_exact": True,
            "serve_solve_only": True,
        })

    p4_bm = bm_batch["p4_operational_12x"]
    if p4_info["device_bytes"] != int(bm_vram["p4_12x_op"]["vram_bytes"]):
        raise RuntimeError(f"P4 device_bytes mismatch vs benchmarks.json ({p4_info['device_bytes']} != {bm_vram['p4_12x_op']['vram_bytes']})")
    serial_p4_s = float(p4_bm["serial_equiv_s"])
    mpi16_p4_s = float(p4_bm["mpi16_ref_s"])
    sm61_p4_s = float(p4_bm["sm61_wall_s"])
    p4_wall_5090 = p4_info["wall_s"]

    fix_bm = bm_batch["inv_fix_b64"]
    mart_bm = bm_batch["inv_mart_b100"]
    fix_par_words = int(inv_fix_5090["parity"]["words_covered"])
    mart_par_words = int(inv_mart_5090["parity"]["words_covered"])

    gpu_gen_scaling = {
        "hardware": {
            "sm_61": {
                "name": bm_gpus["sm_61"]["name"],
                "arch": bm_gpus["sm_61"]["arch"],
                "vram_gb": float(bm_gpus["sm_61"]["vram_gb"]),
                "sms": int(bm_gpus["sm_61"]["sms"]),
                "status": "Release gpu-validated (strict FP, 0 bit diffs)",
            },
            "sm_120": {
                "name": bm_gpus["sm_120"]["name"],
                "arch": bm_gpus["sm_120"]["arch"],
                "vram_gb": float(bm_gpus["sm_120"]["vram_gb"]),
                "sms": int(bm_gpus["sm_120"]["sms"]),
                "status": "Pre-promotion validation build (strict FP, 0 bit diffs, 0 spills)",
                "audit_zero_spills": True,
                "audit_zero_ptx": True,
                "serve_sha256": p4_info["serve_sha256"],
                "val_swangpu_sha256": t5_5090["host_sha256"],
                "val_batch_tool_sha256": inv_fix_5090["tool_sha256"],
            },
        },
        "operational_12x": {
            "label": "Operational 12x Parent->Nest (24 MAT-5s)",
            "cases": int(p4_bm["cases"]),
            "serial_equiv_s": round(serial_p4_s, 2),
            "serial_equiv_note": "[I] 12x single-pair serial SWAN 41.51 baseline",
            "mpi16_ref_s": round(mpi16_p4_s, 1),
            "sm61_wall_s": round(sm61_p4_s, 3),
            "sm61_speedup_serial": round(serial_p4_s / sm61_p4_s, 1),
            "sm120_wall_s": round(p4_wall_5090, 3),
            "sm120_speedup_serial": round(serial_p4_s / p4_wall_5090, 1),
            "sm120_speedup_vs_sm61": round(sm61_p4_s / p4_wall_5090, 2),
            "sm120_breakdown_s": p4_info["breakdown_s"],
            "compared_words": p4_info["compared_words"],
            "mismatches": p4_info["mismatches"],
            "vram_gb": round(float(p4_info["device_bytes"]) / 1e9, 3),
            "sm61_vram_gb": round(float(bm_vram["p4_12x_op"]["vram_bytes"]) / 1e9, 3),
            "device_allocs": p4_info["device_allocs"],
        },
        "headline_comparisons": [
            {
                "id": "p4_12x_op",
                "label": "12x Parent->Nest (24 solves)",
                "category": "Operational Nesting [I]",
                "serial_s": round(serial_p4_s, 2),
                "sm61_s": round(sm61_p4_s, 3),
                "sm120_s": round(p4_wall_5090, 3),
                "sm61_speedup": round(serial_p4_s / sm61_p4_s, 1),
                "sm120_speedup": round(serial_p4_s / p4_wall_5090, 1),
                "gen_gain": round(sm61_p4_s / p4_wall_5090, 2),
            },
            {
                "id": "inv_mart_b100",
                "label": "Inverse TNF-MART-5 (B=100)",
                "category": "Inverse Workflow [I]",
                "serial_s": round(float(mart_bm["serial_equiv_s"]), 1),
                "sm61_s": round(float(mart_bm["sm61_wall_s"]), 3),
                "sm120_s": round(float(inv_mart_5090["wall_s"]), 3),
                "sm61_speedup": round(float(mart_bm["serial_equiv_s"]) / float(mart_bm["sm61_wall_s"]), 1),
                "sm120_speedup": round(float(mart_bm["serial_equiv_s"]) / float(inv_mart_5090["wall_s"]), 1),
                "gen_gain": round(float(mart_bm["sm61_wall_s"]) / float(inv_mart_5090["wall_s"]), 2),
            },
            {
                "id": "cp_b1",
                "label": "Canairy Parent (B=1 kernel)",
                "category": "Single-Run Kernel [M]",
                "serial_s": round(float(bm_single["canairy_parent"]["serial_s"]), 3),
                "sm61_s": round(float(bm_single["canairy_parent"]["sm61_s"]), 3),
                "sm120_s": round(float(bm_single["canairy_parent"]["sm120_s"]), 3),
                "sm61_speedup": round(float(bm_single["canairy_parent"]["sm61_speedup"]), 1),
                "sm120_speedup": round(float(bm_single["canairy_parent"]["sm120_speedup"]), 1),
                "gen_gain": round(float(bm_single["canairy_parent"]["sm61_s"]) / float(bm_single["canairy_parent"]["sm120_s"]), 2),
            },
            {
                "id": "cn_b1",
                "label": "Canairy Nest (B=1 kernel)",
                "category": "Single-Run Kernel [M]",
                "serial_s": round(float(bm_single["canairy_nest"]["serial_s"]), 3),
                "sm61_s": round(float(bm_single["canairy_nest"]["sm61_s"]), 3),
                "sm120_s": round(float(bm_single["canairy_nest"]["sm120_s"]), 3),
                "sm61_speedup": round(float(bm_single["canairy_nest"]["sm61_speedup"]), 1),
                "sm120_speedup": round(float(bm_single["canairy_nest"]["sm120_speedup"]), 1),
                "gen_gain": round(float(bm_single["canairy_nest"]["sm61_s"]) / float(bm_single["canairy_nest"]["sm120_s"]), 2),
            },
            {
                "id": "inv_fix_b64",
                "label": "Inverse FIX-WD-5 (B=64)",
                "category": "Inverse Workflow [I]",
                "serial_s": round(float(fix_bm["serial_equiv_s"]), 1),
                "sm61_s": round(float(fix_bm["sm61_wall_s"]), 3),
                "sm120_s": round(float(inv_fix_5090["wall_s"]), 3),
                "sm61_speedup": round(float(fix_bm["serial_equiv_s"]) / float(fix_bm["sm61_wall_s"]), 1),
                "sm120_speedup": round(float(fix_bm["serial_equiv_s"]) / float(inv_fix_5090["wall_s"]), 1),
                "gen_gain": round(float(fix_bm["sm61_wall_s"]) / float(inv_fix_5090["wall_s"]), 2),
            },
            {
                "id": "har_b1",
                "label": "Haringvliet01 (B=1, DIA)",
                "category": "Single-Run Kernel [M]",
                "serial_s": round(float(bm_single["haringvliet01"]["serial_s"]), 3),
                "sm61_s": round(float(bm_single["haringvliet01"]["sm61_s"]), 3),
                "sm120_s": round(float(bm_single["haringvliet01"]["sm120_s"]), 3),
                "sm61_speedup": round(float(bm_single["haringvliet01"]["sm61_speedup"]), 1),
                "sm120_speedup": round(float(bm_single["haringvliet01"]["sm120_speedup"]), 1),
                "gen_gain": round(float(bm_single["haringvliet01"]["sm61_s"]) / float(bm_single["haringvliet01"]["sm120_s"]), 2),
            },
            {
                "id": "real_tnf_mart",
                "label": "TNF-MART-5 (e2e swangpu)",
                "category": "Single-Run End-to-End",
                "serial_s": round(float(bm_single["tnf_mart_jonswap"]["serial_s"]), 2),
                "sm61_s": round(float(bm_single["tnf_mart_jonswap"]["sm61_s"]), 2),
                "sm120_s": round(float(mart_5090["wall_s"]), 2),
                "sm61_speedup": round(float(bm_single["tnf_mart_jonswap"]["sm61_speedup"]), 1),
                "sm120_speedup": round(float(bm_single["tnf_mart_jonswap"]["serial_s"]) / float(mart_5090["wall_s"]), 1),
                "gen_gain": round(float(bm_single["tnf_mart_jonswap"]["sm61_s"]) / float(mart_5090["wall_s"]), 2),
            },
            {
                "id": "real_h01_parent",
                "label": "Tenerife Parent h01 (e2e)",
                "category": "Single-Run End-to-End",
                "serial_s": round(float(bm_single["h01_parent"]["serial_s"]), 2),
                "sm61_s": round(float(bm_single["h01_parent"]["sm61_s"]), 2),
                "sm120_s": round(float(h01_5090["wall_s"]), 2),
                "sm61_speedup": round(float(bm_single["h01_parent"]["sm61_speedup"]), 1),
                "sm120_speedup": round(float(bm_single["h01_parent"]["serial_s"]) / float(h01_5090["wall_s"]), 1),
                "gen_gain": round(float(bm_single["h01_parent"]["sm61_s"]) / float(h01_5090["wall_s"]), 2),
            },
        ],
        "tenerife5_serve": tenerife5_rows,
    }

    # Derive EVERY kernel scaling point directly from benchmarks.json (0 hardcoded literals!)
    cp1 = bm_single["canairy_parent"]
    cp8 = bm_batch["cp_b8_distinct"]
    cp64 = bm_batch["cp_b64_nodia"]
    har1 = bm_single["haringvliet01"]
    har8 = bm_batch["har_b8_distinct"]

    inverse_scaling = {
        "kernel_scaling_points": [
            {"series": "Canairy Parent (48k, NoDia)", "gpu": "sm_61", "B": 1, "scope": "kernel_b1", "ms_per_case": round(float(cp1["sm61_s"]) * 1000.0, 1), "wall_s": round(float(cp1["sm61_s"]), 3), "speedup": round(float(cp1["sm61_speedup"]), 1), "ratio_tag": "M"},
            {"series": "Canairy Parent (48k, NoDia)", "gpu": "sm_61", "B": 8, "scope": "kernel_distinct_8", "ms_per_case": round(float(cp8["sm61_ms_per_case"]), 1), "wall_s": round(float(cp8["sm61_wall_s"]), 3), "speedup": round(float(cp8["sm61_speedup_serial"]), 1), "ratio_tag": "I"},
            {"series": "Canairy Parent (48k, NoDia)", "gpu": "sm_120", "B": 1, "scope": "kernel_b1", "ms_per_case": round(float(cp1["sm120_s"]) * 1000.0, 1), "wall_s": round(float(cp1["sm120_s"]), 3), "speedup": round(float(cp1["sm120_speedup"]), 1), "ratio_tag": "M"},
            {"series": "Canairy Parent (48k, NoDia)", "gpu": "sm_120", "B": 8, "scope": "kernel_distinct_8", "ms_per_case": round(float(cp8["sm120_ms_per_case"]), 1), "wall_s": round(float(cp8["sm120_wall_s"]), 3), "speedup": round(float(cp8["sm120_speedup_serial"]), 1), "ratio_tag": "I"},
            {"series": "Canairy Parent (48k, NoDia)", "gpu": "sm_120", "B": 64, "scope": "kernel_repeat_64", "ms_per_case": round(float(cp64["sm120_ms_per_case"]), 1), "wall_s": round(float(cp64["sm120_wall_s"]), 3), "speedup": round(float(cp64["sm120_speedup_serial"]), 1), "ratio_tag": "I"},
            {"series": "Haringvliet01 (5.2k, DIA)", "gpu": "sm_61", "B": 1, "scope": "kernel_b1", "ms_per_case": round(float(har1["sm61_s"]) * 1000.0, 1), "wall_s": round(float(har1["sm61_s"]), 3), "speedup": round(float(har1["sm61_speedup"]), 1), "ratio_tag": "M"},
            {"series": "Haringvliet01 (5.2k, DIA)", "gpu": "sm_61", "B": 8, "scope": "kernel_distinct_8", "ms_per_case": round(float(har8["sm61_ms_per_case"]), 1), "wall_s": round(float(har8["sm61_wall_s"]), 3), "speedup": round(float(har8["sm61_speedup_serial"]), 1), "ratio_tag": "I"},
            {"series": "Haringvliet01 (5.2k, DIA)", "gpu": "sm_120", "B": 1, "scope": "kernel_b1", "ms_per_case": round(float(har1["sm120_s"]) * 1000.0, 1), "wall_s": round(float(har1["sm120_s"]), 3), "speedup": round(float(har1["sm120_speedup"]), 1), "ratio_tag": "M"},
            {"series": "Haringvliet01 (5.2k, DIA)", "gpu": "sm_120", "B": 8, "scope": "kernel_distinct_8", "ms_per_case": round(float(har8["sm120_ms_per_case"]), 1), "wall_s": round(float(har8["sm120_wall_s"]), 3), "speedup": round(float(har8["sm120_speedup_serial"]), 1), "ratio_tag": "I"},
        ],
        "full_workflow_points": [
            {"id": "fix_b64_sm61", "label": "FIX-WD-5 B=64", "gpu": "sm_61", "B": int(fix_bm["cases"]), "wall_s": round(float(fix_bm["sm61_wall_s"]), 3), "speedup": round(float(fix_bm["serial_equiv_s"]) / float(fix_bm["sm61_wall_s"]), 1), "ratio_tag": "I"},
            {"id": "fix_b64_sm120", "label": "FIX-WD-5 B=64", "gpu": "sm_120", "B": int(inv_fix_5090["batch"]), "wall_s": round(float(inv_fix_5090["wall_s"]), 3), "speedup": round(float(fix_bm["serial_equiv_s"]) / float(inv_fix_5090["wall_s"]), 1), "ratio_tag": "I"},
            {"id": "mart_b100_sm61", "label": "TNF-MART-5 B=100", "gpu": "sm_61", "B": int(mart_bm["cases"]), "wall_s": round(float(mart_bm["sm61_wall_s"]), 3), "speedup": round(float(mart_bm["serial_equiv_s"]) / float(mart_bm["sm61_wall_s"]), 1), "ratio_tag": "I"},
            {"id": "mart_b100_sm120", "label": "TNF-MART-5 B=100", "gpu": "sm_120", "B": int(inv_mart_5090["batch"]), "wall_s": round(float(inv_mart_5090["wall_s"]), 3), "speedup": round(float(mart_bm["serial_equiv_s"]) / float(inv_mart_5090["wall_s"]), 1), "ratio_tag": "I"},
        ],
        "workflows": [
            {
                "id": "fix_b64",
                "label": "FIX-WD-5 (B=64 beds, 5.1k pts)",
                "cases": int(inv_fix_5090["batch"]),
                "serial_equiv_s": round(float(fix_bm["serial_equiv_s"]), 2),
                "sm61": {
                    "wall_s": round(float(fix_bm["sm61_wall_s"]), 3),
                    "cold_s": round(float(fix_bm["sm61_cold_s"]), 3),
                    "speedup_wall": round(float(fix_bm["serial_equiv_s"]) / float(fix_bm["sm61_wall_s"]), 1),
                },
                "sm120": {
                    "wall_s": round(float(inv_fix_5090["wall_s"]), 3),
                    "cold_s": round(float(inv_fix_5090["cold_s"]), 3),
                    "warm_s": round(float(inv_fix_5090["warm_s"]), 3),
                    "update_s": round(float(inv_fix_5090["update_s"]) + float(inv_fix_5090["update2_s"]), 3),
                    "roi_s": round(float(inv_fix_5090["roi_s"]), 3),
                    "finalist_s": round(float(inv_fix_5090["cold_finalist_s"]), 3),
                    "ms_per_case_it": round(float(inv_fix_5090["case_it_ms"]), 3),
                    "vram_delta_gb": round(float(inv_fix_5090["peak_vram_delta_bytes"]) / 1e9, 3),
                    "waves": int(inv_fix_5090["waves"]),
                    "speedup_wall": round(float(fix_bm["serial_equiv_s"]) / float(inv_fix_5090["wall_s"]), 1),
                    "speedup_cold_gpu": round(float(fix_bm["serial_equiv_s"]) / float(inv_fix_5090["cold_s"]), 1),
                },
                "parity_anchors": f"{int(inv_fix_5090['parity']['mismatches'])}/{int(inv_fix_5090['parity']['compared'])} ({fix_par_words / 1e6:.2f}M words)",
                "finalist_note": "base cold finalist bit-exact vs serial; 2/2 finalists warm==cold",
                "roi_fields": len(inv_fix_5090["roi_fields"]),
            },
            {
                "id": "mart_b100",
                "label": "TNF-MART-5 (B=100 beds, 45.5k pts)",
                "cases": int(inv_mart_5090["batch"]),
                "serial_equiv_s": round(float(mart_bm["serial_equiv_s"]), 1),
                "sm61": {
                    "wall_s": round(float(mart_bm["sm61_wall_s"]), 3),
                    "cold_s": round(float(mart_bm["sm61_cold_s"]), 3),
                    "speedup_wall": round(float(mart_bm["serial_equiv_s"]) / float(mart_bm["sm61_wall_s"]), 1),
                },
                "sm120": {
                    "wall_s": round(float(inv_mart_5090["wall_s"]), 3),
                    "cold_s": round(float(inv_mart_5090["cold_s"]), 3),
                    "warm_s": round(float(inv_mart_5090["warm_s"]), 3),
                    "update_s": round(float(inv_mart_5090["update_s"]) + float(inv_mart_5090["update2_s"]), 3),
                    "roi_s": round(float(inv_mart_5090["roi_s"]), 3),
                    "finalist_s": round(float(inv_mart_5090["cold_finalist_s"]), 3),
                    "ms_per_case_it": round(float(inv_mart_5090["case_it_ms"]), 3),
                    "vram_delta_gb": round(float(inv_mart_5090["peak_vram_delta_bytes"]) / 1e9, 3),
                    "waves": int(inv_mart_5090["waves"]),
                    "speedup_wall": round(float(mart_bm["serial_equiv_s"]) / float(inv_mart_5090["wall_s"]), 1),
                    "speedup_cold_gpu": round(float(mart_bm["serial_equiv_s"]) / float(inv_mart_5090["cold_s"]), 1),
                },
                "parity_anchors": f"{int(inv_mart_5090['parity']['mismatches'])}/{int(inv_mart_5090['parity']['compared'])} ({mart_par_words / 1e6:.2f}M words)",
                "finalist_note": "base cold finalist bit-exact vs serial; 2/2 finalists warm==cold",
                "roi_fields": len(inv_mart_5090["roi_fields"]),
            },
        ],
    }
    return gpu_gen_scaling, inverse_scaling


def _build_minimal_mat5(name, nrows, ncols, u32_vals):
    hdr = b"MATLAB 5.0 MAT-file".ljust(124, b" ") + struct.pack("<H", 0x0100) + b"IM"

    def tag(t, payload):
        pad = (8 - (len(payload) % 8)) % 8
        return struct.pack("<II", t, len(payload)) + payload + (b"\x00" * pad)

    sub = (
        tag(6, struct.pack("<II", 7, 0))
        + tag(5, struct.pack("<ii", nrows, ncols))
        + tag(1, name.encode("ascii"))
        + tag(7, struct.pack(f"<{len(u32_vals)}I", *u32_vals))
    )
    return hdr + tag(14, sub)


def _build_minimal_hotfile(ac2_u32_vals):
    def frec(payload):
        return struct.pack("<I", len(payload)) + payload + struct.pack("<I", len(payload))

    return b"".join([
        frec(b"SWAN 41.51".ljust(20)),
        frec(b"TEST".ljust(20)),
        frec(struct.pack("<i", 0)),
        frec(struct.pack("<i", 1)),
        frec(struct.pack("<iii", 1, 1, 1)),
        frec(struct.pack("<ff", 0.0, 0.0)),
        frec(struct.pack("<i", 1)),
        frec(struct.pack("<f", 0.1)),
        frec(struct.pack("<i", 1)),
        frec(struct.pack("<f", 0.0)),
        frec(struct.pack("<i", 2)),
        frec(struct.pack(f"<{len(ac2_u32_vals)}I", *ac2_u32_vals)),
    ])


def run_selftest():
    """Exercise all Pass-1 and Pass-2 A1/A2/A3/A6 negative and positive controls."""
    passed = 0

    def must_fail(label, fn):
        nonlocal passed
        try:
            fn()
        except Exception:
            passed += 1
            return
        raise AssertionError(f"[selftest] FAILED to reject negative control: {label}")

    td = tempfile.mkdtemp(prefix="swg_cv_selftest_")
    try:
        # A6: relative CLI path resolution survives chdir
        rel = os.path.join("scripts", "..", "scripts", "community_validation.py")
        orig_cwd = os.getcwd()
        os.chdir(REPO_ROOT)
        resolved = resolve_cli_path(rel)
        os.chdir(td)
        if not os.path.isfile(resolved):
            raise AssertionError("relative path resolution failed after chdir")
        os.chdir(orig_cwd)
        passed += 1

        def write_wit(name, print_lines, jsonl_objs, norm=True, err=""):
            d = os.path.join(td, name)
            os.makedirs(d, exist_ok=True)
            open(os.path.join(d, "PRINT"), "w", encoding="utf-8").write("\n".join(print_lines) + "\n")
            lines_out = []
            for obj in jsonl_objs:
                tmp_j = os.path.join(d, "_tmp_line.json")
                atomic_dump_json(obj, tmp_j, indent=None)
                lines_out.append(open(tmp_j, "r", encoding="utf-8").read().strip())
                os.remove(tmp_j)
            open(os.path.join(d, "swg_run.jsonl"), "w", encoding="utf-8").write("\n".join(lines_out) + "\n")
            if norm:
                open(os.path.join(d, "norm_end"), "w", encoding="utf-8").write("ok\n")
            if err:
                open(os.path.join(d, "Errfile"), "w", encoding="utf-8").write(err)
            return d

        bid = "3c553f464a10"
        hdr_ok = {"type": "run", "record_version": 1, "libswg": bid, "preset": "cuda", "fp_profile": "strict", "abi": 1}
        disp_ok = {
            "type": "dispatch", "n": 1, "backend": "cuda", "fallback": "none", "advance_status": 0,
            "gpu_admitted": True, "reason": "all 21 reachable feature rows are gpu-validated",
            "gate_rows": [{"id": "grid.type", "value": "regular", "status": "gpu-validated"}],
            "blockers": [], "test_hooks": [], "admission": "gpu-validated", "binary": "release",
            "fp_profile": "strict", "solve": {"iters": 4}, "error": None,
        }
        pline_ok = " SWG: solve backend=cuda reason=all 21 reachable feature rows are gpu-validated"

        # A1 positive + Pass-1 & Pass-2 negatives (including mismatched libswg build ID!)
        d_ok = write_wit("w_ok", [pline_ok], [hdr_ok, disp_ok])
        validate_run_witness(d_ok, 1, "cuda_release", expected_build_id=bid, shell_rc=0)
        passed += 1

        hdr_wrong_bid = copy.deepcopy(hdr_ok)
        hdr_wrong_bid["libswg"] = "91f64c989a1a"
        d_wrong_bid = write_wit("w_wrong_bid", [pline_ok], [hdr_wrong_bid, disp_ok])
        must_fail("mismatched_libswg_build_id", lambda: validate_run_witness(d_wrong_bid, 1, "cuda_release", expected_build_id=bid, shell_rc=0))
        must_fail("1_cuda_on_2step", lambda: validate_run_witness(d_ok, 2, "cuda_release", expected_build_id=bid, shell_rc=0))

        disp_fb2 = copy.deepcopy(disp_ok)
        disp_fb2.update({"n": 2, "backend": "fortran", "gpu_admitted": False, "advance_status": 1, "solve": None})
        d_mix = write_wit("w_mix", [pline_ok, " SWG: solve backend=fortran reason=all 21 reachable feature rows are gpu-validated"], [hdr_ok, disp_ok, disp_fb2])
        must_fail("mixed_cuda_fortran", lambda: validate_run_witness(d_mix, 2, "cuda_release", expected_build_id=bid, shell_rc=0))

        disp_smug = copy.deepcopy(disp_ok)
        disp_smug.update({"backend": "fortran", "gpu_admitted": False, "advance_status": 1, "reason": "backend=cuda smuggled", "solve": None})
        d_smug = write_wit("w_smug", [" SWG: solve backend=fortran reason=backend=cuda smuggled"], [hdr_ok, disp_smug])
        must_fail("smuggled_backend_in_reason", lambda: validate_run_witness(d_smug, 1, "cuda_release", expected_build_id=bid, shell_rc=0))

        disp_val = copy.deepcopy(disp_ok)
        disp_val.update({"binary": "validation", "admission": "gpu-implemented"})
        d_val = write_wit("w_val", [pline_ok], [hdr_ok, disp_val])
        must_fail("validation_hook_witness", lambda: validate_run_witness(d_val, 1, "cuda_release", expected_build_id=bid, shell_rc=0))

        disp_ref_ok = copy.deepcopy(disp_ok)
        disp_ref_ok.update({"backend": "fortran", "gpu_admitted": False, "advance_status": -4, "reason": "spherical", "error": "no gpu-validated path and fallback=none: spherical", "solve": None})
        d_ref_ok = write_wit("w_ref_ok", [" SWG: solve backend=none reason=no gpu-validated path and fallback=none: spherical"], [hdr_ok, disp_ref_ok], norm=False)
        validate_run_witness(d_ref_ok, 1, "refuse", expected_build_id=bid, expected_reason_substr="spherical", shell_rc=0)
        passed += 1

        disp_badref = copy.deepcopy(disp_ref_ok)
        disp_badref.update({"advance_status": -2})
        d_badref = write_wit("w_badref", [" SWG: solve backend=none reason=no gpu-validated path and fallback=none: spherical"], [hdr_ok, disp_badref], norm=False)
        must_fail("refuse_wrong_status", lambda: validate_run_witness(d_badref, 1, "refuse", expected_build_id=bid, expected_reason_substr="spherical", shell_rc=0))

        disp_fb_ok = copy.deepcopy(disp_ok)
        disp_fb_ok.update({"backend": "fortran", "fallback": "cpu", "gpu_admitted": False, "advance_status": 1, "reason": "spherical", "error": None, "solve": None})
        d_fb_ok = write_wit("w_fb_ok", [" SWG: solve backend=fortran reason=spherical"], [hdr_ok, disp_fb_ok], norm=True)
        validate_run_witness(d_fb_ok, 1, "fallback_cpu", expected_build_id=bid, expected_reason_substr="spherical", shell_rc=0)
        passed += 1

        disp_badfb = copy.deepcopy(disp_fb_ok)
        disp_badfb.update({"advance_status": 0})
        d_badfb = write_wit("w_badfb", [" SWG: solve backend=fortran reason=spherical"], [hdr_ok, disp_badfb], norm=True)
        must_fail("fallback_wrong_status", lambda: validate_run_witness(d_badfb, 1, "fallback_cpu", expected_build_id=bid, expected_reason_substr="spherical", shell_rc=0))

        # A2 negatives
        m_good = _build_minimal_mat5("Hsig", 1, 2, [0x3F800000, FILL_SENTINEL])
        m_flip = _build_minimal_mat5("Hsig", 1, 2, [0x3F800001, FILL_SENTINEL])
        m_qnan = _build_minimal_mat5("Hsig", 1, 2, [0x7FC00000, 0x3F800000])
        h_good = _build_minimal_hotfile([0x3F800000])
        h_nan = _build_minimal_hotfile([0x7FC00000])

        s_dir, g_dir = os.path.join(td, "cmp_s"), os.path.join(td, "cmp_g")
        os.makedirs(s_dir); os.makedirs(g_dir)
        open(os.path.join(s_dir, "swg_final.hot"), "wb").write(h_good)
        open(os.path.join(g_dir, "swg_final.hot"), "wb").write(h_good)
        fake_spec = {"id": "t", "case": "t", "deck": "INPUT.swn", "title": "t", "short_label": "t", "category": "t", "grid_label": "t", "physics": "t", "extract_2d": None}
        fake_wit = {"print_line": pline_ok, "dispatches": 1, "expected_dispatches": 1, "all_cuda_release": True, "libswg": bid}
        must_fail("missing_required_mat", lambda: compare_run_dirs(fake_spec, s_dir, g_dir, set(), set(), {"swg_final.hot": None, "a.mat": None}, 1.0, 0.5, fake_wit))

        open(os.path.join(s_dir, "a.mat"), "wb").write(m_good)
        open(os.path.join(g_dir, "a.mat"), "wb").write(m_flip)
        must_fail("mat_1bit_diff", lambda: compare_run_dirs(fake_spec, s_dir, g_dir, set(), set(), {"swg_final.hot": None, "a.mat": None}, 1.0, 0.5, fake_wit))

        open(os.path.join(s_dir, "a.mat"), "wb").write(m_qnan)
        open(os.path.join(g_dir, "a.mat"), "wb").write(m_qnan)
        must_fail("mat_equal_qnan", lambda: compare_run_dirs(fake_spec, s_dir, g_dir, set(), set(), {"swg_final.hot": None, "a.mat": None}, 1.0, 0.5, fake_wit))

        p_empty = os.path.join(td, "empty.hot"); open(p_empty, "wb").write(b"")
        must_fail("empty_hotfile", lambda: parse_swan_hotfile(p_empty))
        p_hnan = os.path.join(td, "nan.hot"); open(p_hnan, "wb").write(h_nan)
        must_fail("nan_hotfile", lambda: parse_swan_hotfile(p_hnan))

        p_hgood = os.path.join(td, "good.hot"); open(p_hgood, "wb").write(h_good)
        if parse_swan_hotfile(p_hgood)["ac2_floats"] != 1:
            raise AssertionError("hotfile AC2 count mismatch")
        passed += 1

        # A3 Pass-2 negatives: P4 load.ok=false, P4 wall_s=99>15, Tenerife serve.load_ok=false & bad host_sha256, inverse equals_serial=false
        base_p4_gate = {
            "verdict": "PASS", "batch": 12, "target_s": 15.0, "wall_s": 3.535,
            "load": {"ok": True, "batch": 12},
            "checks": [
                {"name": "p4.outputs_24_bit_exact_vs_serial", "pass": True, "compared": 12886560, "mismatches": 0,
                 "per_output": [{"mismatches": 0, "warm_eq_timed": True} for _ in range(24)]},
                {"name": "p4.warm_eq_timed_all_24", "pass": True},
                {"name": "p4.distinct_12_parent_12_nest", "pass": True},
                {"name": "p4.no_device_alloc_in_runs", "pass": True, "device_allocs": [13, 13, 13]},
                {"name": "p4.server_errors_0", "pass": True},
                {"name": "p4.wall_measured", "pass": True, "wall_s": 3.535,
                 "server_timing_us": {"parent_solve": 991000, "parent_post": 637000, "nest_solve": 1287000, "nest_post": 610000, "write": 10000, "wall": 3535000}},
                {"name": "p4.wall_le_target", "pass": True, "wall_s": 3.535, "target_s": 15.0},
                {"name": "release_negative.prod_refuses_load_p4", "pass": True},
            ],
        }
        base_p4_raw = {
            "ok": True, "serve_rc": 0,
            "load": {"ok": True, "parent": {"arena_bytes": 3189531112}, "nest": {"arena_bytes": 3291711056}},
            "hello": {"ok": True, "device": "NVIDIA GeForce RTX 5090", "cc": "120", "oracle_exe_sha256": ORACLE_EXE_SHA256},
            "serve_sha256": RTX5090_BUNDLE_PINS["val_serve_sha256"],
            "release_negative_prod": {"load": {"ok": False}},
            "runs": [
                {"tag": "warm", "wall_s": 3.54, "reply": {"ok": True}},
                {"tag": "timed", "wall_s": 3.535, "reply": {"ok": True}},
            ],
            "stats_loaded": {"ok": True, "errors": 0, "device_allocs": 13, "device_bytes": 6923037480},
            "stats_after_warm": {"ok": True, "errors": 0, "device_allocs": 13, "device_bytes": 6923037480},
            "stats_after_timed": {"ok": True, "errors": 0, "device_allocs": 13, "device_bytes": 6923037480},
        }
        _validate_p4_op_receipts(base_p4_gate, base_p4_raw)
        passed += 1

        p4_bad_load = copy.deepcopy(base_p4_gate); p4_bad_load["load"]["ok"] = False
        must_fail("p4_load_ok_false", lambda: _validate_p4_op_receipts(p4_bad_load, base_p4_raw))

        p4_bad_wall = copy.deepcopy(base_p4_gate); p4_bad_wall["wall_s"] = 99.0
        must_fail("p4_wall_99_gt_15", lambda: _validate_p4_op_receipts(p4_bad_wall, base_p4_raw))

        p4_bad_raw_wall = copy.deepcopy(base_p4_raw); p4_bad_raw_wall["runs"][1]["wall_s"] = 9.0
        must_fail("p4_raw_timed_wall_mismatch", lambda: _validate_p4_op_receipts(base_p4_gate, p4_bad_raw_wall))

        p4_bad_reply = copy.deepcopy(base_p4_raw); p4_bad_reply["runs"][1]["reply"]["ok"] = False
        must_fail("p4_raw_timed_reply_ok_false", lambda: _validate_p4_op_receipts(base_p4_gate, p4_bad_reply))

        p4_bad_stm = copy.deepcopy(base_p4_raw); p4_bad_stm["stats_after_timed"]["ok"] = False
        must_fail("p4_raw_stats_after_timed_ok_false", lambda: _validate_p4_op_receipts(base_p4_gate, p4_bad_stm))

        p4_dbl_bytes = copy.deepcopy(base_p4_raw); p4_dbl_bytes["stats_after_timed"]["device_bytes"] *= 2
        must_fail("p4_raw_doubled_timed_device_bytes", lambda: _validate_p4_op_receipts(base_p4_gate, p4_dbl_bytes))

        base_t5 = {
            "verdict": "PASS", "budget_bytes": 7200000000,
            "host_sha256": RTX5090_BUNDLE_PINS["val_swangpu_sha256"],
            "serve_sha256": RTX5090_BUNDLE_PINS["val_serve_sha256"],
            "profiles": [{
                "profile": f"P{i}", "pass": True, "admission_ok": True, "cap_rc": 0, "gpu_rc": 0, "serial_rc": 0,
                "parity_hotfile_bit_exact": True, "hot_sha256_gpu": "a" * 64, "hot_sha256_serial": "a" * 64,
                "serve_solve_ok": True, "vram_le_budget": True, "vram_bytes": 51935560,
                "serve": {"load_ok": True, "solve_ok": True, "rc": 0, "error": None, "solve_us": 100000, "arena_bytes": 51935304, "device_bytes": 51935560},
            } for i in range(5)],
        }
        _validate_tenerife5_receipt(base_t5, RTX5090_BUNDLE_PINS["val_serve_sha256"])
        passed += 1

        t5_bad_load = copy.deepcopy(base_t5); t5_bad_load["profiles"][0]["serve"]["load_ok"] = False
        must_fail("t5_serve_load_ok_false", lambda: _validate_tenerife5_receipt(t5_bad_load, RTX5090_BUNDLE_PINS["val_serve_sha256"]))

        t5_bad_host = copy.deepcopy(base_t5); t5_bad_host["host_sha256"] = "0" * 64
        must_fail("t5_changed_host_sha256", lambda: _validate_tenerife5_receipt(t5_bad_host, RTX5090_BUNDLE_PINS["val_serve_sha256"]))

        base_inv = {
            "schema": "swg-cp2-p4-result/1", "pass": True, "fails": [], "profile": "FIX-WD-5", "batch": 64,
            "serial_exe_sha256": ORACLE_EXE_SHA256,
            "tool_sha256": RTX5090_BUNDLE_PINS["val_batch_tool_sha256"],
            "manifest_sha256": RTX5090_BUNDLE_PINS["inv_manifest_sha256"],
            "fp_profile": "strict", "tool_rc": 0, "distinct_ac2": 64, "variants_ok": 64,
            "parity": {"compared": 30, "mismatches": 0, "anchors": {"base": {"compared": 15, "mismatches": 0, "roi_digest_equal": True}, "vb": {"compared": 15, "mismatches": 0, "roi_digest_equal": True}}},
            "cold_finalist_identical": True,
            "finalists": [{"equals_variant": 1, "factor": 0.859375, "icond": 0, "identical": True}, {"equals_serial": "base (via variant 0)", "equals_variant": 0, "factor": 1.0, "icond": 0, "identical": True}],
            "release_negative": {"refused": True, "tool_sha256": RTX5090_BUNDLE_PINS["rel_batch_tool_sha256"]},
            "wall_s": 5.79, "cold_s": 2.15, "warm_s": 0.76, "update_s": 0.02, "update2_s": 0.02,
            "roi_s": 0.003, "cold_finalist_s": 0.25, "case_it_ms": 2.8,
        }
        _validate_inverse_receipt(base_inv, "FIX-WD-5", 64)
        passed += 1

        inv_bad_par = copy.deepcopy(base_inv); inv_bad_par["parity"]["mismatches"] = 1
        must_fail("inv_parity_mismatch", lambda: _validate_inverse_receipt(inv_bad_par, "FIX-WD-5", 64))

        inv_bad_fin = copy.deepcopy(base_inv); inv_bad_fin["finalists"][1]["equals_serial"] = False
        must_fail("inv_equals_serial_false", lambda: _validate_inverse_receipt(inv_bad_fin, "FIX-WD-5", 64))

        inv_bogus_fin = copy.deepcopy(base_inv); inv_bogus_fin["finalists"][1]["equals_serial"] = "no serial comparison performed"
        must_fail("inv_equals_serial_bogus_string", lambda: _validate_inverse_receipt(inv_bogus_fin, "FIX-WD-5", 64))

        print(f"[community_val --selftest] PASS ({passed} checks passed, all Pass-1/2/3 A1/A2/A3/A6 negatives rejected)")
    finally:
        shutil.rmtree(td, ignore_errors=True)
    return 0


def main():
    ap = argparse.ArgumentParser(description="Run live SWAN 41.51 community validation suite and write JSON.")
    ap.add_argument("--selftest", action="store_true", help="Run built-in A1/A2/A3/A6 negative/positive self-tests")
    ap.add_argument("--oracle", default="", help="Path to pinned serial SWAN 41.51 swan.exe")
    ap.add_argument("--swangpu", default="", help="Path to release host/swangpu binary")
    ap.add_argument("--expected-build-id", default="", help="Override expected SWG_BUILD_ID (default: git rev-parse --short=12 HEAD)")
    ap.add_argument("--data-root", default=os.environ.get("SWG_DATA", ""), help="SWG_DATA root containing cases/")
    ap.add_argument("--rtx5090-dir", default="", help="Directory with verified [M] sm_120 pre-promotion receipts")
    ap.add_argument("--benchmarks-json", default=os.path.join(REPO_ROOT, "docs", "site", "data", "benchmarks.json"))
    ap.add_argument("--out", default=os.path.join(REPO_ROOT, "docs", "site", "data", "community_validation.json"))
    ap.add_argument("--work-dir", default="", help="Scratch working directory")
    ap.add_argument("--gpu-label", default="community-val-charts", help="Label passed to scripts/gpu_run.sh")
    ap.add_argument("--cpus", default=os.environ.get("SWG_CPUS", "0,1"), help="CPU affinity mask")
    ap.add_argument("--gpu-worker-meta", default="", help="Internal: run staged GPU batch inside held GPU lock")
    args = ap.parse_args()

    if args.selftest:
        return run_selftest()

    swangpu_abs = resolve_cli_path(args.swangpu)
    if not swangpu_abs:
        sys.exit("[community_val] --swangpu is required")

    if args.gpu_worker_meta:
        return run_gpu_batch_worker(swangpu_abs, args.cpus, resolve_cli_path(args.gpu_worker_meta))

    oracle_default = os.path.join(os.environ.get("SWG_ROOT_MAIN", REPO_ROOT), "oracle", "build", "serial", "swan.exe")
    oracle_abs = resolve_cli_path(args.oracle) if args.oracle else os.path.abspath(oracle_default)
    data_root_abs = resolve_cli_path(args.data_root)
    rtx5090_abs = resolve_cli_path(args.rtx5090_dir)
    benchmarks_abs = resolve_cli_path(args.benchmarks_json)
    out_abs = resolve_cli_path(args.out)

    if not os.path.isfile(oracle_abs):
        sys.exit(f"[community_val] missing pinned serial oracle: {oracle_abs}")
    actual_oracle_sha = sha256_file(oracle_abs)
    if actual_oracle_sha != ORACLE_EXE_SHA256:
        sys.exit(f"[community_val] oracle SHA-256 mismatch: got {actual_oracle_sha}")

    git_commit = subprocess.check_output(["git", "-C", REPO_ROOT, "rev-parse", "HEAD"], text=True).strip()
    expected_build_id = args.expected_build_id.strip() or git_commit[:12]
    rel_bin = inspect_release_binary(swangpu_abs, expected_build_id)

    if not data_root_abs or not os.path.isdir(data_root_abs):
        sys.exit("[community_val] --data-root or $SWG_DATA required")
    if not rtx5090_abs or not os.path.isdir(rtx5090_abs):
        sys.exit("[community_val] --rtx5090-dir required")
    gpu_run_sh = os.path.abspath(os.path.join(REPO_ROOT, "scripts", "gpu_run.sh"))
    validated_rows = count_validated_feature_rows()

    own_work = False
    work_root = resolve_cli_path(args.work_dir) if args.work_dir else ""
    if not work_root:
        work_root = tempfile.mkdtemp(prefix="swg_comm_val_")
        own_work = True
    else:
        os.makedirs(work_root, exist_ok=True)

    try:
        print(f"[community_val] Phase 1: running {len(COMMUNITY_DECKS)} pinned serial SWAN 41.51 decks + 1 fail-closed control ...", flush=True)
        staged_meta = []
        serial_walls = {}
        expected_by_id = {}
        for spec in COMMUNITY_DECKS:
            ser_dir = os.path.join(work_root, spec["id"] + "_serial")
            gpu_dir = os.path.join(work_root, spec["id"] + "_gpu")
            st_s, tmo, exp_outs = stage_case(spec, ser_dir, data_root_abs)
            st_g, _, _ = stage_case(spec, gpu_dir, data_root_abs)
            sw = run_serial(oracle_abs, ser_dir, args.cpus, tmo)
            serial_walls[spec["id"]] = sw
            expected_by_id[spec["id"]] = exp_outs
            staged_meta.append({
                "id": spec["id"],
                "ser_dir": ser_dir,
                "gpu_dir": gpu_dir,
                "staged_s": sorted(st_s),
                "staged_g": sorted(st_g),
                "timeout_s": tmo,
                "expected_solves": spec["expected_solves"],
            })
            print(f"  [serial] {spec['id']:20s} wall={sw:6.3f}s", flush=True)

        fc_ser = os.path.join(work_root, "fc_m1b_spherical_serial")
        fc_ref = os.path.join(work_root, "fc_m1b_spherical_refuse")
        fc_fb = os.path.join(work_root, "fc_m1b_spherical_fallback")
        fc_st_s, fc_tmo, fc_exp_outs = stage_case(FAIL_CLOSED_SPEC, fc_ser, data_root_abs)
        fc_st_ref, _, _ = stage_case(FAIL_CLOSED_SPEC, fc_ref, data_root_abs)
        fc_st_fb, _, _ = stage_case(FAIL_CLOSED_SPEC, fc_fb, data_root_abs)
        fc_ser_wall = run_serial(oracle_abs, fc_ser, args.cpus, fc_tmo)
        print(f"  [serial] {'m1b_spherical (FC)':20s} wall={fc_ser_wall:6.3f}s", flush=True)

        meta_path = os.path.join(work_root, "gpu_batch_meta.json")
        gpu_out_path = os.path.join(work_root, "gpu_batch_out.json")
        atomic_dump_json({
            "expected_build_id": expected_build_id,
            "prelaunch_swangpu_sha256": rel_bin["swangpu_sha256"],
            "prelaunch_dso_sha256": rel_bin["dso_sha256"],
            "decks": staged_meta,
            "fail_closed": {
                "refuse_dir": fc_ref,
                "fallback_dir": fc_fb,
                "timeout_s": fc_tmo,
                "expected_solves": FAIL_CLOSED_SPEC["expected_solves"],
                "expected_reason_substr": FAIL_CLOSED_SPEC["expected_reason_substr"],
            },
            "gpu_out_path": gpu_out_path,
        }, meta_path, indent=2)

        print(f"[community_val] Phase 2: acquiring GPU lock once (bound libswg={expected_build_id}, dso={rel_bin['dso_sha256'][:12]}...) ...", flush=True)
        gpu_cmd = [
            gpu_run_sh, "--label", args.gpu_label, "--timeout", "900", "--",
            sys.executable, "-I", os.path.abspath(__file__),
            "--swangpu", swangpu_abs,
            "--cpus", args.cpus,
            "--gpu-worker-meta", meta_path,
        ]
        gres = subprocess.run(gpu_cmd, check=False)
        if gres.returncode != 0:
            sys.exit(f"[community_val] GPU batch worker failed (rc={gres.returncode})")
        gpu_out = load_strict(gpu_out_path)
        dev_info = gpu_out["device"]
        rt_bin = gpu_out["runtime_bin"]

        print("[community_val] Phase 3: verifying dual witnesses, exact output census, finite payloads & 2D snapshots ...", flush=True)
        results = []
        spatial_2d = {}
        meta_by_id = {m["id"]: m for m in staged_meta}
        for spec in COMMUNITY_DECKS:
            m = meta_by_id[spec["id"]]
            ginfo = gpu_out["decks"][spec["id"]]
            if ginfo["witness"]["libswg"] != expected_build_id:
                raise RuntimeError(f"{spec['id']}: witness libswg mismatch")
            rec, snap = compare_run_dirs(
                spec, m["ser_dir"], m["gpu_dir"], set(m["staged_s"]), set(m["staged_g"]),
                expected_by_id[spec["id"]], serial_walls[spec["id"]], float(ginfo["wall_s"]), ginfo["witness"],
            )
            results.append(rec)
            if snap is not None:
                spatial_2d[snap["id"]] = snap
            shutil.rmtree(m["ser_dir"], ignore_errors=True)
            shutil.rmtree(m["gpu_dir"], ignore_errors=True)
            print(
                f"  PASS {rec['id']:20s} serial={rec['serial_wall_s']:6.2f}s  gpu={rec['gpu_wall_s']:5.2f}s  "
                f"({rec['speedup']:5.1f}x)  files={rec['files_byte_identical']}/{rec['files_compared']}  "
                f"ac2={rec['ac2_floats_compared']:,d}  mat={rec['mat_floats_compared']:,d}  "
                f"tab={rec['tab_values_compared']}  diffs=0",
                flush=True,
            )

        w_refuse = gpu_out["fail_closed"]["refuse"]
        w_fb = gpu_out["fail_closed"]["fallback"]
        if w_refuse["libswg"] != expected_build_id or w_fb["libswg"] != expected_build_id:
            raise RuntimeError("fail-closed control libswg build ID mismatch")
        ref_scored = sorted(f for f in os.listdir(fc_ref) if f not in fc_st_ref and f not in VOLATILE_FILES and os.path.isfile(os.path.join(fc_ref, f)))
        if ref_scored:
            raise RuntimeError(f"fail-closed refuse control wrote scored outputs: {ref_scored}")
        fc_ser_outs = sorted(f for f in os.listdir(fc_ser) if f not in fc_st_s and f not in VOLATILE_FILES and os.path.isfile(os.path.join(fc_ser, f)))
        fc_fb_outs = sorted(f for f in os.listdir(fc_fb) if f not in fc_st_fb and f not in VOLATILE_FILES and os.path.isfile(os.path.join(fc_fb, f)))
        fc_req = sorted(fc_exp_outs.keys())
        if fc_ser_outs != fc_req or fc_fb_outs != fc_req:
            raise RuntimeError(f"fail-closed fallback output census mismatch: ser={fc_ser_outs} fb={fc_fb_outs} req={fc_req}")
        for fn in fc_req:
            hs = sha256_file(os.path.join(fc_ser, fn))
            hf = sha256_file(os.path.join(fc_fb, fn))
            if hs != hf or (fc_exp_outs.get(fn) and hs != fc_exp_outs[fn]):
                raise RuntimeError(f"fail-closed fallback {fn} hash mismatch")
            if fn.endswith(".hot"):
                parse_swan_hotfile(os.path.join(fc_fb, fn))
            elif fn.endswith(".mat"):
                ms = parse_mat5(os.path.join(fc_ser, fn))
                mf = parse_mat5(os.path.join(fc_fb, fn))
                for vn in ms:
                    if ms[vn]["dtype"] in ("f4", "f8"):
                        summarize_field_vals(vn, ms[vn]["u32"], ms[vn]["f32"], mf[vn]["u32"], mf[vn]["f32"], dtype=ms[vn]["dtype"])

        fail_closed_record = {
            "id": FAIL_CLOSED_SPEC["id"],
            "title": FAIL_CLOSED_SPEC["title"],
            "libswg_refuse": w_refuse["libswg"],
            "libswg_fallback": w_fb["libswg"],
            "fallback_none_refused": True,
            "advance_status_refuse": w_refuse["advance_statuses"][0],
            "shell_rc_refuse": w_refuse["shell_rc"],
            "refuse_scored_outputs": 0,
            "refusal_diagnostic": w_refuse["print_line"],
            "fallback_cpu_passed": True,
            "advance_status_fallback": w_fb["advance_statuses"][0],
            "fallback_backend": w_fb["backends"][0],
            "fallback_cpu_files_exact": len(fc_req),
            "fallback_cpu_files_total": len(fc_req),
            "fallback_cpu_files_byte_identical": f"{len(fc_req)}/{len(fc_req)}",
        }
        shutil.rmtree(fc_ser, ignore_errors=True)
        shutil.rmtree(fc_ref, ignore_errors=True)
        shutil.rmtree(fc_fb, ignore_errors=True)
        for p in (meta_path, gpu_out_path):
            if os.path.exists(p):
                os.remove(p)
        print(f"  PASS fail-closed control (m1b_spherical): libswg={expected_build_id} advance_status=-4 (0 scored outputs); fallback advance_status=1 ({len(fc_req)}/{len(fc_req)} exact)", flush=True)

        gpu_gen, inv_scaling = load_gpu_generation_and_inverse_data(benchmarks_abs, rtx5090_abs)

        total_files = sum(r["files_compared"] for r in results)
        total_byte_id = sum(r["files_byte_identical"] for r in results)
        total_ac2 = sum(r["ac2_floats_compared"] for r in results)
        total_mat = sum(r["mat_floats_compared"] for r in results)
        total_floats = total_ac2 + total_mat
        total_tab = sum(r["tab_values_compared"] for r in results)
        total_diffs = sum(r["total_bit_diffs"] for r in results)
        total_ser_s = round(sum(r["serial_wall_s"] for r in results), 3)
        total_gpu_s = round(sum(r["gpu_wall_s"] for r in results), 3)
        if not is_exact_int(total_diffs) or total_diffs != 0 or total_files != total_byte_id:
            sys.exit("[community_val] FAIL: parity mismatch detected")

        doc = {
            "schema": "swg-community-validation/1",
            "generated_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "repo_commit": git_commit,
            "validated_feature_rows": validated_rows,
            "swan_reference": {
                "version": "41.51",
                "tarball_sha256": ORACLE_TARBALL_SHA256,
                "serial_exe_sha256": actual_oracle_sha,
                "build_flags": "gfortran -O (serial, no FMA)",
            },
            "gpu_release_run": {
                "gpu_name": dev_info["gpu_name"],
                "cuda_arch": dev_info["cuda_arch"],
                "swangpu_sha256": rt_bin["swangpu_sha256"],
                "dso_name": rt_bin["dso_name"],
                "dso_sha256": rt_bin["dso_sha256"],
                "libswg_build_id": expected_build_id,
                "backend": "cuda",
                "fallback": "none",
                "admit_mode": "release_validated_only",
            },
            "summary": {
                "decks_total": len(results),
                "decks_passed": len(results),
                "dispatches_total": sum(r["witness"]["dispatches"] for r in results),
                "files_compared": total_files,
                "files_byte_identical": total_byte_id,
                "ac2_floats_compared": total_ac2,
                "mat_floats_compared": total_mat,
                "total_floats_compared": total_floats,
                "tab_values_compared": total_tab,
                "total_bit_diffs": total_diffs,
                "max_abs_diff_all": 0.0,
                "serial_wall_sum_s": total_ser_s,
                "gpu_wall_sum_s": total_gpu_s,
            },
            "testbank_cases": results,
            "fail_closed_control": fail_closed_record,
            "spatial_fields_2d": spatial_2d,
            "gpu_generation_scaling": gpu_gen,
            "inverse_bathymetry_scaling": inv_scaling,
        }
        atomic_dump_json(doc, out_abs, indent=2)
        out_kb = os.path.getsize(out_abs) / 1024.0
        print(
            f"[community_val] PASS: libswg={expected_build_id} {len(results)}/{len(results)} CUDA decks ({doc['summary']['dispatches_total']} dispatches) + 1 fail-closed control, "
            f"{total_byte_id}/{total_files} byte-identical files, "
            f"{total_ac2:,d} AC2 + {total_mat:,d} MAT = {total_floats:,d} float32 words (+{total_tab:,d} table values), "
            f"0 bit diffs, wall sum serial={total_ser_s:.3f}s gpu={total_gpu_s:.3f}s -> {out_abs} ({out_kb:.1f} KiB)"
        )
    finally:
        if own_work:
            shutil.rmtree(work_root, ignore_errors=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
