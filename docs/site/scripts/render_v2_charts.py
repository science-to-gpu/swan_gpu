#!/usr/bin/env python3
"""Render the hero chart + 4 publication-grade vector SVG + high-DPI PNG community validation charts.

Hero (title) chart: peak VRAM-saturated batch parallelism [M] from docs/site/data/benchmarks.json "hero_vram",
which only --ingest-hero <tools/bench_hero_vram.py receipt> may write (strict, passing receipts; both sm_61 and
sm_120 are measured [M], and any unmeasured card stays pending [U] until a passing receipt is ingested).

Reads strictly verified measured [M] data from docs/site/data/community_validation.json
using tests.lib.swg_evidence.load_strict (standard library only, works under `python3 -I`).
Reconciles every summary, case, file, witness, fail-closed control, and decoded 2D raw
float32 byte buffer BEFORE rendering, and performs full chunk/CRC/zlib/IEND integrity
validation on every output PNG.
"""
import argparse
import base64
import copy
import hashlib
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
import zlib
from xml.sax.saxutils import escape

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
SITE_DIR = os.path.dirname(SCRIPT_DIR)
REPO_ROOT = os.path.dirname(os.path.dirname(SITE_DIR))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from tests.lib.swg_evidence import is_exact_bool, is_exact_int, is_exact_num, load_strict  # noqa: E402

DATA_PATH = os.path.join(SITE_DIR, "data", "community_validation.json")
OUT_DIR = os.path.join(SITE_DIR, "assets", "charts")
HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
HEX40_RE = re.compile(r"^[0-9a-f]{40}$")
HEX12_RE = re.compile(r"^[0-9a-f]{12}$")

EXPECTED_CASE_FILES = {
    "haringvliet01": frozenset(("f31har01.mat", "f31har01.spc", "f31har01.tab", "f31har01.tbl", "f31har01.vts", "swg_final.hot")),
    "refrac": frozenset(("a11ref01.spc", "a11ref01.tab", "a11ref01.tbl", "swg_final.hot")),
    "m1a_nonstat2": frozenset(("f31har01.mat", "f31har01.spc", "f31har01.tab", "f31har01.tbl", "f31har01.vts", "m1a_steps.tab", "swg_final.hot")),
    "m3_ibot2_sph_varfr": frozenset(("m3_ibot2_sph_varfr.mat", "m3_ibot2_sph_varfr.spc", "m3_ibot2_sph_varfr.tab", "swg_final.hot")),
    "m1b_nl_triad": frozenset(("m1b_nl_triad.mat", "m1b_nl_triad.spc", "m1b_nl_triad.tab", "swg_final.hot")),
    "m1b_nl_triad_lta": frozenset(("m1b_nl_triad_lta.mat", "m1b_nl_triad_lta.spc", "m1b_nl_triad_lta.tab", "swg_final.hot")),
    "m1b_wind_cap": frozenset(("m1b_wind_cap.mat", "m1b_wind_cap.spc", "m1b_wind_cap.tab", "swg_final.hot")),
    "m1b_sbot": frozenset(("m1b_sbot.mat", "m1b_sbot.spc", "m1b_sbot.tab", "swg_final.hot")),
    "m1b_surf": frozenset(("m1b_surf.mat", "m1b_surf.spc", "m1b_surf.tab", "swg_final.hot")),
    "m3_ladds_jonswap": frozenset(("m3_ladds.mat", "swg_final.hot")),
    "m3_ladds_collins": frozenset(("m3_ladds.mat", "swg_final.hot")),
    "m3_ladds_madsen": frozenset(("m3_ladds.mat", "swg_final.hot")),
    "canairy_parent": frozenset(("nestbnd_20260320_06", "parent_20260320_06.mat", "swg_final.hot")),
    "canairy_nest": frozenset(("nest_20260320_06.mat", "swg_final.hot")),
}
EXPECTED_CASE_ORDER = tuple(EXPECTED_CASE_FILES.keys())
EXPECTED_SNAPSHOT_MATS = {
    "haringvliet01": "f31har01.mat",
    "canairy_nest": "nest_20260320_06.mat",
    "m3_ladds_jonswap": "m3_ladds.mat",
}
REQUIRED_HEADLINE_IDS = (
    "p4_12x_op",
    "inv_mart_b100",
    "cp_b1",
    "cn_b1",
    "inv_fix_b64",
    "har_b1",
)
EXPECTED_ALL_HEADLINE_IDS = frozenset(REQUIRED_HEADLINE_IDS + ("real_tnf_mart", "real_h01_parent"))
REQUIRED_T5_PROFILES = (
    "FIX-WD-5",
    "TNF-MART-5",
    "TNF-LASA-5",
    "TNF-MEDA-10",
    "TNF-PORI-10",
)
REQUIRED_WORKFLOW_IDS = ("fix_b64", "mart_b100")
REQUIRED_WP_IDS = (
    "fix_b64_sm61",
    "fix_b64_sm120",
    "mart_b100_sm61",
    "mart_b100_sm120",
)
REQUIRED_KERNEL_KEYS = frozenset((
    ("Canairy Parent (48k, NoDia)", "sm_61", 1),
    ("Canairy Parent (48k, NoDia)", "sm_61", 8),
    ("Canairy Parent (48k, NoDia)", "sm_120", 1),
    ("Canairy Parent (48k, NoDia)", "sm_120", 8),
    ("Canairy Parent (48k, NoDia)", "sm_120", 64),
    ("Haringvliet01 (5.2k, DIA)", "sm_61", 1),
    ("Haringvliet01 (5.2k, DIA)", "sm_61", 8),
    ("Haringvliet01 (5.2k, DIA)", "sm_120", 1),
    ("Haringvliet01 (5.2k, DIA)", "sm_120", 8),
))

FONT_SANS = "DejaVu Sans, Liberation Sans, Inter, Segoe UI, Helvetica, Arial, sans-serif"
FONT_MONO = "DejaVu Sans Mono, Liberation Mono, Consolas, monospace"

# Clean oceanic scientific palette matching generate_charts.py
C_BG = "#FFFFFF"
C_BORDER = "#CBD5E1"
C_SURFACE = "#F8FAFC"
C_ROW_ALT = "#F1F5F9"
C_TEXT = "#0F172A"
C_SUB = "#475569"
C_MUTED = "#64748B"
C_GRID = "#E2E8F0"
C_SM61 = "#0284C7"      # Ocean blue: GTX 1080 Ti (sm_61, release gpu-validated)
C_SM61_DARK = "#0369A1"
C_SM120 = "#059669"     # Deep emerald: RTX 5090 (sm_120, release-validated; timings from the development validation build)
C_SM120_DARK = "#047857"
C_INDIGO = "#4F46E5"
C_INDIGO_BG = "#EEF2FF"
C_GREEN_BG = "#ECFDF5"
C_GREEN_BORDER = "#A7F3D0"
C_BLUE_BG = "#F0F9FF"
C_BLUE_BORDER = "#BAE6FD"
C_AMBER = "#D97706"
C_AMBER_BG = "#FFFBEB"
C_AMBER_BORDER = "#FDE68A"
C_SLATE_LAND = (226, 232, 240)

CMAP_HSIG = (
    (0.00, (12, 30, 62)),
    (0.22, (7, 89, 133)),
    (0.46, (14, 165, 233)),
    (0.70, (45, 212, 191)),
    (0.88, (250, 204, 21)),
    (1.00, (249, 115, 22)),
)

CMAP_DEPTH = (
    (0.00, (245, 230, 196)),
    (0.18, (153, 213, 202)),
    (0.42, (56, 163, 199)),
    (0.72, (19, 96, 158)),
    (1.00, (10, 36, 82)),
)


def _interp_cmap(cmap, t):
    if t <= 0.0:
        return cmap[0][1]
    if t >= 1.0:
        return cmap[-1][1]
    for i in range(len(cmap) - 1):
        t0, c0 = cmap[i]
        t1, c1 = cmap[i + 1]
        if t0 <= t <= t1:
            u = (t - t0) / (t1 - t0) if t1 > t0 else 0.0
            return (
                int(round(c0[0] + u * (c1[0] - c0[0]))),
                int(round(c0[1] + u * (c1[1] - c0[1]))),
                int(round(c0[2] + u * (c1[2] - c0[2]))),
            )
    return cmap[-1][1]


def _png_chunk(ctype, payload):
    crc = zlib.crc32(ctype + payload) & 0xFFFFFFFF
    return struct.pack(">I", len(payload)) + ctype + payload + struct.pack(">I", crc)


def encode_rgb_png_b64(width, height, rgb_rows):
    """Encode raw RGB byte rows into minimal lossless PNG (IHDR+IDAT+IEND, zero metadata)."""
    raw = bytearray()
    for row in rgb_rows:
        raw.append(0)
        raw.extend(row)
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    idat = zlib.compress(bytes(raw), level=9)
    png = b"\x89PNG\r\n\x1a\n" + _png_chunk(b"IHDR", ihdr) + _png_chunk(b"IDAT", idat) + _png_chunk(b"IEND", b"")
    return base64.b64encode(png).decode("ascii")


def decode_f32_raw_bytes(b64_str):
    return zlib.decompress(base64.b64decode(b64_str.encode("ascii")))


def decode_f32_zlib_b64(b64_str):
    raw = decode_f32_raw_bytes(b64_str)
    if len(raw) % 4 != 0:
        raise ValueError(f"decoded float32 buffer length {len(raw)} not divisible by 4")
    return struct.unpack(f"<{len(raw) // 4}f", raw)


def validate_community_json(data):
    """Reconcile ALL summaries, cases, files, witnesses, controls, receipts & 2D arrays before rendering."""
    if not isinstance(data, dict) or data.get("schema") != "swg-community-validation/1":
        raise ValueError(f"unexpected community validation schema: {data.get('schema') if isinstance(data, dict) else type(data)}")
    if not is_exact_int(data.get("validated_feature_rows")) or data["validated_feature_rows"] <= 0:
        raise ValueError("missing or invalid validated_feature_rows")

    repo_commit = str(data.get("repo_commit", ""))
    if not HEX40_RE.fullmatch(repo_commit):
        raise ValueError(f"invalid repo_commit: {repo_commit!r}")
    ref = data.get("swan_reference", {})
    if not HEX64_RE.fullmatch(str(ref.get("serial_exe_sha256", ""))):
        raise ValueError("invalid swan_reference.serial_exe_sha256")
    gr = data.get("gpu_release_run", {})
    bid = str(gr.get("libswg_build_id", ""))
    if not HEX12_RE.fullmatch(bid) or not repo_commit.startswith(bid):
        raise ValueError(f"libswg_build_id {bid!r} does not match clean repo_commit {repo_commit!r}")
    if not HEX64_RE.fullmatch(str(gr.get("swangpu_sha256", ""))) or not HEX64_RE.fullmatch(str(gr.get("dso_sha256", ""))):
        raise ValueError("invalid gpu_release_run binary/DSO SHA-256")

    summary = data.get("summary")
    cases = data.get("testbank_cases")
    if not isinstance(summary, dict) or not isinstance(cases, list) or not cases:
        raise ValueError("missing summary or testbank_cases")

    sum_files = 0
    sum_files_id = 0
    sum_ac2 = 0
    sum_mat = 0
    sum_tab = 0
    sum_disp = 0
    sum_ser_s = 0.0
    sum_gpu_s = 0.0
    file_sha_by_case = {}
    for c in cases:
        cid = c.get("id")
        if type(cid) is not str or cid not in EXPECTED_CASE_FILES or cid in file_sha_by_case:
            raise ValueError(f"missing, unknown, or duplicate testbank case id: {cid!r}")
        files = c.get("files")
        if not isinstance(files, list) or not files:
            raise ValueError(f"case {cid}: missing files list")
        if c.get("files_compared") != len(files) or c.get("files_byte_identical") != len(files):
            raise ValueError(f"case {cid}: file parity count mismatch ({c.get('files_byte_identical')}/{c.get('files_compared')} vs {len(files)})")
        if not is_exact_num(c.get("serial_wall_s")) or c["serial_wall_s"] <= 0:
            raise ValueError(f"case {cid}: invalid serial_wall_s")
        if not is_exact_num(c.get("gpu_wall_s")) or c["gpu_wall_s"] <= 0:
            raise ValueError(f"case {cid}: invalid gpu_wall_s")
        if not is_exact_num(c.get("speedup")) or abs(float(c["serial_wall_s"]) / float(c["gpu_wall_s"]) - float(c["speedup"])) > 0.05:
            raise ValueError(f"case {cid}: speedup mismatch ({c.get('speedup')} vs {c['serial_wall_s']}/{c['gpu_wall_s']})")
        fmap = {}
        for f in files:
            fname = f.get("name")
            if (type(fname) is not str or not fname or fname in fmap or
                    f.get("byte_identical") is not True or
                    not HEX64_RE.fullmatch(str(f.get("sha256_serial", ""))) or
                    f.get("sha256_serial") != f.get("sha256_gpu")):
                raise ValueError(f"case {cid}: file {fname!r} duplicate or failed byte-identity check")
            fmap[fname] = f["sha256_serial"]
        if frozenset(fmap.keys()) != EXPECTED_CASE_FILES[cid]:
            raise ValueError(f"case {cid}: output filename set {sorted(fmap.keys())} != expected {sorted(EXPECTED_CASE_FILES[cid])}")
        file_sha_by_case[cid] = fmap
        if not is_exact_int(c.get("total_bit_diffs")) or c["total_bit_diffs"] != 0:
            raise ValueError(f"case {cid}: non-zero total_bit_diffs ({c.get('total_bit_diffs')})")
        if not is_exact_num(c.get("max_abs_diff_all")) or c["max_abs_diff_all"] != 0.0:
            raise ValueError(f"case {cid}: non-zero max_abs_diff_all ({c.get('max_abs_diff_all')})")
        ac2 = c.get("ac2_floats_compared")
        mat = c.get("mat_floats_compared")
        tot = c.get("total_floats_compared")
        tab = c.get("tab_values_compared")
        if not (is_exact_int(ac2) and is_exact_int(mat) and is_exact_int(tot) and is_exact_int(tab)):
            raise ValueError(f"case {cid}: non-integer float/table counts")
        if ac2 < 0 or mat < 0 or tab < 0 or ac2 + mat != tot or tot <= 0:
            raise ValueError(f"case {cid}: inconsistent float counts ({ac2}+{mat}!={tot})")
        wit = c.get("witness", {})
        if (wit.get("all_cuda_release") is not True or
                wit.get("libswg") != bid or
                not is_exact_int(wit.get("dispatches")) or wit["dispatches"] <= 0 or
                wit["dispatches"] != wit.get("expected_dispatches")):
            raise ValueError(f"case {cid}: invalid dual witness {wit}")
        obs = c.get("observables", {})
        if not isinstance(obs, dict) or not obs:
            raise ValueError(f"case {cid}: missing observables")
        for oname, oval in obs.items():
            if oval.get("bit_diffs") != 0 or oval.get("max_abs_diff") != 0.0:
                raise ValueError(f"case {cid}.{oname}: non-zero observable diff")
        sum_files += len(files)
        sum_files_id += len(files)
        sum_ac2 += ac2
        sum_mat += mat
        sum_tab += tab
        sum_disp += wit["dispatches"]
        sum_ser_s += float(c["serial_wall_s"])
        sum_gpu_s += float(c["gpu_wall_s"])

    if set(file_sha_by_case.keys()) != set(EXPECTED_CASE_FILES.keys()):
        raise ValueError(f"testbank_cases id set mismatch: {sorted(file_sha_by_case.keys())}")

    if (summary.get("decks_total") != len(EXPECTED_CASE_FILES) or summary.get("decks_passed") != len(EXPECTED_CASE_FILES) or
            summary.get("dispatches_total") != sum_disp or
            summary.get("files_compared") != sum_files or summary.get("files_byte_identical") != sum_files_id or
            summary.get("ac2_floats_compared") != sum_ac2 or summary.get("mat_floats_compared") != sum_mat or
            summary.get("total_floats_compared") != sum_ac2 + sum_mat or
            summary.get("tab_values_compared") != sum_tab or
            summary.get("total_bit_diffs") != 0 or summary.get("max_abs_diff_all") != 0.0 or
            not is_exact_num(summary.get("serial_wall_sum_s")) or
            not is_exact_num(summary.get("gpu_wall_sum_s")) or
            abs(float(summary["serial_wall_sum_s"]) - sum_ser_s) > 0.01 or
            abs(float(summary["gpu_wall_sum_s"]) - sum_gpu_s) > 0.01):
        raise ValueError(f"summary reconciliation failed: {summary}")

    # Reconcile fail-closed control
    fc = data.get("fail_closed_control", {})
    fc_exact = fc.get("fallback_cpu_files_exact")
    fc_total = fc.get("fallback_cpu_files_total")
    if (fc.get("id") != "m1b_spherical" or
            fc.get("libswg_refuse") != bid or fc.get("libswg_fallback") != bid or
            fc.get("fallback_none_refused") is not True or fc.get("advance_status_refuse") != -4 or
            fc.get("refuse_scored_outputs") != 0 or fc.get("fallback_cpu_passed") is not True or
            fc.get("advance_status_fallback") != 1 or
            not is_exact_int(fc_exact) or fc_exact <= 0 or fc_exact != fc_total or
            fc.get("fallback_cpu_files_byte_identical") != f"{fc_exact}/{fc_total}"):
        raise ValueError(f"fail_closed_control reconciliation failed: {fc}")

    # Reconcile EVERY 2D spatial snapshot against its case file digest & exact raw float32 bytes
    sf = data.get("spatial_fields_2d", {})
    req_fields_by_snap = {
        "haringvliet01": ("depth", "hsig"),
        "canairy_nest": ("depth", "hsig"),
        "m3_ladds_jonswap": ("depth", "hsig", "dissurf"),
    }
    if not isinstance(sf, dict) or set(sf.keys()) != set(EXPECTED_SNAPSHOT_MATS.keys()):
        raise ValueError(f"spatial_fields_2d key set mismatch: {sorted(sf.keys()) if isinstance(sf, dict) else type(sf)}")
    for req_id, req_flds in req_fields_by_snap.items():
        if req_id not in sf:
            raise ValueError(f"missing required 2D spatial snapshot: {req_id}")
        for rf in req_flds:
            if rf not in sf[req_id].get("fields", {}):
                raise ValueError(f"2D snapshot {req_id}: missing required field {rf!r}")

    for cid, snap in sf.items():
        if cid not in file_sha_by_case:
            raise ValueError(f"2D snapshot {cid}: not present in testbank_cases")
        mat_file = snap.get("mat_file")
        mat_sha = str(snap.get("mat_sha256", ""))
        if mat_file != EXPECTED_SNAPSHOT_MATS[cid] or mat_file not in file_sha_by_case[cid] or not HEX64_RE.fullmatch(mat_sha):
            raise ValueError(f"2D snapshot {cid}: invalid mat_file/mat_sha256 ({mat_file!r}, {mat_sha!r})")
        if file_sha_by_case[cid][mat_file] != mat_sha:
            raise ValueError(f"2D snapshot {cid}: mat_sha256 {mat_sha} != testbank case file digest {file_sha_by_case[cid][mat_file]}")
        shape = snap.get("shape")
        if not isinstance(shape, list) or len(shape) != 2 or shape[0] <= 0 or shape[1] <= 0:
            raise ValueError(f"2D snapshot {cid}: invalid shape {shape}")
        ncells = int(shape[0]) * int(shape[1])
        for fname, fobj in snap.get("fields", {}).items():
            if fobj.get("bit_diffs") != 0 or fobj.get("max_abs_diff") != 0.0:
                raise ValueError(f"2D snapshot {cid}.{fname}: recorded non-zero diff")
            raw_s = decode_f32_raw_bytes(fobj["serial_b64"])
            raw_g = decode_f32_raw_bytes(fobj["gpu_b64"])
            raw_d = decode_f32_raw_bytes(fobj["abs_diff_b64"])
            if len(raw_s) != 4 * ncells or len(raw_g) != 4 * ncells or len(raw_d) != 4 * ncells:
                raise ValueError(f"2D snapshot {cid}.{fname}: decoded byte length mismatch")
            if raw_s != raw_g:
                raise ValueError(f"2D snapshot {cid}.{fname}: raw serial vs GPU float32 bytes differ!")
            vals_s = struct.unpack(f"<{ncells}f", raw_s)
            vals_d = struct.unpack(f"<{ncells}f", raw_d)
            wet = 0
            vmin = None
            vmax = None
            for vs, vd in zip(vals_s, vals_d):
                if math.isnan(vs):
                    if not math.isnan(vd):
                        raise ValueError(f"2D snapshot {cid}.{fname}: dry mask mismatch in abs_diff")
                    continue
                if not math.isfinite(vs) or not math.isfinite(vd) or vd != 0.0:
                    raise ValueError(f"2D snapshot {cid}.{fname}: non-finite value or non-zero residual ({vd})")
                wet += 1
                if vmin is None or vs < vmin:
                    vmin = vs
                if vmax is None or vs > vmax:
                    vmax = vs
            dry = ncells - wet
            if wet != fobj.get("wet_cells") or dry != fobj.get("dry_cells") or wet == 0:
                raise ValueError(f"2D snapshot {cid}.{fname}: wet/dry count mismatch ({wet}/{dry} vs {fobj.get('wet_cells')}/{fobj.get('dry_cells')})")
            if abs(round(vmin, 6) - float(fobj["min"])) > 1e-5 or abs(round(vmax, 6) - float(fobj["max"])) > 1e-5:
                raise ValueError(f"2D snapshot {cid}.{fname}: min/max mismatch")

    # Reconcile GPU generation & inverse scaling sections consumed by Charts 3 & 4
    gg = data.get("gpu_generation_scaling", {})
    hw = gg.get("hardware", {})
    for arch_k in ("sm_61", "sm_120"):
        h = hw.get(arch_k, {})
        if (not isinstance(h, dict) or not str(h.get("name", "")).strip() or
                not str(h.get("arch", "")).strip() or
                not is_exact_num(h.get("vram_gb")) or float(h["vram_gb"]) <= 0):
            raise ValueError(f"hardware.{arch_k} missing/invalid metadata: {h}")

    op = gg.get("operational_12x", {})
    if (op.get("mismatches") != 0 or not is_exact_int(op.get("compared_words")) or op["compared_words"] <= 0 or
            not is_exact_num(op.get("sm61_wall_s")) or op["sm61_wall_s"] <= 0 or
            not is_exact_num(op.get("sm120_wall_s")) or op["sm120_wall_s"] <= 0 or
            not is_exact_num(op.get("serial_equiv_s")) or op["serial_equiv_s"] <= 0 or
            not is_exact_num(op.get("mpi16_ref_s")) or op["mpi16_ref_s"] <= 0):
        raise ValueError(f"operational_12x reconciliation failed: {op}")
    bd120 = op.get("sm120_breakdown_s", {})
    if abs(sum(float(v) for v in bd120.values()) - float(op["sm120_wall_s"])) > 0.05:
        raise ValueError(f"operational_12x sm120 breakdown sum mismatch vs {op['sm120_wall_s']}")
    if (abs(float(op["serial_equiv_s"]) / float(op["sm61_wall_s"]) - float(op["sm61_speedup_serial"])) > 0.2 or
            abs(float(op["serial_equiv_s"]) / float(op["sm120_wall_s"]) - float(op["sm120_speedup_serial"])) > 0.2 or
            abs(float(op["sm61_wall_s"]) / float(op["sm120_wall_s"]) - float(op["sm120_speedup_vs_sm61"])) > 0.05):
        raise ValueError("operational_12x speedup ratio reconciliation failed")

    headlines = gg.get("headline_comparisons", [])
    if not isinstance(headlines, list) or len(headlines) != len(EXPECTED_ALL_HEADLINE_IDS):
        raise ValueError(f"headline_comparisons expected {len(EXPECTED_ALL_HEADLINE_IDS)} entries, got {len(headlines) if isinstance(headlines, list) else type(headlines)}")
    hl_by_id = {}
    for r in headlines:
        rid = r.get("id")
        if type(rid) is not str or rid not in EXPECTED_ALL_HEADLINE_IDS or rid in hl_by_id:
            raise ValueError(f"missing, unknown, or duplicate headline_comparisons id: {rid!r}")
        for k in ("serial_s", "sm61_s", "sm120_s", "sm61_speedup", "sm120_speedup", "gen_gain"):
            if not is_exact_num(r.get(k)) or float(r[k]) <= 0:
                raise ValueError(f"headline_comparisons[{rid}]: invalid numeric field {k}={r.get(k)!r}")
        if (abs(float(r["serial_s"]) / float(r["sm61_s"]) - float(r["sm61_speedup"])) > 0.25 or
                abs(float(r["serial_s"]) / float(r["sm120_s"]) - float(r["sm120_speedup"])) > 0.35 or
                abs(float(r["sm61_s"]) / float(r["sm120_s"]) - float(r["gen_gain"])) > 0.05):
            raise ValueError(f"headline_comparisons[{rid}] ratio reconciliation failed: {r}")
        hl_by_id[rid] = r
    if frozenset(hl_by_id.keys()) != EXPECTED_ALL_HEADLINE_IDS:
        raise ValueError(f"headline_comparisons id set mismatch: {sorted(hl_by_id.keys())}")
    hl_p4 = hl_by_id["p4_12x_op"]
    if (abs(float(hl_p4["serial_s"]) - float(op["serial_equiv_s"])) > 1e-3 or
            abs(float(hl_p4["sm61_s"]) - float(op["sm61_wall_s"])) > 1e-3 or
            abs(float(hl_p4["sm120_s"]) - float(op["sm120_wall_s"])) > 1e-3 or
            abs(float(hl_p4["sm61_speedup"]) - float(op["sm61_speedup_serial"])) > 1e-3 or
            abs(float(hl_p4["sm120_speedup"]) - float(op["sm120_speedup_serial"])) > 1e-3 or
            abs(float(hl_p4["gen_gain"]) - float(op["sm120_speedup_vs_sm61"])) > 1e-3):
        raise ValueError(f"headline_comparisons[p4_12x_op] disagrees with operational_12x: {hl_p4} vs {op}")

    t5 = gg.get("tenerife5_serve", [])
    if not isinstance(t5, list) or len(t5) != len(REQUIRED_T5_PROFILES):
        raise ValueError(f"tenerife5_serve expected {len(REQUIRED_T5_PROFILES)} profiles, got {len(t5) if isinstance(t5, list) else type(t5)}")
    t5_by_prof = {}
    for row in t5:
        prof = row.get("profile")
        if not isinstance(prof, str) or not prof or prof in t5_by_prof:
            raise ValueError(f"missing or duplicate tenerife5_serve profile: {prof!r}")
        if (row.get("swangpu_hotfile_bit_exact") is not True or row.get("serve_solve_only") is not True or
                not is_exact_num(row.get("sm120_swangpu_s")) or row["sm120_swangpu_s"] <= 0 or
                not is_exact_num(row.get("sm120_serve_solve_s")) or row["sm120_serve_solve_s"] <= 0 or
                not is_exact_num(row.get("sm120_host_serial_s")) or row["sm120_host_serial_s"] <= 0):
            raise ValueError(f"tenerife5_serve profile reconciliation failed: {row}")
        if (abs(float(row["sm120_host_serial_s"]) / float(row["sm120_swangpu_s"]) - float(row["sm120_swangpu_speedup"])) > 0.3 or
                abs(float(row["sm120_host_serial_s"]) / float(row["sm120_serve_solve_s"]) - float(row["sm120_serve_speedup"])) > 0.6):
            raise ValueError(f"tenerife5_serve speedup mismatch for {prof}")
        t5_by_prof[prof] = row
    if set(t5_by_prof.keys()) != set(REQUIRED_T5_PROFILES):
        raise ValueError(f"tenerife5_serve profile set mismatch: {sorted(t5_by_prof.keys())}")

    inv = data.get("inverse_bathymetry_scaling", {})
    wfs = inv.get("workflows", [])
    if not isinstance(wfs, list) or len(wfs) != len(REQUIRED_WORKFLOW_IDS):
        raise ValueError(f"inverse workflows expected {len(REQUIRED_WORKFLOW_IDS)} entries, got {len(wfs) if isinstance(wfs, list) else type(wfs)}")
    wf_by_id = {}
    for wf in wfs:
        wid = wf.get("id")
        if not isinstance(wid, str) or not wid or wid in wf_by_id:
            raise ValueError(f"missing or duplicate inverse workflow id: {wid!r}")
        ser = float(wf["serial_equiv_s"])
        s61 = wf["sm61"]
        s120 = wf["sm120"]
        if (abs(ser / float(s61["wall_s"]) - float(s61["speedup_wall"])) > 0.2 or
                abs(ser / float(s120["wall_s"]) - float(s120["speedup_wall"])) > 0.5 or
                abs(ser / float(s120["cold_s"]) - float(s120["speedup_cold_gpu"])) > 1.0):
            raise ValueError(f"inverse workflow speedup reconciliation failed: {wid}")
        wf_by_id[wid] = wf
        hl_key = f"inv_{wid}"
        if hl_key not in hl_by_id:
            raise ValueError(f"headline_comparisons missing {hl_key}")
        hl_w = hl_by_id[hl_key]
        if (abs(float(hl_w["sm61_s"]) - float(s61["wall_s"])) > 1e-3 or
                abs(float(hl_w["sm120_s"]) - float(s120["wall_s"])) > 1e-3 or
                abs(float(hl_w["sm61_speedup"]) - float(s61["speedup_wall"])) > 1e-3 or
                abs(float(hl_w["sm120_speedup"]) - float(s120["speedup_wall"])) > 1e-3):
            raise ValueError(f"headline_comparisons[{hl_key}] disagrees with workflows[{wid}]")
    if set(wf_by_id.keys()) != set(REQUIRED_WORKFLOW_IDS):
        raise ValueError(f"inverse workflow id set mismatch: {sorted(wf_by_id.keys())}")
    if wf_by_id["fix_b64"].get("roi_fields") != wf_by_id["mart_b100"].get("roi_fields") or not is_exact_int(wf_by_id["fix_b64"].get("roi_fields")):
        raise ValueError("inverse workflow roi_fields invalid or mismatched")

    wf_pts = inv.get("full_workflow_points", [])
    if not isinstance(wf_pts, list) or len(wf_pts) != len(REQUIRED_WP_IDS):
        raise ValueError(f"full_workflow_points expected {len(REQUIRED_WP_IDS)} entries, got {len(wf_pts) if isinstance(wf_pts, list) else type(wf_pts)}")
    wp_map = {
        "fix_b64_sm61": ("fix_b64", "sm61"),
        "fix_b64_sm120": ("fix_b64", "sm120"),
        "mart_b100_sm61": ("mart_b100", "sm61"),
        "mart_b100_sm120": ("mart_b100", "sm120"),
    }
    seen_wp_ids = set()
    for wp in wf_pts:
        wpid = wp.get("id")
        if wpid not in wp_map or wpid in seen_wp_ids:
            raise ValueError(f"unexpected or duplicate full_workflow_point id: {wpid!r}")
        seen_wp_ids.add(wpid)
        wid, gpu_k = wp_map[wpid]
        exp_gpu = "sm_61" if gpu_k == "sm61" else "sm_120"
        wf = wf_by_id[wid]
        gobj = wf[gpu_k]
        if (wp.get("gpu") != exp_gpu or wp.get("B") != wf["cases"] or
                not is_exact_num(wp.get("wall_s")) or not is_exact_num(wp.get("speedup")) or
                abs(float(wp["wall_s"]) - float(gobj["wall_s"])) > 1e-3 or
                abs(float(wp["speedup"]) - float(gobj["speedup_wall"])) > 1e-3 or
                abs(float(wf["serial_equiv_s"]) / float(wp["wall_s"]) - float(wp["speedup"])) > 0.5):
            raise ValueError(f"full_workflow_points[{wpid}] disagrees with workflows[{wid}].{gpu_k}: {wp}")
    if seen_wp_ids != set(REQUIRED_WP_IDS):
        raise ValueError(f"full_workflow_points incomplete set: {sorted(seen_wp_ids)}")

    kpts = inv.get("kernel_scaling_points", [])
    if not isinstance(kpts, list) or len(kpts) != len(REQUIRED_KERNEL_KEYS):
        raise ValueError(f"kernel_scaling_points expected {len(REQUIRED_KERNEL_KEYS)} entries, got {len(kpts) if isinstance(kpts, list) else type(kpts)}")
    series_hl = {
        "Canairy Parent (48k, NoDia)": "cp_b1",
        "Haringvliet01 (5.2k, DIA)": "har_b1",
    }
    seen_kkeys = set()
    for kp in kpts:
        sname = kp.get("series")
        gpu_k = kp.get("gpu")
        b_val = kp.get("B")
        if sname not in series_hl or series_hl[sname] not in hl_by_id or gpu_k not in ("sm_61", "sm_120") or not is_exact_int(b_val):
            raise ValueError(f"kernel_scaling_points invalid identity: {kp}")
        kkey = (sname, gpu_k, int(b_val))
        if kkey not in REQUIRED_KERNEL_KEYS or kkey in seen_kkeys:
            raise ValueError(f"unexpected or duplicate kernel_scaling_points key: {kkey!r}")
        seen_kkeys.add(kkey)
        hl_base = hl_by_id[series_hl[sname]]
        if (b_val < 1 or
                not is_exact_num(kp.get("wall_s")) or float(kp["wall_s"]) <= 0 or
                not is_exact_num(kp.get("ms_per_case")) or float(kp["ms_per_case"]) <= 0 or
                not is_exact_num(kp.get("speedup")) or float(kp["speedup"]) <= 0):
            raise ValueError(f"kernel_scaling_points invalid entry: {kp}")
        if abs(float(kp["wall_s"]) * 1000.0 / float(b_val) - float(kp["ms_per_case"])) > 0.6:
            raise ValueError(f"kernel_scaling_points ms_per_case mismatch: {kp}")
        exp_sp = (float(hl_base["serial_s"]) * float(b_val)) / float(kp["wall_s"])
        if abs(exp_sp - float(kp["speedup"])) > 1.0:
            raise ValueError(f"kernel_scaling_points speedup mismatch ({kp['speedup']} vs {exp_sp:.1f}): {kp}")
        if b_val == 1:
            s_key = "sm61_s" if gpu_k == "sm_61" else "sm120_s"
            sp_key = "sm61_speedup" if gpu_k == "sm_61" else "sm120_speedup"
            if (abs(float(kp["wall_s"]) - float(hl_base[s_key])) > 1e-3 or
                    abs(float(kp["speedup"]) - float(hl_base[sp_key])) > 0.1):
                raise ValueError(f"kernel_scaling_points B=1 disagrees with headline {series_hl[sname]}: {kp}")
    if seen_kkeys != REQUIRED_KERNEL_KEYS:
        raise ValueError(f"kernel_scaling_points incomplete key set: {sorted(seen_kkeys)}")


def render_field_png_b64(vals, nrows, ncols, cmap, vmin, vmax, log_scale=False, zero_residual=False, upscale=1):
    rgb_rows = []
    if log_scale:
        lo_l = math.log10(max(vmin, 0.2))
        hi_l = math.log10(max(vmax, 0.5))
        span_l = max(hi_l - lo_l, 1e-6)
    else:
        span = max(vmax - vmin, 1e-6)

    for img_y in range(nrows):
        r = nrows - 1 - img_y  # North UP
        base = r * ncols
        row_bytes = bytearray()
        for c in range(ncols):
            v = vals[base + c]
            if not math.isfinite(v):
                rgb = C_SLATE_LAND
            elif zero_residual:
                rgb = (232, 250, 242) if v == 0.0 else (225, 29, 72)
            else:
                if log_scale:
                    t = (math.log10(max(v, 0.2)) - lo_l) / span_l
                else:
                    t = (v - vmin) / span
                rgb = _interp_cmap(cmap, t)
            for _ in range(upscale):
                row_bytes.extend(rgb)
        for _ in range(upscale):
            rgb_rows.append(row_bytes)
    return encode_rgb_png_b64(ncols * upscale, nrows * upscale, rgb_rows)


def _fmt_s(sec):
    if sec >= 100.0:
        return f"{sec + 1e-9:.1f}s"
    return f"{sec + 1e-9:.2f}s"


def _fmt_x(val):
    if val >= 1000.0:
        return f"{val:,.0f}\u00d7"
    if val >= 100.0:
        return f"{val:.0f}\u00d7"
    return f"{val:.1f}\u00d7"


def _fmt_count(n):
    if n >= 1_000_000:
        return f"{n / 1_000_000.0:.2f}M"
    if n >= 1_000:
        return f"{n / 1_000.0:.1f}k"
    return str(n)


class SvgBuilder:
    def __init__(self, width, height, title, desc):
        self.w = width
        self.h = height
        self.parts = [
            '<?xml version="1.0" encoding="UTF-8"?>',
            f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" '
            f'width="{width}" height="{height}" viewBox="0 0 {width} {height}" '
            f'role="img" aria-label="{escape(title)}">',
            f"  <title>{escape(title)}</title>",
            f"  <desc>{escape(desc)}</desc>",
            "  <defs>",
            '    <linearGradient id="gradSm61" x1="0" y1="0" x2="1" y2="0">',
            '      <stop offset="0%" stop-color="#0369A1"/>',
            '      <stop offset="100%" stop-color="#0EA5E9"/>',
            "    </linearGradient>",
            '    <linearGradient id="gradSm120" x1="0" y1="0" x2="1" y2="0">',
            '      <stop offset="0%" stop-color="#047857"/>',
            '      <stop offset="100%" stop-color="#10B981"/>',
            "    </linearGradient>",
            '    <linearGradient id="gradIndigo" x1="0" y1="0" x2="1" y2="0">',
            '      <stop offset="0%" stop-color="#4338CA"/>',
            '      <stop offset="100%" stop-color="#6366F1"/>',
            "    </linearGradient>",
            '    <linearGradient id="gradHsig" x1="0" y1="0" x2="1" y2="0">',
            '      <stop offset="0%" stop-color="#0C1E3E"/>',
            '      <stop offset="22%" stop-color="#075985"/>',
            '      <stop offset="46%" stop-color="#0EA5E9"/>',
            '      <stop offset="70%" stop-color="#2DD4BF"/>',
            '      <stop offset="88%" stop-color="#FACC15"/>',
            '      <stop offset="100%" stop-color="#F97316"/>',
            "    </linearGradient>",
            '    <linearGradient id="gradDepth" x1="0" y1="0" x2="1" y2="0">',
            '      <stop offset="0%" stop-color="#F5E6C4"/>',
            '      <stop offset="18%" stop-color="#99D5CA"/>',
            '      <stop offset="42%" stop-color="#38A3C7"/>',
            '      <stop offset="72%" stop-color="#13609E"/>',
            '      <stop offset="100%" stop-color="#0A2452"/>',
            "    </linearGradient>",
            "  </defs>",
            f'  <rect x="0.5" y="0.5" width="{width - 1}" height="{height - 1}" rx="12" '
            f'fill="{C_BG}" stroke="{C_BORDER}" stroke-width="1"/>',
        ]

    def raw(self, snippet):
        self.parts.append("  " + snippet)

    def rect(self, x, y, w, h, fill, rx=0, stroke=None, stroke_w=1, opacity=None):
        attrs = [
            f'x="{x:.1f}"', f'y="{y:.1f}"',
            f'width="{max(0.0, w):.1f}"', f'height="{max(0.0, h):.1f}"',
            f'fill="{fill}"',
        ]
        if rx:
            attrs.append(f'rx="{rx}"')
        if stroke:
            attrs.append(f'stroke="{stroke}" stroke-width="{stroke_w}"')
        if opacity is not None:
            attrs.append(f'opacity="{opacity}"')
        self.raw("<rect " + " ".join(attrs) + "/>")

    def line(self, x1, y1, x2, y2, stroke=C_GRID, stroke_w=1, dash=None):
        attrs = [
            f'x1="{x1:.1f}"', f'y1="{y1:.1f}"',
            f'x2="{x2:.1f}"', f'y2="{y2:.1f}"',
            f'stroke="{stroke}"', f'stroke-width="{stroke_w}"',
        ]
        if dash:
            attrs.append(f'stroke-dasharray="{dash}"')
        self.raw("<line " + " ".join(attrs) + "/>")

    def polyline(self, pts, stroke, stroke_w=2.4, dash=None):
        pstr = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
        attrs = [f'points="{pstr}"', 'fill="none"', f'stroke="{stroke}"', f'stroke-width="{stroke_w}"',
                 'stroke-linecap="round"', 'stroke-linejoin="round"']
        if dash:
            attrs.append(f'stroke-dasharray="{dash}"')
        self.raw("<polyline " + " ".join(attrs) + "/>")

    def circle(self, cx, cy, r, fill, stroke=None, stroke_w=1.5):
        attrs = [f'cx="{cx:.1f}"', f'cy="{cy:.1f}"', f'r="{r:.1f}"', f'fill="{fill}"']
        if stroke:
            attrs.append(f'stroke="{stroke}" stroke-width="{stroke_w}"')
        self.raw("<circle " + " ".join(attrs) + "/>")

    def diamond(self, cx, cy, r, fill, stroke, stroke_w=1.8):
        pts = f"{cx:.1f},{cy - r:.1f} {cx + r:.1f},{cy:.1f} {cx:.1f},{cy + r:.1f} {cx - r:.1f},{cy:.1f}"
        self.raw(f'<polygon points="{pts}" fill="{fill}" stroke="{stroke}" stroke-width="{stroke_w}"/>')

    def square(self, cx, cy, half, fill, stroke, stroke_w=1.8):
        self.rect(cx - half, cy - half, 2 * half, 2 * half, fill=fill, rx=1.5, stroke=stroke, stroke_w=stroke_w)

    def image_png_b64(self, x, y, w, h, b64_str):
        self.raw(
            f'<image x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" '
            f'preserveAspectRatio="none" '
            f'xlink:href="data:image/png;base64,{b64_str}" '
            f'href="data:image/png;base64,{b64_str}"/>'
        )

    def text(self, x, y, content, size=12, weight="400", fill=C_TEXT, anchor="start", mono=False, rotate=None):
        font = FONT_MONO if mono else FONT_SANS
        attrs = [
            f'x="{x:.1f}"', f'y="{y:.1f}"',
            f'font-family="{font}"', f'font-size="{size}"',
            f'font-weight="{weight}"', f'fill="{fill}"',
            f'text-anchor="{anchor}"',
        ]
        if rotate is not None:
            attrs.append(f'transform="rotate({rotate} {x:.1f} {y:.1f})"')
        self.raw(f'<text {" ".join(attrs)}>{escape(str(content))}</text>')

    def header(self, title, subtitle):
        self.rect(1, 1, self.w - 2, 74, fill=C_SURFACE, rx=11)
        self.line(1, 75, self.w - 1, 75, stroke=C_GRID, stroke_w=1)
        self.text(28, 33, title, size=18.5, weight="700", fill=C_TEXT)
        self.text(28, 56, subtitle, size=12, weight="400", fill=C_SUB)

    def footer(self, lines):
        y0 = self.h - 14 - (len(lines) - 1) * 15
        self.line(24, y0 - 14, self.w - 24, y0 - 14, stroke=C_GRID, stroke_w=1)
        for idx, ln in enumerate(lines):
            self.text(28, y0 + idx * 15, ln, size=10.5, fill=C_MUTED)

    def render(self):
        return "\n".join(self.parts + ["</svg>", ""])


# ---------------------------------------------------------------------------
# Chart 1: Real 2D Coastal Wavefields (Haringvliet + Canairy Nest)
# ---------------------------------------------------------------------------
def build_community_2d_wavefields(data):
    w, h = 1140, 790
    svg = SvgBuilder(
        w, h,
        "SWAN_GPU Real 2D Coastal Wavefields: Serial SWAN 41.51 vs Release CUDA",
        "Native full-resolution 2D bathymetry, Serial Hsig, GPU Hsig, and exact zero-bit-diff residual maps on Haringvliet01 and Canairy Nest.",
    )
    svg.header(
        "Real 2D Coastal Wavefields: Pristine Serial SWAN 41.51 vs Release CUDA [M]",
        "Full-resolution native grid cells (0 downsampling) · Shipped release swangpu (SWG_FALLBACK=none) · Exact IEEE-754 bit parity (0 bit diffs)",
    )

    sf = data["spatial_fields_2d"]
    rows_spec = [
        ("haringvliet01", "A. Haringvliet Estuary — Classic TU Delft SWAN 41.51 Benchmark (99×89 Cart, Full DIA + Triads + Breaking + Wind)", False, 2),
        ("canairy_nest", "B. Atlantic Nearshore Island Shelf — Operational Nesting Deck (315×246 Sph, BOUNDNEST1 + Full Coastal Physics)", True, 1),
    ]

    row_tops = (92, 412)
    panel_w, panel_h = 246, 194
    panel_xs = (34, 304, 574, 844)

    for (cid, row_title, log_dep, up), ry in zip(rows_spec, row_tops):
        snap = sf[cid]
        nrows, ncols = int(snap["shape"][0]), int(snap["shape"][1])
        dep_f = snap["fields"]["depth"]
        hs_f = snap["fields"]["hsig"]
        dep_vals = decode_f32_zlib_b64(dep_f["serial_b64"])
        hs_ser = decode_f32_zlib_b64(hs_f["serial_b64"])
        hs_gpu = decode_f32_zlib_b64(hs_f["gpu_b64"])
        hs_dif = decode_f32_zlib_b64(hs_f["abs_diff_b64"])

        svg.rect(20, ry, w - 40, 304, fill=C_SURFACE, rx=10, stroke=C_GRID, stroke_w=1)
        svg.text(34, ry + 23, row_title, size=12.8, weight="700", fill=C_TEXT)
        svg.rect(w - 252, ry + 8, 218, 22, fill=C_GREEN_BG, rx=11, stroke=C_GREEN_BORDER, stroke_w=1)
        svg.text(w - 143, ry + 23, f"SHA-256 exact: {snap['mat_sha256'][:12]}...",
                 size=10.2, weight="700", fill=C_SM120_DARK, anchor="middle", mono=True)

        dep_max = float(dep_f["max"])
        dep_min = max(0.0, float(dep_f["min"]))
        hs_max = float(hs_f["max"])
        hs_min = 0.0

        png_dep = render_field_png_b64(dep_vals, nrows, ncols, CMAP_DEPTH, dep_min, dep_max, log_scale=log_dep, upscale=up)
        png_ser = render_field_png_b64(hs_ser, nrows, ncols, CMAP_HSIG, hs_min, hs_max, upscale=up)
        png_gpu = render_field_png_b64(hs_gpu, nrows, ncols, CMAP_HSIG, hs_min, hs_max, upscale=up)
        png_dif = render_field_png_b64(hs_dif, nrows, ncols, CMAP_HSIG, 0.0, 1.0, zero_residual=True, upscale=up)

        panels = [
            ("1. Bathymetry Depth [m]", png_dep, "depth", dep_min, dep_max, log_dep),
            ("2. Serial SWAN 41.51 Hsig [m]", png_ser, "hsig", hs_min, hs_max, False),
            ("3. SWAN_GPU CUDA Hsig [m]", png_gpu, "hsig", hs_min, hs_max, False),
            ("4. Exact Residual |GPU − Serial|", png_dif, "diff", 0.0, 0.0, False),
        ]

        py = ry + 48
        xr = snap["x_range"]
        yr = snap["y_range"]
        xu, yu = snap["x_unit"], snap["y_unit"]

        for idx, (ptitle, pb64, kind, cmin, cmax, is_log) in enumerate(panels):
            px = panel_xs[idx]
            svg.text(px + panel_w / 2.0, py - 7, ptitle, size=11.5, weight="700",
                     fill=C_SM120_DARK if kind == "diff" else C_TEXT, anchor="middle")
            svg.rect(px - 1, py - 1, panel_w + 2, panel_h + 2, fill=C_BG, stroke=C_BORDER, stroke_w=1)
            svg.image_png_b64(px, py, panel_w, panel_h, pb64)

            svg.text(px + 2, py + panel_h + 13, f"{xr[0]:g}", size=9.2, fill=C_MUTED, mono=True)
            svg.text(px + panel_w / 2.0, py + panel_h + 13, f"X ({xu})", size=9.2, fill=C_SUB, anchor="middle")
            svg.text(px + panel_w - 2, py + panel_h + 13, f"{xr[1]:g}", size=9.2, fill=C_MUTED, anchor="end", mono=True)
            if idx == 0:
                svg.rect(px + 4, py + 4, 84, 15, fill=C_BG, rx=3, opacity=0.88)
                svg.text(px + 8, py + 14.5, f"N {yr[1]:g} {yu}", size=8.6, weight="700", fill=C_TEXT, mono=True)
                svg.rect(px + 4, py + panel_h - 19, 88, 15, fill=C_BG, rx=3, opacity=0.88)
                svg.text(px + 8, py + panel_h - 8.5, f"S {yr[0]:g} {yu}", size=8.6, weight="700", fill=C_TEXT, mono=True)

            cb_y = py + panel_h + 22
            if kind == "depth":
                svg.rect(px + 12, cb_y, panel_w - 24, 10, fill="url(#gradDepth)", rx=3, stroke=C_BORDER, stroke_w=0.6)
                lbl_l = f"{cmin:.1f} m"
                lbl_m = "log depth" if is_log else f"{(cmin + cmax) / 2.0:.0f} m"
                lbl_r = f"{cmax:.0f} m"
                svg.text(px + 12, cb_y + 22, lbl_l, size=9.5, fill=C_SUB, mono=True)
                svg.text(px + panel_w / 2.0, cb_y + 22, lbl_m, size=9.2, fill=C_MUTED, anchor="middle")
                svg.text(px + panel_w - 12, cb_y + 22, lbl_r, size=9.5, fill=C_SUB, anchor="end", mono=True)
            elif kind == "hsig":
                svg.rect(px + 12, cb_y, panel_w - 24, 10, fill="url(#gradHsig)", rx=3, stroke=C_BORDER, stroke_w=0.6)
                svg.text(px + 12, cb_y + 22, "0.00 m", size=9.5, fill=C_SUB, mono=True)
                svg.text(px + panel_w / 2.0, cb_y + 22, f"{cmax / 2.0:.2f} m", size=9.5, fill=C_SUB, anchor="middle", mono=True)
                svg.text(px + panel_w - 12, cb_y + 22, f"{cmax:.2f} m", size=9.5, fill=C_SUB, anchor="end", mono=True)
            else:
                svg.rect(px + 18, py + 62, panel_w - 36, 70, fill=C_BG, rx=8, stroke=C_SM120, stroke_w=1.5, opacity=0.95)
                svg.text(px + panel_w / 2.0, py + 84, "max |ΔHsig| = 0.000000 m",
                         size=11.8, weight="700", fill=C_SM120_DARK, anchor="middle", mono=True)
                svg.text(px + panel_w / 2.0, py + 104, f"0 / {nrows * ncols:,d} bit diffs",
                         size=11.5, weight="700", fill=C_TEXT, anchor="middle", mono=True)
                svg.text(px + panel_w / 2.0, py + 121, f"{hs_f['wet_cells']:,d} wet · {hs_f['dry_cells']:,d} dry cells",
                         size=9.8, fill=C_SUB, anchor="middle")
                svg.rect(px + 16, cb_y, 12, 10, fill="#E8FAF2", rx=2, stroke=C_GREEN_BORDER, stroke_w=0.8)
                svg.text(px + 33, cb_y + 9, "Wet: Δ = 0", size=9.5, fill=C_SM120_DARK, weight="600")
                svg.rect(px + 126, cb_y, 12, 10, fill="#E2E8F0", rx=2, stroke=C_BORDER, stroke_w=0.8)
                svg.text(px + 143, cb_y + 9, "Land / dry mask", size=9.5, fill=C_SUB)

    # Bottom dissipation callout: exact JONSWAP array stats & SWAN unit m²/s (swanmain.ftn:2567)
    m3 = sf["m3_ladds_jonswap"]
    ds = m3["fields"]["dissurf"]
    svg.rect(20, 724, w - 40, 26, fill=C_BLUE_BG, rx=6, stroke=C_BLUE_BORDER, stroke_w=1)
    svg.text(
        w / 2.0, 741,
        f"Plus surf-breaking dissipation m3_ladds_dissurf (JONSWAP; Collins/Madsen VARFR also 0 diffs): "
        f"max |ΔDISSURF| = 0.000000 m²/s · 0 / {m3['shape'][0] * m3['shape'][1]} bit diffs · max = {ds['max']:.6f} m²/s [M]",
        size=10.3, weight="600", fill=C_SM61_DARK, anchor="middle",
    )

    svg.footer([
        f"Source: Live pinned serial SWAN 41.51 ({data['swan_reference']['serial_exe_sha256'][:12]}...) vs shipped release CUDA swangpu ({data['gpu_release_run']['cuda_arch']}, SWG_FALLBACK=none).",
        "Every grid cell is plotted at native 1:1 resolution with North up; light gray denotes SWAN dry/land exception mask (0x7F800001). DISSURF unit per swanmain.ftn:2567 (m²/s).",
    ])
    return svg.render()


# ---------------------------------------------------------------------------
# Chart 2: Community Testbank Bit-Exact Parity Scorecard (14 Live Decks)
# ---------------------------------------------------------------------------
def build_community_testbank_parity(data):
    case_by_id = {c["id"]: c for c in data["testbank_cases"]}
    cases = [case_by_id[cid] for cid in EXPECTED_CASE_ORDER]
    summary = data["summary"]
    n_rows = len(cases)
    row_h = 34
    top_table = 196
    w = 1100
    h = top_table + 30 + n_rows * row_h + 62

    svg = SvgBuilder(
        w, h,
        f"SWAN_GPU Community Validation Scorecard: {summary['decks_total']} Real SWAN 41.51 Decks",
        f"Measured bit-exact parity across {summary['decks_total']} real SWAN 41.51 decks ({summary['total_floats_compared']:,d} float32 words + {summary['tab_values_compared']:,d} table values, 0 bit diffs).",
    )
    svg.header(
        f"Community Validation Scorecard: {summary['decks_total']} Real SWAN 41.51 Decks — 100% Bit-Exact [M]",
        f"Live pinned serial SWAN 41.51 (bbd80445) vs release CUDA swangpu ({summary['dispatches_total']} CUDA dispatches, SWG_FALLBACK=none, SWG_ADMIT unset)",
    )

    kpis = [
        ("DECKS VALIDATED", f"{summary['decks_passed']} / {summary['decks_total']} PASS", f"{summary['dispatches_total']} release CUDA dispatches", C_BLUE_BG, C_BLUE_BORDER, C_SM61_DARK),
        ("OUTPUT FILES BYTE-EXACT", f"{summary['files_byte_identical']} / {summary['files_compared']}", "100% SHA-256 (.mat/.tab/.spc/.hot)", C_INDIGO_BG, "#C7D2FE", C_INDIGO),
        ("FLOAT32 WORDS COMPARED", f"{summary['total_floats_compared']:,d}", f"{_fmt_count(summary['ac2_floats_compared'])} AC2 + {_fmt_count(summary['mat_floats_compared'])} MAT · +{summary['tab_values_compared']:,d} tab", C_SURFACE, C_BORDER, C_TEXT),
        ("TOTAL BIT DIFFERENCES", f"{summary['total_bit_diffs']}", "max |Δ| = 0.000000 across all fields", C_GREEN_BG, C_GREEN_BORDER, C_SM120_DARK),
    ]
    cw = 248
    gap = 16
    x0 = 28
    for idx, (k_lbl, k_val, k_sub, bg, bdr, col) in enumerate(kpis):
        cx = x0 + idx * (cw + gap)
        svg.rect(cx, 92, cw, 82, fill=bg, rx=9, stroke=bdr, stroke_w=1.2)
        svg.text(cx + 14, 112, k_lbl, size=10, weight="700", fill=C_SUB)
        svg.text(cx + 14, 144, k_val, size=21.5 if idx == 2 else 22, weight="700", fill=col, mono=(idx >= 2))
        svg.text(cx + 14, 163, k_sub, size=9.8, fill=C_SUB)

    svg.rect(24, top_table, w - 48, 28, fill=C_ROW_ALT, rx=6, stroke=C_GRID, stroke_w=1)
    svg.text(36, top_table + 18, "SWAN 41.51 Deck", size=11, weight="700", fill=C_TEXT)
    svg.text(230, top_table + 18, "Category", size=11, weight="700", fill=C_TEXT)
    svg.text(382, top_table + 18, "Grid & Active Physics", size=11, weight="700", fill=C_TEXT)
    svg.text(648, top_table + 18, "Float32 Words (AC2+MAT, log)", size=11, weight="700", fill=C_TEXT)
    svg.text(888, top_table + 18, "Files", size=11, weight="700", fill=C_TEXT, anchor="middle")
    svg.text(994, top_table + 18, "Parity vs Serial", size=11, weight="700", fill=C_TEXT, anchor="middle")

    cat_colors = {
        "TU Delft Testbank": (C_BLUE_BG, C_BLUE_BORDER, C_SM61_DARK),
        "Propagation & Grids": (C_INDIGO_BG, "#C7D2FE", C_INDIGO),
        "Coastal Physics": ("#F0FDFA", "#99F6E4", "#0F766E"),
        "Variable Friction & Surf": (C_AMBER_BG, C_AMBER_BORDER, "#92400E"),
        "Operational Nesting": (C_GREEN_BG, C_GREEN_BORDER, C_SM120_DARK),
    }

    max_log = math.log10(max(c["total_floats_compared"] for c in cases) + 1.0)
    min_log = 3.0
    bar_x0 = 648
    bar_max_w = 150

    y = top_table + 32
    for idx, c in enumerate(cases):
        if idx % 2 == 1:
            svg.rect(24, y, w - 48, row_h, fill=C_SURFACE)
        svg.line(24, y + row_h, w - 24, y + row_h, stroke=C_GRID, stroke_w=0.7)

        cy = y + 21
        svg.text(36, cy, c["short_label"], size=11.5, weight="700", fill=C_TEXT)

        cbg, cbdr, ctxt = cat_colors.get(c["category"], (C_SURFACE, C_BORDER, C_SUB))
        svg.rect(226, y + 7, 144, 20, fill=cbg, rx=10, stroke=cbdr, stroke_w=0.8)
        svg.text(298, y + 20.5, c["category"], size=9.6, weight="700", fill=ctxt, anchor="middle")

        svg.text(382, cy - 4, c["grid_label"], size=10.3, weight="600", fill=C_TEXT)
        svg.text(382, cy + 9, c["physics"], size=9.3, fill=C_SUB)

        lf = math.log10(max(c["total_floats_compared"], 1000))
        frac = max(0.08, min(1.0, (lf - min_log) / max(max_log - min_log, 1e-6)))
        bw = frac * bar_max_w
        svg.rect(bar_x0, y + 10, bar_max_w, 13, fill=C_ROW_ALT, rx=3)
        svg.rect(bar_x0, y + 10, bw, 13, fill="url(#gradSm61)", rx=3)
        svg.text(bar_x0 + bar_max_w + 8, cy, _fmt_count(c["total_floats_compared"]),
                 size=10.5, weight="700", fill=C_TEXT, mono=True)

        svg.text(888, cy, f"{c['files_byte_identical']}/{c['files_compared']}",
                 size=10.8, weight="700", fill=C_SM61_DARK, anchor="middle", mono=True)

        svg.rect(924, y + 6, 140, 22, fill=C_GREEN_BG, rx=11, stroke=C_GREEN_BORDER, stroke_w=1)
        svg.text(994, y + 20.5, "0 bit diffs · 0.0 m", size=10.3, weight="700", fill=C_SM120_DARK, anchor="middle", mono=True)
        y += row_h

    fc = data["fail_closed_control"]
    fc_ratio = f"{fc['fallback_cpu_files_exact']}/{fc['fallback_cpu_files_total']}"
    svg.footer([
        f"Every deck verified via PRINT + swg_run.jsonl on shipped release host/swangpu ({data['gpu_release_run']['cuda_arch']}, libswg={data['gpu_release_run']['libswg_build_id']}, {data['validated_feature_rows']} gpu-validated rows).",
        f"Live fail-closed control ({fc['id']} KSPHER=1+SORDUP): SWG_FALLBACK=none refused (advance_status={fc['advance_status_refuse']}, 0 scored outputs); SWG_FALLBACK=cpu {fc_ratio} exact (advance_status={fc['advance_status_fallback']}).",
    ])
    return svg.render()


# ---------------------------------------------------------------------------
# Chart 3: GPU Generation Scaling (GTX 1080 Ti sm_61 vs RTX 5090 sm_120)
# ---------------------------------------------------------------------------
def build_gpu_generation_scaling(data):
    w, h = 1120, 720
    gg = data["gpu_generation_scaling"]
    svg = SvgBuilder(
        w, h,
        "SWAN_GPU Generation Scaling: GTX 1080 Ti (sm_61) vs RTX 5090 (sm_120)",
        "Measured strict-FP wall times and derived speedups from GTX 1080 Ti (sm_61 release) to RTX 5090 (sm_120, development validation build).",
    )
    svg.header(
        "GPU Generation Scaling: GTX 1080 Ti (sm_61) vs RTX 5090 (sm_120) [M/I]",
        "Strict bit-exact FP (0 bit diffs, 0 register spills on both targets) · Measured wall times [M] and speedups vs serial / serial-equiv [I]",
    )

    hw61 = gg["hardware"]["sm_61"]
    hw120 = gg["hardware"]["sm_120"]
    n61 = hw61["name"].replace("NVIDIA GeForce ", "")
    n120 = hw120["name"].replace("NVIDIA GeForce ", "")
    svg.rect(28, 86, 14, 11, fill="url(#gradSm61)", rx=2)
    svg.text(48, 96, f"{n61} ({hw61['arch']}, {hw61['vram_gb']:.1f} GB, release gpu-validated)", size=11.2, weight="700", fill=C_TEXT)
    svg.rect(394, 86, 14, 11, fill="url(#gradSm120)", rx=2)
    svg.text(414, 96, f"{n120} ({hw120['arch']}, {hw120['vram_gb']:.1f} GB, development validation build*)", size=11.2, weight="700", fill=C_SM120_DARK)

    # Panel A (Top-Left)
    ax, ay, aw, ah = 24, 110, 640, 322
    svg.rect(ax, ay, aw, ah, fill=C_SURFACE, rx=10, stroke=C_GRID, stroke_w=1)
    svg.text(ax + 16, ay + 24, "A. Speedup vs Serial SWAN 41.51 / Serial Equivalent [I] (Higher is Faster)", size=12.6, weight="700", fill=C_TEXT)

    hl_by_id = {r["id"]: r for r in gg["headline_comparisons"]}
    rows = [hl_by_id[rid] for rid in REQUIRED_HEADLINE_IDS]
    max_sp = 220.0
    bx0 = ax + 216
    bw_max = aw - 294

    for tk in (0, 50, 100, 150, 200):
        tx = bx0 + (tk / max_sp) * bw_max
        svg.line(tx, ay + 40, tx, ay + ah - 28, stroke=C_GRID, stroke_w=1, dash="3,3" if tk > 0 else None)
        svg.text(tx, ay + ah - 12, f"{tk}\u00d7", size=10, fill=C_MUTED, anchor="middle", mono=True)

    ry = ay + 46
    step_y = 42
    for r in rows:
        svg.text(bx0 - 10, ry + 13, r["label"], size=11.2, weight="700", fill=C_TEXT, anchor="end")
        svg.text(bx0 - 10, ry + 27, f"{r['category']} · {r['gen_gain']:.2f}\u00d7 cross-host",
                 size=9.2, fill=C_SUB, anchor="end")

        w61 = max(4.0, (r["sm61_speedup"] / max_sp) * bw_max)
        w120 = max(4.0, (r["sm120_speedup"] / max_sp) * bw_max)

        svg.rect(bx0, ry + 2, w61, 13, fill="url(#gradSm61)", rx=3)
        svg.text(bx0 + w61 + 6, ry + 12.5, f"{_fmt_x(r['sm61_speedup'])} ({_fmt_s(r['sm61_s'])})",
                 size=9.8, weight="700", fill=C_SM61_DARK, mono=True)

        svg.rect(bx0, ry + 18, w120, 13, fill="url(#gradSm120)", rx=3)
        svg.text(bx0 + w120 + 6, ry + 28.5, f"{_fmt_x(r['sm120_speedup'])} ({_fmt_s(r['sm120_s'])})",
                 size=9.8, weight="700", fill=C_SM120_DARK, mono=True)
        ry += step_y

    # Panel B (Top-Right)
    bx, by, bw, bh = 680, 110, 416, 322
    svg.rect(bx, by, bw, bh, fill=C_SURFACE, rx=10, stroke=C_GRID, stroke_w=1)
    op = gg["operational_12x"]
    alloc_str = "/".join(str(a) for a in op["device_allocs"])
    svg.text(bx + 16, by + 24, "B. Operational 12× Parent → Nest (24 MAT-5s)", size=13, weight="700", fill=C_TEXT)
    svg.text(bx + 16, by + 42,
             f"0 / {op['compared_words'] / 1e6:.2f}M bit diffs · {op['vram_gb']:.2f} GB VRAM · allocs {alloc_str}",
             size=10.2, fill=C_SUB)

    svg.rect(bx + 16, by + 54, 184, 34, fill=C_BG, rx=6, stroke=C_BORDER, stroke_w=1)
    svg.text(bx + 26, by + 68, "12× Serial Equiv. [I]", size=9.5, fill=C_MUTED)
    svg.text(bx + 26, by + 83, f"{op['serial_equiv_s']:.1f} s ({op['serial_equiv_s'] / 60.0:.1f} min)", size=11.2, weight="700", fill=C_TEXT, mono=True)

    svg.rect(bx + 210, by + 54, 190, 34, fill=C_BG, rx=6, stroke=C_BORDER, stroke_w=1)
    svg.text(bx + 220, by + 68, "16-Rank CPU MPI Ref.", size=9.5, fill=C_MUTED)
    svg.text(bx + 220, by + 83, f"{op['mpi16_ref_s']:.1f} s ({op['mpi16_ref_s'] / op['sm120_wall_s']:.0f}\u00d7 vs 5090)", size=10.2, weight="700", fill=C_TEXT, mono=True)

    op_x0 = bx + 20
    op_bw = bw - 40
    max_sec = 12.0
    seg_colors = [
        ("parent_solve", "Parent GPU solve", C_SM61),
        ("parent_post", "Parent post + NESTOUT", "#38BDF8"),
        ("nest_solve", "Nest GPU solve", C_INDIGO),
        ("nest_post", "Nest ROI extract", "#818CF8"),
        ("write", "24 MAT-5 writes", C_AMBER),
    ]

    # Row 1: GTX 1080 Ti total wall derived directly from benchmarks.json (no synthetic breakdown)
    sy1 = by + 110
    svg.text(op_x0, sy1, "GTX 1080 Ti (sm_61, release)", size=11.2, weight="700", fill=C_TEXT)
    svg.text(op_x0 + op_bw, sy1, f"{op['sm61_wall_s']:.2f} s  ({_fmt_x(op['sm61_speedup_serial'])} [I])",
             size=11.0, weight="700", fill=C_SM61_DARK, anchor="end", mono=True)
    svg.rect(op_x0, sy1 + 8, op_bw, 26, fill=C_ROW_ALT, rx=4)
    w61_bar = (float(op["sm61_wall_s"]) / max_sec) * op_bw
    svg.rect(op_x0, sy1 + 8, w61_bar, 26, fill="url(#gradSm61)", rx=4)
    svg.text(op_x0 + w61_bar / 2.0, sy1 + 25, f"{op['sm61_wall_s']:.2f}s total (release swg-serve)",
             size=9.5, weight="700", fill=C_BG, anchor="middle", mono=True)

    # Row 2: RTX 5090 pre-promo stacked phase breakdown from p4_op_5090_gate.json
    sy2 = by + 180
    bd120 = op["sm120_breakdown_s"]
    svg.text(op_x0, sy2, "RTX 5090 (sm_120, pre-promo*)", size=11.2, weight="700", fill=C_TEXT)
    svg.text(op_x0 + op_bw, sy2, f"{op['sm120_wall_s']:.2f} s  ({_fmt_x(op['sm120_speedup_serial'])} [I])",
             size=11.0, weight="700", fill=C_SM120_DARK, anchor="end", mono=True)
    svg.rect(op_x0, sy2 + 8, op_bw, 26, fill=C_ROW_ALT, rx=4)
    cur_x = op_x0
    for key, _name, col in seg_colors:
        seg_w = (float(bd120[key]) / max_sec) * op_bw
        if seg_w >= 1.0:
            svg.rect(cur_x, sy2 + 8, seg_w, 26, fill=col, rx=0)
            if seg_w >= 38:
                svg.text(cur_x + seg_w / 2.0, sy2 + 25, f"{bd120[key]:.2f}s",
                         size=8.8, weight="700", fill=C_BG, anchor="middle", mono=True)
            cur_x += seg_w
    svg.text(cur_x + 8, sy2 + 25, f"{op['sm120_speedup_vs_sm61']:.2f}\u00d7 vs sm_61",
             size=9.4, weight="700", fill=C_SM120_DARK, mono=True)

    tick_y = by + 254
    for s_tk in (0, 3, 6, 9, 12):
        tx = op_x0 + (s_tk / max_sec) * op_bw
        svg.line(tx, by + 116, tx, tick_y - 6, stroke=C_GRID, stroke_w=0.8, dash="2,2")
        svg.text(tx, tick_y + 4, f"{s_tk}s", size=9.5, fill=C_MUTED, anchor="middle", mono=True)

    ly = by + 276
    leg_positions = [(bx + 20, ly), (bx + 150, ly), (bx + 298, ly), (bx + 20, ly + 18), (bx + 150, ly + 18)]
    for (_key, lname, col), (lx, lyy) in zip(seg_colors, leg_positions):
        svg.rect(lx, lyy - 8, 10, 10, fill=col, rx=2)
        svg.text(lx + 14, lyy + 1, lname, size=9.5, fill=C_SUB)

    # Panel C (Bottom Full-Width): RTX 5090* hosted swangpu (0-diff hotfiles) vs swg-serve (warm solve-only)
    cx, cy, cw, ch = 24, 448, w - 48, 212
    svg.rect(cx, cy, cw, ch, fill=C_SURFACE, rx=10, stroke=C_GRID, stroke_w=1)
    t5_by_prof = {r["profile"]: r for r in gg["tenerife5_serve"]}
    t5 = [t5_by_prof[p] for p in REQUIRED_T5_PROFILES]
    min_sp = min(r["sm120_serve_speedup"] for r in t5)
    max_sp_t5 = max(r["sm120_serve_speedup"] for r in t5)
    svg.text(cx + 16, cy + 24,
             f"C. Five Coastal Basins (5k → 126k Active Points, RTX 5090*): Hosted swangpu (0-Diff Hotfiles) vs swg-serve Warm Solve ({min_sp:.0f}\u00d7–{max_sp_t5:.0f}\u00d7 Local Serial)",
             size=11.9, weight="700", fill=C_TEXT)

    card_w = 196
    card_gap = 12
    cx0 = cx + 18
    for idx, row in enumerate(t5):
        kx = cx0 + idx * (card_w + card_gap)
        ky = cy + 38
        svg.rect(kx, ky, card_w, 158, fill=C_BG, rx=8, stroke=C_BORDER, stroke_w=1)
        svg.text(kx + 12, ky + 20, row["profile"], size=12, weight="700", fill=C_TEXT)
        svg.text(kx + 12, ky + 35, f"{row['points']:,d} pts · {row['vram_gb']:.2f} GB", size=9.8, fill=C_SUB, mono=True)

        sp_max = 180.0
        bw_c = card_w - 24
        w_sw = max(6.0, (row["sm120_swangpu_speedup"] / sp_max) * bw_c)
        w_srv = max(6.0, (row["sm120_serve_speedup"] / sp_max) * bw_c)

        svg.text(kx + 12, ky + 55, f"swangpu e2e: {row['sm120_swangpu_s']:.2f}s ({row['sm120_swangpu_speedup']:.1f}\u00d7)",
                 size=9.4, weight="600", fill=C_SM61_DARK, mono=True)
        svg.rect(kx + 12, ky + 61, bw_c, 9, fill=C_ROW_ALT, rx=3)
        svg.rect(kx + 12, ky + 61, w_sw, 9, fill="url(#gradSm61)", rx=3)
        svg.text(kx + 12, ky + 81, "hotfile: 0 bit diffs vs serial",
                 size=8.6, weight="600", fill=C_SM61_DARK)

        svg.text(kx + 12, ky + 98, f"swg-serve solve: {row['sm120_serve_solve_s']:.3f}s",
                 size=9.4, weight="700", fill=C_SM120_DARK, mono=True)
        svg.rect(kx + 12, ky + 104, bw_c, 10, fill=C_ROW_ALT, rx=3)
        svg.rect(kx + 12, ky + 104, w_srv, 10, fill="url(#gradSm120)", rx=3)

        svg.rect(kx + 12, ky + 122, bw_c, 26, fill=C_GREEN_BG, rx=6, stroke=C_GREEN_BORDER, stroke_w=0.9)
        svg.text(kx + card_w / 2.0, ky + 139, f"{row['sm120_serve_speedup']:.1f}\u00d7 serial (solve-only)",
                 size=9.6, weight="700", fill=C_SM120_DARK, anchor="middle", mono=True)

    svg.footer([
        f"* {n120} ({hw120['arch']}, {hw120['vram_gb']:.1f} GB) runs use the development validation build (strict FP, 0 spills, 0 PTX), measured before the v2.0.0 {hw120['arch']} release promotion. {n61} ({hw61['arch']}) uses release binaries.",
        "Parity: single-run, P4 12× (24/24 MAT-5s), tenerife5 hosted swangpu hotfiles (5/5; separate swg-serve solve latency), and inverse anchors (30/30) verified 0 diffs vs serial SWAN 41.51.",
    ])
    return svg.render()


# ---------------------------------------------------------------------------
# Chart 4: Inverse Bathymetry & Batched Throughput (Scope-Separated!)
# ---------------------------------------------------------------------------
def build_inverse_bathymetry_throughput(data):
    w, h = 1120, 650
    inv = data["inverse_bathymetry_scaling"]
    svg = SvgBuilder(
        w, h,
        "SWAN_GPU Batched Kernel & Inverse Bathymetry Optimization Throughput",
        "Scope-separated kernel-only batch scaling (B=1..64) and full zero-disk-IO inverse bathymetry workflows (FIX-WD-5 B=64, TNF-MART-5 B=100).",
    )
    svg.header(
        "Batched Kernel & Inverse Bathymetry Optimization (Scope-Separated, [M/I])",
        "Kernel-only batch scaling (m1pos_bench) shown separately from full zero-disk-I/O inverse workflows (FullPhysEngine: cold + ICOND=4 warm + 11 ROI + finalists)",
    )

    # Panel A (Left): Scope-Separated Log-Log Throughput Plot
    ax, ay, aw, ah = 24, 92, 540, 492
    svg.rect(ax, ay, aw, ah, fill=C_SURFACE, rx=10, stroke=C_GRID, stroke_w=1)
    svg.text(ax + 16, ay + 24, "A. Measured Speedup vs Batch Size B (Distinct Scopes)", size=12.8, weight="700", fill=C_TEXT)
    svg.text(ax + 16, ay + 42, "Lines connect same-scope kernel runs; full inverse workflows plotted as squares", size=10.1, fill=C_SUB)

    px0, py0, pw, ph = ax + 64, ay + 60, aw - 92, ah - 150

    def map_x(b_val):
        return px0 + (math.log10(float(b_val)) / 2.15) * pw

    def map_y(sp_val):
        u = (math.log10(float(sp_val)) - 1.0) / 2.15
        return py0 + ph - u * ph

    y_50 = map_y(50.0)
    svg.rect(px0, py0, pw, y_50 - py0, fill=C_GREEN_BG, opacity=0.50)
    svg.text(px0 + 8, py0 + 16, "High-Throughput Regime (≥ 50× serial-equiv [I])",
             size=9.6, weight="700", fill=C_SM120_DARK, anchor="start")

    for b_tk in (1, 8, 64, 100):
        tx = map_x(b_tk)
        svg.line(tx, py0, tx, py0 + ph, stroke=C_GRID, stroke_w=1, dash="3,3")
        svg.text(tx, py0 + ph + 16, f"B={b_tk}", size=10, weight="600", fill=C_SUB, anchor="middle", mono=True)
    for sp_tk in (10, 25, 50, 100, 250, 500, 1000):
        ty = map_y(sp_tk)
        svg.line(px0, ty, px0 + pw, ty, stroke=C_GRID, stroke_w=1, dash="3,3" if sp_tk > 10 else None)
        svg.text(px0 - 8, ty + 4, f"{sp_tk}\u00d7", size=10, fill=C_MUTED, anchor="end", mono=True)

    svg.rect(px0, py0, pw, ph, fill="none", stroke=C_BORDER, stroke_w=1.2)
    svg.text(px0 + pw / 2.0, py0 + ph + 34, "Parallel Batch Size B", size=11, weight="600", fill=C_TEXT, anchor="middle")
    svg.text(ax + 18, py0 + ph / 2.0, "Speedup vs Serial / Serial-Equiv [I]", size=10.8, weight="600", fill=C_TEXT, anchor="middle", rotate=-90)

    kpts = inv["kernel_scaling_points"]

    def get_k(series, gpu, b):
        for p in kpts:
            if p["series"] == series and p["gpu"] == gpu and p["B"] == b:
                return p
        raise ValueError(f"missing kernel point {series} {gpu} B={b}")

    # 1. Kernel-only B=1 -> B=8 distinct-forcing lines (Canairy Parent & Haringvliet01)
    for sname, gpu, col, dash in (
        ("Canairy Parent (48k, NoDia)", "sm_120", C_SM120, None),
        ("Canairy Parent (48k, NoDia)", "sm_61", C_SM61, None),
        ("Haringvliet01 (5.2k, DIA)", "sm_120", "#0D9488", "4,3"),
        ("Haringvliet01 (5.2k, DIA)", "sm_61", "#0284C7", "4,3"),
    ):
        p1 = get_k(sname, gpu, 1)
        p8 = get_k(sname, gpu, 8)
        c1 = (map_x(1), map_y(p1["speedup"]))
        c8 = (map_x(8), map_y(p8["speedup"]))
        svg.polyline([c1, c8], stroke=col, stroke_w=2.3 if dash is None else 1.7, dash=dash)
        for pt, (cx_p, cy_p) in ((p1, c1), (p8, c8)):
            svg.circle(cx_p, cy_p, 4.0 if dash is None else 3.4, fill=col if dash is None else C_BG, stroke=col, stroke_w=1.7)

    # Dashed extension to B=64 single-forcing repeat kernel point (distinct diamond marker!)
    cp8_120 = get_k("Canairy Parent (48k, NoDia)", "sm_120", 8)
    cp64_120 = get_k("Canairy Parent (48k, NoDia)", "sm_120", 64)
    c8_120 = (map_x(8), map_y(cp8_120["speedup"]))
    c64_120 = (map_x(64), map_y(cp64_120["speedup"]))
    svg.polyline([c8_120, c64_120], stroke=C_SM120, stroke_w=1.8, dash="6,4")
    svg.diamond(c64_120[0], c64_120[1], 5.6, fill=C_SM120, stroke=C_SM120_DARK, stroke_w=1.5)

    # Labels for kernel points derived dynamically from JSON (zero hardcoded literals, zero overlap)
    cp1_120 = get_k("Canairy Parent (48k, NoDia)", "sm_120", 1)
    cp8_61 = get_k("Canairy Parent (48k, NoDia)", "sm_61", 8)
    har8_120 = get_k("Haringvliet01 (5.2k, DIA)", "sm_120", 8)
    svg.text(map_x(1) + 8, map_y(cp1_120["speedup"]) + 13, f"{_fmt_x(cp1_120['speedup'])} [{cp1_120['ratio_tag']}]",
             size=9.2, weight="700", fill=C_SM120, mono=True)
    svg.text(map_x(8) - 8, map_y(cp8_120["speedup"]) - 9, f"{_fmt_x(cp8_120['speedup'])} [{cp8_120['ratio_tag']}]",
             size=9.2, weight="700", fill=C_SM120, anchor="end", mono=True)
    svg.text(c64_120[0] - 10, c64_120[1] + 4,
             f"{_fmt_x(cp64_120['speedup'])} [{cp64_120['ratio_tag']}] ({cp64_120['ms_per_case']:.0f}ms, 64\u00d7 1-forcing)",
             size=9.1, weight="700", fill=C_SM120_DARK, anchor="end", mono=True)
    svg.text(map_x(8) - 8, map_y(har8_120["speedup"]) + 3, f"{_fmt_x(har8_120['speedup'])} [{har8_120['ratio_tag']}] Har",
             size=8.8, weight="600", fill="#0D9488", anchor="end", mono=True)
    svg.text(map_x(8) + 8, map_y(cp8_61["speedup"]) - 4, f"{_fmt_x(cp8_61['speedup'])} [{cp8_61['ratio_tag']}]",
             size=9.0, weight="700", fill=C_SM61_DARK, mono=True)

    # 2. Full Inverse Workflows (Standalone Square Markers — NOT connected to B=1!)
    wf_styles = {
        "mart_b100_sm120": (C_INDIGO, True, -9, -9, "end", True, "MART B=100"),
        "mart_b100_sm61": (C_INDIGO, False, -9, 14, "end", False, "MART B=100"),
        "fix_b64_sm120": (C_AMBER, True, -9, -9, "end", True, "FIX B=64"),
        "fix_b64_sm61": (C_AMBER, False, -9, 14, "end", False, "FIX B=64"),
    }
    wp_by_id = {wp["id"]: wp for wp in inv["full_workflow_points"]}
    for wpid in REQUIRED_WP_IDS:
        wp = wp_by_id[wpid]
        col, solid, dx, dy, anc, show_w, short_name = wf_styles[wpid]
        wx, wy = map_x(wp["B"]), map_y(wp["speedup"])
        lbl = f"{short_name}: {_fmt_x(wp['speedup'])} [{wp['ratio_tag']}]"
        if show_w:
            lbl += f" ({_fmt_s(wp['wall_s'])})"
        svg.square(wx, wy, 4.8, fill=col if solid else C_BG, stroke=col, stroke_w=2.0)
        svg.text(wx + dx, wy + dy, lbl, size=9.2, weight="700", fill=col, anchor=anc, mono=True)

    # Clear 2-column scope legend at bottom of Panel A
    ly0 = py0 + ph + 48
    svg.line(ax + 18, ly0 - 3, ax + 36, ly0 - 3, stroke=C_SM120, stroke_w=2.3)
    svg.circle(ax + 27, ly0 - 3, 2.8, fill=C_SM120, stroke=C_SM120, stroke_w=1.2)
    svg.text(ax + 42, ly0, "Kernel B=1→8 (Canairy: 5090* / 1080 Ti)", size=8.8, fill=C_SUB)

    svg.diamond(ax + 286, ly0 - 3, 4.2, fill=C_SM120, stroke=C_SM120_DARK, stroke_w=1.2)
    svg.text(ax + 296, ly0, "Kernel B=64 repeat forcing (5090*)", size=8.8, fill=C_SUB)

    svg.line(ax + 18, ly0 + 13, ax + 36, ly0 + 13, stroke="#0D9488", stroke_w=1.7, dash="4,3")
    svg.circle(ax + 27, ly0 + 13, 2.6, fill=C_BG, stroke="#0D9488", stroke_w=1.4)
    svg.text(ax + 42, ly0 + 16, "Kernel B=1→8 (Har DIA: 5090* / 1080 Ti)", size=8.8, fill=C_SUB)

    svg.square(ax + 286, ly0 + 13, 3.6, fill=C_INDIGO, stroke=C_INDIGO, stroke_w=1.5)
    svg.text(ax + 296, ly0 + 16, "Full inverse wf: solid=5090*, open=1080 Ti", size=8.8, fill=C_SUB)

    svg.text(ax + 18, ly0 + 31, "Note: B=8 parity vs ref GPU (sm_61) / 8 unique CRCs (sm_120); inverse workflows include full cold+warm+ROI+finalists.", size=8.3, fill=C_MUTED)

    # Panel B (Right): Zero-Disk-I/O Full-Workflow Turnaround & Phase Breakdown
    bx, by, bw, bh = 580, 92, 516, 492
    svg.rect(bx, by, bw, bh, fill=C_SURFACE, rx=10, stroke=C_GRID, stroke_w=1)
    svg.text(bx + 16, by + 24, "B. Full Inverse Workflow Turnaround (Cold + Warm + 11 ROI + Finalists)", size=12.4, weight="700", fill=C_TEXT)
    svg.text(bx + 16, by + 42, "On-GPU bathymetry updates · Zero disk I/O · Base cold finalist verified vs serial", size=10.1, fill=C_SUB)

    wf_by_id = {wf["id"]: wf for wf in inv["workflows"]}
    wf_fix = wf_by_id["fix_b64"]
    wf_mart = wf_by_id["mart_b100"]
    wfs = [wf_fix, wf_mart]
    card_ys = (by + 56, by + 260)

    for wf, wy in zip(wfs, card_ys):
        svg.rect(bx + 14, wy, bw - 28, 190, fill=C_BG, rx=8, stroke=C_BORDER, stroke_w=1)
        svg.text(bx + 26, wy + 22, wf["label"], size=12.2, weight="700", fill=C_TEXT)
        svg.rect(bx + bw - 190, wy + 8, 162, 20, fill=C_GREEN_BG, rx=10, stroke=C_GREEN_BORDER, stroke_w=0.9)
        svg.text(bx + bw - 109, wy + 21.5, f"Anchors: {wf['parity_anchors']}", size=9.1, weight="700", fill=C_SM120_DARK, anchor="middle", mono=True)

        ser_s = wf["serial_equiv_s"]
        s61_s = wf["sm61"]["wall_s"]
        s120_s = wf["sm120"]["wall_s"]
        max_l = math.log10(ser_s)
        bar_x = bx + 150
        bar_w_max = bw - 294
        ser_unit = f"{ser_s / 3600.0:.2f} h" if ser_s >= 3600.0 else f"{ser_s / 60.0:.1f} min"

        for r_i, (r_lbl, r_val, r_col, r_note) in enumerate((
            ("Serial Equiv. [I]", ser_s, "#94A3B8", f"{ser_s:,.0f} s ({ser_unit})"),
            ("GTX 1080 Ti (sm_61)", s61_s, "url(#gradSm61)", f"{s61_s + 1e-9:.2f} s ({wf['sm61']['speedup_wall']:.1f}\u00d7)"),
            ("RTX 5090 (sm_120*)", s120_s, "url(#gradSm120)", f"{s120_s + 1e-9:.2f} s ({wf['sm120']['speedup_wall']:.1f}\u00d7)"),
        )):
            ry = wy + 38 + r_i * 25
            svg.text(bar_x - 8, ry + 13, r_lbl, size=10.2, weight="600" if r_i > 0 else "400", fill=C_TEXT, anchor="end")
            frac = max(0.08, math.log10(max(r_val, 1.0)) / max(max_l, 1e-6))
            svg.rect(bar_x, ry + 2, bar_w_max, 14, fill=C_ROW_ALT, rx=3)
            svg.rect(bar_x, ry + 2, frac * bar_w_max, 14, fill=r_col, rx=3)
            svg.text(bar_x + bar_w_max + 8, ry + 13, r_note, size=9.8, weight="700" if r_i == 2 else "600",
                     fill=C_SM120_DARK if r_i == 2 else (C_SM61_DARK if r_i == 1 else C_SUB), mono=True)

        m = wf["sm120"]
        py_s = wy + 122
        svg.text(bx + 26, py_s,
                 f"RTX 5090* phases ({m['waves']} wave{'s' if m['waves'] > 1 else ''}, {m['vram_delta_gb'] + 1e-9:.2f} GB VRAM delta, {wf['roi_fields']} ROI fields):",
                 size=9.5, weight="700", fill=C_SUB)
        total_w = m["wall_s"]
        host_other = max(0.0, total_w - (m["cold_s"] + m["warm_s"] + m["update_s"] + m["roi_s"] + m["finalist_s"]))
        segs = [
            (m["cold_s"], C_SM120),
            (m["warm_s"], C_SM61),
            (m["finalist_s"], C_INDIGO),
            (m["update_s"] + m["roi_s"], C_AMBER),
            (host_other, "#CBD5E1"),
        ]
        sx = bx + 26
        sbw = bw - 52
        svg.rect(sx, py_s + 8, sbw, 16, fill=C_ROW_ALT, rx=3)
        for sval, scol in segs:
            sw = (sval / total_w) * sbw
            if sw >= 1.2:
                svg.rect(sx, py_s + 8, sw, 16, fill=scol)
                sx += sw
        svg.text(
            bx + 26, py_s + 39,
            f"Cold: {m['cold_s']:.2f}s ({m['speedup_cold_gpu']:.0f}\u00d7 [I]) · Warm: {m['warm_s']:.2f}s · "
            f"Upd: {m['update_s']*1000:.0f}ms · ROI: {m['roi_s']*1000:.0f}ms · Fin: {m['finalist_s']:.2f}s",
            size=9.0, fill=C_SUB, mono=True,
        )
        svg.text(bx + 26, py_s + 54, f"Finalists: {wf['finalist_note']}", size=8.9, fill=C_MUTED)

    svg.rect(bx + 14, by + 458, bw - 28, 24, fill=C_BLUE_BG, rx=6, stroke=C_BLUE_BORDER, stroke_w=0.9)
    svg.text(bx + bw / 2.0, by + 474,
             f"Direct VRAM ROI extraction ({wf_fix['roi_fields']} fields): {wf_fix['sm120']['roi_s']*1000:.0f} ms (FIX-WD-5 B={wf_fix['cases']}) & {wf_mart['sm120']['roi_s']*1000:.0f} ms (TNF-MART-5 B={wf_mart['cases']}) · Zero disk I/O",
             size=9.7, weight="700", fill=C_SM61_DARK, anchor="middle")

    hw120 = data["gpu_generation_scaling"]["hardware"]["sm_120"]
    n120 = hw120["name"].replace("NVIDIA GeForce ", "")
    svg.footer([
        f"* {n120} ({hw120['arch']}, {hw120['vram_gb']:.1f} GB) numbers are from the development validation build (strict FP, 0 spills), measured before the v2.0.0 {hw120['arch']} release promotion.",
        "VRAM deltas reported consistently in decimal GB (10⁹ B). Derived ratios vs serial equivalents labeled [I]; zero synthetic/interpolated points.",
    ])
    return svg.render()



# ---------------------------------------------------------------------------
# Chart 0 (HERO / title chart): peak VRAM-saturated batch parallelism vs serial SWAN 41.51
# Data: docs/site/data/benchmarks.json "hero_vram" (written ONLY by --ingest-hero from a strict, passing
# tools/bench_hero_vram.py receipt; a card without a receipt stays "pending" [U] and is never drawn as data).
# ---------------------------------------------------------------------------
BENCH_PATH = os.path.join(SITE_DIR, "data", "benchmarks.json")
HERO_STEM = "hero_vram_batch_scaling"
HERO_CARDS = ("sm_61", "sm_120")
HERO_COLOR = {"sm_61": "#0369A1", "sm_120": "#C2410C"}   # dataviz validator: PASS (normal dE 29.2, CVD dE 20.1)
HERO_POINT_KEYS = ("batch", "executor", "median_s", "per_case_s", "cases_per_s", "speedup_vs_serial", "vram_peak_mib",
                   "vram_pct_total", "crc_match")
HERO_GPU_NAME = {"sm_61": "GTX 1080 Ti", "sm_120": "RTX 5090"}
# cross-host serial builds attested against the pinned oracle (same tarball + patches, verified bit-identical outputs)
HERO_SERIAL_ATTEST = {
    "013bcd2ff6790cac4a2f1ed8a685b636341ba6b9cb18a9721e255c67a873f440": "53/53 outputs byte-identical to pinned",
}


def _pos_num(x):
    return is_exact_num(x) and math.isfinite(float(x)) and float(x) > 0


HEX40_RE = re.compile(r"^[0-9a-f]{40}$")
CRC32_RE = re.compile(r"^[0-9a-f]{8}$")
HERO_REL_TOL = 1e-9   # derived values are recomputed from their inputs; only float repr round-off is tolerated


def _close(x, want):
    return is_exact_num(x) and math.isfinite(float(x)) and abs(float(x) - want) <= HERO_REL_TOL * max(1.0, abs(want))


def _check_point_arithmetic(p, serial_wall_s, total_mib, where):
    """every derived number of a hero point is recomputed from median_s, batch, serial wall and card VRAM"""
    b, med = p["batch"], p["median_s"]
    if not (is_exact_int(b) and b >= 1 and _pos_num(med)):
        raise ValueError(f"{where}: B={b!r}: batch / median_s")
    per_case = med / b
    checks = (("per_case_s", per_case), ("cases_per_s", b / med), ("speedup_vs_serial", serial_wall_s / per_case),
              ("vram_pct_total", 100.0 * p["vram_peak_mib"] / total_mib))
    for k, want in checks:
        if not _close(p.get(k), want):
            raise ValueError(f"{where}: B={b}: {k}={p.get(k)!r} does not reconcile (recomputed {want!r})")
    if not (is_exact_int(p.get("crc_match")) and p["crc_match"] == b):
        raise ValueError(f"{where}: B={b}: crc_match {p.get('crc_match')!r} != batch")


def _check_identity(rec):
    """A1: the receipt comes from a clean immutable snapshot (bench_hero_vram.py judge_identity, recorded at start, end and
    in the locked GPU child); a dirty or drifting identity can never be published"""
    ids = [rec.get(k) for k in ("identity", "identity_end")]
    for nm, d in zip(("identity", "identity_end"), ids):
        if not isinstance(d, dict):
            raise ValueError(f"hero receipt: {nm} missing")
        if d.get("git_dirty") is not False:
            raise ValueError(f"hero receipt: {nm}.git_dirty is {d.get('git_dirty')!r} (must be False: clean detached snapshot)")
        if not HEX40_RE.match(str(d.get("git_head"))):
            raise ValueError(f"hero receipt: {nm}.git_head")
        if not (HEX64_RE.match(str(d.get("tool_sha256"))) and d.get("tool_sha256") == d.get("tool_sha256_at_import")):
            raise ValueError(f"hero receipt: {nm}.tool_sha256 differs from the code that ran")
    for k in ("git_head", "tool_sha256", "m1pos_bench_sha256", "m1pos_lockstep_sha256"):
        if ids[0].get(k) != ids[1].get(k):
            raise ValueError(f"hero receipt: identity.{k} changed during the run")
    ch = rec.get("identity_locked_child")
    if not (isinstance(ch, dict) and ch.get("lock_held") is True and ch.get("tool_sha256") == ids[0]["tool_sha256"]
            and ch.get("git_head") == ids[0]["git_head"]):
        raise ValueError("hero receipt: the locked GPU child identity is missing or differs")
    if rec.get("identity_problems") != []:
        raise ValueError(f"hero receipt: identity_problems {rec.get('identity_problems')!r}")
    return ids[0]


def hero_card_from_receipt(rec, receipt_sha256):
    """public projection of a tools/bench_hero_vram.py receipt (schema swg-hero-vram/1); refuses anything not PASS, any
    dirty / drifting identity and any derived number that does not reconcile with its inputs"""
    if not (isinstance(rec, dict) and rec.get("schema") == "swg-hero-vram/1"):
        raise ValueError("hero receipt: schema != swg-hero-vram/1")
    if rec.get("pass") is not True:
        raise ValueError("hero receipt: pass is not True")
    gate = rec.get("gate") or {}
    for k in ("clean_immutable_snapshot", "gpu_idle_under_lock", "lockstep_zero_diffs_vs_serial",
              "all_batches_crc_equal_reference", "saturated_vram_pct_ge_min"):
        if gate.get(k) is not True:
            raise ValueError(f"hero receipt: gate.{k} is not True")
    ident = _check_identity(rec)
    lk = rec.get("lockstep") or {}
    if not (lk.get("ok") is True and all(is_exact_int(lk.get(k)) and lk.get(k) == 0
                                         for k in ("sweep_ac2_diffs", "final_ac2_diffs", "final_compda_diffs"))):
        raise ValueError("hero receipt: lockstep is not 0 diffs vs serial")
    if not CRC32_RE.match(str(lk.get("final_ac2_crc32"))):
        raise ValueError(f"hero receipt: lockstep final_ac2_crc32 {lk.get('final_ac2_crc32')!r} is not a CRC-32")
    ser = rec.get("serial") or {}
    if not (_pos_num(ser.get("wall_s")) and is_exact_int(ser.get("iterations")) and ser["iterations"] > 0
            and HEX64_RE.match(str(ser.get("exe_sha256")))):
        raise ValueError("hero receipt: serial reference incomplete")
    if not (is_exact_int(lk.get("iterations")) and lk["iterations"] == ser["iterations"]
            and is_exact_int(lk.get("sweeps_checked")) and lk["sweeps_checked"] == 4 * ser["iterations"]):
        raise ValueError("hero receipt: lockstep iterations / sweeps_checked != serial iterations / 4*iterations")
    gpu = rec.get("gpu") or {}
    arch = gpu.get("arch")
    if arch not in HERO_CARDS:
        raise ValueError(f"hero receipt: arch {arch!r} not in {HERO_CARDS}")
    if not (is_exact_int(gpu.get("total_mib")) and gpu["total_mib"] > 0):
        raise ValueError("hero receipt: gpu.total_mib")
    if not (gpu.get("lock_held") is True and (gpu.get("idle_check") or {}).get("idle") is True
            and (gpu.get("idle_check") or {}).get("foreign_compute_apps") == []):
        raise ValueError("hero receipt: GPU not proven idle under the held lock")
    pts = []
    for p in rec.get("points") or []:
        if p.get("ok") is not True:
            raise ValueError("hero receipt: a failed point")
        q = {k: p.get(k) for k in HERO_POINT_KEYS}
        q["executor"] = "%s/%s" % (p.get("executor"), p.get("mapping"))
        if q["executor"] not in ("graph/hybrid", "queue/cta", "levels/cta", "levels/warp", "graph/cta", "queue/warp"):
            raise ValueError(f"hero receipt: executor {q['executor']!r}")
        if not (is_exact_int(q["batch"]) and q["batch"] >= 1 and is_exact_int(q["crc_match"]) and q["crc_match"] == q["batch"]
                and all(_pos_num(q[k]) for k in HERO_POINT_KEYS if k not in ("batch", "crc_match", "vram_peak_mib", "executor"))
                and is_exact_int(q["vram_peak_mib"]) and q["vram_peak_mib"] > 0
                and is_exact_int(p.get("crc_mismatches")) and p["crc_mismatches"] == 0
                and is_exact_int(p.get("iterations_per_case")) and p["iterations_per_case"] == ser["iterations"]):
            raise ValueError(f"hero receipt: malformed point {q}")
        _check_point_arithmetic(q, float(ser["wall_s"]), gpu["total_mib"], "hero receipt")
        pts.append(q)
    if len(pts) < 2 or [p["batch"] for p in pts] != sorted({p["batch"] for p in pts}) or pts[0]["batch"] != 1:
        raise ValueError("hero receipt: points must start at B=1, strictly increasing, >= 2 points")
    # R4 P2-3: CRCs are captured on the FINAL timed repeat of each batch; every repeat is timed. Publish both counts.
    runs = rec.get("runs")
    if not (is_exact_int(runs) and runs >= 1
            and all(isinstance(p.get("runs_s"), list) and len(p["runs_s"]) == runs for p in rec["points"])):
        raise ValueError("hero receipt: runs missing or a point's runs_s length differs from runs")
    timed = (rec.get("summary") or {}).get("total_cases_solved_timed")
    if not (is_exact_int(timed) and timed == runs * sum(p["batch"] for p in pts)):
        raise ValueError(f"hero receipt: summary.total_cases_solved_timed={timed!r} != runs * sum(batch)")
    best = max(pts, key=lambda p: p["cases_per_s"])
    sat = pts[-1]
    sm = rec.get("summary") or {}
    for k, want in (("peak_throughput_batch", best["batch"]), ("peak_speedup_vs_serial", best["speedup_vs_serial"]),
                    ("peak_cases_per_s", best["cases_per_s"]), ("saturated_batch", sat["batch"]),
                    ("saturated_vram_pct_total", sat["vram_pct_total"]), ("saturated_vram_peak_mib", sat["vram_peak_mib"]),
                    ("b1_speedup_vs_serial", pts[0]["speedup_vs_serial"]), ("crc_mismatches_total", 0),
                    ("serial_wall_s", ser["wall_s"]), ("gpu_total_mib", gpu["total_mib"])):
        if sm.get(k) != want:
            raise ValueError(f"hero receipt: summary.{k}={sm.get(k)!r} does not reconcile with the points ({want!r})")
    if (gate.get("saturated_vram_pct_ge_min") is True and not (is_exact_num(gate.get("min_vram_pct"))
                                                              and sat["vram_pct_total"] >= gate["min_vram_pct"])):
        raise ValueError("hero receipt: gate.saturated_vram_pct_ge_min does not reconcile with the saturated point")
    return {
        "status": "measured", "label": "[M]", "gpu": gpu.get("name"), "arch": arch, "total_mib": gpu.get("total_mib"),
        "case": rec.get("case"), "executor": rec.get("executor"), "mapping": rec.get("mapping"),
        "serial_wall_s": float(ser["wall_s"]), "serial_iterations": ser["iterations"], "serial_exe_sha256": ser["exe_sha256"],
        "serial_pinned": ser.get("pinned") is True, "lockstep_final_ac2_crc32": lk.get("final_ac2_crc32"),
        "lockstep_sweeps_checked": lk.get("sweeps_checked"), "reference_mode": lk.get("mode", "savepoint"), "points": pts,
        "peak_batch": best["batch"], "peak_speedup_vs_serial": best["speedup_vs_serial"], "peak_cases_per_s": best["cases_per_s"],
        "b1_speedup_vs_serial": pts[0]["speedup_vs_serial"], "saturated_batch": sat["batch"],
        "saturated_vram_pct_total": sat["vram_pct_total"], "saturated_vram_peak_mib": sat["vram_peak_mib"],
        "cases_verified": sum(p["batch"] for p in pts), "cases_timed_solves": timed, "timed_runs_per_batch": runs,
        "crc_check_scope": HERO_CRC_SCOPE, "crc_mismatches": 0,
        "receipt_sha256": receipt_sha256, "receipt_utc": rec.get("utc"),
        "source_commit": ident["git_head"], "source_git_dirty": False, "gpu_idle_under_lock": True,
        "gpu_used_mib_idle": (gpu.get("idle_check") or {}).get("used_mib_idle"),
    }


HERO_CRC_SCOPE = "final timed repeat per batch size"
HERO_CARD_KEYS = frozenset((
    "status", "label", "gpu", "arch", "total_mib", "case", "executor", "mapping", "serial_wall_s", "serial_iterations",
    "serial_exe_sha256", "serial_pinned", "lockstep_final_ac2_crc32", "lockstep_sweeps_checked", "reference_mode", "points",
    "peak_batch", "peak_speedup_vs_serial", "peak_cases_per_s", "b1_speedup_vs_serial", "saturated_batch",
    "saturated_vram_pct_total", "saturated_vram_peak_mib", "cases_verified", "cases_timed_solves", "timed_runs_per_batch",
    "crc_check_scope", "crc_mismatches", "receipt_sha256", "receipt_utc", "source_commit", "source_git_dirty", "gpu_idle_under_lock", "gpu_used_mib_idle"))


def validate_hero_section(h):
    """benchmarks.json hero_vram: a pending card is [U] without data; a measured card must be the exact projection of a
    clean, passing receipt: clean source commit, idle GPU under the lock, every derived number reconciles"""
    if not isinstance(h, dict) or set(h.get("cards", {})) != set(HERO_CARDS):
        raise ValueError("benchmarks.json hero_vram: cards must be exactly sm_61 + sm_120")
    measured = 0
    for arch in HERO_CARDS:
        c = h["cards"][arch]
        if c.get("status") == "pending":
            if c.get("label") != "[U]" or set(c) != {"status", "label"}:
                raise ValueError(f"hero_vram {arch}: a pending card is [U] and carries no data")
            continue
        if c.get("status") != "measured" or c.get("label") != "[M]" or c.get("arch") != arch:
            raise ValueError(f"hero_vram {arch}: status/label/arch")
        if set(c) != HERO_CARD_KEYS:
            raise ValueError(f"hero_vram {arch}: card keys {sorted(set(c) ^ HERO_CARD_KEYS)} differ from a receipt projection")
        if not HEX64_RE.match(str(c.get("receipt_sha256"))):
            raise ValueError(f"hero_vram {arch}: receipt_sha256")
        if c.get("source_git_dirty") is not False or not HEX40_RE.match(str(c.get("source_commit"))):
            raise ValueError(f"hero_vram {arch}: not from a clean source commit (source_git_dirty / source_commit)")
        if c.get("gpu_idle_under_lock") is not True:
            raise ValueError(f"hero_vram {arch}: GPU not proven idle under the lock")
        if not (is_exact_int(c.get("total_mib")) and c["total_mib"] > 0 and _pos_num(c.get("serial_wall_s"))
                and is_exact_int(c.get("serial_iterations")) and c["serial_iterations"] > 0):
            raise ValueError(f"hero_vram {arch}: total_mib / serial_wall_s / serial_iterations")
        if c.get("lockstep_sweeps_checked") != 4 * c["serial_iterations"]:
            raise ValueError(f"hero_vram {arch}: lockstep_sweeps_checked != 4 * serial_iterations")
        if not CRC32_RE.match(str(c.get("lockstep_final_ac2_crc32"))):
            raise ValueError(f"hero_vram {arch}: lockstep_final_ac2_crc32 is not a CRC-32")
        pts = c.get("points")
        if not (isinstance(pts, list) and len(pts) >= 2 and all(isinstance(p, dict) for p in pts) and pts[0].get("batch") == 1
                and [p.get("batch") for p in pts] == sorted({p.get("batch") for p in pts})):
            raise ValueError(f"hero_vram {arch}: points")
        for p in pts:
            if set(p) != set(HERO_POINT_KEYS):
                raise ValueError(f"hero_vram {arch}: point keys")
            if not (is_exact_int(p["vram_peak_mib"]) and p["vram_peak_mib"] > 0):
                raise ValueError(f"hero_vram {arch}: vram_peak_mib")
            _check_point_arithmetic(p, float(c["serial_wall_s"]), c["total_mib"], f"hero_vram {arch}")
        best = max(pts, key=lambda p: p["cases_per_s"])
        sat = pts[-1]
        for k, want in (("peak_batch", best["batch"]), ("peak_speedup_vs_serial", best["speedup_vs_serial"]),
                        ("peak_cases_per_s", best["cases_per_s"]), ("b1_speedup_vs_serial", pts[0]["speedup_vs_serial"]),
                        ("saturated_batch", sat["batch"]), ("saturated_vram_pct_total", sat["vram_pct_total"]),
                        ("saturated_vram_peak_mib", sat["vram_peak_mib"]), ("cases_verified", sum(p["batch"] for p in pts)),
                        ("crc_mismatches", 0)):
            if c.get(k) != want:
                raise ValueError(f"hero_vram {arch}: summary {k}={c.get(k)!r} does not reconcile with points ({want!r})")
        runs = c.get("timed_runs_per_batch")
        if not (is_exact_int(runs) and runs >= 1 and is_exact_int(c.get("cases_timed_solves"))
                and c["cases_timed_solves"] == runs * c["cases_verified"]):
            raise ValueError(f"hero_vram {arch}: cases_timed_solves={c.get('cases_timed_solves')!r} != "
                             f"timed_runs_per_batch={runs!r} * cases_verified")
        if c.get("crc_check_scope") != HERO_CRC_SCOPE:
            raise ValueError(f"hero_vram {arch}: crc_check_scope must be {HERO_CRC_SCOPE!r}")
        measured += 1
    if measured == 0:
        raise ValueError("hero_vram: no measured card")


def hero_markdown_table(card):
    """the public hero table (README, benchmarks.md, user-manual.md, llms-full.txt) generated from a measured card;
    check_docs.py requires every copy to equal this text"""
    rows = ["| B | executor | GPU solve wall | per case | cases / s | speedup vs serial | VRAM (process peak) | CRC = reference |",
            "|---:|---|---:|---:|---:|---:|---:|---:|"]
    for p in card["points"]:
        rows.append(f"| `{p['batch']}` | `{p['executor']}` | `{p['median_s']:.2f} s` | `{p['per_case_s'] * 1000:.0f} ms` | "
                    f"`{p['cases_per_s']:.2f}` | **`{p['speedup_vs_serial']:.1f}\u00d7`** | `{p['vram_peak_mib']:,d} MiB` "
                    f"(`{p['vram_pct_total']:.1f} %`) | `{p['crc_match']}/{p['batch']}` |")
    return "\n".join(rows)


def hero_card_name(card):
    """'NVIDIA GeForce GTX 1080 Ti' -> 'GTX 1080 Ti' (the public bullet label)"""
    n = str(card.get("gpu") or card["arch"])
    for pre in ("NVIDIA ", "GeForce "):
        if n.startswith(pre):
            n = n[len(pre):]
    return n


def hero_crc_bullets(hero):
    """R6 P4-3: the EXACT canonical one-line CRC-verification bullet per measured hero card (plus the combined line when
    more than one card is measured), generated from benchmarks.json like hero_markdown_table; check_docs.py requires each
    line verbatim as a whole line of docs/site/user-manual.md -> {arch: line, ..., "combined": line}"""
    out, tv, tt, tm = {}, 0, 0, 0
    meas = [(a, hero["cards"][a]) for a in HERO_CARDS if (hero["cards"].get(a) or {}).get("status") == "measured"]
    for a, c in meas:
        if c.get("crc_check_scope") != HERO_CRC_SCOPE:
            raise ValueError(f"hero_vram {a}: crc_check_scope must be {HERO_CRC_SCOPE!r}")
        runs, v, t, mm = c["timed_runs_per_batch"], c["cases_verified"], c["cases_timed_solves"], c["crc_mismatches"]
        if not all(is_exact_int(x) and x >= 0 for x in (runs, v, t, mm)) or t != runs * v:
            raise ValueError(f"hero_vram {a}: inconsistent CRC counts")
        tv, tt, tm = tv + v, tt + t, tm + mm
        out[a] = (f"- **{hero_card_name(c)} (`{a}`) CRC verification:** each batch size is timed over `{runs}` timed repeats "
                  f"(`runs={runs}`); the per-case CRCs are captured on the **final timed repeat** at each batch size: "
                  f"`{v:,d}` CRC-verified copies across `{t:,d}` timed solves on `{a}`, `{mm}` CRC mismatches "
                  f"(peak `{c['peak_speedup_vs_serial']:.1f}\u00d7` at `B={c['peak_batch']}`, receipt sha256 "
                  f"`{c['receipt_sha256'][:12]}\u2026`).")
    if len(meas) > 1:
        out["combined"] = (f"Combined over both cards: `{tv:,d}` CRC-verified copies across `{tt:,d}` timed solves, "
                           f"`{tm}` CRC mismatches.")
    return out


def ingest_hero(receipt_path, bench_path):
    with open(receipt_path, "rb") as f:
        raw = f.read()
    rec = load_strict(receipt_path)
    card = hero_card_from_receipt(rec, hashlib.sha256(raw).hexdigest())
    bench = load_strict(bench_path)
    h = bench.setdefault("hero_vram", {})
    cards = h.setdefault("cards", {})
    for arch in HERO_CARDS:
        cards.setdefault(arch, {"status": "pending", "label": "[U]"})
    cards[card["arch"]] = card
    validate_hero_section(h)
    tmp = bench_path + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        json.dump(bench, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write("\n")
    os.replace(tmp, bench_path)
    return card


def build_hero_vram_batch_scaling(hero):
    validate_hero_section(hero)
    cards = hero["cards"]
    meas = [a for a in HERO_CARDS if cards[a]["status"] == "measured"]
    ref = cards[meas[0]]
    w, h = 1120, 640
    svg = SvgBuilder(
        w, h,
        "SWAN_GPU peak VRAM-saturated batch parallelism vs serial SWAN 41.51",
        "Measured throughput speedup and VRAM fill as one GPU solves B independent copies of a real SWAN deck; every copy "
        "bit-checked against the serial-verified reference.",
    )
    svg.header(
        "Fill the GPU: batch parallelism vs serial SWAN 41.51 [M]",
        f"{ref['case']} ({ref['serial_iterations']} iterations, full GEN3 physics) · B independent copies per launch set · "
        "speedup = serial wall on 1 CPU core / (GPU solve wall / B)",
    )
    # KPI tiles
    tiles = []
    for a in HERO_CARDS:
        c = cards[a]
        name = (c.get("gpu") or HERO_GPU_NAME[a]).replace("NVIDIA GeForce ", "")
        if c["status"] == "measured":
            tiles.append((a, f"{_fmt_x(c['peak_speedup_vs_serial'])}", f"{name} ({a}) peak, B={c['peak_batch']} [M]",
                          f"B=1: {_fmt_x(c['b1_speedup_vs_serial'])} · VRAM {c['saturated_vram_pct_total']:.0f}% at B={c['saturated_batch']}"))
        else:
            tiles.append((a, "awaiting receipt", f"{name} ({a}) [U]", "slot hero receipt not yet ingested; no number shown"))
    total_cases = sum(cards[a]["cases_verified"] for a in meas)
    tiles.append((None, "0", "CRC mismatches [M]", f"{total_cases:,d} batched copies vs serial-verified state"))
    tx, tw = 28, (w - 56 - 2 * 16) / 3.0
    for i, (a, big, lab, sub) in enumerate(tiles):
        x = tx + i * (tw + 16)
        svg.rect(x, 90, tw, 86, fill=C_SURFACE, rx=10, stroke=C_GRID)
        if a:
            svg.rect(x + 14, 104, 10, 10, fill=HERO_COLOR[a], rx=2)
        svg.text(x + (30 if a else 14), 114, lab, size=11.5, weight="700", fill=C_SUB)
        svg.text(x + 14, 148, big, size=28 if big != "awaiting receipt" else 22, weight="800", fill=C_TEXT)
        svg.text(x + 14, 168, sub, size=10.5, fill=C_MUTED)
    # panels: A speedup vs B, B VRAM % vs B (two charts, one axis each)
    allb = [p["batch"] for a in meas for p in cards[a]["points"]]
    bmax = max(allb)
    lmax = math.log2(bmax) if bmax > 1 else 1.0
    max_sp = max(p["speedup_vs_serial"] for a in meas for p in cards[a]["points"])
    sp_top = 50.0 * math.ceil(max_sp * 1.12 / 50.0)
    panels = [("A. Throughput speedup vs serial SWAN 41.51 (×, higher is faster)", "speedup_vs_serial", sp_top,
               lambda v: _fmt_x(v)),
              ("B. GPU memory filled (% of card VRAM, process peak)", "vram_pct_total", 100.0, lambda v: f"{v:.0f}%")]
    for pi, (title, key, top, fmt) in enumerate(panels):
        px, py, pw, ph = 24 + pi * 548, 192, 524, 360
        svg.rect(px, py, pw, ph, fill=C_BG, rx=10, stroke=C_GRID)
        svg.text(px + 16, py + 24, title, size=12.4, weight="700")
        x0, x1, y0, y1 = px + 58, px + pw - 22, py + ph - 42, py + 62
        nt = 5
        for k in range(nt + 1):
            v = top * k / nt
            yy = y0 - (y0 - y1) * k / nt
            svg.line(x0, yy, x1, yy, stroke=C_GRID, dash="3,3" if k else None)
            svg.text(x0 - 8, yy + 4, fmt(v) if key != "speedup_vs_serial" else f"{v:.0f}×", size=10, fill=C_MUTED, anchor="end", mono=True)
        xs = lambda b: x0 + (x1 - x0) * (math.log2(b) / lmax if lmax else 0)  # noqa: E731
        b = 1
        ticks = []
        while b <= bmax:
            ticks.append(b)
            b *= 2
        if bmax not in ticks:
            if xs(bmax) - xs(ticks[-1]) < 30:
                ticks.pop()
            ticks.append(bmax)
        for b in ticks:
            svg.text(xs(b), y0 + 16, str(b), size=10, fill=C_MUTED, anchor="middle", mono=True)
        svg.text((x0 + x1) / 2, y0 + 34, "batch size B (independent cases per GPU, log2 scale)", size=10.5, fill=C_SUB, anchor="middle")
        if key == "vram_pct_total":
            svg.line(x0, y0 - (y0 - y1) * 0.88, x1, y0 - (y0 - y1) * 0.88, stroke=C_MUTED, dash="6,4")
            svg.text(x0 + 6, y0 - (y0 - y1) * 0.88 - 6, "88% fill target", size=10, fill=C_MUTED, anchor="start")
        for a in meas:
            c = cards[a]
            pts = [(xs(p["batch"]), y0 - (y0 - y1) * min(1.0, p[key] / top)) for p in c["points"]]
            svg.polyline(pts, stroke=HERO_COLOR[a], stroke_w=2.4)
            ex0 = c["points"][0]["executor"]
            for (cx, cy), p in zip(pts, c["points"]):
                if p["executor"] == ex0:
                    svg.circle(cx, cy, 4.2, fill=HERO_COLOR[a], stroke=C_BG, stroke_w=2)
                else:   # fallback executor (first one refused at admission): hollow marker, named in the footer
                    svg.circle(cx, cy, 4.2, fill=C_BG, stroke=HERO_COLOR[a], stroke_w=2)
            lastp = c["points"][-1]
            lx, ly = pts[-1]
            if key == "speedup_vs_serial":
                best = max(range(len(c["points"])), key=lambda i: c["points"][i]["cases_per_s"])
                bx, by = pts[best]
                svg.text(bx, by - 12, f"{_fmt_x(c['points'][best]['speedup_vs_serial'])} @ B={c['points'][best]['batch']}",
                         size=11, weight="700", anchor="middle" if bx < x1 - 60 else "end")
                # B=1 labels: the two B=1 points sit a few px above the x axis, so each label goes where its own curve
                # leaves room (faster card: above its steep curve near B=1; slower card: in the gap above its flat curve)
                # in the card colour, clear of the x tick row and of the other label
                b1 = f"B=1: {_fmt_x(c['points'][0]['speedup_vs_serial'])}"
                if a == max(meas, key=lambda m: cards[m]["points"][0]["speedup_vs_serial"]) and len(meas) > 1:
                    svg.text(pts[0][0] + 4, y0 - 36, b1, size=10.5, weight="700", fill=HERO_COLOR[a])
                else:
                    svg.text(pts[0][0] + 100, y0 - 24, b1, size=10.5, weight="700", fill=HERO_COLOR[a])
            else:
                vl = f"{lastp['vram_pct_total']:.0f}% ({lastp['vram_peak_mib']:,d} MiB) @ B={lastp['batch']}"
                if lastp["batch"] == bmax and len(meas) > 1:
                    # largest batch sits at the right edge just under the fill target: label right-aligned above the
                    # dashed target line (the steep tail below it leaves no room for a label)
                    svg.text(x1, y0 - (y0 - y1) * 0.88 - 8, vl, size=11, weight="700", anchor="end", fill=HERO_COLOR[a])
                else:
                    # left of and below its own end point: its curve drops steeply to the left, the space below-left is free
                    svg.text(lx - 14, ly + 16, vl, size=11, weight="700", anchor="end", fill=HERO_COLOR[a])
        # legend (identity never color-alone: legend + direct labels)
        ly0 = py + 32
        for li, a in enumerate(HERO_CARDS):
            c = cards[a]
            lab = f"{(c.get('gpu') or HERO_GPU_NAME[a]).replace('NVIDIA GeForce ', '')} ({a})" + (" [M]" if c["status"] == "measured" else " awaiting receipt [U]")
            lx0 = x0 + 8 + li * 230
            if c["status"] == "measured":
                svg.line(lx0, ly0 + 6, lx0 + 18, ly0 + 6, stroke=HERO_COLOR[a], stroke_w=2.4)
                svg.circle(lx0 + 9, ly0 + 6, 3.6, fill=HERO_COLOR[a])
            else:
                svg.line(lx0, ly0 + 6, lx0 + 18, ly0 + 6, stroke=C_MUTED, stroke_w=1.4, dash="3,3")
            svg.text(lx0 + 24, ly0 + 10, lab, size=10.5, fill=C_SUB)
    foot = [
        f"Every point [M]: each of the B copies ended with the final-AC2 CRC-32 of the CUDA lockstep run that matched the pristine serial SWAN 41.51 "
        f"savepoint after all {ref['lockstep_sweeps_checked']} sweeps (0 diffs).",
        "Serial SWAN 41.51 (1 core) on each card's own host: " + "; ".join(
            f"{a} {'pinned build' if cards[a]['serial_pinned'] else 'cross-host attested build'} {cards[a]['serial_exe_sha256'][:12]}…"
            + (f" ({HERO_SERIAL_ATTEST[cards[a]['serial_exe_sha256']]})" if cards[a]['serial_exe_sha256'] in HERO_SERIAL_ATTEST else "")
            + f" {cards[a]['serial_wall_s']:.1f} s" for a in meas) + ".",
        "Receipts: tools/bench_hero_vram.py (schema swg-hero-vram/1), ingested by render_v2_charts.py --ingest-hero; a card without a receipt is shown as awaiting receipt [U].",
    ]
    fb = sorted({(p["executor"], a) for a in meas for p in cards[a]["points"] if p["executor"] != cards[a]["points"][0]["executor"]})
    if fb:
        ex0 = cards[meas[0]]["points"][0]["executor"]
        foot.insert(2, f"Filled markers: {ex0} executor; hollow markers: {', '.join(sorted({e for e, _ in fb}))} where {ex0} was refused at "
                       "admission (arena above its budget) - larger batches trade per-case speed for VRAM capacity.")
    svg.footer(foot)
    return svg.render()


def render_png_if_available(svg_path, png_path):
    magick = shutil.which("magick")
    if not magick:
        return False
    cmd = [
        magick, "-background", "white", "-density", "144", svg_path,
        "-strip", "-define", "png:exclude-chunk=tEXt,zTXt,iTXt,date,time",
        "-define", "png:compression-level=9", png_path,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    return res.returncode == 0 and os.path.isfile(png_path)


def verify_png_integrity(png_path):
    """Strict PNG grammar validator: signature, unique IHDR, consecutive IDAT, CRCs, zlib EOF, scanline filters, IEND."""
    with open(png_path, "rb") as f:
        raw = f.read()
    if len(raw) < 33 or raw[:8] != b"\x89PNG\r\n\x1a\n":
        raise RuntimeError(f"invalid or truncated PNG signature: {png_path}")
    pos = 8
    seen_ihdr = False
    seen_idat = False
    idat_closed = False
    seen_iend = False
    width = height = bit_depth = color_type = 0
    idat_chunks = bytearray()

    # Restrict admitted PNG color types to RGB (2) and RGBA (6) so indexed/grayscale without PLTE cannot slip through
    valid_bit_depths = {
        2: (8, 16),
        6: (8, 16),
    }

    while pos < len(raw):
        if pos + 12 > len(raw):
            raise RuntimeError(f"truncated PNG chunk header at offset {pos} in {png_path}")
        (length,) = struct.unpack(">I", raw[pos:pos + 4])
        ctype = raw[pos + 4:pos + 8]
        data_start = pos + 8
        data_end = data_start + length
        if data_end + 4 > len(raw):
            raise RuntimeError(f"truncated PNG chunk {ctype!r} payload in {png_path}")
        payload = raw[data_start:data_end]
        (crc_stored,) = struct.unpack(">I", raw[data_end:data_end + 4])
        crc_calc = zlib.crc32(ctype + payload) & 0xFFFFFFFF
        if crc_calc != crc_stored:
            raise RuntimeError(f"PNG CRC mismatch in chunk {ctype!r} of {png_path}")
        if ctype in (b"tEXt", b"zTXt", b"iTXt", b"tIME"):
            raise RuntimeError(f"forbidden PNG metadata chunk {ctype.decode('ascii')} in {png_path}")
        if not seen_ihdr:
            if ctype != b"IHDR" or length != 13:
                raise RuntimeError(f"PNG first chunk must be 13-byte IHDR in {png_path}")
            width, height, bit_depth, color_type, comp, filt, interlace = struct.unpack(">IIBBBBB", payload)
            if (width == 0 or height == 0 or comp != 0 or filt != 0 or interlace != 0 or
                    color_type not in valid_bit_depths or bit_depth not in valid_bit_depths[color_type]):
                raise RuntimeError(f"invalid PNG IHDR parameters in {png_path}")
            seen_ihdr = True
        elif ctype == b"IHDR":
            raise RuntimeError(f"duplicate PNG IHDR chunk in {png_path}")
        elif ctype == b"IDAT":
            if idat_closed:
                raise RuntimeError(f"non-consecutive PNG IDAT chunk in {png_path}")
            seen_idat = True
            idat_chunks.extend(payload)
        elif ctype == b"IEND":
            if length != 0:
                raise RuntimeError(f"non-empty PNG IEND chunk in {png_path}")
            seen_iend = True
            pos = data_end + 4
            break
        else:
            if seen_idat:
                idat_closed = True
        pos = data_end + 4

    if not seen_ihdr or not seen_iend:
        raise RuntimeError(f"incomplete PNG (IHDR={seen_ihdr}, IEND={seen_iend}) in {png_path}")
    if pos != len(raw):
        raise RuntimeError(f"trailing bytes ({len(raw) - pos} B) after PNG IEND in {png_path}")
    if not idat_chunks:
        raise RuntimeError(f"PNG has zero IDAT image bytes: {png_path}")

    decomp = zlib.decompressobj()
    decompressed = decomp.decompress(bytes(idat_chunks)) + decomp.flush()
    if not decomp.eof or decomp.unused_data:
        raise RuntimeError(f"corrupt or trailing-byte PNG zlib stream (eof={decomp.eof}, unused={len(decomp.unused_data)} B) in {png_path}")

    channels_map = {2: 3, 6: 4}
    ch = channels_map[color_type]
    row_bytes = (width * ch * bit_depth + 7) // 8
    stride = 1 + row_bytes
    expected_len = height * stride
    if len(decompressed) != expected_len:
        raise RuntimeError(f"PNG IDAT decompressed size {len(decompressed)} != expected {expected_len} in {png_path}")
    for y in range(height):
        fb = decompressed[y * stride]
        if fb not in (0, 1, 2, 3, 4):
            raise RuntimeError(f"invalid PNG scanline filter byte {fb} on row {y} in {png_path}")


def _synthetic_hero_receipt():
    """a fully consistent swg-hero-vram/1 receipt (selftest only; numbers are synthetic and never rendered)"""
    serial_wall, total = 20.0, 11264
    ident = {"git_head": "a" * 40, "git_dirty": False, "tool_sha256": "1" * 64, "tool_sha256_at_import": "1" * 64,
             "tool_in_root": True, "m1pos_bench_sha256": "2" * 64, "m1pos_lockstep_sha256": "3" * 64, "utc": "2026-12-09T00:00:00Z"}
    pts = []
    for b, med, vram in ((1, 0.9, 200), (8, 2.0, 1000), (64, 14.0, 9000)):
        per = med / b
        pts.append({"batch": b, "ok": True, "rc": 0, "executor": "graph", "mapping": "hybrid", "median_s": med, "per_case_s": per,
                    "cases_per_s": b / med, "speedup_vs_serial": serial_wall / per, "crc_match": b, "crc_mismatches": 0,
                    "iterations_per_case": 18, "vram_peak_mib": vram, "vram_pct_total": 100.0 * vram / total,
                    "runs_s": [med, med, med]})
    best = max(pts, key=lambda p: p["cases_per_s"])
    return {
        "schema": "swg-hero-vram/1", "pass": True, "utc": "2026-12-09T00:00:00Z", "case": "haringvliet01", "executor": "auto",
        "mapping": "hybrid", "warmup": 1, "runs": 3,
        "gpu": {"name": "synthetic", "arch": "sm_61", "total_mib": total, "lock_held": True,
                "idle_check": {"idle": True, "foreign_compute_apps": [], "desktop_compute_apps": [], "used_mib_idle": 500}},
        "serial": {"exe_sha256": "4" * 64, "pinned": True, "wall_s": serial_wall, "iterations": 18},
        "lockstep": {"ok": True, "mode": "savepoint", "iterations": 18, "sweeps_checked": 72, "sweep_ac2_diffs": 0,
                     "final_ac2_diffs": 0, "final_compda_diffs": 0, "iter_conv_diffs": 0, "final_ac2_crc32": "d1817753"},
        "points": pts,
        "summary": {"peak_throughput_batch": best["batch"], "peak_speedup_vs_serial": best["speedup_vs_serial"],
                    "peak_cases_per_s": best["cases_per_s"], "saturated_batch": 64, "saturated_vram_pct_total": pts[-1]["vram_pct_total"],
                    "saturated_vram_peak_mib": 9000, "b1_speedup_vs_serial": pts[0]["speedup_vs_serial"], "crc_mismatches_total": 0,
                    "serial_wall_s": serial_wall, "gpu_total_mib": total, "total_cases_solved_timed": 3 * (1 + 8 + 64)},
        "gate": {"clean_immutable_snapshot": True, "gpu_idle_under_lock": True, "lockstep_zero_diffs_vs_serial": True,
                 "all_batches_crc_equal_reference": True, "saturated_vram_pct_ge_min": True, "min_vram_pct": 70.0},
        "identity": ident, "identity_end": dict(ident), "identity_locked_child": {"tool_sha256": "1" * 64, "git_head": "a" * 40,
                                                                                    "pid": 1, "lock_held": True},
        "identity_problems": [],
    }


def run_selftest():
    """Verify Pass-1 & Pass-2 A4 chart reconciliation and strict PNG grammar negative controls."""
    passed = 0

    def must_fail(label, fn):
        nonlocal passed
        try:
            fn()
        except Exception:
            passed += 1
            return
        raise AssertionError(f"[v2_charts --selftest] FAILED to reject negative: {label}")

    data = load_strict(DATA_PATH)
    validate_community_json(data)
    passed += 1

    # 0. HERO (A1): a consistent synthetic receipt passes; dirty / drifting identity, fabricated arithmetic, bad CRC and
    #    an unproven idle GPU are refused both at ingestion (receipt) and in the published benchmarks.json section
    rec0 = _synthetic_hero_receipt()
    card0 = hero_card_from_receipt(rec0, "f" * 64)
    validate_hero_section({"cards": {"sm_61": card0, "sm_120": {"status": "pending", "label": "[U]"}}})
    passed += 1

    def rmut(label, fn):
        r = copy.deepcopy(rec0)
        fn(r)
        must_fail("hero_receipt_" + label, lambda: hero_card_from_receipt(r, "f" * 64))

    def _set(d, path, v):
        for k in path[:-1]:
            d = d[k]
        d[path[-1]] = v
    rmut("dirty_at_start", lambda r: _set(r, ("identity", "git_dirty"), True))
    rmut("dirty_unknown", lambda r: _set(r, ("identity", "git_dirty"), None))
    rmut("dirty_at_end", lambda r: _set(r, ("identity_end", "git_dirty"), True))
    rmut("head_moved_during_run", lambda r: _set(r, ("identity_end", "git_head"), "b" * 40))
    rmut("tool_edited_after_import", lambda r: _set(r, ("identity", "tool_sha256"), "9" * 64))
    rmut("no_locked_child", lambda r: r.pop("identity_locked_child"))
    rmut("locked_child_without_lock", lambda r: _set(r, ("identity_locked_child", "lock_held"), False))
    rmut("identity_problems", lambda r: _set(r, ("identity_problems",), ["start: git_dirty=True"]))
    rmut("gate_clean_false", lambda r: _set(r, ("gate", "clean_immutable_snapshot"), False))
    rmut("gpu_not_idle", lambda r: _set(r, ("gpu", "idle_check", "foreign_compute_apps"), [{"pid": "9", "name": "x"}]))
    rmut("speedup_9999x_point", lambda r: _set(r, ("points", 1, "speedup_vs_serial"), 9999.0))
    rmut("speedup_5000x_summary", lambda r: _set(r, ("summary", "peak_speedup_vs_serial"), 5000.0))
    rmut("speedup_9999x_point_and_summary", lambda r: (_set(r, ("points", 1, "speedup_vs_serial"), 9999.0),
                                                       _set(r, ("summary", "peak_speedup_vs_serial"), 9999.0)))
    rmut("cases_per_s_fabricated", lambda r: _set(r, ("points", 0, "cases_per_s"), 50.0))
    rmut("per_case_s_fabricated", lambda r: _set(r, ("points", 1, "per_case_s"), 0.001))
    rmut("vram_pct_fabricated", lambda r: _set(r, ("points", 1, "vram_pct_total"), 88.0))
    rmut("bad_crc_uppercase", lambda r: _set(r, ("lockstep", "final_ac2_crc32"), "DEADBEEF"))
    rmut("bad_crc_not_hex", lambda r: _set(r, ("lockstep", "final_ac2_crc32"), "zz17753"))
    rmut("crc_match_short", lambda r: _set(r, ("points", 1, "crc_match"), 7))
    rmut("timed_total_fabricated", lambda r: _set(r, ("summary", "total_cases_solved_timed"), 73))
    rmut("runs_missing", lambda r: r.pop("runs"))
    rmut("runs_s_length_differs", lambda r: _set(r, ("points", 1, "runs_s"), [2.0]))
    rmut("crc_mismatch_count", lambda r: _set(r, ("points", 1, "crc_mismatches"), 1))
    rmut("sweeps_not_4x_iters", lambda r: _set(r, ("lockstep", "sweeps_checked"), 71))
    rmut("lockstep_iters_differ", lambda r: _set(r, ("lockstep", "iterations"), 17))
    rmut("summary_saturated_fabricated", lambda r: _set(r, ("summary", "saturated_vram_pct_total"), 95.0))

    def smut(label, fn, base=None):
        c = copy.deepcopy(base if base is not None else card0)
        fn(c)
        must_fail("hero_section_" + label, lambda: validate_hero_section(
            {"cards": {"sm_61": c, "sm_120": {"status": "pending", "label": "[U]"}}}))
    smut("dirty_source", lambda c: _set(c, ("source_git_dirty",), True))
    smut("no_source_commit", lambda c: _set(c, ("source_commit",), None))
    smut("idle_unproven", lambda c: _set(c, ("gpu_idle_under_lock",), False))
    smut("speedup_9999x_point", lambda c: _set(c, ("points", 1, "speedup_vs_serial"), 9999.0))
    smut("speedup_9999x_point_and_peak", lambda c: (_set(c, ("points", 1, "speedup_vs_serial"), 9999.0),
                                                    _set(c, ("peak_speedup_vs_serial",), 9999.0)))
    smut("cases_per_s_fabricated", lambda c: _set(c, ("points", 0, "cases_per_s"), 50.0))
    smut("vram_pct_fabricated", lambda c: _set(c, ("points", 1, "vram_pct_total"), 88.0))
    smut("bad_crc", lambda c: _set(c, ("lockstep_final_ac2_crc32",), "DEADBEEF"))
    smut("sweeps_not_4x_iters", lambda c: _set(c, ("lockstep_sweeps_checked",), 70))
    smut("cases_verified_inflated", lambda c: _set(c, ("cases_verified",), 9999))
    smut("cases_timed_inflated", lambda c: _set(c, ("cases_timed_solves",), c["cases_timed_solves"] + 1))
    smut("cases_timed_equals_verified", lambda c: (_set(c, ("timed_runs_per_batch",), 2),
                                                   _set(c, ("cases_timed_solves",), c["cases_verified"])))
    smut("runs_zero", lambda c: (_set(c, ("timed_runs_per_batch",), 0), _set(c, ("cases_timed_solves",), 0)))
    smut("crc_scope_overclaim", lambda c: _set(c, ("crc_check_scope",), "every timed repeat"))
    smut("crc_scope_missing", lambda c: c.pop("crc_check_scope"))
    smut("extra_key", lambda c: _set(c, ("note",), "hand edit"))
    must_fail("hero_section_pending_with_data", lambda: validate_hero_section(
        {"cards": {"sm_61": card0, "sm_120": {"status": "pending", "label": "[U]", "peak_speedup_vs_serial": 300.0}}}))
    # the published section itself validates, and the same mutations of it are refused
    real = load_strict(BENCH_PATH)["hero_vram"]
    validate_hero_section(real)
    # R6 P4-3: canonical CRC bullets are generated from the cards and refuse an inconsistent scope / count
    hb = hero_crc_bullets(real)
    if not (set(hb) <= set(HERO_CARDS) | {"combined"} and all("**final timed repeat**" in hb[a] for a in hb if a != "combined")):
        raise AssertionError("[v2_charts --selftest] hero_crc_bullets: unexpected output")
    passed += 1
    for lbl, mut in (("scope", {"crc_check_scope": "every timed repeat"}), ("timed", {"cases_timed_solves": 1}),
                     ("bool_runs", {"timed_runs_per_batch": True})):
        rr = copy.deepcopy(real)
        a0 = next(a for a in HERO_CARDS if rr["cards"][a].get("status") == "measured")
        rr["cards"][a0].update(mut)
        must_fail("hero_crc_bullets_" + lbl, lambda rr=rr: hero_crc_bullets(rr))
    passed += 1
    smut("published_speedup_9999x", lambda c: _set(c, ("points", 1, "speedup_vs_serial"), 9999.0), base=real["cards"]["sm_61"])
    smut("published_dirty", lambda c: _set(c, ("source_git_dirty",), True), base=real["cards"]["sm_61"])

    # 1. Flip 1 bit in encoded GPU Hsig array -> MUST fail
    d_flip = copy.deepcopy(data)
    hs_b64 = d_flip["spatial_fields_2d"]["haringvliet01"]["fields"]["hsig"]["gpu_b64"]
    raw = bytearray(decode_f32_raw_bytes(hs_b64))
    raw[0] ^= 0x01
    d_flip["spatial_fields_2d"]["haringvliet01"]["fields"]["hsig"]["gpu_b64"] = base64.b64encode(zlib.compress(bytes(raw))).decode("ascii")
    must_fail("flipped_1bit_2d_gpu_hsig", lambda: validate_community_json(d_flip))

    # 2. Non-zero case bit diff or 0 exact files -> MUST fail
    d_diff = copy.deepcopy(data)
    d_diff["testbank_cases"][0]["total_bit_diffs"] = 1
    must_fail("case_nonzero_bit_diff", lambda: validate_community_json(d_diff))

    d_f0 = copy.deepcopy(data)
    d_f0["testbank_cases"][0]["files_byte_identical"] = 0
    must_fail("case_zero_exact_files", lambda: validate_community_json(d_f0))

    # 3. Pass-2 A4 JSON reconciliation negatives
    d_gsum = copy.deepcopy(data); d_gsum["summary"]["gpu_wall_sum_s"] += 1.0
    must_fail("false_gpu_wall_sum", lambda: validate_community_json(d_gsum))

    d_ssum = copy.deepcopy(data); d_ssum["summary"]["serial_wall_sum_s"] += 1.0
    must_fail("false_serial_wall_sum", lambda: validate_community_json(d_ssum))

    d_bid = copy.deepcopy(data); d_bid["testbank_cases"][0]["witness"]["libswg"] = "000000000000"
    must_fail("mismatched_witness_libswg", lambda: validate_community_json(d_bid))

    d_msha = copy.deepcopy(data); d_msha["spatial_fields_2d"]["haringvliet01"]["mat_sha256"] = "0" * 64
    must_fail("false_snapshot_mat_sha256", lambda: validate_community_json(d_msha))

    d_nods = copy.deepcopy(data); del d_nods["spatial_fields_2d"]["m3_ladds_jonswap"]["fields"]["dissurf"]
    must_fail("missing_jonswap_dissurf", lambda: validate_community_json(d_nods))

    d_fcstr = copy.deepcopy(data); d_fcstr["fail_closed_control"]["fallback_cpu_files_byte_identical"] = "0/4"
    must_fail("mismatched_control_files_str", lambda: validate_community_json(d_fcstr))

    # 3b. Pass-3 A3/A4 checks: hardware VRAM propagation + Chart 3/4 ratio mismatches
    d_vram = copy.deepcopy(data)
    d_vram["gpu_generation_scaling"]["hardware"]["sm_61"]["vram_gb"] = 12.5
    svg_vram = build_gpu_generation_scaling(d_vram)
    if "12.5 GB" not in svg_vram or "11.7 GB" in svg_vram:
        raise AssertionError("[v2_charts --selftest] Chart 3 did not derive GTX VRAM from hardware field")
    passed += 1

    d_hl = copy.deepcopy(data)
    d_hl["gpu_generation_scaling"]["headline_comparisons"][0]["gen_gain"] = 2.00
    must_fail("chart3_headline_gen_gain_mismatch", lambda: validate_community_json(d_hl))

    d_wp = copy.deepcopy(data)
    d_wp["inverse_bathymetry_scaling"]["full_workflow_points"][0]["speedup"] = 99.0
    must_fail("chart4_workflow_point_speedup_mismatch", lambda: validate_community_json(d_wp))

    d_kp = copy.deepcopy(data)
    d_kp["inverse_bathymetry_scaling"]["kernel_scaling_points"][0]["speedup"] = 999.0
    must_fail("chart4_kernel_point_speedup_mismatch", lambda: validate_community_json(d_kp))

    # 3c. Pass-4 A4 checks: duplicate ID overwrite traps + reversed workflows ID-keyed rendering
    d_dup_hl = copy.deepcopy(data)
    orig_p4_hl = copy.deepcopy(d_dup_hl["gpu_generation_scaling"]["headline_comparisons"][0])
    d_dup_hl["gpu_generation_scaling"]["headline_comparisons"][0].update({
        "sm120_s": 5.523, "sm120_speedup": 129.4, "gen_gain": 2.00,
    })
    d_dup_hl["gpu_generation_scaling"]["headline_comparisons"][-1] = orig_p4_hl
    must_fail("duplicate_headline_p4_id", lambda: validate_community_json(d_dup_hl))

    d_dup_wp = copy.deepcopy(data)
    wp_list = d_dup_wp["inverse_bathymetry_scaling"]["full_workflow_points"]
    fix_wp = copy.deepcopy([p for p in wp_list if p["id"] == "fix_b64_sm61"][0])
    d_dup_wp["inverse_bathymetry_scaling"]["full_workflow_points"] = [
        fix_wp if p["id"] == "mart_b100_sm120" else p for p in wp_list
    ]
    must_fail("duplicate_wp_replaces_mart", lambda: validate_community_json(d_dup_wp))

    d_rev_wf = copy.deepcopy(data)
    d_rev_wf["inverse_bathymetry_scaling"]["workflows"].reverse()
    validate_community_json(d_rev_wf)
    svg_orig_c4 = build_inverse_bathymetry_throughput(data)
    svg_rev_c4 = build_inverse_bathymetry_throughput(d_rev_wf)
    if svg_rev_c4 != svg_orig_c4 or "3 ms (FIX-WD-5 B=64) &amp; 19 ms (TNF-MART-5 B=100)" not in svg_rev_c4:
        raise AssertionError("[v2_charts --selftest] reversed workflows mislabeled Chart 4 ROI callout")
    passed += 1

    # 3d. Pass-5 A4 checks: exact 14 deck IDs, exact pinned output filenames, exact all 8 headline IDs
    d_miss_id = copy.deepcopy(data)
    for c in d_miss_id["testbank_cases"]:
        if c["id"] == "refrac":
            del c["id"]
            break
    must_fail("missing_refrac_case_id", lambda: validate_community_json(d_miss_id))

    d_sub_fn = copy.deepcopy(data)
    for c in d_sub_fn["testbank_cases"]:
        if c["id"] == "refrac":
            for f in c["files"]:
                if f["name"] == "a11ref01.tbl":
                    f["name"] = "unexpected.tbl"
                    break
            break
    must_fail("substituted_refrac_file_name", lambda: validate_community_json(d_sub_fn))

    d_bad_hl = copy.deepcopy(data)
    hl_list = d_bad_hl["gpu_generation_scaling"]["headline_comparisons"]
    d_bad_hl["gpu_generation_scaling"]["headline_comparisons"] = [
        dict(r, id="unknown_extra_hl") if r["id"] == "real_tnf_mart" else r
        for r in hl_list if r["id"] != "real_h01_parent"
    ]
    must_fail("renamed_dropped_extra_headline_ids", lambda: validate_community_json(d_bad_hl))

    # 4. PNG grammar checks (including Pass-2/3 duplicate IHDR, filter 5, trailing zlib bytes, indexed without PLTE)
    td = tempfile.mkdtemp(prefix="swg_png_selftest_")
    try:
        good_png = base64.b64decode(encode_rgb_png_b64(2, 2, [bytes(6), bytes(6)]))
        p_good = os.path.join(td, "good.png")
        open(p_good, "wb").write(good_png)
        verify_png_integrity(p_good)
        passed += 1

        p_sig = os.path.join(td, "sig_only.png")
        open(p_sig, "wb").write(b"\x89PNG\r\n\x1a\n")
        must_fail("png_sig_only", lambda: verify_png_integrity(p_sig))

        bad_crc = bytearray(good_png)
        bad_crc[-1] ^= 0xFF
        p_crc = os.path.join(td, "bad_crc.png")
        open(p_crc, "wb").write(bad_crc)
        must_fail("png_bad_crc", lambda: verify_png_integrity(p_crc))

        p_trail = os.path.join(td, "trailing.png")
        open(p_trail, "wb").write(good_png + b"X")
        must_fail("png_trailing_bytes", lambda: verify_png_integrity(p_trail))

        text_chunk = _png_chunk(b"tEXt", b"Comment\x00leak")
        p_txt = os.path.join(td, "text_chunk.png")
        open(p_txt, "wb").write(good_png[:-12] + text_chunk + good_png[-12:])
        must_fail("png_text_metadata_chunk", lambda: verify_png_integrity(p_txt))

        ihdr_chunk = _png_chunk(b"IHDR", struct.pack(">IIBBBBB", 2, 2, 8, 2, 0, 0, 0))
        p_dupi = os.path.join(td, "dup_ihdr.png")
        open(p_dupi, "wb").write(b"\x89PNG\r\n\x1a\n" + ihdr_chunk + ihdr_chunk + good_png[8 + len(ihdr_chunk):])
        must_fail("png_duplicate_ihdr", lambda: verify_png_integrity(p_dupi))

        bad_filt_idat = _png_chunk(b"IDAT", zlib.compress(b"\x05" + bytes(6) + b"\x00" + bytes(6)))
        p_f5 = os.path.join(td, "filter5.png")
        open(p_f5, "wb").write(b"\x89PNG\r\n\x1a\n" + ihdr_chunk + bad_filt_idat + _png_chunk(b"IEND", b""))
        must_fail("png_scanline_filter_5", lambda: verify_png_integrity(p_f5))

        extra_zlib_idat = _png_chunk(b"IDAT", zlib.compress(b"\x00" + bytes(6) + b"\x00" + bytes(6)) + b"EXTRA")
        p_ztr = os.path.join(td, "zlib_trailing.png")
        open(p_ztr, "wb").write(b"\x89PNG\r\n\x1a\n" + ihdr_chunk + extra_zlib_idat + _png_chunk(b"IEND", b""))
        must_fail("png_zlib_trailing_bytes", lambda: verify_png_integrity(p_ztr))

        idx_ihdr = _png_chunk(b"IHDR", struct.pack(">IIBBBBB", 2, 2, 8, 3, 0, 0, 0))
        idx_idat = _png_chunk(b"IDAT", zlib.compress(b"\x00\x00\x00\x00\x00\x00"))
        p_idx = os.path.join(td, "indexed_no_plte.png")
        open(p_idx, "wb").write(b"\x89PNG\r\n\x1a\n" + idx_ihdr + idx_idat + _png_chunk(b"IEND", b""))
        must_fail("png_indexed_without_plte", lambda: verify_png_integrity(p_idx))

        print(f"[v2_charts --selftest] PASS ({passed} checks passed, all Pass-1/2/3/4/5 A3/A4 negatives rejected)")
    finally:
        shutil.rmtree(td, ignore_errors=True)
    return 0


def _write_chart(out_dir, stem, xml_text, svg_only=False):
    ET.fromstring(xml_text)
    svg_path = os.path.join(out_dir, stem + ".svg")
    with open(svg_path, "w", encoding="utf-8", newline="\n") as f:
        f.write(xml_text)
    sz_svg = os.path.getsize(svg_path)
    if svg_only:
        print(f"[v2_charts] {stem}.svg ({sz_svg:,d} B) (svg-only)")
        return sz_svg
    png_path = os.path.join(out_dir, stem + ".png")
    if not render_png_if_available(svg_path, png_path):
        sys.exit(f"[v2_charts] failed to rasterize {png_path} via magick")
    verify_png_integrity(png_path)
    sz_png = os.path.getsize(png_path)
    print(f"[v2_charts] {stem}.svg ({sz_svg:,d} B) + {stem}.png ({sz_png:,d} B)")
    return sz_svg + sz_png


def main():
    ap = argparse.ArgumentParser(description="Render the hero chart + 4 publication SVG + PNG community charts.")
    ap.add_argument("--selftest", action="store_true", help="Run built-in A4 chart & PNG negative self-tests")
    ap.add_argument("--data", default=DATA_PATH, help="Path to community_validation.json")
    ap.add_argument("--bench-data", default=BENCH_PATH, help="Path to benchmarks.json (hero_vram section)")
    ap.add_argument("--ingest-hero", action="append", default=[], metavar="RECEIPT",
                    help="merge a passing tools/bench_hero_vram.py receipt (sm_61 / sm_120) into benchmarks.json, then render")
    ap.add_argument("--hero-only", action="store_true", help="render only the hero chart")
    ap.add_argument("--svg-only", action="store_true",
                    help="Emit validated SVGs only (explicit CI mode; default requires magick PNG rasterization)")
    ap.add_argument("--out-dir", default=OUT_DIR, help="Output directory for SVG/PNG charts")
    args = ap.parse_args()

    if args.selftest:
        return run_selftest()

    bench_path = os.path.abspath(args.bench_data)
    for rp in args.ingest_hero:
        card = ingest_hero(os.path.abspath(rp), bench_path)
        print(f"[v2_charts] ingested {card['arch']} hero receipt {card['receipt_sha256'][:12]}: peak "
              f"{card['peak_speedup_vs_serial']:.1f}x at B={card['peak_batch']}, VRAM {card['saturated_vram_pct_total']:.1f}%")
    out_dir = os.path.abspath(args.out_dir)
    os.makedirs(out_dir, exist_ok=True)
    bench = load_strict(bench_path)
    total_bytes = _write_chart(out_dir, HERO_STEM, build_hero_vram_batch_scaling(bench["hero_vram"]), svg_only=args.svg_only)
    if args.hero_only:
        return 0

    data = load_strict(os.path.abspath(args.data))
    validate_community_json(data)
    builders = [
        ("community_2d_wavefields", build_community_2d_wavefields),
        ("community_testbank_parity", build_community_testbank_parity),
        ("gpu_generation_scaling", build_gpu_generation_scaling),
        ("inverse_bathymetry_throughput", build_inverse_bathymetry_throughput),
    ]
    for stem, fn in builders:
        total_bytes += _write_chart(out_dir, stem, fn(data), svg_only=args.svg_only)
    print(f"[v2_charts] total 5-chart assets: {total_bytes:,d} B ({total_bytes / 1024.0:.1f} KiB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
