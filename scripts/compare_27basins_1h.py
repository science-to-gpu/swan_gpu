#!/usr/bin/env python3
"""27-basin 1-hour GPU-vs-CPU comparison harness (lane m2-compare-27basins).

Implements ORDER_GPU_CHECK_0912.md, SLOTS_0912.md, ANSWER_DISSURF.md,
GPU_TOLERANCES.md (§2/§3), FEEDBACK_GPU_TOLERANCES.md,
NIGHTLY_SWAN_EXE.md, and DECKS27_PATH.md.

Pure Python standard library + tests/lib/swg_evidence.py (zero numpy).
Exit code 0 iff all basins/phases PASS (or --selftest PASS).
"""
import argparse
import array
import concurrent.futures
import datetime
import fcntl
import fnmatch
import hashlib
import json
import math
import os
import re
import shutil
import signal
import struct
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import zlib

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "tests", "lib"))
import swg_evidence as ev  # noqa: E402

SCHEMA_VERSION = "swg.compare_27basins_1h.v2"
HARD_RAW_GPU_MAX_BYTES = 1073741824  # 1 GiB absolute upper cap (FEEDBACK_GPU_TOLERANCES.md)
DEADLINE_RESERVE_S = 10.0  # Reserve >=10s before absolute deadline for SIGTERM->3s->SIGKILL + cleanup + unlock
REPEAT_MIN_MARGIN_S = 180.0

# Canonical SWAN MAT-5 field names (swanmain.ftn OVSNAM)
SEVEN_CORE_FIELDS = ("Depth", "Hsig", "RTpeak", "Tm01", "Dir", "Dspr", "Qb")
ALL_KNOWN_FIELDS = SEVEN_CORE_FIELDS + ("Ssurf",)
# Strictly non-negative physical wave fields (wet finite GPU value < 0.0 ALWAYS FAILS; only Ssurf has L0505!)
STRICT_NONNEG_FIELDS = ("Hsig", "RTpeak", "Tm01", "Dspr", "Qb")

# Default GPU_TOLERANCES.md §2/§3 thresholds (overridable via --tolerances JSON)
DEFAULT_TOLERANCES = {
    "preconditions": {
        "accuracy_min_pct": 98.0,
        "accuracy_max_delta_pp": 0.2,
        "require_accuracy": 1,
        "depth_max_abs_m": 1.0e-4,
        "solver_removed_max_diff": 0,
    },
    "required_fields": {
        "no_dissurf": list(SEVEN_CORE_FIELDS),
        "with_dissurf": list(ALL_KNOWN_FIELDS),
        "default": list(SEVEN_CORE_FIELDS),
    },
    "dry_mask": {
        "max_diff_cells": 0,
    },
    "energy_mask": {
        "threshold_m": 0.001,
        "edge_hard_diff_m": 0.002,
        "edge_max_diff_cells_gt_hard": 0,
        "edge_max_flip_frac": 0.0001,  # 0.01%
    },
    "Hsig": {
        "abs": 0.002,
        "rel": 0.002,
        "min_frac": 0.999,
        "cap_abs": 0.01,
        "cap_rel": 0.01,
    },
    "RTpeak": {
        "e05_hs_min_m": 0.05,
        "abs": 0.05,
        "min_frac": 0.995,
        "spot_pin_abs": 0.05,
    },
    "Tm01": {
        "abs": 0.02,
        "rel": 0.002,
        "min_frac": 0.999,
        "cap_abs": 0.10,
        "cap_rel": 0.01,
    },
    "Dir": {
        "abs_deg": 0.5,
        "min_frac": 0.999,
        "cap_deg": 2.0,
    },
    "Dspr": {
        "abs_deg": 0.5,
        "min_frac": 0.999,
        "cap_deg": 5.0,
    },
    "Qb": {
        "abs": 0.002,
        "min_frac": 0.999,
        "edge_level": 0.10,
        "edge_max_flip_frac": 0.0005,  # 0.05%
        "cap_abs": 0.015,
    },
    "Ssurf": {
        "abs": 0.05,
        "rel": 0.005,
        "min_frac": 0.999,
        "sum_max_rel": 0.002,  # 0.2%
        "cap_abs": 1.0,
        "cap_rel": 0.02,
        "wet_min_raw": -1.0e-6,
    },
}

RAW_GPU_GLOBS = ("child*.mat", "parent*.mat")
RAW_GPU_EXACT = ("PRINT", "norm_end", "Errfile", "swg_run.jsonl")
RAW_CPU_EXACT = ("PRINT", "norm_end", "Errfile")

_RE_ACC = re.compile(r"accuracy\s+OK\s+in\s+([+-]?\d+(?:\.\d+)?)\s*%\s+of\s+wet\s+grid\s+points", re.I)
_RE_REMOVED_COORD = re.compile(
    r"Point\s+with\s+index\s*\(\s*(\d+)\s*,\s*(\d+)\s*\)\s+was\s+removed\s+from\s+computational\s+grid", re.I
)
_RE_REMOVED_MSG = re.compile(r"Point\s+removed\s+from\s+computational\s+grid", re.I)
_RE_SWG_SOLVE = re.compile(r"^\s*SWG:\s*solve\s+backend=(\S+)\s+reason=(.*)$", re.M)
_RE_BND_IGNORED = re.compile(r"boundary\s+values\s+ignored", re.I)
_RE_BLOCK_MAT = re.compile(r"^\s*BLOCK\b[^\n]*?'([^'\n]+\.mat)'", re.I | re.M)
_RE_SHA_LINE = re.compile(r"^([0-9a-fA-F]{64})\s+\*?(.+)$")
_RE_SAFE_SEG = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


class CompareError(RuntimeError):
    """Fail-closed operational or validation error."""


def utc_now():
    return datetime.datetime.now(datetime.timezone.utc)


def utc_iso(dt=None):
    if dt is None:
        dt = utc_now()
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_iso8601_utc(text):
    if text is None:
        return None
    s = text.strip()
    if not s:
        return None
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    dt = datetime.datetime.fromisoformat(s)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=datetime.timezone.utc)
    return dt.astimezone(datetime.timezone.utc)


def seconds_until(deadline_dt):
    if deadline_dt is None:
        return None
    return (deadline_dt - utc_now()).total_seconds()


def _validate_safe_segment(seg, label):
    if not ev.is_nonempty_str(seg) or not _RE_SAFE_SEG.fullmatch(seg) or seg in (".", ".."):
        raise CompareError(f"unsafe {label} name: {seg!r}")
    return seg


def _ensure_contained_path(base_real, target_path, label):
    """Ensure target_path exists (or will live) strictly inside base_real with no symlink escape."""
    real_t = os.path.realpath(target_path)
    if real_t != base_real and not real_t.startswith(base_real + os.sep):
        raise CompareError(f"{label} escapes root {base_real!r}: {target_path!r} -> {real_t!r}")
    return real_t


def _ensure_disjoint_paths(path_a, path_b, label_a, label_b):
    ra = os.path.realpath(path_a)
    rb = os.path.realpath(path_b)
    if ra == rb or ra.startswith(rb + os.sep) or rb.startswith(ra + os.sep):
        raise CompareError(f"{label_a} ({ra}) and {label_b} ({rb}) must not overlap")


def _ensure_safe_output_subpath(out_real, pkg_real, target_path, label, is_dir=True, create=False):
    """Verify every component of target_path below out_real has no symlink, stays inside out_real, and stays disjoint from pkg_real."""
    abs_t = os.path.abspath(target_path)
    rel = os.path.relpath(abs_t, out_real)
    if rel == ".." or rel.startswith(".." + os.sep) or os.path.isabs(rel):
        raise CompareError(f"{label} escapes --out root {out_real!r}: {target_path!r}")
    cur = out_real
    if rel != ".":
        for part in rel.split(os.sep):
            cur = os.path.join(cur, part)
            if os.path.islink(cur):
                raise CompareError(f"{label}: symlink refused in output subtree: {cur!r}")
    real_t = os.path.realpath(abs_t)
    if real_t != out_real and not real_t.startswith(out_real + os.sep):
        raise CompareError(f"{label}: resolved path escapes --out root {out_real!r}: {abs_t!r} -> {real_t!r}")
    if pkg_real is not None:
        _ensure_disjoint_paths(real_t, pkg_real, label, "--pkg")
    if create:
        if is_dir:
            if os.path.lexists(abs_t) and not os.path.isdir(abs_t):
                raise CompareError(f"{label}: expected directory, found non-directory {abs_t!r}")
            os.makedirs(abs_t, exist_ok=True)
            if os.path.islink(abs_t):
                raise CompareError(f"{label}: symlink refused after create: {abs_t!r}")
            real_t = os.path.realpath(abs_t)
            if real_t != out_real and not real_t.startswith(out_real + os.sep):
                raise CompareError(f"{label}: resolved path escapes --out root {out_real!r}: {real_t!r}")
            if pkg_real is not None:
                _ensure_disjoint_paths(real_t, pkg_real, label, "--pkg")
    elif os.path.lexists(abs_t):
        if is_dir and not os.path.isdir(abs_t):
            raise CompareError(f"{label}: expected directory, found non-directory {abs_t!r}")
        if not is_dir and not os.path.isfile(abs_t):
            raise CompareError(f"{label}: expected regular file, found non-file {abs_t!r}")
    return real_t


def inviolable_required_fields_for_mode(mode=None):
    """Return the inviolable core required observable floor for a mode (cannot be relaxed by overrides)."""
    if mode == "with_dissurf":
        return ALL_KNOWN_FIELDS
    return SEVEN_CORE_FIELDS


def _normalize_and_check_required_fields(fields_list, mode, label):
    if type(fields_list) is not list or not fields_list or not all(ev.is_nonempty_str(x) for x in fields_list):
        raise CompareError(f"{label}.{mode} must be a non-empty list of strings")
    norm = []
    seen = set()
    for raw in fields_list:
        cname = canonical_field_name(raw) or raw
        if cname not in seen:
            seen.add(cname)
            norm.append(cname)
    floor = inviolable_required_fields_for_mode(mode)
    missing = [f for f in floor if f not in seen]
    if missing:
        raise CompareError(
            f"{label}.{mode} violates inviolable required field floor (missing {missing}; floor={list(floor)})"
        )
    return norm


def resolve_required_fields(binfo, mode, tol):
    """Resolve required fields for (binfo, mode) and always enforce the inviolable floor."""
    floor = inviolable_required_fields_for_mode(mode)
    chosen = None
    if type(binfo.get("required_fields")) is dict and mode in binfo["required_fields"]:
        chosen = binfo["required_fields"][mode]
    elif type(tol.get("required_fields")) is dict and mode in tol["required_fields"]:
        chosen = tol["required_fields"][mode]
    elif type(tol.get("required_fields")) is dict and "default" in tol["required_fields"]:
        chosen = tol["required_fields"]["default"]
    out = list(floor)
    seen = set(out)
    if type(chosen) is list:
        for raw in chosen:
            if ev.is_nonempty_str(raw):
                cname = canonical_field_name(raw) or raw
                if cname not in seen:
                    seen.add(cname)
                    out.append(cname)
    return out


# Registered tighten-only rules for EVERY §2/§3 tolerance bound (AGENTS.md §3: overrides may ONLY tighten!)
# ("floor", max_val): override must satisfy EXACT base <= val <= max_val (zero ULP slack!)
# ("ceil", min_val):  override must satisfy EXACT min_val <= val <= base (zero ULP slack!)
# ("exact", None):    override must satisfy EXACT val == base (immutable mask/domain selector!)
_TOLERANCE_TIGHTEN_RULES = {
    "preconditions": {
        "accuracy_min_pct": ("floor", 100.0),
        "accuracy_max_delta_pp": ("ceil", 0.0),
        "require_accuracy": ("exact", None),
        "depth_max_abs_m": ("ceil", 0.0),
        "solver_removed_max_diff": ("ceil", 0.0),
    },
    "dry_mask": {
        "max_diff_cells": ("ceil", 0.0),
    },
    "energy_mask": {
        "threshold_m": ("exact", None),
        "edge_hard_diff_m": ("ceil", 0.0),
        "edge_max_diff_cells_gt_hard": ("ceil", 0.0),
        "edge_max_flip_frac": ("ceil", 0.0),
    },
    "Hsig": {
        "abs": ("ceil", 0.0),
        "rel": ("ceil", 0.0),
        "min_frac": ("floor", 1.0),
        "cap_abs": ("ceil", 0.0),
        "cap_rel": ("ceil", 0.0),
    },
    "RTpeak": {
        "e05_hs_min_m": ("exact", None),
        "abs": ("ceil", 0.0),
        "min_frac": ("floor", 1.0),
        "spot_pin_abs": ("ceil", 0.0),
    },
    "Tm01": {
        "abs": ("ceil", 0.0),
        "rel": ("ceil", 0.0),
        "min_frac": ("floor", 1.0),
        "cap_abs": ("ceil", 0.0),
        "cap_rel": ("ceil", 0.0),
    },
    "Dir": {
        "abs_deg": ("ceil", 0.0),
        "min_frac": ("floor", 1.0),
        "cap_deg": ("ceil", 0.0),
    },
    "Dspr": {
        "abs_deg": ("ceil", 0.0),
        "min_frac": ("floor", 1.0),
        "cap_deg": ("ceil", 0.0),
    },
    "Qb": {
        "abs": ("ceil", 0.0),
        "min_frac": ("floor", 1.0),
        "edge_level": ("exact", None),
        "edge_max_flip_frac": ("ceil", 0.0),
        "cap_abs": ("ceil", 0.0),
    },
    "Ssurf": {
        "abs": ("ceil", 0.0),
        "rel": ("ceil", 0.0),
        "min_frac": ("floor", 1.0),
        "sum_max_rel": ("ceil", 0.0),
        "cap_abs": ("ceil", 0.0),
        "cap_rel": ("ceil", 0.0),
        "wet_min_raw": ("exact", None),
    },
}


def validate_tolerances_tighten_only(tol, baseline=DEFAULT_TOLERANCES):
    """Verify every registered §2/§3 tolerance is strictly as tight as baseline with ZERO ULP slack (AGENTS.md §3)."""
    errors = []
    if type(tol) is not dict:
        return ["tolerances must be a JSON object"]
    for sec, rules in _TOLERANCE_TIGHTEN_RULES.items():
        bsec = baseline[sec]
        tsec = tol.get(sec)
        if type(tsec) is not dict:
            errors.append(f"tolerances.{sec} missing or not an object")
            continue
        for sk, (kind, bound) in rules.items():
            bval = bsec[sk]
            if sk not in tsec:
                errors.append(f"tolerances.{sec}.{sk} missing")
                continue
            sv = tsec[sk]
            if sk == "require_accuracy":
                if not (sv is True or (ev.is_exact_num(sv) and sv == 1)):
                    errors.append(f"tolerances.preconditions.require_accuracy cannot be disabled (got {sv!r})")
                continue
            if not ev.is_exact_num(sv):
                errors.append(f"tolerances.{sec}.{sk} must be a finite number (got {sv!r})")
                continue
            fv, fb = float(sv), float(bval)
            if kind == "floor":
                if fv < fb or fv > float(bound):
                    errors.append(
                        f"tolerances.{sec}.{sk}={sv!r} violates exact tighten-only floor [{bval}, {bound}]"
                    )
            elif kind == "ceil":
                if fv > fb or fv < float(bound):
                    errors.append(
                        f"tolerances.{sec}.{sk}={sv!r} violates exact tighten-only ceiling [{bound}, {bval}]"
                    )
            elif kind == "exact":
                if fv != fb:
                    errors.append(f"tolerances.{sec}.{sk}={sv!r} must equal immutable registered {bval}")
    return errors


def deep_merge_tolerances(base, override):
    out = {}
    for k, v in base.items():
        if type(v) is dict:
            out[k] = {sk: (list(sv) if type(sv) is list else sv) for sk, sv in v.items()}
        else:
            out[k] = v
    if override is None:
        return out
    if type(override) is not dict:
        raise CompareError("tolerances override must be a JSON object")
    for k, v in override.items():
        if k == "required_fields":
            if type(v) is not dict:
                raise CompareError("tolerances.required_fields must be a JSON object")
            merged_rf = dict(out["required_fields"])
            for mk, mv in v.items():
                merged_rf[mk] = _normalize_and_check_required_fields(mv, mk, "tolerances.required_fields")
            out["required_fields"] = merged_rf
        elif k in _TOLERANCE_TIGHTEN_RULES:
            if type(v) is not dict:
                raise CompareError(f"tolerances.{k} must be a JSON object")
            rules = _TOLERANCE_TIGHTEN_RULES[k]
            merged = dict(out[k])
            for sk, sv in v.items():
                if sk not in rules:
                    raise CompareError(f"unknown tolerance key {k}.{sk}")
                if k == "preconditions" and sk == "require_accuracy":
                    if sv is True or (ev.is_exact_num(sv) and sv == 1):
                        merged[sk] = 1
                    else:
                        raise CompareError(
                            f"tolerances.preconditions.require_accuracy cannot be disabled (got {sv!r}; must remain 1)"
                        )
                    continue
                if not ev.is_exact_num(sv):
                    raise CompareError(f"tolerance {k}.{sk} must be a finite number, got {sv!r}")
                merged[sk] = sv
            out[k] = merged
        else:
            raise CompareError(f"unknown tolerances override section: {k!r}")
    t_errs = validate_tolerances_tighten_only(out, baseline=base)
    if t_errs:
        raise CompareError("tolerances override attempts to relax registered §2/§3 bound(s): " + "; ".join(t_errs))
    return out


# ==============================================================================
# Pure-stdlib MAT-5 Reader & Writer (2-D single / double, compressed or raw)
# ==============================================================================
def load_mat5(path):
    """Parse a little-endian MAT-5 file ignoring the 128-byte header timestamp.

    Returns {var_name: {"nrow": int, "ncol": int, "dtype": "f32"|"f64", "raw": bytes}}.
    """
    with open(path, "rb") as f:
        b = f.read()
    if len(b) < 128 or b[126:128] != b"IM":
        raise ValueError(f"{path}: not a little-endian MAT-5 file")
    out = {}
    o = 128
    while o < len(b):
        if len(b) - o < 8:
            raise ValueError(f"{path}: truncated top-level MAT-5 tag at {o}")
        t, n = struct.unpack_from("<II", b, o)
        if len(b) - o - 8 < n:
            raise ValueError(f"{path}: truncated element payload at {o} (need {n})")
        raw_elem = b[o + 8:o + 8 + n]
        if t == 15:  # miCOMPRESSED
            decomp = zlib.decompress(raw_elem)
            if len(decomp) < 8:
                raise ValueError(f"{path}: truncated decompressed tag")
            it, in_sz = struct.unpack_from("<II", decomp, 0)
            if it != 14 or len(decomp) - 8 < in_sz:
                raise ValueError(f"{path}: compressed element is not miMATRIX ({it})")
            payload = decomp[8:8 + in_sz]
            o = o + 8 + n
        elif t == 14:  # miMATRIX
            payload = raw_elem
            o = o + 8 + ((n + 7) // 8) * 8
        else:
            raise ValueError(f"{path}: unsupported MAT-5 element type {t}")
        p = 0
        sub = []
        while p < len(payload):
            if len(payload) - p < 8:
                raise ValueError(f"{path}: truncated subelement tag")
            tt, nn = struct.unpack_from("<II", payload, p)
            if tt >> 16:
                s_len = tt >> 16
                s_type = tt & 0xFFFF
                if s_len > 4:
                    raise ValueError(f"{path}: invalid small-element length {s_len}")
                sub.append((s_type, payload[p + 4:p + 4 + s_len]))
                p += 8
            else:
                if len(payload) - p - 8 < nn:
                    raise ValueError(f"{path}: truncated subelement payload")
                sub.append((tt, payload[p + 8:p + 8 + nn]))
                p += 8 + ((nn + 7) // 8) * 8
        if len(sub) != 4 or len(sub[1][1]) != 8:
            raise ValueError(f"{path}: expected 2-D numeric real miMATRIX")
        nrow, ncol = struct.unpack("<ii", sub[1][1])
        if nrow < 0 or ncol < 0:
            raise ValueError(f"{path}: negative dimensions ({nrow}, {ncol})")
        name = sub[2][1].decode("latin-1").rstrip("\x00")
        data_type, data_bytes = sub[3]
        if data_type == 7:  # miSINGLE
            dtype, esz = "f32", 4
        elif data_type == 9:  # miDOUBLE
            dtype, esz = "f64", 8
        else:
            raise ValueError(f"{path}: unsupported array data type {data_type} for {name}")
        if name in out or len(data_bytes) != esz * nrow * ncol:
            raise ValueError(f"{path}: duplicate or malformed variable {name}")
        out[name] = {"nrow": nrow, "ncol": ncol, "dtype": dtype, "raw": data_bytes}
    return out


def _pad8(data):
    rem = len(data) % 8
    return data if rem == 0 else data + (b"\x00" * (8 - rem))


def write_mat5(path, arrays, header_text="MATLAB 5.0 MAT-file, Platform: GLNXA64"):
    """Write uncompressed little-endian MAT-5 2-D float32 arrays.

    arrays: list of (name, nrow, ncol, iterable_of_floats_or_raw_bytes).
    """
    hdr = header_text.encode("ascii", errors="replace")[:116]
    hdr = hdr + b" " * (116 - len(hdr)) + b"\x00" * 8 + struct.pack("<H", 0x0100) + b"IM"
    assert len(hdr) == 128
    chunks = [hdr]
    for name, nrow, ncol, vals in arrays:
        if isinstance(vals, (bytes, bytearray)):
            raw = bytes(vals)
        else:
            arr = array.array("f", vals)
            if sys.byteorder != "little":
                arr.byteswap()
            raw = arr.tobytes()
        if len(raw) != 4 * nrow * ncol:
            raise ValueError(f"write_mat5 {name}: expected {4 * nrow * ncol} bytes, got {len(raw)}")
        flags = struct.pack("<IIII", 6, 8, 7, 0)  # miUINT32, 8B, mxSINGLE_CLASS=7
        dims = struct.pack("<IIii", 5, 8, nrow, ncol)  # miINT32, 8B
        nb = name.encode("latin-1")
        if len(nb) <= 4:
            name_elem = struct.pack("<HH", 1, len(nb)) + nb + b"\x00" * (4 - len(nb))
        else:
            name_elem = struct.pack("<II", 1, len(nb)) + _pad8(nb)
        data_elem = struct.pack("<II", 7, len(raw)) + _pad8(raw)
        payload = flags + dims + name_elem + data_elem
        chunks.append(struct.pack("<II", 14, len(payload)) + payload)
    with open(path, "wb") as f:
        for ch in chunks:
            f.write(ch)


def unpack_floats(entry):
    arr = array.array("f" if entry["dtype"] == "f32" else "d")
    arr.frombytes(entry["raw"])
    if sys.byteorder != "little":
        arr.byteswap()
    return arr


def count_bit_diffs(raw_a, raw_b, dtype):
    if raw_a == raw_b:
        return 0
    fmt = "I" if dtype == "f32" else "Q"
    a = array.array(fmt)
    b = array.array(fmt)
    a.frombytes(raw_a)
    b.frombytes(raw_b)
    return sum(1 for x, y in zip(a, b) if x != y)


def canonical_field_name(var_name):
    """Map SWAN MAT-5 variable name (stationary or nonstationary) to canonical field key."""
    base = var_name.split("_", 1)[0]
    for canon in ALL_KNOWN_FIELDS:
        if base.lower() == canon.lower():
            return canon
    return None


# ==============================================================================
# Package Ingestion, Safe Python 3.12+ Tar Extract, SHA256SUMS, Deck Discovery
# ==============================================================================
def _strict_tar_filter(member, dest_path):
    """Explicit tarfile extraction filter (zero DeprecationWarning on Python 3.12+)."""
    if not (member.isreg() or member.isdir()):
        raise CompareError(f"archive member is neither regular file nor directory: {member.name!r}")
    norm = member.name.replace("\\", "/")
    if os.path.isabs(norm) or ".." in norm.split("/"):
        raise CompareError(f"archive member has unsafe path: {member.name!r}")
    real_dst = os.path.realpath(dest_path)
    target = os.path.realpath(os.path.join(real_dst, norm))
    if target != real_dst and not target.startswith(real_dst + os.sep):
        raise CompareError(f"archive member escapes destination: {member.name!r}")
    if hasattr(tarfile, "data_filter"):
        member = tarfile.data_filter(member, dest_path)
    return member


def safe_extract_tar(archive_path, dst_dir):
    os.makedirs(dst_dir, exist_ok=True)
    real_dst = os.path.realpath(dst_dir)
    with tarfile.open(archive_path, "r:*") as tf:
        members = tf.getmembers()
        for m in members:
            if not (m.isreg() or m.isdir()):
                raise CompareError(f"archive {archive_path} contains unsafe non-file/dir member: {m.name}")
            norm = m.name.replace("\\", "/")
            if os.path.isabs(norm) or ".." in norm.split("/"):
                raise CompareError(f"archive {archive_path} contains unsafe path: {m.name}")
            target = os.path.realpath(os.path.join(real_dst, norm))
            if target != real_dst and not target.startswith(real_dst + os.sep):
                raise CompareError(f"archive {archive_path} member escapes destination: {m.name}")
        if hasattr(tarfile, "data_filter"):
            tf.extractall(real_dst, members=members, filter=_strict_tar_filter)
        else:
            tf.extractall(real_dst, members=members)


def resolve_pkg_root(unpacked_dir):
    entries = [e for e in sorted(os.listdir(unpacked_dir)) if not e.startswith(".")]
    if len(entries) == 1:
        only = os.path.join(unpacked_dir, entries[0])
        if os.path.isdir(only) and not os.path.islink(only):
            return only
    return unpacked_dir


def compute_pkg_fingerprint(pkg_arg, pkg_root):
    """Deterministic SHA-256 fingerprint binding resume state to the exact input package."""
    if os.path.isfile(pkg_arg):
        return ev.sha256_file(pkg_arg)
    h = hashlib.sha256()
    real_root = os.path.realpath(pkg_root)
    rels = []
    for rdir, dirs, files in os.walk(real_root, followlinks=False):
        dirs.sort()
        for fn in sorted(files):
            fp = os.path.join(rdir, fn)
            if os.path.islink(fp):
                raise CompareError(f"package directory contains symlink: {fp}")
            rel = os.path.relpath(fp, real_root).replace(os.sep, "/")
            rels.append((rel, fp))
    for rel, fp in sorted(rels):
        h.update(rel.encode("utf-8"))
        h.update(b"\x00")
        h.update(ev.sha256_file(fp).encode("ascii"))
        h.update(b"\n")
    return h.hexdigest()


def verify_pkg_sha256sums(pkg_root):
    sums_path = os.path.join(pkg_root, "SHA256SUMS")
    if not os.path.isfile(sums_path):
        return {"present": False, "checked": 0}
    real_root = os.path.realpath(pkg_root)
    checked = 0
    with open(sums_path, encoding="utf-8") as f:
        for lineno, raw_ln in enumerate(f, 1):
            ln = raw_ln.strip()
            if not ln or ln.startswith("#"):
                continue
            m = _RE_SHA_LINE.match(ln)
            if not m:
                raise CompareError(f"SHA256SUMS:{lineno}: malformed line: {ln[:80]!r}")
            exp_hex, rel = m.group(1).lower(), m.group(2).strip()
            if rel.startswith("./"):
                rel = rel[2:]
            if os.path.isabs(rel) or ".." in rel.replace("\\", "/").split("/"):
                raise CompareError(f"SHA256SUMS:{lineno}: unsafe relative path {rel!r}")
            target = os.path.join(pkg_root, *rel.split("/"))
            if os.path.islink(target):
                raise CompareError(f"SHA256SUMS:{lineno}: symlink refused {rel!r}")
            real_t = os.path.realpath(target)
            if not real_t.startswith(real_root + os.sep) or not os.path.isfile(real_t):
                raise CompareError(f"SHA256SUMS:{lineno}: missing file {rel!r}")
            got = ev.sha256_file(real_t)
            if got != exp_hex:
                raise CompareError(f"SHA256SUMS:{lineno}: {rel} sha256 mismatch (got {got[:16]} exp {exp_hex[:16]})")
            checked += 1
    return {"present": True, "checked": checked}


_SWAN_QTY_ALIAS = {
    "DEP": "Depth",
    "DEPT": "Depth",
    "DEPTH": "Depth",
    "HS": "Hsig",
    "HSI": "Hsig",
    "HSIG": "Hsig",
    "HSIGN": "Hsig",
    "RTP": "RTpeak",
    "RTPE": "RTpeak",
    "RTPEA": "RTpeak",
    "RTPEAK": "RTpeak",
    "TM01": "Tm01",
    "DIR": "Dir",
    "DSPR": "Dspr",
    "QB": "Qb",
    "DISSU": "Ssurf",
    "DISSUR": "Ssurf",
    "DISSURF": "Ssurf",
}
_SWAN_TIME_UNITS = {"SEC", "SECS", "SECOND", "SECONDS", "MIN", "MINS", "MINUTE", "MINUTES", "HR", "HRS", "HOUR", "HOURS", "DAY", "DAYS"}


def _strip_swan_comments(txt, deck_path="<deck>"):
    """Strip SWAN 41.51 comments matching ocpcre.ftn:1654,1692-1699 & ocpids.ftn:194-195.

    - Outside quotes, '$' toggles inline comment mode: a second '$' on the same line CLOSES
      the comment and resumes lexing; an unclosed '$' runs to end-of-line.
    - Outside quotes and comments, '!' ends the line (full-line / trailing comment).
    - Raises CompareError on unclosed quotes so hidden syntax cannot slip past.
    """
    out_lines = []
    for lineno, ln in enumerate(txt.splitlines(), 1):
        buf = []
        quote_ch = None
        in_comment = False
        for ch in ln:
            if in_comment:
                if ch == "$":
                    in_comment = False
                    buf.append(" ")
                continue
            if quote_ch is not None:
                buf.append(ch)
                if ch == quote_ch:
                    quote_ch = None
                continue
            if ch in ("'", '"'):
                quote_ch = ch
                buf.append(ch)
            elif ch == "$":
                in_comment = True
                buf.append(" ")
            elif ch == "!":
                break
            else:
                buf.append(ch)
        if quote_ch is not None:
            raise CompareError(f"unclosed quote in SWAN deck {deck_path!r}:{lineno}")
        out_lines.append("".join(buf))
    return "\n".join(out_lines)


def _swan_keywis(tok, prefix):
    """Match SWAN 41.51 KEYWIS(prefix) semantics (ocpcre.ftn:2415-2424): exact prefix match on identifier."""
    return len(tok) >= len(prefix) and tok.startswith(prefix)


def _map_swan_qty_keywis(up):
    """Map SWAN 41.51 output quantity keyword (exact or KEYWIS abbreviation) to canonical field name."""
    if up in _SWAN_QTY_ALIAS:
        return _SWAN_QTY_ALIAS[up]
    if _swan_keywis(up, "DEP"):
        return "Depth"
    if _swan_keywis(up, "HS"):
        return "Hsig"
    if _swan_keywis(up, "RTP") or _swan_keywis(up, "RPER"):
        return "RTpeak"
    if up == "TM01":
        return "Tm01"
    if up == "DIR":
        return "Dir"
    if _swan_keywis(up, "DSPR"):
        return "Dspr"
    if up == "QB":
        return "Qb"
    if _swan_keywis(up, "DISSU"):
        return "Ssurf"
    return None


_RE_MAT_SUBSTR = re.compile(r"\.mat", re.I)
_RE_CANON_MAT_FILENAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,123}\.mat$", re.I)


def _has_mat_substr(val):
    """Return True if val contains SWAN's case-insensitive '.mat' substring (swanout2.ftn:175)."""
    return bool(_RE_MAT_SUBSTR.search(val))


def _is_canonical_mat_filename(val):
    """Strict canonical MAT basename: zero leading/trailing spaces, zero '=', zero extra suffix after .mat."""
    if not _RE_CANON_MAT_FILENAME.fullmatch(val):
        return False
    if ".." in val or "/" in val or "\\" in val:
        return False
    return len(_RE_MAT_SUBSTR.findall(val)) == 1


def _split_unquoted_semicolons(line):
    """Split a single comment-stripped line on SWAN ';' end-of-record markers outside quotes (ocpcre.ftn:1683)."""
    parts = []
    buf = []
    quote_ch = None
    for ch in line:
        if quote_ch is not None:
            buf.append(ch)
            if ch == quote_ch:
                quote_ch = None
        elif ch in ("'", '"'):
            quote_ch = ch
            buf.append(ch)
        elif ch == ";":
            parts.append("".join(buf))
            buf = []
        else:
            buf.append(ch)
    parts.append("".join(buf))
    return parts


def _lex_swan_statement(stmt):
    """Tokenize one comment-stripped SWAN statement into [(is_quoted, raw_inner, upper_norm), ...]."""
    toks = []
    for raw in re.findall(r"'[^']*'|\"[^\"]*\"|[^\s,]+", stmt):
        if len(raw) >= 2 and raw[0] in ("'", '"') and raw[-1] == raw[0]:
            inner = raw[1:-1]
            toks.append((True, inner, raw.upper()))
        else:
            toks.append((False, raw, raw.upper()))
    return toks


def _read_and_strip_deck(deck_path):
    try:
        with open(deck_path, encoding="latin-1") as f:
            txt = f.read()
    except OSError as exc:
        raise CompareError(f"cannot read SWAN deck {deck_path!r}: {exc}") from exc
    return _strip_swan_comments(txt, deck_path=deck_path)


def _tokenize_deck_lines(deck_path, cleaned=None):
    """Read SWAN deck, strip inline/trailing comments, join continuations, and lex every statement.

    Refuses custom comment-character redefinitions (COMME*/COMID) so alternate comment chars
    cannot conceal commands or output requests.
    Returns [(raw_stmt, [(is_quoted, inner_val, upper_tok), ...]), ...].
    """
    if cleaned is None:
        cleaned = _read_and_strip_deck(deck_path)
    joined = re.sub(r"(?:&|(?<=\s)_)\s*\r?\n", " ", cleaned)
    stmts = []
    for raw_ln in joined.splitlines():
        for part in _split_unquoted_semicolons(raw_ln):
            s = part.strip()
            if not s:
                continue
            toks = _lex_swan_statement(s)
            if not toks:
                continue
            # Fail closed if deck attempts to redefine SWAN's comment character (e.g. SET ... COMMENT)
            if not toks[0][0] and _swan_keywis(toks[0][2], "SET"):
                for is_q, _val, up in toks[1:]:
                    if not is_q and (_swan_keywis(up, "COMME") or up == "COMID"):
                        raise CompareError(
                            f"comment character redefinition is forbidden in SWAN deck {deck_path!r}: {s[:120]!r}"
                        )
            stmts.append((s, toks))
    return stmts


def parse_deck_mat_blocks(deck_path):
    """Lock 1: Strict canonical SWAN BLO* parser + global '.mat' substring bijection (swanpre2.ftn:1171-1215, swanout2.ftn:175).

    Grammar: BLO* <frame> [NOHEAD*|FIL*|HEAD* [PAP*]] '<canon.mat>' [LAY* <n>] <quantities...> [OUT* <schedule...>]
    - Uses SWAN's exact NOHEAD/FIL and HEAD/PAP prefixes (rejects non-SWAN NOH/HEA).
    - Requires every .mat filename to be a quoted simple canonical basename matching ^[A-Za-z0-9][A-Za-z0-9._-]*\\.mat$
      with ZERO leading/trailing whitespace, ZERO '=' / FNAME= syntax, and ZERO extra suffix after .mat.
    - Enforces a global bijection: EVERY case-insensitive '.mat' substring in the comment-stripped deck text
      MUST correspond 1-to-1 with a canonically parsed BLO* output filename operand.
    Returns {mat_name: {'canon': set, 'tokens': list, 'specs': [(frame, header_mode, layout, schedule), ...]}}.
    """
    cleaned = _read_and_strip_deck(deck_path)
    total_mat_substrs = len(_RE_MAT_SUBSTR.findall(cleaned))
    parsed_mat_blocks = 0
    blocks = {}
    for stmt, toks in _tokenize_deck_lines(deck_path, cleaned=cleaned):
        is_blo = (not toks[0][0]) and _swan_keywis(toks[0][2], "BLO")
        if not is_blo:
            for _is_q, val, _up in toks:
                if _has_mat_substr(val):
                    raise CompareError(
                        f"unparsed .mat substring outside BLO* statement in {deck_path!r}: {stmt[:120]!r}"
                    )
            continue

        # Refuse any '=' / named-parameter syntax (e.g. FNAME='second.mat') on BLO* statements!
        for is_q, val, _up in toks:
            if not is_q and "=" in val:
                raise CompareError(
                    f"unsupported named-parameter '=' syntax in BLO* statement of {deck_path!r}: {stmt[:120]!r}"
                )

        # Positional BLO* operand 1: frame name (PSNAME, swanpre2.ftn:1178)
        if len(toks) < 3:
            raise CompareError(f"incomplete BLO* statement missing frame/filename in {deck_path!r}: {stmt[:120]!r}")
        _fq, frame_val, _fup = toks[1]
        if _has_mat_substr(frame_val):
            raise CompareError(
                f"ambiguous .mat substring in BLO* frame operand ({frame_val!r}) in {deck_path!r}: {stmt[:120]!r}"
            )
        frame = frame_val.strip().upper()
        idx = 2

        # Exact SWAN header/file prefixes before filename (swanpre2.ftn:1195-1208): NOHEAD/FIL or HEAD/PAP ONLY!
        header_mode = "DEFAULT"
        if idx < len(toks) and not toks[idx][0]:
            kw = toks[idx][2]
            if _swan_keywis(kw, "NOHEAD") or _swan_keywis(kw, "FIL"):
                header_mode = "NOHEAD"
                idx += 1
            elif _swan_keywis(kw, "HEAD"):
                header_mode = "HEAD"
                idx += 1
                if idx < len(toks) and not toks[idx][0] and _swan_keywis(toks[idx][2], "PAP"):
                    idx += 1
            elif _swan_keywis(kw, "PAP"):
                header_mode = "HEAD"
                idx += 1

        # Positional BLO* output filename operand (FILENM)
        if idx >= len(toks):
            raise CompareError(f"incomplete BLO* statement missing output filename in {deck_path!r}: {stmt[:120]!r}")
        fn_quoted, fname_raw, _fnup = toks[idx]
        idx += 1

        # Any '.mat' substring anywhere in the remaining tail is ambiguous/unparsed -> fail closed!
        for _tq, tval, _tup in toks[idx:]:
            if _has_mat_substr(tval):
                raise CompareError(
                    f"ambiguous/unparsed .mat substring ({tval!r}) in BLO* tail of {deck_path!r}: {stmt[:120]!r}"
                )

        if not _has_mat_substr(fname_raw):
            # Clean non-MAT BLO* output (e.g. .vtk / .dat) with no '.mat' substring anywhere
            continue

        # Must be a quoted, strictly canonical .mat basename (no spaces, no extra suffix, no '=')
        if not fn_quoted or not _is_canonical_mat_filename(fname_raw):
            raise CompareError(
                f"non-canonical .mat filename operand ({fname_raw!r}) in BLO* statement of {deck_path!r}: {stmt[:120]!r}"
            )
        fn = fname_raw
        _validate_safe_segment(fn, "deck MAT filename")
        parsed_mat_blocks += 1

        layout = None
        schedule = ()
        canon = set()
        tokens = []
        i = idx
        while i < len(toks):
            is_q, val, up = toks[i]
            if not is_q and _swan_keywis(up, "LAY"):
                if i + 1 >= len(toks):
                    raise CompareError(f"malformed LAY* clause in {deck_path!r}: {stmt[:120]!r}")
                layout = toks[i + 1][1].strip().upper()
                i += 2
                continue
            if not is_q and _swan_keywis(up, "NOHEAD"):
                header_mode = "NOHEAD"
                i += 1
                continue
            if not is_q and _swan_keywis(up, "HEAD"):
                header_mode = "HEAD"
                i += 1
                continue
            if not is_q and _swan_keywis(up, "OUT"):
                # SWAN swanpre2.ftn:1482-1487,2468: KEYWIS('OUT') consumes TBEG + DELT + UNIT verbatim!
                sched_part = [t[1].strip().upper() for t in toks[i + 1:]]
                if not sched_part:
                    raise CompareError(f"malformed OUT* schedule with no arguments in {deck_path!r}: {stmt[:120]!r}")
                schedule = tuple(sched_part)
                break
            if is_q:
                tokens.append(up)
                i += 1
                continue
            mapped = _map_swan_qty_keywis(up)
            if mapped is not None:
                canon.add(mapped)
                tokens.append(mapped)
            else:
                tokens.append(up)
            i += 1
        ent = blocks.setdefault(fn, {"canon": set(), "tokens": [], "specs": []})
        ent["canon"].update(canon)
        ent["tokens"].extend(tokens)
        ent["specs"].append((frame, header_mode, layout, schedule))

    # Global '.mat' substring bijection (Lock 1): EVERY '.mat' in comment-stripped text must be accounted for!
    if parsed_mat_blocks != total_mat_substrs:
        raise CompareError(
            f"unparsed .mat substring(s) in SWAN deck {deck_path!r} "
            f"(found {total_mat_substrs} '.mat' occurrences, canonically parsed {parsed_mat_blocks})"
        )
    return blocks


def detect_deck_mat_outputs(deck_path):
    """Extract MAT output filenames referenced by BLO* statements (propagates CompareError on unparsed .mat)."""
    blocks = parse_deck_mat_blocks(deck_path)
    return list(blocks.keys())


def resolve_expected_mats(binfo, mode):
    """Return expected MAT census ALWAYS retaining every deck-requested BLO* .mat output (Fix B2)."""
    deck_path = (binfo.get("modes") or {}).get(mode)
    deck_mats = detect_deck_mat_outputs(deck_path) if deck_path else []
    listed = list((binfo.get("expected_mats") or {}).get(mode) or [])
    out = []
    for m in deck_mats + listed:
        if m and m not in out:
            out.append(m)
    return out


def validate_basin_mode_decks(binfo):
    """Validate DISSURF mode decks are distinct, match BLO* specs, and match full-deck token stream except DISSURF (Fix B2)."""
    bname = binfo["basin"]
    modes = binfo["modes"]
    if "with_dissurf" in modes and "no_dissurf" in modes:
        pw = modes["with_dissurf"]
        pn = modes["no_dissurf"]
        if os.path.realpath(pw) == os.path.realpath(pn):
            raise CompareError(
                f"basin {bname}: with_dissurf and no_dissurf point to the exact same deck ({pw!r})"
            )
        hw = ev.sha256_file(pw)
        hn = ev.sha256_file(pn)
        if hw == hn:
            raise CompareError(
                f"basin {bname}: with_dissurf and no_dissurf decks have identical content (sha256={hw[:16]})"
            )
        bw = parse_deck_mat_blocks(pw)
        bn = parse_deck_mat_blocks(pn)
        if not bw or not bn:
            raise CompareError(
                f"basin {bname}: paired with_dissurf/no_dissurf decks must declare BLO* .mat output requests"
            )
        if set(bw) != set(bn):
            raise CompareError(
                f"basin {bname}: with_dissurf MAT outputs {sorted(bw)} != no_dissurf MAT outputs {sorted(bn)}"
            )
        exp_m = binfo.get("expected_mats") or {}
        if "with_dissurf" in exp_m and "no_dissurf" in exp_m and set(exp_m["with_dissurf"]) != set(exp_m["no_dissurf"]):
            raise CompareError(
                f"basin {bname}: expected_mats mismatch between with_dissurf ({exp_m['with_dissurf']}) "
                f"and no_dissurf ({exp_m['no_dissurf']})"
            )
        for mf in sorted(bw):
            if bw[mf]["specs"] != bn[mf]["specs"]:
                raise CompareError(
                    f"basin {bname}: with_dissurf vs no_dissurf BLO* '{mf}' frame/header/layout/schedule differ "
                    f"(with={bw[mf]['specs']!r} vs no={bn[mf]['specs']!r})"
                )
            w_canon = bw[mf]["canon"]
            n_canon = bn[mf]["canon"]
            if "Ssurf" not in w_canon:
                raise CompareError(
                    f"basin {bname}: with_dissurf deck BLO* '{mf}' does not request DISSURF"
                )
            if "Ssurf" in n_canon:
                raise CompareError(
                    f"basin {bname}: no_dissurf deck BLO* '{mf}' must not request DISSURF"
                )
            miss_core = [f for f in SEVEN_CORE_FIELDS if f not in n_canon]
            if miss_core:
                raise CompareError(
                    f"basin {bname}: no_dissurf deck BLO* '{mf}' missing core output request(s): {miss_core}"
                )
            w_base = [t for t in bw[mf]["tokens"] if t != "Ssurf"]
            n_base = list(bn[mf]["tokens"])
            if w_base != n_base:
                raise CompareError(
                    f"basin {bname}: with_dissurf vs no_dissurf BLO* '{mf}' base output requests differ "
                    f"(with_minus_dissurf={w_base!r} vs no={n_base!r})"
                )

        # Full-deck normalized token-stream parity: IDENTICAL everywhere except DISSU* in BLO* statements!
        w_lines = _tokenize_deck_lines(pw)
        n_lines = _tokenize_deck_lines(pn)
        if len(w_lines) != len(n_lines):
            raise CompareError(
                f"basin {bname}: with_dissurf ({len(w_lines)} statements) vs no_dissurf ({len(n_lines)} statements) "
                "must differ ONLY by DISSURF in BLO* output requests"
            )
        removed_dissurf_total = 0
        for idx, ((_wraw, wtoks), (_nraw, ntoks)) in enumerate(zip(w_lines, n_lines), 1):
            w_norm = [t[2] for t in wtoks]
            n_norm = [t[2] for t in ntoks]
            w_is_blo = bool(wtoks and not wtoks[0][0] and _swan_keywis(wtoks[0][2], "BLO"))
            n_is_blo = bool(ntoks and not ntoks[0][0] and _swan_keywis(ntoks[0][2], "BLO"))
            if w_is_blo and n_is_blo:
                if any((not t[0]) and _swan_keywis(t[2], "DISSU") for t in ntoks):
                    raise CompareError(f"basin {bname}: no_dissurf statement #{idx} contains DISSURF")
                w_stripped = [t[2] for t in wtoks if not ((not t[0]) and _swan_keywis(t[2], "DISSU"))]
                removed_dissurf_total += len(wtoks) - len(w_stripped)
                if w_stripped != n_norm:
                    raise CompareError(
                        f"basin {bname}: with_dissurf vs no_dissurf BLO* statement #{idx} differs beyond DISSURF "
                        f"(with_minus_dissurf={w_stripped!r} vs no={n_norm!r})"
                    )
            else:
                if w_norm != n_norm:
                    raise CompareError(
                        f"basin {bname}: with_dissurf vs no_dissurf non-BLO* statement #{idx} differs "
                        f"(with={w_norm!r} vs no={n_norm!r})"
                    )
        if removed_dissurf_total < 1:
            raise CompareError(f"basin {bname}: with_dissurf deck does not add DISSURF on any BLO* statement")
    elif "with_dissurf" in modes:
        bw = parse_deck_mat_blocks(modes["with_dissurf"])
        if bw and not any("Ssurf" in v["canon"] for v in bw.values()):
            raise CompareError(f"basin {bname}: with_dissurf deck does not request DISSURF in any BLO* .mat")
    elif "no_dissurf" in modes:
        bn = parse_deck_mat_blocks(modes["no_dissurf"])
        if bn and any("Ssurf" in v["canon"] for v in bn.values()):
            raise CompareError(f"basin {bname}: no_dissurf deck must not request DISSURF in any BLO* .mat")


def _validate_manifest_relpath(rel, label):
    if not ev.is_nonempty_str(rel):
        raise CompareError(f"{label}: empty path")
    norm = rel.replace("\\", "/")
    if os.path.isabs(norm) or ".." in norm.split("/"):
        raise CompareError(f"{label}: unsafe relative path {rel!r}")
    return norm


def discover_basins(pkg_root):
    """Discover basins and modes strictly contained inside pkg_root with unique safe names.

    Returns list of dicts:
      {"basin": str, "dir": str, "modes": {mode: deck_path}, "expected_mats": {mode: [...]},
       "required_fields": dict|None, "spot_pins": [...]}
    """
    real_root = os.path.realpath(pkg_root)
    manifest_path = os.path.join(pkg_root, "manifest.json")
    manifest_obj = None
    if os.path.isfile(manifest_path):
        manifest_obj = ev.load_strict(manifest_path)

    basins = []
    seen_basins = set()
    if type(manifest_obj) is dict and "basins" in manifest_obj:
        raw_basins = manifest_obj["basins"]
        items = []
        if type(raw_basins) is list:
            items = raw_basins
        elif type(raw_basins) is dict:
            for k, v in raw_basins.items():
                if type(v) is dict:
                    item = dict(v)
                    item.setdefault("basin", k)
                    items.append(item)
        for idx, item in enumerate(items):
            if type(item) is not dict:
                raise CompareError(f"manifest.json basins[{idx}] must be an object")
            bname = item.get("basin") or item.get("id") or item.get("name")
            _validate_safe_segment(bname, f"manifest basins[{idx}].basin")
            if bname in seen_basins:
                raise CompareError(f"manifest.json duplicate basin name: {bname!r}")
            seen_basins.add(bname)

            rel_dir = item.get("dir") or item.get("path") or os.path.join("basins", bname)
            rel_dir = _validate_manifest_relpath(rel_dir, f"basin {bname}.dir")
            bdir = os.path.join(real_root, *rel_dir.split("/"))
            if not os.path.isdir(bdir):
                alt = os.path.join(real_root, bname)
                if os.path.isdir(alt):
                    bdir = alt
                else:
                    raise CompareError(f"basin {bname}: directory not found ({bdir})")
            real_bdir = _ensure_contained_path(real_root, bdir, f"basin {bname}.dir")

            modes = {}
            decks_map = item.get("decks") if type(item.get("decks")) is dict else {}
            for mkey, alt_keys in (
                ("with_dissurf", ("with_dissurf", "child_with_dissurf")),
                ("no_dissurf", ("no_dissurf", "child_no_dissurf")),
            ):
                cand = None
                for ak in alt_keys:
                    if ev.is_nonempty_str(decks_map.get(ak)):
                        cand = decks_map[ak]
                        break
                    if ev.is_nonempty_str(item.get(ak)):
                        cand = item[ak]
                        break
                if cand:
                    norm_c = _validate_manifest_relpath(cand, f"basin {bname}.{mkey}")
                    p = os.path.join(real_bdir, *norm_c.split("/"))
                    if not os.path.isfile(p):
                        p2 = os.path.join(real_root, *norm_c.split("/"))
                        if os.path.isfile(p2):
                            p = p2
                    if not os.path.isfile(p):
                        raise CompareError(f"basin {bname}: deck for {mkey} not found: {cand}")
                    modes[mkey] = _ensure_contained_path(real_root, p, f"basin {bname}.{mkey}")
            if not modes:
                modes = _discover_modes_in_dir(real_bdir, real_root)
            if not modes:
                raise CompareError(f"basin {bname}: no .swn decks discovered in {real_bdir}")

            exp_mats = {}
            man_mats = item.get("expected_outputs") or item.get("mat_files")
            for mkey, dp in modes.items():
                _validate_safe_segment(mkey, f"basin {bname}.mode")
                deck_dm = detect_deck_mat_outputs(dp)
                man_list = []
                if type(man_mats) is dict and type(man_mats.get(mkey)) is list:
                    man_list = [_validate_safe_segment(x, f"basin {bname}.mat") for x in man_mats[mkey]]
                elif type(man_mats) is list:
                    man_list = [_validate_safe_segment(x, f"basin {bname}.mat") for x in man_mats]
                # ALWAYS retain EVERY deck-requested MAT output (manifest may only add, NEVER drop!)
                merged_dm = []
                for mf in deck_dm + man_list:
                    if mf not in merged_dm:
                        merged_dm.append(mf)
                exp_mats[mkey] = merged_dm

            req_fields_raw = item.get("required_fields")
            req_fields = None
            if req_fields_raw is not None:
                if type(req_fields_raw) is not dict:
                    raise CompareError(f"basin {bname}: required_fields must be a JSON object")
                req_fields = {
                    mk: _normalize_and_check_required_fields(mv, mk, f"manifest basin {bname}.required_fields")
                    for mk, mv in req_fields_raw.items()
                }
            pins = item.get("spot_pins") if "spot_pins" in item else item.get("spots", [])
            if type(pins) is not list:
                raise CompareError(f"basin {bname}: spot_pins must be a list")
            binfo = {
                "basin": bname,
                "dir": real_bdir,
                "modes": modes,
                "expected_mats": exp_mats,
                "required_fields": req_fields,
                "spot_pins": pins,
            }
            validate_basin_mode_decks(binfo)
            basins.append(binfo)
        if basins:
            return basins

    # Fallback: directory scan under <pkg_root>/basins/ or <pkg_root>/
    scan_root = os.path.join(real_root, "basins") if os.path.isdir(os.path.join(real_root, "basins")) else real_root
    for name in sorted(os.listdir(scan_root)):
        bdir = os.path.join(scan_root, name)
        if not os.path.isdir(bdir) or os.path.islink(bdir) or name.startswith(".") or name.startswith("_"):
            continue
        _validate_safe_segment(name, "basin dir")
        real_bdir = _ensure_contained_path(real_root, bdir, f"basin {name}")
        modes = _discover_modes_in_dir(real_bdir, real_root)
        if modes:
            exp_mats = {mk: detect_deck_mat_outputs(dp) for mk, dp in modes.items()}
            binfo = {
                "basin": name,
                "dir": real_bdir,
                "modes": modes,
                "expected_mats": exp_mats,
                "required_fields": None,
                "spot_pins": [],
            }
            validate_basin_mode_decks(binfo)
            basins.append(binfo)
    if not basins:
        raise CompareError(f"no basins with .swn decks found in {pkg_root}")
    return basins


def _discover_modes_in_dir(bdir, real_root):
    modes = {}
    w = os.path.join(bdir, "child_with_dissurf.swn")
    n = os.path.join(bdir, "child_no_dissurf.swn")
    if os.path.isfile(w):
        modes["with_dissurf"] = _ensure_contained_path(real_root, w, "child_with_dissurf.swn")
    if os.path.isfile(n):
        modes["no_dissurf"] = _ensure_contained_path(real_root, n, "child_no_dissurf.swn")
    if modes:
        return modes
    for fn in sorted(os.listdir(bdir)):
        if not fn.lower().endswith(".swn"):
            continue
        low = fn.lower()
        p = os.path.join(bdir, fn)
        if "with_dissurf" in low and "with_dissurf" not in modes:
            modes["with_dissurf"] = _ensure_contained_path(real_root, p, fn)
        elif ("no_dissurf" in low or "nodissurf" in low) and "no_dissurf" not in modes:
            modes["no_dissurf"] = _ensure_contained_path(real_root, p, fn)
    if modes:
        return modes
    for cand in ("INPUT.swn", "INPUT"):
        p = os.path.join(bdir, cand)
        if os.path.isfile(p):
            modes["default"] = _ensure_contained_path(real_root, p, cand)
            return modes
    swns = sorted(fn for fn in os.listdir(bdir) if fn.lower().endswith(".swn"))
    if len(swns) == 1:
        modes["default"] = _ensure_contained_path(real_root, os.path.join(bdir, swns[0]), swns[0])
    return modes


# ==============================================================================
# CPU Sub-Mask Slicing, GPU Lock, Private 0700 TMPDIR, Process-Group Cutoff
# ==============================================================================
def slice_cpu_masks(cpus_spec, threads_per_worker):
    """Partition CPU list spec (e.g. '14,15,30,31') into disjoint sub-masks of size threads_per_worker."""
    if not (type(threads_per_worker) is int and threads_per_worker >= 1):
        raise CompareError(f"--nightly-threads must be int >= 1, got {threads_per_worker!r}")
    cpus = ev.parse_cpu_list(cpus_spec)
    if len(cpus) < threads_per_worker:
        raise CompareError(f"CPU list {cpus_spec!r} ({len(cpus)} CPUs) < --nightly-threads {threads_per_worker}")
    n_workers = len(cpus) // threads_per_worker
    masks = []
    for w in range(n_workers):
        chunk = cpus[w * threads_per_worker:(w + 1) * threads_per_worker]
        masks.append(",".join(str(c) for c in chunk))
    return masks


class FileFlock:
    """Advisory flock context manager that NEVER forces or unlinks the lockfile."""

    def __init__(self, path, deadline_dt=None, timeout_s=None, reserve_s=None):
        self.path = path
        self.deadline_dt = deadline_dt
        self.timeout_s = timeout_s
        self.reserve_s = DEADLINE_RESERVE_S if reserve_s is None else float(reserve_s)
        self.fd = None
        self.acquired_utc = None
        self.wait_s = 0.0

    def __enter__(self):
        # Check absolute deadline BEFORE touching or acquiring the lock (even if idle!)
        now_rem = seconds_until(self.deadline_dt)
        if now_rem is not None and now_rem <= self.reserve_s:
            raise CompareError(
                f"GPU deadline reserve reached before acquiring lock {self.path} ({now_rem:.2f}s <= {self.reserve_s}s)"
            )
        parent = os.path.dirname(os.path.abspath(self.path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        try:
            self.fd = os.open(self.path, os.O_CREAT | os.O_RDWR, 0o664)
        except PermissionError:
            self.fd = os.open(self.path, os.O_RDONLY)
        t0 = time.perf_counter()
        while True:
            now_rem = seconds_until(self.deadline_dt)
            if now_rem is not None and now_rem <= self.reserve_s:
                os.close(self.fd)
                self.fd = None
                raise CompareError(
                    f"GPU deadline reserve reached while waiting for lock {self.path} ({now_rem:.2f}s <= {self.reserve_s}s)"
                )
            try:
                fcntl.flock(self.fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                post_rem = seconds_until(self.deadline_dt)
                if post_rem is not None and post_rem <= self.reserve_s:
                    try:
                        fcntl.flock(self.fd, fcntl.LOCK_UN)
                    finally:
                        os.close(self.fd)
                        self.fd = None
                    raise CompareError(
                        f"GPU deadline reserve reached at lock acquisition {self.path} ({post_rem:.2f}s <= {self.reserve_s}s)"
                    )
                self.wait_s = round(time.perf_counter() - t0, 3)
                self.acquired_utc = utc_iso()
                return self
            except BlockingIOError:
                pass
            if self.timeout_s is not None and (time.perf_counter() - t0) >= self.timeout_s:
                os.close(self.fd)
                self.fd = None
                raise CompareError(f"Timed out after {self.timeout_s}s waiting for GPU lock {self.path}")
            sleep_s = 0.05
            if now_rem is not None:
                sleep_s = max(0.01, min(0.05, now_rem - self.reserve_s))
            time.sleep(sleep_s)

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self.fd is not None:
            try:
                fcntl.flock(self.fd, fcntl.LOCK_UN)
            finally:
                os.close(self.fd)
                self.fd = None
        return False


def sample_nvidia_smi_mem_mib():
    """Return current GPU memory.used MiB from nvidia-smi (max across GPUs) or None if unavailable."""
    try:
        cp = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=0.5,
            check=False,
        )
        if cp.returncode != 0:
            return None
        vals = []
        for ln in cp.stdout.splitlines():
            s = ln.strip()
            if s:
                vals.append(float(s))
        return max(vals) if vals else None
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return None


def read_console_tail(console_path, max_bytes=2000):
    """Read up to the last max_bytes of a subprocess console log file (called OUTSIDE GPU flock!)."""
    if not console_path or not os.path.isfile(console_path):
        return ""
    try:
        with open(console_path, "rb") as f:
            f.seek(0, os.SEEK_END)
            sz = f.tell()
            f.seek(max(0, sz - max_bytes))
            raw_c = f.read(max_bytes)
        return raw_c.decode("utf-8", errors="replace")
    except OSError:
        return ""


def run_process_with_pg_cutoff(
    argv,
    cwd,
    env,
    timeout_s,
    deadline_dt=None,
    sample_vram=False,
    grace_s=None,
    reserve_s=None,
    console_path=None,
    read_console=True,
    join_telemetry=True,
):
    """Run argv in its own process group (setsid) stopping STRICTLY before deadline_dt (reserving reserve_s).

    SIGTERM fires at `deadline_dt - reserve_s`, SIGKILL after `grace_s`, ensuring child termination,
    reaping, and lock release complete STRICTLY BEFORE `deadline_dt`.
    When `read_console=False` and `join_telemetry=False` (used inside GPU flock!), neither console
    reads nor telemetry thread joins run inside the critical section; callers finalize after unlock.
    """
    eff_reserve = DEADLINE_RESERVE_S if reserve_s is None else float(reserve_s)
    if grace_s is None:
        eff_grace = 3.0 if eff_reserve >= 3.5 else max(0.05, eff_reserve * 0.4)
    else:
        eff_grace = float(grace_s)
    stop_deadline = None
    if deadline_dt is not None:
        stop_deadline = deadline_dt - datetime.timedelta(seconds=max(eff_reserve, eff_grace + 0.05))
        if seconds_until(stop_deadline) <= 0.0:
            return {
                "rc": -15,
                "timed_out": True,
                "deadline_hit": True,
                "wall_s": 0.0,
                "peak_rss_mib": None,
                "peak_vram_mib": None,
                "console_path": console_path,
                "console_tail": "skipped: absolute deadline reserve already reached before launch",
            }

    eff_timeout = float(timeout_s) if timeout_s is not None else None
    if stop_deadline is not None:
        rem = seconds_until(stop_deadline)
        eff_timeout = rem if eff_timeout is None else min(eff_timeout, rem)

    stop_evt = threading.Event()
    vram_box = [None]

    def _vram_loop():
        while not stop_evt.is_set():
            m = sample_nvidia_smi_mem_mib()
            if m is not None and (vram_box[0] is None or m > vram_box[0]):
                vram_box[0] = m
            stop_evt.wait(0.25)

    if console_path is None:
        fd, console_path = tempfile.mkstemp(prefix=".console_", suffix=".log", dir=cwd)
        lo_ctx = os.fdopen(fd, "wb")
    else:
        lo_ctx = open(console_path, "wb")

    t0 = time.perf_counter()
    timed_out = False
    deadline_hit = False
    ru_maxrss_kib = None
    rc = -1
    vt = None

    with lo_ctx as lo:
        p = subprocess.Popen(
            argv,
            cwd=cwd,
            env=env,
            stdout=lo,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
        )
        pgid = p.pid
        if sample_vram:
            vt = threading.Thread(target=_vram_loop, daemon=True)
            vt.start()
        try:
            while True:
                wpid, status, rusage = os.wait4(p.pid, os.WNOHANG)
                if wpid == p.pid:
                    rc = os.waitstatus_to_exitcode(status)
                    p.returncode = rc
                    ru_maxrss_kib = rusage.ru_maxrss
                    break
                elapsed = time.perf_counter() - t0
                rem_stop = seconds_until(stop_deadline)
                hit_dl = rem_stop is not None and rem_stop <= 0.0
                hit_to = eff_timeout is not None and elapsed >= eff_timeout
                if hit_dl or hit_to:
                    timed_out = True
                    deadline_hit = hit_dl
                    reaped = _kill_process_group(pgid, p.pid, eff_grace)
                    if reaped is not None:
                        status, rusage = reaped
                        rc = os.waitstatus_to_exitcode(status)
                        ru_maxrss_kib = rusage.ru_maxrss
                    else:
                        try:
                            _wpid, status, rusage = os.wait4(p.pid, 0)
                            rc = os.waitstatus_to_exitcode(status)
                            ru_maxrss_kib = rusage.ru_maxrss
                        except ChildProcessError:
                            rc = -9
                    p.returncode = rc
                    break
                time.sleep(0.05)
        finally:
            stop_evt.set()
            if join_telemetry and vt is not None:
                vt.join(timeout=0.5 if deadline_hit else 1.5)
            try:
                os.killpg(pgid, signal.SIGKILL)
            except OSError:
                pass

    wall_s = round(time.perf_counter() - t0, 4)
    peak_rss_mib = round(ru_maxrss_kib / 1024.0, 2) if (type(ru_maxrss_kib) is int and ru_maxrss_kib >= 0) else None
    tail = read_console_tail(console_path) if read_console else None
    res = {
        "rc": rc,
        "timed_out": timed_out,
        "deadline_hit": deadline_hit,
        "wall_s": wall_s,
        "peak_rss_mib": peak_rss_mib,
        "peak_vram_mib": vram_box[0],
        "console_path": console_path,
        "console_tail": tail,
    }
    if not join_telemetry and vt is not None:
        res["_vram_thread"] = vt
        res["_vram_box"] = vram_box
        res["_vram_stop_evt"] = stop_evt
    return res


def _kill_process_group(pgid, pid, grace_s):
    try:
        os.killpg(pgid, signal.SIGTERM)
    except OSError:
        pass
    t_end = time.perf_counter() + grace_s
    while time.perf_counter() < t_end:
        try:
            wpid, st, ru = os.wait4(pid, os.WNOHANG)
            if wpid == pid:
                try:
                    os.killpg(pgid, signal.SIGKILL)
                except OSError:
                    pass
                return st, ru
        except ChildProcessError:
            return None
        time.sleep(0.05)
    try:
        os.killpg(pgid, signal.SIGKILL)
    except OSError:
        pass
    return None


def stage_isolated_workdir(basin_dir, deck_path, workdir, out_real=None, pkg_real=None):
    """Copy non-.swn basin inputs into isolated workdir and place selected deck as INPUT."""
    if out_real is not None:
        _ensure_safe_output_subpath(out_real, pkg_real, workdir, "workdir", is_dir=True, create=False)
    if os.path.islink(workdir):
        raise CompareError(f"workdir must not be a symlink: {workdir!r}")
    if os.path.lexists(workdir):
        shutil.rmtree(workdir)
    os.makedirs(workdir, exist_ok=True)
    for fn in sorted(os.listdir(basin_dir)):
        src = os.path.join(basin_dir, fn)
        if fn.lower().endswith(".swn") or fn in ("INPUT", "PRINT", "norm_end", "Errfile", "swaninit", "swg_run.jsonl"):
            continue
        if fn.lower().endswith(".mat"):
            continue
        if os.path.islink(src):
            raise CompareError(f"symlink refused inside basin input dir: {src!r}")
        dst = os.path.join(workdir, fn)
        if os.path.isdir(src):
            shutil.copytree(src, dst, symlinks=False)
        elif os.path.isfile(src):
            shutil.copyfile(src, dst)
    if os.path.islink(deck_path):
        raise CompareError(f"symlink deck refused: {deck_path!r}")
    shutil.copyfile(deck_path, os.path.join(workdir, "INPUT"))


def snapshot_staged_mat_hashes(workdir):
    """Snapshot regular pre-staged files whose basename contains '.mat' (Lock 2)."""
    snap = {}
    if not os.path.isdir(workdir):
        return snap
    real_wd = os.path.realpath(workdir)
    for rdir, dirs, files in os.walk(real_wd, followlinks=False):
        dirs.sort()
        for fn in sorted(files):
            if not _has_mat_substr(fn):
                continue
            fp = os.path.join(rdir, fn)
            if os.path.islink(fp) or not os.path.isfile(fp):
                continue
            st = os.lstat(fp)
            rel = os.path.relpath(fp, real_wd).replace(os.sep, "/")
            snap[rel] = {
                "sha256": ev.sha256_file(fp),
                "dev": st.st_dev,
                "ino": st.st_ino,
                "size": st.st_size,
            }
    return snap


def find_unexpected_mat_files(workdir, expected_mats, staged_mat_hashes=None):
    """Lock 2: Post-run isolated workdir census catching ANY unexpected '.mat'-substring entry produced by SWAN.

    Inspects BOTH dirnames and filenames from os.walk(followlinks=False) so regular files, symlinks to files,
    symlinks to directories, directories, FIFOs, etc. matching '.mat' (case-insensitive) are ALL checked.
    Pre-staged input files matching '.mat' substring are exempted ONLY if they remain a regular non-symlink
    file with identical (dev, ino, size, sha256) to the pre-run snapshot.
    """
    exp_set = set(expected_mats or [])
    staged_map = staged_mat_hashes if isinstance(staged_mat_hashes, dict) else {}
    unexpected = []
    if not os.path.isdir(workdir):
        return unexpected
    real_wd = os.path.realpath(workdir)
    for rdir, dirs, files in os.walk(real_wd, followlinks=False):
        dirs.sort()
        for name in sorted(dirs) + sorted(files):
            if not _has_mat_substr(name):
                continue
            fp = os.path.join(rdir, name)
            rel = os.path.relpath(fp, real_wd).replace(os.sep, "/")
            if rel in exp_set:
                if not os.path.islink(fp) and os.path.isfile(fp):
                    continue
            exp_meta = staged_map.get(rel)
            if isinstance(exp_meta, dict):
                try:
                    if not os.path.islink(fp) and os.path.isfile(fp):
                        st = os.lstat(fp)
                        if (
                            st.st_dev == exp_meta["dev"]
                            and st.st_ino == exp_meta["ino"]
                            and st.st_size == exp_meta["size"]
                            and ev.sha256_file(fp) == exp_meta["sha256"]
                        ):
                            continue
                except (OSError, KeyError):
                    pass
            unexpected.append(rel)
    return sorted(set(unexpected))


def collect_output_files(workdir, deck_path, expected_mats, include_swg_record):
    """Select ONLY allowed output files from workdir."""
    deck_mats = set(detect_deck_mat_outputs(deck_path)) | set(expected_mats or [])
    exact_set = set(RAW_GPU_EXACT if include_swg_record else RAW_CPU_EXACT)
    picked = []
    for fn in sorted(os.listdir(workdir)):
        p = os.path.join(workdir, fn)
        if not os.path.isfile(p) or os.path.islink(p):
            continue
        keep = fn in exact_set or fn in deck_mats
        if not keep:
            for pat in RAW_GPU_GLOBS:
                if fnmatch.fnmatch(fn, pat):
                    keep = True
                    break
        if keep:
            _validate_safe_segment(fn, "output filename")
            picked.append(fn)
    return picked


def _has_dot_component(rel_path):
    return any(part.startswith(".") for part in rel_path.split("/"))


def scan_dir_disk_usage(root_dir, exclude_rel_prefix=None, exclude_skip_hidden=True):
    """Walk EVERY entry under root_dir on disk (including hidden/dot files & dirs!) and return ({rel: info}, total_bytes)."""
    if os.path.islink(root_dir):
        raise CompareError(f"retained output root must not be a symlink: {root_dir!r}")
    if not os.path.isdir(root_dir):
        return {}, 0
    real_root = os.path.realpath(root_dir)
    files_map = {}
    total = 0
    for rdir, dirs, files in os.walk(real_root, followlinks=False):
        dirs.sort()
        for d in dirs:
            dp = os.path.join(rdir, d)
            if os.path.islink(dp):
                raise CompareError(f"unexpected symlink directory in retained output tree: {dp!r}")
        for fn in sorted(files):
            fp = os.path.join(rdir, fn)
            if os.path.islink(fp):
                raise CompareError(f"unexpected symlink in retained output tree: {fp!r}")
            if not os.path.isfile(fp):
                raise CompareError(f"unexpected non-regular file in retained output tree: {fp!r}")
            rel = os.path.relpath(fp, real_root).replace(os.sep, "/")
            if exclude_rel_prefix and rel.startswith(exclude_rel_prefix):
                if not (exclude_skip_hidden and _has_dot_component(rel)):
                    continue
            sz = os.lstat(fp).st_size
            files_map[rel] = {"bytes": sz, "path": fp}
            total += sz
    return files_map, total


def scan_and_hash_tree(root_dir, max_bytes=None):
    """Return ({rel: {"sha256": hex64, "bytes": int}}, total_bytes) directly from on-disk files.

    Enforces max_bytes BEFORE hashing so over-cap files (including sparse hidden files) fail immediately.
    """
    fmap, total = scan_dir_disk_usage(root_dir)
    if max_bytes is not None and total > max_bytes:
        raise CompareError(f"retained directory {root_dir} exceeds hard cap ({total} > {max_bytes})")
    out = {}
    for rel in sorted(fmap):
        out[rel] = {"sha256": ev.sha256_file(fmap[rel]["path"]), "bytes": fmap[rel]["bytes"]}
    return out, total


def verify_retained_manifest(
    root_dir, manifest_path, max_bytes=None, expected_identity=None, expected_manifest_sha256=None
):
    """Fail-closed check that manifest_path exists, matches phase identity, and matches EVERY on-disk file (incl. hidden)."""
    if os.path.islink(manifest_path):
        raise CompareError(f"retained manifest must not be a symlink: {manifest_path!r}")
    if not os.path.isfile(manifest_path):
        raise CompareError(f"missing retained manifest: {manifest_path}")
    if expected_manifest_sha256 is not None:
        got_msha = ev.sha256_file(manifest_path)
        if got_msha != expected_manifest_sha256:
            raise CompareError(
                f"{manifest_path}: manifest SHA-256 mismatch vs completed phase binding "
                f"(got {got_msha[:16]} exp {expected_manifest_sha256[:16]})"
            )
    doc = ev.load_strict(manifest_path)
    if type(doc) is not dict or type(doc.get("files")) is not dict:
        raise CompareError(f"malformed retained manifest: {manifest_path}")
    if expected_identity is not None:
        man_id = doc.get("identity")
        if type(man_id) is not dict or man_id != expected_identity:
            raise CompareError(
                f"{manifest_path}: retained manifest identity mismatch (manifest={man_id!r} expected={expected_identity!r})"
            )
    disk_files, disk_total = scan_and_hash_tree(root_dir, max_bytes=max_bytes)
    hidden = [rel for rel in sorted(disk_files) if _has_dot_component(rel)]
    if hidden:
        raise CompareError(f"{manifest_path}: unexpected hidden/leftover file(s) in {root_dir}: {hidden[:5]}")
    man_files = doc["files"]
    if set(disk_files) != set(man_files):
        extra = sorted(set(disk_files) - set(man_files))[:5]
        missing = sorted(set(man_files) - set(disk_files))[:5]
        raise CompareError(f"{manifest_path}: on-disk census mismatch (extra={extra}, missing={missing})")
    for rel, dinfo in disk_files.items():
        minfo = man_files[rel]
        if type(minfo) is not dict or minfo.get("sha256") != dinfo["sha256"] or minfo.get("bytes") != dinfo["bytes"]:
            raise CompareError(f"{manifest_path}: on-disk hash/size mismatch for {rel}")
    if doc.get("total_bytes") != disk_total:
        raise CompareError(f"{manifest_path}: total_bytes {doc.get('total_bytes')} != on-disk {disk_total}")
    if max_bytes is not None and disk_total > max_bytes:
        raise CompareError(f"{manifest_path}: on-disk bytes {disk_total} > hard cap {max_bytes}")
    return doc


def scan_swap_leftovers_bytes(out_real, dst_root=None):
    """Account for EVERY byte in _commit_tmp, _gpu_stage, and any sibling .swg_commit_* leftovers (Fix B4)."""
    total = 0
    leftovers = []
    roots_to_check = []
    if out_real is not None:
        for dname in ("_commit_tmp", "_gpu_stage"):
            p = os.path.join(out_real, dname)
            if os.path.lexists(p):
                if os.path.islink(p):
                    raise CompareError(f"swap/staging directory must not be a symlink: {p!r}")
                roots_to_check.append((dname, p))
        parent_scan = out_real
    elif dst_root is not None:
        parent_scan = os.path.dirname(os.path.realpath(dst_root))
    else:
        parent_scan = None

    if parent_scan and os.path.isdir(parent_scan):
        for name in sorted(os.listdir(parent_scan)):
            if name.startswith(".swg_commit_"):
                p = os.path.join(parent_scan, name)
                if os.path.islink(p):
                    raise CompareError(f"swap leftover must not be a symlink: {p!r}")
                roots_to_check.append((name, p))

    for label, p in roots_to_check:
        if os.path.isdir(p):
            fmap, sz = scan_dir_disk_usage(p)
            total += sz
            for rel in sorted(fmap):
                leftovers.append(f"{label}/{rel}")
            if not fmap and label.startswith(".swg_commit_"):
                leftovers.append(label)
            elif not fmap and os.listdir(p):
                leftovers.append(f"{label}/{sorted(os.listdir(p))[0]}")
        elif os.path.isfile(p):
            sz = os.lstat(p).st_size
            total += sz
            leftovers.append(label)
        else:
            raise CompareError(f"unexpected non-regular swap leftover: {p!r}")
    return leftovers, total


def check_gpu_retained_and_swap_cap(out_real, raw_gpu_root, max_bytes, fail_on_leftovers=True):
    """Enforce <= max_bytes across raw_gpu + _commit_tmp + _gpu_stage + sibling swap leftovers (Fix B4)."""
    _rg_fmap, rg_bytes = scan_dir_disk_usage(raw_gpu_root)
    leftovers, swap_bytes = scan_swap_leftovers_bytes(out_real, dst_root=raw_gpu_root)
    total_bytes = rg_bytes + swap_bytes
    if max_bytes is not None and total_bytes > max_bytes:
        raise CompareError(
            f"raw_gpu + swap leftovers exceed hard cap ({total_bytes} > {max_bytes}; "
            f"raw_gpu={rg_bytes}, swap_leftovers={swap_bytes})"
        )
    if fail_on_leftovers and leftovers:
        raise CompareError(
            f"unrecovered swap/staging leftover(s) under --out (bytes={swap_bytes}): {leftovers[:5]}"
        )
    return rg_bytes, swap_bytes


def commit_outputs_transactional(
    src_dir, picked, dst_root, basin, mode, cap_bytes=None, out_real=None, pkg_real=None
):
    """Transactionally commit picked files from src_dir -> dst_root/<basin>/<mode>/.

    Enforces subtree symlink containment (Fix B4), checks actual on-disk bytes (INCLUDING hidden
    files AND _commit_tmp / sibling swap leftovers!) BEFORE copying, stages in an exclusive
    tempfile.mkdtemp container on the same filesystem with fsync, swaps atomically, and cleans
    up on ANY error.
    """
    _validate_safe_segment(basin, "basin")
    _validate_safe_segment(mode, "mode")
    if out_real is not None:
        real_root = _ensure_safe_output_subpath(out_real, pkg_real, dst_root, "retained root", is_dir=True, create=True)
        basin_dst = _ensure_safe_output_subpath(
            out_real, pkg_real, os.path.join(real_root, basin), f"retained basin {basin}", is_dir=True, create=True
        )
        final_dir = os.path.join(basin_dst, mode)
        _ensure_safe_output_subpath(out_real, pkg_real, final_dir, f"retained {basin}/{mode}", is_dir=True, create=False)
        stage_base = _ensure_safe_output_subpath(
            out_real, pkg_real, os.path.join(out_real, "_commit_tmp"), "_commit_tmp", is_dir=True, create=True
        )
    else:
        if os.path.islink(dst_root):
            raise CompareError(f"retained root must not be a symlink: {dst_root!r}")
        os.makedirs(dst_root, exist_ok=True)
        real_root = os.path.realpath(dst_root)
        basin_dst = os.path.join(real_root, basin)
        if os.path.islink(basin_dst):
            raise CompareError(f"retained basin must not be a symlink: {basin_dst!r}")
        os.makedirs(basin_dst, exist_ok=True)
        _ensure_contained_path(real_root, basin_dst, f"retained basin {basin}")
        final_dir = os.path.join(basin_dst, mode)
        if os.path.islink(final_dir):
            raise CompareError(f"retained target must not be a symlink: {final_dir!r}")
        stage_base = os.path.dirname(real_root)

    incoming_sizes = [(fn, os.path.getsize(os.path.join(src_dir, fn))) for fn in picked]
    incoming_total = sum(sz for _fn, sz in incoming_sizes)

    if cap_bytes is not None:
        _fmap, existing_bytes = scan_dir_disk_usage(
            real_root, exclude_rel_prefix=f"{basin}/{mode}/", exclude_skip_hidden=True
        )
        _swap_left, swap_bytes = scan_swap_leftovers_bytes(out_real, dst_root=real_root)
        if existing_bytes + swap_bytes + incoming_total > cap_bytes:
            raise CompareError(
                f"raw_gpu byte cap exceeded before committing {basin}/{mode} "
                f"(on_disk={existing_bytes} + swap={swap_bytes} + incoming={incoming_total} > cap={cap_bytes})"
            )

    swap_box = tempfile.mkdtemp(prefix=f".swg_commit_{basin}_{mode}_", dir=stage_base)
    tmp_dir = os.path.join(swap_box, "new")
    old_dir = os.path.join(swap_box, "old")
    os.makedirs(tmp_dir, mode=0o755)

    try:
        for fn, _sz in incoming_sizes:
            src_p = os.path.join(src_dir, fn)
            dst_p = os.path.join(tmp_dir, fn)
            fd = os.open(dst_p, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
            with open(src_p, "rb") as fin, os.fdopen(fd, "wb") as fout:
                shutil.copyfileobj(fin, fout)
                fout.flush()
                os.fsync(fout.fileno())
        if os.path.lexists(final_dir):
            if os.path.islink(final_dir):
                raise CompareError(f"retained target must not be a symlink: {final_dir!r}")
            os.replace(final_dir, old_dir)
        os.replace(tmp_dir, final_dir)
    except BaseException:
        if not os.path.lexists(final_dir) and os.path.lexists(old_dir):
            try:
                os.replace(old_dir, final_dir)
            except OSError:
                pass
        raise
    finally:
        if os.path.lexists(swap_box):
            shutil.rmtree(swap_box, ignore_errors=True)
    return incoming_total


def write_retained_manifest(
    dst_root, manifest_path, schema, max_bytes=None, identity_binding=None,
    extra_fields=None, out_real=None, pkg_real=None,
):
    if out_real is not None:
        _ensure_safe_output_subpath(out_real, pkg_real, dst_root, "retained root", is_dir=True, create=False)
        _ensure_safe_output_subpath(out_real, pkg_real, manifest_path, "retained manifest", is_dir=False, create=False)
    if max_bytes is not None:
        check_gpu_retained_and_swap_cap(out_real, dst_root, max_bytes, fail_on_leftovers=True)
    files_map, total_bytes = scan_and_hash_tree(dst_root, max_bytes=max_bytes)
    hidden = [rel for rel in sorted(files_map) if _has_dot_component(rel)]
    if hidden:
        raise CompareError(f"unexpected hidden/leftover file(s) in {dst_root}: {hidden[:5]}")
    doc = {
        "schema": schema,
        "utc": utc_iso(),
        "total_bytes": total_bytes,
        "files": files_map,
    }
    if max_bytes is not None:
        doc["max_bytes"] = max_bytes
    if identity_binding is not None:
        doc["identity"] = dict(identity_binding)
    if extra_fields is not None:
        doc.update(extra_fields)
    ev.atomic_dump_json(doc, manifest_path, indent=2)
    return doc


# ==============================================================================
# PRINT, Errfile & Real swg_run.jsonl Dual-Witness Parsing (Fix B1)
# ==============================================================================
def parse_swg_run_jsonl(jsonl_path):
    """Parse real libswg swg_run.jsonl (src/abi/abi.cpp:277-320).

    Requires:
      - line 0: {"type": "run", "record_version": int >= 1, ...}
      - lines 1..N (N >= 1): {"type": "dispatch", "n": 1..N, "backend": "cuda",
        "gpu_admitted": True, "advance_status": 0, "error": None (if present),
        "restored": not True}
    Returns dict {ok, admitted, backend, dispatch_count, errors}.
    """
    errs = []
    if not os.path.isfile(jsonl_path):
        return {"ok": False, "admitted": False, "backend": None, "dispatch_count": 0, "errors": ["missing swg_run.jsonl"]}
    try:
        with open(jsonl_path, encoding="utf-8", errors="strict") as f:
            raw = f.read()
    except (OSError, UnicodeDecodeError) as e:
        return {"ok": False, "admitted": False, "backend": None, "dispatch_count": 0, "errors": [f"unreadable swg_run.jsonl: {e}"]}
    try:
        recs = ev.loads_jsonl_strict(raw)
    except ev.EvidenceError as e:
        return {"ok": False, "admitted": False, "backend": None, "dispatch_count": 0, "errors": [f"malformed swg_run.jsonl: {e}"]}
    if not recs:
        return {"ok": False, "admitted": False, "backend": None, "dispatch_count": 0, "errors": ["empty swg_run.jsonl"]}

    hdr = recs[0]
    if type(hdr) is not dict or hdr.get("type") != "run":
        errs.append(f"line 1 must be type='run' header, got {hdr.get('type') if type(hdr) is dict else type(hdr).__name__!r}")
    else:
        rv = hdr.get("record_version")
        if not (type(rv) is int and rv >= 1):
            errs.append(f"run header record_version invalid: {rv!r}")

    dispatches = recs[1:]
    if not dispatches:
        errs.append("swg_run.jsonl has 0 dispatch records after run header")

    backends = []
    all_admitted = True
    for idx, rec in enumerate(dispatches, 1):
        if type(rec) is not dict:
            errs.append(f"dispatch[{idx}] is not a JSON object")
            all_admitted = False
            continue
        if rec.get("type") != "dispatch":
            errs.append(f"dispatch[{idx}] unexpected type={rec.get('type')!r} (expected 'dispatch')")
            all_admitted = False
            continue
        dn = rec.get("n")
        if not (type(dn) is int and dn == idx):
            errs.append(f"dispatch[{idx}] missing or non-sequential n={dn!r} (expected {idx})")
            all_admitted = False
        bk = rec.get("backend")
        backends.append(bk)
        if bk != "cuda":
            errs.append(f"dispatch[{idx}] backend={bk!r} != 'cuda'")
            all_admitted = False
        if rec.get("gpu_admitted") is not True:
            errs.append(f"dispatch[{idx}] gpu_admitted={rec.get('gpu_admitted')!r} (need true)")
            all_admitted = False
        adv = rec.get("advance_status")
        if not ev.rc_ok(adv):
            errs.append(f"dispatch[{idx}] advance_status={adv!r} (need int 0)")
            all_admitted = False
        if rec.get("restored") is True:
            errs.append(f"dispatch[{idx}] restored=true (fallback occurred)")
            all_admitted = False
        if "error" in rec and rec["error"] is not None:
            errs.append(f"dispatch[{idx}] error={rec['error']!r}")
            all_admitted = False

    ok = len(errs) == 0 and len(dispatches) >= 1 and all_admitted
    if ok:
        backend_val = "cuda"
    elif backends:
        uniq = sorted({str(b) for b in backends})
        backend_val = uniq[0] if len(uniq) == 1 else "mixed:" + ",".join(uniq)
    else:
        backend_val = None
    return {
        "ok": ok,
        "admitted": ok,
        "backend": backend_val,
        "dispatch_count": len(dispatches),
        "errors": errs,
    }


def parse_run_diagnostics(out_dir, expect_gpu=False):
    """Parse PRINT, norm_end, Errfile, and (if GPU) DUAL witnesses (swg_run.jsonl + PRINT)."""
    norm_end = os.path.isfile(os.path.join(out_dir, "norm_end"))
    errfile_path = os.path.join(out_dir, "Errfile")
    err_lines = []
    if os.path.isfile(errfile_path):
        with open(errfile_path, encoding="latin-1", errors="replace") as f:
            err_lines = [ln.strip() for ln in f if ln.strip()]

    print_path = os.path.join(out_dir, "PRINT")
    print_present = os.path.isfile(print_path)
    print_text = ""
    if print_present:
        with open(print_path, encoding="latin-1", errors="replace") as f:
            print_text = f.read()

    accs = [float(m.group(1)) for m in _RE_ACC.finditer(print_text)]
    last_acc = accs[-1] if accs else None
    bnd_ignored = len(_RE_BND_IGNORED.findall(print_text))
    removed_coords = sorted({(int(m.group(1)), int(m.group(2))) for m in _RE_REMOVED_COORD.finditer(print_text)})
    removed_msg_cnt = len(_RE_REMOVED_MSG.findall(print_text))
    removed_count = len(removed_coords) if removed_coords else removed_msg_cnt

    admitted = None
    backend = None
    swg_dispatch_count = 0
    print_solve_count = 0
    witness_errors = []

    if expect_gpu:
        jres = parse_swg_run_jsonl(os.path.join(out_dir, "swg_run.jsonl"))
        swg_dispatch_count = jres["dispatch_count"]
        witness_errors.extend(jres["errors"])

        solves = _RE_SWG_SOLVE.findall(print_text)
        print_bks = [b.strip().lower() for b, _r in solves]
        print_solve_count = len(print_bks)
        if not print_present:
            witness_errors.append("missing PRINT file (dual witness required)")
        elif not print_bks:
            witness_errors.append("PRINT has 0 'SWG: solve' witness lines")
        else:
            bad_p = [b for b in print_bks if b != "cuda"]
            if bad_p:
                witness_errors.append(f"PRINT has non-cuda SWG solve witness(es): {bad_p}")
        if jres["dispatch_count"] != print_solve_count:
            witness_errors.append(
                f"dispatch count mismatch: swg_run.jsonl={jres['dispatch_count']} vs PRINT={print_solve_count}"
            )

        if len(witness_errors) == 0 and jres["ok"] is True:
            admitted = True
            backend = "cuda"
        else:
            admitted = False
            backend = jres["backend"] if jres["backend"] != "cuda" else (
                print_bks[-1] if (print_bks and any(b != "cuda" for b in print_bks)) else jres["backend"]
            )

    mats = sorted(
        fn for fn in os.listdir(out_dir) if fn.lower().endswith(".mat") and os.path.isfile(os.path.join(out_dir, fn))
    )
    return {
        "norm_end": norm_end,
        "print_present": print_present,
        "errfile_present": os.path.isfile(errfile_path) and len(err_lines) > 0,
        "errfile_lines": err_lines,
        "accuracy_pct": last_acc,
        "accuracy_history_len": len(accs),
        "boundary_values_ignored_count": bnd_ignored,
        "solver_removed_count": removed_count,
        "solver_removed_coords": [list(c) for c in removed_coords],
        "admitted": admitted,
        "backend": backend,
        "swg_solve_count": swg_dispatch_count,
        "print_solve_count": print_solve_count,
        "witness_errors": witness_errors,
        "mat_files": mats,
    }


# ==============================================================================
# GPU_TOLERANCES.md §2/§3 Evaluator & 7-Field 0-Bit DISSURF Invariance (Fix B2)
# ==============================================================================
def _is_exc(v):
    return math.isnan(v) or v == -999.0


def _circular_deg_diff(a, b):
    d = abs(a - b) % 360.0
    return 360.0 - d if d > 180.0 else d


def evaluate_mat_pair(
    gpu_mat_path, cpu_mat_path, gpu_diag, cpu_diag, tol, spot_pins=None, required_fields=None, mode=None
):
    """Evaluate one (GPU MAT, CPU MAT) pair against GPU_TOLERANCES.md §2 and §3.

    Fails closed on missing witnesses, missing required observables, missing accuracy,
    all-NaN Ssurf on wet cells, invalid spot pins, or +/-inf values.
    Enforces the inviolable core field floor (7 core fields + Ssurf for with_dissurf)
    and mandatory accuracy_pct regardless of tolerance overrides.
    """
    failures = []
    tol_errs = validate_tolerances_tighten_only(tol)
    if tol_errs:
        failures.extend(f"precondition: {e}" for e in tol_errs)
    pre_tol = tol["preconditions"]
    floor = inviolable_required_fields_for_mode(mode)
    req_fields = list(floor)
    seen_rf = set(req_fields)
    if required_fields is not None:
        for raw in required_fields:
            if ev.is_nonempty_str(raw):
                cname = canonical_field_name(raw) or raw
                if cname not in seen_rf:
                    seen_rf.add(cname)
                    req_fields.append(cname)

    # --- §2 Hard Preconditions ---
    pre = {}
    ok_admit = (
        gpu_diag["admitted"] is True
        and gpu_diag["backend"] == "cuda"
        and len(gpu_diag.get("witness_errors", [])) == 0
    )
    pre["gpu_admitted_cuda"] = ok_admit
    pre["witness_errors"] = list(gpu_diag.get("witness_errors", []))
    if not ok_admit:
        failures.append(
            f"precondition: admitted={gpu_diag['admitted']} backend={gpu_diag['backend']} "
            f"witness_errors={gpu_diag.get('witness_errors', [])}"
        )

    ok_norm = gpu_diag["norm_end"] is True and cpu_diag["norm_end"] is True
    pre["norm_end"] = ok_norm
    if not ok_norm:
        failures.append(f"precondition: norm_end gpu={gpu_diag['norm_end']} cpu={cpu_diag['norm_end']}")

    cpu_err_set = set(cpu_diag["errfile_lines"])
    new_gpu_errs = [ln for ln in gpu_diag["errfile_lines"] if ln not in cpu_err_set]
    ok_err = len(new_gpu_errs) == 0
    pre["zero_new_errfile"] = ok_err
    pre["new_gpu_errfile_lines"] = len(new_gpu_errs)
    if not ok_err:
        failures.append(f"precondition: {len(new_gpu_errs)} new Errfile lines in GPU run")

    ok_bnd = gpu_diag["boundary_values_ignored_count"] == 0
    pre["zero_boundary_values_ignored"] = ok_bnd
    if not ok_bnd:
        failures.append(f"precondition: GPU PRINT has {gpu_diag['boundary_values_ignored_count']} 'boundary values ignored'")

    g_acc, c_acc = gpu_diag["accuracy_pct"], cpu_diag["accuracy_pct"]
    acc_ok = True
    delta_acc = None
    if pre_tol.get("require_accuracy", 1) != 1:
        acc_ok = False
        failures.append("precondition: require_accuracy override below 1 is forbidden")
    if g_acc is None or c_acc is None:
        acc_ok = False
        failures.append(f"precondition: missing accuracy_pct in PRINT (gpu={g_acc}, cpu={c_acc})")
    else:
        delta_acc = round(abs(g_acc - c_acc), 6)
        base_acc_gate = DEFAULT_TOLERANCES["preconditions"]["accuracy_min_pct"]
        if c_acc >= base_acc_gate and g_acc < pre_tol["accuracy_min_pct"]:
            acc_ok = False
            failures.append(
                f"precondition: GPU accuracy {g_acc:.2f}% < {pre_tol['accuracy_min_pct']:.2f}% (CPU {c_acc:.2f}%)"
            )
        if delta_acc > pre_tol["accuracy_max_delta_pp"]:
            acc_ok = False
            failures.append(f"precondition: |Δacc|={delta_acc:.4f} pp > {pre_tol['accuracy_max_delta_pp']} pp")
    pre["accuracy_ok"] = acc_ok
    pre["gpu_accuracy_pct"] = g_acc
    pre["cpu_accuracy_pct"] = c_acc
    pre["delta_accuracy_pp"] = delta_acc

    g_rem_set = {tuple(x) for x in gpu_diag["solver_removed_coords"]}
    c_rem_set = {tuple(x) for x in cpu_diag["solver_removed_coords"]}
    rem_diff = len(g_rem_set ^ c_rem_set) if (g_rem_set or c_rem_set) else abs(
        gpu_diag["solver_removed_count"] - cpu_diag["solver_removed_count"]
    )
    ok_rem = rem_diff <= pre_tol["solver_removed_max_diff"]
    pre["solver_removed_diff"] = rem_diff
    pre["solver_removed_ok"] = ok_rem
    if not ok_rem:
        failures.append(f"precondition: solver_removed diff={rem_diff} > {pre_tol['solver_removed_max_diff']}")

    # --- Load MAT-5 files (header timestamps ignored!) ---
    if not os.path.isfile(gpu_mat_path) or not os.path.isfile(cpu_mat_path):
        failures.append(f"missing MAT file: gpu={os.path.isfile(gpu_mat_path)} cpu={os.path.isfile(cpu_mat_path)}")
        return {
            "verdict": "FAIL",
            "preconditions": pre,
            "total_bit_diffs": None,
            "total_floats": 0,
            "fields": {},
            "failures": failures,
        }

    g_mat = load_mat5(gpu_mat_path)
    c_mat = load_mat5(cpu_mat_path)

    if not g_mat or set(g_mat) != set(c_mat):
        failures.append(f"MAT-5 variable census mismatch: gpu={sorted(g_mat)} cpu={sorted(c_mat)}")
        return {
            "verdict": "FAIL",
            "preconditions": pre,
            "total_bit_diffs": None,
            "total_floats": 0,
            "fields": {},
            "failures": failures,
        }

    def _suffix(vn):
        return vn.split("_", 1)[1] if "_" in vn else ""

    groups = {}
    for vn in sorted(g_mat):
        ge, ce = g_mat[vn], c_mat[vn]
        if ge["nrow"] != ce["nrow"] or ge["ncol"] != ce["ncol"] or ge["dtype"] != ce["dtype"]:
            failures.append(
                f"{vn}: shape/dtype mismatch gpu={(ge['nrow'], ge['ncol'], ge['dtype'])} "
                f"cpu={(ce['nrow'], ce['ncol'], ce['dtype'])}"
            )
            return {
                "verdict": "FAIL",
                "preconditions": pre,
                "total_bit_diffs": None,
                "total_floats": 0,
                "fields": {},
                "failures": failures,
            }
        canon = canonical_field_name(vn)
        suf = _suffix(vn)
        g_suf = groups.setdefault(suf, {})
        key = canon or vn
        if key in g_suf:
            failures.append(
                f"MAT-5 duplicate canonical field {key!r} in group [{suf or 'stat'}]: {g_suf[key]!r} vs {vn!r}"
            )
            return {
                "verdict": "FAIL",
                "preconditions": pre,
                "total_bit_diffs": None,
                "total_floats": 0,
                "fields": {},
                "failures": failures,
            }
        g_suf[key] = vn

    static_depth_vn = groups.get("", {}).get("Depth")
    wave_suffixes = [s for s in sorted(groups) if s != ""] or [""]

    # Enforce required observable census (NEVER pass on an Hsig-only intersection!)
    if "Depth" in req_fields and static_depth_vn is None and not all("Depth" in groups[s] for s in wave_suffixes):
        pre["depth_ok"] = False
        failures.append("required_fields: missing Depth variable in MAT-5")
    else:
        pre["depth_ok"] = True

    for s in wave_suffixes:
        gmap_s = groups[s]
        missing_f = [
            rf for rf in req_fields if rf not in gmap_s and not (rf == "Depth" and static_depth_vn is not None)
        ]
        if missing_f:
            failures.append(f"required_fields[{s or 'stat'}]: missing required observable(s): {missing_f}")

    total_bit_diffs = 0
    total_floats = 0
    fields_out = {}
    masks_out = {}

    for suf in sorted(groups):
        gmap = groups[suf]
        # Skip static-only Depth group when wave groups exist, EXCEPT score Depth itself once!
        is_static_depth_only = (suf == "" and wave_suffixes != [""] and set(gmap) == {"Depth"})

        depth_vn = gmap.get("Depth") or static_depth_vn
        hsig_vn = gmap.get("Hsig")
        tm01_vn = gmap.get("Tm01")

        ref_vn = depth_vn or hsig_vn or next(iter(gmap.values()))
        nrow = g_mat[ref_vn]["nrow"]
        ncol = g_mat[ref_vn]["ncol"]
        ncell = nrow * ncol

        check_vns = list(gmap.values())
        if depth_vn and depth_vn not in check_vns:
            check_vns.append(depth_vn)
        shape_errs = []
        for vn_chk in sorted(set(check_vns)):
            shp = (g_mat[vn_chk]["nrow"], g_mat[vn_chk]["ncol"])
            if shp != (nrow, ncol):
                shape_errs.append(f"{vn_chk} shape {shp} != mask/grid {ref_vn} shape {(nrow, ncol)}")
        if shape_errs:
            failures.append(f"grid_shape[{suf or 'stat'}]: " + "; ".join(shape_errs))
            return {
                "verdict": "FAIL",
                "preconditions": pre,
                "masks": masks_out,
                "total_bit_diffs": None,
                "total_floats": 0,
                "fields": fields_out,
                "failures": failures,
            }

        g_dep = unpack_floats(g_mat[depth_vn]) if depth_vn else None
        c_dep = unpack_floats(c_mat[depth_vn]) if depth_vn else None
        g_hs = unpack_floats(g_mat[hsig_vn]) if hsig_vn else None
        c_hs = unpack_floats(c_mat[hsig_vn]) if hsig_vn else None
        g_tm = unpack_floats(g_mat[tm01_vn]) if tm01_vn else None
        c_tm = unpack_floats(c_mat[tm01_vn]) if tm01_vn else None

        # Dry mask
        dry_diff = 0
        n_wet = 0
        dry_mask = bytearray(ncell)
        gpu_dry_mask = bytearray(ncell)
        cpu_dry_mask = bytearray(ncell)
        for i in range(ncell):
            gd = False
            cd = False
            if g_dep is not None:
                if _is_exc(g_dep[i]) or g_dep[i] <= 0.0:
                    gd = True
                if _is_exc(c_dep[i]) or c_dep[i] <= 0.0:
                    cd = True
            if g_hs is not None:
                if _is_exc(g_hs[i]):
                    gd = True
                if _is_exc(c_hs[i]):
                    cd = True
            if gd:
                gpu_dry_mask[i] = 1
            if cd:
                cpu_dry_mask[i] = 1
            if gd != cd:
                dry_diff += 1
            if cd or gd:
                dry_mask[i] = 1
            else:
                n_wet += 1

        ok_dry = dry_diff <= tol["dry_mask"]["max_diff_cells"]
        if not ok_dry:
            failures.append(f"dry_mask[{suf or 'stat'}]: {dry_diff} cells differ (max {tol['dry_mask']['max_diff_cells']})")

        if not is_static_depth_only:
            e_tol = tol["energy_mask"]
            em_flips = 0
            em_flips_gt_hard = 0
            n_energy = 0
            if g_hs is not None:
                thr = e_tol["threshold_m"]
                hard = e_tol["edge_hard_diff_m"]
                for i in range(ncell):
                    if dry_mask[i]:
                        continue
                    ge_on = g_hs[i] > thr
                    ce_on = c_hs[i] > thr
                    if ce_on:
                        n_energy += 1
                    if ge_on != ce_on:
                        em_flips += 1
                        if abs(g_hs[i] - c_hs[i]) > hard:
                            em_flips_gt_hard += 1
                em_flip_frac = em_flips / max(1, n_wet)
                ok_em = (em_flips_gt_hard <= e_tol["edge_max_diff_cells_gt_hard"]) and (
                    em_flip_frac <= e_tol["edge_max_flip_frac"] + 1e-15
                )
                if not ok_em:
                    failures.append(
                        f"energy_mask[{suf or 'stat'}]: flips_gt_2mm={em_flips_gt_hard}, "
                        f"flip_frac={em_flip_frac:.6f} > {e_tol['edge_max_flip_frac']}"
                    )
                masks_out[suf or "stat"] = {
                    "ncell": ncell,
                    "n_wet": n_wet,
                    "dry_diff_cells": dry_diff,
                    "dry_ok": ok_dry,
                    "n_energy": n_energy,
                    "energy_edge_flips": em_flips,
                    "energy_edge_flips_gt_hard": em_flips_gt_hard,
                    "energy_edge_flip_frac": round(em_flip_frac, 8),
                    "energy_ok": ok_em,
                }
            else:
                masks_out[suf or "stat"] = {
                    "ncell": ncell,
                    "n_wet": n_wet,
                    "dry_diff_cells": dry_diff,
                    "dry_ok": ok_dry,
                }

        pin_indices, pin_errors = _resolve_spot_pins(spot_pins, nrow, ncol)
        if pin_errors and not is_static_depth_only:
            failures.extend(f"spot_pins[{suf or 'stat'}]: {e}" for e in pin_errors)

        for _canon_key, vn in sorted(gmap.items()):
            ge, ce = g_mat[vn], c_mat[vn]
            n = ge["nrow"] * ge["ncol"]
            bdiff = count_bit_diffs(ge["raw"], ce["raw"], ge["dtype"])
            total_bit_diffs += bdiff
            total_floats += n

            ga = g_dep if vn == depth_vn else (g_hs if vn == hsig_vn else (g_tm if vn == tm01_vn else unpack_floats(ge)))
            ca = c_dep if vn == depth_vn else (c_hs if vn == hsig_vn else (c_tm if vn == tm01_vn else unpack_floats(ce)))

            canon = canonical_field_name(vn)
            res = _score_single_field(
                vn, canon, ga, ca, bdiff, n, n_wet, dry_mask, g_hs, c_hs, g_tm, c_tm, tol, pin_indices,
                g_raw=ge["raw"], c_raw=ce["raw"], dtype=ge["dtype"],
                gpu_dry_mask=gpu_dry_mask, cpu_dry_mask=cpu_dry_mask,
            )
            fields_out[vn] = res
            if canon == "Depth" and res["pass"] is False:
                pre["depth_ok"] = False
            if res["pass"] is False:
                failures.append(f"field {vn}: {res['reason']}")

    if failures:
        verdict = "FAIL"
    elif total_bit_diffs == 0:
        verdict = "PASS (bitgleich)"
    else:
        verdict = "PASS (in Toleranz)"

    return {
        "verdict": verdict,
        "preconditions": pre,
        "masks": masks_out,
        "total_bit_diffs": total_bit_diffs,
        "total_floats": total_floats,
        "fields": fields_out,
        "failures": failures,
    }


def _resolve_spot_pins(spot_pins, nrow, ncol):
    """Resolve spot pins fail-closed: invalid or out-of-bounds pins return explicit errors."""
    if not spot_pins:
        return [], []
    out = []
    errs = []
    ncell = nrow * ncol
    for k, sp in enumerate(spot_pins):
        if type(sp) is int:
            if 0 <= sp < ncell:
                out.append(sp)
            else:
                errs.append(f"pin[{k}] flat index {sp} out of [0, {ncell})")
        elif type(sp) in (list, tuple) and len(sp) == 2 and type(sp[0]) is int and type(sp[1]) is int:
            r, c = sp[0], sp[1]
            if 0 <= r < nrow and 0 <= c < ncol:
                out.append(c * nrow + r)
            else:
                errs.append(f"pin[{k}] ({r}, {c}) out of ({nrow}, {ncol})")
        elif type(sp) is dict:
            if type(sp.get("flat_idx")) is int:
                fi = sp["flat_idx"]
                if 0 <= fi < ncell:
                    out.append(fi)
                else:
                    errs.append(f"pin[{k}] flat_idx {fi} out of [0, {ncell})")
            elif type(sp.get("row")) is int and type(sp.get("col")) is int:
                r, c = sp["row"], sp["col"]
                if 0 <= r < nrow and 0 <= c < ncol:
                    out.append(c * nrow + r)
                else:
                    errs.append(f"pin[{k}] (row={r}, col={c}) out of ({nrow}, {ncol})")
            elif type(sp.get("iy")) is int and type(sp.get("ix")) is int:
                r, c = sp["iy"], sp["ix"]
                if 0 <= r < nrow and 0 <= c < ncol:
                    out.append(c * nrow + r)
                else:
                    errs.append(f"pin[{k}] (iy={r}, ix={c}) out of ({nrow}, {ncol})")
            else:
                errs.append(f"pin[{k}] unrecognized pin dict {sp!r}")
        else:
            errs.append(f"pin[{k}] invalid pin specification {sp!r}")
    return out, errs


def _count_ssurf_wet_neg(vn, ga, ca, bdiff, n, g_dry, c_dry, wet_min_raw, g_raw, c_raw, dtype):
    """Count GPU/CPU negative wet Ssurf cells (< wet_min_raw) and IEEE-754 unmatched negatives (L0505)."""
    if bdiff > 0:
        if dtype == "f32":
            fmt, fc = "I", "f"
        elif dtype == "f64":
            fmt, fc = "Q", "d"
        else:
            raise CompareError(f"{vn}: unsupported Ssurf dtype {dtype!r}")
        if g_raw is None or c_raw is None:
            ga_buf = array.array(fc, ga)
            ca_buf = array.array(fc, ca)
            if sys.byteorder != "little":
                ga_buf.byteswap()
                ca_buf.byteswap()
            g_raw_b = ga_buf.tobytes()
            c_raw_b = ca_buf.tobytes()
        else:
            g_raw_b = g_raw
            c_raw_b = c_raw
        g_bits = array.array(fmt)
        c_bits = array.array(fmt)
        g_bits.frombytes(g_raw_b)
        c_bits.frombytes(c_raw_b)
        if len(g_bits) != n or len(c_bits) != n:
            raise CompareError(f"{vn}: raw bit buffer length mismatch ({len(g_bits)}, {len(c_bits)} vs {n})")
    else:
        g_bits = None
        c_bits = None

    wet_neg_gpu = 0
    wet_neg_cpu = 0
    wet_neg_unmatched = 0
    min_wet_raw = None
    min_wet_raw_cpu = None
    for i in range(n):
        g_wet_nonexc = (not g_dry[i]) and (not _is_exc(ga[i]))
        c_wet_nonexc = (not c_dry[i]) and (not _is_exc(ca[i]))
        g_wet_finite = g_wet_nonexc and math.isfinite(ga[i])
        c_wet_finite = c_wet_nonexc and math.isfinite(ca[i])
        if g_wet_nonexc:
            gv = float(ga[i])
            if g_wet_finite and (min_wet_raw is None or gv < min_wet_raw):
                min_wet_raw = gv
            if gv < wet_min_raw:
                wet_neg_gpu += 1
                bits_eq = (bdiff == 0) if g_bits is None else (g_bits[i] == c_bits[i])
                if (not g_wet_finite) or (not c_wet_finite) or (not bits_eq):
                    wet_neg_unmatched += 1
        if c_wet_nonexc:
            cv = float(ca[i])
            if c_wet_finite and (min_wet_raw_cpu is None or cv < min_wet_raw_cpu):
                min_wet_raw_cpu = cv
            if cv < wet_min_raw:
                wet_neg_cpu += 1
    return {
        "min_wet_raw": min_wet_raw,
        "min_wet_raw_cpu": min_wet_raw_cpu,
        "wet_neg_gpu": wet_neg_gpu,
        "wet_neg_cpu": wet_neg_cpu,
        "wet_neg_unmatched": wet_neg_unmatched,
    }


def _score_single_field(
    vn, canon, ga, ca, bdiff, n, n_wet, dry_mask, g_hs, c_hs, g_tm, c_tm, tol, pin_indices,
    g_raw=None, c_raw=None, dtype="f32", gpu_dry_mask=None, cpu_dry_mask=None,
):
    g_dry = dry_mask if gpu_dry_mask is None else gpu_dry_mask
    c_dry = dry_mask if cpu_dry_mask is None else cpu_dry_mask
    strict_wet_neg = (
        sum(1 for i in range(n) if (not g_dry[i]) and (not _is_exc(ga[i])) and ga[i] < 0.0)
        if canon in STRICT_NONNEG_FIELDS
        else 0
    )

    exc_diff = 0
    inf_cnt = 0
    if bdiff > 0:
        for i in range(n):
            if _is_exc(ga[i]) != _is_exc(ca[i]):
                exc_diff += 1
            if math.isinf(ga[i]) or math.isinf(ca[i]):
                inf_cnt += 1
    else:
        for i in range(n):
            if math.isinf(ga[i]):
                inf_cnt += 1
    if inf_cnt > 0:
        out_inf = {
            "canonical": canon or vn,
            "bit_diffs": bdiff,
            "n_eval": n,
            "exc_diff": exc_diff,
            "inf_cells": inf_cnt,
            "pass": False,
            "reason": f"non-finite +/-inf values detected ({inf_cnt} cells)",
        }
        if canon == "Ssurf":
            sn = _count_ssurf_wet_neg(
                vn, ga, ca, bdiff, n, g_dry, c_dry, tol["Ssurf"]["wet_min_raw"], g_raw, c_raw, dtype
            )
            out_inf.update({
                "min_wet_raw": sn["min_wet_raw"],
                "min_wet_raw_cpu": sn["min_wet_raw_cpu"],
                "wet_neg_lt_m1e6_cells": sn["wet_neg_gpu"],
                "wet_neg": sn["wet_neg_gpu"],
                "wet_neg_cpu": sn["wet_neg_cpu"],
                "wet_neg_unmatched": sn["wet_neg_unmatched"],
                "reason": (
                    f"non-finite +/-inf values detected ({inf_cnt} cells); "
                    f"wet_neg={sn['wet_neg_gpu']} wet_neg_cpu={sn['wet_neg_cpu']} "
                    f"wet_neg_unmatched={sn['wet_neg_unmatched']}"
                ),
            })
        elif canon in STRICT_NONNEG_FIELDS:
            out_inf["wet_neg"] = strict_wet_neg
            out_inf["reason"] = f"non-finite +/-inf values detected ({inf_cnt} cells); wet_neg={strict_wet_neg}"
        return out_inf

    # --- Depth (§2 Hard Precondition: 100% <= 1e-4 m) ---
    if canon == "Depth":
        lim = tol["preconditions"]["depth_max_abs_m"]
        max_abs = 0.0
        n_eval = 0
        n_fail = 0
        if bdiff > 0:
            for i in range(n):
                if _is_exc(ca[i]) or _is_exc(ga[i]):
                    continue
                n_eval += 1
                d = abs(ga[i] - ca[i])
                if d > max_abs:
                    max_abs = d
                if d > lim:
                    n_fail += 1
        else:
            n_eval = sum(1 for i in range(n) if not _is_exc(ca[i]))
        ok = exc_diff == 0 and n_fail == 0 and n_eval > 0
        return {
            "canonical": "Depth",
            "bit_diffs": bdiff,
            "n_eval": n_eval,
            "exc_diff": exc_diff,
            "max_abs": max_abs,
            "n_fail": n_fail,
            "pass": ok,
            "reason": "" if ok else f"exc_diff={exc_diff} n_eval={n_eval} n_fail={n_fail} max_abs={max_abs:.6g} > {lim}",
        }

    # --- Hsig ---
    if canon == "Hsig":
        ft = tol["Hsig"]
        n_eval = n_within = n_cap_fail = 0
        max_abs = 0.0
        if bdiff == 0:
            n_eval = sum(1 for i in range(n) if not dry_mask[i])
            n_within = n_eval
        else:
            for i in range(n):
                if dry_mask[i] or _is_exc(ca[i]) or _is_exc(ga[i]):
                    continue
                n_eval += 1
                d = abs(ga[i] - ca[i])
                if d > max_abs:
                    max_abs = d
                if d <= max(ft["abs"], ft["rel"] * abs(ca[i])):
                    n_within += 1
                if d > max(ft["cap_abs"], ft["cap_rel"] * abs(ca[i])):
                    n_cap_fail += 1
        frac = n_within / max(1, n_eval)
        ok = exc_diff == 0 and n_cap_fail == 0 and strict_wet_neg == 0 and (n_eval == 0 or frac >= ft["min_frac"])
        return {
            "canonical": "Hsig",
            "bit_diffs": bdiff,
            "n_eval": n_eval,
            "exc_diff": exc_diff,
            "frac_within": round(frac, 8),
            "max_abs": max_abs,
            "cap_fails": n_cap_fail,
            "wet_neg": strict_wet_neg,
            "pass": ok,
            "reason": "" if ok else (
                f"exc={exc_diff} frac={frac:.6f} (<{ft['min_frac']}) cap_fails={n_cap_fail} "
                f"wet_neg={strict_wet_neg} max_abs={max_abs:.6g}"
            ),
        }

    # --- RTpeak (E05: ref Hsig >= 0.05 m + Tm01 bin-switcher + spot pins) ---
    if canon == "RTpeak":
        ft = tol["RTpeak"]
        tm_t = tol["Tm01"]
        hs_min = ft["e05_hs_min_m"]
        n_eval = n_within = n_binswitch_ok = n_hard_fail = 0
        max_abs = 0.0
        for i in range(n):
            if dry_mask[i] or _is_exc(ca[i]) or _is_exc(ga[i]):
                continue
            if c_hs is not None and c_hs[i] < hs_min:
                continue
            n_eval += 1
            if bdiff == 0:
                n_within += 1
                continue
            d = abs(ga[i] - ca[i])
            if d > max_abs:
                max_abs = d
            if d <= ft["abs"]:
                n_within += 1
            else:
                tm_ok = False
                if g_tm is not None and c_tm is not None and not _is_exc(g_tm[i]) and not _is_exc(c_tm[i]):
                    dtm = abs(g_tm[i] - c_tm[i])
                    tm_ok = dtm <= max(tm_t["abs"], tm_t["rel"] * abs(c_tm[i]))
                if tm_ok:
                    n_binswitch_ok += 1
                else:
                    n_hard_fail += 1
        pin_fails = 0
        pins_outside_e05 = 0
        for idx in pin_indices:
            if dry_mask[idx] or _is_exc(ca[idx]) or _is_exc(ga[idx]):
                pins_outside_e05 += 1
                continue
            if c_hs is not None and c_hs[idx] < hs_min:
                pins_outside_e05 += 1
                continue
            if abs(ga[idx] - ca[idx]) > ft["spot_pin_abs"]:
                pin_fails += 1
        frac = n_within / max(1, n_eval)
        ok = (
            exc_diff == 0
            and n_hard_fail == 0
            and pin_fails == 0
            and strict_wet_neg == 0
            and (n_eval == 0 or frac >= ft["min_frac"])
        )
        return {
            "canonical": "RTpeak",
            "bit_diffs": bdiff,
            "n_eval": n_eval,
            "exc_diff": exc_diff,
            "frac_within": round(frac, 8),
            "binswitch_allowed": n_binswitch_ok,
            "non_binswitch_fails": n_hard_fail,
            "spot_pin_fails": pin_fails,
            "spot_pins_outside_e05": pins_outside_e05,
            "max_abs": max_abs,
            "wet_neg": strict_wet_neg,
            "pass": ok,
            "reason": "" if ok else (
                f"exc={exc_diff} frac={frac:.6f} (<{ft['min_frac']}) hard_fails={n_hard_fail} "
                f"pin_fails={pin_fails} wet_neg={strict_wet_neg} max_abs={max_abs:.6g}"
            ),
        }

    # --- Tm01 ---
    if canon == "Tm01":
        ft = tol["Tm01"]
        n_eval = n_within = n_cap_fail = 0
        max_abs = 0.0
        for i in range(n):
            if dry_mask[i] or _is_exc(ca[i]) or _is_exc(ga[i]):
                continue
            n_eval += 1
            if bdiff == 0:
                n_within += 1
                continue
            d = abs(ga[i] - ca[i])
            if d > max_abs:
                max_abs = d
            if d <= max(ft["abs"], ft["rel"] * abs(ca[i])):
                n_within += 1
            if d > max(ft["cap_abs"], ft["cap_rel"] * abs(ca[i])):
                n_cap_fail += 1
        frac = n_within / max(1, n_eval)
        ok = exc_diff == 0 and n_cap_fail == 0 and strict_wet_neg == 0 and (n_eval == 0 or frac >= ft["min_frac"])
        return {
            "canonical": "Tm01",
            "bit_diffs": bdiff,
            "n_eval": n_eval,
            "exc_diff": exc_diff,
            "frac_within": round(frac, 8),
            "max_abs": max_abs,
            "cap_fails": n_cap_fail,
            "wet_neg": strict_wet_neg,
            "pass": ok,
            "reason": "" if ok else (
                f"exc={exc_diff} frac={frac:.6f} (<{ft['min_frac']}) cap_fails={n_cap_fail} "
                f"wet_neg={strict_wet_neg} max_abs={max_abs:.6g}"
            ),
        }

    # --- Dir (circular angle mod 360) ---
    if canon == "Dir":
        ft = tol["Dir"]
        e_thr = tol["energy_mask"]["threshold_m"]
        n_eval = n_within = n_cap_fail = 0
        max_abs = 0.0
        for i in range(n):
            if dry_mask[i] or _is_exc(ca[i]) or _is_exc(ga[i]):
                continue
            if c_hs is not None and c_hs[i] <= e_thr:
                continue
            n_eval += 1
            if bdiff == 0:
                n_within += 1
                continue
            d = _circular_deg_diff(ga[i], ca[i])
            if d > max_abs:
                max_abs = d
            if d <= ft["abs_deg"]:
                n_within += 1
            if d > ft["cap_deg"]:
                n_cap_fail += 1
        frac = n_within / max(1, n_eval)
        ok = exc_diff == 0 and n_cap_fail == 0 and (n_eval == 0 or frac >= ft["min_frac"])
        return {
            "canonical": "Dir",
            "bit_diffs": bdiff,
            "n_eval": n_eval,
            "exc_diff": exc_diff,
            "frac_within": round(frac, 8),
            "max_abs_deg": max_abs,
            "cap_fails": n_cap_fail,
            "pass": ok,
            "reason": "" if ok else f"exc={exc_diff} frac={frac:.6f} (<{ft['min_frac']}) cap_fails={n_cap_fail} max_deg={max_abs:.6g}",
        }

    # --- Dspr ---
    if canon == "Dspr":
        ft = tol["Dspr"]
        e_thr = tol["energy_mask"]["threshold_m"]
        n_eval = n_within = n_cap_fail = 0
        max_abs = 0.0
        for i in range(n):
            if dry_mask[i] or _is_exc(ca[i]) or _is_exc(ga[i]):
                continue
            if c_hs is not None and c_hs[i] <= e_thr:
                continue
            n_eval += 1
            if bdiff == 0:
                n_within += 1
                continue
            d = abs(ga[i] - ca[i])
            if d > max_abs:
                max_abs = d
            if d <= ft["abs_deg"]:
                n_within += 1
            if d > ft["cap_deg"]:
                n_cap_fail += 1
        frac = n_within / max(1, n_eval)
        ok = exc_diff == 0 and n_cap_fail == 0 and strict_wet_neg == 0 and (n_eval == 0 or frac >= ft["min_frac"])
        return {
            "canonical": "Dspr",
            "bit_diffs": bdiff,
            "n_eval": n_eval,
            "exc_diff": exc_diff,
            "frac_within": round(frac, 8),
            "max_abs_deg": max_abs,
            "cap_fails": n_cap_fail,
            "wet_neg": strict_wet_neg,
            "pass": ok,
            "reason": "" if ok else (
                f"exc={exc_diff} frac={frac:.6f} (<{ft['min_frac']}) cap_fails={n_cap_fail} "
                f"wet_neg={strict_wet_neg} max_deg={max_abs:.6g}"
            ),
        }

    # --- Qb ---
    if canon == "Qb":
        ft = tol["Qb"]
        n_eval = n_within = n_cap_fail = edge_flips = 0
        max_abs = 0.0
        el = ft["edge_level"]
        for i in range(n):
            if dry_mask[i] or _is_exc(ca[i]) or _is_exc(ga[i]):
                continue
            n_eval += 1
            if bdiff == 0:
                n_within += 1
                continue
            d = abs(ga[i] - ca[i])
            if d > max_abs:
                max_abs = d
            if d <= ft["abs"]:
                n_within += 1
            if d > ft["cap_abs"]:
                n_cap_fail += 1
            if (ga[i] >= el) != (ca[i] >= el):
                edge_flips += 1
        frac = n_within / max(1, n_eval)
        edge_frac = edge_flips / max(1, n_eval)
        ok = (
            exc_diff == 0
            and n_cap_fail == 0
            and strict_wet_neg == 0
            and (n_eval == 0 or frac >= ft["min_frac"])
            and edge_frac <= ft["edge_max_flip_frac"] + 1e-15
        )
        return {
            "canonical": "Qb",
            "bit_diffs": bdiff,
            "n_eval": n_eval,
            "exc_diff": exc_diff,
            "frac_within": round(frac, 8),
            "edge_flips": edge_flips,
            "edge_flip_frac": round(edge_frac, 8),
            "max_abs": max_abs,
            "cap_fails": n_cap_fail,
            "wet_neg": strict_wet_neg,
            "pass": ok,
            "reason": "" if ok else (
                f"exc={exc_diff} frac={frac:.6f} (<{ft['min_frac']}) edge_frac={edge_frac:.6f} "
                f"cap_fails={n_cap_fail} wet_neg={strict_wet_neg} max_abs={max_abs:.6g}"
            ),
        }

    # --- Ssurf (DISSURF — ONLY wet finite non-exception cells; all-wet NaN on both sides MUST FAIL!
    #      L0505: negative wet Ssurf (< wet_min_raw) passes ONLY when IEEE-754 bit-identical to pinned CPU wet cell!) ---
    if canon == "Ssurf":
        ft = tol["Ssurf"]
        sn = _count_ssurf_wet_neg(vn, ga, ca, bdiff, n, g_dry, c_dry, ft["wet_min_raw"], g_raw, c_raw, dtype)
        wet_neg_gpu = sn["wet_neg_gpu"]
        wet_neg_cpu = sn["wet_neg_cpu"]
        wet_neg_unmatched = sn["wet_neg_unmatched"]
        min_wet_raw = sn["min_wet_raw"]
        min_wet_raw_cpu = sn["min_wet_raw_cpu"]

        n_eval = n_within = n_cap_fail = 0
        max_abs = 0.0
        sum_g = 0.0
        sum_c = 0.0
        for i in range(n):
            if dry_mask[i] or _is_exc(ca[i]) or _is_exc(ga[i]):
                continue
            n_eval += 1
            gv_e = float(ga[i])
            cv_e = float(ca[i])
            sum_g += gv_e
            sum_c += cv_e
            if bdiff == 0:
                n_within += 1
                continue
            d = abs(gv_e - cv_e)
            if d > max_abs:
                max_abs = d
            if d <= max(ft["abs"], ft["rel"] * abs(cv_e)):
                n_within += 1
            if d > max(ft["cap_abs"], ft["cap_rel"] * abs(cv_e)):
                n_cap_fail += 1
        all_wet_missing = (n_wet > 0 and n_eval == 0)
        frac = n_within / max(1, n_eval)
        if abs(sum_c) > 1e-12:
            sum_rel = abs(sum_g - sum_c) / abs(sum_c)
        else:
            sum_rel = 0.0 if abs(sum_g - sum_c) <= 1e-12 else 1.0
        ok = (
            exc_diff == 0
            and not all_wet_missing
            and n_cap_fail == 0
            and wet_neg_unmatched == 0
            and (n_eval == 0 or frac >= ft["min_frac"])
            and sum_rel <= ft["sum_max_rel"] + 1e-15
        )
        return {
            "canonical": "Ssurf",
            "bit_diffs": bdiff,
            "n_eval": n_eval,
            "n_wet": n_wet,
            "all_wet_exc": all_wet_missing,
            "exc_diff": exc_diff,
            "frac_within": round(frac, 8),
            "domain_sum_gpu": sum_g,
            "domain_sum_cpu": sum_c,
            "domain_sum_rel_diff": round(sum_rel, 8),
            "min_wet_raw": min_wet_raw,
            "min_wet_raw_cpu": min_wet_raw_cpu,
            "wet_neg_lt_m1e6_cells": wet_neg_gpu,
            "wet_neg": wet_neg_gpu,
            "wet_neg_cpu": wet_neg_cpu,
            "wet_neg_unmatched": wet_neg_unmatched,
            "max_abs": max_abs,
            "cap_fails": n_cap_fail,
            "pass": ok,
            "reason": "" if ok else (
                f"exc={exc_diff} all_wet_exc={all_wet_missing} frac={frac:.6f} (<{ft['min_frac']}) "
                f"sum_rel={sum_rel:.6f} cap_fails={n_cap_fail} "
                f"wet_neg={wet_neg_gpu} wet_neg_cpu={wet_neg_cpu} wet_neg_unmatched={wet_neg_unmatched} "
                f"max_abs={max_abs:.6g}"
            ),
        }

    # Unknown extra MAT-5 variable: require 0 bit diffs (fail closed)
    ok = bdiff == 0 and exc_diff == 0
    return {
        "canonical": vn,
        "bit_diffs": bdiff,
        "n_eval": n,
        "exc_diff": exc_diff,
        "pass": ok,
        "reason": "" if ok else f"unregistered field {vn}: bit_diffs={bdiff}",
    }


def check_dissurf_7field_invariance(with_mat_path, no_mat_path):
    """ANSWER_DISSURF.md #2: require ALL 7 core fields present + STRICT 0 bit diffs on all 7 + dry mask."""
    if not os.path.isfile(with_mat_path) or not os.path.isfile(no_mat_path):
        return {
            "pass": False,
            "reason": f"missing MAT for invariance check (with={os.path.isfile(with_mat_path)}, no={os.path.isfile(no_mat_path)})",
            "checked_fields": {},
            "total_bit_diffs": None,
        }
    mw = load_mat5(with_mat_path)
    mn = load_mat5(no_mat_path)
    checked = {}
    total_diffs = 0
    errors = []

    for side_lbl, mdict in (("with_dissurf", mw), ("no_dissurf", mn)):
        seen_by_suf = {}
        for vn in sorted(mdict):
            canon = canonical_field_name(vn)
            if canon is None:
                continue
            suf = vn.split("_", 1)[1] if "_" in vn else ""
            gs = seen_by_suf.setdefault(suf, {})
            if canon in gs:
                errors.append(
                    f"{side_lbl}[{suf or 'stat'}]: duplicate canonical field {canon!r}: {gs[canon]!r} vs {vn!r}"
                )
            else:
                gs[canon] = vn

    found_canons_n = {canonical_field_name(vn) for vn in mn}
    found_canons_w = {canonical_field_name(vn) for vn in mw}
    missing_n = [c for c in SEVEN_CORE_FIELDS if c not in found_canons_n]
    missing_w = [c for c in SEVEN_CORE_FIELDS if c not in found_canons_w]
    if missing_n:
        errors.append(f"no_dissurf missing required core fields: {missing_n}")
    if missing_w:
        errors.append(f"with_dissurf missing required core fields: {missing_w}")
    if "Ssurf" not in found_canons_w:
        errors.append("with_dissurf missing Ssurf variable")

    core_vars = [vn for vn in sorted(mn) if canonical_field_name(vn) in SEVEN_CORE_FIELDS]
    for vn in core_vars:
        if vn not in mw:
            errors.append(f"missing {vn} in with_dissurf")
            continue
        ew, en = mw[vn], mn[vn]
        if ew["nrow"] != en["nrow"] or ew["ncol"] != en["ncol"] or ew["dtype"] != en["dtype"]:
            errors.append(f"{vn}: shape/dtype mismatch")
            continue
        bd = count_bit_diffs(ew["raw"], en["raw"], ew["dtype"])
        checked[vn] = bd
        total_diffs += bd
        if bd != 0:
            errors.append(f"{vn}: {bd} bit diffs")

    extra_core_w = [vn for vn in sorted(mw) if canonical_field_name(vn) in SEVEN_CORE_FIELDS and vn not in mn]
    if extra_core_w:
        errors.append(f"core fields only in with_dissurf: {extra_core_w}")

    ok = len(errors) == 0 and total_diffs == 0 and len(core_vars) >= len(SEVEN_CORE_FIELDS)
    return {
        "pass": ok,
        "checked_fields": checked,
        "total_bit_diffs": total_diffs,
        "reason": "" if ok else "; ".join(errors),
    }


def compare_mat_bit_exact(path_a, path_b):
    """Compare two MAT-5 files bit-for-bit across all variables (ignoring 128B header)."""
    ma = load_mat5(path_a)
    mb = load_mat5(path_b)
    if set(ma) != set(mb):
        return {"pass": False, "bit_diffs": None, "reason": f"variable mismatch {sorted(ma)} vs {sorted(mb)}"}
    per = {}
    total = 0
    for vn in sorted(ma):
        ea, eb = ma[vn], mb[vn]
        if ea["nrow"] != eb["nrow"] or ea["ncol"] != eb["ncol"] or ea["dtype"] != eb["dtype"]:
            return {"pass": False, "bit_diffs": None, "reason": f"{vn}: shape/dtype mismatch"}
        bd = count_bit_diffs(ea["raw"], eb["raw"], ea["dtype"])
        per[vn] = bd
        total += bd
    return {"pass": total == 0, "bit_diffs": total, "per_field": per}


# ==============================================================================
# Resume Identity Binding + Phase Validation + Phase Execution (Fixes B2, B4, B5)
# ==============================================================================
def _check_mat5_required_fields(mat_path, req_fields):
    """Verify mat_path is a readable MAT-5 file containing every required field per time group."""
    errors = []
    if not os.path.isfile(mat_path) or os.path.islink(mat_path):
        return [f"missing or symlink MAT-5 file: {os.path.basename(mat_path)}"]
    try:
        mat = load_mat5(mat_path)
    except (ValueError, OSError, zlib.error) as exc:
        return [f"unreadable MAT-5 {os.path.basename(mat_path)}: {exc}"]
    if not mat:
        return [f"empty MAT-5 {os.path.basename(mat_path)}"]

    groups = {}
    for vn in sorted(mat):
        canon = canonical_field_name(vn)
        suf = vn.split("_", 1)[1] if "_" in vn else ""
        g_suf = groups.setdefault(suf, {})
        key = canon or vn
        if key in g_suf:
            errors.append(
                f"{os.path.basename(mat_path)}[{suf or 'stat'}]: duplicate canonical field {key!r}: {g_suf[key]!r} vs {vn!r}"
            )
            continue
        g_suf[key] = vn
    static_depth_vn = groups.get("", {}).get("Depth")
    wave_suffixes = [s for s in sorted(groups) if s != ""] or [""]
    for s in wave_suffixes:
        gmap = groups[s]
        missing = [rf for rf in req_fields if rf not in gmap and not (rf == "Depth" and static_depth_vn is not None)]
        if missing:
            errors.append(
                f"{os.path.basename(mat_path)}[{s or 'stat'}]: missing required field(s): {missing}"
            )
        depth_vn = gmap.get("Depth") or static_depth_vn
        ref_vn = depth_vn or gmap.get("Hsig") or next(iter(gmap.values()))
        ref_shp = (mat[ref_vn]["nrow"], mat[ref_vn]["ncol"])
        check_vns = list(gmap.values())
        if depth_vn and depth_vn not in check_vns:
            check_vns.append(depth_vn)
        for vn_chk in sorted(set(check_vns)):
            shp = (mat[vn_chk]["nrow"], mat[vn_chk]["ncol"])
            if shp != ref_shp:
                errors.append(
                    f"{os.path.basename(mat_path)}[{s or 'stat'}]: shape mismatch {vn_chk} {shp} != {ref_vn} {ref_shp}"
                )
    return errors


def validate_phase_mode_result(binfo, mode, rec, raw_root, tol, is_gpu):
    """Strict completeness check for a single (basin, mode) phase run (Fix B2).

    Requires rc==0, not timed_out/deadline_hit, PRINT + accuracy_pct + norm_end,
    GPU dual CUDA witness (when is_gpu), and every expected MAT present & containing
    all required fields.
    """
    errs = []
    if type(rec) is not dict or not rec:
        return ["missing phase run record"]
    if not ev.rc_ok(rec.get("rc")):
        errs.append(f"non-zero exit rc={rec.get('rc')!r}")
    if rec.get("timed_out") is not False:
        errs.append(f"timed_out={rec.get('timed_out')!r}")
    if rec.get("deadline_hit") is not False:
        errs.append(f"deadline_hit={rec.get('deadline_hit')!r}")
    if rec.get("skipped_reason"):
        errs.append(f"skipped: {rec['skipped_reason']}")
    if rec.get("rejected_reason"):
        errs.append(f"rejected: {rec['rejected_reason']}")

    diag = rec.get("diag")
    if type(diag) is not dict:
        errs.append("missing parsed run diagnostics")
        return errs
    if diag.get("norm_end") is not True:
        errs.append("missing norm_end")
    if diag.get("print_present") is not True:
        errs.append("missing PRINT")
    acc = diag.get("accuracy_pct")
    if acc is None or not ev.is_exact_num(acc) or not (0.0 <= float(acc) <= 100.0):
        errs.append(f"missing or invalid accuracy_pct in PRINT (got {acc!r})")
    if is_gpu:
        if diag.get("admitted") is not True or diag.get("backend") != "cuda":
            errs.append(
                f"GPU CUDA admission failed (admitted={diag.get('admitted')!r}, backend={diag.get('backend')!r})"
            )
        if diag.get("witness_errors"):
            errs.append(f"GPU witness errors: {diag['witness_errors']}")
        if diag.get("boundary_values_ignored_count", 0) != 0:
            errs.append(f"GPU PRINT has {diag['boundary_values_ignored_count']} 'boundary values ignored'")

    exp_mats = resolve_expected_mats(binfo, mode)
    unexp_mats = rec.get("unexpected_mat_files")
    if type(unexp_mats) is not list:
        errs.append(f"missing unexpected_mat_files census list (got {unexp_mats!r})")
    elif len(unexp_mats) > 0:
        errs.append(f"unexpected .mat-substring file(s) produced in workdir: {unexp_mats}")
    obs_mats = list(diag.get("mat_files") or [])
    if not obs_mats:
        errs.append("no .mat outputs produced")
    if exp_mats:
        miss = [m for m in exp_mats if m not in obs_mats]
        if miss:
            errs.append(f"missing expected MAT file(s): {miss}")
        extra_obs = [m for m in obs_mats if m not in exp_mats]
        if extra_obs:
            errs.append(f"unexpected MAT file(s) in retained dir: {extra_obs}")
    check_mats = sorted(set(exp_mats) | set(obs_mats))
    req_fields = resolve_required_fields(binfo, mode, tol)
    mode_dir = os.path.join(raw_root, binfo["basin"], mode)
    for mf in check_mats:
        errs.extend(_check_mat5_required_fields(os.path.join(mode_dir, mf), req_fields))
    return errs


def _validate_phase_subprocess_record(rec, side, expected_mats=None):
    """Fail-closed validation of per-mode subprocess metadata in report.json (Fix B2).

    Strictly requires phase_ok is True, complete diag (norm_end, print_present, finite accuracy_pct,
    mat_files, plus GPU dual-witness fields when side=='gpu'), zero unexpected_mat_files (Lock 2),
    and every expected MAT in kept_files.
    """
    errs = []
    if type(rec) is not dict or not rec:
        return [f"missing or empty {side} run metadata in report.json"]
    if rec.get("phase_ok") is not True:
        errs.append(f"{side} phase_ok must be True (got {rec.get('phase_ok')!r}; errors={rec.get('phase_errors')!r})")
    perrs = rec.get("phase_errors")
    if type(perrs) is not list or len(perrs) != 0:
        errs.append(f"{side} phase_errors must be empty list [] (got {perrs!r})")
    unexp = rec.get("unexpected_mat_files")
    if type(unexp) is not list or len(unexp) != 0:
        errs.append(f"{side} unexpected_mat_files must be empty list [] (got {unexp!r})")
    rc_val = rec.get("rc")
    if type(rc_val) is not int:
        errs.append(f"{side} run metadata missing integer rc (got {rc_val!r})")
    elif not ev.rc_ok(rc_val):
        errs.append(f"{side} exit rc={rc_val}")
    if rec.get("timed_out") is not False:
        errs.append(f"{side} timed_out={rec.get('timed_out')!r}")
    if rec.get("deadline_hit") is not False:
        errs.append(f"{side} deadline_hit={rec.get('deadline_hit')!r}")
    if rec.get("skipped_reason"):
        errs.append(f"{side} skipped: {rec['skipped_reason']}")
    if rec.get("rejected_reason"):
        errs.append(f"{side} rejected: {rec['rejected_reason']}")
    wall_s = rec.get("wall_s")
    if not ev.is_exact_num(wall_s) or float(wall_s) < 0.0:
        errs.append(f"{side} run metadata missing non-negative wall_s (got {wall_s!r})")
    kept = rec.get("kept_files")
    if type(kept) is not list or not kept or not all(ev.is_nonempty_str(x) for x in kept):
        errs.append(f"{side} run metadata missing non-empty kept_files")
    else:
        kept_set = set(kept)
        req_base = ("PRINT", "norm_end", "swg_run.jsonl") if side == "gpu" else ("PRINT", "norm_end")
        miss_base = [f for f in req_base if f not in kept_set]
        if miss_base:
            errs.append(f"{side} kept_files missing required artifact(s): {miss_base}")
        if not any(f.lower().endswith(".mat") for f in kept):
            errs.append(f"{side} kept_files contains no .mat output")
        if expected_mats:
            miss_exp = [m for m in expected_mats if m not in kept_set]
            if miss_exp:
                errs.append(f"{side} kept_files missing expected MAT(s): {miss_exp}")
    diag = rec.get("diag")
    if type(diag) is not dict:
        errs.append(f"{side} run metadata missing diag object")
    else:
        if diag.get("norm_end") is not True:
            errs.append(f"{side} diag missing norm_end=True")
        if diag.get("print_present") is not True:
            errs.append(f"{side} diag missing print_present=True")
        acc = diag.get("accuracy_pct")
        if not ev.is_exact_num(acc) or not (0.0 <= float(acc) <= 100.0):
            errs.append(f"{side} diag missing finite accuracy_pct in [0,100] (got {acc!r})")
        dmats = diag.get("mat_files")
        if type(dmats) is not list or not dmats or not all(ev.is_nonempty_str(x) for x in dmats):
            errs.append(f"{side} diag missing non-empty mat_files")
        elif expected_mats:
            miss_dm = [m for m in expected_mats if m not in dmats]
            if miss_dm:
                errs.append(f"{side} diag.mat_files missing expected MAT(s): {miss_dm}")
        if side == "gpu":
            if diag.get("admitted") is not True or diag.get("backend") != "cuda":
                errs.append(
                    f"gpu diag missing admitted=True/backend=cuda (got {diag.get('admitted')!r}/{diag.get('backend')!r})"
                )
            werr = diag.get("witness_errors")
            if type(werr) is not list or len(werr) != 0:
                errs.append(f"gpu diag has witness_errors={werr!r}")
            sc = diag.get("swg_solve_count")
            pc = diag.get("print_solve_count")
            if type(sc) is not int or sc < 1 or type(pc) is not int or pc != sc:
                errs.append(f"gpu diag invalid dual witness solve counts (swg={sc!r}, print={pc!r})")
            if diag.get("boundary_values_ignored_count") != 0:
                errs.append(f"gpu diag boundary_values_ignored_count={diag.get('boundary_values_ignored_count')!r}")
    return errs


def _canonical_json_sha256(obj):
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _compute_cpu_repeat_planned_pairs(basins, requested_basins):
    """Deterministic ordered [[basin, mode], ...] sequence planned for --cpu-repeat-basins."""
    if type(requested_basins) is not int or requested_basins <= 0:
        return []
    pairs = []
    for binfo in basins[:requested_basins]:
        bname = binfo["basin"]
        for mode in sorted(binfo["modes"]):
            pairs.append([bname, mode])
    return pairs


def _validate_cpu_repeat_record(rec):
    """Fail-closed validation of a single --cpu-repeat-basins (basin, mode) record (Lock 2)."""
    errs = []
    if type(rec) is not dict or not rec:
        return ["missing or empty cpu_repeat mode record"]
    if rec.get("phase_ok") is not True:
        errs.append(
            f"cpu_repeat phase_ok must be True (got {rec.get('phase_ok')!r}; errors={rec.get('phase_errors')!r})"
        )
    perrs = rec.get("phase_errors")
    if type(perrs) is not list or len(perrs) != 0:
        errs.append(f"cpu_repeat phase_errors must be empty list [] (got {perrs!r})")
    unexp = rec.get("unexpected_mat_files")
    if type(unexp) is not list or len(unexp) != 0:
        errs.append(f"cpu_repeat unexpected_mat_files must be empty list [] (got {unexp!r})")
    rc_val = rec.get("rc")
    if type(rc_val) is not int:
        errs.append(f"cpu_repeat missing integer rc (got {rc_val!r})")
    elif not ev.rc_ok(rc_val):
        errs.append(f"cpu_repeat exit rc={rc_val}")
    if rec.get("timed_out") is not False:
        errs.append(f"cpu_repeat timed_out={rec.get('timed_out')!r}")
    if rec.get("deadline_hit") is not False:
        errs.append(f"cpu_repeat deadline_hit={rec.get('deadline_hit')!r}")
    if rec.get("deterministic_0bit") is not True:
        errs.append(f"cpu_repeat deterministic_0bit={rec.get('deterministic_0bit')!r}")
    mc = rec.get("mat_compare")
    if type(mc) is not dict or not mc:
        errs.append("cpu_repeat missing non-empty mat_compare")
    else:
        for mf, mres in sorted(mc.items()):
            if type(mres) is not dict or mres.get("pass") is not True:
                errs.append(f"cpu_repeat mat_compare[{mf}] failed: {mres!r}")
    return errs


def load_or_init_report(out_dir, identity, meta, out_real=None, pkg_real=None):
    """Load existing report.json and enforce strict resume identity binding (Fix B4)."""
    rpath = os.path.join(out_dir, "report.json")
    if out_real is not None:
        _ensure_safe_output_subpath(out_real, pkg_real, rpath, "report.json", is_dir=False, create=False)
    if os.path.isfile(rpath):
        doc = ev.load_strict(rpath)
        if type(doc) is not dict:
            raise CompareError(f"existing {rpath} is not a JSON object")
        old_id = doc.get("identity")
        if type(old_id) is not dict:
            raise CompareError(f"existing {rpath} missing identity binding block")
        for key in ("pkg_sha256", "basins_modes"):
            if old_id.get(key) != identity.get(key):
                raise CompareError(
                    f"resume identity mismatch on {key}: existing report belongs to a different package/layout"
                )
        for exe_key in ("swangpu_sha256", "nightly_exe_sha256"):
            if old_id.get(exe_key) is not None and identity.get(exe_key) is not None:
                if old_id[exe_key] != identity[exe_key]:
                    raise CompareError(f"resume identity mismatch on {exe_key}: refusing mixed binary outputs")
            elif identity.get(exe_key) is not None:
                old_id[exe_key] = identity[exe_key]
        if old_id.get("admit_implemented") is not None and identity.get("admit_implemented") is not None:
            if old_id["admit_implemented"] != identity["admit_implemented"]:
                raise CompareError("resume identity mismatch on admit_implemented flag")
        elif identity.get("admit_implemented") is not None:
            old_id["admit_implemented"] = identity["admit_implemented"]
        doc["updated_utc"] = utc_iso()
        doc.setdefault("basins", {})
        doc.setdefault("meta", {}).update(meta)
        return doc
    return {
        "schema": SCHEMA_VERSION,
        "created_utc": utc_iso(),
        "updated_utc": utc_iso(),
        "identity": dict(identity),
        "meta": meta,
        "basins": {},
        "cpu_repeat": {},
        "serial_diagnostic": {},
        "summary": {},
    }


def save_report_atomic(out_dir, report, out_real=None, pkg_real=None):
    rpath = os.path.join(out_dir, "report.json")
    if out_real is not None:
        _ensure_safe_output_subpath(out_real, pkg_real, rpath, "report.json", is_dir=False, create=False)
    elif os.path.islink(rpath):
        raise CompareError(f"report.json must not be a symlink: {rpath!r}")
    report["updated_utc"] = utc_iso()
    ev.atomic_dump_json(report, rpath, indent=2)


def _gpu_manifest_identity(rep_id):
    return {
        "phase": "gpu",
        "pkg_sha256": rep_id.get("pkg_sha256"),
        "basins_modes": rep_id.get("basins_modes"),
        "swangpu_sha256": rep_id.get("swangpu_sha256"),
        "admit_implemented": rep_id.get("admit_implemented"),
    }


def _cpu_manifest_identity(rep_id):
    return {
        "phase": "cpu",
        "pkg_sha256": rep_id.get("pkg_sha256"),
        "basins_modes": rep_id.get("basins_modes"),
        "nightly_exe_sha256": rep_id.get("nightly_exe_sha256"),
    }


def run_gpu_phase(args, basins, report, out_dir, gpu_deadline, tol=None, out_real=None, pkg_real=None):
    """Run GPU phase with ALL staging/housekeeping OUTSIDE --gpu-lock (Fixes B2, B4, B5).

    Stage 1 (outside lock): validate output subtrees & pre-existing raw_gpu <= cap, check deadline,
      pre-stage all basin/mode workdirs into out_dir/_work/.
    Stage 2 (inside lock): ONLY execute SWAN GPU subprocesses with pre-deadline PG cutoff.
      Zero staging, zero report writes, zero workdir deletion, zero copy/hashing under the lock.
    Stage 3 (outside lock): transactional raw_gpu commit (<= 1 GiB cap), SHA-256 manifest,
      diagnostics, completeness verification, report write, and workdir cleanup.
    """
    if tol is None:
        tol = deep_merge_tolerances(DEFAULT_TOLERANCES, None)
    if out_real is None:
        if os.path.islink(out_dir):
            raise CompareError(f"--out must not be a symlink: {out_dir!r}")
        out_real = os.path.realpath(out_dir)

    raw_gpu_root = _ensure_safe_output_subpath(
        out_real, pkg_real, os.path.join(out_dir, "raw_gpu"), "raw_gpu", is_dir=True, create=True
    )
    work_root = _ensure_safe_output_subpath(
        out_real, pkg_real, os.path.join(out_dir, "_work"), "_work", is_dir=True, create=True
    )
    sha_manifest_path = os.path.join(out_dir, "raw_gpu_sha256.json")
    _ensure_safe_output_subpath(out_real, pkg_real, sha_manifest_path, "raw_gpu_sha256.json", is_dir=False, create=False)

    # Check pre-existing on-disk bytes under raw_gpu + _commit_tmp + swap leftovers (Fix B4!) BEFORE running
    check_gpu_retained_and_swap_cap(out_real, raw_gpu_root, args.raw_gpu_max_bytes, fail_on_leftovers=True)

    swangpu_exe = os.path.abspath(args.swangpu)
    if not os.access(swangpu_exe, os.X_OK):
        raise CompareError(f"--swangpu is not executable: {swangpu_exe}")

    env_gpu = dict(os.environ)
    env_gpu["LC_ALL"] = "C"
    env_gpu["SWG_BACKEND"] = "cuda"
    env_gpu["SWG_FALLBACK"] = "none"
    env_gpu["CUDA_DISABLE_PTX_JIT"] = "1"
    env_gpu["SWG_RUN_RECORD"] = "swg_run.jsonl"
    if args.admit_implemented:
        env_gpu["SWG_ADMIT"] = "implemented"
    else:
        env_gpu.pop("SWG_ADMIT", None)

    tasks = []
    for binfo in basins:
        bname = binfo["basin"]
        report["basins"].setdefault(bname, {"gpu": {}, "cpu": {}, "modes": {}})
        for mode, deck_path in sorted(binfo["modes"].items()):
            workdir = os.path.join(work_root, f"gpu_{bname}_{mode}_{os.getpid()}")
            tasks.append((binfo, mode, deck_path, workdir))

    pre_staged = []  # (binfo, mode, deck_path, workdir, console_path)
    staged_mat_hashes_by_key = {}  # (bname, mode) -> {rel: {sha256, dev, ino, size}} for pre-staged .mat-substr inputs
    run_results = {}  # (bname, mode) -> res dict or None
    lock_wait_s = None
    lock_acquired_utc = None
    lock_released_utc = None
    deadline_skipped_before_lock = False
    lock_err_reason = None

    def _finalize_telemetry_and_console(res_dict):
        if type(res_dict) is not dict:
            return
        sevt = res_dict.pop("_vram_stop_evt", None)
        vt = res_dict.pop("_vram_thread", None)
        vbox = res_dict.pop("_vram_box", None)
        if sevt is not None:
            sevt.set()
        if vt is not None:
            vt.join(timeout=2.0)
        if vbox is not None:
            res_dict["peak_vram_mib"] = vbox[0]
        cpath = res_dict.get("console_path")
        if res_dict.get("console_tail") is None and cpath:
            res_dict["console_tail"] = read_console_tail(cpath)

    try:
        # --- STAGE 1 (OUTSIDE GPU LOCK): Check deadline, pre-stage ALL decks & pre-create exclusive console logs ---
        rem0 = seconds_until(gpu_deadline)
        if rem0 is not None and rem0 <= DEADLINE_RESERVE_S:
            deadline_skipped_before_lock = True
        else:
            for binfo, mode, deck_path, workdir in tasks:
                rem = seconds_until(gpu_deadline)
                if rem is not None and rem <= DEADLINE_RESERVE_S:
                    deadline_skipped_before_lock = True
                    break
                stage_isolated_workdir(binfo["dir"], deck_path, workdir, out_real=out_real, pkg_real=pkg_real)
                cfd, console_path = tempfile.mkstemp(prefix=".console_", suffix=".log", dir=workdir)
                os.close(cfd)
                staged_mat_hashes_by_key[(binfo["basin"], mode)] = snapshot_staged_mat_hashes(workdir)
                pre_staged.append((binfo, mode, deck_path, workdir, console_path))

        # Re-check deadline AFTER pre-staging and BEFORE acquiring GPU flock!
        rem_pre_lock = seconds_until(gpu_deadline)
        if rem_pre_lock is not None and rem_pre_lock <= DEADLINE_RESERVE_S:
            deadline_skipped_before_lock = True

        # --- STAGE 2 (INSIDE GPU LOCK): STRICTLY GPU SUBPROCESS EXECUTION ONLY! ---
        # Zero staging, zero console reads, zero telemetry joins, zero report/manifest writes, zero cleanup!
        if not deadline_skipped_before_lock and pre_staged:
            try:
                with FileFlock(
                    args.gpu_lock,
                    deadline_dt=gpu_deadline,
                    timeout_s=args.gpu_timeout_s,
                    reserve_s=DEADLINE_RESERVE_S,
                ) as lk:
                    lock_wait_s = lk.wait_s
                    lock_acquired_utc = lk.acquired_utc
                    for binfo, mode, deck_path, workdir, console_path in pre_staged:
                        rem = seconds_until(gpu_deadline)
                        if rem is not None and rem <= DEADLINE_RESERVE_S:
                            break
                        res = run_process_with_pg_cutoff(
                            [swangpu_exe],
                            cwd=workdir,
                            env=env_gpu,
                            timeout_s=args.gpu_timeout_s,
                            deadline_dt=gpu_deadline,
                            sample_vram=True,
                            reserve_s=DEADLINE_RESERVE_S,
                            console_path=console_path,
                            read_console=False,
                            join_telemetry=False,
                        )
                        run_results[(binfo["basin"], mode)] = res
                        if res["deadline_hit"] is True:
                            break
                lock_released_utc = utc_iso()
            except CompareError as exc:
                if "GPU deadline reserve reached" in str(exc):
                    deadline_skipped_before_lock = True
                    lock_err_reason = str(exc)
                else:
                    raise

        # --- STAGE 3 (STRICTLY OUTSIDE GPU LOCK): join telemetry, read console logs, commit, hash, reports, cleanup ---
        for res in run_results.values():
            _finalize_telemetry_and_console(res)

        report["meta"]["gpu_lock_path"] = args.gpu_lock
        report["meta"]["gpu_lock_wait_s"] = lock_wait_s
        report["meta"]["gpu_lock_acquired_utc"] = lock_acquired_utc
        report["meta"]["gpu_lock_released_utc"] = lock_released_utc

        for binfo, mode, deck_path, workdir in tasks:
            bname = binfo["basin"]
            brec = report["basins"][bname]
            res = run_results.get((bname, mode))
            if res is None:
                brec["gpu"][mode] = {
                    "rc": -15,
                    "timed_out": True,
                    "deadline_hit": True,
                    "kept_files": [],
                    "skipped_reason": lock_err_reason or "gpu_deadline_reserve_reached",
                }
            elif res["timed_out"] is True or res["deadline_hit"] is True:
                brec["gpu"][mode] = {
                    "rc": res["rc"],
                    "wall_s": res["wall_s"],
                    "peak_rss_mib": res["peak_rss_mib"],
                    "peak_vram_mib": res["peak_vram_mib"],
                    "timed_out": res["timed_out"],
                    "deadline_hit": res["deadline_hit"],
                    "kept_files": [],
                    "rejected_reason": "timed_out_or_deadline_hit",
                }
            else:
                exp_mats = resolve_expected_mats(binfo, mode)
                unexp_mats = find_unexpected_mat_files(
                    workdir, exp_mats, staged_mat_hashes=staged_mat_hashes_by_key.get((bname, mode))
                )
                picked = collect_output_files(
                    workdir, deck_path, exp_mats, include_swg_record=True
                )
                commit_outputs_transactional(
                    workdir, picked, raw_gpu_root, bname, mode,
                    cap_bytes=args.raw_gpu_max_bytes, out_real=out_real, pkg_real=pkg_real,
                )
                diag = parse_run_diagnostics(os.path.join(raw_gpu_root, bname, mode), expect_gpu=True)
                brec["gpu"][mode] = {
                    "rc": res["rc"],
                    "wall_s": res["wall_s"],
                    "peak_rss_mib": res["peak_rss_mib"],
                    "peak_vram_mib": res["peak_vram_mib"],
                    "timed_out": False,
                    "deadline_hit": False,
                    "kept_files": picked,
                    "unexpected_mat_files": unexp_mats,
                    "diag": diag,
                }
            if os.path.lexists(workdir):
                shutil.rmtree(workdir, ignore_errors=True)

        gpu_id_bind = _gpu_manifest_identity(report["identity"])
        write_retained_manifest(
            raw_gpu_root,
            sha_manifest_path,
            "swg.raw_gpu_sha256.v2",
            max_bytes=args.raw_gpu_max_bytes,
            identity_binding=gpu_id_bind,
            out_real=out_real,
            pkg_real=pkg_real,
        )
        report["identity"]["raw_gpu_manifest_sha256"] = ev.sha256_file(sha_manifest_path)
        report["identity"]["gpu_phase_completed"] = True
    finally:
        for res in run_results.values():
            _finalize_telemetry_and_console(res)
        for _binfo, _mode, _deck_path, workdir in tasks:
            if os.path.lexists(workdir):
                shutil.rmtree(workdir, ignore_errors=True)

    # Strict GPU phase completeness check (Fix B2: rc, witness, PRINT, accuracy_pct, expected MATs + required fields!)
    gpu_ok = True
    gpu_phase_errors = {}
    for binfo in basins:
        bname = binfo["basin"]
        for mode in sorted(binfo["modes"]):
            grec = report["basins"].get(bname, {}).get("gpu", {}).get(mode, {})
            perrs = validate_phase_mode_result(binfo, mode, grec, raw_gpu_root, tol, is_gpu=True)
            grec["phase_ok"] = len(perrs) == 0
            grec["phase_errors"] = perrs
            if perrs:
                gpu_ok = False
                gpu_phase_errors[f"{bname}/{mode}"] = perrs
    report["summary"]["gpu_phase_ok"] = gpu_ok
    report["summary"]["gpu_phase_errors"] = gpu_phase_errors
    save_report_atomic(out_dir, report, out_real=out_real, pkg_real=pkg_real)
    return 0 if gpu_ok else 1


def _run_one_cpu_job(
    exe, binfo, mode, deck_path, submask, threads, out_dir, raw_cpu_root, timeout_s, deadline_dt, tag,
    commit_lock=None, out_real=None, pkg_real=None,
):
    bname = binfo["basin"]
    tid = threading.get_ident()
    workdir = os.path.join(out_dir, "_work", f"{tag}_{bname}_{mode}_{os.getpid()}_{tid}")
    mpi_tmp = os.path.join(out_dir, "_mpi_tmp", f"{tag}_{bname}_{mode}_{os.getpid()}_{tid}")
    try:
        if out_real is not None:
            _ensure_safe_output_subpath(out_real, pkg_real, mpi_tmp, "mpi_tmp", is_dir=True, create=False)
        os.makedirs(mpi_tmp, mode=0o700, exist_ok=True)
        os.chmod(mpi_tmp, 0o700)
        stage_isolated_workdir(binfo["dir"], deck_path, workdir, out_real=out_real, pkg_real=pkg_real)
        staged_mat_hashes = snapshot_staged_mat_hashes(workdir)

        # Re-check deadline AFTER staging and BEFORE launching CPU subprocess!
        rem = seconds_until(deadline_dt)
        if rem is not None and rem <= DEADLINE_RESERVE_S:
            return {
                "rc": -15,
                "wall_s": 0.0,
                "peak_rss_mib": None,
                "timed_out": True,
                "deadline_hit": True,
                "cpu_mask": submask,
                "threads": threads,
                "kept_files": [],
                "skipped_reason": "cpu_deadline_reserve_reached_after_stage",
            }

        env_cpu = dict(os.environ)
        env_cpu["LC_ALL"] = "C"
        env_cpu["TMPDIR"] = mpi_tmp
        t_str = str(threads)
        env_cpu["OMP_NUM_THREADS"] = t_str
        env_cpu["OPENBLAS_NUM_THREADS"] = t_str
        env_cpu["MKL_NUM_THREADS"] = t_str
        env_cpu["NUMEXPR_NUM_THREADS"] = t_str
        argv = ["nice", "-n", "19", "taskset", "-c", submask, exe]
        res = run_process_with_pg_cutoff(
            argv,
            cwd=workdir,
            env=env_cpu,
            timeout_s=timeout_s,
            deadline_dt=deadline_dt,
            sample_vram=False,
            reserve_s=DEADLINE_RESERVE_S,
        )
        if res["timed_out"] is True or res["deadline_hit"] is True:
            return {
                "rc": res["rc"],
                "wall_s": res["wall_s"],
                "peak_rss_mib": res["peak_rss_mib"],
                "timed_out": res["timed_out"],
                "deadline_hit": res["deadline_hit"],
                "cpu_mask": submask,
                "threads": threads,
                "kept_files": [],
                "rejected_reason": "timed_out_or_deadline_hit",
            }
        exp_mats = resolve_expected_mats(binfo, mode)
        unexp_mats = find_unexpected_mat_files(workdir, exp_mats, staged_mat_hashes=staged_mat_hashes)
        picked = collect_output_files(
            workdir, deck_path, exp_mats, include_swg_record=False
        )
        if commit_lock is not None:
            with commit_lock:
                commit_outputs_transactional(
                    workdir, picked, raw_cpu_root, bname, mode,
                    cap_bytes=None, out_real=out_real, pkg_real=pkg_real,
                )
        else:
            commit_outputs_transactional(
                workdir, picked, raw_cpu_root, bname, mode,
                cap_bytes=None, out_real=out_real, pkg_real=pkg_real,
            )
        diag = parse_run_diagnostics(os.path.join(raw_cpu_root, bname, mode), expect_gpu=False)
        return {
            "rc": res["rc"],
            "wall_s": res["wall_s"],
            "peak_rss_mib": res["peak_rss_mib"],
            "timed_out": False,
            "deadline_hit": False,
            "cpu_mask": submask,
            "threads": threads,
            "kept_files": picked,
            "unexpected_mat_files": unexp_mats,
            "diag": diag,
        }
    finally:
        if os.path.lexists(workdir):
            shutil.rmtree(workdir)
        if os.path.lexists(mpi_tmp):
            shutil.rmtree(mpi_tmp)


def run_cpu_phase(args, basins, report, out_dir, cpu_deadline, tol=None, out_real=None, pkg_real=None):
    if tol is None:
        tol = deep_merge_tolerances(DEFAULT_TOLERANCES, None)
    if out_real is None:
        if os.path.islink(out_dir):
            raise CompareError(f"--out must not be a symlink: {out_dir!r}")
        out_real = os.path.realpath(out_dir)

    nightly_exe = os.path.abspath(args.nightly_exe)
    if not os.access(nightly_exe, os.X_OK):
        raise CompareError(f"--nightly-exe is not executable: {nightly_exe}")

    submasks = slice_cpu_masks(args.cpus, args.nightly_threads)
    report["meta"]["cpu_submasks"] = submasks
    report["meta"]["nightly_threads"] = args.nightly_threads
    raw_cpu_root = _ensure_safe_output_subpath(
        out_real, pkg_real, os.path.join(out_dir, "raw_cpu"), "raw_cpu", is_dir=True, create=True
    )
    _ensure_safe_output_subpath(out_real, pkg_real, os.path.join(out_dir, "_work"), "_work", is_dir=True, create=True)
    _ensure_safe_output_subpath(
        out_real, pkg_real, os.path.join(out_dir, "_mpi_tmp"), "_mpi_tmp", is_dir=True, create=True
    )
    cpu_manifest_path = os.path.join(out_dir, "raw_cpu_sha256.json")
    _ensure_safe_output_subpath(out_real, pkg_real, cpu_manifest_path, "raw_cpu_sha256.json", is_dir=False, create=False)
    # Reject any pre-existing symlink anywhere inside raw_cpu before launching jobs (Fix B4)
    scan_dir_disk_usage(raw_cpu_root)

    tasks = []
    for binfo in basins:
        for mode, deck_path in sorted(binfo["modes"].items()):
            tasks.append((binfo, mode, deck_path))

    lock = threading.Lock()
    commit_lock = threading.Lock()
    free_masks = list(submasks)
    completed_by_basin = {b["basin"]: 0 for b in basins}
    expected_by_basin = {b["basin"]: len(b["modes"]) for b in basins}

    def _worker(task):
        binfo, mode, deck_path = task
        with lock:
            mask = free_masks.pop(0)
        try:
            rem = seconds_until(cpu_deadline)
            if rem is not None and rem <= DEADLINE_RESERVE_S:
                return binfo["basin"], mode, {
                    "rc": -15,
                    "timed_out": True,
                    "deadline_hit": True,
                    "kept_files": [],
                    "skipped_reason": "cpu_deadline_reserve_reached",
                }
            res = _run_one_cpu_job(
                nightly_exe, binfo, mode, deck_path, mask, args.nightly_threads,
                out_dir, raw_cpu_root, args.cpu_timeout_s, cpu_deadline, "cpu",
                commit_lock=commit_lock, out_real=out_real, pkg_real=pkg_real,
            )
            return binfo["basin"], mode, res
        finally:
            with lock:
                free_masks.append(mask)

    with concurrent.futures.ThreadPoolExecutor(max_workers=len(submasks)) as ex:
        futs = [ex.submit(_worker, t) for t in tasks]
        for fut in concurrent.futures.as_completed(futs):
            bname, mode, res = fut.result()
            brec = report["basins"].setdefault(bname, {"gpu": {}, "cpu": {}, "modes": {}})
            brec["cpu"][mode] = res
            completed_by_basin[bname] += 1
            if completed_by_basin[bname] >= expected_by_basin[bname]:
                save_report_atomic(out_dir, report, out_real=out_real, pkg_real=pkg_real)

    # --cpu-repeat-basins N: re-evaluate >= 180 s margin BEFORE EVERY individual repeat launch!
    # Always emit a canonical cpu_repeat block and bind (requested, stop_at, sha256) into raw_cpu_sha256.json!
    n_rep = args.cpu_repeat_basins
    planned_pairs = _compute_cpu_repeat_planned_pairs(basins, n_rep)
    if n_rep > 0:
        rem = seconds_until(cpu_deadline)
        if rem is not None and rem < REPEAT_MIN_MARGIN_S:
            stop_at = planned_pairs[0] if planned_pairs else None
            stop_msg = (
                f"stopped before {stop_at[0]}/{stop_at[1]}: remaining {rem:.1f}s < {REPEAT_MIN_MARGIN_S:.0f}s"
                if stop_at is not None
                else f"insufficient margin before cpu_deadline ({rem:.1f}s < {REPEAT_MIN_MARGIN_S:.0f}s)"
            )
            report["cpu_repeat"] = {
                "ran": False,
                "requested": n_rep,
                "requested_basins": n_rep,
                "completed": 0,
                "planned_pairs": planned_pairs,
                "stop_at": stop_at,
                "stopped_reason": stop_msg,
                "reason": f"insufficient margin before cpu_deadline ({rem:.1f}s < {REPEAT_MIN_MARGIN_S:.0f}s)",
                "basins": {},
            }
        else:
            rep_root = _ensure_safe_output_subpath(
                out_real, pkg_real, os.path.join(out_dir, "raw_cpu_repeat"), "raw_cpu_repeat", is_dir=True, create=True
            )
            chosen = [b for b in basins if all(
                ev.rc_ok(report["basins"].get(b["basin"], {}).get("cpu", {}).get(m, {}).get("rc"))
                and report["basins"].get(b["basin"], {}).get("cpu", {}).get(m, {}).get("timed_out") is not True
                and report["basins"].get(b["basin"], {}).get("cpu", {}).get(m, {}).get("deadline_hit") is not True
                for m in b["modes"]
            )][:n_rep]
            rep_results = {}
            stop_at = None
            stopped_reason = None
            try:
                for binfo in chosen:
                    bname = binfo["basin"]
                    b_rep = {}
                    for mode, deck_path in sorted(binfo["modes"].items()):
                        rem_now = seconds_until(cpu_deadline)
                        if rem_now is not None and rem_now < REPEAT_MIN_MARGIN_S:
                            stop_at = [bname, mode]
                            stopped_reason = (
                                f"stopped before {bname}/{mode}: remaining {rem_now:.1f}s < {REPEAT_MIN_MARGIN_S:.0f}s"
                            )
                            break
                        r2 = _run_one_cpu_job(
                            nightly_exe, binfo, mode, deck_path, submasks[0], args.nightly_threads,
                            out_dir, rep_root, args.cpu_timeout_s, cpu_deadline, "cpurep",
                            out_real=out_real, pkg_real=pkg_real,
                        )
                        rep_phase_errs = validate_phase_mode_result(binfo, mode, r2, rep_root, tol, is_gpu=False)
                        r2_unexp = r2.get("unexpected_mat_files")
                        unexp_ok = type(r2_unexp) is list and len(r2_unexp) == 0
                        dir1 = os.path.join(raw_cpu_root, bname, mode)
                        dir2 = os.path.join(rep_root, bname, mode)
                        mats1 = sorted(fn for fn in os.listdir(dir1) if fn.lower().endswith(".mat")) if os.path.isdir(dir1) else []
                        mat_cmp = {}
                        all_bit_exact = (
                            len(rep_phase_errs) == 0
                            and unexp_ok
                            and ev.rc_ok(r2["rc"])
                            and r2.get("timed_out") is False
                            and r2.get("deadline_hit") is False
                            and len(mats1) > 0
                        )
                        if not mats1:
                            rep_phase_errs.append("no primary .mat files to compare in repeat")
                        for mf in mats1:
                            p2 = os.path.join(dir2, mf)
                            if os.path.isfile(p2):
                                mc = compare_mat_bit_exact(os.path.join(dir1, mf), p2)
                                mat_cmp[mf] = mc
                                if mc["pass"] is not True:
                                    all_bit_exact = False
                                    rep_phase_errs.append(
                                        f"repeat MAT bit mismatch on {mf}: {mc.get('reason', 'differs')}"
                                    )
                            else:
                                mat_cmp[mf] = {"pass": False, "reason": "missing in repeat run"}
                                all_bit_exact = False
                                rep_phase_errs.append(f"repeat missing MAT file {mf}")
                        b_rep[mode] = {
                            "rc": r2["rc"],
                            "wall_s": r2["wall_s"],
                            "timed_out": r2.get("timed_out") is True,
                            "deadline_hit": r2.get("deadline_hit") is True,
                            "unexpected_mat_files": r2_unexp,
                            "phase_ok": len(rep_phase_errs) == 0 and all_bit_exact,
                            "phase_errors": rep_phase_errs,
                            "deterministic_0bit": all_bit_exact,
                            "mat_compare": mat_cmp,
                        }
                    if b_rep:
                        rep_results[bname] = b_rep
                    if stopped_reason is not None:
                        break
            finally:
                if os.path.lexists(rep_root):
                    shutil.rmtree(rep_root)
            report["cpu_repeat"] = {
                "ran": len(rep_results) > 0,
                "requested": n_rep,
                "requested_basins": n_rep,
                "completed": len(rep_results),
                "planned_pairs": planned_pairs,
                "stop_at": stop_at,
                "stopped_reason": stopped_reason,
                "basins": rep_results,
            }
    else:
        report["cpu_repeat"] = {
            "ran": False,
            "requested": 0,
            "requested_basins": 0,
            "completed": 0,
            "planned_pairs": [],
            "stop_at": None,
            "stopped_reason": None,
            "reason": "disabled (--cpu-repeat-basins 0)",
            "basins": {},
        }

    cpu_id_bind = _cpu_manifest_identity(report["identity"])
    cpu_repeat_bind = {
        "cpu_repeat_requested": report["cpu_repeat"]["requested_basins"],
        "cpu_repeat_stop_at": report["cpu_repeat"]["stop_at"],
        "cpu_repeat_sha256": _canonical_json_sha256(report["cpu_repeat"]),
    }
    write_retained_manifest(
        raw_cpu_root,
        cpu_manifest_path,
        "swg.raw_cpu_sha256.v2",
        max_bytes=None,
        identity_binding=cpu_id_bind,
        extra_fields=cpu_repeat_bind,
        out_real=out_real,
        pkg_real=pkg_real,
    )
    report["identity"]["raw_cpu_manifest_sha256"] = ev.sha256_file(cpu_manifest_path)
    report["identity"]["cpu_phase_completed"] = True
    save_report_atomic(out_dir, report, out_real=out_real, pkg_real=pkg_real)

    # Strict CPU phase completeness check (Fix B2 + Lock 2: primary runs AND --cpu-repeat-basins runs!)
    cpu_ok = True
    cpu_phase_errors = {}
    for binfo in basins:
        bname = binfo["basin"]
        for mode in sorted(binfo["modes"]):
            crec = report["basins"].get(bname, {}).get("cpu", {}).get(mode, {})
            perrs = validate_phase_mode_result(binfo, mode, crec, raw_cpu_root, tol, is_gpu=False)
            crec["phase_ok"] = len(perrs) == 0
            crec["phase_errors"] = perrs
            if perrs:
                cpu_ok = False
                cpu_phase_errors[f"{bname}/{mode}"] = perrs
    rep_block = report.get("cpu_repeat")
    if type(rep_block) is dict and rep_block.get("ran") is True:
        rep_basins = rep_block.get("basins")
        if type(rep_basins) is not dict or not rep_basins:
            cpu_ok = False
            cpu_phase_errors["cpu_repeat"] = ["cpu_repeat.ran is True but basins is missing or empty"]
        else:
            for rbname, rmodes in sorted(rep_basins.items()):
                if type(rmodes) is not dict or not rmodes:
                    cpu_ok = False
                    cpu_phase_errors[f"{rbname}:repeat"] = ["malformed cpu_repeat basin entry"]
                    continue
                for rmode, rrec in sorted(rmodes.items()):
                    rerrs = _validate_cpu_repeat_record(rrec)
                    if rerrs:
                        cpu_ok = False
                        cpu_phase_errors[f"{rbname}/{rmode}:repeat"] = rerrs
    report["summary"]["cpu_phase_ok"] = cpu_ok
    report["summary"]["cpu_phase_errors"] = cpu_phase_errors
    save_report_atomic(out_dir, report, out_real=out_real, pkg_real=pkg_real)
    return 0 if cpu_ok else 1


def run_score_phase(args, basins, report, out_dir, tol, cpu_deadline, out_real=None, pkg_real=None):
    if out_real is None:
        if os.path.islink(out_dir):
            raise CompareError(f"--out must not be a symlink: {out_dir!r}")
        out_real = os.path.realpath(out_dir)

    raw_gpu_root = _ensure_safe_output_subpath(
        out_real, pkg_real, os.path.join(out_dir, "raw_gpu"), "raw_gpu", is_dir=True, create=False
    )
    raw_cpu_root = _ensure_safe_output_subpath(
        out_real, pkg_real, os.path.join(out_dir, "raw_cpu"), "raw_cpu", is_dir=True, create=False
    )
    gpu_manifest_path = os.path.join(out_dir, "raw_gpu_sha256.json")
    cpu_manifest_path = os.path.join(out_dir, "raw_cpu_sha256.json")
    _ensure_safe_output_subpath(out_real, pkg_real, gpu_manifest_path, "raw_gpu_sha256.json", is_dir=False, create=False)
    _ensure_safe_output_subpath(out_real, pkg_real, cpu_manifest_path, "raw_cpu_sha256.json", is_dir=False, create=False)

    # Require BOTH completed phase identities AND BOTH manifests unconditionally (Fix B4!)
    rep_id = report.get("identity")
    if type(rep_id) is not dict:
        raise CompareError("report.json missing identity block for --phase score")
    if rep_id.get("gpu_phase_completed") is not True or not ev.is_nonempty_str(rep_id.get("swangpu_sha256")):
        raise CompareError("cannot score: GPU phase has not completed with bound executable identity")
    if rep_id.get("cpu_phase_completed") is not True or not ev.is_nonempty_str(rep_id.get("nightly_exe_sha256")):
        raise CompareError("cannot score: CPU phase has not completed with bound executable identity")
    if not ev.is_nonempty_str(rep_id.get("raw_gpu_manifest_sha256")):
        raise CompareError("cannot score: missing raw_gpu_manifest_sha256 binding in report.json")
    if not ev.is_nonempty_str(rep_id.get("raw_cpu_manifest_sha256")):
        raise CompareError("cannot score: missing raw_cpu_manifest_sha256 binding in report.json")

    # Account for BOTH raw_gpu AND _commit_tmp / swap leftovers against <= 1 GiB cap BEFORE scoring (Fix B4!)
    check_gpu_retained_and_swap_cap(out_real, raw_gpu_root, args.raw_gpu_max_bytes, fail_on_leftovers=True)

    verify_retained_manifest(
        raw_gpu_root,
        gpu_manifest_path,
        max_bytes=args.raw_gpu_max_bytes,
        expected_identity=_gpu_manifest_identity(rep_id),
        expected_manifest_sha256=rep_id["raw_gpu_manifest_sha256"],
    )
    cpu_man_doc = verify_retained_manifest(
        raw_cpu_root,
        cpu_manifest_path,
        max_bytes=None,
        expected_identity=_cpu_manifest_identity(rep_id),
        expected_manifest_sha256=rep_id["raw_cpu_manifest_sha256"],
    )

    n_bitgleich = 0
    n_toleranz = 0
    n_fail = 0
    differing_for_serial = []

    # Unconditionally enforce prior phase summary flags gpu_phase_ok & cpu_phase_ok (Lock 2 / B2)!
    sm_prev = report.get("summary")
    phase_summary_failures = []
    if type(sm_prev) is not dict:
        phase_summary_failures.append("report.json missing summary block")
    else:
        if sm_prev.get("gpu_phase_ok") is not True:
            phase_summary_failures.append(
                f"gpu_phase_ok must be True (got {sm_prev.get('gpu_phase_ok')!r}; errors={sm_prev.get('gpu_phase_errors')!r})"
            )
        if "gpu_phase_errors" not in sm_prev or type(sm_prev["gpu_phase_errors"]) is not dict or len(sm_prev["gpu_phase_errors"]) > 0:
            phase_summary_failures.append(f"gpu_phase_errors must be empty dict {{}} (got {sm_prev.get('gpu_phase_errors')!r})")
        if sm_prev.get("cpu_phase_ok") is not True:
            phase_summary_failures.append(
                f"cpu_phase_ok must be True (got {sm_prev.get('cpu_phase_ok')!r}; errors={sm_prev.get('cpu_phase_errors')!r})"
            )
        if "cpu_phase_errors" not in sm_prev or type(sm_prev["cpu_phase_errors"]) is not dict or len(sm_prev["cpu_phase_errors"]) > 0:
            phase_summary_failures.append(f"cpu_phase_errors must be empty dict {{}} (got {sm_prev.get('cpu_phase_errors')!r})")

    # Unconditionally bind report["cpu_repeat"] to raw_cpu_sha256.json AND enforce exact ordered prefix!
    # Strict explicit key presence (`in`, never `.get()` for nullable fields) & exact Python types (`type(v) is int`, never bool==int).
    def _is_valid_stop_pair(v):
        return type(v) is list and len(v) == 2 and ev.is_nonempty_str(v[0]) and ev.is_nonempty_str(v[1])

    def _is_hex_sha256(v):
        return type(v) is str and len(v) == 64 and all(c in "0123456789abcdef" for c in v)

    rep_basins = {}
    expected_prefix_by_basin = {}
    global_repeat_failures = []
    man_ok = True
    man_req = None
    man_stop_at = None
    man_rep_sha = None

    if "cpu_repeat_requested" not in cpu_man_doc:
        global_repeat_failures.append("raw_cpu_sha256.json missing explicit cpu_repeat_requested key")
        man_ok = False
    else:
        man_req = cpu_man_doc["cpu_repeat_requested"]
        if type(man_req) is not int or man_req < 0:
            global_repeat_failures.append(f"raw_cpu_sha256.json invalid cpu_repeat_requested (got {man_req!r})")
            man_ok = False

    if "cpu_repeat_stop_at" not in cpu_man_doc:
        global_repeat_failures.append("raw_cpu_sha256.json missing explicit cpu_repeat_stop_at key")
        man_ok = False
    else:
        man_stop_at = cpu_man_doc["cpu_repeat_stop_at"]
        if man_stop_at is not None and not _is_valid_stop_pair(man_stop_at):
            global_repeat_failures.append(f"raw_cpu_sha256.json invalid cpu_repeat_stop_at (got {man_stop_at!r})")
            man_ok = False

    if "cpu_repeat_sha256" not in cpu_man_doc:
        global_repeat_failures.append("raw_cpu_sha256.json missing explicit cpu_repeat_sha256 key")
        man_ok = False
    else:
        man_rep_sha = cpu_man_doc["cpu_repeat_sha256"]
        if not _is_hex_sha256(man_rep_sha):
            global_repeat_failures.append(f"raw_cpu_sha256.json invalid cpu_repeat_sha256 (got {man_rep_sha!r})")
            man_ok = False

    if "cpu_repeat" not in report or type(report["cpu_repeat"]) is not dict or not report["cpu_repeat"]:
        global_repeat_failures.append("report.json missing mandatory cpu_repeat block")
    else:
        rep_block = report["cpu_repeat"]
        req_keys = ("ran", "requested", "requested_basins", "completed", "planned_pairs", "stop_at", "stopped_reason", "basins")
        missing_rep_keys = [k for k in req_keys if k not in rep_block]
        if missing_rep_keys:
            global_repeat_failures.append(f"cpu_repeat missing mandatory key(s): {missing_rep_keys}")

        if "basins" in rep_block:
            rb = rep_block["basins"]
            if type(rb) is not dict:
                global_repeat_failures.append(f"cpu_repeat.basins must be a JSON object (got {type(rb).__name__})")
            else:
                rep_basins = rb

        req_b = rep_block["requested_basins"] if "requested_basins" in rep_block else None
        req_legacy = rep_block["requested"] if "requested" in rep_block else None
        comp_val = rep_block["completed"] if "completed" in rep_block else None
        ran_val = rep_block["ran"] if "ran" in rep_block else None
        planned_val = rep_block["planned_pairs"] if "planned_pairs" in rep_block else None
        stop_at_present = "stop_at" in rep_block
        stop_at = rep_block["stop_at"] if stop_at_present else None
        stopped_reason_present = "stopped_reason" in rep_block
        stopped_reason = rep_block["stopped_reason"] if stopped_reason_present else None
        has_cpu_dl = ev.is_nonempty_str(report.get("meta", {}).get("cpu_deadline_utc"))

        if "ran" in rep_block and type(ran_val) is not bool:
            global_repeat_failures.append(f"cpu_repeat.ran must be bool (got {ran_val!r})")
        if "requested_basins" in rep_block and (type(req_b) is not int or req_b < 0):
            global_repeat_failures.append(f"cpu_repeat.requested_basins must be non-negative int (got {req_b!r})")
        if "requested" in rep_block and (type(req_legacy) is not int or req_legacy < 0):
            global_repeat_failures.append(f"cpu_repeat.requested must be non-negative int (got {req_legacy!r})")
        if "completed" in rep_block and (type(comp_val) is not int or comp_val < 0):
            global_repeat_failures.append(f"cpu_repeat.completed must be non-negative int (got {comp_val!r})")
        if "planned_pairs" in rep_block and (
            type(planned_val) is not list or not all(_is_valid_stop_pair(p) for p in planned_val)
        ):
            global_repeat_failures.append(f"cpu_repeat.planned_pairs must be list of [basin, mode] pairs (got {planned_val!r})")
        if stop_at_present and stop_at is not None and not _is_valid_stop_pair(stop_at):
            global_repeat_failures.append(f"cpu_repeat.stop_at must be null or [basin, mode] (got {stop_at!r})")
        if stopped_reason_present and stopped_reason is not None and not ev.is_nonempty_str(stopped_reason):
            global_repeat_failures.append(f"cpu_repeat.stopped_reason must be null or non-empty string (got {stopped_reason!r})")
        if "reason" in rep_block and not ev.is_nonempty_str(rep_block["reason"]):
            global_repeat_failures.append(f"cpu_repeat.reason must be non-empty string when present (got {rep_block['reason']!r})")

        if man_ok:
            if type(req_b) is not int or req_b != man_req or type(req_legacy) is not int or req_legacy != man_req:
                global_repeat_failures.append(
                    f"cpu_repeat requested mismatch vs raw_cpu_sha256.json "
                    f"(report=({req_b!r}, {req_legacy!r}) manifest={man_req!r})"
                )
            if not stop_at_present or stop_at != man_stop_at:
                global_repeat_failures.append(
                    f"cpu_repeat.stop_at mismatch vs raw_cpu_sha256.json "
                    f"(present={stop_at_present}, report={stop_at!r}, manifest={man_stop_at!r})"
                )
            try:
                got_rep_sha = _canonical_json_sha256(rep_block)
            except (TypeError, ValueError) as exc:
                global_repeat_failures.append(f"cpu_repeat non-canonical JSON: {exc}")
                got_rep_sha = None
            if got_rep_sha != man_rep_sha:
                global_repeat_failures.append(
                    f"cpu_repeat SHA-256 mismatch vs raw_cpu_sha256.json "
                    f"(got {str(got_rep_sha)[:16]} exp {man_rep_sha[:16]})"
                )

        # Independently recompute exact ordered planned_pairs and required prefix from discovered package basins!
        eff_req = man_req if man_ok else (req_b if type(req_b) is int and req_b >= 0 else None)
        eff_stop = man_stop_at if man_ok else (stop_at if (stop_at is None or _is_valid_stop_pair(stop_at)) else None)
        if eff_req is not None:
            expected_planned = _compute_cpu_repeat_planned_pairs(basins, eff_req)
            if planned_val != expected_planned:
                global_repeat_failures.append(
                    f"cpu_repeat.planned_pairs mismatch (got {planned_val!r} exp {expected_planned!r})"
                )
            if eff_stop is None:
                expected_exec = expected_planned
                if stopped_reason is not None:
                    global_repeat_failures.append(
                        f"cpu_repeat.stopped_reason set ({stopped_reason!r}) while stop_at is null"
                    )
            else:
                if not ev.is_nonempty_str(stopped_reason):
                    global_repeat_failures.append("cpu_repeat.stop_at set without stopped_reason")
                if not has_cpu_dl:
                    global_repeat_failures.append("cpu_repeat.stop_at set without cpu_deadline_utc")
                if eff_stop not in expected_planned:
                    global_repeat_failures.append(
                        f"cpu_repeat.stop_at {eff_stop!r} not in planned_pairs {expected_planned!r}"
                    )
                    expected_exec = None
                else:
                    expected_exec = expected_planned[:expected_planned.index(eff_stop)]

            if expected_exec is not None:
                for eb, em in expected_exec:
                    expected_prefix_by_basin.setdefault(eb, []).append(em)
                # Build exact executed pairs list in deterministic (basin, mode) order
                actual_exec = []
                for binfo in basins:
                    bn = binfo["basin"]
                    brm = rep_basins.get(bn)
                    if type(brm) is dict:
                        for rm in sorted(brm):
                            actual_exec.append([bn, rm])
                if actual_exec != expected_exec:
                    global_repeat_failures.append(
                        f"cpu_repeat executed pairs {actual_exec!r} != required prefix {expected_exec!r} "
                        f"(stop_at={eff_stop!r})"
                    )
                exp_ran = len(expected_exec) > 0
                if ran_val is not exp_ran:
                    global_repeat_failures.append(
                        f"cpu_repeat.ran={ran_val!r} does not match expected {exp_ran!r}"
                    )
                exp_comp = len(expected_prefix_by_basin)
                if type(comp_val) is not int or comp_val != exp_comp:
                    global_repeat_failures.append(
                        f"cpu_repeat.completed={comp_val!r} != expected {exp_comp}"
                    )

    for binfo in basins:
        validate_basin_mode_decks(binfo)
        bname = binfo["basin"]
        brec = report["basins"].setdefault(bname, {"gpu": {}, "cpu": {}, "modes": {}})
        brec["modes"] = {}
        basin_failures = []
        basin_bit_diffs = 0
        basin_any_tol = False

        # Require both with_dissurf and no_dissurf whenever a basin uses the DISSURF split convention
        mode_keys = set(binfo["modes"])
        if not args.allow_single_mode and (
            ("with_dissurf" in mode_keys and "no_dissurf" not in mode_keys)
            or ("no_dissurf" in mode_keys and "with_dissurf" not in mode_keys)
        ):
            basin_failures.append(
                f"missing paired DISSURF invariance mode (present={sorted(mode_keys)}; need both with_dissurf and no_dissurf)"
            )

        for mode, deck_path in sorted(binfo["modes"].items()):
            g_dir = os.path.join(raw_gpu_root, bname, mode)
            c_dir = os.path.join(raw_cpu_root, bname, mode)
            g_diag = parse_run_diagnostics(g_dir, expect_gpu=True) if os.path.isdir(g_dir) else {
                "norm_end": False, "print_present": False, "errfile_present": False, "errfile_lines": [],
                "accuracy_pct": None, "boundary_values_ignored_count": 0, "solver_removed_count": 0,
                "solver_removed_coords": [], "admitted": False, "backend": None, "swg_solve_count": 0,
                "print_solve_count": 0, "witness_errors": ["missing raw_gpu directory"], "mat_files": [],
            }
            c_diag = parse_run_diagnostics(c_dir, expect_gpu=False) if os.path.isdir(c_dir) else {
                "norm_end": False, "print_present": False, "errfile_present": False, "errfile_lines": [],
                "accuracy_pct": None, "boundary_values_ignored_count": 0, "solver_removed_count": 0,
                "solver_removed_coords": [], "admitted": None, "backend": None, "swg_solve_count": 0,
                "print_solve_count": 0, "witness_errors": [], "mat_files": [],
            }

            exp_mats = resolve_expected_mats(binfo, mode)
            observed_mats = sorted(set(g_diag["mat_files"]) | set(c_diag["mat_files"]))
            mats = sorted(set(exp_mats) | set(observed_mats)) if exp_mats else observed_mats

            # Strictly require complete verified subprocess metadata (phase_ok=True, diag, expected MATs) (Fix B2!)
            rc_fails = []
            rc_fails.extend(_validate_phase_subprocess_record(brec.get("gpu", {}).get(mode), "gpu", expected_mats=exp_mats))
            rc_fails.extend(_validate_phase_subprocess_record(brec.get("cpu", {}).get(mode), "cpu", expected_mats=exp_mats))

            req_fields = resolve_required_fields(binfo, mode, tol)

            if not mats:
                mode_res = {
                    "verdict": "FAIL",
                    "mat_results": {},
                    "failures": rc_fails + ["no .mat outputs found or expected"],
                }
            else:
                mat_res = {}
                mode_fails = list(rc_fails)
                if exp_mats:
                    miss_g = [m for m in exp_mats if m not in g_diag["mat_files"]]
                    miss_c = [m for m in exp_mats if m not in c_diag["mat_files"]]
                    if miss_g:
                        mode_fails.append(f"missing expected GPU MAT file(s): {miss_g}")
                    if miss_c:
                        mode_fails.append(f"missing expected CPU MAT file(s): {miss_c}")
                mode_bdiffs = 0
                for mf in mats:
                    ev_r = evaluate_mat_pair(
                        os.path.join(g_dir, mf),
                        os.path.join(c_dir, mf),
                        g_diag,
                        c_diag,
                        tol,
                        spot_pins=binfo.get("spot_pins"),
                        required_fields=req_fields,
                        mode=mode,
                    )
                    mat_res[mf] = ev_r
                    if ev_r["verdict"] == "FAIL":
                        mode_fails.extend(f"{mf}: {x}" for x in ev_r["failures"])
                    if type(ev_r["total_bit_diffs"]) is int:
                        mode_bdiffs += ev_r["total_bit_diffs"]
                    else:
                        mode_fails.append(f"{mf}: bit_diffs unavailable")
                if mode_fails:
                    mv = "FAIL"
                elif mode_bdiffs == 0:
                    mv = "PASS (bitgleich)"
                else:
                    mv = "PASS (in Toleranz)"
                mode_res = {
                    "verdict": mv,
                    "total_bit_diffs": mode_bdiffs,
                    "mat_results": mat_res,
                    "failures": mode_fails,
                }
                if mode_bdiffs > 0:
                    differing_for_serial.append((binfo, mode, deck_path, mats))

            brec["modes"][mode] = mode_res
            if mode_res["verdict"] == "FAIL":
                basin_failures.extend(f"[{mode}] {x}" for x in mode_res["failures"])
            elif mode_res["verdict"] == "PASS (in Toleranz)":
                basin_any_tol = True
                basin_bit_diffs += mode_res.get("total_bit_diffs", 0)

        # 7-field 0-bit DISSURF invariance check (ANSWER_DISSURF.md #2)
        inv = {"applicable": False}
        if "with_dissurf" in binfo["modes"] and "no_dissurf" in binfo["modes"]:
            inv["applicable"] = True
            exp_inv_mats = resolve_expected_mats(binfo, "no_dissurf")
            for side, root_dir in (("gpu", raw_gpu_root), ("cpu", raw_cpu_root)):
                dw = os.path.join(root_dir, bname, "with_dissurf")
                dn = os.path.join(root_dir, bname, "no_dissurf")
                obs_n = sorted(fn for fn in os.listdir(dn) if fn.lower().endswith(".mat")) if os.path.isdir(dn) else []
                mats_inv = sorted(set(exp_inv_mats) | set(obs_n)) if exp_inv_mats else obs_n
                side_res = {}
                side_ok = len(mats_inv) > 0
                for mf in mats_inv:
                    ir = check_dissurf_7field_invariance(os.path.join(dw, mf), os.path.join(dn, mf))
                    side_res[mf] = ir
                    if ir["pass"] is not True:
                        side_ok = False
                        basin_failures.append(f"dissurf_invariance[{side}:{mf}]: {ir['reason']}")
                if not mats_inv:
                    basin_failures.append(f"dissurf_invariance[{side}]: no .mat files in no_dissurf")
                inv[side] = {"pass": side_ok, "mat_files": side_res}
            inv["pass"] = inv["gpu"]["pass"] is True and inv["cpu"]["pass"] is True
        brec["dissurf_invariance"] = inv

        # Enforce Lock 2 + determinism + exact prefix completeness on any --cpu-repeat-basins records for this basin!
        exp_rep_modes = expected_prefix_by_basin.get(bname, [])
        if bname in rep_basins or exp_rep_modes:
            b_rep = rep_basins.get(bname)
            if type(b_rep) is not dict or not b_rep:
                basin_failures.append(
                    f"cpu_repeat: missing or malformed basin repeat record (expected modes={exp_rep_modes!r})"
                )
            else:
                got_modes = sorted(b_rep.keys())
                if exp_rep_modes and got_modes != exp_rep_modes:
                    basin_failures.append(
                        f"cpu_repeat: basin repeat modes {got_modes!r} != required prefix {exp_rep_modes!r}"
                    )
                extra_rmodes = [m for m in got_modes if m not in binfo["modes"]]
                if extra_rmodes:
                    basin_failures.append(f"cpu_repeat: unexpected mode(s): {extra_rmodes}")
                for rmode, rrec in sorted(b_rep.items()):
                    for rerr in _validate_cpu_repeat_record(rrec):
                        basin_failures.append(f"cpu_repeat[{rmode}]: {rerr}")

        if basin_failures:
            bv = "FAIL"
            n_fail += 1
        elif basin_any_tol or basin_bit_diffs > 0:
            bv = "PASS (in Toleranz)"
            n_toleranz += 1
        else:
            bv = "PASS (bitgleich)"
            n_bitgleich += 1
        brec["verdict"] = bv
        brec["failures"] = basin_failures

    # Optional diagnostic pristine serial SWAN run when any basin has > 0 bit diffs vs --nightly-exe
    if args.serial_exe and differing_for_serial:
        serial_exe = os.path.abspath(args.serial_exe)
        if not os.access(serial_exe, os.X_OK):
            raise CompareError(f"--serial-exe is not executable: {serial_exe}")
        submasks = slice_cpu_masks(args.cpus, 1)
        ser_root = _ensure_safe_output_subpath(
            out_real, pkg_real, os.path.join(out_dir, "raw_serial_diag"), "raw_serial_diag", is_dir=True, create=True
        )
        diag_out = {}
        try:
            for binfo, mode, deck_path, mats in differing_for_serial:
                rem = seconds_until(cpu_deadline)
                if rem is not None and rem <= DEADLINE_RESERVE_S + 20.0:
                    break
                bname = binfo["basin"]
                sr = _run_one_cpu_job(
                    serial_exe, binfo, mode, deck_path, submasks[0], 1,
                    out_dir, ser_root, args.cpu_timeout_s, cpu_deadline, "serdiag",
                    out_real=out_real, pkg_real=pkg_real,
                )
                mc_gpu = {}
                mc_cpu = {}
                for mf in mats:
                    ps = os.path.join(ser_root, bname, mode, mf)
                    pg = os.path.join(raw_gpu_root, bname, mode, mf)
                    pc = os.path.join(raw_cpu_root, bname, mode, mf)
                    if os.path.isfile(ps) and os.path.isfile(pg):
                        mc_gpu[mf] = compare_mat_bit_exact(pg, ps)
                    if os.path.isfile(ps) and os.path.isfile(pc):
                        mc_cpu[mf] = compare_mat_bit_exact(pc, ps)
                diag_out.setdefault(bname, {})[mode] = {
                    "rc": sr["rc"],
                    "wall_s": sr["wall_s"],
                    "unexpected_mat_files": sr.get("unexpected_mat_files"),
                    "gpu_vs_serial": mc_gpu,
                    "nightly_vs_serial": mc_cpu,
                }
        finally:
            if os.path.lexists(ser_root):
                shutil.rmtree(ser_root)
        report["serial_diagnostic"] = diag_out

    known_basins = {b["basin"] for b in basins}
    for rbname in sorted(rep_basins):
        if rbname not in known_basins:
            global_repeat_failures.append(f"cpu_repeat references unknown basin {rbname!r}")

    overall = (
        "FAIL" if (n_fail > 0 or phase_summary_failures or global_repeat_failures)
        else ("PASS (bitgleich)" if n_toleranz == 0 else "PASS (in Toleranz)")
    )
    report["summary"].update({
        "overall_verdict": overall,
        "total_basins": len(basins),
        "pass_bitgleich": n_bitgleich,
        "pass_in_toleranz": n_toleranz,
        "fail": n_fail,
        "phase_summary_errors": phase_summary_failures,
        "cpu_repeat_errors": global_repeat_failures,
    })
    save_report_atomic(out_dir, report, out_real=out_real, pkg_real=pkg_real)
    summary_path = os.path.join(out_dir, "summary.md")
    _ensure_safe_output_subpath(out_real, pkg_real, summary_path, "summary.md", is_dir=False, create=False)
    write_summary_md(summary_path, report)
    return 0 if (n_fail == 0 and not phase_summary_failures and not global_repeat_failures) else 1


def _summarize_basin_ssurf_wet_neg(brec):
    """Aggregate Ssurf negative-wet counts (gpu, cpu, unmatched) and min values across a basin's modes/MATs."""
    if type(brec) is not dict:
        return None
    modes = brec.get("modes")
    if type(modes) is not dict:
        return None
    found = False
    wn_g = 0
    wn_c = 0
    wn_u = 0
    min_g = None
    min_c = None
    for mres in modes.values():
        if type(mres) is not dict:
            continue
        m_mats = mres.get("mat_results")
        if type(m_mats) is not dict:
            continue
        for ev_r in m_mats.values():
            if type(ev_r) is not dict:
                continue
            fields = ev_r.get("fields")
            if type(fields) is not dict:
                continue
            for fres in fields.values():
                if type(fres) is not dict or fres.get("canonical") != "Ssurf":
                    continue
                g_val = fres.get("wet_neg")
                if type(g_val) is not int:
                    g_val = fres.get("wet_neg_lt_m1e6_cells")
                c_val = fres.get("wet_neg_cpu")
                u_val = fres.get("wet_neg_unmatched")
                if type(g_val) is int and type(c_val) is int and type(u_val) is int:
                    found = True
                    wn_g += g_val
                    wn_c += c_val
                    wn_u += u_val
                mg = fres.get("min_wet_raw")
                if ev.is_exact_num(mg):
                    fg = float(mg)
                    if min_g is None or fg < min_g:
                        min_g = fg
                mc = fres.get("min_wet_raw_cpu")
                if ev.is_exact_num(mc):
                    fc = float(mc)
                    if min_c is None or fc < min_c:
                        min_c = fc
    if not found:
        return None
    return {
        "wet_neg": wn_g,
        "wet_neg_cpu": wn_c,
        "wet_neg_unmatched": wn_u,
        "min_wet_raw": min_g,
        "min_wet_raw_cpu": min_c,
    }


def write_summary_md(path, report):
    sm = report.get("summary", {})
    lines = [
        "# 27-Basin 1-Hour GPU vs CPU Comparison Summary",
        "",
        f"- **Updated (UTC):** `{report.get('updated_utc', '')}`",
        f"- **Overall Verdict:** **{sm.get('overall_verdict', 'UNKNOWN')}**",
        f"- **Counts:** `{sm.get('pass_bitgleich', 0)}` bitgleich · "
        f"`{sm.get('pass_in_toleranz', 0)}` in Toleranz · `{sm.get('fail', 0)}` FAIL "
        f"(total `{sm.get('total_basins', 0)}`)",
        "",
        "| Basin | Verdict | Modes (bit_diffs) | DISSURF 7-field 0-bit | Ssurf wet_neg (gpu/cpu/unmatched) | GPU wall (s) | CPU wall (s) | Peak VRAM (MiB) |",
        "|---|---|---|---|---|---:|---:|---:|",
    ]
    ssurf_neg_rows = []
    for bname, brec in sorted(report.get("basins", {}).items()):
        verdict = brec.get("verdict", "UNKNOWN")
        mode_parts = []
        for m, mres in sorted(brec.get("modes", {}).items()):
            bd = mres.get("total_bit_diffs")
            mode_parts.append(f"{m}:{mres.get('verdict', '?')}({bd})")
        inv = brec.get("dissurf_invariance", {})
        inv_str = "N/A" if not inv.get("applicable") else ("PASS" if inv.get("pass") is True else "FAIL")
        ss_neg = _summarize_basin_ssurf_wet_neg(brec)
        ss_neg_str = "-" if ss_neg is None else f"{ss_neg['wet_neg']}/{ss_neg['wet_neg_cpu']}/{ss_neg['wet_neg_unmatched']}"
        if ss_neg is not None and (ss_neg["wet_neg"] > 0 or ss_neg["wet_neg_cpu"] > 0 or ss_neg["wet_neg_unmatched"] > 0):
            ssurf_neg_rows.append((bname, ss_neg))
        g_wall = sum(v.get("wall_s", 0.0) for v in brec.get("gpu", {}).values() if ev.is_exact_num(v.get("wall_s")))
        c_wall = sum(v.get("wall_s", 0.0) for v in brec.get("cpu", {}).values() if ev.is_exact_num(v.get("wall_s")))
        vrams = [v.get("peak_vram_mib") for v in brec.get("gpu", {}).values() if ev.is_exact_num(v.get("peak_vram_mib"))]
        vram_str = f"{max(vrams):.0f}" if vrams else "-"
        lines.append(
            f"| `{bname}` | {verdict} | {', '.join(mode_parts)} | {inv_str} | {ss_neg_str} | {g_wall:.2f} | {c_wall:.2f} | {vram_str} |"
        )

    if ssurf_neg_rows:
        lines += ["", "## Ssurf Negative Wet Cells (< -1e-6)", ""]
        for bn, sn in ssurf_neg_rows:
            mg_s = f"{sn['min_wet_raw']:.6g}" if sn["min_wet_raw"] is not None else "None"
            mc_s = f"{sn['min_wet_raw_cpu']:.6g}" if sn["min_wet_raw_cpu"] is not None else "None"
            lines.append(
                f"- `{bn}`: `wet_neg={sn['wet_neg']} wet_neg_cpu={sn['wet_neg_cpu']} "
                f"wet_neg_unmatched={sn['wet_neg_unmatched']}` "
                f"(min_gpu=`{mg_s}`, min_cpu=`{mc_s}`)"
            )

    rep = report.get("cpu_repeat", {})
    if rep:
        lines += ["", "## CPU Determinism Repeat (`--cpu-repeat-basins`)", ""]
        if type(rep) is not dict:
            lines.append(f"- Malformed cpu_repeat block: `{type(rep).__name__}`")
        elif rep.get("ran") is True:
            rb = rep.get("basins")
            if type(rb) is dict:
                for bn, mdict in sorted(rb.items()):
                    if type(mdict) is not dict:
                        lines.append(f"- `{bn}`: malformed repeat entry")
                        continue
                    for m, mr in sorted(mdict.items()):
                        if type(mr) is not dict:
                            lines.append(f"- `{bn}` / `{m}`: malformed mode repeat entry")
                            continue
                        lines.append(
                            f"- `{bn}` / `{m}`: deterministic_0bit=`{mr.get('deterministic_0bit')}` "
                            f"phase_ok=`{mr.get('phase_ok')}` unexpected_mat=`{mr.get('unexpected_mat_files')}` "
                            f"(wall `{mr.get('wall_s')}s`)"
                        )
            else:
                lines.append(f"- Malformed cpu_repeat.basins: `{type(rb).__name__}`")
            if rep.get("stopped_reason"):
                lines.append(f"- Partial stop: {rep['stopped_reason']}")
        else:
            lines.append(f"- Skipped: {rep.get('reason', 'unknown')}")

    fails = [(bn, br.get("failures", [])) for bn, br in sorted(report.get("basins", {}).items()) if br.get("failures")]
    ps_errs = sm.get("phase_summary_errors") or []
    rep_errs = sm.get("cpu_repeat_errors") or []
    if fails or ps_errs or rep_errs:
        lines += ["", "## Failures", ""]
        for bn, flist in fails:
            for fmsg in flist:
                lines.append(f"- `{bn}`: {fmsg}")
        for pmsg in ps_errs:
            lines.append(f"- `phase_summary`: {pmsg}")
        for rmsg in rep_errs:
            lines.append(f"- `cpu_repeat`: {rmsg}")

    content = "\n".join(lines) + "\n"
    if os.path.islink(path):
        raise CompareError(f"summary.md must not be a symlink: {path!r}")
    parent = os.path.dirname(os.path.abspath(path))
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=parent,
            prefix="." + os.path.basename(path) + ".",
            suffix=".tmp",
            delete=False,
        ) as f:
            tmp_path = f.name
            os.fchmod(f.fileno(), 0o644)
            f.write(content)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
        tmp_path = None
    finally:
        if tmp_path is not None and os.path.lexists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


# ==============================================================================
# Embedded Fast Synthetic Selftest (--selftest, < 1 s, ZERO SWAN / ZERO GPU!)
# ==============================================================================
def _make_sample_fields(n=2000, hs_override=None, rtp_override=None, tm01_override=None,
                        dir_override=None, dspr_override=None, qb_override=None,
                        ssurf_override=None, dep_override=None, include_ssurf=True):
    """Build deterministic 2-D float32 fields (50 x 40 = 2000 cells, 100 dry + 1900 wet)."""
    nrow, ncol = 50, 40
    assert nrow * ncol == n
    nan = float("nan")
    dep = [(-1.0 if i < 50 else (-999.0 if i < 100 else 5.0 + 0.01 * i)) for i in range(n)]
    hs = [(nan if i < 100 else (0.02 if i < 120 else 1.5 + 0.0005 * i)) for i in range(n)]
    rtp = [(nan if i < 100 else 8.0 + 0.001 * (i % 100)) for i in range(n)]
    tm01 = [(nan if i < 100 else 6.5 + 0.001 * (i % 100)) for i in range(n)]
    wdir = [(nan if i < 100 else (359.8 if i == 200 else 180.0 + 0.01 * (i % 50))) for i in range(n)]
    dspr = [(nan if i < 100 else 22.0 + 0.01 * (i % 50)) for i in range(n)]
    qb = [(nan if i < 100 else (0.12 if i % 10 == 0 else 0.01)) for i in range(n)]
    ssurf = [(-999.0 if i < 50 else (nan if i < 100 else 0.25 + 0.0001 * i)) for i in range(n)]

    for arr, ov in (
        (dep, dep_override), (hs, hs_override), (rtp, rtp_override), (tm01, tm01_override),
        (wdir, dir_override), (dspr, dspr_override), (qb, qb_override), (ssurf, ssurf_override),
    ):
        if ov:
            for k, v in ov.items():
                arr[k] = v

    out = [
        ("Depth", nrow, ncol, dep),
        ("Hsig", nrow, ncol, hs),
        ("RTpeak", nrow, ncol, rtp),
        ("Tm01", nrow, ncol, tm01),
        ("Dir", nrow, ncol, wdir),
        ("Dspr", nrow, ncol, dspr),
        ("Qb", nrow, ncol, qb),
    ]
    if include_ssurf:
        out.append(("Ssurf", nrow, ncol, ssurf))
    return out


def _clean_diag(expect_gpu=False):
    return {
        "norm_end": True,
        "print_present": True,
        "errfile_present": False,
        "errfile_lines": [],
        "accuracy_pct": 99.10,
        "accuracy_history_len": 3,
        "boundary_values_ignored_count": 0,
        "solver_removed_count": 0,
        "solver_removed_coords": [],
        "admitted": True if expect_gpu else None,
        "backend": "cuda" if expect_gpu else None,
        "swg_solve_count": 1 if expect_gpu else 0,
        "print_solve_count": 1 if expect_gpu else 0,
        "witness_errors": [],
        "mat_files": ["child.mat"],
    }


def nextafter_f32(x, steps=1):
    """Advance finite non-negative float32 value by `steps` IEEE-754 float32 ULPs."""
    u = struct.unpack("<I", struct.pack("<f", float(x)))[0]
    return struct.unpack("<f", struct.pack("<I", (u + steps) & 0xFFFFFFFF))[0]


def make_real_swg_jsonl(dispatches=None):
    """Build an authentic swg_run.jsonl matching src/abi/abi.cpp:277-320 (type='run' header + dispatches)."""
    hdr = {"type": "run", "record_version": 1, "libswg": "selftest", "preset": "val", "fp_profile": "strict", "abi": 1}
    if dispatches is None:
        dispatches = [
            {"type": "dispatch", "n": 1, "backend": "cuda", "fallback": "none", "advance_status": 0,
             "gpu_admitted": True, "restored": False, "error": None}
        ]
    return "\n".join(ev.dumps_strict(r, indent=None).strip() for r in ([hdr] + list(dispatches))) + "\n"


def run_selftest():
    t0 = time.perf_counter()
    tol = deep_merge_tolerances(DEFAULT_TOLERANCES, None)
    checks = []

    def assert_ok(name, cond, detail=""):
        if not cond:
            raise AssertionError(f"selftest FAILED [{name}]: {detail}")
        checks.append(name)

    with tempfile.TemporaryDirectory(prefix="swg_cmp27_self_") as td:
        p_ref = os.path.join(td, "ref.mat")
        p_hdr = os.path.join(td, "gpu_hdrdiff.mat")
        write_mat5(p_ref, _make_sample_fields(), header_text="MATLAB 5.0 MAT-file, Created: 2026-12-08 01:00:00")
        write_mat5(p_hdr, _make_sample_fields(), header_text="MATLAB 5.0 MAT-file, Created: 2026-12-09 05:31:12")

        # (a) 128B MAT-5 header diff with 0 float bit diffs -> PASS (bitgleich)
        r_a = evaluate_mat_pair(p_hdr, p_ref, _clean_diag(True), _clean_diag(False), tol, required_fields=ALL_KNOWN_FIELDS)
        assert_ok("a_header_diff_bitgleich", r_a["verdict"] == "PASS (bitgleich)" and r_a["total_bit_diffs"] == 0, str(r_a))

        # (b) 1-ULP float32 tamper -> bit_diffs > 0 caught -> PASS (in Toleranz)
        one_ulp = nextafter_f32(1.5 + 0.0005 * 200, 1)
        p_1ulp = os.path.join(td, "gpu_1ulp.mat")
        write_mat5(p_1ulp, _make_sample_fields(hs_override={200: one_ulp}))
        r_b = evaluate_mat_pair(p_1ulp, p_ref, _clean_diag(True), _clean_diag(False), tol, required_fields=ALL_KNOWN_FIELDS)
        assert_ok(
            "b_1ulp_caught",
            r_b["verdict"] == "PASS (in Toleranz)" and r_b["total_bit_diffs"] == 1 and r_b["fields"]["Hsig"]["bit_diffs"] == 1,
            str(r_b),
        )

        # (c) Circular Dir wrap
        p_dir_ok = os.path.join(td, "gpu_dir_ok.mat")
        write_mat5(p_dir_ok, _make_sample_fields(dir_override={200: 0.1}))
        r_c1 = evaluate_mat_pair(p_dir_ok, p_ref, _clean_diag(True), _clean_diag(False), tol, required_fields=ALL_KNOWN_FIELDS)
        assert_ok("c1_dir_wrap_pass", r_c1["verdict"] == "PASS (in Toleranz)" and r_c1["fields"]["Dir"]["pass"] is True, str(r_c1))

        p_dir_bad = os.path.join(td, "gpu_dir_bad.mat")
        write_mat5(p_dir_bad, _make_sample_fields(dir_override={200: 2.8}))
        r_c2 = evaluate_mat_pair(p_dir_bad, p_ref, _clean_diag(True), _clean_diag(False), tol, required_fields=ALL_KNOWN_FIELDS)
        assert_ok("c2_dir_cap_fail", r_c2["verdict"] == "FAIL" and r_c2["fields"]["Dir"]["pass"] is False, str(r_c2))

        # (d) E05 RTpeak filter
        p_e05_ok = os.path.join(td, "gpu_e05_ok.mat")
        write_mat5(p_e05_ok, _make_sample_fields(rtp_override={105: 25.0}))
        r_d1 = evaluate_mat_pair(p_e05_ok, p_ref, _clean_diag(True), _clean_diag(False), tol, required_fields=ALL_KNOWN_FIELDS)
        assert_ok("d1_e05_low_hs_filtered", r_d1["verdict"] == "PASS (in Toleranz)" and r_d1["fields"]["RTpeak"]["pass"] is True, str(r_d1))

        p_e05_bad = os.path.join(td, "gpu_e05_bad.mat")
        write_mat5(p_e05_bad, _make_sample_fields(rtp_override={200: 15.0}, tm01_override={200: 9.0}))
        r_d2 = evaluate_mat_pair(p_e05_bad, p_ref, _clean_diag(True), _clean_diag(False), tol, required_fields=ALL_KNOWN_FIELDS)
        assert_ok("d2_e05_high_hs_fails", r_d2["verdict"] == "FAIL" and r_d2["fields"]["RTpeak"]["pass"] is False, str(r_d2))

        # (e) Dry-mask diff -> FAIL
        p_dry_bad = os.path.join(td, "gpu_dry_bad.mat")
        write_mat5(p_dry_bad, _make_sample_fields(dep_override={5: 2.0}, hs_override={5: 0.5}))
        r_e = evaluate_mat_pair(p_dry_bad, p_ref, _clean_diag(True), _clean_diag(False), tol, required_fields=ALL_KNOWN_FIELDS)
        assert_ok("e_dry_mask_diff_fail", r_e["verdict"] == "FAIL" and r_e["masks"]["stat"]["dry_diff_cells"] == 1, str(r_e))

        # (f) L0505 DISSURF wet < -1e-6: bit-identical to CPU -> PASS; unmatched / 1-ULP diff -> FAIL; dry -999/NaN -> PASS
        p_ss_bad = os.path.join(td, "gpu_ssurf_neg.mat")
        write_mat5(p_ss_bad, _make_sample_fields(ssurf_override={200: -2.0e-6}))
        r_f = evaluate_mat_pair(p_ss_bad, p_ref, _clean_diag(True), _clean_diag(False), tol, required_fields=ALL_KNOWN_FIELDS)
        assert_ok(
            "f_ssurf_wet_neg_fail",
            r_f["verdict"] == "FAIL"
            and r_f["fields"]["Ssurf"]["wet_neg_lt_m1e6_cells"] == 1
            and r_f["fields"]["Ssurf"]["wet_neg"] == 1
            and r_f["fields"]["Ssurf"]["wet_neg_cpu"] == 0
            and r_f["fields"]["Ssurf"]["wet_neg_unmatched"] == 1,
            str(r_f),
        )
        med_ov = {200: -2.0e-6, 201: -5.5e-6, 202: -1.2e-5, 203: -4.7e-5, 204: -1.42e-4, 205: -3.1e-4}
        p_ss_med = os.path.join(td, "ssurf_med_neg6.mat")
        write_mat5(p_ss_med, _make_sample_fields(ssurf_override=med_ov))
        r_f_ok = evaluate_mat_pair(p_ss_med, p_ss_med, _clean_diag(True), _clean_diag(False), tol, required_fields=ALL_KNOWN_FIELDS)
        assert_ok(
            "f2_ssurf_wet_neg_bit_identical_pass",
            r_f_ok["verdict"] == "PASS (bitgleich)"
            and r_f_ok["fields"]["Ssurf"]["wet_neg"] == 6
            and r_f_ok["fields"]["Ssurf"]["wet_neg_cpu"] == 6
            and r_f_ok["fields"]["Ssurf"]["wet_neg_unmatched"] == 0,
            str(r_f_ok),
        )
        med_1ulp = dict(med_ov)
        med_1ulp[200] = nextafter_f32(-2.0e-6, 1)
        p_ss_1ulp = os.path.join(td, "ssurf_med_1ulp.mat")
        write_mat5(p_ss_1ulp, _make_sample_fields(ssurf_override=med_1ulp))
        r_f_1u = evaluate_mat_pair(p_ss_1ulp, p_ss_med, _clean_diag(True), _clean_diag(False), tol, required_fields=ALL_KNOWN_FIELDS)
        assert_ok(
            "f3_ssurf_wet_neg_1ulp_fail",
            r_f_1u["verdict"] == "FAIL"
            and r_f_1u["fields"]["Ssurf"]["wet_neg"] == 6
            and r_f_1u["fields"]["Ssurf"]["wet_neg_cpu"] == 6
            and r_f_1u["fields"]["Ssurf"]["wet_neg_unmatched"] == 1,
            str(r_f_1u),
        )
        # Non-Ssurf nonnegative fields (Hsig, Tm01, Qb) fail closed on wet < 0 (both vs 0.0 and bit-equal)
        p_hs_c0 = os.path.join(td, "hs_c0.mat")
        p_hs_gn = os.path.join(td, "hs_gn.mat")
        write_mat5(p_hs_c0, _make_sample_fields(hs_override={250: 0.0}))
        write_mat5(p_hs_gn, _make_sample_fields(hs_override={250: -2.0e-6}))
        r_hs_tol = evaluate_mat_pair(p_hs_gn, p_hs_c0, _clean_diag(True), _clean_diag(False), tol, required_fields=ALL_KNOWN_FIELDS)
        r_hs_eq = evaluate_mat_pair(p_hs_gn, p_hs_gn, _clean_diag(True), _clean_diag(False), tol, required_fields=ALL_KNOWN_FIELDS)
        assert_ok(
            "f4_non_ssurf_wet_neg_fail",
            r_hs_tol["verdict"] == "FAIL"
            and r_hs_tol["fields"]["Hsig"]["wet_neg"] == 1
            and r_hs_eq["verdict"] == "FAIL"
            and r_hs_eq["fields"]["Hsig"]["wet_neg"] == 1,
            str((r_hs_tol["verdict"], r_hs_eq["verdict"])),
        )
        # Duplicate canonical key ('ssurf' + 'Ssurf') and transposed field shape (40x50 vs 50x40) fail closed
        clean_ss = [e[3] for e in _make_sample_fields() if e[0] == "Ssurf"][0]
        p_dup = os.path.join(td, "dup_ssurf.mat")
        write_mat5(p_dup, _make_sample_fields() + [("ssurf", 50, 40, clean_ss)])
        r_dup = evaluate_mat_pair(p_dup, p_dup, _clean_diag(True), _clean_diag(False), tol, required_fields=ALL_KNOWN_FIELDS)
        p_tr = os.path.join(td, "tr_ssurf.mat")
        write_mat5(
            p_tr,
            [(nm, 40, 50, vals) if nm == "Ssurf" else (nm, nr, nc, vals) for (nm, nr, nc, vals) in _make_sample_fields()],
        )
        r_tr = evaluate_mat_pair(p_tr, p_tr, _clean_diag(True), _clean_diag(False), tol, required_fields=ALL_KNOWN_FIELDS)
        assert_ok(
            "f5_dup_canon_and_transposed_shape_fail",
            r_dup["verdict"] == "FAIL" and r_tr["verdict"] == "FAIL",
            str((r_dup["failures"], r_tr["failures"])),
        )

        # (g) 0-bit DISSURF invariance check PASS & 1-ULP tamper KILL
        p_nodis = os.path.join(td, "nodis.mat")
        write_mat5(p_nodis, _make_sample_fields(include_ssurf=False))
        inv_ok = check_dissurf_7field_invariance(p_ref, p_nodis)
        assert_ok("g1_dissurf_inv_pass", inv_ok["pass"] is True and inv_ok["total_bit_diffs"] == 0, str(inv_ok))

        p_nodis_tamper = os.path.join(td, "nodis_tamper.mat")
        write_mat5(p_nodis_tamper, _make_sample_fields(hs_override={200: one_ulp}, include_ssurf=False))
        inv_bad = check_dissurf_7field_invariance(p_ref, p_nodis_tamper)
        assert_ok("g2_dissurf_inv_1ulp_kill", inv_bad["pass"] is False and inv_bad["total_bit_diffs"] == 1, str(inv_bad))

        # (h) Real swg_run.jsonl type="run" header + dual PRINT witness validation (B1)
        wdir = os.path.join(td, "witness_ok")
        os.makedirs(wdir)
        with open(os.path.join(wdir, "swg_run.jsonl"), "w", encoding="utf-8") as f:
            f.write(make_real_swg_jsonl())
        with open(os.path.join(wdir, "PRINT"), "w", encoding="utf-8") as f:
            f.write(" SWG: solve backend=cuda reason=ok\n accuracy OK in  99.50 % of wet grid points ( 98.00 % required)\n")
        with open(os.path.join(wdir, "norm_end"), "w", encoding="utf-8") as f:
            f.write("")
        wd = parse_run_diagnostics(wdir, expect_gpu=True)
        assert_ok("h0_real_swg_jsonl_dual_witness", wd["admitted"] is True and wd["backend"] == "cuda" and wd["swg_solve_count"] == 1, str(wd))

        # (i) CPU sub-mask slicing, private 0700 TMPDIR cleanup, raw_gpu byte cap, strict PG deadline reserve
        masks1 = slice_cpu_masks("14,15,30,31", 1)
        masks2 = slice_cpu_masks("14,15,30,31", 2)
        assert_ok("h1_cpu_submasks", masks1 == ["14", "15", "30", "31"] and masks2 == ["14,15", "30,31"], str((masks1, masks2)))

        fake_basin = os.path.join(td, "b1")
        os.makedirs(fake_basin)
        deck_p = os.path.join(fake_basin, "child_no_dissurf.swn")
        with open(deck_p, "w", encoding="ascii") as f:
            f.write("BLOCK 'COMPGRID' NOHEAD 'child.mat' LAYOUT 3 DEPTH HSIGN RTP TM01 DIR DSPR QB\n")
        fake_exe = os.path.join(td, "fake_swan.sh")
        with open(fake_exe, "w", encoding="ascii") as f:
            f.write(
                "#!/bin/sh\n"
                "perm=$(stat -c '%a' \"$TMPDIR\")\n"
                "[ \"$perm\" = '700' ] || exit 42\n"
                "echo ' accuracy OK in  99.50 % of wet grid points ( 98.00 % required)' > PRINT\n"
                "touch norm_end\n"
            )
        os.chmod(fake_exe, 0o755)
        out_t = os.path.join(td, "out_t")
        os.makedirs(out_t)
        res_cpu = _run_one_cpu_job(
            fake_exe, {"basin": "b1", "dir": fake_basin, "expected_mats": {"no_dissurf": ["child.mat"]}},
            "no_dissurf", deck_p, "0", 1, out_t, os.path.join(out_t, "raw_cpu"), 10, None, "self",
        )
        mpi_left = os.listdir(os.path.join(out_t, "_mpi_tmp")) if os.path.isdir(os.path.join(out_t, "_mpi_tmp")) else []
        work_left = os.listdir(os.path.join(out_t, "_work")) if os.path.isdir(os.path.join(out_t, "_work")) else []
        assert_ok("h2_private_0700_tmpdir_cleanup", res_cpu["rc"] == 0 and not mpi_left and not work_left, str((res_cpu, mpi_left, work_left)))

        # Transactional raw_gpu byte cap enforcement including hidden dotfiles (leaves ZERO untracked retained bytes!)
        cap_wd = os.path.join(td, "cap_wd")
        os.makedirs(cap_wd)
        with open(os.path.join(cap_wd, "child.mat"), "wb") as f:
            f.write(b"\x00" * 512)
        cap_root = os.path.join(td, "raw_gpu_cap")
        cap_hit = False
        try:
            commit_outputs_transactional(cap_wd, ["child.mat"], cap_root, "b1", "no_dissurf", cap_bytes=256)
        except CompareError:
            cap_hit = True
        _fm, leftover_bytes = scan_dir_disk_usage(cap_root)
        assert_ok("h3_raw_gpu_cap_transactional", cap_hit is True and leftover_bytes == 0, str((cap_hit, leftover_bytes)))

        # Hidden dotfile byte accounting + expired-deadline idle lock refusal + override floor
        with open(os.path.join(cap_root, ".hidden_blob"), "wb") as f:
            f.write(b"\x00" * 300)
        _fm_h, hid_bytes = scan_dir_disk_usage(cap_root)
        assert_ok("h3b_hidden_dotfile_counted", hid_bytes == 300, str(hid_bytes))

        lk_expired = False
        try:
            with FileFlock(os.path.join(td, "exp.lock"), deadline_dt=utc_now() - datetime.timedelta(seconds=1)):
                pass
        except CompareError:
            lk_expired = True
        assert_ok("h3c_expired_deadline_lock_refused", lk_expired is True, str(lk_expired))

        floor_blocked = False
        try:
            deep_merge_tolerances(DEFAULT_TOLERANCES, {"required_fields": {"no_dissurf": ["Hsig"]}})
        except CompareError:
            floor_blocked = True
        assert_ok("h3d_override_floor_enforced", floor_blocked is True, str(floor_blocked))

        relax_blocked = False
        try:
            deep_merge_tolerances(DEFAULT_TOLERANCES, {"preconditions": {"accuracy_min_pct": 97.0}})
        except CompareError:
            relax_blocked = True
        assert_ok("h3e_tighten_only_override_enforced", relax_blocked is True, str(relax_blocked))

        ulp_blocked = False
        try:
            deep_merge_tolerances(DEFAULT_TOLERANCES, {"Hsig": {"abs": math.nextafter(0.002, math.inf)}})
        except CompareError:
            ulp_blocked = True
        assert_ok("h3f_1ulp_relaxation_rejected", ulp_blocked is True, str(ulp_blocked))

        sel_blocked = False
        try:
            deep_merge_tolerances(DEFAULT_TOLERANCES, {"energy_mask": {"threshold_m": 0.0008}})
        except CompareError:
            sel_blocked = True
        assert_ok("h3g_mask_selector_immutable", sel_blocked is True, str(sel_blocked))

        # SWAN inline $ ... $ comment lexing (ocpcre.ftn:1692-1698)
        stripped_inline = _strip_swan_comments("WIND $ note $ 5.0 270\n$ note $ BLO 'COMPGRID' NOHEAD 'second.mat'\n")
        assert_ok(
            "h3h_swan_inline_dollar_comments",
            "5.0 270" in stripped_inline and "BLO 'COMPGRID' NOHEAD 'second.mat'" in stripped_inline,
            repr(stripped_inline),
        )

        # Double-Lock (Lock 1 strict BLO* + global .mat bijection; Lock 2 workdir .mat-substring census)
        dl_ok = True
        for bad_line in (
            "BLO 'COMPGRID' NOHEAD FNAME='second.mat' LAY 3 DEP HS RTP TM01 DIR DSPR QB\n",
            "BLO 'COMPGRID' NOHEAD 'second.mat.extra' LAY 3 DEP HS RTP TM01 DIR DSPR QB\n",
            "BLO 'COMPGRID' NOHEAD ' leading.mat' LAY 3 DEP HS RTP TM01 DIR DSPR QB\n",
            "BLO 'COMPGRID' NOHEAD 'second.mat ' LAY 3 DEP HS RTP TM01 DIR DSPR QB\n",
            "BLO 'COMPGRID' NOH 'child.mat' LAY 3 DEP HS RTP TM01 DIR DSPR QB\n",
            "BLO 'COMPGRID' HEA 'child.mat' LAY 3 DEP HS RTP TM01 DIR DSPR QB\n",
        ):
            dp = os.path.join(td, "bad_dl.swn")
            with open(dp, "w", encoding="ascii") as f:
                f.write(bad_line)
            try:
                parse_deck_mat_blocks(dp)
                dl_ok = False
            except CompareError:
                pass
        lock2_wd = os.path.join(td, "lock2_wd")
        os.makedirs(lock2_wd)
        staged_p = os.path.join(lock2_wd, "staged.mat.in")
        with open(staged_p, "wb") as f:
            f.write(b"original staged input\n")
        staged_snap = snapshot_staged_mat_hashes(lock2_wd)
        with open(os.path.join(lock2_wd, "child.mat"), "wb") as f:
            f.write(b"x")
        unexp_clean = find_unexpected_mat_files(lock2_wd, ["child.mat"], staged_mat_hashes=staged_snap)
        # Atomic rename over staged.mat.in MUST break exemption (new inode + new content)!
        tmp_rep = os.path.join(lock2_wd, "output.tmp")
        with open(tmp_rep, "wb") as f:
            f.write(b"replaced mat payload\n")
        os.replace(tmp_rep, staged_p)
        with open(os.path.join(lock2_wd, "extra.mat.out"), "wb") as f:
            f.write(b"x")
        dir_tgt = os.path.join(td, "lock2_dir_tgt")
        os.makedirs(dir_tgt)
        os.symlink(dir_tgt, os.path.join(lock2_wd, "dirlink.mat.out"))
        unexp_dirty = find_unexpected_mat_files(lock2_wd, ["child.mat"], staged_mat_hashes=staged_snap)
        assert_ok(
            "h3i_double_lock_mat_guards",
            dl_ok is True
            and unexp_clean == []
            and unexp_dirty == ["dirlink.mat.out", "extra.mat.out", "staged.mat.in"],
            str((dl_ok, unexp_clean, unexp_dirty)),
        )

        # Strict deadline reserve: stops BEFORE absolute deadline_dt!
        pg_wd = os.path.join(td, "pg_wd")
        os.makedirs(pg_wd)
        dl = utc_now() + datetime.timedelta(seconds=0.5)
        pg_res = run_process_with_pg_cutoff(
            [sys.executable, "-c", "import time; time.sleep(30)"],
            cwd=pg_wd,
            env=dict(os.environ, LC_ALL="C"),
            timeout_s=10.0,
            deadline_dt=dl,
            grace_s=0.1,
            reserve_s=0.3,
        )
        finished_before_dl = utc_now() < dl
        assert_ok(
            "h4_pg_deadline_before_cutoff",
            pg_res["timed_out"] is True and pg_res["deadline_hit"] is True and finished_before_dl,
            str((pg_res, finished_before_dl)),
        )

    elapsed = round(time.perf_counter() - t0, 3)
    print(f"[compare_27basins_1h --selftest] PASS {len(checks)}/{len(checks)} checks in {elapsed:.3f}s")
    return 0


# ==============================================================================
# CLI Entry Point
# ==============================================================================
def build_arg_parser():
    ap = argparse.ArgumentParser(description="27-basin 1-hour GPU-vs-CPU SWAN comparison harness")
    ap.add_argument("--pkg", help="Unpacked package directory or .tar.gz archive")
    ap.add_argument("--swangpu", help="Path to GPU SWAN executable (e.g. val/host/swangpu)")
    ap.add_argument("--nightly-exe", help="Path to nightly CPU SWAN executable")
    ap.add_argument("--out", help="Output directory for report.json, summary.md, raw_gpu/, raw_cpu/")
    ap.add_argument("--serial-exe", help="Optional pristine serial SWAN executable for >0-bit-diff diagnostics")
    ap.add_argument("--phase", choices=("all", "gpu", "cpu", "score"), default="all")
    ap.add_argument("--cpus", default="14,15,30,31", help="CPU list for CPU phase (default: 14,15,30,31)")
    ap.add_argument("--nightly-threads", type=int, default=1, help="Threads per CPU SWAN worker (default: 1)")
    ap.add_argument("--gpu-lock", default="/tmp/swan_gpu.lock", help="Shared GPU flock file")
    ap.add_argument("--gpu-deadline-utc", help="Hard UTC ISO8601 deadline for GPU phase")
    ap.add_argument("--cpu-deadline-utc", help="Hard UTC ISO8601 deadline for CPU phase")
    ap.add_argument("--gpu-timeout-s", type=int, default=1080, help="Per-run/lock GPU timeout seconds (default: 1080)")
    ap.add_argument("--cpu-timeout-s", type=int, default=2700, help="Per-run CPU timeout seconds (default: 2700)")
    ap.add_argument("--admit-implemented", action="store_true", help="Pass SWG_ADMIT=implemented to GPU runs")
    ap.add_argument(
        "--raw-gpu-max-bytes",
        type=int,
        default=HARD_RAW_GPU_MAX_BYTES,
        help="Hard byte cap on raw_gpu/ (1..1073741824, default: 1 GiB)",
    )
    ap.add_argument("--cpu-repeat-basins", type=int, default=2, help="Number of CPU repeat basins if >=180s remain")
    ap.add_argument(
        "--tolerances", "--tolerances-json", dest="tolerances",
        help="Optional JSON file overriding GPU_TOLERANCES.md §2/§3 thresholds (inviolable floor enforced)",
    )
    ap.add_argument(
        "--allow-single-mode",
        action="store_true",
        help="Allow scoring basins with only with_dissurf or only no_dissurf (disables paired invariance requirement)",
    )
    ap.add_argument("--selftest", action="store_true", help="Run fast pure-stdlib synthetic selftest (<1s, zero SWAN/GPU)")
    return ap


def main(argv=None):
    ap = build_arg_parser()
    args = ap.parse_args(argv)
    if args.selftest:
        return run_selftest()

    if not args.pkg or not args.out:
        ap.error("--pkg and --out are required unless --selftest is given")
    if args.phase in ("all", "gpu") and not args.swangpu:
        ap.error("--swangpu is required for --phase all|gpu")
    if args.phase in ("all", "cpu") and not args.nightly_exe:
        ap.error("--nightly-exe is required for --phase all|cpu")
    if not (type(args.raw_gpu_max_bytes) is int and 1 <= args.raw_gpu_max_bytes <= HARD_RAW_GPU_MAX_BYTES):
        raise CompareError(
            f"--raw-gpu-max-bytes must be in [1, {HARD_RAW_GPU_MAX_BYTES}] (<= 1 GiB hard cap), got {args.raw_gpu_max_bytes!r}"
        )
    if type(args.cpu_repeat_basins) is not int or args.cpu_repeat_basins < 0:
        raise CompareError(f"--cpu-repeat-basins must be a non-negative integer, got {args.cpu_repeat_basins!r}")

    pkg_arg = os.path.abspath(args.pkg)
    out_dir = os.path.abspath(args.out)
    if os.path.islink(out_dir):
        raise CompareError(f"--out must not be a symlink: {out_dir!r}")
    _ensure_disjoint_paths(out_dir, pkg_arg, "--out", "--pkg")
    os.makedirs(out_dir, exist_ok=True)
    out_real = os.path.realpath(out_dir)
    out_dir = out_real
    pkg_real = os.path.realpath(pkg_arg)
    _ensure_disjoint_paths(out_real, pkg_real, "--out", "--pkg")

    # Refuse any pre-existing symlinks or escaping subtrees under --out BEFORE touching anything (Fix B4!)
    for dname in ("raw_gpu", "raw_cpu", "raw_cpu_repeat", "raw_serial_diag", "_work", "_mpi_tmp", "_gpu_stage", "_commit_tmp", "_pkg_tmp"):
        p = os.path.join(out_dir, dname)
        if os.path.lexists(p):
            _ensure_safe_output_subpath(out_real, pkg_real, p, f"out/{dname}", is_dir=True, create=False)
    for fname in ("report.json", "summary.md", "raw_gpu_sha256.json", "raw_cpu_sha256.json"):
        p = os.path.join(out_dir, fname)
        if os.path.lexists(p):
            _ensure_safe_output_subpath(out_real, pkg_real, p, f"out/{fname}", is_dir=False, create=False)

    tol_override = ev.load_strict(args.tolerances) if args.tolerances else None
    tol = deep_merge_tolerances(DEFAULT_TOLERANCES, tol_override)
    gpu_deadline = parse_iso8601_utc(args.gpu_deadline_utc)
    cpu_deadline = parse_iso8601_utc(args.cpu_deadline_utc)

    pkg_tmp = None
    try:
        if os.path.isdir(pkg_arg):
            pkg_root = pkg_arg
        elif os.path.isfile(pkg_arg):
            pkg_tmp = os.path.join(out_dir, "_pkg_tmp")
            _ensure_safe_output_subpath(out_real, pkg_real, pkg_tmp, "_pkg_tmp", is_dir=True, create=False)
            if os.path.lexists(pkg_tmp):
                shutil.rmtree(pkg_tmp)
            safe_extract_tar(pkg_arg, pkg_tmp)
            pkg_root = resolve_pkg_root(pkg_tmp)
        else:
            raise CompareError(f"--pkg path does not exist: {pkg_arg}")

        sha_check = verify_pkg_sha256sums(pkg_root)
        pkg_sha = compute_pkg_fingerprint(pkg_arg, pkg_root)
        basins = discover_basins(pkg_root)

        swangpu_sha = ev.sha256_file(args.swangpu) if (args.swangpu and os.path.isfile(args.swangpu)) else None
        nightly_sha = ev.sha256_file(args.nightly_exe) if (args.nightly_exe and os.path.isfile(args.nightly_exe)) else None
        serial_sha = ev.sha256_file(args.serial_exe) if (args.serial_exe and os.path.isfile(args.serial_exe)) else None

        identity = {
            "pkg_sha256": pkg_sha,
            "basins_modes": {b["basin"]: sorted(b["modes"]) for b in basins},
            "swangpu_sha256": swangpu_sha,
            "nightly_exe_sha256": nightly_sha,
            "admit_implemented": (args.admit_implemented is True) if args.phase in ("all", "gpu") else None,
        }
        meta = {
            "pkg": pkg_arg,
            "pkg_sha256": pkg_sha,
            "pkg_sha256sums": sha_check,
            "phase": args.phase,
            "basin_count": len(basins),
            "raw_gpu_max_bytes": args.raw_gpu_max_bytes,
            "tolerances": tol,
        }
        if args.phase in ("all", "gpu") or gpu_deadline is not None:
            meta["gpu_deadline_utc"] = utc_iso(gpu_deadline) if gpu_deadline else None
        if args.phase in ("all", "cpu") or cpu_deadline is not None:
            meta["cpu_deadline_utc"] = utc_iso(cpu_deadline) if cpu_deadline else None
        if args.phase in ("all", "gpu"):
            meta["admit_implemented"] = args.admit_implemented is True
        if swangpu_sha:
            meta["swangpu_exe"] = os.path.abspath(args.swangpu)
            meta["swangpu_sha256"] = swangpu_sha
        if nightly_sha:
            meta["nightly_exe"] = os.path.abspath(args.nightly_exe)
            meta["nightly_sha256"] = nightly_sha
        if serial_sha:
            meta["serial_exe"] = os.path.abspath(args.serial_exe)
            meta["serial_sha256"] = serial_sha

        report = load_or_init_report(out_dir, identity, meta, out_real=out_real, pkg_real=pkg_real)
        save_report_atomic(out_dir, report, out_real=out_real, pkg_real=pkg_real)

        rc = 0
        if args.phase in ("all", "gpu"):
            rc_g = run_gpu_phase(
                args, basins, report, out_dir, gpu_deadline, tol=tol, out_real=out_real, pkg_real=pkg_real
            )
            if args.phase == "gpu":
                return rc_g
        if args.phase in ("all", "cpu"):
            rc_c = run_cpu_phase(
                args, basins, report, out_dir, cpu_deadline, tol=tol, out_real=out_real, pkg_real=pkg_real
            )
            if args.phase == "cpu":
                return rc_c
        if args.phase in ("all", "score"):
            rc = run_score_phase(
                args, basins, report, out_dir, tol, cpu_deadline, out_real=out_real, pkg_real=pkg_real
            )
        return rc
    finally:
        if pkg_tmp is not None and os.path.lexists(pkg_tmp):
            shutil.rmtree(pkg_tmp)
        for dname in ("_work", "_mpi_tmp", "_gpu_stage", "_commit_tmp"):
            dp = os.path.join(out_dir, dname)
            if os.path.isdir(dp) and not os.path.islink(dp) and not os.listdir(dp):
                try:
                    os.rmdir(dp)
                except OSError:
                    pass


if __name__ == "__main__":
    try:
        sys.exit(main())
    except CompareError as exc:
        sys.stderr.write(f"[compare_27basins_1h] ERROR: {exc}\n")
        sys.exit(2)
