#!/usr/bin/env python3
"""Batched Tenerife PARENT island solves through swg-serve run_stage21 (lane stage21-serve-speed, D-S21-SPEED item 3).

Real archived operational parent hours canairy_real_pkg/2_p4_nesting_12x/parents/h01..h12 (291 x 195 spherical CCM,
36 x 31, GEN3 WESTHUYSEN, BREAKING, FRICTION JONSWAP, TRIADS, per-hour SET LEVEL, per-hour 0.05 deg wind FIELD,
BOUNDSPEC SIDE W/N/E/S CONSTANT FILE). The decks differ only in SET LEVEL, wind.dat and the four edge spectra.

  stage : (CPU) verify frozen package SHA256SUMS custody (before & after, including on error), serial bbd80445
          reference per hour (parent.mat, custody-bound cache), base capsule of h01 (swangpu_val capture,
          custody-bound cache) and per-hour COMPDA(JWX2/JWY2) wind fields (custody-bound cache).
  drive : (GPU lock) verify frozen package custody (before & after, including on error) and every staged derived
          artifact, run ONE swg-serve (release) load_stage21 + ONE run_stage21 of all manifest hours, then run
          standalone release CLI per hour in copy-only scratch dirs.
  score : zero-trust verifier: live package custody, pinned serial SHA-256, canonical kit paths & manifest hours,
          anti-alias / anti-symlink checks, recomputed input fingerprints & sidecar verification, MAT-5 bit-for-bit.
  --selftest : self-contained CPU-only custody/symlink/grammar/cache/score regression (zero GPU, read-only fixture).

Custody invariants (D-FIX-F1 / E58 + Pass-1/Pass-2 A4-A8):
- Strict allowlisted parent deck grammar (rejects paired/single '$'/'!' comments, ';'/'/' command chaining,
  '(', '&', '"', SWAN prefix abbreviations like SPECO/BLOC, unknown commands, unquoted output decoys,
  non-basename outputs, output escapes, and input/output collisions).
- Pre-try destination confinement & exclusive atomic O_CREAT|O_EXCL|O_NOFOLLOW + os.replace() writes BEFORE
  final post-custody checks (never overwrites pkg files on error, never follows hardlinks/symlinks).
- CLI-only package root & manifest pin policy (default prod root pinned to PROD_PKG_SUMS_SHA256 with conflicting
  pins refused; alternate roots require explicit --expect-sums-sha256; never falls back to kit.json).
- Zero-trust drive & score: live wlev/src derivation, global inode uniqueness + st_nlink == 1 across all hours &
  roles, live staged ref/base/wind sidecar verification, and recomputed live kit_fingerprint binding.
"""
import argparse
import copy
import hashlib
import json
import math
import os
import re
import secrets
import shutil
import stat
import struct
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gate_stage21_batch as g  # noqa: E402

QTY = [("DEPTH", "DEP", "Depth"), ("HSIGN", "HS", "Hsig"), ("RTP", "RTP", "RTpeak"), ("DIR", "DIR", "Dir"),
       ("DSPR", "DSPR", "Dspr")]
EDGES = ["W", "N", "E", "S"]  # BOUNDSPEC order of the deck

# Pinned production manifest digest of canairy_real_pkg/SHA256SUMS (matches tests/m1pos/test_admit_promote.py:214).
PROD_PKG_SUMS_SHA256 = "949fbdd671c2d4414270a90898609e866c7bc6d1c5a48ca75078fe9db81dd25a"

# Explicit allowlist of declared input files copied into each scratch run directory (D-FIX-F1 / E58).
DECLARED_HOUR_INPUTS = (
    "wind.dat",
    "edge-W.spec",
    "edge-N.spec",
    "edge-E.spec",
    "edge-S.spec",
    "takeoffs.loc",
)
DECLARED_SHARED_INPUTS = ("bottom.bot",)
DECLARED_HOUR_OUTPUTS = ("parent.mat", "takeoffs.spec")
DECLARED_MANIFEST_HOUR_FILES = ("INPUT",) + DECLARED_HOUR_INPUTS + ("takeoffs.spec",)
FORBIDDEN_STAGE_NAMES = frozenset({"takeoffs.spec", "parent.mat", "print", "errfile", "norm_end", "swaninit"})
PARENTS_REL_SUBDIR = os.path.join("2_p4_nesting_12x", "parents")

# Strict allowlist of exact full SWAN command keywords permitted in this Tenerife parent proof deck (A4).
# Any SWAN prefix abbreviation (SPECO, SPEC, BLOC, TABL, NEST, HOTF, ...) or unknown keyword is refused fail-closed.
ALLOWED_NOFILE_CMDS = frozenset({
    "SET", "MODE", "COORDINATES", "CGRID", "INPGRID", "GEN3", "BREAKING",
    "FRICTION", "OFF", "TRIADS", "PROP", "NUMERIC", "COMPUTE", "STOP",
})

_SHA_LINE_RE = re.compile(r"^([0-9a-f]{64})  (.+)$")
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_UNQUOTED_ALLOWED_RE = re.compile(r"^[A-Za-z0-9.+\- \t]*$")


class CustodyError(RuntimeError):
    """Raised when frozen package integrity, deck grammar, symlink hygiene, or cache custody fails."""


def default_pkg_root():
    return os.path.join(os.environ["SWG_DATA"], "cases", "canairy_real", "canairy_real_pkg")


def _is_default_prod_pkg(pkg_root):
    if not os.environ.get("SWG_DATA"):
        return False
    return os.path.realpath(pkg_root) == os.path.realpath(default_pkg_root())


def resolve_cli_pkg_and_pin(cli_pkg_root, cli_expected_sums):
    """Resolve package root and required SHA256SUMS digest strictly from caller CLI args (NEVER kit.json) (A6).

    - cli_pkg_root is None -> canonical production root (default_pkg_root()) pinned to PROD_PKG_SUMS_SHA256.
    - Default production root -> pin MUST equal PROD_PKG_SUMS_SHA256 (conflicting caller pins are REFUSED!).
    - Alternate package root -> caller MUST pass an explicit 64-hex --expect-sums-sha256 (refused if omitted/malformed!).
    """
    if cli_expected_sums is not None:
        if not isinstance(cli_expected_sums, str) or not _HEX64_RE.match(cli_expected_sums):
            raise CustodyError(f"invalid --expect-sums-sha256 digest (want 64 lowercase hex): {cli_expected_sums!r}")
    if cli_pkg_root is None:
        if not os.environ.get("SWG_DATA"):
            raise CustodyError("SWG_DATA is unset and no --pkg-root was provided")
        pkg_root = os.path.abspath(default_pkg_root())
    else:
        pkg_root = os.path.abspath(cli_pkg_root)

    if _is_default_prod_pkg(pkg_root):
        if cli_expected_sums is not None and cli_expected_sums != PROD_PKG_SUMS_SHA256:
            raise CustodyError(
                f"conflicting manifest pin for production package root: "
                f"got {cli_expected_sums} want pinned {PROD_PKG_SUMS_SHA256}"
            )
        return pkg_root, PROD_PKG_SUMS_SHA256

    if cli_expected_sums is None:
        raise CustodyError(
            f"alternate package root {pkg_root!r} requires an explicit --expect-sums-sha256 digest"
        )
    return pkg_root, cli_expected_sums


def _norm_rel(path):
    return os.path.normpath(path).replace("\\", "/")


def _is_safe_basename(name):
    return (bool(name) and "/" not in name and "\\" not in name and name not in (".", "..") and
            not name.startswith("."))


def assert_disjoint_roots(path_a, path_b):
    """Fail closed if path_a and path_b overlap (either lexically or via realpath)."""
    for fn in (os.path.abspath, os.path.realpath):
        a = fn(path_a)
        b = fn(path_b)
        try:
            common = os.path.commonpath([a, b])
        except ValueError:
            continue
        if common == a or common == b:
            raise CustodyError(f"overlapping scratch and package roots refused: {path_a!r} vs {path_b!r}")


def assert_not_inside(target_path, forbidden_root):
    """Fail closed if target_path lies inside (or equals) forbidden_root, lexically or via realpath."""
    for fn in (os.path.abspath, os.path.realpath):
        t = fn(target_path)
        r = fn(forbidden_root)
        try:
            common = os.path.commonpath([t, r])
        except ValueError:
            continue
        if common == r:
            raise CustodyError(f"output file lies inside frozen package root {forbidden_root!r}: {target_path!r}")


def _assert_no_symlink_ancestors_to_root(path):
    """Reject a symlink at path itself OR on any existing ancestor directory up to filesystem root (A5)."""
    cur = os.path.abspath(path)
    while True:
        if os.path.islink(cur):
            raise CustodyError(f"forbidden symlink in path ancestry: {cur} (from {path})")
        parent = os.path.dirname(cur)
        if parent == cur:
            break
        cur = parent


def _validate_external_dest_path(dest_path, pkg_root=None, kit_root=None, forbidden_paths=()):
    """Validate an external output file destination BEFORE entering any try/error handler (A5)."""
    dest_abs = os.path.abspath(dest_path)
    _assert_no_symlink_ancestors_to_root(dest_abs)
    if os.path.isdir(dest_abs):
        raise CustodyError(f"output destination is an existing directory: {dest_abs}")
    if pkg_root is not None:
        assert_not_inside(dest_abs, pkg_root)
    if os.environ.get("SWG_DATA"):
        assert_not_inside(dest_abs, default_pkg_root())
    for fp in forbidden_paths:
        if fp is not None and os.path.abspath(fp) == dest_abs:
            raise CustodyError(f"output destination aliases protected file: {dest_abs}")
    if kit_root is not None:
        kit_abs = os.path.abspath(kit_root)
        if dest_abs == os.path.join(kit_abs, "parent_kit.json"):
            raise CustodyError(f"output destination aliases parent_kit.json: {dest_abs}")
        for sub in ("ser", "out", "caps", "winds", "spcs", "locs"):
            assert_not_inside(dest_abs, os.path.join(kit_abs, sub))
    return dest_abs


def assert_confined_no_symlinks(root_dir, target_path, must_exist=False):
    """Verify target_path stays strictly inside root_dir with ZERO symlinks on root_dir ancestors or any component down to target."""
    _assert_no_symlink_ancestors_to_root(root_dir)
    abs_root = os.path.abspath(root_dir)
    abs_target = os.path.abspath(target_path)
    rel = os.path.relpath(abs_target, abs_root)
    if rel == ".." or rel.startswith(".." + os.sep) or os.path.isabs(rel):
        raise CustodyError(f"path escapes confined root {abs_root!r}: {target_path!r}")
    real_root = os.path.realpath(abs_root)
    cur = abs_root
    if rel != ".":
        for part in rel.split(os.sep):
            cur = os.path.join(cur, part)
            if os.path.islink(cur):
                raise CustodyError(f"forbidden symlink component inside {abs_root!r}: {cur}")
            if os.path.exists(cur):
                real_cur = os.path.realpath(cur)
                if os.path.commonpath([real_root, real_cur]) != real_root:
                    raise CustodyError(f"path resolves outside root {abs_root!r}: {cur} -> {real_cur}")
    if must_exist and not os.path.exists(abs_target):
        raise CustodyError(f"required path missing: {abs_target}")


def assert_no_symlinks(directory):
    """Fail closed if directory itself or any entry inside it is a symlink."""
    _assert_no_symlink_ancestors_to_root(directory)
    if not os.path.isdir(directory):
        raise CustodyError(f"missing directory: {directory}")
    for root, dirs, files in os.walk(directory, followlinks=False):
        for name in dirs + files:
            p = os.path.join(root, name)
            if os.path.islink(p):
                raise CustodyError(f"forbidden symlink in staging dir: {p}")


def _safe_makedirs(root_dir, target_dir):
    assert_confined_no_symlinks(root_dir, target_dir)
    os.makedirs(target_dir, exist_ok=True)
    assert_confined_no_symlinks(root_dir, target_dir, must_exist=True)


def _safe_rmtree(root_dir, target_dir):
    assert_confined_no_symlinks(root_dir, target_dir)
    if os.path.exists(target_dir):
        assert_no_symlinks(target_dir)
        shutil.rmtree(target_dir)


def _atomic_write_bytes_excl(target_path, data_bytes, root_dir=None):
    """Write bytes via O_CREAT|O_EXCL|O_WRONLY|O_NOFOLLOW temp file + os.replace() (never follows hardlinks/symlinks) (A5)."""
    target_abs = os.path.abspath(target_path)
    if root_dir is not None:
        assert_confined_no_symlinks(root_dir, target_abs)
    else:
        _assert_no_symlink_ancestors_to_root(target_abs)
    if os.path.isdir(target_abs):
        raise CustodyError(f"cannot write file over existing directory: {target_abs}")
    parent = os.path.dirname(target_abs)
    if root_dir is not None:
        _safe_makedirs(root_dir, parent)
    else:
        os.makedirs(parent, exist_ok=True)
        _assert_no_symlink_ancestors_to_root(target_abs)
    flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, "O_NOFOLLOW", 0)
    tmp_path = None
    fd = -1
    for _ in range(16):
        cand = os.path.join(parent, f".{os.path.basename(target_abs)}.tmp.{os.getpid()}.{secrets.token_hex(8)}")
        if root_dir is not None:
            assert_confined_no_symlinks(root_dir, cand)
        try:
            fd = os.open(cand, flags, 0o644)
            tmp_path = cand
            break
        except FileExistsError:
            continue
    if fd < 0 or tmp_path is None:
        raise CustodyError(f"failed to allocate exclusive temp file for {target_abs}")
    try:
        with os.fdopen(fd, "wb") as f:
            fd = -1
            f.write(data_bytes)
            f.flush()
        os.chmod(tmp_path, 0o644)
        os.replace(tmp_path, target_abs)
        tmp_path = None
    finally:
        if fd >= 0:
            os.close(fd)
        if tmp_path is not None and os.path.lexists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


def _atomic_write_text(root_dir, target_path, text, encoding="utf-8"):
    _atomic_write_bytes_excl(target_path, text.encode(encoding), root_dir=root_dir)


def _copy_regular_file(src_path, dst_path, dst_root=None):
    """Copy a regular non-symlink file into dst_path via O_CREAT|O_EXCL|O_NOFOLLOW temp + os.replace()."""
    if os.path.islink(src_path) or not os.path.isfile(src_path):
        raise CustodyError(f"source input is missing or a symlink: {src_path}")
    dst_abs = os.path.abspath(dst_path)
    if dst_root is not None:
        assert_confined_no_symlinks(dst_root, dst_abs)
    else:
        _assert_no_symlink_ancestors_to_root(dst_abs)
    if os.path.isdir(dst_abs):
        raise CustodyError(f"cannot copy file over existing directory: {dst_abs}")
    dst_dir = os.path.dirname(dst_abs)
    if dst_root is not None:
        _safe_makedirs(dst_root, dst_dir)
    else:
        os.makedirs(dst_dir, exist_ok=True)
        _assert_no_symlink_ancestors_to_root(dst_abs)
    flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, "O_NOFOLLOW", 0)
    tmp_path = None
    fd = -1
    for _ in range(16):
        cand = os.path.join(dst_dir, f".{os.path.basename(dst_abs)}.tmp.{os.getpid()}.{secrets.token_hex(8)}")
        if dst_root is not None:
            assert_confined_no_symlinks(dst_root, cand)
        try:
            fd = os.open(cand, flags, 0o644)
            tmp_path = cand
            break
        except FileExistsError:
            continue
    if fd < 0 or tmp_path is None:
        raise CustodyError(f"failed to allocate exclusive temp copy for {dst_abs}")
    try:
        with open(src_path, "rb") as src_f, os.fdopen(fd, "wb") as dst_f:
            fd = -1
            shutil.copyfileobj(src_f, dst_f)
            dst_f.flush()
        os.chmod(tmp_path, 0o644)
        os.replace(tmp_path, dst_abs)
        tmp_path = None
    finally:
        if fd >= 0:
            os.close(fd)
        if tmp_path is not None and os.path.lexists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


# ------------------------------------------------------------------ strict SWAN deck grammar (A4)
def _tokenize_deck_line(raw_line, lno):
    """Tokenize one physical SWAN line into (is_quoted, text) tokens under strict allowlisted parent grammar (A4).

    SWAN's ocpcre.ftn resumes parsing after paired '$ ... $', splits commands on ';' and '/',
    ignores '(', continues lines on '&'/'_', and quotes strictly with single quotes ('').
    Zero real Tenerife parent decks contain any of those constructs; refusing ALL unquoted characters
    outside [A-Za-z0-9.+- \\t] and refusing double quotes / escaped quotes / non-ASCII closes every
    SWAN lexer smuggling vector fail-closed.
    """
    line = raw_line.rstrip("\r")
    toks = []
    i, n = 0, len(line)
    while i < n:
        ch = line[i]
        if ch in (" ", "\t"):
            i += 1
            continue
        if ch == "'":
            i += 1
            start = i
            while i < n and line[i] != "'":
                oc = ord(line[i])
                if oc < 0x20 or oc > 0x7E:
                    raise CustodyError(f"INPUT line {lno}: non-printable/non-ASCII char inside quote")
                i += 1
            if i >= n:
                raise CustodyError(f"INPUT line {lno}: unclosed single quote")
            if i == start:
                raise CustodyError(f"INPUT line {lno}: empty single-quoted string refused")
            if i + 1 < n and line[i + 1] == "'":
                raise CustodyError(f"INPUT line {lno}: escaped single quote ('') refused")
            toks.append((True, line[start:i]))
            i += 1
            if i < n and line[i] not in (" ", "\t"):
                raise CustodyError(f"INPUT line {lno}: unexpected trailing char after closing quote: {line[i]!r}")
        else:
            start = i
            while i < n and line[i] not in (" ", "\t", "'"):
                if not _UNQUOTED_ALLOWED_RE.match(line[i]):
                    raise CustodyError(
                        f"INPUT line {lno}: disallowed unquoted character {line[i]!r} "
                        f"(comments '$', '!', separators ';', '/', grouping '(', continuations '&', '\"' refused)"
                    )
                i += 1
            toks.append((False, line[start:i]))
    return toks


def _logical_deck_lines(deck_txt):
    """Yield (lno, toks) for every non-blank physical line (no '&' continuations, no '$'/'!' comments)."""
    out = []
    for lno, raw in enumerate(deck_txt.splitlines(), 1):
        toks = _tokenize_deck_line(raw, lno)
        if toks:
            out.append((lno, toks))
    return out


def validate_parent_deck(deck_txt):
    """Validate deck_txt strictly against the known Tenerife parent proof grammar (A4).

    Refuses ANY paired/single '$', '!', ';', '/', '(', '&', '\"', ANY unknown command,
    ANY SWAN prefix abbreviation (e.g. SPECO, SPEC, BLOC, TABL, NEST, HOTF),
    ANY unexpected quoted path, ANY non-basename output target, ANY output escape ('/' or '..'),
    and ANY input/output filename collision. Returns (inputs, outputs).
    """
    inputs, outputs = [], []
    seen_edges = set()
    seen_cmds = set()
    set_level_count = 0
    for lno, toks in _logical_deck_lines(deck_txt):
        if toks[0][0]:
            raise CustodyError(f"INPUT line {lno}: unexpected leading quoted string")
        cmd = toks[0][1].upper()
        quoted = [v for is_q, v in toks if is_q]
        unquoted_upper = [v.upper() for is_q, v in toks if not is_q]
        seen_cmds.add(cmd)

        if cmd == "PROJ":
            if len(quoted) != 2 or len(toks) != 3:
                raise CustodyError(f"INPUT line {lno}: malformed PROJ command")
            for q in quoted:
                if "/" in q or "\\" in q or ".." in q:
                    raise CustodyError(f"INPUT line {lno}: unsafe PROJ string {q!r}")
        elif cmd in ALLOWED_NOFILE_CMDS:
            if quoted:
                raise CustodyError(f"INPUT line {lno}: unexpected quoted string in {cmd}: {quoted!r}")
            if cmd in ("COMPUTE", "STOP") and len(toks) != 1:
                raise CustodyError(f"INPUT line {lno}: unexpected extra arguments to {cmd}")
            if cmd == "SET" and len(toks) >= 2 and toks[1][1].upper() == "LEVEL":
                if len(toks) != 3:
                    raise CustodyError(f"INPUT line {lno}: malformed SET LEVEL command")
                try:
                    val = float(toks[2][1])
                except ValueError as exc:
                    raise CustodyError(f"INPUT line {lno}: non-numeric SET LEVEL {toks[2][1]!r}") from exc
                if not math.isfinite(val):
                    raise CustodyError(f"INPUT line {lno}: non-finite SET LEVEL {toks[2][1]!r}")
                set_level_count += 1
        elif cmd == "READINP":
            if len(toks) < 4 or toks[1][0] or len(quoted) != 1:
                raise CustodyError(f"INPUT line {lno}: malformed READINP command")
            kind = toks[1][1].upper()
            fname = quoted[0]
            if kind == "BOTTOM":
                if fname != "../shared_parent/bottom.bot":
                    raise CustodyError(f"INPUT line {lno}: unexpected READINP BOTTOM path {fname!r}")
            elif kind == "WIND":
                if fname != "wind.dat":
                    raise CustodyError(f"INPUT line {lno}: unexpected READINP WIND path {fname!r}")
            else:
                raise CustodyError(f"INPUT line {lno}: unsupported READINP kind {kind!r}")
            inputs.append(fname)
        elif cmd == "BOUNDSPEC":
            if (len(toks) < 6 or toks[1][0] or toks[2][0] or toks[1][1].upper() != "SIDE" or
                    "FILE" not in unquoted_upper or len(quoted) != 1):
                raise CustodyError(f"INPUT line {lno}: malformed BOUNDSPEC command")
            side = toks[2][1].upper()
            if side not in EDGES:
                raise CustodyError(f"INPUT line {lno}: unexpected BOUNDSPEC side {side!r}")
            want_fn = f"edge-{side}.spec"
            if quoted[0] != want_fn:
                raise CustodyError(f"INPUT line {lno}: unexpected BOUNDSPEC file {quoted[0]!r} (want {want_fn!r})")
            seen_edges.add(side)
            inputs.append(quoted[0])
        elif cmd == "POINTS":
            if (len(toks) != 4 or not toks[1][0] or toks[2][0] or toks[2][1].upper() != "FILE" or
                    not toks[3][0] or len(quoted) != 2):
                raise CustodyError(f"INPUT line {lno}: malformed POINTS FILE command")
            if quoted[1] != "takeoffs.loc":
                raise CustodyError(f"INPUT line {lno}: unexpected POINTS file {quoted[1]!r}")
            inputs.append(quoted[1])
        elif cmd == "BLOCK":
            if (len(toks) < 5 or not toks[1][0] or toks[2][0] or toks[2][1].upper() != "NOHEAD" or
                    not toks[3][0] or len(quoted) != 2):
                raise CustodyError(f"INPUT line {lno}: malformed BLOCK command")
            out_fn = quoted[1]
            if not _is_safe_basename(out_fn) or out_fn != "parent.mat":
                raise CustodyError(f"INPUT line {lno}: disallowed BLOCK output target {out_fn!r}")
            outputs.append(out_fn)
        elif cmd == "SPECOUT":
            if (len(toks) != 5 or not toks[1][0] or toks[2][0] or toks[3][0] or
                    toks[2][1].upper() != "SPEC2D" or toks[3][1].upper() != "ABS" or
                    not toks[4][0] or len(quoted) != 2):
                raise CustodyError(f"INPUT line {lno}: malformed SPECOUT command")
            out_fn = quoted[1]
            if not _is_safe_basename(out_fn) or out_fn != "takeoffs.spec":
                raise CustodyError(f"INPUT line {lno}: disallowed SPECOUT output target {out_fn!r}")
            outputs.append(out_fn)
        else:
            raise CustodyError(f"INPUT line {lno}: unrecognized or abbreviated SWAN command {cmd!r} refused")

    for req_cmd in ("READINP", "BOUNDSPEC", "POINTS", "BLOCK", "SPECOUT", "COMPUTE", "STOP"):
        if req_cmd not in seen_cmds:
            raise CustodyError(f"INPUT missing required command {req_cmd}")
    if seen_edges != set(EDGES):
        raise CustodyError(f"INPUT missing BOUNDSPEC sides: {sorted(set(EDGES) - seen_edges)}")
    if set_level_count != 1:
        raise CustodyError(f"INPUT must contain exactly one SET LEVEL command (got {set_level_count})")

    # Double-check zero collision between inputs, outputs, and built-in SWAN outputs.
    out_lower = {o.lower() for o in outputs} | set(FORBIDDEN_STAGE_NAMES)
    for inp in inputs:
        base = os.path.basename(_norm_rel(inp)).lower()
        if _norm_rel(inp).lower() in out_lower or base in out_lower or base.endswith(".mat"):
            raise CustodyError(f"input/output collision refused: {inp!r} vs {outputs!r}")
    return inputs, outputs


def set_level(deck):
    found = []
    for lno, toks in _logical_deck_lines(deck):
        if (len(toks) == 3 and not toks[0][0] and not toks[1][0] and not toks[2][0] and
                toks[0][1].upper() == "SET" and toks[1][1].upper() == "LEVEL"):
            try:
                v = float(toks[2][1])
            except ValueError as exc:
                raise CustodyError(f"INPUT line {lno}: non-numeric SET LEVEL {toks[2][1]!r}") from exc
            if not math.isfinite(v):
                raise CustodyError(f"INPUT line {lno}: non-finite SET LEVEL {toks[2][1]!r}")
            found.append(toks[2][1])
    if len(found) != 1:
        raise CustodyError(f"expected exactly one SET LEVEL in INPUT deck (got {len(found)})")
    return found[0]


def parse_proj_from_deck(deck):
    """Extract (projid, projnr) from the validated PROJ line in a Tenerife parent INPUT deck."""
    found = []
    for lno, toks in _logical_deck_lines(deck):
        if not toks[0][0] and toks[0][1].upper() == "PROJ":
            if len(toks) != 3 or not toks[1][0] or not toks[2][0]:
                raise CustodyError(f"INPUT line {lno}: malformed PROJ command")
            found.append((toks[1][1], toks[2][1]))
    if len(found) != 1:
        raise CustodyError(f"expected exactly one PROJ in INPUT deck (got {len(found)})")
    return found[0]


def parse_wind_dat_to_inpgrid_f32(wind_dat_path, expect_mxg=30, expect_myg=21):
    """Parse SWAN READINP WIND IDLA=4 FREE ASCII file into exact little-endian F32 [2][MYG][MXG] bytes."""
    if os.path.islink(wind_dat_path) or not os.path.isfile(wind_dat_path):
        raise CustodyError(f"wind.dat missing or symlink: {wind_dat_path}")
    with open(wind_dat_path, "r", encoding="ascii") as f:
        toks = f.read().split()
    expect_n = 2 * int(expect_mxg) * int(expect_myg)
    if len(toks) != expect_n:
        raise CustodyError(f"{wind_dat_path}: expected {expect_n} wind floats, got {len(toks)}")
    vals = []
    for t in toks:
        v = float(t)
        if not math.isfinite(v):
            raise CustodyError(f"{wind_dat_path}: non-finite wind value {t!r}")
        vals.append(v)
    return struct.pack(f"<{expect_n}f", *vals)


def build_union_takeoffs_loc(src_dirs):
    """Build deterministic union of non-blank lines across per-hour takeoffs.loc files (largest superset first)."""
    loaded = []
    for sd in src_dirs:
        p = os.path.join(sd, "takeoffs.loc")
        if os.path.islink(p) or not os.path.isfile(p):
            raise CustodyError(f"takeoffs.loc missing or symlink: {p}")
        with open(p, "r", encoding="ascii") as f:
            lines = [raw.strip() for raw in f if raw.strip()]
        loaded.append(lines)
    # Largest file first preserves exact superset ordering (e.g. 54-pt h03..h12 before 53-pt h01/h02/h05)
    loaded.sort(key=lambda lst: -len(lst))
    seen = {}
    for lines in loaded:
        for s in lines:
            if s not in seen:
                seen[s] = True
    if not seen:
        raise CustodyError("empty union takeoffs.loc")
    return "\n".join(seen.keys()) + "\n"


def compare_specout_bytes(got_path, ref_path):
    """Byte-exact comparison between generated and serial-oracle SPECOUT ASCII files."""
    with open(got_path, "rb") as fg:
        gb = fg.read()
    with open(ref_path, "rb") as fr:
        rb = fr.read()
    if gb == rb:
        return len(gb), len(rb), 0, -1
    nmin = min(len(gb), len(rb))
    first = -1
    diffs = abs(len(gb) - len(rb))
    for i in range(nmin):
        if gb[i] != rb[i]:
            if first < 0:
                first = i
            diffs += 1
    if first < 0:
        first = nmin
    return len(gb), len(rb), diffs, first


def _has_symlink_component(root_dir, rel_path):
    """Return True if any path component from root_dir down through rel_path is a symlink."""
    cur = root_dir
    for part in rel_path.split("/"):
        if part in ("", "."):
            continue
        cur = os.path.join(cur, part)
        if os.path.islink(cur):
            return True
    return False


# ------------------------------------------------------------------ manifest-complete custody (A6)
def verify_pkg_custody(pkg_root, expected_sums_sha256=None):
    """Verify <pkg_root>/SHA256SUMS + complete coverage of parents/ (A6).

    - Enforces CLI-only manifest pin policy via resolve_cli_pkg_and_pin:
      * default production root MUST match PROD_PKG_SUMS_SHA256 (conflicting caller pins refused!).
      * alternate package root MUST supply an explicit 64-hex expected_sums_sha256.
    - Rejects any symlink, malformed line, duplicate path, missing file, or SHA-256 mismatch.
    - Derives the EXACT hour set from SHA256SUMS, rejects ANY unlisted dir/file under 2_p4_nesting_12x/parents/
      (e.g. an added h99), and requires every consumed file (INPUT, shared_parent/bottom.bot, edges, wind.dat,
      takeoffs.loc, takeoffs.spec) to be present and verified in SHA256SUMS.
    """
    root, want_sums_sha = resolve_cli_pkg_and_pin(pkg_root, expected_sums_sha256)
    _assert_no_symlink_ancestors_to_root(root)
    if not os.path.isdir(root):
        raise CustodyError(f"package root missing or symlink: {root}")
    sums_path = os.path.join(root, "SHA256SUMS")
    if os.path.islink(sums_path) or not os.path.isfile(sums_path):
        raise CustodyError(f"package SHA256SUMS missing or symlink: {sums_path}")
    sums_sha = g.ev.sha256_file(sums_path)
    if sums_sha != want_sums_sha:
        raise CustodyError(f"SHA256SUMS digest mismatch: got {sums_sha} want {want_sums_sha}")

    per_file = {}
    failures = []
    with open(sums_path, "r", encoding="utf-8") as f:
        for lno, raw in enumerate(f, 1):
            line = raw.rstrip("\n")
            if not line:
                continue
            m = _SHA_LINE_RE.match(line)
            if not m:
                raise CustodyError(f"{sums_path}:{lno}: malformed SHA256SUMS line")
            want, rel = m.group(1), m.group(2)
            if rel.startswith("/") or "\\" in rel or ".." in rel.split("/"):
                raise CustodyError(f"{sums_path}:{lno}: unsafe path {rel!r}")
            if rel in per_file:
                raise CustodyError(f"{sums_path}:{lno}: duplicate entry {rel!r}")
            full = os.path.join(root, rel)
            if _has_symlink_component(root, rel):
                failures.append(f"symlink:{rel}")
                continue
            if not os.path.isfile(full):
                failures.append(f"missing:{rel}")
                continue
            got = g.ev.sha256_file(full)
            if got != want:
                failures.append(f"mismatch:{rel} (want {want[:12]} got {got[:12]})")
            else:
                per_file[rel] = got
    if not per_file and not failures:
        raise CustodyError(f"{sums_path}: empty manifest")
    if failures:
        preview = "; ".join(failures[:5])
        raise CustodyError(f"package custody failed ({len(failures)}/{len(per_file) + len(failures)} bad): {preview}")

    # Derive parent hours strictly from the verified manifest AND verify 100% filesystem coverage under parents/.
    parents_prefix = PARENTS_REL_SUBDIR.replace("\\", "/") + "/"
    parents_dir = os.path.join(root, PARENTS_REL_SUBDIR)
    if _has_symlink_component(root, PARENTS_REL_SUBDIR.replace("\\", "/")) or not os.path.isdir(parents_dir):
        raise CustodyError(f"parents directory missing or symlink: {parents_dir}")

    manifest_hours = set()
    for rel in per_file:
        if rel.startswith(parents_prefix):
            rest = rel[len(parents_prefix):]
            head = rest.split("/", 1)[0]
            if head.startswith("h"):
                manifest_hours.add(head)
    if not manifest_hours:
        raise CustodyError(f"SHA256SUMS declares no parent hours under {parents_prefix}")

    # Require every consumed file to be explicitly covered by SHA256SUMS.
    shared_bot_rel = parents_prefix + "shared_parent/bottom.bot"
    if shared_bot_rel not in per_file:
        raise CustodyError(f"SHA256SUMS missing required shared bottom file: {shared_bot_rel}")
    hours = sorted(manifest_hours)
    for h in hours:
        for req in DECLARED_MANIFEST_HOUR_FILES:
            rel = f"{parents_prefix}{h}/{req}"
            if rel not in per_file:
                raise CustodyError(f"SHA256SUMS missing required hour file: {rel}")

    # Walk parents_dir on disk and reject ANY symlink, unlisted hour dir (e.g. h99), or unlisted file!
    disk_top = sorted(os.listdir(parents_dir))
    allowed_top = set(hours) | {"shared_parent"}
    for entry in disk_top:
        p = os.path.join(parents_dir, entry)
        if os.path.islink(p):
            raise CustodyError(f"forbidden symlink under parents/: {p}")
        if entry not in allowed_top:
            raise CustodyError(f"unlisted entry under parents/ not in SHA256SUMS: {entry!r}")
        if not os.path.isdir(p):
            raise CustodyError(f"unexpected non-directory under parents/: {entry!r}")
    for walk_root, dirs, files in os.walk(parents_dir, followlinks=False):
        for dn in dirs:
            dp = os.path.join(walk_root, dn)
            if os.path.islink(dp):
                raise CustodyError(f"forbidden symlink dir under parents/: {dp}")
        for fn in files:
            fp = os.path.join(walk_root, fn)
            if os.path.islink(fp):
                raise CustodyError(f"forbidden symlink file under parents/: {fp}")
            rel = os.path.relpath(fp, root).replace("\\", "/")
            if rel not in per_file:
                raise CustodyError(f"unlisted file under parents/ not covered by SHA256SUMS: {rel!r}")

    return {
        "pkg_root": root,
        "parents_dir": parents_dir,
        "hours": hours,
        "sha256sums_sha256": sums_sha,
        "files_checked": len(per_file),
        "files_ok": len(per_file),
        "per_file": per_file,
    }


def pkg_parents(pkg_root=None, expected_sums_sha256=None):
    root, want_sums = resolve_cli_pkg_and_pin(pkg_root, expected_sums_sha256)
    cust = verify_pkg_custody(root, expected_sums_sha256=want_sums)
    return root, cust["parents_dir"], cust["hours"], cust


# ------------------------------------------------------------------ copy-only confined staging (A4 + A5)
def prep(src, dst, deck_txt, shared, scratch_root=None):
    """Stage an isolated scratch run directory using regular file copies ONLY (zero symlinks into frozen sources)."""
    if os.path.islink(src) or not os.path.isdir(src):
        raise CustodyError(f"prep source dir missing or symlink: {src}")
    if os.path.islink(shared) or not os.path.isdir(shared):
        raise CustodyError(f"prep shared dir missing or symlink: {shared}")

    # Validate strict known parent deck grammar before touching filesystem (A4).
    _, deck_outputs = validate_parent_deck(deck_txt)

    # Validate destination ancestry and disjointness BEFORE any removal or write (A5).
    dst_abs = os.path.abspath(dst)
    dst_parent = os.path.dirname(dst_abs)
    sp = os.path.join(dst_parent, "shared_parent")
    if scratch_root is not None:
        assert_disjoint_roots(scratch_root, src)
        assert_disjoint_roots(scratch_root, shared)
        assert_confined_no_symlinks(scratch_root, dst_abs)
        assert_confined_no_symlinks(scratch_root, sp)
    else:
        _assert_no_symlink_ancestors_to_root(dst_parent)
        _assert_no_symlink_ancestors_to_root(dst_abs)
        _assert_no_symlink_ancestors_to_root(sp)
        assert_disjoint_roots(dst_parent, src)
        assert_disjoint_roots(dst_parent, shared)

    # Clean destination safely (never follow symlinks!).
    if scratch_root is not None:
        _safe_rmtree(scratch_root, dst_abs)
        _safe_makedirs(scratch_root, dst_abs)
    else:
        if os.path.exists(dst_abs):
            assert_no_symlinks(dst_abs)
            shutil.rmtree(dst_abs)
        os.makedirs(dst_abs)

    # Copy ONLY declared per-hour inputs as regular writable files.
    for fname in DECLARED_HOUR_INPUTS:
        _copy_regular_file(os.path.join(src, fname), os.path.join(dst_abs, fname), dst_root=scratch_root)

    if scratch_root is not None:
        _atomic_write_text(scratch_root, os.path.join(dst_abs, "INPUT"), deck_txt, encoding="ascii")
    else:
        _atomic_write_text(None, os.path.join(dst_abs, "INPUT"), deck_txt, encoding="ascii")

    # Private local copy of shared_parent/bottom.bot (NEVER symlink shared_parent!).
    if scratch_root is not None:
        _safe_makedirs(scratch_root, sp)
    else:
        if os.path.islink(sp):
            raise CustodyError(f"forbidden symlink shared_parent: {sp}")
        os.makedirs(sp, exist_ok=True)
    for fname in DECLARED_SHARED_INPUTS:
        _copy_regular_file(os.path.join(shared, fname), os.path.join(sp, fname), dst_root=scratch_root)

    # Post-stage custody invariants: zero symlinks and zero pre-populated output targets.
    assert_no_symlinks(dst_abs)
    assert_no_symlinks(sp)
    out_lower = {o.lower() for o in deck_outputs} | {"takeoffs.spec", "parent.mat"}
    for entry in os.listdir(dst_abs):
        if entry.lower() in out_lower:
            raise CustodyError(f"output target unexpectedly present in staged dir: {os.path.join(dst_abs, entry)}")


# ------------------------------------------------------------------ custody-bound cache sidecars (A7 + A8)
def hour_input_fingerprint(src, shared, deck_txt, exe_sha, pkg_sums_sha):
    """Canonical SHA-256 binding a cached output/derived artifact to executable, package manifest, and hour inputs."""
    h = hashlib.sha256()
    h.update(f"exe={exe_sha}\n".encode("ascii"))
    h.update(f"pkg_sums={pkg_sums_sha}\n".encode("ascii"))
    h.update(f"INPUT={hashlib.sha256(deck_txt.encode('ascii')).hexdigest()}\n".encode("ascii"))
    for fname in DECLARED_HOUR_INPUTS:
        p = os.path.join(src, fname)
        if os.path.islink(p) or not os.path.isfile(p):
            raise CustodyError(f"missing or symlinked hour input: {p}")
        h.update(f"{fname}={g.ev.sha256_file(p)}\n".encode("ascii"))
    for fname in DECLARED_SHARED_INPUTS:
        p = os.path.join(shared, fname)
        if os.path.islink(p) or not os.path.isfile(p):
            raise CustodyError(f"missing or symlinked shared input: {p}")
        h.update(f"shared/{fname}={g.ev.sha256_file(p)}\n".encode("ascii"))
    return h.hexdigest()


def parent_mat_custody_path(rd):
    return os.path.join(rd, "parent.mat.custody.json")


def derived_custody_path(artifact_path):
    return artifact_path + ".custody.json"


def write_parent_mat_custody(kit_root, rd, input_fp, serial_sha, pkg_sums_sha):
    mat_p = os.path.join(rd, "parent.mat")
    assert_confined_no_symlinks(kit_root, mat_p, must_exist=True)
    if not os.path.isfile(mat_p):
        raise CustodyError(f"cannot seal non-regular parent.mat: {mat_p}")
    mat_sha = g.ev.sha256_file(mat_p)
    rec = {
        "kind": "serial_parent_mat",
        "serial_sha256": serial_sha,
        "pkg_sums_sha256": pkg_sums_sha,
        "input_fingerprint": input_fp,
        "parent_mat_sha256": mat_sha,
    }
    spec_p = os.path.join(rd, "takeoffs.spec")
    if os.path.lexists(spec_p):
        assert_confined_no_symlinks(kit_root, spec_p, must_exist=True)
        if not os.path.isfile(spec_p):
            raise CustodyError(f"cannot seal non-regular takeoffs.spec: {spec_p}")
        rec["takeoffs_spec_sha256"] = g.ev.sha256_file(spec_p)
    _atomic_write_text(kit_root, parent_mat_custody_path(rd), json.dumps(rec, indent=1) + "\n")
    return mat_sha


def parent_mat_cache_valid(rd, expected_input_fp, serial_sha, pkg_sums_sha, kit_root=None, require_spec=False):
    """Return True ONLY if parent.mat AND its custody sidecar exist, are confined regular files, and match all digests."""
    mat_p = os.path.join(rd, "parent.mat")
    cus_p = parent_mat_custody_path(rd)
    try:
        if kit_root is not None:
            assert_confined_no_symlinks(kit_root, mat_p, must_exist=True)
            assert_confined_no_symlinks(kit_root, cus_p, must_exist=True)
    except CustodyError:
        return False
    if os.path.islink(mat_p) or not os.path.isfile(mat_p) or os.lstat(mat_p).st_nlink != 1:
        return False
    if os.path.islink(cus_p) or not os.path.isfile(cus_p) or os.lstat(cus_p).st_nlink != 1:
        return False
    try:
        rec = g.ev.load_strict(cus_p)
    except Exception:
        return False
    if not isinstance(rec, dict):
        return False
    if rec.get("kind") != "serial_parent_mat":
        return False
    if rec.get("serial_sha256") != serial_sha:
        return False
    if rec.get("pkg_sums_sha256") != pkg_sums_sha:
        return False
    if rec.get("input_fingerprint") != expected_input_fp:
        return False
    want_mat_sha = rec.get("parent_mat_sha256")
    if not isinstance(want_mat_sha, str) or len(want_mat_sha) != 64:
        return False
    if g.ev.sha256_file(mat_p) != want_mat_sha:
        return False
    if require_spec and "takeoffs_spec_sha256" not in rec:
        return False
    if "takeoffs_spec_sha256" in rec:
        spec_p = os.path.join(rd, "takeoffs.spec")
        want_spec_sha = rec.get("takeoffs_spec_sha256")
        if not isinstance(want_spec_sha, str) or len(want_spec_sha) != 64:
            return False
        try:
            if kit_root is not None:
                assert_confined_no_symlinks(kit_root, spec_p, must_exist=True)
        except CustodyError:
            return False
        if os.path.islink(spec_p) or not os.path.isfile(spec_p) or os.lstat(spec_p).st_nlink != 1:
            return False
        if g.ev.sha256_file(spec_p) != want_spec_sha:
            return False
    return True


def write_derived_custody(kit_root, artifact_path, kind, input_fp, val_sha, pkg_sums_sha, capture_options):
    assert_confined_no_symlinks(kit_root, artifact_path, must_exist=True)
    if not os.path.isfile(artifact_path):
        raise CustodyError(f"cannot seal non-regular derived artifact: {artifact_path}")
    art_sha = g.ev.sha256_file(artifact_path)
    art_bytes, art_crc = g.crc32_file(artifact_path)
    rec = {
        "kind": kind,
        "val_exe_sha256": val_sha,
        "pkg_sums_sha256": pkg_sums_sha,
        "input_fingerprint": input_fp,
        "capture_options": capture_options,
        "artifact_sha256": art_sha,
        "artifact_bytes": art_bytes,
        "artifact_crc32": art_crc,
    }
    _atomic_write_text(kit_root, derived_custody_path(artifact_path), json.dumps(rec, indent=1) + "\n")
    return rec


def derived_cache_valid(kit_root, artifact_path, kind, expected_input_fp, val_sha, pkg_sums_sha, expected_opts):
    """Return the validated sidecar dict if artifact_path & sidecar are confined, regular, and match every digest; else None."""
    cus_p = derived_custody_path(artifact_path)
    try:
        assert_confined_no_symlinks(kit_root, artifact_path, must_exist=True)
        assert_confined_no_symlinks(kit_root, cus_p, must_exist=True)
    except CustodyError:
        return None
    if os.path.islink(artifact_path) or not os.path.isfile(artifact_path) or os.lstat(artifact_path).st_nlink != 1:
        return None
    if os.path.islink(cus_p) or not os.path.isfile(cus_p) or os.lstat(cus_p).st_nlink != 1:
        return None
    try:
        rec = g.ev.load_strict(cus_p)
    except Exception:
        return None
    if not isinstance(rec, dict):
        return None
    if (rec.get("kind") != kind or rec.get("val_exe_sha256") != val_sha or
            rec.get("pkg_sums_sha256") != pkg_sums_sha or rec.get("input_fingerprint") != expected_input_fp or
            rec.get("capture_options") != expected_opts):
        return None
    want_sha = rec.get("artifact_sha256")
    if not isinstance(want_sha, str) or len(want_sha) != 64:
        return None
    if g.ev.sha256_file(artifact_path) != want_sha:
        return None
    art_bytes, art_crc = g.crc32_file(artifact_path)
    if rec.get("artifact_bytes") != art_bytes or rec.get("artifact_crc32") != art_crc:
        return None
    return rec


def _base_cap_opts(hour0):
    return {"SWG_ADMIT": "implemented", "SWG_BACKEND": "cpu", "SWG_CAPSULE_MAX": "1", "hour": hour0, "deck": "full"}


def _wind_cap_opts(hour):
    return {"SWG_ADMIT": "implemented", "SWG_BACKEND": "cpu", "SWG_CAPSULE_MAX": "1", "hour": hour,
            "deck": "STAT 50->STAT 1"}


def _compute_kit_fingerprint(pkg_sums_sha, serial_sha, val_sha, base_cap_sha, hour_records):
    h = hashlib.sha256()
    h.update(f"pkg={pkg_sums_sha}\nserial={serial_sha}\nval={val_sha}\nbase_cap={base_cap_sha}\n".encode("ascii"))
    for r in hour_records:
        h.update(
            f"{r['hour']}:{r['wlev_text']}:{r['input_fp']}:{r['parent_mat_sha256']}:{r['wind']['sha256']}\n".encode(
                "ascii"
            )
        )
    return h.hexdigest()


def _check_post_custody(pkg_root, custody_before, expected_sums_sha256, phase):
    custody_after = verify_pkg_custody(pkg_root, expected_sums_sha256=expected_sums_sha256)
    if (custody_after["sha256sums_sha256"] != custody_before["sha256sums_sha256"] or
            custody_after["per_file"] != custody_before["per_file"] or
            custody_after["hours"] != custody_before["hours"]):
        raise CustodyError(f"frozen package custody changed during {phase} execution")
    return custody_after


# ------------------------------------------------------------------ stage / drive / score
def _stage_impl(a, expected_serial_sha=None, wind_extract_fn=None):
    _, cpus = g.env_cpus()
    kit = os.path.abspath(a.kit)
    val = os.path.join(os.path.abspath(a.build), "val", "host", "swangpu")
    serial = os.path.abspath(a.serial_exe)
    if os.path.islink(val) or not os.path.isfile(val):
        raise CustodyError(f"capture binary missing or symlink: {val}")
    if os.path.islink(serial) or not os.path.isfile(serial):
        raise CustodyError(f"serial oracle missing or symlink: {serial}")
    want_serial_sha = expected_serial_sha if expected_serial_sha is not None else g.pinned_sha()
    got_serial_sha = g.ev.sha256_file(serial)
    if got_serial_sha != want_serial_sha:
        g.die("serial oracle is not the pinned bbd80445")
    val_sha = g.ev.sha256_file(val)

    pkg_root_cli, exp_sums = resolve_cli_pkg_and_pin(
        getattr(a, "pkg_root", None), getattr(a, "expect_sums_sha256", None)
    )
    pkg_root, pdir, hours, custody_before = pkg_parents(pkg_root_cli, expected_sums_sha256=exp_sums)
    pkg_sums_sha = custody_before["sha256sums_sha256"]
    shared = os.path.join(pdir, "shared_parent")

    # Validate disjoint roots and kit ancestry BEFORE creating/removing anything (A5).
    assert_disjoint_roots(kit, pkg_root)
    if os.environ.get("SWG_DATA"):
        assert_disjoint_roots(kit, default_pkg_root())
    _assert_no_symlink_ancestors_to_root(kit)
    os.makedirs(kit, exist_ok=True)
    for d in ("ser", "cap", "work", "winds", "caps", "spcs"):
        _safe_makedirs(kit, os.path.join(kit, d))
    assert_confined_no_symlinks(kit, os.path.join(kit, "parent_kit.json"))

    custody_after = None
    tmp_stage_dirs = []
    try:
        ser_jobs, cap_jobs, meta = [], [], []
        newly_staged_ser = {}
        newly_staged_base_cap = None
        newly_staged_winds = {}

        base_cap_path = os.path.join(kit, "caps", "parent_base.0001.swgc")
        assert_confined_no_symlinks(kit, base_cap_path)
        assert_confined_no_symlinks(kit, derived_custody_path(base_cap_path))

        for i, h in enumerate(hours):
            src = os.path.join(pdir, h)
            inp_path = os.path.join(src, "INPUT")
            if os.path.islink(inp_path) or not os.path.isfile(inp_path):
                raise CustodyError(f"missing or symlinked INPUT: {inp_path}")
            with open(inp_path, "r", encoding="ascii") as f:
                deck = f.read()
            validate_parent_deck(deck)

            # Copy per-hour edge spectra into kit/spcs/<h>/ (confined, verified against manifest).
            spc_dir = os.path.join(kit, "spcs", h)
            _safe_makedirs(kit, spc_dir)
            spc_copies = []
            for e in EDGES:
                dst_e = os.path.join(spc_dir, f"edge-{e}.spec")
                _copy_regular_file(os.path.join(src, f"edge-{e}.spec"), dst_e, dst_root=kit)
                spc_copies.append(dst_e)

            rd = os.path.join(kit, "ser", h)
            assert_confined_no_symlinks(kit, rd)
            inp_fp = hour_input_fingerprint(src, shared, deck, got_serial_sha, pkg_sums_sha)
            if not parent_mat_cache_valid(rd, inp_fp, got_serial_sha, pkg_sums_sha, kit_root=kit):
                prep(src, rd, deck, shared, scratch_root=kit)
                ser_jobs.append((f"ser_{h}", [serial], rd, {}))
                newly_staged_ser[h] = (rd, inp_fp)

            env = {"SWG_ADMIT": "implemented", "SWG_BACKEND": "cpu", "SWG_CAPSULE_MAX": "1"}
            if i == 0:
                base_fp = hour_input_fingerprint(src, shared, deck, val_sha, pkg_sums_sha)
                base_opts = _base_cap_opts(h)
                if derived_cache_valid(kit, base_cap_path, "base_capsule", base_fp, val_sha, pkg_sums_sha,
                                       base_opts) is None:
                    cd = os.path.join(kit, "cap", "base")
                    prep(src, cd, deck, shared, scratch_root=kit)
                    # A5: Capture into a fresh private mkdtemp dir under kit/caps, then atomically os.replace()
                    # into base_cap_path so a pre-existing hardlink can NEVER be truncated!
                    cap_tmp_dir = tempfile.mkdtemp(prefix=".cap_base_", dir=os.path.join(kit, "caps"))
                    tmp_stage_dirs.append(cap_tmp_dir)
                    cap_jobs.append(("cap_base", [val], cd,
                                     dict(env, SWG_CAPSULE=os.path.join(cap_tmp_dir, "parent_base"))))
                    newly_staged_base_cap = (base_fp, base_opts, os.path.join(cap_tmp_dir, "parent_base.0001.swgc"))

            wbin = os.path.join(kit, "winds", f"{h}_mcgrd.f32")
            wgrid = os.path.join(kit, "winds", f"{h}_grid.f32")
            assert_confined_no_symlinks(kit, wbin)
            assert_confined_no_symlinks(kit, wgrid)
            assert_confined_no_symlinks(kit, derived_custody_path(wbin))
            if "STAT 50" not in deck:
                g.die(f"{h}: 'STAT 50' not in deck")
            deck_stat1 = deck.replace("STAT 50", "STAT 1")
            validate_parent_deck(deck_stat1)
            wind_fp = hour_input_fingerprint(src, shared, deck_stat1, val_sha, pkg_sums_sha)
            wind_opts = _wind_cap_opts(h)
            if derived_cache_valid(kit, wbin, "wind_mcgrd", wind_fp, val_sha, pkg_sums_sha, wind_opts) is None:
                cd = os.path.join(kit, "cap", f"w_{h}")
                prep(src, cd, deck_stat1, shared, scratch_root=kit)
                # A5: Capture wind capsule into a fresh private mkdtemp dir under kit/work so no pre-existing
                # hardlink in kit/work can EVER be opened/truncated by the capture subprocess!
                wcap_tmp_dir = tempfile.mkdtemp(prefix=f".cap_w_{h}_", dir=os.path.join(kit, "work"))
                tmp_stage_dirs.append(wcap_tmp_dir)
                w_cap_prefix = os.path.join(wcap_tmp_dir, f"w_{h}")
                cap_jobs.append((f"cap_w_{h}", [val], cd, dict(env, SWG_CAPSULE=w_cap_prefix)))
                newly_staged_winds[h] = (wind_fp, wind_opts, w_cap_prefix + ".0001.swgc")

            meta.append({
                "hour": h,
                "wlev_text": set_level(deck),
                "src": src,
                "spc_copies": spc_copies,
                "input_fp": inp_fp,
                "wind_fp": wind_fp,
            })

        for nm, jobs in (("capture", cap_jobs), ("serial", ser_jobs)):
            if jobs:
                print(f"[parent stage] {len(jobs)} {nm} jobs on CPUs {cpus}", flush=True)
                for jn, (rc, wall, log_p) in g.run_parallel_cpu(jobs, cpus, timeout_s=1800).items():
                    if rc != 0:
                        g.die(f"{jn} failed rc={rc}: {open(log_p, errors='replace').read()[-600:]}")
                    print(f"[parent stage] {jn} rc=0 {wall:.1f}s", flush=True)

        if newly_staged_base_cap is not None:
            base_fp, base_opts, tmp_base_cap = newly_staged_base_cap
            assert_confined_no_symlinks(kit, tmp_base_cap, must_exist=True)
            if not os.path.isfile(tmp_base_cap):
                raise CustodyError(f"captured base capsule missing or non-regular: {tmp_base_cap}")
            assert_confined_no_symlinks(kit, base_cap_path)
            os.chmod(tmp_base_cap, 0o644)
            os.replace(tmp_base_cap, base_cap_path)
            base_rec = write_derived_custody(kit, base_cap_path, "base_capsule", base_fp, val_sha, pkg_sums_sha,
                                             base_opts)
        else:
            src0 = os.path.join(pdir, hours[0])
            deck0 = open(os.path.join(src0, "INPUT"), "r", encoding="ascii").read()
            base_fp = hour_input_fingerprint(src0, shared, deck0, val_sha, pkg_sums_sha)
            base_rec = derived_cache_valid(kit, base_cap_path, "base_capsule", base_fp, val_sha, pkg_sums_sha,
                                           _base_cap_opts(hours[0]))
            if base_rec is None:
                raise CustodyError("base capsule custody invalid after stage")

        for h, (rd, inp_fp) in newly_staged_ser.items():
            write_parent_mat_custody(kit, rd, inp_fp, got_serial_sha, pkg_sums_sha)

        extract_fn = wind_extract_fn if wind_extract_fn is not None else g.extract_wind_binaries
        for m in meta:
            h = m["hour"]
            wbin = os.path.join(kit, "winds", f"{h}_mcgrd.f32")
            wgrid = os.path.join(kit, "winds", f"{h}_grid.f32")
            if h in newly_staged_winds:
                wind_fp, wind_opts, cap = newly_staged_winds[h]
                assert_confined_no_symlinks(kit, cap, must_exist=True)
                # A5: Extract BOTH mcgrd and grid wind files into a fresh private mkdtemp dir under kit/winds,
                # then atomically os.replace() BOTH into wbin & wgrid (never opens pre-existing hardlinked files!).
                w_tmp_dir = tempfile.mkdtemp(prefix=f".wind_{h}_", dir=os.path.join(kit, "winds"))
                tmp_stage_dirs.append(w_tmp_dir)
                tmp_wbin = os.path.join(w_tmp_dir, f"{h}_mcgrd.f32")
                tmp_wgrid = os.path.join(w_tmp_dir, f"{h}_grid.f32")
                extract_fn(cap, tmp_wbin, tmp_wgrid)
                os.remove(cap)
                assert_confined_no_symlinks(kit, tmp_wbin, must_exist=True)
                assert_confined_no_symlinks(kit, tmp_wgrid, must_exist=True)
                if not os.path.isfile(tmp_wbin) or not os.path.isfile(tmp_wgrid):
                    raise CustodyError(f"extracted wind files non-regular for {h}")
                assert_confined_no_symlinks(kit, wbin)
                assert_confined_no_symlinks(kit, wgrid)
                os.chmod(tmp_wbin, 0o644)
                os.chmod(tmp_wgrid, 0o644)
                os.replace(tmp_wbin, wbin)
                os.replace(tmp_wgrid, wgrid)
                w_rec = write_derived_custody(kit, wbin, "wind_mcgrd", wind_fp, val_sha, pkg_sums_sha, wind_opts)
            else:
                w_rec = derived_cache_valid(kit, wbin, "wind_mcgrd", m["wind_fp"], val_sha, pkg_sums_sha,
                                            _wind_cap_opts(h))
                if w_rec is None:
                    raise CustodyError(f"wind custody invalid for {wbin}")
            m["wind"] = {
                "format": "mcgrd",
                "path": wbin,
                "bytes": w_rec["artifact_bytes"],
                "crc32": w_rec["artifact_crc32"],
                "sha256": w_rec["artifact_sha256"],
            }
            m["spcs"] = []
            for p in m.pop("spc_copies"):
                b_, c_ = g.crc32_file(p)
                m["spcs"].append({"path": p, "crc32": c_, "sha256": g.ev.sha256_file(p)})
            rd = os.path.join(kit, "ser", h)
            m["ref"] = os.path.join(rd, "parent.mat")
            if not parent_mat_cache_valid(rd, m["input_fp"], got_serial_sha, pkg_sums_sha, kit_root=kit):
                g.die(f"serial ref custody invalid for {m['ref']}")
            m["parent_mat_sha256"] = g.ev.sha256_file(m["ref"])

        _safe_rmtree(kit, os.path.join(kit, "cap"))
        for td in tmp_stage_dirs:
            if os.path.exists(td):
                _safe_rmtree(kit, td)
        tmp_stage_dirs.clear()
        assert_no_symlinks(kit)
        # Verify package custody before sealing parent_kit.json, write atomically INSIDE try,
        # then re-verify post-custody in finally AFTER ALL writes (A5).
        custody_pre_write = _check_post_custody(pkg_root, custody_before, exp_sums, "stage()")
        kit_fp = _compute_kit_fingerprint(pkg_sums_sha, got_serial_sha, val_sha, base_rec["artifact_sha256"], meta)
        kit_payload = {
            "hours": meta,
            "serial_sha256": got_serial_sha,
            "val_exe_sha256": val_sha,
            "base_capsule_sha256": base_rec["artifact_sha256"],
            "pkg_root": pkg_root,
            "pkg_sums_sha256": pkg_sums_sha,
            "kit_realpath": os.path.realpath(kit),
            "kit_fingerprint": kit_fp,
            "custody_files_checked": custody_pre_write["files_checked"],
            "custody_verified": True,
        }
        _atomic_write_text(kit, os.path.join(kit, "parent_kit.json"), json.dumps(kit_payload, indent=1) + "\n")
    finally:
        for td in tmp_stage_dirs:
            if os.path.exists(td):
                try:
                    _safe_rmtree(kit, td)
                except CustodyError:
                    pass
        # ALWAYS verify frozen package custody AFTER ALL writes, even when an error occurred (A5).
        custody_after = _check_post_custody(pkg_root, custody_before, exp_sums, "stage()")

    print(f"[parent stage] ready: {len(meta)} hours (custody {custody_after['files_ok']}/{custody_after['files_checked']} OK)",
          flush=True)


def stage(a):
    return _stage_impl(a)


def verify_staged_kit_for_drive(kit, build, pkg_root=None, expected_sums_sha256=None, expected_serial_sha=None):
    """Recheck CLI-pinned package custody, live wlev/src derivation, derived artifacts, serial refs & kit_fingerprint before drive (A6+A7)."""
    kit = os.path.abspath(kit)
    _assert_no_symlink_ancestors_to_root(kit)
    kit_json = os.path.join(kit, "parent_kit.json")
    assert_confined_no_symlinks(kit, kit_json, must_exist=True)
    info = g.ev.load_strict(kit_json)
    if not isinstance(info, dict):
        raise CustodyError("parent_kit.json is not a JSON object")

    # A6: NEVER fall back to kit.json["pkg_root"]! Resolve strictly from caller CLI args.
    pkg_root_cli, exp_sums = resolve_cli_pkg_and_pin(pkg_root, expected_sums_sha256)
    pkg_root_abs, pdir, hours, custody = pkg_parents(pkg_root_cli, expected_sums_sha256=exp_sums)
    assert_disjoint_roots(kit, pkg_root_abs)
    if os.environ.get("SWG_DATA"):
        assert_disjoint_roots(kit, default_pkg_root())
    pkg_sums_sha = custody["sha256sums_sha256"]
    if info.get("pkg_root") != pkg_root_abs:
        raise CustodyError(f"parent_kit.json pkg_root {info.get('pkg_root')!r} != caller pkg_root {pkg_root_abs!r}")
    if info.get("pkg_sums_sha256") != pkg_sums_sha:
        raise CustodyError("parent_kit.json pkg_sums_sha256 does not match frozen package SHA256SUMS")
    if info.get("kit_realpath") != os.path.realpath(kit):
        raise CustodyError("parent_kit.json kit_realpath does not match kit")

    val = os.path.join(os.path.abspath(build), "val", "host", "swangpu")
    if os.path.islink(val) or not os.path.isfile(val):
        raise CustodyError(f"capture binary missing or symlink: {val}")
    val_sha = g.ev.sha256_file(val)
    if info.get("val_exe_sha256") != val_sha:
        raise CustodyError("parent_kit.json val_exe_sha256 does not match current build/val/host/swangpu")

    serial_sha = info.get("serial_sha256")
    if not isinstance(serial_sha, str) or not _HEX64_RE.match(serial_sha):
        raise CustodyError("parent_kit.json serial_sha256 missing or malformed")
    if expected_serial_sha is not None and serial_sha != expected_serial_sha:
        raise CustodyError(f"parent_kit.json serial_sha256 {serial_sha} != expected {expected_serial_sha}")
    if expected_serial_sha is None and _is_default_prod_pkg(pkg_root_abs) and serial_sha != g.pinned_sha():
        raise CustodyError(f"parent_kit.json serial_sha256 {serial_sha} != pinned production serial")

    raw_hours = info.get("hours")
    if not isinstance(raw_hours, list) or any(not isinstance(m, dict) for m in raw_hours):
        raise CustodyError("parent_kit.json hours list malformed")
    info_hours = [m.get("hour") for m in raw_hours]
    if info_hours != hours:
        raise CustodyError(f"parent_kit.json hours {info_hours!r} != manifest hours {hours!r}")

    shared = os.path.join(pdir, "shared_parent")
    base_cap_path = os.path.join(kit, "caps", "parent_base.0001.swgc")
    deck0 = open(os.path.join(pdir, hours[0], "INPUT"), "r", encoding="ascii").read()
    validate_parent_deck(deck0)
    base_fp = hour_input_fingerprint(os.path.join(pdir, hours[0]), shared, deck0, val_sha, pkg_sums_sha)
    base_rec = derived_cache_valid(kit, base_cap_path, "base_capsule", base_fp, val_sha, pkg_sums_sha,
                                   _base_cap_opts(hours[0]))
    if base_rec is None or base_rec["artifact_sha256"] != info.get("base_capsule_sha256"):
        raise CustodyError("staged base capsule failed custody verification before drive")

    parents_prefix = PARENTS_REL_SUBDIR.replace("\\", "/") + "/"
    live_hours = []
    for h, m in zip(hours, raw_hours):
        # A7: derive canonical src and live wlev_text directly from manifest-verified package; refuse mismatches!
        canonical_src = os.path.join(pdir, h)
        if m.get("src") != canonical_src:
            raise CustodyError(f"hour {h}: parent_kit.json src {m.get('src')!r} != canonical {canonical_src!r}")
        inp_p = os.path.join(canonical_src, "INPUT")
        if os.path.islink(inp_p) or not os.path.isfile(inp_p):
            raise CustodyError(f"hour {h}: missing or symlinked INPUT: {inp_p}")
        deck = open(inp_p, "r", encoding="ascii").read()
        validate_parent_deck(deck)
        live_wlev = set_level(deck)
        if m.get("wlev_text") != live_wlev:
            raise CustodyError(f"hour {h}: parent_kit.json wlev_text {m.get('wlev_text')!r} != live INPUT {live_wlev!r}")

        rd = os.path.join(kit, "ser", h)
        ref_p = os.path.join(rd, "parent.mat")
        if m.get("ref") != ref_p:
            raise CustodyError(f"hour {h}: parent_kit.json ref {m.get('ref')!r} != canonical {ref_p!r}")
        live_inp_fp = hour_input_fingerprint(canonical_src, shared, deck, serial_sha, pkg_sums_sha)
        if m.get("input_fp") != live_inp_fp:
            raise CustodyError(f"hour {h}: parent_kit.json input_fp mismatch")
        if not parent_mat_cache_valid(rd, live_inp_fp, serial_sha, pkg_sums_sha, kit_root=kit):
            raise CustodyError(f"hour {h}: staged serial parent.mat custody invalid before drive")
        live_ref_sha = g.ev.sha256_file(ref_p)
        if m.get("parent_mat_sha256") != live_ref_sha:
            raise CustodyError(f"hour {h}: staged serial parent.mat digest mismatch in parent_kit.json")

        if "STAT 50" not in deck:
            raise CustodyError(f"hour {h}: 'STAT 50' not in deck")
        deck_stat1 = deck.replace("STAT 50", "STAT 1")
        validate_parent_deck(deck_stat1)
        wind_fp = hour_input_fingerprint(canonical_src, shared, deck_stat1, val_sha, pkg_sums_sha)
        wbin = os.path.join(kit, "winds", f"{h}_mcgrd.f32")
        w_rec = derived_cache_valid(kit, wbin, "wind_mcgrd", wind_fp, val_sha, pkg_sums_sha, _wind_cap_opts(h))
        m_wind = m.get("wind") if isinstance(m.get("wind"), dict) else {}
        if (w_rec is None or m_wind.get("format") != "mcgrd" or m_wind.get("path") != wbin or
                m_wind.get("bytes") != w_rec["artifact_bytes"] or
                m_wind.get("crc32") != w_rec["artifact_crc32"] or
                m_wind.get("sha256") != w_rec["artifact_sha256"]):
            raise CustodyError(f"staged wind artifact failed custody verification before drive: {wbin}")

        spcs = m.get("spcs", [])
        if not isinstance(spcs, list) or len(spcs) != len(EDGES):
            raise CustodyError(f"hour {h}: unexpected spc list length")
        live_spcs = []
        for edge, spc_rec in zip(EDGES, spcs):
            if not isinstance(spc_rec, dict):
                raise CustodyError(f"hour {h}: malformed spc record")
            exp_p = os.path.join(kit, "spcs", h, f"edge-{edge}.spec")
            assert_confined_no_symlinks(kit, exp_p, must_exist=True)
            if spc_rec.get("path") != exp_p:
                raise CustodyError(f"hour {h}: spc path {spc_rec.get('path')!r} != canonical {exp_p!r}")
            manifest_sha = custody["per_file"][f"{parents_prefix}{h}/edge-{edge}.spec"]
            live_spc_sha = g.ev.sha256_file(exp_p)
            if live_spc_sha != manifest_sha or spc_rec.get("sha256") != manifest_sha:
                raise CustodyError(f"hour {h}: staged edge-{edge}.spec differs from frozen manifest")
            _, live_spc_crc = g.crc32_file(exp_p)
            if spc_rec.get("crc32") != live_spc_crc:
                raise CustodyError(f"hour {h}: staged edge-{edge}.spec crc32 mismatch in parent_kit.json")
            live_spcs.append({"path": exp_p, "crc32": live_spc_crc, "sha256": live_spc_sha})

        live_hours.append({
            "hour": h,
            "src": canonical_src,
            "wlev_text": live_wlev,
            "input_fp": live_inp_fp,
            "parent_mat_sha256": live_ref_sha,
            "wind": {
                "format": "mcgrd",
                "path": wbin,
                "bytes": w_rec["artifact_bytes"],
                "crc32": w_rec["artifact_crc32"],
                "sha256": w_rec["artifact_sha256"],
            },
            "spcs": live_spcs,
        })

    live_kit_fp = _compute_kit_fingerprint(pkg_sums_sha, serial_sha, val_sha, base_rec["artifact_sha256"], live_hours)
    if info.get("kit_fingerprint") != live_kit_fp:
        raise CustodyError("parent_kit.json kit_fingerprint does not match recomputed live kit fingerprint")
    return info, pkg_root_abs, pdir, hours, custody, live_hours


def run_cli_hour(cli_exe, m, work_root, out_dir, shared, kit_root, keep_spec=False):
    """Run one standalone CLI hour in an isolated copy-only scratch directory confined under kit_root."""
    rd = os.path.join(work_root, f"cli_{m['hour']}")
    keep = os.path.join(out_dir, f"cli_{m['hour']}.mat")
    keep_sp = os.path.join(out_dir, f"cli_{m['hour']}.spec")
    assert_confined_no_symlinks(kit_root, work_root)
    assert_confined_no_symlinks(kit_root, rd)
    assert_confined_no_symlinks(kit_root, out_dir)
    assert_confined_no_symlinks(kit_root, keep)
    if keep_spec:
        assert_confined_no_symlinks(kit_root, keep_sp)
    inp_path = os.path.join(m["src"], "INPUT")
    if os.path.islink(inp_path) or not os.path.isfile(inp_path):
        raise CustodyError(f"missing or symlinked INPUT: {inp_path}")
    with open(inp_path, "r", encoding="ascii") as f:
        deck_txt = f.read()
    prep(m["src"], rd, deck_txt, shared, scratch_root=kit_root)
    try:
        t0 = time.monotonic()
        p = subprocess.run([cli_exe], cwd=rd, capture_output=True, text=True, env=dict(os.environ, LC_ALL="C"), timeout=900)
        dt = time.monotonic() - t0
        mat = os.path.join(rd, "parent.mat")
        if os.path.isfile(mat) and not os.path.islink(mat):
            _copy_regular_file(mat, keep, dst_root=kit_root)
        if keep_spec:
            sp_f = os.path.join(rd, "takeoffs.spec")
            if os.path.isfile(sp_f) and not os.path.islink(sp_f):
                _copy_regular_file(sp_f, keep_sp, dst_root=kit_root)
        swg = [ln for ln in p.stdout.splitlines() + p.stderr.splitlines() if ln.startswith("SWG:")][:3]
        return {"hour": m["hour"], "rc": p.returncode, "wall_s": dt, "swg": swg,
                "norm_end": os.path.isfile(os.path.join(rd, "norm_end"))}
    finally:
        _safe_rmtree(kit_root, rd)


def drive(a):
    kit = os.path.abspath(a.kit)
    build = os.path.abspath(a.build)
    pkg_root_cli, exp_sums = resolve_cli_pkg_and_pin(
        getattr(a, "pkg_root", None), getattr(a, "expect_sums_sha256", None)
    )
    # A5: Validate result destination BEFORE any write or try/finally execution!
    res_path = _validate_external_dest_path(a.result, pkg_root=pkg_root_cli, kit_root=kit)

    info, pkg_root, pdir, hours, custody_before, live_hours = verify_staged_kit_for_drive(
        kit, build, pkg_root=pkg_root_cli, expected_sums_sha256=exp_sums
    )

    out = os.path.join(kit, "out")
    _safe_rmtree(kit, out)
    _safe_makedirs(kit, out)
    work_root = os.path.join(kit, "work")
    _safe_makedirs(kit, work_root)

    hetero = bool(getattr(a, "heterogeneous_wlev", False))
    wind_fmt = getattr(a, "wind_format", "mcgrd")
    want_spec = bool(getattr(a, "specout", False))
    req_exec = getattr(a, "executor", "") or ""
    req_prep = int(getattr(a, "prep_threads", 0) or 0)
    raw_mt = getattr(a, "max_tile", 1)
    max_tile_val = "auto" if str(raw_mt) == "auto" else int(raw_mt)

    hour_loc_copies = {}
    union_loc_path = None
    proj_pair = None
    if want_spec:
        loc_dir = os.path.join(kit, "locs")
        _safe_rmtree(kit, loc_dir)
        _safe_makedirs(kit, loc_dir)
        union_txt = build_union_takeoffs_loc([m["src"] for m in live_hours])
        union_loc_path = os.path.join(loc_dir, "union_takeoffs.loc")
        _atomic_write_text(kit, union_loc_path, union_txt, encoding="ascii")
        for m in live_hours:
            dst_loc = os.path.join(loc_dir, f"{m['hour']}_takeoffs.loc")
            _copy_regular_file(os.path.join(m["src"], "takeoffs.loc"), dst_loc, dst_root=kit)
            hour_loc_copies[m["hour"]] = dst_loc
            deck_i = open(os.path.join(m["src"], "INPUT"), "r", encoding="ascii").read()
            pp = parse_proj_from_deck(deck_i)
            if proj_pair is None:
                proj_pair = pp
            elif pp != proj_pair:
                raise CustodyError(f"hour {m['hour']}: PROJ {pp!r} differs from base {proj_pair!r}")

    inpgrid_winds = {}
    if wind_fmt == "inpgrid":
        for m in live_hours:
            raw_w = parse_wind_dat_to_inpgrid_f32(os.path.join(m["src"], "wind.dat"))
            wp = os.path.join(kit, "winds", f"{m['hour']}_inpgrid.f32")
            _atomic_write_bytes_excl(wp, raw_w, root_dir=kit)
            wb, wc = g.crc32_file(wp)
            inpgrid_winds[m["hour"]] = {"format": "inpgrid", "path": wp, "bytes": wb, "crc32": wc}

    res = {
        "exe": os.path.join(build, "swg-serve"),
        "affinity": sorted(os.sched_getaffinity(0)),
        "pkg_root": pkg_root,
        "pkg_sums_sha256": custody_before["sha256sums_sha256"],
        "kit_realpath": os.path.realpath(kit),
        "kit_fingerprint": info["kit_fingerprint"],
        "custody_before_ok": True,
        "specout_enabled": want_spec,
        "wind_format": wind_fmt,
        "heterogeneous_wlev": hetero,
    }
    try:
        env_extra = {"SWG_SERVE_CUDA_SYNC": a.cuda_sync} if a.cuda_sync else None
        srv = g.ServeClient(res["exe"], [kit], backend="cuda", env_extra=env_extra)
        try:
            load_req = {
                "op": "load_stage21", "name": "parent",
                "capsule": os.path.join(kit, "caps", "parent_base.0001.swgc"),
                "streams": a.streams, "max_tile": max_tile_val, "roi": {"qty": [q[1] for q in QTY]},
            }
            if hetero:
                load_req["heterogeneous_wlev"] = True
            if req_exec:
                load_req["executor"] = req_exec
            if req_prep > 0:
                load_req["prep_threads"] = req_prep
            if want_spec:
                load_req["specout"] = {
                    "points_file": union_loc_path, "freq_kind": "abs",
                    "projid": proj_pair[0], "projnr": proj_pair[1],
                }
            t0 = time.monotonic()
            res["load"] = srv.must(load_req)
            res["load_wall_s"] = time.monotonic() - t0
            st_before = srv.must({"op": "stats"})
            # A7: Build solve payload exclusively from live-derived manifest-verified live_hours!
            hrs = []
            for m in live_hours:
                wobj = inpgrid_winds[m["hour"]] if wind_fmt == "inpgrid" else {
                    "format": m["wind"]["format"], "path": m["wind"]["path"],
                    "bytes": m["wind"]["bytes"], "crc32": m["wind"]["crc32"],
                }
                hobj = {
                    "label": m["hour"], "wlev": float(m["wlev_text"]), "wind": wobj,
                    "bnd": {"spc_paths": [x["path"] for x in m["spcs"]], "crc32s": [x["crc32"] for x in m["spcs"]]},
                    "output": os.path.join(out, f"serve_{m['hour']}.mat"),
                }
                if want_spec:
                    hobj["specout_out"] = os.path.join(out, f"serve_{m['hour']}.spec")
                    hobj["specout_points_file"] = hour_loc_copies[m["hour"]]
                hrs.append(hobj)
            t0 = time.monotonic()
            res["run"] = srv.must({"op": "run_stage21", "name": "parent", "hours": hrs, "job": "parent12"})
            res["run_wall_s"] = time.monotonic() - t0
            st_after = srv.must({"op": "stats"})
            res["run_device_allocs_delta"] = st_after["device_allocs"] - st_before["device_allocs"]
        finally:
            res["serve_close_rc"] = srv.close()

        # Seal exact serve output MAT-5 (and optional SPECOUT) digests in res for zero-trust score binding (A8).
        serve_shas = {}
        serve_spec_shas = {}
        for h in hours:
            sp = os.path.join(out, f"serve_{h}.mat")
            assert_confined_no_symlinks(kit, sp, must_exist=True)
            serve_shas[h] = g.ev.sha256_file(sp)
            if want_spec:
                ss = os.path.join(out, f"serve_{h}.spec")
                assert_confined_no_symlinks(kit, ss, must_exist=True)
                serve_spec_shas[h] = g.ev.sha256_file(ss)
        res["serve_mat_sha256"] = serve_shas
        if want_spec:
            res["serve_spec_sha256"] = serve_spec_shas

        # Standalone release CLI runs (using live-derived canonical src per hour!).
        cli = os.path.join(build, "host", "swangpu")
        shared = os.path.join(pdir, "shared_parent")
        res["cli"] = []
        cli_shas = {}
        cli_spec_shas = {}
        t_all = time.monotonic()
        for m in live_hours:
            rec = run_cli_hour(cli, m, work_root, out, shared, kit_root=kit, keep_spec=want_spec)
            res["cli"].append(rec)
            cp = os.path.join(out, f"cli_{m['hour']}.mat")
            if os.path.exists(cp):
                assert_confined_no_symlinks(kit, cp, must_exist=True)
                cli_shas[m["hour"]] = g.ev.sha256_file(cp)
            if want_spec:
                cs = os.path.join(out, f"cli_{m['hour']}.spec")
                if os.path.exists(cs):
                    assert_confined_no_symlinks(kit, cs, must_exist=True)
                    cli_spec_shas[m["hour"]] = g.ev.sha256_file(cs)
        res["cli_total_wall_s"] = time.monotonic() - t_all
        res["cli_mat_sha256"] = cli_shas
        if want_spec:
            res["cli_spec_sha256"] = cli_spec_shas

        # A5: Verify post-custody before sealing result JSON, write atomically via O_EXCL+replace INSIDE try,
        # then re-verify post-custody in finally AFTER ALL writes!
        custody_pre_write = _check_post_custody(pkg_root, custody_before, exp_sums, "drive()")
        res["custody_after_ok"] = True
        res["custody_files_checked"] = custody_pre_write["files_checked"]
        _atomic_write_bytes_excl(res_path, (json.dumps(res, indent=1) + "\n").encode("utf-8"))
    finally:
        # ALWAYS verify frozen package custody AFTER ALL writes, even on error (A5).
        _check_post_custody(pkg_root, custody_before, exp_sums, "drive()")


def _score_impl(a, expected_serial_sha=None):
    """Zero-trust scorer (A5+A6+A8): pre-try destination confinement, CLI-only pin, global inode uniqueness, live kit_fingerprint."""
    kit = os.path.abspath(a.kit)
    res_path = os.path.abspath(a.result)
    cli_pkg_root = getattr(a, "pkg_root", None)
    cli_exp_sums = getattr(a, "expect_sums_sha256", None)

    # A5: Validate score --out confinement BEFORE entering try/error handling!
    # An unsafe destination (inside pkg, symlink ancestor/leaf, dir, or kit artifact) prints to stderr ONLY and writes ZERO files!
    cand_pkg = (
        os.path.abspath(cli_pkg_root) if cli_pkg_root is not None
        else (os.path.abspath(default_pkg_root()) if os.environ.get("SWG_DATA") else None)
    )
    try:
        out_path = _validate_external_dest_path(a.out, pkg_root=cand_pkg, kit_root=kit, forbidden_paths=(res_path,))
    except CustodyError as exc:
        sys.stderr.write(f"ERROR: unsafe score --out refused without writing: {exc}\n")
        return 1

    custody_errors = []
    info = {}
    res = {}
    serial_sha = None
    pkg_sums_sha = None
    pkg_root = None
    exp_sums = None
    custody_live = None
    hours_list = []
    val_sha = None
    live_base_cap_sha = None

    try:
        # A6: Resolve package root & manifest pin strictly from caller CLI args (NEVER kit.json!).
        pkg_root, exp_sums = resolve_cli_pkg_and_pin(cli_pkg_root, cli_exp_sums)
        assert_not_inside(out_path, pkg_root)

        _assert_no_symlink_ancestors_to_root(kit)
        if not os.path.isdir(kit):
            raise CustodyError(f"kit directory missing: {kit}")
        assert_disjoint_roots(kit, pkg_root)
        _assert_no_symlink_ancestors_to_root(res_path)
        if not os.path.isfile(res_path):
            raise CustodyError(f"result JSON missing or non-regular: {res_path}")

        kit_json = os.path.join(kit, "parent_kit.json")
        assert_confined_no_symlinks(kit, kit_json, must_exist=True)
        info = g.ev.load_strict(kit_json)
        res = g.ev.load_strict(res_path)
        if not isinstance(info, dict):
            raise CustodyError("parent_kit.json is not a JSON object")
        if not isinstance(res, dict):
            raise CustodyError("result JSON is not a JSON object")

        serial = os.path.abspath(a.serial_exe)
        _assert_no_symlink_ancestors_to_root(serial)
        if not os.path.isfile(serial):
            raise CustodyError(f"serial oracle missing or non-regular: {serial}")
        want_serial_sha = expected_serial_sha if expected_serial_sha is not None else g.pinned_sha()
        serial_sha = g.ev.sha256_file(serial)
        if serial_sha != want_serial_sha:
            raise CustodyError(f"serial oracle SHA-256 mismatch: {serial_sha} != {want_serial_sha}")

        custody_live = verify_pkg_custody(pkg_root, expected_sums_sha256=exp_sums)
        pkg_sums_sha = custody_live["sha256sums_sha256"]
        manifest_hours = custody_live["hours"]

        # Bind parent_kit.json and result.json strictly to the CLI-verified package, pinned serial, and kit.
        if info.get("custody_verified") is not True:
            custody_errors.append("parent_kit.json custody_verified != True")
        if info.get("pkg_root") != pkg_root:
            custody_errors.append(f"parent_kit.json pkg_root {info.get('pkg_root')!r} != caller pkg_root {pkg_root!r}")
        if res.get("pkg_root") != pkg_root:
            custody_errors.append(f"result.json pkg_root {res.get('pkg_root')!r} != caller pkg_root {pkg_root!r}")
        if info.get("serial_sha256") != serial_sha:
            custody_errors.append("parent_kit.json serial_sha256 mismatch")
        if info.get("pkg_sums_sha256") != pkg_sums_sha:
            custody_errors.append("parent_kit.json pkg_sums_sha256 mismatch")
        if res.get("pkg_sums_sha256") != pkg_sums_sha:
            custody_errors.append("result.json pkg_sums_sha256 mismatch")
        if info.get("kit_realpath") != os.path.realpath(kit) or res.get("kit_realpath") != os.path.realpath(kit):
            custody_errors.append("kit_realpath mismatch between kit, parent_kit.json, and result.json")
        if (not isinstance(info.get("kit_fingerprint"), str) or not _HEX64_RE.match(info["kit_fingerprint"]) or
                res.get("kit_fingerprint") != info["kit_fingerprint"]):
            custody_errors.append("kit_fingerprint missing, malformed, or mismatched")
        if res.get("custody_before_ok") is not True or res.get("custody_after_ok") is not True:
            custody_errors.append("result.json custody_before_ok/custody_after_ok not True")

        val_sha = info.get("val_exe_sha256")
        if not isinstance(val_sha, str) or not _HEX64_RE.match(val_sha):
            custody_errors.append("parent_kit.json val_exe_sha256 missing or malformed")
            val_sha = None
        elif getattr(a, "build", None) is not None:
            val_exe = os.path.join(os.path.abspath(a.build), "val", "host", "swangpu")
            _assert_no_symlink_ancestors_to_root(val_exe)
            if not os.path.isfile(val_exe):
                custody_errors.append(f"capture binary missing or non-regular: {val_exe}")
            elif g.ev.sha256_file(val_exe) != val_sha:
                custody_errors.append("parent_kit.json val_exe_sha256 does not match build/val/host/swangpu")
        base_cap_expected = info.get("base_capsule_sha256")
        if not isinstance(base_cap_expected, str) or not _HEX64_RE.match(base_cap_expected):
            custody_errors.append("parent_kit.json base_capsule_sha256 missing or malformed")
            base_cap_expected = None

        raw_hours = info.get("hours")
        if not isinstance(raw_hours, list) or any(not isinstance(m, dict) for m in raw_hours):
            custody_errors.append("parent_kit.json hours list malformed")
            info_hours = []
        else:
            info_hours = [m.get("hour") for m in raw_hours]
        if info_hours != manifest_hours:
            custody_errors.append(f"parent_kit.json hours != manifest hours ({info_hours} vs {manifest_hours})")
        hours_list = manifest_hours

        # Verify live base capsule + sidecar against manifest-verified h01 deck.
        if val_sha is not None and base_cap_expected is not None and hours_list:
            pdir0 = custody_live["parents_dir"]
            shared0 = os.path.join(pdir0, "shared_parent")
            src0 = os.path.join(pdir0, hours_list[0])
            deck0 = open(os.path.join(src0, "INPUT"), "r", encoding="ascii").read()
            validate_parent_deck(deck0)
            base_fp = hour_input_fingerprint(src0, shared0, deck0, val_sha, pkg_sums_sha)
            base_cap_path = os.path.join(kit, "caps", "parent_base.0001.swgc")
            base_rec = derived_cache_valid(kit, base_cap_path, "base_capsule", base_fp, val_sha, pkg_sums_sha,
                                           _base_cap_opts(hours_list[0]))
            if base_rec is None or base_rec["artifact_sha256"] != base_cap_expected:
                custody_errors.append("staged base capsule custody sidecar or digest invalid at score time")
            else:
                live_base_cap_sha = base_rec["artifact_sha256"]
    except CustodyError as exc:
        custody_errors.append(str(exc))

    out_dir = os.path.join(kit, "out")
    hours, tot_c, tot_m = [], 0, 0
    req_spec = bool(getattr(a, "specout", False))
    raw_spec_flag = res.get("specout_enabled") if isinstance(res, dict) else None
    load_obj = res.get("load") if isinstance(res, dict) and isinstance(res.get("load"), dict) else {}
    run_obj = res.get("run") if isinstance(res, dict) and isinstance(res.get("run"), dict) else {}
    run_hours = run_obj.get("hours") if isinstance(run_obj.get("hours"), list) else []
    inferred_spec = (
        (type(load_obj.get("specout_points")) is int and load_obj.get("specout_points", 0) > 0) or
        isinstance(res.get("serve_spec_sha256"), dict) or isinstance(res.get("cli_spec_sha256"), dict) or
        any(isinstance(x, dict) and x.get("specout_out") for x in run_hours)
    )
    if raw_spec_flag is not None and type(raw_spec_flag) is not bool:
        custody_errors.append(f"result.json specout_enabled must be bool (got {type(raw_spec_flag).__name__})")
    if req_spec and raw_spec_flag is not True:
        custody_errors.append("result.json specout_enabled is not True (required by --specout)")
    if inferred_spec and raw_spec_flag is not True:
        custody_errors.append("result.json indicates SPECOUT run but specout_enabled is missing or false")
    want_spec = req_spec or (raw_spec_flag is True) or inferred_spec
    tot_spec_bytes, tot_spec_diffs = 0, 0
    cli_spec_all_zero = True
    ok_run = isinstance(res.get("run"), dict) and res["run"].get("ok") is True
    cli_ok = (isinstance(res.get("cli"), list) and len(res["cli"]) == len(hours_list) and len(hours_list) > 0 and
              all(isinstance(x, dict) and x.get("rc") == 0 and x.get("norm_end") is True for x in res["cli"]) and
              [x.get("hour") for x in res["cli"]] == hours_list)
    cli_all_zero_diffs = True

    if custody_live is not None:
        pdir = custody_live["parents_dir"]
        shared = os.path.join(pdir, "shared_parent")
        raw_hours = info.get("hours") if isinstance(info.get("hours"), list) else []
        info_by_hour = {m["hour"]: m for m in raw_hours if isinstance(m, dict) and "hour" in m}
        serve_shas = res.get("serve_mat_sha256", {}) if isinstance(res.get("serve_mat_sha256"), dict) else {}
        cli_shas = res.get("cli_mat_sha256", {}) if isinstance(res.get("cli_mat_sha256"), dict) else {}
        serve_spec_shas = res.get("serve_spec_sha256", {}) if isinstance(res.get("serve_spec_sha256"), dict) else {}
        cli_spec_shas = res.get("cli_spec_sha256", {}) if isinstance(res.get("cli_spec_sha256"), dict) else {}
        if set(serve_shas.keys()) != set(hours_list):
            custody_errors.append("result.json serve_mat_sha256 hour keys do not match manifest hours")
        if set(cli_shas.keys()) != set(hours_list):
            custody_errors.append("result.json cli_mat_sha256 hour keys do not match manifest hours")
        if want_spec:
            if set(serve_spec_shas.keys()) != set(hours_list):
                custody_errors.append("result.json serve_spec_sha256 hour keys do not match manifest hours")
            if set(cli_spec_shas.keys()) != set(hours_list):
                custody_errors.append("result.json cli_spec_sha256 hour keys do not match manifest hours")

        # A8: Global inode uniqueness + st_nlink == 1 check across ALL hours AND ALL roles (serial_ref, serve, cli)!
        seen_inodes = {}
        alias_errs_by_hour = {h: [] for h in hours_list}
        for h in hours_list:
            rd = os.path.join(kit, "ser", h)
            role_paths = [
                ("serial_ref", os.path.join(rd, "parent.mat")),
                ("serve", os.path.join(out_dir, f"serve_{h}.mat")),
                ("cli", os.path.join(out_dir, f"cli_{h}.mat")),
            ]
            if want_spec:
                role_paths.extend([
                    ("serial_spec", os.path.join(rd, "takeoffs.spec")),
                    ("serve_spec", os.path.join(out_dir, f"serve_{h}.spec")),
                    ("cli_spec", os.path.join(out_dir, f"cli_{h}.spec")),
                ])
            for role, p in role_paths:
                role_id = f"{role}:{h}"
                try:
                    assert_confined_no_symlinks(kit, p, must_exist=True)
                    st = os.lstat(p)
                    if not stat.S_ISREG(st.st_mode):
                        raise CustodyError(f"{role_id}: non-regular output file")
                    ino_key = (st.st_dev, st.st_ino)
                    if ino_key in seen_inodes:
                        msg = f"{role_id}: inode alias with {seen_inodes[ino_key]}"
                        alias_errs_by_hour[h].append(msg)
                        custody_errors.append(msg)
                    else:
                        seen_inodes[ino_key] = role_id
                    if st.st_nlink != 1:
                        msg = f"{role_id}: hardlink alias detected (st_nlink={st.st_nlink} != 1)"
                        alias_errs_by_hour[h].append(msg)
                        custody_errors.append(msg)
                except CustodyError as exc:
                    alias_errs_by_hour[h].append(str(exc))
                    custody_errors.append(str(exc))

        live_hour_records = []
        for h in hours_list:
            # Always derive canonical paths strictly from kit & verified manifest (NEVER trust arbitrary paths in JSON!).
            rd = os.path.join(kit, "ser", h)
            ref_p = os.path.join(rd, "parent.mat")
            srv_p = os.path.join(out_dir, f"serve_{h}.mat")
            cli_p = os.path.join(out_dir, f"cli_{h}.mat")
            src = os.path.join(pdir, h)
            m = info_by_hour.get(h, {})
            if m.get("ref") != ref_p:
                custody_errors.append(f"{h}: parent_kit.json ref {m.get('ref')!r} != canonical {ref_p!r}")
            if m.get("src") != src:
                custody_errors.append(f"{h}: parent_kit.json src {m.get('src')!r} != canonical {src!r}")

            hour_err = list(alias_errs_by_hour[h])
            live_wlev = None
            try:
                deck = open(os.path.join(src, "INPUT"), "r", encoding="ascii").read()
                validate_parent_deck(deck)
                live_wlev = set_level(deck)
                if m.get("wlev_text") != live_wlev:
                    raise CustodyError(f"{h}: parent_kit.json wlev_text {m.get('wlev_text')!r} != live {live_wlev!r}")

                inp_fp = hour_input_fingerprint(src, shared, deck, serial_sha, pkg_sums_sha)
                if m.get("input_fp") != inp_fp:
                    raise CustodyError(f"{h}: parent_kit.json input_fp mismatch")
                if not parent_mat_cache_valid(rd, inp_fp, serial_sha, pkg_sums_sha, kit_root=kit, require_spec=want_spec):
                    raise CustodyError(f"{h}: serial parent.mat/takeoffs.spec custody sidecar missing or invalid")
                live_ref_sha = g.ev.sha256_file(ref_p)
                if m.get("parent_mat_sha256") != live_ref_sha:
                    raise CustodyError(
                        f"{h}: live serial parent.mat digest differs from staged parent_kit.json parent_mat_sha256"
                    )

                if val_sha is not None:
                    if "STAT 50" not in deck:
                        raise CustodyError(f"{h}: 'STAT 50' not in deck")
                    deck_stat1 = deck.replace("STAT 50", "STAT 1")
                    wind_fp = hour_input_fingerprint(src, shared, deck_stat1, val_sha, pkg_sums_sha)
                    wbin = os.path.join(kit, "winds", f"{h}_mcgrd.f32")
                    w_rec = derived_cache_valid(kit, wbin, "wind_mcgrd", wind_fp, val_sha, pkg_sums_sha,
                                                _wind_cap_opts(h))
                    m_wind = m.get("wind") if isinstance(m.get("wind"), dict) else {}
                    if w_rec is None or m_wind.get("sha256") != w_rec["artifact_sha256"]:
                        raise CustodyError(f"{h}: staged wind custody sidecar or digest invalid at score time")
                    live_wind_sha = w_rec["artifact_sha256"]
                else:
                    live_wind_sha = None

                if not alias_errs_by_hour[h]:
                    if serve_shas.get(h) != g.ev.sha256_file(srv_p):
                        raise CustodyError(f"{h}: serve MAT digest does not match result.json serve_mat_sha256")
                    if cli_shas.get(h) != g.ev.sha256_file(cli_p):
                        raise CustodyError(f"{h}: cli MAT digest does not match result.json cli_mat_sha256")
                    if want_spec:
                        srv_sp = os.path.join(out_dir, f"serve_{h}.spec")
                        cli_sp = os.path.join(out_dir, f"cli_{h}.spec")
                        if serve_spec_shas.get(h) != g.ev.sha256_file(srv_sp):
                            raise CustodyError(f"{h}: serve SPECOUT digest does not match result.json serve_spec_sha256")
                        if cli_spec_shas.get(h) != g.ev.sha256_file(cli_sp):
                            raise CustodyError(f"{h}: cli SPECOUT digest does not match result.json cli_spec_sha256")

                if live_wind_sha is not None:
                    live_hour_records.append({
                        "hour": h,
                        "wlev_text": live_wlev,
                        "input_fp": inp_fp,
                        "parent_mat_sha256": live_ref_sha,
                        "wind": {"sha256": live_wind_sha},
                    })
            except CustodyError as exc:
                hour_err.append(str(exc))
                custody_errors.append(str(exc))

            if hour_err:
                cli_all_zero_diffs = False
                hours.append({"hour": h, "wlev": live_wlev if live_wlev is not None else m.get("wlev_text"),
                              "serve_compared": 0, "serve_bit_diffs": 0,
                              "serve_notes": hour_err, "cli_bit_diffs": 0, "cli_compared": 0})
                continue

            c, mm, notes = g.mat_compare(srv_p, ref_p, QTY)
            notes = [n for n in notes if not n.startswith("unexpected vars")]
            cli_vars = g.load_mat5(cli_p)
            cli_qty = ([("XP", "XP", "Xp"), ("YP", "YP", "Yp")] + list(QTY)) if ("Xp" in cli_vars and "Yp" in cli_vars) else QTY
            cc, cm, _ = g.mat_compare(cli_p, ref_p, cli_qty)
            if cm != 0 or cc <= 0:
                cli_all_zero_diffs = False
            hrec = {"hour": h, "wlev": live_wlev, "serve_compared": c, "serve_bit_diffs": mm,
                    "serve_notes": notes, "cli_bit_diffs": cm, "cli_compared": cc}
            if want_spec:
                ref_sp = os.path.join(rd, "takeoffs.spec")
                srv_sp = os.path.join(out_dir, f"serve_{h}.spec")
                cli_sp = os.path.join(out_dir, f"cli_{h}.spec")
                sb_got, sb_ref, s_diffs, s_first = compare_specout_bytes(srv_sp, ref_sp)
                cb_got, cb_ref, c_diffs, _ = compare_specout_bytes(cli_sp, ref_sp)
                if c_diffs != 0 or cb_got <= 0 or cb_got != cb_ref:
                    cli_spec_all_zero = False
                hrec.update({
                    "serve_spec_bytes": sb_got, "ref_spec_bytes": sb_ref,
                    "serve_spec_byte_diffs": s_diffs, "serve_spec_first_diff": s_first,
                    "cli_spec_byte_diffs": c_diffs,
                })
                tot_spec_bytes += sb_ref
                tot_spec_diffs += s_diffs
            hours.append(hrec)
            tot_c += c
            tot_m += mm

        # A8: Recompute live kit_fingerprint from live verified records and verify against BOTH parent_kit.json and result.json!
        if (val_sha is not None and live_base_cap_sha is not None and
                len(live_hour_records) == len(hours_list) and len(hours_list) > 0):
            live_kit_fp = _compute_kit_fingerprint(pkg_sums_sha, serial_sha, val_sha, live_base_cap_sha,
                                                   live_hour_records)
            if info.get("kit_fingerprint") != live_kit_fp or res.get("kit_fingerprint") != live_kit_fp:
                custody_errors.append(
                    "recomputed live kit_fingerprint does not match parent_kit.json and result.json"
                )

    custody_ok = len(custody_errors) == 0 and custody_live is not None and len(hours_list) > 0
    serve_s = res.get("run_wall_s", 0.0)
    cli_s = res.get("cli_total_wall_s", 0.0)
    spec_ok = (not want_spec) or (res.get("run_device_allocs_delta") == 0 and tot_spec_diffs == 0 and
                                  tot_spec_bytes > 0 and cli_spec_all_zero and
                                  all(x.get("serve_spec_bytes", 0) > 0 for x in hours))
    passed = (ok_run and custody_ok and cli_ok and cli_all_zero_diffs and spec_ok and tot_m == 0 and tot_c > 0 and
              len(hours) == len(hours_list) and all(x["serve_compared"] > 0 for x in hours))
    rep = {
        "pass": passed,
        "custody_ok": custody_ok,
        "custody_errors": custody_errors,
        "hours": len(hours),
        "compared_floats": tot_c,
        "bit_diffs": tot_m,
        "specout_enabled": want_spec,
        "specout_compared_bytes": tot_spec_bytes,
        "specout_byte_diffs": tot_spec_diffs,
        "cli_ok": cli_ok and cli_all_zero_diffs and (not want_spec or cli_spec_all_zero),
        "serve_load_s": res.get("load_wall_s"),
        "serve_run_12h_s": serve_s,
        "cli_12x_s": cli_s,
        "speedup_run_vs_cli": (cli_s / serve_s) if serve_s else None,
        "speedup_load_plus_run_vs_cli": (cli_s / (serve_s + res.get("load_wall_s", 0.0))) if serve_s else None,
        "serve_phase_us": {k: res.get("run", {}).get(k) for k in ("table_builds", "tables_us", "rebind_us", "forcing_us",
                                                                   "stage_us", "solve_us", "roi_mat_us", "specout_us",
                                                                   "write_us")},
        "per_hour": hours,
        "serial_sha256": serial_sha,
        "pkg_sums_sha256": pkg_sums_sha,
        "cli_swg": res.get("cli", [{}])[0].get("swg") if res.get("cli") else None,
    }
    # A5: Atomic O_CREAT|O_EXCL|O_NOFOLLOW + os.replace() BEFORE final post-custody check (never follows hardlinks!).
    _atomic_write_bytes_excl(out_path, (json.dumps(rep, indent=1) + "\n").encode("utf-8"))
    if custody_live is not None:
        _check_post_custody(pkg_root, custody_live, exp_sums, "score()")
    print(json.dumps({k: rep[k] for k in rep if k not in ("per_hour",)}, indent=1))
    return 0 if rep["pass"] else 1


def score(a):
    return _score_impl(a)


# ------------------------------------------------------------------ self-contained D-FIX-F1 + A4-A8 selftest
def _chmod_tree_ro(path):
    for root, dirs, files in os.walk(path, topdown=False, followlinks=False):
        for fn in files:
            p = os.path.join(root, fn)
            if not os.path.islink(p):
                os.chmod(p, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
        for dn in dirs:
            p = os.path.join(root, dn)
            if not os.path.islink(p):
                os.chmod(p, stat.S_IRUSR | stat.S_IXUSR | stat.S_IRGRP | stat.S_IXGRP | stat.S_IROTH | stat.S_IXOTH)
    os.chmod(path, stat.S_IRUSR | stat.S_IXUSR | stat.S_IRGRP | stat.S_IXGRP | stat.S_IROTH | stat.S_IXOTH)


def _chmod_tree_rw(path):
    if not os.path.exists(path):
        return
    os.chmod(path, 0o755)
    for root, dirs, files in os.walk(path, topdown=True, followlinks=False):
        for dn in dirs:
            p = os.path.join(root, dn)
            if not os.path.islink(p):
                os.chmod(p, 0o755)
        for fn in files:
            p = os.path.join(root, fn)
            if not os.path.islink(p):
                os.chmod(p, 0o644)


def _write_tiny_mat5(path, val):
    """Write a minimal valid MATLAB v5 .mat file containing the 5 QTY float32 1x1 arrays for score selftests."""
    def pad8(b):
        rem = len(b) % 8
        return b + (b"\x00" * (8 - rem) if rem else b"")

    def tag(dtype, payload):
        return struct.pack("<II", dtype, len(payload)) + pad8(payload)

    body = bytearray()
    for _, _, mname in QTY:
        # miMATRIX (14): array flags (miUINT32=6), dims (miINT32=5), name (miINT8=1), real data (miSINGLE=7)
        flags = tag(6, struct.pack("<II", 7, 0))  # mxSINGLE_CLASS = 7
        dims = tag(5, struct.pack("<ii", 1, 1))
        name = tag(1, mname.encode("ascii"))
        data = tag(7, struct.pack("<f", float(val)))
        inner = flags + dims + name + data
        body += struct.pack("<II", 14, len(inner)) + inner
    hdr = b"MATLAB 5.0 MAT-file, swg selftest".ljust(116, b" ") + b"\x00" * 8 + struct.pack("<H", 0x0100) + b"IM"
    with open(path, "wb") as f:
        f.write(hdr + bytes(body))


def _synth_deck(wlev):
    return (
        "PROJ 'reef-parent' 'P001'\n"
        "SET NAUTICAL\n"
        f"SET LEVEL {wlev}\n"
        "SET DEPMIN 0.05\n"
        "MODE STATIONARY TWODIMENSIONAL\n"
        "COORDINATES SPHERICAL CCM\n"
        "CGRID REGULAR -17.3 27.78 0 1.45 0.97 290 194 CIRCLE 36 0.04 0.5 30\n"
        "INPGRID BOTTOM REGULAR -17.3 27.78 0 290 194 0.005 0.005 EXCEPTION -999\n"
        "READINP BOTTOM 1 '../shared_parent/bottom.bot' 4 0 FREE\n"
        "INPGRID WIND REGULAR -17.3 27.78 0 29 20 0.05 0.05\n"
        "READINP WIND 1 'wind.dat' 4 0 FREE\n"
        "BOUNDSPEC SIDE W CONSTANT FILE 'edge-W.spec' 1\n"
        "BOUNDSPEC SIDE N CONSTANT FILE 'edge-N.spec' 1\n"
        "BOUNDSPEC SIDE E CONSTANT FILE 'edge-E.spec' 1\n"
        "BOUNDSPEC SIDE S CONSTANT FILE 'edge-S.spec' 1\n"
        "GEN3 WESTHUYSEN\n"
        "BREAKING CONSTANT 1.0 0.73\n"
        "FRICTION JONSWAP 0.067\n"
        "OFF QUADRUPL\n"
        "TRIADS\n"
        "PROP BSBT\n"
        "NUMERIC STOPC 0.02 0.02 0.02 98.0 STAT 50\n"
        "BLOCK 'COMPGRID' NOHEAD 'parent.mat' LAYOUT 3 XP YP DEPTH HSIGN RTP DIR DSPR\n"
        "POINTS 'history' FILE 'takeoffs.loc'\n"
        "SPECOUT 'history' SPEC2D ABS 'takeoffs.spec'\n"
        "COMPUTE\n"
        "STOP\n"
    )


def _make_synth_pkg(pkg_root):
    pdir = os.path.join(pkg_root, PARENTS_REL_SUBDIR)
    shared = os.path.join(pdir, "shared_parent")
    os.makedirs(shared, exist_ok=True)
    with open(os.path.join(shared, "bottom.bot"), "w", encoding="ascii") as f:
        f.write("10.0 20.0 30.0\n")
    for h, wlev in (("h01_20260124T115340Z", "-0.612358"), ("h02_20251125T115351Z", "0.421000")):
        hd = os.path.join(pdir, h)
        os.makedirs(os.path.join(hd, "nestbnd", "martianez"), exist_ok=True)
        with open(os.path.join(hd, "INPUT"), "w", encoding="ascii") as f:
            f.write(_synth_deck(wlev))
        with open(os.path.join(hd, "wind.dat"), "w", encoding="ascii") as f:
            f.write(f"5.0 5.0 {h}\n")
        for e in EDGES:
            with open(os.path.join(hd, f"edge-{e}.spec"), "w", encoding="ascii") as f:
                f.write(f"EDGE-{e}-{h}\n")
        with open(os.path.join(hd, "takeoffs.loc"), "w", encoding="ascii") as f:
            f.write("-16.7500000000 28.0700000000\n-16.7450000000 28.0450000000\n")
        with open(os.path.join(hd, "takeoffs.spec"), "w", encoding="ascii") as f:
            f.write(f"SEALED-ORIGINAL-TAKEOFFS-SPEC-{h}\n")
        with open(os.path.join(hd, "nestbnd", "martianez", "edge-N-0-0.spc"), "w", encoding="ascii") as f:
            f.write(f"SEALED-NESTBND-{h}\n")
    rels = []
    for root, _, files in os.walk(pkg_root):
        for fn in files:
            if fn == "SHA256SUMS":
                continue
            rels.append(os.path.relpath(os.path.join(root, fn), pkg_root).replace("\\", "/"))
    rels.sort()
    sums_path = os.path.join(pkg_root, "SHA256SUMS")
    with open(sums_path, "w", encoding="utf-8") as f:
        for rel in rels:
            f.write(f"{g.ev.sha256_file(os.path.join(pkg_root, rel))}  {rel}\n")
    return len(rels), g.ev.sha256_file(sums_path)


def _write_fake_swan(path, mode, mat_template_path):
    """Write a tiny shell stub simulating SWAN writing takeoffs.spec + real valid MAT-5 parent.mat."""
    script = (
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        "test -r INPUT\n"
        "test -r ../shared_parent/bottom.bot\n"
        "test -r wind.dat\n"
        "test -r takeoffs.loc\n"
        "test ! -L INPUT\n"
        "test ! -L ../shared_parent\n"
        "test ! -L ../shared_parent/bottom.bot\n"
        "printf 'SWAN-OVERWRITE-%s\\n' \"$PWD\" > takeoffs.spec\n"
        f"cp {mat_template_path!r} parent.mat\n"
        "printf 'PRINT-OK\\n' > PRINT\n"
        "touch norm_end\n"
    )
    if mode == "val":
        script += "if [[ -n \"${SWG_CAPSULE:-}\" ]]; then printf 'SWGC-STUB-%s' \"$(grep '^SET LEVEL' INPUT)\" > \"${SWG_CAPSULE}.0001.swgc\"; fi\n"
    with open(path, "w", encoding="ascii") as f:
        f.write(script)
    os.chmod(path, 0o755)


def selftest():
    """Self-contained CPU-only D-FIX-F1 + Pass-1/Pass-2 A4-A8 regression suite (zero GPU, zero writes to $SWG_DATA)."""
    checks = []

    def check(name, cond, detail=""):
        checks.append((name, bool(cond), detail))
        if not cond:
            print(f"FAIL {name}: {detail}", flush=True)

    tmp = tempfile.mkdtemp(prefix="swg_parent_f1_selftest_")
    pkg_ro = os.path.join(tmp, "pkg_ro")
    pkg_tamper = os.path.join(tmp, "pkg_tamper")
    pkg_sym = os.path.join(tmp, "pkg_sym")
    pkg_unlisted = os.path.join(tmp, "pkg_unlisted")
    pkg_missing_manifest = os.path.join(tmp, "pkg_missing_manifest")
    try:
        mat_tpl = os.path.join(tmp, "tpl.mat")
        _write_tiny_mat5(mat_tpl, 2.5)
        mat_77 = os.path.join(tmp, "tpl77.mat")
        _write_tiny_mat5(mat_77, 77.0)

        # 1. Read-only (chmod -R a-w) synthetic package tree with SHA256SUMS.
        n_files, pkg_ro_sums = _make_synth_pkg(pkg_ro)
        _chmod_tree_ro(pkg_ro)
        c0 = verify_pkg_custody(pkg_ro, expected_sums_sha256=pkg_ro_sums)
        check("ro_pkg_custody_before", c0["files_checked"] == n_files and c0["files_ok"] == n_files and
              len(c0["hours"]) == 2)
        pdir_ro, hours_ro = c0["parents_dir"], c0["hours"]
        shared_ro = os.path.join(pdir_ro, "shared_parent")
        h0_src = os.path.join(pdir_ro, hours_ro[0])
        deck_full = open(os.path.join(h0_src, "INPUT"), "r", encoding="ascii").read()
        deck_stat1 = deck_full.replace("STAT 50", "STAT 1")

        # 2. All 4 prep callers on read-only source + simulated SWAN writes -> 0 symlinks, source 100% intact.
        kit1 = os.path.join(tmp, "kit1")
        os.makedirs(kit1, exist_ok=True)
        for label, dst, dtxt in (
            ("serial_stage", os.path.join(kit1, "ser", hours_ro[0]), deck_full),
            ("cap_base", os.path.join(kit1, "cap", "base"), deck_full),
            ("cap_wind", os.path.join(kit1, "cap", f"w_{hours_ro[0]}"), deck_stat1),
            ("cli_run", os.path.join(kit1, "work", f"cli_{hours_ro[0]}"), deck_full),
        ):
            prep(h0_src, dst, dtxt, shared_ro, scratch_root=kit1)
            assert_no_symlinks(dst)
            sp = os.path.join(os.path.dirname(dst), "shared_parent")
            assert_no_symlinks(sp)
            check(f"prep_{label}_no_outputs_staged",
                  not os.path.lexists(os.path.join(dst, "takeoffs.spec")) and
                  not os.path.lexists(os.path.join(dst, "parent.mat")) and
                  not os.path.lexists(os.path.join(dst, "nestbnd")))
            with open(os.path.join(dst, "takeoffs.spec"), "w", encoding="ascii") as f:
                f.write(f"MUTATED-{label}\n")
            with open(os.path.join(dst, "parent.mat"), "w", encoding="ascii") as f:
                f.write(f"MAT-{label}\n")
        assert_no_symlinks(kit1)
        c1 = verify_pkg_custody(pkg_ro, expected_sums_sha256=pkg_ro_sums)
        check("ro_pkg_custody_after_all4_callers", c1["per_file"] == c0["per_file"])

        # 3. A4 fail-first: paired '$' smuggling, ';'/'/' command chaining, '(', '&', '"', SWAN abbreviations, escapes, collisions ALL refused!
        for tag, bad_deck in (
            ("A4_paired_dollar_smuggle", deck_full + "$ label $ SPECO 'history' SPEC2D ABS '../paired.spec'\n"),
            ("A4_single_dollar_comment", deck_full + "$ trailing comment\n"),
            ("A4_bang_comment", deck_full + "! trailing comment\n"),
            ("A4_semicolon_chain", deck_full.replace("COMPUTE\n", "COMPUTE ; SPECO 'history' SPEC2D ABS '../semi.spec'\n")),
            ("A4_slash_chain", deck_full.replace("SET NAUTICAL\n", "SET NAUTICAL / SPECO 'history' SPEC2D ABS '../slash.spec'\n")),
            ("A4_paren_smuggle", deck_full + "(SPECO 'history' SPEC2D ABS '../paren.spec')\n"),
            ("A4_double_quote", deck_full.replace("'reef-parent'", '"reef-parent"')),
            ("A4_continuation_amp", deck_full.replace("SET NAUTICAL\n", "SET &\nNAUTICAL\n")),
            ("A4_escaped_quote", deck_full.replace("'takeoffs.spec'", "'takeoffs''x.spec'")),
            ("A4_unquoted_specout_decoy", deck_full.replace("'takeoffs.spec'", "wind.dat 'takeoffs.spec'")),
            ("A4_speco_escape", deck_full + "SPECO 'history' SPEC2D REL '../probe.spec'\n"),
            ("A4_spec_collision", deck_full + "SPEC 'history' SPEC2D ABS 'wind.dat'\n"),
            ("A4_bloc_escape", deck_full.replace("BLOCK ", "BLOC ").replace("'parent.mat'", "'../escape.mat'")),
            ("A4_table_escape", deck_full + "TABLE 'history' HEAD '../t.tab' HSIGN\n"),
            ("A4_hotfile_escape", deck_full + "HOTFILE '../leak.hot'\n"),
            ("A4_specout_escape", deck_full.replace("'takeoffs.spec'", "'../escape.spec'")),
            ("A4_specout_collides_wind", deck_full.replace("'takeoffs.spec'", "'wind.dat'")),
            ("A4_block_collides_loc", deck_full.replace("'parent.mat'", "'takeoffs.loc'")),
            ("A4_undeclared_readinp", deck_full.replace("'wind.dat'", "'rogue_wind.dat'")),
            ("A4_unclosed_quote", deck_full + "SPECOUT 'history' SPEC2D ABS 'unclosed\n"),
        ):
            threw = False
            try:
                prep(h0_src, os.path.join(kit1, "bad", tag), bad_deck, shared_ro, scratch_root=kit1)
            except CustodyError:
                threw = True
            check(f"refuse_{tag}", threw, "expected CustodyError")

        # 4. A5 fail-first: symlinked scratch ancestry (kit/ser -> sibling) & overlapping roots refused BEFORE any write!
        sibling = os.path.join(tmp, "outside_sibling")
        os.makedirs(sibling, exist_ok=True)
        sentinel = os.path.join(sibling, "sentinel.txt")
        with open(sentinel, "w", encoding="ascii") as f:
            f.write("DO-NOT-TOUCH\n")
        kit_link = os.path.join(tmp, "kit_link")
        os.makedirs(kit_link, exist_ok=True)
        os.symlink(sibling, os.path.join(kit_link, "ser"))
        threw_anc = False
        try:
            prep(h0_src, os.path.join(kit_link, "ser", hours_ro[0]), deck_full, shared_ro, scratch_root=kit_link)
        except CustodyError:
            threw_anc = True
        check("A5_refuse_symlinked_kit_ser_ancestor", threw_anc and os.listdir(sibling) == ["sentinel.txt"],
              f"sibling={os.listdir(sibling)}")
        threw_sp = False
        kit_sp_link = os.path.join(tmp, "kit_sp_link")
        os.makedirs(os.path.join(kit_sp_link, "work"), exist_ok=True)
        os.symlink(shared_ro, os.path.join(kit_sp_link, "work", "shared_parent"))
        try:
            prep(h0_src, os.path.join(kit_sp_link, "work", "cli_h01"), deck_full, shared_ro, scratch_root=kit_sp_link)
        except CustodyError:
            threw_sp = True
        check("A5_refuse_symlinked_shared_parent", threw_sp)
        threw_overlap = False
        try:
            assert_disjoint_roots(os.path.join(pkg_ro, "subkit"), pkg_ro)
        except CustodyError:
            threw_overlap = True
        check("A5_refuse_overlapping_kit_in_pkg", threw_overlap)

        # A5 fail-first: post-custody runs in finally even when a solver exits non-zero!
        pkg_err_fin = os.path.join(tmp, "pkg_err_fin")
        _, pkg_err_fin_sums = _make_synth_pkg(pkg_err_fin)
        bad_serial = os.path.join(tmp, "bad_serial_tamper.sh")
        tamper_target = os.path.join(pkg_err_fin, PARENTS_REL_SUBDIR, hours_ro[0], "takeoffs.spec")
        with open(bad_serial, "w", encoding="ascii") as f:
            f.write(f"#!/usr/bin/env bash\nprintf 'TAMPER-ON-ERR\\n' > {tamper_target!r}\nexit 1\n")
        os.chmod(bad_serial, 0o755)
        bad_serial_sha = g.ev.sha256_file(bad_serial)
        kit_fin = os.path.join(tmp, "kit_fin")
        stub_fin_build = os.path.join(tmp, "stub_fin_build")
        os.makedirs(os.path.join(stub_fin_build, "val", "host"), exist_ok=True)
        _write_fake_swan(os.path.join(stub_fin_build, "val", "host", "swangpu"), "val", mat_tpl)
        old_c = os.environ.get("SWG_CPUS")
        if not old_c:
            os.environ["SWG_CPUS"] = "0"
        fin_caught_custody = False
        try:
            _stage_impl(argparse.Namespace(kit=kit_fin, build=stub_fin_build, serial_exe=bad_serial,
                                           pkg_root=pkg_err_fin, expect_sums_sha256=pkg_err_fin_sums),
                        expected_serial_sha=bad_serial_sha)
        except CustodyError:
            fin_caught_custody = True
        except SystemExit:
            fin_caught_custody = False
        finally:
            if old_c is None:
                os.environ.pop("SWG_CPUS", None)
        check("A5_finally_post_custody_runs_on_solver_error", fin_caught_custody,
              "finally must raise CustodyError when source was tampered before solver failed")

        # 5. A6 fail-first: unlisted h99 dir, missing manifest file, missing alt pin, bad pin, & conflicting prod pin ALL refused!
        _, pkg_unlisted_sums = _make_synth_pkg(pkg_unlisted)
        shutil.copytree(os.path.join(pkg_unlisted, PARENTS_REL_SUBDIR, hours_ro[0]),
                        os.path.join(pkg_unlisted, PARENTS_REL_SUBDIR, "h99_unlisted"))
        threw_h99 = False
        try:
            verify_pkg_custody(pkg_unlisted, expected_sums_sha256=pkg_unlisted_sums)
        except CustodyError:
            threw_h99 = True
        check("A6_refuse_unlisted_h99_dir", threw_h99)

        _make_synth_pkg(pkg_missing_manifest)
        sums_m = os.path.join(pkg_missing_manifest, "SHA256SUMS")
        filtered = [ln for ln in open(sums_m) if "shared_parent/bottom.bot" not in ln]
        with open(sums_m, "w", encoding="utf-8") as f:
            f.writelines(filtered)
        sums_m_sha = g.ev.sha256_file(sums_m)
        threw_nobot = False
        try:
            verify_pkg_custody(pkg_missing_manifest, expected_sums_sha256=sums_m_sha)
        except CustodyError:
            threw_nobot = True
        check("A6_refuse_manifest_missing_bottom", threw_nobot)

        threw_pin = False
        try:
            verify_pkg_custody(pkg_ro, expected_sums_sha256="0" * 64)
        except CustodyError:
            threw_pin = True
        check("A6_refuse_wrong_manifest_pin", threw_pin)

        # A6 Pass-2 fail-first: alternate pkg_root without explicit pin MUST be refused!
        threw_nopin = False
        try:
            verify_pkg_custody(pkg_ro, expected_sums_sha256=None)
        except CustodyError:
            threw_nopin = True
        check("A6_refuse_alt_pkg_without_pin", threw_nopin)

        # A6 Pass-2 fail-first: explicit conflicting pin on canonical default prod root MUST be refused!
        fake_swg_data = os.path.join(tmp, "fake_swg_data")
        fake_prod_pkg = os.path.join(fake_swg_data, "cases", "canairy_real", "canairy_real_pkg")
        _, fake_prod_sums = _make_synth_pkg(fake_prod_pkg)
        old_swg_data = os.environ.get("SWG_DATA")
        os.environ["SWG_DATA"] = fake_swg_data
        try:
            threw_conflict_pin = False
            try:
                verify_pkg_custody(fake_prod_pkg, expected_sums_sha256=fake_prod_sums)
            except CustodyError as exc:
                threw_conflict_pin = "conflicting manifest pin" in str(exc)
            check("A6_refuse_conflicting_prod_pin", threw_conflict_pin)
            threw_conflict_default = False
            try:
                resolve_cli_pkg_and_pin(None, fake_prod_sums)
            except CustodyError as exc:
                threw_conflict_default = "conflicting manifest pin" in str(exc)
            check("A6_refuse_conflicting_pin_on_default_none", threw_conflict_default)
        finally:
            if old_swg_data is None:
                os.environ.pop("SWG_DATA", None)
            else:
                os.environ["SWG_DATA"] = old_swg_data

        # 6. Full stage() + A5/A6/A7/A8 Pass-2 zero-trust fail-first probes!
        stub_bin = os.path.join(tmp, "stub_build")
        os.makedirs(os.path.join(stub_bin, "val", "host"), exist_ok=True)
        os.makedirs(os.path.join(stub_bin, "host"), exist_ok=True)
        stub_serial = os.path.join(stub_bin, "serial_swan.sh")
        stub_val = os.path.join(stub_bin, "val", "host", "swangpu")
        stub_cli = os.path.join(stub_bin, "host", "swangpu")
        _write_fake_swan(stub_serial, "serial", mat_tpl)
        _write_fake_swan(stub_val, "val", mat_tpl)
        _write_fake_swan(stub_cli, "cli", mat_tpl)
        stub_serial_sha = g.ev.sha256_file(stub_serial)

        def stub_extract_wind(cap_p, out_m, out_g):
            data = hashlib.sha256(open(cap_p, "rb").read()).digest()[:16]
            with open(out_m, "wb") as fm:
                fm.write(data)
            with open(out_g, "wb") as fg:
                fg.write(data)

        old_cpus = os.environ.get("SWG_CPUS")
        if not old_cpus:
            os.environ["SWG_CPUS"] = "0"
        try:
            kit2 = os.path.join(tmp, "kit2")
            ns = argparse.Namespace(kit=kit2, build=stub_bin, serial_exe=stub_serial, pkg_root=pkg_ro,
                                    expect_sums_sha256=pkg_ro_sums)
            _stage_impl(ns, expected_serial_sha=stub_serial_sha, wind_extract_fn=stub_extract_wind)
            assert_no_symlinks(kit2)
            check("stage_e2e_ro_custody_ok",
                  verify_pkg_custody(pkg_ro, expected_sums_sha256=pkg_ro_sums)["per_file"] == c0["per_file"])

            # Verify run_cli_hour on read-only source
            kit_info = g.ev.load_strict(os.path.join(kit2, "parent_kit.json"))
            cli_out = os.path.join(kit2, "out")
            os.makedirs(cli_out, exist_ok=True)
            cli_rec = run_cli_hour(stub_cli, kit_info["hours"][0], os.path.join(kit2, "work"), cli_out, shared_ro,
                                   kit_root=kit2)
            check("cli_hour_ro_ok", cli_rec["rc"] == 0 and cli_rec["norm_end"] is True)
            check("cli_hour_ro_custody_ok",
                  verify_pkg_custody(pkg_ro, expected_sums_sha256=pkg_ro_sums)["per_file"] == c0["per_file"])

            # A7 fail-first: mutate base capsule & wind binary -> verify_staged_kit_for_drive MUST refuse,
            # AND re-running _stage_impl MUST regenerate BOTH (never silently reuse mutated bytes!).
            cap_p = os.path.join(kit2, "caps", "parent_base.0001.swgc")
            wind0_p = os.path.join(kit2, "winds", f"{hours_ro[0]}_mcgrd.f32")
            orig_cap = open(cap_p, "rb").read()
            orig_wind = open(wind0_p, "rb").read()
            with open(cap_p, "wb") as f:
                f.write(b"MUTATED-BASE-CAPSULE")
            with open(wind0_p, "wb") as f:
                f.write(b"MUTATED-WIND-BYTES!!")
            drive_blocked = False
            try:
                verify_staged_kit_for_drive(kit2, stub_bin, pkg_root=pkg_ro, expected_sums_sha256=pkg_ro_sums)
            except CustodyError:
                drive_blocked = True
            check("A7_drive_refuses_mutated_derived_artifacts", drive_blocked)
            _stage_impl(ns, expected_serial_sha=stub_serial_sha, wind_extract_fn=stub_extract_wind)
            check("A7_stage_regenerates_mutated_capsule_and_wind",
                  open(cap_p, "rb").read() == orig_cap and open(wind0_p, "rb").read() == orig_wind)
            verify_staged_kit_for_drive(kit2, stub_bin, pkg_root=pkg_ro, expected_sums_sha256=pkg_ro_sums)
            check("A7_drive_accepts_healed_kit", True)

            # A7 Pass-2 fail-first: mutating wlev_text, src, spcs crc32, or kit_fingerprint in parent_kit.json MUST be refused!
            kit_info = g.ev.load_strict(os.path.join(kit2, "parent_kit.json"))
            for tag_a7, mutator in (
                ("wlev_text", lambda d: d["hours"][0].__setitem__("wlev_text", "99.125")),
                ("src", lambda d: d["hours"][0].__setitem__("src", os.path.join(tmp, "rogue_src"))),
                ("spc_crc32", lambda d: d["hours"][0]["spcs"][0].__setitem__("crc32", "00000000")),
                ("kit_fingerprint", lambda d: d.__setitem__("kit_fingerprint", "f" * 64)),
            ):
                bad_k = copy.deepcopy(kit_info)
                mutator(bad_k)
                _atomic_write_text(kit2, os.path.join(kit2, "parent_kit.json"), json.dumps(bad_k, indent=1))
                threw_a7 = False
                try:
                    verify_staged_kit_for_drive(kit2, stub_bin, pkg_root=pkg_ro, expected_sums_sha256=pkg_ro_sums)
                except CustodyError:
                    threw_a7 = True
                check(f"A7_drive_refuses_mutated_{tag_a7}", threw_a7)
            _atomic_write_text(kit2, os.path.join(kit2, "parent_kit.json"), json.dumps(kit_info, indent=1))

            # A8 fail-first: build a valid score fixture, prove PASS on genuine data, then test ALL Pass-1 & Pass-2 exploits!
            serve_shas, cli_shas, cli_recs = {}, {}, []
            for h in hours_ro:
                sp = os.path.join(kit2, "out", f"serve_{h}.mat")
                cp = os.path.join(kit2, "out", f"cli_{h}.mat")
                shutil.copyfile(mat_tpl, sp)
                shutil.copyfile(mat_tpl, cp)
                serve_shas[h] = g.ev.sha256_file(sp)
                cli_shas[h] = g.ev.sha256_file(cp)
                cli_recs.append({"hour": h, "rc": 0, "wall_s": 0.1, "swg": [], "norm_end": True})
            res_p = os.path.join(tmp, "res.json")
            score_out = os.path.join(tmp, "score.json")
            valid_res = {
                "exe": "swg-serve", "pkg_root": pkg_ro, "pkg_sums_sha256": pkg_ro_sums,
                "kit_realpath": os.path.realpath(kit2), "kit_fingerprint": kit_info["kit_fingerprint"],
                "custody_before_ok": True, "custody_after_ok": True, "run": {"ok": True},
                "run_wall_s": 1.0, "load_wall_s": 0.2, "cli_total_wall_s": 2.0,
                "serve_mat_sha256": serve_shas, "cli_mat_sha256": cli_shas, "cli": cli_recs,
            }
            _atomic_write_bytes_excl(res_p, (json.dumps(valid_res, indent=1) + "\n").encode("utf-8"))
            sc_ns = argparse.Namespace(kit=kit2, build=stub_bin, serial_exe=stub_serial, pkg_root=pkg_ro,
                                       expect_sums_sha256=pkg_ro_sums, result=res_p, out=score_out)
            rc_ok = _score_impl(sc_ns, expected_serial_sha=stub_serial_sha)
            rep_ok = g.ev.load_strict(score_out)
            check("A8_score_valid_pass", rc_ok == 0 and rep_ok["pass"] is True and rep_ok["custody_ok"] is True and
                  rep_ok["compared_floats"] == 10 and rep_ok["bit_diffs"] == 0)

            # A5 Pass-2 fail-first: score --out <writable_pkg>/h01/INPUT returns 1 and leaves INPUT 100% untouched!
            pkg_a5_w = os.path.join(tmp, "pkg_a5_writable")
            _, pkg_a5_sums = _make_synth_pkg(pkg_a5_w)
            pkg_a5_inp = os.path.join(pkg_a5_w, PARENTS_REL_SUBDIR, hours_ro[0], "INPUT")
            orig_a5_inp = open(pkg_a5_inp, "rb").read()
            rc_a5_inp = _score_impl(
                argparse.Namespace(kit=kit2, build=stub_bin, serial_exe=stub_serial, pkg_root=pkg_a5_w,
                                   expect_sums_sha256=pkg_a5_sums, result=res_p, out=pkg_a5_inp),
                expected_serial_sha=stub_serial_sha)
            check("A5_score_out_inside_pkg_leaves_input_untouched",
                  rc_a5_inp == 1 and open(pkg_a5_inp, "rb").read() == orig_a5_inp)
            # Symlink ancestor into pkg_a5_w also refused without writing!
            link_a5 = os.path.join(tmp, "link_a5_pkg")
            os.symlink(pkg_a5_w, link_a5)
            rc_a5_link = _score_impl(
                argparse.Namespace(kit=kit2, build=stub_bin, serial_exe=stub_serial, pkg_root=pkg_a5_w,
                                   expect_sums_sha256=pkg_a5_sums, result=res_p,
                                   out=os.path.join(link_a5, PARENTS_REL_SUBDIR, hours_ro[0], "INPUT")),
                expected_serial_sha=stub_serial_sha)
            check("A5_score_out_symlink_ancestor_leaves_input_untouched",
                  rc_a5_link == 1 and open(pkg_a5_inp, "rb").read() == orig_a5_inp)

            # A5 Pass-2 fail-first: hardlinked --out and hardlinked --result NEVER overwrite hardlink target!
            sentinel_out = os.path.join(tmp, "sentinel_out.txt")
            with open(sentinel_out, "w", encoding="ascii") as f:
                f.write("KEEP-SENTINEL-OUT\n")
            hl_out = os.path.join(tmp, "hardlinked_score.json")
            os.link(sentinel_out, hl_out)
            rc_hl_out = _score_impl(
                argparse.Namespace(kit=kit2, build=stub_bin, serial_exe=stub_serial, pkg_root=pkg_ro,
                                   expect_sums_sha256=pkg_ro_sums, result=res_p, out=hl_out),
                expected_serial_sha=stub_serial_sha)
            check("A5_score_out_hardlink_atomic_no_target_clobber",
                  rc_hl_out == 0 and g.ev.load_strict(hl_out)["pass"] is True and
                  open(sentinel_out, "r", encoding="ascii").read() == "KEEP-SENTINEL-OUT\n")
            sentinel_res = os.path.join(tmp, "sentinel_res.txt")
            with open(sentinel_res, "w", encoding="ascii") as f:
                f.write("KEEP-SENTINEL-RES\n")
            hl_res = os.path.join(tmp, "hardlinked_res.json")
            os.link(sentinel_res, hl_res)
            _atomic_write_bytes_excl(hl_res, b'{"atomic": true}\n')
            check("A5_result_hardlink_atomic_no_target_clobber",
                  g.ev.load_strict(hl_res)["atomic"] is True and
                  open(sentinel_res, "r", encoding="ascii").read() == "KEEP-SENTINEL-RES\n")

            # A5 Pass-3 fail-first (exact critic probe + base/work cap hardlinks):
            # Hardlink kit/winds/<h01>_grid.f32, kit/work/w_<h01>.0001.swgc, and kit/caps/parent_base.0001.swgc
            # to writable pkg_a5_w h01/INPUT, delete mcgrd, and restage -> INPUT 100% bit-identical and
            # all regenerated artifacts atomically replaced with st_nlink == 1!
            kit_a5 = os.path.join(tmp, "kit_a5_restage")
            ns_a5 = argparse.Namespace(kit=kit_a5, build=stub_bin, serial_exe=stub_serial, pkg_root=pkg_a5_w,
                                       expect_sums_sha256=pkg_a5_sums)
            _stage_impl(ns_a5, expected_serial_sha=stub_serial_sha, wind_extract_fn=stub_extract_wind)
            wbin_a5 = os.path.join(kit_a5, "winds", f"{hours_ro[0]}_mcgrd.f32")
            wgrid_a5 = os.path.join(kit_a5, "winds", f"{hours_ro[0]}_grid.f32")
            bcap_a5 = os.path.join(kit_a5, "caps", "parent_base.0001.swgc")
            wcap_a5 = os.path.join(kit_a5, "work", f"w_{hours_ro[0]}.0001.swgc")
            orig_wbin_a5 = open(wbin_a5, "rb").read()
            orig_wgrid_a5 = open(wgrid_a5, "rb").read()
            orig_bcap_a5 = open(bcap_a5, "rb").read()
            os.unlink(wbin_a5)
            os.unlink(wgrid_a5)
            os.link(pkg_a5_inp, wgrid_a5)
            os.link(pkg_a5_inp, wcap_a5)
            os.unlink(bcap_a5)
            os.link(pkg_a5_inp, bcap_a5)
            _stage_impl(ns_a5, expected_serial_sha=stub_serial_sha, wind_extract_fn=stub_extract_wind)
            check(
                "A5_restage_hardlinked_wind_grid_and_caps_no_target_clobber",
                open(pkg_a5_inp, "rb").read() == orig_a5_inp and
                os.lstat(wgrid_a5).st_nlink == 1 and os.lstat(wbin_a5).st_nlink == 1 and
                os.lstat(bcap_a5).st_nlink == 1 and
                open(wbin_a5, "rb").read() == orig_wbin_a5 and
                open(wgrid_a5, "rb").read() == orig_wgrid_a5 and
                open(bcap_a5, "rb").read() == orig_bcap_a5,
            )
            os.unlink(wcap_a5)
            check("A5_restage_pkg_custody_intact",
                  verify_pkg_custody(pkg_a5_w, expected_sums_sha256=pkg_a5_sums)["sha256sums_sha256"] == pkg_a5_sums)

            # A6 Pass-2 fail-first: score & drive with NO caller pkg/digest MUST NOT fall back to kit.json["pkg_root"]!
            old_swg_data2 = os.environ.get("SWG_DATA")
            os.environ["SWG_DATA"] = fake_swg_data
            try:
                rc_nofallback = _score_impl(
                    argparse.Namespace(kit=kit2, build=stub_bin, serial_exe=stub_serial, pkg_root=None,
                                       expect_sums_sha256=None, result=res_p, out=score_out),
                    expected_serial_sha=stub_serial_sha)
                rep_nf = g.ev.load_strict(score_out)
                check("A6_score_no_cli_pkg_refuses_kit_json_fallback",
                      rc_nofallback == 1 and rep_nf["pass"] is False and rep_nf["custody_ok"] is False)
                threw_drv_nf = False
                try:
                    verify_staged_kit_for_drive(kit2, stub_bin, pkg_root=None, expected_sums_sha256=None)
                except CustodyError:
                    threw_drv_nf = True
                check("A6_drive_no_cli_pkg_refuses_kit_json_fallback", threw_drv_nf)
                # Alternate pkg_root without pin refused by score too!
                rc_alt_nopin = _score_impl(
                    argparse.Namespace(kit=kit2, build=stub_bin, serial_exe=stub_serial, pkg_root=pkg_ro,
                                       expect_sums_sha256=None, result=res_p, out=score_out),
                    expected_serial_sha=stub_serial_sha)
                rep_anp = g.ev.load_strict(score_out)
                check("A6_score_alt_pkg_without_pin_refused",
                      rc_alt_nopin == 1 and rep_anp["pass"] is False and rep_anp["custody_ok"] is False)
            finally:
                if old_swg_data2 is None:
                    os.environ.pop("SWG_DATA", None)
                else:
                    os.environ["SWG_DATA"] = old_swg_data2

            # A8 exploit 1 (Pass-1 repro): replace ser/h01/parent.mat with symlink to out/serve_h01.mat & drop sidecar!
            rd0 = os.path.join(kit2, "ser", hours_ro[0])
            ref0 = os.path.join(rd0, "parent.mat")
            cus0 = parent_mat_custody_path(rd0)
            srv0 = os.path.join(kit2, "out", f"serve_{hours_ro[0]}.mat")
            cli0 = os.path.join(kit2, "out", f"cli_{hours_ro[0]}.mat")
            ref1 = os.path.join(kit2, "ser", hours_ro[1], "parent.mat")
            orig_ref0 = open(ref0, "rb").read()
            orig_cus0 = open(cus0, "rb").read()
            orig_srv0 = open(srv0, "rb").read()
            orig_cli0 = open(cli0, "rb").read()
            os.unlink(ref0)
            os.unlink(cus0)
            os.symlink(srv0, ref0)
            rc_sym = _score_impl(sc_ns, expected_serial_sha=stub_serial_sha)
            rep_sym = g.ev.load_strict(score_out)
            check("A8_refuse_symlink_ref_without_sidecar", rc_sym == 1 and rep_sym["pass"] is False and
                  rep_sym["custody_ok"] is False and any("symlink" in e for e in rep_sym["custody_errors"]),
                  str(rep_sym["custody_errors"]))
            # A8 exploit 2: same-hour hardlink alias between ref0 and serve_h01.mat (even WITH restored sidecar!)
            os.unlink(ref0)
            os.link(srv0, ref0)
            with open(cus0, "wb") as f:
                f.write(orig_cus0)
            rc_hl = _score_impl(sc_ns, expected_serial_sha=stub_serial_sha)
            rep_hl = g.ev.load_strict(score_out)
            check("A8_refuse_hardlink_alias", rc_hl == 1 and rep_hl["pass"] is False and
                  any("alias" in e for e in rep_hl["custody_errors"]), str(rep_hl["custody_errors"]))
            # Restore ref0 cleanly
            os.unlink(ref0)
            with open(ref0, "wb") as f:
                f.write(orig_ref0)

            # A8 Pass-2 exploit 3 (exact Pass-2 probe 1): hardlink serve_h01.mat to ser/h02/parent.mat (cross-hour alias)!
            os.unlink(srv0)
            os.link(ref1, srv0)
            rc_xhl = _score_impl(sc_ns, expected_serial_sha=stub_serial_sha)
            rep_xhl = g.ev.load_strict(score_out)
            check("A8_refuse_cross_hour_hardlink_serve_h01_to_ref_h02",
                  rc_xhl == 1 and rep_xhl["pass"] is False and rep_xhl["custody_ok"] is False and
                  any("inode alias" in e for e in rep_xhl["custody_errors"]),
                  str(rep_xhl["custody_errors"]))
            os.unlink(srv0)
            with open(srv0, "wb") as f:
                f.write(orig_srv0)

            # A8 Pass-2 exploit 4 (exact Pass-2 probe 2): replace h01 ref, serve & CLI MATs with value 77.0,
            # update local serial sidecar & result.json hashes, leave parent_kit.json unchanged -> MUST REFUSE!
            shutil.copyfile(mat_77, ref0)
            shutil.copyfile(mat_77, srv0)
            shutil.copyfile(mat_77, cli0)
            sha77 = g.ev.sha256_file(mat_77)
            cus77 = copy.deepcopy(g.ev.load_strict(cus0))
            cus77["parent_mat_sha256"] = sha77
            _atomic_write_text(kit2, cus0, json.dumps(cus77, indent=1) + "\n")
            res77 = copy.deepcopy(valid_res)
            res77["serve_mat_sha256"][hours_ro[0]] = sha77
            res77["cli_mat_sha256"][hours_ro[0]] = sha77
            res77_p = os.path.join(tmp, "res77.json")
            _atomic_write_bytes_excl(res77_p, (json.dumps(res77, indent=1) + "\n").encode("utf-8"))
            sc_ns77 = argparse.Namespace(kit=kit2, build=stub_bin, serial_exe=stub_serial, pkg_root=pkg_ro,
                                         expect_sums_sha256=pkg_ro_sums, result=res77_p, out=score_out)
            rc_77 = _score_impl(sc_ns77, expected_serial_sha=stub_serial_sha)
            rep_77 = g.ev.load_strict(score_out)
            check("A8_refuse_replaced_h01_mats_with_updated_local_sidecar_and_res",
                  rc_77 == 1 and rep_77["pass"] is False and rep_77["custody_ok"] is False and
                  any("staged parent_kit.json parent_mat_sha256" in e for e in rep_77["custody_errors"]),
                  str(rep_77["custody_errors"]))
            # Even if attacker ALSO mutates parent_kit.json's parent_mat_sha256 without recomputing kit_fingerprint -> REFUSED!
            kit77 = copy.deepcopy(kit_info)
            kit77["hours"][0]["parent_mat_sha256"] = sha77
            _atomic_write_text(kit2, os.path.join(kit2, "parent_kit.json"), json.dumps(kit77, indent=1))
            rc_77k = _score_impl(sc_ns77, expected_serial_sha=stub_serial_sha)
            rep_77k = g.ev.load_strict(score_out)
            check("A8_refuse_replaced_h01_with_mutated_kit_ref_sha_unchanged_fp",
                  rc_77k == 1 and rep_77k["pass"] is False and rep_77k["custody_ok"] is False and
                  any("recomputed live kit_fingerprint" in e for e in rep_77k["custody_errors"]),
                  str(rep_77k["custody_errors"]))
            # Restore h01 cleanly
            _atomic_write_text(kit2, os.path.join(kit2, "parent_kit.json"), json.dumps(kit_info, indent=1))
            with open(ref0, "wb") as f:
                f.write(orig_ref0)
            with open(cus0, "wb") as f:
                f.write(orig_cus0)
            with open(srv0, "wb") as f:
                f.write(orig_srv0)
            with open(cli0, "wb") as f:
                f.write(orig_cli0)

            # A8 exploit 5: missing cli MAT file refused!
            os.unlink(cli0)
            rc_nocli = _score_impl(sc_ns, expected_serial_sha=stub_serial_sha)
            rep_nocli = g.ev.load_strict(score_out)
            check("A8_refuse_missing_cli_mat", rc_nocli == 1 and rep_nocli["pass"] is False and rep_nocli["cli_ok"] is False)
            with open(cli0, "wb") as f:
                f.write(orig_cli0)

            # A8 exploit 6: forged m["ref"] in parent_kit.json pointing at serve output!
            forged_kit = copy.deepcopy(kit_info)
            forged_kit["hours"][0]["ref"] = srv0
            _atomic_write_text(kit2, os.path.join(kit2, "parent_kit.json"), json.dumps(forged_kit, indent=1))
            rc_forge = _score_impl(sc_ns, expected_serial_sha=stub_serial_sha)
            rep_forge = g.ev.load_strict(score_out)
            check("A8_refuse_forged_ref_path", rc_forge == 1 and
                  any("canonical" in e for e in rep_forge["custody_errors"]), str(rep_forge["custody_errors"]))
            # A8 exploit 7: missing hour in parent_kit.json
            short_kit = copy.deepcopy(kit_info)
            short_kit["hours"] = short_kit["hours"][:1]
            _atomic_write_text(kit2, os.path.join(kit2, "parent_kit.json"), json.dumps(short_kit, indent=1))
            rc_short = _score_impl(sc_ns, expected_serial_sha=stub_serial_sha)
            rep_short = g.ev.load_strict(score_out)
            check("A8_refuse_incomplete_hours", rc_short == 1 and
                  any("manifest hours" in e for e in rep_short["custody_errors"]), str(rep_short["custody_errors"]))
            _atomic_write_text(kit2, os.path.join(kit2, "parent_kit.json"), json.dumps(kit_info, indent=1))

            # 7. Cached parent.mat cannot bypass source custody on stage() OR score() (A8 exploit 8)!
            _, pkg_tamper_sums = _make_synth_pkg(pkg_tamper)
            kit3 = os.path.join(tmp, "kit3")
            ns3 = argparse.Namespace(kit=kit3, build=stub_bin, serial_exe=stub_serial, pkg_root=pkg_tamper,
                                     expect_sums_sha256=pkg_tamper_sums)
            _stage_impl(ns3, expected_serial_sha=stub_serial_sha, wind_extract_fn=stub_extract_wind)
            tampered_spec = os.path.join(pkg_tamper, PARENTS_REL_SUBDIR, hours_ro[0], "takeoffs.spec")
            with open(tampered_spec, "w", encoding="ascii") as f:
                f.write("CORRUPTED-F1-SPECTRUM\n")
            blocked_stage = False
            try:
                _stage_impl(ns3, expected_serial_sha=stub_serial_sha, wind_extract_fn=stub_extract_wind)
            except CustodyError:
                blocked_stage = True
            check("cached_parent_mat_cannot_bypass_stage_custody", blocked_stage)
            kit3_info = g.ev.load_strict(os.path.join(kit3, "parent_kit.json"))
            res3_p = os.path.join(tmp, "res3.json")
            _atomic_write_bytes_excl(
                res3_p,
                (json.dumps(dict(valid_res, pkg_root=pkg_tamper, pkg_sums_sha256=kit3_info["pkg_sums_sha256"],
                                 kit_realpath=os.path.realpath(kit3),
                                 kit_fingerprint=kit3_info["kit_fingerprint"])) + "\n").encode("utf-8"),
            )
            rc_tamp_sc = _score_impl(
                argparse.Namespace(kit=kit3, build=stub_bin, serial_exe=stub_serial, pkg_root=pkg_tamper,
                                   expect_sums_sha256=pkg_tamper_sums, result=res3_p, out=score_out),
                expected_serial_sha=stub_serial_sha)
            check("A8_score_refuses_tampered_live_pkg", rc_tamp_sc == 1)

            # 8. Source symlink inside frozen package rejected by BOTH verify_pkg_custody and prep.
            _, pkg_sym_sums = _make_synth_pkg(pkg_sym)
            w_sym = os.path.join(pkg_sym, PARENTS_REL_SUBDIR, hours_ro[0], "wind.dat")
            w_real = os.path.join(tmp, "outside_wind.dat")
            shutil.copyfile(w_sym, w_real)
            os.unlink(w_sym)
            os.symlink(w_real, w_sym)
            sym_c, sym_p = False, False
            try:
                verify_pkg_custody(pkg_sym, expected_sums_sha256=pkg_sym_sums)
            except CustodyError:
                sym_c = True
            try:
                prep(os.path.join(pkg_sym, PARENTS_REL_SUBDIR, hours_ro[0]), os.path.join(kit1, "sym_dst"),
                     deck_full, os.path.join(pkg_sym, PARENTS_REL_SUBDIR, "shared_parent"), scratch_root=kit1)
            except CustodyError:
                sym_p = True
            check("custody_and_prep_reject_source_symlink", sym_c and sym_p)

            # 9. SPECOUT mode binding in score(): explicit --specout, dropped specout_enabled, and unsealed takeoffs.spec
            # Prepare valid specout files on kit2 (re-sealing serial takeoffs.spec inside ser/<h>/)
            spec_payload = b"SWAN   1\n$ synth spec\n"
            serve_spec_shas2, cli_spec_shas2 = {}, {}
            for h in hours_ro:
                rd_s = os.path.join(kit2, "ser", h)
                ref_sp = os.path.join(rd_s, "takeoffs.spec")
                srv_sp = os.path.join(kit2, "out", f"serve_{h}.spec")
                cli_sp = os.path.join(kit2, "out", f"cli_{h}.spec")
                _atomic_write_bytes_excl(ref_sp, spec_payload, root_dir=kit2)
                _atomic_write_bytes_excl(srv_sp, spec_payload, root_dir=kit2)
                _atomic_write_bytes_excl(cli_sp, spec_payload, root_dir=kit2)
                serve_spec_shas2[h] = g.ev.sha256_file(srv_sp)
                cli_spec_shas2[h] = g.ev.sha256_file(cli_sp)
                cus_s = parent_mat_custody_path(rd_s)
                crec = g.ev.load_strict(cus_s)
                crec["takeoffs_spec_sha256"] = g.ev.sha256_file(ref_sp)
                _atomic_write_text(kit2, cus_s, json.dumps(crec, indent=1) + "\n")
            spec_res = dict(
                valid_res,
                specout_enabled=True,
                run_device_allocs_delta=0,
                load={"specout_points": 54, "specout_freq_kind": "abs"},
                serve_spec_sha256=serve_spec_shas2,
                cli_spec_sha256=cli_spec_shas2,
            )
            res_sp_ok = os.path.join(tmp, "res_sp_ok.json")
            _atomic_write_bytes_excl(res_sp_ok, (json.dumps(spec_res) + "\n").encode("utf-8"))
            rc_sp_ok = _score_impl(
                argparse.Namespace(kit=kit2, build=stub_bin, serial_exe=stub_serial, pkg_root=pkg_ro,
                                   expect_sums_sha256=pkg_ro_sums, result=res_sp_ok, out=score_out, specout=True),
                expected_serial_sha=stub_serial_sha)
            check("specout_mode_valid_passes", rc_sp_ok == 0 and g.ev.load_strict(score_out)["specout_enabled"] is True)

            # Dropping specout_enabled fails closed WITH --specout AND WITHOUT --specout (inferred evidence)
            res_sp_drop = dict(spec_res)
            res_sp_drop.pop("specout_enabled")
            res_sp_drop_p = os.path.join(tmp, "res_sp_drop.json")
            _atomic_write_bytes_excl(res_sp_drop_p, (json.dumps(res_sp_drop) + "\n").encode("utf-8"))
            rc_sp_drop_req = _score_impl(
                argparse.Namespace(kit=kit2, build=stub_bin, serial_exe=stub_serial, pkg_root=pkg_ro,
                                   expect_sums_sha256=pkg_ro_sums, result=res_sp_drop_p, out=score_out, specout=True),
                expected_serial_sha=stub_serial_sha)
            rc_sp_drop_inf = _score_impl(
                argparse.Namespace(kit=kit2, build=stub_bin, serial_exe=stub_serial, pkg_root=pkg_ro,
                                   expect_sums_sha256=pkg_ro_sums, result=res_sp_drop_p, out=score_out, specout=False),
                expected_serial_sha=stub_serial_sha)
            check("specout_mode_flag_dropped_refused_with_cli_flag", rc_sp_drop_req == 1)
            check("specout_mode_flag_dropped_refused_by_inferred_evidence", rc_sp_drop_inf == 1)

            # Removing takeoffs_spec_sha256 from custody sidecar fails closed on score --specout!
            cus0 = parent_mat_custody_path(os.path.join(kit2, "ser", hours_ro[0]))
            crec0 = g.ev.load_strict(cus0)
            crec0.pop("takeoffs_spec_sha256", None)
            _atomic_write_text(kit2, cus0, json.dumps(crec0, indent=1) + "\n")
            rc_sp_unsealed = _score_impl(
                argparse.Namespace(kit=kit2, build=stub_bin, serial_exe=stub_serial, pkg_root=pkg_ro,
                                   expect_sums_sha256=pkg_ro_sums, result=res_sp_ok, out=score_out, specout=True),
                expected_serial_sha=stub_serial_sha)
            check("specout_mode_unsealed_takeoffs_refused", rc_sp_unsealed == 1)
        finally:
            if old_cpus is None:
                os.environ.pop("SWG_CPUS", None)
    finally:
        _chmod_tree_rw(pkg_ro)
        shutil.rmtree(tmp, ignore_errors=True)

    passed = sum(1 for _, ok, _ in checks if ok)
    total = len(checks)
    print(json.dumps({"selftest": "parent_stage21_proof_D_FIX_F1_R4", "pass": passed == total,
                      "passed": passed, "total": total,
                      "failed": [n for n, ok, _ in checks if not ok]}, indent=1), flush=True)
    return 0 if passed == total else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--selftest", action="store_true",
                    help="Run self-contained CPU-only D-FIX-F1 + A4-A8 selftest (no GPU, no writes to $SWG_DATA)")
    sp = ap.add_subparsers(dest="cmd")
    for c in ("stage", "drive", "score"):
        p = sp.add_parser(c)
        p.add_argument("--kit", required=True)
        p.add_argument("--build", default=None)
        p.add_argument("--pkg-root", default=None)
        p.add_argument("--expect-sums-sha256", "--expected-sums-sha256", dest="expect_sums_sha256", default=None)
        if c in ("stage", "score"):
            p.add_argument("--serial-exe", default=g.default_serial_exe())
        if c == "drive":
            p.add_argument("--result", required=True)
            p.add_argument("--streams", type=int, default=2)
            p.add_argument("--max-tile", default="1")
            p.add_argument("--cuda-sync", default="")
            p.add_argument("--heterogeneous-wlev", action="store_true")
            p.add_argument("--wind-format", choices=("mcgrd", "inpgrid"), default="mcgrd")
            p.add_argument("--specout", action="store_true")
            p.add_argument("--executor", default="")
            p.add_argument("--prep-threads", type=int, default=0)
        if c == "score":
            p.add_argument("--result", required=True)
            p.add_argument("--out", required=True)
            p.add_argument("--specout", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        if a.cmd is not None:
            ap.error("--selftest cannot be combined with a subcommand")
        return selftest()
    if a.cmd is None:
        ap.error("provide --selftest or a subcommand (stage, drive, score)")
    if a.cmd == "stage":
        return stage(a)
    if a.cmd == "drive":
        return drive(a)
    return score(a)


if __name__ == "__main__":
    sys.exit(main() or 0)
