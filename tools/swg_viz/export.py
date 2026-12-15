"""Generic SWAN 41.51 / SWAN_GPU -> SWG-VIZ/1 exporter and 3D texture packer.

Standard library only (runs cleanly under `python3 -I -B`).
Supports regular, axis-aligned Cartesian SWAN BLOCK (LAYOUT 3) MAT-5 grids.
"""

import base64
import json
import math
import os
import re
import struct
import zlib

from . import (
    G_ACCEL,
    GRAV_SWAN_DEFAULT,
    RHO_SWAN_DEFAULT,
    SCHEMA_VERSION,
    TEXTURES_MANIFEST_SCHEMA,
)

_MAT5_TYPE_MAP = {
    1: "b",
    2: "B",
    3: "h",
    4: "H",
    5: "i",
    6: "I",
    7: "f",
    9: "d",
    12: "q",
    13: "Q",
}

_MAT5_NUMERIC_CLASSES = frozenset(range(6, 16))
_TIMESTAMP_VAR_RE = re.compile(r"^(.+?)_(\d{8}_\d{6})$")
_SAFE_ID_RE = re.compile(r"[^A-Za-z0-9_-]+")
_CASE_SPLIT_RE = re.compile(
    r",(?=(?:mat|spec|input|id|label|wlev|depmin|frame|spec_loc|spec_time|rho|grav)=)"
)

_VADENS_UNITS = frozenset(
    ("m2/hz/degr", "m^2/hz/degr", "m2/(hz*deg)", "m^2/(hz*deg)", "m2/hz/deg", "m^2/hz/deg")
)
_ENDENS_UNITS = frozenset(
    ("j/m2/hz/degr", "j/m^2/hz/degr", "j/(m2*hz*deg)", "j/(m^2*hz*deg)", "j/m2/hz/deg")
)

_SWAN_VAR_ALIASES = {
    "xp": ("Xp", "XP"),
    "yp": ("Yp", "YP"),
    "botlev": ("Botlev", "BOTLEV", "BOTL"),
    "depth": ("Depth", "DEPTH", "DEP"),
    "watlev": ("Watlev", "WATLEV", "WATL"),
    "hs": ("Hsig", "HSIGN", "HS"),
    "tp": ("RTpeak", "TPsmoo", "RTP", "TPS", "Tp", "TP"),
    "tm01": ("Tm01", "TM01", "RTm01", "RTM01"),
    "tm02": ("Tm02", "TM02"),
    "dir": ("Dir", "DIR", "PkDir", "Pdir", "PDIR", "PKDIR"),
    "dspr": ("Dspr", "DSPR"),
    "qb": ("Qb", "QB"),
    # Strictly surf-zone breaking dissipation (never total Dissip)
    "dissurf": ("Ssurf", "Dissurf", "DISSURF", "DISSU"),
    "ubot": ("Ubot", "UBOT"),
    "wind_x": ("Windv_x", "WINDV_X", "Wind_x", "WIND_X"),
    "wind_y": ("Windv_y", "WINDV_Y", "Wind_y", "WIND_Y"),
}

TEXEL_CENTER_UV_MAPPING = {
    "tx": "(x - x0_m) / lx_m",
    "ty": "(y - y0_m) / ly_m",
    "u": "(0.5 + (nx - 1) * tx) / nx",
    "v_top_left_origin_ue5_webgpu_d3d_godot": "(0.5 + (ny - 1) * (1.0 - ty)) / ny",
    "v_bottom_left_origin_blender_opengl_unity": "(0.5 + (ny - 1) * ty) / ny",
    "dry_dir_sincos_neutral_rg": [32768, 32768],
    "note": (
        "Gate dir_sincos sampling with wet_mask > 0.5 (dry texels hold neutral RG 32768,32768) "
        "and resolve scenario filenames via scenarios[k].maps.<name>.file."
    ),
}


def wrap_deg_360(deg: float) -> float:
    """Wrap any finite angle in degrees strictly into [0.0, 360.0)."""
    if not math.isfinite(deg):
        return 0.0
    v = deg % 360.0
    if v >= 360.0 or v < 0.0:
        return 0.0
    return v


def round_deg_360(deg: float, ndigits: int) -> float:
    """Round an angle in degrees and re-wrap strictly into [0.0, 360.0)."""
    return wrap_deg_360(round(wrap_deg_360(deg), ndigits))


def sanitize_id(raw: str, fallback: str = "scenario") -> str:
    """Produce a safe filesystem/manifest identifier from an arbitrary string."""
    cleaned = _SAFE_ID_RE.sub("_", raw.strip()).strip("_")
    return cleaned if cleaned else fallback


def _normalize_timestamp(ts: str) -> str:
    """Normalize SWAN MAT-5 (`YYYYMMDD_HHMMSS`) and SPEC2D (`YYYYMMDD.HHMMSS`) timestamps."""
    s = ts.strip()
    m = re.fullmatch(r"(\d{8})[._T-]?(\d{6})", s)
    if m:
        return f"{m.group(1)}_{m.group(2)}"
    return s


def _parse_fortran_float(tok: str) -> float:
    return float(tok.replace("D", "E").replace("d", "e"))


def _read_mat5_elem(buf: bytes, off: int, endian: str) -> tuple[int, bytes, int]:
    """Read one MATLAB Level-5 data element (normal or small-data format)."""
    if off + 8 > len(buf):
        raise ValueError(f"Truncated MAT-5 element tag at offset {off}")
    tag0, tag1 = struct.unpack_from(endian + "2I", buf, off)
    small_n = tag0 >> 16
    if small_n != 0:
        if small_n > 4:
            raise ValueError(f"Invalid MAT-5 small data element size {small_n} at offset {off}")
        dtype = tag0 & 0xFFFF
        return dtype, buf[off + 4 : off + 4 + small_n], off + 8
    dtype = tag0
    nbytes = tag1
    end = off + 8 + nbytes
    if end > len(buf):
        raise ValueError(
            f"Truncated MAT-5 element payload (dtype={dtype}, nbytes={nbytes}) at offset {off}"
        )
    if dtype == 15:  # miCOMPRESSED is NOT padded to an 8-byte boundary
        return dtype, buf[off + 8 : end], end
    pad = (8 - (nbytes % 8)) % 8
    next_off = end + pad
    if next_off > len(buf):
        next_off = len(buf)
    return dtype, buf[off + 8 : end], next_off


def read_mat5(path: str) -> dict[str, list[list[float]]]:
    """Pure-Python MATLAB Level-5 (.mat) reader for 2D numeric SWAN BLOCK matrices.

    Supports uncompressed miMATRIX and zlib-compressed miCOMPRESSED elements,
    little-endian ('IM') and big-endian ('MI') byte orders, and float32/float64/int
    numeric element types. Returns {name: grid[j][i]} with j=0..ny-1, i=0..nx-1.
    """
    with open(path, "rb") as f:
        data = f.read()
    if len(data) < 128:
        raise ValueError(f"{path}: file too small ({len(data)} B) to be a MAT-5 file")
    endian_tag = data[126:128]
    if endian_tag == b"IM":
        endian = "<"
    elif endian_tag == b"MI":
        endian = ">"
    else:
        raise ValueError(f"{path}: invalid MAT-5 endian indicator {endian_tag!r}")

    out: dict[str, list[list[float]]] = {}
    pos = 128
    while pos < len(data):
        if pos + 8 > len(data):
            raise ValueError(f"{path}: trailing truncated MAT-5 bytes at offset {pos}")
        dtype, payload, pos = _read_mat5_elem(data, pos, endian)
        if dtype == 15:  # miCOMPRESSED
            try:
                decompressed = zlib.decompress(payload)
            except zlib.error as exc:
                raise ValueError(f"{path}: failed to decompress miCOMPRESSED element: {exc}") from None
            dtype, payload, _ = _read_mat5_elem(decompressed, 0, endian)
        if dtype != 14:  # miMATRIX
            continue

        p = 0
        _, flags_b, p = _read_mat5_elem(payload, p, endian)
        if len(flags_b) < 8:
            raise ValueError(f"{path}: malformed MAT-5 array flags")
        flags0, _ = struct.unpack_from(endian + "2I", flags_b, 0)
        mx_class = flags0 & 0xFF
        if mx_class not in _MAT5_NUMERIC_CLASSES:
            continue

        _, dims_b, p = _read_mat5_elem(payload, p, endian)
        if len(dims_b) < 8 or (len(dims_b) % 4) != 0:
            raise ValueError(f"{path}: malformed MAT-5 dimensions array")
        dims = struct.unpack(endian + f"{len(dims_b) // 4}i", dims_b)

        _, name_b, p = _read_mat5_elem(payload, p, endian)
        name = name_b.decode("latin-1").strip("\x00")
        if not name or len(dims) != 2:
            continue
        ny, nx = dims[0], dims[1]
        if ny <= 0 or nx <= 0:
            continue

        rt, real_b, p = _read_mat5_elem(payload, p, endian)
        fmt = _MAT5_TYPE_MAP.get(rt)
        if fmt is None:
            raise ValueError(f"{path}: unsupported MAT-5 numeric type {rt} for variable {name!r}")
        el_size = struct.calcsize(fmt)
        expected_bytes = ny * nx * el_size
        if len(real_b) != expected_bytes:
            raise ValueError(
                f"{path}: variable {name!r} byte length {len(real_b)} != expected {expected_bytes} "
                f"for shape ({ny}, {nx}) fmt={fmt!r}"
            )
        vals = struct.unpack(endian + f"{ny * nx}{fmt}", real_b)
        # MATLAB column-major (ny, nx) -> row-major [j][i]
        grid = [[float(vals[i * ny + j]) for i in range(nx)] for j in range(ny)]
        out[name] = grid
    return out


def split_mat5_frames(
    mats: dict[str, list[list[float]]],
) -> list[tuple[int, str | None, dict[str, list[list[float]]]]]:
    """Group MAT-5 matrices into ordered (orig_idx, timestamp_or_None, vars_dict) frames.

    Nonstationary SWAN outputs append `_YYYYMMDD_HHMMSS` to time-varying fields
    while static fields (Xp, Yp, Botlev) carry no suffix. Static fields are
    inherited into every timestamped frame.
    """
    static_vars: dict[str, list[list[float]]] = {}
    frame_order: list[str] = []
    frame_vars: dict[str, dict[str, list[list[float]]]] = {}

    for name, grid in mats.items():
        m = _TIMESTAMP_VAR_RE.match(name)
        if m:
            base, ts = m.group(1), m.group(2)
            if ts not in frame_vars:
                frame_order.append(ts)
                frame_vars[ts] = {}
            frame_vars[ts][base] = grid
        else:
            static_vars[name] = grid

    if not frame_order:
        return [(0, None, static_vars)]

    frames: list[tuple[int, str | None, dict[str, list[list[float]]]]] = []
    for orig_idx, ts in enumerate(frame_order):
        merged = dict(static_vars)
        merged.update(frame_vars[ts])
        frames.append((orig_idx, ts, merged))
    return frames


def resolve_var(
    frame_vars: dict[str, list[list[float]]], canonical: str
) -> list[list[float]] | None:
    """Resolve a canonical SWAN field name via case-sensitive then case-insensitive aliases."""
    aliases = _SWAN_VAR_ALIASES.get(canonical, ())
    for cand in aliases:
        if cand in frame_vars:
            return frame_vars[cand]
    lower_map = {k.lower(): v for k, v in frame_vars.items()}
    for cand in aliases:
        hit = lower_map.get(cand.lower())
        if hit is not None:
            return hit
    return None


class _SwanTok:
    """Typed element produced by the SWAN 41.51 ocpcre.ftn LEESEL lexer."""

    __slots__ = ("kind", "text", "val", "line_no")

    def __init__(self, kind: str, text: str, val: object, line_no: int) -> None:
        self.kind = kind
        self.text = text
        self.val = val
        self.line_no = line_no


_SWAN_DELIMS = frozenset(" \t\r,;!$&/('")
_SWAN_NUM_START = frozenset("+-0123456789.")
_SWAN_KEY_CONT = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_.")


def _lex_swan_statements(path: str) -> list[list[_SwanTok]]:
    """Lex a SWAN INPUT file into logical statements of LEESEL-typed elements (ocpcre.ftn:1650-1925).

    Token kinds: KEY, INT (strict ^[+-]?\\d+$), REAL, CHAR, EMPT (comma slot),
    OTHR (unrecognized/malformed token), NREP (n* repetition), SLASH ('/'), LPAREN ('(').
    Handles `!` line comments, `$ ... $` inline / `$ ... EOL` comments, single-quoted
    strings (`''` escapes), `&` and token-start `_` continuations, `;` statement breaks,
    `=`/`:` keyword delimiters, and exact LEESEL trailing-comma consumption.
    """
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        raw_lines = f.read().splitlines()

    statements: list[list[_SwanTok]] = []
    cur_stmt: list[_SwanTok] = []
    continued = False

    for line_no, raw_line in enumerate(raw_lines, start=1):
        n = len(raw_line)
        i = 0
        line_continued = False
        line_emitted_any = False

        if not continued and cur_stmt:
            statements.append(cur_stmt)
            cur_stmt = []

        while i < n:
            ch = raw_line[i]
            if ch in (" ", "\t", "\r"):
                i += 1
                continue
            if ch == "!":
                break
            if ch == "$":
                i += 1
                while i < n and raw_line[i] != "$":
                    i += 1
                if i < n and raw_line[i] == "$":
                    i += 1
                    continue
                break
            if ch == ";":
                if cur_stmt:
                    statements.append(cur_stmt)
                    cur_stmt = []
                i += 1
                continue
            if ch == "/":
                cur_stmt.append(_SwanTok("SLASH", "/", "/", line_no))
                line_emitted_any = True
                i += 1
                continue
            if ch == "(":
                cur_stmt.append(_SwanTok("LPAREN", "(", "(", line_no))
                line_emitted_any = True
                i += 1
                continue
            if ch == "&" or ch == "_":
                line_continued = True
                break
            if ch == ",":
                cur_stmt.append(_SwanTok("EMPT", ",", None, line_no))
                line_emitted_any = True
                i += 1
                continue
            if ch == "'":
                start_q = i
                chars: list[str] = []
                i += 1
                closed = False
                while i < n:
                    if raw_line[i] == "'":
                        if i + 1 < n and raw_line[i + 1] == "'":
                            chars.append("'")
                            i += 2
                        else:
                            i += 1
                            closed = True
                            break
                    else:
                        chars.append(raw_line[i])
                        i += 1
                raw_q = raw_line[start_q:i]
                if not closed:
                    cur_stmt.append(_SwanTok("OTHR", raw_q, raw_q, line_no))
                    line_emitted_any = True
                    break
                cur_stmt.append(_SwanTok("CHAR", raw_q, "".join(chars), line_no))
                line_emitted_any = True
                # ocpcre.ftn:1843-1846: skip blanks after CHAR and consume ONE trailing comma
                while i < n and raw_line[i] in (" ", "\t"):
                    i += 1
                if i < n and raw_line[i] == ",":
                    i += 1
                continue
            if ("A" <= ch <= "Z") or ("a" <= ch <= "z"):
                start_k = i
                i += 1
                while i < n and raw_line[i] in _SWAN_KEY_CONT:
                    i += 1
                ktext = raw_line[start_k:i]
                cur_stmt.append(_SwanTok("KEY", ktext, ktext.upper(), line_no))
                line_emitted_any = True
                # ocpcre.ftn:1878-1882: skip blanks and consume optional `=` or `:` (NOT `,`)
                while i < n and raw_line[i] in (" ", "\t"):
                    i += 1
                if i < n and raw_line[i] in ("=", ":"):
                    i += 1
                continue
            if ch in _SWAN_NUM_START:
                start_n = i
                if raw_line[i] in ("+", "-"):
                    i += 1
                has_digits = False
                is_real = False
                while i < n and raw_line[i].isdigit():
                    has_digits = True
                    i += 1
                if i < n and raw_line[i] == ".":
                    is_real = True
                    i += 1
                    while i < n and raw_line[i].isdigit():
                        has_digits = True
                        i += 1
                bad_num = not has_digits
                if not bad_num and i < n and raw_line[i] in ("D", "d", "E", "e", "^"):
                    is_real = True
                    i += 1
                    if i < n and raw_line[i] in ("+", "-"):
                        i += 1
                    exp_digits = False
                    while i < n and raw_line[i].isdigit():
                        exp_digits = True
                        i += 1
                    if not exp_digits:
                        bad_num = True
                # Check immediate terminator (ocpcre.ftn:1770,1796-1804)
                if not bad_num and i < n and raw_line[i] not in _SWAN_DELIMS and raw_line[i] != "*":
                    bad_num = True
                if bad_num:
                    while i < n and raw_line[i] not in _SWAN_DELIMS:
                        i += 1
                    otext = raw_line[start_n:i]
                    cur_stmt.append(_SwanTok("OTHR", otext, otext, line_no))
                    line_emitted_any = True
                    continue
                ntext = raw_line[start_n:i]
                while i < n and raw_line[i] in (" ", "\t"):
                    i += 1
                if i < n and raw_line[i] == "*":
                    i += 1
                    cur_stmt.append(_SwanTok("NREP", ntext + "*", ntext, line_no))
                    line_emitted_any = True
                    continue
                if i < n and raw_line[i] == ",":
                    i += 1
                if is_real:
                    fval = float(ntext.replace("D", "E").replace("d", "e").replace("^", "e"))
                    cur_stmt.append(_SwanTok("REAL", ntext, fval, line_no))
                else:
                    cur_stmt.append(_SwanTok("INT", ntext, int(ntext), line_no))
                line_emitted_any = True
                continue
            # Catch-all OTHR token (e.g. `*`, `)`, `=`, `:`, `#`)
            start_o = i
            i += 1
            while i < n and raw_line[i] not in _SWAN_DELIMS:
                i += 1
            otext = raw_line[start_o:i]
            cur_stmt.append(_SwanTok("OTHR", otext, otext, line_no))
            line_emitted_any = True

        if line_continued:
            continued = True
        else:
            if cur_stmt:
                statements.append(cur_stmt)
                cur_stmt = []
            continued = False
            _ = line_emitted_any

    if cur_stmt:
        statements.append(cur_stmt)
    return statements


class _SwanReader:
    """Verbatim reader-sequence interpreter over one LEESEL statement (ocpcre.ftn)."""

    def __init__(self, toks: list[_SwanTok], stmt_name: str) -> None:
        for tok in toks:
            if tok.kind == "NREP":
                raise ValueError(
                    f"SWAN {stmt_name} (line {tok.line_no}): repetition syntax {tok.text!r} is not supported"
                )
            if tok.kind == "SLASH":
                raise ValueError(
                    f"SWAN {stmt_name} (line {tok.line_no}): end-of-record '/' is not supported"
                )
            if tok.kind == "LPAREN":
                raise ValueError(
                    f"SWAN {stmt_name} (line {tok.line_no}): grouping '(' is not supported"
                )
            if tok.kind == "OTHR":
                raise ValueError(
                    f"SWAN {stmt_name} (line {tok.line_no}): unrecognized/malformed token {tok.text!r}"
                )
        self.toks = toks
        self.pos = 1
        self.stmt_name = stmt_name

    def peek(self) -> _SwanTok | None:
        return self.toks[self.pos] if self.pos < len(self.toks) else None

    def eor(self) -> bool:
        return self.pos >= len(self.toks)

    def _consume_data_key(self, naam: str) -> bool:
        """ocpcre.ftn INREAL/ININTG/INCSTR: matches ONLY if ELTEXT starts with FULL NAAM."""
        t = self.peek()
        if t is not None and t.kind == "KEY" and isinstance(t.val, str) and t.val.startswith(naam):
            self.pos += 1
            return True
        return False

    def keywis(self, prefix: str) -> bool:
        """ocpcre.ftn KEYWIS: compares leading len(prefix) characters of a KEY token."""
        t = self.peek()
        if t is not None and t.kind == "KEY" and isinstance(t.val, str) and t.val.startswith(prefix):
            self.pos += 1
            return True
        return False

    def ignore_kw(self, prefix: str) -> bool:
        return self.keywis(prefix)

    def in_real(self, naam: str, mode: str, default: float | None = None) -> tuple[bool, float | None]:
        matched_kw = self._consume_data_key(naam)
        t = self.peek()
        if t is None:
            if matched_kw:
                raise ValueError(f"SWAN {self.stmt_name}: keyword {naam} missing numeric value")
            if mode in ("REQ", "RQI"):
                raise ValueError(f"SWAN {self.stmt_name}: missing required REAL parameter {naam}")
            return (False, default)
        if t.kind == "EMPT":
            self.pos += 1
            if matched_kw or mode in ("REQ", "RQI"):
                raise ValueError(f"SWAN {self.stmt_name}: empty value for required REAL parameter {naam}")
            return (False, default)
        if t.kind in ("INT", "REAL"):
            self.pos += 1
            assert isinstance(t.val, (int, float)) and not isinstance(t.val, bool)
            v = float(t.val)
            if not math.isfinite(v):
                raise ValueError(f"SWAN {self.stmt_name}: non-finite value for {naam}: {t.text!r}")
            return (True, v)
        if matched_kw or mode in ("REQ", "RQI"):
            raise ValueError(
                f"SWAN {self.stmt_name}: expected numeric value for {naam}, got {t.kind} {t.text!r}"
            )
        return (False, default)

    def in_int(self, naam: str, mode: str, default: int | None = None) -> tuple[bool, int | None]:
        """ocpcre.ftn ININTG: accepts LEESEL INT ONLY (refuses REAL tokens such as `1.` or `3.`)."""
        matched_kw = self._consume_data_key(naam)
        t = self.peek()
        if t is None:
            if matched_kw:
                raise ValueError(f"SWAN {self.stmt_name}: keyword {naam} missing integer value")
            if mode in ("REQ", "RQI"):
                raise ValueError(f"SWAN {self.stmt_name}: missing required INT parameter {naam}")
            return (False, default)
        if t.kind == "EMPT":
            self.pos += 1
            if matched_kw or mode in ("REQ", "RQI"):
                raise ValueError(f"SWAN {self.stmt_name}: empty value for required INT parameter {naam}")
            return (False, default)
        if t.kind == "INT":
            self.pos += 1
            assert isinstance(t.val, int) and not isinstance(t.val, bool)
            return (True, t.val)
        if t.kind == "REAL":
            raise ValueError(
                f"SWAN {self.stmt_name}: parameter {naam} requires integer (LEESEL INT), got REAL {t.text!r}"
            )
        if matched_kw or mode in ("REQ", "RQI"):
            raise ValueError(
                f"SWAN {self.stmt_name}: expected integer for {naam}, got {t.kind} {t.text!r}"
            )
        return (False, default)

    def in_cstr(self, naam: str, mode: str, default: str | None = None) -> tuple[bool, str | None]:
        matched_kw = self._consume_data_key(naam)
        t = self.peek()
        if t is None:
            if matched_kw:
                raise ValueError(f"SWAN {self.stmt_name}: keyword {naam} missing quoted string")
            if mode == "REQ":
                raise ValueError(f"SWAN {self.stmt_name}: missing required string {naam}")
            return (False, default)
        if t.kind == "EMPT":
            self.pos += 1
            if matched_kw or mode == "REQ":
                raise ValueError(f"SWAN {self.stmt_name}: empty value for required string {naam}")
            return (False, default)
        if t.kind == "CHAR":
            self.pos += 1
            assert isinstance(t.val, str)
            return (True, t.val)
        if matched_kw or mode == "REQ":
            raise ValueError(
                f"SWAN {self.stmt_name}: expected single-quoted string for {naam}, got {t.kind} {t.text!r}"
            )
        return (False, default)

    def assert_consumed(self) -> None:
        t = self.peek()
        if t is not None:
            raise ValueError(
                f"SWAN {self.stmt_name} (line {t.line_no}): unexpected or out-of-order token "
                f"{t.kind} {t.text!r}"
            )


def _normalize_swan_angle_deg(deg: float) -> float:
    """Wrap SWAN grid rotation angle into [-180, 180] (swanpre1.ftn:1674)."""
    altmp = deg / 360.0
    return 360.0 * (altmp - round(altmp))


def _parse_set_statement(toks: list[_SwanTok], meta: dict) -> None:
    """Verbatim transcription of SWAN 41.51 SET reader sequence (swanpre1.ftn:2173-2214)."""
    r = _SwanReader(toks, "SET")
    ok, v = r.in_real("LEVEL", "UNC")
    if ok:
        meta["wlev_m"] = v
    r.in_real("NOR", "UNC")
    ok, v = r.in_real("DEPMIN", "UNC")
    if ok:
        assert v is not None
        if v < 0.0:
            raise ValueError(f"SWAN SET: DEPMIN must be >= 0, got {v!r}")
        meta["depmin_m"] = v
    r.in_int("MAXMES", "UNC")
    r.in_int("MAXERR", "UNC")
    ok, v = r.in_real("GRAV", "UNC")
    if ok:
        assert v is not None
        if v <= 0.0:
            raise ValueError(f"SWAN SET: GRAV must be positive, got {v!r}")
        meta["grav_m_s2"] = v
    ok, v = r.in_real("RHO", "UNC")
    if ok:
        assert v is not None
        if v <= 0.0:
            raise ValueError(f"SWAN SET: RHO must be positive, got {v!r}")
        meta["rho_kg_m3"] = v
    r.in_real("CDCAP", "UNC")
    r.in_real("USCAP", "UNC")
    ok, iv = r.in_int("INRHOG", "UNC")
    if ok:
        assert iv is not None
        if iv not in (0, 1):
            raise ValueError(f"SWAN SET: invalid INRHOG value {iv!r} (expected 0 or 1)")
        meta["inrhog"] = iv
    r.in_real("HSRERR", "UNC")
    # swanpre1.ftn:2186-2191: NAUT or CART at most once; consuming advances cursor to PWTAIL
    if r.keywis("NAUT"):
        meta["dir_convention"] = "NAUTICAL"
        meta["dir_explicit"] = True
    elif r.keywis("CART"):
        meta["dir_convention"] = "CARTESIAN"
        meta["dir_explicit"] = True
    r.in_real("PWTAIL", "UNC")
    r.in_real("FROUDMAX", "UNC")
    r.in_real("ICEWIND", "UNC")
    r.in_int("EXCMARK", "UNC")
    r.in_real("SORT", "UNC")
    r.in_int("NSWEEP", "UNC")
    # swanpre1.ftn:2207: CURV advances cursor to PRINTF
    r.keywis("CURV")
    r.in_int("PRINTF", "UNC")
    r.in_int("PRTEST", "UNC")
    r.assert_consumed()


def _parse_coord_statement(toks: list[_SwanTok], meta: dict) -> None:
    """Verbatim transcription of SWAN 41.51 COORD (swanpre1.ftn:821-850)."""
    r = _SwanReader(toks, "COORD")
    if r.keywis("CART"):
        meta["coord_system"] = "cartesian"
        r.assert_consumed()
    elif r.keywis("SPHE"):
        meta["coord_system"] = "spherical"
        r.in_real("REARTH", "UNC")
        if not r.keywis("QC"):
            r.keywis("CCM")
        r.assert_consumed()
    else:
        t = r.peek()
        got = f"{t.kind} {t.text!r}" if t is not None else "end-of-line"
        raise ValueError(f"SWAN COORD must specify CARTESIAN or SPHERICAL, got {got}")


def _parse_cgrid_statement(toks: list[_SwanTok], meta: dict) -> None:
    """Verbatim transcription of SWAN 41.51 CGRID / GRID (swanpre1.ftn:1612-1765)."""
    r = _SwanReader(toks, str(toks[0].val))
    if r.keywis("CURV"):
        raise ValueError(
            "SWAN CGRID CURVILINEAR is not supported; SWG-VIZ/1 requires regular axis-aligned Cartesian grids"
        )
    if r.keywis("UNSTRUC"):
        raise ValueError(
            "SWAN CGRID UNSTRUCTURED is not supported; SWG-VIZ/1 requires regular axis-aligned Cartesian grids"
        )
    r.ignore_kw("REG")
    xy_mode = "REQ" if meta.get("coord_system") == "spherical" else "STA"
    _, xpc = r.in_real("XPC", xy_mode, 0.0)
    _, ypc = r.in_real("YPC", xy_mode, 0.0)
    _, alpc = r.in_real("ALPC", "UNC", 0.0)
    _, xlenc = r.in_real("XLENC", "RQI")
    _, ylenc = r.in_real("YLENC", "RQI")
    _, mxc = r.in_int("MXC", "RQI")
    _, myc = r.in_int("MYC", "RQI")
    if r.keywis("SEC"):
        r.in_real("DIR1", "REQ")
        r.in_real("DIR2", "REQ")
        r.in_int("MDC", "RQI")
    else:
        r.ignore_kw("CIR")
        r.in_int("MDC", "RQI")
    ok_fl, _ = r.in_real("FLOW", "STA")
    ok_fh, _ = r.in_real("FHIGH", "STA")
    ok_ms, _ = r.in_int("MSC", "STA")
    if (1 if ok_fl else 0) + (1 if ok_fh else 0) + (1 if ok_ms else 0) < 2:
        raise ValueError("SWAN CGRID requires at least two of FLOW, FHIGH, MSC")
    r.assert_consumed()
    assert xpc is not None and ypc is not None and alpc is not None
    assert xlenc is not None and ylenc is not None and mxc is not None and myc is not None
    if mxc < 1 or myc < 1 or xlenc <= 0.0 or ylenc <= 0.0:
        raise ValueError(
            f"Invalid SWAN CGRID dimensions/extents: xlenc={xlenc}, ylenc={ylenc}, mxc={mxc}, myc={myc}"
        )
    meta["cgrid"] = {
        "x0": float(xpc),
        "y0": float(ypc),
        "alpc_deg": _normalize_swan_angle_deg(float(alpc)),
        "lx": float(xlenc),
        "ly": float(ylenc),
        "nx": mxc + 1,
        "ny": myc + 1,
        "dx": float(xlenc) / mxc,
        "dy": float(ylenc) / myc,
    }


def _parse_inpgrid_statement(toks: list[_SwanTok], meta: dict) -> None:
    """Verbatim transcription of SWAN 41.51 INP[GRID] (swanpre1.ftn:1358-1391, 3880-4040)."""
    r = _SwanReader(toks, "INPGRID")
    r.ignore_kw("GRID")
    if r.keywis("BOT"):
        if r.keywis("CURV"):
            r.in_real("STAGRX", "STA", 0.0)
            r.in_real("STAGRY", "STA", 0.0)
            r.in_int("MXINP", "STA")
            r.in_int("MYINP", "STA")
            meta["bottom_grid"] = {"type": "curvilinear"}
        elif r.keywis("UNSTRUC"):
            meta["bottom_grid"] = {"type": "unstructured"}
        else:
            r.ignore_kw("REG")
            xy_mode = "REQ" if meta.get("coord_system") == "spherical" else "UNC"
            _, xpinp = r.in_real("XPINP", xy_mode, 0.0)
            _, ypinp = r.in_real("YPINP", xy_mode, 0.0)
            _, alpinp = r.in_real("ALPINP", "UNC", 0.0)
            _, mxinp = r.in_int("MXINP", "RQI")
            _, myinp = r.in_int("MYINP", "RQI")
            _, dxinp = r.in_real("DXINP", "RQI")
            ok_dy, dyinp = r.in_real("DYINP", "STA", dxinp)
            if not ok_dy:
                dyinp = dxinp
            assert xpinp is not None and ypinp is not None and alpinp is not None
            assert mxinp is not None and myinp is not None and dxinp is not None and dyinp is not None
            if mxinp < 1 or myinp < 1 or dxinp <= 0.0 or dyinp <= 0.0:
                raise ValueError(
                    f"Invalid SWAN INPGRID BOTTOM: mxinp={mxinp}, myinp={myinp}, dxinp={dxinp}, dyinp={dyinp}"
                )
            meta["bottom_grid"] = {
                "type": "regular",
                "x0": float(xpinp),
                "y0": float(ypinp),
                "alpinp_deg": _normalize_swan_angle_deg(float(alpinp)),
                "nx": mxinp + 1,
                "ny": myinp + 1,
                "dx": float(dxinp),
                "dy": float(dyinp),
            }
        if r.keywis("EXC"):
            _, exc_v = r.in_real("EXCVAL", "REQ")
            meta["bottom_exc_val"] = exc_v
        if r.keywis("NONSTAT"):
            raise ValueError("SWAN INPGRID BOTTOM cannot be NONSTATIONARY")
        r.assert_consumed()
    elif r.keywis("WLEV"):
        meta["has_inpgrid_wlev"] = True
    elif r.keywis("WI") or r.keywis("WX") or r.keywis("WY"):
        meta["has_inpgrid_wind"] = True


def _parse_readinp_statement(toks: list[_SwanTok], meta: dict) -> None:
    """Verbatim transcription of SWAN 41.51 READ[INP/GRID] (swanpre1.ftn:1457-1501, 4309-4460, ocpmix.ftn:674-730)."""
    r = _SwanReader(toks, "READINP")
    if r.keywis("UNSTRUC"):
        raise ValueError(
            "SWAN READ UNSTRUCTURED is not supported; SWG-VIZ/1 requires regular axis-aligned Cartesian grids"
        )
    if r.keywis("COOR"):
        raise ValueError(
            "SWAN READ COOR (curvilinear coordinates) is not supported; SWG-VIZ/1 requires regular axis-aligned Cartesian grids"
        )
    if r.keywis("BOT"):
        _, fac = r.in_real("FAC", "STA", 1.0)
        assert fac is not None
        if fac == 0.0:
            raise ValueError("SWAN READINP BOTTOM: FAC must be non-zero")
        if r.keywis("SERI"):
            raise ValueError("SWAN READINP BOTTOM SERIES is not supported")
        _, fname = r.in_cstr("FNAME", "REQ")
        # ocpmix.ftn:686: SWAN default IDLA is 1 (North->South), NOT 4!
        _, idla_v = r.in_int("IDLA", "UNC", 1)
        _, nhedf = r.in_int("NHEDF", "UNC", 0)
        assert idla_v is not None and nhedf is not None and fname is not None
        if r.keywis("FRE"):
            fmt = "FREE"
        elif r.keywis("UNF"):
            fmt = "UNFORMATTED"
        elif r.keywis("FOR"):
            fmt = "FORMATTED"
            ok_idfm, idfm = r.in_int("IDFM", "UNC", 2)
            if not ok_idfm or idfm == 2:
                r.in_cstr("FORM", "STA")
        elif r.eor():
            fmt = "FREE"
        else:
            t = r.peek()
            raise ValueError(
                f"SWAN READINP BOTTOM: unexpected format token {t.kind} {t.text!r}" if t is not None else ""
            )
        r.assert_consumed()
        meta["has_readinp_bottom"] = True
        meta["bottom_fac"] = float(fac)
        meta["bottom_file"] = fname.strip()
        meta["bottom_idla"] = int(idla_v)
        meta["bottom_nhedf"] = int(nhedf)
        meta["bottom_format"] = fmt
    elif r.keywis("WL"):
        meta["has_readinp_wlev"] = True
    elif r.keywis("WI"):
        meta["has_readinp_wind"] = True


def _parse_wind_statement(toks: list[_SwanTok], meta: dict) -> None:
    """Verbatim transcription of SWAN 41.51 WIND (swanpre1.ftn:2777-2801)."""
    r = _SwanReader(toks, "WIND")
    _, vel = r.in_real("VEL", "REQ")
    _, wdir = r.in_real("DIR", "REQ")
    r.in_real("ASTD", "STA", 0.0)
    r.assert_consumed()
    assert vel is not None and wdir is not None
    if vel < 0.0:
        raise ValueError(f"SWAN WIND: VEL must be >= 0, got {vel!r}")
    meta["wind"] = {"speed_ms": float(vel), "dir_deg": float(wdir)}
    meta["has_uniform_wind"] = True


def _parse_block_statement(toks: list[_SwanTok]) -> dict:
    """Verbatim transcription of SWAN 41.51 BLOCK header/file/LAYOUT (swanpre2.ftn:1160-1251).

    Always raises on malformed/unparseable BLOCK statements (never silently drops a BLOCK).
    """
    r = _SwanReader(toks, "BLOCK")
    _, set_name = r.in_cstr("SNAME", "REQ")
    assert set_name is not None
    # swanpre2.ftn:1194: INKEYW('REQ') -> NOHEAD/FIL or HEAD/PAP required (bare filename fails closed)
    if r.keywis("NOHEAD") or r.keywis("FIL"):
        header_mode = "NOHEAD"
        _, fname = r.in_cstr("FNAME", "REQ")
        if r.keywis("LONG"):
            raise ValueError("SWAN BLOCK: option LONG is disabled in SWAN 41.51")
    elif r.keywis("HEAD") or r.keywis("PAP"):
        header_mode = "HEAD"
        _, fname = r.in_cstr("FNAME", "STA", "")
    else:
        t = r.peek()
        got = f"{t.kind} {t.text!r}" if t is not None else "end-of-line"
        raise ValueError(
            f"SWAN BLOCK {set_name!r}: expected NOHEAD/FILE/HEAD/PAPER keyword, got {got}"
        )
    # swanpre2.ftn:1192,1234-1242: default IDLAO = 1; LAY takes strictly LEESEL INT
    layout = 1
    if r.keywis("LAY"):
        _, layout_v = r.in_int("IDLA", "REQ")
        assert layout_v is not None
        if layout_v not in (1, 3, 4):
            raise ValueError(
                f"SWAN BLOCK {fname!r}: illegal LAY-OUT IDLA={layout_v} (expected 1, 3, or 4)"
            )
        layout = layout_v
    if r.eor():
        raise ValueError(f"SWAN BLOCK {fname!r}: missing output quantity list")
    return {
        "set_name": set_name.strip(),
        "header_mode": header_mode,
        "file": (fname or "").strip(),
        "layout": layout,
    }


def parse_swan_input(path: str) -> dict:
    """Strictly parse SWAN INPUT metadata via LEESEL-typed reader-sequence transcription.

    Stops at STOP (swanpre1.ftn:497), refuses SET/COORD/CGRID/GRID/INPGRID/READINP/WIND/BLOCK
    after first COMP (COMPUTE), refuses ambiguous SET* heads (e.g. SETTINGS/SETX), and refuses
    unrecognized/out-of-order tokens in every interpreted command.
    """
    meta: dict = {
        "input_dir": os.path.dirname(os.path.abspath(path)),
        "wlev_m": None,
        "depmin_m": None,
        "dir_convention": "CARTESIAN",  # SWAN 41.51 default when SET NAUTICAL is absent
        "dir_explicit": False,
        "coord_system": "cartesian",
        "inrhog": 0,
        "rho_kg_m3": RHO_SWAN_DEFAULT,  # SWAN 41.51 swanmain.ftn:1277
        "grav_m_s2": GRAV_SWAN_DEFAULT,  # SWAN 41.51 swanmain.ftn:1267
        "cgrid": None,
        "bottom_grid": None,
        "bottom_exc_val": None,
        "has_readinp_bottom": False,
        "bottom_idla": None,
        "bottom_fac": 1.0,
        "bottom_file": None,
        "bottom_nhedf": 0,
        "bottom_format": "FREE",
        "has_inpgrid_wlev": False,
        "has_readinp_wlev": False,
        "has_inpgrid_wind": False,
        "has_readinp_wind": False,
        "has_uniform_wind": False,
        "wind": None,
        "blocks": [],
    }
    seen_compute = False
    for toks in _lex_swan_statements(path):
        if not toks:
            continue
        t0 = toks[0]
        if t0.kind != "KEY":
            continue
        assert isinstance(t0.val, str)
        head = t0.val
        if head.startswith("STOP"):
            break

        if head.startswith("INCL"):
            raise ValueError(
                f"SWAN INPUT (line {t0.line_no}): SWAN INCLUDE directives ({t0.text!r}) are not supported; "
                "inline included settings into INPUT"
            )

        is_ambig_set = head.startswith("SET") and head != "SET" and not head.startswith("SETUP")
        if is_ambig_set:
            raise ValueError(
                f"SWAN INPUT (line {t0.line_no}): ambiguous command head {t0.text!r}; use exact 'SET' or 'SETUP'"
            )

        is_set = head == "SET"
        is_coord = head.startswith("COORD")
        is_cgrid = head.startswith("CGRID") or head.startswith("GRID")
        is_inpg = head.startswith("INP")
        is_read = head.startswith("READ")
        is_wind = head.startswith("WIND")
        is_block = head.startswith("BLO")
        is_comp = head.startswith("COMP")

        if seen_compute and (
            is_set or is_coord or is_cgrid or is_inpg or is_read or is_wind or is_block
        ):
            raise ValueError(
                f"SWAN INPUT (line {t0.line_no}): command {t0.text!r} appears after COMPUTE; "
                "post-COMPUTE / multi-compute decks are not supported"
            )

        if is_comp:
            seen_compute = True
            continue
        if is_set:
            _parse_set_statement(toks, meta)
        elif is_coord:
            _parse_coord_statement(toks, meta)
        elif is_cgrid:
            _parse_cgrid_statement(toks, meta)
        elif is_inpg:
            _parse_inpgrid_statement(toks, meta)
        elif is_read:
            _parse_readinp_statement(toks, meta)
        elif is_wind:
            _parse_wind_statement(toks, meta)
        elif is_block:
            meta["blocks"].append(_parse_block_statement(toks))

    if meta["has_uniform_wind"] and (meta["has_inpgrid_wind"] or meta["has_readinp_wind"]):
        raise ValueError(
            "SWAN INPUT combines uniform WIND with spatially varying INPGRID/READINP WIND"
        )
    return meta


def read_bottom(path: str, nx: int, ny: int, idla: int = 4) -> list[list[float]]:
    """Read a SWAN ASCII bathymetry grid with layout idla in {1, 3, 4}.

    idla=1: North-to-South rows (file row 0 = j = ny-1), West-to-East columns.
    idla=3 or idla=4: South-to-North rows (file row 0 = j = 0), West-to-East columns.
    """
    if idla not in (1, 3, 4):
        raise ValueError(f"Unsupported bathymetry idla={idla}; expected 1, 3, or 4")
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        vals = [_parse_fortran_float(tok) for tok in f.read().split()]
    expected = nx * ny
    if len(vals) != expected:
        raise ValueError(
            f"{path}: bathymetry value count {len(vals)} != expected {expected} ({nx}x{ny})"
        )
    if idla == 1:
        return [vals[(ny - 1 - j) * nx : (ny - j) * nx] for j in range(ny)]
    return [vals[j * nx : (j + 1) * nx] for j in range(ny)]


def compute_dtheta_deg(dirs: list[float]) -> float:
    """Compute and strictly validate uniform angular bin width (degrees) for full-circle or sector grids.

    Distinguishes full circles from open sectors by comparing the closing gap
    against the uniform interior step. Fails closed on < 2 directions, duplicate
    angles, non-uniform spacing, non-monotonic progression, or overlapping wrap.
    """
    ndir = len(dirs)
    if ndir < 2:
        raise ValueError(f"SPEC2D requires at least 2 direction bins, got {ndir}")
    wrapped = [wrap_deg_360(float(d)) for d in dirs]

    ccw0 = (wrapped[1] - wrapped[0]) % 360.0
    cw0 = (wrapped[0] - wrapped[1]) % 360.0
    if ccw0 == 0.0:
        raise ValueError("SPEC2D contains duplicate adjacent direction bins")

    if ccw0 <= 180.0:
        interior = [(wrapped[k + 1] - wrapped[k]) % 360.0 for k in range(ndir - 1)]
        closing_gap = (wrapped[0] - wrapped[-1]) % 360.0
    else:
        interior = [(wrapped[k] - wrapped[k + 1]) % 360.0 for k in range(ndir - 1)]
        closing_gap = (wrapped[-1] - wrapped[0]) % 360.0

    if any(s <= 0.0 for s in interior):
        raise ValueError("SPEC2D contains zero/duplicate angular step")
    dtheta = sum(interior) / len(interior)
    tol = max(1e-2, 1e-2 * dtheta)
    if any(abs(s - dtheta) > tol for s in interior):
        raise ValueError(
            f"SPEC2D directions are not uniformly spaced (interior steps={interior[:8]}, mean={dtheta:.4f})"
        )
    if sum(interior) >= 360.0 - 1e-3:
        raise ValueError(f"SPEC2D direction span {sum(interior):.4f} deg wraps or overlaps >= 360 deg")

    if abs(closing_gap - dtheta) <= tol and abs(ndir * dtheta - 360.0) <= max(0.05, 0.01 * dtheta):
        return 360.0 / ndir
    if closing_gap > dtheta + tol:
        return dtheta
    raise ValueError(
        f"SPEC2D closing gap ({closing_gap:.4f} deg) is inconsistent with interior step ({dtheta:.4f} deg)"
    )


def _normalize_spec_unit(unit: str) -> str:
    return re.sub(r"\s+", "", unit.strip().lower())


def inspect_spc2d_times(path: str) -> tuple[bool, list[str]]:
    """Inspect a SWAN SPEC2D file and return (time_coded, [timestamps])."""
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        raw_lines = f.read().splitlines()
    lines = [
        ln.strip()
        for ln in raw_lines
        if ln.strip() and not ln.lstrip().startswith("$")
    ]
    if not lines or not lines[0].upper().startswith("SWAN"):
        raise ValueError(f"{path}: missing 'SWAN   1' spectral header")

    pos = 1
    time_coded = False
    nloc = nf = ndir = 0

    def next_line(what: str) -> str:
        nonlocal pos
        if pos >= len(lines):
            raise ValueError(f"{path}: unexpected end of file while reading {what}")
        ln = lines[pos]
        pos += 1
        return ln

    while pos < len(lines):
        kw = lines[pos].split()[0].upper()
        pos += 1
        if kw == "TIME":
            time_coded = int(next_line("TIME flag").split()[0]) != 0
        elif kw in ("LOCATIONS", "LONLAT"):
            nloc = int(next_line(f"{kw} count").split()[0])
            pos += nloc
        elif kw in ("AFREQ", "RFREQ"):
            nf = int(next_line(f"{kw} count").split()[0])
            pos += nf
        elif kw in ("NDIR", "CDIR"):
            ndir = int(next_line(f"{kw} count").split()[0])
            pos += ndir
        elif kw == "QUANT":
            nq = int(next_line("QUANT count").split()[0])
            pos += 3 * nq
            break
        else:
            raise ValueError(f"{path}: unrecognized SPEC2D header keyword {kw!r}")

    if nloc <= 0 or nf <= 0 or ndir <= 0:
        raise ValueError(f"{path}: incomplete SPEC2D header")

    if not time_coded:
        return False, []

    timestamps: list[str] = []
    while pos < len(lines):
        ts_tok = next_line("timestamp").split()[0]
        timestamps.append(ts_tok)
        for loc_k in range(nloc):
            rec_kw = next_line(f"loc={loc_k} record").split()[0].upper()
            if rec_kw == "FACTOR":
                _ = next_line("FACTOR value")
                cnt = 0
                need = nf * ndir
                while cnt < need:
                    ln = next_line("FACTOR data")
                    cnt += len(ln.split())
            elif rec_kw in ("ZERO", "NODATA"):
                continue
            else:
                raise ValueError(f"{path}: expected FACTOR, ZERO, or NODATA, got {rec_kw!r}")
    return True, timestamps


def read_spc2d(
    path: str,
    loc_idx: int = 0,
    time_idx: int = 0,
    *,
    rho_kg_m3: float | None = None,
    grav_m_s2: float | None = None,
) -> dict:
    """Parse SWAN SPECOUT SPEC2D ASCII file (ABS/REL, AFREQ/RFREQ, NDIR/CDIR).

    Strict fail-closed validation:
    - Requires nf >= 2 strictly increasing positive frequencies and ndir >= 2 uniform directions.
    - Accepts only supported quantities/units: VaDens (m2/Hz/degr) and EnDens (J/m2/Hz/degr).
    - EnDens requires explicit run constants (rho_kg_m3, grav_m_s2) from INPUT or CLI.
    - Rejects NaN/Inf, negative values, and declared exception values inside spectral matrices.
    """
    if type(loc_idx) is not int or loc_idx < 0:
        raise ValueError(f"spec_loc must be a non-negative integer, got {loc_idx!r}")
    if type(time_idx) is not int or time_idx < 0:
        raise ValueError(f"spec_time must be a non-negative integer, got {time_idx!r}")

    with open(path, "r", encoding="utf-8", errors="replace") as f:
        raw_lines = f.read().splitlines()

    lines = [
        ln.strip()
        for ln in raw_lines
        if ln.strip() and not ln.lstrip().startswith("$")
    ]
    if not lines or not lines[0].upper().startswith("SWAN"):
        raise ValueError(f"{path}: missing 'SWAN   1' spectral header")

    pos = 1
    time_coded = False
    locations: list[tuple[float, float]] | None = None
    freqs: list[float] | None = None
    freq_type: str | None = None
    dirs: list[float] | None = None
    dir_convention: str | None = None
    quant_name: str | None = None
    quant_units: str | None = None
    quant_exc: float | None = None

    def next_line(what: str) -> str:
        nonlocal pos
        if pos >= len(lines):
            raise ValueError(f"{path}: unexpected end of file while reading {what}")
        ln = lines[pos]
        pos += 1
        return ln

    def read_matrix_rows(n_freq: int, n_dir: int, what: str) -> list[list[float]]:
        rows_out: list[list[float]] = []
        for fi in range(n_freq):
            row_vals: list[float] = []
            while len(row_vals) < n_dir:
                ln = next_line(f"{what} freq_row={fi}")
                toks = ln.split()
                for tok in toks:
                    row_vals.append(_parse_fortran_float(tok))
                if len(row_vals) > n_dir:
                    raise ValueError(
                        f"{path}: {what} freq_row={fi} has {len(row_vals)} values, expected {n_dir}"
                    )
            rows_out.append(row_vals)
        return rows_out

    while pos < len(lines):
        kw = lines[pos].split()[0].upper()
        pos += 1
        if kw == "TIME":
            tflag = int(next_line("TIME flag").split()[0])
            time_coded = tflag != 0
        elif kw in ("LOCATIONS", "LONLAT"):
            nloc = int(next_line(f"{kw} count").split()[0])
            if nloc <= 0:
                raise ValueError(f"{path}: invalid location count {nloc}")
            locations = []
            for k in range(nloc):
                xy = next_line(f"{kw} entry {k}").split()
                if len(xy) < 2:
                    raise ValueError(f"{path}: malformed location line {k}: {xy!r}")
                lx_v = _parse_fortran_float(xy[0])
                ly_v = _parse_fortran_float(xy[1])
                if not (math.isfinite(lx_v) and math.isfinite(ly_v)):
                    raise ValueError(f"{path}: non-finite location coordinates at index {k}")
                locations.append((lx_v, ly_v))
        elif kw in ("AFREQ", "RFREQ"):
            freq_type = "ABS" if kw == "AFREQ" else "REL"
            nf_in = int(next_line(f"{kw} count").split()[0])
            if nf_in < 2:
                raise ValueError(f"{path}: SPEC2D requires at least 2 frequency bins, got {nf_in}")
            freqs = []
            for k in range(nf_in):
                fv = _parse_fortran_float(next_line(f"{kw}[{k}]").split()[0])
                if not (math.isfinite(fv) and fv > 0.0):
                    raise ValueError(f"{path}: invalid frequency {fv!r} at index {k}")
                freqs.append(fv)
            for k in range(nf_in - 1):
                if freqs[k + 1] <= freqs[k]:
                    raise ValueError(
                        f"{path}: frequencies must be strictly increasing ({freqs[k]} >= {freqs[k + 1]})"
                    )
        elif kw in ("NDIR", "CDIR"):
            dir_convention = "NAUTICAL" if kw == "NDIR" else "CARTESIAN"
            ndir_in = int(next_line(f"{kw} count").split()[0])
            if ndir_in < 2:
                raise ValueError(f"{path}: SPEC2D requires at least 2 direction bins, got {ndir_in}")
            dirs = []
            for k in range(ndir_in):
                dv = _parse_fortran_float(next_line(f"{kw}[{k}]").split()[0])
                if not math.isfinite(dv):
                    raise ValueError(f"{path}: non-finite direction {dv!r} at index {k}")
                dirs.append(wrap_deg_360(dv))
        elif kw == "QUANT":
            nq = int(next_line("QUANT count").split()[0])
            if nq != 1:
                raise ValueError(f"{path}: SPEC2D requires exactly 1 quantity in QUANT, got {nq}")
            quant_name = next_line("QUANT name").split()[0]
            quant_units = next_line("QUANT unit").split()[0]
            quant_exc = _parse_fortran_float(next_line("QUANT exception").split()[0])
            if not math.isfinite(quant_exc):
                raise ValueError(f"{path}: non-finite QUANT exception value")
            break
        else:
            raise ValueError(f"{path}: unrecognized SPEC2D header keyword {kw!r}")

    if locations is None or freqs is None or dirs is None or quant_name is None or quant_units is None:
        raise ValueError(
            f"{path}: incomplete SPEC2D header (requires LOCATIONS/LONLAT, AFREQ/RFREQ, NDIR/CDIR, QUANT)"
        )

    # Validate supported quantity & units fail-closed
    q_low = quant_name.lower()
    u_norm = _normalize_spec_unit(quant_units)
    if q_low == "vadens":
        if u_norm not in _VADENS_UNITS:
            raise ValueError(f"{path}: unsupported VaDens unit {quant_units!r}")
    elif q_low == "endens":
        if u_norm not in _ENDENS_UNITS:
            raise ValueError(f"{path}: unsupported EnDens unit {quant_units!r}")
        if rho_kg_m3 is None or grav_m_s2 is None:
            raise ValueError(
                f"{path}: EnDens spectrum requires --input <INPUT> (SWAN defaults RHO=1025.0, GRAV=9.81) "
                "or explicit --rho and --grav scaling constants"
            )
        if not (math.isfinite(rho_kg_m3) and rho_kg_m3 > 0.0 and math.isfinite(grav_m_s2) and grav_m_s2 > 0.0):
            raise ValueError(f"Invalid EnDens scaling constants: rho={rho_kg_m3!r}, grav={grav_m_s2!r}")
    else:
        raise ValueError(
            f"{path}: unsupported SPEC2D quantity {quant_name!r} (only VaDens and EnDens are supported)"
        )

    if loc_idx >= len(locations):
        raise ValueError(
            f"{path}: spec_loc={loc_idx} out of range (file has {len(locations)} location(s))"
        )
    if not time_coded and time_idx != 0:
        raise ValueError(
            f"{path}: spec_time={time_idx} requested on a stationary (non-TIME) spectral file"
        )

    # Validate angular spacing strictly before reading body
    dirs_rounded = [round_deg_360(v, 4) for v in dirs]
    dtheta = compute_dtheta_deg(dirs_rounded)

    nf = len(freqs)
    ndir = len(dirs_rounded)
    nloc = len(locations)
    selected_timestamp: str | None = None
    selected_rows: list[list[float]] | None = None
    cur_time = 0
    exc_val = quant_exc if quant_exc is not None else -99.0
    exc_tol = 1e-5 * max(1.0, abs(exc_val))

    while pos < len(lines):
        ts_val: str | None = None
        if time_coded:
            ts_val = next_line(f"timestamp[{cur_time}]").split()[0]

        for loc_k in range(nloc):
            rec_kw = next_line(f"time={cur_time} loc={loc_k} record").split()[0].upper()
            if rec_kw == "FACTOR":
                fac = _parse_fortran_float(
                    next_line(f"FACTOR value time={cur_time} loc={loc_k}").split()[0]
                )
                if not math.isfinite(fac) or fac < 0.0:
                    raise ValueError(f"{path}: invalid FACTOR {fac!r} at time={cur_time} loc={loc_k}")
                raw_rows = read_matrix_rows(nf, ndir, f"SPEC2D time={cur_time} loc={loc_k}")
                if cur_time == time_idx and loc_k == loc_idx:
                    selected_timestamp = ts_val
                    checked_rows: list[list[float]] = []
                    for fi, row in enumerate(raw_rows):
                        c_row: list[float] = []
                        for di, rv in enumerate(row):
                            if not math.isfinite(rv):
                                raise ValueError(
                                    f"{path}: non-finite spectral bin at freq={fi}, dir={di}: {rv!r}"
                                )
                            if exc_val != 0.0 and abs(rv - exc_val) <= exc_tol:
                                raise ValueError(
                                    f"{path}: exception value {rv!r} inside FACTOR matrix at freq={fi}, dir={di}"
                                )
                            if rv < 0.0:
                                raise ValueError(
                                    f"{path}: negative spectral bin {rv!r} at freq={fi}, dir={di}"
                                )
                            ev = rv * fac
                            if not math.isfinite(ev):
                                raise ValueError(
                                    f"{path}: non-finite scaled spectral energy at freq={fi}, dir={di}"
                                )
                            if exc_val != 0.0 and abs(ev - exc_val) <= exc_tol:
                                raise ValueError(
                                    f"{path}: scaled spectral value equals exception {exc_val!r} at freq={fi}, dir={di}"
                                )
                            c_row.append(ev)
                        checked_rows.append(c_row)
                    selected_rows = checked_rows
            elif rec_kw == "ZERO":
                if cur_time == time_idx and loc_k == loc_idx:
                    selected_timestamp = ts_val
                    selected_rows = [[0.0] * ndir for _ in range(nf)]
            elif rec_kw == "NODATA":
                if cur_time == time_idx and loc_k == loc_idx:
                    raise ValueError(
                        f"{path}: selected location {loc_idx} at time {time_idx} is NODATA"
                    )
            else:
                raise ValueError(
                    f"{path}: expected FACTOR, ZERO, or NODATA at time={cur_time} loc={loc_k}, got {rec_kw!r}"
                )

        if cur_time == time_idx:
            break
        cur_time += 1
        if not time_coded:
            break

    if selected_rows is None:
        raise ValueError(
            f"{path}: spec_time={time_idx} out of range (file ended after {cur_time} time step(s))"
        )

    # Pack to float32 first and compute stats from the exact serialized float32 values
    # so validate.py re-integrates the identical numbers.
    flat_f32 = struct.pack(f"<{nf * ndir}f", *(v for row in selected_rows for v in row))
    e_f32 = struct.unpack(f"<{nf * ndir}f", flat_f32)
    freqs_r = [round(v, 6) for v in freqs]
    for k in range(nf - 1):
        if freqs_r[k + 1] <= freqs_r[k]:
            freqs_r = list(freqs)
            break

    ef = [sum(e_f32[k * ndir : (k + 1) * ndir]) * dtheta for k in range(nf)]
    m0 = 0.0
    for k in range(nf - 1):
        m0 += 0.5 * (ef[k] + ef[k + 1]) * (freqs_r[k + 1] - freqs_r[k])
    if q_low == "endens":
        assert rho_kg_m3 is not None and grav_m_s2 is not None
        m0_var = m0 / (rho_kg_m3 * grav_m_s2)
    else:
        m0_var = m0
    hs_spc = 4.0 * math.sqrt(max(m0_var, 0.0))

    if max(ef) > 0.0:
        pk_k = max(range(nf), key=lambda k: ef[k])
        tp_spc = 1.0 / freqs_r[pk_k] if freqs_r[pk_k] > 0.0 else 0.0
        row_pk = e_f32[pk_k * ndir : (pk_k + 1) * ndir]
        pk_d = max(range(ndir), key=lambda d: row_pk[d])
        pk_dir = round_deg_360(dirs_rounded[pk_d], 2)
    else:
        tp_spc = 0.0
        pk_dir = 0.0

    loc_x, loc_y = locations[loc_idx]
    out_sp: dict = {
        "nf": nf,
        "ndir": ndir,
        "dtheta_deg": round(dtheta, 6),
        "freq_type": freq_type,
        "dir_convention": dir_convention,
        "quantity": quant_name,
        "units": quant_units,
        "location_index": loc_idx,
        "location_xy": [round(loc_x, 6), round(loc_y, 6)],
        "time_index": time_idx,
        "timestamp": selected_timestamp,
        "freqs_hz": freqs_r,
        "dirs_deg": dirs_rounded,
        "energy_f32_b64": base64.b64encode(flat_f32).decode("ascii"),
        "hs_from_spec_m": round(hs_spc, 4),
        "tp_from_spec_s": round(tp_spc, 3),
        "pk_dir_deg": pk_dir,
    }
    if q_low == "endens":
        out_sp["rho_kg_m3"] = float(rho_kg_m3)
        out_sp["grav_m_s2"] = float(grav_m_s2)
    return out_sp


_F32_EPS = 1.1920929e-7


def _origin_tol(a: float, b: float, cell_spacing: float) -> float:
    """Bounded origin tolerance: admits float32 coordinate ULP, strictly <= 5% of one cell."""
    f32_ulp_margin = 8.0 * _F32_EPS * max(abs(a), abs(b), 1.0)
    return min(0.05 * cell_spacing, max(1e-4, f32_ulp_margin))


def _extent_tol(
    a: float, b: float, orig_a: float, orig_b: float, cell_spacing: float
) -> float:
    """Bounded extent tolerance: admits float32 endpoint ULP, strictly <= 5% of one cell."""
    coord_scale = max(abs(orig_a), abs(orig_b), abs(orig_a + a), abs(orig_b + b), 1.0)
    f32_ulp_margin = 8.0 * _F32_EPS * coord_scale
    return min(0.05 * cell_spacing, max(1e-4, f32_ulp_margin))


def _spacing_tol(
    a: float, b: float, orig_a: float, orig_b: float, n_cells: int
) -> float:
    """Bounded cell-spacing tolerance: strictly <= 5% of one cell."""
    cell_spacing = min(abs(a), abs(b))
    coord_scale = max(
        abs(orig_a),
        abs(orig_b),
        abs(orig_a + a * n_cells),
        abs(orig_b + b * n_cells),
        1.0,
    )
    f32_ulp_margin = (8.0 * _F32_EPS * coord_scale) / max(1, n_cells)
    return min(0.05 * cell_spacing, max(1e-4, 1e-3 * cell_spacing, f32_ulp_margin))


def _validate_input_block_layout(
    mat_path: str,
    xp_grid: list[list[float]] | None,
    yp_grid: list[list[float]] | None,
    input_meta: dict | None,
) -> None:
    """Strictly verify matching SWAN BLOCK LAYOUT 3 whenever Xp/Yp are absent from MAT-5.

    Fail-closed contract (no basename fallback, no silent skip without --input or BLOCK):
    - Requires --input with at least one BLOCK whose os.path.realpath matches os.path.realpath(mat_path).
    - Requires EVERY matching BLOCK to be COMPGRID + NOHEAD/FILE + explicit LAYOUT 3.
    """
    if xp_grid is not None and yp_grid is not None:
        return
    if input_meta is None:
        raise ValueError(
            f"{mat_path}: MAT-5 file omits Xp/Yp and no --input SWAN deck was supplied; "
            "row orientation (LAYOUT 3 vs row-reversed LAYOUT 1) cannot be verified — "
            "include XP YP in BLOCK or pass --input <INPUT>"
        )
    blocks = input_meta.get("blocks") or []
    if not blocks:
        raise ValueError(
            f"{mat_path}: MAT-5 file omits Xp/Yp and --input declares no BLOCK directives; "
            "row orientation (LAYOUT 3 vs LAYOUT 1) cannot be verified — "
            "include XP YP in BLOCK or declare BLOCK 'COMPGRID' NOHEAD ... LAYOUT 3 in INPUT"
        )

    input_dir = input_meta.get("input_dir") or ""
    real_mat = os.path.realpath(mat_path)

    matches: list[dict] = []
    for blk in blocks:
        bf = blk.get("file") or ""
        if not bf:
            continue
        b_abs = bf if os.path.isabs(bf) else os.path.join(input_dir, bf)
        if os.path.realpath(b_abs) == real_mat:
            matches.append(blk)

    if not matches:
        declared = [blk["file"] for blk in blocks if blk.get("file")]
        raise ValueError(
            f"{mat_path}: MAT-5 file omits Xp/Yp and its realpath ({real_mat}) does not exactly match "
            f"any BLOCK output path in INPUT ({declared}); basename fallback is refused — "
            "include XP YP in the .mat file or point --mat at the exact BLOCK output path"
        )

    for blk in matches:
        sname = (blk.get("set_name") or "").upper()
        if sname != "COMPGRID":
            raise ValueError(
                f"{mat_path}: SWAN BLOCK {blk['file']!r} writes subframe {blk.get('set_name')!r} "
                "(not 'COMPGRID') without Xp/Yp; include XP YP in the .mat file"
            )
        if blk.get("header_mode") != "NOHEAD":
            raise ValueError(
                f"{mat_path}: SWAN BLOCK {blk['file']!r} uses header mode {blk.get('header_mode')!r} "
                "(MATLAB output requires NOHEAD/FILE)"
            )
        lay = blk.get("layout")
        if lay != 3:
            raise ValueError(
                f"{mat_path}: SWAN BLOCK {blk['file']!r} in INPUT declares LAYOUT {lay} "
                "(default is 1, which reverses rows); use LAYOUT 3 or include XP YP in the .mat file"
            )


def _validate_xp_yp_regular_cartesian(
    xp_grid: list[list[float]], yp_grid: list[list[float]]
) -> tuple[float, float, float, float, float, float]:
    """Verify Xp/Yp form a regular, uniform, axis-aligned Cartesian grid (East +i, North +j).

    Fails closed on NaN/Inf, reversed rows (e.g. SWAN LAYOUT 1), rotated grids,
    swapped axes, or non-uniform/curvilinear spacing.
    """
    ny = len(xp_grid)
    nx = len(xp_grid[0])
    for j in range(ny):
        for i in range(nx):
            if not (math.isfinite(xp_grid[j][i]) and math.isfinite(yp_grid[j][i])):
                raise ValueError(f"Non-finite Xp/Yp coordinate at (j={j}, i={i})")

    x0 = xp_grid[0][0]
    y0 = yp_grid[0][0]
    lx = xp_grid[0][nx - 1] - x0
    ly = yp_grid[ny - 1][0] - y0
    if lx <= 0.0:
        raise ValueError(
            f"Xp does not increase strictly West->East along +i (x0={x0}, x_east={xp_grid[0][nx - 1]}); "
            "SWG-VIZ/1 requires regular axis-aligned Cartesian LAYOUT 3 grids"
        )
    if ly <= 0.0:
        raise ValueError(
            f"Yp does not increase strictly South->North along +j (y0={y0}, y_north={yp_grid[ny - 1][0]}); "
            "reversed rows (such as SWAN LAYOUT 1) or rotated grids are not supported — use BLOCK ... LAYOUT 3"
        )

    dx_ref = lx / (nx - 1)
    dy_ref = ly / (ny - 1)
    max_x = max(abs(x0), abs(x0 + lx), 1.0)
    max_y = max(abs(y0), abs(y0 + ly), 1.0)
    dx_tol = min(0.05 * dx_ref, max(1e-4, 1e-3 * dx_ref, 4.0 * _F32_EPS * max_x))
    dy_tol = min(0.05 * dy_ref, max(1e-4, 1e-3 * dy_ref, 4.0 * _F32_EPS * max_y))
    ortho_x_tol = min(0.05 * dy_ref, max(1e-4, 1e-4 * dy_ref, 4.0 * _F32_EPS * max_y))
    ortho_y_tol = min(0.05 * dx_ref, max(1e-4, 1e-4 * dx_ref, 4.0 * _F32_EPS * max_x))

    for j in range(ny):
        for i in range(nx - 1):
            dx_ij = xp_grid[j][i + 1] - xp_grid[j][i]
            dy_x = yp_grid[j][i + 1] - yp_grid[j][i]
            if dx_ij <= 0.0 or abs(dx_ij - dx_ref) > dx_tol:
                raise ValueError(
                    f"Non-uniform or non-increasing Xp step {dx_ij} (expected {dx_ref}) at (j={j}, i={i}); "
                    "curvilinear/stretched grids are not supported"
                )
            if abs(dy_x) > ortho_x_tol:
                raise ValueError(
                    f"Rotated or non-axis-aligned grid: dYp/di={dy_x} at (j={j}, i={i}); "
                    "SWG-VIZ/1 requires East(+x)/North(+y) axis-aligned Cartesian grids"
                )

    for j in range(ny - 1):
        for i in range(nx):
            dy_ij = yp_grid[j + 1][i] - yp_grid[j][i]
            dx_y = xp_grid[j + 1][i] - xp_grid[j][i]
            if dy_ij <= 0.0 or abs(dy_ij - dy_ref) > dy_tol:
                raise ValueError(
                    f"Non-uniform or reversed Yp step {dy_ij} (expected {dy_ref}) at (j={j}, i={i}); "
                    "SWAN LAYOUT 1 or stretched grids are not supported — use BLOCK ... LAYOUT 3"
                )
            if abs(dx_y) > ortho_y_tol:
                raise ValueError(
                    f"Rotated or swapped-axis grid: dXp/dj={dx_y} at (j={j}, i={i}); "
                    "SWG-VIZ/1 requires East(+x)/North(+y) axis-aligned Cartesian grids"
                )

    return float(x0), float(y0), float(lx), float(ly), float(dx_ref), float(dy_ref)


def infer_grid_geometry(
    nx: int,
    ny: int,
    xp_grid: list[list[float]] | None,
    yp_grid: list[list[float]] | None,
    input_meta: dict | None,
    dx_arg: float | None = None,
    dy_arg: float | None = None,
    lx_arg: float | None = None,
    ly_arg: float | None = None,
    x0_arg: float | None = None,
    y0_arg: float | None = None,
) -> dict:
    """Infer and strictly validate regular axis-aligned Cartesian geometry or fail closed."""
    if nx < 2 or ny < 2:
        raise ValueError(f"Grid dimensions must be at least 2x2, got {nx}x{ny}")

    coord_system = (input_meta or {}).get("coord_system", "cartesian")
    if coord_system == "spherical":
        raise ValueError(
            "COORD SPHERICAL grids (degree coordinates) are not supported by SWG-VIZ/1 metre rasters; "
            "export a regular axis-aligned Cartesian grid instead"
        )

    # Validate partial Xp/Yp presence fail-closed
    if (xp_grid is None) != (yp_grid is None):
        raise ValueError("MAT-5 file contains only one of Xp/Yp; provide both or omit both")

    xp_geom: tuple[float, float, float, float, float, float] | None = None
    if xp_grid is not None and yp_grid is not None:
        xp_geom = _validate_xp_yp_regular_cartesian(xp_grid, yp_grid)

    cg_geom: tuple[float, float, float, float, float, float] | None = None
    if input_meta is not None and input_meta.get("cgrid") is not None:
        cg = input_meta["cgrid"]
        if cg["nx"] != nx or cg["ny"] != ny:
            raise ValueError(
                f"INPUT CGRID dimensions ({cg['nx']}x{cg['ny']}) do not match MAT-5 grid ({nx}x{ny})"
            )
        if abs(cg["alpc_deg"]) > 1e-6:
            raise ValueError(
                f"Rotated INPUT CGRID (alpc={cg['alpc_deg']} deg != 0) is not supported; "
                "SWG-VIZ/1 requires East(+x)/North(+y) axis-aligned Cartesian grids"
            )
        cg_geom = (
            float(cg["x0"]),
            float(cg["y0"]),
            float(cg["lx"]),
            float(cg["ly"]),
            float(cg["dx"]),
            float(cg["dy"]),
        )

    # Check consistency between Xp/Yp and INPUT CGRID with cell-bounded tolerances
    if xp_geom is not None and cg_geom is not None:
        x0_a, y0_a, lx_a, ly_a, dx_a, dy_a = xp_geom
        x0_b, y0_b, lx_b, ly_b, dx_b, dy_b = cg_geom
        min_dx = min(dx_a, dx_b)
        min_dy = min(dy_a, dy_b)
        checks = (
            ("x0", x0_a, x0_b, _origin_tol(x0_a, x0_b, min_dx)),
            ("y0", y0_a, y0_b, _origin_tol(y0_a, y0_b, min_dy)),
            ("lx", lx_a, lx_b, _extent_tol(lx_a, lx_b, x0_a, x0_b, min_dx)),
            ("ly", ly_a, ly_b, _extent_tol(ly_a, ly_b, y0_a, y0_b, min_dy)),
            ("dx", dx_a, dx_b, _spacing_tol(dx_a, dx_b, x0_a, x0_b, nx - 1)),
            ("dy", dy_a, dy_b, _spacing_tol(dy_a, dy_b, y0_a, y0_b, ny - 1)),
        )
        for nm, a, b, tol in checks:
            if abs(a - b) > tol:
                raise ValueError(
                    f"Conflicting geometry between MAT-5 Xp/Yp ({nm}={a}) and INPUT CGRID ({nm}={b}; tol={tol:.6g})"
                )

    # Parse CLI geometry arguments
    cli_dx: float | None = None
    cli_dy: float | None = None
    cli_lx: float | None = None
    cli_ly: float | None = None
    if dx_arg is not None or dy_arg is not None or lx_arg is not None or ly_arg is not None:
        if (dx_arg is None) != (dy_arg is None):
            raise ValueError("Provide both --dx and --dy together")
        if (lx_arg is None) != (ly_arg is None):
            raise ValueError("Provide both --lx and --ly together")
        if dx_arg is not None and dy_arg is not None:
            if not (math.isfinite(dx_arg) and math.isfinite(dy_arg) and dx_arg > 0.0 and dy_arg > 0.0):
                raise ValueError(f"--dx and --dy must be finite positive numbers, got {dx_arg}, {dy_arg}")
            cli_dx, cli_dy = float(dx_arg), float(dy_arg)
            cli_lx = cli_dx * (nx - 1)
            cli_ly = cli_dy * (ny - 1)
        if lx_arg is not None and ly_arg is not None:
            if not (math.isfinite(lx_arg) and math.isfinite(ly_arg) and lx_arg > 0.0 and ly_arg > 0.0):
                raise ValueError(f"--lx and --ly must be finite positive numbers, got {lx_arg}, {ly_arg}")
            lx_c, ly_c = float(lx_arg), float(ly_arg)
            dx_c, dy_c = lx_c / (nx - 1), ly_c / (ny - 1)
            if cli_dx is not None and cli_dy is not None and cli_lx is not None and cli_ly is not None:
                if (
                    abs(cli_lx - lx_c) > _extent_tol(cli_lx, lx_c, 0.0, 0.0, min(cli_dx, dx_c))
                    or abs(cli_ly - ly_c) > _extent_tol(cli_ly, ly_c, 0.0, 0.0, min(cli_dy, dy_c))
                ):
                    raise ValueError(
                        f"Conflicting --dx/--dy ({cli_dx}, {cli_dy}) vs --lx/--ly ({lx_c}, {ly_c}) for {nx}x{ny} grid"
                    )
            cli_dx, cli_dy, cli_lx, cli_ly = dx_c, dy_c, lx_c, ly_c

    if x0_arg is not None and not math.isfinite(x0_arg):
        raise ValueError(f"--x0 must be finite, got {x0_arg!r}")
    if y0_arg is not None and not math.isfinite(y0_arg):
        raise ValueError(f"--y0 must be finite, got {y0_arg!r}")

    ref_geom = xp_geom if xp_geom is not None else cg_geom
    if ref_geom is not None:
        x0, y0, lx, ly, dx, dy = ref_geom
        source = "mat_xp_yp" if xp_geom is not None else "input_cgrid"
        # Refuse CLI spacing/extent/origin that contradicts measured Xp/Yp or CGRID
        if cli_dx is not None and cli_dy is not None and cli_lx is not None and cli_ly is not None:
            if (
                abs(cli_dx - dx) > _spacing_tol(cli_dx, dx, x0, x0, nx - 1)
                or abs(cli_dy - dy) > _spacing_tol(cli_dy, dy, y0, y0, ny - 1)
                or abs(cli_lx - lx) > _extent_tol(cli_lx, lx, x0, x0, min(cli_dx, dx))
                or abs(cli_ly - ly) > _extent_tol(cli_ly, ly, y0, y0, min(cli_dy, dy))
            ):
                raise ValueError(
                    f"CLI spacing/extent ({cli_dx}, {cli_dy}) conflicts with {source} ({dx}, {dy})"
                )
        if x0_arg is not None and abs(float(x0_arg) - x0) > _origin_tol(float(x0_arg), x0, dx):
            raise ValueError(f"CLI --x0 ({x0_arg}) conflicts with {source} x0 ({x0})")
        if y0_arg is not None and abs(float(y0_arg) - y0) > _origin_tol(float(y0_arg), y0, dy):
            raise ValueError(f"CLI --y0 ({y0_arg}) conflicts with {source} y0 ({y0})")
    elif cli_dx is not None and cli_dy is not None and cli_lx is not None and cli_ly is not None:
        x0 = float(x0_arg) if x0_arg is not None else 0.0
        y0 = float(y0_arg) if y0_arg is not None else 0.0
        lx, ly, dx, dy = cli_lx, cli_ly, cli_dx, cli_dy
        source = "cli"
    else:
        raise ValueError(
            "Cannot determine grid spacing (dx, dy): include Xp/Yp in the .mat file, "
            "pass --input <INPUT> containing CGRID, or pass explicit --dx/--dy (or --lx/--ly)."
        )

    return {
        "x0_m": float(x0),
        "y0_m": float(y0),
        "lx_m": float(lx),
        "ly_m": float(ly),
        "dx_m": float(dx),
        "dy_m": float(dy),
        "coord_system": "cartesian",
        "geometry_source": source,
    }


def compute_bed_slope(
    bot: list[list[float]], valid_mask: list[list[bool]], dx: float, dy: float
) -> list[list[float]]:
    """Compute local bed slope |grad(bathymetry)| via strictly wet-only finite differences."""
    ny = len(bot)
    nx = len(bot[0]) if ny else 0
    slope = [[0.0] * nx for _ in range(ny)]
    for j in range(ny):
        for i in range(nx):
            if not valid_mask[j][i]:
                continue
            il = i - 1 if i > 0 and valid_mask[j][i - 1] else i
            ir = i + 1 if i + 1 < nx and valid_mask[j][i + 1] else i
            dx_span = (ir - il) * dx
            gx = (bot[j][ir] - bot[j][il]) / dx_span if dx_span > 0.0 else 0.0

            jb = j - 1 if j > 0 and valid_mask[j - 1][i] else j
            jt = j + 1 if j + 1 < ny and valid_mask[j + 1][i] else j
            dy_span = (jt - jb) * dy
            gy = (bot[jt][i] - bot[jb][i]) / dy_span if dy_span > 0.0 else 0.0

            s_val = math.hypot(gx, gy)
            slope[j][i] = s_val if math.isfinite(s_val) else 0.0
    return slope


def resample_scalar(
    grid: list[list[float]],
    valid_mask: list[list[bool]],
    out_nx: int,
    out_ny: int,
    default_val: float = 0.0,
) -> list[float]:
    """Wet-aware bilinear resample from (ny, nx) -> flat row-major [out_ny * out_nx]."""
    ny = len(grid)
    nx = len(grid[0])
    if out_nx == nx and out_ny == ny:
        out_id = [default_val] * (nx * ny)
        for j in range(ny):
            row_off = j * nx
            for i in range(nx):
                if valid_mask[j][i] and math.isfinite(grid[j][i]):
                    out_id[row_off + i] = float(grid[j][i])
        return out_id

    out = [default_val] * (out_nx * out_ny)
    sx = (nx - 1) / (out_nx - 1)
    sy = (ny - 1) / (out_ny - 1)
    for oj in range(out_ny):
        fy = oj * sy
        j0 = int(fy)
        j1 = min(j0 + 1, ny - 1)
        wy = fy - j0
        jn = min(ny - 1, int(round(fy)))
        row_off = oj * out_nx
        for oi in range(out_nx):
            fx = oi * sx
            i0 = int(fx)
            i1 = min(i0 + 1, nx - 1)
            wx = fx - i0
            in_ = min(nx - 1, int(round(fx)))
            if not valid_mask[jn][in_]:
                continue
            w00 = (1.0 - wx) * (1.0 - wy) if valid_mask[j0][i0] else 0.0
            w10 = wx * (1.0 - wy) if valid_mask[j0][i1] else 0.0
            w01 = (1.0 - wx) * wy if valid_mask[j1][i0] else 0.0
            w11 = wx * wy if valid_mask[j1][i1] else 0.0
            wsum = w00 + w10 + w01 + w11
            if wsum > 0.0:
                val = (
                    w00 * grid[j0][i0]
                    + w10 * grid[j0][i1]
                    + w01 * grid[j1][i0]
                    + w11 * grid[j1][i1]
                ) / wsum
                out[row_off + oi] = val if math.isfinite(val) else default_val
    return out


def resample_angle_deg(
    grid: list[list[float]],
    valid_mask: list[list[bool]],
    out_nx: int,
    out_ny: int,
) -> list[float]:
    """Circular-safe bilinear resample of directional angles strictly into [0, 360)."""
    ny = len(grid)
    nx = len(grid[0])
    if out_nx == nx and out_ny == ny:
        out_id = [0.0] * (nx * ny)
        for j in range(ny):
            row_off = j * nx
            for i in range(nx):
                if valid_mask[j][i] and math.isfinite(grid[j][i]):
                    out_id[row_off + i] = wrap_deg_360(grid[j][i])
        return out_id

    sin_g = [[0.0] * nx for _ in range(ny)]
    cos_g = [[0.0] * nx for _ in range(ny)]
    ang_valid = [[False] * nx for _ in range(ny)]
    for j in range(ny):
        for i in range(nx):
            if valid_mask[j][i] and math.isfinite(grid[j][i]):
                rad = math.radians(grid[j][i])
                sin_g[j][i] = math.sin(rad)
                cos_g[j][i] = math.cos(rad)
                ang_valid[j][i] = True
    rs = resample_scalar(sin_g, ang_valid, out_nx, out_ny, 0.0)
    rc = resample_scalar(cos_g, ang_valid, out_nx, out_ny, 0.0)
    out = [0.0] * (out_nx * out_ny)
    for k in range(out_nx * out_ny):
        if rs[k] != 0.0 or rc[k] != 0.0:
            out[k] = wrap_deg_360(math.degrees(math.atan2(rs[k], rc[k])))
    return out


def resample_mask(mask: list[list[bool]], out_nx: int, out_ny: int) -> list[int]:
    """Nearest-neighbor resample of boolean mask -> 0/1 ints."""
    ny = len(mask)
    nx = len(mask[0])
    if out_nx == nx and out_ny == ny:
        return [1 if mask[j][i] else 0 for j in range(ny) for i in range(nx)]
    out = [0] * (out_nx * out_ny)
    sx = (nx - 1) / (out_nx - 1)
    sy = (ny - 1) / (out_ny - 1)
    for oj in range(out_ny):
        jn = min(ny - 1, int(round(oj * sy)))
        row_off = oj * out_nx
        for oi in range(out_nx):
            in_ = min(nx - 1, int(round(oi * sx)))
            out[row_off + oi] = 1 if mask[jn][in_] else 0
    return out


def encode_quant(
    vals: list[float],
    dtype: str,
    units: str,
    vmin: float | None = None,
    vmax: float | None = None,
    wrap_period: bool = False,
) -> dict:
    """Linearly quantize vals to little-endian uint16 or uint8 + base64.

    When wrap_period is True (e.g. directional degrees over [0, 360)), values
    rounding to max_i wrap cleanly to 0 so every decoded angle lies strictly
    in [min, max).
    """
    clean = [float(v) if math.isfinite(v) else 0.0 for v in vals]
    lo = float(min(clean) if vmin is None else vmin)
    hi = float(max(clean) if vmax is None else vmax)
    if not (math.isfinite(lo) and math.isfinite(hi)):
        raise ValueError(f"Non-finite quantization bounds: lo={lo!r}, hi={hi!r}")
    if hi <= lo:
        hi = lo + 1.0
    span = hi - lo

    if dtype == "uint16":
        max_i = 65535
        if wrap_period:
            q = [int(round(((v - lo) % span) / span * max_i)) % max_i for v in clean]
        else:
            q = [max(0, min(max_i, int(round((v - lo) / span * max_i)))) for v in clean]
        raw = struct.pack(f"<{len(q)}H", *q)
    elif dtype == "uint8":
        max_i = 255
        if wrap_period:
            q = [int(round(((v - lo) % span) / span * max_i)) % max_i for v in clean]
        else:
            q = [max(0, min(max_i, int(round((v - lo) / span * max_i)))) for v in clean]
        raw = bytes(q)
    else:
        raise ValueError(f"Unsupported quantization dtype: {dtype!r}")

    return {
        "dtype": dtype,
        "min": lo,
        "max": hi,
        "units": units,
        "b64": base64.b64encode(raw).decode("ascii"),
    }


def _png_chunk(chunk_type: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(chunk_type + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)


def _encode_png(width: int, height: int, bit_depth: int, color_type: int, raw_scanlines: bytes) -> bytes:
    ihdr = struct.pack(">IIBBBBB", width, height, bit_depth, color_type, 0, 0, 0)
    idat = zlib.compress(raw_scanlines, level=6)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", idat)
        + _png_chunk(b"IEND", b"")
    )


def _norm_u16(val: float, lo: float, hi: float) -> int:
    if not math.isfinite(val):
        return 0
    span = hi - lo if hi > lo else 1.0
    return max(0, min(65535, int(round((val - lo) / span * 65535.0))))


def encode_png_gray8(vals: list[float], nx: int, ny: int, lo: float, hi: float) -> bytes:
    """Encode flat row-major (j=0 South -> ny-1 North) into north-up 8-bit grayscale PNG."""
    span = hi - lo if hi > lo else 1.0
    rows = bytearray()
    for r in range(ny):
        j = ny - 1 - r  # row 0 = top = North (j = ny - 1)
        off = j * nx
        rows.append(0)
        for i in range(nx):
            v = vals[off + i]
            q = max(0, min(255, int(round((v - lo) / span * 255.0)))) if math.isfinite(v) else 0
            rows.append(q)
    return _encode_png(nx, ny, 8, 0, bytes(rows))


def encode_png_gray16(vals: list[float], nx: int, ny: int, lo: float, hi: float) -> bytes:
    """Encode flat row-major (j=0 South -> ny-1 North) into north-up 16-bit grayscale PNG."""
    rows = bytearray()
    row_fmt = f">{nx}H"
    for r in range(ny):
        j = ny - 1 - r
        off = j * nx
        rows.append(0)
        qrow = [_norm_u16(vals[off + i], lo, hi) for i in range(nx)]
        rows.extend(struct.pack(row_fmt, *qrow))
    return _encode_png(nx, ny, 16, 0, bytes(rows))


def encode_png_rgb16(
    ch_r: list[float],
    lo_r: float,
    hi_r: float,
    ch_g: list[float],
    lo_g: float,
    hi_g: float,
    ch_b: list[float],
    lo_b: float,
    hi_b: float,
    nx: int,
    ny: int,
) -> bytes:
    """Encode 3 flat row-major fields into north-up 16-bit RGB PNG (big-endian per RFC 2083)."""
    rows = bytearray()
    row_fmt = f">{nx * 3}H"
    for r in range(ny):
        j = ny - 1 - r
        off = j * nx
        rows.append(0)
        qrow: list[int] = []
        for i in range(nx):
            k = off + i
            qrow.append(_norm_u16(ch_r[k], lo_r, hi_r))
            qrow.append(_norm_u16(ch_g[k], lo_g, hi_g))
            qrow.append(_norm_u16(ch_b[k], lo_b, hi_b))
        rows.extend(struct.pack(row_fmt, *qrow))
    return _encode_png(nx, ny, 16, 2, bytes(rows))


def parse_case_spec(raw: str) -> dict:
    """Parse one repeatable --case specification string into a scenario spec dict."""
    s = raw.strip()
    if not s:
        raise ValueError("Empty --case specification")
    if "=" not in s:
        return {"mat": s}
    parts = _CASE_SPLIT_RE.split(s)
    spec: dict = {}
    allowed = {
        "mat",
        "spec",
        "input",
        "id",
        "label",
        "wlev",
        "depmin",
        "frame",
        "spec_loc",
        "spec_time",
        "rho",
        "grav",
    }
    for part in parts:
        if "=" not in part:
            raise ValueError(f"Malformed --case segment {part!r} in {raw!r}")
        k, v = part.split("=", 1)
        k = k.strip()
        v = v.strip()
        if k not in allowed:
            raise ValueError(f"Unknown --case key {k!r}; allowed: {sorted(allowed)}")
        if k in ("wlev", "depmin", "rho", "grav"):
            spec[k] = float(v)
        elif k in ("spec_loc", "spec_time"):
            spec[k] = int(v)
        else:
            spec[k] = v
    if "mat" not in spec or not spec["mat"]:
        raise ValueError(f"--case specification must include 'mat=<path>': {raw!r}")
    return spec


def _select_frames(
    frames: list[tuple[int, str | None, dict[str, list[list[float]]]]],
    frame_sel: str | None,
) -> list[tuple[int, str | None, dict[str, list[list[float]]]]]:
    """Select one or all frames while preserving original 0-based frame indices."""
    if frame_sel is None or frame_sel.lower() == "all":
        return frames
    for orig_idx, ts, fv in frames:
        if ts == frame_sel or (ts is not None and _normalize_timestamp(ts) == _normalize_timestamp(frame_sel)):
            return [(orig_idx, ts, fv)]
    try:
        idx = int(frame_sel)
    except ValueError:
        avail = [ts for _, ts, _ in frames]
        raise ValueError(
            f"Frame {frame_sel!r} not found; available frames: {avail}"
        ) from None
    if idx < 0 or idx >= len(frames):
        raise ValueError(f"Frame index {idx} out of range (0..{len(frames) - 1})")
    return [frames[idx]]


def _resolve_spec_time_for_frame(
    spec_path: str,
    spec_time_coded: bool,
    spec_timestamps: list[str],
    all_mat_frame_count: int,
    selected_frame_count: int,
    orig_frame_idx: int,
    frame_ts: str | None,
    explicit_spec_time: int | None,
) -> int:
    """Resolve and validate SPEC2D time block index for a MAT-5 frame (fail-closed on ambiguity)."""
    if explicit_spec_time is not None:
        if selected_frame_count > 1:
            raise ValueError(
                f"{spec_path}: explicit --spec-time={explicit_spec_time} is ambiguous across "
                f"{selected_frame_count} expanded frames; select a single --frame or omit --spec-time "
                "for automatic timestamp alignment"
            )
        return explicit_spec_time

    if not spec_time_coded:
        if all_mat_frame_count > 1:
            raise ValueError(
                f"{spec_path}: stationary (non-TIME) SPEC2D file cannot be unambiguously aligned "
                f"with a {all_mat_frame_count}-frame nonstationary MAT-5 file; pass explicit --spec-time 0 "
                "with a single --frame if intended"
            )
        return 0

    # Time-coded SPEC2D
    if not spec_timestamps:
        raise ValueError(f"{spec_path}: time-coded SPEC2D file contains zero time blocks")

    if frame_ts is not None:
        norm_frame = _normalize_timestamp(frame_ts)
        matches = [
            idx
            for idx, sts in enumerate(spec_timestamps)
            if _normalize_timestamp(sts) == norm_frame
        ]
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            raise ValueError(
                f"{spec_path}: duplicate SPEC2D time blocks matching MAT-5 timestamp {frame_ts!r}; "
                "pass explicit --spec-time"
            )
        raise ValueError(
            f"{spec_path}: no SPEC2D time block matches MAT-5 timestamp {frame_ts!r} "
            f"(available SPEC2D timestamps: {spec_timestamps[:8]}); pass explicit --spec-time to override"
        )

    # Stationary MAT-5 (no timestamp) paired with time-coded SPEC2D
    if len(spec_timestamps) == 1:
        return 0
    raise ValueError(
        f"{spec_path}: time-coded SPEC2D file has {len(spec_timestamps)} time blocks "
        f"({spec_timestamps[:4]}) paired with a timeless MAT-5 frame (index {orig_frame_idx}); "
        "pass explicit --spec-time <index>"
    )


def _summarize_wind(
    wx_g: list[list[float]] | None,
    wy_g: list[list[float]] | None,
    wet_mask: list[list[bool]],
    input_meta: dict | None,
    dir_convention: str,
) -> dict | None:
    if wx_g is not None and wy_g is not None:
        ny = len(wx_g)
        nx = len(wx_g[0])
        u_vals: list[float] = []
        v_vals: list[float] = []
        for j in range(ny):
            for i in range(nx):
                if wet_mask[j][i] and math.isfinite(wx_g[j][i]) and math.isfinite(wy_g[j][i]):
                    u_vals.append(wx_g[j][i])
                    v_vals.append(wy_g[j][i])
        if not u_vals:
            for j in range(ny):
                for i in range(nx):
                    if math.isfinite(wx_g[j][i]) and math.isfinite(wy_g[j][i]):
                        u_vals.append(wx_g[j][i])
                        v_vals.append(wy_g[j][i])
        if u_vals:
            u_mean = sum(u_vals) / len(u_vals)
            v_mean = sum(v_vals) / len(v_vals)
            speed = math.hypot(u_mean, v_mean)
            if dir_convention == "NAUTICAL":
                wdir = round_deg_360(math.degrees(math.atan2(-u_mean, -v_mean)), 2)
            else:
                wdir = round_deg_360(math.degrees(math.atan2(v_mean, u_mean)), 2)
            return {
                "u10_ms": round(u_mean, 4),
                "v10_ms": round(v_mean, 4),
                "speed_ms": round(speed, 4),
                "dir_deg": wdir,
                "dir_convention": dir_convention,
            }
    if input_meta and input_meta.get("wind") is not None:
        w = input_meta["wind"]
        spd = float(w["speed_ms"])
        wdir = round_deg_360(float(w["dir_deg"]), 2)
        rad = math.radians(wdir)
        if dir_convention == "NAUTICAL":
            u10 = -spd * math.sin(rad)
            v10 = -spd * math.cos(rad)
        else:
            u10 = spd * math.cos(rad)
            v10 = spd * math.sin(rad)
        return {
            "u10_ms": round(u10, 4),
            "v10_ms": round(v10, 4),
            "speed_ms": round(spd, 4),
            "dir_deg": wdir,
            "dir_convention": dir_convention,
        }
    return None


def _build_conventions(dir_convention: str) -> dict:
    if dir_convention == "NAUTICAL":
        dir_desc = "SWAN NAUTICAL (degrees clockwise from North, direction waves come FROM)"
        prop_formula = "prop_x = -sin(dir_rad), prop_y = -cos(dir_rad) in local East(+x), North(+y)"
    else:
        dir_desc = "SWAN CARTESIAN (degrees counter-clockwise from +x East, direction waves travel TOWARD)"
        prop_formula = "prop_x = cos(dir_rad), prop_y = sin(dir_rad) in local East(+x), North(+y)"
    return {
        "dir_convention": dir_convention,
        "dir_description": dir_desc,
        "prop_vector_formula": prop_formula,
        "depth_formula": "Depth(x,y) = max(bathymetry_m(x,y) + wlev_m, 0.0) where wet_mask == 1 (Depth >= depmin_m)",
        "bathymetry_sign": "metres positive down below local mean sea level (0.0 where land_mask == 1)",
        "iribarren_formula": (
            "xi = scenario_wet_bed_slope / sqrt(Hs / L0) where wet and Hs > 0.05 m and Tp > 1.0 s "
            "(clamped at 10.0, 0.0 elsewhere), L0 = 9.80665 * Tp^2 / (2*pi); "
            "<0.5 spilling, 0.5-3.3 plunging, >3.3 surging"
        ),
        "field_encoding": (
            "little-endian base64 uint16/uint8 linear quantization: "
            "val = min + (raw / maxInt) * (max - min), maxInt = 65535 (uint16) or 255 (uint8)"
        ),
    }


def _write_textures_pack(
    textures_dir: str,
    payload: dict,
    static_arrays: dict,
    scenario_arrays: list[dict],
) -> str:
    """Write lossless 8-bit/16-bit PNGs, optional .f32 spectra, and textures_manifest.json."""
    os.makedirs(textures_dir, exist_ok=True)
    nx = payload["grid"]["nx"]
    ny = payload["grid"]["ny"]

    def save_bytes(fname: str, blob: bytes) -> str:
        out_p = os.path.join(textures_dir, fname)
        with open(out_p, "wb") as f:
            f.write(blob)
        return fname

    static_manifest: dict = {}
    save_bytes("static_land_mask_u8.png", encode_png_gray8(static_arrays["land"], nx, ny, 0.0, 1.0))
    static_manifest["land_mask"] = {
        "file": "static_land_mask_u8.png",
        "format": "png_gray8",
        "bit_depth": 8,
        "color_type": 0,
        "width": nx,
        "height": ny,
        "channels": {"gray": {"name": "land_mask", "min": 0.0, "max": 1.0, "units": "0=ocean,1=land"}},
    }

    bot_meta = payload["static"]["bathymetry_m"]
    save_bytes(
        "static_bathymetry_u16.png",
        encode_png_gray16(static_arrays["bathymetry_m"], nx, ny, bot_meta["min"], bot_meta["max"]),
    )
    static_manifest["bathymetry_m"] = {
        "file": "static_bathymetry_u16.png",
        "format": "png_gray16",
        "bit_depth": 16,
        "color_type": 0,
        "width": nx,
        "height": ny,
        "channels": {
            "gray": {
                "name": "bathymetry_m",
                "min": bot_meta["min"],
                "max": bot_meta["max"],
                "units": bot_meta["units"],
            }
        },
    }

    slope_meta = payload["static"]["bed_slope"]
    save_bytes(
        "static_bed_slope_u16.png",
        encode_png_gray16(static_arrays["bed_slope"], nx, ny, slope_meta["min"], slope_meta["max"]),
    )
    static_manifest["bed_slope"] = {
        "file": "static_bed_slope_u16.png",
        "format": "png_gray16",
        "bit_depth": 16,
        "color_type": 0,
        "width": nx,
        "height": ny,
        "channels": {
            "gray": {
                "name": "bed_slope",
                "min": slope_meta["min"],
                "max": slope_meta["max"],
                "units": slope_meta["units"],
            }
        },
    }

    scenarios_manifest: list[dict] = []
    used_prefixes: set[str] = set()
    for sc, sc_arr in zip(payload["scenarios"], scenario_arrays):
        base_prefix = sanitize_id(sc["id"], "scenario")
        prefix = base_prefix
        suffix = 2
        while prefix in used_prefixes:
            prefix = f"{base_prefix}_{suffix}"
            suffix += 1
        used_prefixes.add(prefix)

        flds = sc["fields"]
        maps: dict = {}

        wet_fname = f"{prefix}_wet_mask_u8.png"
        save_bytes(wet_fname, encode_png_gray8(sc_arr["wet_mask"], nx, ny, 0.0, 1.0))
        maps["wet_mask"] = {
            "file": wet_fname,
            "format": "png_gray8",
            "bit_depth": 8,
            "color_type": 0,
            "width": nx,
            "height": ny,
            "channels": {"gray": {"name": "wet_mask", "min": 0.0, "max": 1.0, "units": "0=dry,1=wet"}},
        }

        hs_meta = flds["hs"]
        hs_fname = f"{prefix}_hs_u16.png"
        save_bytes(hs_fname, encode_png_gray16(sc_arr["hs"], nx, ny, hs_meta["min"], hs_meta["max"]))
        maps["hs"] = {
            "file": hs_fname,
            "format": "png_gray16",
            "bit_depth": 16,
            "color_type": 0,
            "width": nx,
            "height": ny,
            "channels": {"gray": {"name": "hs", "min": hs_meta["min"], "max": hs_meta["max"], "units": "m"}},
        }

        if "tp" in flds:
            tp_meta = flds["tp"]
            tp_fname = f"{prefix}_tp_u16.png"
            save_bytes(tp_fname, encode_png_gray16(sc_arr["tp"], nx, ny, tp_meta["min"], tp_meta["max"]))
            maps["tp"] = {
                "file": tp_fname,
                "format": "png_gray16",
                "bit_depth": 16,
                "color_type": 0,
                "width": nx,
                "height": ny,
                "channels": {"gray": {"name": "tp", "min": tp_meta["min"], "max": tp_meta["max"], "units": "s"}},
            }

        if "dir_deg" in flds:
            wet_vals = sc_arr["wet_mask"]
            dir_vals = sc_arr["dir_deg"]
            r_sin = [
                0.5 + 0.5 * math.sin(math.radians(dir_vals[k])) if wet_vals[k] > 0.5 else 0.5
                for k in range(nx * ny)
            ]
            g_cos = [
                0.5 + 0.5 * math.cos(math.radians(dir_vals[k])) if wet_vals[k] > 0.5 else 0.5
                for k in range(nx * ny)
            ]
            if "dspr_deg" in flds:
                dspr_meta = flds["dspr_deg"]
                b_dspr = sc_arr["dspr_deg"]
                b_lo, b_hi = dspr_meta["min"], dspr_meta["max"]
                b_info = {"name": "dspr_deg", "min": b_lo, "max": b_hi, "units": "deg"}
            else:
                b_dspr = [0.0] * (nx * ny)
                b_lo, b_hi = 0.0, 1.0
                b_info = {"name": "unused", "min": 0.0, "max": 1.0, "units": ""}
            dir_fname = f"{prefix}_dir_sincos_rgb16.png"
            save_bytes(
                dir_fname,
                encode_png_rgb16(r_sin, 0.0, 1.0, g_cos, 0.0, 1.0, b_dspr, b_lo, b_hi, nx, ny),
            )
            maps["dir_sincos"] = {
                "file": dir_fname,
                "format": "png_rgb16",
                "bit_depth": 16,
                "color_type": 2,
                "width": nx,
                "height": ny,
                "channels": {
                    "r": {"name": "0.5 + 0.5*sin(dir_rad)", "min": 0.0, "max": 1.0, "units": "encoded_sin"},
                    "g": {"name": "0.5 + 0.5*cos(dir_rad)", "min": 0.0, "max": 1.0, "units": "encoded_cos"},
                    "b": b_info,
                },
            }

        if any(k in flds for k in ("qb", "dissurf", "iribarren")):
            zeros = [0.0] * (nx * ny)
            if "qb" in flds:
                qb_m = flds["qb"]
                ch_r, lo_r, hi_r = sc_arr["qb"], qb_m["min"], qb_m["max"]
                r_info = {"name": "qb", "min": lo_r, "max": hi_r, "units": qb_m["units"]}
            else:
                ch_r, lo_r, hi_r = zeros, 0.0, 1.0
                r_info = {"name": "unused", "min": 0.0, "max": 1.0, "units": ""}
            if "dissurf" in flds:
                dis_m = flds["dissurf"]
                ch_g, lo_g, hi_g = sc_arr["dissurf"], dis_m["min"], dis_m["max"]
                g_info = {"name": "dissurf", "min": lo_g, "max": hi_g, "units": dis_m["units"]}
            else:
                ch_g, lo_g, hi_g = zeros, 0.0, 1.0
                g_info = {"name": "unused", "min": 0.0, "max": 1.0, "units": ""}
            if "iribarren" in flds:
                xi_m = flds["iribarren"]
                ch_b, lo_b, hi_b = sc_arr["iribarren"], xi_m["min"], xi_m["max"]
                b_info = {"name": "iribarren", "min": lo_b, "max": hi_b, "units": xi_m["units"]}
            else:
                ch_b, lo_b, hi_b = zeros, 0.0, 1.0
                b_info = {"name": "unused", "min": 0.0, "max": 1.0, "units": ""}
            brk_fname = f"{prefix}_breaking_rgb16.png"
            save_bytes(
                brk_fname,
                encode_png_rgb16(ch_r, lo_r, hi_r, ch_g, lo_g, hi_g, ch_b, lo_b, hi_b, nx, ny),
            )
            maps["breaking"] = {
                "file": brk_fname,
                "format": "png_rgb16",
                "bit_depth": 16,
                "color_type": 2,
                "width": nx,
                "height": ny,
                "channels": {"r": r_info, "g": g_info, "b": b_info},
            }

        if "ubot" in flds:
            ub_meta = flds["ubot"]
            ub_fname = f"{prefix}_ubot_u16.png"
            save_bytes(ub_fname, encode_png_gray16(sc_arr["ubot"], nx, ny, ub_meta["min"], ub_meta["max"]))
            maps["ubot"] = {
                "file": ub_fname,
                "format": "png_gray16",
                "bit_depth": 16,
                "color_type": 0,
                "width": nx,
                "height": ny,
                "channels": {"gray": {"name": "ubot", "min": ub_meta["min"], "max": ub_meta["max"], "units": "m/s"}},
            }

        spec_entry = None
        if sc.get("spectrum_2d") is not None:
            sp = sc["spectrum_2d"]
            sp_fname = f"{prefix}_spectrum_2d.f32"
            sp_raw = base64.b64decode(sp["energy_f32_b64"], validate=True)
            save_bytes(sp_fname, sp_raw)
            spec_entry = {
                "file": sp_fname,
                "dtype": "float32_le",
                "shape": [sp["nf"], sp["ndir"]],
                "nf": sp["nf"],
                "ndir": sp["ndir"],
                "dtheta_deg": sp["dtheta_deg"],
                "freq_type": sp["freq_type"],
                "dir_convention": sp["dir_convention"],
                "units": sp["units"],
                "freqs_hz": sp["freqs_hz"],
                "dirs_deg": sp["dirs_deg"],
            }

        sc_man = {
            "id": sc["id"],
            "file_prefix": prefix,
            "label": sc["label"],
            "timestamp": sc.get("timestamp"),
            "wlev_m": sc["wlev_m"],
            "maps": maps,
        }
        if spec_entry is not None:
            sc_man["spectrum_2d_f32"] = spec_entry
        scenarios_manifest.append(sc_man)

    manifest = {
        "schema": TEXTURES_MANIFEST_SCHEMA,
        "source_schema": SCHEMA_VERSION,
        "grid": payload["grid"],
        "row_order": "top-down_north_up",
        "row_order_description": (
            "PNG row 0 (top) corresponds to grid row j = ny - 1 (y = y0 + ly, North); "
            "PNG row ny - 1 (bottom) corresponds to j = 0 (y = y0, South); "
            "PNG col 0..nx-1 corresponds to i = 0..nx-1 (West -> East, +x)."
        ),
        "uv_mapping": dict(TEXEL_CENTER_UV_MAPPING),
        "conventions": payload["conventions"],
        "static": static_manifest,
        "scenarios": scenarios_manifest,
    }
    man_path = os.path.join(textures_dir, "textures_manifest.json")
    with open(man_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(manifest, f, indent=2, allow_nan=False)
        f.write("\n")
    return man_path


def _check_geom_compatible(
    g0: dict, g1: dict, sid0: str, sid1: str, nx: int, ny: int
) -> None:
    x0_a, y0_a = float(g0["x0_m"]), float(g0["y0_m"])
    x0_b, y0_b = float(g1["x0_m"]), float(g1["y0_m"])
    lx_a, ly_a = float(g0["lx_m"]), float(g0["ly_m"])
    lx_b, ly_b = float(g1["lx_m"]), float(g1["ly_m"])
    dx_a, dy_a = float(g0["dx_m"]), float(g0["dy_m"])
    dx_b, dy_b = float(g1["dx_m"]), float(g1["dy_m"])
    min_dx = min(dx_a, dx_b)
    min_dy = min(dy_a, dy_b)
    checks = (
        ("x0_m", x0_a, x0_b, _origin_tol(x0_a, x0_b, min_dx)),
        ("y0_m", y0_a, y0_b, _origin_tol(y0_a, y0_b, min_dy)),
        ("lx_m", lx_a, lx_b, _extent_tol(lx_a, lx_b, x0_a, x0_b, min_dx)),
        ("ly_m", ly_a, ly_b, _extent_tol(ly_a, ly_b, y0_a, y0_b, min_dy)),
        ("dx_m", dx_a, dx_b, _spacing_tol(dx_a, dx_b, x0_a, x0_b, nx - 1)),
        ("dy_m", dy_a, dy_b, _spacing_tol(dy_a, dy_b, y0_a, y0_b, ny - 1)),
    )
    for key, a, b, tol in checks:
        if abs(a - b) > tol:
            raise ValueError(
                f"Incompatible grid geometry between scenario {sid0!r} ({key}={a}) "
                f"and scenario {sid1!r} ({key}={b}; tol={tol:.6g})"
            )


def export_swg_viz(
    cases: list[dict],
    out_json: str,
    *,
    textures_dir: str | None = None,
    bottom_path: str | None = None,
    exc_val: float | None = None,
    idla: int | None = None,
    bottom_fac: float | None = None,
    out_nx: int | None = None,
    out_ny: int | None = None,
    dx: float | None = None,
    dy: float | None = None,
    lx: float | None = None,
    ly: float | None = None,
    x0: float | None = None,
    y0: float | None = None,
    dir_convention: str | None = None,
    rho_kg_m3: float | None = None,
    grav_m_s2: float | None = None,
    dataset_id: str | None = None,
    dataset_name: str | None = None,
    crs: str | None = None,
    indent: int | None = None,
) -> dict:
    """Export one or more compatible SWAN MAT-5 cases/frames to SWG-VIZ/1 JSON (+ optional PNG texture pack)."""
    if not cases:
        raise ValueError("At least one input case (--mat or --case) is required")

    expanded: list[dict] = []
    for c_idx, cspec in enumerate(cases):
        mat_path = cspec["mat"]
        mats = read_mat5(mat_path)
        if not mats:
            raise ValueError(f"{mat_path}: no numeric 2D matrices found")
        all_frames = split_mat5_frames(mats)
        selected_frames = _select_frames(all_frames, cspec.get("frame"))
        inp_meta = parse_swan_input(cspec["input"]) if cspec.get("input") else None

        # Resolve rho/grav for this case (CLI/case overrides > INPUT > None if neither given)
        eff_rho = cspec.get("rho") if cspec.get("rho") is not None else rho_kg_m3
        eff_grav = cspec.get("grav") if cspec.get("grav") is not None else grav_m_s2
        if eff_rho is None and inp_meta is not None:
            eff_rho = inp_meta["rho_kg_m3"]
        if eff_grav is None and inp_meta is not None:
            eff_grav = inp_meta["grav_m_s2"]

        spec_path = cspec.get("spec")
        spec_time_coded = False
        spec_timestamps: list[str] = []
        if spec_path:
            spec_time_coded, spec_timestamps = inspect_spc2d_times(spec_path)

        base_stem = sanitize_id(
            os.path.splitext(os.path.basename(mat_path))[0], f"case_{c_idx + 1:02d}"
        )
        for orig_idx, ts, fvars in selected_frames:
            base_id = cspec.get("id") or base_stem
            if len(selected_frames) > 1:
                sc_id = f"{base_id}_{ts}" if ts else f"{base_id}_{orig_idx:03d}"
            else:
                sc_id = base_id
            base_label = cspec.get("label") or sc_id
            sc_label = (
                f"{base_label} ({ts})"
                if (len(selected_frames) > 1 and cspec.get("label") and ts)
                else base_label
            )
            spc_obj = None
            if spec_path:
                spec_time = _resolve_spec_time_for_frame(
                    spec_path,
                    spec_time_coded,
                    spec_timestamps,
                    len(all_frames),
                    len(selected_frames),
                    orig_idx,
                    ts,
                    cspec.get("spec_time"),
                )
                spc_obj = read_spc2d(
                    spec_path,
                    loc_idx=cspec.get("spec_loc", 0),
                    time_idx=spec_time,
                    rho_kg_m3=eff_rho,
                    grav_m_s2=eff_grav,
                )
            expanded.append(
                {
                    "id": sc_id,
                    "label": sc_label,
                    "timestamp": ts,
                    "mat_path": mat_path,
                    "vars": fvars,
                    "input_meta": inp_meta,
                    "wlev_override": cspec.get("wlev"),
                    "depmin_override": cspec.get("depmin"),
                    "rho_kg_m3": eff_rho if eff_rho is not None else RHO_SWAN_DEFAULT,
                    "grav_m_s2": eff_grav if eff_grav is not None else GRAV_SWAN_DEFAULT,
                    "spectrum_2d": spc_obj,
                }
            )

    # Ensure unique scenario IDs
    seen_ids: set[str] = set()
    for item in expanded:
        cand = item["id"]
        n_suf = 2
        while cand in seen_ids:
            cand = f"{item['id']}_{n_suf}"
            n_suf += 1
        seen_ids.add(cand)
        item["id"] = cand

    # Infer native (nx, ny) and verify shape consistency across all frames
    first_vars = expanded[0]["vars"]
    hs0 = resolve_var(first_vars, "hs")
    if hs0 is None:
        raise ValueError("MAT-5 file must contain significant wave height (Hsig / HSIGN / HS)")
    native_ny = len(hs0)
    native_nx = len(hs0[0])
    if native_nx < 2 or native_ny < 2:
        raise ValueError(f"Native grid must be at least 2x2, got {native_nx}x{native_ny}")

    for item in expanded:
        f_hs = resolve_var(item["vars"], "hs")
        if f_hs is None:
            raise ValueError(f"Scenario {item['id']!r}: missing Hsig/HSIGN/HS field")
        for vname, grid in item["vars"].items():
            if len(grid) != native_ny or len(grid[0]) != native_nx:
                raise ValueError(
                    f"Scenario {item['id']!r}: variable {vname!r} has shape ({len(grid)}, {len(grid[0])}), "
                    f"expected ({native_ny}, {native_nx})"
                )

    # Determine output grid size (defaults to native)
    if (out_nx is None) != (out_ny is None):
        raise ValueError("Provide both --out-nx and --out-ny together, or omit both for native resolution")
    target_nx = native_nx if out_nx is None else out_nx
    target_ny = native_ny if out_ny is None else out_ny
    if type(target_nx) is not int or type(target_ny) is not int or target_nx < 2 or target_ny < 2:
        raise ValueError(f"Output grid dimensions must be integers >= 2, got {target_nx}x{target_ny}")

    # Validate BLOCK LAYOUT 3 for every scenario lacking Xp/Yp when INPUT is supplied (P2-2)
    for item in expanded:
        _validate_input_block_layout(
            item["mat_path"],
            resolve_var(item["vars"], "xp"),
            resolve_var(item["vars"], "yp"),
            item["input_meta"],
        )

    # Validate geometry per scenario AND cross-scenario geometry compatibility (A6 + A7 + P2-3)
    geom0 = infer_grid_geometry(
        native_nx,
        native_ny,
        resolve_var(expanded[0]["vars"], "xp"),
        resolve_var(expanded[0]["vars"], "yp"),
        expanded[0]["input_meta"],
        dx_arg=dx,
        dy_arg=dy,
        lx_arg=lx,
        ly_arg=ly,
        x0_arg=x0,
        y0_arg=y0,
    )
    for item in expanded[1:]:
        has_own_geom = (
            resolve_var(item["vars"], "xp") is not None
            or resolve_var(item["vars"], "yp") is not None
            or (item["input_meta"] is not None and item["input_meta"].get("cgrid") is not None)
            or (item["input_meta"] is not None and item["input_meta"].get("coord_system") == "spherical")
        )
        if has_own_geom:
            geom_i = infer_grid_geometry(
                native_nx,
                native_ny,
                resolve_var(item["vars"], "xp"),
                resolve_var(item["vars"], "yp"),
                item["input_meta"],
                dx_arg=dx,
                dy_arg=dy,
                lx_arg=lx,
                ly_arg=ly,
                x0_arg=x0,
                y0_arg=y0,
            )
            _check_geom_compatible(geom0, geom_i, expanded[0]["id"], item["id"], native_nx, native_ny)
    geom = geom0

    # Validate direction convention per scenario AND across scenarios fail-closed (A7)
    cli_conv: str | None = None
    if dir_convention is not None:
        u = dir_convention.strip().upper()
        if u not in ("NAUTICAL", "CARTESIAN"):
            raise ValueError(f"Invalid --dir-convention {dir_convention!r}; expected 'nautical' or 'cartesian'")
        cli_conv = u

    declared_convs: list[tuple[str, str]] = []
    for item in expanded:
        sid = item["id"]
        sc_sources: list[tuple[str, str]] = []
        im = item["input_meta"]
        if im is not None:
            sc_sources.append(("INPUT", im["dir_convention"]))
        sp = item["spectrum_2d"]
        if sp is not None and sp.get("dir_convention"):
            sc_sources.append(("SPEC2D", sp["dir_convention"]))
        if cli_conv is not None:
            for src_nm, conv_v in sc_sources:
                if conv_v != cli_conv:
                    raise ValueError(
                        f"Scenario {sid!r}: --dir-convention {cli_conv} conflicts with {src_nm} ({conv_v})"
                    )
        sc_set = {v for _, v in sc_sources}
        if len(sc_set) > 1:
            raise ValueError(
                f"Scenario {sid!r}: conflicting direction conventions within scenario: {sc_sources}"
            )
        if sc_sources:
            declared_convs.append((sid, sc_sources[0][1]))

    all_conv_set = {v for _, v in declared_convs}
    if len(all_conv_set) > 1:
        raise ValueError(
            f"Incompatible direction conventions across scenarios: {declared_convs}; "
            "all scenarios in one SWG-VIZ/1 bundle must share the same convention"
        )
    if cli_conv is not None:
        resolved_dir_conv = cli_conv
    elif declared_convs:
        resolved_dir_conv = declared_convs[0][1]
    else:
        resolved_dir_conv = "CARTESIAN"

    # Resolve water level and depmin per scenario (strictly finite, depmin >= 0; never average Watlev!)
    for item in expanded:
        sid = item["id"]
        im = item["input_meta"]
        if im is not None and (im.get("has_inpgrid_wlev") or im.get("has_readinp_wlev")):
            raise ValueError(
                f"Scenario {sid!r}: SWAN INPUT declares spatially varying INPGRID/READINP WLEV; "
                "uniform-wlev SWG-VIZ/1 export is not supported"
            )

        watlev_g = resolve_var(item["vars"], "watlev")
        fin_w: list[float] = []
        if watlev_g is not None:
            fin_w = [
                watlev_g[j][i]
                for j in range(native_ny)
                for i in range(native_nx)
                if math.isfinite(watlev_g[j][i])
            ]
            if fin_w:
                w_min, w_max = min(fin_w), max(fin_w)
                w_span_tol = max(1e-4, 8.0 * _F32_EPS * max(abs(w_min), abs(w_max), 1.0))
                if (w_max - w_min) > w_span_tol:
                    raise ValueError(
                        f"Scenario {sid!r}: MAT-5 Watlev is spatially varying "
                        f"(min={w_min:.6g}, max={w_max:.6g}); uniform-wlev export refuses averaging Watlev"
                    )

        # P4-3: verify finite Watlev independently against BOTH INPUT SET LEVEL and any CLI --wlev override
        if fin_w:
            if im is not None:
                inp_wlev = float(im["wlev_m"]) if im.get("wlev_m") is not None else 0.0
                inp_tol = max(
                    1e-4,
                    8.0 * _F32_EPS * max(abs(inp_wlev), abs(min(fin_w)), abs(max(fin_w)), 1.0),
                )
                inp_diff = max(abs(w - inp_wlev) for w in fin_w)
                if inp_diff > inp_tol:
                    raise ValueError(
                        f"Scenario {sid!r}: MAT-5 Watlev ({fin_w[0]:.6g} m) conflicts with "
                        f"INPUT SET LEVEL ({inp_wlev:.6g} m; max_diff={inp_diff:.6g}, tol={inp_tol:.6g})"
                    )
            if item["wlev_override"] is not None:
                cli_wlev = float(item["wlev_override"])
                cli_tol = max(
                    1e-4,
                    8.0 * _F32_EPS * max(abs(cli_wlev), abs(min(fin_w)), abs(max(fin_w)), 1.0),
                )
                cli_diff = max(abs(w - cli_wlev) for w in fin_w)
                if cli_diff > cli_tol:
                    raise ValueError(
                        f"Scenario {sid!r}: MAT-5 Watlev ({fin_w[0]:.6g} m) conflicts with "
                        f"CLI --wlev ({cli_wlev:.6g} m; max_diff={cli_diff:.6g}, tol={cli_tol:.6g})"
                    )

        if item["wlev_override"] is not None:
            wlev_f = float(item["wlev_override"])
        elif im is not None:
            wlev_f = float(im["wlev_m"]) if im.get("wlev_m") is not None else 0.0
        elif fin_w:
            wlev_f = float(fin_w[0])
        else:
            wlev_f = 0.0

        if not math.isfinite(wlev_f):
            raise ValueError(f"Scenario {sid!r}: non-finite wlev {wlev_f!r}")
        item["wlev_m"] = wlev_f

        depmin = item["depmin_override"]
        if depmin is None and im is not None and im.get("depmin_m") is not None:
            depmin = im["depmin_m"]
        depmin_f = float(depmin if depmin is not None else 0.05)
        if not (math.isfinite(depmin_f) and depmin_f >= 0.0):
            raise ValueError(f"Scenario {sid!r}: depmin must be finite and >= 0, got {depmin_f!r}")
        item["depmin_m"] = depmin_f

    # Resolve static bathymetry AND verify cross-scenario bathymetry compatibility (A7 + A8 + P2-4)
    bot_native: list[list[float]]
    bot_defined_mask: list[list[bool]]
    bathymetry_source: str

    if bottom_path is not None:
        # Validate INPGRID BOTTOM node-exact match against computational grid for every scenario with INPUT
        readinp_metas: list[tuple[str, dict]] = []
        inp_exc_vals: list[tuple[str, float]] = []
        for item in expanded:
            sid = item["id"]
            im = item["input_meta"]
            if im is None:
                continue
            bg_in = im.get("bottom_grid")
            if bg_in is not None:
                if bg_in.get("type") != "regular":
                    raise ValueError(
                        f"Scenario {sid!r}: --bottom requires REGULAR INPGRID BOTTOM, got {bg_in.get('type')!r}"
                    )
                if abs(bg_in["alpinp_deg"]) > 1e-6:
                    raise ValueError(
                        f"Scenario {sid!r}: rotated INPGRID BOTTOM (alpinp={bg_in['alpinp_deg']} deg != 0) "
                        "cannot be read directly with --bottom"
                    )
                if bg_in["nx"] != native_nx or bg_in["ny"] != native_ny:
                    raise ValueError(
                        f"Scenario {sid!r}: INPGRID BOTTOM dimensions ({bg_in['nx']}x{bg_in['ny']}) "
                        f"do not match computational grid ({native_nx}x{native_ny}); "
                        "--bottom requires node-exact match"
                    )
                if abs(bg_in["x0"] - geom["x0_m"]) > _origin_tol(bg_in["x0"], geom["x0_m"], min(bg_in["dx"], geom["dx_m"])):
                    raise ValueError(
                        f"Scenario {sid!r}: INPGRID BOTTOM x0 ({bg_in['x0']}) conflicts with "
                        f"computational grid x0 ({geom['x0_m']})"
                    )
                if abs(bg_in["y0"] - geom["y0_m"]) > _origin_tol(bg_in["y0"], geom["y0_m"], min(bg_in["dy"], geom["dy_m"])):
                    raise ValueError(
                        f"Scenario {sid!r}: INPGRID BOTTOM y0 ({bg_in['y0']}) conflicts with "
                        f"computational grid y0 ({geom['y0_m']})"
                    )
                if abs(bg_in["dx"] - geom["dx_m"]) > _spacing_tol(bg_in["dx"], geom["dx_m"], bg_in["x0"], geom["x0_m"], native_nx - 1):
                    raise ValueError(
                        f"Scenario {sid!r}: INPGRID BOTTOM dx ({bg_in['dx']}) conflicts with "
                        f"computational grid dx ({geom['dx_m']})"
                    )
                if abs(bg_in["dy"] - geom["dy_m"]) > _spacing_tol(bg_in["dy"], geom["dy_m"], bg_in["y0"], geom["y0_m"], native_ny - 1):
                    raise ValueError(
                        f"Scenario {sid!r}: INPGRID BOTTOM dy ({bg_in['dy']}) conflicts with "
                        f"computational grid dy ({geom['dy_m']})"
                    )
            if im.get("has_readinp_bottom"):
                if im.get("bottom_format") != "FREE":
                    raise ValueError(
                        f"Scenario {sid!r}: READINP BOTTOM format {im.get('bottom_format')!r} "
                        "is not supported by --bottom (only FREE ASCII is supported)"
                    )
                if im.get("bottom_nhedf", 0) != 0:
                    raise ValueError(
                        f"Scenario {sid!r}: READINP BOTTOM with NHEDF={im.get('bottom_nhedf')} > 0 "
                        "header lines is not supported by --bottom"
                    )
                readinp_metas.append((sid, im))
            if im.get("bottom_exc_val") is not None:
                inp_exc_vals.append((sid, float(im["bottom_exc_val"])))

        if readinp_metas:
            ref_sid, ref_im = readinp_metas[0]
            inp_idla = int(ref_im["bottom_idla"])
            inp_fac = float(ref_im["bottom_fac"])
            for sid, im in readinp_metas[1:]:
                if int(im["bottom_idla"]) != inp_idla:
                    raise ValueError(
                        f"Conflicting READINP BOTTOM idla across scenarios: {ref_sid!r}={inp_idla} vs {sid!r}={im['bottom_idla']}"
                    )
                if abs(float(im["bottom_fac"]) - inp_fac) > 1e-6 * max(1.0, abs(inp_fac)):
                    raise ValueError(
                        f"Conflicting READINP BOTTOM fac across scenarios: {ref_sid!r}={inp_fac} vs {sid!r}={im['bottom_fac']}"
                    )
            if idla is not None and idla != inp_idla:
                raise ValueError(
                    f"CLI --idla ({idla}) conflicts with INPUT READINP BOTTOM idla ({inp_idla})"
                )
            if bottom_fac is not None and abs(float(bottom_fac) - inp_fac) > 1e-6 * max(1.0, abs(inp_fac)):
                raise ValueError(
                    f"CLI --bottom-fac ({bottom_fac}) conflicts with INPUT READINP BOTTOM fac ({inp_fac})"
                )
            eff_idla = inp_idla
            eff_fac = inp_fac
        else:
            has_mat_bed = any(
                (resolve_var(it["vars"], "botlev") is not None or resolve_var(it["vars"], "depth") is not None)
                for it in expanded
            )
            if idla is None:
                if not has_mat_bed:
                    raise ValueError(
                        "Explicit --idla (1, 3, or 4) is required when --bottom is supplied without "
                        "INPUT READINP BOTTOM and MAT-5 lacks Botlev/Depth"
                    )
                eff_idla = 4
            else:
                eff_idla = idla
            eff_fac = float(bottom_fac) if bottom_fac is not None else 1.0

        if exc_val is not None:
            eff_exc = float(exc_val)
        elif inp_exc_vals:
            ref_esid, ref_ev = inp_exc_vals[0]
            for sid, ev in inp_exc_vals[1:]:
                if abs(ev - ref_ev) > 1e-5 * max(1.0, abs(ref_ev)):
                    raise ValueError(
                        f"Conflicting INPGRID BOTTOM EXC across scenarios: {ref_esid!r}={ref_ev} vs {sid!r}={ev}"
                    )
            eff_exc = ref_ev
        else:
            eff_exc = -999.0

        if not math.isfinite(eff_fac) or eff_fac == 0.0:
            raise ValueError(f"bottom_fac must be finite and non-zero, got {eff_fac!r}")
        raw_bot = read_bottom(bottom_path, native_nx, native_ny, idla=eff_idla)
        exc_tol = 1e-4 * max(1.0, abs(eff_exc))
        bot_defined_mask = [
            [
                math.isfinite(raw_bot[j][i]) and abs(raw_bot[j][i] - eff_exc) > exc_tol
                for i in range(native_nx)
            ]
            for j in range(native_ny)
        ]
        bot_native = [
            [raw_bot[j][i] * eff_fac if bot_defined_mask[j][i] else 0.0 for i in range(native_nx)]
            for j in range(native_ny)
        ]
        bathymetry_source = "bottom_file"
        # P2-4: verify supplied --bottom against every scenario's Botlev and Depth on applicable wet cells
        for item in expanded:
            sid = item["id"]
            fvars = item["vars"]
            hs_g = resolve_var(fvars, "hs")
            bg = resolve_var(fvars, "botlev")
            dg = resolve_var(fvars, "depth")
            wg = resolve_var(fvars, "watlev")
            wl_def = item["wlev_m"]
            dm = item["depmin_m"]
            if bg is None and dg is None:
                continue
            for j in range(native_ny):
                for i in range(native_nx):
                    wl_ij = wg[j][i] if (wg is not None and math.isfinite(wg[j][i])) else wl_def
                    hs_fin = hs_g is not None and math.isfinite(hs_g[j][i])
                    bot_wet = bot_defined_mask[j][i] and (bot_native[j][i] + wl_ij) > 0.0 and (bot_native[j][i] + wl_ij) >= dm
                    if dg is not None:
                        d_val = dg[j][i]
                        sc_wet_d = hs_fin and math.isfinite(d_val) and d_val > 0.0 and d_val >= dm
                        if sc_wet_d:
                            if not bot_defined_mask[j][i]:
                                raise ValueError(
                                    f"Scenario {sid!r} is wet (Depth={d_val}) where supplied --bottom "
                                    f"is excluded/undefined at (j={j}, i={i})"
                                )
                            b_inf = d_val - wl_ij
                            b0 = bot_native[j][i]
                            if abs(b_inf - b0) > max(5e-3, 1e-3 * max(1.0, abs(b0), abs(b_inf))):
                                raise ValueError(
                                    f"Supplied --bottom ({b0}) conflicts with scenario {sid!r} "
                                    f"Depth-wlev ({b_inf}) at (j={j}, i={i})"
                                )
                    if bg is not None:
                        b_sc = bg[j][i]
                        b_sc_fin = math.isfinite(b_sc)
                        sc_wet_b = (
                            hs_fin
                            and b_sc_fin
                            and (b_sc + wl_ij) > 0.0
                            and (b_sc + wl_ij) >= dm
                        )
                        if sc_wet_b or (bot_wet and b_sc_fin):
                            if not bot_defined_mask[j][i]:
                                raise ValueError(
                                    f"Scenario {sid!r} is wet (Botlev={b_sc}) where supplied --bottom "
                                    f"is excluded/undefined at (j={j}, i={i})"
                                )
                            b0 = bot_native[j][i]
                            if abs(b_sc - b0) > max(5e-3, 1e-3 * max(1.0, abs(b0), abs(b_sc))):
                                raise ValueError(
                                    f"Supplied --bottom ({b0}) conflicts with scenario {sid!r} "
                                    f"Botlev ({b_sc}) at (j={j}, i={i})"
                                )
                        elif bot_wet and hs_fin and not b_sc_fin:
                            raise ValueError(
                                f"Scenario {sid!r} has non-finite Botlev where supplied --bottom "
                                f"is wet ({bot_native[j][i]}) at (j={j}, i={i})"
                            )
    else:
        botlev_grids = [(item["id"], resolve_var(item["vars"], "botlev")) for item in expanded]
        present_bot = [(sid, bg) for sid, bg in botlev_grids if bg is not None]
        if present_bot:
            ref_sid, ref_bg = present_bot[0]
            # Verify every scenario with Botlev agrees on seabed values
            for sid, bg in present_bot[1:]:
                for j in range(native_ny):
                    for i in range(native_nx):
                        a, b = ref_bg[j][i], bg[j][i]
                        fa, fb = math.isfinite(a), math.isfinite(b)
                        if fa != fb:
                            raise ValueError(
                                f"Incompatible Botlev mask between {ref_sid!r} and {sid!r} at (j={j}, i={i})"
                            )
                        if fa and abs(a - b) > max(5e-3, 1e-3 * max(1.0, abs(a), abs(b))):
                            raise ValueError(
                                f"Incompatible Botlev between {ref_sid!r} ({a}) and {sid!r} ({b}) at (j={j}, i={i})"
                            )
            bot_defined_mask = [
                [math.isfinite(ref_bg[j][i]) for i in range(native_nx)]
                for j in range(native_ny)
            ]
            bot_native = [
                [ref_bg[j][i] if bot_defined_mask[j][i] else 0.0 for i in range(native_nx)]
                for j in range(native_ny)
            ]
            bathymetry_source = "mat_botlev"
            # Also verify scenarios that lack Botlev but carry Depth agree with ref_bg on wet cells
            for item in expanded:
                if resolve_var(item["vars"], "botlev") is not None:
                    continue
                dg = resolve_var(item["vars"], "depth")
                if dg is None:
                    continue
                wl = item["wlev_m"]
                dm = item["depmin_m"]
                for j in range(native_ny):
                    for i in range(native_nx):
                        if math.isfinite(dg[j][i]) and dg[j][i] > 0.0 and dg[j][i] >= dm:
                            if not bot_defined_mask[j][i]:
                                raise ValueError(
                                    f"Scenario {item['id']!r} is wet where {ref_sid!r} Botlev is dry at (j={j}, i={i})"
                                )
                            b_inf = dg[j][i] - wl
                            b0 = bot_native[j][i]
                            if abs(b_inf - b0) > max(5e-3, 1e-3 * max(1.0, abs(b0))):
                                raise ValueError(
                                    f"Incompatible bathymetry: {item['id']!r} Depth-wlev={b_inf} vs "
                                    f"{ref_sid!r} Botlev={b0} at (j={j}, i={i})"
                                )
        else:
            # Derive static bathymetry from Depth - wlev across wet cells; verify cross-scenario parity
            derived: list[list[float | None]] = [[None] * native_nx for _ in range(native_ny)]
            derived_src: list[list[str | None]] = [[None] * native_nx for _ in range(native_ny)]
            found_depth = False
            for item in expanded:
                dg = resolve_var(item["vars"], "depth")
                if dg is None:
                    continue
                found_depth = True
                wl = item["wlev_m"]
                dm = item["depmin_m"]
                sid = item["id"]
                for j in range(native_ny):
                    for i in range(native_nx):
                        if math.isfinite(dg[j][i]) and dg[j][i] > 0.0 and dg[j][i] >= dm:
                            b_inf = dg[j][i] - wl
                            if derived[j][i] is None:
                                derived[j][i] = b_inf
                                derived_src[j][i] = sid
                            else:
                                b0 = derived[j][i]
                                assert b0 is not None
                                if abs(b_inf - b0) > max(5e-3, 1e-3 * max(1.0, abs(b0))):
                                    raise ValueError(
                                        f"Incompatible bathymetry between {derived_src[j][i]!r} ({b0}) and "
                                        f"{sid!r} ({b_inf}) at (j={j}, i={i})"
                                    )
            if not found_depth:
                raise ValueError(
                    "Cannot determine bathymetry: include Botlev or Depth in the .mat file, "
                    "or pass --bottom <bottom.bot>."
                )
            bot_defined_mask = [
                [derived[j][i] is not None for i in range(native_nx)]
                for j in range(native_ny)
            ]
            bot_native = [
                [derived[j][i] if derived[j][i] is not None else 0.0 for i in range(native_nx)]
                for j in range(native_ny)
            ]
            bathymetry_source = "mat_depth_minus_wlev"

    # Compute per-scenario wet masks strictly applying depmin_m BEFORE any differencing (A8)
    per_sc_wet_native: list[list[list[bool]]] = []
    any_wet_native = [[False] * native_nx for _ in range(native_ny)]
    for item in expanded:
        fvars = item["vars"]
        hs_g = resolve_var(fvars, "hs")
        depth_g = resolve_var(fvars, "depth")
        botlev_g = resolve_var(fvars, "botlev")
        wlev_m = item["wlev_m"]
        depmin_m = item["depmin_m"]

        wet_s = [[False] * native_nx for _ in range(native_ny)]
        for j in range(native_ny):
            for i in range(native_nx):
                if hs_g is None or not math.isfinite(hs_g[j][i]) or not bot_defined_mask[j][i]:
                    continue
                if depth_g is not None:
                    d_val = depth_g[j][i]
                    is_wet = math.isfinite(d_val) and d_val > 0.0 and d_val >= depmin_m
                elif bottom_path is None and botlev_g is not None:
                    b_val = botlev_g[j][i]
                    d_val = b_val + wlev_m if math.isfinite(b_val) else float("nan")
                    is_wet = math.isfinite(d_val) and d_val > 0.0 and d_val >= depmin_m
                else:
                    d_val = bot_native[j][i] + wlev_m
                    is_wet = math.isfinite(d_val) and d_val > 0.0 and d_val >= depmin_m
                wet_s[j][i] = is_wet
                if is_wet:
                    any_wet_native[j][i] = True
        per_sc_wet_native.append(wet_s)

    # Static ocean mask = union of wet cells across scenarios (excludes finite dry land/dike Botlev cells!)
    # Static bed_slope uses strictly wet-only finite differences across any_wet_native.
    land_static_mask = [
        [not any_wet_native[j][i] for i in range(native_nx)]
        for j in range(native_ny)
    ]
    bot_for_static = [
        [bot_native[j][i] if any_wet_native[j][i] else 0.0 for i in range(native_nx)]
        for j in range(native_ny)
    ]
    slope_static_native = compute_bed_slope(bot_native, any_wet_native, geom["dx_m"], geom["dy_m"])

    static_land = resample_mask(land_static_mask, target_nx, target_ny)
    static_bot = resample_scalar(bot_for_static, any_wet_native, target_nx, target_ny, 0.0)
    static_slope = resample_scalar(slope_static_native, any_wet_native, target_nx, target_ny, 0.0)

    ocean_bot_vals = [static_bot[k] for k, lnd in enumerate(static_land) if lnd == 0]
    bot_min = min(0.0, min(ocean_bot_vals)) if ocean_bot_vals else 0.0

    out_dx = geom["lx_m"] / (target_nx - 1)
    out_dy = geom["ly_m"] / (target_ny - 1)

    scenarios_out: list[dict] = []
    scenario_arrays: list[dict] = []

    for item, wet_native in zip(expanded, per_sc_wet_native):
        fvars = item["vars"]
        hs_g = resolve_var(fvars, "hs")
        tp_g = resolve_var(fvars, "tp")
        tm01_g = resolve_var(fvars, "tm01")
        tm02_g = resolve_var(fvars, "tm02")
        dir_g = resolve_var(fvars, "dir")
        dspr_g = resolve_var(fvars, "dspr")
        qb_g = resolve_var(fvars, "qb")
        dis_g = resolve_var(fvars, "dissurf")
        ubot_g = resolve_var(fvars, "ubot")
        wx_g = resolve_var(fvars, "wind_x")
        wy_g = resolve_var(fvars, "wind_y")

        wlev_m = item["wlev_m"]
        hs_clean = [
            [max(0.0, hs_g[j][i]) if (hs_g is not None and wet_native[j][i]) else 0.0 for i in range(native_nx)]
            for j in range(native_ny)
        ]

        wet_out = resample_mask(wet_native, target_nx, target_ny)
        hs_out = resample_scalar(hs_clean, wet_native, target_nx, target_ny, 0.0)

        sc_fields: dict = {
            "wet_mask": encode_quant(
                [float(v) for v in wet_out], "uint8", "0=dry,1=wet", 0.0, 1.0
            ),
            "hs": encode_quant(hs_out, "uint16", "m", 0.0),
        }
        sc_arr: dict = {
            "wet_mask": [float(v) for v in wet_out],
            "hs": hs_out,
        }

        if tp_g is not None:
            tp_valid = [
                [wet_native[j][i] and math.isfinite(tp_g[j][i]) for i in range(native_nx)]
                for j in range(native_ny)
            ]
            tp_clean = [
                [max(0.0, tp_g[j][i]) if tp_valid[j][i] else 0.0 for i in range(native_nx)]
                for j in range(native_ny)
            ]
            tp_out = resample_scalar(tp_clean, tp_valid, target_nx, target_ny, 0.0)
            sc_fields["tp"] = encode_quant(tp_out, "uint16", "s", 0.0)
            sc_arr["tp"] = tp_out

            # Per-scenario wet-only bed slope stencil for Iribarren xi (A8)
            slope_sc_native = compute_bed_slope(bot_native, wet_native, geom["dx_m"], geom["dy_m"])
            xi_native = [[0.0] * native_nx for _ in range(native_ny)]
            for j in range(native_ny):
                for i in range(native_nx):
                    if not tp_valid[j][i]:
                        continue
                    h_val = hs_clean[j][i]
                    t_val = tp_clean[j][i]
                    if h_val > 0.05 and t_val > 1.0:
                        l0 = (G_ACCEL * t_val * t_val) / (2.0 * math.pi)
                        xi_val = slope_sc_native[j][i] / math.sqrt(h_val / l0)
                        xi_native[j][i] = min(xi_val, 10.0) if math.isfinite(xi_val) else 0.0
            xi_out = resample_scalar(xi_native, wet_native, target_nx, target_ny, 0.0)
            sc_fields["iribarren"] = encode_quant(xi_out, "uint16", "dimensionless", 0.0)
            sc_arr["iribarren"] = xi_out

        if tm01_g is not None:
            tm01_valid = [
                [wet_native[j][i] and math.isfinite(tm01_g[j][i]) for i in range(native_nx)]
                for j in range(native_ny)
            ]
            tm01_clean = [
                [max(0.0, tm01_g[j][i]) if tm01_valid[j][i] else 0.0 for i in range(native_nx)]
                for j in range(native_ny)
            ]
            tm01_out = resample_scalar(tm01_clean, tm01_valid, target_nx, target_ny, 0.0)
            sc_fields["tm01"] = encode_quant(tm01_out, "uint16", "s", 0.0)
            sc_arr["tm01"] = tm01_out

        if tm02_g is not None:
            tm02_valid = [
                [wet_native[j][i] and math.isfinite(tm02_g[j][i]) for i in range(native_nx)]
                for j in range(native_ny)
            ]
            tm02_clean = [
                [max(0.0, tm02_g[j][i]) if tm02_valid[j][i] else 0.0 for i in range(native_nx)]
                for j in range(native_ny)
            ]
            tm02_out = resample_scalar(tm02_clean, tm02_valid, target_nx, target_ny, 0.0)
            sc_fields["tm02"] = encode_quant(tm02_out, "uint16", "s", 0.0)
            sc_arr["tm02"] = tm02_out

        if dir_g is not None:
            dir_out = resample_angle_deg(dir_g, wet_native, target_nx, target_ny)
            dir_unit = "deg_naut_from" if resolved_dir_conv == "NAUTICAL" else "deg_cart_toward"
            sc_fields["dir_deg"] = encode_quant(
                dir_out, "uint16", dir_unit, 0.0, 360.0, wrap_period=True
            )
            sc_arr["dir_deg"] = dir_out

        if dspr_g is not None:
            dspr_valid = [
                [wet_native[j][i] and math.isfinite(dspr_g[j][i]) for i in range(native_nx)]
                for j in range(native_ny)
            ]
            dspr_clean = [
                [max(0.0, dspr_g[j][i]) if dspr_valid[j][i] else 0.0 for i in range(native_nx)]
                for j in range(native_ny)
            ]
            dspr_out = resample_scalar(dspr_clean, dspr_valid, target_nx, target_ny, 0.0)
            sc_fields["dspr_deg"] = encode_quant(dspr_out, "uint16", "deg", 0.0)
            sc_arr["dspr_deg"] = dspr_out

        if qb_g is not None:
            qb_valid = [
                [wet_native[j][i] and math.isfinite(qb_g[j][i]) for i in range(native_nx)]
                for j in range(native_ny)
            ]
            qb_clean = [
                [max(0.0, min(1.0, qb_g[j][i])) if qb_valid[j][i] else 0.0 for i in range(native_nx)]
                for j in range(native_ny)
            ]
            qb_out = resample_scalar(qb_clean, qb_valid, target_nx, target_ny, 0.0)
            sc_fields["qb"] = encode_quant(qb_out, "uint8", "fraction_0_1", 0.0, 1.0)
            sc_arr["qb"] = qb_out

        dis_units: str | None = None
        if dis_g is not None:
            dis_valid = [
                [wet_native[j][i] and math.isfinite(dis_g[j][i]) for i in range(native_nx)]
                for j in range(native_ny)
            ]
            dis_clean = [
                [max(0.0, dis_g[j][i]) if dis_valid[j][i] else 0.0 for i in range(native_nx)]
                for j in range(native_ny)
            ]
            dis_out = resample_scalar(dis_clean, dis_valid, target_nx, target_ny, 0.0)
            dis_units = "W/m^2" if (item["input_meta"] or {}).get("inrhog") == 1 else "m^2/s"
            sc_fields["dissurf"] = encode_quant(dis_out, "uint16", dis_units, 0.0)
            sc_arr["dissurf"] = dis_out

        if ubot_g is not None:
            ubot_valid = [
                [wet_native[j][i] and math.isfinite(ubot_g[j][i]) for i in range(native_nx)]
                for j in range(native_ny)
            ]
            ubot_clean = [
                [max(0.0, ubot_g[j][i]) if ubot_valid[j][i] else 0.0 for i in range(native_nx)]
                for j in range(native_ny)
            ]
            ubot_out = resample_scalar(ubot_clean, ubot_valid, target_nx, target_ny, 0.0)
            sc_fields["ubot"] = encode_quant(ubot_out, "uint16", "m/s", 0.0)
            sc_arr["ubot"] = ubot_out

        # Summary statistics (A9: only report breaking_cells when Qb or Ssurf/Dissurf exists; unit-consistent threshold)
        wet_idx = [k for k, w in enumerate(wet_out) if w == 1]
        summary: dict = {"wet_cells": len(wet_idx), "total_cells": target_nx * target_ny}
        if wet_idx:
            pk_k = max(wet_idx, key=lambda k: hs_out[k])
            summary["hs_max_m"] = round(hs_out[pk_k], 4)
            summary["hs_max_x_m"] = round(geom["x0_m"] + (pk_k % target_nx) * out_dx, 2)
            summary["hs_max_y_m"] = round(geom["y0_m"] + (pk_k // target_nx) * out_dy, 2)
        else:
            summary["hs_max_m"] = 0.0

        if "qb" in sc_arr:
            summary["qb_max"] = round(max(sc_arr["qb"]), 4)
        if "dissurf" in sc_arr:
            summary["dissurf_max"] = round(max(sc_arr["dissurf"]), 6)

        has_breaking_obs = ("qb" in sc_arr) or ("dissurf" in sc_arr)
        if has_breaking_obs:
            qb_vals = sc_arr.get("qb")
            dis_vals = sc_arr.get("dissurf")
            dis_thresh = (
                1e-4 * item["rho_kg_m3"] * item["grav_m_s2"]
                if dis_units == "W/m^2"
                else 1e-4
            )
            brk_idx = [
                k
                for k in wet_idx
                if (qb_vals is not None and qb_vals[k] > 0.01)
                or (dis_vals is not None and dis_vals[k] > dis_thresh)
            ]
            summary["breaking_cells"] = len(brk_idx)
            if "iribarren" in sc_arr:
                xi_vals = sc_arr["iribarren"]
                xi_brk = sorted(xi_vals[k] for k in brk_idx if xi_vals[k] > 0.0)
                summary["iribarren_breaking_median"] = (
                    round(xi_brk[len(xi_brk) // 2], 3) if xi_brk else 0.0
                )
                summary["iribarren_breaking_p95"] = (
                    round(xi_brk[int(0.95 * (len(xi_brk) - 1))], 3) if xi_brk else 0.0
                )

        if "tm01" in sc_arr and wet_idx:
            tm01_wet = [sc_arr["tm01"][k] for k in wet_idx if sc_arr["tm01"][k] > 0.0]
            if tm01_wet:
                summary["tm01_mean_s"] = round(sum(tm01_wet) / len(tm01_wet), 3)

        wind_summary = _summarize_wind(wx_g, wy_g, wet_native, item["input_meta"], resolved_dir_conv)
        sc_obj: dict = {
            "id": item["id"],
            "label": item["label"],
            "timestamp": item["timestamp"],
            "wlev_m": round(wlev_m, 6),
            "depmin_m": round(item["depmin_m"], 6),
            "summary": summary,
            "fields": sc_fields,
        }
        if wind_summary is not None:
            sc_obj["wind"] = wind_summary
        if item["spectrum_2d"] is not None:
            sc_obj["spectrum_2d"] = item["spectrum_2d"]

        scenarios_out.append(sc_obj)
        scenario_arrays.append(sc_arr)

    meta_id = sanitize_id(
        dataset_id or os.path.splitext(os.path.basename(out_json))[0],
        "swan_dataset",
    )
    metadata: dict = {
        "id": meta_id,
        "name": dataset_name or meta_id,
        "coord_system": geom["coord_system"],
        "geometry_source": geom["geometry_source"],
        "bathymetry_source": bathymetry_source,
        "generator": "swg_viz",
    }
    if crs:
        metadata["crs"] = crs

    payload = {
        "schema": SCHEMA_VERSION,
        "metadata": metadata,
        "grid": {
            "nx": target_nx,
            "ny": target_ny,
            "native_nx": native_nx,
            "native_ny": native_ny,
            "x0_m": round(geom["x0_m"], 6) if abs(geom["x0_m"]) >= 1e-3 or geom["x0_m"] == 0.0 else geom["x0_m"],
            "y0_m": round(geom["y0_m"], 6) if abs(geom["y0_m"]) >= 1e-3 or geom["y0_m"] == 0.0 else geom["y0_m"],
            "lx_m": round(geom["lx_m"], 6) if geom["lx_m"] >= 1e-3 else geom["lx_m"],
            "ly_m": round(geom["ly_m"], 6) if geom["ly_m"] >= 1e-3 else geom["ly_m"],
            "dx_m": round(out_dx, 6) if out_dx >= 1e-3 else out_dx,
            "dy_m": round(out_dy, 6) if out_dy >= 1e-3 else out_dy,
            "layout": "row-major [j * nx + i], i=0..nx-1 (West->East, +x), j=0..ny-1 (South->North, +y)",
        },
        "conventions": _build_conventions(resolved_dir_conv),
        "static": {
            "land_mask": encode_quant(
                [float(v) for v in static_land], "uint8", "0=ocean,1=land", 0.0, 1.0
            ),
            "bathymetry_m": encode_quant(static_bot, "uint16", "m", bot_min),
            "bed_slope": encode_quant(static_slope, "uint16", "tan(beta)", 0.0),
        },
        "scenarios": scenarios_out,
    }

    out_dir = os.path.dirname(os.path.abspath(out_json))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(out_json, "w", encoding="utf-8", newline="\n") as f:
        if indent is not None:
            json.dump(payload, f, indent=indent, allow_nan=False)
            f.write("\n")
        else:
            json.dump(payload, f, separators=(",", ":"), allow_nan=False)

    if textures_dir is not None:
        _write_textures_pack(
            textures_dir,
            payload,
            {
                "land": [float(v) for v in static_land],
                "bathymetry_m": static_bot,
                "bed_slope": static_slope,
            },
            scenario_arrays,
        )

    # A5: fail-closed self-validation of emitted JSON + texture pack before reporting success
    from .validate import validate_swg_viz

    ok, errs, _ = validate_swg_viz(out_json, textures_dir=textures_dir)
    if not ok:
        raise ValueError(
            "Exported SWG-VIZ/1 artifact failed strict self-validation: " + "; ".join(errs[:5])
        )

    return payload
