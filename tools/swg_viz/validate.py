"""Strict fail-closed validator for SWG-VIZ/1 JSON and optional PNG texture packs.

Standard library only (runs cleanly under `python3 -I -B`).
Uses `tools/swgcmp/strictjson.py` to reject NaN/Infinity tokens, float64 overflows,
and duplicate keys at any depth without importing NumPy.
"""

import base64
import importlib.util
import math
import os
import re
import struct
import zlib

from . import SCHEMA_VERSION, TEXTURES_MANIFEST_SCHEMA
from .export import (
    TEXEL_CENTER_UV_MAPPING,
    _ENDENS_UNITS,
    _VADENS_UNITS,
    _normalize_spec_unit,
    compute_dtheta_deg,
)

_TOOLS_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load_strictjson():
    """Load tools/swgcmp/strictjson.py directly (pure stdlib; avoids swgcmp/__init__.py numpy import)."""
    mod_path = os.path.join(_TOOLS_DIR, "swgcmp", "strictjson.py")
    spec = importlib.util.spec_from_file_location("_swg_viz_strictjson", mod_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load strictjson helper from {mod_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_STRICTJSON = _load_strictjson()
StrictJSONError = _STRICTJSON.StrictJSONError
loads_strict = _STRICTJSON.loads_strict

_SURROGATE_RE = re.compile(r"[\ud800-\udfff]")
_PNG_SIG = b"\x89PNG\r\n\x1a\n"
_PNG_CHANNELS = {0: 1, 2: 3, 4: 2, 6: 4}

# Exact per-field schema specification: (dtype, allowed_units_tuple_or_None_for_dir, require_nonneg, exact_bounds)
_FIELD_SPECS = {
    "wet_mask": ("uint8", ("0=dry,1=wet",), True, (0.0, 1.0)),
    "hs": ("uint16", ("m",), True, None),
    "tp": ("uint16", ("s",), True, None),
    "tm01": ("uint16", ("s",), True, None),
    "tm02": ("uint16", ("s",), True, None),
    "dir_deg": ("uint16", None, True, (0.0, 360.0)),
    "dspr_deg": ("uint16", ("deg",), True, None),
    "qb": ("uint8", ("fraction_0_1",), True, (0.0, 1.0)),
    "dissurf": ("uint16", ("m^2/s", "W/m^2"), True, None),
    "iribarren": ("uint16", ("dimensionless",), True, None),
    "ubot": ("uint16", ("m/s",), True, None),
}

_STATIC_SPECS = {
    "land_mask": ("uint8", ("0=ocean,1=land",), True, (0.0, 1.0)),
    "bathymetry_m": ("uint16", ("m",), False, None),
    "bed_slope": ("uint16", ("tan(beta)",), True, None),
}


def _is_exact_int(x) -> bool:
    return type(x) is int


def _is_exact_num(x) -> bool:
    return type(x) is int or (type(x) is float and math.isfinite(x))


def _exact_json_equal(a, b) -> bool:
    """Type-exact structural equality for JSON values (distinguishes bool vs int, float equality)."""
    if type(a) is not type(b):
        return False
    if type(a) is dict:
        if set(a.keys()) != set(b.keys()):
            return False
        return all(_exact_json_equal(a[k], b[k]) for k in a)
    if type(a) is list:
        if len(a) != len(b):
            return False
        return all(_exact_json_equal(x, y) for x, y in zip(a, b))
    if type(a) is float:
        return math.isfinite(a) and math.isfinite(b) and a == b
    return a == b


def _num_close(a, b, tol: float = 1e-9) -> bool:
    if not (_is_exact_num(a) and _is_exact_num(b)):
        return False
    fa, fb = float(a), float(b)
    return abs(fa - fb) <= max(tol, 1e-9 * max(1.0, abs(fa), abs(fb)))


def _check_no_surrogates_or_nonfinite(obj, path: str, errs: list[str]) -> None:
    t = type(obj)
    if t is float:
        if not math.isfinite(obj):
            errs.append(f"{path}: non-finite float {obj!r}")
    elif t is str:
        if _SURROGATE_RE.search(obj):
            errs.append(f"{path}: lone UTF-16 surrogate in string")
    elif t is dict:
        for k, v in obj.items():
            if type(k) is not str:
                errs.append(f"{path}: non-string key {k!r}")
                continue
            if _SURROGATE_RE.search(k):
                errs.append(f"{path}.{k!r}: lone UTF-16 surrogate in key")
            _check_no_surrogates_or_nonfinite(v, f"{path}.{k}", errs)
    elif t is list:
        for idx, v in enumerate(obj):
            _check_no_surrogates_or_nonfinite(v, f"{path}[{idx}]", errs)


def load_strict_json_file(path: str):
    """Read a JSON file strictly (UTF-8, no NUL bytes, no NaN/Inf, no duplicate keys)."""
    with open(path, "rb") as f:
        raw = f.read()
    if b"\x00" in raw:
        raise StrictJSONError("NUL byte in JSON file")
    try:
        text = raw.decode("utf-8", errors="strict")
    except UnicodeDecodeError as exc:
        raise StrictJSONError(f"invalid UTF-8: {exc}") from None
    return loads_strict(text)


def decode_quant_raw(field: dict, expected_n: int, label: str = "field") -> tuple[list[float], tuple[int, ...] | bytes]:
    """Decode and strictly verify one quantized uint16/uint8 base64 buffer, returning (floats, raw_codes)."""
    if type(field) is not dict:
        raise ValueError(f"{label}: expected object, got {type(field).__name__}")
    for key in ("dtype", "min", "max", "units", "b64"):
        if key not in field:
            raise ValueError(f"{label}: missing required key {key!r}")
    dtype = field["dtype"]
    lo = field["min"]
    hi = field["max"]
    units = field["units"]
    b64 = field["b64"]
    if type(dtype) is not str or type(units) is not str or type(b64) is not str:
        raise ValueError(f"{label}: dtype, units, and b64 must be strings")
    if not (_is_exact_num(lo) and _is_exact_num(hi)):
        raise ValueError(f"{label}: min/max must be finite numbers")
    lo_f = float(lo)
    hi_f = float(hi)
    if hi_f <= lo_f:
        raise ValueError(f"{label}: max ({hi_f}) must be strictly greater than min ({lo_f})")

    try:
        raw = base64.b64decode(b64, validate=True)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"{label}: invalid base64 payload: {exc}") from None

    if dtype == "uint16":
        if len(raw) != expected_n * 2:
            raise ValueError(
                f"{label}: uint16 byte length {len(raw)} != expected {expected_n * 2}"
            )
        vals: tuple[int, ...] | bytes = struct.unpack(f"<{expected_n}H", raw)
        scale = (hi_f - lo_f) / 65535.0
    elif dtype == "uint8":
        if len(raw) != expected_n:
            raise ValueError(
                f"{label}: uint8 byte length {len(raw)} != expected {expected_n}"
            )
        vals = raw
        scale = (hi_f - lo_f) / 255.0
    else:
        raise ValueError(f"{label}: unsupported dtype {dtype!r} (expected 'uint16' or 'uint8')")

    out = [lo_f + v * scale for v in vals]
    if not all(math.isfinite(x) for x in out):
        raise ValueError(f"{label}: non-finite decoded value")
    return out, vals


def decode_quant(field: dict, expected_n: int, label: str = "field") -> list[float]:
    """Decode and strictly verify one quantized uint16/uint8 base64 buffer."""
    out, _ = decode_quant_raw(field, expected_n, label=label)
    return out


def validate_png_bytes(
    raw: bytes,
    expected_w: int,
    expected_h: int,
    expected_bit_depth: int,
    expected_color_type: int,
    label: str = "png",
) -> bytes:
    """Strictly verify PNG signature, IHDR, IDAT, IEND, CRCs, zero text chunks, and scanline size.

    Returns the decompressed scanlines bytes on success; raises ValueError on any defect.
    """
    if len(raw) < 33 or raw[:8] != _PNG_SIG:
        raise ValueError(f"{label}: invalid PNG signature or truncated file")

    pos = 8
    ihdr_seen = False
    idat = bytearray()
    iend_seen = False
    chunk_idx = 0

    while pos + 12 <= len(raw):
        length = struct.unpack_from(">I", raw, pos)[0]
        ctype = raw[pos + 4 : pos + 8]
        data_start = pos + 8
        data_end = data_start + length
        crc_end = data_end + 4
        if crc_end > len(raw):
            raise ValueError(f"{label}: truncated chunk {ctype!r} at offset {pos}")
        payload = raw[data_start:data_end]
        crc_got = struct.unpack_from(">I", raw, data_end)[0]
        crc_want = zlib.crc32(ctype + payload) & 0xFFFFFFFF
        if crc_got != crc_want:
            raise ValueError(
                f"{label}: CRC mismatch in chunk {ctype!r} (got 0x{crc_got:08x}, want 0x{crc_want:08x})"
            )

        if ctype in (b"tEXt", b"zTXt", b"iTXt"):
            raise ValueError(f"{label}: unexpected PNG metadata text chunk {ctype.decode('ascii')}")

        if ctype == b"IHDR":
            if chunk_idx != 0 or ihdr_seen or length != 13:
                raise ValueError(f"{label}: invalid or misplaced IHDR chunk")
            w, h, bd, ct, comp, filt, interlace = struct.unpack(">IIBBBBB", payload)
            if (w, h) != (expected_w, expected_h):
                raise ValueError(
                    f"{label}: IHDR dimensions ({w}, {h}) != expected ({expected_w}, {expected_h})"
                )
            if bd != expected_bit_depth or ct != expected_color_type:
                raise ValueError(
                    f"{label}: IHDR (bit_depth={bd}, color_type={ct}) != "
                    f"expected ({expected_bit_depth}, {expected_color_type})"
                )
            if comp != 0 or filt != 0 or interlace != 0:
                raise ValueError(
                    f"{label}: unsupported PNG compression/filter/interlace ({comp}, {filt}, {interlace})"
                )
            ihdr_seen = True
        elif ctype == b"IDAT":
            if not ihdr_seen or iend_seen:
                raise ValueError(f"{label}: IDAT out of order")
            idat.extend(payload)
        elif ctype == b"IEND":
            if length != 0:
                raise ValueError(f"{label}: IEND chunk has non-zero length {length}")
            if crc_end != len(raw):
                raise ValueError(f"{label}: trailing bytes after IEND ({len(raw) - crc_end} B)")
            iend_seen = True
            pos = crc_end
            break

        pos = crc_end
        chunk_idx += 1

    if not ihdr_seen or not idat or not iend_seen or pos != len(raw):
        raise ValueError(f"{label}: incomplete PNG structure")

    try:
        scanlines = zlib.decompress(bytes(idat))
    except zlib.error as exc:
        raise ValueError(f"{label}: invalid IDAT zlib stream: {exc}") from None

    nch = _PNG_CHANNELS.get(expected_color_type)
    if nch is None:
        raise ValueError(f"{label}: unsupported PNG color_type {expected_color_type}")
    bytes_per_pixel = nch * (expected_bit_depth // 8)
    expected_scan_len = expected_h * (1 + expected_w * bytes_per_pixel)
    if len(scanlines) != expected_scan_len:
        raise ValueError(
            f"{label}: decompressed scanlines length {len(scanlines)} != expected {expected_scan_len}"
        )
    stride = 1 + expected_w * bytes_per_pixel
    for row in range(expected_h):
        if scanlines[row * stride] > 4:
            raise ValueError(f"{label}: invalid PNG filter byte {scanlines[row * stride]} at row {row}")
    return scanlines


def decode_png_filter0(raw: bytes, width: int, height: int, bit_depth: int, color_type: int) -> list:
    """Decode a validated filter-0 PNG into row-major rows[r][c] (int for gray, tuple for RGB)."""
    scanlines = validate_png_bytes(raw, width, height, bit_depth, color_type, label="png_decode")
    nch = _PNG_CHANNELS[color_type]
    sample_bytes = bit_depth // 8
    stride = 1 + width * nch * sample_bytes
    rows = []
    for r in range(height):
        off = r * stride
        if scanlines[off] != 0:
            raise ValueError(f"decode_png_filter0: expected filter 0 at row {r}, got {scanlines[off]}")
        payload = scanlines[off + 1 : off + stride]
        if bit_depth == 8 and nch == 1:
            rows.append(list(payload))
        elif bit_depth == 16 and nch == 1:
            rows.append(list(struct.unpack(f">{width}H", payload)))
        elif bit_depth == 16 and nch == 3:
            flat = struct.unpack(f">{width * 3}H", payload)
            rows.append([(flat[3 * c], flat[3 * c + 1], flat[3 * c + 2]) for c in range(width)])
        else:
            raise ValueError(f"Unsupported decode combination bit_depth={bit_depth}, color_type={color_type}")
    return rows


def _circ_dist_deg(a: float, b: float) -> float:
    d = abs((a - b) % 360.0)
    return min(d, 360.0 - d)


def _validate_spectrum_2d(sp: dict, tag: str, expected_dir_conv: str | None, errs: list[str]) -> None:
    if type(sp) is not dict:
        errs.append(f"{tag}.spectrum_2d: expected object, got {type(sp).__name__}")
        return
    req = (
        "nf",
        "ndir",
        "dtheta_deg",
        "freq_type",
        "dir_convention",
        "quantity",
        "units",
        "freqs_hz",
        "dirs_deg",
        "energy_f32_b64",
        "hs_from_spec_m",
        "tp_from_spec_s",
        "pk_dir_deg",
    )
    missing = [k for k in req if k not in sp]
    if missing:
        errs.append(f"{tag}.spectrum_2d: missing required keys {missing}")
        return

    nf, ndir = sp["nf"], sp["ndir"]
    if not (_is_exact_int(nf) and nf >= 2 and _is_exact_int(ndir) and ndir >= 2):
        errs.append(f"{tag}.spectrum_2d: nf={nf!r}, ndir={ndir!r} must be ints >= 2")
        return
    if sp["freq_type"] not in ("ABS", "REL"):
        errs.append(f"{tag}.spectrum_2d: invalid freq_type {sp['freq_type']!r}")
    if sp["dir_convention"] not in ("NAUTICAL", "CARTESIAN"):
        errs.append(f"{tag}.spectrum_2d: invalid dir_convention {sp['dir_convention']!r}")
    elif expected_dir_conv is not None and sp["dir_convention"] != expected_dir_conv:
        errs.append(
            f"{tag}.spectrum_2d: dir_convention {sp['dir_convention']!r} != "
            f"dataset conventions.dir_convention {expected_dir_conv!r}"
        )

    if not (_is_exact_num(sp["dtheta_deg"]) and float(sp["dtheta_deg"]) > 0.0):
        errs.append(f"{tag}.spectrum_2d: dtheta_deg must be positive finite number")
        return

    qname = sp["quantity"]
    qunits = sp["units"]
    if type(qname) is not str or type(qunits) is not str:
        errs.append(f"{tag}.spectrum_2d: quantity and units must be strings")
        return
    q_low = qname.lower()
    u_norm = _normalize_spec_unit(qunits)
    rho_grav: float | None = None
    if q_low == "vadens":
        if u_norm not in _VADENS_UNITS:
            errs.append(f"{tag}.spectrum_2d: unsupported VaDens units {qunits!r}")
            return
    elif q_low == "endens":
        if u_norm not in _ENDENS_UNITS:
            errs.append(f"{tag}.spectrum_2d: unsupported EnDens units {qunits!r}")
            return
        rho_v = sp.get("rho_kg_m3")
        grav_v = sp.get("grav_m_s2")
        if not (_is_exact_num(rho_v) and float(rho_v) > 0.0 and _is_exact_num(grav_v) and float(grav_v) > 0.0):
            errs.append(
                f"{tag}.spectrum_2d: EnDens requires positive finite rho_kg_m3 and grav_m_s2"
            )
            return
        rho_grav = float(rho_v) * float(grav_v)
    else:
        errs.append(f"{tag}.spectrum_2d: unsupported quantity {qname!r}")
        return

    freqs = sp["freqs_hz"]
    dirs = sp["dirs_deg"]
    if type(freqs) is not list or len(freqs) != nf:
        errs.append(f"{tag}.spectrum_2d: freqs_hz length mismatch (expected {nf})")
        return
    if type(dirs) is not list or len(dirs) != ndir:
        errs.append(f"{tag}.spectrum_2d: dirs_deg length mismatch (expected {ndir})")
        return
    if not all(_is_exact_num(v) and float(v) > 0.0 for v in freqs):
        errs.append(f"{tag}.spectrum_2d: all freqs_hz must be positive finite numbers")
        return
    for k in range(nf - 1):
        if float(freqs[k + 1]) <= float(freqs[k]):
            errs.append(f"{tag}.spectrum_2d: freqs_hz must be strictly increasing")
            return
    if not all(_is_exact_num(d) and 0.0 <= float(d) < 360.0 for d in dirs):
        errs.append(f"{tag}.spectrum_2d: all dirs_deg must lie in [0, 360)")
        return

    # Independently validate angular spacing and dtheta_deg (A4)
    try:
        want_dtheta = compute_dtheta_deg([float(d) for d in dirs])
    except ValueError as exc:
        errs.append(f"{tag}.spectrum_2d: invalid dirs_deg spacing: {exc}")
        return
    dtheta = float(sp["dtheta_deg"])
    if abs(dtheta - want_dtheta) > max(1e-3, 1e-3 * want_dtheta):
        errs.append(
            f"{tag}.spectrum_2d: dtheta_deg={dtheta} differs from actual dirs_deg spacing {want_dtheta:.6f}"
        )
        return

    for num_k in ("hs_from_spec_m", "tp_from_spec_s", "pk_dir_deg"):
        if not _is_exact_num(sp[num_k]):
            errs.append(f"{tag}.spectrum_2d: {num_k} must be a finite number")
            return
    hs_stored = float(sp["hs_from_spec_m"])
    tp_stored = float(sp["tp_from_spec_s"])
    pk_dir_stored = float(sp["pk_dir_deg"])
    if hs_stored < 0.0 or tp_stored < 0.0:
        errs.append(f"{tag}.spectrum_2d: hs_from_spec_m and tp_from_spec_s must be >= 0")
    if not (0.0 <= pk_dir_stored < 360.0):
        errs.append(f"{tag}.spectrum_2d: pk_dir_deg ({pk_dir_stored}) must lie in [0, 360)")

    b64 = sp["energy_f32_b64"]
    if type(b64) is not str:
        errs.append(f"{tag}.spectrum_2d: energy_f32_b64 must be a string")
        return
    try:
        raw_e = base64.b64decode(b64, validate=True)
    except (ValueError, TypeError) as exc:
        errs.append(f"{tag}.spectrum_2d: invalid base64: {exc}")
        return
    if len(raw_e) != nf * ndir * 4:
        errs.append(
            f"{tag}.spectrum_2d: energy byte length {len(raw_e)} != expected {nf * ndir * 4}"
        )
        return
    e_flat = struct.unpack(f"<{nf * ndir}f", raw_e)
    if not all(math.isfinite(x) and x >= 0.0 for x in e_flat):
        errs.append(f"{tag}.spectrum_2d: non-finite or negative spectral energy value")
        return

    # Independently recompute Hs, Tp, and pk_dir from encoded energy matrix (A2 + A4)
    ef = [sum(e_flat[k * ndir : (k + 1) * ndir]) * want_dtheta for k in range(nf)]
    m0 = 0.0
    for k in range(nf - 1):
        m0 += 0.5 * (ef[k] + ef[k + 1]) * (float(freqs[k + 1]) - float(freqs[k]))
    m0_var = m0 / rho_grav if rho_grav is not None else m0
    hs_recalc = 4.0 * math.sqrt(max(m0_var, 0.0))
    hs_tol = max(2e-3, 1e-3 * max(hs_recalc, hs_stored))
    if abs(hs_recalc - hs_stored) > hs_tol:
        errs.append(
            f"{tag}.spectrum_2d: stored hs_from_spec_m={hs_stored:.4f} differs from "
            f"re-integrated 4*sqrt(m0)={hs_recalc:.4f} (tol={hs_tol:.4f})"
        )

    max_ef = max(ef)
    if max_ef > 0.0:
        peak_ks = [k for k in range(nf) if ef[k] >= max_ef * (1.0 - 1e-5)]
        tp_ok = False
        dir_ok = False
        for pk_k in peak_ks:
            tp_cand = 1.0 / float(freqs[pk_k])
            if abs(tp_cand - tp_stored) <= max(2e-3, 1e-3 * tp_cand):
                tp_ok = True
            row = e_flat[pk_k * ndir : (pk_k + 1) * ndir]
            max_row = max(row)
            if max_row > 0.0:
                for d_idx, rv in enumerate(row):
                    if rv >= max_row * (1.0 - 1e-5) and _circ_dist_deg(float(dirs[d_idx]), pk_dir_stored) <= 0.02:
                        dir_ok = True
                        break
        if not tp_ok:
            tp_want = 1.0 / float(freqs[peak_ks[0]])
            errs.append(
                f"{tag}.spectrum_2d: stored tp_from_spec_s={tp_stored:.3f} does not match "
                f"encoded spectral peak {tp_want:.3f}"
            )
        if not dir_ok:
            errs.append(
                f"{tag}.spectrum_2d: stored pk_dir_deg={pk_dir_stored:.2f} does not match "
                "peak direction of encoded spectral energy"
            )
    else:
        if hs_stored != 0.0 or tp_stored != 0.0 or pk_dir_stored != 0.0:
            errs.append(
                f"{tag}.spectrum_2d: all-zero spectrum must have hs=0, tp=0, pk_dir=0 "
                f"(got {hs_stored}, {tp_stored}, {pk_dir_stored})"
            )


def _check_channel_spec(
    ch_obj, want_name: str, want_min: float, want_max: float, want_units: str, label: str, errs: list[str]
) -> None:
    if type(ch_obj) is not dict:
        errs.append(f"{label}: expected channel object")
        return
    if ch_obj.get("name") != want_name:
        errs.append(f"{label}: channel name {ch_obj.get('name')!r} != {want_name!r}")
    if not _num_close(ch_obj.get("min"), want_min, tol=1e-6):
        errs.append(f"{label}: channel min {ch_obj.get('min')!r} != {want_min!r}")
    if not _num_close(ch_obj.get("max"), want_max, tol=1e-6):
        errs.append(f"{label}: channel max {ch_obj.get('max')!r} != {want_max!r}")
    if ch_obj.get("units") != want_units:
        errs.append(f"{label}: channel units {ch_obj.get('units')!r} != {want_units!r}")


def _validate_textures_dir(
    textures_dir: str,
    data: dict,
    decoded_static: dict[str, list[float]],
    decoded_scenarios: dict[str, dict[str, list[float]]],
    errs: list[str],
) -> None:
    """Strictly verify textures_manifest.json, every PNG structure/CRC, and pixel parity vs JSON."""
    if not os.path.isdir(textures_dir):
        errs.append(f"textures_dir: directory does not exist: {textures_dir}")
        return
    man_path = os.path.join(textures_dir, "textures_manifest.json")
    if not os.path.isfile(man_path):
        errs.append(f"textures_dir: missing textures_manifest.json in {textures_dir}")
        return
    try:
        man = load_strict_json_file(man_path)
    except (OSError, StrictJSONError, ValueError) as exc:
        errs.append(f"textures_manifest.json: strict JSON parse failed: {exc}")
        return
    if type(man) is not dict:
        errs.append("textures_manifest.json: top-level document must be a JSON object")
        return
    _check_no_surrogates_or_nonfinite(man, "textures_manifest", errs)

    if man.get("schema") != TEXTURES_MANIFEST_SCHEMA:
        errs.append(
            f"textures_manifest.json: schema {man.get('schema')!r} != {TEXTURES_MANIFEST_SCHEMA!r}"
        )
    if man.get("source_schema") != SCHEMA_VERSION:
        errs.append(
            f"textures_manifest.json: source_schema {man.get('source_schema')!r} != {SCHEMA_VERSION!r}"
        )
    if man.get("row_order") != "top-down_north_up":
        errs.append(f"textures_manifest.json: unexpected row_order {man.get('row_order')!r}")

    # A1: Full grid and conventions parity with JSON
    if not _exact_json_equal(man.get("grid"), data["grid"]):
        errs.append("textures_manifest.json: grid object does not match SWG-VIZ/1 JSON exactly")
        return
    if not _exact_json_equal(man.get("conventions"), data["conventions"]):
        errs.append("textures_manifest.json: conventions object does not match SWG-VIZ/1 JSON exactly")
    # A10: Verify texel-center UV mapping metadata
    if not _exact_json_equal(man.get("uv_mapping"), TEXEL_CENTER_UV_MAPPING):
        errs.append("textures_manifest.json: uv_mapping does not match texel-center specification")

    nx = data["grid"]["nx"]
    ny = data["grid"]["ny"]
    seen_files: set[str] = set()

    def load_and_check_png(entry, want_fmt: str, want_bd: int, want_ct: int, label: str):
        if type(entry) is not dict:
            errs.append(f"{label}: expected map entry object")
            return None
        fname = entry.get("file")
        fmt = entry.get("format")
        bd = entry.get("bit_depth")
        ct = entry.get("color_type")
        w = entry.get("width")
        h = entry.get("height")
        if type(fname) is not str or not fname or "/" in fname or "\\" in fname:
            errs.append(f"{label}: invalid file name {fname!r}")
            return None
        if fname in seen_files:
            errs.append(f"{label}: duplicate aliased texture filename {fname!r}")
            return None
        seen_files.add(fname)
        if fmt != want_fmt or bd != want_bd or ct != want_ct or not (_is_exact_int(bd) and _is_exact_int(ct)):
            errs.append(
                f"{label}: format/bit_depth/color_type ({fmt!r}, {bd!r}, {ct!r}) != "
                f"expected ({want_fmt!r}, {want_bd}, {want_ct})"
            )
            return None
        if not (_is_exact_int(w) and _is_exact_int(h)) or (w, h) != (nx, ny):
            errs.append(f"{label}: map dims ({w!r}, {h!r}) != grid ({nx}, {ny})")
            return None
        fpath = os.path.join(textures_dir, fname)
        if not os.path.isfile(fpath):
            errs.append(f"{label}: missing PNG file {fname}")
            return None
        try:
            with open(fpath, "rb") as f:
                raw_png = f.read()
            return decode_png_filter0(raw_png, nx, ny, want_bd, want_ct)
        except (OSError, ValueError) as exc:
            errs.append(f"{label}: {exc}")
            return None

    def compare_gray_pixels(
        rows: list, json_vals: list[float], lo: float, hi: float, max_i: int, label: str
    ) -> None:
        scale = (hi - lo) / float(max_i)
        tol = scale + 1e-6
        for j in range(ny):
            r_png = ny - 1 - j
            png_row = rows[r_png]
            off = j * nx
            for i in range(nx):
                pv = lo + png_row[i] * scale
                jv = json_vals[off + i]
                if abs(pv - jv) > tol:
                    errs.append(
                        f"{label}: pixel mismatch at (j={j}, i={i}): png={pv:.6f} vs json={jv:.6f} (tol={tol:.6f})"
                    )
                    return

    # Static maps: exact required set + channels + pixel binding
    mstatic = man.get("static")
    want_static_keys = {"land_mask", "bathymetry_m", "bed_slope"}
    if type(mstatic) is not dict:
        errs.append("textures_manifest.json: missing static section")
    elif set(mstatic.keys()) != want_static_keys:
        errs.append(
            f"textures_manifest.json: static map keys {sorted(mstatic.keys())} != {sorted(want_static_keys)}"
        )
    else:
        for sk, fmt, bd, max_i in (
            ("land_mask", "png_gray8", 8, 255),
            ("bathymetry_m", "png_gray16", 16, 65535),
            ("bed_slope", "png_gray16", 16, 65535),
        ):
            jmeta = data["static"][sk]
            entry = mstatic[sk]
            lbl = f"textures.static.{sk}"
            chans = entry.get("channels") if type(entry) is dict else None
            if type(chans) is not dict or set(chans.keys()) != {"gray"}:
                errs.append(f"{lbl}: channels must have exact key 'gray'")
            else:
                _check_channel_spec(
                    chans["gray"], sk, float(jmeta["min"]), float(jmeta["max"]), jmeta["units"], f"{lbl}.gray", errs
                )
            rows = load_and_check_png(entry, fmt, bd, 0, lbl)
            if rows is not None:
                compare_gray_pixels(
                    rows, decoded_static[sk], float(jmeta["min"]), float(jmeta["max"]), max_i, lbl
                )

    # Scenario maps: exact required map set per scenario + channel specs + full pixel parity
    mscenarios = man.get("scenarios")
    if type(mscenarios) is not list:
        errs.append("textures_manifest.json: scenarios must be a list")
        return

    json_sc_by_id = {sc["id"]: sc for sc in data["scenarios"]}
    seen_man_ids: set[str] = set()
    for idx, msc in enumerate(mscenarios):
        if type(msc) is not dict:
            errs.append(f"textures_manifest.scenarios[{idx}]: must be object")
            continue
        sid = msc.get("id")
        if type(sid) is not str or sid not in json_sc_by_id:
            errs.append(f"textures_manifest.scenarios[{idx}]: unknown scenario id {sid!r}")
            continue
        if sid in seen_man_ids:
            errs.append(f"textures_manifest.scenarios[{idx}]: duplicate scenario id {sid!r}")
            continue
        seen_man_ids.add(sid)

        sc_json = json_sc_by_id[sid]
        flds = sc_json["fields"]
        dec = decoded_scenarios[sid]

        if msc.get("label") != sc_json["label"]:
            errs.append(f"textures_manifest.scenarios[{sid}]: label mismatch")
        if msc.get("timestamp") != sc_json.get("timestamp"):
            errs.append(f"textures_manifest.scenarios[{sid}]: timestamp mismatch")
        if not _num_close(msc.get("wlev_m"), sc_json["wlev_m"], tol=1e-6):
            errs.append(f"textures_manifest.scenarios[{sid}]: wlev_m mismatch")

        maps = msc.get("maps")
        if type(maps) is not dict:
            errs.append(f"textures_manifest.scenarios[{sid}]: missing maps object")
            continue

        # Exact expected map set derived from JSON fields
        expected_maps = {"wet_mask", "hs"}
        if "tp" in flds:
            expected_maps.add("tp")
        if "dir_deg" in flds:
            expected_maps.add("dir_sincos")
        if any(k in flds for k in ("qb", "dissurf", "iribarren")):
            expected_maps.add("breaking")
        if "ubot" in flds:
            expected_maps.add("ubot")

        if set(maps.keys()) != expected_maps:
            errs.append(
                f"textures_manifest.scenarios[{sid}]: map keys {sorted(maps.keys())} != "
                f"expected {sorted(expected_maps)}"
            )
            continue

        # Grayscale scenario maps
        for mk, fmt, bd, max_i in (
            ("wet_mask", "png_gray8", 8, 255),
            ("hs", "png_gray16", 16, 65535),
            ("tp", "png_gray16", 16, 65535),
            ("ubot", "png_gray16", 16, 65535),
        ):
            if mk not in expected_maps:
                continue
            jmeta = flds[mk]
            entry = maps[mk]
            lbl = f"textures.{sid}.{mk}"
            chans = entry.get("channels") if type(entry) is dict else None
            if type(chans) is not dict or set(chans.keys()) != {"gray"}:
                errs.append(f"{lbl}: channels must have exact key 'gray'")
            else:
                _check_channel_spec(
                    chans["gray"], mk, float(jmeta["min"]), float(jmeta["max"]), jmeta["units"], f"{lbl}.gray", errs
                )
            rows = load_and_check_png(entry, fmt, bd, 0, lbl)
            if rows is not None:
                compare_gray_pixels(rows, dec[mk], float(jmeta["min"]), float(jmeta["max"]), max_i, lbl)

        # dir_sincos RGB16 map
        if "dir_sincos" in expected_maps:
            entry = maps["dir_sincos"]
            lbl = f"textures.{sid}.dir_sincos"
            chans = entry.get("channels") if type(entry) is dict else None
            has_dspr = "dspr_deg" in flds
            if type(chans) is not dict or set(chans.keys()) != {"r", "g", "b"}:
                errs.append(f"{lbl}: channels must have exact keys r, g, b")
            else:
                _check_channel_spec(chans["r"], "0.5 + 0.5*sin(dir_rad)", 0.0, 1.0, "encoded_sin", f"{lbl}.r", errs)
                _check_channel_spec(chans["g"], "0.5 + 0.5*cos(dir_rad)", 0.0, 1.0, "encoded_cos", f"{lbl}.g", errs)
                if has_dspr:
                    dm = flds["dspr_deg"]
                    _check_channel_spec(
                        chans["b"], "dspr_deg", float(dm["min"]), float(dm["max"]), dm["units"], f"{lbl}.b", errs
                    )
                else:
                    _check_channel_spec(chans["b"], "unused", 0.0, 1.0, "", f"{lbl}.b", errs)
            rows = load_and_check_png(entry, "png_rgb16", 16, 2, lbl)
            if rows is not None:
                wet_vals = dec["wet_mask"]
                dir_vals = dec["dir_deg"]
                dspr_vals = dec.get("dspr_deg")
                ds_lo = float(flds["dspr_deg"]["min"]) if has_dspr else 0.0
                ds_hi = float(flds["dspr_deg"]["max"]) if has_dspr else 1.0
                ds_scale = (ds_hi - ds_lo) / 65535.0
                mismatch_found = False
                for j in range(ny):
                    r_png = ny - 1 - j
                    png_row = rows[r_png]
                    off = j * nx
                    for i in range(nx):
                        k = off + i
                        pr, pg, pb = png_row[i]
                        if wet_vals[k] < 0.5:
                            if abs(pr - 32768) > 1 or abs(pg - 32768) > 1:
                                errs.append(
                                    f"{lbl}: dry cell (j={j}, i={i}) RG=({pr},{pg}) != neutral (32768,32768)"
                                )
                                mismatch_found = True
                                break
                        else:
                            rad = math.radians(dir_vals[k])
                            want_s = math.sin(rad)
                            want_c = math.cos(rad)
                            got_s = 2.0 * (pr / 65535.0) - 1.0
                            got_c = 2.0 * (pg / 65535.0) - 1.0
                            if abs(got_s - want_s) > 5e-4 or abs(got_c - want_c) > 5e-4:
                                errs.append(
                                    f"{lbl}: wet cell (j={j}, i={i}) sin/cos mismatch "
                                    f"png=({got_s:.5f},{got_c:.5f}) vs json=({want_s:.5f},{want_c:.5f})"
                                )
                                mismatch_found = True
                                break
                        if has_dspr and dspr_vals is not None:
                            b_val = ds_lo + pb * ds_scale
                            if abs(b_val - dspr_vals[k]) > ds_scale + 1e-6:
                                errs.append(
                                    f"{lbl}: channel B (dspr) mismatch at (j={j}, i={i}): "
                                    f"png={b_val:.6f} vs json={dspr_vals[k]:.6f}"
                                )
                                mismatch_found = True
                                break
                        elif pb != 0:
                            errs.append(f"{lbl}: unused channel B non-zero ({pb}) at (j={j}, i={i})")
                            mismatch_found = True
                            break
                    if mismatch_found:
                        break

        # breaking RGB16 map
        if "breaking" in expected_maps:
            entry = maps["breaking"]
            lbl = f"textures.{sid}.breaking"
            chans = entry.get("channels") if type(entry) is dict else None
            has_qb = "qb" in flds
            has_dis = "dissurf" in flds
            has_xi = "iribarren" in flds
            if type(chans) is not dict or set(chans.keys()) != {"r", "g", "b"}:
                errs.append(f"{lbl}: channels must have exact keys r, g, b")
            else:
                if has_qb:
                    qm = flds["qb"]
                    _check_channel_spec(
                        chans["r"], "qb", float(qm["min"]), float(qm["max"]), qm["units"], f"{lbl}.r", errs
                    )
                else:
                    _check_channel_spec(chans["r"], "unused", 0.0, 1.0, "", f"{lbl}.r", errs)
                if has_dis:
                    dm = flds["dissurf"]
                    _check_channel_spec(
                        chans["g"], "dissurf", float(dm["min"]), float(dm["max"]), dm["units"], f"{lbl}.g", errs
                    )
                else:
                    _check_channel_spec(chans["g"], "unused", 0.0, 1.0, "", f"{lbl}.g", errs)
                if has_xi:
                    xm = flds["iribarren"]
                    _check_channel_spec(
                        chans["b"], "iribarren", float(xm["min"]), float(xm["max"]), xm["units"], f"{lbl}.b", errs
                    )
                else:
                    _check_channel_spec(chans["b"], "unused", 0.0, 1.0, "", f"{lbl}.b", errs)

            rows = load_and_check_png(entry, "png_rgb16", 16, 2, lbl)
            if rows is not None:
                qb_vals = dec.get("qb")
                dis_vals = dec.get("dissurf")
                xi_vals = dec.get("iribarren")
                dis_lo = float(flds["dissurf"]["min"]) if has_dis else 0.0
                dis_hi = float(flds["dissurf"]["max"]) if has_dis else 1.0
                dis_scale = (dis_hi - dis_lo) / 65535.0
                xi_lo = float(flds["iribarren"]["min"]) if has_xi else 0.0
                xi_hi = float(flds["iribarren"]["max"]) if has_xi else 1.0
                xi_scale = (xi_hi - xi_lo) / 65535.0
                mismatch_found = False
                for j in range(ny):
                    r_png = ny - 1 - j
                    png_row = rows[r_png]
                    off = j * nx
                    for i in range(nx):
                        k = off + i
                        pr, pg, pb = png_row[i]
                        if has_qb and qb_vals is not None:
                            rv = pr / 65535.0
                            if abs(rv - qb_vals[k]) > (1.0 / 255.0) + 1e-5:
                                errs.append(
                                    f"{lbl}: R (qb) mismatch at (j={j}, i={i}): png={rv:.5f} vs json={qb_vals[k]:.5f}"
                                )
                                mismatch_found = True
                                break
                        elif pr != 0:
                            errs.append(f"{lbl}: unused channel R non-zero ({pr}) at (j={j}, i={i})")
                            mismatch_found = True
                            break
                        if has_dis and dis_vals is not None:
                            gv = dis_lo + pg * dis_scale
                            if abs(gv - dis_vals[k]) > dis_scale + 1e-6:
                                errs.append(
                                    f"{lbl}: G (dissurf) mismatch at (j={j}, i={i}): png={gv:.6f} vs json={dis_vals[k]:.6f}"
                                )
                                mismatch_found = True
                                break
                        elif pg != 0:
                            errs.append(f"{lbl}: unused channel G non-zero ({pg}) at (j={j}, i={i})")
                            mismatch_found = True
                            break
                        if has_xi and xi_vals is not None:
                            bv = xi_lo + pb * xi_scale
                            if abs(bv - xi_vals[k]) > xi_scale + 1e-6:
                                errs.append(
                                    f"{lbl}: B (iribarren) mismatch at (j={j}, i={i}): png={bv:.6f} vs json={xi_vals[k]:.6f}"
                                )
                                mismatch_found = True
                                break
                        elif pb != 0:
                            errs.append(f"{lbl}: unused channel B non-zero ({pb}) at (j={j}, i={i})")
                            mismatch_found = True
                            break
                    if mismatch_found:
                        break

        # spectrum_2d_f32 binding
        sp_json = sc_json.get("spectrum_2d")
        sp_man = msc.get("spectrum_2d_f32")
        if sp_json is not None:
            if type(sp_man) is not dict:
                errs.append(f"textures_manifest.scenarios[{sid}]: missing spectrum_2d_f32 entry")
                continue
            for skey in ("nf", "ndir", "dtheta_deg", "freq_type", "dir_convention", "units", "freqs_hz", "dirs_deg"):
                if not _exact_json_equal(sp_man.get(skey), sp_json.get(skey)):
                    errs.append(
                        f"textures_manifest.scenarios[{sid}].spectrum_2d_f32: {skey!r} differs from JSON"
                    )
            sp_file = sp_man.get("file")
            if type(sp_file) is not str or not sp_file or "/" in sp_file or "\\" in sp_file:
                errs.append(f"textures_manifest.scenarios[{sid}]: invalid spectrum_2d_f32 file")
                continue
            sp_path = os.path.join(textures_dir, sp_file)
            if not os.path.isfile(sp_path):
                errs.append(f"textures_manifest.scenarios[{sid}]: missing {sp_file}")
                continue
            with open(sp_path, "rb") as f:
                sp_bytes = f.read()
            expected_bytes = base64.b64decode(sp_json["energy_f32_b64"], validate=True)
            if sp_bytes != expected_bytes:
                errs.append(
                    f"textures_manifest.scenarios[{sid}]: {sp_file} bytes differ from JSON spectrum_2d"
                )
        elif sp_man is not None:
            errs.append(f"textures_manifest.scenarios[{sid}]: unexpected spectrum_2d_f32 when JSON has none")

    missing_in_man = sorted(set(json_sc_by_id) - seen_man_ids)
    if missing_in_man:
        errs.append(f"textures_manifest.json: missing scenario(s) {missing_in_man}")


def validate_swg_viz(
    json_path: str,
    *,
    max_bytes: int | None = None,
    textures_dir: str | None = None,
) -> tuple[bool, list[str], dict]:
    """Validate a SWG-VIZ/1 JSON file (and optional textures_dir).

    Returns (passed, errors, report_dict).
    """
    errs: list[str] = []
    report: dict = {"json_path": json_path, "size_bytes": 0, "scenarios": []}

    if not os.path.isfile(json_path):
        return False, [f"File not found: {json_path}"], report

    size_b = os.path.getsize(json_path)
    report["size_bytes"] = size_b
    if max_bytes is not None:
        if not _is_exact_int(max_bytes) or max_bytes <= 0:
            return False, [f"Invalid --max-bytes {max_bytes!r}"], report
        if size_b > max_bytes:
            errs.append(f"File size {size_b} B exceeds --max-bytes {max_bytes} B")

    try:
        data = load_strict_json_file(json_path)
    except (OSError, StrictJSONError, ValueError) as exc:
        return False, [f"Strict JSON parse failed: {exc}"], report

    if type(data) is not dict:
        return False, [f"Top-level JSON must be an object, got {type(data).__name__}"], report

    _check_no_surrogates_or_nonfinite(data, "$", errs)

    if data.get("schema") != SCHEMA_VERSION:
        errs.append(f"Invalid schema: expected {SCHEMA_VERSION!r}, got {data.get('schema')!r}")

    # Grid validation
    grid = data.get("grid")
    nx = ny = 0
    if type(grid) is not dict:
        errs.append("Missing or non-object 'grid'")
    else:
        for k in ("nx", "ny", "native_nx", "native_ny"):
            v = grid.get(k)
            if not (_is_exact_int(v) and v >= 2):
                errs.append(f"grid.{k}: expected int >= 2, got {v!r}")
        for k in ("x0_m", "y0_m"):
            if not _is_exact_num(grid.get(k)):
                errs.append(f"grid.{k}: expected finite number, got {grid.get(k)!r}")
        for k in ("lx_m", "ly_m", "dx_m", "dy_m"):
            v = grid.get(k)
            if not (_is_exact_num(v) and float(v) > 0.0):
                errs.append(f"grid.{k}: expected positive finite number, got {v!r}")
        if not (type(grid.get("layout")) is str and grid["layout"].strip()):
            errs.append("grid.layout: expected non-empty string")
        if _is_exact_int(grid.get("nx")) and _is_exact_int(grid.get("ny")):
            nx, ny = grid["nx"], grid["ny"]
            if (
                nx >= 2
                and ny >= 2
                and _is_exact_num(grid.get("lx_m"))
                and _is_exact_num(grid.get("ly_m"))
                and _is_exact_num(grid.get("dx_m"))
                and _is_exact_num(grid.get("dy_m"))
            ):
                want_dx = float(grid["lx_m"]) / (nx - 1)
                want_dy = float(grid["ly_m"]) / (ny - 1)
                if abs(float(grid["dx_m"]) - want_dx) > max(1e-5, 1e-3 * want_dx):
                    errs.append(
                        f"grid.dx_m ({grid['dx_m']}) inconsistent with lx_m/(nx-1) ({want_dx})"
                    )
                if abs(float(grid["dy_m"]) - want_dy) > max(1e-5, 1e-3 * want_dy):
                    errs.append(
                        f"grid.dy_m ({grid['dy_m']}) inconsistent with ly_m/(ny-1) ({want_dy})"
                    )

    # Conventions validation + internal formula consistency (A2)
    conv = data.get("conventions")
    dir_conv: str | None = None
    if type(conv) is not dict:
        errs.append("Missing or non-object 'conventions'")
    else:
        dc = conv.get("dir_convention")
        if dc not in ("NAUTICAL", "CARTESIAN"):
            errs.append(
                f"conventions.dir_convention: expected 'NAUTICAL' or 'CARTESIAN', got {dc!r}"
            )
        else:
            dir_conv = dc
        for ck in (
            "dir_description",
            "prop_vector_formula",
            "depth_formula",
            "bathymetry_sign",
            "iribarren_formula",
            "field_encoding",
        ):
            if not (type(conv.get(ck)) is str and conv[ck].strip()):
                errs.append(f"conventions.{ck}: expected non-empty string")
        if dir_conv == "NAUTICAL":
            if type(conv.get("dir_description")) is str and "NAUTICAL" not in conv["dir_description"].upper():
                errs.append("conventions.dir_description does not match NAUTICAL convention")
            if type(conv.get("prop_vector_formula")) is str:
                pf = conv["prop_vector_formula"]
                if "-sin(dir_rad)" not in pf or "-cos(dir_rad)" not in pf:
                    errs.append("conventions.prop_vector_formula does not match NAUTICAL convention")
        elif dir_conv == "CARTESIAN":
            if type(conv.get("dir_description")) is str and "CARTESIAN" not in conv["dir_description"].upper():
                errs.append("conventions.dir_description does not match CARTESIAN convention")
            if type(conv.get("prop_vector_formula")) is str:
                pf = conv["prop_vector_formula"]
                if "cos(dir_rad)" not in pf or "sin(dir_rad)" not in pf or "-sin(dir_rad)" in pf:
                    errs.append("conventions.prop_vector_formula does not match CARTESIAN convention")

    if nx < 2 or ny < 2:
        return False, errs, report

    n = nx * ny
    report["nx"] = nx
    report["ny"] = ny

    # Static buffers: exact keys, exact dtype/units/binary mask (A2)
    decoded_static: dict[str, list[float]] = {}
    static = data.get("static")
    if type(static) is not dict:
        errs.append("Missing or non-object 'static'")
    else:
        if set(static.keys()) != set(_STATIC_SPECS.keys()):
            errs.append(
                f"static: keys {sorted(static.keys())} != required {sorted(_STATIC_SPECS.keys())}"
            )
        for sk, (want_dt, want_units, req_nonneg, exact_bounds) in _STATIC_SPECS.items():
            if sk not in static:
                continue
            fobj = static[sk]
            if type(fobj) is dict:
                if fobj.get("dtype") != want_dt:
                    errs.append(f"static.{sk}: expected dtype {want_dt!r}, got {fobj.get('dtype')!r}")
                if want_units is not None and fobj.get("units") not in want_units:
                    errs.append(f"static.{sk}: expected units in {want_units!r}, got {fobj.get('units')!r}")
                if exact_bounds is not None:
                    if not (_num_close(fobj.get("min"), exact_bounds[0]) and _num_close(fobj.get("max"), exact_bounds[1])):
                        errs.append(
                            f"static.{sk}: expected bounds {exact_bounds}, got ({fobj.get('min')!r}, {fobj.get('max')!r})"
                        )
            try:
                vals, raw_codes = decode_quant_raw(fobj, n, label=f"static.{sk}")
            except ValueError as exc:
                errs.append(str(exc))
                continue
            decoded_static[sk] = vals
            if sk == "land_mask":
                if any(c not in (0, 255) for c in raw_codes):
                    errs.append("static.land_mask: mask must be strictly binary (0 or 1)")
                report["land_cells"] = sum(1 for v in vals if v > 0.5)
            elif req_nonneg and any(v < 0.0 for v in vals):
                errs.append(f"static.{sk}: negative decoded value")

    # Scenarios
    decoded_scenarios: dict[str, dict[str, list[float]]] = {}
    scenarios = data.get("scenarios")
    if type(scenarios) is not list or not scenarios:
        errs.append("scenarios: must be a non-empty list")
    else:
        seen_ids: set[str] = set()
        for idx, sc in enumerate(scenarios):
            tag = f"scenarios[{idx}]"
            if type(sc) is not dict:
                errs.append(f"{tag}: expected object, got {type(sc).__name__}")
                continue
            sid = sc.get("id")
            if not (type(sid) is str and sid.strip()):
                errs.append(f"{tag}: missing non-empty string 'id'")
                sid = f"idx_{idx}"
            else:
                tag = f"scenarios[{sid}]"
                if sid in seen_ids:
                    errs.append(f"{tag}: duplicate scenario id {sid!r}")
                seen_ids.add(sid)
            if not (type(sc.get("label")) is str and sc["label"].strip()):
                errs.append(f"{tag}: missing non-empty string 'label'")
            if not _is_exact_num(sc.get("wlev_m")):
                errs.append(f"{tag}: wlev_m must be a finite number")
            if not (_is_exact_num(sc.get("depmin_m")) and float(sc["depmin_m"]) >= 0.0):
                errs.append(f"{tag}: depmin_m must be a non-negative finite number")

            if "wind" in sc and sc["wind"] is not None:
                w = sc["wind"]
                if type(w) is not dict:
                    errs.append(f"{tag}.wind: expected object")
                else:
                    if dir_conv is not None and w.get("dir_convention") != dir_conv:
                        errs.append(
                            f"{tag}.wind: dir_convention {w.get('dir_convention')!r} != {dir_conv!r}"
                        )
                    if not (_is_exact_num(w.get("speed_ms")) and float(w["speed_ms"]) >= 0.0):
                        errs.append(f"{tag}.wind: speed_ms must be non-negative finite number")
                    if not (_is_exact_num(w.get("dir_deg")) and 0.0 <= float(w["dir_deg"]) < 360.0):
                        errs.append(f"{tag}.wind: dir_deg must lie in [0, 360)")

            flds = sc.get("fields")
            if type(flds) is not dict:
                errs.append(f"{tag}: missing or non-object 'fields'")
                continue
            for req_f in ("wet_mask", "hs"):
                if req_f not in flds:
                    errs.append(f"{tag}.fields: missing required field {req_f!r}")

            sc_rep: dict = {"id": sid, "fields": sorted(flds.keys())}
            sc_dec: dict[str, list[float]] = {}
            for fname, fobj in flds.items():
                spec = _FIELD_SPECS.get(fname)
                if spec is None:
                    errs.append(f"{tag}.fields: unknown field {fname!r}")
                    continue
                want_dt, want_units, req_nonneg, exact_bounds = spec
                if fname == "dir_deg" and dir_conv is not None:
                    want_units = ("deg_naut_from",) if dir_conv == "NAUTICAL" else ("deg_cart_toward",)
                if type(fobj) is dict:
                    if fobj.get("dtype") != want_dt:
                        errs.append(
                            f"{tag}.fields.{fname}: expected dtype {want_dt!r}, got {fobj.get('dtype')!r}"
                        )
                    if want_units is not None and fobj.get("units") not in want_units:
                        errs.append(
                            f"{tag}.fields.{fname}: expected units in {want_units!r}, got {fobj.get('units')!r}"
                        )
                    if exact_bounds is not None:
                        if not (
                            _num_close(fobj.get("min"), exact_bounds[0])
                            and _num_close(fobj.get("max"), exact_bounds[1])
                        ):
                            errs.append(
                                f"{tag}.fields.{fname}: expected bounds {exact_bounds}, "
                                f"got ({fobj.get('min')!r}, {fobj.get('max')!r})"
                            )
                    elif req_nonneg and _is_exact_num(fobj.get("min")) and float(fobj["min"]) < 0.0:
                        errs.append(f"{tag}.fields.{fname}: min ({fobj['min']}) must be >= 0")

                try:
                    vals, raw_codes = decode_quant_raw(fobj, n, label=f"{tag}.fields.{fname}")
                except ValueError as exc:
                    errs.append(str(exc))
                    continue
                sc_dec[fname] = vals
                if fname == "wet_mask":
                    if any(c not in (0, 255) for c in raw_codes):
                        errs.append(f"{tag}.fields.wet_mask: mask must be strictly binary (0 or 1)")
                    sc_rep["wet_cells"] = sum(1 for v in vals if v > 0.5)
                elif fname == "qb":
                    if any(v < 0.0 or v > 1.0 for v in vals):
                        errs.append(f"{tag}.fields.qb: values outside [0, 1]")
                elif fname == "dir_deg":
                    if any(v < 0.0 or v >= 360.0 for v in vals):
                        errs.append(
                            f"{tag}.fields.dir_deg: decoded angle outside [0, 360) "
                            f"(min={min(vals):.6f}, max={max(vals):.6f})"
                        )
                elif req_nonneg and any(v < 0.0 for v in vals):
                    errs.append(f"{tag}.fields.{fname}: negative decoded value")
                if fname == "hs":
                    sc_rep["hs_max_m"] = round(max(vals), 4)

            decoded_scenarios[sid] = sc_dec

            if "spectrum_2d" in sc and sc["spectrum_2d"] is not None:
                _validate_spectrum_2d(sc["spectrum_2d"], tag, dir_conv, errs)
                if type(sc["spectrum_2d"]) is dict and _is_exact_num(sc["spectrum_2d"].get("hs_from_spec_m")):
                    sc_rep["hs_from_spec_m"] = sc["spectrum_2d"]["hs_from_spec_m"]

            report["scenarios"].append(sc_rep)

    if textures_dir is not None and not errs:
        _validate_textures_dir(textures_dir, data, decoded_static, decoded_scenarios, errs)

    return len(errs) == 0, errs, report
