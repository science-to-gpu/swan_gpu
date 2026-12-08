"""swgcmp loaders: turn files into datasets (ordered dict name -> Field).

  *.swgsp       SWGSP savepoint file: one field per record, COMPDA records split into named columns,
                undefined and order-accidental oracle values masked through swgio.quirks
  *.hot         unformatted SWAN hotfile (full-precision AC2)
  *.tab *.tbl   SWAN TABLE output: one field per column; a column is TYPED (quantity id, name, unit, exception value,
                format) from the header and, for a headerless table, from the TABLE request of the case deck
  *.mat         SWAN BLOCK output, MATLAB level-5 binary: one typed field per variable
  *.vts *.vtu   SWAN BLOCK output, VTK XML with raw appended data: one typed field per data array + exact structure
  *.spc, nest   SWAN spectral file (SPECOUT, NESTOUT; first line "SWAN   1"): typed fields (locations, frequencies,
                directions, one field per quantity, exact header structure) -- never one mixed-unit number list
  other text    the non-numeric skeleton and the numeric tokens as two exact text fields; a number is kept as its
                exact decimal value (Decimal, never float64: 9007199254740992 and 9007199254740993 differ)

Typing binds a rule to quantity, format, precision and units (critic review L0070): a typed field holds the exception
value of its quantity (SWAN OVEXCV, or the QUANTITY override of the deck) as `invalid` mask -- exact validity -- and a
formatted field holds the least printed digit of every value as `quantum` and the print formats of its writer
(meta `print_formats`): the candidate must be written with the reference's formats (core.measure).
Nothing delivered may disappear (critic review 2026-12-06, finding 6): two files never share a field name (a run
with several hotfiles gets one namespace per hotfile), the restart time and project of a hotfile are fields, a VTK
file must be complete well-formed XML, a spectral file must have consecutive LOCATION numbers and declared times.
  directory     run directory written by scripts/run_case.sh: every output listed in run.json except the
                volatile ones (PRINT, swaninit, norm_end, Errfile); unknown binary files as exact byte fields
"""
import hashlib
import json
import os
import re
import struct
import sys
import xml.etree.ElementTree as ET
from collections import OrderedDict
from decimal import Decimal, InvalidOperation

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from swgio import SwgspFile, read_hotfile, quirk_mask   # noqa: E402
from .core import FILL_SENTINEL, Field, array_field         # noqa: E402
from .deck import case_deck                                 # noqa: E402
from .quantities_data import INRHOG1_UNITS, QUANTITIES      # noqa: E402
from .strictjson import load_strict              # noqa: E402

VOLATILE = {"PRINT", "swaninit", "norm_end", "Errfile"}
NUM = re.compile(r"^[-+]?(?:\d+\.?\d*|\.\d+)(?:[EeDd][-+]?\d+)?$")


def _sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _key(r, seen):
    parts = [f"{n}={v}" for n, v in (("solve", r.isolve if r.isolve != 1 else 0), ("it", r.it if r.it != 1 else 0),
                                     ("iter", r.iter), ("sweep", r.sweep), ("ix", r.ix), ("iy", r.iy)) if v]
    name = r.name + ("[" + ",".join(parts) + "]" if parts else "")
    k = seen.get(name, 0)
    seen[name] = k + 1
    return name if k == 0 else f"{name}#{k + 1}"


def compda_columns(cols):
    """COMPDA column number -> field name, and the aliases of a shared column.

    SWAN gives every subarray that a run does not use the sequence number 1 (swanmain.ftn:1791-1805): column 1 is the
    ALIAS of all of them and is written during the solve (FINDINGS S6).  It carries no physical meaning and is named
    `ALIAS1`; the names mapped to it are kept as meta.  (The old loader named it after the last alias in the list,
    `JDSS3`, which assigned a physical meaning it does not have.)  Any other column shared by several names is
    named `A+B`."""
    by = {}
    for n, j in cols.items():
        if j > 0:
            by.setdefault(j, []).append(n)
    names, aliases = {}, {}
    for j, ns in by.items():
        if j == 1:
            names[j], aliases["ALIAS1"] = "ALIAS1", sorted(ns)
        elif len(ns) == 1:
            names[j] = ns[0]
        else:
            names[j] = "+".join(sorted(ns))
            aliases[names[j]] = sorted(ns)
    return names, aliases


def load_swgsp(path):
    f = SwgspFile(path)
    out, seen = OrderedDict(), {}
    meta_by_solve = {}

    def meta(isolve):
        if isolve not in meta_by_solve:
            m = {}
            try:
                m["sigma"] = np.asarray(f.one("solve.SPCSIG", isolve=isolve).data(), np.float64).ravel()
                m["theta"] = np.asarray(f.one("solve.SPCDIR", isolve=isolve).data(), np.float64)[:, 0]
            except Exception:
                pass
            kg = f.find("solve.KGRPNT", isolve=isolve)
            if kg:
                k = np.asarray(kg[0].data())
                n = int(f.dims(isolve)["MCGRD"])
                pix, piy = np.zeros(n, np.int64), np.zeros(n, np.int64)
                ix, iy = np.meshgrid(np.arange(1, k.shape[0] + 1), np.arange(1, k.shape[1] + 1), indexing="ij")
                sel = k > 1
                pix[k[sel] - 1], piy[k[sel] - 1] = ix[sel], iy[sel]
                m["point_ix"], m["point_iy"] = pix, piy
            try:
                m["cols"], m["aliases"] = compda_columns(f.compda_cols(isolve))
            except Exception:
                m["cols"], m["aliases"] = {}, {}
            meta_by_solve[isolve] = m
        return meta_by_solve[isolve]

    for r in f.records:
        if r.name == "file.header":
            continue
        name = _key(r, seen)
        if r.dtype == 4:
            out[name] = Field(name, "text", r.data(), (), "str")
            continue
        m = meta(r.isolve)
        mask, quirk = quirk_mask(f, r)
        if r.name.endswith("COMPDA") and r.dtype == 2:
            state = r.name in ("iter.COMPDA", "sweep.COMPDA")
            ncol = r.shape[1] if state else r.shape[0]
            for j in range(1, ncol + 1):
                cn = m["cols"].get(j, f"col{j}")
                fn = name.replace("COMPDA", "COMPDA." + cn, 1)
                get = (lambda r=r, j=j, state=state: np.asarray(r.data()[:, j - 1] if state else r.data()[j - 1, ...]))
                shape = (r.shape[0],) if state else r.shape[1:] or (1,)
                um = None
                if mask is not None:
                    um = mask[:, j - 1] if state else mask[j - 1, ...]
                    um = um.reshape(shape) if um.any() else None
                if not state:
                    get = (lambda r=r, j=j, shape=shape: np.asarray(r.data()[j - 1, ...]).reshape(shape))
                fm = dict(m) if state else {}
                if cn in m["aliases"]:
                    fm["aliases"] = m["aliases"][cn]
                out[fn] = Field(fn, "real", get, shape, "<f%d" % r.elsize, meta=fm, undefined=um,
                                quirk=quirk if um is not None else None)
            continue
        if r.dtype == 2 and r.name.endswith("AC2") or r.name.endswith("AC1"):
            kind = "spectrum" if len(r.shape) >= 2 else "real"
            mm = m if len(r.shape) == 3 and "point_ix" in m and r.shape[2] == len(m["point_ix"]) else {k: v for k, v in m.items() if k in ("sigma", "theta")}
            if kind == "spectrum" and ("sigma" not in mm or len(mm["sigma"]) != r.shape[1] or len(mm["theta"]) != r.shape[0]):
                mm = {}
            out[name] = Field(name, kind, r.data, r.shape, "<f%d" % r.elsize, meta=mm,
                              undefined=mask, quirk=quirk)
            continue
        kind = "real" if r.dtype == 2 else "int"
        dt = {1: "<i%d", 2: "<f%d", 3: "bool%d"}[r.dtype] % r.elsize
        out[name] = Field(name, kind, r.data, r.shape, dt, undefined=mask if r.dtype == 2 else None, quirk=quirk)
    return out


def load_hotfile(path, prefix="hot"):
    """Unformatted hotfile.  prefix: `hot` for the only hotfile of a run, `hot@<file>` when a run delivers several
    (no field of one hotfile may replace a field of another).  The restart identity (version, project, stationary
    or not, time coding, grid type) and the restart time are exact fields."""
    h = read_hotfile(path)
    out = OrderedDict()
    P = prefix + "."
    meta = {"sigma": 2.0 * np.pi * np.asarray(h["freq"], np.float64), "theta": np.radians(np.asarray(h["dir"], np.float64))}
    if "index" in h:
        # hotfile points are in file order (IX outer, IY inner) over locations with index /= 1
        idx = h["index"]
        ix, iy = np.meshgrid(np.arange(1, idx.shape[0] + 1), np.arange(1, idx.shape[1] + 1), indexing="ij")
        sel = idx.ravel() != 1
        meta["point_ix"], meta["point_iy"] = ix.ravel()[sel], iy.ravel()[sel]
        out[P + "index"] = array_field(P + "index", idx)
    head = f"{h['version']}|project={h['projid']}|nstatm={h['nstatm']}|itmopt={h.get('itmopt', '-')}|optg={h['optg']}"
    out[P + "header"] = Field(P + "header", "text", head, (), "str")
    if "chtime" in h:                                           # restart time of a non-stationary hotfile (swanmain.ftn SWHOTF)
        out[P + "time"] = Field(P + "time", "text", h["chtime"].strip(), (), "str")
    for k in ("x", "y", "freq", "dir"):
        out[P + k] = array_field(P + k, h[k], meta={"format": "hot-unformatted"})
    out[P + "AC2"] = Field(P + "AC2", "spectrum", h["ac2"], h["ac2"].shape, h["ac2"].dtype.str, meta=meta)
    return out


def _tofloat(tok):
    try:
        return float(tok.replace("D", "E").replace("d", "e"))
    except ValueError:
        return float("nan")                                    # '****' overflow fields etc. -> non-finite -> FAIL


_TOK = re.compile(r"^[-+]?(\d*)\.?(\d*)(?:[EeDd]([-+]?\d+))?$")


def _quantum(tok):
    """Least printed digit of a formatted number: 10.0918 -> 1e-4, 0.3193E+01 -> 1e-3, 3426. -> 1."""
    m = _TOK.match(tok)
    if not m:
        return 0.0
    dec = len(m.group(2)) if "." in tok else 0
    return 10.0 ** ((int(m.group(3)) if m.group(3) else 0) - dec)


def _pfmt(tok):
    """Print format of a formatted number as its writer chose it: notation and digits after the decimal point
    (`F5` = 3.19313, `E4` = 0.3193E+01, `E0` = 0.E+01, `E0i` = 4E+02 without a decimal point); `?` if it is no number."""
    m = _TOK.match(tok)
    if not m or not (m.group(1) or m.group(2)):
        return "?"
    return ("E" if m.group(3) is not None else "F") + str(len(m.group(2))) + ("" if "." in tok else "i")


def _formats(tokens):
    return sorted({_pfmt(t) for t in tokens})


_NAME2ID = {}
for _i, _q in QUANTITIES.items():
    _NAME2ID.setdefault(_q[1], []).append(_i)


def _typed(name, style, fmt, deck=None, ivt=None, unit=None):
    """meta of an output field named like SWAN names it (Hsig, X-Transp, Windv_x); {} if it cannot be bound."""
    base, comp = name, None
    if style == "table" and name[:2] in ("X-", "Y-"):
        base, comp = name[2:], name[0].lower()
    elif style == "block" and name[-2:] in ("_x", "_y"):
        base, comp = name[:-2], name[-1]
    if ivt is None:
        ids = _NAME2ID.get(base, [])
        if len(ids) != 1:
            return {"format": fmt}                              # unknown or ambiguous short name: untyped
        ivt = ids[0]
    q = QUANTITIES[ivt]
    if q[1] != base or (comp is not None) != (q[3] == 3):
        return {"format": fmt}
    u = q[2]
    excv = deck.exception_value(ivt) if deck else q[4]
    if deck is not None and deck.options.get("inrhog") == 1:     # SET INRHOG 1: true energy units (swanmain.ftn:4035-4044)
        u = INRHOG1_UNITS.get(ivt, u)
    if deck is not None and deck.options.get("spherical") and ivt in (1, 2):
        u = "degr"                                               # COORD SPHERICAL: Xp / Yp in degrees (swanpre1.ftn:830, 836)
        if ivt not in getattr(deck, "excv", {}):
            excv = -999.0                                        # ... and OVEXCV = -999 (swanpre1.ftn:834, 840) unless a QUANTITY overrides it
    if unit is not None and unit != u:
        return {"format": fmt, "unit_conflict": [unit, u]}       # header unit differs from the registry: untyped
    meta = {"format": fmt, "quantity": {"id": ivt, "name": q[1], "unit": u}, "excv": excv}
    if comp:
        meta["component"] = comp
    return meta


def _invalid(a, meta):
    """Exception-value mask of a typed field: value == OVEXCV, for quantities whose exception value is not 0
    (0 is a legitimate value of the vector quantities that use it: Vel, Transp, Windv)."""
    x = meta.get("excv")
    if x is None or x == 0:
        return None
    with np.errstate(invalid="ignore"):
        inv = np.asarray(a) == (np.float32(x) if np.asarray(a).dtype == np.float32 else x)
    return inv if inv.any() else None


_UNIT_LINE = re.compile(r"^\s*(?:\[[^\[\]]*\]\s*)+$")       # a TABLE HEAD unit line: only bracketed units, `[ ]` included


def _units(line):
    """The units of a TABLE HEAD unit line (the text after `%`), or None if it is not one.  SWAN prints a dimensionless
    quantity as `[ ]` (QB: OVUNIT(8) = ' ', swanmain.ftn:2001; a blank unit prints as one blank, swanout2.ftn:1462-1470) -- a bracket pair with a blank inside,
    which a whitespace split cuts into `[` and `]`.  Each unit is the text between one bracket pair, stripped (`[ ]` -> '')."""
    if not _UNIT_LINE.match(line):
        return None
    return [u.strip() for u in re.findall(r"\[([^\[\]]*)\]", line)]


def load_table(path, prefix, deck=None):
    names, units, rows, toks, hdr, hraw = None, None, [], [], [], []
    with open(path, errors="replace") as f:
        for line in f:
            if line.startswith("%"):
                hdr.append(line[1:].split())
                hraw.append(line[1:].rstrip("\n"))
                continue
            t = line.split()
            if t:
                rows.append([_tofloat(x) for x in t])
                toks.append(t)
    for i, h in enumerate(hdr):
        if h and i + 1 < len(hdr) and hdr[i + 1]:
            u = _units(hraw[i + 1])
            if u is not None:
                names, units = h, u
    out = OrderedDict()
    ncol = {len(r) for r in rows}
    if len(ncol) != 1:
        out[prefix + ".text"] = Field(prefix + ".text", "bytes", _sha(path), (), "sha256")
        return out
    a = np.array(rows, np.float64)
    qa = np.array([[_quantum(x) for x in t] for t in toks], np.float64)
    req = deck.output(os.path.basename(path)) if deck is not None else None
    dnames = req.get("names") if req and req.get("writer") == "table" else None
    fmt = "table-head" if names is not None else "table-nohead"
    typed = True
    if names is None or len(names) != a.shape[1]:
        if dnames is not None and len(dnames) == a.shape[1]:
            names, units = list(dnames), None                   # headerless: the TABLE request of the deck names the columns
        else:
            names, units, typed = [f"c{k + 1}" for k in range(a.shape[1])], None, False
    elif dnames is not None and list(dnames) != list(names):
        typed = False                                           # header and deck disagree: no binding
    if units is not None and len(units) != len(names):
        units = None
    seen = {}
    for k, n in enumerate(names):
        seen[n] = seen.get(n, 0) + 1
        nm = n if seen[n] == 1 else f"{n}#{seen[n]}"
        meta = _typed(n, "table", fmt, deck, unit=(units[k].strip() if units else None)) if typed else {"format": fmt}
        meta["print_formats"] = _formats(t[k] for t in toks)
        out[f"{prefix}.{nm}"] = array_field(f"{prefix}.{nm}", a[:, k], kind="real", meta=meta, invalid=_invalid(a[:, k], meta),
                                            quantum=qa[:, k])
    return out


def load_mat5(path, prefix, deck=None):
    """Minimal MATLAB level-5 reader for SWAN block output (uncompressed numeric matrices)."""
    b = open(path, "rb").read()
    if len(b) < 128 or b[126:128] not in (b"IM", b"MI"):
        raise ValueError("not a MAT-5 file")
    en = "<" if b[126:128] == b"IM" else ">"
    types = {1: "i1", 2: "u1", 3: "i2", 4: "u2", 5: "i4", 6: "u4", 7: "f4", 9: "f8", 12: "i8", 13: "u8"}

    def element(o):
        t, n = struct.unpack_from(en + "II", b, o)
        if t >> 16:                                            # small data element
            return t & 0xFFFF, b[o + 4:o + 4 + (t >> 16)], o + 8
        return t, b[o + 8:o + 8 + n], o + 8 + ((n + 7) // 8) * 8

    out, seen, o = OrderedDict(), {}, 128
    while o < len(b):
        t, payload, o = element(o)
        if t != 14:
            raise ValueError(f"MAT-5 element type {t} not supported")
        p, sub = 0, []
        while p < len(payload):
            tt, nn = struct.unpack_from(en + "II", payload, p)
            if tt >> 16:
                sub.append((tt & 0xFFFF, payload[p + 4:p + 4 + (tt >> 16)])); p += 8
            else:
                sub.append((tt, payload[p + 8:p + 8 + nn])); p += 8 + ((nn + 7) // 8) * 8
        dims = np.frombuffer(sub[1][1], en + "i4")
        name = sub[2][1].decode("latin-1")
        data = np.frombuffer(sub[3][1], en + types[sub[3][0]]).reshape(tuple(int(d) for d in dims), order="F")
        seen[name] = seen.get(name, 0) + 1
        nm = name if seen[name] == 1 else f"{name}#{seen[name]}"
        fn = f"{prefix}.{nm}"
        meta = _typed(name, "block", "mat5-" + types[sub[3][0]], deck)
        meta.pop("excv", None)                                 # block output marks an exception with the NaN fill, not a number
        if data.dtype.kind == "f" and data.dtype.itemsize == 4:
            # SWAN writes its exception value as the integer NANVAL = 255*2**23+1 = 0x7F800001 into single-precision
            # block output (swanout2.ftn:2909, 3027-3032).  The loader only MARKS the elements with exactly that bit
            # pattern (Field.fill, plus the mask as its own exact field `.valid`); nothing is excluded here.  The
            # comparison accepts them only against a registered mask (core.measure); any other non-finite is an error.
            fill = np.ascontiguousarray(data).view(data.dtype.str.replace("f", "u")) == FILL_SENTINEL
            if fill.any():
                out[fn + ".valid"] = array_field(fn + ".valid", ~fill, kind="int")
                out[fn] = Field(fn, "real", data, data.shape, data.dtype.str, fill=fill, meta=meta)
                continue
        out[fn] = array_field(fn, data, kind="real" if data.dtype.kind == "f" else "int", meta=meta if data.dtype.kind == "f" else None)
    return out


_VTK_T = {"Float32": "<f4", "Float64": "<f8", "Int32": "<i4", "Int64": "<i8", "UInt8": "u1", "UInt32": "<u4", "Int8": "i1"}


def load_vtk(path, prefix, deck=None):
    """SWAN block output as VTK XML (SwanVTKWriteHeader / SwanVTKWriteData): data arrays with format="appended",
    raw encoding, each block = uint32 byte count + data.  One typed field per array; the COMPLETE XML document
    (everything before, around and after the appended bytes, without the generated comment) is an exact text field
    and must be well-formed: one VTKFile root, one grid with one piece, closed tags, nothing after the root.  The
    number of tuples of every array must be the number of points / cells the piece declares."""
    b = open(path, "rb").read()
    i = b.find(b"<AppendedData")
    if i < 0:
        raise ValueError("VTK file without appended data")
    j = b.find(b"_", i) + 1
    k = b.rfind(b"</AppendedData>")
    if j <= 0 or k < j:
        raise ValueError("VTK: the appended data section is not closed")
    doc = b[:j] + b[k:]                                         # the document without the raw bytes
    try:
        root = ET.fromstring(doc)
    except ET.ParseError as e:
        raise ValueError(f"VTK: not a well-formed XML document ({e})")
    app = root.find("AppendedData")
    if root.tag != "VTKFile" or root.get("byte_order") != "LittleEndian" or app is None or app.get("encoding") != "raw" \
            or (app.text or "").strip() != "_" or len(app):
        raise ValueError("VTK: only raw little-endian appended data is supported")
    grids = [c for c in root if c.tag != "AppendedData"]
    if len(grids) != 1 or grids[0].tag != root.get("type") or len(grids[0].findall("Piece")) != 1 or len(grids[0]) != 1:
        raise ValueError("VTK: expected one grid of the declared type with one piece")
    piece = grids[0][0]
    if grids[0].tag == "StructuredGrid":
        ext = [int(x) for x in piece.get("Extent", "").split()]
        if len(ext) != 6 or grids[0].get("WholeExtent", "").split() != piece.get("Extent", "").split():
            raise ValueError("VTK: the extent of the piece is not the whole extent")
        npnt, ncell = (ext[1] - ext[0] + 1) * (ext[3] - ext[2] + 1) * (ext[5] - ext[4] + 1), None
    elif grids[0].tag == "UnstructuredGrid":
        npnt, ncell = int(piece.get("NumberOfPoints")), int(piece.get("NumberOfCells"))
    else:
        raise ValueError(f"VTK: unsupported grid type {grids[0].tag}")
    blob = b[j:k]
    out = OrderedDict()
    out[prefix + ".structure"] = None                           # first field; set below (it includes the trailer of the raw bytes)
    end, seen = 0, {}
    for sec in piece:
        if sec.tag not in ("PointData", "CellData", "Points", "Cells") or any(da.tag != "DataArray" for da in sec):
            raise ValueError(f"VTK: unsupported section {sec.tag}")
        for da in sec:
            at = da.attrib
            if at.get("format") != "appended" or at.get("type") not in _VTK_T:
                raise ValueError(f"VTK: unsupported data array {at}")
            off = int(at["offset"])
            if off != end:
                raise ValueError(f"VTK: appended block of {at.get('Name')} does not follow the previous block")
            nb = struct.unpack_from("<I", blob, off)[0]
            size = np.dtype(_VTK_T[at["type"]]).itemsize
            if off + 4 + nb > len(blob):
                # SWAN 41.51 writes the cell `types` of an unstructured grid as 1-byte integers behind a byte count of
                # 4 bytes per cell (f32harin: count 45956 = 4 x 11489 cells, 11489 bytes follow).  Only this is accepted;
                # the declared count is kept as its own exact field.
                if size != 1 or nb % 4 or off + 4 + nb // 4 > len(blob):
                    raise ValueError(f"VTK: appended block of {at.get('Name')} exceeds the file")
                out[f"{prefix}.{at.get('Name', 'array')}.declared_bytes"] = array_field(f"{prefix}.{at.get('Name', 'array')}.declared_bytes",
                                                                                        np.array([nb], np.int64), kind="int")
                nb //= 4
            nc = int(at.get("NumberOfComponents", "1"))
            if nb % (size * nc):
                raise ValueError(f"VTK: appended block of {at.get('Name')} is no whole number of tuples")
            a = np.frombuffer(blob, _VTK_T[at["type"]], count=nb // size, offset=off + 4)
            end = off + 4 + nb
            name = at.get("Name", "array")
            want = npnt if sec.tag in ("PointData", "Points") else ncell if (sec.tag == "CellData" or name in ("offsets", "types")) else None
            if want is not None and a.size // nc != want:
                raise ValueError(f"VTK: array {name} has {a.size // nc} tuples, the piece declares {want}")
            if nc > 1:
                a = a.reshape(-1, nc)
            seen[name] = seen.get(name, 0) + 1
            nm = name if seen[name] == 1 else f"{name}#{seen[name]}"
            fn = f"{prefix}.{nm}"
            if a.dtype.kind != "f":
                out[fn] = array_field(fn, a, kind="int")
                continue
            base = name
            meta = _typed(base, "block", "vtk-" + at["type"].lower(), deck)
            if "quantity" not in meta and nc > 1 and base in _NAME2ID and len(_NAME2ID[base]) == 1 and QUANTITIES[_NAME2ID[base][0]][3] == 3:
                q = QUANTITIES[_NAME2ID[base][0]]                 # a vector quantity is one array with components
                meta = {"format": "vtk-" + at["type"].lower(), "quantity": {"id": _NAME2ID[base][0], "name": q[1], "unit": q[2]},
                        "excv": deck.exception_value(_NAME2ID[base][0]) if deck else q[4], "component": "xyz"}
            out[fn] = array_field(fn, a, kind="real", meta=meta, invalid=_invalid(a, meta))
    pad = blob[end:]                                            # SWAN: newline + indentation before </AppendedData>
    if pad.strip(b"\n\r\t "):
        raise ValueError("VTK: bytes after the last appended block")
    text = (b[:j] + pad + b[k:]).decode("latin-1")
    out[prefix + ".structure"] = Field(prefix + ".structure", "text", re.sub(r"<!--.*?-->", "", text, flags=re.S).strip(), (), "str")
    return out


def is_swan_spectral(path):
    with open(path, "rb") as f:
        return f.read(8).startswith(b"SWAN   1")


def load_swan_spectral(path, prefix):
    """SWAN standard spectral file, version 1 (swanout2.ftn SWSPEC / swanser.ftn; SPECOUT and NESTOUT).

    Typed fields instead of one mixed-unit number list: locations, frequencies, directions, one field per quantity
    (1-D: value(location, frequency); 2-D: factor * integers as (direction, frequency, location) with the factor as
    the declared least printed digit), the status of every location (0 values, 1 NODATA, 2 ZERO) and the exact
    header structure (keywords, quantity names, units, exception values, time coding and the time stamp).  The
    structure is strict: LOCATION lines carry consecutive numbers 1..n, a time-coded file has exactly one time stamp
    before its locations, nothing is skipped and nothing may follow the last location."""
    lines = open(path, errors="replace").read().split("\n")
    pos = 0

    def nxt():
        nonlocal pos
        while pos < len(lines) and (lines[pos].strip() == "" or lines[pos].lstrip().startswith("$")):
            pos += 1
        if pos >= len(lines):
            return None
        pos += 1
        return lines[pos - 1]

    def numbers(nrec, per, what):
        """nrec records of exactly `per` numbers each.  SWAN writes every record on whole lines (swanout2.ftn SWSPEC:
        one location x y per line (CRFORM), one frequency / direction per line (F10.4), one frequency per line of a
        1-D spectrum (E12.4, 2F7.1); swanser.ftn WRSPEC: one frequency per record of MDC integers (FIX_SPEC)): a
        record ends at the end of a line, and a line with more numbers than its record holds is a surplus payload,
        never silently cut off (critic review 2026-12-06, pass 2, finding 6)."""
        vals, tk = [], []
        for r in range(nrec):
            got = []
            while len(got) < per:
                l = nxt()
                if l is None:
                    raise ValueError(f"SWAN spectral file: truncated ({what}, record {r + 1} of {nrec})")
                got.extend(l.split())
            if len(got) != per:
                raise ValueError(f"SWAN spectral file: {what}, record {r + 1} of {nrec} holds {len(got)} values, {per} expected "
                                 f"(surplus payload)")
            vals.extend(_tofloat(x) for x in got)
            tk.extend(got)
        return vals, tk

    def single(what):
        """A line that must hold exactly one token (NODATA / ZERO / FACTOR keywords, the factor itself)."""
        l = nxt()
        if l is None:
            raise ValueError(f"SWAN spectral file: truncated ({what})")
        t = l.split()
        if len(t) != 1:
            raise ValueError(f"SWAN spectral file: {what} line holds {len(t)} tokens, 1 expected: {l.strip()[:60]!r}")
        return t[0]

    head = nxt()
    if head is None or not head.startswith("SWAN   1"):
        raise ValueError("not a SWAN spectral file")
    skel = ["SWAN 1"]
    out = OrderedDict()
    loc = freq = dirs = None
    quants = []
    time_coded = False
    l = nxt()
    while l is not None:
        key = l.split()[0].upper()
        if key == "TIME":
            time_coded = True
            skel.append("TIME " + nxt().split()[0])
        elif key in ("LOCATIONS", "LONLAT"):
            n = int(nxt().split()[0])
            v, _ = numbers(n, 2, key)
            loc = np.array(v, np.float64).reshape(n, 2)
            skel.append(f"{key} {n}")
        elif key in ("AFREQ", "RFREQ"):
            n = int(nxt().split()[0])
            v, tk = numbers(n, 1, key)
            freq, fq, ffm = np.array(v, np.float64), np.array([_quantum(x) for x in tk]), _formats(tk)
            skel.append(f"{key} {n}")
        elif key in ("NDIR", "CDIR"):
            n = int(nxt().split()[0])
            v, tk = numbers(n, 1, key)
            dirs, dq, dfm = np.array(v, np.float64), np.array([_quantum(x) for x in tk]), _formats(tk)
            skel.append(f"{key} {n}")
        elif key == "QUANT":
            n = int(nxt().split()[0])
            for _ in range(n):
                name = nxt().split()[0]
                unit = nxt().split()[0]
                xl = nxt().split()[0]
                quants.append((name, unit, _tofloat(xl)))
                skel.append(f"QUANT {name} [{unit}] exception {xl}")
            break
        else:
            raise ValueError(f"SWAN spectral file: unknown keyword {key}")
        l = nxt()
    if loc is None or freq is None or not quants:
        raise ValueError("SWAN spectral file: incomplete header")
    fmt = "swan-spectral-" + ("2d" if dirs is not None else "1d")
    out[prefix + ".header"] = Field(prefix + ".header", "text", "\n".join(skel), (), "str")
    out[prefix + ".locations"] = array_field(prefix + ".locations", loc, kind="real", meta={"format": fmt})
    out[prefix + ".freq"] = array_field(prefix + ".freq", freq, kind="real", meta={"format": fmt, "print_formats": ffm}, quantum=fq)
    if dirs is not None:
        out[prefix + ".dir"] = array_field(prefix + ".dir", dirs, kind="real", meta={"format": fmt, "print_formats": dfm}, quantum=dq)
    nloc, nf = loc.shape[0], freq.size
    status = np.zeros(nloc, np.int32)
    if time_coded:                                              # one time stamp, then the locations of that time
        l = nxt()
        if l is None or l.split()[0].upper() in ("LOCATION", "NODATA", "FACTOR", "ZERO"):
            raise ValueError("SWAN spectral file: time-coded file without a time stamp")
        skel.append("TIMESTAMP " + l.split()[0])
        out[prefix + ".header"] = Field(prefix + ".header", "text", "\n".join(skel), (), "str")
    if dirs is None:
        vals = np.zeros((len(quants), nloc, nf)); qv = np.zeros((len(quants), nloc, nf))
        pf = [set() for _ in quants]
        for p in range(nloc):
            l = nxt()
            if l is None:
                raise ValueError("SWAN spectral file: truncated")
            parts = l.split()
            key = parts[0].upper()
            if key == "NODATA":
                if len(parts) != 1:
                    raise ValueError(f"SWAN spectral file: NODATA line of location {p + 1} holds {len(parts)} tokens")
                status[p] = 1
                for qi, q in enumerate(quants):
                    vals[qi, p, :] = q[2]
                continue
            if key != "LOCATION":
                raise ValueError(f"SWAN spectral file: expected LOCATION, got {key}")
            if len(parts) != 2 or parts[1] != str(p + 1):       # swanout2.ftn SWSPEC: 'LOCATION', IP
                raise ValueError(f"SWAN spectral file: location {p + 1} is numbered {' '.join(parts[1:]) or '(nothing)'}")
            v, tk = numbers(nf, len(quants), f"LOCATION {p + 1}")
            vals[:, p, :] = np.array(v).reshape(nf, len(quants)).T
            qv[:, p, :] = np.array([_quantum(x) for x in tk]).reshape(nf, len(quants)).T
            for qi in range(len(quants)):
                pf[qi].update(_pfmt(x) for x in tk[qi::len(quants)])
        for qi, (name, unit, xv) in enumerate(quants):
            meta = {"format": fmt, "spectral_quantity": {"name": name, "unit": unit}, "excv": xv, "print_formats": sorted(pf[qi])}
            out[f"{prefix}.{name}"] = array_field(f"{prefix}.{name}", vals[qi], kind="real", meta=meta,
                                                  invalid=_invalid(vals[qi], meta), quantum=qv[qi])
    else:
        nd = dirs.size
        name, unit, xv = quants[0]
        vals = np.zeros((nd, nf, nloc)); fac = np.zeros(nloc)
        for p in range(nloc):
            key = single(f"location {p + 1}").upper()
            if key == "NODATA":
                status[p] = 1
                vals[:, :, p] = xv
            elif key == "ZERO":
                status[p] = 2
            elif key == "FACTOR":
                fac[p] = _tofloat(single(f"FACTOR of location {p + 1}"))
                v, _ = numbers(nf, nd, f"location {p + 1}")
                vals[:, :, p] = fac[p] * np.array(v).reshape(nf, nd).T
            else:
                raise ValueError(f"SWAN spectral file: expected FACTOR/ZERO/NODATA, got {key}")
        meta = {"format": fmt, "spectral_quantity": {"name": name, "unit": unit}, "excv": xv}
        inv = np.broadcast_to((status == 1)[None, None, :], vals.shape)
        out[f"{prefix}.factor"] = array_field(f"{prefix}.factor", fac, kind="real", meta={"format": fmt})
        out[f"{prefix}.{name}"] = array_field(f"{prefix}.{name}", vals, kind="real", meta=meta, invalid=inv if inv.any() else None,
                                              quantum=np.broadcast_to(fac[None, None, :], vals.shape))
    out[prefix + ".location_status"] = array_field(prefix + ".location_status", status, kind="int")
    if nxt() is not None:
        raise ValueError("SWAN spectral file: data after the last location")
    return out


def load_text(path, prefix):
    """A text file of unknown structure: the skeleton and the numbers, both exact.  An unresolved payload is preserved
    exactly: a number is the token as written (9007199254740992 != 9007199254740993, 1.0 != 1.00); it is never
    converted to float64 (critic review 2026-12-06: float64 equated integers above 2^53)."""
    nums, skel = [], []
    with open(path, errors="replace") as f:
        for line in f:
            for t in line.split():
                d = None
                if NUM.match(t):
                    try:
                        d = Decimal(t.replace("D", "E").replace("d", "e"))
                    except InvalidOperation:
                        d = None
                if d is None:
                    skel.append(t)
                else:
                    nums.append(t); skel.append("#")
            skel.append("\n")
    out = OrderedDict()
    out[prefix + ".text"] = Field(prefix + ".text", "text", " ".join(skel), (), "str")
    if nums:
        out[prefix + ".numbers"] = Field(prefix + ".numbers", "text", " ".join(nums), (), "decimal")
    return out


def load_file(path, prefix=None, deck=None, hot_prefix="hot"):
    base = os.path.basename(path)
    ext = os.path.splitext(base)[1].lower()
    if ext == ".swgsp":
        return load_swgsp(path)
    if ext == ".hot":
        return load_hotfile(path, hot_prefix)
    prefix = prefix or base
    if ext in (".tab", ".tbl"):
        return load_table(path, prefix, deck)
    if ext == ".mat":
        return load_mat5(path, prefix, deck)
    if ext in (".vts", ".vtu"):
        return load_vtk(path, prefix, deck)
    if is_swan_spectral(path):
        return load_swan_spectral(path, prefix)
    if ext in (".spc", ".txt", ".dat"):
        return load_text(path, prefix)
    return OrderedDict([(prefix + ".bytes", Field(prefix + ".bytes", "bytes", _sha(path), (), "sha256"))])


def _add(out, new, src):
    """No delivered field may replace another: a field name that is already there is an error, never an overwrite."""
    for k, f in new.items():
        if k in out:
            raise ValueError(f"{src}: field {k} is delivered twice")
        out[k] = f


def load(path, case=None):
    """Dataset + provenance info for a file or a run directory.  The deck of the case (run.json, or `case`) types
    the output fields.  info: what the run itself records (case, deck hash, executable) -- the binding of the
    comparison to the runs (api.compare_paths) uses it, never the caller's label alone."""
    info = {"path": os.path.abspath(path)}
    if os.path.isdir(path):
        rj = os.path.join(path, "run.json")
        if not os.path.exists(rj):
            raise ValueError(f"{path}: not a run directory (no run.json)")
        run = load_strict(rj)
        info.update(variant=run["variant"], exe_sha256=run["exe_sha256"], case=run["case"], status=run["status"],
                    iterations=run["iterations"], deck_sha256=run.get("deck_sha256"), kind="run-directory")
        deck = case_deck(run["case"])                           # the run's own record, never the caller's label
        info["typed_by_deck"] = deck is not None
        out = OrderedDict()
        files = [f for f in sorted(run["outputs"]) if f not in VOLATILE]
        hot = [f for f in files if os.path.splitext(f)[1].lower() == ".hot"]
        for f in files:                                         # several hotfiles: one namespace each (hot@<file>.AC2)
            _add(out, load_file(os.path.join(path, f), deck=deck, hot_prefix="hot" if len(hot) < 2 else "hot@" + f), f)
        return out, info
    info["file_sha256"] = _sha(path) if os.path.getsize(path) < (1 << 30) else None
    info["kind"] = "file"
    rj = os.path.join(os.path.dirname(os.path.abspath(path)), "run.json")
    if os.path.exists(rj):
        run = load_strict(rj)
        info.update(variant=run["variant"], exe_sha256=run["exe_sha256"], case=run["case"], deck_sha256=run.get("deck_sha256"))
    deck = case_deck(info.get("case") or case)
    info["typed_by_deck"] = deck is not None
    return load_file(path, deck=deck), info
