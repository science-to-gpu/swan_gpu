#!/usr/bin/env python3
"""Bit-exact diff of a swg-serve_val Stage-21 post-replacement state dump against a swg::Capsule (.swgc).

lane stage21-val-dump (D-S21-H115, L0397). swg-serve_val with SWG_STAGE21_DUMP_DIR=<d> [SWG_STAGE21_DUMP_LABEL=<l>]
writes, for every matching run_stage21 hour, right before the solve:
  <d>/<label>/kgrpnt.i32  int32[MYC][MXC]            KGRPNT of the hour (KGRPNT_h with a wet_mask, else base)
  <d>/<label>/compda.f32  float32[MCMVAR][MCGRD]     COMPDA after WLEV / mask / wind / boundary replacement
  <d>/<label>/ac2.f32     float32[MCGRD][MSC][MDC]   AC2 as uploaded (CUDA sparse path: zero + boundary scatter)
  <d>/<label>/meta.json   dims, COMPDA column indices, effective scalars, CRC-32s of the arrays and tables
A capsule written by the validation host (swangpu_val, SWG_CAPSULE=...) holds the same arrays as SWAN had them at the
dispatch: KGRPNT(MXC,MYC), COMPDA(MCGRD,MCMVAR), AC2(MDC,MSC,MCGRD) (Fortran order = the C layouts above).

Comparison is on raw 32-bit words (-0.0 vs +0.0 and NaN payloads are differences). COMPDA columns are labelled with
every SWAN name that points at them (capsule J* scalars + dump meta j*); AC2 is split into boundary points (BGRIDP
entries with flag 1) and interior points.

usage:
  diff_stage21_state.py --dump DIR --capsule FILE.swgc [--json OUT.json] [--max-list N]
  diff_stage21_state.py --selftest
exit: 0 = zero bit differences, 1 = differences, 2 = usage / input error
"""
import argparse
import json
import os
import struct
import sys
import tempfile
import zlib

import numpy as np

SWG_I32, SWG_F32, SWG_F64, SWG_LOGICAL, SWG_CHAR, SWG_I64 = 1, 2, 3, 4, 5, 6
DTYPE_NP = {SWG_I32: "<i4", SWG_F32: "<f4", SWG_F64: "<f8", SWG_LOGICAL: "<i4", SWG_CHAR: "u1", SWG_I64: "<i8"}
DTYPE_SIZE = {SWG_I32: 4, SWG_F32: 4, SWG_F64: 8, SWG_LOGICAL: 4, SWG_CHAR: 1, SWG_I64: 8}
REC_MAGIC = 0x43455253
HDR = b"SWGCAPS1"
END = b"SWGCEND1"
# COMPDA column scalars the dump's meta.json carries (lower case there)
META_COLS = ["jbotlv", "jdp1", "jdp2", "jdp3", "jwx2", "jwy2", "jwx3", "jwy3", "jhsibc"]


class InputError(Exception):
    pass


def pad8(n):
    return (8 - n % 8) % 8


# ------------------------------------------------------------------------------------------------------- strict JSON
def _no_dup(pairs):
    d = {}
    for k, v in pairs:
        if k in d:
            raise InputError(f"duplicate JSON key '{k}'")
        d[k] = v
    return d


def _no_const(x):
    raise InputError(f"non-finite JSON constant {x}")


def _finite_float(s):
    v = float(s)
    if v != v or v in (float("inf"), float("-inf")):
        raise InputError(f"non-finite JSON number {s}")
    return v


def loads_strict(text):
    return json.loads(text, object_pairs_hook=_no_dup, parse_constant=_no_const, parse_float=_finite_float)  # pre_critic: allow(raw-json-load) strict hooks: dup keys + NaN/Inf rejected at parse (E23)


# ------------------------------------------------------------------------------------------------------------ capsule
def read_capsule(path):
    """Full validation of a SWGCAPS1 file (src/capsule/capsule.cpp Capsule::parse): magic, version, byte order,
    every record CRC, canonical padding, unique names, trailer. Returns {name: (dtype, shape tuple, payload bytes)}."""
    with open(path, "rb") as f:
        data = f.read()
    size = len(data)
    if size < 16 or data[:8] != HDR:
        raise InputError(f"{path}: not a capsule (magic)")
    ver, tag = struct.unpack_from("<II", data, 8)
    if ver != 1:
        raise InputError(f"{path}: unsupported capsule version {ver}")
    if tag != 0x01020304:
        raise InputError(f"{path}: byte order tag mismatch")
    off = 16
    out = {}
    crcs = bytearray()
    while True:
        if size - off >= 16 and data[off:off + 8] == END:
            break
        if size - off < 120:
            raise InputError(f"{path}: INCOMPLETE capsule (truncated before the trailer)")
        rec0 = off
        magic, _klass, dtype, rank = struct.unpack_from("<IIII", data, off)
        if magic != REC_MAGIC:
            raise InputError(f"{path}: record magic mismatch at byte {off}")
        shape = struct.unpack_from("<4q", data, off + 16)
        count, nbytes, flags, name_len, unit_len, reserved, _sent = struct.unpack_from("<QQIIIIq", data, off + 80)
        if flags > 1 or reserved != 0 or rank < 0 or rank > 4 or dtype not in DTYPE_SIZE:
            raise InputError(f"{path}: non-canonical record header at byte {off}")
        off += 120
        name = data[off:off + name_len].decode("ascii")
        names = name_len + unit_len
        if any(data[off + names:off + names + pad8(names)]):
            raise InputError(f"{path}: non-zero name padding in '{name}'")
        off += names + pad8(names)
        n = 1
        for e in shape[:rank]:
            if e < 0:
                raise InputError(f"{path}: negative extent in '{name}'")
            n *= e
        if n != count or n * DTYPE_SIZE[dtype] != nbytes:
            raise InputError(f"{path}: entry '{name}': count/bytes disagree with shape")
        if nbytes + pad8(nbytes) + 8 > size - off:
            raise InputError(f"{path}: INCOMPLETE capsule (truncated payload of '{name}')")
        payload = data[off:off + nbytes]
        off += nbytes
        if any(data[off:off + pad8(nbytes)]):
            raise InputError(f"{path}: non-zero payload padding in '{name}'")
        off += pad8(nbytes)
        crc, zero = struct.unpack_from("<II", data, off)
        if zero != 0:
            raise InputError(f"{path}: non-zero reserved field after '{name}'")
        if zlib.crc32(data[rec0:off]) & 0xFFFFFFFF != crc:
            raise InputError(f"{path}: CHECKSUM mismatch in entry '{name}'")
        off += 8
        if name in out:
            raise InputError(f"{path}: duplicate entry '{name}'")
        out[name] = (dtype, tuple(shape[:rank]), payload)
        crcs += struct.pack("<I", crc)
    nrec, cid = struct.unpack_from("<II", data, off + 8)
    if nrec != len(out):
        raise InputError(f"{path}: trailer record count mismatch")
    if zlib.crc32(bytes(crcs)) & 0xFFFFFFFF != cid:
        raise InputError(f"{path}: CHECKSUM mismatch in trailer")
    if off + 16 != size:
        raise InputError(f"{path}: trailing bytes after the trailer")
    return out


def cap_array(cap, name, dtype):
    if name not in cap:
        raise InputError(f"capsule has no entry '{name}'")
    dt, _shape, payload = cap[name]
    if dt != dtype:
        raise InputError(f"capsule entry '{name}' has dtype {dt}, expected {dtype}")
    return np.frombuffer(payload, dtype=DTYPE_NP[dtype])


def cap_scalar(cap, name):
    """int / float value of a rank-0/1-element numeric entry, or None if absent."""
    if name not in cap:
        return None
    dt, _shape, payload = cap[name]
    if dt == SWG_CHAR or len(payload) != DTYPE_SIZE[dt]:
        return None
    return np.frombuffer(payload, dtype=DTYPE_NP[dt])[0]


def write_capsule(path, entries):
    """Writer of the same format (selftest only): entries = [(name, klass, dtype, shape tuple, payload bytes)]."""
    buf = bytearray(HDR + struct.pack("<II", 1, 0x01020304))
    crcs = bytearray()
    for name, klass, dtype, shape, payload in entries:
        rank = len(shape)
        sh = list(shape) + [1] * (4 - rank)
        count = 1
        for e in shape:
            count *= e
        h = struct.pack("<IIII", REC_MAGIC, klass, dtype, rank) + struct.pack("<4q", *sh) + struct.pack("<4q", 1, 1, 1, 1)
        h += struct.pack("<QQIIIIq", count, len(payload), 0, len(name), 0, 0, 0)
        h += name.encode("ascii") + bytes(pad8(len(name)))
        rec = h + payload + bytes(pad8(len(payload)))
        crc = zlib.crc32(rec) & 0xFFFFFFFF
        buf += rec + struct.pack("<II", crc, 0)
        crcs += struct.pack("<I", crc)
    buf += END + struct.pack("<II", len(entries), zlib.crc32(bytes(crcs)) & 0xFFFFFFFF)
    with open(path, "wb") as f:
        f.write(buf)


# --------------------------------------------------------------------------------------------------------------- dump
def read_dump(d):
    mp = os.path.join(d, "meta.json")
    if not os.path.isfile(mp):
        raise InputError(f"{d}: no meta.json (incomplete or missing dump)")
    with open(mp, "r", encoding="utf-8") as f:
        meta = loads_strict(f.read())
    if meta.get("format") != "swg-stage21-dump-1":
        raise InputError(f"{mp}: unknown format {meta.get('format')!r}")
    for k in ("mxc", "myc", "mcgrd", "mdc", "msc", "mcmvar"):
        if type(meta.get(k)) is not int or meta[k] < 1:
            raise InputError(f"{mp}: '{k}' missing or not a positive int")
    sizes = {"kgrpnt": meta["mxc"] * meta["myc"], "compda": meta["mcmvar"] * meta["mcgrd"],
             "ac2": meta["mcgrd"] * meta["msc"] * meta["mdc"]}
    files = {"kgrpnt": ("kgrpnt.i32", "<i4"), "compda": ("compda.f32", "<f4"), "ac2": ("ac2.f32", "<f4")}
    arrs = {}
    for key, (fn, dt) in files.items():
        p = os.path.join(d, fn)
        with open(p, "rb") as f:
            raw = f.read()
        if len(raw) != 4 * sizes[key]:
            raise InputError(f"{p}: {len(raw)} bytes, expected {4 * sizes[key]}")
        want = meta.get("crc32", {}).get(key)
        got = "%08x" % (zlib.crc32(raw) & 0xFFFFFFFF)
        if want != got:
            raise InputError(f"{p}: CRC-32 {got} != meta.json {want} (corrupt dump)")
        arrs[key] = np.frombuffer(raw, dtype=dt)
    return meta, arrs


def write_dump(d, meta, kgrpnt, compda, ac2):
    """Writer of the swg-serve_val dump format (selftest only)."""
    os.makedirs(d, exist_ok=True)
    m = dict(meta)
    crc = dict(m.get("crc32", {}))
    for key, fn, a in (("kgrpnt", "kgrpnt.i32", kgrpnt.astype("<i4")), ("compda", "compda.f32", compda.astype("<f4")),
                       ("ac2", "ac2.f32", ac2.astype("<f4"))):
        raw = a.tobytes()
        crc[key] = "%08x" % (zlib.crc32(raw) & 0xFFFFFFFF)
        with open(os.path.join(d, fn), "wb") as f:
            f.write(raw)
    m["crc32"] = crc
    with open(os.path.join(d, "meta.json"), "w", encoding="utf-8") as f:
        f.write(json.dumps(m) + "\n")


# ---------------------------------------------------------------------------------------------------------- compare
def ordered(u):
    """uint32 float words -> int64 on a line where adjacent floats differ by 1 (+0 and -0 both map to 0)."""
    u = u.astype(np.int64)
    mag = u & 0x7FFFFFFF
    return np.where(u >> 31, -mag, mag)


def is_nan(u):
    return ((u & 0x7F800000) == 0x7F800000) & ((u & 0x007FFFFF) != 0)


def f32_cmp(s, c):
    """s, c: float32 arrays (same shape). Returns (diff index array, ulp array (-1 = NaN involved), abs diff array)."""
    us = s.view(np.uint32)
    uc = c.view(np.uint32)
    idx = np.nonzero(us != uc)[0]
    if idx.size == 0:
        return idx, np.zeros(0, np.int64), np.zeros(0, np.float64)
    a, b = us[idx], uc[idx]
    nan = is_nan(a) | is_nan(b)
    ulp = np.abs(ordered(a) - ordered(b))
    ulp = np.where(nan, -1, ulp)
    with np.errstate(invalid="ignore", over="ignore"):
        ad = np.abs(s[idx].astype(np.float64) - c[idx].astype(np.float64))
    ad = np.where(np.isfinite(ad), ad, np.nan)
    return idx, ulp, ad


def fval(x):
    x = float(x)
    if x != x:
        return "nan"
    if x in (float("inf"), float("-inf")):
        return "inf" if x > 0 else "-inf"
    return float("%.9g" % x)


def hexw(u):
    return "%08x" % int(u)


def stats(idx, ulp, ad):
    finite_ad = ad[~np.isnan(ad)] if ad.size else ad
    fin_ulp = ulp[ulp >= 0] if ulp.size else ulp
    return {"diffs": int(idx.size), "max_abs": float(finite_ad.max()) if finite_ad.size else 0.0,
            "max_ulp": int(fin_ulp.max()) if fin_ulp.size else 0, "nan_involved": int((ulp < 0).sum())}


def k_to_ij(kg, mxc, mcgrd):
    """0-based point index p -> (ix, iy) 1-based from KGRPNT; points never referenced (or only slot 1) -> None."""
    inv = np.full(mcgrd + 1, -1, np.int64)
    flat = np.arange(kg.size, dtype=np.int64)
    ok = (kg >= 2) & (kg <= mcgrd)
    inv[kg[ok]] = flat[ok]

    def f(p):
        g = inv[p + 1]
        if g < 0:
            return None, None
        return int(g % mxc) + 1, int(g // mxc) + 1
    return f


def compare(dump_dir, cap_path, max_list=10):
    meta, D = read_dump(dump_dir)
    cap = read_capsule(cap_path)
    rep = {"dump": os.path.abspath(dump_dir), "capsule": os.path.abspath(cap_path), "label": meta.get("label"),
           "hour_index": meta.get("hour_index"), "backend": meta.get("backend"), "scalars": {}, "fields": {},
           "dump_meta": {k: meta.get(k) for k in ("use_sparse", "want_mask", "fast_rebind_used", "bnd_written",
                                                   "bnd_masked_skipped", "forcing_src", "crc32")}}
    total = 0
    # ---- scalars
    dims = {}
    for k in ("MXC", "MYC", "MCGRD", "MDC", "MSC", "MCMVAR"):
        cv = cap_scalar(cap, k)
        sv = meta[k.lower()]
        rep["scalars"][k] = {"serve": sv, "cap": None if cv is None else int(cv), "equal": cv is not None and int(cv) == sv}
        if not rep["scalars"][k]["equal"]:
            raise InputError(f"dimension {k}: dump {sv} != capsule {cv}: different grids, no element compare possible")
        dims[k] = sv

    def f32_scalar(key_cap, key_meta):
        cv = cap_scalar(cap, key_cap)
        mv = meta.get(key_meta)
        if cv is None or not isinstance(mv, dict):
            return None
        cb = int(np.array([cv], np.float32).view(np.uint32)[0])
        sb = int(mv["bits"], 16)
        return {"serve": mv.get("value"), "cap": fval(cv), "serve_hex": "%08x" % sb, "cap_hex": "%08x" % cb, "equal": cb == sb}
    scal = [("DEPMIN", "depmin")]
    uniform = cap_scalar(cap, "VARWI") is not None and int(cap_scalar(cap, "VARWI")) == 0 and int(meta.get("iwind", 0)) != 0
    if uniform:
        scal += [("U10", "u10_eff"), ("WDIC", "wdic_eff")]
    for kc, km in scal:
        r = f32_scalar(kc, km)
        if r is not None:
            rep["scalars"][kc] = r
            total += 0 if r["equal"] else 1
    mxc, myc, mcgrd, mdc, msc, mcmvar = (dims[k] for k in ("MXC", "MYC", "MCGRD", "MDC", "MSC", "MCMVAR"))

    # ---- KGRPNT
    kc = cap_array(cap, "KGRPNT", SWG_I32)
    ks = D["kgrpnt"]
    if kc.size != ks.size:
        raise InputError("KGRPNT size mismatch")
    kd = np.nonzero(ks != kc)[0]
    rep["fields"]["KGRPNT"] = {"diffs": int(kd.size), "first": [
        {"ix": int(g % mxc) + 1, "iy": int(g // mxc) + 1, "serve": int(ks[g]), "cap": int(kc[g])} for g in kd[:max_list]]}
    total += int(kd.size)
    ij = k_to_ij(kc, mxc, mcgrd)

    # ---- COMPDA by column
    cc = cap_array(cap, "COMPDA", SWG_F32)
    cs = D["compda"]
    if cc.size != cs.size:
        raise InputError("COMPDA size mismatch")
    names = {}
    for nm, (dt, _sh, payload) in cap.items():
        if nm.startswith("J") and dt == SWG_I32 and len(payload) == 4:
            v = int(np.frombuffer(payload, "<i4")[0])
            if 1 <= v <= mcmvar:
                names.setdefault(v, set()).add(nm)
    for k in META_COLS:
        v = meta.get(k)
        if type(v) is int and 1 <= v <= mcmvar:
            names.setdefault(v, set()).add(k.upper())
    cols = {}
    for j in range(1, mcmvar + 1):
        nm = sorted(names.get(j, set()))
        label = "/".join(nm) if nm else "?"
        if j == 1:
            label = "COL1(alias of unrequested columns)" + ("" if not nm else ":" + label)
        a = cs[(j - 1) * mcgrd:j * mcgrd]
        b = cc[(j - 1) * mcgrd:j * mcgrd]
        idx, ulp, ad = f32_cmp(a, b)
        st = stats(idx, ulp, ad)
        st["name"] = label
        st["first"] = []
        for n_, p in enumerate(idx[:max_list]):
            ix, iy = ij(int(p))
            st["first"].append({"k": int(p) + 1, "ix": ix, "iy": iy, "serve": fval(a[p]), "cap": fval(b[p]),
                                "serve_hex": hexw(a.view(np.uint32)[p]), "cap_hex": hexw(b.view(np.uint32)[p]),
                                "ulp": int(ulp[n_]) if ulp[n_] >= 0 else None})
        cols[str(j)] = st
        total += st["diffs"]
    rep["fields"]["COMPDA"] = cols

    # ---- AC2 boundary vs interior
    ac = cap_array(cap, "AC2", SWG_F32)
    as_ = D["ac2"]
    if ac.size != as_.size:
        raise InputError("AC2 size mismatch")
    nbin = mdc * msc
    is_b = np.zeros(mcgrd, bool)
    if "BGRIDP" in cap:
        bg = cap_array(cap, "BGRIDP", SWG_I32).reshape(-1, 6)
        act = bg[bg[:, 1] == 1, 0]
        act = act[(act >= 1) & (act <= mcgrd)]
        is_b[act - 1] = True
    rep["ac2_boundary_points"] = int(is_b.sum())
    idx, ulp, ad = f32_cmp(as_, ac)
    pts = idx // nbin
    for region, sel in (("AC2_boundary", is_b[pts]), ("AC2_interior", ~is_b[pts])):
        ri, ru, ra = idx[sel], ulp[sel], ad[sel]
        st = stats(ri, ru, ra)
        st["points_with_diffs"] = int(np.unique(ri // nbin).size)
        st["first"] = []
        for n_, e in enumerate(ri[:max_list]):
            p = int(e // nbin)
            r = int(e % nbin)
            ix, iy = ij(p)
            st["first"].append({"k": p + 1, "ix": ix, "iy": iy, "is": r // mdc + 1, "id": r % mdc + 1,
                                "serve": fval(as_[e]), "cap": fval(ac[e]), "serve_hex": hexw(as_.view(np.uint32)[e]),
                                "cap_hex": hexw(ac.view(np.uint32)[e]), "ulp": int(ru[n_]) if ru[n_] >= 0 else None})
        rep["fields"][region] = st
        total += st["diffs"]
    rep["total_bit_diffs"] = total
    rep["verdict"] = "IDENTICAL" if total == 0 else "DIFFERENT"
    return rep


def summary(rep):
    out = [f"stage21 dump {rep['label']} (hour {rep['hour_index']}, {rep['backend']}) vs {os.path.basename(rep['capsule'])}",
           "  dump: " + ", ".join(f"{k}={rep['dump_meta'][k]}" for k in ("use_sparse", "want_mask", "fast_rebind_used",
                                                                         "bnd_written", "bnd_masked_skipped"))]
    for k, v in rep["scalars"].items():
        if not v.get("equal", True):
            out.append(f"  SCALAR {k}: serve {v.get('serve')} ({v.get('serve_hex', '')}) cap {v.get('cap')} ({v.get('cap_hex', '')})")
    kg = rep["fields"]["KGRPNT"]
    out.append(f"  KGRPNT: {kg['diffs']} diffs" + ("" if not kg["diffs"] else "  first " + "; ".join(
        f"({x['ix']},{x['iy']}) {x['serve']} vs {x['cap']}" for x in kg["first"][:5])))
    nd = 0
    for j, st in rep["fields"]["COMPDA"].items():
        if st["diffs"]:
            nd += 1
            out.append(f"  COMPDA col {j:>3} {st['name']}: {st['diffs']} diffs, max_abs {st['max_abs']:.3g}, max_ulp {st['max_ulp']}"
                       + (f", NaN {st['nan_involved']}" if st["nan_involved"] else ""))
            for x in st["first"][:5]:
                out.append(f"      k={x['k']} ({x['ix']},{x['iy']}) serve {x['serve']} [{x['serve_hex']}] cap {x['cap']} [{x['cap_hex']}] ulp {x['ulp']}")
    out.append(f"  COMPDA: {nd} of {len(rep['fields']['COMPDA'])} columns differ")
    for region in ("AC2_boundary", "AC2_interior"):
        st = rep["fields"][region]
        out.append(f"  {region}: {st['diffs']} diffs in {st['points_with_diffs']} points, max_abs {st['max_abs']:.3g}, max_ulp {st['max_ulp']}")
        for x in st["first"][:5]:
            out.append(f"      k={x['k']} ({x['ix']},{x['iy']}) is={x['is']} id={x['id']} serve {x['serve']} [{x['serve_hex']}] "
                       f"cap {x['cap']} [{x['cap_hex']}] ulp {x['ulp']}")
    out.append(f"  VERDICT {rep['verdict']}: {rep['total_bit_diffs']} bit diffs")
    return "\n".join(out)


# ----------------------------------------------------------------------------------------------------------- selftest
def _selftest():
    rng = np.random.default_rng(115)
    mxc, myc, mdc, msc = 6, 5, 4, 3
    ngrid = mxc * myc
    kg = np.ones(ngrid, np.int32)
    wet = [g for g in range(ngrid) if g not in (4, 5, 11, 29)]  # 4 land cells -> slot 1
    for n_, g in enumerate(wet):
        kg[g] = n_ + 2
    mcgrd = len(wet) + 1
    J = {"JDP1": 2, "JDP2": 3, "JDP3": 4, "JWX2": 5, "JWY2": 6, "JHS": 7, "JQB": 8, "JUBOT": 9}
    meta_j = {"jbotlv": 10, "jdp1": 2, "jdp2": 3, "jdp3": 4, "jwx2": 5, "jwy2": 6, "jwx3": 11, "jwy3": 12, "jhsibc": 13}
    mcmvar = 13
    compda = rng.normal(5.0, 2.0, (mcmvar, mcgrd)).astype(np.float32)
    compda[0, :] = 0.0
    ac2 = np.zeros((mcgrd, msc, mdc), np.float32)
    bpts = [int(kg[g]) for g in range(mxc) if kg[g] > 1]  # iy = 1 row is the boundary
    for k in bpts:
        ac2[k - 1] = rng.uniform(0.0, 1.0, (msc, mdc)).astype(np.float32)
    ac2[bpts[0] - 1, 0, 0] = 0.0
    interior_k = int(kg[mxc * 2 + 2])  # (3,3)
    ac2[interior_k - 1, 1, 2] = 0.25
    bg = []
    for n_, k in enumerate(bpts):
        bg += [k, 1, 1000, 1, 0, 1]
    bg += [bpts[1], 0, 0, 1, 0, 1]  # inactive entry
    nbgrpt = len(bg) // 6

    def i32(v):
        return struct.pack("<i", v)

    def f32(v):
        return struct.pack("<f", v)
    ents = [("MXC", 1, SWG_I32, (), i32(mxc)), ("MYC", 1, SWG_I32, (), i32(myc)), ("MCGRD", 1, SWG_I32, (), i32(mcgrd)),
            ("MDC", 1, SWG_I32, (), i32(mdc)), ("MSC", 1, SWG_I32, (), i32(msc)), ("MCMVAR", 1, SWG_I32, (), i32(mcmvar)),
            ("NBGRPT", 1, SWG_I32, (), i32(nbgrpt)), ("VARWI", 1, SWG_I32, (), i32(1)), ("IWIND", 1, SWG_I32, (), i32(4)),
            ("DEPMIN", 1, SWG_F32, (), f32(0.05)), ("U10", 1, SWG_F32, (), f32(0.0)), ("WDIC", 1, SWG_F32, (), f32(0.0))]
    ents += [(k, 1, SWG_I32, (), i32(v)) for k, v in J.items()]
    ents += [("KGRPNT", 1, SWG_I32, (mxc, myc), kg.astype("<i4").tobytes()),
             ("BGRIDP", 1, SWG_I32, (len(bg),), np.array(bg, "<i4").tobytes()),
             ("COMPDA", 2, SWG_F32, (mcgrd, mcmvar), compda.astype("<f4").tobytes()),
             ("AC2", 3, SWG_F32, (mdc, msc, mcgrd), ac2.astype("<f4").tobytes())]

    def fmeta():
        return {"bits": "%08x" % int(np.array([0.05], np.float32).view(np.uint32)[0]), "value": 0.05}
    meta = {"format": "swg-stage21-dump-1", "label": "h115", "hour_index": 0, "backend": "cpu", "mxc": mxc, "myc": myc,
            "mcgrd": mcgrd, "mdc": mdc, "msc": msc, "mcmvar": mcmvar, "iwind": 4, "varwi": 1, "depmin": fmeta(),
            "u10_eff": {"bits": "00000000", "value": 0.0}, "wdic_eff": {"bits": "00000000", "value": 0.0},
            "use_sparse": False, "want_mask": False, "fast_rebind_used": True, "bnd_written": len(bpts),
            "bnd_masked_skipped": 0, "forcing_src": "hour", "crc32": {}}
    meta.update(meta_j)
    fails = []
    with tempfile.TemporaryDirectory(prefix="s21diff_selftest_") as td:
        cp = os.path.join(td, "cap.swgc")
        write_capsule(cp, ents)
        read_capsule(cp)  # parses its own output

        def run(name, kgm=None, cdm=None, acm=None):
            d = os.path.join(td, name)
            write_dump(d, meta, kg if kgm is None else kgm, compda if cdm is None else cdm, ac2 if acm is None else acm)
            return compare(d, cp)

        def bump(a, flat_index, delta=1):
            b = a.copy()
            v = b.reshape(-1).view(np.uint32)
            v[flat_index] = np.uint32(int(v[flat_index]) + delta)
            return b

        r = run("same")
        if r["total_bit_diffs"] != 0:
            fails.append(f"identical dump reported {r['total_bit_diffs']} diffs")

        def only(rep, field, col=None):
            """every other field must be zero; returns the stats of the expected field."""
            got = None
            for f, st in rep["fields"].items():
                if f == "COMPDA":
                    for j, s in st.items():
                        if field == "COMPDA" and int(j) == col:
                            got = s
                        elif s["diffs"]:
                            fails.append(f"{field}{col or ''}: stray diff in COMPDA col {j}")
                elif f == field:
                    got = st
                elif st["diffs"]:
                    fails.append(f"{field}{col or ''}: stray diff in {f}")
            return got
        cases = []
        p = 7  # 0-based point index
        ixy = k_to_ij(kg, mxc, mcgrd)(p)
        for nm, col in (("JWX2", meta_j["jwx2"]), ("JDP2", meta_j["jdp2"]), ("JHSIBC", meta_j["jhsibc"])):
            rep = run("col_" + nm, cdm=bump(compda, (col - 1) * mcgrd + p))
            st = only(rep, "COMPDA", col)
            cases.append(nm)
            if (not st or st["diffs"] != 1 or st["max_ulp"] != 1 or nm not in st["name"] or st["first"][0]["k"] != p + 1
                    or (st["first"][0]["ix"], st["first"][0]["iy"]) != ixy):
                fails.append(f"{nm} 1-ULP not pinpointed: {st}")
        # interior AC2 (point (3,3), is=2, id=3) 1 ULP
        e = (interior_k - 1) * mdc * msc + 1 * mdc + 2
        st = only(run("ac2_int", acm=bump(ac2, e)), "AC2_interior")
        if not st or st["diffs"] != 1 or st["max_ulp"] != 1 or (st["first"][0]["ix"], st["first"][0]["iy"],
                                                               st["first"][0]["is"], st["first"][0]["id"]) != (3, 3, 2, 3):
            fails.append(f"interior AC2 1-ULP not pinpointed: {st}")
        # boundary AC2 1 ULP
        e = (bpts[2] - 1) * mdc * msc + 2 * mdc + 1
        st = only(run("ac2_bnd", acm=bump(ac2, e)), "AC2_boundary")
        if not st or st["diffs"] != 1 or st["max_ulp"] != 1 or st["first"][0]["k"] != bpts[2] or st["first"][0]["is"] != 3:
            fails.append(f"boundary AC2 1-ULP not pinpointed: {st}")
        # -0.0 sign flip of a +0.0 boundary bin (ULP distance 0, still a bit diff)
        a2 = ac2.copy()
        a2[bpts[0] - 1, 0, 0] = np.float32(-0.0)
        st = only(run("negzero", acm=a2), "AC2_boundary")
        if not st or st["diffs"] != 1 or st["max_ulp"] != 0 or st["first"][0]["serve_hex"] != "80000000":
            fails.append(f"-0.0 sign flip not caught: {st}")
        # NaN payload difference in COMPDA JQB column
        cd2 = compda.copy()
        cd2[J["JQB"] - 1, p] = np.float32("nan")
        st = only(run("nan", cdm=cd2), "COMPDA", J["JQB"])
        if not st or st["diffs"] != 1 or st["nan_involved"] != 1 or st["first"][0]["ulp"] is not None:
            fails.append(f"NaN not caught: {st}")
        # KGRPNT: one wet cell masked to slot 1
        k2 = kg.copy()
        k2[mxc * 3 + 1] = 1
        st = only(run("kgrpnt", kgm=k2), "KGRPNT")
        if not st or st["diffs"] != 1 or (st["first"][0]["ix"], st["first"][0]["iy"], st["first"][0]["serve"]) != (2, 4, 1):
            fails.append(f"KGRPNT diff not pinpointed: {st}")
        # corrupt dump (CRC mismatch) and corrupt capsule must be input errors, never "0 diffs"
        d = os.path.join(td, "same")
        with open(os.path.join(d, "ac2.f32"), "r+b") as f:
            f.seek(4)
            f.write(b"\x01")
        try:
            compare(d, cp)
            fails.append("corrupt dump accepted")
        except InputError:
            pass
        raw = bytearray(open(cp, "rb").read())
        raw[200] ^= 1
        bad = os.path.join(td, "bad.swgc")
        with open(bad, "wb") as f:
            f.write(raw)
        try:
            read_capsule(bad)
            fails.append("corrupt capsule accepted")
        except InputError:
            pass
    if fails:
        for f in fails:
            print("SELFTEST FAIL:", f)
        return 1
    print("SELFTEST PASS: identical=0 diffs; caught 1-ULP JWX2/JDP2/JHSIBC, interior AC2 (3,3,is2,id3), boundary AC2, "
          "-0.0 sign flip, NaN, KGRPNT; corrupt dump & capsule refused")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dump", help="swg-serve_val dump directory <SWG_STAGE21_DUMP_DIR>/<label>")
    ap.add_argument("--capsule", help="swangpu_val capsule .swgc")
    ap.add_argument("--json", help="write the full report as JSON")
    ap.add_argument("--max-list", type=int, default=10)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args(argv)
    if a.selftest:
        return _selftest()
    if not a.dump or not a.capsule:
        ap.print_usage(sys.stderr)
        return 2
    try:
        rep = compare(a.dump, a.capsule, a.max_list)
    except (InputError, OSError, ValueError) as e:
        print(f"diff_stage21_state: ERROR {e}", file=sys.stderr)
        return 2
    print(summary(rep))
    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump(rep, f, indent=1, allow_nan=False)
            f.write("\n")
    return 0 if rep["total_bit_diffs"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
