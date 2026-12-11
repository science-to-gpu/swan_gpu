#!/usr/bin/env python3
"""End-to-end Stage-21 persistent batched swg-serve gate (lane m2-stage21-serve).

Validates operational Stage-21 (`load_stage21`, `run_stage21`, `unload_stage21`) on real Tenerife
coastal child decks (`BOUNDSPEC SEGMENT IJ ... VARIABLE FILE` + `INPGRID WIND` + `SET LEVEL` in
BOTH `no_dissurf` and `with_dissurf` modes, plus stock `canairy_nest` `BOUNDNEST1`) against BOTH
pinned serial SWAN 41.51 (`bbd80445`) AND single-run `swangpu` CLI with 0 IEEE-754 bit diffs.

Subcommands (scripts/host.sh sourced; stage/score on SWG_CPUS, drive inside scripts/gpu_run.sh):
  gate_stage21_batch.py stage --kit DIR --build BUILD_CUDA [--serial-exe X]
  gate_stage21_batch.py drive --kit DIR --build BUILD_CUDA --result R.json
  gate_stage21_batch.py score --kit DIR --build BUILD_CUDA --result R.json --out gate.json
  gate_stage21_batch.py prune --kit DIR
"""
import argparse
import hashlib
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import time
import zlib

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "tests", "lib"))
import swg_evidence as ev  # noqa: E402

WIND_NAME = "wind_20260320_0600.dat"
NESTBND_NAME = "nestbnd_20260320_06"

QTY_7 = [
    ("DEPTH", "DEP", "Depth"),
    ("HSIGN", "HS", "Hsig"),
    ("RTP", "RTP", "RTpeak"),
    ("TM01", "TM01", "Tm01"),
    ("DIR", "DIR", "Dir"),
    ("DSPR", "DSPR", "Dspr"),
    ("QB", "QB", "Qb"),
]
QTY_6 = [q for q in QTY_7 if q[0] != "QB"]
QTY_8 = QTY_7 + [("DISSURF", "DISSURF", "Ssurf")]

# 16 hours: hours 0..7 are 8 ALL-DISTINCT tides (used for B=1=[0] and B=8=[0..7]);
# hours 8..15 share tides with 0..3 so B=16=[0..15] has 8 WLEV groups (4 shared groups of 3 + 4 singletons).
# Note: wlev=-0.45 hits SWAN 41.51 KSCIP1 SND==2.5f exact threshold (la-tejita 04Z, covered in ec73f8b / L0333).
WLEVS_16 = [
    -0.85, -0.45, -0.15, 0.00, 0.25, 0.55, 0.80, 1.10,
    -0.85, -0.45, -0.15, 0.00, -0.85, -0.45, -0.15, 0.00,
]
WLEVS_CAN4 = [-0.60, 0.00, 0.40, 0.90]

# 6 real wet ocean boundary locations from nestbnd_20260320_06 (South: 0, 157, 313; West: 1117, 995, 873)
BOUNDSPEC_LOC_IDX = [0, 157, 313, 1117, 995, 873]
BOUNDSPEC_FILES = ["b_s1.spc", "b_s2.spc", "b_s3.spc", "b_w1.spc", "b_w2.spc", "b_w3.spc"]

# DECISIONS_STAGE21 #27/#28 dynamic per-hour wet_mask (lane stage21-dynamic-kgrpnt): tide-masked -999 bathymetry
# ("depth <= cut -> -999") driven through ONE unmasked base capsule (bs_no_base). "c25s" additionally dries the
# east end of the SOUTH BOUNDSPEC segment (iy=1, ix>=296) -> BGRIDP endpoints masked (SWBCPT parity, skipped).
# Hours (hour index into hours_16 inputs, mask key | None): h00/h08 share WLEV+mask (one tile), h12 shares WLEV with
# h00 but not the mask (separate tile), h01/h03 share the mask at different WLEV, h04 is unmasked (base KGRPNT).
DYN_MASK_CUTS = {"c10": 1.0, "c25": 2.5, "c60": 6.0, "c25s": 2.5}
DYN_HOURS = [(0, "c10"), (1, "c25"), (2, "c60"), (3, "c25"), (4, None), (8, "c10"), (12, "c60"), (5, "c25s")]
DYN_MXC, DYN_MYC = 315, 246
# Cartesian 1:1 proof (manager GO 14:17Z): operational basins are COORDINATES CARTESIAN with INPGRID BOTTOM == CGRID
# (origin 0 0 0, exact DX = DY): SVALQI weights are exactly (1,0,0,0), so wet_mask ONLY (no load 'bottom') must be
# bit-exact. Same nest.bot / masks on a 10 m grid, uniform WIND 10 270, LOCATIONS boundary spectra.
CART_HOURS = [(0, "c10"), (5, "c25s"), (2, "c60")]


def make_cart_deck(wlev):
    d = make_uwind_deck(wlev, 10.0, 270.0, BOUNDSPEC_FILES)
    for a_, b_ in (("PROJ 's21uw' '0001'", "PROJ 's21ct' '0001'"),
                   ("COORDINATES SPHERICAL CCM", "COORDINATES CARTESIAN"),
                   ("CGRID REGULAR -16.82 27.99 0.0 0.16 0.11 314 245", "CGRID REGULAR 0. 0. 0. 3140. 2450. 314 245"),
                   ("INPGRID BOTTOM REGULAR -16.82 27.99 0.0 314 245 0.000509554140127389 0.0004489795918367469",
                    "INPGRID BOTTOM REGULAR 0. 0. 0. 314 245 10. 10.")):
        if a_ not in d:
            raise RuntimeError(f"make_cart_deck: '{a_}' not in deck")
        d = d.replace(a_, b_)
    return d


def cart_spc(src, dst):
    """Copy a LONLAT 1-location .spc as a LOCATIONS (x-y) file at (0, 0); spectra unchanged."""
    ln = open(src).read().split("\n")
    i = next(k for k, x in enumerate(ln) if x.startswith("LONLAT"))
    if ln[i + 1].split()[0] != "1":
        raise RuntimeError(f"cart_spc: {src} has more than one location")
    ln[i] = "LOCATIONS                               locations in x-y-space"
    ln[i + 2] = "      0.00        0.00"
    with open(dst, "w", encoding="ascii") as f:
        f.write("\n".join(ln))


def dyn_bottom_spec(kit):
    """#27 rev 2.2: raw INPGRID BOTTOM of the unmasked base deck (assets/nest.bot, IDLA=4, FAC 1) as f32 + the deck's
    own INPGRID BOTTOM REGULAR parameters (same decimal text -> double as SWAN's INDBLE)."""
    vals = [float(t) for t in open(os.path.join(kit, "assets", "nest.bot")).read().split()]
    fp = os.path.join(kit, "assets", "nest_bot.f32")
    with open(fp, "wb") as f:
        f.write(struct.pack(f"<{len(vals)}f", *vals))
    b_, c_ = crc32_file(fp)
    tok = None
    for ln in open(os.path.join(kit, "decks", "bs_no_h00", "INPUT")):
        if ln.split()[:3] == ["INPGRID", "BOTTOM", "REGULAR"]:
            tok = ln.split()
    if tok is None or tok[10] != "EXCEPTION":
        raise RuntimeError("dyn_bottom_spec: INPGRID BOTTOM REGULAR ... EXCEPTION line not found")
    inp = {"xpinp": float(tok[3]), "ypinp": float(tok[4]), "alpinp": float(tok[5]), "mxinp": int(tok[6]),
           "myinp": int(tok[7]), "dxinp": float(tok[8]), "dyinp": float(tok[9]), "excval": float(tok[11])}
    return {"path": fp, "bytes": b_, "crc32": c_}, inp


def dyn_mask_bytes(bot_vals, key):
    cut = DYN_MASK_CUTS[key]
    m = bytearray(DYN_MXC * DYN_MYC)
    for i, v in enumerate(bot_vals):
        m[i] = 1 if (v != -999.0 and v > cut) else 0
    if key == "c25s":
        for ix in range(296, DYN_MXC + 1):
            m[ix - 1] = 0
    return bytes(m)


def print_removed_rc(print_path):
    """SWAN 41.51 CGBOUN removals from PRINT as sorted 0-based [row, col] = [iy-1, ix-1]."""
    txt = open(print_path, errors="replace").read()
    pts = re.findall(r"Point with index \(\s*(\d+),\s*(\d+)\)", txt)
    return sorted([int(iy) - 1, int(ix) - 1] for ix, iy in pts)


def die(msg):
    sys.stderr.write(f"[gate_stage21_batch] {msg}\n")
    sys.exit(2)


def env_cpus():
    cpus = os.environ.get("SWG_CPUS")
    if not cpus:
        die("SWG_CPUS unset (source scripts/host.sh and export lane SWG_CPUS)")
    return cpus, ev.parse_cpu_list(cpus)


def pinned_sha():
    with open(os.path.join(ROOT, "cmake", "oracle_pin.txt"), encoding="utf-8") as f:
        for line in f:
            if line.startswith("exe_sha256:"):
                return line.split(":", 1)[1].strip()
    die("cmake/oracle_pin.txt missing exe_sha256")
    return ""


def crc32_file(path):
    with open(path, "rb") as f:
        b = f.read()
    return len(b), f"{zlib.crc32(b) & 0xFFFFFFFF:08x}"


# ---------------------------------------------------------------------------------------------------- capsule reader
def read_swgc_entries(path, want_names):
    """Minimal pure-stdlib SWGCAPS1 reader extracting requested entry (shape, dtype, raw bytes)."""
    with open(path, "rb") as f:
        data = f.read()
    if data[:8] != b"SWGCAPS1":
        die(f"{path}: bad capsule magic")
    off = 16
    out = {}
    want = set(want_names)
    while off < len(data):
        if data[off:off + 8] == b"SWGCEND1":
            break
        magic, _klass, dtype, rank = struct.unpack_from("<IIII", data, off)
        if magic != 0x43455253:
            die(f"{path}: bad record magic at {off}")
        shape = struct.unpack_from("<4q", data, off + 16)
        _count, nbytes, _flags, name_len, unit_len, _res, _sent = struct.unpack_from("<QQIIIIq", data, off + 80)
        off += 120
        name = data[off:off + name_len].decode("ascii")
        pad = (8 - (name_len + unit_len) % 8) % 8
        off += name_len + unit_len + pad
        payload = data[off:off + nbytes]
        ppad = (8 - nbytes % 8) % 8
        off += nbytes + ppad + 8  # crc + zero
        if name in want:
            out[name] = (dtype, shape[:rank], payload)
            if len(out) == len(want):
                break
    missing = want - set(out)
    if missing:
        die(f"{path}: missing capsule entries {sorted(missing)}")
    return out


def extract_wind_binaries(cap_path, out_mcgrd, out_grid):
    """Extract COMPDA(:, JWX2/JWY2) -> [2][MCGRD] and [2][MYC][MXC] F32 binaries from a captured capsule."""
    ent = read_swgc_entries(cap_path, ["MCGRD", "MXC", "MYC", "JWX2", "JWY2", "KGRPNT", "COMPDA"])
    mcgrd = struct.unpack("<i", ent["MCGRD"][2])[0]
    mxc = struct.unpack("<i", ent["MXC"][2])[0]
    myc = struct.unpack("<i", ent["MYC"][2])[0]
    jwx2 = struct.unpack("<i", ent["JWX2"][2])[0]
    jwy2 = struct.unpack("<i", ent["JWY2"][2])[0]
    kgrpnt = struct.unpack(f"<{mxc * myc}i", ent["KGRPNT"][2])
    compda_raw = ent["COMPDA"][2]
    col_b = mcgrd * 4
    wx_bytes = compda_raw[(jwx2 - 1) * col_b: jwx2 * col_b]
    wy_bytes = compda_raw[(jwy2 - 1) * col_b: jwy2 * col_b]
    with open(out_mcgrd, "wb") as f:
        f.write(wx_bytes)
        f.write(wy_bytes)
    wx = struct.unpack(f"<{mcgrd}f", wx_bytes)
    wy = struct.unpack(f"<{mcgrd}f", wy_bytes)
    u_grid = [0.0] * (mxc * myc)
    v_grid = [0.0] * (mxc * myc)
    for idx, k in enumerate(kgrpnt):
        if k > 1:
            u_grid[idx] = wx[k - 1]
            v_grid[idx] = wy[k - 1]
    with open(out_grid, "wb") as f:
        f.write(struct.pack(f"<{mxc * myc}f", *u_grid))
        f.write(struct.pack(f"<{mxc * myc}f", *v_grid))
    return {"mcgrd": mcgrd, "mxc": mxc, "myc": myc}


def extract_action_bin(cap_path, out_path):
    """Extract verbatim SWAN 41.51 BSPECS[NBSPEC][MSC][MDC] (DirFast f32) from cold-start capsule AC2 via BGRIDP."""
    ent = read_swgc_entries(cap_path, ["MCGRD", "MDC", "MSC", "NBSPEC", "BGRIDP", "AC2"])
    mcgrd = struct.unpack("<i", ent["MCGRD"][2])[0]
    mdc = struct.unpack("<i", ent["MDC"][2])[0]
    msc = struct.unpack("<i", ent["MSC"][2])[0]
    nbspec = struct.unpack("<i", ent["NBSPEC"][2])[0]
    nbgrpt = len(ent["BGRIDP"][2]) // 24
    bgridp = struct.unpack(f"<{6 * nbgrpt}i", ent["BGRIDP"][2])
    ac2_raw = ent["AC2"][2]
    nbin_bytes = mdc * msc * 4
    if len(ac2_raw) != mcgrd * nbin_bytes:
        die(f"{cap_path}: AC2 byte size mismatch")
    found = {}
    for i in range(nbgrpt):
        indxgr, flag, w1, k1, _w2, k2 = bgridp[6 * i: 6 * i + 6]
        if flag != 1:
            continue
        spec_k = None
        if w1 > 990:
            spec_k = k1
        elif w1 < 10:
            spec_k = k2
        if spec_k is not None and 1 <= spec_k <= nbspec and spec_k not in found:
            off = (indxgr - 1) * nbin_bytes
            found[spec_k] = ac2_raw[off: off + nbin_bytes]
    if len(found) != nbspec:
        die(f"{cap_path}: could only extract {len(found)}/{nbspec} exact BSPECS entries from BGRIDP")
    with open(out_path, "wb") as f:
        for k in range(1, nbspec + 1):
            f.write(found[k])
    return crc32_file(out_path)


# ---------------------------------------------------------------------------------------------------- MAT-5 reader
def load_mat5(path):
    """Parse uncompressed little-endian MAT-5 mxSINGLE_CLASS 2D matrices -> {name: (nrow, ncol, raw_bytes)}."""
    with open(path, "rb") as f:
        b = f.read()
    if len(b) < 128 or b[126:128] != b"IM":
        raise ValueError(f"{path}: not little-endian MAT-5")
    out = {}
    o = 128
    while o < len(b):
        if len(b) - o < 8:
            raise ValueError(f"{path}: truncated tag at {o}")
        t, n = struct.unpack_from("<II", b, o)
        if t != 14:
            raise ValueError(f"{path}: element type {t} != miMATRIX")
        end = o + 8 + n
        if end > len(b):
            raise ValueError(f"{path}: truncated miMATRIX")
        p = o + 8
        subs = []
        while p < end:
            tt = struct.unpack_from("<I", b, p)[0]
            if tt >> 16:
                ln = tt >> 16
                subs.append((tt & 0xFFFF, p + 4, ln))
                p += 8
            else:
                ln = struct.unpack_from("<I", b, p + 4)[0]
                subs.append((tt, p + 8, ln))
                p += 8 + ((ln + 7) // 8) * 8
        if len(subs) != 4:
            raise ValueError(f"{path}: expected 4 sub-elements, got {len(subs)}")
        nrow, ncol = struct.unpack_from("<ii", b, subs[1][1])
        name = b[subs[2][1]:subs[2][1] + subs[2][2]].decode("ascii")
        raw = b[subs[3][1]:subs[3][1] + subs[3][2]]
        if len(raw) != nrow * ncol * 4:
            raise ValueError(f"{path}: {name} byte size mismatch")
        out[name] = (nrow, ncol, raw)
        o += 8 + ((n + 7) // 8) * 8
    return out


def mat_compare(ours_p, ref_p, qty_list):
    ours, ref = load_mat5(ours_p), load_mat5(ref_p)
    compared = mism = 0
    notes = []
    want = [q[2] for q in qty_list]
    for nm in want:
        if nm not in ours or nm not in ref:
            notes.append(f"missing {nm}")
            mism += 1
            continue
        a, b = ours[nm], ref[nm]
        if a[0] != b[0] or a[1] != b[1]:
            notes.append(f"{nm}: shape {a[:2]} vs {b[:2]}")
            mism += 1
            continue
        n = a[0] * a[1]
        compared += n
        if a[2] != b[2]:
            ua, ub = struct.unpack(f"<{n}I", a[2]), struct.unpack(f"<{n}I", b[2])
            d = sum(1 for x, y in zip(ua, ub) if x != y)
            mism += d
            notes.append(f"{nm}: {d} bit diffs")
    extra = sorted(set(ours) - set(want))
    if extra:
        notes.append(f"unexpected vars {extra}")
        mism += 1
    return compared, mism, notes


# ---------------------------------------------------------------------------------------------------- asset generators
def parse_swan_spc(path):
    """Parse SWAN ASCII spectral file -> dict with header, xy list, freq/dir/quant lines, and per-loc blocks."""
    with open(path, encoding="ascii") as f:
        lines = f.read().splitlines()
    i = 0
    head = [lines[i]]
    i += 1
    while i < len(lines) and (lines[i].startswith("$") or lines[i].startswith("!")):
        head.append(lines[i])
        i += 1
    coord_hdr = lines[i]
    i += 1
    nloc = int(lines[i].split()[0])
    i += 1
    xy_lines = lines[i:i + nloc]
    i += nloc
    mid_lines = []
    # RFREQ/AFREQ + nfre + freqs + NDIR/CDIR + nang + dirs + QUANT + 1 + VaDens + unit + exc
    mid_lines.append(lines[i]); i += 1
    nfre = int(lines[i].split()[0]); mid_lines.append(lines[i]); i += 1
    mid_lines.extend(lines[i:i + nfre]); i += nfre
    mid_lines.append(lines[i]); i += 1
    nang = int(lines[i].split()[0]); mid_lines.append(lines[i]); i += 1
    mid_lines.extend(lines[i:i + nang]); i += nang
    mid_lines.extend(lines[i:i + 5]); i += 5  # QUANT, 1, VaDens, unit, exc
    blocks = []
    for _ in range(nloc):
        tag = lines[i].strip()
        i += 1
        if tag in ("NODATA", "ZERO"):
            blocks.append((tag, None, []))
        elif tag == "FACTOR":
            fac = float(lines[i].strip())
            i += 1
            rows = []
            for _f in range(nfre):
                rows.append([int(x) for x in lines[i].split()])
                i += 1
            blocks.append(("FACTOR", fac, rows))
        else:
            die(f"{path}: unexpected spectrum tag {tag!r} at line {i}")
    return {
        "head": head,
        "coord_hdr": coord_hdr,
        "xy_lines": xy_lines,
        "mid_lines": mid_lines,
        "nfre": nfre,
        "nang": nang,
        "blocks": blocks,
    }


def write_swan_spc(spec, loc_indices, out_path, fac_scale_fn, dir_shift=0):
    """Write a SWAN ASCII .spc file for selected locations with deterministic factor scaling & direction shift."""
    out = list(spec["head"])
    out.append(spec["coord_hdr"])
    out.append(f"{len(loc_indices):6d}                                  number of locations")
    for idx in loc_indices:
        out.append(spec["xy_lines"][idx])
    out.extend(spec["mid_lines"])
    for k, idx in enumerate(loc_indices):
        tag, fac, rows = spec["blocks"][idx]
        if tag != "FACTOR":
            out.append(tag)
            continue
        out.append("FACTOR")
        sc = fac_scale_fn(k)
        fval = fac * sc
        out.append(f"{fval:18.8E}")
        for row in rows:
            if dir_shift:
                s = dir_shift % len(row)
                r2 = row[s:] + row[:s]
            else:
                r2 = row
            out.append(" ".join(f"{v:5d}" for v in r2))
    with open(out_path, "w", encoding="ascii") as f:
        f.write("\n".join(out) + "\n")


def variant_wind_ascii(src, dst, h):
    """Scale and rotate canairy_nest 29x19 wind ASCII deterministically for hour h (h=0 kept exact)."""
    if h == 0:
        shutil.copyfile(src, dst)
        return
    with open(src, encoding="ascii") as f:
        vals = [float(t) for t in f.read().split()]
    n = len(vals) // 2
    s = 0.78 + 0.03 * h
    th = math.radians((h - 6.5) * 4.5)
    c, sn = math.cos(th), math.sin(th)
    u = [s * (vals[i] * c - vals[n + i] * sn) for i in range(n)]
    v = [s * (vals[i] * sn + vals[n + i] * c) for i in range(n)]
    with open(dst, "w", encoding="ascii") as f:
        for arr in (u, v):
            for i in range(0, n, 10):
                f.write(" ".join(f"{x:.4f}" for x in arr[i:i + 10]) + "\n")


def make_boundspec_deck(wlev, wind_file, spc_files, with_dissurf):
    qty_kw = " ".join(q[0] for q in (QTY_8 if with_dissurf else QTY_7))
    return f"""$ operational Stage-21 Tenerife child deck (BOUNDSPEC SEGMENT IJ, {'with_dissurf' if with_dissurf else 'no_dissurf'})
PROJ 's21tnf' '0001'
SET NAUTICAL
SET LEVEL {wlev:.4f}
SET DEPMIN 0.05
MODE STATIONARY TWODIMENSIONAL
COORDINATES SPHERICAL CCM
$
CGRID REGULAR -16.82 27.99 0.0 0.16 0.11 314 245 CIRCLE 36 0.04 0.5 30
INPGRID BOTTOM REGULAR -16.82 27.99 0.0 314 245 0.000509554140127389 0.0004489795918367469 EXCEPTION -999.0
READINP BOTTOM 1.0 'nest.bot' 4 0 FREE
$
INPGRID WIND REGULAR -17.3 27.78 0.0 29 19 0.05 0.05
READINP WIND 1.0 '{wind_file}' 4 0 FREE
$
BOUNDSPEC SEGMENT IJ 0 0 314 0 VARIABLE FILE 0.0 '{spc_files[0]}' 1 0.08 '{spc_files[1]}' 1 0.161 '{spc_files[2]}' 1
BOUNDSPEC SEGMENT IJ 0 1 0 245 VARIABLE FILE 0.0 '{spc_files[3]}' 1 0.055 '{spc_files[4]}' 1 0.111 '{spc_files[5]}' 1
$
GEN3 WESTHUYSEN
BREAKING CONSTANT 1.0 0.73
FRICTION JONSWAP 0.067
OFF QUADRUPL
TRIADS
PROP BSBT
NUMERIC STOPC 0.02 0.02 0.02 98.0 STAT 50
$
BLOCK 'COMPGRID' NOHEAD 'stage21.mat' LAYOUT 3 {qty_kw}
COMPUTE
STOP
"""


def make_isurf0_deck(wlev, wind_file, spc_files):
    qty_kw = " ".join(q[0] for q in QTY_6)
    return f"""$ operational Stage-21 Tenerife child deck (OFF BREAKING / ISURF=0, no QB)
PROJ 's21nb' '0001'
SET NAUTICAL
SET LEVEL {wlev:.4f}
SET DEPMIN 0.05
MODE STATIONARY TWODIMENSIONAL
COORDINATES SPHERICAL CCM
$
CGRID REGULAR -16.82 27.99 0.0 0.16 0.11 314 245 CIRCLE 36 0.04 0.5 30
INPGRID BOTTOM REGULAR -16.82 27.99 0.0 314 245 0.000509554140127389 0.0004489795918367469 EXCEPTION -999.0
READINP BOTTOM 1.0 'nest.bot' 4 0 FREE
$
INPGRID WIND REGULAR -17.3 27.78 0.0 29 19 0.05 0.05
READINP WIND 1.0 '{wind_file}' 4 0 FREE
$
BOUNDSPEC SEGMENT IJ 0 0 314 0 VARIABLE FILE 0.0 '{spc_files[0]}' 1 0.08 '{spc_files[1]}' 1 0.161 '{spc_files[2]}' 1
BOUNDSPEC SEGMENT IJ 0 1 0 245 VARIABLE FILE 0.0 '{spc_files[3]}' 1 0.055 '{spc_files[4]}' 1 0.111 '{spc_files[5]}' 1
$
GEN3 WESTHUYSEN
OFF BREAKING
FRICTION JONSWAP 0.067
OFF QUADRUPL
TRIADS
PROP BSBT
NUMERIC STOPC 0.02 0.02 0.02 98.0 STAT 50
$
BLOCK 'COMPGRID' NOHEAD 'stage21.mat' LAYOUT 3 {qty_kw}
COMPUTE
STOP
"""


def make_uwind_deck(wlev, u10, dir_naut, spc_files):
    qty_kw = " ".join(q[0] for q in QTY_7)
    return f"""$ operational Stage-21 Tenerife child deck (uniform WIND u10 dir_naut, VARWI=0)
PROJ 's21uw' '0001'
SET NAUTICAL
SET LEVEL {wlev:.4f}
SET DEPMIN 0.05
MODE STATIONARY TWODIMENSIONAL
COORDINATES SPHERICAL CCM
$
CGRID REGULAR -16.82 27.99 0.0 0.16 0.11 314 245 CIRCLE 36 0.04 0.5 30
INPGRID BOTTOM REGULAR -16.82 27.99 0.0 314 245 0.000509554140127389 0.0004489795918367469 EXCEPTION -999.0
READINP BOTTOM 1.0 'nest.bot' 4 0 FREE
$
WIND {u10:.4f} {dir_naut:.4f}
$
BOUNDSPEC SEGMENT IJ 0 0 314 0 VARIABLE FILE 0.0 '{spc_files[0]}' 1 0.08 '{spc_files[1]}' 1 0.16 '{spc_files[2]}' 1
BOUNDSPEC SEGMENT IJ 0 1 0 245 VARIABLE FILE 0.0 '{spc_files[3]}' 1 0.055 '{spc_files[4]}' 1 0.110 '{spc_files[5]}' 1
$
GEN3 WESTHUYSEN
BREAKING CONSTANT 1.0 0.73
FRICTION JONSWAP 0.067
OFF QUADRUPL
TRIADS
PROP BSBT
NUMERIC STOPC 0.02 0.02 0.02 98.0 STAT 50
$
BLOCK 'COMPGRID' NOHEAD 'stage21.mat' LAYOUT 3 {qty_kw}
COMPUTE
STOP
"""


def make_canairy_deck(wlev, wind_file, nestbnd_file, two_computes=False):
    qty_kw = " ".join(q[0] for q in QTY_7)
    comp = "COMPUTE\nCOMPUTE" if two_computes else "COMPUTE"
    return f"""$ Canairy nest BOUNDNEST1 Stage-21 deck
PROJ 'tnf6n' '2006'
SET NAUTICAL
SET LEVEL {wlev:.4f}
SET DEPMIN 0.05
MODE STATIONARY TWODIMENSIONAL
COORDINATES SPHERICAL CCM
$
CGRID REGULAR -16.82 27.99 0.0 0.16 0.11 314 245 CIRCLE 36 0.04 0.5 30
INPGRID BOTTOM REGULAR -16.82 27.99 0.0 314 245 0.000509554140127389 0.0004489795918367469 EXCEPTION -999.0
READINP BOTTOM 1.0 'nest.bot' 4 0 FREE
$
INPGRID WIND REGULAR -17.3 27.78 0.0 29 19 0.05 0.05
READINP WIND 1.0 '{wind_file}' 4 0 FREE
$
BOUNDNEST1 NEST '{nestbnd_file}' CLOSED
$
GEN3 WESTHUYSEN
BREAKING CONSTANT 1.0 0.73
FRICTION JONSWAP 0.067
OFF QUADRUPL
TRIADS
PROP BSBT
NUMERIC STOPC 0.02 0.02 0.02 98.0 STAT 50
$
BLOCK 'COMPGRID' NOHEAD 'stage21.mat' LAYOUT 3 {qty_kw}
{comp}
STOP
"""


def run_parallel_cpu(jobs, cpus_list, timeout_s=600):
    """Run [(name, argv, cwd, env_extra)] pinned 1 CPU per job."""
    res, running, queue = {}, {}, list(jobs)
    free = list(cpus_list)
    while queue or running:
        while queue and free:
            name, argv, cwd, envx = queue.pop(0)
            cpu = free.pop(0)
            env = dict(os.environ, LC_ALL="C", **envx)
            cmd = ["nice", "-n", "19", "taskset", "-c", str(cpu)] + list(argv)
            log_p = os.path.join(cwd, f"_{name}.log")
            lf = open(log_p, "wb")
            p = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=lf, stderr=subprocess.STDOUT)
            running[name] = (p, cpu, time.monotonic(), lf, log_p)
        time.sleep(0.05)
        for name in list(running):
            p, cpu, t0, lf, log_p = running[name]
            rc = p.poll()
            if rc is None and time.monotonic() - t0 > timeout_s:
                p.kill()
                p.wait()
                rc = -9
            if rc is not None:
                lf.close()
                wall = time.monotonic() - t0
                running.pop(name)
                free.append(cpu)
                res[name] = (rc, wall, log_p)
    return res


# ---------------------------------------------------------------------------------------------------- swg-serve client
class ServeClient:
    def __init__(self, exe, allow_roots, backend="cuda", env_extra=None):
        cmd = [exe, "--backend", backend]
        for r in allow_roots:
            cmd.extend(["--allow-root", os.path.abspath(r)])
        env = dict(os.environ, LC_ALL="C")
        if env_extra:
            env.update(env_extra)
        self.proc = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, bufsize=1, env=env,
        )
        self.seq = 0

    def call(self, obj):
        self.seq += 1
        req = dict(obj, id=self.seq)
        self.proc.stdin.write(json.dumps(req, separators=(",", ":")) + "\n")
        self.proc.stdin.flush()
        ln = self.proc.stdout.readline()
        if not ln:
            err = self.proc.stderr.read()
            raise RuntimeError(f"swg-serve EOF (stderr={err[:300]})")
        return ev.loads_strict(ln)

    def must(self, obj):
        r = self.call(obj)
        if not r.get("ok"):
            raise RuntimeError(f"swg-serve op={obj.get('op')} failed: {r}")
        return r

    def close(self):
        rc = None
        if self.proc.poll() is None:
            try:
                self.call({"op": "shutdown"})
            except Exception:
                pass
            try:
                rc = self.proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                rc = self.proc.wait()
        else:
            rc = self.proc.returncode
        return rc


# ---------------------------------------------------------------------------------------------------- STAGE (CPU only)
def stage(a):
    cpus_str, cpus_list = env_cpus()
    kit = os.path.abspath(a.kit)
    build = os.path.abspath(a.build)
    serial_exe = os.path.abspath(a.serial_exe)
    swangpu_val = os.path.join(build, "val", "host", "swangpu")
    if not os.path.isfile(serial_exe):
        die(f"missing serial oracle: {serial_exe}")
    if not os.path.isfile(swangpu_val):
        die(f"missing validation hosted swangpu (target swangpu_val): {swangpu_val}")
    s_sha = ev.sha256_file(serial_exe)
    pin = pinned_sha()
    if s_sha != pin:
        die(f"serial oracle SHA mismatch: {s_sha} != pinned {pin}")

    data_root = os.environ.get("SWG_DATA")
    if not data_root:
        die("SWG_DATA unset")
    src_dir = os.path.join(data_root, "cases", "canairy_nest")
    bot_src = os.path.join(src_dir, "nest.bot")
    wind_src = os.path.join(src_dir, WIND_NAME)
    bnd_src = os.path.join(src_dir, NESTBND_NAME)
    for p in (bot_src, wind_src, bnd_src):
        if not os.path.isfile(p):
            die(f"missing canairy_nest asset: {p}")

    for d in ("assets", "caps", "winds", "spcs", "ref", "decks", "out", "work"):
        os.makedirs(os.path.join(kit, d), exist_ok=True)
    shutil.copyfile(bot_src, os.path.join(kit, "assets", "nest.bot"))

    print(f"[stage] parsing {bnd_src} ...")
    spec = parse_swan_spc(bnd_src)

    # 1. Generate 16 hourly winds (ASCII) and 16x6 BOUNDSPEC .spc files + 4 BOUNDNEST1 files
    for h in range(16):
        variant_wind_ascii(wind_src, os.path.join(kit, "winds", f"wind_h{h:02d}.dat"), h)
        # 6 individual 1-loc .spc files for hour h
        for k, loc_idx in enumerate(BOUNDSPEC_LOC_IDX):
            spc_out = os.path.join(kit, "spcs", f"h{h:02d}_{BOUNDSPEC_FILES[k]}")
            write_swan_spc(
                spec, [loc_idx], spc_out,
                fac_scale_fn=lambda _j, hh=h, kk=k: 0.75 + 0.035 * hh + 0.015 * kk,
                dir_shift=(h % 5),
            )
    for h in range(4):
        bnd_out = os.path.join(kit, "spcs", f"can4_h{h:02d}.spc")
        write_swan_spc(
            spec, list(range(len(spec["xy_lines"]))), bnd_out,
            fac_scale_fn=lambda _j, hh=h: 0.82 + 0.09 * hh,
            dir_shift=(h % 3),
        )
    # Reordered BOUNDNEST1 file (swapped locations 0 and 1) for B2 fail-closed location-order test
    reord_idx = list(range(len(spec["xy_lines"])))
    reord_idx[0], reord_idx[1] = reord_idx[1], reord_idx[0]
    write_swan_spc(
        spec, reord_idx, os.path.join(kit, "spcs", "can4_h00_reordered.spc"),
        fac_scale_fn=lambda _j: 0.82,
        dir_shift=0,
    )

    # 2. Build run directories for serial oracle AND capture-only base/wind extraction
    def prep_rundir(rdir, deck_txt, wind_h, spc_copy_map):
        if os.path.lexists(rdir):
            shutil.rmtree(rdir)
        os.makedirs(rdir, exist_ok=True)
        os.symlink(os.path.join(kit, "assets", "nest.bot"), os.path.join(rdir, "nest.bot"))
        wname = f"wind_h{wind_h:02d}.dat"
        os.symlink(os.path.join(kit, "winds", wname), os.path.join(rdir, wname))
        for dst_nm, src_p in spc_copy_map.items():
            os.symlink(src_p, os.path.join(rdir, dst_nm))
        with open(os.path.join(rdir, "INPUT"), "w", encoding="ascii") as f:
            f.write(deck_txt)

    serial_jobs = []
    cap_jobs = []

    # (a) boundspec_nodissurf: 16 hours
    for h in range(16):
        rdir = os.path.join(kit, "decks", f"bs_no_h{h:02d}")
        smap = {BOUNDSPEC_FILES[k]: os.path.join(kit, "spcs", f"h{h:02d}_{BOUNDSPEC_FILES[k]}") for k in range(6)}
        deck = make_boundspec_deck(WLEVS_16[h], f"wind_h{h:02d}.dat", BOUNDSPEC_FILES, with_dissurf=False)
        prep_rundir(rdir, deck, h, smap)
        ref_mat = os.path.join(kit, "ref", f"bs_no_h{h:02d}.mat")
        if not os.path.isfile(ref_mat):
            serial_jobs.append((f"ser_bs_no_h{h:02d}", [serial_exe], rdir, {}))
        # Capture hour 0 as persistent base capsule, and capture hours 1..15 transiently (STAT 1) to extract exact JWX2/JWY2
        w_mc = os.path.join(kit, "winds", f"wind_h{h:02d}_mcgrd.f32")
        w_gr = os.path.join(kit, "winds", f"wind_h{h:02d}_grid.f32")
        base_cap = os.path.join(kit, "caps", "bs_no_base.0001.swgc")
        if h == 0 and not os.path.isfile(base_cap):
            cap_jobs.append((f"cap_w_h{h:02d}", [swangpu_val], rdir,
                             {"SWG_ADMIT": "implemented", "SWG_BACKEND": "cpu",
                              "SWG_CAPSULE": os.path.join(kit, "caps", "bs_no_base"), "SWG_CAPSULE_MAX": "1"}))
        elif h > 0 and (not os.path.isfile(w_mc) or not os.path.isfile(w_gr)):
            wdir = os.path.join(kit, "work", f"wcap_h{h:02d}")
            prep_rundir(wdir, deck.replace("STAT 50", "STAT 1"), h, smap)
            cap_jobs.append((f"cap_w_h{h:02d}", [swangpu_val], wdir,
                             {"SWG_ADMIT": "implemented", "SWG_BACKEND": "cpu",
                              "SWG_CAPSULE": os.path.join(kit, "work", f"tmp_w_h{h:02d}"), "SWG_CAPSULE_MAX": "1"}))

    # (b) boundspec_dissurf: 8 hours (0..7)
    for h in range(8):
        rdir = os.path.join(kit, "decks", f"bs_ds_h{h:02d}")
        smap = {BOUNDSPEC_FILES[k]: os.path.join(kit, "spcs", f"h{h:02d}_{BOUNDSPEC_FILES[k]}") for k in range(6)}
        deck = make_boundspec_deck(WLEVS_16[h], f"wind_h{h:02d}.dat", BOUNDSPEC_FILES, with_dissurf=True)
        prep_rundir(rdir, deck, h, smap)
        ref_mat = os.path.join(kit, "ref", f"bs_ds_h{h:02d}.mat")
        if not os.path.isfile(ref_mat):
            serial_jobs.append((f"ser_bs_ds_h{h:02d}", [serial_exe], rdir, {}))
        if h == 0 and not os.path.isfile(os.path.join(kit, "caps", "bs_ds_base.0001.swgc")):
            cap_jobs.append(("cap_bs_ds", [swangpu_val], rdir,
                             {"SWG_ADMIT": "implemented", "SWG_BACKEND": "cpu",
                              "SWG_CAPSULE": os.path.join(kit, "caps", "bs_ds_base"), "SWG_CAPSULE_MAX": "1"}))

    # (c) canairy_nest BOUNDNEST1: 4 hours (0..3)
    for h in range(4):
        rdir = os.path.join(kit, "decks", f"can4_h{h:02d}")
        bname = f"can4_h{h:02d}.spc"
        smap = {bname: os.path.join(kit, "spcs", bname)}
        deck = make_canairy_deck(WLEVS_CAN4[h], f"wind_h{h:02d}.dat", bname, two_computes=False)
        prep_rundir(rdir, deck, h, smap)
        ref_mat = os.path.join(kit, "ref", f"can4_h{h:02d}.mat")
        if not os.path.isfile(ref_mat):
            serial_jobs.append((f"ser_can4_h{h:02d}", [serial_exe], rdir, {}))
        if h == 0 and not os.path.isfile(os.path.join(kit, "caps", "can4_base.0001.swgc")):
            cap_jobs.append(("cap_can4", [swangpu_val], rdir,
                             {"SWG_ADMIT": "implemented", "SWG_BACKEND": "cpu",
                              "SWG_CAPSULE": os.path.join(kit, "caps", "can4_base"), "SWG_CAPSULE_MAX": "1"}))

    # (d) gpu-implemented-only ICOND=4 capsule (2nd COMPUTE of stationary deck -> init.icond=4, gpu-implemented only;
    #     use STAT 2 so iteration 2 of COMPUTE #1 restores IWIND=5 after SWAN's iter-1 cold-start IWIND=2 override!)
    ic4_dir = os.path.join(kit, "decks", "impl_icond4")
    prep_rundir(ic4_dir, make_canairy_deck(0.0, "wind_h00.dat", "can4_h00.spc", two_computes=True).replace("STAT 50", "STAT 2"), 0,
                {"can4_h00.spc": os.path.join(kit, "spcs", "can4_h00.spc")})
    if not os.path.isfile(os.path.join(kit, "caps", "impl_icond4.0002.swgc")):
        cap_jobs.append(("cap_icond4", [swangpu_val], ic4_dir,
                         {"SWG_ADMIT": "implemented", "SWG_BACKEND": "cpu",
                          "SWG_CAPSULE": os.path.join(kit, "caps", "impl_icond4"), "SWG_CAPSULE_MAX": "2"}))

    # (e) A1: OFF BREAKING (ISURF=0) Tenerife deck (must omit QB by default and refuse explicit QB)
    is0_dir = os.path.join(kit, "decks", "bs_isurf0")
    smap0 = {BOUNDSPEC_FILES[k]: os.path.join(kit, "spcs", f"h00_{BOUNDSPEC_FILES[k]}") for k in range(6)}
    prep_rundir(is0_dir, make_isurf0_deck(WLEVS_16[0], "wind_h00.dat", BOUNDSPEC_FILES), 0, smap0)
    if not os.path.isfile(os.path.join(kit, "ref", "bs_isurf0.mat")):
        serial_jobs.append(("ser_bs_isurf0", [serial_exe], is0_dir, {}))
    if not os.path.isfile(os.path.join(kit, "caps", "bs_isurf0.0001.swgc")):
        cap_jobs.append(("cap_isurf0", [swangpu_val], is0_dir,
                         {"SWG_ADMIT": "implemented", "SWG_BACKEND": "cpu",
                          "SWG_CAPSULE": os.path.join(kit, "caps", "bs_isurf0"), "SWG_CAPSULE_MAX": "1"}))

    # (f) B3: Uniform wind (VARWI=0) 2-hour Tenerife deck (WIND 10 270 at -0.85; WIND 13 250 at -0.45) + action_bin
    uwind_specs = [
        (0, WLEVS_16[0], 10.0, 270.0, 0.0),
        (1, WLEVS_16[1], 13.0, 250.0, float(struct.unpack("<f", struct.pack("<f", (20.0 * 3.1415927) / 180.0))[0])),
    ]
    for h, wl, u10, dnaut, _wdic in uwind_specs:
        rdir = os.path.join(kit, "decks", f"uwind_h{h:02d}")
        smap = {BOUNDSPEC_FILES[k]: os.path.join(kit, "spcs", f"h{h:02d}_{BOUNDSPEC_FILES[k]}") for k in range(6)}
        deck = make_uwind_deck(wl, u10, dnaut, BOUNDSPEC_FILES)
        prep_rundir(rdir, deck, h, smap)
        if not os.path.isfile(os.path.join(kit, "ref", f"uwind_h{h:02d}.mat")):
            serial_jobs.append((f"ser_uwind_h{h:02d}", [serial_exe], rdir, {}))
        if h == 0 and not os.path.isfile(os.path.join(kit, "caps", "uwind_base.0001.swgc")):
            cap_jobs.append(("cap_uwind_base", [swangpu_val], rdir,
                             {"SWG_ADMIT": "implemented", "SWG_BACKEND": "cpu",
                              "SWG_CAPSULE": os.path.join(kit, "caps", "uwind_base"), "SWG_CAPSULE_MAX": "1"}))
        elif h == 1 and not os.path.isfile(os.path.join(kit, "spcs", "uwind_h01_action.f32")):
            wdir = os.path.join(kit, "work", "uwind_act_h01")
            prep_rundir(wdir, deck.replace("STAT 50", "STAT 1"), h, smap)
            cap_jobs.append(("cap_uwind_act1", [swangpu_val], wdir,
                             {"SWG_ADMIT": "implemented", "SWG_BACKEND": "cpu",
                              "SWG_CAPSULE": os.path.join(kit, "work", "tmp_uwind_act1"), "SWG_CAPSULE_MAX": "1"}))

    # (g) #27 dynamic wet_mask: masked bottoms, masks (.u8), serial refs, CPU CLI refs, CUDA CLI run dirs
    os.makedirs(os.path.join(kit, "masks"), exist_ok=True)
    bot_tok = open(os.path.join(kit, "assets", "nest.bot")).read().split()
    if len(bot_tok) != DYN_MXC * DYN_MYC:
        die(f"nest.bot has {len(bot_tok)} values, expected {DYN_MXC * DYN_MYC}")
    bot_vals = [float(x) for x in bot_tok]
    dyn_masks = {}
    for key in DYN_MASK_CUTS:
        mb = dyn_mask_bytes(bot_vals, key)
        mp = os.path.join(kit, "masks", f"{key}.u8")
        with open(mp, "wb") as f:
            f.write(mb)
        bp = os.path.join(kit, "masks", f"{key}.bot")
        with open(bp, "w", encoding="ascii") as f:
            for iy in range(DYN_MYC):
                row = bot_tok[iy * DYN_MXC:(iy + 1) * DYN_MXC]
                f.write(" ".join(t if mb[iy * DYN_MXC + ix] else "-999.0" for ix, t in enumerate(row)) + "\n")
        mbytes, mcrc = crc32_file(mp)
        dyn_masks[key] = {"path": mp, "bytes": mbytes, "crc32": mcrc, "bot": bp, "ones": sum(mb)}
    for h, key in DYN_HOURS:
        if key is None:
            continue
        smap = {BOUNDSPEC_FILES[k]: os.path.join(kit, "spcs", f"h{h:02d}_{BOUNDSPEC_FILES[k]}") for k in range(6)}
        deck = make_boundspec_deck(WLEVS_16[h], f"wind_h{h:02d}.dat", BOUNDSPEC_FILES, with_dissurf=False)
        for pre in ("dyn", "dync", "dyng"):
            rdir = os.path.join(kit, "decks", f"{pre}_h{h:02d}")
            prep_rundir(rdir, deck, h, smap)
            os.unlink(os.path.join(rdir, "nest.bot"))
            os.symlink(dyn_masks[key]["bot"], os.path.join(rdir, "nest.bot"))
        if not os.path.isfile(os.path.join(kit, "ref", f"dyn_h{h:02d}.mat")):
            serial_jobs.append((f"ser_dyn_h{h:02d}", [serial_exe], os.path.join(kit, "decks", f"dyn_h{h:02d}"), {}))
        if not os.path.isfile(os.path.join(kit, "ref", f"dync_h{h:02d}.mat")):
            cap_jobs.append((f"clicpu_dyn_h{h:02d}", [swangpu_val], os.path.join(kit, "decks", f"dync_h{h:02d}"),
                             {"SWG_ADMIT": "implemented", "SWG_BACKEND": "cpu"}))

    # (h) Cartesian 1:1 wet_mask-only proof: unmasked base capsule (h00) + serial refs of the masked hours
    cart_spcs = {}
    for h in sorted({0} | {hh for hh, _k in CART_HOURS}):
        lst = []
        for k in range(6):
            dst = os.path.join(kit, "spcs", f"cart_h{h:02d}_{BOUNDSPEC_FILES[k]}")
            cart_spc(os.path.join(kit, "spcs", f"h{h:02d}_{BOUNDSPEC_FILES[k]}"), dst)
            lst.append(dst)
        cart_spcs[h] = lst
    cdir = os.path.join(kit, "decks", "dcart_base")
    prep_rundir(cdir, make_cart_deck(WLEVS_16[0]), 0, {BOUNDSPEC_FILES[k]: cart_spcs[0][k] for k in range(6)})
    if not os.path.isfile(os.path.join(kit, "caps", "dcart_base.0001.swgc")):
        cap_jobs.append(("cap_dcart_base", [swangpu_val], cdir,
                         {"SWG_ADMIT": "implemented", "SWG_BACKEND": "cpu",
                          "SWG_CAPSULE": os.path.join(kit, "caps", "dcart_base"), "SWG_CAPSULE_MAX": "1"}))
    for h, key in CART_HOURS:
        rdir = os.path.join(kit, "decks", f"dcart_h{h:02d}")
        prep_rundir(rdir, make_cart_deck(WLEVS_16[h]), h, {BOUNDSPEC_FILES[k]: cart_spcs[h][k] for k in range(6)})
        os.unlink(os.path.join(rdir, "nest.bot"))
        os.symlink(dyn_masks[key]["bot"], os.path.join(rdir, "nest.bot"))
        if not os.path.isfile(os.path.join(kit, "ref", f"dcart_h{h:02d}.mat")):
            serial_jobs.append((f"ser_dcart_h{h:02d}", [serial_exe], rdir, {}))

    # Run capture jobs on CPU first (val/host/swangpu with SWG_BACKEND=cpu & SWG_CAPSULE)
    if cap_jobs:
        print(f"[stage] running {len(cap_jobs)} capsule capture jobs on CPUs {cpus_str} ...")
        cres = run_parallel_cpu(cap_jobs, cpus_list, timeout_s=900)
        for nm, (rc, _w, log_p) in cres.items():
            if rc != 0:
                txt = open(log_p, errors="replace").read()[-400:]
                die(f"capture job {nm} failed rc={rc}: {txt}")
            if nm.startswith("clicpu_dyn_h"):
                tag = nm[len("clicpu_"):].replace("dyn_", "dync_")
                src_mat = os.path.join(kit, "decks", tag, "stage21.mat")
                if not os.path.isfile(src_mat):
                    die(f"CPU CLI job {nm} produced no stage21.mat")
                shutil.move(src_mat, os.path.join(kit, "ref", f"{tag}.mat"))
                shutil.copyfile(os.path.join(kit, "decks", tag, "PRINT"), os.path.join(kit, "ref", f"{tag}.PRINT"))

    # Extract binary F32 wind files ([2][MCGRD] and [2][MYC][MXC]) and immediately unlink transient capsules
    grid_meta = None
    for h in range(16):
        w_mc = os.path.join(kit, "winds", f"wind_h{h:02d}_mcgrd.f32")
        w_gr = os.path.join(kit, "winds", f"wind_h{h:02d}_grid.f32")
        if not (os.path.isfile(w_mc) and os.path.isfile(w_gr)):
            cpath = os.path.join(kit, "caps", "bs_no_base.0001.swgc") if h == 0 else os.path.join(kit, "work", f"tmp_w_h{h:02d}.0001.swgc")
            grid_meta = extract_wind_binaries(cpath, w_mc, w_gr)
            if h > 0 and os.path.isfile(cpath):
                os.remove(cpath)
        else:
            if grid_meta is None:
                cpath = os.path.join(kit, "caps", "bs_no_base.0001.swgc")
                ent = read_swgc_entries(cpath, ["MCGRD", "MXC", "MYC"])
                grid_meta = {
                    "mcgrd": struct.unpack("<i", ent["MCGRD"][2])[0],
                    "mxc": struct.unpack("<i", ent["MXC"][2])[0],
                    "myc": struct.unpack("<i", ent["MYC"][2])[0],
                }

    # Extract verbatim action_bin for uwind_h01 and unlink transient capture
    act_p = os.path.join(kit, "spcs", "uwind_h01_action.f32")
    if not os.path.isfile(act_p):
        tcap = os.path.join(kit, "work", "tmp_uwind_act1.0001.swgc")
        act_b, act_crc = extract_action_bin(tcap, act_p)
        if os.path.isfile(tcap):
            os.remove(tcap)
    else:
        act_b, act_crc = crc32_file(act_p)

    # Build .swnb binary for can4_h01 using swg-serve CPU ingest + handoff
    swnb_p = os.path.join(kit, "spcs", "can4_h01.swnb")
    if not os.path.isfile(swnb_p):
        serve_exe = os.path.join(build, "swg-serve")
        sc = ServeClient(serve_exe, [kit], backend="cpu")
        try:
            r_in = sc.must({"op": "ingest", "name": "c1", "ascii": {"path": os.path.join(kit, "spcs", "can4_h01.spc")}})
            sc.must({"op": "handoff", "token": r_in["token"], "write_binary": swnb_p})
        finally:
            sc.close()

    # Run pinned serial SWAN 41.51 reference jobs in parallel on SWG_CPUS
    if serial_jobs:
        print(f"[stage] running {len(serial_jobs)} serial SWAN 41.51 (bbd80445) ref jobs on CPUs {cpus_str} ...")
        sres = run_parallel_cpu(serial_jobs, cpus_list, timeout_s=600)
        for nm, (rc, wall, log_p) in sorted(sres.items()):
            if rc != 0:
                txt = open(log_p, errors="replace").read()[-400:]
                die(f"serial job {nm} failed rc={rc}: {txt}")
            # Move stage21.mat into ref/
            if nm.startswith("ser_bs_no_h"):
                tag = nm[4:]
            elif nm.startswith("ser_bs_ds_h"):
                tag = nm[4:]
            else:
                tag = nm[4:]
            src_mat = os.path.join(kit, "decks", tag, "stage21.mat")
            if not os.path.isfile(src_mat):
                die(f"serial job {nm} produced no stage21.mat")
            shutil.move(src_mat, os.path.join(kit, "ref", f"{tag}.mat"))
            if tag.startswith("dyn_h") or tag.startswith("dcart_h"):
                shutil.copyfile(os.path.join(kit, "decks", tag, "PRINT"), os.path.join(kit, "ref", f"{tag}.PRINT"))
        print(f"[stage] all {len(serial_jobs)} serial reference jobs complete.")

    dyn_info = {"masks": dyn_masks, "hours": []}
    for h, key in DYN_HOURS:
        ent = {"hour": h, "mask": key, "wlev": WLEVS_16[h]}
        if key is not None:
            ent["serial_removed_rc"] = print_removed_rc(os.path.join(kit, "ref", f"dyn_h{h:02d}.PRINT"))
            ent["clicpu_removed_rc"] = print_removed_rc(os.path.join(kit, "ref", f"dync_h{h:02d}.PRINT"))
        dyn_info["hours"].append(ent)
    dyn_info["cart"] = {"u10": 10.0, "wdic": 0.0, "hours": []}
    for h, key in CART_HOURS:
        sp = []
        for p_ in cart_spcs[h]:
            b_, c_ = crc32_file(p_)
            sp.append({"path": p_, "bytes": b_, "crc32": c_})
        dyn_info["cart"]["hours"].append({
            "hour": h, "mask": key, "wlev": WLEVS_16[h], "spcs": sp,
            "serial_removed_rc": print_removed_rc(os.path.join(kit, "ref", f"dcart_h{h:02d}.PRINT"))})

    # Record kit manifest with CRCs & hashes
    winds_meta = []
    for h in range(16):
        mb, mc = crc32_file(os.path.join(kit, "winds", f"wind_h{h:02d}_mcgrd.f32"))
        gb, gc = crc32_file(os.path.join(kit, "winds", f"wind_h{h:02d}_grid.f32"))
        spcs_h = []
        for k in range(6):
            sp = os.path.join(kit, "spcs", f"h{h:02d}_{BOUNDSPEC_FILES[k]}")
            sb, scrc = crc32_file(sp)
            spcs_h.append({"path": sp, "bytes": sb, "crc32": scrc})
        winds_meta.append({
            "hour": h,
            "wlev": WLEVS_16[h],
            "mcgrd": {"path": os.path.join(kit, "winds", f"wind_h{h:02d}_mcgrd.f32"), "bytes": mb, "crc32": mc},
            "grid": {"path": os.path.join(kit, "winds", f"wind_h{h:02d}_grid.f32"), "bytes": gb, "crc32": gc},
            "spcs": spcs_h,
        })
    swnb_b, swnb_crc = crc32_file(swnb_p)
    info = {
        "serial_exe": serial_exe,
        "serial_exe_sha256": s_sha,
        "grid": grid_meta,
        "wlevs_16": WLEVS_16,
        "wlevs_can4": WLEVS_CAN4,
        "hours_16": winds_meta,
        "can4_swnb": {"path": swnb_p, "bytes": swnb_b, "crc32": swnb_crc},
        "uwind_action_h01": {"path": act_p, "bytes": act_b, "crc32": act_crc},
        "dyn": dyn_info,
        "uwind_hours": [
            {"hour": h, "wlev": wl, "u10": u10, "dir_naut": dnaut, "wdic": wdic}
            for (h, wl, u10, dnaut, wdic) in uwind_specs
        ],
    }
    ev.atomic_dump_json(info, os.path.join(kit, "kit.json"))
    print(f"[stage] kit ready at {kit}")
    return 0


# ---------------------------------------------------------------------------------------------------- DRIVE (GPU)
def drive(a):
    kit = os.path.abspath(a.kit)
    build = os.path.abspath(a.build)
    info = ev.load_strict(os.path.join(kit, "kit.json"))
    serve_rel = os.path.join(build, "swg-serve")
    serve_prod = os.path.join(build, "swg-serve_prod")
    serve_val = os.path.join(build, "swg-serve_val")
    swangpu_exe = os.path.join(build, "host", "swangpu")
    for p in (serve_rel, serve_prod, serve_val, swangpu_exe):
        if not os.path.isfile(p):
            die(f"missing binary: {p}")

    out_dir = os.path.join(kit, "out")
    if os.path.isdir(out_dir):
        shutil.rmtree(out_dir)
    os.makedirs(out_dir, exist_ok=True)

    hours16 = info["hours_16"]

    def mk_hour_req(h, out_path, wind_fmt="mcgrd", include_crcs=True):
        hm = hours16[h]
        wm = hm[wind_fmt]
        bnd = {"spc_paths": [x["path"] for x in hm["spcs"]]}
        if include_crcs:
            bnd["crc32s"] = [x["crc32"] for x in hm["spcs"]]
        return {
            "label": f"h{h:02d}",
            "wlev": hm["wlev"],
            "wind": {"format": wind_fmt, "path": wm["path"], "bytes": wm["bytes"], "crc32": wm["crc32"]},
            "bnd": bnd,
            "output": out_path,
        }

    res = {"ok": True, "serve_rel": serve_rel}

    # Create allow-root symlink alias (Nit #2 canonical duplicate-output test) and clean up in finally
    kit_alias = kit + "_alias_link"
    if os.path.lexists(kit_alias):
        os.unlink(kit_alias)
    os.symlink(kit, kit_alias)
    p3_ro = os.path.join(out_dir, "refusals", "p3_ro")
    p3_w = os.path.join(out_dir, "refusals", "p3_w")

    # --- 1. Release swg-serve main Stage-21 suite (B=1, B=8 no_dissurf, B=8 with_dissurf, B=16 grouped/streams/ungrouped,
    #        canairy_nest B=4, A1 ISURF=0, B3 uniform-wind + action_bin, A2/B2/Nit#2 atomicity/refusals, unload) ---
    srv = ServeClient(serve_rel, [kit, kit_alias], backend="cuda")
    try:
        res["hello_initial"] = srv.must({"op": "hello"})
        res["stats_initial"] = srv.must({"op": "stats"})

        # Load boundspec_nodissurf (streams=4, max_tile=4)
        res["load_bs_no_s4"] = srv.must({
            "op": "load_stage21",
            "name": "bs_no_s4",
            "capsule": os.path.join(kit, "caps", "bs_no_base.0001.swgc"),
            "streams": 4,
            "max_tile": 4,
        })
        res["stats_after_load_s4"] = srv.must({"op": "stats"})

        # (a) B=1 single hour
        b1_out = os.path.join(out_dir, "b1_h00.mat")
        res["run_b1"] = srv.must({
            "op": "run_stage21",
            "name": "bs_no_s4",
            "hours": [mk_hour_req(0, b1_out, "mcgrd")],
            "job": "b1",
        })
        res["stats_after_b1"] = srv.must({"op": "stats"})

        # (b) B=8 all-distinct WLEV/wind/spc (hours 0..3 mcgrd, hours 4..7 grid)
        b8_hrs = [
            mk_hour_req(h, os.path.join(out_dir, f"b8_no_h{h:02d}.mat"), "mcgrd" if h < 4 else "grid")
            for h in range(8)
        ]
        res["run_b8_no"] = srv.must({
            "op": "run_stage21",
            "name": "bs_no_s4",
            "hours": b8_hrs,
            "group_by_wlev": True,
            "job": "b8_no",
        })
        res["stats_after_b8_no"] = srv.must({"op": "stats"})

        # (c) B=16 grouped shared+distinct WLEV (streams=4, max_tile=4): warmup + timed [M]
        b16_warm_hrs = [mk_hour_req(h, os.path.join(out_dir, f"b16_warm_h{h:02d}.mat"), "mcgrd") for h in range(16)]
        t0 = time.monotonic()
        res["run_b16_s4_warm"] = srv.must({
            "op": "run_stage21",
            "name": "bs_no_s4",
            "hours": b16_warm_hrs,
            "group_by_wlev": True,
            "job": "b16_s4_warm",
        })
        res["b16_s4_warm_wall_s"] = time.monotonic() - t0

        b16_timed_hrs = [mk_hour_req(h, os.path.join(out_dir, f"b16_s4_h{h:02d}.mat"), "mcgrd") for h in range(16)]
        t0 = time.monotonic()
        res["run_b16_s4_timed"] = srv.must({
            "op": "run_stage21",
            "name": "bs_no_s4",
            "hours": b16_timed_hrs,
            "group_by_wlev": True,
            "job": "b16_s4_timed",
        })
        res["b16_s4_timed_wall_s"] = time.monotonic() - t0
        res["stats_after_b16_s4"] = srv.must({"op": "stats"})

        # (d) Live-basin refusal & atomicity tests on bs_no_s4 (must write ZERO files & leave basin healthy!)
        ref_dir = os.path.join(out_dir, "refusals")
        os.makedirs(ref_dir, exist_ok=True)
        outside_p = "/tmp/swg_s21_outside_forbidden.mat"
        if os.path.lexists(outside_p):
            os.remove(outside_p)
        sym_wind = os.path.join(ref_dir, "sym_wind.f32")
        os.symlink(hours16[0]["mcgrd"]["path"], sym_wind)
        sym_out = os.path.join(ref_dir, "sym_out.mat")
        os.symlink("/tmp/swg_s21_sym_target.mat", sym_out)
        # NaN wind file
        nan_wind_p = os.path.join(ref_dir, "nan_wind.f32")
        with open(hours16[0]["mcgrd"]["path"], "rb") as f:
            wb = bytearray(f.read())
        struct.pack_into("<f", wb, 40, float("nan"))
        with open(nan_wind_p, "wb") as f:
            f.write(wb)
        nan_b, nan_crc = crc32_file(nan_wind_p)

        refusals = {}

        def expect_refuse(tag, req):
            r = srv.call(req)
            refusals[tag] = {"ok": r.get("ok"), "error": r.get("error", ""), "failure": r.get("failure"),
                             "outputs_written": r.get("outputs_written")}

        expect_refuse("unknown_key_load", {"op": "load_stage21", "name": "x", "capsule": os.path.join(kit, "caps", "bs_no_base.0001.swgc"), "bogus": 1})
        expect_refuse("unknown_key_run", {"op": "run_stage21", "name": "bs_no_s4", "hours": [mk_hour_req(0, os.path.join(ref_dir, "u1.mat"))], "bogus": 1})
        expect_refuse("unknown_key_hour", {"op": "run_stage21", "name": "bs_no_s4", "hours": [dict(mk_hour_req(0, os.path.join(ref_dir, "u2.mat")), extra_k=1)]})
        expect_refuse("unknown_key_unload", {"op": "unload_stage21", "name": "bs_no_s4", "bogus": True})
        expect_refuse("outside_allow_root_out", {"op": "run_stage21", "name": "bs_no_s4", "hours": [mk_hour_req(0, outside_p)]})
        expect_refuse("outside_allow_root_cap", {"op": "load_stage21", "name": "out_cap", "capsule": "/etc/hosts"})
        h_sym_in = mk_hour_req(0, os.path.join(ref_dir, "sym1.mat"))
        h_sym_in["wind"]["path"] = sym_wind
        expect_refuse("symlink_wind", {"op": "run_stage21", "name": "bs_no_s4", "hours": [h_sym_in]})
        expect_refuse("symlink_out", {"op": "run_stage21", "name": "bs_no_s4", "hours": [mk_hour_req(0, sym_out)]})
        h_bad_crc = mk_hour_req(0, os.path.join(ref_dir, "crc1.mat"))
        h_bad_crc["wind"]["crc32"] = "00000000" if h_bad_crc["wind"]["crc32"] != "00000000" else "ffffffff"
        expect_refuse("bad_wind_crc", {"op": "run_stage21", "name": "bs_no_s4", "hours": [h_bad_crc]})
        h_bad_spc_crc = mk_hour_req(0, os.path.join(ref_dir, "crc2.mat"))
        h_bad_spc_crc["bnd"]["crc32s"][0] = "deadbeef" if h_bad_spc_crc["bnd"]["crc32s"][0] != "deadbeef" else "cafebabe"
        expect_refuse("bad_spc_crc", {"op": "run_stage21", "name": "bs_no_s4", "hours": [h_bad_spc_crc]})
        h_bad_sz = mk_hour_req(0, os.path.join(ref_dir, "sz1.mat"))
        h_bad_sz["wind"]["bytes"] -= 4
        expect_refuse("bad_wind_size", {"op": "run_stage21", "name": "bs_no_s4", "hours": [h_bad_sz]})
        h_inf_wlev = mk_hour_req(0, os.path.join(ref_dir, "wlev1.mat"))
        h_inf_wlev["wlev"] = 1e40
        expect_refuse("overflow_wlev", {"op": "run_stage21", "name": "bs_no_s4", "hours": [h_inf_wlev]})
        h_nan_wind = mk_hour_req(0, os.path.join(ref_dir, "nan1.mat"))
        h_nan_wind["wind"] = {"format": "mcgrd", "path": nan_wind_p, "bytes": nan_b, "crc32": nan_crc}
        expect_refuse("nan_wind", {"op": "run_stage21", "name": "bs_no_s4", "hours": [h_nan_wind]})
        h_few_spc = mk_hour_req(0, os.path.join(ref_dir, "spc1.mat"), include_crcs=False)
        h_few_spc["bnd"]["spc_paths"] = h_few_spc["bnd"]["spc_paths"][:-1]
        expect_refuse("mismatched_n_spc_few", {"op": "run_stage21", "name": "bs_no_s4", "hours": [h_few_spc]})
        h_many_spc = mk_hour_req(0, os.path.join(ref_dir, "spc2.mat"), include_crcs=False)
        h_many_spc["bnd"]["spc_paths"] = h_many_spc["bnd"]["spc_paths"] + [h_many_spc["bnd"]["spc_paths"][0]]
        expect_refuse("mismatched_n_spc_many", {"op": "run_stage21", "name": "bs_no_s4", "hours": [h_many_spc]})
        # Two-hour batch where hour 0 is valid and hour 1 is bad -> atomicity: ZERO output files written (not even hour 0!)
        h_ok0 = mk_hour_req(0, os.path.join(ref_dir, "atomic_h0.mat"))
        h_bad1 = mk_hour_req(1, os.path.join(ref_dir, "atomic_h1.mat"))
        h_bad1["wind"]["crc32"] = "00000000" if h_bad1["wind"]["crc32"] != "00000000" else "ffffffff"
        expect_refuse("atomic_multi_hour_partial_fail", {"op": "run_stage21", "name": "bs_no_s4", "hours": [h_ok0, h_bad1]})
        expect_refuse("dissurf_on_nodissurf_cap", {
            "op": "load_stage21", "name": "bad_ds",
            "capsule": os.path.join(kit, "caps", "bs_no_base.0001.swgc"),
            "streams": 1, "max_tile": 1, "roi": {"qty": ["DEP", "HS", "DISSURF"]},
        })
        # Duplicate output path inside one batch -> refused before Phase 2
        dup_out = os.path.join(ref_dir, "dup_same.mat")
        expect_refuse("duplicate_output_path", {
            "op": "run_stage21", "name": "bs_no_s4",
            "hours": [mk_hour_req(0, dup_out), mk_hour_req(1, dup_out)],
        })
        # Nit #2: Canonical duplicate output path across two distinct allow-root symlink spellings -> refused!
        expect_refuse("duplicate_output_alias", {
            "op": "run_stage21", "name": "bs_no_s4",
            "hours": [
                mk_hour_req(0, os.path.join(ref_dir, "alias_dup.mat")),
                mk_hour_req(1, os.path.join(kit_alias, "out", "refusals", "alias_dup.mat")),
            ],
        })
        # B2: Reordered BOUNDSPEC spc_paths (swapped files 0 & 1 vs pinned basin coordinates) -> refused!
        h_reord_bs = mk_hour_req(0, os.path.join(ref_dir, "reord_bs.mat"), include_crcs=False)
        h_reord_bs["bnd"]["spc_paths"] = [h_reord_bs["bnd"]["spc_paths"][1], h_reord_bs["bnd"]["spc_paths"][0]] + h_reord_bs["bnd"]["spc_paths"][2:]
        expect_refuse("reordered_boundspec_spc", {
            "op": "run_stage21", "name": "bs_no_s4", "hours": [h_reord_bs],
        })
        # A1: Explicit QB requested on OFF BREAKING (ISURF == 0) base capsule -> refused!
        expect_refuse("isurf0_explicit_qb", {
            "op": "load_stage21", "name": "bad_isurf0_qb",
            "capsule": os.path.join(kit, "caps", "bs_isurf0.0001.swgc"),
            "streams": 1, "max_tile": 1, "roi": {"qty": ["DEP", "HS", "QB"]},
        })
        # A2: Phase-3 late-write failure (hour 0 writable dir, hour 1 chmod 0555 read-only dir) ->
        #     two-phase publication MUST write ZERO published files and ZERO .swgtmp.* files!
        os.makedirs(p3_w, exist_ok=True)
        os.makedirs(p3_ro, exist_ok=True)
        os.chmod(p3_ro, 0o555)
        try:
            expect_refuse("phase3_readonly_dir", {
                "op": "run_stage21", "name": "bs_no_s4",
                "hours": [
                    mk_hour_req(0, os.path.join(p3_w, "p3_h0.mat")),
                    mk_hour_req(1, os.path.join(p3_ro, "p3_h1.mat")),
                ],
            })
            res["phase3_p3_w_entries"] = sorted(os.listdir(p3_w))
            res["phase3_p3_ro_entries"] = sorted(os.listdir(p3_ro))
        finally:
            os.chmod(p3_ro, 0o755)
        # Authentic Phase-2 GPU runtime fail-closed refusal: hour 0 valid + hour 1 finite extreme wind (1e38f)
        # passes Phase-1 validation & CRC32, overflows to non-finite state inside Phase-2 GPU solve -> fail closed, 0 files written!
        ovf_wind_p = os.path.join(ref_dir, "ovf_wind.f32")
        with open(hours16[0]["mcgrd"]["path"], "rb") as f:
            ovf_wb = bytearray(f.read())
        n_f32 = len(ovf_wb) // 4
        struct.pack_into(f"<{n_f32}f", ovf_wb, 0, *([1e38] * n_f32))
        with open(ovf_wind_p, "wb") as f:
            f.write(ovf_wb)
        ovf_b, ovf_crc = crc32_file(ovf_wind_p)
        h_ovf = mk_hour_req(1, os.path.join(ref_dir, "phase2_fail_h1.mat"))
        h_ovf["wind"] = {"format": "mcgrd", "path": ovf_wind_p, "bytes": ovf_b, "crc32": ovf_crc}
        expect_refuse("phase2_nonfinite_runtime", {
            "op": "run_stage21", "name": "bs_no_s4",
            "hours": [mk_hour_req(0, os.path.join(ref_dir, "phase2_ok_h0.mat")), h_ovf],
        })
        # R2 A1: the SAME two hours inside ONE tile (identical wlev, no mask, group_by_wlev, max_tile=4 -> T=2):
        # failure must pinpoint ONLY the non-finite hour (hour_indices [1]), never the whole tile [0, 1].
        h_ovf_t = mk_hour_req(0, os.path.join(ref_dir, "phase2_tile_h1.mat"))
        h_ovf_t["label"] = "bad_nf_h1"
        h_ovf_t["wind"] = {"format": "mcgrd", "path": ovf_wind_p, "bytes": ovf_b, "crc32": ovf_crc}
        expect_refuse("phase2_nonfinite_same_tile", {
            "op": "run_stage21", "name": "bs_no_s4", "group_by_wlev": True,
            "hours": [mk_hour_req(0, os.path.join(ref_dir, "phase2_tile_h0.mat")), h_ovf_t],
        })

        # Verify ZERO .mat or .swgtmp.* files were created inside ref_dir, p3_w, p3_ro, or outside_p
        leaked_mats = [
            f for f in os.listdir(ref_dir)
            if (f.endswith(".mat") or ".swgtmp." in f) and not os.path.islink(os.path.join(ref_dir, f))
        ]
        leaked_mats.extend(f"p3_w/{f}" for f in res.get("phase3_p3_w_entries", []))
        leaked_mats.extend(f"p3_ro/{f}" for f in res.get("phase3_p3_ro_entries", []))
        if os.path.exists(outside_p):
            leaked_mats.append(outside_p)
        res["refusal_leaked_mats"] = leaked_mats
        res["stats_after_refusals"] = srv.must({"op": "stats"})

        # Verify live basin STILL solves cleanly right after all refusals!
        post_ref_out = os.path.join(out_dir, "post_refusal_h00.mat")
        res["run_post_refusal"] = srv.must({
            "op": "run_stage21", "name": "bs_no_s4", "hours": [mk_hour_req(0, post_ref_out)], "job": "post_refusal",
        })
        res["stats_after_post_refusal"] = srv.must({"op": "stats"})

        # Unload bs_no_s4 and check VRAM + device_bytes freed!
        res["hello_before_unload"] = srv.must({"op": "hello"})
        res["unload_bs_no_s4"] = srv.must({"op": "unload_stage21", "name": "bs_no_s4"})
        res["stats_after_unload"] = srv.must({"op": "stats"})

        # (#27) dynamic per-hour wet_mask through ONE unmasked base capsule: streams=4/max_tile=4 and streams=1
        dyn = info["dyn"]
        dyn_bot, dyn_inp = dyn_bottom_spec(kit)

        def dyn_req(h, key, out_path):
            r = mk_hour_req(h, out_path)
            r["label"] = f"dyn_h{h:02d}"
            if key is not None:
                m = dyn["masks"][key]
                r["wet_mask"] = {"path": m["path"], "bytes": m["bytes"], "crc32": m["crc32"]}
            return r

        for bname, nstr, ntile in (("dyn4", 4, 4), ("dyn1", 1, 2)):
            res[f"{bname}_load"] = srv.must({
                "op": "load_stage21", "name": bname,
                "capsule": os.path.join(kit, "caps", "bs_no_base.0001.swgc"), "streams": nstr, "max_tile": ntile,
                "bottom": dyn_bot, "bottom_inpgrid": dyn_inp,
            })
            res[f"{bname}_stats_load"] = srv.must({"op": "stats"})
            hrs = [dyn_req(h, k, os.path.join(out_dir, f"{bname}_h{h:02d}.mat")) for h, k in DYN_HOURS]
            res[f"{bname}_run"] = srv.must({"op": "run_stage21", "name": bname, "hours": hrs, "group_by_wlev": True})
            res[f"{bname}_stats_run1"] = srv.must({"op": "stats"})
            # second run in reversed order: every stream rebinds across distinct (wlev, mask) keys again
            hrs_r = [dyn_req(h, k, os.path.join(out_dir, f"{bname}_rev_h{h:02d}.mat")) for h, k in reversed(DYN_HOURS)]
            res[f"{bname}_run_rev"] = srv.must({"op": "run_stage21", "name": bname, "hours": hrs_r, "group_by_wlev": False})
            res[f"{bname}_stats_run2"] = srv.must({"op": "stats"})
            if bname == "dyn4":
                # zero-GPU bulk mask check (all masks + one bad CRC entry -> per-result failure, all_ok false)
                mreq = [{"label": k, "wet_mask": {"path": m["path"], "bytes": m["bytes"], "crc32": m["crc32"]}}
                        for k, m in dyn["masks"].items()]
                res["dyn_check_masks"] = srv.must({"op": "check_stage21_masks", "name": bname, "masks": mreq})
                bad = dict(mreq[0], label="badcrc")
                bad["wet_mask"] = dict(bad["wet_mask"], crc32="00000000")
                res["dyn_check_masks_bad"] = srv.must({"op": "check_stage21_masks", "name": bname, "masks": mreq[:1] + [bad]})
                # typed-failure refusals (zero outputs written)
                rdir_f = os.path.join(out_dir, "dyn_refusals")
                os.makedirs(rdir_f, exist_ok=True)
                m0 = dyn["masks"]["c25"]
                mb0 = bytearray(open(m0["path"], "rb").read())

                def write_mask(nm, data):
                    mp = os.path.join(kit, "masks", f"{nm}.u8")
                    with open(mp, "wb") as f:
                        f.write(bytes(data))
                    b_, c_ = crc32_file(mp)
                    return {"path": mp, "bytes": b_, "crc32": c_}

                bad2 = bytearray(mb0)
                bad2[1000] = 2
                refo = bytearray(mb0)
                # a 3x3 block of BASE -999 land set valid -> survives CGBOUN but is absent from KGRPNT_base (ref_only)
                base_land = set(i for i, t in enumerate(open(os.path.join(kit, "assets", "nest.bot")).read().split())
                                if float(t) == -999.0)
                blk = next(i for i in sorted(base_land)
                           if i % DYN_MXC + 2 < DYN_MXC and i // DYN_MXC + 2 < DYN_MYC
                           and all((i + dx + dy * DYN_MXC) in base_land for dx in (0, 1, 2) for dy in (0, 1, 2)))
                for dx in (0, 1, 2):
                    for dy in (0, 1, 2):
                        refo[blk + dx + dy * DYN_MXC] = 1
                allbnd = bytearray(mb0)
                for ix in range(DYN_MXC):
                    allbnd[ix] = 0
                for iy in range(DYN_MYC):
                    allbnd[iy * DYN_MXC] = 0
                cases = {
                    "byte_gt_1": write_mask("r_byte2", bad2),
                    "ref_only": write_mask("r_refonly", refo),
                    "all_boundary_masked": write_mask("r_allbnd", allbnd),
                    "bad_crc": dict(dyn["masks"]["c25"], crc32="00000000"),
                    "bad_size": dict(dyn["masks"]["c25"], bytes=dyn["masks"]["c25"]["bytes"] - 1),
                    "smuggled_op": dict(dyn["masks"]["c25"], op="smuggled"),
                }
                cases["bad_size"].pop("ones", None)
                cases["bad_crc"].pop("ones", None)
                cases["smuggled_op"].pop("ones", None)
                for c in ("bad_size", "bad_crc", "smuggled_op"):
                    cases[c].pop("bot", None)
                res["dyn_refusals"] = {}
                for cname, wm in cases.items():
                    h_ok = dyn_req(0, "c10", os.path.join(rdir_f, f"{cname}_ok.mat"))
                    h_bad = dyn_req(1, None, os.path.join(rdir_f, f"{cname}_bad.mat"))
                    h_bad["wet_mask"] = {k: wm[k] for k in ("path", "bytes", "crc32", "op") if k in wm}
                    res["dyn_refusals"][cname] = srv.call({"op": "run_stage21", "name": bname, "hours": [h_ok, h_bad]})
                res["dyn_refusal_leaked"] = sorted(os.listdir(rdir_f))
                res["dyn4_stats_after_refusals"] = srv.must({"op": "stats"})
            srv.must({"op": "unload_stage21", "name": bname})
        # Cartesian 1:1 (CGRID == INPGRID BOTTOM, exact DX): wet_mask ONLY, NO load 'bottom' (consumer v2.1 adapter)
        cart = dyn["cart"]
        res["cart_load"] = srv.must({"op": "load_stage21", "name": "dcart",
                                     "capsule": os.path.join(kit, "caps", "dcart_base.0001.swgc"),
                                     "streams": 2, "max_tile": 2})
        res["cart_stats_load"] = srv.must({"op": "stats"})
        c_hrs = []
        for ch in cart["hours"]:
            m = dyn["masks"][ch["mask"]]
            c_hrs.append({"label": f"dcart_h{ch['hour']:02d}", "wlev": ch["wlev"],
                          "wind": {"u10": cart["u10"], "wdic": cart["wdic"]},
                          "bnd": {"spc_paths": [x["path"] for x in ch["spcs"]], "crc32s": [x["crc32"] for x in ch["spcs"]]},
                          "wet_mask": {"path": m["path"], "bytes": m["bytes"], "crc32": m["crc32"]},
                          "output": os.path.join(out_dir, f"dcart_h{ch['hour']:02d}.mat")})
        res["cart_run"] = srv.must({"op": "run_stage21", "name": "dcart", "hours": c_hrs, "group_by_wlev": True})
        res["cart_stats_run"] = srv.must({"op": "stats"})
        res["cart_check_masks"] = srv.must({"op": "check_stage21_masks", "name": "dcart", "masks": [
            {"label": k, "wet_mask": {"path": m["path"], "bytes": m["bytes"], "crc32": m["crc32"]}}
            for k, m in dyn["masks"].items()]})
        srv.must({"op": "unload_stage21", "name": "dcart"})
        res["dyn_stats_after_unload"] = srv.must({"op": "stats"})
        res["hello_after_unload"] = srv.must({"op": "hello"})

        # (e) B=16 parity: streams=1, max_tile=4, grouped=True AND streams=1, max_tile=1, grouped=False
        srv.must({
            "op": "load_stage21", "name": "bs_no_s1",
            "capsule": os.path.join(kit, "caps", "bs_no_base.0001.swgc"), "streams": 1, "max_tile": 4,
        })
        res["run_b16_s1_grouped"] = srv.must({
            "op": "run_stage21", "name": "bs_no_s1",
            "hours": [mk_hour_req(h, os.path.join(out_dir, f"b16_s1_g_h{h:02d}.mat")) for h in range(16)],
            "group_by_wlev": True,
        })
        res["run_b16_s1_ungrouped"] = srv.must({
            "op": "run_stage21", "name": "bs_no_s1",
            "hours": [mk_hour_req(h, os.path.join(out_dir, f"b16_s1_u_h{h:02d}.mat")) for h in range(16)],
            "group_by_wlev": False,
        })
        srv.must({"op": "unload_stage21", "name": "bs_no_s1"})

        # (f) B=8 with_dissurf (streams=4, max_tile=4) -> 8 fields incl. Ssurf!
        res["load_bs_ds"] = srv.must({
            "op": "load_stage21", "name": "bs_ds",
            "capsule": os.path.join(kit, "caps", "bs_ds_base.0001.swgc"), "streams": 4, "max_tile": 4,
        })
        res["run_b8_ds"] = srv.must({
            "op": "run_stage21", "name": "bs_ds",
            "hours": [mk_hour_req(h, os.path.join(out_dir, f"b8_ds_h{h:02d}.mat")) for h in range(8)],
            "group_by_wlev": True,
        })
        srv.must({"op": "unload_stage21", "name": "bs_ds"})

        # (g) Stock canairy_nest BOUNDNEST1 B=4 (streams=2, max_tile=2, mixing spc_paths & swnb!)
        res["load_can4"] = srv.must({
            "op": "load_stage21", "name": "can4",
            "capsule": os.path.join(kit, "caps", "can4_base.0001.swgc"), "streams": 2, "max_tile": 2,
        })
        # B2: Reordered BOUNDNEST1 .spc tested on hour 0 BEFORE any valid run -> SWBCPT BGRIDP guard refuses immediately!
        wm0 = hours16[0]["mcgrd"]
        expect_refuse("reordered_boundnest1_spc", {
            "op": "run_stage21", "name": "can4",
            "hours": [{
                "label": "can4_reord",
                "wlev": WLEVS_CAN4[0],
                "wind": {"format": "mcgrd", "path": wm0["path"], "bytes": wm0["bytes"], "crc32": wm0["crc32"]},
                "bnd": {"spc_paths": [os.path.join(kit, "spcs", "can4_h00_reordered.spc")]},
                "output": os.path.join(ref_dir, "can4_reord.mat"),
            }],
        })
        res["refusals"] = refusals
        if os.path.exists(os.path.join(ref_dir, "can4_reord.mat")):
            res["refusal_leaked_mats"].append("can4_reord.mat")
        can4_hrs = []
        for h in range(4):
            wm = hours16[h]["mcgrd"]
            if h == 1:
                bnd = {"swnb": info["can4_swnb"]}
            else:
                bnd = {"spc_paths": [os.path.join(kit, "spcs", f"can4_h{h:02d}.spc")]}
            can4_hrs.append({
                "label": f"can4_h{h:02d}",
                "wlev": WLEVS_CAN4[h],
                "wind": {"format": "mcgrd", "path": wm["path"], "bytes": wm["bytes"], "crc32": wm["crc32"]},
                "bnd": bnd,
                "output": os.path.join(out_dir, f"can4_h{h:02d}.mat"),
            })
        res["run_can4"] = srv.must({"op": "run_stage21", "name": "can4", "hours": can4_hrs, "group_by_wlev": True})
        srv.must({"op": "unload_stage21", "name": "can4"})

        # (h) A1 positive: OFF BREAKING (ISURF == 0) default omits QB and solves bit-exact on 6 fields
        res["load_isurf0"] = srv.must({
            "op": "load_stage21", "name": "is0",
            "capsule": os.path.join(kit, "caps", "bs_isurf0.0001.swgc"), "streams": 1, "max_tile": 1,
        })
        res["run_isurf0"] = srv.must({
            "op": "run_stage21", "name": "is0",
            "hours": [mk_hour_req(0, os.path.join(out_dir, "bs_isurf0.mat"))],
        })
        srv.must({"op": "unload_stage21", "name": "is0"})

        # (i) B3: Uniform wind (VARWI=0, u10/wdic) 2-hour batch + action_bin direct boundary injection!
        res["load_uwind"] = srv.must({
            "op": "load_stage21", "name": "uw",
            "capsule": os.path.join(kit, "caps", "uwind_base.0001.swgc"), "streams": 2, "max_tile": 2,
        })
        uw_hrs = []
        for uh in info["uwind_hours"]:
            hh = uh["hour"]
            hm = hours16[hh]
            uw_hrs.append({
                "label": f"uw_h{hh:02d}",
                "wlev": uh["wlev"],
                "wind": {"u10": uh["u10"], "wdic": uh["wdic"]},
                "bnd": {"spc_paths": [x["path"] for x in hm["spcs"]], "crc32s": [x["crc32"] for x in hm["spcs"]]},
                "output": os.path.join(out_dir, f"uwind_h{hh:02d}.mat"),
            })
        res["run_uwind"] = srv.must({"op": "run_stage21", "name": "uw", "hours": uw_hrs, "group_by_wlev": True})
        uh1 = info["uwind_hours"][1]
        res["run_action_bin"] = srv.must({
            "op": "run_stage21", "name": "uw",
            "hours": [{
                "label": "uw_act_h01",
                "wlev": uh1["wlev"],
                "wind": {"u10": uh1["u10"], "wdic": uh1["wdic"]},
                "bnd": {"action_bin": info["uwind_action_h01"]},
                "output": os.path.join(out_dir, "uwind_action_h01.mat"),
            }],
        })
        srv.must({"op": "unload_stage21", "name": "uw"})
    finally:
        res["serve_rel_rc"] = srv.close()
        if os.path.isdir(p3_ro):
            os.chmod(p3_ro, 0o755)
        if os.path.lexists(kit_alias):
            os.unlink(kit_alias)

    # --- 1b. B1: CPU backend run_stage21 with WLEV != base (-0.45 != -0.85) ---
    s_cpu = ServeClient(serve_rel, [kit], backend="cpu")
    try:
        res["cpu_load"] = s_cpu.must({
            "op": "load_stage21", "name": "bs_cpu",
            "capsule": os.path.join(kit, "caps", "bs_no_base.0001.swgc"), "streams": 1, "max_tile": 1,
        })
        res["cpu_run_wlev_rebind"] = s_cpu.must({
            "op": "run_stage21", "name": "bs_cpu",
            "hours": [mk_hour_req(1, os.path.join(out_dir, "cpu_bs_no_h01.mat"))],
        })
        # (#27) CPU backend: masked hours (incl. dried boundary endpoint) + zero-GPU check op on CPU
        cpu_dyn = []
        for h, key in ((0, "c10"), (5, "c25s")):
            r_ = mk_hour_req(h, os.path.join(out_dir, f"cpu_dyn_h{h:02d}.mat"))
            m_ = info["dyn"]["masks"][key]
            r_["wet_mask"] = {"path": m_["path"], "bytes": m_["bytes"], "crc32": m_["crc32"]}
            cpu_dyn.append(r_)
        cmreq = [{"label": k, "wet_mask": {"path": m["path"], "bytes": m["bytes"], "crc32": m["crc32"]}}
                 for k, m in info["dyn"]["masks"].items()]
        # rev 2.2: a wet_mask without a bound INPGRID BOTTOM is refused (base BOTLEV is not serial-exact beside cuts)
        res["cpu_dyn_nobottom"] = s_cpu.call({"op": "run_stage21", "name": "bs_cpu", "hours": cpu_dyn})
        res["cpu_check_masks_nobottom"] = s_cpu.must({"op": "check_stage21_masks", "name": "bs_cpu", "masks": cmreq})
        s_cpu.must({"op": "unload_stage21", "name": "bs_cpu"})
        c_bot, c_inp = dyn_bottom_spec(kit)
        # tampered bottom (one wet value + 0.01 m) -> SVALQI no longer reproduces the capsule BOTLEV -> load refused
        tv = bytearray(open(c_bot["path"], "rb").read())
        ti = next(i for i in range(len(tv) // 4) if struct.unpack_from("<f", tv, 4 * i)[0] > 10.0)
        struct.pack_into("<f", tv, 4 * ti, struct.unpack_from("<f", tv, 4 * ti)[0] + 0.01)
        tp = os.path.join(kit, "assets", "nest_bot_tamper.f32")
        with open(tp, "wb") as f:
            f.write(bytes(tv))
        tb_, tc_ = crc32_file(tp)
        res["cpu_load_bottom_tampered"] = s_cpu.call({
            "op": "load_stage21", "name": "bs_cpu_t", "capsule": os.path.join(kit, "caps", "bs_no_base.0001.swgc"),
            "streams": 1, "max_tile": 1, "bottom": {"path": tp, "bytes": tb_, "crc32": tc_}, "bottom_inpgrid": c_inp})
        res["cpu_load_bottom_half"] = s_cpu.call({
            "op": "load_stage21", "name": "bs_cpu_h", "capsule": os.path.join(kit, "caps", "bs_no_base.0001.swgc"),
            "streams": 1, "max_tile": 1, "bottom": c_bot})
        res["cpu_load_b"] = s_cpu.must({
            "op": "load_stage21", "name": "bs_cpu_b", "capsule": os.path.join(kit, "caps", "bs_no_base.0001.swgc"),
            "streams": 1, "max_tile": 1, "bottom": c_bot, "bottom_inpgrid": c_inp})
        res["cpu_run_dyn"] = s_cpu.must({"op": "run_stage21", "name": "bs_cpu_b", "hours": cpu_dyn})
        res["cpu_check_masks"] = s_cpu.must({"op": "check_stage21_masks", "name": "bs_cpu_b", "masks": cmreq})
        s_cpu.must({"op": "unload_stage21", "name": "bs_cpu_b"})
    finally:
        res["cpu_rc"] = s_cpu.close()

    # --- 2. Release isolation tests ---
    # (a) release swg-serve ignores SWG_ADMIT=implemented: refuses gpu-implemented ICOND=4 capsule AND keeps validated admission on bs_no
    s_rel_env = ServeClient(serve_rel, [kit], backend="cuda", env_extra={"SWG_ADMIT": "implemented"})
    try:
        res["iso_rel_ignores_swg_admit"] = s_rel_env.call({
            "op": "load_stage21", "name": "ic4",
            "capsule": os.path.join(kit, "caps", "impl_icond4.0002.swgc"), "streams": 1, "max_tile": 1,
        })
        res["iso_rel_env_validated_only"] = s_rel_env.call({
            "op": "load_stage21", "name": "bs0",
            "capsule": os.path.join(kit, "caps", "bs_no_base.0001.swgc"), "streams": 1, "max_tile": 1,
        })
        if res["iso_rel_env_validated_only"].get("ok"):
            s_rel_env.must({"op": "unload_stage21", "name": "bs0"})
    finally:
        res["iso_rel_env_rc"] = s_rel_env.close()

    # (b) release swg-serve_prod refuses gpu-validated strict deck even with SWG_ADMIT=implemented (prod is not gpu-validated)
    s_prod = ServeClient(serve_prod, [kit], backend="cuda", env_extra={"SWG_ADMIT": "implemented"})
    try:
        res["iso_prod_refuses"] = s_prod.call({
            "op": "load_stage21", "name": "p0",
            "capsule": os.path.join(kit, "caps", "bs_no_base.0001.swgc"), "streams": 1, "max_tile": 1,
        })
    finally:
        res["iso_prod_rc"] = s_prod.close()

    # (c) validation swg-serve_val admits at gpu-implemented under SWG_ADMIT=implemented,
    #     including passing the feature gate on impl_icond4 (refused only downstream by stage21 ICOND==0 check)
    s_val = ServeClient(serve_val, [kit], backend="cuda", env_extra={"SWG_ADMIT": "implemented"})
    try:
        res["iso_val_admits_impl"] = s_val.call({
            "op": "load_stage21", "name": "v0",
            "capsule": os.path.join(kit, "caps", "bs_no_base.0001.swgc"), "streams": 1, "max_tile": 1,
        })
        if res["iso_val_admits_impl"].get("ok"):
            s_val.must({"op": "unload_stage21", "name": "v0"})
        res["iso_val_icond4_past_gate"] = s_val.call({
            "op": "load_stage21", "name": "vic4",
            "capsule": os.path.join(kit, "caps", "impl_icond4.0002.swgc"), "streams": 1, "max_tile": 1,
        })
    finally:
        res["iso_val_rc"] = s_val.close()

    # --- 3. 16x sequential single-run swangpu CLI baseline [M] + 1x with_dissurf single-run swangpu ---
    cli_env = dict(os.environ, LC_ALL="C")
    cli_times = []
    t_cli0 = time.monotonic()
    for h in range(16):
        rdir = os.path.join(kit, "decks", f"bs_no_h{h:02d}")
        m_p = os.path.join(rdir, "stage21.mat")
        if os.path.exists(m_p):
            os.remove(m_p)
        th0 = time.monotonic()
        p = subprocess.run([swangpu_exe], cwd=rdir, env=cli_env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=180)
        cli_times.append(time.monotonic() - th0)
        if p.returncode != 0 or not os.path.isfile(m_p):
            die(f"single-run swangpu bs_no_h{h:02d} failed rc={p.returncode}: {p.stdout[-400:].decode('utf-8','replace')}")
        shutil.move(m_p, os.path.join(out_dir, f"cli_bs_no_h{h:02d}.mat"))
    res["cli_b16_wall_s"] = time.monotonic() - t_cli0
    res["cli_b16_per_hour_s"] = cli_times

    # (#27) release single-run swangpu (CUDA) on every tide-masked deck + its PRINT CGBOUN removals
    res["cli_dyn_removed_rc"] = {}
    for h, key in DYN_HOURS:
        if key is None:
            continue
        rdir = os.path.join(kit, "decks", f"dyng_h{h:02d}")
        m_p = os.path.join(rdir, "stage21.mat")
        if os.path.exists(m_p):
            os.remove(m_p)
        p = subprocess.run([swangpu_exe], cwd=rdir, env=cli_env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=300)
        if p.returncode != 0 or not os.path.isfile(m_p):
            die(f"single-run swangpu dyng_h{h:02d} failed rc={p.returncode}: {p.stdout[-400:].decode('utf-8','replace')}")
        shutil.move(m_p, os.path.join(out_dir, f"cli_dyn_h{h:02d}.mat"))
        res["cli_dyn_removed_rc"][f"h{h:02d}"] = print_removed_rc(os.path.join(rdir, "PRINT"))

    # 1x with_dissurf single-run swangpu (hour 0)
    rdir_ds0 = os.path.join(kit, "decks", "bs_ds_h00")
    p_ds = subprocess.run([swangpu_exe], cwd=rdir_ds0, env=cli_env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=180)
    if p_ds.returncode != 0 or not os.path.isfile(os.path.join(rdir_ds0, "stage21.mat")):
        die(f"single-run swangpu bs_ds_h00 failed rc={p_ds.returncode}")
    shutil.move(os.path.join(rdir_ds0, "stage21.mat"), os.path.join(out_dir, "cli_bs_ds_h00.mat"))

    # --- 4. Live validation-only Stage-21 mutants (stale_wlev, stale_wind, stale_bnd) ---
    mut_res = {}
    for mkey, mbin in [
        ("stale_wlev", os.path.join(build, "swg-serve_s21_mut_wlev")),
        ("stale_wind", os.path.join(build, "swg-serve_s21_mut_wind")),
        ("stale_bnd", os.path.join(build, "swg-serve_s21_mut_bnd")),
    ]:
        if not os.path.isfile(mbin):
            die(f"missing mutant binary: {mbin}")
        sm = ServeClient(mbin, [kit], backend="cuda")
        try:
            hl = sm.must({"op": "hello"})
            sm.must({
                "op": "load_stage21", "name": "m",
                "capsule": os.path.join(kit, "caps", "bs_no_base.0001.swgc"), "streams": 2, "max_tile": 4,
            })
            # Run hours 0, 1, 2 (hour 1 & 2 have different wlev/wind/spc from base hour 0!)
            m_hrs = [mk_hour_req(h, os.path.join(out_dir, f"mut_{mkey}_h{h:02d}.mat")) for h in (0, 1, 2)]
            mr = sm.must({"op": "run_stage21", "name": "m", "hours": m_hrs, "group_by_wlev": True})
            sm.must({"op": "unload_stage21", "name": "m"})
            mut_res[mkey] = {"hello_mutant": hl.get("stage21_mutant"), "run_ok": mr.get("ok")}
        finally:
            mut_res[mkey]["rc"] = sm.close()
    res["mutants"] = mut_res

    ev.atomic_dump_json(res, a.result)
    print(f"[drive] complete: B=16 serve={res['b16_s4_timed_wall_s']:.3f}s vs 16x CLI={res['cli_b16_wall_s']:.3f}s "
          f"({res['cli_b16_wall_s']/res['b16_s4_timed_wall_s']:.2f}x)")
    return 0


# ---------------------------------------------------------------------------------------------------- SCORE (CPU only)
def score(a):
    ev.unlink_stale(a.out)
    kit = os.path.abspath(a.kit)
    build = os.path.abspath(a.build)
    info = ev.load_strict(os.path.join(kit, "kit.json"))
    res = ev.load_strict(a.result)
    out_dir = os.path.join(kit, "out")
    ref_dir = os.path.join(kit, "ref")
    checks = []

    def check(name, ok, **kw):
        checks.append({"name": name, "pass": bool(ok), **kw})

    # 1. Pinned oracle anchor
    check("oracle.pinned_bbd80445", info.get("serial_exe_sha256") == pinned_sha(),
          sha256=info.get("serial_exe_sha256"))

    # 2. Bit-exact fidelity: B=1, B=8 no_dissurf, B=8 with_dissurf, B=16 (s4, s1 grouped, s1 ungrouped), canairy_nest B=4
    def score_batch(label, pairs, qty_list):
        tot_c = tot_m = 0
        notes_all = []
        shas = []
        for ours_p, ref_p in pairs:
            c, m, notes = mat_compare(ours_p, ref_p, qty_list)
            tot_c += c
            tot_m += m
            if notes:
                notes_all.extend(notes[:2])
            shas.append(ev.sha256_file(ours_p))
        check(label, tot_c > 0 and tot_m == 0, compared_floats=tot_c, bit_diffs=tot_m,
              distinct_outputs=len(set(shas)), notes=notes_all[:6])
        return shas

    score_batch("fidelity.b1_vs_serial", [(os.path.join(out_dir, "b1_h00.mat"), os.path.join(ref_dir, "bs_no_h00.mat"))], QTY_7)
    b8_no_shas = score_batch(
        "fidelity.b8_nodissurf_vs_serial",
        [(os.path.join(out_dir, f"b8_no_h{h:02d}.mat"), os.path.join(ref_dir, f"bs_no_h{h:02d}.mat")) for h in range(8)],
        QTY_7,
    )
    check("fidelity.b8_nodissurf_all_8_distinct", len(set(b8_no_shas)) == 8, distinct=len(set(b8_no_shas)))

    b8_ds_shas = score_batch(
        "fidelity.b8_withdissurf_vs_serial",
        [(os.path.join(out_dir, f"b8_ds_h{h:02d}.mat"), os.path.join(ref_dir, f"bs_ds_h{h:02d}.mat")) for h in range(8)],
        QTY_8,
    )
    check("fidelity.b8_withdissurf_all_8_distinct", len(set(b8_ds_shas)) == 8, distinct=len(set(b8_ds_shas)))
    score_batch(
        "fidelity.b8_withdissurf_h0_vs_swangpu_cli",
        [(os.path.join(out_dir, "b8_ds_h00.mat"), os.path.join(out_dir, "cli_bs_ds_h00.mat"))],
        QTY_8,
    )

    # 7-field 0-bit DISSURF invariance (ANSWER_DISSURF.md #2)
    inv_c = inv_m = 0
    for h in range(8):
        m_no = load_mat5(os.path.join(out_dir, f"b8_no_h{h:02d}.mat"))
        m_ds = load_mat5(os.path.join(out_dir, f"b8_ds_h{h:02d}.mat"))
        for _kw, _rk, nm in QTY_7:
            a_v, b_v = m_no[nm], m_ds[nm]
            inv_c += a_v[0] * a_v[1]
            if a_v[2] != b_v[2]:
                inv_m += 1
    check("fidelity.dissurf_7field_0bit_invariance", inv_c > 0 and inv_m == 0, compared_floats=inv_c, diffs=inv_m)

    # B=16 vs serial bbd80445 AND vs single-run swangpu CLI
    b16_shas = score_batch(
        "fidelity.b16_s4_vs_serial",
        [(os.path.join(out_dir, f"b16_s4_h{h:02d}.mat"), os.path.join(ref_dir, f"bs_no_h{h:02d}.mat")) for h in range(16)],
        QTY_7,
    )
    check("fidelity.b16_all_16_distinct", len(set(b16_shas)) == 16, distinct=len(set(b16_shas)))
    score_batch(
        "fidelity.b16_s4_vs_swangpu_cli",
        [(os.path.join(out_dir, f"b16_s4_h{h:02d}.mat"), os.path.join(out_dir, f"cli_bs_no_h{h:02d}.mat")) for h in range(16)],
        QTY_7,
    )
    score_batch(
        "fidelity.b16_streams1_eq_streams4",
        [(os.path.join(out_dir, f"b16_s1_g_h{h:02d}.mat"), os.path.join(out_dir, f"b16_s4_h{h:02d}.mat")) for h in range(16)],
        QTY_7,
    )
    score_batch(
        "fidelity.b16_ungrouped_eq_grouped",
        [(os.path.join(out_dir, f"b16_s1_u_h{h:02d}.mat"), os.path.join(out_dir, f"b16_s4_h{h:02d}.mat")) for h in range(16)],
        QTY_7,
    )
    score_batch(
        "fidelity.canairy_nest_boundnest1_b4_vs_serial",
        [(os.path.join(out_dir, f"can4_h{h:02d}.mat"), os.path.join(ref_dir, f"can4_h{h:02d}.mat")) for h in range(4)],
        QTY_7,
    )
    # A1 positive: ISURF==0 omits QB by default and matches serial bit-for-bit on 6 fields
    is0_mat_p = os.path.join(out_dir, "bs_isurf0.mat")
    is0_vars = sorted(load_mat5(is0_mat_p).keys())
    check("a1.isurf0_default_omits_qb",
          res["load_isurf0"].get("admission") == "gpu-validated"
          and res["load_isurf0"].get("qty") == [q[2] for q in QTY_6]
          and "Qb" not in is0_vars,
          reply_qty=res["load_isurf0"].get("qty"), mat_vars=is0_vars)
    score_batch("fidelity.isurf0_no_qb_vs_serial", [(is0_mat_p, os.path.join(ref_dir, "bs_isurf0.mat"))], QTY_6)

    # B3: Uniform wind (u10/wdic) & action_bin bit-exact vs serial bbd80445
    score_batch(
        "fidelity.uwind_b2_vs_serial",
        [(os.path.join(out_dir, f"uwind_h{h:02d}.mat"), os.path.join(ref_dir, f"uwind_h{h:02d}.mat")) for h in (0, 1)],
        QTY_7,
    )
    score_batch(
        "fidelity.action_bin_vs_serial",
        [(os.path.join(out_dir, "uwind_action_h01.mat"), os.path.join(ref_dir, "uwind_h01.mat"))],
        QTY_7,
    )

    # B1: CPU backend run_stage21 with WLEV != base bit-exact vs serial bbd80445
    check("cpu_backend.load_and_exit_ok",
          res.get("cpu_load", {}).get("ok") is True
          and res.get("cpu_run_wlev_rebind", {}).get("ok") is True
          and ev.rc_ok(res.get("cpu_rc")))
    score_batch(
        "fidelity.cpu_backend_wlev_rebind_vs_serial",
        [(os.path.join(out_dir, "cpu_bs_no_h01.mat"), os.path.join(ref_dir, "bs_no_h01.mat"))],
        QTY_7,
    )

    # Check WLEV grouping metadata on B=16
    r16 = res["run_b16_s4_timed"]
    r16u = res["run_b16_s1_ungrouped"]
    check("batching.b16_grouped_8_wlev_groups_and_8_tiles",
          ev.exact_equal(r16.get("wlev_groups"), 8)
          and ev.exact_equal(r16.get("tiles_executed"), 8)
          and ev.exact_equal(r16.get("streams_used"), 4)
          and r16.get("grouped") is True,
          wlev_groups=r16.get("wlev_groups"), tiles=r16.get("tiles_executed"), streams_used=r16.get("streams_used"))
    check("batching.b16_ungrouped_16_tiles",
          ev.exact_equal(r16u.get("tiles_executed"), 16) and r16u.get("grouped") is False,
          tiles=r16u.get("tiles_executed"))
    check("roi.atan2_undecided_zero",
          ev.exact_equal(r16.get("roi_atan2_undecided"), 0)
          and ev.exact_equal(res["run_b8_ds"].get("roi_atan2_undecided"), 0))

    # 3. Release isolation + zero mutant strings in release swg-serve / swg-serve_prod
    check("release.load_admitted_gpu_validated",
          res["load_bs_no_s4"].get("admission") == "gpu-validated"
          and res["load_bs_ds"].get("admission") == "gpu-validated"
          and ev.rc_ok(res.get("serve_rel_rc")))
    iso_rel_err = str(res["iso_rel_ignores_swg_admit"].get("error", ""))
    check("release.ignores_swg_admit_implemented",
          res["iso_rel_ignores_swg_admit"].get("ok") is False
          and "feature gate refused" in iso_rel_err
          and "init.icond=4 is gpu-implemented" in iso_rel_err
          and "cpu-only" not in iso_rel_err
          and res["iso_rel_env_validated_only"].get("ok") is True
          and res["iso_rel_env_validated_only"].get("admission") == "gpu-validated"
          and ev.rc_ok(res.get("iso_rel_env_rc")),
          refuse_reply=res["iso_rel_ignores_swg_admit"],
          validated_reply=res["iso_rel_env_validated_only"])
    check("release.prod_refused",
          res["iso_prod_refuses"].get("ok") is False
          and "feature gate refused" in str(res["iso_prod_refuses"].get("error", ""))
          and ev.rc_ok(res.get("iso_prod_rc")),
          reply=res["iso_prod_refuses"])
    val_ic4_err = str(res.get("iso_val_icond4_past_gate", {}).get("error", ""))
    check("validation.swg_serve_val_admits_implemented",
          res["iso_val_admits_impl"].get("ok") is True
          and res["iso_val_admits_impl"].get("admission") == "gpu-implemented"
          and res.get("iso_val_icond4_past_gate", {}).get("ok") is False
          and "feature gate" not in val_ic4_err
          and "ICOND == 0" in val_ic4_err
          and ev.rc_ok(res.get("iso_val_rc")),
          reply=res["iso_val_admits_impl"],
          icond4_past_gate_reply=res.get("iso_val_icond4_past_gate"))

    mut_strings = (b"stage21_mutant", b"stale_wlev", b"stale_wind", b"stale_bnd")
    leaks = {}
    for bnm in ("swg-serve", "swg-serve_prod"):
        raw_bin = open(os.path.join(build, bnm), "rb").read()
        found = [s.decode() for s in mut_strings if s in raw_bin]
        if found:
            leaks[bnm] = found
    check("release.zero_stage21_mutant_code_in_release_bins", len(leaks) == 0, leaks=leaks)

    # 4. Atomicity, exact refusal pinning (all 23 cases by name + expected error substring), constant device_allocs, and unload
    expected_refusals = {
        "unknown_key_load": "unknown key 'bogus'",
        "unknown_key_run": "unknown key 'bogus'",
        "unknown_key_hour": "unknown key 'extra_k'",
        "unknown_key_unload": "unknown key 'bogus'",
        "outside_allow_root_out": "path outside the allowed roots",
        "outside_allow_root_cap": "path outside the allowed roots",
        "symlink_wind": "symlinks are not followed",
        "symlink_out": "not a regular file",
        "bad_wind_crc": "crc32 mismatch",
        "bad_spc_crc": "crc32 mismatch",
        "bad_wind_size": "expected",
        "overflow_wlev": "wlev is not finite",
        "nan_wind": "non-finite value",
        "mismatched_n_spc_few": "!= base NBSPEC",
        "mismatched_n_spc_many": "exceeds base NBSPEC",
        "atomic_multi_hour_partial_fail": "crc32 mismatch",
        "dissurf_on_nodissurf_cap": "DISSURF requested",
        "duplicate_output_path": "duplicate output path",
        "duplicate_output_alias": "duplicate output path",
        "reordered_boundspec_spc": "location coordinates or order differ",
        "reordered_boundnest1_spc": "BOUNDNEST1 location coordinates/order do not match base capsule BGRIDP",
        "isurf0_explicit_qb": "ISURF == 0",
        "phase3_readonly_dir": "cannot create temporary file",
        "phase2_nonfinite_runtime": "tile 1 solve:",
        "phase2_nonfinite_same_tile": "tile 0 solve:",
    }
    refs = res.get("refusals", {})
    name_errs = ev.check_exact_names(list(refs.keys()), list(expected_refusals.keys()))
    reason_errs = []
    for rname, want_sub in expected_refusals.items():
        rv = refs.get(rname, {})
        rerr = str(rv.get("error", ""))
        if rv.get("ok") is not False:
            reason_errs.append(f"{rname}: ok={rv.get('ok')!r}")
        elif want_sub not in rerr:
            reason_errs.append(f"{rname}: expected {want_sub!r} in {rerr!r}")
        elif rname.startswith("phase2_nonfinite_") and ("non_finite" not in rerr and "non-finite" not in rerr):
            reason_errs.append(f"{rname}: missing non_finite token in {rerr!r}")
    check("atomicity.all_refusals_rejected",
          len(name_errs) == 0 and len(reason_errs) == 0,
          count=len(refs), name_errors=name_errs, reason_errors=reason_errs, refusals=refs)
    check("atomicity.zero_leaked_output_files",
          res.get("refusal_leaked_mats") == []
          and res.get("phase3_p3_w_entries") == []
          and res.get("phase3_p3_ro_entries") == [],
          leaked=res.get("refusal_leaked_mats"),
          p3_w=res.get("phase3_p3_w_entries"),
          p3_ro=res.get("phase3_p3_ro_entries"))
    score_batch("atomicity.live_basin_intact_after_refusals",
                [(os.path.join(out_dir, "post_refusal_h00.mat"), os.path.join(ref_dir, "bs_no_h00.mat"))], QTY_7)

    allocs = [
        res["stats_after_load_s4"]["device_allocs"],
        res["stats_after_b1"]["device_allocs"],
        res["stats_after_b8_no"]["device_allocs"],
        res["stats_after_b16_s4"]["device_allocs"],
        res["stats_after_refusals"]["device_allocs"],
        res["stats_after_post_refusal"]["device_allocs"],
    ]
    check("memory.constant_device_allocs_across_runs",
          all(ev.is_exact_int(x) for x in allocs) and len(set(allocs)) == 1 and allocs[0] > 0,
          device_allocs=allocs)
    da_init = res["stats_initial"]["device_allocs"]
    da_loaded = res["stats_after_load_s4"]["device_allocs"]
    da_unloaded = res["stats_after_unload"]["device_allocs"]
    db_init = res["stats_initial"]["device_bytes"]
    db_loaded = res["stats_after_load_s4"]["device_bytes"]
    db_unloaded = res["stats_after_unload"]["device_bytes"]
    vram_before = res["hello_before_unload"].get("vram_free", 0)
    vram_after = res["hello_after_unload"].get("vram_free", 0)
    check("memory.unload_frees_all_device_bytes",
          ev.is_exact_int(da_init) and ev.is_exact_int(da_loaded) and ev.is_exact_int(da_unloaded)
          and da_loaded > da_init and da_unloaded == da_init
          and ev.exact_equal(res["unload_bs_no_s4"].get("freed_device_allocs"), da_loaded - da_init)
          and ev.is_exact_int(db_init) and ev.is_exact_int(db_loaded) and ev.is_exact_int(db_unloaded)
          and db_loaded > db_init and db_unloaded == db_init
          and ev.exact_equal(res["unload_bs_no_s4"].get("remaining_stage21_basins"), 0)
          and ev.is_exact_int(vram_before) and ev.is_exact_int(vram_after)
          and vram_after > vram_before + (500 << 20),
          device_allocs=[da_init, da_loaded, da_unloaded],
          device_bytes=[db_init, db_loaded, db_unloaded],
          vram_free_delta_mib=round((vram_after - vram_before) / (1024 * 1024), 1))

    # 5. Live mutant kills (stale_wlev, stale_wind, stale_bnd) + 1-ULP MAT tamper negative control
    for mkey in ("stale_wlev", "stale_wind", "stale_bnd"):
        mi = res["mutants"].get(mkey, {})
        m_diffs = 0
        for h in (1, 2):
            _c, m, _n = mat_compare(os.path.join(out_dir, f"mut_{mkey}_h{h:02d}.mat"),
                                    os.path.join(ref_dir, f"bs_no_h{h:02d}.mat"), QTY_7)
            m_diffs += m
        check(f"mutant.kill_{mkey}",
              mi.get("hello_mutant") == mkey and mi.get("run_ok") is True and ev.rc_ok(mi.get("rc")) and m_diffs > 0,
              hello_mutant=mi.get("hello_mutant"), rc=mi.get("rc"), bit_diffs_detected=m_diffs)

    # 1-ULP MAT tamper check in scorer
    tamper_p = os.path.join(out_dir, "_tamper_1ulp.mat")
    with open(os.path.join(out_dir, "b1_h00.mat"), "rb") as f:
        tb = bytearray(f.read())
    # Flip LSB of one float inside the last matrix payload
    tb[-16] ^= 0x01
    with open(tamper_p, "wb") as f:
        f.write(tb)
    _tc, tm, _tn = mat_compare(tamper_p, os.path.join(ref_dir, "bs_no_h00.mat"), QTY_7)
    os.remove(tamper_p)
    check("scorer.tamper_1ulp_detected", tm == 1, bit_diffs_detected=tm)

    # 6. Speed [M]: B=16 warm run_stage21 vs 16x sequential swangpu CLI + receipt bindings
    serve_s = res["b16_s4_timed_wall_s"]
    cli_s = res["cli_b16_wall_s"]
    speedup = cli_s / serve_s if serve_s > 0 else 0.0
    cc = str(res["hello_initial"].get("cc", "unknown"))
    cuda_arch = f"sm_{cc}" if cc.isdigit() else cc
    # ---- #27/#28 dynamic per-hour wet_mask (stage21-dynamic-kgrpnt) ----
    dyn = info["dyn"]
    dyn_masked = [(h, k) for h, k in DYN_HOURS if k is not None]

    def dyn_ref(h, k):
        return os.path.join(ref_dir, f"dyn_h{h:02d}.mat") if k else os.path.join(ref_dir, f"bs_no_h{h:02d}.mat")

    for bname in ("dyn4", "dyn1"):
        score_batch(f"dyn.{bname}_vs_serial", [(os.path.join(out_dir, f"{bname}_h{h:02d}.mat"), dyn_ref(h, k))
                                               for h, k in DYN_HOURS], QTY_7)
        score_batch(f"dyn.{bname}_reversed_ungrouped_vs_serial",
                    [(os.path.join(out_dir, f"{bname}_rev_h{h:02d}.mat"), dyn_ref(h, k)) for h, k in DYN_HOURS], QTY_7)
    score_batch("dyn.dyn4_vs_cli_cuda", [(os.path.join(out_dir, f"dyn4_h{h:02d}.mat"), os.path.join(out_dir, f"cli_dyn_h{h:02d}.mat"))
                                          for h, k in dyn_masked], QTY_7)
    score_batch("dyn.dyn4_vs_cli_cpu", [(os.path.join(out_dir, f"dyn4_h{h:02d}.mat"), os.path.join(ref_dir, f"dync_h{h:02d}.mat"))
                                         for h, k in dyn_masked], QTY_7)
    score_batch("dyn.cpu_backend_vs_serial", [(os.path.join(out_dir, f"cpu_dyn_h{h:02d}.mat"), dyn_ref(h, k))
                                               for h, k in ((0, "c10"), (5, "c25s"))], QTY_7)
    dyn_shas = [ev.sha256_file(dyn_ref(h, k)) for h, k in DYN_HOURS]
    check("dyn.serial_refs_all_distinct", len(set(dyn_shas)) == len(DYN_HOURS), distinct=len(set(dyn_shas)))

    # solver_removed: serve g1 == serial PRINT == CPU CLI PRINT == CUDA CLI PRINT (exact, 0 symmetric diff)
    sr_errs, counts = [], {}
    by_hour = {e["hour"]: e for e in dyn["hours"]}
    replies = {}
    for bname in ("dyn4", "dyn1"):
        for run_key in ("run", "run_rev"):
            for hr in res[f"{bname}_{run_key}"]["hours"]:
                replies.setdefault(hr["label"], []).append(hr)
    for h, k in DYN_HOURS:
        lab = f"dyn_h{h:02d}"
        hrs_ = replies.get(lab, [])
        if len(hrs_) != 4:
            sr_errs.append(f"{lab}: {len(hrs_)} replies")
            continue
        for hr in hrs_:
            g1 = hr.get("g1")
            rc = g1.get("solver_removed_rc") if isinstance(g1, dict) else None
            if not isinstance(g1, dict) or sorted(g1.keys()) != ["boundary_ignored", "solver_removed_rc", "terminal"] \
                    or g1.get("terminal") is not False or g1.get("boundary_ignored") is not False:
                sr_errs.append(f"{lab}: bad g1 {g1!r}"[:200])
                continue
            if rc != sorted(rc):
                sr_errs.append(f"{lab}: solver_removed_rc not sorted")
            if k is None:
                if rc != [] or hr.get("wet_mask_crc32") is not None:
                    sr_errs.append(f"{lab}: unmasked hour must report [] / null")
                continue
            want = by_hour[h]["serial_removed_rc"]
            if rc != want:
                sr_errs.append(f"{lab}: serve {len(rc)} vs serial {len(want)} removed, symdiff "
                               f"{len(set(map(tuple, rc)) ^ set(map(tuple, want)))}")
            if by_hour[h]["clicpu_removed_rc"] != want or res["cli_dyn_removed_rc"].get(f"h{h:02d}") != want:
                sr_errs.append(f"{lab}: CLI CPU/CUDA PRINT removals differ from serial")
            if hr.get("wet_mask_crc32") != dyn["masks"][k]["crc32"]:
                sr_errs.append(f"{lab}: wet_mask_crc32 echo mismatch")
            counts[lab] = len(rc)
    check("dyn.solver_removed_exact_vs_serial_and_cli", len(sr_errs) == 0 and len(counts) == len(dyn_masked),
          errors=sr_errs[:10], removed_counts=counts)
    check("dyn.removed_counts_change_across_tides", len(set(counts.values())) >= 2, removed_counts=counts)

    # active_nodes / bnd_masked_skipped / schema
    sch_errs = []
    nb = res["dyn4_load"].get("nbgrpt")
    for lab, hrs_ in replies.items():
        hk = int(lab[-2:])
        key = dict(DYN_HOURS)[hk]
        for hr in hrs_:
            for kk in ("hour", "label", "wlev", "tile_id", "stream_id", "iterations", "accur", "bnd_written",
                       "bnd_masked_skipped", "mat_crc32", "mat_bytes", "output", "wet_mask_crc32", "active_nodes", "g1"):
                if kk not in hr:
                    sch_errs.append(f"{lab}: missing {kk}")
            if not ev.is_exact_int(hr.get("active_nodes")) or not ev.is_exact_int(hr.get("bnd_masked_skipped")):
                sch_errs.append(f"{lab}: non-int active_nodes/bnd_masked_skipped")
                continue
            if key is None and hr["active_nodes"] != res["dyn4_load"]["base_kgrpnt_nodes"]:
                sch_errs.append(f"{lab}: unmasked active_nodes {hr['active_nodes']} != base")
            if key is not None and not (0 < hr["active_nodes"] < res["dyn4_load"]["base_kgrpnt_nodes"]):
                sch_errs.append(f"{lab}: masked active_nodes {hr['active_nodes']} not < base")
            if (key == "c25s") != (hr["bnd_masked_skipped"] > 0):
                sch_errs.append(f"{lab}: bnd_masked_skipped {hr['bnd_masked_skipped']} unexpected for {key}")
            if hr["bnd_written"] + hr["bnd_masked_skipped"] != nb:
                sch_errs.append(f"{lab}: bnd_written+skipped {hr['bnd_written']}+{hr['bnd_masked_skipped']} != nbgrpt {nb}")
    ld = res["dyn4_load"]
    check("dyn.reply_schema_v2_1", len(sch_errs) == 0 and ev.exact_equal(ld.get("max_hours"), 1024)
          and ev.exact_equal(ld.get("base_kgrpnt_nodes"), ld.get("mcgrd") - 1), errors=sch_errs[:10],
          base_kgrpnt_nodes=ld.get("base_kgrpnt_nodes"), max_hours=ld.get("max_hours"))
    # rev 2.2 BOTLEV parity contract: bottom verified bit-exact at load; a wet_mask without bottom, a tampered bottom
    # and a bottom without bottom_inpgrid are refused (no silent base-BOTLEV fallback)
    bt_errs = []
    for bname in ("dyn4", "dyn1"):
        l_ = res[f"{bname}_load"]
        if not ev.exact_equal(l_.get("bottom_verified_nodes"), l_.get("mcgrd") - 1):
            bt_errs.append(f"{bname}: bottom_verified_nodes {l_.get('bottom_verified_nodes')} != MCGRD-1")
    nbr = res.get("cpu_dyn_nobottom", {})
    if nbr.get("ok") is not False or "requires load_stage21 'bottom'" not in (nbr.get("error") or "") \
            or (nbr.get("failure") or {}).get("code") != "refused" or nbr.get("outputs_written") != 0:
        bt_errs.append(f"wet_mask without bottom not refused: {str(nbr)[:200]}")
    cmn = res.get("cpu_check_masks_nobottom", {})
    if cmn.get("all_ok") is not False or any(x.get("ok") for x in cmn.get("results", [])):
        bt_errs.append("check_stage21_masks without bottom reported ok")
    tmp_ = res.get("cpu_load_bottom_tampered", {})
    if tmp_.get("ok") is not False or "reproduces the capsule BOTLEV at only" not in (tmp_.get("error") or ""):
        bt_errs.append(f"tampered bottom not refused: {str(tmp_)[:200]}")
    hlf = res.get("cpu_load_bottom_half", {})
    if hlf.get("ok") is not False or "must be given together" not in (hlf.get("error") or ""):
        bt_errs.append(f"bottom without bottom_inpgrid not refused: {str(hlf)[:200]}")
    if not ev.exact_equal(res.get("cpu_load_b", {}).get("bottom_verified_nodes"), res.get("cpu_load_b", {}).get("mcgrd", 0) - 1):
        bt_errs.append("cpu bottom_verified_nodes != MCGRD-1")
    for bname in ("dyn4", "dyn1"):
        if res[f"{bname}_load"].get("cgrid_node_exact") is not False:
            bt_errs.append(f"{bname}: spherical grid reported cgrid_node_exact")
    check("dyn.bottom_svalqi_verified_and_required", len(bt_errs) == 0, errors=bt_errs,
          bottom_verified_nodes=res["dyn4_load"].get("bottom_verified_nodes"))
    # Cartesian 1:1 wet_mask-only (no bottom) vs serial: 0 bit diffs + exact solver removals
    cart = dyn["cart"]
    score_batch("dyn.cart_1to1_mask_only_vs_serial",
                [(os.path.join(out_dir, f"dcart_h{ch['hour']:02d}.mat"), os.path.join(kit, "ref", f"dcart_h{ch['hour']:02d}.mat"))
                 for ch in cart["hours"]], QTY_7)
    c_errs = []
    cl = res.get("cart_load", {})
    if cl.get("cgrid_node_exact") is not True or cl.get("bottom_verified_nodes") != 0:
        c_errs.append(f"cart load: cgrid_node_exact={cl.get('cgrid_node_exact')} bottom_verified={cl.get('bottom_verified_nodes')}")
    c_rep = {hr.get("label"): hr for hr in res.get("cart_run", {}).get("hours", [])}
    for ch in cart["hours"]:
        lab = f"dcart_h{ch['hour']:02d}"
        hr = c_rep.get(lab)
        if hr is None:
            c_errs.append(f"{lab}: missing reply")
            continue
        rc = (hr.get("g1") or {}).get("solver_removed_rc")
        want = sorted([list(x) for x in ch["serial_removed_rc"]])
        if rc != want:
            c_errs.append(f"{lab}: solver_removed_rc {rc} != serial {want}")
    if res.get("cart_stats_load", {}).get("device_allocs") != res.get("cart_stats_run", {}).get("device_allocs"):
        c_errs.append("cart: device_allocs changed")
    if res.get("cart_check_masks", {}).get("all_ok") is not True:
        c_errs.append("cart: check_stage21_masks not all_ok")
    check("dyn.cart_1to1_contract_no_bottom", len(c_errs) == 0, errors=c_errs,
          removed_counts={f"dcart_h{ch['hour']:02d}": len(ch["serial_removed_rc"]) for ch in cart["hours"]})
    # exact (wlev, mask) grouping: 7 groups for the 8 hours (h00+h08 share wlev+mask)
    groups = len({(WLEVS_16[h], k) for h, k in DYN_HOURS})
    check("dyn.tile_grouping_exact_wlev_mask", ev.exact_equal(res["dyn4_run"].get("wlev_groups"), groups)
          and ev.exact_equal(res["dyn4_run"].get("tiles_executed"), groups)
          and ev.exact_equal(res["dyn4_run"].get("wet_masks_distinct"), len(DYN_MASK_CUTS)),
          wlev_groups=res["dyn4_run"].get("wlev_groups"), tiles=res["dyn4_run"].get("tiles_executed"), expected=groups)

    # zero device allocation across distinct (wlev, mask) hours (4 & 1 streams) + unload restores
    da_errs = []
    for bname in ("dyn4", "dyn1"):
        seq = [res[f"{bname}_stats_load"], res[f"{bname}_stats_run1"], res[f"{bname}_stats_run2"]]
        if bname == "dyn4":
            seq.append(res["dyn4_stats_after_refusals"])
        if len({x["device_allocs"] for x in seq}) != 1 or len({x["device_bytes"] for x in seq}) != 1:
            da_errs.append(f"{bname}: {[(x['device_allocs'], x['device_bytes']) for x in seq]}")
    ua = res["dyn_stats_after_unload"]
    if (ua["device_allocs"], ua["device_bytes"]) != (res["stats_after_unload"]["device_allocs"], res["stats_after_unload"]["device_bytes"]):
        da_errs.append(f"unload: {ua['device_allocs']}/{ua['device_bytes']}")
    check("dyn.device_allocs_constant_and_unload_restores", len(da_errs) == 0, errors=da_errs)

    # zero-GPU check_stage21_masks (CUDA + CPU backends) == run replies == serial
    cm_errs = []
    for key_res in ("dyn_check_masks", "cpu_check_masks"):
        cm = res[key_res]
        if cm.get("all_ok") is not True or cm.get("checked") != len(DYN_MASK_CUTS):
            cm_errs.append(f"{key_res}: all_ok={cm.get('all_ok')} checked={cm.get('checked')}")
        for rr in cm.get("results", []):
            k = rr.get("label")
            hs = [h for h, kk in DYN_HOURS if kk == k]
            want = by_hour[hs[0]]["serial_removed_rc"]
            if rr.get("solver_removed_rc") != want or rr.get("ref_only_nodes") != 0 or rr.get("ok") is not True:
                cm_errs.append(f"{key_res}/{k}: removed/ref_only/ok mismatch")
            if (k == "c25s") != (rr.get("bnd_masked_skipped", 0) > 0) or rr.get("bnd_active", 0) + rr.get("bnd_masked_skipped", 0) != nb:
                cm_errs.append(f"{key_res}/{k}: bnd counts {rr.get('bnd_active')}/{rr.get('bnd_masked_skipped')}")
            rep_an = [hr["active_nodes"] for hr in replies.get(f"dyn_h{hs[0]:02d}", [])]
            if rep_an and rr.get("active_nodes") != rep_an[0]:
                cm_errs.append(f"{key_res}/{k}: active_nodes {rr.get('active_nodes')} != run {rep_an[0]}")
    cb = res["dyn_check_masks_bad"]
    if cb.get("all_ok") is not False or [r_.get("ok") for r_ in cb.get("results", [])] != [True, False] \
            or "crc32 mismatch" not in cb["results"][1].get("error", ""):
        cm_errs.append("bad-crc entry not reported per-result")
    check("dyn.check_stage21_masks_zero_gpu", len(cm_errs) == 0, errors=cm_errs[:10])

    # typed failure objects (#28 rev 2.1) on refusals; zero outputs
    want_ref = {
        "byte_gt_1": ("validation", -2, False, "> 1"),
        "bad_crc": ("validation", -2, False, "crc32 mismatch"),
        "bad_size": ("validation", -2, False, "declared"),
        "ref_only": ("refused", -4, False, "ref_only"),
        "all_boundary_masked": ("refused", -4, False, "no active boundary"),
        "smuggled_op": ("validation", -2, False, "unknown key 'op'"),
    }
    fk = ["advance_status", "code", "emax_clamp", "error", "fallback", "gpu_admitted", "hour_indices", "hour_labels",
          "non_finite", "reason", "tile_id"]
    rf_errs = []
    for cname, (code, adv, adm, sub) in want_ref.items():
        rv = res["dyn_refusals"].get(cname, {})
        f_ = rv.get("failure")
        if rv.get("ok") is not False or not isinstance(f_, dict) or sorted(f_.keys()) != fk:
            rf_errs.append(f"{cname}: bad reply {str(rv)[:200]}")
            continue
        if (f_["code"], f_["advance_status"], f_["gpu_admitted"], f_["fallback"]) != (code, adv, adm, "none") \
                or sub not in f_["reason"] or f_["error"] != rv.get("error") or f_["hour_indices"] != [1] \
                or f_["hour_labels"] != ["dyn_h01"] or f_["tile_id"] is not None or f_["non_finite"] is not False \
                or f_["emax_clamp"] != 0 or rv.get("outputs_written") != 0:
            rf_errs.append(f"{cname}: {f_} ow={rv.get('outputs_written')}"[:300])
    pf = res.get("refusals", {}).get("phase2_nonfinite_runtime", {})
    pff = pf.get("failure") or {}
    if not (pff.get("code") == "non_finite" and pff.get("advance_status") == -4 and pff.get("non_finite") is True
            and pff.get("gpu_admitted") is True and pff.get("hour_indices") == [1] and pff.get("hour_labels") == ["h01"]
            and ev.is_exact_int(pff.get("tile_id")) and pf.get("outputs_written") == 0):
        rf_errs.append(f"phase2_nonfinite_runtime: {pff} ow={pf.get('outputs_written')}"[:300])
    pt = res.get("refusals", {}).get("phase2_nonfinite_same_tile", {})
    ptf = pt.get("failure") or {}
    if not (ptf.get("code") == "non_finite" and ptf.get("advance_status") == -4 and ptf.get("non_finite") is True
            and ptf.get("gpu_admitted") is True and ptf.get("hour_indices") == [1]
            and ptf.get("hour_labels") == ["bad_nf_h1"] and ev.is_exact_int(ptf.get("tile_id"))
            and pt.get("outputs_written") == 0):
        rf_errs.append(f"phase2_nonfinite_same_tile: {ptf} ow={pt.get('outputs_written')}"[:300])
    check("dyn.typed_failure_objects", len(rf_errs) == 0 and res.get("dyn_refusal_leaked") == [],
          errors=rf_errs, leaked=res.get("dyn_refusal_leaked"))

    check("speed.b16_faster_than_16x_cli", serve_s > 0 and cli_s > serve_s,
          cuda_arch=cuda_arch, serve_b16_s=round(serve_s, 4), cli_16x_s=round(cli_s, 4), speedup=round(speedup, 2),
          serve_timing_us=r16.get("timing_us"))
    check("speed.b16_ge_3x_target", speedup >= 3.0,
          cuda_arch=cuda_arch, serve_b16_s=round(serve_s, 4), cli_16x_s=round(cli_s, 4), speedup=round(speedup, 2))

    # Receipt provenance & clean-tree bindings (Astra Review #4)
    git_head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    git_dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True).strip())
    bin_paths = {
        "swg_serve_sha256": os.path.join(build, "swg-serve"),
        "swg_serve_val_sha256": os.path.join(build, "swg-serve_val"),
        "swg_serve_prod_sha256": os.path.join(build, "swg-serve_prod"),
        "swangpu_sha256": os.path.join(build, "host", "swangpu"),
        "libswg_host_sha256": os.path.join(build, "libswg_host.so"),
    }
    binary_digests = {k: (ev.sha256_file(p) if os.path.isfile(p) else "") for k, p in bin_paths.items()}
    binary_digests["oracle_sha256"] = info.get("serial_exe_sha256", "")
    check("receipt.provenance_and_clean_tree",
          len(git_head) == 40 and all(c in "0123456789abcdef" for c in git_head)
          and git_dirty is False
          and cuda_arch.startswith("sm_")
          and all(ev.is_hex64(v) for v in binary_digests.values()),
          git_head=git_head, git_dirty=git_dirty, cuda_arch=cuda_arch, binary_digests=binary_digests)

    verdict = "PASS" if all(c["pass"] is True for c in checks) else "FAIL"
    gate_doc = {
        "gate": "m2-stage21-serve",
        "verdict": verdict,
        "ok": verdict == "PASS",
        "passed": sum(1 for c in checks if c["pass"]),
        "total": len(checks),
        "git_head": git_head,
        "git_dirty": git_dirty,
        "cuda_arch": cuda_arch,
        "device": res["hello_initial"].get("device", ""),
        "build_id": res["hello_initial"].get("build", ""),
        "binary_digests": binary_digests,
        "speed_measured": {
            "label": "[M]",
            "cuda_arch": cuda_arch,
            "b16_run_stage21_warm_s": round(serve_s, 4),
            "b16_swangpu_cli_16x_s": round(cli_s, 4),
            "speedup_vs_cli": round(speedup, 2),
            "per_hour_s": round(serve_s / 16.0, 4),
            "projected_168h_1basin_s": round(serve_s * 168.0 / 16.0, 2),
        },
        "checks": checks,
    }
    ev.atomic_dump_json(gate_doc, a.out)
    print(f"[score] verdict={verdict} ({gate_doc['passed']}/{gate_doc['total']} checks), "
          f"B=16 serve={serve_s:.3f}s vs 16x CLI={cli_s:.3f}s ({speedup:.2f}x)")
    if verdict != "PASS":
        for c in checks:
            if not c["pass"]:
                print(f"  FAIL: {c['name']}: {c}")
    return 0 if verdict == "PASS" else 1


def prune(a):
    kit = os.path.abspath(a.kit)
    for sub in ("assets", "caps", "winds", "spcs", "ref", "decks", "out", "work"):
        p = os.path.join(kit, sub)
        if os.path.isdir(p) and not os.path.islink(p):
            shutil.rmtree(p)
    return 0


def default_serial_exe():
    cand = os.path.join(ROOT, "oracle", "build", "serial", "swan.exe")
    if os.path.isfile(cand):
        return cand
    try:
        gd = subprocess.check_output(["git", "rev-parse", "--git-common-dir"], cwd=ROOT, text=True).strip()
        main_root = os.path.abspath(os.path.join(ROOT, gd, ".."))
        cand2 = os.path.join(main_root, "oracle", "build", "serial", "swan.exe")
        if os.path.isfile(cand2):
            return cand2
    except Exception:
        pass
    return cand


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("stage")
    p.add_argument("--kit", required=True)
    p.add_argument("--build", required=True)
    p.add_argument("--serial-exe", default=default_serial_exe())
    p = sp.add_parser("drive")
    p.add_argument("--kit", required=True)
    p.add_argument("--build", required=True)
    p.add_argument("--result", required=True)
    p = sp.add_parser("score")
    p.add_argument("--kit", required=True)
    p.add_argument("--build", required=True)
    p.add_argument("--result", required=True)
    p.add_argument("--out", required=True)
    p = sp.add_parser("prune")
    p.add_argument("--kit", required=True)
    args = ap.parse_args()
    if args.cmd == "stage":
        sys.exit(stage(args))
    if args.cmd == "drive":
        sys.exit(drive(args))
    if args.cmd == "score":
        sys.exit(score(args))
    if args.cmd == "prune":
        sys.exit(prune(args))


if __name__ == "__main__":
    main()
