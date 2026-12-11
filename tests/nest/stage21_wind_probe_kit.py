#!/usr/bin/env python3
"""lane stage21-h115-fix (D-S21-H115): INPGRID WIND geometry probe kits for swg-serve "format": "inpgrid".

Derives a probe kit (same layout as stage21_kit_regress.py expects) from a Stage-21 reproducer kit whose decks use
`INPGRID WIND REGULAR 0 0 0 <MXC-1> <MYC-1> <DX> <DY>` (INPGRID WIND == CGRID), changing ONLY the wind input grid (and
for `spherical` the coordinate system), so that SWAN 41.51's own SWRBC/SVALQI must interpolate:

  rotated    INPGRID WIND rotated by 5 deg about the CGRID origin (same wind file; COSWC/SINWC != 1/0, nodes outside
             the rotated grid get ZERO = 0 wind)
  offset     INPGRID WIND shifted (-7.3, +3.1) with coarser spacing 9.1 x 9.2 (301 x 291 nodes, values sampled from the
             source wind), custom EXCEPTION 99 in input column 1 (SVALQI re-weighting by SUMWREG)
  spherical  COORDINATES SPHERICAL: CGRID/INPGRID BOTTOM in degrees (1 m -> 1e-5 deg), INPGRID WIND offset/coarser in
             degrees with EXCEPTION 99, boundary spectra headers LOCATIONS -> LONLAT, BOUNDSPEC [len] in degrees;
             no wet_mask (hour deck uses the unmasked base bottom)

Output <out>/: capsule/ (base deck inputs, ready for a swangpu_val capture), export/decks/<h>/ (hour deck + case.json
with "format": "inpgrid" + wind.inpgrid.f32 = the float32 values SWAN's READINP reads from wind.dat), cpu_swan/<h>/
(hour deck copy for the serial SWAN 41.51 reference run; child.mat is produced by running swan.exe there).

usage: stage21_wind_probe_kit.py --kit SRC_KIT --out DIR --variant rotated|offset|spherical [--hour h115]
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import struct
import sys
import zlib
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "lib"))
import swg_evidence as ev  # noqa: E402

EXC = 99.0


def f32_exact(tok: str) -> float:
    """Correctly rounded decimal -> binary32 (what gfortran's list-directed READ of a REAL does), ties to even."""
    q = Fraction(tok)
    d = float(q)
    c = struct.unpack("<f", struct.pack("<f", d))[0]
    best = None
    bits = struct.unpack("<I", struct.pack("<f", c))[0]
    for b in (bits - 1, bits, bits + 1):
        if b < 0 or b > 0xFFFFFFFF:
            continue
        v = struct.unpack("<f", struct.pack("<I", b & 0xFFFFFFFF))[0]
        if v != v or v in (float("inf"), float("-inf")):
            continue
        err = abs(Fraction(v) - q)
        if best is None or err < best[0] or (err == best[0] and (b & 1) == 0):
            best = (err, v)
    v = best[1]
    if v == 0.0 and tok.strip().startswith("-"):
        v = -0.0
    return v


def read_wind(path: Path, mx: int, my: int) -> tuple[list[float], list[float]]:
    toks = path.read_text().split()
    n = mx * my
    if len(toks) != 2 * n:
        raise ValueError(f"{path}: {len(toks)} tokens != 2*{mx}*{my}")
    vals = [f32_exact(t) for t in toks]
    return vals[:n], vals[n:]


def fmt32(v: float) -> str:
    return "%.9g" % v  # 9 significant digits round-trip binary32; '-0' keeps the sign


def write_wind(path: Path, f32: Path, u: list[float], v: list[float], mx: int) -> None:
    lines = []
    for arr in (u, v):
        for j in range(0, len(arr), mx):
            lines.append(" ".join(fmt32(x) for x in arr[j:j + mx]))
    path.write_text("\n".join(lines) + "\n")
    back_u, back_v = read_wind(path, mx, len(u) // mx)
    if struct.pack(f"<{len(u)}f", *u) != struct.pack(f"<{len(u)}f", *back_u) or \
            struct.pack(f"<{len(v)}f", *v) != struct.pack(f"<{len(v)}f", *back_v):
        raise AssertionError(f"{path}: decimal text does not round-trip binary32")
    f32.write_bytes(struct.pack(f"<{len(u)}f", *u) + struct.pack(f"<{len(v)}f", *v))


def sample(u: list[float], v: list[float], mxs: int, mys: int, x0: float, y0: float, dx: float, dy: float,
           mxn: int, myn: int, ds: float) -> tuple[list[float], list[float]]:
    """Nearest source node (source spacing ds, origin 0) of every new node; column 0 = EXCEPTION."""
    nu, nv = [], []
    for j in range(myn):
        for i in range(mxn):
            if i == 0:
                nu.append(EXC)
                nv.append(EXC)
                continue
            si = min(max(int(round((x0 + i * dx) / ds)), 0), mxs - 1)
            sj = min(max(int(round((y0 + j * dy) / ds)), 0), mys - 1)
            nu.append(u[si + sj * mxs])
            nv.append(v[si + sj * mxs])
    return nu, nv


def parse_deck(text: str) -> dict:
    m = re.search(r"^CGRID REGULAR (\S+) (\S+) (\S+) (\S+) (\S+) (\d+) (\d+) ", text, re.M)
    w = re.search(r"^INPGRID WIND REGULAR (\S+) (\S+) (\S+) (\d+) (\d+) (\S+) (\S+)\s*$", text, re.M)
    if not m or not w:
        raise ValueError("deck without CGRID REGULAR / INPGRID WIND REGULAR")
    mxc, myc = int(m.group(6)), int(m.group(7))
    if [float(x) for x in w.group(1, 2, 3)] != [0.0, 0.0, 0.0] or (int(w.group(4)), int(w.group(5))) != (mxc, myc):
        raise ValueError("source INPGRID WIND is not == CGRID")
    return {"mxc": mxc, "myc": myc, "ds": float(w.group(6)), "mxg": mxc + 1, "myg": myc + 1}


def transform_deck(text: str, variant: str, g: dict) -> str:
    wline = re.search(r"^INPGRID WIND REGULAR .*$", text, re.M).group(0)
    if variant == "rotated":
        return text.replace(wline, f"INPGRID WIND REGULAR 0 0 5 {g['mxc']} {g['myc']} {g['ds']:g} {g['ds']:g}")
    if variant == "offset":
        return text.replace(wline, "INPGRID WIND REGULAR -7.3 3.1 0 300 290 9.1 9.2 EXCEPTION 99.")
    # spherical: 1 m -> 1e-5 deg about (-16.75, 28.05)
    text = text.replace("COORDINATES CARTESIAN", "COORDINATES SPHERICAL")
    c = re.search(r"^CGRID REGULAR (\S+) (\S+) (\S+) (\S+) (\S+) (.*)$", text, re.M)
    xl, yl = float(c.group(4)) * 1e-5, float(c.group(5)) * 1e-5
    text = text.replace(c.group(0), f"CGRID REGULAR -16.75 28.05 0 {xl:.5f} {yl:.5f} {c.group(6)}")
    b = re.search(r"^INPGRID BOTTOM REGULAR (\S+) (\S+) (\S+) (\d+) (\d+) (\S+) (\S+)(.*)$", text, re.M)
    text = text.replace(b.group(0), f"INPGRID BOTTOM REGULAR -16.75 28.05 0 {b.group(4)} {b.group(5)} "
                                    f"{float(b.group(6)) * 1e-5:.5f} {float(b.group(7)) * 1e-5:.5f}{b.group(8)}")
    text = text.replace(wline, "INPGRID WIND REGULAR -16.750073 28.050031 0 300 290 0.000091 0.000092 EXCEPTION 99.")
    # BOUNDSPEC ... VARIABLE FILE  <len> 'file' <seq> : [len] along the segment in degrees for spherical coordinates
    return re.sub(r"^(\s+)(\d+\.\d+) ('edge-[^']+\.spc' \d+)", lambda mm: f"{mm.group(1)}{float(mm.group(2)) * 1e-5:.5f} "
                  f"{mm.group(3)}", text, flags=re.M)


def lonlat_spc(src: Path, dst: Path) -> None:
    t = src.read_text()
    if not t.startswith("SWAN 1\nLOCATIONS\n1\n"):
        raise ValueError(f"{src}: unexpected spectrum header")
    lines = t.split("\n")
    x, y = (float(z) for z in lines[3].split())
    lines[1] = "LONLAT"
    lines[3] = f"{-16.75 + x * 1e-5:.6f} {28.05 + y * 1e-5:.6f}"
    dst.write_text("\n".join(lines))


def build_dir(src: Path, dst: Path, variant: str, g: dict, keep_bottom_from: Path | None) -> dict:
    dst.mkdir(parents=True)
    for p in sorted(src.iterdir()):
        if p.name in ("INPUT", "wind.dat", "case.json", "wind.grid.f32", "u10.npy", "v10.npy") or not p.is_file():
            continue
        if p.suffix not in (".spc", ".bot", ".u8") and p.name != "swaninit":
            continue
        if variant == "spherical" and p.suffix == ".spc":
            lonlat_spc(p, dst / p.name)
        elif variant == "spherical" and p.suffix == ".u8":
            continue
        else:
            shutil.copyfile(p, dst / p.name)
    if keep_bottom_from is not None:
        shutil.copyfile(keep_bottom_from / "bottom.bot", dst / "bottom.bot")
    (dst / "INPUT").write_text(transform_deck((src / "INPUT").read_text(), variant, g))
    u, v = read_wind(src / "wind.dat", g["mxg"], g["myg"])
    if variant == "rotated":
        nu, nv, mxn = u, v, g["mxg"]
    else:
        nu, nv = sample(u, v, g["mxg"], g["myg"], -7.3, 3.1, 9.1, 9.2, 301, 291, g["ds"])
        mxn = 301
    write_wind(dst / "wind.dat", dst / "wind.inpgrid.f32", nu, nv, mxn)
    return {"mxg": mxn, "myg": len(nu) // mxn}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kit", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--variant", required=True, choices=("rotated", "offset", "spherical"))
    ap.add_argument("--hour", default="h115")
    a = ap.parse_args()
    kit, out = Path(a.kit).resolve(), Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    h = a.hour
    src_h = kit / "export/decks" / h
    g = parse_deck((src_h / "INPUT").read_text())
    base_bottom = kit / "capsule" if a.variant == "spherical" else None
    gb = build_dir(kit / "capsule", out / "capsule", a.variant, g, None)
    gh = build_dir(src_h, out / "export/decks" / h, a.variant, g, base_bottom)
    case = ev.load_strict(str(src_h / "case.json"))
    tp = case["transport_payload"]
    deck = out / "export/decks" / h
    wb = (deck / "wind.inpgrid.f32").read_bytes()
    tp["wind"] = {"format": "inpgrid", "path": str(deck / "wind.inpgrid.f32"), "bytes": len(wb),
                  "crc32": f"{zlib.crc32(wb) & 0xFFFFFFFF:08x}"}
    paths = [str(deck / Path(p).name) for p in tp["bnd"]["spc_paths"]]
    tp["bnd"] = {"spc_paths": paths,
                 "crc32s": [f"{zlib.crc32(Path(p).read_bytes()) & 0xFFFFFFFF:08x}" for p in paths]}
    if a.variant == "spherical":
        tp.pop("wet_mask", None)
    else:
        mb = (deck / "wet_mask.u8").read_bytes()
        tp["wet_mask"] = {"path": str(deck / "wet_mask.u8"), "bytes": len(mb),
                          "crc32": f"{zlib.crc32(mb) & 0xFFFFFFFF:08x}"}
    (deck / "case.json").write_text(json.dumps({"basin": "probe-" + a.variant, "variant": a.variant,
                                                "source_kit": str(kit), "hour": h, "wind_grid": gh,
                                                "transport_payload": tp}, indent=1) + "\n")
    ref = out / "cpu_swan" / h
    shutil.copytree(deck, ref, ignore=shutil.ignore_patterns("case.json", "*.f32"))
    print(json.dumps({"out": str(out), "variant": a.variant, "base_wind_grid": gb, "hour_wind_grid": gh}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
