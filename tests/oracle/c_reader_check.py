#!/usr/bin/env python3
"""C reader vs Python reader: same record census and the same checksum over (name, key, extents, payload digest)
of every record, reading everything and reading every third payload (skip path).  A truncated copy must be
REJECTED in both modes and a copy with one corrupted magic must be REJECTED (built from the head of the file).

  c_reader_check.py <file.swgsp> [--out JSON] [--workdir DIR]
"""
import argparse, json, os, subprocess, sys, tempfile
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "tools"))
from swgio import SwgspFile  # noqa: E402

MASK = (1 << 64) - 1


def fnv(h, b):
    # FNV-1a 64 over a bytes-like; vectorised per block is not possible (sequential), so use a tight loop on chunks
    for x in bytes(b):
        h = ((h ^ x) * 1099511628211) & MASK
    return h


def digest(raw):
    n = raw.shape[0]
    with np.errstate(over="ignore"):
        w = np.frombuffer(raw[:n - n % 8], dtype="<u8")
        s = int((w * (2 * np.arange(w.size, dtype=np.uint64) + np.uint64(1))).sum(dtype=np.uint64))
        if n % 8:
            tail = int.from_bytes(bytes(raw[n - n % 8:]), "little")
            s = (s + tail * (2 * w.size + 1)) & MASK
    return s


def py_census(path, skip):
    f = SwgspFile(path)
    h, n, nb, cls = 1469598103934665603, 0, 0, [0] * 6
    for r in f.records[1:]:
        n += 1
        if skip and r.seq % 3 != 0:
            continue
        h = fnv(h, r.name.encode("latin-1"))
        h = fnv(h, np.array(list(r.key) + [r.cls], "<i4").tobytes())
        shp = list(r.shape) + [1] * (3 - len(r.shape))
        h = fnv(h, np.array(shp, "<i4").tobytes())
        h = fnv(h, digest(np.asarray(r.raw())).to_bytes(8, "little"))
        nb += r.nbytes; cls[r.cls] += 1
    return {"records": n, "payload_bytes": nb, "fnv1a": f"{h:016x}", **{f"class{i}": cls[i] for i in range(6)}}


def c_run(exe, path, skip=False):
    p = subprocess.run([exe, path] + (["skip"] if skip else []), capture_output=True, text=True)
    d = {}
    for line in p.stdout.splitlines():
        k, v = line.split(None, 1)
        d[k] = v if k in ("fnv1a",) or not v.lstrip("-").isdigit() else int(v)
    return p.returncode, d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sp")
    ap.add_argument("--out")
    ap.add_argument("--workdir", default=None)
    a = ap.parse_args()
    wd = a.workdir or tempfile.mkdtemp(prefix="swgsp_c_")
    os.makedirs(wd, exist_ok=True)
    exe = os.path.join(wd, "c_reader_test")
    cc = subprocess.run(["gcc", "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror", "-I", os.path.join(ROOT, "src", "io"),
                         os.path.join(ROOT, "tests", "oracle", "c_reader_test.c"), "-o", exe], capture_output=True, text=True)
    res = {"file": a.sp, "compiled": cc.returncode == 0, "compiler_output": cc.stderr[-400:]}
    ok = cc.returncode == 0
    if ok:
        # C++ consumers include the same header
        cxx = subprocess.run(["g++", "-std=c++17", "-fsyntax-only", "-Wall", "-x", "c++", os.path.join(ROOT, "src", "io", "swgsp_reader.h")],
                             capture_output=True, text=True)
        res["header_is_valid_cxx"] = cxx.returncode == 0
        rc, c = c_run(exe, a.sp)
        py = py_census(a.sp, False)
        rcs, cs = c_run(exe, a.sp, skip=True)
        pys = py_census(a.sp, True)
        res.update(c=c, python=py, equal=(rc == 0 and c == py), c_skip=cs, python_skip=pys, equal_skip=(rcs == 0 and cs == pys))
        # malformed copies built from the first records of the file (whole records, then cut inside the last payload)
        f = SwgspFile(a.sp)
        k = min(len(f.records) - 1, 40)
        end = f.records[k].offset + f.records[k].nbytes
        raw = open(a.sp, "rb").read(end)
        t = os.path.join(wd, "trunc.swgsp"); open(t, "wb").write(raw[:-3])
        m = os.path.join(wd, "magic.swgsp"); b = bytearray(raw); b[112 + 16] ^= 0x20; open(m, "wb").write(bytes(b))
        g = os.path.join(wd, "good.swgsp"); open(g, "wb").write(raw)
        res["accepts_whole_prefix"] = c_run(exe, g)[0] == 0 and c_run(exe, g, True)[0] == 0
        res["rejects_truncated"] = c_run(exe, t)[0] != 0
        res["rejects_truncated_when_skipping"] = c_run(exe, t, True)[0] != 0 if (k + 1) % 3 != 0 else None
        res["rejects_bad_magic"] = c_run(exe, m)[0] != 0
        for q in (t, m, g):
            os.remove(q)
        ok = (res["equal"] and res["equal_skip"] and res["header_is_valid_cxx"] and res["accepts_whole_prefix"] and res["rejects_truncated"]
              and res["rejects_truncated_when_skipping"] is not False and res["rejects_bad_magic"])
    res["verdict"] = "PASS" if ok else "FAIL"
    if a.out:
        with open(a.out, "w") as f:
            json.dump(res, f, indent=1); f.write("\n")
    print(f"[c_reader_check] {res['verdict']} records={res.get('c', {}).get('records')} equal={res.get('equal')} "
          f"equal_skip={res.get('equal_skip')} rejects truncated/truncated-skipped/magic={res.get('rejects_truncated')}/"
          f"{res.get('rejects_truncated_when_skipping')}/{res.get('rejects_bad_magic')} {res['compiler_output'][:200]}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
