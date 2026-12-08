#!/usr/bin/env python3
"""Independent reader of the capsule format v1 (src/capsule/capsule.h), written from the format
description only: standard library, zlib.crc32. Verifies magic, version, byte order, every record
checksum, canonical padding and the trailer, then prints a JSON summary (entries by class, the
structured visitation metadata, dimensions, state CRC). Exit 0 = valid, 1 = invalid.
Usage: capsule_check.py <capsule>"""
import json
import struct
import sys
import zlib

DTYPE = {1: ("i32", "<i4", 4), 2: ("f32", "<f4", 4), 3: ("f64", "<f8", 8), 4: ("logical", "<i4", 4), 5: ("char", None, 1), 6: ("i64", "<i8", 8)}
CLASS = {1: "case", 2: "step", 3: "state", 4: "meta"}


def fail(msg):
    print(json.dumps({"valid": False, "error": msg}))
    sys.exit(1)


def main(path):
    data = open(path, "rb").read()
    if data[:8] != b"SWGCAPS1":
        fail("magic")
    version, order = struct.unpack_from("<II", data, 8)
    if version != 1 or order != 0x01020304:
        fail("version/byte order")
    off, entries, crcs = 16, {}, b""
    while True:
        if data[off:off + 8] == b"SWGCEND1":
            break
        if len(data) - off < 120:
            fail("truncated")
        rec0 = off
        magic, klass, dtype, rank = struct.unpack_from("<IIII", data, off)
        if magic != 0x43455253:
            fail("record magic at %d" % off)
        shape = struct.unpack_from("<4q", data, off + 16)
        lbound = struct.unpack_from("<4q", data, off + 48)
        count, nbytes, flags, name_len, unit_len, reserved, sentinel = struct.unpack_from("<QQIIIIq", data, off + 80)
        off += 120
        name = data[off:off + name_len].decode("ascii")
        unit = data[off + name_len:off + name_len + unit_len].decode("ascii")
        pad = (8 - (name_len + unit_len) % 8) % 8
        if any(data[off + name_len + unit_len:off + name_len + unit_len + pad]) or reserved != 0 or flags > 1:
            fail("non-canonical header of " + name)
        off += name_len + unit_len + pad
        if dtype not in DTYPE or klass not in CLASS or name in entries:
            fail("bad dtype/class/duplicate: " + name)
        n = 1
        for i in range(rank):
            n *= shape[i]
        if n != count or count * DTYPE[dtype][2] != nbytes or any(s != 1 for s in shape[rank:]) or any(b != 1 for b in lbound[rank:]):
            fail("extent of " + name)
        payload = data[off:off + nbytes]
        ppad = (8 - nbytes % 8) % 8
        if len(payload) != nbytes or any(data[off + nbytes:off + nbytes + ppad]):
            fail("payload of " + name)
        off += nbytes + ppad
        crc, zero = struct.unpack_from("<II", data, off)
        if zero != 0 or zlib.crc32(data[rec0:off]) != crc:
            fail("checksum of " + name)
        off += 8
        crcs += struct.pack("<I", crc)
        entries[name] = dict(klass=CLASS[klass], dtype=DTYPE[dtype][0], rank=rank, shape=list(shape[:rank]), unit=unit,
                             sentinel=sentinel if flags else None, payload=payload, fmt=DTYPE[dtype][1])
    nrec, total = struct.unpack_from("<II", data, off + 8)
    if nrec != len(entries) or total != zlib.crc32(crcs) or off + 16 != len(data):
        fail("trailer")

    def values(name):
        e = entries[name]
        if e["fmt"] is None:
            return e["payload"].decode("ascii")
        n = len(e["payload"]) // int(e["fmt"][2])
        v = list(struct.unpack("<%d%s" % (n, {"<i4": "i", "<f4": "f", "<f8": "d", "<i8": "q"}[e["fmt"]]), e["payload"]))
        return v[0] if e["rank"] == 0 else v

    state_crc = 0
    for name, e in entries.items():  # dicts keep file order
        if e["klass"] == "state":
            state_crc = zlib.crc32(e["payload"], zlib.crc32(name.encode("ascii"), state_crc))
    out = {"valid": True, "id": "%08x" % total, "records": nrec, "bytes": len(data),
           "by_class": {c: sum(1 for e in entries.values() if e["klass"] == c) for c in CLASS.values()},
           "state_crc": "%08x" % state_crc,
           "scalars": {k: values(k) for k in ("OPTG", "MXC", "MYC", "MCGRD", "MDC", "MSC", "MCMVAR", "KREPTX", "ONED", "PROPSC", "JHS", "SWEEP.COUNT") if k in entries},
           "sweeps": {k: values(k) for k in entries if k.startswith("SWEEP.") and k != "SWEEP.COUNT"},
           "shapes": {k: entries[k]["shape"] for k in ("AC2", "AC1", "COMPDA", "KGRPNT", "XCGRID", "SPCSIG", "SPCDIR") if k in entries},
           "meta": {k: values(k) for k, e in entries.items() if e["klass"] == "meta"}}
    if "KGRPNT" in entries:
        kg = values("KGRPNT")
        out["kgrpnt"] = {"sentinel": entries["KGRPNT"]["sentinel"], "min": min(kg), "max": max(kg), "slot1_points": sum(1 for k in kg if k == 1)}
    print(json.dumps(out))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: capsule_check.py <capsule>")
    main(sys.argv[1])
