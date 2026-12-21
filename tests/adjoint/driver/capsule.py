"""Decode the immutable SWGCAPS1 inputs used for independent driver tests."""
import struct
import zlib

import numpy as np


def read(path):
    b = path.read_bytes()
    assert b[:8] == b"SWGCAPS1"
    result = {}
    i = 16
    while b[i:i+8] != b"SWGCEND1":
        start = i
        dtype, rank = struct.unpack_from("<II", b, i+8)
        shape = struct.unpack_from("<4q", b, i+16)[:rank]
        size, _, name, unit = struct.unpack_from("<QIII", b, i+88)
        key = b[i+120:i+120+name].decode()
        i += 120+((name+unit+7) & ~7)
        if dtype != 5:
            fmt = {1: "<i4", 2: "<f4", 3: "<f8", 4: "<i4", 6: "<i8"}[dtype]
            v = np.frombuffer(b[i:i+size], fmt).reshape(shape[::-1])
            result[key] = v if rank else v.item()
        i += (size+7) & ~7
        assert zlib.crc32(b[start:i]) == struct.unpack_from("<I", b, i)[0]
        i += 8
    return result
