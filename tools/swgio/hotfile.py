"""Reader for SWAN 41.51 unformatted hotfiles (HOTFILE 'name' UNFORMATTED; swanpre1.ftn:6763 BACKUP).

The unformatted hotfile carries the final action density in full precision and is the bit-preserving
payload of the parity proof and of free-run comparisons.  gfortran sequential records: 4-byte length
markers before and after each record.
"""
import struct

import numpy as np


class _Recs:
    def __init__(self, path):
        self.b = np.memmap(path, dtype=np.uint8, mode="r")
        self.o = 0

    def next(self):
        if self.o + 4 > self.b.size:
            raise ValueError("hotfile: truncated record marker")
        n = struct.unpack("<i", self.b[self.o:self.o + 4].tobytes())[0]
        if n < 0 or self.o + 8 + n > self.b.size:
            raise ValueError("hotfile: bad record length")
        payload = self.b[self.o + 4:self.o + 4 + n]
        n2 = struct.unpack("<i", self.b[self.o + 4 + n:self.o + 8 + n].tobytes())[0]
        if n2 != n:
            raise ValueError("hotfile: record markers disagree")
        self.o += 8 + n
        return payload

    def done(self):
        return self.o == self.b.size


def read_hotfile(path):
    """Return dict: version, projid, nstatm, optg, mxc, myc (or nverts), x, y, freq, dir, index, ac2.

    ac2 has shape (mdc, msc, npoints) in the file's real kind; for a structured grid `index` is the
    (mxc, myc) array of SWAN grid indices (KGRPNT; 1 = no active point) and point p of ac2 belongs to the
    p-th location with index /= 1 in file order (IX outer, IY inner); for a mesh, point = vertex.
    """
    r = _Recs(path)
    out = {"version": r.next().tobytes().decode("latin-1").strip()}
    out["projid"] = r.next().tobytes().decode("latin-1").strip()
    out["nstatm"] = int(np.frombuffer(r.next(), "<i4")[0])
    if out["nstatm"] == 1:
        out["itmopt"] = int(np.frombuffer(r.next(), "<i4")[0])
    out["optg"] = optg = int(np.frombuffer(r.next(), "<i4")[0])
    if optg != 5:
        n, mxc, myc = (int(x) for x in np.frombuffer(r.next(), "<i4"))
        out["mxc"], out["myc"] = mxc, myc
    else:
        n = int(np.frombuffer(r.next(), "<i4")[0])
        out["nverts"] = n
    first = r.next()
    rk = "<f4" if first.size == 8 else "<f8"
    xy = np.empty((n, 2), rk)
    xy[0] = np.frombuffer(first, rk)
    for i in range(1, n):
        xy[i] = np.frombuffer(r.next(), rk)
    out["x"], out["y"], out["real"] = xy[:, 0].copy(), xy[:, 1].copy(), rk
    msc = int(np.frombuffer(r.next(), "<i4")[0])
    out["freq"] = np.array([np.frombuffer(r.next(), rk)[0] for _ in range(msc)])
    mdc = int(np.frombuffer(r.next(), "<i4")[0])
    out["dir"] = np.array([np.frombuffer(r.next(), rk)[0] for _ in range(mdc)])
    if out["nstatm"] == 1:
        out["chtime"] = r.next().tobytes().decode("latin-1")
    specs = []
    if optg != 5:
        idx = np.empty(n, "<i4")
        for i in range(n):
            idx[i] = np.frombuffer(r.next(), "<i4")[0]
            if idx[i] != 1:
                specs.append(np.frombuffer(r.next(), rk))
        out["index"] = idx.reshape(mxc, myc)
    else:
        for i in range(n):
            specs.append(np.frombuffer(r.next(), rk))
    if not r.done():
        raise ValueError("hotfile: trailing bytes")
    for s in specs:
        if s.size != mdc * msc:
            raise ValueError("hotfile: spectrum record has the wrong size")
    out["ac2"] = np.stack(specs, axis=-1).reshape(mdc, msc, len(specs), order="F") if specs else np.zeros((mdc, msc, 0), rk)
    out["mdc"], out["msc"] = mdc, msc
    return out
