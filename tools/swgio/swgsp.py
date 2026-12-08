"""Reader for SWGSP v1 savepoint files (format: oracle/tools/swgsp.ftn90 header comment).

A file is a sequence of self-describing records.  The reader indexes the headers once (payloads are
memory-mapped on demand) and refuses anything it does not understand: bad magic, unknown version or dtype,
payload size that does not match the shape, a gap in the sequence numbers, a truncated tail.
"""
import os
import sys
import json
from collections import Counter, OrderedDict

import numpy as np

HDR = np.dtype([("magic", "S4"), ("version", "<i4"), ("name", "S32"), ("dtype", "<i4"), ("elsize", "<i4"),
                ("rank", "<i4"), ("shape", "<i4", (3,)), ("key", "<i4", (8,)), ("seq", "<i8"),
                ("nbytes", "<i8")])
assert HDR.itemsize == 112
CLASS_NAMES = {0: "solve", 1: "state", 2: "point", 3: "visit", 4: "log", 5: "options"}
_NP = {(1, 4): "<i4", (1, 8): "<i8", (2, 4): "<f4", (2, 8): "<f8", (3, 4): "<i4", (3, 8): "<i8", (4, 1): "S1"}


class SwgspError(Exception):
    pass


class Record:
    __slots__ = ("f", "idx", "name", "dtype", "elsize", "shape", "isolve", "it", "iter", "sweep", "ix", "iy",
                 "rank", "cls", "seq", "offset", "nbytes")

    def __repr__(self):
        return (f"<{self.name} {self.shape} solve={self.isolve} it={self.it} iter={self.iter} sweep={self.sweep} "
                f"task=({self.ix},{self.iy}) rank={self.rank} class={CLASS_NAMES.get(self.cls, self.cls)}>")

    @property
    def key(self):
        return (self.isolve, self.it, self.iter, self.sweep, self.ix, self.iy, self.rank)

    def raw(self):
        """Payload bytes as a read-only uint8 view (for bitwise comparison and hashing)."""
        return np.memmap(self.f.path, dtype=np.uint8, mode="r", offset=self.offset, shape=(self.nbytes,))

    def data(self):
        """Payload with its Fortran shape (first index fastest).  Logicals -> bool, characters -> str."""
        if self.dtype == 4:
            return bytes(self.raw()).decode("latin-1")
        a = np.memmap(self.f.path, dtype=_NP[(self.dtype, self.elsize)], mode="r", offset=self.offset,
                      shape=tuple(self.shape), order="F")
        if self.dtype == 3:
            return np.asarray(a) != 0
        return a


class SwgspFile:
    def __init__(self, path):
        self.path = path
        self.records = []
        self._scan()
        self._byname = {}
        for r in self.records:
            self._byname.setdefault(r.name, []).append(r)

    # ---- low level -----------------------------------------------------------------------------
    def _scan(self):
        size = os.path.getsize(self.path)
        off, expect = 0, 1
        with open(self.path, "rb") as fh:
            while off < size:
                if size - off < HDR.itemsize:
                    raise SwgspError(f"{self.path}: truncated header at byte {off}")
                fh.seek(off)
                h = np.frombuffer(fh.read(HDR.itemsize), dtype=HDR)[0]
                if h["magic"] != b"SWGR":
                    raise SwgspError(f"{self.path}: bad magic at byte {off}")
                if h["version"] != 1:
                    raise SwgspError(f"{self.path}: unsupported format version {h['version']}")
                dt, es, rank = int(h["dtype"]), int(h["elsize"]), int(h["rank"])
                if (dt, es) not in _NP or not 1 <= rank <= 3:
                    raise SwgspError(f"{self.path}: unknown dtype/elsize/rank {dt}/{es}/{rank} at byte {off}")
                shape = [int(x) for x in h["shape"]]
                n = es * shape[0] * shape[1] * shape[2]
                if n != int(h["nbytes"]) or min(shape) < 0:
                    raise SwgspError(f"{self.path}: payload size does not match shape at byte {off}")
                if int(h["seq"]) != expect:
                    raise SwgspError(f"{self.path}: sequence gap at byte {off}: {int(h['seq'])} != {expect}")
                if off + HDR.itemsize + n > size:
                    raise SwgspError(f"{self.path}: truncated payload of record {expect} at byte {off}")
                r = Record()
                r.f, r.idx = self, len(self.records)
                r.name = h["name"].decode("latin-1").rstrip()
                r.dtype, r.elsize = dt, es
                r.shape = tuple(shape[:rank]) if dt != 4 else (shape[0],)
                k = [int(x) for x in h["key"]]
                r.isolve, r.it, r.iter, r.sweep, r.ix, r.iy, r.rank, r.cls = k
                r.seq, r.offset, r.nbytes = expect, off + HDR.itemsize, n
                self.records.append(r)
                off += HDR.itemsize + n
                expect += 1
        if not self.records or self.records[0].name != "file.header":
            raise SwgspError(f"{self.path}: no file.header record")
        fh0 = np.ravel(self.records[0].data())
        self.format_version, self.real_bytes, self.int_bytes, self.logical_bytes = (int(x) for x in fh0)

    # ---- queries -------------------------------------------------------------------------------
    def find(self, name=None, **key):
        """Records by exact name (or prefix ending in '*') and key fields (isolve, it, iter, sweep, ix, iy, rank, cls)."""
        if name is None:
            cand = self.records
        elif name.endswith("*"):
            cand = [r for r in self.records if r.name.startswith(name[:-1])]
        else:
            cand = self._byname.get(name, [])
        return [r for r in cand if all(getattr(r, k) == v for k, v in key.items())]

    def one(self, name, **key):
        rs = self.find(name, **key)
        if len(rs) != 1:
            raise SwgspError(f"{self.path}: expected one record {name} {key}, found {len(rs)}")
        return rs[0]

    def names(self):
        return list(self._byname)

    def census(self):
        """Record counts per name and per class, total payload bytes."""
        c = Counter(r.name for r in self.records)
        cls = Counter(CLASS_NAMES.get(r.cls, str(r.cls)) for r in self.records)
        return {"records": len(self.records), "by_class": dict(sorted(cls.items())),
                "by_name": dict(sorted(c.items())), "payload_bytes": int(sum(r.nbytes for r in self.records)),
                "real_bytes": self.real_bytes}

    def _table(self, base, isolve=1):
        names = self.one(base + ".names", isolve=isolve).data().split(",")
        rec = {"solve.dims": "solve.dims", "solve.compda": "solve.compda.cols"}[base]
        vals = [int(x) for x in np.ravel(self.one(rec, isolve=isolve).data())]
        return OrderedDict(zip(names, vals))

    def dims(self, isolve=1):
        return self._table("solve.dims", isolve)

    def compda_cols(self, isolve=1):
        """COMPDA column name -> 1-based Fortran column (0/negative = not allocated in this run)."""
        return self._table("solve.compda", isolve)

    def swmatr_cols(self, isolve=1):
        names = self.one("solve.swmatr.names", isolve=isolve).data().split(",")
        return OrderedDict(zip(names, (int(x) for x in np.ravel(self.one("solve.swmatr.cols", isolve=isolve).data()))))

    def options(self, iter, isolve=1):
        names = self.one("iter.opt.names", isolve=isolve).data().split(",")
        return OrderedDict(zip(names, (int(x) for x in np.ravel(self.one("iter.opt", isolve=isolve, iter=iter).data()))))

    def iterations(self, isolve=1):
        return sorted({r.iter for r in self.find("iter.log", isolve=isolve)})

    def visits(self, iter, sweep, isolve=1):
        """Serial visitation order of a sweep: int array (ntask, 2) of (ix, iy) [mesh: (ivert, 0)]; row = rank-1."""
        rs = self.find("visit", isolve=isolve, iter=iter, sweep=sweep)
        if len(rs) != 1:
            raise SwgspError(f"visit record missing/duplicated for iter={iter} sweep={sweep}")
        return np.asarray(rs[0].data()).T

    def state(self, iter, sweep=0, isolve=1):
        """Full state after a sweep (sweep=1..4) or at the end of an iteration (sweep=0): dict of arrays."""
        pre = "sweep." if sweep else "iter."
        out = {}
        for r in self.find(pre + "*", isolve=isolve, iter=iter, sweep=sweep, cls=1):
            out[r.name[len(pre):]] = r.data()
        if not out:
            raise SwgspError(f"no state records for iter={iter} sweep={sweep}")
        return out

    def task(self, iter, sweep, ix, iy, isolve=1):
        """All point-phase records of one task in file order: list of (name, array)."""
        return [(r.name, r.data()) for r in self.find(None, isolve=isolve, iter=iter, sweep=sweep, ix=ix, iy=iy,
                                                      cls=2)]

    def tasks(self, isolve=1):
        """Keys (iter, sweep, ix, iy, rank) of all tasks that carry point-phase records."""
        return sorted({(r.iter, r.sweep, r.ix, r.iy, r.rank) for r in self.find("pt.entry.stencil", isolve=isolve)})


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) < 2 or argv[0] not in ("info", "census", "list"):
        sys.exit("usage: python -m swgio {info|census|list} <file.swgsp>")
    f = SwgspFile(argv[1])
    if argv[0] == "census":
        print(json.dumps(f.census(), indent=1))
    elif argv[0] == "list":
        for r in f.records:
            print(r.seq, r)
    else:
        c = f.census()
        print(f"{argv[1]}: {c['records']} records, {c['payload_bytes']/1e6:.1f} MB payload, REAL*{f.real_bytes}")
        print(" dims:", dict(f.dims()))
        print(" iterations:", f.iterations())
        print(" by class:", c["by_class"])
        print(" point tasks:", len(f.tasks()))


if __name__ == "__main__":
    main()
