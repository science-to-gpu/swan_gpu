#!/usr/bin/env python3
"""Record-by-record bitwise diff of two SWGSP files (debug aid): spdiff.py A.swgsp B.swgsp"""
import os, sys
from collections import Counter
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tools"))
import numpy as np
from swgio import SwgspFile

a, b = SwgspFile(sys.argv[1]), SwgspFile(sys.argv[2])
if len(a.records) != len(b.records):
    print(f"record counts differ: {len(a.records)} vs {len(b.records)}")
c, ex = Counter(), {}
for ra, rb in zip(a.records, b.records):
    if ra.name != rb.name or ra.key != rb.key:
        print("structure differs at", ra, rb)
        break
    if ra.nbytes != rb.nbytes or not np.array_equal(ra.raw(), rb.raw()):
        c[ra.name] += 1
        if ra.name not in ex and ra.nbytes == rb.nbytes:
            x, y = np.ravel(np.asarray(ra.data())), np.ravel(np.asarray(rb.data()))
            w = np.flatnonzero(x != y) if x.dtype != np.float32 else np.flatnonzero(x.view(np.uint32) != y.view(np.uint32))
            ex[ra.name] = (ra.key, ra.shape, f"{len(w)} elements differ, first at {w[:8].tolist()}", x[w[:3]], y[w[:3]])
print("differing records by name:", dict(c))
for k, v in ex.items():
    print(" ", k, *v)
