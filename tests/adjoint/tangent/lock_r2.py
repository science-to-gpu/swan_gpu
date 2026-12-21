"""ADR-0009 §5 frozen bathymetry protocol. Reads geometry only, never waves or slopes."""
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import struct

LANE = Path(os.environ["SWG_DATA"]) / "diff-s0-derisk"
R = LANE / "r2"
SURF, SPOT, H = "m1b_surf", "m1b_roi_surfspot_a", "haringvliet01"
OFF = SPOT + "_off"
K = {SURF: 15, OFF: 15, SPOT: 15, H: 18}
# Zero-based x,y. Sample the sandbar, trough and inner beach alongshore.
# Paired Spot controls have identical terrain and identical perturbations.
CENTERS = {
    SURF: [(29, 8), (31, 22), (34, 15), (43, 9), (47, 21), (50, 14),
           (30, 7), (30, 23), (44, 13), (48, 8), (49, 22), (51, 16)],
    SPOT: [(35, 10), (36, 19), (35, 30), (40, 14), (43, 27), (45, 20),
           (36, 8), (36, 21), (35, 31), (44, 12), (45, 28), (46, 19)],
    H: [(39, 26), (43, 36), (40, 49), (36, 57), (56, 32), (67, 38),
        (41, 31), (45, 36), (42, 46), (39, 52), (54, 29), (64, 37)],
}
OLD = {SURF: [(30, 5), (36, 15), (10, 15)], SPOT: [(36, 20), (43, 17), (10, 20)],
       H: [(45, 44), (53, 39), (10, 44)]}


def need(ok, what):
    if not ok:
        raise ValueError(what)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def geometry(cap):
    # Capsule v1. The native runner independently verifies the capsule and CRCs.
    b = cap.read_bytes()
    i, r = 16, {}
    while b[i:i+4] == b'SREC':
        n, k, m = struct.unpack_from('<Q4xII', b, i+88)
        key = b[i+120:i+120+k].decode()
        p = (i+120+k+m+7) & -8
        if key in ('MXC', 'MYC', 'KGRPNT', 'JDP2', 'COMPDA', 'MCGRD', 'IWIND', 'IQUAD'):
            r[key] = b[p:p+n]
        i = ((p+n+7) & -8)+8
    need(b[i:i+8] == b'SWGCEND1', 'capsule')
    def integer(key):
        return struct.unpack('<i', r[key])[0]
    nx, ny, n = map(integer, ('MXC', 'MYC', 'MCGRD'))
    grid = struct.unpack('<%di' % (nx*ny), r['KGRPNT'])
    depth = struct.unpack_from('<%df' % n, r['COMPDA'], (integer('JDP2')-1)*n*4)
    return nx, ny, grid, depth, integer('IWIND'), integer('IQUAD')


def vector(depth, grid, nx, ny, center, broad):
    cx, cy = center
    v = [0.] * len(depth)
    for j, slot in enumerate(grid):
        p, x, y = slot-1, j % nx, j // nx
        if p <= 0 or depth[p] <= .26:
            continue
        r2 = (x-cx)**2+(y-cy)**2
        if broad:
            v[p] = math.exp(-.5*((x-cx)**2/6**2+(y-cy)**2/8**2))
        elif r2 < 36 and 0 < x < nx-1 and 0 < y < ny-1:
            v[p] = (1-r2/36)**3
    need(max(v) == 1, center)
    return v


def encode(v):
    return struct.pack('<%dd' % len(v), *v)


def freeze():
    data = dict(adr='057a3812f7da11e7af462e58eeb57bd152b23b38', theta='effective JDP2',
                roi='all depth > .26 m', ladder=[3, 16], loss=['sum HS', 'sum HS^2'],
                direction13='per loss, L2 normalized VJP on wet mask, excluded from coverage',
                classes=['Gaussian sigma=(6,8)', 'compact cubic radius 6, interior'], decks={})
    for deck, k in K.items():
        name = SPOT if deck == OFF else deck
        nx, ny, g, d, _, _ = geometry(LANE / f'{name}.0001.swgc')
        rows = []
        old = {(x+u, y+v) for x, y in OLD[name] for u, v in [(0, 0), (-1, 0), (-1, 1)]}
        for i, center in enumerate(CENTERS[name], 1):
            need(center not in old and center not in CENTERS[name][:i-1], center)
            v = vector(d, g, nx, ny, center, i <= 6)
            rows.append(dict(index=i, center=center, sha256=sha256(encode(v)).hexdigest()))
        data['decks'][deck] = dict(K=k, directions=rows, depth=sha256(encode(d)).hexdigest(),
                                   mask=sha256(bytes(i > 0 and x > .26 for i, x in enumerate(d))).hexdigest())
    return json.dumps(data, indent=2, allow_nan=False).encode()+b'\n'


if __name__ == '__main__':
    dest = R/'directions.json'
    blob = freeze()
    if not dest.exists():
        dest.write_bytes(blob)
    need(dest.read_bytes() == blob, 'direction lock drift')
    print(digest(dest))
