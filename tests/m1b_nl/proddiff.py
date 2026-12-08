"""prod vs strict differential of two nl_v0 --dump files (lane m1b-nl-triad).
Layout: float32 [tri_ra | tri_da | out_ra | out_da] (4 x ncase*ntasks*nb) + scalars (ncase*ntasks*4: KMESPC SMEBRK URSELL BIPHAS).
Prints JSON: differing words, max |d|, max rel |d|/|ref| (|ref| > 0), max ULP distance, non-finite counts, per block."""
import json
import sys

import numpy as np


def ulp_dist(a, b):
    ia = a.view(np.int32).astype(np.int64)
    ib = b.view(np.int32).astype(np.int64)
    ia = np.where(ia < 0, -(ia & 0x7FFFFFFF), ia)
    ib = np.where(ib < 0, -(ib & 0x7FFFFFFF), ib)
    return np.abs(ia - ib)


def main(ref_path, cand_path):
    r = np.fromfile(ref_path, dtype=np.float32)
    c = np.fromfile(cand_path, dtype=np.float32)
    out = {"ref": ref_path, "cand": cand_path, "words": int(r.size)}
    if r.size != c.size:
        out["error"] = "size mismatch %d vs %d" % (r.size, c.size)
        print(json.dumps(out))
        return 1
    # scalars are 4 per instance; matrices 4 blocks of equal size m: 4*m + s = n with s = 4*m/nb -> derive from nb = 36*32 or 36*31
    blocks = {}
    for nb in (1152, 1116):
        m4 = r.size * nb / (nb + 1)  # 4*m + 4*m/nb = n  ->  4*m = n*nb/(nb+1)
        if abs(m4 - round(m4)) < 1e-6 and round(m4) % 4 == 0:
            m = int(round(m4)) // 4
            names = ["triad.IMATRA", "triad.IMATDA", "snl2.IMATRA", "snl2.IMATDA"]
            for i, nme in enumerate(names):
                blocks[nme] = (i * m, (i + 1) * m)
            blocks["scalars"] = (4 * m, r.size)
            out["nb"] = nb
            break
    if not blocks:
        blocks["all"] = (0, r.size)
    tot = 0
    res = {}
    for nme, (a, b) in blocks.items():
        x, y = r[a:b], c[a:b]
        d = x.view(np.uint32) != y.view(np.uint32)
        nd = int(d.sum())
        tot += nd
        ent = {"words": int(b - a), "differ": nd, "nonfinite_ref": int((~np.isfinite(x)).sum()), "nonfinite_cand": int((~np.isfinite(y)).sum())}
        if nd:
            xd, yd = x[d].astype(np.float64), y[d].astype(np.float64)
            ad = np.abs(xd - yd)
            nz = np.abs(xd) > 0
            ent["max_abs"] = float(ad.max())
            ent["max_rel"] = float((ad[nz] / np.abs(xd[nz])).max()) if nz.any() else None
            ent["max_ulp"] = int(ulp_dist(x[d], y[d]).max())
        res[nme] = ent
    out["blocks"] = res
    out["differ_total"] = tot
    print(json.dumps(out))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2]))
