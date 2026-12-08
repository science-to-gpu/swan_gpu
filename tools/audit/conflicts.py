#!/usr/bin/env python3
"""Conflict set of the serial oracle from an access audit (design 4.1 enabling rule (a)).

  conflicts.py <audit_dir> --exe oracle/build/audit/swan.exe --case NAME --out conflicts.json [--report FILE]

<audit_dir> holds the files written by the `audit` oracle variant (oracle/tools/swg_audit_rt.c) with
SWG_AUDIT=1.  Every recorded access row is

    kind 0  READ  of a version produced by segment P        read-after-write   P -> this
    kind 1  WRITE over a version produced by segment P      write-after-write  P -> this
    kind 2  WRITE over a version READ by task P this sweep  write-after-read   P -> this

where a segment is one point task (SWOMPU call) or a stretch of master code.  The tool reduces the rows to a
CONFLICT SET: one entry per (edge kind, consumer kind, location, location offset, producer kind, producer
time, producer offset, level order) and classifies EVERY entry:

  schedule = free        no ordering constraint inside a sweep
             level-ok    ordering constraint that the anti-diagonal level schedule preserves
                         (the other task lies in an earlier level of the consumer's sweep)
             HAZARD-race / HAZARD-inversion
                         the other task lies in the same / a later level: a level schedule would run it
                         concurrently / afterwards although the serial oracle runs it before
             privatise   scratch storage written by every task before it is read: must be per-task
             REVIEW      shared storage whose final value depends on the task order
             CANDIDATE   undefined value (read of a word never written / left by an earlier call)
             barrier     master code: ordered against all tasks by the sweep barrier
             mesh-n/a    unstructured sweep (no level schedule assessed here)

Offsets are given in SWEEP COORDINATES of the consumer: (a, b) = (sx*(ix_other - ix), sy*(iy_other - iy))
with (sx, sy) = (+,+), (-,+), (-,-), (+,-) for sweep 1..4, so a < 0 / b < 0 is upwind.  The level of a task
is sx*ix + sy*iy.  An entry is not classified by a list of known names: the rules below are total, and the
tool fails (exit 2) if a row falls through.
"""
import argparse, collections, json, os, subprocess, sys
from collections import defaultdict
import numpy as np

ENT = np.dtype([("seg", "<i4"), ("prod", "<i4"), ("rw", "u1"), ("cls", "u1"), ("region", "<u2"), ("lo", "<i4"),
                ("hi", "<i4"), ("count", "<u4"), ("gran", "<i8"), ("pc", "<i8"), ("mask", "<u8")])
CLS = {1: "array", 2: "static", 3: "heap", 4: "caller-stack", 5: "task-stack", 6: "other"}
EDGE = {0: "RAW", 1: "WAW", 2: "WAR"}
WHEN = {0: "frozen-input", 1: "never-written", 2: "same-sweep", 3: "earlier-sweep", 4: "earlier-iteration"}
NA, FAR, SLOT1 = 99, 9, 8
SX = np.array([0, 1, -1, -1, 1]); SY = np.array([0, 1, 1, -1, -1])


def clip_rel(d):
    return np.where(np.abs(d) <= 3, d, FAR * np.sign(d)).astype(np.int64)


class Audit:
    def __init__(self, d, exe):
        self.d, self.exe = d, exe
        self.meta, self.solve = {}, {}
        for line in open(os.path.join(d, "swg_audit.meta")):
            t = line.split()
            if t[0] == "solve":
                self.solve = {t[i]: int(t[i + 1]) for i in range(2, len(t), 2)}
            elif len(t) == 2:
                self.meta[t[0]] = int(t[1], 0)
            else:
                self.meta[t[0]] = [int(x, 0) for x in t[1:]]
        if self.meta.get("format") != 2:
            sys.exit("[conflicts] unsupported audit format")
        self.bias = self.meta["load_bias"]
        self.regs = {}
        for line in open(os.path.join(d, "swg_audit.reg")):
            t = line.split()
            self.regs[int(t[0])] = dict(name=t[1], elsz=int(t[3]), gsize=int(t[4]), n1=int(t[5]), n2=int(t[6]), nsub=int(t[7]))
        self.cols = {}
        for line in open(os.path.join(d, "swg_audit.cols")):
            n, j = line.split()
            if int(j) > 0:
                self.cols.setdefault(int(j), n.upper())
        s = np.fromfile(os.path.join(d, "swg_audit.seg"), dtype="<i4").reshape(-1, 12)
        if not np.array_equal(s[:, 0], np.arange(1, len(s) + 1)):
            sys.exit("[conflicts] segment table is not dense")
        z = np.zeros((1, 12), "<i4")
        self.seg = np.vstack([z, s])                    # row = segment id (0 = frozen input)
        self.structured = self.solve.get("optg", 1) != 5
        mxc, myc = self.solve["mxc"], self.solve["myc"]
        self.mxc, self.myc = mxc, myc
        self.pt_ix = self.pt_iy = None
        kp = os.path.join(d, "swg_audit.kgrpnt")
        if self.structured and os.path.exists(kp):
            kg = np.fromfile(kp, dtype="<i4").reshape(myc, mxc).T          # kg[ix-1, iy-1] = point index
            n = self.solve["mcgrd"]
            self.pt_ix = np.zeros(n + 1, np.int64); self.pt_iy = np.zeros(n + 1, np.int64)
            ix, iy = np.meshgrid(np.arange(1, mxc + 1), np.arange(1, myc + 1), indexing="ij")
            m = kg > 1
            self.pt_ix[kg[m]] = ix[m]; self.pt_iy[kg[m]] = iy[m]
        # heap blocks: id -> allocation site
        ids, pcs, sizes = [0], [0], [0]
        for line in open(os.path.join(d, "swg_audit.heap")):
            t = line.split()
            ids.append(int(t[0])); sizes.append(int(t[2])); pcs.append(int(t[3], 0))
        self.heap_pc = np.zeros(max(ids) + 1, np.int64); self.heap_pc[ids] = pcs
        self.heap_size = np.zeros(max(ids) + 1, np.int64); self.heap_size[ids] = sizes
        # static symbols
        out = subprocess.run(["nm", "-n", exe], capture_output=True, text=True, check=True).stdout
        sy = [(int(p[0], 16), p[2]) for p in (l.split() for l in out.splitlines()) if len(p) == 3 and p[1] in "bBdD"]
        self.sym_addr = np.array([a for a, _ in sy], np.int64)
        self.sym_name = [n for _, n in sy]
        self._a2l = {}

    def addr2line(self, pcs):
        pcs = [int(p) for p in pcs if int(p) not in self._a2l]
        for i in range(0, len(pcs), 500):
            part = pcs[i:i + 500]
            out = subprocess.run(["addr2line", "-f", "-e", self.exe] + [hex(p - self.bias - 1) for p in part],
                                 capture_output=True, text=True, check=True).stdout.splitlines()
            for j, p in enumerate(part):
                fn, ln = out[2 * j], out[2 * j + 1].split("/")[-1].split(" (")[0]
                self._a2l[p] = f"{fn.rstrip('_').upper()} {ln}" if fn != "??" else "(runtime library)"
        return self._a2l

    def site(self, pc):
        if pc == 0:
            return "(unknown)"
        return self.addr2line([pc])[pc]


def reduce_chunk(A, a, acc, flags):
    """Vectorised reduction of one chunk of access rows to group keys; merges into acc."""
    S = A.seg
    cs, ps = a["seg"].astype(np.int64), a["prod"].astype(np.int64)
    rw, cls = a["rw"].astype(np.int64), a["cls"].astype(np.int64)
    ck = S[cs, 1].astype(np.int64)
    c_it, c_sw, c_ix, c_iy = (S[cs, k].astype(np.int64) for k in (4, 5, 6, 7))
    stack = cls == 5
    seg_other = (ps > 0) & ~stack
    po = np.where(seg_other, ps, 0)
    o_kind = np.where(seg_other, S[po, 1], 2).astype(np.int64)
    o_it, o_sw, o_ix, o_iy = (S[po, k].astype(np.int64) for k in (4, 5, 6, 7))
    when = np.where(ps == 0, 0, np.where(ps == -1, 1, np.where((o_it == c_it) & (o_sw == c_sw), 2,
                    np.where(o_it == c_it, 3, 4)))).astype(np.int64)
    when = np.where(stack, 0, when)
    sx, sy = SX[np.clip(c_sw, 0, 4)], SY[np.clip(c_sw, 0, 4)]
    tt = (ck == 1) & (o_kind == 1) & (c_iy > 0)                   # structured task <-> task
    da, db = sx * (o_ix - c_ix), sy * (o_iy - c_iy)
    rx = np.where(tt, clip_rel(da), NA); ry = np.where(tt, clip_rel(db), NA)
    same = tt & (when == 2)
    lv = np.where(same, np.sign(da + db), 9)                      # -1: other in an earlier level
    # location
    region = a["region"].astype(np.int64)
    locA = np.zeros(len(a), np.int64); locB = np.zeros(len(a), np.int64)
    lrx = np.full(len(a), NA, np.int64); lry = np.full(len(a), NA, np.int64)
    gran = a["gran"]
    m = cls == 1
    for r, R in A.regs.items():
        mr = m & (region == r)
        if not mr.any():
            continue
        g = gran[mr]
        if R["name"] == "AC2":
            pt = g + 1
        elif R["name"] == "COMPDA":
            locA[mr] = g // R["n1"] + 1
            pt = g % R["n1"] + 1
        else:                                                     # KGRPNT(ix,iy)
            pt = None
            lix, liy = g % R["n1"] + 1, g // R["n1"] + 1
        if A.pt_ix is not None or pt is None:
            if pt is not None:
                lix, liy = A.pt_ix[pt], A.pt_iy[pt]
            task = (ck[mr] == 1) & (c_iy[mr] > 0)
            ax = np.where(task, clip_rel(sx[mr] * (lix - c_ix[mr])), NA)
            ay = np.where(task, clip_rel(sy[mr] * (liy - c_iy[mr])), NA)
            if pt is not None:
                ax = np.where(pt == 1, SLOT1, ax); ay = np.where(pt == 1, SLOT1, ay)
            lrx[mr], lry[mr] = ax, ay
    m = cls == 2
    if m.any():
        locA[m] = np.searchsorted(A.sym_addr, gran[m] - A.bias, side="right") - 1
    m = cls == 3
    if m.any():
        locA[m] = A.heap_pc[gran[m]]
    m = cls == 4
    if m.any():
        locA[m] = gran[m] - A.meta["caller_sp"]
    m = cls == 5
    if m.any():
        locA[m] = gran[m]; locB[m] = ps[m]
    key = (rw | ck << 2 | cls << 3 | region << 6 | (lrx + 16) << 8 | (lry + 16) << 16 | when << 24 | o_kind << 27
           | (rx + 16) << 29 | (ry + 16) << 37 | (lv + 1) << 45 | locB << 50)
    order = np.lexsort((locA, key))
    ks, la = key[order], locA[order]
    new = np.r_[True, (ks[1:] != ks[:-1]) | (la[1:] != la[:-1])]
    st = np.flatnonzero(new)
    n = np.diff(np.r_[st, len(order)])
    words = np.add.reduceat(a["count"][order].astype(np.int64), st)
    lo = np.minimum.reduceat(a["lo"][order], st); hi = np.maximum.reduceat(a["hi"][order], st)
    mask = np.bitwise_or.reduceat(a["mask"][order], st)
    first = order[st]
    for i in range(len(st)):
        k = (int(ks[st[i]]), int(la[st[i]]))
        e = acc.get(k)
        if e is None:
            f = first[i]
            acc[k] = [int(n[i]), int(words[i]), int(lo[i]), int(hi[i]), int(mask[i]),
                      (int(a["seg"][f]), int(a["prod"][f]), int(a["gran"][f]), int(a["pc"][f]))]
        else:
            e[0] += int(n[i]); e[1] += int(words[i]); e[2] = min(e[2], int(lo[i])); e[3] = max(e[3], int(hi[i]))
            e[4] |= int(mask[i])
    # location-level flags for the scratch / shared decision (non-array storage)
    nonarr = (cls >= 2) & (cls <= 4)
    for name, sel in (("task_reads_task", nonarr & (rw == 0) & (ck == 1) & (o_kind == 1)),
                      ("master_reads_task", nonarr & (rw == 0) & (ck == 0) & (o_kind == 1)),
                      ("task_writes", nonarr & (rw == 1) & (ck == 1))):
        if sel.any():
            u = np.unique(np.stack([cls[sel], locA[sel]], 1), axis=0)
            flags[name].update(map(tuple, u.tolist()))


# States whose task -> task value flow is an oracle quirk on a DEAD value (docs/ORACLE_QUIRKS.md).  The plain export
# keeps these flows (they are what the serial run does); the additional '.quirks.txt' export omits the flow edges of
# exactly these states and says so, for a port that makes them task-local.  Whether that is done is a manager decision.
DEAD_STATES = (("static:__m_wcap_MOD_actot", "Q2"), ("heap:SWCOMP@swancom1.f:1209", "Q3"))


class Cols:
    """Column table (name -> numpy array, one common length) with the few table operations the export needs: row
    selection, stable multi-key order, concatenation, inner join, row iteration.  numpy only - the toolchain of
    scripts/host.sh has no pandas.  Every order is defined here and does not depend on a library's tie handling."""

    def __init__(self, **cols):
        self.c = dict(cols)
        n = {len(v) for v in self.c.values()}
        assert len(n) <= 1, "columns of different length"

    def __getitem__(self, k):
        return self.c[k]

    def __len__(self):
        return len(next(iter(self.c.values()))) if self.c else 0

    def take(self, sel):
        return Cols(**{k: v[sel] for k, v in self.c.items()})

    def order(self, *keys):
        """Row order by the keys (first key most significant), ties in the present row order (stable)."""
        return np.lexsort(tuple(self.c[k] for k in reversed(keys)))

    def rows(self, *names):
        """Rows as tuples of Python scalars, columns in the given order."""
        return zip(*(self.c[k].tolist() for k in names))

    @staticmethod
    def concat(parts):
        return Cols(**{k: np.concatenate([p.c[k] for p in parts]) for k in parts[0].c})


def group_codes(*cols):
    """Rows with equal values in all columns get the same code (codes ascend in the lexicographic order of the rows)."""
    n = len(cols[0])
    if n == 0:
        return np.zeros(0, np.int64)
    o = np.lexsort(tuple(reversed(cols)))
    new = np.zeros(n, bool)
    for c in cols:
        cs = c[o]
        new[1:] |= cs[1:] != cs[:-1]
    code = np.empty(n, np.int64)
    code[o] = np.cumsum(new)
    return code


def first_rows(*cols):
    """Indices of the first occurrence of every distinct row, ascending (= drop duplicates, keep first, keep order)."""
    code = group_codes(*cols)
    if len(code) == 0:
        return np.zeros(0, np.int64)
    first = np.full(int(code.max()) + 1, len(code), np.int64)
    np.minimum.at(first, code, np.arange(len(code)))
    return np.sort(first)


def inner_join(lkeys, rkeys):
    """Row index pairs (left, right) of an inner join on equal keys: left rows in their order, for each left row the
    matching right rows in their order."""
    nl, nr = len(lkeys[0]), len(rkeys[0])
    if nl == 0 or nr == 0:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    code = group_codes(*(np.concatenate([l, r]) for l, r in zip(lkeys, rkeys)))
    cl, cr = code[:nl], code[nl:]
    orr = np.argsort(cr, kind="stable")
    crs = cr[orr]
    lo, hi = np.searchsorted(crs, cl, "left"), np.searchsorted(crs, cl, "right")
    n = hi - lo
    li = np.repeat(np.arange(nl), n)
    start = np.cumsum(n) - n
    ri = orr[np.repeat(lo, n) + (np.arange(int(n.sum())) - np.repeat(start, n))]
    return li, ri



def write_exchange(A, alle, base, case, exe_sha, it, sw, ts, active, idx, rank, ix, iy, kk, loctxt):
    """Write conflicts.iter<k>.sweep<s>.txt (version 2, complete) and, if a DEAD_STATES flow occurs, .quirks.txt.

      task   = visit with KGRPNT > 1 (mesh: every vertex visit), index in serial rank order, with its 1-based visit rank
      dry    = visit of the permanent-dry slot 1 (not a task)
      edge   = AC2 (array -1) / COMPDA column j (array j) at a point > 1, with the bin range
      dedge  = the same on slot 1, endpoints by visit rank
      state  = module / saved / heap / solver-routine local storage; sedge RAW, WAR, WAR* = flow, WAW = scratch.
               sedge endpoints are task indices: a WAW chain that runs through slot-1 visits is bridged to the next
               task writer (every task that wrote the location last before the dry visits gets the edge).
    Anything that the format cannot hold is counted in the header comments and stays in the native log.
    """
    kt = {0: "RAW", 1: "WAW", 2: "WAR", 3: "WAR*"}
    cls, region = alle["cls"], alle["region"]
    names = np.array([A.regs[r]["name"] if r in A.regs else "" for r in range(int(region.max()) + 1 if len(region) else 1)])
    rname = names[region] if len(region) else np.array([], dtype=str)
    grid = (cls == 1) & ((rname == "AC2") | (rname == "COMPDA"))
    other_reg = int(((cls == 1) & ~grid).sum())
    g = alle.take(grid)
    gf, gt = idx[g["frm"]], idx[g["to"]]
    slot1 = g["point"] == 1
    arr = np.where(rname[grid] == "AC2", -1, g["col"])
    mdc = A.solve["mdc"]
    spec = rname[grid] == "AC2"
    dry_end = (~slot1) & ((gf < 0) | (gt < 0))                    # edge on a real point with a slot-1 visit as endpoint
    e = Cols(t=gt, f=gf, k=g["kind"], a=arr, p=g["point"],
             lo=np.where(spec, g["lo"] // mdc + 1, 0), hi=np.where(spec, g["hi"] // mdc + 1, 0),
             m=g["mask"].astype(np.uint64)).take(~slot1 & ~dry_end)
    if len(e):       # one edge per (t, f, k, a, p), ascending in that key: bin range = hull, direction mask = union
        e = e.take(e.order("t", "f", "k", "a", "p"))
        code = group_codes(e["t"], e["f"], e["k"], e["a"], e["p"])
        start = np.flatnonzero(np.r_[True, code[1:] != code[:-1]])
        e = Cols(**{k: e[k][start] for k in ("t", "f", "k", "a", "p")}, lo=np.minimum.reduceat(e["lo"], start),
                 hi=np.maximum.reduceat(e["hi"], start), m=np.bitwise_or.reduceat(e["m"], start))
    de = Cols(f=rank[g["frm"]], t=rank[g["to"]], k=g["kind"], a=arr).take(slot1)
    de = de.take(first_rows(de["f"], de["t"], de["k"], de["a"]))
    de = de.take(de.order("t", "f", "k", "a"))
    # ---- states: distinct (location, from, to, kind) in order of location text, visit ranks, kind; rows that are
    #      equal in these keys (segments outside the sweep share a rank) keep the order of `alle`
    ns = alle.take(~grid & (cls != 1))
    loc = np.array([loctxt(c, r, gg, 0).replace(" ", "@") for c, r, gg in ns.rows("cls", "region", "gran")], dtype=str)
    lcode = np.unique(loc, return_inverse=True)[1].reshape(-1) if len(loc) else np.zeros(0, np.int64)   # ascending = text order
    st = Cols(loc=loc, lcode=lcode, f=ns["frm"], t=ns["to"], k=ns["kind"])
    st = st.take(first_rows(st["lcode"], st["f"], st["t"], st["k"]))
    st = Cols(**st.c, rf=rank[st["f"]], rt=rank[st["t"]])
    st = st.take(st.order("lcode", "rf", "rt", "k"))
    states, sedges, flow_dry, bridged, unbridged = [], set(), 0, 0, 0
    sid_of = {}
    carry = {}
    for l, f_, t_, k_ in st.rows("loc", "f", "t", "k"):
        if l not in sid_of:
            storage, name = (l.split(":", 1) + [""])[:2] if ":" in l else ("local", l)
            sid_of[l] = len(states) + 1
            states.append((sid_of[l], {"static": "static", "heap": "heap"}.get(storage, "local"), name or storage, l))
            carry = {}
        sid, fi, ti = sid_of[l], int(idx[f_]), int(idx[t_])
        if k_ != 1:                                              # RAW / WAR / WAR*: a value flow
            if fi < 0 or ti < 0:
                flow_dry += 1
                continue
            sedges.add((fi, ti, kt[int(k_)], sid, "flow"))
            continue
        srcs = {fi} if fi >= 0 else carry.get(int(f_), set())
        if ti >= 0:
            for s_ in srcs:
                sedges.add((s_, ti, "WAW", sid, "scratch"))
            bridged += fi < 0 and bool(srcs)
            unbridged += fi < 0 and not srcs                     # chain starts at a slot-1 visit: no task writer before it
        else:
            carry.setdefault(int(t_), set()).update(srcs)
    sedges = sorted(sedges, key=lambda x: (x[1], x[0], x[3], x[2]))
    flow_states = {x[3] for x in sedges if x[4] == "flow"}
    dead = {sid: q for sid, _, _, l in states for pat, q in DEAD_STATES if l.startswith(pat)}
    # ---- what the anti-diagonal schedule would say (structured): edge + every edge on a shared state must raise the level
    def violations(skip_flow_of=()):
        if not A.structured:
            return None
        lev = int(SX[sw]) * ix[active] + int(SY[sw]) * iy[active]
        v = int((lev[e["f"]] >= lev[e["t"]]).sum()) if len(e) else 0
        shared = {x[3] for x in sedges if x[4] == "flow" and x[3] not in skip_flow_of}
        per = collections.Counter()
        for f_, t_, k_, sid, lab in sedges:
            if sid in shared and not (lab == "flow" and sid in skip_flow_of) and lev[f_] >= lev[t_]:
                per[sid] += 1
        return {"grid_edges": v, "shared_state_edges": {next(n for i, _, n, _ in states if i == sid): c for sid, c in per.items()}}

    def emit(path, skip_flow_of, note):
        with open(path, "w") as f:
            f.write("swg-conflicts 2\n")
            f.write(f"# source: access audit of the serial oracle (tools/audit/conflicts.py) | case {case} | audit exe sha256 {exe_sha}\n")
            f.write("# edge: array -1 = AC2, j > 0 = COMPDA column j, with is_lo is_hi dirmask (bit d-1; folded to 64 buckets if MDC > 64)\n")
            f.write(f"# sedge: RAW/WAR/WAR* = flow, WAW = scratch; WAW chains bridged over slot-1 visits: {bridged}; chains that start at a "
                    f"slot-1 visit (no task writer before it in the sweep): {unbridged}\n")
            f.write(f"# NOT expressible, kept in {os.path.basename(base)}.native.tsv: {flow_dry} flow edges with a slot-1 visit as endpoint, "
                    f"{int(dry_end.sum())} edges on a real point with a slot-1 visit as endpoint, {other_reg} edges on other registered arrays\n")
            for line in note:
                f.write("# " + line + "\n")
            f.write(f"iter {it}\nsweep {sw} ntasks {len(active)} nvisits {len(ts)}\n")
            for n, t in enumerate(active):
                f.write(f"task {n} {ix[t]} {iy[t]} {kk[t]} {rank[t]}\n")
            for t in ts:
                if idx[t] < 0:
                    f.write(f"dry {rank[t]} {ix[t]} {iy[t]}\n")
            for sid, storage, name, _ in states:
                f.write(f"state {sid} {storage} {name}\n")
            for t_, f_, k_, a_, p_, lo_, hi_, m_ in e.rows("t", "f", "k", "a", "p", "lo", "hi", "m"):
                f.write(f"edge {f_} {t_} {kt[int(k_)]} {a_} {p_} {lo_} {hi_} {int(m_):x}\n")
            n_s = 0
            for f_, t_, k_, sid, lab in sedges:
                if lab == "flow" and sid in skip_flow_of:
                    continue
                f.write(f"sedge {f_} {t_} {k_} {sid} {lab}\n")
                n_s += 1
            for f_, t_, k_, a_ in de.rows("f", "t", "k", "a"):
                f.write(f"dedge {f_} {t_} {kt[int(k_)]} {a_}\n")
            f.write("end\n")
        return n_s

    import collections
    n_s = emit(base + ".txt", (), [])
    out = {"exchange": os.path.basename(base + ".txt"), "exchange_version": 2,
           "edges_exchange": {"edge": int(len(e)), "edge_by_kind": {kt[k]: int((e["k"] == k).sum()) for k in (0, 1, 2)} if len(e) else {},
                              "dedge": int(len(de)), "sedge": n_s, "sedge_flow": sum(1 for x in sedges if x[4] == "flow"),
                              "states": len(states), "dry_visits": int((idx[ts] < 0).sum())},
           "flow_states": sorted(next(n for i, _, n, _ in states if i == sid) for sid in flow_states),
           "waw_chains_bridged_over_slot1_visits": int(bridged), "waw_chains_starting_at_slot1_visit": int(unbridged),
           "not_expressible": {"flow_edges_with_slot1_visit_endpoint": int(flow_dry),
                               "edges_on_real_point_with_slot1_visit_endpoint": int(dry_end.sum()),
                               "edges_on_other_registered_arrays": other_reg},
           "antidiagonal_level_violations": (violations() or {}).get("grid_edges"),
           "antidiagonal_violations_detail": violations()}
    dead_flow = {sid: q for sid, q in dead.items() if sid in flow_states}
    if dead_flow:
        note = [f"QUIRKS APPLIED: flow edges of state {sid} ({next(n for i, _, n, _ in states if i == sid)}) omitted - oracle quirk {q}, "
                f"a dead order-accidental value (docs/ORACLE_QUIRKS.md); valid only for a port that keeps this state task-local"
                for sid, q in sorted(dead_flow.items())]
        emit(base + ".quirks.txt", set(dead_flow), note)
        out.update(exchange_quirks_applied=os.path.basename(base + ".quirks.txt"), quirks_applied=sorted(set(dead_flow.values())),
                   antidiagonal_violations_detail_quirks_applied=violations(set(dead_flow)))
    return out


KINDS = ("slot1-zero", "dry-target-zero", "missing-upwind-return", "computed", "other", "no-bin-in-sweep")


def visit_kinds(A, mm, chunk, outdir=None):
    """What every visit of a structured sweep did, from its array accesses (SWOMPU, swancom1.ftn:3289-3300):

      slot1-zero             KGRPNT = 1: AC2(:,:,1) and COMPDA(1,JHS) zeroed again            (first early return)
      dry-target-zero        real point, depth <= DEPMIN: AC2 and JHS of the point zeroed, no upwind AC2 read (same return)
      missing-upwind-return  wet point, KCGRD(2) <= 1 or KCGRD(3) <= 1: returns, NOTHING written (second early return);
                             no work array written either (only the stencil depths JDP2 were read, slot 1 included)
      no-bin-in-sweep        passes both returns (SWAPAR/SPROXY fill their work arrays) but SWPSEL selects no bin
                             (IDTOT <= 0, swancom1.ftn:3409; sector grids): no grid state written
      computed               upwind AC2 read and the point's AC2 written

    Observed kinds are cross-checked against what KGRPNT alone predicts: slot 1 <=> slot1-zero; an untouched return only
    where an upwind neighbour is missing; no computed or no-bin visit with a missing upwind neighbour.  Depth is not in the audit
    files, so dry-target-zero is observed, not predicted.  Mesh sweeps are not classified here.
    """
    if not A.structured:
        return {"classified": False, "why": "mesh"}
    S = A.seg
    ns = len(S)
    kg = np.fromfile(os.path.join(A.d, "swg_audit.kgrpnt"), dtype="<i4").reshape(A.myc, A.mxc).T
    istask = (S[:, 1] == 1) & (S[:, 9] != 0)                 # tasks inside the recorded iteration window
    kk = np.zeros(ns, np.int64)
    kk[istask] = kg[S[istask, 6] - 1, S[istask, 7] - 1]
    reg = {R["name"]: r for r, R in A.regs.items()}
    n1 = A.regs[reg["COMPDA"]]["n1"]
    jhs = [j for j, nme in A.cols.items() if nme == "JHS"][0]
    w_ac2 = np.zeros(ns, np.int64); r_up = np.zeros(ns, np.int64); w_jhs = np.zeros(ns, np.int64); w_other = np.zeros(ns, np.int64)
    w_ac2_else = np.zeros(ns, np.int64); w_work = np.zeros(ns, np.int64)
    for i in range(0, len(mm), chunk):
        a = np.array(mm[i:i + chunk])
        a = a[istask[a["seg"]]]
        hw = a[((a["cls"] == 3) | (a["cls"] == 4)) & (a["rw"] >= 1)]["seg"].astype(np.int64)
        w_work += np.bincount(hw, minlength=ns)
        a = a[a["cls"] == 1]
        seg, gran, wr = a["seg"].astype(np.int64), a["gran"], a["rw"] >= 1
        ac2, cda = a["region"] == reg["AC2"], a["region"] == reg["COMPDA"]
        own = (gran + 1) == kk[seg]
        w_ac2 += np.bincount(seg[ac2 & wr & own], minlength=ns)
        w_ac2_else += np.bincount(seg[ac2 & wr & ~own], minlength=ns)
        r_up += np.bincount(seg[ac2 & ~wr & ~own], minlength=ns)
        isj = cda & wr & ((gran // n1 + 1) == jhs)
        w_jhs += np.bincount(seg[isj], minlength=ns)
        w_other += np.bincount(seg[cda & wr & ~isj], minlength=ns)
    kind = np.full(ns, 4, np.int64)
    wrote = (w_ac2 + w_ac2_else + w_jhs + w_other) > 0
    kind[istask & (kk <= 1) & (w_ac2 > 0) & (r_up == 0)] = 0
    kind[istask & (kk > 1) & (w_ac2 > 0) & (w_jhs > 0) & (r_up == 0)] = 1
    kind[istask & (kk > 1) & ~wrote & (w_work == 0) & (r_up == 0)] = 2
    kind[istask & (kk > 1) & ~wrote & (w_work > 0)] = 5
    kind[istask & (kk > 1) & (w_ac2 > 0) & (r_up > 0)] = 3
    # prediction from KGRPNT: upwind neighbours of the sweep (periodic in x on a repeating grid)
    sw, ix, iy = S[:, 5], S[:, 6].astype(np.int64), S[:, 7].astype(np.int64)
    ux, uy = ix - SX[np.clip(sw, 0, 4)], iy - SY[np.clip(sw, 0, 4)]
    if A.solve.get("kreptx", 0):
        ux = (ux - 1) % A.mxc + 1
    inx, iny = (ux >= 1) & (ux <= A.mxc), (uy >= 1) & (uy <= A.myc)
    kux = np.where(inx, kg[np.clip(ux, 1, A.mxc) - 1, np.clip(iy, 1, A.myc) - 1], 1)
    kuy = np.where(iny, kg[np.clip(ix, 1, A.mxc) - 1, np.clip(uy, 1, A.myc) - 1], 1)
    miss = (kux <= 1) | ((kuy <= 1) if not A.solve.get("oned", 0) else False)
    bad = istask & (((kk <= 1) != (kind == 0)) | ((kind == 2) & ~miss) | (np.isin(kind, (3, 5)) & miss) | (kind == 4)
                    | ((kk > 1) & miss & ~np.isin(kind, (1, 2))))
    out = {"classified": True, "source": "SWAN 41.51 swancom1.ftn:3289-3300 SWOMPU", "sweeps": [],
           "totals": {KINDS[c]: int((istask & (kind == c)).sum()) for c in range(6)},
           "inconsistent_with_kgrpnt_prediction": int(bad.sum()),
           "writes_to_AC2_of_another_point": int(w_ac2_else[istask].sum()),
           "dry_target_zero_with_missing_upwind": int((istask & (kind == 1) & miss).sum())}
    tr = np.flatnonzero(istask)
    for it, s_ in sorted({(int(S[i, 4]), int(S[i, 5])) for i in tr}):
        t = tr[(S[tr, 4] == it) & (S[tr, 5] == s_)]
        row = {"iter": it, "sweep": s_, "visits": int(len(t)), **{KINDS[c]: int((kind[t] == c).sum()) for c in range(6)},
               "inconsistent": int(bad[t].sum())}
        out["sweeps"].append(row)
        if outdir:
            os.makedirs(outdir, exist_ok=True)
            with open(os.path.join(outdir, f"conflicts.iter{it}.sweep{s_}.visits.tsv"), "w") as f:
                f.write("# rank\tix\tiy\tk\tkind   (every visit of the sweep in serial rank; kinds: " + ", ".join(k for k in KINDS if k != "other") + ")\n")
                for i in t:
                    f.write(f"{S[i, 8]}\t{S[i, 6]}\t{S[i, 7]}\t{kk[i]}\t{KINDS[kind[i]]}\n")
    return out


def export_sweeps(A, mm, outdir, case, exe_sha):
    """Per recorded sweep: the task<->task conflict edges of the same sweep, written twice:

      conflicts.iter<k>.sweep<s>.txt          text format 'swg-conflicts 1' of lane m0-core (src/sched/sched.h):
                                              active tasks (KGRPNT > 1) in serial rank order and the edges on grid-point
                                              state, array 0 = whole mutable point state, point = compressed index > 1
      conflicts.iter<k>.sweep<s>.native.tsv   lossless: every same-sweep edge with its storage class, location, bins and
                                              direction mask, including what the exchange format cannot express (slot 1,
                                              visits of the permanent-dry slot, module/saved/heap state, mesh tasks)

    RAW and WAW pairs are exact (the runtime knows the producer of every version).  WAR pairs on the registered arrays
    are derived here by joining reads and overwrites of the same version (complete; conservative at bin level: an edge
    is kept when direction mask and bin range overlap); the runtime's own WAR rows (highest-level reader only) must be a
    subset of them, which is checked.  WAR on non-array storage is listed from the runtime rows only (marked WAR*).
    """
    os.makedirs(outdir, exist_ok=True)
    S = A.seg
    segcol = mm["seg"]
    report = []
    task_rows = np.flatnonzero(S[:, 1] == 1)
    keys = sorted({(int(S[i, 4]), int(S[i, 5])) for i in task_rows if S[i, 9]})
    kg = None
    if A.structured:
        kg = np.fromfile(os.path.join(A.d, "swg_audit.kgrpnt"), dtype="<i4").reshape(A.myc, A.mxc).T
    for it, sw in keys:
        ts = task_rows[(S[task_rows, 4] == it) & (S[task_rows, 5] == sw)]
        s0, s1 = int(ts[0]), int(ts[-1])
        i0, i1 = np.searchsorted(segcol, s0, "left"), np.searchsorted(segcol, s1, "right")
        a = np.array(mm[i0:i1])
        a = a[S[a["seg"], 1] == 1]
        ix, iy, rank = S[:, 6], S[:, 7], S[:, 8]
        if A.structured:
            kk = np.zeros(len(S), np.int64); kk[ts] = kg[ix[ts] - 1, iy[ts] - 1]
            active = ts[kk[ts] > 1]
        else:
            kk = np.zeros(len(S), np.int64); kk[ts] = ix[ts]
            active = ts
        idx = np.full(len(S), -1, np.int64); idx[active] = np.arange(len(active))
        prod = a["prod"].astype(np.int64)
        ptask = (prod >= s0) & (prod <= s1) & (S[np.clip(prod, 0, len(S) - 1), 1] == 1)
        cls, rw, region, gran = a["cls"], a["rw"], a["region"].astype(np.int64), a["gran"]
        # location text + point for every row
        point = np.zeros(len(a), np.int64)
        isreg = cls == 1
        colj = np.zeros(len(a), np.int64)
        for r, R in A.regs.items():
            m = isreg & (region == r)
            if R["name"] == "AC2":
                point[m] = gran[m] + 1
            elif R["name"] == "COMPDA":
                point[m] = gran[m] % R["n1"] + 1; colj[m] = gran[m] // R["n1"] + 1
        e = Cols(frm=prod, to=a["seg"].astype(np.int64), kind=rw.astype(np.int64), cls=cls.astype(np.int64), region=region,
                 gran=gran, point=point, col=colj, lo=a["lo"], hi=a["hi"], mask=a["mask"], count=a["count"])
        raw_waw = e.take(ptask & (rw <= 1))
        war_rt = e.take(rw == 2)                                       # runtime: frm = reader, to = writer
        # complete WAR on registered arrays: reads and overwrites of the same version (frm) by different tasks -
        # every read row joined with every overwrite row of the same (region, granule, version)
        rd, wt = e.take(isreg & (rw == 0)), e.take(isreg & (rw == 1))
        li, ri = inner_join((rd["region"], rd["gran"], rd["frm"]), (wt["region"], wt["gran"], wt["frm"]))
        rd, wt = rd.take(li), wt.take(ri)
        keep = (wt["to"] > rd["to"]) & (rd["lo"] <= wt["hi"]) & (wt["lo"] <= rd["hi"]) & ((rd["mask"] & wt["mask"]) != 0)
        rd, wt = rd.take(keep), wt.take(keep)
        war = Cols(frm=rd["to"], to=wt["to"], kind=np.full(len(rd), 2, np.int64), cls=np.full(len(rd), 1, np.int64),
                   region=rd["region"], gran=rd["gran"], point=rd["point"], col=rd["col"], lo=np.maximum(wt["lo"], rd["lo"]),
                   hi=np.minimum(wt["hi"], rd["hi"]), mask=rd["mask"] & wt["mask"], count=wt["count"])
        rt_reg = war_rt.take(war_rt["cls"] == 1)
        have = set(war.rows("frm", "to", "region", "gran"))
        rt_missing = sum(1 for t in rt_reg.rows("frm", "to", "region", "gran") if t not in have)
        war_other = war_rt.take(war_rt["cls"] != 1)                     # WAR* (representative)
        war_other = Cols(**{**war_other.c, "kind": np.full(len(war_other), 3, np.int64)})
        alle = Cols.concat([raw_waw, war, war_other])
        # ---- native log (lossless)
        kn = {0: "RAW", 1: "WAW", 2: "WAR", 3: "WAR*"}
        A.addr2line(sorted({int(A.heap_pc[g]) for g in np.unique(alle["gran"][alle["cls"] == 3])} - {0}))
        def loctxt(c, r, g, col):
            if c == 1:
                n = A.regs[r]["name"]
                return n if n != "COMPDA" else "COMPDA." + A.cols.get(col, "col%d" % col)
            if c == 2:
                return "static:" + A.sym_name[int(np.searchsorted(A.sym_addr, g - A.bias, side="right") - 1)]
            if c == 3:
                return "heap:" + A.site(int(A.heap_pc[g])).replace(" ", "@")
            if c == 4:
                return "solver-local:%d" % (g - A.meta["caller_sp"])
            return "other"
        base = os.path.join(outdir, f"conflicts.iter{it}.sweep{sw}")
        alle = alle.take(alle.order("to", "frm", "kind", "cls", "region", "gran"))      # ties: RAW/WAW rows in log order, then WAR, WAR*
        with open(base + ".native.tsv", "w") as f:
            f.write(f"# swg-audit native edges 1 | case {case} | exe_sha256 {exe_sha} | iter {it} sweep {sw}\n")
            f.write("# rank = serial visit rank of the sweep (1-based, includes visits of the permanent-dry slot); k = KGRPNT (mesh: vertex)\n")
            f.write("# kind WAR* = write-after-read on non-array storage, highest-level reader only (not all pairs)\n")
            f.write("# is_lo/is_hi = frequency index range touched; dirmask = direction set (bit d-1, folded to 64 buckets if MDC > 64)\n")
            f.write("from_rank\tto_rank\tkind\tlocation\tpoint\tis_lo\tis_hi\tdirmask\taccesses\tfrom_ix\tfrom_iy\tfrom_k\tto_ix\tto_iy\tto_k\n")
            mdc = A.solve["mdc"]
            for frm, to, kind, c, r, g, pt, col, lo, hi, mask, cnt in alle.rows("frm", "to", "kind", "cls", "region", "gran", "point", "col",
                                                                                   "lo", "hi", "mask", "count"):
                spec = c == 1 and A.regs[r]["nsub"] > 0
                f.write(f"{rank[frm]}\t{rank[to]}\t{kn[kind]}\t{loctxt(c, r, g, col)}\t{pt if c == 1 else 0}\t"
                        f"{lo // mdc + 1 if spec else 0}\t{hi // mdc + 1 if spec else 0}\t{mask:x}\t{cnt}\t"
                        f"{ix[frm]}\t{iy[frm]}\t{kk[frm]}\t{ix[to]}\t{iy[to]}\t{kk[to]}\n")
        rep = {"iter": it, "sweep": sw, "tasks_visited": int(len(ts)), "tasks_active": int(len(active)),
               "edges_native": {kn[k]: int((alle["kind"] == k).sum()) for k in kn},
               "war_runtime_rows_on_arrays": int(len(rt_reg)), "war_runtime_rows_missing_in_join": int(rt_missing),
               "native": os.path.basename(base + ".native.tsv")}
        # ---- exchange format 'swg-conflicts 2' (lane m0-core src/sched/sched.h @5734de3)
        rep.update(write_exchange(A, alle, base, case, exe_sha, it, sw, ts, active, idx, rank, ix, iy, kk, loctxt))
        report.append(rep)
    return report


def decode(k):
    key, locA = k
    g = lambda sh, bits: (key >> sh) & ((1 << bits) - 1)
    return dict(rw=g(0, 2), ck=g(2, 1), cls=g(3, 3), region=g(6, 2), lrx=g(8, 8) - 16, lry=g(16, 8) - 16, when=g(24, 3),
                ok=g(27, 2), rx=g(29, 8) - 16, ry=g(37, 8) - 16, lv=g(45, 4) - 1, locB=g(50, 2), locA=locA)


def rel_txt(x, y):
    if x == NA:
        return None
    if x == SLOT1:
        return "slot1"
    f = lambda v: ("far+" if v > 0 else "far-") if abs(v) == FAR else str(v)
    return f"({f(x)},{f(y)})"


def classify(r, A, flags):
    """Total classification -> (class, schedule).  See module docstring."""
    rw, ck, cls, when, ok, lv = r["rw"], r["ck"], r["cls"], r["when"], r["ok"], r["lv"]
    loc = (cls, r["locA"])
    if ck == 0:                                                   # master code
        if rw == 0:
            return ("collect-after-tasks" if ok == 1 else "master-internal"), "barrier"
        if rw == 1:
            return "master-update", "barrier"
        return None, None
    if cls == 5:
        return ("undefined-local" if r["locB"] == 0 else "stale-local"), "CANDIDATE"
    mesh = not A.structured
    lev = {-1: "level-ok", 0: "HAZARD-race", 1: "HAZARD-inversion"}
    if rw == 0:
        if when == 0:
            return "input", "free"
        if when == 1:
            return "undefined-heap", "CANDIDATE"
        if ok == 0:
            return ("loop-control" if when == 2 else "master-value"), "free"
        if ok == 1:
            if when != 2:
                return "old-version", "free"
            if mesh:
                return "mesh-serial-dependency", "mesh-n/a"
            if cls == 1:
                axis = (r["rx"] < 0 and r["ry"] == 0) or (r["rx"] == 0 and r["ry"] < 0)
                return ("gs-axis-upwind" if axis else "gs-other-point"), lev[lv]
            return "shared-flow", lev[lv]
        return None, None
    if rw == 1:
        if ok == 1 and when == 2:
            if cls != 1 and loc not in flags["task_reads_task"]:
                if loc in flags["master_reads_task"]:
                    return "last-writer-wins", "REVIEW"
                return "scratch", "privatise"
            if mesh:
                return "mesh-overwrite", "mesh-n/a"
            return ("overwrite" if cls == 1 else "shared-overwrite"), lev[lv]
        return "state-update", "free"
    if rw == 2:
        if mesh:
            return "mesh-overwrite-after-read", "mesh-n/a"
        if ok == 1 and when == 2:
            return ("overwrite-after-read" if cls == 1 else "shared-overwrite-after-read"), lev[lv]
        return None, None
    return None, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("audit_dir")
    ap.add_argument("--exe", required=True)
    ap.add_argument("--case", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--report", default=None)
    ap.add_argument("--chunk", type=int, default=4_000_000)
    ap.add_argument("--export-dir", default=None, help="write per-sweep edge files: 'swg-conflicts 1' + lossless native log")
    a = ap.parse_args()
    A = Audit(a.audit_dir, a.exe)
    path = os.path.join(a.audit_dir, "swg_audit.acc")
    n = os.path.getsize(path) // ENT.itemsize
    if n == 0:
        sys.exit("[conflicts] empty audit")
    mm = np.memmap(path, dtype=ENT, mode="r", shape=(n,))
    acc, flags = {}, defaultdict(set)
    for i in range(0, n, a.chunk):
        reduce_chunk(A, np.array(mm[i:i + a.chunk]), acc, flags)
    rows, unclassified = [], 0
    pcs = set()
    for k, e in acc.items():
        r = decode(k)
        if r["cls"] == 3:
            pcs.add(r["locA"])
        if r["cls"] == 5:
            pcs.add(r["locA"])
        if e[5][3]:
            pcs.add(e[5][3])
    A.addr2line(sorted(p for p in pcs if p))
    S = A.seg
    mdc = A.solve["mdc"]
    for k, e in sorted(acc.items()):
        r = decode(k)
        c, sched = classify(r, A, flags)
        if c is None:
            unclassified += 1
            c, sched = "UNCLASSIFIED", "UNCLASSIFIED"
        cls = r["cls"]
        if cls == 1:
            R = A.regs[r["region"]]
            loc = R["name"] + (f"(:,{A.cols.get(r['locA'], 'col%d' % r['locA'])})" if R["name"] == "COMPDA" else "")
        elif cls == 2:
            loc = "static " + A.sym_name[r["locA"]]
        elif cls == 3:
            loc = "heap allocated at " + A.site(r["locA"])
        elif cls == 4:
            loc = f"solver-routine local (frame offset {r['locA']})"
        elif cls == 5:
            loc = "task stack word read at " + A.site(r["locA"])
        else:
            loc = "other memory (runtime library buffer)"
        seg, prod, gran, pc = e[5]
        ex = {"consumer": dict(zip(("iter", "sweep", "ix", "iy"), S[seg, 4:8].tolist()))}
        if prod > 0 and cls != 5:
            ex["other"] = dict(zip(("kind", "iter", "sweep", "ix", "iy"), [("master", "task")[S[prod, 1]]] + S[prod, 4:8].tolist()))
        if pc:
            ex["code"] = A.site(pc)
        row = {"edge": EDGE[r["rw"]], "consumer": ("master", "task")[r["ck"]], "storage": CLS[cls], "location": loc,
               "location_offset": rel_txt(r["lrx"], r["lry"]),
               "other": {0: "master", 1: "task", 2: None}[r["ok"]], "other_time": WHEN[r["when"]] if cls != 5 else None,
               "other_offset": rel_txt(r["rx"], r["ry"]),
               "level_order": {-1: "other-earlier", 0: "same-level", 1: "other-later"}.get(r["lv"]),
               "n_rows": e[0], "n_accesses": e[1], "class": c, "schedule": sched, "example": ex}
        if cls == 1 and A.regs[r["region"]]["nsub"] > 0:
            row["bins"] = {"is_min": e[2] // mdc + 1, "is_max": e[3] // mdc + 1, "n_dir_touched": bin(e[4]).count("1"),
                           "mdc": mdc, "msc": A.solve["msc"]}
        elif cls == 3:
            row["words"] = [e[2], e[3]]
        rows.append(row)
    by = defaultdict(lambda: [0, 0])
    for r in rows:
        by[(r["schedule"], r["class"])][0] += 1
        by[(r["schedule"], r["class"])][1] += r["n_accesses"]
    task = [r for r in rows if r["consumer"] == "task"]
    q = {
        "ac2_task_reads_by_offset": sorted(
            ({"offset": r["location_offset"], "other": r["other"], "time": r["other_time"], "class": r["class"],
              "schedule": r["schedule"], "n_accesses": r["n_accesses"], "bins": r.get("bins")}
             for r in task if r["edge"] == "RAW" and r["location"] == "AC2"), key=lambda x: (str(x["offset"]), str(x["time"]))),
        "ac2_reads_beyond_axis_upwind": sorted({r["location_offset"] for r in task if r["edge"] == "RAW" and r["location"] == "AC2"
                                                and r["location_offset"] not in (None, "(0,0)", "(-1,0)", "(-2,0)", "(-3,0)",
                                                                                 "(0,-1)", "(0,-2)", "(0,-3)")}),
        "compda_columns_read_at_other_points": sorted({r["location"] for r in task if r["edge"] == "RAW" and r["location"].startswith("COMPDA")
                                                       and r["location_offset"] not in (None, "(0,0)")}),
        "compda_columns_written_at_other_points": sorted({r["location"] + " @ " + str(r["location_offset"]) for r in task
                                                          if r["edge"] == "WAW" and r["storage"] == "array" and r["location_offset"] not in (None, "(0,0)")}),
        "jhs": [r for r in task if r["location"] == "COMPDA(:,JHS)"],
        "statics_read_by_tasks_from_other_segments": sorted({r["location"] + " <- " + str(r["other"]) + "/" + str(r["other_time"])
                                                             for r in task if r["edge"] == "RAW" and r["storage"] == "static"}),
        "statics_written_by_tasks": sorted({r["location"] + " [" + r["class"] + "]" for r in task if r["edge"] == "WAW" and r["storage"] == "static"}),
        "hazards": [r for r in rows if r["schedule"].startswith("HAZARD")],
        "review": [r for r in rows if r["schedule"] == "REVIEW"],
        "undefined_value_candidates": [r for r in rows if r["schedule"] == "CANDIDATE"],
    }
    summ = {l.split()[0]: int(l.split()[1]) for l in open(os.path.join(a.audit_dir, "swg_audit.summary"))}
    exe_sha = __import__("hashlib").sha256(open(a.exe, "rb").read()).hexdigest()
    export = export_sweeps(A, mm, a.export_dir, a.case, exe_sha) if a.export_dir else None
    vk = visit_kinds(A, mm, a.chunk, a.export_dir)
    out = {"case": a.case, "audit_dir": a.audit_dir, "exe_sha256": exe_sha, "sweep_edge_files": export,
           "window_iterations": A.meta["iters"], "grid": A.solve, "structured": A.structured,
           "tasks": int((S[:, 1] == 1).sum()), "segments": int(len(S) - 1), "access_rows": int(n), "runtime_summary": summ,
           "entries": len(rows), "unclassified": unclassified,
           "by_schedule_class": {f"{k[0]} / {k[1]}": {"entries": v[0], "accesses": v[1]} for k, v in sorted(by.items())},
           "visit_kinds": vk, "questions": q, "conflict_set": rows}
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)
        f.write("\n")
    lines = [f"conflict set {a.case}: {len(rows)} entries from {n} access rows, {out['tasks']} tasks, iterations {A.meta['iters']}; unclassified {unclassified}"]
    for k, v in sorted(by.items()):
        lines.append(f"  {k[0]:17s} {k[1]:28s} entries {v[0]:6d}  accesses {v[1]}")
    lines.append("AC2 reads beyond axis-upwind: " + (", ".join(q["ac2_reads_beyond_axis_upwind"]) or "none"))
    lines.append("COMPDA columns read at other points: " + (", ".join(q["compda_columns_read_at_other_points"]) or "none"))
    lines.append("COMPDA written at other points: " + (", ".join(q["compda_columns_written_at_other_points"]) or "none"))
    lines.append("statics read by tasks from other segments: " + (", ".join(q["statics_read_by_tasks_from_other_segments"]) or "none"))
    for name in ("hazards", "review", "undefined_value_candidates"):
        lines.append(f"{name}: {len(q[name])}")
        for r in q[name][:60]:
            lines.append(f"  {r['edge']} {r['consumer']} {r['location']} loc{r['location_offset']} <- {r['other']}/{r['other_time']} "
                         f"{r['other_offset']} {r['level_order']} [{r['class']} / {r['schedule']}] n={r['n_accesses']} ex={r['example']}")
    for r in export or []:
        lines.append(f"sweep edges iter {r['iter']} sweep {r['sweep']}: tasks {r['tasks_active']}/{r['tasks_visited']} native {r['edges_native']} "
                     f"exchange {r.get('edges_exchange')} not expressible {r.get('not_expressible')} "
                     f"anti-diagonal violations {r.get('antidiagonal_level_violations')} war-rt-missing {r['war_runtime_rows_missing_in_join']}")
    if vk.get("classified"):
        lines.append("visit kinds (SWOMPU early returns): " + ", ".join(f"{k} {v}" for k, v in vk["totals"].items())
                     + f"; inconsistent with KGRPNT prediction {vk['inconsistent_with_kgrpnt_prediction']}")
    txt = "\n".join(lines)
    print(txt)
    if a.report:
        open(a.report, "w").write(txt + "\n")
    return 2 if unclassified or vk.get("totals", {}).get("other") or vk.get("inconsistent_with_kgrpnt_prediction") else 0


if __name__ == "__main__":
    sys.exit(main())
