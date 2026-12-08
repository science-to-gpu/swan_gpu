#!/usr/bin/env python3
"""tools/roof/counts.py — problem counts and histograms for roofline H and (L, U) (lane m0-roof, ADR-0003/ADR-0004).

Reads a dispatch-entry capsule (format: src/capsule/capsule.h; independent reader, standard library only)
or a serial-oracle DEPTH/BOTLEV MAT-5 file and derives, for the structured grid and option set of that case:

  census      per sweep and per iteration: visits, tasks, dry / no-upwind / no-bin / computing tasks,
              SORDUP vs BSBT tasks, sector sizes, anti-diagonal levels, per-level active & computing width
              histograms, task-class histograms, distinct active/wet/dry/computing grid points, and longest
              real writer->reader chains
  benchmarks  for each benchmark (probe of lane m0-core, stationary transport slice SORDUP & BSBT, and
              provisional full physics) the four-sweep compulsory bytes (read/write separated), dry writes,
              convergence-pass traffic & ops, coupled hoistable work/table groups (no zero-cost factorization),
              on-path chain, and CTA footprint metadata — every item with a source line.

Sources of the grid masks: a capsule (--capsule), or — for decks the hosted binary does not dispatch yet — a
one-iteration run of the pristine serial oracle that writes DEPTH and BOTLEV on the computational grid
(--oracle-mat with --cases). The gate cross-checks both sources on Haringvliet for exact census parity.

Usage: counts.py (--capsule FILE | --oracle-mat FILE --cases tests/perf/cases.json) --case NAME --out FILE
"""
import argparse
import hashlib
import importlib.util
import math
import os
import struct
import sys
import zlib


def load_sibling(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(os.path.dirname(os.path.abspath(__file__)), name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


rj = load_sibling("roofjson")

SCHEMA = "swg-roof-counts 3"
OPTION_KEYS = ("IGEN", "IWIND", "IWCAP", "IQUAD", "ITRIAD", "ISURF", "IBOT", "IREFR", "ICUR", "NSTATC", "PROPSC", "FULCIR", "KSPHER")
FMT = {1: ("<i4", "i", 4), 2: ("<f4", "f", 4), 3: ("<f8", "d", 8), 4: ("<i4", "i", 4), 6: ("<i8", "q", 8)}


def read_capsule(path):
    data = open(path, "rb").read()
    if data[:8] != b"SWGCAPS1" or struct.unpack_from("<II", data, 8) != (1, 0x01020304):
        sys.exit("counts: %s is not a capsule (magic/version/byte order)" % path)
    off, ent = 16, {}
    while data[off:off + 8] != b"SWGCEND1":
        rec0 = off
        magic, klass, dtype, rank = struct.unpack_from("<IIII", data, off)
        if magic != 0x43455253:
            sys.exit("counts: bad record magic at %d" % off)
        shape = struct.unpack_from("<4q", data, off + 16)
        count, nbytes, flags, name_len, unit_len, _res, _sent = struct.unpack_from("<QQIIIIq", data, off + 80)
        off += 120
        name = data[off:off + name_len].decode("ascii")
        off += name_len + unit_len + (8 - (name_len + unit_len) % 8) % 8
        payload = (off, nbytes)
        off += nbytes + (8 - nbytes % 8) % 8
        crc, _zero = struct.unpack_from("<II", data, off)
        if zlib.crc32(data[rec0:off]) != crc:
            sys.exit("counts: checksum of %s" % name)
        off += 8
        ent[name] = (dtype, rank, shape[:rank], payload, count)

    def get(name):
        if name not in ent:
            sys.exit("counts: capsule has no entry %s" % name)
        dtype, rank, _shape, (o, nb), count = ent[name]
        if dtype == 5:
            return data[o:o + nb].decode("ascii")
        v = struct.unpack_from("<%d%s" % (count, FMT[dtype][1]), data, o)
        return v[0] if rank == 0 else v

    return get, hashlib.sha256(data).hexdigest(), len(data)


def read_mat5(path):
    """Minimal reader of the MATLAB level-5 file SWAN writes for BLOCK ... LAYOUT 3 (single precision matrices)."""
    d = open(path, "rb").read()
    if d[124:128] != b"\x00\x01IM":
        sys.exit("counts: %s is not a little-endian MAT-5 file" % path)

    def tag(o):
        t, n = struct.unpack_from("<II", d, o)
        if t >> 16:
            return t & 0xFFFF, t >> 16, o + 4, o + 8  # small data element
        return t, n, o + 8, o + 8 + ((n + 7) // 8) * 8

    off, out = 128, {}
    while off < len(d):
        t, _n, o, nxt = tag(off)
        if t != 14:
            sys.exit("counts: unexpected MAT element type %d" % t)
        _, _, _, o = tag(o)
        _, nd, b, o = tag(o)
        dims = struct.unpack_from("<%di" % (nd // 4), d, b)
        _, nn, b, o = tag(o)
        name = d[b:b + nn].decode("ascii").strip()
        tt, nb, b, _ = tag(o)
        if tt != 7:
            sys.exit("counts: matrix %s is not single precision" % name)
        out[name] = (dims, struct.unpack_from("<%df" % (nb // 4), d, b))
        off = nxt
    return out, hashlib.sha256(d).hexdigest(), len(d)


def sweep_columns(mxc, myc):
    """swancom1.ftn:1741-1815 (as src/sched/sched.cpp serial_sweep_bounds): non-repeating 2-D grid."""
    c = {k: [] for k in ("IX1", "IX2", "IY1", "IY2", "KSX", "KSY", "IYSTEP")}
    for sweep in (1, 2, 3, 4):
        ksx = -1 if sweep in (1, 4) else 1
        ksy = -1 if sweep in (1, 2) else 1
        for k, v in (("KSX", ksx), ("KSY", ksy), ("IYSTEP", ksy), ("IX1", 2 if ksx < 0 else mxc - 1), ("IX2", mxc if ksx < 0 else 1),
                     ("IY1", 2 if ksy < 0 else myc - 1), ("IY2", myc if ksy < 0 else 1)):
            c[k].append(v)
    return c


def inputs_from_capsule(get):
    """Grid, masks and options of a dispatch-entry capsule."""
    mxc, myc, mcgrd, mdc, msc = (get(k) for k in ("MXC", "MYC", "MCGRD", "MDC", "MSC"))
    if get("OPTG") == 5 or get("KREPTX") != 0 or get("ONED") != 0:
        sys.exit("counts: only structured, non-repeating 2-D grids are counted here")
    kg, xc, yc, compda = get("KGRPNT"), get("XCGRID"), get("YCGRID"), get("COMPDA")
    jdp2, depmin = get("JDP2"), get("DEPMIN")
    spcdir = get("SPCDIR")
    cols = {k: get("SWEEP." + k) for k in ("IX1", "IX2", "IY1", "IY2", "KSX", "KSY", "IYSTEP")}
    if cols != {k: tuple(v) for k, v in sweep_columns(mxc, myc).items()}:
        sys.exit("counts: the capsule's sweep bounds are not the serial derivation")
    opts = {k: get(k) for k in OPTION_KEYS}
    return dict(mxc=mxc, myc=myc, mcgrd=mcgrd, mdc=mdc, msc=msc, propsc=get("PROPSC"), cols=cols, options=opts,
                kval=lambda ix, iy: kg[(ix - 1) + (iy - 1) * mxc],
                isdry=lambda ix, iy: compda[(jdp2 - 1) * mcgrd + (kg[(ix - 1) + (iy - 1) * mxc] - 1)] <= depmin,  # swancom1.ftn:3289
                xy=lambda ix, iy: (xc[(ix - 1) + (iy - 1) * mxc], yc[(ix - 1) + (iy - 1) * mxc]),
                ecos=spcdir[mdc:2 * mdc], esin=spcdir[2 * mdc:3 * mdc])


def inputs_from_oracle(mat, info):
    """Grid and options from the deck (cases file), masks from a serial-oracle block output of DEPTH and BOTLEV on
    the computational grid: BOTLEV is an exception value exactly at the points outside the grid numbering
    (KGRPNT = 1), DEPTH also at the dry ones (swanout1.ftn:1673-1678 SWIPOL with OVEXCV; written as NaN).
    Assigns distinct compressed point IDs 2..MCGRD (fixing the ADR-0004 MAT-2 collapse defect)."""
    g = info["grid"]
    mxc, myc, mdc, msc = g["mxc"], g["myc"], g["mdc"], g["msc"]
    for name in ("Depth", "Botlev"):
        if name not in mat or tuple(mat[name][0]) != (myc, mxc):
            sys.exit("counts: oracle output has no %s matrix of %d x %d" % (name, myc, mxc))
    dep, bot = mat["Depth"][1], mat["Botlev"][1]  # column-major: index = (iy-1) + (ix-1)*myc
    ddir = 2.0 * math.pi / mdc
    alpc = math.radians(g.get("alpc_deg", 0.0))
    dirs = [alpc + (i + 0.5) * ddir for i in range(mdc)]  # swanpre1.ftn:1777-1782, 4849 (CIRCLE)
    ca, sa = math.cos(alpc), math.sin(alpc)
    kmap = [1] * (mxc * myc)
    nxt = 2
    for iy in range(1, myc + 1):
        for ix in range(1, mxc + 1):
            v = bot[(iy - 1) + (ix - 1) * myc]
            if v == v:  # not NaN => inside KGRPNT numbering
                kmap[(ix - 1) + (iy - 1) * mxc] = nxt
                nxt += 1
    mcgrd = nxt - 1
    return dict(mxc=mxc, myc=myc, mcgrd=mcgrd, mdc=mdc, msc=msc, propsc=info["options"]["PROPSC"], cols=sweep_columns(mxc, myc),
                options=dict(info["options"]),
                kval=lambda ix, iy: kmap[(ix - 1) + (iy - 1) * mxc],
                isdry=lambda ix, iy: dep[(iy - 1) + (ix - 1) * myc] != dep[(iy - 1) + (ix - 1) * myc],
                xy=lambda ix, iy: ((ix - 1) * g["dx"] * ca - (iy - 1) * g["dy"] * sa, (ix - 1) * g["dx"] * sa + (iy - 1) * g["dy"] * ca),
                ecos=[math.cos(t) for t in dirs], esin=[math.sin(t) for t in dirs])


def census(G):
    """Serial visitation (swancom1.ftn:1949-1990), task classes (swancom1.ftn:3046-3142, 3289-3300, 3409),
    sector per task (swancom5.ftn:150-192 SWGEOM, 562-566 SWPSEL with ICUR = 0), level-width histograms,
    task-class histograms, and real dependency chains."""
    mxc, myc, mcgrd, mdc, msc = G["mxc"], G["myc"], G["mcgrd"], G["mdc"], G["msc"]
    if G["options"]["ICUR"] != 0:
        sys.exit("counts: ICUR /= 0 (sectors depend on the frequency): not counted here")
    propsc, ecos, esin, cols = G["propsc"], G["ecos"], G["esin"], G["cols"]

    def k_at(ix, iy):  # 1-based; outside the grid = slot 1 (swancom1.ftn:3090-3131)
        return G["kval"](ix, iy) if 1 <= ix <= mxc and 1 <= iy <= myc else 1

    def dry_at(ix, iy):  # only called for points inside the grid numbering
        return G["isdry"](ix, iy)

    active_coords, wet_coords = set(), set()
    for iy in range(1, myc + 1):
        for ix in range(1, mxc + 1):
            if k_at(ix, iy) > 1:
                active_coords.add((ix, iy))
                if not dry_at(ix, iy):
                    wet_coords.add((ix, iy))

    sweeps, comp_coords, comp_sets = [], set(), []
    iter_width_hist, iter_comp_width_hist = {}, {}
    for s in range(4):
        ix1, ix2, iy1, iy2, ksx, ksy, iystep = (cols[k][s] for k in ("IX1", "IX2", "IY1", "IY2", "KSX", "KSY", "IYSTEP"))
        xstep, ystep = -ksx, -iystep
        c = dict(sweep=s + 1, visits=0, slot1_visits=0, tasks=0, dry=0, no_upwind=0, no_bins=0, computing=0, sordup=0, bsbt=0,
                 sector_bins=0, sector_bins_sordup=0, sector_bins_bsbt=0, sector_dirs_min=None, sector_dirs_max=0)
        # per-level breakdown: lev -> [tasks, computing, dry, no_upwind, no_bins, sordup, bsbt,
        #                              sector bins of SORDUP tasks, sector bins of BSBT tasks, min dirs, max dirs]
        level_stats, depth_of, chain = {}, {}, 0
        comp_sets.append([])
        for iy in range(iy1, iy2 + ystep, ystep):
            for ix in range(ix1, ix2 + xstep, xstep):
                c["visits"] += 1
                k = k_at(ix, iy)
                if k <= 1:
                    c["slot1_visits"] += 1
                    continue
                c["tasks"] += 1
                # level = signed distance from the sweep start (design §4.1)
                lev = abs(ix - ix1) + abs(iy - iy1)
                ls = level_stats.get(lev)
                if ls is None:
                    ls = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
                    level_stats[lev] = ls
                ls[0] += 1
                if dry_at(ix, iy):
                    c["dry"] += 1
                    ls[2] += 1
                    continue
                k2, k3 = k_at(ix + ksx, iy), k_at(ix, iy + ksy)
                if k2 <= 1 or k3 <= 1:
                    c["no_upwind"] += 1
                    ls[3] += 1
                    continue
                # SWGEOM, curvilinear form (equal to the regular form on a regular grid)
                (x1, y1), (x2, y2), (x3, y3) = G["xy"](ix, iy), G["xy"](ix + ksx, iy), G["xy"](ix, iy + ksy)
                dx1, dy1, dx2, dy2 = x1 - x2, y1 - y2, x1 - x3, y1 - y3
                det = dy2 * dx1 - dy1 * dx2
                rdx1, rdy1, rdx2, rdy2 = dy2 / det, -dx2 / det, -dy1 / det, dx1 / det
                ndir = sum(1 for d in range(mdc) if ecos[d] * rdx1 + esin[d] * rdy1 >= 0.0 and ecos[d] * rdx2 + esin[d] * rdy2 >= 0.0)
                if ndir == 0:
                    c["no_bins"] += 1
                    ls[4] += 1
                    continue
                c["computing"] += 1
                ls[1] += 1
                ls[9] = ndir if ls[9] == 0 else min(ls[9], ndir)
                ls[10] = max(ls[10], ndir)
                comp_coords.add((ix, iy))  # distinct coordinates (independent of KGRPNT numbering)
                comp_sets[-1].append((ix, iy, ksx, ksy))
                c["sector_bins"] += ndir * msc
                c["sector_dirs_min"] = ndir if c["sector_dirs_min"] is None else min(c["sector_dirs_min"], ndir)
                c["sector_dirs_max"] = max(c["sector_dirs_max"], ndir)
                # higher-order scheme only when stencil points 2..7 are inside and wet (swancom1.ftn:3094-3141)
                st = [(ix + ksx, iy), (ix, iy + ksy), (ix, iy - ksy), (ix - ksx, iy), (ix + 2 * ksx, iy), (ix, iy + 2 * ksy)]
                high = propsc > 1 and all(k_at(a, b) > 1 and not dry_at(a, b) for a, b in st)
                if high:
                    c["sordup"] += 1
                    ls[5] += 1
                    ls[7] += ndir * msc
                    c["sector_bins_sordup"] += ndir * msc
                else:
                    c["bsbt"] += 1
                    ls[6] += 1
                    ls[8] += ndir * msc
                    c["sector_bins_bsbt"] += ndir * msc
                # real chain: a computing task depends on the computing tasks at its upwind points of this sweep
                d = 1 + max(depth_of.get((ix + ksx, iy), 0), depth_of.get((ix, iy + ksy), 0))
                depth_of[(ix, iy)] = d
                chain = max(chain, d)
        sw_width_hist, sw_comp_width_hist = {}, {}
        for lev in sorted(level_stats):
            w_tot, w_comp, w_dry, _w_noup, _w_nobin, w_so, w_bs, b_so, b_bs, d_min, d_max = level_stats[lev]
            sw_width_hist[w_tot] = sw_width_hist.get(w_tot, 0) + 1
            iter_width_hist[w_tot] = iter_width_hist.get(w_tot, 0) + 1
            key = (w_tot, w_comp, w_dry, w_so, w_bs, b_so, b_bs, d_min, d_max)
            sw_comp_width_hist[key] = sw_comp_width_hist.get(key, 0) + 1
            iter_comp_width_hist[key] = iter_comp_width_hist.get(key, 0) + 1
        c["levels"] = len(level_stats)
        c["max_width"] = max((v[0] for v in level_stats.values()), default=0)
        c["max_computing_width"] = max((v[1] for v in level_stats.values()), default=0)
        c["chain_depth"] = chain
        c["task_class_histogram"] = {"dry": c["dry"], "no_upwind": c["no_upwind"], "no_bins": c["no_bins"], "sordup": c["sordup"], "bsbt": c["bsbt"]}
        c["level_width_histogram"] = [[w, n] for w, n in sorted(sw_width_hist.items())]
        c["level_comp_width_histogram"] = [list(k) + [n] for k, n in sorted(sw_comp_width_hist.items())]
        sweeps.append(c)

    tot = {k: sum(s[k] for s in sweeps) for k in ("visits", "slot1_visits", "tasks", "dry", "no_upwind", "no_bins", "computing", "sordup", "bsbt",
                                                   "sector_bins", "sector_bins_sordup", "sector_bins_bsbt", "levels", "chain_depth")}
    tot["per_sweep"] = [{"sweep": s["sweep"], "levels": s["levels"], "chain_depth": s["chain_depth"],
                         "tasks": s["tasks"], "computing": s["computing"], "dry": s["dry"], "max_width": s["max_width"]}
                        for s in sweeps]
    tot["sector_dirs_min"] = min(s["sector_dirs_min"] for s in sweeps if s["sector_dirs_min"] is not None)
    tot["sector_dirs_max"] = max(s["sector_dirs_max"] for s in sweeps)
    tot["max_width"] = max(s["max_width"] for s in sweeps)
    tot["max_computing_width"] = max(s["max_computing_width"] for s in sweeps)
    tot["active_points"] = len(active_coords)
    tot["wet_points"] = len(wet_coords)
    tot["dry_points"] = len(active_coords) - len(wet_coords)
    tot["computing_points"] = len(comp_coords)  # distinct grid coordinates with >=1 computing visit
    tot["task_class_histogram"] = {"dry": tot["dry"], "no_upwind": tot["no_upwind"], "no_bins": tot["no_bins"],
                                   "sordup": tot["sordup"], "bsbt": tot["bsbt"]}
    tot["level_width_histogram"] = [[w, n] for w, n in sorted(iter_width_hist.items())]
    # rows [w_tot, w_comp, w_dry, w_sordup, w_bsbt, bins_sordup, bins_bsbt, dirs_min, dirs_max, n_levels] (topt.py LEVEL_ROW)
    tot["level_comp_width_histogram"] = [list(k) + [n] for k, n in sorted(iter_comp_width_hist.items())]
    tot["level_comp_width_histogram_fields"] = ["w_tot", "w_comp", "w_dry", "w_sordup", "w_bsbt", "bins_sordup", "bins_bsbt",
                                                "dirs_min", "dirs_max", "n_levels"]
    # Diagnostic only (ADR-0004 §1): sweeps with equal IYSTEP — speculative 2-pass fusion is UNPROVEN
    # for cross-sweep WAR/RAW on reversed X traversal and is never used in scoreable four-sweep bounds.
    groups, g = [], []
    for si in range(4):
        if g and cols["IYSTEP"][si] != cols["IYSTEP"][g[-1]]:
            groups.append(g)
            g = []
        g.append(si)
    groups.append(g)
    tot["pass_groups_diagnostic"] = [[si + 1 for si in g] for g in groups]
    tot["pass_group_points_diagnostic"] = [len({(ix, iy) for si in g for (ix, iy, _, _) in comp_sets[si]}) for g in groups]
    tot["computing_points_per_pass_group_diagnostic"] = sum(tot["pass_group_points_diagnostic"])
    # Steady-state iteration chain increment across own-point cross-sweep edges (diagnostic horizon H)
    prev, longest = {}, []
    for _it in range(4):
        for si in range(4):
            cur = {}
            for (ix, iy, ksx, ksy) in comp_sets[si]:  # serial visitation order: upwind points come first
                cur[(ix, iy)] = 1 + max(cur.get((ix + ksx, iy), 0), cur.get((ix, iy + ksy), 0), prev.get((ix, iy), 0))
            prev = cur
        longest.append(max(prev.values()) if prev else 0)
    tot["chain_iteration_own_edges"] = longest[-1] - longest[-2]
    tot["chain_iteration_longest_path_by_iteration"] = longest
    shape = dict(mxc=mxc, myc=myc, mcgrd=mcgrd, mdc=mdc, msc=msc, bins=mdc * msc)
    return shape, sweeps, tot


def item(name, count, each, source, label="S", **extra):
    """One counted item. Units (topt.py checks count == per_unit x census units of its task_class, exactly):
    unit 'task' (computing tasks of the class), 'bin' (sector bins of the class), 'row' (sector bins - MSC per task:
    SOLMAT rows below the first direction), 'dry' (dry visits), 'wet_point' / 'active_point' (convergence pass)."""
    d = {"name": name, "count": count, "each": each, "source": source, "label": label}
    d.update(extra)
    return d


def bench_probe(shape, tot, opts):
    """Probe kernel of lane m0-core (src/core/probe.h:42-98): not physics, first kernel timed on a card."""
    N = shape["bins"]
    comp = tot["tasks"] - tot["dry"] - tot["no_upwind"]  # no sector: every wet task with both upwind points computes
    fused = tot["computing_points_per_pass_group_diagnostic"]
    ws_bytes = (2 * N + 1) * 4
    eff_opts = {k: 0 for k in OPTION_KEYS}
    eff_opts["FULCIR"] = opts["FULCIR"]
    eff_opts["KSPHER"] = opts["KSPHER"]
    eff_opts["kernel"] = "m0_probe"
    T = dict(task_class="common", unit="task")
    return {
        "status": "candidate",
        "what": "probe point kernel of lane m0-core on the real schedule (src/core/probe.h)",
        "effective_options": eff_opts,
        "task_class_mode": "homogeneous",
        "iteration_boundary": "four serial sweeps (probe_point 1..4), no convergence pass",
        "computing_tasks": comp,
        "sordup_tasks": 0,
        "bsbt_tasks": 0,
        "dry_tasks": tot["dry"],
        "bytes": [
            item("own spectrum read (phase 1 blend)", comp, 4 * N, "src/core/probe.h:71-78", key="probe_own_read", per_unit=1,
                 direction="read", role="sweep_compulsory", count_fused_unproven=fused, **T),
            item("own spectrum written (phase 3)", comp, 4 * N, "src/core/probe.h:97", key="probe_own_write", per_unit=1,
                 direction="write", role="sweep_compulsory", count_fused_unproven=fused, **T),
            item("dry visit spectrum zeroing write (AC2 = 0)", tot["dry"], 4 * N, "src/core/probe.h:51-55", key="probe_dry_write",
                 per_unit=1, direction="write", role="dry_write", task_class="common", unit="dry"),
        ],
        "ops": [
            item("phase 1: blend of own and two upwind spectra, divide, square", comp * N, {"mul": 4, "add": 2, "div": 1}, "src/core/probe.h:71-78",
                 key="probe_phase1", per_unit=N, **T),
            item("phase 2: serial fold and tree fold", comp * N, {"add": 2}, "src/core/probe.h:82-89", key="probe_phase2", per_unit=N, **T),
            item("phase 3: rescale and write", comp * N, {"mul": 1, "add": 1}, "src/core/probe.h:91-97", key="probe_phase3", per_unit=N, **T),
            item("phase 3: per-task factors", comp, {"div": 2, "sqrt": 1, "mul": 2}, "src/core/probe.h:91-96", key="probe_task_factors",
                 per_unit=1, **T),
        ],
        "ops_branch_witness": [],
        "ops_convergence": [],
        "hoistable": [],
        "d2h_convergence_bytes_reference": 0,
        "d2h_convergence_bytes_device_reduced": 0,
        "cta_footprint": {
            "threads_per_cta": 128,
            "smem_min_bytes": ws_bytes,
            "smem_witness_bytes": ((ws_bytes + 255) // 256) * 256,
            "regs_per_thread_witness": 32,
            "upwind_read_bytes": {"common": {"task": 2 * 4 * N, "bin": 0}},
            "upwind_read_bytes_per_comp_task": 2 * 4 * N,
            "task_desc_bytes": 24,
            "source": "src/core/probe.h:20-40",
        },
        "path": {
            "chain_tasks": tot["chain_iteration_own_edges"],
            "chain_tasks_sum_of_sweeps": tot["chain_depth_probe"],
            "cross_sweep_hops": 0,
            "levels": tot["levels"],
            "per_task": [
                {"pattern": "mul", "count": 1, "why": "0.25*u of the upwind value that arrives last"},
                {"pattern": "add", "count": 1, "why": "its addition into the blend"},
                {"pattern": "div_num", "count": 1, "why": "w = a / bin constant"},
                {"pattern": "add", "count": N, "fold": True, "why": "s = s + w(i): fold in serial bin order, controls rescale branch"},
                {"pattern": "mul", "count": 1, "why": "w*f (f = 1 when fold stays below cap)"},
                {"pattern": "add", "count": 1, "why": "+ 0.001*rms"},
            ],
            "source": "src/core/probe.h:71-97",
        },
        "serial_extra_per_task": [],
    }


# Registered per-bin coefficient work of the coupled SOLMAT groups (topt.py REGISTERED_COEFF_OPS holds the same
# numbers independently and checks equality): SORDUP sector bin (SPROXY, SORDUP, STRSD) and BSBT sector bin (SPROXY, STRSXY, STRSD).
COEFF_OPS = {"sordup": {"mul": 31.0, "add": 10.0}, "bsbt": {"mul": 21.0, "add": 6.0}}
FACTOR_OPS_PER_ROW = {"mul": 1.0, "add": 1.0, "div": 1.0}  # SOLMAT tridiagonal elimination of one row (swancom1.ftn:6418-6431)


def bench_transport(shape, tot, opts, all_bsbt=False, live_factorization=False, isurf=0):
    """Transport slice of lane m1a-transport, stationary, sources off (isurf = 0), or the transport part of full physics.
    One computing visit of SWOMPU (swancom1.ftn:2485-3842) + post-sweep convergence pass (INSAC:5074-5111).
    SOLMAT matrix factorization is strictly coupled to SORDUP/BSBT coefficient recomputation when stationary
    (sources off), and moved to mandatory live ops when live_factorization=True (full physics).
    Distinguishes:
      - strict Cartesian BSBT (swancom5.ftn:2151-2156, 4 separately rounded action products) vs spherical
        COSLAT branch (swancom5.ftn:2157-2169, +2 COSLAT mul/div per bin);
      - mandatory unconditional SINTGRL ops for L (swancom1.ftn:5802-5809) vs ETOT>0 guarded positive-energy
        ops_branch_witness for U (swancom1.ftn:5831-5899);
      - EMAX (swancom1.ftn:5813) is used only under ISURF >= 1 (5817-5827): counted only when isurf >= 1."""
    D, F, N = shape["mdc"], shape["msc"], shape["bins"]
    comp = tot["computing"]
    kspher = int(opts["KSPHER"])
    get_irefr = int(opts["IREFR"])
    if all_bsbt:
        so_tasks, bs_tasks = 0, comp
        so, bs = 0, tot["sector_bins"]
    else:
        so_tasks, bs_tasks = tot["sordup"], tot["bsbt"]
        so, bs = tot["sector_bins_sordup"], tot["sector_bins_bsbt"]
    sec = tot["sector_bins"]
    rows_so = so - so_tasks * F
    rows_bs = bs - bs_tasks * F
    rows = rows_so + rows_bs
    nmin = tot["sector_dirs_min"]
    nmax = tot["sector_dirs_max"]
    cgo_in = 4.0 * comp * F / sec if sec > 0 else 0.0
    fused = tot["computing_points_per_pass_group_diagnostic"]
    own_edges = get_irefr != 0  # STRSD reads own bins next to sector written by previous sweep (swancom5.ftn:3950-4038)

    eff_opts = {k: 0 for k in OPTION_KEYS}
    eff_opts["IREFR"] = get_irefr
    eff_opts["NSTATC"] = 0
    eff_opts["PROPSC"] = 1 if all_bsbt else int(opts["PROPSC"])
    eff_opts["FULCIR"] = int(opts["FULCIR"])
    eff_opts["KSPHER"] = kspher
    eff_opts["ISURF"] = int(isurf)

    CT = dict(task_class="common", unit="task")
    CB = dict(task_class="common", unit="bin")
    CR = dict(task_class="common", unit="row")
    # Strict BSBT RHS ops: Cartesian (KSPHER==0) has 4 separately rounded action products (swancom5.ftn:2153-2156);
    # spherical (KSPHER>0) takes the COSLAT branch (swancom5.ftn:2162-2168) with +2 mul and +2 div per bin.
    if kspher == 0:
        bsbt_rhs_item = item(
            "BSBT right-hand side (Cartesian KSPHER=0): four separately rounded upwind action products and their sum",
            bs, {"mul": 4, "add": 3}, "swancom5.ftn:2151-2156 STRSXY", key="bsbt_rhs", task_class="bsbt", unit="bin", per_unit=1)
    else:
        bsbt_rhs_item = item(
            "BSBT right-hand side (spherical KSPHER>0 COSLAT branch): four upwind action products plus two COSLAT mul/div and their sum",
            bs, {"mul": 6, "add": 3, "div": 2}, "swancom5.ftn:2157-2169 STRSXY", key="bsbt_rhs", task_class="bsbt", unit="bin", per_unit=1)

    # Mandatory unconditional ops (charged in H, L, and U): SINTGRL guard-minimum ETOT (swancom1.ftn:5802-5809) + transport solve
    ops = [
        item("SINTGRL (mandatory): SUM(AC2,DIM=1) over directions for every frequency", comp * (N - F), {"add": 1},
             "swancom1.ftn:5803 SINTGRL", key="sintgrl_dir_sum", per_unit=N - F, **CT),
        item("SINTGRL (mandatory): ETOT_DSIG scaling and ETOT sum per frequency", comp * F, {"mul": 2, "add": 1},
             "swancom1.ftn:5803-5805 SINTGRL", key="sintgrl_etot", per_unit=F, **CT),
        item("SINTGRL (mandatory): ETOT high-frequency tail ETOT_DSIG(MSC)*PWTAIL(6)/FRINTF", comp, {"mul": 1, "add": 1, "div": 1},
             "swancom1.ftn:5809 SINTGRL", key="sintgrl_tail", per_unit=1, **CT),
    ]
    if int(isurf) >= 1:
        ops.append(item("SINTGRL (ISURF>=1 only): EMAX = 0.25*(PSURF(2)*DEP2)**2 for the breaking limit test", comp, {"mul": 3},
                        "swancom1.ftn:5813-5817 SINTGRL", key="sintgrl_emax", per_unit=1, **CT))
    ops += [
        item("SORDUP right-hand side: four upwind terms and their sum", so, {"mul": 4, "add": 3},
             "swancom5.ftn:2446-2535 SORDUP", key="sordup_rhs", task_class="sordup", unit="bin", per_unit=1),
        bsbt_rhs_item,
        item("STRSD explicit neighbours outside the sector: two adds per bin", sec, {"add": 2},
             "swancom5.ftn:3950-4038 STRSD", key="strsd_adds", per_unit=1, **CB),
        item("STRSD explicit neighbour products", comp * F, {"mul": 2},
             "swancom5.ftn:3950-4038 STRSD", key="strsd_products", per_unit=F, **CT),
        item("SOLMAT forward elimination of the right-hand side", rows, {"mul": 1, "add": 1},
             "swancom1.ftn:6418-6431 SOLMAT", key="solmat_forward_rhs", per_unit=1, **CR),
        item("SOLMAT last pivot divide", comp * F, {"div": 1},
             "swancom1.ftn:6440-6445 SOLMAT", key="solmat_last_pivot", per_unit=F, **CT),
        item("SOLMAT back substitution", rows, {"mul": 1, "add": 1, "div": 1},
             "swancom1.ftn:6450-6465 SOLMAT", key="solmat_back", per_unit=1, **CR),
        item("RESCALE: ATOT and ATOTP folds over the sector", sec, {"add": 2},
             "swancom1.ftn:8289-8326 RESCALE", key="rescale_folds", per_unit=1, **CB),
    ]
    if live_factorization:
        ops.append(item("SOLMAT matrix factorisation (live: sources modify IMATDA each iteration)", rows, dict(FACTOR_OPS_PER_ROW),
                        "swancom1.ftn:6418-6431 SOLMAT", key="solmat_factor_live", per_unit=1, **CR))

    # Branch-specific witness-only ops guarded by IF (ETOT .GT. 0.) (swancom1.ftn:5831-5899): NOT assumed mandatory in L, charged in witness U
    ops_branch_witness = [
        item("SINTGRL (branch ETOT>0, witness U only): ACTOT/ETOTn/UB2/AB2/UT2 moment folds per frequency", comp * F,
             {"mul": 6, "add": 10, "div": 5}, "swancom1.ftn:5831-5863 SINTGRL", key="sintgrl_moments", per_unit=F, **CT),
        item("SINTGRL (branch ETOT>0, witness U only): tails, mean parameters, HS, UBOT, ABRBOT, TMBOT, URMSTOP", comp,
             {"mul": 16, "add": 5, "div": 10, "sqrt": 5, "tanh": 1}, "swancom1.ftn:5866-5898 SINTGRL", key="sintgrl_params", per_unit=1, **CT),
    ]

    hoistable = [
        {"name": "direction mask (SWPSEL) per task", "key": "hoist_mask", "count": comp, "ops": {"mul": 6 * D, "add": 2 * D},
         "table_bytes": 8, "input_bytes": 0, "task_class": "common", "unit": "task", "per_unit": 1,
         "source": "swancom5.ftn:562-566 SWPSEL, 1072-1073 SPROXY", "label": "S"},
        {"name": "refraction factors CA, DCDX, DCDY per frequency (SPROSD)", "key": "hoist_refraction", "count": comp * F,
         "ops": {"mul": 8, "add": 4, "div": 6}, "table_bytes": 12, "input_bytes": 4, "task_class": "common", "unit": "task", "per_unit": F,
         "source": "swancom5.ftn:1551-1593 SPROSD", "label": "S"},
    ]
    for tc, nb, nrows, src in (("sordup", so, rows_so, "swancom5.ftn:1072-1073, 2446-2535, 3950-4038; swancom1.ftn:6418-6431 SOLMAT"),
                               ("bsbt", bs, rows_bs, "swancom5.ftn:1072-1073, 2148-2193, 3950-4038; swancom1.ftn:6418-6431 SOLMAT")):
        if nb <= 0:
            continue
        coupled = not live_factorization
        f_mean = (nrows / float(nb)) if coupled else 0.0
        coeff = dict(COEFF_OPS[tc])
        ops_mean = {"mul": coeff["mul"] + f_mean * FACTOR_OPS_PER_ROW["mul"], "add": coeff["add"] + f_mean * FACTOR_OPS_PER_ROW["add"]}
        if coupled:
            ops_mean["div"] = f_mean * FACTOR_OPS_PER_ROW["div"]
        hoistable.append({
            "name": "matrix coefficients of a %s sector bin%s" % (tc.upper(), " + coupled SOLMAT factorisation" if coupled else ""),
            "key": "hoist_coeff_" + tc,
            "count": nb,
            "ops": ops_mean,
            "coeff_ops": coeff,
            "factor_ops_per_row": dict(FACTOR_OPS_PER_ROW) if coupled else {},
            "factor_rows": nrows if coupled else 0,
            "table_bytes": 28,  # X/Y upwind coefficients + tridiagonal/factored matrix words (strict, separately rounded)
            "input_bytes": cgo_in,
            "task_class": tc,
            "unit": "bin",
            "per_unit": 1,
            "coupled_factorization": coupled,
            "source": src + ("; tools/roof/roofmix.cu" if tc == "sordup" else ""),
            "label": "S",
        })

    upwind_bytes_total = 4 * so * 4 + 2 * bs * 4  # 4 upwind sector bins for SORDUP, 2 for BSBT (witness only: L2 misses)
    upwind_so_per_task = (4 * so * 4 / float(so_tasks)) if so_tasks > 0 else 0.0
    upwind_bs_per_task = (2 * bs * 4 / float(bs_tasks)) if bs_tasks > 0 else 0.0
    compact_smem = (4 * nmax * F + 164) * 4  # 4 sector planes + 164 auxiliary floats (ADR-0004 §4 Priority 1)
    full_smem = (4 * D * F + 164) * 4
    return {
        "status": "candidate",
        "what": "structured transport slice (%s + refraction + SOLMAT + RESCALE + SINTGRL + INSAC convergence pass), sources off, stationary terms only"
                % ("BSBT on every task" if all_bsbt else "SORDUP with BSBT fall-back"),
        "effective_options": eff_opts,
        "task_class_mode": "all_bsbt" if all_bsbt else "mixed_sordup_bsbt",
        "iteration_boundary": "four serial sweeps (SWOMPU 1..4) + post-sweep convergence pass (INSAC/SACCUR) + convergence record visibility",
        "computing_tasks": comp,
        "sordup_tasks": so_tasks,
        "bsbt_tasks": bs_tasks,
        "dry_tasks": tot["dry"],
        "bytes": [
            item("own spectrum read (SINTGRL sums all bins; SOLPRE and STRSD read own bins outside the sector)", comp, 4 * N,
                 "swancom1.ftn:5794-5897 SINTGRL, 6204-6217 SOLPRE; swancom5.ftn:3950-4038 STRSD", key="own_read", per_unit=1,
                 direction="read", role="sweep_compulsory", count_fused_unproven=fused, **CT),
            item("solved sector bins written", sec, 4, "swancom1.ftn:6418-6465 SOLMAT, 8289-8326 RESCALE", key="sector_write", per_unit=1,
                 direction="write", role="sweep_compulsory", **CB),
            item("COMPDA columns written (HS, QB, UBOT, TMBOT, URSELL, BIPHAS)", comp, 6 * 4, "swancom1.ftn:5794-5897, 3491", key="compda_write",
                 per_unit=1, direction="write", role="sweep_compulsory", count_fused_unproven=fused, **CT),
            item("dry visits AC2 + JHS zeroing writes", tot["dry"], 4 * N + 4, "swancom1.ftn:3289-3297 SWOMPU", key="dry_write", per_unit=1,
                 direction="write", role="dry_write", task_class="common", unit="dry"),
            item("convergence pass AC2 full-spectrum read across wet points", tot["wet_points"], 4 * N,
                 "swancom1.ftn:2270-2285 SACCUR, 5074-5111 INSAC", key="conv_read", per_unit=1, task_class="common", unit="wet_point",
                 direction="read", role="convergence_pass"),
            item("convergence pass HSACC2/SACC2 writes across active points", tot["active_points"], 2 * 4,
                 "swancom1.ftn:5099-5109 INSAC", key="conv_write", per_unit=1, task_class="common", unit="active_point",
                 direction="write", role="convergence_pass"),
        ],
        "ops": ops,
        "ops_branch_witness": ops_branch_witness,
        "ops_convergence": [
            item("INSAC: SME_B and SME_T spectral moment folds", tot["wet_points"] * N, {"mul": 2, "add": 2},
                 "swancom1.ftn:5085-5092 INSAC", key="insac_moments", task_class="common", unit="wet_point", per_unit=N),
            item("INSAC: HSACC2 and SACC2 per wet point", tot["wet_points"], {"mul": 5, "div": 1, "sqrt": 1},
                 "swancom1.ftn:5093-5105 INSAC", key="insac_point", task_class="common", unit="wet_point", per_unit=1),
        ],
        "hoistable": hoistable,
        "d2h_convergence_bytes_reference": 2 * 4 * shape["mcgrd"],
        "d2h_convergence_bytes_device_reduced": 64,
        "cta_footprint": {
            "threads_per_cta": 128,
            "smem_min_bytes": compact_smem,
            "smem_witness_bytes": ((compact_smem + 255) // 256) * 256,
            "smem_full_tile_bytes": full_smem,
            "regs_per_thread_witness": 64,
            "upwind_read_bytes": {"sordup": {"task": 0, "bin": 4 * 4}, "bsbt": {"task": 0, "bin": 2 * 4}},
            "upwind_read_bytes_per_comp_task": upwind_bytes_total / float(comp) if comp else 0.0,
            "upwind_read_bytes_per_sordup_task": upwind_so_per_task,
            "upwind_read_bytes_per_bsbt_task": upwind_bs_per_task,
            "task_desc_bytes": 68,
            "task_desc_compact_bytes": 32,
            "source": "docs/consortium/design_audit_v14_astra.md §4; docs/adr/ADR-0004-roofline-fp-and-host-fixes.md §4",
        },
        "path": {
            "chain_tasks": tot["chain_iteration_own_edges"] if own_edges else max(s_["chain_depth"] for s_ in tot["per_sweep"]),
            "chain_tasks_sum_of_sweeps": tot["chain_depth"],
            "cross_sweep_hops": 4 if own_edges else 0,
            "cross_exit_per_task": [
                {"pattern": "mul", "count": 1, "why": "as per_task"},
                {"pattern": "add", "count": 1, "why": "as per_task"},
                {"pattern": "fwd_rhs", "count": nmin - 1, "why": "forward elimination"},
                {"pattern": "div_num", "count": 1, "why": "last pivot: first solved value"},
            ],
            "levels": tot["levels"],
            "sector_dirs": nmin,
            "per_task": [
                {"pattern": "mul", "count": 1, "why": "product of the upwind action that arrives last with its coefficient"},
                {"pattern": "add", "count": 1, "why": "its addition into the right-hand side IMATRA"},
                {"pattern": "fwd_rhs", "count": nmin - 1, "why": "SOLMAT forward elimination of the right-hand side over the sector"},
                {"pattern": "div_num", "count": 1, "why": "SOLMAT last pivot"},
                {"pattern": "back", "count": nmin - 1, "why": "SOLMAT back substitution down to the first sector direction; RESCALE without negative value not charged"},
            ],
            "source": "swancom5.ftn:2148-2193; swancom1.ftn:6418-6465, 8289-8326",
        },
        "serial_extra_per_task": [
            {"pattern": "add", "count": D, "why": "SINTGRL fold over directions"},
            {"pattern": "muladd", "count": 3 * F, "why": "SINTGRL frequency folds by leader (three ordered sums)"},
            {"pattern": "fwd_full", "count": nmin - 1, "why": "SOLMAT elimination with the matrix (not pre-factorised)"},
            {"pattern": "add", "count": 2 * nmin, "why": "RESCALE ATOT/ATOTP ordered folds"},
        ],
    }


def bench_full_physics(shape, tot, opts):
    """Full physics of this case's option set, per routine: PROVISIONAL, never scoreable until ported and censused."""
    t = bench_transport(shape, tot, opts, all_bsbt=opts["PROPSC"] == 1, live_factorization=True, isurf=int(opts["ISURF"]))
    D, F, N = shape["mdc"], shape["msc"], shape["bins"]
    comp, sec = tot["computing"], tot["sector_bins"]
    CT = dict(task_class="common", unit="task")
    CB = dict(task_class="common", unit="bin", per_unit=1)
    extra_ops, extra_bytes = [], []
    if opts["IWIND"] > 0:
        extra_ops.append(item("SWIND3-5 wind input (IWIND=%d): linear + exponential growth per sector bin" % opts["IWIND"], sec,
                              {"mul": 14, "add": 8, "div": 2}, "swancom2.ftn SWIND3/SWIND4/SWIND5", "I", key="fp_wind", **CB))
    if opts["IWCAP"] > 0:
        extra_ops.append(item("SWCAP whitecapping (IWCAP=%d): saturation spectrum per frequency; 2 powf + 2 tanhf per frequency and computing visit "
                              "(oracle libm census at Haringvliet: 21.49 M powf, 21.16 M tanhf in 17 iterations = 2.03 / 2.00 per visit and frequency)"
                              % opts["IWCAP"], comp * F, {"mul": 20, "add": 10, "div": 4, "pow": 2, "tanh": 2},
                              "swancom2.ftn:2556-2587 SWCAP8; docs/consortium/kernel_review1_astra.md §C.4 census", "M", key="fp_wcap_freq", per_unit=F, **CT))
        extra_ops.append(item("SWCAP whitecapping applied per sector bin", sec, {"mul": 4, "add": 2}, "swancom2.ftn SWCAP8", "I", key="fp_wcap_bin", **CB))
    if opts["IBOT"] > 0:
        extra_ops.append(item("SBOT bottom friction (IBOT=%d) per sector bin" % opts["IBOT"], sec, {"mul": 3, "add": 1}, "swancom2.ftn SBOT", "I", key="fp_bot", **CB))
    if opts["ISURF"] > 0:
        extra_ops.append(item("SSURF depth-induced breaking (ISURF=%d) per sector bin" % opts["ISURF"], sec, {"mul": 3, "add": 2}, "swancom2.ftn SSURF", "I", key="fp_surf", **CB))
        extra_ops.append(item("FRABRE breaker fraction per task (iteration with exp)", comp, {"mul": 40, "add": 30, "div": 8, "exp": 6},
                              "swancom2.ftn FRABRE", "I", key="fp_frabre", per_unit=1, **CT))
    if opts["IQUAD"] > 0:
        extra_ops.append(item("SWSNL2 quadruplets DIA (IQUAD=%d): 16 shifted energy operands per bin, two source slabs" % opts["IQUAD"], comp * N,
                              {"mul": 44, "add": 36}, "swancom4.ftn:1454-1486 SWSNL2", "I", key="fp_quad_bins", per_unit=N, **CT))
        extra_ops.append(item("SWSNL2 sector update with 16 shifted operands", sec, {"mul": 20, "add": 18}, "swancom4.ftn:1505-1546 SWSNL2", "I", key="fp_quad_sector", **CB))
    if opts["ITRIAD"] > 0:
        extra_ops.append(item("SWDCTA triads (ITRIAD=%d): F(F-1)/2 frequency pairs per visited direction, four contributions each" % opts["ITRIAD"],
                              sec // F * (F * (F - 1) // 2), {"mul": 10, "add": 8}, "swancom4.ftn:4319-4376 SWDCTA", "I", key="fp_triad", task_class="common", unit="bin", per_unit=(F - 1) / 2.0))
        extra_bytes.append(item("triad table QTRI2 read (DCTA collinear: 2*F(F-1)/2 words per point)", comp, 2 * (F * (F - 1) // 2) * 4,
                                "swanmain.ftn:4460-4482; docs/KERNEL_DESIGN.md §4.4", "S", key="fp_triad_table", per_unit=1,
                                direction="read", role="sweep_compulsory", **CT))
    extra_ops.append(item("limiter (PHILIM / HJLIM) and ADDDIS per sector bin", sec, {"mul": 6, "add": 4, "div": 1},
                          "swancom1.ftn SWOMPU limiter block, ADDDIS", "I", key="fp_limiter", **CB))
    extra_bytes.append(item("COMPDA columns read (depth, wind, friction, USTAR, ...)", comp, 12 * 4, "swancom1.ftn SWOMPU argument list", "I", key="fp_compda_read", per_unit=1,
                            direction="read", role="sweep_compulsory", **CT))
    t["status"] = "provisional"
    t["what"] = "full physics of the case's option set — per-routine source estimate, NOT scoreable before the routines are ported and censused"
    t["effective_options"] = dict(opts)
    t["options"] = opts
    t["ops"] = t["ops"] + extra_ops
    t["bytes"] = t["bytes"] + extra_bytes
    t["cta_footprint"]["regs_per_thread_witness"] = 96
    t["unknown"] = [
        "exact per-bin operation counts of SWIND*, SWCAP8, SBOT, SSURF, SWSNL2, SWDCTA, limiter [U until ported; the I rows are loop-body estimates]",
        "first iteration (PRECOR: IWIND=2, no whitecapping/quadruplets, SPREDT) differs from the steady iteration counted here [S, FINDINGS S3]",
        "frozen math (KSCIP1 sinh, FAC3WW log/pow) is epoch work on the host (ADR-0002 §4.2) and not in the per-iteration count",
        "spherical coordinates (KSPHER > 0): STRSXY COSLAT branch is counted in strict BSBT; SPROXY/SPROSD spherical factors and extra refraction term remain [U]",
        "on-path chain: sources add to diagonal and RHS from OWN spectrum (off path); limiter after solve adds on-path ops per bin [U]",
    ]
    return t


def main():
    ap = argparse.ArgumentParser()
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--capsule", help="dispatch-entry capsule of the hosted binary")
    src.add_argument("--oracle-mat", help="serial-oracle BLOCK 'COMPGRID' ... LAYOUT 3 DEPTH BOTLEV output (with --cases)")
    ap.add_argument("--cases", help="tests/perf/cases.json: grid and options of the case from its deck (oracle mode)")
    ap.add_argument("--case", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--census-only", action="store_true", help="write only shape, options and census (cross-check of the two sources)")
    a = ap.parse_args()
    if a.capsule:
        get, sha, nbytes = read_capsule(a.capsule)
        G = inputs_from_capsule(get)
        source = {"kind": "capsule", "sha256": sha, "bytes": nbytes, "epoch": get("meta.epoch"), "producer": get("meta.producer")}
    else:
        if not a.cases:
            sys.exit("counts: --oracle-mat needs --cases")
        info = [c for c in rj.load(a.cases)["cases"] if c["case"] == a.case]
        if len(info) != 1 or "grid" not in info[0]:
            sys.exit("counts: case %s has no grid/options entry in %s" % (a.case, a.cases))
        mat, sha, nbytes = read_mat5(a.oracle_mat)
        G = inputs_from_oracle(mat, info[0])
        source = {"kind": "oracle-depth", "sha256": sha, "bytes": nbytes,
                  "what": "pristine serial oracle, one iteration, BLOCK 'COMPGRID' DEPTH BOTLEV; grid and options from the deck (cases file)"}
    shape, sweeps, tot = census(G)
    opts = G["options"]
    tot["chain_depth_probe"] = tot["chain_depth"] if tot["no_bins"] == 0 else None
    if tot["chain_depth_probe"] is None:
        sys.exit("counts: tasks without a sector bin exist; the probe chain needs its own pass (not implemented)")
    out = {
        "schema": SCHEMA,
        "case": a.case,
        "source": source,
        "shape": shape,
        "options": opts,
        "census": {"sweeps": sweeps, "iteration": tot,
                   "source": "serial visitation swancom1.ftn:1949-1990; task classes swancom1.ftn:3046-3142, 3289-3300, 3409; "
                             "sector swancom5.ftn:150-192, 562-566"},
    }
    if not a.census_only:
        out["batch_rule"] = "bytes and operations scale with B; ready width scales with B; the dependency chain is shared by the B cases (ADR-0003/ADR-0004)"
        out["benchmarks"] = {
            "probe": bench_probe(shape, tot, opts),
            "transport": bench_transport(shape, tot, opts),
            "transport_bsbt": bench_transport(shape, tot, opts, all_bsbt=True),
            "full_physics": bench_full_physics(shape, tot, opts),
        }
    rj.dump(out, a.out)
    t = tot
    print("counts %s: %d tasks/iteration (%d active/%d wet/%d computing pts), %d computing (%d SORDUP, %d BSBT, %d dry), %d sector bins, %d levels, chain %d"
          % (a.case, t["tasks"], t["active_points"], t["wet_points"], t["computing_points"], t["computing"], t["sordup"], t["bsbt"], t["dry"],
             t["sector_bins"], t["levels"], t["chain_depth"]))


if __name__ == "__main__":
    main()
