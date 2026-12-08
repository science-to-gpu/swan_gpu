#!/usr/bin/env python3
"""Sub-source savepoint census and branch witnesses of one `inst` run (lane m1b-fixtures).

  srccensus.py <sp.swgsp> --case NAME --out JSON [--expect tests/m1b_fixtures/expect.json] [--absent]

Reads a savepoint file written with SWG_SP_SRCPHASE=1 (oracle/tools/swgsp.ftn90, records inserted by
oracle/tools/instrument.py) and checks, task by task, against the option state the file itself records
(iter.opt of the task's iteration, solve.dims):

  schema     EXACT record multiset (lane m1b-fixtures Pass 1 finding 1): every sub-source record has its registered
             class (pt.* = 2 point phase, iter.stpc.in.* = 1 state), dtype, shape and key; every task carries EXACTLY the
             sub-source names its options require -- each once, none extra -- and every iteration-state iteration
             (iter.AC2 key) carries each iter.stpc.in.* record exactly once, at no other key.  Required per task on the
             computed path (pt.psel.IDTOT > 0): pt.src.<stage>.IMATRA/.IMATDA + the stage scalars for each ACTIVE stage of
             that iteration (sbot IBOT>=1, surf ISURF>=1, wind IWIND>=1, wcap IWCAP>=1, triad ITRIAD>0, snl2 IQUAD>=1;
             SOURCE, swancom1.ftn:7336-7779), pt.src.triad.QTL2 when ITRIAD is 1, 11 or 5, pt.src.wcap.MWCAPDEF +
             .MWCAP when IWCAP>=1; pt.dspher.CADIN on every task that passed the early returns when KSPHER>0 and IREFR/=0
             (3398-3406); nothing on an early-return task.
  finite     EVERY sub-source payload (incl. iter.stpc.in.*, MWCAP) is finite (no NaN / Inf).
  MWCAP      pt.src.wcap.MWCAPDEF = the applicability of the 11 M_WCAP moments derived from this task's SINTGRL
             (pt.intgrl.ETOT > 0, EDRKTOT > 0; swancom1.ftn:5785-5886) and pt.src.wcap.MWCAP holds exactly the defined ones.
  identity   MANDATORY whenever applicable (no Bragg / obstacle term after the last stage: IBRAG=0, NUMOBS=0): every
             computed task has pt.source.SWMATR and the snapshot of its LAST active stage equals SWMATR(:,:,JMATR/JMATD)
             bit for bit (SOURCE zeroes IMATRA/IMATDA, 7291-7294, so the first stage starts from zero and SBOT's IMATRA
             stays 0).  DSPHER input/output: pt.prosd.CAD (after DSPHER) differs from pt.dspher.CADIN on the sector.
  witnesses  branch counts (each documented below) and the oracle-quirk witnesses Q2 / Q3.
  comparison the matrix SOURCE hands to ACTION (pt.source.SWMATR, the identity reference) is schema-checked like a
             sub-source record (class 2, REAL*4, shape (MDC, MSC, MSWMATR) with MSWMATR of solve.dims (= JLEK1,
             swancom1.ftn:989), task key) and must be finite; it is recorded AT MOST ONCE per task (a duplicate is never
             resolved by reading the first copy -- lane m1b-fixtures Pass 2 finding 1).
  STPC key   iter.stpc.in.* is written once per iteration after the LAST sweep of SWCOMP's structured sweep loop
             (DO 410 SWPDIR = 1, 4 ... 410 CONTINUE, swancom1.ftn:1698/2099; SACCUR/SWSTPC inputs before 2270): its key is
             EXACTLY (isolve, it, iter, sweep = 4, 0, 0, 0) -- a record at any other sweep fails (Pass 2 finding 1).

--absent: the file must contain NO sub-source record at all (SWG_SP_SRCPHASE unset/0: backward compatibility).
--expect: pre-registered minimum witness counts per case; a witness below its minimum FAILS the census.
Exit 0 = PASS.
"""
import argparse, json, os, sys
from collections import Counter, defaultdict

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "tools"))
from swgio import SwgspFile  # noqa: E402

STAGES = (("sbot", "IBOT", 1), ("surf", "ISURF", 1), ("wind", "IWIND", 1), ("wcap", "IWCAP", 1),
          ("triad", "ITRIAD", 1), ("snl2", "IQUAD", 1))
SCALARS = {"sbot": ("ABRBOT", "UBOT"), "surf": ("QBLOC", "HM", "ETOT", "KTETA", "SMEBRK", "DISBK"),
           "wind": ("UFRIC", "FPM"), "wcap": (), "triad": ("URSELL", "BIPHAS"), "snl2": ("URSELL",)}
STPC = ("HSAC0", "HSAC1", "HSAC2", "SACC0", "SACC1", "SACC2", "HSDIFC", "TMDIFC")
STPC_SWEEP = 4              # last SWPDIR of SWCOMP's sweep loop (swancom1.ftn:1698 DO 410 SWPDIR = 1, 4; 2099)
SWMATR_SRC = "pt.source.SWMATR"
SUB_PREFIX = ("pt.src.", "pt.dspher.", "iter.stpc.in.")
REAL, INT = (2, 4), (1, 4)
# M_WCAP moments, canonical order of oracle/tools/swgsp.ftn90 SWGMWC; indices defined only when ETOT > 0 (SINTGRL
# swancom1.ftn:5831-5875) / ETOT > 0 and EDRKTOT > 0 (SIGM_WAM, 5883-5886); the other four are set at every entry
MWCAP_NAMES = ("ACTOT", "EDRKTOT", "EKTOT", "ETOT1", "ETOT2", "ETOT4", "KM_WAM", "KM01", "SIGM_WAM", "SIGM_10", "SIGM01")
MW_ETOT = (0, 1, 2, 3, 4, 5)
MW_SIGM_WAM = 8


def scal(a):
    return float(np.ravel(np.asarray(a))[0])


def sector(lo, hi, mdc):
    live = np.zeros(mdc, bool)
    for iddum in range(lo - 1, hi + 2):
        live[(iddum - 1 + mdc) % mdc] = True
    return live


def schema(dims, itriad):
    """name -> (dtype, elsize, allowed shapes) of every sub-source record (oracle/tools/instrument.py, swgsp.ftn90)"""
    mdc, msc, mcgrd = dims["MDC"], dims["MSC"], dims["MCGRD"]
    one = {(1,)}
    sc = {}
    for st, _, _ in STAGES:
        sc[f"pt.src.{st}.IMATRA"] = sc[f"pt.src.{st}.IMATDA"] = (REAL, {(mdc, msc)})
        for n in SCALARS[st]:
            sc[f"pt.src.{st}.{n}"] = (REAL, one)
    # QTL2(MSC4D,2): MSC4D = MSC for ITRIAD 1/11, MSC*(MSC-1)/2 (TCOLL) or MSC*MSC for ITRIAD 5 (swanmain.ftn:4461-4477)
    sc["pt.src.triad.QTL2"] = (REAL, {(msc, 2)} if itriad in (1, 11) else {(msc * (msc - 1) // 2, 2), (msc * msc, 2)})
    sc["pt.src.wcap.MWCAPDEF"] = (INT, {(11,)})
    sc["pt.src.wcap.MWCAP"] = (REAL, {(n,) for n in range(1, 12)})
    sc["pt.dspher.CADIN"] = (REAL, {(mdc, msc)})
    for n in STPC:
        sc[f"iter.stpc.in.{n}"] = (REAL, {(mcgrd,)})
    return sc


def required(o, want_sph, computed):
    """sub-source record names a task must carry, exactly (options of its iteration)"""
    req = {"pt.dspher.CADIN"} if want_sph else set()
    if computed:
        for st, opt, lo in STAGES:
            if o[opt] >= lo:
                req |= {f"pt.src.{st}.IMATRA", f"pt.src.{st}.IMATDA"} | {f"pt.src.{st}.{n}" for n in SCALARS[st]}
        if o["ITRIAD"] in (1, 11, 5):
            req.add("pt.src.triad.QTL2")
        if o["IWCAP"] >= 1:
            req |= {"pt.src.wcap.MWCAPDEF", "pt.src.wcap.MWCAP"}
    return req


def census(f, case, expect_path=None):
    """full census of an opened SwgspFile -> (out dict, notes list)"""
    notes, out = [], {"case": case, "records": len(f.records)}
    sub = Counter(r.name for r in f.records if r.name.startswith(SUB_PREFIX))
    out["subsource_records"] = dict(sorted(sub.items()))
    dims = f.dims()
    mdc, msc = dims["MDC"], dims["MSC"]
    kspher = dims["KSPHER"]
    swc = f.swmatr_cols()
    jmatd, jmatr = swc["JMATD"], swc["JMATR"]
    iters = f.iterations()
    opts = {it: f.options(it) for it in iters}
    out["options_per_iteration"] = {str(it): {k: o[k] for k in ("IWIND", "IWCAP", "IQUAD", "ITRIAD", "IBOT", "ISURF", "IREFR", "IBRAG")}
                                    for it, o in opts.items()}
    out["KSPHER"] = kspher
    itriads = {o["ITRIAD"] for o in opts.values() if o["ITRIAD"] > 0}
    if len(itriads) > 1:
        notes.append(f"ITRIAD changes between iterations {sorted(itriads)}: QTL2 shape rule undefined")
    SC = schema(dims, next(iter(itriads)) if itriads else 0)
    # ---- record level: registered name, class, dtype, shape, key, finiteness -- EVERY sub-source record
    nonfinite = Counter()
    for r in f.records:
        if not r.name.startswith(SUB_PREFIX):
            continue
        if r.name not in SC:
            notes.append(f"unregistered sub-source record {r.name} (seq {r.seq})")
            continue
        (dt, es), shapes = SC[r.name]
        want_cls = 1 if r.name.startswith("iter.") else 2
        if r.cls != want_cls:
            notes.append(f"{r.name} seq {r.seq}: class {r.cls} != {want_cls}")
        if (r.dtype, r.elsize) != (dt, es) or tuple(r.shape) not in shapes:
            notes.append(f"{r.name} seq {r.seq}: dtype/elsize/shape {r.dtype}/{r.elsize}/{tuple(r.shape)} not registered")
            continue
        if want_cls == 2:
            if not (1 <= r.sweep <= 4 and r.ix > 0 and r.iy > 0 and r.rank > 0 and r.iter in opts):
                notes.append(f"{r.name} seq {r.seq}: bad task key {(r.isolve, r.it, r.iter, r.sweep, r.ix, r.iy, r.rank)}")
        elif (r.ix, r.iy, r.rank) != (0, 0, 0) or r.sweep != STPC_SWEEP or r.iter not in opts:   # after the LAST sweep
            notes.append(f"{r.name} seq {r.seq}: bad iteration key {(r.isolve, r.it, r.iter, r.sweep, r.ix, r.iy, r.rank)} "
                         f"(want sweep {STPC_SWEEP}, ix = iy = rank = 0)")
        x = np.asarray(r.data())
        if x.dtype.kind == "f" and not np.all(np.isfinite(x)):
            nonfinite[r.name] += 1
    # ---- the comparison matrix of the identity check: schema + finiteness of EVERY copy (duplicates: task level)
    msw = dims["MSWMATR"]                         # SWMATR(MDC,MSC,MSWMATR), MSWMATR = JLEK1 (swancom1.ftn:989)
    for r in f.find(SWMATR_SRC):
        if r.cls != 2 or (r.dtype, r.elsize) != REAL or tuple(r.shape) != (mdc, msc, msw):
            notes.append(f"{SWMATR_SRC} seq {r.seq}: class/dtype/elsize/shape {r.cls}/{r.dtype}/{r.elsize}/{tuple(r.shape)} "
                         f"!= 2/{REAL[0]}/{REAL[1]}/{(mdc, msc, msw)}")
            continue
        if not (1 <= r.sweep <= 4 and r.ix > 0 and r.iy > 0 and r.rank > 0 and r.iter in opts):
            notes.append(f"{SWMATR_SRC} seq {r.seq}: bad task key {(r.isolve, r.it, r.iter, r.sweep, r.ix, r.iy, r.rank)}")
        if not np.all(np.isfinite(np.asarray(r.data()))):
            nonfinite[SWMATR_SRC] += 1
    # ---- iteration level: iter.stpc.in.* exactly once per iteration-state key, nowhere else
    it_keys = Counter((r.isolve, r.it, r.iter, STPC_SWEEP) for r in f.find("iter.AC2"))
    for n in STPC:
        got = Counter((r.isolve, r.it, r.iter, r.sweep) for r in f.find(f"iter.stpc.in.{n}"))
        if got != Counter(set(it_keys)):
            miss = sorted(set(it_keys) - set(got))
            extra = sorted(set(got) - set(it_keys))
            dup = sorted(k for k, v in got.items() if v > 1)
            notes.append(f"iter.stpc.in.{n}: missing at {miss[:4]} extra at {extra[:4]} duplicated at {dup[:4]} "
                         f"(iteration-state keys {len(it_keys)})")
    # ---- task level
    tasks = defaultdict(dict)
    for r in f.records:
        if r.cls == 2:
            tasks[(r.isolve, r.it, r.iter, r.sweep, r.ix, r.iy, r.rank)].setdefault(r.name, []).append(r)
    W = Counter()
    present = Counter()
    psel_tasks = 0
    urs = []
    for t, rec in sorted(tasks.items()):
        it = t[2]
        if it not in opts:
            notes.append(f"task {t} in an iteration without iter.opt")
            continue
        o = opts[it]
        one = lambda n: rec[n][0].data() if n in rec else None
        have = Counter({n: len(rs) for n, rs in rec.items() if n.startswith(SUB_PREFIX)})
        for n, k in have.items():
            if k != 1:
                notes.append(f"{n} recorded {k} times for task {t}")
        if len(rec.get(SWMATR_SRC, ())) > 1:
            notes.append(f"{SWMATR_SRC} recorded {len(rec[SWMATR_SRC])} times for task {t} (one comparison matrix per task)")
        psel = "pt.psel.IDTOT" in rec
        want_sph = psel and kspher > 0 and o["IREFR"] != 0
        idtot = int(scal(one("pt.psel.IDTOT"))) if psel else 0
        req = required(o, want_sph, idtot > 0) if psel else set()
        if set(have) != req:
            notes.append(f"task {t}: sub-source records missing {sorted(req - set(have))} extra {sorted(set(have) - req)}")
        if not psel:
            continue
        psel_tasks += 1
        # ---- DSPHER / Q3
        if want_sph and "pt.dspher.CADIN" in rec and "pt.prosd.CAD" in rec:
            present["dspher"] += 1
            cin = np.asarray(one("pt.dspher.CADIN")).reshape(mdc, msc, order="F")
            cout = np.asarray(one("pt.prosd.CAD")).reshape(mdc, msc, -1, order="F")[:, :, 0]
            live = sector(int(scal(one("pt.psel.IDDLOW"))), int(scal(one("pt.psel.IDDTOP"))), mdc)
            if np.any(cout[live] != cin[live]):
                W["dspher_changes_sector"] += 1
            dead_in = cin[~live]
            if dead_in.size and np.any(dead_in != 0):
                W["q3_out_of_sector_leftover_read"] += 1          # DSPHER reads another task's CAD (quirk Q3)
                if np.any(cout[~live] != cin[~live]):
                    W["q3_out_of_sector_accumulated"] += 1        # ... and accumulates its correction into it
        elif want_sph:
            notes.append(f"pt.dspher.CADIN / pt.prosd.CAD missing at {t}")
        if idtot <= 0:
            continue
        W["computed_tasks"] += 1
        # ---- Q2: zero-energy wet task, AC2TOT = stale ACTOT (swancom1.ftn:6024)
        etot = scal(one("pt.intgrl.ETOT"))
        if not etot > 0:
            W["q2_zero_energy_tasks"] += 1
            if scal(one("pt.intgrl.AC2TOT")) != 0.0:
                W["q2_stale_actot_read"] += 1
        # ---- stage presence, identity chain
        prev_ra = np.zeros((mdc, msc), np.float32)
        prev_da = np.zeros((mdc, msc), np.float32)
        last = None
        for st, opt, lo in STAGES:
            if not (o[opt] >= lo and f"pt.src.{st}.IMATRA" in rec and f"pt.src.{st}.IMATDA" in rec):
                continue                                    # presence already checked exactly against required()
            present[st] += 1
            ra = np.asarray(one(f"pt.src.{st}.IMATRA")).reshape(mdc, msc, order="F")
            da = np.asarray(one(f"pt.src.{st}.IMATDA")).reshape(mdc, msc, order="F")
            changed = bool(np.any(ra != prev_ra) or np.any(da != prev_da))
            W[f"{st}_active_tasks" if changed else f"{st}_no_contribution_tasks"] += 1
            if st == "sbot":
                if np.any(ra != 0):
                    notes.append(f"SBOT wrote IMATRA at {t}")
                idmin = np.asarray(one("pt.psel.IDCMIN")); idmax = np.asarray(one("pt.psel.IDCMAX"))
                isstop = int(scal(one("pt.psel.ISSTOP")))
                for i_s in range(isstop):
                    if idmax[i_s] < idmin[i_s]:
                        continue
                    ids = [(d - 1 + mdc) % mdc for d in range(int(idmin[i_s]), int(idmax[i_s]) + 1)]
                    W["sbot_rows_kd_lt_10" if np.any(da[ids, i_s] > 0) else "sbot_rows_kd_ge_10"] += 1
            if st == "surf" and all(f"pt.src.surf.{n}" in rec for n in SCALARS["surf"]):
                qb, hm, et, kt = (scal(one(f"pt.src.surf.{s}")) for s in ("QBLOC", "HM", "ETOT", "KTETA"))
                bb = 8.0 * float(np.float32(et)) / (float(np.float32(kt)) * float(np.float32(hm)) ** 2)   # SSURF 41.4 line, DOUBLE
                if qb == 0.0:
                    W["surf_qb_zero"] += 1
                elif qb < 1.0:
                    W["surf_qb_partial"] += 1
                else:
                    W["surf_qb_one"] += 1
                if bb > 0 and abs(bb - qb) > 0:
                    W["surf_branch_bb_lt_1" if bb < 1 else "surf_branch_bb_ge_1"] += 1
                else:
                    W["surf_branch_no_dissipation"] += 1
                if scal(one("pt.src.surf.DISBK")) != 0.0:
                    W["surf_disbk_nonzero"] += 1
            if st == "wind":
                W[f"wind_iter{min(it, 3)}_iwind{o['IWIND']}"] += 1
            if st == "wcap":
                W[f"wcap_iter{min(it, 3)}_iwcap{o['IWCAP']}"] += 1
                mwcap_check(rec, one, etot, t, W, notes)
            if st == "triad":
                u = scal(one("pt.src.triad.URSELL")); urs.append(u)
                if "pt.src.triad.QTL2" in rec and np.any(np.asarray(one("pt.src.triad.QTL2")) != 0):
                    W["triad_qtl2_nonzero"] += 1
            if st == "snl2":
                W["snl2_ursell_recorded"] += 1
            prev_ra, prev_da, last = ra, da, st
        # ---- identity with what SOURCE hands to ACTION: mandatory whenever applicable
        if last is not None:
            if o["IBRAG"] != 0 or dims["NUMOBS"] != 0:
                W["identity_not_applicable_bragg_obstacles"] += 1
            elif SWMATR_SRC not in rec:
                notes.append(f"pt.source.SWMATR missing at computed task {t} (identity check mandatory)")
            elif len(rec[SWMATR_SRC]) == 1 and tuple(rec[SWMATR_SRC][0].shape) == (mdc, msc, msw):
                sw = np.asarray(one(SWMATR_SRC)).reshape(mdc, msc, -1, order="F")
                if np.array_equal(sw[:, :, jmatr - 1].view(np.uint32), prev_ra.view(np.uint32)) and \
                   np.array_equal(sw[:, :, jmatd - 1].view(np.uint32), prev_da.view(np.uint32)):
                    W["identity_last_stage_eq_source_swmatr"] += 1
                else:
                    notes.append(f"last stage {last} != pt.source.SWMATR at {t}")
        # ---- solver-side branches visible in the existing phase records
        ac = lambda n: np.asarray(one(n)) if n in rec else None
        if ac("pt.limiter.AC2") is not None and ac("pt.adddis.AC2") is not None and np.any(ac("pt.limiter.AC2") != ac("pt.adddis.AC2")):
            W["limiter_changed_action"] += 1
        if ac("pt.rescale.AC2") is not None and ac("pt.solve.AC2") is not None and np.any(ac("pt.rescale.AC2") != ac("pt.solve.AC2")):
            W["rescale_changed_action"] += 1
        # SINTGRL scales the point's spectrum down to EMAX when ACUPDA and ETOT > EMAX and ISURF >= 1 (swancom1.ftn:5817-
        # 5829): the spectrum SINTGRL leaves differs from the one it got (after SPREDT in iteration 1, else the entry one)
        before = (np.ravel(ac("pt.pred.AC2"), order="F") if "pt.pred.AC2" in rec else
                  (np.asarray(one("pt.entry.AC2")).reshape(mdc * msc, -1, order="F")[:, 0] if "pt.entry.AC2" in rec else None))
        if before is not None and o["ISURF"] >= 1 and np.any(np.ravel(ac("pt.intgrl.AC2"), order="F") != before):
            W["sintgrl_emax_rescale"] += 1
    W["stpc_input_iterations"] = len({(r.isolve, r.it, r.iter) for r in f.find("iter.stpc.in.HSAC2")})
    if urs:
        out["triad_ursell_range"] = [min(urs), max(urs)]
    if nonfinite:
        notes.append(f"non-finite sub-source payloads: {dict(sorted(nonfinite.items()))}")
    out.update({"psel_tasks": psel_tasks, "stage_tasks": dict(sorted(present.items())),
                "witnesses": dict(sorted(W.items()))})
    if not sub:                                 # first: the root cause (the notes list is truncated to 40)
        notes.insert(0, "no sub-source record at all (SWG_SP_SRCPHASE off?)")
    exp = {}
    if expect_path:
        exp = json.load(open(expect_path)).get(case, {})
        for k, v in exp.items():
            if k.startswith("_"):
                continue
            if W.get(k, 0) < v:
                notes.append(f"witness {k} = {W.get(k, 0)} < pre-registered minimum {v}")
    out["expected_minimum"] = exp
    return out, notes


def mwcap_check(rec, one, etot, t, W, notes):
    """pt.src.wcap.MWCAPDEF must be the applicability SINTGRL defines for this task; MWCAP holds exactly those values"""
    if "pt.src.wcap.MWCAPDEF" not in rec or "pt.src.wcap.MWCAP" not in rec:
        return                                            # reported by the exact-presence check
    df = np.asarray(one("pt.src.wcap.MWCAPDEF")).astype(np.int64)
    v = np.asarray(one("pt.src.wcap.MWCAP"))
    if not np.all((df == 0) | (df == 1)) or v.size != int(df.sum()):
        notes.append(f"MWCAPDEF {df.tolist()} / MWCAP length {v.size} inconsistent at {t}")
        return
    want = np.ones(11, np.int64)
    if not etot > 0:
        want[list(MW_ETOT)] = 0
        want[MW_SIGM_WAM] = 0
    else:
        edrk = float(v[int(df[:1].sum())])               # EDRKTOT = 2nd canonical moment, defined when ETOT > 0
        want[MW_SIGM_WAM] = 1 if edrk > 0 else 0
    if not np.array_equal(df, want):
        notes.append(f"MWCAPDEF {df.tolist()} != SINTGRL applicability {want.tolist()} (ETOT={etot}) at {t}")
        return
    W["wcap_moments_all_defined" if df.all() else "wcap_moments_withheld_undefined"] += 1
    if not etot > 0:
        W["wcap_zero_energy_moments_withheld"] += 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("spfile")
    ap.add_argument("--case", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--expect", default=None)
    ap.add_argument("--absent", action="store_true")
    a = ap.parse_args()
    try:
        f = SwgspFile(a.spfile)
    except Exception as e:                                # unreadable stream = FAIL with the reason
        out = {"case": a.case, "ok": False, "notes": [f"unreadable savepoint stream: {e}"], "n_notes": 1}
        json.dump(out, open(a.out, "w"), indent=1)
        print(f"[srccensus] {a.case}: FAIL unreadable stream: {e}")
        return 1
    if a.absent:
        sub = Counter(r.name for r in f.records if r.name.startswith(SUB_PREFIX))
        out = {"case": a.case, "spfile_bytes": os.path.getsize(a.spfile), "records": len(f.records),
               "subsource_records": dict(sorted(sub.items())), "mode": "absent", "ok": not sub and len(f.records) > 1}
        out["notes"] = ([f"{sum(sub.values())} sub-source records although SWG_SP_SRCPHASE is off"] if sub else []) + \
                       ([] if len(f.records) > 1 else ["no record besides the file header"])
        json.dump(out, open(a.out, "w"), indent=1)
        print(f"[srccensus] {a.case} absent-check: {'PASS' if out['ok'] else 'FAIL'} ({sum(sub.values())} sub-source records)")
        return 0 if out["ok"] else 1
    out, notes = census(f, a.case, a.expect)
    out["spfile_bytes"] = os.path.getsize(a.spfile)
    out["notes"] = notes[:40]
    out["n_notes"] = len(notes)
    out["ok"] = not notes
    json.dump(out, open(a.out, "w"), indent=1)
    print(f"[srccensus] {a.case}: {'PASS' if out['ok'] else 'FAIL'} tasks={out['psel_tasks']} stages={out['stage_tasks']} "
          f"notes={len(notes)}")
    for n in notes[:8]:
        print("   ", n)
    return 0 if out["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
