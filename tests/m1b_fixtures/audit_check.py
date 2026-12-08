#!/usr/bin/env python3
"""Access-audit verdict and static-state census of one M1b deck (lane m1b-fixtures).

  audit_check.py <case.conflicts.json> --case NAME --out JSON --audit-dir DIR [--exe oracle/build/audit/swan.exe]
                 [--build oracle/build/audit] [--pcs PCS.json] [--write-pcs PCS.json]

Inputs: the conflict set written by tools/audit/conflicts.py from an `audit` oracle run (oracle/tools/swg_audit_rt.c,
design 4.1) recorded WITH code addresses (SWG_AUDIT_PC=1), and the raw access rows of that run (--audit-dir) from which
the PER-ACCESS consumer sites of every quirk hazard are derived (conflicts.py keeps only one example site per entry).
--pcs replaces the raw pass by a stored per-site table (negative tests); --write-pcs stores the table.

Verdict PASS when (lane m1b-fixtures Pass 1 finding 2: nothing is waived by a symbol or an allocation alone)
  * the trace is complete: tasks > 0, a NON-EMPTY conflict set, unclassified = 0;
  * every entry the level schedule would violate (schedule HAZARD-*) and every REVIEW / CANDIDATE entry is a REGISTERED
    oracle quirk (docs/ORACLE_QUIRKS.md) matched on location AND edge AND every consumer access site AND the branch / bin
    the quirk applies to:
      Q2  static __m_wcap_MOD_actot (zero-energy task, SINTGRL)                       [any deck]
          RAW  consumer statement AC2TOT = ACTOT of SINTGRL (swancom1.ftn:6024: the stale read on the ETOT <= 0 branch)
          WAW / WAR  consumer statement ACTOT = ... of SINTGRL (5869 / 5873: the ETOT > 0 branch overwrites it)
      Q3  heap block of ALLOCATE(CAD(...)) / ALLOCATE(CAS(...)) of SWCOMP (1208-1209)   [COORD SPHERICAL decks only]
          RAW  CAD block only, consumer statement CAD(ID,IS,1) = CAD(ID,IS,1) - ... of DSPHER (swancom5.ftn:1916-1917)
          WAW / WAR  consumer = that DSPHER statement (CAD block only) or an assignment <ARR>(ID,IS,1) = of SPROSD whose
               target array <ARR> IS the allocated block (CAD at the CAD allocation, CAS at the CAS allocation)
          every Q3 entry and every per-site row carries its BIN evidence (heap words [lo, hi]) and stays inside slice
          IC = 1 (word < MDC*MSC): missing bin evidence fails (lane m1b-fixtures Pass 2 finding 2)
      Q1  task-stack word read at B = B / SQRT(KTETA) of FRABRE (swancom2.ftn:1744)   [ISURF = 0 decks only]
    The per-site rows of each (location, edge) must add up to exactly the accesses of its HAZARD entries (completeness),
    and the entry's own example site (if any) must be whitelisted too.  Any other consumer -- e.g. SWCAP reading a stale
    ACTOT or ACTION reading a live CAD -- is UNEXPLAINED and fails the deck;
  * AC2 is never read beyond the axis-upwind stencil and COMPDA is never written at another point;
  * COVERAGE (Pass 2 finding 2): the conflict set is self-consistent (entries = rows, by_schedule_class = the rows) and,
    whenever the raw trace is present (--audit-dir), it is EXACTLY the conflict set tools/audit/conflicts.py re-derives
    from that trace (entry multiset incl. location, edge, task/master, offsets, counts, bins; tasks, grid, window,
    questions, visit kinds) -- a dropped or edited entry (e.g. the 17 AC2 rows of a spherical deck) fails.  Without the
    raw trace the verdict records raw_trace_reconciled = false and the gate does not accept it.
It also returns the STATIC-STATE CENSUS the port needs (AGENTS.md design 4.6) of every module / COMMON / SAVE static
touched inside the audit window, attributing task and master accesses SEPARATELY:
  task-private        written by a task before any read in the task; no master access (scratch: privatise on the device)
  read-only-input     only read inside the window, value from before the solve (option / constant: frozen input)
  carried             read by a task from a producer of an EARLIER sweep / iteration (or before the window and written in
                      it): its value crosses sweeps or iterations and must be carried / replayed (or is a quirk)
  master-set          written by master (solver-loop) code, read by tasks: per-sweep / per-iteration upload
  cross-task-flow     read by a task from ANOTHER task of the same sweep (a real or quirk dependency)
  master-only         accessed only by master code at the sweep / iteration barrier, never by a task -- e.g. the shared
                      convergence reduction /SWSTPC_MT_COM/ WETGRD, IACCUR of SWSTPC (swancom1.ftn:9707-9710, 9743-9748)
Limits (stated in docs/measurements/M1B_FIXTURES.md): reads of values produced before the audit window are counted, not
located (frozen_reads_static), and the window is one solve: statics that are only read, and every cross-solve carry,
are covered by the source inventory tests/m1b_fixtures/static_inventory.py, not by this trace.
"""
import argparse, json, os, re, subprocess, sys, tempfile
from collections import Counter, defaultdict

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
ACTOT = "static __m_wcap_MOD_actot"
HEAP_RE = re.compile(r"heap allocated at SWCOMP (swancom1\.f):(\d+)")
Q1_RE = re.compile(r"task stack word read at FRABRE (swancom2\.f):(\d+)")
SITE_RE = re.compile(r"([A-Z0-9_]+) ([A-Za-z0-9_]+\.f):(\d+)")


# ------------------------------------------------------------------ source statements of the audited build
def lines_of(build, fn, cache={}):
    k = (build, fn)
    if k not in cache:
        try:
            cache[k] = open(os.path.join(build, fn), encoding="latin-1").read().split("\n")
        except OSError:
            cache[k] = []
    return cache[k]


def statement(build, fn, n):
    """full fixed-form statement containing line n (1-based) of the audited source, columns 7-72, blanks removed"""
    L = lines_of(build, fn)
    if not 1 <= n <= len(L):
        return ""
    cont = lambda l: len(l) > 5 and l[:1] not in "cC*!" and l[5] not in " 0" and l[:5].strip() == ""
    i = n - 1
    while i > 0 and cont(L[i]):
        i -= 1
    j = i + 1
    while j < len(L) and cont(L[j]):
        j += 1
    body = "".join(l[6:72] for l in L[i:j])
    return re.sub(r"\s+", "", body.split("!")[0]).upper()


def site_parts(site):
    m = SITE_RE.fullmatch(site or "")
    return (m.group(1), m.group(2), int(m.group(3))) if m else (None, None, None)


# ------------------------------------------------------------------ registered quirks: location, edge, consumer site
def quirk_location(loc, build, isurf, spherical):
    """registered quirk of a hazard LOCATION (decided on the audited source line) -> (quirk, detail) or (None, reason)"""
    if loc == ACTOT:
        return "Q2", "ACTOT"
    m = HEAP_RE.fullmatch(loc or "")
    if m:
        st = statement(build, m.group(1), int(m.group(2)))
        arr = "CAD" if st.startswith("ALLOCATE(CAD(") else ("CAS" if st.startswith("ALLOCATE(CAS(") else None)
        if arr is None:
            return None, f"heap block of {st[:40]!r} is no registered quirk"
        if not spherical:
            return None, f"Q3 ({arr}) hazard on a deck without COORD SPHERICAL (DSPHER not active)"
        return "Q3", arr
    m = Q1_RE.fullmatch(loc or "")
    if m:
        if isurf != 0:
            return None, f"Q1 applies to ISURF = 0 only (ISURF = {isurf})"
        if "SQRT(KTETA)" in statement(build, m.group(1), int(m.group(2))):
            return "Q1", "KTETA"
        return None, "FRABRE stack read is not the SQRT(KTETA) statement"
    return None, "location of no registered quirk"


def has_words(w):
    return isinstance(w, (list, tuple)) and len(w) == 2 and all(isinstance(x, int) and not isinstance(x, bool) for x in w)


def words_in_slice(w, mdcmsc):
    """heap words [lo, hi] of a CAD / CAS block inside slice IC = 1 (word < MDC*MSC)"""
    return has_words(w) and bool(mdcmsc) and mdcmsc > 0 and 0 <= w[0] <= w[1] < mdcmsc


def site_ok(q, detail, edge, site, build, words=None, mdcmsc=None):
    """is one consumer access site the registered consumer of quirk q for this edge (and bin)?  -> (ok, why)"""
    rt, fn, ln = site_parts(site)
    if rt is None:
        return False, f"unresolved consumer site {site!r}"
    st = statement(build, fn, ln)
    if q == "Q2":
        if rt != "SINTGRL":
            return False, f"Q2 consumer {site} is not SINTGRL"
        if edge == "RAW":
            return (st == "AC2TOT=ACTOT"), f"Q2 RAW at {site}: {st[:40]}"
        return (re.match(r"ACTOT=", st) is not None), f"Q2 {edge} at {site}: {st[:40]}"
    if q == "Q3":
        dsph = rt == "DSPHER" and re.match(r"CAD\(ID,IS,1\)=CAD\(ID,IS,1\)-", st) is not None
        if edge == "RAW":
            if detail != "CAD" or not dsph:
                return False, f"Q3 RAW of {detail} at {site} ({rt}: {st[:40]}) is not DSPHER's CAD accumulation"
        else:
            # the consumer statement must write THE allocated block: DSPHER only ever writes CAD, SPROSD CAD or CAS
            sprosd = rt == "SPROSD" and re.match(rf"{detail}\(ID,IS,1\)=", st) is not None
            if not ((dsph and detail == "CAD") or sprosd):
                return False, f"Q3 {edge} of {detail} at {site} ({rt}: {st[:40]}) does not write the {detail} allocation"
        # bin evidence is mandatory: heap words of slice IC = 1 only (every registered statement is (ID,IS,1))
        if not has_words(words):
            return False, f"Q3 {edge} at {site}: no bin (heap word) evidence {words!r}"
        if not words_in_slice(words, mdcmsc):
            return False, f"Q3 {edge} at {site} touches words {words} outside slice IC=1 (< {mdcmsc})"
        return True, f"Q3 {edge} at {site}"
    return False, f"no consumer rule for {q}"


# ------------------------------------------------------------------ per-access consumer sites from the raw rows
def raw_sites(audit_dir, exe, locations):
    """{(location, edge): [{site, rows, accesses, lo, hi}]} for task-consumer rows on static/heap storage whose producer is
    another task of the SAME sweep in the same or a later level (exactly the rows conflicts.py classifies HAZARD-*)"""
    sys.path.insert(0, os.path.join(ROOT, "tools", "audit"))
    import conflicts as C
    A = C.Audit(audit_dir, exe)
    if A.meta.get("pc") != 1:
        raise SystemExit(f"[audit_check] {audit_dir}: audit run without code addresses (SWG_AUDIT_PC=1 required)")
    S = A.seg
    path = os.path.join(audit_dir, "swg_audit.acc")
    n = os.path.getsize(path) // C.ENT.itemsize
    mm = np.memmap(path, dtype=C.ENT, mode="r", shape=(n,))
    agg = defaultdict(lambda: [0, 0, None, None])
    nopc = 0
    for i in range(0, n, 4_000_000):
        a = np.array(mm[i:i + 4_000_000])
        cs, ps = a["seg"].astype(np.int64), a["prod"].astype(np.int64)
        cls, rw = a["cls"].astype(np.int64), a["rw"].astype(np.int64)
        sel = ((cls == 2) | (cls == 3)) & (ps > 0)
        if not sel.any():
            continue
        a, cs, ps, cls, rw = a[sel], cs[sel], ps[sel], cls[sel], rw[sel]
        ck, ok = S[cs, 1], S[ps, 1]
        same = (S[ps, 4] == S[cs, 4]) & (S[ps, 5] == S[cs, 5])
        sw = np.clip(S[cs, 5], 0, 4)
        da, db = C.SX[sw] * (S[ps, 6] - S[cs, 6]), C.SY[sw] * (S[ps, 7] - S[cs, 7])
        hz = (ck == 1) & (ok == 1) & same & (S[cs, 7] > 0) & (np.sign(da + db) >= 0)
        if not hz.any():
            continue
        a, cls, rw = a[hz], cls[hz], rw[hz]
        loc = np.where(cls == 2, np.searchsorted(A.sym_addr, a["gran"] - A.bias, side="right") - 1,
                       A.heap_pc[np.clip(a["gran"], 0, len(A.heap_pc) - 1)])
        nopc += int((a["pc"] == 0).sum())
        for c, l, r, pc, cnt, lo, hi in zip(cls.tolist(), loc.tolist(), rw.tolist(), a["pc"].tolist(), a["count"].tolist(),
                                            a["lo"].tolist(), a["hi"].tolist()):
            e = agg[(c, l, r, pc)]
            e[0] += 1; e[1] += cnt
            e[2] = lo if e[2] is None else min(e[2], lo)
            e[3] = hi if e[3] is None else max(e[3], hi)
    A.addr2line(sorted({k[3] for k in agg if k[3]} | {k[1] for k in agg if k[0] == 3 and k[1]}))
    out = defaultdict(list)
    for (c, l, r, pc), (rows, acc, lo, hi) in sorted(agg.items()):
        loc = ("static " + A.sym_name[l]) if c == 2 else ("heap allocated at " + A.site(l))
        if loc not in locations:
            continue
        out[f"{loc}|{C.EDGE[r]}"].append({"site": A.site(pc) if pc else "(no pc)", "rows": rows, "accesses": acc,
                                          "words": [lo, hi]})
    return dict(out), nopc


# ------------------------------------------------------------------ coverage: the conflict set against its own rows / the raw trace
RECONCILE_KEYS = ("tasks", "segments", "access_rows", "entries", "unclassified", "grid", "window_iterations", "structured",
                  "by_schedule_class", "questions", "visit_kinds", "runtime_summary")


def canon(e):
    return json.dumps(e, sort_keys=True)


def self_consistency(d):
    """entries / by_schedule_class must be the rows actually present (a dropped row cannot hide behind the old count)"""
    cset = d.get("conflict_set") or []
    notes = []
    if d.get("entries") != len(cset):
        notes.append(f"conflict set has {len(cset)} rows but reports entries = {d.get('entries')}")
    by = defaultdict(lambda: [0, 0])
    for r in cset:
        by[f"{r.get('schedule')} / {r.get('class')}"][0] += 1
        by[f"{r.get('schedule')} / {r.get('class')}"][1] += int(r.get("n_accesses") or 0)
    want = {k: {"entries": v[0], "accesses": v[1]} for k, v in sorted(by.items())}
    if (d.get("by_schedule_class") or {}) != want:
        bad = sorted(k for k in set(want) | set(d.get("by_schedule_class") or {})
                     if want.get(k) != (d.get("by_schedule_class") or {}).get(k))
        notes.append(f"by_schedule_class differs from the rows in {bad[:4]}")
    return notes


def reconcile_raw(d, audit_dir, exe, work):
    """re-derive the conflict set from the raw trace (tools/audit/conflicts.py, same executable) and compare EXACTLY.
    -> (notes, summary).  Cost: one more conflicts.py pass over the raw rows (CPU only, no extra run)."""
    fd, out = tempfile.mkstemp(prefix="reconcile.", suffix=".json", dir=work)
    os.close(fd)
    try:
        p = subprocess.run([sys.executable, os.path.join(ROOT, "tools", "audit", "conflicts.py"), audit_dir, "--exe", exe,
                            "--case", str(d.get("case") or ""), "--out", out], cwd=ROOT, capture_output=True, text=True)
        raw = json.load(open(out)) if os.path.getsize(out) else None
    finally:
        os.remove(out)
    if raw is None:
        return [f"raw trace could not be re-derived (conflicts.py rc {p.returncode}: {p.stderr.strip()[-200:]})"], {}
    notes = []
    a, b = Counter(canon(e) for e in d.get("conflict_set") or []), Counter(canon(e) for e in raw.get("conflict_set") or [])
    miss, extra = b - a, a - b                       # in the raw trace but not in the set / in the set but not in the trace
    by_loc = lambda c: dict(Counter(f"{json.loads(k).get('location')} {json.loads(k).get('edge')}" for k in c.elements())
                            .most_common(6))
    if miss or extra:
        notes.append(f"conflict set differs from the raw audit trace: {sum(miss.values())} entries of the trace missing "
                     f"{by_loc(miss)}, {sum(extra.values())} entries not in the trace {by_loc(extra)}")
    diff = [k for k in RECONCILE_KEYS if d.get(k) != raw.get(k)]
    if diff:
        notes.append(f"conflict-set header differs from the raw audit trace in {diff}")
    if d.get("exe_sha256") != raw.get("exe_sha256"):
        notes.append("conflict set was derived from another executable than the audited one")
    return notes, {"raw_entries": len(raw.get("conflict_set") or []), "set_entries": len(d.get("conflict_set") or []),
                   "missing_from_set": sum(miss.values()), "not_in_trace": sum(extra.values()), "header_diff": diff}


# ------------------------------------------------------------------ verdict
def verdict(d, case, build, isurf, spherical, pcs):
    notes = []
    tasks = d.get("tasks") or 0
    cset = d.get("conflict_set")
    if not tasks:
        notes.append("no task in the audit window")
    if not cset:
        notes.append(f"empty conflict set with {tasks} tasks: the trace is incomplete")
    if d.get("unclassified", 1) != 0:
        notes.append(f"unclassified entries: {d.get('unclassified')}")
    mdcmsc = (d.get("grid") or {}).get("mdc", 0) * (d.get("grid") or {}).get("msc", 0)
    hz, quirks, unexplained = [], defaultdict(lambda: {"entries": 0, "accesses": 0}), []
    want = defaultdict(int)                    # (location, edge) -> HAZARD accesses that need per-site evidence
    for e in cset or []:
        sch = e.get("schedule", "")
        if not (sch.startswith("HAZARD") or sch in ("REVIEW", "CANDIDATE")):
            continue
        row = {k: e.get(k) for k in ("edge", "consumer", "storage", "location", "other", "other_time", "other_offset",
                                      "class", "schedule", "n_accesses", "example")}
        q, detail = quirk_location(e.get("location"), build, isurf, spherical)
        why = detail
        if q in ("Q2", "Q3"):
            # a dependency between two tasks of the same sweep, consumer = task, never a master / REVIEW entry
            if not (sch.startswith("HAZARD") and e.get("consumer") == "task" and e.get("other") == "task"
                    and e.get("other_time") == "same-sweep" and e.get("edge") in ("RAW", "WAW", "WAR")):
                q, why = None, f"{sch} {e.get('edge')} {e.get('consumer')}<-{e.get('other')} is not the registered {q} edge"
            else:
                ex = (e.get("example") or {}).get("code")
                if ex is not None:
                    ok, w = site_ok(q, detail, e["edge"], ex, build, e.get("words") if q == "Q3" else None, mdcmsc)
                    if not ok:
                        q, why = None, f"example site not registered: {w}"
                if q == "Q3" and not words_in_slice(e.get("words"), mdcmsc):   # the entry's own bin evidence
                    q, why = None, f"Q3 {e['edge']} entry without bin evidence inside slice IC=1: words {e.get('words')!r}"
                if q:
                    want[(e["location"], e["edge"])] += int(e.get("n_accesses") or 0)
        elif q == "Q1":
            if not (sch == "CANDIDATE" and e.get("edge") == "RAW" and e.get("consumer") == "task"):
                q, why = None, f"{sch} {e.get('edge')} is not the registered Q1 read"
        if q:
            quirks[q]["entries"] += 1
            quirks[q]["accesses"] += int(e.get("n_accesses") or 0)
            hz.append(dict(row, quirk=q))
        else:
            unexplained.append(dict(row, reason=why))
    # per-site evidence: every access of every quirk hazard has a registered consumer site, and nothing is missing
    site_check = {}
    for (loc, edge), n_acc in sorted(want.items()):
        q, detail = quirk_location(loc, build, isurf, spherical)
        rows = (pcs or {}).get(f"{loc}|{edge}", [])
        bad = []
        for r in rows:
            ok, w = site_ok(q, detail, edge, r["site"], build, r.get("words") if q == "Q3" else None, mdcmsc)
            if not ok:
                bad.append(w)
        tot = sum(int(r["accesses"]) for r in rows)
        site_check[f"{loc}|{edge}"] = {"quirk": q, "hazard_accesses": n_acc, "site_accesses": tot,
                                       "sites": sorted({r["site"] for r in rows}), "unregistered": bad[:6]}
        if not rows:
            unexplained.append({"location": loc, "edge": edge, "reason": "no per-access consumer site recorded (SWG_AUDIT_PC=1?)"})
        elif bad:
            unexplained.append({"location": loc, "edge": edge, "reason": f"unregistered consumer site(s): {bad[:3]}"})
        elif tot != n_acc:
            unexplained.append({"location": loc, "edge": edge,
                                "reason": f"per-site accesses {tot} != hazard accesses {n_acc} (incomplete attribution)"})
    for k, rows in sorted((pcs or {}).items()):  # a cross-task READ in the raw rows no accepted quirk entry covers
        loc, edge = k.rsplit("|", 1)
        if edge == "RAW" and (loc, edge) not in want and any(int(r["accesses"]) for r in rows):
            unexplained.append({"location": loc, "edge": edge, "reason": "raw same-sweep cross-task reads not covered by an "
                                f"accepted quirk entry: {sorted({r['site'] for r in rows})[:3]}"})
    qq = d.get("questions", {})
    if qq.get("ac2_reads_beyond_axis_upwind"):
        notes.append(f"AC2 read beyond axis-upwind: {qq['ac2_reads_beyond_axis_upwind']}")
    if qq.get("compda_columns_written_at_other_points"):
        notes.append(f"COMPDA written at other points: {qq['compda_columns_written_at_other_points']}")
    if unexplained:
        notes.append(f"{len(unexplained)} unexplained hazard/review/candidate entries")
    return hz, dict(quirks), unexplained, site_check, notes


def static_census(cset):
    st = defaultdict(lambda: {"task_reads_from": set(), "task_written": False, "master_read": False,
                              "master_written": False, "classes": set(), "accesses": 0})
    for e in cset or []:
        if e.get("storage") != "static":
            continue
        s = st[e["location"]]
        s["classes"].add(f"{e.get('consumer')}:{e.get('class')}/{e.get('schedule')}")
        s["accesses"] += int(e.get("n_accesses") or 0)
        task = e.get("consumer") == "task"
        if e["edge"] == "RAW":
            if task:
                s["task_reads_from"].add(f"{e.get('other') or 'none'}/{e.get('other_time')}")
            else:
                s["master_read"] = True
        else:                                    # WAW / WAR: the consumer writes
            s["task_written" if task else "master_written"] = True
    census = {}
    for loc, s in sorted(st.items()):
        rf = s["task_reads_from"]
        if any(x.startswith("task/same-sweep") for x in rf):
            kind = "cross-task-flow"
        elif any(x.split("/")[-1] in ("earlier-sweep", "earlier-iteration") for x in rf):
            kind = "carried"
        elif any(x.startswith("master/") for x in rf):
            kind = "master-set"
        elif any(x.split("/")[-1] in ("frozen-input", "never-written") for x in rf):
            kind = "carried" if (s["task_written"] or s["master_written"]) else "read-only-input"
        elif s["task_written"]:
            kind = "task-private"
        elif s["master_written"] or s["master_read"]:
            kind = "master-only"
        else:
            kind = "read-only-input"
        census[loc] = {"kind": kind, "task_reads_from": sorted(rf), "task_written": s["task_written"],
                       "master_written": s["master_written"], "master_read": s["master_read"],
                       "classes": sorted(s["classes"]), "accesses": s["accesses"]}
    return census


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("conflicts")
    ap.add_argument("--case", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--build", default="oracle/build/audit", help="source tree of the audited executable")
    ap.add_argument("--exe", default="oracle/build/audit/swan.exe")
    ap.add_argument("--audit-dir", default=None, help="raw audit run directory (per-access consumer sites)")
    ap.add_argument("--pcs", default=None, help="stored per-site table instead of --audit-dir (negative tests)")
    ap.add_argument("--write-pcs", default=None)
    a = ap.parse_args()
    d = json.load(open(a.conflicts))
    sys.path.insert(0, os.path.join(ROOT, "oracle", "tools"))
    import caseman
    m = caseman.manifest(a.case)
    isurf = m.get("effective_options", {}).get("ISURF")
    deck = open(os.path.join(ROOT, "tests", "cases", a.case, m.get("deck", "INPUT.swn")), encoding="latin-1").read()
    spherical = re.search(r"^\s*COORD\w*\s+SPHE", deck, re.I | re.M) is not None       # KSPHER > 0 (swanpre1 COORD)
    locs = {e["location"] for e in d.get("conflict_set") or [] if e.get("location") == ACTOT
            or HEAP_RE.fullmatch(e.get("location") or "")}
    nopc = None
    if a.pcs:
        pcs = json.load(open(a.pcs))
    elif a.audit_dir:
        pcs, nopc = raw_sites(a.audit_dir, a.exe, locs | {ACTOT})
    else:
        pcs = {}
    if a.write_pcs:
        json.dump(pcs, open(a.write_pcs, "w"), indent=1)
    hz, quirks, unexplained, site_check, notes = verdict(d, a.case, a.build, isurf, spherical, pcs)
    if nopc:
        notes.append(f"{nopc} hazard rows without a code address (audit run without SWG_AUDIT_PC=1)")
    notes += self_consistency(d)
    recon = {"raw_trace_reconciled": False}
    if a.audit_dir:                               # coverage parity with the raw trace (Pass 2 finding 2)
        rn, rs = reconcile_raw(d, a.audit_dir, a.exe, os.path.dirname(os.path.abspath(a.conflicts)))
        notes += rn
        recon = dict(rs, raw_trace_reconciled=not rn)
    census = static_census(d.get("conflict_set"))
    kinds = ("carried", "cross-task-flow", "master-set", "master-only", "read-only-input", "task-private")
    out = {"case": a.case, "tasks": d.get("tasks"), "window_iterations": d.get("window_iterations"),
           "entries": d.get("entries"), "unclassified": d.get("unclassified"), "spherical": spherical, "isurf": isurf,
           "by_schedule_class": d.get("by_schedule_class"), "quirk_hazards": quirks, "hazards": hz,
           "quirk_site_check": site_check, "unexplained": unexplained,
           "visit_kinds_total": {k: sum(s.get(k, 0) for s in d.get("visit_kinds", {}).get("sweeps", []))
                                 for k in ("computed", "dry-target-zero", "slot1-zero", "missing-upwind-return",
                                           "no-bin-in-sweep", "inconsistent")},
           "compda_columns_read_at_other_points": (d.get("questions") or {}).get("compda_columns_read_at_other_points"),
           "frozen_reads_static": (d.get("runtime_summary") or {}).get("frozen_reads_static"),
           "static_census": census,
           "static_summary": {k: sorted(l for l, v in census.items() if v["kind"] == k) for k in kinds},
           "coverage": recon, "notes": notes, "ok": not notes}
    json.dump(out, open(a.out, "w"), indent=1)
    print(f"[audit_check] {a.case}: {'PASS' if out['ok'] else 'FAIL'} quirks={dict((k, v['entries']) for k, v in quirks.items())} "
          f"unexplained={len(unexplained)} master-only={out['static_summary']['master-only']}")
    for n in notes[:6]:
        print("   ", n)
    return 0 if out["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
