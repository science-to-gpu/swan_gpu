#!/usr/bin/env python3
"""Corrupt-stream negatives of the sub-source census (lane m1b-fixtures, Pass 1 finding 1).

  corrupt_sp.py <sp.swgsp> --case NAME --expect tests/m1b_fixtures/expect.json --work DIR --out JSON

Takes a REAL savepoint stream that passes tests/m1b_fixtures/srccensus.py and writes, one at a time (generate -> check ->
delete), a copy with exactly one registered corruption; the census must FAIL every copy and EVERY note it reports must be
explained by that corruption (the intended reason, nothing else).  Sequence numbers are rewritten so that the stream
stays readable: the failure is the census' finding, never a reader error.

  drop-qtl2          delete the first pt.src.triad.QTL2 record
  drop-swmatr        delete pt.source.SWMATR of the first computed task with sub-source stages
  drop-qtl2-swmatr   both of the same task (the critic's 476/477-identity stream)
  nan-hsac0          first element of the first iter.stpc.in.HSAC0 payload := NaN
  dup-hsac1          the first iter.stpc.in.HSAC1 record twice
  drop-mwcapdef      delete the first pt.src.wcap.MWCAPDEF record (decks with IWCAP >= 1 only)
  stpc-wrong-sweep   the first iter.stpc.in.HSAC0 record relabelled from the last sweep 4 to sweep 1 (the critic's Pass-2
                     vector: dc666ae kept only (isolve, it, iter) and passed it with unchanged witnesses)
  dup-swmatr-nan     a second copy of pt.source.SWMATR of the first computed task with sub-source stages, appended right
                     after the original, with NaN in its first JMATR element (the critic's Pass-2 vector: dc666ae read the
                     first copy only and passed)
  dup-swmatr         the same duplicate without the NaN (a duplicate alone fails, whatever its payload)

The unmodified stream is censused first (control: must PASS).  Exit 0 = every negative FAILED for its intended reason.
"""
import argparse, json, os, re, shutil, struct, subprocess, sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "tools"))
from swgio import SwgspFile  # noqa: E402
from swgio.swgsp import HDR  # noqa: E402

PY = os.environ.get("SWG_PY", sys.executable)
SEQ_OFF = HDR.fields["seq"][1]
# every corruption below must be APPLICABLE (and killed) on the gate's corrupt-stream deck (m1b_nl_triad_lta)
REQUIRED_MODES = ("drop-qtl2", "drop-swmatr", "drop-qtl2-swmatr", "nan-hsac0", "dup-hsac1", "stpc-wrong-sweep",
                  "dup-swmatr-nan", "dup-swmatr")
ALL_MODES = REQUIRED_MODES + ("drop-mwcapdef",)
SWEEP_OFF = HDR.fields["key"][1] + 3 * 4          # key = (isolve, it, iter, sweep, ix, iy, rank, cls), int32


def task_key(r):
    return (r.isolve, r.it, r.iter, r.sweep, r.ix, r.iy, r.rank)


def plan(f, mode):
    """-> (records to drop {idx}, duplicate {idx: nan byte offset or None}, nan {idx: byte offset}, relabel {idx: sweep},
    reasons [regex]) or None when the mode does not apply"""
    p = _plan(f, mode)
    if p is None or len(p) == 5:
        return p
    drop, dup, nan, why = p                       # the Pass-1 modes: NaN in the first element, plain duplicates
    return drop, {i: None for i in dup}, {i: 0 for i in nan}, {}, why


def _plan(f, mode):
    first = lambda n: next((r for r in f.records if r.name == n), None)
    if mode in ("drop-qtl2", "drop-qtl2-swmatr"):
        q = first("pt.src.triad.QTL2")
        if q is None:
            return None
        drop = {q.idx}
        why = [r"task \(.*\): sub-source records missing \['pt\.src\.triad\.QTL2'\] extra \[\]"]
        if mode == "drop-qtl2-swmatr":
            sw = [r for r in f.find("pt.source.SWMATR") if task_key(r) == task_key(q)]
            if len(sw) != 1:
                return None
            drop.add(sw[0].idx)
            why.append(r"pt\.source\.SWMATR missing at computed task .* \(identity check mandatory\)")
        return drop, set(), set(), why
    if mode == "drop-swmatr":
        src = {task_key(r) for r in f.records if r.name.startswith("pt.src.") and r.name.endswith(".IMATRA")}
        sw = next((r for r in f.find("pt.source.SWMATR") if task_key(r) in src), None)
        if sw is None:
            return None
        return {sw.idx}, set(), set(), [r"pt\.source\.SWMATR missing at computed task .* \(identity check mandatory\)"]
    if mode == "nan-hsac0":
        r = first("iter.stpc.in.HSAC0")
        return (set(), set(), {r.idx}, [r"non-finite sub-source payloads: \{'iter\.stpc\.in\.HSAC0': 1\}"]) if r else None
    if mode == "dup-hsac1":
        r = first("iter.stpc.in.HSAC1")
        return (set(), {r.idx}, set(), [r"iter\.stpc\.in\.HSAC1: missing at \[\] extra at \[\] duplicated at \[\(.*\)\]"]) if r else None
    if mode == "drop-mwcapdef":
        r = first("pt.src.wcap.MWCAPDEF")
        return ({r.idx}, set(), set(), [r"task \(.*\): sub-source records missing \['pt\.src\.wcap\.MWCAPDEF'\] extra \[\]"]) if r else None
    if mode == "stpc-wrong-sweep":
        r = first("iter.stpc.in.HSAC0")
        if r is None or r.sweep != 4:
            return None
        k = r"\(%d, %d, %d, " % (r.isolve, r.it, r.iter)
        return (set(), {}, {}, {r.idx: 1},
                [r"iter\.stpc\.in\.HSAC0 seq \d+: bad iteration key " + k + r"1, 0, 0, 0\) \(want sweep 4, ix = iy = rank = 0\)",
                 r"iter\.stpc\.in\.HSAC0: missing at \[" + k + r"4\)\] extra at \[" + k + r"1\)\] duplicated at \[\]"])
    if mode in ("dup-swmatr-nan", "dup-swmatr"):
        src = {task_key(r) for r in f.records if r.name.startswith("pt.src.") and r.name.endswith(".IMATRA")}
        sw = next((r for r in f.find("pt.source.SWMATR") if task_key(r) in src), None)
        if sw is None:
            return None
        mdc, msc = int(sw.shape[0]), int(sw.shape[1])
        jmatr = f.swmatr_cols()["JMATR"]
        off = (jmatr - 1) * mdc * msc * 4             # SWMATR(1,1,JMATR), Fortran order, REAL*4
        why = [r"pt\.source\.SWMATR recorded 2 times for task \(.*\) \(one comparison matrix per task\)"]
        if mode == "dup-swmatr-nan":
            why.append(r"non-finite sub-source payloads: \{'pt\.source\.SWMATR': 1\}")
        return set(), {sw.idx: off if mode == "dup-swmatr-nan" else None}, {}, {}, why
    raise ValueError(mode)


def write_mutant(f, src, dst, drop, dup, nan, relabel):
    """copy record by record (header + payload bytes), renumbering the sequence; returns records written.
    dup {idx: None | byte offset}: the record is written twice, the SECOND copy with NaN at that payload offset"""
    seq = 0
    nanf = struct.pack("<f", float("nan"))
    with open(src, "rb") as fi, open(dst, "wb") as fo:
        for r in f.records:
            if r.idx in drop:
                continue
            hoff = r.offset - HDR.itemsize
            fi.seek(hoff)
            blob = bytearray(fi.read(HDR.itemsize + r.nbytes))
            if r.idx in nan:
                assert r.dtype == 2 and r.elsize == 4
                o = HDR.itemsize + nan[r.idx]
                blob[o:o + 4] = nanf
            if r.idx in relabel:
                blob[SWEEP_OFF:SWEEP_OFF + 4] = struct.pack("<i", relabel[r.idx])
            copies = [blob]
            if r.idx in dup:
                b2 = bytearray(blob)
                if dup[r.idx] is not None:
                    assert r.dtype == 2 and r.elsize == 4
                    o = HDR.itemsize + dup[r.idx]
                    b2[o:o + 4] = nanf
                copies.append(b2)
            for b in copies:
                seq += 1
                b[SEQ_OFF:SEQ_OFF + 8] = struct.pack("<q", seq)
                fo.write(b)
    return seq


def census(sp, case, expect, out):
    rc = subprocess.run([PY, os.path.join(ROOT, "tests", "m1b_fixtures", "srccensus.py"), sp, "--case", case, "--expect",
                         expect, "--out", out], stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT).returncode
    d = json.load(open(out)) if os.path.exists(out) else {}
    return rc, d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("spfile")
    ap.add_argument("--case", required=True)
    ap.add_argument("--expect", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--modes", default=",".join(ALL_MODES))
    a = ap.parse_args()
    os.makedirs(a.work, exist_ok=True)
    f = SwgspFile(a.spfile)
    res = {"case": a.case, "spfile": os.path.basename(a.spfile), "records": len(f.records), "negatives": {}}
    rc, d = census(a.spfile, a.case, a.expect, os.path.join(a.work, "control.json"))
    res["control"] = {"rc": rc, "ok": bool(rc == 0 and d.get("ok")), "n_notes": d.get("n_notes")}
    for mode in a.modes.split(","):
        p = plan(f, mode)
        if p is None:
            res["negatives"][mode] = {"applicable": False}
            continue
        drop, dup, nan, relabel, why = p
        dst = os.path.join(a.work, f"{mode}.swgsp")
        n = write_mutant(f, a.spfile, dst, drop, dup, nan, relabel)
        rc, d = census(dst, a.case, a.expect, os.path.join(a.work, f"{mode}.json"))
        os.remove(dst)                                   # generate -> check -> delete
        notes = d.get("notes") or []
        hit = {w: any(re.search(w, x) for x in notes) for w in why}
        unexplained = [x for x in notes if not any(re.search(w, x) for w in why)]
        res["negatives"][mode] = {
            "applicable": True, "records_written": n, "rc": rc, "census_ok": d.get("ok"), "n_notes": d.get("n_notes"),
            "notes": notes[:6], "intended_reasons_found": hit, "unexplained_notes": unexplained[:6],
            "failed_for_intended_reason": bool(rc != 0 and d.get("ok") is False and all(hit.values()) and not unexplained
                                               and d.get("n_notes") == len(notes))}
    app = [m for m, v in res["negatives"].items() if v["applicable"]]
    res["applicable_modes"] = app
    res["required_modes"] = list(REQUIRED_MODES)
    res["ok"] = bool(res["control"]["ok"] and all(k in app for k in REQUIRED_MODES)
                     and all(res["negatives"][m]["failed_for_intended_reason"] for m in app))
    json.dump(res, open(a.out, "w"), indent=1)
    print(f"[corrupt_sp] {a.case}: {'PASS' if res['ok'] else 'FAIL'} control={res['control']['ok']} " +
          " ".join(f"{m}={'killed' if v.get('failed_for_intended_reason') else ('n/a' if not v['applicable'] else 'SURVIVED')}"
                   for m, v in res["negatives"].items()))
    shutil.rmtree(a.work) if os.path.isdir(a.work) and not os.listdir(a.work) else None
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
