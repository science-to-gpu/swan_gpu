"""Fail-first evidence for the fixes of the critic review 2026-12-06, PASS 2 (delta) (dev-record,
section `Second pass (delta)`; the critic's witnesses: $SWG_DATA/cr-m1b-tolerances/r2/{peak,precision,scope,scoring}.json).

Every finding gets its mutant as INPUT DATA, written once by the present tree; the same inputs are then judged by the
comparator of the old commit and by the present one (same protocol as tests/tolerances/failfirst.py):

  PYTHONPATH=tools        python tests/tolerances/failfirst_r3.py make  DIR
  PYTHONPATH=<old>/tools  python tests/tolerances/failfirst_r3.py judge DIR --out old.json   # git archive e2dae60
  PYTHONPATH=tools        python tests/tolerances/failfirst_r3.py judge DIR --out new.json
  python tests/tolerances/failfirst_r3.py report old.json new.json --commit e2dae60 --out tests/tolerances/failfirst_e2dae60.json

Approved manifests (admission jobs) and replay pair documents (finding 7) are built at JUDGE time from the identity of
the judging comparator, in a scratch directory: nothing here approves anything.  CPU only, seconds.
"""
import argparse
import copy
import hashlib
import json
import math
import os
import pickle
import shutil
import sys

import numpy as np


def _strict_float(tok):
    v = float(tok)
    if not math.isfinite(v):
        raise ValueError(f"non-finite number {tok!r}")
    return v


def _strict_const(tok):
    raise ValueError(f"non-finite constant {tok!r}")


def _strict_pairs(pairs):
    out = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f"duplicate member name {k!r}")
        out[k] = v
    return out


def load_strict(path):
    """Strict JSON (self-contained: this harness also runs against old checkouts): no NaN / Infinity token, no number that
    overflows float64, no duplicate member name at any depth (FINDINGS E21 (a))."""
    with open(path, "rb") as f:
        return json.loads(f.read().decode("utf-8"), parse_float=_strict_float, parse_constant=_strict_const,
                          object_pairs_hook=_strict_pairs)

OPT = {"grid": "regular", "dir_grid": "circle", "scat": 0, "current": False, "breaking": True}
RING = {"grid": "regular", "dir_grid": "sector", "scat": 2, "current": True, "breaking": False}
APPROVED = "APPROVED - synthetic status of the fail-first evidence (scratch only, no ledger decision)"
TABLES = ("outputs", "state.freerun", "state.lockstep")


def dump_ds(ds):
    return {k: dict(kind=f.kind, data=np.array(f.data()) if f.kind not in ("text", "bytes") else f.data(), shape=f.shape, dtype=f.dtype,
                    meta=f.meta, undefined=f.undefined, quirk=f.quirk, fill=f.fill, invalid=f.invalid, quantum=f.quantum) for k, f in ds.items()}


def make(d):
    from swgcmp import selftest2 as st
    from swgcmp.core import PI2_F32, spectral_peaks
    from swgcmp.selftest import write_swgsp
    F32 = np.float32
    os.makedirs(d)
    P = lambda n: os.path.join(d, n)
    st.registry(d)
    jobs = []
    J = lambda **kw: jobs.append(kw)
    rel = lambda p: os.path.relpath(p, d)
    B = lambda path, case=st.CASE: (st.bind_dir(os.path.dirname(path), case), path)[1]
    ds, fills = st.outputs()
    fq, hdirs, ac0 = (np.asarray(ds[k].data()) for k in ("hot.freq", "hot.dir", "hot.AC2"))
    wpk = lambda a: spectral_peaks(a, fq, hdirs)
    # 3a: exact directional tie, one FP32 word moves IDIRM 1 -> 6, PkDir stale (peak.json case 1)
    v = ac0.copy(); v[:, :, 0] = 0; v[0, 3, 0] = v[5, 3, 0] = F32(1)
    g = v.copy(); g[5, 3, 0] = np.nextafter(F32(1), F32(2))
    tie_r = st.redeliver(st.fmut(ds, "hot.AC2", lambda a: v))
    tie_c = st.fmut(tie_r, "hot.AC2", lambda a: g)
    # 3b: near-tied frequency peaks, ISIGM 6 -> 12 (last bin), RTpeak stale and TPsmoo finite (peak.json case 2)
    sig = (PI2_F32 * fq.astype(F32)).astype(F32)
    v = ac0.copy(); v[:, :, 2] = 0
    for k in (5, st.MS - 1):
        v[7, k, 2] = F32(1) / sig[k]
    while wpk(v)["fidx"][2] == st.MS - 1:
        v[7, st.MS - 1, 2] = np.nextafter(v[7, st.MS - 1, 2], F32(0))
    g = v.copy()
    for _ in range(32):
        g[7, st.MS - 1, 2] = np.nextafter(g[7, st.MS - 1, 2], F32(100))
        if wpk(g)["fidx"][2] == st.MS - 1:
            break
    lt_r = st.redeliver(st.fmut(ds, "hot.AC2", lambda a: v))
    lt_c = st.fmut(lt_r, "hot.AC2", lambda a: g)
    win = st.fmut(ds, "t.mat.Dir", st.at(2, 180.01))
    with open(P("outputs.pkl"), "wb") as f:
        pickle.dump({"ref": dump_ds(ds), "tie_r": dump_ds(tie_r), "tie_c": dump_ds(tie_c), "lt_r": dump_ds(lt_r), "lt_c": dump_ds(lt_c),
                     "win": dump_ds(win), "fills": fills}, f)
    M = lambda i, finding, what, ref, cand, **kw: J(**dict(dict(id=i, finding=finding, kind="mem", what=what, pkl="outputs.pkl", ref=ref,
                                                                cand=cand, table="outputs", case=st.CASE, deck=st.DECKS[st.CASE], only=None,
                                                                false_pass="PASS", fixed="FAIL"), **kw))
    M("3a", 3, "exact directional tie, one FP32 word moves IDIRM 1 -> 6, PkDir stale at 195 deg (winner 345 deg), unfiltered", "tie_r", "tie_c")
    M("3b", 3, "near-tied frequency peaks, one FP32 word moves ISIGM 6 -> 12 (last bin): RTpeak stale, TPsmoo finite where SWAN delivers "
               "OVEXCV, unfiltered", "lt_r", "lt_c")
    # 2: identical printed RTpeak 8.1401, no witness, approved manifest (precision.json)
    cols = [("Hsig", "m", [1.0, 2.0, 0.5, 3.0]), ("Dir", "degr", [10.0, -999.0, 180.0, 90.0]), ("Dspr", "degr", [25.0, 30.0, 35.0, 20.0]),
            ("RTpeak", "sec", [8.1401, 2.3579, 5.0, 6.25])]
    for n in ("a4", "a5"):
        st.bind_dir(P(n), st.CASE, outputs=["r.tab"])
        st.write_table(P(n + "/r.tab"), cols, ("%.5f", "%.3f", "%.4f", "%.4f"))
    J(id="2", finding=2, kind="admission", what="identical printed RTpeak `8.1401` (0 of 4 points witnessed; the row claims 2 ulp) under an "
      "approved manifest: prod-admissible?", ref="a4", cand="a5", table="outputs", frozen_from="a4", false_pass=True, fixed=False)
    # 5 (admission): one-record solve.scalars savepoint of a non-pinned variant under all three tables (scoring.json)
    for side, variant, exe in (("one_ref", "o0i", "b"), ("one_cand", "inst", "e")):
        os.makedirs(P(side))
        write_swgsp(P(side + "/partial.swgsp"), [("solve.scalars", np.array([0.01, 0.1, 0.1], "<f4"), {}, 1)])
        st.bind_dir(P(side), st.CASE, variant=variant, exe_sha256=exe * 64,
                    savepoint_files={"partial.swgsp": os.path.getsize(P(side + "/partial.swgsp"))})
    for k, t in enumerate(TABLES):
        J(id=f"5a{k + 1}", finding=5, kind="admission", what=f"one-record `solve.scalars` savepoint of a non-pinned reference variant (o0i) "
          f"under an approved {t} table: prod-admissible?", ref="one_ref/partial.swgsp", cand="one_cand/partial.swgsp", table=t,
          frozen_from=None, false_pass=True, fixed=False)
    # 5 (scope): multi-clause QUANTITY; co-located distance under --only Dir (scope.json, scoring.json)
    M("5b", 5, "`QUANTITY TM01 FMIN 0.02 DIR FMIN 0.08 FMAX 0.12`: DIR 0.01 deg off against the full-band Hsig mask", "ref", "win",
      deck=st.DECKS[st.CASE].replace("BLOCK ", "QUANTITY TM01 FMIN 0.02 DIR FMIN 0.08 FMAX 0.12\nBLOCK ", 1))
    dcols = lambda dist: [("Dist", "m", dist), ("Hsig", "m", [3.19313, 2.0, 0.5, 1.0]), ("Dir", "degr", [9.907, 45.0, 180.0, 90.0]),
                          ("Dspr", "degr", [25.0, 30.0, 35.0, 20.0])]
    dfm = ("%.0f.", "%.5f", "%.3f", "%.4f")
    c0 = B(st.write_table(P("c0/d.tab"), dcols([0, 1713, 3426, 5139]), dfm))
    c1 = B(st.write_table(P("c1/d.tab"), dcols([0, 1713, 8426, 5139]), dfm))
    J(id="5c", finding=5, kind="files", what="buoy distance 3426 -> 8426 under --only Dir", ref=rel(c0), cand=rel(c1), table="outputs",
      hmax=3.19313, only=r"d\.tab\.Dir$", case=None, false_pass="PASS", fixed="FAIL")
    # 6: one extra numeric token on the final spectral data row (containers.json, scoring.json)
    dens = np.array([[0.0, 0.1552, 0.3545, 0.0123], [0.0, 0.2000, 0.1000, 0.0500]])
    s0 = st.write_spc(P("p0/s.spc"), dens)
    os.makedirs(P("p5"))
    with open(s0) as f:
        text = f.read().rstrip("\n")
    with open(P("p5/s.spc"), "w") as f:
        f.write(text + " 123456789\n")
    J(id="6", finding=6, kind="files", what="one extra numeric token appended to the final spectral data row of a SPECOUT file", ref=rel(s0),
      cand="p5/s.spc", table=None, case=None, false_pass="PASS", fixed="FAIL")
    # 7: outer runs.serial.exe_sha256 of one pair document = 64 zeros (parity.json, scoring.json)
    J(id="7", finding=7, kind="merge", what="haringvliet01.o0.json with only the OUTER runs.serial.exe_sha256 = 64 zeros: number of merge errors",
      false_pass=0, fixed="> 0")
    J(id="7c", finding=7, kind="merge-control", what="control: the same 28 pair documents unchanged: number of merge errors", false_pass=0, fixed=0)
    with open(P("jobs.json"), "w") as f:
        json.dump(jobs, f, indent=1, allow_nan=False)
    print(f"[failfirst-r3] {len(jobs)} jobs in {d}")
    return 0


def pair_docs(api, twin, deck_mod, tdir):
    """28 pair documents with consistent outer / inner run records, identity of the JUDGING comparator."""
    ident = {"comparator": api.comparator_identity(),
             "tables": {name: hashlib.sha256(open(os.path.join(tdir, fn), "rb").read()).hexdigest() for name, fn in twin.TABLES}}
    exe = {"serial": twin.pin_exe(), "inst": "e" * 64, "o0": "a" * 64, "o0i": "b" * 64, "fma": "c" * 64, "fmai": "d" * 64}
    files = []
    for c in twin.CALIBRATION + twin.HELD_OUT:
        dsha = deck_mod.case_deck_sha256(c)
        for tw, itw in twin.TWINS:
            runs = {v: {"case": c, "variant": v, "deck_sha256": dsha, "exe_sha256": exe[v]} for v in ("serial", "inst", tw, itw)}
            t = {"twin_run_ok": True, "inst_outputs_equal_serial": True, "savepoint_twin_outputs_equal_pristine_twin": True,
                 "identity": dict(copy.deepcopy(ident), runs=runs), "outputs": {}, "iterations": [1, 1]}
            outer = {v: (dict(status="ok", exit_code=0, iterations=1, wall_s=1.0, **runs[v]) if v in runs else None)
                     for v in ("serial", "inst", "o0", "o0i", "fma", "fmai")}
            files.append((f"{c}.{tw}.json", {"case": c, "inst_outputs_equal_serial": True, "runs": outer, "twins": {tw: t}}))
    return files


def judge(d, out):
    import swgcmp
    from swgcmp import api, core, deck as deck_mod, twin
    from swgcmp.deck import Deck
    from swgcmp.loaders import load
    deck_mod.CASE_DIRS.append(os.path.join(d, "cases"))
    tdir = os.path.join(api.ROOT, "tests", "tolerances")
    P = lambda n: os.path.join(d, n)
    scratch = P("judge_scratch")
    shutil.rmtree(scratch, ignore_errors=True)                 # the scratch of an earlier judge of this directory
    os.makedirs(scratch)

    def tdoc(name, hmax=3.0):
        doc = copy.deepcopy(api.load_tolerances(os.path.join(tdir, name + ".proposed.json")).doc)
        for c in ("selftest", "selftest_ring", "selftest_win", "selftest_rhog"):
            doc.setdefault("fixtures", {})[c] = {"role": "selftest", "effective_options": RING if c == "selftest_ring" else OPT, "Hsig_ref_max": hmax,
                                                 "Hmin_m": math.sqrt(0.001) * hmax, "all_calm": False}
        return doc

    def table(name, hmax=3.0):
        return None if name is None else core.Tolerances(tdoc(name, hmax), source="PROPOSED " + name + " + synthetic fixtures")

    def approved(job):
        """Scratch copies of the three tables with status APPROVED, the frozen fixture and a manifest pinning them and THIS judge."""
        sd = os.path.join(scratch, job["id"])
        os.makedirs(sd)
        pins = {}
        for name in TABLES:
            doc = tdoc(name)
            doc["status"] = APPROVED
            fn = os.path.join(sd, name + ".proposed.json")
            with open(fn, "w") as f:
                json.dump(doc, f, allow_nan=False)
            pins[name + ".proposed.json"] = {"sha256": hashlib.sha256(open(fn, "rb").read()).hexdigest()}
        fx = {"deck_sha256": deck_mod.case_deck_sha256("selftest"), "effective_options": dict(deck_mod.case_deck("selftest").effective_options()),
              "oracle_exe_sha256": "0" * 56 + "selftest"}
        if job.get("frozen_from"):
            fx["field_manifest_sha256"] = api.field_manifest(load(P(job["frozen_from"]))[0])[1]
        with open(os.path.join(sd, "fixtures.frozen.json"), "w") as f:
            json.dump({"fixtures": {"selftest": fx}}, f, allow_nan=False)
        man = {"status": APPROVED, "tables": pins, "comparator": api.comparator_identity(),
               "inputs": {"fixtures.frozen.json": hashlib.sha256(open(os.path.join(sd, "fixtures.frozen.json"), "rb").read()).hexdigest()}}
        with open(os.path.join(sd, "ratification_manifest.json"), "w") as f:
            json.dump(man, f, allow_nan=False)
        return os.path.join(sd, job["table"] + ".proposed.json"), os.path.join(sd, "ratification_manifest.json")

    def fields(blob):
        return {k: core.Field(k, v["kind"], v["data"], v["shape"], v["dtype"], meta=v["meta"], undefined=v["undefined"], quirk=v["quirk"],
                              fill=v["fill"], invalid=v["invalid"], quantum=v["quantum"]) for k, v in blob.items()}
    res = []
    for j in load_strict(P("jobs.json")):
        try:
            if j["kind"] == "files":
                doc = api.compare_paths(P(j["ref"]), P(j["cand"]), table(j["table"], j.get("hmax", 3.0)), only=j.get("only"), case=j["case"], fills={})
                got, why = doc["verdict"], doc["fail_reasons"][:3]
            elif j["kind"] == "admission":
                tpath, man = approved(j)
                doc = api.compare_paths(P(j["ref"]), P(j["cand"]), tpath, fills={}, manifest=man)
                got, why = bool(doc["prod_admission"]["admissible"]), [doc["verdict"]] + doc["prod_admission"]["blockers"][:3]
            elif j["kind"] == "mem":
                blob = pickle.load(open(P(j["pkl"]), "rb"))
                doc = core.compare(fields(blob[j["ref"]]), fields(blob[j["cand"]]), table(j["table"]), only=j.get("only"), fills=blob.get("fills"),
                                   case=j["case"], deck=Deck(j["deck"]))
                got, why = doc["verdict"], doc["fail_reasons"][:3]
            elif j["kind"] in ("merge", "merge-control"):
                files = pair_docs(api, twin, deck_mod, tdir)
                if j["kind"] == "merge":
                    next(e for fn, e in files if fn == "haringvliet01.o0.json")["runs"]["serial"]["exe_sha256"] = "0" * 64
                errs = twin.merge_errors(files, tdir)
                got, why = len(errs), errs[:3]
            else:
                raise ValueError(j["kind"])
        except Exception as e:                                  # noqa: BLE001 - reported as the outcome
            got, why = "ERROR", [f"{type(e).__name__}: {e}"]
        res.append({"id": j["id"], "finding": j["finding"], "what": j["what"], "got": got, "false_pass": j["false_pass"], "fixed": j["fixed"],
                    "control": j["kind"] == "merge-control", "why": why})
        print(f"[failfirst-r3] {j['id']:4s} got {got!r:8} {str(why)[:150]}")
    shutil.rmtree(scratch)                                     # created above in this function
    with open(out, "w") as f:
        json.dump({"comparator": api.comparator_identity(), "swgcmp": os.path.dirname(os.path.abspath(swgcmp.__file__)), "results": res}, f, indent=1, allow_nan=False)
    return 0


def report(old, new, out, commit):
    o, n = load_strict(old), load_strict(new)
    rows, bad = [], []
    for a, b in zip(o["results"], n["results"]):
        fixed = (isinstance(b["got"], int) and b["got"] > 0) if b["fixed"] == "> 0" else b["got"] == b["fixed"]
        row = {"id": a["id"], "finding": a["finding"], "mutant": a["what"], "old_judge": a["got"], "old_was_false_pass": a["got"] == a["false_pass"],
               "new_judge": b["got"], "new_reasons": b["why"], "killed_now": bool(fixed), "control": a["control"]}
        rows.append(row)
        if not (row["old_was_false_pass"] and row["killed_now"]):
            bad.append(a["id"])
    mut = [r for r in rows if not r["control"]]
    doc = {"what": "fail-first evidence, critic review 2026-12-06 pass 2: the same mutant inputs judged by the comparator of the old commit and "
                   "by the fixed one (tests/tolerances/failfirst_r3.py; dev-record `Second pass (delta)`)",
           "old_commit": commit, "old_comparator": o["comparator"], "new_comparator": n["comparator"], "n_mutants": len(mut),
           "n_false_pass_at_old_commit": sum(r["old_was_false_pass"] for r in mut), "n_killed_now": sum(r["killed_now"] for r in mut),
           "controls_unchanged": all(r["old_was_false_pass"] and r["killed_now"] for r in rows if r["control"]),
           "not_fail_first": bad, "results": rows}
    with open(out, "w") as f:
        json.dump(doc, f, indent=1, allow_nan=False)
        f.write("\n")
    print(f"[failfirst-r3] {doc['n_mutants']} mutants: {doc['n_false_pass_at_old_commit']} false PASS at {commit}, {doc['n_killed_now']} killed now; "
          f"controls unchanged: {doc['controls_unchanged']}; not fail-first: {bad or 'none'}")
    return 0 if not bad else 1


def main(argv=None):
    ap = argparse.ArgumentParser(prog="failfirst_r3")
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make"); m.add_argument("dir")
    j = sub.add_parser("judge"); j.add_argument("dir"); j.add_argument("--out", required=True)
    r = sub.add_parser("report"); r.add_argument("old"); r.add_argument("new"); r.add_argument("--out", required=True)
    r.add_argument("--commit", default="e2dae60")
    a = ap.parse_args(argv)
    if a.cmd == "make":
        return make(a.dir)
    if a.cmd == "judge":
        return judge(a.dir, a.out)
    return report(a.old, a.new, a.out, a.commit)


if __name__ == "__main__":
    sys.exit(main())
