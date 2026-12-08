"""Fail-first evidence for the fixes of the critic review 2026-12-06 (dev-record).

Every finding gets its mutant as INPUT DATA (files, pickled datasets, pair documents), written once by the present
tree; the same inputs are then judged by the comparator of an old commit and by the present one:

  PYTHONPATH=tools          python tests/tolerances/failfirst.py make  DIR [--old-replay DIR_OF_OLD_PAIR_DOCUMENTS]
  PYTHONPATH=<old>/tools    python tests/tolerances/failfirst.py judge DIR --out old.json     # e.g. git archive 79e647f
  PYTHONPATH=tools          python tests/tolerances/failfirst.py judge DIR --out new.json
  python tests/tolerances/failfirst.py report old.json new.json --out tests/tolerances/failfirst_79e647f.json

`judge` uses only what both comparators have (compare_paths, compare, Deck, load_file, twin merge) and adapts to the
old call signature (the old judge took the effective options from the caller).  A job is a false PASS of the old
judge when its `got` is the value in `false_pass`; the present judge must give `fixed`.  CPU only, seconds.
"""
import argparse
import contextlib
import copy
import inspect
import io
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


def dump_ds(ds):
    return {k: dict(kind=f.kind, data=np.array(f.data()) if f.kind not in ("text", "bytes") else f.data(), shape=f.shape, dtype=f.dtype,
                    meta=f.meta, undefined=f.undefined, quirk=f.quirk, fill=f.fill, invalid=f.invalid, quantum=f.quantum) for k, f in ds.items()}


def make(d, old_replay):
    from swgcmp import selftest2 as st
    from swgcmp.selftest import write_mat
    F32 = np.float32
    os.makedirs(d)
    P = lambda n: os.path.join(d, n)
    st.registry(d)
    jobs = []
    J = lambda **kw: jobs.append(kw)
    rel = lambda p: os.path.relpath(p, d)
    cols = lambda h, dd: [("Hsig", "m", h), ("Dir", "degr", dd)]
    fm = ("%.5f", "%.3f")
    B = lambda path, case=st.CASE: (st.bind_dir(os.path.dirname(path), case), path)[1]
    # 1 convergence updates on the mesh path
    tiny, ph, qt = st.state_tiny()
    with open(P("tiny.pkl"), "wb") as f:
        pickle.dump({"ref": dump_ds(tiny), "jdhs": dump_ds(st.fmut(tiny, "iter.COMPDA.JDHS[iter=2]", st.at(ph, 0.0))),
                     "jdtm": dump_ds(st.fmut(tiny, "iter.COMPDA.JDTM[iter=2]", st.at(qt, 0.0)))}, f)
    for i, c, what in (("1a", "jdhs", "JDHS update 1.9073486e-06 m"), ("1b", "jdtm", "JDTM update 1.4305115e-06 s")):
        J(id=i, finding=1, kind="mem", what=f"positive {what} at one vertex zeroed (mesh path)", pkl="tiny.pkl", ref="ref", cand=c,
          table="state.freerun", only=r"COMPDA\.JD(HS|TM)", case=st.CASE, deck=st.DECKS[st.CASE], options_old=OPT, false_pass="PASS", fixed="FAIL")
    # 2 formatted output
    b0 = B(st.write_table(P("b0/s.tab"), cols([3.19313, 2.0, 0.5, 1.0], [9.907, 45.0, 180.0, 90.0]), fm))
    b1 = B(st.write_table(P("b1/s.tab"), cols(["0.E+01", 2.0, 0.5, 1.0], [9.907, 45.0, 180.0, 90.0]), fm))
    b3 = B(st.write_table(P("b3/s.tab"), cols([3.19313, 2.0, 0.5, 1.0], ["4E+02", 45.0, 180.0, 90.0]), fm))
    for i, c, what in (("2a", b1, "Hsig 3.19313 printed as 0.E+01"), ("2b", b3, "Dir 9.907 printed as 4E+02")):
        J(id=i, finding=2, kind="files", what=f"candidate table: {what}", ref=rel(b0), cand=rel(c), table="outputs", hmax=3.19313, case=st.CASE,
          options_old=OPT, false_pass="PASS", fixed="FAIL")
    # 3 peak indices and type-53 branches
    ds, fills = st.outputs()
    stale = st.fmut(ds, "hot.AC2", st.spectrum_of(0, k=st.KP[0] + 1, j=st.JD[0] + 1))
    last = st.fmut(ds, "hot.AC2", st.spectrum_of(4, k=st.MS - 1))
    neg = st.fmut(ds, "t.mat.Hsig", st.at(6, -0.001))
    win = st.fmut(ds, "t.mat.Dir", st.at(2, 180.01))
    with open(P("outputs.pkl"), "wb") as f:
        pickle.dump({"ref": dump_ds(ds), "stale": dump_ds(stale), "last": dump_ds(last), "neg": dump_ds(neg), "win": dump_ds(win),
                     "nohsig": dump_ds(st.without(ds, "t.mat.Hsig")), "fills": fills}, f)
    M = lambda i, finding, what, cand, **kw: J(**dict(dict(id=i, finding=finding, kind="mem", what=what, pkl="outputs.pkl", ref="ref", cand=cand,
                                                       table="outputs", case=st.CASE, deck=st.DECKS[st.CASE], options_old=OPT, only=None,
                                                       false_pass="PASS", fixed="FAIL"), **kw))
    M("3a", 3, "candidate spectrum moved ISIGM and IDIRM, delivered PkDir / RTpeak / TPsmoo stale", "stale", only=r"\.(PkDir|RTpeak|TPsmoo)$")
    M("3b", 3, "candidate spectrum elects the last bin, a finite TPS is delivered", "last", only=r"\.TPsmoo$")
    # 4 case label, QC 2, bounds under the diagnostic
    sector = (np.pi / 2) / 6
    sr, sr1 = st.savepoint(P("sp_ring.swgsp"), [3, 0, 2, 1], sector), st.savepoint(P("sp_ring_1ulp.swgsp"), [3, 0, 2, 1], sector, 1)
    J(id="4a", finding=4, kind="files", what="one-ulp JHS change between savepoints of the diagnostic class under --case haringvliet01", ref=rel(sr),
      cand=rel(sr1), table="state.freerun", case="haringvliet01", options_old=None, false_pass="PASS", fixed="FAIL")
    J(id="4b", finding=4, kind="fact", what="deck command `QC 2`: IQCM of the effective options", expr="deck_scat", text=st.DECKS[st.CASE_RING],
      false_pass=0, fixed=2)
    M("4c", 4, "the same negative Hsig in reference and candidate on the strict-diagnostic fixture", "neg", ref="neg", case=st.CASE_RING,
      deck=st.DECKS[st.CASE_RING], options_old=RING, deck_old=None)
    # 5 scope of direction masks and admission
    M("5a", 5, "DIR with a frequency window against the full-band Hsig mask, 0.01 deg off", "win", case=st.CASE_WIN, deck=st.DECKS[st.CASE_WIN])
    M("5b", 5, "--only DIR, the candidate does not deliver the Hsig of the mask", "nohsig", only=r"\.Dir$")
    hs, dr = [1.0, 2.0, 0.5, 3.0], [10.0, -999.0, 180.0, 90.0]
    u0 = st.write_table(P("u0/s.tab"), cols(hs, dr), fm)
    J(id="5c", finding=5, kind="blockers", what="unregistered one-field fragment, no options: number of prod blockers besides the table status",
      ref=rel(u0), cand=rel(u0), table="outputs", only=r"\.Hsig$", case=None, options_old=None, false_pass=0, fixed="> 0")
    # 6 delivered data and structure
    hfq, hdir, hac = (np.asarray(ds[k].data()) for k in ("hot.freq", "hot.dir", "hot.AC2"))
    for n, fa in (("h0", 1.0), ("h2", 100.0)):
        st.bind_dir(P(n), st.CASE, outputs=["a.hot", "b.hot"])
        st.write_hot(P(n + "/a.hot"), hac * F32(fa), hfq, hdir)
        st.write_hot(P(n + "/b.hot"), hac * F32(0.5), hfq, hdir)
    n0 = st.write_hot(P("n0/a.hot"), hac, hfq, hdir, chtime="20260320.060000")
    n1 = st.write_hot(P("n1/a.hot"), hac, hfq, hdir, chtime="20260321.060000")
    hv = np.array([1.0, 2.0, 0.5, 3.0, 1.5], F32)
    v0, v4 = st.write_vts(P("k0/x.vts"), hv), st.write_vts(P("k4/x.vts"), hv, tail=b"\n  </AppendedData>\n</VTKFil>\n")
    dens = np.array([[0.0, 0.1552, 0.3545, 0.0123], [0.0, 0.2000, 0.1000, 0.0500]])
    s0, s2 = st.write_spc(P("p0/s.spc"), dens), st.write_spc(P("p2/s.spc"), dens, locnum=[1, 1])
    for n, body in (("w0", "count 9007199254740992 1.0\n"), ("w2", "count 9007199254740993 1.0\n")):
        os.makedirs(P(n))
        with open(P(n + "/u.txt"), "w") as f:
            f.write(body)
    for i, r, c, what in (("6a", P("h0"), P("h2"), "the earlier of two hotfiles of a run has 100 x AC2"), ("6b", n0, n1, "restart time of the hotfile one day later"),
                          ("6c", v0, v4, "VTK file with a damaged closing tag"), ("6d", s0, s2, "spectral file with a duplicated LOCATION number"),
                          ("6e", P("w0/u.txt"), P("w2/u.txt"), "integer tokens 2^53 and 2^53 + 1 in an unresolved text payload")):
        J(id=i, finding=6, kind="files", what=what, ref=rel(r), cand=rel(c), table=None, case=None, options_old=None, false_pass="PASS", fixed="FAIL")
    # 7 replay parity
    if old_replay:
        os.makedirs(P("replay"))
        for fn in sorted(os.listdir(old_replay)):
            if fn.endswith(".json"):
                e = load_strict(os.path.join(old_replay, fn))
                if fn == "haringvliet01.o0.json":
                    e["inst_outputs_equal_serial"] = False
                with open(P("replay/" + fn), "w") as f:
                    json.dump(e, f, allow_nan=False)
        J(id="7", finding=7, kind="merge", what="pair documents of the gate of 79e647f with haringvliet01.o0.json inst_outputs_equal_serial = false: "
          "exit code of `twin merge --check-expectations`", source="replay", false_pass=0, fixed=1)
    # the two unit fixes
    J(id="8a", finding="units", kind="fact", what="unit of quantity 171 (NPART) in the registry", expr="npart_unit", false_pass="W/m2", fixed="m")
    write_mat(P("g0/t.mat"), [("Ssurf", np.array([[0.0, 1e-3, 5e-2, 1e-2]], "<f4"))])
    J(id="8b", finding="units", kind="fact", what="unit of binary Ssurf under SET INRHOG 1", expr="ssurf_unit", path="g0/t.mat", text=st.DECKS[st.CASE_RHOG],
      false_pass="m2/s", fixed="W/m2")
    with open(P("jobs.json"), "w") as f:
        json.dump(jobs, f, indent=1, allow_nan=False)
    print(f"[failfirst] {len(jobs)} jobs in {d}")
    return 0


def judge(d, out):
    import swgcmp
    from swgcmp import api, core, deck as deck_mod, twin
    from swgcmp.deck import Deck
    from swgcmp.loaders import load_file
    from swgcmp.quantities_data import QUANTITIES
    old = "options" in inspect.signature(api.compare_paths).parameters
    if hasattr(deck_mod, "CASE_DIRS"):
        deck_mod.CASE_DIRS.append(os.path.join(d, "cases"))
    tdir = os.path.join(api.ROOT, "tests", "tolerances")
    P = lambda n: os.path.join(d, n)

    def table(name, hmax=3.0):
        if name is None:
            return None
        doc = copy.deepcopy(api.load_tolerances(os.path.join(tdir, name + ".proposed.json")).doc)
        for c in ("selftest", "selftest_ring", "selftest_win", "selftest_rhog"):
            doc.setdefault("fixtures", {})[c] = {"role": "selftest", "effective_options": RING if c == "selftest_ring" else OPT, "Hsig_ref_max": hmax,
                                                 "Hmin_m": math.sqrt(0.001) * hmax, "all_calm": False}
        return core.Tolerances(doc, source="PROPOSED " + name + " + synthetic fixtures")

    def fields(blob):
        return {k: core.Field(k, v["kind"], v["data"], v["shape"], v["dtype"], meta=v["meta"], undefined=v["undefined"], quirk=v["quirk"],
                              fill=v["fill"], invalid=v["invalid"], quantum=v["quantum"]) for k, v in blob.items()}
    res = []
    for j in load_strict(P("jobs.json")):
        try:
            if j["kind"] in ("files", "blockers"):
                kw = dict(only=j.get("only"), case=j["case"], fills={})
                if old:
                    kw["options"] = j["options_old"]
                doc = api.compare_paths(P(j["ref"]), P(j["cand"]), table(j["table"], j.get("hmax", 3.0)), **kw)
                got = doc["verdict"] if j["kind"] == "files" else sum(1 for b in doc["prod_admission"]["blockers"]
                                                                         if "tolerance table status" not in b and b != "verdict is FAIL")
                why = doc["fail_reasons"][:3] if j["kind"] == "files" else doc["prod_admission"]["blockers"]
            elif j["kind"] == "mem":
                blob = pickle.load(open(P(j["pkl"]), "rb"))
                kw = dict(only=j.get("only"), fills=blob.get("fills"), case=j["case"])
                text = j.get("deck_old", j["deck"]) if old else j["deck"]
                kw["deck"] = Deck(text) if text else None
                if old:
                    kw["options"] = j["options_old"]
                doc = core.compare(fields(blob[j["ref"]]), fields(blob[j["cand"]]), table(j["table"]), **kw)
                got, why = doc["verdict"], doc["fail_reasons"][:3]
            elif j["kind"] == "merge":
                src = P(j["source"] + ".copy")
                shutil.copytree(P(j["source"]), src)
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    got = twin.main(["merge", "--from", src, "--out", P("merged.json"), "--check-expectations"])
                why = [l for l in buf.getvalue().split("\n") if l.strip()][-2:]
                shutil.rmtree(src)                              # the copy made three lines above
            else:
                if j["expr"] == "deck_scat":
                    got = Deck(j["text"]).effective_options()["scat"]
                elif j["expr"] == "npart_unit":
                    got = QUANTITIES[171][2]
                else:
                    got = load_file(P(j["path"]), deck=Deck(j["text"]))["t.mat.Ssurf"].meta["quantity"]["unit"]
                why = []
        except Exception as e:                                  # noqa: BLE001 - reported as the outcome
            got, why = "ERROR", [f"{type(e).__name__}: {e}"]
        res.append({"id": j["id"], "finding": j["finding"], "what": j["what"], "got": got, "false_pass": j["false_pass"], "fixed": j["fixed"], "why": why})
        print(f"[failfirst] {j['id']:3s} got {got!r:8} {str(why)[:150]}")
    with open(out, "w") as f:
        json.dump({"comparator": api.comparator_identity(), "swgcmp": os.path.dirname(os.path.abspath(swgcmp.__file__)), "old_call_signature": old,
                   "results": res}, f, indent=1, allow_nan=False)
    return 0


def report(old, new, out, commit):
    o, n = load_strict(old), load_strict(new)
    rows, bad = [], []
    for a, b in zip(o["results"], n["results"]):
        fixed = (b["got"] > 0) if b["fixed"] == "> 0" else b["got"] == b["fixed"]
        row = {"id": a["id"], "finding": a["finding"], "mutant": a["what"], "old_judge": a["got"], "old_was_false_pass": a["got"] == a["false_pass"],
               "new_judge": b["got"], "new_reasons": b["why"], "killed_now": bool(fixed)}
        rows.append(row)
        if not (row["old_was_false_pass"] and row["killed_now"]):
            bad.append(a["id"])
    doc = {"what": "fail-first evidence: the same mutant inputs judged by the comparator of the old commit and by the fixed one "
                   "(tests/tolerances/failfirst.py; review dev-record)",
           "old_commit": commit, "old_comparator": o["comparator"], "new_comparator": n["comparator"], "n_mutants": len(rows),
           "n_false_pass_at_old_commit": sum(r["old_was_false_pass"] for r in rows), "n_killed_now": sum(r["killed_now"] for r in rows),
           "not_fail_first": bad, "results": rows}
    with open(out, "w") as f:
        json.dump(doc, f, indent=1, allow_nan=False)
        f.write("\n")
    print(f"[failfirst] {doc['n_mutants']} mutants: {doc['n_false_pass_at_old_commit']} false PASS at {commit}, {doc['n_killed_now']} killed now; "
          f"not fail-first: {bad or 'none'}")
    return 0 if not bad else 1


def main(argv=None):
    ap = argparse.ArgumentParser(prog="failfirst")
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make"); m.add_argument("dir"); m.add_argument("--old-replay")
    j = sub.add_parser("judge"); j.add_argument("dir"); j.add_argument("--out", required=True)
    r = sub.add_parser("report"); r.add_argument("old"); r.add_argument("new"); r.add_argument("--out", required=True)
    r.add_argument("--commit", default="79e647f")
    a = ap.parse_args(argv)
    if a.cmd == "make":
        return make(a.dir, a.old_replay)
    if a.cmd == "judge":
        return judge(a.dir, a.out)
    return report(a.old, a.new, a.out, a.commit)


if __name__ == "__main__":
    sys.exit(main())
