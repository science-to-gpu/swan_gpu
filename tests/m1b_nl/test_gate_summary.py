"""Pass-2/3 delta probes of the m1b-nl-triad gate summarizer (Block-1 review, second pass).

  source scripts/host.sh; python3 tests/m1b_nl/test_gate_summary.py [--summary PATH] [--evidence STEPS_DIR] [--json OUT.json]

Loads the summarizer under test from PATH (default: the one next to this file; pass an older revision extracted with
`git show <rev>:tests/m1b_nl/gate_summary.py` for fail-first evidence) and evaluates copies of a real gate's step
evidence (default $SWG_DATA/m1b-nl-triad/gate_r1/steps). The .done binding is taken from the saved markers (the build
binaries the binding hashes are gone after a gate), so the untouched copy is a PASS control. Probes, each must FAIL closed:
  v0_numeric_overflow              V0 "seconds": 1e309 (json parses it to inf without parse_constant)
  release_missing_output           one deck output dropped from a release comparator record (identical count consistent)
  same_binding_after_producer_failure
                                   cuda.levels rc=124 (timeout): the marker writer must refuse to write <case>.done and
                                   a same-binding resume with an existing marker must redo the case, never skip it
  r3 (Pass-3 delta, json.loads keeps the LAST duplicate member, so a non-finite first member escaped the finite walk):
  dup_top_overflow                 "seconds":1e309,"seconds":<genuine> in cuda.levels: summary FAIL, --mark-done rc 1 and
                                   no marker, --resume-decision "redo" under a matching marker
  dup_nested_overflow              nested v0 "tasks":1e309,"tasks":<genuine>: summary FAIL
  dup_finite_ok                    top-level "ok":false,"ok":true: summary FAIL (any duplicate member is rejected)
Exit 0 iff the control passes and every probe fails closed.
"""
import contextlib
import importlib.util
import io
import json
import os
import shutil
import sys
import tempfile

sys.dont_write_bytecode = True  # never leave __pycache__ next to an extracted summarizer revision

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
C, L = "m1b_nl_triad", "m1b_nl_triad_lta"


def opt(args, name, default):
    if name in args:
        i = args.index(name)
        v = args[i + 1]
        del args[i:i + 2]
        return v
    return default


def load_module(path):
    spec = importlib.util.spec_from_file_location("gate_summary_under_test", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def put(p, txt):
    with open(p, "w") as f:
        f.write(txt)


def main(argv):
    args = list(argv[1:])
    summary = opt(args, "--summary", os.path.join(HERE, "gate_summary.py"))
    if "--evidence" not in args and not os.environ.get("SWG_DATA"):
        print("SWG_DATA unset: source scripts/host.sh or pass --evidence STEPS_DIR", file=sys.stderr)
        return 2
    evid = opt(args, "--evidence", os.path.join(os.environ.get("SWG_DATA", ""), "m1b-nl-triad", "gate_r1", "steps"))
    jout = opt(args, "--json", None)
    if not os.path.isfile(os.path.join(evid, C + ".done")):
        print("evidence %s has no %s.done" % (evid, C), file=sys.stderr)
        return 2
    m = load_module(summary)
    saved = {c: json.load(open(os.path.join(evid, c + ".done"))) for c in (C, L)}
    commit = saved[C]["commit"]
    m.binding = lambda root, out, case, commit_: dict(saved[case], commit=commit_)  # binding as recorded at gate time
    tmp = tempfile.mkdtemp(prefix="nl_probe_", dir=os.path.dirname(os.path.dirname(evid)))
    res = {"summary": summary, "evidence": evid, "commit": commit}

    def fresh(tag):
        d = os.path.join(tmp, tag)
        shutil.copytree(evid, os.path.join(d, "steps"))
        return d, os.path.join(d, "steps")

    def full_verdict(d):
        try:
            doc = m.Ev(d, commit, 0, 0, ROOT).run()
            return doc["verdict"], doc["fails"][:4]
        except Exception as e:  # a crash is not a PASS
            return "CRASH", ["%s: %s" % (type(e).__name__, e)]

    def cli(*a):
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(io.StringIO()):
                rc = m.main(["gate_summary.py"] + list(a))
        except BaseException as e:  # SystemExit / ValueError of an older CLI without the mode
            return "EXC", "%s: %s" % (type(e).__name__, e)
        return rc, buf.getvalue().strip()

    try:
        d, S = fresh("control")
        v, f = full_verdict(d)
        res["control"] = {"verdict": v, "fails": f}

        d, S = fresh("v0_numeric_overflow")
        p = os.path.join(S, C + ".cuda.levels.json")
        txt = open(p).read()
        assert '"seconds":' in txt
        put(p, txt.replace('"seconds":', '"seconds":1e309,"x":', 1))
        v, f = full_verdict(d)
        res["v0_numeric_overflow"] = {"verdict": v, "fails": f}

        d, S = fresh("release_missing_output")
        p = os.path.join(S, L + ".release.strict.cmp.json")
        o = json.load(open(p))
        o["files"].pop(L + ".tab")
        o["identical"] = len(o["files"])
        json.dump(o, open(p, "w"))
        v, f = full_verdict(d)
        res["release_missing_output"] = {"verdict": v, "fails": f}

        # producer timeout, same binding: (a) marker writer, (b) resume decision with a marker already present
        d, S = fresh("same_binding_after_producer_failure")
        put(os.path.join(S, C + ".cuda.levels.rc"), "124\n")
        os.remove(os.path.join(S, C + ".done"))
        mrc, mout = cli("--mark-done", ROOT, d, C, commit)
        marker = os.path.exists(os.path.join(S, C + ".done"))
        put(os.path.join(S, C + ".done"), json.dumps(m.binding(ROOT, d, C, commit), sort_keys=True) + "\n")
        drc, dout = cli("--resume-decision", ROOT, d, C, commit)
        # positive control of the same two modes on the untouched evidence (they must not just always refuse)
        d2, S2 = fresh("same_binding_control")
        os.remove(os.path.join(S2, L + ".done"))
        crc, _ = cli("--mark-done", ROOT, d2, L, commit)
        cmarker = os.path.exists(os.path.join(S2, L + ".done"))
        cdrc, cdout = cli("--resume-decision", ROOT, d2, L, commit)
        refused = mrc == 1 and not marker and drc == 0 and dout == "redo"
        res["same_binding_after_producer_failure"] = {
            "verdict": "FAIL" if refused else "PASS", "mark_done_rc": mrc, "marker_written": marker,
            "resume_decision": dout[:200], "resume_rc": drc,
            "control": {"mark_done_rc": crc, "marker_written": cmarker, "resume_decision": cdout[:200]},
            "control_ok": crc == 0 and cmarker and cdout == "skip"}

        # r3: duplicate JSON members (first one non-finite / contradicting) -- scoring, marker writer, resume decision
        def dup(tag, name, old, new):
            d, S = fresh(tag)
            p = os.path.join(S, name)
            txt = open(p).read()
            assert old in txt, (tag, old)
            put(p, txt.replace(old, new, 1))
            v, f = full_verdict(d)
            return d, S, {"verdict": v, "fails": f}

        d, S, r = dup("dup_top_overflow", C + ".cuda.levels.json", '"seconds":', '"seconds":1e309,"seconds":')
        os.remove(os.path.join(S, C + ".done"))
        mrc, mout = cli("--mark-done", ROOT, d, C, commit)
        marker = os.path.exists(os.path.join(S, C + ".done"))
        put(os.path.join(S, C + ".done"), json.dumps(m.binding(ROOT, d, C, commit), sort_keys=True) + "\n")
        drc, dout = cli("--resume-decision", ROOT, d, C, commit)
        r.update(mark_done_rc=mrc, marker_written=marker, resume_decision=dout[:200], resume_rc=drc)
        r["verdict"] = "FAIL" if (r["verdict"] == "FAIL" and mrc == 1 and not marker and drc == 0 and dout == "redo") else "PASS"
        res["dup_top_overflow"] = r
        res["dup_nested_overflow"] = dup("dup_nested_overflow", L + ".cpu.levels.json", '"tasks":', '"tasks":1e309,"tasks":')[2]
        res["dup_finite_ok"] = dup("dup_finite_ok", C + ".cpu.b8.json", '{"ok":', '{"ok":false,"ok":')[2]
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    probes = ("v0_numeric_overflow", "release_missing_output", "same_binding_after_producer_failure",
              "dup_top_overflow", "dup_nested_overflow", "dup_finite_ok")
    ok = res["control"]["verdict"] == "PASS" and all(res[k]["verdict"] == "FAIL" for k in probes) \
        and res["same_binding_after_producer_failure"]["control_ok"]
    res["ok"] = ok
    for k in ("control",) + probes:
        r = res[k]
        print("%-38s %s" % (k, r["verdict"] if "mark_done_rc" not in r else
                             "%s (mark-done rc %s marker %s, resume %r%s)" % (
                                 r["verdict"], r["mark_done_rc"], r["marker_written"], r["resume_decision"][:40],
                                 "; control ok %s" % r["control_ok"] if "control_ok" in r else "")))
    print("RESULT", "OK" if ok else "NOT-OK", "(control PASS + all %d probes FAIL closed)" % len(probes) if ok else "")
    if jout:
        with open(jout, "w") as f:
            json.dump(res, f, indent=1)
            f.write("\n")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
