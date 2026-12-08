#!/usr/bin/env python3
"""Negative tests of the JSON readers of scripts/gate_f1_fresh_twins.sh itself (Block-3 review 2026-12-07, Lane A, Class A):
the final verdict scorer and the `do_untouched` status / pre-registration check must reject every malformed evidence
document (duplicate member name at any depth, 1e309, NaN, Infinity) and fail closed (rc != 0, gate.json verdict != PASS).
CPU only, no oracle run.

  test_gate_scorer.py [--gate GATE_SCRIPT] [--reports DIR] [--out JSON]

--gate     gate script whose Python heredocs are tested verbatim (default: scripts/gate_f1_fresh_twins.sh of this checkout;
           pass `git show afd115e:scripts/gate_f1_fresh_twins.sh` saved to a file to watch the tests fail first)
--reports  directory with the three gate reports (default: the committed tests/tolerances/fresh_twins/*.json)
--out      write the per-probe results as JSON

The verdict heredoc (`"$PY" - "$G" "$COMMIT" "$T_START" "$WRITE" <<'EOF'`) is run on a synthetic gate directory whose nine
steps are all rc 0, so the reports alone decide the verdict; the `do_untouched` heredoc (`"$PY" - "$PREREG" <<'EOF'`) is run
on a scratch copy of the four tables + the pre-registration (git objects from this repository).  Positive controls: the
clean reports PASS (rc 0) and the clean tables pass, so a scorer that rejects everything cannot pass this test.
"""
import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
REPORTS = ("fresh_replay_report.json", "roi_qualification_evidence.json", "jdhs_low_energy_trace.json")
TABLES = ("outputs.proposed.json", "state.freerun.proposed.json", "state.lockstep.proposed.json", "ratification_manifest.json")
PREREG = "tests/tolerances/fresh_twins/preregistration.json"
STEPS = ("untouched", "build", "register", "tables", "cases", "canairy", "roi", "reports", "selftest")
FAILS = []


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
    """Self-contained strict reader (this harness also runs against old gate scripts)."""
    with open(path, "rb") as f:
        return json.loads(f.read().decode("utf-8"), parse_float=_strict_float, parse_constant=_strict_const,
                          object_pairs_hook=_strict_pairs)


def check(name, cond, detail=""):
    print(f"  {'ok  ' if cond else 'FAIL'} {name}" + (f"  ({detail})" if detail and not cond else ""))
    if not cond:
        FAILS.append(name)


def heredoc(text, opener):
    """The body of the unique heredoc opened by the line `opener` (stripped) and closed by `EOF`."""
    lines = text.split("\n")
    starts = [i for i, l in enumerate(lines) if l.strip() == opener]
    if len(starts) != 1:
        raise SystemExit(f"[scorer] {len(starts)} heredocs `{opener}` in the gate script (need exactly 1)")
    i = starts[0] + 1
    j = lines.index("EOF", i)
    return "\n".join(lines[i:j]) + "\n"


def once(text, old, new):
    """Text mutation that must apply exactly once (a probe that silently did nothing would be a false kill)."""
    n = text.count(old)
    if n < 1:
        raise SystemExit(f"[scorer] probe anchor {old!r} not found")
    return text.replace(old, new, 1)


def top(member):
    return lambda t: once(t, "{", "{" + member + ", ")


# (name, report file, mutation of its text).  The first six are the Block-3 critic probes (neon-scorer-probe.json /
# strict-json-probe.json) on roi_qualification_evidence.json; the rest cover the other two reports and non-JSON-literal flags.
SCORER_PROBES = [
    ("roi: duplicate qualified_binary_scope false, then true", "roi_qualification_evidence.json",
     lambda t: once(t, '"qualified_binary_scope": true', '"qualified_binary_scope": false, "qualified_binary_scope": true')),
    ("roi: duplicate ok false, then true", "roi_qualification_evidence.json",
     lambda t: once(t, '"ok": true', '"ok": false, "ok": true')),
    ("roi: duplicate seconds 1e309, then 1.0", "roi_qualification_evidence.json", top('"seconds": 1e309, "seconds": 1.0')),
    ("roi: standalone 1e309", "roi_qualification_evidence.json", top('"probe_overflow": 1e309')),
    ("roi: NaN", "roi_qualification_evidence.json", top('"probe_nan": NaN')),
    ("roi: Infinity", "roi_qualification_evidence.json", top('"probe_inf": Infinity')),
    ("roi: -Infinity nested", "roi_qualification_evidence.json",
     lambda t: once(t, '"completeness": {', '"completeness": {"probe": -Infinity, ')),
    ("fresh_replay: duplicate parity_all false, then true", "fresh_replay_report.json",
     lambda t: once(t, '"parity_all": true', '"parity_all": false, "parity_all": true')),
    ("fresh_replay: 1e309", "fresh_replay_report.json", top('"probe_overflow": 1e309')),
    ("jdhs: duplicate judge_all_twins_pass false, then true", "jdhs_low_energy_trace.json",
     lambda t: once(t, '"judge_all_twins_pass": true', '"judge_all_twins_pass": false, "judge_all_twins_pass": true')),
    ("jdhs: NaN worst ratio", "jdhs_low_energy_trace.json", lambda t: once(t, '"F_stopc_worst_ratio": ', '"F_stopc_worst_ratio": NaN, "x": ')),
    ("roi: qualified_binary_scope as the string \"false\"", "roi_qualification_evidence.json",
     lambda t: once(t, '"qualified_binary_scope": true', '"qualified_binary_scope": "false"')),
    ("roi: completeness.ok as the number 1", "roi_qualification_evidence.json", lambda t: once(t, '"ok": true', '"ok": 1')),
    ("roi: top level is an array", "roi_qualification_evidence.json", lambda t: "[" + t.rstrip() + "]\n"),
    ("roi: verdict missing (schema)", "roi_qualification_evidence.json", lambda t: once(t, '"verdict": {', '"verdict_gone": {')),
]

UNTOUCHED_PROBES = [
    ("outputs.proposed.json: duplicate status RATIFIED, then PROPOSED", "tests/tolerances/outputs.proposed.json",
     lambda t: once(t, '"status": "PROPOSED', '"status": "RATIFIED", "status": "PROPOSED')),
    ("ratification_manifest.json: duplicate status RATIFIED, then PROPOSED", "tests/tolerances/ratification_manifest.json",
     lambda t: once(t, '"status": "PROPOSED', '"status": "RATIFIED", "status": "PROPOSED')),
    ("state.lockstep.proposed.json: 1e309", "tests/tolerances/state.lockstep.proposed.json", top('"probe_overflow": 1e309')),
    ("state.freerun.proposed.json: NaN", "tests/tolerances/state.freerun.proposed.json", top('"probe_nan": NaN')),
    ("state.freerun.proposed.json: Infinity", "tests/tolerances/state.freerun.proposed.json", top('"probe_inf": Infinity')),
    ("preregistration: duplicate key inside amendment_swgcmp_followup", PREREG,
     lambda t: once(t, '"amendment_swgcmp_followup": {', '"amendment_swgcmp_followup": {"probe": 1, "probe": 2, ')),
    ("preregistration: 1e309 inside amendment_swgcmp_followup", PREREG,
     lambda t: once(t, '"amendment_swgcmp_followup": {', '"amendment_swgcmp_followup": {"probe": 1e309, ')),
]


def run_scorer(body, reports, mutate, tmp):
    g = tempfile.mkdtemp(prefix="g_", dir=tmp)
    os.makedirs(os.path.join(g, "logs"))
    os.makedirs(os.path.join(g, "reports"))
    with open(os.path.join(g, "steps.tsv"), "w") as f:
        f.writelines(f"{s}\t0\t1\n" for s in STEPS)
    with open(os.path.join(g, "logs", "disk_mb.log"), "w") as f:
        f.write("1\n")
    for fn in REPORTS:
        shutil.copyfile(os.path.join(reports, fn), os.path.join(g, "reports", fn))
    if mutate:
        fn, fx = mutate
        p = os.path.join(g, "reports", fn)
        t = open(p).read()
        open(p, "w").write(fx(t))
    env = dict(os.environ, SWG_DATA=tmp, SWG_CPUS=os.environ.get("SWG_CPUS", ""))
    cp = subprocess.run([sys.executable, "-", g, "000000000000", "0", "0"], input=body, text=True, cwd=ROOT, env=env,
                        capture_output=True, timeout=300)
    gj = os.path.join(g, "gate.json")
    verdict, strict_ok = None, None
    if os.path.exists(gj):
        try:
            verdict = load_strict(gj).get("verdict")
            strict_ok = True
        except ValueError:
            strict_ok = False
            verdict = json.load(open(gj)).get("verdict")
    shutil.rmtree(g)
    return {"rc": cp.returncode, "verdict": verdict, "gate_json_strict": strict_ok, "stdout_tail": cp.stdout[-400:], "stderr_tail": cp.stderr[-300:]}


def run_untouched(body, mutate, tmp):
    d = tempfile.mkdtemp(prefix="u_", dir=tmp)
    os.makedirs(os.path.join(d, "tests", "tolerances", "fresh_twins"))
    os.symlink(os.path.join(ROOT, "tools"), os.path.join(d, "tools"))
    for fn in TABLES:
        shutil.copyfile(os.path.join(ROOT, "tests", "tolerances", fn), os.path.join(d, "tests", "tolerances", fn))
    shutil.copyfile(os.path.join(ROOT, PREREG), os.path.join(d, PREREG))
    if mutate:
        rel, fx = mutate
        p = os.path.join(d, rel)
        t = open(p).read()
        open(p, "w").write(fx(t))
    gitdir = subprocess.run(["git", "rev-parse", "--absolute-git-dir"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    env = dict(os.environ, GIT_DIR=gitdir)
    cp = subprocess.run([sys.executable, "-", PREREG], input=body, text=True, cwd=d, env=env, capture_output=True, timeout=120)
    shutil.rmtree(d)
    return {"rc": cp.returncode, "stdout_tail": cp.stdout[-400:], "stderr_tail": cp.stderr[-300:]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gate", default=os.path.join(ROOT, "scripts", "gate_f1_fresh_twins.sh"))
    ap.add_argument("--reports", default=HERE)
    ap.add_argument("--out")
    a = ap.parse_args()
    text = open(a.gate).read()
    scorer = heredoc(text, '"$PY" - "$G" "$COMMIT" "$T_START" "$WRITE" <<\'EOF\'')
    untouched = heredoc(text, '"$PY" - "$PREREG" <<\'EOF\' || rc=1')
    print(f"[scorer] gate under test: {a.gate}; reports {a.reports}")
    res = {"gate": a.gate, "reports": a.reports, "scorer": {}, "untouched": {}}
    tmp = tempfile.mkdtemp(prefix="ft_scorer_")
    try:
        r = run_scorer(scorer, a.reports, None, tmp)
        res["scorer"]["clean (positive control)"] = r
        check("scorer: clean reports PASS (positive control)", r["rc"] == 0 and r["verdict"] == "PASS", str(r))
        check("scorer: gate.json of the clean run is strict JSON", r["gate_json_strict"] is True, str(r))
        for name, fn, fx in SCORER_PROBES:
            r = run_scorer(scorer, a.reports, (fn, fx), tmp)
            res["scorer"][name] = r
            check(f"scorer: {name} -> rc != 0 and verdict != PASS", r["rc"] != 0 and r["verdict"] != "PASS",
                  f"rc {r['rc']}, verdict {r['verdict']}")
            if r["verdict"] is not None:
                check(f"scorer: {name} -> gate.json still written as strict JSON", r["gate_json_strict"] is True, str(r))
        r = run_untouched(untouched, None, tmp)
        res["untouched"]["clean (positive control)"] = r
        check("untouched: clean tables + pre-registration pass (positive control)", r["rc"] == 0, str(r))
        for name, rel, fx in UNTOUCHED_PROBES:
            r = run_untouched(untouched, (rel, fx), tmp)
            res["untouched"][name] = r
            check(f"untouched: {name} -> rc != 0", r["rc"] != 0, f"rc {r['rc']}")
    finally:
        shutil.rmtree(tmp)
    res["failed"] = FAILS
    res["verdict"] = "FAIL" if FAILS else "PASS"
    if a.out:
        with open(a.out, "w") as f:
            json.dump(res, f, indent=1, allow_nan=False)
            f.write("\n")
    print(f"[scorer] {res['verdict']}: {len(FAILS)} failed check(s)" + (f": {FAILS}" if FAILS else ""))
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
