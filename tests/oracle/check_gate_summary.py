#!/usr/bin/env python3
"""Self-test for oracle/tools/gate_summary.py and scripts/gate_m0_oracle.sh --resume.

    check_gate_summary.py [--out JSON]

Builds a self-contained synthetic gate directory from the repository's committed manifests,
parity proofs, tolerance proposals, and current oracle/build fingerprints (never mutating any
real gate directory), then verifies:
  - clean complete gate -> PASS (rc=0)
  - missing case_done end mark -> FAIL (rc=1, complete=false)
  - failed case sub-step (creader rc=1) + FAIL creader proof -> FAIL (rc=1)
  - failed case sub-step alone (even if case_done rc=0 and proofs PASS) -> FAIL (rc=1)
  - failed case_done marker (case_done rc=1) -> FAIL (rc=1)
  - creader proof FAIL alone or missing -> FAIL (rc=1)
  - failed or missing required step in steps.tsv -> FAIL (rc=1)
  - missing required case sub-step (e.g. stripped twinruns) -> FAIL (rc=1, complete=false) and rejected on --resume
  - invalid case_done marker (moved to line 1, empty duration, duplicated, trailing row) -> FAIL (rc=1, complete=false) and rejected on --resume
  - unresolved aggregate steps.tsv failure (parity/visit/cases rc=1 or malformed steps.tsv) -> invalidates contributing cases across the full suite (even under SWG_GATE_CASES filtered --resume) and persists across a second --resume
  - malformed rc=0 case row (e.g. parity\t0\t) or incompatible nonzero rc does NOT explain aggregate parity rc=1 (invalidates all 14); well-formed matching parity\t1\t12 still keeps 13 and queues only shoal04
  - clean --keep case TSV (without optional prune1/prune) -> PASS (rc=0, complete=true) and retained on --resume
  - imports.pass=false -> FAIL (rc=1)
  - gate_selftest FAIL -> FAIL (rc=1)
  - scripts/gate_m0_oracle.sh --resume refuses to retain failed or incomplete cases,
    exits nonzero, preserves failed scratch under default cleanup (without --keep),
    and refuses to skip a failed build step.
"""
import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "oracle", "tools"))
import caseman  # noqa: E402
import gate_summary  # noqa: E402

Q1CASES = ["refrac", "slancur", "shoal01", "shoal02", "shoal03", "shoal04", "ring"]
VISIT_CASES = {"haringvliet01": "structured", "canairy_parent": "structured",
               "ring": "structured", "shoal02": "structured", "f32harin": "unstructured"}
CREADER_CASES = ("shoal01", "f32harin", "haringvliet01")
AUDIT_CASES = ("haringvliet01", "canairy_parent", "refrac")
SWGCMP_NEED = (
    "identical", "LSB", "missing", "NaN", "transposed",
    "90 degrees off at a valid cell", "replaced by Inf", "genuine (quiet) NaN",
    "without a registered mask", "a number where the oracle has a fill",
    "not the registered mask", "all-zero reference against", "`skip` entry",
    "energy-mask field",
)


def git_commit_tag():
    c = subprocess.check_output(["git", "rev-parse", "--short=12", "HEAD"], cwd=ROOT, text=True).strip()
    dirty = subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT, text=True).strip()
    return f"{c}-dirty" if dirty else c


def write_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=1)
        f.write("\n")


def build_baseline(base_dir):
    """Populate base_dir with minimal consistent artifacts that must PASS gate_summary.py."""
    ser_fp = gate_summary.fingerprint("serial")
    inst_fp = gate_summary.fingerprint("inst")
    if not ser_fp or not inst_fp:
        raise RuntimeError("oracle/build/{serial,inst}.fingerprint required to run check_gate_summary.py")
    ser_sha = ser_fp["exe_sha256"]
    inst_sha = inst_fp["exe_sha256"]
    cases = list(caseman.cases())

    for sub in ("logs", "runs", "parity/mutant", "visit", "creader", "audit", "twin/parts", "cases", "excmask"):
        os.makedirs(os.path.join(base_dir, sub), exist_ok=True)
    with open(os.path.join(base_dir, ".swg_gate_dir"), "w") as f:
        f.write(os.path.realpath(base_dir) + "\n")

    # steps.tsv: every required step rc=0
    with open(os.path.join(base_dir, "steps.tsv"), "w") as f:
        for s in gate_summary.REQUIRED_STEPS:
            f.write(f"{s}\t0\t1\n")

    # per-case artifacts
    twin_cases = {}
    for c in cases:
        m = caseman.manifest(c)
        outs = {k: {"sha256": h} for k, h in m["reference"]["outputs"].items()}
        run_doc = {"status": "ok", "exe_sha256": ser_sha, "iterations": m["iterations"],
                   "wall_s": m["reference"]["wall_s"], "outputs": outs}
        write_json(os.path.join(base_dir, "runs", f"{c}-serial", "run.json"), run_doc)
        write_json(os.path.join(base_dir, "excmask", f"{c}.json"),
                   {"pass": True, "cases": {c: {"fields": 0, "fills": 0}}})

        # parity proof based on committed proof so defined/file hashes match
        cp = json.load(open(os.path.join(ROOT, "tests", "oracle", "parity", f"{c}.json")))
        sp_sha = cp["modes"]["on"].get("savepoint_sha256")
        sp_def = cp["modes"]["on"].get("savepoint_sha256_defined")
        q_zero = cp["modes"]["on"].get("undefined_values_zeroed_for_that_hash")
        write_json(os.path.join(base_dir, "parity", f"{c}.json"), {
            "verdict": "PASS",
            "reference": {"run_ok": True},
            "candidate": {"exe_sha256": inst_sha},
            "modes": {
                "off": {"verdict": "PASS", "records": 0, "run_ok": True},
                "on": {"verdict": "PASS", "records": 10, "run_ok": True, "bit_preserving_compared": 1,
                       "savepoint_sha256": sp_sha, "savepoint_sha256_defined": sp_def,
                       "undefined_values_zeroed_for_that_hash": q_zero,
                       "determinism": {"quirks": [], "second_run_savepoint_sha256": sp_sha},
                       "branch_census": {"tasks": 4, "early_return": 1, "no_bin_in_sweep": 1,
                                         "computed": 2, "optional_phases": {}, "ok": True}},
            },
        })

        # cases/<c>.tsv
        substeps = ["fresh", "serial", "excmask", "parity"]
        if c == "refrac":
            substeps.append("mutant")
        if c == "haringvliet01":
            substeps.append("negatives")
        if c in VISIT_CASES:
            substeps.append("visit")
        if c in CREADER_CASES:
            substeps.append("creader")
        substeps += ["twinruns", "twin", "prune1"]
        if c in Q1CASES:
            substeps.append("canary")
            for v in ("q1one", "q1zero"):
                write_json(os.path.join(base_dir, "runs", "canary", f"{c}-{v}", "run.json"), run_doc)
        if c in AUDIT_CASES:
            substeps += ["audit", "conflicts"]
            write_json(os.path.join(base_dir, "runs", "audit", f"{c}-audit", "run.json"), run_doc)
            write_json(os.path.join(base_dir, "audit", f"{c}.conflicts.json"), {
                "tasks": 10, "access_rows": 100, "entries": 5, "unclassified": 0,
                "by_schedule_class": {"task_local": {"entries": 5}},
                "questions": {"ac2_reads_beyond_axis_upwind": 0, "hazards": [], "undefined_value_candidates": []},
                "visit_kinds": {"inconsistent_with_kgrpnt_prediction": 0, "totals": {"computed": 10, "other": 0}},
                "sweep_edge_files": [],
            })
        substeps += ["prune", "case_done"]
        with open(os.path.join(base_dir, "cases", f"{c}.tsv"), "w") as f:
            for s in substeps:
                f.write(f"{s}\t0\t1\n")

        twin_cases[c] = {"twins": {tw: {"visit_identical": True, "AC2_first_iteration": {"m0_rel": 0.0}}
                                   for tw in ("o0", "fma", "ref64")}}

    # mutant & parity negatives
    write_json(os.path.join(base_dir, "parity", "mutant", "refrac.json"), {
        "verdict": "FAIL",
        "modes": {"on": {"files": {"PRINT": {"equal": False}}}},
    })
    write_json(os.path.join(base_dir, "parity", "mutant", "negatives.json"), {
        "verdict": "PASS", "case": "haringvliet01", "checks": [{"check": "c1", "ok": True}],
    })

    # visitation & C reader
    for c, grid in VISIT_CASES.items():
        write_json(os.path.join(base_dir, "visit", f"{c}.json"), {
            "verdict": "PASS", "grid": grid, "sweeps_checked": 4, "tasks_checked": 16,
            "mismatches": [], "self_mutants_killed": 2,
        })
    for c in CREADER_CASES:
        write_json(os.path.join(base_dir, "creader", f"{c}.json"), {"verdict": "PASS"})

    # swgcmp selftest
    write_json(os.path.join(base_dir, "swgcmp_selftest.json"), {
        "verdict": "PASS", "n_checks": len(SWGCMP_NEED), "n_ok": len(SWGCMP_NEED),
        "mutants": 1, "mutants_killed": 1,
        "checks": [{"check": n, "ok": True} for n in SWGCMP_NEED],
    })

    # twin report + proposed tolerances
    write_json(os.path.join(base_dir, "twin", "twin_report.json"), {
        "cases": twin_cases, "convergence_flips": [], "twin_runs_failed": [],
        "visit_order_differs": [], "state_identical_to_serial": [],
        "savepoints_neutral_under_twin_flags": True, "state_zero_peak_fields_differing": [],
        "proposals": {},
    })
    for p in glob.glob(os.path.join(ROOT, "tests", "tolerances", "*.proposed.json")):
        shutil.copy2(p, os.path.join(base_dir, "twin", os.path.basename(p)))

    # imports, gate_selftest, schedule, logs, invocations
    write_json(os.path.join(base_dir, "imports.json"), {
        "files": 1, "violations": [], "pass": True,
    })
    write_json(os.path.join(base_dir, "gate_selftest.json"), {
        "tool": "check_gate_summary", "verdict": "PASS",
        "checks": [{"check": "control", "ok": True}],
    })
    write_json(os.path.join(base_dir, "schedule.json"), {"budget_mib": 13312, "peak_target_mib": 15360, "cpus": "1"})
    with open(os.path.join(base_dir, "schedule.tsv"), "w") as f:
        f.write("0\tinvocation\t-\t-\t0\t0\n")
    with open(os.path.join(base_dir, "invocations.tsv"), "w") as f:
        f.write(f"2026-12-05T00:00:00Z\tstart\t\t{' '.join(cases)}\n")
    with open(os.path.join(base_dir, "logs", "disk_mb.log"), "w") as f:
        f.write("100\n")
    with open(os.path.join(base_dir, "logs", "rss_kb.log"), "w") as f:
        f.write("102400\n")


def replace_text(path, old, new):
    txt = open(path).read()
    assert old in txt, f"{old!r} not found in {path}"
    with open(path, "w") as f:
        f.write(txt.replace(old, new))


def drop_lines_starting(path, prefix):
    lines = [l for l in open(path) if not l.startswith(prefix)]
    with open(path, "w") as f:
        f.writelines(lines)


def run_summary(work_dir, commit):
    p = subprocess.run([sys.executable, os.path.join(ROOT, "oracle", "tools", "gate_summary.py"),
                        work_dir, commit] + Q1CASES, capture_output=True, text=True, timeout=30)
    gj = json.load(open(os.path.join(work_dir, "gate.json")))
    return p.returncode, gj, p.stdout + p.stderr


def run_resume_existing(groot, commit, steps="summary", gate_cases=None):
    gdir = os.path.join(groot, commit)
    env = dict(os.environ)
    if gate_cases is None:
        env.pop("SWG_GATE_CASES", None)
    else:
        env["SWG_GATE_CASES"] = gate_cases
    env["SWG_GATE_ROOT"] = groot
    safe_steps = [s for s in steps.split() if s != "gateselftest"]
    env["SWG_GATE_STEPS"] = " ".join(safe_steps) if safe_steps else "none"
    env["SWG_GATE_KEEP"] = "0"
    env["SWG_IN_GATE_SELFTEST"] = "1"
    p = subprocess.run(["bash", os.path.join(ROOT, "scripts", "gate_m0_oracle.sh"), "--resume"],
                       cwd=ROOT, env=env, capture_output=True, text=True, timeout=30)
    inv_lines = [l.rstrip("\n").split("\t") for l in open(os.path.join(gdir, "invocations.tsv")) if l.strip()]
    last_inv = inv_lines[-1] if inv_lines else ["", "", "", ""]
    kept = last_inv[2].split() if len(last_inv) > 2 else []
    todo = last_inv[3].split() if len(last_inv) > 3 else []
    gj_path = os.path.join(gdir, "gate.json")
    gj = json.load(open(gj_path)) if os.path.exists(gj_path) else None
    scratch_kept = os.path.isfile(os.path.join(gdir, "runs", "shoal01-serial", "run.json"))
    return p.returncode, kept, todo, gj, scratch_kept, p.stdout + p.stderr


def run_resume_case(base_dir, tmp_root, name, commit, mutate, steps="summary", gate_cases=None):
    groot = os.path.join(tmp_root, f"resume_{name}")
    gdir = os.path.join(groot, commit)
    shutil.copytree(base_dir, gdir)
    with open(os.path.join(gdir, ".swg_gate_dir"), "w") as f:
        f.write(os.path.realpath(gdir) + "\n")
    mutate(gdir)
    return run_resume_existing(groot, commit, steps=steps, gate_cases=gate_cases)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    commit = git_commit_tag()
    checks = []

    def record(name, ok, detail):
        checks.append({"check": name, "ok": bool(ok), "detail": detail})
        print(f"  [{'ok' if ok else 'NOT OK'}] {name}: {detail}")

    with tempfile.TemporaryDirectory(prefix="swg_gate_selftest_") as tmp:
        base = os.path.join(tmp, "base")
        build_baseline(base)

        def test_summary(name, mutate, expect_ok):
            d = os.path.join(tmp, name)
            shutil.copytree(base, d)
            mutate(d)
            rc, gj, _ = run_summary(d, commit)
            ok, detail = expect_ok(rc, gj)
            record(name, ok, detail)

        # 1. Control: clean complete gate -> PASS
        test_summary(
            "control: clean complete gate",
            lambda d: None,
            lambda rc, g: (rc == 0 and g["verdict"] == "PASS" and g["complete"] is True
                           and all(g["extra"]["verdict_checks"].values()),
                           f"rc={rc} verdict={g['verdict']} complete={g['complete']}"),
        )

        # 2. Missing end mark -> FAIL, complete=false
        def mut_no_end(d):
            drop_lines_starting(os.path.join(d, "cases", "shoal01.tsv"), "case_done\t")
        test_summary(
            "negative: missing case_done end mark (shoal01)",
            mut_no_end,
            lambda rc, g: (rc == 1 and g["verdict"] == "FAIL" and g["complete"] is False
                           and "shoal01" in g["extra"]["cases_without_end_mark"],
                           f"rc={rc} verdict={g['verdict']} complete={g['complete']} no_end={g['extra']['cases_without_end_mark']}"),
        )

        # 3. Failed creader sub-step + FAIL proof (even with case_done rc=0) -> FAIL
        def mut_creader_both(d):
            replace_text(os.path.join(d, "cases", "shoal01.tsv"), "creader\t0\t", "creader\t1\t")
            replace_text(os.path.join(d, "steps.tsv"), "creader\t0\t", "creader\t1\t")
            replace_text(os.path.join(d, "steps.tsv"), "cases\t0\t", "cases\t1\t")
            write_json(os.path.join(d, "creader", "shoal01.json"), {"verdict": "FAIL"})
        test_summary(
            "negative: failed creader sub-step + FAIL creader proof (shoal01)",
            mut_creader_both,
            lambda rc, g: (rc == 1 and g["verdict"] == "FAIL"
                           and "shoal01" in g["extra"]["cases_with_failed_steps"]
                           and g["extra"]["c_reader_check"]["pass"] is False,
                           f"rc={rc} verdict={g['verdict']} failed={g['extra']['cases_with_failed_steps']} c_reader={g['extra']['c_reader_check']['pass']}"),
        )

        # 4. Failed sub-step alone in cases/shoal01.tsv (proofs and steps.tsv untouched) -> FAIL
        def mut_substep_only(d):
            replace_text(os.path.join(d, "cases", "shoal01.tsv"), "creader\t0\t", "creader\t1\t")
        test_summary(
            "negative: failed sub-step alone in cases/shoal01.tsv",
            mut_substep_only,
            lambda rc, g: (rc == 1 and g["verdict"] == "FAIL"
                           and "shoal01" in g["extra"]["cases_with_failed_steps"]
                           and g["extra"]["verdict_checks"]["no_cases_with_failed_steps"] is False,
                           f"rc={rc} verdict={g['verdict']} failed={g['extra']['cases_with_failed_steps']}"),
        )

        # 5. Failed case_done marker (case_done rc=1, all other sub-steps rc=0) -> FAIL
        def mut_case_done_fail(d):
            replace_text(os.path.join(d, "cases", "shoal01.tsv"), "case_done\t0\t", "case_done\t1\t")
        test_summary(
            "negative: failed case_done marker (rc=1)",
            mut_case_done_fail,
            lambda rc, g: (rc == 1 and g["verdict"] == "FAIL"
                           and "shoal01" in g["extra"]["cases_with_failed_steps"],
                           f"rc={rc} verdict={g['verdict']} failed={g['extra']['cases_with_failed_steps']}"),
        )

        # 6. C-reader proof FAIL alone (tsvs all rc=0) -> FAIL
        test_summary(
            "negative: creader proof FAIL alone",
            lambda d: write_json(os.path.join(d, "creader", "shoal01.json"), {"verdict": "FAIL"}),
            lambda rc, g: (rc == 1 and g["verdict"] == "FAIL"
                           and g["extra"]["c_reader_check"]["pass"] is False,
                           f"rc={rc} verdict={g['verdict']} c_reader={g['extra']['c_reader_check']['pass']}"),
        )

        # 7. Missing C-reader proof file -> FAIL
        test_summary(
            "negative: missing creader proof file (shoal01.json)",
            lambda d: os.remove(os.path.join(d, "creader", "shoal01.json")),
            lambda rc, g: (rc == 1 and g["verdict"] == "FAIL"
                           and g["extra"]["c_reader_check"]["pass"] is False,
                           f"rc={rc} verdict={g['verdict']} c_reader={g['extra']['c_reader_check']}"),
        )

        # 8. Failed required step in steps.tsv -> FAIL
        def mut_step_fail(d):
            replace_text(os.path.join(d, "steps.tsv"), "build\t0\t", "build\t1\t")
        test_summary(
            "negative: failed required step in steps.tsv (build rc=1)",
            mut_step_fail,
            lambda rc, g: (rc == 1 and g["verdict"] == "FAIL"
                           and g["extra"]["steps_check"]["pass"] is False
                           and "build" in g["extra"]["steps_check"]["failed_steps"],
                           f"rc={rc} verdict={g['verdict']} failed_steps={g['extra']['steps_check']['failed_steps']}"),
        )

        # 9. Missing required step in steps.tsv -> FAIL
        def mut_step_missing(d):
            drop_lines_starting(os.path.join(d, "steps.tsv"), "twinreport\t")
        test_summary(
            "negative: missing required step in steps.tsv (twinreport)",
            mut_step_missing,
            lambda rc, g: (rc == 1 and g["verdict"] == "FAIL"
                           and g["extra"]["steps_check"]["pass"] is False
                           and g["extra"]["steps_check"]["missing_required_steps"] == ["twinreport"],
                           f"rc={rc} verdict={g['verdict']} missing={g['extra']['steps_check']['missing_required_steps']}"),
        )

        # 10. imports.pass = false -> FAIL
        test_summary(
            "negative: imports.pass=false",
            lambda d: write_json(os.path.join(d, "imports.json"),
                                 {"files": 1, "violations": [{"file": "x.py", "line": 1, "module": "pandas"}], "pass": False}),
            lambda rc, g: (rc == 1 and g["verdict"] == "FAIL"
                           and g["extra"]["verdict_checks"]["imports_pass"] is False,
                           f"rc={rc} verdict={g['verdict']} imports_pass={g['extra']['verdict_checks']['imports_pass']}"),
        )

        # 11. gate_selftest FAIL -> FAIL
        test_summary(
            "negative: gate_selftest verdict FAIL",
            lambda d: write_json(os.path.join(d, "gate_selftest.json"),
                                 {"tool": "check_gate_summary", "verdict": "FAIL", "checks": [{"check": "x", "ok": False}]}),
            lambda rc, g: (rc == 1 and g["verdict"] == "FAIL"
                           and g["extra"]["verdict_checks"]["gate_selftest_pass"] is False,
                           f"rc={rc} verdict={g['verdict']} gate_selftest_pass={g['extra']['verdict_checks']['gate_selftest_pass']}"),
        )

        # 12. --resume refuses to retain failed sub-step (creader rc=1, case_done rc=0) and keeps failed scratch
        rc, kept, todo, gj, scratch_kept, _ = run_resume_case(base, tmp, "failed_substep", commit, mut_creader_both)
        record(
            "resume: failed sub-step case is rerun (not retained) and failed scratch is kept",
            rc != 0 and "shoal01" not in kept and "shoal01" in todo and len(kept) == len(list(caseman.cases())) - 1
            and gj is not None and gj["verdict"] == "FAIL" and scratch_kept,
            f"rc={rc} kept={len(kept)} todo={todo} verdict={gj and gj['verdict']} scratch_kept={scratch_kept}",
        )

        # 13. --resume refuses to retain failed case_done marker (rc=1) and keeps failed scratch
        rc, kept, todo, gj, scratch_kept, _ = run_resume_case(base, tmp, "failed_done", commit, mut_case_done_fail)
        record(
            "resume: failed case_done marker (rc=1) is rerun (not retained) and scratch is kept",
            rc != 0 and "shoal01" not in kept and "shoal01" in todo
            and gj is not None and gj["verdict"] == "FAIL" and scratch_kept,
            f"rc={rc} kept={len(kept)} todo={todo} verdict={gj and gj['verdict']} scratch_kept={scratch_kept}",
        )

        # 14. --resume refuses to retain missing case_done marker and keeps scratch
        rc, kept, todo, gj, scratch_kept, _ = run_resume_case(base, tmp, "missing_done", commit, mut_no_end)
        record(
            "resume: missing case_done marker is rerun (not retained) and scratch is kept",
            rc != 0 and "shoal01" not in kept and "shoal01" in todo
            and gj is not None and gj["verdict"] == "FAIL" and scratch_kept,
            f"rc={rc} kept={len(kept)} todo={todo} verdict={gj and gj['verdict']} scratch_kept={scratch_kept}",
        )

        # 15. --resume refuses to skip a failed build step
        rc, kept, todo, _, _, out_txt = run_resume_case(base, tmp, "failed_build", commit, mut_step_fail, steps="none")
        record(
            "resume: failed build step in steps.tsv is not skipped",
            rc == 0 and "builds redone" in out_txt,
            f"rc={rc} builds_redone={'builds redone' in out_txt}",
        )

        all_cases = list(caseman.cases())
        n_cases = len(all_cases)

        # 16-17. Stripped required case row (twinruns from shoal04.tsv, passing proofs + clean final case_done)
        def mut_strip_twinruns(d):
            drop_lines_starting(os.path.join(d, "cases", "shoal04.tsv"), "twinruns\t")

        test_summary(
            "negative: stripped required twinruns row (shoal04)",
            mut_strip_twinruns,
            lambda rc, g: (rc == 1 and g["verdict"] == "FAIL" and g["complete"] is False
                           and "twinruns" in (g["extra"]["cases"].get("shoal04", {}).get("missing_required_steps") or []),
                           f"rc={rc} verdict={g['verdict']} complete={g['complete']} "
                           f"missing={g['extra']['cases'].get('shoal04', {}).get('missing_required_steps')}"),
        )
        rc, kept, todo, gj, scratch_kept, _ = run_resume_case(base, tmp, "strip_twinruns", commit, mut_strip_twinruns)
        record(
            "resume: stripped required twinruns row (shoal04) is rejected (13 kept, shoal04 queued)",
            rc != 0 and "shoal04" not in kept and todo == ["shoal04"] and len(kept) == n_cases - 1
            and gj is not None and gj["verdict"] == "FAIL" and gj["complete"] is False and scratch_kept,
            f"rc={rc} kept={len(kept)} todo={todo} verdict={gj and gj['verdict']} complete={gj and gj['complete']}",
        )

        # 18-19. case_done moved to first row of shoal04.tsv
        def mut_done_first(d):
            p = os.path.join(d, "cases", "shoal04.tsv")
            lines = [l for l in open(p) if l.strip()]
            done_lines = [l for l in lines if l.startswith("case_done\t")]
            other_lines = [l for l in lines if not l.startswith("case_done\t")]
            with open(p, "w") as f:
                f.writelines(done_lines + other_lines)

        test_summary(
            "negative: case_done moved to first row (shoal04)",
            mut_done_first,
            lambda rc, g: (rc == 1 and g["verdict"] == "FAIL" and g["complete"] is False
                           and "shoal04" in g["extra"]["cases_without_end_mark"],
                           f"rc={rc} verdict={g['verdict']} complete={g['complete']} no_end={g['extra']['cases_without_end_mark']}"),
        )
        rc, kept, todo, gj, scratch_kept, _ = run_resume_case(base, tmp, "done_first", commit, mut_done_first)
        record(
            "resume: case_done moved to first row (shoal04) is rejected (13 kept, shoal04 queued)",
            rc != 0 and "shoal04" not in kept and todo == ["shoal04"] and len(kept) == n_cases - 1
            and gj is not None and gj["verdict"] == "FAIL" and gj["complete"] is False and scratch_kept,
            f"rc={rc} kept={len(kept)} todo={todo} verdict={gj and gj['verdict']} complete={gj and gj['complete']}",
        )

        # 20-21. case_done with empty duration (case_done\t0\t)
        def mut_done_empty_dur(d):
            replace_text(os.path.join(d, "cases", "shoal04.tsv"), "case_done\t0\t1\n", "case_done\t0\t\n")

        test_summary(
            "negative: case_done with empty duration (shoal04)",
            mut_done_empty_dur,
            lambda rc, g: (rc == 1 and g["verdict"] == "FAIL" and g["complete"] is False
                           and "shoal04" in g["extra"]["cases_without_end_mark"],
                           f"rc={rc} verdict={g['verdict']} complete={g['complete']} no_end={g['extra']['cases_without_end_mark']}"),
        )
        rc, kept, todo, gj, scratch_kept, _ = run_resume_case(base, tmp, "done_empty_dur", commit, mut_done_empty_dur)
        record(
            "resume: case_done with empty duration (shoal04) is rejected (13 kept, shoal04 queued)",
            rc != 0 and "shoal04" not in kept and todo == ["shoal04"] and len(kept) == n_cases - 1
            and gj is not None and gj["verdict"] == "FAIL" and gj["complete"] is False and scratch_kept,
            f"rc={rc} kept={len(kept)} todo={todo} verdict={gj and gj['verdict']} complete={gj and gj['complete']}",
        )

        # 22-23. duplicate case_done marker
        def mut_done_dup(d):
            with open(os.path.join(d, "cases", "shoal04.tsv"), "a") as f:
                f.write("case_done\t0\t0\n")

        test_summary(
            "negative: duplicate case_done marker (shoal04)",
            mut_done_dup,
            lambda rc, g: (rc == 1 and g["verdict"] == "FAIL" and g["complete"] is False
                           and "shoal04" in g["extra"]["cases_without_end_mark"],
                           f"rc={rc} verdict={g['verdict']} complete={g['complete']} no_end={g['extra']['cases_without_end_mark']}"),
        )
        rc, kept, todo, gj, scratch_kept, _ = run_resume_case(base, tmp, "done_dup", commit, mut_done_dup)
        record(
            "resume: duplicate case_done marker (shoal04) is rejected (13 kept, shoal04 queued)",
            rc != 0 and "shoal04" not in kept and todo == ["shoal04"] and len(kept) == n_cases - 1
            and gj is not None and gj["verdict"] == "FAIL" and gj["complete"] is False and scratch_kept,
            f"rc={rc} kept={len(kept)} todo={todo} verdict={gj and gj['verdict']} complete={gj and gj['complete']}",
        )

        # 24-25. trailing row after case_done
        def mut_done_trailing(d):
            with open(os.path.join(d, "cases", "shoal04.tsv"), "a") as f:
                f.write("prune\t0\t0\n")

        test_summary(
            "negative: trailing row after case_done (shoal04)",
            mut_done_trailing,
            lambda rc, g: (rc == 1 and g["verdict"] == "FAIL" and g["complete"] is False
                           and "shoal04" in g["extra"]["cases_without_end_mark"],
                           f"rc={rc} verdict={g['verdict']} complete={g['complete']} no_end={g['extra']['cases_without_end_mark']}"),
        )
        rc, kept, todo, gj, scratch_kept, _ = run_resume_case(base, tmp, "done_trailing", commit, mut_done_trailing)
        record(
            "resume: trailing row after case_done (shoal04) is rejected (13 kept, shoal04 queued)",
            rc != 0 and "shoal04" not in kept and todo == ["shoal04"] and len(kept) == n_cases - 1
            and gj is not None and gj["verdict"] == "FAIL" and gj["complete"] is False and scratch_kept,
            f"rc={rc} kept={len(kept)} todo={todo} verdict={gj and gj['verdict']} complete={gj and gj['complete']}",
        )

        # 26-27. aggregate steps.tsv has parity rc=1 while all 14 case TSVs look clean
        def mut_agg_parity_only(d):
            replace_text(os.path.join(d, "steps.tsv"), "parity\t0\t1\n", "parity\t1\t10\n")

        test_summary(
            "negative: aggregate steps.tsv parity rc=1 alone",
            mut_agg_parity_only,
            lambda rc, g: (rc == 1 and g["verdict"] == "FAIL"
                           and g["extra"]["steps_check"]["pass"] is False
                           and "parity" in g["extra"]["steps_check"]["failed_steps"],
                           f"rc={rc} verdict={g['verdict']} failed_steps={g['extra']['steps_check']['failed_steps']}"),
        )
        rc, kept, todo, gj, scratch_kept, out_txt = run_resume_case(base, tmp, "agg_parity_only", commit, mut_agg_parity_only)
        record(
            "resume: unresolved aggregate parity rc=1 invalidates all 14 parity cases",
            rc != 0 and len(kept) == 0 and set(todo) == set(all_cases)
            and gj is not None and gj["verdict"] == "FAIL" and gj["complete"] is False
            and scratch_kept and "parity" in out_txt,
            f"rc={rc} kept={len(kept)} todo={len(todo)} verdict={gj and gj['verdict']} complete={gj and gj['complete']}",
        )

        # 28. second --resume after unresolved parity invalidation still does not keep invalidated cases
        gdir_agg = os.path.join(tmp, "resume_agg_parity_only", commit)
        env2 = dict(os.environ)
        env2.pop("SWG_GATE_CASES", None)
        env2["SWG_GATE_ROOT"] = os.path.join(tmp, "resume_agg_parity_only")
        env2["SWG_GATE_STEPS"] = "summary"
        env2["SWG_GATE_KEEP"] = "0"
        env2["SWG_IN_GATE_SELFTEST"] = "1"
        p2 = subprocess.run(["bash", os.path.join(ROOT, "scripts", "gate_m0_oracle.sh"), "--resume"],
                            cwd=ROOT, env=env2, capture_output=True, text=True, timeout=30)
        inv2 = [l.rstrip("\n").split("\t") for l in open(os.path.join(gdir_agg, "invocations.tsv")) if l.strip()][-1]
        kept2 = inv2[2].split() if len(inv2) > 2 else []
        todo2 = inv2[3].split() if len(inv2) > 3 else []
        record(
            "resume: second --resume after unresolved parity invalidation still queues all 14 cases",
            p2.returncode != 0 and len(kept2) == 0 and set(todo2) == set(all_cases),
            f"rc={p2.returncode} kept={len(kept2)} todo={len(todo2)}",
        )

        # 29. aggregate steps.tsv has visit rc=1 while all 14 case TSVs look clean -> invalidates 5 visit cases
        def mut_agg_visit_only(d):
            replace_text(os.path.join(d, "steps.tsv"), "visit\t0\t1\n", "visit\t1\t5\n")

        rc, kept, todo, gj, scratch_kept, out_txt = run_resume_case(base, tmp, "agg_visit_only", commit, mut_agg_visit_only)
        record(
            "resume: unresolved aggregate visit rc=1 invalidates 5 visit cases (keeps 9)",
            rc != 0 and set(todo) == set(VISIT_CASES) and set(kept) == set(all_cases) - set(VISIT_CASES)
            and gj is not None and gj["verdict"] == "FAIL" and gj["complete"] is False
            and scratch_kept and "visit" in out_txt,
            f"rc={rc} kept={len(kept)} todo={sorted(todo)} verdict={gj and gj['verdict']} complete={gj and gj['complete']}",
        )

        # 30. aggregate steps.tsv has cases rc=1 while all 14 case TSVs look clean -> invalidates all 14 cases
        def mut_agg_cases_only(d):
            replace_text(os.path.join(d, "steps.tsv"), "cases\t0\t1\n", "cases\t1\t10\n")

        rc, kept, todo, gj, scratch_kept, out_txt = run_resume_case(base, tmp, "agg_cases_only", commit, mut_agg_cases_only)
        record(
            "resume: unresolved aggregate cases rc=1 invalidates all 14 cases",
            rc != 0 and len(kept) == 0 and set(todo) == set(all_cases)
            and gj is not None and gj["verdict"] == "FAIL" and gj["complete"] is False and scratch_kept,
            f"rc={rc} kept={len(kept)} todo={len(todo)} verdict={gj and gj['verdict']} complete={gj and gj['complete']}",
        )

        # 31. malformed steps.tsv row (empty duration) -> forces rebuild and invalidates all 14 cases
        def mut_malformed_steps(d):
            replace_text(os.path.join(d, "steps.tsv"), "parity\t0\t1\n", "parity\t0\t\n")

        rc, kept, todo, gj, scratch_kept, out_txt = run_resume_case(base, tmp, "malformed_steps", commit, mut_malformed_steps)
        record(
            "resume: malformed steps.tsv forces rebuild and invalidates all 14 cases",
            rc != 0 and len(kept) == 0 and set(todo) == set(all_cases) and "builds redone" in out_txt
            and gj is not None and gj["verdict"] == "FAIL" and gj["complete"] is False and scratch_kept,
            f"rc={rc} kept={len(kept)} todo={len(todo)} builds_redone={'builds redone' in out_txt}",
        )

        # 32-33. Control (--keep): omitting optional prune1/prune rows still PASSES summary and retains all 14 on --resume
        def mut_keep_no_prune(d):
            for c in all_cases:
                drop_lines_starting(os.path.join(d, "cases", f"{c}.tsv"), "prune1\t")
                drop_lines_starting(os.path.join(d, "cases", f"{c}.tsv"), "prune\t")

        test_summary(
            "control: --keep case TSVs without optional prune1/prune still PASS",
            mut_keep_no_prune,
            lambda rc, g: (rc == 0 and g["verdict"] == "PASS" and g["complete"] is True
                           and all(g["extra"]["verdict_checks"].values()),
                           f"rc={rc} verdict={g['verdict']} complete={g['complete']}"),
        )
        rc, kept, todo, _, _, _ = run_resume_case(base, tmp, "keep_no_prune", commit, mut_keep_no_prune, steps="none")
        record(
            "resume: --keep case TSVs without optional prune1/prune retain all 14 cases",
            rc == 0 and len(kept) == n_cases and len(todo) == 0,
            f"rc={rc} kept={len(kept)} todo={len(todo)}",
        )

        # 34. Filtered resume (SWG_GATE_CASES=shoal04 SWG_GATE_STEPS=summary) with unresolved aggregate parity rc=1
        # must invalidate all 14 suite cases before replacing steps.tsv so the next full --resume queues all 14 (keeps 0).
        rc1, kept1, todo1, gj1, scratch1, _ = run_resume_case(
            base, tmp, "filtered_agg_parity", commit, mut_agg_parity_only,
            steps="summary", gate_cases="shoal04",
        )
        rc2, kept2, todo2, gj2, scratch2, _ = run_resume_existing(
            os.path.join(tmp, "resume_filtered_agg_parity"), commit, steps="summary", gate_cases=None,
        )
        record(
            "resume: filtered SWG_GATE_CASES=shoal04 with aggregate parity rc=1 invalidates all 14 for next full --resume",
            rc1 != 0 and kept1 == [] and todo1 == ["shoal04"] and gj1 is not None and gj1["verdict"] == "FAIL"
            and rc2 != 0 and len(kept2) == 0 and set(todo2) == set(all_cases)
            and gj2 is not None and gj2["verdict"] == "FAIL" and gj2["complete"] is False and scratch1 and scratch2,
            f"first(rc={rc1},kept={kept1},todo={todo1}) second(rc={rc2},kept={len(kept2)},todo={len(todo2)})",
        )

        # 35. Filtered resume (SWG_GATE_CASES=shoal04 SWG_GATE_STEPS=summary) with unresolved aggregate visit rc=1
        # must invalidate all 5 visit-contributing cases before replacing steps.tsv so the next full --resume queues all 5.
        rc1, kept1, todo1, gj1, scratch1, _ = run_resume_case(
            base, tmp, "filtered_agg_visit", commit, mut_agg_visit_only,
            steps="summary", gate_cases="shoal04",
        )
        rc2, kept2, todo2, gj2, scratch2, _ = run_resume_existing(
            os.path.join(tmp, "resume_filtered_agg_visit"), commit, steps="summary", gate_cases=None,
        )
        record(
            "resume: filtered SWG_GATE_CASES=shoal04 with aggregate visit rc=1 invalidates all 5 visit cases for next full --resume",
            rc1 != 0 and kept1 == ["shoal04"] and todo1 == [] and gj1 is not None and gj1["verdict"] == "FAIL"
            and rc2 != 0 and set(todo2) == set(VISIT_CASES) and set(kept2) == set(all_cases) - set(VISIT_CASES)
            and gj2 is not None and gj2["verdict"] == "FAIL" and gj2["complete"] is False and scratch1 and scratch2,
            f"first(rc={rc1},kept={kept1},todo={todo1}) second(rc={rc2},kept={len(kept2)},todo={sorted(todo2)})",
        )

        # 36. Aggregate parity rc=1 + malformed rc=0 row in shoal04.tsv (parity\t0\t) must NOT explain aggregate parity rc=1:
        # full --resume must invalidate and queue all 14 cases (keep 0), persisting across a second full --resume.
        def mut_agg_parity_malformed_rc0(d):
            replace_text(os.path.join(d, "steps.tsv"), "parity\t0\t1\n", "parity\t1\t10\n")
            replace_text(os.path.join(d, "cases", "shoal04.tsv"), "parity\t0\t1\n", "parity\t0\t\n")

        rc1, kept1, todo1, gj1, scratch1, _ = run_resume_case(
            base, tmp, "agg_parity_malformed_rc0", commit, mut_agg_parity_malformed_rc0,
        )
        rc2, kept2, todo2, gj2, scratch2, _ = run_resume_existing(
            os.path.join(tmp, "resume_agg_parity_malformed_rc0"), commit, steps="summary", gate_cases=None,
        )
        record(
            "resume: aggregate parity rc=1 + malformed rc=0 row (parity\\t0\\t) invalidates all 14 cases",
            rc1 != 0 and len(kept1) == 0 and set(todo1) == set(all_cases)
            and gj1 is not None and gj1["verdict"] == "FAIL" and gj1["complete"] is False
            and rc2 != 0 and len(kept2) == 0 and set(todo2) == set(all_cases)
            and gj2 is not None and gj2["verdict"] == "FAIL" and gj2["complete"] is False and scratch1 and scratch2,
            f"first(rc={rc1},kept={len(kept1)},todo={len(todo1)}) second(rc={rc2},kept={len(kept2)},todo={len(todo2)})",
        )

        # 37. Aggregate parity rc=2 + well-formed shoal04.tsv parity\t1\t12 (incompatible rc) invalidates all 14 cases.
        def mut_agg_parity_incompat_rc(d):
            replace_text(os.path.join(d, "steps.tsv"), "parity\t0\t1\n", "parity\t2\t10\n")
            replace_text(os.path.join(d, "cases", "shoal04.tsv"), "parity\t0\t1\n", "parity\t1\t12\n")

        rc, kept, todo, gj, scratch_kept, _ = run_resume_case(
            base, tmp, "agg_parity_incompat_rc", commit, mut_agg_parity_incompat_rc,
        )
        record(
            "resume: aggregate parity rc=2 + shoal04 well-formed parity rc=1 (incompatible rc) invalidates all 14 cases",
            rc != 0 and len(kept) == 0 and set(todo) == set(all_cases)
            and gj is not None and gj["verdict"] == "FAIL" and gj["complete"] is False and scratch_kept,
            f"rc={rc} kept={len(kept)} todo={len(todo)} verdict={gj and gj['verdict']} complete={gj and gj['complete']}",
        )

        # 38. Positive control: aggregate parity rc=1 + well-formed shoal04.tsv parity\t1\t12 still keeps 13 and queues only shoal04.
        def mut_agg_parity_explained_valid(d):
            replace_text(os.path.join(d, "steps.tsv"), "parity\t0\t1\n", "parity\t1\t10\n")
            replace_text(os.path.join(d, "cases", "shoal04.tsv"), "parity\t0\t1\n", "parity\t1\t12\n")

        rc, kept, todo, gj, scratch_kept, _ = run_resume_case(
            base, tmp, "agg_parity_explained_valid", commit, mut_agg_parity_explained_valid,
        )
        record(
            "resume: positive control aggregate parity rc=1 + well-formed shoal04 parity\\t1\\t12 keeps 13 and queues only shoal04",
            rc != 0 and len(kept) == n_cases - 1 and "shoal04" not in kept and todo == ["shoal04"]
            and gj is not None and gj["verdict"] == "FAIL" and scratch_kept,
            f"rc={rc} kept={len(kept)} todo={todo} verdict={gj and gj['verdict']} scratch_kept={scratch_kept}",
        )

    ok = all(c["ok"] for c in checks)
    doc = {"tool": "check_gate_summary", "checks": checks, "n_checks": len(checks),
           "n_ok": sum(c["ok"] for c in checks), "verdict": "PASS" if ok else "FAIL"}
    if a.out:
        write_json(a.out, doc)
    print(f"[gate-summary selftest] {'PASS' if ok else 'FAIL'}: {doc['n_ok']}/{doc['n_checks']}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
