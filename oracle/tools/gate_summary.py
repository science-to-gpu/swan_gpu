#!/usr/bin/env python3
"""Gate summary of lane m0-oracle: reads the artifacts of scripts/gate_m0_oracle.sh and writes <gate dir>/gate.json.

  gate_summary.py <gate dir> <commit> <ISURF=0 case> ...
  gate_summary.py --check-case-tsv <gate dir> <case>
  gate_summary.py --resume-plan <gate dir> [--apply] [--out JSON] --cases <case> ...

Every criterion of the pre-registered gate (dev-record) is one entry in "criteria" with its numbers;
the verdict is PASS only if every criterion passes.  "extra" holds measurements that are not gate criteria.
A missing artifact is a FAIL of its criterion, never a skip.
"""
import argparse
import glob
import json
import os
import re
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.dirname(__file__))
import caseman  # noqa: E402

VOL = ("PRINT", "swaninit", "norm_end", "Errfile")
Q1_CASES = ("refrac", "slancur", "shoal01", "shoal02", "shoal03", "shoal04", "ring")
VISIT_CASES = ("haringvliet01", "canairy_parent", "ring", "f32harin", "shoal02")
CREADER_CASES = ("shoal01", "f32harin", "haringvliet01")
AUDIT_CASES = ("haringvliet01", "canairy_parent", "refrac")
OPTIONAL_CASE_STEPS = ("prune1", "prune")
GLOBAL_STEPS = ("build", "cases", "selftest", "gateselftest", "twinreport")
REQUIRED_STEPS = (
    "build", "cases", "selftest", "gateselftest", "twinreport",
    "fresh", "serial", "excmask", "parity", "mutant", "negatives",
    "visit", "creader", "twinruns", "twin", "canary", "audit", "conflicts", "case_done",
)
_UINT_RE = re.compile(r"^[0-9]+$")


def required_case_steps(case, q1cases=Q1_CASES):
    """Exact required sub-steps (excluding optional prune1/prune and final case_done) matching oracle/tools/gate_case.sh."""
    steps = ["fresh", "serial", "excmask", "parity"]
    if case == "refrac":
        steps.append("mutant")
    if case == "haringvliet01":
        steps.append("negatives")
    if case in VISIT_CASES:
        steps.append("visit")
    if case in CREADER_CASES:
        steps.append("creader")
    steps += ["twinruns", "twin"]
    if case in q1cases:
        steps.append("canary")
    if case in AUDIT_CASES:
        steps += ["audit", "conflicts"]
    return tuple(steps)


def contributing_cases(step, all_cases, q1cases=Q1_CASES):
    """Cases that can emit `step` into cases/<case>.tsv (and therefore into aggregated steps.tsv)."""
    if step in ("case_done", "prune1", "prune"):
        return list(all_cases)
    return [c for c in all_cases if step in required_case_steps(c, q1cases)]


def parse_steps_tsv(path):
    """Parse steps.tsv with strict 3-column non-negative integer validation (step\\trc\\tduration_s)."""
    steps = {}
    malformed = []
    if not os.path.exists(path):
        return steps, malformed, False
    with open(path) as f:
        for idx, line in enumerate(f, 1):
            if not line.strip():
                continue
            parts = line.rstrip("\r\n").split("\t")
            if len(parts) != 3:
                malformed.append(f"line_{idx}")
                continue
            name, rc_s, sec_s = parts
            if not name or name != name.strip() or not _UINT_RE.match(rc_s) or not _UINT_RE.match(sec_s):
                malformed.append(name or f"line_{idx}")
                continue
            rc_v, sec_v = int(rc_s), int(sec_s)
            if name in steps:
                prev_rc = steps[name]["rc"]
                steps[name] = {
                    "rc": rc_v if prev_rc == 0 else (prev_rc if rc_v == 0 else max(prev_rc, rc_v)),
                    "seconds": steps[name]["seconds"] + sec_v,
                }
            else:
                steps[name] = {"rc": rc_v, "seconds": sec_v}
    return steps, malformed, True


def validate_case_tsv(case, path, q1cases=Q1_CASES):
    """Authoritative validator for cases/<case>.tsv shared by gate_summary.py and scripts/gate_m0_oracle.sh --resume."""
    req = required_case_steps(case, q1cases)
    allowed = set(req) | set(OPTIONAL_CASE_STEPS) | {"case_done"}
    res = {
        "case": case,
        "exists": False,
        "ok": False,
        "complete": False,
        "seconds": 0,
        "substeps": 0,
        "pruned": False,
        "has_end_mark": False,
        "end_mark_valid": False,
        "failed_steps": [],
        "nonzero_rc_steps": {},
        "malformed_lines": [],
        "missing_required_steps": list(req),
        "duplicate_steps": [],
        "unexpected_steps": [],
        "end_mark_errors": [],
    }
    if not os.path.isfile(path):
        res["end_mark_errors"].append("missing_tsv")
        return res
    res["exists"] = True
    with open(path) as f:
        raw_lines = [l.rstrip("\r\n") for l in f if l.strip()]
    if not raw_lines:
        res["end_mark_errors"].append("empty_tsv")
        return res

    sec = 0
    substeps = 0
    pruned = False
    failed = []
    nonzero_rc_steps = {}
    malformed = []
    seen_counts = {}
    unexpected = []
    done_positions = []
    done_valid_positions = []

    for idx, line in enumerate(raw_lines, 1):
        parts = line.split("\t")
        if len(parts) != 3:
            malformed.append(f"line_{idx}")
            failed.append(f"malformed_line_{idx}")
            continue
        name, rc_s, sec_s = parts
        if name == "case_done":
            done_positions.append(idx)
        if not name or name != name.strip() or not _UINT_RE.match(rc_s) or not _UINT_RE.match(sec_s):
            malformed.append(f"line_{idx}:{name or 'empty'}")
            failed.append(name or f"malformed_line_{idx}")
            continue
        rc_v, sec_v = int(rc_s), int(sec_s)
        sec += sec_v
        seen_counts[name] = seen_counts.get(name, 0) + 1
        if name not in allowed:
            unexpected.append(name)
        if rc_v != 0:
            failed.append(name)
            nonzero_rc_steps.setdefault(name, []).append(rc_v)
        if name == "case_done":
            done_valid_positions.append((idx, rc_v))
        else:
            substeps += 1
        if name == "prune" and rc_v == 0:
            pruned = True

    end_errors = []
    n_lines = len(raw_lines)
    if len(done_positions) == 0:
        end_errors.append("missing_case_done")
    else:
        if len(done_positions) > 1:
            end_errors.append(f"duplicate_case_done_at_{done_positions}")
        if done_positions[-1] != n_lines or (len(done_positions) == 1 and done_positions[0] != n_lines):
            end_errors.append(f"case_done_not_last_line_{done_positions}_of_{n_lines}")
    if len(done_positions) == 1 and done_positions[0] == n_lines:
        if len(done_valid_positions) != 1 or done_valid_positions[0][0] != n_lines:
            end_errors.append("malformed_case_done")

    end_mark_struct_valid = (len(end_errors) == 0)
    end_mark_pass = end_mark_struct_valid and len(done_valid_positions) == 1 and done_valid_positions[0][1] == 0

    missing_req = [s for s in req if s not in seen_counts]
    dup_steps = sorted(s for s, cnt in seen_counts.items() if cnt > 1)
    unexpected = sorted(set(unexpected))

    complete = bool(end_mark_struct_valid and not missing_req and substeps > 0 and not malformed)
    ok = bool(end_mark_pass and not missing_req and not failed and not malformed
              and not dup_steps and not unexpected and substeps > 0)

    res.update({
        "ok": ok,
        "complete": complete,
        "seconds": sec,
        "substeps": substeps,
        "pruned": pruned,
        "has_end_mark": end_mark_struct_valid,
        "end_mark_valid": end_mark_pass,
        "failed_steps": failed,
        "nonzero_rc_steps": nonzero_rc_steps,
        "malformed_lines": malformed,
        "missing_required_steps": missing_req,
        "duplicate_steps": dup_steps,
        "unexpected_steps": unexpected,
        "end_mark_errors": end_errors,
    })
    return res


def _case_reject_reasons(vr):
    reasons = []
    if not vr["exists"]:
        return ["missing_tsv"]
    if vr["end_mark_errors"]:
        reasons.append("end_mark:" + ",".join(vr["end_mark_errors"]))
    if vr["missing_required_steps"]:
        reasons.append("missing_steps:" + ",".join(vr["missing_required_steps"]))
    if vr["failed_steps"]:
        reasons.append("failed_steps:" + ",".join(vr["failed_steps"]))
    if vr["malformed_lines"]:
        reasons.append("malformed:" + ",".join(vr["malformed_lines"]))
    if vr["duplicate_steps"]:
        reasons.append("duplicate_steps:" + ",".join(vr["duplicate_steps"]))
    if vr["unexpected_steps"]:
        reasons.append("unexpected_steps:" + ",".join(vr["unexpected_steps"]))
    if not reasons and not vr["ok"]:
        reasons.append("invalid_case_tsv")
    return reasons


def plan_resume(gate_dir, cases, q1cases=Q1_CASES, apply_invalidation=False):
    """Compute kept/todo cases and build reuse eligibility for --resume using the same validators as gate_summary.

    Always evaluates and applies steps.tsv invalidation across the full canonical suite (union any extra selected
    cases) before filtering the returned kept/todo queues to `cases`, so a case-filtered resume (SWG_GATE_CASES)
    can never erase unresolved aggregate failure evidence for omitted suite cases.
    """
    selected_cases = list(cases)
    eval_cases = list(caseman.cases())
    for c in selected_cases:
        if c not in eval_cases:
            eval_cases.append(c)

    case_results = {}
    rejected_cases = {}
    for c in eval_cases:
        vr = validate_case_tsv(c, os.path.join(gate_dir, "cases", f"{c}.tsv"), q1cases=q1cases)
        case_results[c] = vr
        if not vr["ok"]:
            rejected_cases[c] = _case_reject_reasons(vr)
    initially_rejected = set(rejected_cases)

    steps, steps_malformed, steps_exists = parse_steps_tsv(os.path.join(gate_dir, "steps.tsv"))
    build_steps_ok = bool(steps_exists and not steps_malformed and "build" in steps and steps["build"]["rc"] == 0)
    build_seconds = steps["build"]["seconds"] if build_steps_ok else None

    invalidated_from_steps = {}
    step_notes = []

    def invalidate(case_list, reason):
        for c in case_list:
            invalidated_from_steps.setdefault(c, []).append(reason)

    if steps_malformed:
        build_steps_ok = False
        build_seconds = None
        invalidate(eval_cases, f"malformed_steps_tsv:{','.join(steps_malformed)}")
        step_notes.append(f"malformed steps.tsv rows ({steps_malformed}): forcing rebuild and invalidating all {len(eval_cases)} case(s)")

    for sname, info in sorted(steps.items()):
        if info["rc"] == 0:
            continue
        if sname in GLOBAL_STEPS:
            if sname == "build":
                build_steps_ok = False
                build_seconds = None
                step_notes.append(f"build step failed in steps.tsv (rc={info['rc']}): forcing rebuild")
            continue
        contrib = contributing_cases(sname, eval_cases, q1cases=q1cases)
        if not contrib:
            build_steps_ok = False
            build_seconds = None
            invalidate(eval_cases, f"unresolved_steps_tsv:{sname}:rc={info['rc']}")
            step_notes.append(f"unresolved failed step '{sname}' (rc={info['rc']}) in steps.tsv: forcing rebuild and invalidating all {len(eval_cases)} case(s)")
            continue
        # Only a rejected contributing case with a well-formed 3-column row and a parsed, compatible nonzero rc
        # can explain a nonzero aggregate rc in steps.tsv (never a malformed rc=0 row).
        explained_by = [
            c for c in contrib
            if c in initially_rejected
            and info["rc"] in case_results[c]["nonzero_rc_steps"].get(sname, ())
        ]
        if not explained_by:
            invalidate(contrib, f"unresolved_steps_tsv:{sname}:rc={info['rc']}")
            step_notes.append(f"unresolved aggregate failure '{sname}' (rc={info['rc']}) in steps.tsv: invalidating {len(contrib)} case(s) ({' '.join(contrib)})")

    if steps.get("cases", {}).get("rc", 0) != 0 and not initially_rejected and not invalidated_from_steps:
        crc = steps["cases"]["rc"]
        invalidate(eval_cases, f"unresolved_steps_tsv:cases:rc={crc}")
        step_notes.append(f"unresolved aggregate failure 'cases' (rc={crc}) in steps.tsv: invalidating all {len(eval_cases)} case(s)")

    if apply_invalidation:
        for c in sorted(invalidated_from_steps):
            p = os.path.join(gate_dir, "cases", f"{c}.tsv")
            if os.path.exists(p):
                os.remove(p)

    all_rejected = initially_rejected | set(invalidated_from_steps)
    kept = [c for c in selected_cases if c not in all_rejected]
    todo = [c for c in selected_cases if c in all_rejected]
    return {
        "kept": kept,
        "todo": todo,
        "build_steps_ok": build_steps_ok,
        "build_seconds": build_seconds,
        "rejected_cases": rejected_cases,
        "invalidated_from_steps": invalidated_from_steps,
        "step_invalidation_notes": step_notes,
    }


def load(p):
    try:
        with open(p) as f:
            return json.load(f)
    except Exception:
        return None


def fingerprint(v):
    p = os.path.join(ROOT, "oracle", "build", v + ".fingerprint")
    if not os.path.exists(p):
        return None
    return dict(l.rstrip("\n").split(": ", 1) for l in open(p) if ": " in l)


def run_summary(G, commit, q1cases):
    if not q1cases:
        q1cases = list(Q1_CASES)
    cases = list(caseman.cases())
    crit, extra = {}, {}
    steps, steps_malformed, _ = parse_steps_tsv(os.path.join(G, "steps.tsv"))
    fps = {v: fingerprint(v) for v in ("serial", "inst", "mutant", "audit", "o0", "o0i", "fma", "fmai", "ref64", "inst64", "ref0", "q1one", "q1zero")}

    # 1 ---- serial suite with fingerprints
    rows, ok = {}, True
    for c in cases:
        r = load(os.path.join(G, "runs", f"{c}-serial", "run.json"))
        m = load(os.path.join(ROOT, "tests", "cases", c, "case.json"))
        good = bool(r and r["status"] == "ok" and fps["serial"] and r["exe_sha256"] == fps["serial"]["exe_sha256"]
                    and r["iterations"] == m["iterations"]
                    and all(r["outputs"].get(f, {}).get("sha256") == h for f, h in m["reference"]["outputs"].items()))
        rows[c] = {"ok": good, "status": r and r["status"], "iterations": r and r["iterations"], "wall_s": r and r["wall_s"]}
        ok &= good
    pin = caseman.pinned_exe()
    pinned = bool(fps["serial"] and pin and fps["serial"]["exe_sha256"] == pin)
    made_by = sorted({(load(os.path.join(ROOT, "tests", "cases", c, "case.json")) or {}).get("reference", {}).get("exe_sha256") for c in cases} - {None})
    xparts = [load(f) for f in sorted(glob.glob(os.path.join(G, "excmask", "*.json")))]      # one check per case
    xm = None
    if xparts and all(xparts):
        xc = {c: v for part in xparts for c, v in part["cases"].items()}
        xm = {"cases": xc, "pass": all(part.get("pass") for part in xparts) and set(xc) == set(cases)}
    crit["serial_suite"] = {"pass": bool(ok and pinned and len(rows) > 0 and xm and xm.get("pass")), "cases": len(rows), "ok": sum(v["ok"] for v in rows.values()),
                            "serial_exe_sha256": fps["serial"] and fps["serial"]["exe_sha256"],
                            "serial_compiler": fps["serial"] and fps["serial"].get("compiler"),
                            "pinned_reference_exe_sha256": pin, "serial_exe_is_the_pinned_reference": pinned,
                            "manifest_hashes_were_produced_by_exe_sha256": made_by,
                            "serial_exe_is_the_producer_of_the_manifest_hashes": bool(fps["serial"] and made_by == [fps["serial"]["exe_sha256"]]),
                            "rule": "status ok, executable = attested serial build = the pinned reference (cmake/oracle_pin.txt), "
                                    "iterations and EVERY non-volatile output hash equal the case manifest (whichever "
                                    "executable produced the manifest hashes: reported); the registered exception masks "
                                    "of block output (tests/oracle/exception_masks) equal what these runs give",
                            "exception_masks_equal_registered": bool(xm and xm.get("pass")),
                            "exception_mask_fields": xm and sum(v["fields"] for v in xm["cases"].values()),
                            "exception_fills": xm and sum(v["fills"] for v in xm["cases"].values()),
                            "per_case": rows}

    # 2 ---- parity proof
    rows, ok = {}, True
    for c in cases:
        p = load(os.path.join(G, "parity", f"{c}.json"))
        good = bool(p and p["verdict"] == "PASS" and p["modes"]["off"]["verdict"] == "PASS" and p["modes"]["on"]["verdict"] == "PASS"
                    and p["modes"]["on"]["records"] > 0 and p["modes"]["off"]["records"] == 0
                    and fps["inst"] and p["candidate"]["exe_sha256"] == fps["inst"]["exe_sha256"])
        committed = load(os.path.join(ROOT, "tests", "oracle", "parity", f"{c}.json"))
        rows[c] = {"ok": good, "records_on": p and p["modes"]["on"]["records"],
                   "bit_preserving_compared": p and p["modes"]["on"]["bit_preserving_compared"],
                   "quirks_masked": p and p["modes"]["on"].get("determinism", {}).get("quirks"),
                   "run_status_ok": bool(p and p["reference"].get("run_ok") and all(p["modes"][x].get("run_ok") for x in ("off", "on"))),
                   "branch_census": p and {k: p["modes"]["on"].get("branch_census", {}).get(k)
                                           for k in ("tasks", "early_return", "no_bin_in_sweep", "computed", "optional_phases", "ok")},
                   "committed_proof_same_executable": bool(p and committed
                                                           and committed["candidate"]["exe_sha256"] == p["candidate"]["exe_sha256"]),
                   # strict: the savepoint FILE hash of the committed proof, whatever executable (host, compiler build)
                   # wrote it.  A difference that lies only in undefined oracle values (Q1) is a determinism statement
                   # of THIS run pair, not a reproduction of the proof.
                   "savepoint_sha256": p and p["modes"]["on"].get("savepoint_sha256"),
                   "savepoint_sha256_defined": p and p["modes"]["on"].get("savepoint_sha256_defined"),
                   "undefined_values_zeroed_for_that_hash": p and p["modes"]["on"].get("undefined_values_zeroed_for_that_hash"),
                   "committed_savepoint_sha256": committed and committed["modes"]["on"].get("savepoint_sha256"),
                   # reproduced = the first savepoint run or the second one (determinism run) of this gate wrote a file
                   # with exactly the committed hash
                   "second_run_savepoint_sha256": p and p["modes"]["on"].get("determinism", {}).get("second_run_savepoint_sha256"),
                   "committed_savepoint_sha256_reproduced": bool(
                       p and committed and committed["modes"]["on"].get("savepoint_sha256") is not None
                       and committed["modes"]["on"].get("savepoint_sha256") in (
                           p["modes"]["on"].get("savepoint_sha256"),
                           p["modes"]["on"].get("determinism", {}).get("second_run_savepoint_sha256")))}
        # a committed FILE hash that is not reproduced is tolerated only where the file holds registered undefined
        # values (Q1: they differ between two runs of one executable).  The committed DEFINED hash (file hash with
        # those values zeroed) must be reproduced by every case; a committed proof without it (older version) falls
        # back to the file-hash rule.
        rows[c]["hash_difference_only_possible_in_registered_undefined_values"] = bool(
            not rows[c]["committed_savepoint_sha256_reproduced"] and rows[c]["undefined_values_zeroed_for_that_hash"])
        cdef = committed and committed["modes"]["on"].get("savepoint_sha256_defined")
        rows[c]["committed_savepoint_sha256_defined"] = cdef
        rows[c]["committed_defined_hash_reproduced"] = None if not cdef else bool(cdef == rows[c]["savepoint_sha256_defined"])
        rows[c]["committed_proof_made_on"] = committed and committed.get("host")
        hash_ok = (rows[c]["committed_defined_hash_reproduced"] if cdef else
                   bool(rows[c]["committed_savepoint_sha256_reproduced"] or rows[c]["hash_difference_only_possible_in_registered_undefined_values"]))
        good = good and rows[c]["run_status_ok"] and bool((rows[c]["branch_census"] or {}).get("ok")) and bool(hash_ok)
        rows[c]["ok"] = good
        ok &= good
    crit["parity"] = {"pass": ok and len(rows) > 0, "cases": len(rows), "ok": sum(v["ok"] for v in rows.values()),
                      "inst_exe_sha256": fps["inst"] and fps["inst"]["exe_sha256"],
                      "records_total": sum(v["records_on"] or 0 for v in rows.values()),
                      "committed_savepoint_hashes_reproduced": sum(v["committed_savepoint_sha256_reproduced"] for v in rows.values()),
                      "savepoint_hash_differs_from_committed": sorted(c for c, v in rows.items() if not v["committed_savepoint_sha256_reproduced"]),
                      "of_these_without_registered_undefined_values": sorted(
                          c for c, v in rows.items() if not v["committed_savepoint_sha256_reproduced"]
                          and not v["hash_difference_only_possible_in_registered_undefined_values"]),
                      "committed_proofs_same_executable": sum(v["committed_proof_same_executable"] for v in rows.values()),
                      "committed_defined_hashes_reproduced": sum(bool(v["committed_defined_hash_reproduced"]) for v in rows.values()),
                      "committed_proofs_with_defined_hash": sum(v["committed_defined_hash_reproduced"] is not None for v in rows.values()),
                      "point_tasks_by_branch": {k: sum((v["branch_census"] or {}).get(k) or 0 for v in rows.values())
                                                for k in ("tasks", "early_return", "no_bin_in_sweep", "computed")},
                      "rule": "PASS = outputs equal off and on, census ok, records > 0, every run status ok, branch census "
                              "consistent, and the committed proof reproduced: its defined hash (savepoint file hash with the "
                              "registered undefined oracle values Q1 zeroed) for every case; for a committed proof without a "
                              "defined hash its file hash, except for files that hold Q1 values (not byte-reproducible run to "
                              "run; there two runs of this gate must be identical outside those values). "
                              "The committed proofs may come from another executable (host / compiler build): reported",
                      "per_case": rows}

    # 3 ---- mutant
    p = load(os.path.join(G, "parity", "mutant", "refrac.json"))
    differing = sorted(f for f, v in (p or {}).get("modes", {}).get("on", {}).get("files", {}).items() if not v.get("equal", True)) if p else []
    neg = load(os.path.join(G, "parity", "mutant", "negatives.json"))
    crit["mutant_caught"] = {"pass": bool(p and p["verdict"] == "FAIL" and steps.get("mutant", {}).get("rc") == 0
                                           and neg and neg["verdict"] == "PASS"),
                             "case": "refrac", "verdict_of_parity_on_mutant": p and p["verdict"], "differing_outputs": differing,
                             "parity_negative_tests": neg and {"case": neg["case"], "checks": len(neg["checks"]),
                                                               "ok": sum(c["ok"] for c in neg["checks"])}}

    # 4 ---- visitation
    rows = {}
    for f in sorted(glob.glob(os.path.join(G, "visit", "*.json"))):
        v = load(f)
        if v:
            rows[os.path.basename(f)[:-5]] = {"verdict": v.get("verdict"), "grid": v.get("grid"), "sweeps": v.get("sweeps_checked"),
                                              "tasks": v.get("tasks_checked"), "mismatches": len(v.get("mismatches") or []),
                                              "self_mutants_killed": v.get("self_mutants_killed")}
        else:
            rows[os.path.basename(f)[:-5]] = {"verdict": None, "grid": None, "sweeps": None,
                                              "tasks": None, "mismatches": None, "self_mutants_killed": None}
    ns = sum(1 for v in rows.values() if v["grid"] == "structured" and v["verdict"] == "PASS")
    crit["visitation"] = {"pass": ns >= 2 and rows.get("f32harin", {}).get("verdict") == "PASS"
                          and all(v["verdict"] == "PASS" for v in rows.values()), "structured_cases_pass": ns, "per_case": rows}

    # 5 ---- audit conflict sets
    rows, ok = {}, True
    for c in ("haringvliet01", "canairy_parent", "refrac"):
        d = load(os.path.join(G, "audit", f"{c}.conflicts.json"))
        run = load(os.path.join(G, "runs", "audit", f"{c}-audit", "run.json"))
        ser = load(os.path.join(G, "runs", f"{c}-serial", "run.json"))
        same = bool(run and ser and run["status"] == "ok" and all(
            run["outputs"].get(f, {}).get("sha256") == v["sha256"] for f, v in ser["outputs"].items() if f not in VOL))
        vk = (d or {}).get("visit_kinds", {})
        good = bool(d and d["unclassified"] == 0 and d["entries"] > 0 and same and vk.get("inconsistent_with_kgrpnt_prediction", 1) == 0
                    and vk.get("totals", {}).get("other", 1) == 0)
        ex = (d or {}).get("sweep_edge_files") or []
        rows[c] = {"ok": good, "audit_run_outputs_equal_serial": same, "tasks": d and d["tasks"], "access_rows": d and d["access_rows"],
                   "entries": d and d["entries"], "unclassified": d and d["unclassified"],
                   "by_schedule_class": d and {k: v["entries"] for k, v in d["by_schedule_class"].items()},
                   "ac2_reads_beyond_axis_upwind": d and d["questions"]["ac2_reads_beyond_axis_upwind"],
                   "hazards": d and len(d["questions"]["hazards"]), "undefined_value_candidates": d and len(d["questions"]["undefined_value_candidates"]),
                   "visit_kinds": vk.get("totals"), "sweep_files": len(ex),
                   "exchange_versions": sorted({r.get("exchange_version") for r in ex if r.get("exchange_version")}),
                   "flow_states": sorted({n_ for r in ex for n_ in r.get("flow_states", [])}),
                   "flow_edges_with_slot1_visit_endpoint": sum((r.get("not_expressible") or {}).get("flow_edges_with_slot1_visit_endpoint", 0) for r in ex),
                   "sweeps_with_shared_state_level_violations": sum(1 for r in ex if (r.get("antidiagonal_violations_detail") or {}).get("shared_state_edges")),
                   "the_same_with_quirks_applied": sum(1 for r in ex if (r.get("antidiagonal_violations_detail_quirks_applied",
                                                                                r.get("antidiagonal_violations_detail")) or {}).get("shared_state_edges")),
                   "antidiagonal_level_violations": sum(r.get("antidiagonal_level_violations") or 0 for r in ex),
                   "war_runtime_rows_missing_in_join": sum(r.get("war_runtime_rows_missing_in_join") or 0 for r in ex)}
        if c != "refrac":
            ok &= good
    crit["audit_conflict_sets"] = {"pass": ok, "audit_exe_sha256": fps["audit"] and fps["audit"]["exe_sha256"], "per_case": rows}

    # 6 ---- swgcmp self-test
    s = load(os.path.join(G, "swgcmp_selftest.json"))
    need = ("identical", "LSB", "missing", "NaN", "transposed",
            # negative tests from the critic review of 2026-12-05 (false PASSes of the first version)
            "90 degrees off at a valid cell", "replaced by Inf", "genuine (quiet) NaN", "without a registered mask",
            "a number where the oracle has a fill", "not the registered mask", "all-zero reference against", "`skip` entry",
            "energy-mask field")
    names = [c["check"] for c in (s or {}).get("checks", [])]
    crit["swgcmp_selftest"] = {"pass": bool(s and s["verdict"] == "PASS" and s["mutants_killed"] == s["mutants"] and s["mutants"] > 0
                                             and all(any(n_ in x for x in names) for n_ in need)),
                               "checks": s and s["n_checks"], "ok": s and s["n_ok"], "mutants": s and s["mutants"],
                               "mutants_killed": s and s["mutants_killed"]}

    # 7 ---- twin report
    t = load(os.path.join(G, "twin", "twin_report.json"))
    props = [os.path.basename(p) for p in sorted(glob.glob(os.path.join(G, "twin", "*.proposed.json")))]
    committed = [os.path.basename(p) for p in sorted(glob.glob(os.path.join(ROOT, "tests", "tolerances", "*.json")))]
    with_state = sum(1 for e in (t or {}).get("cases", {}).values() for tw in e["twins"].values()
                     if tw.get("visit_identical") is not None and tw.get("AC2_first_iteration", {}).get("m0_rel") is not None)
    crit["twin_report"] = {"pass": bool(t and len(t["cases"]) == len(cases) and with_state == 3 * len(cases) and props
                                         and "twin_report.json" in committed),
                           "cases": t and len(t["cases"]), "case_twin_state_comparisons": with_state,
                           "convergence_flips": t and t["convergence_flips"], "twin_runs_failed": t and t["twin_runs_failed"],
                           "visit_order_differs": t and t["visit_order_differs"],
                           "state_identical_to_serial_pairs": t and len(t["state_identical_to_serial"]),
                           "savepoints_neutral_under_twin_flags": t and t["savepoints_neutral_under_twin_flags"],
                           "state_zero_peak_fields_differing": t and t.get("state_zero_peak_fields_differing"),
                           "proposals": t and t.get("proposals"),
                           "proposals_regenerated": props, "committed_under_tests_tolerances": committed,
                           "regenerated_proposals_equal_committed": {
                               n: (load(os.path.join(G, "twin", n)) or {}).get("observables")
                               == (load(os.path.join(ROOT, "tests", "tolerances", n)) or {}).get("observables") for n in props}}

    # ---- extra: C reader, Q1 canaries, variants
    cr_rows = {os.path.basename(f)[:-5]: (load(f) or {}).get("verdict") for f in sorted(glob.glob(os.path.join(G, "creader", "*.json")))}
    for c in CREADER_CASES:
        cr_rows.setdefault(c, None)
    extra["c_reader_check"] = {"pass": bool(cr_rows) and all(v == "PASS" for v in cr_rows.values()), "per_case": cr_rows}
    q1_rows = {}
    for c in q1cases:
        ser = load(os.path.join(G, "runs", f"{c}-serial", "run.json"))
        row = {}
        for v in ("q1one", "q1zero"):
            r = load(os.path.join(G, "runs", "canary", f"{c}-{v}", "run.json"))
            row[v] = None if not (r and ser) else sorted(f for f in ser["outputs"] if f not in VOL
                                                         and ser["outputs"][f]["sha256"] != r["outputs"].get(f, {}).get("sha256"))
        q1_rows[c] = row
    extra["q1_canaries_outputs_differing_from_serial"] = q1_rows
    extra["variant_fingerprints"] = {v: (f and f.get("exe_sha256")) for v, f in fps.items()}
    extra["steps"] = steps
    missing_req_steps = sorted(s for s in REQUIRED_STEPS if s not in steps)
    failed_req_steps = sorted(s for s, v in steps.items() if v["rc"] != 0)
    steps_ok = (not missing_req_steps) and (not failed_req_steps) and (not steps_malformed)
    extra["steps_check"] = {"pass": steps_ok, "required_steps": list(REQUIRED_STEPS),
                            "missing_required_steps": missing_req_steps, "failed_steps": failed_req_steps,
                            "malformed_rows": steps_malformed}
    per_case = {}
    no_end_mark = []
    incomplete_cases = []
    invalid_case_tsvs = []
    tsv_cases = sorted(set(cases) | {os.path.basename(f)[:-4] for f in glob.glob(os.path.join(G, "cases", "*.tsv"))})
    for c in tsv_cases:
        p = os.path.join(G, "cases", c + ".tsv")
        vr = validate_case_tsv(c, p, q1cases=q1cases)
        if not vr["exists"]:
            if c in cases:
                no_end_mark.append(c)
                incomplete_cases.append(c)
                invalid_case_tsvs.append(c)
            continue
        per_case[c] = {
            "seconds": vr["seconds"],
            "failed_steps": vr["failed_steps"],
            "pruned": vr["pruned"],
            "has_end_mark": vr["has_end_mark"],
            "end_mark_valid": vr["end_mark_valid"],
            "substeps": vr["substeps"],
            "missing_required_steps": vr["missing_required_steps"],
            "malformed_lines": vr["malformed_lines"],
            "duplicate_steps": vr["duplicate_steps"],
            "unexpected_steps": vr["unexpected_steps"],
            "end_mark_errors": vr["end_mark_errors"],
            "ok": vr["ok"],
        }
        if c in cases:
            if not vr["has_end_mark"] or vr["substeps"] == 0:
                no_end_mark.append(c)
            if not vr["complete"]:
                incomplete_cases.append(c)
            if not vr["ok"]:
                invalid_case_tsvs.append(c)
        elif not vr["ok"]:
            invalid_case_tsvs.append(c)
    extra["cases"] = per_case
    inv = []
    try:
        for l in open(os.path.join(G, "invocations.tsv")):
            t = l.rstrip("\n").split("\t")
            inv.append({"utc": t[0], "mode": t[1], "cases_kept_from_earlier_invocation": t[2].split(), "cases_run": t[3].split()})
    except Exception:
        pass
    extra["invocations"] = inv
    extra["cases_without_end_mark"] = sorted(no_end_mark)
    extra["cases_incomplete"] = sorted(incomplete_cases)
    extra["cases_with_failed_steps"] = sorted(c for c, v in per_case.items() if v["failed_steps"])
    extra["cases_with_invalid_tsv"] = sorted(invalid_case_tsvs)
    try:
        mb = [int(x) for x in open(os.path.join(G, "logs", "disk_mb.log")).read().split()]
    except Exception:
        mb = []
    extra["disk_peak_mb"] = max(mb) if mb else None
    extra["disk_samples"] = len(mb)
    # scheduling by estimated scratch: budget, estimates, what ran together, and what each case really held
    sched = load(os.path.join(G, "schedule.json")) or {}
    est = {c: caseman.scratch_mib(c) for c in cases}
    running, worst, worst_set, events = {}, 0, [], 0
    try:
        for l in open(os.path.join(G, "schedule.tsv")):
            t = l.rstrip("\n").split("\t")
            events += 1
            if t[1] == "start":
                running[t[2]] = int(t[4])
            elif t[1] == "invocation":
                running = {}
            else:
                running.pop(t[2], None)
            if sum(running.values()) > worst:
                worst, worst_set = sum(running.values()), sorted(running)
    except Exception:
        pass
    held = {}
    for c in cases:
        try:
            txt = open(os.path.join(G, "logs", f"case.{c}.log")).read()
        except Exception:
            continue
        held[c] = [float(x) for x in re.findall(r"\[gate-clean\] case \S+: removed ([0-9.]+) GB in \d+ entries .*\(kept:", txt)]
    target = sched.get("peak_target_mib")
    extra["disk_schedule"] = {"budget_estimated_mib": sched.get("budget_mib"), "peak_target_mib": target,
                              "disk_peak_mib": extra["disk_peak_mb"],
                              "disk_peak_within_target": bool(mb and target and max(mb) <= target),
                              "estimated_scratch_mib": est, "largest_estimated_sum_running_mib": worst,
                              "cases_running_then": worst_set, "schedule_events": events,
                              "scratch_removed_gb_per_prune": held,
                              "rule": "a case starts only while the estimated scratch of the running cases stays within the "
                                      "budget; the measured peak (20 s samples of the gate directory) is compared with the "
                                      "target; information, not a gate criterion"}
    imp = load(os.path.join(G, "imports.json"))
    extra["imports"] = imp
    imports_ok = bool(imp and imp.get("pass") is True and not imp.get("violations"))
    gs = load(os.path.join(G, "gate_selftest.json"))
    extra["gate_selftest"] = gs
    gate_selftest_ok = bool(gs and gs.get("verdict") == "PASS" and gs.get("checks") and all(c.get("ok") for c in gs["checks"]))
    try:
        rss = [int(x) for x in open(os.path.join(G, "logs", "rss_kb.log")).read().split()]
    except Exception:
        rss = []
    extra["rss_peak_mb_largest_process"] = max(rss) // 1024 if rss else None

    # a case without a valid final end mark or missing required sub-steps is incomplete: its artifacts prove nothing.
    # PASS requires all 7 criteria, completeness, valid case TSVs with zero failed sub-steps, C-reader pass,
    # imports pass, gate-summary/resume selftest pass, and rc=0 on every required and recorded step in steps.tsv.
    complete = (not extra["cases_without_end_mark"]) and (not extra["cases_incomplete"])
    verdict_checks = {
        "criteria_all_pass": all(c["pass"] for c in crit.values()),
        "complete": complete,
        "no_cases_without_end_mark": not extra["cases_without_end_mark"],
        "no_cases_with_failed_steps": not extra["cases_with_failed_steps"],
        "all_case_tsvs_valid": not extra["cases_with_invalid_tsv"],
        "c_reader_pass": bool(extra["c_reader_check"]["pass"]),
        "imports_pass": imports_ok,
        "steps_ok": steps_ok,
        "gate_selftest_pass": gate_selftest_ok,
    }
    extra["verdict_checks"] = verdict_checks
    verdict = all(verdict_checks.values())
    out = {"gate": "m0-oracle", "commit": commit, "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "gate_dir": G,
           "verdict": "PASS" if verdict else "FAIL", "complete": complete, "criteria": crit, "extra": extra}
    with open(os.path.join(G, "gate.json"), "w") as f:
        json.dump(out, f, indent=1)
        f.write("\n")
    for k, c in crit.items():
        brief = {x: c[x] for x in c if x not in ("per_case", "rule", "pass") and not isinstance(c[x], (dict, list))}
        print(f"[gate] {'PASS' if c['pass'] else 'FAIL'} {k} {brief}")
    print(f"[gate] extra: c_reader {extra['c_reader_check']['pass']}; imports {imports_ok}; steps_ok {steps_ok}; "
          f"gate_selftest {gate_selftest_ok}; q1 canaries differing outputs "
          f"{sum(len(v or []) for r in q1_rows.values() for v in r.values())}")
    failed_vc = sorted(k for k, v in verdict_checks.items() if not v)
    if failed_vc:
        print(f"[gate] verdict blockers: {failed_vc} (missing_steps={missing_req_steps}, failed_steps={failed_req_steps})")
    print(f"[gate] extra: peak size of the run directory {extra['disk_peak_mb']} MB ({extra['disk_samples']} samples); "
          f"target {target} MiB ({'within' if extra['disk_schedule']['disk_peak_within_target'] else 'ABOVE'}), largest estimated sum "
          f"{worst} MiB of budget {sched.get('budget_mib')} ({worst_set}); largest process {extra['rss_peak_mb_largest_process']} MB RSS; "
          f"cases with failed steps: {extra['cases_with_failed_steps']}")
    print(f"[gate] invocations: {[(i['mode'], len(i['cases_run'])) for i in extra['invocations']]}; cases without end mark: "
          f"{extra['cases_without_end_mark']}")
    print(f"[gate] m0-oracle {out['verdict']} commit {commit} -> {os.path.join(G, 'gate.json')}")
    return 0 if verdict else 1


def main():
    if len(sys.argv) >= 2 and sys.argv[1] == "--check-case-tsv":
        ap = argparse.ArgumentParser(prog="gate_summary.py --check-case-tsv")
        ap.add_argument("--check-case-tsv", action="store_true")
        ap.add_argument("gate_dir")
        ap.add_argument("case")
        ap.add_argument("--quiet", action="store_true")
        a = ap.parse_args()
        vr = validate_case_tsv(a.case, os.path.join(a.gate_dir, "cases", f"{a.case}.tsv"))
        if not vr["ok"] and not a.quiet:
            print(f"[gate-tsv] invalid case {a.case}: {_case_reject_reasons(vr)}", file=sys.stderr)
        return 0 if vr["ok"] else 1

    if len(sys.argv) >= 2 and sys.argv[1] == "--resume-plan":
        ap = argparse.ArgumentParser(prog="gate_summary.py --resume-plan")
        ap.add_argument("--resume-plan", action="store_true")
        ap.add_argument("gate_dir")
        ap.add_argument("--apply", action="store_true")
        ap.add_argument("--out", default=None)
        ap.add_argument("--cases", nargs="+", required=True)
        a = ap.parse_args()
        plan = plan_resume(a.gate_dir, a.cases, apply_invalidation=a.apply)
        txt = json.dumps(plan, indent=1) + "\n"
        if a.out:
            os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
            with open(a.out, "w") as f:
                f.write(txt)
        else:
            sys.stdout.write(txt)
        return 0

    return run_summary(sys.argv[1], sys.argv[2], sys.argv[3:])


if __name__ == "__main__":
    sys.exit(main())
