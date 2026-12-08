#!/usr/bin/env python3
"""Resume / summary tamper negatives of the lane-m1b-fixtures gate (Pass 1 finding 3).

  tamper.py --root G --commit C --dirty N --patch-clean N --disk-rc N --lane-mb N --wall S

Copies the small evidence of a finished gate (G minus runs/ and logs/) into G/tamper/<scenario>/, tampers with ONE file,
and runs on the copy (a) `gate.py --resume --plan-only` and (b) `gate_summary.py --no-tamper`.  Intended outcome:

  control               untouched copy: summary PASS, nothing to re-run (the negatives below are meaningful only then)
  delete-sbot-parity    parity/m1b_sbot.json deleted (the critic's vector)   -> FAIL "m1b_sbot [parity] parity evidence
                                                                                 missing", m1b_sbot re-runs
  surf-src-fail         parity/m1b_surf.json mode src verdict := FAIL (the critic's vector)
                                                                            -> FAIL "m1b_surf [parity] parity mode src
                                                                               verdict FAIL", m1b_surf re-runs
  census-below-minimum  census/m1b_wind_cap.json witness q2_stale_actot_read := 0, its ok flag left true
                                                                            -> FAIL "census witnesses below", re-runs
  stale-binding         done/m1b_sbot.json bound to another snapshot        -> FAIL "bound to another snapshot", re-runs
  flip-done-ok          audit/m1b_surf.json gets an unexplained entry while done/m1b_surf.json claims ok / validated
                                                                            -> FAIL "m1b_surf [audit] access audit FAIL",
                                                                               re-runs
Pass 2 finding 3 (the critic's fresh vectors; dc666ae gave summary PASS and scheduled no re-run for every one):
  src-files-map-missing parity/m1b_surf.json modes.src.files deleted     -> FAIL "mode src: per-file evidence (files map)
                                                                            missing", m1b_surf re-runs
  src-hotfile-unequal   parity/m1b_surf.json modes.src.files[swg_final.hot].equal := false (outputs_equal left true)
                                                                         -> FAIL "mode src: files marked unequal
                                                                            ['swg_final.hot']", m1b_surf re-runs
  other-case-parity     parity/m1b_sbot.json (a PASS report of another deck) copied to parity/m1b_surf.json
                                                                         -> FAIL "parity report belongs to case 'm1b_sbot'",
                                                                            m1b_surf re-runs; and the ACTUAL
                                                                            `gate.py --resume --cases m1b_surf --steps parity`
                                                                            on the copy re-runs it (1 of 1) and leaves a
                                                                            parity report of m1b_surf behind
  omitted-audit-negatives  six audit negatives removed from audit/m1b_spherical.neg.json (negatives + applicable)
                                                                         -> FAIL "audit negatives missing or survived
                                                                            (required set: missing [...]", re-runs
Pass 3 F3 (the critic's residual vectors, cr-m1b-fixtures/r3/full-summary-resume.json; ed7084c gave summary PASS 9/9 and
the live --resume scheduled 0 of 1 for every one):
  unexpected-output     parity/m1b_surf.json modes.src.files gets an unregistered output (files_compared adjusted)
                                                                         -> FAIL "mode src: files map != expected outputs
                                                                            ... unregistered ['unregistered.out']", re-runs
  missing-print         parity/m1b_surf.json modes.src.files[PRINT] deleted (files_compared adjusted)
                                                                         -> FAIL "... missing ['PRINT']", re-runs
  src-exit-97           parity/m1b_surf.json modes.src.exit_code := 97, run_ok left true
                                                                         -> FAIL "mode src: run status contradicts run_ok",
                                                                            re-runs
  unexpected-corrupt-negative  census/m1b_nl_triad_lta.corrupt.json gets an unregistered applicable, killed negative
                                                                         -> FAIL "corrupt-stream negatives missing,
                                                                            unregistered or survived", re-runs
  corrupt-applicable-dropped   dup-swmatr-nan removed from applicable_modes, its killed result kept
                                                                         -> same FAIL, re-runs
Every scenario except those with an actual resume also runs the LIVE `gate.py --resume --cases <case>` on the copy and
reads its plan line ("N of 1 cases to run"): 1 of 1 for a tampered case, 0 of 1 for the control.  The process group is
killed right after that line, before any oracle step can finish (scratch below the copy, removed with it).
Writes G/done/_tamper.json (bound to the snapshot) and removes G/tamper by exact path.  Exit 0 = every scenario as intended.
"""
import argparse, copy, json, os, re, shutil, signal, subprocess, sys, time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gate as G  # noqa: E402

PY = os.environ.get("SWG_PY", sys.executable)


def edit(path, fn):
    d = json.load(open(path))
    fn(d)
    json.dump(d, open(path, "w"), indent=1)


def scenarios():
    def surf_src(d):
        d["modes"]["src"]["verdict"] = "FAIL"

    def below(d):
        d["witnesses"]["q2_stale_actot_read"] = 0

    def stale(d):
        d["binding_sha"] = "0" * 64

    def flip_audit(d):
        d["unexplained"] = [{"location": "static __m_wcap_MOD_actot", "edge": "RAW", "reason": "tamper"}]

    def flip_done(d):
        d.update(ok=True, validated=True, reasons=[])

    def no_src_files(d):
        del d["modes"]["src"]["files"]

    def hot_unequal(d):
        d["modes"]["src"]["files"]["swg_final.hot"]["equal"] = False

    def src_map(op):
        def f(d):
            m = d["modes"]["src"]
            op(m["files"])
            m["files_compared"] = len(m["files"])
        return f

    def src_exit97(d):
        d["modes"]["src"]["exit_code"] = 97                       # run_ok stays true

    def extra_neg(d):
        d["negatives"]["unregistered-negative"] = copy.deepcopy(d["negatives"]["dup-swmatr"])
        d["applicable_modes"].append("unregistered-negative")

    def drop_app(d):
        d["applicable_modes"].remove("dup-swmatr-nan")            # its killed result stays in negatives

    def omit_neg(d):
        for k in OMITTED_AUDIT_NEGATIVES:
            d["negatives"].pop(k)
            d["applicable"].remove(k)
    return {
        "control": ([], None, None),
        "delete-sbot-parity": ([("rm", "parity/m1b_sbot.json")], "m1b_sbot", r"m1b_sbot \[parity\] parity evidence missing"),
        "surf-src-fail": ([("edit", "parity/m1b_surf.json", surf_src)], "m1b_surf", r"m1b_surf \[parity\] parity mode src verdict FAIL"),
        "census-below-minimum": ([("edit", "census/m1b_wind_cap.json", below)], "m1b_wind_cap",
                                 r"m1b_wind_cap \[census\] census witnesses below the pre-registered minimum \{'q2_stale_actot_read': 0\}"),
        "stale-binding": ([("edit", "done/m1b_sbot.json", stale)], "m1b_sbot", r"m1b_sbot \[record\] done record bound to another snapshot"),
        "flip-done-ok": ([("edit", "audit/m1b_surf.json", flip_audit), ("edit", "done/m1b_surf.json", flip_done)], "m1b_surf",
                         r"m1b_surf \[audit\] access audit FAIL"),
        "src-files-map-missing": ([("edit", "parity/m1b_surf.json", no_src_files)], "m1b_surf",
                                  r"m1b_surf \[parity\] mode src: per-file evidence \(files map\) missing"),
        "src-hotfile-unequal": ([("edit", "parity/m1b_surf.json", hot_unequal)], "m1b_surf",
                                r"m1b_surf \[parity\] mode src: files marked unequal \['swg_final\.hot'\]"),
        "other-case-parity": ([("copy", "parity/m1b_sbot.json", "parity/m1b_surf.json")], "m1b_surf",
                              r"m1b_surf \[parity\] parity report belongs to case 'm1b_sbot'"),
        "omitted-audit-negatives": ([("edit", "audit/m1b_spherical.neg.json", omit_neg)], "m1b_spherical",
                                    r"m1b_spherical \[audit\] audit negatives missing or survived \(required set: missing "
                                    + re.escape(str(sorted(OMITTED_AUDIT_NEGATIVES)))),
        "unexpected-output": ([("edit", "parity/m1b_surf.json",
                                src_map(lambda f: f.update({"unregistered.out": copy.deepcopy(f["swg_final.hot"])})))], "m1b_surf",
                              r"m1b_surf \[parity\] mode src: files map != expected outputs of this deck \(missing \[\], "
                              r"unregistered \['unregistered\.out'\]\)"),
        "missing-print": ([("edit", "parity/m1b_surf.json", src_map(lambda f: f.pop("PRINT")))], "m1b_surf",
                          r"m1b_surf \[parity\] mode src: files map != expected outputs of this deck \(missing \['PRINT'\], "
                          r"unregistered \[\]\)"),
        "src-exit-97": ([("edit", "parity/m1b_surf.json", src_exit97)], "m1b_surf",
                        r"m1b_surf \[parity\] mode src: run status contradicts run_ok \(run_ok True, status ok, exit_code 97"),
        "unexpected-corrupt-negative": ([("edit", "census/m1b_nl_triad_lta.corrupt.json", extra_neg)], "m1b_nl_triad_lta",
                                        r"m1b_nl_triad_lta \[census\] corrupt-stream negatives missing, unregistered or survived "
                                        r"\(exact sets: missing \[\], unregistered \['unregistered-negative'\]"),
        "corrupt-applicable-dropped": ([("edit", "census/m1b_nl_triad_lta.corrupt.json", drop_app)], "m1b_nl_triad_lta",
                                       r"m1b_nl_triad_lta \[census\] corrupt-stream negatives missing, unregistered or survived "
                                       r"\(exact sets: missing \[\], unregistered \[\], applicable .* / reported \[(?:(?!dup-swmatr-nan)[^\]])*\] != \["),
    }


OMITTED_AUDIT_NEGATIVES = ("action-cad-raw", "action-cad-raw-site", "q3-on-cartesian", "site-count-mismatch", "swcap-actot-raw",
                           "swcap-actot-raw-site")     # the critic's six
ACTUAL_RESUME = {"other-case-parity": ("m1b_surf", "parity")}   # scenario -> (case, steps) of a REAL resume on the copy


def live_plan(cp, case):
    """the LIVE `gate.py --resume --cases <case>` on the copy: return its plan line ("N of 1 cases to run").  The process
    group is killed right after that line (before any oracle step can finish); scratch lives below cp/runs."""
    cpu = os.environ.get("SWG_CPUS", "4").split(",")[0]
    p = subprocess.Popen([PY, os.path.join(ROOT, "tests", "m1b_fixtures", "gate.py"), "--root", cp, "--cpus", cpu, "--resume",
                          "--cases", case, "--no-negatives"], cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                         text=True, start_new_session=True)
    line = None
    for ln in p.stdout:
        if "cases to run" in ln:
            line = ln.strip()
            break
    try:
        os.killpg(p.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    p.wait()
    p.stdout.close()
    m = re.search(r"(\d+) of (\d+) cases to run", line or "")
    return {"line": line, "scheduled": (int(m.group(1)), int(m.group(2))) if m else None}


def actual_resume(cp, case, steps):
    """run the real `gate.py --resume` on the tampered copy for one case: it must re-run that case (not reuse the forged
    evidence) and leave the case's OWN report behind.  Scratch below cp/runs only; removed with the copy."""
    cpu = os.environ.get("SWG_CPUS", "4").split(",")[0]
    t0 = time.time()
    p = subprocess.run([PY, os.path.join(ROOT, "tests", "m1b_fixtures", "gate.py"), "--root", cp, "--cpus", cpu, "--resume",
                        "--cases", case, "--steps", steps, "--no-negatives"], cwd=ROOT, capture_output=True, text=True)
    pj = G.jload(os.path.join(cp, "parity", f"{case}.json")) or {}
    m = re.search(r"(\d+) of (\d+) cases to run", p.stdout)
    r = {"rc": p.returncode, "planned": m.group(0) if m else None, "report_case_after": pj.get("case"),
         "report_verdict_after": pj.get("verdict"), "wall_s": round(time.time() - t0, 1), "stdout_tail": p.stdout[-400:]}
    r["reran"] = bool(p.returncode == 0 and m and m.group(1) == "1" and pj.get("case") == case and pj.get("verdict") == "PASS")
    return r


def main():
    ap = argparse.ArgumentParser()
    for k in ("root", "commit", "dirty", "patch-clean", "disk-rc", "lane-mb", "wall"):
        ap.add_argument("--" + k, required=True)
    a = ap.parse_args()
    g = os.path.abspath(a.root)
    base = os.path.join(g, "tamper")
    if os.path.isdir(base):
        shutil.rmtree(base)
    b = G.binding()
    res = {"binding_sha": b["sha"], "scenarios": {}}
    for name, (ops, case, want) in scenarios().items():
        cp = os.path.join(base, name)
        os.makedirs(cp)
        for sub in ("done", "parity", "census", "canary", "audit"):
            shutil.copytree(os.path.join(g, sub), os.path.join(cp, sub))
        shutil.copy2(os.path.join(g, "builds.ok"), os.path.join(cp, "builds.ok"))
        for op in ops:
            if op[0] == "rm":
                os.remove(os.path.join(cp, op[1]))
            elif op[0] == "copy":
                shutil.copyfile(os.path.join(cp, op[1]), os.path.join(cp, op[2]))
            else:
                edit(os.path.join(cp, op[1]), op[2])
        pl = subprocess.run([PY, os.path.join(ROOT, "tests", "m1b_fixtures", "gate.py"), "--root", cp, "--resume", "--plan-only"],
                            cwd=ROOT, capture_output=True, text=True)
        plan = (json.loads(pl.stdout) if pl.returncode == 0 else {}).get("plan", {})
        out = os.path.join(cp, "gate.json")
        sm = subprocess.run([PY, os.path.join(ROOT, "tests", "m1b_fixtures", "gate_summary.py"), "--root", cp, "--out", out,
                             "--commit", a.commit, "--dirty", a.dirty, "--patch-clean", a.patch_clean, "--disk-rc", a.disk_rc,
                             "--lane-mb", a.lane_mb, "--wall", a.wall, "--no-tamper"], cwd=ROOT, capture_output=True, text=True)
        gj = G.jload(out) or {}
        reasons = [r for v in (gj.get("cases") or {}).values() for r in v.get("reasons", [])]
        rerun = sorted(c for c, v in plan.items() if v.get("rerun"))
        if case is None:
            ok = sm.returncode == 0 and gj.get("verdict") == "PASS" and pl.returncode == 0 and not rerun
            why = f"summary rc {sm.returncode} verdict {gj.get('verdict')} failed {gj.get('failed')} rerun {rerun}"
        else:
            hit = any(re.search(want, r) for r in reasons)
            ok = sm.returncode == 1 and gj.get("verdict") == "FAIL" and hit and pl.returncode == 0 and case in rerun
            why = f"summary rc {sm.returncode} verdict {gj.get('verdict')} intended reason found {hit} rerun {rerun}"
        act = live = None
        if name not in ACTUAL_RESUME:
            live = live_plan(cp, case or "m1b_surf")
            ok = ok and live["scheduled"] == ((1, 1) if case else (0, 1))
            why += f"; live --resume {live['line']}"
        if name in ACTUAL_RESUME:
            act = actual_resume(cp, *ACTUAL_RESUME[name])
            ok = ok and act["reran"]
            why += f"; actual --resume {act['planned']} rc {act['rc']} report case after {act['report_case_after']}"
        res["scenarios"][name] = {"tampered": [op[1] for op in ops], "case": case, "summary_rc": sm.returncode,
                                  "summary_verdict": gj.get("verdict"), "failed_criteria": gj.get("failed"),
                                  "reasons": [r for r in reasons if case is None or r.startswith(case)][:4],
                                  "resume_reruns": rerun, "live_resume_plan": live, "actual_resume": act, "as_intended": bool(ok), "why": why}
        print(f"[tamper] {name}: {'as intended' if ok else 'NOT AS INTENDED'} ({why})", flush=True)
    shutil.rmtree(base)                         # exact path G/tamper
    res["ok"] = all(s["as_intended"] for s in res["scenarios"].values())
    json.dump(res, open(os.path.join(g, "done", "_tamper.json"), "w"), indent=1)
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
