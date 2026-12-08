#!/usr/bin/env python3
"""V4-PROD GPU candidate chain (lane m1b-v4-prod-gpu; L0163 + L0210).  Library + CLI used by scripts/gate_v4_prod.sh --mode gpu.

The CPU chain of the gate (oracles .. selftest, receipts tests/v4_prod/v4_receipt.py, scorer v4_score.py) runs UNCHANGED in
`--mode gpu` (mode label cpu-selfcheck, twin fma, gpu_commands == 0 inside that chain) and is scored first (W/gate.json).  The GPU
candidate chain then lives in W/gpu/ with its own receipts (GPU_STEPS) and its own scorer (`score`):

  gpu_attest  static attestation of the hosted prod binary (DT_NEEDED libswg_host_prod.so, ldd-resolved DSO, DSO / exe SHA-256,
              fingerprint) + fail-first negative controls: the STRICT val/host/swangpu must fail the static attestation AND a
              live hosted run of it under the prod expectation must be refused by the per-run attestation (run_anchor.sh).
  gpu_runs    every hosted GPU prod run (scripts/gpu_run.sh --label m1b-v4-prod-gpu; one lock per run): the Layer-2 decks
              (pristine), forced-18 haringvliet01, the A4 nest fed by the GPU parent's NESTOUT (chain), the Layer-4a
              100-iteration forced haringvliet01 (+ its serial32 twin on the CPU).  Each run.json carries the swg_run.jsonl
              attestation; a run whose run / dispatch fp_profile != prod, backend != cuda or non_finite != 0 is refused.
  gpu_scene   the Layer-3 surrogate perturbation set + strict cold re-score of the GPU candidate (one gpu_run.sh command),
              measured together with the CPU chain's serial32 / ref64 runs (read-only symlinks).
  gpu_judge   v4_judge.py layer1 (5 anchors + chained nest), layer2 (every deck + forced-18), layer3 for variant gpu.
  gpu_batch   Layer-4b B = 1 / 64 / 65 batch-slot test through batch_tool (libswg_batch engine, cuda; strict: no prod build
              of swgbatch exists) on the m1b_surf dispatch-entry capsule; AC2 of every slot vs the serial32 hotfile word by
              word + ROI bytes of slots 0 / 63 / 64 vs the standalone B = 1 slot.
  layer4      Layer-4 verdicts (stress + batch) -> W/gpu/layer4.json.

Every number is reported unadjusted; the literal ref64 band verdicts stay literal (review m1b-v4-prod 2026-12-07 "Decisions
before GPU V4-PROD" 2.1: acceptance reference = pinned serial32 + observable-specific F1 limits; the ref64 band is a reported
precision-sensitivity view, and an FMA / prod REAL*4 run is expected to exceed a one-reference band).
"""
import argparse
import hashlib
import json
import math
import os
import re
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v4lib as L  # noqa: E402

# lane m2-evlib-migrate (D-EVLIB-MIG): type-exact predicates / strict JSON from the ONE shared standard-library validator
_CHECKOUT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _CHECKOUT not in sys.path:
    sys.path.insert(0, _CHECKOUT)
from tests.lib import swg_evidence as E  # noqa: E402

GPU_STEPS = ("gpu_attest", "gpu_runs", "gpu_scene", "gpu_judge", "gpu_batch", "layer4")
STRESS_CASE = "haringvliet01"
STRESS_ITERS = 100
BATCH_CASE = "m1b_surf"
BATCH_SIZES = (1, 64, 65)
LABEL = "m1b-v4-prod-gpu"


def _sh(cmd, timeout=120):
    try:
        p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=timeout)
        return p.returncode, p.stdout
    except (OSError, subprocess.TimeoutExpired) as e:
        return 1, str(e)


def manifest():
    return L.load_strict(os.path.join(L.HERE, "v4_manifest.json"))


# ---------------------------------------------------------------------------------------------------------- attestation
def attest_host(exe, want="prod"):
    """Static attestation that `exe` is the hosted SWAN linked against <dir>/libswg_host_<want>.so (never the strict DSO)."""
    ev = {"exe": exe, "want": want}
    if not os.path.isfile(exe):
        ev["error"] = "missing exe"
        return False, ev
    _, o = _sh(["readelf", "-d", exe])
    ev["dt_needed_swg"] = re.findall(r"Shared library: \[(libswg_host[^\]]*)\]", o)
    _, o2 = _sh(["ldd", exe])
    ev["ldd_swg"] = {m.group(1): os.path.realpath(m.group(2)) for m in re.finditer(r"^\s*(libswg_host[^ ]*) => (\S+)", o2, re.M)}
    ev["exe_sha256"] = L.sha256(exe)
    fpp = exe + ".fingerprint"
    try:
        fp = L.parse_kv_strict(fpp) if os.path.exists(fpp) else {}
    except (OSError, ValueError) as e:
        ev["error"] = f"fingerprint unparsable: {e}"[:200]
        return False, ev
    ev["fingerprint"] = {k: fp.get(k) for k in ("linked_lib", "resolved_lib", "libswg_host_sha256", "exe_sha256")}
    lib = "libswg_host_prod.so" if want == "prod" else "libswg_host.so"
    res = ev["ldd_swg"].get(lib)
    ev["resolved_dso"] = res
    ev["resolved_dso_sha256"] = L.sha256(res) if res and os.path.isfile(res) else None
    ok = (ev["dt_needed_swg"] == [lib] and list(ev["ldd_swg"]) == [lib] and res is not None and ev["resolved_dso_sha256"] is not None
          and fp.get("linked_lib") == lib and fp.get("exe_sha256") == ev["exe_sha256"]
          and fp.get("libswg_host_sha256") == ev["resolved_dso_sha256"] and os.path.realpath(fp.get("resolved_lib") or "") == res)
    return ok, ev


is_int = E.is_exact_int     # a JSON integer, never a Python bool (`True == 1`, `False == 0`): r1 (Neon Pass-1 A1)


def int_eq(x, v):
    return E.is_exact_int(x) and x == v


def ldd_swg(exe):
    """`ldd` view of the libswg_host* DSOs an executable resolves: ["<soname>=<path>", ...] (the format run_anchor.sh records)."""
    _, o = _sh(["ldd", exe])
    return [f"{m.group(1)}={m.group(2)}" for m in re.finditer(r"^\s*(libswg_host[^ ]*) => (\S+)", o, re.M)]


def nonfinite(sol):
    """Non-finite counter of one solve record: m1pos counters.non_finite (dict) or the coastal slice's coastal.counters.nonfinite;
    a solve without such a counter (e.g. the transport slice's anonymous counter list) -> None (attestation fails closed)."""
    c = sol.get("counters")
    if isinstance(c, dict) and "non_finite" in c:
        return c["non_finite"]
    cc = (sol.get("coastal") or {}).get("counters") if isinstance(sol.get("coastal"), dict) else None
    if isinstance(cc, dict) and "nonfinite" in cc:
        return cc["nonfinite"]
    return None


def read_records(d):
    """swg_run.jsonl of a run directory, every line through v4lib.loads_strict (duplicate keys, NaN / Infinity, 1e309 rejected);
    every record must be a JSON object.  Raises ValueError / OSError."""
    recs = []
    with open(os.path.join(d, "swg_run.jsonl"), "rb") as f:
        for ln in f:
            if ln.strip():
                r = L.loads_strict(ln)
                if not isinstance(r, dict):
                    raise ValueError("swg_run.jsonl record is not an object")
                recs.append(r)
    return recs


def attest_run(d, want="prod"):
    """Per-run attestation from the sealed swg_run.jsonl: exactly one run record + >= 1 dispatch, every one fp_profile == want
    on backend cuda (validation binary, gpu_admitted true, advance_status 0), every solve finite (counters.non_finite is the
    JSON integer 0), norm_end."""
    ev = {"run_record": os.path.exists(os.path.join(d, "swg_run.jsonl")), "norm_end": os.path.exists(os.path.join(d, "norm_end"))}
    try:
        recs = read_records(d) if ev["run_record"] else []
    except (ValueError, OSError) as e:
        ev["error"] = str(e)[:200]
        return False, ev
    runs = [r for r in recs if r.get("type") == "run"]
    disp = [r for r in recs if r.get("type") == "dispatch"]
    sol = [r.get("solve") if isinstance(r.get("solve"), dict) else {} for r in disp]
    ev.update(run_fp_profile=[r.get("fp_profile") for r in runs], libswg=[r.get("libswg") for r in runs],
              dispatch_fp_profile=[r.get("fp_profile") for r in disp],
              solve_fp_profile=[s.get("fp_profile") for s in sol], backends=[r.get("backend") for r in disp],
              binary=[r.get("binary") for r in disp], gpu_admitted=[r.get("gpu_admitted") for r in disp],
              advance_status=[r.get("advance_status") for r in disp],
              iterations=[s.get("iterations") for s in sol], non_finite=[nonfinite(s) for s in sol], slice=[s.get("slice") for s in sol],
              heap_news_in_loop=[s.get("heap_news_in_loop") for s in sol], r1_arena_bytes=[s.get("r1_arena_bytes") for s in sol],
              solve_seconds=[(s.get("seconds") or {}).get("solve") if isinstance(s.get("seconds"), dict) else None for s in sol],
              errors=[r.get("error") for r in disp], n_other_records=len(recs) - len(runs) - len(disp))
    ok = (ev["norm_end"] and ev["run_fp_profile"] == [want] and len(disp) >= 1 and ev["n_other_records"] == 0
          and all(x == want for x in ev["dispatch_fp_profile"]) and all(x == want for x in ev["solve_fp_profile"])
          and all(x == "cuda" for x in ev["backends"]) and all(x == "validation" for x in ev["binary"])
          and all(x is True for x in ev["gpu_admitted"]) and all(int_eq(x, 0) for x in ev["advance_status"])
          and all(is_int(x) and x >= 1 for x in ev["iterations"])
          and all(int_eq(x, 0) for x in ev["non_finite"]) and all(e is None for e in ev["errors"]))
    return ok, ev


SWG_ERR_NO_FALLBACK = -4                                                # src/abi/swg.h:42
REFUSAL_PREFIX = "no gpu-validated path and fallback=none"              # src/abi/abi.cpp:642 (gate refusal, never a device abort)


def refusal_records(recs, want="prod"):
    """True only when EVERY dispatch of the run was cleanly refused by the feature gate under SWG_FALLBACK=none: exactly one run
    record (fp_profile want) + >= 1 dispatch, every dispatch gpu_admitted false, backend fortran, fallback none, advance_status
    the JSON integer SWG_ERR_NO_FALLBACK, no solve, error = the gate refusal (a crashed / partial / abandoned device dispatch is
    never a refusal)."""
    runs = [r for r in recs if isinstance(r, dict) and r.get("type") == "run"]
    disp = [r for r in recs if isinstance(r, dict) and r.get("type") == "dispatch"]
    return (len(runs) == 1 and runs[0].get("fp_profile") == want and len(disp) >= 1 and len(runs) + len(disp) == len(recs)
            and all(r.get("gpu_admitted") is False and r.get("backend") == "fortran" and r.get("fallback") == "none"
                    and int_eq(r.get("advance_status"), SWG_ERR_NO_FALLBACK) and r.get("solve") is None
                    and isinstance(r.get("error"), str) and REFUSAL_PREFIX in r["error"] for r in disp))


GUARD_PREFIX = "device solve abandoned and fallback=none"            # src/abi/abi.cpp: a device solve not kept (fail closed)
GUARD_ARM = "an arm without an oracle fixture was taken"               # src/point/tsolve.cpp / m1pos: counted unfixtured-arm guard


def fail_closed_records(recs, want="prod"):
    """lane m1b-f1-v4-ratify: True only when EVERY dispatch of the run was ADMITTED, solved on the device and then ABANDONED by
    the counted unfixtured-arm guard under SWG_FALLBACK=none (gpu_admitted true, backend fortran, fallback none, advance_status
    SWG_ERR_NO_FALLBACK, no solve kept, error = GUARD_PREFIX + GUARD_ARM).  A crash / device abort ("device solve abandoned"
    WITHOUT the unfixtured-arm guard text), a partial run or a refusal is never a fail-closed outcome."""
    runs = [r for r in recs if isinstance(r, dict) and r.get("type") == "run"]
    disp = [r for r in recs if isinstance(r, dict) and r.get("type") == "dispatch"]
    return (len(runs) == 1 and runs[0].get("fp_profile") == want and len(disp) >= 1 and len(runs) + len(disp) == len(recs)
            and all(r.get("gpu_admitted") is True and r.get("backend") == "fortran" and r.get("fallback") == "none"
                    and int_eq(r.get("advance_status"), SWG_ERR_NO_FALLBACK) and r.get("solve") is None
                    and isinstance(r.get("error"), str) and r["error"].startswith(GUARD_PREFIX) and GUARD_ARM in r["error"]
                    for r in disp))


def _ldd_bound(ldd, prod_ev):
    """run.json hosted.ldd_swg (["soname=path"]) == exactly the attested prod DSO."""
    res = (prod_ev or {}).get("resolved_dso")
    if not (isinstance(ldd, list) and len(ldd) == 1 and isinstance(ldd[0], str) and "=" in ldd[0] and res):
        return False
    so, path = ldd[0].split("=", 1)
    return so == "libswg_host_prod.so" and os.path.realpath(path) == res


def bound_run(d, prod_ev, commit, kind="hosted"):
    """Scorer-side per-run attestation (r1, Neon Pass-1 A2): attest_run AND run.json bound to the attested prod host -- exe
    SHA-256 == the attested prod exe, hosted.ldd_swg == the attested resolved DSO, the run record's libswg build id == the gate
    commit (12 hex, never +dirty).  Returns (ok, evidence)."""
    aok, aev = attest_run(d)
    ev = {"attest_run": aok}
    try:
        rj = L.load_strict(os.path.join(d, "run.json"))
    except Exception as e:                                              # noqa: BLE001 - unreadable run.json: fails
        ev["error"] = f"run.json {e}"[:200]
        return False, ev
    ev["exe_sha256"] = rj.get("exe_sha256")
    ev["ldd_swg"] = (rj.get("hosted") or {}).get("ldd_swg") if isinstance(rj.get("hosted"), dict) else None
    ev["libswg"] = aev.get("libswg")
    ev["exe_bound"] = bool(prod_ev) and rj.get("exe_sha256") == prod_ev.get("exe_sha256")
    ev["ldd_bound"] = _ldd_bound(ev["ldd_swg"], prod_ev)
    ev["libswg_clean_commit"] = ev["libswg"] == [commit[:12]] and "+dirty" not in str(ev["libswg"])
    st_ = rj.get("status", "ok")
    ev["status"] = st_
    ok = aok and ev["exe_bound"] and ev["ldd_bound"] and ev["libswg_clean_commit"] and st_ == "ok" and int_eq(rj.get("exit_code"), 0)
    if kind == "scene":                                                 # v4_scene.py run.json: norm_end flag, no status field
        ok = aok and ev["exe_bound"] and ev["ldd_bound"] and ev["libswg_clean_commit"] and rj.get("norm_end") is True \
            and int_eq(rj.get("exit_code"), 0)
    return bool(ok), ev


def verify_not_admitted(d, prod_ev, commit):
    """A run claiming status not_admitted is accepted as a recorded NOT-ADMITTED outcome only when swg_run.jsonl (strict JSON)
    proves a clean refusal of EVERY dispatch (refusal_records) AND run.json is bound to the attested prod host (exe SHA-256,
    ldd DSO, libswg == commit).  A bare status string is never trusted (r1, Neon Pass-1 A2)."""
    ev = {}
    try:
        rj = L.load_strict(os.path.join(d, "run.json"))
        recs = read_records(d)
    except Exception as e:                                              # noqa: BLE001
        ev["error"] = str(e)[:200]
        return False, ev
    runs = [r for r in recs if r.get("type") == "run"]
    ev.update(status=rj.get("status"), refused=refusal_records(recs), libswg=[r.get("libswg") for r in runs],
              exe_bound=bool(prod_ev) and rj.get("exe_sha256") == prod_ev.get("exe_sha256"),
              ldd_bound=_ldd_bound((rj.get("hosted") or {}).get("ldd_swg") if isinstance(rj.get("hosted"), dict) else None, prod_ev),
              hot=os.path.exists(os.path.join(d, "swg_final.hot")))
    ev["libswg_clean_commit"] = ev["libswg"] == [commit[:12]]
    ok = (isinstance(ev["status"], str) and ev["status"].startswith("not_admitted") and ev["refused"] and ev["exe_bound"]
          and ev["ldd_bound"] and ev["libswg_clean_commit"] and not ev["hot"] and is_int(rj.get("exit_code")))
    return bool(ok), ev


def verify_fail_closed(d, prod_ev, commit, expect=None):
    """lane m1b-f1-v4-ratify: a rotation run recorded FAIL-CLOSED (explicit [U], never PASS) only when swg_run.jsonl (strict
    JSON) proves the unfixtured-arm guard abandoned EVERY dispatch (fail_closed_records), run.json is bound to the attested prod
    host (exe SHA-256, ldd DSO, libswg == commit), status is the run_anchor attestation failure and no hotfile was written.
    r1 (Neon Pass-1 A4): exit_code is a JSON integer != 0 (never 0 / true), and run.json is bound to the registered rotation
    run: case + deck_edit == expect (default: v4_rot.run_binding of the directory name; an unregistered name never verifies)."""
    import v4_rot as RT
    ev = {}
    try:
        rj = L.load_strict(os.path.join(d, "run.json"))
        recs = read_records(d)
        if expect is None:
            expect = RT.run_binding(os.path.basename(os.path.normpath(d)))
    except Exception as e:                                              # noqa: BLE001
        ev["error"] = str(e)[:200]
        return False, ev
    if not isinstance(rj, dict):
        return False, {"error": "run.json is not an object"}
    rc = rj.get("exit_code")
    de = rj.get("deck_edit")
    ev["exit_code"] = rc
    ev["binding"] = {"expected": list(expect) if expect else None, "case": rj.get("case"), "deck_edit": de}
    ev["bound_case_deck"] = bool(expect is not None and isinstance(rj.get("case"), str) and rj["case"] == expect[0]
                                 and isinstance(de, list) and all(isinstance(x, str) for x in de) and [x for x in de if x] == list(expect[1]))
    runs = [r for r in recs if r.get("type") == "run"]
    ev.update(status=str(rj.get("status"))[:120], fail_closed=fail_closed_records(recs), libswg=[r.get("libswg") for r in runs],
              exe_bound=bool(prod_ev) and rj.get("exe_sha256") == prod_ev.get("exe_sha256"),
              ldd_bound=_ldd_bound((rj.get("hosted") or {}).get("ldd_swg") if isinstance(rj.get("hosted"), dict) else None, prod_ev),
              hot=os.path.exists(os.path.join(d, "swg_final.hot")),
              guard=[r.get("error") for r in recs if r.get("type") == "dispatch"][:2])
    ev["libswg_clean_commit"] = ev["libswg"] == [commit[:12]]
    ok = (isinstance(rj.get("status"), str) and rj["status"].startswith("attest_fail") and ev["fail_closed"] is True
          and ev["exe_bound"] is True and ev["ldd_bound"] is True and ev["libswg_clean_commit"] is True and ev["hot"] is False
          and is_int(rc) and rc != 0 and ev["bound_case_deck"] is True)
    return bool(ok), ev


# ------------------------------------------------------------------------------------------------------------ layer 4a
def stress(gpu_dir, ser_dir, gpu_free_dir, ser_free_dir, n=STRESS_ITERS):
    """100-iteration forced stability: every iteration present on both sides, attested prod/cuda, zero non-finite, finite
    and bounded final state (Hs of the GPU 100-iteration state vs its own 18-iteration free stop and vs serial32 at 100),
    no heap allocation inside the iteration loop when the counter is linked (else [U])."""
    rows, doc = [], {"case": STRESS_CASE, "iterations_required": n}

    def row(id_, ok, **kw):
        rows.append(dict(id=id_, verdict="PASS" if ok is True else ("INCOMPLETE" if ok is None else "FAIL"), **kw))
    try:
        rg, rs = L.load_strict(os.path.join(gpu_dir, "run.json")), L.load_strict(os.path.join(ser_dir, "run.json"))
    except Exception as e:                                              # noqa: BLE001 - missing evidence = INCOMPLETE
        row("evidence", None, error=str(e)[:200])
        return dict(doc, verdict="INCOMPLETE", rows=rows)
    aok, aev = attest_run(gpu_dir)
    row("attestation_prod_cuda", aok, evidence={k: aev.get(k) for k in ("run_fp_profile", "dispatch_fp_profile", "backends", "non_finite")})
    ng, ns = len(rg.get("accuracy_log") or []), len(rs.get("accuracy_log") or [])
    # SWAN prints no accuracy line for iteration 1 (PRECOR / first sweep): an N-iteration run has N-1 history lines [M]
    its = aev.get("iterations") or []
    row("iterations_complete", ng == n - 1 and ns == n - 1 and len(its) == 1 and int_eq(its[0], n), gpu_history=ng, serial_history=ns,
        gpu_solve_iterations=aev.get("iterations"), rule="solve iterations == [100] and 99 accuracy lines on both sides")
    nf = aev.get("non_finite") or []
    row("non_finite_zero", len(nf) == 1 and int_eq(nf[0], 0), non_finite=nf)
    hn = aev.get("heap_news_in_loop") or [None]
    # null = counter not linked -> [U]; any present value must be the JSON integer 0 (a bool / float / string FAILs)
    row("late_allocations", (all(int_eq(x, 0) for x in hn) if all(x is not None for x in hn) else None), heap_news_in_loop=hn,
        r1_arena_bytes=aev.get("r1_arena_bytes"), rule="heap_news_in_loop == 0 (null = counter not linked -> [U] INCOMPLETE)")
    try:
        hg = L.hot(os.path.join(gpu_dir, "swg_final.hot"))
        hs_ = L.hot(os.path.join(ser_dir, "swg_final.hot"))
        hf = L.hot(os.path.join(gpu_free_dir, "swg_final.hot"))
        og, os_, of = L.integrate(hg)["hs"], L.integrate(hs_)["hs"], L.integrate(hf)["hs"]
        acs = [hg["ac2"] if "ac2" in hg else None]
        fin = bool(all(a is None or np.isfinite(a).all() for a in acs) and np.isfinite(og).all())
        row("final_state_finite", fin)
        d100 = float(np.abs(og - os_).max()) if og.shape == os_.shape else None
        drift = float(np.abs(og - of).max()) if og.shape == of.shape else None
        sdrift = None
        sfree = ser_free_dir
        if os.path.exists(os.path.join(sfree, "swg_final.hot")):
            sf = L.integrate(L.hot(os.path.join(sfree, "swg_final.hot")))["hs"]
            sdrift = float(np.abs(os_ - sf).max()) if os_.shape == sf.shape else None
        hmax = float(os_.max())
        # bounded: the GPU's late-trajectory drift (100 vs free stop) is within 2x the serial32 drift + 1 mm, and the GPU
        # 100-iteration Hs stays within 1 % of max Hs of serial32 at 100 (pre-registered here, before the first GPU run)
        bounded = (d100 is not None and drift is not None and sdrift is not None and drift <= 2.0 * sdrift + 1e-3
                   and d100 <= 0.01 * hmax)
        row("bounded_trajectory", bounded, max_abs_hs_gpu100_vs_serial100=d100, max_abs_hs_gpu100_vs_gpu_free=drift,
            max_abs_hs_serial100_vs_serial_free=sdrift, max_hs_serial100=hmax,
            rule="drift_gpu <= 2 drift_serial32 + 1e-3 m AND |Hs_gpu100 - Hs_s32_100| <= 0.01 max Hs_s32_100")
    except Exception as e:                                              # noqa: BLE001
        row("final_state_finite", None, error=str(e)[:200])
    acc_g, acc_s = rg.get("accuracy_log") or [], rs.get("accuracy_log") or []
    if acc_g and acc_s and len(acc_g) == len(acc_s):
        dev = max(abs(a[0] - b[0]) for a, b in zip(acc_g, acc_s))
        row("accuracy_history_parity", dev <= 1.0, max_pct_point_dev=dev, rule="per-iteration |pct_gpu - pct_s32| <= 1.0 (Layer-2 rule)")
    else:
        row("accuracy_history_parity", False if acc_g or acc_s else None, gpu=len(acc_g), serial=len(acc_s))
    vs = [r["verdict"] for r in rows]
    return dict(doc, verdict="FAIL" if "FAIL" in vs else "INCOMPLETE" if "INCOMPLETE" in vs else "PASS", rows=rows)


# ------------------------------------------------------------------------------------------------------------ layer 4b
def batch_plans(capsule_unused, bot, ref_hot, outdir):
    """B = 1 / 64 / 65 plans: G = 1 (every slot the base deck), cold init, one solve of every slot, every slot's AC2 vs the
    serial32 hotfile word by word, ROI bytes of slots 0 / 63 / 64."""
    g = [dict(g=0, bot=bot, wlev=0.0, psurf1=1.0, psurf2=0.73, cfjon=0.038, device=False)]
    plans = {}
    for b in BATCH_SIZES:
        sl = list(range(b))
        steps = [dict(op="assign", slots=sl, groups=[0] * b), dict(op="init", slots=sl, mode="cold"), dict(op="solve", slots=sl)]
        for s in sl:
            roi = os.path.join(outdir, f"roi_b{b}_s{s:02d}.f32") if s in (0, 63, 64) else None
            steps.append(dict(op="compare", slot=s, hot=ref_hot, roi=roi))
        plans[b] = dict(groups=g, steps=steps)
    return plans


def batch_score(outdir):
    """Layer-4b verdict from the three batch_tool result JSONs + ROI files."""
    rows, res = [], {}

    def row(id_, ok, **kw):
        rows.append(dict(id=id_, verdict="PASS" if ok is True else ("INCOMPLETE" if ok is None else "FAIL"), **kw))
    for b in BATCH_SIZES:
        p = os.path.join(outdir, f"result_b{b}.json")
        try:
            res[b] = L.load_strict(p)
        except Exception as e:                                          # noqa: BLE001
            row(f"b{b}_result", None, error=str(e)[:200])
    if len(res) != len(BATCH_SIZES):
        return dict(verdict="INCOMPLETE", rows=rows)
    roi = {}

    def recs_of(r):
        sv = [s for s in (r.get("steps") or []) if isinstance(s, dict) and s.get("op") == "solve"]
        rc_ = sv[0].get("receipts") if len(sv) == 1 else None
        return [x for x in rc_ if isinstance(x, dict)] if isinstance(rc_, list) and all(isinstance(x, dict) for x in rc_) else []

    def slots_exact(items, b):
        """r1 (Neon Pass-1 A3): the slot set of compares / receipts is exactly {0 .. b-1}, unique, JSON integers."""
        sl = [x.get("slot") for x in items]
        return len(sl) == b and all(is_int(x) for x in sl) and sorted(sl) == list(range(b))
    b1 = {(x.get("status"), x.get("iterations")) for x in recs_of(res.get(1, {}))}
    for b, r in res.items():
        comps = [s for s in (r.get("steps") or []) if isinstance(s, dict) and s.get("op") == "compare"]
        rec = recs_of(r)
        row(f"b{b}_backend_capacity", r.get("backend") == "cuda" and int_eq(r.get("capacity"), b) and slots_exact(comps, b)
            and slots_exact(rec, b), backend=r.get("backend"), capacity=r.get("capacity"), compares=len(comps), receipts=len(rec),
            compare_slots_exact=slots_exact(comps, b), receipt_slots_exact=slots_exact(rec, b))
        mism = [c.get("ac2_mismatch") for c in comps]
        ints = all(is_int(m) for m in mism)
        row(f"b{b}_ac2_vs_serial32", slots_exact(comps, b) and ints and all(m == 0 for m in mism)
            and all(is_int(c.get("ac2_words")) and c["ac2_words"] > 0 for c in comps),
            ac2_mismatch_per_slot=mism if b <= 1 else {"max": max(mism) if mism and ints else None,
                                                       "n_nonzero": sum(1 for m in mism if m != 0), "all_int": ints},
            ac2_words=comps[0].get("ac2_words") if comps else None)
        # SWG_BATCH_RC_CONVERGED 0 / MAXITER 1 / FAILED 2 (batch_capi.h:51): never FAILED (non-finite / unfixtured arm), and
        # every slot identical in status + iteration count to the standalone B = 1 slot (m1b_surf runs to its ITERMX = 15
        # in serial32 as well: MAXITER is the deck's own outcome, the AC2 row proves bitwise identity with serial32)
        st_ = {(x.get("status"), x.get("iterations")) for x in rec}
        row(f"b{b}_receipts", bool(rec) and slots_exact(rec, b)
            and all(is_int(x.get("status")) and x["status"] in (0, 1) and is_int(x.get("iterations")) and not x.get("why") for x in rec)
            and len(st_) == 1 and st_ == b1, status_iterations=sorted(st_, key=repr), standalone_b1=sorted(b1, key=repr),
            intgrl_underflow=sum(x["intgrl_underflow"] for x in rec if is_int(x.get("intgrl_underflow"))))
        for c in comps:
            if c.get("roi") and is_int(c.get("slot")):
                try:
                    a = np.fromfile(c["roi"], dtype="<f4")
                    roi[(b, c["slot"])] = (hashlib.sha256(a.tobytes()).hexdigest(), int((~np.isfinite(a)).sum()), a.size)
                except (OSError, TypeError, ValueError) as e:
                    roi[(b, c["slot"])] = (None, None, str(e))
    want = [(1, 0), (64, 0), (64, 63), (65, 0), (65, 63), (65, 64)]
    have = {f"b{b}_s{s}": roi.get((b, s)) for b, s in want}
    row("roi_non_finite_zero", all(v and v[1] == 0 and is_int(v[2]) and v[2] > 0 for v in have.values()), roi={k: v and {"sha256": v[0], "non_finite": v[1], "n": v[2]}
                                                                                          for k, v in have.items()})
    ref = roi.get((1, 0), (None,))[0]
    row("slot64_equals_standalone", ref is not None and all(v and v[0] == ref for v in have.values()), standalone_b1_s0=ref,
        rule="ROI bytes of B=65 slot 64 (and B=64/65 slots 0, 63) == standalone B=1 slot 0, AND every slot's AC2 == serial32 hotfile")
    vs = [r["verdict"] for r in rows]
    return dict(verdict="FAIL" if "FAIL" in vs else "INCOMPLETE" if "INCOMPLETE" in vs else "PASS", rows=rows,
                fp_profile="strict (swgbatch has no prod build; libswg_batch is the strict engine)")


# ---------------------------------------------------------------------------------------------------------- receipts
def _tree(d):
    out = {}
    for r, ds, fs in os.walk(d, followlinks=False):
        ds.sort()
        for f in sorted(fs):
            p = os.path.join(r, f)
            if os.path.isfile(p) and not os.path.islink(p):
                out[os.path.relpath(p, d)] = L.sha256(p)
    return out


STEP_DIRS = {"gpu_attest": ["attest"], "gpu_runs": ["runs"], "gpu_scene": ["scene/gpu", "scene/cold/gpu", "scene.json"],
             "gpu_judge": ["l1", "l2", "l3", "rot"], "gpu_batch": ["batch"], "layer4": ["layer4.json", "l4_stress.json", "l4_batch.json"]}


def _outputs(G, step):
    out = {}
    for rel in STEP_DIRS[step]:
        p = os.path.join(G, rel)
        if os.path.isdir(p):
            out.update({f"{rel}/{k}": v for k, v in _tree(p).items()})
        elif os.path.isfile(p):
            out[rel] = L.sha256(p)
    return out


def _gpu_code_sha():
    import v4_receipt as RC
    return RC.code_sha()


def _cfg(commit, exe):
    return {"commit": commit, "exe": exe, "exe_sha256": L.sha256(exe) if exe and os.path.isfile(exe) else None,
            "manifest_sha256": L.sha256(os.path.join(L.HERE, "v4_manifest.json"))}


def _chain(G, W, step):
    last = os.path.join(W, "receipts", "selftest.json")                 # the CPU chain's last receipt (it chains all earlier ones)
    ch = {"cpu_chain_selftest_receipt": L.sha256(last) if os.path.exists(last) else None}
    for s in GPU_STEPS[:GPU_STEPS.index(step)]:
        p = os.path.join(G, "receipts", s + ".json")
        ch[s] = L.sha256(p) if os.path.exists(p) else None
    return ch


def receipt_write(W, step, commit, exe):
    G = os.path.join(W, "gpu")
    p = os.path.join(G, "receipts", step + ".json")
    if os.path.exists(p):
        os.remove(p)
    ch = _chain(G, W, step)
    out = _outputs(G, step)
    errs = [f"earlier step without receipt {k}" for k, v in ch.items() if v is None]
    if not out:
        errs.append("no outputs")
    if errs:
        return 1, errs
    os.makedirs(os.path.dirname(p), exist_ok=True)
    L.dump({"schema": "swg-v4-gpu-receipt-1", "step": step, "config": _cfg(commit, exe), "code_sha256": _gpu_code_sha(), "chain": ch,
            "outputs_sha256": out}, p)
    return 0, []


def receipt_verify(W, step, commit, exe):
    G = os.path.join(W, "gpu")
    p = os.path.join(G, "receipts", step + ".json")
    if not os.path.exists(p):
        return False, ["no receipt"]
    try:
        r = L.load_strict(p)
    except Exception as e:                                              # noqa: BLE001
        return False, [f"unreadable receipt {e}"[:200]]
    errs = []
    for k, want in (("schema", "swg-v4-gpu-receipt-1"), ("step", step), ("config", _cfg(commit, exe)), ("code_sha256", _gpu_code_sha()),
                    ("chain", _chain(G, W, step)), ("outputs_sha256", _outputs(G, step))):
        if r.get(k) != want:
            errs.append(f"{k} differs")
    return not errs, errs


# ------------------------------------------------------------------------------------------------------------- score
def _l1_rows(d):
    rows = d.get("rows") if isinstance(d, dict) else None
    return {r["id"]: r for r in rows if isinstance(r, dict) and isinstance(r.get("id"), str)} if isinstance(rows, list) else {}


CPU_CRITERIA = ("c0_receipts", "c1_cache", "c2_layer1_controls", "c3_layer2_controls", "c4_layer3_control", "c5_mutants",
                "c6_judge_selftest", "c7_hygiene")
LAYER_VERDICTS = ("PASS", "FAIL", "INCOMPLETE", "NOT-ADMITTED")


def expected_runs(decks):
    """The exact census of GPU run directories under W/gpu/runs (gpu_chain.sh do_gpu_runs): one per Layer-2 deck (the only
    runs that may be a verified NOT-ADMITTED refusal), forced-18, the nest chained from the GPU parent, the forced-100 stress."""
    e = {f"{c}-gpu": "deck" for c in decks}
    e.update({"haringvliet01-gpu-forced": "forced18", "canairy_nest-gpuchain": "nest_chain", f"{STRESS_CASE}-gpu-forced100": "stress"})
    rot = manifest().get("rotation") or {}                              # lane m1b-f1-v4-ratify: the six rotation runs (v4_rot.py plan)
    for fam, f in (rot.get("families") or {}).items():
        for deg in f["decks"]:
            e[f"rot-{fam}{deg}-gpu"] = "rotation"
    return e


def steps_census(path):
    """gpu/steps.tsv: exactly one line per GPU step (GPU_STEPS), each `name<TAB>rc<TAB>seconds` with integer rc == 0."""
    ev = {"path": path}
    try:
        lines = [ln.rstrip("\n") for ln in open(path) if ln.strip()]
    except OSError as e:
        ev["error"] = str(e)[:200]
        return False, ev
    rows, bad = [], []
    for ln in lines:
        p = ln.split("\t")
        if len(p) == 3 and re.fullmatch(r"-?[0-9]+", p[1]) and re.fullmatch(r"[0-9]+", p[2]):
            rows.append((p[0], int(p[1])))
        else:
            bad.append(ln[:80])
    names = [r[0] for r in rows]
    ev.update(rows=rows, malformed=bad)
    ok = not bad and len(rows) == len(GPU_STEPS) and sorted(names) == sorted(GPU_STEPS) and all(rc == 0 for _, rc in rows)
    return ok, ev


def attest_doc_ok(at, exe, strict_exe):
    """g2 (r1, Neon Pass-1 A2): attest.json bound to THIS gate's binaries -- prod: ok, exe path + SHA-256 == exe, DT_NEEDED
    [libswg_host_prod.so], resolved DSO re-hashed; strict_static: the strict exe that exists (never 'missing exe'), path +
    SHA-256 == strict_exe, DT_NEEDED [libswg_host.so], refused as prod; strict_live: refused, integer rc != 0, run of the
    strict exe (SHA-256) with run fp_profile [strict] and an attest_fail status."""
    ev = {}
    if not isinstance(at, dict):
        return False, {"error": "no attest.json"}
    sha = lambda p: L.sha256(p) if p and os.path.isfile(p) else None   # noqa: E731
    pr, ss, sl = at.get("prod") or {}, at.get("strict_static") or {}, at.get("strict_live") or {}
    pe, se, le = pr.get("ev") or {}, ss.get("ev") or {}, sl.get("ev") or {}
    res = pe.get("resolved_dso")
    ev["prod"] = (pr.get("ok") is True and sha(exe) is not None and os.path.realpath(str(pe.get("exe"))) == os.path.realpath(exe)
                  and pe.get("exe_sha256") == sha(exe) and pe.get("dt_needed_swg") == ["libswg_host_prod.so"]
                  and isinstance(res, str) and sha(res) is not None and pe.get("resolved_dso_sha256") == sha(res))
    ev["strict_static"] = (ss.get("ok") is False and "error" not in se and sha(strict_exe) is not None
                           and os.path.realpath(str(se.get("exe"))) == os.path.realpath(strict_exe)
                           and se.get("exe_sha256") == sha(strict_exe) and se.get("dt_needed_swg") == ["libswg_host.so"])
    ev["strict_live"] = (sl.get("refused") is True and is_int(sl.get("rc")) and sl["rc"] != 0 and sha(strict_exe) is not None
                         and sl.get("exe_sha256") == sha(strict_exe) and le.get("run_fp_profile") == ["strict"]
                         and isinstance(sl.get("status"), str) and sl["status"].startswith("attest_fail"))
    return all(ev.values()), ev


def layer_doc_ok(d, may_be_not_admitted):
    """g4 (r1, Neon Pass-1 A3): a non-empty layer document with a registered verdict; NOT-ADMITTED only where the run is a
    verified refusal; every other verdict needs a non-empty rows list of {id: str, verdict: PASS|FAIL|INCOMPLETE}."""
    if not (isinstance(d, dict) and d and d.get("verdict") in LAYER_VERDICTS):
        return False
    if d["verdict"] == "NOT-ADMITTED":
        return may_be_not_admitted
    rows = d.get("rows")
    return (isinstance(rows, list) and len(rows) > 0
            and all(isinstance(r, dict) and isinstance(r.get("id"), str) and r.get("verdict") in LAYER_VERDICTS[:3] for r in rows))


def _host_detail_ok(cg, man):
    """r1 (Neon Pass-1 A1): the CPU chain's recorded host attestation through the ONE strict validator
    (v4_receipt.host_attestation_detail_ok: exact keys, booleans exactly true, errors [], pin binding, reference cases)."""
    import v4_receipt as RC
    if not isinstance(cg, dict):
        return False, "CPU chain gate.json is not an object"
    return RC.host_attestation_detail_ok(cg.get("host_attestation"), cg.get("host_attestation_detail"),
                                         man["reference"]["serial_exe_sha256"])


def score(W, commit, exe, strict_exe, dirty, gpu_log, wall, out, gpu_outer=None):
    man = manifest()
    G = os.path.join(W, "gpu")
    crit, incomplete, errs = {}, [], {}

    def get(rel, base=G):
        p = os.path.join(base, rel)
        if not os.path.exists(p):
            incomplete.append(f"missing {rel}")
            return None
        try:
            return L.load_strict(p)
        except Exception as e:                                          # noqa: BLE001
            errs[rel] = str(e)[:200]
            return None
    # ---- g0 receipts + gpu/steps.tsv census + CPU chain verdict
    rinv = {}
    for s in GPU_STEPS:
        ok, why = receipt_verify(W, s, commit, exe)
        if not ok:
            rinv[s] = why[:3]
    steps_ok, steps_ev = steps_census(os.path.join(G, "steps.tsv"))
    crit["g0_gpu_receipts"] = not rinv and steps_ok
    cg = get("gate.json", W)
    cc = cg.get("criteria") if isinstance(cg, dict) else None
    crit["g1_cpu_chain_pass"] = bool(isinstance(cg, dict) and cg.get("verdict") == "PASS" and int_eq(cg.get("gpu_commands"), 0)
                                     and cg.get("commit") == commit and isinstance(cc, dict) and set(cc) == set(CPU_CRITERIA)
                                     and all(cc[k] is True for k in CPU_CRITERIA)
                                     and cg.get("dirty") is False                        # r1 A1: a dirty CPU chain is no evidence
                                     and _host_detail_ok(cg, man)[0])     # r1 A1: v4_receipt.host_attestation_detail_ok (the ONE validator)
    host_att = cg.get("host_attestation") if isinstance(cg, dict) else None
    # ---- g2 attestation: prod host attested (bound to exe), strict host (bound to strict_exe) refused statically AND live
    at = get("attest/attest.json")
    g2, g2_ev = attest_doc_ok(at, exe, strict_exe)
    crit["g2_attestation"] = g2
    prod_ev = ((at or {}).get("prod") or {}).get("ev") if g2 else None
    # ---- GPU command census (one line per scripts/gpu_run.sh command, wall inside the lock; finite t1 >= t0, integer rc)
    cmds = []
    if os.path.exists(gpu_log):
        for ln in open(gpu_log):
            p = ln.rstrip("\n").split("\t")
            try:
                if len(p) != 4 or not re.fullmatch(r"-?[0-9]+", p[3]):
                    raise ValueError("fields")
                t0, t1 = float(p[1]), float(p[2])
                if not (math.isfinite(t0) and math.isfinite(t1) and t1 >= t0):
                    raise ValueError("non-finite or negative duration")
                cmds.append({"label": p[0], "t0": t0, "t1": t1, "rc": int(p[3])})
            except ValueError as e:
                errs["gpu_log"] = f"malformed ({e}) {ln.strip()[:80]!r}"
    gpu_wall = round(sum(c["t1"] - c["t0"] for c in cmds), 1)
    n_outer = sum(1 for ln in open(gpu_outer) if ln.strip()) if gpu_outer and os.path.exists(gpu_outer) else 0
    if n_outer != len(cmds) and "gpu_log" not in errs:                  # a command killed by the lock timeout has no inner line
        errs["gpu_log"] = f"{n_outer} GPU commands issued, {len(cmds)} completed inside the lock"
    budget = man["budget_s"]["sm_61"]
    within_budget = bool("gpu_log" not in errs and math.isfinite(gpu_wall) and gpu_wall <= budget)
    # ---- g3: EXACT expected-run census (runs/ + scene/{gpu,cold/gpu}); every run bound to the attested prod host, or a
    #      deck run verified NOT-ADMITTED from its swg_run.jsonl (never from a bare status string)
    decks = man["layer2"]["decks"]
    exp_runs = expected_runs(decks)
    rdir = os.path.join(G, "runs")
    present = sorted(d for d in os.listdir(rdir) if "-gpu" in d and os.path.isdir(os.path.join(rdir, d))) if os.path.isdir(rdir) else []
    att, nadm_runs, census, fc_runs = {}, set(), {}, set()
    census["runs_missing"] = sorted(set(exp_runs) - set(present))
    census["runs_unexpected"] = sorted(set(present) - set(exp_runs))
    for d in present:
        rd = os.path.join(rdir, d)
        bok, bev = bound_run(rd, prod_ev, commit) if prod_ev else (False, {"error": "no attested prod host"})
        if not bok and d in exp_runs and exp_runs[d] == "deck":
            nok, nev = verify_not_admitted(rd, prod_ev, commit) if prod_ev else (False, {})
            if nok:
                nadm_runs.add(d)
                att[d] = True
                continue
            bev["not_admitted_check"] = nev
        if not bok and d in exp_runs and exp_runs[d] == "rotation":
            fok, fev = verify_fail_closed(rd, prod_ev, commit) if prod_ev else (False, {})
            if fok:
                fc_runs.add(d)
                att[d] = True
                continue
            bev["fail_closed_check"] = fev
        att[d] = bok
        if not bok:
            census.setdefault("run_evidence", {})[d] = bev
    reg = man["layer3"]["registration"]
    scene_exp = {"gpu": sorted(list(reg["frozen_keys"]) + ["obs"])}
    try:
        import v4_scene as SC
        sdoc = L.load_strict(os.path.join(G, "scene.json"))
        req = SC.select(sdoc, "gpu")
        stored = (sdoc.get("cold_required") or {}).get("gpu")
        scene_exp["cold/gpu"] = sorted(req) if (len(req) == reg["top_k"] + 1 and stored == req) else None
    except Exception as e:                                              # noqa: BLE001 - no scene.json: cold census unknown -> fails
        census["scene_json"] = str(e)[:200]
        scene_exp["cold/gpu"] = None
    for k in ("gpu", "cold/gpu"):
        sd = os.path.join(G, "scene", k)
        have = sorted(os.listdir(sd)) if os.path.isdir(sd) else []
        census[f"scene/{k}"] = {"expected": scene_exp[k], "present": have}
        if scene_exp[k] is None or have != scene_exp[k]:
            att[f"scene/{k}:census"] = False
        for kk in have:
            bok, bev = bound_run(os.path.join(sd, kk), prod_ev, commit, kind="scene") if prod_ev else (False, {})
            att[f"scene/{k}/{kk}"] = bok
            if not bok:
                census.setdefault("run_evidence", {})[f"scene/{k}/{kk}"] = bev
    crit["g3_every_gpu_run_attested"] = bool(att) and all(att.values()) and not census["runs_missing"] and not census["runs_unexpected"]
    # ---- layer verdicts of the candidate (literal; never adjusted here)
    anchors = [a["id"] for a in man["anchors"]]
    acase = {a["id"]: a["case"] for a in man["anchors"]}
    l1 = {a: get(f"l1/{a}.gpu.json") for a in anchors}
    l1c = get("l1/A4_spherical_nest.gpuchain.json")
    l2 = {c: get(f"l2/{c}.gpu.json") for c in decks}
    l2f = get("l2/forced_haringvliet01.gpu.json")
    l3 = get("l3/gpu.json")
    l4 = get("layer4.json")
    lrot = get("rot/gpu.json")
    v = lambda d: d.get("verdict") if isinstance(d, dict) else "MISSING"  # noqa: E731
    lay = {"layer1_literal_ref64_band": {a: v(d) for a, d in l1.items()}, "layer1_nest_chain_from_gpu_parent": v(l1c),
           "layer2_vs_serial32": {c: v(d) for c, d in l2.items()}, "layer2_forced18": v(l2f), "layer3_surrogate": v(l3),
           "layer4": v(l4), "layer4_rows": isinstance(l4, dict) and {k: v(l4.get(k)) for k in ("stress", "batch")} or None,
           "layer2_rotation": v(lrot)}
    incomplete += [f"[U] {d}: FAIL-CLOSED (the device guard abandoned the solve on an unfixtured arm; no GPU evidence)" for d in sorted(fc_runs)]
    nadm = sorted({k for k, x in list(lay["layer1_literal_ref64_band"].items()) + list(lay["layer2_vs_serial32"].items()) if x == "NOT-ADMITTED"})
    incomplete += [f"[U] {k}: refused by the GPU feature gate (NOT-ADMITTED, no GPU evidence)" for k in nadm]
    # ---- g4: every L1-L4 document valid and non-empty; NOT-ADMITTED only where the deck run is a verified refusal
    docs_bad = {}
    for a, d in l1.items():
        if not layer_doc_ok(d, f"{acase[a]}-gpu" in nadm_runs):
            docs_bad[f"l1/{a}"] = v(d)
    for c, d in l2.items():
        if not layer_doc_ok(d, f"{c}-gpu" in nadm_runs):
            docs_bad[f"l2/{c}"] = v(d)
    for nm, d in (("l1/A4_spherical_nest.gpuchain", l1c), ("l2/forced_haringvliet01", l2f), ("l3/gpu", l3), ("rot/gpu", lrot)):
        if not layer_doc_ok(d, False):
            docs_bad[nm] = v(d)
    # r1 (Neon Pass-1 A1): the rotation document against the judge's contract (exact expected rows once, variant gpu, verdict
    # == combination of its rows) and the verified FAIL-CLOSED runs (never a PASS document while a rotation run has no evidence)
    import v4_rot as RT
    rot_bad = RT.doc_problems(lrot, "gpu", fail_closed=fc_runs) if lrot is not None else ["missing"]
    if rot_bad:
        docs_bad["rot/gpu"] = {"verdict": v(lrot), "problems": rot_bad[:6]}
        lay["layer2_rotation"] = "INVALID"
    if not (isinstance(l4, dict) and l4.get("verdict") in LAYER_VERDICTS[:3] and all(layer_doc_ok(l4.get(k), False) for k in ("stress", "batch"))):
        docs_bad["layer4"] = v(l4)
    crit["g4_evidence_complete"] = not docs_bad
    # rc != 0 is expected only for the fail-first negative (neg:*) and for deck runs VERIFIED as refused by the feature gate
    bad_rc = [c["label"] for c in cmds if c["rc"] != 0 and not c["label"].startswith("neg:") and c["label"] not in {f"run:{d}" for d in nadm_runs | fc_runs}]
    crit["g5_hygiene"] = (len(cmds) >= 1 and not bad_rc and dirty == "0" and "gpu_log" not in errs and within_budget)
    # ---- physics acceptance (serial32 + F1 view; literal ref64 band reported separately)
    l1_lit = all(x in ("PASS", "NOT-ADMITTED") for x in lay["layer1_literal_ref64_band"].values())
    acc = {"layer1_mask_and_serial32_rows": {}, "not_admitted": nadm,
           "layer2": all(x in ("PASS", "NOT-ADMITTED") for x in lay["layer2_vs_serial32"].values()) and lay["layer2_forced18"] == "PASS",
           "layer3": lay["layer3_surrogate"] == "PASS", "layer4": lay["layer4"] == "PASS", "layer1_literal_ref64_band": l1_lit,
           "layer2_rotation": lay["layer2_rotation"] == "PASS", "fail_closed_runs": sorted(fc_runs)}
    for a, d in l1.items():
        if isinstance(d, dict) and d:
            rr = _l1_rows(d) if d.get("verdict") != "NOT-ADMITTED" else {}
            acc["layer1_mask_and_serial32_rows"][a] = {k: rr[k]["verdict"] for k in ("zero_energy_mask", "mask_branch.serial32") if k in rr}
    crit["g6_physics_all_layers"] = bool(l1_lit and acc["layer2"] and acc["layer3"] and acc["layer4"] and acc["layer2_rotation"])
    deferred = list(man["layer2"]["deferred_U"]) + [f"layer3 scene {k}: {x}" for k, x in man["layer3"]["scenes"].items() if x.startswith("[U]")]
    deferred += ["layer4 stress: mixed retirement / warm-reset / permuted slots / G=1 vs G=B on the GPU prod batch path [U] "
                 "(swgbatch has no prod build; M1-POS full physics in the batch engine awaits m2-inverse-fullphys)",
                 man["observables"]["sweeps"]]
    incomplete += ["[U] " + x for x in deferred]
    missing = [x for x in incomplete if x.startswith("missing")]
    machinery = all(crit[k] for k in ("g0_gpu_receipts", "g1_cpu_chain_pass", "g2_attestation", "g3_every_gpu_run_attested",
                                      "g4_evidence_complete", "g5_hygiene"))
    if errs or rinv and any(w != ["no receipt"] for w in rinv.values()):
        verdict = "FAIL"
    elif missing:
        verdict = "INCOMPLETE"
    elif not machinery:
        verdict = "FAIL"
    elif not crit["g6_physics_all_layers"]:
        verdict = "FAIL"
    else:
        verdict = "INCOMPLETE"                                          # deferred [U] rows keep publication INCOMPLETE
    doc = {"gate": "v4-prod-gpu", "mode": "gpu", "commit": commit, "dirty": dirty == "1", "verdict": verdict, "host_attestation": host_att,
           "evidence_verdict": "COMPLETE" if machinery and not missing and not errs else "NOT-COMPLETE",
           "criteria": crit, "json_errors": errs, "receipts_invalid": rinv, "incomplete": incomplete,
           "gpu_commands": len(cmds), "gpu_commands_detail": cmds, "gpu_commands_unexpected_rc": bad_rc, "gpu_exec_wall_s": gpu_wall, "budget_s_sm61": budget,
           "within_budget": within_budget, "gate_wall_s": wall, "exe": exe, "exe_sha256": L.sha256(exe) if os.path.isfile(exe) else None,
           "strict_exe": strict_exe, "attestation": at, "attestation_binding": g2_ev, "run_attestation": att, "run_census": census,
           "not_admitted_runs_verified": sorted(nadm_runs), "fail_closed_runs_verified": sorted(fc_runs), "steps_census": steps_ev, "layer_docs_invalid": docs_bad, "layers": lay, "acceptance": acc, "deferred_U": deferred}
    L.dump(doc, out)
    print(f"[v4-gpu] {verdict} evidence={doc['evidence_verdict']} criteria={crit} gpu_commands={len(cmds)} gpu_wall={gpu_wall}s")
    return 0 if verdict == "PASS" else 1


# ------------------------------------------------------------------------------------------------------------ report
def _fmt(x):
    return "—" if x is None else f"{x:.3g}"


def report(W, out_md):
    """Side-by-side Layer-1 table: B = |serial32 - ref64| (band), |fma - ref64|, |GPU prod - ref64|, |GPU prod - serial32|,
    |fma - serial32| and the literal verdicts, per anchor and row (unadjusted)."""
    man = manifest()
    G = os.path.join(W, "gpu")
    lines = ["| anchor | row | B=\\|s32−r64\\| | \\|fma−r64\\| | \\|GPU−r64\\| | \\|GPU−s32\\| | \\|fma−s32\\| | GPU raw excess | GPU literal | fma literal |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    summ = []
    for a in [x["id"] for x in man["anchors"]] + ["A4_spherical_nest@chain"]:
        an = a.split("@")[0]
        gp = os.path.join(G, "l1", f"{an}.{'gpuchain' if '@' in a else 'gpu'}.json")
        fp = os.path.join(W, "l1", f"{an}.fma.json")
        if not (os.path.exists(gp) and os.path.exists(fp)):
            lines.append(f"| {a} | MISSING | | | | | | | | |")
            continue
        g, f = _l1_rows(L.load_strict(gp)), _l1_rows(L.load_strict(fp))
        nfail = {"gpu": 0, "fma": 0}
        n = 0
        for rid, r in g.items():
            fr = f.get(rid, {})
            if "band" not in r:
                lines.append(f"| {a} | {rid} | | | | {_fmt(r.get('max_abs_vs_serial32'))} | | | {r.get('verdict')} (n_mismatch {r.get('n_mismatch', r.get('n'))}) | {fr.get('verdict')} |")
                continue
            n += 1
            nfail["gpu"] += r.get("literal_band_verdict", r.get("verdict")) == "FAIL"
            nfail["fma"] += fr.get("literal_band_verdict", fr.get("verdict")) == "FAIL"
            lines.append(f"| {a} | {rid} | {_fmt(r.get('band'))} | {_fmt(fr.get('max_abs_vs_ref64'))} | {_fmt(r.get('max_abs_vs_ref64'))} | "
                         f"{_fmt(r.get('max_abs_vs_serial32'))} | {_fmt(fr.get('max_abs_vs_serial32'))} | {_fmt(r.get('raw_excess_over_band', r.get('excess_over_band')))} | "
                         f"{r.get('literal_band_verdict', r.get('verdict'))} | {fr.get('literal_band_verdict', fr.get('verdict'))} |")
        summ.append(f"| {a} | {n} | {nfail['gpu']} | {nfail['fma']} |")
    md = ("### Layer-1 summary (literal ref64 band rows failed)\n\n| anchor | band rows | GPU prod FAIL | fma twin FAIL |\n|---|---|---|---|\n"
          + "\n".join(summ) + "\n\n### Layer-1 full table (unadjusted, max over stratum)\n\n" + "\n".join(lines) + "\n")
    open(out_md, "w").write(md)
    print(f"[v4-gpu] report {out_md}")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("attest-host")
    p.add_argument("--exe", required=True)
    p.add_argument("--want", default="prod")
    p = sp.add_parser("attest-run")
    p.add_argument("--run", required=True)
    p.add_argument("--want", default="prod")
    p = sp.add_parser("attest-step")
    p.add_argument("--exe", required=True)
    p.add_argument("--strict-exe", required=True)
    p.add_argument("--live-run", required=True)
    p.add_argument("--live-rc", type=int, required=True)
    p.add_argument("--out", required=True)
    p = sp.add_parser("stress")
    p.add_argument("--gpu", required=True)
    p.add_argument("--serial", required=True)
    p.add_argument("--gpu-free", required=True)
    p.add_argument("--serial-free", required=True)
    p.add_argument("--out", required=True)
    p = sp.add_parser("batch-plans")
    p.add_argument("--bot", required=True)
    p.add_argument("--hot", required=True)
    p.add_argument("--outdir", required=True)
    p = sp.add_parser("batch-score")
    p.add_argument("--outdir", required=True)
    p.add_argument("--out", required=True)
    p = sp.add_parser("layer4")
    p.add_argument("--stress", required=True)
    p.add_argument("--batch", required=True)
    p.add_argument("--out", required=True)
    for n in ("receipt-write", "receipt-verify"):
        p = sp.add_parser(n)
        p.add_argument("--work", required=True)
        p.add_argument("--step", required=True, choices=GPU_STEPS)
        p.add_argument("--commit", required=True)
        p.add_argument("--exe", required=True)
    p = sp.add_parser("score")
    p.add_argument("--work", required=True)
    p.add_argument("--commit", required=True)
    p.add_argument("--exe", required=True)
    p.add_argument("--strict-exe", required=True)
    p.add_argument("--dirty", required=True)
    p.add_argument("--gpu-log", required=True)
    p.add_argument("--gpu-outer", required=True)
    p.add_argument("--wall", type=int, default=0)
    p.add_argument("--out", required=True)
    p = sp.add_parser("not-admitted")
    p.add_argument("--run", required=True)
    p.add_argument("--out", required=True)
    p = sp.add_parser("verify-not-admitted")
    p.add_argument("--run", required=True)
    p.add_argument("--attest", required=True)
    p.add_argument("--commit", required=True)
    p = sp.add_parser("verify-fail-closed")
    p.add_argument("--run", required=True)
    p.add_argument("--attest", required=True)
    p.add_argument("--commit", required=True)
    p = sp.add_parser("report")
    p.add_argument("--work", required=True)
    p.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "attest-host":
        ok, ev = attest_host(a.exe, a.want)
        print(json.dumps({"ok": ok, "ev": ev}, indent=1, allow_nan=False))
        return 0 if ok else 1
    if a.cmd == "attest-run":
        ok, ev = attest_run(a.run, a.want)
        print(json.dumps({"ok": ok, "ev": ev}, indent=1, allow_nan=False))
        return 0 if ok else 1
    if a.cmd == "attest-step":
        pok, pev = attest_host(a.exe, "prod")
        sok, sev = attest_host(a.strict_exe, "prod")                    # fail-first: the strict host must NOT pass as prod
        lok, lev = attest_run(a.live_run, "prod") if os.path.isdir(a.live_run) else (False, {"error": "no live run"})
        try:
            lrj = L.load_strict(os.path.join(a.live_run, "run.json"))
        except Exception:                                               # noqa: BLE001
            lrj = {}
        lrj = lrj if isinstance(lrj, dict) else {}                      # r1 sweep: untrusted JSON of another shape -> not refused
        refused = (a.live_rc != 0 and not lok and str(lrj.get("status", "")).startswith("attest_fail")
                   and lev.get("run_fp_profile") == ["strict"])
        doc = {"prod": {"ok": pok, "ev": pev}, "strict_static": {"ok": sok, "ev": sev},
               "strict_live": {"refused": refused, "rc": a.live_rc, "status": lrj.get("status"), "exe_sha256": lrj.get("exe_sha256"),
                               "ev": lev}}
        bok, bev = attest_doc_ok(doc, a.exe, a.strict_exe)
        doc["binding"] = bev
        L.dump(doc, a.out)
        print(f"[v4-gpu] attest prod={pok} strict_static={sok} strict_live_refused={refused} binding={bev}")
        return 0 if (pok and not sok and refused and bok) else 1
    if a.cmd == "verify-not-admitted":
        try:
            at = L.load_strict(a.attest)
            pev = (at.get("prod") or {}).get("ev") if (at.get("prod") or {}).get("ok") is True else None
        except Exception:                                               # noqa: BLE001
            pev = None
        ok, ev = verify_not_admitted(a.run, pev, a.commit) if pev else (False, {"error": "no attested prod host"})
        print(f"[v4-gpu] not-admitted {a.run}: {'VERIFIED' if ok else 'NOT VERIFIED'} {json.dumps(ev, allow_nan=False)[:300]}")
        return 0 if ok else 1
    if a.cmd == "verify-fail-closed":
        try:
            at = L.load_strict(a.attest)
            pev = (at.get("prod") or {}).get("ev") if (at.get("prod") or {}).get("ok") is True else None
        except Exception:                                               # noqa: BLE001
            pev = None
        ok, ev = verify_fail_closed(a.run, pev, a.commit) if pev else (False, {"error": "no attested prod host"})
        print(f"[v4-gpu] fail-closed {a.run}: {'VERIFIED' if ok else 'NOT VERIFIED'} {json.dumps(ev, allow_nan=False)[:300]}")
        return 0 if ok else 1
    if a.cmd == "stress":
        d = stress(a.gpu, a.serial, a.gpu_free, a.serial_free)
        L.dump(d, a.out)
        print(f"[v4-gpu] stress {d['verdict']}")
        return 0
    if a.cmd == "batch-plans":
        os.makedirs(a.outdir, exist_ok=True)
        for b, pl in batch_plans(None, a.bot, a.hot, a.outdir).items():
            L.dump(pl, os.path.join(a.outdir, f"plan_b{b}.json"))
        return 0
    if a.cmd == "batch-score":
        d = batch_score(a.outdir)
        L.dump(d, a.out)
        print(f"[v4-gpu] batch {d['verdict']}")
        return 0
    if a.cmd == "layer4":
        s, b = L.load_strict(a.stress), L.load_strict(a.batch)
        vs = (s["verdict"], b["verdict"])
        L.dump({"verdict": "FAIL" if "FAIL" in vs else "INCOMPLETE" if "INCOMPLETE" in vs else "PASS", "stress": s, "batch": b}, a.out)
        return 0
    if a.cmd == "receipt-write":
        rc, e = receipt_write(a.work, a.step, a.commit, a.exe)
        print(f"[v4-gpu] receipt {a.step}: {'written' if rc == 0 else 'NOT written'} {e[:3]}")
        return rc
    if a.cmd == "receipt-verify":
        ok, e = receipt_verify(a.work, a.step, a.commit, a.exe)
        print(f"[v4-gpu] receipt {a.step}: {'valid' if ok else 'INVALID'} {e[:3]}")
        return 0 if ok else 1
    if a.cmd == "score":
        return score(a.work, a.commit, a.exe, a.strict_exe, a.dirty, a.gpu_log, a.wall, a.out, a.gpu_outer)
    if a.cmd == "not-admitted":
        rj = L.load_strict(os.path.join(a.run, "run.json"))
        L.dump({"verdict": "NOT-ADMITTED", "case": rj.get("case"), "status": rj.get("status"),
                "blockers": (rj.get("hosted") or {}).get("blockers"), "rule": "refused by the feature gate under SWG_FALLBACK=none: "
                "no GPU evidence, scored as an explicit [U] row (never PASS, never hidden)"}, a.out)
        return 0
    if a.cmd == "report":
        return report(a.work, a.out)
    return 2


import numpy as np  # noqa: E402  (after the CLI definitions: v4lib already imports numpy)

if __name__ == "__main__":
    sys.exit(main())
