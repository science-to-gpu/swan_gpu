#!/usr/bin/env python3
"""Lane m1b-admit-promote checks: Sol #4 verified ADDDIS admission + first strict gpu-validated promotion (22 rows).

Run by scripts/gate_m1b_admit_promote.sh from a clean detached checkout (cuda + cpu builds). Each step writes its checks
atomically to <work>/checks.<step>.jsonl (strict JSON records name / ok / ev; a retry REPLACES the file) and a sha-bound
<step>.done only when every check passed. Steps (--step NAME):
  admit_unit     build/cuda/m1pos_admit (strict), m1pos_admit_prod (prod), build/cpu-asan/m1pos_admit: rc 0, the 9 §3.4
                 arms refused, the 18 Sol #4 ladds_arms refused, the 34 gate probes (row status per profile, cpu-only rows
                 and blockers refused), the C ABI refusal of the synthetic spec (prod: row gate; strict: slice predicate).
  features       tests/m1a/check_features.py on the checkout: rows == kRows, 22 gpu-validated, validated_scope strict,
                 prod cap block present (effective prod table: 22 gpu-implemented).
  ptx            cuobjdump -lptx of every shipped release artifact (libswg_host.so, libswg_host_prod.so, swg-serve,
                 swg-serve_prod): rc 0, stdout and stderr split, 0 lines '^PTX file' on stdout.
  prod_host      the RELEASE prod host: host/build_host.sh --lib swg_host_prod -> <work>/build/prod/host/swangpu (DT_NEEDED
                 libswg_host_prod.so).
  deck_<name>    per deck (DECKS): pristine serial SWAN 41.51 (pinned) once, then the RELEASE strict host
                 build/cuda/host/swangpu WITHOUT SWG_ADMIT on the GPU (scripts/gpu_run.sh), optionally the release prod
                 host with SWG_ADMIT=implemented (must refuse) and the release strict host of the cpu build (backend cpu):
                 every output file byte-identical to serial (tests/core/gate_m0_core.py compare rule incl. the PRINT rule;
                 every deck writes an UNFORMATTED hotfile, the LADDS=1 decks binary MAT ADDDIS quantities), the run record
                 witnesses backend / admission / binary / fp_profile / every gate row status, and the dispatch-entry capsule
                 is judged by m1pos_admit --capsule (strict and prod): term set, LADDS, KSPHER, M1-POS verdict, row gate.
  serve          release swg-serve (strict; no SWG_ADMIT and with it) admits haringvliet01 / canairy_parent / canairy_nest
                 at gpu-validated and solves haringvliet01 on cuda; release swg-serve_prod refuses all three even with
                 SWG_ADMIT=implemented; swg-serve_val admits at gpu-validated without the opt-in, gpu-implemented with it.
Other modes (every one fails closed with a non-zero exit):
  --score         gate verdict: strict steps.jsonl + <step>.step_ok binding, per-step check files, EXACT census of check
                  names; writes <out>/gate.json atomically (allow_nan=False). The caller deletes a stale gate.json first.
  --verify-gate   strict re-read of gate.json: sha == --sha, dirty is False, pass is True, every check ok is True.
  --step-ok-valid NAME   resume predicate (== the scorer's): steps.jsonl last record rc == 0 (int) + <NAME>.step_ok binds.
  --selftest      CPU-only negative probes of every judge and of the scorer (stale gate.json, bool-as-int, duplicate
                  keys, NaN / 1e309, prod leak, unfixtured-arm admission, PTX counting, check_features tampering).
Usage: test_admit_promote.py --root R --work W --serial S --sha SHA --step <name>
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

LANE = "m1b-admit-promote"
PRESET = "cuda"
ENV_SCRUB = ("SWG_ADMIT", "SWG_BACKEND", "SWG_FALLBACK", "SWG_CAPSULE", "SWG_CAPSULE_MAX", "SWG_M1POS_EXECUTOR",
             "SWG_M1POS_MAPPING", "SWG_M1POS_COUNTERS_FAULT", "SWG_TEST_SEAM", "SWG_M1A_MUTANT", "SWG_M1A_ORDER",
             "SWG_M1A_FAIL_ITER", "SWG_BRIDGE_AUDIT", "SWG_STATE_CRC", "SWG_RUN_RECORD")
FULL = "SBOT+SURF+WIND+QUAD+DCTA"     # Cartesian registered set (ds_har / ds_fix / ds_mart / surfspot)
SPH = "SBOT+SURF+WIND+DCTA"           # spherical BSBT registered set (ds_nest; canairy decks at LADDS=0)


def _edit(insert_before_compute=(), replace=(), drop=()):
    return {"insert": list(insert_before_compute), "replace": list(replace), "drop": list(drop)}


# name -> spec. src: ("case", case) | ("m2fp", gate_m2fp case) | ("variant", base case, edit).
# expect: "cuda" = admitted by the strict release host and solved on the device; "fortran" = refused (reason substring).
# rows: row-gate verdict at the release level in a strict build; m1pos: m1pos_admissible verdict of the capsule
# (None = not judged); terms / ladds / kspher: capsule values that must hold; prod / cpu: extra release-host runs.
DECKS = {
    "refrac": dict(src=("case", "refrac"), expect="cuda", rows="admit", m1pos="refuse", m1reason="use transport slice",
                   prod=True, cpu=True),
    "m1a_nonstat2": dict(src=("case", "m1a_nonstat2"), expect="cuda", rows="admit", m1pos="refuse", m1reason="nonstationary",
                         cpu=True),
    "m1b_sbot": dict(src=("case", "m1b_sbot"), expect="cuda", rows="admit", m1pos="admit", terms="SBOT", ladds=1),
    "m1b_surf": dict(src=("case", "m1b_surf"), expect="cuda", rows="admit", m1pos="admit", terms="SBOT+SURF+QUAD", ladds=1,
                     prod=True, cpu=True),
    "m1b_wind_cap": dict(src=("case", "m1b_wind_cap"), expect="cuda", rows="admit", m1pos="admit", terms="WIND", ladds=1),
    "m1b_wcap_calm": dict(src=("case", "m1b_wcap_calm"), expect="cuda", rows="admit", m1pos="admit", terms="WIND"),
    "m1b_nl_triad_lta": dict(src=("case", "m1b_nl_triad_lta"), expect="cuda", rows="admit", m1pos="admit",
                             terms="SURF+QUAD+LTA", ladds=1),
    "m1b_nl_triad": dict(src=("case", "m1b_nl_triad"), expect="cuda", rows="admit", m1pos="admit", terms="SURF+QUAD+DCTA",
                         ladds=1, kspher=0, cpu=True),
    "m1b_roi_surfspot_a": dict(src=("case", "m1b_roi_surfspot_a"), expect="cuda", rows="admit", m1pos="admit", terms=FULL,
                               ladds=1, kspher=0, prod=True, cpu=True),
    "m1b_roi_surfspot_b": dict(src=("case", "m1b_roi_surfspot_b"), expect="cuda", rows="admit", m1pos="admit", terms=FULL,
                               ladds=1, kspher=0),
    "m1b_spherical_bsbt": dict(src=("variant", "m1b_spherical", _edit(["PROP BSBT"])), expect="cuda", rows="admit",
                               m1pos="admit", terms="none", ladds=0, kspher=1),
    "haringvliet01": dict(src=("case", "haringvliet01"), expect="cuda", rows="admit", m1pos="admit", terms=FULL, kspher=0,
                          prod=True, cpu=True),
    "ds_har": dict(src=("m2fp", "har_ds0"), expect="cuda", rows="admit", m1pos="admit", terms=FULL, ladds=1, kspher=0),
    "ds_fix": dict(src=("m2fp", "fix_ds0"), expect="cuda", rows="admit", m1pos="admit", terms=FULL, ladds=1, kspher=0),
    "ds_mart": dict(src=("m2fp", "mart_ds0"), expect="cuda", rows="admit", m1pos="admit", terms=FULL, ladds=1, kspher=0,
                    timeout=2400),
    "canairy_parent": dict(src=("case", "canairy_parent"), expect="cuda", rows="admit", m1pos="admit", terms=SPH, kspher=1,
                           prod=True),
    "canairy_nest": dict(src=("case", "canairy_nest"), expect="cuda", rows="admit", m1pos="admit", terms=SPH, kspher=1,
                         prod=True),
    "ds_nest": dict(src=("m2fp", "nest_ds0"), expect="cuda", rows="admit", m1pos="admit", terms=SPH, ladds=1, kspher=1,
                    prod=True, timeout=2400),
    # ---- refused by the strict release host (Fortran path), byte-identical to serial
    "shoal02": dict(src=("case", "shoal02"), expect="fortran", rows="refuse", reason="grid.type=unstructured is cpu-only"),
    "slancur": dict(src=("case", "slancur"), expect="fortran", rows="refuse", reason="current.icur=1 is cpu-only"),
    "m1b_sbot_obstacle": dict(src=("variant", "m1b_sbot", _edit(["OBSTACLE TRANSM 0.5 LINE 2000. 1000. 2000. 2000."])),
                              expect="fortran", rows="refuse", reason="obstacles.numobs=1 is cpu-only"),
    "m1b_sbot_setup": dict(src=("variant", "m1b_sbot", _edit(["SETUP"])), expect="fortran", rows="refuse",
                           reason="setup.lsetup=1 is cpu-only"),
    "m1b_spherical": dict(src=("case", "m1b_spherical"), expect="fortran", rows="admit", m1pos="refuse", m1reason="SORDUP",
                          reason="spherical grid (KSPHER>0) with SORDUP", kspher=1),
    "m1b_spherical_quad": dict(src=("variant", "m1b_spherical", _edit(["PROP BSBT", "BREAKING", "SET MAXERR 3"], drop=["OFF QUAD"])),
                               expect="fortran", rows="admit", m1pos="refuse", m1reason="IQUAD=2",
                               reason="spherical grid (KSPHER>0) with IQUAD=2", terms="SURF+QUAD", kspher=1),
    "m1b_spherical_ladds": dict(src=("variant", "m1b_spherical",
                                     _edit(["PROP BSBT", "BLOCK 'COMPGRID' NOHEAD 'sph_ladds.mat' LAYOUT 3 XP YP DISBOT"])),
                                expect="fortran", rows="admit", m1pos="refuse", m1reason="LADDS=1",
                                reason="LADDS=1 (ADDDIS output) composed with none on a spherical grid", ladds=1, kspher=1),
    "m1b_roi_surfspot_a_alfa": dict(src=("variant", "m1b_roi_surfspot_a", _edit(replace=[("STAT 15", "STAT 15 0.01")])),
                                    expect="fortran", rows="admit", m1pos="refuse", m1reason="PNUMS(30)",
                                    reason="PNUMS(30) /= 0 under-relaxation", terms=FULL, ladds=1),
}
SERVE_DECKS = ("haringvliet01", "canairy_parent", "canairy_nest")
ADMIT_ARMS, LADDS_ARMS, GATE_PROBES = 9, 18, 34


# --------------------------------------------------------------------------------------------- strict JSON / files
# lane m2-evlib-migrate (D-EVLIB-MIG): strict JSON / KV, type-exact ints, sha256, the CTest summary and the cuobjdump PTX
# census come from the ONE shared standard-library validator tests/lib/swg_evidence.py.
_CHECKOUT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _CHECKOUT not in sys.path:
    sys.path.insert(0, _CHECKOUT)
from tests.lib import swg_evidence as E  # noqa: E402

loads_strict = E.loads_strict   # duplicate member / NaN / Infinity / 1e309 / NUL / bad UTF-8 -> StrictJSONError (a ValueError)
is_int = E.is_exact_int         # bool is not an int here
sha256 = E.sha256_file


def dumps(o):
    """One compact JSON record (JSONL line / .done): sorted keys, allow_nan=False."""
    return json.dumps(o, allow_nan=False, sort_keys=True)


def write_atomic(path, text):
    d = os.path.dirname(os.path.abspath(path))
    fd, tmp = tempfile.mkstemp(prefix="." + os.path.basename(path) + ".", suffix=".tmp", dir=d)
    try:
        with os.fdopen(fd, "w") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def kv_file(path):
    """strict `key: value` file (oracle_pin.txt) via E.load_kv_strict: '#'/blank lines skipped; duplicate / empty /
    whitespace keys, a line without ':', leading whitespace, NUL / control bytes and bad UTF-8 -> StrictKVError (ValueError)"""
    return E.load_kv_strict(path)


def checks_path(work, step):
    return os.path.join(work, f"checks.{step}.jsonl")


def read_checks(work, step):
    out = []
    with open(checks_path(work, step)) as f:
        for ln in f:
            if not ln.strip():
                continue
            d = loads_strict(ln)
            if not (isinstance(d, dict) and set(d) == {"name", "ok", "ev"} and isinstance(d["name"], str)
                    and type(d["ok"]) is bool):
                raise ValueError(f"malformed check record in {checks_path(work, step)}")
            out.append(d)
    return out


def done_valid(work, step, sha):
    try:
        with open(os.path.join(work, f"{step}.done")) as f:
            d = loads_strict(f.read())
        if not (isinstance(d, dict) and d.get("step") == step and d.get("sha") == sha and d.get("ok") is True
                and isinstance(d.get("checks"), list) and d["checks"]):
            return False
        cs = read_checks(work, step)
        return [c["name"] for c in cs] == d["checks"] and all(c["ok"] is True for c in cs)
    except (OSError, ValueError):
        return False


def read_steps(work, sha):
    steps = {}
    with open(os.path.join(work, "steps.jsonl")) as f:
        for ln in f:
            if not ln.strip():
                continue
            d = loads_strict(ln)
            if not (isinstance(d, dict) and isinstance(d.get("step"), str) and d.get("sha") == sha and is_int(d.get("rc"))):
                raise ValueError(f"malformed steps.jsonl record {ln.strip()[:200]}")
            steps[d["step"]] = d
    return steps


def step_ok_valid(work, step, sha, steps):
    rec = steps.get(step)
    if not (isinstance(rec, dict) and is_int(rec.get("rc")) and rec["rc"] == 0 and rec.get("sha") == sha):
        return False
    try:
        with open(os.path.join(work, f"{step}.step_ok")) as f:
            d = loads_strict(f.read())
    except (OSError, ValueError):
        return False
    return isinstance(d, dict) and d.get("step") == step and d.get("sha") == sha and is_int(d.get("rc")) and d["rc"] == 0


def sh(cmd, env=None, timeout=3600, cwd=None, split=False, inp=None):
    e = dict(os.environ)
    for k in ENV_SCRUB:
        e.pop(k, None)
    e["LC_ALL"] = "C"
    if env:
        e.update(env)
    try:
        p = subprocess.run(cmd, input=inp, stdout=subprocess.PIPE, stderr=subprocess.PIPE if split else subprocess.STDOUT,
                           text=True, errors="replace", env=e, timeout=timeout, cwd=cwd)
        return (p.returncode, p.stdout, p.stderr) if split else (p.returncode, p.stdout)
    except subprocess.TimeoutExpired:
        return (124, "", "timeout") if split else (124, "timeout")


def tail(s, n=400):
    return s[-n:] if s else ""


# --------------------------------------------------------------------------------------------- judges (pure functions)
def dispatches(recs):
    return [r for r in recs if isinstance(r, dict) and r.get("type") == "dispatch"]


def judge_strict_admitted(recs, backend):
    """release strict host, admitted deck: every dispatch on `backend`, admitted at gpu-validated, release binary, strict
    profile, no error, every reachable gate row gpu-validated (>= 12 rows), no test hook; the run header says strict."""
    hdr = [r for r in recs if isinstance(r, dict) and r.get("type") == "run"]
    ds = dispatches(recs)
    why = []
    if not (len(hdr) == 1 and hdr[0].get("fp_profile") == "strict"):
        why.append("run header")
    if not ds:
        why.append("no dispatch")
    for r in ds:
        rows = r.get("gate_rows")
        if r.get("backend") != backend:
            why.append(f"backend {r.get('backend')!r}")
        if r.get("gpu_admitted") is not True:
            why.append(f"gpu_admitted {r.get('gpu_admitted')!r}")
        if r.get("admission") != "gpu-validated" or r.get("binary") != "release" or r.get("fp_profile") != "strict":
            why.append(f"admission/binary/profile {r.get('admission')!r}/{r.get('binary')!r}/{r.get('fp_profile')!r}")
        if r.get("error") is not None or r.get("test_hooks") != []:
            why.append(f"error/hooks {r.get('error')!r}/{r.get('test_hooks')!r}")
        if not (isinstance(rows, list) and len(rows) >= 12 and all(isinstance(g, dict) and g.get("status") == "gpu-validated"
                                                                   for g in rows)):
            why.append("gate rows not all gpu-validated")
    return not why, sorted(set(why))


def judge_refused(recs, reason, profile="strict"):
    """release host, refused deck: exactly one run header of `profile`; every dispatch on the Fortran path, not admitted,
    release binary of `profile`, no error, no test hook (the prod release runs with SWG_ADMIT=implemented in its env),
    >= 12 reachable gate rows, every one an object; reason substring."""
    hdr = [r for r in recs if isinstance(r, dict) and r.get("type") == "run"]
    ds = dispatches(recs)
    why = [] if ds else ["no dispatch"]
    if not (len(hdr) == 1 and hdr[0].get("fp_profile") == profile):
        why.append("run header")
    for r in ds:
        rows = r.get("gate_rows")
        if r.get("error") is not None or r.get("test_hooks") != []:
            why.append(f"error/hooks {r.get('error')!r}/{r.get('test_hooks')!r}")
        if not (isinstance(rows, list) and len(rows) >= 12 and all(isinstance(g, dict) for g in rows)):
            why.append("gate rows not a list of >= 12 objects")
        if r.get("backend") != "fortran" or r.get("gpu_admitted") is not False:
            why.append(f"backend/admitted {r.get('backend')!r}/{r.get('gpu_admitted')!r}")
        if r.get("binary") != "release" or r.get("fp_profile") != profile or r.get("admission") != "gpu-validated":
            why.append(f"binary/profile/admission {r.get('binary')!r}/{r.get('fp_profile')!r}/{r.get('admission')!r}")
        if not (isinstance(r.get("reason"), str) and reason in r["reason"]):
            why.append(f"reason {r.get('reason')!r}")
    return not why, sorted(set(why))


def judge_prod_refused(recs, rows_admissible):
    """release prod host (SWG_ADMIT=implemented in the environment, ignored): Fortran path, no row gpu-validated; a deck
    whose rows a strict build admits must be refused by the capped gpu-implemented rows themselves."""
    ok, why = judge_refused(recs, "reachable feature rows are not gpu-validated", "prod")
    why = list(why)
    for r in dispatches(recs):
        rows = r.get("gate_rows")
        if not (isinstance(rows, list) and len(rows) >= 12 and all(isinstance(g, dict) for g in rows)):
            why.append("gate rows not a list of >= 12 objects")
            rows = []
        st = [g.get("status") for g in rows]
        if "gpu-validated" in st or not st:
            why.append("a gpu-validated row in prod (cap leak)")
        if rows_admissible and not (all(s == "gpu-implemented" for s in st) and "is gpu-implemented)" in str(r.get("reason"))):
            why.append("prod refusal is not the capped row gate")
    return ok and not why, sorted(set(why))


def judge_capsule(rec, spec, profile):
    """m1pos_admit --capsule line of a deck: profile, M1-POS verdict + reason, term set / LADDS / KSPHER, row gate per
    profile (strict release level = spec rows; prod release level never admits; validation level = spec rows)."""
    why = []
    if not isinstance(rec, dict):
        return False, ["no capsule record"]
    if rec.get("fp_profile") != profile or rec.get("ok") is not True or rec.get("loaded") is not True:
        why.append(f"profile/ok/loaded {rec.get('fp_profile')!r}/{rec.get('ok')!r}/{rec.get('loaded')!r}")
    want = spec.get("m1pos")
    if want is not None and rec.get("admitted") is not (want == "admit"):
        why.append(f"m1pos admitted {rec.get('admitted')!r}")
    if spec.get("m1reason") and spec["m1reason"] not in str(rec.get("reason")):
        why.append(f"m1pos reason {rec.get('reason')!r}")
    if spec.get("terms") is not None and rec.get("terms") != spec["terms"]:
        why.append(f"terms {rec.get('terms')!r}")
    for k in ("ladds", "kspher"):
        if k in spec and not (is_int(rec.get(k)) and rec[k] == spec[k]):
            why.append(f"{k} {rec.get(k)!r}")
    gr, gv = rec.get("gate_release"), rec.get("gate_validation")
    if not (isinstance(gr, dict) and isinstance(gv, dict)):
        why.append("gate verdicts missing")
    else:
        rows_admit = spec["rows"] == "admit"
        if gv.get("admitted") is not rows_admit:
            why.append(f"validation-level row gate {gv.get('admitted')!r}")
        if profile == "strict" and gr.get("admitted") is not rows_admit:
            why.append(f"strict release-level row gate {gr.get('admitted')!r}")
        if profile == "prod" and (gr.get("admitted") is not False or not (is_int(gr.get("validated")) and gr["validated"] == 0)):
            why.append(f"prod release-level row gate {gr!r}")
    return not why, why


def parse_admit_unit(out):
    """every '{' line must be one strict JSON object (no duplicate key, no non-finite number) of a known kind;
    anything else is a parse error that fails the judge (never skipped)."""
    arms, ladds, probes, final, abi, errs = [], [], [], None, [], []
    for i, ln in enumerate(out.splitlines(), 1):
        if not ln.startswith("{"):
            continue
        try:
            d = loads_strict(ln)
        except ValueError as ex:
            errs.append(f"line {i}: {ex}")
            continue
        if not isinstance(d, dict):
            errs.append(f"line {i}: not an object")
            continue
        if "arm" in d:
            arms.append(d)
        elif "ladds_arm" in d:
            ladds.append(d)
        elif "gate_shape" in d or "gate_refuse" in d:
            probes.append(d)
        elif "abi_release" in d:
            abi.append(d)
        elif "failures" in d:
            if final is not None:
                errs.append(f"line {i}: second final record")
            final = d
        else:
            errs.append(f"line {i}: unknown record")
    return arms, ladds, probes, final, abi, errs


def judge_admit_unit(rc, out, profile):
    arms, ladds, probes, final, abi, errs = parse_admit_unit(out)
    why = [f"parse {e}" for e in errs]
    if rc != 0:
        why.append(f"rc {rc}")
    if not (isinstance(final, dict) and final.get("ok") is True and final.get("fp_profile") == profile
            and is_int(final.get("failures")) and final["failures"] == 0
            and is_int(final.get("ladds_arms")) and final["ladds_arms"] == LADDS_ARMS
            and is_int(final.get("gate_probes")) and final["gate_probes"] == GATE_PROBES):
        why.append(f"final {final!r}")
    if not (len(arms) == ADMIT_ARMS and all(a.get("refused") is True for a in arms)):
        why.append(f"§3.4 arms {len(arms)} / refused {[a.get('refused') for a in arms]}")
    if not (len(ladds) == LADDS_ARMS and all(a.get("refused") is True for a in ladds)):
        why.append(f"Sol #4 ladds arms {len(ladds)} / refused {[a.get('refused') for a in ladds]}")
    if len(probes) != GATE_PROBES:
        why.append(f"gate probes {len(probes)}")
    shapes = [p for p in probes if "gate_shape" in p]
    for p in shapes:
        rel, val = p.get("release"), p.get("validation")
        if not (isinstance(rel, dict) and isinstance(val, dict)):
            why.append(f"gate shape verdicts {p.get('gate_shape')}")
            continue
        rel_want = profile != "prod"
        if rel.get("admitted") is not rel_want or val.get("admitted") is not True:
            why.append(f"gate shape {p.get('gate_shape')}")
        n, nv, ni = rel.get("rows"), rel.get("validated"), rel.get("implemented")
        if not (is_int(n) and is_int(nv) and is_int(ni) and n >= 12):
            why.append(f"release row counts {p.get('gate_shape')}")
        elif profile == "prod" and not (nv == 0 and ni == n):
            why.append(f"prod rows not all gpu-implemented {p.get('gate_shape')}")
        elif profile != "prod" and not (ni == 0 and nv == n):
            why.append(f"strict rows not all gpu-validated {p.get('gate_shape')}")
    for p in probes:
        if "gate_refuse" in p and ((p.get("release") or {}).get("admitted") is not False
                                   or (p.get("validation") or {}).get("admitted") is not False):
            why.append(f"gate refuse {p.get('gate_refuse')}")
    if not (len(abi) == 1 and abi[0].get("admitted") is False):
        why.append(f"abi release {abi!r}")
    return not why, why


def count_ptx(rc, stdout, stderr=""):
    """cuobjdump -lptx (stdout and stderr split) through E.parse_cuobjdump_lptx: rc must be exactly int 0, no fatal / error
    diagnostic, every stdout line a 'PTX file k:' / 'ELF file k:' entry or a 'cuobjdump info' note (never counted, e.g.
    'cuobjdump info : No PTX file found'), PTX indices 1..n.  Returns (ok, count): ok only for zero PTX; (False, None) when
    the output is refused."""
    try:
        n = E.parse_cuobjdump_lptx(rc, stdout, stderr)
    except E.EvidenceError:
        return False, None
    return n == 0, n


# --------------------------------------------------------------------------------------------- step context
class T:
    def __init__(self, a):
        self.root, self.work, self.serial = os.path.realpath(a.root), os.path.realpath(a.work), a.serial
        self.cpus = os.environ.get("SWG_CPUS", "")
        self.step, self.sha = a.step, a.sha
        self.checks = []
        os.makedirs(self.work, exist_ok=True)

    def p(self, *x):
        return os.path.join(self.root, *x)

    def w(self, *x):
        return os.path.join(self.work, *x)

    def pin(self):
        return (["taskset", "-c", self.cpus] if self.cpus else []) + ["nice", "-n", "19"]

    def gpu(self, timeout):
        return [self.p("scripts", "gpu_run.sh"), "--label", LANE, "--timeout", str(int(timeout) + 120), "--wait", "7200", "--"]

    def check(self, name, ok, ev):
        self.checks.append({"name": f"{self.step}.{name}", "ok": ok is True, "ev": ev})
        print(("PASS " if ok is True else "FAIL ") + f"{self.step}.{name}", flush=True)

    def rm(self, path):
        real = os.path.realpath(path)
        if not real.startswith(self.work + os.sep) or os.path.islink(path):
            raise RuntimeError(f"refusing to delete {path} (outside {self.work} or a symlink)")
        if os.path.isdir(real):
            shutil.rmtree(real)
        elif os.path.lexists(real):
            os.remove(real)

    def finish(self):
        names = [c["name"] for c in self.checks]
        dup = sorted({n for n in names if names.count(n) > 1})
        if dup:
            self.checks.append({"name": f"{self.step}.unique_check_names", "ok": False, "ev": {"duplicates": dup}})
            names.append(f"{self.step}.unique_check_names")
        done = self.w(f"{self.step}.done")
        if os.path.lexists(done):
            os.remove(done)
        write_atomic(checks_path(self.work, self.step), "".join(dumps(c) + "\n" for c in self.checks))
        ok = bool(self.checks) and all(c["ok"] is True for c in self.checks)
        if ok:
            write_atomic(done, dumps({"step": self.step, "sha": self.sha, "ok": True, "checks": names}) + "\n")
        return ok


# --------------------------------------------------------------------------------------------- decks
def stage(t, name, spec, rd):
    """fresh run directory with INPUT + inputs; every deck has an UNFORMATTED hotfile (full-precision AC2)"""
    if os.path.lexists(rd):
        t.rm(rd)
    kind = spec["src"][0]
    if kind in ("case", "variant"):
        case = spec["src"][1]
        rc, o = sh([sys.executable, "-I", t.p("oracle", "tools", "caseman.py"), "stage", case, rd], timeout=600)
        if rc != 0:
            raise RuntimeError(f"caseman stage {case}: {tail(o)}")
        if kind == "variant":
            ed = spec["src"][2]
            ip = os.path.join(rd, "INPUT")
            lines = open(ip, encoding="latin-1").read().split("\n")
            for d in ed["drop"]:
                hit = [i for i, ln in enumerate(lines) if ln.strip().upper() == d.upper()]
                if len(hit) != 1:
                    raise RuntimeError(f"{name}: drop '{d}' matched {len(hit)} lines")
                del lines[hit[0]]
            txt = "\n".join(lines)
            for a, b in ed["replace"]:
                if txt.count(a) != 1:
                    raise RuntimeError(f"{name}: replace '{a}' matched {txt.count(a)} times")
                txt = txt.replace(a, b)
            lines = txt.split("\n")
            comp = [i for i, ln in enumerate(lines) if re.match(r"^\s*COMPUTE\b", ln, re.I)]
            if len(comp) != 1:
                raise RuntimeError(f"{name}: {len(comp)} COMPUTE lines")
            lines[comp[0]:comp[0]] = ed["insert"]
            with open(ip, "w", encoding="latin-1") as f:
                f.write("\n".join(lines))
    else:
        sys.path.insert(0, t.p("tests", "batch"))
        import gate_m2fp as M  # noqa: E402  (deck builders of the m2-inverse-fullphys DISSURF fixtures, read-only)
        M.stage(rd, spec["src"][1], t.work)
    deck = open(os.path.join(rd, "INPUT"), encoding="latin-1").read()
    if not re.search(r"(?im)^\s*HOTFILE\b.*\bUNFORMATTED\b", deck):
        raise RuntimeError(f"{name}: deck has no UNFORMATTED hotfile")
    return sha256(os.path.join(rd, "INPUT"))


def run_in(t, exe, rd, env, timeout, gpu=False):
    """run `exe` in the staged directory (pinned, nice, timeout); returns (rc, normal_end)"""
    inner = t.pin() + ["timeout", str(int(timeout)), exe]
    cmd = ["bash", "-c", 'cd "$1" && shift && ulimit -c 0 && exec "$@" > console.log 2> stderr.txt', "_", rd] + inner
    if gpu:
        cmd = t.gpu(timeout) + cmd
    rc, o = sh(cmd, env=env, timeout=int(timeout) + 7500)
    return rc, os.path.exists(os.path.join(rd, "norm_end")), tail(o)


def compare(t, ref, test):
    sys.path.insert(0, t.p("tests", "core"))
    import gate_m0_core as G  # noqa: E402
    return G.compare_run_dirs(ref, test)


def records(rd):
    p = os.path.join(rd, "swg_run.jsonl")
    if not os.path.exists(p):
        return []
    with open(p) as f:
        return [loads_strict(ln) for ln in f if ln.strip()]


def capsule_line(t, exe, capf, expect):
    rc, o = sh([exe, "--capsule", capf, "--expect", expect], timeout=600)
    rec = None
    for ln in o.splitlines():
        if ln.startswith("{"):
            try:
                rec = loads_strict(ln)
            except ValueError as ex:
                rec = {"parse_error": str(ex)}
    return rc, rec, tail(o) if rec is None else ""


def deck_timeout(t, name, spec):
    if "timeout" in spec:
        return spec["timeout"]
    if spec["src"][0] in ("case", "variant"):
        rc, o = sh([sys.executable, "-I", t.p("oracle", "tools", "caseman.py"), "get", spec["src"][1], "timeout_s"], timeout=60)
        if rc == 0 and o.strip().isdigit():
            return int(o.strip())
    return 1800


def expected_deck_checks(name, spec):
    e = ["serial.normal_end", "strict_cuda.normal_end", "strict_cuda.record", "strict_cuda.byte_identical_to_serial"]
    if spec.get("m1pos") is not None or spec.get("terms") is not None:
        e += ["capsule.strict", "capsule.prod"]
    if spec.get("prod"):
        e += ["prod_release.normal_end", "prod_release.record", "prod_release.byte_identical_to_serial"]
    if spec.get("cpu"):
        e += ["strict_cpu.normal_end", "strict_cpu.record", "strict_cpu.byte_identical_to_serial"]
    return [f"deck_{name}.{x}" for x in e]


def step_deck(t, name):
    spec = DECKS[name]
    tmo = deck_timeout(t, name, spec)
    ser, rel = t.w(f"serial_{name}"), t.w(f"rel_{name}")
    capp = t.w(f"cap_{name}")
    capf = capp + ".0001.swgc"
    for pth in (capf,):
        if os.path.lexists(pth):
            t.rm(pth)
    dk = stage(t, name, spec, ser)
    src, s_end, s_o = run_in(t, os.path.realpath(t.serial), ser, {}, tmo)
    t.check("serial.normal_end", src == 0 and s_end, {"rc": src, "deck_sha256": dk, "tail": s_o if not s_end else ""})

    def hosted(tag, exe, env, gpu, judge):
        rd = t.w(f"{tag}_{name}")
        dk2 = stage(t, name, spec, rd)
        rc, end, o = run_in(t, exe, rd, env, tmo, gpu=gpu)
        t.check(f"{tag}.normal_end", rc == 0 and end and dk2 == dk, {"rc": rc, "deck_same": dk2 == dk, "tail": o if not end else ""})
        try:
            recs = records(rd)
        except ValueError as ex:
            recs = [{"parse_error": str(ex)}]
        jok, jwhy = judge(recs)
        ds = dispatches(recs)
        t.check(f"{tag}.record", jok, {"why": jwhy, "dispatches": len(ds), "backends": sorted({str(r.get("backend")) for r in ds}),
                                      "reason": ds[0].get("reason") if ds else None,
                                      "row_status": sorted({str(g.get("status")) for r in ds for g in (r.get("gate_rows") or [])})})
        cmp_ = compare(t, ser, rd) if (src == 0 and s_end and rc == 0 and end) else {"identical": False}
        t.check(f"{tag}.byte_identical_to_serial", cmp_.get("identical") is True,
                {k: cmp_.get(k) for k in ("files", "missing", "extra", "different", "identical", "solves")})
        return rd

    want = spec["expect"]
    strict_judge = (lambda r: judge_strict_admitted(r, "cuda")) if want == "cuda" else (lambda r: judge_refused(r, spec["reason"]))
    env = {"SWG_CAPSULE": capp, "SWG_CAPSULE_MAX": "1"}
    if want == "cuda":
        env["SWG_FALLBACK"] = "none"  # a device failure must end the run, never fall back silently
    rd = hosted("strict_cuda", t.p("build", PRESET, "host", "swangpu"), env, True, strict_judge)
    t.rm(rd)
    if spec.get("m1pos") is not None or spec.get("terms") is not None:
        expect = spec.get("m1pos") or "refuse"
        for prof, exe in (("strict", t.p("build", PRESET, "m1pos_admit")), ("prod", t.p("build", PRESET, "m1pos_admit_prod"))):
            if os.path.exists(capf):
                arc, rec, o = capsule_line(t, exe, capf, expect)
                ok, why = judge_capsule(rec, spec, prof)
                ok = ok and arc == 0
            else:
                arc, rec, o, ok, why = None, None, "", False, ["capsule missing"]
            t.check(f"capsule.{prof}", ok, {"rc": arc, "rec": rec, "why": why, "tail": o})
    if os.path.lexists(capf):
        t.rm(capf)
    if spec.get("prod"):
        rd = hosted("prod_release", t.w("build", "prod", "host", "swangpu"), {"SWG_ADMIT": "implemented"}, True,
                    lambda r: judge_prod_refused(r, spec["rows"] == "admit"))
        t.rm(rd)
    if spec.get("cpu"):
        cj = (lambda r: judge_strict_admitted(r, "cpu")) if want == "cuda" else (lambda r: judge_refused(r, spec["reason"]))
        rd = hosted("strict_cpu", t.p("build", "cpu", "host", "swangpu"),
                    {"SWG_FALLBACK": "none"} if want == "cuda" else {}, False, cj)
        t.rm(rd)
    t.rm(ser)


# --------------------------------------------------------------------------------------------- other steps
def step_admit_unit(t):
    for k, exe, prof in (("strict", t.p("build", PRESET, "m1pos_admit"), "strict"),
                         ("prod", t.p("build", PRESET, "m1pos_admit_prod"), "prod"),
                         ("asan", t.p("build", "cpu-asan", "m1pos_admit"), "strict")):
        rc, o = sh([exe], env={"SWG_RUN_RECORD": "off"}, timeout=600)
        ok, why = judge_admit_unit(rc, o, prof)
        t.check(f"{k}.all_arms_probes_pass", ok, {"why": why, "tail": tail(o, 1500) if not ok else ""})


FEATURES_EFF_WANT = {"strict": {"gpu-validated": 22}, "prod": {"gpu-implemented": 22},
                     "strict_unvalidated_arch": {"gpu-implemented": 22}}


def features_counts_ok(d):
    """check_features.py counts: exactly 22 gpu-validated (strict) / 22 gpu-implemented (prod) / 22 gpu-implemented on a
    CUDA arch outside SWG_VALIDATED_CUDA_ARCHS (strict_unvalidated_arch, M1_PROMOTE_DECISION §6e), every count a real int
    (22.0 or a bool is rejected), exactly these three profiles (a missing or extra key fails) and the CMake arch cap
    actually checked (cmake_checked is True)."""
    def ints(m):
        return isinstance(m, dict) and all(is_int(v) for v in m.values())
    eff = d.get("effective_status_counts")
    return (ints(d.get("status_counts")) and d["status_counts"] == {"gpu-validated": 22} and isinstance(eff, dict)
            and set(eff) == set(FEATURES_EFF_WANT) and all(ints(v) for v in eff.values())
            and eff == FEATURES_EFF_WANT and d.get("cmake_checked") is True)


def step_features(t):
    rc, o = sh([sys.executable, "-I", t.p("tests", "m1a", "check_features.py"), t.root], timeout=120)
    try:
        d = loads_strict(o.strip().splitlines()[-1])
    except (ValueError, IndexError) as ex:
        d = {"parse_error": str(ex)}
    if not isinstance(d, dict):
        d = {"parse_error": "not an object"}
    ok = (rc == 0 and features_counts_ok(d)
          and d.get("scope_errors") == [] and (d.get("validated_scope") or {}).get("fp_profile") == "strict")
    t.check("rows_scope_cap_22_strict", ok, d)


def step_ptx(t):
    b = t.p("build", PRESET)
    for k, f in (("libswg_host", os.path.join(b, "libswg_host.so")), ("libswg_host_prod", os.path.join(b, "libswg_host_prod.so")),
                 ("swg_serve", os.path.join(b, "swg-serve")), ("swg_serve_prod", os.path.join(b, "swg-serve_prod"))):
        if not os.path.exists(f):
            t.check(f"{k}.zero_ptx", False, {"missing": f})
            continue
        rc, out, err = sh(["cuobjdump", "-lptx", f], timeout=300, split=True)
        ok, n = count_ptx(rc, out, err)
        rcs, outs, _ = sh(["cuobjdump", "-lelf", f], timeout=300, split=True)
        cubins = len(re.findall(r"^ELF file", outs, re.M)) if rcs == 0 else None
        # a DSO without any device code would pass vacuously: the CUDA artifacts must carry sm_ cubins
        t.check(f"{k}.zero_ptx", ok and is_int(cubins) and cubins > 0,
                {"rc": rc, "ptx": n, "stderr": tail(err, 200), "elf_rc": rcs, "cubins": cubins})


def step_prod_host(t):
    out = t.w("build", "prod", "host")  # host/build_host.sh only builds into */build/*/host
    if os.path.lexists(out):
        t.rm(out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    lib = t.p("build", PRESET, "libswg_host_prod.so")
    rc, o = sh(t.pin() + [t.p("host", "build_host.sh"), "--lib", "swg_host_prod", t.root, out, lib], timeout=2400)
    exe = os.path.join(out, "swangpu")
    rc2, ro = sh(["readelf", "-d", exe], timeout=60)
    needed = re.findall(r"\(NEEDED\)\s+Shared library: \[(libswg[^\]]*)\]", ro)
    rc3, lo = sh(["ldd", exe], timeout=60)
    m = re.search(r"libswg_host_prod\.so => (\S+)", lo)
    t.check("release_prod_host_links_libswg_host_prod", rc == 0 and os.path.exists(exe) and needed == ["libswg_host_prod.so"]
            and bool(m) and os.path.realpath(m.group(1)) == os.path.realpath(lib),
            {"rc": rc, "needed": needed, "ldd": m.group(1) if m else None, "tail": tail(o) if rc else ""})


def serve_session(t, exe, reqs, env, backend, gpu):
    inp = "".join(json.dumps(r) + "\n" for r in reqs)
    cmd = t.pin() + [exe, "--backend", backend, "--allow-root", t.w("serve_caps")]
    if gpu:
        # the GPU lock wrapper does not forward stdin: requests and responses go through run-scoped files
        req, resp = t.w("serve_req.jsonl"), t.w("serve_resp.jsonl")
        for pth in (req, resp):
            if os.path.lexists(pth):
                t.rm(pth)
        with open(req, "w") as f:
            f.write(inp)
        cmd = t.gpu(1800) + ["bash", "-c", 'r="$1"; o="$2"; shift 2; exec "$@" < "$r" > "$o"', "_", req, resp] + cmd
        rc, _, err = sh(cmd, env=env, timeout=9000, split=True)
        out = open(resp, errors="replace").read() if os.path.exists(resp) else ""
        t.rm(req)
        if os.path.lexists(resp):
            t.rm(resp)
    else:
        rc, out, err = sh(cmd, env=env, timeout=9000, split=True, inp=inp)
    rs = []
    for ln in out.splitlines():
        if ln.strip():
            try:
                rs.append(loads_strict(ln))
            except ValueError as ex:
                rs.append({"ok": None, "parse_error": str(ex)})
    return rc, rs, tail(err)


def step_serve(t):
    cd = t.w("serve_caps")
    os.makedirs(cd, exist_ok=True)
    caps = {}
    for c in SERVE_DECKS:  # dispatch-entry capsules of the release strict host (regenerated: never kept between steps)
        capp = os.path.join(cd, c)
        capf = capp + ".0001.swgc"
        if not os.path.exists(capf):
            rd = t.w(f"servecap_{c}")
            stage(t, c, DECKS[c], rd)
            rc, end, o = run_in(t, t.p("build", PRESET, "host", "swangpu"), rd,
                                {"SWG_CAPSULE": capp, "SWG_CAPSULE_MAX": "1", "SWG_FALLBACK": "none"}, deck_timeout(t, c, DECKS[c]), gpu=True)
            t.rm(rd)
        caps[c] = capf
    have = all(os.path.exists(v) for v in caps.values())
    loads = [{"op": "load_m1pos", "name": "h", "capsule": caps["haringvliet01"]},
             {"op": "load_m1pos", "name": "cp", "capsule": caps["canairy_parent"], "as_parent": True},
             {"op": "load_m1pos", "name": "cn", "capsule": caps["canairy_nest"], "as_parent": False}]
    b = t.p("build", PRESET)
    # release strict: admitted at gpu-validated without the opt-in (and SWG_ADMIT is ignored), haringvliet01 solved on cuda
    for tag, env in (("no_env", {}), ("env_admit_ignored", {"SWG_ADMIT": "implemented"})):
        reqs = [{"op": "hello"}] + loads + [{"op": "solve_m1pos", "name": "h"}, {"op": "shutdown"}]
        rc, rs, err = serve_session(t, os.path.join(b, "swg-serve"), reqs, env, "cuda", True)
        full = have and rc == 0 and len(rs) == len(reqs)
        ok = (full and rs[0].get("ok") is True and rs[0].get("backend") == "cuda"
              and all(r.get("ok") is True and r.get("admission") == "gpu-validated" for r in rs[1:4]) and rs[4].get("ok") is True)
        t.check(f"release_strict_{tag}.admits_gpu_validated_and_solves", ok,
                {"rc": rc, "n": len(rs), "hello": rs[0] if rs else None, "loads": [{k: r.get(k) for k in ("ok", "admission", "error")}
                                                                                   for r in rs[1:4]],
                 "solve": {k: rs[4].get(k) for k in ("ok", "error", "iterations", "accur")} if len(rs) > 4 else None, "stderr": err})
    # release prod: refused even with SWG_ADMIT=implemented (rows capped at gpu-implemented)
    reqs = loads + [{"op": "shutdown"}]
    rc, rs, err = serve_session(t, os.path.join(b, "swg-serve_prod"), reqs, {"SWG_ADMIT": "implemented"}, "cuda", True)
    ok = (have and rc == 0 and len(rs) == len(reqs) and all(r.get("ok") is False and "feature gate refused" in str(r.get("error"))
                                                            and "not gpu-validated" in str(r.get("error")) for r in rs[:3]))
    t.check("release_prod_refuses_all_3_with_env_admit", ok, {"rc": rc, "errors": [r.get("error") for r in rs[:3]], "stderr": err})
    # validation strict server: production rule without the opt-in (now gpu-validated), lane level with it
    for tag, env, lvl in (("no_opt_in", {}, "gpu-validated"), ("opt_in", {"SWG_ADMIT": "implemented"}, "gpu-implemented")):
        rc, rs, err = serve_session(t, os.path.join(b, "swg-serve_val"), loads + [{"op": "shutdown"}], env, "cpu", False)
        ok = have and rc == 0 and len(rs) == 4 and all(r.get("ok") is True and r.get("admission") == lvl for r in rs[:3])
        t.check(f"validation_strict_{tag}.admission_{lvl}", ok,
                {"rc": rc, "loads": [{k: r.get(k) for k in ("ok", "admission", "error")} for r in rs[:3]], "stderr": err})
    t.rm(cd)


STEP_FNS = {"admit_unit": step_admit_unit, "features": step_features, "ptx": step_ptx, "prod_host": step_prod_host,
            "serve": step_serve}

# --------------------------------------------------------------------------------------------- verdict
BUILD_STEPS = ["build_cuda", "build_cpu", "build_asan"]
AP_STEPS = ["features", "admit_unit", "ptx", "prod_host"] + ["deck_" + d for d in DECKS] + ["serve"]
EXPECTED_STEPS = (["selftest"] + BUILD_STEPS + ["ctest_cuda", "ctest_cpu", "audit_release", "oracle_serial"]
                  + ["ap_" + s for s in AP_STEPS])


def expected_ap():
    e = ["features.rows_scope_cap_22_strict"]
    e += [f"admit_unit.{k}.all_arms_probes_pass" for k in ("strict", "prod", "asan")]
    e += [f"ptx.{k}.zero_ptx" for k in ("libswg_host", "libswg_host_prod", "swg_serve", "swg_serve_prod")]
    e += ["prod_host.release_prod_host_links_libswg_host_prod"]
    for d, spec in DECKS.items():
        e += expected_deck_checks(d, spec)
    e += ["serve.release_strict_no_env.admits_gpu_validated_and_solves",
          "serve.release_strict_env_admit_ignored.admits_gpu_validated_and_solves",
          "serve.release_prod_refuses_all_3_with_env_admit",
          "serve.validation_strict_no_opt_in.admission_gpu-validated",
          "serve.validation_strict_opt_in.admission_gpu-implemented"]
    return e


def expected_gate_checks():
    """the exact gate.json check census (249 names): shared by score, verify_gate and --selftest"""
    e = ["step." + s for s in EXPECTED_STEPS]
    e += [s + ".zero_warnings" for s in BUILD_STEPS]
    e += [s + ".all_pass_inventory" for s in ("ctest_cuda", "ctest_cpu")]
    e += ["audit_release.ok_zero_ptx_spills_mutants", "oracle.serial_is_pinned"]
    e += ["ap." + n for n in expected_ap()]
    e += ["census.ap_exact", "checkout.clean_detached"]
    return e


CTEST_SUMMARY = re.compile(r"(?m)^(\d+)% tests passed(?:, (\d+) tests failed)? out of (\d+)\s*$")
CTEST_RESULT = re.compile(r"(?m)^\s*(\d+)/(\d+) Test\s+#(\d+): (\S+) \.*\s+(\S.*?)\s+[0-9.]+ sec\s*$")
# the exact ctest inventory of main after merge #30 (m2-post29-debt): CPU 26, CUDA 27 (+ m1pos_speed_a1, SWG_CUDA only).
# Every name must be run and pass; a build may only grow (total >= the minimum), never lose a required test.
CTEST_REQUIRED_COMMON = ("capsule", "sched", "arena", "abi", "probe", "roi_unit", "nest_unit", "batch_unit",
                         "m1pos_admit", "m1pos_admit_prod", "m1pos_unit", "m1pos_unit_prod", "m1pos_speed_test",
                         "m1pos_speed_test_prod", "m1pos_admit_unval_arch", "m1pos_materialize_nodiscard",
                         "tsession_release_no_env_swgcore", "tsession_release_no_env_swgcore_prod", "math_cpu", "exec_dag",
                         "exec_queue_model", "exec_queue_threads", "exec_queue_threads_tsan",
                         "exec_queue_threads_weak_orders_race", "exec_guard", "tmpl_meta")
CTEST_REQUIRED = {"ctest_cpu": CTEST_REQUIRED_COMMON, "ctest_cuda": CTEST_REQUIRED_COMMON + ("m1pos_speed_a1",)}
CTEST_MIN = {"ctest_cpu": 26, "ctest_cuda": 27}


def ctest_summary(txt, step):
    """E.parse_ctest_summary (exactly one anchored summary line, 100 %, 0 failed, total >= CTEST_MIN[step], no failure /
    not-run / skipped marker, one 'Passed' result line per test k/total) plus no 'Failed' word anywhere and the exact name
    inventory: unique names, every required name passed."""
    if step not in CTEST_REQUIRED:
        return False, {"error": f"unknown ctest step {step!r}"}
    lines = [m.group(0).strip() for m in CTEST_SUMMARY.finditer(txt)]
    summ = {"summary": lines[0] if len(lines) == 1 else lines}
    try:
        total = E.parse_ctest_summary(txt, required_min=CTEST_MIN[step], require_test_lines=True)["total"]
    except E.EvidenceError as ex:
        summ["error"] = str(ex)[:200]
        return False, summ
    if re.search(r"\bFailed\b", txt):
        return False, summ
    res = CTEST_RESULT.findall(txt)
    names = [r[3] for r in res]
    bad = [r[3] for r in res if r[4] != "Passed" or int(r[1]) != total]
    missing = [n for n in CTEST_REQUIRED[step] if n not in names]
    dups = sorted({n for n in names if names.count(n) > 1})
    summ.update({"total": total, "results": len(res), "missing": missing, "not_passed": bad, "duplicates": dups})
    ok = is_int(total) and len(res) == total and not bad and not missing and not dups
    return ok, summ


def score(root, work, out, sha, dirty, serial, quiet=False):
    steps = read_steps(work, sha)
    checks = {}

    def add(name, ok, ev):
        checks[name] = {"ok": ok is True, "ev": ev}

    for s in EXPECTED_STEPS:
        ok = step_ok_valid(work, s, sha, steps)
        ev = {"record": steps.get(s), "step_ok_bound": ok}
        if s.startswith("ap_"):
            ev["done_valid"] = done_valid(work, s[3:], sha)
            ok = ok and ev["done_valid"]
        add("step." + s, ok, ev)
    for s in BUILD_STEPS:
        p = os.path.join(work, s + ".log")
        txt = open(p, errors="replace").read() if os.path.exists(p) else ""
        warn = [ln for ln in txt.splitlines() if re.search(r"\bwarning\b", ln, re.I) and "deprecated-gpu-targets" not in ln
                and "offline compilation for architectures prior" not in ln]
        add(s + ".zero_warnings", os.path.exists(p) and bool(txt) and not warn, {"warnings": warn[:10]})
    for s in ("ctest_cuda", "ctest_cpu"):
        p = os.path.join(work, s + ".log")
        ok, summ = ctest_summary(open(p, errors="replace").read() if os.path.exists(p) else "", s)
        add(s + ".all_pass_inventory", ok, summ)
    try:
        with open(os.path.join(work, "audit_release.json")) as f:
            ad = loads_strict(f.read())
        if not isinstance(ad, dict):
            raise ValueError("not an object")
    except (OSError, ValueError) as ex:
        ad = {"error": str(ex)}
    add("audit_release.ok_zero_ptx_spills_mutants", ad.get("ok") is True and ad.get("failures") == [], {"failures": ad.get("failures"), "error": ad.get("error")})
    try:
        pin, perr = kv_file(os.path.join(root, "cmake", "oracle_pin.txt")), None
    except (OSError, ValueError) as ex:
        pin, perr = {}, f"{type(ex).__name__}: {ex}"
    ssha = sha256(serial) if os.path.isfile(serial) else None
    add("oracle.serial_is_pinned", perr is None and ssha is not None and ssha == pin.get("exe_sha256"),
        {"sha256": ssha, "pin": pin.get("exe_sha256"), "pin_error": perr})
    apc, dups, foreign, errs = {}, [], [], {}
    for st in AP_STEPS:
        if not os.path.exists(checks_path(work, st)):
            continue
        try:
            recs = read_checks(work, st)
        except (OSError, ValueError) as ex:
            errs[st] = str(ex)
            continue
        for d in recs:
            if not d["name"].startswith(st + "."):
                foreign.append(d["name"])
            if d["name"] in apc:
                dups.append(d["name"])
            apc[d["name"]] = d
    for n, d in apc.items():
        add("ap." + n, d["ok"], d["ev"])
    want = expected_ap()
    missing = [n for n in want if n not in apc]
    extra = [n for n in apc if n not in want]
    add("census.ap_exact", not missing and not extra and not dups and not foreign and not errs,
        {"missing": missing, "extra": extra, "duplicates": dups, "foreign": foreign, "errors": errs, "expected": len(want)})
    add("checkout.clean_detached", str(dirty) == "0", {"dirty_lines": str(dirty)})
    census_gate = sorted(checks) == sorted(expected_gate_checks())
    ok = census_gate and all(c["ok"] is True for c in checks.values())
    g = {"lane": LANE, "sha": sha, "dirty": str(dirty) != "0", "pass": ok, "checks_total": len(checks),
         "checks_passed": sum(c["ok"] is True for c in checks.values()),
         "failed": sorted(n for n, c in checks.items() if c["ok"] is not True), "checks": checks}
    E.atomic_dump_json(g, os.path.join(out, "gate.json"), indent=1)   # serialised (allow_nan=False) before anything is written
    if not quiet:
        print(f"[{LANE}] gate pass={ok} {g['checks_passed']}/{g['checks_total']} failed={g['failed']}")
    return g


def verify_gate(path, sha):
    try:
        with open(path) as f:
            d = loads_strict(f.read())
    except (OSError, ValueError) as ex:
        return False, f"{type(ex).__name__}: {ex}"
    if not isinstance(d, dict):
        return False, "not an object"
    if d.get("lane") != LANE:
        return False, f"lane {d.get('lane')!r} != {LANE}"
    if d.get("sha") != sha:
        return False, f"sha {d.get('sha')!r} != {sha}"
    if d.get("dirty") is not False:
        return False, f"dirty {d.get('dirty')!r}"
    if d.get("pass") is not True:
        return False, f"pass {d.get('pass')!r}"
    cs = d.get("checks")
    n = d.get("checks_total")
    if not (isinstance(cs, dict) and cs and all(isinstance(c, dict) and c.get("ok") is True for c in cs.values())
            and is_int(n) and is_int(d.get("checks_passed")) and d["checks_passed"] == n == len(cs) and d.get("failed") == []):
        return False, "check census"
    want = expected_gate_checks()
    if len(want) != len(set(want)) or set(cs) != set(want):
        return False, f"gate census: missing {sorted(set(want) - set(cs))[:5]} extra {sorted(set(cs) - set(want))[:5]}"
    return True, "ok"


# --------------------------------------------------------------------------------------------- selftest
def selftest():
    """CPU-only negative probes; every probe has a positive control so it cannot pass vacuously."""
    here = os.path.dirname(os.path.realpath(__file__))
    root = os.path.dirname(os.path.dirname(here))
    gate_sh = os.path.join(root, "scripts", "gate_m1b_admit_promote.sh")
    sha = "a" * 40
    res = []

    def probe(name, ok, ev=None):
        res.append((name, ok is True))
        print(("PASS " if ok is True else "FAIL ") + "selftest." + name + ("" if ok is True else f" {ev}"), flush=True)

    def wr(p, txt):
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "w") as f:
            f.write(txt)

    with tempfile.TemporaryDirectory(prefix="ap_selftest_") as tmp:
        # 1. stale PASS gate.json + corrupt steps.jsonl through the gate's own --verdict-only: no gate.json survives
        out, work = os.path.join(tmp, "s1", "out"), os.path.join(tmp, "s1", "work")
        wr(os.path.join(out, "gate.json"), dumps({"pass": True, "stale": True, "sha": sha, "dirty": False}) + "\n")
        wr(os.path.join(work, "steps.jsonl"), '{"step":"build_cuda","sha":"' + sha + '","rc":0}\n{corrupt\n')
        rc, o = sh(["bash", gate_sh, "--verdict-only", root, work, out, sha, "0", os.path.join(tmp, "noserial")], timeout=300)
        probe("stale_gate_json_removed_and_corrupt_steps_fail", rc != 0 and not os.path.exists(os.path.join(out, "gate.json")),
              {"rc": rc, "out": tail(o)})
        # 2. verify_gate: strict types (bool-as-int, int-as-bool, str), duplicate keys, NaN / 1e309, foreign sha
        census = expected_gate_checks()
        allc = {n: {"ok": True} for n in census}
        good = {"lane": LANE, "sha": sha, "dirty": False, "pass": True, "checks": allc, "checks_total": len(census),
                "checks_passed": len(census), "failed": []}
        one = {"x": {"ok": True}}
        vg = os.path.join(tmp, "vg.json")
        bad = {"no_sha": dumps({"pass": True}), "foreign_sha": dumps(dict(good, sha="b" * 40)),
               "dirty_true": dumps(dict(good, dirty=True)), "dirty_int0": dumps(dict(good, dirty=0)),
               "pass_int1": dumps(dict(good, **{"pass": 1})), "pass_str": dumps(dict(good, **{"pass": "true"})),
               "check_ok_int1": dumps(dict(good, checks=dict(allc, **{census[0]: {"ok": 1}}))),
               "checks_total_bool": dumps(dict(good, checks=one, checks_total=True, checks_passed=True)),
               "checks_total_float": dumps(dict(good, checks_total=float(len(census)), checks_passed=float(len(census)))),
               "forged_1check_wrong_lane": dumps(dict(good, lane="wrong-lane", checks=one, checks_total=1, checks_passed=1)),
               "forged_1check_right_lane": dumps(dict(good, checks=one, checks_total=1, checks_passed=1)),
               "no_lane": dumps({k: v for k, v in good.items() if k != "lane"}),
               "census_missing_one": dumps(dict(good, checks={n: c for n, c in allc.items() if n != census[-1]},
                                                checks_total=len(census) - 1, checks_passed=len(census) - 1)),
               "census_extra_one": dumps(dict(good, checks=dict(allc, **{"ap.bogus.extra": {"ok": True}}),
                                              checks_total=len(census) + 1, checks_passed=len(census) + 1)),
               "dup_key": dumps(good)[:-1] + ', "pass": true}', "nan": dumps(good)[:-1] + ', "y": NaN}',
               "inf": dumps(good)[:-1] + ', "y": 1e309}', "failed_check": dumps(dict(good, checks=dict(allc, **{census[0]: {"ok": False}})))}
        acc = []
        for k, txt in bad.items():
            wr(vg, txt)
            if verify_gate(vg, sha)[0]:
                acc.append(k)
        wr(vg, dumps(good))
        probe("verify_gate_rejects_all_tampering", not acc and verify_gate(vg, sha)[0] is True and len(census) == 249
              and len(set(census)) == 249, {"accepted": acc, "census": len(census)})
        # 3. steps.jsonl records: rc bool / str / float / dup key / foreign sha rejected; step_ok beside rc 124 not ok
        acc = []
        for k, ln in {"rc_bool": '{"step":"x","sha":"%s","rc":false}' % sha, "rc_str": '{"step":"x","sha":"%s","rc":"0"}' % sha,
                      "rc_float": '{"step":"x","sha":"%s","rc":0.0}' % sha, "foreign": '{"step":"x","sha":"%s","rc":0}' % ("b" * 40),
                      "dup": '{"step":"x","sha":"%s","rc":1,"rc":0}' % sha, "list": "[1]"}.items():
            wr(os.path.join(tmp, "s3", "steps.jsonl"), ln + "\n")
            try:
                read_steps(os.path.join(tmp, "s3"), sha)
                acc.append(k)
            except ValueError:
                pass
        w3 = os.path.join(tmp, "s3b")
        wr(os.path.join(w3, "steps.jsonl"), "".join(dumps(r) + "\n" for r in (
            {"step": "a", "sha": sha, "rc": 0}, {"step": "a", "sha": sha, "rc": 124}, {"step": "b", "sha": sha, "rc": 0})))
        for s in ("a", "b"):
            wr(os.path.join(w3, f"{s}.step_ok"), dumps({"step": s, "sha": sha, "rc": 0}))
        st = read_steps(w3, sha)
        probe("steps_strict_and_step_ok_bound_to_last_rc", not acc and not step_ok_valid(w3, "a", sha, st)
              and step_ok_valid(w3, "b", sha, st), {"accepted": acc})
        # 4. check records / .done: ok as int 1, extra key, foreign sha, dup key rejected; control accepted
        w4 = os.path.join(tmp, "s4")
        ns = argparse.Namespace(root=root, work=w4, serial="", step="features", sha=sha)
        t4 = T(ns)
        t4.check("rows_scope_cap_22_strict", True, {})
        ctrl = t4.finish() and done_valid(w4, "features", sha)
        good_c, good_d = open(checks_path(w4, "features")).read(), open(os.path.join(w4, "features.done")).read()
        acc = []
        for k, (ctxt, dtxt) in {"ok_int": (good_c.replace('"ok": true', '"ok": 1'), good_d),
                                "extra_key": (good_c.replace('"ok": true', '"ok": true, "x": 1'), good_d),
                                "done_foreign": (good_c, good_d.replace(sha, "b" * 40)),
                                "done_ok_int": (good_c, good_d.replace('"ok": true', '"ok": 1')),
                                "done_dup": (good_c, good_d.rstrip()[:-1] + ', "ok": true}')}.items():
            wr(checks_path(w4, "features"), ctxt)
            wr(os.path.join(w4, "features.done"), dtxt)
            if done_valid(w4, "features", sha):
                acc.append(k)
        probe("check_records_and_done_strict", ctrl is True and not acc, {"accepted": acc})
        # 5. prod leak / strict admission judges on synthetic run records
        row = lambda s: {"id": "grid.type", "value": "regular", "status": s}  # noqa: E731
        hdr = {"type": "run", "fp_profile": "strict"}
        adm = {"type": "dispatch", "backend": "cuda", "gpu_admitted": True, "admission": "gpu-validated", "binary": "release",
               "fp_profile": "strict", "error": None, "test_hooks": [], "gate_rows": [row("gpu-validated")] * 12, "reason": "all"}
        leaks = {"backend_fortran": dict(adm, backend="fortran"), "admitted_int1": dict(adm, gpu_admitted=1),
                 "admission_impl": dict(adm, admission="gpu-implemented"), "validation_binary": dict(adm, binary="validation"),
                 "prod_profile": dict(adm, fp_profile="prod"), "row_impl": dict(adm, gate_rows=[row("gpu-validated")] * 11 + [row("gpu-implemented")]),
                 "few_rows": dict(adm, gate_rows=[row("gpu-validated")] * 3), "hook": dict(adm, test_hooks=["seam-x"]),
                 "error": dict(adm, error="x")}
        acc = [k for k, d in leaks.items() if judge_strict_admitted([hdr, d], "cuda")[0]]
        probe("strict_admitted_judge", judge_strict_admitted([hdr, adm], "cuda")[0] is True and not acc
              and not judge_strict_admitted([hdr], "cuda")[0], {"accepted": acc})
        phdr = {"type": "run", "fp_profile": "prod"}
        pref = {"type": "dispatch", "backend": "fortran", "gpu_admitted": False, "admission": "gpu-validated", "binary": "release",
                "fp_profile": "prod", "gate_rows": [row("gpu-implemented")] * 12, "error": None, "test_hooks": [],
                "reason": "12 of 12 reachable feature rows are not gpu-validated (first: grid.type=regular is gpu-implemented)"}
        pleaks = {"prod_cuda": dict(pref, backend="cuda", gpu_admitted=True), "prod_row_validated": dict(pref, gate_rows=[row("gpu-validated")] * 12),
                  "prod_admitted_int0": dict(pref, gpu_admitted=0), "prod_strict_profile": dict(pref, fp_profile="strict"),
                  "prod_slice_reason": dict(pref, reason="m1pos: x"), "prod_no_rows": dict(pref, gate_rows=[]),
                  "prod_hooks": dict(pref, test_hooks=["admit=implemented"]), "prod_error": dict(pref, error="x"),
                  "prod_hooks_missing": {k: v for k, v in pref.items() if k != "test_hooks"},
                  "prod_garbage_row": dict(pref, gate_rows=[row("gpu-implemented")] * 12 + ["garbage"]),
                  "prod_garbage_row_short": dict(pref, gate_rows=[row("gpu-implemented"), "garbage"]),
                  "prod_one_row": dict(pref, gate_rows=[row("gpu-implemented")]),
                  "prod_rows_not_list": dict(pref, gate_rows={"status": "gpu-implemented"})}
        acc = [k for k, d in pleaks.items() if judge_prod_refused([phdr, d], True)[0]]
        hacc = [k for k, rs in {"no_run_header": [pref], "strict_run_header": [hdr, pref], "two_run_headers": [phdr, phdr, pref],
                                "header_profile_missing": [{"type": "run"}, pref]}.items() if judge_prod_refused(rs, True)[0]]
        probe("prod_leak_judge", judge_prod_refused([phdr, pref], True)[0] is True and not acc and not hacc
              and not judge_prod_refused([phdr], True)[0], {"accepted": acc, "header_accepted": hacc})
        ref = {"type": "dispatch", "backend": "fortran", "gpu_admitted": False, "admission": "gpu-validated", "binary": "release",
               "fp_profile": "strict", "error": None, "test_hooks": [], "gate_rows": [row("cpu-only")] + [row("gpu-validated")] * 11,
               "reason": "1 of 12 reachable feature rows are not gpu-validated (first: grid.type=unstructured is cpu-only)"}
        rwhy = "grid.type=unstructured is cpu-only"
        racc = [k for k, d in {"admitted": dict(ref, backend="cuda", gpu_admitted=True), "other_reason": dict(ref, reason="x"),
                               "admitted_int0": dict(ref, gpu_admitted=0), "hooks": dict(ref, test_hooks=["admit=implemented"]),
                               "error": dict(ref, error="x"), "garbage_row": dict(ref, gate_rows=[row("cpu-only"), "garbage"]),
                               "one_row": dict(ref, gate_rows=[row("cpu-only")]), "no_rows": {k: v for k, v in ref.items() if k != "gate_rows"},
                               "prod_profile": dict(ref, fp_profile="prod")}.items()
                if judge_refused([hdr, d], rwhy)[0]]
        rhacc = [k for k, rs in {"no_run_header": [ref], "prod_run_header": [phdr, ref], "two_run_headers": [hdr, hdr, ref]}.items()
                 if judge_refused(rs, rwhy)[0]]
        probe("refused_judge", judge_refused([hdr, ref], rwhy)[0] is True and not racc and not rhacc
              and judge_refused([phdr, dict(ref, fp_profile="prod")], rwhy, "prod")[0] is True,
              {"accepted": racc, "header_accepted": rhacc})
        # 6. unfixtured-arm admission negatives through the m1pos_admit output judge
        arms = "".join(dumps({"arm": f"a{i}", "refused": True, "reason": "r"}) + "\n" for i in range(ADMIT_ARMS))
        ladds = "".join(dumps({"ladds_arm": f"l{i}", "refused": True, "reason": "r"}) + "\n" for i in range(LADDS_ARMS))
        shp = {"admitted": True, "rows": 12, "validated": 12, "implemented": 0, "other": 0, "reason": "all"}
        rf = {"admitted": False, "rows": 13, "validated": 12, "implemented": 0, "other": 1, "reason": "x"}
        probes_ = "".join(dumps({"gate_shape": f"s{i}", "release": shp, "validation": shp}) + "\n" for i in range(6)) + \
            "".join(dumps({"gate_refuse": f"r{i}", "release": rf, "validation": rf}) + "\n" for i in range(GATE_PROBES - 6))
        abi = dumps({"abi_release": True, "admitted": False, "reason": "transport input"}) + "\n"
        fin = dumps({"ok": True, "fp_profile": "strict", "failures": 0, "ladds_arms": LADDS_ARMS, "gate_probes": GATE_PROBES}) + "\n"
        good_out = arms + ladds + probes_ + abi + fin
        bad_outs = {"arm_admitted": good_out.replace('{"arm": "a3", "reason": "r", "refused": true}', '{"arm": "a3", "reason": "r", "refused": false}'),
                    "arm_refused_int": good_out.replace('{"arm": "a0", "reason": "r", "refused": true}', '{"arm": "a0", "reason": "r", "refused": 1}'),
                    "ladds_admitted": good_out.replace('{"ladds_arm": "l7", "reason": "r", "refused": true}', '{"ladds_arm": "l7", "reason": "r", "refused": false}'),
                    "arm_missing": good_out.replace(dumps({"arm": "a8", "refused": True, "reason": "r"}) + "\n", ""),
                    "refuse_admitted": good_out.replace(dumps({"gate_refuse": "r0", "release": rf, "validation": rf}),
                                                        dumps({"gate_refuse": "r0", "release": dict(rf, admitted=True), "validation": rf})),
                    "final_failures_bool": good_out.replace('"failures": 0', '"failures": false'),
                    "abi_admitted": good_out.replace('"admitted": false, "reason": "transport input"', '"admitted": true, "reason": "transport input"'),
                    "strict_shape_refused": good_out.replace(dumps({"gate_shape": "s2", "release": shp, "validation": shp}),
                                                             dumps({"gate_shape": "s2", "release": dict(shp, admitted=False), "validation": shp}))}
        acc = [k for k, txt in bad_outs.items() if judge_admit_unit(0, txt, "strict")[0]]
        changed = [k for k, txt in bad_outs.items() if txt == good_out]
        probe("admit_unit_judge_unfixtured_arm_admission", judge_admit_unit(0, good_out, "strict")[0] is True and not acc
              and not changed and not judge_admit_unit(1, good_out, "strict")[0], {"accepted": acc, "unchanged": changed})
        pshp = dict(shp, admitted=False, validated=0, implemented=12)
        prod_out = good_out.replace(dumps(shp), dumps(pshp)).replace('"fp_profile": "strict"', '"fp_profile": "prod"')
        prod_out = prod_out.replace('"validation": ' + dumps(pshp), '"validation": ' + dumps(dict(pshp, admitted=True)))
        leak_out = prod_out.replace(dumps({"gate_shape": "s1", "release": pshp, "validation": dict(pshp, admitted=True)}),
                                    dumps({"gate_shape": "s1", "release": dict(pshp, admitted=True, validated=12, implemented=0),
                                           "validation": dict(pshp, admitted=True)}))
        probe("admit_unit_judge_prod_leak", judge_admit_unit(0, prod_out, "prod")[0] is True and leak_out != prod_out
              and not judge_admit_unit(0, leak_out, "prod")[0] and not judge_admit_unit(0, good_out, "prod")[0],
              {"prod": judge_admit_unit(0, prod_out, "prod")[1]})
        # 6b. A1 (Pass-1): bool/float counts, release row census, malformed / duplicate-key / non-finite lines
        s0s = dumps({"gate_shape": "s0", "release": shp, "validation": shp})
        p0s = dumps({"gate_shape": "s0", "release": pshp, "validation": dict(pshp, admitted=True)})
        sfin = dumps({"ok": True, "fp_profile": "strict", "failures": 0, "ladds_arms": LADDS_ARMS, "gate_probes": GATE_PROBES})
        pfin = sfin.replace('"fp_profile": "strict"', '"fp_profile": "prod"')

        def s_shape(**kw):
            return good_out.replace(s0s, dumps({"gate_shape": "s0", "release": dict(shp, **kw), "validation": shp}))

        def p_shape(**kw):
            return prod_out.replace(p0s, dumps({"gate_shape": "s0", "release": dict(pshp, **kw), "validation": dict(pshp, admitted=True)}))
        a1_strict = {"strict_implemented_false": s_shape(implemented=False),
                     "strict_rows_bool": s_shape(rows=True, validated=True, implemented=False),
                     "strict_rows_float": s_shape(rows=12.0, validated=12.0),
                     "strict_rows_11": s_shape(rows=11, validated=11),
                     "strict_validated_short": s_shape(validated=11, other=1),
                     "strict_rows_missing": s_shape(rows=None),
                     "strict_release_not_object": good_out.replace(s0s, dumps({"gate_shape": "s0", "release": [], "validation": shp})),
                     "ladds_arms_float": good_out.replace(sfin, sfin.replace('"ladds_arms": 18', '"ladds_arms": 18.0')),
                     "gate_probes_float": good_out.replace(sfin, sfin.replace('"gate_probes": 34', '"gate_probes": 34.0')),
                     "ladds_arms_bool_like": good_out.replace(sfin, sfin.replace('"ladds_arms": 18', '"ladds_arms": true')),
                     "dup_key_line": '{"ok":false,"ok":true}\n' + good_out,
                     "nonfinite_line": '{"arm": "x", "refused": true, "v": 1e309}\n' + good_out,
                     "nan_line": '{"arm": "x", "refused": NaN}\n' + good_out,
                     "malformed_line": "{corrupt\n" + good_out,
                     "trailing_garbage_line": good_out + '{"arm": "a0", "refused": true} x\n',
                     "unknown_record": '{"what": 1}\n' + good_out,
                     "second_final": good_out + sfin.replace('"failures": 0', '"failures": 1') + "\n"}
        a1_prod = {"prod_validated_false": p_shape(validated=False),
                   "prod_implemented_short": p_shape(implemented=11, other=1),
                   "prod_rows_bool": p_shape(rows=True, implemented=True),
                   "prod_rows_float": p_shape(rows=12.0, implemented=12.0),
                   "prod_rows_1": p_shape(rows=1, implemented=1),
                   "prod_ladds_float": prod_out.replace(pfin, pfin.replace('"ladds_arms": 18', '"ladds_arms": 18.0'))}
        acc = [k for k, txt in a1_strict.items() if judge_admit_unit(0, txt, "strict")[0]]
        acc += [k for k, txt in a1_prod.items() if judge_admit_unit(0, txt, "prod")[0]]
        unchanged = [k for k, txt in a1_strict.items() if txt == good_out] + [k for k, txt in a1_prod.items() if txt == prod_out]
        probe("admit_unit_judge_a1_strict_types_and_parse_errors", not acc and not unchanged
              and judge_admit_unit(0, good_out, "strict")[0] is True and judge_admit_unit(0, prod_out, "prod")[0] is True
              and judge_admit_unit(0, "cuda note: no json here\n" + good_out, "strict")[0] is True,
              {"accepted": acc, "unchanged": unchanged})
        # 7. capsule judge
        spec = DECKS["ds_nest"]
        cr = {"fp_profile": "prod", "ok": True, "loaded": True, "admitted": True, "reason": "", "terms": SPH, "ladds": 1, "kspher": 1,
              "gate_release": {"admitted": False, "validated": 0}, "gate_validation": {"admitted": True}}
        cbad = {"terms": dict(cr, terms=FULL), "ladds_bool": dict(cr, ladds=True), "m1_refused": dict(cr, admitted=False),
                "prod_rel_admitted": dict(cr, gate_release={"admitted": True, "validated": 0}),
                "prod_validated_rows": dict(cr, gate_release={"admitted": False, "validated": 3}),
                "val_refused": dict(cr, gate_validation={"admitted": False}), "ok_int": dict(cr, ok=1), "profile": dict(cr, fp_profile="strict")}
        acc = [k for k, d in cbad.items() if judge_capsule(d, spec, "prod")[0]]
        probe("capsule_judge", judge_capsule(cr, spec, "prod")[0] is True and not acc, {"accepted": acc})
        # 8. PTX counting: stdout only, rc checked
        cases = {"zero": (0, "", True, 0), "one": (0, "PTX file    1: x.sm_61.ptx\n", False, 1),
                 "two": (0, "ELF file    1: a.sm_61.cubin\nPTX file    1: a\nPTX file    2: b\n", False, 2),
                 "malformed_line": (0, "ELF file 1\n", False, None), "fatal_on_stderr": (0, "", False, None),
                 "rc1": (1, "", False, None),
                 "rc255": (255, "", False, None), "info_on_stdout_not_line_start": (0, "cuobjdump info : No PTX file found\n", True, 0)}
        bad = [k for k, (rc_, so, ok_, n_) in cases.items()
               if count_ptx(rc_, so, "cuobjdump fatal : bad file\n" if k == "fatal_on_stderr" else "") != (ok_, n_)]
        probe("ptx_counter_stdout_rc", not bad, {"bad": bad})
        # 9. check_features tampering on a copy of this checkout's two files
        cfp = os.path.join(root, "tests", "m1a", "check_features.py")
        ygood, cgood = open(os.path.join(root, "features.yaml")).read(), open(os.path.join(root, "src", "abi", "gate.cpp")).read()
        tampers = {"prod_cap_inverted": (ygood, cgood.replace("kValidatedCap = FeatureStatus::GpuImplemented;  // prod",
                                                              "kValidatedCap = FeatureStatus::GpuValidated;  // prod")),
                   "row_status_bypass": (ygood, cgood.replace("return r.status == FeatureStatus::GpuValidated ? kValidatedCap : r.status;",
                                                              "return r.status;")),
                   "second_prod_conditional": (ygood, cgood.replace("namespace {\n", "namespace {\n#ifdef SWG_FP_PROFILE_PROD\n#endif\n", 1)),
                   "yaml_row_flipped": (ygood.replace("value: PROPSC=2, status: gpu-validated", "value: PROPSC=2, status: gpu-implemented"), cgood),
                   "scope_removed": (ygood.replace("validated_scope:\n  fp_profile: strict\n", "validated_scopeX:\n  fp_profile: strict\n"), cgood),
                   "scope_prod": (ygood.replace("  fp_profile: strict\n", "  fp_profile: prod\n"), cgood),
                   "scope_dup_key": (ygood.replace("  fp_profile: strict\n", "  fp_profile: strict\n  fp_profile: strict\n"), cgood),
                   "krows_macro_row": (ygood, cgood.replace('    {"grid.type", "regular", FeatureStatus::GpuValidated},\n',
                                                            '    {"grid.type", "regular", FeatureStatus::GpuValidated},\n'
                                                            '    {FOO, BAR, FeatureStatus::GpuValidated},\n', 1)),
                   "krows_two_rows_one_line": (ygood, cgood.replace('    {"grid.oned", "0", FeatureStatus::GpuValidated},\n',
                                                                    '    {"grid.oned", "0", FeatureStatus::GpuValidated}, {"x", "y", FeatureStatus::CpuOnly},\n', 1)),
                   "krows_unknown_status": (ygood, cgood.replace('{"grid.oned", "0", FeatureStatus::GpuValidated}',
                                                                 '{"grid.oned", "0", FeatureStatus::Bogus}', 1)),
                   "scope_arch_removed": (ygood.replace("  arch: sm_61\n", ""), cgood),
                   "scope_arch_empty": (ygood.replace("  arch: sm_61\n", "  arch:\n"), cgood)}

        def cf(y, c):
            d = os.path.join(tmp, "cf")
            if os.path.isdir(d):
                shutil.rmtree(d)
            wr(os.path.join(d, "features.yaml"), y)
            wr(os.path.join(d, "src", "abi", "gate.cpp"), c)
            return sh([sys.executable, "-I", cfp, d], timeout=60)[0]
        unchanged = [k for k, (y, c) in tampers.items() if y == ygood and c == cgood]
        acc = [k for k, (y, c) in tampers.items() if cf(y, c) == 0]
        probe("check_features_tampering", cf(ygood, cgood) == 0 and not acc and not unchanged, {"accepted": acc, "unchanged": unchanged})
        # 10. scorer census: a missing deck check and an extra check both fail; ctest needs the exact required inventory
        w10, o10 = os.path.join(tmp, "s10", "work"), os.path.join(tmp, "s10", "out")
        os.makedirs(o10)
        wr(os.path.join(w10, "steps.jsonl"), dumps({"step": "selftest", "sha": sha, "rc": 0}) + "\n")
        t10 = T(argparse.Namespace(root=root, work=w10, serial="", step="features", sha=sha))
        t10.check("rows_scope_cap_22_strict", True, {})
        t10.check("bogus_extra", True, {})
        t10.finish()
        g = score(root, w10, o10, sha, "0", os.path.join(tmp, "noserial"), quiet=True)
        cen = g["checks"]["census.ap_exact"]["ev"]
        probe("census_exact_missing_and_extra_fail", g["pass"] is False and "features.bogus_extra" in cen["extra"]
              and "deck_refrac.strict_cuda.record" in cen["missing"] and g["checks"]["census.ap_exact"]["ok"] is False, cen["extra"])
        def cs_log(names, total=None, status="Passed", summary=None):
            n = len(names) if total is None else total
            body = "".join(f"{i + 1:>2}/{n} Test {'#' + str(i + 1):>3}: {nm} {'.' * max(3, 40 - len(nm))}   {status}    0.01 sec\n"
                           for i, nm in enumerate(names))
            summ = f"100% tests passed out of {n}" if summary is None else summary
            return f"Test project /x\n{body}\n{summ}\n\nTotal Test time (real) =   1.00 sec\n"
        cpu_n, cuda_n = list(CTEST_REQUIRED["ctest_cpu"]), list(CTEST_REQUIRED["ctest_cuda"])
        cs_good = {"cpu_26": ("ctest_cpu", cs_log(cpu_n)), "cuda_27": ("ctest_cuda", cs_log(cuda_n)),
                   "cpu_grown_27": ("ctest_cpu", cs_log(cpu_n + ["new_test"])),
                   "cuda_zero_failed_form": ("ctest_cuda", cs_log(cuda_n, summary="100% tests passed, 0 tests failed out of 27"))}
        cs_rej = {"old_20": ("ctest_cpu", cs_log(cpu_n[:20])),
                  "cuda_log_as_cpu_ok_but_cpu_as_cuda": ("ctest_cuda", cs_log(cpu_n)),
                  "missing_speed_a1": ("ctest_cuda", cs_log([n for n in cuda_n if n != "m1pos_speed_a1"] + ["other"])),
                  "missing_unval_arch": ("ctest_cpu", cs_log([n for n in cpu_n if n != "m1pos_admit_unval_arch"] + ["x"])),
                  "missing_nodiscard": ("ctest_cuda", cs_log([n for n in cuda_n if n != "m1pos_materialize_nodiscard"] + ["x"])),
                  "missing_tsession_prod": ("ctest_cpu", cs_log([n for n in cpu_n if n != "tsession_release_no_env_swgcore_prod"] + ["x"])),
                  "missing_tsession": ("ctest_cuda", cs_log([n for n in cuda_n if n != "tsession_release_no_env_swgcore"] + ["x"])),
                  "duplicate_name": ("ctest_cpu", cs_log(cpu_n[:-1] + [cpu_n[0]])),
                  "summary_only": ("ctest_cpu", "100% tests passed out of 26\n"),
                  "fewer_results_than_total": ("ctest_cpu", cs_log(cpu_n, total=27, summary="100% tests passed out of 27")),
                  "fail": ("ctest_cpu", cs_log(cpu_n, summary="96% tests passed, 1 tests failed out of 26")),
                  "none": ("ctest_cpu", ""),
                  "failed_marker": ("ctest_cpu", cs_log(cpu_n) + "The following tests FAILED:\n  1 - bad\n"),
                  "failed_word": ("ctest_cpu", cs_log(cpu_n, status="***Failed")),
                  "not_run": ("ctest_cpu", cs_log(cpu_n, status="***Not Run")),
                  "two_summaries": ("ctest_cpu", cs_log(cpu_n) + "100% tests passed out of 26\n"),
                  "unanchored": ("ctest_cpu", cs_log(cpu_n, summary="junk 100% tests passed out of 26")),
                  "pct_99": ("ctest_cpu", cs_log(cpu_n, summary="99% tests passed, 0 tests failed out of 26")),
                  "unknown_step": ("ctest_hip", cs_log(cuda_n))}
        cs_bad = [k for k, (st, txt) in cs_rej.items() if ctest_summary(txt, st)[0] is not False]
        cs_nok = [k for k, (st, txt) in cs_good.items() if ctest_summary(txt, st)[0] is not True]
        probe("ctest_inventory_exact_names", not cs_bad and not cs_nok, {"accepted": cs_bad, "rejected_good": cs_nok})
        # 11. audit_release.json: ok true AND failures == [] (A3)
        aacc = []
        for k, txt in {"failures_nonempty": dumps({"ok": True, "failures": ["fake"]}), "failures_missing": dumps({"ok": True}),
                       "failures_str": dumps({"ok": True, "failures": ""}), "ok_int": dumps({"ok": 1, "failures": []}),
                       "ok_false": dumps({"ok": False, "failures": []})}.items():
            wr(os.path.join(w10, "audit_release.json"), txt)
            if score(root, w10, o10, sha, "0", os.path.join(tmp, "noserial"), quiet=True)["checks"]["audit_release.ok_zero_ptx_spills_mutants"]["ok"]:
                aacc.append(k)
        wr(os.path.join(w10, "audit_release.json"), dumps({"ok": True, "failures": []}))
        actrl = score(root, w10, o10, sha, "0", os.path.join(tmp, "noserial"), quiet=True)["checks"]["audit_release.ok_zero_ptx_spills_mutants"]["ok"]
        probe("audit_release_ok_and_no_failures", actrl is True and not aacc, {"accepted": aacc})
        # 12. kv_file: empty key, duplicate key, missing separator rejected; control parsed
        kacc = []
        for k, txt in {"empty_key": "exe_sha256: abc\n: val\n", "dup": "a: 1\na: 2\n", "no_sep": "a 1\n", "ctrl": "a: 1\x01\n"}.items():
            wr(os.path.join(tmp, "kv.txt"), txt)
            try:
                kv_file(os.path.join(tmp, "kv.txt"))
                kacc.append(k)
            except ValueError:
                pass
        wr(os.path.join(tmp, "kv.txt"), "# c\nexe_sha256: abc\n")
        probe("kv_file_strict", not kacc and kv_file(os.path.join(tmp, "kv.txt")) == {"exe_sha256": "abc"}, {"accepted": kacc})
        # 13. step_features: three exact profiles incl. strict_unvalidated_arch, real ints, cmake_checked is True
        fgood = {"status_counts": {"gpu-validated": 22}, "cmake_checked": True,
                 "effective_status_counts": {"strict": {"gpu-validated": 22}, "prod": {"gpu-implemented": 22},
                                             "strict_unvalidated_arch": {"gpu-implemented": 22}}}

        def eff(**kw):
            e = dict(fgood["effective_status_counts"])
            for k, v in kw.items():
                if v is None:
                    e.pop(k)
                else:
                    e[k] = v
            return dict(fgood, effective_status_counts=e)
        facc = [k for k, d in {"float": dict(fgood, status_counts={"gpu-validated": 22.0}),
                               "eff_float": eff(strict={"gpu-validated": 22.0}),
                               "eff_prod_float": eff(prod={"gpu-implemented": 22.0}),
                               "bool": dict(fgood, status_counts={"gpu-validated": True}),
                               "21": dict(fgood, status_counts={"gpu-validated": 21}),
                               "eff_missing": {"status_counts": {"gpu-validated": 22}, "cmake_checked": True},
                               "unval_arch_missing": eff(strict_unvalidated_arch=None),
                               "unval_arch_validated": eff(strict_unvalidated_arch={"gpu-validated": 22}),
                               "unval_arch_21": eff(strict_unvalidated_arch={"gpu-implemented": 21}),
                               "unval_arch_float": eff(strict_unvalidated_arch={"gpu-implemented": 22.0}),
                               "unval_arch_bool": eff(strict_unvalidated_arch={"gpu-implemented": True}),
                               "unval_arch_extra_status": eff(strict_unvalidated_arch={"gpu-implemented": 22, "cpu-only": 0}),
                               "unval_arch_list": eff(strict_unvalidated_arch=[22]),
                               "extra_profile": eff(hip={"gpu-implemented": 22}),
                               "prod_missing": eff(prod=None),
                               "cmake_checked_false": dict(fgood, cmake_checked=False),
                               "cmake_checked_int": dict(fgood, cmake_checked=1),
                               "cmake_checked_str": dict(fgood, cmake_checked="true"),
                               "cmake_checked_missing": {k: v for k, v in fgood.items() if k != "cmake_checked"}}.items()
                if features_counts_ok(d)]
        probe("features_counts_strict_int", features_counts_ok(fgood) is True and not facc, {"accepted": facc})
    nf = sum(1 for _, ok in res if not ok)
    print(json.dumps({"selftest": True, "probes": len(res), "failed": nf}))
    return nf


# --------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root")
    ap.add_argument("--work")
    ap.add_argument("--out")
    ap.add_argument("--serial", default="")
    ap.add_argument("--sha")
    ap.add_argument("--dirty")
    ap.add_argument("--step")
    ap.add_argument("--score", action="store_true")
    ap.add_argument("--verify-gate")
    ap.add_argument("--step-ok-valid")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return 1 if selftest() else 0
    if a.verify_gate:
        ok, why = verify_gate(a.verify_gate, a.sha)
        print(f"[{LANE}] verify-gate: {why}")
        return 0 if ok else 1
    if a.step_ok_valid:
        try:
            st = read_steps(a.work, a.sha)
        except (OSError, ValueError):
            return 1
        return 0 if step_ok_valid(a.work, a.step_ok_valid, a.sha, st) else 1
    if a.score:
        score(os.path.realpath(a.root), os.path.realpath(a.work), os.path.realpath(a.out), a.sha, a.dirty, a.serial)
        return 0  # the verdict is gate.json, re-verified by --verify-gate
    t = T(a)
    if a.step.startswith("deck_") and a.step[5:] in DECKS:
        try:
            step_deck(t, a.step[5:])
        except Exception as ex:  # a crash fails the step (its checks are incomplete -> census) and is recorded
            t.check("crash", False, {"error": f"{type(ex).__name__}: {ex}"})
    elif a.step in STEP_FNS:
        try:
            STEP_FNS[a.step](t)
        except Exception as ex:
            t.check("crash", False, {"error": f"{type(ex).__name__}: {ex}"})
    else:
        print(f"unknown step {a.step}", file=sys.stderr)
        return 2
    return 0 if t.finish() else 1


if __name__ == "__main__":
    sys.exit(main())
