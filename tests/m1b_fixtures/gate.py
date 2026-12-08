#!/usr/bin/env python3
"""Case driver of the lane-m1b-fixtures gate (called by scripts/gate_m1b_fixtures.sh; CPU only).

  gate.py --root G --cpus 4,5,10,11 [--resume [--plan-only]] [--keep] [--cases a,b] [--steps parity,census,canary,audit]
  gate.py --binding                      (print the snapshot binding of this checkout + oracle builds as JSON)
  gate.py --write-census G               (write the compact per-deck witness census tests/cases/m1b_*/census.json)

One case per CPU (no more processes than CPUs); per case: generate -> check -> delete, so that the case's scratch is gone
before the next case starts on that CPU.  Scratch lives below G/runs/<case>/ only and is removed by exact path.

EVIDENCE, NOT FLAGS (lane m1b-fixtures Pass 1 finding 3).  Every step writes the raw observations it made to small JSONs
(G/parity, G/census, G/canary, G/audit, G/negatives); a verdict is never read back from a cached `ok`: validate_case() and
validate_negatives() RE-DERIVE it from those files (exit codes, verdict fields, output hashes against the manifest,
witness minima against expect.json, executable hashes against the binding, the committed witness census).  Every record
is bound to the snapshot: binding() = commit + sha256 of every oracle executable, generated patch, deck directory and gate
tool; G/done/<case>.json carries the binding hash.  --resume re-runs every case whose evidence does not validate under the
CURRENT binding (missing / tampered / failed / stale), never trusting a previous run; --plan-only prints that plan.
IDENTITY AND COMPLETENESS (Pass 2 finding 3): every report must name THIS case (parity reports also this deck's
deck_sha256), every parity mode must carry a complete, consistent per-file map (every reference output of the deck's
manifest with its reference hash, all equal, = files_compared, no missing / extra), the access audit must be reconciled
with its raw trace, and the audit / corrupt-stream negatives must be EXACTLY the pre-registered sets
(AUDIT_NEG_REQUIRED, corrupt_sp.REQUIRED_MODES) -- a report copied from another deck or a thinned set re-runs the case.
EXACT SETS AND STATUS (Pass 3 F3): every parity files map holds EXACTLY the manifest's reference outputs + ALWAYS_WRITTEN
(PRINT masked), every recorded run_ok agrees with its status / exit code / iteration count, and the corrupt-stream report
holds exactly corrupt_sp.ALL_MODES with exactly CORRUPT_APPLICABLE applicable (derived and reported `applicable_modes`).

Steps (pre-registered in dev-record, scripts/gate_m1b_fixtures.sh):
  parity   oracle/tools/parity.py --srcphase: inst == serial byte for byte with savepoints OFF, ON (default selection,
           deterministic twice) and SRC (SWG_SP_SRCPHASE=1); base records of SRC == ON; ON has no sub-source record
           (srccensus --absent); the ON file must FAIL the sub-source census for the intended reason
  census   inst run with a dense selection + SWG_SP_SRCPHASE=1: tests/m1b_fixtures/srccensus.py against
           tests/m1b_fixtures/expect.json (exact record schema, finiteness, mandatory identity, MWCAP applicability,
           witnesses) and equal to the committed tests/cases/<case>/census.json; corrupt-stream negatives on CORRUPT_CASE
  canary   q2poison / q3poison (and q1one / q1zero on ISURF=0 decks): every output byte-identical to the manifest's
           serial reference (decision L0021 poisoning canaries)
  audit    audit variant WITH code addresses (SWG_AUDIT_PC=1) + tools/audit/conflicts.py + audit_check.py (per-access
           quirk sites); injected-defect negatives (audit_negatives.py) on AUDIT_NEG decks (new decks only)
Negatives (once): parity mutants killed for the intended reason, m1a_refrac backward compatibility, SWG_SP_SRCPHASE parser
cases (fail closed, exit 97, with and without a savepoint file), cold all-calm IWCAP=7 control (no unassigned moment).
"""
import argparse, glob, hashlib, json, os, re, shutil, subprocess, sys, threading, time
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "oracle", "tools"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import caseman  # noqa: E402
from parity import defined_sha  # noqa: E402  (Q1-defined savepoint hash)
from corrupt_sp import REQUIRED_MODES as CORRUPT_REQUIRED  # noqa: E402  (census corrupt-stream negatives, exact set)
from corrupt_sp import ALL_MODES as CORRUPT_ALL  # noqa: E402  (every registered corrupt-stream negative, exact key set)

PY = os.environ.get("SWG_PY", sys.executable)
NEW = ["m1b_sbot", "m1b_surf", "m1b_spherical", "m1b_wind_cap", "m1b_nl_triad", "m1b_nl_triad_lta",
       "m1b_roi_surfspot_a", "m1b_roi_surfspot_b"]
REG = ["refrac", "haringvliet01", "canairy_parent"]
CONTROL = "m1b_wcap_calm"                                                 # cold all-calm IWCAP=7 (finding 5)
VARIANTS = ["serial", "inst", "mutant", "mutsrc", "q2poison", "q3poison", "q1one", "q1zero", "audit"]
ISURF0 = {"m1b_sbot", "m1b_spherical", "m1b_wind_cap", "refrac"}          # Q1 canaries apply
CENSUS_ENV = {"SWG_SP_FILE": "sp.swgsp", "SWG_SP_SRCPHASE": "1", "SWG_SP_ITERSTATE": "all", "SWG_SP_VISIT": "all",
              "SWG_SP_EVERY": "37,1", "SWG_SP_PT_ITERS": "1:3", "SWG_SP_PT_SWEEPS": "all"}
CENSUS_ENV_REG = dict(CENSUS_ENV, SWG_SP_EVERY="97,1", SWG_SP_PT_ITERS="1:2")   # big regression decks: sparser
CENSUS_ENV_CASE = {"canairy_parent": dict(CENSUS_ENV_REG, SWG_SP_ITERSTATE="1:2", SWG_SP_EVERY="499,1"),  # AC2 = 204 MB
                   # m1b_surf: + the beach tasks whose SINTGRL takes the EMAX branch in iteration 1 (dense trace of
                   # iterations 1-2: 9 of 14400 tasks, all at ix = 57; sweep 1 (57,5) (57,31), sweep 4 (57,1))
                   "m1b_surf": dict(CENSUS_ENV, SWG_SP_POINTS="57,5;57,1;57,31")}
CENSUS_ENV_CASE[CONTROL] = CENSUS_ENV
CORRUPT_CASE = "m1b_nl_triad_lta"          # census corrupt-stream negatives (QTL2, SWMATR, HSAC0, HSAC1, STPC sweep, dup SWMATR)
# EXACT applicable set of the corrupt-stream negatives per deck (Pass 3 F3): the report's negatives must be exactly
# corrupt_sp.ALL_MODES, the applicable ones (derived AND reported `applicable_modes`) exactly this set, the rest {applicable: false}
CORRUPT_APPLICABLE = {CORRUPT_CASE: frozenset(CORRUPT_REQUIRED)}           # drop-mwcapdef: no MWCAP stage on this deck
# outputs every normal SWAN run writes besides the deck's reference outputs (manifest volatile_outputs; PRINT is compared
# with its time-stamp line masked).  Errfile is NOT expected: SWAN writes it only on an error.
ALWAYS_WRITTEN = ("PRINT", "norm_end", "swaninit")
AUDIT_NEG = {"m1b_spherical": "m1b_surf", "m1b_wind_cap": None}          # audit negatives (+ Cartesian replay deck)
# EXACT pre-registered set of audit negatives per deck (tests/m1b_fixtures/audit_negatives.py; Pass 2 finding 3: an
# evidence file that omits any of them -- or adds an unregistered one -- fails)
_AN_ALL = ("empty-conflict-set", "swcap-actot-raw", "swcap-actot-raw-site", "site-count-mismatch", "drop-ac2-raw",
           "drop-ac2-raw-consistent")
AUDIT_NEG_REQUIRED = {"m1b_spherical": frozenset(_AN_ALL + ("action-cad-raw", "action-cad-raw-site", "q3-on-cartesian",
                                                            "q3-raw-site-no-bins", "q3-raw-entry-no-bins", "dspher-cas-waw",
                                                            "dspher-cas-waw-site")),
                      "m1b_wind_cap": frozenset(_AN_ALL)}
PARITY_ARGS = {"haringvliet01": ["--lean"],
               "canairy_parent": ["--lean", "--sel", "SWG_SP_SWEEPSTATE=1:1", "--sel", "SWG_SP_ITERSTATE=1:1",
                                  "--sel", "SWG_SP_EVERY=997,7"]}
# scratch estimate per case [MB] (sampled true peaks of the heaviest step + 10 %) for the disk-budget scheduler
EST_MB = {"canairy_parent": 2220, "refrac": 1330, "m1b_nl_triad_lta": 1150, "haringvliet01": 960,
          "m1b_roi_surfspot_a": 860, "m1b_roi_surfspot_b": 860, "m1b_surf": 760, "m1b_nl_triad": 580,
          "m1b_wind_cap": 490, "m1b_sbot": 380, "m1b_spherical": 330}
EST_DEFAULT_MB = 1500
BUDGET_MB = 2800            # sum of the estimates of the running cases (pre-registered peak: <= 3072 MB measured)
AUDIT_ITERS = {"m1b_wind_cap": "1:3"}                                           # PRECOR switch + one steady iteration
VOLATILE_PRINT = b"Execution started at"
SRCPHASE_MSG = r"SWGSP: SWG_SP_SRCPHASE must be exactly 0 or 1"
DISABLED_NOTE = "no sub-source record at all (SWG_SP_SRCPHASE off?)"


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def census_env(c):
    return CENSUS_ENV_CASE.get(c, CENSUS_ENV if c in NEW else CENSUS_ENV_REG)


def jload(p):
    try:
        return json.load(open(p))
    except (OSError, ValueError):
        return None


# ------------------------------------------------------------------ snapshot binding
def binding():
    """commit + every input that decides a result: oracle executables, generated patches, deck directories, gate tools"""
    rel = lambda p: os.path.relpath(p, ROOT)
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    exe = {v: (sha(os.path.join(ROOT, "oracle", "build", v, "swan.exe"))
               if os.path.exists(os.path.join(ROOT, "oracle", "build", v, "swan.exe")) else None) for v in VARIANTS}
    patches = {rel(p): sha(p) for p in sorted(glob.glob(os.path.join(ROOT, "oracle", "patches", "*.patch"))
                                                + glob.glob(os.path.join(ROOT, "oracle", "tools", "mutant", "*.patch"))
                                                + glob.glob(os.path.join(ROOT, "oracle", "tools", "canary", "*.patch")))}
    decks = {}
    for c in NEW + REG + [CONTROL, "m1a_refrac"]:
        h = hashlib.sha256()
        for p in sorted(glob.glob(os.path.join(ROOT, "tests", "cases", c, "*"))):
            if os.path.basename(p) == "census.json":     # the committed witness census is compared, not an input
                continue
            h.update(rel(p).encode() + b"\0" + sha(p).encode())
        decks[c] = h.hexdigest()
    tools = {rel(p): sha(p) for p in sorted(glob.glob(os.path.join(ROOT, "tests", "m1b_fixtures", "*.py"))
                                              + glob.glob(os.path.join(ROOT, "tests", "m1b_fixtures", "*.json"))
                                              + [os.path.join(ROOT, f) for f in (
                                                  "oracle/tools/parity.py", "oracle/tools/caseman.py",
                                                  "oracle/tools/instrument.py", "oracle/tools/swgsp.ftn90",
                                                  "oracle/tools/build_variant.sh", "scripts/build_oracle.sh",
                                                  "scripts/run_case.sh", "scripts/gate_m1b_fixtures.sh",
                                                  "tools/audit/conflicts.py", "tools/swgio/swgsp.py")])}
    b = {"commit": commit, "exe_sha256": exe, "patches": patches, "decks": decks, "tools": tools}
    b["sha"] = hashlib.sha256(json.dumps(b, sort_keys=True).encode()).hexdigest()
    return b


# ------------------------------------------------------------------ evidence helpers
def run_evidence(run):
    """raw observations of one run_case.sh run (run.json) kept after its directory is deleted"""
    return {"status": run.get("status"), "exit_code": run.get("exit_code"), "exe_sha256": run.get("exe_sha256"),
            "norm_end": run.get("norm_end"), "iterations": run.get("iterations"),
            "outputs": {f: v.get("sha256") for f, v in (run.get("outputs") or {}).items()}}


def outputs_equal_reference(case, ev):
    m = caseman.manifest(case)
    ref = m["reference"]["outputs"]
    return bool(ref) and all((ev.get("outputs") or {}).get(f) == h for f, h in ref.items())


def print_sha(path):
    if not os.path.exists(path):
        return None
    return hashlib.sha256(b"\n".join(l for l in open(path, "rb").read().split(b"\n") if VOLATILE_PRINT not in l)).hexdigest()


def compact_census(g, c):
    """deterministic witness census of one deck (committed as tests/cases/<case>/census.json)"""
    cj, aj = jload(os.path.join(g, "census", f"{c}.json")) or {}, jload(os.path.join(g, "audit", f"{c}.json")) or {}
    env = census_env(c)
    out = {"_doc": "compact branch-witness census of the sub-source savepoints (tests/m1b_fixtures/srccensus.py) and the "
                   "access audit (tests/m1b_fixtures/audit_check.py) of this deck; regenerated by "
                   "`tests/m1b_fixtures/gate.py --write-census <gate root>`, compared field by field by the gate",
           "case": c, "census_selection": env,
           "census": {k: cj.get(k) for k in ("records", "psel_tasks", "stage_tasks", "subsource_records", "witnesses",
                                             "options_per_iteration", "triad_ursell_range", "KSPHER")}}
    if c in NEW:
        out["audit"] = {"window_iterations": aj.get("window_iterations"), "tasks": aj.get("tasks"), "entries": aj.get("entries"),
                        "quirk_hazards": aj.get("quirk_hazards"),
                        "quirk_sites": {k: {"sites": v.get("sites"), "accesses": v.get("site_accesses")}
                                        for k, v in (aj.get("quirk_site_check") or {}).items()},
                        "visit_kinds_total": aj.get("visit_kinds_total"), "static_summary": aj.get("static_summary")}
    return out


# ------------------------------------------------------------------ validation (re-derives every verdict)
def files_evidence(c, m, k, r, want_equal=True):
    """reasons why the per-file evidence of one parity mode is incomplete / inconsistent (Pass 2 finding 3): a non-empty
    `files` map that holds EVERY reference output of THIS deck's manifest with its reference hash, every file equal
    (want_equal) and consistent with outputs_equal / files_compared / missing / extra"""
    f = r.get("files")
    if not isinstance(f, dict) or not f:
        return [f"{c} [parity] mode {k}: per-file evidence (files map) missing"]
    R = []
    ref = m["reference"]["outputs"]
    want = expected_outputs(m)          # EXACT key set (Pass 3 F3): no missing (e.g. PRINT) and no unregistered output
    if set(f) != want:
        R.append(f"{c} [parity] mode {k}: files map != expected outputs of this deck (missing {sorted(want - set(f))[:4]}, "
                 f"unregistered {sorted(set(f) - want)[:4]})")
    absent = sorted(set(ref) - set(f))
    wrong = sorted(x for x in ref if x in f and (f[x] or {}).get("ref_sha256") != ref[x])
    if absent or wrong:
        R.append(f"{c} [parity] mode {k}: files map lacks reference outputs {absent[:3]} / reference hash of another deck {wrong[:3]}")
    if want_equal:
        uneq = sorted(x for x, v in f.items() if not (isinstance(v, dict) and v.get("equal") is True))
        if uneq:
            R.append(f"{c} [parity] mode {k}: files marked unequal {uneq[:4]} (outputs_equal {r.get('outputs_equal')})")
        if r.get("missing") != [] or r.get("extra") != [] or r.get("files_compared") != len(f):
            R.append(f"{c} [parity] mode {k}: files map inconsistent (missing {r.get('missing')}, extra {r.get('extra')}, "
                     f"files_compared {r.get('files_compared')} != {len(f)})")
    return R


def expected_outputs(m):
    """the exact compared-output key set of a parity mode: the manifest's reference outputs + ALWAYS_WRITTEN (which the
    manifest registers as volatile_outputs)"""
    return set(m["reference"]["outputs"]) | set(ALWAYS_WRITTEN)


def run_status(c, m, what, r):
    """a recorded run_ok must agree with the recorded run itself (Pass 3 F3): status ok, exit code 0 and the manifest's
    iteration count (parity.py status_ok); a run claiming run_ok with exit 97 or another iteration count fails"""
    if not (r.get("run_ok") is True and r.get("status") == "ok" and r.get("exit_code") == 0
            and r.get("iterations") == m["iterations"]):
        return [f"{c} [parity] {what}: run status contradicts run_ok (run_ok {r.get('run_ok')}, status {r.get('status')}, "
                f"exit_code {r.get('exit_code')}, iterations {r.get('iterations')} / manifest {m['iterations']})"]
    return []


def identity(c, m, d, what, tag, deck=False):
    """the evidence file's OWN case name (and deck hash) must be the target case's (Pass 2 finding 3)"""
    R = []
    if d.get("case") != c:
        R.append(f"{c} [{tag}] {what} belongs to case {d.get('case')!r}")
    if deck and d.get("deck_sha256") != m["deck_sha256"]:
        R.append(f"{c} [{tag}] {what} deck_sha256 {str(d.get('deck_sha256'))[:12]} != this deck {m['deck_sha256'][:12]}")
    return R


def validate_case(g, c, bsha, b=None):
    b = b or {}
    exe = b.get("exe_sha256") or {}
    R = []
    tag = "record"
    done = jload(os.path.join(g, "done", f"{c}.json"))
    if done is None:
        R.append(f"{c} [{tag}] done record missing")
    elif done.get("binding_sha") != bsha:
        R.append(f"{c} [{tag}] done record bound to another snapshot ({str(done.get('binding_sha'))[:12]} != {bsha[:12]})")
    m = caseman.manifest(c)
    if done is not None:
        R += identity(c, m, done, "done record", tag)
    # ---- parity
    tag = "parity"
    pj = jload(os.path.join(g, "parity", f"{c}.json"))
    if pj is None:
        R.append(f"{c} [{tag}] parity evidence missing (parity/{c}.json)")
    else:
        R += identity(c, m, pj, "parity report", tag, deck=True)
        if pj.get("verdict") != "PASS":
            R.append(f"{c} [{tag}] parity verdict {pj.get('verdict')}")
        modes = pj.get("modes") or {}
        if set(modes) != {"off", "on", "src"}:
            R.append(f"{c} [{tag}] parity modes {sorted(modes)} != off/on/src")
        R += run_status(c, m, "serial reference", pj.get("reference") or {})
        for k, r in modes.items():
            if r.get("verdict") != "PASS" or r.get("outputs_equal") is not True or r.get("run_ok") is not True:
                R.append(f"{c} [{tag}] parity mode {k} verdict {r.get('verdict')} outputs_equal {r.get('outputs_equal')}")
            R += run_status(c, m, f"mode {k}", r)
            R += files_evidence(c, m, k, r)
        refs = {k: {x: (v or {}).get("ref_sha256") for x, v in ((r or {}).get("files") or {}).items()} for k, r in modes.items()}
        if len({json.dumps(v, sort_keys=True) for v in refs.values()}) > 1:
            R.append(f"{c} [{tag}] parity modes disagree on the serial reference hashes (one reference run per report)")
        if (pj.get("reference") or {}).get("exe_sha256") != exe.get("serial") or \
           (pj.get("candidate") or {}).get("exe_sha256") != exe.get("inst"):
            R.append(f"{c} [{tag}] parity executables are not the bound serial / inst builds")
        det = (modes.get("on") or {}).get("determinism") or {}
        if not (det.get("identical_outside_undefined_oracle_values") and det.get("second_run_outputs_equal") is True):
            R.append(f"{c} [{tag}] ON savepoints not deterministic")
        bvo = (modes.get("src") or {}).get("base_records_vs_on") or {}
        if not (bvo.get("equal") is True and bvo.get("on_subsource_records") == 0 and (bvo.get("on_records") or 0) > 0
                and (bvo.get("src_subsource_records") or 0) > 0):
            R.append(f"{c} [{tag}] SRC base records != ON or sub-source records in ON ({bvo})")
        if "--lean" not in PARITY_ARGS.get(c, []):
            ab = jload(os.path.join(g, "census", f"{c}.absent.json"))
            if not (ab and ab.get("mode") == "absent" and ab.get("ok") is True and not ab.get("subsource_records")):
                R.append(f"{c} [{tag}] default-file absence evidence missing or failed")
            ds = jload(os.path.join(g, "census", f"{c}.disabled.json"))
            if not (ds and ds.get("ok") is False and DISABLED_NOTE in (ds.get("notes") or [])):
                R.append(f"{c} [{tag}] disabled-SRCPHASE census negative missing or not failed for the intended reason")
            for nm, x in (("absence evidence", ab), ("disabled-SRCPHASE census", ds)):
                if x:
                    R += identity(c, m, x, nm, tag)
    # ---- census
    tag = "census"
    cj = jload(os.path.join(g, "census", f"{c}.json"))
    ce = jload(os.path.join(g, "census", f"{c}.run.json"))
    if cj is None or ce is None:
        R.append(f"{c} [{tag}] census evidence missing")
    else:
        R += identity(c, m, cj, "SRC census report", tag)
        if cj.get("ok") is not True or cj.get("n_notes") != 0 or cj.get("notes"):
            R.append(f"{c} [{tag}] census FAIL ({(cj.get('notes') or [''])[:1]})")
        exp = (jload(os.path.join(ROOT, "tests", "m1b_fixtures", "expect.json")) or {}).get(c, {})
        low = {k: (cj.get("witnesses") or {}).get(k, 0) for k, v in exp.items() if not k.startswith("_")
               and (cj.get("witnesses") or {}).get(k, 0) < v}
        if not exp or low:
            R.append(f"{c} [{tag}] census witnesses below the pre-registered minimum {low}" if exp else f"{c} [{tag}] no expect.json entry")
        if not (ce.get("status") == "ok" and ce.get("exe_sha256") == exe.get("inst") and outputs_equal_reference(c, ce)):
            R.append(f"{c} [{tag}] census run not ok / not the bound inst / outputs != reference")
        if c in NEW:
            com = jload(os.path.join(ROOT, "tests", "cases", c, "census.json"))
            fresh = compact_census(g, c)
            if com is None:
                R.append(f"{c} [{tag}] committed witness census tests/cases/{c}/census.json missing")
            else:
                diff = sorted(k for k in set(com) | set(fresh) if k != "_doc" and com.get(k) != fresh.get(k))
                if diff:
                    R.append(f"{c} [{tag}] witness census differs from the committed tests/cases/{c}/census.json in {diff}")
        if c == CORRUPT_CASE:
            cr = jload(os.path.join(g, "census", f"{c}.corrupt.json")) or {}
            neg = cr.get("negatives") or {}
            app = {k for k, v in neg.items() if (v or {}).get("applicable")}
            want = CORRUPT_APPLICABLE[c]
            rep = list(cr.get("applicable_modes") or ())
            if not ((cr.get("control") or {}).get("ok") and cr.get("ok") is True and cr.get("case") == c
                    and sorted(cr.get("required_modes") or ()) == sorted(CORRUPT_REQUIRED)
                    and set(neg) == set(CORRUPT_ALL) and app == want and sorted(rep) == sorted(want)
                    and all(neg[k] == {"applicable": False} for k in set(neg) - app)
                    and all((neg[k] or {}).get("failed_for_intended_reason") is True for k in app)):
                R.append(f"{c} [{tag}] corrupt-stream negatives missing, unregistered or survived (exact sets: "
                         f"missing {sorted(set(CORRUPT_ALL) - set(neg))}, unregistered {sorted(set(neg) - set(CORRUPT_ALL))}, "
                         f"applicable {sorted(app)} / reported {sorted(rep)} != {sorted(want)})")
    # ---- canary
    tag = "canary"
    kj = jload(os.path.join(g, "canary", f"{c}.json"))
    if kj is None:
        R.append(f"{c} [{tag}] canary evidence missing")
    else:
        sp = (kj.get("serial") or {})
        want = ["q2poison", "q3poison"] + (["q1one", "q1zero"] if c in ISURF0 else [])
        if not (sp.get("status") == "ok" and sp.get("print_sha") and sp.get("exe_sha256") == exe.get("serial")):
            R.append(f"{c} [{tag}] canary serial run missing / not ok / not the bound serial")
        for v in want:
            ev = (kj.get("variants") or {}).get(v)
            if not ev:
                R.append(f"{c} [{tag}] canary {v} evidence missing")
                continue
            vol = set(m.get("volatile_outputs") or [])
            ref = m["reference"]["outputs"]
            diff = sorted(f for f in set(ref) | (set(ev.get("outputs") or {}) - vol) if (ev.get("outputs") or {}).get(f) != ref.get(f))
            if ev.get("status") != "ok" or diff or ev.get("print_sha") != sp.get("print_sha") or ev.get("exe_sha256") != exe.get(v):
                R.append(f"{c} [{tag}] canary {v} differs from serial ({diff[:3]}, print_equal={ev.get('print_sha') == sp.get('print_sha')})")
    # ---- audit (new decks)
    tag = "audit"
    if c in NEW:
        aj = jload(os.path.join(g, "audit", f"{c}.json"))
        ae = jload(os.path.join(g, "audit", f"{c}.run.json"))
        if aj is None or ae is None:
            R.append(f"{c} [{tag}] audit evidence missing")
        else:
            R += identity(c, m, aj, "audit report", tag)
            if not (aj.get("ok") is True and not aj.get("notes") and aj.get("unexplained") == [] and (aj.get("tasks") or 0) > 0
                    and (aj.get("entries") or 0) > 0 and aj.get("unclassified") == 0):
                R.append(f"{c} [{tag}] access audit FAIL ({(aj.get('notes') or [''])[:1]}, unexplained {len(aj.get('unexplained') or [])})")
            cov = aj.get("coverage") or {}
            if not (cov.get("raw_trace_reconciled") is True and cov.get("missing_from_set") == 0 and cov.get("not_in_trace") == 0
                    and cov.get("raw_entries") == cov.get("set_entries") == aj.get("entries")):
                R.append(f"{c} [{tag}] conflict set not reconciled with the raw audit trace ({cov})")
            if not (ae.get("status") == "ok" and ae.get("exe_sha256") == exe.get("audit") and outputs_equal_reference(c, ae)):
                R.append(f"{c} [{tag}] audit run not ok / not the bound audit build / outputs != reference")
            if c in AUDIT_NEG:
                an = jload(os.path.join(g, "audit", f"{c}.neg.json")) or {}
                need = AUDIT_NEG_REQUIRED[c]
                got = set(an.get("negatives") or {})
                if not (an.get("ok") is True and an.get("case") == c and (an.get("control") or {}).get("ok")
                        and (an.get("control_raw") or {}).get("ok") and got == need and set(an.get("applicable") or ()) == need
                        and all((v or {}).get("failed_for_intended_reason") for v in an["negatives"].values())):
                    R.append(f"{c} [{tag}] audit negatives missing or survived (required set: missing {sorted(need - got)}, "
                             f"unregistered {sorted(got - need)})")
    return not R, R


def validate_negatives(g, bsha, b=None):
    exe = (b or {}).get("exe_sha256") or {}
    R = []
    n = jload(os.path.join(g, "done", "_negatives.json"))
    if n is None:
        return False, ["negatives record missing"]
    if n.get("binding_sha") != bsha:
        R.append("negatives bound to another snapshot")
    # mutants: completed normally, FAIL parity because the bit-preserving outputs differ (the intended reason)
    for name, case, files in (("mutant", "refrac", ("swg_final.hot",)), ("mutsrc", "m1b_sbot", ("swg_final.hot", "m1b_sbot.mat"))):
        pj = jload(os.path.join(g, "parity", f"{case}.{name}.json"))
        if pj is None:
            R.append(f"{name}: parity evidence missing")
            continue
        modes = pj.get("modes") or {}
        ok = pj.get("verdict") == "FAIL" and set(modes) >= {"off", "on"} and (pj.get("candidate") or {}).get("exe_sha256") == exe.get(name)
        ok = ok and not identity(case, caseman.manifest(case), pj, "mutant parity report", "parity", deck=True) and \
            not any(files_evidence(case, caseman.manifest(case), k, modes.get(k) or {}, want_equal=False) for k in ("off", "on"))
        for k in ("off", "on"):
            r = modes.get(k) or {}
            ok = ok and not run_status(case, caseman.manifest(case), f"mode {k}", r) and \
                r.get("verdict") == "FAIL" and all((r.get("files") or {}).get(f, {}).get("equal") is False for f in files)
        if not ok:
            R.append(f"{name}: not killed for the intended reason (normal end, {'/'.join(files)} differ in OFF and ON)")
    # m1a_refrac: unset and =0 write zero sub-source records, files identical outside registered undefined values
    ab = n.get("m1a_refrac_absent") or {}
    for t in ("unset", "zero"):
        cj = jload(os.path.join(g, "census", f"m1a_refrac.absent-{t}.json"))
        if not (cj and cj.get("ok") is True and not cj.get("subsource_records") and (ab.get(t) or {}).get("status") == "ok"
                and (ab.get(t) or {}).get("exe_sha256") == exe.get("inst")):
            R.append(f"m1a_refrac {t}: sub-source records present / run not ok")
    if not ((ab.get("unset") or {}).get("sp_sha256_defined") and
            (ab.get("unset") or {}).get("sp_sha256_defined") == (ab.get("zero") or {}).get("sp_sha256_defined")):
        R.append("m1a_refrac: unset and =0 savepoint files differ outside registered undefined values")
    # SWG_SP_SRCPHASE parser: every invalid form stops with 97 and the message, with and without a savepoint file
    pr = n.get("srcphase_parser") or {}
    for tag in ("yes_file", "yes_nofile", "one_space_file", "one_space_nofile", "overlong_file", "overlong_nofile",
                "empty_nofile"):
        r = pr.get(tag) or {}
        if not (r.get("exit_code") == 97 and r.get("message") and r.get("savepoint_bytes") in (None, 0)):
            R.append(f"SWG_SP_SRCPHASE {tag}: not refused with exit 97 ({r})")
    for tag in ("one_nofile", "zero_nofile"):
        r = pr.get(tag) or {}
        if not (r.get("exit_code") == 0 and r.get("status") == "ok" and not r.get("message")):
            R.append(f"SWG_SP_SRCPHASE {tag}: valid value refused ({r})")
    # cold all-calm IWCAP=7 control: zero-energy IWCAP=7 tasks recorded, every unassigned moment withheld
    cj = jload(os.path.join(g, "census", f"{CONTROL}.json"))
    ce = jload(os.path.join(g, "census", f"{CONTROL}.run.json"))
    exp = (jload(os.path.join(ROOT, "tests", "m1b_fixtures", "expect.json")) or {}).get(CONTROL, {})
    w = (cj or {}).get("witnesses") or {}
    if not (cj and cj.get("ok") is True and cj.get("n_notes") == 0 and exp
            and all(w.get(k, 0) >= v for k, v in exp.items() if not k.startswith("_"))
            and w.get("wcap_zero_energy_moments_withheld", 0) == w.get("wcap_iter2_iwcap7", -1) + w.get("wcap_iter3_iwcap7", 0)
            and not w.get("wcap_moments_all_defined")):
        R.append(f"{CONTROL}: all-calm IWCAP=7 control census failed ({(cj or {}).get('notes', [''])[:1]}, {w})")
    if not (ce and ce.get("status") == "ok" and ce.get("exe_sha256") == exe.get("inst") and outputs_equal_reference(CONTROL, ce)):
        R.append(f"{CONTROL}: control run not ok / outputs != reference")
    com = jload(os.path.join(ROOT, "tests", "cases", CONTROL, "census.json"))
    fresh = compact_census(g, CONTROL)
    diff = sorted(k for k in set(com or {}) | set(fresh) if k != "_doc" and (com or {}).get(k) != fresh.get(k))
    if com is None or diff:
        R.append(f"{CONTROL}: witness census missing or differs from the committed tests/cases/{CONTROL}/census.json in {diff}")
    return not R, R


# ------------------------------------------------------------------ one case
class Case:
    def __init__(self, g, case, cpu, keep):
        self.g, self.c, self.cpu, self.keep = g, case, cpu, keep
        self.runs = os.path.join(g, "runs", case)
        self.log = open(os.path.join(g, "logs", f"{case}.log"), "a")
        self.res = {"case": case, "cpu": cpu, "steps": {}}

    def env(self, extra=None):
        e = {k: v for k, v in os.environ.items() if not k.startswith(("SWG_SP_", "SWG_AUDIT"))}
        e.update({"SWG_CPUS": str(self.cpu), "SWG_RUN_ROOT": self.runs, "CUDA_VISIBLE_DEVICES": "", "SWG_PY": PY})
        e.update(extra or {})
        return e

    def sh(self, cmd, extra=None):
        self.log.write(f"=== {time.strftime('%H:%M:%S')} {' '.join(cmd)[:400]}\n")
        self.log.flush()
        p = subprocess.run(cmd, cwd=ROOT, env=self.env(extra), stdout=self.log, stderr=subprocess.STDOUT)
        return p.returncode

    def pin(self, cmd):
        return ["nice", "-n", "19", "taskset", "-c", str(self.cpu)] + cmd

    def run_case(self, variant, tag, extra=None, case=None):
        d = os.path.join(self.runs, f"{case or self.c}-{tag}")
        rc = self.sh([os.path.join(ROOT, "scripts", "run_case.sh"), case or self.c, variant, d], extra)
        rj = os.path.join(d, "run.json")
        return d, (json.load(open(rj)) if os.path.exists(rj) else {"status": "missing", "rc": rc})

    def scrub(self):
        """remove this case's scratch: exact path G/runs/<case> below the gate root"""
        p = os.path.realpath(self.runs)
        assert p.startswith(os.path.realpath(os.path.join(self.g, "runs")) + os.sep) and os.path.basename(p) == self.c
        if not self.keep and os.path.isdir(p):
            shutil.rmtree(p)

    def du_mb(self):
        t = 0
        for dp, _, fs in os.walk(self.runs):
            for f in fs:
                try:
                    t += os.path.getsize(os.path.join(dp, f))
                except OSError:
                    pass
        return round(t / 2 ** 20, 1)

    def wj(self, sub, name, obj):
        json.dump(obj, open(os.path.join(self.g, sub, name), "w"), indent=1)

    # ------------------------------------------------------------------ steps (each writes its raw evidence)
    def parity(self):
        out = os.path.join(self.g, "parity", f"{self.c}.json")
        extra = PARITY_ARGS.get(self.c, [])
        rc = self.sh(self.pin([PY, "oracle/tools/parity.py", self.c, "--variant", "inst", "--srcphase", "--root", self.runs,
                               "--out", out] + extra))
        r = {"rc": rc, "json": os.path.relpath(out, self.g), "parity_args": extra}
        if "--lean" not in extra:
            tag = sha(os.path.join(ROOT, "oracle", "build", "inst", "swan.exe"))[:10]
            on_sp = os.path.join(self.runs, f"parity-inst-{tag}", f"{self.c}-on", "sp.swgsp")
            # backward compatibility: the default (SWG_SP_SRCPHASE unset) file has no sub-source record ...
            r["absent_rc"] = self.sh(self.pin([PY, "tests/m1b_fixtures/srccensus.py", on_sp, "--case", self.c, "--absent",
                                               "--out", os.path.join(self.g, "census", f"{self.c}.absent.json")]))
            # ... and therefore FAILS the sub-source census for exactly that reason (disabled-SRCPHASE negative)
            r["disabled_census_rc"] = self.sh(self.pin([PY, "tests/m1b_fixtures/srccensus.py", on_sp, "--case", self.c,
                                                        "--expect", "tests/m1b_fixtures/expect.json",
                                                        "--out", os.path.join(self.g, "census", f"{self.c}.disabled.json")]))
        r["peak_scratch_mb"] = self.du_mb()
        return r

    def census(self):
        env = census_env(self.c)
        d, run = self.run_case("inst", "census", env)
        self.wj("census", f"{self.c}.run.json", dict(run_evidence(run), selection=env))
        sp = os.path.join(d, "sp.swgsp")
        out = os.path.join(self.g, "census", f"{self.c}.json")
        rc = self.sh(self.pin([PY, "tests/m1b_fixtures/srccensus.py", sp, "--case", self.c,
                               "--expect", "tests/m1b_fixtures/expect.json", "--out", out]))
        r = {"rc": rc, "selection": env, "savepoint_mb": round(os.path.getsize(sp) / 2 ** 20, 1) if os.path.exists(sp) else None}
        if self.c == CORRUPT_CASE:
            r["corrupt_rc"] = self.sh(self.pin([PY, "tests/m1b_fixtures/corrupt_sp.py", sp, "--case", self.c,
                                                "--expect", "tests/m1b_fixtures/expect.json",
                                                "--work", os.path.join(self.runs, "corrupt"),
                                                "--out", os.path.join(self.g, "census", f"{self.c}.corrupt.json")]))
        r["peak_scratch_mb"] = self.du_mb()
        return r

    def canary(self):
        variants = ["q2poison", "q3poison"] + (["q1one", "q1zero"] if self.c in ISURF0 else [])
        sd, srun = self.run_case("serial", "canary-serial")
        ev = {"serial": dict(run_evidence(srun), print_sha=print_sha(os.path.join(sd, "PRINT"))), "variants": {}}
        for v in variants:
            d, run = self.run_case(v, v)
            ev["variants"][v] = dict(run_evidence(run), print_sha=print_sha(os.path.join(d, "PRINT")))
        self.wj("canary", f"{self.c}.json", ev)
        return {"variants": variants, "peak_scratch_mb": self.du_mb()}

    def audit(self):
        it = AUDIT_ITERS.get(self.c, "1:2")
        d, run = self.run_case("audit", "audit", {"SWG_AUDIT": "1", "SWG_AUDIT_ITERS": it, "SWG_AUDIT_PC": "1"})
        self.wj("audit", f"{self.c}.run.json", dict(run_evidence(run), window=it))
        cj = os.path.join(self.runs, f"{self.c}.conflicts.json")
        pcs = os.path.join(self.runs, f"{self.c}.pcs.json")
        rc1 = self.sh(self.pin([PY, "tools/audit/conflicts.py", d, "--exe", "oracle/build/audit/swan.exe", "--case", self.c,
                                "--out", cj, "--report", os.path.join(self.g, "audit", f"{self.c}.report.txt")]))
        out = os.path.join(self.g, "audit", f"{self.c}.json")
        rc2 = self.sh(self.pin([PY, "tests/m1b_fixtures/audit_check.py", cj, "--case", self.c, "--out", out, "--audit-dir", d,
                                "--write-pcs", pcs])) if rc1 == 0 else 99
        r = {"window_iterations": it, "conflicts_rc": rc1, "check_rc": rc2}
        if self.c in AUDIT_NEG and rc1 == 0:
            cmd = [PY, "tests/m1b_fixtures/audit_negatives.py", "--case", self.c, "--conflicts", cj, "--pcs", pcs,
                   "--work", os.path.join(self.runs, "auditneg"), "--out", os.path.join(self.g, "audit", f"{self.c}.neg.json"),
                   "--audit-dir", d, "--exe", "oracle/build/audit/swan.exe"]
            r["negatives_rc"] = self.sh(self.pin(cmd + (["--cartesian-case", AUDIT_NEG[self.c]] if AUDIT_NEG[self.c] else [])))
        r["peak_scratch_mb"] = self.du_mb()
        return r

    def go(self, steps, bsha):
        os.makedirs(self.runs, exist_ok=True)
        for st in steps:
            if st == "audit" and self.c not in NEW:
                continue
            t0 = time.time()
            try:
                r = getattr(self, st)()
            except Exception as e:      # a crash of a step leaves its evidence missing: validation fails, never passes
                r = {"error": repr(e)}
            r["wall_s"] = round(time.time() - t0, 1)
            self.res["steps"][st] = r
            self.scrub()                # generate -> check -> delete, step by step
            os.makedirs(self.runs, exist_ok=True)
        self.scrub()
        self.res["binding_sha"] = bsha
        json.dump(self.res, open(os.path.join(self.g, "done", f"{self.c}.json"), "w"), indent=1)
        ok, why = validate_case(self.g, self.c, bsha, BIND)
        self.res["validated"], self.res["reasons"] = ok, why
        self.log.write(f"=== case {self.c} {'ok' if ok else 'FAILED'} {why[:4]}\n")
        return self.res


class Monitor(threading.Thread):
    """measured disk peak of the gate: total size of everything below G/runs, sampled every DT seconds"""
    DT = 1.0

    def __init__(self, path):
        super().__init__(daemon=True)
        self.path, self.peak, self.n, self.halt = path, 0.0, 0, threading.Event()
        self.case_peak = {}     # true (sampled) peak per case directory G/runs/<case>

    def run(self):
        while not self.halt.is_set():
            per = {}
            for dp, _, fs in os.walk(self.path):
                rel = os.path.relpath(dp, self.path)
                top = rel.split(os.sep)[0] if rel != "." else "."
                for f in fs:
                    try:
                        per[top] = per.get(top, 0) + os.path.getsize(os.path.join(dp, f))
                    except OSError:
                        pass
            for k, v in per.items():
                self.case_peak[k] = max(self.case_peak.get(k, 0.0), round(v / 2 ** 20, 1))
            self.peak, self.n = max(self.peak, round(sum(per.values()) / 2 ** 20, 1)), self.n + 1
            self.halt.wait(self.DT)

    def stop(self):
        self.halt.set()
        self.join()


def negatives(g, cpus, keep, bsha):
    res = {"binding_sha": bsha}
    # mutants: the bad-savepoint mutant (refrac) and the sub-source mutant (bottom friction, m1b_sbot) must FAIL parity
    for name, case in (("mutant", "refrac"), ("mutsrc", "m1b_sbot")):
        c = Case(g, case, cpus[0], keep)
        out = os.path.join(g, "parity", f"{case}.{name}.json")
        rc = c.sh(c.pin([PY, "oracle/tools/parity.py", case, "--variant", name, "--no-determinism", "--root", c.runs, "--out", out]))
        res[name] = {"case": case, "variant": name, "rc": rc}
        c.scrub()
    # m1a_refrac (lane m1a-transport reader): SWG_SP_SRCPHASE unset AND =0 write zero sub-source records
    c = Case(g, "m1a_refrac", cpus[0], keep)
    sel = {"SWG_SP_FILE": "sp.swgsp", "SWG_SP_ITERSTATE": "all", "SWG_SP_EVERY": "37,1", "SWG_SP_PT_ITERS": "1:2"}
    ab = {}
    for tag, extra in (("unset", sel), ("zero", dict(sel, SWG_SP_SRCPHASE="0"))):
        d, run = c.run_case("inst", f"absent-{tag}", extra)
        out = os.path.join(g, "census", f"m1a_refrac.absent-{tag}.json")
        spf = os.path.join(d, "sp.swgsp")
        ab[tag] = dict(run_evidence(run), census_rc=c.sh(c.pin([PY, "tests/m1b_fixtures/srccensus.py", spf, "--case", "m1a_refrac",
                                                                 "--absent", "--out", out])),
                       sp_sha256=sha(spf) if os.path.exists(spf) else None,
                       sp_sha256_defined=defined_sha(spf)[0] if os.path.exists(spf) else None)
        assert os.path.realpath(d).startswith(os.path.realpath(c.runs) + os.sep)
        shutil.rmtree(d)                # exact run directory below G/runs/m1a_refrac (generate -> check -> delete)
    res["m1a_refrac_absent"] = ab
    # SWG_SP_SRCPHASE parser (finding 4): validated BEFORE the savepoint-file gate; exactly one byte '0' / '1' when set
    long = "x" * 1025
    forms = {"yes_file": ("yes", True), "yes_nofile": ("yes", False), "one_space_file": ("1 ", True),
             "one_space_nofile": ("1 ", False), "overlong_file": (long, True), "overlong_nofile": (long, False),
             "empty_nofile": ("", False), "one_nofile": ("1", False), "zero_nofile": ("0", False)}
    pr = {}
    for tag, (val, with_file) in forms.items():
        extra = dict(sel if with_file else {}, SWG_SP_SRCPHASE=val)
        d, run = c.run_case("inst", f"parser-{tag}", extra, case="m1b_sbot")
        con = open(os.path.join(d, "console.log"), errors="replace").read() if os.path.exists(os.path.join(d, "console.log")) else ""
        spf = os.path.join(d, "sp.swgsp")
        pr[tag] = {"value_bytes": len(val), "with_file": with_file, "status": run.get("status"), "exit_code": run.get("exit_code"),
                   "exe_sha256": run.get("exe_sha256"), "message": bool(re.search(SRCPHASE_MSG, con)),
                   "savepoint_bytes": os.path.getsize(spf) if os.path.exists(spf) else None}
        shutil.rmtree(d)
    res["srcphase_parser"] = pr
    c.scrub()
    # cold all-calm IWCAP=7 control (finding 5): the moments SINTGRL leaves unassigned are never serialised
    c = Case(g, CONTROL, cpus[0], keep)
    c.census()
    c.scrub()
    res["control"] = CONTROL
    json.dump(res, open(os.path.join(g, "done", "_negatives.json"), "w"), indent=1)
    return validate_negatives(g, bsha, BIND)


BIND = None


def main():
    global BIND
    ap = argparse.ArgumentParser()
    ap.add_argument("--root")
    ap.add_argument("--cpus", default=os.environ.get("SWG_CPUS", "4,5,10,11"))
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--plan-only", action="store_true", help="with --resume: print which cases would re-run and why")
    ap.add_argument("--keep", action="store_true")
    ap.add_argument("--cases", default=None)
    ap.add_argument("--steps", default="parity,census,canary,audit")
    ap.add_argument("--no-negatives", action="store_true")
    ap.add_argument("--binding", action="store_true")
    ap.add_argument("--write-census", default=None, metavar="G")
    ap.add_argument("--write-builds", default=None, metavar="FILE", help="record the build binding (after a build)")
    ap.add_argument("--check-builds", default=None, metavar="FILE", help="exit 0 iff FILE holds the current build binding")
    a = ap.parse_args()
    BIND = binding()
    if a.binding:
        print(json.dumps(BIND, indent=1, sort_keys=True))
        return 0
    keys = ("commit", "patches", "decks", "exe_sha256")
    if a.write_builds:
        json.dump(dict({k: BIND[k] for k in keys}, utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())),
                  open(a.write_builds, "w"), indent=1)
        return 0
    if a.check_builds:
        old = jload(a.check_builds) or {}
        bad = [k for k in keys if old.get(k) != BIND[k]] or ([] if all(BIND["exe_sha256"].values()) else ["exe missing"])
        print(f"[gate] builds.ok {'matches this snapshot' if not bad else 'STALE: ' + ', '.join(bad)}")
        return 0 if not bad else 1
    if a.write_census:
        for c in NEW + [CONTROL]:
            p = os.path.join(ROOT, "tests", "cases", c, "census.json")
            json.dump(compact_census(a.write_census, c), open(p, "w"), indent=1)
            open(p, "a").write("\n")
        print(f"[gate] wrote tests/cases/<case>/census.json for {len(NEW) + 1} decks from {a.write_census}")
        return 0
    g = os.path.abspath(a.root)
    for sub in ("runs", "logs", "parity", "census", "canary", "audit", "done"):
        os.makedirs(os.path.join(g, sub), exist_ok=True)
    cpus = [int(x) for x in a.cpus.split(",")]
    cases = a.cases.split(",") if a.cases else NEW + REG
    steps = a.steps.split(",")
    bsha = BIND["sha"]
    # big cases first so that no CPU is left alone with them at the end
    cases.sort(key=lambda c: -caseman.manifest(c)["reference"]["wall_s"])
    plan = {}
    for c in cases:
        ok, why = validate_case(g, c, bsha, BIND) if a.resume else (False, ["fresh run"])
        plan[c] = {"rerun": not ok, "reasons": why[:6]}
    nok, nwhy = validate_negatives(g, bsha, BIND) if a.resume else (False, ["fresh run"])
    plan["_negatives"] = {"rerun": (not nok) and not a.no_negatives, "reasons": nwhy[:6]}
    json.dump({"binding_sha": bsha, "plan": plan}, open(os.path.join(g, "done", "_plan.json"), "w"), indent=1)
    if a.plan_only:
        print(json.dumps({"binding_sha": bsha, "plan": plan}, indent=1))
        return 0
    todo = [c for c in cases if plan[c]["rerun"]]
    print(f"[gate] binding {bsha[:12]} commit {BIND['commit'][:10]}: {len(todo)} of {len(cases)} cases to run"
          + (f" (resume; valid: {sorted(set(cases) - set(todo))})" if a.resume else ""), flush=True)
    free = list(cpus)
    cv = threading.Condition()
    sched = {"used": 0, "next": 0}
    order = {c: i for i, c in enumerate(todo)}

    def work(c):
        need = EST_MB.get(c, EST_DEFAULT_MB)
        with cv:            # FIFO disk budget: a case starts when its turn has come and its estimate fits
            cv.wait_for(lambda: sched["next"] == order[c] and (sched["used"] == 0 or sched["used"] + need <= BUDGET_MB))
            sched["used"] += need
            sched["next"] += 1
            cpu = free.pop(0)
            cv.notify_all()
        try:
            r = Case(g, c, cpu, a.keep).go(steps, bsha)
            print(f"[gate] {c}: {'ok' if r['validated'] else 'FAILED ' + str(r['reasons'][:3])} " +
                  " ".join(f"{k}({v.get('wall_s')}s)" for k, v in r["steps"].items()), flush=True)
            return c, r
        finally:
            with cv:
                free.append(cpu)
                sched["used"] -= need
                cv.notify_all()
    mon = Monitor(os.path.join(g, "runs"))
    mon.start()
    try:
        with ThreadPoolExecutor(max_workers=len(cpus)) as ex:
            list(ex.map(work, todo))
        if plan["_negatives"]["rerun"]:
            ok, why = negatives(g, cpus, a.keep, bsha)
            print(f"[gate] negatives: {'ok' if ok else 'FAILED ' + str(why[:4])}", flush=True)
    finally:
        mon.stop()
    pk = os.path.join(g, "done", "_peak.json")
    prev = (jload(pk) or {}) if a.resume else {}
    json.dump({"peak_scratch_mb": max(prev.get("peak_scratch_mb", 0), mon.peak), "samples": prev.get("samples", 0) + mon.n,
               "interval_s": Monitor.DT,
               "case_peak_mb": {k: max(v, (prev.get("case_peak_mb") or {}).get(k, 0))
                                for k, v in sorted({**(prev.get("case_peak_mb") or {}), **mon.case_peak}.items())},
               "case_estimate_mb": {c: EST_MB.get(c, EST_DEFAULT_MB) for c in cases}, "budget_mb": BUDGET_MB,
               "what": "sum of all file sizes below G/runs (every case's scratch), sampled"}, open(pk, "w"), indent=1)
    print(f"[gate] measured scratch peak {max(prev.get('peak_scratch_mb', 0), mon.peak)} MB ({mon.n} samples)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
