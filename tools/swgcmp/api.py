"""swgcmp: comparison of two paths -> comparison JSON document."""
import hashlib
import json
import os
import re
import subprocess
import time
from collections import OrderedDict

from .core import REQUIRED_OPTIONS, Tolerances, ToleranceError, compare, options_from_savepoints
from .deck import case_deck, case_deck_sha256
from .loaders import load
from .schema import COMPARATOR
from .strictjson import load_strict, load_strict_bytes, loads_strict

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def load_tolerances(path):
    """Validated tolerance table (schema swg-tolerance-2); raises ToleranceError for anything else."""
    if not path:
        return Tolerances()
    raw = open(path, "rb").read()
    try:
        doc = loads_strict(raw)
    except ValueError as e:
        raise ToleranceError(f"{path}: not JSON ({e})")
    return Tolerances(doc, source={"file": os.path.relpath(os.path.abspath(path), ROOT), "sha256": hashlib.sha256(raw).hexdigest(),
                                   "status": doc.get("status", "unknown") if isinstance(doc, dict) else "unknown",
                                   "schema": doc.get("schema") if isinstance(doc, dict) else None})


def commit():
    try:
        c = subprocess.run(["git", "-C", ROOT, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", ROOT, "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True).stdout.strip()
        return c + ("+dirty" if dirty else "")
    except Exception:
        return None


JUDGE_FILES = ("core.py", "schema.py", "loaders.py", "deck.py", "quantities_data.py", "api.py", "strictjson.py",
               "alias1_guard.py")
READER_FILES = ("__init__.py", "hotfile.py", "quirks.py", "swgsp.py")           # tools/swgio: imported readers + quirk masks


def comparator_identity():
    """Version and content hash of the judge (pinned by the ratification manifest and by every replay document): the
    comparator's own modules AND the imported swgio readers and quirk masks (they decide what a field is and which
    words count as undefined)."""
    h = hashlib.sha256()
    d = os.path.dirname(os.path.abspath(__file__))
    for fn in JUDGE_FILES:
        h.update(fn.encode() + b"\0" + open(os.path.join(d, fn), "rb").read())
    for fn in READER_FILES:
        h.update(("swgio/" + fn).encode() + b"\0" + open(os.path.join(d, "..", "swgio", fn), "rb").read())
    return {"version": COMPARATOR, "sha256": h.hexdigest()}


def field_manifest(ds):
    """(lines name|kind|quantity|format, sha256): what a dataset delivers (frozen per fixture by `twin census`)."""
    lines = ["%s|%s|%s|%s" % (k, f.kind, f.meta.get("quantity", {}).get("id", "-"), f.meta.get("format", "-")) for k, f in ds.items()]
    return lines, hashlib.sha256("\n".join(lines).encode()).hexdigest()


MANIFEST = os.path.join(ROOT, "tests", "tolerances", "ratification_manifest.json")


EXCEPTION_MASK_DIR = os.path.join(ROOT, "tests", "oracle", "exception_masks")
# the fresh m1b decks (lane m1b-swgcmp-followup) are registered by the same rule (oracle/tools/mkexcmask.py registry() of the
# pinned serial run) in the tolerance lane's own registry; a case may be registered in exactly ONE of the two
EXCEPTION_MASK_DIRS = (EXCEPTION_MASK_DIR, os.path.join(ROOT, "tests", "tolerances", "exception_masks"))


def load_exception_masks(case, directory=None):
    """Registered exception masks of a suite case (oracle/tools/mkexcmask.py): (field -> {n_fill, sha256}, provenance).
    No case or no registry file -> no mask: every fill then fails the comparison.  Without `directory` the case is looked
    up in every registry of EXCEPTION_MASK_DIRS; a case registered twice, a registry of another case or a registry that
    is no strict JSON raises (fail closed: no comparison is made with an ambiguous mask)."""
    if not case or not re.match(r"^[A-Za-z0-9_]+$", case):
        return {}, None
    dirs = (directory,) if directory else EXCEPTION_MASK_DIRS
    hits = [os.path.join(d, case + ".json") for d in dirs if os.path.exists(os.path.join(d, case + ".json"))]
    if not hits:
        return {}, None
    if len(hits) > 1:
        raise ValueError(f"exception masks of case {case!r} are registered twice: {', '.join(os.path.relpath(h, ROOT) for h in hits)}")
    p = hits[0]
    doc, raw = load_strict_bytes(p)
    if doc.get("case") != case or not isinstance(doc.get("fields"), dict):
        raise ValueError(f"{os.path.relpath(p, ROOT)}: not the exception-mask registry of case {case!r}")
    return doc["fields"], {"file": os.path.relpath(os.path.abspath(p), ROOT), "sha256": hashlib.sha256(raw).hexdigest(),
                           "fields": len(doc["fields"]), "oracle_exe_sha256": doc.get("oracle", {}).get("exe_sha256")}


def _fail_doc(doc, mode, tol, reason, blocker):
    doc.update(comparator=COMPARATOR, mode=mode, tolerances=tol, fields_compared=0, fields_identical=0,
               fields_failed=0, missing_in_candidate=[], extra_in_candidate=[], nonfinite={"reference": 0, "candidate": 0},
               masked_undefined={}, masked_exception_fill=0, pending_fields=[],
               prod_admission={"admissible": False, "blockers": [blocker]}, worst={}, verdict="FAIL",
               fail_reasons=[reason], results=[])
    return doc


def bind(ri, ci, rd, cd, case, needs_case):
    """(bound case, binding, errors): how case and deck are bound to the two runs.  A run is bound by its own run.json
    (case + deck_sha256 == the registered deck of that case) or, for the options alone, by the option record of its
    savepoints.  The caller's label never decides: it must agree with what the runs record, and where a table needs
    the case (fixtures, strict diagnostics) an unbound run fails the comparison."""
    errors, sides = [], {}
    rc, cc = ri.get("case"), ci.get("case")
    if rc and cc and rc != cc:
        errors.append(f"binding: the runs are of different cases (reference '{rc}', candidate '{cc}')")
    for side, info, ds in (("reference", ri, rd), ("candidate", ci, cd)):
        c, how, said = info.get("case"), None, False
        if c and case and c != case:
            errors.append(f"binding: the case label '{case}' contradicts run.json of the {side} (case '{c}')")
        if c:
            reg = case_deck_sha256(c)
            if reg is None:
                errors.append(f"binding: case '{c}' of the {side} has no registered deck (tests/cases/{c}/case.json deck_sha256)")
            elif info.get("deck_sha256") != reg:
                errors.append(f"binding: the deck of the {side} run ({str(info.get('deck_sha256'))[:12]}) is not the registered deck of "
                              f"case '{c}' ({reg[:12]})")
            else:
                how = "run.json"
            said = how is None
        elif _complete(options_from_savepoints(ds)):
            how = "option-record"
        if needs_case and how is None and not said:
            errors.append(f"binding: the {side} is not bound to a case (no run.json with the registered deck, no complete option "
                          f"record): a case label alone decides nothing")
        sides[side] = how
    bound = rc or cc or case
    return bound, {"case": bound, "label": case, "reference": sides["reference"], "candidate": sides["candidate"]}, errors


def _complete(opts):
    return opts is not None and all(opts.get(k) is not None for k in REQUIRED_OPTIONS)


def admission(tolerances, case, ri, ci, rd, options, manifest=None, cd=None):
    """Blockers of prod admission from the ratification manifest: an APPROVED manifest pins this table, this judge and
    the frozen fixtures; the fixture is registered with this deck, these effective options and this field manifest
    (a single output file or a filtered comparison is a fragment and never admitted)."""
    mp = manifest or MANIFEST
    try:
        man = load_strict(mp)
        frozen_raw = open(os.path.join(os.path.dirname(mp), "fixtures.frozen.json"), "rb").read()
        frozen = loads_strict(frozen_raw)["fixtures"]
    except (OSError, ValueError, KeyError) as e:
        return [f"no readable ratification manifest / frozen fixtures ({type(e).__name__})"]
    b = []
    if not str(man.get("status", "")).startswith("APPROVED"):
        b.append("the ratification manifest is not APPROVED")
    src = tolerances.source if isinstance(tolerances.source, dict) else {}
    ent = man.get("tables", {}).get(os.path.basename(str(src.get("file"))))
    if ent is None or ent.get("sha256") != src.get("sha256"):
        b.append("the tolerance table is not a table pinned by the ratification manifest")
    if man.get("comparator") != comparator_identity():
        b.append("the judge (swgcmp + swgio readers) is not the one pinned by the ratification manifest")
    if man.get("inputs", {}).get("fixtures.frozen.json") != hashlib.sha256(frozen_raw).hexdigest():
        b.append("fixtures.frozen.json is not the one pinned by the ratification manifest")
    fx = frozen.get(case) if case else None
    if fx is None:
        return b + [f"fixture {case!r} has no frozen registration (deck, effective options, field manifest)"]
    for side, info in (("reference", ri), ("candidate", ci)):
        if info.get("deck_sha256") != fx.get("deck_sha256"):
            b.append(f"the {side} does not record the registered deck of fixture '{case}'")
    if fx.get("effective_options") is None or options is None or any(options.get(k) != v for k, v in fx["effective_options"].items()):
        b.append(f"the bound effective options are not the registered options of fixture '{case}'")
    level = tolerances.doc.get("level")
    kinds = {side: input_kind(info) for side, info in (("reference", ri), ("candidate", ci))}
    if level == "outputs":
        if kinds["reference"] == "run-directory" and kinds["candidate"] == "run-directory":
            if ri.get("exe_sha256") != fx.get("oracle_exe_sha256"):
                b.append("the reference run is not of the pinned serial oracle")
            if field_manifest(rd)[1] != fx.get("field_manifest_sha256"):
                b.append(f"the delivered fields of the reference are not the registered field manifest of fixture '{case}'")
            if cd is not None and field_manifest(cd)[1] != fx.get("field_manifest_sha256"):
                b.append(f"the delivered fields of the candidate are not the registered field manifest of fixture '{case}'")
            for side, info in (("reference", ri), ("candidate", ci)):
                if info.get("status") != "ok":
                    b.append(f"the {side} run did not end normally (run.json status {info.get('status')!r})")
        elif "savepoint" in kinds.values():
            b.append("the outputs table judges the delivered outputs of two complete runs: a savepoint file is not delivered output")
        else:
            b.append("a single output file is a fragment of the registered field manifest")
    elif level in ("freerun", "lockstep"):
        if kinds["reference"] != "savepoint" or kinds["candidate"] != "savepoint":
            b.append(f"the {level} table judges savepoint state: {kinds['reference']} / {kinds['candidate']} input is not admitted")
        else:
            b += savepoint_blockers(level, case, ri, ci)
    else:
        b.append(f"the tolerance table has no admission level (level {level!r}: outputs, freerun or lockstep)")
    return b


def input_kind(info):
    """'run-directory' (delivered outputs of a run), 'savepoint' (a .swgsp file) or 'file' (any other single file)."""
    if info.get("kind") == "run-directory":
        return "run-directory"
    return "savepoint" if str(info.get("path", "")).endswith(".swgsp") else "file"


SAVEPOINT_STATIC = ("solve.dims", "solve.dims.names", "solve.scalars", "solve.SPCSIG", "solve.SPCDIR", "solve.compda.names", "solve.compda.cols")
SAVEPOINT_CHECKPOINT = ("iter.AC2", "iter.COMPDA", "iter.opt", "iter.pnums")
HEX64 = re.compile(r"^[0-9a-f]{64}$")


def savepoint_blockers(level, case, ri, ci):
    """Why two savepoint files may not be admitted under a state table (critic review 2026-12-06, pass 2, finding 5).
    Both sides: the file belongs to a run that recorded it (run.json in its directory: case, registered deck, a real
    executable hash, status ok, the file listed in `savepoint_files` with its size).  Reference: the savepoint twin
    of the serial oracle (variant `inst`) whose delivered outputs are byte for byte the registered outputs of the
    pinned serial oracle (tests/cases/<case>/case.json reference.outputs) after the registered number of iterations:
    that is the parity attestation that makes its savepoints serial-oracle state.  Completeness, both sides: the
    static solve records and, for `freerun`, the checkpoint records of EVERY iteration 1..N of the run (N from its
    run.json), for `lockstep` those of iteration 1."""
    b = []
    for side, info in (("reference", ri), ("candidate", ci)):
        path = info.get("path", "")
        rj = os.path.join(os.path.dirname(path), "run.json")
        if not os.path.exists(rj):
            b.append(f"the {side} savepoint file is not bound to a run (no run.json next to it)")
            continue
        try:
            run = load_strict(rj)
        except ValueError:
            b.append(f"the {side} run.json is not readable")
            continue
        if run.get("status") != "ok":
            b.append(f"the {side} savepoint run did not end normally (status {run.get('status')!r})")
        exe = str(run.get("exe_sha256") or "")
        if not HEX64.match(exe) or set(exe) == {"0"}:
            b.append(f"the {side} savepoint run records no executable identity (exe_sha256 {exe[:16]!r})")
        size = (run.get("savepoint_files") or {}).get(os.path.basename(path))
        if size is None or not os.path.exists(path) or os.path.getsize(path) != size:
            b.append(f"the {side} savepoint file is not the one its run recorded (savepoint_files of run.json)")
        n = run.get("iterations")
        miss = _savepoint_missing(path, level, n)
        if miss:
            b.append(f"the {side} savepoints are incomplete for the {level} table: " + "; ".join(miss[:4]))
        if side == "reference":
            reg = _case_json(case)
            want = (reg.get("reference") or {}).get("outputs")
            if run.get("variant") != "inst":
                b.append(f"the reference savepoints are not of the savepoint twin of the serial oracle (variant {run.get('variant')!r}, not 'inst')")
            if not want:
                b.append(f"case '{case}' registers no serial oracle outputs (tests/cases/{case}/case.json reference.outputs)")
            else:
                got = {f: (v or {}).get("sha256") for f, v in (run.get("outputs") or {}).items()}
                if got != want or n != reg.get("iterations"):
                    b.append("the reference savepoint run does not attest parity with the pinned serial oracle (its delivered outputs / "
                             "iterations are not the registered ones of tests/cases/%s/case.json)" % case)
    return b


def _case_json(case):
    p = os.path.join(ROOT, "tests", "cases", str(case), "case.json")
    for root in __import__("swgcmp.deck", fromlist=["CASE_DIRS"]).CASE_DIRS:
        q = os.path.join(root, str(case), "case.json")
        if os.path.exists(q):
            p = q
            break
    try:
        return load_strict(p)
    except (OSError, ValueError):
        return {}


def _savepoint_missing(path, level, n):
    """Required records missing from a savepoint file (empty = complete for the level)."""
    from swgio.swgsp import SwgspFile
    try:
        f = SwgspFile(path)
    except Exception as e:                                          # noqa: BLE001 - unreadable = incomplete
        return [f"unreadable ({type(e).__name__})"]
    have = {(r.name, r.iter) for r in f.records}
    names = {r.name for r in f.records}
    miss = [f"no {nm}" for nm in SAVEPOINT_STATIC if nm not in names]
    if not isinstance(n, int) or n < 1:
        return miss + ["the run records no number of iterations"]
    its = range(1, n + 1) if level == "freerun" else (1,)
    for it in its:
        gone = [nm for nm in SAVEPOINT_CHECKPOINT if (nm, it) not in have]
        if gone:
            miss.append(f"iteration {it}: no " + ", ".join(gone))
    return miss


def compare_paths(ref, cand, tol=None, only=None, case=None, label=None, fills=None, mode="prod", roi=False, manifest=None):
    """fills: registered exception masks (field -> {n_fill, sha256}); default = the registry of the case.
    Nothing here raises for bad input: an invalid tolerance table, an unreadable or structurally damaged file gives a
    FAIL document (fail closed).  `case` is a label: the case, the deck and the effective options are bound to both
    runs by what the runs record (`bind`)."""
    doc = OrderedDict(tool="swgcmp", schema=3, utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), commit=commit(),
                      case=case, label=label, only=only)
    tolname = tol if isinstance(tol, (str, type(None))) else getattr(tol, "source", None)
    loaded = []
    for side, path in (("reference", ref), ("candidate", cand)):
        try:
            loaded.append(load(path, case))
        except Exception as e:                                          # noqa: BLE001 - every loader error fails closed
            doc[side] = {"path": os.path.abspath(path), "error": f"{type(e).__name__}: {e}"}
            return _fail_doc(doc, mode, tolname, f"unreadable {side}: {type(e).__name__}: {e}", f"unreadable {side}")
    (rd, ri), (cd, ci) = loaded
    doc.update(reference=ri, candidate=ci)
    try:
        tolerances = load_tolerances(tol) if isinstance(tol, (str, type(None))) else tol
    except ToleranceError as e:
        return _fail_doc(doc, mode, {"file": tol, "error": str(e)}, f"invalid tolerance table: {e}", "invalid tolerance table")
    bound, binding, errors = bind(ri, ci, rd, cd, case, tolerances.needs_case())
    doc["case"], doc["binding"] = bound, binding
    src = "given by the caller"
    if fills is None:
        try:
            fills, src = load_exception_masks(bound)
        except ValueError as e:                                         # ambiguous / unreadable registry: fail closed
            return _fail_doc(doc, mode, tolname, f"exception-mask registry: {e}", "exception-mask registry unreadable")
    doc["exception_masks"] = src
    deck = case_deck(bound)
    opts = dict(deck.effective_options()) if deck is not None else options_from_savepoints(rd)
    doc["effective_options"] = opts
    blockers = admission(tolerances, bound, ri, ci, rd, opts, manifest, cd) if mode == "prod" else []
    doc.update(compare(rd, cd, tolerances, only, fills, case=bound, mode=mode, deck=deck, roi=roi,
                       binding={"errors": errors, "blockers": blockers}))
    return doc
