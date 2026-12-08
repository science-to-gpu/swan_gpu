"""Strict evidence primitives shared by every SWAN_GPU gate, scorer and receipt (lane m2-evidence-lib, Fable Review #3 §4,
debt D-EVLIB).  Standard library only (works under `python3 -I`; never imports numpy).

Why this file exists [M]: 30 of 32 lanes failed critic Pass 1, mostly on the same handful of Python scorer traps
(FINDINGS E23, E31; ledger L0148-L0262).  Every helper below closes one of them by construction:

  * JSON evidence: duplicate member names at any depth, NaN / Infinity tokens, float overflow (1e309), NUL bytes,
    invalid UTF-8, lone surrogates, non-object documents ([1], null, "PASS")            -> loads_strict, require_dict
  * Python's bool <: int (False == 0, True == 1) and 1 == 1.0                           -> is_exact_*, exact_equal
  * "rc == 0" from a wrapper that was never bound, killed mutants judged on rc 2/124/139 -> rc_ok, mutant_killed
  * census rows: missing, extra, duplicate, non-string names, a str iterated as chars   -> check_exact_names
  * a stale gate.json surviving a crashed scorer under `|| true`, half-written JSON      -> unlink_stale, atomic_dump_json
  * CTest summaries without the "N tests failed" clause, skipped tests counted as pass   -> parse_ctest_summary
  * cuobjdump "No PTX file found" counted as a PTX entry, rc != 0 ignored               -> parse_cuobjdump_lptx
  * run.json with exit_code false / norm_end 1 / severe "0"                             -> run_json_ok
  * SWG_CPUS "4,5," / "61,,120" / "9-4"                                                 -> parse_cpu_list
  * receipts with empty / zero digests, missing, reordered or replayed steps             -> verify_receipt_chain
  * a tuple (ok, why) returned from a predicate and tested with `if` (always truthy)      -> every *_ok returns a bool,
    every check_* returns a list of error strings ([] = accepted), every parse_*/require_* raises EvidenceError.

The module also carries the anti-pattern lint behind scripts/agent/pre_critic.sh (lint_python_source /
lint_shell_source, rules in LINT_RULES); run it as a script: `python3 -I -B tests/lib/swg_evidence.py lint FILE...`.
"""
import ast
import hashlib
import json
import math
import os
import re
import sys
import tempfile

__all__ = [
    "EvidenceError", "StrictJSONError", "StrictKVError",
    "loads_strict", "load_strict", "load_strict_bytes", "try_load_strict", "loads_jsonl_strict", "dumps_strict",
    "canonical_json_bytes", "parse_kv_strict", "load_kv_strict",
    "is_exact_int", "is_exact_num", "is_exact_bool", "is_hex64", "is_real_digest", "is_nonempty_str",
    "exact_equal", "diff_paths", "require_dict", "check_exact_names", "check_unique_strings",
    "unlink_stale", "atomic_dump_json", "rc_ok", "mutant_killed",
    "parse_ctest_summary", "parse_cuobjdump_lptx", "run_json_ok", "run_json_errors", "parse_cpu_list",
    "sha256_bytes", "sha256_file", "tree_manifest", "sha256_tree", "receipt_digest", "make_receipt",
    "verify_receipt_chain", "RECEIPT_SCHEMA", "EMPTY_SHA256", "ZERO_SHA256",
    "LINT_RULES", "lint_python_source", "lint_shell_source", "lint_file",
]


class EvidenceError(ValueError):
    """Evidence that a strict reader refuses (malformed, ambiguous or failing a fail-closed predicate)."""


class StrictJSONError(EvidenceError):
    """A JSON document with a non-finite number, NaN / Infinity token, duplicate member name, NUL byte or bad UTF-8."""


class StrictKVError(EvidenceError):
    """A `key: value` document with a duplicate / empty key, a line without separator, control bytes or bad UTF-8."""


# ================================================================================================== strict JSON
def _parse_float(tok):
    v = float(tok)
    if not math.isfinite(v):
        raise StrictJSONError(f"non-finite number {tok[:40]!r} (overflows float64)")
    return v


def _parse_constant(tok):
    raise StrictJSONError(f"non-finite constant {tok!r} is not JSON evidence")


def _pairs(pairs):
    out = {}
    for k, v in pairs:
        if k in out:
            raise StrictJSONError(f"duplicate member name {k[:60]!r}")
        out[k] = v
    return out


_SURROGATE = re.compile("[\ud800-\udfff]")


def _no_surrogates(o, depth=0):
    """A JSON `\\ud800` escape decodes to a lone surrogate: not a Unicode scalar, cannot be hashed / re-encoded as UTF-8."""
    t = type(o)
    if t is str:
        if _SURROGATE.search(o):
            raise StrictJSONError("lone UTF-16 surrogate in a string")
    elif t is dict:
        for k, v in o.items():
            _no_surrogates(k, depth + 1)
            _no_surrogates(v, depth + 1)
    elif t in (list, tuple):
        for v in o:
            _no_surrogates(v, depth + 1)


def loads_strict(text):
    """One JSON document (str, bytes or bytearray): finite numbers only, unique member names at every depth, no NUL byte,
    strict UTF-8 (bytes), no lone surrogate.  Integers stay exact Python ints.  Every refusal raises StrictJSONError."""
    if isinstance(text, (bytes, bytearray)):
        if b"\x00" in text:
            raise StrictJSONError("NUL byte in JSON evidence")
        try:
            text = bytes(text).decode("utf-8", errors="strict")
        except UnicodeDecodeError as e:
            raise StrictJSONError(f"invalid UTF-8: {e}") from None
    elif type(text) is not str:
        raise StrictJSONError(f"JSON evidence must be str or bytes, not {type(text).__name__}")
    if "\x00" in text:
        raise StrictJSONError("NUL byte in JSON evidence")
    try:
        doc = json.loads(text, parse_float=_parse_float, parse_constant=_parse_constant, object_pairs_hook=_pairs)
    except StrictJSONError:
        raise
    except (ValueError, RecursionError) as e:          # JSONDecodeError, int digit limit, nesting depth
        raise StrictJSONError(f"malformed JSON: {str(e)[:160]}") from None
    _no_surrogates(doc)
    return doc


def load_strict(path):
    """loads_strict of the bytes of a file.  A missing / unreadable file raises OSError (not an evidence verdict)."""
    with open(path, "rb") as f:
        return loads_strict(f.read())


def load_strict_bytes(path):
    """(document, raw bytes): for judges that also hash the exact bytes they judged (FINDINGS E31 d)."""
    with open(path, "rb") as f:
        raw = f.read()
    return loads_strict(raw), raw


def try_load_strict(path):
    """(document, None) or (None, reason): never raises; unreadable or malformed evidence fails closed with a reason."""
    try:
        return load_strict(path), None
    except (OSError, EvidenceError) as e:
        return None, f"{path}: {type(e).__name__}: {str(e)[:200]}"


def loads_jsonl_strict(text):
    """A JSON-lines document: every non-final line one strict JSON value; an empty line anywhere but the end refuses."""
    if isinstance(text, (bytes, bytearray)):
        if b"\x00" in text:
            raise StrictJSONError("NUL byte in JSONL evidence")
        try:
            text = bytes(text).decode("utf-8", errors="strict")
        except UnicodeDecodeError as e:
            raise StrictJSONError(f"invalid UTF-8: {e}") from None
    elif type(text) is not str:
        raise StrictJSONError(f"JSONL evidence must be str or bytes, not {type(text).__name__}")
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    out = []
    for i, ln in enumerate(lines, 1):
        if not ln.strip():
            raise StrictJSONError(f"line {i}: empty JSONL record")
        try:
            out.append(loads_strict(ln))
        except StrictJSONError as e:
            raise StrictJSONError(f"line {i}: {e}") from None
    return out


def _check_keys(o, path="$"):
    """json.dumps silently turns int / bool / None keys into strings ({1: a, "1": b} -> duplicate "1"): refuse them."""
    t = type(o)
    if t is dict:
        for k, v in o.items():
            if type(k) is not str:
                raise StrictJSONError(f"{path}: non-string member name {k!r}")
            _check_keys(v, f"{path}.{k}")
    elif t in (list, tuple):
        for i, v in enumerate(o):
            _check_keys(v, f"{path}[{i}]")


def dumps_strict(obj, indent=1):
    """Evidence JSON text: sorted keys, no NaN / Infinity (ValueError -> StrictJSONError), string keys only, no lone
    UTF-16 surrogate (loads_strict would refuse the output), final \\n."""
    _check_keys(obj)
    _no_surrogates(obj)
    try:
        return json.dumps(obj, indent=indent, sort_keys=True, allow_nan=False) + "\n"
    except (ValueError, TypeError) as e:
        raise StrictJSONError(f"not JSON evidence: {e}") from None


def canonical_json_bytes(obj):
    """The canonical byte form that receipts hash: sorted keys, no whitespace, UTF-8, no NaN, string keys only."""
    _check_keys(obj)
    _no_surrogates(obj)
    try:
        return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False, ensure_ascii=False).encode("utf-8")
    except (ValueError, TypeError, UnicodeEncodeError) as e:
        raise StrictJSONError(f"not canonical JSON evidence: {e}") from None


# ================================================================================================== strict key: value
_KV_CTRL = re.compile(r"[\x00-\x1f\x7f]")


def parse_kv_strict(src):
    """A strict `key: value` document (cmake/oracle_pin.txt style).  `src` is the content (str, bytes, bytearray) or an
    os.PathLike (pathlib.Path) naming a file; a plain str is always CONTENT (use load_kv_strict for a str path).
    Blank lines and lines starting with '#' are skipped.  Refused (StrictKVError): NUL / control bytes (CR, TAB, ESC...),
    invalid UTF-8, a line without ':', an empty key, a key with whitespace, a line starting with whitespace, duplicate
    keys.  The value is the text after the first ':' with surrounding spaces stripped (may be empty)."""
    if isinstance(src, os.PathLike):
        with open(src, "rb") as f:
            src = f.read()
    if isinstance(src, (bytes, bytearray)):
        if b"\x00" in src:
            raise StrictKVError("NUL byte")
        try:
            src = bytes(src).decode("utf-8", errors="strict")
        except UnicodeDecodeError as e:
            raise StrictKVError(f"invalid UTF-8: {e}") from None
    elif type(src) is not str:
        raise StrictKVError(f"KV evidence must be str, bytes or a path, not {type(src).__name__}")
    if src.startswith("﻿"):
        raise StrictKVError("byte order mark")
    out = {}
    for i, ln in enumerate(src.split("\n"), 1):
        if _KV_CTRL.search(ln):
            raise StrictKVError(f"line {i}: control byte")
        if not ln or ln.startswith("#"):
            continue
        if ln[0] == " ":
            raise StrictKVError(f"line {i}: leading whitespace (continuation lines are ambiguous)")
        if ":" not in ln:
            raise StrictKVError(f"line {i}: no ':' separator")
        k, v = ln.split(":", 1)
        if not k:
            raise StrictKVError(f"line {i}: empty key")
        if k != k.strip() or any(c.isspace() for c in k):
            raise StrictKVError(f"line {i}: whitespace in key {k!r}")
        if k in out:
            raise StrictKVError(f"line {i}: duplicate key {k!r}")
        out[k] = v.strip(" ")
    return out


def load_kv_strict(path):
    """parse_kv_strict of a file named by a str or os.PathLike."""
    with open(path, "rb") as f:
        return parse_kv_strict(f.read())


# ================================================================================================== type-exact predicates
_HEX64 = re.compile(r"[0-9a-f]{64}")
EMPTY_SHA256 = hashlib.sha256(b"").hexdigest()
ZERO_SHA256 = "0" * 64


def is_exact_int(x):
    """An int that is not a bool (`isinstance(True, int)` is True and `False == 0` in Python)."""
    return type(x) is int


def is_exact_num(x):
    """A finite int or float, never a bool, never NaN / +-inf, never a numeric string."""
    return type(x) is int or (type(x) is float and math.isfinite(x))


def is_exact_bool(x):
    """True or False exactly (not 0 / 1, not "true")."""
    return type(x) is bool


def is_hex64(x):
    """A lowercase 64-hex-digit string (a sha256 hexdigest) - fullmatch, so a trailing newline is refused."""
    return type(x) is str and _HEX64.fullmatch(x) is not None


def is_real_digest(x):
    """is_hex64 and neither the all-zero placeholder nor sha256 of zero bytes (an empty / never-written file)."""
    return is_hex64(x) and x != ZERO_SHA256 and x != EMPTY_SHA256


def is_nonempty_str(x):
    """A str (not bytes) with at least one non-whitespace character."""
    return type(x) is str and x.strip() != ""


# ================================================================================================== structural equality
_JSON_SCALARS = (str, int, float, bool, type(None))


def _ptr(path, key):
    return f"{path}/{str(key).replace('~', '~0').replace('/', '~1')}"


def _diff(a, b, path, out, limit):
    if limit is not None and len(out) >= limit:
        return
    where = path or "/"
    ta, tb = type(a), type(b)
    if ta is not tb:                                     # type FIRST: True == 1 and 1 == 1.0 never reach a `==`
        out.append(f"{where}: type {ta.__name__} != {tb.__name__}")
        return
    if ta is dict:
        ka, kb = set(a), set(b)
        for k in sorted(ka | kb, key=repr):
            if type(k) is not str:
                out.append(f"{_ptr(path, k)}: non-string member name {k!r}")
            elif k not in a:
                out.append(f"{_ptr(path, k)}: only in second")
            elif k not in b:
                out.append(f"{_ptr(path, k)}: only in first")
            else:
                _diff(a[k], b[k], _ptr(path, k), out, limit)
            if limit is not None and len(out) >= limit:
                return
    elif ta is list:
        if len(a) != len(b):
            out.append(f"{where}: list length {len(a)} != {len(b)}")
        for i, (x, y) in enumerate(zip(a, b)):        # always recurse, also after a length mismatch
            _diff(x, y, _ptr(path, i), out, limit)
            if limit is not None and len(out) >= limit:
                return
    elif ta is float:
        if not (math.isfinite(a) and math.isfinite(b)):
            out.append(f"{where}: non-finite float {a!r} / {b!r}")
        elif repr(a) != repr(b):                         # bit-exact round trip: -0.0 != 0.0
            out.append(f"{where}: {a!r} != {b!r}")
    elif ta in _JSON_SCALARS:
        if a != b:
            out.append(f"{where}: {str(a)[:40]!r} != {str(b)[:40]!r}")
    else:
        out.append(f"{where}: unsupported non-JSON type {ta.__name__}")


def diff_paths(a, b, limit=None):
    """JSON-pointer paths where two JSON values differ, type-exact: types are compared before any `!=` (bool is not int,
    int is not float, tuple is not list), dicts and lists always recursed, floats compared by repr (-0.0 != 0.0), any
    NaN / inf refused, non-JSON types refused.  [] = identical."""
    out = []
    _diff(a, b, "", out, limit)
    return out


def exact_equal(a, b):
    """Type-exact JSON equality (diff_paths(a, b) == [])."""
    return not diff_paths(a, b, limit=1)


# ================================================================================================== census / schema
def require_dict(obj, required_keys=(), exact=True, optional_keys=(), what="document"):
    """Return obj if it is a JSON object (`type(obj) is dict`) holding every required key; with exact=True no key outside
    required_keys + optional_keys.  Raises EvidenceError otherwise ([1], null, "PASS", 1 are not evidence objects)."""
    if type(obj) is not dict:
        raise EvidenceError(f"{what}: expected a JSON object, got {type(obj).__name__} {str(obj)[:40]!r}")
    req, opt = list(required_keys), list(optional_keys)
    if isinstance(required_keys, (str, bytes)) or isinstance(optional_keys, (str, bytes)):
        raise EvidenceError(f"{what}: key lists must be sequences of names, not a string")
    if len(set(req)) != len(req) or len(set(opt)) != len(opt) or set(req) & set(opt):
        raise EvidenceError(f"{what}: duplicate names in the key specification")
    missing = [k for k in req if k not in obj]
    extra = sorted((k for k in obj if k not in req and k not in opt), key=repr) if exact else []
    if missing or extra:
        raise EvidenceError(f"{what}: missing keys {missing[:8]} extra keys {extra[:8]}")
    return obj


def _as_name_list(items, what):
    if items is None or isinstance(items, (str, bytes, bytearray)):
        return None, [f"{what}: expected a sequence of names, got {type(items).__name__} {str(items)[:40]!r}"]
    try:
        return list(items), []
    except TypeError:
        return None, [f"{what}: not iterable ({type(items).__name__})"]


def check_exact_names(found, expected):
    """Census: the names found must be exactly the expected ones - every one present once, none extra, none twice, all
    non-empty str.  Returns a list of error strings ([] = exact census).  A str is never iterated as characters."""
    f, errs = _as_name_list(found, "found")
    e, errs2 = _as_name_list(expected, "expected")
    errs += errs2
    if errs:
        return errs
    for what, seq in (("found", f), ("expected", e)):
        bad = [x for x in seq if not is_nonempty_str(x)]
        if bad:
            errs.append(f"{what}: non-string or empty names {[repr(x)[:30] for x in bad[:5]]}")
        seen, dup = set(), []
        for x in seq:
            k = (type(x).__name__, x) if not isinstance(x, (list, dict, set)) else (type(x).__name__, repr(x))
            if k in seen:
                dup.append(x)
            seen.add(k)
        if dup:
            errs.append(f"{what}: duplicate names {[repr(x)[:30] for x in dup[:5]]}")
    fs = {x for x in f if type(x) is str}
    es = {x for x in e if type(x) is str}
    missing, extra = sorted(es - fs), sorted(fs - es)
    if missing:
        errs.append(f"missing names {missing[:8]} ({len(missing)})")
    if extra:
        errs.append(f"extra names {extra[:8]} ({len(extra)})")
    return errs


def check_unique_strings(items, required=None):
    """items: a list/tuple of unique non-empty str; with `required`, every required name present.  Returns errors."""
    if type(items) not in (list, tuple):
        return [f"expected a list of names, got {type(items).__name__} {str(items)[:40]!r}"]
    errs = []
    bad = [x for x in items if not is_nonempty_str(x)]
    if bad:
        errs.append(f"non-string or empty names {[repr(x)[:30] for x in bad[:5]]}")
    strs = [x for x in items if type(x) is str]
    dup = sorted({x for x in strs if strs.count(x) > 1})
    if dup:
        errs.append(f"duplicate names {dup[:8]}")
    if required is not None:
        r, rerr = _as_name_list(required, "required")
        if rerr:
            return errs + rerr
        missing = [x for x in r if x not in strs]
        if missing:
            errs.append(f"missing required names {missing[:8]} ({len(missing)})")
    return errs


# ================================================================================================== atomic evidence I/O
def unlink_stale(path):
    """Delete a previous evidence file BEFORE the producer runs, so a crashed producer cannot leave an old PASS behind
    (FINDINGS E31 a).  Returns True if a file was removed.  Refuses a directory (IsADirectoryError)."""
    if os.path.isdir(path) and not os.path.islink(path):
        raise IsADirectoryError(f"unlink_stale refuses a directory: {path}")
    try:
        os.unlink(path)
        return True
    except FileNotFoundError:
        return False


def atomic_dump_json(obj, path, indent=1):
    """Write evidence JSON atomically: serialise first (NaN / non-str keys raise before anything is touched), write a temp
    file in the same directory, fsync, os.replace, fsync the directory.  Returns the sha256 of the bytes written."""
    data = dumps_strict(obj, indent=indent).encode("utf-8")
    d = os.path.dirname(os.path.abspath(path))
    fd, tmp = tempfile.mkstemp(prefix="." + os.path.basename(path) + ".", suffix=".tmp", dir=d)
    try:
        with os.fdopen(fd, "wb") as f:
            os.fchmod(f.fileno(), 0o644)                 # mkstemp creates 0600; evidence is read by other agents
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    try:
        dfd = os.open(d, os.O_RDONLY)
        try:
            os.fsync(dfd)
        finally:
            os.close(dfd)
    except OSError:
        pass
    return sha256_bytes(data)


# ================================================================================================== rc binding
def rc_ok(rc):
    """A bound wrapper exit status that is exactly int 0 (None = never ran, False is not 0, "0" is not 0)."""
    return type(rc) is int and rc == 0


def mutant_killed(wrapper_rc, compared, mismatches):
    """FINDINGS E23 c: a mutant counts as killed ONLY when the wrapper exited 0 and the comparator completed and saw a
    mismatch (compared > 0, mismatches > 0).  rc 2 / 124 / 139 / a signal / a timeout never kill a mutant."""
    return (rc_ok(wrapper_rc) and type(compared) is int and type(mismatches) is int
            and compared > 0 and 0 < mismatches <= compared)


# ================================================================================================== tool output parsers
_CTEST_SUMMARY = re.compile(r"(?m)^(\d{1,3})% tests passed(?:, (\d+) tests? failed)? out of (\d+)[ \t]*\r?$")
_CTEST_SUMMARY_LOOSE = re.compile(r"tests passed")
_CTEST_TESTLINE = re.compile(r"(?m)^\s*(\d+)/(\d+)\s+Test\s+#(\d+):\s+(\S+)\s+\.*\s*(.*?)\s+[\d.]+\s+sec\s*$")
_CTEST_BAD_MARKERS = ("The following tests FAILED", "The following tests did not run", "Errors while running CTest",
                      "No tests were found", "***Failed", "***Not Run", "***Timeout", "***Exception", "***Skipped")


def parse_ctest_summary(text, required_min=None, expected_total=None, require_test_lines=False):
    """Parse a CTest log and fail closed.  Accepts both summary forms
         "100% tests passed, 0 tests failed out of N"   and   "100% tests passed out of N"
    and refuses (EvidenceError): no summary / more than one / an unanchored one, pct != 100, failed != 0, N == 0,
    N < required_min, N != expected_total, any failure / not-run / skipped / timeout marker, any per-test line whose
    status is not "Passed" or whose denominator is not N; with require_test_lines, exactly N distinct test lines.
    Returns {"pct": 100, "failed": 0, "total": N, "line": <summary line>}."""
    if isinstance(text, (bytes, bytearray)):
        try:
            text = bytes(text).decode("utf-8", errors="strict")
        except UnicodeDecodeError as e:
            raise EvidenceError(f"ctest log is not UTF-8: {e}") from None
    if type(text) is not str:
        raise EvidenceError(f"ctest log must be str, not {type(text).__name__}")
    for name, v in (("required_min", required_min), ("expected_total", expected_total)):
        if v is not None and not (type(v) is int and v >= 1):
            raise EvidenceError(f"{name} must be an int >= 1 or None, got {v!r}")
    ms = list(_CTEST_SUMMARY.finditer(text))
    if len(ms) != 1:
        raise EvidenceError(f"expected exactly one anchored ctest summary line, found {len(ms)}")
    if len(_CTEST_SUMMARY_LOOSE.findall(text)) != 1:
        raise EvidenceError("a second (unanchored) 'tests passed' summary text is present")
    m = ms[0]
    pct, failed, total = int(m.group(1)), int(m.group(2) or 0), int(m.group(3))
    if pct != 100 or failed != 0:
        raise EvidenceError(f"ctest: {pct}% passed, {failed} failed")
    if total < 1:
        raise EvidenceError("ctest ran 0 tests")
    if required_min is not None and total < required_min:
        raise EvidenceError(f"ctest ran {total} tests < required minimum {required_min}")
    if expected_total is not None and total != expected_total:
        raise EvidenceError(f"ctest ran {total} tests != expected {expected_total}")
    for mk in _CTEST_BAD_MARKERS:
        if mk in text:
            raise EvidenceError(f"ctest log carries failure marker {mk!r}")
    seen = set()
    for t in _CTEST_TESTLINE.finditer(text):
        idx, den, status = int(t.group(1)), int(t.group(2)), t.group(5).strip()
        if den != total:
            raise EvidenceError(f"test line {t.group(0).strip()[:60]!r} denominator {den} != summary {total}")
        if status != "Passed":
            raise EvidenceError(f"test {t.group(4)!r} status {status[:40]!r}")
        if idx in seen or not 1 <= idx <= total:
            raise EvidenceError(f"test line index {idx} duplicated or out of 1..{total}")
        seen.add(idx)
    if require_test_lines and len(seen) != total:
        raise EvidenceError(f"{len(seen)} per-test result lines != {total}")
    return {"pct": pct, "failed": failed, "total": total, "line": m.group(0).strip()}


_PTX_LINE = re.compile(r"PTX file\s+(\d+):\s*(\S.*)")
_ELF_LINE = re.compile(r"ELF file\s+(\d+):\s*(\S.*)")
# a cuobjdump diagnostic: "cuobjdump fatal|error|warning? ..." at line start, or a "fatal :" / "error :" tag; a path such as
# /tmp/error/libswg.so inside an info note is not one (Pass-1 minor 1)
_PTX_DIAG = re.compile(r"(?im)^\s*cuobjdump\s+(?:fatal|error)\b.*$|^.*\b(?:fatal|error)\s+:.*$")
_PTX_HOST_ONLY = re.compile(r"cuobjdump info\s*:\s*File '[^'\n]*' does not contain device code")


def _text(x, what):
    if isinstance(x, (bytes, bytearray)):
        try:
            return bytes(x).decode("utf-8", errors="strict")
        except UnicodeDecodeError as e:
            raise EvidenceError(f"{what} is not UTF-8: {e}") from None
    if type(x) is not str:
        raise EvidenceError(f"{what} must be str or bytes, not {type(x).__name__}")
    return x


def parse_cuobjdump_lptx(rc, stdout, stderr, *, allow_host_only=False):
    """Number of embedded PTX files from `cuobjdump -lptx <file>` (stdout and stderr captured SEPARATELY).
    Fails closed (EvidenceError): rc not exactly int 0 - except rc != 0 with allow_host_only=True and "does not contain
    device code" in the output (pure host object, returns 0); a "fatal" / "error" on stderr; any stdout line that is not
    "PTX file <k>: <name>", "ELF file <k>: <name>" or a "cuobjdump info" note; PTX indices not exactly 1..n.
    Only lines that START with "PTX file" count: "cuobjdump info : No PTX file found" is never a PTX entry."""
    out, err = _text(stdout, "stdout"), _text(stderr, "stderr")
    if type(rc) is not int:
        raise EvidenceError(f"cuobjdump rc must be an int, got {rc!r}")
    diag = _PTX_DIAG.search(out) or _PTX_DIAG.search(err)
    if rc != 0:
        # host-only: rc != 0 is accepted ONLY for a clean "cuobjdump info ... does not contain device code" notice with
        # no PTX / ELF entry, no fatal / error diagnostic and nothing else on stdout or stderr (Pass-1 A2).
        if allow_host_only and not diag:
            lines = [ln.strip() for ln in (out + "\n" + err).splitlines() if ln.strip()]
            if lines and all(_PTX_HOST_ONLY.fullmatch(ln) for ln in lines):
                return 0
        raise EvidenceError(f"cuobjdump rc {rc}: {(err or out).strip()[:160]!r}")
    if diag:
        raise EvidenceError(f"cuobjdump reports an error: {diag.group(0).strip()[:160]!r}")
    idx = []
    for ln in out.splitlines():
        s = ln.rstrip()
        if not s or s.startswith("cuobjdump info"):
            continue
        m = _PTX_LINE.fullmatch(s)
        if m:
            idx.append(int(m.group(1)))
            continue
        if s.startswith("PTX file"):
            raise EvidenceError(f"malformed PTX entry line {s[:80]!r}")
        if _ELF_LINE.fullmatch(s):
            continue
        raise EvidenceError(f"unexpected cuobjdump stdout line {s[:80]!r}")
    if idx != list(range(1, len(idx) + 1)):
        raise EvidenceError(f"PTX entry indices {idx[:10]} are not 1..{len(idx)}")
    return len(idx)


def run_json_errors(doc):
    """Reasons a run.json document is not a clean finished run ([] = clean): a JSON object with exit_code exactly int 0,
    norm_end exactly True, status absent or exactly "ok", severe absent or exactly int 0."""
    if type(doc) is not dict:
        return [f"run.json is not a JSON object ({type(doc).__name__})"]
    errs = []
    ec = doc.get("exit_code")
    if not (type(ec) is int and ec == 0):
        errs.append(f"exit_code={ec!r} (need int 0)")
    if doc.get("norm_end") is not True:
        errs.append(f"norm_end={doc.get('norm_end')!r} (need true)")
    st = doc.get("status", "ok")
    if not (type(st) is str and st == "ok"):
        errs.append(f"status={st!r} (need 'ok')")
    sv = doc.get("severe", 0)
    if not (type(sv) is int and sv == 0):
        errs.append(f"severe={sv!r} (need int 0)")
    return errs


def run_json_ok(doc):
    """bool (never a truthy tuple): run_json_errors(doc) == []."""
    return not run_json_errors(doc)


_CPU_TOK = re.compile(r"(0|[1-9][0-9]{0,4})(?:-(0|[1-9][0-9]{0,4}))?")


def parse_cpu_list(spec, max_cpu=None):
    """A Linux CPU list ("4,5,10,11", "4-9,14-19") -> sorted tuple of distinct CPU numbers.  Refuses (EvidenceError):
    non-str, empty, whitespace (except one trailing newline of a sysfs file), empty segments ("4,5,", ",4", "61,,120"),
    reversed ranges ("9-4"), negatives, signs, leading zeros, strides, duplicates / overlaps, CPUs > max_cpu."""
    if type(spec) is not str:
        raise EvidenceError(f"CPU list must be a str, got {type(spec).__name__}")
    s = spec[:-1] if spec.endswith("\n") else spec
    if not s:
        raise EvidenceError("empty CPU list")
    cpus = []
    for seg in s.split(","):
        m = _CPU_TOK.fullmatch(seg)
        if not m:
            raise EvidenceError(f"bad CPU list segment {seg!r} in {spec!r}")
        lo = int(m.group(1))
        hi = int(m.group(2)) if m.group(2) is not None else lo
        if hi < lo:
            raise EvidenceError(f"reversed CPU range {seg!r}")
        cpus.extend(range(lo, hi + 1))
    if len(set(cpus)) != len(cpus):
        raise EvidenceError(f"duplicate / overlapping CPUs in {spec!r}")
    if max_cpu is not None:
        if type(max_cpu) is not int or max_cpu < 0:
            raise EvidenceError(f"max_cpu must be an int >= 0, got {max_cpu!r}")
        if max(cpus) > max_cpu:
            raise EvidenceError(f"CPU {max(cpus)} > max_cpu {max_cpu}")
    return tuple(sorted(cpus))


# ================================================================================================== digests and receipts
RECEIPT_SCHEMA = "swg-evidence-receipt-1"


def sha256_bytes(data):
    """sha256 hexdigest of bytes / bytearray / memoryview; a str is refused (its encoding would be a silent choice)."""
    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise TypeError(f"sha256_bytes needs bytes, got {type(data).__name__}")
    return hashlib.sha256(data).hexdigest()


def sha256_file(path):
    """sha256 hexdigest of a regular file (a directory or a missing path raises OSError)."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def tree_manifest(root, follow_symlinks=False):
    """{relative posix path: sha256} of every regular file under root, sorted.  A symlink (unless follow_symlinks) or a
    special file (fifo, socket, device) raises EvidenceError: it could change what a later reader sees."""
    if not os.path.isdir(root):
        raise EvidenceError(f"tree root is not a directory: {root}")
    out = {}
    for r, ds, fs in os.walk(root, followlinks=follow_symlinks):
        ds.sort()
        for name in list(ds):
            if os.path.islink(os.path.join(r, name)) and not follow_symlinks:
                raise EvidenceError(f"symlinked directory in evidence tree: {os.path.join(r, name)}")
        for name in sorted(fs):
            p = os.path.join(r, name)
            if os.path.islink(p) and not follow_symlinks:
                raise EvidenceError(f"symlink in evidence tree: {p}")
            if not os.path.isfile(p):
                raise EvidenceError(f"special file in evidence tree: {p}")
            out[os.path.relpath(p, root).replace(os.sep, "/")] = sha256_file(p)
    return dict(sorted(out.items()))


def sha256_tree(root, follow_symlinks=False):
    """One digest of a directory tree: sha256 over "<path>\\0<sha256>\\n" of tree_manifest, sorted by path (file names
    and contents bound; empty directories are not part of the digest)."""
    h = hashlib.sha256()
    for rel, digest in tree_manifest(root, follow_symlinks).items():
        h.update(rel.encode("utf-8") + b"\0" + digest.encode("ascii") + b"\n")
    return h.hexdigest()


def receipt_digest(receipt):
    """sha256 of canonical_json_bytes(receipt): the link value the next receipt stores in prev_sha256."""
    return sha256_bytes(canonical_json_bytes(receipt))


def make_receipt(step, outputs_sha256, prev=None, rc=0, **extra):
    """A chained step receipt: {schema, step, rc, prev_sha256 (receipt_digest of prev or null), outputs_sha256, ...}."""
    r = dict(extra)
    r.update({"schema": RECEIPT_SCHEMA, "step": step, "rc": rc,
              "prev_sha256": None if prev is None else receipt_digest(prev), "outputs_sha256": dict(outputs_sha256)})
    return r


def _safe_rel(rel):
    if not is_nonempty_str(rel) or rel.startswith("/") or "\\" in rel or "\x00" in rel:
        return False
    parts = rel.split("/")
    return all(p not in ("", ".", "..") for p in parts)


def _contained_regular(root, real_root, rel):
    """None if root/rel is a regular file reached without a symlink component and resolving inside real_root, else why."""
    cur = root
    for part in rel.split("/"):
        cur = os.path.join(cur, part)
        if os.path.islink(cur):
            return "symlink in output path (could point outside the evidence root)"
    if not os.path.lexists(cur):
        return "unreadable (FileNotFoundError)"
    real_p = os.path.realpath(cur)
    if os.path.commonpath([real_root, real_p]) != real_root:
        return "resolves outside the evidence root"
    if not os.path.isfile(real_p):
        return "not a regular file"
    return None


def verify_receipt_chain(receipts, expected_steps, root=None, allow_empty_outputs=False, allow_empty_files=False):
    """Errors of a receipt chain ([] = valid).  receipts: list of receipt dicts (make_receipt) in execution order.
    Checks: steps exactly == expected_steps (no missing / extra / duplicate / reordered step); schema; rc exactly int 0;
    prev_sha256 null for the first and receipt_digest(previous) for every later receipt (a replayed, edited or
    reordered receipt breaks the chain); outputs_sha256 a non-empty object (unless allow_empty_outputs) of safe relative
    paths to real digests (all-zero refused; sha256 of an empty file refused unless allow_empty_files); EVERY receipt
    (the last / only one too) must serialise canonically (no NaN / Infinity, non-str key, lone surrogate); an empty chain
    or empty expected_steps is an error; with root, every output re-hashed from disk and equal, as a regular file
    reached without any symlink component and resolving inside realpath(root)."""
    if type(receipts) not in (list, tuple):
        return [f"receipts must be a list, got {type(receipts).__name__}"]
    if type(expected_steps) in (list, tuple) and not expected_steps:
        return ["expected_steps is empty: an empty chain proves nothing"]
    serr = check_unique_strings(expected_steps if type(expected_steps) in (list, tuple) else None)
    if serr:
        return [f"expected_steps: {e}" for e in serr]
    if not receipts:
        return ["no receipts: an empty chain proves nothing"]
    errs = []
    real_root = None
    if root is not None:
        if not is_nonempty_str(root) or not os.path.isdir(root):
            return [f"root is not a directory: {root!r}"]
        real_root = os.path.realpath(root)
    steps = [r.get("step") if type(r) is dict else None for r in receipts]
    if steps != list(expected_steps):
        errs.append(f"steps {[str(s)[:30] for s in steps]} != expected {list(expected_steps)}")
    prev = None
    for i, r in enumerate(receipts):
        tag = f"receipt[{i}]"
        if type(r) is not dict:
            errs.append(f"{tag}: not a JSON object")
            prev = None
            continue
        tag = f"receipt[{i}] {str(r.get('step'))[:30]}"
        try:
            receipt_digest(r)
        except (EvidenceError, TypeError) as e:
            errs.append(f"{tag}: not canonical JSON evidence ({str(e)[:80]})")
        if r.get("schema") != RECEIPT_SCHEMA or type(r.get("schema")) is not str:
            errs.append(f"{tag}: schema {r.get('schema')!r}")
        if not rc_ok(r.get("rc")):
            errs.append(f"{tag}: rc {r.get('rc')!r} (need int 0)")
        want = None
        if i > 0:
            try:
                want = receipt_digest(prev) if type(prev) is dict else "<unverifiable>"
            except EvidenceError:
                want = "<unhashable previous receipt>"
        got = r.get("prev_sha256", "<absent>")
        if i == 0 and got is not None:
            errs.append(f"{tag}: first receipt must have prev_sha256 null, got {str(got)[:20]!r}")
        elif i > 0 and not (is_hex64(got) and got == want):
            errs.append(f"{tag}: prev_sha256 {str(got)[:16]!r} does not link to the previous receipt")
        outs = r.get("outputs_sha256")
        if type(outs) is not dict:
            errs.append(f"{tag}: outputs_sha256 is not an object")
        else:
            if not outs and not allow_empty_outputs:
                errs.append(f"{tag}: no outputs bound")
            for rel, dg in sorted(outs.items(), key=lambda kv: repr(kv[0])):
                if not _safe_rel(rel):
                    errs.append(f"{tag}: unsafe output path {rel!r}")
                    continue
                if not is_hex64(dg) or dg == ZERO_SHA256 or (dg == EMPTY_SHA256 and not allow_empty_files):
                    errs.append(f"{tag}: {rel}: not a real digest {str(dg)[:20]!r}")
                    continue
                if root is not None:
                    p = os.path.join(root, *rel.split("/"))
                    why = _contained_regular(root, real_root, rel)
                    if why:
                        errs.append(f"{tag}: {rel}: {why}")
                        continue
                    try:
                        disk = sha256_file(p)
                    except OSError as e:
                        errs.append(f"{tag}: {rel}: unreadable ({type(e).__name__})")
                        continue
                    if disk != dg:
                        errs.append(f"{tag}: {rel}: on-disk sha256 differs from receipt")
        prev = r
    return errs


# ================================================================================================== anti-pattern lint
LINT_RULES = {
    "syntax": "file does not compile (python compile() / bash -n)",
    "raw-json-load": "raw json.load/json.loads/JSONDecoder: use tests.lib.swg_evidence.load_strict/loads_strict (E23 a)",
    "isinstance-int-bool": "isinstance(x, int|Integral|Number) accepts bool: use type(x) is int / is_exact_int (E31 c)",
    "eq-bool-literal": "== True / == False / != True / != False: use `is True` / is_exact_bool (False == 0)",
    "git-show-main": "mutable `git show main:` base in a test: pin the base commit SHA (E31 b)",  # pre_critic: allow(git-show-main)
    "stale-gate-json": "`|| true` near a gate.json read without a prior `rm -f ...gate.json` (E31 a)",
    "whitespace": "trailing whitespace / space before tab / conflict marker / blank line at EOF (git diff --check)",
}
_PRAGMA = re.compile(r"#\s*pre_critic:\s*allow\(([a-z0-9,\- ]+)\)")
_JSON_EXEMPT = ("tests/lib/swg_evidence.py", "tools/swgcmp/strictjson.py")
_GIT_SHOW_MAIN = re.compile(r"\bgit\s+show\s+(?:origin/)?main:")
_INTISH = {"int", "Integral", "Number", "Real", "Rational", "Complex"}


def _allowed(lines, lo, hi, rule):
    for ln in range(lo, hi + 1):
        if 1 <= ln <= len(lines):
            for m in _PRAGMA.finditer(lines[ln - 1]):
                if rule in [x.strip() for x in m.group(1).split(",")]:
                    return True
    return False


def _whitespace(lines):
    out = []
    for i, ln in enumerate(lines, 1):
        body = ln[:-1] if ln.endswith("\r") else ln
        if ln.endswith("\r"):
            out.append((i, "whitespace", "carriage return"))
        elif re.search(r"[ \t]+$", body):
            out.append((i, "whitespace", "trailing whitespace"))
        if re.match(r"^\s* \t", body):
            out.append((i, "whitespace", "space before tab in indent"))
        if re.match(r"^(<{7}|>{7})( |$)|^={7}$", body):
            out.append((i, "whitespace", "conflict marker"))
    if len(lines) > 1 and lines[-1] == "" and lines[-2].strip() == "":
        out.append((len(lines) - 1, "whitespace", "blank line at EOF"))
    return out


def _name_of(node):
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return None


def _type_names(node):
    """Names in an isinstance class spec: `int`, `(int, float)`, PEP 604 `int | float | None`, nested mixes."""
    if isinstance(node, ast.Tuple):
        return [n for e in node.elts for n in _type_names(e)]
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
        return _type_names(node.left) + _type_names(node.right)
    return [_name_of(node)]


def _is_bool_guard(node, target):
    """`not isinstance(T, bool|(..bool..))`, `type(T) is not bool`, `type(T) is int` on the same expression T."""
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        c = node.operand
        if (isinstance(c, ast.Call) and _name_of(c.func) == "isinstance" and len(c.args) == 2
                and ast.dump(c.args[0]) == target and "bool" in _type_names(c.args[1])):
            return True
    if (isinstance(node, ast.Compare) and len(node.ops) == 1 and isinstance(node.left, ast.Call)
            and _name_of(node.left.func) == "type" and len(node.left.args) == 1 and ast.dump(node.left.args[0]) == target):
        rhs = _name_of(node.comparators[0])
        if isinstance(node.ops[0], ast.IsNot) and rhs == "bool":
            return True
        if isinstance(node.ops[0], (ast.Is, ast.Eq)) and rhs == "int":
            return True
    return False


def _is_bool_test(node, target):
    """`isinstance(T, bool)` or `type(T) is bool` (an early-out branch for bools)."""
    if (isinstance(node, ast.Call) and _name_of(node.func) == "isinstance" and len(node.args) == 2
            and ast.dump(node.args[0]) == target and "bool" in _type_names(node.args[1])):
        return True
    return (isinstance(node, ast.Compare) and len(node.ops) == 1 and isinstance(node.ops[0], (ast.Is, ast.Eq))
            and isinstance(node.left, ast.Call) and _name_of(node.left.func) == "type" and len(node.left.args) == 1
            and ast.dump(node.left.args[0]) == target and _name_of(node.comparators[0]) == "bool")


def _guarded(call, parents, target):
    """True if the isinstance call is bool-guarded: an enclosing `and` holds a guard on the same expression, it is the
    test of an `elif` / the else arm of a conditional expression after a bool test, or an earlier statement of the same
    block is `if isinstance(T, bool): return|raise|continue`."""
    node = call
    while True:
        p = parents.get(id(node))
        if p is None or isinstance(p, (ast.Lambda, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            return False
        if isinstance(p, ast.BoolOp) and isinstance(p.op, ast.And):
            if any(_is_bool_guard(v, target) for v in p.values if v is not node):
                return True
        if isinstance(p, ast.IfExp) and node is p.orelse and _is_bool_test(p.test, target):
            return True
        if isinstance(p, ast.If) and node is p.test:
            gp = parents.get(id(p))
            if isinstance(gp, ast.If) and gp.orelse == [p] and _is_bool_test(gp.test, target):
                return True
        if isinstance(p, ast.stmt):
            holder = parents.get(id(p))
            for field in ("body", "orelse", "finalbody"):
                seq = getattr(holder, field, None)
                if isinstance(seq, list) and any(x is p for x in seq):
                    k = [i for i, x in enumerate(seq) if x is p][0]
                    for prior in seq[:k]:
                        if (isinstance(prior, ast.If) and _is_bool_test(prior.test, target) and prior.body
                                and isinstance(prior.body[-1], (ast.Return, ast.Raise, ast.Continue))):
                            return True
            return False
        node = p


def lint_python_source(src, path="<src>"):
    """[(line, rule, message)] of one Python source; [(line, "syntax", ...)] if it does not compile."""
    lines = src.split("\n")
    try:
        tree = ast.parse(src, filename=path)
        compile(tree, path, "exec")
    except (SyntaxError, ValueError) as e:
        return [(getattr(e, "lineno", None) or 1, "syntax", str(e)[:160])]
    out = _whitespace(lines)
    norm = os.path.realpath(path).replace(os.sep, "/") if path != "<src>" else path
    json_exempt = any(norm.endswith(x) for x in _JSON_EXEMPT)
    parents = {}
    for node in ast.walk(tree):
        for ch in ast.iter_child_nodes(node):
            parents[id(ch)] = node
    json_mods, json_funcs = set(), set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name == "json":
                    json_mods.add(a.asname or "json")
                elif a.name == "json.decoder":                  # binds `json` (json.decoder.X) or the alias
                    json_mods.add(a.asname or "json")
        elif isinstance(node, ast.ImportFrom) and node.module in ("json", "json.decoder"):
            for a in node.names:
                if a.name == "*":
                    json_funcs.update(("load", "loads", "JSONDecoder"))
                elif a.name in ("load", "loads", "JSONDecoder"):
                    json_funcs.add(a.asname or a.name)
    hits = []
    for node in ast.walk(tree):
        lo = getattr(node, "lineno", None)
        if lo is None:
            continue
        hi = getattr(node, "end_lineno", lo) or lo
        if isinstance(node, ast.Call) and not json_exempt:
            f = node.func
            raw = ((isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name) and f.value.id in json_mods
                    and f.attr in ("load", "loads", "JSONDecoder"))
                   or (isinstance(f, ast.Name) and f.id in json_funcs)
                   or (isinstance(f, ast.Attribute) and f.attr in ("JSONDecoder", "load", "loads")
                       and isinstance(f.value, ast.Attribute) and f.value.attr == "decoder"
                       and isinstance(f.value.value, ast.Name) and f.value.value.id in json_mods))
            if raw:
                hits.append((lo, hi, "raw-json-load", f"raw {ast.unparse(f)}()"))
        if (isinstance(node, ast.Call) and _name_of(node.func) == "isinstance" and len(node.args) == 2
                and _INTISH & set(n for n in _type_names(node.args[1]) if n)):
            target = ast.dump(node.args[0])
            if not _guarded(node, parents, target):
                hits.append((lo, hi, "isinstance-int-bool", f"{ast.unparse(node)[:60]} accepts bool"))
        if isinstance(node, ast.Compare):
            operands = [node.left] + list(node.comparators)
            for k, op in enumerate(node.ops):
                if isinstance(op, (ast.Eq, ast.NotEq)):
                    for side in (operands[k], operands[k + 1]):
                        if isinstance(side, ast.Constant) and type(side.value) is bool:
                            hits.append((lo, hi, "eq-bool-literal", f"comparison with {side.value!r} via ==/!="))
        if isinstance(node, ast.Constant) and type(node.value) is str and _GIT_SHOW_MAIN.search(node.value):
            hits.append((lo, hi, "git-show-main", "string runs `git show main:`"))  # pre_critic: allow(git-show-main)
        if isinstance(node, (ast.List, ast.Tuple)):
            el = node.elts
            for k, e in enumerate(el):
                if isinstance(e, ast.Constant) and e.value == "show":
                    for later in el[k + 1:]:
                        first = later
                        if isinstance(later, ast.JoinedStr) and later.values:
                            first = later.values[0]
                        if (isinstance(first, ast.Constant) and type(first.value) is str
                                and re.match(r"(?:origin/)?main:", first.value)):
                            hits.append((lo, hi, "git-show-main", "argv runs `git show main:`"))  # pre_critic: allow(git-show-main)
    seen = set()
    for lo, hi, rule, msg in hits:
        if (lo, rule) in seen or _allowed(lines, lo, hi, rule):
            continue
        seen.add((lo, rule))
        out.append((lo, rule, msg))
    return sorted(out)


_SH_OR_TRUE = re.compile(r"\|\|\s*(?:true|:)(?:\s|;|\)|$)")
_SH_RM_GATE = re.compile(r"\brm\s+(?:-[A-Za-z]*f[A-Za-z]*\s+)+[^;&|\n]*?(?<![^\s/\"'=])gate\.json(?=$|[\s\"'`;|&)])",
                         re.M)
_SH_PRODUCER = re.compile(r"python|\$\{?PY\b|\.py\b|score|gate|judge|verify|summary")   # a judge / producer command
_SH_MSG = re.compile(r"\s*(?:echo|printf)\b")                                          # messages are not reads
_SH_JSON = re.compile(r"\bjson\.loads?\s*\(")
_SH_ISINST = re.compile(r"\bisinstance\s*\([^()]*,\s*\(?[^)]*\b(?:int|Integral|Number)\b")
_SH_EQBOOL = re.compile(r"[=!]=\s*(?:True|False)\b|\b(?:True|False)\s*[=!]=")


def lint_shell_source(src, path="<src>"):
    """[(line, rule, message)] of one shell script (bash -n is run separately by pre_critic.sh).  Also scans embedded
    Python (heredocs, python3 -c) line-wise for raw json.load(s), isinstance(.., int) and == True/False."""
    lines = src.split("\n")
    out = _whitespace(lines)
    code = [("" if ln.lstrip().startswith("#") else ln) for ln in lines]
    hits = []
    for i, ln in enumerate(code, 1):
        if not ln:
            continue
        if _GIT_SHOW_MAIN.search(ln):
            hits.append((i, "git-show-main", "runs `git show main:`"))  # pre_critic: allow(git-show-main)
        if _SH_JSON.search(ln):
            hits.append((i, "raw-json-load", "embedded raw json.load(s)"))
        if _SH_ISINST.search(ln) and "bool" not in ln:
            hits.append((i, "isinstance-int-bool", "embedded isinstance(.., int) without bool guard"))
        if _SH_EQBOOL.search(ln):
            hits.append((i, "eq-bool-literal", "embedded == True/False"))
        m = _SH_OR_TRUE.search(ln)
        if m and _SH_PRODUCER.search(re.split(r";|&&|\$\(|`|\(", ln[:m.start()])[-1]):
            window = "\n".join(w for w in code[i - 1:i + 8] if not _SH_MSG.match(w))
            if "gate.json" in window:
                before = "\n".join(code[:i - 1]) + "\n" + ln[:m.start()]
                if not _SH_RM_GATE.search(before):
                    hits.append((i, "stale-gate-json", "`|| true` with a gate.json read and no prior rm -f"))
    for i, rule, msg in hits:
        if not _allowed(lines, i, i, rule):
            out.append((i, rule, msg))
    return sorted(out)


def file_kind(path):
    """'python', 'shell' or None from the extension or the shebang."""
    if path.endswith(".py"):
        return "python"
    if path.endswith((".sh", ".bash")):
        return "shell"
    try:
        with open(path, "rb") as f:
            first = f.readline(200)
    except OSError:
        return None
    if first.startswith(b"#!"):
        if b"python" in first:
            return "python"
        if re.search(rb"\b(ba)?sh\b", first):
            return "shell"
    return None


def lint_file(path):
    """(kind, [(line, rule, message)]) for one file; kind None = not a Python / shell file (not linted)."""
    kind = file_kind(path)
    if kind is None:
        return None, []
    with open(path, "rb") as f:
        raw = f.read()
    try:
        src = raw.decode("utf-8", errors="strict")
    except UnicodeDecodeError as e:
        return kind, [(1, "syntax", f"not UTF-8: {e}")]
    if "\x00" in src:
        return kind, [(1, "syntax", "NUL byte")]
    return kind, (lint_python_source(src, path) if kind == "python" else lint_shell_source(src, path))


def _main(argv):
    """`lint FILE...`: prints `CHECK PASS|FAIL lint <file>` per file, `CHECK SKIP ...` for other kinds and
    `<file>:<line>: <rule>: <message>` per finding.  Exit 0 iff every linted file is clean."""
    if not argv or argv[0] != "lint":
        print("usage: swg_evidence.py lint FILE...", file=sys.stderr)
        return 2
    rc = 0
    for p in argv[1:]:
        if not os.path.isfile(p):
            print(f"{p}:0: missing: file not found")
            print(f"CHECK FAIL lint {p}")
            rc = 1
            continue
        kind, finds = lint_file(p)
        if kind is None:
            print(f"CHECK SKIP lint {p} (not python/shell)")
            continue
        for ln, rule, msg in finds:
            print(f"{p}:{ln}: {rule}: {msg}")
        print(f"CHECK {'FAIL' if finds else 'PASS'} lint[{kind}] {p}")
        rc |= 1 if finds else 0
    return rc


if __name__ == "__main__":
    sys.exit(_main(sys.argv[1:]))
