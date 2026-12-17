"""Drop-in `swanrun` for SWAN_GPU plus the shared low-level helpers of swg_batch.

`swg-batch swanrun -input <casename>` mirrors SWAN 41.51's `swanrun` script: `<casename>.swn` is staged as `INPUT`,
the hosted binary (`swangpu`) runs in the work directory, `PRINT` is copied to `<casename>.prt` and a non-empty
`Errfile` to `<casename>.erf`.  Unlike the shell script it fails closed: the exit code is 0 only for a verified
normal end (rc 0, `norm_end` present, no fatal `Errfile` line, a strict `swg_run.jsonl` dispatch record whose every
dispatch has `advance_status` 0 or 1, and `-4` never accepted).

Exit codes: 0 PASS, 1 SWAN / SWAN_GPU failure, 2 usage or input error, 3 timeout, 4 fail-closed GPU refusal
(`advance_status == -4`, `SWG_FALLBACK=none`).

Shared helpers here (used by manifest.py / runner.py): strict JSON (tools/swgcmp/strictjson.py, loaded by file path so
the numpy-based swgcmp package is never imported), SHA-256, atomic JSON writes, a SWAN 41.51 LEESEL-typed INPUT lexer
(ocpcre.ftn:1650-1925, same rules as tools/swg_viz/export.py) and the process-group bounded subprocess runner.
"""

import hashlib
import importlib.util
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time

if not __package__:  # pragma: no cover - imported as a top-level module only by mistake
    raise ImportError("import swg_batch.swanrun as part of the swg_batch package")

from . import SWANRUN_RECEIPT_FORMAT, __version__

_TOOLS_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load_strictjson():
    """tools/swgcmp/strictjson.py as a standalone module (the swgcmp package __init__ pulls in numpy)."""
    path = os.path.join(_TOOLS_DIR, "swgcmp", "strictjson.py")
    spec = importlib.util.spec_from_file_location("_swg_batch_strictjson", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load strict JSON reader {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_strictjson = _load_strictjson()
loads_strict = _strictjson.loads_strict
StrictJSONError = _strictjson.StrictJSONError

EXIT_OK, EXIT_FAIL, EXIT_USAGE, EXIT_TIMEOUT, EXIT_NO_FALLBACK = 0, 1, 2, 3, 4
SWG_OK, SWG_CPU_PATH, SWG_ERR_NO_FALLBACK = 0, 1, -4


class BatchError(Exception):
    """A typed, fail-closed refusal of swg_batch (input, plan, protocol or verification error)."""

    def __init__(self, message, kind="input"):
        super().__init__(message)
        self.kind = kind


# ============================================================================================ files, hashes, JSON
def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def dumps_json(obj):
    """Canonical JSON text of an evidence document: NaN / Infinity refused (allow_nan=False)."""
    return json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n"


def atomic_write_bytes(path, data):
    """Write via a per-process AND per-thread temp file + rename (concurrent writers never share a temp file); a missing
    parent directory is created."""
    d = os.path.dirname(os.path.abspath(path)) or "."
    os.makedirs(d, exist_ok=True)
    tmp = os.path.join(d, f".{os.path.basename(path)}.tmp.{os.getpid()}.{threading.get_ident()}")
    try:
        with open(tmp, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.lexists(tmp):
            os.unlink(tmp)


def atomic_write_json(path, obj):
    text = dumps_json(obj)
    loads_strict(text)  # never publish what the strict reader would refuse
    atomic_write_bytes(path, text.encode("utf-8"))


def read_json_strict(path):
    with open(path, "rb") as f:
        return loads_strict(f.read())


def utc_now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


# ==================================================================================== SWAN 41.51 INPUT lexer
class Tok:
    """One LEESEL element: kind KEY / INT / REAL / CHAR / EMPT / OTHR / NREP / LPAREN."""

    __slots__ = ("kind", "text", "val", "line")

    def __init__(self, kind, text, val, line):
        self.kind, self.text, self.val, self.line = kind, text, val, line

    def __repr__(self):
        return f"Tok({self.kind},{self.text!r})"


_DELIMS = frozenset(" \t\r,;!$&/('")
_NUM_START = frozenset("+-0123456789.")
_KEY_CONT = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_.")


def lex_swan(text):
    """Logical statements of a SWAN INPUT text (list of lists of Tok).  Rules of ocpcre.ftn LEESEL: `!` comments to the
    end of line, `$ ... $` paired / `$ ...` end-of-line comments (commands resume after a closing `$`), quoted strings
    with `''` escapes, `&` / token-start `_` continuation, `;` and `/` end-of-record statement breaks (ocpcre.ftn:1682),
    `=` / `:` after a keyword."""
    stmts, cur, continued = [], [], False
    for line_no, line in enumerate(text.splitlines(), start=1):
        n, i, line_cont = len(line), 0, False
        if not continued and cur:
            stmts.append(cur)
            cur = []
        while i < n:
            ch = line[i]
            if ch in " \t\r":
                i += 1
            elif ch == "!":
                break
            elif ch == "$":
                j = line.find("$", i + 1)
                if j < 0:
                    break
                i = j + 1
            elif ch in ";/":
                # `;` and `/` are both SWAN's end-of-record mark (ocpcre.ftn:1682-1688 INDEX(';/',KAR) -> ELTYPE 'EOR'),
                # exactly like the end of a line: the next keyword starts a new command.
                if cur:
                    stmts.append(cur)
                    cur = []
                i += 1
            elif ch == "(":
                cur.append(Tok("LPAREN", "(", "(", line_no))
                i += 1
            elif ch in "&_":
                line_cont = True
                break
            elif ch == ",":
                cur.append(Tok("EMPT", ",", None, line_no))
                i += 1
            elif ch == "'":
                s, chars, closed = i, [], False
                i += 1
                while i < n:
                    if line[i] == "'":
                        if i + 1 < n and line[i + 1] == "'":
                            chars.append("'")
                            i += 2
                            continue
                        i += 1
                        closed = True
                        break
                    chars.append(line[i])
                    i += 1
                if not closed:
                    cur.append(Tok("OTHR", line[s:i], line[s:i], line_no))
                    break
                cur.append(Tok("CHAR", line[s:i], "".join(chars), line_no))
                while i < n and line[i] in " \t":
                    i += 1
                if i < n and line[i] == ",":
                    i += 1
            elif ch.isascii() and ch.isalpha():
                s = i
                i += 1
                while i < n and line[i] in _KEY_CONT:
                    i += 1
                cur.append(Tok("KEY", line[s:i], line[s:i].upper(), line_no))
                while i < n and line[i] in " \t":
                    i += 1
                if i < n and line[i] in "=:":
                    i += 1
            elif ch in _NUM_START:
                i = _lex_number(line, i, line_no, cur)
            else:
                s = i
                i += 1
                while i < n and line[i] not in _DELIMS:
                    i += 1
                cur.append(Tok("OTHR", line[s:i], line[s:i], line_no))
        if line_cont:
            continued = True
        else:
            if cur:
                stmts.append(cur)
                cur = []
            continued = False
    if cur:
        stmts.append(cur)
    return stmts


def _lex_number(line, i, line_no, cur):
    n, s = len(line), i
    if line[i] in "+-":
        i += 1
    digits = is_real = False
    while i < n and line[i].isdigit():
        digits = True
        i += 1
    if i < n and line[i] == ".":
        is_real = True
        i += 1
        while i < n and line[i].isdigit():
            digits = True
            i += 1
    bad = not digits
    if not bad and i < n and line[i] in "DdEe^":
        is_real = True
        i += 1
        if i < n and line[i] in "+-":
            i += 1
        exp = False
        while i < n and line[i].isdigit():
            exp = True
            i += 1
        bad = not exp
    if not bad and i < n and line[i] not in _DELIMS and line[i] != "*":
        bad = True
    if bad:
        while i < n and line[i] not in _DELIMS:
            i += 1
        cur.append(Tok("OTHR", line[s:i], line[s:i], line_no))
        return i
    text = line[s:i]
    while i < n and line[i] in " \t":
        i += 1
    if i < n and line[i] == "*":
        cur.append(Tok("NREP", text + "*", text, line_no))
        return i + 1
    if i < n and line[i] == ",":
        i += 1
    if is_real:
        cur.append(Tok("REAL", text, float(text.replace("D", "E").replace("d", "e").replace("^", "e")), line_no))
    else:
        cur.append(Tok("INT", text, int(text), line_no))
    return i


# SWAN command keywords: (canonical, required prefix).  SWAN's KEYWIS (ocpcre.ftn:2317) is true when the user keyword
# starts with the required string, so `TRIADS` is TRIAD and `BOUNDSPEC` is BOU; command_of() tries the longest required
# prefixes first (SETUP before SET, BOUNDNEST1 before BOU), as SWREAD must for those commands to be reachable.
COMMANDS = (
    ("BOUNDNEST1", "BOUNDNEST1"), ("BOUNDNEST2", "BOUNDNEST2"), ("BOUNDNEST3", "BOUNDNEST3"), ("BOUNDSPEC", "BOU"),
    ("PROJECT", "PROJ"), ("SET", "SET"), ("MODE", "MODE"), ("COORDINATES", "COORD"), ("CGRID", "CGRID"),
    ("INPGRID", "INPGRID"), ("READINP", "READ"), ("WIND", "WIND"), ("GEN1", "GEN1"), ("GEN2", "GEN2"),
    ("GEN3", "GEN3"), ("WCAPPING", "WCAP"), ("QUADRUPL", "QUAD"), ("BREAKING", "BRE"), ("FRICTION", "FRIC"),
    ("TRIAD", "TRI"), ("OFF", "OFF"), ("NUMERIC", "NUM"), ("PROP", "PROP"), ("LIMITER", "LIM"), ("TEST", "TEST"),
    ("COMPUTE", "COMP"), ("STOP", "STOP"), ("POINTS", "POI"), ("FRAME", "FRAME"), ("GROUP", "GROUP"),
    ("CURVE", "CURVE"), ("RAY", "RAY"), ("ISOLINE", "ISO"), ("BLOCK", "BLOCK"), ("TABLE", "TABLE"),
    ("SPECOUT", "SPEC"), ("NESTOUT", "NEST"), ("HOTFILE", "HOTF"), ("NGRID", "NGRID"), ("OUTPUT", "OUTP"),
    ("QUANTITY", "QUANT"), ("OBSTACLE", "OBST"), ("DIFFRACTION", "DIFFRAC"), ("SETUP", "SETUP"),
    ("INITIAL", "INIT"), ("VEGETATION", "VEGE"), ("MUD", "MUD"), ("TURBULENCE", "TURB"), ("SCAT", "SCAT"),
    ("SURFBEAT", "SURFBEAT"), ("SSHAPE", "SSHAPE"), ("TRANSM", "TRANSM"), ("SOURCES", "SOURCE"),
    ("PLOT", "PLOT"), ("FLOAT", "FLOAT"), ("ICE", "ICE"), ("WAVEDATA", "WAVEDATA"),
)
_COMMANDS_BY_PREFIX = sorted(COMMANDS, key=lambda c: -len(c[1]))
OUTPUT_COMMANDS = frozenset(("BLOCK", "TABLE", "SPECOUT", "NESTOUT", "HOTFILE"))


# Required prefixes of SWAN 41.51 top-level commands (SWREAD swanpre1.ftn / SWREOU swanpre2.ftn KEYWIS) that COMMANDS
# spells longer or not at all.  SWAN reads the INPUT as one element stream: a command parser stops at the first
# keyword it does not know and the main loop then starts a NEW command with it (`TEST 0 0 FRICTION ...` on one line is
# TEST + FRICTION).  is_command_keyword() lets the serve analysis refuse such hidden commands (fail closed).
SWAN_TOPLEVEL_PREFIXES = ("TAB", "BLO", "FRA", "CURV", "NGR", "PLO", "INP", "POIN", "DIFFR", "NL3", "INCL", "INTE",
                          "COTE", "OUTE", "POOL", "SSWELL", "HOTF", "QUANT", "OUTP", "SPEC", "NEST", "ISO", "RAY",
                          "OBST", "SETUP", "INIT", "VEGE", "MUD", "TURB", "ICE", "SICE", "CICE", "BRAG", "MDIA",
                          "IC4M2")


def is_command_keyword(val):
    """True when an (upper-case) keyword would start a SWAN top-level command if the main loop read it."""
    if any(val.startswith(req) for _c, req in COMMANDS):
        return True
    return any(val.startswith(req) for req in SWAN_TOPLEVEL_PREFIXES)


def command_of(stmt):
    """Canonical SWAN command of a statement (None: not a keyword statement or an unknown keyword)."""
    if not stmt or stmt[0].kind != "KEY":
        return None
    k = stmt[0].val
    for canon, req in _COMMANDS_BY_PREFIX:
        if k.startswith(req):
            return canon
    return None


def char_tokens(stmt):
    return [t for t in stmt if t.kind == "CHAR"]


def deck_output_files(stmts):
    """Output file names of the BLOCK / TABLE / SPECOUT / NESTOUT / HOTFILE commands, in deck order (unique)."""
    out = []
    for st in stmts:
        cmd = command_of(st)
        if cmd not in OUTPUT_COMMANDS:
            continue
        chars = char_tokens(st)
        idx = 0 if cmd == "HOTFILE" else 1
        if len(chars) > idx and chars[idx].val and chars[idx].val not in out:
            out.append(chars[idx].val)
    return out


def deck_input_candidates(stmts):
    """Quoted names of every non-output, non-PROJECT statement: the candidate input files of the deck."""
    out = []
    for st in stmts:
        cmd = command_of(st)
        if cmd in OUTPUT_COMMANDS or cmd == "PROJECT":
            continue
        for t in char_tokens(st):
            if t.val and t.val not in out:
                out.append(t.val)
    return out


def safe_relative_name(name):
    """True for a plain relative path without `..`, absolute roots, NUL or backslashes."""
    if not name or "\x00" in name or "\\" in name or os.path.isabs(name):
        return False
    parts = name.split("/")
    return all(p not in ("", ".", "..") for p in parts)


def output_hashes(workdir, names):
    """{name: sha256} of every existing output file (a requested output that SWAN did not write is absent)."""
    res = {}
    for nm in names:
        if not safe_relative_name(nm):
            continue
        p = os.path.join(workdir, nm)
        if os.path.isfile(p) and not os.path.islink(p):
            res[nm] = sha256_file(p)
    return res


# ======================================================================================== bounded subprocess
def run_bounded(argv, cwd, env, timeout_s, stdout_path=None, stderr_path=None):
    """Run argv in its own session; on timeout SIGTERM then SIGKILL the whole process group (E57 b).
    Returns (rc, wall_s, timed_out); rc is None after a timeout."""
    out_f = open(stdout_path, "wb") if stdout_path else None
    err_f = open(stderr_path, "wb") if stderr_path else None
    t0 = time.monotonic()
    try:
        proc = subprocess.Popen(argv, cwd=cwd, env=env, stdin=subprocess.DEVNULL, stdout=out_f, stderr=err_f,
                                start_new_session=True)
        try:
            rc = proc.wait(timeout=timeout_s)
            return rc, time.monotonic() - t0, False
        except subprocess.TimeoutExpired:
            kill_group(proc)
            return None, time.monotonic() - t0, True
        except BaseException:
            kill_group(proc)
            raise
    finally:
        for f in (out_f, err_f):
            if f:
                f.close()


def kill_group(proc, grace_s=5.0):
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(proc.pid, sig)
        except (ProcessLookupError, PermissionError):
            pass
        try:
            proc.wait(timeout=grace_s)
            return
        except subprocess.TimeoutExpired:
            continue


# ============================================================================================ run evidence
_ERR_FATAL = re.compile(r"^\s*(?:\*\*\s*)?(Error|Severe error|Terminating error)\s*:", re.MULTILINE)


def errfile_fatal_lines(text):
    """Errfile lines of level >= 2 (ocpmix.ftn:1309-1392 MSGERR: Error / Severe error / Terminating error)."""
    return [m.group(0).strip() for m in _ERR_FATAL.finditer(text)]


def parse_run_record(path):
    """Strict reader of SWAN_GPU's swg_run.jsonl (src/abi/abi.cpp write_run_record): one header line
    {"type":"run",...} then one {"type":"dispatch",...} line per solve.  Raises BatchError on any defect."""
    try:
        with open(path, "rb") as f:
            raw = f.read()
    except OSError as e:
        raise BatchError(f"run record {path}: {e.strerror}", "record") from None
    lines = raw.split(b"\n")
    if lines and lines[-1] == b"":
        lines.pop()
    if not lines:
        raise BatchError(f"run record {path} is empty", "record")
    header, dispatches = None, []
    for i, ln in enumerate(lines, start=1):
        try:
            doc = loads_strict(ln)
        except (ValueError, UnicodeDecodeError) as e:
            raise BatchError(f"run record {path}:{i}: {e}", "record") from None
        if type(doc) is not dict:
            raise BatchError(f"run record {path}:{i}: not a JSON object", "record")
        kind = doc.get("type")
        if i == 1:
            if kind != "run":
                raise BatchError(f"run record {path}:1: first line is not the run header", "record")
            header = doc
            continue
        if kind != "dispatch":
            raise BatchError(f"run record {path}:{i}: unexpected line type {kind!r}", "record")
        st = doc.get("advance_status")
        if type(st) is not int:
            raise BatchError(f"run record {path}:{i}: advance_status is not an integer", "record")
        if type(doc.get("gpu_admitted")) is not bool:
            raise BatchError(f"run record {path}:{i}: gpu_admitted is not a boolean", "record")
        dispatches.append(doc)
    return header, dispatches


def summarize_dispatches(dispatches):
    """Per-dispatch telemetry kept in receipts and summaries."""
    out = []
    for d in dispatches:
        solve = d.get("solve") if type(d.get("solve")) is dict else {}
        out.append({
            "n": d.get("n"),
            "backend": d.get("backend"),
            "advance_status": d.get("advance_status"),
            "gpu_admitted": d.get("gpu_admitted"),
            "slice": solve.get("slice"),
            "reason": d.get("reason") or None,
            "fallback": d.get("fallback"),
            "binary": d.get("binary"),
            "fp_profile": d.get("fp_profile"),
            "error": d.get("error"),
        })
    return out


def judge_run(workdir, rc, timed_out, record_path, require_record=True):
    """Fail-closed verdict of one finished SWAN run directory: (exit_code, error_kind, error, dispatch summary)."""
    if timed_out:
        return EXIT_TIMEOUT, "timeout", "SWAN run exceeded the timeout (process group killed)", []
    errf = os.path.join(workdir, "Errfile")
    fatal = []
    if os.path.isfile(errf):
        with open(errf, "r", encoding="utf-8", errors="replace") as f:
            fatal = errfile_fatal_lines(f.read())
    disp = []
    rec_err = None
    if os.path.isfile(record_path):
        try:
            _hdr, ds = parse_run_record(record_path)
            disp = summarize_dispatches(ds)
        except BatchError as e:
            rec_err = str(e)
    elif require_record:
        rec_err = "no swg_run.jsonl run record (is --swangpu a SWAN_GPU binary?)"
    if any(d["advance_status"] == SWG_ERR_NO_FALLBACK for d in disp):
        why = next(d for d in disp if d["advance_status"] == SWG_ERR_NO_FALLBACK)
        return EXIT_NO_FALLBACK, "no_fallback", f"GPU refused with SWG_FALLBACK=none (advance_status -4): {why['reason']}", disp
    bad = [d for d in disp if d["advance_status"] not in (SWG_OK, SWG_CPU_PATH)]
    if bad:
        return EXIT_FAIL, "dispatch", f"dispatch {bad[0]['n']} advance_status {bad[0]['advance_status']}: {bad[0]['error']}", disp
    if rc != 0:
        return EXIT_FAIL, "swan_rc", f"SWAN exited with rc {rc}", disp
    if fatal:
        return EXIT_FAIL, "swan_fatal", f"fatal Errfile line: {fatal[0]}", disp
    if not os.path.isfile(os.path.join(workdir, "norm_end")):
        return EXIT_FAIL, "swan_fatal", "SWAN did not write norm_end (abnormal end)", disp
    if rec_err:
        return EXIT_FAIL, "record", rec_err, disp
    if require_record and not disp:
        return EXIT_FAIL, "record", "swg_run.jsonl holds no dispatch (deck without COMPUTE?)", disp
    return EXIT_OK, None, None, disp


def effective_backend_fallback(backend=None, fallback=None):
    """(SWG_BACKEND, SWG_FALLBACK) the swangpu child really sees: the explicit option, else the inherited environment
    value, else None (unset: the binary's own default)."""
    return (backend or os.environ.get("SWG_BACKEND") or None, fallback or os.environ.get("SWG_FALLBACK") or None)


def swangpu_env(backend=None, fallback=None, extra=None):
    env = dict(os.environ)
    env.pop("SWG_CAPSULE", None)
    env.pop("SWG_CAPSULE_MAX", None)
    if backend:
        env["SWG_BACKEND"] = backend
    if fallback:
        env["SWG_FALLBACK"] = fallback
    env["SWG_RUN_RECORD"] = "swg_run.jsonl"
    if extra:
        env.update(extra)
    return env


STALE_RUN_FILES = ("norm_end", "Errfile", "PRINT", "swg_run.jsonl")


def clear_stale(workdir):
    """Remove run products a previous run left behind; they would otherwise vouch for this run (E23 d, E31 a)."""
    for nm in STALE_RUN_FILES:
        p = os.path.join(workdir, nm)
        if os.path.lexists(p):
            if os.path.isdir(p) and not os.path.islink(p):
                raise BatchError(f"{p} is a directory", "input")
            os.unlink(p)


def resolve_exe(path, what):
    """Absolute path of an executable given as a path or a PATH name; BatchError when absent."""
    if not path:
        raise BatchError(f"no {what} executable given", "input")
    cand = path if os.sep in path else shutil.which(path)
    if not cand or not os.path.isfile(cand) or not os.access(cand, os.X_OK):
        raise BatchError(f"{what} executable not found or not executable: {path}", "input")
    return os.path.abspath(cand)


# ================================================================================================= swanrun
def swanrun(casename, swangpu, workdir=".", backend=None, fallback=None, timeout_s=None, keep_input=False,
            force=False, json_receipt=None, quiet=False):
    """Drop-in swanrun.  Returns (exit_code, receipt dict)."""
    t_start = utc_now()
    receipt = {"format": SWANRUN_RECEIPT_FORMAT, "tool_version": __version__, "started_utc": t_start,
               "casename": casename, "workdir": None, "swangpu": None, "swangpu_sha256": None,
               "backend_requested": backend, "fallback_requested": fallback,
               "backend_effective": effective_backend_fallback(backend, fallback)[0],
               "fallback_effective": effective_backend_fallback(backend, fallback)[1], "rc": None, "wall_s": None,
               "norm_end": False, "errfile": None, "dispatches": [], "gpu_admitted": None, "slice": None,
               "advance_status": None, "outputs_sha256": {}, "status": "failed", "error_kind": None, "error": None}

    def finish(code, kind=None, msg=None):
        receipt["status"] = "passed" if code == EXIT_OK else "failed"
        receipt["error_kind"], receipt["error"] = kind, msg
        receipt["exit_code"] = code
        receipt["finished_utc"] = utc_now()
        if json_receipt:
            try:
                atomic_write_json(json_receipt, receipt)  # creates a missing parent directory
            except OSError as e:
                # the run's evidence could not be published: never report success without it
                receipt["status"], receipt["exit_code"] = "failed", (code if code != EXIT_OK else EXIT_FAIL)
                receipt["error_kind"] = receipt["error_kind"] or "io"
                receipt["error"] = (receipt["error"] + "; " if receipt["error"] else "") + \
                    f"cannot write --json-receipt {json_receipt}: {type(e).__name__}: {e}"
                return receipt["exit_code"], receipt
        return code, receipt

    try:
        name = casename[:-4] if casename.endswith(".swn") else casename
        if not name or os.sep in name or name in (".", "..") or "\x00" in name:
            return finish(EXIT_USAGE, "input", f"casename must be a bare name in the work directory: {casename!r}")
        receipt["casename"] = name
        wd = os.path.abspath(workdir)
        receipt["workdir"] = wd
        if not os.path.isdir(wd):
            return finish(EXIT_USAGE, "input", f"work directory does not exist: {wd}")
        swn = os.path.join(wd, name + ".swn")
        if not os.path.isfile(swn):
            return finish(EXIT_USAGE, "input", f"missing input file {name}.swn in {wd}")
        exe = resolve_exe(swangpu, "swangpu")
        receipt["swangpu"], receipt["swangpu_sha256"] = exe, sha256_file(exe)
        with open(swn, "rb") as f:
            deck = f.read()
        receipt["input_sha256"] = sha256_bytes(deck)
        inp = os.path.join(wd, "INPUT")
        saved = None
        if os.path.lexists(inp):
            if os.path.islink(inp) or not os.path.isfile(inp):
                return finish(EXIT_USAGE, "input", "INPUT exists and is not a regular file; refusing to touch it")
            with open(inp, "rb") as f:
                same = f.read() == deck
            if not same:
                if not force:
                    return finish(EXIT_USAGE, "input",
                                  "an unrelated INPUT exists in the work directory; refusing to overwrite (use --force)")
                saved = os.path.join(wd, f"INPUT.swg-batch-saved.{os.getpid()}")
                os.replace(inp, saved)
        try:
            clear_stale(wd)
            atomic_write_bytes(inp, deck)
            env = swangpu_env(backend, fallback)
            out_p = None if not quiet else os.path.join(wd, name + ".swg-console.log")
            rc, wall, timed_out = run_bounded([exe], wd, env, timeout_s, out_p, out_p and out_p + ".err")
        finally:
            if not keep_input and os.path.isfile(inp):
                os.unlink(inp)
            if saved:
                if os.path.lexists(inp):
                    os.unlink(inp)
                os.replace(saved, inp)
        receipt["rc"], receipt["wall_s"] = rc, round(wall, 6)
        prt = os.path.join(wd, "PRINT")
        if os.path.isfile(prt):
            shutil.copyfile(prt, os.path.join(wd, name + ".prt"))
        errf = os.path.join(wd, "Errfile")
        if os.path.isfile(errf) and os.path.getsize(errf) > 0:
            shutil.copyfile(errf, os.path.join(wd, name + ".erf"))
            receipt["errfile"] = name + ".erf"
        receipt["norm_end"] = os.path.isfile(os.path.join(wd, "norm_end"))
        code, kind, msg, disp = judge_run(wd, rc, timed_out, os.path.join(wd, "swg_run.jsonl"))
        receipt["dispatches"] = disp
        if disp:
            receipt["gpu_admitted"] = all(d["gpu_admitted"] is True for d in disp)
            receipt["slice"] = disp[-1]["slice"]
            receipt["advance_status"] = min(d["advance_status"] for d in disp)
        receipt["outputs_sha256"] = output_hashes(wd, deck_output_files(lex_swan(deck.decode("utf-8", "replace"))))
        return finish(code, kind, msg)
    except BatchError as e:
        return finish(EXIT_USAGE if e.kind == "input" else EXIT_FAIL, e.kind, str(e))
    except OSError as e:
        return finish(EXIT_FAIL, "io", f"{type(e).__name__}: {e}")


def report_swanrun(code, receipt, stream=None):
    stream = stream or sys.stderr
    tag = "PASS" if code == EXIT_OK else "FAIL"
    msg = (f"[swg-batch swanrun] {tag} case={receipt.get('casename')} rc={receipt.get('rc')} "
           f"norm_end={receipt.get('norm_end')} advance_status={receipt.get('advance_status')} "
           f"gpu_admitted={receipt.get('gpu_admitted')} slice={receipt.get('slice')} wall_s={receipt.get('wall_s')}")
    if receipt.get("error"):
        msg += f" error={receipt['error']}"
    print(msg, file=stream)
