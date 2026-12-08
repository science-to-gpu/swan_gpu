#!/usr/bin/env python3
"""RTX 5090 Checkpoint-2 (sm_120) receipt builder, ncu CSV parser and bundle scorer (lane m2-cp2-kit).

  cp2_score.py ncu-csv <file.csv>                          -> JSON {read_bytes, write_bytes, total_bytes, ranges}
  cp2_score.py serial-attest <serial_root> <case>... --json <out>
                                                           -> local serial outputs vs tests/cases/<case>/case.json
  cp2_score.py receipt <stage> <out_dir> --commit <sha> --arch <sm_XXX> [--kit <dir>] [--manifest <json>]
                                                           -> <out_dir>/receipts/<stage>.json (atomic tmp + rename)
  cp2_score.py score <out_dir> --commit <sha> [--manifest <json>] [--stages P0,..] [--write]
                                                           -> deterministic summary.json; exit 0 PASS, 1 FAIL, 3 INCOMPLETE
  cp2_score.py plan [--manifest <json>]                    -> stage plan (ids, budgets, command timeouts) as JSON
  cp2_score.py receipt-ok <stage> <out_dir> --commit <sha> --arch <sm_XXX>
                                                           -> exit 0 only for a strict, done, PASSing receipt (--resume)
  Runner helpers (scripts/cp2_sm120.sh routes EVERY JSON read/write through these; strict in, allow_nan=False out):
  cp2_score.py get <stage> budget_s | get <stage> <command> timeout_s | get <top-level-key>
  cp2_score.py dry-lines <stage> | p2-rows | p0-artifacts cuda|host|excluded
  cp2_score.py preflight <out_dir>                         -> device.json from device.csv + compute_apps.csv (or refuse)
  cp2_score.py json-get <file> <key>                       -> scalar member of a strict JSON object
  cp2_score.py json-write <file> key=<int|float|str|bool|null|hex64>:<value> ...   (atomic tmp + fsync + rename)
  P5 built-in V4-PROD hook (lane m2-cp2-hooks; scripts/gate_v4_prod.sh is read-only here, its evidence is re-checked):
  cp2_score.py v4-prewarm-ok <gate_work_dir> --commit <sha>  -> exit 0 only when the gate's CPU chain of <sha> PASSed there
                                                           (with a valid host_attestation: exact_elf_pin | cross_host_bitexact_hotfiles)
  cp2_score.py v4-gate <gate_gpu.json> <gate_cpu_chain.json> --commit <sha> --exe <prod swangpu> --json <v4.json>
                                                           -> strict adapter: v4.json (exit 0 written, 1 refused)
  Kit stager helpers (scripts/cp2_stage_kit.sh):
  cp2_score.py serial-pin-check <oracle serial.fingerprint>  -> exit 0 only when exe_sha256 == cmake/oracle_pin.txt == manifest
  cp2_score.py optin-expected <bench_cpu.json> <capsule> --json <optin.expected.json>
                                                           -> strict CPU-backend CRC + predicted SMEM request in (48 KiB, opt-in]
  cp2_score.py kit-manifest <kit_dir> --commit <sha> --json <kit_manifest.json>  -> item census + per-stage readiness
  P4 built-in hook (lane m2-cp2-p4-wire; tests/perf/cp2_p4_runner.py stages / runs it):
  cp2_score.py p4-runs                                     -> "<profile> <batch>" per manifest P4 run
  cp2_score.py p4-mode <kit_dir>                           -> legacy | builtin | coastal | none (scripts/cp2_sm120.sh order)
  cp2_score.py p4-check <kit_dir> <profile>                -> exit 0 only for a strictly valid staged inverse profile

Every JSON document is read strictly (FINDINGS E23 a): NaN / Infinity tokens, numbers overflowing float64 (1e309) and
duplicate member names at any depth are rejected; every document is written with allow_nan=False.  The scorer takes
Q_arch, the card and every threshold from the pre-registered manifest (tests/perf/cp2_manifest.json), never from a
receipt.  A DRAM capture certifies exactly the card it was measured on: sm_120 evidence never certifies sm_61.
Verdicts: FAIL (a predicate is false, a receipt is stale / malformed / from another card) beats INCOMPLETE (a stage is
missing, blocked by a missing prerequisite, counters unavailable, a fallback or subset ran) beats PASS.
Standard library only; runs under `python3 -I`.
"""
import csv
import io
import json
import math
import os
import re
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
DEFAULT_MANIFEST = os.path.join(ROOT, "tests", "perf", "cp2_manifest.json")
RECEIPT_SCHEMA = "swg-cp2-receipt/1"
SUMMARY_SCHEMA = "swg-cp2-summary/1"
STAGES = ("P0", "P1", "P2", "P3", "P4", "P5")
HEX40 = re.compile(r"^[0-9a-f]{40}$")
HEX64 = re.compile(r"^[0-9a-f]{64}$")


# ---------------------------------------------------------------------------------------------------- strict evidence
# Lane m2-evlib-migrate (D-EVLIB-MIG): every strict JSON / KV / type / cuobjdump primitive comes from the ONE shared
# standard-library validator tests/lib/swg_evidence.py (no numpy, works under `python3 -I`: the checkout root is put on
# sys.path explicitly because -I drops the script directory's parents).  The names below are this module's public API
# (scripts/cp2_sm120.sh, cp2_p4_runner.py and test_cp2_kit.py use S.load_strict / S.is_int / S.write_atomic ...).
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from tests.lib import swg_evidence as E  # noqa: E402

StrictJSONError = E.StrictJSONError     # duplicate member / NaN / Infinity / 1e309 / NUL / bad UTF-8 / lone surrogate
loads_strict = E.loads_strict
load_strict = E.load_strict
sha256_file = E.sha256_file
is_int = E.is_exact_int                 # an int, never a bool
is_num = E.is_exact_num                 # a finite int or float, never a bool
is_hex64 = E.is_hex64                   # lowercase 64-hex, fullmatch (a trailing newline is refused)
nonempty_str = E.is_nonempty_str


def dumps(obj):
    """Evidence JSON text: indent 1, sorted keys, allow_nan=False, string keys only, final newline."""
    return E.dumps_strict(obj, indent=1)


def write_atomic(path, obj):
    """Write JSON atomically (same-directory temp file, fsync, rename, directory fsync): a killed process never leaves a
    half receipt; NaN / non-string keys raise before anything is touched."""
    E.atomic_dump_json(obj, path, indent=1)


def _is_tmp(name):
    """A temp file of write_atomic (E.atomic_dump_json: .<name>.<random>.tmp) or of the r0 writer (<name>.tmp.<pid>)."""
    return ".tmp." in name or (name.startswith(".") and name.endswith(".tmp"))


def read_text(path, errors="strict"):
    with open(path, errors=errors) as f:
        return f.read()


# ---------------------------------------------------------------------------------------------------- manifest
def load_manifest(path=None):
    path = path or DEFAULT_MANIFEST
    m = load_strict(path)
    if m.get("schema") != "swg-cp2-manifest/1":
        raise StrictJSONError("manifest schema")
    ids = [s["id"] for s in m["stages"]]
    if tuple(ids) != STAGES:
        raise StrictJSONError("manifest stages %r != %r" % (ids, STAGES))
    tot = sum(s["budget_s"] for s in m["stages"])
    if tot != m["total_budget_s"] or tot > m["total_budget_max_s"] or m["total_budget_max_s"] > 2400:
        raise StrictJSONError("manifest budget sum %s / %s / %s" % (tot, m["total_budget_s"], m["total_budget_max_s"]))
    for s in m["stages"]:
        if sum(c["timeout_s"] for c in s["commands"]) <= 0:
            raise StrictJSONError("stage %s has no command timeouts" % s["id"])
    p0 = m["stages"][0]
    for k in ("required_cuda_artifacts", "required_host_executables"):
        v = p0.get(k)
        if not isinstance(v, list) or not v or not all(nonempty_str(x) for x in v) or len(set(v)) != len(v):
            raise StrictJSONError("manifest P0 %s must be a non-empty list of distinct paths" % k)
    if set(p0["required_cuda_artifacts"]) & set(p0["required_host_executables"]):
        raise StrictJSONError("manifest P0: an artifact is both CUDA-bearing and host-only")
    p2, p3 = m["stages"][2], m["stages"][3]
    if not (is_int(p2.get("iters")) and is_int(p2.get("profile_iter")) and 2 <= p2["profile_iter"] <= p2["iters"]
            and p2["predicates"].get("driver_iters") == p2["iters"] and p2["predicates"].get("driver_profile_iter") == p2["profile_iter"]):
        raise StrictJSONError("manifest P2: iters / profile_iter must be ints, 2 <= profile_iter <= iters (a steady iteration), == predicates")
    if not (is_int(p3.get("iters")) and p3["iters"] >= 1 and p3["predicates"].get("driver_iters") == p3["iters"]):
        raise StrictJSONError("manifest P3: iters must be an int >= 1 == predicates.driver_iters")
    return m, sha256_file(path)


def stage_of(m, sid):
    for s in m["stages"]:
        if s["id"] == sid:
            return s
    raise KeyError(sid)


def plan(m):
    return {"stages": [{"id": s["id"], "budget_s": s["budget_s"], "gpu": s["gpu"],
                        "commands": [[c["name"], c["timeout_s"]] for c in s["commands"]]} for s in m["stages"]],
            "total_budget_s": m["total_budget_s"], "env": m["env"], "card": m["card"]["arch"]}


# ---------------------------------------------------------------------------------------------------- ncu CSV
UNITS = {"byte": 1, "bytes": 1, "b": 1,
         "kbyte": 10 ** 3, "mbyte": 10 ** 6, "gbyte": 10 ** 9, "tbyte": 10 ** 12,
         "kb": 10 ** 3, "mb": 10 ** 6, "gb": 10 ** 9, "tb": 10 ** 12,
         "kibyte": 2 ** 10, "mibyte": 2 ** 20, "gibyte": 2 ** 30, "tibyte": 2 ** 40,
         "kib": 2 ** 10, "mib": 2 ** 20, "gib": 2 ** 30, "tib": 2 ** 40}
NCU_READ, NCU_WRITE = "dram__bytes_read.sum", "dram__bytes_write.sum"


class NcuError(ValueError):
    pass


def _num(cell):
    s = cell.strip().replace(",", "")
    if not re.fullmatch(r"[+]?(\d+(\.\d*)?|\.\d+)([eE][+-]?\d+)?", s):
        raise NcuError("non-numeric metric value %r" % cell)
    v = float(s)
    if not math.isfinite(v) or v < 0:
        raise NcuError("bad metric value %r" % cell)
    return v


def parse_ncu_csv(text):
    """`ncu --import x.ncu-rep --page raw --csv [--print-units base]`: header row with the metric names, a units row
    (byte / Kbyte / Mbyte / Gbyte ... ; ncu units are decimal, Ki/Mi/Gi binary), then one row per profiled range or
    kernel.  Values may carry comma thousands separators ("1,234,567").  Lines before the header (==PROF== chatter)
    are ignored.  Returns summed bytes over every row; refuses missing metrics, missing units, empty data, n/a."""
    lines = text.splitlines()
    start = None
    for i, ln in enumerate(lines):
        cells = [c.strip() for c in next(csv.reader([ln]), [])]
        if NCU_READ in cells and NCU_WRITE in cells:   # exact header cells, never a substring (e.g. *.sum.per_second)
            start = i
            break
    if start is None:
        raise NcuError("no header with %s and %s" % (NCU_READ, NCU_WRITE))
    rows = list(csv.reader(io.StringIO("\n".join(lines[start:]))))
    head = rows[0]
    if head.count(NCU_READ) != 1 or head.count(NCU_WRITE) != 1:
        raise NcuError("metric column missing or duplicated")
    ir, iw = head.index(NCU_READ), head.index(NCU_WRITE)
    if len(rows) < 3:
        raise NcuError("no units row or no data row")
    units = rows[1]
    if len(units) != len(head):
        raise NcuError("units row width %d != header %d" % (len(units), len(head)))
    scale = []
    for idx in (ir, iw):
        u = units[idx].strip().lower()
        if u not in UNITS:
            raise NcuError("unknown unit %r for %s" % (units[idx], head[idx]))
        scale.append(UNITS[u])
    rd = wr = 0.0
    n = 0
    for r in rows[2:]:
        if not r or all(not c.strip() for c in r):
            continue
        if len(r) != len(head):
            raise NcuError("data row width %d != header %d" % (len(r), len(head)))
        rd += _num(r[ir]) * scale[0]
        wr += _num(r[iw]) * scale[1]
        n += 1
    if n == 0:
        raise NcuError("no data rows")
    r_i, w_i = int(round(rd)), int(round(wr))   # round each metric once; the total is their exact integer sum
    return {"read_bytes": r_i, "write_bytes": w_i, "total_bytes": r_i + w_i, "ranges": n}


# ---------------------------------------------------------------------------------------------------- serial attest
def serial_attest(serial_root, cases):
    """Local serial outputs vs the reference output hashes of tests/cases/<case>/case.json (byte identity across hosts)."""
    pins = []
    pin_file = os.path.join(ROOT, "cmake", "oracle_pin.txt")
    if os.path.exists(pin_file):
        for ln in read_text(pin_file).splitlines():
            if ln.startswith("exe_sha256:"):
                pins.append(ln.split(":", 1)[1].strip())
    pin = pins[0] if len(pins) == 1 else None   # absent or ambiguous (duplicate exe_sha256: lines) pin -> None
    out = {"pin_exe_sha256": pin, "pin_lines": len(pins), "cases": {}}
    exes = set()
    for c in cases:
        ref = load_strict(os.path.join(ROOT, "tests", "cases", c, "case.json"))["reference"]
        d = os.path.join(serial_root, c)
        rec = {"files": {}, "match": False}
        rj = os.path.join(d, "run.json")
        if os.path.exists(rj):
            run = load_strict(rj)
            rec["exe_sha256"] = run.get("exe_sha256")
            rec["run_status"] = run.get("status")
            exes.add(run.get("exe_sha256"))
        else:
            rec["exe_sha256"] = None
            exes.add(None)
        ok = bool(ref.get("outputs")) and os.path.isdir(d)
        for name, want in sorted((ref.get("outputs") or {}).items()):
            p = os.path.join(d, name)
            got = sha256_file(p) if os.path.isfile(p) else None
            rec["files"][name] = got == want
            ok = ok and got == want
        rec["match"] = ok and rec.get("run_status") == "ok"
        out["cases"][c] = rec
    out["local_exe_sha256"] = sorted(exes, key=lambda x: x or "")[0] if len(exes) == 1 else None
    out["pin_match"] = out["local_exe_sha256"] is not None and out["local_exe_sha256"] == pin
    out["all_match"] = bool(cases) and all(r["match"] for r in out["cases"].values())
    return out


# ---------------------------------------------------------------------------------------------------- receipts
def _read_cmds(sdir):
    """<stage>/cmds.tsv: name<TAB>rc<TAB>wall_s, one line per command the runner ran."""
    p = os.path.join(sdir, "cmds.tsv")
    out = []
    if os.path.exists(p):
        for ln in read_text(p).splitlines(True):
            f = ln.rstrip("\n").split("\t")
            if len(f) != 3:
                raise ValueError("cmds.tsv line %r" % ln)
            out.append({"name": f[0], "rc": int(f[1]), "wall_s": float(f[2])})
    return out


def _opt(path):
    return load_strict(path) if os.path.exists(path) else None


def _audit_rc(base, rec, keys):
    """<artifact>.rc.json written by the runner: exists / executable flags and the exit code of every cuobjdump call."""
    try:
        rcj = load_strict(base + ".rc.json")
    except OSError as e:
        rec["error"] = "missing audit exit codes: %s" % e
        return False
    if not isinstance(rcj, dict):
        rec["error"] = "audit exit codes not an object"
        return False
    for k in keys:
        rec[k] = rcj.get(k)
    return True


def _cuobj_parse(adir, name):
    """cuobjdump -lelf / -lptx / -res-usage text + exit codes of one CUDA-bearing artifact -> ptx_count, elf archs,
    cubin count, function count, STACK+LOCAL bytes, lelf_rc / lptx_rc / res_rc."""
    base = os.path.join(adir, name.replace("/", "__"))
    rec = {"name": name}
    if not _audit_rc(base, rec, ("exists", "lelf_rc", "lptx_rc", "res_rc")):
        return rec
    try:
        lelf = read_text(base + ".lelf", "replace")
        lptx = read_text(base + ".lptx", "replace")
        res = read_text(base + ".res", "replace")
    except OSError as e:
        rec["error"] = "missing audit text: %s" % e
        return rec
    rec["ptx_count"] = _ptx_count(rec.get("lptx_rc"), lptx, allow_host_only=False)
    rec["elf_archs"] = sorted(set(re.findall(r"\.(sm_\d+a?)\.cubin", lelf)))
    rec["elf_count"] = len(re.findall(r"^ELF file\s+\d+:", lelf, re.M))
    rec["stack_bytes"] = sum(int(x) for x in re.findall(r"\bSTACK:(\d+)", res))
    rec["local_bytes"] = sum(int(x) for x in re.findall(r"\bLOCAL:(\d+)", res))
    rec["functions"] = len(re.findall(r"^\s*Function\s", res, re.M))
    return rec


NO_DEVICE_CODE = re.compile(r"does not contain device code")


def _ptx_count(rc, lptx, allow_host_only):
    """Embedded PTX files of one `cuobjdump -lptx` capture (stdout + stderr, `2>&1` in scripts/cp2_sm120.sh) through the
    shared fail-closed parser E.parse_cuobjdump_lptx: a fatal / error diagnostic, an unexpected line, PTX indices that
    are not 1..n or a nonzero rc (except a clean "does not contain device code" note of a host executable) -> None, which
    the scorer reports as `ptx_count None` next to the rc itself (never a silent 0)."""
    try:
        return E.parse_cuobjdump_lptx(rc, lptx, "", allow_host_only=allow_host_only)
    except E.EvidenceError:
        return None


def _host_exe_parse(adir, name):
    """Pure-host executable (Fortran swangpu linked to libswg_host): present, executable, zero PTX.  It carries no
    cubin by construction, so `cuobjdump -lptx` either exits 0 or reports "does not contain device code"."""
    base = os.path.join(adir, name.replace("/", "__"))
    rec = {"name": name}
    if not _audit_rc(base, rec, ("exists", "executable", "lptx_rc")):
        return rec
    try:
        lptx = read_text(base + ".lptx", "replace")
    except OSError as e:
        rec["error"] = "missing audit text: %s" % e
        return rec
    rec["ptx_count"] = _ptx_count(rec.get("lptx_rc"), lptx, allow_host_only=True)
    rec["no_device_code"] = bool(NO_DEVICE_CODE.search(lptx))
    return rec


def _list_file(path):
    return [x.strip() for x in read_text(path).splitlines() if x.strip()] if os.path.exists(path) else []


def _last_json_line(path):
    if not os.path.exists(path):
        return None
    for ln in reversed(read_text(path, "replace").splitlines()):
        if ln.startswith("{"):
            return loads_strict(ln)
    return None


def _pick(d, keys):
    return {k: d[k] for k in keys if isinstance(d, dict) and k in d}


def _tolerated(stage, sdir, name, rc=None):
    """The only nonzero rcs that do not make a stage an error: (P2) an ncu capture refused for counter permission
    (ERR_NVGPUCTRPERM in its log, row status counters_unavailable; the row is scored INCOMPLETE, Q unknown); (P5) exit 1 of
    scripts/gate_v4_prod.sh --mode gpu, which exits 1 for every verdict other than PASS, ONLY when the strict adapter wrote
    v4.json from a fresh gate_gpu.json whose verdict is FAIL or INCOMPLETE (that verdict is then scored, never hidden)."""
    if stage == "P5" and name == "v4_gate":
        if rc != 1:
            return False
        try:
            v4 = load_strict(os.path.join(sdir, "v4.json"))
        except (OSError, ValueError, UnicodeDecodeError):
            return False
        return isinstance(v4, dict) and v4.get("source") == V4_GATE_SOURCE and v4.get("gate_verdict") in ("FAIL", "INCOMPLETE")
    if stage != "P2" or not name.startswith("capture_"):
        return False
    tag = name[len("capture_"):]
    try:
        st = read_text(os.path.join(sdir, tag + ".status")).strip()
        log = read_text(os.path.join(sdir, tag + ".log"), "replace")
    except OSError:
        return False
    return st == "counters_unavailable" and "ERR_NVGPUCTRPERM" in log


def build_receipt(stage, out, commit, arch, kit, m, msha):
    s = stage_of(m, stage)
    sdir = os.path.join(out, stage)
    r = {"schema": RECEIPT_SCHEMA, "stage": stage, "commit": commit, "manifest_sha256": msha, "measured_arch": arch,
         "commands": _read_cmds(sdir), "results": {}}
    t = _opt(os.path.join(sdir, "times.json")) or {}
    r["started_utc"], r["finished_utc"], r["wall_s"] = t.get("started_utc"), t.get("finished_utc"), t.get("wall_s")
    blocked = os.path.join(sdir, "BLOCKED")
    if os.path.exists(blocked):
        r["status"] = "blocked"
        r["blocked_reason"] = read_text(blocked, "replace").strip()[:400]
    elif any(c["rc"] != 0 and not _tolerated(stage, sdir, c["name"], c["rc"]) for c in r["commands"]):
        r["status"] = "error"
    elif not r["commands"]:
        r["status"] = "error"
        r["error"] = "no command ran"
    else:
        r["status"] = "done"
    res = r["results"]
    if stage == "P0":
        res["build"] = _opt(os.path.join(sdir, "build.json"))
        adir = os.path.join(sdir, "audit")
        res["cuda_artifacts"] = [_cuobj_parse(adir, n) for n in _list_file(os.path.join(sdir, "artifacts_cuda.txt"))]
        res["host_executables"] = [_host_exe_parse(adir, n) for n in _list_file(os.path.join(sdir, "artifacts_host.txt"))]
        res["serial"] = _opt(os.path.join(sdir, "serial_attest.json"))
    elif stage == "P1":
        for c in s["predicates"]["cases"]:
            cj = _opt(os.path.join(sdir, c + ".cmp.json"))
            res[c] = _pick(cj, ("ok", "identical", "dispatches", "backends", "iterations", "problems")) if cj else None
        res["nest_feed"] = _opt(os.path.join(sdir, "nest_feed.json"))
        res["r1_vram"] = _opt(os.path.join(sdir, "r1_vram.json"))
    elif stage == "P2":
        rows = []
        for row in s["rows"]:
            tag = row["tag"]
            st = os.path.join(sdir, tag + ".status")
            rec = {"tag": tag, "measured_arch": arch, "certifies": [arch]}
            rec["status"] = read_text(st).strip() if os.path.exists(st) else "missing"
            if rec["status"] == "counters_unavailable" and not _tolerated("P2", sdir, "capture_" + tag):
                rec["status"] = "error"
                rec["error"] = "counters_unavailable without ERR_NVGPUCTRPERM in the capture log"
            if rec["status"] == "ok":
                try:
                    rec.update(parse_ncu_csv(read_text(os.path.join(sdir, tag + ".csv"))))
                except (OSError, ValueError) as e:
                    rec["status"] = "parse_error"
                    rec["error"] = str(e)
            drv = _last_json_line(os.path.join(sdir, tag + ".log"))
            rec["driver"] = _pick(drv, ("executor", "mapping", "batch", "split_enabled", "split_a_sweeps", "all_slots_crc",
                                        "crc0", "median_ms", "layout", "mode", "iters", "profile_iter", "profile",
                                        "global_slots", "smem_bytes", "device")) if drv else None
            rec["driver_bin"] = _opt(os.path.join(sdir, tag + ".driver.json"))
            rows.append(rec)
        res["rows"] = rows
    elif stage == "P3":
        keys = ("smem_bytes", "all_slots_crc", "crc0", "slots", "global_slots", "smem_cap", "executor", "mapping", "median_ms",
                "blocks", "profile", "iters", "device")
        res["optin"] = _pick(_last_json_line(os.path.join(sdir, "optin.json")), keys) or None
        res["cap48"] = _pick(_last_json_line(os.path.join(sdir, "cap48.json")), keys) or None
        ex = _opt(os.path.join(kit, "optin.expected.json")) if kit else None
        res["expected"] = _pick(ex, ("all_slots_crc", "source", "smem_optin_max_bytes")) if ex else None
        res["driver_bin"] = _opt(os.path.join(sdir, "driver.json"))
    elif stage == "P4":
        keep = s["predicates"]["required_fields"] + s["builtin"]["receipt_fields"]
        res["mode"] = p4_mode(kit)
        for run in s["runs"]:
            pr = run["profile"]
            try:   # malformed / non-object evidence is recorded and scored FAIL, never an uncaught exception
                raw = _opt(os.path.join(sdir, pr + ".json"))
                if raw is not None and not isinstance(raw, dict):   # r1 minor: valid JSON that is not an object
                    res[pr] = {"error": "%s.json: not an object (%s)" % (pr, type(raw).__name__)}
                else:
                    res[pr] = _pick(raw, keep) or None
            except (ValueError, UnicodeDecodeError) as e:
                res[pr] = {"error": "%s.json: %s" % (pr, e)}
        if res["mode"] == "builtin":
            try:
                res["driver_bin"] = _opt(os.path.join(sdir, "driver.json"))
            except (ValueError, UnicodeDecodeError) as e:
                res["driver_bin"] = {"error": str(e)}
            try:   # E40: the release tool of the release-negative probe (sm_120 is not a validated arch)
                res["release_driver_bin"] = _opt(os.path.join(sdir, "release_driver.json"))
            except (ValueError, UnicodeDecodeError) as e:
                res["release_driver_bin"] = {"error": str(e)}
            refs = {}
            for run in s["runs"]:   # the kit this receipt is bound to (re-hashed now, never copied from the result)
                pr = run["profile"]
                ok, why = p4_profile_check(kit, pr, m)
                d = os.path.join(kit, "inverse_profiles", pr)
                refs[pr] = {"ok": ok, "why": why}
                if ok:
                    refs[pr].update(input_sha256=sha256_file(os.path.join(d, "capsule.swgc")),
                                    capsule_b_sha256=sha256_file(os.path.join(d, "capsule_b.swgc")),
                                    serial_ref_sha256=sha256_file(os.path.join(d, "serial_ref.json")))
            res["kit_refs"] = refs
        cp = os.path.join(sdir, "coastal.json")
        res["coastal_fallback"] = os.path.exists(cp)
        if res["coastal_fallback"]:   # corrupt / failing fallback evidence is recorded and scored FAIL (never INCOMPLETE)
            try:
                cj = load_strict(cp)
                res["coastal"] = {"pass": cj.get("pass") if isinstance(cj, dict) else None}
            except (ValueError, UnicodeDecodeError) as e:
                res["coastal"] = {"pass": None, "error": "coastal.json: %s" % e}
    elif stage == "P5":
        v4 = _opt(os.path.join(sdir, "v4.json"))
        if isinstance(v4, dict) and v4.get("source") == V4_GATE_SOURCE:
            res["v4"] = _pick(v4, V4_GATE_KEYS) or None
        else:
            res["v4"] = _pick(v4, ("pass", "layers_complete", "mutants_killed", "subset", "cases", "wall_s")) or None
    rdir = os.path.join(out, "receipts")
    os.makedirs(rdir, exist_ok=True)
    write_atomic(os.path.join(rdir, stage + ".json"), r)
    return r


# ---------------------------------------------------------------------------------------------------- scoring
def eval_stage(stage, rc, m, msha, commit):
    """-> (verdict, [reasons]).  rc = receipt dict or None."""
    card = m["card"]["arch"]
    if rc is None:
        return "INCOMPLETE", ["receipt missing"]
    bad = []
    if rc.get("schema") != RECEIPT_SCHEMA or rc.get("stage") != stage:
        return "FAIL", ["receipt schema/stage mismatch"]
    if rc.get("commit") != commit:
        return "FAIL", ["stale receipt: commit %r != bundle commit %r" % (rc.get("commit"), commit)]
    if rc.get("manifest_sha256") != msha:
        return "FAIL", ["receipt bound to another manifest"]
    if rc.get("measured_arch") != card:
        return "FAIL", ["receipt measured on %r, manifest card is %r" % (rc.get("measured_arch"), card)]
    st = rc.get("status")
    if st == "blocked":
        return "INCOMPLETE", ["blocked: %s" % rc.get("blocked_reason", "")]
    cmds = rc.get("commands")
    if st != "done":
        return "FAIL", ["stage status %r (commands %s)" % (st, [(c.get("name"), c.get("rc")) for c in cmds or [] if isinstance(c, dict)])]
    p = stage_of(m, stage)["predicates"]
    res = rc.get("results")
    if not isinstance(res, dict):
        return "FAIL", ["results is not an object"]
    incomplete = []
    if not isinstance(cmds, list) or not cmds:
        return "FAIL", ["status done but commands %r (no command ran)" % (cmds,)]
    p2_unavail = set()
    if stage == "P2":
        p2_unavail = {r.get("tag") for r in (res.get("rows") or []) if isinstance(r, dict) and r.get("status") == "counters_unavailable"}
    for c in cmds:
        if not isinstance(c, dict) or not nonempty_str(c.get("name")) or not is_int(c.get("rc")):
            bad.append("malformed command record %r" % (c,))
        elif c["rc"] != 0 and not (stage == "P2" and c["name"].startswith("capture_") and c["name"][len("capture_"):] in p2_unavail) \
                and not (stage == "P5" and c["name"] == "v4_gate" and c["rc"] == 1 and isinstance(res.get("v4"), dict)
                         and res["v4"].get("source") == V4_GATE_SOURCE and res["v4"].get("gate_verdict") in ("FAIL", "INCOMPLETE")):
            bad.append("command %s rc %r" % (c["name"], c["rc"]))
    if bad:
        return "FAIL", bad
    if stage == "P0":
        b = res.get("build") or {}
        if b.get("rc") != p["build_rc"]:
            bad.append("build rc %r" % b.get("rc"))
        if b.get("cuda_arch") != m["card"]["swg_cuda_arch"]:
            bad.append("build arch %r != %r" % (b.get("cuda_arch"), m["card"]["swg_cuda_arch"]))
        s0 = stage_of(m, "P0")
        for key, want_names in (("cuda_artifacts", s0["required_cuda_artifacts"]), ("host_executables", s0["required_host_executables"])):
            arts = res.get(key)
            if not isinstance(arts, list) or not all(isinstance(a, dict) for a in arts):
                bad.append("%s: not a list of audit records" % key)
                continue
            names = [a.get("name") for a in arts]
            if len(names) != len(set(names)):
                bad.append("%s: duplicate audit entries %r" % (key, sorted(n for n in set(names) if names.count(n) > 1)))
            if set(names) != set(want_names):
                bad.append("%s: audited %r != required %r (missing %r, unexpected %r)" % (
                    key, sorted(names, key=str), want_names, sorted(set(want_names) - set(names)), sorted(set(names) - set(want_names), key=str)))
        for a in res.get("cuda_artifacts") or []:
            if not isinstance(a, dict):
                continue
            n = a.get("name")
            if "error" in a:
                bad.append("%s: %s" % (n, a["error"]))
                continue
            if a.get("exists") is not True:
                bad.append("%s: missing from the build tree" % n)
            for k in ("lelf_rc", "lptx_rc", "res_rc"):
                if not is_int(a.get(k)) or a[k] != p["cuobjdump_rc_each"]:
                    bad.append("%s: cuobjdump %s %r" % (n, k, a.get(k)))
            if not is_int(a.get("elf_count")) or a["elf_count"] < p["elf_count_min_each"]:
                bad.append("%s: elf_count %r (no native cubin)" % (n, a.get("elf_count")))
            if not is_int(a.get("ptx_count")) or a["ptx_count"] != p["ptx_count_each"]:
                bad.append("%s: ptx_count %r" % (n, a.get("ptx_count")))
            if a.get("elf_archs") != [p["elf_arch_each"]]:
                bad.append("%s: cubin archs %r" % (n, a.get("elf_archs")))
            if not is_int(a.get("functions")) or a["functions"] < p["functions_min_each"]:
                bad.append("%s: functions %r (empty -res-usage)" % (n, a.get("functions")))
            for k in ("stack_bytes", "local_bytes"):
                if not is_int(a.get(k)) or a[k] != p["spill_stack_lmem_bytes_each"]:
                    bad.append("%s: stack/local %s=%r" % (n, k, a.get(k)))
        for a in res.get("host_executables") or []:
            if not isinstance(a, dict):
                continue
            n = a.get("name")
            if "error" in a:
                bad.append("%s: %s" % (n, a["error"]))
                continue
            if a.get("exists") is not True or a.get("executable") is not True:
                bad.append("%s: host executable missing / not executable" % n)
            if not is_int(a.get("lptx_rc")) or (a["lptx_rc"] != 0 and a.get("no_device_code") is not True):
                bad.append("%s: cuobjdump lptx_rc %r" % (n, a.get("lptx_rc")))
            if not is_int(a.get("ptx_count")) or a["ptx_count"] != p["ptx_count_each"]:
                bad.append("%s: ptx_count %r" % (n, a.get("ptx_count")))
        se = res.get("serial") or {}
        cases = se.get("cases") if isinstance(se.get("cases"), dict) else {}
        if set(cases) != set(p["serial_cases"]):
            bad.append("serial attestation cases %r" % sorted(cases))
        else:
            if se.get("all_match") is not True or not all(isinstance(cases[c], dict) and cases[c].get("match") is True for c in p["serial_cases"]):
                bad.append("local serial outputs do not reproduce the reference hashes")
            for c in p["serial_cases"]:
                fl = cases[c].get("files") if isinstance(cases[c], dict) else None
                if not isinstance(fl, dict) or not fl or not all(v is True for v in fl.values()):
                    bad.append("serial %s: per-file reference matches %r (need >= 1, all true)" % (c, fl))
        if not is_hex64(se.get("local_exe_sha256")):
            bad.append("serial local_exe_sha256 %r (missing or mixed serial executables)" % se.get("local_exe_sha256"))
        if se.get("pin_exe_sha256") != m["host"]["serial_pin_exe_sha256"]:
            bad.append("serial pin_exe_sha256 %r != manifest pin (absent / duplicate exe_sha256: in oracle_pin.txt?)" % se.get("pin_exe_sha256"))
    elif stage == "P1":
        for c, want in p["cases"].items():
            r = res.get(c)
            if not r:
                bad.append("%s: no comparison" % c)
                continue
            if r.get("ok") is not True or r.get("problems"):
                bad.append("%s: comparison not ok %r" % (c, (r.get("problems") or [])[:3]))
            if r.get("identical") != want["identical"]:
                bad.append("%s: identical %r != %d" % (c, r.get("identical"), want["identical"]))
            be = r.get("backends") or []
            if not be or any(x != p["backend_each_dispatch"] for x in be):
                bad.append("%s: backends %r" % (c, be))
            its = r.get("iterations") or []
            if not its or any(x != want["iterations"] for x in its):
                bad.append("%s: iterations %r != serial %d" % (c, its, want["iterations"]))
        nf = res.get("nest_feed") or {}
        if not (nf.get("parent_sha256") and nf.get("parent_sha256") == nf.get("nest_input_sha256")):
            bad.append("nest not fed by this run's parent %r" % nf)
        r1 = res.get("r1_vram") or {}
        if r1.get("ok") is not True or r1.get("backend") != "cuda":
            bad.append("R1 not ok / not cuda")
        for sh in p["r1_shapes"]:
            x = r1.get(sh) or {}
            for k in ("arena_bytes", "cuda_used_delta"):
                if not is_int(x.get(k)) or x[k] <= 0 or x[k] > p["r1_budget_bytes"]:
                    bad.append("R1 %s %s=%r (budget %d)" % (sh, k, x.get(k), p["r1_budget_bytes"]))
            if x.get("qtl2_diffs") != p["r1_qtl2_diffs"] or not is_int(x.get("qtl2_checked")) or x["qtl2_checked"] <= 0:
                bad.append("R1 %s qtl2 %r/%r" % (sh, x.get("qtl2_diffs"), x.get("qtl2_checked")))
    elif stage == "P2":
        rows = {r.get("tag"): r for r in (res.get("rows") or [])}
        want = stage_of(m, "P2")["rows"]
        if set(rows) != {w["tag"] for w in want}:
            bad.append("row set %r" % sorted(rows))
        crc = {}
        for w in want:
            r = rows.get(w["tag"])
            if r is None:
                continue
            t = w["tag"]
            if r.get("measured_arch") != p["measured_arch"] or r.get("measured_arch") != card:
                bad.append("%s: measured on %r" % (t, r.get("measured_arch")))
            cert = r.get("certifies")
            if cert != [r.get("measured_arch")] or any(x in (cert or []) for x in p["never_certifies"]):
                bad.append("%s: certifies %r but was measured on %r (a capture certifies only its own card)" % (t, cert, r.get("measured_arch")))
            if r.get("status") == "counters_unavailable":
                incomplete.append("%s: HW counters unavailable, Q unknown" % t)
                continue
            if r.get("status") != "ok":
                bad.append("%s: status %r %s" % (t, r.get("status"), r.get("error", "")))
                continue
            tot, rb, wb, nr = r.get("total_bytes"), r.get("read_bytes"), r.get("write_bytes"), r.get("ranges")
            if not (is_int(rb) and rb >= 0 and is_int(wb) and wb >= 0 and is_int(tot) and tot >= p["min_total_bytes"] and tot == rb + wb):
                bad.append("%s: DRAM bytes %r = %r + %r (zero / negative / inconsistent activity)" % (t, tot, rb, wb))
                continue
            if not is_int(nr) or nr < 1:
                bad.append("%s: profiled ranges %r" % (t, nr))
                continue
            ratio = tot / w["q_arch_bytes"]
            r["ratio"] = ratio
            if not ratio <= p["max_ratio"]:
                bad.append("%s: Q_dram/Q_arch = %.4f > %.2f" % (t, ratio, p["max_ratio"]))
            d = r.get("driver") or {}
            if not is_int(d.get("batch")) or d.get("batch") != w["batch"] or d.get("executor") != w["executor"] or d.get("mapping") != w["mapping"]:
                bad.append("%s: driver dispatch %r != row" % (t, _pick(d, ("batch", "executor", "mapping"))))
            if d.get("mode") != "transport" or d.get("layout") != "freq" or d.get("split_enabled") is not w["split"]:
                bad.append("%s: driver mode/layout/split_enabled %r != transport/freq/%s" % (t, _pick(d, ("mode", "layout", "split_enabled")), w["split"]))
            if (not is_int(d.get("iters")) or not is_int(d.get("profile_iter"))
                    or d.get("iters") != p["driver_iters"] or d.get("profile_iter") != p["driver_profile_iter"]):
                bad.append("%s: driver iters/profile_iter %r/%r != %d/%d (the ncu range must bracket exactly steady iteration %d)" % (
                    t, d.get("iters"), d.get("profile_iter"), p["driver_iters"], p["driver_profile_iter"], p["driver_profile_iter"]))
            db = r.get("driver_bin") if isinstance(r.get("driver_bin"), dict) else {}
            if db.get("name") != w["driver"] or db.get("source") not in ("build", "kit") or not is_hex64(db.get("sha256")):
                bad.append("%s: driver binary record %r (need name %s, source build|kit, sha256)" % (t, db or None, w["driver"]))
            sa = d.get("split_a_sweeps")
            if not is_int(sa) or (sa > 0) != w["split"]:
                bad.append("%s: split-A coverage %r (split=%s)" % (t, sa, w["split"]))
            crc.setdefault((w["batch"], w["executor"], w["mapping"]), set()).add(d.get("all_slots_crc"))
        for k, v in crc.items():
            if len(v) != 1 or None in v:
                bad.append("split on/off output CRC differ for %r: %r" % (k, sorted(v, key=str)))
    elif stage == "P3":
        o, c, e = res.get("optin") or {}, res.get("cap48") or {}, res.get("expected") or {}
        lim = m["card"]["smem_optin_nominal_bytes"]
        if "smem_optin_max_bytes" in e:   # the staged expectation may only tighten the card's nominal opt-in limit
            em = e["smem_optin_max_bytes"]
            if not is_int(em) or not (p["optin_smem_bytes_gt"] < em <= m["card"]["smem_optin_nominal_bytes"]):
                bad.append("staged smem_optin_max_bytes %r not an int in (%d, %d]" % (em, p["optin_smem_bytes_gt"], m["card"]["smem_optin_nominal_bytes"]))
            else:
                lim = em
        sb = o.get("smem_bytes")
        if not is_int(sb) or not (p["optin_smem_bytes_gt"] < sb <= lim):
            bad.append("opt-in smem_bytes %r not in (%d, %d]" % (sb, p["optin_smem_bytes_gt"], lim))
        cb = c.get("smem_bytes")
        if not is_int(cb) or cb > p["cap48_smem_bytes_le"]:
            bad.append("cap48 smem_bytes %r" % cb)
        if (not is_int(o.get("smem_cap")) or not is_int(c.get("smem_cap"))
                or o.get("smem_cap") != p["optin_smem_cap_echo"] or c.get("smem_cap") != p["cap48_smem_cap_echo"]):
            bad.append("smem_cap echo optin/cap48 %r/%r != %r/%r (the cap run must really be capped)" % (
                o.get("smem_cap"), c.get("smem_cap"), p["optin_smem_cap_echo"], p["cap48_smem_cap_echo"]))
        for nm, run_ in (("opt-in", o), ("cap48", c)):
            gs = run_.get("global_slots")
            if not is_int(gs) or gs < 0 or not is_int(run_.get("slots")) or gs != run_.get("slots") or (run_.get("smem_bytes") == 0 and gs == 0):
                bad.append("%s global_slots %r (slots %r, smem_bytes %r): neither shared-memory resident nor a global workspace" % (
                    nm, gs, run_.get("slots"), run_.get("smem_bytes")))
            if run_.get("profile") != p["driver_profile"] or not is_int(run_.get("iters")) or run_.get("iters") != p["driver_iters"]:
                bad.append("%s driver profile/iters %r/%r != %s/%d" % (nm, run_.get("profile"), run_.get("iters"), p["driver_profile"], p["driver_iters"]))
        db = res.get("driver_bin") if isinstance(res.get("driver_bin"), dict) else {}
        if db.get("name") != "bench_speed" or db.get("source") not in ("build", "kit") or not is_hex64(db.get("sha256")):
            bad.append("P3 driver binary record %r" % (db or None,))
        if not is_int(o.get("all_slots_crc")) or o.get("all_slots_crc") != c.get("all_slots_crc"):
            bad.append("opt-in vs cap48 CRC %r vs %r" % (o.get("all_slots_crc"), c.get("all_slots_crc")))
        if not is_int(e.get("all_slots_crc")):
            incomplete.append("no staged strict serial CRC ($KIT/optin.expected.json)")
        elif o.get("all_slots_crc") != e["all_slots_crc"]:
            bad.append("opt-in CRC %r != staged serial CRC %r" % (o.get("all_slots_crc"), e["all_slots_crc"]))
    elif stage == "P4":
        if res.get("coastal_fallback"):
            co = res.get("coastal") if isinstance(res.get("coastal"), dict) else {}
            if co.get("pass") is not True:
                bad.append("coastal fallback failed / corrupt: %r" % (co,))
            incomplete.append("coastal synthetic fallback ran: real MART B100 is [U]")
        mode = res.get("mode")
        builtin = mode == "builtin"
        if mode not in (None, "legacy", "builtin", "coastal", "none"):
            bad.append("P4 mode %r" % (mode,))
        db = res.get("driver_bin") if isinstance(res.get("driver_bin"), dict) else {}
        bi = stage_of(m, "P4")["builtin"]
        if builtin and (db.get("name") != bi["tool"] or db.get("source") not in ("build", "kit") or not is_hex64(db.get("sha256"))):
            bad.append("P4 built-in driver binary record %r (need %s)" % (res.get("driver_bin"), bi["tool"]))
        rdb = res.get("release_driver_bin") if isinstance(res.get("release_driver_bin"), dict) else {}
        if builtin and (rdb.get("name") != bi["release_tool"] or rdb.get("source") not in ("build", "kit") or not is_hex64(rdb.get("sha256"))
                        or rdb.get("sha256") == db.get("sha256")):
            bad.append("P4 release-negative driver record %r (need %s, distinct from the solve tool)" % (res.get("release_driver_bin"), bi["release_tool"]))
        refs = res.get("kit_refs") if isinstance(res.get("kit_refs"), dict) else {}
        for run in stage_of(m, "P4")["runs"]:
            pr, b = run["profile"], run["batch"]
            r = res.get(pr)
            if not r:
                incomplete.append("%s B=%d: no result" % (pr, b)) if res.get("coastal_fallback") else bad.append("%s: no result" % pr)
                continue
            if not isinstance(r, dict):
                bad.append("%s: result is not an object (%r)" % (pr, type(r).__name__))
                continue
            if "error" in r:
                bad.append("%s: %s" % (pr, r["error"]))
            if r.get("pass") is not True:
                bad.append("%s: pass %r" % (pr, r.get("pass")))
            if r.get("profile") != pr or not is_int(r.get("batch")) or r.get("batch") != b:
                bad.append("%s: echoed profile/batch %r/%r != %s/%d" % (pr, r.get("profile"), r.get("batch"), pr, b))
            par = r.get("parity") if isinstance(r.get("parity"), dict) else {}
            if (not is_int(par.get("compared")) or par["compared"] < p["parity_compared_min"] or not is_int(par.get("mismatches"))
                    or par["mismatches"] != p["parity_mismatches"]):
                bad.append("%s: parity %r" % (pr, r.get("parity")))
            if r.get("source") == P4_RESULT_SOURCE or builtin:   # built-in runner: exact types and kit / binary bindings
                if not builtin:
                    bad.append("%s: cp2_p4_runner result but the kit's P4 mode is %r" % (pr, mode))
                if r.get("source") != P4_RESULT_SOURCE:
                    bad.append("%s: source %r (the kit stages inverse_profiles: built-in runner expected)" % (pr, r.get("source")))
                for k in p["builtin_int_fields"]:
                    if not is_int(r.get(k)) or r[k] < (1 if k in ("groups", "tiles", "peak_vram_bytes", "free_vram_bytes") else 0):
                        bad.append("%s: %s %r (exact JSON integer required)" % (pr, k, r.get(k)))
                for k in p["builtin_num_fields"]:
                    if not is_num(r.get(k)) or r[k] < 0:
                        bad.append("%s: %s %r" % (pr, k, r.get(k)))
                if r.get("physics") != p["builtin_physics"] or r.get("fp_profile") != p["builtin_fp_profile"]:
                    bad.append("%s: physics/fp_profile %r/%r != %s/%s" % (pr, r.get("physics"), r.get("fp_profile"),
                                                                       p["builtin_physics"], p["builtin_fp_profile"]))
                kr = refs.get(pr) if isinstance(refs.get(pr), dict) else {}
                if kr.get("ok") is not True:
                    bad.append("%s: kit inverse profile invalid at receipt time: %s" % (pr, kr.get("why")))
                else:
                    for k in ("input_sha256", "capsule_b_sha256", "serial_ref_sha256"):
                        if r.get(k) != kr.get(k):
                            bad.append("%s: %s %r != kit %r" % (pr, k, r.get(k), kr.get(k)))
                # r1 A2: the built-in receipt's own invariants (a vacuous / contradictory receipt never scores PASS)
                bp = stage_of(m, "P4")["builtin"]["profiles"].get(pr, {})
                per_anchor = len(bp.get("roi_fields", [])) + 4      # ac2 + every ROI field + wet + iterations + accuracy
                for k, okv, want in (("distinct_ac2", lambda v: v == b, "== batch %d" % b),
                                     ("groups", lambda v: v == 2, "== 2"),
                                     ("waves", lambda v: v >= 1, ">= 1"),
                                     ("wave_capacity", lambda v: v >= 4, ">= 4"),
                                     ("vram_cap_bytes", lambda v: v >= 1, ">= 1"),
                                     ("case_its", lambda v: v >= b, ">= batch %d" % b),
                                     ("tool_rc", lambda v: v == 0, "== 0")):
                    if not is_int(r.get(k)) or not okv(r[k]):
                        bad.append("%s: %s %r (need an integer %s)" % (pr, k, r.get(k), want))
                if not isinstance(r.get("fails"), list) or r["fails"]:
                    bad.append("%s: fails %r (need an empty list)" % (pr, r.get("fails")))
                anc = par.get("anchors") if isinstance(par.get("anchors"), dict) else {}
                if not bp.get("roi_fields") or not is_int(par.get("compared")) or par["compared"] != 2 * per_anchor:
                    bad.append("%s: parity compared %r != 2 anchors x %d checks" % (pr, par.get("compared"), per_anchor))
                for key in ("base", "variant_b"):
                    a = anc.get(key) if isinstance(anc.get(key), dict) else {}
                    if (not is_int(a.get("compared")) or a["compared"] != per_anchor or not is_int(a.get("mismatches"))
                            or a["mismatches"] != 0 or a.get("roi_digest_equal") is not True):
                        bad.append("%s: parity anchor %s %r" % (pr, key, anc.get(key)))
                if not is_hex64(r.get("tool_sha256")) or r.get("tool_sha256") != db.get("sha256"):
                    bad.append("%s: tool_sha256 %r != driver binary %r" % (pr, r.get("tool_sha256"), db.get("sha256")))
                # E40 / R2: validation tool under SWG_ADMIT=implemented, release tool proven to refuse the same deck
                if r.get("tool_kind") != bi["tool_kind"] or r.get("swg_admit") != "implemented":
                    bad.append("%s: tool_kind/swg_admit %r/%r != %s/implemented" % (pr, r.get("tool_kind"), r.get("swg_admit"), bi["tool_kind"]))
                rn = r.get("release_negative") if isinstance(r.get("release_negative"), dict) else {}
                if (rn.get("refused") is not True or not is_int(rn.get("rc")) or rn.get("rc") != 3 or rn.get("ok") is not False
                        or not is_hex64(rn.get("tool_sha256")) or rn.get("tool_sha256") != rdb.get("sha256")):
                    bad.append("%s: release_negative %r (need refused true, rc 3, ok false, tool_sha256 == release driver %r)" % (
                        pr, r.get("release_negative"), rdb.get("sha256")))
                if r.get("host_bytes_source") not in ("tool", "estimate_3ac2"):
                    bad.append("%s: host_bytes_source %r" % (pr, r.get("host_bytes_source")))
                if is_int(r.get("peak_vram_bytes")) and is_int(r.get("total_vram_bytes")) and r["peak_vram_bytes"] > r["total_vram_bytes"]:
                    bad.append("%s: peak VRAM %d > total %d" % (pr, r["peak_vram_bytes"], r["total_vram_bytes"]))
                fl = r.get("finalists")
                if not (isinstance(fl, list) and len(fl) == 2 and all(isinstance(x, dict) and x.get("identical") is True for x in fl)):
                    bad.append("%s: cold finalists %r" % (pr, fl))
            miss = [k for k in p["required_fields"] if k not in r]
            if miss:
                bad.append("%s: missing fields %s" % (pr, miss))
            if not is_int(r.get("variants_ok")) or r["variants_ok"] != b:
                bad.append("%s: variants_ok %r != batch %d" % (pr, r.get("variants_ok"), b))
            if not is_hex64(r.get("input_sha256")):
                bad.append("%s: input_sha256 %r (need 64-hex)" % (pr, r.get("input_sha256")))
            for k in ("physics", "fp_profile"):
                if not nonempty_str(r.get(k)):
                    bad.append("%s: %s %r" % (pr, k, r.get(k)))
            if r.get("cold_finalist_identical") is not True:
                bad.append("%s: cold finalist not identical" % pr)
            for k in ("case_it_ms", "peak_vram_bytes"):
                if k in r and (not is_num(r[k]) or r[k] <= 0):
                    bad.append("%s: %s=%r" % (pr, k, r[k]))
    elif stage == "P5" and isinstance(res.get("v4"), dict) and res["v4"].get("source") == V4_GATE_SOURCE:
        gv, why = v4_gate_verdict(res["v4"], commit, p, m["host"]["serial_pin_exe_sha256"])
        if res["v4"].get("cp2_verdict") != gv:
            bad.append("v4.json cp2_verdict %r != re-derived %r (edited adapter output)" % (res["v4"].get("cp2_verdict"), gv))
        if gv == "FAIL":
            bad += why
        elif gv == "INCOMPLETE":
            incomplete += why
    elif stage == "P5":
        v = res.get("v4") or {}
        if not v:
            bad.append("no V4-PROD result")
        else:
            if v.get("subset"):
                incomplete.append("V4-PROD ran an explicit subset %r" % v.get("subset"))
            if v.get("pass") is not True:
                bad.append("V4-PROD pass %r" % v.get("pass"))
            if v.get("layers_complete") != p["layers_complete"] and not v.get("subset"):
                bad.append("layers_complete %r != %d" % (v.get("layers_complete"), p["layers_complete"]))
            if v.get("mutants_killed") != p["mutants_killed"] and not v.get("subset"):
                bad.append("mutants_killed %r != %d" % (v.get("mutants_killed"), p["mutants_killed"]))
    if bad:
        return "FAIL", bad + incomplete
    if incomplete:
        return "INCOMPLETE", incomplete
    return "PASS", []


def bundle_files(out):
    files = {}
    for dp, dn, fn in os.walk(out):
        dn.sort()
        for f in sorted(fn):
            p = os.path.join(dp, f)
            rel = os.path.relpath(p, out)
            if rel in ("summary.json", "SHA256SUMS") or _is_tmp(f):
                continue
            files[rel] = os.path.getsize(p)
    return files


def score(out, commit, m, msha, stages=None):
    want = list(stages or STAGES)
    summ = {"schema": SUMMARY_SCHEMA, "commit": commit, "manifest_sha256": msha, "card": m["card"]["arch"],
            "stages": {}, "certified": {}, "does_not_certify": [], "over_budget": [], "q_ratios": {}}
    if not HEX40.fullmatch(commit or ""):
        summ["verdict"] = "FAIL"
        summ["reasons"] = ["commit %r is not a full 40-hex SHA" % commit]
        return summ
    v_all = []
    for sid in want:
        p = os.path.join(out, "receipts", sid + ".json")
        rc = None
        err = None
        if os.path.exists(p):
            try:
                rc = load_strict(p)
            except (ValueError, UnicodeDecodeError) as e:
                err = "malformed receipt: %s" % e
        if err:
            v, why = "FAIL", [err]
        else:
            v, why = eval_stage(sid, rc, m, msha, commit)
        st = {"verdict": v, "reasons": why}
        if rc and isinstance(rc, dict):
            st["wall_s"] = rc.get("wall_s")
            st["status"] = rc.get("status")
            bud = stage_of(m, sid)["budget_s"]
            if is_num(rc.get("wall_s")) and rc["wall_s"] > bud:
                summ["over_budget"].append([sid, rc["wall_s"], bud])
            if sid == "P2" and v == "PASS":
                for r in rc["results"]["rows"]:
                    summ["q_ratios"][r["tag"]] = round(r["total_bytes"] / {w["tag"]: w["q_arch_bytes"] for w in stage_of(m, "P2")["rows"]}[r["tag"]], 6)
                summ["certified"][rc["measured_arch"]] = sorted(summ["q_ratios"])
        summ["stages"][sid] = st
        v_all.append(v)
    summ["does_not_certify"] = sorted(set(stage_of(m, "P2")["predicates"]["never_certifies"]) - set(summ["certified"]))
    files = bundle_files(out)
    summ["bundle_bytes"] = sum(files.values())
    summ["bundle_files"] = len(files)
    reasons = []
    if summ["bundle_bytes"] > m["bundle_max_bytes"]:
        reasons.append("bundle %d B > %d B" % (summ["bundle_bytes"], m["bundle_max_bytes"]))
    if "FAIL" in v_all or reasons:
        summ["verdict"] = "FAIL"
    elif "INCOMPLETE" in v_all or set(want) != set(STAGES):
        summ["verdict"] = "INCOMPLETE"
        if set(want) != set(STAGES):
            reasons.append("scored stages %s != all six" % want)
    else:
        summ["verdict"] = "PASS"
    summ["reasons"] = reasons
    return summ


# ---------------------------------------------------------------------------------------------------- P5 V4-PROD gate adapter
V4_GATE_SOURCE = "scripts/gate_v4_prod.sh --mode gpu"
GATE_MACHINERY = ("g0_gpu_receipts", "g1_cpu_chain_pass", "g2_attestation", "g3_every_gpu_run_attested", "g4_evidence_complete",
                  "g5_hygiene")
GATE_PHYSICS = "g6_physics_all_layers"
CPU_CHAIN = ("c0_receipts", "c1_cache", "c2_layer1_controls", "c3_layer2_controls", "c4_layer3_control", "c5_mutants",
             "c6_judge_selftest", "c7_hygiene")
V4_HOST_MODES = ("exact_elf_pin", "cross_host_bitexact_hotfiles")     # lane m2-cp2-v4-xhost (tests/v4_prod/v4_receipt.HOST_MODES)
V4_REF_CASES = ("haringvliet01", "canairy_parent", "canairy_nest")     # v4_receipt.REQUIRED_REFERENCE_CASES
V4_GATE_KEYS = ("source", "gate", "mode", "commit", "dirty", "gate_verdict", "evidence_verdict", "criteria", "json_errors", "host_attestation",
                "receipts_invalid", "gpu_commands", "gpu_exec_wall_s", "within_budget", "gpu_commands_unexpected_rc",
                "run_attestation", "layer_docs_invalid", "exe", "exe_sha256", "expected_exe", "layers", "acceptance",
                "deferred_U", "not_admitted_runs_verified", "cpu_chain", "layers_complete", "mutants_killed", "pass", "cp2_verdict",
                "cp2_reasons")
LAYER_KEYS = (("layer1", "layer1_literal_ref64_band", "l1/"), ("layer2", "layer2_vs_serial32", "l2/"),
              ("layer3", "layer3_surrogate", "l3/"), ("layer4", "layer4", "layer4"))


V4_RECEIPT = os.path.join(ROOT, "tests", "v4_prod", "v4_receipt.py")
_V4_SHARED = {}


def _v4_shared():
    """r1 (Neon Pass-1 A1 / minor #2): the ONE strict host attestation validator lives in tests/v4_prod/v4_receipt.py
    (host_attestation_detail_ok, also used by v4_score.py c1 and v4_gpu.py g1).  That module imports numpy (v4lib); this
    scorer is standard library only, so exactly the top-level definitions named by its HOST_DETAIL_SHARED tuple are taken
    from its source (ast) and executed with `re` only.  Any missing / extra / unexpected definition raises (fail closed)."""
    if not _V4_SHARED:
        import ast
        tree = ast.parse(read_text(V4_RECEIPT), V4_RECEIPT)
        names = None
        for n in tree.body:
            if (isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name)
                    and n.targets[0].id == "HOST_DETAIL_SHARED"):
                names = ast.literal_eval(n.value)
        if not isinstance(names, tuple) or "host_attestation_detail_ok" not in names:
            raise ValueError("%s: no HOST_DETAIL_SHARED naming host_attestation_detail_ok" % V4_RECEIPT)
        body, seen = [], []
        for n in tree.body:
            if isinstance(n, ast.FunctionDef) and n.name in names:
                body.append(n)
                seen.append(n.name)
            elif (isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name)
                  and n.targets[0].id in names):
                body.append(n)
                seen.append(n.targets[0].id)
        if sorted(seen) != sorted(names):
            raise ValueError("%s: shared definitions %r != HOST_DETAIL_SHARED %r" % (V4_RECEIPT, sorted(seen), sorted(names)))
        ns = {"re": re, "__builtins__": __builtins__, "__name__": "v4_receipt_shared"}
        exec(compile(ast.Module(body=body, type_ignores=[]), V4_RECEIPT, "exec"), ns)  # noqa: S102 - repo source, fixed names
        if tuple(ns["HOST_MODES"]) != V4_HOST_MODES or tuple(ns["REQUIRED_REFERENCE_CASES"]) != V4_REF_CASES:
            raise ValueError("v4_receipt HOST_MODES / REQUIRED_REFERENCE_CASES differ from cp2_score V4_HOST_MODES / V4_REF_CASES")
        _V4_SHARED.update(ns)
    return _V4_SHARED


def v4_host_attestation_ok(mode, det, pin):
    """lane m2-cp2-v4-xhost: the V4-PROD CPU chain's host attestation (gate.json host_attestation + host_attestation_detail,
    written by tests/v4_prod/v4_score.py from v4_receipt.host_attestation) through the ONE shared strict validator
    v4_receipt.host_attestation_detail_ok (exact keys and types, booleans exactly true, errors [], serial ELF == pin iff
    exact_elf_pin, reference_cases unique non-empty strings incl. haringvliet01 / canairy_parent / canairy_nest).
    -> (ok, reason); an unloadable validator fails closed."""
    try:
        f = _v4_shared()["host_attestation_detail_ok"]
    except (OSError, SyntaxError, ValueError, KeyError) as e:
        return False, "shared host attestation validator unavailable: %s" % (str(e)[:200],)
    return f(mode, det, pin)


def _manifest_pin():
    try:
        return load_manifest(DEFAULT_MANIFEST)[0]["host"]["serial_pin_exe_sha256"]
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _layers_complete(g):
    """Layers 1-4 whose documents the gate found valid (layer_docs_invalid has no entry of that layer) and present."""
    lay = g.get("layers") if isinstance(g.get("layers"), dict) else {}
    inv = g.get("layer_docs_invalid") if isinstance(g.get("layer_docs_invalid"), dict) else {"?": "?"}
    n = 0
    for _, key, pref in LAYER_KEYS:
        x = lay.get(key)
        vals = list(x.values()) if isinstance(x, dict) else [x]
        if vals and all(isinstance(v, str) and v != "MISSING" for v in vals) and not any(k.startswith(pref) for k in inv):
            n += 1
    return n


def v4_gate_extract(g, cpu, commit, exe):
    """gate_gpu.json + gate_cpu_chain.json (both already strictly parsed) -> v4.json body (picked fields + CP2 verdict)."""
    if not isinstance(g, dict) or not isinstance(cpu, dict):
        raise StrictJSONError("gate documents must be JSON objects")
    v = {k: g.get(k) for k in ("gate", "mode", "commit", "dirty", "evidence_verdict", "criteria", "json_errors", "receipts_invalid",
                               "gpu_commands", "gpu_exec_wall_s", "within_budget", "gpu_commands_unexpected_rc", "run_attestation",
                               "layer_docs_invalid", "exe", "exe_sha256", "layers", "acceptance", "not_admitted_runs_verified")}
    v["source"] = V4_GATE_SOURCE
    v["gate_verdict"] = g.get("verdict")
    v["host_attestation"] = g.get("host_attestation")                  # xhost: the GPU gate's copy of the CPU chain's mode
    v["deferred_U"] = g.get("deferred_U") if isinstance(g.get("deferred_U"), list) else None
    v["expected_exe"] = os.path.realpath(exe) if exe else None
    mut = cpu.get("mutants") if isinstance(cpu.get("mutants"), dict) else {}
    fam = mut.get("families_killed") if isinstance(mut.get("families_killed"), dict) else None
    v["cpu_chain"] = {"gate": cpu.get("gate"), "mode": cpu.get("mode"), "commit": cpu.get("commit"), "dirty": cpu.get("dirty"),
                      "verdict": cpu.get("verdict"), "gpu_commands": cpu.get("gpu_commands"), "criteria": cpu.get("criteria"),
                      "families_killed": fam, "host_attestation": cpu.get("host_attestation"),
                      "host_attestation_detail": cpu.get("host_attestation_detail")}
    v["layers_complete"] = _layers_complete(g)
    v["mutants_killed"] = sum(1 for x in (fam or {}).values() if x is True)
    return v


def v4_gate_verdict(v, commit, p, pin=None):
    """Re-derive the CP2 P5 verdict from the adapter fields (used by the adapter AND the scorer; nothing is trusted as is).
    FAIL: any machinery / binding / hygiene check false, or g6 physics false, or a gate FAIL.  INCOMPLETE: machinery complete,
    g6 true, gate INCOMPLETE (deferred [U] rows).  PASS: only a gate PASS with every check true."""
    bad = []
    if v.get("gate") != "v4-prod-gpu" or v.get("mode") != "gpu":
        bad.append("gate/mode %r/%r != v4-prod-gpu/gpu" % (v.get("gate"), v.get("mode")))
    if not HEX40.fullmatch(commit or "") or v.get("commit") != commit:
        bad.append("gate commit %r != bundle commit %r (stale or foreign V4-PROD evidence)" % (v.get("commit"), commit))
    if v.get("dirty") is not False:
        bad.append("gate dirty %r (needs exactly false: clean libswg build of this commit)" % (v.get("dirty"),))
    if v.get("evidence_verdict") != "COMPLETE":
        bad.append("evidence_verdict %r != COMPLETE" % (v.get("evidence_verdict"),))
    cr = v.get("criteria")
    if not isinstance(cr, dict) or set(cr) != set(GATE_MACHINERY + (GATE_PHYSICS,)) or not all(isinstance(x, bool) for x in cr.values()):
        bad.append("criteria %r (need exactly g0..g6, booleans)" % (cr,))
        cr = {}
    for k in GATE_MACHINERY:
        if cr and cr.get(k) is not True:
            bad.append("%s %r" % (k, cr.get(k)))
    for k, want in (("json_errors", {}), ("receipts_invalid", {}), ("gpu_commands_unexpected_rc", []), ("layer_docs_invalid", {})):
        if v.get(k) != want:
            bad.append("%s %r != %r" % (k, v.get(k), want))
    if not is_int(v.get("gpu_commands")) or v["gpu_commands"] < 1:
        bad.append("gpu_commands %r (need an int >= 1: the GPU chain really ran)" % (v.get("gpu_commands"),))
    if not is_num(v.get("gpu_exec_wall_s")) or v["gpu_exec_wall_s"] <= 0:
        bad.append("gpu_exec_wall_s %r" % (v.get("gpu_exec_wall_s"),))
    if v.get("within_budget") is not True:
        bad.append("within_budget %r" % (v.get("within_budget"),))
    ra = v.get("run_attestation")
    if not isinstance(ra, dict) or not ra or not all(x is True for x in ra.values()):
        bad.append("run_attestation not all true %r" % ({k: x for k, x in ra.items() if x is not True} if isinstance(ra, dict) else ra,))
    if not nonempty_str(v.get("exe")) or v.get("exe") != v.get("expected_exe") or not is_hex64(v.get("exe_sha256")):
        bad.append("gate exe %r / sha256 %r != this run's prod host %r" % (v.get("exe"), v.get("exe_sha256"), v.get("expected_exe")))
    c = v.get("cpu_chain") if isinstance(v.get("cpu_chain"), dict) else {}
    cc = c.get("criteria")
    if (c.get("gate") != "v4-prod" or c.get("mode") != "cpu-selfcheck" or c.get("commit") != commit or c.get("dirty") is not False
            or c.get("verdict") != "PASS" or not is_int(c.get("gpu_commands")) or c["gpu_commands"] != 0
            or not isinstance(cc, dict) or set(cc) != set(CPU_CHAIN) or not all(cc[k] is True for k in CPU_CHAIN)):
        bad.append("CPU chain not a clean PASS of this commit with 0 GPU commands and c0..c7 true: %r" % (
            _pick(c, ("gate", "mode", "commit", "dirty", "verdict", "gpu_commands")),))
    hok, hwhy = v4_host_attestation_ok(c.get("host_attestation"), c.get("host_attestation_detail"), pin or _manifest_pin())
    if not hok:
        bad.append("CPU chain host attestation: %s" % hwhy)
    if v.get("host_attestation") != c.get("host_attestation"):
        bad.append("GPU gate host_attestation %r != CPU chain %r" % (v.get("host_attestation"), c.get("host_attestation")))
    fam = c.get("families_killed")
    if not isinstance(fam, dict) or len(fam) != p["mutants_killed"] or v.get("mutants_killed") != p["mutants_killed"] \
            or not all(x is True for x in fam.values()):
        bad.append("mutants_killed %r of %r (families %r)" % (v.get("mutants_killed"), p["mutants_killed"], fam))
    if v.get("layers_complete") != p["layers_complete"]:
        bad.append("layers_complete %r != %d" % (v.get("layers_complete"), p["layers_complete"]))
    gv = v.get("gate_verdict")
    if gv not in ("PASS", "INCOMPLETE", "FAIL"):
        bad.append("gate verdict %r" % (gv,))
    if bad:
        return "FAIL", bad
    if cr.get(GATE_PHYSICS) is not True:
        lay = v.get("layers") if isinstance(v.get("layers"), dict) else {}
        return "FAIL", ["%s false: literal V4-PROD physics FAIL on the GPU prod path (gate verdict %s; layers %s)" % (
            GATE_PHYSICS, gv, json.dumps({k: lay.get(k) for k in ("layer1_literal_ref64_band", "layer2_forced18", "layer3_surrogate",
                                                                   "layer4")}, sort_keys=True)[:600])]
    if gv == "FAIL":
        return "FAIL", ["gate verdict FAIL with every criterion true"]
    if gv == "INCOMPLETE":
        n = len(v.get("deferred_U") or [])
        return "INCOMPLETE", ["V4-PROD gate INCOMPLETE: machinery COMPLETE + physics g6 true, %d deferred [U] rows keep it unpublishable" % n]
    if not isinstance(v.get("deferred_U"), list):   # r1 A1: an omitted / non-list deferred_U never scores PASS
        return "FAIL", ["gate verdict PASS without a deferred_U list (%r): fail closed" % (v.get("deferred_U"),)]
    if v["deferred_U"] != []:
        return "FAIL", ["gate verdict PASS with deferred [U] rows %r (inconsistent)" % (v["deferred_U"][:3],)]
    return "PASS", []


def v4_prewarm_ok(w, commit, pin=None):
    """The gate's CPU chain (W/gate.json) of this commit PASSed in W and kept its runs (SWG_V4_KEEP_RUNS=1): --mode gpu then
    resumes it through the gate's own receipts instead of ~30 min of in-slot CPU work.  -> (ok, reason)."""
    gp = os.path.join(w, "gate.json")
    if not os.path.isfile(gp):
        return False, "no %s" % gp
    try:
        g = load_strict(gp)
    except (ValueError, UnicodeDecodeError) as e:
        return False, "gate.json: %s" % e
    if not isinstance(g, dict):
        return False, "gate.json not an object"
    for k, want in (("gate", "v4-prod"), ("mode", "cpu-selfcheck"), ("commit", commit), ("dirty", False), ("verdict", "PASS"),
                    ("gpu_commands", 0)):
        if g.get(k) != want or (k in ("dirty", "gpu_commands") and type(g.get(k)) is not type(want)):
            return False, "gate.json %s %r != %r" % (k, g.get(k), want)
    hok, hwhy = v4_host_attestation_ok(g.get("host_attestation"), g.get("host_attestation_detail"), pin or _manifest_pin())
    if not hok:
        return False, "gate.json %s" % hwhy
    if not os.path.isdir(os.path.join(w, "runs")):
        return False, "no %s/runs (prewarm with SWG_V4_KEEP_RUNS=1)" % w
    return True, "ok (%s)" % g["host_attestation"]


# ---------------------------------------------------------------------------------------------------- kit stager helpers
def _kv(path):
    """A strict `key: value` attestation file (E.load_kv_strict: NUL / control bytes, bad UTF-8, a line without ':', an
    empty / whitespace key, leading whitespace and duplicate keys refused) whose keys are additionally [A-Za-z0-9_]+.
    Every refusal raises StrictJSONError (this module's one evidence-refusal class since r1 A3); OSError passes through."""
    try:
        out = E.load_kv_strict(path)
    except E.StrictKVError as e:
        raise StrictJSONError("%s: %s" % (path, e)) from None
    for k in out:
        if not re.fullmatch(r"[A-Za-z0-9_]+", k):                  # r1 A3: invalid key
            raise StrictJSONError("%s: invalid key %r" % (path, k))
    return out


def serial_pin_check(fingerprint, m):
    """oracle/build/serial.fingerprint exe_sha256 == cmake/oracle_pin.txt exe_sha256 == manifest pin. -> (ok, reason)."""
    try:
        fp = _kv(fingerprint)
        pin = _kv(os.path.join(ROOT, "cmake", "oracle_pin.txt"))
    except (OSError, ValueError) as e:
        return False, str(e)
    got, want, man = fp.get("exe_sha256"), pin.get("exe_sha256"), m["host"]["serial_pin_exe_sha256"]
    if fp.get("variant") not in (None, "serial"):
        return False, "fingerprint variant %r" % fp.get("variant")
    if not is_hex64(got) or got != want or want != man:
        return False, "serial exe_sha256 %r != pin %r (oracle_pin.txt) / %r (manifest): the kit must come from the pinned oracle" % (got, want, man)
    return True, "ok"


def predicted_optin_smem_bytes(max_sector_dirs, msc, mapping="cta", prod=False):
    """[I] strict shared-memory payload of one transport worker (src/point/texec_cuda.cu:181-189 + executor_cuda.cuh:41-43,
    release build: no debug guard): cta (4 n + 3) msc reals, warp 3 n msc (prod 2 n, >= 3), aligned to 16 B; real = 4 B."""
    n = max(int(max_sector_dirs), 1)
    if mapping == "warp":
        reals = (max(2 * n, 3) if prod else 3 * n) * msc
    else:
        reals = (4 * n + 3) * msc
    return ((reals + 3) // 4) * 4 * 4


def optin_expected(bench_json_path, capsule, m):
    """CPU-backend strict bench_speed JSON of the opt-in capsule -> optin.expected.json (refuses an illegal deck)."""
    d = _last_json_line(bench_json_path)
    if not isinstance(d, dict):
        raise StrictJSONError("%s: no bench_speed JSON line" % bench_json_path)
    need = {"mode": "transport", "backend": "cpu", "profile": "strict", "batch": 1, "iters": stage_of(m, "P3")["predicates"]["driver_iters"]}
    for k, want in need.items():
        if d.get(k) != want:
            raise StrictJSONError("bench_speed %s %r != %r" % (k, d.get(k), want))
    for k in ("all_slots_crc", "crc0", "max_sector_dirs", "msc", "mdc", "mcgrd"):
        if not is_int(d.get(k)) or d[k] < 0:
            raise StrictJSONError("bench_speed %s %r" % (k, d.get(k)))
    lo, hi = stage_of(m, "P3")["predicates"]["optin_smem_bytes_gt"], m["card"]["smem_optin_nominal_bytes"]
    pred = predicted_optin_smem_bytes(d["max_sector_dirs"], d["msc"], "cta")
    if not (lo < pred <= hi):
        raise StrictJSONError("not a legal opt-in deck: predicted cta SMEM %d B not in (%d, %d] (max_sector_dirs %d, msc %d)" % (
            pred, lo, hi, d["max_sector_dirs"], d["msc"]))
    return {"all_slots_crc": d["all_slots_crc"], "crc0": d["crc0"],
            "source": "bench_speed --backend cpu (strict CPU backend, transport-only, batch 1, iters %d) of the staged capsule" % d["iters"],
            "capsule_sha256": sha256_file(capsule), "max_sector_dirs": d["max_sector_dirs"], "msc": d["msc"], "mdc": d["mdc"],
            "mcgrd": d["mcgrd"], "smem_request_bytes_predicted_cta": pred, "smem_request_label": "[I] formula of texec_cuda.cu:181-189"}


KIT_ITEMS = (  # (path, kind, stages, required)
    ("serial/haringvliet01", "dir", "P0,P1", True), ("serial/canairy_parent", "dir", "P0,P1", True),
    ("serial/canairy_nest", "dir", "P0,P1", True), ("sordup.swgc", "file", "P2", True), ("optin.swgc", "file", "P3", True),
    ("optin.expected.json", "file", "P3", True), ("v4-manifest.json", "file", "P5", True),
    ("coastal_work", "dir", "P4 (fallback, INCOMPLETE)", False), ("inverse", "exe", "P4 (legacy launcher)", False),
    ("inverse_profiles/FIX-WD-5/capsule.swgc", "file", "P4", False), ("inverse_profiles/FIX-WD-5/capsule_b.swgc", "file", "P4", False),
    ("inverse_profiles/FIX-WD-5/serial_ref.json", "file", "P4", False),
    ("inverse_profiles/TNF-MART-5/capsule.swgc", "file", "P4", False), ("inverse_profiles/TNF-MART-5/capsule_b.swgc", "file", "P4", False),
    ("inverse_profiles/TNF-MART-5/serial_ref.json", "file", "P4", False), ("v4-prod", "exe", "P5 (legacy)", False))
P4_REF_SCHEMA = "swg-cp2-p4-ref/1"
P4_RESULT_SOURCE = "cp2_p4_runner"
P4_ANCHOR_KEYS = ("case", "deck_sha256", "bot_sha256", "iterations", "accuracy", "hot_sha256", "mat_sha256", "ac2_sha256", "ac2_words",
                  "roi_field_sha256", "roi_sha256", "wet_sha256", "nwet", "nodes", "capsule_sha256", "mxc", "myc", "mcgrd", "mdc", "msc")


def p4_profile_check(kit, profile, m):
    """(ok, why): $KIT/inverse_profiles/<profile>/ holds capsule.swgc + capsule_b.swgc + serial_ref.json, the reference is
    strict JSON of this schema / profile, bound to the manifest serial pin, its input_sha256 / capsule_b_sha256 are the
    actual capsule hashes, its ROI fields are the manifest's, and every digest / count is exactly typed."""
    try:
        cfg = stage_of(m, "P4")["builtin"]["profiles"][profile]
    except KeyError:
        return False, "profile %r not in the manifest P4 builtin profiles" % (profile,)
    d = os.path.join(kit, "inverse_profiles", profile)
    cap, capb, rp = (os.path.join(d, n) for n in ("capsule.swgc", "capsule_b.swgc", "serial_ref.json"))
    for f in (cap, capb, rp):
        if not os.path.isfile(f) or os.path.islink(f):
            return False, "missing %s" % os.path.relpath(f, kit)
    try:
        r = load_strict(rp)
    except (ValueError, UnicodeDecodeError) as e:
        return False, "serial_ref.json: %s" % e
    if not isinstance(r, dict):
        return False, "serial_ref.json is not an object"
    if r.get("schema") != P4_REF_SCHEMA or r.get("profile") != profile:
        return False, "serial_ref schema/profile %r/%r" % (r.get("schema"), r.get("profile"))
    if r.get("serial_exe_sha256") != m["host"]["serial_pin_exe_sha256"]:
        return False, "serial_exe_sha256 %r != manifest pin" % (r.get("serial_exe_sha256"),)
    if not is_hex64(r.get("input_sha256")) or r["input_sha256"] != sha256_file(cap):
        return False, "input_sha256 %r != sha256(capsule.swgc)" % (r.get("input_sha256"),)
    if not is_hex64(r.get("capsule_b_sha256")) or r["capsule_b_sha256"] != sha256_file(capb):
        return False, "capsule_b_sha256 != sha256(capsule_b.swgc)"
    if r.get("roi_fields") != cfg["roi_fields"] or r.get("bnaut") != cfg["bnaut"] or type(r.get("bnaut")) is not int:
        return False, "roi_fields / bnaut differ from the manifest"
    for k in ("mxc", "myc", "mcgrd", "mdc", "msc", "nbins", "nodes"):
        if not is_int(r.get(k)) or r[k] <= 0:
            return False, "%s %r" % (k, r.get(k))
    if r["nbins"] != r["mdc"] * r["msc"] or r["nodes"] != r["mxc"] * r["myc"] or [r["mxc"], r["myc"]] != cfg["grid"]:
        return False, "grid %r x %r (nbins %r, nodes %r) != manifest grid %r" % (r["mxc"], r["myc"], r["nbins"], r["nodes"], cfg["grid"])
    for key, case, capsha in (("base", cfg["base_case"], r["input_sha256"]), ("variant_b", cfg["variant_b_case"], r["capsule_b_sha256"])):
        a = r.get(key)
        if not isinstance(a, dict) or any(k not in a for k in P4_ANCHOR_KEYS):
            return False, "%s anchor incomplete" % key
        if a["case"] != case or a["capsule_sha256"] != capsha:
            return False, "%s anchor case %r / capsule binding" % (key, a["case"])
        if any(a[k] != r[k] or not is_int(a[k]) for k in ("mxc", "myc", "mcgrd", "mdc", "msc", "nodes")):
            return False, "%s anchor grid differs" % key
        if not all(is_hex64(a[k]) for k in ("deck_sha256", "bot_sha256", "hot_sha256", "mat_sha256", "ac2_sha256", "roi_sha256", "wet_sha256")):
            return False, "%s anchor digests not 64-hex" % key
        if not (is_int(a["iterations"]) and a["iterations"] >= 1 and is_int(a["ac2_words"]) and
                a["ac2_words"] == (a["mcgrd"] - 1) * r["nbins"] and is_int(a["nwet"]) and 0 < a["nwet"] <= a["nodes"]):
            return False, "%s anchor counts (iterations %r, ac2_words %r, nwet %r)" % (key, a["iterations"], a["ac2_words"], a["nwet"])
        if not (isinstance(a["accuracy"], list) and len(a["accuracy"]) == a["iterations"] - 1 and
                all(isinstance(x, str) and re.fullmatch(r"\d+\.\d\d", x) for x in a["accuracy"])):
            return False, "%s anchor accuracy log %r" % (key, a["accuracy"])
        fd = a["roi_field_sha256"]
        if not isinstance(fd, dict) or sorted(fd) != sorted(cfg["roi_fields"]) or not all(is_hex64(v) for v in fd.values()):
            return False, "%s anchor ROI field digests" % key
    if r["base"]["ac2_sha256"] == r["variant_b"]["ac2_sha256"] or r["base"]["bot_sha256"] == r["variant_b"]["bot_sha256"]:
        return False, "base and variant b are not distinct"
    return True, "ok (%s, %s)" % (r["base"]["case"], r["variant_b"]["case"])


def p4_mode(kit):
    """the P4 path scripts/cp2_sm120.sh takes for this kit (same order): legacy launcher > built-in > coastal fallback"""
    if not kit:
        return "none"
    if os.path.isfile(os.path.join(kit, "inverse")) and os.access(os.path.join(kit, "inverse"), os.X_OK):
        return "legacy"
    if os.path.isdir(os.path.join(kit, "inverse_profiles")):
        return "builtin"
    if os.path.isdir(os.path.join(kit, "coastal_work")):
        return "coastal"
    return "none"


def kit_manifest(kit, commit, m):
    """Census of a staged kit: every item with size / SHA-256 (files) and a per-stage readiness line."""
    items, ready = {}, {}
    for rel, kind, stages, req in KIT_ITEMS:
        p = os.path.join(kit, rel)
        ok = os.path.isdir(p) if kind == "dir" else (os.path.isfile(p) and (kind != "exe" or os.access(p, os.X_OK)))
        rec = {"present": ok, "stages": stages, "required": req}
        if ok and kind != "dir":
            rec["sha256"], rec["bytes"] = sha256_file(p), os.path.getsize(p)
        if ok and kind == "dir":
            rec["files"] = sum(len(fn) for _, _, fn in os.walk(p))
        items[rel] = rec
    vm = os.path.join(ROOT, "tests", "v4_prod", "v4_manifest.json")
    items["v4-manifest.json"]["matches_checkout"] = bool(items["v4-manifest.json"]["present"] and os.path.isfile(vm)
                                                         and sha256_file(vm) == items["v4-manifest.json"].get("sha256"))
    ready["P0"] = "ready" if all(items["serial/" + c]["present"] for c in ("haringvliet01", "canairy_parent", "canairy_nest")) else "blocked: serial/"
    ready["P1"] = ready["P0"]
    ready["P2"] = "ready (built-in bench_speed --profile-iter)" if items["sordup.swgc"]["present"] else "blocked: sordup.swgc"
    ready["P3"] = "ready" if items["optin.swgc"]["present"] and items["optin.expected.json"]["present"] else "blocked: optin"
    prof = {}
    for run in stage_of(m, "P4")["runs"]:
        ok, why = p4_profile_check(kit, run["profile"], m)
        prof[run["profile"]] = {"ok": ok, "why": why}
    items["inverse_profiles"] = {"present": os.path.isdir(os.path.join(kit, "inverse_profiles")), "stages": "P4", "required": False,
                                 "profiles": prof}
    mode = p4_mode(kit)
    if mode == "legacy":
        ready["P4"] = "ready (legacy inverse launcher)"
    elif mode == "builtin":
        bad = sorted(p for p, v in prof.items() if not v["ok"])
        ready["P4"] = ("ready (built-in cp2_p4_runner.py + batch_fp_tool: %s)" % ", ".join(sorted(prof)) if not bad else
                       "blocked: inverse_profiles invalid: %s" % "; ".join("%s: %s" % (p, prof[p]["why"]) for p in bad))
    elif mode == "coastal":
        ready["P4"] = "fallback: coastal_work (scores INCOMPLETE at best)"
    else:
        ready["P4"] = "blocked: no inverse_profiles (scripts/cp2_stage_kit.sh), no legacy inverse launcher and no coastal_work"
    ready["P5"] = ("ready (legacy kit v4-prod)" if items["v4-prod"]["present"] else
                   "ready (built-in scripts/gate_v4_prod.sh --mode gpu; prewarm its CPU chain off-slot)")
    return {"schema": "swg-cp2-kit/1", "commit": commit, "manifest_sha256": sha256_file(DEFAULT_MANIFEST),
            "serial_pin_exe_sha256": m["host"]["serial_pin_exe_sha256"], "items": items, "readiness": ready}


# ---------------------------------------------------------------------------------------------------- runner helpers
def receipt_ok(stage, out, commit, arch, m, msha):
    """--resume keeps a receipt only if it is strict JSON, of this schema / stage / commit / manifest, measured on
    `arch` (== the manifest card), done, and scores PASS.  -> (ok, reason)."""
    p = os.path.join(out, "receipts", stage + ".json")
    if stage not in STAGES:
        return False, "unknown stage"
    if not os.path.exists(p):
        return False, "no receipt"
    try:
        r = load_strict(p)
    except (ValueError, UnicodeDecodeError) as e:
        return False, "malformed receipt: %s" % e
    if not isinstance(r, dict):
        return False, "receipt not an object"
    for k, want in (("schema", RECEIPT_SCHEMA), ("stage", stage), ("commit", commit), ("manifest_sha256", msha),
                    ("measured_arch", arch), ("status", "done")):
        if r.get(k) != want:
            return False, "%s %r != %r" % (k, r.get(k), want)
    v, why = eval_stage(stage, r, m, msha, commit)
    if v != "PASS":
        return False, "scores %s: %s" % (v, "; ".join(why)[:300])
    return True, "ok"


def preflight(out, m):
    """device.csv + compute_apps.csv (nvidia-smi) -> device.json (atomic); refuses a busy / wrong / multi GPU."""
    ip = m["idle_preflight"]
    rows = [l for l in read_text(os.path.join(out, "device.csv")).splitlines() if l.strip()]
    if len(rows) != 1:
        sys.exit("[cp2] expected exactly one GPU, nvidia-smi lists %d (set CUDA_VISIBLE_DEVICES and rerun)" % len(rows))
    f = [x.strip() for x in rows[0].split(",")]
    if len(f) != 6:
        sys.exit("[cp2] preflight: cannot parse nvidia-smi row %r" % rows[0])
    name, cc, util, used, total, drv = f
    apps = [l for l in read_text(os.path.join(out, "compute_apps.csv")).splitlines() if l.strip()] \
        if os.path.exists(os.path.join(out, "compute_apps.csv")) else []
    try:
        dev = {"name": name, "compute_cap": cc, "arch": "sm_" + cc.replace(".", ""), "util_percent": int(util),
               "used_vram_bytes": int(used) * 2 ** 20, "total_vram_bytes": int(total) * 2 ** 20, "driver": drv,
               "foreign_compute_apps": apps}
    except ValueError:
        sys.exit("[cp2] preflight: non-integer nvidia-smi fields %r" % rows[0])
    write_atomic(os.path.join(out, "device.json"), dev)
    err = []
    if dev["arch"] != m["card"]["arch"] or m["card"]["name_contains"] not in name:
        err.append("device %s %s is not the manifest card %s" % (name, dev["arch"], m["card"]["arch"]))
    if dev["util_percent"] > ip["max_gpu_util_percent"]:
        err.append("GPU busy: %d %%" % dev["util_percent"])
    if len(apps) > ip["max_foreign_compute_apps"]:
        err.append("foreign compute apps: %s" % apps)
    if dev["used_vram_bytes"] > ip["max_used_vram_bytes"]:
        err.append("VRAM in use: %d B" % dev["used_vram_bytes"])
    if err:
        sys.exit("[cp2] preflight refused: " + "; ".join(err))
    print("[cp2] preflight OK: %s %s driver %s" % (name, dev["arch"], drv))


def _typed(spec):
    """key=type:value for json-write; type in int|float|str|bool|null|hex64|hex64opt (hex64opt: empty -> null)."""
    k, _, tv = spec.partition("=")
    t, _, v = tv.partition(":")
    if not k or not _:
        raise ValueError("json-write: bad field %r" % spec)
    if t == "int":
        if not re.fullmatch(r"-?\d+", v):
            raise ValueError("json-write: %s not an int: %r" % (k, v))
        return k, int(v)
    if t == "float":
        x = float(v)
        if not math.isfinite(x):
            raise ValueError("json-write: %s non-finite" % k)
        return k, x
    if t == "str":
        return k, v
    if t == "bool":
        if v not in ("true", "false"):
            raise ValueError("json-write: %s not a bool: %r" % (k, v))
        return k, v == "true"
    if t == "null":
        return k, None
    if t in ("hex64", "hex64opt"):
        if t == "hex64opt" and v == "":
            return k, None
        if not HEX64.fullmatch(v):
            raise ValueError("json-write: %s not 64-hex: %r" % (k, v))
        return k, v
    raise ValueError("json-write: unknown type %r" % t)


# ---------------------------------------------------------------------------------------------------- CLI
def _arg(a, flag, default=None):
    if flag in a:
        i = a.index(flag)
        if i + 1 >= len(a):
            sys.exit("missing value for %s" % flag)
        return a[i + 1]
    return default


def main(argv):
    if not argv:
        sys.exit(__doc__)
    cmd, a = argv[0], argv[1:]
    mpath = _arg(a, "--manifest")
    if cmd == "ncu-csv":
        try:
            print(dumps(parse_ncu_csv(read_text(a[0]))), end="")
        except NcuError as e:
            print("ncu-csv: %s" % e, file=sys.stderr)
            return 1
        return 0
    if cmd == "serial-attest":
        jp = _arg(a, "--json")
        pos = [x for i, x in enumerate(a) if not x.startswith("--") and (i == 0 or a[i - 1] not in ("--json", "--manifest"))]
        res = serial_attest(pos[0], pos[1:])
        if jp:
            write_atomic(jp, res)
        print(dumps(res), end="")
        return 0 if res["all_match"] else 1
    if cmd == "json-get":   # json-get <file> <key>: scalar member of a strict JSON object
        d = load_strict(a[0])
        v = d.get(a[1]) if isinstance(d, dict) else None
        if v is None or isinstance(v, (dict, list)):
            sys.exit("json-get: %s has no scalar %r" % (a[0], a[1]))
        print(v)
        return 0
    if cmd == "json-write":
        obj = {}
        for spec in a[1:]:
            k, v = _typed(spec)
            if k in obj:
                sys.exit("json-write: duplicate key %r" % k)
            obj[k] = v
        write_atomic(a[0], obj)
        return 0
    m, msha = load_manifest(mpath)
    if cmd == "v4-prewarm-ok":
        commit = _arg(a, "--commit")
        if not HEX40.fullmatch(commit or ""):
            sys.exit("v4-prewarm-ok needs --commit <40-hex>")
        ok, why = v4_prewarm_ok(a[0], commit, m["host"]["serial_pin_exe_sha256"])
        print("[cp2] V4-PROD CPU chain prewarm %s: %s" % ("ok" if ok else "missing", why))
        return 0 if ok else 1
    if cmd == "v4-gate":   # v4-gate <gate_gpu.json> <gate_cpu_chain.json> --commit <sha> --exe <path> --json <v4.json>
        commit, exe, jp = _arg(a, "--commit"), _arg(a, "--exe"), _arg(a, "--json")
        if not HEX40.fullmatch(commit or "") or not exe or not jp or len(a) < 2:
            sys.exit("v4-gate <gate_gpu.json> <gate_cpu_chain.json> --commit <40-hex> --exe <prod swangpu> --json <out>")
        v = v4_gate_extract(load_strict(a[0]), load_strict(a[1]), commit, exe)
        v["cp2_verdict"], v["cp2_reasons"] = v4_gate_verdict(v, commit, stage_of(m, "P5")["predicates"], m["host"]["serial_pin_exe_sha256"])
        v["pass"] = v["cp2_verdict"] == "PASS"
        write_atomic(jp, v)
        print("[cp2] v4-gate: CP2 P5 %s (gate verdict %s, evidence %s)" % (v["cp2_verdict"], v["gate_verdict"], v["evidence_verdict"]))
        return 0
    if cmd == "serial-pin-check":
        ok, why = serial_pin_check(a[0], m)
        print("[cp2-kit] serial pin %s: %s" % ("ok" if ok else "MISMATCH", why), file=sys.stderr)
        return 0 if ok else 1
    if cmd == "optin-expected":
        jp = _arg(a, "--json")
        if not jp or len(a) < 2:
            sys.exit("optin-expected <bench_cpu.json> <capsule> --json <out>")
        write_atomic(jp, optin_expected(a[0], a[1], m))
        return 0
    if cmd == "kit-manifest":
        commit, jp = _arg(a, "--commit"), _arg(a, "--json")
        if not HEX40.fullmatch(commit or "") or not jp:
            sys.exit("kit-manifest <kit> --commit <40-hex> --json <out>")
        km = kit_manifest(a[0], commit, m)
        write_atomic(jp, km)
        for k in sorted(km["readiness"]):
            print("READY %s %s" % (k, km["readiness"][k]))
        return 0
    if cmd == "plan":
        print(dumps(plan(m)), end="")
        return 0
    if cmd == "get" and len(a) == 1:   # get <top-level scalar>
        v = m.get(a[0])
        if v is None or isinstance(v, (dict, list)):
            sys.exit("get: manifest has no scalar %r" % a[0])
        print(v)
        return 0
    if cmd == "dry-lines":
        s = stage_of(m, a[0])
        for c in s["commands"]:
            print("CMD %s %s timeout_s=%d :: %s" % (s["id"], c["name"], c["timeout_s"], c["cmd"]))
        for r in s.get("rows", []):
            print("ROW %s %s b=%d ex=%s map=%s split=%s q_arch_bytes=%d" % (s["id"], r["tag"], r["batch"], r["executor"], r["mapping"], r["split"], r["q_arch_bytes"]))
        if s["id"] == "P0":
            for n in s["required_cuda_artifacts"]:
                print("AUDIT P0 cuda %s (lelf/lptx/res-usage rc 0, >=1 sm_120 cubin, 0 PTX, >=1 function, STACK=LOCAL=0)" % n)
            for n in s["required_host_executables"]:
                print("AUDIT P0 host %s (present, executable, 0 PTX)" % n)
            for n in s.get("excluded_from_cubin_audit", []):
                print("AUDIT P0 excluded %s (pure C++, no device code)" % n)
        return 0
    if cmd == "p4-runs":
        for r in stage_of(m, "P4")["runs"]:
            print(r["profile"], r["batch"])
        return 0
    if cmd == "p4-mode":
        print(p4_mode(a[0] if a else ""))
        return 0
    if cmd == "p4-check":
        ok, why = p4_profile_check(a[0], a[1], m)
        print("[cp2] P4 profile %s: %s" % (a[1], why), file=sys.stderr)
        return 0 if ok else 1
    if cmd == "p2-rows":
        for r in stage_of(m, "P2")["rows"]:
            print(r["tag"], r["driver"], r["batch"], r["executor"], r["mapping"], int(r["split"]))
        return 0
    if cmd == "p0-artifacts":
        key = {"cuda": "required_cuda_artifacts", "host": "required_host_executables", "excluded": "excluded_from_cubin_audit"}[a[0]]
        for n in stage_of(m, "P0").get(key, []):
            print(n)
        return 0
    if cmd == "preflight":
        preflight(a[0], m)
        return 0
    if cmd == "receipt-ok":
        commit, arch = _arg(a, "--commit"), _arg(a, "--arch")
        if not HEX40.fullmatch(commit or "") or not re.fullmatch(r"sm_\d+", arch or ""):
            sys.exit("receipt-ok needs --commit <40-hex> --arch sm_NN")
        ok, why = receipt_ok(a[0], a[1], commit, arch, m, msha)
        print("[cp2] %s: receipt-ok %s (%s)" % (a[0], "yes" if ok else "no", why), file=sys.stderr)
        return 0 if ok else 1
    if cmd == "get":   # get <stage> <command-name> timeout_s | get <stage> <scalar key> (budget_s, profile_iter, iters)
        s = stage_of(m, a[0])
        if len(a) == 2:
            v = s.get(a[1])
            if v is None or isinstance(v, (dict, list, bool)):
                sys.exit("get: stage %s has no scalar %r" % (a[0], a[1]))
            print(v)
        else:
            print([c for c in s["commands"] if c["name"] == a[1]][0][a[2]])
        return 0
    if cmd == "receipt":
        commit, arch = _arg(a, "--commit"), _arg(a, "--arch")
        if not HEX40.fullmatch(commit or "") or not re.fullmatch(r"sm_\d+", arch or ""):
            sys.exit("receipt needs --commit <40-hex> --arch sm_NN")
        r = build_receipt(a[0], a[1], commit, arch, _arg(a, "--kit"), m, msha)
        print("[cp2] receipt %s status=%s" % (a[0], r["status"]))
        return 0
    if cmd == "score":
        out = a[0]
        st = _arg(a, "--stages")
        summ = score(out, _arg(a, "--commit"), m, msha, st.split(",") if st else None)
        text = dumps(summ)
        if "--write" in a:
            sp = os.path.join(out, "summary.json")
            if os.path.exists(sp) and not os.access(sp, os.W_OK):
                sys.exit("summary.json is sealed (read-only): the bundle is immutable")
            write_atomic(sp, summ)
        print(text, end="")
        return {"PASS": 0, "FAIL": 1, "INCOMPLETE": 3}[summ["verdict"]]
    sys.exit(__doc__)


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except StrictJSONError as e:
        print("cp2_score: strict JSON violation: %s" % e, file=sys.stderr)
        sys.exit(1)
    except ValueError as e:
        print("cp2_score: %s" % e, file=sys.stderr)
        sys.exit(1)
