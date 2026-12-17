"""Batch planning and execution of swg_batch `run`, plus the bitwise output `compare`.

Execution paths
---------------
cli    every case runs the hosted `swangpu` binary in its own case directory `<out-dir>/<id>/` (copied deck + inputs,
       no symlinks, E58) under a bounded worker pool (`--jobs`, default 1: one GPU solve at a time).
serve  a group of cases with an identical deck signature (same grid, physics, bathymetry, numerics, outputs; only
       SET LEVEL, uniform WIND and the boundary spectrum files differ) that satisfies the Stage-21 contract of
       `swg-serve` (src/nest/serve.cpp load_stage21 / run_stage21): the group's first case (the anchor) runs through
       `swangpu` with SWG_CAPSULE set (its own verified result + the base capsule), the anchor's emulated LEVEL / U10 /
       WDIC are checked bit for bit against the capsule, then ONE `swg-serve` process loads the capsule once and solves
       the remaining cases in `run_stage21` calls of <= --serve-chunk hours (VRAM-tiled by the server, `max_tile`
       "auto"), each hour's MAT-5 CRC-32 and byte count re-verified on disk.
auto   serve for every statically servable group of >= 2 cases whose anchor check passes, cli for everything else
       (each fallback is recorded in `fallback_reason`); `--mode serve` refuses instead of downgrading.

Per-hour forcing values are SWAN's own REAL*4 values: the LEESEL number parser (ocpcre.ftn:1697-1775, INREAL
ocpcre.ftn:366/544) and the wind direction chain (swanpre1.ftn:2783-2798 DEGCNV + swanmain.ftn:3972-3973 SWPREP) are
emulated in float32; a token whose value depends on the double-precision power algorithm is never served.
"""

import concurrent.futures
import fractions
import math
import os
import queue
import shutil
import struct
import subprocess
import threading
import time
import zlib

from . import CASE_RECEIPT_FORMAT, SUMMARY_FORMAT, __version__
from .manifest import resolve_inputs
from .swanrun import (EXIT_OK, BatchError, atomic_write_json, clear_stale, dumps_json, effective_backend_fallback,
                      judge_run, kill_group, loads_strict, output_hashes, read_json_strict, run_bounded,
                      safe_relative_name, sha256_bytes, sha256_file, swangpu_env, utc_now)

MARKER = ".swg_batch_case"
RECEIPT = "swg_batch_case.json"
SERVE_PROTOCOL = "swg-serve/1"
MAX_SERVE_HOURS = 1024  # serve.cpp max_hours


# ======================================================================================= float32 emulation
def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def f32_bits(x):
    return struct.unpack("<I", struct.pack("<f", x))[0]


def _powidf2(x, m):
    """libgcc __powidf2 (gfortran real**integer with a variable exponent)."""
    n = -m if m < 0 else m
    y = x if n % 2 else 1.0
    while True:
        n >>= 1
        if not n:
            break
        x = x * x
        if n % 2:
            y = y * x
    return 1.0 / y if m < 0 else y


def _pow_invert_first(x, m):
    """libgfortran pow_r8_i4 (inverts before squaring)."""
    p, n = 1.0, m
    if n < 0:
        n, x = -n, 1.0 / x
    while n:
        if n & 1:
            p *= x
        n >>= 1
        if n:
            x *= x
    return p


def _f32_nearest(fr):
    """Correctly rounded float32 of an exact fraction (ties to even)."""
    c = f32(float(fr))
    best = None
    bits = f32_bits(c)
    for b in (bits - 1, bits, bits + 1):
        if not 0 <= b <= 0xFFFFFFFF:
            continue
        v = struct.unpack("<f", struct.pack("<I", b))[0]
        if not math.isfinite(v) or (v < 0) != (c < 0):
            continue
        d = abs(fractions.Fraction(v) - fr)
        if best is None or d < best[0] or (d == best[0] and (b & 1) == 0):
            best = (d, v)
    return best[1]


def leesel_real(text):
    """REAL*4 that SWAN 41.51 INREAL assigns for a numeric token text; BatchError if the value is not certain."""
    s = text.strip()
    if not s:
        raise BatchError("empty number token")
    i, sign1 = 0, 1
    if s[:1] in "+-":
        sign1 = -1 if s[0] == "-" else 1
        i = 1
    num1, int_digits = 0, 0
    while i < len(s) and s[i].isdigit():
        num1 = 10 * num1 + int(s[i])
        int_digits += 1
        i += 1
    frac = []
    is_real = False
    if i < len(s) and s[i] == ".":
        is_real = True
        i += 1
        while i < len(s) and s[i].isdigit():
            frac.append(int(s[i]))
            i += 1
    sign2, num2 = 1, 0
    if i < len(s) and s[i] in "DdEe^":
        is_real = True
        i += 1
        if i < len(s) and s[i] in "+-":
            sign2 = -1 if s[i] == "-" else 1
            i += 1
        if i >= len(s) or not s[i].isdigit():
            raise BatchError(f"malformed number {text!r}")
        while i < len(s) and s[i].isdigit():
            num2 = 10 * num2 + int(s[i])
            i += 1
    if i != len(s) or (int_digits == 0 and not frac):
        raise BatchError(f"malformed number {text!r}")
    if num1 > 2147483647 or num2 > 2147483647:
        raise BatchError(f"number {text!r} overflows SWAN's INTEGER parser")
    if not is_real:
        return f32(float(sign1 * num1))
    vals = []
    for pw in (_powidf2, _pow_invert_first, lambda x, m: x ** m):
        rmant = 0.0
        for k, d in enumerate(frac):
            rmant = rmant + float(d) * pw(10.0, -(k + 1))
        try:
            el = float(sign1) * (float(num1) + rmant) * pw(10.0, sign2 * num2)
            vals.append(f32(el))
        except (OverflowError, ZeroDivisionError):
            raise BatchError(f"number {text!r} is out of REAL*4 range") from None
    exact = _f32_nearest(fractions.Fraction(s.replace("D", "E").replace("d", "e").replace("^", "e")))
    if len({f32_bits(v) for v in vals + [exact]}) != 1:
        raise BatchError(f"number {text!r} sits on a REAL*4 rounding boundary of SWAN's parser; not served")
    return vals[0]


_PI = f32(4.0 * f32(math.atan(1.0)))      # swanmain.ftn:1272 PI = 4.*ATAN(1.)
_PI2 = f32(2.0 * _PI)                     # swanmain.ftn:1273


def _nint(x):
    return int(math.floor(abs(x) + 0.5)) * (1 if x >= 0 else -1)


def swan_wdic(dir_deg, bnaut, dnorth):
    """WDIC (rad, REAL*4) of `WIND vel dir`: swanpre1.ftn:2794-2798 (DEGCNV swanser.ftn:4745-4756) + swanmain.ftn:3972-3973."""
    d = f32(f32(180.0 + dnorth) - dir_deg) if bnaut else dir_deg
    if d >= 360.0:
        d = f32(math.fmod(d, 360.0))
    elif d < 0.0:
        d = f32(f32(math.fmod(d, 360.0)) + 360.0)
    altmp = f32(d / 360.0)
    wdip = f32(_PI2 * f32(altmp - _nint(altmp)))
    altmp = f32(wdip / _PI2)
    return f32(_PI2 * f32(altmp - _nint(altmp)))


def case_forcing(info):
    """(wlev, u10, wdic, dnorth) REAL*4 of one analysed deck (SWAN defaults WLEV 0, U10 0, WDIP 0, DNORTH 90).  WDIC
    uses the NAUT/CART + NOR in force AT the WIND statement (swanpre1.ftn:2794 converts it there); DNORTH is final."""
    wlev = leesel_real(info["level"]) if info["level"] else 0.0
    dnorth = leesel_real(info["nor"]) if info["nor"] else f32(90.0)
    u10, wdic = 0.0, swan_wdic(0.0, info["bnaut"], dnorth)
    if info["wind"]:
        u10 = leesel_real(info["wind"][0])
        w_nor = leesel_real(info["wind_nor"]) if info.get("wind_nor") else f32(90.0)
        wdic = swan_wdic(leesel_real(info["wind"][1]), bool(info.get("wind_bnaut")), w_nor)
    return wlev, u10, wdic, dnorth


# ======================================================================================= capsule scalars
_CAP_HDR, _CAP_END, _CAP_REC = b"SWGCAPS1", b"SWGCEND1", 0x43455253
_CAP_SIZE = {1: 4, 2: 4, 3: 8, 4: 4, 5: 1, 6: 8}


def read_capsule_scalars(path, names):
    """{name: (dtype, payload)} of the requested entries of a SWGCAPS1 capsule (src/capsule/capsule.cpp layout; full
    record CRC and trailer validation as tools/diff_stage21_state.py read_capsule)."""
    with open(path, "rb") as f:
        data = f.read()
    size = len(data)
    if size < 16 or data[:8] != _CAP_HDR or struct.unpack_from("<II", data, 8) != (1, 0x01020304):
        raise BatchError(f"{path}: not a version-1 capsule", "serve")
    off, out, crcs, nrec = 16, {}, bytearray(), 0
    while True:
        if size - off >= 16 and data[off:off + 8] == _CAP_END:
            break
        if size - off < 120:
            raise BatchError(f"{path}: truncated capsule", "serve")
        rec0 = off
        magic, _kl, dtype, rank = struct.unpack_from("<IIII", data, off)
        count, nbytes, flags, name_len, unit_len, reserved, _s = struct.unpack_from("<QQIIIIq", data, off + 80)
        if magic != _CAP_REC or dtype not in _CAP_SIZE or rank < 0 or rank > 4 or flags > 1 or reserved:
            raise BatchError(f"{path}: bad capsule record at byte {off}", "serve")
        off += 120
        name = data[off:off + name_len].decode("ascii")
        nm = name_len + unit_len
        off += nm + (8 - nm % 8) % 8
        if count * _CAP_SIZE[dtype] != nbytes or nbytes > size - off:
            raise BatchError(f"{path}: bad capsule entry {name!r}", "serve")
        payload = data[off:off + nbytes]
        off += nbytes + (8 - nbytes % 8) % 8
        crc, zero = struct.unpack_from("<II", data, off)
        if zero or zlib.crc32(data[rec0:off]) & 0xFFFFFFFF != crc:
            raise BatchError(f"{path}: capsule CRC mismatch in {name!r}", "serve")
        off += 8
        nrec += 1
        crcs += struct.pack("<I", crc)
        if name in names:
            if name in out:
                raise BatchError(f"{path}: duplicate capsule entry {name!r}", "serve")
            out[name] = (dtype, payload)
    n2, cid = struct.unpack_from("<II", data, off + 8)
    if n2 != nrec or zlib.crc32(bytes(crcs)) & 0xFFFFFFFF != cid or off + 16 != size:
        raise BatchError(f"{path}: capsule trailer mismatch", "serve")
    return out


def _cap_f32(cap, name):
    dt, p = cap[name]
    if dt != 2 or len(p) != 4:
        raise BatchError(f"capsule entry {name} is not a REAL*4 scalar", "serve")
    return struct.unpack("<f", p)[0]


def _cap_int(cap, name):
    dt, p = cap[name]
    if dt not in (1, 4) or len(p) != 4:
        raise BatchError(f"capsule entry {name} is not an INTEGER/LOGICAL scalar", "serve")
    return struct.unpack("<i", p)[0]


# =============================================================================================== planning
def input_digest(case):
    """SHA-256 binding a case's materialized inputs: deck text + every copied / external input file."""
    parts = [f"deck={sha256_bytes(case['deck_text'].encode('utf-8'))}"]
    for nm in case["inputs"]:
        parts.append(f"in:{nm}={sha256_file(os.path.join(case['src_dir'], nm))}")
    for p in case["external_inputs"]:
        parts.append(f"ext:{p}={sha256_file(p)}")
    return sha256_bytes("\n".join(parts).encode("utf-8"))


def build_plan(cases, mode, serve_available):
    """Resolve inputs, analyse decks and assign roles.  Returns (plan dict, error or None).  In --mode serve any case
    outside the contract is a plan error (never a silent downgrade)."""
    for c in cases:
        resolve_inputs(c)
        c["input_digest"] = input_digest(c)
        c["group"], c["role"], c["plan_reason"] = None, "cli", None
    groups = []
    if mode in ("auto", "serve"):
        by_sig = {}
        for c in cases:
            info = c["analysis"]
            why = info["serve_why"]
            if why is None:
                try:
                    c["forcing"] = case_forcing(info)
                except BatchError as e:
                    why = str(e)
            if why is not None:
                c["plan_reason"] = why
                continue
            by_sig.setdefault(info["signature"], []).append(c)
        gi = 0
        for sig, members in by_sig.items():
            if mode == "auto" and len(members) < 2:
                members[0]["plan_reason"] = "single-case group (nothing to batch)"
                continue
            gi += 1
            gname = f"g{gi:03d}"
            for k, c in enumerate(members):
                c["group"], c["role"] = gname, ("anchor" if k == 0 else "served")
            info = members[0]["analysis"]
            groups.append({"group": gname, "signature": sig, "anchor": members[0]["id"],
                           "members": [c["id"] for c in members], "block_file": info["block"]["file"],
                           "qty": info["block"]["qty"]})
        if groups and not serve_available:
            for g in groups:
                for c in cases:
                    if c["group"] == g["group"]:
                        c["group"], c["role"], c["plan_reason"] = None, "cli", "swg-serve binary not available"
            if mode == "serve":
                return None, "--mode serve: swg-serve executable not found (give --swg-serve)"
            groups = []
    if mode == "serve":
        bad = [c for c in cases if c["role"] == "cli"]
        if bad:
            return None, ("--mode serve: case(s) outside the swg-serve batch contract: " +
                          "; ".join(f"{c['id']}: {c['plan_reason']}" for c in bad[:10]))
    plan = {"format": "swg-batch-plan/1", "mode": mode, "groups": groups,
            "cases": [{"id": c["id"], "source": c["source"], "role": c["role"], "group": c["group"],
                       "input_digest": c["input_digest"], "inputs": c["inputs"],
                       "external_inputs": c["external_inputs"], "outputs": c["analysis"]["outputs"],
                       "serve_why": c["analysis"]["serve_why"], "plan_reason": c["plan_reason"],
                       "vars": c["vars"]} for c in cases]}
    return plan, None


# ============================================================================================ case dirs
def case_dir(out_real, cid):
    return os.path.join(out_real, cid)


def prepare_case_dir(out_real, case):
    """Fresh `<out>/<id>/` with INPUT + copied inputs.  An existing directory is replaced only when it carries our
    marker for this very id (never a foreign directory)."""
    d = case_dir(out_real, case["id"])
    if os.path.lexists(d):
        mk = os.path.join(d, MARKER)
        ours = os.path.isdir(d) and not os.path.islink(d) and os.path.isfile(mk)
        if ours:
            with open(mk, "r", encoding="utf-8", errors="replace") as f:
                ours = f.read().strip() == case["id"]
        if not ours:
            raise BatchError(f"{d} exists and is not a swg-batch case directory of {case['id']}; refusing to replace it")
        shutil.rmtree(d)
    os.makedirs(d)
    with open(os.path.join(d, MARKER), "w", encoding="utf-8") as f:
        f.write(case["id"] + "\n")
    with open(os.path.join(d, "INPUT"), "w", encoding="utf-8", newline="") as f:
        f.write(case["deck_text"])
    for nm in case["inputs"]:
        dst = os.path.join(d, nm)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copyfile(os.path.join(case["src_dir"], nm), dst)
    return d


def resume_ok(out_real, case, key, binding=None):
    """The passed receipt of the same inputs, binaries, effective SWG_BACKEND / SWG_FALLBACK and requested mode whose
    every output still hashes as recorded (None otherwise).  `binding` = {receipt field: required value}."""
    p = os.path.join(case_dir(out_real, case["id"]), RECEIPT)
    try:
        r = read_json_strict(p)
    except (OSError, ValueError):
        return None
    if type(r) is not dict or r.get("format") != CASE_RECEIPT_FORMAT or r.get("status") != "passed":
        return None
    if r.get("id") != case["id"] or r.get("resume_key") != key or r.get("input_digest") != case["input_digest"]:
        return None
    for k, v in (binding or {}).items():
        if k not in r or r[k] != v or type(r[k]) is not type(v):
            return None
    if not mode_compatible(binding.get("mode_requested") if binding else None, r):
        return None
    outs = r.get("outputs_sha256")
    if type(outs) is not dict or not outs:
        return None
    d = case_dir(out_real, case["id"])
    for nm, h in outs.items():
        if type(nm) is not str or not safe_relative_name(nm) or type(h) is not str:
            return None
        fp = os.path.join(d, nm)
        if not os.path.isfile(fp) or os.path.islink(fp) or sha256_file(fp) != h:
            return None
    return r


def mode_compatible(mode_requested, r):
    """May a receipt produced as r['mode_used'] / r['role'] stand in for a case of this --mode?  cli: only cli runs that
    were not serve anchors' fallbacks of another mode; serve: only served hours or GPU-admitted serve anchors; auto:
    any passed cli / serve result."""
    used, role = r.get("mode_used"), r.get("role")
    if mode_requested == "cli":
        return used == "cli"
    if mode_requested == "serve":
        return used == "serve" or (used == "cli" and role == "anchor" and r.get("gpu_admitted") is True)
    return used in ("cli", "serve")


def new_result(case):
    return {"id": case["id"], "status": "failed", "resumed": False, "mode_used": None, "role": case["role"],
            "group": case["group"], "gpu_admitted": None, "slice": None, "backend": None,
            "fallback_reason": case.get("plan_reason"), "advance_status": None, "wall_s": None,
            "outputs_sha256": {}, "error_kind": None, "error": None, "workdir": None, "serve": None}


# ============================================================================================== executor
class Batch:
    def __init__(self, cases, plan, args, out_real, swangpu, swg_serve):
        self.cases = cases
        self.by_id = {c["id"]: c for c in cases}
        self.plan = plan
        self.args = args
        self.out = out_real
        self.swangpu = swangpu
        self.swangpu_sha = sha256_file(swangpu)
        self.swg_serve = swg_serve
        self.serve_sha = sha256_file(swg_serve) if swg_serve else None
        self.results = {c["id"]: None for c in cases}
        self.backend_eff, self.fallback_eff = effective_backend_fallback(args.backend, args.fallback)
        self.lock = threading.RLock()  # re-entrant: the Ctrl-C summary write may run on a thread that holds it
        self.stop = threading.Event()
        self.summary_path = args.summary or os.path.join(out_real, "batch_summary.json")
        self.t0 = time.monotonic()
        self.started = utc_now()
        self.group_reports = []

    # ---------------------------------------------------------------- bookkeeping
    def resume_binding(self):
        """Everything a reused result depends on besides its inputs: binaries, the EFFECTIVE SWG_BACKEND /
        SWG_FALLBACK (option or inherited environment) and the requested --mode."""
        return {"swangpu_sha256": self.swangpu_sha, "swg_serve_sha256": self.serve_sha,
                "backend_effective": self.backend_eff, "fallback_effective": self.fallback_eff,
                "mode_requested": self.args.mode}

    def resume_key(self):
        b = self.resume_binding()
        return sha256_bytes("|".join(f"{k}={b[k]}" for k in sorted(b)).encode())

    def record(self, case, res, write_receipt=True):
        if write_receipt and res["status"] in ("passed", "failed") and not res["resumed"]:
            d = case_dir(self.out, case["id"])
            if os.path.isdir(d):
                rec = dict(res)
                rec.update(self.resume_binding())
                rec.update({"format": CASE_RECEIPT_FORMAT, "tool_version": __version__,
                            "input_digest": case["input_digest"], "resume_key": self.resume_key(),
                            "finished_utc": utc_now()})
                atomic_write_json(os.path.join(d, RECEIPT), rec)
        with self.lock:
            self.results[case["id"]] = res
            if res["status"] == "failed" and self.args.fail_fast:
                self.stop.set()
            self.write_summary(final=False)

    def write_summary(self, final):
        res = [self.results[c["id"]] or dict(new_result(c), status="pending") for c in self.cases]
        cnt = {k: sum(1 for r in res if r["status"] == k) for k in ("passed", "failed", "skipped", "pending")}
        doc = {"format": SUMMARY_FORMAT, "tool_version": __version__, "final": final, "started_utc": self.started,
               "updated_utc": utc_now(), "wall_s": round(time.monotonic() - self.t0, 6),
               "mode_requested": self.args.mode, "jobs": self.args.jobs, "backend": self.args.backend,
               "fallback": self.args.fallback, "backend_effective": self.backend_eff,
               "fallback_effective": self.fallback_eff, "out_dir": self.out,
               "swangpu": {"path": self.swangpu, "sha256": self.swangpu_sha},
               "swg_serve": ({"path": self.swg_serve, "sha256": self.serve_sha} if self.swg_serve else None),
               "total": len(res), "passed": cnt["passed"], "failed": cnt["failed"], "skipped": cnt["skipped"],
               "pending": cnt["pending"], "resumed": sum(1 for r in res if r["resumed"]),
               "groups": self.group_reports, "cases": res}
        atomic_write_json(self.summary_path, doc)
        return doc

    # ---------------------------------------------------------------- cli path
    def run_cli(self, case, extra_env=None, fallback_reason=None):
        res = new_result(case)
        res["fallback_reason"] = fallback_reason if fallback_reason is not None else case.get("plan_reason")
        res["mode_used"] = "cli"
        try:
            d = prepare_case_dir(self.out, case)
            res["workdir"] = d
            clear_stale(d)
            env = swangpu_env(self.backend_eff, self.fallback_eff, extra_env)
            rc, wall, timed_out = run_bounded([self.swangpu], d, env, self.args.timeout,
                                              os.path.join(d, "console.log"), os.path.join(d, "stderr.txt"))
            res["wall_s"] = round(wall, 6)
            code, kind, msg, disp = judge_run(d, rc, timed_out, os.path.join(d, "swg_run.jsonl"))
            res["dispatches"] = disp
            if disp:
                res["gpu_admitted"] = all(x["gpu_admitted"] is True for x in disp)
                res["slice"] = disp[-1]["slice"]
                res["backend"] = disp[-1]["backend"]
                res["advance_status"] = min(x["advance_status"] for x in disp)
                cpu = [x for x in disp if x["advance_status"] == 1]
                if cpu and res["fallback_reason"] is None:
                    res["fallback_reason"] = "swangpu gate: " + (cpu[0]["reason"] or "CPU path")
            res["outputs_sha256"] = output_hashes(d, case["analysis"]["outputs"])
            if code == EXIT_OK and not res["outputs_sha256"]:
                code, kind, msg = 1, "outputs", "SWAN wrote none of the deck's output files"
            res["status"] = "passed" if code == EXIT_OK else "failed"
            res["error_kind"], res["error"] = kind, msg
        except BatchError as e:
            res["error_kind"], res["error"] = e.kind, str(e)
        except OSError as e:
            res["error_kind"], res["error"] = "io", f"{type(e).__name__}: {e}"
        return res

    # ---------------------------------------------------------------- serve path
    def run_group(self, g):
        members = [self.by_id[i] for i in g["members"]]
        anchor, served = members[0], members[1:]
        rep = {"group": g["group"], "anchor": anchor["id"], "members": len(members), "served": 0,
               "status": "failed", "error": None, "load": None, "runs": []}
        self.group_reports.append(rep)
        prefix = os.path.join(case_dir(self.out, anchor["id"]), ".swg_capsule_base")
        res = self.run_cli(anchor, {"SWG_CAPSULE": prefix, "SWG_CAPSULE_MAX": "1"})
        res["mode_used"], res["role"] = "cli", "anchor"
        if res["status"] == "passed" and anchor["analysis"]["block"]["file"] not in res["outputs_sha256"]:
            res["status"], res["error_kind"] = "failed", "outputs"
            res["error"] = "anchor did not write the BLOCK file"
        cap = prefix + ".0001.swgc"
        self.record(anchor, res)
        why = None
        if res["status"] != "passed":
            why = f"serve anchor {anchor['id']} failed: {res['error']}"
        elif not os.path.isfile(cap):
            why = "anchor run wrote no capsule (deck not dispatched to the M1-POS slice?)"
        else:
            try:
                why = self.check_anchor(anchor, cap)
            except BatchError as e:
                why = str(e)
        if why is None:
            try:
                why = self.serve_hours(g, served, cap, rep)
            except BatchError as e:
                why = str(e)
        if not self.args.keep_capsules and os.path.isfile(cap):
            os.unlink(cap)
        rep["error"] = why
        rep["status"] = "passed" if why is None else "failed"
        todo = [c for c in served if self.results[c["id"]] is None]
        for c in todo:
            if self.stop.is_set():
                self.record(c, dict(new_result(c), status="skipped", error="fail-fast", error_kind="skipped"), False)
            elif self.args.mode == "serve":
                r = new_result(c)
                r["mode_used"], r["error_kind"], r["error"] = "serve", "serve", f"--mode serve refused: {why}"
                self.record(c, r)
            else:
                self.record(c, self.run_cli(c, fallback_reason=f"serve group {g['group']}: {why}"))

    def check_anchor(self, anchor, cap):
        """Bitwise self-check of the emulated forcing against the anchor's own capsule."""
        names = {"WLEV", "U10", "WDIC", "IWIND", "VARWI", "DNORTH", "BNAUT"}
        c = read_capsule_scalars(cap, names)
        missing = sorted(names - set(c))
        if missing:
            return f"capsule lacks {missing}"
        wlev, u10, wdic, dnorth = anchor["forcing"]
        if _cap_int(c, "VARWI") != 0:
            return "capsule has VARWI (gridded wind is not served)"
        checks = [("WLEV", wlev), ("DNORTH", dnorth)]
        self.iwind = _cap_int(c, "IWIND")
        if self.iwind != 0:
            checks += [("U10", u10), ("WDIC", wdic)]
        elif anchor["analysis"]["wind_present"]:
            return "deck has WIND but capsule IWIND == 0"
        if (_cap_int(c, "BNAUT") != 0) != bool(anchor["analysis"]["bnaut"]):
            return "capsule BNAUT differs from the deck analysis"
        for nm, v in checks:
            if f32_bits(_cap_f32(c, nm)) != f32_bits(v):
                return (f"emulated {nm} {v!r} (0x{f32_bits(v):08x}) != capsule {_cap_f32(c, nm)!r} "
                        f"(0x{f32_bits(_cap_f32(c, nm)):08x}); group not served")
        return None

    def serve_hours(self, g, served, cap, rep):
        if not served:
            return None
        if self.stop.is_set():
            return "fail-fast"
        cli = ServeClient(self.swg_serve, self.backend_eff or "auto", self.out,
                          os.path.join(self.out, f".serve_{g['group']}.stderr"), self.args.timeout)
        try:
            hello = cli.request({"op": "hello"}, 120)
            if hello.get("protocol") != SERVE_PROTOCOL:
                return f"swg-serve protocol {hello.get('protocol')!r} != {SERVE_PROTOCOL}"
            if type(hello.get("backend")) is not str or not hello["backend"]:
                return "swg-serve hello does not report its backend"
            cli.backend_reported = hello["backend"]  # the backend actually serving (never the requested "auto")
            wl = {f32_bits(c["forcing"][0]) for c in served} | {f32_bits(self.by_id[g["anchor"]]["forcing"][0])}
            hetero = len(wl) > 1
            load = {"op": "load_stage21", "name": g["group"], "capsule": cap, "heterogeneous_wlev": hetero,
                    "roi": {"qty": g["qty"]}}
            if hetero:
                load["max_tile"] = "auto"
            lr = cli.request(load, 1800)
            rep["load"] = {k: lr.get(k) for k in ("admission", "max_tile", "fast_rebind", "streams", "executor")
                           if k in lr}
            if self.fallback_eff == "none" and lr.get("admission") != "gpu-validated":
                # SWG_FALLBACK=none: an hour that is not GPU-validated must fail closed, never be served
                return (f"SWG_FALLBACK=none and swg-serve admission {lr.get('admission')!r} is not gpu-validated")
            chunk = max(1, min(self.args.serve_chunk, MAX_SERVE_HOURS))
            for k in range(0, len(served), chunk):
                if self.stop.is_set():
                    return "fail-fast"
                part = served[k:k + chunk]
                self.serve_chunk(g, part, lr, cli, rep)
            cli.request({"op": "unload_stage21", "name": g["group"]}, 300)
            rep["stats"] = cli.request({"op": "stats"}, 60)
            cli.request({"op": "shutdown"}, 120)
            cli.close(expect_exit=True)
            return None
        finally:
            cli.close(expect_exit=False)

    def serve_chunk(self, g, part, lr, cli, rep):
        hours, dirs = [], []
        for c in part:
            d = prepare_case_dir(self.out, c)
            dirs.append(d)
            wlev, u10, wdic, _dn = c["forcing"]
            spc = [os.path.join(d, nm) for nm in c["analysis"]["bnd_files"]]
            crcs = []
            for p in spc:
                with open(p, "rb") as f:
                    crcs.append(f"{zlib.crc32(f.read()) & 0xFFFFFFFF:08x}")
            h = {"label": c["id"], "wlev": wlev, "bnd": {"spc_paths": spc, "crc32s": crcs},
                 "output": os.path.join(d, c["analysis"]["block"]["file"])}
            if self.iwind != 0:
                h["wind"] = {"u10": u10, "wdic": wdic}
            hours.append(h)
        t0 = time.monotonic()
        try:
            rr = cli.request({"op": "run_stage21", "name": g["group"], "job": f"{g['group']}-{part[0]['id']}",
                              "hours": hours}, None if self.args.timeout is None else self.args.timeout * len(part))
        except BatchError as e:
            # members of this chunk stay unrecorded -> run_group falls back (auto) or refuses them (serve)
            rep["runs"].append({"hours": len(part), "ok": False, "error": str(e)})
            raise
        wall = time.monotonic() - t0
        hrs = rr.get("hours")
        if type(hrs) is not list or len(hrs) != len(part):
            raise BatchError("run_stage21 reply without one entry per hour", "serve")
        rep["runs"].append({"hours": len(part), "ok": True, "wall_s": round(wall, 6),
                            "tiles_executed": rr.get("tiles_executed"), "graph_rebuilds": rr.get("graph_rebuilds")})
        for c, d, h, hr in zip(part, dirs, hours, hrs):
            res = new_result(c)
            res.update({"mode_used": "serve", "workdir": d, "wall_s": round(wall / len(part), 6),
                        "gpu_admitted": lr.get("admission") == "gpu-validated", "slice": "stage21-serve",
                        "backend": cli.backend_reported, "fallback_reason": None})
            err = None
            g1 = hr.get("g1") if type(hr) is dict else None
            if type(hr) is not dict or hr.get("label") != c["id"]:
                err = "reply hour label mismatch"
            elif type(g1) is not dict or g1.get("terminal") is not False:
                err = "reply hour G1 terminal / missing"
            elif hr.get("output") != h["output"]:
                err = "reply hour output path mismatch"
            else:
                fp = h["output"]
                if not os.path.isfile(fp):
                    err = "served MAT file missing"
                else:
                    with open(fp, "rb") as f:
                        b = f.read()
                    if f"{zlib.crc32(b) & 0xFFFFFFFF:08x}" != hr.get("mat_crc32") or len(b) != hr.get("mat_bytes"):
                        err = "served MAT CRC-32 / size differs from the reply"
            res["serve"] = {"iterations": hr.get("iterations") if type(hr) is dict else None,
                            "accur": hr.get("accur") if type(hr) is dict else None,
                            "mat_crc32": hr.get("mat_crc32") if type(hr) is dict else None,
                            "tile_id": hr.get("tile_id") if type(hr) is dict else None}
            res["outputs_sha256"] = output_hashes(d, [c["analysis"]["block"]["file"]])
            res["status"] = "passed" if err is None else "failed"
            res["error_kind"], res["error"] = (None, None) if err is None else ("serve", err)
            self.record(c, res)
            rep["served"] += 1 if err is None else 0

    # ---------------------------------------------------------------- driver
    def execute(self):
        key = self.resume_key()
        binding = self.resume_binding()
        todo = []
        for c in self.cases:
            if self.args.resume:
                r = resume_ok(self.out, c, key, binding)
                if r is not None:
                    res = new_result(c)
                    for k in res:
                        if k in r and k not in ("resumed",):
                            res[k] = r[k]
                    res["resumed"] = True
                    self.record(c, res, write_receipt=False)
                    continue
            rp = os.path.join(case_dir(self.out, c["id"]), RECEIPT)
            if os.path.isfile(rp):
                os.unlink(rp)  # a stale receipt must never vouch for this run (E23 d)
            todo.append(c)
        pending = {c["id"] for c in todo}
        for g in self.plan["groups"]:
            if self.stop.is_set():
                break
            if g["anchor"] not in pending:
                # anchor resumed: the capsule is gone, so the group re-anchors on its first pending member
                rest = [i for i in g["members"] if i in pending]
                if not rest:
                    continue
                g = dict(g, anchor=rest[0], members=rest)
                for k, i in enumerate(rest):
                    self.by_id[i]["role"] = "anchor" if k == 0 else "served"
            else:
                g = dict(g, members=[i for i in g["members"] if i in pending])
            self.run_group(g)
        cli_cases = [c for c in todo if self.results[c["id"]] is None]
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, self.args.jobs)) as ex:
            futs = {}
            for c in cli_cases:
                futs[ex.submit(self._cli_job, c)] = c
            for fu in concurrent.futures.as_completed(futs):
                fu.result()
        return self.write_summary(final=True)

    def _cli_job(self, c):
        if self.stop.is_set():
            self.record(c, dict(new_result(c), status="skipped", error="fail-fast", error_kind="skipped"), False)
            return
        self.record(c, self.run_cli(c))


# ============================================================================================ serve client
class ServeClient:
    """One persistent swg-serve process speaking swg-serve/1 NDJSON on stdin / stdout."""

    def __init__(self, exe, backend, allow_root, stderr_path, timeout_s):
        self.exe, self.backend, self.timeout_s = exe, backend, timeout_s
        self.backend_reported = None
        self.next_id = 1
        self.err_f = open(stderr_path, "wb")
        self.proc = subprocess.Popen([exe, "--backend", backend, "--allow-root", allow_root], stdin=subprocess.PIPE,
                                     stdout=subprocess.PIPE, stderr=self.err_f, start_new_session=True)
        self.q = queue.Queue()
        self.reader = threading.Thread(target=self._read, daemon=True)
        self.reader.start()
        self.closed = False

    def _read(self):
        for line in self.proc.stdout:
            self.q.put(line)
        self.q.put(None)

    def request(self, obj, timeout_s):
        rid = self.next_id
        self.next_id += 1
        msg = dict(obj, id=rid)
        try:
            self.proc.stdin.write((dumps_json(msg).replace("\n", " ").strip() + "\n").encode("utf-8"))
            self.proc.stdin.flush()
        except (BrokenPipeError, OSError) as e:
            raise BatchError(f"swg-serve stdin closed ({e})", "serve") from None
        try:
            line = self.q.get(timeout=timeout_s)
        except queue.Empty:
            self.close(expect_exit=False)
            raise BatchError(f"swg-serve {obj.get('op')} timed out", "serve") from None
        if line is None:
            raise BatchError(f"swg-serve exited during {obj.get('op')}", "serve")
        try:
            rep = loads_strict(line)
        except ValueError as e:
            raise BatchError(f"swg-serve reply is not strict JSON: {e}", "serve") from None
        if type(rep) is not dict or rep.get("id") != rid:
            raise BatchError(f"swg-serve reply id mismatch for {obj.get('op')}", "serve")
        if rep.get("ok") is not True:
            raise BatchError(f"swg-serve refused {obj.get('op')}: {rep.get('error')}", "serve-refused")
        return rep

    def close(self, expect_exit):
        if self.closed:
            return
        self.closed = True
        try:
            if self.proc.stdin:
                self.proc.stdin.close()
        except OSError:
            pass
        try:
            self.proc.wait(timeout=60 if expect_exit else 5)
        except subprocess.TimeoutExpired:
            kill_group(self.proc)
        self.reader.join(timeout=10)  # EOF after the process exited: the reader thread ends, then its pipe closes
        try:
            if self.proc.stdout:
                self.proc.stdout.close()
        except OSError:
            pass
        self.err_f.close()


# ================================================================================================ compare
_MAT_TYPES = {1: ("b", 1), 2: ("B", 1), 3: ("h", 2), 4: ("H", 2), 5: ("i", 4), 6: ("I", 4), 7: ("f", 4), 9: ("d", 8),
              12: ("q", 8), 13: ("Q", 8)}


def _mat_elem(buf, off, en):
    if off + 8 > len(buf):
        raise BatchError("truncated MAT-5 element", "compare")
    dt, nb = struct.unpack_from(en + "II", buf, off)
    if dt >> 16:  # small data element
        nb, dt = dt >> 16, dt & 0xFFFF
        return dt, buf[off + 4:off + 4 + nb], off + 8
    end = off + 8 + nb
    if end > len(buf):
        raise BatchError("truncated MAT-5 element payload", "compare")
    return dt, buf[off + 8:end], end + (8 - nb % 8) % 8


def mat_variables(path):
    """{name: (dims, element type, raw bytes)} of the numeric variables of a MAT-5 file (bitwise comparison)."""
    with open(path, "rb") as f:
        data = f.read()
    if len(data) < 128 or data[126:128] not in (b"IM", b"MI"):
        raise BatchError(f"{path}: not a MAT-5 file", "compare")
    en = "<" if data[126:128] == b"IM" else ">"
    out, off = {}, 128
    while off < len(data):
        dt, pl, off = _mat_elem(data, off, en)
        if dt == 15:
            dt, pl, _ = _mat_elem(zlib.decompress(pl), 0, en)
        if dt != 14:
            continue
        p = 0
        _t, _flags, p = _mat_elem(pl, p, en)
        _t, dims_b, p = _mat_elem(pl, p, en)
        _t, name_b, p = _mat_elem(pl, p, en)
        rt, real_b, p = _mat_elem(pl, p, en)
        name = name_b.decode("latin-1").rstrip("\x00")
        if name in out:
            raise BatchError(f"{path}: duplicate MAT variable {name!r}", "compare")
        out[name] = (dims_b, rt, real_b)
    return out


def compare_trees(ref, test, names=None, allow_ref_extra_vars=False, allow_ref_extra_files=False):
    """Bitwise comparison of SWAN output files in two directories.  MAT-5 files are compared variable by variable
    (raw IEEE-754 words; -0.0 / +0.0 and NaN payloads differ); every other file byte for byte.  Without `names` the
    *.mat file SETS must be equal (a *.mat file only in TEST always fails; one only in REF fails unless
    allow_ref_extra_files)."""
    rep = {"ref": os.path.abspath(ref), "test": os.path.abspath(test), "files": [], "files_compared": 0,
           "words_compared": 0, "bit_diffs": 0, "files_only_ref": [], "files_only_test": [], "verdict": "FAIL"}
    ok = True
    if names is None:
        def mats(d):
            return {nm for nm in os.listdir(d) if os.path.isfile(os.path.join(d, nm)) and nm.lower().endswith(".mat")}
        mr, mt = mats(ref), mats(test)
        rep["files_only_ref"], rep["files_only_test"] = sorted(mr - mt), sorted(mt - mr)
        if rep["files_only_test"] or (rep["files_only_ref"] and not allow_ref_extra_files):
            ok = False
        names = sorted(mr & mt)
    ok = ok and bool(names)
    for nm in names:
        a, b = os.path.join(ref, nm), os.path.join(test, nm)
        fr = {"file": nm, "byte_identical": None, "vars": [], "diffs": 0, "error": None}
        rep["files"].append(fr)
        if not (os.path.isfile(a) and os.path.isfile(b)):
            fr["error"] = "missing in ref or test"
            ok = False
            continue
        with open(a, "rb") as f1, open(b, "rb") as f2:
            ba, bb = f1.read(), f2.read()
        fr["byte_identical"] = ba == bb
        rep["files_compared"] += 1
        if nm.lower().endswith(".mat"):
            try:
                va, vb = mat_variables(a), mat_variables(b)
            except (BatchError, zlib.error, struct.error) as e:
                fr["error"] = str(e)
                ok = False
                continue
            only_t = sorted(set(vb) - set(va))
            only_r = sorted(set(va) - set(vb))
            fr["vars_only_test"], fr["vars_only_ref"] = only_t, only_r
            if only_t or (only_r and not allow_ref_extra_vars) or not (set(va) & set(vb)):
                ok = False
            for v in sorted(set(va) & set(vb)):
                (da, ta, ra), (db, tb, rb) = va[v], vb[v]
                if da != db or ta != tb or len(ra) != len(rb):
                    fr["vars"].append({"var": v, "diffs": None, "error": "shape / type differs"})
                    ok = False
                    continue
                w = _MAT_TYPES.get(ta, ("B", 1))[1]
                n = len(ra) // w
                diffs = sum(1 for k in range(n) if ra[k * w:(k + 1) * w] != rb[k * w:(k + 1) * w]) if ra != rb else 0
                fr["vars"].append({"var": v, "words": n, "diffs": diffs})
                fr["diffs"] += diffs
                rep["words_compared"] += n
        else:
            fr["diffs"] = 0 if fr["byte_identical"] else 1
        rep["bit_diffs"] += fr["diffs"]
        if fr["diffs"]:
            ok = False
    rep["verdict"] = "PASS" if ok and rep["bit_diffs"] == 0 and rep["files_compared"] > 0 else "FAIL"
    return rep


__all__ = ["Batch", "ServeClient", "build_plan", "compare_trees", "leesel_real", "swan_wdic", "case_forcing",
           "read_capsule_scalars", "prepare_case_dir", "resume_ok", "mat_variables", "f32", "f32_bits"]
