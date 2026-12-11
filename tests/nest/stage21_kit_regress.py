#!/usr/bin/env python3
"""lane stage21-h115-fix (D-S21-H115): Stage-21 swg-serve run_stage21 regression over a reproducer kit vs CPU SWAN 41.51.

Kit layout (any directory): capsule/base.0001.swgc (unmasked base capsule), export/decks/<h>/case.json (one hour:
"basin" + "transport_payload" = the run_stage21 hour object; its absolute paths carry the prefix of the machine that
exported the kit), cpu_swan/<h>/child.mat (serial SWAN 41.51 child output of the same hour deck).
Drives `swg-serve[_val] --backend cpu|cuda` and compares every child MAT (7 fields Hsig, Tm01, Dir, Dspr, Qb, Depth,
RTpeak) bit-for-bit with cpu_swan/<h>/child.mat.

usage: stage21_kit_regress.py --serve BIN --kit DIR --out DIR [--backend cpu|cuda] [--capsule PATH]
                              [--hours h027,h115,...] [--group-size N] [--streams N] [--no-mask]
                              [--wind-format inpgrid|grid] [--kit-prefix STR] [--wind-file PATH]
                              [--expect-refusal | --expect-fail]
--kit-prefix: absolute prefix baked into the case.json paths (default: auto-detected from transport_payload.wind.path,
              the part before "/export/decks/"); it is replaced by --kit.
--expect-refusal: PASS only when load_stage21 reports wind_inpgrid=false and every run_stage21 request is refused
              (ok false, failure.code "refused", outputs_written 0) without writing any output (fail-closed proof).
--expect-fail: PASS only when every run_stage21 request fails (ok false, outputs_written 0, no output written).
--wind-file:  send this file (bytes and crc32 recomputed) as every hour's binary wind payload (negative probes).
Environment passes through (SWG_SERVE_FAST_REBIND, SWG_STAGE21_DUMP_DIR, SWG_STAGE21_DUMP_LABEL, ...).
Exit 0 only when every requested hour is solved and has 0 bit diffs in all 7 fields (or, with --expect-refusal, when
every request is refused cleanly).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import subprocess
import sys
import time
import zlib
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "lib"))
import swg_evidence as ev  # noqa: E402

FIELDS = ("Hsig", "Tm01", "Dir", "Dspr", "Qb", "Depth", "RTpeak")
ALL_HOURS = ("h027", "h042", "h064", "h112", "h113", "h114", "h115", "h116", "h117", "h118", "h119")


def load_mat5(path: Path) -> dict:
    """Uncompressed little-endian MAT-5 mxSINGLE 2-D matrices -> {name: (nrow, ncol, raw)}."""
    b = path.read_bytes()
    if len(b) < 128 or b[126:128] != b"IM":
        raise ValueError(f"{path}: not little-endian MAT-5")
    out, o = {}, 128
    while o < len(b):
        t, n = struct.unpack_from("<II", b, o)
        if t != 14:
            raise ValueError(f"{path}: element type {t} != miMATRIX")
        end, p, subs = o + 8 + n, o + 8, []
        while p < end:
            tt = struct.unpack_from("<I", b, p)[0]
            if tt >> 16:
                subs.append((tt & 0xFFFF, p + 4, tt >> 16))
                p += 8
            else:
                ln = struct.unpack_from("<I", b, p + 4)[0]
                subs.append((tt, p + 8, ln))
                p += 8 + ((ln + 7) // 8) * 8
        nrow, ncol = struct.unpack_from("<ii", b, subs[1][1])
        name = b[subs[2][1]:subs[2][1] + subs[2][2]].decode("ascii")
        raw = b[subs[3][1]:subs[3][1] + subs[3][2]]
        if len(raw) != nrow * ncol * 4:
            raise ValueError(f"{path}: {name} byte size mismatch")
        out[name] = (nrow, ncol, raw)
        o += 8 + ((n + 7) // 8) * 8
    return out


def compare(ours: Path, ref: Path) -> dict:
    a, b = load_mat5(ours), load_mat5(ref)
    res = {}
    for nm in FIELDS:
        if nm not in a or nm not in b or a[nm][:2] != b[nm][:2]:
            res[nm] = -1
            continue
        n = a[nm][0] * a[nm][1]
        if a[nm][2] == b[nm][2]:
            res[nm] = 0
        else:
            ua, ub = struct.unpack(f"<{n}I", a[nm][2]), struct.unpack(f"<{n}I", b[nm][2])
            res[nm] = sum(1 for x, y in zip(ua, ub) if x != y)
    return res


def detect_prefix(tp: dict) -> str:
    wpath = tp.get("wind", {}).get("path", "")
    if "/export/decks/" not in wpath:
        raise ValueError("cannot auto-detect the kit prefix from transport_payload.wind.path; pass --kit-prefix")
    return wpath.split("/export/decks/")[0]


def relocate(obj, prefix: str, kit: str):
    if isinstance(obj, str):
        return kit + obj[len(prefix):] if obj == prefix or obj.startswith(prefix + "/") else obj
    if isinstance(obj, list):
        return [relocate(x, prefix, kit) for x in obj]
    if isinstance(obj, dict):
        return {k: relocate(v, prefix, kit) for k, v in obj.items()}
    return obj


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--serve", required=True)
    ap.add_argument("--kit", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--backend", default="cpu", choices=("cpu", "cuda"))
    ap.add_argument("--capsule", default=None, help="default <kit>/capsule/base.0001.swgc (production unmasked base)")
    ap.add_argument("--hours", default=",".join(ALL_HOURS))
    ap.add_argument("--group-size", type=int, default=8, help="hours per run_stage21 request")
    ap.add_argument("--streams", type=int, default=2)
    ap.add_argument("--no-mask", action="store_true", help="drop the per-hour wet_mask (unmasked base KGRPNT)")
    ap.add_argument("--wind-format", default="inpgrid", choices=("inpgrid", "grid"),
                    help="format sent for the kit's raw INPGRID wind.grid.f32 (default inpgrid = SWAN SWRBC path; "
                         "grid = pre-fix contract, post-SVALQI values expected)")
    ap.add_argument("--kit-prefix", default=None, help="absolute path prefix in case.json (default: auto-detect)")
    ap.add_argument("--expect-refusal", action="store_true",
                    help="PASS only if inpgrid is refused fail-closed (wind_inpgrid=false, outputs_written 0)")
    ap.add_argument("--expect-fail", action="store_true",
                    help="PASS only if every run_stage21 request fails cleanly (outputs_written 0)")
    ap.add_argument("--wind-file", default=None, help="override every hour's binary wind payload file")
    a = ap.parse_args()
    if a.expect_refusal and a.expect_fail:
        ap.error("--expect-refusal and --expect-fail are exclusive")
    negative = a.expect_refusal or a.expect_fail
    kit = str(Path(a.kit).resolve())
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    capsule = a.capsule or f"{kit}/capsule/base.0001.swgc"
    hours = [h for h in a.hours.split(",") if h]
    env = {k: v for k, v in os.environ.items() if not k.startswith("LD_")}
    env.setdefault("SWG_FALLBACK", "none")
    env.setdefault("SWG_ADMIT", "implemented")
    if a.backend == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = ""
    roots = sorted({kit, str(out), str(Path(capsule).resolve().parent)} |
                   ({env["SWG_STAGE21_DUMP_DIR"]} if env.get("SWG_STAGE21_DUMP_DIR") else set()) |
                   ({str(Path(a.wind_file).resolve().parent)} if a.wind_file else set()))
    cmd = [a.serve, "--backend", a.backend]
    for r in roots:
        cmd += ["--allow-root", r]
    log = (out / "serve.stderr.log").open("wb")
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, env=env)
    transcript, seq = [], 0

    def call(op, **fields):
        nonlocal seq
        seq += 1
        req = {"id": seq, "op": op, **fields}
        proc.stdin.write((json.dumps(req, separators=(",", ":")) + "\n").encode())
        proc.stdin.flush()
        t0 = time.monotonic()
        line = proc.stdout.readline()
        resp = ev.loads_strict(line.decode()) if line else {"ok": False, "error": "serve closed stdout"}
        transcript.append({"request": req, "response": resp, "wall_s": round(time.monotonic() - t0, 3)})
        print(op, "ok" if resp.get("ok") else resp.get("error"), round(time.monotonic() - t0, 2), "s", flush=True)
        return resp

    cases = {h: ev.load_strict(str(Path(kit) / "export/decks" / h / "case.json")) for h in hours}
    name = str(cases[hours[0]].get("basin", "kit")) if hours else "kit"
    rows, refusals, ok_all, load = [], [], True, {}
    try:
        load = call("load_stage21", name=name, capsule=capsule, streams=a.streams, max_tile=1,
                    executor="levels", mapping="warp" if a.backend == "cuda" else "cta", nautical=True)
        if not load.get("ok"):
            ok_all = False
        else:
            for gi in range(0, len(hours), a.group_size):
                group = hours[gi:gi + a.group_size]
                req_hours = []
                for h in group:
                    tp0 = cases[h]["transport_payload"]
                    tp = relocate(tp0, a.kit_prefix or detect_prefix(tp0), kit)
                    if a.no_mask:
                        tp.pop("wet_mask", None)
                    if tp.get("wind", {}).get("format") in ("grid", "inpgrid"):
                        tp["wind"]["format"] = a.wind_format
                    if a.wind_file:
                        wb = Path(a.wind_file).read_bytes()
                        tp["wind"].update(path=str(Path(a.wind_file).resolve()), bytes=len(wb),
                                          crc32=f"{zlib.crc32(wb) & 0xFFFFFFFF:08x}")
                    req_hours.append({**tp, "label": h, "output": str(out / f"{h}.mat")})
                resp = call("run_stage21", name=name, group_by_wlev=True, hours=req_hours)
                if negative:
                    fail = resp.get("failure") or {}
                    clean = (resp.get("ok") is False and type(resp.get("outputs_written")) is int and
                             resp["outputs_written"] == 0 and
                             (fail.get("code") == "refused" or not a.expect_refusal) and
                             not any(Path(x["output"]).exists() for x in req_hours))
                    refusals.append({"hours": group, "clean_refusal": clean, "error": resp.get("error"),
                                     "failure": fail, "outputs_written": resp.get("outputs_written")})
                    ok_all &= clean
                    continue
                if not resp.get("ok"):
                    ok_all = False
                    break
                for row in resp.get("hours", []):
                    h = row["label"]
                    mat = Path(row["output"])
                    diffs = compare(mat, Path(kit) / "cpu_swan" / h / "child.mat")
                    total = sum(abs(v) for v in diffs.values())
                    ok_all &= total == 0
                    rows.append({"label": h, "iterations": row.get("iterations"), "accur": row.get("accur"),
                                 "active_nodes": row.get("active_nodes"), "bnd_written": row.get("bnd_written"),
                                 "mat_sha256": hashlib.sha256(mat.read_bytes()).hexdigest(),
                                 "bitdiff_vs_cpu_swan": diffs, "equal": total == 0})
                    print(h, row.get("iterations"), row.get("accur"), "EQUAL" if total == 0 else diffs, flush=True)
            call("unload_stage21", name=name)
        call("shutdown")
    except BrokenPipeError:
        ok_all = False
    finally:
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
        (out / "transcript.json").write_text(json.dumps(transcript, indent=1) + "\n")
    serve_rc = proc.returncode
    ok_all &= serve_rc == 0
    if negative:
        ok_all &= load.get("ok") is True and len(refusals) > 0 and not rows
        if a.expect_refusal:
            ok_all &= load.get("wind_inpgrid") is False
    else:
        ok_all &= len(rows) == len(hours)
    summary = {"serve": a.serve, "serve_sha256": hashlib.sha256(Path(a.serve).read_bytes()).hexdigest(),
               "backend": a.backend, "capsule": capsule,
               "capsule_sha256": hashlib.sha256(Path(capsule).read_bytes()).hexdigest(),
               "masked": not a.no_mask, "wind_format": a.wind_format,
               "load": {k: load.get(k) for k in ("ok", "error", "cgrid_node_exact", "wind_inpgrid", "wind_inpgrid_mxg",
                                                 "wind_inpgrid_myg", "base_kgrpnt_nodes")},
               "serve_rc": serve_rc, "expect_refusal": a.expect_refusal, "expect_fail": a.expect_fail, "wind_file": a.wind_file,
               "refusals": refusals,
               "fast_rebind_env": env.get("SWG_SERVE_FAST_REBIND"), "hours": rows, "pass": ok_all}
    (out / "result.json").write_text(json.dumps(summary, indent=1) + "\n")
    for p in out.glob("h*.mat"):
        p.unlink()
    print("PASS" if ok_all else "FAIL", flush=True)
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
