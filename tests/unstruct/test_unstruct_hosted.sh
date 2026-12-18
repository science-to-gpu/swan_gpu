#!/usr/bin/env bash
# Live hosted end-to-end verification for lane stage2-host-abi-wire (M-S2W2):
#   Part A: OPTG=5 live hosted parity (val/host/swangpu, SWG_ADMIT=implemented SWG_FALLBACK=none, CPU & CUDA)
#           on 3/3 pinned decks (m4_unstruct_prop, m4_unstruct_coastal, m4_unstruct_fullphys) -> 0 bit diffs vs bbd80445
#           (MAT + TAB + SPC + hotfile + PRINT) and accurate swg_run.jsonl witness (snapshot_elided=true, counters.uncovered=0).
#   Part B: Post-v2.4.0 release admission on in-scope OPTG=5 (host/swangpu, SWG_ADMIT unset & SWG_ADMIT=implemented ignored -> admitted gpu-validated, 0 bit diffs vs bbd80445).
#   Part C: Fail-closed anti-GSE WAVAGE>0 (PROP GSE 3600 SEC) refused even under val/host/swangpu SWG_ADMIT=implemented
#           and falls back cleanly to CPU (0 bit diffs vs serial).
#   Part D: Complete Stage-2 host capsule exports & release refusal across SP-C/D/F/G/H decks (including Surfbeat SWGSRFB
#           seam 3-dispatch witness and XNL xnl4v5.cfg SEARCH=1 metadata capture) + Stage-1 promoted release positive control.
#
# Usage:
#   tests/unstruct/test_unstruct_hosted.sh --build-cpu <dir> [--build-cuda <dir>] --serial <swan.exe> --work <dir> [--json <out.json>] [--gpu-lock]
set -euo pipefail
export LC_ALL=C PYTHONDONTWRITEBYTECODE=1

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
exec python3 -I -B - "$ROOT" "$@" <<'PYEOF'
import argparse
import os
import shutil
import struct
import subprocess
import sys
import zlib

ROOT = sys.argv[1]
sys.path.insert(0, ROOT)
from tests.lib import swg_evidence as ev  # noqa: E402

ORACLE_SHA = "bbd80445984023a905c26d6f2c684ad087bd3afe2ff33cab4f0aeef397c7302f"
BASE_SKIP = {
    "run.json", "console.log", "swaninit", "norm_end", "Errfile",
    "INPUT", "swg_run.jsonl", "stderr.txt", "stdout.txt",
}

SWG_I32, SWG_F32, SWG_F64, SWG_LOGICAL, SWG_CHAR, SWG_I64 = 1, 2, 3, 4, 5, 6


def pad8(n):
    return (8 - (n % 8)) % 8


def parse_capsule(path):
    """Parse swg-capsule/1 binary file with full record CRC32 verification."""
    raw = open(path, "rb").read()
    if len(raw) < 32 or raw[:8] != b"SWGCAPS1":
        raise ev.EvidenceError(f"{path}: bad capsule magic")
    ver, bo = struct.unpack_from("<II", raw, 8)
    if ver != 1 or bo != 0x01020304:
        raise ev.EvidenceError(f"{path}: unsupported capsule header ver={ver} bo={bo:#x}")
    off = 16
    entries = {}
    crcs = []
    while True:
        if len(raw) - off >= 16 and raw[off:off + 8] == b"SWGCEND1":
            nrec, cid = struct.unpack_from("<II", raw, off + 8)
            want_cid = zlib.crc32(b"".join(struct.pack("<I", c) for c in crcs)) & 0xFFFFFFFF
            if nrec != len(crcs) or cid != want_cid:
                raise ev.EvidenceError(f"{path}: trailer mismatch nrec={nrec}/{len(crcs)} id={cid:#x}/{want_cid:#x}")
            return entries, cid
        if len(raw) - off < 120:
            raise ev.EvidenceError(f"{path}: truncated record at {off}")
        rec0 = off
        hdr = struct.unpack_from("<4I4Q4QQQ4IQ", raw, off)
        magic, klass, dtype, rank = hdr[0:4]
        shape = tuple(hdr[4:8])[:rank]
        count, nbytes = hdr[12], hdr[13]
        name_len, unit_len = hdr[15], hdr[16]
        if magic != 0x43455253:
            raise ev.EvidenceError(f"{path}: bad record magic {magic:#x} at {off}")
        off += 120
        name = raw[off:off + name_len].decode("ascii")
        off += name_len
        unit = raw[off:off + unit_len].decode("ascii")
        off += unit_len + pad8(name_len + unit_len)
        payload = raw[off:off + nbytes]
        off += nbytes + pad8(nbytes)
        got_crc, _ = struct.unpack_from("<II", raw, off)
        calc_crc = zlib.crc32(raw[rec0:off]) & 0xFFFFFFFF
        if got_crc != calc_crc:
            raise ev.EvidenceError(f"{path}: CRC mismatch on entry {name}")
        off += 8
        crcs.append(got_crc)
        val = None
        if rank == 0 and nbytes == 4 and dtype in (SWG_I32, SWG_LOGICAL):
            val = struct.unpack("<i", payload)[0]
        elif rank == 0 and nbytes == 4 and dtype == SWG_F32:
            val = struct.unpack("<f", payload)[0]
        elif rank == 0 and nbytes == 8 and dtype == SWG_F64:
            val = struct.unpack("<d", payload)[0]
        elif dtype == SWG_CHAR:
            val = payload.decode("latin-1")
        entries[name] = {
            "klass": klass, "dtype": dtype, "rank": rank, "shape": shape,
            "count": count, "bytes": nbytes, "unit": unit, "val": val,
        }


def stage_case(case_name, dst, deck_edit=None, extra_files=None):
    os.makedirs(dst, exist_ok=True)
    cdir = os.path.join(ROOT, "tests", "cases", case_name)
    cj_path = os.path.join(cdir, "case.json")
    meta = ev.load_strict(cj_path)
    deck_src = os.path.join(cdir, meta.get("deck", "INPUT.swn"))
    txt = open(deck_src, "r", encoding="latin-1").read()
    if deck_edit is not None:
        txt = deck_edit(txt)
    with open(os.path.join(dst, "INPUT"), "w", encoding="latin-1") as f:
        f.write(txt)
    for inp in meta.get("inputs", []):
        src = os.path.join(ROOT, inp["src"])
        shutil.copy2(src, os.path.join(dst, inp["name"]))
    if extra_files:
        for fname, content in extra_files.items():
            with open(os.path.join(dst, fname), "w", encoding="latin-1") as f:
                f.write(content)
    return meta


def run_swan(exe, run_dir, env_extra=None, use_gpu_lock=False, timeout_s=180):
    env = os.environ.copy()
    for k in ("SWG_ADMIT", "SWG_FALLBACK", "SWG_BACKEND", "SWG_STATE_CRC",
              "SWG_CAPSULE", "SWG_CAPSULE_MAX", "SWG_RUN_RECORD", "SWG_TEST_SEAM",
              "SWG_M1A_MUTANT", "SWG_M1A_ORDER"):
        env.pop(k, None)
    if env_extra:
        env.update(env_extra)
    cpus = env.get("SWG_CPUS", "2,3,8,9").split(",")[0]
    cmd = ["nice", "-n", "19", "taskset", "-c", cpus, exe]
    if use_gpu_lock:
        gpu_wrap = os.path.join(ROOT, "scripts", "gpu_run.sh")
        cmd = [gpu_wrap, "--label", "stage2-host-abi-wire", "--timeout", str(timeout_s), "--"] + cmd
    outer_timeout = (timeout_s + 1800) if use_gpu_lock else (timeout_s + 30)
    p = subprocess.run(cmd, cwd=run_dir, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                       timeout=outer_timeout)
    return p.returncode, p.stdout.decode("latin-1", "replace"), p.stderr.decode("latin-1", "replace")


def load_run_records(run_dir):
    rr = os.path.join(run_dir, "swg_run.jsonl")
    if not os.path.isfile(rr):
        return []
    return ev.loads_jsonl_strict(open(rr, "rb").read().decode("utf-8"))


def compare_outputs(serial_dir, host_dir, meta, expect_backend=None, expect_dispatches=None):
    problems = []
    recs = load_run_records(host_dir)
    disp = [r for r in recs if r.get("type") == "dispatch"]
    if not disp:
        problems.append("no dispatch record in swg_run.jsonl")
    if expect_dispatches is not None and len(disp) != expect_dispatches:
        problems.append(f"dispatches={len(disp)}, want {expect_dispatches}")
    backends = [r.get("backend") for r in disp]
    if expect_backend is not None and any(b != expect_backend for b in backends):
        problems.append(f"backends={backends}, want all {expect_backend!r}")

    vol = set(meta.get("volatile_outputs", [])) | BASE_SKIP
    vol.discard("PRINT")
    # Also skip capsule outputs and any .bqf / xnl4v5.* temp outputs
    def is_skip(name):
        if name in vol:
            return True
        if name.endswith(".swgc") or name.endswith(".bqf"):
            return True
        if name.startswith("xnl4v5."):
            return True
        return False

    # A4: Require every manifest-listed reference output AND PRINT on BOTH serial and host sides
    # before comparing bytes (never silently pass when both sides omit a required output).
    ref_outputs = (meta.get("reference") or {}).get("outputs")
    if not isinstance(ref_outputs, dict) or not ref_outputs:
        problems.append("manifest reference.outputs is missing or empty")
        req_names = ["PRINT"]
    else:
        req_names = sorted(set(ref_outputs.keys()) | {"PRINT"})
    missing_req = set()
    for rn in req_names:
        if not os.path.isfile(os.path.join(serial_dir, rn)):
            problems.append(f"missing required serial output {rn}")
            missing_req.add(rn)
        if not os.path.isfile(os.path.join(host_dir, rn)):
            problems.append(f"missing required host output {rn}")
            missing_req.add(rn)

    s_names = sorted(
        set(req_names)
        | {n for n in os.listdir(serial_dir)
           if not is_skip(n) and os.path.isfile(os.path.join(serial_dir, n))}
    )
    identical = 0
    checked_files = []
    for n in s_names:
        if n in missing_req:
            continue
        sp = os.path.join(serial_dir, n)
        hp = os.path.join(host_dir, n)
        if not os.path.isfile(sp):
            problems.append(f"missing serial output file {n}")
            continue
        if not os.path.isfile(hp):
            problems.append(f"missing host output file {n}")
            continue
        sb = open(sp, "rb").read()
        hb = open(hp, "rb").read()
        if n == "PRINT":
            sl = sb.split(b"\n")
            hl = hb.split(b"\n")
            if len(sl) < 3 or len(hl) < 3 or b"Execution started at" not in sl[2] or b"Execution started at" not in hl[2]:
                problems.append("PRINT line 3 is not 'Execution started at'")
            else:
                del sl[2]
                del hl[2]
            swg_lines = [ln for ln in hl if ln.startswith(b" SWG: ")]
            hl = [ln for ln in hl if not ln.startswith(b" SWG: ")]
            if len(swg_lines) != len(disp):
                problems.append(f"PRINT has {len(swg_lines)} ' SWG: ' lines for {len(disp)} dispatches")
            if sl != hl:
                for idx, (x, y) in enumerate(zip(sl, hl)):
                    if x != y:
                        problems.append(f"PRINT diff line {idx + 1}: serial={x[:80]!r} host={y[:80]!r}")
                        break
                else:
                    problems.append(f"PRINT len diff: serial={len(sl)} host={len(hl)}")
            else:
                identical += 1
        else:
            if sb != hb:
                problems.append(f"{n} differs ({len(sb)} vs {len(hb)} bytes)")
            else:
                identical += 1
        checked_files.append(n)
    return {
        "ok": not problems,
        "identical": identical,
        "checked_files": checked_files,
        "dispatches": len(disp),
        "backends": backends,
        "records": disp,
        "problems": problems,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build-cpu", required=True)
    ap.add_argument("--build-cuda", default="")
    ap.add_argument("--serial", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--json", default="")
    ap.add_argument("--gpu-lock", action="store_true")
    a = ap.parse_args(sys.argv[2:])
    a.build_cpu = os.path.abspath(a.build_cpu)
    a.build_cuda = os.path.abspath(a.build_cuda) if a.build_cuda else ""
    a.serial = os.path.abspath(a.serial)
    a.work = os.path.abspath(a.work)
    a.json = os.path.abspath(a.json) if a.json else ""

    got_sha = ev.sha256_file(a.serial)
    if got_sha != ORACLE_SHA:
        raise ev.EvidenceError(f"oracle sha mismatch: got {got_sha}, want {ORACLE_SHA}")

    rel_cpu = os.path.join(a.build_cpu, "host", "swangpu")
    val_cpu = os.path.join(a.build_cpu, "val", "host", "swangpu")
    rel_cuda = os.path.join(a.build_cuda, "host", "swangpu") if a.build_cuda else ""
    val_cuda = os.path.join(a.build_cuda, "val", "host", "swangpu") if a.build_cuda else ""
    for p in [rel_cpu, val_cpu] + ([rel_cuda, val_cuda] if a.build_cuda else []):
        if not os.path.isfile(p):
            raise ev.EvidenceError(f"missing swangpu binary: {p}")

    os.makedirs(a.work, exist_ok=True)
    busy_caps_dir = os.path.join(a.work, "_busy_caps")
    if os.path.exists(busy_caps_dir):
        shutil.rmtree(busy_caps_dir)
    os.makedirs(busy_caps_dir, exist_ok=True)
    report = {
        "schema": "swg.stage2_host_wire/1",
        "oracle_sha256": got_sha,
        "part_a_unstruct_parity": {},
        "part_b_unstruct_release_admission": {},
        "part_c_unstruct_wavage_refusal": {},
        "part_d_stage2_capsules": {},
        "part_e_stage1_posctrl": {},
        "part_f_negative_checks": {},
        "part_g_cross_slice_busy": {},
        "failures": [],
    }

    def fail(msg):
        report["failures"].append(msg)
        print(f"FAIL: {msg}", flush=True)

    # ------------------------------------------------------------------ Part A + B: OPTG=5
    for deck in ("m4_unstruct_prop", "m4_unstruct_coastal", "m4_unstruct_fullphys"):
        droot = os.path.join(a.work, deck)
        if os.path.exists(droot):
            shutil.rmtree(droot)
        sdir = os.path.join(droot, "serial")
        meta = stage_case(deck, sdir)
        rc_s, _, _ = run_swan(a.serial, sdir)
        if rc_s != 0:
            fail(f"{deck}: serial oracle rc={rc_s}")
            shutil.rmtree(droot, ignore_errors=True)
            continue
        # Verify pinned reference output digests from case.json
        for out_name, want_dig in meta.get("reference", {}).get("outputs", {}).items():
            got_dig = ev.sha256_file(os.path.join(sdir, out_name))
            if got_dig != want_dig:
                fail(f"{deck}: serial output {out_name} sha {got_dig} != pinned {want_dig}")

        # A1: val/host/swangpu CPU backend
        res_entry = {}
        for label, exe, bk, use_lock in (
            [("val_cpu", val_cpu, "cpu", False)] +
            ([("val_cuda", val_cuda, "cuda", a.gpu_lock)] if val_cuda else [])
        ):
            hdir = os.path.join(droot, label)
            stage_case(deck, hdir)
            env_a = {
                "SWG_ADMIT": "implemented",
                "SWG_FALLBACK": "none",
                "SWG_BACKEND": bk,
                "SWG_STATE_CRC": "1",
            }
            if deck == "m4_unstruct_fullphys" and label == "val_cpu":
                env_a["SWG_CAPSULE"] = os.path.join(busy_caps_dir, "unstruct")
                env_a["SWG_CAPSULE_MAX"] = "1"
            rc_h, _, _ = run_swan(
                exe, hdir,
                env_extra=env_a,
                use_gpu_lock=use_lock,
            )
            cmp_r = compare_outputs(sdir, hdir, meta, expect_backend=bk, expect_dispatches=1)
            d0 = cmp_r["records"][0] if cmp_r["records"] else {}
            solve_d = d0.get("solve") or {}
            cnt_d = solve_d.get("counters") or {}
            ok_witness = (
                rc_h == 0
                and cmp_r["ok"] is True
                and d0.get("gpu_admitted") is True
                and d0.get("admission") == "gpu-implemented"
                and d0.get("binary") == "validation"
                and d0.get("snapshot_elided") is True
                and solve_d.get("slice") == "unstruct"
                and cnt_d.get("uncovered") == 0
            )
            res_entry[label] = {
                "ok": ok_witness,
                "rc": rc_h,
                "identical_files": cmp_r["identical"],
                "checked_files": cmp_r["checked_files"],
                "iterations": solve_d.get("iterations"),
                "snapshot_elided": d0.get("snapshot_elided"),
                "uncovered": cnt_d.get("uncovered"),
                "problems": cmp_r["problems"],
            }
            if not ok_witness:
                fail(f"{deck}.{label}: rc={rc_h} problems={cmp_r['problems']} d0_slice={solve_d.get('slice')} elided={d0.get('snapshot_elided')}")
            else:
                print(f"PASS {deck}.{label}: {cmp_r['identical']}/{len(cmp_r['checked_files'])} files 0 bit diffs (iter={solve_d.get('iterations')})", flush=True)

        report["part_a_unstruct_parity"][deck] = res_entry

        # B: post-v2.4.0 release admission on in-scope OPTG=5 (SWG_ADMIT unset + SWG_ADMIT=implemented ignored -> gpu-validated, 0 diffs)
        if deck in ("m4_unstruct_prop", "m4_unstruct_fullphys"):
            rel_exe = rel_cuda if rel_cuda else rel_cpu
            rel_bk = "cuda" if rel_cuda else "cpu"
            rel_lock = bool(rel_cuda) and a.gpu_lock
            b_rec = {}
            for rlab, env_ex in [
                ("rel_admit_unset", {"SWG_FALLBACK": "none", "SWG_STATE_CRC": "1"}),
                ("rel_admit_env_ignored", {"SWG_ADMIT": "implemented", "SWG_FALLBACK": "none", "SWG_STATE_CRC": "1"}),
            ]:
                rdir = os.path.join(droot, rlab)
                stage_case(deck, rdir)
                rc_r, _, _ = run_swan(rel_exe, rdir, env_extra=env_ex, use_gpu_lock=rel_lock)
                cmp_r = compare_outputs(sdir, rdir, meta, expect_backend=rel_bk, expect_dispatches=1)
                d0 = cmp_r["records"][0] if cmp_r["records"] else {}
                solve_d = d0.get("solve") or {}
                cnt_d = solve_d.get("counters") or {}
                ok_adm = (
                    rc_r == 0
                    and cmp_r["ok"] is True
                    and d0.get("advance_status") == 0
                    and d0.get("gpu_admitted") is True
                    and d0.get("binary") == "release"
                    and d0.get("admission") == "gpu-validated"
                    and d0.get("snapshot_elided") is True
                    and solve_d.get("slice") == "unstruct"
                    and cnt_d.get("uncovered") == 0
                )
                b_rec[rlab] = {
                    "ok": ok_adm,
                    "rc": rc_r,
                    "status": d0.get("advance_status"),
                    "admission": d0.get("admission"),
                    "identical": cmp_r["identical"],
                    "problems": cmp_r["problems"],
                }
                if not ok_adm:
                    fail(f"{deck}.{rlab}: expected release gpu-validated admission with 0 diffs, got {b_rec[rlab]}")
                else:
                    print(
                        f"PASS {deck}.{rlab}: release admitted ({rel_bk}, admission=gpu-validated, "
                        f"{cmp_r['identical']} files 0 bit diffs)",
                        flush=True,
                    )
            report["part_b_unstruct_release_admission"][deck] = b_rec

        shutil.rmtree(droot, ignore_errors=True)

    # ------------------------------------------------------------------ Part C: WAVAGE > 0 (PROP GSE 3600 SEC)
    croot = os.path.join(a.work, "optg5_wavage_gse")
    if os.path.exists(croot):
        shutil.rmtree(croot)

    def add_gse(txt):
        return txt.replace("NUM STOPC ", "PROP GSE 3600 SEC\nNUM STOPC ")

    sdir = os.path.join(croot, "serial")
    meta_c = stage_case("m4_unstruct_prop", sdir, deck_edit=add_gse)
    rc_cs, _, _ = run_swan(a.serial, sdir)
    if rc_cs != 0:
        fail(f"wavage_gse serial rc={rc_cs}")
    else:
        v_exe = val_cuda if val_cuda else val_cpu
        v_bk = "cuda" if val_cuda else "cpu"
        # Refuse fail-closed with SWG_ADMIT=implemented SWG_FALLBACK=none
        rdir = os.path.join(croot, "val_refuse")
        stage_case("m4_unstruct_prop", rdir, deck_edit=add_gse)
        run_swan(v_exe, rdir, env_extra={"SWG_ADMIT": "implemented", "SWG_FALLBACK": "none", "SWG_BACKEND": v_bk})
        recs = [r for r in load_run_records(rdir) if r.get("type") == "dispatch"]
        d0 = recs[0] if recs else {}
        ok_wref = (
            len(recs) == 1
            and d0.get("advance_status") == -4
            and d0.get("gpu_admitted") is False
            and "WAVAGE" in (d0.get("reason") or "")
            and (d0.get("options") or {}).get("WAVAGE") == 3600
        )
        # Fallback cleanly to CPU matching serial 0 diffs
        fdir = os.path.join(croot, "val_fallback")
        stage_case("m4_unstruct_prop", fdir, deck_edit=add_gse)
        rc_cf, _, _ = run_swan(v_exe, fdir, env_extra={"SWG_ADMIT": "implemented", "SWG_FALLBACK": "cpu", "SWG_BACKEND": v_bk, "SWG_STATE_CRC": "1"})
        cmp_cf = compare_outputs(sdir, fdir, meta_c, expect_backend="fortran", expect_dispatches=1)
        ok_wfb = rc_cf == 0 and cmp_cf["ok"] is True
        report["part_c_unstruct_wavage_refusal"] = {
            "refuse_ok": ok_wref, "status": d0.get("advance_status"), "reason": d0.get("reason"),
            "wavage_opt": (d0.get("options") or {}).get("WAVAGE"),
            "fallback_ok": ok_wfb, "fallback_identical": cmp_cf["identical"], "problems": cmp_cf["problems"],
        }
        if not (ok_wref and ok_wfb):
            fail(f"part_c_wavage_gse: refuse_ok={ok_wref} ({d0.get('reason')}) fallback_ok={ok_wfb} ({cmp_cf['problems']})")
        else:
            print(f"PASS part_c_wavage_gse: refused -4 ({d0.get('reason')}) + CPU fallback {cmp_cf['identical']} files 0 bit diffs", flush=True)
    shutil.rmtree(croot, ignore_errors=True)

    # ------------------------------------------------------------------ Part D: Stage-2 Capsules & Release Refusal
    rel_exe = rel_cuda if rel_cuda else rel_cpu
    stage2_specs = [
        ("m3_ext_wind_janssen", 1, None, [
            ("IWIND", 0, 4), ("IWCAP", 0, 2), ("PWIND", 1, None), ("PWCAP", 1, None), ("SWG.STAGE", 1, "SOLVE"),
        ]),
        ("m3_ext_quad_semi", 1, None, [
            ("IQUAD", 0, 1), ("PQUAD", 1, None), ("MDIA", 0, 6),
        ]),
        ("m4_curv_cart_prop", 1, None, [
            ("OPTG", 0, 3), ("CVLEFT", 0, None), ("XCGRID", 2, None), ("YCGRID", 2, None),
        ]),
        ("m4_curr_opposing", 1, None, [
            ("ICUR", 0, 1), ("COSVC", 0, None), ("SINVC", 0, None), ("JVX2", 0, None), ("JVY2", 0, None),
        ]),
        ("m5_st6_full", 1, None, [
            ("IWIND", 0, 8), ("IWCAP", 0, 8), ("A1SDS", 0, None), ("WNDSCL", 0, None), ("FPI", 0, None),
            ("UPWARDS", 0, None), ("VECTOR_TAU", 0, None), ("RDFSIN", 1, None),
        ]),
        ("m5_xnl_mdia4", 1, None, [
            ("IQUAD", 0, 4), ("MDIA", 0, None), ("SNL4.LAMBDA", 1, None), ("SNL4.CNL4_1", 1, None), ("SNL4.CNL4_2", 1, None),
        ]),
        ("m5_xnl_wrt51", 1, None, [
            ("IQUAD", 0, 51), ("XNL.CFG_EXISTS", 0, 0), ("XNL.IQ_SEARCH", 0, 0), ("XNL.IQ_DISP", 0, 1), ("XNL.IQ_CPLE", 0, 1),
        ]),
        ("m5_xnl_wrt53", "m5_xnl_wrt53", 1, {"xnl4v5.cfg": "SEARCH 1\nNLOCUS 20\n"}, [
            ("IQUAD", 0, 53), ("XNL.CFG_EXISTS", 0, 1), ("XNL.IQ_SEARCH", 0, 1), ("XNL.NLOCUS0", 0, 20), ("XNL.IQ_DISP", 0, 2), ("XNL.IQ_CPLE", 0, 2),
        ]),
        ("m5_xnl_wrt53_split_cfg", "m5_xnl_wrt53", 1, {"xnl4v5.cfg": "SEARCH\n1\nNLOCUS\n20\n"}, [
            ("IQUAD", 0, 53), ("XNL.CFG_EXISTS", 0, 1), ("XNL.IQ_SEARCH", 0, 1), ("XNL.NLOCUS0", 0, 20), ("XNL.IQ_DISP", 0, 2), ("XNL.IQ_CPLE", 0, 2),
        ]),
        ("m5_xnl_wrt53_slash_cfg", "m5_xnl_wrt53", 1, {"xnl4v5.cfg": "PRINT 1\nSEARCH 1\nSEARCH /\nNLOCUS 20\n"}, [
            ("IQUAD", 0, 53), ("XNL.CFG_EXISTS", 0, 1), ("XNL.IQ_SEARCH", 0, 1), ("XNL.NLOCUS0", 0, 20), ("XNL.IQ_DISP", 0, 2), ("XNL.IQ_CPLE", 0, 2),
        ]),
        ("m4_spec_veg", 1, None, [
            ("IVEG", 0, 1), ("ILMAX", 0, None), ("VEG.LAYH", 1, None), ("VEG.VEGDIL", 1, None), ("VEG.VEGDRL", 1, None), ("VEG.VEGNSL", 1, None),
        ]),
        ("m4_spec_ice_mud", 1, None, [
            ("IMUD", 0, 1), ("PMUD", 1, None), ("IICE", 0, None), ("PSICE", 1, None), ("VARAICE", 0, None), ("VARHICE", 0, None),
        ]),
        ("m5_qcm_iqcm1", 1, None, [
            ("IQCM", 0, 1), ("PSCAT", 1, None), ("QCM.NCOZ", 0, None), ("QCM.KX", 1, None), ("QCM.KY", 1, None), ("QCM.XPSC", 1, None),
        ]),
        ("m5_qcm_gen4", 1, None, [
            ("IGEN", 0, 4), ("QCM.MXD", 0, None), ("QCM.MYD", 0, None), ("QCM.XPD", 1, None), ("QCM.YPD", 1, None), ("QCM.KXD", 1, None), ("QCM.KYD", 1, None), ("QCM.DISBK0", 1, None),
        ]),
        ("m4_spec_diffrac", 1, None, [
            ("IDIFFR", 0, 1), ("PDIFFR", 1, None), ("DIFFR.DIFPARAM", 1, None), ("DIFFR.DIFPARDX", 1, None), ("DIFFR.DIFPARDY", 1, None),
        ]),
        ("m4_spec_obstacle", 1, None, [
            ("NUMOBS", 0, None), ("CROSS", 1, None), ("OBST.INT", 2, None), ("OBST.REAL", 2, None), ("OBST.CRPTR", 1, None), ("OBST.XCRP", 1, None), ("OBST.YCRP", 1, None),
        ]),
        ("m5_setup_1d", 1, None, [
            ("ONED", 0, 1), ("LSETUP", 0, 1), ("PSETUP", 1, None), ("JSETUP", 0, None),
        ]),
        ("m5_setup_2d", 1, None, [
            ("LSETUP", 0, 1), ("PSETUP", 1, None), ("JSETUP", 0, None), ("JDPSAV", 0, None),
        ]),
        ("m5_setup_unstr", 1, None, [
            ("OPTG", 0, 5), ("IDIFFR", 0, 1), ("NUMOBS", 0, 2), ("UNS.FACEV", 2, None), ("UNS.FMARKER", 1, None),
            ("DIFFR.DIFPARAM", 1, None), ("OBST.INT", 2, None), ("OBST.REAL", 2, None), ("OBST.CRPTR", 1, None),
        ]),
        ("m5_setup_srfb_unif", 3, None, [
            ("LSRFB", 0, 1), ("SRFB.NMAX", 0, 3000), ("SRFB.DFIEM", 0, None), ("SRFB.SFLOG", 0, 0),
        ]),
        ("m5_setup_srfb_log", 3, None, [
            ("LSRFB", 0, 1), ("SRFB.NMAX", 0, 3000), ("SRFB.DFIEM", 0, None), ("SRFB.SFLOG", 0, 1),
        ]),
    ]

    for spec_row in stage2_specs:
        if len(spec_row) == 5:
            rec_key, deck, n_disp, extra_f, checks = spec_row
        else:
            deck, n_disp, extra_f, checks = spec_row
            rec_key = deck
        droot = os.path.join(a.work, "s2_" + rec_key)
        if os.path.exists(droot):
            shutil.rmtree(droot)
        sdir = os.path.join(droot, "serial")
        meta = stage_case(deck, sdir, extra_files=extra_f)
        rc_s, _, _ = run_swan(a.serial, sdir)
        if rc_s != 0:
            fail(f"s2.{rec_key}: serial rc={rc_s}")
            shutil.rmtree(droot, ignore_errors=True)
            continue

        # 1. Release refusal with SWG_FALLBACK=none
        rdir = os.path.join(droot, "refuse")
        stage_case(deck, rdir, extra_files=extra_f)
        run_swan(rel_exe, rdir, env_extra={"SWG_FALLBACK": "none"})
        r_recs = [r for r in load_run_records(rdir) if r.get("type") == "dispatch"]
        r0 = r_recs[0] if r_recs else {}
        ok_ref = len(r_recs) >= 1 and r0.get("advance_status") == -4 and r0.get("gpu_admitted") is False

        # 2. Release CPU fallback + capsule capture
        cdir = os.path.join(droot, "cap")
        stage_case(deck, cdir, extra_files=extra_f)
        cap_prefix = os.path.join(cdir, "cap")
        rc_c, _, _ = run_swan(rel_exe, cdir, env_extra={
            "SWG_FALLBACK": "cpu",
            "SWG_CAPSULE": cap_prefix,
            "SWG_CAPSULE_MAX": str(n_disp),
        })
        cmp_c = compare_outputs(sdir, cdir, meta, expect_backend="fortran", expect_dispatches=n_disp)
        cap_probs = []
        cap1 = cap_prefix + ".0001.swgc"
        if not os.path.isfile(cap1):
            cap_probs.append("missing cap.0001.swgc")
            entries1 = {}
        else:
            entries1, _ = parse_capsule(cap1)
            for ename, erank, eval_want in checks:
                if ename not in entries1:
                    cap_probs.append(f"missing entry {ename}")
                    continue
                e = entries1[ename]
                if e["rank"] != erank:
                    cap_probs.append(f"{ename}: rank={e['rank']} != {erank}")
                if eval_want is not None and e["val"] != eval_want:
                    cap_probs.append(f"{ename}: val={e['val']!r} != {eval_want!r}")
                if erank >= 1 and e["count"] == 0:
                    cap_probs.append(f"{ename}: empty array (shape={e['shape']})")
            # Extra checks for Surfbeat 3-stage seam (dispatch 2 = SRFBEAT, dispatch 3 = 2nd COMPUTE with EBIG)
            if deck in ("m5_setup_srfb_unif", "m5_setup_srfb_log"):
                cap2 = cap_prefix + ".0002.swgc"
                cap3 = cap_prefix + ".0003.swgc"
                if not os.path.isfile(cap2) or not os.path.isfile(cap3):
                    cap_probs.append("missing surfbeat cap.0002/0003")
                else:
                    e2, _ = parse_capsule(cap2)
                    e3, _ = parse_capsule(cap3)
                    if (e2.get("SWG.STAGE") or {}).get("val") != "SRFBEAT":
                        cap_probs.append(f"cap2 SWG.STAGE={(e2.get('SWG.STAGE') or {}).get('val')!r} != 'SRFBEAT'")
                    for k in ("SRFB.ISS", "SRFB.IWT", "SRFB.ITT", "SRFB.FREQ", "SRFB.E0"):
                        if k not in e2 or e2[k]["count"] == 0:
                            cap_probs.append(f"cap2 missing/empty {k}")
                    if (e2.get("SRFB.NTF") or {}).get("val", 0) <= 0:
                        cap_probs.append("cap2 SRFB.NTF <= 0")
                    if (e3.get("SWG.STAGE") or {}).get("val") != "SOLVE":
                        cap_probs.append("cap3 SWG.STAGE != 'SOLVE'")
                    if "SRFB.EBIG" not in e3 or e3["SRFB.EBIG"]["count"] == 0:
                        cap_probs.append("cap3 SRFB.EBIG empty")
        # Check readback_mismatches == 0 on every dispatch
        for rec in cmp_c["records"]:
            if rec.get("capsule") is not None and rec.get("capsule_readback_mismatches") != 0:
                cap_probs.append(f"capsule_readback_mismatches={rec.get('capsule_readback_mismatches')}")

        ok_all = ok_ref and rc_c == 0 and cmp_c["ok"] is True and not cap_probs
        report["part_d_stage2_capsules"][rec_key] = {
            "ok": ok_all,
            "refuse_status": r0.get("advance_status"),
            "refuse_reason": r0.get("reason"),
            "dispatches": cmp_c["dispatches"],
            "identical_files": cmp_c["identical"],
            "capsule_entries": len(entries1),
            "problems": cmp_c["problems"] + cap_probs,
        }
        if not ok_all:
            fail(f"s2.{rec_key}: refuse={ok_ref} rc={rc_c} probs={cmp_c['problems'] + cap_probs}")
        else:
            print(f"PASS s2.{rec_key}: refused -4 + {cmp_c['dispatches']} disp + {len(entries1)} cap entries + {cmp_c['identical']} files 0 bit diffs", flush=True)

        # Part F (A4 negative self-check): removing manifest-required swg_final.hot from BOTH dirs (and
        # from each side individually) MUST fail closed (never false PASS).
        if rec_key == "m5_setup_1d" and ok_all:
            neg_res = {}
            neg_ok_all = True
            for mode in ("both_missing", "host_missing", "serial_missing"):
                ns = os.path.join(droot, "neg_" + mode + "_s")
                nh = os.path.join(droot, "neg_" + mode + "_h")
                shutil.copytree(sdir, ns)
                shutil.copytree(cdir, nh)
                if mode in ("both_missing", "serial_missing"):
                    os.remove(os.path.join(ns, "swg_final.hot"))
                if mode in ("both_missing", "host_missing"):
                    os.remove(os.path.join(nh, "swg_final.hot"))
                nc = compare_outputs(ns, nh, meta, expect_backend="fortran", expect_dispatches=n_disp)
                want_s = mode in ("both_missing", "serial_missing")
                want_h = mode in ("both_missing", "host_missing")
                got_s = any("missing required serial output swg_final.hot" in p for p in nc["problems"])
                got_h = any("missing required host output swg_final.hot" in p for p in nc["problems"])
                ok_m = (nc["ok"] is False) and (got_s == want_s) and (got_h == want_h)
                neg_res[mode] = {"ok": ok_m, "cmp_ok": nc["ok"], "problems": nc["problems"]}
                if not ok_m:
                    neg_ok_all = False
                    fail(f"part_f_negative({mode}): expected failure with exact missing-output diagnostics, got {neg_res[mode]}")
            report["part_f_negative_checks"]["missing_manifest_output"] = {"ok": neg_ok_all, "modes": neg_res}
            if neg_ok_all:
                print("PASS part_f_negative(missing_manifest_output): both/host/serial omission all rejected fail-closed", flush=True)

        shutil.rmtree(droot, ignore_errors=True)

    # ------------------------------------------------------------------ Part E: Stage-1 Release Positive Controls
    for pc_deck, want_slice in (("refrac", "transport"), ("haringvliet01", "m1pos")):
        proot = os.path.join(a.work, "posctrl_" + pc_deck)
        if os.path.exists(proot):
            shutil.rmtree(proot)
        sdir = os.path.join(proot, "serial")
        meta_p = stage_case(pc_deck, sdir)
        rc_ps, _, _ = run_swan(a.serial, sdir)
        hdir = os.path.join(proot, "release")
        stage_case(pc_deck, hdir)
        bk_expect = "cuda" if rel_cuda else "cpu"
        rc_ph, _, _ = run_swan(
            rel_exe, hdir,
            env_extra={
                "SWG_FALLBACK": "none",
                "SWG_STATE_CRC": "1",
                "SWG_CAPSULE": os.path.join(busy_caps_dir, pc_deck),
                "SWG_CAPSULE_MAX": "1",
            },
            use_gpu_lock=(bool(rel_cuda) and a.gpu_lock),
        )
        cmp_p = compare_outputs(sdir, hdir, meta_p, expect_backend=bk_expect, expect_dispatches=1)
        d0 = cmp_p["records"][0] if cmp_p["records"] else {}
        got_slice = (d0.get("solve") or {}).get("slice")
        ok_pc = (
            rc_ps == 0 and rc_ph == 0 and cmp_p["ok"] is True
            and d0.get("gpu_admitted") is True and d0.get("binary") == "release"
            and (want_slice == "transport" or got_slice == want_slice)
        )
        report["part_e_stage1_posctrl"][pc_deck] = {
            "ok": ok_pc, "backend": d0.get("backend"), "slice": got_slice,
            "identical_files": cmp_p["identical"], "problems": cmp_p["problems"],
        }
        if not ok_pc:
            fail(f"part_e_posctrl({pc_deck}): rc_s={rc_ps} rc_h={rc_ph} slice={got_slice} probs={cmp_p['problems']}")
        else:
            print(f"PASS part_e_posctrl({pc_deck}): release {d0.get('backend')} {cmp_p['identical']} files 0 bit diffs", flush=True)
        shutil.rmtree(proot, ignore_errors=True)

    # ------------------------------------------------------------------ Part G: Real-Capsule Cross-Slice Busy + Token Expiry (ADR-0002 row 1, swg.h:69-78)
    # Capture real 2-step nonstationary transport capsules from m1a_nonstat2 for expired-token regression.
    ns_dir = os.path.join(busy_caps_dir, "run_m1a_nonstat2")
    stage_case("m1a_nonstat2", ns_dir)
    rc_ns, _, _ = run_swan(
        rel_exe, ns_dir,
        env_extra={
            "SWG_FALLBACK": "none",
            "SWG_CAPSULE": os.path.join(busy_caps_dir, "nonstat2"),
            "SWG_CAPSULE_MAX": "2",
        },
        use_gpu_lock=(bool(rel_cuda) and a.gpu_lock),
    )
    if rc_ns != 0:
        fail(f"part_g_nonstat2_cap: rc={rc_ns}")
    shutil.rmtree(ns_dir, ignore_errors=True)

    cap_u = os.path.join(busy_caps_dir, "unstruct.0001.swgc")
    cap_t = os.path.join(busy_caps_dir, "refrac.0001.swgc")
    cap_m = os.path.join(busy_caps_dir, "haringvliet01.0001.swgc")
    cap_ns1 = os.path.join(busy_caps_dir, "nonstat2.0001.swgc")
    cap_ns2 = os.path.join(busy_caps_dir, "nonstat2.0002.swgc")
    busy_targets = [("cpu", os.path.join(a.build_cpu, "test_unstruct_busy"), False)]
    if a.build_cuda:
        busy_targets.append(("cuda", os.path.join(a.build_cuda, "test_unstruct_busy"), a.gpu_lock))
    for bbk, bexe, block in busy_targets:
        if not (os.path.isfile(bexe) and os.path.isfile(cap_u) and os.path.isfile(cap_t)
                and os.path.isfile(cap_m) and os.path.isfile(cap_ns1) and os.path.isfile(cap_ns2)):
            fail(f"part_g_busy({bbk}): missing binary or capsules ({bexe})")
            report["part_g_cross_slice_busy"][bbk] = {"ok": False}
            continue
        env_b = os.environ.copy()
        env_b["SWG_BACKEND"] = bbk
        cmd_b = [bexe, "--caps", cap_u, cap_t, cap_m, "--nonstat", cap_ns1, cap_ns2]
        if block:
            cmd_b = [os.path.join(ROOT, "scripts", "gpu_run.sh"), "--label", "stage2-host-abi-wire",
                     "--timeout", "180", "--"] + cmd_b
        cp = subprocess.run(cmd_b, env=env_b, capture_output=True, text=True,
                            timeout=(1980 if block else 180))
        ok_b = cp.returncode == 0
        report["part_g_cross_slice_busy"][bbk] = {
            "ok": ok_b, "rc": cp.returncode, "stdout": cp.stdout.strip(), "stderr": cp.stderr.strip(),
        }
        if not ok_b:
            fail(f"part_g_busy({bbk}): rc={cp.returncode} out={cp.stdout.strip()} err={cp.stderr.strip()}")
        else:
            print(f"PASS part_g_busy({bbk}): {cp.stdout.strip()}", flush=True)
    shutil.rmtree(busy_caps_dir, ignore_errors=True)

    report["ok"] = len(report["failures"]) == 0
    if a.json:
        ev.atomic_dump_json(report, a.json)
    print(ev.dumps_strict({
        "ok": report["ok"],
        "part_a_decks": len(report["part_a_unstruct_parity"]),
        "part_b_decks": len(report["part_b_unstruct_release_admission"]),
        "part_c_wavage_ok": report["part_c_unstruct_wavage_refusal"].get("refuse_ok") is True
                            and report["part_c_unstruct_wavage_refusal"].get("fallback_ok") is True,
        "part_d_decks": len(report["part_d_stage2_capsules"]),
        "part_e_posctrl_ok": all(v.get("ok") is True for v in report["part_e_stage1_posctrl"].values()),
        "part_f_neg_ok": report["part_f_negative_checks"].get("missing_manifest_output", {}).get("ok") is True,
        "part_g_busy_ok": bool(report["part_g_cross_slice_busy"])
                          and all(v.get("ok") is True for v in report["part_g_cross_slice_busy"].values()),
        "failures": report["failures"],
    }), flush=True)
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
PYEOF
