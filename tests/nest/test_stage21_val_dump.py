#!/usr/bin/env python3
"""End-to-end test of the validation-only Stage-21 state dump (lane stage21-val-dump, D-S21-H115, L0397).

CPU only (no GPU, no oracle run). Real Tenerife canairy_nest Stage-21 deck (gate_stage21_batch.make_boundspec_deck,
STAT 1 to keep the captures cheap):
  1. capture h00 and h01 capsules with the validation host (val/host/swangpu, SWG_CAPSULE, SWG_BACKEND=cpu)
  2. swg-serve_val --backend cpu, load_stage21(h00 capsule), run_stage21 [h00, h01] with SWG_STAGE21_DUMP_DIR
     -> diff_stage21_state.py: dump h00 vs capsule h00 = 0 bit diffs (self roundtrip), dump h01 vs capsule h01 =
        0 bit diffs (cross-hour replacement: WLEV, wind, boundary spectra through the h00 base)
  3. label filter: SWG_STAGE21_DUMP_LABEL=h01 writes only h01; a non-matching label writes nothing
  4. mutants: (a) 1 ULP in one wind word of h00 -> pinpointed to the JWX2 column, that k, ulp 1, nothing else;
     (b) boundary spectrum scale x(1+1e-6) in one .spc -> boundary AC2 + JHSIBC differ, interior AC2 = 0
  5. bad labels ('../x', missing label) are refused fail-closed, nothing written outside the dump dir
  6. release isolation: swg-serve / swg-serve_prod contain 0 bytes "SWG_STAGE21_DUMP_DIR"/"_LABEL" (swg-serve_val does)
     and release swg-serve run with SWG_STAGE21_DUMP_DIR set writes 0 files
usage: test_stage21_val_dump.py --build build/<cpu|cuda> --work DIR [--backend cpu|cuda] [--keep] [--json OUT]
exit 0 = all checks pass.
"""
import argparse
import itertools
import json
import os
import shutil
import struct
import subprocess
import sys
import zlib

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "tools"))
import gate_stage21_batch as g  # noqa: E402
import diff_stage21_state as dst  # noqa: E402

NAMES = (b"SWG_STAGE21_DUMP_DIR", b"SWG_STAGE21_DUMP_LABEL")
checks = []


def check(ok, what, detail=""):
    checks.append({"ok": bool(ok), "what": what, "detail": detail})
    print(("PASS " if ok else "FAIL ") + what + (f"  [{detail}]" if detail and not ok else ""), flush=True)


def crc_file(p):
    with open(p, "rb") as f:
        return "%08x" % (zlib.crc32(f.read()) & 0xFFFFFFFF)


def capture(swangpu_val, rdir, prefix, cpu):
    env = dict(os.environ, LC_ALL="C", SWG_ADMIT="implemented", SWG_BACKEND="cpu", SWG_CAPSULE=prefix, SWG_CAPSULE_MAX="1")
    with open(os.path.join(rdir, "_cap.log"), "wb") as lf:
        rc = subprocess.call(["nice", "-n", "19", "taskset", "-c", cpu, swangpu_val], cwd=rdir, env=env, stdout=lf,
                             stderr=subprocess.STDOUT, timeout=900)
    cap = prefix + ".0001.swgc"
    if not os.path.isfile(cap):
        raise RuntimeError(f"capture failed rc={rc}: no {cap} (log {rdir}/_cap.log)")
    return cap


def serve(exe, work, env_extra, reqs, backend="cpu"):
    """one swg-serve process: returns the list of replies."""
    c = g.ServeClient(exe, [work], backend=backend, env_extra=env_extra)
    out = []
    try:
        for r in reqs:
            out.append(c.call(r))
    finally:
        c.close()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--keep", action="store_true")
    ap.add_argument("--backend", default="cpu", choices=["cpu", "cuda"], help="swg-serve backend (cuda: sparse AC2 path)")
    ap.add_argument("--json")
    a = ap.parse_args()
    for k in [k for k in os.environ if k.startswith("SWG_STAGE21_DUMP")]:
        del os.environ[k]  # only the explicit per-run env_extra may switch the dump on
    build = os.path.abspath(a.build)
    work = os.path.abspath(a.work)
    cpu = (os.environ.get("SWG_CPUS") or "0").split(",")[0].split("-")[0]
    sv_val = os.path.join(build, "swg-serve_val")
    sv_rel = os.path.join(build, "swg-serve")
    sv_prod = os.path.join(build, "swg-serve_prod")
    swangpu_val = os.path.join(build, "val", "host", "swangpu")
    for p in (sv_val, sv_rel, swangpu_val):
        if not os.path.isfile(p):
            g.die(f"missing {p}")
    src = os.path.join(os.environ["SWG_DATA"], "cases", "canairy_nest")
    if os.path.lexists(work):
        shutil.rmtree(work)
    for d in ("assets", "spcs", "winds", "decks", "caps", "out"):
        os.makedirs(os.path.join(work, d))
    kit = work
    shutil.copyfile(os.path.join(src, "nest.bot"), os.path.join(kit, "assets", "nest.bot"))
    spec = g.parse_swan_spc(os.path.join(src, g.NESTBND_NAME))

    def spc_set(h, tag="", bump_k=None):
        paths = []
        for k, loc in enumerate(g.BOUNDSPEC_LOC_IDX):
            p = os.path.join(kit, "spcs", f"h{h:02d}{tag}_{g.BOUNDSPEC_FILES[k]}")
            fac = (lambda _j, hh=h, kk=k: (0.75 + 0.035 * hh + 0.015 * kk) * (1.0 + 1e-6 if kk == bump_k else 1.0))
            g.write_swan_spc(spec, [loc], p, fac_scale_fn=fac, dir_shift=(h % 5))
            paths.append(p)
        return paths

    caps, spcs, wind_mc = {}, {}, {}
    for h in (0, 1):
        g.variant_wind_ascii(os.path.join(src, g.WIND_NAME), os.path.join(kit, "winds", f"wind_h{h:02d}.dat"), h)
        spcs[h] = spc_set(h)
        rdir = os.path.join(kit, "decks", f"h{h:02d}")
        os.makedirs(rdir)
        os.symlink(os.path.join(kit, "assets", "nest.bot"), os.path.join(rdir, "nest.bot"))
        os.symlink(os.path.join(kit, "winds", f"wind_h{h:02d}.dat"), os.path.join(rdir, f"wind_h{h:02d}.dat"))
        for k in range(6):
            os.symlink(spcs[h][k], os.path.join(rdir, g.BOUNDSPEC_FILES[k]))
        deck = g.make_boundspec_deck(g.WLEVS_16[h], f"wind_h{h:02d}.dat", g.BOUNDSPEC_FILES, with_dissurf=False)
        with open(os.path.join(rdir, "INPUT"), "w", encoding="ascii") as f:
            f.write(deck.replace("STAT 50", "STAT 1"))
        caps[h] = capture(swangpu_val, rdir, os.path.join(kit, "caps", f"h{h:02d}"), cpu)
        wind_mc[h] = os.path.join(kit, "winds", f"wind_h{h:02d}_mcgrd.f32")
        g.extract_wind_binaries(caps[h], wind_mc[h], os.path.join(kit, "winds", f"wind_h{h:02d}_grid.f32"))
    print(f"[cap] {caps}", flush=True)

    seq = itertools.count()

    def hreq(h, label, wind=None, spc=None):
        w = wind or wind_mc[h]
        r = {"wlev": g.WLEVS_16[h], "output": os.path.join(kit, "out", f"o{next(seq)}.mat"),
             "wind": {"format": "mcgrd", "path": w, "bytes": os.path.getsize(w), "crc32": crc_file(w)},
             "bnd": {"spc_paths": spc or spcs[h]}}
        if label is not None:
            r["label"] = label
        return r

    def run(exe, dump, label_filter, hours, name="b"):
        envx = {"SWG_ADMIT": "implemented"}
        if dump is not None:
            envx["SWG_STAGE21_DUMP_DIR"] = dump
        if label_filter is not None:
            envx["SWG_STAGE21_DUMP_LABEL"] = label_filter
        rep = serve(exe, kit, envx, [{"op": "load_stage21", "name": name, "capsule": caps[0], "streams": 1},
                                     {"op": "run_stage21", "name": name, "hours": hours, "job": "valdump"}],
                    backend=a.backend)
        return rep[0], rep[1]

    def diff(dump_dir, cap):
        return dst.compare(dump_dir, cap)

    # ---- 2. roundtrip h00 + cross-hour h01
    d1 = os.path.join(kit, "dump_all")
    ld, rr = run(sv_val, d1, None, [hreq(0, "h00"), hreq(1, "h01")])
    check(ld.get("ok") and rr.get("ok"), "swg-serve_val load+run_stage21 with dump", json.dumps(rr)[:400])
    res = {}
    for h, lab in ((0, "h00"), (1, "h01")):
        r = diff(os.path.join(d1, lab), caps[h])
        res[lab] = r
        print(dst.summary(r), flush=True)
        check(r["total_bit_diffs"] == 0, f"dump {lab} vs capsule {lab}: 0 bit diffs (KGRPNT + {r['scalars']['MCMVAR']['serve']} "
              f"COMPDA cols + AC2 {r['ac2_boundary_points']} bnd pts)", f"{r['total_bit_diffs']} diffs")
    m0 = dst.read_dump(os.path.join(d1, "h00"))[0]
    want_sparse = a.backend == "cuda"  # canairy_nest cold start: base AC2 interior is zero -> CUDA sparse upload
    check(m0["bnd_written"] > 0 and m0["use_sparse"] is want_sparse and m0["backend"] == a.backend,
          f"meta.json h00: bnd_written > 0, backend {a.backend}, use_sparse {want_sparse}",
          str({k: m0[k] for k in ("bnd_written", "use_sparse", "backend")}))
    # ---- 3. label filter
    d2 = os.path.join(kit, "dump_h01")
    _, rr = run(sv_val, d2, "h01", [hreq(0, "h00"), hreq(1, "h01")])
    check(rr.get("ok") and sorted(os.listdir(d2)) == ["h01"], "SWG_STAGE21_DUMP_LABEL=h01 dumps only h01",
          str(os.listdir(d2) if os.path.isdir(d2) else None))
    check(diff(os.path.join(d2, "h01"), caps[1])["total_bit_diffs"] == 0, "filtered h01 dump: 0 bit diffs")
    d3 = os.path.join(kit, "dump_none")
    _, rr = run(sv_val, d3, "nomatch", [hreq(0, "h00")])
    check(rr.get("ok") and (not os.path.isdir(d3) or os.listdir(d3) == []), "non-matching label writes 0 files")
    # ---- 4a. 1-ULP wind mutant
    raw = bytearray(open(wind_mc[0], "rb").read())
    k_mut = 1000  # 0-based point index (wet: JWX2 differs from slot 1 in the h00 capsule)
    w = struct.unpack_from("<I", raw, 4 * k_mut)[0]
    struct.pack_into("<I", raw, 4 * k_mut, w + 1)
    wm = os.path.join(kit, "winds", "wind_h00_mut.f32")
    with open(wm, "wb") as f:
        f.write(raw)
    d4 = os.path.join(kit, "dump_mut")
    _, rr = run(sv_val, d4, None, [hreq(0, "h00w", wind=wm)])
    r = diff(os.path.join(d4, "h00w"), caps[0])
    print(dst.summary(r), flush=True)
    cols = {int(j): st for j, st in r["fields"]["COMPDA"].items() if st["diffs"]}
    jwx2 = int(dst.cap_scalar(dst.read_capsule(caps[0]), "JWX2"))
    ok = (rr.get("ok") and set(cols) <= {jwx2, m0["jwx3"]} and jwx2 in cols and all(
          st["diffs"] == 1 and st["max_ulp"] == 1 and st["first"][0]["k"] == k_mut + 1 for st in cols.values())
          and r["fields"]["KGRPNT"]["diffs"] == 0 and r["fields"]["AC2_boundary"]["diffs"] == 0
          and r["fields"]["AC2_interior"]["diffs"] == 0)
    check(ok, f"1-ULP wind mutant pinpointed to JWX2 col {jwx2} k={k_mut + 1} ulp 1 only",
          json.dumps({j: (st["name"], st["diffs"], st["max_ulp"]) for j, st in cols.items()}))
    # ---- 4b. boundary spectrum mutant
    sm = spc_set(0, tag="m", bump_k=0)
    d5 = os.path.join(kit, "dump_bmut")
    _, rr = run(sv_val, d5, None, [hreq(0, "h00b", spc=sm)])
    r = diff(os.path.join(d5, "h00b"), caps[0])
    print(dst.summary(r), flush=True)
    cols = {int(j): st for j, st in r["fields"]["COMPDA"].items() if st["diffs"]}
    ok = (rr.get("ok") and r["fields"]["AC2_boundary"]["diffs"] > 0 and r["fields"]["AC2_interior"]["diffs"] == 0
          and set(cols) == {m0["jhsibc"]} and r["fields"]["KGRPNT"]["diffs"] == 0)
    check(ok, "boundary .spc mutant: boundary AC2 + JHSIBC differ, interior AC2 0",
          json.dumps({"bnd": r["fields"]["AC2_boundary"]["diffs"], "int": r["fields"]["AC2_interior"]["diffs"],
                      "cols": {j: st["name"] for j, st in cols.items()}}))
    # ---- 5. bad labels fail closed
    d6 = os.path.join(kit, "dump_bad")
    for lab, what in (("../x", "path traversal label"), (None, "missing label")):
        _, rr = run(sv_val, d6, None, [hreq(0, lab)])
        check(not rr.get("ok") and "stage21 dump" in rr.get("error", ""), f"{what} refused fail-closed", json.dumps(rr)[:300])
    check(not os.path.exists(os.path.join(kit, "x")) and (not os.path.isdir(d6) or os.listdir(d6) == []),
          "bad labels wrote 0 files")
    # ---- 6. release isolation
    for exe, want in ((sv_rel, 0), (sv_prod, 0), (sv_val, 1)):
        if not os.path.isfile(exe):
            check(False, f"missing {exe}")
            continue
        blob = open(exe, "rb").read()
        n = sum(blob.count(s) for s in NAMES)
        check((n == 0) if want == 0 else (n >= 2), f"{os.path.basename(exe)}: {n} occurrences of SWG_STAGE21_DUMP_DIR/_LABEL "
              f"(want {'0' if want == 0 else '>=2'})")
    d7 = os.path.join(kit, "dump_release")
    _, rr = run(sv_rel, d7, None, [hreq(0, "h00")])
    check(rr.get("ok") and not os.path.exists(d7), "release swg-serve ignores SWG_STAGE21_DUMP_DIR (0 files)", json.dumps(rr)[:300])

    npass = sum(c["ok"] for c in checks)
    print(f"test_stage21_val_dump: {npass}/{len(checks)} PASS", flush=True)
    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump({"pass": npass, "total": len(checks), "checks": checks,
                       "roundtrip": {k: {"total_bit_diffs": v["total_bit_diffs"], "ac2_boundary_points": v["ac2_boundary_points"]}
                                     for k, v in res.items()}}, f, indent=1)
    if not a.keep:
        shutil.rmtree(work)
    return 0 if npass == len(checks) else 1


if __name__ == "__main__":
    sys.exit(main())
