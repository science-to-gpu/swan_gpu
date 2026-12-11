#!/usr/bin/env python3
"""V4-PROD judge + scorer negative self-test (lane m1b-v4-prod; CPU only, no GPU command).

  test_v4_judge.py --work W --out judge_selftest.json --commit SHA [--mode M --twin T --exe EXE] [--score-only]

Judge negatives on the real attested cache (W/cache, W/v4_bands.json, W/runs, W/scene.json) and scorer negatives on copies of
the gate's own work directory (large files hard-linked, never written; a synthetic selftest receipt exists only in the copy):
E23 (duplicate key, 1e309, NaN, Infinity, missing case, timeout rc 124, gpu command, dirty tree, gpu mode without a candidate)
and every Sol r1 probe (Class A #1: documents without raw runs / cache, receipts of another commit, bare done/ markers,
rc 124 followed by a duplicate rc 0 line, a run.json with rc 124 + norm_end false; #2: A3 breaker rows removed, forced /
scene documents missing, empty mutant detail, unattested anchor with a declared missing stratum, spec64_breaker deleted from
the npz -- each also on a RESEALED, self-consistent forged work dir; #4: 1/17 history, MAT removed from both sides, forced
count; #5: empty cold map, omitted edge -h, edge -h at maxiter, unconverged ref64 / cold, mask mismatch, signed DIR seam).
r2 (Sol Pass-2 delta): Haringvliet's console.log stop 18 -> 17 without resealing (scorer FAIL; the shell's exact `verify` and
`runok` commands reject the step receipt and the run seal); mask_branch.serial32 removed from the Canairy parent / nest
Layer-1 documents; the A3 breaker Hs band x 1e4 in v4_bands.json (with SHA256SUMS / cache_check re-hashed); a forced fma
document reporting 19 iterations and FAIL; scene.json K 3 -> 1 with only 2 cold runs (judge AND scorer); serial edge -h
removed from scene.json while the old Layer-3 documents stay -- each plain AND resealed.
r3 (Sol Pass-3 #1): the LIVE oracle attestation is edited in place (exact original bytes + mode + mtime restored in a
finally, SIGTERM -> SystemExit so the restore runs): ref64.fingerprint flags -> -O2 (Sol's probe), serial.fingerprint flags
-> -O2, fma.fingerprint compiler line, ref64.build.log appended, cmake/oracle_pin.txt comment added and its exe_sha256
flipped -> the shell's exact `verify --step oracles` rejects it AND the scorer FAILs c0 with `oracles` invalid; the
semantically wrong edits also cannot be resealed (`write --step oracles` refuses); after the restore the receipt verifies.
r4 (Sol Pass-4, duplicate_flags): ONE strict `key: value` parser (v4lib.parse_kv_strict) in v4_receipt.py, build_ref64_cache.py
and the shell's pin check; unit negatives (duplicate key, same-value duplicate, no ':', empty key, NUL, 0x01, 0x7f, 0xff, C1,
stray CR) and live probes: ref64 `flags: -O2` appended after the real flags line (Sol), serial duplicate exe_sha256, pin
duplicate flags, ref64 malformed line, serial NUL, pin 0xff, fma control byte -> shell verify + scorer reject, `write
--step oracles` refuses, a forged digest-updated oracles receipt still fails verify + scorer, and the cache builder's
attest() refuses every anchor.
xhost (lane m2-cp2-v4-xhost, FINDINGS E16): xhost_unit() proves the host attestation on synthetic roots (controls
exact_elf_pin + cross_host_bitexact_hotfiles; negatives for every fingerprint key, every band field, every case.json reference
output, a non-exact ELF under exact_elf_pin); the scorer family edits cache_check.json's mode / detail, a serial reference
output and a rebuilt host ELF (plain + resealed).  Without --work only the work-dir independent units run:
  python3 -W ignore tests/v4_prod/test_v4_judge.py
Every negative must give the stated verdict; every control must PASS.
"""
import re
import argparse
import contextlib
import signal
import copy
import json
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v4lib as L  # noqa: E402
import v4_judge as J  # noqa: E402
import v4_receipt as RC  # noqa: E402
import build_ref64_cache as BRC  # noqa: E402

checks = []
LIVE_ROOT = L.ROOT          # r1 (Fable R5): the checkout; probes edit only a mirror root (_mirror_root), never these files


def check(name, ok, detail=""):
    checks.append({"check": name, "ok": bool(ok), "detail": str(detail)[:300]})
    print(f"  [{'ok' if ok else 'NOT OK'}] {name} {'' if ok else detail}")


def judge_negatives(W):
    bands = L.load_strict(os.path.join(W, "v4_bands.json"))
    cache = os.path.join(W, "cache")
    man = L.load_strict(J.MAN_PATH)
    d = os.path.join(W, "runs", "haringvliet01-serial")
    h = L.hot(os.path.join(d, "swg_final.hot"))
    ctl = J.layer1(bands, cache, "A3_crossing_swell_dia_triads", h, 18, man)
    check("control: layer1 serial32 candidate PASS", ctl["verdict"] == "PASS", ctl.get("failed"))
    g = dict(h)
    g["ac2"] = (np.asarray(h["ac2"], np.float64) * (1 + 1e-3)).astype(np.float32)
    r = J.layer1(bands, cache, "A3_crossing_swell_dia_triads", g, 18, man)
    check("negative: AC2 scaled by 1+1e-3 FAILs hs / m0 / action", r["verdict"] == "FAIL" and {"hs", "m0", "action"} <= set(r["failed"]), r["failed"])
    g = dict(h)
    a = np.array(h["ac2"], copy=True)
    z = np.flatnonzero(L.integrate(h)["m0"] == 0)
    if z.size:
        a[0, 0, z[0]] = np.float32(1e-30)
        g["ac2"] = a
        r = J.layer1(bands, cache, "A3_crossing_swell_dia_triads", g, 18, man)
        check("negative: energy at one serial32 zero-energy point FAILs zero_energy_mask",
              r["verdict"] == "FAIL" and "zero_energy_mask" in r["failed"], r["failed"])
    else:
        check("negative: zero-energy point available", False, "no zero-energy point in the anchor")
    g = dict(h)
    g["ix"] = h["ix"].copy()
    g["ix"][0] += 1
    r = J.layer1(bands, cache, "A3_crossing_swell_dia_triads", g, 18, man)
    check("negative: candidate point set differs -> FAIL", r["verdict"] == "FAIL", r["verdict"])
    m2 = copy.deepcopy(man)
    for an in m2["anchors"]:
        if an["id"] == "A1_long_fetch_wind":
            an["required_strata"] = an["required_strata"] + ["breaker"]
    h1 = L.hot(os.path.join(W, "runs", "m1b_wind_cap-serial", "swg_final.hot"))
    r = J.layer1(bands, cache, "A1_long_fetch_wind", h1, 15, m2)
    check("negative: a required stratum that is empty -> INCOMPLETE", r["verdict"] == "INCOMPLETE", r["verdict"])
    r = J.layer1(bands, cache, "A9_unknown", h1, 15, man)
    check("negative: an anchor without cache -> INCOMPLETE", r["verdict"] == "INCOMPLETE", r["verdict"])
    acc, it = L.accuracy_log(d)
    r = J.layer2(d, d, "haringvliet01", accuracy=(acc + [list(acc[-1])] * 3, it + 3), swgcmp=False)   # complete trace, 3 more its
    check("negative: non-marginal stop-iteration flip (+3) FAILs convergence", r["verdict"] == "FAIL" and "convergence" in r["failed"], r["failed"])
    r = J.layer2(d, d, "haringvliet01", accuracy=([[x[0], x[1] + 0.5] for x in acc], it), swgcmp=False)
    check("negative: a different required percentage (another NPNTS) FAILs accuracy_history",
          r["verdict"] == "FAIL" and "accuracy_history" in r["failed"], r["failed"])
    r = J.layer2(d, d, "haringvliet01", swgcmp=False)
    check("control: layer2 identity PASS and deferred [U] rows listed, not hidden",
          r["verdict"] == "PASS" and r["verdict_with_deferred"] == "INCOMPLETE", (r["verdict"], r["verdict_with_deferred"]))
    sp = os.path.join(W, "scene.json")
    if os.path.exists(sp):
        sc = L.load_strict(sp)
        s2 = copy.deepcopy(sc)
        for rr in s2["variants"]["serial"]["runs"].values():
            rr["maxiter"] = True
        r = J.layer3(s2, "serial")
        check("negative: every run stopped at maxiter -> no gradient evidence (INCOMPLETE, never PASS)",
              r["verdict"] == "INCOMPLETE" and any(x["id"] == "perturbation_census" and x["verdict"] == "INCOMPLETE" for x in r["rows"]),
              r["verdict"])
        s3 = copy.deepcopy(sc)
        s3["cold_rescore"] = {"serial": {k: dict(v, loss=v["loss"] + 1e-9) for k, v in (sc.get("cold_rescore", {}).get("serial") or {}).items()}}
        r = J.layer3(s3, "serial")
        check("negative: a cold re-score that does not reproduce the scored loss FAILs cold_rescore", "cold_rescore" in r["failed"], r["failed"])
        r = J.layer3(sc, "serial")
        check("control: layer3 serial candidate PASS on the genuine scene", r["verdict"] == "PASS", [(x["id"], x["verdict"]) for x in r["rows"]])
        # Sol r1 Class A #5 probes (candidate = a copy of serial): empty cold map, omitted edge -h, edge -h at maxiter
        def cand_scene(edit):
            d_ = copy.deepcopy(sc)
            d_["variants"]["candidate"] = copy.deepcopy(d_["variants"]["serial"])
            d_["cold_rescore"]["candidate"] = copy.deepcopy(d_["cold_rescore"].get("serial") or {})
            edit(d_)
            return J.layer3(d_, "candidate")
        r = cand_scene(lambda d_: None)
        check("control: layer3 candidate = copy of serial PASS", r["verdict"] == "PASS", r["verdict"])
        r = cand_scene(lambda d_: d_["cold_rescore"].update(candidate={}))
        check("negative (Sol r1 #5): empty candidate cold map -> not PASS", r["verdict"] in ("FAIL", "INCOMPLETE"), r["verdict"])
        r = cand_scene(lambda d_: d_["variants"]["candidate"]["runs"].pop(f"edge-{sc['h']}"))
        check("negative (Sol r1 #5): omitted edge -h -> not PASS", r["verdict"] in ("FAIL", "INCOMPLETE"), r["verdict"])
        r = cand_scene(lambda d_: d_["variants"]["candidate"]["runs"][f"edge-{sc['h']}"].update(maxiter=True, converged=False))
        check("negative (Sol r1 #5): edge -h at maxiter -> not PASS", r["verdict"] in ("FAIL", "INCOMPLETE"), r["verdict"])
        r = cand_scene(lambda d_: d_["variants"]["ref64"]["runs"]["base"].update(maxiter=True, converged=False))
        check("negative (Sol r1 #5): an unconverged ref64 base run -> not PASS", r["verdict"] in ("FAIL", "INCOMPLETE"), r["verdict"])
        k1 = next(iter(r_ for r_ in sc["cold_rescore"].get("serial", {})), None)
        r = cand_scene(lambda d_: d_["cold_rescore"]["candidate"][k1].update(converged=False) if k1 else None)
        check("negative (Sol r1 #5): an unconverged cold re-score -> not PASS", k1 is not None and r["verdict"] in ("FAIL", "INCOMPLETE"), r["verdict"])
        r = cand_scene(lambda d_: d_["variants"]["candidate"]["runs"]["base"].update(dry_ids=d_["variants"]["candidate"]["runs"]["base"]["dry_ids"][1:]))
        check("negative (Sol r1 #5): a candidate dry mask that differs from serial32 FAILs wetdry_transitions",
              r["verdict"] == "FAIL" and "wetdry_transitions" in r["failed"], r["failed"])
        zz = next((k for k, v in sc["variants"]["serial"]["runs"].items() if v["zero_energy_ids"]), None)
        r = cand_scene(lambda d_: d_["variants"]["candidate"]["runs"][zz].update(zero_energy_ids=d_["variants"]["candidate"]["runs"][zz]["zero_energy_ids"][1:]))
        check("negative: energy at one serial32 zero-energy scene cell FAILs wetdry_transitions", zz is not None and "wetdry_transitions" in r["failed"], r["failed"])
        # r2 (Sol Pass-2 #5a): a scene declaring K = 1 with only 2 cold runs is never PASS in the judge (K is preregistered)
        s4 = copy.deepcopy(sc)
        s4["finalist_k"] = 1
        for v_ in list(s4.get("cold_rescore", {})):
            s4["cold_rescore"][v_] = dict(list(s4["cold_rescore"][v_].items())[:2])
        r = J.layer3(s4, "serial")
        check("negative (Sol Pass-2 #5): scene K 3 -> 1 with 2 cold runs -> judge not PASS (scene_registration FAIL, cold INCOMPLETE)",
              r["verdict"] in ("FAIL", "INCOMPLETE") and any(x["id"] == "scene_registration" and x["verdict"] == "FAIL" for x in r["rows"])
              and any(x["id"] == "cold_rescore" and x["verdict"] == "INCOMPLETE" for x in r["rows"]), [(x["id"], x["verdict"]) for x in r["rows"]])
    check("control: DIR differences are signed circular across 0/360 (1 deg - 359 deg = +2 deg)",
          J._sdiff("dir", 1.0, 359.0) == 2.0 and J._sdiff("dir", 359.0, 1.0) == -2.0 and J._sdiff("hs", 1.0, 359.0) == -358.0, "sdiff")
    # Sol r1 Class A #2: a missing transect array in the cache is INCOMPLETE (never skipped)
    td = tempfile.mkdtemp(prefix="v4npz_", dir=os.path.dirname(os.path.abspath(W)))
    try:
        z = np.load(os.path.join(cache, "A3_crossing_swell_dia_triads.npz"), allow_pickle=False)
        np.savez(os.path.join(td, "A3_crossing_swell_dia_triads.npz"), **{k: z[k] for k in z.files if k != "spec64_breaker"})
        r = J.layer1(bands, td, "A3_crossing_swell_dia_triads", h, 18, man)
        check("negative (Sol r1 #2): spec64_breaker deleted from the A3 npz -> INCOMPLETE, never PASS",
              r["verdict"] == "INCOMPLETE" and any(x["id"] == "breaker.action_bin" and x["verdict"] == "INCOMPLETE" for x in r["rows"]), r["verdict"])
    finally:
        shutil.rmtree(td, ignore_errors=True)
    # Sol r1 Class A #4: partial history, MAT removed from both sides, forced iteration count
    r = J.layer2(d, d, "haringvliet01", accuracy=(acc[:1], it), swgcmp=False)
    check("negative (Sol r1 #4): a 1/17 accuracy history with the same stop -> INCOMPLETE, never PASS",
          r["verdict"] in ("INCOMPLETE", "FAIL") and r["verdict"] != "PASS", r["verdict"])
    td = tempfile.mkdtemp(prefix="v4nomat_", dir=os.path.dirname(os.path.abspath(W)))
    try:
        dd = os.path.join(td, "run")
        os.makedirs(dd)
        for f in os.listdir(d):
            if not f.endswith(".mat") and os.path.isfile(os.path.join(d, f)):
                os.link(os.path.join(d, f), os.path.join(dd, f))
        r = J.layer2(dd, dd, "haringvliet01", swgcmp=True)
        check("negative (Sol r1 #4): the registered MAT removed from BOTH sides -> INCOMPLETE, never PASS",
              r["verdict"] == "INCOMPLETE" and any(x["id"] == "mat_census" and x["verdict"] == "INCOMPLETE" for x in r["rows"]), r["verdict"])
    finally:
        shutil.rmtree(td, ignore_errors=True)
    r = J.layer2(d, d, "haringvliet01", swgcmp=False, forced=19)
    check("negative (Sol r1 #4): a run that is not exactly the registered forced count FAILs forced_iterations",
          r["verdict"] == "FAIL" and any(x["id"] == "forced_iterations" and x["verdict"] == "FAIL" for x in r["rows"]), r["verdict"])
    r = J.layer2(d, d, "haringvliet01", swgcmp=False, forced=18)
    check("control: the free haringvliet01 serial run has exactly 18 iterations (forced_iterations PASS at 18)",
          any(x["id"] == "forced_iterations" and x["verdict"] == "PASS" for x in r["rows"]), r["verdict"])
    m3 = copy.deepcopy(man)
    m3["layer2"]["census"]["haringvliet01"]["rows"].append("frabre_branch")
    r = J.layer2(d, d, "haringvliet01", man=m3, swgcmp=False)
    check("negative: a registered census row that is not produced -> INCOMPLETE", r["verdict"] == "INCOMPLETE", r["verdict"])
    # mask-branch amplitude (Sol decision 'Mask branch'): AC2 x 1e4 at a positive serial32 mask-branch point FAILs
    hp = os.path.join(W, "runs", "canairy_parent-serial", "swg_final.hot")
    zb = np.load(os.path.join(cache, "A4_spherical_parent.npz"), allow_pickle=False)["mask_branch"]
    if os.path.exists(hp) and zb.size:
        hh = L.hot(hp)
        m0p = L.integrate(hh)["m0"]
        pts = [i for i in zb if m0p[i] > 0]
        g = dict(hh)
        a2 = np.array(hh["ac2"], copy=True)
        a2[:, :, pts[0]] *= np.float32(1e4)
        g["ac2"] = a2
        r = J.layer1(bands, cache, "A4_spherical_parent", g, None, man)
        check("negative (Sol decision): AC2 x 1e4 at a serial32-energetic mask-branch point FAILs mask_branch",
              r["verdict"] == "FAIL" and "mask_branch" in r["failed"], r["failed"])
    else:
        check("negative: a positive mask-branch point is available on A4 parent", False, "no mask branch point")
    hn = os.path.join(W, "runs", "canairy_nest-serial", "swg_final.hot")
    if os.path.exists(hn):
        r = J.layer1(bands, cache, "A4_spherical_nest", L.hot(hn), None, man)
        mr = [x for x in r["rows"] if x["id"] == "mask_branch.serial32"]
        check("control (r2): the nest (16 branch points, none with serial32 energy) carries a PASSing mask_branch.serial32 row",
              r["verdict"] == "PASS" and len(mr) == 1 and mr[0]["verdict"] == "PASS" and mr[0]["n_branch"] == 16 and mr[0]["n"] == 0, mr)
    else:
        check("control (r2): canairy_nest serial run available", False, hn)


def _scaled_hotfile(src, dst, f):
    """Copy of an unformatted REAL*4 hotfile with every spectrum record (the only records of mdc*msc*4 bytes) scaled by f."""
    h = L.read_hotfile(src)
    n_spec = h["mdc"] * h["msc"] * 4
    b, o, out = open(src, "rb").read(), 0, bytearray()
    while o < len(b):
        n = int.from_bytes(b[o:o + 4], "little", signed=True)
        pay = b[o + 4:o + 4 + n]
        if n == n_spec:
            pay = (np.frombuffer(pay, "<f4").astype(np.float64) * f).astype("<f4").tobytes()
        out += b[o:o + 4] + pay + b[o + 4 + n:o + 8 + n]
        o += 8 + n
    open(dst, "wb").write(bytes(out))


def rotation_negatives(W, twin="fma"):
    """lane m1b-f1-v4-ratify: the rotation-invariance judge (v4_rot.py) on the gate's own serial32 rotation runs: the identity
    control PASSes; a corrupted quadrant (Hsig / AC2 x 1.02 in one quadrant), swapped axes (a transpose instead of the rigid
    rotation), a missing rotation deck, a missing direction roll, a tampered 0-degree companion, a tampered deck registration
    and a biased candidate MAT must FAIL or be INCOMPLETE -- never PASS."""
    import v4_rot as RT
    runs = os.path.join(W, "runs")
    man = L.load_strict(J.MAN_PATH)
    rot = man["rotation"]
    ctl = RT.judge(runs, "serial", runs, man)
    ids = [r["id"] for r in ctl["rows"]]
    check("control (rot): serial32 rotation identity PASS with every expected row once",
          ctl["verdict"] == "PASS" and set(ids) == RT.expected_ids("serial") and len(ids) == len(set(ids)), (ctl["verdict"], ctl["failed"]))
    R = RT.Runs(runs, "serial", rot)
    m90, h90, m0, h0 = dict(R.mat("lin", "90")), dict(R.hot("lin", "90")), R.mat("lin", "0"), R.hot("lin", "0")

    def rows(d):
        return {r["id"]: r for r in d["rows"]}

    def lin_failed(d, rid="lin_invariance.90"):
        return set(rows(d).get(rid, {}).get("failed") or [])
    # corrupted 90-degree quadrant bias (MAT Hsig and hotfile AC2 of one quadrant scaled by 1.02)
    q = dict(m90)
    a = np.array(q["Hsig"], np.float64, copy=True)
    a[: a.shape[0] // 2, : a.shape[1] // 2] *= 1.02
    q["Hsig"] = a
    d = RT.judge(runs, "serial", runs, man, override={("lin", "90"): {"mat": q}})
    check("negative (rot): 90-deg Hsig quadrant bias x1.02 -> lin_invariance.90 FAIL (Hsig)",
          d["verdict"] == "FAIL" and "Hsig" in lin_failed(d) and "lin_invariance.90" in d["failed"], (d["verdict"], d["failed"], lin_failed(d)))
    hq = dict(h90)
    ac = np.array(h90["ac2"], np.float32, copy=True)
    sel = (h90["ix"] <= h90["mxc"] // 2) & (h90["iy"] <= h90["myc"] // 2)
    ac[:, :, sel] *= np.float32(1.02)
    hq["ac2"] = ac
    d = RT.judge(runs, "serial", runs, man, override={("lin", "90"): {"hot": hq}})
    check("negative (rot): 90-deg AC2 quadrant bias x1.02 -> lin_invariance.90 FAIL (hot.AC2_rel)",
          d["verdict"] == "FAIL" and "hot.AC2_rel" in lin_failed(d), (d["verdict"], d["failed"], lin_failed(d)))
    # swapped axes: the 90-degree candidate is the 0-degree field transposed (x <-> y mirror, not a rotation)
    sw = {f: (np.asarray(m0[f]).T if np.ndim(m0[f]) == 2 else m0[f]) for f in m0}
    sw["Xp"], sw["Yp"] = np.asarray(m0["Yp"]).T, np.asarray(m0["Xp"]).T
    hs = dict(h0, ix=h0["iy"], iy=h0["ix"], mxc=h0["myc"], myc=h0["mxc"])
    d = RT.judge(runs, "serial", runs, man, override={("lin", "90"): {"mat": sw, "hot": hs}})
    check("negative (rot): swapped axes (transpose instead of rotation) -> geometry.lin90 FAIL",
          d["verdict"] == "FAIL" and "geometry.lin90" in d["failed"], (d["verdict"], d["failed"]))
    # missing rotation deck (both 180-degree runs absent)
    d = RT.judge(runs, "serial", runs, man, drop={("full", "180"), ("lin", "180")})
    check("negative (rot): missing 180-deg rotation runs -> INCOMPLETE with census row",
          d["verdict"] == "INCOMPLETE" and "census" in rows(d) and not any(r["verdict"] == "PASS" for i, r in rows(d).items() if "180" in i),
          (d["verdict"], [i for i, r in rows(d).items() if "180" in i and r["verdict"] == "PASS"]))
    d = RT.judge(runs, twin, runs, man, drop={("lin", "90")})
    check(f"negative (rot): missing {twin} lin90 run -> INCOMPLETE (twin document)", d["verdict"] in ("INCOMPLETE", "FAIL")
          and rows(d).get("lin_invariance.90", {}).get("verdict") == "INCOMPLETE", d["verdict"])
    # no direction roll: spatially rotated but directions not turned (AC2 un-rolled by 9 bins, Dir - 90)
    hn = dict(h90, ac2=np.roll(np.asarray(h90["ac2"]), -RT.MDC_SHIFT_PER_K, axis=0))
    mn = dict(m90, Dir=(np.asarray(m90["Dir"], np.float64) - 90.0) % 360.0)
    d = RT.judge(runs, "serial", runs, man, override={("lin", "90"): {"mat": mn, "hot": hn}})
    check("negative (rot): missing direction roll -> lin_invariance.90 FAIL (Dir and hot.AC2_rel)",
          d["verdict"] == "FAIL" and {"Dir", "hot.AC2_rel"} <= lin_failed(d), (d["verdict"], lin_failed(d)))
    # tampered 0-degree companion (its hotfile is no longer the base case's pinned reference)
    d = RT.judge(runs, "serial", runs, man, override={("full", "0"): {"hot_sha256": "0" * 64}})
    check("negative (rot): tampered 0-deg companion hotfile -> companion_solve_identity FAIL",
          d["verdict"] == "FAIL" and "companion_solve_identity" in d["failed"], (d["verdict"], d["failed"]))
    # tampered deck registration: run.json deck_edit no longer matches the manifest's registered deck SHA-256
    m2 = copy.deepcopy(man)
    m2["rotation"]["families"]["lin"]["decks"]["90"]["deck_sha256"] = "0" * 64
    d = RT.judge(runs, "serial", runs, m2)
    check("negative (rot): deck registration SHA-256 tampered -> f1_state.lin90 FAIL",
          d["verdict"] == "FAIL" and "f1_state.lin90" in d["failed"], (d["verdict"], d["failed"]))
    # a candidate whose state is biased at EVERY orientation alike keeps the invariance rows green: the per-orientation
    # comparison with serial32 (f1_state, registered hot.AC2 row) must catch it (MAT F1 of the rotation decks is deferred:
    # swgcmp has no case binding / exception masks for them, manager DECISION)
    Rt = RT.Runs(runs, "serial", rot)
    ov, tmp = {}, tempfile.mkdtemp(prefix="v4rot_", dir=os.path.dirname(os.path.abspath(W)))
    try:
        for fam in RT.FAMS:
            for deg in RT.DEGS:
                hp = os.path.join(tmp, f"{fam}{deg}.hot")
                _scaled_hotfile(os.path.join(Rt.dir(fam, deg), "swg_final.hot"), hp, 1.01)
                ov[(fam, deg)] = {"hot": L.hot(hp), "hot_path": hp}
        # candidate = the serial32 runs with every spectrum x1.01 (serial_runs given as a distinct path: an independent reference)
        d = RT.judge(runs, "serial", os.path.join(runs, ""), man, override=ov)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    inv = [i for i, r in rows(d).items() if i.startswith("lin_invariance") and r["verdict"] != "PASS"]
    f1 = [i for i in d["failed"] if i.startswith("f1_state.") and rows(d)[i].get("fail_reasons")]
    check("negative (rot): serial32 AC2 x1.01 at every orientation -> invariance blind, f1_state FAIL (comparator) at all 6",
          d["verdict"] == "FAIL" and not inv and len(f1) == 6, (d["verdict"], inv, f1))
    d = RT.judge(runs, "serial", runs, man, layer2=False)
    check("negative (rot): a document without its layer2 / f1_state rows -> INCOMPLETE (row census)",
          d["verdict"] == "INCOMPLETE" and "row_census" in rows(d), d["verdict"])
    rc = subprocess.run([sys.executable, os.path.join(L.HERE, "v4_rot.py"), "gen", "--check"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode
    check("control (rot): committed rotation decks regenerate byte-identically (v4_rot.py gen --check)", rc == 0, rc)


CTX = {}


def score(W, out, extra=()):
    cmd = [sys.executable, os.path.join(L.HERE, "v4_score.py"), "--work", W, "--mode", CTX["mode"], "--commit", CTX["commit"],
           "--dirty", "0", "--gpu-commands", "0", "--twin", CTX["twin"], "--exe", CTX["exe"], "--out", out] + list(extra)
    rc = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode
    try:
        return rc, L.load_strict(out)
    except Exception as e:                                              # noqa: BLE001
        return rc, {"verdict": f"unreadable {e}"}


def _copy(src, dst):
    """Large files are hard-linked (read only in this test: every edit below replaces the directory entry, never the inode),
    small documents are copied."""
    if os.path.getsize(src) > (256 << 10):
        os.link(src, dst)
    else:
        shutil.copy2(src, dst)


def _replace(p, data, binary=False):
    os.remove(p)                                                        # break a hard link before writing
    with open(p, "wb" if binary else "w") as f:
        f.write(data)


def _flip_first_byte(rel):
    def f(w):
        p = os.path.join(w, rel)
        b = bytearray(open(p, "rb").read())
        b[0] ^= 1
        _replace(p, bytes(b), binary=True)
    return f


def reseal(w):
    """Rewrite every receipt of a copied work dir (a forged but self-consistent work dir): the census must still reject it."""
    for s_ in RC.STEPS:
        RC.write(w, s_, CTX["commit"], CTX["mode"], CTX["twin"], CTX["exe"], 0)


def scorer_negatives(W):
    tmp = tempfile.mkdtemp(prefix="v4score_", dir=os.path.dirname(os.path.abspath(W)))
    try:
        base = os.path.join(tmp, "base")
        shutil.copytree(W, base, copy_function=_copy, ignore=shutil.ignore_patterns("logs", "gate.json", "*.tmp"))   # r2: scene/ is bound
        # the self-test is the running step: a synthetic selftest document + receipt exist only in this copy
        L.dump({"verdict": "PASS", "n_checks": 1, "n_failed": 0, "checks": [{"check": "synthetic", "ok": True}]},
               os.path.join(base, "judge_selftest.json"))
        sp = os.path.join(base, "steps.tsv")
        lines = [ln for ln in open(sp) if not ln.startswith("selftest\t")]
        _replace(sp, "".join(lines) + "selftest\t0\t0\n")
        rc_, why = RC.write(base, "selftest", CTX["commit"], CTX["mode"], CTX["twin"], CTX["exe"], 0)
        check("control: synthetic selftest receipt written in the copy", rc_ == 0, why)
        rc, d = score(base, os.path.join(tmp, "g0.json"))
        check("control: scorer on the gate's own documents PASS", rc == 0 and d["verdict"] == "PASS",
              (rc, d.get("verdict"), d.get("criteria"), d.get("receipts_invalid"), d.get("incomplete", [])[:3]))

        def variant(name, edit, want, extra=(), resealed=False):
            w = os.path.join(tmp, name)
            shutil.copytree(base, w, copy_function=_copy)
            edit(w)
            if resealed:
                reseal(w)
            rc, d = score(w, os.path.join(tmp, name + ".json"), extra)
            ok = (d["verdict"] in want if isinstance(want, tuple) else d["verdict"] == want) and rc != 0
            check(f"negative: {name} -> {want}", ok, (rc, d.get("verdict"), d.get("json_errors"), d.get("incomplete", [])[:2],
                                                      {k: v for k, v in (d.get("criteria") or {}).items() if not v}))
            shutil.rmtree(w, ignore_errors=True)

        def text_edit(rel, old, new):
            def f(w):
                p = os.path.join(w, rel)
                s = open(p).read()
                assert old in s, (rel, old)
                _replace(p, s.replace(old, new, 1))
            return f

        def json_edit(rel, fn):
            def f(w):
                p = os.path.join(w, rel)
                d = L.load_strict(p)
                fn(d)
                _replace(p, json.dumps(d, allow_nan=False))
            return f
        variant("duplicate_key_mutants", text_edit("mutants.json", '"verdict": "PASS"', '"verdict": "FAIL", "verdict": "PASS"'), "FAIL")
        l1f = sorted(os.listdir(os.path.join(base, "l1")))[0]
        variant("1e309_in_layer1", text_edit(f"l1/{l1f}", '"band": ', '"band": 1e309, "band_": '), "FAIL")
        variant("NaN_in_bands", text_edit("v4_bands.json", '"band": ', '"band": NaN, "band_": '), "FAIL")
        variant("Infinity_in_cache_check", text_edit("cache_check.json", "{", '{"x": Infinity, '), "FAIL")
        l2f = sorted(os.listdir(os.path.join(base, "l2")))[0]
        variant("missing_layer2_case", lambda w: os.remove(os.path.join(w, "l2", l2f)), ("FAIL", "INCOMPLETE"))
        variant("missing_layer2_case_resealed", lambda w: os.remove(os.path.join(w, "l2", l2f)), "INCOMPLETE", resealed=True)
        variant("timeout_rc124_step", text_edit("steps.tsv", "layer2\t0\t", "layer2\t124\t"), "FAIL")
        # lane m1b-f1-v4-ratify: rotation identity control in c3
        variant("rot_serial_missing_resealed", lambda w: os.remove(os.path.join(w, "rot", "serial.json")), ("FAIL", "INCOMPLETE"), resealed=True)
        variant("rot_serial_control_FAIL_resealed", json_edit("rot/serial.json", lambda d: d.update(verdict="FAIL")), "FAIL", resealed=True)
        variant("rot_serial_row_FAIL_resealed", json_edit("rot/serial.json", lambda d: d["rows"][-1].update(verdict="FAIL")), "FAIL", resealed=True)
        variant("rot_serial_lin_invariance_row_dropped_resealed", json_edit("rot/serial.json", lambda d: d.update(
            rows=[r for r in d["rows"] if r["id"] != "lin_invariance.90"])), ("FAIL", "INCOMPLETE"), resealed=True)
        # r1 (Neon Pass-1 A2): REPORT on a gated row, wrong variant, non-dict rows, duplicate rows -> c3 False (never a crash)
        variant("r1_rot_serial_lin_invariance_REPORT_resealed", json_edit("rot/serial.json", lambda d: [r.update(verdict="REPORT")
                for r in d["rows"] if r["id"] == "lin_invariance.90"]), "FAIL", resealed=True)
        variant("r1_rot_serial_variant_fma_resealed", json_edit("rot/serial.json", lambda d: d.update(variant="fma")), "FAIL", resealed=True)
        variant("r1_rot_serial_rows_int_resealed", json_edit("rot/serial.json", lambda d: d.update(rows=[1])), "FAIL", resealed=True)
        variant("r1_rot_serial_duplicate_row_resealed", json_edit("rot/serial.json", lambda d: d["rows"].append(dict(d["rows"][0]))),
                "FAIL", resealed=True)
        variant(f"r1_rot_{CTX['twin']}_rows_int_resealed", json_edit(f"rot/{CTX['twin']}.json", lambda d: d.update(rows=[1])), "FAIL", resealed=True)
        variant(f"rot_{CTX['twin']}_missing_resealed", lambda w: os.remove(os.path.join(w, "rot", f"{CTX['twin']}.json")), ("FAIL", "INCOMPLETE"), resealed=True)
        # xhost (lane m2-cp2-v4-xhost): the host attestation is re-derived by the scorer, never trusted from cache_check.json
        other = "cross_host_bitexact_hotfiles" if RC.oracle_attestation(L.load_strict(J.MAN_PATH))[0] == "exact_elf_pin" else "exact_elf_pin"
        for rs in (False, True):
            sfx = "_resealed" if rs else ""
            variant("xhost_cache_check_mode_claims_" + other + sfx, json_edit("cache_check.json", lambda d: d.update(host_attestation=other)), "FAIL", resealed=rs)
            variant("xhost_cache_check_mode_null" + sfx, json_edit("cache_check.json", lambda d: d.update(host_attestation=None)), "FAIL", resealed=rs)
            variant("xhost_cache_check_detail_bands_identical_flipped" + sfx, json_edit("cache_check.json", lambda d: d["host_attestation_detail"].update(
                bands_content_identical=not d["host_attestation_detail"]["bands_content_identical"])), "FAIL", resealed=rs)
            variant("xhost_serial_reference_output_haringvliet01_tab_1byte" + sfx, _flip_first_byte("runs/haringvliet01-serial/f31har01.tab"), "FAIL", resealed=rs)
            # a removed required run output cannot be re-receipted (missing receipt -> INCOMPLETE at best, never PASS)
            variant("xhost_serial_reference_output_canairy_nest_mat_missing" + sfx,
                    lambda w: os.remove(os.path.join(w, "runs", "canairy_nest-serial", "nest_20260320_06.mat")), ("FAIL", "INCOMPLETE"), resealed=rs)
            variant("xhost_serial_reference_output_canairy_nest_mat_1byte" + sfx, _flip_first_byte("runs/canairy_nest-serial/nest_20260320_06.mat"),
                    "FAIL", resealed=rs)
            variant("xhost_rebuilt_bands_ref64_exe_other_host" + sfx, json_edit("v4_bands.json", lambda d: d["anchors"]["A1_long_fetch_wind"]["attestation"].update(
                ref64_exe_sha256="5" * 64)), ("FAIL", "INCOMPLETE"), resealed=rs)
        variant("gpu_command_count_1", lambda w: None, "FAIL", ("--gpu-commands", "1"))
        variant("dirty_tree", lambda w: None, "FAIL", ("--dirty", "1"))
        variant("mutant_survived", text_edit("mutants.json", '"gradient_sign_flip": true', '"gradient_sign_flip": false'), "FAIL")
        # ---- Sol r1 Class A #1 (checkpoint reuse / status)
        variant("sol1_docs_without_raw_runs_or_cache", lambda w: [shutil.rmtree(os.path.join(w, x)) for x in ("runs", "cache")], "FAIL")
        variant("sol1_receipts_of_another_commit", lambda w: None, "FAIL", ("--commit", "0" * 40))
        variant("sol1_bare_done_markers_only", lambda w: (shutil.rmtree(os.path.join(w, "receipts")), os.makedirs(os.path.join(w, "done")),
                                                          [open(os.path.join(w, "done", s_), "w").close() for s_ in RC.STEPS]), "INCOMPLETE")
        variant("sol1_rc124_then_duplicate_rc0", lambda w: text_edit("steps.tsv", "layer2\t0\t", "layer2\t124\t")(w) or
                _replace(os.path.join(w, "steps.tsv"), open(os.path.join(w, "steps.tsv")).read() + "layer2\t0\t0\n"), "FAIL")
        rj = os.path.join("runs", "haringvliet01-fma", "run.json")
        variant("sol1_run_json_rc124_norm_end_false", json_edit(rj, lambda d: d.update(exit_code=124, norm_end=False)), "FAIL")
        variant("sol1_run_json_rc124_norm_end_false_resealed", json_edit(rj, lambda d: d.update(exit_code=124, norm_end=False)),
                ("FAIL", "INCOMPLETE"), resealed=True)
        # ---- Sol r1 Class A #2 (census), each also on a RESEALED (self-consistent forged) work dir
        an = "A3_crossing_swell_dia_triads"

        def drop_breaker(w):
            json_edit("v4_bands.json", lambda d: d["anchors"][an]["bands"].pop("breaker"))(w)
            for v in ("serial", "ref64", CTX["twin"]):
                json_edit(f"l1/{an}.{v}.json", lambda d: d.update(rows=[r for r in d["rows"] if not r["id"].startswith("breaker.")]))(w)
        for rs in (False, True):
            sfx = "_resealed" if rs else ""
            variant("sol2_A3_breaker_rows_removed" + sfx, drop_breaker, ("FAIL", "INCOMPLETE"), resealed=rs)
            variant("sol2_missing_forced_stopc" + sfx, lambda w: [os.remove(os.path.join(w, f)) for f in os.listdir(w) if f.startswith("l2_forced_")],
                    ("FAIL", "INCOMPLETE"), resealed=rs)
            variant("sol2_missing_scene" + sfx, lambda w: os.remove(os.path.join(w, "scene.json")), ("FAIL", "INCOMPLETE"), resealed=rs)
            variant("sol2_mutants_empty_detail" + sfx, json_edit("mutants.json", lambda d: d.update(mutants={})), ("FAIL", "INCOMPLETE"), resealed=rs)
            variant("sol2_anchor_unattested_upstream_missing" + sfx, json_edit("v4_bands.json", lambda d: d["anchors"]["A1_long_fetch_wind"].update(
                attestation={}, required_strata_missing=["upstream"])), ("FAIL", "INCOMPLETE"), resealed=rs)

            def drop_spec(w):
                p = os.path.join(w, "cache", an + ".npz")
                z = np.load(p, allow_pickle=False)
                arrs = {k: z[k] for k in z.files if k != "spec64_breaker"}
                os.remove(p)
                np.savez(p, **arrs)
            variant("sol2_spec64_breaker_deleted_from_npz" + sfx, drop_spec, ("FAIL", "INCOMPLETE"), resealed=rs)
            variant("sol2_ref64_share_below_1" + sfx, json_edit("v4_bands.json", lambda d: d["anchors"][an]["precision"]["ref64"].update(
                share_not_f32=0.75)), ("FAIL", "INCOMPLETE"), resealed=rs)
            variant("sol4_layer2_census_row_removed" + sfx, json_edit("l2/haringvliet01.serial.json", lambda d: d.update(
                rows=[r for r in d["rows"] if r["id"] != "f1:f31har01.mat"])), ("FAIL", "INCOMPLETE"), resealed=rs)
        # ---- r2: Sol Pass-2 delta probes
        con = os.path.join("runs", "haringvliet01-serial", "console.log")

        def console_17(w):
            p = os.path.join(w, con)
            t = open(p).read()
            t2, n = re.subn(r"iteration(\s+)18\b", r"iteration\g<1>17", t)   # every sweep line of the last iteration
            assert n, "no 'iteration 18' in the Haringvliet console.log"
            _replace(p, t2)
        w = os.path.join(tmp, "p2_console_probe")
        shutil.copytree(base, w, copy_function=_copy)
        console_17(w)
        _, it17 = L.accuracy_log(os.path.join(w, "runs", "haringvliet01-serial"))
        rv = subprocess.run([sys.executable, "-W", "ignore", os.path.join(L.HERE, "v4_receipt.py"), "verify", "--work", w, "--step", "layer2_runs",
                             "--commit", CTX["commit"], "--mode", CTX["mode"], "--twin", CTX["twin"], "--exe", CTX["exe"]],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode
        ro = subprocess.run([sys.executable, "-W", "ignore", os.path.join(L.HERE, "v4_receipt.py"), "runok", "--run",
                             os.path.join(w, "runs", "haringvliet01-serial")], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode
        ro0 = subprocess.run([sys.executable, "-W", "ignore", os.path.join(L.HERE, "v4_receipt.py"), "runok", "--run",
                              os.path.join(w, "runs", "haringvliet01-fma")], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode
        check("negative (Sol Pass-2 #1): console.log stop 18 -> 17 -> the shell's receipt verify of layer2_runs AND its run seal reject it "
              "(untouched run still sealed)", it17 == 17 and rv != 0 and ro != 0 and ro0 == 0, (it17, rv, ro, ro0))
        shutil.rmtree(w, ignore_errors=True)
        variant("p2_console_stop_18_to_17", console_17, "FAIL")
        pa, ne = "A4_spherical_parent", "A4_spherical_nest"
        A3 = "A3_crossing_swell_dia_triads"

        def band_x1e4(w):
            json_edit("v4_bands.json", lambda d: d["anchors"][A3]["bands"]["breaker"]["hs"].update(
                band=d["anchors"][A3]["bands"]["breaker"]["hs"]["band"] * 1e4))(w)
            hb = L.sha256(os.path.join(w, "v4_bands.json"))
            json_edit("cache/SHA256SUMS.json", lambda d: d.update(bands_sha256=hb))(w)
            json_edit("cache_check.json", lambda d: d.update(rebuilt_sha256=hb))(w)

        def forced19(w):
            def f(d):
                d["verdict"] = "FAIL"
                for r in d["rows"]:
                    if r["id"] == "forced_iterations":
                        r.update(candidate=19, verdict="FAIL")
                d["failed"] = sorted(set(d.get("failed", [])) | {"convergence"})
            json_edit(f"l2_forced_haringvliet01.{CTX['twin']}.json", f)(w)

        def scene_k1(w):
            def f(d):
                d["finalist_k"] = 1
                for v_ in list(d.get("cold_rescore", {})):
                    d["cold_rescore"][v_] = dict(list(d["cold_rescore"][v_].items())[:2])
            json_edit("scene.json", f)(w)
        for rs in (False, True):
            sfx = "_resealed" if rs else ""
            for an_ in (pa, ne):
                variant(f"p2_mask_branch_row_removed_{an_}" + sfx, json_edit(f"l1/{an_}.serial.json", lambda d: d.update(
                    rows=[r for r in d["rows"] if r["id"] != "mask_branch.serial32"])), ("FAIL", "INCOMPLETE"), resealed=rs)
            variant("p2_A3_breaker_hs_band_x1e4" + sfx, band_x1e4, ("FAIL", "INCOMPLETE"), resealed=rs)
            variant("p2_forced_fma_19_FAIL" + sfx, forced19, ("FAIL", "INCOMPLETE"), resealed=rs)
            variant("p2_scene_K1_two_cold_runs" + sfx, scene_k1, ("FAIL", "INCOMPLETE"), resealed=rs)
            variant("p2_scene_without_serial_edge_minus_h" + sfx, json_edit("scene.json", lambda d: d["variants"]["serial"]["runs"].pop(
                f"edge-{d['h']}")), ("FAIL", "INCOMPLETE"), resealed=rs)
        attest_probes(base, tmp)
        w = os.path.join(tmp, "gpu_no_candidate")
        shutil.copytree(base, w, copy_function=_copy)
        cmd = [sys.executable, os.path.join(L.HERE, "v4_score.py"), "--work", w, "--mode", "gpu", "--twin", "gpu", "--commit", CTX["commit"],
               "--dirty", "0", "--gpu-commands", "0", "--out", os.path.join(tmp, "gpu.json")]
        rc = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode
        d = L.load_strict(os.path.join(tmp, "gpu.json"))
        check("negative: gpu mode without candidate documents -> not PASS", rc != 0 and d["verdict"] in ("INCOMPLETE", "FAIL"), d["verdict"])
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _verify_oracles_shell(w):
    """The shell's exact resume predicate of the oracles step (scripts/gate_v4_prod.sh step -> v4_receipt.py verify)."""
    return subprocess.run([sys.executable, "-W", "ignore", os.path.join(L.HERE, "v4_receipt.py"), "verify", "--work", w, "--step", "oracles",
                           "--commit", CTX["commit"], "--mode", CTX["mode"], "--twin", CTX["twin"], "--exe", CTX["exe"]],
                          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode


def _checkout_snapshot():
    """r1 (Fable R5): bytes + mtime of every attestation file of the CHECKOUT (and the committed bands) + tracked git status."""
    files = {}
    for f in RC.ATTEST_FILES + ("tests/v4_prod/v4_bands.json", "tests/v4_prod/v4_manifest.json"):
        p_ = os.path.join(LIVE_ROOT, f)
        files[f] = (L.sha256(p_), os.stat(p_).st_mtime_ns) if os.path.exists(p_) else None
    try:
        gs = subprocess.run(["git", "-C", LIVE_ROOT, "status", "--porcelain", "--untracked-files=no"], capture_output=True,
                            text=True, timeout=120).stdout
    except (OSError, subprocess.SubprocessError):
        gs = None
    return files, gs


MIRROR_TREES = ("tests/v4_prod", "tests/tolerances", "tests/cases", "tools/swgcmp", "tools/swgio", "oracle/patches", "oracle/tools")


@contextlib.contextmanager
def _mirror_root(parent):
    """r1 (Fable R5): a private copy of everything the oracles receipt, the scorer and the cache builder read from the checkout
    (receipt code files, attestation files, oracle/build/*/swan.exe, v4_prod / tolerances / cases / tools trees) in a
    TemporaryDirectory; v4lib ROOT / HERE point at it for the duration (this process) and every subprocess runs the MIRROR's
    scripts (L.HERE), whose v4lib derives its ROOT from its own path.  Attestation probes edit the mirror only: a SIGKILL
    mid-probe leaves a stray temp dir, never a dirty tracked file."""
    with tempfile.TemporaryDirectory(prefix="v4mirror_", dir=parent) as M:
        R = LIVE_ROOT
        for t in MIRROR_TREES:
            if os.path.isdir(os.path.join(R, t)):
                shutil.copytree(os.path.join(R, t), os.path.join(M, t), symlinks=True, dirs_exist_ok=True,
                                ignore=shutil.ignore_patterns("__pycache__"))
        rels = {os.path.relpath(f, R) for f in RC.code_files()} | set(RC.ATTEST_FILES) | {"oracle/SHA256SUMS"}
        rels |= {f"oracle/build/{v}/swan.exe" for v in RC.ORACLE_VARIANTS}
        for rel in sorted(rels):
            src = os.path.join(R, rel)
            if os.path.isfile(src):
                os.makedirs(os.path.dirname(os.path.join(M, rel)), exist_ok=True)
                shutil.copy2(src, os.path.join(M, rel))
        old = (L.ROOT, L.HERE)
        L.ROOT, L.HERE = M, os.path.join(M, "tests", "v4_prod")
        try:
            yield M
        finally:
            L.ROOT, L.HERE = old


def mirror_unit():
    """r1 (Fable R5): the mirror root reproduces the checkout's receipt code hash and oracle attestation exactly, edits in it
    never reach the checkout, and v4lib ROOT / HERE are restored afterwards."""
    snap = _checkout_snapshot()
    live_sha = RC.code_sha()
    man = L.load_strict(J.MAN_PATH)
    live_att = RC.oracle_attestation(man)
    with _mirror_root(tempfile.gettempdir()) as M:
        check("control (R5): mirror root active (v4lib ROOT / HERE -> temp dir)", L.ROOT == M and L.HERE.startswith(M + os.sep), L.ROOT)
        check("control (R5): mirror code_sha == checkout code_sha (receipts of the checkout verify in the mirror)",
              RC.code_sha() == live_sha, (RC.code_sha()[:12], live_sha[:12]))
        check("control (R5): mirror oracle_attestation == checkout oracle_attestation", RC.oracle_attestation(man) == live_att)
        pin = os.path.join(M, "cmake", "oracle_pin.txt")
        with open(pin, "ab") as f:
            f.write(b"# \xff\n")
        check("negative (R5): an edited mirror pin is rejected in the mirror", RC.attest_errors(man) != [], RC.attest_errors(man)[:1])
        check("control (R5): mirror edit never reaches the checkout (attestation bytes + mtime, git status)",
              _checkout_snapshot() == snap)
    check("control (R5): v4lib ROOT / HERE restored to the checkout after the mirror", L.ROOT == LIVE_ROOT
          and L.HERE == os.path.join(LIVE_ROOT, "tests", "v4_prod"), (L.ROOT, L.HERE))


def attest_probes(base, tmp):
    """r1 (Fable R5): run the attestation probes on a mirror root only; the checkout stays byte-for-byte untouched."""
    snap = _checkout_snapshot()
    with _mirror_root(tmp):
        _attest_probes_in(base, tmp)
    check("control (R5): attestation probes left the checkout untouched (attestation bytes + mtime, tracked git status)",
          _checkout_snapshot() == snap)


def _attest_probes_in(base, tmp):
    """r3 (Sol Pass-3 #1): edits of the reference-build attestation without resealing must invalidate the oracles receipt
    in the shell's resume verify AND in the scorer (c0); semantically wrong attestation cannot be resealed.  r1 (Fable R5):
    runs inside _mirror_root -- L.ROOT is the mirror, never the checkout."""
    assert L.ROOT != LIVE_ROOT, "attestation probes must run on a mirror root"
    live = {f: os.path.join(L.ROOT, f) for f in RC.ATTEST_FILES}
    orig = {f: (open(p, "rb").read(), os.stat(p)) for f, p in live.items()}

    def put(f, data):
        p = live[f]
        tmpf = p + ".v4probe.tmp"
        with open(tmpf, "wb") as fh:
            fh.write(data)
        os.chmod(tmpf, orig[f][1].st_mode & 0o7777)
        os.replace(tmpf, p)

    def restore():
        for f, (data, st) in orig.items():
            if open(live[f], "rb").read() != data:
                put(f, data)
            os.utime(live[f], ns=(st.st_atime_ns, st.st_mtime_ns))

    def sub(f, old, new):
        def e():
            t = orig[f][0].decode()
            assert old in t, (f, old)
            put(f, t.replace(old, new, 1).encode())
        return e

    def flip_pin():
        t = orig["cmake/oracle_pin.txt"][0].decode()
        m = re.search(r"^exe_sha256: ([0-9a-f]{64})$", t, re.M)
        assert m, "no exe_sha256 in cmake/oracle_pin.txt"
        h = m.group(1)
        put("cmake/oracle_pin.txt", t.replace(h, h[:-1] + ("0" if h[-1] != "0" else "1"), 1).encode())
    def app(f, data):
        return lambda: put(f, orig[f][0] + data)

    def dup_line(f, key):
        def e():
            m = re.search(rb"^" + key + rb":[^\n]*\n", orig[f][0], re.M)
            assert m, (f, key)
            put(f, orig[f][0] + m.group(0))                             # exact same line again: a duplicate even with equal value
        return e
    probes = [  # (name, edit, semantic: cannot be resealed)
        ("ref64.fingerprint flags -> -O2 (Sol Pass-3 probe)",
         sub("oracle/build/ref64.fingerprint", "flags: -O -fdefault-real-8 -fdefault-double-8", "flags: -O2"), True),
        ("serial.fingerprint flags -> -O2", sub("oracle/build/serial.fingerprint", "flags: -O\n", "flags: -O2\n"), True),
        ("fma.fingerprint compiler line edited", sub("oracle/build/fma.fingerprint", "compiler: ", "compiler: edited "), False),
        ("ref64.build.log appended", lambda: put("oracle/build/ref64.build.log", orig["oracle/build/ref64.build.log"][0] + b"edited\n"), False),
        ("cmake/oracle_pin.txt comment added", lambda: put("cmake/oracle_pin.txt", orig["cmake/oracle_pin.txt"][0] + b"# edited\n"), False),
        ("cmake/oracle_pin.txt exe_sha256 flipped", flip_pin, True),
        # r4 (Sol Pass-4 duplicate_flags + strict-parser family): every one must be rejected by the ONE shared parser
        ("duplicate_flags: ref64.fingerprint `flags: -O2` appended after the real flags (Sol Pass-4)",
         app("oracle/build/ref64.fingerprint", b"flags: -O2\n"), True),
        ("serial.fingerprint duplicate exe_sha256 (same value)", dup_line("oracle/build/serial.fingerprint", b"exe_sha256"), True),
        ("cmake/oracle_pin.txt duplicate flags (same value)", dup_line("cmake/oracle_pin.txt", b"flags"), True),
        ("ref64.fingerprint malformed line without ':'", app("oracle/build/ref64.fingerprint", b"garbage line\n"), True),
        ("serial.fingerprint NUL byte", app("oracle/build/serial.fingerprint", b"note: a\x00b\n"), True),
        ("cmake/oracle_pin.txt invalid UTF-8 0xff (in a comment)", app("cmake/oracle_pin.txt", b"# \xff\n"), True),
        ("fma.fingerprint control byte 0x01", app("oracle/build/fma.fingerprint", b"note: \x01\n"), True),
    ]
    runs = os.path.join(base, "runs")
    man = L.load_strict(J.MAN_PATH)
    pin = man["reference"]["serial_exe_sha256"]

    def cache_errs():
        return {a["id"]: BRC.attest(runs, a, man, pin)[1] for a in man["anchors"]}
    ce = cache_errs()
    check("control (r4): build_ref64_cache attest() accepts every anchor on the live attestation", not any(ce.values()), ce)
    check("control (r3): the oracles receipt verifies on the live attestation", _verify_oracles_shell(base) == 0)
    try:
        for i, (name, edit, semantic) in enumerate(probes):
            restore()
            edit()
            rv = _verify_oracles_shell(base)
            rc, d = score(base, os.path.join(tmp, f"attest{i}.json"))
            inv = d.get("receipts_invalid") or {}
            ok = rv != 0 and rc != 0 and d.get("verdict") == "FAIL" and (d.get("criteria") or {}).get("c0_receipts") is False and "oracles" in inv
            check(f"negative (Sol Pass-3 #1): {name} without resealing -> shell verify of oracles AND scorer c0 reject it", ok,
                  (rv, rc, d.get("verdict"), sorted(inv)[:4]))
            if semantic:
                w = os.path.join(tmp, f"attest{i}_reseal")
                shutil.copytree(base, w, copy_function=_copy)
                rw, why = RC.write(w, "oracles", CTX["commit"], CTX["mode"], CTX["twin"], CTX["exe"], 0)
                check(f"negative (Sol Pass-3 #1): {name} cannot be resealed (write --step oracles refuses)",
                      rw != 0 and not os.path.exists(RC.receipt_path(w, "oracles")), (rw, why[:2]))
                shutil.rmtree(w, ignore_errors=True)
            if i >= 6:                                                  # r4 probes: forged digest + cache builder
                w = os.path.join(tmp, f"attest{i}_forged")
                shutil.copytree(base, w, copy_function=_copy)
                rp = RC.receipt_path(w, "oracles")
                r = L.load_strict(rp)
                _, shas = RC.check_outputs(w, "oracles", CTX["mode"], CTX["twin"], man)
                r["outputs_sha256"] = shas                              # digest updated to the edited files: only the attestation check is left
                _replace(rp, json.dumps(r, allow_nan=False))
                okv, verrs = RC.verify(w, "oracles", CTX["commit"], CTX["mode"], CTX["twin"], CTX["exe"])
                rc, d = score(w, os.path.join(tmp, f"attest{i}_forged.json"))
                check(f"negative (r4): {name} with a forged digest-updated oracles receipt -> verify AND scorer reject it",
                      not okv and any("attestation" in e for e in verrs) and rc != 0 and d.get("verdict") == "FAIL", (okv, verrs[:2], rc, d.get("verdict")))
                shutil.rmtree(w, ignore_errors=True)
                ce = cache_errs()
                want = "ref64" in name and "fingerprint" in name
                check(f"negative (r4): {name} -> build_ref64_cache attest() refuses every anchor" if want else
                      f"control (r4): {name} does not touch the cache builder's ref64 attestation (attest() unchanged)",
                      all(ce.values()) if want else not any(ce.values()), {k: v[:1] for k, v in ce.items()})
    finally:
        restore()
    same = all(open(live[f], "rb").read() == orig[f][0] for f in live)
    check("control (r3): mirror attestation restored byte for byte and the oracles receipt verifies again",
          same and _verify_oracles_shell(base) == 0, same)


def kv_parser_unit():
    """r4: the shared strict `key: value` parser (v4lib.parse_kv_strict) on synthetic files: controls parse, negatives raise."""
    d = tempfile.mkdtemp(prefix="v4kv_")
    good = b"# comment: with colon\n\n  # indented comment\nvariant: ref64\nflags: -O -fdefault-real-8 -fdefault-double-8\r\nempty:\n"
    cases = [("control: comments / blank / CRLF / empty value", good,
              {"variant": "ref64", "flags": "-O -fdefault-real-8 -fdefault-double-8", "empty": ""}),
             ("duplicate key (Sol duplicate_flags)", good + b"flags: -O2\n", None),
             ("duplicate key with the same value", good + b"variant: ref64\n", None),
             ("line without ':'", good + b"garbage\n", None),
             ("empty key", good + b" : x\n", None),
             ("NUL byte", good + b"x: a\x00\n", None),
             ("control byte 0x01", good + b"x: \x01\n", None),
             ("DEL 0x7f", good + b"x: \x7f\n", None),
             ("invalid UTF-8 0xff", good + b"x: \xff\n", None),
             ("invalid UTF-8 0xff inside a comment", b"# \xff\n" + good, None),
             ("C1 control U+0085", good + "x: \u0085\n".encode(), None),
             ("stray CR inside a line", good + b"x: a\rb\n", None)]
    try:
        for i, (name, data, want) in enumerate(cases):
            p = os.path.join(d, f"kv{i}")
            with open(p, "wb") as f:
                f.write(data)
            try:
                got, err = L.parse_kv_strict(p), None
            except ValueError as e:
                got, err = None, str(e)
            if want is None:
                check(f"negative (r4 parser): {name} -> ValueError", err is not None, got)
            else:
                check(f"{name} (r4 parser)", got == want, (got, err))
        try:
            L.parse_kv_strict(os.path.join(d, "missing"))
            check("negative (r4 parser): missing file -> error", False)
        except OSError:
            check("negative (r4 parser): missing file -> error", True)
    finally:
        shutil.rmtree(d, ignore_errors=True)


def gpu_unit():
    """lane m1b-v4-prod-gpu: synthetic (CPU only) negatives of the GPU candidate chain (tests/v4_prod/v4_gpu.py): per-run
    swg_run.jsonl attestation (strict profile, cpu backend, non_finite, NaN literal, no dispatch, no norm_end), static host
    attestation of a binary without libswg_host_prod.so, Layer-4a non-finite stress, Layer-4b slot-64 ROI / AC2 mismatch,
    NaN ROI, missing B = 65 result, and the GPU scorer with zero GPU commands or an unlogged (killed) GPU command."""
    import v4_gpu as GP
    d = tempfile.mkdtemp(prefix="v4gpu_")
    try:
        def run_dir(name, recs, norm_end=True, raw=None):
            r = os.path.join(d, name)
            os.makedirs(r)
            with open(os.path.join(r, "swg_run.jsonl"), "w") as f:
                f.write(raw if raw is not None else "".join(json.dumps(x) + "\n" for x in recs))
            if norm_end:
                open(os.path.join(r, "norm_end"), "w").close()
            return r
        run = {"type": "run", "fp_profile": "prod"}

        def disp(**kw):
            x = {"type": "dispatch", "backend": "cuda", "binary": "validation", "fp_profile": "prod", "error": None, "gpu_admitted": True,
                 "advance_status": 0, "solve": {"fp_profile": "prod", "iterations": 18, "counters": {"non_finite": 0}}}
            x.update(kw)
            return x
        check("control (gpu): prod/cuda/finite run attests", GP.attest_run(run_dir("ok", [run, disp()]))[0])
        negs = [("strict run profile", [{"type": "run", "fp_profile": "strict"}, disp(fp_profile="strict", solve={"fp_profile": "strict", "counters": {"non_finite": 0}})]),
                ("strict dispatch profile", [run, disp(fp_profile="strict")]),
                ("cpu backend (fallback)", [run, disp(backend="cpu")]),
                ("non_finite 3", [run, disp(solve={"fp_profile": "prod", "counters": {"non_finite": 3}})]),
                ("release binary", [run, disp(binary="release")]),
                ("dispatch error", [run, disp(error="boom")]),
                ("no dispatch", [run])]
        for i, (nm, recs) in enumerate(negs):
            check(f"negative (gpu): run attestation rejects {nm}", not GP.attest_run(run_dir(f"n{i}", recs))[0])
        check("negative (gpu): run attestation rejects NaN literal", not GP.attest_run(run_dir("nan", None, raw=json.dumps(run) + "\n" +
              '{"type": "dispatch", "backend": "cuda", "binary": "validation", "fp_profile": "prod", "solve": {"fp_profile": "prod", "x": NaN, "counters": {"non_finite": 0}}}\n'))[0])
        check("negative (gpu): run attestation rejects 1e309", not GP.attest_run(run_dir("inf", None, raw=json.dumps(run) + "\n" +
              '{"type": "dispatch", "backend": "cuda", "binary": "validation", "fp_profile": "prod", "solve": {"fp_profile": "prod", "x": 1e309, "counters": {"non_finite": 0}}}\n'))[0])
        check("negative (gpu): run attestation rejects missing norm_end", not GP.attest_run(run_dir("ne", [run, disp()], norm_end=False))[0])
        check("negative (gpu): host attestation rejects a binary without libswg_host_prod.so", not GP.attest_host(sys.executable)[0])
        check("negative (gpu): host attestation rejects a missing binary", not GP.attest_host(os.path.join(d, "nope"))[0])
        # Layer-4a: a non-finite 100-iteration GPU run
        g = run_dir("stress_gpu", [run, disp(solve={"fp_profile": "prod", "iterations": 100, "counters": {"non_finite": 1}})])
        L.dump({"accuracy_log": [[50.0, 99.5]] * 99}, os.path.join(g, "run.json"))
        sr = os.path.join(d, "stress_ser")
        os.makedirs(sr)
        L.dump({"accuracy_log": [[50.0, 99.5]] * 99}, os.path.join(sr, "run.json"))
        st = GP.stress(g, sr, g, sr)
        check("negative (gpu): Layer-4a stress with non_finite 1 -> FAIL", st["verdict"] == "FAIL"
              and any(r["id"] == "non_finite_zero" and r["verdict"] == "FAIL" for r in st["rows"]), st["verdict"])
        g2 = run_dir("stress_gpu99", [run, disp(solve={"fp_profile": "prod", "iterations": 99, "counters": {"non_finite": 0}})])
        L.dump({"accuracy_log": [[50.0, 99.5]] * 98}, os.path.join(g2, "run.json"))
        st = GP.stress(g2, sr, g2, sr)
        check("negative (gpu): Layer-4a stress with 99 of 100 iterations -> FAIL", st["verdict"] == "FAIL"
              and any(r["id"] == "iterations_complete" and r["verdict"] == "FAIL" for r in st["rows"]), st["verdict"])
        # Layer-4b: synthetic batch_tool results (B = 1 / 64 / 65)

        def batch(name, edit=None):
            b = os.path.join(d, name)
            os.makedirs(b)
            roi = np.arange(24, dtype="<f4")
            for B in GP.BATCH_SIZES:
                comps = []
                for sl in range(B):
                    c = {"op": "compare", "slot": sl, "ac2_words": 100, "ac2_mismatch": 0}
                    if sl in (0, 63, 64):
                        c["roi"] = os.path.join(b, f"roi_b{B}_s{sl:02d}.f32")
                        roi.tofile(c["roi"])
                    comps.append(c)
                res = {"backend": "cuda", "capacity": B, "groups": 1, "steps": [{"op": "solve", "receipts": [
                    {"slot": sl, "status": 0, "why": "", "iterations": 9} for sl in range(B)]}] + comps}
                L.dump(res, os.path.join(b, f"result_b{B}.json"))
            if edit:
                edit(b)
            return GP.batch_score(b)
        check("control (gpu): synthetic B = 1 / 64 / 65 batch PASS", batch("bok")["verdict"] == "PASS", batch("bok2"))

        def roi64(b):
            np.arange(1, 25, dtype="<f4").tofile(os.path.join(b, "roi_b65_s64.f32"))

        def nan64(b):
            a = np.arange(24, dtype="<f4")
            a[3] = np.nan
            a.tofile(os.path.join(b, "roi_b65_s64.f32"))

        def ac2_64(b):
            p = os.path.join(b, "result_b65.json")
            r = L.load_strict(p)
            [c.update(ac2_mismatch=1) for c in r["steps"] if c.get("op") == "compare" and c["slot"] == 64]
            L.dump(r, p)
        def failed64(b):
            p = os.path.join(b, "result_b65.json")
            r = L.load_strict(p)
            [x.update(status=2) for st_ in r["steps"] if st_.get("op") == "solve" for x in st_["receipts"] if x["slot"] == 64]
            L.dump(r, p)
        check("negative (gpu): slot-64 receipt FAILED (non-finite arm) -> FAIL", batch("b64fail", failed64)["verdict"] == "FAIL")
        check("negative (gpu): slot-64 ROI != standalone B = 1 -> FAIL", batch("b64roi", roi64)["verdict"] == "FAIL")
        check("negative (gpu): NaN in slot-64 ROI -> FAIL", batch("b64nan", nan64)["verdict"] == "FAIL")
        check("negative (gpu): slot-64 AC2 mismatch vs serial32 -> FAIL", batch("b64ac2", ac2_64)["verdict"] == "FAIL")
        check("negative (gpu): missing B = 65 result -> INCOMPLETE",
              batch("b65miss", lambda b: os.remove(os.path.join(b, "result_b65.json")))["verdict"] == "INCOMPLETE")
        # GPU scorer: zero GPU commands / an issued but unlogged command on an empty work dir never PASS
        w = os.path.join(d, "w")
        os.makedirs(os.path.join(w, "gpu"))
        open(os.path.join(w, "gpu", "log"), "w").close()
        open(os.path.join(w, "gpu", "outer"), "w").close()
        GP.score(w, "0" * 40, sys.executable, sys.executable, "0", os.path.join(w, "gpu", "log"), 0, os.path.join(w, "g.json"),
                 os.path.join(w, "gpu", "outer"))
        gd = L.load_strict(os.path.join(w, "g.json"))
        check("negative (gpu): gpu mode with gpu_commands == 0 -> not PASS, hygiene false", gd["verdict"] != "PASS"
              and gd["criteria"]["g5_hygiene"] is False and gd["gpu_commands"] == 0, gd["verdict"])
        with open(os.path.join(w, "gpu", "outer"), "w") as f:
            f.write("run:x\t1\nrun:y\t2\n")
        with open(os.path.join(w, "gpu", "log"), "w") as f:
            f.write("run:x\t1.0\t2.0\t0\n")
        GP.score(w, "0" * 40, sys.executable, sys.executable, "0", os.path.join(w, "gpu", "log"), 0, os.path.join(w, "g.json"),
                 os.path.join(w, "gpu", "outer"))
        gd = L.load_strict(os.path.join(w, "g.json"))
        check("negative (gpu): a GPU command killed outside the log (2 issued, 1 logged) -> FAIL", gd["verdict"] == "FAIL"
              and "gpu_log" in gd["json_errors"], gd["verdict"])
    finally:
        shutil.rmtree(d, ignore_errors=True)


def rot_doc(v, fail=None, verdict=None, incomplete=(), census=None, rowv=None, extra=None):
    """A rotation document that satisfies the v4_rot judge contract (every expected row once, report flag on full_asymmetry,
    verdict = combination of the rows) -- optionally with one FAIL row / INCOMPLETE rows / a census row, or forged fields."""
    import v4_rot as RT
    rows = []
    for i in sorted(RT.expected_ids(v)):
        r = {"id": i, "verdict": "PASS"}
        if i.startswith("full_asymmetry."):
            r["report"] = True
        if i in incomplete:
            r["verdict"] = "INCOMPLETE"
        if i == fail:
            r["verdict"] = "FAIL"
        if rowv and i in rowv:
            r["verdict"] = rowv[i]
        r.update((extra or {}).get(i, {}))
        rows.append(r)
    if census is not None:
        rows.insert(0, {"id": "census", "observable": "rotation_census", "verdict": "INCOMPLETE", "missing_runs": list(census)})
    vs = [r["verdict"] for r in rows]
    want = "FAIL" if "FAIL" in vs else ("INCOMPLETE" if "INCOMPLETE" in vs else "PASS")
    return {"tool": "v4_rot judge", "variant": v, "verdict": verdict or want, "rows": rows, "failed": [r["id"] for r in rows if r["verdict"] == "FAIL"]}


def ratify_r1_probes():
    """r1 (Neon Pass-1 2026-12-07): synthetic permanent negatives of v4_rot.doc_problems (A1/A2), lin_row (A3), v4_multitwin
    judge_field (A3) and run_state (minor) -- no work dir, no GPU."""
    import v4_rot as RT
    import v4_multitwin as MT
    # --- doc_problems (shared by v4_score c3 and v4_gpu g4)
    for v in ("serial", "fma", "gpu"):
        check(f"control (r1 rot doc): a valid {v} PASS document has no problems", RT.doc_problems(rot_doc(v), v) == [], RT.doc_problems(rot_doc(v), v))
    check("control (r1 rot doc): a valid INCOMPLETE gpu document with census listing the fail-closed run has no problems",
          RT.doc_problems(rot_doc("gpu", incomplete=("layer2.lin0",), census=["rot-lin0-gpu"]), "gpu", ["rot-lin0-gpu"]) == [])
    s_rep = rot_doc("serial", rowv={"lin_invariance.90": "REPORT"}, verdict="PASS")
    for nm, d, v in (("serial row lin_invariance.90 verdict REPORT (Neon A2 probe a)", s_rep, "serial"),
                     ("serial variant fma (Neon A2 probe b)", dict(rot_doc("serial"), variant="fma"), "serial"),
                     ("serial rows [1] (Neon A2 probe c)", dict(rot_doc("serial"), rows=[1]), "serial"),
                     ("serial duplicate row ids", dict(rot_doc("serial"), rows=rot_doc("serial")["rows"] + rot_doc("serial")["rows"][:1]), "serial"),
                     ("serial without companion_solve_identity", dict(rot_doc("serial"), rows=[r for r in rot_doc("serial")["rows"]
                                                                                                 if r["id"] != "companion_solve_identity"]), "serial"),
                     ("gpu 1-row PASS", {"variant": "gpu", "verdict": "PASS", "rows": [{"id": "x", "verdict": "PASS"}]}, "gpu"),
                     ("gpu PASS with a FAIL row", rot_doc("gpu", fail="lin_invariance.90", verdict="PASS"), "gpu"),
                     ("gpu row id not a string", dict(rot_doc("gpu"), rows=rot_doc("gpu")["rows"] + [{"id": 7, "verdict": "PASS"}]), "gpu"),
                     ("gpu verdict NOT-ADMITTED", dict(rot_doc("gpu"), verdict="NOT-ADMITTED"), "gpu"),
                     ("gpu report flag on a gated row", rot_doc("gpu", extra={"layer2.full0": {"report": True}}), "gpu"),
                     ("gpu report flag 1 (not true)", rot_doc("gpu", extra={"full_asymmetry.90": {"report": 1}}), "gpu"),
                     ("document a list", [], "gpu"), ("document None", None, "gpu")):
        check(f"negative (r1 rot doc): {nm} -> problems", bool(RT.doc_problems(d, v)), RT.doc_problems(d, v))
    check("negative (r1 rot doc): fail-closed run + PASS document -> problem",
          any("FAIL-CLOSED" in x for x in RT.doc_problems(rot_doc("gpu"), "gpu", ["rot-lin0-gpu"])))
    check("negative (r1 rot doc): fail-closed run absent from the census row -> problem",
          bool(RT.doc_problems(rot_doc("gpu", incomplete=("layer2.lin0",), census=["rot-full0-gpu"]), "gpu", ["rot-lin0-gpu"])))
    check("control (r1 A4): run_binding of the registered runs and None for others",
          RT.run_binding("rot-lin0-gpu") is not None and RT.run_binding("rot-full90-serial") == ("m1b_rot90", [])
          and RT.run_binding("haringvliet01-gpu") is None and RT.run_binding("rot-lin45-gpu") is None)

    # --- A3 lin_row: an all-NaN observable is unjudged -> FAIL (never max_abs 0.0 PASS)
    class FakeRuns:
        def __init__(self, m):
            self.m = m

        def mat(self, fam, deg):
            return self.m[deg]
    b = type("B", (), {"xlen": 600.0, "ylen": 400.0})()
    shp = (5, 7)
    nan = np.full(shp, np.nan)
    fields = ("Tm01", "Dir", "Dspr", "Ubot", "RTpeak")
    m0 = {"Hsig": np.full(shp, 1.5), **{f: nan.copy() for f in fields}}
    m90 = {f: RT.rot_grid(a, 1).copy() for f, a in m0.items()}
    bounds = {k: x for k, x in L.load_strict(J.MAN_PATH)["rotation"]["lin_invariance"]["bounds"].items() if k != "hot.AC2_rel"}
    r = RT.lin_row(FakeRuns({"0": m0, "90": m90}), "90", 1, b, bounds)
    check("negative (r1 A3): lin_row with finite Hsig 1.5 and all-NaN Tm01/Dir/Dspr/Ubot/RTpeak -> FAIL on exactly those 5",
          r["verdict"] == "FAIL" and sorted(r["failed"]) == sorted(fields) and r["observables"]["Hsig"]["verdict"] == "PASS"
          and all(r["observables"][f]["max_abs"] is None for f in fields), (r["verdict"], r["failed"]))
    mfin = {"Hsig": np.full(shp, 1.5), "Tm01": np.full(shp, 5.0), "Dir": np.full(shp, 10.0), "Dspr": np.full(shp, 30.0),
            "Ubot": np.full(shp, 0.1), "RTpeak": np.full(shp, 8.0)}
    m90f = {f: RT.rot_grid(a, 1).copy() for f, a in mfin.items()}
    m90f["Dir"] = (m90f["Dir"] + 90.0) % 360.0
    r = RT.lin_row(FakeRuns({"0": mfin, "90": m90f}), "90", 1, b, bounds)
    check("control (r1 A3): lin_row on an exactly rotated finite field set -> PASS", r["verdict"] == "PASS", (r["verdict"], r["failed"]))
    # --- A3 judge_field: n_valid = 0 -> FAIL
    row = {"abs_error_max": 1.0, "abs_floor": 1e-6, "rel": 1e-3}
    jf = MT.judge_field(row, nan, nan)
    check("negative (r1 A3): judge_field all-NaN ref and cand (n_valid 0) -> FAIL", jf["verdict"] == "FAIL" and jf["max_excess"] is None, jf["verdict"])
    check("control (r1 A3): judge_field identical finite fields -> PASS", MT.judge_field(row, mfin["Ubot"], mfin["Ubot"])["verdict"] == "PASS")
    check("negative (r1 A3): judge_field over the bound -> FAIL", MT.judge_field(row, mfin["Ubot"], mfin["Ubot"] + 2.0)["verdict"] == "FAIL")
    # --- minor: run_state exact integer exit_code 0 and norm_end true
    d = tempfile.mkdtemp(prefix="v4r1_")
    try:
        def rs(doc):
            open(os.path.join(d, "run.json"), "w").write(doc if isinstance(doc, str) else json.dumps(doc))
            return MT.run_state(d)
        check("control (r1 minor): run_state ok for exit_code 0 + norm_end true", rs({"status": "ok", "exit_code": 0, "norm_end": True}) == "ok")
        check("control (r1 minor): run_state ok for exit_code 0 without norm_end", rs({"exit_code": 0}) == "ok")
        for nm, doc in (("exit_code false + norm_end 0 (Neon probe)", {"status": "ok", "exit_code": False, "norm_end": 0}),
                        ("exit_code 0.0", {"exit_code": 0.0, "norm_end": True}), ("exit_code missing", {"norm_end": True}),
                        ("exit_code 0 + norm_end 1", {"exit_code": 0, "norm_end": 1}), ("exit_code 0 + norm_end false", {"exit_code": 0, "norm_end": False}),
                        ("exit_code 124", {"exit_code": 124, "norm_end": True}), ("run.json a list", [])):
            check(f"negative (r1 minor): run_state rejects {nm}", rs(doc) != "ok", rs(doc))
        try:
            st = rs('{"exit_code": 1, "exit_code": 0}')
        except Exception:                                               # noqa: BLE001 - strict JSON raising is a rejection
            st = "raised"
        check("negative (r1 minor): run_state rejects duplicate exit_code keys", st != "ok", st)
    finally:
        shutil.rmtree(d, ignore_errors=True)


def gpu_r1_probes():
    """r1 (Neon Pass-1 2026-12-07, A1-A3): permanent negatives of the GPU scorer on a synthetic, self-consistent work dir whose
    CONTROL passes g1-g5 (g0 needs real receipts: its steps.tsv census is probed directly).  Every probe edits a fresh copy."""
    import v4_gpu as GP
    import v4_scene as SC
    man = GP.manifest()
    decks = man["layer2"]["decks"]
    commit = "0" * 40
    d = tempfile.mkdtemp(prefix="v4gpu_r1_")
    try:
        bins = os.path.join(d, "bin")
        os.makedirs(bins)
        exe, sexe, dso = (os.path.join(bins, n) for n in ("swangpu_prod", "swangpu_strict", "libswg_host_prod.so"))
        for f, data in ((exe, b"prod-exe"), (sexe, b"strict-exe"), (dso, b"prod-dso")):
            open(f, "wb").write(data)
        prod_ev = {"exe": exe, "exe_sha256": L.sha256(exe), "dt_needed_swg": ["libswg_host_prod.so"], "resolved_dso": dso,
                   "resolved_dso_sha256": L.sha256(dso)}
        ldd = [f"libswg_host_prod.so={dso}"]
        run_rec = {"type": "run", "record_version": 1, "libswg": commit[:12], "fp_profile": "prod"}

        def disp(**kw):
            x = {"type": "dispatch", "n": 1, "backend": "cuda", "fallback": "none", "advance_status": 0, "gpu_admitted": True,
                 "binary": "validation", "fp_profile": "prod", "error": None,
                 "solve": {"fp_profile": "prod", "iterations": 18, "slice": "m1pos", "counters": {"non_finite": 0}}}
            x.update(kw)
            return x
        refused = disp(backend="fortran", advance_status=GP.SWG_ERR_NO_FALLBACK, gpu_admitted=False, solve=None,
                       error=GP.REFUSAL_PREFIX + ": grid.type=unstructured is cpu-only")

        def put_run(rd, recs, rj, raw=None, norm_end=True):
            os.makedirs(rd, exist_ok=True)
            with open(os.path.join(rd, "swg_run.jsonl"), "w") as f:
                f.write(raw if raw is not None else "".join(json.dumps(x) + "\n" for x in recs))
            if norm_end:
                open(os.path.join(rd, "norm_end"), "w").close()
            L.dump(rj, os.path.join(rd, "run.json"))
        hosted_rj = {"exit_code": 0, "exe_sha256": L.sha256(exe), "hosted": {"ldd_swg": ldd}}
        nadm_deck = decks[-1]
        W = os.path.join(d, "W0")
        G = os.path.join(W, "gpu")
        os.makedirs(G)
        pin = man["reference"]["serial_exe_sha256"]
        L.dump({"verdict": "PASS", "commit": commit, "dirty": False, "gpu_commands": 0, "criteria": {k: True for k in GP.CPU_CRITERIA},
                "host_attestation": "cross_host_bitexact_hotfiles",                  # xhost: the CPU chain's host attestation
                "host_attestation_detail": _host_detail("cross_host_bitexact_hotfiles", pin)}, os.path.join(W, "gate.json"))
        os.makedirs(os.path.join(G, "attest"))
        L.dump({"prod": {"ok": True, "ev": prod_ev},
                "strict_static": {"ok": False, "ev": {"exe": sexe, "exe_sha256": L.sha256(sexe), "dt_needed_swg": ["libswg_host.so"]}},
                "strict_live": {"refused": True, "rc": 4, "status": "attest_fail: strict", "exe_sha256": L.sha256(sexe),
                                "ev": {"run_fp_profile": ["strict"]}}}, os.path.join(G, "attest", "attest.json"))
        cmds = [("neg:strict_live", 4)]
        for r, kind in GP.expected_runs(decks).items():
            rd = os.path.join(G, "runs", r)
            if r == f"{nadm_deck}-gpu":
                put_run(rd, [run_rec, refused], {"exit_code": 0, "exe_sha256": L.sha256(exe), "hosted": {"ldd_swg": ldd},
                                                 "status": "not_admitted: grid.type=unstructured is cpu-only"}, norm_end=False)
                cmds.append((f"run:{r}", 4))
            else:
                put_run(rd, [run_rec, disp()], hosted_rj)
                cmds.append((f"run:{r}", 0))
        reg = man["layer3"]["registration"]
        fk = list(reg["frozen_keys"]) + ["obs"]
        sdoc = {"variants": {"gpu": {"runs": {k: {"converged": True, "maxiter": False, "obs": {"loss": float(i)}} for i, k in enumerate(fk)}}}}
        sdoc["cold_required"] = {"gpu": SC.select(sdoc, "gpu")}
        L.dump(sdoc, os.path.join(G, "scene.json"))
        scene_rj = {"exit_code": 0, "norm_end": True, "exe_sha256": L.sha256(exe), "hosted": {"ldd_swg": ldd}}
        for sub, ks in (("gpu", fk), ("cold/gpu", sdoc["cold_required"]["gpu"])):
            for k in ks:
                put_run(os.path.join(G, "scene", sub, k), [run_rec, disp()], scene_rj)
        cmds += [("scene:frozen", 0), ("scene:cold", 0), ("batch:b1_b64_b65", 0)]
        doc = {"verdict": "FAIL", "rows": [{"id": "x", "verdict": "FAIL"}]}
        for sub, names in (("l1", [f"{a['id']}.gpu" for a in man["anchors"]] + ["A4_spherical_nest.gpuchain"]),
                           ("l2", [f"{c}.gpu" for c in decks] + ["forced_haringvliet01.gpu"]), ("l3", ["gpu"]), ("rot", ["gpu"])):
            os.makedirs(os.path.join(G, sub), exist_ok=True)
            for n in names:
                L.dump(doc, os.path.join(G, sub, n + ".json"))
        import v4_rot as RT
        L.dump(rot_doc("gpu", fail="layer2.full0"), os.path.join(G, "rot", "gpu.json"))   # r1: valid rotation doc (judge contract)
        na = [a["id"] for a in man["anchors"] if a["case"] == nadm_deck]
        for n in [f"l2/{nadm_deck}.gpu"] + [f"l1/{a}.gpu" for a in na]:
            L.dump({"verdict": "NOT-ADMITTED", "case": nadm_deck}, os.path.join(G, n + ".json"))
        L.dump({"verdict": "PASS", "stress": {"verdict": "PASS", "rows": [{"id": "s", "verdict": "PASS"}]},
                "batch": {"verdict": "PASS", "rows": [{"id": "b", "verdict": "PASS"}]}}, os.path.join(G, "layer4.json"))
        with open(os.path.join(G, "gpu_cmds.tsv"), "w") as f:
            f.write("".join(f"{lab}\t{100.0 + i}\t{101.0 + i}\t{rc}\n" for i, (lab, rc) in enumerate(cmds)))
        with open(os.path.join(G, "gpu_cmds_outer.tsv"), "w") as f:
            f.write("".join(f"{lab}\t{100 + i}\n" for i, (lab, _) in enumerate(cmds)))
        with open(os.path.join(G, "steps.tsv"), "w") as f:
            f.write("".join(f"{s_}\t0\t5\n" for s_ in GP.GPU_STEPS))

        n_ = [0]

        def sc(edit=None, cmd_lines=None):
            n_[0] += 1
            w = os.path.join(d, f"W{n_[0]}")
            shutil.copytree(W, w, symlinks=True)
            g = os.path.join(w, "gpu")
            if cmd_lines is not None:
                with open(os.path.join(g, "gpu_cmds.tsv"), "a") as f:
                    f.write(cmd_lines)
                with open(os.path.join(g, "gpu_cmds_outer.tsv"), "a") as f:
                    f.write("".join(f"x\t1\n" for _ in cmd_lines.strip().split("\n")))
            if edit:
                edit(g)
            out = os.path.join(w, "g.json")
            try:
                GP.score(w, commit, exe, sexe, "0", os.path.join(g, "gpu_cmds.tsv"), 0, out, os.path.join(g, "gpu_cmds_outer.tsv"))
            except Exception as e:                                      # noqa: BLE001 - a crash is a probe failure
                return {"crash": repr(e)[:200], "criteria": {}}
            return L.load_strict(out)
        ctl = sc()
        cc = ctl["criteria"]
        check("control (gpu r1): synthetic work dir g1..g5 all True (census, binding, docs, budget)",
              all(cc.get(k) is True for k in ("g1_cpu_chain_pass", "g2_attestation", "g3_every_gpu_run_attested", "g4_evidence_complete",
                                               "g5_hygiene")) and ctl["not_admitted_runs_verified"] == [f"{nadm_deck}-gpu"],
              {k: v for k, v in cc.items()})

        def neg(name, crit, edit=None, cmd_lines=None):
            r = sc(edit, cmd_lines)
            check(f"negative (gpu r1): {name} -> {crit} False", "crash" not in r and r["criteria"].get(crit) is False
                  and r["verdict"] != "PASS", r.get("crash") or r["criteria"])
            return r

        def jedit(rel, fn):
            def f(g):
                p = os.path.join(g, rel)
                x = L.load_strict(p)
                x = fn(x) or x
                L.dump(x, p)
            return f

        def raw(rel, text):
            def f(g):
                open(os.path.join(g, rel), "w").write(text)
            return f
        hv = "runs/haringvliet01-gpu"
        # --- A1: strict JSON in swg_run.jsonl + bool-as-int
        dup = json.dumps(run_rec) + "\n" + json.dumps(disp())[:-1] + ', "fp_profile": "strict"}\n'
        neg("duplicate key fp_profile in swg_run.jsonl", "g3_every_gpu_run_attested", raw(f"{hv}/swg_run.jsonl", dup))
        dup2 = json.dumps(run_rec) + "\n" + json.dumps(disp()).replace('"non_finite": 0', '"non_finite": 9, "non_finite": 0') + "\n"
        neg("duplicate key non_finite 9/0 in swg_run.jsonl", "g3_every_gpu_run_attested", raw(f"{hv}/swg_run.jsonl", dup2))
        dup3 = json.dumps(run_rec) + "\n" + json.dumps(disp()).replace('"backend": "cuda"', '"backend": "cpu", "backend": "cuda"') + "\n"
        rd = os.path.join(d, "dupb")
        put_run(rd, None, hosted_rj, raw=dup3)
        check("negative (gpu r1): attest_run rejects duplicate backend cpu/cuda in swg_run.jsonl", GP.attest_run(rd)[0] is False)
        rd = os.path.join(d, "nfb")
        put_run(rd, [run_rec, disp(solve={"fp_profile": "prod", "iterations": 18, "counters": {"non_finite": False}})], hosted_rj)
        check("negative (gpu r1): attest_run rejects non_finite false (bool as int)", GP.attest_run(rd)[0] is False)
        neg("non_finite false in a run", "g3_every_gpu_run_attested",
            raw(f"{hv}/swg_run.jsonl", json.dumps(run_rec) + "\n" + json.dumps(disp(solve={"fp_profile": "prod", "iterations": 18,
                                                                                            "counters": {"non_finite": False}})) + "\n"))
        # stress: heap_news_in_loop false must never become late_allocations PASS; non_finite false never non_finite_zero PASS
        sg = os.path.join(d, "stress_g")
        put_run(sg, [run_rec, disp(solve={"fp_profile": "prod", "iterations": 100, "heap_news_in_loop": False,
                                          "counters": {"non_finite": False}})], {"accuracy_log": [[50.0, 99.5]] * 99})
        ss = os.path.join(d, "stress_s")
        os.makedirs(ss)
        L.dump({"accuracy_log": [[50.0, 99.5]] * 99}, os.path.join(ss, "run.json"))
        st = {r["id"]: r["verdict"] for r in GP.stress(sg, ss, sg, ss)["rows"]}
        check("negative (gpu r1): stress heap_news_in_loop false -> late_allocations FAIL (never PASS)", st.get("late_allocations") == "FAIL", st)
        check("negative (gpu r1): stress non_finite false -> non_finite_zero FAIL", st.get("non_finite_zero") == "FAIL", st)
        neg("CPU gate.json gpu_commands false", "g1_cpu_chain_pass", jedit("../gate.json", lambda x: x.update(gpu_commands=False)))
        # --- A3: g1 empty criteria
        neg("CPU gate.json criteria {}", "g1_cpu_chain_pass", jedit("../gate.json", lambda x: x.update(criteria={})))
        neg("CPU gate.json criteria without c7", "g1_cpu_chain_pass",
            jedit("../gate.json", lambda x: x["criteria"].pop("c7_hygiene")))
        # --- xhost (lane m2-cp2-v4-xhost): g1 needs a recorded, self-consistent host attestation of the CPU chain
        neg("CPU gate.json host_attestation null", "g1_cpu_chain_pass", jedit("../gate.json", lambda x: x.update(host_attestation=None)))
        neg("CPU gate.json host_attestation unknown mode", "g1_cpu_chain_pass",
            jedit("../gate.json", lambda x: x.update(host_attestation="relaxed_cross_host")))
        neg("CPU gate.json host_attestation_detail of another mode", "g1_cpu_chain_pass",
            jedit("../gate.json", lambda x: x.update(host_attestation="exact_elf_pin")))
        neg("CPU gate.json host_attestation_detail missing", "g1_cpu_chain_pass", jedit("../gate.json", lambda x: [x.pop("host_attestation_detail"), x][1]))
        # --- r1 (Neon Pass-1 A1): g1 runs the ONE strict validator (v4_receipt.host_attestation_detail_ok) + dirty is False
        def det(**kw):
            return jedit("../gate.json", lambda x: x["host_attestation_detail"].update(kw))
        neg("CPU gate.json dirty true (A1)", "g1_cpu_chain_pass", jedit("../gate.json", lambda x: x.update(dirty=True)))
        neg("CPU gate.json dirty 0 (bool as int, A1)", "g1_cpu_chain_pass", jedit("../gate.json", lambda x: x.update(dirty=0)))
        neg("CPU gate.json dirty missing (A1)", "g1_cpu_chain_pass", jedit("../gate.json", lambda x: [x.pop("dirty"), x][1]))
        for k_, v_ in _HOST_DETAIL_TAMPER:
            neg(f"CPU gate.json host_attestation_detail {k_}={str(v_)[:24]} (A1)", "g1_cpu_chain_pass",
                det(**{k_: pin if v_ == "PIN" else v_}))
        neg("CPU gate.json host_attestation_detail extra key (A1)", "g1_cpu_chain_pass", det(note="x"))
        neg("CPU gate.json host_attestation_detail without errors (A1)", "g1_cpu_chain_pass",
            jedit("../gate.json", lambda x: [x["host_attestation_detail"].pop("errors"), x][1]))
        neg("Neon A1 forgery: dirty + every detail check false + TAMPERED ORACLE", "g1_cpu_chain_pass",
            jedit("../gate.json", lambda x: x.update(dirty=True, host_attestation_detail=dict(
                x["host_attestation_detail"], fingerprints_ok=False, bands_content_identical=False, reference_outputs_ok=False,
                mode_by_fingerprints="exact_elf_pin", pinned_serial_exe_sha256="0" * 64, serial_exe_sha256=pin,
                errors=["TAMPERED ORACLE"]))))
        # --- A2: exe / ldd / libswg binding
        neg("run.json exe_sha256 of another binary", "g3_every_gpu_run_attested", jedit(f"{hv}/run.json", lambda x: x.update(exe_sha256="f" * 64)))
        neg("run.json ldd_swg -> strict DSO", "g3_every_gpu_run_attested",
            jedit(f"{hv}/run.json", lambda x: x["hosted"].update(ldd_swg=[f"libswg_host.so={dso}"])))
        neg("scene run.json without ldd binding", "g3_every_gpu_run_attested",
            jedit("scene/gpu/base/run.json", lambda x: x.pop("hosted")))
        neg("libswg build id +dirty", "g3_every_gpu_run_attested",
            raw(f"{hv}/swg_run.jsonl", json.dumps(dict(run_rec, libswg=commit[:12] + "+dirty")) + "\n" + json.dumps(disp()) + "\n"))
        # --- A2: exact expected-run census
        neg("13 of 16 GPU runs removed (only haringvliet01 + 2 left)", "g3_every_gpu_run_attested",
            lambda g: [shutil.rmtree(os.path.join(g, "runs", r)) for r in GP.expected_runs(decks)
                       if r not in ("haringvliet01-gpu", "haringvliet01-gpu-forced", f"{nadm_deck}-gpu")])
        neg("scene/ removed entirely", "g3_every_gpu_run_attested", lambda g: shutil.rmtree(os.path.join(g, "scene")))
        neg("one frozen scene run (edge-0.125) missing", "g3_every_gpu_run_attested",
            lambda g: shutil.rmtree(os.path.join(g, "scene", "gpu", "edge-0.125")))
        neg("one cold scene run missing", "g3_every_gpu_run_attested",
            lambda g: shutil.rmtree(os.path.join(g, "scene", "cold", "gpu", sdoc["cold_required"]["gpu"][0])))
        neg("forced-100 stress run missing", "g3_every_gpu_run_attested",
            lambda g: shutil.rmtree(os.path.join(g, "runs", "haringvliet01-gpu-forced100")))
        # --- A2: g2 binding
        neg("strict_static 'missing exe'", "g2_attestation", jedit("attest/attest.json", lambda x: x.update(
            strict_static={"ok": False, "ev": {"exe": sexe, "want": "prod", "error": "missing exe"}})))
        neg("strict_static of another binary", "g2_attestation",
            jedit("attest/attest.json", lambda x: x["strict_static"]["ev"].update(exe_sha256="e" * 64)))
        neg("strict_static DT_NEEDED != libswg_host.so", "g2_attestation",
            jedit("attest/attest.json", lambda x: x["strict_static"]["ev"].update(dt_needed_swg=[])))
        neg("strict_live of another binary", "g2_attestation",
            jedit("attest/attest.json", lambda x: x["strict_live"].update(exe_sha256="e" * 64)))
        neg("strict_live rc true (bool)", "g2_attestation", jedit("attest/attest.json", lambda x: x["strict_live"].update(rc=True)))
        # --- A2: forged not_admitted on a crashed strict run (rc 139, gpu_admitted true, non_finite 99)
        crash = json.dumps(dict(run_rec, fp_profile="strict")) + "\n" + json.dumps(disp(fp_profile="strict", solve={
            "fp_profile": "strict", "iterations": 3, "counters": {"non_finite": 99}})) + "\n"
        fg = "runs/m1b_surf-gpu"

        def forge(g):
            raw(f"{fg}/swg_run.jsonl", crash)(g)
            jedit(f"{fg}/run.json", lambda x: x.update(status="not_admitted: forged", exit_code=139))(g)
            p_ = os.path.join(g, "gpu_cmds.tsv")
            lines = open(p_).read().split("\n")
            open(p_, "w").write("\n".join("\t".join(ln.split("\t")[:3] + ["139"]) if ln.startswith("run:m1b_surf-gpu\t") else ln
                                          for ln in lines))
            L.dump({"verdict": "NOT-ADMITTED"}, os.path.join(g, "l2", "m1b_surf.gpu.json"))
        r = neg("forged status not_admitted on a crashed strict run", "g3_every_gpu_run_attested", forge)
        check("negative (gpu r1): forged not_admitted -> g5 False (rc 139 not excused) and g4 False (stub not verified)",
              r["criteria"].get("g5_hygiene") is False and r["criteria"].get("g4_evidence_complete") is False, r["criteria"])
        forged_dir = os.path.join(d, "forged")
        put_run(forged_dir, None, dict(hosted_rj, status="not_admitted: forged", exit_code=139), raw=crash, norm_end=False)
        check("negative (gpu r1): verify_not_admitted rejects the forged crashed run", GP.verify_not_admitted(forged_dir, prod_ev, commit)[0] is False)
        # run_anchor.sh rule: multi-dispatch run is not_admitted only if EVERY dispatch was cleanly refused
        check("control (gpu r1): refusal_records accepts a cleanly refused run", GP.refusal_records([run_rec, refused]))
        check("negative (gpu r1): refusal_records rejects refused + admitted dispatch (partial)",
              not GP.refusal_records([run_rec, refused, disp(n=2)]))
        check("negative (gpu r1): refusal_records rejects refused + crashed dispatch (device abort)",
              not GP.refusal_records([run_rec, refused, dict(refused, gpu_admitted=True, error="device solve abandoned and fallback=none: x")]))
        check("negative (gpu r1): refusal_records rejects advance_status -4.0 / bool",
              not GP.refusal_records([run_rec, dict(refused, advance_status=-4.0)]) and not GP.refusal_records([run_rec, dict(refused, advance_status=True)]))
        # --- A3: g4 empty / schema-less docs
        neg("empty {} Layer-1 doc", "g4_evidence_complete", raw("l1/A1_long_fetch_wind.gpu.json", "{}"))
        neg("empty {} for every L1-L4 doc", "g4_evidence_complete", lambda g: [open(os.path.join(r_, f), "w").write("{}")
                                                                               for r_, _, fs in os.walk(g) for f in fs
                                                                               if re.fullmatch(r"l[123]", os.path.basename(r_)) or f == "layer4.json"])
        neg("Layer-2 doc verdict PASS with rows []", "g4_evidence_complete", raw("l2/haringvliet01.gpu.json", '{"verdict": "PASS", "rows": []}'))
        neg("NOT-ADMITTED stub for an admitted deck", "g4_evidence_complete", raw("l2/haringvliet01.gpu.json", '{"verdict": "NOT-ADMITTED"}'))
        neg("layer4 stress {}", "g4_evidence_complete", jedit("layer4.json", lambda x: x.update(stress={})))
        # --- A3: g5 budget / durations
        neg("over budget (one 9999 s GPU command)", "g5_hygiene", cmd_lines="run:big\t0\t9999\t0\n")
        neg("negative t1 - t0 (cancelling an over-budget command)", "g5_hygiene", cmd_lines="run:big\t0\t9999\t0\nrun:neg\t9999\t0\t0\n")
        neg("NaN timestamp", "g5_hygiene", cmd_lines="run:nan\tnan\t5\t0\n")
        neg("Infinity timestamp", "g5_hygiene", cmd_lines="run:inf\t0\tinf\t0\n")
        # --- A3: g0 steps.tsv census
        sp_ = os.path.join(d, "steps.tsv")

        def steps(text):
            open(sp_, "w").write(text)
            return GP.steps_census(sp_)[0]
        good = "".join(f"{s_}\t0\t5\n" for s_ in GP.GPU_STEPS)
        check("control (gpu r1): steps.tsv census of 6 steps rc 0", steps(good))
        check("negative (gpu r1): steps.tsv gpu_judge rc 99 -> census False", not steps(good.replace("gpu_judge\t0", "gpu_judge\t99")))
        check("negative (gpu r1): steps.tsv missing layer4 -> census False", not steps(good.replace("layer4\t0\t5\n", "")))
        check("negative (gpu r1): steps.tsv duplicate gpu_runs -> census False", not steps(good + "gpu_runs\t0\t5\n"))
        neg("steps.tsv rc 99 in the work dir", "g0_gpu_receipts", raw("steps.tsv", good.replace("gpu_batch\t0", "gpu_batch\t99")))
        # --- lane m1b-f1-v4-ratify: rotation runs + the recorded FAIL-CLOSED outcome (counted unfixtured-arm guard)
        check("control (gpu rot): expected_runs carries the 6 rotation runs",
              sorted(r for r, k in GP.expected_runs(decks).items() if k == "rotation") ==
              sorted(f"rot-{f}{d_}-gpu" for f in ("full", "lin") for d_ in ("0", "90", "180")))
        guard = disp(backend="fortran", advance_status=GP.SWG_ERR_NO_FALLBACK, solve=None,
                     error=GP.GUARD_PREFIX + ": transport solve: " + GP.GUARD_ARM + " (SINTGRL ETOT > 0 with UB2 or AB2 not positive: 1 events)")
        b_case, b_edit = RT.run_binding("rot-lin0-gpu")
        fc_rj = dict(hosted_rj, status="attest_fail: guard", exit_code=4, case=b_case, deck_edit=b_edit + [""])
        rl0 = "runs/rot-lin0-gpu"

        def fail_closed(rel, recs, rj=fc_rj, hot=False):
            def f(g):
                rd_ = os.path.join(g, rel)
                shutil.rmtree(rd_)
                put_run(rd_, recs, rj, norm_end=False)
                if hot:
                    open(os.path.join(rd_, "swg_final.hot"), "wb").write(b"x")
                lab = "run:" + os.path.basename(rel)
                p_ = os.path.join(g, "gpu_cmds.tsv")
                txt = open(p_).read()
                open(p_, "w").write("\n".join("\t".join(ln.split("\t")[:3] + ["4"]) if ln.startswith(lab + "\t") else ln
                                              for ln in txt.split("\n")))
            return f
        fc_doc = rot_doc("gpu", incomplete=("geometry.lin90", "geometry.lin180", "lin_invariance.90", "lin_invariance.180",
                                            "layer2.lin0", "f1_state.lin0"), census=["rot-lin0-gpu"])

        def both(*fs):
            return lambda g: [f(g) for f in fs]
        r = sc(both(fail_closed(rl0, [run_rec, guard]), lambda g: L.dump(fc_doc, os.path.join(g, "rot", "gpu.json"))))
        check("control (gpu rot): a verified fail-closed rotation run keeps g3/g4/g5 True, is listed and never PASS",
              "crash" not in r and r["criteria"].get("g3_every_gpu_run_attested") is True and r["criteria"].get("g5_hygiene") is True
              and r["criteria"].get("g4_evidence_complete") is True and r["layers"]["layer2_rotation"] == "INCOMPLETE"
              and r.get("fail_closed_runs_verified") == ["rot-lin0-gpu"] and r["verdict"] != "PASS"
              and any("FAIL-CLOSED" in x for x in r.get("incomplete", [])), r.get("crash") or (r["criteria"], r.get("fail_closed_runs_verified")))
        neg("rotation run abandoned WITHOUT the unfixtured-arm guard (device abort)", "g3_every_gpu_run_attested",
            fail_closed(rl0, [run_rec, dict(guard, error=GP.GUARD_PREFIX + ": cudaErrorIllegalAddress")]))
        neg("fail-closed rotation run with a hotfile", "g3_every_gpu_run_attested", fail_closed(rl0, [run_rec, guard], hot=True))
        neg("fail-closed rotation run of another binary", "g3_every_gpu_run_attested",
            fail_closed(rl0, [run_rec, guard], rj=dict(fc_rj, exe_sha256="f" * 64)))
        neg("fail-closed record on a registered deck run (not excusable)", "g3_every_gpu_run_attested",
            fail_closed("runs/haringvliet01-gpu", [run_rec, guard]))
        check("negative (gpu rot): fail_closed_records rejects guard + kept dispatch (partial)",
              not GP.fail_closed_records([run_rec, guard, disp(n=2)]))
        check("negative (gpu rot): fail_closed_records rejects a clean refusal and gpu_admitted false",
              not GP.fail_closed_records([run_rec, refused]) and not GP.fail_closed_records([run_rec, dict(guard, gpu_admitted=False)]))
        check("negative (gpu rot): fail_closed_records rejects a kept solve and advance_status -4.0",
              not GP.fail_closed_records([run_rec, dict(guard, solve={"fp_profile": "prod"})])
              and not GP.fail_closed_records([run_rec, dict(guard, advance_status=-4.0)]))
        neg("rotation document missing", "g4_evidence_complete", lambda g: os.remove(os.path.join(g, "rot", "gpu.json")))
        neg("rotation document {}", "g4_evidence_complete", raw("rot/gpu.json", "{}"))
        # ---- r1 (Neon Pass-1 2026-12-07 A1): forged / incomplete / contradictory rot/gpu.json.  Positive control first: every
        #      other layer document PASS + a valid all-PASS rotation document -> g4 and g6 True (the probes below are not blind)
        def allpass(g):
            for r_, _, fs in os.walk(g):
                if re.fullmatch(r"l[123]", os.path.basename(r_)):
                    for f in fs:
                        p_ = os.path.join(r_, f)
                        if L.load_strict(p_).get("verdict") != "NOT-ADMITTED":
                            L.dump({"verdict": "PASS", "rows": [{"id": "x", "verdict": "PASS"}]}, p_)
            L.dump(rot_doc("gpu"), os.path.join(g, "rot", "gpu.json"))

        def put_rot(doc):
            return lambda g: (allpass(g), (open(os.path.join(g, "rot", "gpu.json"), "w").write(doc) if isinstance(doc, str)
                                           else L.dump(doc, os.path.join(g, "rot", "gpu.json"))))
        r = sc(allpass)
        check("control (gpu r1 A1): all layers PASS + valid rotation PASS document -> g4 True, g6 True, layer2_rotation PASS",
              "crash" not in r and r["criteria"].get("g4_evidence_complete") is True and r["criteria"].get("g6_physics_all_layers") is True
              and r["layers"]["layer2_rotation"] == "PASS", r.get("crash") or (r["criteria"], r.get("layer_docs_invalid")))

        def rneg(name, doc_or_edit, extra=None):
            r = sc(doc_or_edit if callable(doc_or_edit) else put_rot(doc_or_edit))
            ok = ("crash" not in r and r["criteria"].get("g4_evidence_complete") is False and r["criteria"].get("g6_physics_all_layers") is False
                  and r["layers"]["layer2_rotation"] != "PASS" and r["acceptance"]["layer2_rotation"] is False and r["verdict"] != "PASS")
            check(f"negative (gpu r1 A1): {name} -> g4 False, g6 False, layer2_rotation not PASS", ok,
                  r.get("crash") or (r["criteria"], r["layers"]["layer2_rotation"], r.get("layer_docs_invalid", {}).get("rot/gpu")))
        rneg("1-row PASS rot/gpu.json (21 expected rows missing; Neon probe a)",
             {"variant": "gpu", "verdict": "PASS", "rows": [{"id": "x", "verdict": "PASS"}]})
        rneg("1-row PASS rot/gpu.json without variant (Neon probe a, verbatim)", {"verdict": "PASS", "rows": [{"id": "x", "verdict": "PASS"}]})
        rneg("verdict PASS with lin_invariance.90 FAIL (Neon probe b)", rot_doc("gpu", fail="lin_invariance.90", verdict="PASS"))
        rneg("verdict PASS with row lin_invariance.90 only, verdict FAIL (Neon probe b, verbatim)",
             {"variant": "gpu", "verdict": "PASS", "rows": [{"id": "lin_invariance.90", "verdict": "FAIL"}]})
        rneg("verified fail-closed rot-lin0-gpu + forged rot/gpu.json PASS (Neon probe c)",
             both(fail_closed(rl0, [run_rec, guard]), put_rot(rot_doc("gpu"))))
        rneg("verified fail-closed rot-lin0-gpu + INCOMPLETE doc whose census omits the run",
             both(fail_closed(rl0, [run_rec, guard]), put_rot(rot_doc("gpu", incomplete=("layer2.lin0",), census=["rot-full0-gpu"]))))
        dd = rot_doc("gpu")
        dd["rows"].append(dict(dd["rows"][0]))
        rneg("duplicate row id", dd)
        rneg("wrong variant fma", dict(rot_doc("gpu"), variant="fma"))
        rneg("variant serial (the control document copied as the candidate)", dict(rot_doc("gpu"), variant="serial"))
        rneg("non-dict row [1]", dict(rot_doc("gpu"), rows=[1]))
        rneg("rows not a list", dict(rot_doc("gpu"), rows={"x": 1}))
        rneg("extra unregistered row", dict(rot_doc("gpu"), rows=rot_doc("gpu")["rows"] + [{"id": "bonus", "verdict": "PASS"}]))
        rneg("row verdict REPORT on a gated row", rot_doc("gpu", rowv={"lin_invariance.90": "REPORT"}))
        rneg("report flag on a gated FAIL row (layer2.lin90)", rot_doc("gpu", fail="layer2.lin90", verdict="PASS",
                                                                       extra={"layer2.lin90": {"report": True}}))
        rneg("census row in a PASS document", dict(rot_doc("gpu"), rows=rot_doc("gpu")["rows"] + [
            {"id": "census", "verdict": "PASS", "missing_runs": []}]))
        rneg("verdict FAIL claimed PASS is never upgraded: doc FAIL with all rows PASS (inconsistent)", dict(rot_doc("gpu"), verdict="FAIL"))
        rneg("top-level list", "[]")
        # ---- r1 (Neon Pass-1 A4): verify_fail_closed needs integer rc != 0 and the registered case + deck_edit
        good_fc = os.path.join(d, "rot-lin0-gpu")
        put_run(good_fc, [run_rec, guard], fc_rj, norm_end=False)
        check("control (gpu r1 A4): verify_fail_closed accepts the registered rot-lin0-gpu fail-closed run",
              GP.verify_fail_closed(good_fc, prod_ev, commit)[0] is True, GP.verify_fail_closed(good_fc, prod_ev, commit)[1])
        for nm, rj_ in (("exit_code 0", dict(fc_rj, exit_code=0)), ("exit_code true (bool)", dict(fc_rj, exit_code=True)),
                        ("exit_code 4.0 (float)", dict(fc_rj, exit_code=4.0)), ("exit_code missing", {k: x for k, x in fc_rj.items() if k != "exit_code"}),
                        ("case WRONG_CASE", dict(fc_rj, case="WRONG_CASE")), ("case missing", {k: x for k, x in fc_rj.items() if k != "case"}),
                        ("deck_edit of the 90-degree deck", dict(fc_rj, deck_edit=RT.run_binding("rot-lin90-gpu")[1])),
                        ("deck_edit without the forced line", dict(fc_rj, deck_edit=b_edit[:1])),
                        ("deck_edit missing", {k: x for k, x in fc_rj.items() if k != "deck_edit"}),
                        ("deck_edit a string", dict(fc_rj, deck_edit="\n".join(b_edit))),
                        ("Neon probe verbatim: case WRONG_CASE + exit_code 0", dict(fc_rj, case="WRONG_CASE", exit_code=0))):
            rd_ = os.path.join(d, "fc_" + re.sub(r"\W+", "_", nm), "rot-lin0-gpu")
            put_run(rd_, [run_rec, guard], rj_, norm_end=False)
            check(f"negative (gpu r1 A4): verify_fail_closed rejects {nm}", GP.verify_fail_closed(rd_, prod_ev, commit)[0] is False)
        rd_ = os.path.join(d, "fc_unreg", "haringvliet01-gpu")
        put_run(rd_, [run_rec, guard], fc_rj, norm_end=False)
        check("negative (gpu r1 A4): verify_fail_closed rejects a run dir that is no registered rotation run",
              GP.verify_fail_closed(rd_, prod_ev, commit)[0] is False)
        check("negative (gpu r1 A4): verify_fail_closed rejects an explicit expectation of another case",
              GP.verify_fail_closed(good_fc, prod_ev, commit, expect=("m1b_rot90", b_edit))[0] is False)
        neg("fail-closed rotation run with exit_code 0", "g3_every_gpu_run_attested",
            fail_closed(rl0, [run_rec, guard], rj=dict(fc_rj, exit_code=0)))
        neg("fail-closed rotation run with case WRONG_CASE", "g3_every_gpu_run_attested",
            fail_closed(rl0, [run_rec, guard], rj=dict(fc_rj, case="WRONG_CASE")))
        neg("fail-closed rotation run with the full-family deck_edit", "g3_every_gpu_run_attested",
            fail_closed(rl0, [run_rec, guard], rj=dict(fc_rj, deck_edit=RT.run_binding("rot-full0-gpu")[1])))
    finally:
        shutil.rmtree(d, ignore_errors=True)


def gpu_batch_r1_probes():
    """r1 (Neon Pass-1 A1/A3): batch_score with bool fields and duplicate slot sets."""
    import v4_gpu as GP
    d = tempfile.mkdtemp(prefix="v4gpu_b_")
    try:
        def batch(name, edit=None):
            b = os.path.join(d, name)
            os.makedirs(b)
            roi = np.arange(24, dtype="<f4")
            for B in GP.BATCH_SIZES:
                comps = []
                for sl in range(B):
                    c = {"op": "compare", "slot": sl, "ac2_words": 100, "ac2_mismatch": 0}
                    if sl in (0, 63, 64):
                        c["roi"] = os.path.join(b, f"roi_b{B}_s{sl:02d}.f32")
                        roi.tofile(c["roi"])
                    comps.append(c)
                res = {"backend": "cuda", "capacity": B, "groups": 1, "steps": [{"op": "solve", "receipts": [
                    {"slot": sl, "status": 0, "why": "", "iterations": 9} for sl in range(B)]}] + comps}
                if edit:
                    edit(B, res)
                L.dump(res, os.path.join(b, f"result_b{B}.json"))
            return GP.batch_score(b)["verdict"]
        check("control (gpu r1): batch control PASS", batch("ok") == "PASS")

        def comp_field(k, v):
            def e(B, res):
                if B == 65:
                    [c.update({k: v}) for c in res["steps"] if c.get("op") == "compare" and c["slot"] == 64]
            return e

        def rec_field(k, v):
            def e(B, res):
                if B == 65:
                    [x.update({k: v}) for x in res["steps"][0]["receipts"] if x["slot"] == 64]
            return e
        for nm, e in (("ac2_mismatch false", comp_field("ac2_mismatch", False)), ("ac2_words true", comp_field("ac2_words", True)),
                      ("status false", rec_field("status", False)), ("iterations true", rec_field("iterations", True)),
                      ("capacity true (B=1)", lambda B, res: res.update(capacity=True) if B == 1 else None),
                      ("ac2_mismatch 0.0 (float)", comp_field("ac2_mismatch", 0.0))):
            check(f"negative (gpu r1): batch_score {nm} -> not PASS", batch(nm.replace(" ", "_"), e) != "PASS")

        def dup0(B, res):
            if B == 65:
                c0 = [c for c in res["steps"] if c.get("op") == "compare" and c["slot"] == 0][0]
                r0 = res["steps"][0]["receipts"][0]
                res["steps"] = [{"op": "solve", "receipts": [dict(r0) for _ in range(65)]}] + [dict(c0) for _ in range(64)] + \
                    [c for c in res["steps"] if c.get("op") == "compare" and c["slot"] == 64]
        check("negative (gpu r1): B=65 with 65 duplicate slot-0 receipts + 64 duplicate slot-0 compares -> FAIL", batch("dup0", dup0) == "FAIL")

        def dup_all0(B, res):
            if B == 65:
                c0 = [c for c in res["steps"] if c.get("op") == "compare" and c["slot"] == 0][0]
                r0 = res["steps"][0]["receipts"][0]
                res["steps"] = [{"op": "solve", "receipts": [dict(r0) for _ in range(65)]}] + [dict(c0) for _ in range(65)]
        check("negative (gpu r1): B=65 with 65 duplicate slot-0 rows (Neon probe) -> not PASS", batch("dupall", dup_all0) != "PASS")
    finally:
        shutil.rmtree(d, ignore_errors=True)


def _xhost_fixture(d, mode):
    """lane m2-cp2-v4-xhost: synthetic checkout root R + work dir W for v4_receipt.host_attestation (no oracle build, no run).
    Attestation sources (oracle/SHA256SUMS, oracle/patches, cmake/oracle_pin.txt, committed v4_bands.json) are copied from the
    checkout; the three swan.exe are synthetic bytes with fingerprints written exactly as scripts/build_oracle.sh /
    oracle/tools/build_variant.sh write them.  exact: the manifest + pin + committed bands name the synthetic serial ELF;
    cross: they keep the real dev-host pin, the synthetic ELFs are another host's.  Every anchor case gets a case.json with
    pinned reference outputs reproduced by W/runs/<case>-serial."""
    import glob as _glob
    R, W = os.path.join(d, "root"), os.path.join(d, "W")
    man = copy.deepcopy(L.load_strict(J.MAN_PATH))
    srcs = ["oracle/SHA256SUMS"] + [os.path.relpath(f, L.ROOT) for f in sorted(_glob.glob(os.path.join(L.ROOT, "oracle", "patches", "*.patch")))]
    for rel in srcs:
        os.makedirs(os.path.dirname(os.path.join(R, rel)), exist_ok=True)
        shutil.copyfile(os.path.join(L.ROOT, rel), os.path.join(R, rel))
    pin_txt = open(os.path.join(L.ROOT, "cmake", "oracle_pin.txt")).read()
    pin = L.parse_kv_strict(os.path.join(L.ROOT, "cmake", "oracle_pin.txt"))
    sha = {}
    for v in RC.ORACLE_VARIANTS:
        e = os.path.join(R, "oracle", "build", v, "swan.exe")
        os.makedirs(os.path.dirname(e), exist_ok=True)
        with open(e, "wb") as f:
            f.write(f"synthetic {v} ELF built under another toolchain prefix ({mode})\n".encode())
        sha[v] = L.sha256(e)
    if mode == "exact":
        man["reference"]["serial_exe_sha256"] = sha["serial"]
        pin_txt = re.sub(r"^exe_sha256: [0-9a-f]{64}$", "exe_sha256: " + sha["serial"], pin_txt, flags=re.M)
    os.makedirs(os.path.join(R, "cmake"), exist_ok=True)
    with open(os.path.join(R, "cmake", "oracle_pin.txt"), "w") as f:
        f.write(pin_txt)
    flags = {"serial": pin["flags"], "ref64": man["reference"]["ref64_flags"], "fma": RC.FMA_FLAGS}
    pat = {"serial": RC.ORACLE_PATCHES_SHA256, "ref64": RC.ORACLE_PATCHES_SHA256, "fma": RC.PRISTINE_PATCHES}
    for v in RC.ORACLE_VARIANTS:
        with open(os.path.join(R, "oracle", "build", f"{v}.fingerprint"), "w") as f:
            f.write(f"variant: {v}\nflags: {flags[v]}\ncompiler: {pin['compiler']}\ntarball_sha256: {pin['tarball_sha256']}\n"
                    f"patches_sha256: {pat[v]}\ncompile_lines: {RC.ORACLE_COMPILE_LINES}\nexe_sha256: {sha[v]}\n")
        with open(os.path.join(R, "oracle", "build", f"{v}.build.log"), "w") as f:
            f.write("synthetic build log\n")
    cb = L.load_strict(os.path.join(L.HERE, "v4_bands.json"))
    if mode == "exact":
        for e in cb["anchors"].values():
            e["attestation"].update(serial_exe_sha256=sha["serial"], ref64_exe_sha256=sha["ref64"])
    rb = copy.deepcopy(cb)
    rb["manifest_sha256"] = "e" * 64                                    # the one top-level key that may always differ
    for e in rb["anchors"].values():
        e["attestation"].update(serial_exe_sha256=sha["serial"], ref64_exe_sha256=sha["ref64"])
    os.makedirs(os.path.join(R, "tests", "v4_prod"), exist_ok=True)
    L.dump(cb, os.path.join(R, "tests", "v4_prod", "v4_bands.json"))
    os.makedirs(W, exist_ok=True)
    L.dump(rb, os.path.join(W, "v4_bands.json"))
    for c in sorted({a["case"] for a in man["anchors"]}):
        rd = os.path.join(W, "runs", f"{c}-serial")
        os.makedirs(rd, exist_ok=True)
        outs = {}
        for fn in (f"{c}.mat", "swg_final.hot") + (("nestbnd_20260320_06",) if c == "canairy_parent" else ()):
            with open(os.path.join(rd, fn), "wb") as f:
                f.write(f"{c} {fn} reference bytes\n".encode())
            outs[fn] = L.sha256(os.path.join(rd, fn))
        os.makedirs(os.path.join(R, "tests", "cases", c), exist_ok=True)
        L.dump({"name": c, "reference": {"variant": "serial", "exe_sha256": man["reference"]["serial_exe_sha256"], "outputs": outs}},
               os.path.join(R, "tests", "cases", c, "case.json"))
    return R, W, man


def _host_detail(mode, pin, **kw):
    """A passing v4_receipt.host_attestation() document (as v4_score.py records it in gate.json / cache_check.json)."""
    d = {"host_attestation": mode, "mode_by_fingerprints": mode, "pinned_serial_exe_sha256": pin,
         "serial_exe_sha256": pin if mode == "exact_elf_pin" else "013bcd2f" + "a" * 56, "ref64_exe_sha256": "91" * 32,
         "fma_exe_sha256": "f0" * 32, "fingerprints_ok": True, "bands_content_identical": True, "reference_outputs_ok": True,
         "reference_outputs_checked": 19, "reference_cases": ["canairy_nest", "canairy_parent", "haringvliet01", "m1b_wind_cap"],
         "errors": [], "band_float_diffs": 0, "max_band_abs_diff": 0.0, "max_band_rel_diff": 0.0, "max_band_tol_ratio": 0.0}
    d.update(kw)
    return d


_HOST_DETAIL_TAMPER = (   # (key, value) of a cross_host_bitexact_hotfiles detail; "PIN" = the manifest pin
    ("fingerprints_ok", False), ("fingerprints_ok", 1), ("bands_content_identical", False), ("bands_content_identical", 1),
    ("reference_outputs_ok", False), ("reference_outputs_ok", 1.0), ("mode_by_fingerprints", "exact_elf_pin"),
    ("host_attestation", "exact_elf_pin"), ("pinned_serial_exe_sha256", "0" * 64), ("serial_exe_sha256", "PIN"),
    ("serial_exe_sha256", "XYZ"), ("ref64_exe_sha256", None), ("fma_exe_sha256", "F0" * 32), ("errors", ["TAMPERED ORACLE"]),
    ("errors", None), ("errors", {}), ("reference_cases", ["canairy_parent", "haringvliet01"]),
    ("reference_cases", ["canairy_nest", "canairy_parent", "haringvliet01", 123]),
    ("reference_cases", ["canairy_nest", "canairy_parent", "haringvliet01", True]),
    ("reference_cases", ["canairy_nest", "canairy_parent", "haringvliet01", "haringvliet01"]),
    ("reference_cases", ["canairy_nest", "canairy_parent", "haringvliet01", ""]), ("reference_cases", "canairy_nest"),
    ("reference_cases", []), ("reference_outputs_checked", 19.0), ("reference_outputs_checked", True),
    ("reference_outputs_checked", 2),
    # E40c (lane m2-cp2-sm120-fixes): forged / malformed band float-difference statistics (detail has band_float_diffs 0)
    ("band_float_diffs", True), ("band_float_diffs", -1), ("band_float_diffs", 7.0), ("band_float_diffs", None),
    ("max_band_abs_diff", 0), ("max_band_abs_diff", -1e-17), ("max_band_abs_diff", "1.1e-16"), ("max_band_abs_diff", 1.1e-16),
    ("max_band_rel_diff", 1e-12), ("max_band_rel_diff", False),
    ("max_band_tol_ratio", 1.5), ("max_band_tol_ratio", True), ("max_band_tol_ratio", 0.5))

# E40c: the REAL sm120-host (Ubuntu glibc) vs dev-host (Fedora glibc) ref64 differences, verbatim from the live CP2 run
# $SWG_DATA/cp2_sm120/run-82e536b704e2/v4_xhost/cache_check.json host_attestation_detail.errors ("rebuilt != committed"; the
# scorer lists the first 8 paths).  The rebuilt ref64 hot_sha256 is printed truncated to 40 hex there; the probe pads it to 64.
_SM120HOST_A1 = "A1_long_fetch_wind"
_SM120HOST_REF64_HOT40 = "1cd49bd1388d3847cc03ecb31c0a892e82c1fa30"
_SM120HOST_DIFFS = (   # (path below anchors/A1_long_fetch_wind/bands, rebuilt on sm120-host, committed on dev-host)
    (("all_energetic", "action", "rms"), 1.3770980168241783e-08, 1.3770980168235806e-08),
    (("all_energetic", "action", "signed_bias_mean"), -4.649265930616227e-11, -4.649265938331159e-11),
    (("all_energetic", "dir", "rms"), 1.877498453953732e-05, 1.8774984539658367e-05),
    (("all_energetic", "dspr", "ref64_abs_max"), 19.081246927390502, 19.08124692739056),
    (("all_energetic", "dspr", "rms"), 8.378140637126282e-06, 8.37814063731039e-06),
    (("all_energetic", "dspr", "signed_bias_mean"), 3.1306121107792307e-06, 3.1306121110845976e-06),
    (("all_energetic", "hs", "band"), 9.69652878102245e-07, 9.696528782132674e-07),
)


def _sm120host_rebuilt(b):
    """apply the real sm120-host ref64 differences to a rebuilt band document (in place)"""
    a = b["anchors"][_SM120HOST_A1]
    a["attestation"]["hot_sha256"]["ref64"] = _SM120HOST_REF64_HOT40 + "0" * 24
    for path_, rebuilt, _ in _SM120HOST_DIFFS:
        _set_path(a["bands"], path_, rebuilt)


def host_detail_unit():
    """r1 (Neon Pass-1 A1, A2, minors #2/#3): the ONE strict host attestation validator (v4_receipt.host_attestation_detail_ok)
    and its standard-library twin in tests/perf/cp2_score.py (loaded from the same source), type-exact band / cache_check
    comparison, and run.json exit_code / severe as exact ints."""
    sys.path.insert(0, os.path.join(LIVE_ROOT, "tests", "perf"))
    import cp2_score as CS
    import v4_score as VS
    man = L.load_strict(J.MAN_PATH)
    pin = man["reference"]["serial_exe_sha256"]
    for mode in RC.HOST_MODES:
        ok, why = RC.host_attestation_detail_ok(mode, _host_detail(mode, pin), pin)
        check(f"control (A1): validator accepts a passing {mode} detail", ok, why)
        check(f"control (A1): cp2_score uses the same validator ({mode})", CS.v4_host_attestation_ok(mode, _host_detail(mode, pin), pin) == (ok, why))
    check("control (A1): cp2_score loaded host_attestation_detail_ok from tests/v4_prod/v4_receipt.py",
          CS._v4_shared()["host_attestation_detail_ok"].__code__.co_filename == CS.V4_RECEIPT
          and tuple(CS._v4_shared()["HOST_DETAIL_KEYS"]) == RC.HOST_DETAIL_KEYS)
    mode = "cross_host_bitexact_hotfiles"
    for k, v in _HOST_DETAIL_TAMPER:
        dd = _host_detail(mode, pin, **{k: pin if v == "PIN" else v})
        r1, r2 = RC.host_attestation_detail_ok(mode, dd, pin), CS.v4_host_attestation_ok(mode, dd, pin)
        check(f"negative (A1): detail {k}={str(v)[:30]} -> v4_receipt AND cp2_score refuse", r1[0] is False and r2 == r1, (r1, r2))
    for name, args in (("mode True", (True, _host_detail(mode, pin), pin)), ("mode None", (None, _host_detail(mode, pin), pin)),
                       ("detail list", (mode, [], pin)), ("pin not 64-hex", (mode, _host_detail(mode, "x"), "x")),
                       ("extra key", (mode, _host_detail(mode, pin, note=1), pin)),
                       ("exact_elf_pin with another ELF", ("exact_elf_pin", _host_detail("exact_elf_pin", pin, serial_exe_sha256="1" * 64), pin))):
        r = RC.host_attestation_detail_ok(*args)
        check(f"negative (A1): validator refuses {name}", r[0] is False, r)
    dd = _host_detail(mode, pin)
    dd.pop("fma_exe_sha256")
    check("negative (A1): validator refuses a missing key", RC.host_attestation_detail_ok(mode, dd, pin)[0] is False)
    # E40c: band float-difference statistics -- a genuine cross-host record passes; exact_elf_pin admits none
    real = dict(band_float_diffs=7, max_band_abs_diff=5.861977570020827e-14, max_band_rel_diff=1.6593447e-09, max_band_tol_ratio=0.3)
    r = RC.host_attestation_detail_ok(mode, _host_detail(mode, pin, **real), pin)
    check("control (E40c): cross-host detail with 7 tolerated ref64 libm float diffs passes (v4_receipt AND cp2_score)",
          r[0] is True and CS.v4_host_attestation_ok(mode, _host_detail(mode, pin, **real), pin) == r, r)
    for k, v in (("band_float_diffs", 1), ("max_band_abs_diff", 1.1e-16), ("max_band_tol_ratio", 0.01)):
        ex = _host_detail("exact_elf_pin", pin, **{k: v})
        r1, r2 = RC.host_attestation_detail_ok("exact_elf_pin", ex, pin), CS.v4_host_attestation_ok("exact_elf_pin", ex, pin)
        check(f"negative (E40c): exact_elf_pin detail {k}={v!r} -> refused (exact pin stays bit-exact)", r1[0] is False and r2 == r1, r1)
    for k, v in (("max_band_tol_ratio", 1.0000001), ("max_band_abs_diff", 0.0), ("max_band_rel_diff", 2.5),
                 ("max_band_rel_diff", float("inf")), ("max_band_abs_diff", float("nan"))):
        r = RC.host_attestation_detail_ok(mode, _host_detail(mode, pin, **dict(real, **{k: v})), pin)
        check(f"negative (E40c): cross-host detail {k}={v!r} (7 diffs) -> refused", r[0] is False, r)
    # cache_check.json (v4_score c1): type-exact
    ha = _host_detail(mode, pin)
    check("control (A2): cache_check.json == re-derived detail", VS.cache_check_matches(
        {"host_attestation": mode, "host_attestation_detail": copy.deepcopy(ha)}, mode, ha))
    for k, v in (("fingerprints_ok", 1), ("reference_outputs_checked", 19.0), ("bands_content_identical", 1.0),
                 ("reference_cases", ha["reference_cases"][::-1]), ("errors", [])):
        rep = {"host_attestation": mode, "host_attestation_detail": dict(copy.deepcopy(ha), **{k: v})}
        same = RC.exact_equal(rep["host_attestation_detail"], ha)
        if k == "errors":
            check("control (A2): equal empty error lists stay equal", same and VS.cache_check_matches(rep, mode, ha))
            continue
        check(f"negative (A2): cache_check.json {k}={v!r} != re-derived -> c1 mismatch", not same and not VS.cache_check_matches(rep, mode, ha))
    check("negative (A2): cache_check.json host_attestation of another type", not VS.cache_check_matches(
        {"host_attestation": [mode], "host_attestation_detail": ha}, mode, ha))
    # exact_equal / _diff_paths
    for a_, b_, want in ((True, 1, False), (0, False, False), (18, 18.0, False), (-0.0, 0.0, False), ([1, True], [1, 1], False),
                         ({"a": [{"b": 1}]}, {"a": [{"b": 1.0}]}, False), ([1, 2], [1, 2, 3], False), ({"a": 1}, {"a": 1, "b": 1}, False),
                         ({"a": [1.5, {"c": None}]}, {"a": [1.5, {"c": None}]}, True), (None, None, True)):
        check(f"exact_equal({a_!r}, {b_!r}) is {want} (A2)", RC.exact_equal(a_, b_) is want)
    cb = L.load_strict(os.path.join(L.HERE, "v4_bands.json"))
    for name, path_, val in _A2_BAND_PROBES:
        rb = copy.deepcopy(cb)
        _set_path(rb, path_, val)
        bm = RC.bands_mismatch(rb, cb, "exact_elf_pin", {})
        check(f"negative (A2): rebuilt {name} -> bands_mismatch non-empty (exact_elf_pin)", bm != [], bm[:1])
    # minor #3: run.json exit_code / severe exact ints
    d = tempfile.mkdtemp(prefix="v4runjson_")
    try:
        for name, doc, want in (("exit_code 0, severe 0", {"exit_code": 0, "norm_end": True, "severe": 0}, True),
                                ("no severe key", {"exit_code": 0, "norm_end": True}, True),
                                ("exit_code false", {"exit_code": False, "norm_end": True}, False),
                                ("exit_code false, severe false", {"exit_code": False, "norm_end": True, "severe": False}, False),
                                ("severe false", {"exit_code": 0, "norm_end": True, "severe": False}, False),
                                ("exit_code 0.0", {"exit_code": 0.0, "norm_end": True}, False),
                                ("severe 0.0", {"exit_code": 0, "norm_end": True, "severe": 0.0}, False),
                                ("exit_code null", {"exit_code": None, "norm_end": True}, False),
                                ("exit_code 1", {"exit_code": 1, "norm_end": True}, False),
                                ("norm_end 1", {"exit_code": 0, "norm_end": 1}, False),
                                ("a list document", [0], False)):
            p_ = os.path.join(d, "run.json")
            L.dump(doc, p_)
            r = RC.run_json_ok(p_)
            check(f"{'control' if want else 'negative'} (minor #3): run.json {name} -> run_json_ok {want}", r[0] is want, r)
    finally:
        shutil.rmtree(d, ignore_errors=True)


def _set_path(doc, path_, val):
    x = doc
    for k in path_[:-1]:
        x = x[k]
    x[path_[-1]] = val


_A2_BAND_PROBES = (   # (name, path, type-different value that compares == in Python) -- Neon Pass-1 A2 (8 probes) + list / -0.0
    ("A3 attestation.deck_edit_proof = 1 (int for true)", ("anchors", "A3_crossing_swell_dia_triads", "attestation", "deck_edit_proof"), 1),
    ("A3 attestation.iterations.ref64 = 18.0", ("anchors", "A3_crossing_swell_dia_triads", "attestation", "iterations", "ref64"), 18.0),
    ("A3 strata_sizes.breaker = float", ("anchors", "A3_crossing_swell_dia_triads", "strata_sizes", "breaker"), 1193.0),
    ("A1 strata_sizes.lee = false (bool for 0)", ("anchors", "A1_long_fetch_wind", "strata_sizes", "lee"), False),
    ("A1 precision.serial32.is_f8 = 0 (int for false)", ("anchors", "A1_long_fetch_wind", "precision", "serial32", "is_f8"), 0),
    ("A1 precision.serial32.share_not_f32 = 0 (int for 0.0)", ("anchors", "A1_long_fetch_wind", "precision", "serial32", "share_not_f32"), 0),
    ("A3 n_points = float", ("anchors", "A3_crossing_swell_dia_triads", "n_points"), 5164.0),
    ("A1 bands.lee.action.empty = 1 (int for true)", ("anchors", "A1_long_fetch_wind", "bands", "lee", "action", "empty"), 1),
    ("A4 parent mask_branch.points[0].ix = float (list element)", ("anchors", "A4_spherical_parent", "mask_branch", "points", 0, "ix"), 153.0),
    ("A4 parent mask_branch.points[0].hs_ref64 = 0 (int in a list)", ("anchors", "A4_spherical_parent", "mask_branch", "points", 0, "hs_ref64"), 0),
    ("A1 precision.serial32.share_not_f32 = -0.0", ("anchors", "A1_long_fetch_wind", "precision", "serial32", "share_not_f32"), -0.0),
)


def xhost_unit():
    """lane m2-cp2-v4-xhost: cross-host oracle attestation (v4_receipt.oracle_attestation / bands_mismatch / reference_outputs /
    host_attestation) on synthetic roots.  Controls: exact_elf_pin and cross_host_bitexact_hotfiles PASS.  Negatives: every
    fingerprint key (tarball, patches, flags, compile lines, live exe), every band field (1-byte hot_sha256, nest chain,
    iterations, band, strata, flags, extra / missing keys, host ELF not bound to the local fingerprints), every case.json
    reference output (1-char hash, 1-byte run output, missing file, missing outputs, wrong reference ELF), and a non-exact ELF
    under exact_elf_pin.  Each negative must leave host_attestation None with a non-empty error list."""
    def ffp(v, old, new):
        def e(R, W, man):
            p = os.path.join(R, "oracle", "build", f"{v}.fingerprint")
            t = open(p).read()
            assert old in t, (v, old)
            with open(p, "w") as f:
                f.write(t.replace(old, new, 1))
        return e

    def fbands(fn, an="A3_crossing_swell_dia_triads"):
        def e(R, W, man):
            p = os.path.join(W, "v4_bands.json")
            b = L.load_strict(p)
            fn(b["anchors"][an]) if an else fn(b)
            L.dump(b, p)
        return e

    def fcase(c, fn):
        def e(R, W, man):
            p = os.path.join(R, "tests", "cases", c, "case.json")
            d = L.load_strict(p)
            fn(d["reference"])
            L.dump(d, p)
        return e

    def flip(h):
        return h[:-1] + ("0" if h[-1] != "0" else "1")

    def fbyte(path_fn):
        def e(R, W, man):
            p = path_fn(R, W)
            with open(p, "rb") as f:
                b = bytearray(f.read())
            b[0] ^= 1
            with open(p, "wb") as f:
                f.write(bytes(b))
        return e

    def hot(k):
        return lambda a: a["attestation"]["hot_sha256"].update({k: flip(a["attestation"]["hot_sha256"][k])})
    tamper = [
        ("serial.fingerprint tarball_sha256 1-char diff", ffp("serial", "tarball_sha256: 325c", "tarball_sha256: 425c")),
        ("ref64.fingerprint tarball_sha256 1-char diff", ffp("ref64", "tarball_sha256: 325c", "tarball_sha256: 425c")),
        ("cmake/oracle_pin.txt tarball != oracle/SHA256SUMS (all fingerprints follow)", _pin_tarball_edit),
        ("serial.fingerprint patches_sha256 1-char diff", ffp("serial", "patches_sha256: 7975", "patches_sha256: 8975")),
        ("ref64.fingerprint patches_sha256 1-char diff", ffp("ref64", "patches_sha256: 7975", "patches_sha256: 8975")),
        ("fma.fingerprint patches_sha256 not pristine", ffp("fma", "patches_sha256: none (pristine source)", "patches_sha256: " + RC.ORACLE_PATCHES_SHA256)),
        ("live oracle/patches/*.patch 1 byte appended", _patch_append),
        ("serial.fingerprint flags -O2", ffp("serial", "flags: -O\n", "flags: -O2\n")),
        ("ref64.fingerprint flags -O2", ffp("ref64", "flags: -O -fdefault-real-8 -fdefault-double-8", "flags: -O2 -fdefault-real-8 -fdefault-double-8")),
        ("fma.fingerprint flags -O3", ffp("fma", "flags: -O2 ", "flags: -O3 ")),
        ("ref64.fingerprint compile_lines 71", ffp("ref64", "compile_lines: 72", "compile_lines: 71")),
        ("serial.fingerprint variant ref64", ffp("serial", "variant: serial", "variant: ref64")),
        ("serial swan.exe 1 byte changed (exe_sha256 != fingerprint)", fbyte(lambda R, W: os.path.join(R, "oracle", "build", "serial", "swan.exe"))),
        ("fma swan.exe 1 byte changed (exe_sha256 != fingerprint)", fbyte(lambda R, W: os.path.join(R, "oracle", "build", "fma", "swan.exe"))),
        ("rebuilt hot_sha256.serial 1-char diff", fbands(hot("serial"))),
        ("rebuilt hot_sha256.serialstrip 1-char diff", fbands(hot("serialstrip"))),
        ("rebuilt nest_chain SERIAL parent NESTOUT 1-char diff", fbands(lambda a: a["attestation"]["nest_chain"].update(
            serial_parent_nestout_sha256=flip(a["attestation"]["nest_chain"]["serial_parent_nestout_sha256"])), "A4_spherical_nest")),
        ("rebuilt nest_chain serial_parent_equals_ref64 flipped", fbands(lambda a: a["attestation"]["nest_chain"].update(
            serial_parent_equals_ref64_parent_nestout=True), "A4_spherical_nest")),
        ("rebuilt breaker Hs band + 1e-9 (absolute drift)", fbands(lambda a: a["bands"]["breaker"]["hs"].update(band=a["bands"]["breaker"]["hs"]["band"] + 1e-9))),
        ("rebuilt A1 dspr ref64_abs_max x (1 + 1e-9) (relative drift)", fbands(lambda a: a["bands"]["all_energetic"]["dspr"].update(
            ref64_abs_max=a["bands"]["all_energetic"]["dspr"]["ref64_abs_max"] * (1 + 1e-9)), "A1_long_fetch_wind")),
        ("rebuilt A1 hs band -> -hs band (sign flip)", fbands(lambda a: a["bands"]["all_energetic"]["hs"].update(
            band=-a["bands"]["all_energetic"]["hs"]["band"]), "A1_long_fetch_wind")),
        ("rebuilt iterations ref64 +1", fbands(lambda a: a["attestation"]["iterations"].update(ref64=a["attestation"]["iterations"]["ref64"] + 1))),
        ("rebuilt deck_edit_proof false", fbands(lambda a: a["attestation"].update(deck_edit_proof=False))),
        ("rebuilt ref64_flags -O2", fbands(lambda a: a["attestation"].update(ref64_flags="-O2"))),
        ("rebuilt strata_sizes breaker +1", fbands(lambda a: a["strata_sizes"].update(breaker=a["strata_sizes"]["breaker"] + 1))),
        ("rebuilt mask_branch n +1", fbands(lambda a: a["mask_branch"].update(n=a["mask_branch"]["n"] + 1))),
        ("rebuilt precision share_not_f32 changed", fbands(lambda a: a["precision"]["ref64"].update(share_not_f32=0.5))),
        ("rebuilt transect_bins action band changed", fbands(lambda a: a["transect_bins"]["breaker"]["action_bin"].update(band=1.0))),
        ("rebuilt hs_vs_mat changed", fbands(lambda a: a.update(hs_vs_mat=None))),
        ("rebuilt n_points +1", fbands(lambda a: a.update(n_points=a["n_points"] + 1))),
        ("rebuilt extra attestation key", fbands(lambda a: a["attestation"].update(host="sm120-host"))),
        ("rebuilt anchor removed", fbands(lambda b: b["anchors"].pop("A1_long_fetch_wind"), None)),
        *[(f"A2 type probe: {nm_}", fbands(lambda b, p_=pt_, v_=val_: _set_path(b, p_, v_), None)) for nm_, pt_, val_ in _A2_BAND_PROBES],
        ("rebuilt top-level verdict FAIL", fbands(lambda b: b.update(verdict="FAIL"), None)),
        ("rebuilt serial_exe_sha256 = dev-host pin (not the local fingerprint)",
         fbands(lambda a: a["attestation"].update(serial_exe_sha256="bbd80445984023a905c26d6f2c684ad087bd3afe2ff33cab4f0aeef397c7302f"))),
        ("rebuilt ref64_exe_sha256 not 64-hex", fbands(lambda a: a["attestation"].update(ref64_exe_sha256="XYZ"))),
        ("rebuilt ref64_exe_sha256 missing", fbands(lambda a: a["attestation"].pop("ref64_exe_sha256"))),
        ("case.json haringvliet01 swg_final.hot reference 1-char diff",
         fcase("haringvliet01", lambda r: r["outputs"].update({"swg_final.hot": flip(r["outputs"]["swg_final.hot"])}))),
        ("case.json canairy_parent nestbnd reference 1-char diff",
         fcase("canairy_parent", lambda r: r["outputs"].update({"nestbnd_20260320_06": flip(r["outputs"]["nestbnd_20260320_06"])}))),
        ("case.json canairy_nest reference.outputs removed (required case)", fcase("canairy_nest", lambda r: r.pop("outputs"))),
        ("case.json canairy_parent reference.exe_sha256 not the pin", fcase("canairy_parent", lambda r: r.update(exe_sha256="1" * 64))),
        ("case.json haringvliet01 output name with a path", fcase("haringvliet01", lambda r: r["outputs"].update({"../x": "1" * 64}))),
        ("serial run canairy_nest swg_final.hot 1 byte changed",
         fbyte(lambda R, W: os.path.join(W, "runs", "canairy_nest-serial", "swg_final.hot"))),
        ("serial run haringvliet01 .mat 1 byte changed", fbyte(lambda R, W: os.path.join(W, "runs", "haringvliet01-serial", "haringvliet01.mat"))),
        ("serial run canairy_parent nestbnd missing", lambda R, W, man: os.remove(os.path.join(W, "runs", "canairy_parent-serial", "nestbnd_20260320_06"))),
        ("cmake/oracle_pin.txt exe_sha256 != manifest pin", lambda R, W, man: man["reference"].update(serial_exe_sha256="2" * 64)),
    ]
    xonly = [
        ("rebuilt hot_sha256.ref64 not a 64-hex hash (cross: may differ, never malformed)", fbands(lambda a: a["attestation"]["hot_sha256"].update(ref64="XYZ"))),
        ("rebuilt hot_sha256.ref64 missing (cross)", fbands(lambda a: a["attestation"]["hot_sha256"].pop("ref64"))),
        ("rebuilt nest_chain ref64 NESTOUT not 64-hex (cross)", fbands(lambda a: a["attestation"]["nest_chain"].update(
            ref64_parent_nestout_sha256=None), "A4_spherical_nest")),
        ("real sm120-host ref64 diffs + serial hotfile 1-char diff (cross)", fbands(lambda b: (_sm120host_rebuilt(b),
            hot("serial")(b["anchors"]["A2_steep_bar_breaking"])), None)),
        ("real sm120-host ref64 diffs + A1 hs band +1e-9 (cross)", fbands(lambda b: (_sm120host_rebuilt(b),
            b["anchors"][_SM120HOST_A1]["bands"]["all_energetic"]["hs"].update(band=9.69652878102245e-07 + 1e-9)), None)),
        ("real sm120-host ref64 diffs + a band float turned into an int (cross)", fbands(lambda b: (_sm120host_rebuilt(b),
            b["anchors"][_SM120HOST_A1]["bands"]["all_energetic"]["dspr"].update(ref64_abs_max=19)), None)),
        ("committed bands serial_exe_sha256 != manifest pin (cross)",
         lambda R, W, man: _jedit_file(os.path.join(R, "tests", "v4_prod", "v4_bands.json"),
                                       lambda b: b["anchors"]["A2_steep_bar_breaking"]["attestation"].update(serial_exe_sha256="3" * 64))),
    ]
    eonly = [
        ("rebuilt hot_sha256.ref64 1-char diff (exact_elf_pin: bit-exact)", fbands(hot("ref64"))),
        ("rebuilt nest_chain ref64 parent NESTOUT 1-char diff (exact_elf_pin)", fbands(lambda a: a["attestation"]["nest_chain"].update(
            ref64_parent_nestout_sha256=flip(a["attestation"]["nest_chain"]["ref64_parent_nestout_sha256"])), "A4_spherical_nest")),
        ("rebuilt breaker Hs band 1 ulp (exact_elf_pin)", fbands(lambda a: a["bands"]["breaker"]["hs"].update(band=float(np.nextafter(a["bands"]["breaker"]["hs"]["band"], 1.0))))),
        ("real sm120-host 1.1e-16 ref64 diffs under exact_elf_pin", fbands(_sm120host_rebuilt, None)),
        ("non-exact ELF under exact_elf_pin: local ref64 rebuilt, rebuilt bands carry its ELF (!= committed)",
         lambda R, W, man: _rebuild_variant(R, "ref64", W)),
        ("exact_elf_pin: local ref64 rebuilt, rebuilt bands still name the committed ELF (not the local fingerprint)",
         lambda R, W, man: _rebuild_variant(R, "ref64")),
        ("non-exact ELF under exact_elf_pin: rebuilt serial_exe_sha256 != committed",
         fbands(lambda a: a["attestation"].update(serial_exe_sha256="4" * 64))),
        ("serial ELF swapped after the runs (fingerprint updated): cross-host mode, rebuilt bands bound to the old ELF",
         lambda R, W, man: _rebuild_variant(R, "serial")),
    ]
    d = tempfile.mkdtemp(prefix="v4xhost_")
    try:
        for mode, want in (("cross", "cross_host_bitexact_hotfiles"), ("exact", "exact_elf_pin")):
            R, W, man = _xhost_fixture(os.path.join(d, mode + "_ctl"), mode)
            ha = RC.host_attestation(W, man, root=R)
            m_, fe, _ = RC.oracle_attestation(man, R)
            check(f"control (xhost): {mode} host -> host_attestation {want}", ha["host_attestation"] == want and not ha["errors"]
                  and ha["reference_outputs_checked"] == 11 and ha["reference_outputs_ok"] and ha["bands_content_identical"]
                  and m_ == want and not fe, ha)
            check(f"control (xhost): {mode} host -> receipt attest_errors() empty", RC.attest_errors(man, R) == [], RC.attest_errors(man, R))
            hv = RC.host_attestation_detail_ok(want, ha, man["reference"]["serial_exe_sha256"])
            check(f"control (A1): the real {mode} host_attestation() document passes the shared strict validator", hv[0], hv)
            for i, (name, edit) in enumerate(tamper + (xonly if mode == "cross" else eonly)):
                R, W, man = _xhost_fixture(os.path.join(d, f"{mode}{i}"), mode)
                edit(R, W, man)
                ha = RC.host_attestation(W, man, root=R)
                check(f"negative (xhost {mode}): {name} -> host_attestation None", ha["host_attestation"] is None and ha["errors"]
                      and RC.host_attestation_detail_ok(want, ha, man["reference"]["serial_exe_sha256"])[0] is False,
                      (ha["host_attestation"], ha["errors"][:2]))
                shutil.rmtree(os.path.join(d, f"{mode}{i}"), ignore_errors=True)
        xhost_libm_unit(d, fbands, hot, flip)
        R, W, man = _xhost_fixture(os.path.join(d, "fp"), "cross")
        ffp("serial", "flags: -O\n", "flags: -O2\n")(R, W, man)
        check("negative (xhost): a fingerprint flag error is an `attestation` error of the oracles receipt",
              any(e.startswith("attestation") and "flags" in e for e in RC.attest_errors(man, R)), RC.attest_errors(man, R))
        check("negative (xhost): bands_mismatch without a mode -> refused", RC.bands_mismatch({}, {}, None, {}) != [])
        cb = L.load_strict(os.path.join(L.HERE, "v4_bands.json"))
        check("control (xhost): committed bands vs themselves under exact_elf_pin -> identical",
              RC.bands_mismatch(cb, copy.deepcopy(cb), "exact_elf_pin", {}) == [])
    finally:
        shutil.rmtree(d, ignore_errors=True)


def xhost_libm_unit(d, fbands, hot, flip):
    """E40c (lane m2-cp2-sm120-fixes): the REAL sm120-host ref64 libm differences (1.1e-16 in A1 hs band, 7 float band
    fields, the ref64 hotfile hash) are accepted ONLY under cross_host_bitexact_hotfiles, with the maxima recorded; the ref64
    hash / 1-ULP controls; a forged max_band_rel_diff in cache_check.json fails v4_score c1 (type-exact re-derivation)."""
    import v4_score as VS
    sys.path.insert(0, os.path.join(LIVE_ROOT, "tests", "perf"))
    import cp2_score as CS
    mode = "cross_host_bitexact_hotfiles"
    rp = os.path.join(os.environ.get("SWG_DATA", os.path.expanduser("~/src/swan_gpu_data")), "cp2_sm120", "run-82e536b704e2",
                      "v4_xhost", "cache_check.json")
    if os.path.isfile(rp):   # provenance: the literals above are the live run's (first 8 listed paths)
        errs = L.load_strict(rp)["host_attestation_detail"]["errors"]
        lit = [f"bands differ: /anchors/{_SM120HOST_A1}/bands/{'/'.join(p_)}: {a_!r} != {b_!r}" for p_, a_, b_ in _SM120HOST_DIFFS]
        check("control (E40c): the sm120-host literals are verbatim the live run's cache_check.json errors",
              all(x in errs for x in lit) and any(_SM120HOST_REF64_HOT40 in x for x in errs), errs[:3])
    R, W, man = _xhost_fixture(os.path.join(d, "libm"), "cross")
    fbands(_sm120host_rebuilt, None)(R, W, man)
    ha = RC.host_attestation(W, man, root=R)
    want_abs = max(abs(a_ - b_) for _, a_, b_ in _SM120HOST_DIFFS)
    want_rel = max(abs(a_ - b_) / max(abs(a_), abs(b_)) for _, a_, b_ in _SM120HOST_DIFFS)
    check("control (E40c): real sm120-host ref64 libm diffs -> cross_host_bitexact_hotfiles PASS, 7 floats tolerated, maxima recorded",
          ha["host_attestation"] == mode and not ha["errors"] and ha["band_float_diffs"] == 7 and ha["max_band_abs_diff"] == want_abs
          and ha["max_band_rel_diff"] == want_rel and 0.0 < ha["max_band_tol_ratio"] <= 1.0 and ha["reference_outputs_ok"] is True
          and ha["bands_content_identical"] is True, {k: ha.get(k) for k in ("host_attestation", "errors", "band_float_diffs",
                                                                              "max_band_abs_diff", "max_band_rel_diff", "max_band_tol_ratio")})
    hb = [x for x in _SM120HOST_DIFFS if x[0] == ("all_energetic", "hs", "band")][0]
    check("control (E40c): the 1.1e-16 A1 hs band difference is one of them", abs(abs(hb[1] - hb[2]) - 1.1e-16) < 1e-17, hb)
    check("control (E40c): the strict validator accepts the real cross-host document",
          RC.host_attestation_detail_ok(mode, ha, man["reference"]["serial_exe_sha256"])[0] is True)
    rep = {"host_attestation": mode, "host_attestation_detail": copy.deepcopy(ha)}
    check("control (E40c): cache_check.json == re-derived detail", VS.cache_check_matches(rep, mode, ha))
    for k, v in (("max_band_rel_diff", 1e-12), ("max_band_rel_diff", ha["max_band_rel_diff"] * 0.5), ("max_band_abs_diff", 0.0),
                 ("band_float_diffs", 6), ("max_band_tol_ratio", 0.0)):
        forged = {"host_attestation": mode, "host_attestation_detail": dict(copy.deepcopy(ha), **{k: v})}
        check(f"negative (E40c): forged cache_check.json {k}={v!r} != re-derived -> v4_score c1 mismatch",
              not VS.cache_check_matches(forged, mode, ha))
    # the allowance boundary, pre-registered (manager, lane contract): |a - b| <= max(1e-12, 1e-11 max(|a|, |b|))
    cb = L.load_strict(os.path.join(L.HERE, "v4_bands.json"))
    big = cb["anchors"][_SM120HOST_A1]["bands"]["all_energetic"]["dspr"]["ref64_abs_max"]    # ~19.08: rel term rules
    small = cb["anchors"][_SM120HOST_A1]["bands"]["all_energetic"]["hs"]["band"]             # ~9.7e-7: abs term rules
    for name, path_, base, delta, want_ok in (
            ("dspr ref64_abs_max + 0.9 x rel allowance", ("all_energetic", "dspr", "ref64_abs_max"), big, 0.9e-11 * big, True),
            ("dspr ref64_abs_max + 1.1 x rel allowance", ("all_energetic", "dspr", "ref64_abs_max"), big, 1.1e-11 * big, False),
            ("hs band + 0.9e-12 (abs allowance)", ("all_energetic", "hs", "band"), small, 0.9e-12, True),
            ("hs band + 1.1e-12 (abs allowance)", ("all_energetic", "hs", "band"), small, 1.1e-12, False)):
        rb = copy.deepcopy(cb)
        _set_path(rb["anchors"][_SM120HOST_A1]["bands"], path_, base + delta)
        st, out = RC.new_band_stats(), []
        RC._tol_diff(rb, cb, "", out, st)
        check(f"{'control' if want_ok else 'negative'} (E40c boundary): {name} -> {'accepted' if want_ok else 'refused'} cross-host",
              (out == []) is want_ok and st["band_float_diffs"] == 1 and (st["max_band_tol_ratio"] <= 1.0) is want_ok, (out[:1], st))
    # r1 (Neon Pass-1 A1): non-ref64 floats stay bit-exact cross-host -- +1e-12 on any of them fails closed
    for name, path_ in (("precision/serial32/share_not_f32", ("precision", "serial32", "share_not_f32")),
                        ("strata_rule/energetic_frac", ("strata_rule", "energetic_frac")),
                        ("strata_rule/median_hs_energetic", ("strata_rule", "median_hs_energetic")),
                        ("hs_vs_mat/max_abs_vs_mat_hsig", ("hs_vs_mat", "max_abs_vs_mat_hsig")),
                        ("bands/all_energetic/hs/worst/serial32", ("bands", "all_energetic", "hs", "worst", "serial32"))):
        rb = copy.deepcopy(cb)
        an = rb["anchors"][_SM120HOST_A1]
        o = an
        for k_ in path_[:-1]:
            o = o[k_]
        o[path_[-1]] = o[path_[-1]] + 1e-12
        st, out = RC.new_band_stats(), []
        RC._tol_diff(rb, cb, "", out, st)
        bm = RC.bands_mismatch(rb, cb, "cross_host_bitexact_hotfiles", {}, RC.new_band_stats())
        check(f"negative (r1 A1): {name} + 1e-12 -> refused cross-host (bit-exact, no allowance)",
              len(out) == 1 and "not a ref64-dependent" in out[0] and st["band_float_diffs"] == 0
              and any("not a ref64-dependent" in x for x in bm), (out, bm[:3]))
    for an_, e_ in cb["anchors"].items():
        pts = (e_.get("mask_branch") or {}).get("points") or []
        for i, p_ in enumerate(pts):
            if type(p_.get("hs_serial32")) is float and type(p_.get("hs_ref64")) is float:
                for key, want_ok in (("hs_serial32", False), ("hs_ref64", True)):
                    rb = copy.deepcopy(cb)
                    rb["anchors"][an_]["mask_branch"]["points"][i][key] = p_[key] + 1e-13
                    st, out = RC.new_band_stats(), []
                    RC._tol_diff(rb, cb, "", out, st)
                    check(f"{'control' if want_ok else 'negative'} (r1 A1): mask_branch {key} + 1e-13 -> "
                          f"{'tolerated' if want_ok else 'refused'}", (out == []) is want_ok, out)
                break
        else:
            continue
        break
    # r1 (Neon Pass-1 A2): a near-zero sign crossing (+1e-19 vs -1e-19, rel 2.0) is accepted end-to-end and consistently
    rb = copy.deepcopy(cb)
    rb["anchors"][_SM120HOST_A1]["bands"]["all_energetic"]["action"]["signed_bias_mean"] = 1e-19
    cz = copy.deepcopy(cb)
    cz["anchors"][_SM120HOST_A1]["bands"]["all_energetic"]["action"]["signed_bias_mean"] = -1e-19
    st, out = RC.new_band_stats(), []
    RC._tol_diff(rb, cz, "", out, st)
    pin = "a" * 64
    dz = _host_detail(mode, pin, **st)
    r1, r2 = RC.host_attestation_detail_ok(mode, dz, pin), CS.v4_host_attestation_ok(mode, dz, pin)
    check("control (r1 A2): +1e-19 vs -1e-19 -> _tol_diff accepts (rel 2.0) AND v4_receipt + cp2_score validators accept",
          out == [] and st["max_band_rel_diff"] == 2.0 and r1[0] is True and r2 == r1, (out, st, r1, r2))
    for name, kw in (("rel 2.0000001", dict(band_float_diffs=1, max_band_abs_diff=2e-19, max_band_rel_diff=2.0000001, max_band_tol_ratio=2e-7)),
                     ("rel 1.5 with abs 1.0", dict(band_float_diffs=1, max_band_abs_diff=1.0, max_band_rel_diff=1.5, max_band_tol_ratio=0.5)),
                     ("rel 1.5 with abs 1.1e-12", dict(band_float_diffs=1, max_band_abs_diff=1.1e-12, max_band_rel_diff=1.5, max_band_tol_ratio=0.5))):
        dd = _host_detail(mode, pin, **kw)
        r1, r2 = RC.host_attestation_detail_ok(mode, dd, pin), CS.v4_host_attestation_ok(mode, dd, pin)
        check(f"negative (r1 A2): forged detail {name} -> v4_receipt AND cp2_score refuse", r1[0] is False and r2 == r1, (r1, r2))
    sz = RC.new_band_stats()
    out = []
    RC._tol_diff({"x": -0.0}, {"x": 0.0}, "", out, sz)
    check("negative (E40c): a signed-zero flip is refused even cross-host", out != [], sz)
    # the same real differences are NOT accepted when the serial ELF is the pin (exact_elf_pin) -- see eonly in xhost_unit
    st = RC.new_band_stats()
    cb = L.load_strict(os.path.join(L.HERE, "v4_bands.json"))
    rb = copy.deepcopy(cb)
    _sm120host_rebuilt(rb)
    check("negative (E40c): bands_mismatch(exact_elf_pin) of the real sm120-host diffs is non-empty",
          RC.bands_mismatch(rb, cb, "exact_elf_pin", {}, st) != [] and st["band_float_diffs"] == 0)
    shutil.rmtree(os.path.join(d, "libm"), ignore_errors=True)


def _sub_file(p, old, new):
    t = open(p).read()
    assert old in t, (p, old)
    with open(p, "w") as f:
        f.write(t.replace(old, new, 1))


def _jedit_file(p, fn):
    d = L.load_strict(p)
    fn(d)
    L.dump(d, p)


def _rebuild_variant(R, v, W=None):
    """Another build of variant v lands in oracle/build with a self-consistent fingerprint (new ELF bytes, new exe_sha256);
    with W the rebuilt bands record the new ELF too (as the cache builder would from the runs' run.json)."""
    e = os.path.join(R, "oracle", "build", v, "swan.exe")
    with open(e, "ab") as f:
        f.write(b"rebuilt\n")
    p = os.path.join(R, "oracle", "build", f"{v}.fingerprint")
    t = open(p).read()
    with open(p, "w") as f:
        f.write(re.sub(r"^exe_sha256: [0-9a-f]{64}$", "exe_sha256: " + L.sha256(e), t, flags=re.M))
    if W:
        _jedit_file(os.path.join(W, "v4_bands.json"),
                    lambda b: [x["attestation"].update({f"{v}_exe_sha256": L.sha256(e)}) for x in b["anchors"].values()])


def _pin_tarball_edit(R, W, man):
    for f in [os.path.join(R, "oracle", "build", f"{v}.fingerprint") for v in RC.ORACLE_VARIANTS] + [os.path.join(R, "cmake", "oracle_pin.txt")]:
        _sub_file(f, "tarball_sha256: 325c", "tarball_sha256: 425c")


def _patch_append(R, W, man):
    import glob as _glob
    with open(sorted(_glob.glob(os.path.join(R, "oracle", "patches", "*.patch")))[0], "a") as f:
        f.write("\n")


def main(argv=None):
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))             # r3: a terminated self-test still restores the attestation
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", help="gate work dir (without it: unit-only mode, no work-dir judge / scorer probes)")
    ap.add_argument("--out")
    ap.add_argument("--score-only", action="store_true")
    ap.add_argument("--commit", default="0" * 40)
    ap.add_argument("--mode", default="cpu-selfcheck")
    ap.add_argument("--twin", default="fma")
    ap.add_argument("--exe", default="")
    a = ap.parse_args(argv)
    CTX.update(commit=a.commit, mode=a.mode, twin=a.twin, exe=a.exe)
    snap = _checkout_snapshot()
    kv_parser_unit()
    mirror_unit()
    host_detail_unit()
    xhost_unit()
    gpu_unit()
    gpu_r1_probes()
    gpu_batch_r1_probes()
    ratify_r1_probes()
    if a.work:
        if not a.score_only:
            judge_negatives(a.work)
            rotation_negatives(a.work, a.twin)
        scorer_negatives(a.work)
    check("control (R5): the self-test left the checkout untouched (attestation files bytes + mtime, tracked git status)",
          _checkout_snapshot() == snap)
    nf = sum(not c["ok"] for c in checks)
    doc = {"tool": "test_v4_judge", "verdict": "PASS" if checks and nf == 0 else "FAIL", "n_checks": len(checks), "n_failed": nf, "checks": checks}
    if a.out:
        L.dump(doc, a.out)
    print(f"[v4-judge-selftest] {doc['verdict']}: {len(checks) - nf}/{len(checks)} checks")
    return 0 if doc["verdict"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
