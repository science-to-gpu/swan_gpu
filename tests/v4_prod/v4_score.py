#!/usr/bin/env python3
"""V4-PROD gate scorer (lane m1b-v4-prod): complete census, strict JSON, fail closed.

  v4_score.py --work W --mode cpu-selfcheck|gpu --commit SHA --dirty 0|1 --gpu-commands N --out gate.json

Every expected document is read with swgcmp.strictjson.load_strict (duplicate key, 1e309, NaN, Infinity -> json_errors ->
FAIL).  A missing document, a missing case, a step with rc != 0 (incl. 124 timeout), an empty required stratum or a deferred
required row gives INCOMPLETE (cpu-selfcheck: the deferred [U] rows of Layer 2 and the [U] real scenes of Layer 3 are listed,
not counted, because no GPU candidate is judged; gpu: they keep the publication verdict INCOMPLETE).
cpu-selfcheck criteria (all must hold for PASS; Sol r1 Class A #1/#2: complete census derived from v4_manifest.json):
  c0 receipts: every step's receipt verifies (commit, mode, configuration, code hash, earlier receipts, rc 0, every required
     output present with its recorded SHA-256, every run.json exit 0 + norm_end) -- an inconsistent receipt FAILs
     (r3, Sol Pass-3 #1: the oracles receipt binds + re-checks oracle/build/{serial,ref64,fma}.fingerprint/.build.log and
     cmake/oracle_pin.txt -- an edited attestation invalidates it here and on shell resume)
  c1 cache: bands rebuilt from attested serial32/ref64 runs, verdict PASS, identical to the committed tests/v4_prod/v4_bands.json;
     exact census: every anchor, attestation (serial pin, ref64 exe, deck-edit proof), ref64 <f8 with share_not_f32 == 1.0,
     every required stratum x observable band, every required transect band and npz array, SHA256SUMS of every npz + bands
  c2 layer1 controls: candidate = serial32 and candidate = ref64 PASS on every anchor; every expected row present
  c3 layer2 identity controls: serial vs serial PASS (non-deferred rows) on every registered deck, every census row present
     in the serial AND twin documents; forced-18 serial control PASS with exactly 18 iterations; rotation identity control
     rot/serial.json PASS with every v4_rot.expected_ids row, rot/<twin>.json present and complete (lane m1b-f1-v4-ratify)
  c4 layer3 control: scene present; serial as candidate PASS on every row (perturbation census, wet/dry transitions, central
     and one-sided gradient signs, finalist rank, complete cold re-score) with >= 1 resolvable difference
  c5 mutants: every frozen instance present, control PASS, mutant FAIL for its intended observable (families recomputed)
  c6 judge self-test (test_v4_judge.py): PASS, 0 failed checks, check list consistent
  c7 hygiene: gpu_commands == 0, dirty == false, exactly one record per step, every step rc 0
r2 (Sol Pass-2 delta #1/#2/#4/#5): receipts bind every file of every run / scene directory (c0); the rebuilt bands must equal
the committed tests/v4_prod/v4_bands.json in every key but manifest_sha256, and the committed content must hash to the
preregistered reference.bands_content_sha256 (c1); the mask_branch.serial32 row is required on every anchor whose committed
mask branch is non-empty, with the committed counts, and PASSes in the serial control (c2); the forced documents of BOTH
sides (serial control and twin / candidate) must carry a PASSing forced_iterations row with exactly the registered count on
both runs (c3); scene.json is re-censused against v4_manifest.json layer3.registration (K, sites, scales, keys, observables;
every frozen run present + converged for serial32, ref64 and the twin; cold set = preregistered top K + nearest rival,
present + converged) and every stored Layer-3 document must equal a fresh judgment of the supplied scene.json (c4).
The serial-twin (fma) documents are REPORTED (regression evidence of a REAL*4 twin vs the frozen bands), not gated.
xhost (lane m2-cp2-v4-xhost, FINDINGS E16): c1 re-derives the host attestation (v4_receipt.host_attestation: live oracle
fingerprints, band identity under the mode, every case.json reference output of the serial anchor runs) and requires
host_attestation in (exact_elf_pin, cross_host_bitexact_hotfiles) equal to cache_check.json's; gate.json records it.
"""
import argparse
import hashlib
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v4lib as L  # noqa: E402
import v4_receipt as RC  # noqa: E402
import v4_judge as J  # noqa: E402

# lane m2-evlib-migrate (D-EVLIB-MIG): type-exact predicates / strict JSON from the ONE shared standard-library validator
_CHECKOUT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _CHECKOUT not in sys.path:
    sys.path.insert(0, _CHECKOUT)
from tests.lib import swg_evidence as E  # noqa: E402

STEPS = RC.STEPS
TRANSECT = ("upstream", "shelf", "breaker", "lee")
L3_ROWS = ("perturbation_census", "wetdry_transitions", "gradient_sign", "gradient_sign_one_sided", "finalist_rank", "cold_rescore")


def l1_expected(spec, n_branch=0):
    ids = {"zero_energy_mask"} | {f"{s}.{ob}" for s in spec["required_strata"] for ob in L.OBS}
    ids |= {f"{s}.{nm}" for s in spec["required_strata"] if s in TRANSECT for nm in ("action_bin", "energy_bin")}
    if n_branch:                                                        # r2: registered mask branch -> its row is required
        ids.add("mask_branch.serial32")
    return ids


def bands_content(b):
    return {k: v for k, v in b.items() if k != "manifest_sha256"}


def bands_content_sha(b):
    return hashlib.sha256(json.dumps(bands_content(b), sort_keys=True, allow_nan=False, separators=(",", ":")).encode()).hexdigest()


def committed_mask(cb, an):
    """Committed (frozen) mask-branch census of an anchor: (n_branch, n with serial32 energy)."""
    mb = (cb or {}).get("anchors", {}).get(an, {}).get("mask_branch") or {}
    pts = mb.get("points") or []
    return int(mb.get("n", 0) or 0), sum(1 for p in pts if (p.get("hs_serial32") or 0) > 0)


def _canon(doc):
    """A fresh judge document in its JSON form (tuples -> lists), re-read strictly (duplicate member names refused)."""
    return E.loads_strict(json.dumps(doc, allow_nan=False))


def scene_census(sc, man, twin, l3docs):
    """r2 (Sol Pass-2 #5): recompute the Layer-3 census from the supplied scene.json against the preregistration and require
    every stored Layer-3 document to equal a fresh judgment of that scene.  Returns a list of failures ([] = complete)."""
    bad = []
    reg, exp, rbad = J.scene_registration(sc, man)
    if rbad:
        bad.append(f"scene registration mismatch {sorted(rbad)}")
    K = reg["top_k"]
    sv = sc.get("variants") or {}
    for v in ("serial", "ref64", twin):
        r = (sv.get(v) or {}).get("runs") or {}
        miss = [k for k in exp if k not in r]
        non = [k for k in exp if k in r and not (r[k].get("converged") is True and r[k].get("maxiter") is False)]
        if miss or non:
            bad.append(f"scene {v}: missing {miss[:4]} not converged {non[:4]}")
    for v in ("serial", twin):
        r = (sv.get(v) or {}).get("runs") or {}
        if not all(k in r for k in exp):
            continue
        need = sorted(exp, key=lambda k: (r[k]["obs"]["loss"], k))[:K + 1]
        cold = (sc.get("cold_rescore") or {}).get(v) or {}
        cbad = [k for k in need if not (isinstance(cold.get(k), dict) and cold[k].get("converged") is True and cold[k].get("maxiter") is False)]
        if len(need) != K + 1 or cbad:
            bad.append(f"scene cold {v}: required top {K} + rival {need}, missing / unconverged {cbad}")
    for v, d in l3docs.items():
        if d is None:
            continue
        try:
            fresh = _canon(J.layer3(sc, v, man=man))
        except Exception as e:                                          # noqa: BLE001 - an unjudgeable scene fails closed
            bad.append(f"layer3 {v}: scene not judgeable {type(e).__name__}: {e}"[:200])
            continue
        if fresh != d:
            bad.append(f"layer3 {v}: stored document differs from a fresh judgment of scene.json (fresh verdict {fresh.get('verdict')})")
    return bad


def census_cache(W, man, b, errs, serial_exe=None):
    """Exact Layer-1 cache census (Sol r1 Class A #2): anchors, attestation, precision, strata, bands, transects, hashes.
    xhost: the serial ELF of every anchor must be the ATTESTED local serial build (serial_exe from v4_receipt.host_attestation;
    == the manifest pin under exact_elf_pin).  Without an attested serial ELF every anchor fails its executable attestation."""
    bad = []
    pin = serial_exe if serial_exe else "(no attested serial ELF)"
    anchors = {a["id"]: a for a in man["anchors"]}
    if set(b.get("anchors", {})) != set(anchors):
        bad.append(f"anchor set {sorted(b.get('anchors', {}))}")
    sums = None
    sp = os.path.join(W, "cache", "SHA256SUMS.json")
    if os.path.exists(sp):
        try:
            sums = L.load_strict(sp)
        except (L.StrictJSONError, ValueError) as e:
            errs["cache/SHA256SUMS.json"] = str(e)[:200]
    if sums is None:
        bad.append("cache/SHA256SUMS.json missing or unreadable")
    elif sums.get("bands_sha256") != L.sha256(os.path.join(W, "v4_bands.json")):
        bad.append("bands_sha256 of the cache does not match v4_bands.json")
    for an, spec in anchors.items():
        e = b.get("anchors", {}).get(an)
        if e is None:
            continue
        at, pr = e.get("attestation") or {}, (e.get("precision") or {}).get("ref64") or {}
        hs = at.get("hot_sha256") or {}
        if at.get("serial_exe_sha256") != pin or not re.fullmatch(r"[0-9a-f]{64}", str(at.get("ref64_exe_sha256"))):
            bad.append(f"{an}: executable attestation")
        if not (at.get("deck_edit_proof") is True and hs.get("serial") and hs.get("serial") == hs.get("serialstrip") and hs.get("ref64")):
            bad.append(f"{an}: deck-edit / hotfile attestation")
        if not all(k in (at.get("iterations") or {}) for k in ("serial32", "ref64")):
            bad.append(f"{an}: stop attestation")
        if not (pr.get("kind") == "<f8" and pr.get("is_f8") is True and pr.get("share_not_f32") == 1.0):
            bad.append(f"{an}: ref64 precision {pr}")
        if e.get("required_strata_missing"):
            bad.append(f"{an}: required strata missing {e['required_strata_missing']}")
        for s_ in spec["required_strata"]:
            for ob in L.OBS:
                if not isinstance((e.get("bands") or {}).get(s_, {}).get(ob), dict):
                    bad.append(f"{an}: band {s_}.{ob} missing")
            if s_ in TRANSECT and not all(isinstance((e.get("transect_bins") or {}).get(s_, {}).get(nm), dict) for nm in ("action_bin", "energy_bin")):
                bad.append(f"{an}: transect band {s_} missing")
        if not E.is_exact_int((e.get("mask_branch") or {}).get("n")):    # a bool is not a census count
            bad.append(f"{an}: mask_branch census")
        zp = os.path.join(W, "cache", an + ".npz")
        if not os.path.exists(zp):
            bad.append(f"{an}: cache npz missing")
            continue
        if sums is not None and (sums.get("cache") or {}).get(an + ".npz") != L.sha256(zp):
            bad.append(f"{an}: npz sha256 differs from SHA256SUMS.json")
        z = np.load(zp, allow_pickle=False)
        need = ["ix", "iy", "sigma", "mask_branch", "stratum_all_energetic"] + [f"s32_{o}" for o in L.OBS] + [f"r64_{o}" for o in L.OBS]
        need += [f"stratum_{s_}" for s_ in spec["required_strata"]]
        need += [f"{k}_{s_}" for s_ in spec["required_strata"] if s_ in TRANSECT for k in ("transect", "spec64")]
        lack = [k for k in need if k not in z.files]
        if lack:
            bad.append(f"{an}: npz arrays missing {lack[:6]}")
    return bad


def cache_check_matches(rep, hmode, ha):
    """W/cache_check.json records exactly the re-derived host attestation.  r1 (Neon Pass-1 A2): type-exact
    (E.exact_equal), never `!=` -- fingerprints_ok 1 or reference_outputs_checked 19.0 are not the record."""
    return (type(rep) is dict and E.exact_equal(rep.get("host_attestation"), hmode)
            and E.exact_equal(rep.get("host_attestation_detail"), ha))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--mode", required=True, choices=("cpu-selfcheck", "gpu"))
    ap.add_argument("--commit", required=True)
    ap.add_argument("--dirty", required=True)
    ap.add_argument("--gpu-commands", type=int, required=True)
    ap.add_argument("--twin", default="fma")
    ap.add_argument("--exe", default="")
    ap.add_argument("--wall", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    W = a.work
    man = L.load_strict(L.os.path.join(L.HERE, "v4_manifest.json"))
    errs, incomplete, crit = {}, [], {}

    def get(rel):
        p = os.path.join(W, rel)
        if not os.path.exists(p):
            incomplete.append(f"missing {rel}")
            return None
        try:
            return L.load_strict(p)
        except (L.StrictJSONError, ValueError, OSError) as e:
            errs[rel] = str(e)[:200]
            return None

    # ---- steps: exactly one strict record per step (a duplicate rc 0 line after rc 124 is an error, Sol r1 Class A #1)
    steps, dup = {}, []
    sp = os.path.join(W, "steps.tsv")
    if os.path.exists(sp):
        for ln in open(sp):
            p = ln.rstrip("\n").split("\t")
            if len(p) != 3 or p[0] not in STEPS or not re.fullmatch(r"-?[0-9]+", p[1]) or not re.fullmatch(r"[0-9]+", p[2]):
                errs["steps.tsv"] = f"malformed step record {ln.strip()[:80]!r}"
                continue
            if p[0] in steps:
                dup.append(p[0])
            steps[p[0]] = {"rc": int(p[1]), "seconds": int(p[2])}
    if dup:
        errs["steps.tsv"] = f"duplicate step records {sorted(set(dup))}"
    miss_steps = [s for s in STEPS if s not in steps]
    bad_steps = [s for s in STEPS if s in steps and steps[s]["rc"] != 0]
    # ---- receipts: commit / mode / config / code / input chain / output hashes / run.json success
    rcpt = {}
    for s_ in STEPS:
        ok, why = RC.verify(W, s_, a.commit, a.mode, a.twin, a.exe, man)
        if not ok:
            rcpt[s_] = why[:4]
    for s_, why in rcpt.items():
        if why == ["no receipt"]:
            incomplete.append(f"missing receipt {s_}")
    crit["c0_receipts"] = not rcpt
    anchors = [x["id"] for x in man["anchors"]]
    spec = {x["id"]: x for x in man["anchors"]}
    decks = man["layer2"]["decks"]
    b = get("v4_bands.json")
    rep = get("cache_check.json")
    # xhost (lane m2-cp2-v4-xhost): re-derive the host attestation from the LIVE fingerprints, the rebuilt bands and the serial
    # anchor runs (never trusted from cache_check.json); exact_elf_pin or cross_host_bitexact_hotfiles, else None -> c1 false
    try:
        ha = RC.host_attestation(W, man)
    except Exception as e:                                              # noqa: BLE001 - an unattestable host fails closed
        ha = {"host_attestation": None, "errors": [f"host attestation raised {type(e).__name__}: {e}"[:200]]}
    hmode = ha.get("host_attestation")
    cbad = census_cache(W, man, b, errs, ha.get("serial_exe_sha256") if hmode else None) if b else ["v4_bands.json unreadable"]
    if hmode not in RC.HOST_MODES:
        cbad.append(f"host attestation failed: {ha.get('errors', [])[:4]}")
    else:                                                               # r1 A1: the ONE strict validator (v4_gpu g1, cp2_score)
        hok, hwhy = RC.host_attestation_detail_ok(hmode, ha, man["reference"]["serial_exe_sha256"])
        if not hok:
            cbad.append(f"host attestation detail: {hwhy}")
    if not cache_check_matches(rep, hmode, ha):
        cbad.append(f"cache_check.json host_attestation {str((rep or {}).get('host_attestation') if isinstance(rep, dict) else rep)[:40]} "
                    f"!= re-derived {hmode} (or its detail differs)")
    # r2 (Sol Pass-2 #2b): the scorer itself compares the rebuilt band contents with the committed record (only the recorded
    # manifest hash may differ) and the committed content with its preregistered hash -- cache_check.json is not trusted
    cb = L.load_strict(os.path.join(L.HERE, "v4_bands.json"))
    if bands_content_sha(cb) != man["reference"].get("bands_content_sha256"):
        cbad.append("committed v4_bands.json content differs from reference.bands_content_sha256")
    if b is not None:                                                  # xhost: exact (exact_elf_pin) or host-ELF-only (cross host)
        bm = RC.bands_mismatch(b, cb, ha.get("mode_by_fingerprints"),
                               {k: ha.get(k) for k in ("pinned_serial_exe_sha256", "serial_exe_sha256", "ref64_exe_sha256")})
        if bm:
            cbad.append(f"rebuilt bands differ from the committed record under {ha.get('mode_by_fingerprints')}: {bm[:4]}")
    crit["c1_cache"] = bool(b and b.get("verdict") == "PASS" and rep and rep.get("identical") is True and not cbad
                            and rep.get("committed_sha256") == L.sha256(os.path.join(L.HERE, "v4_bands.json")))
    l1, l1t, l1rows, mbad = {}, {}, {}, {}
    for an in anchors:
        nb, npos = committed_mask(cb, an)
        for v in ("serial", "ref64", a.twin):
            d = get(f"l1/{an}.{v}.json")
            if d is not None:
                (l1t if v == a.twin else l1).setdefault(an, {})[v] = d["verdict"]
                lack = sorted(l1_expected(spec[an], nb) - {r["id"] for r in d["rows"]})
                if lack:
                    l1rows[f"{an}.{v}"] = lack[:8]
                    incomplete.append(f"missing layer1 rows {an}.{v}: {lack[:4]}")
                mr = [r for r in d["rows"] if r["id"] == "mask_branch.serial32"]
                if nb and len(mr) == 1 and not (mr[0].get("n_branch") == nb and mr[0].get("n") == npos
                                                 and (v != "serial" or mr[0].get("verdict") == "PASS")):
                    mbad[f"{an}.{v}"] = {k: mr[0].get(k) for k in ("verdict", "n", "n_branch")} | {"committed": [nb, npos]}
                if len(mr) > 1 or (not nb and mr):
                    mbad[f"{an}.{v}"] = f"{len(mr)} mask_branch.serial32 rows, committed n_branch {nb}"
    # ref64 as candidate passes every band row by construction and FAILs zero_energy_mask (and mask_branch.serial32) at
    # exactly the registered mask-branch points (its mask IS the branch); serial32 as candidate passes everything
    r64ok = {}
    for an in anchors:
        d = get(f"l1/{an}.ref64.json") if os.path.exists(os.path.join(W, f"l1/{an}.ref64.json")) else None
        nb = (b or {}).get("anchors", {}).get(an, {}).get("mask_branch", {}).get("n")
        if d is None or nb is None:
            r64ok[an] = False
            continue
        zm = [r for r in d["rows"] if r["id"] == "zero_energy_mask"]
        rest = [r for r in d["rows"] if r["id"] not in ("zero_energy_mask", "mask_branch.serial32")]
        r64ok[an] = (len(zm) == 1 and zm[0]["n_mismatch"] == nb and all(r["verdict"] == "PASS" for r in rest)
                     and (zm[0]["verdict"] == ("FAIL" if nb else "PASS")))
    crit["c2_layer1_controls"] = (all(l1.get(an, {}).get("serial") == "PASS" for an in anchors) and all(r64ok.values())
                                  and not l1rows and not mbad and set(r64ok) == set(anchors))
    l2, l2t, l2rows = {}, {}, {}
    cen = man["layer2"]["census"]
    for c in decks:
        for v in ("serial", a.twin):
            d = get(f"l2/{c}.{v}.json")
            if d is None:
                continue
            lack = sorted(set(cen[c]["rows"]) - {r["id"] for r in d["rows"]})
            if lack:
                l2rows[f"{c}.{v}"] = lack
                incomplete.append(f"missing layer2 rows {c}.{v}: {lack[:4]}")
            if v == "serial":
                l2[c] = d["verdict"]
            else:
                l2t[c] = {"verdict": d["verdict"], "failed": d.get("failed", [])}
    # r2 (Sol Pass-2 #4): BOTH forced documents (serial control and twin / candidate) must exist with exactly one PASSing
    # forced_iterations row reporting the registered count on both runs; the serial control document PASSes as a whole
    forced, fbad = {}, []
    for c, n in man["layer2"]["forced_iterations"].items():
        for v in ("serial", a.twin):
            d = get(f"l2_forced_{c}.{v}.json")
            if d is None:
                fbad.append(f"{c}.{v}: missing")
                continue
            fr = [r for r in d["rows"] if r["id"] == "forced_iterations"]
            forced[f"{c}.{v}"] = {"verdict": d["verdict"], "forced_iterations": fr[0] if fr else None}
            if len(fr) != 1:
                fbad.append(f"{c}.{v}: {len(fr)} forced_iterations rows")
                continue
            r = fr[0]
            if not (r.get("verdict") == "PASS" and r.get("registered") == n and r.get("serial") == n and r.get("candidate") == n):
                fbad.append(f"{c}.{v}: forced_iterations {r.get('verdict')} serial {r.get('serial')} candidate {r.get('candidate')} != {n}")
            if v == "serial" and d["verdict"] != "PASS":
                fbad.append(f"{c}.serial: control document {d['verdict']}")
    fok = not fbad
    # lane m1b-f1-v4-ratify: the rotation identity control (v4_rot.py judge, serial32 as candidate at 0/90/180 deg of both
    # families) PASSes with every expected row (geometry, lin_invariance, layer2, f1_state, companion identity); the twin
    # document must exist with every expected row (REPORTED, not gated)
    rbad, rot_t = [], None
    if "rotation" in man:
        import v4_rot as RT
        for v in ("serial", a.twin):
            d = get(f"rot/{v}.json")
            if d is None:
                rbad.append(f"rot/{v}.json missing")
                continue
            # r1 (Neon Pass-1 A2): v4_rot.doc_problems = exact expected rows once, variant == v, list[dict] rows with registered
            # verdicts, document verdict == combination of its rows; the serial control additionally PASSes on EVERY row
            # (report rows are emitted as verdict PASS + report true: a "REPORT" verdict is not registered and fails)
            probs = RT.doc_problems(d, v)
            if probs:
                rbad.append(f"rot/{v}.json invalid: {probs[:4]}")
                # xhost (pre-existing on main 480bb74 [M]: rows=[1] scored INCOMPLETE): only a WELL-FORMED document (rows a list of
                # objects) can be merely incomplete; a malformed one (non-object row) is a FAIL, never INCOMPLETE
                if isinstance(d, dict) and isinstance(d.get("rows"), list) and all(isinstance(r, dict) for r in d["rows"]):
                    lack = sorted(RT.expected_ids(v) - {r.get("id") for r in d["rows"]})
                    if lack:
                        incomplete.append(f"missing rotation rows {v}: {lack[:4]}")
                continue
            if v == "serial" and not (d["verdict"] == "PASS" and all(r["verdict"] == "PASS" for r in d["rows"])):
                rbad.append(f"rot/serial.json control {d['verdict']}: {[r['id'] for r in d['rows'] if r['verdict'] != 'PASS'][:4]}")
            if v == a.twin:
                rot_t = {"verdict": d["verdict"], "failed": [r["id"] for r in d["rows"] if r["verdict"] != "PASS"]}
    crit["c3_layer2_controls"] = len(l2) == len(decks) and all(v == "PASS" for v in l2.values()) and not l2rows and fok and not rbad
    sc = get("scene.json")
    l3 = get("l3/serial.json")
    l3t = get(f"l3/{a.twin}.json")
    r3 = {r["id"]: r for r in (l3 or {}).get("rows", [])}
    nres = sum(r3.get(k, {}).get("n_resolvable", 0) for k in ("gradient_sign", "gradient_sign_one_sided"))
    sbad = scene_census(sc, man, a.twin, {"serial": l3, a.twin: l3t}) if sc else ["scene.json missing or unreadable"]
    crit["c4_layer3_control"] = bool(sc and l3 and l3["verdict"] == "PASS" and all(r3.get(k, {}).get("verdict") == "PASS" for k in L3_ROWS + ("scene_registration",))
                                     and nres >= 1 and not sbad)
    mu = get("mutants.json")
    inst, fam = {}, {}
    for f, cases in man["layer4"]["instances"].items():
        want = man["layer4"]["mutants"][f]["observable"]
        for c in cases:
            x = (mu or {}).get("mutants", {}).get(f"{f}:{c}")
            if x is None:
                inst[f"{f}:{c}"] = "missing"
                incomplete.append(f"missing mutant instance {f}:{c}")
                continue
            ok = (x.get("control_verdict") == "PASS" and x.get("mutant_verdict") == "FAIL" and x.get("intended_observable") == want
                  and want in (x.get("mutant_failed_observables") or []) and x.get("killed") is True
                  and (f != "phase_bin_swap" or x.get("hs_rows_pass") is True))
            inst[f"{f}:{c}"] = ok
            fam[f] = fam.get(f, True) and ok
    crit["c5_mutants"] = bool(mu and mu.get("verdict") == "PASS" and all(fam.get(f) is True for f in man["layer4"]["mutants"])
                              and all(v is True for v in inst.values()))
    st = get("judge_selftest.json")
    crit["c6_judge_selftest"] = bool(st and st.get("verdict") == "PASS" and st.get("n_failed") == 0 and st.get("n_checks", 0) > 0
                                     and st.get("n_checks") == len(st.get("checks", [])) and all(c_.get("ok") is True for c_ in st.get("checks", [])))
    crit["c7_hygiene"] = a.gpu_commands == 0 and a.dirty == "0" and not miss_steps and not bad_steps and "steps.tsv" not in errs
    if a.mode == "gpu":
        incomplete += ["[U] " + u for u in man["layer2"]["deferred_U"]]
        incomplete += [f"[U] layer3 scene {k}" for k, v in man["layer3"]["scenes"].items() if v.startswith("[U]")]
        # the GPU candidate (run by gate_v4_prod.sh --mode gpu as variant `--twin gpu`) must pass every judged layer
        crit["c8_candidate"] = (len(l1t) == len(anchors) and all(v.get(a.twin) == "PASS" for v in l1t.values())
                                and len(l2t) == len(decks) and all(v["verdict"] == "PASS" for v in l2t.values())
                                and bool(l3t) and l3t["verdict"] == "PASS")
    ok = all(crit.values())
    missing = [x for x in incomplete if x.startswith("missing")]
    stale = any(w != ["no receipt"] for w in rcpt.values())         # an inconsistent receipt is a FAIL, never INCOMPLETE
    verdict = ("FAIL" if errs or stale else "INCOMPLETE" if missing else "FAIL" if not ok else "INCOMPLETE" if incomplete else "PASS")
    doc = {"gate": "v4-prod", "mode": a.mode, "commit": a.commit, "dirty": a.dirty == "1", "gpu_commands": a.gpu_commands,
           "verdict": verdict, "criteria": crit, "host_attestation": hmode, "host_attestation_detail": ha, "json_errors": errs, "incomplete": incomplete, "steps": steps,
           "steps_missing": miss_steps, "steps_failed": bad_steps, "receipts_invalid": rcpt, "cache_census_failures": cbad,
           "layer1_rows_missing": l1rows, "layer1_mask_branch_failures": mbad, "layer2_rows_missing": l2rows, "layer2_forced": forced,
           "layer2_forced_failures": fbad, "layer2_rotation_failures": rbad, "layer3_scene_census_failures": sbad, "mutant_instances": inst, "wall_s": a.wall,
           "layer1_controls": l1, "layer1_ref64_control_mask_branch_exact": r64ok, "layer2_controls": l2, "layer3_control": l3 and {"verdict": l3["verdict"], "rows": [
               {k: r.get(k) for k in ("id", "verdict", "n_resolvable", "n_ambiguous", "n_resolved_reversals", "resolved_swaps", "mismatch", "missing",
                                      "required")} for r in l3["rows"]]},
           "mutants": mu and {"families_killed": mu["families_killed"],
                              "detail": {k: {kk: v.get(kk) for kk in ("control_verdict", "mutant_verdict", "mutant_failed_observables", "killed")}
                                         for k, v in mu["mutants"].items()}},
           "twin_report": {"twin": a.twin, "layer1": l1t, "layer2": l2t, "layer2_rotation": rot_t,
                           "layer3": l3t and {"verdict": l3t["verdict"], "failed": l3t.get("failed")}},
           "deferred_U": man["layer2"]["deferred_U"] + [f"layer3 scene {k}: {v}" for k, v in man["layer3"]["scenes"].items() if v.startswith("[U]")]
                         + ["layer4 stress 100-iteration + B=64->65 (GPU batch only)", man["observables"]["sweeps"]]}
    L.dump(doc, a.out)
    print(f"[v4-score] {verdict}: host_attestation {hmode}; criteria {crit}; json_errors {errs}; incomplete {incomplete[:5]}")
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
