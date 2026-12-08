#!/usr/bin/env python3
"""V4-PROD Layer-1 anchor cache: attested serial32 + ref64 (REAL*8) SWAN 41.51 anchors (lane m1b-v4-prod; CPU only).

  build_ref64_cache.py --runs R --cache C --bands OUT.json [--check tests/v4_prod/v4_bands.json]

R/<case>-serial       scripts/run_case.sh <case> serial   (pristine deck, pinned exe: the F1 reference)
R/<case>-serialstrip  tests/v4_prod/run_anchor.sh (serial, BLOCK stripped)   -> deck-edit proof (hotfile byte-identical)
R/<case>-ref64        tests/v4_prod/run_anchor.sh (ref64, BLOCK stripped; nest fed by the ref64 parent's NESTOUT)

Writes C/<anchor>.npz (compact: integrated per-point observables of both twins, strata, transect spectra) and the
frozen band document OUT.json (deterministic: no path, no time).  --check compares OUT.json with the committed bands
(exact equality of every number) and exits 1 on any difference.  Fails closed (exit 1, no band written) when an
attestation, the precision audit, the deck-edit proof or the nest chain cannot be established.
m2-cp2-v4-xhost: the serial runs are attested against the LIVE serial fingerprint ELF after v4_receipt.oracle_attestation
passed (exact_elf_pin: == manifest pin; cross_host_bitexact_hotfiles: another host's ELF of the identical tarball / patches /
flags / compile lines), and --check uses v4_receipt.bands_mismatch (cross host: only the per-anchor host ELF hashes may differ,
bound to the local fingerprints; every hotfile hash, band, stratum, transect, iteration and nest-chain digest bit-exact).
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v4lib as L  # noqa: E402
import v4_receipt as RC  # noqa: E402

STRATA_T = ("upstream", "shelf", "breaker", "lee")


def attest(runs, a, man, pin):
    case = a["case"]
    d = {k: os.path.join(runs, f"{case}-{k}") for k in ("serial", "serialstrip", "ref64")}
    errs = []
    rj = {}
    for k, p in d.items():
        f = os.path.join(p, "run.json")
        if not os.path.exists(f) or not os.path.exists(os.path.join(p, "swg_final.hot")):
            errs.append(f"{k}: missing run.json or hotfile")
            continue
        rj[k] = L.load_strict(f)
        if rj[k].get("exit_code") != 0 or rj[k].get("norm_end") is not True:
            errs.append(f"{k}: run did not end normally")
    if errs:
        return None, errs
    if rj["serial"].get("exe_sha256") != pin or rj["serialstrip"].get("exe_sha256") != pin:
        errs.append("serial exe is not the pinned reference")
    try:                                                                # r4: the shared strict parser (duplicate key = fail)
        fp = L.parse_kv_strict(os.path.join(L.ROOT, "oracle", "build", "ref64.fingerprint"))
    except (OSError, ValueError) as e:
        fp = {}
        errs.append(f"ref64 attestation unparsable: {e}"[:300])
    if fp.get("flags") != man["reference"]["ref64_flags"] or fp.get("exe_sha256") != rj["ref64"].get("exe_sha256"):
        errs.append("ref64 exe is not the attested ref64 build")
    hs = {k: L.sha256(os.path.join(p, "swg_final.hot")) for k, p in d.items()}
    if hs["serial"] != hs["serialstrip"]:
        errs.append("deck-edit proof failed: serial hotfile differs when BLOCK commands are removed")
    if "block_stripped" not in rj["ref64"].get("deck_edit", []):
        errs.append("ref64 deck edit not recorded")
    chain = None
    if a.get("nest_of"):
        par = a["nest_of"]
        nb = [x for x in os.listdir(d["serial"]) if x.startswith("nestbnd")]
        if len(nb) != 1:
            errs.append("nest: no unique nestbnd input")
        else:
            s_par = L.sha256(os.path.join(runs, f"{par}-serial", nb[0]))
            r_par = L.sha256(os.path.join(runs, f"{par}-ref64", nb[0]))
            s_used = L.sha256(os.path.join(d["serial"], nb[0]))
            r_used = L.sha256(os.path.join(d["ref64"], nb[0]))
            rec = [x for x in rj["ref64"].get("deck_edit", []) if x.startswith("nestbnd_override ")]
            if s_used != s_par:
                errs.append("nest: serial nest boundary is not the serial parent's NESTOUT")
            if r_used != r_par or rec != [f"nestbnd_override {r_par}"]:
                errs.append("nest: ref64 nest boundary is not the ref64 parent's NESTOUT")
            chain = {"serial_parent_nestout_sha256": s_par, "ref64_parent_nestout_sha256": r_par,
                     "serial_parent_equals_ref64_parent_nestout": s_par == r_par}
    doc = {"serial_exe_sha256": rj["serial"]["exe_sha256"], "ref64_exe_sha256": rj["ref64"]["exe_sha256"],
           "ref64_flags": fp.get("flags"), "hot_sha256": hs, "deck_edit_proof": hs["serial"] == hs["serialstrip"],
           "iterations": {"serial32": rj["serial"].get("iterations"), "ref64": rj["ref64"].get("iterations")}, "nest_chain": chain}
    return (d, doc), errs


def band_row(x32, x64, idx, circular=False):
    if idx.size == 0:
        return {"n": 0, "empty": True}
    a, b = x32[idx], x64[idx]
    d = L.circ_diff(a, b) if circular else np.abs(a - b)
    s = None if circular else (a - b)
    i = int(np.argmax(d))
    B = float(d.max())
    row = {"n": int(idx.size), "band": L.finite(B), "band_kind": "zero" if B == 0.0 else "positive",
           "rms": L.finite(np.sqrt((d * d).mean())), "worst": {"point": int(idx[i]), "serial32": L.finite(a[i]), "ref64": L.finite(b[i])}}
    if s is not None:
        row["signed_bias_mean"] = L.finite(s.mean())
        row["ref64_abs_max"] = L.finite(np.abs(b).max())
    return row


def anchor(runs, a, man, pin, cache):
    att, errs = attest(runs, a, man, pin)
    if errs:
        return None, errs
    d, adoc = att
    h32, h64 = L.hot(os.path.join(d["serial"], "swg_final.hot")), L.hot(os.path.join(d["ref64"], "swg_final.hot"))
    p32, p64 = L.precision_audit(h32), L.precision_audit(h64)
    if not (p64["is_f8"] and p64["share_not_f32"] >= 0.5) or p32["is_f8"]:
        return None, [f"precision audit failed: serial32 {p32}, ref64 {p64}"]
    if not (np.array_equal(h32["ix"], h64["ix"]) and np.array_equal(h32["iy"], h64["iy"]) and h32["ac2"].shape == h64["ac2"].shape):
        return None, ["serial32 and ref64 hotfiles hold different point sets"]
    mats = [f for f in sorted(os.listdir(d["serial"])) if f.endswith(".mat")]
    mat = L.mat_fields(os.path.join(d["serial"], mats[0])) if mats else {}
    depth = L.depth_at(h32, mat) if mat else None
    o32, o64 = L.integrate(h32), L.integrate(h64)
    # sanity: the hotfile Hs reproduces SWAN's own MAT Hsig of the serial run (point mapping and integral convention)
    hs_chk = None
    if "Hsig" in mat:
        ms = mat["Hsig"][h32["iy"] - 1, h32["ix"] - 1]
        ok = np.isfinite(ms)
        hs_chk = {"n": int(ok.sum()), "max_abs_vs_mat_hsig": L.finite(np.abs(ms[ok] - o32["hs"][ok]).max()) if ok.any() else 0.0}
    st, rule = L.strata(h32, o32, depth)
    en = st["all_energetic"]
    # zero-energy mask branch (pre-registered, v4_manifest observables.mask_branch): points where exactly one twin holds
    # zero energy are a BRANCH difference (wet/dry or DEPMIN decided differently in REAL*8), never part of a continuous band
    z32, z64 = o32["m0"] == 0, o64["m0"] == 0
    flip = np.flatnonzero(z32 ^ z64)
    mb = {"n": int(flip.size), "n_zero_serial32": int(z32.sum()), "n_zero_ref64": int(z64.sum()),
          "points": [{"ix": int(h32["ix"][i]), "iy": int(h32["iy"][i]), "hs_serial32": L.finite(o32["hs"][i]),
                      "hs_ref64": L.finite(o64["hs"][i])} for i in flip[:50]]}
    rows, missing = {}, []
    for s in st:
        rows[s] = {}
        for ob in L.OBS:
            idx = np.setdiff1d(st[s], flip)
            if ob in L.ENERGETIC_ONLY:
                idx = np.intersect1d(idx, en)
            rows[s][ob] = band_row(o32[ob], o64[ob], idx, ob in L.CIRCULAR)
        if s in a["required_strata"] and st[s].size == 0:
            missing.append(s)
    tr = {s: L.transect(st[s]) for s in STRATA_T}
    sig = h32["sigma"]
    spec = {}
    for s, idx in tr.items():
        if idx.size == 0:
            spec[s] = {"n": 0, "empty": True}
            continue
        n32 = np.asarray(h32["ac2"][:, :, idx], np.float64)
        n64 = np.asarray(h64["ac2"][:, :, idx], np.float64)
        dn = np.abs(n32 - n64)
        de = dn * sig[None, :, None]
        out = {"n": int(idx.size)}
        for nm, dd, r in (("action_bin", dn, n64), ("energy_bin", de, n64 * sig[None, :, None])):
            j = np.unravel_index(int(np.argmax(dd)), dd.shape)
            B = float(dd.max())
            out[nm] = {"band": L.finite(B), "band_kind": "zero" if B == 0.0 else "positive",
                       "worst": {"dir_bin": int(j[0]), "freq_bin": int(j[1]), "point": int(idx[j[2]])},
                       "ref64_peak": L.finite(np.abs(r).max())}
        spec[s] = out
    os.makedirs(cache, exist_ok=True)
    npz = os.path.join(cache, a["id"] + ".npz")
    np.savez_compressed(npz, ix=h32["ix"].astype(np.int32), iy=h32["iy"].astype(np.int32), sigma=sig, theta=h32["theta"],
                        **{f"s32_{k}": v for k, v in o32.items()}, **{f"r64_{k}": v for k, v in o64.items()},
                        **{f"stratum_{k}": v.astype(np.int32) for k, v in st.items()}, mask_branch=flip.astype(np.int32),
                        **{f"transect_{k}": v.astype(np.int32) for k, v in tr.items()},
                        **{f"spec32_{k}": np.asarray(h32["ac2"][:, :, v]) for k, v in tr.items() if v.size},
                        **{f"spec64_{k}": np.asarray(h64["ac2"][:, :, v]) for k, v in tr.items() if v.size})
    doc = {"id": a["id"], "case": a["case"], "regime": a["regime"], "attestation": adoc, "precision": {"serial32": p32, "ref64": p64},
           "n_points": int(len(h32["ix"])), "n_energetic": int(en.size), "hs_vs_mat": hs_chk, "strata_rule": rule,
           "strata_sizes": {s: int(v.size) for s, v in st.items()}, "required_strata_missing": missing, "mask_branch": mb,
           "bands": rows, "transect_bins": spec}
    return (doc, npz), ([f"required stratum empty: {m}" for m in missing])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--bands", required=True)
    ap.add_argument("--check")
    ap.add_argument("--manifest", default=os.path.join(L.HERE, "v4_manifest.json"))
    a = ap.parse_args(argv)
    man = L.load_strict(a.manifest)
    mode, ferr, det = RC.oracle_attestation(man)                       # xhost: live fingerprints (both modes fully checked)
    if ferr:
        print(f"[v4-cache] FAIL oracle attestation {ferr[:5]}")
        return 1
    pin = det["serial_exe_sha256"]                                       # exact_elf_pin: == manifest pin; else another host's ELF
    print(f"[v4-cache] host attestation by fingerprints: {mode} (serial ELF {pin[:16]})")
    out = {"schema": "swg-v4-bands-1", "status": man["status"], "manifest_sha256": L.sha256(a.manifest), "anchors": {}, "errors": {}}
    files = {}
    for an in man["anchors"]:
        res, errs = anchor(a.runs, an, man, pin, a.cache)
        if errs:
            out["errors"][an["id"]] = errs
        if res:
            out["anchors"][an["id"]] = res[0]
            files[an["id"] + ".npz"] = L.sha256(res[1])
    out["verdict"] = "PASS" if not out["errors"] and len(out["anchors"]) == len(man["anchors"]) else "FAIL"
    L.dump(out, a.bands)
    L.dump({"cache": files, "bands_sha256": L.sha256(a.bands)}, os.path.join(a.cache, "SHA256SUMS.json"))
    rc = 0 if out["verdict"] == "PASS" else 1
    if a.check:
        ref = L.load_strict(a.check)
        diff = RC.bands_mismatch(out, ref, mode, det)
        same = not diff
        print(f"[v4-cache] reproduction of {a.check} ({mode}): {'identical' if same else 'DIFFERS'} {diff[:5]}")
        rc = rc or (0 if same else 1)
    for k, v in out["anchors"].items():
        hb = v["bands"]["all_energetic"]["hs"]
        print(f"[v4-cache] {k}: n={v['n_points']} it={v['attestation']['iterations']} ref64 share_not_f32="
              f"{v['precision']['ref64']['share_not_f32']:.4f} Hs band={hb.get('band')} bias={hb.get('signed_bias_mean')}")
    print(f"[v4-cache] {out['verdict']} errors={out['errors']}")
    return rc


if __name__ == "__main__":
    sys.exit(main())
