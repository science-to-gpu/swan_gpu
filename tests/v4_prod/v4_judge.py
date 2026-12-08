#!/usr/bin/env python3
"""V4-PROD frozen four-layer judge (lane m1b-v4-prod; CPU only, no GPU command; contract v4_manifest.json).

  v4_judge.py layer1 --bands B.json --cache C --anchor ID --cand RUNDIR --out OUT.json
  v4_judge.py layer2 --serial RUNDIR --cand RUNDIR --case CASE --out OUT.json
  v4_judge.py layer3 --scene W/scene.json --cand-variant V --out OUT.json
  v4_judge.py score  --work W --mode cpu-selfcheck|gpu --out gate.json   (complete census, strict JSON, fail closed)

Every row carries `verdict` PASS | FAIL | INCOMPLETE and the observable id it judges; a document's verdict is FAIL if
any row FAILs, else INCOMPLETE if any row is INCOMPLETE, else PASS.  All JSON is read with swgcmp.strictjson.load_strict
and written with allow_nan=False.  A candidate never widens a band: bands come from serial32 / ref64 only.
"""
import argparse
import math
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v4lib as L  # noqa: E402

MAN_PATH = os.path.join(L.HERE, "v4_manifest.json")


def combine(rows):
    vs = [r["verdict"] for r in rows]
    return "FAIL" if "FAIL" in vs else ("INCOMPLETE" if "INCOMPLETE" in vs or not vs else "PASS")


def worst(d, idx, ix, iy):
    i = int(np.argmax(d))
    return {"ix": int(ix[idx[i]]), "iy": int(iy[idx[i]]), "value": L.finite(d[i])}


# ------------------------------------------------------------------------------------------------ layer 1
def layer1(bands, cache, anchor_id, cand_hot, cand_iters=None, man=None):
    """cand_hot: hotfile dict (v4lib.hot), possibly mutated.  Returns the anchor document."""
    man = man or L.load_strict(MAN_PATH)
    spec = {a["id"]: a for a in man["anchors"]}.get(anchor_id)
    b = bands["anchors"].get(anchor_id)
    rows = []
    if spec is None or b is None:
        return {"anchor": anchor_id, "verdict": "INCOMPLETE", "rows": [{"id": "anchor", "verdict": "INCOMPLETE", "why": "anchor not cached"}]}
    z = np.load(os.path.join(cache, anchor_id + ".npz"), allow_pickle=False)
    ix, iy = z["ix"], z["iy"]
    if not (np.array_equal(ix, cand_hot["ix"]) and np.array_equal(iy, cand_hot["iy"])):
        return {"anchor": anchor_id, "verdict": "FAIL", "rows": [{"id": "point_set", "verdict": "FAIL", "why": "candidate hotfile point set differs"}]}
    oc = L.integrate(cand_hot)
    s32 = {k: z["s32_" + k] for k in L.OBS}
    r64 = {k: z["r64_" + k] for k in L.OBS}
    flip = z["mask_branch"]
    zc, zs = oc["m0"] == 0, s32["m0"] == 0
    bad = np.flatnonzero(zc != zs)
    rows.append({"id": "zero_energy_mask", "observable": "zero_energy_mask", "verdict": "FAIL" if bad.size else "PASS",
                 "n_mismatch": int(bad.size), "first": [{"ix": int(ix[i]), "iy": int(iy[i])} for i in bad[:10]],
                 "rule": "candidate m0 == 0 exactly where serial32 m0 == 0 (F1 reference); ref64 mask branch points excluded from bands: "
                         f"{int(flip.size)}"})
    en = z["stratum_all_energetic"]
    for s in spec["required_strata"]:
        idx0 = z["stratum_" + s] if ("stratum_" + s) in z.files else np.array([], np.int32)
        if idx0.size == 0:
            rows.append({"id": f"{s}", "observable": "stratum", "verdict": "INCOMPLETE", "why": "required stratum empty"})
            continue
        for ob in L.OBS:
            idx = np.setdiff1d(idx0, flip)
            n_low = 0
            if ob in L.ENERGETIC_ONLY:
                n_low = int(idx.size - np.intersect1d(idx, en).size)
                idx = np.intersect1d(idx, en)
            br = b["bands"].get(s, {}).get(ob)
            if br is None:
                rows.append({"id": f"{s}.{ob}", "observable": ob, "verdict": "INCOMPLETE", "why": "band missing from the cache"})
                continue
            if idx.size == 0 or br.get("empty"):
                rows.append({"id": f"{s}.{ob}", "observable": ob, "verdict": "INCOMPLETE", "why": "empty support"})
                continue
            c = oc[ob][idx]
            if ob in L.CIRCULAR:
                e64, e32 = L.circ_diff(c, r64[ob][idx]), L.circ_diff(c, s32[ob][idx])
                bias32 = bias64 = None
            else:
                e64, e32 = np.abs(c - r64[ob][idx]), np.abs(c - s32[ob][idx])
                bias32, bias64 = L.finite((c - s32[ob][idx]).mean()), L.finite((c - r64[ob][idx]).mean())
            B = br["band"]
            mx = float(e64.max())
            # float64 evaluation allowance of the integral (pre-registered, v4_manifest observables.eval_allowance): the
            # observables are float64 sums of <= 1152 bin terms, |rounding| <= n u sum|x| < 1e-12 |x|; degrees: 1e-9 deg
            eps = 1e-9 if ob in ("dir", "dspr") else 1e-12 * float(np.abs(r64[ob][idx]).max())
            if br["band_kind"] == "zero":
                ok = mx == 0.0                                         # zero band: exact equality, no ratio, no allowance
                eps = 0.0
            else:
                ok = mx <= B + eps
            raw = max(0.0, mx - B)                                     # literal, never reduced by the allowance (Sol r1)
            rows.append({"id": f"{s}.{ob}", "observable": ob, "verdict": "PASS" if ok else "FAIL", "n": int(idx.size),
                         "n_low_energy_excluded": n_low, "band": B, "band_kind": br["band_kind"],
                         "max_abs_vs_ref64": L.finite(mx), "max_abs_vs_serial32": L.finite(e32.max()),
                         "raw_excess_over_band": L.finite(raw), "literal_band_verdict": "PASS" if raw == 0.0 else "FAIL",
                         "adjudication": {"eval_allowance": L.finite(eps), "adjudicated_excess": L.finite(max(0.0, mx - B - eps)),
                                          "verdict": "PASS" if ok else "FAIL"},
                         "signed_bias_vs_serial32": bias32, "signed_bias_vs_ref64": bias64,
                         "worst_vs_ref64": worst(e64, idx, ix, iy)})
    # mask-branch points (serial32 / ref64 disagree on zero energy): scored against serial32 where serial32 holds energy
    # r2 (Sol Pass-2 #2): the row exists on EVERY anchor with a registered mask branch (n_branch > 0), also when no branch
    # point holds serial32 energy (canairy_nest: the zero_energy_mask row then decides) -- the scorer requires it
    pos = np.setdiff1d(flip, np.flatnonzero(zs)) if flip.size else np.array([], int)
    if flip.size:
        bad = {}
        for ob in ("action", "m0", "hs"):
            br = b["bands"].get("all_points", {}).get(ob)
            if br is None:
                bad[ob] = "band missing"
                continue
            d32 = np.abs(oc[ob][pos] - s32[ob][pos])
            if d32.size and float(d32.max()) > br["band"]:              # no serial32-energetic branch point: nothing to score
                bad[ob] = {"max_abs_vs_serial32": L.finite(d32.max()), "band_all_points": br["band"], **worst(d32, pos, ix, iy)}
        rows.append({"id": "mask_branch.serial32", "observable": "mask_branch", "verdict": "FAIL" if bad else "PASS", "n": int(pos.size),
                     "n_branch": int(flip.size), "failed": bad, "rule": "|cand - serial32| <= B[all_points] at every mask-branch point with serial32 energy"})
    # per-bin action and energy on the cached transects (a drifting tail or a bin swap that conserves Hs)
    sig = z["sigma"]
    for s in ("upstream", "shelf", "breaker", "lee"):
        if s not in spec["required_strata"]:
            continue
        lack = [k for k in ("transect_" + s, "spec64_" + s) if k not in z.files] + ([] if s in b.get("transect_bins", {}) else ["transect_bins"])
        if lack:                                                        # Sol r1 Class A #2: a missing transect is INCOMPLETE
            for nm in ("action_bin", "energy_bin"):
                rows.append({"id": f"{s}.{nm}", "observable": "spectrum_bins", "verdict": "INCOMPLETE", "why": f"cache lacks {lack}"})
            continue
        t = z["transect_" + s]
        n64 = np.asarray(z["spec64_" + s], np.float64)
        nc = np.asarray(cand_hot["ac2"][:, :, t], np.float64)
        tb = b["transect_bins"][s]
        for nm, dd in (("action_bin", np.abs(nc - n64)), ("energy_bin", np.abs(nc - n64) * sig[None, :, None])):
            B = tb[nm]["band"]
            mx = float(dd.max())
            ok = (mx == 0.0) if tb[nm]["band_kind"] == "zero" else (mx <= B)
            j = np.unravel_index(int(np.argmax(dd)), dd.shape)
            rows.append({"id": f"{s}.{nm}", "observable": "spectrum_bins", "verdict": "PASS" if ok else "FAIL", "band": B,
                         "max_abs_vs_ref64": L.finite(mx), "excess_over_band": L.finite(max(0.0, mx - B)),
                         "worst": {"dir_bin": int(j[0]), "freq_bin": int(j[1]), "ix": int(ix[t[j[2]]]), "iy": int(iy[t[j[2]]])}})
    it = b["attestation"]["iterations"]
    disc = {"serial32_stop": it["serial32"], "ref64_stop": it["ref64"], "candidate_stop": cand_iters,
            "candidate_equals_serial_stop": cand_iters == it["serial32"] if cand_iters is not None else None}
    return {"anchor": anchor_id, "case": spec["case"], "verdict": combine(rows), "rows": rows, "stop_disclosure": disc,
            "failed": sorted({r["observable"] for r in rows if r["verdict"] == "FAIL"})}


# ------------------------------------------------------------------------------------------------ layer 2
def _gamma(deck):
    m = re.search(r"^\s*BREA\w*\s+CON\w*\s+([-0-9.eE+]+)\s+([-0-9.eE+]+)", deck, re.M | re.I)
    return float(m.group(2)) if m else 0.73


def _frabre(mat, gamma):
    hs, qb = mat.get("Hsig"), mat.get("Qb")
    d = mat.get("Depth") if "Depth" in mat else mat.get("Botlev")
    if hs is None or qb is None or d is None:
        return None
    ok = np.isfinite(hs) & np.isfinite(qb) & np.isfinite(d) & (d > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        B = np.where(ok, (hs / math.sqrt(2.0)) / (gamma * np.where(ok, d, 1.0)), np.nan)
    cls = np.full(hs.shape, -1)
    cls[ok] = np.digitize(B[ok], [0.2, 0.5, 1.0])
    marg = np.zeros(hs.shape, bool)
    for t in (0.2, 0.5, 1.0):
        marg |= ok & (np.abs(B - t) <= 0.02 * t)
    return {"B": B, "cls": cls, "ok": ok, "marg": marg, "qb": qb}


def _deck_mats(deck):
    """MAT files requested by BLOCK commands of a deck (the delivered outputs Layer 2 must find on both sides)."""
    return sorted(set(m.group(1) for m in re.finditer(r"^\s*BLOCK\b[^\n]*?'([^']+\.mat)'", deck, re.M | re.I)))


def layer2(serial_dir, cand_dir, case, man=None, accuracy=None, mat_override=None, swgcmp=True, forced=None, census=None, fixture=None):
    """accuracy: candidate (acc, stop_iteration) override (mutants); mat_override: candidate MAT fields (mutants);
    forced: registered forced iteration count (the forced-18 run) -> row forced_iterations.
    census / fixture (lane m1b-f1-v4-ratify, rotation decks): the registered census of the run (v4_manifest.json
    rotation.census) instead of layer2.census[case], and the F1 fixture whose constants the tables use (default: case)."""
    man = man or L.load_strict(MAN_PATH)
    cen = census if census is not None else man["layer2"].get("census", {}).get(case)
    rows = []
    if cen is None:
        rows.append({"id": "census", "observable": "census", "verdict": "INCOMPLETE", "why": f"deck {case} has no registered census"})
        cen = {"mat_outputs": [], "source_terms": [], "rows": []}
    acc_s, it_s = L.accuracy_log(serial_dir)
    acc_c, it_c = accuracy if accuracy is not None else L.accuracy_log(cand_dir)
    hs_ = os.path.join(serial_dir, "swg_final.hot")
    nwet = int(len(L.hot(hs_)["ix"])) if os.path.exists(hs_) else None
    if not acc_s or it_s == 0 or not os.path.exists(os.path.join(cand_dir, "PRINT")) and accuracy is None:
        rows.append({"id": "accuracy_history", "observable": "accuracy_history", "verdict": "INCOMPLETE", "why": "no accuracy log"})
    elif len(acc_s) != it_s - 1 or len(acc_c) != it_c - 1:
        # Sol r1 Class A #4: a truncated (1/17) or padded trace is never compared on its intersection
        rows.append({"id": "accuracy_history", "observable": "accuracy_history", "verdict": "INCOMPLETE",
                     "why": "incomplete accuracy trace", "n_serial": len(acc_s), "expected_serial": it_s - 1,
                     "n_candidate": len(acc_c), "expected_candidate": it_c - 1})
    else:
        n = min(len(acc_s), len(acc_c))
        dpp = [abs(acc_c[i][0] - acc_s[i][0]) for i in range(n)]
        req_same = all(acc_c[i][1] == acc_s[i][1] for i in range(n))
        mx = max(dpp) if dpp else 0.0
        rows.append({"id": "accuracy_history", "observable": "accuracy_history", "verdict": "PASS" if (mx <= 1.0 and req_same and n > 0) else "FAIL",
                     "max_abs_pp": L.finite(mx), "at_iteration": (int(np.argmax(dpp)) + 2) if dpp else None, "n_compared": n,
                     "n_serial": len(acc_s), "n_candidate": len(acc_c),
                     "required_equal": req_same, "rule": "complete traces; |pct_cand - pct_serial| <= 1.0 pp per iteration (PRINT accuracy log)"})
        marg = []
        for k in (it_s - 2, it_s - 3):
            if 0 <= k < len(acc_s) and nwet:
                marg.append((acc_s[k][0] - acc_s[k][1]) * nwet / 100.0)
        flip = it_c != it_s
        marginal = bool(marg) and min(abs(m) for m in marg) <= 1.0
        rows.append({"id": "stopc_flip", "observable": "convergence", "verdict": "PASS" if (not flip or marginal) else "FAIL",
                     "serial_stop": it_s, "candidate_stop": it_c, "flip": flip, "serial_margin_cells": [L.finite(m) for m in marg],
                     "n_wet_active": nwet, "marginal": marginal, "margin_witness": "[I] n_wet = active hotfile points (per-point predicates deferred [U])"})
    if forced is not None:
        okf = it_s == forced and it_c == forced
        rows.append({"id": "forced_iterations", "observable": "convergence", "verdict": "PASS" if okf else "FAIL", "registered": forced,
                     "serial": it_s, "candidate": it_c})
    deck = open(os.path.join(serial_dir, "INPUT")).read() if os.path.exists(os.path.join(serial_dir, "INPUT")) else ""
    want = _deck_mats(deck)
    present_s = sorted(f for f in want if os.path.exists(os.path.join(serial_dir, f)))
    present_c = sorted(f for f in want if mat_override is not None or os.path.exists(os.path.join(cand_dir, f)))
    mok = bool(deck) and want == sorted(cen["mat_outputs"]) and present_s == want and present_c == want
    rows.append({"id": "mat_census", "observable": "delivery", "verdict": "PASS" if mok else "INCOMPLETE", "registered": cen["mat_outputs"],
                 "deck_block_mats": want, "serial_present": present_s, "candidate_present": present_c,
                 "rule": "every registered MAT output is requested by the deck and delivered by BOTH runs"})
    mats_s = present_s
    if mats_s:
        ms = L.mat_fields(os.path.join(serial_dir, mats_s[0]))
        mc = mat_override if mat_override is not None else (L.mat_fields(os.path.join(cand_dir, mats_s[0])) if os.path.exists(os.path.join(cand_dir, mats_s[0])) else None)
        if mc is None:
            rows.append({"id": "mat", "observable": "delivery", "verdict": "INCOMPLETE", "why": "candidate MAT file missing"})
        else:
            deck = open(os.path.join(serial_dir, "INPUT")).read()
            g = _gamma(deck)
            fs, fc = _frabre(ms, g), _frabre(mc, g)
            if fs is not None and fc is not None:
                nm = ~(fs["marg"] | fc["marg"]) & fs["ok"] & fc["ok"]
                diff = nm & (fs["cls"] != fc["cls"])
                cons = {}
                for tag, f in (("serial", fs), ("candidate", fc)):
                    q, c0 = f["qb"], ~f["marg"] & f["ok"]
                    cons[tag] = int((c0 & (f["cls"] == 0) & (q != 0)).sum() + (c0 & (f["cls"] == 3) & (q != 1)).sum()
                                    + (c0 & (f["cls"] == 1) & (q == 0) & (f["B"] >= 0.25)).sum())
                counts = {k: [int((f["cls"] == c).sum()) for c in range(4)] for k, f in (("serial", fs), ("candidate", fc))}
                qbon = {k: [int(((f["qb"] > 0) & (f["cls"] == c)).sum()) for c in range(4)] for k, f in (("serial", fs), ("candidate", fc))}
                locs = np.argwhere(diff)[:10]
                okv = (not diff.any()) and cons["candidate"] <= cons["serial"] and qbon["serial"] == qbon["candidate"]
                rows.append({"id": "frabre_branch", "observable": "frabre_branch", "verdict": "PASS" if okv else "FAIL", "gamma": g,
                             "witness": "PROXY from delivered Hsig / Depth / Qb; operand witnesses ETOT / HM / KTETA deferred [U]",
                             "class_counts_B_0.2_0.5_1": counts, "qb_positive_per_class": qbon, "n_nonmarginal_class_changes": int(diff.sum()),
                             "first_changes_iy_ix": [[int(a) + 1, int(b_) + 1] for a, b_ in locs], "qb_inconsistent": cons,
                             "n_marginal": int((fs["marg"] | fc["marg"]).sum())})
                on_s = [int(np.argmax(r >= 0.01)) if (r >= 0.01).any() else -1 for r in np.nan_to_num(fs["qb"])]
                on_c = [int(np.argmax(r >= 0.01)) if (r >= 0.01).any() else -1 for r in np.nan_to_num(fc["qb"])]
                disp = [(j, on_s[j], on_c[j]) for j in range(len(on_s)) if on_s[j] != on_c[j]
                        and not (on_s[j] >= 0 and fs["marg"][j, on_s[j]]) and not (on_c[j] >= 0 and fc["marg"][j, on_c[j]])]
                rows.append({"id": "breaking_front", "observable": "frabre_branch", "verdict": "PASS" if not disp else "FAIL",
                             "n_rows": len(on_s), "n_displaced_rows": len(disp), "first": [list(map(int, x)) for x in disp[:5]]})
            src = [k for k in ("Swind", "Swcap", "Ssurf", "Sfric", "Snl4", "Snl3", "Genwind") if k in ms and k in mc]
            lack = [k for k in cen["source_terms"] if k not in ms or k not in mc]
            if lack:
                rows.append({"id": "source_closure", "observable": "source_closure", "verdict": "INCOMPLETE",
                             "why": f"registered source terms missing: {lack}"})
            elif src:
                bad = {}
                for k in src:
                    a, c = ms[k], mc[k]
                    ok = np.isfinite(a) & np.isfinite(c)
                    pk = float(np.nanmax(np.abs(a[ok]))) if ok.any() else 0.0
                    sel = ok & (np.abs(a) >= 1e-3 * pk) if pk > 0 else np.zeros(a.shape, bool)
                    bad[k] = {"n_sign_flips": int((sel & (np.sign(a) != np.sign(c))).sum()), "n_judged": int(sel.sum()),
                              "global_sum_serial": L.finite(np.nansum(a[ok])), "global_sum_candidate": L.finite(np.nansum(c[ok]))}
                tot_s = sum(np.nan_to_num(ms[k]) for k in src)
                tot_c = sum(np.nan_to_num(mc[k]) for k in src)
                res = tot_c - tot_s
                j = np.unravel_index(int(np.argmax(np.abs(res))), res.shape)
                rows.append({"id": "source_closure", "observable": "source_closure",
                             "verdict": "PASS" if all(v["n_sign_flips"] == 0 for v in bad.values()) else "FAIL", "terms": bad,
                             "registered_terms": cen["source_terms"],
                             "signed_local_source_residual": {"max_abs": L.finite(np.abs(res).max()), "at_iy_ix": [int(j[0]) + 1, int(j[1]) + 1],
                                                              "signed_sum": L.finite(res.sum()), "note": "report: sum of registered terms, cand - serial, per cell"}})
            if "Hsig" in ms and "Hsig" in mc:
                nviol = nseg = 0
                for rs, rc in zip(ms["Hsig"], mc["Hsig"]):
                    ds, dc = np.diff(rs), np.diff(rc)
                    run = 0
                    res = 1e-3 * float(np.nanmax(np.abs(rs))) if np.isfinite(rs).any() else 0.0
                    for i in range(len(ds)):
                        run = run + 1 if (np.isfinite(ds[i]) and ds[i] >= res and res > 0) else 0
                        if run >= 5:
                            nseg += 1
                            if not (np.isfinite(dc[i - 4:i + 1]).all() and (dc[i - 4:i + 1] >= 0).all()):
                                nviol += 1
                rows.append({"id": "monotonicity", "observable": "monotonicity", "verdict": "PASS" if nviol == 0 else "FAIL",
                             "n_serial_monotone_windows": nseg, "n_violated": nviol,
                             "rule": "serial windows of 5 consecutive increments each >= 1e-3 max Hs of the row (resolvable growth)"})
    hot_c = os.path.join(cand_dir, "swg_final.hot")
    if os.path.exists(hs_) and os.path.exists(hot_c):
        hs_d, hc_d = L.hot(hs_), L.hot(hot_c)
        th = np.degrees(hs_d["theta"]) % 360
        seam = (np.minimum(th, 360 - th) <= 1.5 * np.degrees(hs_d["dtheta"]))
        es = (np.asarray(hs_d["ac2"], np.float64)[seam]).sum()
        ec = (np.asarray(hc_d["ac2"], np.float64)[seam]).sum()
        rows.append({"id": "seam_report", "observable": "seam", "verdict": "PASS", "n_seam_bins": int(seam.sum()),
                     "seam_action_sum_serial": L.finite(es), "seam_action_sum_candidate": L.finite(ec), "note": "report; judged by f1_state hot.AC2"})
    if swgcmp:
        rows += _f1_tables(serial_dir, cand_dir, fixture or case, mats_s)
    have = {r["id"] for r in rows}
    for rid in cen["rows"]:                                             # the frozen census of the deck: nothing may vanish
        if rid not in have and (swgcmp or not rid.startswith("f1:")):  # (f1 rows only when the caller runs swgcmp)
            rows.append({"id": rid, "observable": "census", "verdict": "INCOMPLETE", "why": "registered row not produced"})
    for u in man["layer2"]["deferred_U"]:
        rows.append({"id": "deferred", "observable": "deferred", "verdict": "INCOMPLETE", "why": "[U] " + u, "deferred": True})
    return {"case": case, "verdict": combine([r for r in rows if not r.get("deferred")]), "verdict_with_deferred": combine(rows),
            "rows": rows, "failed": sorted({r["observable"] for r in rows if r["verdict"] == "FAIL"})}


def _f1_tables(serial_dir, cand_dir, case, mats):
    from swgcmp import api
    out = []
    for tab, files in (("outputs.proposed.json", mats), ("state.freerun.proposed.json", ["swg_final.hot"])):
        for fn in files:
            a, c = os.path.join(serial_dir, fn), os.path.join(cand_dir, fn)
            if not os.path.exists(c):
                out.append({"id": f"f1:{fn}", "observable": "f1_tables", "verdict": "INCOMPLETE", "why": "missing candidate file"})
                continue
            try:
                doc = api.compare_paths(a, c, os.path.join(L.ROOT, "tests", "tolerances", tab), case=case)
                out.append({"id": f"f1:{fn}", "observable": "f1_tables", "verdict": "PASS" if doc["verdict"] == "PASS" else "FAIL", "table": tab,
                            "fields_compared": doc.get("fields_compared"), "fail_reasons": doc.get("fail_reasons", [])[:6]})
            except Exception as e:                                      # noqa: BLE001 - any comparator failure fails closed
                out.append({"id": f"f1:{fn}", "observable": "f1_tables", "verdict": "FAIL", "why": f"comparator error {type(e).__name__}: {e}"[:300]})
    return out


# ------------------------------------------------------------------------------------------------ layer 3
def _sdiff(ob, a, b):
    """Signed difference a - b; DIR is circular: the signed shortest arc in (-180, 180] across the 0/360 seam."""
    return ((a - b + 180.0) % 360.0) - 180.0 if ob == "dir" else a - b


def scene_registration(scene, man):
    """r2 (Sol Pass-2 #5): K, sites, scales, frozen keys and observables come from the preregistration (v4_manifest.json
    layer3.registration), never from the scene document; a scene declaring anything else is rejected."""
    reg = man["layer3"]["registration"]
    exp = ["base"] + [f"{st}{sg}{h}" for st in reg["sites"] for h in (reg["h"], reg["h2"]) for sg in "+-"]
    bad = {}
    for k, want in (("finalist_k", reg["top_k"]), ("sites", reg["sites"]), ("h", reg["h"]), ("h2", reg["h2"]),
                    ("observables", reg["observables"])):
        if scene.get(k) != want:
            bad[k] = {"scene": scene.get(k), "registered": want}
    if sorted(scene.get("frozen_keys") or []) != sorted(exp) or sorted(reg["frozen_keys"]) != sorted(exp):
        bad["frozen_keys"] = {"scene": scene.get("frozen_keys"), "registered": reg["frozen_keys"]}
    return reg, exp, bad


def layer3(scene, cand_variant, flip_sign=None, man=None):
    """scene: the scene document (v4_scene.py measure).  flip_sign: (site, observable) whose candidate difference is negated
    (gradient_sign_flip mutant).  Census (Sol r1 Class A #5): the frozen perturbation set (base, +-h, +-h/2 at every site) must
    be present and CONVERGED for serial32, ref64 and the candidate, and the cold re-score set (candidate finalists + nearest
    excluded rival) must be complete and converged -- anything missing or at maxiter is INCOMPLETE, never dropped."""
    man = man or L.load_strict(MAN_PATH)
    rows = []
    reg, exp, rbad = scene_registration(scene, man)
    rows.append({"id": "scene_registration", "observable": "perturbation_census", "verdict": "FAIL" if rbad else "PASS", "mismatch": rbad,
                 "rule": "scene K / sites / h / h2 / frozen keys / observables == v4_manifest.json layer3.registration"})
    sv = scene.get("variants") or {}
    if cand_variant not in sv or "serial" not in sv or "ref64" not in sv:
        rows.append({"id": "variants", "observable": "perturbation_census", "verdict": "INCOMPLETE", "why": "missing variant"})
        return {"scene": scene.get("scene"), "candidate": cand_variant, "verdict": combine(rows), "rows": rows,
                "failed": sorted({r["observable"] for r in rows if r["verdict"] == "FAIL"})}
    frozen = scene.get("frozen_keys") or []
    miss, nonconv = {}, {}
    for v in ("serial", "ref64", cand_variant):
        r = sv[v]["runs"]
        miss[v] = [k for k in exp if k not in r]
        nonconv[v] = [k for k in exp if k in r and not (r[k].get("converged") is True and not r[k]["maxiter"])]
    census_ok = sorted(frozen) == sorted(exp) and not any(miss.values()) and not any(nonconv.values())
    rows.append({"id": "perturbation_census", "observable": "perturbation_census", "verdict": "PASS" if census_ok else "INCOMPLETE",
                 "frozen": exp, "missing": miss, "not_converged_or_maxiter": nonconv,
                 "rule": "every frozen run (base, +-h, +-h/2 per site) present and converged for serial32, ref64 and the candidate"})
    if not census_ok:
        return {"scene": scene["scene"], "candidate": cand_variant, "verdict": combine(rows), "rows": rows,
                "failed": sorted({r["observable"] for r in rows if r["verdict"] == "FAIL"})}
    R = {v: sv[v]["runs"] for v in ("serial", "ref64", cand_variant)}
    dry = lambda v, k: [tuple(x) for x in (R[v][k].get("dry_ids") or [])]
    # wet/dry transitions: exact grid-keyed masks, scored separately (locations), never inside a continuous difference
    trans, mask_bad = {}, []
    for k in exp:
        sets = {v: set(dry(v, k)) for v in R}
        if len({frozenset(x) for x in sets.values()}) != 1 or any(R[v][k].get("dry_ids") is None for v in R):
            mask_bad.append(k)
        zs, zc = {tuple(x) for x in R["serial"][k]["zero_energy_ids"]}, {tuple(x) for x in R[cand_variant][k]["zero_energy_ids"]}
        if k != "base":
            b0 = set(dry("serial", "base"))
            ch = sorted(sets["serial"] ^ b0)
            if ch:
                trans[k] = {"n_cells": len(ch), "cells": [list(c) for c in ch[:20]],
                            "zero_energy_equal_on_transition_cells": all((c in zs) == (c in zc) for c in ch)}
        if zs != zc:
            trans.setdefault(k, {})["zero_energy_mask_differs"] = len(zs ^ zc)
    tbad = mask_bad or any(not t.get("zero_energy_equal_on_transition_cells", True) or t.get("zero_energy_mask_differs") for t in trans.values())
    rows.append({"id": "wetdry_transitions", "observable": "wetdry_transitions", "verdict": "FAIL" if tbad else "PASS",
                 "transitions": trans, "mask_mismatch_between_variants": mask_bad,
                 "rule": "identical grid-keyed dry masks for serial32 / ref64 / candidate on every run; the candidate's zero-energy set "
                         "equals serial32's on every run (transition cells included)"})
    h, h2 = reg["h"], reg["h2"]
    cen = {"n_res": 0, "n_rev": 0, "n_amb": 0, "detail": []}
    one = {"n_res": 0, "n_rev": 0, "n_amb": 0, "detail": []}
    excluded = []
    for site in reg["sites"]:
        chg = {sg: any(set(dry("serial", f"{site}{sg}{x}")) != set(dry("serial", "base")) for x in (h, h2)) for sg in "+-"}
        if chg["+"] and chg["-"]:
            excluded.append({"site": site, "why": "both sides change the wet mask at some scale: no differentiable side"})
            continue
        kind = "central" if not (chg["+"] or chg["-"]) else ("one_sided_plus" if chg["-"] else "one_sided_minus")
        for ob in reg["observables"]:
            def diff(v, x):
                p, m, b0 = R[v][f"{site}+{x}"]["obs"][ob], R[v][f"{site}-{x}"]["obs"][ob], R[v]["base"]["obs"][ob]
                if kind == "central":
                    return _sdiff(ob, p, m) / (2.0 * float(x))
                if kind == "one_sided_plus":
                    return _sdiff(ob, p, b0) / float(x)
                return _sdiff(ob, b0, m) / float(x)
            s_h, s_h2, r_h, c_h, c_h2 = diff("serial", h), diff("serial", h2), diff("ref64", h), diff(cand_variant, h), diff(cand_variant, h2)
            if flip_sign == (site, ob):
                c_h, c_h2 = -c_h, -c_h2
            u = abs(s_h - s_h2) + abs(s_h - r_h)
            resolvable = abs(s_h) > u and np.sign(s_h) == np.sign(s_h2)
            rev = resolvable and (np.sign(c_h) != np.sign(s_h) or np.sign(c_h2) != np.sign(s_h2))
            t = cen if kind == "central" else one
            t["n_res"] += int(resolvable)
            t["n_rev"] += int(rev)
            t["n_amb"] += int(not resolvable)
            t["detail"].append({"site": site, "observable": ob, "difference": kind, "cd_serial_h": L.finite(s_h), "cd_serial_h2": L.finite(s_h2),
                                "cd_ref64_h": L.finite(r_h), "cd_cand_h": L.finite(c_h), "cd_cand_h2": L.finite(c_h2), "u": L.finite(u),
                                "resolvable": bool(resolvable), "reversed": bool(rev)})
    n_any = cen["n_res"] + one["n_res"]
    for rid, t in (("gradient_sign", cen), ("gradient_sign_one_sided", one)):
        rows.append({"id": rid, "observable": "gradient_sign",
                     "verdict": "FAIL" if t["n_rev"] else ("PASS" if n_any else "INCOMPLETE"),
                     "n_resolvable": t["n_res"], "n_ambiguous": t["n_amb"], "n_resolved_reversals": t["n_rev"], "detail": t["detail"],
                     "excluded_sites": excluded if rid == "gradient_sign" else None,
                     "rule": ("central differences only where serial32 / ref64 / candidate keep the base mask at both scales" if rid == "gradient_sign"
                              else "one-sided differences from the side whose mask is unchanged at BOTH scales (same side, same scale "
                                   "for every variant); zero qualifying windows = zero demonstrated coverage")})
    # ranking at the finalist cutoff (the complete frozen set; pairwise precision uncertainty)
    K = reg["top_k"]                                                    # preregistered, never the scene's declaration
    keys = list(exp)
    ls = {k: R["serial"][k]["obs"]["loss"] for k in keys}
    lc = {k: R[cand_variant][k]["obs"]["loss"] for k in keys}
    lr = {k: R["ref64"][k]["obs"]["loss"] for k in keys}
    if flip_sign is not None and flip_sign[1] == "loss":                # the mutant reverses the candidate's loss landscape
        site = flip_sign[0]
        for k in keys:
            if k.startswith(site):
                lc[k] = 2 * lc["base"] - lc[k]
    order_s = sorted(keys, key=lambda k: (ls[k], k))
    order_c = sorted(keys, key=lambda k: (lc[k], k))
    ur = {k: abs(ls[k] - lr[k]) for k in keys}
    fin_s, fin_c = set(order_s[:K]), set(order_c[:K])
    swaps, ties = [], []
    for a in fin_s - fin_c:
        for b_ in fin_c - fin_s:
            (swaps if ls[b_] - ls[a] > ur[a] + ur[b_] else ties).append([a, b_])
    rows.append({"id": "finalist_rank", "observable": "gradient_sign" if flip_sign else "finalist_rank",
                 "verdict": "FAIL" if swaps else "PASS", "K": K, "n_candidates": len(keys),
                 "u_loss_pairwise": {k: L.finite(v) for k, v in ur.items()}, "serial_finalists": order_s[:K],
                 "candidate_finalists": order_c[:K], "nearest_excluded_serial": order_s[K], "resolved_swaps": swaps, "unresolved_ties": ties})
    # strict cold re-score: the candidate's finalists + nearest excluded rival, complete and converged
    need = order_c[:K + 1]
    cold = scene.get("cold_rescore", {}).get(cand_variant) or {}
    cmiss = [k for k in need if k not in cold]
    cnon = [k for k in need if k in cold and not (isinstance(cold[k], dict) and cold[k].get("converged") is True and not cold[k].get("maxiter"))]
    if cmiss or cnon:
        rows.append({"id": "cold_rescore", "observable": "cold_rescore", "verdict": "INCOMPLETE", "required": need, "missing": cmiss,
                     "not_converged": cnon, "why": "cold re-score set incomplete or not converged"})
    else:
        bad = [k for k in need if cold[k]["loss"] != lc[k]]
        rows.append({"id": "cold_rescore", "observable": "cold_rescore", "verdict": "PASS" if not bad else "FAIL", "required": need,
                     "rescored": sorted(cold), "mismatch": bad})
    return {"scene": scene["scene"], "candidate": cand_variant, "verdict": combine(rows), "rows": rows,
            "failed": sorted({r["observable"] for r in rows if r["verdict"] == "FAIL"})}


# ------------------------------------------------------------------------------------------------ CLI
def main(argv=None):
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    p1 = sp.add_parser("layer1")
    p1.add_argument("--bands", required=True)
    p1.add_argument("--cache", required=True)
    p1.add_argument("--anchor", required=True)
    p1.add_argument("--cand", required=True)
    p1.add_argument("--out", required=True)
    p2 = sp.add_parser("layer2")
    p2.add_argument("--serial", required=True)
    p2.add_argument("--cand", required=True)
    p2.add_argument("--case", required=True)
    p2.add_argument("--out", required=True)
    p2.add_argument("--forced", type=int)
    p2.add_argument("--no-f1", action="store_true", help="transformed deck (forced run): the F1 tables bind the registered deck "
                    "and are judged on the free run")
    p3 = sp.add_parser("layer3")
    p3.add_argument("--scene", required=True)
    p3.add_argument("--cand-variant", required=True)
    p3.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "layer1":
        bands = L.load_strict(a.bands)
        _, it = L.accuracy_log(a.cand)
        doc = layer1(bands, a.cache, a.anchor, L.hot(os.path.join(a.cand, "swg_final.hot")), it)
    elif a.cmd == "layer2":
        doc = layer2(a.serial, a.cand, a.case, forced=a.forced, swgcmp=not a.no_f1)
    else:
        doc = layer3(L.load_strict(a.scene), a.cand_variant)
    L.dump(doc, a.out)
    print(f"[v4-judge] {a.cmd} {doc.get('anchor') or doc.get('case') or doc.get('scene')}: {doc['verdict']} failed={doc.get('failed')}")
    return 0 if doc["verdict"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
