#!/usr/bin/env python3
"""V4-PROD Layer-4 mandatory negative mutants (lane m1b-v4-prod; CPU only, no GPU command).

  v4_mutants.py --work W --out mutants.json

Each mutant is applied to a REAL serial candidate (its own unmutated control must PASS the same judge call) and must be
KILLED for its intended observable (manifest layer4.mutants):
  stale_history       Layer 2, accuracy_history: the candidate reports the accuracy history one iteration stale (every
                      iteration repeats the previous percentage) while its hotfile and stop iteration are unchanged
                      (FINDINGS E26: a stale history can leave AC2 bitwise identical)            -> haringvliet01, m1b_wind_cap
  wrong_qb_branch     Layer 2, frabre_branch: QB of every non-marginal 0.2 <= B < 0.5 breaking cell is delivered as the
                      B < 0.2 branch (QB = 0)                                                    -> m1b_roi_surfspot_a
  phase_bin_swap      Layer 1, spectrum_bins (+ directional): at every point the spectrum's peak direction bin is swapped
                      with the opposite bin at every frequency -- m0 and Hs are conserved (the hs rows must still PASS)
                                                                                                  -> A3 haringvliet01, A2
  gradient_sign_flip  Layer 3, gradient_sign: the candidate's central difference of one resolvable (site, observable) is
                      negated                                                                    -> surrogate scene
W: the gate work directory (W/runs, W/cache, W/v4_bands.json, W/scene.json).
"""
import argparse
import copy
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v4lib as L  # noqa: E402
import v4_judge as J  # noqa: E402


def stale(acc):
    return [list(acc[0])] + [[acc[i - 1][0], acc[i][1]] for i in range(1, len(acc))]


def phase_bin_swap(h):
    a = np.array(h["ac2"], copy=True)
    mdc = a.shape[0]
    e = a.sum(axis=1)                                                  # (mdc, npts)
    jp = e.argmax(axis=0)
    jo = (jp + mdc // 2) % mdc
    pts = np.arange(a.shape[2])
    pk, op = a[jp, :, pts].copy(), a[jo, :, pts].copy()
    a[jp, :, pts], a[jo, :, pts] = op, pk
    g = dict(h)
    g["ac2"] = a
    return g


def wrong_qb(mat, gamma):
    m = copy.deepcopy(mat)
    f = J._frabre(m, gamma)
    sel = f["ok"] & ~f["marg"] & (f["cls"] == 1) & (m["Qb"] > 0)
    m["Qb"] = np.where(sel, 0.0, m["Qb"])
    return m, int(sel.sum())


def verdict(control, mutant, intended, extra_ok=True):
    killed = mutant["verdict"] == "FAIL" and intended in mutant.get("failed", []) and extra_ok
    return {"control_verdict": control["verdict"], "mutant_verdict": mutant["verdict"], "mutant_failed_observables": mutant.get("failed", []),
            "intended_observable": intended, "killed": bool(killed and control["verdict"] == "PASS"),
            "control_failed_observables": control.get("failed", [])}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    W = a.work
    R = os.path.join(W, "runs")
    res = {}
    # stale_history (Layer 2) on two decks; the candidate is the serial run itself (control = identity)
    for case in ("haringvliet01", "m1b_wind_cap"):
        d = os.path.join(R, f"{case}-serial")
        ctl = J.layer2(d, d, case, swgcmp=False)
        acc, it = L.accuracy_log(d)
        mut = J.layer2(d, d, case, accuracy=(stale(acc), it), swgcmp=False)
        res[f"stale_history:{case}"] = verdict(ctl, mut, "accuracy_history")
        res[f"stale_history:{case}"]["hotfile_identical"] = True
        res[f"stale_history:{case}"]["stop_iteration_unchanged"] = it
    # wrong_qb_branch (Layer 2)
    case = "m1b_roi_surfspot_a"
    d = os.path.join(R, f"{case}-serial")
    mats = sorted(f for f in os.listdir(d) if f.endswith(".mat"))
    ms = L.mat_fields(os.path.join(d, mats[0]))
    g = J._gamma(open(os.path.join(d, "INPUT")).read())
    mm, n = wrong_qb(ms, g)
    ctl = J.layer2(d, d, case, mat_override=ms, swgcmp=False)
    mut = J.layer2(d, d, case, mat_override=mm, swgcmp=False)
    res[f"wrong_qb_branch:{case}"] = verdict(ctl, mut, "frabre_branch", n > 0)
    res[f"wrong_qb_branch:{case}"]["n_cells_mutated"] = n
    # phase_bin_swap (Layer 1)
    bands = L.load_strict(os.path.join(W, "v4_bands.json"))
    for anchor, case in (("A3_crossing_swell_dia_triads", "haringvliet01"), ("A2_steep_bar_breaking", "m1b_roi_surfspot_a")):
        d = os.path.join(R, f"{case}-serial")
        h = L.hot(os.path.join(d, "swg_final.hot"))
        _, it = L.accuracy_log(d)
        ctl = J.layer1(bands, os.path.join(W, "cache"), anchor, h, it)
        hm = phase_bin_swap(h)
        mut = J.layer1(bands, os.path.join(W, "cache"), anchor, hm, it)
        hs_rows = [r for r in mut["rows"] if r.get("observable") in ("hs", "m0", "action")]
        hs_ok = bool(hs_rows) and all(r["verdict"] == "PASS" for r in hs_rows)
        dhs = float(np.abs(L.integrate(hm)["hs"] - L.integrate(h)["hs"]).max())
        res[f"phase_bin_swap:{anchor}"] = verdict(ctl, mut, "spectrum_bins", hs_ok)
        res[f"phase_bin_swap:{anchor}"].update(hs_rows_pass=hs_ok, max_abs_delta_hs=L.finite(dhs))
    # gradient_sign_flip (Layer 3)
    sc_path = os.path.join(W, "scene.json")
    if os.path.exists(sc_path):
        sc = L.load_strict(sc_path)
        cand = "serial"                                                # the control candidate = serial itself
        ctl = J.layer3(sc, cand)
        # a resolvable non-loss observable: the flip then touches the gradient sign only (the loss ranking and the cold
        # re-score stay the control's, so the kill is attributable to gradient_sign alone)
        det = [x for r in ctl["rows"] if r["id"] in ("gradient_sign", "gradient_sign_one_sided")
               for x in r.get("detail", []) if x.get("resolvable") and x["observable"] != "loss"]
        if det:
            tgt = (det[0]["site"], det[0]["observable"])
            mut = J.layer3(sc, cand, flip_sign=tgt)
            res["gradient_sign_flip:surrogate"] = verdict(ctl, mut, "gradient_sign")
            res["gradient_sign_flip:surrogate"]["target"] = list(tgt)
        else:
            res["gradient_sign_flip:surrogate"] = {"killed": False, "why": "no resolvable central difference in the scene"}
    else:
        res["gradient_sign_flip:surrogate"] = {"killed": False, "why": "scene.json missing"}
    fam = {}
    for k, v in res.items():
        f = k.split(":")[0]
        fam[f] = fam.get(f, True) and bool(v.get("killed"))
    need = ("stale_history", "wrong_qb_branch", "phase_bin_swap", "gradient_sign_flip")
    doc = {"mutants": res, "families_killed": {f: fam.get(f, False) for f in need},
           "verdict": "PASS" if all(fam.get(f, False) for f in need) else "FAIL"}
    L.dump(doc, a.out)
    for k, v in res.items():
        print(f"[v4-mutants] {k}: control {v.get('control_verdict')} mutant {v.get('mutant_verdict')} failed {v.get('mutant_failed_observables')} "
              f"-> {'KILLED' if v.get('killed') else 'SURVIVED'}")
    print(f"[v4-mutants] {doc['verdict']}: {doc['families_killed']}")
    return 0 if doc["verdict"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
