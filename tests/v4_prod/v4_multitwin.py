#!/usr/bin/env python3
"""PROPOSED multi-twin / source-term study (lane m1b-f1-v4-ratify; NOT part of the V4-PROD gate, read by no scorer).

Implements the rules pre-registered in tests/tolerances/v4_multitwin.proposed.json "preregistration" (A / B / C):

  v4_multitwin.py layer1 --runs R --cache C --bands B --out F
      A: Layer-1 documents (v4_judge.layer1, unchanged) of serial32 / fma / o3 / o3n / gpu on every anchor run R/<case>-<variant>,
         the multi-twin envelope band_mt = max(up125(4 max_t E_t), 4 ulp32(ref64_abs_max)) over the CPU REAL*4 twins, the
         leave-one-out o3n check and the GPU-prod holdout (refused anchors: NOT-ADMITTED [U], never PASS)
  v4_multitwin.py sources-derive --runs R --out F
      B: bounded rows of Swind / Swcap / Sfric / Snl3 / Snl4 from the CALIBRATION pairs only (reads no holdout run)
  v4_multitwin.py sources-holdout --runs R --rows F --out F2
      B: the written rows judge the holdout pairs (fma / o3 / o3n on surfspot_a/b) and GPU prod on every admitted deck; plus the
         per-pair statistics (abs / rel median, p99, max; energetic vs calm) of every pair
  v4_multitwin.py tpsmoo --runs R --out F3
      C: TPsmoo identity / allowance census per pair (measurement only)

Run directories: R/<case>-<variant> as written by scripts/run_case.sh (CPU) or tests/v4_prod/run_anchor.sh (GPU, run.json
status not_admitted: ... for a refused deck).
"""
import argparse
import hashlib
import json
import math
import os
import sys
import warnings

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v4lib as L  # noqa: E402

PREREG = os.path.join(L.ROOT, "tests", "tolerances", "v4_multitwin.proposed.json")
CPU_TWINS = ("serial", "fma", "o3", "o3n")          # addendum 1: o3n = -O3 -march=native -ffp-contract=fast
SRC_TWINS = ("fma", "o3", "o3n")
QUANT = ("Swind", "Swcap", "Sfric", "Snl3", "Snl4")
CALIB = {"Swind": ["m1b_wind_cap"], "Swcap": ["m1b_wind_cap"], "Sfric": ["m1b_surf", "m1b_sbot"],
         "Snl3": ["m1b_nl_triad", "m1b_nl_triad_lta"], "Snl4": ["m1b_nl_triad", "m1b_nl_triad_lta"]}
HOLDOUT = ["m1b_roi_surfspot_a", "m1b_roi_surfspot_b"]
CALM_FRAC = 0.01


def up125(x):
    if not (x > 0):
        return 0.0
    e = math.floor(math.log10(x))
    for k in (e - 1, e, e + 1):
        for m in (1, 2, 5):
            v = float(f"{m}e{k}")
            if v >= x * (1 - 1e-12):
                return v
    return float(f"1e{e + 2}")


def ulp32(x):
    return float(np.spacing(np.float32(abs(x))))


def prereg_sha():
    d = L.load_strict(PREREG)
    return hashlib.sha256(json.dumps(d["preregistration"], sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def run_state(d):
    """'ok' | 'not_admitted: ...' | 'missing' | other failure text, from run.json (run_case.sh or run_anchor.sh)."""
    p = os.path.join(d, "run.json")
    if not os.path.exists(p):
        return "missing"
    rj = L.load_strict(p)
    if not isinstance(rj, dict):
        return "failed: run.json is not an object"
    st = rj.get("status")
    if isinstance(st, str) and st != "ok":
        return st
    # r1 (Neon Pass-1 minor): exit_code must be the JSON integer 0 (never false / 0.0 / missing) and norm_end, when
    # recorded, exactly true (never 0 / "yes")
    rc, ne = rj.get("exit_code"), rj.get("norm_end", True)
    if not (type(rc) is int and rc == 0) or ne is not True:
        return f"failed rc={rc!r} norm_end={ne!r}"
    return "ok"


def mat_of(runs, case, v):
    d = os.path.join(runs, f"{case}-{v}")
    man = L.load_strict(os.path.join(L.HERE, "v4_manifest.json"))
    mats = man["layer2"]["census"][case]["mat_outputs"]
    if not mats or run_state(d) != "ok":
        return None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return L.mat_fields(os.path.join(d, mats[0]))


# ------------------------------------------------------------------------------------------------------------ A layer 1
def layer1(runs, cache, bands_path, variants=("serial", "fma", "o3", "o3n", "gpu")):
    import v4_judge as J
    bands = L.load_strict(bands_path)
    man = L.load_strict(J.MAN_PATH)
    docs, status = {}, {}
    for a in man["anchors"]:
        for v in variants:
            d = os.path.join(runs, f"{a['case']}-{v}")
            st = run_state(d)
            status[f"{a['id']}.{v}"] = st
            if st != "ok":
                continue
            _, it = L.accuracy_log(d)
            docs[(a["id"], v)] = J.layer1(bands, cache, a["id"], L.hot(os.path.join(d, "swg_final.hot")), it)
    out = {"tool": "v4_multitwin layer1", "preregistration_sha256": prereg_sha(), "run_status": status, "anchors": {}}
    for a in man["anchors"]:
        an = a["id"]
        b = bands["anchors"][an]
        rows = {}
        for v in variants:
            doc = docs.get((an, v))
            for r in (doc or {}).get("rows", []):
                if "max_abs_vs_ref64" not in r:
                    continue
                s, o = r["id"].split(".", 1)
                ref = (b["bands"].get(s, {}).get(o, {}) or {}).get("ref64_abs_max")
                if ref is None:
                    ref = (b.get("transect_bins", {}).get(s, {}).get(o, {}) or {}).get("ref64_peak")
                x = rows.setdefault(r["id"], {"band_literal": r["band"], "ref64_abs_max": ref, "E": {}, "literal": {}})
                x["E"][v] = r["max_abs_vs_ref64"]
                x["literal"][v] = r["verdict"]
        for rid, x in rows.items():
            cal = [x["E"][t] for t in CPU_TWINS if t in x["E"]]
            floor = 4 * ulp32(x["ref64_abs_max"] or 0.0)
            x["complete_calibration"] = len(cal) == len(CPU_TWINS)
            x["band_mt"] = max(up125(4 * max(cal)), floor) if cal else None
            loo = [x["E"][t] for t in ("serial", "fma") if t in x["E"]]
            x["band_loo"] = max(up125(4 * max(loo)), floor) if loo else None
            x["ratio_to_literal"] = {t: (x["E"][t] / x["band_literal"] if x["band_literal"] else None) for t in x["E"]}
            x["o3n_loo"] = None if "o3n" not in x["E"] or x["band_loo"] is None else ("PASS" if x["E"]["o3n"] <= x["band_loo"] else "FAIL")
            x["gpu"] = None if "gpu" not in x["E"] or x["band_mt"] is None else ("PASS" if x["E"]["gpu"] <= x["band_mt"] else "FAIL")
            x["gpu_over_band_mt"] = None if "gpu" not in x["E"] or not x["band_mt"] else x["E"]["gpu"] / x["band_mt"]
        gst = status.get(f"{an}.gpu")
        verd = ("NOT-ADMITTED" if gst and gst.startswith("not_admitted") else "MISSING" if gst != "ok" else
                "PASS" if rows and all(x["gpu"] == "PASS" for x in rows.values()) else "FAIL")
        cpu_lit = {t: (docs[(an, t)]["verdict"] if (an, t) in docs else status.get(f"{an}.{t}")) for t in variants}
        out["anchors"][an] = {"case": a["case"], "n_rows": len(rows), "gpu_band_mt_verdict": verd,
                              "o3n_loo_verdict": "PASS" if rows and all(x["o3n_loo"] == "PASS" for x in rows.values()) else "FAIL",
                              "o3n_loo_failed": sorted(r for r, x in rows.items() if x["o3n_loo"] != "PASS"),
                              "gpu_failed": sorted(r for r, x in rows.items() if x["gpu"] == "FAIL"),
                              "literal_verdicts": cpu_lit, "zero_energy_mask": {t: next((r["verdict"] for r in docs[(an, t)]["rows"]
                                                                                         if r["id"] == "zero_energy_mask"), None)
                                                                                for t in variants if (an, t) in docs},
                              "rows": rows}
    return out


# ------------------------------------------------------------------------------------------------------------ B sources
def _pair(ref, cand):
    """Valid-value differences of one field (NaN = exception value) -> dict of arrays + mask agreement."""
    r, c = np.asarray(ref, np.float64), np.asarray(cand, np.float64)
    vr, vc = np.isfinite(r), np.isfinite(c)
    ok = vr & vc
    peak = float(np.nanmax(np.abs(r[vr]))) if vr.any() else 0.0
    en = ok & (np.abs(np.nan_to_num(r)) >= CALM_FRAC * peak) & (peak > 0)
    d = np.abs(c - r)
    return {"mask_differs": int((vr != vc).sum()), "peak": peak, "d": d, "r": r, "c": c, "ok": ok, "en": en, "calm": ok & ~en}


def _stats(v):
    v = v[np.isfinite(v)]
    if v.size == 0:
        return {"n": 0}
    return {"n": int(v.size), "median": float(np.median(v)), "p99": float(np.percentile(v, 99)), "max": float(v.max()),
            "n_nonzero": int((v != 0).sum())}


def pair_stats(p):
    rel = np.where(p["en"], p["d"] / np.where(p["r"] != 0, np.abs(p["r"]), np.inf), np.nan)
    return {"mask_differs": p["mask_differs"], "peak_ref": p["peak"], "n_valid": int(p["ok"].sum()),
            "active_abs": _stats(np.where(p["en"], p["d"], np.nan)), "active_rel": _stats(rel),
            "calm_abs": _stats(np.where(p["calm"], p["d"], np.nan)), "all_abs": _stats(np.where(p["ok"], p["d"], np.nan)),
            "sign_flips_active": int((p["en"] & (np.sign(p["r"]) != np.sign(p["c"]))).sum())}


def sources_derive(runs):
    rows, ev = {}, {}
    for q in QUANT:
        rel = calm = alla = peak = 0.0
        pairs = []
        for case in CALIB[q]:
            ms = mat_of(runs, case, "serial")
            for t in SRC_TWINS:
                mt = mat_of(runs, case, t)
                if ms is None or mt is None or q not in ms or q not in mt:
                    ev.setdefault(q, {})[f"{case}/{t}"] = "missing"
                    continue
                p = _pair(ms[q], mt[q])
                s = pair_stats(p)
                ev.setdefault(q, {})[f"{case}/{t}"] = s
                pairs.append(f"{case}/{t}")
                rel = max(rel, s["active_rel"].get("max", 0.0))
                calm = max(calm, s["calm_abs"].get("max", 0.0))
                alla = max(alla, s["all_abs"].get("max", 0.0))
                peak = max(peak, p["peak"])
        rows[q] = {"class": "bounded", "status": "PROPOSED", "formats": ["mat5-f4"], "rel": up125(4 * rel),
                   "abs_floor": max(up125(4 * calm), 4 * ulp32(peak)), "abs_error_max": up125(4 * alla),
                   "envelope": {"rel": rel, "calm_abs": calm, "all_abs": alla, "peak": peak, "pairs": pairs},
                   "complete": len(pairs) == len(SRC_TWINS) * len(CALIB[q])}
    return {"tool": "v4_multitwin sources-derive", "preregistration_sha256": prereg_sha(), "calibration": CALIB,
            "rows": rows, "calibration_pairs": ev}


def judge_field(row, ref, cand):
    p = _pair(ref, cand)
    allowed = np.minimum(row["abs_error_max"], np.maximum(row["abs_floor"], row["rel"] * np.abs(np.nan_to_num(p["r"]))))
    over = np.where(p["ok"], p["d"] - allowed, -np.inf)
    worst = float(over.max()) if p["ok"].any() else None
    j = int(np.argmax(over)) if p["ok"].any() else None
    at = None if j is None else [int(x) + 1 for x in np.unravel_index(j, over.shape)]
    # r1 (Neon Pass-1 A3): a field with no valid value pair (n_valid = 0, e.g. all-NaN) is unjudged -> FAIL, never vacuous PASS
    ok = type(p["mask_differs"]) is int and p["mask_differs"] == 0 and worst is not None and worst <= 0
    return {"verdict": "PASS" if ok else "FAIL", "mask_differs": p["mask_differs"], "max_excess": worst, "at_iy_ix": at,
            "ref_at": None if j is None else float(p["r"].ravel()[j]), "cand_at": None if j is None else float(p["c"].ravel()[j]),
            "stats": pair_stats(p)}


def sources_holdout(runs, rows_doc):
    rows = rows_doc["rows"]
    man = L.load_strict(os.path.join(L.HERE, "v4_manifest.json"))
    out = {"tool": "v4_multitwin sources-holdout", "preregistration_sha256": prereg_sha(), "rows_sha256": hashlib.sha256(
        json.dumps(rows, sort_keys=True, separators=(",", ":")).encode()).hexdigest(), "cpu_holdout": {}, "gpu": {}, "gpu_status": {}}
    for q in QUANT:
        for case in HOLDOUT:
            ms = mat_of(runs, case, "serial")
            for t in SRC_TWINS:
                mt = mat_of(runs, case, t)
                if ms is None or mt is None or q not in ms or q not in mt:
                    out["cpu_holdout"].setdefault(q, {})[f"{case}/{t}"] = {"verdict": "MISSING"}
                    continue
                out["cpu_holdout"].setdefault(q, {})[f"{case}/{t}"] = judge_field(rows[q], ms[q], mt[q])
    for case, cen in man["layer2"]["census"].items():
        st = run_state(os.path.join(runs, f"{case}-gpu"))
        terms = [q for q in QUANT if q in cen.get("source_terms", [])]
        if not terms:
            continue
        out["gpu_status"][case] = st
        if st != "ok":
            for q in terms:
                out["gpu"].setdefault(q, {})[case] = {"verdict": "NOT-ADMITTED" if st.startswith("not_admitted") else "MISSING", "status": st[:160]}
            continue
        ms, mg = mat_of(runs, case, "serial"), mat_of(runs, case, "gpu")
        for q in terms:
            out["gpu"].setdefault(q, {})[case] = (judge_field(rows[q], ms[q], mg[q]) if ms is not None and mg is not None and q in ms and q in mg
                                                  else {"verdict": "MISSING"})
    out["summary"] = {q: {"cpu_holdout": sorted({v["verdict"] for v in out["cpu_holdout"].get(q, {}).values()}),
                          "gpu": {c: v["verdict"] for c, v in out["gpu"].get(q, {}).items()}} for q in QUANT}
    return out


# ------------------------------------------------------------------------------------------------------------ C TPsmoo
def tpsmoo(runs):
    man = L.load_strict(os.path.join(L.HERE, "v4_manifest.json"))
    out = {"tool": "v4_multitwin tpsmoo", "rule": "committed TPsmoo row: rel 5e-6, value_ulp32 2, peak witness required else identical", "pairs": {}}
    for case in man["layer2"]["decks"]:
        ms = mat_of(runs, case, "serial")
        if ms is None or "TPsmoo" not in ms:
            continue
        for t in SRC_TWINS + ("gpu",):
            mt = mat_of(runs, case, t)
            if mt is None or "TPsmoo" not in mt:
                continue
            p = _pair(ms["TPsmoo"], mt["TPsmoo"])
            r, c, ok = p["r"], p["c"], p["ok"]
            allow = np.maximum(5e-6 * np.abs(np.nan_to_num(r)), 2 * np.spacing(np.abs(np.nan_to_num(r)).astype(np.float32)).astype(np.float64))
            ident = ok & (r == c)
            within = ok & ~ident & (p["d"] <= allow)
            big = ok & (p["d"] > allow)
            out["pairs"][f"{case}/{t}"] = {"n_valid": int(ok.sum()), "mask_differs": p["mask_differs"], "identical": int(ident.sum()),
                                           "within_rel_or_2ulp": int(within.sum()), "larger": int(big.sum()),
                                           "larger_max_abs_s": float(p["d"][big].max()) if big.any() else 0.0,
                                           "larger_max_rel": float((p["d"][big] / np.abs(r[big])).max()) if big.any() else 0.0}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("layer1")
    p.add_argument("--runs", required=True)
    p.add_argument("--cache", required=True)
    p.add_argument("--bands", required=True)
    p.add_argument("--out", required=True)
    p = sp.add_parser("sources-derive")
    p.add_argument("--runs", required=True)
    p.add_argument("--out", required=True)
    p = sp.add_parser("sources-holdout")
    p.add_argument("--runs", required=True)
    p.add_argument("--rows", required=True)
    p.add_argument("--out", required=True)
    p = sp.add_parser("tpsmoo")
    p.add_argument("--runs", required=True)
    p.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "layer1":
        doc = layer1(a.runs, a.cache, a.bands)
    elif a.cmd == "sources-derive":
        doc = sources_derive(a.runs)
    elif a.cmd == "sources-holdout":
        doc = sources_holdout(a.runs, L.load_strict(a.rows))
    else:
        doc = tpsmoo(a.runs)
    L.dump(doc, a.out)
    print(f"[v4-multitwin] {a.cmd} -> {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
