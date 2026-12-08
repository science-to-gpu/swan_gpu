"""Write the PROPOSED swg-tolerance-2 tables (tests/tolerances/*.proposed.json).

  python -m swgcmp.mktables [--out tests/tolerances] [--check]

Inputs (both in git):
  tests/tolerances/calibration_evidence.m0-oracle.json   the twin calibration of lane m0-oracle (serial <-> o0 / fma on
        eight calibration and six held-out decks): every RETAINED number below is taken from there, unchanged;
  tests/tolerances/fixtures.frozen.json                  per fixture: effective options and the frozen energy-mask
        threshold Hmin_m = sqrt(0.001) * max(valid Hsig_ref), from the pinned serial oracle only (replay --census).
Every other number is a revision required by the critic review docs/consortium/tolerances_review_astra.md (L0070),
quoted next to it and labelled [I] (proposed engineering ceiling) -- pre-registered here BEFORE any GPU result and
before the replay of the twin pairs was looked at.  Status stays PROPOSED: only a manager ledger DECISION after an
independent review changes it.  --check: exit 1 if the files in git differ from what this script writes.
"""
import argparse
import json
import math
import os
import sys

from .strictjson import load_strict

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
TDIR = os.path.join(ROOT, "tests", "tolerances")
STATUS = "PROPOSED - not approved; needs independent review and a manager ledger DECISION"
REVIEW = "docs/consortium/tolerances_review_astra.md"
ULP32_360 = 2.0 ** -15                               # spacing of REAL*4 in [256, 512): ulp32(360 deg) = 3.0517578125e-05
DSPR_FLOOR = math.degrees(math.sqrt(2.0 * 2.0 ** -23))   # (180/pi) sqrt(2 * 2^-23) = 0.0279758... deg
DSPR_MAX = math.degrees(math.sqrt(2.0))                  # sqrt(2) * 180/pi = 81.0284... deg
ITER = r"\[[^\]]*iter=\d+\]$"
DIAG = [{"name": "sharp-front-qc-current", "cases": ["ring"],
         "effective_options": {"grid": "regular", "dir_grid": "sector", "scat": 2, "current": True, "breaking": False},
         "strict": "zero differing defined transport / strict-math words where the slice is supported, otherwise the "
                   "whole-solve CPU fallback or a refusal is reported",
         "prod": "not admitted: the tolerance view is computed and listed (its failures stay visible) and never applied; "
                 "the general JHS / JUBOT / ALIAS1 (ex JDSS3) limits are NOT relaxed for it",
         "note": "admission is by effective options (regular sector grid, SCAT 2 with current, breaking off: ring/INPUT.swn), "
                 "not by the case name; a future sharp-front class needs a mechanism, independent decks and a new decision"}]
PROD_REQ = [
    "a prod AOT build has its own build id, per-site FMA / reciprocal / native FP32, preserved declared DOUBLE and guards, no global fast math",
    "the lockstep evidence is iteration 1 after four sweeps only: V0/V1 math and branch fixtures and V2 full-state, "
    "identical-entry PER-SWEEP comparisons at iterations 1 and >= 2 are required (sweep records are EXACT here: uncalibrated)",
    "free-run bounds apply at each common iteration without resync; output bounds apply to independent stops, mixed batches, hotfiles and the next step / nest",
    "record the raw convergence numerator, denominator, pre-rounded metric and threshold (iter.conv is compared exactly); "
    "run Haringvliet forced-18 and free-stop; a non-marginal predicate flip fails",
    "strict = zero-word comparison (swgcmp --mode strict) on defined transport state and pinned strict-math sites; quirk masks only at documented sites",
    "before a ledger DECISION: pin the table hashes, effective options / field manifest, physical budgets and comparator "
    "version (tests/tolerances/ratification_manifest.json); qualification of a prod binary needs its own pinned serial "
    "comparison JSON and backend witness"]


def envelope(ev, table, name):
    """Retained number of a row of the m0-oracle tables (key by its old match pattern fragment)."""
    for o in ev["tables"][table]["observables"]:
        if name in o["match"]:
            return o
    raise KeyError(name)


def spectrum_row(old, match, l1, why_l1):
    return {"match": match, "class": "spectrum", "rank": 3, "calm_frac": old["calm_frac"], "m0_mask_frac": old["m0_mask_frac"],
            "rel": old["rel"], "abs_calm_frac": old["abs_calm_frac"], "m0_rel": old["m0_rel"], "m0_calm_abs_frac": old["m0_calm_abs_frac"],
            "action_rel": old["action_rel"], "dir_deg": old["dir_deg"], "point_energy_l1_rel_max": l1, "abs_zero_peak": 0,
            "qualification": "engineering-ceiling",
            "note": why_l1 + " Scope: registered record shape (mdc, msc, points) at iteration checkpoints only (only iteration AC2 "
                    "supplied the state calibration); the moment proxies omit output integration windows and tails and qualify no "
                    "delivered HS / period. Zero-input points and all-zero fields must be exactly zero; no negative action where "
                    "the reference has none."}


def state_table(ev, key, level, frozen):
    old = ev["tables"][key]
    spec = envelope(ev, key, "AC2")
    free = level == "freerun"
    l1 = 0.01 if free else spec["rel"]
    why = ("point_energy_l1_rel_max = 0.01 [I]: redistributed-energy budget sum sigma^2 |dN| / sum sigma^2 N_ref on energetic points "
           f"(review: a 50 % bin error can cancel in both moments; {REVIEW} state revision 2)." if free else
           f"point_energy_l1_rel_max = {l1} [I]: equal to the per-bin lockstep ceiling `rel`, so it adds no freedom beyond it and "
           "bounds the calm bins of an energetic point (the review fixes 0.01 for the free run only).")
    obs = [spectrum_row(spec, r"^iter\.AC2" + ITER, l1, why)]
    if free:
        obs.append(spectrum_row(spec, r"^hot\.AC2$", l1, why))
    hb = {"freerun": {"H": (0.005, 0.01), "T": (0.01, 0.05)}, "lockstep": {"H": (5e-06, 0.01), "T": (1e-04, 0.05)}}[level]
    stopc_floor = ("; low-energy floor F_stopc (lane m1b-swgcmp-followup, prereg amendment_swgcmp_followup): b(x) = max(min(cap, rel |x|), "
                   "f) with f = abs_floor_pnums2_frac x PNUMS(2) = 1e-3 x DHABS of the run's own iter.pnums (SWSTPC tests HSABS = "
                   "|HS2 - HS1| <= PNUMS(2) first, swancom1.ftn:9853, 9874-9878: an HS update error <= 1e-3 PNUMS(2) moves that "
                   "predicate's margin by <= 0.1 % of its threshold); PNUMS must be recorded and identical in both paths "
                   "(pnums-missing / pnums-differ); the stored update must still equal the path's own history (update-inconsistent). "
                   "Fresh-twin evidence: worst ratio 0.144 (>= 6.9x headroom) incl. canairy_nest (committed form 5.52) and "
                   "m1b_wind_cap (14.1), tests/tolerances/fresh_twins/jdhs_low_energy_trace.json")
    for o in old["observables"]:
        if "COMPDA" not in o["match"]:
            continue
        name = o["match"].split("COMPDA\\.")[1].split("(")[0]
        if name in ("JDHS", "JDTM"):
            kind = "H" if name == "JDHS" else "T"
            rel, cap = hb[kind]
            obs.append({"match": rf"^iter\.COMPDA\.{name}" + ITER, "class": "convergence_delta", "kind": kind, "rel_hist": rel,
                        "abs_cap_hist": cap, "roundoff_ulp32": 4, "unit": "m" if kind == "H" else "s",
                        **({"abs_floor_pnums2_frac": 1e-3} if kind == "H" else {}),
                        "qualification": "engineering-ceiling",
                        "note": f"replaces rel={o['rel']}, abs_calm_frac={o['abs_calm_frac']} (zeroing every positive correction passed "
                                f"them; {REVIEW} state revision 4). Stored update == serial-order evaluation on the path's own history "
                                "(swancom1.ftn:4815-4829, 9850-9872; SwanConvStopc.ftn90:192-198), exact dry / sentinel rule, and "
                                "|d| <= b(prev) + b(curr) + roundoff with b(x) = min(abs_cap_hist, rel_hist |x_ref|) [I]: "
                                + ("H budget = the free-run JHS / delivered HS ceiling (0.005, capped 0.01 m)" if (free and kind == "H") else
                                   "T budget = the delivered Tm01 ceiling (0.01, capped 0.05 s)" if (free and kind == "T") else
                                   "H budget = the lockstep JHS ceiling 5e-6 (capped 0.01 m)" if kind == "H" else
                                   "T budget = m0_rel + action_rel lockstep ceilings = 1e-4 (capped 0.05 s)")
                                + (stopc_floor if kind == "H" else "")})
            continue
        row = {"match": rf"^iter\.COMPDA\.{'ALIAS1' if name == 'JDSS3' else name}" + ITER, "class": "real", "calm_frac": o["calm_frac"],
               "rel": o["rel"], "abs_calm_frac": o["abs_calm_frac"], "abs_zero_peak": 0, "qualification": "calibrated"}
        if (name, free) in (("JHS", False), ("JUBOT", True)):
            row["calm_monotone"] = True                # L0174 item 1 scoped by L0181: the two reviewed rows ONLY
        if name == "JDSS3":
            row["note"] = ("COMPDA column 1 = the alias of every subarray the run does not use (swanmain.ftn:1791-1840, FINDINGS S6). "
                           "The m0-oracle loader labelled it JDSS3 (last alias in its list); no physical meaning is assigned. The "
                           f"general limits calibrated under that label are retained unchanged ({REVIEW} state revision 1). "
                           "Column-ID audit (lane m1b-swgcmp-followup): ADDDIS receives COMPDA(1,JDSXB / JDSXS / JDSXW / ... / JRADS) "
                           "(swancom1.ftn:3762-3784) and accumulates into each (swancom5.ftn:5116-5147); every unrequested budget column "
                           "aliases column 1, which therefore holds a run-dependent signed SUM of several budget terms (zeroed per "
                           "iteration, swancom1.ftn:1499-1521). Cancellation leaves its relative error unbounded (m1b_wind_cap/fma "
                           "0.225 rel at a near-zero sum): no physical row can be calibrated for it and the fresh decks do not "
                           "change the retained numbers. L0174 item 2 Option (a) is DISABLED (L0181 DECISION): the wind-cap ADDDIS "
                           "store performs read-modify-write on aliasable targets and the static guard (tools/swgcmp/alias1_guard.py) "
                           "cannot prove zero feedback; the row is judged with the retained numbers in every mode until a proved "
                           "admitted-access-map feedback check exists.")
        obs.append(row)
    scope = ("state after every iteration of a FREE run from the same start (differences accumulate and feed back through limiter and "
             "convergence); iteration checkpoints `iter.*[iter=n]` and the delivered hot.AC2" if free else
             "state after ONE iteration (4 sweeps) from a bit-identical entry state: lockstep / re-synchronised comparison; iteration "
             "checkpoints `iter.*[iter=n]` only")
    return {"schema": "swg-tolerance-2", "status": STATUS, "level": level, "comparator": "swgcmp-2.0", "scope": scope,
            "default": {"class": "exact"}, "observables": obs, "fixtures": fixtures(frozen), "strict_diagnostics": DIAG,
            "pending_rules": [
                {"name": "history-records", "rule": "iter.HSAC0/1/2, iter.SACC0/1/2, iter.HSDIFC, iter.TMDIFC have no calibrated rule and "
                 "stay EXACT; convergence_delta uses HSAC1/2 and SACC1/2 as the pinned operands of each path"},
                {"name": "sweep-records", "rule": "sweep.AC2 / sweep.COMPDA and AC1 have no calibration (only iteration AC2 did): EXACT"},
                {"name": "convergence-record", "rule": "iter.conv / iter.log (numerator, denominator, pre-rounded metric, threshold) are EXACT: "
                 "a predicate flip fails and needs a review of forced-equal-iteration trajectories and independently stopped outputs"}],
            "prod_requirements": PROD_REQ,
            "notes": ["unlisted fields (indices, options, visitation, counts, axes, history records) are EXACT",
                      "calm_frac = 0.01 is explicit: for a spectrum the energetic-bin cutoff uses the POINT peak, the calm-bin error the FIELD "
                      "peak; the hole (spurious action at a zero-energy point inside the field-wide allowance) is closed by the exact "
                      "zero-point rule and, at a weak wet point, by the retained absolute energy test m0_calm_abs_frac",
                      "ref64 (REAL*8) changes visitation or stopping on some decks and calibrates nothing",
                      "the twins perturb compiler ordering and FMA contraction only; they do not characterise CUDA reciprocal preparation "
                      "or a native libm: these numbers are pinned before any such result is inspected"],
            "derivation": {"review": REVIEW, "calibration_evidence": "tests/tolerances/calibration_evidence.m0-oracle.json (table " + key + ")",
                           "rule_of_retained_numbers": old["derivation"]["rule"],
                           "held_out_exceeds_m0_oracle_proposal": {"AC2": old["derivation"]["held_out_exceeds_proposal"],
                                                                    "COMPDA": old["derivation"]["held_out_exceeds_proposal_COMPDA"]},
                           "replay": "tests/tolerances/replay_report.json (every calibration and held-out pair under this judge)"}}


def fixtures(frozen):
    out = {}
    for c, f in frozen["fixtures"].items():
        out[c] = {"role": f["role"], "effective_options": f["effective_options"], "Hsig_ref_max": f["Hsig_ref_max"], "Hmin_m": f["Hmin_m"],
                  "Hmin_m_rule": "sqrt(0.001) * max(valid Hsig_ref) over every delivered Hsig field of the pinned serial reference",
                  "all_calm": f["Hsig_ref_max"] is not None and f["Hsig_ref_max"] == 0.0}
    return out


def outputs_table(ev, frozen):
    old = ev["tables"]["outputs"]
    E = lambda q: envelope(ev, "outputs", "\\." + q + "$")
    Q = lambda i, n: {"id": i, "name": n}
    mask = lambda q: {"mask_sub": [r"[.]" + q + "$", ".Hsig"], "mask_min_fixture": "Hmin_m",
                      "mask_rule": "reference only: Hsig_ref > 0 and Hsig_ref >= Hmin_m = sqrt(0.001) * max(valid Hsig_ref), frozen per fixture"}
    spec = envelope(ev, "outputs", "AC2")
    T, B, M, V = "table-head", "table-nohead", "mat5-f4", "vtk-float32"
    obs = [spectrum_row(spec, r"^hot\.AC2$", 0.01,
                        f"point_energy_l1_rel_max = 0.01 [I] ({REVIEW} state revision 2): the delivered hot.AC2 ceilings hold only in "
                        "conjunction with this shape test."),
           {"match": r"^hot\.dir$", "class": "absolute", "abs": 4 * ULP32_360, "ordered": True, "half_spacing_cap": True, "formats": ["hot-unformatted"],
            "qualification": "engineering-ceiling",
            "note": "ordered, potentially signed spectral axis [deg]: abs = 4 ulp32(360 deg) = 0.0001220703125, below half the smallest bin "
                    "spacing; identical count, order and convention, every coordinate checked (replaces rel = 1e-6 / zero calm)"},
           {"match": r"\.Hsig$", "class": "real", "quantity": Q(10, "Hsig"), "unit": "m", "formats": [T, B, M, V], "calm_frac": 0.01,
            "rel": E("Hsig")["rel"], "abs_calm_frac": E("Hsig")["abs_calm_frac"], "abs_error_max": 0.01, "min": 0, "max": 100, "abs_zero_peak": 0,
            "qualification": "engineering-ceiling",
            "requires": ["SWOEXA tail-corrected 4 sqrt(m0) on interpolated action; a JHS savepoint cannot qualify HS"],
            "note": "retained rel / abs_calm_frac; added min = 0 and abs_error_max = 0.01 m [I]; max = 100 m is a sanity ceiling [I]"}]
    for name, ivt, cap in (("Tm01", 11, 0.05), ("Tm02", 32, 0.01)):
        obs.append({"match": rf"\.{name}$", "class": "real", "quantity": Q(ivt, name), "unit": "sec", "formats": [T, B, M, V], "calm_frac": 0.01,
                    "rel": E(name)["rel"], "abs_calm_frac": 0, "abs_calm_ulp32": 2, "abs_error_max": cap, "min": 0, "max": 1000, "abs_zero_peak": 0,
                    "qualification": "engineering-ceiling",
                    "requires": ["window, tails, current frame and the denominator exception of the period are checked by ROI fixtures"],
                    "note": f"retained rel; added min = 0, abs_error_max = {cap} s [I]; the unproven zero calm allowance is replaced by a "
                            "same-input FP32 conversion budget of 2 ulp32 (formatted output is judged as printed); "
                            "max = 1000 s is a sanity ceiling [I]"})
    obs += [
        {"match": r"\.Dir$", "class": "circular", "quantity": Q(13, "Dir"), "unit": "degr", "formats": [T, B, M], "period": 360.0,
         "abs": E("Dir")["abs"], "range": [0, 360], **mask("Dir"), "resultant_sub": [r"[.]Dir$", ".Dspr"], "resultant_min": 0.5,
         "resultant_scaled": True,
         "qualification": "engineering-ceiling",
         "requires": ["the co-located Hsig (energy mask) and Dspr (resultant witness) of the same file are delivered by both paths, are "
                      "integrated over the same window as the direction (QUANTITY commands of the bound deck) and are judged by their "
                      "own rows, also under --only", "the frozen Hmin_m is the one of THIS reference (registered Hsig_ref_max == max valid "
                      "Hsig of the reference)"],
         "note": "retained abs = 0.02 deg; reference-only energy mask, raw range of every valid angle, positive compared count; the "
                 "tolerance applies only where the co-located reference Dspr witnesses a normalised resultant FF = 1 - (Dspr pi/180)^2 / 2 "
                 ">= resultant_min = 0.5 [I] (error amplification of the angle <= 1 / FF = 2); outside the mask or without a valid "
                 "witness the direction must be identical (unwitnessed-direction). Vanishing resultant (rule dir-vanishing-resultant, "
                 "lane m1b-swgcmp-followup): DIR = atan2(EEY, EEX) of the first moments (swanout1.ftn:3865-3915) and FF = "
                 "MIN(1, |(EEX, EEY)| / ETOT) (swanout1.ftn:3961-3963), so a resultant error e moves the angle by <= e / FF rad; "
                 "where the witnessed FF < resultant_min the limit is abs x resultant_min / FF_ref (the SAME component error as at "
                 "FF = resultant_min, infinite at FF_ref = 0 where the direction is undefined); counted as `vanishing`"},
        {"match": r"\.PkDir$", "class": "peak_dir", "quantity": Q(14, "PkDir"), "unit": "degr", "formats": [M], "period": 360.0,
         "abs": E("PkDir")["abs"], "index": "IDIRM", "index_exact": True, "axis": "hot.dir", "range": [0, 360], **mask("PkDir"),
         "qualification": "engineering-ceiling",
         "requires": ["co-located witness of BOTH paths: block output on the frame COMPGRID with the hotfile of the same run (IDIRM, top-two "
                      "energies from each path's own hot.AC2; swanout1.ftn 3828-3857, first strict maximum)",
                      "without the witness the values must be identical (peak-witness-missing)"],
         "note": "the delivered direction of each path must be the bin its own spectrum elects (a stale index fails: "
                 "peak-witness-inconsistent) and both paths must elect the same bin (peak-index); abs = 0.0001 deg retained for the "
                 "conversion of the SAME bin; a round-off tie of the top two (margin <= 4 (n + 2) 2^-24) admits either bin"},
        {"match": r"\.Dspr$", "class": "bounded", "quantity": Q(16, "Dspr"), "unit": "degr", "formats": [T, M, V], "rel": E("Dspr")["rel"],
         "abs_floor": DSPR_FLOOR, "abs_error_max": 0.1, "min": 0, "max": DSPR_MAX, **mask("Dspr"), "qualification": "engineering-ceiling",
         "note": "|d| <= min(0.1 deg, max(abs_floor_deg, 0.005 Dspr_ref)) on every valid value incl. zero spread; abs_floor_deg = "
                 "(180/pi) sqrt(2 * 2^-23) = one FP32 step of the normalised resultant near unity (replaces abs_calm_frac = 0, which the "
                 "nest exceeded: 0.027976 -> 0.039565 deg); range [0, sqrt(2) 180/pi] with FP32 endpoint rounding; a printed value "
                 "is out of range only if no raw value behind its printed digits is in range (SWAN prints sqrt(2) 180/pi = "
                 "81.0284685 as 81.0285 at zero-energy cells, E23 (c)). Energy mask (lane m1b-swgcmp-followup): the SAME "
                 "reference-only Hsig mask as Dir (Dspr = sqrt(2 - 2 FF) 180/pi, swanout1.ftn:3961-3963, has no meaning where "
                 "ETOT vanishes); masked cells are counted (energy_mask), not compared; an all-calm fixture needs an identical mask"},
        {"match": r"\.RTpeak$", "class": "peak_bin", "quantity": Q(12, "RTpeak"), "unit": "sec", "formats": [T, B, M], "index": "ISIGM",
         "index_exact": True, "value_ulp32": 2, "axis": "hot.freq", "min": 0, "max": 1000, "qualification": "engineering-ceiling",
         "requires": ["co-located witness of BOTH paths (ISIGM, top-two energies from each path's own hot.AC2; strict >, first winner, "
                      "OVEXCV for no peak: swanout1.ftn 3752-3769)", "without the witness the values must be identical (peak-witness-missing)"],
         "note": "the period is 2 pi / sigma of the bin each path's own spectrum elects, within 2 ulp32; a stale index, a one-bin shift or "
                 "a finite value where the witness has no peak fails; exact validity (OVEXCV positions)"},
        {"match": r"\.TPsmoo$", "class": "peak_fit", "quantity": Q(53, "TPsmoo"), "unit": "sec", "formats": [T, B, M], "rel": E("TPsmoo")["rel"],
         "value_ulp32": 2, "axis": "hot.freq", "min": 0, "max": 1000, "qualification": "engineering-ceiling",
         "requires": ["co-located witness of BOTH paths: ISIGM, branch and the three bin energies from each path's own hot.AC2 "
                      "(swanout1.ftn 3770-3824)", "without the witness the values must be identical (peak-witness-missing)"],
         "note": "rel = 5e-6 retained as a PROVISIONAL ceiling for resolved peaks; the type-53 branch of each path is evaluated from its own "
                 "witness: three-bin fit on interior peaks (delivered value inside the round-off box of the fit), bin period for ISIGM = 1 "
                 "or a non-concave fit (2 ulp32), OVEXCV for ISIGM = MSC / no peak (a finite TPS there fails); both paths the same bin "
                 "and branch"}]
    # ROI rows (lane m1b-swgcmp-followup): the numbers are the ones derived by the pre-registered rule of lane m1b-roi-ratify
    # (tests/tolerances/fresh_twins/preregistration.json roi_rows.derivation) from the roi_calibration decks only; the fresh gate
    # re-derives them and fails when they are not reproduced (committed_rows_reproduced).  Binary block output qualified the row;
    # formatted values (table, VTK) follow the policy of every formatted output row: judged as printed, the raw-value claim must
    # be provable from the printed digits, else needs-binary-evidence (never admitted for prod).
    roi_ev = "tests/tolerances/fresh_twins/roi_qualification_evidence.json (proposed_rows, strata, holdout_test, mutants)"
    rule = lambda r, f, c, pairs: (f"prereg rule (m1b-roi-ratify, amendment_swgcmp_followup): rel = up125(4 x {r}), abs_floor = max(up125(4 x calm "
                                   f"envelope), 4 ulp32(peak)) = {f:.9g}, abs_error_max = up125(4 x {c}); calibration pairs {pairs}; "
                                   "holdouts m1b_roi_surfspot_a/b x o0/fma judged by this row (binary qualified; formatted values as printed, "
                                   "raw claim proven from the printed digits or needs-binary-evidence)")
    obs += [
        {"match": r"\.Qb$", "class": "bounded", "quantity": Q(8, "Qb"), "unit": "", "formats": [M, T, B, V],
         "rel": 5e-05, "abs_floor": 4.76837158e-07, "abs_error_max": 1e-05, "min": 0, "max": 1, "qualification": "calibrated",
         "requires": ["oracle quirk Q1: QB is undefined with ISURF = 0 and is never compared there (L0148 dual control)",
                      "the unit is blank: OVUNIT(8) = ' ' (swanmain.ftn:2001) printed as `[ ]` (swanout2.ftn:1462-1470)"],
         "evidence": roi_ev,
         "note": rule("1.09e-05", 4.76837158e-07, "1.37e-06", "m1b_surf, m1b_nl_triad, m1b_nl_triad_lta x o0/fma")
                 + "; QB in [0, 1] (fraction of breaking waves); mutants qb_displaced / qb_wrong_value killed"},
        {"match": r"\.Ssurf$", "class": "bounded", "quantity": Q(55, "Ssurf"), "unit": "m2/s", "formats": [M, T, B, V],
         "rel": 2e-05, "abs_floor": 3.7252903e-09, "abs_error_max": 5e-08, "min": -1e4, "max": 1e4, "qualification": "calibrated",
         "requires": ["m2/s (INRHOG = 0); a rho g-scaled W/m2 field is another unit and fails the binding (unit-mismatch)",
                      "SIGNED: never clamped, never masked"],
         "evidence": roi_ev,
         "note": rule("2.7e-06", 3.7252903e-09, "5.59e-09", "m1b_surf x o0/fma")
                 + "; SIGNED (lane m1b-swgcmp-followup): DISSURF = DSXSRF accumulates ADISSIP(2) = sum SDSDD (DISC0 + DISC1 ACT1) "
                   "(swancom5.ftn:5070-5072, 5118, no ABS) with DISSC0 = -SURFA0 AC2_old and DISSC1 = +SURFA1 (swancom2.ftn:2192-2193); "
                   "for ISURF = 1 SURFA0 = SbrD and SURFA1 = WS + SbrD, so a bin contributes SDSDD (WS N_new + SbrD (N_new - N_old)), "
                   "negative where the action drops within the iteration (pinned serial: -1.42e-4 m2/s on surfspot_a, E23 (a)); "
                   "|Ssurf| <= 1e4 m2/s is a sanity ceiling [I] (order estimate: Hs <= 100 m -> E <= 625 m2, alpha sigma_mean <= 4 pi s-1 -> "
                   "|WS E| ~ 8e3); mutants ssurf_divided_by_rhog / ssurf_times_rhog / ssurf_sign_flipped / ssurf_clamped_at_zero killed"},
        {"match": r"\.Ubot$", "class": "bounded", "quantity": Q(6, "Ubot"), "unit": "m/s", "formats": [M, T, B, V],
         "rel": 5e-06, "abs_floor": 1.90734863e-06, "abs_error_max": 2e-06, "min": 0, "qualification": "calibrated",
         "requires": ["UBOT = sqrt(2) x interpolated JUBOT (URMS = JUBOT); the JUBOT state row does not certify this output"],
         "evidence": roi_ev,
         "note": rule("5.58e-07", 1.90734863e-06, "4.77e-07", "m1b_surf, m1b_sbot x o0/fma") + "; mutant ubot_urms killed"}]
    for name, ivt, unit, lim in (("Depth", 4, "m", 12000), ("Botlev", 52, "m", 12000)):
        o = E(name)
        obs.append({"match": rf"\.{name}$", "class": "real", "quantity": Q(ivt, name), "unit": unit, "formats": [T, B, M, V], "calm_frac": o["calm_frac"],
                    "rel": o["rel"], "abs_calm_frac": o["abs_calm_frac"], "abs_zero_peak": 0, "min": -lim, "max": lim, "qualification": "calibrated",
                    "note": f"retained; +-{lim} m is a sanity ceiling [I]"})
    for name, ivt, unit, lim in (("Windv_x", 26, "m/s", 150), ("Windv_y", 26, "m/s", 150), ("X-WForce", 20, "N/m2", 1e6), ("Y-WForce", 20, "N/m2", 1e6)):
        o = E(name.replace("-", "\\-"))
        obs.append({"match": rf"\.{name}$", "class": "real", "quantity": Q(ivt, name.split("_")[0].split("-")[-1]), "unit": unit,
                    "formats": [T, M], "calm_frac": o["calm_frac"], "rel": o["rel"], "abs_calm_frac": o["abs_calm_frac"], "abs_zero_peak": 0,
                    "min": -lim, "max": lim, "qualification": "calibrated", "note": f"retained; +-{lim:g} {unit} is a sanity ceiling [I]"})
    for name, ivt, unit in (("Dist", 3, "m"), ("Xp", 1, None), ("Yp", 2, None), ("X-Transp", 19, "m3/s"), ("Y-Transp", 19, "m3/s")):
        obs.append(dict({"match": rf"\.{name}$", "class": "exact", "quantity": Q(ivt, name.split("-")[-1])}, **({"unit": unit} if unit else {}),
                        qualification="calibrated",
                        note="zero twin envelope on every deck: exact (was rel = 0, abs_calm_frac = 0)" + ("" if unit else
                             "; no unit binding: m on a cartesian deck, degr on a COORDINATES SPHERICAL deck (swanpre1.ftn:830, 836; "
                             "lane m1b-swgcmp-followup), the typing of reference and candidate must agree (typing)")))
    return {"schema": "swg-tolerance-2", "status": STATUS, "level": "outputs", "comparator": "swgcmp-2.0",
            "scope": "delivered outputs of a converged free run (tables, block output .mat / VTK, spectral files, nest boundary files, hotfile); "
                     "every rule is bound to quantity id, unit and format; a field without a row is EXACT",
            "default": {"class": "exact"}, "observables": obs, "fixtures": fixtures(frozen), "strict_diagnostics": DIAG,
            "roi_manifest": {"required": [{"id": 10, "name": "Hsig", "keyword": "HS"}, {"id": 11, "name": "Tm01", "keyword": "TM01"},
                                          {"id": 12, "name": "RTpeak", "keyword": "RTP"}, {"id": 53, "name": "TPsmoo", "keyword": "TPS"},
                                          {"id": 13, "name": "Dir", "keyword": "DIR"}, {"id": 16, "name": "Dspr", "keyword": "DSPR"},
                                          {"id": 8, "name": "Qb", "keyword": "QB"}, {"id": 55, "name": "Ssurf", "keyword": "DISSURF"},
                                          {"id": 6, "name": "Ubot", "keyword": "UBOT"}],
                             "note": "the nine inversion observables of ADR-0005 section 2.4; swgcmp --roi fails when one is missing. "
                                     "Compare binary ROI at identical input first, then end-to-end cold and seeded runs."},
            "pending_rules": [
                {"name": "dir-unwitnessed", "rule": "where no co-located reference Dspr is delivered with the direction (or the witness is "
                 "invalid) the mean direction must be identical; a vanishing witnessed resultant is judged with abs x resultant_min / FF_ref "
                 "(resultant_scaled); a first-moment component test (sum E cos, sum E sin over m0) is not registered"},
                {"name": "dir-window", "rule": "a DIR / PkDir field is judged with tolerance only when the bound deck proves that it, its "
                 "Hsig mask and its Dspr witness are integrated over the same window (QUANTITY ... FMIN / FMAX / POWER ...); otherwise "
                 "the comparison fails closed (mask-window-mismatch / mask-window-unverified)"},
                {"name": "peak-witness-outside-compgrid", "rule": "RTpeak / TPsmoo / PkDir on tables, at off-grid points or on any frame "
                 "other than COMPGRID have no co-located spectrum of either path: they are compared exactly until SWAN-side witnesses "
                 "(ISIGM / IDIRM, top-two energies, branch, three bin energies at the output point) are captured by the oracle and the port"},
                {"name": "formatted-output-precision", "rule": "formatted values are judged as printed (no allowance for the printed digit); "
                 "the candidate must print with the formats of the reference writer; a limit finer than the print precision needs "
                 "binary evidence (needs-binary-evidence)"},
                {"name": "spectral-file-quantities", "rule": "SPECOUT / NESTOUT quantities (VaDens, CDIR / NDIR, DSPRDEGR, EnDens, factor) are "
                 "typed fields and EXACT: the m0-oracle `.numbers` envelope mixed units and calibrates none of them"},
                {"name": "headerless-and-vtk-structure", "rule": "headerless table columns are typed by the TABLE request of the deck; an "
                 "unresolved column, VTK structure, coordinates, FSpr, Vel, Wlen and every quantity without a row are EXACT"},
                {"name": "near-tie-peaks", "rule": "RTpeak / TPsmoo / PkDir at flat or near-tied peaks are unqualified: a different winner fails "
                 "unless the top two energies of the path's own witness tie within summation round-off"}],
            "prod_requirements": PROD_REQ,
            "notes": ["formatted output: printed values are judged as delivered; the print quantum is read from the REFERENCE writer only and "
                      "is reported (text_quantum), never added to a limit; a candidate printing with another format fails (print-format); "
                      "physical ranges are checked on the raw candidate values",
                      "case, deck and effective options are bound to both runs (run.json + registered deck hash, or the option record of "
                      "the savepoints); the caller's --case is a label and decides nothing; incomplete options fail",
                      "exception values: finite OVEXCV positions of a typed field must be identical in reference and candidate (exact "
                      "validity); block output marks them with the registered NaN fill",
                      "min / max are independent physical bounds on every VALID candidate value (never on fills or exception values)",
                      "the m0-oracle rows `.c1 .. .c7`, `.numbers`, `.x`, `.y`, `.freq` are removed: positional and mixed-unit matches bind no quantity"],
            "derivation": {"review": REVIEW, "calibration_evidence": "tests/tolerances/calibration_evidence.m0-oracle.json (table outputs)",
                           "rule_of_retained_numbers": old["derivation"]["rule"],
                           "held_out_exceeds_m0_oracle_proposal": old["derivation"]["held_out_exceeds_proposal"],
                           "replay": "tests/tolerances/replay_report.json (every calibration and held-out pair under this judge)"}}


def build():
    ev = load_strict(os.path.join(TDIR, "calibration_evidence.m0-oracle.json"))
    frozen = load_strict(os.path.join(TDIR, "fixtures.frozen.json"))
    return {"outputs.proposed.json": outputs_table(ev, frozen),
            "state.freerun.proposed.json": state_table(ev, "state.freerun", "freerun", frozen),
            "state.lockstep.proposed.json": state_table(ev, "state.lockstep", "lockstep", frozen)}


def manifest(tables):
    """What a ledger DECISION pins (review: table hashes, effective options / field manifest, physical budgets,
    comparator version): tests/tolerances/ratification_manifest.json."""
    import hashlib
    from .api import comparator_identity
    sha = lambda b: hashlib.sha256(b).hexdigest()
    frozen = load_strict(os.path.join(TDIR, "fixtures.frozen.json"))
    budgets = []
    for fn, doc in tables.items():
        for o in doc["observables"]:
            budgets.append(dict({"table": fn, "match": o["match"], "class": o["class"], "qualification": o.get("qualification", "calibrated")},
                                **{k: v for k, v in o.items() if isinstance(v, (int, float, bool)) or k in ("unit", "range", "formats")},
                                **({"quantity": o["quantity"]["id"]} if "quantity" in o else {})))
    return {"what": "pin of the PROPOSED F1 tolerance set of lane m1b-tolerances for a manager ledger DECISION; nothing here is approved",
            "status": STATUS, "review": REVIEW,
            "tables": {fn: {"sha256": sha((json.dumps(doc, indent=1) + "\n").encode()), "status": doc["status"], "level": doc["level"],
                            "rows": len(doc["observables"])} for fn, doc in tables.items()},
            "comparator": comparator_identity(),
            "inputs": {fn: sha(open(os.path.join(TDIR, fn), "rb").read()) for fn in ("fixtures.frozen.json", "calibration_evidence.m0-oracle.json")},
            "fixtures": {c: {k: f[k] for k in ("role", "effective_options", "Hsig_ref_max", "Hmin_m", "oracle_exe_sha256", "deck_sha256",
                                               "n_fields", "n_typed_fields", "field_manifest_sha256")} for c, f in frozen["fixtures"].items()},
            "strict_diagnostics": DIAG, "physical_budgets": budgets,
            "evidence": {"selftest": "python -m swgcmp selftest (named mutants of the review)", "replay": "tests/tolerances/replay_report.json",
                         "gate": "scripts/gate_m1b_tolerances.sh -> $SWG_DATA/m1b-tolerances/gate.json",
                         "fresh_twins": "scripts/gate_f1_fresh_twins.sh -> tests/tolerances/fresh_twins/*.json (nine fresh m1b decks, ROI "
                                        "qualification, JDHS low-energy trace)",
                         "ratification": "docs/measurements/F1_RATIFICATION.md"},
            "not_covered": ["CUDA reciprocal preparation and a native libm (the twins perturb ordering and FMA contraction only)",
                            "per-sweep lockstep comparisons at iterations 1 and >= 2 (sweep records are EXACT)",
                            "near-tie peaks; QB / DISSURF / UBOT at off-grid table points (formatted: exact) and on curvilinear / "
                            "unstructured grids (no fresh deck)"]}


def main(argv=None):
    ap = argparse.ArgumentParser(prog="swgcmp.mktables")
    ap.add_argument("--out", default=TDIR)
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    from .schema import validate
    rc = 0
    tables = build()
    for doc in tables.values():
        validate(doc)
    for fn, doc in list(tables.items()) + [("ratification_manifest.json", manifest(tables))]:
        text = json.dumps(doc, indent=1) + "\n"
        p = os.path.join(a.out, fn)
        if a.check:
            same = os.path.exists(p) and open(p).read() == text
            print(f"[mktables] {fn}: {'identical' if same else 'DIFFERS'}")
            rc |= 0 if same else 1
        else:
            with open(p, "w") as f:
                f.write(text)
            print(f"[mktables] wrote {p}" + (f": {len(doc['observables'])} rows" if "observables" in doc else ""))
    return rc


if __name__ == "__main__":
    sys.exit(main())
