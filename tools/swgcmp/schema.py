"""swgcmp tolerance schema `swg-tolerance-2`: every key of a tolerance table is known, typed and required or
explicitly optional.  A table that does not validate is not used: the comparison FAILS (fail closed).

Why (critic review L0070): schema 1 ignored any key it did not know, so a proposed rule that the comparator did not
implement (`abs_error_max`, `point_energy_l1_rel_max`, a misspelt `rel`) changed nothing and nobody noticed; and a
key that an entry did not set was silently 0.  Here an unknown key, a missing required key, a wrong type, a negative
or non-finite number, an unknown class or the class `skip` raise ToleranceError.

Classes (the judged metric of each is defined in core.py):
  exact              bitwise equality of the defined words (indices, masks, counts, text; also every unlisted field)
  real               |d| <= rel*|ref| on energetic values (|ref| >= calm_frac * peak), |d| <= abs_calm_frac * peak on
                     calm values [or max(that, abs_calm_ulp32 ulp32(ref))]; rows flagged calm_monotone: true (L0174 item 1,
                     scoped by L0181 to JHS lockstep + JUBOT free run) use max(abs_calm_frac * peak, rel*|ref|) on calm
                     values; every valid value |d| <= abs_error_max
  bounded            |d| <= min(abs_error_max, max(abs_floor, rel*|ref|)) on every valid value (also ref = 0); with an
                     energy mask (mask_sub, as for a direction) only on the valid values inside the reference-only mask
                     (positive compared count unless the fixture is all-calm), physical bounds on every valid value
  absolute           |d| <= abs on every value; ordered / half_spacing_cap: an axis (same order, abs < min spacing / 2)
  circular           circular |d| <= abs over the reference-only energy mask AND only where the co-located reference
                     Dspr (resultant_sub) witnesses a normalised resultant >= resultant_min; every other point must be
                     identical; valid angles inside `range` (raw values, before any allowance).  resultant_scaled: below
                     resultant_min the witnessed resultant FF_ref > 0 scales the limit to abs * resultant_min / FF_ref
                     (the tangential error FF_ref |d| of the normalised first moment stays <= resultant_min * abs)
  peak_dir           the directional bin (IDIRM) of each path is taken from its OWN co-located spectrum (witness),
                     the delivered value must be that bin, both paths the same bin; no witness = identical values
  peak_bin           the same for the frequency bin (ISIGM); delivered value within value_ulp32 of the bin period
  peak_fit           TPS: branch (bin period / three-bin fit / exception value), bin and three-bin energies of each
                     path from its own witness (swanout1.ftn type 53); |d| <= rel*|ref| on fitted peaks
  spectrum           per-bin rel / calm, m0, action, mean direction AND the shape budget point_energy_l1_rel_max;
                     zero-input points and all-zero fields exactly zero, no negative action where the reference has none
  convergence_delta  JDHS / JDTM: stored update == serial-order evaluation on the path's own history (bitwise on the
                     pinned FP32 operands), same dry / sentinel rule, |d| <= b(prev) + b(curr) + roundoff with
                     b(x) = min(abs_cap_hist, rel_hist*|x_ref|) [, max(that, abs_floor_pnums2_frac * PNUMS(2))]
exact_formats (any class): a field delivered in one of these formats is compared EXACTLY under the row (its physical
bounds still hold); they must be disjoint from `formats`.
"""
import math
import re

SCHEMA = "swg-tolerance-2"
COMPARATOR = "swgcmp-2.0"

NUM = "num"          # finite real >= 0
ANY = "any"          # finite real
COMMON = {"match": str, "class": str, "quantity": dict, "unit": str, "formats": list, "qualification": str, "min": ANY,
          "max": ANY, "note": str, "requires": list, "evidence": str, "exact_formats": list}
_MASK_OPT = {"mask_sub": list, "mask_min": ANY, "mask_min_fixture": str, "mask_rule": str}
_CIRC_OPT = dict(_MASK_OPT, range=list, resultant_sub=list, resultant_min=NUM, resultant_scaled=bool)
CLASSES = {
    "exact": ({}, {}),
    "real": ({"rel": NUM, "calm_frac": NUM, "abs_calm_frac": NUM}, {"abs_zero_peak": NUM, "abs_error_max": NUM, "abs_calm_ulp32": NUM,
                                                                     "prod_exclusion": str, "calm_monotone": bool}),
    "bounded": ({"rel": NUM, "abs_floor": NUM, "abs_error_max": NUM}, dict(_MASK_OPT)),
    "absolute": ({"abs": NUM}, {"ordered": bool, "half_spacing_cap": bool}),
    "circular": ({"period": NUM, "abs": NUM}, _CIRC_OPT),
    "peak_dir": ({"period": NUM, "abs": NUM, "index": str, "index_exact": bool, "axis": str}, _CIRC_OPT),
    "peak_bin": ({"index": str, "index_exact": bool, "value_ulp32": NUM, "axis": str}, {}),
    "peak_fit": ({"rel": NUM, "value_ulp32": NUM, "axis": str}, {}),
    "spectrum": ({"rel": NUM, "calm_frac": NUM, "abs_calm_frac": NUM, "m0_mask_frac": NUM, "m0_rel": NUM, "m0_calm_abs_frac": NUM,
                  "action_rel": NUM, "dir_deg": NUM, "point_energy_l1_rel_max": NUM}, {"abs_zero_peak": NUM, "rank": NUM}),
    "convergence_delta": ({"kind": str, "rel_hist": NUM, "abs_cap_hist": NUM, "roundoff_ulp32": NUM}, {"abs_floor_pnums2_frac": NUM}),
}
QUALIFICATIONS = ("calibrated", "engineering-ceiling", "pending")
TOP_REQUIRED = ("schema", "status", "observables")
TOP_OPTIONAL = ("scope", "level", "comparator", "derivation", "default", "fixtures", "strict_diagnostics", "roi_manifest",
                "pending_rules", "prod_requirements", "notes")
FIXTURE_KEYS = ("role", "effective_options", "Hmin_m", "Hmin_m_rule", "Hsig_ref_max", "all_calm", "note")
DIAG_KEYS = ("name", "cases", "effective_options", "strict", "prod", "note")


class ToleranceError(ValueError):
    """The tolerance table is not a valid swg-tolerance-2 document (the comparison fails closed)."""


def _isnum(v, nonneg):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and (v >= 0 or not nonneg)


def _check(v, typ, where):
    if typ in (NUM, ANY):
        if not _isnum(v, typ == NUM):
            raise ToleranceError(f"{where}: must be a finite {'non-negative ' if typ == NUM else ''}number, got {v!r}")
    elif not isinstance(v, typ) or (typ is not bool and isinstance(v, bool)):
        raise ToleranceError(f"{where}: must be {typ.__name__}, got {type(v).__name__}")


def validate_row(e, where):
    if not isinstance(e, dict):
        raise ToleranceError(f"{where}: an observable must be an object")
    for k in ("match", "class"):
        if k not in e:
            raise ToleranceError(f"{where}: missing required key '{k}'")
    cls = e["class"]
    if cls == "skip":
        raise ToleranceError(f"{where}: class 'skip' is not allowed (skip-not-allowed): there is no way to skip a field")
    if cls not in CLASSES:
        raise ToleranceError(f"{where}: unknown tolerance class {cls!r}")
    req, opt = CLASSES[cls]
    for k, v in e.items():
        typ = COMMON.get(k) or req.get(k) or opt.get(k)
        if typ is None:
            raise ToleranceError(f"{where}: unknown key '{k}' for class '{cls}' (unknown metric keys are rejected, never ignored)")
        _check(v, typ, f"{where}.{k}")
    for k in req:
        if k not in e:
            raise ToleranceError(f"{where}: class '{cls}' requires key '{k}' (an unset key is not 0 and not unchecked)")
    try:
        re.compile(e["match"])
    except re.error as x:
        raise ToleranceError(f"{where}.match: bad regular expression ({x})")
    if "qualification" in e and e["qualification"] not in QUALIFICATIONS:
        raise ToleranceError(f"{where}.qualification: must be one of {QUALIFICATIONS}")
    if e.get("qualification") == "pending" and cls != "exact":
        raise ToleranceError(f"{where}: a row with qualification 'pending' must be class 'exact'")
    if "abs_zero_peak" in e and e["abs_zero_peak"] != 0:
        raise ToleranceError(f"{where}.abs_zero_peak: an all-zero reference field is compared exactly; only 0 is admitted")
    if "quantity" in e:
        q = e["quantity"]
        if set(q) - {"id", "name", "keyword"} or not isinstance(q.get("id"), int) or isinstance(q.get("id"), bool):
            raise ToleranceError(f"{where}.quantity: {{id: int, name: str[, keyword: str]}}")
    if "prod_exclusion" in e:                      # L0174 item 2: the only admitted exclusion, bound to its guard and its field
        if e["prod_exclusion"] != "alias1_guard" or not e["match"].startswith(r"^iter\.COMPDA\.ALIAS1"):
            raise ToleranceError(f"{where}.prod_exclusion: only 'alias1_guard' on an iter.COMPDA.ALIAS1 row is admitted")
    if "calm_monotone" in e and (e["calm_monotone"] is not True or e.get("class") != "real" or "abs_calm_ulp32" in e):
        raise ToleranceError(f"{where}.calm_monotone: only `true` on a real row without abs_calm_ulp32 is admitted")
    if "min" in e and "max" in e and e["min"] > e["max"]:
        raise ToleranceError(f"{where}: min > max")
    if "mask_sub" in e:
        ms = e["mask_sub"]
        if len(ms) != 2 or not all(isinstance(x, str) for x in ms):
            raise ToleranceError(f"{where}.mask_sub: [pattern, replacement]")
        if ("mask_min" in e) == ("mask_min_fixture" in e):
            raise ToleranceError(f"{where}: an energy mask needs exactly one of mask_min / mask_min_fixture")
    elif "mask_min" in e or "mask_min_fixture" in e or "mask_rule" in e:
        raise ToleranceError(f"{where}: mask_min / mask_rule without mask_sub")
    if "exact_formats" in e:
        if not all(isinstance(x, str) for x in e["exact_formats"]):
            raise ToleranceError(f"{where}.exact_formats: list of strings")
        if set(e["exact_formats"]) & set(e.get("formats", [])):
            raise ToleranceError(f"{where}: exact_formats and formats must be disjoint (a format is judged one way)")
    if cls in ("circular", "peak_dir"):
        if e["period"] <= 0:
            raise ToleranceError(f"{where}.period: must be > 0")
        if e.get("resultant_scaled") and "resultant_sub" not in e:
            raise ToleranceError(f"{where}: resultant_scaled needs the resultant witness (resultant_sub, resultant_min)")
        if ("resultant_sub" in e) != ("resultant_min" in e):
            raise ToleranceError(f"{where}: a resultant witness needs both resultant_sub and resultant_min")
        if "resultant_sub" in e:
            rs = e["resultant_sub"]
            if len(rs) != 2 or not all(isinstance(x, str) for x in rs):
                raise ToleranceError(f"{where}.resultant_sub: [pattern, replacement]")
            if not 0 < e["resultant_min"] <= 1:
                raise ToleranceError(f"{where}.resultant_min: a normalised resultant length in (0, 1]")
        if "range" in e and (len(e["range"]) != 2 or not all(_isnum(x, False) for x in e["range"]) or e["range"][0] >= e["range"][1]):
            raise ToleranceError(f"{where}.range: [low, high]")
    if cls in ("peak_dir", "peak_bin") and e["index_exact"] is not True:
        raise ToleranceError(f"{where}.index_exact: must be true (the winning bin is an exact observable)")
    if cls == "convergence_delta" and e["kind"] not in ("H", "T"):
        raise ToleranceError(f"{where}.kind: 'H' (JDHS, metres) or 'T' (JDTM, seconds)")
    if "formats" in e and not all(isinstance(x, str) for x in e["formats"]):
        raise ToleranceError(f"{where}.formats: list of strings")
    if "requires" in e and not all(isinstance(x, str) for x in e["requires"]):
        raise ToleranceError(f"{where}.requires: list of strings")


def validate(doc):
    """Raise ToleranceError unless doc is a valid swg-tolerance-2 document."""
    if not isinstance(doc, dict):
        raise ToleranceError("the tolerance document must be an object")
    for k in TOP_REQUIRED:
        if k not in doc:
            raise ToleranceError(f"missing required top-level key '{k}'")
    for k in doc:
        if k not in TOP_REQUIRED and k not in TOP_OPTIONAL:
            raise ToleranceError(f"unknown top-level key '{k}'")
    if doc["schema"] != SCHEMA:
        raise ToleranceError(f"schema {doc['schema']!r} is not {SCHEMA!r} (older tables are not accepted)")
    if not isinstance(doc["status"], str) or not doc["status"]:
        raise ToleranceError("status must be a non-empty string")
    if doc.get("default", {"class": "exact"}) != {"class": "exact"}:
        raise ToleranceError("default must be {\"class\": \"exact\"}: an unlisted field is compared exactly")
    if not isinstance(doc["observables"], list):
        raise ToleranceError("observables must be a list")
    for i, e in enumerate(doc["observables"]):
        validate_row(e, f"observables[{i}]")
    fx = doc.get("fixtures", {})
    if not isinstance(fx, dict):
        raise ToleranceError("fixtures must be an object: case -> registration")
    for c, f in fx.items():
        if not isinstance(f, dict) or set(f) - set(FIXTURE_KEYS):
            raise ToleranceError(f"fixtures.{c}: unknown key(s) {sorted(set(f) - set(FIXTURE_KEYS)) if isinstance(f, dict) else f!r}")
        if "Hmin_m" in f and f["Hmin_m"] is not None and not _isnum(f["Hmin_m"], True):
            raise ToleranceError(f"fixtures.{c}.Hmin_m: a frozen non-negative number or null")
        if "all_calm" in f and not isinstance(f["all_calm"], bool):
            raise ToleranceError(f"fixtures.{c}.all_calm: bool")
    for i, d in enumerate(doc.get("strict_diagnostics", [])):
        if not isinstance(d, dict) or set(d) - set(DIAG_KEYS) or not isinstance(d.get("effective_options"), dict) \
                or not isinstance(d.get("cases"), list) or not d.get("name"):
            raise ToleranceError(f"strict_diagnostics[{i}]: {{name, cases: [...], effective_options: {{...}}[, strict, prod, note]}}")
    man = doc.get("roi_manifest")
    if man is not None:
        if not isinstance(man, dict) or set(man) - {"required", "note"} or not isinstance(man.get("required"), list):
            raise ToleranceError("roi_manifest: {required: [{id, name, keyword}], note}")
        for q in man["required"]:
            if not isinstance(q, dict) or not isinstance(q.get("id"), int) or set(q) - {"id", "name", "keyword"}:
                raise ToleranceError("roi_manifest.required: [{id: int, name: str, keyword: str}]")
    for k in ("pending_rules", "prod_requirements", "notes"):
        if k in doc and not isinstance(doc[k], list):
            raise ToleranceError(f"{k} must be a list")
    return doc
