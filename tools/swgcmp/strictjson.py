"""Strict JSON reading for every evidence / table / manifest / registry document of swgcmp (FINDINGS E21 (a), lane
m1b-swgcmp-followup).  Python's json module accepts, by default, documents that no evidence file may contain:

  * `NaN`, `Infinity`, `-Infinity` tokens (parse_constant)            -> rejected;
  * a number that overflows to +-inf in float64 (`1e309`)             -> rejected (parse_float);
  * a duplicate member name at any depth (the LAST value silently wins) -> rejected (object_pairs_hook).

A tolerance table with `"rel": 1e309` would otherwise become `inf` (the schema rejects that, but a fixture registry,
an exception mask registry, a run.json or a replay document is not schema checked), and `{"rel": 5e-6, "rel": 0.5}`
would silently judge with 0.5.  Every reader of tools/swgcmp and tests/tolerances uses `load_strict` / `loads_strict`.
Integers are kept exact (Python int); only float tokens are checked.
"""
import json
import math

__all__ = ["StrictJSONError", "loads_strict", "load_strict", "load_strict_bytes", "finite_json", "num"]


class StrictJSONError(ValueError):
    """A JSON document with a non-finite number, a NaN / Infinity token or a duplicate member name."""


def _parse_float(tok):
    v = float(tok)
    if not math.isfinite(v):
        raise StrictJSONError(f"non-finite number {tok!r} (overflows float64)")
    return v


def _parse_constant(tok):
    raise StrictJSONError(f"non-finite constant {tok!r} is not JSON evidence")


def _pairs(pairs):
    out = {}
    for k, v in pairs:
        if k in out:
            raise StrictJSONError(f"duplicate member name {k!r}")
        out[k] = v
    return out


def loads_strict(text):
    """One JSON document (str or bytes) with finite numbers only and unique member names at every depth."""
    if isinstance(text, (bytes, bytearray)):
        text = text.decode("utf-8")
    return json.loads(text, parse_float=_parse_float, parse_constant=_parse_constant, object_pairs_hook=_pairs)


def load_strict(path_or_file):
    """loads_strict of a file (a path or an open text file)."""
    if hasattr(path_or_file, "read"):
        return loads_strict(path_or_file.read())
    with open(path_or_file, "rb") as f:
        return loads_strict(f.read())


def load_strict_bytes(path):
    """(document, raw bytes): for readers that also hash the exact bytes they judged with."""
    with open(path, "rb") as f:
        raw = f.read()
    return loads_strict(raw), raw


NONFINITE = {"inf": float("inf"), "-inf": float("-inf"), "nan": float("nan")}


def finite_json(o):
    """A copy of o that a strict reader accepts: a non-finite float (a ratio over a zero budget, an unset maximum) is
    written as the string 'inf' / '-inf' / 'nan' (the convention of the fresh-twin reports), never as a bare token."""
    if isinstance(o, float):
        return o if math.isfinite(o) else ("nan" if o != o else ("inf" if o > 0 else "-inf"))
    if isinstance(o, dict):
        return {k: finite_json(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [finite_json(v) for v in o]
    return o


def num(x):
    """A number of an evidence document: the strings of finite_json read back as floats; anything else unchanged."""
    return NONFINITE[x] if isinstance(x, str) and x in NONFINITE else x
