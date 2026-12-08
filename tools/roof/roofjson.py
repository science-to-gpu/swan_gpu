"""tools/roof/roofjson.py — strict JSON for every evidence read and write of lane m0-roof (E23).

Reads reject NaN/Infinity literals, numbers that overflow to a non-finite float (e.g. 1e309) and duplicate object
keys (a duplicate can hide a value from a reviewer). Writes refuse non-finite floats (allow_nan=False).
Loaded by the sibling scripts through `load_sibling("roofjson")` (they run under `python -I`, which keeps the script
directory off sys.path).
"""
import json
import math


class StrictJSONError(ValueError):
    pass


def _pairs(pairs):
    d = {}
    for k, v in pairs:
        if k in d:
            raise StrictJSONError("duplicate JSON key %r" % k)
        d[k] = v
    return d


def _constant(name):
    raise StrictJSONError("non-finite JSON constant %s" % name)


def _float(text):
    v = float(text)
    if not math.isfinite(v):
        raise StrictJSONError("JSON number %s is not finite as a float" % text)
    return v


def loads(text):
    return json.loads(text, parse_float=_float, parse_constant=_constant, object_pairs_hook=_pairs)


def load(path):
    with open(path) as fh:
        return loads(fh.read())


def dumps(obj, **kw):
    kw.setdefault("allow_nan", False)
    if kw["allow_nan"]:
        raise StrictJSONError("allow_nan=True is not permitted")
    return json.dumps(obj, **kw)


def dump(obj, path, indent=1):
    text = json.dumps(obj, indent=indent, allow_nan=False)
    with open(path, "w") as fh:
        fh.write(text)
        fh.write("\n")


def selftest():
    """Returns a list of (label, ok) for the decoder's own fail-closed behaviour."""
    out = []
    for label, text in (("NaN literal", '{"a": NaN}'), ("Infinity literal", '{"a": Infinity}'), ("-Infinity literal", '{"a": -Infinity}'),
                        ("overflow 1e309", '{"a": 1e309}'), ("duplicate key hiding 1e309", '{"a": 1.0, "a": 2.0}'),
                        ("nested duplicate key", '{"x": {"b": 1, "b": 1}}')):
        try:
            loads(text)
            out.append((label, False))
        except StrictJSONError:
            out.append((label, True))
    try:
        dumps({"a": float("nan")})
        out.append(("writer rejects NaN", False))
    except ValueError:
        out.append(("writer rejects NaN", True))
    out.append(("finite document round-trips", loads(dumps({"a": [1, 2.5, "x"], "b": {"c": None}})) == {"a": [1, 2.5, "x"], "b": {"c": None}}))
    return out
