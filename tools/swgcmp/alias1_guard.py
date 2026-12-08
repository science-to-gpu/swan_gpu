"""ALIAS1 (COMPDA column 1) prod-exclusion guard -- L0174 F1 ratification item 2, Option (a).

SWAN 41.51 gives every subarray a run does not request the column number 1 (swanmain.ftn:1791-1840, FINDINGS S6), and
ADDDIS accumulates every unrequested source-budget term into it (swancom1.ftn:3762-3784, swancom5.ftn:5116-5147).
Column 1 is therefore a run-dependent signed SUM whose relative error is unbounded under cancellation; it carries no
physical observable.  A tolerance row with `prod_exclusion: "alias1_guard"` is excluded from prod scoring ONLY when
BOTH guards hold at comparison time (fail closed otherwise; the excluded field's own metrics stay in the report):

  (i)  static: every structured access declaration (`AccessDecl`, src/phys/phase_meta.h) of the shipped core under
       src/** that touches COMPDA is parsed; no declaration READS COMPDA and resolves to the ALIAS1 alias group, and no
       COMPDA declaration READS at all (the GPU point path writes COMPDA only).  The GPU slice reads COMPDA only
       through the fixed columns of src/point/tcase.cpp `kFixedCols`; that list must be found and must not name
       ALIAS1.  Zero parsed declarations, an unparsable declaration or a missing src/ tree is a guard failure.
  (ii) per fixture: none of the columns the GPU slice reads (`kFixedCols` minus the write-only ones declared in (i)) is
       among the names SWAN mapped to column 1 in THIS run (the ALIAS1 field's `aliases` meta, loaders.compda_columns),
       in the reference AND in the candidate: every active column is compared on its own allocated column J > 1.
"""
import hashlib
import os
import re

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SRC_EXT = (".h", ".cuh", ".cu", ".cpp", ".cc")
_DECL = re.compile(r'\{\s*"(COMPDA\.[A-Za-z0-9_]+)"\s*,\s*(true|false)\s*,\s*(true|false)\s*,\s*"([^"]*)"')
_ANY_COMPDA_DECL = re.compile(r'\{\s*"COMPDA\.')
_FIXED = re.compile(r'kFixedCols\[\]\s*=\s*\{([^}]*)\}')
_cache = {}


def static_guard(root=None):
    """Guard (i).  Returns a dict with `ok`, the parsed declarations and a digest of the scanned sources."""
    root = root or ROOT
    if root in _cache:
        return _cache[root]
    src = os.path.join(root, "src")
    out = {"rule": "alias1 static guard (i): no COMPDA read declared in src/**, kFixedCols found and free of ALIAS1", "ok": False,
           "n_files": 0, "n_compda_decls": 0, "compda_reads": [], "alias1_reads": [], "alias1_writes": 0, "unparsed": [],
           "fixed_cols": None, "errors": []}
    if not os.path.isdir(src):
        out["errors"].append("no src/ tree: the static guard cannot be established")
        _cache[root] = out
        return out
    h = hashlib.sha256()
    for dp, dn, fn in sorted(os.walk(src)):
        dn.sort()
        for f in sorted(fn):
            if not f.endswith(SRC_EXT):
                continue
            p = os.path.join(dp, f)
            txt = open(p, encoding="utf-8", errors="replace").read()
            rel = os.path.relpath(p, root)
            h.update(rel.encode() + b"\0" + txt.encode("utf-8", "replace"))
            out["n_files"] += 1
            n_any = len(_ANY_COMPDA_DECL.findall(txt))
            decls = _DECL.findall(txt)
            if n_any != len(decls):
                out["unparsed"].append(rel)
            for res, rd, wr, grp in decls:
                out["n_compda_decls"] += 1
                if rd == "true":
                    out["compda_reads"].append({"file": rel, "resource": res, "alias_group": grp})
                    if "ALIAS1" in grp:
                        out["alias1_reads"].append({"file": rel, "resource": res})
                elif "ALIAS1" in grp:
                    out["alias1_writes"] += 1
            if f == "tcase.cpp":
                m = _FIXED.search(txt)
                if m:
                    out["fixed_cols"] = re.findall(r'"([A-Z0-9_]+)"', m.group(1))
    out["src_sha256"] = h.hexdigest()
    if out["n_compda_decls"] == 0:
        out["errors"].append("no COMPDA access declaration parsed")
    if out["unparsed"]:
        out["errors"].append("COMPDA access declarations that the guard cannot parse")
    if out["compda_reads"]:
        out["errors"].append("a COMPDA access declaration reads COMPDA")
    if out["alias1_reads"]:
        out["errors"].append("an access declaration reads the ALIAS1 group")
    if not out["fixed_cols"]:
        out["errors"].append("kFixedCols (columns the GPU slice binds) not found in src/point/tcase.cpp")
    elif "ALIAS1" in out["fixed_cols"]:
        out["errors"].append("kFixedCols names ALIAS1")
    written = {d.split(".", 1)[1] for d in _declared_writes(root)} if not out["errors"] else set()
    # conservative: JHS stays a read column although its INTGRL declaration is write-only (the stop criterion SWSTPC and
    # the JDHS / JDTM history read it, swancom1.ftn); only the declared write-only outputs of SINTGRL leave the read set
    out["read_cols"] = sorted((set(out["fixed_cols"] or ()) - written) | ({"JHS"} & set(out["fixed_cols"] or ())))
    out["ok"] = not out["errors"]
    _cache[root] = out
    return out


def _declared_writes(root):
    s = set()
    for dp, _, fn in os.walk(os.path.join(root, "src")):
        for f in fn:
            if f.endswith(SRC_EXT):
                for res, rd, wr, _ in _DECL.findall(open(os.path.join(dp, f), encoding="utf-8", errors="replace").read()):
                    if wr == "true" and rd == "false":
                        s.add(res)
    return s


def fixture_guard(ref_aliases, cand_aliases, root=None):
    """Guards (i) + (ii) for one ALIAS1 field.  ref_aliases / cand_aliases: the names SWAN mapped to column 1."""
    st = static_guard(root)
    out = {"static_ok": st["ok"], "static_errors": list(st["errors"]), "src_sha256": st.get("src_sha256"),
           "n_compda_decls": st["n_compda_decls"], "read_cols": st.get("read_cols", [])}
    errs = list(st["errors"])
    for side, al in (("reference", ref_aliases), ("candidate", cand_aliases)):
        if not isinstance(al, (list, tuple)) or not al:
            errs.append(f"{side}: no alias list for column 1 (the per-fixture guard cannot be established)")
            continue
        hit = sorted(set(al) & set(st.get("read_cols", [])))
        if hit:
            errs.append(f"{side}: columns read by the GPU slice alias column 1: {hit}")
    if list(ref_aliases or ()) != list(cand_aliases or ()):
        errs.append("reference and candidate map different subarrays to column 1")
    out["errors"], out["ok"] = errs, not errs
    return out
