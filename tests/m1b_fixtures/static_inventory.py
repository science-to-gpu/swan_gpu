#!/usr/bin/env python3
"""Source inventory of the static state the M1b physics routines can read (lane m1b-fixtures, Pass 1 finding 2).

  static_inventory.py [--out tests/m1b_fixtures/static_inventory.json] [--check]

The access audit (tests/m1b_fixtures/audit_check.py) locates only accesses INSIDE its window of one solve: reads of a
value produced before the window (options, constants, tables built in the setup, values left by an earlier solve) are
counted, not located.  This inventory closes that gap from the PRISTINE source (external/swan4151, read only): for every
M1b routine it lists, with file:line, each

  module import          USE <module>[, ONLY: names]   (USE without ONLY = every public entity of the module)
  COMMON block           COMMON /name/ members
  SAVE local             explicit SAVE statement / SAVE attribute / DATA initialisation (implied SAVE, F77 15.9)
  module SAVE variable   of the imported modules (module scope keeps its value across calls AND solves)

Everything listed here is state that can survive a call -- and, being module / SAVE / COMMON storage, a solve.  The
classification of each entry for the port (frozen input, per-sweep upload, task-private scratch, carried state, quirk)
is in docs/measurements/M1B_FIXTURES.md; --check fails when the committed JSON differs from the source (a changed
inventory is reviewed, never silently regenerated).
"""
import argparse, json, os, re, sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SRC = os.path.join(ROOT, "external", "swan4151", "swan4151")
OUT = os.path.join(ROOT, "tests", "m1b_fixtures", "static_inventory.json")
# M1b families (lane contract) and the solver-side routines the sub-source records witness
ROUTINES = {"swancom2.ftn": ("SBOT", "SSURF", "FRABRE", "BRKPAR", "SWCAP"),
            "swancom3.ftn": ("SWIND0", "WNDPAR", "SWIND3", "SWIND4", "SWIND5"),
            "swancom4.ftn": ("SWSNL2", "RANGE4", "SWLTA", "SWDCTA"),
            "swancom5.ftn": ("SPROSD", "DSPHER"),
            "swancom1.ftn": ("SINTGRL", "SOURCE", "PHILIM", "RESCALE", "SWSTPC")}


def logical_lines(lines, a, b):
    """fixed-form statements of lines a..b (0-based, inclusive): (first line no 1-based, text cols 7-72 upper)"""
    out, cur, start = [], None, None
    for i in range(a, b + 1):
        l = lines[i]
        if not l.strip() or l[:1] in "cC*!" or l.lstrip().startswith("!"):
            continue
        body = l[6:72].split("!")[0] if len(l) > 6 else ""
        if len(l) > 5 and l[5] not in " 0" and l[:5].strip() == "" and cur is not None:
            cur += body
            continue
        if cur is not None:
            out.append((start, cur.upper()))
        cur, start = body, i + 1
    if cur is not None:
        out.append((start, cur.upper()))
    return out


def routine_span(lines, name):
    pat = re.compile(rf"^\s+(?:[A-Z ]*\s)?SUBROUTINE\s+{name}\s*\(", re.I)
    a = next(i for i, l in enumerate(lines) if pat.match(l) and l[:1] not in "cC*!")
    b = next(i for i in range(a + 1, len(lines)) if re.match(r"^\s+END(\s+SUBROUTINE.*)?\s*$", lines[i], re.I)
             and lines[i][:1] not in "cC*!")
    return a, b


def free_lines(lines, a, b):
    """free-form statements of lines a..b (0-based, inclusive): (first line no 1-based, text upper), '&' continuation"""
    out, cur, start = [], None, None
    for i in range(a, b + 1):
        body = lines[i].split("!")[0].rstrip()
        if not body.strip():
            continue
        if cur is not None and cur.endswith("&"):
            cur = cur[:-1] + " " + body.strip().lstrip("&")
            continue
        if cur is not None:
            out.append((start, cur.upper()))
        cur, start = body, i + 1
    if cur is not None:
        out.append((start, cur.upper()))
    return out


DECL = re.compile(r"^(?:INTEGER|REAL|LOGICAL|COMPLEX|CHARACTER|DOUBLE ?PRECISION|TYPE ?\(|CLASS ?\()", re.I)


def split_names(txt):
    return [re.split(r"[=(*]", v.strip())[0].strip() for v in re.split(r",(?![^()]*\))", txt) if v.strip()]


def module_saves(name, cache={}):
    """module variables (not PARAMETER constants) declared in MODULE name (any SWAN file), F77-style declarations
    without '::' included: (variable, file, line).  Module scope = MODULE .. CONTAINS / END MODULE."""
    if name in cache:
        return cache[name]
    res = []
    for fn in sorted(os.listdir(SRC)):
        if not fn.endswith((".ftn", ".ftn90")):
            continue
        L = open(os.path.join(SRC, fn), encoding="latin-1").read().split("\n")
        try:
            a = next(i for i, l in enumerate(L) if re.match(rf"^\s*MODULE\s+{name}\s*$", l.split("!")[0], re.I))
        except StopIteration:
            continue
        b = next((i for i in range(a + 1, len(L)) if re.match(r"^\s*END\s+MODULE", L[i], re.I)
                  or re.match(r"^\s*CONTAINS\b", L[i], re.I)), len(L) - 1)
        stm = (free_lines if fn.endswith(".ftn90") else logical_lines)(L, a + 1, b - 1)
        params, decls = set(), []
        for ln, st in stm:
            st = re.sub(r"\s+", " ", st).strip()
            m = re.match(r"PARAMETER ?\((.*)\)$", st)
            if m:
                params |= {x.split("=")[0].strip() for x in re.split(r",(?![^()]*\))", m.group(1))}
                continue
            if not DECL.match(st):
                continue
            if "::" in st:
                attrs, names = st.split("::", 1)
                if re.search(r"\bPARAMETER\b", attrs):
                    params |= set(split_names(names))
                    continue
            else:
                m = re.match(r"^(?:DOUBLE ?PRECISION|(?:INTEGER|REAL|LOGICAL|COMPLEX)(?: ?\* ?\d+)?|CHARACTER(?: ?\* ?(?:\d+|\(\S*?\)))?)"
                             r" ?(.*)$", st)
                if not m:
                    continue
                names = m.group(1)
            for v in split_names(names):
                decls.append({"name": v.upper(), "file": fn, "line": ln})
        seen = set()
        for d in decls:
            if d["name"] not in params and d["name"] not in seen:
                seen.add(d["name"])
                res.append(d)
        break
    cache[name] = res
    return res


def inventory():
    inv = {}
    for fn, names in ROUTINES.items():
        L = open(os.path.join(SRC, fn), encoding="latin-1").read().split("\n")
        for r in names:
            a, b = routine_span(L, r)
            uses, commons, saves, data = [], [], [], []
            for ln, st in logical_lines(L, a, b):
                s = re.sub(r"\s+", " ", st).strip()
                m = re.match(r"USE (\w+)(?: ?, ?ONLY ?: ?(.*))?$", s)
                if m:
                    only = [x.strip() for x in m.group(2).split(",")] if m.group(2) is not None else None
                    uses.append({"module": m.group(1), "only": only, "line": ln})
                    continue
                m = re.match(r"COMMON ?/ ?(\w+) ?/ ?(.*)$", s)
                if m:
                    commons.append({"block": m.group(1), "members": [x.strip() for x in m.group(2).split(",")], "line": ln})
                    continue
                m = re.match(r"SAVE\b ?(.*)$", s)
                if m:
                    saves.append({"names": [x.strip() for x in m.group(1).split(",") if x.strip()] or ["(all locals)"], "line": ln})
                    continue
                m = re.match(r"(?:INTEGER|REAL|LOGICAL|CHARACTER\S*|DOUBLE PRECISION)\b.*\bSAVE\b.*:: ?(.*)$", s)
                if m:
                    saves.append({"names": [re.split(r"[=(]", x.strip())[0].strip() for x in re.split(r",(?![^()]*\))", m.group(1))],
                                  "line": ln})
                    continue
                m = re.match(r"DATA (.*)$", s)
                if m:
                    data.append({"statement": m.group(1)[:80], "line": ln})
            mods = {}
            for u in uses:
                pub = [v["name"] for v in module_saves(u["module"])]
                imp = pub if u["only"] is None else sorted(set(pub) & set(x.upper() for x in u["only"]))
                mods[u["module"]] = {"imported": u["only"] if u["only"] is not None else "*", "use_line": u["line"],
                                     "module_variables_imported": "all (see modules)" if u["only"] is None else imp,
                                     "n_module_variables_imported": len(imp)}
            inv[r] = {"file": fn, "lines": [a + 1, b + 1], "uses": mods, "common_blocks": commons, "save": saves,
                      "data_initialised": data}
    return inv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    inv = {"_doc": "tests/m1b_fixtures/static_inventory.py: module / COMMON / SAVE state readable by the M1b routines, "
                   "from the pristine SWAN 41.51 source (file:line); classification in docs/measurements/M1B_FIXTURES.md",
           "routines": inventory()}
    used = sorted({m for v in inv["routines"].values() for m in v["uses"]})
    inv["modules"] = {m: [f"{x['name']} {x['file']}:{x['line']}" for x in module_saves(m)] for m in used}
    if a.check:
        old = json.load(open(a.out))
        ok = old == json.loads(json.dumps(inv))
        print(f"[static_inventory] committed inventory {'matches' if ok else 'DIFFERS FROM'} the pristine source")
        return 0 if ok else 1
    json.dump(inv, open(a.out, "w"), indent=1)
    open(a.out, "a").write("\n")
    n = sum(len(v["uses"]) + len(v["common_blocks"]) + len(v["save"]) for v in inv["routines"].values())
    nv = sum(len(v) for v in inv["modules"].values())
    print(f"[static_inventory] {len(inv['routines'])} routines, {n} entries, {len(inv['modules'])} modules / {nv} module variables -> {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
