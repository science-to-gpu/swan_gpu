"""swgcmp deck: what a SWAN 41.51 command file asks for -- output requests and effective options.

Only what the comparator needs is read, and nothing is guessed: an output request that cannot be resolved makes
the fields of that file untyped (they then stay EXACT / fail closed in the comparison).

  * output requests  TABLE / BLOCK / SPECOUT / NESTOUT / HOTFILE -> file name, writer, the ordered quantity list.
    Quantity keywords are resolved as SWAN does (swanpre2.ftn SVARTP: IVT = NMOVAR .. 1, first OVKEYW that is a
    prefix of the user's keyword [ocpcre.ftn KEYWIS], then the aliases PPER, RPER, DTM, FWID).  A headerless table
    column `c<k>` gets its name from here (c4 is DIR in refrac and HS in haringvliet04).
  * effective options: computational grid type, directional sector or circle, QC scattering (SCAT), currents,
    surf breaking, nautical convention, spherical coordinates, INRHOG; QUANTITY overrides of exception values.
    They decide the admission of a fixture class (e.g. the strict diagnostic `ring`).  A keyword is matched as SWAN
    matches it (ocpcre.ftn KEYWIS: the user's keyword begins with the tested string): QC scattering is switched on by
    `SCAT [iqcm]` and equally by `QC [iqcm]` (swanpre1.ftn:3593-3594, default iqcm = 1).  Options that the deck does
    not determine stay None: incomplete options are rejected by the comparison, never defaulted.
  * QUANTITY settings that change what a quantity IS (power, reference, swell limit, frequency window fmin / fmax,
    frame): `integration(ivt)`.  A QUANTITY command is a sequence of clauses and every quantity of the command gets
    the settings of the LAST clause (swanpre1.ftn:2241-2312).  A rule that combines two fields (a direction and its energy mask) needs them equal.
"""
import os
import re
import struct
from collections import OrderedDict

from .quantities_data import QUANTITIES
from .strictjson import load_strict

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
CASE_DIR = os.path.join(ROOT, "tests", "cases")
ALIASES = (("PPER", 12), ("RPER", 28), ("DTM", 31), ("FWID", 33))      # SWAN 41.51 swanpre2.ftn SVARTP
_BY_ID_DESC = sorted(QUANTITIES.items(), reverse=True)


def quantity_id(keyword):
    """IVTYPE of an output keyword as SVARTP resolves it; None if SWAN would not know it."""
    k = keyword.upper()
    for ivt, q in _BY_ID_DESC:
        if q[0] and k.startswith(q[0]):
            return ivt
    for alias, ivt in ALIASES:
        if k.startswith(alias):
            return ivt
    return None


def column_names(ivt, style):
    """Field names of one requested quantity.  style 'table': X-<name>, Y-<name> for a vector (swanout2.ftn SWTABP
    header); style 'block': <name>_x, <name>_y (MATLAB / VTK variable names)."""
    name, typ = QUANTITIES[ivt][1], QUANTITIES[ivt][3]
    if typ == 3:
        return [f"X-{name}", f"Y-{name}"] if style == "table" else [f"{name}_x", f"{name}_y"]
    return [name]


def commands(text):
    """Command lines of a SWAN input file: comments ($...$, ! to end of line) removed, continuation lines (& or _
    at the end) joined, split into tokens (quoted strings kept as ('str', value))."""
    out, cur = [], []
    for raw in text.split("\n"):
        line, tokens, i, incomment = raw.rstrip("\r"), [], 0, False
        cont = False
        while i < len(line):
            ch = line[i]
            if incomment:
                if ch == "$":
                    incomment = False
                i += 1
            elif ch == "$":
                incomment = True
                i += 1
            elif ch == "!":
                break
            elif ch == "'":
                j = line.find("'", i + 1)
                j = len(line) if j < 0 else j
                tokens.append(("str", line[i + 1:j]))
                i = j + 1
            elif ch in " \t,=":
                i += 1
            else:
                j = i
                while j < len(line) and line[j] not in " \t,='$!":
                    j += 1
                tokens.append(line[i:j])
                i = j
        if tokens and tokens[-1] in ("&", "_"):
            tokens.pop()
            cont = True
        cur.extend(tokens)
        if not cont:
            if cur:
                out.append(cur)
            cur = []
    if cur:
        out.append(cur)
    return out


def _kw(tok, key):
    return isinstance(tok, str) and tok.upper().startswith(key)


def _num(tok):
    try:
        return float(tok.replace("D", "E").replace("d", "e"))
    except (ValueError, AttributeError):
        return None


class Deck:
    def __init__(self, text, path=None):
        self.path = path
        self.outputs = OrderedDict()       # file name -> {"writer", "style", "head", "quantities": [ivt], "names": [...]}
        self.unresolved = []               # output requests that could not be typed (reason)
        self.excv = {}                     # ivt -> exception value overridden by QUANTITY ... EXC
        self.quantity_overrides = []
        o = self.options = OrderedDict(grid="regular", dir_grid=None, mdc=None, msc=None, flow=None, fhigh=None,
                                       scat=0, current=False, breaking=True, nautical=False, spherical=False, inrhog=0,
                                       mode="stationary", oned=False)
        for c in commands(text):
            k = c[0] if isinstance(c[0], str) else ""
            if _kw(k, "SET"):
                for j, t in enumerate(c[1:], 1):
                    if _kw(t, "NAUT"):
                        o["nautical"] = True
                    elif _kw(t, "CART"):
                        o["nautical"] = False
                    elif _kw(t, "INRHOG") and j + 1 < len(c) and _num(c[j + 1]) is not None:
                        o["inrhog"] = int(_num(c[j + 1]))
            elif _kw(k, "MODE"):
                o["mode"] = "nonstationary" if any(_kw(t, "NONST") or _kw(t, "DYN") for t in c[1:]) else "stationary"
                o["oned"] = any(_kw(t, "ONED") for t in c[1:])
            elif _kw(k, "COORD"):
                o["spherical"] = any(_kw(t, "SPHE") for t in c[1:])
            elif _kw(k, "CGRID"):
                if any(_kw(t, "UNSTRUC") for t in c[1:]):
                    o["grid"] = "unstructured"
                elif any(_kw(t, "CURV") for t in c[1:]):
                    o["grid"] = "curvilinear"
                for j, t in enumerate(c):
                    if _kw(t, "CIR"):
                        o["dir_grid"], tail = "circle", c[j + 1:]
                    elif _kw(t, "SEC"):
                        o["dir_grid"], tail = "sector", c[j + 3:]
                        o["dir1"], o["dir2"] = _num(c[j + 1]), _num(c[j + 2])
                    else:
                        continue
                    nums = [_num(x) for x in tail if _num(x) is not None]
                    if len(nums) >= 3:
                        o["mdc"], o["flow"], o["fhigh"] = int(nums[0]), nums[1], nums[2]
                        o["msc"] = int(nums[3]) if len(nums) > 3 else None
            elif _kw(k, "INP") and len(c) > 1 and (_kw(c[1], "CUR") or _kw(c[1], "VX") or _kw(c[1], "VY")):
                o["current"] = True
            elif _kw(k, "SCAT") or _kw(k, "QC"):                # swanpre1.ftn:3593 KEYWIS('SCAT') .OR. KEYWIS('QC')
                j = 2 if len(c) > 2 and _kw(c[1], "IQCM") else 1  # ININTG ('IQCM', IQCM, 'STA', 1): optional, default 1
                n = _num(c[j]) if len(c) > j else None
                o["scat"] = int(n) if n is not None and n == int(n) else 1
            elif _kw(k, "OFF") and len(c) > 1 and _kw(c[1], "BRE"):
                o["breaking"] = False
            elif _kw(k, "QUANT"):
                self._quantity(c)
            elif _kw(k, "TABLE") or _kw(k, "BLOCK"):
                self._request(c, "table" if _kw(k, "TABLE") else "block")
            elif _kw(k, "SPEC"):
                f = [t[1] for t in c[1:] if isinstance(t, tuple)]
                if len(f) >= 2:
                    self.outputs[f[1]] = {"writer": "spec", "style": "spec", "set": f[0],
                                          "dim": "2D" if any(_kw(t, "SPEC2") for t in c) else "1D",
                                          "frame": "REL" if any(_kw(t, "REL") for t in c) else "ABS"}
            elif _kw(k, "NESTOUT"):
                f = [t[1] for t in c[1:] if isinstance(t, tuple)]
                if len(f) >= 2:
                    self.outputs[f[1]] = {"writer": "nest", "style": "spec", "set": f[0], "dim": "2D", "frame": "ABS"}
            elif _kw(k, "HOTF"):
                f = [t[1] for t in c[1:] if isinstance(t, tuple)]
                if f:
                    self.outputs[f[0]] = {"writer": "hotfile", "style": "hot",
                                          "unformatted": any(_kw(t, "UNF") for t in c)}

    # swanpre1.ftn:2236-2312 (QUANTity): the data items of one quantity clause, in the order SWAN reads them
    _QITEMS = (("SHORT", "str"), ("LONG", "str"), ("LEXP", "real"), ("HEXP", "real"), ("EXCV", "real"), ("REF", "time"),
               ("POWER", "real"), ("FSWELL", "real"), ("FMIN", "real"), ("FMAX", "real"), ("NOSWLL", "real"))
    _IVOTP = (10, 11, 13, 15, 16, 17, 18, 19, 28, 32, 33, 42, 43, 47, 48)     # swanpre1.ftn:456 (fmin / fmax allowed)
    # swanpre1.ftn:2253-2263 / 2268-2310: the default ('STA') of every real item is also SWAN's "not given" test
    # (`IF (QR(k).NE.<default>)`), so an EXPLICIT default value is a no-op exactly like omission and keeps the earlier
    # definition (e.g. `FMIN 999 FMAX -999` keeps a previous window).  INREAL reads a DOUBLE and stores REAL(...)
    # (ocpcre.ftn INREAL), and the test is in REAL: compare after rounding to float32.  SHORT / LONG: blank = not given.
    _QSENTINEL = {"LEXP": 999.0, "HEXP": -999.0, "EXCV": 999.0, "POWER": -999.0, "FSWELL": -999.0,
                  "FMIN": 999.0, "FMAX": -999.0, "NOSWLL": -999.0}

    @classmethod
    def _unset(cls, name, v):
        """True iff SWAN treats the value of item `name` as not given (swanpre1.ftn:2268-2310)."""
        if name in ("SHORT", "LONG"):
            return isinstance(v, str) and v.strip() == ""
        if name not in cls._QSENTINEL:
            return False
        try:
            return struct.unpack("f", struct.pack("f", v))[0] == cls._QSENTINEL[name]
        except (OverflowError, struct.error):
            return False                                   # not representable as REAL: never SWAN's sentinel

    def _quantity(self, c):
        """QUANTity <...> as SWAN reads it (swanpre1.ftn:2241-2312; critic review 2026-12-06, pass 2): a sequence of
        CLAUSES, each a quantity keyword followed by its optional data items [short] [long] [lexp] [hexp] [excv] [ref]
        [power] [fswell] [fmin] [fmax] [noswll] (each by name -- the user's keyword begins with the item name,
        ocpcre.ftn INDBLE -- or positionally, in this order; an absent item takes its default) and an optional
        PROBLEM / USER / FRAME keyword; then the next clause (GOTO 70).  The settings array QR is overwritten by every
        clause, so after the loop ALL quantities of the command receive the settings of the LAST clause (non-default
        values only; fmin / fmax only for the quantities of IVOTP).  Anything SWAN would reject (an unknown quantity,
        a value of the wrong type) leaves the command unresolved: the quantities of this command then have no proven
        definition (integration() returns an `unresolved` marker, which never equals another quantity's)."""
        ivts, last, bad, j = [], None, None, 1
        while j < len(c):
            t = c[j]
            ivt = quantity_id(t) if isinstance(t, str) and _num(t) is None else None
            if ivt is None:
                bad = f"not a quantity keyword: {t[1] if isinstance(t, tuple) else t!r}"
                break
            ivts.append(ivt)
            j += 1
            vals = {}
            for name, typ in self._QITEMS:
                if j >= len(c):
                    break
                t = c[j]
                if isinstance(t, str) and _num(t) is None:
                    if not t.upper().startswith(name):
                        continue                               # another keyword: this item takes its default
                    if j + 1 >= len(c):
                        bad = f"no value for {name}"
                        break
                    v = c[j + 1]
                    j += 2
                elif typ == "str" and isinstance(t, tuple):
                    v, j = t, j + 1
                elif typ in ("real", "time") and isinstance(t, str) and _num(t) is not None:
                    v, j = t, j + 1
                else:
                    continue
                if typ == "real":
                    if not isinstance(v, str) or _num(v) is None:
                        bad = f"{name}: not a number"
                        break
                    vals[name] = _num(v)
                elif typ == "time":
                    vals[name] = v[1] if isinstance(v, tuple) else v
                else:
                    vals[name] = v[1] if isinstance(v, tuple) else v
            if bad:
                break
            if j < len(c) and isinstance(c[j], str) and _num(c[j]) is None:
                k = c[j].upper()
                if k.startswith("PROBLEM") or k.startswith("USER"):
                    vals["FRAME"], j = 0, j + 1
                elif k.startswith("FRAME"):
                    vals["FRAME"], j = 1, j + 1
            last = vals
        settings = {k: v for k, v in (last or {}).items() if not self._unset(k, v)}
        self.quantity_overrides.append({"quantities": ivts, "settings": settings, "unresolved": bad,
                                        "clauses": len(ivts), "options": [t if isinstance(t, str) else t[1] for t in c[1:]]})
        if bad:
            return
        if "EXCV" in settings:
            for ivt in ivts:
                self.excv[ivt] = settings["EXCV"]

    def _request(self, c, style):
        strs = [(j, t[1]) for j, t in enumerate(c) if isinstance(t, tuple)]
        if not strs:
            return
        head = None
        words = c[strs[0][0] + 1:]
        fname, qs, j = None, [], 0
        while j < len(words):
            t = words[j]
            if isinstance(t, tuple):
                if fname is None and not qs:
                    fname = t[1]
                j += 1
                continue
            if _kw(t, "NOHEAD"):
                head = "nohead"
            elif _kw(t, "HEAD"):
                head = "head"
            elif _kw(t, "STAB") or _kw(t, "SWASH") or _kw(t, "IND"):
                head = t.upper()[:4].lower()
            elif _kw(t, "LAY"):
                j += 1                                   # LAYOUT [idla]
            elif _kw(t, "OUT"):
                break                                    # OUTPUT [tbegblk] [deltblk] ...: no further quantities
            elif _num(t) is not None:
                pass                                     # [unit] factor after a block quantity
            else:
                ivt = quantity_id(t)
                if ivt is None:
                    self.unresolved.append({"file": fname, "keyword": t})
                    qs = None
                    break
                qs.append(ivt)
            j += 1
        if fname is None:
            return                                       # written to PRINT: not a delivered file
        if head is None:
            head = "head"                                # SWAN default for TABLE and BLOCK
        entry = {"writer": style, "style": style, "set": strs[0][1], "head": head, "quantities": qs,
                 "names": None if qs is None else [n for q in qs for n in column_names(q, style)]}
        self.outputs[fname] = entry

    def output(self, basename):
        """Request of a delivered file; block output named *.vtk is written as *.vts / *.vtu (SwanVTK*)."""
        if basename in self.outputs:
            return self.outputs[basename]
        stem, ext = os.path.splitext(basename)
        if ext.lower() in (".vts", ".vtu", ".pvts", ".pvtu") and stem + ".vtk" in self.outputs:
            return self.outputs[stem + ".vtk"]
        return None

    def exception_value(self, ivt):
        return self.excv.get(ivt, QUANTITIES[ivt][4])

    def integration(self, ivt):
        """What the QUANTITY commands of the deck change in the DEFINITION of quantity ivt: {item: value} of every
        setting except the exception value, the print range and the names (EXCV, LEXP, HEXP, SHORT, LONG); later
        commands override earlier ones item by item (SWAN keeps OUTPAR until a later non-default value).  fmin / fmax
        count only for the quantities SWAN applies them to (IVOTP).  {} = SWAN's default definition (full band).  Two
        quantities are integrated alike iff their dictionaries are equal; an unresolved command makes the definition
        of its quantities unknown (a marker no other quantity carries)."""
        out = {}
        for q in self.quantity_overrides:
            if ivt not in q["quantities"]:
                continue
            if q.get("unresolved"):
                out["unresolved"] = (ivt, q["unresolved"])
                continue
            for k, v in q["settings"].items():
                if k in ("EXCV", "LEXP", "HEXP", "SHORT", "LONG"):
                    continue
                if k in ("FMIN", "FMAX") and ivt not in self._IVOTP:
                    continue
                out[k] = v
        return out

    def effective_options(self):
        """dir_grid is None when the deck has no CGRID with CIRCLE / SECTOR: the options are then incomplete."""
        o = self.options
        return OrderedDict((k, o[k]) for k in ("grid", "dir_grid", "scat", "current", "breaking", "nautical", "spherical",
                                               "inrhog", "mode", "oned"))


def load_deck(path):
    with open(path, errors="replace") as f:
        return Deck(f.read(), path)


CASE_DIRS = [CASE_DIR]                               # registries of suite cases (the self-test appends a synthetic one)


def case_deck_path(case):
    if not case or not re.match(r"^[A-Za-z0-9_]+$", case):
        return None
    for root in CASE_DIRS:
        for name in ("INPUT.swn", "INPUT"):
            p = os.path.join(root, case, name)
            if os.path.exists(p):
                return p
    return None


def case_deck(case):
    """Deck of a suite case (tests/cases/<case>/<deck of case.json>), or None."""
    p = case_deck_path(case)
    return load_deck(p) if p else None


def case_deck_sha256(case):
    """sha256 of the registered deck of a suite case (tests/cases/<case>/case.json `deck_sha256`, checked against the
    file), or None.  A run is bound to a case by the deck hash its run.json records."""
    import hashlib
    import json
    p = case_deck_path(case)
    cj = os.path.join(os.path.dirname(p), "case.json") if p else None
    if not p or not os.path.exists(cj):
        return None
    reg = load_strict(cj).get("deck_sha256")
    return reg if reg == hashlib.sha256(open(p, "rb").read()).hexdigest() else None
