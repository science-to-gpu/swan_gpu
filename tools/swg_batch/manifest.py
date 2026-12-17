"""Case discovery (case directories, glob, JSON / CSV manifest), `{{VAR}}` template x sea-state matrix expansion, and the
static deck analysis that decides whether a case may join a `swg-serve` Stage-21 batch group.

Every refusal is a BatchError (fail closed): unsafe or duplicate case ids, path traversal, unreplaced or unknown
template variables, unsafe substitution values, ambiguous case directories, unknown manifest keys.
"""

import csv
import glob
import io
import os
import re

from .swanrun import (BatchError, OUTPUT_COMMANDS, char_tokens, command_of, deck_input_candidates, deck_output_files,
                      is_command_keyword, lex_swan, loads_strict, safe_relative_name, sha256_bytes, sha256_file)

_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.\-]{0,63}$")
_PLACEHOLDER_RE = re.compile(r"\{\{\s*([A-Za-z_][A-Za-z0-9_]*)\s*\}\}")
_VALUE_RE = re.compile(r"^[A-Za-z0-9_.+\-]{1,128}$")


def check_case_id(cid, where):
    if type(cid) is not str or not _ID_RE.match(cid) or ".." in cid:
        raise BatchError(f"{where}: unsafe case id {cid!r} (allowed: [A-Za-z0-9][A-Za-z0-9_.-]{{0,63}}, no '..')")
    return cid


def _check_unique(cases):
    seen = set()
    for c in cases:
        k = c["id"].lower()  # case-insensitive file systems would merge 'A' and 'a'
        if k in seen:
            raise BatchError(f"duplicate case id {c['id']!r}")
        seen.add(k)
    if not cases:
        raise BatchError("no cases found")
    return cases


def _read_text(path):
    try:
        with open(path, "rb") as f:
            raw = f.read()
    except OSError as e:
        raise BatchError(f"cannot read {path}: {e.strerror}") from None
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        raise BatchError(f"{path} is not UTF-8 text") from None


def _deck_of_dir(d, explicit=None):
    """Deck file name of a case directory: explicit, else exactly one *.swn, else INPUT."""
    if explicit is not None:
        if not safe_relative_name(explicit) or "/" in explicit:
            raise BatchError(f"{d}: unsafe deck name {explicit!r}")
        if not os.path.isfile(os.path.join(d, explicit)):
            raise BatchError(f"{d}: deck {explicit!r} not found")
        return explicit
    swn = sorted(f for f in os.listdir(d) if f.endswith(".swn") and os.path.isfile(os.path.join(d, f)))
    if len(swn) > 1:
        raise BatchError(f"{d}: ambiguous case directory ({len(swn)} *.swn files); name the deck in a manifest")
    if swn:
        return swn[0]
    if os.path.isfile(os.path.join(d, "INPUT")):
        return "INPUT"
    return None


def _case_from_dir(cid, d, deck_name, source):
    text = _read_text(os.path.join(d, deck_name))
    return {"id": cid, "source": source, "src_dir": os.path.abspath(d), "deck_name": deck_name, "deck_text": text,
            "vars": None}


def discover_cases_dir(root, exclude=()):
    root = os.path.abspath(root)
    if not os.path.isdir(root):
        raise BatchError(f"--cases-dir {root} is not a directory")
    excl = {os.path.realpath(x) for x in exclude}
    cases = []
    for nm in sorted(os.listdir(root)):
        d = os.path.join(root, nm)
        if not os.path.isdir(d) or os.path.islink(d) or os.path.realpath(d) in excl:
            continue
        deck = _deck_of_dir(d)
        if deck is None:
            continue
        cases.append(_case_from_dir(check_case_id(nm, f"--cases-dir {root}"), d, deck, "dir"))
    return _check_unique(cases)


def discover_cases_glob(pattern, exclude=()):
    excl = {os.path.realpath(x) for x in exclude}
    cases = []
    for d in sorted(glob.glob(pattern)):
        d = d.rstrip("/")
        if not os.path.isdir(d) or os.path.islink(d) or os.path.realpath(d) in excl:
            continue
        deck = _deck_of_dir(d)
        if deck is None:
            continue
        cases.append(_case_from_dir(check_case_id(os.path.basename(d), f"--cases-glob {pattern}"), d, deck, "glob"))
    return _check_unique(cases)


def _rows_of(path, allowed_note):
    """Rows (list of dict of str/number) of a JSON (list or {"cases": [...]}) or CSV table."""
    text = _read_text(path)
    if path.lower().endswith(".json"):
        try:
            doc = loads_strict(text)
        except ValueError as e:
            raise BatchError(f"{path}: {e}") from None
        if type(doc) is dict:
            if set(doc) != {"cases"}:
                raise BatchError(f"{path}: a JSON object must hold exactly one key 'cases' ({allowed_note})")
            doc = doc["cases"]
        if type(doc) is not list or not all(type(r) is dict for r in doc):
            raise BatchError(f"{path}: expected a list of objects ({allowed_note})")
        return doc
    if path.lower().endswith(".csv"):
        rdr = csv.reader(io.StringIO(text, newline=""))
        rows = [r for r in rdr if r and any(x.strip() for x in r)]
        if not rows:
            raise BatchError(f"{path}: empty CSV")
        head = [h.strip() for h in rows[0]]
        if any(not h for h in head) or len(set(head)) != len(head):
            raise BatchError(f"{path}: CSV header has empty or duplicate column names")
        out = []
        for i, r in enumerate(rows[1:], start=2):
            if len(r) != len(head):
                raise BatchError(f"{path}:{i}: {len(r)} fields, header has {len(head)}")
            out.append({h: v.strip() for h, v in zip(head, r)})
        return out
    raise BatchError(f"{path}: table must be .json or .csv")


def load_manifest(path, exclude=()):
    path = os.path.abspath(path)
    base = os.path.dirname(path)
    excl = {os.path.realpath(x) for x in exclude}
    cases = []
    for i, row in enumerate(_rows_of(path, "keys id, dir, [input]"), start=1):
        unknown = set(row) - {"id", "dir", "input"}
        if unknown:
            raise BatchError(f"{path}: case {i}: unknown keys {sorted(unknown)}")
        cid = check_case_id(row.get("id"), f"{path}: case {i}")
        d = row.get("dir")
        if type(d) is not str or not d:
            raise BatchError(f"{path}: case {cid}: 'dir' must be a non-empty string")
        d = d if os.path.isabs(d) else os.path.join(base, d)
        if not os.path.isdir(d):
            raise BatchError(f"{path}: case {cid}: directory {d} not found")
        if os.path.realpath(d) in excl:
            raise BatchError(f"{path}: case {cid}: directory is the output directory")
        inp = row.get("input")
        if inp is not None and (type(inp) is not str or not inp):
            raise BatchError(f"{path}: case {cid}: 'input' must be a non-empty string")
        deck = _deck_of_dir(d, inp or None)
        if deck is None:
            raise BatchError(f"{path}: case {cid}: no INPUT or *.swn in {d}")
        cases.append(_case_from_dir(cid, d, deck, "manifest"))
    return _check_unique(cases)


def template_placeholders(text):
    return sorted(set(_PLACEHOLDER_RE.findall(text)))


def _value_text(v, cid, k):
    if type(v) is bool or v is None:
        raise BatchError(f"case {cid}: value of {k} must be a number or a string, got {v!r}")
    if type(v) is int:
        s = str(v)
    elif type(v) is float:
        s = repr(v)
        if s in ("nan", "inf", "-inf"):
            raise BatchError(f"case {cid}: value of {k} is not finite")
    elif type(v) is str:
        s = v
    else:
        raise BatchError(f"case {cid}: value of {k} must be a number or a string")
    if not _VALUE_RE.match(s) or ".." in s:
        raise BatchError(f"case {cid}: unsafe value {s!r} for {k} (allowed: [A-Za-z0-9_.+-]{{1,128}}, no '..')")
    return s


def render_template(text, values, cid="?"):
    """Substitute {{NAME}} placeholders; fail closed on unknown / missing variables and on any leftover braces."""
    names = set(_PLACEHOLDER_RE.findall(text))
    keys = set(values)
    missing = sorted(names - keys)
    if missing:
        raise BatchError(f"case {cid}: unreplaced template placeholder(s) {missing}")
    extra = sorted(keys - names)
    if extra:
        raise BatchError(f"case {cid}: unknown template variable(s) {extra} (not used by the template)")
    subst = {k: _value_text(v, cid, k) for k, v in values.items()}
    out = _PLACEHOLDER_RE.sub(lambda m: subst[m.group(1)], text)
    if "{{" in out or "}}" in out:
        raise BatchError(f"case {cid}: malformed placeholder left after substitution")
    return out


def expand_template(template_path, matrix_path, files_dir=None):
    template_path = os.path.abspath(template_path)
    tpl = _read_text(template_path)
    if not template_placeholders(tpl):
        raise BatchError(f"{template_path}: template has no {{{{VAR}}}} placeholder")
    src = os.path.abspath(files_dir) if files_dir else os.path.dirname(template_path)
    if not os.path.isdir(src):
        raise BatchError(f"--files-dir {src} is not a directory")
    cases = []
    for i, row in enumerate(_rows_of(matrix_path, "key id + one key per template variable"), start=1):
        if "id" not in row:
            raise BatchError(f"{matrix_path}: row {i} has no 'id'")
        rid = row["id"]
        if type(rid) is int:  # a JSON integer id is its decimal text; bool / null / float / containers are refused
            rid = str(rid)
        cid = check_case_id(rid, f"{matrix_path}: row {i}")
        vals = {k: v for k, v in row.items() if k != "id"}
        deck = render_template(tpl, vals, cid)
        cases.append({"id": cid, "source": "template", "src_dir": src, "deck_name": None, "deck_text": deck,
                      "vars": {k: _value_text(v, cid, k) for k, v in vals.items()}})
    return _check_unique(cases)


# =========================================================================================== deck analysis
# ROI quantities of swg-serve (src/nest/p4_batch.cpp kQty) keyed by SWAN's OVKEYW code (swanmain.ftn); accepted user
# spellings are the code itself and its documented long forms only (SWAN KEYWIS accepts any extension, which this
# conservative allowlist never widens).
ROI_QTY = {
    "HS": ("HS", ("HS", "HSIG", "HSIGN")), "DEP": ("DEP", ("DEP", "DEPT", "DEPTH")), "RTP": ("RTP", ("RTP",)),
    "TPS": ("TPS", ("TPS",)), "TM01": ("TM01", ("TM01",)), "DIR": ("DIR", ("DIR",)),
    "DSPR": ("DSPR", ("DSPR", "DSPREAD")), "QB": ("QB", ("QB",)), "DISSU": ("DISSURF", ("DISSU", "DISSURF")),
    "UBOT": ("UBOT", ("UBOT",)), "PDI": ("PDIR", ("PDI", "PDIR")), "URMS": ("URMS", ("URMS",)),
}
_ROI_BY_SPELLING = {sp: serve_kw for _code, (serve_kw, sps) in ROI_QTY.items() for sp in sps}

# Commands a served deck may contain.  Everything else (OBSTACLE, DIFFRACTION, SETUP, INITIAL, CURRENT / FRICTION /
# WLEV / WIND input grids, NONSTATIONARY, TABLE, SPECOUT, NESTOUT, HOTFILE, NGRID, QUANTITY, OUTPUT, ...) keeps the
# case on the swangpu CLI path.
SERVE_ALLOWED = frozenset(("PROJECT", "SET", "MODE", "COORDINATES", "CGRID", "INPGRID", "READINP", "WIND", "GEN1",
                           "GEN2", "GEN3", "WCAPPING", "QUADRUPL", "BREAKING", "FRICTION", "TRIAD", "OFF", "NUMERIC",
                           "PROP", "LIMITER", "TEST", "COMPUTE", "STOP", "POINTS", "FRAME", "GROUP", "CURVE",
                           "BOUNDSPEC", "BOUNDNEST1", "BLOCK"))


def _num_tok(t):
    return t is not None and t.kind in ("INT", "REAL")


def inspect_spectral_file(path):
    """Header facts of a SWAN spectral file (swanuse appendix D): {'two_d','n_loc','coord','time','quant'}."""
    info = {"two_d": False, "n_loc": None, "coord": None, "time": False, "quant": None, "ndir": None, "xy": []}
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            lines = [ln for ln in (next(f, "") for _ in range(4000))]
    except OSError as e:
        raise BatchError(f"cannot read spectral file {path}: {e.strerror}") from None
    words = [ln.split() for ln in lines if ln.strip() and not ln.lstrip().startswith("$")]
    if not words or words[0][0] != "SWAN":
        return info
    for i, w in enumerate(words):
        key = w[0].upper()
        nxt = words[i + 1][0] if i + 1 < len(words) and words[i + 1] else None
        if key == "TIME":
            info["time"] = True
        elif key in ("LOCATIONS", "LONLAT") and info["coord"] is None:
            info["coord"] = key
            info["n_loc"] = int(nxt) if nxt and nxt.lstrip("+-").isdigit() else None
            for w2 in words[i + 2:i + 2 + (info["n_loc"] or 0)]:
                try:  # a malformed (e.g. 1-column) location line is None, never an IndexError
                    info["xy"].append(tuple(float(x) for x in w2[:2]) if len(w2) >= 2 else None)
                except ValueError:
                    info["xy"].append(None)
        elif key in ("NDIR", "CDIR") and info["ndir"] is None:
            info["ndir"] = int(nxt) if nxt and nxt.lstrip("+-").isdigit() else None
        elif key == "QUANT":
            if i + 2 < len(words):
                info["quant"] = words[i + 2][0]
            break
    info["two_d"] = bool(info["ndir"]) and info["ndir"] > 0
    return info


# SWAN 41.51 SET (swanpre1.ftn:2173-2214): the items are read in this FIXED order (INREAL / ININTG: a keyword item
# `NAME value` is taken only when the current element's text starts with NAME, a bare number is positional, any other
# keyword leaves the item unchanged and is NOT consumed); NAUT / CART are read once, between HSRERR and PWTAIL.
# Whatever is left over after the sequence is read by SWAN's main loop as a NEW command (e.g. a 2nd `LEVEL`).
_SET_ORDER = (("R", "LEVEL"), ("R", "NOR"), ("R", "DEPMIN"), ("I", "MAXMES"), ("I", "MAXERR"), ("R", "GRAV"),
              ("R", "RHO"), ("R", "CDCAP"), ("R", "USCAP"), ("I", "INRHOG"), ("R", "HSRERR"), ("K", ("NAUT", "CART")),
              ("R", "PWTAIL"), ("R", "FROUDMAX"), ("R", "ICEWIND"), ("I", "EXCMARK"), ("R", "SORT"), ("I", "NSWEEP"),
              ("K", ("CURV",)), ("I", "PRINTF"), ("I", "PRTEST"))
# SWAN 41.51 WIND (swanpre1.ftn:2777-2798): INREAL VEL (REQ), DIR (REQ), ASTD (STA).
_WIND_ORDER = (("R!", "VEL"), ("R!", "DIR"), ("R", "ASTD"))


def _swan_items(st, order):
    """Emulate SWAN's fixed-order item reader over one statement.  Returns ({name: value token}, {keyword: keyword
    token}, error or None).  Fails (error) on read errors, NREP / string / other elements and on tokens left over
    (SWAN would read them as a new command)."""
    toks = st[1:]
    vals, keys = {}, {}
    i = 0
    for kind, name in order:
        t = toks[i] if i < len(toks) else None
        if kind == "K":
            if t is not None and t.kind == "KEY":
                hit = next((k for k in name if t.val.startswith(k)), None)
                if hit is not None:
                    keys[hit] = t
                    i += 1
            continue
        req = kind.endswith("!")
        if t is not None and t.kind == "EMPT":
            if req:
                return vals, keys, f"{st[0].text}: empty item {name}"
            i += 1
            continue
        if t is not None and t.kind == "KEY":
            if t.val.startswith(name):
                v = toks[i + 1] if i + 1 < len(toks) else None
                if v is None or v.kind not in ("INT", "REAL") or (kind == "I" and v.kind != "INT"):
                    return vals, keys, f"{st[0].text} {t.text}: no valid number"
                vals[name] = v
                i += 2
                continue
            if req:
                return vals, keys, f"{st[0].text}: required item {name} missing"
            continue
        if t is not None and t.kind in ("INT", "REAL"):
            if kind == "I" and t.kind != "INT":
                return vals, keys, f"{st[0].text}: {name} must be an integer"
            vals[name] = t
            i += 1
            continue
        if t is None:
            if req:
                return vals, keys, f"{st[0].text}: required item {name} missing"
            continue
        return vals, keys, f"{st[0].text}: element {t.text!r} is not served"
    if i < len(toks):
        return vals, keys, (f"{st[0].text}: element {toks[i].text!r} is left over after SWAN's fixed item order "
                            "(SWAN reads it as a new command or ignores the repeat)")
    return vals, keys, None


def _set_fields(st):
    """(level_tok, nor_tok, bnaut or None, error) of one SET statement, exactly as SWAN 41.51 reads it."""
    vals, keys, err = _swan_items(st, _SET_ORDER)
    if err:
        return None, None, None, err
    bnaut = True if "NAUT" in keys else (False if "CART" in keys else None)
    return vals.get("LEVEL"), vals.get("NOR"), bnaut, None


# Option keywords of served commands that look like SWAN command keywords (allowed ONLY right after the command):
# `BOUNDNEST1 NEST 'f'` and `OFF QUAD|WCAP|BRE|FRIC|TRI...`; NUMERIC `STOPC` anywhere (a bare `STOP` is not exempt).
_EMBEDDED_OK_FIRST = {"BOUNDNEST1": ("NEST",), "OFF": ("",)}
_EMBEDDED_OK_ANY = {"NUMERIC": ("STOPC",)}


def _embedded_command(cmd, st):
    """First non-leading keyword of a statement that SWAN would read as a new command (None: none)."""
    for j, t in enumerate(st[1:], start=1):
        if t.kind != "KEY" or not is_command_keyword(t.val):
            continue
        if j == 1 and any(t.val.startswith(k) for k in _EMBEDDED_OK_FIRST.get(cmd, ())):
            continue
        if any(t.val.startswith(k) for k in _EMBEDDED_OK_ANY.get(cmd, ())):
            continue
        return t
    return None


def analyze_deck(text, input_dir):
    """Static analysis of one deck.  Returns a dict with outputs, inputs, the forcing tokens a served hour needs
    (level, wind, boundary files, BLOCK file + ROI quantities) and `serve_why` (None = statically servable)."""
    stmts = lex_swan(text)
    outputs = deck_output_files(stmts)
    inputs = [n for n in deck_input_candidates(stmts)]
    info = {"outputs": outputs, "inputs": inputs, "serve_why": None, "level": None, "nor": None, "bnaut": False,
            "wind": None, "wind_present": False, "wind_nor": None, "wind_bnaut": False, "bnd_files": [],
            "block": None, "signature": None}
    why = []
    canon = []
    sets_level = 0
    n_compute = 0
    n_wind = 0
    blocks = []
    for st in stmts:
        cmd = command_of(st)
        if cmd is None:
            why.append(f"unknown statement {st[0].text!r} (line {st[0].line})")
            canon.append("?" + "|".join(t.text for t in st))
            continue
        if cmd not in SERVE_ALLOWED:
            why.append(f"{cmd} is outside the swg-serve batch contract")
        toks = [cmd] + [f"{t.kind}:{t.val}" for t in st[1:]]
        if cmd in SERVE_ALLOWED and cmd not in ("SET", "WIND", "TEST", "PROJECT", "BLOCK"):  # 5 read item by item
            hidden = _embedded_command(cmd, st)
            if hidden is not None:
                why.append(f"{cmd} statement (line {st[0].line}) holds keyword {hidden.text} that SWAN reads as a new "
                           "command")
        if cmd == "PROJECT":
            # PROJ 'name' 'nr' ['title1' 'title2' 'title3'] (swanpre1.ftn PROJ: INCSTR only): names / titles do not
            # reach a served MAT file; anything else in the statement would be a hidden command
            if len(st) > 6 or any(t.kind != "CHAR" for t in st[1:]):
                why.append(f"PROJECT statement (line {st[0].line}) holds more than its quoted name / number / titles")
            continue
        if cmd == "TEST":
            # bare `TEST [itest] [itrace]` only: TEST ... POINTS ... PAR / S1D / S2D 'fname' writes test-point files
            # (swanpre1.ftn:581-615 RETSTP) and itest >= 30 opens ERRPTS -- outputs a served hour never writes
            if len(st) > 3 or any(t.kind != "INT" for t in st[1:]) or (len(st) > 1 and st[1].val >= 30):
                why.append(f"TEST statement (line {st[0].line}) beyond bare `TEST itest(<30) [itrace]` (test output "
                           "files / hidden commands are not served)")
            continue
        if cmd == "SET":
            lv, nor, bn, err = _set_fields(st)
            if err:
                why.append(err)
            if n_wind and (nor is not None or bn is not None):
                # WIND converts its direction with the NAUT/CART + NOR in force at the WIND statement
                # (swanpre1.ftn:2794 DEGCNV); a later change would make the per-hour WDIC emulation ambiguous
                why.append("SET NAUT/CART/NOR after WIND")
            if lv is not None:
                info["level"] = lv.text
                sets_level += 1
            if nor is not None:
                info["nor"] = nor.text
            if bn is not None:
                info["bnaut"] = bn
            toks = [cmd] + [f"{t.kind}:{t.val}" for t in st[1:] if t is not lv]
        elif cmd == "MODE":
            if any(t.kind == "KEY" and t.val.startswith("NONST") for t in st[1:]):
                why.append("MODE NONSTATIONARY")
            if any(t.kind == "KEY" and t.val.startswith("ONED") for t in st[1:]):
                why.append("MODE ONEDIMENSIONAL")
        elif cmd == "CGRID":
            if any(t.kind == "KEY" and (t.val.startswith("CURV") or t.val.startswith("UNSTR")) for t in st[1:]):
                why.append("CGRID is not REGULAR")
        elif cmd in ("INPGRID", "READINP"):
            if len(st) < 2 or st[1].kind != "KEY" or not st[1].val.startswith("BOT"):
                why.append(f"{cmd} of a field other than BOTTOM")
            if any(t.kind == "KEY" and t.val.startswith("SER") for t in st[1:]):
                # READINP ... SERIES 'list' (swanpre1.ftn:1445): the listed member files are not hashed into the
                # group signature, so two cases could share a signature with different bottoms
                why.append(f"{cmd} SERIES (file list input) is not served")
            if any(t.kind == "KEY" and t.val.startswith("NONST") for t in st[1:]):
                why.append(f"{cmd} NONSTATIONARY is not served")
        elif cmd == "WIND":
            n_wind += 1
            info["wind_present"] = True
            vals, _keys, err = _swan_items(st, _WIND_ORDER)
            vel, dr = vals.get("VEL"), vals.get("DIR")
            if err:
                why.append(err)
            if "ASTD" in vals:
                why.append("WIND ASTD is not served")
            if vel is None or dr is None:
                why.append("WIND without explicit velocity and direction")
            info["wind"] = (vel.text if vel else None, dr.text if dr else None)
            info["wind_nor"], info["wind_bnaut"] = info["nor"], info["bnaut"]  # convention in force at WIND
            skip = {id(x) for x in (vel, dr) if x is not None}
            toks = [cmd] + [f"{t.kind}:{t.val}" for t in st[1:] if id(t) not in skip]
        elif cmd in ("BOUNDSPEC", "BOUNDNEST1"):
            files = []
            body = st[1:]
            if cmd == "BOUNDSPEC":
                if not any(t.kind == "KEY" and t.val == "FILE" for t in body):
                    why.append("BOUNDSPEC without FILE spectra (parametric boundary)")
                if any(t.kind == "KEY" and t.val.startswith("PAR") for t in body):
                    why.append("BOUNDSPEC PAR (parametric boundary)")
            for j, t in enumerate(body):
                if t.kind != "CHAR":
                    continue
                files.append(t.val)
                nxt = body[j + 1] if j + 1 < len(body) else None
                if cmd == "BOUNDSPEC":
                    if nxt is None:
                        if sum(1 for x in body if x.kind == "CHAR") > 1:
                            why.append("BOUNDSPEC VARIABLE FILE without explicit sequence numbers")
                    elif nxt.kind != "INT" or nxt.val != 1:
                        why.append("BOUNDSPEC FILE sequence number other than 1")
            info["bnd_files"].extend(files)
            toks = [cmd] + [("CHAR:<bnd>" if t.kind == "CHAR" else f"{t.kind}:{t.val}") for t in body]
        elif cmd == "BLOCK":
            blocks.append(st)
            toks = _block_canon(st)
        elif cmd == "COMPUTE":
            n_compute += 1
            if len(st) > 1:
                why.append("COMPUTE with arguments")
        canon.append("|".join(toks))
    if sets_level > 1:
        why.append("more than one SET LEVEL")
    if n_wind > 1:
        why.append("more than one WIND")
    if n_compute != 1:
        why.append(f"{n_compute} COMPUTE commands (exactly one stationary COMPUTE is served)")
    if len(blocks) != 1:
        why.append(f"{len(blocks)} BLOCK commands (exactly one BLOCK 'COMPGRID' .mat is served)")
    else:
        blk, err = _parse_block(blocks[0])
        if err:
            why.append(err)
        info["block"] = blk
    if not info["bnd_files"]:
        why.append("no boundary spectrum files (BOUNDSPEC ... FILE / BOUNDNEST1)")
    bnd_cmds = {command_of(st) for st in stmts} & {"BOUNDSPEC", "BOUNDNEST1"}
    bnd_xy = []
    for fn in info["bnd_files"]:
        p = fn if os.path.isabs(fn) else os.path.join(input_dir, fn)
        if not os.path.isfile(p):
            why.append(f"boundary file {fn} not found")
            continue
        sp = inspect_spectral_file(p)
        locs = [None if xy is None else (xy[0].hex(), xy[1].hex()) for xy in sp["xy"]]
        bnd_xy.append(f"{sp['coord']}:{locs}")
        if sp["n_loc"] is not None and (len(sp["xy"]) != sp["n_loc"] or None in sp["xy"]):
            why.append(f"boundary file {fn} has malformed LOCATIONS/LONLAT coordinate lines")
        elif not sp["two_d"] or sp["coord"] is None or sp["time"]:
            why.append(f"boundary file {fn} is not a stationary 2-D SWAN spectral file with LOCATIONS/LONLAT")
        elif sp["quant"] not in ("VaDens", "EnDens"):
            why.append(f"boundary file {fn} quantity {sp['quant']} is not VaDens/EnDens")
        elif "BOUNDSPEC" in bnd_cmds and sp["n_loc"] != 1:
            why.append(f"BOUNDSPEC file {fn} holds {sp['n_loc']} locations (exactly 1 is served)")
    # signature: canonical statements with the per-case forcing blanked + content hashes of the shared inputs + the
    # boundary location coordinates (swg-serve pins them per basin: run_stage21 refuses hours whose locations differ)
    shared = ["#bnd-locations"] + bnd_xy
    bnd = set(info["bnd_files"])
    for nm in inputs:
        if nm in bnd:
            continue
        p = nm if os.path.isabs(nm) else os.path.join(input_dir, nm)
        if os.path.isfile(p):
            shared.append(f"{nm}={sha256_file(p)}")
    info["signature"] = sha256_bytes(("\n".join(canon) + "\n#inputs\n" + "\n".join(shared)).encode("utf-8"))
    info["serve_why"] = "; ".join(dict.fromkeys(why)) if why else None
    return info


def _block_canon(st):
    out, nchar = ["BLOCK"], 0
    for t in st[1:]:
        if t.kind == "CHAR":
            nchar += 1
            out.append("CHAR:<out>" if nchar == 2 else f"CHAR:{t.val}")
        else:
            out.append(f"{t.kind}:{t.val}")
    return out


def _parse_block(st):
    """BLOCK 'COMPGRID' [HEAD|NOHEAD] 'fname.mat' [LAYOUT n] qty... -> ({fname, qty}, error)."""
    body = st[1:]
    chars = char_tokens(st)
    if len(chars) < 2 or chars[0].val.upper() != "COMPGRID":
        return None, "BLOCK is not on 'COMPGRID'"
    fname = chars[1].val
    # SWAN writes MAT-5 only when the name contains '.MAT' or '.mat' (swanpre2.ftn:1210-1211, case-sensitive Fortran
    # INDEX): 'out.Mat' is an ASCII block file, never what a served hour writes
    if not fname.endswith((".mat", ".MAT")) or not safe_relative_name(fname) or "/" in fname:
        return None, "BLOCK output is not a plain *.mat / *.MAT file name (SWAN writes MAT-5 only for those)"
    after = body[body.index(chars[1]) + 1:]
    before = body[body.index(chars[0]) + 1:body.index(chars[1])]
    if any(not (t.kind == "KEY" and t.val in ("HEAD", "HEADER", "NOHEAD", "NOHEADER")) for t in before):
        return None, "unexpected BLOCK option before the file name"
    qty = []
    i = 0
    while i < len(after):
        t = after[i]
        if t.kind == "KEY" and t.val.startswith("LAY"):
            if i + 1 >= len(after) or after[i + 1].kind != "INT":
                return None, "BLOCK LAYOUT without an integer"
            i += 2
            continue
        if t.kind != "KEY":
            return None, f"BLOCK token {t.text!r} (units / output times) is not served"
        kw = _ROI_BY_SPELLING.get(t.val)
        if kw is None:
            return None, f"BLOCK quantity {t.text} is not a swg-serve ROI quantity"
        if kw in qty:
            return None, f"BLOCK quantity {t.text} repeated"
        qty.append(kw)
        i += 1
    if not qty:
        return None, "BLOCK without quantities"
    return {"file": fname, "qty": qty}, None


def resolve_inputs(case):
    """Fill case['inputs'] (relative names to copy), case['external_inputs'] (absolute paths), case['analysis']."""
    info = analyze_deck(case["deck_text"], case["src_dir"])
    copy, external = [], []
    outs = set(info["outputs"])
    deck_path = os.path.realpath(os.path.join(case["src_dir"], case["deck_name"])) if case["deck_name"] else None
    for nm in info["inputs"]:
        if nm in outs:
            continue
        if os.path.isabs(nm):
            if os.path.isfile(nm):
                external.append(nm)
            continue
        if not safe_relative_name(nm):
            raise BatchError(f"case {case['id']}: unsafe input path {nm!r} (absolute or relative without '..' only)")
        p = os.path.join(case["src_dir"], nm)
        if os.path.isfile(p) and os.path.realpath(p) != deck_path:
            copy.append(nm)
    case["inputs"], case["external_inputs"], case["analysis"] = copy, external, info
    return case


__all__ = ["check_case_id", "discover_cases_dir", "discover_cases_glob", "load_manifest", "expand_template",
           "render_template", "template_placeholders", "analyze_deck", "inspect_spectral_file", "resolve_inputs",
           "ROI_QTY", "SERVE_ALLOWED", "OUTPUT_COMMANDS"]
